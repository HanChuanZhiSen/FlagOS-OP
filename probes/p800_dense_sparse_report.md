# P800 稠密/稀疏组真机探针取证报告（issues #64/#65/#66 前置）

- 日期: 2026-11-29（默认项同一次运行; 两项复采, 逐项时间见原始 JSON 的 `captured_at`）
- 设备: Kunlunxin P800 OAM（8 卡宿主; 本容器 `CUDA_VISIBLE_DEVICES=1,2`,
  探针用 `cuda:1` = 物理 XPU2, 启动前 `xpu-smi` 核对 0 MiB 占用）
- 环境: dev 容器 `flagos-p800-gems5-vllm0202-dev`——torch 2.9.0+cu129 /
  torch_xmlir 1.0.0.1 / xtorch_ops 0.1.2935+50a5d6a4 / triton
  3.0.0+f69a5406 / FlagGems 5.0.0 / vllm 0.20.2+empty / vllm-plugin-fl
  0.2.0+g38e7dbc / python 3.10.18; `python3 scripts/check_env.py --device
  p800-kunlunxin-gems5` 9/9 一致（[环境锁](../configs/env/p800-kunlunxin-gems5.lock.yaml)）
- 探针: [probes/p800_dense_sparse_probe.py](p800_dense_sparse_probe.py)
  （模块 `_p800_common.py` / `_p800_dense.py` / `_p800_dispatch.py` /
  `_p800_flaggems.py` / `_p800_efficient_attention.py` / `_p800_sparse.py`）
- 原始 JSON: [probes/out/p800_dense_sparse_probe.json](out/p800_dense_sparse_probe.json)
- 复现: `python3 probes/p800_dense_sparse_probe.py --isolated`
  （单项: `--item efficient_attention`; 用卡以 `xpu-smi` 为准）
- 被测仓库 commit: `ac942a2`（main）; 执行者: AI agent（无人类 owner）

## 取证口径与安全约束

- **参考**: 随机输入一律 CPU generator 生成后搬运（seed 入档, 可重放）;
  参考值在 CPU float64 上独立计算; 相对误差 = max_abs / max|ref|。
- **每项、每个 FlagGems 用例独立子进程**。P800 实测: 设备上某个 kernel 一旦
  异常（`kl3ChannelCheckErrors … A kernel exception`, status=719）, **该进程之后
  所有 launch 静默失败并返回未初始化内存**, Python 层不报错。首轮同进程连跑
  时, 后续用例因此全部变成假数据; 现由父进程扫描 stderr 的异常特征并处理。
- **不重跑「未打补丁 FlagGems `pow` 路径 × 边界样本集」**: flag-fixes
  `fixes/gelu-kunlunxin-pow` @ cfff6c85 的
  `results/history/boundary-base-rerun-attempts-2026-11-12.json` 记录该组合
  曾把设备打到驱动级 kernel exception（error 721 / status 299）并写明
  `do NOT re-trigger on the shared device`。本探针保留了显式入口
  （`--item gelu_boundary_flaggems`, 逐格分叉、首个异常即停）, **本轮未执行**;
  GELU 边界样本只在原生路径上验证, 安装版 FlagGems 的 tanh 路径改用中等幅值
  随机输入取证（见 §2.4）。
- 全程不启用 profiler tracing。本轮发生的 kernel exception 均限于子进程上下文,
  新进程复核设备正常（`xpu-smi` 0 MiB、新进程 matmul 正常）。

## 一、issue #65: `aten::_efficient_attention_forward` 真机证据

### 1.1 实现来源与认领

本单由 FlagOS-OP 昆仑芯 P800 线认领。目标镜像里的实现来源是**厂商 wheel**:
`aten::_efficient_attention_forward` 的 CUDA 键由 torch_xmlir 1.0.0.1 的
codegen（`torch_xmlir/csrc/aten_codegen/generated/RegisterCUDA.cpp`）注册,
与相邻的 `aten::_scaled_dot_product_efficient_attention` 同源（实测两者输出
逐位相同, abs=0.00e+00, 三 dtype）。安装版 FlagGems 5.0.0 **没有**该算子
（`_FULL_CONFIG` 385 项中无 `_efficient_attention_forward`）。

智源侧承接: 上游 PR flagos-ai/FlagGems#1700（【KernelGen】Add
_efficient_attention_forward operator）已关闭未合入; 并行 PR #7275
（llaboon, attention family）覆盖的是 `flash_attention_forward` /
`scaled_dot_product_attention_forward` / 各 backward 等 marker, **不含**
`_efficient_attention_forward` 前向, 且自述不声称任何 marker 已 qualified。
智源侧对本入口的承接提交与目标版本仍待其回复。

### 1.2 该 wheel 的实际 schema

```
aten::_efficient_attention_forward(Tensor query, Tensor key, Tensor value,
  Tensor? bias, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, SymInt? max_seqlen_q,
  SymInt? max_seqlen_k, float dropout_p, int custom_mask_type,
  bool compute_log_sumexp=False, *, float? scale=None, Tensor? seqlen_k=None,
  int? window_size=None) -> (Tensor output, Tensor logsumexp, Tensor philox_seed,
  Tensor philox_offset, SymInt max_seqlen_batch_q, SymInt max_seqlen_batch_k)
```

与上游 CUDA 的签名差异: **无**——`Tensor? seqlen_k` 与 `int? window_size`
与上游 2.9 逐字一致（native_functions.yaml L15049, 审阅更正 2026-11-30:
先前误报为差异）。二者的缺口在厂商功能性实现（§1.5 第 3 条:
`… not supported yet`）, 不在契约。dropout=0 时 philox seed/offset 语义亦与
上游一致: 上游 `at::empty({})` 创建两个未初始化的 0 维 int64 标量
（attention.cu L1324）, 本 wheel 行为相同（§1.5 第 7 条撤回）。

### 1.3 代表用例六返回值

`B=2, H=4, S=64, D=32`, seed=20261128, dropout=0, bias=None,
`custom_mask_type=0`, `compute_log_sumexp=True`, 默认 scale。数学输入保持
BHSD, 低层调用前 Q/K/V `transpose(1, 2)` 成 BSHD（PR #61 审阅更正的口径）,
raw output 转回 BHSD 后比较。**未打包调用须传 `max_seqlen_q=max_seqlen_k=None`**
（见 §1.5 第 2 条）。

| 项 | 实测 | 对照 |
|---|---|---|
| 返回值个数 | 6 | — |
| output | raw `(2,64,4,32)` BSHD; abs 4.72e-4 / rel 4.49e-4（fp16） | fp64 数学参考 |
| logsumexp | `(2,4,64)` float32; max_abs 5.86e-6 | **自然对数**（按 log2 比较差 2.58）; 无填充区（64 为 32 整倍数） |
| philox_seed / philox_offset | 0-d int64; 值两次调用不同 | 与上游一致: dropout=0 时上游 `at::empty({})` 亦为未初始化 0-d int64（§1.5 第 7 条撤回） |
| max_seqlen_batch_q / _k | `(64, 64)` | 与未打包 64-token 自注意力一致 |

dtype: bf16 abs 3.64e-3 / rel 2.25e-3, LSE 5.06e-6; **fp32 abs 1.59e-3 / rel
9.00e-4, LSE 2.23e-3**（fp32 输入按低精度计算, §1.5 第 6 条）。

### 1.4 变体矩阵

| 用例 | output rel | LSE max_abs | 备注 |
|---|---|---|---|
| D=64 / D=128（fp16） | 4.60e-4 / 2.85e-4 | 4.94e-6 / 4.64e-6 | — |
| S=128 | 1.71e-4 | 4.35e-6 | `max_seqlen=(128,128)` |
| S=33 | 3.64e-4 | 6.07e-6 | LSE 形状 `(2,4,33)`——**不做 32 对齐填充**（CUDA 会填充）; `max_seqlen=(33,33)` |
| Sq=128, Sk=256（无 mask） | 1.84e-4 | 3.07e-6 | `max_seqlen=(128,256)` |
| GQA Hq=8, Hkv=2 | 2.94e-4 | 6.22e-6 | 头映射与 PyTorch `repeat_interleave` 语义一致（按 `h % Hkv` 映射对照差 0.88） |
| causal top-left（`custom_mask_type=1`） | 2.32e-4 | 1.22e-5 | — |
| 显式 scale=0.2 | 2.99e-4 | 5.18e-6 | — |
| `compute_log_sumexp=False` | 4.49e-4 | 空 | — |
| bias `(B,H,S,S)`（非零随机值） | 3.73e-4 | 1.11e-3 | 全零 bias 验证不了 bias 是否被加上, 故用随机值 |
| bias 非连续（`(B,H,S,S)` 转置视图） | 4.49e-4 | 1.27e-3 | — |
| Q/K/V 非连续（BHSD 转置视图直接作 BSHD） | 4.49e-4 | 5.86e-6 | 与基础用例相同 |
| dropout_p=0.5 | — | 1.72e-3 | 与无 dropout 输出 max_abs 差 1.196; RMS 比 1.409（≈1/√0.5）; 两次调用输出不同 |

横向对照: `_scaled_dot_product_efficient_attention`（BHSD 调用, 输出
`(2,4,64,32)`, LSE `(2,4,64)` float32 自然对数 5.42e-6）与 `F.sdpa` 均与
参考一致（fp16 abs 5.28e-4）。

### 1.5 确认的缺口（最小失败输入 / 期望 / 实测）

| # | 输入 | 期望（PyTorch CUDA 语义） | P800 实测 |
|---|---|---|---|
| 1 | packed: `q=k=v=randn(1,64,4,32)` fp16 **4D (1,T,H,D)**（审阅更正: 先前 3D (T,H,D) 非上游 packed 契约形状）, `cu_seqlens_q=cu_seqlens_k=[0,17,57,64]` int32, `max_seqlen=40` | 逐 token LSE `(1,H,64)`, 输出 `(64,H,D)` | 4D 重跑仍拒绝: `ValueError: Check failed, cu_seqlens_q not supported yet`（命令/输入/原始异常已归档 probes/out/p800_dense_sparse_probe.json `cases.packed_lens_17_40_7`） |
| 2 | 未打包, 显式 `max_seqlen_q=max_seqlen_k=64` | 接受 | `ValueError: Check failed, max_seqlen_q not supported yet`（只能传 None） |
| 3 | `seqlen_k=tensor(48)` / `window_size=16` | 截断 / 滑窗 | `… seqlen_k not supported yet` / `… window_size not supported yet`（**功能性缺口**; 签名与上游 2.9 一致, 见 §1.2 更正） |
| 4 | 任意带 `requires_grad` 输入的稠密调用 + backward | 梯度 | 前向要求无 `cu_seqlens`, 反向却报 `Check failed, cu_seqlens_q not supported yet`——**autograd 链路不可用**。参考侧已独立自检通过（审阅后修正: cpu64 参考叶不再被 attn_ref 内部 detach 断链; dq/dk/dv/dbias 四梯度可求、形状齐全, ref_selfcheck ok——设备侧失败非参考侧缺陷） |
| 5 | bias `(1,1,S,S)` / `(B,1,S,S)` / `(1,H,S,S)`（随机值） | 广播后与参考一致 | **不报错, 结果错误**: rel 1.31 / 1.27 / 0.80, LSE max_abs 1.94e5 / 1.47e2 / 5.12。上游约束: 低层 CUDA 入口要求 bias 具备与 Q 一致的完整 batch/head 前缀维度（attention.cu L1641 处校验）, **隐式广播不在低层支持范围**——上层调用方（如 `F.sdpa` 的 attn_mask 路径）需先显式 `expand` 到 `(B,H,Sq,Sk)` 再传入; 本 wheel 的前缀校验缺失导致广播形状静默产出错误结果 |
| 6 | fp32 输入 `(2,4,64,32)` | fp32 精度（~1e-6） | rel 9.00e-4 / abs 1.59e-3 |
| ~~7~~ | dropout=0 | ~~philox seed/offset 为空张量~~ | **撤回（审阅更正 2026-11-30）**: 上游语义即 `at::empty({})` 未初始化 0 维 int64 标量（attention.cu L1324）, 本 wheel 与上游一致, 非缺口 |
| 8 | `custom_mask_type=2`（bottom-right） | bottom-right causal | 方阵 Sq=Sk=64 下 rel 1.05（方阵下应与 top-left causal 等价）; Sq=64/Sk=128 下与两种对齐都不符（bottom-right 0.81 / top-left 1.06）——**不报错, 结果错误** |

### 1.6 结论

- **已有实现覆盖的范围**: 稠密批处理、`max_seqlen=None`、无 mask / top-left
  causal / 全形状 `(B,H,Sq,Sk)` bias / GQA / 显式 scale / dropout / 关闭 LSE,
  六返回值齐全, fp16/bf16 在 dtype 噪声量级。
- **不能按「已有实现覆盖」关闭**: packed 序列（4D 契约形状重跑仍拒绝,
  命令/输入/原始异常已归档）与反向（设备侧 autograd 链路不可用; 参考侧
  cpu64 梯度链自检独立通过——dq/dk/dv/dbias 可求, 缺陷定位在设备侧）在该
  wheel 上不可用; 广播 bias 与 `custom_mask_type=2` **静默返回错误结果**;
  `seqlen_k` / `window_size` 为功能性缺口（签名与上游一致, §1.2 更正）。
- 受影响: 显式使用 varlen 形式的调用方（如 xformers / mem-efficient 风格的
  prefill）与经过该算子的训练。P800 vLLM 的 kunlunxin 注意力后端默认走厂商
  `prefill_attention` / `decode_paged_attention`, 不经过本算子, 默认推理路径
  不受影响。
- 处置建议: 广播 bias 与 type=2 属于「确认的输入缺口」, 可在 FlagOS-OP 侧用
  A1 包装修复（bias 显式 `expand` 后委托; type=2 转显式加性 mask）; packed 在
  dropout=0 下可逐序列委托厂商稠密 kernel 并组装六返回值, dropout>0 的 RNG
  语义需要厂商 philox offset 方案; 反向与 fp32 精度属厂商 kernel 内部, 需智源 /
  昆仑芯侧承接。修复范围待与智源侧确认后另提 PR。

## 二、issue #64 前置: 六入口的原生行为与安装版 FlagGems

### 2.1 原生注册面与精度

CUDA 键注册来源（`torch._C._dispatch_dump_table`）:

| 入口 | CUDA 键 |
|---|---|
| `linear` / `layer_norm` / `softmax.int` / `_sparse_mm` | CompositeImplicitAutograd（组合分解, 无厂商 kernel） |
| `native_layer_norm(+_backward)` / `gelu(+_backward)` / `_softmax` / `_softmax_backward_data` / `mm` / `addmm` | XMLIR codegen 厂商 kernel |
| `_sparse_mm_reduce_impl` | XMLIR `ts_eager_fallback`（backend fallback） |

原生最差相对误差（对 CPU fp64, 含梯度; shape 含 65/33/3072/5000/5120 等非整倍数维）:

| 入口 | fp16 | bf16 | fp32 |
|---|---|---|---|
| `linear`（带/不带 bias、3D、非连续、1D 输入、1D weight、梯度） | 3.8e-4 | 3.8e-3 | 3.8e-7 |
| `layer_norm`（冻结非单位 weight, 仅输入 / 仅 weight / 仅 bias 求梯度） | 3.7e-4 | 2.1e-3 | 1.1e-7 |
| `native_layer_norm`（out + mean + rstd） | 3.7e-4 | 2.1e-3 | 1.1e-7 |
| `softmax` / `_softmax` | 2.4e-4 | 2.0e-3 | 3.6e-7 |
| `gelu` none/tanh 前反向 | 4.1e-4 | 2.9e-3 | 4.4e-7 |

`native_layer_norm` 三返回值契约: mean/rstd 形状为 **keepdim**（`(N,1)`; 多维
normalized_shape 时 `(…,1,1)`）, dtype **恒 float32**——与 CPU ATen 相同, 与
CUDA ATen 的展平 `(N,)` 不同。`_softmax(half_to_float=True)` 对 fp16/bf16/fp32
输入均可用（输出 fp32, rel ≤ 2.6e-7）。`softmax` 重载集为 `int / Dimname /
int_out`（无 `int_dtype`）。设备上 fp64 张量运算可用（`float64_on_device`）。

**数值边界（原生 `native_layer_norm`, 输出相对误差, x = c + randn(4,4096)）**:

| dtype | c=0 | c=10 | c=100 | c=1000 |
|---|---|---|---|---|
| fp16 | 2.4e-4 | 2.8e-4 | 1.2e-3 | 8.3e-2 |
| bf16 | 1.7e-3 | 2.2e-3 | 2.1e-3 | 1.5e-2 |
| fp32 | 9.2e-8 | 9.8e-6 | 4.0e-4 | 3.6e-2 |

厂商 kernel 的方差在 `|mean| >> std` 时失稳（fp32 的 rstd 在 c=1000 处 rel
5.3e-2）; fp32 近常量行的 rstd 绝对误差可达 47（期望 316.23）。典型 LLM 激活
的均值偏移小, 不受影响; 该边界需要在 P800 的 layer_norm 路由里登记。

### 2.2 公开 API 的真实落点

| 公开 API | 实际分发 |
|---|---|
| `F.linear`（2D/3D, ±bias）、`nn.Linear` | `aten.new_empty` · `aten.view`×2 · `aten.add_`——**GEMM 不经 dispatcher** |
| `torch.ops.aten.linear`（直调） | `aten.t` · `aten.addmm` |
| `F.layer_norm` / `nn.LayerNorm` | `aten.native_layer_norm.default` |
| `F.softmax` / `x.softmax` / `torch.softmax` | `aten._softmax.default`（带 dtype 时先 `aten._to_copy`） |
| `F.gelu` / `nn.GELU` | `aten.gelu.default` |
| 反向 | LN → `native_layer_norm` + `native_layer_norm_backward`; softmax → `_softmax` + `_softmax_backward_data`; gelu → `gelu` + `gelu_backward`; linear 的反向同样无 mm 可见 |

`F.linear` 不落到 `aten::linear` 的原因: 本栈 `torch.nn.functional.linear` 被
替换为 `torch_xmlir.nn.linear.linear`（原 builtin 存为
`torch.nn.functional.__origin_linear`）。三条分支的落点:

| 条件 | 落点 |
|---|---|
| 默认（`XMLIR_USE_HYDRA_LINEAR=1`） | `hydrax.xaccelerator.linear`（编译 `.so`） |
| `XMLIR_USE_HYDRA_LINEAR=0` | `custom_ops::linear` |
| 传 `out=` 或设 `FORCE_NN_LINEAR` | 原 builtin → `aten.linear.out` |

即: A1 注册 `aten::linear` 只能拦截直调 `torch.ops.aten.linear`, **真实模型经
`F.linear` / `nn.Linear` 不会命中**。

### 2.3 dispatch key 命中（五探针: grad_no_rg / grad_rg / no_grad / inference_mode / aten_direct）

| 算子 | AutogradCUDA | CUDA |
|---|---|---|
| `linear` | 仅 aten_direct 命中（公开 API 0, 见 §2.2） | 同左 |
| `layer_norm` | grad/no_grad/aten_direct 命中, **inference_mode 0** | 五探针全命中 |
| `native_layer_norm` / `softmax.int` / `_softmax` / `gelu` | 同上; AutogradCUDA 下 requires_grad 输出无 grad_fn（替换了 torch 的 autograd kernel, 需自带反向） | 五探针全命中; 原生 autograd 保留 |
| `gelu_backward` | 仅反向时命中 | 同左 |

AutogradCUDA 键下 redispatch 到 CUDA 与原生逐位相同（abs=0）。CUDA 键下的
委托探针按设计用其它算子名手工组合（与原生 abs 差 ≤ 1.5e-8）; 「同键
redispatch 重入」在 P800 上未单独测。

### 2.4 安装版 FlagGems 5.0.0（目标镜像）

注册面: `only_enable` 后 CUDA 键被接管的是 `gelu` / `gelu_backward` /
`native_layer_norm` / `_softmax` / `mm` / `addmm`; `linear` / `layer_norm` /
`softmax.int` 仍是组合分解; `gelu.out` / `_softmax.out` /
`native_layer_norm_backward` / `_softmax_backward_data` 仍是 XMLIR 原生。
`_kunlunxin/ops/gelu.py`、`fused/gelu_and_mul.py` 的 sha256 与 flag-fixes
`fix.yaml` 的 before 值一致（`6c53c738…` / `a3192f8d…`）。安装版**没有**
`_kunlunxin/ops/linear.py` 与 `ops/_sparse_mm.py`（上游 519ea4f3 才有）。

三方对照（容器初始环境 `KLX_USE_AUTOTUNE=0`; `@autotune1` 为显式开启）:

| 算子 / 用例 | 原生 vs fp64 | FlagGems vs fp64 |
|---|---|---|
| linear 前向（fp16/bf16/fp32） | 2.5e-4 / 2.2e-3 / 3.0e-7 | 2.5e-4 / 3.9e-3 / 3.0e-7 |
| linear 梯度 fp16 / bf16（容器默认 autotune=0） | 3.6e-4 / 3.0e-3 | **nan / 8.7e-1** |
| linear 梯度 fp16 / bf16（`@autotune1`） | 同上 | 3.6e-4 / 5.7e-3（正确） |
| layer_norm 前向 | 同原生 | 同原生 |
| layer_norm `c=1000` 偏移（fp16 / fp32） | 8.7e-2 / 5.6e-2 | **9.5e-1** / 6.1e-2 |
| layer_norm 反向 fp16 / bf16 | 3.4e-4 / 2.6e-3 | **INVALID PARAMETER（error code 1）** |
| `native_layer_norm` mean/rstd 形状与 dtype | `(16,1)` fp32 | `(16,)` **输入 dtype**（fp16 下 mean rel 2.3e-4） |
| softmax `(32,3072)` fp16 | 2.4e-4 | **kernel exception（status 719）**; 同族格跳过 |
| gelu none 前反向 | — | 与原生一致 |
| gelu tanh 前反向（randn×3） | 6.5e-5 / 3.9e-4 | **nan** |

`mm` 逐形状（`aten::linear` 在 `flag_gems.enable()` 后的落点;
`flaggems_rel` 为错误值时记 WRONG）:

| (M,K,N) | autotune=0（容器默认） | autotune=1 |
|---|---|---|
| fp16 (32,32,65) / (128,128,72) / (128,128,128) | **WRONG**（1.01 / 1.51 / 1.37） | OK（128 立方 3.48e-4; 128×128×72 3.00e-4） |
| bf16 (128,128,128) | **WRONG**（1.37） | 未测 |
| fp32 (128,128,128) | OK | 未测 |
| fp16 (256,256,256) 及以上、(17,4096,4096)、(129,4096,4096)、(1000,3584,3584)、(8,4096,14336) | OK | (256³)(1024³) OK |

受测形状的规律（只陈述实测, 不外推）: M=K=128 时 N≤64 正确, N≥65 全部
错误（N ∈ {65, 72, 96, 100, 127, 128, 129, 192, 200, 256, 257, 384, 500,
512, 768, 1000, 1024, 1536, 2048, 3000, 3072, 4096, 5000}）; (32,32,65) 错误;
(8,64,32)、(32,64,8)、(64,64,64)、(32,65,32) 与 K 为 256 整倍数的受测形状
正确。显式 autotune 下受测的四个 fp16 形状正确。

**gelu tanh 的 NaN 阈值**（见原始 JSON `gelu_flaggems_tanh`）: 未打补丁的
FlagGems `_kunlunxin` `gelu(tanh)` 在 `|x|` 超过约 12.93（负侧）/ 13.0（正侧）
处输出 NaN（单点扫描: ±12.0 有限, -12.93 / -13 / ±15 / ±20 / ±100 为 NaN;
随机张量实测边界在 12.93–12.95 之间）, 三种 dtype 一致。`inner = 0.798·(x + 0.044715x³)` 在 x=12.93 时约为 88.7 = ln(2¹²⁸)/2,
即 XPU libdevice `tanh` 内部 `exp(2·inner)` 的 fp32 溢出点（无饱和保护）。
known-issues #13 记录的「5.0 已修复」只在 `randn(64,128)`（|x|<4）上成立。
`randn×3` 的 (2990,1024) 输入下 306 万元素中有 50 个 NaN。阈值与
`exp(2·inner)` 在 fp32 的溢出点（inner≈88.7）吻合, 指向 XPU libdevice `tanh`
无饱和保护——**机理为推断, 阈值为实测**。flag-fixes 的 pow→乘法补丁按其
补丁后源码仍调用 `tl_extra_shim.tanh`（**读源码推断, 未在打补丁的源码树上
实测**）。P800 的 GELU tanh 不能路由到安装版 FlagGems。

### 2.5 原生 GELU 边界样本

复用 flag-fixes `tests/test_gelu_boundary.py::build_inputs` 的 24 个样本
（±0 / ±Inf / NaN / 8 个次正规数 / ±min normal / 最大次正规数 / ±1e-30 /
±1e30 / ±3 / ±0.5）, 另加 11 个负尾 / 近零样本; 参考按**转换后到达 kernel 的
设备侧输入值**用 Python math 的 fp64 计算。原生路径（三 dtype × none/tanh ×
前反向）的有限值误差均在 dtype 噪声量级（fp16 ≤ 2.7e-4, bf16 ≤ 4.0e-3,
fp32 ≤ 1.2e-7）; 不一致只有两类:

- **零的符号**: 参考 `-0.0` 处设备给 `+0.0`（x=-0.0, 以及 x ≤ -10 的负尾、
  fp16 的 -1e-30）;
- `bwd_tanh` 在 ±1e30 处 NaN（`x³` 在 fp32 溢出, fp32 组合数学的固有行为）。

输入侧次正规数保留（无 FTZ）; 次正规**输出**被清零。

## 三、issue #66 前置: CSR SpMM

- `torch.spmm is torch.mm` 在本 wheel 上为 **False**。
- `aten::_sparse_mm` 为 CompositeImplicitAutograd → `_sparse_mm_reduce_impl`,
  后者 CUDA 键是 XMLIR `ts_eager_fallback`。
- `torch.sparse.mm(CSR, dense)` 与 `aten::_sparse_mm`: fp16/bf16/fp32、
  int32/int64 索引**全部** `RuntimeError: CUDA error: initialization error when
  calling cusparseCreate(handle)`（冷/暖皆然）——落到 ATen 的 cuSPARSE 路径,
  本栈没有可用的稀疏库（FlagSparse 未安装, xtorch_ops 无 CSR SpMM 原语）。
  梯度（dB / dA / 两者）同样失败。
- 布局: COO 同错; CSC `invalid device function`; **BSR(4×4) 可用**
  （fp32 abs 1.5e-6）; BSC 未实现; BSR(1×1)（与 CSR 等价）触发 ATen 内部断言;
  `csr @ 一维向量` 报 `mat2 must be a matrix`。`torch.sparse.mm(csr, rhs, "sum")`
  对 SparseCsrCUDA 未实现。
- 边界: 全空行可用（输出全零）; 重复列 / 无序列因 cusparse 错误无法验证。
- 半精度相消反例 `[2048, 1, -2048]·1`: 原生报错; `index_add` 组合得 1.0
  （fp32 累加）。
- 公开的 FlagOpen/FlagScale 源里检索不到 Gowalla / LightGCN 代码, 目标容器
  也没有 FlagScale 与 Gowalla 数据——Gowalla 的真实训练入口需由台账方提供。
- 安装版 FlagGems 5.0.0 无任何稀疏算子; 上游 519ea4f3 的 `ops/_sparse_mm.py`
  （Triton CSR kernel, 按 pinned URL 的本地缓存加载, sha256 `cb634798…`）
  逐格独立子进程对照（原始 JSON `sparse_upstream_triton`; 暖态, 峰值额外显存
  为该用例增量）:

| shape | 上游 Triton | `index_add` 组合 | 稠密 mm |
|---|---|---|---|
| 64×32×16（三 dtype） | 0.09 ms, rel 同 index_add | 0.23–0.25 ms | 0.05–0.06 ms |
| 4096², nnz 336321, N=64, fp32 | 32.5 ms（峰值 1 MiB） | 10.7 ms（168 MiB） | 6.8 ms（65 MiB） |
| 4096² 同上, fp16 / bf16 | 32.6 / 32.4 ms | 10.7 ms（169 MiB） | 3.6 / 3.1 ms |
| 65536², nnz 2147575, N=64（三 dtype） | `OSError: could not get source code` | 67 ms（1.08 GiB） | 804–1894 ms（8–16 GiB） |
| 1024×64×512, nnz 3182 | 同上 `OSError` | 0.28–0.31 ms（14 MiB） | 0.06–0.07 ms |

  另: 早前同进程批次中 (1024,64,512) fp16 曾把进程**硬退出**（rc=1, 无任何
  Python 异常; 见「取证口径」的进程级失败模式）。

结论: P800 上原生 CSR SpMM 不可用（比 PPU 的「冷启动不稳定」更彻底）, 必须自建;
`index_add` 组合是可用基线（大图上时间与显存都优于稠密 mm, 小图上稠密 mm 更快）;
其 `nnz×N` fp32 临时张量在 Gowalla 规模下需要分块; 上游 Triton kernel 有
编译期失败与进程级硬退出, 不可作生产。

## 四、未执行项

| 项 | 状态 | 原因 |
|---|---|---|
| `gelu_boundary_flaggems` | 未执行 | 见「取证口径与安全约束」; 入口保留, 需隔离节点 |
| autotune=1 的逐形状 `mm` 扫描 | 只测 fp16 四个形状（linear 三个用例测了三 dtype） | autotune 逐形状编译耗时 |
| 修复 PR（#65 的缺口） | 未提交 | 缺口已确认, 修复范围需与智源侧确认（§1.6） |

## 五、对三个 issue 的输入

- **#64**: 六入口原生精度全部在 dtype 噪声量级, 可走「原生委托」; `linear` 的
  真实模型路径不经过 `aten::linear`（C2 取证时须按 routing boundary 记录）;
  `layer_norm` 需登记大均值偏移边界; 安装版 FlagGems 在 softmax（崩溃）、
  LN 反向（报错）、linear 梯度（容器默认配置下错误）、gelu tanh（NaN）上均
  不可路由。
- **#65**: 稠密范围已有厂商实现覆盖; packed / 反向 / 广播 bias / mask type=2
  为确认缺口, 不能按「已有实现覆盖」关闭。
- **#66**: 原生 CSR 不可用; `index_add` 组合可用且快于稠密 mm（大图）与上游
  Triton kernel; 临时张量需分块。
