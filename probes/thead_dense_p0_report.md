# thead-ppu 稠密组 P0 探针取证报告（issue #55/#56/#57 前置）

- 日期: 2026-11-25（#56 首轮; 2026-11-27 布局修正复跑, 结论以 §二 为准）
- 设备: PPU-ZW810E ×16（真武 810E, ai-server 容器; 测试卡 6, 跑前 ppu-smi 空闲）
- 环境: `flagos-ppu-wt-dev` 基座（torch 2.10.0 / triton 3.6.0 / flagtree
  0.6.1+ppu3.6 [wheel 损坏在册] / vllm 0.19.0+cu130 / python 3.12.3;
  无 flag_gems——与 configs/env/thead-ppu.lock.yaml 一致）
- 探针: `probes/thead_dense_p0_probe.py`（`--isolated` 逐项子进程隔离;
  原始 JSON: `probes/out/thead_dense_p0_probe.json`。§二 批次
  （2026-11-27, `efficient_attention` 项）的原始 JSON 已入库; §一/§三
  首轮批次的原始 JSON 未随分支入库——保留结论的落库证据挂接见
  各节「证据挂接」，复采命令与 stderr 采集口径见各节与 §三 表注）
- 复现: `PPU_PROBE_DEVICE=cuda:6 python3 probes/thead_dense_p0_probe.py --isolated`
- #56 最新窗口证据: `probes/out/thead_dense_p0_probe_boundaries_c2stack_2026-12-01_fp64ref.json`

## 一、issue #55 七算子原生可用性（真机）

| 算子 | 原生可用 | 精度（对 CPU fp32/独立参考） | 生产路线裁定 |
|---|---|---|---|
| `aten::linear` | ✅ | 2D+bias fp16 err=0.0; 3D bf16 no-bias err 1.5e-5 | 复用（native 委托） |
| `aten::layer_norm` | ✅ | fp16 err=0.0 | 复用（native 委托） |
| `aten::native_layer_norm` | ✅ | fp16 err 9.5e-7; 3 返回值齐备 | 复用（native 委托） |
| `aten::matmul` | ✅ | fp16 abs 3.9e-3（GEMM 判卷 5e-2 rel 内）; bf16 广播 err=0.0 | 复用（native 委托） |
| `aten::softmax` | ✅ | 公开 API err=0.0 | 复用（`softmax.int` 重载委托） |
| `aten::_softmax` | ✅ | err=0.0; h2f 输出 fp32 err 1.8e-7 | 复用（原语委托） |
| `aten::gelu` | ✅ | none 6.1e-5 / tanh 9.5e-7（fp16） | **自研 Triton**（见下） |

gelu 自研裁定依据: gelu 为逐 elementwise, 不踩 PPU Triton `tl.dot`
精度降级（sdpa §3c）与 #15a 尾块归约坑; 真机三层验收自研 Triton
**1.088x 原生**（0.131ms vs 0.143ms @ 8192² fp16, 2.05 TB/s）且携带
解析反向（AutogradCUDA 范式）。原生路径保留为对照与回退底座。

**证据挂接（评审 2026-11-26 第 3 点）**: 本节为 2026-11-25 首轮探针
批次结论（dev 栈, torch 2.10.0），属交付前置裁定；落库证据以各算子
交付分支（FLAG-OP/FlagOS-OP PR #59 分支 `feat/ppu-dense-p0-55`）为准——
逐算子 `ops/<op>/reports/test-report.md`（三层真机输出）、`accuracy.md`
（黄金判卷）、`perf_*.json`（原始计时）与 `PLATFORM.md`（平台绑定结论
即下表六条的正式登记）。首轮批次的探针原始 JSON 未随分支入库; 本单
已于 2026-11-28 在 **thead-ppu-c2 锁定栈**（torch
2.11.0+v0.1.0.ppu2.1.0.oe, 目标镜像口径）完成全量隔离重采并入库:
`probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json`——
七算子 + gelu_backward + efficient_attention（含边界 item）全部通过,
结论在目标镜像上复现。复采命令:
`PPU_PROBE_DEVICE=cuda:14 python3 probes/thead_dense_p0_probe.py
--isolated --out probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json`
（stderr 尾部随 JSON `stderr_tail` 落盘）。

### 平台绑定结论（全部进各算子 PLATFORM.md）

1. **redispatch 键口径**: 委托实现的"借道原生"必须用**后端键 CUDA**
   redispatch——`CompositeExplicitAutograd` 落到 ATen 组合分解，与厂商
   kernel 累加序不同，半精度数值分化（bf16 layer_norm 差 **0.031** 实证;
   fp32 亦有 4.8e-7 差异）。CUDA 键与直调**逐位一致**（三 dtype 实证）。
2. **注册键口径**: `AutogradCUDA`（thead 范式, 自带反向）:
   - CUDA 基键注册会**覆盖**该栈挂在 CUDA 键上的 autocast 粘合
     （autocast_mode.cpp:169 同键覆盖告警实证）→ autograd 断链;
   - CUDA 键注册后 CUDA 键 redispatch **重入自身**（RecursionError 实证）;
   - AutogradCUDA 注册 + autograd.Function（forward=CUDA redispatch 下探
     完好厂商 kernel, backward=原生 *_backward 原语/解析式）全绿实证
     （七算子三层全过, framework 恒等/梯度对拍 diff=0）。
   - 平台边界: inference_mode 下 AutogradCUDA 零命中（known-issues #19.3）。
3. **PPU Triton 要点**: `tl.math.tanh` 不存在（erf 存在）→ 手写稳定
   tanh `1-2/(exp(2|x|)+1)`（known-issues #13 同款口径, IEEE inf 算术
   溢出安全）; `aten::gelu` 的 `approximate` 为 schema keyword-only
   （位置传参在 C++ boxed 层同样报 schema 不匹配）。
4. **native_layer_norm 形状平台分化**: mean/rstd 返回 **keepdim 形状**
   且恒 fp32（CPU 语义为去维形状）——值广播等价, 测试按 reshape 对拍。
5. **h2f 边界**: `_softmax(half_to_float=True)` 仅支持 Half 输入
   （bf16/fp32 报 "conversion is supported for Half type only"）——
   bf16/fp32 的 h2f 回退 fp32 域计算 + cast（数学等价）。
6. **softmax 重载集**: 本栈为 `int/Dimname/int_out`（**无 int_dtype**）;
   `Library.impl` 必须按 `softmax.int` 重载名绑定——按裸名 `softmax`
   绑定注册到无 schema 空壳, 调用永不命中（op 层实证）。

## 二、issue #56: `aten::_efficient_attention_forward` 真机证据

**认领信息（本单要求回报项 1）**: 本单由 FlagOS-OP thead-ppu 线认领;
智源侧在途实现对齐项（关联分支/PR、目标版本）**待智源侧回复**——
上游 PR flagos-ai/FlagGems#1700 已关闭（合并提交承接）, 需要智源侧
确认承接提交与目标版本。

**正确布局复跑（2026-11-27, PPU-ZW810E 卡 6, torch 2.10.0 / FlagOS dev 栈）**:

命令:
`PPU_PROBE_DEVICE=cuda:6 python3 probes/thead_dense_p0_probe.py --item efficient_attention`。
原始 JSON: `probes/out/thead_dense_p0_probe.json`。

探针契约: 数学输入保留 `[B,H,S,D]`，低层调用前 Q/K/V transpose 到
`[B,S,H,D]`；低层输出转回 BHSD 后按同一输入比较。seed=20261126。

- 代表用例 `B=2,H=4,S=64,D=32`、fp16、bias=None、dropout=0、
  `custom_mask_type=0`、`compute_log_sumexp=True`、默认 scale:
  **6 返回值齐备**；raw output shape `(2,64,4,32)`，BHSD 输出
  `(2,4,64,32)`；output err `3.5357e-4`，LSE err `4.7684e-7`；
  `max_seqlen=(64,64)`，与预期一致。
- LSE raw 契约为 `(B,H,S)`，本轮有效区全为 H=4，无 padding 区；
  philox seed/offset 均为 0-d `int64`。
- bias: `(B,H,S,S)` 通过且与 bias=None 同精度；`(1,1,S,S)` /
  `(B,1,S,S)` 被低层拒绝。**广播 bias 不在当前契约支持范围**，
  如目标模型依赖广播，需要另行包装扩展。
- 变体: 显式 scale、fp32、D=64、S=128 的 output 误差分别为
  `3.2258e-4`、`1.9670e-6`、`4.5228e-4`、`2.5064e-4`；S=128 的
  `max_seqlen=(128,128)`。`no_lse` 仅判 output，不判 LSE。

**目标镜像复跑（2026-11-28, PPU-ZW810E 卡 14, torch
2.11.0+v0.1.0.ppu2.1.0.oe / flagrelease_ppu_vllm024_gems_540:1012,
即 thead-ppu-c2 锁定镜像——issue 要求的「目标真武镜像」口径）**:

命令:
`PPU_PROBE_DEVICE=cuda:14 python3 probes/thead_dense_p0_probe.py
--item efficient_attention
--out probes/out/thead_dense_p0_probe_c2stack_2026-11-28.json`。
原始 JSON: `probes/out/thead_dense_p0_probe_c2stack_2026-11-28.json`。

结果与 dev 栈批次**逐项一致**（代表用例 output err
`3.5357e-4`、LSE err `4.7684e-7`、`max_seqlen=(64,64)`；变体矩阵
同值）——目标镜像上结论不变。

**边界取证（2026-11-28 首轮 + 2026-11-30 window 整数语义 + 2026-12-01
mask×window 矩阵, 同目标镜像, `--item
efficient_attention_boundaries`）**（回应评审「若目标模型依赖
broadcast bias / packed / mask / dropout 需按这些边界另行取证」;
原始 JSON:
`probes/out/thead_dense_p0_probe_boundaries_c2stack_2026-11-28.json`
→ `..._2026-11-30.json`（window 整数语义批次）→
`..._2026-12-01.json`（mask=1/2 × window 矩阵批次））:

| 边界 | 结果 | 证据 |
|---|---|---|
| packed 变长（cu_seqlens 3 段 [63,31,30]） | ✅ 可用, 逐段对照 fp32 sdpa err `4.8e-4`, `max_seqlen=(63,63)` 正确 | `packed_cu_seqlens` |
| custom_mask_type=1（causal） | ✅ 可用, vs fp32 sdpa causal err `1.1e-3`（fp16 量级） | `custom_mask_causal_1` |
| custom_mask_type=2（bottom-right） | ✅ 可用, 同精度 | `custom_mask_bottom_right_2` |
| dropout_p=0.1 契约 | ✅ philox seed/offset 0-d int64 且非零、两次调用输出随 RNG 推进、输出有限、**LSE 不受 dropout 缩放**（vs 无 dropout LSE err=0.0） | `dropout_p01` |
| `(B,H,S,S)` bias × causal 组合 | ✅ 可用, vs fp64 掩码参考 err `9.8e-4` | `bias_bh_causal` |
| **window_size（已测 mask=1/2 × w=8/32 四组, 2026-12-01, 全 fp64 参考）** | ❌ **所测配置下四组组合均与同 mask 无窗口输出逐位相同**（带状因果 fp64 参考误差约 0.73–2.96）→ 按上游语义（正窗口需与 causal mask 配合, kernel_forward.h），**所测配置下 window_size 未生效**; 目标模型依赖时需包装扩展 | `window_size.matrix`；完整原始 JSON: `probes/out/thead_dense_p0_probe_boundaries_c2stack_2026-12-01_fp64ref.json` |
| 广播 bias `(1,1,S,S)` / `(B,1,S,S)` | ❌ 低层拒绝（主项同款, 契约外） | 主项 `bias_1_1` / `bias_b_1` |

结论: 正确布局下，目标稠密代表形状**及 packed/mask/dropout/
bias×mask 组合边界均已有实现覆盖**（目标镜像实证），未构成新的
PPU 开发缺口。**window_size 参数被接受但在全部已测组合
（mask=0/1/2 × w=8/32）下静默忽略**（2026-12-01 矩阵实证——替代
2026-11-30 仅 mask=0 的记录与首轮"参数类型拒绝"记录）与**广播
bias** 未覆盖——若目标模型依赖这两项，需按建议范围（包装
`_scaled_dot_product_efficient_attention` 补齐）另行开发。

## 三、issue #57: CSR SpMM 原生缺口证据

| # | 事实 | 取证 |
|---|---|---|
| 1 | `torch.sparse.mm` fp32 暖进程可用（err 8.6e-6） | 首轮组合探针 |
| 2 | fp16 路径稳定报 `cusparseSpMM_bufferSize: function is not implemented` | 同上 |
| 3 | fp32 **冷进程首发**同样报 cusparse 缺口（lazy-init 不稳定） | 隔离探针 #2 |
| 4 | 组合探针进程级 **C++ abort**（returncode -6, terminate called, 不可捕获） | 隔离探针 #3 |
| 5 | `aten::_sparse_mm` 直调 fp32 可用（err 8.6e-6） | 首轮组合探针 |

结论: 原生 CSR SpMM 路径在 PPU 栈**不可用作生产**（不稳定 + fp16 缺口 +
进程级崩溃）→ 按 issue #57「存在可复现缺口」分支自建:
**ops/spmm** = index_add 组合实现（fp32 累加, 与 Torch-FL 训练链路的
index_add 回退同构）, 注册 `aten::_sparse_mm`（torch.sparse.mm 入口;
torch.spmm=torch.mm 别名保留稠密行为不注册）, 三层测试全绿
（含 N=64/512 台账对照尺寸、空行/重复列索引/无序索引边界、反向 dB）。

**证据挂接（评审 2026-11-26 第 3 点）**: 表内 1/2/5（暖进程可用、
fp16 缺口、`_sparse_mm` 直调）与 3/4（冷进程缺口、进程级 abort,
returncode + stderr 尾部由 `--isolated` 落 JSON `stderr_tail` 字段）
来自首轮/隔离探针批次（dev 栈）。**2026-11-28 已在 thead-ppu-c2
锁定栈（目标镜像）全量隔离重采并入库**:
`probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json`——
`sparse_mm` 项在目标镜像**同样复现 C++ abort**
（`terminate called after throwing an instance of 'char const*'`,
returncode -6, stderr 尾部入库）, 原生不可生产结论在目标镜像成立。
已落库替代证据见 PR #60 分支 `feat/ppu-spmm-57` 的
`ops/spmm/PLATFORM.md`（缺口登记）、`reports/test-report.md` 与
`reports/accuracy.md`（自建路径真机验证）, `script/bench_perf.py` 的
JSON（native/direct/fp64 三方对照, 含冷启动重试观测）。复采命令:
`PPU_PROBE_DEVICE=cuda:14 python3 probes/thead_dense_p0_probe.py
--item sparse_mm --isolated`（逐 dtype × 逐入口冷/暖双调, 见
probe_sparse_mm）。

Gowalla 训练端到端（Torch-FL + FlagScale 全链路）待训练环境后按
issue 验收段补 C2（runbook: PR #60 分支 `ops/spmm/reports/gowalla-c2-runbook.md`）。

## 四、交付状态汇总

| 算子目录 | 三层测试 | 黄金 | 文档 | catalog |
|---|---|---|---|---|
| ops/gelu | ✅✅✅ | ✅（script 三件套） | ✅ | ✅ |
| ops/linear | ✅✅✅ | ✅（script 三件套） | ✅ | ✅ |
| ops/layer_norm | ✅✅✅ | 待生成 | ✅ | ✅ |
| ops/native_layer_norm | ✅✅✅ | 待生成 | ✅ | ✅ |
| ops/matmul | ✅✅✅ | 待生成 | ✅ | ✅ |
| ops/softmax | ✅✅✅ | 待生成 | ✅ | ✅ |
| ops/_softmax | ✅✅✅ | 待生成 | ✅ | ✅ |
| ops/spmm | ✅✅✅ | 待生成 | ✅ | ✅ |
| #56 _efficient_attention_forward | 证据回报（正确布局复跑: 已有实现覆盖; packed/mask/dropout/bias×mask 边界在目标镜像亦覆盖, window_size/广播 bias 契约外——见 §二） | — | 本报告 | — |

C2（真实引擎 baseline/injected 双跑）: thead-ppu-c2 锁定栈于
2026-11-28 在本机可用（flagrelease_ppu_vllm024_gems_540:1012,
check_env OK）——七算子 C2 已按 A1 基键 CUDA 直调注入完成双跑并
PASS（见 PR #59: ops/<op>/reports/e2e_vllm_c2_thead-ppu-c2.json）。
本轮 dev 栈交付为 C1 口径（framework 层 mini consumer 恒等/梯度对拍,
见各 test/framework_level.py 输出）。
