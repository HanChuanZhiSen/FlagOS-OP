# Gowalla 训练链路 C2 runbook（issue #57 验收段）

- 状态: **待训练环境**（本 runbook 即接环境后的执行清单; 2026-11-28 整理）
- 交付实现: `ops/spmm` index_add 组合实现（fp32 累加）, 注册 `aten::_sparse_mm`
- 已完成: 实现范围 1-2（调用点映射 + CSR×dense 路径 + 三层测试 + C1）;
  本文覆盖其余项——真实训练双跑、峰值显存、原始训练日志

## 0. 前置事项（接环境前必须闭环）

| # | 事项 | 依据 |
|---|---|---|
| 1 | **台账 CSR boxing 找回**: 台账标注平头哥"我方已开发"CSR boxing 并做过训练测试, 代码提交与报告链接**待补**（issue #57 原文）。找回后与 `ops/spmm` 做同图同种子对照, 按 issue「优先接入已有 CSR boxing, 保留现路径作对照」裁定默认路径 | issue #57 交付与验收段 |
| 2 | 训练栈就位: Torch-FL（CSR 注册侧）+ FlagScale 训练链路——**当前 thead-ppu-c2 容器不含**（`import torch_fl / flagscale` 均缺席, 2026-11-28 核实） | 本机核实 |
| 3 | Gowalla 数据集与图配置（节点数/特征宽度/稀疏度）+ 训练脚本版本锚定（commit/数据版本入证据） | issue 验收段 |
| 4 | **训练源码实际调用位置——尚未定位训练脚本**（评审 2026-11-30 第二轮采纳表述）: 公开源码检索（GitHub code search, 2026-11-30）——Torch-FL 仅含 CSR **结构面**注册与 dispatch 测试（`csrc/aten/sparse_csr_ops.cc`、`tests/integration/ops/test_sparse_csr_dispatch.py`; SpMM 值内核与 `torch.sparse.mm(reduce=...)` 显式标注"不在其范围"）, FlagScale 仓库无 `sparse.mm`/Gowalla 命中 → **尚未定位训练脚本**; 需训练链路提供方补充训练仓库/可访问脚本版本、稀疏乘法实际调用位置与 Gowalla 数据及配置版本; 获得后按 §1.2 的接入规则执行（`torch.spmm` 路径需在稀疏调用位置接入并保留稠密 `mm` 行为）; 历史 CSR boxing 提交与测试报告找回后关联 #57 | 本节检索记录 |
| 5 | **公开可参考实现（评审 2026-11-30 第三轮第 2 点指引）**: LightGCN-PyTorch（gusye1234）的 Gowalla 训练——调用链 `code/dataloader.py getSparseGraph()`（dok 建图 + D^-1/2·A·D^-1/2 归一化 → **COO** 图, `torch.sparse.FloatTensor`）→ `code/model.py computer()` 每层 **两处 `torch.sparse.mm`**（split 与非 split 分支）; 数据集随仓库分发（`data/gowalla/`: train/test/user_list/item_list + **s_pre_adj_mat.npz 预归一化邻接**）。正式验收仍以提供方真实训练入口与实际 dispatch 为准 | LightGCN-PyTorch @947ca2b |

## 0.6 接入预演（2026-11-30 首轮 + 2026-12-01 全量指标/计数断言, 真武 cuda:14, 真实 Gowalla 图）

按评审建议将 LightGCN-PyTorch 的 Gowalla 图（合并重复项后的归一化
邻接）转成 CSR 做接入预演（`research/gowalla/gowalla_rehearsal.py`,
隔离进程取证; 脚本子命令 `run`×3 + `compare`, 固定 seed 20261130）:

| 项 | 值 |
|---|---|
| 图 | s_pre_adj_mat.npz → torch CSR **(70839, 70839)**, **nnz 1,620,256** |
| dtype | values **float32**; crow/col 构造为 int64（scipy indptr/indices 原生 int32——接入时需显式转换, 索引 dtype 边界见 PLATFORM） |
| 嵌入 | (70839, 64) fp32（seed 20261130 固定） |
| native CSR（隔离进程） | ✅ 可用（暖进程; 冷启动 abort 风险仍按 §5 口径取证） |
| **COO（训练原生形态）** | ✅ 与 native CSR **逐位一致**（coo_vs_native_bitwise=true）——训练原形态经本 PR guard 走原生回退, **不消费 CSR 交付** |
| injected（CSR 交付实现） | ✅ vs 原生**全量输出** max_abs_err **6.85e-7** / max_ref_abs 1.40 / **relative_linf_err 4.89e-7**（GEMM 档 5e-2 内, fp32 累加序噪声） |

**全量指标与元数据归档**: `research/gowalla/rehearsal_comparison_fp32.json`
——含 max_abs_err / max_ref_abs / relative_linf_err、三路输出 shape/dtype、
图形状/nnz/索引与值 dtype、数据文件 sha256、设备/Torch/仓库 commit、
seed 与完整命令（评审 2026-11-30 第三轮第 1 点: 原脚本仅存 `[:2,:4]`
而 runbook 写全图结论——已改为**对完整输出计算**并归档; 输出张量
results/*.pt 为本地产物不入库）。

**交付计数脚本内断言**（评审第三轮第 2 点; 计数文件变量名以
register.py 实际实现为准 `A1_SPARSE_MM_COUNT_FILE`, pid 分片）:
injected 路径断言 `count_file_hits > 0`（实测 hits=1, counter_n=1）,
读数失败即脚本失败退出非 0; native/coo 基线不注册 → 无计数文件
（基线不命中交付计数）。结果: `results/scalars_*.json`。

**接入结论**: LightGCN-PyTorch 训练原生形态为 COO → 默认不消费 CSR
交付（guard 正确回退原生）; **接入需将图 `.to_sparse_csr()` 转换**
（预演证明: 转换后交付实现 vs 原生全图 rel_linf 4.89e-7, 可行）, 或
扩展交付实现支持 COO 输入（范围商定后另行评估）。产物:
`research/gowalla/rehearsal_comparison_fp32.json` + 预演脚本 +
scalars（数据文件不入库——来源与 sha256 见 comparison JSON）。

## 0.5 兼容性修复（2026-11-30, 评审第 1 点落地）

- **注入范围收窄**: 注册 impl 仅对 **CSR** 输入进入交付实现; 非 CSR（COO
  等）redispatch 回后端键原生——注册前可运行的 COO × dense 不因注册
  而破坏（此前接管整个 `aten::_sparse_mm`, COO 报 "expects a CSR
  sparse tensor", 评审 CPU 等价注册复现）。回归:
  `tests/unit/test_spmm_input_guard_cpu.py`（COO 前向/梯度与原生逐位
  一致 ×2 + 布局分类 + 非 PPU 显式报错）。
- **混 dtype 显式报错**: CSR 与 dense **显式比较 dtype**（此前两侧各自
  查白名单, fp32 CSR 配 fp16 dense 被静默接受）, 与原生混 dtype 报错
  口径一致; 负例回归 ×2（fp32 CSR+fp16 dense 及反向）。

## 1. 调用点映射（实现范围 1, 已完成并断言）

| 入口 | 行为 | 验证 |
|---|---|---|
| `torch.sparse.mm` | 默认入口绑定 **`aten::_sparse_mm`** → 注入注册该原语 | op 层拦截断言 |
| `torch.spmm` | **`torch.mm` 的别名**（→ `aten::mm`）——稠密行为保留, **不注册** | op 层 `dense_mm_untouched` 断言 |
| Torch-FL CSR 面 | 注册于 `SparseCsrPrivateUse1`（`SparseCsrflagos`）key: 结构查询 + `empty.memory_format`/`clone`/`copy_` 等结构操作 + **`addmm.out`（compressed-sparse 操作数）** | 上游源码 `csrc/aten/sparse_csr_ops.cc`（flagos-ai/Torch-FL @892432b） |
| Torch-FL SpMM 计算路径 | `addmm.out` → DeviceBoxingGuard（操作数重标 CUDA）→ `at::native::addmm_out_sparse_compressed_cuda` → **cuSPARSE SpMM**——与探针观测的原生缺口**同源**（`cusparseSpMM_bufferSize: function is not implemented` + 冷进程 C++ abort） | probes §三 + C2 栈重采（下） |
| 训练链路 `index_add` 回退 | 与本交付的 index_add 组合实现同构（COO gather + fp32 累加） | `ops/spmm/PLATFORM.md` |

**原生缺口在目标镜像复现**（2026-11-28, thead-ppu-c2 锁定栈 torch
2.11.0）: 隔离探针 `sparse_mm` 项 C++ abort
（`terminate called after throwing an instance of 'char const*'`,
returncode -6）——原始 JSON
`probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json`
（PR #61 分支, `stderr_tail` 入库）。**原生路径在 C2 栈同样不可作生产**。

## 2. C2 栈补充验证（2026-11-28, 已完成）

交付路径在 C2 锁定栈（torch 2.11.0, 与 dev 栈 2.10.0 不同大版本）三层复跑:

```bash
cd ops/spmm && CUDA_VISIBLE_DEVICES=6 SPMM_TEST_DEVICE=cuda:0 \
  python3 example.py thead-ppu
# => kernel/op/framework 3/3 PASS; baseline_calls=0, injected_calls=10,
#    spmm_calls=10; out_diff 2.2e-8, 传播 diff 5.8e-10,
#    grad_diff [1.5e-11, 2.2e-11]（2 层 GCN 特征传播 consumer, fp32 4k 节点）
```

## 3. 训练双跑步骤（接环境后执行）

```bash
# ① 环境锁定: 训练镜像的 torch/FlagScale/Torch-FL 版本写入
#    configs/env/（新 profile 或 thead-ppu-c2 追加 notes）, check_env 复核
python3 scripts/check_env.py --device thead-ppu-c2

# ② baseline 双跑（不注入）: 原训练链路（CSR boxing 或 index_add 回退）
# ③ injected 双跑: A1 注入 aten::_sparse_mm + 计数
#    计数口径与七算子 C2 相同（pid 分片 + run_id 防串算）:
#    FLAGOS_C2_COUNT_DIR / A1__SPMM 侧计数文件 → 逐训练 step 断言 SpMM 命中
# ④ 固定: 同图 / 同特征宽度 / 同种子 / 同训练超参, 双跑各一次完整收敛
# ⑤ 采集（每跑落盘, 目录 ops/spmm/reports/gowalla_c2_<date>/）:
#    - SpMM 命中计数（逐 step, hit_times 归因窗口）
#    - loss 曲线 / 收敛指标（双跑对照）
#    - 训练步耗时（同步口径, docs/performance-regression.md）
#    - 峰值显存 torch.cuda.max_memory_allocated()（baseline vs injected;
#      index_add 路径的 nnz × 特征宽度临时张量对照——PR 评审第 3 点）
#    - 原始训练日志（stdout/stderr 全量, 不裁剪）
# ⑥ 原生冷启动失败对照: 接入后路径 + 原生路径（可运行时）同图对照,
#    原生失败时附隔离进程 returncode 与 stderr（--isolated 口径）
```

## 4. 判卷与断言（预先声明, 依据 docs/acceptance.md）

- 数值: 注入路径 vs 回退路径/参考 **5e-2 rel GEMM 档**（乘加放大形态,
  fp64 独立参考——PR 评审已确认口径）。
- 消费: injected 每 epoch SpMM 命中 > 0 且逐 step 断言; baseline 命中 = 0。
- 一致性: 双跑 loss 曲线逐 step 对照（训练随机性来自数据顺序/RNG——种子
  固定后应逐位一致; 厂商后端非确定性时按 docs/testing.md 断言策略记录容差）。
- 证据等级: 训练链路双跑属 **C2**（真实消费方）; 本 C2 栈三层复跑
  （§2）为 C1 口径补充, 不替代训练 C2。

## 5. 边界与回退

- 默认注入路径 = index_add 组合实现（原生不稳定 + fp16 缺口 + 进程级
  abort, dev/C2 双栈实证）; **原生 cusparse 修复后可回切**（性能分册
  如实记录: 原生 fp32 暖进程更快但不可靠）。
- CSR boxing 找回后若可用: 同图同种子对照裁决, 更快者作默认, 另一路径
  保留为对照（issue「保留现路径作对照」）。
