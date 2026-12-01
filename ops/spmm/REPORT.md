# 算子总体报告: spmm（aten::_sparse_mm）

> 交付批次: issue #57（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · index_add 组合自建 | kernel/thead_ppu.py + kernel/torch_level.py | index_add 组合自建（COO gather + fp32 累加; COO 组合反向） | ✅ |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C1**（framework 层 mini consumer 基线/注入双跑, 恒等/梯度对拍;
  mini consumer 只能支撑 C1——docs/testing.md 证据等级表）。
- **C2 补充验证（2026-11-28, thead-ppu-c2 锁定栈 torch 2.11.0）**: 三层
  全绿复跑（kernel/op/framework 3/3 PASS; baseline_calls=0 /
  injected_calls=10; out_diff 2.2e-8, grad_diff ~1e-11, 2 层 GCN
  consumer）——交付路径在目标镜像大版本（2.10→2.11）下行为一致。
  C2 栈上原生 CSR SpMM 缺口同步复现（隔离探针 C++ abort rc=-6, 原始
  JSON 见 PR #61 分支 probes/out/thead_dense_p0_probe_full_c2stack_
  2026-11-28.json）。
- **C2（Gowalla 真实训练双跑）**: 待训练环境。执行清单见
  [gowalla-c2-runbook.md](reports/gowalla-c2-runbook.md)（调用点映射/
  环境/双跑步骤/判卷口径/采集清单; Torch-FL + FlagScale 训练栈不在
  当前容器——2026-11-28 核实 `torch_fl`/`flagscale` 均缺席）;
  按验收标准 C2 合并门禁清单执行, 完成前不写「C2 成立」。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。
