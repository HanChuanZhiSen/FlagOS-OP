# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 分形态组合反向） |
| 反向覆盖 | 2D@2D / ND@2D / 2D@ND(广播) / ND@ND 同批 / 批广播求和还原 / 1D reshape |
| Triton GEMM | 不自研——PPU `tl.dot` 精度降级（64³ rel≈7e-4, sdpa §3c）, GEMM 是厂商库强项 |
| 公共目录 | PR #35（P800）/ PR #53（MLU590）在途, 合入按 MERGE.md 七步; PPU 范围不互相推广 |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `matmul_ppu_direct`:
  按 ATen LinearAlgebra::_matmul_impl 逐条复刻内核分派
  （`_matmul_route`: 1D×1D→dot / 2D×1D→mv / 1D×2D→unsqueeze(0).mm().squeeze_
  / 2D×2D→mm / should_fold 折叠（含 transpose 向、梯度内存优化分支、
  连续性检查）→ mm/mv / 其余广播 → expand+reshape+bmm）。
- **逐位一致实证**: CPU 单测 15 形态矩阵逐位对拍 torch.matmul
  （tests/unit/test_dense_direct_route_cpu.py, CI 常驻）; 本栈真机 2D/3D/
  广播批逐位一致。
- **引擎消费口径**: vLLM 引擎前向（tiny-Llama/tiny-GPT-2）不自然调用
  aten::matmul（注意力经 vendor 后端路由, 线性层走 aten::linear 的
  addmm/mm 分解）→ C2 证据为**引擎内定向消费探针**（A1_ENGINE_PROBE_OPS,
  与 sdpa_math grad probe 同款进程内探针先例）: 真实激活形态、
  baseline/injected 逐位对照; 模型前向消费待具备手工 attention 的
  consumer 模型（如目标模型接入）后补跑。
- **边界**: dot/mv/mm/bmm 均非本批交付集——基键直调无族内交叉计数;
  生产注册仍 AutogradCUDA。
