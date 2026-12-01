# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 组合反向） |
| redispatch 键 | **后端键 CUDA**（CompositeExplicitAutograd 落组合分解, 累加序不同 → 半精度分化, bf16 LN 差 0.031 同源实证） |
| 反向 | 组合式（gW / Wᵀg / bias 求和; aten::matmul 组合, 无同键递归） |
| 边界 | inference_mode 零命中（#19.3）; 3D batched no-bias bf16 err 1.5e-5 |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- **为什么需要**: 真实 vLLM EngineCore 前向运行在 `torch.inference_mode()`,
  `AutogradCUDA` 注册零命中（known-issues #19.3）→ C2 注入必须用**基键
  CUDA**; 而基键注册后 `linear_ppu` 的同名 CUDA redispatch 重入自身
  （RecursionError, 本栈复现）→ 基键口径使用 `linear_ppu_direct`:
  按 ATen LinearAlgebra 复刻原生分解（常规形态 reshape 2D + `addmm`/`mm`;
  weight 1D → `mv`/`dot`; 末维不匹配 → `matmul(input, weight.t())` 组合,
  同进程注册 ops.matmul 时路由到 matmul 交付, 族行为）。
- **逐位一致实证**: 本栈 torch 2.11.0 真机: 2D/3D/1D 输入/无 bias/
  1D weight 全部与原生逐位一致; C2 引擎内自检 143 次调用
  （A1_LINEAR_SELFCHECK）max|diff|=0.0（含 bf16——tiny-GPT-2 实际运行
  dtype 为 bf16）。
- **边界**: 基键注册覆盖该栈挂在 CUDA 键上的 autocast 粘合
  （autocast_mode.cpp 同键覆盖告警）→ 仅用于 C2 注入子进程（推理消费）;
  生产注册仍 AutogradCUDA。原生 `aten::linear` 为 CompositeImplicitAutograd
  组合（本栈无独立 CUDA kernel）。
- **引擎证据**: `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer
  token 逐位一致 + 命中计数）。
