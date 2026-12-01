# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带反向） |
| 反向 | `native_layer_norm_backward` 原生委托（真机可用; 该栈未暴露 `layer_norm_backward` Python 绑定, 层语义同式） |
| forward | 借道 `aten::native_layer_norm` 三元组（mean/rstd 供反向; 与公开 API 语义一致） |
| 边界 | inference_mode 零命中（#19.3） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `layer_norm_ppu_direct`:
  成对委托原生 `aten::native_layer_norm`——并**显式走 `.out` 重载**:
  同进程注册 ops.native_layer_norm（C2 全量注册）时该调用落入其
  `.out` 基键直调 → **双 ATen 入口同链路消费, 命中分别计数**
  （engine → aten::layer_norm（注入）→ native_layer_norm.out（注入）→
  厂商 kernel）; native_layer_norm 未注册时直达原生 `.out`（逐位一致）。
- **逐位一致实证**: 本栈真机 layer_norm ≡ native_layer_norm[0]
  （成对委托依据, 三 dtype）; C2 引擎双跑 token 逐位一致
  （tiny-GPT-2 引擎前向 95 次命中, nn.LayerNorm 自然消费）。
- **边界**: 生产注册仍 AutogradCUDA; 基键口径仅 C2 注入子进程。
