# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带反向） |
| mean/rstd 形状 | PPU 原生返回 **keepdim 形状**（(16,1) vs CPU (16,)）且**恒 fp32**（半精度输入亦然）——值广播等价, 测试 reshape 对拍 |
| 反向 | `aten::native_layer_norm_backward`（真机可用, 2026-11-25 卡6） |
| 配对 | 与 ops/layer_norm 一一对应（公开 API 消费原语, op 层第 1b 步取证） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身（本栈复现）; 本算子为**原语**,
  两条备选直调路径真机排除:
  1. CE 键集 redispatch → ATen 组合分解与厂商 kernel **不逐位**
     （三 dtype + 非连续实证）——不可用;
  2. ``Library.impl`` 无法单独绑定 ``.default``（"default is not a
     legal overload name"）; 裸名绑定连 ``.default`` 一并拦截 → 直调
     内部无法再达原生（RecursionError）。
- **采用口径**: 只绑 ``native_layer_norm.out`` 重载（softmax.int 同款
  重载名绑定）: ``.default`` 保持原生（消费不中断, 逐位一致）, ``.out``
  由直调 impl 借道原生 ``.default`` 后写回——无回环。
- **消费计数归属**: 引擎链路 engine → aten::layer_norm（注入）→
  native_layer_norm.out（注入）→ 厂商 kernel——双入口同链路, 命中分别
  计数（tiny-GPT-2 前向 95 次）; 直接 ``.default`` 消费为原生直通
  （基键口径边界, 如实登记）。
- **边界**: 生产注册仍 AutogradCUDA。
