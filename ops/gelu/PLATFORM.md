# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带解析反向; inference_mode 零命中 = #19.3 边界） |
| Triton tanh | PPU triton 3.6.0 `tl.math` **无 tanh**（erf 有）→ 手写稳定 tanh `1-2/(exp(2\|x\|)+1)`（#13 同款, IEEE inf 算术溢出安全） |
| schema | `approximate` 为 **keyword-only**（位置传参在 C++ boxed redispatch 层同样报错） |
| 非有限值 | `gelu(+inf, none)`: 官方 CPU=NaN（golden 锚）vs 设备 erf 公式=+Inf——不定式两种合法 IEEE 解释, INFO case 不硬判（gen_golden 注） |
| FlagFix #5867 | 修复对象=ascend 后端 CANN pow 查表（geglu/gelu_and_mul/gelu.py）; **平台边界=昇腾**; PPU 不消费 CANN libdevice, 不可复现; 迁移的是写法规约（fp32 显式常量/无 int 指数）; 真武验收按本算子三层+黄金独立完成 |
| 性能 | `1.08–1.10×` 仅限 8192×8192 半精度（复跑 fp16=1.082×, 历史 JSON bf16=1.098×）; 小形状/4096×4096/fp32 走 native |

---

## 实测默认路由与回退（评审 2026-11-30 第 4 点落地）

- **路由**: 连续 + 半精度（fp16/bf16）+ numel ≥ 8192² → Triton;
  其余（小形状、fp32、4096² 及未测区间）→ 原生。依据
  reports/performance.md 实测: 8192² 半精度 1.088–1.102× 获胜,
  4096² 0.458–0.906×、小形状 ~0.147× 慢于 native。阈值取实测获胜
  边界（保守）; 中间区间补测后可调。
- **非连续**: `contiguous()` 后进 Triton（逐元素值不变, 输出与原生
  逐位一致）。原先"非连续走回退"已移除——基键（C2 注入）注册下
  回退的 CUDA redispatch 会重入自身（评审 CPU 等价注册复现）。
- **基键注入口径**: 路由关闭, 支持 dtype 全量 Triton（无双跑数值
  分化——C2 双跑 token 逐位一致）; 不支持的 dtype/形状显式报错防回环。
- **生产注册（AutogradCUDA）**: 回退 = CUDA redispatch → 原生
  （无重入——CUDA 键非本注册）。

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 本算子生产 impl 即自研 Triton kernel（无 aten::gelu redispatch）→
  基键 CUDA 注册**无回环**, 无需独立直调 impl（其余六个委托型算子的
  基键直调差异见各自 kernel.<op>_ppu_direct / PLATFORM.md）。
- C2 引擎双跑 token 逐位一致（tiny-GPT-2 前向 38 次命中, gelu MLP
  自然消费）; 生产注册仍 AutogradCUDA。
