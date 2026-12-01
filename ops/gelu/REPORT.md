# 算子总体报告: gelu（aten::gelu）

> 交付批次: issue #55（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · Triton 自研 | kernel/thead_ppu.py | Triton 自研（#11 device 上下文 / #15 不适用[无归约] / geluFIX 写法规约） | ✅ |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C2**（真实 vLLM EngineCore 双跑 2026-11-28, thead-ppu-c2
  锁定栈 flagrelease_ppu_vllm024_gems_540:1012, check_env OK; A1 基键
  CUDA 直调注入——inference_mode 下 AutogradCUDA 零命中
  （known-issues #19.3）, 基键直调机制见 kernel/*_ppu_direct 与
  PLATFORM.md）。
- C2 证据: `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer:
  tiny-Llama + tiny-GPT-2; 注入前后 token 逐位一致; 引擎前向命中
  （**累计**）tiny-GPT-2 38——生成窗口 34 + warmup/收尾 4; 采集脚本
  `scripts/dense_c2_collect.py`——含双跑原始 token、按 PID/窗口三段
  归因、模型与提交版本归档）。
- **实测默认路由落地（评审 2026-11-30 第 4 点）**: 仅连续 + 半精度 +
  numel ≥ 8192²（实测获胜边界）进 Triton; 其余形状生产口径走原生
  （kernel/triton_level.py `_ROUTE_NUMEL_MIN`）。非连续输入
  `contiguous()` 后进 Triton（逐元素值不变 → 与原生逐位一致; 移除
  "非连续走回退"——基键注入下会同键重入, 评审 CPU 等价注册复现）。
  基键（C2 注入）注册下路由关闭, 支持的 dtype 全量走 Triton
  （回退的 CUDA redispatch 会重入自身）; 不支持的 dtype 显式报错。
  backward 同口径（无回退触发时 Triton; 触发时生产回退/基键报错）。
- **FlagFix 负尾判据升级（评审 2026-11-30 第 4 点）**: 双区判据——
  原值区（|x|≥6.07, fp32 erf 公式饱和, 官方 fp32 语义同为 ±0）按官方
  语义对拍 + 饱和项披露（附 fp64 量级）; **可表示区变体（x/8）**用
  fp64 相对误差 < 1e-5 + 全零检出（此区置零可检出——突变自检:
  全零替代 rel_err=1.0 → FAIL）。8/8 PASS（2026-11-30 cuda:10）:
  原值区 4/4 official_match=True; 可表示区 rel_err ≤ 4.4e-6。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。
