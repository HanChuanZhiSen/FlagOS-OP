# 算子总体报告: _softmax（aten::_softmax）

> 交付批次: issue #55（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · native 委托 | kernel/thead_ppu.py + kernel/torch_level.py | 原生委托（原语 + 解析反向; h2f 仅 Half 边界回退） | ✅ |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: _softmax: native @ cuda:6 24 / 24 PASS, worst=6.104e-05 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C2-routing-boundary**（引擎消费在案但非生成阶段完整消费; 真实 vLLM EngineCore 双跑 2026-11-28, thead-ppu-c2
  锁定栈 flagrelease_ppu_vllm024_gems_540:1012, check_env OK; A1 基键
  CUDA 直调注入——inference_mode 下 AutogradCUDA 零命中
  （known-issues #19.3）, 基键直调机制见 kernel/*_ppu_direct 与
  PLATFORM.md）。
- C2 证据（**C2-routing-boundary**, 评审 2026-11-30 第二轮第 1 点）:
  `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer token 逐位一致;
  引擎前向命中 tiny-Llama 4 + tiny-GPT-2 4（softmax 直调显式 .out 成对
  计数）——位于 **warmup 前向**（EngineCore worker, 真实张量）;
  **生成窗口命中 = 0 如实归因**: vLLM v1 采样路径 gumbel/log_softmax
  不经 aten::softmax（贪心与有种子温度采样均验证无生成命中）——完整
  C2 待生成阶段真实消费 softmax 的 consumer（如 spec-decode rejection
  sampler）; 采集脚本 `scripts/dense_c2_collect.py`）。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。
