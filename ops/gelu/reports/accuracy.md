# 精度分册: gelu（2026-11-25/27）

## 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）
- 参考改为独立 fp64；FlagFix 负尾反例用
  `python3 script/check_accuracy.py --impl triton --device cuda:6 --flagfix-replay`
  逐项重放，`none/tanh × forward/backward` 分别记 PASS/FAIL。

## FlagFix 负尾重放（真机 cuda:6, 2026-11-27）

```
none/forward:   PASS err=3.730008302e-09
none/backward:  PASS err=6.138343167e-10
tanh/forward:   PASS err=4.160485151e-11
tanh/backward:  PASS err=3.884027822e-10
[gelu:triton@cuda:6] flagfix 4/4 PASS
```

判定使用独立 fp64 参考；`+inf` 仍作为 observed，不计 PASS。

### 判据升级与置零突变回归（2026-11-30 第二轮第 3 点, head 8878bf0）

复审指正: 原始负尾 backward 分支误用前向输出作官方参考——官方梯度
max≈2.98e-8 被 atol=1e-7 吸收, 全零梯度被放过。修正: backward 官方
参考改为 `aten::gelu_backward`（与 F.gelu autograd 等价）, 判据按
参考量级设定（atol = max|官方梯度| × 1e-5）; **置零突变回归内置脚本**
（none 路径官方梯度非零 → 全零必检出; tanh 路径官方梯度 fp32 饱和
为 0 → 如实跳过披露）; 新增可表示区变体（x/8, 4 项）。

复现命令（真武 cuda:10, 2026-11-30, 采集代码 SHA 8878bf0）:
```
CUDA_VISIBLE_DEVICES=10 python3 script/check_accuracy.py \
  --flagfix-replay --impl triton --device cuda:0
```
逐项输出:
```
FLAGFIX none/forward:  PASS official_match=True  tol=1.000e-07  rel_err=1.000e+00 abs_err=3.730e-09 all_zero=True  saturated_fp64_nonzero=2
FLAGFIX none/backward: PASS official_match=True  tol=2.325e-13  rel_err=2.712e-02 abs_err=6.138e-10 all_zero=False saturated_fp64_nonzero=8
FLAGFIX tanh/forward:  PASS official_match=True  tol=1.000e-07  rel_err=1.000e+00 abs_err=4.160e-11 all_zero=True saturated_fp64_nonzero=1
FLAGFIX tanh/backward: PASS official_match=True  tol=1.000e-300 rel_err=1.000e+00 abs_err=3.884e-10 all_zero=True saturated_fp64_nonzero=1
FLAGFIX MUTATION none: 官方梯度 max=2.980e-08 tol=2.980e-13 → 全零梯度检出=True（必须 True）
FLAGFIX MUTATION tanh: 官方梯度全零（fp32 tanh 饱和）——置零与官方语义不可区分, 突变检查跳过（披露）
FLAGFIX MUTATION zeroed-gradient: detected=True
FLAGFIX-REPR none/forward:   PASS rel_err=2.966e-07 abs_err=3.421e-08 all_zero=False
FLAGFIX-REPR none/backward:  PASS rel_err=4.384e-06 abs_err=3.576e-08 all_zero=False
FLAGFIX-REPR tanh/forward:   PASS rel_err=2.016e-07 abs_err=2.602e-08 all_zero=False
FLAGFIX-REPR tanh/backward:  PASS rel_err=1.894e-06 abs_err=4.221e-08 all_zero=False
[gelu:triton@cuda:0] flagfix 8/8 数值检查通过（另有 zeroed-gradient 突变自检 detected=True；可表示区 4 项为独立记录）
```

口径说明: 原值区（|x|≥6.08）fp32 erf 公式饱和, 官方 fp32 语义同为 ±0
（实测官方 CPU 8/8 全 ±0）——置零在该区与官方不可区分, 以官方语义
对拍 + 饱和项 fp64 量级披露; 可表示区变体（x/8）承担置零检出。
forward rel_err=1.0 为"fp32 输出 0 vs fp64 参考 -3.7e-9"的饱和项
披露, 官方 fp32 语义一致。

## 黄金校验（真机 cuda:6）

```
triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04
```

## 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp64 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（无（逐 elementwise））以独立高精度参考判卷, 消除累加序噪声。

## 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。
