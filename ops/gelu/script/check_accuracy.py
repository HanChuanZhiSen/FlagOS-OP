#!/usr/bin/env python3
"""gelu 黄金精度校验: 读 goldendata/data → 按容差判定（issue #55 要求 3）。

用法:
  python3 script/check_accuracy.py --impl triton --device cuda:6   # 自研（真机）
  python3 script/check_accuracy.py --impl native --device cuda:6   # 原生对照
  python3 script/check_accuracy.py --impl torch   --device cuda:6  # torch 级对照
  python3 script/check_accuracy.py --impl triton                   # CPU 自检
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

FLAGFIX_NEGATIVE_TAIL_X = [
    -6.076588153839111,
    -8.665115356445312,
    -8.432293891906738,
    -9.163774490356445,
    -9.992857933044434,
    -12.862730979919434,
    -7.933973789215088,
    -11.059422492980957,
]

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--impl", choices=["triton", "native", "torch"],
                    default="triton")
    ap.add_argument("--device", default=None,
                    help="设备（如 cuda:6）; 缺省 CPU 自检")
    ap.add_argument("--flagfix-replay", action="store_true",
                    help="按 none/tanh × forward/backward 重放 FlagFix 负尾反例")
    args = ap.parse_args()

    ref_mod = _load("gelu_reference", "reference.py")
    if args.impl == "triton":
        impl_mod = _load("gelu_triton", "kernel/triton_level.py")
        # 内核级判卷用 _triton_gelu（无路由的 Triton 计算本体）: 重放/
        # 黄金验证的是 kernel 数值; 路由（大形状半精度才进 Triton）由
        # 注册入口与引擎级证据覆盖
        fwd = impl_mod._triton_gelu
        bwd = impl_mod.gelu_backward_triton
    elif args.impl == "native":
        impl_mod = _load("gelu_ppu", "kernel/thead_ppu.py")
        fwd, bwd = impl_mod.gelu_ppu, impl_mod.gelu_backward_ppu
    else:
        impl_mod = _load("gelu_torch", "kernel/torch_level.py")
        fwd, bwd = impl_mod.gelu_torch, None

    dev = torch.device(args.device) if args.device else torch.device("cpu")
    if args.device:
        torch.cuda.set_device(dev)

    if args.flagfix_replay:
        replay_passed = replay_failed = 0
        replay_x = torch.tensor(
            FLAGFIX_NEGATIVE_TAIL_X, dtype=torch.float32
        ).reshape(2, 4).to(dev)
        replay_grad = torch.ones_like(replay_x)

        def _check_pair(tag, x_in, got, expected64, grad_in=None):
            """逐项误差保留 + 判定。

            判据（评审 2026-11-30 第 4 点——能检出负尾被置零）:
            - 原值区（|x|≥6.07）: fp32 erf 公式在 |x|≳6 饱和, 官方 fp32
              语义亦为 ±0（实测: 官方 CPU 8/8 全 ±0, fp64 参考
              -3.7e-9 ~ -2.3e-17）→ 置零与官方不可区分, 以**官方 fp32
              语义对拍**（紧公差）+ **饱和项披露**（附 fp64 量级）;
            - 可表示区变体（x/8, 同符号结构, gelu ≈ -0.1 量级）: fp64
              相对误差 < 1e-5 且**输出非全零**——此区置零可检出。
            """
            got64 = got.double()
            exp64 = expected64.double()
            denom = exp64.abs().clamp_min(1e-300)
            rel_err = ((got64 - exp64).abs() / denom).max().item()
            abs_err = (got64 - exp64).abs().max().item()
            all_zero = bool((got64 == 0).all())
            return rel_err, abs_err, all_zero

        official = torch.nn.functional.gelu  # 官方 fp32 语义（黄金权威侧）
        for mode in ("none", "tanh"):
            reference_forward = ref_mod.gelu_reference(
                replay_x.cpu().double(), mode)
            reference_backward = ref_mod.gelu_backward_reference(
                replay_grad.cpu().double(), replay_x.cpu().double(), mode)
            checks = [("forward", fwd(replay_x, mode),
                       reference_forward.to(dev))]
            if bwd is not None:
                checks.append(("backward", bwd(replay_grad, replay_x, mode),
                               reference_backward.to(dev)))
            for operation, got, expected in checks:
                rel_err, abs_err, all_zero = _check_pair(
                    mode, replay_x, got, expected)
                # 官方参考按分支区分（评审 2026-11-30 第二轮第 3 点:
                # backward 此前误用前向输出作参考——官方梯度 max≈2.98e-8,
                # atol=1e-7 会放过全零梯度）
                if operation == "forward":
                    official_dev = official(replay_x, approximate=mode)
                    official_ref = official_dev.cpu().float()
                    # fp32 erf 饱和区: 官方语义本身为 ±0, 绝对公差 1e-7
                    tol = 1e-7
                else:
                    official_dev = torch.ops.aten.gelu_backward(
                        replay_grad, replay_x, approximate=mode)
                    official_ref = official_dev.cpu().float()
                    # 判据按参考量级设定: atol = max|官方梯度| × 1e-5
                    # （官方梯度非零 ⇒ 全零梯度必 FAIL）
                    scale = official_ref.abs().max().item()
                    tol = max(scale * 1e-5, 1e-300)
                ok_official = torch.allclose(
                    got.float().cpu(), official_ref, rtol=0, atol=tol)
                sat = [(float(xi), float(ei)) for xi, ei in zip(
                    replay_x.cpu().flatten().tolist(),
                    expected.cpu().flatten().tolist())
                    if ei != 0.0 and float(got.flatten().tolist()[0]) == 0.0]
                # 原值区判定: 官方语义一致即 PASS（饱和项已披露）; 置零
                # 检出由可表示区变体承担
                ok = ok_official
                print(f"FLAGFIX {mode}/{operation}: "
                      f"{'PASS' if ok else 'FAIL'} official_match={ok_official} "
                      f"tol={tol:.3e} rel_err={rel_err:.3e} abs_err={abs_err:.3e} "
                      f"all_zero={all_zero} saturated_fp64_nonzero="
                      f"{len([e for e in expected.cpu().flatten().tolist() if e != 0.0])}")
                replay_passed += ok
                replay_failed += not ok

        # 置零突变自检（评审 2026-11-30 第二轮第 3 点回归）: 官方梯度
        # **非零**的模式（none: max≈2.3e-8）按参考量级公差, 全零梯度必须
        # FAIL; 官方梯度本身全零的模式（tanh: fp32 tanh 饱和, 官方语义
        # 同为 0）置零与官方不可区分——如实跳过并披露
        mutation_detected = True
        for mode in ("none", "tanh"):
            off_g = torch.ops.aten.gelu_backward(
                replay_grad.cpu(), replay_x.cpu(), approximate=mode).float()
            scale = off_g.abs().max().item()
            if scale <= 0:
                print(f"FLAGFIX MUTATION {mode}: 官方梯度全零（fp32 tanh "
                      f"饱和）——置零与官方语义不可区分, 突变检查跳过（披露）")
                continue
            tol_m = scale * 1e-5
            detected = not torch.allclose(
                torch.zeros_like(off_g), off_g, rtol=0, atol=tol_m)
            print(f"FLAGFIX MUTATION {mode}: 官方梯度 max={scale:.3e} "
                  f"tol={tol_m:.3e} → 全零梯度检出={detected}（必须 True）")
            if not detected:
                mutation_detected = False
        print(f"FLAGFIX MUTATION zeroed-gradient: detected={mutation_detected}")
        if not mutation_detected:
            replay_failed += 1

        # 可表示区变体（x/8）: fp64 相对误差 + 置零检出（负尾数值
        # ≈ -0.1 量级, 非饱和——置零在此区可检出）
        scaled_x = (replay_x / 8.0)
        scaled_grad = torch.ones_like(scaled_x)
        for mode in ("none", "tanh"):
            reference_forward = ref_mod.gelu_reference(
                scaled_x.cpu().double(), mode)
            reference_backward = ref_mod.gelu_backward_reference(
                scaled_grad.cpu().double(), scaled_x.cpu().double(), mode)
            checks = [("forward", fwd(scaled_x, mode),
                       reference_forward.to(dev))]
            if bwd is not None:
                checks.append(("backward", bwd(scaled_grad, scaled_x, mode),
                               reference_backward.to(dev)))
            for operation, got, expected in checks:
                rel_err, abs_err, all_zero = _check_pair(
                    mode, scaled_x, got, expected)
                ok = (rel_err < 1e-5) and not all_zero
                print(f"FLAGFIX-REPR {mode}/{operation}: "
                      f"{'PASS' if ok else 'FAIL'} rel_err={rel_err:.3e} "
                      f"abs_err={abs_err:.3e} all_zero={all_zero}")
                replay_passed += ok
                replay_failed += not ok
        replay_total = replay_passed + replay_failed
        print(f"[gelu:{args.impl}@{dev}] flagfix "
              f"{replay_passed}/{replay_total} PASS")
        return 1 if replay_failed else 0

    index = json.loads(
        (HERE / "goldendata/data/index.json").read_text())
    passed, failed, observed, worst = 0, 0, 0, 0.0
    for entry in index["files"]:
        payload = torch.load(HERE / "goldendata/data" / entry["file"],
                             weights_only=False)
        x = payload["x"].to(dev)
        expected = payload["expected"].to(dev)
        mode = payload["mode"]
        if entry["tag"] == "backward":
            got = bwd(payload["grad"].to(dev), x, mode)
        else:
            got = fwd(x, mode)
        if entry["tag"] == "inf_info":
            # +inf 边界: 不定式平台分化，只记录、不判 PASS/FAIL
            print("INFO", entry["file"], "official=", expected.tolist())
            observed += 1
            continue
        if entry["tag"] == "nonfinite":
            # 位级 parity: nan↔nan / inf↔inf
            ok = (torch.equal(torch.isnan(got), torch.isnan(expected))
                  and torch.equal(
                      got[~torch.isnan(got.float())].float(),
                      expected[~torch.isnan(expected.float())].float()))
            err = 0.0 if ok else float("nan")
        else:
            tol = 1e-5 if entry["dtype"] == "float32" else 1e-2
            err = (got.float() - expected.float()).abs().max().item()
            ok = err < tol
        passed, failed = passed + ok, failed + (not ok)
        if ok and err == err:
            worst = max(worst, err)
        if not ok:
            print(f"FAIL {entry['file']} err={err}")
    total = passed + failed
    suffix = f", observed={observed}" if observed else ""
    print(f"[gelu:{args.impl}@{dev}] {passed}/{total} PASS, "
          f"worst={worst:.3e}{suffix}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
