#!/usr/bin/env python3
"""最小可复现训练闭环（评审 2026-12-01 第四轮口径）。

两项对照:

A) **同起点单次参数更新对照**（判定性）:
   一份 W0 权重, baseline（index_add 参考直调, 未注册）与 injected
   （A1 注册 dispatch → spmm_ppu）各从同一起点做一次
   forward → loss → backward → optimizer.step(); 对照 loss、
   dW = W_after - W0、梯度的 max abs err / rel err / NaN-Inf。
   **最终状态判定（update_ok）纳入: 两路梯度存在、有限、
   grad_rel < GEMM_TOL**——错误的反向梯度（如乘 1.5 → rel 50%）必须
   FAIL（评审 2026-12-01 第四轮第 1 点; CPU 复现: 梯度误差 50% 时
   loss 相同、Adam 首步参数更新量误差仅 3.72%, 旧判据会放过）。
   判据: GEMM 档 rel 5e-2（docs/acceptance.md）; 超限计入失败。

B) **稳态性能**（非判定, 按实测报告）: 同一计数器全程分阶段取差——
   baseline 更新对照 0（未注册）、注册后 injected 更新对照 1、
   warmup 3、计时 20; 断言各段命中差（评审第四轮第 2 点: 用注册时
   的同一个计数器在各阶段前后取差）。计时基线 = **CSR index_add
   参考**（与 injected 同布局同实现域, 非 COO）。
   baseline（未注册 → 交付计数差 0）/ injected（注册 + 计数断言
   ≥ 计时步数）分别测量; 峰值显存于 warmup 结束并同步设备后重置。

JSON 报告: shape/nnz/feature/dtype/索引 dtype/seed/commit/环境/命令
+ A/B 全部结果。完整 Gowalla（LightGCN）训练归 #70 后续消费方集成。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
GEMM_TOL = 5e-2          # docs/acceptance.md GEMM/乘加放大档 rel 5e-2


def index_add_reference(csr, dense):
    """参考/回退实现: index_add 组合（kernel.spmm_ppu 同式; 未注册直调）。"""
    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    m = csr.shape[0]
    rows = torch.repeat_interleave(
        torch.arange(m, device=val.device), crow[1:] - crow[:-1])
    out = torch.zeros(m, dense.shape[1], dtype=torch.float32,
                      device=val.device)
    out.index_add_(0, rows,
                   val.float().unsqueeze(1) * dense.float().index_select(0, col))
    return out.to(val.dtype)


def build_small_csr(n, m, density, seed, dev):
    import numpy as np    # 惰性导入: CI unit 环境无 numpy（判定函数不依赖）
    rng = np.random.RandomState(seed)
    rows = rng.randint(0, n, size=int(n * m * density))
    cols = rng.randint(0, m, size=int(n * m * density))
    vals = rng.randn(len(rows)).astype(np.float32)
    order = np.lexsort((cols, rows))
    crow = np.zeros(n + 1, dtype=np.int64)
    np.add.at(crow, rows[order] + 1, 1)
    crow = np.cumsum(crow)
    csr = torch.sparse_csr_tensor(
        torch.from_numpy(crow), torch.from_numpy(cols[order].copy()),
        torch.from_numpy(vals), (n, m)).to(dev)
    return csr


def closure_verdict(*, loss_rel: float, dW_rel: float,
                    grad_missing: bool, grad_rel: float | None,
                    nan_inf: dict) -> dict:
    """最终状态判定（单一通过条件集, 正常运行与反例共用）。

    失败轴: loss_rel / dW_rel / grad_rel ≥ GEMM_TOL; 两路梯度必须存在;
    loss/dW/grad 出现 NaN/Inf（阈值比较可能放行 NaN——显式失败轴）。
    """
    failures: list[str] = []
    if loss_rel >= GEMM_TOL:
        failures.append(f"loss_rel={loss_rel:.3e} ≥ {GEMM_TOL}")
    if dW_rel >= GEMM_TOL:
        failures.append(f"dW_rel={dW_rel:.3e} ≥ {GEMM_TOL}")
    if grad_missing:
        failures.append("grad: 两路梯度必须存在")
    else:
        if not nan_inf.get("grad_finite"):
            failures.append("grad: 含 NaN/Inf")
        elif grad_rel is None or grad_rel >= GEMM_TOL:
            failures.append(f"grad_rel={grad_rel} ≥ {GEMM_TOL}"
                            "（错误的反向梯度必须触发失败）")
    if not nan_inf.get("loss_finite"):
        failures.append("loss: 含 NaN/Inf")
    if not nan_inf.get("dW_finite"):
        failures.append("dW: 含 NaN/Inf")
    update_ok = not failures
    return {"update_ok": update_ok, "failures": failures}


def one_update(mode: str, W0: torch.Tensor, csr, target, dev, *,
               counter=None):
    """同起点单次参数更新: 复制 W0 → forward/loss/backward/step。

    baseline: index_add 参考直调（未注册）; injected: 注册 dispatch
    （aten::_sparse_mm → spmm_ppu; counter 在成功返回后由 register 层
    计数——见 ops/spmm/register.py）。
    """
    m, f = W0.shape
    E = torch.nn.Embedding(m, f).to(dev)
    with torch.no_grad():
        E.weight.copy_(W0)
    opt = torch.optim.Adam(E.parameters(), lr=1e-3)
    if mode == "baseline":
        out = index_add_reference(csr, E.weight)
    else:
        out = torch.sparse.mm(csr, E.weight)   # injected: A1 注册 dispatch
    loss = ((out - target) ** 2).mean()
    loss.backward()
    opt.step()
    return {
        "loss": float(loss.detach()),
        "W_after": E.weight.detach().cpu(),
        "dW": (E.weight.detach().cpu() - W0.cpu()),
        "grad": E.weight.grad.detach().cpu()
        if E.weight.grad is not None else None,
    }


def main() -> int:
    import numpy as np    # 惰性导入（同上; 仅 run/compare 主流程需要）
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=os.environ.get(
        "SPMM_TEST_DEVICE", "cuda:0"))
    ap.add_argument("--steps", type=int, default=20,
                    help="稳态性能计时步数（B 项）")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--feature", type=int, default=64)
    # 置零/缩放突变自检（评审第四轮第 1 点回归: 错误梯度必须触发
    # FAIL 且退出非 0; 设 A1_CLOSURE_GRAD_MUTATE=1.5 复现评审 CPU 反例）
    ap.add_argument("--grad-mutate", type=float, default=None,
                    help="突变自检: 将 injected 梯度乘以该系数后再对照"
                         "（预期超限 → FAIL）")
    ap.add_argument("--out", default=str(HERE / "train_closure_report.json"))
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES",
                          args.device.split(":")[-1])
    dev = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"

    csr = build_small_csr(args.n, args.m, 0.02, args.seed, dev)
    target = torch.randn(args.n, args.feature, device=dev)
    W0 = torch.randn(args.m, args.feature, device=dev)

    # ── A) 单次参数更新同起点对照 ──
    # 同一计数器全程使用: baseline 阶段（未注册）天然不计数; 注册后
    # injected 更新对照 / warmup / 计时段落按前后差分单独归因
    # （评审第四轮第 2 点）
    counter = {}
    res_base = one_update("baseline", W0, csr, target, dev)
    n_after_base = int(counter.get("n", 0))

    sys.path.insert(0, str(REPO_ROOT))
    import importlib
    reg = importlib.import_module("ops.spmm.register")
    reg.register_a1("AutogradCUDA", counter=counter, platform="thead-ppu")
    n_after_reg = int(counter.get("n", 0))

    res_inj = one_update("injected", W0, csr, target, dev)
    n_after_inj = int(counter.get("n", 0))

    loss_err = abs(res_base["loss"] - res_inj["loss"])
    loss_rel = loss_err / max(abs(res_base["loss"]), 1e-12)
    dW_err = (res_inj["dW"] - res_base["dW"]).abs().max().item()
    dW_scale = res_base["dW"].abs().max().item()
    dW_rel = dW_err / max(dW_scale, 1e-12)
    grad_missing = (res_base["grad"] is None or res_inj["grad"] is None)
    grad_err = ((res_inj["grad"] - res_base["grad"]).abs().max().item()
                if not grad_missing else None)
    grad_rel = (grad_err / max(res_base["grad"].abs().max().item(), 1e-12)
                if grad_err is not None else None)
    nan_inf = {
        "loss_finite": bool(np.isfinite(res_base["loss"])
                            and np.isfinite(res_inj["loss"])),
        "dW_finite": bool(np.isfinite(res_base["dW"]).all()
                          and np.isfinite(res_inj["dW"]).all()),
        "grad_finite": bool(not grad_missing
                            and np.isfinite(res_base["grad"]).all()
                            and np.isfinite(res_inj["grad"]).all()),
    }
    # 突变注入（自检/复现评审 CPU 反例: 梯度乘系数 → grad_rel 超限;
    # is not None 判定施加与否——×1.0 为无操作, 必须 PASS）
    if args.grad_mutate is not None:
        dE_inj_mut = res_inj["grad"].float() * args.grad_mutate
        grad_err = ((dE_inj_mut.cpu() - res_base["grad"]).abs().max().item())
        grad_rel = grad_err / max(res_base["grad"].abs().max().item(), 1e-12)
        grad_missing = False

    # 最终状态判定（评审第五轮: 正常运行与反例同一套通过条件;
    # loss/参数更新量的 NaN/Inf 纳入失败——阈值比较可能放行 NaN）
    verdict = closure_verdict(
        loss_rel=loss_rel, dW_rel=dW_rel, grad_missing=grad_missing,
        grad_rel=grad_rel, nan_inf=nan_inf)
    failures = verdict["failures"]
    update_ok = verdict["update_ok"]

    # ── B) 稳态性能（同一计数器分阶段取差; 基线 = CSR index_add 参考） ──
    def timing(mode: str) -> dict:
        n0 = int(counter.get("n", 0))
        E = torch.nn.Embedding(args.m, args.feature).to(dev)
        with torch.no_grad():
            E.weight.copy_(W0)
        opt = torch.optim.Adam(E.parameters(), lr=1e-3)

        def full_step():
            # 完整训练步（评审 2026-12-01 第五轮第 1 点: 此前只有 SpMM
            # 前向——归档的 0.129/0.155ms 仅覆盖前向, 已修正）
            if mode == "baseline":
                out = index_add_reference(csr, E.weight)
            else:
                out = torch.sparse.mm(csr, E.weight)
            loss = ((out - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        for _ in range(args.warmup):
            full_step()
        n_after_warmup = int(counter.get("n", 0))
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)     # 预热结束、同步后重置
        times = []
        for _ in range(args.steps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            full_step()
            torch.cuda.synchronize(dev)
            times.append(round((time.perf_counter() - t0) * 1000, 3))
        peak = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
        n_end = int(counter.get("n", 0))
        return {
            "mode": mode,
            "warmup": args.warmup,
            "steps": args.steps,
            "step_ms": times,
            "step_ms_mean": round(sum(times) / len(times), 3),
            "peak_mb": round(peak, 2),
            "delivery_hits_warmup_delta": n_after_warmup - n0,
            "delivery_hits_timed_delta": n_end - n_after_warmup,
        }

    time_base = timing("baseline")
    time_inj = timing("injected")
    slowdown = round(
        time_inj["step_ms_mean"] / max(time_base["step_ms_mean"], 1e-9), 3)

    # 计数分阶段断言（同一计数器前后差; 评审第四轮第 2 点）
    phase_assert = {
        "baseline_update_delta_0": n_after_base == 0,
        "baseline_timing_delta_0": time_base["delivery_hits_warmup_delta"] == 0
        and time_base["delivery_hits_timed_delta"] == 0,
        "injected_update_delta_1": (n_after_inj - n_after_reg) == 1,
        "injected_warmup_delta_3": (
            time_inj["delivery_hits_warmup_delta"] == args.warmup),
        "injected_timed_delta_steps": (
            time_inj["delivery_hits_timed_delta"] == args.steps),
    }

    report = {
        "meta": {
            "csr_shape": [args.n, args.m],
            "nnz": int(csr.values().numel()),
            "feature_width": args.feature,
            "values_dtype": str(csr.values().dtype),
            "index_dtype": str(csr.crow_indices().dtype),
            "seed": args.seed,
            "commit": commit,
            "device": torch.cuda.get_device_name(dev),
            "torch": torch.__version__,
            "collected_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "command": f"python3 minimal_train_closure.py --device {args.device}"
                       f" --steps {args.steps} --warmup {args.warmup} "
                       f"--seed {args.seed}"
                       + (f" --grad-mutate {args.grad_mutate}"
                          if args.grad_mutate else ""),
        },
        "A_单次参数更新同起点对照": {
            "loss_baseline": res_base["loss"],
            "loss_injected": res_inj["loss"],
            "loss_abs_err": loss_err,
            "loss_rel_err": loss_rel,
            "dW_max_abs_err": dW_err,
            "dW_max_abs_ref_scale": dW_scale,
            "dW_rel_err": dW_rel,
            "grad_max_abs_err": grad_err,
            "grad_rel_err": grad_rel,
            "grad_mutate": args.grad_mutate,
            "tolerance": f"GEMM 档 rel {GEMM_TOL}",
            "update_ok": update_ok,
            "failures": failures,
            "nan_inf": nan_inf,
        },
        "B_稳态性能与计数分段": {
            "baseline": time_base,
            "injected": time_inj,
            "slowdown_x": slowdown,
            "phase_deltas": {
                "baseline_update": n_after_base,
                "injected_update": n_after_inj - n_after_reg,
                "injected_warmup": time_inj["delivery_hits_warmup_delta"],
                "injected_timed": time_inj["delivery_hits_timed_delta"],
            },
            "phase_assert": phase_assert,
            "note": "计时基线 = CSR index_add 参考（与 injected 同布局"
                    "同实现域, 非 COO）; 按实测报告",
        },
        "status": "PASS" if (update_ok and all(phase_assert.values())) else "FAIL",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    Path(args.out).write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"A: update_ok={update_ok} dW_rel={dW_rel:.3e} "
          f"grad_rel={grad_rel if grad_rel is not None else 'NA'} "
          f"loss_rel={loss_rel:.3e} | B: base={time_base['step_ms_mean']}ms "
          f"inj={time_inj['step_ms_mean']}ms (x{slowdown}) | "
          f"phase_assert={all(phase_assert.values())} "
          f"mutate={args.grad_mutate} -> {report['status']} -> {args.out}")
    fails = failures + [k for k, v in phase_assert.items() if not v]
    return 0 if (report["status"] == "PASS" and not fails) else 1


if __name__ == "__main__":
    raise SystemExit(main())
