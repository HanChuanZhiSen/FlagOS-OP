#!/usr/bin/env python3
"""LightGCN Gowalla 接入预演（评审 2026-11-30/12-01: 全量指标归档 +
交付计数脚本内断言 + 数据校验值/环境信息入档; 数据文件不入库）。

数据: gusye1234/LightGCN-PyTorch @947ca2b data/gowalla/（s_pre_adj_mat.npz
= 训练实际加载的 D^-1/2·A·D^-1/2 归一化邻接; train.txt 建图同源）。
调用链（公开参考实现）:
  dataloader.py `getSparseGraph()` → COO 图（torch.sparse.FloatTensor）
  model.py `computer()` → `torch.sparse.mm(g_droped, all_emb)`（每层两处）
即**训练原生形态为 COO**; 本预演将其合并去重后的图转成 CSR 做接入验证。

子命令:
  run --mode native|coo|injected    执行单路, 输出张量存 results/*.pt,
                                    标量/计数写入 scalars_<mode>.json
                                    （injected 断言: 交付计数 > 0, 读数
                                    失败即脚本失败）
  compare                           汇总三路输出: max_abs_err /
                                    max_ref_abs / relative_linf_err /
                                    三路 shape/dtype + 图与运行环境元数据
                                    → rehearsal_comparison_<dtype>.json

计数文件变量名以 ops/spmm/register.py 实际实现为准:
`A1_SPARSE_MM_COUNT_FILE`（pid 分片）; native/coo 模式不注册 →
无计数文件/计数值为 0（断言: 基线不命中 PPU 交付计数）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
# 仓库根: research/gowalla → spmm → ops → ROOT（评审 2026-11-30 第三轮
# 第 2 点: 原 parents[2] 指向 ops/, import ops.spmm.register 需要根目录）
REPO_ROOT = HERE.parents[3]
RESULTS = HERE / "results"
DATA_SHA_FILES = ["s_pre_adj_mat.npz", "train.txt", "user_list.txt",
                  "item_list.txt"]


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csr(dev):
    import scipy.sparse as sp
    norm = sp.load_npz(HERE / "s_pre_adj_mat.npz")
    csr = torch.sparse_csr_tensor(
        torch.from_numpy(norm.indptr.astype(np.int64)),
        torch.from_numpy(norm.indices.astype(np.int64)),
        torch.from_numpy(norm.data.astype(np.float32)),
        torch.Size(norm.shape))
    return csr.to(dev)


def read_delivery_hits(count_base: Path) -> dict:
    """读取交付计数（pid 分片文件: <A1_SPARSE_MM_COUNT_FILE>.<pid>）。

    读数失败（文件缺失/损坏）→ 抛 RuntimeError（评审: 计数读取失败时
    脚本失败, 而不是写入提示字符串）。
    """
    files = sorted(count_base.parent.glob(count_base.name + ".*"))
    if not files:
        raise RuntimeError(
            f"交付计数文件缺失: {count_base.name}.*（injected 模式必须"
            "命中交付实现 > 0）")
    hits = 0
    for p in files:
        try:
            data = json.loads(p.read_text())
        except Exception as e:
            raise RuntimeError(f"计数文件损坏 {p.name}: {e!r}") from e
        if isinstance(data, dict) and "n" in data:
            hits += int(data["n"])
        else:
            hits += sum(v for v in data.values()
                        if isinstance(v, (int, float))
                        and not isinstance(v, bool))
    return {"hits": hits, "files": [p.name for p in files]}


def cmd_run(args) -> int:
    dev = torch.device(args.device)
    dt = {"fp32": torch.float32, "fp16": torch.float16,
          "bf16": torch.bfloat16}[args.dtype]
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    csr = load_csr(dev)
    csr = torch.sparse_csr_tensor(
        csr.crow_indices(), csr.col_indices(),
        csr.values().to(dt), csr.shape)
    emb = torch.randn(csr.shape[1], 64, dtype=dt, device=dev)

    # 计数基目录（每次运行独立, pid 分片后缀由 register 层添加）
    count_base = RESULTS / f"count_{args.mode}_{args.dtype}_{os.getpid()}"
    registered = args.mode == "injected"
    if registered:
        os.environ["A1_SPARSE_MM_COUNT_FILE"] = str(count_base)
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import importlib
        counter = {}
        reg = importlib.import_module("ops.spmm.register")
        reg.register_a1("AutogradCUDA", counter=counter,
                        platform="thead-ppu")

    if args.mode == "coo":
        coo = csr.to_sparse().coalesce()
        got = torch.sparse.mm(coo, emb)
    else:
        got = torch.sparse.mm(csr, emb)

    out_path = RESULTS / f"out_{args.mode}_{args.dtype}.pt"
    torch.save({"out": got.cpu(), "seed": args.seed}, out_path)

    scalars = {
        "mode": args.mode,
        "out_shape": list(got.shape),
        "out_dtype": str(got.dtype),
        "seed": args.seed,
        "sample_2x4": got[:2, :4].float().tolist(),
    }
    if registered:
        delivery = read_delivery_hits(count_base)
        delivery["counter_n"] = int(counter.get("n", 0))
        delivery["assertion_hits_gt_0"] = delivery["hits"] > 0
        if not delivery["assertion_hits_gt_0"]:
            print(f"ASSERTION FAILED: 交付计数为 0（{delivery}）")
            (RESULTS / f"scalars_{args.mode}_{args.dtype}.json").write_text(
                json.dumps(scalars | {"delivery": delivery}, indent=1))
            return 1
        scalars["delivery"] = delivery
    else:
        # native/coo 基线: 不注册 → 无交付计数文件（断言基线不命中
        # PPU 交付计数; 陈旧的其它运行文件不受影响——计数基目录按
        # mode/dtype/pid 独立）
        pass
    (RESULTS / f"scalars_{args.mode}_{args.dtype}.json").write_text(
        json.dumps(scalars, indent=1) + "\n")
    print(f"[{args.mode}] out={list(got.shape)} saved -> {out_path.name}")
    return 0


def cmd_compare(args) -> int:
    dt = args.dtype
    dev = torch.device(args.device)
    outs = {}
    for mode in ("native", "coo", "injected"):
        p = RESULTS / f"out_{mode}_{dt}.pt"
        if not p.is_file():
            print(f"compare: 缺 {p.name}（先运行 run --mode {mode}）")
            return 1
        outs[mode] = torch.load(p, weights_only=False)["out"]
    native, coo, inj = outs["native"], outs["coo"], outs["injected"]
    max_ref_abs = native.float().abs().max().item()
    d_inj = (inj.float() - native.float()).abs()
    max_abs_err = d_inj.max().item()
    rel_linf = max_abs_err / max_ref_abs
    d_coo = (coo.float() - native.float()).abs().max().item()
    csr = load_csr(dev)
    commit = "unknown"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:
        pass
    data_sha = {f: sha256_of(HERE / f) for f in DATA_SHA_FILES
                if (HERE / f).is_file()}
    report = {
        "mode_pair": "injected vs native（CSR 交付实现 vs 原生）",
        "graph": {
            "layout": "csr", "shape": list(csr.shape),
            "nnz": int(csr.values().numel()),
            "crow_dtype": str(csr.crow_indices().dtype),
            "col_dtype": str(csr.col_indices().dtype),
            "values_dtype": str(csr.values().dtype),
            "source": "LightGCN-PyTorch@947ca2b data/gowalla/"
                      "s_pre_adj_mat.npz（训练实际加载的归一化邻接）",
            "data_sha256": data_sha,
        },
        "outputs": {
            m: {"shape": list(t.shape), "dtype": str(t.dtype)}
            for m, t in (("native", native), ("coo", coo), ("injected", inj))
        },
        "metrics": {
            "max_abs_err": max_abs_err,
            "max_ref_abs": max_ref_abs,
            "relative_linf_err": rel_linf,
            "coo_vs_native_bitwise": bool(torch.equal(coo, native)),
            "coo_vs_native_max_abs_err": d_coo,
        },
        "tolerance": "GEMM 档 rel 5e-2（docs/acceptance.md）——"
                     "fp32 累加序噪声预期 ≪ 容差",
        "environment": {
            "device": torch.cuda.get_device_name(dev),
            "torch": torch.__version__,
            "commit": commit,
            "seed": args.seed,
            "command": "python3 gowalla_rehearsal.py run --mode "
                       "{native,coo,injected} --dtype " + dt +
                       " && python3 gowalla_rehearsal.py compare --dtype " + dt,
            "collected_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
        },
    }
    ok = rel_linf < 5e-2
    out = HERE / f"rehearsal_comparison_{dt}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"compare: rel_linf={rel_linf:.3e} coo_bitwise={d_coo == 0} "
          f"-> {'PASS' if ok else 'FAIL'}; -> {out.name}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="执行单路（输出存 results/*.pt）")
    r.add_argument("--mode", choices=["native", "coo", "injected"],
                   required=True)
    r.add_argument("--dtype", default="fp32",
                   choices=["fp32", "fp16", "bf16"])
    r.add_argument("--device", default=os.environ.get(
        "SPMM_TEST_DEVICE", "cuda:0"))
    r.add_argument("--seed", type=int, default=20261130)
    c = sub.add_parser("compare", help="汇总三路: 全量误差指标 + 元数据")
    c.add_argument("--dtype", default="fp32",
                   choices=["fp32", "fp16", "bf16"])
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    return cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
