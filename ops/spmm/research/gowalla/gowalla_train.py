#!/usr/bin/env python3
"""LightGCN Gowalla 训练双跑（公开参考实现的等价内联, 真武 PPU）。

参考实现: gusye1234/LightGCN-PyTorch @947ca2b（评审 2026-11-30 第三轮
第 2 点指引的公开 Gowalla 训练）——
  - 建图: code/dataloader.py `getSparseGraph()`（dok 建图 + R/R.T 拼接
    + D^-1/2·A·D^-1/2 归一化, 无自环——上游该行被注释）
  - 传播: code/model.py `computer()`——每层 `torch.sparse.mm(g, all_emb)`
    （L154 区域, 每层两处 split/非 split 分支）
  - 训练: BPR 负采样 + L_reg（code/model.py BPRLoss 同式）

双模式:
  baseline  —— 训练原生形态: **COO** 图（torch.sparse.FloatTensor,
              LightGCN 原样）→ 原生 dispatch（不注册）
  injected  —— 同一图 **.to_sparse_csr()** 转换 + A1 注册注入
              （aten::_sparse_mm CSR 交付实现, 含 _SparseMmFn 反向）
  （评审 2026-11-30 第二轮: LightGCN 原生形态为 COO, CSR 交付需图转换
   接入——接入预演已证明可行, 本脚本把预演升级为真实训练双跑）

归档（--out 前缀）: 每 step loss/耗时、交付命中（injected）、
峰值显存（reset_peak_memory_stats/max_memory_allocated）、最终
recall@20/precision@20、原始命令与 seed。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import sys

import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
N_LAYERS = 3
EMB_DIM = 64
REG = 1e-4


def build_dataset(path: Path):
    """LightGCN dataloader 同款: 原始 id → 重映射 id 的用户-物品交互。"""
    users, items = [], []
    n_users = len((path / "user_list.txt").read_text().splitlines()) - 1
    n_items = len((path / "item_list.txt").read_text().splitlines()) - 1
    with open(path / "train.txt") as f:
        for line in f:
            if not line.strip():
                continue
            u, *its = line.split()
            u = int(u)
            for it in map(int, its[1:]):
                users.append(u)
                items.append(it)
    train_pairs = list(zip(users, items))
    # test 集（recall 用）
    test_pairs = []
    with open(path / "test.txt") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            u = int(parts[0])
            for it in map(int, parts[1:]):
                test_pairs.append((u, it))
    pos = {}
    for u, i in train_pairs:
        pos.setdefault(u, []).append(i)
    return dict(n_users=n_users, n_items=n_items, train_pairs=train_pairs,
                test_pairs=test_pairs, pos=pos)


def build_graph(ds, dev, as_csr: bool):
    """dataloader.getSparseGraph 同款: dok 拼接 R/R.T → 归一化 → CSR。"""
    n = ds["n_users"] + ds["n_items"]
    R = sp.csr_matrix(
        (np.ones(len(ds["train_pairs"]), dtype=np.float32),
         (np.array([u for u, _ in ds["train_pairs"]]),
          np.array([i for _, i in ds["train_pairs"]]))),
        shape=(ds["n_users"], ds["n_items"]))
    adj = sp.lil_matrix((n, n), dtype=np.float32)
    adj[:ds["n_users"], ds["n_users"]:] = R
    adj[ds["n_users"]:, :ds["n_users"]] = R.T
    adj = adj.todok()
    adj_csr = adj.tocsr()
    rowsum = np.array(adj_csr.sum(axis=1))
    d_inv = np.power(rowsum, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.0
    norm = sp.diags(d_inv).dot(adj_csr).dot(sp.diags(d_inv)).tocsr()
    if as_csr:
        g = torch.sparse_csr_tensor(
            torch.from_numpy(norm.indptr.astype(np.int64)),
            torch.from_numpy(norm.indices.astype(np.int64)),
            torch.from_numpy(norm.data), torch.Size(norm.shape))
    else:
        coo = norm.tocoo().astype(np.float32)
        idx = torch.stack([torch.from_numpy(coo.row).long(),
                           torch.from_numpy(coo.col).long()])
        g = torch.sparse_coo_tensor(
            idx, torch.from_numpy(coo.data), torch.Size(coo.shape))
    return (g.coalesce() if not as_csr else g).to(dev)


def computer(g, all_emb):
    """model.computer() 同款: 每层 torch.sparse.mm 传播, 层输出取均值。"""
    embs = [all_emb]
    for _ in range(N_LAYERS):
        all_emb = torch.sparse.mm(g, all_emb)
        embs.append(all_emb)
    embs = torch.stack(embs, dim=1)
    return torch.mean(embs, dim=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "injected"], required=True)
    ap.add_argument("--data", default=str(HERE / "data_gowalla"))
    ap.add_argument("--device", default=os.environ.get(
        "SPMM_TEST_DEVICE", "cuda:0"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES",
                          args.device.split(":")[-1])
    dev = torch.device("cuda:0")
    data_path = Path(args.data)
    if not (data_path / "train.txt").is_file():
        data_path = HERE          # 数据与脚本同目录（仓库研究目录布局）

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = build_dataset(data_path)
    g = build_graph(ds, dev, as_csr=(args.mode == "injected"))
    n = ds["n_users"] + ds["n_items"]

    injected = args.mode == "injected"
    counter = {}
    if injected:
        os.environ["A1_SPARSE_MM_COUNT_FILE"] = str(
            HERE / "results" / f"count_train_{args.seed}")
        sys_path = str(HERE.parents[3])
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        import importlib
        reg = importlib.import_module("ops.spmm.register")
        reg.register_a1("AutogradCUDA", counter=counter,
                        platform="thead-ppu")

    # 嵌入: LightGCN 同款（xavier on cat([Eu, Ei])）
    E = torch.nn.Embedding(n, EMB_DIM)
    torch.nn.init.xavier_uniform_(E.weight)
    E = E.to(dev)
    opt = torch.optim.Adam(E.parameters(), lr=args.lr)

    pos = ds["pos"]
    all_pos_list = ds["train_pairs"]
    neg_pool = np.arange(ds["n_items"])

    def sample_batch(rng):
        users = rng.choice(ds["n_users"], size=args.batch)
        p_items, n_items = [], []
        for u in users:
            pl = pos.get(int(u)) or [0]
            p = pl[rng.randint(len(pl))]
            n = int(neg_pool[rng.randint(ds["n_items"])])
            while n in pos.get(int(u), []):
                n = int(neg_pool[rng.randint(ds["n_items"])])
            p_items.append(p)
            n_items.append(n)
        return (torch.from_numpy(users).long().to(dev),
                torch.tensor(p_items, device=dev),
                torch.tensor(n_items, device=dev))

    rng = np.random.RandomState(args.seed)
    log_path = HERE / f"train_log_{args.mode}_{args.seed}.txt"
    log = open(log_path, "w")

    def emit(s):
        log.write(s + "\n")
        log.flush()
        print(s, flush=True)

    emit(f"mode={args.mode} graph={'CSR' if injected else 'COO'} "
         f"steps={args.steps} batch={args.batch} seed={args.seed} "
         f"lr={args.lr} n={n} device={dev}")
    emit(f"command: python3 gowalla_train.py --mode {args.mode} "
         f"--steps {args.steps} --seed {args.seed}")

    torch.cuda.reset_peak_memory_stats(dev)
    curve = []
    delivery_total = 0
    t_start = time.time()
    for step in range(1, args.steps + 1):
        u, p_i, n_i = sample_batch(rng)
        t0 = time.perf_counter()
        light = computer(g, E.weight)
        u_e = light[u]
        p_e = light[p_i]
        n_e = light[n_i]
        pos_s = (u_e * p_e).sum(-1)
        neg_s = (u_e * n_e).sum(-1)
        loss = -(torch.log(torch.sigmoid(pos_s - neg_s) + 1e-10)).mean() \
            + REG * (E.weight ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1000
        delivery_total = int(counter.get("n", 0)) if injected else 0
        curve.append({"step": step, "loss": float(loss.detach()),
                      "step_ms": round(dt_ms, 3),
                      "delivery_hits_cum": delivery_total})
        if step % 20 == 0 or step == 1:
            emit(f"step {step:4d} loss={float(loss.detach()):.6f} "
                 f"ms={dt_ms:.1f} delivery_cum={delivery_total}")
    wall = time.time() - t_start
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)

    # 最终指标: recall@20 / precision@20（全量排序, train-pos 屏蔽）
    emit("eval: recall@20 ...")
    with torch.no_grad():
        light = computer(g, E.weight)
        users_e, items_e = torch.split(light, [ds["n_users"], ds["n_items"]])
        hits = prec = cnt = 0
        train_mask = torch.zeros(ds["n_users"], ds["n_items"],
                                 dtype=torch.bool, device=dev)
        for u, its in pos.items():
            train_mask[u, its] = True
        for start in range(0, ds["n_users"], 2048):
            end = min(start + 2048, ds["n_users"])
            scores = users_e[start:end] @ items_e.t()
            scores[train_mask[start:end]] = float("-inf")
            top20 = scores.topk(20, dim=-1).indices.cpu()
            for r, u in enumerate(range(start, end)):
                gt = set(ds["pos"].get(u, []))
                if not gt:
                    continue
                top = set(top20[r].tolist())
                h = len(top & gt)
                hits += h
                prec += h
                cnt += 1
        gt_total = len(ds["test_pairs"])
        recall20 = hits / gt_total
        prec20 = prec / max(cnt, 1)
    emit(f"final: recall@20={recall20:.6f} precision@20={prec20:.6f} raw_hits={hits} eval_users={cnt} gt_total={gt_total}")
    peak_mb_eval = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)

    result = {
        "mode": args.mode,
        "graph": "CSR(交付实现)" if injected else "COO(训练原生形态)",
        "steps": args.steps, "batch": args.batch, "seed": args.seed,
        "loss_curve": curve,
        "final_recall_at_20": recall20,
        "final_precision_at_20": prec20,
        "delivery_hits_cumulative": delivery_total,
        "delivery_hits_note": "injected: 每 step 3 层传播 × "
                              "computer() 一次 = 3 次 CSR 交付命中"
                              if injected else
                              "baseline: 原生 COO 路径, 交付命中恒 0",
        "train_wall_s": round(wall, 2),
        "peak_mb_train": round(peak_mb, 2),
        "peak_mb_with_eval": round(peak_mb_eval, 2),
        "peak_note": "峰值含图转换后的张量与参数常驻",
        "command": f"python3 gowalla_train.py --mode {args.mode} "
                   f"--steps {args.steps} --seed {args.seed} --batch "
                   f"{args.batch}",
        "data_source": "LightGCN-PyTorch@947ca2b data/gowalla",
    }
    out = Path(args.out or str(
        HERE / f"train_result_{args.mode}_{args.seed}.json"))
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    log.close()
    print("OK ->", out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())