"""issue #66: CSR ``_sparse_mm`` / ``torch.sparse.mm`` 在 P800 的原生可用性。

覆盖（issue「实现与协作范围」「正确性」两段点名的项）:

  * 入口绑定: ``torch.spmm`` 是否为 ``torch.mm`` 别名; ``torch.sparse.mm`` /
    ``aten::_sparse_mm`` 两个入口; 冷/暖进程两次调用（lazy-init 假设）
  * dtype × 索引 dtype（int32 / int64）× 布局（CSR/COO/CSC/BSR/BSC, 稠密×稀疏）
  * 边界: 空行 / 重复列索引 / 无序列索引
  * 梯度: 稠密侧 dB、values 侧 dA（稀疏结构视为常量）
  * 执行落点: 原生路径在设备还是 host fallback（墙钟 / 显存 / 与纯 CPU 对比）
  * ``index_add`` 组合（台账记载的原训练回退路径）作为对照
  * 半精度相消反例: [2048, 1, -2048] 顺序累加, fp32 累加应为 1
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

from _p800_common import DTYPE_NAMES, absrel, cpu64, dt, rand, schema, summarize_kernel_source, t


def _sync(dev):
    t().cuda.synchronize(dev)


def make_csr(m, k, density, dn, seed, index_dtype=None, shuffle=False):
    """CPU 生成 CSR（可重放）→ (稠密原矩阵, CSR)。

    shuffle=True: 行内列索引乱序（不检查 invariants）; index_dtype: int32/int64。
    """
    torch = t()
    g = torch.Generator().manual_seed(seed)
    dense = (torch.rand(m, k, generator=g) * (torch.rand(m, k, generator=g) < density)).to(dt(dn))
    a = dense.to_sparse_csr()
    crow, col, val = a.crow_indices(), a.col_indices(), a.values()
    if shuffle:
        rows = torch.repeat_interleave(torch.arange(m), (crow[1:] - crow[:-1]).long())
        order = torch.argsort(rows.double() + torch.rand(rows.shape[0], generator=g), stable=True)
        col, val = col[order], val[order]
    if index_dtype is not None:
        crow, col = crow.to(index_dtype), col.to(index_dtype)
    try:
        csr = torch.sparse_csr_tensor(crow, col, val, (m, k), check_invariants=False)
    except TypeError:                               # 旧签名无该参数
        csr = torch.sparse_csr_tensor(crow, col, val, (m, k))
    return dense, csr


def _try(fn):
    """执行 + 同步计时; 异常如实记录不抛。"""
    torch = t()
    try:
        t0 = time.perf_counter()
        out = fn()
        _sync(out.device if isinstance(out, torch.Tensor) else None)
        return {"ok": True, "out": out, "ms": (time.perf_counter() - t0) * 1000}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000,
                "error": f"{type(e).__name__}: {str(e)[:240]}"}


def _brief(r, ref=None, extra=None) -> dict:
    d = {"ok": r["ok"], "ms": round(r["ms"], 3)}
    if not r["ok"]:
        d["error"] = r["error"]
    else:
        d["shape"] = list(r["out"].shape)
        if ref is not None:
            d.update(absrel(r["out"], ref))
    if extra:
        d.update(extra)
    return d


def coo_rows(csr):
    """CSR → 每个非零元的行号（与 values 同序）。"""
    torch = t()
    crow = csr.crow_indices().long()
    return torch.repeat_interleave(torch.arange(csr.shape[0], device=crow.device),
                                   crow[1:] - crow[:-1])


def index_add_spmm(csr, rhs):
    """台账记载的原训练回退: gather + fp32 累加（out[i] = Σ vals·rhs[col]）。"""
    torch = t()
    rows, col, val = coo_rows(csr), csr.col_indices().long(), csr.values()
    out = torch.zeros(csr.shape[0], rhs.shape[-1], dtype=torch.float32, device=rhs.device)
    out.index_add_(0, rows, val.float().unsqueeze(1) * rhs.float().index_select(0, col))
    return out.to(val.dtype)


def _grad_case(dn, dev, need_v, need_b, m=64, k=32, n=16):
    torch = t()
    dense, csr = make_csr(m, k, 0.3, dn, 20261203)
    csr = csr.to(dev)
    vals = csr.values().detach().clone().requires_grad_(need_v)
    csr = torch.sparse_csr_tensor(csr.crow_indices(), csr.col_indices(), vals, csr.shape, device=dev)
    rhs = rand((k, n), dn, dev, 20261204).requires_grad_(need_b)
    g = rand((m, n), dn, dev, 20261205)
    inputs = [x for x, need in ((vals, need_v), (rhs, need_b)) if need]
    r = _try(lambda: torch.autograd.grad(torch.sparse.mm(csr, rhs), inputs, g))
    if not r["ok"]:
        return {"ok": False, "error": r["error"]}
    a64, b64, g64 = cpu64(dense), cpu64(rhs.detach()), cpu64(g)
    out = {}
    for gr, need, name, ref in zip(r["out"], (need_v, need_b), ("dA", "dB"),
                                   (g64 @ b64.t(), a64.t() @ g64)):
        if not need:
            continue
        got = gr.to_dense() if gr.is_sparse else gr
        out[name] = {"sparse_grad": bool(gr.is_sparse), "layout": str(gr.layout) if gr.is_sparse else None,
                     "dtype": str(gr.dtype), **absrel(got, ref)}
    return {"ok": True, **out}


def probe_sparse_mm_native(dev):
    torch = t()
    out = {
        "schemas": {n: schema(n) for n in ("_sparse_mm", "_sparse_mm_reduce_impl")},
        "schema_reduce": schema("_sparse_mm", "reduce"),
        "spmm_is_mm": torch.spmm is torch.mm,
        "kernels": {n: summarize_kernel_source(n) for n in (
            "aten::_sparse_mm", "aten::_sparse_mm.reduce", "aten::_sparse_mm_reduce_impl",
            "aten::index_add", "aten::mm")},
        "dtypes": {}}
    try:
        import os

        import flag_gems

        names = sorted({e[0] for e in getattr(flag_gems, "_FULL_CONFIG", []) if e and "sparse" in e[0]})
        out["flaggems"] = {"version": flag_gems.__version__,
                           "sparse_ops_in_full_config": names,
                           "has__sparse_mm": os.path.isfile(
                               os.path.join(os.path.dirname(flag_gems.__file__), "ops", "_sparse_mm.py"))}
    except Exception as e:  # noqa: BLE001
        out["flaggems"] = {"error": repr(e)[:200]}

    m, k, n = 64, 32, 16
    for dn in DTYPE_NAMES:
        res = {}
        dense, csr = make_csr(m, k, 0.3, dn, 20261128)
        csr = csr.to(dev)
        rhs = rand((k, n), dn, dev, 20261129)
        ref = cpu64(dense) @ cpu64(rhs)
        # A) 两个入口 × 冷/暖
        for name, fn in (("torch.sparse.mm", lambda: torch.sparse.mm(csr, rhs)),
                         ("aten._sparse_mm", lambda: torch.ops.aten._sparse_mm(csr, rhs))):
            res[name] = {"cold": _brief(_try(fn), ref), "warm": _brief(_try(fn), ref)}
        res["reduce_sum"] = _brief(_try(lambda: torch.sparse.mm(csr, rhs, "sum")), ref)
        # B) 索引 dtype
        idt = {}
        for idn, idtype in (("int32", torch.int32), ("int64", torch.int64)):
            d2, c2 = make_csr(m, k, 0.3, dn, 20261130, index_dtype=idtype)
            r = _try(lambda: torch.sparse.mm(c2.to(dev), rhs))
            idt[idn] = _brief(r, cpu64(d2) @ cpu64(rhs))
        res["index_dtype"] = idt
        # C) 布局 × 方向
        d_dev = dense.to(dev)
        lay = {}
        for name, fn, rr in (
                ("coo", lambda: torch.sparse.mm(d_dev.to_sparse(), rhs), ref),
                ("csc", lambda: torch.sparse.mm(d_dev.to_sparse_csc(), rhs), ref),
                ("bsr_4x4", lambda: torch.sparse.mm(d_dev.to_sparse_bsr((4, 4)), rhs), ref),
                ("bsc_4x4", lambda: torch.sparse.mm(d_dev.to_sparse_bsc((4, 4)), rhs), ref),
                ("csr_x_vector", lambda: torch.sparse.mm(csr, rhs[:, 0]), cpu64(dense) @ cpu64(rhs[:, 0])),
                ("sparse_mm_dense_x_csrT", lambda: torch.sparse.mm(rhs.t().contiguous(), csr.t()),
                 cpu64(rhs).t() @ cpu64(dense).t()),
                ("mm_dense_x_csrT", lambda: torch.mm(rhs.t().contiguous(), csr.t()),
                 cpu64(rhs).t() @ cpu64(dense).t())):
            lay[name] = _brief(_try(fn), rr)
        res["layouts"] = lay
        # D) 边界: 全空行 / 重复列 + 中间空行 / 无序列
        bd = {}
        empty = torch.sparse_csr_tensor(torch.zeros(17, dtype=torch.int64, device=dev),
                                        torch.zeros(0, dtype=torch.int64, device=dev),
                                        torch.zeros(0, dtype=dt(dn), device=dev), (16, 16), device=dev)
        b4 = rand((4, 4), dn, dev, 20261201)
        r = _try(lambda: torch.sparse.mm(empty, rand((16, 4), dn, dev, 3)))
        bd["all_rows_empty"] = _brief(r, torch.zeros(16, 4, dtype=torch.float64))
        crow = torch.tensor([0, 2, 2, 2, 4], device=dev)
        col = torch.tensor([1, 1, 3, 0], device=dev)
        val = torch.tensor([1.0, 2.0, 1.5, 0.5], dtype=dt(dn), device=dev)
        dup = torch.sparse_csr_tensor(crow, col, val, (4, 4), device=dev)
        exp = torch.zeros(4, 4, dtype=torch.float64)
        exp[0] = cpu64(b4)[1] * 3.0
        exp[3] = cpu64(b4)[3] * 1.5 + cpu64(b4)[0] * 0.5
        bd["duplicate_cols_plus_empty_rows_1_2"] = _brief(_try(lambda: torch.sparse.mm(dup, b4)), exp)
        dsh, csh = make_csr(16, 16, 0.3, dn, 20261202, shuffle=True)
        b16 = rand((16, 16), dn, dev, 20261206)
        bd["unsorted_cols_in_row"] = _brief(_try(lambda: torch.sparse.mm(csh.to(dev), b16)),
                                            cpu64(dsh) @ cpu64(b16))
        res["boundary"] = bd
        # E) 梯度
        res["grad"] = {tag: _grad_case(dn, dev, nv, nb) for tag, nv, nb in
                       (("dB_only", False, True), ("dA_only", True, False), ("both", True, True))}
        # F) 半精度相消: [2048, 1, -2048]·1 → fp32 累加为 1, fp16 顺序累加为 0
        cv = torch.tensor([2048.0, 1.0, -2048.0], dtype=dt(dn), device=dev)
        cc = torch.sparse_csr_tensor(torch.tensor([0, 3], device=dev),
                                     torch.tensor([0, 1, 2], device=dev), cv, (1, 3), device=dev)
        ones = torch.ones(3, 1, dtype=dt(dn), device=dev)
        r, r2 = _try(lambda: torch.sparse.mm(cc, ones)), _try(lambda: index_add_spmm(cc, ones))
        res["cancellation_2048_1_-2048"] = {
            "expected_fp32_accum": 1.0, "fp16_sequential_accum": 0.0,
            "native": float(r["out"].float().cpu()) if r["ok"] else r["error"],
            "index_add": float(r2["out"].float().cpu()) if r2["ok"] else r2["error"]}
        out["dtypes"][dn] = res

    # G) 执行落点 + 对照（暖态: warmup 3 + 10 次; 峰值额外显存按用例单独重置）
    out["placement"] = [placement_case(dev, m, k, n, dens, dn)
                       for (m, k, n, dens, dn) in (
                           (4096, 4096, 64, 0.02, "fp32"),      # Gowalla 型: 节点 × 特征 64
                           (65536, 65536, 64, 0.0005, "fp32"),  # 更大图, 同量级 nnz
                           (4096, 4096, 64, 0.02, "fp16"))]
    return out


UPSTREAM_SPARSE_MM = (  # 上游 FlagGems 的 Triton CSR kernel（安装版 5.0.0 没有）
    "https://raw.githubusercontent.com/flagos-ai/FlagGems/"
    "519ea4f3823bbc6e6143b761785ba1e015298fab/src/flag_gems/ops/_sparse_mm.py")
UPSTREAM_SHAPES = [(64, 32, 16, 0.3), (4096, 4096, 64, 0.02),
                   (65536, 65536, 64, 0.0005), (1024, 64, 512, 0.05)]


def probe_sparse_upstream_triton(dev) -> dict:
    """上游 519ea4f3 ``ops/_sparse_mm.py``（Triton CSR kernel）在 P800 的可用性与对照。

    按固定 commit 拉取源文件后以独立模块加载（只依赖已安装 FlagGems 的
    ``libentry`` / ``torch_device_fn``）, sha256 入档; 网络不稳时可用环境变量
    ``P800_UPSTREAM_SPARSE_MM`` 指向同一 URL 的本地缓存, 两者都不可用则如实记
    skipped。与 ``index_add`` 组合、稠密 mm 同形状对比精度 / 暖态耗时。
    """
    import importlib.util
    import os
    import tempfile
    import urllib.request

    def _dbg(tag):
        if os.environ.get("P800_PROBE_DEBUG"):
            print(f"[sparse_upstream_triton] {tag}", flush=True)

    out: dict = {"source": UPSTREAM_SPARSE_MM}
    try:
        local = os.environ.get("P800_UPSTREAM_SPARSE_MM")
        if local:                                   # 固定 URL 的本地缓存（网络不稳时用）
            src = Path(local).read_bytes()
            out["loaded_from"] = "env P800_UPSTREAM_SPARSE_MM (local cache of the pinned URL)"
        else:
            with urllib.request.urlopen(UPSTREAM_SPARSE_MM, timeout=120) as r:
                src = r.read()
            out["loaded_from"] = "fetched"
        out["sha256"] = hashlib.sha256(src).hexdigest()
        out["note"] = ("逐格独立子进程: 上游 kernel 在部分形状上会把进程硬退出"
                       "（无 Python 异常, 实测 1024x64x512 fp16）, 崩掉的格子如实记 crashed")
    except Exception as e:  # noqa: BLE001
        out["skipped"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def upstream_case(dev, dn, m, k, n, dens) -> dict:
    """单 (shape × dtype) 子进程体: 上游 Triton kernel vs index_add 组合 vs 稠密 mm。"""
    import importlib.util
    import tempfile

    local = os.environ.get("P800_UPSTREAM_SPARSE_MM")
    src = Path(local).read_bytes()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "_sparse_mm.py"
        path.write_bytes(src)
        spec = importlib.util.spec_from_file_location("upstream_sparse_mm", str(path))
        up = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(up)

    torch = t()
    dense, csr = make_csr(m, k, dens, dn, 20261210)
    csr = csr.to(dev)
    rhs = rand((k, n), dn, dev, 20261211)
    ref_big = cpu64(dense) @ cpu64(rhs)
    row = {"dtype": dn, "shape": [m, k, n], "density": dens,
           "nnz": int(csr.values().shape[0])}
    for name, fn in (("upstream_triton", lambda: up._sparse_mm(csr, rhs)),
                     ("index_add_compose", lambda: index_add_spmm(csr, rhs)),
                     ("dense_mm_on_device", lambda: dense.to(dev) @ rhs)):
        r = _bench(fn, dev)
        row[name] = ({"ok": False, **r} if "error" in r else
                     {"ok": True, "ms": round(r["ms"], 3),
                      "peak_extra_alloc_bytes": r["peak_extra_alloc_bytes"],
                      **absrel(r["out"], ref_big)})
    return row


def _bench(fn, dev, warmup=3, iters=10) -> dict:
    """暖态墙钟 + 峰值额外显存（每用例重置; docs/acceptance.md 短采样口径）。"""
    torch = t()
    try:
        for _ in range(warmup):
            out = fn()
        _sync(dev)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        _sync(dev)
        ms = (time.perf_counter() - t0) / iters * 1000
        peak = int(torch.cuda.max_memory_allocated(dev) - base)
        float(out.reshape(-1)[0].float().cpu())        # 强制读回, 防"丢弃输出虚高"(#17.5)
        return {"out": out, "ms": ms, "peak_extra_alloc_bytes": peak}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:240]}"}


def placement_case(dev, m, k, n, dens, dn) -> dict:
    """一条 shape 的三方对照: 原生 CSR / 原生 BSR(1×1) / index_add 组合 / 稠密 mm。"""
    torch = t()
    dense, csr = make_csr(m, k, dens, dn, 20261210)
    csr = csr.to(dev)
    rhs = rand((k, n), dn, dev, 20261211)
    ref_big = cpu64(dense) @ cpu64(rhs)
    # BSR(1×1) 与 CSR 等价（块大小 1）: 唯一在本栈原生可跑的稀疏布局
    t0 = time.perf_counter()
    bsr = dense.to_sparse_bsr((1, 1)).to(dev)
    _sync(dev)
    bsr_convert_ms = (time.perf_counter() - t0) * 1000
    cands = {
        "native_csr_sparse_mm": lambda: torch.sparse.mm(csr, rhs),
        "native_bsr1x1_sparse_mm": lambda: torch.sparse.mm(bsr, rhs),
        "index_add_compose": lambda: index_add_spmm(csr, rhs),
        "dense_mm_on_device": lambda: dense.to(dev) @ rhs,
    }
    out = {"dtype": dn, "shape": [m, k, n], "density": dens, "nnz": int(csr.values().shape[0]),
           "csr_to_bsr1x1_convert_ms": round(bsr_convert_ms, 3)}
    for name, fn in cands.items():
        r = _bench(fn, dev)
        if "error" in r:
            out[name] = {"ok": False, **r}
        else:
            out[name] = {"ok": True, "ms": round(r["ms"], 3),
                         "peak_extra_alloc_bytes": r["peak_extra_alloc_bytes"],
                         **absrel(r["out"], ref_big)}
    return out
