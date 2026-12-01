"""issue #64 六入口的原生 aten 探测（可用性 / 精度 / 边界 / 梯度）。

每项返回 {dtype: {...}}；参考为 CPU float64。调用方负责隔离子进程。
"""
from __future__ import annotations

import math

from _p800_common import (DTYPE_NAMES, absrel, boundary_extra_values,
                          boundary_fp64, boundary_values, classify_compare,
                          cpu64, dt, gelu_bwd_ref, gelu_fwd_ref, rand,
                          schema, t)

_EPS = 1e-5


def probe_linear_native(dev):
    torch = t()
    out = {"schema": schema("linear")}
    for dn in DTYPE_NAMES:
        res = {}
        cases = {"2d_bias": ((8, 64), (32, 64), True),
                 "2d_nobias": ((8, 64), (32, 64), False),
                 "3d_nobias": ((4, 8, 64), (32, 64), False),
                 "3d_bias_k65": ((2, 3, 65), (32, 65), True)}
        for i, (tag, (xs, ws, has_b)) in enumerate(cases.items()):
            seed = 20261128 + i
            x, w = rand(xs, dn, dev, seed), rand(ws, dn, dev, seed + 100)
            b = rand((ws[0],), dn, dev, seed + 200) if has_b else None
            got = torch.ops.aten.linear(x, w, b)
            ref = cpu64(x) @ cpu64(w).t()
            if has_b:
                ref = ref + cpu64(b)
            res[tag] = {"shape": list(got.shape), **absrel(got, ref)}
        # 非连续输入: 转置视图 (8,64), stride (1,8)
        x = rand((64, 8), dn, dev, 20261200).t()
        w = rand((32, 64), dn, dev, 20261201)
        got = torch.ops.aten.linear(x, w)
        res["noncontig_transposed"] = {"stride": list(x.stride()),
                                       **absrel(got, cpu64(x) @ cpu64(w).t())}
        # 1D 输入 / 1D weight
        x1, w = rand((64,), dn, dev, 20261202), rand((32, 64), dn, dev, 20261203)
        got = torch.ops.aten.linear(x1, w)
        res["input_1d"] = {"shape": list(got.shape),
                           **absrel(got, cpu64(w) @ cpu64(x1))}
        x, w1 = rand((4, 64), dn, dev, 20261204), rand((64,), dn, dev, 20261205)
        try:
            got = torch.ops.aten.linear(x, w1)
            res["weight_1d"] = {"shape": list(got.shape),
                                **absrel(got, (cpu64(x) * cpu64(w1)).sum(-1))}
        except Exception as e:  # noqa: BLE001
            res["weight_1d"] = {"error": repr(e)[:200]}
        # 梯度: input / weight / bias
        seed = 20261210
        x = rand((4, 8, 64), dn, dev, seed).requires_grad_(True)
        w = rand((32, 64), dn, dev, seed + 1).requires_grad_(True)
        b = rand((32,), dn, dev, seed + 2).requires_grad_(True)
        g = rand((4, 8, 32), dn, dev, seed + 3)
        grads = torch.autograd.grad(torch.ops.aten.linear(x, w, b), (x, w, b), g)
        x64, w64, g64 = cpu64(x), cpu64(w), cpu64(g)
        res["grad"] = {"gx": absrel(grads[0], g64 @ w64),
                       "gw": absrel(grads[1], g64.reshape(-1, 32).t() @ x64.reshape(-1, 64)),
                       "gb": absrel(grads[2], g64.reshape(-1, 32).sum(0))}
        out[dn] = res
    return out


def _ln_ref(x64, w64, b64, eps, ndim):
    torch = t()
    dims = tuple(range(x64.dim() - ndim, x64.dim()))
    mu = x64.mean(dims, keepdim=True)
    var = (x64 - mu).pow(2).mean(dims, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + eps)
    y = (x64 - mu) * rstd
    if w64 is not None:
        y = y * w64
    if b64 is not None:
        y = y + b64
    return y, mu, rstd


def _ln_grads(fn, x, w, b, g, ndim, need):
    """设备侧对 fn 求梯度（need 指定对 x/w/b 哪些求），返回 grads 字典。"""
    inputs = [v for v, n in ((x, need[0]), (w, need[1]), (b, need[2])) if n]
    y = fn(x, w, b, _EPS)
    y = y[0] if isinstance(y, tuple) else y
    return dict(zip([k for k, n in zip("xwb", need) if n],
                    t().autograd.grad(y, inputs, g)))


def _ln_grads_ref(x, w, b, g, ndim, need):
    x64 = cpu64(x).requires_grad_(need[0])
    w64 = cpu64(w).requires_grad_(need[1]) if (need[1] and w is not None) else (cpu64(w) if w is not None else None)
    b64 = cpu64(b).requires_grad_(need[2]) if (need[2] and b is not None) else (cpu64(b) if b is not None else None)
    y, _, _ = _ln_ref(x64, w64, b64, _EPS, ndim)
    inputs = [v for v, n in ((x64, need[0]), (w64, need[1]), (b64, need[2])) if n]
    return dict(zip([k for k, n in zip("xwb", need) if n],
                    t().autograd.grad(y, inputs, cpu64(g))))


def _probe_layer_norm(dev, native: bool):
    torch = t()
    op = "native_layer_norm" if native else "layer_norm"
    out = {"schema": schema(op)}

    def fn(x, w, b, eps, ndim=1):
        shape = list(x.shape[x.dim() - ndim:])
        if native:
            return torch.ops.aten.native_layer_norm(x, shape, w, b, eps)
        return torch.ops.aten.layer_norm(x, shape, w, b, eps)

    for dn in DTYPE_NAMES:
        res = {}
        seed = 20261128 + (7 if native else 0)
        x = rand((16, 128), dn, dev, seed).requires_grad_(True)
        w = rand((128,), dn, dev, seed + 1)             # 冻结的非单位 weight
        b = rand((128,), dn, dev, seed + 2)
        y = fn(x, w, b, _EPS)
        raw = y if native else None
        got = y[0] if native else y
        x64, w64, b64 = cpu64(x), cpu64(w), cpu64(b)
        yref, muref, rstdref = _ln_ref(x64, w64, b64, _EPS, 1)
        e = {"shape": list(got.shape), "dtype": str(got.dtype), **absrel(got, yref)}
        if native:
            mean, rstd = raw[1], raw[2]
            e["n_returns"] = len(raw)
            e["mean"] = {"shape": list(mean.shape), "dtype": str(mean.dtype),
                         **absrel(mean, muref.reshape(mean.shape))}
            e["rstd"] = {"shape": list(rstd.shape), "dtype": str(rstd.dtype),
                         **absrel(rstd, rstdref.reshape(rstd.shape))}
        res["base"] = e
        g = rand((16, 128), dn, dev, seed + 3)
        for need, tag in (((True, False, False), "grad_input_only"),
                          ((False, True, False), "grad_weight_only"),
                          ((False, False, True), "grad_bias_only")):
            xk = rand((16, 128), dn, dev, seed).requires_grad_(need[0])
            wk = rand((128,), dn, dev, seed + 1).requires_grad_(need[1])
            bk = rand((128,), dn, dev, seed + 2).requires_grad_(need[2])
            got_g = _ln_grads(fn, xk, wk, bk, g, 1, need)
            ref_g = _ln_grads_ref(xk, wk, bk, g, 1, need)
            res[tag] = {k: absrel(got_g[k], ref_g[k]) for k in got_g}
        # 多维 normalized_shape + 常量行（零方差）+ 非连续输入
        x3 = rand((4, 8, 16), dn, dev, seed + 4)
        w3, b3 = rand((8, 16), dn, dev, seed + 7), rand((8, 16), dn, dev, seed + 8)
        y = fn(x3, w3, b3, _EPS, ndim=2)
        yref, muref, _ = _ln_ref(cpu64(x3), cpu64(w3), cpu64(b3), _EPS, 2)
        res["normalized_2d"] = {"shape": list((y[0] if native else y).shape),
                                **absrel(y[0] if native else y, yref)}
        if native:
            res["normalized_2d"]["mean_shape"] = list(y[1].shape)
        xc = (rand((16, 1), dn, dev, seed + 5) * 3).expand(16, 128).contiguous()
        y = fn(xc, w, b, _EPS)
        yref, _, rstdref = _ln_ref(cpu64(xc), w64, b64, _EPS, 1)
        res["constant_rows"] = {"finite": bool(torch.isfinite(y[0] if native else y).all()),
                                **absrel(y[0] if native else y, yref)}
        if native:
            res["constant_rows"]["rstd"] = {
                "max_abs": float((cpu64(y[2]).reshape(-1)
                                  - rstdref.reshape(-1)).abs().max()),
                "expected": 1.0 / math.sqrt(_EPS)}
        xt = rand((128, 16), dn, dev, seed + 6).t()
        y = fn(xt, w, b, _EPS)
        res["noncontig"] = {"stride": list(xt.stride()),
                            **absrel(y[0] if native else y, _ln_ref(cpu64(xt), w64, b64, _EPS, 1)[0])}
        # 大均值偏移（|mean| >> std）: 单遍 E[x²]-E[x]² 型方差会抵消失效
        w4, b4 = rand((4096,), dn, dev, seed + 20), rand((4096,), dn, dev, seed + 21)
        w4_64, b4_64 = cpu64(w4), cpu64(b4)
        offs = {}
        for c in (0.0, 10.0, 100.0, 1000.0):
            xo = c + rand((4, 4096), dn, dev, seed + 30 + int(c))
            yo = fn(xo, w4, b4, _EPS)
            yoref, muref_o, rstdref_o = _ln_ref(cpu64(xo), w4_64, b4_64, _EPS, 1)
            e = {"out": absrel(yo[0] if native else yo, yoref)}
            if native:
                e["rstd"] = absrel(yo[2], rstdref_o.reshape(yo[2].shape))
                e["mean"] = absrel(yo[1], muref_o.reshape(yo[1].shape))
            offs[f"offset_{c:g}"] = e
        res["mean_offset_sweep"] = offs
        out[dn] = res
    return out


def probe_layer_norm_native(dev):
    return _probe_layer_norm(dev, native=False)


def probe_native_layer_norm_native(dev):
    return _probe_layer_norm(dev, native=True)


def _softmax_ref(x64, dim):
    return t().softmax(x64, dim)


def _probe_softmax(dev, private: bool):
    torch = t()
    fn = t().nn.functional
    tag_seed = 20261128 + (11 if private else 0)
    out = {"schema": schema("_softmax" if private else "softmax",
                            "default" if private else "int"),
           "overloads": sorted(s.name + "." + s.overload_name for s in
                               torch._C._jit_get_schemas_for_operator(
                                   "aten::_softmax" if private else "aten::softmax"))}
    for dn in DTYPE_NAMES:
        res = {}
        x = rand((32, 3072), dn, dev, tag_seed) * 8
        ref = _softmax_ref(cpu64(x), -1)
        calls = {"_softmax": lambda: torch.ops.aten._softmax(x, -1, False),
                 "_softmax_h2f": lambda: torch.ops.aten._softmax(x, -1, True)} \
            if private else {
                "F_softmax": lambda: fn.softmax(x, -1),
                "Tensor_softmax": lambda: x.softmax(-1),
                "torch_softmax": lambda: torch.softmax(x, -1),
                "aten_softmax_int": lambda: torch.ops.aten.softmax(x, -1),
                "aten_softmax_int_dtype_f32": lambda: torch.ops.aten.softmax(x, -1, torch.float32),
                "F_softmax_dtype_f32": lambda: fn.softmax(x, -1, dtype=torch.float32),
                "aten_softmax_int_out_same_dtype": lambda: torch.ops.aten.softmax(
                    x, -1, None, out=torch.empty_like(x)),
                "aten_softmax_int_out_dtype_f32": lambda: torch.ops.aten.softmax(
                    x, -1, torch.float32, out=torch.empty(x.shape, dtype=torch.float32, device=dev)),
            }
        for tag, call in calls.items():
            try:
                y = call()
                res[tag] = {"dtype": str(y.dtype), **absrel(y, ref)}
            except Exception as e:  # noqa: BLE001
                res[tag] = {"error": repr(e)[:220]}
        # 负 dim / dim=0 / 中间 dim / 3D
        x3 = rand((4, 8, 5000), dn, dev, tag_seed + 1) * 4
        for dim, tag in ((-1, "neg_dim"), (0, "dim0"), (1, "dim1_3d")):
            y = (torch.ops.aten._softmax(x3, dim, False) if private
                 else fn.softmax(x3, dim))
            res[tag] = {**absrel(y, _softmax_ref(cpu64(x3), dim)),
                        "rowsum_dev": float((y.float().cpu().sum(dim) - 1).abs().max())}
        # 尾块维（known-issues #15a: 非 BLOCK 整倍数）
        tails = {}
        for n in (3072, 5000, 5120):
            xt = rand((4, n), dn, dev, tag_seed + n) * 6
            y = torch.ops.aten._softmax(xt, -1, False) if private else fn.softmax(xt, -1)
            tails[str(n)] = absrel(y, _softmax_ref(cpu64(xt), -1))
        res["tail_dims"] = tails
        # 边界: 含 -inf / NaN 行、全等行、大 logits
        xb = rand((4, 64), dn, dev, tag_seed + 2)
        xb = torch.stack([xb[0], xb[1] * 0, xb[2], xb[3]])
        xb[2, :5] = float("-inf")
        xb[3, 7] = float("nan")
        xb = xb * 1000
        y = torch.ops.aten._softmax(xb, -1, False) if private else fn.softmax(xb, -1)
        res["boundary_inf_nan_large"] = classify_compare(y, _softmax_ref(cpu64(xb), -1))
        # 反向
        xg = rand((32, 3072), dn, dev, tag_seed + 3).requires_grad_(True)
        g = rand((32, 3072), dn, dev, tag_seed + 4)
        y = torch.ops.aten._softmax(xg, -1, False) if private else fn.softmax(xg, -1)
        (gx,) = torch.autograd.grad(y, (xg,), g)
        x64 = cpu64(xg).requires_grad_(True)
        (gx64,) = torch.autograd.grad(_softmax_ref(x64, -1), (x64,), cpu64(g))
        res["grad"] = absrel(gx, gx64)
        out[dn] = res
    return out


def probe_softmax_native(dev):
    return _probe_softmax(dev, private=False)


def probe_softmax_private_native(dev):
    return _probe_softmax(dev, private=True)


def _gelu_case(x, g, approx: str, backward: bool):
    """公开入口（F.gelu / aten::gelu_backward）。原生与 FlagGems 的区别只在
    本进程是否 ``flag_gems.enable``: enable 后 CUDA 键已是 FlagGems kernel。"""
    torch = t()
    if backward:
        return torch.ops.aten.gelu_backward(g, x, approximate=approx)
    return torch.nn.functional.gelu(x, approximate=approx)


def gelu_random(dev, shapes) -> dict:
    """随机输入: none/tanh × fwd/bwd 精度（fp64 参考）+ 非连续输入。"""
    out = {}
    for dn in DTYPE_NAMES:
        res = {}
        for si, shape in enumerate(shapes):
            seed = 20261128 + si * 10
            x = rand(shape, dn, dev, seed) * 3
            g = rand(shape, dn, dev, seed + 5)
            for approx in ("none", "tanh"):
                y = _gelu_case(x, g, approx, False)
                gy = _gelu_case(x, g, approx, True)
                res[f"{list(shape)}:{approx}"] = {
                    "fwd": absrel(y, gelu_fwd_ref(cpu64(x), approx)),
                    # gelu_backward(g, x) = g · dGELU/dx
                    "bwd": absrel(gy, cpu64(g) * gelu_bwd_ref(cpu64(x), approx))}
        out[dn] = res
        xt = rand((1024, 512), dn, dev, 20261200).t()        # (512,1024) 非连续
        y = _gelu_case(xt, None, "tanh", False)
        out[dn]["noncontig_tanh"] = {"stride": list(xt.stride()),
                                     **absrel(y, gelu_fwd_ref(cpu64(xt), "tanh"))}
    return out


def _num(v) -> str:
    """紧凑数值串（区分 ±inf / nan / ±0）。"""
    v = float(v)
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    return repr(v)


def gelu_boundary(dev, dtype_name: str | None = None,
                  kernel: str | None = None) -> dict:
    """边界样本逐格表（复用 flag-fixes 样本集 + 补充负尾/近零）。

    参考按 **转换后真正到达 kernel 的设备侧输入值** 用 Python math 的 fp64
    计算（flag-fixes compare_gelu_boundary 同口径; fp16 的 ±1e30 转 dtype 后
    已是 ±inf，不能拿 CPU 候选值当参考）。每样本记 out 位型: NaN 掩码、
    ±Inf 符号、±0 符号位分类一致 + 有限值 abs 误差。

    dtype_name / kernel 给定时只跑该格。kernel ∈ fwd_none / fwd_tanh /
    bwd_none / bwd_tanh。
    """
    torch = t()
    names = [dtype_name] if dtype_name else list(DTYPE_NAMES)
    kernels = [kernel] if kernel else ["fwd_none", "fwd_tanh", "bwd_none", "bwd_tanh"]
    out = {}
    for dn in names:
        d = dt(dn)
        width = 32 if d == torch.float32 else 16
        reused, extra = boundary_values(d), boundary_extra_values()
        cpu = torch.tensor(reused + extra, dtype=torch.float32).to(d)
        x = cpu.to(dev)
        vals = x.float().cpu().tolist()              # 到达 kernel 的值
        ftz = [i for i, (c, v) in enumerate(zip(cpu.float().tolist(), vals))
               if c != 0.0 and v == 0.0]
        res = {"reused_n": len(reused), "extra_n": len(extra), "ftz_idx": ftz,
               "kernels": {}}
        for k in kernels:
            approx = "tanh" if k.endswith("tanh") else "none"
            backward = k.startswith("bwd")
            y = _gelu_case(x, torch.ones_like(x), approx, backward)
            yf = y.detach().float().cpu()
            raw = y.detach().to(d).contiguous().view(
                torch.int32 if width == 32 else torch.int16).tolist()
            ref64 = boundary_fp64(vals, approx, backward)
            rows, errs, bad = [], [], 0
            for i in range(len(vals)):
                r = ref64[i]
                yv = float(yf[i])
                # 参考值 NaN 有两种来源: 输入 NaN（记 None）或 IEEE 公式本身
                # 产生 NaN（如 -inf·0）; 两者都按 NaN 分类。
                ref_is_nan = r is None or r != r
                got_is_nan = yv != yv
                ref_is_inf = r is not None and abs(r) == float("inf")
                ref_neg = r is not None and math.copysign(1.0, r) < 0
                cls_ok = (ref_is_nan == got_is_nan
                          and bool(torch.isinf(yf[i]).item()) == ref_is_inf
                          and (not ref_is_inf or yv == r))
                both_zero = yv == 0.0 and r == 0.0
                sign_ok = (not both_zero
                           or bool(torch.signbit(yf[i]).item()) == ref_neg)
                finite = r is not None and math.isfinite(r) and math.isfinite(yv)
                err = abs(yv - r) if finite else None
                if finite:
                    errs.append(err)
                ok = cls_ok and sign_ok
                bad += not ok
                rows.append({"x": _num(vals[i]), "out": _num(yv),
                             "hex": f"0x{raw[i] & ((1 << width) - 1):0{width // 4}x}",
                             "ref": _num(r) if r is not None else "nan",
                             **({"err": err} if finite else {}), "ok": ok})
            res["kernels"][k] = {"n": len(rows), "n_class_or_sign_mismatch": bad,
                                 "max_abs_err_finite": max(errs) if errs else None,
                                 "samples": rows}
        out[dn] = res
    return out


def probe_gelu_flaggems_tanh(dev) -> dict:
    """安装版 FlagGems（未打补丁）gelu(tanh) 的 NaN 饱和阈值。

    只用中等幅值输入（|x| ≤ 100 的单点 + randn×3 随机张量）, 不含边界样本集
    （次正规/Inf/NaN 那组属于显式高风险项, 见运行器 docstring）。
    """
    import flag_gems

    torch = t()
    flag_gems.only_enable(include=["gelu"])
    out = {"flag_gems": flag_gems.__version__, "sweep": {}, "randn_x3": {}}
    pts = [5.0, 10.0, 12.0, 12.9, 12.93, 12.95, 13.0, 15.0, 20.0, 100.0,
           -5.0, -12.0, -12.93, -13.0, -20.0, -100.0]
    for dn in DTYPE_NAMES:
        rows = []
        for v in pts:
            x = torch.tensor([float(v)], dtype=dt(dn), device=dev)
            y = torch.nn.functional.gelu(x, approximate="tanh")
            torch.cuda.synchronize(dev)
            inner = math.sqrt(2.0 / math.pi) * (v + 0.044715 * v ** 3)
            ref = 0.5 * v * (1.0 + math.tanh(inner))
            got = float(y.float().cpu())
            rows.append({"x": v, "inner": round(inner, 3), "got": got, "ref": ref,
                         "is_nan": got != got})
        out["sweep"][dn] = rows
        nan_cnt = {}
        for scale in (1.0, 3.0):
            g = torch.Generator().manual_seed(1)
            x = (torch.randn(2990, 1024, generator=g) * scale).to(dt(dn)).to(dev)
            y = torch.nn.functional.gelu(x, approximate="tanh")
            torch.cuda.synchronize(dev)
            nan = torch.isnan(y.float().cpu())
            ax = x.float().cpu().abs()
            nan_cnt[f"randn_x{scale:g}"] = {
                "n": int(y.numel()), "n_nan": int(nan.sum()),
                "max_abs_x_non_nan": float(ax[~nan].max()),
                "min_abs_x_nan": float(ax[nan].min()) if nan.any() else None}
        out["randn_x3"][dn] = nan_cnt
    return out


def probe_gelu_native(dev):
    return {"schema": schema("gelu"), "schema_backward": schema("gelu_backward"),
            "random": gelu_random(dev, [(4096,), (2990, 1024), (17, 33),
                                        (3, 128, 512)]),
            "boundary": gelu_boundary(dev)}
