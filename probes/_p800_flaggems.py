"""安装版 FlagGems（目标镜像 5.0.0）对照: 注册面 + 三方精度（原生 / FlagGems / fp64）。

同进程内先测原生（未 enable），再 ``only_enable`` 后重测同一批输入——
这样 FlagGems 与原生可在同一设备状态下逐项对照。

``KLX_USE_AUTOTUNE`` 缺省取 0（与容器初始环境一致; flag-fixes
gelu-kunlunxin-pow 验证同口径）。``_kunlunxin/ops/mm.py`` 在注册时读取该
变量: 0 = 固定 256³ 分块, 1 = 逐 (M,N,K) autotune（编译很慢, 且两种模式的
正确性结论不同, 见 ``mm_case`` / ``fg_case``）。
"""
from __future__ import annotations

import os

from _p800_common import (DTYPE_NAMES, absrel, cpu64, dt, gelu_bwd_ref,
                          gelu_fwd_ref, rand, summarize_kernel_source, t)

os.environ.setdefault("KLX_USE_AUTOTUNE", "0")

WATCH = ["linear", "layer_norm", "native_layer_norm", "native_layer_norm_backward",
         "gelu", "gelu_backward", "softmax", "_softmax", "_softmax_backward_data",
         "matmul", "mm", "addmm", "_sparse_mm", "_efficient_attention_forward",
         "rms_norm", "silu", "index_add"]
# 安装版 5.0.0 里与 issue #64 直接相关的文件（hash 与 flag-fixes fix.yaml 对照）
FILES = ["runtime/backend/_kunlunxin/ops/gelu.py",
         "runtime/backend/_kunlunxin/fused/gelu_and_mul.py",
         "runtime/backend/_kunlunxin/ops/layernorm.py",
         "runtime/backend/_kunlunxin/ops/softmax.py",
         "runtime/backend/_kunlunxin/ops/mm.py",
         "runtime/backend/_kunlunxin/ops/addmm.py",
         # 上游 519ea4f3 有、安装版是否存在的差异项
         "runtime/backend/_kunlunxin/ops/linear.py", "ops/_sparse_mm.py"]
INCLUDE = ["linear", "layer_norm", "gelu", "gelu_backward", "softmax", "_softmax",
           "mm", "addmm", "matmul", "_sparse_mm"]
_EPS = 1e-5


def _enable():
    import flag_gems

    flag_gems.only_enable(include=INCLUDE)
    return flag_gems


def probe_flaggems_registry(dev):
    from pathlib import Path

    from _p800_common import file_sha256

    flag_gems = _enable()
    base = Path(flag_gems.__file__).parent
    full_cfg = getattr(flag_gems, "_FULL_CONFIG", None)
    names = sorted({e[0] for e in (full_cfg or []) if e}) if full_cfg else None
    try:
        from flag_gems.runtime.backend import _kunlunxin as K

        vendor = str(getattr(K.vendor_info, "vendor_name", K.vendor_info))
    except Exception as e:  # noqa: BLE001
        vendor = f"<unavailable: {type(e).__name__}>"
    return {
        "version": flag_gems.__version__, "vendor": vendor,
        "KLX_USE_AUTOTUNE": os.environ.get("KLX_USE_AUTOTUNE"),
        "sha256": {rel: file_sha256(base / rel) for rel in FILES},
        "full_config_names": len(names) if names else None,
        "in_full_config": None if names is None else {n: n in names for n in WATCH},
        "only_enable_include": INCLUDE,
        "registered_after_only_enable": sorted(flag_gems.all_registered_ops()),
        "kernels_after_enable": {
            f"aten::{n}": summarize_kernel_source(f"aten::{n}") for n in (
                "linear", "layer_norm", "native_layer_norm",
                "native_layer_norm_backward", "gelu", "gelu.out", "gelu_backward",
                "softmax.int", "_softmax", "_softmax.out", "_softmax_backward_data",
                "matmul", "mm", "addmm", "_sparse_mm")},
    }


def _leaf(x):
    return x.detach().clone().requires_grad_(True)


def _case_table(z, dn):
    """{tag: (call, ref)}: call 在当前进程状态执行，ref 在 CPU fp64 独立计算。"""
    torch = t()
    F = torch.nn.functional

    def ln_ref(x, w, b):
        x64, w64, b64 = cpu64(x), cpu64(w), cpu64(b)
        mu = x64.mean(-1, keepdim=True)
        rstd = 1.0 / torch.sqrt((x64 - mu).pow(2).mean(-1, keepdim=True) + _EPS)
        return (x64 - mu) * rstd * w64 + b64, mu.reshape(-1), rstd.reshape(-1)

    def linear_grad():
        x, w, b = _leaf(z["x3"]), _leaf(z["w65"]), _leaf(z["b"])
        y = torch.ops.aten.linear(x, w, b)
        grads = torch.autograd.grad(y, (x, w, b), z["g3"])
        return dict(zip("xwb", grads))

    def linear_grad_ref():
        x64, w64, g64 = cpu64(z["x3"]), cpu64(z["w65"]), cpu64(z["g3"])
        g2, x2 = g64.reshape(-1, 32), x64.reshape(-1, 65)
        return {"x": g64 @ w64, "w": g2.t() @ x2, "b": g2.sum(0)}

    def ln_grad():
        x = _leaf(z["lx"])
        return {"x": torch.autograd.grad(F.layer_norm(x, (128,), z["lw"], z["lb"], _EPS), (x,), z["lg"])[0]}

    def ln_grad_ref():
        x64, w64, b64, g64 = (cpu64(z["lx"]).requires_grad_(True), cpu64(z["lw"]),
                              cpu64(z["lb"]), cpu64(z["lg"]))
        mu = x64.mean(-1, keepdim=True)
        var = (x64 - mu).pow(2).mean(-1, keepdim=True)
        y = (x64 - mu) * torch.rsqrt(var + _EPS) * w64 + b64
        return {"x": torch.autograd.grad(y, (x64,), g64)[0]}

    def sm_grad():
        x = _leaf(z["sx"])
        return {"x": torch.autograd.grad(F.softmax(x, -1), (x,), z["sg"])[0]}

    def sm_grad_ref():
        x64 = cpu64(z["sx"]).requires_grad_(True)
        return {"x": torch.autograd.grad(torch.softmax(x64, -1), (x64,), cpu64(z["sg"]))[0]}

    def nl_all():
        out, mean, rstd = torch.ops.aten.native_layer_norm(z["lx"], [128], z["lw"], z["lb"], _EPS)
        return {"out": out, "mean": mean.reshape(-1), "rstd": rstd.reshape(-1),
                "_meta": {"mean_shape": list(mean.shape), "mean_dtype": str(mean.dtype),
                          "rstd_shape": list(rstd.shape), "rstd_dtype": str(rstd.dtype),
                          "out_dtype": str(out.dtype)}}

    def sm_ref(x):
        return torch.softmax(cpu64(x), -1)

    table = {
        "linear_2d_bias": (lambda: torch.ops.aten.linear(z["x2"], z["w"], z["b"]),
                           lambda: cpu64(z["x2"]) @ cpu64(z["w"]).t() + cpu64(z["b"])),
        "linear_3d_bias": (lambda: torch.ops.aten.linear(z["x3"], z["w65"], z["b"]),
                           lambda: cpu64(z["x3"]) @ cpu64(z["w65"]).t() + cpu64(z["b"])),
        "linear_noncontig": (lambda: torch.ops.aten.linear(z["xt"], z["w"]),
                             lambda: cpu64(z["xt"]) @ cpu64(z["w"]).t()),
        "linear_grad": (linear_grad, linear_grad_ref),
        "ln_base": (lambda: F.layer_norm(z["lx"], (128,), z["lw"], z["lb"], _EPS),
                    lambda: ln_ref(z["lx"], z["lw"], z["lb"])[0]),
        "ln_4k": (lambda: F.layer_norm(z["lx4"], (4096,), z["lw4"], z["lb4"], _EPS),
                  lambda: ln_ref(z["lx4"], z["lw4"], z["lb4"])[0]),
        "ln_offset1000": (lambda: F.layer_norm(z["lx1000"], (4096,), z["lw4"], z["lb4"], _EPS),
                          lambda: ln_ref(z["lx1000"], z["lw4"], z["lb4"])[0]),
        "ln_grad_input": (ln_grad, ln_grad_ref),
        "native_layer_norm": (nl_all, lambda: dict(zip(("out", "mean", "rstd"),
                                                       ln_ref(z["lx"], z["lw"], z["lb"])))),
        "softmax_3072": (lambda: F.softmax(z["sx"], -1), lambda: sm_ref(z["sx"])),
        "softmax_5000": (lambda: F.softmax(z["sx5"], -1), lambda: sm_ref(z["sx5"])),
        "softmax_dtype_f32": (lambda: F.softmax(z["sx"], -1, dtype=torch.float32),
                              lambda: sm_ref(z["sx"])),
        "softmax_grad": (sm_grad, sm_grad_ref),
    }
    for approx in ("none", "tanh"):
        table[f"gelu_{approx}_fwd"] = (
            lambda a=approx: F.gelu(z["gx"], approximate=a),
            lambda a=approx: gelu_fwd_ref(cpu64(z["gx"]), a))
        table[f"gelu_{approx}_bwd"] = (
            lambda a=approx: torch.ops.aten.gelu_backward(z["gg"], z["gx"], approximate=a),
            lambda a=approx: cpu64(z["gg"]) * gelu_bwd_ref(cpu64(z["gx"]), a))
        table[f"gelu_{approx}_fwd_3d"] = (
            lambda a=approx: F.gelu(z["gx3"], approximate=a),
            lambda a=approx: gelu_fwd_ref(cpu64(z["gx3"]), a))
    return table


def _inputs(dev):
    c = {}
    for dn in DTYPE_NAMES:
        s = 20261128
        c[dn] = {
            "x2": rand((8, 64), dn, dev, s), "w": rand((32, 64), dn, dev, s + 100),
            "b": rand((32,), dn, dev, s + 200),
            "x3": rand((4, 8, 65), dn, dev, s + 1), "w65": rand((32, 65), dn, dev, s + 101),
            "g3": rand((4, 8, 32), dn, dev, s + 201),
            "xt": rand((64, 8), dn, dev, s + 2).t(),
            "lx": rand((16, 128), dn, dev, s + 10), "lw": rand((128,), dn, dev, s + 11),
            "lb": rand((128,), dn, dev, s + 12), "lg": rand((16, 128), dn, dev, s + 13),
            "lx4": rand((4, 4096), dn, dev, s + 14), "lw4": rand((4096,), dn, dev, s + 15),
            "lb4": rand((4096,), dn, dev, s + 16),
            "lx1000": 1000.0 + rand((4, 4096), dn, dev, s + 17),
            "sx": rand((32, 3072), dn, dev, s + 20) * 8,
            "sx5": rand((4, 5000), dn, dev, s + 21) * 6,
            "sg": rand((32, 3072), dn, dev, s + 22),
            "gx": rand((2990, 1024), dn, dev, s + 30) * 3,
            "gg": rand((2990, 1024), dn, dev, s + 31),
            "gx3": rand((3, 128, 512), dn, dev, s + 32) * 3,
        }
    return c


def _to_cpu(v):
    if isinstance(v, dict):
        return {k: _to_cpu(x) for k, x in v.items()}
    return v.detach().float().cpu()


def _run_one(call, ref) -> dict:
    """单用例: 当前进程状态下执行 → (vs fp64 参考, CPU 结果, meta) 或 error。"""
    try:
        got = call()
        r = ref()
        meta = got.pop("_meta", None) if isinstance(got, dict) else None
        keys = got if isinstance(got, dict) else {"v": got}
        rkeys = r if isinstance(r, dict) else {"v": r}
        return {"vs_ref": {k: absrel(keys[k], rkeys[k]) for k in keys},
                "cpu": _to_cpu(got), "meta": meta}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:240]}


def _row(n, g) -> dict:
    row = {"native_vs_ref": n.get("vs_ref", n),
           "flaggems_vs_ref": g.get("vs_ref", g)}
    if "cpu" in g and "cpu" in n:
        nk, gk = n["cpu"], g["cpu"]
        keys = nk if isinstance(nk, dict) else {"v": nk}
        gkeys = gk if isinstance(gk, dict) else {"v": gk}
        row["flaggems_vs_native"] = {k: absrel(gkeys[k], keys[k].double()) for k in keys}
    if n.get("meta") or g.get("meta"):
        row["meta"] = {"native": n.get("meta"), "flaggems": g.get("meta")}
    return row


def case_tags(dn=None) -> list:
    return list(_case_table(_inputs("cpu")[dn or "fp32"], dn or "fp32"))


def fg_case(dev, dn, tag, autotune: int = 0) -> dict:
    """单 (dtype × 用例 × autotune) 子进程体: 先原生, 再 only_enable 后重测。

    每格独立进程——FlagGems 某个 kernel 一旦在设备上异常, 该进程之后的所有
    launch 都会静默失败并返回未初始化内存（P800 实测 status=719）, 同进程
    连跑会把后续用例全部污染成假数据。

    autotune: 0 = 固定 256³（**容器默认**: pid 1 环境 KLX_USE_AUTOTUNE=0）;
    1 = 显式开启 autotune（``_kunlunxin/ops/mm.py`` 在注册时读取该变量）。
    mm/addmm 落点相关的用例两种模式都要测——两种模式的正确性结论不同。
    """
    os.environ["KLX_USE_AUTOTUNE"] = str(autotune)      # 须在 _enable() 之前
    z = _inputs(dev)[dn]
    call, ref = _case_table(z, dn)[tag]
    n = _run_one(call, ref)
    _enable()
    g = _run_one(call, ref)
    return {tag: {**_row(n, g), "KLX_USE_AUTOTUNE": autotune}}


MM_SHAPES = [  # (M, K, N) = (tokens, in_features, out_features)
    (32, 32, 65), (128, 128, 72), (128, 128, 128), (256, 256, 256),
    (512, 512, 512), (1024, 1024, 1024), (4096, 4096, 4096),
    (17, 4096, 4096), (129, 4096, 4096), (1000, 3584, 3584), (8, 4096, 14336),
]


def mm_case(dev, dn, m, k, n, autotune) -> dict:
    """单形状: 原生 vs FlagGems mm（aten::linear 在 enable 后的落点）。"""
    torch = t()
    os.environ["KLX_USE_AUTOTUNE"] = str(autotune)     # 导入 flag_gems 前生效
    g = torch.Generator().manual_seed(1)
    a = torch.randn(m, k, generator=g).to(dt(dn)).to(dev)
    b = torch.randn(k, n, generator=g).to(dt(dn)).to(dev)
    ref = cpu64(a) @ cpu64(b)
    scale = ref.abs().max().clamp_min(1e-30)
    native = a @ b
    torch.cuda.synchronize(dev)
    e_native = float(((native.float().cpu().double() - ref).abs().max()) / scale)
    import flag_gems

    flag_gems.only_enable(include=["mm"])
    out = a @ b
    torch.cuda.synchronize(dev)
    e_gems = float(((out.float().cpu().double() - ref).abs().max()) / scale)
    return {"dtype": dn, "M": m, "K": k, "N": n, "KLX_USE_AUTOTUNE": autotune,
            "native_rel": e_native, "flaggems_rel": e_gems,
            "flaggems_ok": e_gems < max(5e-2, 8 * e_native)}
