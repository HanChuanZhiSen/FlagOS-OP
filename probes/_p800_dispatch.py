"""dispatch key 命中取证: 六入口在 AutogradCUDA / CUDA 两键下的拦截行为。

做法沿用 ops/embedding/probes/thead_first_probe.py 先例: 每 (算子, key) 一个
独立子进程（known-issues #19.4: Library 须持有引用），五探针计数——

    grad_no_rg / grad_rg(+backward) / no_grad / inference_mode / aten_direct

注册的计数 wrapper 是**不递归的委托**（只取证「拦没拦到」，不改数值语义）:

  * AutogradCUDA 键: redispatch 到后端键 CUDA（原生 kernel 或 composite）；
  * CUDA 键: 用**其它** aten 算子名手工组合——不回同名算子，防 CUDA 键
    redispatch 重入自身（thead 稠密组 PLATFORM 记录的 RecursionError）。

因此 CUDA 键下 wrapper 的输出与原生不逐位相同（组合分解 vs 厂商融合），
本探针同时记录两者 abs/rel 差，供「委托实现该用哪个 redispatch 键」参考。
``native_layer_norm`` / ``_softmax`` / ``gelu_backward`` 另记「公开 API 是否
经分解落到本算子」（public 列）。
"""
from __future__ import annotations

import torch

from _p800_common import absrel, rand, schema, summarize_kernel_source, t

EPS = 1e-5
IMPL_NAMES = {
    "linear": "linear.default", "layer_norm": "layer_norm.default",
    "native_layer_norm": "native_layer_norm.default", "softmax": "softmax.int",
    "_softmax": "_softmax.default", "gelu": "gelu.default",
    "gelu_backward": "gelu_backward.default",
}


def _manual(op_id, *args, **kwargs):
    """CUDA 键下的非递归委托（其它算子名组合）。"""
    if op_id == "linear":
        x, w = args[0], args[1]
        b = args[2] if len(args) > 2 else None
        y = torch.matmul(x, w.t()) if w.dim() == 2 else x * w
        return y if b is None else y + b
    if op_id in ("layer_norm", "native_layer_norm"):
        x, shape = args[0], args[1]
        w = args[2] if len(args) > 2 else None
        b = args[3] if len(args) > 3 else None
        eps = args[4] if len(args) > 4 else EPS
        dims = tuple(range(x.dim() - len(shape), x.dim()))
        xf = x.float()
        mu = xf.mean(dims, keepdim=True)
        rstd = ((xf - mu).pow(2).mean(dims, keepdim=True) + eps).rsqrt()
        y = (xf - mu) * rstd
        if w is not None:
            y = y * w.float()
        if b is not None:
            y = y + b.float()
        y = y.to(x.dtype)
        if op_id == "layer_norm":
            return y
        return y, mu.reshape(-1), rstd.reshape(-1)
    if op_id in ("softmax", "_softmax"):
        x, dim = args[0], args[1]
        dtype = (args[2] if len(args) > 2 else kwargs.get("dtype")) \
            if op_id == "softmax" else (torch.float32 if args[2] else None)
        xf = x.float() if dtype is not None else x
        e = torch.exp(xf - xf.amax(dim, keepdim=True))
        return e / e.sum(dim, keepdim=True)
    if op_id == "gelu":
        x, approx = args[0], kwargs.get("approximate", "none")
        xf = x.float()
        if approx == "tanh":
            return (0.5 * xf * (1 + torch.tanh(
                0.7978845608028654 * (xf + 0.044715 * xf ** 3)))).to(x.dtype)
        return (0.5 * xf * (1 + torch.erf(xf * 0.7071067811865476))).to(x.dtype)
    # gelu_backward
    g, x, approx = args[0], args[1], kwargs.get("approximate", "none")
    xf = x.float()
    if approx == "tanh":
        u = 0.7978845608028654 * (xf + 0.044715 * xf ** 3)
        tu = torch.tanh(u)
        d = 0.5 * (1 + tu) + 0.5 * xf * (1 - tu ** 2) * 0.7978845608028654 * (
            1 + 3 * 0.044715 * xf ** 2)
    else:
        d = 0.5 * (1 + torch.erf(xf * 0.7071067811865476)) + \
            xf * torch.exp(-0.5 * xf ** 2) * 0.3989422804014327
    return (g.float() * d).to(x.dtype)


def _inputs(op_id, dev, requires_grad):
    s = 20261128
    x = rand((16, 128), "fp32", dev, s)
    if op_id == "linear":
        w, b = rand((64, 128), "fp32", dev, s + 1), rand((64,), "fp32", dev, s + 2)
    elif op_id == "softmax":
        w, b = None, None
    else:
        w, b = rand((128,), "fp32", dev, s + 1), rand((128,), "fp32", dev, s + 2)
    if requires_grad:
        for v in (x, w, b):
            if v is not None:
                v.requires_grad_(True)
    return x, w, b


def _public(op_id, x, w, b):
    F = torch.nn.functional
    if op_id == "linear":
        return F.linear(x, w, b)
    if op_id in ("layer_norm", "native_layer_norm"):
        return F.layer_norm(x, (128,), w, b, EPS)
    if op_id in ("softmax", "_softmax"):
        return F.softmax(x, -1)
    return F.gelu(x, approximate="none")


def _direct(op_id, x, w, b):
    if op_id == "linear":
        return torch.ops.aten.linear(x, w, b)
    if op_id == "layer_norm":
        return torch.ops.aten.layer_norm(x, [128], w, b, EPS)
    if op_id == "native_layer_norm":
        return torch.ops.aten.native_layer_norm(x, [128], w, b, EPS)[0]
    if op_id == "softmax":
        return torch.ops.aten.softmax(x, -1)
    if op_id == "_softmax":
        return torch.ops.aten._softmax(x, -1, False)
    if op_id == "gelu":
        return torch.ops.aten.gelu(x, approximate="none")
    return torch.ops.aten.gelu_backward(torch.ones_like(x), x, approximate="none")


def run_key_probe(op_id: str, key: str, dev: str) -> dict:
    """单 (算子, key) 子进程体。"""
    torch = t()
    calls = {"n": 0}
    name = IMPL_NAMES[op_id]
    op = getattr(torch.ops.aten, name.rsplit(".", 1)[0])
    overload = getattr(op, name.rsplit(".", 1)[1])
    cuda_ks = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)

    def wrapper(*args, **kwargs):
        calls["n"] += 1
        if key == "AutogradCUDA":
            return overload.redispatch(cuda_ks, *args, **kwargs)
        return _manual(op_id, *args, **kwargs)

    res = {"op": op_id, "impl_name": name, "schema": schema(name.split(".")[0], name.split(".")[1]),
           "dispatch_key": key, "native_kernels": summarize_kernel_source("aten::" + name),
           "probes": {}}
    x, w, b = _inputs(op_id, dev, False)
    base = _direct(op_id, x, w, b)                     # 注册前原生

    lib = torch.library.Library("aten", "IMPL")
    # 默认重载注册须用裸名（Library.impl 不接受 ".default" 后缀）;
    # 非默认重载必须带重载名（softmax 只有 int/Dimname/int_out, 无 default）。
    lib.impl(name.replace(".default", ""), wrapper, key)
    res["has_kernel"] = torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::" + name.replace(".default", ""), key)

    # 注册后直调（经 wrapper）vs 原生: AutogradCUDA→CUDA redispatch 应逐位同;
    # CUDA 键的手工组合只保证数值接近。
    wrapped = _direct(op_id, *_inputs(op_id, dev, False))
    res["vs_native"] = absrel(wrapped[0] if isinstance(wrapped, tuple) else wrapped, base)

    def count(fn):
        before = calls["n"]
        out = fn()
        return calls["n"] - before, out

    # 1) grad mode, 无 requires_grad
    n, _ = count(lambda: _public(op_id, *_inputs(op_id, dev, False)))
    res["probes"]["grad_no_rg"] = n
    # 2) grad mode + requires_grad + backward
    xr, wr, br = _inputs(op_id, dev, True)
    n, out = count(lambda: _public(op_id, xr, wr, br))
    res["probes"]["grad_rg"] = n
    res["probes"]["grad_rg_has_grad_fn"] = bool(getattr(out, "grad_fn", None) is not None)
    try:
        n2 = calls["n"]
        out.float().sum().backward()
        grads = [v.grad for v in (xr, wr, br) if v is not None and v.grad is not None]
        res["probes"]["grad_rg_backward"] = (
            f"+{calls['n'] - n2} hits; finite="
            f"{all(bool(torch.isfinite(g).all()) for g in grads)}")
    except Exception as e:  # noqa: BLE001
        res["probes"]["grad_rg_backward"] = f"{type(e).__name__}: {str(e)[:160]}"
    # 3) no_grad / 4) inference_mode
    xng = _inputs(op_id, dev, False)
    with torch.no_grad():
        res["probes"]["no_grad"] = count(lambda: _public(op_id, *xng))[0]
    with torch.inference_mode():
        res["probes"]["inference_mode"] = count(lambda: _public(op_id, *xng))[0]
    # 5) 直调 aten
    res["probes"]["aten_direct"] = count(lambda: _direct(op_id, *xng))[0]
    res["hit_probes"] = [k for k, v in res["probes"].items() if isinstance(v, int) and v > 0]
    return res


def key_matrix(dev) -> dict:
    """全部 (算子, key) 的命中矩阵（由运行器逐格分叉子进程后合并）。"""
    return {op: {k: "forked" for k in ("AutogradCUDA", "CUDA")} for op in IMPL_NAMES}


def list_op_ids():
    return list(IMPL_NAMES)


# 公开 API → 实际分发的 aten 重载（TorchDispatchMode 记录调用序）。
# 「逐项列出重载 / 真实落点」的直接证据: 注册了没被公开 API 走到的 aten 算子,
# 在真实模型里就是零命中。
def _leaf(x):
    return x.detach().clone().requires_grad_(True)


def _api_table(dev):
    torch = t()
    F = torch.nn.functional
    s = 20261128
    x2, w, b = rand((8, 64), "fp32", dev, s), rand((32, 64), "fp32", dev, s + 1), rand((32,), "fp32", dev, s + 2)
    x3 = rand((4, 8, 64), "fp32", dev, s + 3)
    ln_w, ln_b = rand((128,), "fp32", dev, s + 4), rand((128,), "fp32", dev, s + 5)
    xl = rand((16, 128), "fp32", dev, s + 6)
    xs = rand((32, 3072), "fp32", dev, s + 7)
    torch.manual_seed(0)
    linear_mod = torch.nn.Linear(64, 32).to(dev)
    torch.manual_seed(0)
    ln_mod = torch.nn.LayerNorm(128).to(dev)
    gelu_mod = torch.nn.GELU().to(dev)
    table = {
        "F.linear_2d_bias": lambda: F.linear(x2, w, b),
        "F.linear_2d_nobias": lambda: F.linear(x2, w),
        "F.linear_3d_bias": lambda: F.linear(x3, w, b),
        "F.linear_3d_nobias": lambda: F.linear(x3, w),
        "nn.Linear_2d": lambda: linear_mod(x2),
        "aten.linear_direct": lambda: torch.ops.aten.linear(x2, w, b),
        "F.layer_norm": lambda: F.layer_norm(xl, (128,), ln_w, ln_b, 1e-5),
        "F.layer_norm_no_affine": lambda: F.layer_norm(xl, (128,)),
        "nn.LayerNorm": lambda: ln_mod(xl),
        "aten.layer_norm_direct": lambda: torch.ops.aten.layer_norm(xl, [128], ln_w, ln_b, 1e-5),
        "F.softmax": lambda: F.softmax(xs, -1),
        "Tensor.softmax": lambda: xs.softmax(-1),
        "torch.softmax": lambda: torch.softmax(xs, -1),
        "F.softmax_dtype_f32": lambda: F.softmax(xs.half(), -1, dtype=torch.float32),
        "aten.softmax_int_direct": lambda: torch.ops.aten.softmax(xs, -1),
        "F.gelu_none": lambda: F.gelu(xl),
        "F.gelu_tanh": lambda: F.gelu(xl, approximate="tanh"),
        "nn.GELU": lambda: gelu_mod(xl),
        "aten.gelu_direct": lambda: torch.ops.aten.gelu(xl),
    }
    backward = {
        "backward_F.linear_2d_bias": lambda: F.linear(_leaf(x2), _leaf(w), _leaf(b)).float().sum().backward(),
        "backward_nn.Linear": lambda: linear_mod(_leaf(x2)).float().sum().backward(),
        "backward_F.layer_norm": lambda: F.layer_norm(_leaf(xl), (128,), ln_w, ln_b, 1e-5).float().sum().backward(),
        "backward_nn.LayerNorm": lambda: ln_mod(_leaf(xl)).float().sum().backward(),
        "backward_F.softmax": lambda: F.softmax(_leaf(xs), -1).float().sum().backward(),
        "backward_F.gelu_none": lambda: F.gelu(_leaf(xl)).float().sum().backward(),
        "backward_F.gelu_tanh": lambda: F.gelu(_leaf(xl), approximate="tanh").float().sum().backward(),
    }
    return table, backward


def api_landing(dev) -> dict:
    """公开 API（含 nn 模块与反向）实际分发的 aten 重载序列。"""
    from torch.utils._python_dispatch import TorchDispatchMode

    out = {}
    table, backward = _api_table(dev)
    for group, tab in (("forward", table), ("backward", backward)):
        out[group] = {}
        for name, fn in tab.items():
            seen = []

            class _Mode(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    seen.append(str(func))                   # e.g. aten.addmm.default
                    return func(*args, **(kwargs or {}))

            try:
                with _Mode():
                    fn()
                torch.cuda.synchronize(dev)
                # 去重保序, 同时保留调用次数
                order, counts = [], {}
                for op in seen:
                    if op not in counts:
                        order.append(op)
                    counts[op] = counts.get(op, 0) + 1
                out[group][name] = [f"{op}×{counts[op]}" if counts[op] > 1 else op for op in order]
            except Exception as e:  # noqa: BLE001
                out[group][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return out
