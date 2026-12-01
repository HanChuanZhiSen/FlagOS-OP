#!/usr/bin/env python3
"""P800 稠密/稀疏组探针公共件（issues #64/#65/#66 前置取证）。

口径:
  * 随机输入一律 **CPU generator 生成后搬运**（跨设备可重放，seed 入档）；
    参考值在 CPU float64 上用 torch 原语独立计算（P800 无 fp64）。
  * 相对误差 = max_abs / max|ref|（docs/acceptance.md GEMM 档口径）。
"""
from __future__ import annotations

import hashlib
import importlib.metadata as _md
import math
import os
import re
import subprocess
import sys
from pathlib import Path

DTYPE_NAMES = ("fp16", "bf16", "fp32")
_DTYPES: dict = {}


def t():
    """惰性导入 torch（子进程启动即绑定 torch_xmlir 栈）。"""
    import torch

    if not _DTYPES:
        _DTYPES.update(fp16=torch.float16, bf16=torch.bfloat16,
                       fp32=torch.float32)
    return torch


def dt(name: str):
    return _DTYPES[name]


def schema(op: str, overload: str = "default") -> str:
    return str(getattr(getattr(t().ops.aten, op), overload)._schema)


def rand(shape, dn: str, dev, seed: int):
    """CPU generator → dtype → device。"""
    torch = t()
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).to(dt(dn)).to(dev)


def cpu64(x):
    return x.detach().float().cpu().double()


def absrel(got, ref) -> dict:
    """max_abs 与 rel（除以 max|ref|）；形状不一致如实返回。

    ``ref`` 可以在任意设备、任意浮点 dtype: 搬到 CPU 且 **已是 fp64 的不降精度**
    （fp32 参考被降成 fp32 再比会给 fp32 用例引入舍入噪声）。
    """
    torch = t()
    g = got.detach().float().cpu().double()
    r = ref.detach().cpu()
    r = r if r.dtype == torch.float64 else r.float().double()
    if tuple(g.shape) != tuple(r.shape):
        return {"shape_mismatch": [list(g.shape), list(r.shape)]}
    d = (g - r).abs()
    scale = r.abs().max().clamp_min(1e-30)
    return {"max_abs": float(d.max()), "rel": float(d.max() / scale)}


def classify_compare(got, ref) -> dict:
    """特殊值比较: NaN / ±Inf 符号 / ±0 符号分类一致 + 有限值 abs 误差。"""
    torch = t()
    g = got.detach().float().cpu().reshape(-1)
    r = ref.detach().float().cpu().reshape(-1)
    gn, rn = torch.isnan(g), torch.isnan(r)
    gi, ri = torch.isinf(g), torch.isinf(r)
    finite = ~(gn | rn | gi | ri)
    both_zero = (g == 0) & (r == 0) & finite
    zero_sign_ok = bool((torch.signbit(g[both_zero])
                         == torch.signbit(r[both_zero])).all())
    d = (g[finite] - r[finite]).abs()
    return {
        "n": int(r.numel()),
        "nan_mask_match": bool((gn == rn).all()),
        "inf_mask_sign_match": bool((gi == ri).all()
                                    and (g[gi & ri] == r[gi & ri]).all()),
        "zero_sign_match": zero_sign_ok,
        "finite_max_abs": float(d.max()) if d.numel() else None,
        "n_nan_ref": int(rn.sum()), "n_inf_ref": int(ri.sum()),
        "n_zero_ref": int((r == 0).sum()),
    }


def env_snapshot() -> dict:
    """被测软件栈版本（与 configs/env/p800-kunlunxin-gems5.lock.yaml 同口径）。"""
    def ver(dist):
        try:
            return _md.version(dist)
        except Exception:  # noqa: BLE001
            return None

    snap = {
        "python": sys.version.split()[0], "torch": ver("torch"),
        "torch_xmlir": ver("xmlir"), "xtorch_ops": ver("XTorch-Ops"),
        "triton": ver("triton"), "flag_gems": ver("flag-gems"),
        "vllm": ver("vllm"), "vllm_fl": ver("vllm-plugin-fl"),
        "transformers": ver("transformers"),
    }
    try:
        out = subprocess.run(["xpu-smi"], capture_output=True, text=True,
                             timeout=30)
        snap["xpu_smi_header"] = [ln.strip(" +|") for ln in
                                  (out.stdout or "").splitlines()[:3]
                                  if ln.strip()]
    except Exception as e:  # noqa: BLE001
        snap["xpu_smi_header"] = f"<unavailable: {type(e).__name__}>"
    snap["env"] = {k: os.environ.get(k) for k in (
        "CUDA_VISIBLE_DEVICES", "GEMS_VENDOR", "USE_FLAGGEMS",
        "KLX_USE_AUTOTUNE", "VLLM_FL_PREFER", "VLLM_FL_PLATFORM")}
    return snap


def file_sha256(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gelu_fwd_ref(x64, approx: str):
    """fp64 前向参考（CPU torch 原语）。"""
    torch = t()
    if approx == "none":
        return x64 * 0.5 * (1.0 + torch.erf(x64 / math.sqrt(2.0)))
    inner = math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64 ** 3)
    return 0.5 * x64 * (1.0 + torch.tanh(inner))


def gelu_bwd_ref(x64, approx: str):
    """fp64 反向参考: 对 fp64 前向公式求导（dy=1）。"""
    x = x64.clone().requires_grad_(True)
    y = gelu_fwd_ref(x, approx)
    (g,) = t().autograd.grad(y, x, t().ones_like(y))
    return g


# 复用 flag-fixes tests/test_gelu_boundary.py::build_inputs 的样本集
# （FLAG-OP/flag-fixes cfff6c85, fixes/gelu-kunlunxin-pow）: ±0 / ±Inf / NaN /
# 8 个次正规数 / ±min normal / 最大次正规数 / ±1e-30 / ±1e30 / ±3 / ±0.5。
def boundary_values(dtype) -> list:
    torch = t()
    finfo = torch.finfo(dtype)
    width = 32 if dtype == torch.float32 else 16

    def i2f(v: int) -> float:
        if width == 32:
            return torch.tensor([v], dtype=torch.int32).view(torch.float32).item()
        return torch.tensor([v if v < (1 << 15) else v - (1 << 16)],
                            dtype=torch.int16).view(dtype).item()

    vals = [0.0, -0.0, float("inf"), float("-inf"), float("nan")]
    for v in (1, 2, 3, 8):                      # min_subnormal × {1,2,3,8}
        vals += [i2f(v), -i2f(v)]
    vals += [float(finfo.tiny), -float(finfo.tiny)]
    # nextafter(min_normal, 0): fp32 0x007FFFFF / bf16 0x007F / fp16 0x03FF
    vals += [i2f({torch.float32: 0x007FFFFF, torch.bfloat16: 0x007F,
                  torch.float16: 0x03FF}[dtype])]
    vals += [1e-30, -1e-30, 1e30, -1e30, 3.0, -3.0, 0.5, -0.5]
    return vals


# FlagOS-OP 补充样本（不混入复用集）: 负尾 / 近零
def boundary_extra_values() -> list:
    return [-6.0, -10.0, -20.0, -50.0, -100.0,
            1e-3, -1e-3, 1e-6, -1e-6, 1e-8, -1e-8]


def boundary_fp64(values, approx: str, backward: bool) -> list:
    """Python math 的 fp64 参考（flag-fixes compare_gelu_boundary 同口径）。"""
    def fwd(x):
        if approx == "none":
            return x * 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)
        return 0.5 * x * (1.0 + math.tanh(inner))

    def bwd(x):
        if approx == "none":
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) + \
                x * math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi)
        # d/dx [0.5 x (1 + tanh(u))], u = c (x + k x^3)
        c, k = math.sqrt(2.0 / math.pi), 0.044715
        u = c * (x + k * x ** 3)
        return (0.5 * (1.0 + math.tanh(u))
                + 0.5 * x * (1.0 - math.tanh(u) ** 2) * c * (1.0 + 3.0 * k * x * x))

    f = bwd if backward else fwd
    return [None if (x != x) else f(x) for x in values]


def summarize_kernel_source(op: str) -> dict:
    """aten op 在关键 dispatch key 上的注册来源（厂商 / composite / fallback）。"""
    torch = t()
    watched = ("CUDA", "CPU", "SparseCsrCUDA", "AutogradCUDA", "AutocastCUDA")
    try:
        table = torch._C._dispatch_dump_table(op)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    out = {}
    for line in table.splitlines():
        m = re.match(r"^(\w+): registered at (.+?)(?: \[(\w[\w ]*)\])?$",
                     line.strip())
        if not m:
            continue
        key, src, tag = m.group(1), m.group(2), m.group(3) or ""
        if key not in watched or "fallthrough" in tag:
            continue
        src = re.sub(r"^/home/agent/xpytorch/workspace/[^/]+/XMLIR/build/python/",
                     "XMLIR/", src)
        src = re.sub(r"^/pytorch/(build/)?", "", src)
        src = re.sub(r"^/root/miniconda/envs/[^/]+/lib/python3.10/site-packages/",
                     "site-packages/", src)
        out[key] = f"{tag}: {src}"
    return out


REGISTRY_OPS = [
    "linear", "linear.out", "layer_norm", "native_layer_norm",
    "native_layer_norm.out", "native_layer_norm_backward", "gelu", "gelu.out",
    "gelu_backward", "softmax.int", "softmax.Dimname", "softmax.int_out",
    "_softmax", "_softmax.out", "_softmax_backward_data",
    "_efficient_attention_forward", "_efficient_attention_backward",
    "_scaled_dot_product_efficient_attention", "mm", "addmm", "matmul",
    "_sparse_mm", "_sparse_mm.reduce", "_sparse_mm_reduce_impl",
    "sparse_sampled_addmm", "index_add",
]


def registry_snapshot(dev: str) -> dict:
    """原生 dispatch 注册面: 每个重载的 schema 与关键 key 的 kernel 来源。"""
    torch = t()
    d = torch.device(dev)
    out = {"device_name": torch.cuda.get_device_name(d),
           "capability": list(torch.cuda.get_device_capability(d)),
           "total_mem_GiB": round(torch.cuda.get_device_properties(d).total_memory / 2**30, 1),
           "ops": {}}
    try:                                   # P800 是否支持 fp64（在设备上真算一次）
        x = torch.ones(4, dtype=torch.float64, device=dev)
        float((x * 2).sum().item())
        out["float64_on_device"] = "ok"
    except Exception as e:  # noqa: BLE001
        out["float64_on_device"] = f"{type(e).__name__}: {str(e)[:160]}"
    for name in REGISTRY_OPS:
        base, _, ov = name.partition(".")
        try:
            sch = [str(s) for s in torch._C._jit_get_schemas_for_operator("aten::" + base)
                   if s.name == "aten::" + base and (not ov or s.overload_name == ov)]
        except Exception as e:  # noqa: BLE001
            sch = [f"<schema error {e!r}>"]
        out["ops"][name] = {"schema": sch[0] if sch else None,
                            "kernels": summarize_kernel_source("aten::" + name)}
    return out
