# 基键直调（C2 注入口径）的 CPU 逐位对拍——PR #59 遗留任务
# 「确认 CUDA 基键下的 kernel 直调方式」的离线回归。
#
# 背景: thead-ppu 七算子生产注册在 AutogradCUDA, 而 inference_mode
# （vLLM 前向）下 Autograd 键零命中（known-issues #19.3）→ 真实引擎
# C2 需要基键 CUDA 注册; 但委托型算子的同名 CUDA redispatch 在基键
# 注册后会重入自身（RecursionError, thead-ppu-c2 实证）。解法: 每算子
# 提供 <op>_ppu_direct 基键直调路径——按 ATen 原生分派复刻（linear/
# matmul）或成对委托/out 重载（layer_norm/native_layer_norm/softmax/
# _softmax）; gelu 为自研 Triton kernel 无需直调变体。
#
# 本测试在 CPU 上逐位对拍直调路由与原生入口（同分派复刻 → 同 kernel
# 同形态 → 逐位一致; 真机 PPU 侧逐位一致由 C2 harness 实证记录）。
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.linear.kernel.thead_ppu import _linear_route  # noqa: E402
from ops.matmul.kernel.thead_ppu import _matmul_route  # noqa: E402

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _bitwise(tag, got, ref):
    assert got.shape == ref.shape, f"{tag}: shape {got.shape} != {ref.shape}"
    assert torch.equal(got, ref), (
        f"{tag}: 非逐位一致 max|diff|="
        f"{(got.float() - ref.float()).abs().max().item()}")


# ── matmul: 全形态矩阵（含 should_fold 两向、广播、1D 边界） ──────────
MATMUL_SHAPES = [
    ((8,), (8,)),                      # 1D×1D → dot
    ((4, 8), (8,)),                    # 2D×1D → mv
    ((8,), (8, 6)),                    # 1D×2D → unsqueeze(0).mm().squeeze_
    ((4, 8), (8, 6)),                  # 2D×2D → mm
    ((2, 5, 8), (8, 6)),               # ND×2D 连续 → fold+mm
    ((8, 6), (2, 6, 5)),               # 2D×ND（transpose 折叠向）
    ((2, 5, 8), (8,)),                 # ND×1D → fold+mv
    ((3, 2, 5, 8), (8, 6)),            # 4D×2D 连续 → fold+mm
    ((2, 5, 8), (2, 8, 6)),            # 3D×3D 同批 → bmm
    ((2, 5, 8), (1, 8, 6)),            # 3D×3D 广播批 → expand+bmm
    ((1, 5, 8), (3, 8, 6)),            # 3D×3D 广播批（左侧 1）
    ((4, 2, 5, 8), (2, 8, 6)),         # 4D×3D → expand+bmm
    ((2, 4, 5, 8), (4, 8, 6)),         # 4D×3D 右侧批前缀广播 → expand+bmm
    ((2, 5, 8), (2, 8, 1)),            # 列向量 rhs → bmm+squeeze
]


@pytest.mark.parametrize("s1,s2", MATMUL_SHAPES)
def test_matmul_route_bitwise_cpu(s1, s2):
    torch.manual_seed(0)
    t1 = torch.randn(*s1, dtype=torch.float32)
    t2 = torch.randn(*s2, dtype=torch.float32)
    got = _matmul_route(t1, t2)
    ref = torch.matmul(t1, t2)
    _bitwise(f"matmul {s1}@{s2}", got, ref)
    # 非连续输入形态（stride 路径）: 转置后的 3D×2D
    if len(s1) == 3 and s1[1] == s1[2]:
        t1t = torch.randn(*s1).transpose(1, 2)
        got_t = _matmul_route(t1t, t2)
        _bitwise(f"matmul non-contig {s1}@{s2}", got_t,
                 torch.matmul(t1t, t2))


def test_matmul_route_requires_grad_fold_cpu():
    """原生 should_fold 的梯度内存优化分支（t2 requires_grad → 折叠）。"""
    torch.manual_seed(0)
    t1 = torch.randn(2, 5, 8)
    t2 = torch.randn(8, 6, requires_grad=True)
    got = _matmul_route(t1, t2)
    ref = torch.matmul(t1, t2)
    _bitwise("matmul fold-grad", got, ref)


@pytest.mark.parametrize("dt", DTYPES)
def test_matmul_route_half_precisions_cpu(dt):
    for s1, s2 in [((2, 5, 8), (8, 6)), ((4, 8), (8, 6))]:
        torch.manual_seed(1)
        t1 = torch.randn(*s1, dtype=dt)
        t2 = torch.randn(*s2, dtype=dt)
        _bitwise(f"matmul {dt} {s1}@{s2}", _matmul_route(t1, t2),
                 torch.matmul(t1, t2))


def test_matmul_route_zero_dim_raises_cpu():
    with pytest.raises(RuntimeError, match="at least 1D"):
        _matmul_route(torch.tensor(2.0), torch.randn(4))


# ── linear: 常规/1D 权重/1D 输入/无 bias/末维不匹配 ────────────────────
@pytest.mark.parametrize("dt", DTYPES)
def test_linear_route_bitwise_cpu(dt):
    torch.manual_seed(2)
    x2 = torch.randn(4, 8, dtype=dt)
    x3 = torch.randn(2, 5, 8, dtype=dt)
    x1 = torch.randn(8, dtype=dt)
    w2 = torch.randn(6, 8, dtype=dt)
    w1 = torch.randn(8, dtype=dt)
    b6 = torch.randn(6, dtype=dt)
    cases = [
        ("2d+bias", x2, w2, b6),
        ("2d-nobias", x2, w2, None),
        ("3d+bias", x3, w2, b6),
        ("3d-nobias", x3, w2, None),
        ("1d-in+bias", x1, w2, b6),
        ("1d-in-nobias", x1, w2, None),
        ("1d-weight", x2, w1, None),
        ("1d-in-1d-weight", x1, w1, None),
    ]
    for tag, x, w, b in cases:
        got = _linear_route(x, w, b)
        ref = torch.nn.functional.linear(x, w, b)
        _bitwise(f"linear {tag} {dt}", got, ref)


def test_linear_route_error_parities_cpu():
    """与原生同报错口径: 0 维输入 / 1D 权重带 bias / 末维不匹配。"""
    x0 = torch.tensor(2.0)
    x2 = torch.randn(4, 8)
    w2 = torch.randn(6, 8)
    w1 = torch.randn(8)
    b6 = torch.randn(6)
    with pytest.raises(RuntimeError, match="at least 1D"):
        _linear_route(x0, w2, None)
    with pytest.raises(RuntimeError, match="mat2 must be a matrix"):
        _linear_route(x2, w1, b6)
    xm = torch.randn(2, 5, 6)
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        _linear_route(xm, w2, None)


def test_linear_route_nd_input_vector_weight_cpu():
    """评审 2026-11-30 回归: 多维输入 × 向量权重（(2,3,4)@(4,)）——
    mv 只接受矩阵, ND 输入必须经 matmul 折叠 mv。"""
    torch.manual_seed(7)
    x = torch.randn(2, 3, 4)
    w = torch.randn(4)
    got = _linear_route(x, w, None)
    ref = torch.nn.functional.linear(x, w, None)
    _bitwise("linear ND@1D", got, ref)
    # 4D 形态同口径
    x4 = torch.randn(2, 3, 5, 4)
    got4 = _linear_route(x4, w, None)
    _bitwise("linear 4D@1D", got4, torch.nn.functional.linear(x4, w, None))


def test_linear_route_zero_feature_dim_cpu():
    """评审 2026-11-30 回归: 零特征维 (2,0)@(3,0)——显式折叠行数
    （reshape(-1, 0) 的 -1 推断在空张量上有歧义）; 空积 + bias = bias
    广播。"""
    torch.manual_seed(8)
    x = torch.randn(2, 0)
    w = torch.randn(3, 0)
    b = torch.randn(3)
    got_b = _linear_route(x, w, b)
    ref_b = torch.nn.functional.linear(x, w, b)
    _bitwise("linear K=0 bias", got_b, ref_b)
    got = _linear_route(x, w, None)
    ref = torch.nn.functional.linear(x, w, None)
    _bitwise("linear K=0 nobias", got, ref)
    # 3D 空输入形态
    x3 = torch.randn(2, 5, 0)
    got3 = _linear_route(x3, w, b)
    _bitwise("linear K=0 3D", got3, torch.nn.functional.linear(x3, w, b))


def test_linear_backward_zero_feature_dim_grad_cpu():
    """评审 2026-11-30 第二轮第 2 点: 零特征维**反向**——dInput=(2,0)/
    dWeight=(3,0)（原生形状）; reshape(-1, 0) 歧义在反向同样要显式行数。"""
    from ops.linear.register import _linear_backward
    torch.manual_seed(9)
    x = torch.randn(2, 0, requires_grad=True)
    w = torch.randn(3, 0, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    y = torch.nn.functional.linear(x, w, b)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (2, 0)
    assert w.grad is not None and w.grad.shape == (3, 0)
    assert b.grad is not None and b.grad.shape == (3,)
    g = torch.ones(2, 3)
    gi, gw, gb = _linear_backward(g, x.detach(), w.detach(),
                                  (True, True, True), True)
    _bitwise("K=0 dInput", gi, x.grad)
    _bitwise("K=0 dWeight", gw, w.grad)
    _bitwise("K=0 dBias", gb, b.grad)
    # 3D 空输入（独立叶子, 避免与 2D 用例的梯度累加混淆）
    x3 = torch.randn(2, 5, 0, requires_grad=True)
    w3 = torch.randn(3, 0, requires_grad=True)
    b3 = torch.randn(3, requires_grad=True)
    y3 = torch.nn.functional.linear(x3, w3, b3)
    y3.sum().backward()
    gi3, gw3, gb3 = _linear_backward(torch.ones(2, 5, 3), x3.detach(),
                                     w3.detach(), (True, True, True), True)
    _bitwise("K=0 3D dInput", gi3, x3.grad)
    _bitwise("K=0 3D dWeight", gw3, w3.grad)
    _bitwise("K=0 3D dBias", gb3, b3.grad)


def test_linear_backward_zero_out_features_grad_cpu():
    """评审 2026-11-30 第三轮第 1 点: 零**输出**特征 (2,4)@(0,4)——
    输出 (2,0); dInput=(2,4)/dWeight=(0,4)/dBias=(0,)（原生形状）;
    折叠行数由输入前导维决定（numel//N 在 N=0 除零）。"""
    from ops.linear.register import _linear_backward
    torch.manual_seed(10)
    x = torch.randn(2, 4, requires_grad=True)
    w = torch.randn(0, 4, requires_grad=True)
    b = torch.randn(0, requires_grad=True)
    y = torch.nn.functional.linear(x, w, b)
    assert y.shape == (2, 0)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (2, 4)
    assert w.grad is not None and w.grad.shape == (0, 4)
    assert b.grad is not None and b.grad.shape == (0,)
    g = torch.ones(2, 0)
    gi, gw, gb = _linear_backward(g, x.detach(), w.detach(),
                                  (True, True, True), True)
    _bitwise("N=0 dInput", gi, x.grad)
    _bitwise("N=0 dWeight", gw, w.grad)
    _bitwise("N=0 dBias", gb, b.grad)
    # 前向路由同样覆盖（N=0 与 K=0 组合已在 forward 用例中）
    got = _linear_route(torch.randn(2, 4), w.detach(), b.detach())
    _bitwise("N=0 forward route", got, y.detach())


def test_matmul_route_fold_transpose_grad_cpu():
    """评审 2026-11-30 回归: 双侧需梯度 (3,4)@(2,4,5)——折叠分支的
    转置输出走 mT 语义（末两维; .t() 只接受 ≤2D）。"""
    a = torch.randn(3, 4, requires_grad=True)
    b = torch.randn(2, 4, 5, requires_grad=True)
    got = _matmul_route(a, b)
    ref = torch.matmul(a, b)
    _bitwise("matmul fold-grad 3D-out", got, ref)
    got.sum().backward()
    assert a.grad is not None and b.grad is not None
    # 与原生梯度逐位（原生走同一折叠路径）
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    torch.matmul(a2, b2).sum().backward()
    _bitwise("matmul fold-grad dA vs native", a.grad, a2.grad)
    _bitwise("matmul fold-grad dB vs native", b.grad, b2.grad)


# ── 成对委托/out 重载的语义锚点（CPU 同构验证, PPU 侧真机另证） ────────
def test_layer_norm_pair_delegation_cpu():
    """layer_norm ≡ native_layer_norm[0]（成对委托的逐位依据）。"""
    torch.manual_seed(3)
    for normalized_shape, shape in [((8,), (2, 5, 8)), ((4, 8), (2, 4, 8)),
                                    ((8,), (8,))]:
        x = torch.randn(*shape, dtype=torch.float32)
        w = torch.randn(*normalized_shape)
        b = torch.randn(*normalized_shape)
        l1 = torch.ops.aten.layer_norm(x, list(normalized_shape), w, b, 1e-5)
        l2 = torch.ops.aten.native_layer_norm(
            x, list(normalized_shape), w, b, 1e-5)[0]
        _bitwise(f"LN pair {shape}", l1, l2)


def test_softmax_pair_delegation_cpu():
    """softmax ≡ _softmax（成对委托的逐位依据; dtype 重载为原生「先转
    再算」口径, PPU CUDA 兼容栈 fp16→fp32 走 h2f——直调函数已复刻,
    此处锚定 CPU 可测的转换分支）。"""
    torch.manual_seed(4)
    x = torch.randn(3, 7, dtype=torch.float32)
    _bitwise("softmax pair", torch.ops.aten.softmax(x, -1),
             torch.ops.aten._softmax(x, -1, False))
    x16 = torch.randn(3, 7, dtype=torch.float16)
    _bitwise("softmax dtype32 convert-first pair",
             torch.ops.aten.softmax(x16, -1, torch.float32),
             torch.ops.aten._softmax(x16.float(), -1, False))
    x32 = torch.randn(3, 7, dtype=torch.float32)
    _bitwise("softmax dtype16 pair",
             torch.ops.aten.softmax(x32, -1, torch.float16),
             torch.ops.aten._softmax(x32.half(), -1, False))


def test_native_layer_norm_out_overload_cpu():
    """native_layer_norm.out ≡ .default（out 重载直调的逐位依据）。"""
    torch.manual_seed(5)
    x = torch.randn(2, 5, 8)
    w = torch.randn(8)
    b = torch.randn(8)
    res = torch.ops.aten.native_layer_norm(x, [8], w, b, 1e-5)
    out = torch.empty(x.shape, dtype=x.dtype)
    torch.ops.aten.native_layer_norm.out(
        x, [8], w, b, 1e-5, out0=out,
        out1=torch.empty(res[1].shape, dtype=res[1].dtype),
        out2=torch.empty(res[2].shape, dtype=res[2].dtype))
    _bitwise("native_layer_norm.out", out, res[0])


def test_softmax_out_overload_cpu():
    """_softmax.out ≡ .default（out 重载直调的逐位依据）。"""
    torch.manual_seed(6)
    x = torch.randn(3, 7)
    ref = torch.ops.aten._softmax(x, -1, False)
    out = torch.empty_like(ref)
    torch.ops.aten._softmax.out(x, -1, False, out=out)
    _bitwise("_softmax.out", out, ref)


def test_ln_stat_shape_keepdim_formula():
    """PPU 平台分化: mean/rstd 为 keepdim 形状（平台口径, 分配公式）。"""
    shape, nred = (2, 5, 8), 1
    stat = shape[:len(shape) - nred] + (1,) * nred
    assert stat == (2, 5, 1)


# ── 直调入口与包化导入健全性（无 PPU 环境下 import 不报错） ─────────────
def test_direct_entrypoints_importable_cpu():
    import importlib
    for mod, fn in [
        ("ops.linear.kernel.thead_ppu", "linear_ppu_direct"),
        ("ops.matmul.kernel.thead_ppu", "matmul_ppu_direct"),
        ("ops.layer_norm.kernel.thead_ppu", "layer_norm_ppu_direct"),
        ("ops.native_layer_norm.kernel.thead_ppu",
         "native_layer_norm_ppu_direct_out"),
        ("ops.softmax.kernel.thead_ppu", "softmax_ppu_direct"),
        ("ops._softmax.kernel.thead_ppu", "_softmax_ppu_direct_out"),
    ]:
        f = getattr(importlib.import_module(mod), fn)
        assert callable(f), f"{mod}.{fn} 缺失"


def test_direct_route_guard_rejects_cpu():
    """直调入口在无 PPU 栈环境按平台绑定语义拒绝执行（不静默跑 CPU）。"""
    import importlib
    mod = importlib.import_module("ops.linear.kernel.thead_ppu")
    x2 = torch.randn(4, 8)
    w2 = torch.randn(6, 8)
    if any("PPU" in torch.cuda.get_device_name(i)
           for i in range(torch.cuda.device_count())):
        pytest.skip("PPU 栈在位, 平台拒绝分支不可达")
    with pytest.raises(RuntimeError, match="PPU"):
        mod.linear_ppu_direct(x2, w2, None)
