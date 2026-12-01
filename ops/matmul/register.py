# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# matmul 是标准 aten 公开算子，宿主决定交付路径 = A1。
# thead-ppu 算子本地注册 key = **AutogradCUDA**（ops/sdpa/PLATFORM.md §3c
# 先例; known-issues #19.3 inference_mode 零命中为平台边界）。
#
# ⚠️ 公共目录冲突登记（issue #55 明确排除项条款）: ops/matmul 公共骨架
# 在 main 落地; PR #35（昆仑芯 P800）/ PR #53（寒武纪 MLU590）在途,
# 其平台范围与 perf 注册须在合入时按 MERGE.md 七步流程合并, PPU 范围
# 由本目录 PLATFORM.md 单独登记, 不互相推广。
#
# autograd: 委托原生——原生 autograd 节点随后端键 redispatch 自动建立。
#
# 调用计数: pid 分片文件（docs/testing.md「pid 分片」）。
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"matmul": 0}
_COUNT_BASE = os.environ.get("A1_MATMUL_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None


def _bump() -> None:
    CALL_COUNT["matmul"] = CALL_COUNT.get("matmul", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["matmul"] = counts.get("matmul", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


_BACKENDS = {"thead-ppu": "thead_ppu"}


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}"
                "（新平台接入见 ops/matmul/MERGE.md 与 PR #35/#53 合并流程）")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradCUDA", "CUDA"):
        return "thead_ppu"
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: AutogradCUDA/CUDA"
        "（或显式传 platform）")


def _probe_ok(backend: str) -> bool:
    if backend != "thead_ppu":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return any(
            "PPU" in torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


class _MatmulFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch 下探厂商 GEMM）+ 分形态组合反向。

    反向覆盖（aten::matmul 导数公式的主形态; backward 内调用走
    no_grad, 且 aten::mm/matmul 与本注册不同名无递归）:
      - 2D @ 2D:            dA = g @ Bᵀ;       dB = Aᵀ @ g
      - ND(...) @ 2D:       dA = (g @ Bᵀ);     dB = A2ᵀ @ g2（reshape 2D）
      - 2D @ ND(广播批维):  dA = Aᵀ @ g2;      dB = g @ Aᵀ（批广播后逐批）
      - ND @ ND 同批:       dA = g @ Bᵀ;       dB = Aᵀ @ g（逐批）
      - 含广播批维: 先 expand 侧对批维求和还原。
      - 1D 形态 reshape 为 2D 处理后还原。
    """

    @staticmethod
    def forward(ctx, a, b):
        try:
            from .kernel.thead_ppu import matmul_ppu
        except ImportError:
            from kernel.thead_ppu import matmul_ppu
        ctx.save_for_backward(a, b)
        return matmul_ppu(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        with torch.no_grad():
            da, db = _matmul_backward(g, a, b,
                                      ctx.needs_input_grad[0],
                                      ctx.needs_input_grad[1])
        return da, db


def _matmul_backward(g, a, b, need_a, need_b):
    """按 aten::matmul 导数公式分形态组合（与 torch native 语义一致）。"""
    # 1D 形态先升维。M/N 被压缩到 batch 维的部分通过 sum_to_size 还原，
    # 广播批维在同一处归约，因此一维、三维和广播混合形态共用一套逻辑。
    a1d = a.dim() == 1
    b1d = b.dim() == 1
    a2 = a.reshape(1, -1) if a1d else a
    b2 = b.reshape(-1, 1) if b1d else b
    if a1d and b1d:          # (K)@(K) -> ()
        g2 = g.reshape(1, 1)
    elif a1d:                # (K)@(K,N) -> (N)
        g2 = g.reshape(*b2.shape[:-2], 1, b2.shape[-1])
    elif b1d:                # (M,K)@(K) -> (M)
        g2 = g.reshape(*a2.shape[:-2], a2.shape[-2], 1)
    else:
        g2 = g

    da = db = None
    if need_a:
        da = torch.matmul(g2, b2.transpose(-1, -2)).sum_to_size(a2.shape)
        if a1d:
            da = da.reshape(-1)
    if need_b:
        db = torch.matmul(a2.transpose(-1, -2), g2).sum_to_size(b2.shape)
        if b1d:
            db = db.reshape(-1)
    return da, db


def matmul_direct_aten(self, other):
    """CUDA **基键**直调 impl（C2 注入专用; 与生产 impl 的区别见
    kernel.matmul_ppu_direct docstring; autocast 覆盖边界与 linear
    基键口径同——仅用于 C2 注入子进程, 生产注册仍 AutogradCUDA）。"""
    _bump()
    try:
        from .kernel.thead_ppu import matmul_ppu_direct
    except ImportError:
        from kernel.thead_ppu import matmul_ppu_direct
    return matmul_ppu_direct(self, other)


def matmul_aten(self, other):
    """aten::matmul(Tensor self, Tensor other) -> Tensor"""
    _bump()
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and (self.requires_grad or other.requires_grad):
        return _MatmulFn.apply(self, other)
    try:
        from .kernel.thead_ppu import matmul_ppu
    except ImportError:
        from kernel.thead_ppu import matmul_ppu
    return matmul_ppu(self, other)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 matmul 到 aten；Library 必须保持引用（thead 范式:
    AutogradCUDA + 分形态自带反向, 理由同 ops/native_layer_norm/register.py）。"""
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r} 需要可用的 PPU 设备（thead-ppu）")
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = matmul_direct_aten if dispatch_key == "CUDA" else matmul_aten
    fn = base_fn
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    _LIB.impl("matmul", fn, dispatch_key)
    return _LIB


register = register_a1
