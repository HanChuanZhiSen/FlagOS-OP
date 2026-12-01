# 注册: 路线 A1（torch 算子替换 · aten 私有稀疏原语宿主）。
#
# 宿主绑定（issue #57 实现范围 1）: torch.sparse.mm 默认入口绑定
# ``aten::_sparse_mm``（torch/sparse/__init__.py:77）; torch.spmm 是
# torch.mm 的别名（→ aten::mm, 保留稠密行为不注册——issue 明确要求）。
# 故本算子注册 **aten::_sparse_mm**。
#
# thead-ppu 注册 key = **AutogradCUDA**（thead 范式 + 自带反向, 理由与
# 递归/autocast 实证同 ops/native_layer_norm/register.py 文件头;
# known-issues #19.3 inference_mode 零命中为平台边界）。
#
# autograd: 自建反向（原生稀疏 autograd 在 PPU 不可用——cusparse 缺口,
# 见 kernel/thead_ppu.py 文件头取证）; d_vals/dB 走 COO 组合
# （ops/spmm/reference.py 同式, 原生 index_add/sum 组合无递归）。
#
# 调用计数: pid 分片文件（docs/testing.md「pid 分片」）。
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"_sparse_mm": 0}
_COUNT_BASE = os.environ.get("A1_SPARSE_MM_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None


def _bump() -> None:
    CALL_COUNT["_sparse_mm"] = CALL_COUNT.get("_sparse_mm", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_sparse_mm"] = counts.get("_sparse_mm", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


_BACKENDS = {"thead-ppu": "thead_ppu"}


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}")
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


class _SparseMmFn(torch.autograd.Function):
    """index_add 组合 forward + COO 组合反向（稀疏结构视为常量）。"""

    @staticmethod
    def forward(ctx, csr, dense):
        try:
            from .kernel.thead_ppu import spmm_ppu
        except ImportError:
            from kernel.thead_ppu import spmm_ppu
        ctx.save_for_backward(csr, dense)
        return spmm_ppu(csr, dense)

    @staticmethod
    def backward(ctx, grad_out):
        csr, dense = ctx.saved_tensors
        try:
            from .kernel.thead_ppu import spmm_backward_ppu
        except ImportError:
            from kernel.thead_ppu import spmm_backward_ppu
        d_vals, dB = spmm_backward_ppu(csr, dense, grad_out.contiguous())
        # dA: CSR values 张量（稀疏结构常量, autograd 语义）
        dA = torch.sparse_csr_tensor(
            csr.crow_indices(), csr.col_indices(), d_vals, csr.shape,
            device=csr.device) if ctx.needs_input_grad[0] else None
        return dA, (dB if ctx.needs_input_grad[1] else None)


def _native_fallback_keyset(t: torch.Tensor):
    """非 CSR 输入的原生回退键集（按输入设备取后端键）。

    生产注册在 AutogradCUDA——后端键 redispatch 直达原生 kernel, 无回环
    （评审 2026-11-30 第 1 点: 非 CSR 输入必须继续走原生路径, 注册前
    可运行的 COO × dense 不因注册而破坏）。"""
    backend = {"cuda": "CUDA", "cpu": "CPU"}.get(
        t.device.type, "CUDA")
    return torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, backend))


def _sparse_mm_aten(self, dense, counter=None):
    """aten::_sparse_mm(Tensor self, Tensor dense) -> Tensor

    注册范围收窄（评审 2026-11-30 第 1 点）: 仅 CSR 输入进入本交付实现;
    非 CSR（COO 等）走原生路径（注册前可运行的调用不因注册而破坏）。
    CSR 混 dtype 显式报错（不再静默接受 fp32 CSR + fp16 dense）。

    计数语义（评审 2026-11-30 第二轮第 1 点）: `_bump` 与 counter 仅在
    **布局与 dtype 守卫通过之后**（即真正执行交付 CSR 实现的调用）触发
    ——COO 原生回退与混 dtype 拒绝不计数。
    """
    if getattr(self, "layout", None) is not torch.sparse_csr:
        keyset = _native_fallback_keyset(self)
        return torch.ops.aten._sparse_mm.default.redispatch(
            keyset, self, dense)
    if self.dtype != dense.dtype:
        raise ValueError(
            f"spmm expects self and dense to have the same dtype, got "
            f"{self.dtype} and {dense.dtype}")
    # 计数语义（评审 2026-11-30 第三轮第 1 点）: **成功返回**的 CSR 调用
    # 才计入交付命中（守卫后、平台/形状校验失败与异常路径均不计数;
    # 尝试数排查可用 hit_times 之外的独立通道另行扩展）
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and (dense.requires_grad or self.values().requires_grad):
        out = _SparseMmFn.apply(self, dense)
        _bump()
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
        return out
    try:
        from .kernel.thead_ppu import spmm_ppu
    except ImportError:
        from kernel.thead_ppu import spmm_ppu
    out = spmm_ppu(self, dense)
    _bump()
    if counter is not None:
        counter["n"] = counter.get("n", 0) + 1
    return out


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 _sparse_mm 到 aten；Library 必须保持引用。

    counter 经参数传入 impl（而非外层 wrapper 预递增）: 计数发生在
    布局/dtype 守卫通过之后——仅真正执行交付 CSR 实现的调用计数
    （评审 2026-11-30 第二轮第 1 点: COO 原生回退不计数, 训练验收单独
    统计交付实现命中）。
    """
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r} 需要可用的 PPU 设备（thead-ppu）")
    fn = _sparse_mm_aten
    if counter is not None:
        def fn(self, dense):
            return _sparse_mm_aten(self, dense, counter=counter)
    _LIB = torch.library.Library("aten", "IMPL")
    _LIB.impl("_sparse_mm", fn, dispatch_key)
    return _LIB


# 统一入口别名（与 A2/B 插件约定对齐）
register = register_a1
