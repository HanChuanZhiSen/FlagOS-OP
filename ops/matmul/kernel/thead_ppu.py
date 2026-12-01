"""T-head PPU (ZW810E) matmul backend — native 委托（复用路线）。

台账结论（issue #55; probes/thead_dense_p0_probe.py 真机取证, 卡6）:

- ``aten::matmul`` 原生可用: 2D fp16 与 3D bf16 广播均通过
  （fp16 abs err 3.9e-3, bf16 err 0.0——abs 口径, GEMM 判卷用 5e-2 rel）。
- GEMM 是厂商库强项; PPU Triton `tl.dot` 精度降级（sdpa §3c: 64³
  rel≈7e-4）→ **不自研 Triton GEMM, 生产委托原生**（issue #55: 任务
  重点是确认 PPU 后端是否可复用）。
- 与在途 PR 的关系: PR #35（P800）/ PR #53（MLU590）不属于本平台交付;
  本目录在 main 上落地公共 ops/matmul 骨架, 平台范围见 PLATFORM.md /
  MERGE.md（issue #55 明确排除项条款）。
"""
from __future__ import annotations

import torch

PLATFORM = "thead-ppu"
SUPPORTED_DEVICE_TYPES = ("cuda",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_PPU_STACK = None


def _has_ppu_stack() -> bool:
    global _HAS_PPU_STACK
    if _HAS_PPU_STACK is None:
        try:
            from triton.runtime import driver
            if "PPU" in type(driver.active).__name__:
                _HAS_PPU_STACK = True
                return True
        except Exception:
            pass
        try:
            _HAS_PPU_STACK = torch.cuda.is_available() and any(
                "PPU" in torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            )
        except Exception:
            _HAS_PPU_STACK = False
    return _HAS_PPU_STACK


def _device_is_ppu(device: torch.device) -> bool:
    if device.type not in SUPPORTED_DEVICE_TYPES:
        return False
    try:
        return "PPU" in torch.cuda.get_device_name(device)
    except Exception:
        return False


def _validate(self: torch.Tensor, other: torch.Tensor) -> None:
    if not _has_ppu_stack():
        raise RuntimeError(
            f"matmul 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 PPU 栈"
            "（见 ops/matmul/PLATFORM.md）")
    for name, t in [("self", self), ("other", other)]:
        if t.device.type not in SUPPORTED_DEVICE_TYPES \
                or not _device_is_ppu(t.device):
            raise RuntimeError(
                f"matmul 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {t.device!r}（非 PPU 栈）")
        if t.dtype not in SUPPORTED_DTYPES:
            raise RuntimeError(
                f"matmul thead backend 不支持 {name}.dtype={t.dtype}"
                "（其他 dtype 由 register 层走原生回退）")


def matmul_ppu(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """PPU 生产实现: 委托原生 ``aten::matmul``（redispatch 防 A1 递归）。

    redispatch 键口径（PLATFORM.md, 真机实证 2026-11-25）: 后端键 CUDA
    直下厂商 kernel——CompositeExplicitAutograd 落到组合分解, 累加序
    不同致半精度数值分化（bf16 LN 差 0.031 同源实证）。
    """
    _validate(self, other)
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.matmul.default.redispatch(keyset, self, other)


def _should_fold(tensor1: torch.Tensor, tensor2: torch.Tensor) -> bool:
    """ATen LinearAlgebra::should_fold 复刻（无 out= 口径——本 route 不
    实现 out 变体, 对应原生 ``!has_out`` 分支）。"""
    tensor1_larger = tensor1.dim() >= tensor2.dim()
    t1 = tensor1 if tensor1_larger else tensor2.transpose(-1, -2)
    dim_t1 = t1.dim()
    dim_t2 = tensor2.dim() if tensor1_larger else tensor1.dim()
    if not (dim_t1 >= 3 and dim_t2 <= 2):
        return False
    t2_requires_grad = (tensor2.requires_grad if tensor1_larger
                        else tensor1.requires_grad)
    if t2_requires_grad:
        # 原生: 梯度内存优化（避免 backward 实例化 b*n*k 张量）
        return True
    if tensor1.dim() == 2:
        return False
    if t1.numel() == 0:
        return True
    shape = t1.shape
    strides = t1.stride()
    for i in range(dim_t1 - 2):
        if strides[i] != strides[i + 1] * shape[i + 1]:
            return False
    return True


def _matmul_route(tensor1: torch.Tensor,
                  tensor2: torch.Tensor) -> torch.Tensor:
    """ATen LinearAlgebra::_matmul_impl 内核分派复刻（纯函数, 无设备
    校验——CPU 单测逐位对拍 torch.matmul; 真机逐位一致由「同 kernel 同
    形态」保证, thead-ppu-c2 实证见 matmul PLATFORM.md）。

    分派表（与原生逐条对应）:
      1D×1D→dot · 2D×1D→mv · 1D×2D→unsqueeze(0).mm().squeeze_(0)
      2D×2D→mm · ND×(1D|2D) 且可折叠→reshape+mm/mv（should_fold）
      其余（≥3D 广播）→ expand+reshape+bmm
    """
    d1, d2 = tensor1.dim(), tensor2.dim()
    if d1 == 0 or d2 == 0:
        raise RuntimeError(
            "both arguments to matmul need to be at least 1D, but they are "
            f"{d1}D and {d2}D")
    if d1 == 1 and d2 == 1:
        return torch.dot(tensor1, tensor2)
    if d1 == 2 and d2 == 1:
        return torch.mv(tensor1, tensor2)
    if d1 == 1 and d2 == 2:
        return tensor1.unsqueeze(0).mm(tensor2).squeeze_(0)
    if d1 == 2 and d2 == 2:
        return torch.mm(tensor1, tensor2)
    if _should_fold(tensor1, tensor2):
        transpose = d2 > d1
        t1 = tensor2.transpose(-1, -2) if transpose else tensor1
        t2 = tensor2 if not transpose else (
            tensor1.t() if d1 == 2 else tensor1)
        output_shape = list(t1.shape[:-1])
        folded_dim1 = 1
        for s in output_shape:
            folded_dim1 *= s
        t2_is_matrix = t2.dim() == 2
        if t2_is_matrix:
            output_shape.append(t2.shape[1])
        t1_folded = t1.reshape(folded_dim1, t1.shape[-1])
        if t2_is_matrix:
            output = t1_folded.mm(t2).view(output_shape)
            # 原生 mT 语义（末两维转置, 3D 输出安全——.t() 只接受 ≤2D,
            # 评审 2026-11-30 回归 (3,4)@(2,4,5) 双侧梯度折叠向实证）
            return output.transpose(-1, -2).contiguous() if transpose \
                else output
        return t1_folded.mv(t2).view(output_shape)
    n = tensor1.shape[-2] if d1 > 1 else 1
    m1 = tensor1.shape[-1]
    batch1 = list(tensor1.shape[:max(d1 - 2, 0)])
    m2 = tensor2.shape[-2] if d2 > 1 else tensor2.shape[0]
    p = tensor2.shape[-1] if d2 > 1 else 1
    batch2 = list(tensor2.shape[:max(d2 - 2, 0)])
    output_shape = list(torch.broadcast_shapes(batch1, batch2))
    expand_batch = 1
    for s in output_shape:
        expand_batch *= s
    t1_expanded = tensor1.expand(output_shape + [n, m1]) \
        .reshape(expand_batch, n, m1)
    vector_rhs = d2 == 1
    if vector_rhs:
        t2_expanded = tensor2.expand(output_shape + [m2]) \
            .reshape(expand_batch, m2).unsqueeze(2)
    else:
        t2_expanded = tensor2.expand(output_shape + [m2, p]) \
            .reshape(expand_batch, m2, p)
    out_shape = list(output_shape)
    if d1 > 1:
        out_shape.append(n)
    if d2 > 1:
        out_shape.append(p)
    if vector_rhs:
        return t1_expanded.bmm(t2_expanded).squeeze(-1).view(out_shape)
    return t1_expanded.bmm(t2_expanded).view(out_shape)


def matmul_ppu_direct(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """CUDA **基键**直调（C2 注入口径——基键注册后 ``matmul_ppu`` 的同名
    redispatch 重入自身, 必须绕开 aten::matmul 走内核分解）。

    原生分派/折叠条件逐条复刻（``_matmul_route``）, 逐位一致实证与
    边界登记见 ops/matmul/PLATFORM.md。同进程若亦注册其余交付算子,
    组合不涉及其他 aten 名（dot/mv/mm/bmm 均非本批交付集）——无族内
    交叉计数。
    """
    _validate(self, other)
    return _matmul_route(self, other)
