# Triton 级实现: aten::gelu 的自研设备码路径（thead-ppu 主自研路径）。
#
# 硬约束（本库实测, templates/operator/README「三条硬约束」）:
#   - 启动必须包 device 上下文（known-issues #11），否则首次之后静默 no-op。
#     本栈（thead-ppu dev 容器）无 flag_gems，上下文用 torch.cuda.device；
#     flag_gems 在册的栈优先用其 torch_device_fn（行为等价）。
#   - 纯 elementwise，无 tl.sum 归约，#15a 尾块归约坑不适用；
#     masked load/store 本身安全，仍覆盖非 BLOCK 整倍数维度。
#   - 不用 @triton.autotune（#15b）。
#
# FlagFix/geluFIX（#5867）迁移约定（issue #55 交付要求 2）:
#   根因是 Triton int 字面量指数 × CANN libdevice pow 查表缺 (fp32,int32)
#   条目（边界: ascend 后端）。PPU 栈走 flagtree/triton 3.6.0 PPUDriver，
#   不消费 CANN libdevice，该 KeyError 不可复现——但可迁移的是写法规约:
#   kernel 内超越函数一律传 float 型指数/显式 fp32 中间量，本文件全部
#   用 `x * x` 显式乘法与 fp32 常量，不出现 int 指数调用。
#
# 适用范围（边界见 PLATFORM.md）:
#   - dtype: fp32 / fp16 / bf16（其余走原生回退）
#   - 路由（实测默认路由, 评审 2026-11-30 第 4 点落实）: 仅连续 + 半精度
#     + numel ≥ 8192²（实测 Triton 获胜边界, reports/performance.md——
#     4096² 全 dtype 慢于 native 0.458–0.906×, 1×5000/128×5120 约 0.147×）
#     进入 Triton; 其余形状走原生（生产口径）。阈值待补测后可调。
#   - 非连续输入: ``contiguous()`` 后进 Triton（逐元素值不变 → 输出与
#     原生逐位一致; 原先"非连续走原生回退"在基键注入下会同键重入
#     （RecursionError, 评审 CPU 等价注册复现）——已移除该回退路径）
#   - 0 维 / 空张量: empty_like 直返（无元素可写, 无需回退）
#   - 基键（C2 注入）注册下: 支持的 dtype 全量走 Triton（路由关闭——
#     回退的 CUDA redispatch 会重入自身）; 不支持的 dtype/形状显式报错
#     防回环（基键口径仅用于 C2 注入子进程, 见 PLATFORM.md）
from __future__ import annotations

import torch
import triton
import triton.language as tl

_FALLBACK_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
_SUPPORTED = (torch.float32, torch.float16, torch.bfloat16)
_INT32_MAX = 2**31 - 1
# 实测默认路由阈值: 8192×8192 = 67,108,864 元素（performance.md 实测,
# 半精度 1.088–1.102× 获胜; 4096²=16.7M 慢于 native; 中间未测, 保守走
# native, 补测后可调）
_ROUTE_NUMEL_MIN = 8192 * 8192
_ROUTE_DTYPES = (torch.float16, torch.bfloat16)

# 基键（CUDA）注册标记: register.py 基键注册时置 True（防回环护栏）
_BASE_KEY_REGISTERED = False


def _device_ctx(dev):
    """#11 设备上下文: flag_gems 在册栈用 torch_device_fn，否则 CUDA 兼容层。"""
    try:
        from flag_gems.runtime import torch_device_fn  # noqa: PLC0415
        return torch_device_fn.device(dev)
    except Exception:
        return torch.cuda.device(dev)


def _fallback(self: torch.Tensor, approximate: str) -> torch.Tensor:
    """原生 ATen gelu（后端键 CUDA 之下，不经本注册）。

    redispatch 键口径（PLATFORM.md, 真机实证 2026-11-25）: 用后端键
    CUDA 直下厂商 kernel——CompositeExplicitAutograd 落到 ATen 组合
    分解, 半精度下与厂商 kernel 数值分化（bf16 LN 差 0.031 同源实证）。

    基键（C2 注入）护栏: 基键注册时 CUDA redispatch 会重入自身 →
    该函数在基键口径下**不可达**（gelu_triton/gelu_backward_triton 对
    基键注册的调用直接走 Triton 或显式报错, 见模块头注）——本函数
    保留双层保险断言。
    """
    if _BASE_KEY_REGISTERED:
        raise RuntimeError(
            "gelu 基键（C2 注入）口径下不可走 CUDA redispatch 回退"
            "（会重入自身）; 支持 dtype 应走 Triton, 其余形状/dtype 属"
            "基键口径边界（显式报错防回环）")
    return torch.ops.aten.gelu.default.redispatch(
        _FALLBACK_KEYSET, self, approximate=approximate
    )


@triton.jit
def _gelu_fwd_none(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    # erf 精确形式; fp32 常量全程显式（geluFIX #5867 写法规约）
    y = x * 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _tanh_stable(x):
    """手写稳定 tanh（known-issues #13 同款口径）。

    PPU triton 3.6.0 的 tl.math 无 tanh（真机编译实测, 2026-11-25;
    erf 存在）。1 - 2/(exp(2|x|)+1) 在 IEEE inf 算术下溢出安全:
    x→+∞ 时 exp→inf、2/inf→0、结果→1; x=±inf/nan 行为与数学一致。
    """
    ax = tl.math.abs(x) if hasattr(tl.math, "abs") else tl.where(x >= 0, x, -x)
    e = tl.math.exp(2.0 * ax)
    t = 1.0 - 2.0 / (e + 1.0)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _gelu_fwd_tanh(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    x3 = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x3)
    y = 0.5 * x * (1.0 + _tanh_stable(inner))
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gelu_bwd_none(g_ptr, x_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
    pdf = tl.math.exp(-0.5 * x * x) * 0.3989422804014327
    d = cdf + x * pdf
    tl.store(dx_ptr + i, (g * d).to(dx_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gelu_bwd_tanh(g_ptr, x_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    x3 = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x3)
    t = _tanh_stable(inner)
    sech2 = 1.0 - t * t
    du = 0.7978845608028654 * (1.0 + 0.134145 * x * x)
    d = 0.5 * (1.0 + t) + 0.5 * x * sech2 * du
    tl.store(dx_ptr + i, (g * d).to(dx_ptr.dtype.element_ty), mask=m)


def _launch(kernel, n, *args):
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    kernel[grid](*args, n, BLOCK=BLOCK)


def gelu_triton(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """Triton-backed ``aten::gelu``（实测默认路由: 大形状半精度连续走
    Triton, 其余生产口径走原生; 基键注入口径全量 Triton——见模块头注）。

    非连续输入: ``contiguous()`` 后进 Triton（逐元素值不变 → 输出与
    原生逐位一致; 移除"非连续走回退"——基键注入下会同键重入）。
    """
    if not isinstance(self, torch.Tensor):
        raise TypeError("gelu() expects a Tensor as self")
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")

    if self.numel() == 0:
        # 空张量: 无元素可写, 直接同形空输出（无需回退）
        return torch.empty_like(self)
    if self.layout != torch.strided or self.dtype not in _SUPPORTED \
            or self.numel() > _INT32_MAX:
        # 不支持的布局/dtype/规模: 原生回退（生产口径; 基键下被
        # _fallback 护栏拦截为显式错误）
        return _fallback(self, approximate)

    self = self if self.is_contiguous() else self.contiguous()
    # 基键（C2 注入）注册: 路由关闭（回退会重入自身）, 支持的 dtype
    # 全量走 Triton（输出与原生逐位一致, C2 双跑实证）
    if _BASE_KEY_REGISTERED:
        return _triton_gelu(self, approximate)
    # 实测默认路由（评审 2026-11-30 第 4 点落实 performance.md 建议）:
    # 仅实测获胜形态（连续 + 半精度 + numel ≥ 8192²）走 Triton
    if self.dtype in _ROUTE_DTYPES and self.numel() >= _ROUTE_NUMEL_MIN:
        return _triton_gelu(self, approximate)
    return _fallback(self, approximate)


def _triton_gelu(self: torch.Tensor, approximate: str) -> torch.Tensor:
    out = torch.empty_like(self)
    n = self.numel()
    fwd = _gelu_fwd_none if approximate == "none" else _gelu_fwd_tanh
    with _device_ctx(self.device):  # ← 硬约束 #11
        _launch(fwd, n, self, out)
    return out


def gelu_backward_triton(
    grad_output: torch.Tensor, self: torch.Tensor, approximate: str = "none"
) -> torch.Tensor:
    """Triton-backed ``aten::gelu_backward``（与 forward 同口径: 非连续
    contiguous 化, 基键注入口径路由关闭防回环）。"""
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
    if self.numel() == 0:
        # 空张量: 无元素可写, 直接同形空输出（无需回退）
        return torch.empty_like(self)
    if self.layout != torch.strided or self.dtype not in _SUPPORTED \
            or self.numel() > _INT32_MAX \
            or self.dtype != grad_output.dtype \
            or self.shape != grad_output.shape:
        if _BASE_KEY_REGISTERED:
            raise RuntimeError(
                "gelu_backward 基键（C2 注入）口径下不支持该输入形态"
                "（回退会重入自身, 显式报错防回环; 见 PLATFORM.md 边界）")
        return torch.ops.aten.gelu_backward.default.redispatch(
            _FALLBACK_KEYSET, grad_output, self, approximate=approximate
        )
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    self = self if self.is_contiguous() else self.contiguous()

    dx = torch.empty_like(self)
    n = self.numel()
    bwd = _gelu_bwd_none if approximate == "none" else _gelu_bwd_tanh
    with _device_ctx(self.device):  # ← 硬约束 #11
        _launch(bwd, n, grad_output, self, dx)
    return dx
