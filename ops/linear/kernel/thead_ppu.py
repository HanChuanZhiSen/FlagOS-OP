"""T-head PPU (ZW810E) linear backend — native 委托（复用路线）。

台账结论（issue #55; probes/thead_dense_p0_probe.py 真机取证, 卡6）:

- ``aten::linear`` 在 PPU Torch-FL 栈原生可用（2D+bias fp16 实测通过;
  3D batched no-bias bf16 见 probe linear 项）。
- linear 的本质是 GEMM（+ bias 融合）。PPU Triton 的 `tl.dot` 精度
  实测降级到 fp16 量级（64³ rel≈7e-4, ops/sdpa/PLATFORM.md §3c），
  对 GEMM 语义（判卷线 5e-2 rel 之下、生产消费 427 模型）不可接受
  → **不自研 Triton GEMM，生产路径委托原生**（与 sdpa/embedding/
  sdpa_math 三算子的 thead 复用结论同构: GEMM/attention 是厂商库
  强项，issue #55 亦明确「任务重点是确认 PPU 后端是否可复用」）。
- torch_level（matmul+add 组合）作为 torch 级对照参与黄金/性能对比。
"""
from __future__ import annotations

import torch

PLATFORM = "thead-ppu"
SUPPORTED_DEVICE_TYPES = ("cuda",)  # PPU torch 经 CUDA 兼容层直曝 cuda:N
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_PPU_STACK = None


def _has_ppu_stack() -> bool:
    """进程级 PPU 栈识别（与 embedding/sdpa thead backend 同款双路探测）。"""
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


def _validate(input: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None) -> None:
    if not _has_ppu_stack():
        raise RuntimeError(
            f"linear 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 PPU 栈"
            "（误配请检查 profile，见 ops/linear/PLATFORM.md）")
    for t, name in [(input, "input"), (weight, "weight")] + (
            [(bias, "bias")] if bias is not None else []):
        if t.device.type not in SUPPORTED_DEVICE_TYPES \
                or not _device_is_ppu(t.device):
            raise RuntimeError(
                f"linear 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {t.device!r}（非 PPU 栈）")
        if t.dtype not in SUPPORTED_DTYPES:
            raise RuntimeError(
                f"linear thead backend 不支持 {name}.dtype={t.dtype}；"
                f"支持: {[str(d) for d in SUPPORTED_DTYPES]}"
                "（其他 dtype 由 register 层走原生回退）")


def linear_ppu(input: torch.Tensor, weight: torch.Tensor,
               bias: torch.Tensor | None = None) -> torch.Tensor:
    """PPU 生产实现: 委托原生 ``aten::linear``（redispatch 绕开本算子
    A1 注册，防递归; native 内部按输入形态自选 addmm 融合或 matmul 路径）。

    redispatch 键口径（PLATFORM.md, 真机实证 2026-11-25）: 必须用**后端键
    CUDA**——CompositeExplicitAutograd 落到 ATen 组合分解（matmul+add）,
    与厂商融合 kernel 的累加序不同, 半精度下数值分化; CUDA 键与直调
    逐位一致（native_layer_norm bf16 差 0.031 同源实证）。
    """
    _validate(input, weight, bias)
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.linear.default.redispatch(keyset, input, weight, bias)


def linear_ppu_direct(input: torch.Tensor, weight: torch.Tensor,
                      bias: torch.Tensor | None = None) -> torch.Tensor:
    """CUDA **基键**直调（C2 注入口径, PR #59 遗留任务: inference_mode
    下 AutogradCUDA 零命中 → 真实 vLLM C2 需要基键注册; 而基键注册后
    ``linear_ppu`` 的同名 CUDA redispatch 会重入自身（RecursionError
    实证, thead-ppu-c2 栈 2026-11-28 复现）→ 本函数绕开 aten::linear,
    按 ATen LinearAlgebra 复刻原生分解（thead-ppu-c2 torch 2.11.0
    真机逐位一致实证, 卡10）:

    - 常规形态（input 末维 == weight.size(1)）: reshape 2D + ``addmm``
      （有 bias）/ ``mm``（无 bias）→ reshape 回——与原生逐位一致;
    - weight 1D: 原生即矩阵乘向量（``dot``（1D 输入）/ ``mv``（2D 输入）/
      ND 输入经 ``matmul`` 折叠 mv——族路由 matmul）; 带 bias 原生报
      "mat2 must be a matrix"（与原生同一报错口径, 见加 bias 前置校验）;
    - input 0 维: 与原生同报错（"both arguments to linear need to be
      at least 1D"）;
    - 零特征维（K=0）: 显式计算折叠行数（``reshape(-1, 0)`` 的 -1 推断
      在空张量上有歧义——评审 2026-11-30 实证）; 空积 + bias = bias 广播,
      与原生逐位一致;
    - 末维不匹配: 原生走 ``matmul(input, weight.t())``（+bias）——同
      进程若亦注册 ops.matmul（C2 全量注册即如此）, 该组合自然路由到
      matmul 基键直调（族行为, 计数同落入 matmul）。
    """
    _validate(input, weight, bias)
    return _linear_route(input, weight, bias)


def _linear_route(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
    """linear 的内核分解（纯函数, 无设备校验——CPU 单测逐位对拍
    torch.nn.functional.linear; 形态语义 thead-ppu-c2 真机实证）。"""
    if input.dim() == 0 or weight.dim() == 0:
        raise RuntimeError(
            "both arguments to linear need to be at least 1D, but they are "
            f"{input.dim()}D and {weight.dim()}D")
    if weight.dim() == 1:
        if bias is not None:
            raise RuntimeError("mat2 must be a matrix, got 1-D tensor")
        if input.dim() == 1:
            return torch.dot(input, weight)
        if input.dim() == 2:
            return torch.mv(input, weight)
        # ND≥3 × 向量: 原生经 matmul 的折叠 mv（评审 2026-11-30 回归
        # (2,3,4)@(4,): mv 只接受矩阵——ND 走 matmul 族路由）
        return torch.matmul(input, weight)
    if input.shape[-1] == weight.shape[1]:
        # 折叠行数 = 输入前导维乘积（PyTorch 2.11 Linear.cpp 同款; 对
        # K=0 与 N=0——零输出特征（weight (0,4) → 输出 (2,0)）——均无
        # -1/除零歧义, 评审 2026-11-30 第二轮第 1 点）
        rows = 1
        for s in input.shape[:-1]:
            rows *= s
        input_2d = input.reshape(rows, input.shape[-1])
        out_2d = torch.addmm(bias, input_2d, weight.t()) \
            if bias is not None else torch.mm(input_2d, weight.t())
        return out_2d.reshape(input.shape[:-1] + (weight.shape[0],))
    out = torch.matmul(input, weight.t())
    if bias is not None:
        out = torch.add(bias, out)
    return out
