#!/usr/bin/env python3
"""thead-ppu 稠密组 P0 探针（issue #55/#56/#57 前置取证）。

在真武 810E（默认 cuda:6，跑前 ppu-smi 确认空闲）上逐项探测:
  - issue #55 七算子的原生 aten 可用性与精度（fp16/bf16/fp32）
  - issue #56 aten::_efficient_attention_forward 直调可用性
  - issue #57 CSR 稀疏 mm / _sparse_mm 可用性

用法:
  python3 probes/thead_dense_p0_probe.py                # 顺序跑全部
  python3 probes/thead_dense_p0_probe.py --item linear  # 单项（子进程隔离,
      某项触发栈级 C++ abort 时不影响其余项; 与 --all 组合使用见 run_all()）
  python3 probes/thead_dense_p0_probe.py --isolated     # 每项独立子进程

输出: probes/out/thead_dense_p0_probe.json（各项结果合并）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "probes" / "out" / "thead_dense_p0_probe.json"
ITEMS = ["linear", "layer_norm", "native_layer_norm", "matmul", "softmax",
         "_softmax", "gelu", "gelu_backward", "efficient_attention",
         "efficient_attention_boundaries", "sparse_mm"]


def maxerr(a, b):
    return (a.float() - b.float()).abs().max().item()


def ref_gelu(x: torch.Tensor, approx: str) -> torch.Tensor:
    xf = x.double()
    if approx == "none":
        r = xf * 0.5 * (1.0 + torch.erf(xf / math.sqrt(2.0)))
    else:
        r = 0.5 * xf * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf ** 3)))
    return r.to(x.dtype)


def probe_linear(dev):
    out = {}
    x = torch.randn(8, 64, dtype=torch.float16, device=dev)
    w = torch.randn(32, 64, dtype=torch.float16, device=dev)
    b = torch.randn(32, dtype=torch.float16, device=dev)
    got = torch.ops.aten.linear(x, w, b)
    ref = torch.nn.functional.linear(x.cpu().float(), w.cpu().float(),
                                     b.cpu().float()).to(dev)
    out["available"] = True
    out["fp16_err"] = maxerr(got, ref.to(got.dtype))
    x3 = torch.randn(4, 8, 64, dtype=torch.bfloat16, device=dev)
    w3 = w.to(torch.bfloat16)
    got3 = torch.ops.aten.linear(x3, w3, None)
    ref3 = torch.nn.functional.linear(
        x3.cpu().float(), w3.cpu().float(), None).to(dev)
    out["bf16_3d_err"] = maxerr(got3, ref3.to(got3.dtype))
    return out


def probe_layer_norm(dev, native=False):
    out = {}
    x = torch.randn(16, 128, dtype=torch.float16, device=dev)
    w = torch.randn(128, dtype=torch.float16, device=dev)
    b = torch.randn(128, dtype=torch.float16, device=dev)
    if native:
        res = torch.ops.aten.native_layer_norm(x, [128], w, b, 1e-5)
        got = res[0]
        out["n_returns"] = len(res)
    else:
        got = torch.ops.aten.layer_norm(x, [128], w, b, 1e-5, False)
    ref = torch.nn.functional.layer_norm(
        x.cpu().float(), (128,), w.cpu().float(), b.cpu().float(),
        1e-5).to(dev)
    out["available"] = True
    out["fp16_err"] = maxerr(got, ref.to(got.dtype))
    return out


def probe_matmul(dev):
    out = {}
    a = torch.randn(64, 128, dtype=torch.float16, device=dev)
    b2 = torch.randn(128, 96, dtype=torch.float16, device=dev)
    got = torch.ops.aten.matmul(a, b2)
    ref = (a.cpu().float() @ b2.cpu().float()).to(dev)
    out["available"] = True
    out["fp16_err"] = maxerr(got, ref.to(got.dtype))
    a3 = torch.randn(4, 64, 128, dtype=torch.bfloat16, device=dev)
    b3 = b2.to(torch.bfloat16)
    got3 = torch.ops.aten.matmul(a3, b3)
    ref3 = (a3.cpu().float() @ b3.cpu().float()).to(dev)
    out["bf16_broadcast_err"] = maxerr(got3, ref3.to(got3.dtype))
    return out


def probe_softmax(dev, private=False):
    out = {}
    x = torch.randn(32, 512, dtype=torch.float16, device=dev) * 8
    ref = torch.softmax(x.cpu().float(), -1).to(dev)
    if private:
        got = torch.ops.aten._softmax(x, -1, False)
        out["available"] = True
        out["fp16_err"] = maxerr(got, ref.to(got.dtype))
        g2 = torch.ops.aten._softmax(x, -1, True)
        out["halves_to_float_ok"] = True
        out["out_dtype"] = str(g2.dtype)
        out["h2f_err"] = maxerr(
            g2, torch.softmax(x.cpu().float(), -1).to(dev))
        return out
    got = None
    # 公开 API 先行（production 路由依据）; aten::softmax 3 参直调的
    # host_softmax Byte 怪癖单列取证（首轮真机事实）。
    for name, fn in [
        ("F_softmax", lambda: torch.nn.functional.softmax(x, -1)),
        ("Tensor_softmax", lambda: x.softmax(-1)),
        ("torch_softmax", lambda: torch.softmax(x, -1)),
        ("aten_softmax_3arg", lambda: torch.ops.aten.softmax(x, -1, False)),
    ]:
        try:
            g = fn()
            out[name] = {"ok": True,
                         "err": maxerr(g, ref.to(g.dtype))}
            if got is None:
                got = g
        except Exception as e:
            out[name] = {"ok": False, "error": repr(e)[:200]}
    out["available"] = got is not None
    if got is not None:
        out["fp16_err"] = out.get("F_softmax", {}).get(
            "err", maxerr(got, ref.to(got.dtype)))
    return out


def probe_gelu(dev):
    # schema 实测: approximate 是 keyword-only（首版位置传参 schema 不匹配）
    out = {}
    for approx in ("none", "tanh"):
        x = torch.randn(4096, dtype=torch.float16, device=dev) * 3
        got = torch.ops.aten.gelu(x, approximate=approx)
        ref = ref_gelu(x.cpu(), approx).to(dev)
        out[f"{approx}_available"] = True
        out[f"{approx}_fp16_err"] = maxerr(got, ref.to(got.dtype))
    return out


def probe_gelu_backward(dev):
    out = {}
    x = (torch.randn(1024, dtype=torch.float16, device=dev) * 3
         ).requires_grad_(True)
    y = torch.ops.aten.gelu(x, approximate="none")
    (gx,) = torch.autograd.grad(y.sum(), x)
    xf = x.detach().cpu().double()
    d = 0.5 * (1 + torch.erf(xf / math.sqrt(2))) + \
        xf * torch.exp(-xf * xf / 2) / math.sqrt(2 * math.pi)
    out["available"] = True
    out["fp16_err"] = maxerr(gx, d.to(gx.device).to(gx.dtype))
    return out


def probe_efficient_attention(dev):
    out = {}
    try:
        op = torch.ops.aten._efficient_attention_forward
        out["op_exists"] = True
        out["schema"] = str(op.default._schema)
    except Exception as e:
        out["op_exists"] = False
        out["error"] = repr(e)[:300]
        return out
    B, H, S, D = 2, 4, 64, 32
    seed = 20261126
    torch.manual_seed(seed)
    q = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
    k = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
    v = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
    # schema: (q, k, v, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    #          max_seqlen_k, dropout_p, custom_mask_type,
    #          compute_log_sumexp=False, *, scale, seqlen_k, window_size)
    out["layout"] = {
        "math": "BHSD", "low_level": "BSHD", "seed": seed,
        "note": "Q/K/V transpose before the low-level call; output is "
                "transposed back after the low-level contract"}

    def run_low_level(q_bhsd, k_bhsd, v_bhsd, bias=None,
                      compute_log_sumexp=True, scale=None):
        seqlen_q = q_bhsd.shape[-2]
        seqlen_k = k_bhsd.shape[-2]
        q_bshd = q_bhsd.transpose(1, 2).contiguous()
        k_bshd = k_bhsd.transpose(1, 2).contiguous()
        v_bshd = v_bhsd.transpose(1, 2).contiguous()
        result = torch.ops.aten._efficient_attention_forward(
            q_bshd, k_bshd, v_bshd, bias, None, None, seqlen_q, seqlen_k,
            0.0, 0, compute_log_sumexp, scale=scale)
        return result[0].transpose(1, 2).contiguous(), result[1], result

    def reference_lse(q_bhsd, k_bhsd, bias=None, scale=None):
        scale_value = scale if scale is not None else D ** -0.5
        scores = torch.einsum("bhid,bhjd->bhij",
                              q_bhsd.cpu().double(), k_bhsd.cpu().double())
        scores = scores * scale_value
        if bias is not None:
            scores = scores + bias.cpu().double()
        return torch.logsumexp(scores, dim=-1).float().to(dev)

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.cpu().float(), k.cpu().float(), v.cpu().float()).to(dev)
    for tag, bias in [
        ("bias_none", None),
        ("bias_1_1", torch.zeros(1, 1, S, S, dtype=torch.float16, device=dev)),
        ("bias_b_1", torch.zeros(B, 1, S, S, dtype=torch.float16, device=dev)),
        ("bias_b_h", torch.zeros(B, H, S, S, dtype=torch.float16, device=dev)),
    ]:
        try:
            # scale=None → 沿用 F.sdpa 默认 1/sqrt(D)（首轮 scale=1.0 与
            # 参考口径不一致造成 3.678 假误差, 已修正）
            res = run_low_level(q, k, v, bias)
            o, lse = res[0], res[1]
            raw = res[2]
            entry = {"ok": True, "n_returns": len(raw),
                     "out_shape": list(o.shape),
                     "raw_out_layout_shape": list(raw[0].shape),
                     "lse_shape": list(lse.shape),
                     "philox_seed_dtype": str(raw[2].dtype),
                     "philox_offset_dtype": str(raw[3].dtype),
                     "philox_shapes": [list(raw[2].shape),
                                       list(raw[3].shape)],
                     "max_seqlen": [int(raw[4]), int(raw[5])]}
            entry["err_bhsd_default"] = maxerr(o, ref)
            if lse.dim() == 3 and lse.shape == (B, H, S):
                entry["lse_valid_err"] = maxerr(lse, reference_lse(q, k, bias))
            entry["max_seqlen_expected"] = [S, S]
            entry["max_seqlen_match"] = (
                int(raw[4]) == S and int(raw[5]) == S)
            out[tag] = entry
        except Exception as e:
            out[tag] = {"ok": False, "error": repr(e)[:250]}
    # 变体矩阵: compute_log_sumexp / 显式 scale / dtype / D——收口
    # "最小失败输入"证据（issue #56: 列出失败的最小输入、预期与实际）。
    import math as _math
    variants = {}
    for vtag, kw in [
        ("no_lse", dict(cls=False)),
        ("scale_explicit", dict(scale=1.0 / _math.sqrt(D))),
        ("fp32", dict(dt=torch.float32)),
        ("d64", dict(D=64)),
        ("s128", dict(S=128)),
    ]:
        try:
            dt_v = kw.pop("dt", torch.float16)
            D_v = kw.pop("D", D)
            S_v = kw.pop("S", S)
            torch.manual_seed(seed + S_v * 100 + D_v)
            qv = torch.randn(B, H, S_v, D_v, dtype=dt_v, device=dev)
            kv = torch.randn(B, H, S_v, D_v, dtype=dt_v, device=dev)
            vv = torch.randn(B, H, S_v, D_v, dtype=dt_v, device=dev)
            scale_v = kw.pop("scale", None)
            r_v = torch.nn.functional.scaled_dot_product_attention(
                qv.cpu().float(), kv.cpu().float(), vv.cpu().float(),
                scale=scale_v).to(dev)
            o_v, lse_v, raw_v = run_low_level(
                qv, kv, vv, None,
                compute_log_sumexp=kw.pop("cls", True), scale=scale_v)
            variants[vtag] = {
                "ok": True, "out_shape": list(o_v.shape),
                "raw_out_layout_shape": list(raw_v[0].shape),
                "err_bhsd_default": maxerr(o_v, r_v),
                "max_seqlen": [int(raw_v[4]), int(raw_v[5])],
                "lse_shape": list(lse_v.shape)}
        except Exception as e:
            variants[vtag] = {"ok": False, "error": repr(e)[:220]}
    out["variants"] = variants
    return out


def probe_sparse_mm(dev, dt_name="fp32", private=False):
    """CSR × dense 逐 dtype × 逐入口取证，含冷/暖双调（首发 lazy-init 假设）。

    首轮真机事实: torch.sparse.mm fp32 在暖进程成功（err 8.6e-6）、
    冷进程首发报 cusparseSpMM_bufferSize not implemented; fp16 触发
    同报错。本节每 dtype × 每入口连续调两次, 区分冷/暖行为。
    """
    dt = {"fp32": torch.float32, "fp16": torch.float16,
          "bf16": torch.bfloat16}[dt_name]
    M, K, N = 64, 32, 16
    dense = torch.randn(M, K, dtype=dt, device=dev)
    dense[dense.abs() < 0.7] = 0
    csr = dense.to_sparse_csr()
    rhs = torch.randn(K, N, dtype=dt, device=dev)
    ref = dense @ rhs
    out = {}
    for entry, fn in [("sparse_mm", lambda: torch.sparse.mm(csr, rhs)),
                      ("_sparse_mm", lambda: torch.ops.aten._sparse_mm(csr, rhs))]:
        calls = []
        for i in range(2):   # 第 1 次=冷, 第 2 次=暖（lazy-init 取证）
            try:
                got = fn()
                calls.append({"ok": True, "err": maxerr(got, ref),
                              "out_shape": list(got.shape)})
            except Exception as e:
                calls.append({"ok": False, "error": repr(e)[:220]})
        out[entry] = {"cold": calls[0], "warm": calls[1]}
    return out


def probe_efficient_attention_boundaries(dev):
    """#56 边界取证（评审目标: 目标模型若依赖 packed/mask/dropout 需按边界
    另行取证——本 item 即该批次的即跑工具, 独立于 efficient_attention 主项,
    不复写其已入库证据 JSON）。

    契约（torch 2.10/2.11 native_functions.yaml, 与上游 v2.11.0 一致）:
      _efficient_attention_forward(Tensor query, Tensor key, Tensor value,
          Tensor? bias, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k,
          int max_seqlen_q, int max_seqlen_k, float dropout_p,
          int custom_mask_type, bool compute_log_sumexp=False,
          *, float? scale=None, Tensor? seqlen_k=None,
          float? scale=None, Tensor? seqlen_k=None, int? window_size=None) -> (
              Tensor output, Tensor logsumexp, Tensor philox_seed,
              Tensor philox_offset, Tensor max_seqlen_batch_q,
              Tensor max_seqlen_batch_k)
    布局: 低层 BSHD（与主 item 同款 transpose 口径）; bias 仅 (B,H,S,S)
    在已验证契约内。custom_mask_type: 1=causal, 2=bottom-right。
    """
    out = {"note": "boundary evidence item — run on PPU hardware; separate "
                   "from 'efficient_attention' evidence batch"}
    try:
        op = torch.ops.aten._efficient_attention_forward
        out["schema"] = str(op.default._schema)
        out["op_exists"] = True
    except Exception as e:
        out["op_exists"] = False
        out["error"] = repr(e)[:300]
        return out
    B, H, S, D = 2, 4, 64, 32
    seed = 20261126

    def call(q_bhsd, k_bhsd, v_bhsd, bias=None, cu_q=None, cu_k=None,
             max_q=None, max_k=None, dropout_p=0.0, custom_mask_type=0,
             compute_log_sumexp=True, scale=None, window_size=None):
        q_bshd = q_bhsd.transpose(1, 2).contiguous()
        k_bshd = k_bhsd.transpose(1, 2).contiguous()
        v_bshd = v_bhsd.transpose(1, 2).contiguous()
        result = torch.ops.aten._efficient_attention_forward(
            q_bshd, k_bshd, v_bshd, bias, cu_q, cu_k,
            max_q if max_q is not None else q_bhsd.shape[-2],
            max_k if max_k is not None else k_bhsd.shape[-2],
            dropout_p, custom_mask_type, compute_log_sumexp,
            scale=scale, window_size=window_size)
        o_bhsd = result[0].transpose(1, 2).contiguous()
        return o_bhsd, result[1], result

    def sdpa_ref(q_bhsd, k_bhsd, v_bhsd, **kw):
        r = torch.nn.functional.scaled_dot_product_attention(
            q_bhsd.cpu().float(), k_bhsd.cpu().float(), v_bhsd.cpu().float(),
            **kw)
        return r.to(dev)

    def entry(fn):
        try:
            return fn()
        except Exception as e:
            return {"ok": False, "rejected": True, "error": repr(e)[:250]}

    # 1) packed 变长（cu_seqlens）: 3 段 [63, 31, 30]，逐段对照 fp32 sdpa
    def packed():
        lens = [63, 31, 30]
        total = sum(lens)
        torch.manual_seed(seed + 1)
        q_p = torch.randn(1, H, total, D, dtype=torch.float16, device=dev)
        k_p = torch.randn(1, H, total, D, dtype=torch.float16, device=dev)
        v_p = torch.randn(1, H, total, D, dtype=torch.float16, device=dev)
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)),
                          dtype=torch.int32, device=dev)
        o, lse, raw = call(q_p, k_p, v_p, cu_q=cu, cu_k=cu,
                           max_q=max(lens), max_k=max(lens))
        err, lse_err = 0.0, 0.0
        start = 0
        for n in lens:
            qs = q_p[:, :, start:start + n]
            ks = k_p[:, :, start:start + n]
            vs = v_p[:, :, start:start + n]
            ref = sdpa_ref(qs, ks, vs)
            err = max(err, maxerr(o[:, :, start:start + n], ref))
            start += n
        return {"ok": True, "seq_lens": lens, "out_shape": list(o.shape),
                "err_vs_per_seq_sdpa": err,
                "lse_shape": list(lse.shape),
                "max_seqlen": [int(raw[4]), int(raw[5])],
                "max_seqlen_expected": max(lens)}
    out["packed_cu_seqlens"] = entry(packed)

    # 2/3) custom_mask_type: 1=causal / 2=bottom-right（方阵下与 causal 同向）
    for tag, cmt in [("custom_mask_causal_1", 1),
                     ("custom_mask_bottom_right_2", 2)]:
        def masked(cmt=cmt):
            torch.manual_seed(seed + 2)
            q_m = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
            k_m = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
            v_m = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
            o, lse, raw = call(q_m, k_m, v_m, custom_mask_type=cmt)
            ref = sdpa_ref(q_m, k_m, v_m, is_causal=True)
            return {"ok": True, "err_vs_sdpa_causal": maxerr(o, ref),
                    "max_seqlen": [int(raw[4]), int(raw[5])]}
        out[tag] = entry(masked)

    # 4) dropout: 只验证契约（philox seed/offset 0-d int64、LSE 不受
    #    dropout 缩放影响、两次调用输出随 RNG 推进不同），不追输出位级
    def dropout():
        torch.manual_seed(seed + 3)
        q_d = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        k_d = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        v_d = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        o1, lse1, raw1 = call(q_d, k_d, v_d, dropout_p=0.1)
        o2, lse2, raw2 = call(q_d, k_d, v_d, dropout_p=0.1)
        ref_o = sdpa_ref(q_d, k_d, v_d)
        lse_no_drop = call(q_d, k_d, v_d, dropout_p=0.0)[1]
        return {"ok": True, "n_returns": len(raw1),
                "philox_seed_dtype": str(raw1[2].dtype),
                "philox_offset_dtype": str(raw1[3].dtype),
                "philox_shapes": [list(raw1[2].shape), list(raw1[3].shape)],
                "philox_nonzero": bool(raw1[2].item() != 0
                                       or raw1[3].item() != 0),
                "output_finite": bool(torch.isfinite(o1.float()).all()),
                "output_changes_across_calls": bool(
                    not torch.equal(o1, o2)),
                "lse_err_vs_no_dropout": maxerr(lse1, lse_no_drop),
                "output_err_vs_sdpa_nodrop": maxerr(o1, ref_o)}
    out["dropout_p01"] = entry(dropout)

    # 5) window_size: schema 为 `int?`（评审 2026-11-30: 此前传列表
    #    [32,32] 被参数类型检查拒绝, 异常来自类型而非能力）。2026-11-30
    #    第二轮指正: 上游实现要求正窗口与 causal mask（custom_mask_type
    #    1/2）配合——本节跑 **mask=1/2 × window=8/32 矩阵**, 每组按对应
    #    宽度生成带状因果 fp64 参考, 并以**同 mask 无窗口输出**作对照
    #    （检出"参数被接受但被忽略"）; mask=0 组保留作类型基线。
    def window():
        torch.manual_seed(seed + 4)
        q_w = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        k_w = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        v_w = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)

        def call_w(mask, window_size):
            q_s = q_w.transpose(1, 2).contiguous()
            k_s = k_w.transpose(1, 2).contiguous()
            v_s = v_w.transpose(1, 2).contiguous()
            r = torch.ops.aten._efficient_attention_forward(
                q_s, k_s, v_s, None, None, None, S, S, 0.0, mask, True,
                scale=None, window_size=window_size)
            return r[0].transpose(1, 2).contiguous()

        scale_v = D ** -0.5
        scores = torch.einsum("bhid,bhjd->bhij",
                              q_w.cpu().double(), k_w.cpu().double()) * scale_v
        vv = v_w.cpu()
        idx = torch.arange(S)
        entry = {"schema_window": "int?", "matrix": {}}
        for mask in (0, 1, 2):
            for w in (8, 32, None):
                tag = f"mask{mask}_w{w if w is not None else 'none'}"
                try:
                    got = call_w(mask, w).cpu()
                    base_m = call_w(mask, None).cpu()
                    identical = torch.equal(got, base_m)
                    e = {"accepted": True,
                         "output_identical_to_same_mask_no_window":
                             bool(identical)}
                    if w is not None:
                        # 带状因果参考（宽度 = w; causal 语义下界 i-w+1）
                        s2 = scores.clone()
                        band = (idx[None, :] > idx[:, None]) | \
                               (idx[None, :] < idx[:, None] - (w - 1))
                        s2 = s2.masked_fill(
                            band.view(1, 1, S, S), float("-inf"))
                        # 全 fp64 参考: 分数/softmax/概率×V 均保持 double
                        # （评审 2026-12-01: 避免"fp64 参考"表述与实际
                        # fp16 概率矩阵乘不一致）
                        ref = (torch.softmax(s2, dim=-1) @ vv.double())
                        e["err_vs_band_causal_w"] = (
                            got.double() - ref).abs().max().item()
                    entry["matrix"][tag] = e
                except Exception as ex:
                    entry["matrix"][tag] = {"accepted": False,
                                            "error": repr(ex)[:220]}
        entry["note"] = ("正窗口按上游实现约束与 causal mask(1/2) 配合"
                         "实测; 若 mask=1/2 下 window 输出与同 mask 无窗口"
                         "逐位相同且带状参考误差 O(1) → 参数静默忽略"
                         "（窗口未实现）; 若与带状参考一致 → 窗口能力覆盖")
        return entry
    out["window_size"] = entry(window)

    # 6) (B,H,S,S) bias × causal 组合（两能力同时启用的消费形态）
    def bias_causal():
        torch.manual_seed(seed + 5)
        q_c = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        k_c = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        v_c = torch.randn(B, H, S, D, dtype=torch.float16, device=dev)
        bias = (torch.randn(B, H, S, S, dtype=torch.float16, device=dev)
                * 0.1)
        o, lse, raw = call(q_c, k_c, v_c, bias=bias, custom_mask_type=1)
        scale_v = D ** -0.5
        scores = torch.einsum("bhid,bhjd->bhij",
                              q_c.cpu().double(), k_c.cpu().double())
        scores = scores * scale_v + bias.cpu().double()
        mask = torch.triu(torch.ones(S, S, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        ref = torch.softmax(scores, dim=-1).to(v_c.dtype).cpu() @ \
            v_c.cpu()
        return {"ok": True, "err_vs_fp64_masked_ref": maxerr(o, ref.to(dev))}
    out["bias_bh_causal"] = entry(bias_causal)
    return out


PROBES = {
    "linear": lambda dev: probe_linear(dev),
    "layer_norm": lambda dev: probe_layer_norm(dev),
    "native_layer_norm": lambda dev: probe_layer_norm(dev, native=True),
    "matmul": lambda dev: probe_matmul(dev),
    "softmax": lambda dev: probe_softmax(dev),
    "_softmax": lambda dev: probe_softmax(dev, private=True),
    "gelu": lambda dev: probe_gelu(dev),
    "gelu_backward": lambda dev: probe_gelu_backward(dev),
    "efficient_attention": lambda dev: probe_efficient_attention(dev),
    "efficient_attention_boundaries": lambda dev:
        probe_efficient_attention_boundaries(dev),
    "sparse_mm": lambda dev: {k: probe_sparse_mm(dev, k)
                              for k in ("fp32", "fp16", "bf16")},
}


def run_items(device, items, out_path=None):
    dev = torch.device(device)
    results = {"device": device,
               "device_name": torch.cuda.get_device_name(dev),
               "torch": torch.__version__, "items": {}}
    for item in items:
        try:
            results["items"][item] = PROBES[item](dev)
        except Exception as e:
            results["items"][item] = {"error": repr(e)[:400]}
    target = Path(out_path) if out_path else OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


def run_isolated(device, items, out_path=None):
    """每项独立子进程——栈级 C++ abort 只损失该项（隔离取证）。"""
    results = {"device": device, "items": {}}
    for item in items:
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--device", device, "--item", item]
        if out_path:
            # 子进程落盘到本批次 --out（默认路径是已入库批次的证据位,
            # 不能被子进程单项结果覆盖——2026-11-28 实证覆盖事故）。
            cmd += ["--out", str(out_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=120, cwd=str(ROOT))
            if proc.returncode == 0:
                results["items"][item] = json.loads(proc.stdout)
            else:
                tail = (proc.stderr or "").strip().splitlines()[-3:]
                results["items"][item] = {
                    "crashed": True, "returncode": proc.returncode,
                    "stderr_tail": tail}
        except subprocess.TimeoutExpired:
            results["items"][item] = {"crashed": True, "timeout": 120}
    target = Path(out_path) if out_path else OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=os.environ.get("PPU_PROBE_DEVICE",
                                                       "cuda:6"))
    ap.add_argument("--item", choices=ITEMS, default=None)
    ap.add_argument("--isolated", action="store_true",
                    help="每项独立子进程（默认: 同进程顺序执行）")
    ap.add_argument("--out", default=None,
                    help="输出 JSON 路径（默认 probes/out/"
                         "thead_dense_p0_probe.json; 批次分离用, 避免"
                         "覆盖既有批次证据）")
    args = ap.parse_args()
    items = [args.item] if args.item else ITEMS
    if args.isolated and args.item is None:
        run_isolated(args.device, items, args.out)
    else:
        run_items(args.device, items, args.out)


if __name__ == "__main__":
    main()
