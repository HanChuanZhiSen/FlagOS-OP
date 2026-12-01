"""issue #65: ``aten::_efficient_attention_forward`` 直调六返回值取证。

契约（PR #61 审阅更正后的口径, 避免把头数当序列长）:

  * 数学输入/参考保持 **BHSD**; 低层调用前 Q/K/V ``transpose(1, 2)`` 成
    **BSHD**; raw output (B,S,H,D) 转回 BHSD 后再比较。
  * 随机输入 CPU generator 生成后搬运（seed 入档, 可重放）。
  * 六返回值逐项: output / log_sumexp / philox_seed / philox_offset /
    max_seqlen_batch_q / max_seqlen_batch_k。LSE 只比**有效序列区**，对齐
    填充区单列; 单位同时对照自然对数与 log2（哪个对上以实测为准）。
"""
from __future__ import annotations

import math

from _p800_common import absrel, cpu64, rand, schema, summarize_kernel_source, t



def attn_ref(q, k, v, scale=None, bias=None, causal=None, window=None,
             seqlen_k=None, gqa="repeat_interleave"):
    """BHSD fp64 CPU 数学参考 → (out (B,H,Sq,D), lse 自然对数 (B,H,Sq))。

    GQA（Hq > Hkv）头映射按 PyTorch SDPA 语义 ``repeat_interleave``; 另可传
    ``"repeat"``（h % Hkv 映射）用于判别厂商 kernel 的实际分组方式。
    """
    torch = t()
    # 梯度链保留（审阅 2026-11-30 更正）: 输入已是 cpu fp64 梯度叶时不得
    # 再经 cpu64 的 detach（会打断参考梯度链）——仅设备/非 fp64 输入走
    # cpu64 的 detach+搬运
    def _g64(x):
        return x if (x.is_cpu and x.dtype == torch.float64) else cpu64(x)

    q, k, v = _g64(q), _g64(k), _g64(v)
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        if gqa == "repeat_interleave":
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        else:                                        # h % Hkv 映射
            k, v = k.repeat(1, rep, 1, 1), v.repeat(1, rep, 1, 1)
    if seqlen_k is not None:
        k, v = k[:, :, :seqlen_k], v[:, :, :seqlen_k]
    s = scale if scale is not None else q.shape[-1] ** -0.5
    scores = torch.einsum("bhid,bhjd->bhij", q, k) * s
    if bias is not None:
        scores = scores + _g64(bias)
    Sq, Sk = scores.shape[-2:]
    i = torch.arange(Sq)[:, None]
    j = torch.arange(Sk)[None, :]
    keep = torch.ones(Sq, Sk, dtype=torch.bool)
    if causal == "top_left":
        keep = keep & (j <= i)
    elif causal == "bottom_right":
        keep = keep & (j <= i + (Sk - Sq))
    if window is not None:
        keep = keep & (j > i - window[0] - 1) & (j < i + window[1] + 1)
    scores = scores.masked_fill(~keep, float("-inf"))
    return (torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, -1), v),
            torch.logsumexp(scores, -1))


def _call_bshd(op, q, k, v, *, bias=None, max_q=None, max_k=None, dropout_p=0.0,
               custom_mask_type=0, compute_log_sumexp=True, scale=None,
               seqlen_k=None, window_size=None, contiguous=True):
    """BHSD → BSHD 后调用低层接口。

    未打包（稠密）调用按 ``_scaled_dot_product_efficient_attention`` 封装的
    调法传 ``max_seqlen_q=max_seqlen_k=None``——P800 厂商 kernel 对显式
    max_seqlen 直接拒绝（见 probe 的 explicit_max_seqlen_int 用例）。
    本 wheel 的 schema: ``Tensor? seqlen_k`` / ``int? window_size``
    （上游 CUDA 为 ``SymInt? seqlen_k`` / ``int[]? window_size``）。
    """
    qb, kb, vb = (x.transpose(1, 2) for x in (q, k, v))
    if contiguous:
        qb, kb, vb = qb.contiguous(), kb.contiguous(), vb.contiguous()
    return op(qb, kb, vb, bias, None, None, max_q, max_k,
              dropout_p, custom_mask_type, compute_log_sumexp, scale=scale,
              seqlen_k=seqlen_k, window_size=window_size)


def _scalar_meta(x):
    return {"shape": list(x.shape), "dtype": str(x.dtype),
            "value": int(x.reshape(-1)[0]) if x.numel() else None}


def _lse_block(lse, valid_mask, ref_lse):
    """LSE 有效区 vs 参考（自然对数与 log2 两种单位）; 填充区单列。"""
    torch = t()
    dev = lse.float().cpu().double()
    if dev.dim() == 4:                      # (B,H,Sq,pad) 形态先对齐
        dev = dev.sum(-1)
    ref = ref_lse.detach().double()
    if tuple(dev.shape) != tuple(ref.shape):
        return {"shape_mismatch": [list(dev.shape), list(ref.shape)]}
    vm = valid_mask.detach().bool().cpu()
    pad = dev[~vm]
    out = {"valid_vs_natural_log": absrel(dev[vm], ref[vm]),
           "valid_vs_log2": absrel(dev[vm], ref[vm] / math.log(2))}
    if pad.numel():
        out["padding"] = {"n": int(pad.numel()),
                          "all_neg_inf": bool(torch.isinf(pad).all() and (pad < 0).all()),
                          "min": float(pad[torch.isfinite(pad)].min()) if torch.isfinite(pad).any() else "-inf",
                          "max": float(pad[torch.isfinite(pad)].max()) if torch.isfinite(pad).any() else "-inf"}
    return out


def _entry(q, k, v, raw, ref_kwargs, valid_mask=None):
    torch = t()
    ref_out, ref_lse = attn_ref(q, k, v, **ref_kwargs)
    out_bhsd = raw[0].transpose(1, 2)
    Sq = q.shape[-2]
    lse = raw[1]
    e = {"n_returns": len(raw),
         "out_raw_shape": list(raw[0].shape), "out_raw_stride": list(raw[0].stride()),
         "out_vs_ref": absrel(out_bhsd, ref_out),
         "lse_shape": list(lse.shape), "lse_dtype": str(lse.dtype),
         "philox_seed": _scalar_meta(raw[2]), "philox_offset": _scalar_meta(raw[3]),
         "max_seqlen": [int(raw[4]), int(raw[5])],
         # 未打包用例: 两个 max_seqlen 应对应各自实际序列长
         "max_seqlen_expected": [q.shape[-2], k.shape[-2]]}
    if lse.numel():
        if valid_mask is None:                      # 未打包: [0, Sq) 为有效区
            valid_mask = (torch.arange(lse.shape[-1])[None, None, :] < Sq).expand(lse.shape)
        e["lse"] = _lse_block(lse, valid_mask, ref_lse)
    return e


def _mk(B, H, S, D, dn, dev, seed, Hkv=None):
    q = rand((B, H, S, D), dn, dev, seed)
    k = rand((B, Hkv or H, S, D), dn, dev, seed + 1)
    v = rand((B, Hkv or H, S, D), dn, dev, seed + 2)
    return q, k, v


def _jsonable(v_):
    torch = t()
    if isinstance(v_, torch.Tensor):
        return {"shape": list(v_.shape), "stride": list(v_.stride())}
    if isinstance(v_, (tuple, list)):
        return list(v_)
    return v_


def _run_case(op, q, k, v, ref_kwargs=None, valid_mask=None, **call):
    """返回 (entry, raw); 异常如实记录不抛。"""
    try:
        raw = _call_bshd(op, q, k, v, **call)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:260]}"}, None
    e = _entry(q, k, v, raw, ref_kwargs or {}, valid_mask)
    e["ok"] = True
    e["call"] = {k_: _jsonable(v_) for k_, v_ in call.items()
                 if v_ is not None and k_ != "contiguous"}
    return e, raw


def probe_efficient_attention(dev):
    torch = t()
    op = torch.ops.aten._efficient_attention_forward
    out = {"schema": schema("_efficient_attention_forward"),
           "kernel_source": summarize_kernel_source("aten::_efficient_attention_forward"),
           "cases": {}}
    c = out["cases"]
    B, H, S, D, SEED = 2, 4, 64, 32, 20261128

    # ── 代表用例 × dtype ──
    for dn, sd in (("fp16", 0), ("bf16", 1), ("fp32", 2)):
        q, k, v = _mk(B, H, S, D, dn, dev, SEED + sd)
        c[f"base_{dn}"] = _run_case(op, q, k, v)[0]
    c["base_fp16"]["q_shape"], c["base_fp16"]["q_stride"] = [B, H, S, D], [S * H * D, D, H * D, 1]

    # ── 变体: D / S / 非方阵 / GQA ──
    for tag, (bb, hh, ss, dd, hkv, sd) in {
            "d64": (B, H, S, 64, None, 3), "d128": (B, H, S, 128, None, 4),
            "s128": (B, H, 128, D, None, 5), "s33_lse_pad64": (B, H, 33, D, None, 6),
            "sq128_sk256": (B, H, 128, D, None, 7), "gqa_h8_kv2": (B, 8, S, D, 2, 8)}.items():
        q, k, v = _mk(bb, hh, ss, dd, "fp16", dev, SEED + sd, hkv)
        if tag == "sq128_sk256":
            k, v = rand((B, H, 256, D), "fp16", dev, SEED + sd + 1), rand((B, H, 256, D), "fp16", dev, SEED + sd + 2)
        e, raw = _run_case(op, q, k, v)
        e["k_shape"] = list(k.shape)
        if hkv:                                       # GQA: 对照另一种头映射
            o_bhsd = raw[0].transpose(1, 2)
            e["out_vs_ref_repeat_mapping"] = absrel(o_bhsd, attn_ref(q, k, v, gqa="repeat")[0])
        c[tag] = e

    # ── mask / scale / lse 开关 / seqlen_k / window ──
    q, k, v = _mk(B, H, S, D, "fp16", dev, SEED)
    c["causal_top_left"] = _run_case(op, q, k, v, dict(causal="top_left"), custom_mask_type=1)[0]
    k2, v2 = rand((B, H, 128, D), "fp16", dev, SEED + 9), rand((B, H, 128, D), "fp16", dev, SEED + 10)
    e2, raw2 = _run_case(op, q, k2, v2, dict(causal="bottom_right"), custom_mask_type=2)
    if raw2 is not None:                     # 判别 type=2 的实际对齐: 是否退化为 top-left
        e2["out_vs_ref_top_left_alignment"] = absrel(
            raw2[0].transpose(1, 2), attn_ref(q, k2, v2, causal="top_left")[0])
    c["causal_bottom_right_sq64_sk128"] = e2
    c["causal_type2_square_sq64_sk64"] = _run_case(      # 方阵下两种对齐应等价
        op, q, k, v, dict(causal="top_left"), custom_mask_type=2)[0]
    # philox_seed/offset 在 dropout=0 时是否为确定值（CUDA 语义: 空张量）
    seeds = []
    for _ in range(2):
        r_ = _call_bshd(op, q, k, v)
        seeds.append([_scalar_meta(r_[2])["value"], _scalar_meta(r_[3])["value"],
                      list(r_[2].shape), list(r_[3].shape)])
    c["philox_dropout0_two_calls"] = {"values_and_shapes": seeds,
                                      "stable_across_calls": seeds[0] == seeds[1]}
    c["scale_0.2"] = _run_case(op, q, k, v, dict(scale=0.2), scale=0.2)[0]
    c["no_lse"] = _run_case(op, q, k, v, compute_log_sumexp=False)[0]
    # 契约差异: 显式 max_seqlen（未打包 64-token 自注意力 → 64）是否被接受
    c["explicit_max_seqlen_64"] = _run_case(op, q, k, v, max_q=S, max_k=S)[0]
    try:                                            # schema: Tensor? seqlen_k
        c["seqlen_k_48"] = _run_case(
            op, q, k, v, dict(seqlen_k=48),
            seqlen_k=torch.tensor(48, dtype=torch.int32, device=dev))[0]
    except Exception as ex:  # noqa: BLE001
        c["seqlen_k_48"] = {"ok": False, "error": repr(ex)[:260]}
    c["window_size_int_16"] = _run_case(op, q, k, v, window_size=16)[0]   # schema: int?

    # ── bias: 非零随机值（全零 bias 验证不了 bias 是否真被加上）, 逐形状记录接受/拒绝 ──
    for tag, shape in {"BHSS": (B, H, S, S), "11SS": (1, 1, S, S),
                       "B1SS": (B, 1, S, S), "1HSS": (1, H, S, S)}.items():
        bias = rand(shape, "fp16", dev, SEED + 40) * 2
        e, raw = _run_case(op, q, k, v, dict(bias=bias), bias=bias)
        e["bias_shape"], e["bias_stride"] = list(shape), list(bias.stride())
        c[f"bias_{tag}"] = e
    bias_nc = rand((B, H, S, S), "fp16", dev, SEED + 41).transpose(-1, -2)
    e, _ = _run_case(op, q, k, v, dict(bias=bias_nc.contiguous()), bias=bias_nc)
    e["bias_stride"] = list(bias_nc.stride())
    c["bias_BHSS_noncontig"] = e

    # ── 非连续 Q/K/V（BHSD 转置视图直接作 BSHD, 不 contiguous）──
    e, raw = _run_case(op, q, k, v, contiguous=False)
    e["bshd_stride"] = [S * H * D, D, H * D, 1]
    c["noncontig_qkv"] = e

    # ── dropout: RNG 状态 + 与无 dropout 输出的差异 ──
    e0, raw0 = _run_case(op, q, k, v)
    try:
        e1, raw1 = _run_case(op, q, k, v, dropout_p=0.5)
        d = (raw1[0].float().cpu() - raw0[0].float().cpu()).abs().max().item()
        e1["max_abs_diff_vs_no_dropout"] = d
        e1["rms_ratio_vs_no_dropout"] = float(raw1[0].float().cpu().pow(2).mean().sqrt()
                                              / raw0[0].float().cpu().pow(2).mean().sqrt())
        torch.manual_seed(7)
        _, raw2 = _run_case(op, q, k, v, dropout_p=0.5)
        e1["second_call_differs"] = bool((raw2[0].float().cpu() - raw1[0].float().cpu()).abs().max() > 0)
    except Exception as ex:  # noqa: BLE001
        e1 = {"ok": False, "error": repr(ex)[:260]}
    c["dropout_0.5"] = e1

    # ── packed（varlen）: 3 条序列 lens=[17,40,7]; 4D (1,T,H,D) 输入
    #    （审阅 2026-11-30 第 2 点: 3D (T,H,D) 非上游 packed 契约形状）;
    #    LSE 为逐 token 的 (1,H,total 对齐), 每条序列各自用各自的 keys 算
    #    参考; 填充区 = [total, 对齐长度) ──
    lens, Hq, Dd = [17, 40, 7], 4, 32
    total = sum(lens)
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))],
                      dtype=torch.int32, device=dev)
    qp = rand((1, total, Hq, Dd), "fp16", dev, SEED + 50)
    kp = rand((1, total, Hq, Dd), "fp16", dev, SEED + 51)
    vp = rand((1, total, Hq, Dd), "fp16", dev, SEED + 52)
    try:
        rawp = op(qp, kp, vp, None, cu, cu, max(lens), max(lens), 0.0, 0, True)
        torch.cuda.synchronize(dev)
        lse_dev = rawp[1].float().cpu().double()                # (1,H,T_pad)
        ref_lse = torch.zeros_like(lse_dev)                     # 同形状, 填充区保持 0
        seg_err = []
        for i, ln in enumerate(lens):
            s0, s1 = sum(lens[:i]), sum(lens[:i + 1])
            qi, ki, vi = (xp[0, s0:s1].transpose(0, 1).unsqueeze(0) for xp in (qp, kp, vp))
            o, l = attn_ref(qi, ki, vi)                         # (1,H,ln,D), (1,H,ln)
            seg_err.append(absrel(rawp[0][0, s0:s1].transpose(0, 1).unsqueeze(0), o))
            ref_lse[:, :, s0:s1] = l
        valid = torch.zeros(lse_dev.shape, dtype=torch.bool)
        valid[:, :, :total] = True
        c["packed_lens_17_40_7"] = {
            "ok": True, "n_returns": len(rawp), "total": total,
            "input_shape": "4D (1,T,H,D)", "out_raw_shape": list(rawp[0].shape),
            "lse_shape": list(rawp[1].shape),
            "lse": _lse_block(rawp[1], valid, ref_lse),
            "max_seqlen": [int(rawp[4]), int(rawp[5])],
            "max_seqlen_expected": [max(lens), max(lens)],
            "philox_seed": _scalar_meta(rawp[2]),
            "philox_offset": _scalar_meta(rawp[3]),
            "out_seg_vs_ref": seg_err}
    except Exception as ex:  # noqa: BLE001
        # 归档命令/输入/原始异常（审阅: 厂商仍拒绝时附全量取证）
        c["packed_lens_17_40_7"] = {"ok": False, "error": repr(ex)[:260],
                                    "input_shape": "4D (1,T,H,D)",
                                    "cu_seqlens": cu.tolist(),
                                    "max_seqlen": max(lens)}

    # ── 反向（autograd）: dq / dk / dv / dbias ──
    # 参考梯度自检先行（审阅 2026-11-30 第 2 点）: 先独立验证 cpu64 参考
    # 链能求出 dq/dk/dv/dbias（梯度叶直接构造, 不经 cpu64 的 detach）,
    # 再对照设备结果; 设备侧异常照常归档, 不影响参考自检结论。
    bias = rand((B, H, S, S), "fp16", dev, SEED + 60) * 2
    gout = rand((B, H, S, D), "fp16", dev, SEED + 61)
    try:
        q64, k64, v64, b64 = (x.detach().float().cpu().double().requires_grad_(True)
                              for x in (q, k, v, bias))
        ref, _ = attn_ref(q64, k64, v64, bias=b64)
        rg = torch.autograd.grad(ref, (q64, k64, v64, b64), cpu64(gout))
        ref_selfcheck = {"ok": all(torch.isfinite(g).all() for g in rg),
                         "grad_shapes": [list(g.shape) for g in rg]}
    except Exception as ex:  # noqa: BLE001
        ref_selfcheck = {"ok": False, "error": repr(ex)[:260]}
    try:
        qr, kr, vr, br = (x.detach().clone().requires_grad_(True) for x in (q, k, v, bias))
        y = _call_bshd(op, qr, kr, vr, bias=br)[0].transpose(1, 2)
        grads = torch.autograd.grad(y, (qr, kr, vr, br), gout)
        q64, k64, v64, b64 = (x.detach().float().cpu().double().requires_grad_(True)
                              for x in (q, k, v, bias))
        ref, _ = attn_ref(q64, k64, v64, bias=b64)
        rg = torch.autograd.grad(ref, (q64, k64, v64, b64), cpu64(gout))
        c["backward"] = {"ok": True, "ref_selfcheck": ref_selfcheck,
                         **{n: absrel(a, b) for n, a, b in
                            zip("dq dk dv dbias".split(), grads, rg)}}
    except Exception as ex:  # noqa: BLE001
        c["backward"] = {"ok": False, "ref_selfcheck": ref_selfcheck,
                         "error": repr(ex)[:260]}

    # ── 横向对照: 相邻厂商入口 _scaled_dot_product_efficient_attention 与 F.sdpa ──
    try:
        sdpa = torch.ops.aten._scaled_dot_product_efficient_attention
        res = {}
        for dn in ("fp16", "bf16", "fp32"):
            qq, kk, vv = _mk(B, H, S, D, dn, dev, SEED + 70)
            qb, kb, vb = (x.transpose(1, 2).contiguous() for x in (qq, kk, vv))
            # 两个入口的布局契约不同: SDPA 内部算子收 BHSD, 低层接口收 BSHD
            r = sdpa(qq, kk, vv, None, True, 0.0, False)
            o_eff = op(qb, kb, vb, None, None, None, None, None, 0.0, 0, True)[0]   # 厂商契约: max_seqlen=None
            o_sdpa = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)
            torch.cuda.synchronize(dev)
            ref, ref_lse = attn_ref(qq, kk, vv)
            res[dn] = {
                "sdpa_efficient_out_shape": list(r[0].shape),
                "sdpa_efficient_vs_ref": absrel(r[0], ref),                  # BHSD
                "efficient_fwd_vs_sdpa_efficient": absrel(o_eff.transpose(1, 2), r[0]),
                "F_sdpa_vs_ref": absrel(o_sdpa, ref),
                "lse_sdpa_efficient_vs_natural_log": absrel(r[1].cpu().double(), ref_lse),
                "lse_sdpa_efficient_vs_log2": absrel(r[1].cpu().double(), ref_lse / math.log(2))}
        c["cross_check"] = res
    except Exception as ex:  # noqa: BLE001
        c["cross_check"] = {"ok": False, "error": repr(ex)[:260]}
    return out
