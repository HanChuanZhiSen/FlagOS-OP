# C2 判定回归（评审 2026-11-30 第 1 点: 判定必须能检出错误）。
#
# 背景: dense_c2_collect.py 旧版在两模型 output_match=False（token 不一致）
# 且命中为正时仍写出七项 PASS、退出码 0——判定不能检出错误。本轮把
# 判定抽为纯函数 decide_op 并以本文件回归锁定:
#   - token 不一致（任一模型）必须 FAIL;
#   - EngineCore worker 生成窗口命中=0（探针/主进程命中不算）必须 FAIL;
#   - 证据不完整必须 FAIL;
#   - matmul 为 C2-routing-boundary: 以探针窗口命中 + 逐位对照判定,
#     token 不一致同样 FAIL;
# 判定语义对齐 scripts/c2_acceptance.py（采集成功 ≠ 验收通过）。
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dense_c2_collect import decide_op  # noqa: E402


def _ok_required() -> dict:
    return dict(tokens_match_llama=True, tokens_match_gpt2=True,
                worker_engine_hits=5, worker_generation_hits=5,
                evidence_complete=True, required_engine_consumer=True)


def test_decide_pass_on_good_evidence():
    v = decide_op(**_ok_required())
    assert v["status"] == "PASS"
    assert v["failures"] == []
    assert v["routing_boundary"] is False


def test_decide_fails_on_token_mismatch_llama():
    """token 不一致必须失败（评审复现场景: output_match=False 仍 PASS 的
    旧缺陷回归）。"""
    kw = _ok_required()
    kw["tokens_match_llama"] = False
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert any("tiny-Llama" in f for f in v["failures"])


def test_decide_fails_on_token_mismatch_gpt2():
    kw = _ok_required()
    kw["tokens_match_gpt2"] = False
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert any("tiny-GPT-2" in f for f in v["failures"])


def test_decide_fails_when_no_engine_hits():
    """探针/主进程命中不构成真实前向消费（c2_acceptance 口径）。"""
    kw = _ok_required()
    kw["worker_engine_hits"] = 0
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert any("引擎消费命中=0" in f for f in v["failures"])


def test_decide_generation_zero_disclosed_not_failed():
    """生成窗口=0 但 worker 引擎消费>0: 完整 C2 必须有生成命中——
    仅 warmup/收尾有命中必须 FAIL（评审 2026-11-30 第二轮第 1 点回归:
    softmax 4 次 warmup 命中、生成命中 0 仍 PASS 的旧缺陷）。"""
    kw = _ok_required()
    kw["worker_generation_hits"] = 0
    kw["generation_phase_note"] = "vLLM v1 采样路径不经 aten::softmax"
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert any("仅 warmup/收尾有命中" in f for f in v["failures"])


def test_decide_generation_hit_required_for_full_c2():
    """完整 C2 必须有生成命中: 生成命中>0 时 PASS 且无 phase 警告。"""
    v = decide_op(**_ok_required())
    assert v["status"] == "PASS"
    assert v["warnings"] == []


def test_decide_fails_on_incomplete_evidence():
    kw = _ok_required()
    kw["evidence_complete"] = False
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert any("evidence" in f for f in v["failures"])


def test_decide_routing_boundary_pass():
    """matmul: 探针窗口命中 + 逐位对照 → PASS（routing-boundary）。"""
    v = decide_op(tokens_match_llama=True, tokens_match_gpt2=True,
                  worker_engine_hits=0, evidence_complete=True,
                  probe_bitwise_match=True, probe_window_hits=1,
                  required_engine_consumer=False)
    assert v["status"] == "PASS"
    assert v["routing_boundary"] is True


def test_decide_routing_boundary_still_fails_on_token_mismatch():
    """routing-boundary 算子的 token 不一致同样必须失败。"""
    v = decide_op(tokens_match_llama=False, tokens_match_gpt2=True,
                  worker_engine_hits=0, evidence_complete=True,
                  probe_bitwise_match=True, probe_window_hits=1,
                  required_engine_consumer=False)
    assert v["status"] == "FAIL"


def test_decide_routing_boundary_fails_without_probe_hit():
    v = decide_op(tokens_match_llama=True, tokens_match_gpt2=True,
                  worker_engine_hits=0, evidence_complete=True,
                  probe_bitwise_match=True, probe_window_hits=0,
                  required_engine_consumer=False)
    assert v["status"] == "FAIL"
    assert any("探针窗口命中=0" in f for f in v["failures"])


def test_decide_routing_boundary_fails_on_probe_mismatch():
    v = decide_op(tokens_match_llama=True, tokens_match_gpt2=True,
                  worker_engine_hits=0, evidence_complete=True,
                  probe_bitwise_match=False, probe_window_hits=1,
                  required_engine_consumer=False)
    assert v["status"] == "FAIL"
    assert any("probe" in f for f in v["failures"])


def test_decide_failure_list_covers_all_axes():
    """多轴同时失败时逐项列出（不静默合并）。"""
    kw = _ok_required()
    kw.update(tokens_match_llama=False, tokens_match_gpt2=False,
              worker_engine_hits=0, worker_generation_hits=0,
              evidence_complete=False)
    v = decide_op(**kw)
    assert v["status"] == "FAIL"
    assert len(v["failures"]) >= 3


def test_decide_softmax_style_boundary_pass():
    """softmax 式生成路由边界: 引擎 warmup 命中 + token 一致 → PASS
    （routing-boundary, 不计完整 C2; probe 判据仅 matmul 适用）。"""
    v = decide_op(tokens_match_llama=True, tokens_match_gpt2=True,
                  worker_engine_hits=4, worker_generation_hits=0,
                  evidence_complete=True, probe_bitwise_match=True,
                  probe_window_hits=0, required_engine_consumer=False,
                  generation_phase_note="vLLM v1 采样路径不经 aten::softmax")
    assert v["status"] == "PASS"
    assert v["routing_boundary"] is True


def test_decide_softmax_style_boundary_fails_without_engine_hit():
    v = decide_op(tokens_match_llama=True, tokens_match_gpt2=True,
                  worker_engine_hits=0, worker_generation_hits=0,
                  evidence_complete=True, probe_bitwise_match=True,
                  probe_window_hits=0, required_engine_consumer=False,
                  generation_phase_note="vLLM v1 采样路径不经 aten::softmax")
    assert v["status"] == "FAIL"
    assert any("routing-boundary 算子需引擎侧命中" in f for f in v["failures"])
