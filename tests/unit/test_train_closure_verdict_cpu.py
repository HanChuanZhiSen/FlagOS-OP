# 最小训练闭环的最终状态判定回归（评审 2026-12-01 第五轮第 2 点:
# 正常运行与反例必须使用同一套通过条件; loss/参数更新量 NaN/Inf
# 纳入失败; 突变 ×1.0 必须 PASS、超限必须 FAIL）。
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops" / "spmm" / "research" / "gowalla"))

from minimal_train_closure import closure_verdict  # noqa: E402


def _finite():
    return {"loss_finite": True, "dW_finite": True, "grad_finite": True}


def test_verdict_normal_pass():
    v = closure_verdict(loss_rel=1.3e-7, dW_rel=2.6e-3,
                        grad_missing=False, grad_rel=1.3e-7,
                        nan_inf=_finite())
    assert v["update_ok"] is True and v["failures"] == []


def test_verdict_grad_mutate_1_0_noop_pass():
    """突变 ×1.0 = 无操作: 梯度不变, 必须 PASS（评审明确预期）。"""
    v = closure_verdict(loss_rel=8.6e-8, dW_rel=3.9e-3,
                        grad_missing=False, grad_rel=8.6e-8,
                        nan_inf=_finite())
    assert v["update_ok"] is True and v["failures"] == []


def test_verdict_grad_mutate_1_5_over_limit_fail():
    """突变 ×1.5: grad_rel=50% → 必须失败（评审 CPU 反例）。"""
    v = closure_verdict(loss_rel=8.6e-8, dW_rel=3.9e-3,
                        grad_missing=False, grad_rel=0.5,
                        nan_inf=_finite())
    assert v["update_ok"] is False
    assert any("grad_rel=0.5" in f or "0.5" in f for f in v["failures"])


def test_verdict_threshold_boundary_fail():
    """恰在阈值上（≥）必须失败。"""
    v = closure_verdict(loss_rel=5e-2, dW_rel=2.6e-3,
                        grad_missing=False, grad_rel=1e-7,
                        nan_inf=_finite())
    assert v["update_ok"] is False


def test_verdict_nan_loss_fails():
    """loss NaN/Inf 纳入失败（阈值比较可能放行 NaN——评审明确要求）。"""
    v = closure_verdict(loss_rel=0.0, dW_rel=2.6e-3,
                        grad_missing=False, grad_rel=1e-7,
                        nan_inf={"loss_finite": False, "dW_finite": True,
                                 "grad_finite": True})
    assert v["update_ok"] is False
    assert any("loss" in f for f in v["failures"])


def test_verdict_nan_dw_fails():
    v = closure_verdict(loss_rel=0.0, dW_rel=2.6e-3,
                        grad_missing=False, grad_rel=1e-7,
                        nan_inf={"loss_finite": True, "dW_finite": False,
                                 "grad_finite": True})
    assert v["update_ok"] is False
    assert any("dW" in f for f in v["failures"])


def test_verdict_missing_grad_fails():
    v = closure_verdict(loss_rel=0.0, dW_rel=2.6e-3,
                        grad_missing=True, grad_rel=None,
                        nan_inf=_finite())
    assert v["update_ok"] is False
    assert any("grad" in f for f in v["failures"])
