"""The walk-forward gate: judge only what can be judged, and say why.

These tests pin the three properties that make the gate trustworthy:

* a window without the strategy's inputs is **invalid**, not a loss;
* a window with too few trades is **invalid**, not a win;
* the verdict needs several windows and a sign test, not one flattering window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.backtest.validation import (
    MIN_INPUT_COVERAGE,
    MIN_WINDOW_TRADES,
    WF_CRITERIA,
    _block_bootstrap_p,
    _window_coverage,
    walk_forward,
    walk_forward_verdict,
)
from tflow.config import Config
from tflow.data import generate_synthetic
from tflow.strategies import get_strategy
from tests.helpers import make_frame


# --------------------------------------------------------------------------- #
# window coverage
# --------------------------------------------------------------------------- #


def _frame_with_funding(n=200, missing_first=100):
    df = make_frame(np.linspace(100, 120, n), spread=0.5)
    df["funding_z"] = 0.0
    df.iloc[:missing_first, df.columns.get_loc("funding_z")] = np.nan
    return df


def test_missing_inputs_make_a_window_invalid_not_a_loss():
    df = _frame_with_funding()
    funding = get_strategy("funding", {})
    reason = _window_coverage(df.iloc[:100], funding)
    assert reason is not None and "covers" in reason
    assert _window_coverage(df.iloc[100:], funding) is None


def test_other_strategies_ignore_columns_they_do_not_need():
    df = _frame_with_funding()
    breakout = get_strategy("breakout", {})
    assert breakout.requires == ()
    assert _window_coverage(df.iloc[:100], breakout) is None


def test_coverage_threshold_is_half():
    df = _frame_with_funding(n=200, missing_first=101)  # 49.5 % coverage
    assert MIN_INPUT_COVERAGE == 0.5
    assert _window_coverage(df, get_strategy("funding", {})) is not None


# --------------------------------------------------------------------------- #
# bootstrap sign test
# --------------------------------------------------------------------------- #


def test_bootstrap_detects_a_real_drift():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0008, 0.002, size=2000)  # clearly positive mean
    assert _block_bootstrap_p(returns, runs=200, block=12, seed=1) < 0.05


def test_bootstrap_refuses_to_call_noise_significant():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0, 0.01, size=2000)
    assert _block_bootstrap_p(returns, runs=200, block=12, seed=1) > 0.10


def test_bootstrap_handles_short_series():
    assert _block_bootstrap_p(np.array([0.01, -0.01]), runs=50, block=4, seed=1) == 1.0


# --------------------------------------------------------------------------- #
# the verdict
# --------------------------------------------------------------------------- #


@pytest.fixture()
def wf_cfg():
    cfg = Config.from_mapping({"symbols": ["BTC/USDT"], "timeframe": "4h"})
    cfg.engine.warmup_bars = 60
    cfg.validate()
    return cfg


def test_walk_forward_reports_validity_and_checks(wf_cfg):
    df = generate_synthetic(bars=3000, timeframe="4h", seed=5)
    wf = walk_forward(wf_cfg, df, "trend", windows=4, max_combos=2, bootstrap_runs=80)
    assert set(wf["checks"]) == {
        "enough_valid_windows",
        "windows_consistent",
        "median_window_positive",
        "aggregate_positive",
        "mean_return_significant",
        "walk_forward_efficiency",
    }
    assert wf["valid_windows"] + wf["invalid_windows"] == len(wf["window_reports"])
    assert wf["robust"] == all(wf["checks"].values())
    for window in wf["window_reports"]:
        if window["valid"]:
            assert window["test_metrics"]["num_trades"] >= MIN_WINDOW_TRADES


def test_partial_input_history_only_voids_the_windows_it_affects(wf_cfg):
    """Funding history starts in 2021; pre-2021 windows must be skipped, not judged."""
    from tflow.data import attach_funding

    df = generate_synthetic(bars=3000, timeframe="4h", seed=5)
    start = df.index[int(len(df) * 0.6)]
    tail_index = df.index[df.index >= start]
    rng = np.random.default_rng(2)
    funding = pd.Series(rng.normal(0.0001, 0.0004, size=len(tail_index)), index=tail_index)
    frame = attach_funding(df, funding)

    wf = walk_forward(wf_cfg, frame, "funding", windows=4, max_combos=2, bootstrap_runs=60)
    reasons = [w.get("invalid_reason") for w in wf["window_reports"] if not w.get("valid")]
    assert reasons and all("covers" in r for r in reasons)
    assert wf["valid_windows"] >= 1
    assert wf["valid_windows"] + len(reasons) == len(wf["window_reports"])


def test_unusable_data_raises_instead_of_inventing_a_verdict(wf_cfg):
    df = generate_synthetic(bars=800, timeframe="4h", seed=11)
    with pytest.raises(ValueError):
        walk_forward(wf_cfg, df, "breakout", windows=6, max_combos=1, bootstrap_runs=40)


def test_verdict_requires_every_specification_to_agree(wf_cfg):
    df = generate_synthetic(bars=3000, timeframe="4h", seed=5)
    verdict = walk_forward_verdict(wf_cfg, df, "trend", specs=(3, 4), max_combos=2, bootstrap_runs=60)
    per_spec = [spec["robust"] for spec in verdict["by_spec"].values()]
    assert verdict["robust"] == all(per_spec)
    assert set(verdict["by_spec"]) == {3, 4}
    assert any(key.startswith("3w:") for key in verdict["checks"])
    assert any(key.startswith("4w:") for key in verdict["checks"])


def test_verdict_survives_a_spec_that_cannot_run(wf_cfg):
    df = generate_synthetic(bars=800, timeframe="4h", seed=7)
    verdict = walk_forward_verdict(wf_cfg, df, "breakout", specs=(2, 50), max_combos=1, bootstrap_runs=40)
    assert verdict["by_spec"][50]["error"]
    assert verdict["robust"] is False


def test_min_window_trades_is_a_real_threshold():
    assert MIN_WINDOW_TRADES >= 3
    assert WF_CRITERIA["min_valid_windows"] >= 3
    assert 0 < WF_CRITERIA["max_bootstrap_p"] <= 0.10
