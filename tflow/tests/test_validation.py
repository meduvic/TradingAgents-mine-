from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.backtest.engine import run_backtest
from tflow.backtest.validation import (
    PARAM_GRIDS,
    grid_combinations,
    monte_carlo_trades,
    optimize,
    out_of_sample,
    permutation_test,
    split_oos,
    validate,
    walk_forward,
)
from tflow.data import generate_synthetic, prepare_multi_timeframe
from tflow.strategies import get_strategy


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    df = generate_synthetic(bars=2_400, timeframe="1h", seed=21)
    return prepare_multi_timeframe(df, higher_timeframe="4h")


def test_split_is_proportional_and_ordered():
    df = pd.DataFrame({"close": np.arange(100.0)})
    train, test = split_oos(df, 0.3)
    assert len(train) == 70 and len(test) == 30
    assert train.index.max() < test.index.min()


def test_grid_combinations_respects_cap():
    grid = PARAM_GRIDS["breakout"]
    combos = grid_combinations(grid, max_combos=5)
    assert len(combos) == 5
    assert all(set(c) == set(grid) for c in combos)
    full = grid_combinations({"a": [1, 2], "b": [3, 4]}, max_combos=10)
    assert len(full) == 4


def test_optimize_produces_a_ranked_table(frame, cfg):
    opt = optimize(cfg, frame, "breakout", max_combos=4, min_trades=2)
    assert opt.strategy == "breakout"
    assert opt.candidates
    assert opt.best is not None
    assert set(opt.best.params) >= set(cfg.strategy.params)
    assert opt.to_dict()["best"]["metrics"]["num_trades"] >= 2


def test_out_of_sample_reports_degradation(frame, cfg):
    report = out_of_sample(cfg, frame, "breakout", max_combos=4)
    assert report["split"]["test_bars"] > 0
    assert "in_sample" in report and "out_of_sample" in report
    assert report["degradation"]["verdict"] in ("robust", "fragile")
    # the OOS run must start with the split point, not before it
    assert report["oos_result"].equity.index[0] >= pd.Timestamp(report["split"]["test_start"])


def test_walk_forward_stitches_windows(frame, cfg):
    wf = walk_forward(cfg, frame, "breakout", windows=3, max_combos=3)
    assert len(wf["window_reports"]) >= 2
    assert wf["aggregate"]["num_trades"] >= 0
    assert wf["equity"].index.is_monotonic_increasing
    assert 0.0 <= wf["oos_positive_window_share"] <= 1.0
    assert isinstance(wf["robust"], bool)


def test_permutation_returns_a_p_value(frame, cfg):
    perm = permutation_test(cfg, frame, "breakout", runs=5, seed=3)
    assert perm["runs"] > 0
    assert 0.0 < perm["p_value"] <= 1.0
    assert isinstance(perm["significant"], bool)
    assert perm["null_p95"] >= perm["null_mean"]


def test_permutation_destroys_structure():
    from tflow.backtest.validation import _shuffle_market

    df = generate_synthetic(bars=300, timeframe="1h", seed=4)
    rng = np.random.default_rng(0)
    shuffled = _shuffle_market(df, rng)
    assert len(shuffled) == len(df)
    assert (shuffled["high"] >= shuffled["low"]).all()
    # same return distribution, different ordering
    a = np.sort(np.diff(np.log(df["close"])))
    b = np.sort(np.diff(np.log(shuffled["close"])))
    assert np.allclose(a, b, atol=1e-9)


def test_monte_carlo_percentiles_are_ordered():
    class FakeTrade:
        def __init__(self, r: float) -> None:
            self.r_multiple = r
            self.pnl = r * 10

    trades = [FakeTrade(r) for r in [1.5, -1.0, 2.0, -0.9, 0.4, -1.0, 3.0, -1.0, 0.8, -0.5]]
    mc = monte_carlo_trades(trades, runs=100, seed=1)
    assert mc["return_p05_pct"] <= mc["return_p50_pct"] <= mc["return_p95_pct"]
    assert 0 <= mc["prob_loss_pct"] <= 100
    assert mc["dd_worst_pct"] >= mc["dd_p95_pct"] >= 0


def test_monte_carlo_needs_enough_trades():
    assert "error" in monte_carlo_trades([])


def test_validate_returns_all_gates(frame, cfg):
    cfg.validation.permutation_runs = 5
    report = validate(cfg, frame, "breakout", quick=True)
    assert set(report["checks"]) == {
        "out_of_sample_positive",
        "oos_enough_trades",
        "walk_forward_robust",
        "permutation_significant",
        "monte_carlo_survives",
    }
    assert report["verdict"] in ("production-candidate", "needs-work")
    assert report["total"] == 5
    assert report["passed"] == sum(1 for v in report["checks"].values() if v)


def test_known_parameters_reproduce_the_same_backtest(frame, cfg):
    params = dict(cfg.strategy.params)
    first = run_backtest(cfg, frame, get_strategy("breakout", params))
    second = run_backtest(cfg, frame, get_strategy("breakout", params))
    assert first.metrics == second.metrics
