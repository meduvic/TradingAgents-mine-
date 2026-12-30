"""Engine mechanics: fills, fees, stops, targets, exits, breakers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.backtest.engine import run_backtest
from tflow.backtest.metrics import compute_metrics, max_drawdown, scorecard
from tflow.risk import BreakerConfig, CircuitBreakers
from tflow.strategies import get_strategy
from tests.helpers import ScriptedStrategy, make_frame


def _flat_frame(n=80, price=100.0, spread=0.5):
    return make_frame(np.full(n, price), spread=spread)


def test_entry_fills_next_open_with_slippage(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(60)
    # make the next open differ so we can see which price was used
    df.iloc[41, df.columns.get_loc("open")] = 101.0
    df.iloc[41, df.columns.get_loc("high")] = 101.5
    cfg.costs.slippage_pct = 0.001
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3)
    res = run_backtest(cfg, df, strat)
    assert res.trades, res.events
    assert res.trades[0].entry == pytest.approx(101.0 * 1.001)


def test_position_size_follows_risk_per_trade(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(60)
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3)
    res = run_backtest(cfg, df, strat)
    trade = res.trades[0]
    # risk 1 % of 10 000 = 100 USDT over a 2 USDT stop -> 50 units
    assert trade.qty == pytest.approx(50, rel=1e-6)


def test_stop_loss_closes_at_stop_price(cfg):
    cfg.engine.warmup_bars = 20
    df = make_frame(np.full(60, 100.0), spread=0.5)
    df.iloc[43, df.columns.get_loc("low")] = 97.0  # wick through the 98 stop
    df.iloc[43, df.columns.get_loc("close")] = 100.0
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10)
    res = run_backtest(cfg, df, strat)
    assert res.trades
    trade = res.trades[0]
    assert trade.exit_reason == "stop"
    # entry at 100 (next open), stop = close(40) - 2 = 98
    assert trade.entry == pytest.approx(100.0)
    assert trade.exit == pytest.approx(98.0)


def test_stop_wins_when_bar_touches_both_stop_and_target(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(60)
    entry_bar = 41
    df.iloc[entry_bar, df.columns.get_loc("high")] = 130.0  # both target and...
    df.iloc[entry_bar, df.columns.get_loc("low")] = 90.0    # ...stop inside one bar
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10)
    res = run_backtest(cfg, df, strat)
    assert res.trades[0].exit_reason == "stop"


def test_partial_take_profit_and_breakeven(cfg):
    cfg.engine.warmup_bars = 20
    cfg.risk.tp1_fraction = 0.5
    closes = np.concatenate([np.full(42, 100.0), np.full(18, 110.0)])
    df = make_frame(closes, spread=0.5)
    # width 4 -> tp1 = entry + 6, tp2 = entry + 12 (entry fills at 100)
    df.iloc[41, df.columns.get_loc("high")] = 108.0
    df.iloc[42, df.columns.get_loc("high")] = 130.0
    df.iloc[42, df.columns.get_loc("low")] = 109.0
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10)
    res = run_backtest(cfg, df, strat)
    reasons = [e["reason"] for e in res.events if e["event"] == "exit"]
    assert "tp1" in reasons and "tp2" in reasons
    assert res.trades[0].pnl > 0


def test_gap_through_stop_fills_at_open(cfg):
    cfg.engine.warmup_bars = 20
    closes = np.concatenate([np.full(41, 100.0), [95.0, 95.0, 95.0]])
    df = make_frame(closes, spread=0.2)
    df.iloc[41, df.columns.get_loc("open")] = 93.0  # gap far below the 98 stop
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10)
    res = run_backtest(cfg, df, strat)
    t = res.trades[0]
    assert t.exit_reason == "stop-gap"
    assert t.exit == pytest.approx(93.0)


def test_time_exit_after_n_bars(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(80)
    strat = ScriptedStrategy(long_at=[40], stop_distance=5.0, time_exit=4)
    res = run_backtest(cfg, df, strat)
    t = res.trades[0]
    assert t.exit_reason == "time"
    assert 3 <= t.bars_held <= 5


def test_strategy_exit_signal(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(60)
    strat = ScriptedStrategy(long_at=[40], exit_long_at=[44], stop_distance=5.0, time_exit=50)
    res = run_backtest(cfg, df, strat)
    assert res.trades[0].exit_reason == "strategy"


def test_shorts_can_be_disabled(cfg):
    cfg.engine.warmup_bars = 20
    cfg.engine.allow_short = False
    df = _flat_frame(60)
    strat = ScriptedStrategy(short_at=[40], stop_distance=2.0, time_exit=5)
    res = run_backtest(cfg, df, strat)
    assert res.trades == []


def test_circuit_breaker_stops_the_backtest(cfg):
    cfg.engine.warmup_bars = 20
    cfg.circuit_breakers = BreakerConfig(daily=0.03, weekly=0.07, monthly=0.15, enabled=True)
    closes = np.full(160, 100.0)
    closes[60:] = 90.0  # gap down ~10 % the day after entry
    df = make_frame(closes, spread=0.2)
    cb = CircuitBreakers(cfg.circuit_breakers)
    # hold through the gap (time_exit long), then try to re-enter the same day
    strat = ScriptedStrategy(long_at=[40, 62, 100], stop_distance=1.0, time_exit=50)
    res = run_backtest(cfg, df, strat, breakers=cb)
    breaker_events = [e for e in res.events if e["event"] == "circuit_breaker"]
    assert breaker_events, res.events[-5:]
    trip_ts = pd.Timestamp(breaker_events[0]["ts"])
    later_same_day = [
        t for t in res.trades if t.entry_ts > trip_ts and t.entry_ts.date() == trip_ts.date()
    ]
    assert later_same_day == []


def test_fees_reduce_pnl(cfg):
    cfg.engine.warmup_bars = 20
    df = _flat_frame(60)
    strat = ScriptedStrategy(long_at=[40], stop_distance=5.0, time_exit=2)
    no_fee = run_backtest(cfg, df, strat)
    cfg.costs.fee_pct = 0.01
    with_fee = run_backtest(cfg, df, strat)
    assert with_fee.metrics["total_return_pct"] < no_fee.metrics["total_return_pct"]
    assert with_fee.trades[0].fees > 0


def test_benchmark_is_buy_and_hold(cfg):
    cfg.engine.warmup_bars = 20
    closes = np.linspace(100, 200, 100)
    df = make_frame(closes, spread=0.1)
    strat = ScriptedStrategy(time_exit=5)
    res = run_backtest(cfg, df, strat)
    expected = closes[-1] / closes[20]  # benchmark starts at the first tradeable bar
    assert res.benchmark.iloc[-1] / res.benchmark.iloc[0] == pytest.approx(expected, rel=1e-6)
    assert res.metrics["buy_hold_return_pct"] == pytest.approx((expected - 1) * 100, abs=0.01)


def test_no_trade_without_enough_bars(cfg):
    df = _flat_frame(30)
    with pytest.raises(ValueError):
        run_backtest(cfg, df, ScriptedStrategy(long_at=[1]))


def test_results_are_deterministic(bars, cfg):
    strategy = get_strategy("breakout", cfg.strategy.params)
    a = run_backtest(cfg, bars, strategy)
    b = run_backtest(cfg, bars, get_strategy("breakout", cfg.strategy.params))
    assert a.metrics["total_return_pct"] == b.metrics["total_return_pct"]
    assert len(a.trades) == len(b.trades)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #


def test_max_drawdown_math():
    equity = pd.Series([100, 120, 90, 110, 60, 80])
    mdd, bars = max_drawdown(equity)
    assert mdd == pytest.approx(0.5)  # 120 -> 60
    assert bars >= 3


def test_metrics_on_flat_equity():
    equity = pd.Series(np.full(100, 100.0), index=pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC"))
    m = compute_metrics(equity, [], timeframe="1h", start_equity=100)
    assert m["total_return_pct"] == 0
    assert m["max_drawdown_pct"] == 0
    assert m["num_trades"] == 0


def test_scorecard_marks_a_good_result_as_pass():
    metrics = {
        "total_return_pct": 12.0,
        "max_drawdown_pct": 8.0,
        "sharpe": 1.6,
        "win_rate_pct": 45.0,
        "profit_factor": 1.8,
        "num_trades": 30,
    }
    sc = scorecard(metrics)
    assert sc["verdict"] == "pass" and sc["passed"] == sc["total"]


def test_scorecard_rejects_a_bad_result():
    metrics = {
        "total_return_pct": -5.0,
        "max_drawdown_pct": 40.0,
        "sharpe": 0.2,
        "win_rate_pct": 20.0,
        "profit_factor": 0.6,
        "num_trades": 3,
    }
    sc = scorecard(metrics)
    assert sc["verdict"] == "fail" and sc["passed"] <= 1


# --------------------------------------------------------------------------- #
# strategy-declared risk geometry: R-based targets and post-stop cooldown
# --------------------------------------------------------------------------- #
def _run(cfg, frame, strategy):
    from tflow.backtest.engine import run_backtest

    return run_backtest(cfg, frame, strategy)


def test_target_r_replaces_range_targets(cfg):
    from tests.helpers import ScriptedStrategy, make_frame

    class RTargets(ScriptedStrategy):
        target_r = (2.0, 4.0)  # R = 2.0 (stop distance below)

    # signal at 30 (close 100) -> fill at 31's open (101); stop = 100 - 2 = 98,
    # so 1R = 3 and tp1 = 101 + 2R = 107, which the 109 bar reaches
    closes = [100.0] * 30 + [100.0, 101.0, 105.0, 109.0] + [109.0] * 10
    frame = make_frame(closes)
    res = _run(cfg, frame, RTargets(long_at=(30,), stop_distance=2.0))
    exits = [e for e in res.events if e["event"] == "exit"]
    assert [e["reason"] for e in exits][0] == "tp1"
    assert exits[0]["price"] == pytest.approx(107.0, rel=1e-6)  # 2R above the 101 fill
    assert exits[0]["qty"] == pytest.approx(16.6667, rel=1e-3)  # half the position


def test_empty_target_r_means_no_fixed_profit_target(cfg):
    from tests.helpers import ScriptedStrategy, make_frame

    class NoTargets(ScriptedStrategy):
        target_r: tuple[float, ...] = ()
        time_exit_bars = 3

    closes = [100.0] * 30 + [100.0] + [110.0] * 10
    frame = make_frame(closes)
    res = _run(cfg, frame, NoTargets(long_at=(31,), stop_distance=2.0))
    assert res.trades, "the scripted long should have been filled"
    assert not [e for e in res.events if e["event"] == "exit" and e["reason"].startswith("tp")]
    assert res.trades[0].exit_reason == "time"


def test_cooldown_blocks_reentry_after_a_stop(cfg):
    from tests.helpers import ScriptedStrategy, make_frame

    class Cooling(ScriptedStrategy):
        cooldown_bars = 8

    closes = [100.0 - 0.5 * i for i in range(90)]
    frame = make_frame(closes)
    signals = tuple(range(31, 85))
    res = _run(cfg, frame, Cooling(long_at=signals, stop_distance=1.0))
    stops = [t for t in res.trades if t.exit_reason.startswith("stop")]
    assert stops, "a falling market must stop the scripted long out"
    entries = [frame.index.get_loc(t.entry_ts) for t in res.trades]
    exits = [frame.index.get_loc(t.exit_ts) for t in res.trades]
    for prev_exit, next_entry in zip(exits, entries[1:]):
        assert next_entry - prev_exit >= Cooling.cooldown_bars


def test_no_cooldown_allows_immediate_reentry(cfg):
    from tests.helpers import ScriptedStrategy, make_frame

    closes = [100.0 - 0.5 * i for i in range(90)]
    frame = make_frame(closes)
    res = _run(cfg, frame, ScriptedStrategy(long_at=tuple(range(31, 85)), stop_distance=1.0))
    assert len(res.trades) > 1
    gaps = [
        frame.index.get_loc(t.entry_ts) - frame.index.get_loc(p.exit_ts)
        for p, t in zip(res.trades, res.trades[1:])
    ]
    assert min(gaps) <= 1
