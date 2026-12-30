"""Trailing stop: the optional gap left in catalog step 18."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.backtest.engine import run_backtest
from tflow.config import ConfigError
from tests.helpers import ScriptedStrategy, make_frame


def test_config_rejects_a_trail_that_locks_nothing(cfg):
    cfg.risk.trailing_enabled = True
    cfg.risk.trailing_after_r = 1.0
    cfg.risk.trailing_gap_r = 1.0
    with pytest.raises(ConfigError):
        cfg.risk.validate()


def test_trailing_stop_turns_a_round_trip_into_a_profit(cfg):
    cfg.engine.warmup_bars = 20
    closes = np.full(60, 100.0)
    closes[42:47] = 105.0  # run-up of ~2.75R
    closes[47:] = 102.0  # gives it all back, without gapping through the trail
    df = make_frame(closes, spread=0.5)
    df.iloc[47, df.columns.get_loc("open")] = 104.2
    strat = ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10)

    cfg.risk.trailing_enabled = False
    without = run_backtest(cfg, df, strat)

    cfg.risk.trailing_enabled = True
    cfg.risk.trailing_after_r = 1.0
    cfg.risk.trailing_gap_r = 0.75
    with_trail = run_backtest(cfg, df, strat)

    assert without.trades and with_trail.trades
    assert with_trail.trades[0].exit > without.trades[0].exit
    assert with_trail.trades[0].exit >= 100.0  # exited at the trail, not the original stop
    assert with_trail.metrics["total_return_pct"] > without.metrics["total_return_pct"]


def test_trail_never_moves_the_stop_against_the_position(cfg):
    cfg.engine.warmup_bars = 20
    closes = np.full(60, 100.0)
    closes[41] = 99.0
    closes[42:] = 97.0  # straight down: no favourable excursion to lock
    df = make_frame(closes, spread=0.5)
    df.iloc[42, df.columns.get_loc("open")] = 99.0  # no gap: the stop itself is what fills
    cfg.risk.trailing_enabled = True
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=10))
    trade = res.trades[0]
    assert trade.exit <= trade.entry  # the stop stayed where it was
    assert trade.exit == pytest.approx(98.0, rel=1e-3)


def test_live_bot_trails_its_stop(tmp_path, cfg):
    from tflow.broker import PaperExecutor
    from tflow.data import generate_synthetic
    from tflow.live import ReplayFeed, TradingBot
    from tflow.strategies import get_strategy

    cfg.risk.trailing_enabled = True
    cfg.risk.trailing_after_r = 1.0
    cfg.risk.trailing_gap_r = 0.75
    df = generate_synthetic(bars=300, timeframe="1h", seed=3)
    bot = TradingBot(
        cfg,
        get_strategy("breakout", cfg.strategy.params),
        ReplayFeed(df, warmup=60),
        PaperExecutor(cfg, tmp_path / "state" / "fills.jsonl"),
        symbol="BTC/USDT",
        root=tmp_path,
        dry_run=True,
    )
    bot.state.position = {
        "side": "long",
        "qty": 10.0,
        "initial_qty": 10.0,
        "entry": 100.0,
        "stop": 98.0,
        "initial_stop": 98.0,
        "risk_per_unit": 2.0,
        "targets": [],
        "bars_held": 0,
        "mfe_r": 0.0,
        "opened_at": "2024-01-01T00:00:00+00:00",
        "reason": "test",
        "realized": 0.0,
        "fees": 0.0,
    }
    row = pd.Series({"exit_long": False, "exit_short": False})
    ts = pd.Timestamp("2024-01-01T01:00:00Z")

    up = pd.Series({"open": 100.0, "high": 105.0, "low": 100.0, "close": 104.0})
    assert bot._manage(up, row, ts) is False
    assert bot.state.position["stop"] == pytest.approx(103.5)  # 2.5R excursion − 0.75R gap

    down = pd.Series({"open": 104.0, "high": 104.0, "low": 103.0, "close": 103.2})
    assert bot._manage(down, row, ts) is True  # the trail banked the move
    assert bot.state.position is None
    assert bot.state.realized_pnl > 0
