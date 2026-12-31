"""Funding carry: holding a perpetual is not free.

The maths is simple and had been missing entirely: a long pays ``notional × rate``
every funding period (8 h on most venues), a short receives it. Charging it on the
*notional* and letting the equity curve feel it is the difference between a
backtest and a story.
"""

from __future__ import annotations

import numpy as np
import pytest

from tflow.backtest.engine import _bar_hours, _funding_per_bar, run_backtest
from tests.helpers import ScriptedStrategy, make_frame


def _frame(rates=None, n=80):
    df = make_frame(np.full(n, 100.0), spread=0.5)
    if rates is not None:
        df["funding"] = rates
    return df


def test_bar_hours_is_read_from_the_index():
    df = make_frame(np.full(50, 100.0))
    assert _bar_hours(df.index) == pytest.approx(1.0)
    four_h = df.iloc[::4]
    assert _bar_hours(four_h.index) == pytest.approx(4.0)


def test_per_bar_charge_uses_the_eight_hour_period():
    df = _frame(np.full(80, 0.0003))  # 0.03 % per 8h
    per_bar = _funding_per_bar(df, bar_hours=4.0, fallback_pct_per_day=0.0)
    assert per_bar is not None
    assert per_bar[0] == pytest.approx(0.0003 * 0.5)  # half a funding period


def test_annualised_column_is_converted():
    df = _frame()
    df["funding_apr"] = 0.365  # 36.5 % a year
    per_bar = _funding_per_bar(df, bar_hours=24.0, fallback_pct_per_day=0.0)
    assert per_bar is not None
    assert per_bar[0] == pytest.approx(0.001)  # one day of a 36.5 % year


def test_no_funding_information_means_no_charge():
    assert _funding_per_bar(_frame(), bar_hours=1.0, fallback_pct_per_day=0.0) is None


def test_long_pays_and_short_receives(cfg):
    cfg.engine.warmup_bars = 20
    df = _frame(np.full(80, 0.001))  # 0.1 % per 8h = very crowded longs
    long_res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=5))
    short_res = run_backtest(cfg, df, ScriptedStrategy(short_at=[40], stop_distance=2.0, time_exit=5))
    assert long_res.trades and short_res.trades
    assert long_res.trades[0].funding > 0  # the long paid
    assert short_res.trades[0].funding < 0  # the short was paid


def test_carry_reduces_the_pnl_of_a_long(cfg):
    cfg.engine.warmup_bars = 20
    df = _frame(np.full(80, 0.001))
    strat = lambda: ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=5)  # noqa: E731

    cfg.costs.funding_carry = False
    free = run_backtest(cfg, df, strat())
    cfg.costs.funding_carry = True
    charged = run_backtest(cfg, df, strat())

    assert charged.meta["funding_charged"] is True
    assert free.meta["funding_charged"] is False
    assert charged.trades[0].pnl < free.trades[0].pnl
    assert charged.trades[0].pnl == pytest.approx(free.trades[0].pnl - charged.trades[0].funding, rel=1e-9)


def test_spot_runs_are_byte_identical(cfg):
    cfg.engine.warmup_bars = 20
    df = _frame()
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=5))
    assert res.meta["funding_charged"] is False
    assert res.trades[0].funding == 0.0


def test_fallback_daily_cost_applies_without_a_column(cfg):
    cfg.engine.warmup_bars = 20
    cfg.costs.funding_pct_per_day = 0.0004  # 0.04 % a day on notional
    df = _frame()
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=5))
    assert res.meta["funding_charged"] is True
    assert res.trades[0].funding > 0
    # five 1h bars = 5/24 of a day of carry on the notional
    notional = res.trades[0].entry * res.trades[0].qty
    assert res.trades[0].funding == pytest.approx(notional * 0.0004 * 5 / 24, rel=0.02)


def test_trade_dict_reports_funding(cfg):
    cfg.engine.warmup_bars = 20
    df = _frame(np.full(80, 0.001))
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=5))
    row = res.trade_dicts[0]
    assert row["funding"] > 0
    assert res.meta["funding_charged"] is True
    assert res.meta["funding_total"] > 0
