"""Market vs limit execution: cheaper is not the same as better.

A resting order at the signal price pays the maker fee and fills only when the
market comes back to it. That is both a real saving and a real risk (you simply
miss the trade), so the engine has to model both sides honestly.
"""

from __future__ import annotations

import numpy as np
import pytest

from tflow.backtest.engine import run_backtest
from tflow.config import ConfigError
from tests.helpers import ScriptedStrategy, make_frame


def _frame(n=60, price=100.0):
    return make_frame(np.full(n, price), spread=0.5)


def _limit_cfg(cfg, *, offset=0.0, wait=1):
    cfg.engine.warmup_bars = 20
    cfg.costs.order_type = "limit"
    cfg.costs.limit_offset_pct = offset
    cfg.costs.limit_wait_bars = wait
    cfg.costs.fee_pct = 0.0006
    cfg.costs.maker_fee_pct = 0.0002
    cfg.costs.slippage_pct = 0.0005
    return cfg


def test_config_rejects_nonsense_execution_settings(cfg):
    cfg.costs.order_type = "twap"
    with pytest.raises(ConfigError):
        cfg.costs.validate()
    cfg.costs.order_type = "market"
    cfg.costs.maker_fee_pct = 0.01  # above taker
    with pytest.raises(ConfigError):
        cfg.costs.validate()
    cfg.costs.maker_fee_pct = 0.0002
    cfg.costs.limit_wait_bars = 0
    with pytest.raises(ConfigError):
        cfg.costs.validate()


def test_limit_entry_is_cheaper_than_a_market_entry(cfg):
    df = _frame()

    cfg.engine.warmup_bars = 20
    cfg.costs.slippage_pct = 0.0005
    market = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))

    _limit_cfg(cfg)
    limit = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))

    assert market.trades and limit.trades
    assert limit.trades[0].fees < market.trades[0].fees
    assert limit.trades[0].entry < market.trades[0].entry


def test_market_entry_still_pays_slippage(cfg):
    cfg.engine.warmup_bars = 20
    cfg.costs.slippage_pct = 0.0005
    df = _frame()
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))
    assert res.trades[0].entry == pytest.approx(100.0 * 1.0005)
    assert res.meta["order_type"] == "market"


def test_a_limit_that_is_never_touched_is_a_missed_trade(cfg):
    cfg = _limit_cfg(cfg, offset=0.02)  # 2 % below the market, price never dips
    df = _frame()
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))
    assert res.trades == []
    assert res.meta["missed_entries"] == 1
    assert any(e["event"] == "missed" for e in res.events)


def test_a_touched_limit_fills_at_the_limit_price(cfg):
    cfg = _limit_cfg(cfg, offset=0.01)  # 1 % below 100 -> 99
    df = _frame()
    df.iloc[41, df.columns.get_loc("low")] = 98.5  # the market came back
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))
    assert res.trades
    assert res.trades[0].entry == pytest.approx(99.0)


def test_a_gap_through_the_limit_does_not_hand_out_a_better_price(cfg):
    """A gap down would really fill at the open; the model stays pessimistic."""
    cfg = _limit_cfg(cfg, offset=0.01)
    df = _frame()
    df.iloc[41, df.columns.get_loc("open")] = 95.0
    df.iloc[41, df.columns.get_loc("low")] = 94.0
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))
    assert res.trades[0].entry == pytest.approx(99.0)  # not 95.0


def test_the_fill_never_happens_on_the_signal_bar(cfg):
    """Placing and filling on the same candle is the classic look-ahead bug."""
    cfg = _limit_cfg(cfg)
    df = _frame()
    df.iloc[40, df.columns.get_loc("low")] = 90.0  # deep dip on the signal bar itself
    res = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))
    if res.trades:
        assert res.trades[0].entry_ts > df.index[40]


def test_waiting_longer_gives_the_limit_more_chances(cfg):
    cfg = _limit_cfg(cfg, offset=0.01, wait=1)
    df = _frame()
    df.iloc[42, df.columns.get_loc("low")] = 98.0  # touched on the second bar only
    one_bar = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))

    cfg = _limit_cfg(cfg, offset=0.01, wait=3)
    three_bars = run_backtest(cfg, df, ScriptedStrategy(long_at=[40], stop_distance=2.0, time_exit=3))

    assert one_bar.trades == []
    assert three_bars.trades


# --------------------------------------------------------------------------- #
# volatility-targeted sizing
# --------------------------------------------------------------------------- #


def test_vol_target_only_scales_down(cfg):
    from tflow.backtest.engine import _volatility_multipliers
    from tests.helpers import make_frame

    frame = make_frame(np.full(10, 100.0))
    signals = frame.copy()
    signals["atr"] = [0.5, 1.0, 2.0, 4.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    mult = _volatility_multipliers(frame, signals, 6.0, "vol_target", 0.01, 0.2, 1.0)
    assert mult is not None
    assert mult.max() <= 1.0 and mult.min() >= 0.2
    assert mult[0] > mult[4]  # calm bar risks more than a violent one


def test_fixed_sizing_is_untouched(cfg):
    from tflow.backtest.engine import _volatility_multipliers

    frame = make_frame(np.full(5, 100.0))
    assert _volatility_multipliers(frame, frame, 6.0, "fixed", 0.01, 0.2, 1.0) is None


def test_vol_target_shrinks_positions_in_a_wild_market(cfg):
    cfg.engine.warmup_bars = 20
    cfg.risk.sizing_mode = "fixed"
    frame = make_frame(np.full(60, 100.0), spread=4.0)  # wide bars -> high ATR
    fixed = run_backtest(cfg, frame, ScriptedStrategy(long_at=[40], stop_distance=8.0, time_exit=3))
    cfg.risk.sizing_mode = "vol_target"
    targeted = run_backtest(cfg, frame, ScriptedStrategy(long_at=[40], stop_distance=8.0, time_exit=3))
    assert fixed.trades and targeted.trades
    assert targeted.trades[0].qty < fixed.trades[0].qty
    assert targeted.meta["sizing_mode"] == "vol_target"
