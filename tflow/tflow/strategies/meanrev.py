"""Mean-reversion (range) bot (catalog step 24).

Trades *only* in ``chop`` regimes, against short-term extremes:

* close below the lower Bollinger band and RSI oversold → long
* close above the upper band and RSI overbought → short
* exit at the middle band (the mean) or when RSI mean-reverts
* hard stop beyond the recent range extreme

This is the natural complement to the breakout bot: when the market is ranging,
breakouts fail and reversion works; when it trends, this bot stands down.

**Designed for 4h bars.** At 1h this bot traded 810 times in five years and lost
91 % of the account almost entirely to fees (0.11 % per round trip × 810). The
fix is not a cleverer indicator, it is fewer, bigger trades:

* ``min_edge_cost_mult = 4.0`` — the first target must cover at least 4× the
  round-trip cost, otherwise the trade is a donation to the exchange;
* ``target_r = ()`` — the mean *is* the target; a fixed take-profit at a faraway
  range width never fired anyway;
* ``time_exit_bars = 12`` (two days on 4h) and a 3-bar cooldown after a stop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy


class MeanReversionStrategy(Strategy):
    name = "meanrev"
    description = "Bollinger + RSI reversion inside chop regimes, exit at the mean (4h)"
    allowed_regimes = ("chop",)
    #: refuse trades whose first target cannot pay 4x fees+slippage
    min_edge_cost_mult = 4.0
    #: the exit is the mean, not an arbitrary R level
    target_r: tuple[float, ...] = ()
    #: two days, whatever the bar size
    time_exit_days = 2.0
    #: do not re-enter the same range immediately after a stop-out
    cooldown_bars = 3

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feats = compute_features(df, p)
        out = self._empty_signals(feats)

        long_cond = (
            (out["close"] < out["bb_lower"])
            & (out["rsi"] <= float(p["rsi_oversold"]))
            & (out["close"] > out["range_low"] * 0.94)
        )
        short_cond = (
            (out["close"] > out["bb_upper"])
            & (out["rsi"] >= float(p["rsi_overbought"]))
            & (out["close"] < out["range_high"] * 1.06)
        )
        # liquidation filter (catalog step 1): buying the dip *inside* a forced
        # deleveraging is how a mean-reversion bot dies. Applied only when the
        # data carries liquidations; otherwise behaviour is unchanged.
        if "liq_z" in out:
            calm = out["liq_z"].fillna(0.0) < 3.0
            long_cond = long_cond & calm
            short_cond = short_cond & calm

        out["sig_long"] = long_cond.fillna(False)
        out["sig_short"] = short_cond.fillna(False)

        out["stop_long"] = np.minimum(
            out["range_low"] - 0.25 * out["atr"], out["close"] - float(p["atr_stop_mult"]) * out["atr"]
        )
        out["stop_short"] = np.maximum(
            out["range_high"] + 0.25 * out["atr"], out["close"] + float(p["atr_stop_mult"]) * out["atr"]
        )
        out.loc[out["sig_long"], "reason"] = "meanrev-oversold-long"
        out.loc[out["sig_short"], "reason"] = "meanrev-overbought-short"

        out["exit_long"] = ((out["close"] >= out["bb_mid"]) | (out["rsi"] >= 55)).fillna(False)
        out["exit_short"] = ((out["close"] <= out["bb_mid"]) | (out["rsi"] <= 45)).fillna(False)
        return out
