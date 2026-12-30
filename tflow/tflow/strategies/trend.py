"""Trend-following pullback (catalog step 3 & 24).

Only trades **with** the dominant trend:

* price above the slow EMA and fast EMA above slow (mirror for shorts)
* a pullback into the fast EMA that resumes (close back above it)
* RSI on the right side of 50, higher timeframe agreeing
* regime must be ``bull`` / ``bear`` (never ``chop``)

Buying strength after a pullback has a very different risk profile from buying a
breakout, which is exactly why the catalog insists on a portfolio of bots.

**Designed for 4h bars.** On 1h this bot took 502 trades for −56 %: the trend is
real but the noise between entries is larger than the move. On 4h the same rules
trade a fifth as often, so the winners have room to pay for the losers:

* ``target_r = (3.0, 6.0)`` — half off at 3R, the rest runs to 6R (trend payoffs
  are fat-tailed; a 1.5× range target truncates exactly the trades that matter);
* ``time_exit_bars = 30`` (five days) and ``min_edge_cost_mult = 3.0``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy


class TrendStrategy(Strategy):
    name = "trend"
    description = "EMA-stack trend continuation with pullback entry and MTF filter (4h)"
    allowed_regimes = ("bull", "bear")
    #: a trend trade must clear 3x its round-trip cost before the first exit
    min_edge_cost_mult = 3.0
    #: fat tails: half at 3R, the rest at 6R instead of a range-width target
    target_r = (3.0, 6.0)
    #: five days, whatever the bar size
    time_exit_days = 5.0
    cooldown_bars = 3

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feats = compute_features(df, p)
        out = self._empty_signals(feats)

        fast, slow = out["ema_fast"], out["ema_slow"]
        bull_stack = (out["close"] > slow) & (fast > slow) & (out["ema_slope_fast"] > 0)
        bear_stack = (out["close"] < slow) & (fast < slow) & (out["ema_slope_fast"] < 0)

        # pullback: the previous bar dipped to/through the fast EMA, this one reclaims it
        pulled_back = (out["low"].shift(1) <= fast.shift(1)) & (out["close"] > fast)
        pullback_short = (out["high"].shift(1) >= fast.shift(1)) & (out["close"] < fast)

        rsi_ok_long = out["rsi"] >= float(p["rsi_long_min"])
        rsi_ok_short = out["rsi"] <= float(p["rsi_short_max"])
        htf = out.get("htf_trend")
        htf_long = htf.fillna(0) >= 0 if htf is not None else pd.Series(True, index=out.index)
        htf_short = htf.fillna(0) <= 0 if htf is not None else pd.Series(True, index=out.index)

        out["sig_long"] = (bull_stack & pulled_back & rsi_ok_long & htf_long).fillna(False)
        out["sig_short"] = (bear_stack & pullback_short & rsi_ok_short & htf_short).fillna(False)

        out["stop_long"] = np.minimum(
            out["lower_low"] - 0.25 * out["atr"],
            out["close"] - float(p["atr_stop_mult"]) * out["atr"],
        )
        out["stop_short"] = np.maximum(
            out["higher_high"] + 0.25 * out["atr"],
            out["close"] + float(p["atr_stop_mult"]) * out["atr"],
        )

        out.loc[out["sig_long"], "reason"] = "trend-pullback-long"
        out.loc[out["sig_short"], "reason"] = "trend-pullback-short"

        # trend broken -> leave, don't wait for the hard stop
        out["exit_long"] = (out["close"] < fast).fillna(False)
        out["exit_short"] = (out["close"] > fast).fillna(False)
        return out
