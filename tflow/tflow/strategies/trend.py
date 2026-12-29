"""Trend-following pullback (catalog step 3 & 24).

Only trades **with** the dominant trend:

* price above the slow EMA and fast EMA above slow (mirror for shorts)
* a pullback into the fast EMA that resumes (close back above it)
* RSI on the right side of 50, higher timeframe agreeing
* regime must be ``bull`` / ``bear`` (never ``chop``)

Buying strength after a pullback has a very different risk profile from buying a
breakout, which is exactly why the catalog insists on a portfolio of bots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy


class TrendStrategy(Strategy):
    name = "trend"
    description = "EMA-stack trend continuation with pullback entry and MTF filter"
    allowed_regimes = ("bull", "bear")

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
