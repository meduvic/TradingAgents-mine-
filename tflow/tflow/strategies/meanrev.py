"""Mean-reversion (range) bot (catalog step 24).

Trades *only* in ``chop`` regimes, against short-term extremes:

* close below the lower Bollinger band and RSI oversold → long
* close above the upper band and RSI overbought → short
* exit at the middle band (the mean) or when RSI mean-reverts
* hard stop beyond the recent range extreme

This is the natural complement to the breakout bot: when the market is ranging,
breakouts fail and reversion works; when it trends, this bot stands down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy


class MeanReversionStrategy(Strategy):
    name = "meanrev"
    description = "Bollinger + RSI reversion inside chop regimes, exit at the mean"
    allowed_regimes = ("chop",)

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
