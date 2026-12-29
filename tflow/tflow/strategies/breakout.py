"""Volatility-squeeze breakout (catalog steps 13–15).

Rules, exactly as in the catalog:

* **Compression**: Bollinger Bands(20, 2.0) sit *inside* Keltner(20, 1.5×ATR)
  within the last few bars → volatility is coiled.
* **Long**: close above the prior Donchian high, volume ≥ 1.5× its average,
  ADX ≥ 25, and the higher timeframe is not bearish.
* **Short**: mirror image (only if shorts are enabled).
* **ATR filter**: skip the trade if ATR on the previous bar was already > 50 % of
  the compression range — never buy into a volatility spike.
* **Enter on the close only**: signals are evaluated on closed bars; the engine
  fills at the next open, never on a wick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy


class BreakoutStrategy(Strategy):
    name = "breakout"
    description = "BB/Keltner squeeze breakout with volume, ADX and MTF confirmation"
    allowed_regimes = ("bull", "bear", "chop")

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        feats = compute_features(df, p)
        out = self._empty_signals(feats)

        prior_high = out["dc_upper"].shift(1)
        prior_low = out["dc_lower"].shift(1)
        squeeze_recent = out["squeeze"].shift(1).fillna(False).astype(bool)
        # ATR filter: block when volatility was already elevated vs. the compression
        atr_ok = out["atr_prev"] <= float(p["atr_filter_ratio"]) * out["range_width"].shift(1)
        atr_ok = atr_ok.fillna(False)
        vol_ok = out["vol_ratio"] >= float(p["volume_mult"])
        adx_ok = out["adx"] >= float(p["adx_min"])
        htf = out.get("htf_trend")

        long_cond = (
            (out["close"] > prior_high)
            & squeeze_recent
            & vol_ok
            & adx_ok
            & atr_ok
            & (out["plus_di"] > out["minus_di"])
        )
        short_cond = (
            (out["close"] < prior_low)
            & squeeze_recent
            & vol_ok
            & adx_ok
            & atr_ok
            & (out["minus_di"] > out["plus_di"])
        )
        if htf is not None:
            long_cond &= htf.fillna(0) >= 0
            short_cond &= htf.fillna(0) <= 0

        out["sig_long"] = long_cond.fillna(False)
        out["sig_short"] = short_cond.fillna(False)

        # stop: beyond the opposite side of the compression range, capped by ATR
        atr_stop = out["atr"] * float(p["atr_stop_mult"])
        out["stop_long"] = np.minimum(out["range_low"] - 0.15 * out["atr"], out["close"] - atr_stop)
        out["stop_short"] = np.maximum(out["range_high"] + 0.15 * out["atr"], out["close"] + atr_stop)

        out.loc[out["sig_long"], "reason"] = "squeeze-breakout-long"
        out.loc[out["sig_short"], "reason"] = "squeeze-breakout-short"

        # optional: close back inside the range invalidates the breakout
        out["exit_long"] = (out["close"] < out["dc_mid"]).fillna(False)
        out["exit_short"] = (out["close"] > out["dc_mid"]).fillna(False)
        out["range_width"] = out["range_width"]
        return out
