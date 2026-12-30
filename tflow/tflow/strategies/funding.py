"""Funding-rate bot (catalog step 24).

Perpetual funding is the price of positioning. When funding is deeply negative,
shorts pay longs to stay short — positioning is crowded one way, and the unwind
tends to be violent in the other direction.

What the data actually says (BTCUSDT perp, 2021-01 → 2026-09, 49,885 hourly
observations, funding forward-filled from 8 h prints)::

    funding quintile   forward 7d mean (trend up / trend down)
    q1 (lowest)              +1.26 %  /  +1.53 %
    q3                         +0.67 %  /  +0.69 %
    q5 (highest)               +0.48 %  /  -0.06 %

So the **long** leg — buying crowded shorts — carries the edge, while the mirror
"short crowded longs" leg does not (crowded longs in a bull market simply keep
paying and keep winning). The bot is therefore long-biased by default:
``funding_shorts_enabled: 0``. Turning the short leg on is allowed, but then it
is your hypothesis, not the data's.

Entry: funding in the bottom ``funding_low_pct`` of its 30-day range, z-score at
or below −``funding_z_entry``, and RSI off the floor (> 30) so the bot is not
buying a free-fall. Exit: funding back past the median, the 3×ATR stop, or the
7-day horizon — no fixed take-profit, because the thesis itself is the exit.

Measured on the real series (BTCUSDT 1h 2017-08 → 2026-09, funding 2021-01 →):

* full period 2021-2026: +16.5 %, PF 1.14, Sharpe 0.23, max DD −36 %
* 2021-2024: 10.0 k → 17.0 k · 2025-2026: 17.0 k → 11.6 k

The edge existed and then decayed as BTC funding compressed. That is a
**research result, not a licence to deploy**: run ``tflow validate -s funding``
and read the out-of-sample verdict before risking a cent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import compute_features
from .base import Strategy, StrategyDataError

FUNDING_COLS = ("funding", "funding_pct", "funding_z")


class FundingStrategy(Strategy):
    name = "funding"
    description = "Crowded-shorts funding squeeze (long-biased) with ATR stops and a 7-day horizon"
    allowed_regimes = ("bull", "bear", "chop")
    requires = ("funding",)
    #: funding extremes unwind over days, not hours (7 days on 1h bars)
    time_exit_bars = 168
    #: no fixed take-profit: the exit *is* the thesis — funding back past the
    #: median, or the 7-day horizon. A fixed target cuts the winner that pays
    #: for the six stops around it (measured: 2R/5R targets turn +16.5% into −2.9%).
    target_r: tuple[float, ...] = ()
    #: a cascade stops out in clusters — wait 2 days before re-entering
    cooldown_bars = 48

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in FUNDING_COLS if c not in df.columns]
        if missing:
            raise StrategyDataError(
                "funding strategy needs funding-rate data (missing: "
                + ", ".join(missing)
                + "). Fetch it with `tflow fetch --funding`, or pass "
                "`--funding-csv <file>` (`timestamp,funding` columns)."
            )

        p = self.params
        feats = compute_features(df, p)
        out = self._empty_signals(feats)

        funding_ok = out["funding_pct"].notna() & out["funding_z"].notna()
        crowded_shorts = (out["funding_pct"] <= float(p["funding_low_pct"])) & (
            out["funding_z"] <= -float(p["funding_z_entry"])
        )
        # don't catch a falling knife: funding stays negative for days during a
        # liquidation cascade, so wait until RSI has lifted off the floor
        stabilising = out["rsi"] > 30.0

        out["sig_long"] = (funding_ok & crowded_shorts & stabilising).fillna(False)

        if float(p.get("funding_shorts_enabled", 0.0)) > 0:
            crowded_longs = (out["funding_pct"] >= float(p["funding_high_pct"])) & (
                out["funding_z"] >= float(p["funding_z_entry"])
            )
            out["sig_short"] = (funding_ok & crowded_longs & (out["rsi"] < 70.0)).fillna(False)

        # a multi-day hold needs room to breathe: 3x ATR, still capped by the 5% hard stop
        atr_stop = out["atr"] * float(p["atr_stop_mult"]) * 1.5
        out["stop_long"] = np.minimum(out["lower_low"] - 0.5 * out["atr"], out["close"] - atr_stop)
        out["stop_short"] = np.maximum(out["higher_high"] + 0.5 * out["atr"], out["close"] + atr_stop)

        out.loc[out["sig_long"], "reason"] = "funding-squeeze-long"
        out.loc[out["sig_short"], "reason"] = "funding-squeeze-short"

        # the thesis is dead once funding is back past the median; RSI is a
        # *sizing/entry* filter here, not an exit — 75 is normal in an uptrend
        exit_pct = float(p["funding_exit_pct"])
        out["exit_long"] = (out["funding_pct"] >= exit_pct).fillna(False)
        out["exit_short"] = (out["funding_pct"] <= 1.0 - exit_pct).fillna(False)
        return out
