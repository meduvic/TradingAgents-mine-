"""Market regime detection (catalog step 2 & 3).

A regime is one of:

* ``bull``  — price above a rising slow EMA, fast EMA above slow, ADX trending
* ``bear``  — the mirror image
* ``chop``  — anything else (range / sideways)

Strategies are allowed to *ask* for a regime, and the engine refuses trades that
fight it. Using one strategy in every regime is the classic way to lose money
in a bear market with a breakout bot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import adx, atr, bollinger, ema, slope

BULL = "bull"
BEAR = "bear"
CHOP = "chop"


def detect(
    df: pd.DataFrame,
    *,
    fast: int = 50,
    slow: int = 200,
    adx_period: int = 14,
    adx_min: float = 20.0,
    slope_period: int = 20,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Return a frame with ``regime`` (str), ``trend_score`` and ``regime_strength``.

    ``trend_score`` is a signed, roughly -1..1 measure combining price distance
    from the slow EMA (normalised by ATR), EMA alignment and slope. It is smooth
    enough to be used as a size multiplier by the risk manager.
    """
    close = df["close"].astype(float)
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    atr_v = atr(df, atr_period).replace(0.0, np.nan)
    adx_v = adx(df, adx_period)["adx"]
    slope_v = slope(slow_ema, slope_period)

    dist = (close - slow_ema) / atr_v
    align = np.sign(fast_ema - slow_ema)
    sign = np.sign(slope_v.fillna(0.0))
    score = (dist.clip(-6, 6) / 6.0 + 0.5 * align + 0.5 * sign) / 2.0
    score = score.clip(-1.0, 1.0)

    trending = adx_v >= adx_min
    regime = pd.Series(CHOP, index=df.index, dtype="object")
    bull = trending & (score > 0.25) & (close > slow_ema) & (fast_ema > slow_ema)
    bear = trending & (score < -0.25) & (close < slow_ema) & (fast_ema < slow_ema)
    regime[bull.fillna(False)] = BULL
    regime[bear.fillna(False)] = BEAR

    strength = (score.abs() * (adx_v.clip(0, 50) / 50.0)).clip(0.0, 1.0).fillna(0.0)
    return pd.DataFrame(
        {
            "regime": regime,
            "trend_score": score.fillna(0.0),
            "regime_strength": strength,
            "trend_adx": adx_v,
        }
    )


def volatility_state(df: pd.DataFrame, lookback: int = 100) -> pd.DataFrame:
    """Classify volatility as ``low`` / ``normal`` / ``high`` by BB-width percentile."""
    bb = bollinger(df["close"], 20, 2.0)
    width = bb["bb_width"]
    pct = width.rolling(lookback, min_periods=20).rank(pct=True)
    state = pd.Series("normal", index=df.index, dtype="object")
    state[pct <= 0.25] = "low"
    state[pct >= 0.80] = "high"
    return pd.DataFrame({"vol_percentile": pct, "vol_state": state})


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    """One-line summary of the most recent regime, for logs and alerts."""
    last = frame.iloc[-1]
    counts = frame["regime"].value_counts(normalize=True)
    return {
        "regime": str(last["regime"]),
        "trend_score": float(last["trend_score"]),
        "strength": float(last["regime_strength"]),
        "share": {str(k): round(float(v), 4) for k, v in counts.items()},
    }
