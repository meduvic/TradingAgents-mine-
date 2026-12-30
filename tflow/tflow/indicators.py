"""Technical indicators — vectorised, dependency-free (pandas + numpy only).

Every function takes a pandas Series/DataFrame and returns a Series/DataFrame
aligned to the same index, with no look-ahead: a value at bar *i* only uses bars
``<= i``. Wilder's smoothing is implemented as an EWMA with ``alpha = 1/n``,
which is the standard definition.

OHLCV frames use lowercase columns: ``open high low close volume``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLC_COLUMNS = ("open", "high", "low", "close", "volume")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _series(df: pd.DataFrame | pd.Series, name: str = "close") -> pd.Series:
    if isinstance(df, pd.Series):
        return df.astype(float)
    if name not in df.columns:
        raise KeyError(f"column '{name}' not present")
    return df[name].astype(float)


def wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothed moving average: SMA seed, then RMA recursion.

    This is the definition used by TA-Lib / TradingView, so ATR, RSI and ADX match
    the values a trader sees on the chart.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    s = series.astype(float)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid = s.dropna()
    if len(valid) < period:
        return out
    seed = float(valid.iloc[:period].mean())
    seed_index = valid.index[period - 1]
    tail = valid.iloc[period:]
    seeded = pd.concat(
        [pd.Series([seed], index=pd.Index([seed_index])), tail.astype(float)]
    )
    smoothed = seeded.ewm(alpha=1.0 / period, adjust=False).mean()
    out.loc[smoothed.index] = smoothed.to_numpy()
    return out


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.astype(float).rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.astype(float).ewm(span=period, adjust=False, min_periods=period).mean()


def rolling_std(series: pd.Series, period: int) -> pd.Series:
    return series.astype(float).rolling(period, min_periods=period).std(ddof=0)


def true_range(df: pd.DataFrame) -> pd.Series:
    high, low, close = _series(df, "high"), _series(df, "low"), _series(df, "close")
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


# --------------------------------------------------------------------------- #
# trend / volatility
# --------------------------------------------------------------------------- #


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder)."""
    return wilder_rma(true_range(df), period)


def atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return atr(df, period) / _series(df, "close")


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder)."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = wilder_rma(gain, period)
    avg_loss = wilder_rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # all-gain window -> RSI 100; all-loss -> 0
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return out


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index with +DI / -DI (Wilder)."""
    high, low = _series(df, "high"), _series(df, "low")
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)

    atr_v = wilder_rma(true_range(df), period).replace(0.0, np.nan)
    plus_di = 100.0 * wilder_rma(plus_dm, period) / atr_v
    minus_di = 100.0 * wilder_rma(minus_dm, period) / atr_v
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return pd.DataFrame(
        {
            "adx": wilder_rma(dx.fillna(0.0), period),
            "plus_di": plus_di,
            "minus_di": minus_di,
        }
    )


# --------------------------------------------------------------------------- #
# bands / channels
# --------------------------------------------------------------------------- #


def bollinger(close: pd.Series, period: int = 20, mult: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    sd = rolling_std(close, period)
    upper = mid + mult * sd
    lower = mid - mult * sd
    width = (upper - lower) / mid.replace(0.0, np.nan)
    span = (upper - lower).replace(0.0, np.nan)
    pct_b = (close - lower) / span
    return pd.DataFrame(
        {"bb_upper": upper, "bb_mid": mid, "bb_lower": lower, "bb_width": width, "bb_pct_b": pct_b}
    )


def keltner(df: pd.DataFrame, period: int = 20, mult: float = 1.5) -> pd.DataFrame:
    """Keltner Channel: EMA(close) +/- mult * ATR."""
    mid = ema(_series(df, "close"), period)
    rng = atr(df, period)
    return pd.DataFrame(
        {"kc_upper": mid + mult * rng, "kc_mid": mid, "kc_lower": mid - mult * rng}
    )


def donchian(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Rolling highest high / lowest low **including** the current bar."""
    high, low = _series(df, "high"), _series(df, "low")
    upper = high.rolling(period, min_periods=period).max()
    lower = low.rolling(period, min_periods=period).min()
    return pd.DataFrame(
        {
            "dc_upper": upper,
            "dc_lower": lower,
            "dc_mid": (upper + lower) / 2.0,
            "dc_width": upper - lower,
        }
    )


# --------------------------------------------------------------------------- #
# volume-weighted measures
# --------------------------------------------------------------------------- #


def rolling_vwap(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Rolling VWAP over ``period`` bars using the typical price."""
    typical = (_series(df, "high") + _series(df, "low") + _series(df, "close")) / 3.0
    vol = _series(df, "volume").clip(lower=0.0)
    pv = (typical * vol).rolling(period, min_periods=period).sum()
    v = vol.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return pv / v


def vwma(close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    c = close.astype(float)
    v = volume.astype(float).clip(lower=0.0)
    num = (c * v).rolling(period, min_periods=period).sum()
    den = v.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return num / den


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume relative to its moving average (1.5 = 150 % of normal)."""
    v = volume.astype(float).clip(lower=0.0)
    base = sma(v, period).replace(0.0, np.nan)
    return v / base


# --------------------------------------------------------------------------- #
# derived helpers
# --------------------------------------------------------------------------- #


def slope(series: pd.Series, period: int = 20) -> pd.Series:
    """Normalised slope: % change of the smoothed series across ``period`` bars."""
    s = series.astype(float)
    base = s.shift(period).replace(0.0, np.nan)
    return (s - s.shift(period)) / base


def is_squeeze(bb: pd.DataFrame, kc: pd.DataFrame, lookback: int = 1) -> pd.Series:
    """Bollinger Bands inside the Keltner Channel => volatility compression."""
    inside = (bb["bb_upper"] < kc["kc_upper"]) & (bb["bb_lower"] > kc["kc_lower"])
    if lookback <= 1:
        return inside.fillna(False)
    return inside.rolling(lookback, min_periods=1).max().astype(bool)


# --------------------------------------------------------------------------- #
# funding rates (perpetual swaps)
# --------------------------------------------------------------------------- #


def funding_features(
    funding: pd.Series,
    *,
    lookback_days: int = 30,
    prints_per_day: int = 3,
) -> pd.DataFrame:
    """Perpetual funding-rate statistics, computed **on the funding prints**.

    Funding is paid every 8 h on most venues, so a rolling window must be counted
    in prints (3 per day), not in price bars. Features:

    * ``funding``      — the raw rate per print
    * ``funding_mean`` — mean over the lookback
    * ``funding_z``    — z-score of the current print vs the lookback
    * ``funding_pct``  — percentile rank inside the lookback (0..1)
    * ``funding_apr``  — annualised carry, ``rate × prints_per_day × 365``

    Compute this on the *funding series index* and then forward-fill onto bars;
    computing it on already-filled bars would triple-count each print.
    """
    if not isinstance(funding, pd.Series):
        raise TypeError("funding must be a pandas Series indexed by timestamp")
    s = funding.astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    window = max(int(prints_per_day), int(lookback_days * prints_per_day))
    min_periods = max(int(prints_per_day), window // 3)
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std(ddof=0)
    z = (s - mean) / std.replace(0.0, np.nan)
    pct = s.rolling(window, min_periods=min_periods).rank(pct=True)
    return pd.DataFrame(
        {
            "funding": s,
            "funding_mean": mean,
            "funding_z": z,
            "funding_pct": pct,
            "funding_apr": s * prints_per_day * 365.0,
        }
    )


# --------------------------------------------------------------------------- #
# liquidations (catalog step 1)
# --------------------------------------------------------------------------- #


def liquidation_features(
    liquidations: pd.Series,
    *,
    window: int = 24,
    min_periods: int | None = None,
    baseline: int = 168,
) -> pd.DataFrame:
    """Rolling liquidation pressure, computed **on the liquidation prints**.

    ``liquidations`` is a USD-notional series (one row per burst or per hour).
    Output columns:

    * ``liquidations``      — the raw print
    * ``liq_sum``           — rolling sum over ``window`` prints (pressure)
    * ``liq_z``             — z-score of that sum vs a longer ``baseline`` window
    * ``liq_ratio``         — sum / baseline mean (>1 = more forced selling/buying
      than usual)

    Compute this on the print index and forward-fill onto bars later; calculating
    it after filling would count an empty hour as a real zero.
    """
    if not isinstance(liquidations, pd.Series):
        raise TypeError("liquidations must be a pandas Series indexed by timestamp")
    s = liquidations.astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    window = max(1, int(window))
    min_periods = int(min_periods or max(1, window // 2))
    roll = s.rolling(window, min_periods=min_periods).sum()
    base = roll.rolling(max(baseline, window), min_periods=max(window, baseline // 4))
    mean = base.mean()
    std = base.std(ddof=0)
    return pd.DataFrame(
        {
            "liquidations": s,
            "liq_sum": roll,
            "liq_z": (roll - mean) / std.replace(0.0, np.nan),
            "liq_ratio": roll / mean.replace(0.0, np.nan),
        }
    )


# --------------------------------------------------------------------------- #
# feature bundle used by strategies and the backtester
# --------------------------------------------------------------------------- #


def compute_features(df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
    """Attach every indicator the strategies need, using one pass over the data."""
    p = params
    out = df.copy()
    close, high, low = out["close"], out["high"], out["low"]
    volume = out["volume"] if "volume" in out else pd.Series(0.0, index=out.index)

    out["ema_fast"] = ema(close, int(p["trend_ema_fast"]))
    out["ema_slow"] = ema(close, int(p["trend_ema_slow"]))

    atr_v = atr(out, int(p["atr_period"]))
    out["atr"] = atr_v
    out["atr_pct"] = atr_v / close

    out["rsi"] = rsi(close, int(p["rsi_period"]))

    bb = bollinger(close, int(p["bb_period"]), float(p["bb_std"]))
    kc = keltner(out, int(p["kc_period"]), float(p["kc_mult"]))
    out = out.join(bb).join(kc)
    out["squeeze"] = is_squeeze(bb, kc, int(p["squeeze_lookback"]))

    dc = donchian(out, int(p["donchian"]))
    out = out.join(dc)
    range_n = int(p["range_lookback"])
    out["range_high"] = high.rolling(range_n, min_periods=range_n).max()
    out["range_low"] = low.rolling(range_n, min_periods=range_n).min()
    out["range_width"] = out["range_high"] - out["range_low"]
    out["range_width_atr"] = out["range_width"] / atr_v.replace(0.0, np.nan)

    adx_df = adx(out, int(p["adx_period"]))
    out = out.join(adx_df)

    vol_ma_n = int(p.get("volume_ma", 20))
    out["vol_ratio"] = volume_ratio(volume, vol_ma_n)
    out["vwap"] = rolling_vwap(out, max(vol_ma_n, 20))
    out["vwma"] = vwma(close, volume, max(vol_ma_n, 20))

    # ATR on the *prior* bar, used for the "don't enter into a volatility spike" filter
    out["atr_prev"] = atr_v.shift(1)
    out["ema_slow_slope"] = slope(out["ema_slow"], 20)
    out["ema_slope_fast"] = slope(out["ema_fast"], 10)
    out["higher_high"] = high.rolling(5, min_periods=5).max()
    out["lower_low"] = low.rolling(5, min_periods=5).min()
    return out
