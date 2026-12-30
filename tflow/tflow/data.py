"""Data layer: exchange (ccxt) / CSV / synthetic, caching, resampling, MTF alignment.

Design goals
------------
* **Offline-first.** Backtests must be runnable without an exchange connection, so
  a deterministic synthetic market generator and a CSV source are first-class.
* **No look-ahead.** The multi-timeframe helper only exposes *closed* higher
  timeframe bars to a lower timeframe decision.
* **Cheap repeats.** Exchange responses are cached as CSV so that a backtest can
  be re-run in milliseconds and validated later on identical data.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .indicators import ema, funding_features, liquidation_features

OHLCV = ["open", "high", "low", "close", "volume"]

TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
    "1d": 1440, "3d": 4320, "1w": 10080,
}


class DataError(RuntimeError):
    """Raised when market data cannot be obtained or is malformed."""


# --------------------------------------------------------------------------- #
# frame hygiene
# --------------------------------------------------------------------------- #


def timeframe_to_offset(timeframe: str) -> pd.Timedelta:
    if timeframe not in TIMEFRAME_MINUTES:
        raise DataError(f"unsupported timeframe '{timeframe}'")
    return pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate + normalise an OHLCV frame (sorted, UTC, float, no dupes).

    Extra numeric columns (``funding``, ``liquidations``, ``open_interest`` …) are
    passed through untouched, so research data can reach a strategy without
    changing the engine.
    """
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise DataError(f"OHLCV frame is missing column(s): {', '.join(missing)}")
    extra = [c for c in df.columns if c not in OHLCV]
    out = df.loc[:, OHLCV + extra].copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index, utc=True)
        except Exception as exc:  # pragma: no cover - defensive
            raise DataError("OHLCV index must be datetime-like") from exc
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out[list(OHLCV)] = out[list(OHLCV)].astype(float)
    out = out.dropna(subset=["open", "high", "low", "close"])
    # repair impossible bars rather than silently training on them
    bad = (out["high"] < out["low"]) | (out["high"] < out["close"]) | (out["low"] > out["close"])
    if bool(bad.any()):
        hi = out.loc[bad, ["open", "high", "low", "close"]].max(axis=1)
        lo = out.loc[bad, ["open", "high", "low", "close"]].min(axis=1)
        out.loc[bad, "high"] = hi
        out.loc[bad, "low"] = lo
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    # keep only usable extra columns; a text/date column would break signal maths
    for col in extra:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if extra:
        out = out.drop(columns=[c for c in extra if out[c].isna().all()])
    return out


# --------------------------------------------------------------------------- #
# synthetic market
# --------------------------------------------------------------------------- #


def generate_synthetic(
    *,
    bars: int = 6_000,
    timeframe: str = "1h",
    seed: int = 42,
    start_price: float = 30_000.0,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Deterministic market with trends, chops, volatility clustering and volume.

    The generator is intentionally *not* a pure random walk: it switches between
    bull / bear / chop regimes, adds volatility clustering and fat tails, and
    ties volume to absolute return. That makes it a fair playground for a trend
    and breakout strategies — but it is **not** a substitute for real data.
    """
    rng = np.random.default_rng(seed)
    tf = timeframe_to_offset(timeframe)
    end = pd.Timestamp.now(tz="UTC") if end is None else pd.Timestamp(end, tz="UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    # snap the last bar to the timeframe grid measured from the epoch, so that
    # resampling to a higher timeframe never produces a half-filled bucket
    step_ns = int(tf.value)
    end = pd.Timestamp((int(end.value) // step_ns) * step_ns, tz="UTC")
    idx = pd.date_range(end=end, periods=bars, freq=tf, tz="UTC")

    # regime path: geometric durations so trends last long enough to trade
    n_regimes = max(4, bars // 350)
    cuts = np.sort(rng.choice(np.arange(1, bars), size=n_regimes - 1, replace=False))
    segments = np.split(np.arange(bars), cuts)
    drift = np.zeros(bars)
    vol = np.zeros(bars)
    regime_labels = np.empty(bars, dtype=object)
    for seg in segments:
        kind = rng.choice(["bull", "bear", "chop"], p=[0.4, 0.28, 0.32])
        if kind == "bull":
            drift[seg] = rng.uniform(0.0004, 0.0016)
            vol[seg] = rng.uniform(0.004, 0.011)
        elif kind == "bear":
            drift[seg] = rng.uniform(-0.0018, -0.0005)
            vol[seg] = rng.uniform(0.006, 0.016)
        else:
            drift[seg] = rng.uniform(-0.0002, 0.0002)
            vol[seg] = rng.uniform(0.003, 0.008)
        regime_labels[seg] = kind

    # volatility clustering: AR(1) on log-vol around the regime level
    log_vol = np.log(vol)
    shocks = rng.normal(0.0, 0.18, bars)
    for i in range(1, bars):
        log_vol[i] = 0.92 * log_vol[i - 1] + 0.08 * log_vol[i] + shocks[i] * 0.35
    vol = np.exp(log_vol)

    # fat-tailed standardised returns (Student-t, df=5)
    z = rng.standard_t(df=5, size=bars) / math.sqrt(5 / 3)
    returns = drift + vol * z
    close = start_price * np.exp(np.cumsum(returns))

    # build OHLC around the close path
    prev_close = np.concatenate([[start_price], close[:-1]])
    gap = rng.normal(0.0, 0.25, bars) * vol
    open_ = prev_close * np.exp(gap)
    span = np.abs(rng.normal(0.0, 1.0, bars)) * vol * 0.7 + 0.15 * vol
    high = np.maximum(open_, close) * np.exp(span)
    low = np.minimum(open_, close) * np.exp(-span)
    # wicks sometimes extend a lot (liquidation candles)
    wick_mask = rng.random(bars) < 0.02
    high[wick_mask] *= np.exp(np.abs(rng.normal(0, 0.02, wick_mask.sum())))
    low[wick_mask] *= np.exp(-np.abs(rng.normal(0, 0.02, wick_mask.sum())))

    base_vol = rng.uniform(50, 400)
    volume = base_vol * (0.4 + 3.0 * np.abs(returns) / (vol + 1e-9)) * rng.lognormal(0, 0.35, bars)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )
    df.index.name = "timestamp"
    df = normalize_ohlcv(df)
    # NB: do not stuff large objects into ``df.attrs`` — pandas 3 deep-copies
    # attrs on every row access, which turns a bar loop into molasses.
    return df


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #


def read_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise DataError(f"CSV file not found: {p}")
    df = pd.read_csv(p)
    ts_col = next((c for c in ("timestamp", "time", "date", "datetime", "ts") if c in df.columns), None)
    if ts_col is None:
        raise DataError(f"{p}: no timestamp column (expected one of timestamp/time/date/datetime/ts)")
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, unit="ms" if df[ts_col].dtype.kind in "iu" else None)
    df = df.set_index(ts_col)
    return normalize_ohlcv(df)


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index.name = "timestamp"
    out.to_csv(p)
    return p


# --------------------------------------------------------------------------- #
# ccxt exchange
# --------------------------------------------------------------------------- #


@dataclass
class ExchangeSession:
    """Thin, lazily-imported ccxt wrapper. Network failures raise ``DataError``."""

    exchange_id: str = "binance"
    market_type: str = "swap"
    api_key: str | None = None
    secret: str | None = None
    sandbox: bool = False
    timeout_ms: int = 20_000

    _client: Any = None

    @property
    def client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import ccxt  # noqa: PLC0415 - optional dependency
        except ImportError as exc:  # pragma: no cover - depends on env
            raise DataError("ccxt is not installed: pip install 'tflow[exchange]'") from exc
        if not hasattr(ccxt, self.exchange_id):
            raise DataError(f"unknown exchange id '{self.exchange_id}'")
        cfg: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": self.timeout_ms,
            "options": {"defaultType": "future" if self.market_type == "swap" else "spot"},
        }
        if self.api_key and self.secret:
            cfg["apiKey"] = self.api_key
            cfg["secret"] = self.secret
        client = getattr(ccxt, self.exchange_id)(cfg)
        if self.sandbox and hasattr(client, "set_sandbox_mode"):
            client.set_sandbox_mode(True)
        self._client = client
        return client

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 1_000) -> pd.DataFrame:
        client = self.client
        try:
            raw = client.fetch_ohlcv(symbol, timeframe=timeframe, limit=min(limit, 1_000))
        except Exception as exc:  # network / geo / auth — all become DataError
            raise DataError(f"ccxt fetch_ohlcv failed for {symbol} {timeframe}: {exc}") from exc
        return _rows_to_frame(raw)

    def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str,
        *,
        since: int | None = None,
        bars: int = 1_500,
    ) -> pd.DataFrame:
        """Paginate backwards-friendly forward fetches until ``bars`` are collected."""
        client = self.client
        tf_ms = TIMEFRAME_MINUTES.get(timeframe, 60) * 60_000
        out: list[list[float]] = []
        if since is None:
            since = client.milliseconds() - tf_ms * bars
        guard = 0
        while len(out) < bars and guard < 200:
            guard += 1
            try:
                chunk = client.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1_000)
            except Exception as exc:
                if out:
                    break
                raise DataError(f"ccxt fetch_ohlcv failed for {symbol}: {exc}") from exc
            if not chunk:
                break
            out.extend(chunk)
            next_since = int(chunk[-1][0]) + tf_ms
            if next_since <= since:
                break
            since = next_since
            if len(chunk) < 2:
                break
            time.sleep(client.rateLimit / 1000.0)
        if not out:
            raise DataError(f"no candles returned for {symbol} {timeframe}")
        df = _rows_to_frame(out)
        return df.tail(bars)

    def fetch_funding_rate_history(
        self, symbol: str, *, limit: int = 1_000, since: int | None = None
    ) -> pd.Series:
        """Funding prints (8 h on most venues) as a Series, paginated forwards."""
        client = self.client
        out: list[dict[str, Any]] = []
        cursor = since
        guard = 0
        while len(out) < limit and guard < 200:
            guard += 1
            try:
                chunk = client.fetch_funding_rate_history(symbol, since=cursor, limit=1_000)
            except Exception as exc:
                if out:
                    break
                raise DataError(f"fetch_funding_rate_history failed for {symbol}: {exc}") from exc
            if not chunk:
                break
            out.extend(chunk)
            last_ts = int(chunk[-1]["timestamp"])
            if cursor is not None and last_ts <= cursor:
                break
            cursor = last_ts + 1
            if len(chunk) < 2:
                break
            time.sleep(client.rateLimit / 1000.0)
        rows = [(r["timestamp"], r["fundingRate"]) for r in out if r.get("fundingRate") is not None]
        if not rows:
            raise DataError(f"no funding data returned for {symbol}")
        ts = pd.to_datetime([r[0] for r in rows], unit="ms", utc=True)
        series = pd.Series([float(r[1]) for r in rows], index=ts).sort_index()
        series = series[~series.index.duplicated(keep="last")]
        series.name = "funding"
        return series.tail(limit)

    def fetch_liquidations(self, symbol: str, *, limit: int = 1_000) -> pd.Series:
        """Recent forced-liquidation prints, if the venue exposes them.

        ccxt only implements ``fetch_liquidations`` on a handful of venues
        (Binance USD-M among them); elsewhere this raises :class:`DataError`
        with a message that says so instead of returning an empty series that
        looks like "no liquidations happened".
        """
        client = self.client
        fetch = getattr(client, "fetch_liquidations", None)
        if fetch is None:
            raise DataError(
                f"{client.id} does not expose liquidations through ccxt — supply a CSV instead"
            )
        try:
            rows = fetch(symbol, limit=limit)
        except Exception as exc:
            raise DataError(f"fetch_liquidations failed for {symbol} on {client.id}: {exc}") from exc
        if not rows:
            raise DataError(f"{client.id} returned no liquidation rows for {symbol}")
        parsed = []
        for row in rows:
            ts = row.get("timestamp")
            info = row.get("info") or {}
            value = (
                row.get("quoteValue")
                or row.get("price") and row.get("amount") and float(row["price"]) * float(row["amount"])
                or info.get("ap")
                and info.get("z")
                and float(info["ap"]) * float(info["z"])
            )
            if ts is None or value is None:
                continue
            parsed.append((ts, float(value)))
        if not parsed:
            raise DataError(f"could not parse liquidation rows for {symbol}")
        ts_index = pd.to_datetime([r[0] for r in parsed], unit="ms", utc=True)
        series = pd.Series([r[1] for r in parsed], index=ts_index).sort_index()
        series = series[~series.index.duplicated(keep="last")]
        series.name = "liquidations"
        return series

    def fetch_last_price(self, symbol: str) -> float:
        try:
            ticker = self.client.fetch_ticker(symbol)
        except Exception as exc:
            raise DataError(f"ccxt fetch_ticker failed for {symbol}: {exc}") from exc
        price = ticker.get("last") or ticker.get("close")
        if price is None:
            raise DataError(f"ticker for {symbol} has no last price")
        return float(price)

    def markets_volume(self, quote: str = "USDT", top: int = 15) -> pd.DataFrame:
        """Top-volume symbols (catalog step 4: scan volume, trade liquidity)."""
        client = self.client
        try:
            client.load_markets()
            tickers = client.fetch_tickers()
        except Exception as exc:
            raise DataError(f"ccxt fetch_tickers failed: {exc}") from exc
        rows = []
        for sym, t in tickers.items():
            market = client.markets.get(sym, {})
            if not market or not market.get("active", True):
                continue
            if quote and not sym.endswith(f"/{quote}"):
                continue
            if self.market_type == "swap" and not market.get("swap", False):
                continue
            qv = t.get("quoteVolume") or 0.0
            if not qv:
                base = t.get("baseVolume") or 0.0
                qv = base * (t.get("last") or 0.0)
            rows.append({"symbol": sym, "quote_volume": float(qv), "last": t.get("last")})
        df = pd.DataFrame(rows).sort_values("quote_volume", ascending=False).head(top)
        return df.reset_index(drop=True)


def _rows_to_frame(rows: Iterable[Iterable[float]]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=["timestamp", *OHLCV])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    return normalize_ohlcv(df)


# --------------------------------------------------------------------------- #
# high level loader with cache
# --------------------------------------------------------------------------- #


@dataclass
class DataSource:
    """Resolves a symbol/timeframe to an OHLCV frame, with on-disk caching."""

    source: str = "ccxt"
    cache_dir: Path | None = None
    exchange: ExchangeSession | None = None
    synthetic_seed: int = 42
    synthetic_bars: int = 6_000
    csv_path: str | Path | None = None

    def load(self, symbol: str, timeframe: str, *, bars: int = 1_500, refresh: bool = False) -> pd.DataFrame:
        if self.source == "synthetic":
            return generate_synthetic(
                bars=max(bars, self.synthetic_bars),
                timeframe=timeframe,
                seed=self.synthetic_seed,
                start_price=_seed_price(symbol),
            )
        if self.source == "csv":
            path = Path(self.csv_path) if self.csv_path else self._cache_path(symbol, timeframe, "csv")
            return read_csv(path)
        # ccxt with cache
        cache = self._cache_path(symbol, timeframe, self.exchange.exchange_id if self.exchange else "binance")
        if cache.exists() and not refresh:
            cached = read_csv(cache)
            if len(cached) >= min(bars, 200):
                return cached
        assert self.exchange is not None, "ccxt source requires an ExchangeSession"
        df = self.exchange.fetch_ohlcv_range(symbol, timeframe, bars=bars)
        write_csv(df, cache)
        return df

    def _cache_path(self, symbol: str, timeframe: str, exchange_id: str) -> Path:
        root = Path(self.cache_dir or "data/cache")
        safe = symbol.replace("/", "").replace(":", "_")
        return root / f"{exchange_id}_{safe}_{timeframe}.csv"


def _seed_price(symbol: str) -> float:
    base = symbol.split("/")[0].upper()
    return {
        "BTC": 42_000.0, "ETH": 2_300.0, "SOL": 95.0, "BNB": 310.0,
        "XRP": 0.55, "DOGE": 0.09, "ADA": 0.45, "AVAX": 32.0, "LINK": 14.5,
    }.get(base, 100.0)


# --------------------------------------------------------------------------- #
# funding rates (catalog step 24: funding bot)
# --------------------------------------------------------------------------- #


FUNDING_COLUMNS = ("funding", "funding_rate", "fundingRate", "rate")


def read_funding_csv(path: str | Path) -> pd.Series:
    """Read a funding-rate CSV into a Series indexed by UTC timestamp.

    Accepts a ``timestamp`` column (ISO or epoch ms) — or Binance's raw
    ``timestamp_ms``/``funding_rate`` pair — plus any of the usual rate names.
    """
    p = Path(path)
    if not p.exists():
        raise DataError(f"funding CSV not found: {p}")
    df = pd.read_csv(p)
    ts_col = next((c for c in ("timestamp", "time", "date", "datetime", "timestamp_ms", "ts") if c in df.columns), None)
    if ts_col is None:
        raise DataError(f"{p}: needs a timestamp column")
    if ts_col == "timestamp_ms" or pd.api.types.is_integer_dtype(df[ts_col]):
        ts = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    else:
        ts = pd.to_datetime(df[ts_col], utc=True)
    rate_col = next((c for c in FUNDING_COLUMNS if c in df.columns), None)
    if rate_col is None:
        raise DataError(f"{p}: needs a funding rate column (one of {', '.join(FUNDING_COLUMNS)})")
    series = pd.Series(df[rate_col].to_numpy(dtype=float), index=ts).sort_index()
    series = series[~series.index.duplicated(keep="last")].dropna()
    if series.empty:
        raise DataError(f"{p}: no usable funding rates")
    series.name = "funding"
    return series


def attach_funding(
    bars: pd.DataFrame,
    funding: pd.Series | pd.DataFrame,
    *,
    lookback_days: int = 30,
    prints_per_day: int = 3,
) -> pd.DataFrame:
    """Attach funding features to price bars **without look-ahead**.

    A print stamped ``T`` is known from ``T`` onwards, so bars whose open time is
    ``>= T`` may use it; earlier bars keep the previous print. Features are
    computed on the funding index first, then forward-filled.
    """
    if isinstance(funding, pd.DataFrame):
        col = next((c for c in FUNDING_COLUMNS if c in funding.columns), None)
        if col is None:
            raise DataError("funding frame has no rate column")
        series = funding[col]
    else:
        series = funding
    if series.empty:
        raise DataError("funding series is empty")

    feats = funding_features(
        series, lookback_days=lookback_days, prints_per_day=prints_per_day
    )
    aligned = feats.reindex(bars.index, method="ffill")
    out = bars.copy()
    for col in aligned.columns:
        out[col] = aligned[col]
    out["funding_apr"] = out["funding_apr"].ffill()
    out.attrs["funding_prints"] = int(len(feats))
    return out


LIQUIDATION_COLUMNS = (
    "liquidations",
    "liquidation_usd",
    "notional",
    "size",
    "value",
)


def read_liquidations_csv(path: str | Path) -> pd.Series:
    """Liquidation notional per print, indexed by UTC timestamp.

    Accepts a ``timestamp``/``timestamp_ms`` column plus any of
    ``liquidations``/``liquidation_usd``/``notional``/``long_liquidations``.
    A file with separate long/short columns is summed: for a *risk filter* the
    side of the burst matters less than its size.
    """
    p = Path(path)
    if not p.exists():
        raise DataError(f"liquidations CSV not found: {p}")
    df = pd.read_csv(p)
    ts_col = next((c for c in ("timestamp", "time", "datetime", "timestamp_ms", "ts") if c in df.columns), None)
    if ts_col is None:
        raise DataError(f"{p}: needs a timestamp column")
    if ts_col == "timestamp_ms" or pd.api.types.is_integer_dtype(df[ts_col]):
        ts = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    else:
        ts = pd.to_datetime(df[ts_col], utc=True)

    if {"long_liquidations", "short_liquidations"} <= set(df.columns):
        # side-split files: for a risk filter the total burst matters more than
        # which side got liquidated
        values = df["long_liquidations"].astype(float) + df["short_liquidations"].astype(float)
    else:
        value_col = next((c for c in LIQUIDATION_COLUMNS if c in df.columns), None)
        if value_col is None:
            raise DataError(
                f"{p}: needs a liquidation column (one of {', '.join(LIQUIDATION_COLUMNS)}"
                " or long_liquidations + short_liquidations)"
            )
        values = df[value_col].astype(float)

    series = pd.Series(values.to_numpy(dtype=float), index=ts).sort_index()
    series = series[~series.index.duplicated(keep="last")].dropna()
    if series.empty:
        raise DataError(f"{p}: no usable liquidation rows")
    series.name = "liquidations"
    return series


def attach_liquidations(
    bars: pd.DataFrame,
    liquidations: pd.Series,
    *,
    window: int = 24,
    baseline: int = 168,
) -> pd.DataFrame:
    """Attach liquidation pressure to bars without look-ahead.

    A print stamped ``T`` describes what already happened at ``T``; bars that
    *open* before ``T`` cannot know it.
    """
    if liquidations.empty:
        raise DataError("liquidations series is empty")
    feats = liquidation_features(liquidations, window=window, baseline=baseline)
    aligned = feats.reindex(bars.index, method="ffill")
    out = bars.copy()
    for col in aligned.columns:
        out[col] = aligned[col]
    out.attrs["liquidation_prints"] = int(len(feats))
    return out


def synthetic_liquidations(
    bars: pd.DataFrame, *, seed: int = 11, hourly: bool = True
) -> pd.Series:
    """Deterministic liquidation bursts for offline demos and tests."""
    rng = np.random.default_rng(seed)
    step = 1 if hourly else max(1, len(bars) // 500)
    idx = bars.index[::step]
    base = rng.gamma(shape=2.0, scale=1.2e6, size=len(idx))
    spikes = rng.random(len(idx)) < 0.03
    base[spikes] *= 8.0
    return pd.Series(base, index=idx, name="liquidations")


def synthetic_funding(
    bars: pd.DataFrame,
    *,
    seed: int = 7,
    prints_per_day: int = 3,
    base: float = 0.0001,
    sigma: float = 0.00035,
) -> pd.Series:
    """Deterministic funding series for offline demos and tests."""
    rng = np.random.default_rng(seed)
    step = max(1, int(24 * 60 / (prints_per_day * 60)))
    idx = bars.index[::step]
    # mean-reverting rate with occasional extremes (crowded positioning)
    rates = np.zeros(len(idx))
    shock = rng.normal(0.0, sigma, len(idx))
    for i in range(1, len(idx)):
        rates[i] = 0.85 * rates[i - 1] + 0.15 * base + shock[i]
    rates[np.abs(rates) > 0.004] = np.sign(rates[np.abs(rates) > 0.004]) * 0.004
    return pd.Series(rates, index=idx, name="funding")


# --------------------------------------------------------------------------- #
# resampling + multi-timeframe alignment
# --------------------------------------------------------------------------- #


def infer_timeframe(index: pd.DatetimeIndex) -> str | None:
    """Best-effort bar spacing of a series (``1h``, ``4h``, ``15m``, ``1d`` …).

    A CSV does not carry its timeframe. Guessing it wrong silently turns a 1h
    backtest into a "4h" one, so the CLI infers it and resamples explicitly.
    """
    if len(index) < 3:
        return None
    diffs = pd.Series(index).diff().dropna()
    if diffs.empty:
        return None
    step = diffs.mode()
    if step.empty:
        return None
    minutes = int(round(step.iloc[0].total_seconds() / 60))
    if minutes <= 0:
        return None
    if minutes % 1440 == 0:
        return f"{minutes // 1440}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate lower-timeframe bars into a higher timeframe (label = bar open)."""
    rule = pd.tseries.frequencies.to_offset(timeframe_to_offset(timeframe))
    agg = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return normalize_ohlcv(agg.dropna(subset=["open", "high", "low", "close"]))


def htf_trend(htf: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    """+1 / -1 trend on the higher timeframe, **shifted** so only closed bars leak out."""
    close = htf["close"].astype(float)
    fast_ema, slow_ema = ema(close, fast), ema(close, slow)
    trend = pd.Series(np.where(fast_ema > slow_ema, 1.0, -1.0), index=htf.index)
    trend[fast_ema.isna() | slow_ema.isna()] = np.nan
    return trend.shift(1)


def align_htf(ltf_index: pd.DatetimeIndex, htf_series: pd.Series) -> pd.Series:
    """Forward-fill a higher-timeframe series onto a lower-timeframe index."""
    if htf_series.empty:
        return pd.Series(np.nan, index=ltf_index)
    return htf_series.reindex(ltf_index, method="ffill")


def prepare_multi_timeframe(
    ltf: pd.DataFrame,
    *,
    higher_timeframe: str = "4h",
    fast: int = 50,
    slow: int = 200,
) -> pd.DataFrame:
    """Attach ``htf_trend`` (and HTF close) to the lower-timeframe frame."""
    out = ltf.copy()
    htf = resample_ohlcv(ltf, higher_timeframe)
    trend = htf_trend(htf, fast, slow)
    out["htf_trend"] = align_htf(out.index, trend)
    out["htf_close"] = align_htf(out.index, htf["close"])
    return out
