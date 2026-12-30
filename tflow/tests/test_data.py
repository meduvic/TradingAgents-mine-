from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tflow.data import (
    DataError,
    align_htf,
    generate_synthetic,
    htf_trend,
    normalize_ohlcv,
    prepare_multi_timeframe,
    read_csv,
    resample_ohlcv,
    write_csv,
)


def test_synthetic_is_deterministic_and_valid():
    a = generate_synthetic(bars=500, timeframe="1h", seed=11)
    b = generate_synthetic(bars=500, timeframe="1h", seed=11)
    pd.testing.assert_frame_equal(a, b)

    assert (a["high"] >= a[["open", "close", "low"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close", "high"]].min(axis=1)).all()
    assert (a["volume"] > 0).all()
    assert a.index.tz is not None and str(a.index.tz) == "UTC"
    assert a.index.is_monotonic_increasing and a.index.is_unique
    assert not a.isna().any().any()


def test_synthetic_seed_changes_the_path():
    a = generate_synthetic(bars=200, timeframe="1h", seed=1)
    b = generate_synthetic(bars=200, timeframe="1h", seed=2)
    assert not np.allclose(a["close"].to_numpy(), b["close"].to_numpy())


def test_normalize_repairs_impossible_bars():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [10, 10, 10],
            "high": [9, 12, 11],   # first bar: high < low/close
            "low": [11, 9, 9],
            "close": [10, 10, 10],
            "volume": [1, np.nan, -5],
        },
        index=idx,
    )
    out = normalize_ohlcv(df)
    assert (out["high"] >= out["close"]).all()
    assert (out["low"] <= out["close"]).all()
    assert (out["volume"] >= 0).all()


def test_normalize_requires_columns_and_dedupes():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 01:00"], tz="UTC")
    df = pd.DataFrame(
        {"open": [1, 2, 3], "high": [2, 3, 4], "low": [0.5, 1.5, 2.5], "close": [1.5, 2.5, 3.5], "volume": [1, 2, 3]},
        index=idx,
    )
    out = normalize_ohlcv(df)
    assert len(out) == 2
    assert out["close"].iloc[0] == 2.5  # keeps the last duplicate

    with pytest.raises(DataError):
        normalize_ohlcv(pd.DataFrame({"open": [1.0]}))


def test_naive_index_becomes_utc():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h")
    df = pd.DataFrame(
        {"open": [1, 2, 3], "high": [2, 3, 4], "low": [0.5, 1.5, 2.5], "close": [1.5, 2.5, 3.5], "volume": [1, 2, 3]},
        index=idx,
    )
    out = normalize_ohlcv(df)
    assert str(out.index.tz) == "UTC"


def test_resample_aggregates_correctly():
    df = generate_synthetic(bars=48, timeframe="1h", seed=3, end="2024-01-01 23:00")
    htf = resample_ohlcv(df, "4h")
    assert len(htf) == 12
    first = df.iloc[:4]
    assert htf["open"].iloc[0] == pytest.approx(first["open"].iloc[0])
    assert htf["high"].iloc[0] == pytest.approx(first["high"].max())
    assert htf["low"].iloc[0] == pytest.approx(first["low"].min())
    assert htf["close"].iloc[0] == pytest.approx(first["close"].iloc[-1])
    assert htf["volume"].iloc[0] == pytest.approx(first["volume"].sum())


def test_htf_trend_is_lagged_no_lookahead():
    from tflow.indicators import ema

    df = generate_synthetic(bars=400, timeframe="1h", seed=5)
    htf = resample_ohlcv(df, "4h")
    raw = htf_trend(htf, 10, 20)
    aligned = align_htf(df.index, raw)
    # the trend visible at a 4h bar's open comes from strictly earlier bars
    for pos in (40, 41, 42, 43):
        ts = htf.index[pos]
        fast_v = ema(htf["close"].iloc[:pos], 10).iloc[-1]
        slow_v = ema(htf["close"].iloc[:pos], 20).iloc[-1]
        expected = 1.0 if fast_v > slow_v else -1.0
        assert aligned.loc[ts] == expected
        mid = ts + pd.Timedelta(hours=2)
        if mid in aligned.index:  # a bar in the middle of the bucket sees the same value
            assert aligned.loc[mid] == expected


def test_prepare_multi_timeframe_adds_columns():
    df = generate_synthetic(bars=300, timeframe="1h", seed=9)
    out = prepare_multi_timeframe(df, higher_timeframe="4h", fast=10, slow=30)
    assert "htf_trend" in out.columns
    assert out["htf_trend"].isin([-1.0, 1.0]).any()
    assert len(out) == len(df)


def test_csv_roundtrip(tmp_path: Path):
    df = generate_synthetic(bars=50, timeframe="1h", seed=2)
    path = write_csv(df, tmp_path / "bars.csv")
    back = read_csv(path)
    assert len(back) == len(df)
    assert (back.index == df.index).all()
    assert np.allclose(back["close"].to_numpy(), df["close"].to_numpy())
    assert np.allclose(back["volume"].to_numpy(), df["volume"].to_numpy())


def test_read_csv_needs_timestamp(tmp_path: Path):
    p = tmp_path / "bad.csv"
    p.write_text("open,high,low,close,volume\n1,2,0.5,1.5,10\n")
    with pytest.raises(DataError):
        read_csv(p)


def test_seed_prices_are_venue_agnostic():
    from tflow.data import _seed_price

    assert _seed_price("BTC/USDT") == pytest.approx(42_000)
    assert _seed_price("UNKNOWN/USDT") == pytest.approx(100)


def test_extra_columns_survive_normalisation(tmp_path):
    """Funding / liquidation columns must reach a strategy untouched."""
    df = generate_synthetic(bars=40, timeframe="1h", seed=1)
    df["funding"] = np.linspace(0.0001, 0.0004, len(df))
    df["open_interest"] = 1_000_000.0
    df["note"] = "text column"  # non-numeric -> dropped
    out = normalize_ohlcv(df)
    assert "funding" in out.columns and "open_interest" in out.columns
    assert "note" not in out.columns
    assert out["funding"].iloc[-1] == pytest.approx(0.0004)

    path = write_csv(out, tmp_path / "extra.csv")
    back = read_csv(path)
    assert "funding" in back.columns
    assert back["open_interest"].iloc[0] == pytest.approx(1_000_000.0)


# --------------------------------------------------------------------------- #
# timeframe inference (a CSV does not carry its own bar size)
# --------------------------------------------------------------------------- #
def test_infer_timeframe_matches_the_bar_spacing():
    from tflow.data import infer_timeframe

    idx = pd.date_range("2024-01-01", periods=50, freq="h", tz="UTC")
    assert infer_timeframe(idx) == "1h"
    assert infer_timeframe(pd.date_range("2024-01-01", periods=50, freq="4h", tz="UTC")) == "4h"
    assert infer_timeframe(pd.date_range("2024-01-01", periods=50, freq="15min", tz="UTC")) == "15m"
    assert infer_timeframe(pd.date_range("2024-01-01", periods=50, freq="D", tz="UTC")) == "1d"


def test_infer_timeframe_is_none_when_it_cannot_tell():
    from tflow.data import infer_timeframe

    assert infer_timeframe(pd.DatetimeIndex([])) is None
    assert infer_timeframe(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")) is None


def test_resampling_a_1h_series_to_4h_is_ohlcv_correct():
    df = generate_synthetic(bars=400, timeframe="1h", seed=9)
    four = resample_ohlcv(df, "4h")
    assert len(four) == pytest.approx(len(df) / 4, rel=0.05)
    # check a bucket in the middle: edges may hold a partial bucket
    start = four.index[3]
    end = four.index[4]
    bucket = df.loc[(df.index >= start) & (df.index < end)]
    assert len(bucket) == 4
    assert four["open"].loc[start] == pytest.approx(bucket["open"].iloc[0])
    assert four["close"].loc[start] == pytest.approx(bucket["close"].iloc[-1])
    assert four["high"].loc[start] == pytest.approx(bucket["high"].max())
    assert four["low"].loc[start] == pytest.approx(bucket["low"].min())
    assert four["volume"].loc[start] == pytest.approx(bucket["volume"].sum())
