"""Funding-rate data path: CSV parsing, no-look-ahead alignment, features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tflow.data import (
    DataError,
    attach_funding,
    read_funding_csv,
    synthetic_funding,
)
from tflow.indicators import funding_features


def _write(tmp_path: Path, text: str, name: str = "funding.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_read_funding_csv_accepts_binance_raw_columns(tmp_path):
    path = _write(
        tmp_path,
        "symbol,timestamp_ms,funding_rate\n"
        "BTCUSDT,1609459200000,0.00010000\n"
        "BTCUSDT,1609488000000,-0.00020000\n",
    )
    series = read_funding_csv(path)
    assert list(series.to_numpy()) == [0.0001, -0.0002]
    assert str(series.index.tz) == "UTC"
    assert series.index[0] == pd.Timestamp("2021-01-01T00:00:00Z")
    assert series.name == "funding"


def test_read_funding_csv_accepts_iso_timestamps_and_dedupes(tmp_path):
    path = _write(
        tmp_path,
        "timestamp,funding\n"
        "2024-01-01T00:00:00Z,0.0003\n"
        "2024-01-01T08:00:00Z,0.0001\n"
        "2024-01-01T00:00:00Z,0.0004\n",
    )
    series = read_funding_csv(path)
    assert len(series) == 2
    assert series.iloc[0] == pytest.approx(0.0004)  # last write wins
    assert series.index.is_monotonic_increasing


def test_read_funding_csv_errors_are_explicit(tmp_path):
    missing = tmp_path / "nope.csv"
    with pytest.raises(DataError, match="not found"):
        read_funding_csv(missing)
    no_rate = _write(tmp_path, "timestamp,foo\n2024-01-01T00:00:00Z,1\n", "bad.csv")
    with pytest.raises(DataError, match="funding rate column"):
        read_funding_csv(no_rate)


def test_attach_funding_has_no_look_ahead(bars):
    funding = pd.Series(
        [0.001, 0.002, 0.003],
        index=pd.to_datetime(
            ["2024-01-01T00:00:00Z", "2024-01-01T08:00:00Z", "2024-01-01T16:00:00Z"]
        ),
    )
    frame = bars.iloc[:48].copy()
    frame.index = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    out = attach_funding(frame, funding, lookback_days=2)

    # a print stamped 08:00 is not usable by the bar that opens at 07:00
    assert out.loc[pd.Timestamp("2024-01-01T07:00Z"), "funding"] == pytest.approx(0.001)
    assert out.loc[pd.Timestamp("2024-01-01T08:00Z"), "funding"] == pytest.approx(0.002)
    assert out.loc[pd.Timestamp("2024-01-01T16:00Z"), "funding"] == pytest.approx(0.003)
    # features are computed on the print index, not forward-filled bars
    assert out["funding"].notna().all()
    assert out.attrs["funding_prints"] == 3


def test_attach_funding_computes_on_prints_not_bars(bars):
    """Filling first would triple-count each print and flatten the z-score."""
    frame = bars.iloc[:200].copy()
    frame.index = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    funding = synthetic_funding(frame, seed=5)
    out = attach_funding(frame, funding, lookback_days=5)

    feats = funding_features(funding, lookback_days=5)
    last_print = feats.index[-1]
    assert out.loc[last_print:, "funding_z"].iloc[0] == pytest.approx(feats["funding_z"].iloc[-1])


def test_funding_features_are_sane():
    idx = pd.date_range("2024-01-01", periods=300, freq="8h", tz="UTC")
    values = np.linspace(-0.001, 0.001, 300)
    feats = funding_features(pd.Series(values, index=idx), lookback_days=30, prints_per_day=3)
    assert set(feats.columns) == {"funding", "funding_mean", "funding_z", "funding_pct", "funding_apr"}
    assert feats["funding_pct"].dropna().between(0, 1).all()
    # the richest print is the top of its own lookback once the window fills
    assert feats["funding_pct"].iloc[-1] == pytest.approx(1.0, abs=1e-6)
    assert feats["funding_apr"].iloc[-1] == pytest.approx(values[-1] * 3 * 365)


def test_funding_features_requires_series():
    with pytest.raises(TypeError):
        funding_features([0.1, 0.2])  # type: ignore[arg-type]


def test_synthetic_funding_is_deterministic(bars):
    a = synthetic_funding(bars, seed=3)
    b = synthetic_funding(bars, seed=3)
    pd.testing.assert_series_equal(a, b)
    assert set(a.index) <= set(bars.index)
    assert a.abs().max() <= 0.004 + 1e-12
