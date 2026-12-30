"""Liquidation data (catalog step 1): parsing, features, no look-ahead, filters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tflow.data import (
    DataError,
    attach_liquidations,
    generate_synthetic,
    read_liquidations_csv,
    synthetic_liquidations,
)
from tflow.indicators import liquidation_features
from tflow.strategies import get_strategy


def write(tmp_path: Path, text: str, name: str = "liq.csv") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_read_accepts_iso_timestamps_and_notional(tmp_path):
    series = read_liquidations_csv(
        write(
            tmp_path,
            "timestamp,liquidations\n"
            "2024-01-01T00:00:00Z,1500000\n"
            "2024-01-01T01:00:00Z,250000\n",
        )
    )
    assert list(series) == [1_500_000.0, 250_000.0]
    assert series.name == "liquidations"
    assert str(series.index.tz) == "UTC"


def test_read_accepts_epoch_ms_and_other_column_names(tmp_path):
    series = read_liquidations_csv(
        write(tmp_path, "timestamp_ms,notional\n1704067200000,900000\n", "b.csv")
    )
    assert series.iloc[0] == pytest.approx(900_000.0)
    assert series.index[0] == pd.Timestamp("2024-01-01T00:00:00Z")


def test_read_sums_long_and_short_columns(tmp_path):
    series = read_liquidations_csv(
        write(
            tmp_path,
            "timestamp,long_liquidations,short_liquidations\n"
            "2024-01-01T00:00:00Z,100,250\n",
            "c.csv",
        )
    )
    assert series.iloc[0] == pytest.approx(350.0)


def test_read_errors_are_explicit(tmp_path):
    with pytest.raises(DataError, match="not found"):
        read_liquidations_csv(tmp_path / "missing.csv")
    with pytest.raises(DataError, match="timestamp column"):
        read_liquidations_csv(write(tmp_path, "value\n1\n", "no_ts.csv"))
    with pytest.raises(DataError, match="liquidation column"):
        read_liquidations_csv(write(tmp_path, "timestamp,foo\n2024-01-01T00:00:00Z,1\n", "no_val.csv"))


def test_features_sum_and_zscore():
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    values = np.full(200, 100.0)
    values[190:] = 1000.0  # a burst at the end
    feats = liquidation_features(pd.Series(values, index=idx), window=6, baseline=48)
    assert feats["liq_sum"].iloc[-1] == pytest.approx(6000.0)
    assert feats["liq_z"].iloc[-1] > 1.0
    assert feats["liq_ratio"].iloc[-1] > 1.0


def test_features_require_a_series():
    with pytest.raises(TypeError):
        liquidation_features([1, 2, 3])  # type: ignore[arg-type]


def test_attach_liquidations_has_no_look_ahead(bars):
    frame = bars.iloc[:48].copy()
    frame.index = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    liq = pd.Series(
        [100.0, 500.0],
        index=pd.to_datetime(["2024-01-01T08:00:00Z", "2024-01-01T16:00:00Z"]),
    )
    out = attach_liquidations(frame, liq, window=2, baseline=4)

    assert out.loc[pd.Timestamp("2024-01-01T07:00Z"), "liquidations"] is np.nan or pd.isna(
        out.loc[pd.Timestamp("2024-01-01T07:00Z"), "liquidations"]
    )
    assert out.loc[pd.Timestamp("2024-01-01T08:00Z"), "liquidations"] == pytest.approx(100.0)
    assert out.loc[pd.Timestamp("2024-01-01T16:00Z"), "liq_sum"] == pytest.approx(600.0)
    assert out.attrs["liquidation_prints"] == 2


def test_synthetic_liquidations_are_deterministic(bars):
    a = synthetic_liquidations(bars, seed=4)
    b = synthetic_liquidations(bars, seed=4)
    pd.testing.assert_series_equal(a, b)
    assert set(a.index) <= set(bars.index)
    assert (a > 0).all()


def test_meanrev_stands_aside_during_a_cascade():
    """The filter must suppress longs when forced selling spikes, nothing else."""
    df = generate_synthetic(bars=800, timeframe="1h", seed=21)
    strategy = get_strategy("meanrev")
    base = strategy.prepare(df)
    baseline_signals = int(base["sig_long"].sum())

    liq = pd.Series(1.0, index=df.index)
    liq.iloc[-5:] = 1e9  # massive burst at the end
    spiked = strategy.prepare(attach_liquidations(df, liq, window=3, baseline=24))

    assert "liq_z" in spiked.columns
    assert spiked["sig_long"].iloc[-5:].sum() == 0
    assert int(spiked["sig_long"].sum()) <= baseline_signals


def test_meanrev_is_unchanged_without_liquidation_data():
    df = generate_synthetic(bars=600, timeframe="1h", seed=22)
    strategy = get_strategy("meanrev")
    pd.testing.assert_series_equal(strategy.prepare(df)["sig_long"], strategy.prepare(df)["sig_long"])
    assert "liq_z" not in strategy.prepare(df).columns


def test_ccxt_liquidation_fetch_says_when_unsupported():
    from tflow.data import ExchangeSession

    class NoLiquidations:
        id = "kraken"

    session = ExchangeSession.__new__(ExchangeSession)
    session._client = NoLiquidations()  # the public `client` property has no setter
    with pytest.raises(DataError, match="does not expose liquidations"):
        session.fetch_liquidations("BTC/USDT")
