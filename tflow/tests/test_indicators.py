from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.indicators import (
    adx,
    atr,
    bollinger,
    compute_features,
    donchian,
    ema,
    is_squeeze,
    keltner,
    rolling_vwap,
    rsi,
    sma,
    true_range,
    volume_ratio,
    wilder_rma,
)

from tests.helpers import make_frame


def test_sma_and_ema_match_manual():
    s = pd.Series([1, 2, 3, 4, 5, 6], dtype=float)
    assert sma(s, 3).iloc[2] == pytest.approx(2.0)
    assert sma(s, 3).iloc[-1] == pytest.approx(5.0)
    # EMA with adjust=False: alpha = 2/(n+1)
    ema_series = ema(s, 3)
    expected = s.iloc[0]
    for value in s.iloc[1:]:
        expected = expected + (2 / 4) * (value - expected)
    assert ema_series.iloc[-1] == pytest.approx(expected)


def test_wilder_rma_seed_and_alpha():
    s = pd.Series(np.arange(1, 21), dtype=float)
    r = wilder_rma(s, 5)
    assert np.isnan(r.iloc[3])
    assert r.iloc[4] == pytest.approx(3.0)  # SMA seed
    assert r.iloc[5] == pytest.approx(r.iloc[4] + (6 - r.iloc[4]) / 5)


def test_true_range_and_atr():
    df = make_frame([10, 11, 12, 11, 13], spread=1.0)
    tr = true_range(df)
    assert tr.iloc[0] == pytest.approx(2.0)  # high-low of the first bar
    assert tr.iloc[1] == pytest.approx(2.0)
    atr_series = atr(df, 3)
    assert atr_series.iloc[-1] > 0
    assert atr_series.notna().sum() == 3


def test_rsi_bounds_and_known_values():
    up = pd.Series(np.arange(1, 40), dtype=float)
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(np.arange(40, 1, -1), dtype=float)
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    flat = pd.Series(np.full(40, 5.0))
    assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)
    mixed = pd.Series(np.sin(np.linspace(0, 20, 200)) + 2)
    values = rsi(mixed, 14).dropna()
    assert values.between(0, 100).all()


def test_bollinger_and_keltner_squeeze():
    rng = np.random.default_rng(0)
    df = make_frame(100 + np.cumsum(rng.normal(0, 0.05, 300)))
    close = df["close"]
    bb_full = bollinger(close, 20, 2.0)
    bb = bb_full.dropna()
    assert (bb["bb_upper"] >= bb["bb_mid"]).all()
    assert (bb["bb_lower"] <= bb["bb_mid"]).all()
    assert (bb["bb_width"] > 0).all()
    kc = keltner(df, 20, 1.5)
    squeeze = is_squeeze(bb_full, kc, 1)
    assert squeeze.dtype == bool
    # a quiet market must register as squeezing somewhere
    assert squeeze.any()


def test_donchian_is_rolling_extreme():
    df = make_frame([1, 5, 2, 8, 3, 4], spread=0.1)
    dc = donchian(df, 3)
    assert dc["dc_upper"].iloc[2] == pytest.approx(5.1)
    assert dc["dc_lower"].iloc[2] == pytest.approx(0.9)
    assert dc["dc_upper"].iloc[3] == pytest.approx(8.1)


def test_adx_range_and_direction():
    trending = make_frame(np.linspace(100, 200, 120))
    out = adx(trending, 14)
    assert out["adx"].dropna().iloc[-1] > 25
    assert (out["plus_di"].dropna() > out["minus_di"].dropna()).all()
    falling = make_frame(np.linspace(200, 100, 120))
    out2 = adx(falling, 14)
    assert (out2["minus_di"].dropna() > out2["plus_di"].dropna()).all()


def test_vwap_and_volume_ratio():
    df = make_frame([10, 10, 10, 10], spread=0.0)
    df["volume"] = [1, 1, 1, 3]
    vwap = rolling_vwap(df, 2)
    assert vwap.iloc[-1] == pytest.approx(10.0)
    ratio = volume_ratio(df["volume"], 2)
    assert ratio.iloc[-1] == pytest.approx(3.0 / 2.0)


def test_no_lookahead_in_features():
    df = make_frame(np.cumsum(np.random.default_rng(1).normal(0, 1, 300)) + 500)
    params = {
        "donchian": 20, "range_lookback": 20, "bb_period": 20, "bb_std": 2.0,
        "kc_period": 20, "kc_mult": 1.5, "squeeze_lookback": 6, "atr_period": 14,
        "adx_period": 14, "adx_min": 25, "volume_mult": 1.5, "volume_ma": 20,
        "atr_filter_ratio": 0.5, "trend_ema_fast": 50, "trend_ema_slow": 200,
        "rsi_period": 14, "rsi_long_min": 50, "rsi_short_max": 50,
        "rsi_oversold": 30, "rsi_overbought": 70, "atr_stop_mult": 2.0,
        "tp1_range_mult": 1.5, "tp2_range_mult": 3.0, "time_exit_bars": 10,
    }
    full = compute_features(df, params)
    truncated = compute_features(df.iloc[:250], params)
    row_full = full.iloc[249]
    row_cut = truncated.iloc[249]
    for col in ("rsi", "atr", "adx", "bb_width", "dc_upper", "vol_ratio"):
        assert row_full[col] == pytest.approx(row_cut[col], rel=1e-9), col
