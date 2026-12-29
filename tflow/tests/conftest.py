"""Fixtures shared by the test-suite."""

from __future__ import annotations

import pandas as pd
import pytest

from tflow.config import Config
from tflow.data import generate_synthetic


@pytest.fixture()
def cfg() -> Config:
    """Small, fast, deterministic config with breakers off by default."""
    config = Config()
    config.risk.start_equity = 10_000.0
    config.risk.risk_per_trade = 0.01
    config.costs.fee_pct = 0.001
    config.costs.slippage_pct = 0.0
    config.engine.warmup_bars = 30
    config.circuit_breakers.enabled = False
    return config


@pytest.fixture()
def bars() -> pd.DataFrame:
    return generate_synthetic(bars=400, timeframe="1h", seed=7)
