"""Fixtures shared by the test-suite."""

from __future__ import annotations

import pandas as pd
import pytest

import yaml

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


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    """An isolated working directory with a minimal config.yaml (CLI tests)."""
    from pathlib import Path

    root = Path(tmp_path)
    monkeypatch.chdir(root)
    config = {
        "symbols": ["BTC/USDT"],
        "timeframe": "1h",
        "risk": {"start_equity": 10000, "risk_per_trade": 0.01},
        "data": {"synthetic_bars": 1200, "synthetic_seed": 5},
        "engine": {"warmup_bars": 120},
        "circuit_breakers": {"enabled": False},
        "live": {"state_dir": "state", "log_dir": "logs", "dry_run": True},
        "alerts": {"enabled": False},
        "validation": {"permutation_runs": 3, "walk_forward_windows": 2},
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root
