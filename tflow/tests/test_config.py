from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tflow.config import Config, ConfigError, DEFAULT_PARAMS, load_config
from tflow.strategies import get_strategy


def test_defaults_are_safe():
    cfg = Config()
    cfg.validate()
    assert cfg.live.dry_run is True
    assert cfg.risk.risk_per_trade <= 0.015
    assert cfg.circuit_breakers.daily == 0.03
    assert cfg.engine.allow_short is True
    assert cfg.strategy.name in {"breakout", "trend", "meanrev"}


def test_unknown_top_level_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown top-level"):
        Config.from_mapping({"symbols": ["BTC/USDT"], "nonsense": 1})


def test_unknown_section_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        Config.from_mapping({"risk": {"risk_per_trade": 0.01, "magic": True}})


def test_unknown_strategy_param_is_rejected():
    with pytest.raises(ConfigError, match="unknown strategy param"):
        Config.from_mapping({"strategy": {"name": "breakout", "params": {"nope": 1}}})


def test_risk_above_the_catalog_limit_is_refused():
    with pytest.raises(ConfigError):
        Config.from_mapping({"risk": {"risk_per_trade": 0.05}})
    with pytest.raises(ConfigError):
        Config.from_mapping({"risk": {"risk_per_trade": 0.015, "max_open_positions": 5}})


def test_breaker_ordering_is_enforced():
    with pytest.raises(ConfigError):
        Config.from_mapping({"circuit_breakers": {"daily": 0.10, "weekly": 0.07, "monthly": 0.15}})


def test_strategy_params_merge_with_defaults():
    cfg = Config.from_mapping({"strategy": {"name": "trend", "params": {"donchian": 30}}})
    assert cfg.strategy.params["donchian"] == 30
    assert cfg.strategy.params["atr_period"] == DEFAULT_PARAMS["atr_period"]


def test_yaml_roundtrip(tmp_path: Path):
    raw = {
        "symbols": ["ETH/USDT"],
        "timeframe": "4h",
        "higher_timeframe": "1d",
        "risk": {"start_equity": 5000, "risk_per_trade": 0.01},
        "strategy": {"name": "trend"},
        "live": {"dry_run": True, "poll_seconds": 5},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.symbols == ["ETH/USDT"]
    assert cfg.timeframe == "4h"
    assert cfg.risk.start_equity == 5000
    assert cfg.live.poll_seconds == 5
    assert cfg.path == path


def test_missing_config_falls_back_to_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config.load()
    assert cfg.symbols == ["BTC/USDT"]


def test_missing_explicit_config_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_overrides_keep_everything_else(tmp_path: Path):
    cfg = Config()
    clone = cfg.with_overrides(symbols=["SOL/USDT"], timeframe="15m")
    assert clone.symbols == ["SOL/USDT"]
    assert clone.timeframe == "15m"
    assert clone.risk.risk_per_trade == cfg.risk.risk_per_trade
    with pytest.raises(ConfigError):
        Config.from_mapping({"symbols": []})


def test_config_to_dict_is_json_safe():
    import json

    payload = json.dumps(Config().to_dict())
    assert "risk" in payload


def test_example_config_file_is_valid():
    example = Path(__file__).resolve().parents[1] / "config.example.yaml"
    if not example.exists():
        pytest.skip("config.example.yaml not present")
    cfg = load_config(example)
    assert cfg.symbols
    assert get_strategy(cfg.strategy.name, cfg.strategy.params)
