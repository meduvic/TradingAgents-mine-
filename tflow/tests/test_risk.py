from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from tflow.config import BreakerConfig, ConfigError, RiskConfig
from tflow.risk import (
    CircuitBreakers,
    apply_hard_stop,
    halt,
    is_halted,
    resume,
    size_position,
    target_prices,
)


# --------------------------------------------------------------------------- #
# sizing
# --------------------------------------------------------------------------- #


def test_sizing_matches_the_formula():
    cfg = RiskConfig(risk_per_trade=0.01, max_leverage=5, hard_stop_pct=0.2, max_notional=1e9)
    s = size_position(equity=10_000, entry=100, stop=98, side="long", cfg=cfg)
    assert s.ok
    # risk 100 USDT over a 2 USDT stop distance -> 50 units
    assert s.qty == pytest.approx(50)
    assert s.notional == pytest.approx(5_000)
    assert s.risk_amount == pytest.approx(100)


def test_hard_stop_caps_the_risk():
    cfg = RiskConfig(risk_per_trade=0.01, max_leverage=5, hard_stop_pct=0.05, max_notional=1e9)
    # 20 % away stop is replaced by a 5 % hard stop
    s = size_position(equity=10_000, entry=100, stop=80, side="long", cfg=cfg)
    assert s.stop == pytest.approx(95.0)
    assert s.risk_amount == pytest.approx(100)
    assert s.qty == pytest.approx(20.0)


def test_leverage_cap_and_min_notional():
    cfg = RiskConfig(risk_per_trade=0.01, max_leverage=1, hard_stop_pct=0.05, max_notional=1e9)
    s = size_position(equity=1_000, entry=100, stop=99.99, side="long", cfg=cfg)
    assert s.notional <= 1_000 * 1.0000001
    assert s.capped_by

    tiny = RiskConfig(risk_per_trade=0.0001, max_leverage=1, hard_stop_pct=0.05, min_notional=100, max_notional=1e9)
    s2 = size_position(equity=100, entry=100, stop=99, side="long", cfg=tiny)
    assert not s2.ok and "minimum notional" in s2.reject_reason


def test_short_side_and_risk_multiplier():
    cfg = RiskConfig(risk_per_trade=0.01, max_leverage=5, hard_stop_pct=0.2, max_notional=1e9)
    full = size_position(equity=10_000, entry=100, stop=102, side="short", cfg=cfg)
    half = size_position(equity=10_000, entry=100, stop=102, side="short", cfg=cfg, risk_multiplier=0.5)
    assert full.qty == pytest.approx(50)
    assert half.qty == pytest.approx(25)
    assert apply_hard_stop("short", 100, 130, 0.05) == pytest.approx(105)


def test_zero_or_negative_equity_is_rejected():
    cfg = RiskConfig()
    assert not size_position(equity=0, entry=100, stop=99, side="long", cfg=cfg).ok
    assert not size_position(equity=1000, entry=100, stop=100, side="long", cfg=cfg).ok


def test_target_prices_are_symmetric():
    targets = target_prices("long", 100, 4, {"tp1_range_mult": 1.5, "tp2_range_mult": 3.0})
    assert [t["price"] for t in targets] == [106.0, 112.0]
    shorts = target_prices("short", 100, 4, {"tp1_range_mult": 1.5, "tp2_range_mult": 3.0})
    assert [t["price"] for t in shorts] == [94.0, 88.0]
    assert sum(t["fraction"] for t in targets) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# circuit breakers
# --------------------------------------------------------------------------- #


def test_daily_breaker_trips_and_halts_until_tomorrow(tmp_path):
    path = tmp_path / "breakers.json"
    cb = CircuitBreakers(BreakerConfig(daily=0.03, weekly=0.07, monthly=0.15), path)
    day = datetime(2024, 5, 1, 9, tzinfo=timezone.utc)
    assert cb.observe(day, 10_000) == []
    events = cb.observe(day + timedelta(hours=1), 9_600)  # -4 %
    assert len(events) == 1 and events[0].level == "daily"
    ok, why = cb.can_trade(day + timedelta(hours=2))
    assert not ok and "daily" in why
    # next day the daily halt expires
    ok_next, _ = cb.can_trade(day + timedelta(days=1, hours=1))
    assert ok_next
    # state survives a restart
    restored = CircuitBreakers(BreakerConfig(daily=0.03, weekly=0.07, monthly=0.15), path)
    assert restored.events and restored.events[0]["level"] == "daily"


def test_weekly_breaker_holds_until_monday():
    cb = CircuitBreakers(BreakerConfig(daily=0.03, weekly=0.07, monthly=0.15))
    start = datetime(2024, 5, 1, 0, tzinfo=timezone.utc)  # Wednesday
    cb.observe(start, 10_000)
    events = cb.observe(start + timedelta(days=1), 9_200)  # -8 %
    assert events[0].level == "weekly"
    halted = pd.Timestamp(cb.state["halt_until"])
    assert halted.weekday() == 0  # Monday
    assert not cb.can_trade(start + timedelta(days=1))[0]
    assert cb.can_trade(start + timedelta(days=6))[0]


def test_monthly_breaker_requires_manual_reset(tmp_path):
    path = tmp_path / "b.json"
    cb = CircuitBreakers(BreakerConfig(daily=0.03, weekly=0.07, monthly=0.15), path)
    start = datetime(2024, 5, 2, 0, tzinfo=timezone.utc)
    cb.observe(start, 10_000)
    events = cb.observe(start + timedelta(hours=3), 8_400)  # -16 %
    assert events[0].level == "monthly"
    assert cb.state["monthly_latched"] is True
    assert not cb.can_trade(start + timedelta(days=40))[0]
    cb.reset("monthly")
    assert cb.can_trade(start + timedelta(days=40))[0]
    assert json.loads(path.read_text())["monthly_latched"] is False


def test_breakers_can_be_disabled():
    cb = CircuitBreakers(BreakerConfig(enabled=False))
    cb.observe(datetime(2024, 5, 1, tzinfo=timezone.utc), 10_000)
    assert cb.observe(datetime(2024, 5, 1, 1, tzinfo=timezone.utc), 1_000) == []
    assert cb.can_trade(datetime(2024, 5, 1, 2, tzinfo=timezone.utc))[0]


def test_daily_trade_counter_rolls_over():
    cb = CircuitBreakers(BreakerConfig())
    t1 = datetime(2024, 5, 1, 10, tzinfo=timezone.utc)
    cb.register_trade(t1)
    cb.register_trade(t1)
    assert cb.trades_today(t1) == 2
    assert cb.trades_today(t1 + timedelta(days=1)) == 0


def test_breaker_config_must_be_ordered():
    with pytest.raises(ConfigError):
        BreakerConfig(daily=0.1, weekly=0.05, monthly=0.2).validate()


def test_kill_switch_files(tmp_path):
    assert not is_halted(tmp_path)
    p = halt(tmp_path, "maintenance")
    assert p.exists() and is_halted(tmp_path)
    assert json.loads(p.read_text())["reason"] == "maintenance"
    assert resume(tmp_path) is True
    assert not is_halted(tmp_path)
    assert resume(tmp_path) is False
