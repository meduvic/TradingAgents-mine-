"""The shared 5 % risk budget must hold across bot processes, not just in theory."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tflow.portfolio import PortfolioConfig, PortfolioGuard


def guard(tmp_path: Path, bot: str = "bot-a", **cfg) -> PortfolioGuard:
    cfg.setdefault("enabled", True)
    cfg.setdefault("max_total_risk", 0.05)
    return PortfolioGuard(PortfolioConfig(**cfg), bot_id=bot, root=tmp_path)


def write_bot(tmp_path: Path, name: str, *, equity: float, risk: float, age_s: float = 0.0):
    path = tmp_path / "state" / "portfolio.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {"bots": {}}
    ts = (datetime.now(timezone.utc) - timedelta(seconds=age_s)).isoformat()
    data.setdefault("bots", {})[name] = {
        "equity": equity,
        "open_risk": risk,
        "in_position": risk > 0,
        "updated_at": ts,
    }
    path.write_text(json.dumps(data))


def test_first_bot_gets_the_full_budget(tmp_path):
    assert guard(tmp_path).risk_multiplier(0.0125) == pytest.approx(1.0)


def test_second_bot_is_scaled_down_when_the_budget_is_tight(tmp_path):
    write_bot(tmp_path, "bot-a", equity=10_000, risk=180.0)  # 1.8% open
    g = guard(tmp_path, "bot-b")
    # 5% - 1.8% = 3.2% left; a 1.25% trade still fits unscaled
    assert g.risk_multiplier(0.0125) == pytest.approx(1.0)
    # but a 4% trade only gets 3.2/4 = 0.8 of its size
    assert g.risk_multiplier(0.04) == pytest.approx(0.8)


def test_budget_exhausted_returns_zero(tmp_path):
    write_bot(tmp_path, "bot-a", equity=10_000, risk=500.0)  # exactly 5%
    assert guard(tmp_path, "bot-b").risk_multiplier(0.0125) == 0.0


def test_over_the_cap_still_returns_zero_not_negative(tmp_path):
    write_bot(tmp_path, "bot-a", equity=10_000, risk=900.0)  # 9% — already broken
    g = guard(tmp_path, "bot-b")
    assert g.risk_multiplier(0.0125) == 0.0
    assert g.remaining_budget() == 0.0
    assert g.total_open_risk() == pytest.approx(0.09)


def test_stale_bots_do_not_eat_the_budget(tmp_path):
    write_bot(tmp_path, "dead-bot", equity=10_000, risk=500.0, age_s=7200)
    g = guard(tmp_path, "bot-b", stale_after_s=900)
    assert g.risk_multiplier(0.0125) == pytest.approx(1.0)
    assert "dead-bot" not in g.snapshot()["bots"]


def test_bot_does_not_scale_against_itself(tmp_path):
    g = guard(tmp_path, "bot-a")
    g.record(equity=10_000, open_risk=400.0, in_position=True)
    # bot-a's own open risk must not block its own next trade forever
    assert g.risk_multiplier(0.0125) == pytest.approx(1.0)


def test_record_round_trip_and_snapshot(tmp_path):
    g = guard(tmp_path, "bot-a")
    g.record(equity=12_345.0, open_risk=120.0, in_position=True, symbol="BTC/USDT", strategy="funding")
    snap = g.snapshot()
    row = snap["bots"]["bot-a"]
    assert row["equity"] == 12_345.0
    assert row["open_risk"] == 120.0
    assert row["strategy"] == "funding"
    assert snap["portfolio_equity"] == 12_345.0
    assert snap["total_open_risk"] == pytest.approx(120 / 12_345)


def test_two_processes_share_one_file(tmp_path):
    a = guard(tmp_path, "bot-a")
    b = guard(tmp_path, "bot-b")
    a.record(equity=10_000, open_risk=500.0)
    b.record(equity=10_000, open_risk=500.0)
    snap = a.snapshot()
    assert set(snap["bots"]) == {"bot-a", "bot-b"}
    # 1,000 of risk on a 20,000 portfolio = exactly the 5% ceiling
    assert snap["total_open_risk"] == pytest.approx(0.05)
    # with the budget fully used, a third bot is refused
    assert guard(tmp_path, "bot-c").risk_multiplier(0.0125) == 0.0


def test_max_bots_is_enforced(tmp_path):
    g = guard(tmp_path, "bot-a", max_bots=1)
    g.record(equity=10_000)
    extra = guard(tmp_path, "bot-b", max_bots=1)
    data = extra.record(equity=10_000)
    assert "bot-b" not in data["bots"]
    assert "max_bots" in data.get("rejected", "")


def test_disabled_guard_never_scales(tmp_path):
    write_bot(tmp_path, "bot-a", equity=10_000, risk=5_000.0)
    assert guard(tmp_path, "bot-b", enabled=False).risk_multiplier(0.0125) == 1.0


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        PortfolioConfig(max_total_risk=0.5).validate()
    with pytest.raises(ValueError):
        PortfolioConfig(max_bots=0).validate()


def test_corrupt_state_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "state" / "portfolio.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    g = guard(tmp_path, "bot-b")
    assert g.risk_multiplier(0.0125) == pytest.approx(1.0)
