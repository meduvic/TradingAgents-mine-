from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tflow.broker import PaperExecutor
from tflow.config import ConfigError, ScalingConfig
from tflow.data import generate_synthetic
from tflow.live import ReplayFeed, TradingBot
from tflow.scaling import KEYS, ScalingError, ScalingLadder, latest_gates
from tflow.strategies import get_strategy


def make_ladder(tmp_path: Path, *, cfg=None, symbol: str = "BTC/USDT") -> ScalingLadder:
    return ScalingLadder(
        cfg or ScalingConfig(),
        "btcusdt-1h-breakout",
        root=tmp_path,
        strategy="breakout",
        symbol=symbol,
        state_path=tmp_path / "state" / "live-btcusdt-1h.json",
        reports_dir=tmp_path / "reports",
    )


def write_validation(tmp_path: Path, passed: int = 5, total: int = 5, name: str = "validate-breakout-BTCUSDT") -> Path:
    out = tmp_path / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "passed": passed,
        "total": total,
        "verdict": "production-candidate" if passed == total else "needs-work",
    }
    (out / "validation.json").write_text(json.dumps(payload), encoding="utf-8")
    return out / "validation.json"


def backdate(tmp_path: Path, days: float) -> None:
    path = tmp_path / "state" / "scaling.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for bot in data["bots"].values():
        bot["since"] = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    path.write_text(json.dumps(data), encoding="utf-8")


def write_state(tmp_path: Path, equity: float) -> None:
    path = tmp_path / "state" / "live-btcusdt-1h.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"symbol": "BTC/USDT", "equity": equity}), encoding="utf-8")


# --------------------------------------------------------------------------- #
# unmanaged = unrestricted, managed = enforced
# --------------------------------------------------------------------------- #


def test_unmanaged_ladder_leaves_risk_untouched(tmp_path):
    ladder = make_ladder(tmp_path)
    assert ladder.multiplier() == 1.0
    status = ladder.status()
    assert status["managed"] is False
    assert "init" in " ".join(status["blockers"])


def test_init_switches_the_bot_off_until_evidence(tmp_path):
    ladder = make_ladder(tmp_path)
    ladder.init()
    assert ladder.multiplier() == 0.0  # research rung: no real capital, not "a little"
    status = ladder.status()
    assert status["managed"] is True and status["stage"] == "research"
    assert status["next"] == "validated"


def test_init_refuses_a_second_time(tmp_path):
    ladder = make_ladder(tmp_path)
    ladder.init()
    with pytest.raises(ScalingError):
        ladder.init("paper")


def test_init_rejects_unknown_stage(tmp_path):
    with pytest.raises(ScalingError):
        make_ladder(tmp_path).init("yolo")


def test_promotion_without_gates_is_refused(tmp_path):
    ladder = make_ladder(tmp_path)
    ladder.init()
    with pytest.raises(ScalingError) as exc:
        ladder.promote("looks good")
    assert "البوابات" in str(exc.value)


def test_gates_come_from_the_matching_symbol_only(tmp_path):
    write_validation(tmp_path, 5, 5, name="validate-breakout-ETHUSDT")
    gates = latest_gates(tmp_path / "reports", "breakout", "BTC/USDT")
    assert gates.ok is False  # an ETH report says nothing about a BTC bot


def test_full_climb_and_multipliers(tmp_path):
    write_validation(tmp_path, 5, 5)
    write_state(tmp_path, 10_000)
    ladder = make_ladder(tmp_path)

    ladder.init()
    ladder.promote("اجتزنا البوابات")
    assert ladder.status()["stage"] == "validated"
    assert ladder.multiplier() == 0.0

    ladder.promote("ابدأ الورقي")
    assert ladder.status()["stage"] == "paper"
    assert ladder.multiplier() == 0.0

    # thirty days on paper, then money — but only with an explicit confirmation
    backdate(tmp_path, 31)
    with pytest.raises(ScalingError, match="مالاً حقيقياً"):
        ladder.promote("جاهز")
    status = ladder.promote("جاهز", confirm=True)
    assert status["stage"] == "micro"
    assert ladder.multiplier() == pytest.approx(0.01)

    # ramp needs a measured positive return for the stage
    backdate(tmp_path, 31)
    write_state(tmp_path, 9_500)  # lost 5 %
    with pytest.raises(ScalingError, match="عائد المرحلة"):
        ladder.promote("تصعيد", confirm=True)
    write_state(tmp_path, 10_400)  # made 4 %
    status = ladder.promote("تصعيد", confirm=True)
    assert status["stage"] == "ramp" and status["ramp_step"] == 1
    assert ladder.multiplier() == pytest.approx(0.01 * 1.25)


def test_paper_rung_waits_for_the_full_month(tmp_path):
    write_validation(tmp_path, 5, 5)
    ladder = make_ladder(tmp_path)
    ladder.init()
    ladder.promote("validated")
    ladder.promote("paper")
    with pytest.raises(ScalingError, match="أيام المرحلة"):
        ladder.promote("money", confirm=True)


def test_ramp_multiplier_is_capped_at_one(tmp_path):
    cfg = ScalingConfig()
    ladder = make_ladder(tmp_path, cfg=cfg)
    ladder.init("ramp")
    state = ladder.load()
    state.ramp_step = 40
    ladder.save(state)
    assert ladder.multiplier() == 1.0


def test_demote_resets_to_research(tmp_path):
    write_validation(tmp_path, 5, 5)
    ladder = make_ladder(tmp_path)
    ladder.init()
    ladder.promote("ok")
    status = ladder.demote("انفجار في السوق", to="research")
    assert status["stage"] == "research"
    assert ladder.multiplier() == 0.0
    assert any(h["action"] == "demote" for h in status["history"])


def test_override_return_is_recorded_and_used(tmp_path):
    write_validation(tmp_path, 5, 5)
    ladder = make_ladder(tmp_path)
    ladder.init()
    ladder.promote("ok")
    ladder.promote("paper")
    backdate(tmp_path, 31)
    ladder.promote("micro", confirm=True)
    backdate(tmp_path, 31)
    status = ladder.promote("ramp", confirm=True, return_pct=2.5)
    assert status["stage"] == "ramp"
    assert status["history"][-1]["return_pct"] == 2.5


def test_config_guards_small_money(tmp_path):
    with pytest.raises(ConfigError):
        ScalingConfig(micro_multiplier=0.5).validate()
    with pytest.raises(ConfigError):
        ScalingConfig(ramp_factor=1.0).validate()
    assert KEYS[0] == "research" and KEYS[-1] == "ramp"


def test_live_refuses_orders_on_the_research_rung(tmp_path, cfg):
    cfg.engine.warmup_bars = 60
    ladder = make_ladder(tmp_path)
    ladder.init()  # research: multiplier 0

    df = generate_synthetic(bars=900, timeframe="1h", seed=5)
    feed = ReplayFeed(df, warmup=80)
    executor = PaperExecutor(cfg, tmp_path / "state" / "fills.jsonl")
    bot = TradingBot(
        cfg, get_strategy("breakout", cfg.strategy.params), feed, executor,
        symbol="BTC/USDT", root=tmp_path, dry_run=True,
    )
    result = bot.run(iterations=80)
    assert result["cycles"] == 80
    assert executor.fills == []
    blocked = [d for d in bot.decisions if d.action == "blocked" and "ladder" in d.reason]
    assert blocked, "a bot on the research rung must say why it is not trading"
