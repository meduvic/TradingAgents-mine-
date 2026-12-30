from __future__ import annotations

import json
from pathlib import Path

import pytest

from tflow.broker import PaperExecutor
from tflow.data import generate_synthetic
from tflow.live import ReplayFeed, TradingBot, build_bot
from tflow.risk import halt
from tflow.strategies import get_strategy


def make_bot(tmp_path: Path, cfg, *, seed: int = 5, warmup: int = 60):
    cfg.engine.warmup_bars = warmup
    cfg.data.synthetic_bars = 800
    df = generate_synthetic(bars=900, timeframe="1h", seed=seed)
    feed = ReplayFeed(df, warmup=warmup + 20)
    executor = PaperExecutor(cfg, tmp_path / "state" / "fills.jsonl")
    bot = TradingBot(
        cfg,
        get_strategy("breakout", cfg.strategy.params),
        feed,
        executor,
        symbol="BTC/USDT",
        root=tmp_path,
        dry_run=True,
    )
    return bot, feed, executor


def test_paper_bot_runs_cycles_and_persists_state(tmp_path, cfg):
    bot, feed, executor = make_bot(tmp_path, cfg)
    result = bot.run(iterations=60)
    assert result["cycles"] == 60
    assert bot.state.last_bar_ts is not None
    state_file = tmp_path / "state" / f"live-btcusdt-{cfg.timeframe}.json"
    assert state_file.exists()
    payload = json.loads(state_file.read_text())
    assert payload["symbol"] == "BTC/USDT"
    assert payload["equity"] > 0
    # decision journal exists and every line is valid JSON
    logs = list((tmp_path / "logs").glob("decisions-*.jsonl"))
    assert logs
    for log in logs:
        for line in log.read_text().splitlines():
            assert json.loads(line)["action"]


def test_state_is_resumed_across_restarts(tmp_path, cfg):
    bot, _, _ = make_bot(tmp_path, cfg)
    bot.run(iterations=40)
    last = bot.state.last_bar_ts
    bot2, _, _ = make_bot(tmp_path, cfg)
    assert bot2.state.last_bar_ts == last
    assert bot2.state.equity == pytest.approx(bot.state.equity)


def test_no_duplicate_work_on_the_same_bar(tmp_path, cfg):
    bot, _, _ = make_bot(tmp_path, cfg)
    bot.step()
    first = bot.state.last_bar_ts
    assert bot.step() is None  # same candle -> nothing to do
    assert bot.state.last_bar_ts == first


def test_kill_switch_blocks_trading(tmp_path, cfg):
    bot, feed, executor = make_bot(tmp_path, cfg)
    halt(tmp_path / "state", "test")
    decision = bot.step()
    assert decision is not None and decision.action == "halt"
    assert not executor.fills


def test_paper_executor_applies_slippage_and_fees(cfg):
    cfg.costs.slippage_pct = 0.001
    cfg.costs.fee_pct = 0.002
    ex = PaperExecutor(cfg)
    fill = ex.market_order("BTC/USDT", "buy", 1.0, ref_price=100.0, reason="test")
    assert fill.price == pytest.approx(100.1)
    assert fill.fee == pytest.approx(100.1 * 0.002)
    sell = ex.market_order("BTC/USDT", "sell", 1.0, ref_price=100.0, reduce_only=True)
    assert sell.price == pytest.approx(99.9)
    assert sell.reason == "reduce"


def test_live_requires_explicit_opt_in(cfg, tmp_path):
    strategy = get_strategy("breakout")
    with pytest.raises(RuntimeError):
        build_bot(cfg, strategy, symbol="BTC/USDT", source="synthetic", root=tmp_path, dry_run=False)
    # live without an exchange session is impossible
    with pytest.raises(RuntimeError):
        build_bot(
            cfg, strategy, symbol="BTC/USDT", source="synthetic", root=tmp_path,
            dry_run=False, allow_live=True,
        )


def test_replay_feed_stops_at_the_end():
    df = generate_synthetic(bars=100, timeframe="1h", seed=2)
    feed = ReplayFeed(df, warmup=90)
    steps = 0
    while feed.advance():
        steps += 1
    assert feed.exhausted
    assert steps <= 10


def test_breakers_are_persisted_between_runs(tmp_path, cfg):
    bot, _, _ = make_bot(tmp_path, cfg)
    bot.breakers.cfg.enabled = True  # the shared fixture disables breakers for speed
    bot.breakers.observe(bot.feed.clock, bot.state.equity)
    bot.breakers.save()
    assert (tmp_path / "state" / "breakers.json").exists()
    payload = json.loads((tmp_path / "state" / "breakers.json").read_text())
    assert payload["day_start_equity"] > 0


def test_live_targets_mirror_the_backtest_geometry():
    """Live must use the same take-profit rule as the backtest, or a validated
    Sharpe is fiction."""
    from tflow.live import plan_targets
    from tests.helpers import ScriptedStrategy

    class RTargets(ScriptedStrategy):
        target_r = (2.0, 3.0)

    class RangeTargets(ScriptedStrategy):
        target_r = None

    class NoTargets(ScriptedStrategy):
        target_r: tuple[float, ...] = ()

    # R-based: entry 100, stop 98 -> 1R = 2 -> targets 104 (half) and 106 (rest)
    levels = plan_targets(100.0, 98.0, "long", RTargets(), tp1_fraction=0.5)
    assert [t["label"] for t in levels] == ["tp1", "tp2"]
    assert levels[0]["price"] == pytest.approx(104.0)
    assert levels[1]["price"] == pytest.approx(106.0)
    assert levels[0]["fraction"] == pytest.approx(0.5)
    assert sum(t["fraction"] for t in levels) == pytest.approx(1.0)

    # shorts mirror the sign
    short_levels = plan_targets(100.0, 102.0, "short", RTargets(), tp1_fraction=0.5)
    assert short_levels[0]["price"] == pytest.approx(96.0)

    # no fixed target at all
    assert plan_targets(100.0, 98.0, "long", NoTargets(), 0.5) == []

    # range-based fallback uses the strategy parameters
    range_levels = plan_targets(100.0, 98.0, "long", RangeTargets(), 0.5, width=4.0)
    assert range_levels[0]["price"] == pytest.approx(100.0 + 4.0 * 1.5)
    assert range_levels[1]["price"] == pytest.approx(100.0 + 4.0 * 3.0)
