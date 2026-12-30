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


# --------------------------------------------------------------------------- #
# reconciliation + protective-stop watchdog (P0: never trade on a wrong belief)
# --------------------------------------------------------------------------- #
class FakeLiveExecutor:
    """A live executor whose book we can lie to on purpose."""

    dry_run = False

    def __init__(self, positions=None, stop_status="open", fail_stop=False):
        self.positions = dict(positions or {})
        self.stop_status = stop_status
        self.fail_stop = fail_stop
        self.placed_stops: list[tuple[str, float]] = []
        self.orders: list[dict] = []
        self.fills = []

    def market_order(self, symbol, side, qty, *, ref_price, reason="", reduce_only=False, client_id=None):
        from tflow.broker import Fill

        fill = Fill(
            ts="2026-01-01T00:00:00+00:00",
            symbol=symbol,
            side=side,
            qty=float(qty),
            price=float(ref_price),
            fee=0.0,
            reason=reason,
            client_order_id=client_id,
            dry_run=False,
        )
        self.fills.append(fill)
        signed = float(qty) if side == "buy" else -float(qty)
        self.positions[symbol] = self.positions.get(symbol, 0.0) + (signed if not reduce_only else -signed)
        return fill

    def protective_stop(self, symbol, side, qty, stop_price, client_id=None):
        if self.fail_stop:
            raise RuntimeError("exchange rejected the stop")
        self.placed_stops.append((symbol, float(stop_price)))
        return f"stop-{len(self.placed_stops)}"

    def fetch_positions(self):
        return {k: v for k, v in self.positions.items() if abs(v) > 0}

    def fetch_open_orders(self, symbol):
        return []

    def order_status(self, symbol, order_id):
        return self.stop_status

    def cancel_all(self, symbol):
        return None


def _live_bot(tmp_path, cfg, executor):
    cfg.engine.warmup_bars = 60
    df = generate_synthetic(bars=400, timeframe="1h", seed=5)
    feed = ReplayFeed(df, warmup=80)
    bot = TradingBot(
        cfg,
        get_strategy("breakout", cfg.strategy.params),
        feed,
        executor,
        symbol="BTC/USDT",
        root=tmp_path,
        dry_run=False,
    )
    return bot


def test_reconcile_halts_on_a_position_the_bot_never_opened(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 0.5})
    bot = _live_bot(tmp_path, cfg, executor)

    result = bot.reconcile()

    assert result["verdict"] == "halt"
    assert (tmp_path / "state" / "HALT").exists()  # the kill switch is the point
    actions = [d.action for d in bot.decisions]
    assert "halt" in actions


def test_reconcile_clears_a_phantom_local_position(tmp_path, cfg):
    executor = FakeLiveExecutor()
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {"side": "long", "qty": 1.0, "entry": 100.0, "stop": 95.0}

    result = bot.reconcile()

    assert result["verdict"] == "clear-local"
    assert bot.state.position is None
    assert not (tmp_path / "state" / "HALT").exists()


def test_reconcile_adopts_the_exchange_size(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 0.25})
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {"side": "long", "qty": 1.0, "entry": 100.0, "stop": 95.0}

    result = bot.reconcile()

    assert result["verdict"] == "adopt"
    assert bot.state.position["qty"] == pytest.approx(0.25)


def test_reconcile_is_a_noop_when_both_sides_agree(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 1.0})
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {"side": "long", "qty": 1.0, "entry": 100.0, "stop": 95.0}

    assert bot.reconcile()["verdict"] == "ok"
    assert bot.state.position["qty"] == pytest.approx(1.0)


def test_watchdog_replaces_a_stop_that_vanished(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 1.0}, stop_status="canceled")
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {
        "side": "long",
        "qty": 1.0,
        "entry": 100.0,
        "stop": 95.0,
        "stop_order_id": "old-stop",
        "bars_held": 0,
        "realized": 0.0,
    }
    bot.state.equity = 10_000.0

    bot._verify_stop(bot.state.position)

    assert executor.placed_stops == [("BTC/USDT", 95.0)]
    assert bot.state.position["stop_order_id"] == "stop-1"
    assert any(d.action == "repair" for d in bot.decisions)


def test_watchdog_leaves_a_healthy_stop_alone(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 1.0}, stop_status="open")
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {"side": "long", "qty": 1.0, "entry": 100.0, "stop": 95.0, "stop_order_id": "s1"}

    bot._verify_stop(bot.state.position)

    assert executor.placed_stops == []
    assert not any(d.action == "repair" for d in bot.decisions)


def test_watchdog_flattens_when_it_cannot_re_place_the_stop(tmp_path, cfg):
    executor = FakeLiveExecutor(positions={"BTC/USDT": 1.0}, stop_status="canceled", fail_stop=True)
    bot = _live_bot(tmp_path, cfg, executor)
    bot.state.position = {
        "side": "long",
        "qty": 1.0,
        "entry": 100.0,
        "stop": 95.0,
        "stop_order_id": "old-stop",
        "bars_held": 0,
        "realized": 0.0,
    }
    bot.state.equity = 10_000.0

    bot._verify_stop(bot.state.position)

    assert bot.state.position is None  # unprotected position is not allowed to exist
    assert any(f.reason == "no-protective-stop" for f in executor.fills)


def test_dry_run_bot_skips_reconciliation(tmp_path, cfg):
    bot, _, _ = make_bot(tmp_path, cfg)
    assert bot.reconcile()["verdict"] == "ok"


# --------------------------------------------------------------------------- #
# shared portfolio budget (step 24: a portfolio, not several isolated bots)
# --------------------------------------------------------------------------- #
def test_bot_registers_itself_in_the_shared_portfolio(tmp_path, cfg):
    bot, _, _ = make_bot(tmp_path, cfg)
    bot.run(iterations=10)
    payload = json.loads((tmp_path / cfg.portfolio.state_file).read_text())
    assert bot.bot_id in payload["bots"]
    assert payload["bots"][bot.bot_id]["equity"] > 0


def test_entry_is_blocked_when_the_portfolio_budget_is_gone(tmp_path, cfg, monkeypatch):
    bot, _, executor = make_bot(tmp_path, cfg)
    # another bot has already committed the whole 5% budget
    other = {
        "bots": {
            "other-bot": {
                "equity": 10_000,
                "open_risk": 500.0,
                "in_position": True,
                "updated_at": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
            }
        }
    }
    path = tmp_path / cfg.portfolio.state_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(other))

    # force a signal so the only thing that can stop the trade is the budget
    original = bot.strategy.prepare

    def always_long(df):
        out = original(df)
        out["sig_long"] = True
        return out

    monkeypatch.setattr(bot.strategy, "prepare", always_long)
    bot.run(iterations=3)

    blocked = [d for d in bot.decisions if d.action == "blocked"]
    assert blocked, "a new entry must be refused when the 5% ceiling is reached"
    assert "budget" in blocked[0].reason
    assert not [f for f in executor.fills if f.reason != "entry" or True] or bot.state.position is None
