"""The reconciliation report: does the bot behave like the backtest said it would?"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tflow.broker import PaperExecutor
from tflow.data import generate_synthetic
from tflow.drift import (
    measure_activity,
    measure_drift,
    measure_execution,
    render_markdown,
)
from tflow.live import ReplayFeed, TradingBot
from tests.helpers import ScriptedStrategy


# --------------------------------------------------------------------------- #
# the bug this report was built to catch
# --------------------------------------------------------------------------- #


def test_paper_executor_accepts_the_live_stop_signature(cfg):
    """Paper mode must accept client_id, or every entry closes instantly."""
    executor = PaperExecutor(cfg, None)
    assert executor.protective_stop("BTC/USDT", "long", 1.0, 95.0, client_id="abc") is None


def test_paper_bot_keeps_the_position_it_opens(tmp_path, cfg):
    """Regression: a keyword mismatch made paper entries close as 'no-protective-stop'."""
    cfg.engine.warmup_bars = 120
    cfg.costs.slippage_pct = 0.0005  # the conftest fixture trades frictionless
    frame = generate_synthetic(bars=400, timeframe="1h", seed=11)
    strategy = ScriptedStrategy(
        long_at=(130,),
        stop_distance=50.0,
        time_exit=60,
    )
    strategy.params.update({"trend_ema_fast": 9, "trend_ema_slow": 21, "adx_min": 20})
    executor = PaperExecutor(cfg, tmp_path / "state" / "paper-fills.jsonl")
    bot = TradingBot(
        cfg,
        strategy,
        ReplayFeed(frame, warmup=125),
        executor,
        symbol="BTC/USDT",
        root=tmp_path,
        dry_run=True,
    )
    bot.run(iterations=150)

    fills = [json.loads(line) for line in (tmp_path / "state" / "paper-fills.jsonl").read_text().splitlines()]
    reasons = {fill["reason"] for fill in fills}
    assert "no-protective-stop" not in reasons, "paper entry was killed by a failed stop call"
    decisions = [
        json.loads(line)
        for path in (tmp_path / "logs").glob("decisions-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert any(d["action"] == "entry" for d in decisions)
    exits = [d for d in decisions if d["action"] == "exit"]
    assert exits, "a closed position must leave an exit decision for the drift report"
    assert all(d["reason"] != "no-protective-stop" for d in exits)
    assert bot.state.trades == 1
    assert all(fill["ref_price"] for fill in fills), "fills must record the price they decided at"


# --------------------------------------------------------------------------- #
# the measurements
# --------------------------------------------------------------------------- #


def test_measure_execution_reads_slippage_and_fees():
    fills = [
        {"price": 100.5, "ref_price": 100.0, "qty": 1.0, "fee": 0.06},
        {"price": 200.4, "ref_price": 200.0, "qty": 0.5, "fee": 0.06},
    ]
    out = measure_execution(fills)
    assert out["fills"] == 2
    assert out["slippage_pct"] == pytest.approx(0.35, abs=0.01)  # (0.5% + 0.2%) / 2
    assert out["fee_pct"] == pytest.approx(0.06, abs=0.01)


def test_measure_activity_pairs_entries_with_exits(cfg):
    decisions = [
        {"ts": "2024-01-01T00:00:00+00:00", "action": "entry"},
        {"ts": "2024-01-03T00:00:00+00:00", "action": "exit"},
        {"ts": "2024-01-05T00:00:00+00:00", "action": "entry"},
        {"ts": "2024-01-06T00:00:00+00:00", "action": "exit"},
    ]
    out = measure_activity(decisions, cfg)
    assert out["entries"] == 2
    assert out["avg_holding_days"] == pytest.approx(1.5)  # (2 + 1) / 2
    assert out["trades_per_day"] == pytest.approx(2 / 5)


# --------------------------------------------------------------------------- #
# the verdict
# --------------------------------------------------------------------------- #


def _write_run(root: Path, *, slippage: float, trades: int, wins: int, cfg) -> None:
    """A fake paper run that agrees with config.costs on fees but may drift on slippage."""
    (root / "state").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    fills, decisions = [], []
    for i in range(trades):
        ts = f"2024-{1 + i // 20:02d}-{1 + i % 20:02d}T00:00:00+00:00"
        fills.append({
            "ts": ts, "price": 100.0 * (1 + slippage), "ref_price": 100.0,
            "qty": 1.0, "fee": 0.06, "side": "buy", "symbol": "BTC/USDT", "reason": "entry",
        })
        decisions.append({"ts": ts, "action": "entry", "symbol": "BTC/USDT"})
        exit_ts = f"2024-{1 + i // 20:02d}-{2 + i % 20:02d}T00:00:00+00:00"
        decisions.append({"ts": exit_ts, "action": "exit", "symbol": "BTC/USDT"})
    (root / "state" / "paper-fills.jsonl").write_text(
        "\n".join(json.dumps(f) for f in fills) + "\n"
    )
    (root / "logs" / "decisions-2024-01-01.jsonl").write_text(
        "\n".join(json.dumps(d) for d in decisions) + "\n"
    )
    (root / "state" / "live-btcusdt-1h.json").write_text(
        json.dumps({"symbol": "BTC/USDT", "trades": trades, "wins": wins, "equity": 10_000.0})
    )
    reports = root / "reports" / "backtest-breakout-BTCUSDT"
    reports.mkdir(parents=True)
    span = pd.date_range("2024-01-01", periods=trades, freq="2D", tz="UTC")
    pd.DataFrame({
        "side": ["long"] * trades,
        "entry_ts": span,
        "exit_ts": span + pd.Timedelta(days=1),
        "entry": 100.0,
        "exit": 101.0,
        "pnl": [10.0 if i % 2 == 0 else -5.0 for i in range(trades)],
        "bars_held": [24] * trades,
    }).to_csv(reports / "trades.csv", index=False)


def test_drift_passes_when_the_run_matches_the_model(tmp_path, cfg):
    cfg.costs.slippage_pct = 0.0005
    _write_run(tmp_path, slippage=float(cfg.costs.slippage_pct), trades=40, wins=20, cfg=cfg)
    report = measure_drift(cfg, root=tmp_path, strategy="breakout", symbol="BTC/USDT")
    assert report.verdict == "in-line", report.summary()
    names = {c.name: c for c in report.checks}
    assert names["slippage"].ok is True
    assert names["fee"].ok is True
    assert names["frequency"].ok is True
    assert "معرّضة" not in render_markdown(report)


def test_drift_flags_slippage_five_times_the_assumption(tmp_path, cfg):
    cfg.costs.slippage_pct = 0.0005
    _write_run(tmp_path, slippage=5 * float(cfg.costs.slippage_pct), trades=40, wins=20, cfg=cfg)
    report = measure_drift(cfg, root=tmp_path, strategy="breakout", symbol="BTC/USDT")
    assert report.verdict == "drifting"
    assert {c.name for c in report.checks if c.ok is False} == {"slippage"}
    assert "slippage" in report.summary()


def test_small_sample_is_not_called_drift(tmp_path, cfg):
    """16 live trades cannot contradict a 47 % backtest win rate on their own."""
    cfg.costs.slippage_pct = 0.0005
    _write_run(tmp_path, slippage=float(cfg.costs.slippage_pct), trades=16, wins=11, cfg=cfg)
    report = measure_drift(cfg, root=tmp_path, strategy="breakout", symbol="BTC/USDT")
    win = next(c for c in report.checks if c.name == "win_rate")
    assert win.ok is None
    assert "ضجيج" in win.note


def test_empty_directory_reports_no_data_not_a_pass(tmp_path, cfg):
    report = measure_drift(cfg, root=tmp_path, strategy="breakout", symbol="BTC/USDT")
    assert report.verdict == "no-data"
    assert all(c.ok is None for c in report.checks)
    assert "لا بيانات" in render_markdown(report)
