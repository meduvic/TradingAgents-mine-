"""CLI smoke tests — the interface a human actually uses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tflow.cli import main


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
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
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return tmp_path


def test_strategies_lists_all(capsys):
    assert main(["strategies"]) == 0
    out = capsys.readouterr().out
    for name in ("breakout", "trend", "meanrev"):
        assert name in out


def test_doctor_runs(capsys, workspace):
    code = main(["doctor"])
    out = capsys.readouterr().out
    assert "risk per trade" in out
    assert code == 0


def test_backtest_writes_report(capsys, workspace):
    assert main(["backtest", "--source", "synthetic", "--strategy", "breakout", "--bars", "1200"]) == 0
    reports = list(workspace.glob("reports/**/report.html"))
    assert reports
    summary = json.loads(next(workspace.glob("reports/**/summary.json")).read_text())
    assert summary["metrics"]["num_trades"] >= 0
    assert summary["scorecard"]["total"] == 6


def test_backtest_all_strategies(capsys, workspace):
    assert main(["backtest", "--source", "synthetic", "--bars", "1200"]) == 0
    out = capsys.readouterr().out
    for name in ("breakout", "trend", "meanrev"):
        assert f"=== {name} ===" in out


def test_fetch_roundtrip(capsys, workspace):
    assert main(["fetch", "--source", "synthetic", "--bars", "500", "--out", "data/x.csv"]) == 0
    assert (workspace / "data" / "x.csv").exists()
    assert main(["backtest", "--source", "csv", "--csv", "data/x.csv", "--strategy", "trend"]) in (0, 1)
    capsys.readouterr()


def test_optimize_and_walkforward_write_json(capsys, workspace):
    code = main([
        "optimize", "--source", "synthetic", "--strategy", "breakout",
        "--max-combos", "3", "--bars", "1200",
    ])
    assert code == 0
    payload = json.loads(next(workspace.glob("reports/optimize-*.json")).read_text())
    assert payload["candidates"]
    assert main([
        "walkforward", "--source", "synthetic", "--strategy", "breakout",
        "--windows", "2", "--max-combos", "2", "--bars", "1500",
    ]) == 0
    assert next(workspace.glob("reports/walkforward-*.json")).exists()
    capsys.readouterr()


def test_validate_quick(capsys, workspace):
    code = main([
        "validate", "--source", "synthetic", "--strategy", "breakout", "--quick", "--bars", "1200",
    ])
    assert code in (0, 2)  # 2 == "needs-work", which is a legitimate verdict
    out = capsys.readouterr().out
    assert "البوابات" in out
    assert next(workspace.glob("reports/validate-*/validation.json")).exists()


def test_paper_runs_and_journals(capsys, workspace):
    assert main(["paper", "--source", "synthetic", "--iterations", "25"]) == 0
    assert (workspace / "state").exists()
    assert list((workspace / "logs").glob("decisions-*.jsonl"))


def test_halt_resume_reset(capsys, workspace):
    assert main(["halt", "--reason", "test"]) == 0
    assert (workspace / "state" / "HALT").exists()
    capsys.readouterr()  # drop the halt message
    assert main(["status"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kill_switch"] is True and payload["trading_now"] is False
    assert main(["resume"]) == 0
    assert not (workspace / "state" / "HALT").exists()
    assert main(["reset-breaker", "--level", "all"]) == 0


def test_checklist_and_journal(capsys, workspace):
    assert main(["checklist"]) == 0
    text = (workspace / "reports" / "checklist.md").read_text(encoding="utf-8")
    assert "قائمة التحقق" in text
    assert main(["journal", "--export-csv"]) == 0
    assert (workspace / "journal" / "experiments.csv").exists()


def test_invalid_source_is_rejected(capsys, workspace):
    with pytest.raises(SystemExit):
        main(["backtest", "--source", "nonsense"])


def test_bad_csv_path_exits_with_message(capsys, workspace):
    code = main(["backtest", "--source", "csv", "--csv", "missing.csv"])
    assert code == 1
    assert "not found" in capsys.readouterr().err


def test_live_requires_confirmation(capsys, workspace):
    assert main(["live", "--symbol", "BTC/USDT"]) == 1
    assert "i-understand-live-trading" in capsys.readouterr().err


def test_portfolio_command_reports_the_shared_budget(workspace, capsys):
    code = main(["portfolio", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["max_total_risk"] == pytest.approx(0.05)
    assert payload["total_open_risk"] == 0.0
    assert payload["remaining_budget"] == pytest.approx(0.05)


def test_portfolio_strict_fails_when_the_cap_is_breached(workspace, capsys):
    from datetime import datetime, timezone

    path = workspace / "state" / "portfolio.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "bots": {
                    "greedy": {
                        "equity": 10_000,
                        "open_risk": 900.0,  # 9% — over the 5% ceiling
                        "in_position": True,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                }
            }
        )
    )
    assert main(["portfolio", "--strict"]) == 1
