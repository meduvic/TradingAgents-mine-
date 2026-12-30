"""The dashboard is read-only, dependency-free and must survive empty data dirs."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from tflow.config import Config
from tflow.dashboard import (
    make_server,
    render_equity,
    render_logs,
    render_reports,
    render_status,
    snapshot,
)


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    cfg = Config()
    (tmp_path / cfg.live.state_dir).mkdir()
    (tmp_path / cfg.live.log_dir).mkdir()
    (tmp_path / "reports").mkdir()
    return tmp_path


@pytest.fixture()
def server(root: Path):
    srv = make_server(Config(), root, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def get(server, path: str) -> tuple[int, str, str]:
    host, port = server.server_address[:2]
    try:
        with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read().decode("utf-8")


# --------------------------------------------------------------------------- #
# data collection tolerates empty runtime dirs
# --------------------------------------------------------------------------- #
def test_snapshot_survives_empty_workspace(root):
    snap = snapshot(Config(), root)
    assert snap.latest_report is None
    assert snap.equity == {}
    assert snap.positions == []
    assert snap.decisions == []
    assert snap.halted is False


def test_snapshot_reads_equity_logs_and_state(root):
    report = root / "reports" / "backtest-demo"
    report.mkdir()
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
            "equity": [100, 101, 99, 105, 110],
            "benchmark": [100, 100, 100, 100, 100],
        }
    ).to_csv(report / "equity.csv", index=False)
    (report / "summary.json").write_text(
        json.dumps({"metrics": {"total_return_pct": 10.0, "sharpe": 1.2, "num_trades": 3}}),
        encoding="utf-8",
    )
    log = root / "logs" / "decisions-2024-01-01.jsonl"
    log.write_text(
        "\n".join(
            json.dumps({"ts": f"2024-01-01T0{i}:00:00Z", "event": "entry" if i % 2 else "exit", "symbol": "BTC/USDT"})
            for i in range(4)
        ),
        encoding="utf-8",
    )
    (root / "state" / "HALT").write_text("halt", encoding="utf-8")
    (root / "state" / "live-BTCUSDT-1h.json").write_text(
        json.dumps({"symbol": "BTC/USDT", "timeframe": "1h", "position": {"side": "long", "entry": 100.0, "stop": 95.0, "qty": 1.0, "bars_held": 2}}),
        encoding="utf-8",
    )

    snap = snapshot(Config(), root)
    assert snap.halted is True
    assert snap.latest_report == "backtest-demo"
    assert snap.metrics["sharpe"] == 1.2
    assert len(snap.equity["equity"]) == 5
    assert snap.positions[0]["side"] == "long"
    assert {d["event"] for d in snap.decisions} == {"entry", "exit"}
    # newest first
    assert snap.decisions[0]["ts"].endswith("03:00:00Z")


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def test_pages_render_without_any_external_asset(root):
    snap = snapshot(Config(), root)
    for render in (render_status, render_equity, render_logs, render_reports):
        page = render(snap)
        assert page.startswith("<!doctype html>")
        assert 'dir="rtl"' in page
        assert "http://" not in page and "https://" not in page  # no CDN, no fonts
        assert "<script" not in page  # works with scripts blocked


def test_status_shows_dry_run_and_kill_switch(root):
    (root / "state" / "HALT").write_text("halt", encoding="utf-8")
    page = render_status(snapshot(Config(), root))
    assert "DRY_RUN" in page
    assert "state/HALT" in page


def test_equity_curve_is_inline_svg(root):
    report = root / "reports" / "bt"
    report.mkdir()
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="h", tz="UTC"),
            "equity": [100 + i for i in range(50)],
        }
    ).to_csv(report / "equity.csv", index=False)
    page = render_equity(snapshot(Config(), root))
    assert "<svg" in page and "<polyline" in page
    assert "<script" not in page


# --------------------------------------------------------------------------- #
# HTTP surface
# --------------------------------------------------------------------------- #
def test_routes_and_json_api(server):
    for path in ("/", "/equity", "/logs", "/reports"):
        status, ctype, body = get(server, path)
        assert status == 200
        assert "text/html" in ctype
        assert "tflow" in body

    status, ctype, body = get(server, "/api/status")
    assert status == 200 and "application/json" in ctype
    payload = json.loads(body)
    for key in ("dry_run", "strategy", "symbols", "halted", "metrics", "reports"):
        assert key in payload

    status, _, body = get(server, "/healthz")
    assert status == 200 and body == "ok"


def test_unknown_route_and_traversal_are_refused(server):
    assert get(server, "/nope")[0] == 404
    assert get(server, "/report/../../etc/passwd")[0] == 404
    assert get(server, "/report/does-not-exist")[0] == 404


def test_report_html_is_served(root):
    report = root / "reports" / "backtest-demo"
    report.mkdir()
    (report / "equity.csv").write_text("timestamp,equity\n2024-01-01T00:00:00Z,1\n", encoding="utf-8")
    (report / "report.html").write_text("<!doctype html><title>demo</title>", encoding="utf-8")
    srv = make_server(Config(), root, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = get(srv, "/report/backtest-demo")
        assert status == 200 and "demo" in body
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_server_binds_all_interfaces_by_default():
    srv = make_server(Config(), ".", port=0)
    try:
        assert srv.server_address[0] == "0.0.0.0"
    finally:
        srv.server_close()


def test_status_page_shows_the_scaling_ladder(root: Path):
    from tflow.scaling import ScalingConfig, ScalingLadder

    cfg = Config()
    slug = cfg.symbols[0].replace("/", "").lower()
    ScalingLadder(
        ScalingConfig(), f"{slug}-{cfg.timeframe}-{cfg.strategy.name}",
        root=root, strategy=cfg.strategy.name, reports_dir=root / "reports",
    ).init()
    snap = snapshot(cfg, root)
    assert snap.ladder["stage"] == "research"
    page = render_status(snap)
    assert "سلّم التوسّع" in page and "research" in page
