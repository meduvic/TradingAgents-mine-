"""Outside-the-bot plumbing: failure alerts and the Notion research DB."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from tflow.alerts import Notifier
from tflow.cli import main
from tflow.journal import Journal, JournalEntry


def entry(**kw) -> JournalEntry:
    base = dict(
        strategy="breakout",
        symbol="BTC/USDT",
        timeframe="4h",
        stage="validate",
        metrics={"total_return_pct": 9.84, "sharpe": 0.38, "num_trades": 58, "max_drawdown_pct": 7.0},
        verdict="needs-work",
        source="csv:BTCUSDT_1h.csv",
        notes="gates 4/5",
    )
    base.update(kw)
    return JournalEntry(**base)


# --------------------------------------------------------------------------- #
# Notion mapping
# --------------------------------------------------------------------------- #
def test_notion_payload_matches_the_documented_schema(tmp_path):
    journal = Journal(tmp_path)
    record = journal.add(entry())
    payload = journal.notion_payload(record, "db-123")

    assert payload["parent"]["database_id"] == "db-123"
    props = payload["properties"]
    assert props["Name"]["title"][0]["text"]["content"] == "breakout · BTC/USDT · validate"
    assert props["Stage"]["select"]["name"] == "validate"
    assert props["Sharpe"]["number"] == pytest.approx(0.38)
    assert props["Trades"]["number"] == 58
    assert props["Return %"]["number"] == pytest.approx(9.84)
    assert props["Date"]["date"]["start"].startswith("20")


def test_notion_payload_omits_unknown_numbers(tmp_path):
    journal = Journal(tmp_path)
    record = journal.add(entry(metrics={}))
    props = journal.notion_payload(record, "db")["properties"]
    assert "Sharpe" not in props and "Trades" not in props
    assert "Date" in props


def test_push_notion_requires_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("TFLOW_NOTION_TOKEN", raising=False)
    monkeypatch.delenv("TFLOW_NOTION_DB", raising=False)
    with pytest.raises(ValueError, match="TFLOW_NOTION_TOKEN"):
        Journal(tmp_path).push_notion()


def test_push_notion_sends_one_page_per_entry(tmp_path, monkeypatch):
    journal = Journal(tmp_path)
    journal.add(entry())
    journal.add(entry(stage="backtest"))
    sent: list[bytes] = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=20):
        sent.append(request.data)
        return Resp(b'{"ok": true}')

    monkeypatch.setattr("tflow.journal.urllib.request.urlopen", fake_urlopen)
    result = journal.push_notion(token="t", database_id="db")

    assert result == {"sent": 2, "failed": [], "total": 2}
    body = json.loads(sent[0])
    assert body["properties"]["Strategy"]["rich_text"][0]["text"]["content"] == "breakout"


def test_push_notion_reports_failures_without_aborting(tmp_path, monkeypatch):
    journal = Journal(tmp_path)
    journal.add(entry())
    calls = {"n": 0}

    def fake_urlopen(request, timeout=20):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b'{"message":"x"}'))

    monkeypatch.setattr("tflow.journal.urllib.request.urlopen", fake_urlopen)
    result = journal.push_notion(token="t", database_id="db")

    assert result["sent"] == 0
    assert result["failed"] and "400" in result["failed"][0]["error"]
    assert calls["n"] == 1


# --------------------------------------------------------------------------- #
# alerts from outside the bot
# --------------------------------------------------------------------------- #
def test_cli_journal_push_without_credentials_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TFLOW_NOTION_TOKEN", raising=False)
    monkeypatch.delenv("TFLOW_NOTION_DB", raising=False)
    assert main(["journal", "--journal-dir", str(tmp_path), "--push-notion"]) == 2
    assert "TFLOW_NOTION_TOKEN" in capsys.readouterr().err


def test_cli_notify_without_telegram_is_honest_and_exits_zero(workspace, capsys, monkeypatch):
    monkeypatch.delenv("TFLOW_TELEGRAM_TOKEN", raising=False)
    monkeypatch.delenv("TFLOW_TELEGRAM_CHAT", raising=False)
    assert main(["notify", "--title", "unit failed", "--body", "journalctl -u tflow"]) == 0
    out = capsys.readouterr().out
    assert "غير مهيأ" in out and "unit failed" in out


def test_cli_notify_sends_when_configured(workspace, monkeypatch):
    monkeypatch.setenv("TFLOW_TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TFLOW_TELEGRAM_CHAT", "42")
    seen = {}

    def fake_send(self, level, title, body, *, dry_run=False):
        seen.update(level=level, title=title, body=body)
        return True

    monkeypatch.setattr(Notifier, "send", fake_send)
    assert main(["notify", "--level", "error", "--title", "tflow died", "--body", "boom"]) == 0
    assert seen["title"] == "tflow died"
    assert seen["level"] == "error"


def test_cli_notify_returns_2_when_delivery_fails(workspace, monkeypatch):
    monkeypatch.setenv("TFLOW_TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TFLOW_TELEGRAM_CHAT", "42")
    monkeypatch.setattr(Notifier, "send", lambda self, *a, **k: False)
    assert main(["notify", "--title", "x"]) == 2
