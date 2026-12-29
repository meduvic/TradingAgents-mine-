"""Telegram alerts (catalog step 23) — stdlib only, never blocks trading.

Alerts are best-effort: a failed notification must never stop the bot. When the
bot runs in dry-run or the env vars are missing, messages are written to the log
instead so the operator still sees exactly what *would* have been sent.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("tflow.alerts")

LEVEL_EMOJI = {"info": "ℹ️", "trade": "📈", "warning": "⚠️", "error": "🛑", "breaker": "🚨"}


@dataclass
class Notifier:
    token_env: str = "TFLOW_TELEGRAM_TOKEN"
    chat_env: str = "TFLOW_TELEGRAM_CHAT"
    enabled: bool = True
    timeout: float = 8.0

    @property
    def configured(self) -> bool:
        return bool(os.getenv(self.token_env) and os.getenv(self.chat_env))

    def send(self, level: str, title: str, body: str = "", *, dry_run: bool = False) -> bool:
        text = f"{LEVEL_EMOJI.get(level, '•')} *{title}*\n{body}".strip()
        if not self.enabled:
            log.debug("alerts disabled: %s", title)
            return False
        if dry_run or not self.configured:
            log.info("[alert:%s] %s | %s", level, title, body.replace("\n", " "))
            return False
        token = os.getenv(self.token_env, "")
        chat = os.getenv(self.chat_env, "")
        payload = urllib.parse.urlencode(
            {"chat_id": chat, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": "true"}
        ).encode()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            with urllib.request.urlopen(url, data=payload, timeout=self.timeout) as resp:  # noqa: S310
                ok = 200 <= resp.status < 300
                if not ok:
                    log.warning("telegram returned %s", resp.status)
                return ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log.warning("telegram alert failed: %s", exc)
            return False


def format_trade(side: str, symbol: str, price: float, qty: float, reason: str, equity: float) -> str:
    arrow = "🟢 LONG" if side == "long" else "🔴 SHORT"
    return (
        f"{arrow} `{symbol}` @ `{price:,.4f}`\n"
        f"qty: `{qty:,.6f}` · reason: `{reason}`\n"
        f"equity: `{equity:,.2f}`"
    )


def format_status(payload: dict[str, Any]) -> str:
    lines = []
    for key, value in payload.items():
        if isinstance(value, float):
            lines.append(f"{key}: `{value:,.4f}`")
        else:
            lines.append(f"{key}: `{value}`")
    return "\n".join(lines)


def log_json(event: str, **fields: Any) -> str:
    """One-line JSON, used for the decision journal and grep-able logs."""
    return json.dumps({"event": event, **fields}, default=str, ensure_ascii=False)
