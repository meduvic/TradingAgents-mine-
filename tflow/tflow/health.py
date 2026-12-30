"""Pre-flight health checks that a JSON config cannot answer.

Two failures look harmless in a config file and are fatal in the market:

1. **A clock that drifts.** A 3-second skew is enough to have a bar treated as
   "not closed yet" (or already closed), to have a signature rejected by the
   exchange, or to place a stop that is already behind the price.
2. **A key that can withdraw.** The bot never calls a withdrawal endpoint, but a
   leaked key with withdrawal rights is a total loss, not a bad trade. Only the
   exchange knows the answer, so we ask it.

Both checks degrade gracefully: no network or an exchange that does not expose
permissions yields ``unknown``, never a silent pass.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any

#: a skew larger than this is not a rounding error, it is a bug
CLOCK_TOLERANCE_S = 2.0


@dataclass
class ClockStatus:
    synchronized: bool | None
    offset_s: float | None
    source: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "synchronized": self.synchronized,
            "offset_s": None if self.offset_s is None else round(self.offset_s, 3),
            "source": self.source,
            "detail": self.detail,
        }


def exchange_offset(client: Any) -> float | None:
    """Server time minus local time, in seconds (positive = local clock is slow)."""
    try:
        server_ms = client.fetch_time()
    except Exception:
        return None
    if not server_ms:
        return None
    try:
        return float(server_ms) / 1000.0 - time.time()
    except (TypeError, ValueError):
        return None


def system_ntp_synchronized() -> bool | None:
    """Ask systemd whether the host clock is NTP-synced (Linux, best effort)."""
    if not shutil.which("timedatectl"):
        return None
    try:
        proc = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (proc.stdout or "").strip().lower()
    if value in ("yes", "true", "1"):
        return True
    if value in ("no", "false", "0"):
        return False
    return None


def check_clock(client: Any = None, *, tolerance_s: float = CLOCK_TOLERANCE_S) -> ClockStatus:
    """Prefer the exchange's own timestamp; fall back to systemd's NTP flag."""
    if client is not None:
        offset = exchange_offset(client)
        if offset is not None:
            ok = abs(offset) <= tolerance_s
            return ClockStatus(
                synchronized=ok,
                offset_s=offset,
                source="exchange",
                detail=f"offset {offset:+.3f}s (tolerance {tolerance_s:.0f}s)",
            )
    ntp = system_ntp_synchronized()
    if ntp is not None:
        return ClockStatus(
            synchronized=ntp,
            offset_s=None,
            source="systemd",
            detail="NTPSynchronized=" + ("yes" if ntp else "no"),
        )
    return ClockStatus(synchronized=None, offset_s=None, source="unknown", detail="no clock source available")


@dataclass
class KeyPermissions:
    withdrawals_enabled: bool | None
    trading_enabled: bool | None
    source: str
    detail: str = ""

    @property
    def safe(self) -> bool | None:
        if self.withdrawals_enabled is None:
            return None
        return not self.withdrawals_enabled

    def to_dict(self) -> dict[str, Any]:
        return {
            "withdrawals_enabled": self.withdrawals_enabled,
            "trading_enabled": self.trading_enabled,
            "safe": self.safe,
            "source": self.source,
            "detail": self.detail,
        }


def _flatten(payload: Any) -> dict[str, Any]:
    """ccxt sometimes wraps the answer in ``{"data": {...}}``."""
    if isinstance(payload, dict):
        inner = payload.get("data")
        if isinstance(inner, dict):
            return inner
        return payload
    return {}


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return None


def check_key_permissions(client: Any, exchange_id: str = "") -> KeyPermissions:
    """Ask the venue whether this key can withdraw. Unknown is not a pass."""
    ex = (exchange_id or getattr(client, "id", "") or "").lower()
    if not ex.startswith("binance"):
        return KeyPermissions(
            withdrawals_enabled=None,
            trading_enabled=None,
            source=ex or "unknown",
            detail="the venue does not expose key permissions through a stable API",
        )
    for method in ("sapi_get_account_apirestrictions", "sapiGetAccountApiRestrictions"):
        fn = getattr(client, method, None)
        if fn is None:
            continue
        try:
            payload = _flatten(fn())
        except Exception as exc:
            return KeyPermissions(None, None, "binance", f"api restrictions failed: {exc}")
        withdrawals = _as_bool(
            payload.get("enableWithdrawals", payload.get("enable_withdrawals"))
        )
        trading = _as_bool(
            payload.get("enableSpotAndMarginTrading", payload.get("enableFutures"))
        )
        return KeyPermissions(
            withdrawals_enabled=withdrawals,
            trading_enabled=trading,
            source="binance",
            detail="apiRestrictions",
        )
    return KeyPermissions(None, None, "binance", "ccxt build has no apiRestrictions method")
