"""Risk management: position sizing and circuit breakers (catalog steps 16–19).

Two invariants this module enforces, everywhere:

1. **Never risk more than ``risk_per_trade`` of equity on one idea.**
   Position size is derived *from the stop*, never from conviction.
2. **Never trade on after the account has had a bad day/week/month.**
   Circuit breakers are stateful and persisted, so a bot restart does not reset
   an account that just lost 3 %.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from .config import BreakerConfig, RiskConfig

Level = Literal["daily", "weekly", "monthly"]


# --------------------------------------------------------------------------- #
# sizing
# --------------------------------------------------------------------------- #


@dataclass
class Sizing:
    qty: float
    notional: float
    risk_amount: float
    stop: float
    stop_distance: float
    leverage: float
    capped_by: str = ""
    ok: bool = True
    reject_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_hard_stop(side: str, entry: float, stop: float, hard_stop_pct: float) -> float:
    """Final stop = the one **closest** to entry (catalog step 16)."""
    if side == "long":
        return max(stop, entry * (1.0 - hard_stop_pct))
    return min(stop, entry * (1.0 + hard_stop_pct))


def size_position(
    *,
    equity: float,
    entry: float,
    stop: float,
    side: str,
    cfg: RiskConfig,
    risk_multiplier: float = 1.0,
    price_precision: int | None = None,
) -> Sizing:
    """Risk-based sizing with hard-stop, leverage and notional guards.

    ``risk_multiplier`` lets the engine scale risk down (e.g. weak regime,
    high volatility, recent losing streak) but never above 1.
    """
    if equity <= 0:
        return Sizing(0, 0, 0, stop, 0, 0, ok=False, reject_reason="equity is zero or negative")
    if entry <= 0:
        return Sizing(0, 0, 0, stop, 0, 0, ok=False, reject_reason="invalid entry price")
    final_stop = apply_hard_stop(side, entry, stop, cfg.hard_stop_pct)
    distance = abs(entry - final_stop)
    if distance <= 0:
        return Sizing(0, 0, 0, final_stop, 0, 0, ok=False, reject_reason="stop equals entry")

    risk_pct = min(cfg.risk_per_trade * max(0.0, min(risk_multiplier, 1.0)), cfg.risk_per_trade)
    if risk_pct <= 0:
        return Sizing(0, 0, 0, final_stop, distance, 0, ok=False, reject_reason="risk multiplier is zero")

    risk_amount = equity * risk_pct
    qty = risk_amount / distance
    capped_by = ""
    notional = qty * entry

    max_notional = min(equity * cfg.max_leverage, cfg.max_notional)
    if notional > max_notional:
        qty = max_notional / entry
        notional = qty * entry
        capped_by = "leverage/notional cap"

    if price_precision is not None and qty > 0:
        factor = 10 ** price_precision
        qty = max(round(qty * factor) / factor, 0.0)
        notional = qty * entry

    if notional < cfg.min_notional:
        return Sizing(
            qty, notional, qty * distance, final_stop, distance, notional / equity,
            capped_by=capped_by, ok=False, reject_reason="below minimum notional",
        )

    return Sizing(
        qty=qty,
        notional=notional,
        risk_amount=qty * distance,
        stop=final_stop,
        stop_distance=distance,
        leverage=notional / equity,
        capped_by=capped_by,
        ok=True,
    )


def target_prices(side: str, entry: float, range_width: float, params: dict[str, float]) -> list[dict[str, float]]:
    """TP1 / TP2 at 1.5× and 3× the compression range, half out at each."""
    if range_width <= 0:
        return []
    t1 = range_width * float(params.get("tp1_range_mult", 1.5))
    t2 = range_width * float(params.get("tp2_range_mult", 3.0))
    sign = 1.0 if side == "long" else -1.0
    return [
        {"price": entry + sign * t1, "fraction": 0.5, "label": "tp1"},
        {"price": entry + sign * t2, "fraction": 0.5, "label": "tp2"},
    ]


# --------------------------------------------------------------------------- #
# circuit breakers
# --------------------------------------------------------------------------- #


@dataclass
class BreakerEvent:
    level: Level
    ts: str
    drawdown: float
    halt_until: str | None
    equity: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc(ts: datetime | pd.Timestamp | str) -> datetime:
    if isinstance(ts, pd.Timestamp):
        return ts.tz_convert("UTC").to_pydatetime() if ts.tzinfo else ts.tz_localize("UTC").to_pydatetime()
    if isinstance(ts, str):
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    return ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


class CircuitBreakers:
    """Daily / weekly / monthly loss limits with persistent state."""

    def __init__(
        self,
        cfg: BreakerConfig,
        state_path: str | Path | None = None,
        now: datetime | None = None,
    ) -> None:
        self.cfg = cfg
        self.state_path = Path(state_path) if state_path else None
        self._state: dict[str, Any] = {
            "day": None,
            "week": None,
            "month": None,
            "day_start_equity": None,
            "week_start_equity": None,
            "month_start_equity": None,
            "halt_until": None,
            "halt_level": None,
            "monthly_latched": False,
            "trades_day": None,
            "trades_today": 0,
            "events": [],
        }
        if self.state_path and self.state_path.exists():
            self.load()

    # -- state ------------------------------------------------------------- #

    def load(self) -> None:
        assert self.state_path is not None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._state.update(raw)
        except (json.JSONDecodeError, OSError):
            pass

    def save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._state.get("events", []))

    def reset(self, level: Level | Literal["all"] = "all", now: datetime | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        if level in ("all", "monthly"):
            self._state["monthly_latched"] = False
        if level in ("all", "monthly", "weekly", "daily"):
            self._state["halt_until"] = None
            self._state["halt_level"] = None
        self._state["last_reset"] = now.isoformat()
        self.save()

    # -- anchors ----------------------------------------------------------- #

    def _roll(self, ts: datetime, equity: float) -> None:
        day_key = ts.date().isoformat()
        iso_year, iso_week, _ = ts.isocalendar()
        week_key = f"{iso_year}-W{iso_week:02d}"
        month_key = f"{ts.year}-{ts.month:02d}"

        if self._state["day"] != day_key:
            self._state["day"] = day_key
            self._state["day_start_equity"] = equity
            self._state["trades_day"] = day_key
            self._state["trades_today"] = 0
        if self._state["week"] != week_key:
            self._state["week"] = week_key
            self._state["week_start_equity"] = equity
        if self._state["month"] != month_key:
            self._state["month"] = month_key
            self._state["month_start_equity"] = equity

    # -- queries ----------------------------------------------------------- #

    def can_trade(self, ts: datetime | pd.Timestamp | str) -> tuple[bool, str]:
        if not self.cfg.enabled:
            return True, "breakers disabled"
        moment = _utc(ts)
        if self._state.get("monthly_latched"):
            return False, "monthly circuit breaker latched — manual reset required"
        halt_until = self._state.get("halt_until")
        if halt_until:
            until = _utc(halt_until)
            if moment < until:
                return False, f"{self._state.get('halt_level')} breaker active until {until.isoformat()}"
            self._state["halt_until"] = None
            self._state["halt_level"] = None
            self.save()
        return True, "ok"

    def trades_today(self, ts: datetime | pd.Timestamp | str) -> int:
        key = _utc(ts).date().isoformat()
        if self._state.get("trades_day") != key:
            return 0
        return int(self._state.get("trades_today", 0))

    def register_trade(self, ts: datetime | pd.Timestamp | str) -> None:
        key = _utc(ts).date().isoformat()
        if self._state.get("trades_day") != key:
            self._state["trades_day"] = key
            self._state["trades_today"] = 0
        self._state["trades_today"] = int(self._state.get("trades_today", 0)) + 1
        self.save()

    # -- observation ------------------------------------------------------- #

    def observe(self, ts: datetime | pd.Timestamp | str, equity: float) -> list[BreakerEvent]:
        """Update anchors with marked-to-market equity; return any new trips.

        When several limits are breached at once (a gap down can do that), the
        **strongest** one governs the halt: monthly > weekly > daily.
        """
        if not self.cfg.enabled:
            return []
        moment = _utc(ts)
        self._roll(moment, equity)

        severity = {"daily": 1, "weekly": 2, "monthly": 3}
        breaches: list[tuple[Level, float]] = []
        for level, anchor in (
            ("daily", "day_start_equity"),
            ("weekly", "week_start_equity"),
            ("monthly", "month_start_equity"),
        ):
            start_equity = self._state.get(anchor)
            if not start_equity:
                continue
            pnl = equity / float(start_equity) - 1.0
            if pnl <= -getattr(self.cfg, level):
                breaches.append((level, pnl))
        if not breaches:
            return []

        level, pnl = max(breaches, key=lambda b: severity[b[0]])
        tripped: list[BreakerEvent] = []

        if level == "monthly":
            if self._state.get("monthly_latched"):
                return []
            self._state["monthly_latched"] = True
            self._state["halt_level"] = "monthly"
            self._state["halt_until"] = None
        elif level == "weekly":
            if self._state.get("monthly_latched") or self._state.get("halt_level") == "weekly":
                return []
            self._state["halt_level"] = "weekly"
            self._state["halt_until"] = _next_monday(moment).isoformat()
        else:  # daily
            if self._state.get("monthly_latched") or self._state.get("halt_until"):
                return []
            self._state["halt_level"] = "daily"
            self._state["halt_until"] = _next_day(moment).isoformat()

        halt_until = self._state.get("halt_until")
        event = BreakerEvent(
            level=level,
            ts=moment.isoformat(),
            drawdown=round(float(pnl), 6),
            halt_until=halt_until,
            equity=round(float(equity), 2),
            reason=f"{level} loss {pnl:.2%} breached -{getattr(self.cfg, level):.0%}",
        )
        self._state.setdefault("events", []).append(event.to_dict())
        tripped.append(event)
        self.save()
        return tripped

    def summary(self) -> dict[str, Any]:
        state = self._state
        out: dict[str, Any] = {
            "halt_until": state.get("halt_until"),
            "halt_level": state.get("halt_level"),
            "monthly_latched": bool(state.get("monthly_latched")),
            "trades_today": state.get("trades_today", 0),
            "events": len(state.get("events", [])),
        }
        for level in ("day", "week", "month"):
            start = state.get(f"{level}_start_equity")
            out[f"{level}_start_equity"] = start
        return out


def _next_day(ts: datetime) -> datetime:
    base = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    return base + timedelta(days=1)


def _next_monday(ts: datetime) -> datetime:
    base = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    days = (7 - base.weekday()) % 7 or 7
    return base + timedelta(days=days)


# --------------------------------------------------------------------------- #
# kill switch (filesystem based, works even if the process is restarted)
# --------------------------------------------------------------------------- #


def halt_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / "HALT"


def is_halted(state_dir: str | Path) -> bool:
    return halt_path(state_dir).exists()


def halt(state_dir: str | Path, reason: str = "manual") -> Path:
    p = halt_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"reason": reason, "at": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8",
    )
    return p


def resume(state_dir: str | Path) -> bool:
    p = halt_path(state_dir)
    if p.exists():
        p.unlink()
        return True
    return False
