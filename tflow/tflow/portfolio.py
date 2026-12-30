"""Portfolio-level risk: many bots, one account, one budget.

Each bot risks 1–1.5 % per trade, which is safe *for one bot*. Four bots at
1.25 % each with correlated entries is 5 % on a single idea — and six bots is
more than a sane account can lose in a week. The catalogue's step 24 asks for a
portfolio of bots; a portfolio without a shared risk budget is just several ways
to lose the same money.

This module keeps the budget in a tiny JSON file that every bot process reads and
writes atomically (``flock`` + rename), so the cap holds *across processes*, not
just inside one Python interpreter.

Rules:

* ``max_total_risk`` (default 5 %) is the ceiling for **open** risk, measured
  against the sum of the bots' equity.
* A new entry may use at most ``max_total_risk − other bots' open risk``; the
  multiplier passes straight into :func:`tflow.risk.size_position`, which already
  knows how to scale risk down.
* A bot that has not checked in for ``stale_after_s`` contributes no risk: a
  crashed process must not silently eat the budget, and its open position is the
  reconciler's problem, not the allocator's.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:  # POSIX only; the bot targets Linux servers
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]


@dataclass
class PortfolioConfig:
    enabled: bool = True
    max_total_risk: float = 0.05
    state_file: str = "state/portfolio.json"
    stale_after_s: int = 900
    max_bots: int = 6

    def validate(self) -> None:
        if not 0 < self.max_total_risk <= 0.10:
            raise ValueError("portfolio.max_total_risk must be in (0, 0.10] — 5% is the catalog ceiling")
        if not 0 < self.stale_after_s <= 86_400:
            raise ValueError("portfolio.stale_after_s must be in (0, 86400]")
        if self.max_bots < 1:
            raise ValueError("portfolio.max_bots must be >= 1")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _age_seconds(ts: str | None) -> float:
    if not ts:
        return float("inf")
    try:
        then = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return float("inf")
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then).total_seconds()


class PortfolioGuard:
    """Shared, crash-tolerant risk budget for every bot on this account."""

    def __init__(self, cfg: PortfolioConfig, bot_id: str, root: str | Path = ".") -> None:
        self.cfg = cfg
        self.bot_id = bot_id
        self.path = Path(root) / cfg.state_file
        self.lock_path = self.path.with_suffix(".lock")

    # -- storage ----------------------------------------------------------- #

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fcntl is None:  # pragma: no cover - Windows
            yield
            return
        with self.lock_path.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"bots": {}}
        if not isinstance(data.get("bots"), dict):
            return {"bots": {}}
        return data

    def _write(self, data: dict[str, Any]) -> None:
        data["updated_at"] = _now()
        data["max_total_risk"] = self.cfg.max_total_risk
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    # -- reads ------------------------------------------------------------- #

    def _fresh_bots(self, data: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        bots = (data if data is not None else self._read()).get("bots", {})
        return {
            name: row
            for name, row in bots.items()
            if _age_seconds(row.get("updated_at")) <= self.cfg.stale_after_s
        }

    def portfolio_equity(self, fallback: float = 0.0) -> float:
        bots = self._fresh_bots()
        equity = sum(float(row.get("equity") or 0.0) for row in bots.values())
        return equity if equity > 0 else float(fallback)

    def other_open_risk(self) -> float:
        """Open risk of the *other* fresh bots, as a fraction of portfolio equity."""
        bots = self._fresh_bots()
        others = {k: v for k, v in bots.items() if k != self.bot_id}
        equity = sum(float(row.get("equity") or 0.0) for row in bots.values())
        if equity <= 0:
            return 0.0
        return sum(float(row.get("open_risk") or 0.0) for row in others.values()) / equity

    def total_open_risk(self) -> float:
        bots = self._fresh_bots()
        equity = sum(float(row.get("equity") or 0.0) for row in bots.values())
        if equity <= 0:
            return 0.0
        return sum(float(row.get("open_risk") or 0.0) for row in bots.values()) / equity

    def remaining_budget(self) -> float:
        return max(0.0, self.cfg.max_total_risk - self.total_open_risk())

    # -- the one decision that matters ------------------------------------- #

    def risk_multiplier(self, per_trade_risk: float) -> float:
        """Scale a new trade's risk so the *portfolio* never exceeds the cap.

        Returns 1.0 when there is room, a fraction when there is less, and 0.0
        when the budget is gone — in which case the bot must skip the trade
        rather than "just take a smaller one".
        """
        if not self.cfg.enabled:
            return 1.0
        if per_trade_risk <= 0:
            return 0.0
        remaining = self.cfg.max_total_risk - self.other_open_risk()
        if remaining <= 1e-9:
            return 0.0
        return max(0.0, min(1.0, remaining / per_trade_risk))

    # -- writes ------------------------------------------------------------ #

    def record(
        self,
        *,
        equity: float,
        open_risk: float = 0.0,
        in_position: bool = False,
        symbol: str = "",
        strategy: str = "",
    ) -> dict[str, Any]:
        """Heartbeat: this bot's equity and current open risk (in quote currency)."""
        with self._locked():
            data = self._read()
            bots = data.setdefault("bots", {})
            if self.bot_id not in bots and len(bots) >= self.cfg.max_bots:
                data["rejected"] = f"{self.bot_id}: max_bots={self.cfg.max_bots} reached"
            else:
                bots[self.bot_id] = {
                    "equity": round(float(equity), 2),
                    "open_risk": round(float(max(open_risk, 0.0)), 4),
                    "in_position": bool(in_position),
                    "symbol": symbol,
                    "strategy": strategy,
                    "updated_at": _now(),
                }
            self._write(data)
            return data

    def snapshot(self) -> dict[str, Any]:
        bots = self._fresh_bots()
        equity = sum(float(row.get("equity") or 0.0) for row in bots.values())
        return {
            "enabled": self.cfg.enabled,
            "max_total_risk": self.cfg.max_total_risk,
            "total_open_risk": self.total_open_risk(),
            "remaining_budget": self.remaining_budget(),
            "portfolio_equity": equity,
            "bots": bots,
            "config": asdict(self.cfg),
        }
