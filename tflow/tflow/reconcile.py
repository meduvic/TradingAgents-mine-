"""Position reconciliation: trust the exchange, never the JSON file.

The bot persists its position in ``state/live-<symbol>-<tf>.json``. That file can
be wrong in exactly the moments that matter:

* the entry order filled but the response was lost → file says *flat*, exchange
  holds a position;
* the protective stop fired while the bot was down → file says *in position*,
  exchange is flat;
* a partial close / manual intervention → quantities disagree.

Continuing to trade on a wrong belief is how a "small" bug becomes a liquidation.
So every start-up compares the file with the exchange and returns one of four
verdicts. This module is pure: it takes numbers, returns a decision, and is
therefore testable without a network or an exchange.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Verdict = Literal["ok", "adopt", "clear-local", "halt"]


@dataclass(frozen=True)
class ReconcileResult:
    verdict: Verdict
    reason: str
    local_qty: float
    exchange_qty: float
    #: qty the bot should consider itself holding after the verdict
    resolved_qty: float

    @property
    def is_emergency(self) -> bool:
        return self.verdict == "halt"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "local_qty": round(self.local_qty, 10),
            "exchange_qty": round(self.exchange_qty, 10),
            "resolved_qty": round(self.resolved_qty, 10),
        }


def _signed(side: str | None, qty: float) -> float:
    """Long is positive, short is negative — the exchange talks in signed sizes."""
    q = abs(float(qty))
    return -q if str(side or "").lower() in ("short", "sell") else q


def local_exposure(position: dict[str, Any] | None) -> float:
    if not position:
        return 0.0
    return _signed(position.get("side"), float(position.get("qty") or 0.0))


def reconcile_position(
    position: dict[str, Any] | None,
    exchange_qty: float,
    *,
    tolerance: float = 1e-9,
) -> ReconcileResult:
    """Compare the bot's belief with the exchange's book.

    * both flat            → ``ok``
    * both in the market   → ``ok`` (same size + direction) or ``adopt`` (the
      exchange size wins; the bot can always be smaller than it thinks, never
      bigger)
    * bot flat, exchange in→ ``halt``: there is a position nobody is managing —
      no entry, no stop, no target. Guessing is worse than stopping.
    * bot in, exchange flat→ ``clear-local``: the stop/target/manual close already
      happened; the bot must stop believing in a phantom position.
    """
    local = local_exposure(position)
    exchange = float(exchange_qty or 0.0)

    if abs(local) <= tolerance and abs(exchange) <= tolerance:
        return ReconcileResult("ok", "flat on both sides", local, exchange, 0.0)

    if abs(local) <= tolerance and abs(exchange) > tolerance:
        return ReconcileResult(
            "halt",
            "exchange holds a position the bot knows nothing about "
            "(lost entry response or manual trade) — no stop, no target",
            local,
            exchange,
            exchange,
        )

    if abs(local) > tolerance and abs(exchange) <= tolerance:
        return ReconcileResult(
            "clear-local",
            "bot thinks it is in a position but the exchange is flat "
            "(stop/target fired while offline)",
            local,
            exchange,
            0.0,
        )

    if local * exchange < 0:
        return ReconcileResult(
            "halt",
            "direction mismatch: the exchange position is the opposite side of the book",
            local,
            exchange,
            exchange,
        )

    if abs(abs(local) - abs(exchange)) <= tolerance:
        return ReconcileResult("ok", "position matches the exchange", local, exchange, exchange)

    return ReconcileResult(
        "adopt",
        "size mismatch (partial close or partial fill) — adopting the exchange size",
        local,
        exchange,
        exchange,
    )


def stop_is_gone(status: str | None, *, missing_means_gone: bool = True) -> bool:
    """A protective stop must exist while a position does.

    ``None`` means "could not ask" (network error): by default that is treated as
    *gone* for live trading, because an unprotected position is the worse risk.
    """
    if status is None:
        return missing_means_gone
    return status.lower() not in ("open", "new", "pending", "triggered", "partially_filled")
