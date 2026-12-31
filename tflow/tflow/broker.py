"""Order execution: paper, dry-run and (guarded) live CCXT.

Safety rails, in order of importance:

1. **Trade-only API keys.** Never create a key with withdrawal permission. The
   code cannot withdraw, but the key must not be able to either.
2. **Dry-run by default.** ``live.dry_run: true`` routes every order to the paper
   executor. Real orders require an explicit CLI flag *and* a config that says
   ``dry_run: false``.
3. **Kill switch.** ``tflow halt`` creates ``state/HALT`` and every execution path
   refuses to trade while it exists.
4. **Notional ceilings.** Any order above ``risk.max_notional`` is rejected, not
   resized silently.
5. **Exchange-side stops.** When live, a protective stop order is placed on the
   exchange. Client-side monitoring is a *backup*, never the primary protection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import Config
from .risk import halt_path

log = logging.getLogger("tflow.broker")


class ExecutionError(RuntimeError):
    pass


def client_order_id(kind: str, symbol: str, side: str, ts: str = "", salt: str = "") -> str:
    """Deterministic client order id: the same intent always yields the same id.

    Exchanges reject a duplicate id, which turns "did my retry place a second
    order?" into a hard error instead of a silent double position. 20 hex chars
    keeps it inside the 36-char limit every venue accepts.
    """
    digest = hashlib.sha256(f"{kind}|{symbol}|{side}|{ts}|{salt}".encode()).hexdigest()[:20]
    clean_kind = "".join(ch for ch in kind.lower() if ch.isalnum())[:6] or "ord"
    return f"tf{clean_kind}{digest}"


@dataclass
class Fill:
    ts: str
    symbol: str
    side: str          # buy | sell
    qty: float
    price: float
    fee: float
    reason: str
    ref_price: float | None = None  # the price we *decided* at: measures real slippage
    order_id: str | None = None
    client_order_id: str | None = None
    dry_run: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Executor(Protocol):
    dry_run: bool

    def market_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        *,
        ref_price: float,
        reason: str = "",
        reduce_only: bool = False,
    ) -> Fill: ...

    def protective_stop(
        self, symbol: str, side: str, qty: float, stop_price: float, client_id: str | None = None
    ) -> str | None: ...

    def fetch_positions(self) -> dict[str, float]: ...

    def fetch_open_orders(self, symbol: str) -> list[dict[str, Any]]: ...

    def order_status(self, symbol: str, order_id: str) -> str | None: ...


# --------------------------------------------------------------------------- #
# paper
# --------------------------------------------------------------------------- #


class PaperExecutor:
    """Simulated fills with the configured slippage and fees."""

    dry_run = True

    def __init__(self, config: Config, fills_path: str | Path | None = None) -> None:
        self.config = config
        self.fills_path = Path(fills_path) if fills_path else None
        self.fills: list[Fill] = []
        # the bot sets this to the bar clock during a replay, so fills carry the
        # market's time rather than the wall clock of the replay run
        self.clock: Callable[[], str] | None = None

    def _now(self) -> str:
        if self.clock is not None:
            try:
                return self.clock()
            except Exception:  # a broken clock must never block an order
                pass
        return datetime.now(timezone.utc).isoformat()

    def _slip(self, price: float, side: str) -> float:
        s = float(self.config.costs.slippage_pct)
        return price * (1 + s) if side == "buy" else price * (1 - s)

    def market_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        *,
        ref_price: float,
        reason: str = "",
        reduce_only: bool = False,
        client_id: str | None = None,
    ) -> Fill:
        if qty <= 0:
            raise ExecutionError("quantity must be positive")
        price = self._slip(float(ref_price), side)
        fee = abs(price * qty) * float(self.config.costs.fee_pct)
        fill = Fill(
            ts=self._now(),
            symbol=symbol,
            side=side,
            qty=float(qty),
            price=price,
            fee=fee,
            reason=reason or ("reduce" if reduce_only else "entry"),
            ref_price=float(ref_price),
            client_order_id=client_id,
            dry_run=True,
        )
        self.fills.append(fill)
        self._persist(fill)
        log.info("paper fill %s %s %.6f @ %.6f fee %.4f (%s)", side, symbol, qty, price, fee, fill.reason)
        return fill

    def protective_stop(
        self, symbol: str, side: str, qty: float, stop_price: float, client_id: str | None = None
    ) -> str | None:
        # paper mode: the bot checks the stop itself on every closed bar, so there is
        # no resting order — but the signature must match the live executor, otherwise
        # a keyword argument makes every single paper entry look like a failed stop
        return None

    def cancel_all(self, symbol: str) -> None:
        """No resting orders exist in paper mode."""
        return None

    def fetch_positions(self) -> dict[str, float]:
        """Paper trading has no exchange book: reconciliation is a no-op."""
        return {}

    def fetch_open_orders(self, symbol: str) -> list[dict[str, Any]]:
        return []

    def order_status(self, symbol: str, order_id: str) -> str | None:
        return None

    def _persist(self, fill: Fill) -> None:
        if not self.fills_path:
            return
        self.fills_path.parent.mkdir(parents=True, exist_ok=True)
        with self.fills_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(fill.to_dict(), default=str) + "\n")


# --------------------------------------------------------------------------- #
# live ccxt
# --------------------------------------------------------------------------- #


class CcxtExecutor:
    """Real orders through ccxt, with dry-run routing and hard guardrails."""

    def __init__(
        self,
        config: Config,
        session: Any,
        *,
        dry_run: bool = True,
        state_dir: str | Path = "state",
        paper: PaperExecutor | None = None,
    ) -> None:
        self.config = config
        self.session = session
        self.dry_run = bool(dry_run)
        self.state_dir = Path(state_dir)
        self.paper = paper or PaperExecutor(config, self.state_dir / "paper-fills.jsonl")
        self.paper.dry_run = self.dry_run
        self._market_cache: dict[str, Any] = {}

    # -- guardrails -------------------------------------------------------- #

    def _assert_tradable(self, symbol: str, qty: float, price: float) -> None:
        if halt_path(self.state_dir).exists():
            raise ExecutionError("kill switch is active (state/HALT) — refusing to trade")
        allowed = set(self.config.symbols)
        if allowed and symbol not in allowed:
            raise ExecutionError(f"{symbol} is not in config.symbols — refusing to trade")
        notional = qty * price
        if notional > float(self.config.risk.max_notional) * 1.001:
            raise ExecutionError(
                f"order notional {notional:,.2f} exceeds max_notional {self.config.risk.max_notional:,.2f}"
            )
        if notional < float(self.config.risk.min_notional) * 0.999:
            raise ExecutionError(f"order notional {notional:,.2f} below min_notional")

    def _amount_precision(self, symbol: str) -> int:
        try:
            client = self.session.client
            market = client.market(symbol)
            amount = market.get("precision", {}).get("amount")
            if isinstance(amount, int):
                return amount
            if isinstance(amount, float):
                return max(0, int(round(-1 * math.log10(amount))))
        except Exception as exc:  # pragma: no cover - network
            log.debug("could not resolve precision for %s: %s", symbol, exc)
        return 6

    def round_qty(self, symbol: str, qty: float) -> float:
        factor = 10 ** self._amount_precision(symbol)
        return max(int(qty * factor) / factor, 0.0)

    # -- orders ------------------------------------------------------------ #

    def market_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        *,
        ref_price: float,
        reason: str = "",
        reduce_only: bool = False,
        client_id: str | None = None,
    ) -> Fill:
        self._assert_tradable(symbol, qty, ref_price)
        if self.dry_run:
            fill = self.paper.market_order(
                symbol, side, qty, ref_price=ref_price, reason=reason,
                reduce_only=reduce_only, client_id=client_id,
            )
            log.info("DRY-RUN order %s %s %.6f @ ~%.6f (%s)", side, symbol, qty, ref_price, reason)
            return fill

        client = self.session.client
        amount = self.round_qty(symbol, qty)
        if amount <= 0:
            raise ExecutionError("quantity rounds to zero at exchange precision")
        params: dict[str, Any] = {"reduceOnly": True} if reduce_only else {}
        if client_id:
            params[self._client_id_key()] = client_id
        try:
            order = client.create_order(symbol, "market", side, amount, None, params)
        except Exception as exc:
            raise ExecutionError(f"create_order failed: {exc}") from exc
        price = float(order.get("average") or order.get("price") or ref_price)
        fee = 0.0
        fee_info = order.get("fee") or {}
        if isinstance(fee_info, dict) and fee_info.get("cost"):
            fee = float(fee_info["cost"])
        else:
            fee = abs(price * amount) * float(self.config.costs.fee_pct)
        fill = Fill(
            ts=datetime.now(timezone.utc).isoformat(),
            symbol=symbol,
            side=side,
            qty=amount,
            price=price,
            fee=fee,
            reason=reason,
            ref_price=float(ref_price),
            order_id=str(order.get("id")),
            client_order_id=client_id,
            dry_run=False,
        )
        self.paper.fills.append(fill)
        self.paper._persist(fill)
        log.info("LIVE fill %s %s %.6f @ %.6f id=%s", side, symbol, amount, price, order.get("id"))
        return fill

    def _client_id_key(self) -> str:
        """ccxt param name for the client order id, by exchange family."""
        ex = self.session.client.id
        if ex.startswith("binance"):
            return "newClientOrderId"
        if ex in ("bybit", "okx", "kucoinfutures", "kucoin"):
            return "clientOrderId" if ex != "okx" else "clOrdId"
        return "clientOrderId"

    def protective_stop(
        self, symbol: str, side: str, qty: float, stop_price: float, client_id: str | None = None
    ) -> str | None:
        """Place a STOP_MARKET (futures) / stop-loss (spot) order on the exchange."""
        if self.dry_run:
            log.info("DRY-RUN protective stop %s %s qty=%.6f @ %.6f", side, symbol, qty, stop_price)
            return None
        client = self.session.client
        order_side = "sell" if side == "long" else "buy"
        amount = self.round_qty(symbol, qty)
        attempts = [
            ("STOP_MARKET", {"stopPrice": stop_price, "reduceOnly": True, "closePosition": False}),
            ("stop", {"stopPrice": stop_price, "reduceOnly": True}),
            ("stop_loss", {"stopPrice": stop_price}),
        ]
        if client_id:
            attempts = [(t, {**p, self._client_id_key(): client_id}) for t, p in attempts]
        last_error: Exception | None = None
        for order_type, params in attempts:
            try:
                order = client.create_order(symbol, order_type, order_side, amount, None, params)
                log.info("protective stop placed %s %s @ %.6f id=%s", order_side, symbol, stop_price, order.get("id"))
                return str(order.get("id"))
            except Exception as exc:  # try the next exchange-specific dialect
                last_error = exc
        raise ExecutionError(f"could not place protective stop for {symbol}: {last_error}")

    def cancel_all(self, symbol: str) -> None:
        if self.dry_run:
            log.info("DRY-RUN cancel all orders for %s", symbol)
            return
        try:
            self.session.client.cancel_all_orders(symbol)
        except Exception as exc:  # pragma: no cover - exchange specific
            log.warning("cancel_all_orders failed for %s: %s", symbol, exc)

    # -- read-only book inspection (reconciliation + stop watchdog) ---------- #

    def fetch_positions(self) -> dict[str, float]:
        """Signed position size per symbol, straight from the exchange."""
        if self.dry_run:
            return {}
        client = self.session.client
        try:
            positions = client.fetch_positions()
        except Exception as exc:  # spot venues may not implement positions
            log.debug("fetch_positions unavailable: %s", exc)
            return {}
        out: dict[str, float] = {}
        for row in positions or []:
            symbol = row.get("symbol")
            if not symbol:
                continue
            contracts = row.get("contracts")
            qty = float(contracts if contracts is not None else (row.get("contractSize") or 0) or 0)
            if qty == 0:
                continue
            side = str(row.get("side") or "").lower()
            out[symbol] = out.get(symbol, 0.0) + (-qty if side in ("short", "sell") else qty)
        return out

    def fetch_open_orders(self, symbol: str) -> list[dict[str, Any]]:
        if self.dry_run:
            return []
        try:
            return list(self.session.client.fetch_open_orders(symbol) or [])
        except Exception as exc:
            log.warning("fetch_open_orders failed for %s: %s", symbol, exc)
            return []

    def order_status(self, symbol: str, order_id: str) -> str | None:
        """'open' / 'closed' / 'canceled' / 'expired' … or None if unknowable."""
        if self.dry_run or not order_id:
            return None
        try:
            order = self.session.client.fetch_order(order_id, symbol)
        except Exception as exc:
            log.warning("fetch_order %s failed: %s", order_id, exc)
            return None
        status = order.get("status")
        return str(status).lower() if status else None

    def account_equity(self, quote: str = "USDT") -> float:
        """Free+used quote balance, best effort, read-only."""
        if self.dry_run:
            raise ExecutionError("no account in dry-run mode")
        client = self.session.client
        try:
            balance = client.fetch_balance()
        except Exception as exc:
            raise ExecutionError(f"fetch_balance failed: {exc}") from exc
        total = balance.get("total", {}).get(quote)
        return float(total or 0.0)


# --------------------------------------------------------------------------- #
# state persistence
# --------------------------------------------------------------------------- #


@dataclass
class BotState:
    """Everything needed to resume exactly where the bot left off."""

    symbol: str = ""
    equity: float = 0.0
    position: dict[str, Any] | None = None
    last_bar_ts: str | None = None
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    trades: int = 0
    wins: int = 0
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def load(cls, path: str | Path) -> "BotState":
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})  # type: ignore[attr-defined]
        except (json.JSONDecodeError, TypeError):
            return cls()

    def save(self, path: str | Path) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")
        tmp.replace(p)

    def summary(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "equity": round(self.equity, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "trades": self.trades,
            "win_rate": round(100 * self.wins / self.trades, 1) if self.trades else 0.0,
            "in_position": self.position is not None,
            "last_bar": self.last_bar_ts,
        }


def sleep_until_next_bar(seconds: float) -> None:
    time.sleep(max(1.0, seconds))
