"""Live / paper trading loop (catalog steps 20–23).

The runner does exactly one thing per closed candle:

    1. read the last *closed* bars (never the forming one)
    2. manage an open position (stop → target → strategy exit → time exit)
    3. ask the circuit breakers whether trading is allowed at all
    4. size any new signal from the stop, place the order, place the stop order
    5. append the decision to the log, alert Telegram, persist state

A restart resumes from ``state/live-<symbol>-<tf>.json``, so the bot never
"forgets" it is in a position. ``state/HALT`` stops everything instantly.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .alerts import Notifier, format_trade
from .broker import BotState, CcxtExecutor, Executor, Fill, PaperExecutor, client_order_id
from .config import Config
from .data import DataSource, normalize_ohlcv, prepare_multi_timeframe, timeframe_to_offset
from .regime import detect as detect_regime
from .portfolio import PortfolioConfig, PortfolioGuard
from .scaling import ScalingLadder
from .reconcile import reconcile_position, stop_is_gone
from .risk import CircuitBreakers, halt, is_halted, size_position
from .strategies.base import Strategy

log = logging.getLogger("tflow.live")


# --------------------------------------------------------------------------- #
# feeds
# --------------------------------------------------------------------------- #


class Feed(Protocol):
    def history(self, symbol: str, timeframe: str, bars: int) -> pd.DataFrame: ...

    @property
    def exhausted(self) -> bool: ...

    def advance(self) -> bool: ...


class CcxtFeed:
    """Live candles from the exchange with a local cache fallback."""

    exhausted = False

    def __init__(self, source: DataSource, bars: int = 600, poll_seconds: int = 30) -> None:
        self.source = source
        self.bars = bars
        self.poll_seconds = poll_seconds

    def history(self, symbol: str, timeframe: str, bars: int | None = None) -> pd.DataFrame:
        df = self.source.load(symbol, timeframe, bars=bars or self.bars)
        return _drop_unclosed(df, timeframe)

    def advance(self) -> bool:
        time.sleep(self.poll_seconds)
        return True


class ReplayFeed:
    """Deterministic candle-by-candle replay (paper trading, CI, demos)."""

    def __init__(self, df: pd.DataFrame, *, warmup: int = 240) -> None:
        self._df = normalize_ohlcv(df)
        self.cursor = min(warmup, max(1, len(self._df) - 1))

    def history(self, symbol: str, timeframe: str, bars: int | None = None) -> pd.DataFrame:
        return self._df.iloc[: self.cursor]

    @property
    def exhausted(self) -> bool:
        return self.cursor >= len(self._df)

    def advance(self) -> bool:
        if self.exhausted:
            return False
        self.cursor += 1
        return True

    @property
    def clock(self) -> pd.Timestamp:
        return self._df.index[self.cursor - 1]


def _drop_unclosed(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Remove the still-forming last candle so decisions only use closed data."""
    if df.empty:
        return df
    tf = timeframe_to_offset(timeframe)
    now = pd.Timestamp.now(tz="UTC").floor(tf)
    last = df.index[-1]
    if last + tf > now:
        return df.iloc[:-1]
    return df


def plan_targets(
    price: float,
    stop: float,
    side: str,
    strategy,
    tp1_fraction: float,
    width: float = 0.0,
) -> list[dict]:
    """Take-profit plan for a new position — the *same* rule the backtester uses.

    A strategy may declare ``target_r`` (levels in R multiples; ``()`` = no fixed
    target). Otherwise levels come from the signal's ``range_width`` and the
    strategy parameters. Sharing this code is what stops paper/backtest drift:
    a "validated" Sharpe means nothing if live takes profit somewhere else.
    """
    sgn = 1 if side == "long" else -1
    targets: list[dict] = []
    r_levels = getattr(strategy, "target_r", None)
    r_unit = abs(price - stop)
    if r_levels is not None:
        if r_levels and r_unit > 0:
            remaining = 1.0
            for k, level in enumerate(r_levels):
                share = (
                    min(float(tp1_fraction), remaining)
                    if k < len(r_levels) - 1
                    else max(remaining, 0.0)
                )
                if share <= 0:
                    continue
                targets.append(
                    {
                        "price": price + sgn * float(level) * r_unit,
                        "fraction": share,
                        "label": f"tp{k + 1}",
                        "filled": False,
                    }
                )
                remaining -= share
        return targets
    if width > 0:
        targets = [
            {
                "price": price + sgn * width * float(strategy.params["tp1_range_mult"]),
                "fraction": float(tp1_fraction),
                "label": "tp1",
                "filled": False,
            },
            {
                "price": price + sgn * width * float(strategy.params["tp2_range_mult"]),
                "fraction": 1.0 - float(tp1_fraction),
                "label": "tp2",
                "filled": False,
            },
        ]
    return targets


# --------------------------------------------------------------------------- #
# bot
# --------------------------------------------------------------------------- #


@dataclass
class Decision:
    ts: str
    action: str
    reason: str
    symbol: str
    price: float | None = None
    qty: float | None = None
    equity: float | None = None
    regime: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "action": self.action,
            "reason": self.reason,
            "symbol": self.symbol,
            "price": self.price,
            "qty": self.qty,
            "equity": self.equity,
            "regime": self.regime,
            "details": self.details,
        }


class TradingBot:
    def __init__(
        self,
        config: Config,
        strategy: Strategy,
        feed: Feed,
        executor: Executor,
        *,
        symbol: str,
        root: str | Path = ".",
        notifier: Notifier | None = None,
        dry_run: bool = True,
        state: BotState | None = None,
    ) -> None:
        self.config = config
        self.strategy = strategy
        self.feed = feed
        self.executor = executor
        self.symbol = symbol
        self.root = Path(root)
        self.notifier = notifier or Notifier(
            config.alerts.telegram_token_env, config.alerts.telegram_chat_env, config.alerts.enabled
        )
        self.dry_run = dry_run

        paths = config.live.paths(self.root)
        self.state_dir = paths["state"]
        self.log_dir = paths["logs"]
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        slug = symbol.replace("/", "").replace(":", "_").lower()
        self.state_path = self.state_dir / f"live-{slug}-{config.timeframe}.json"
        self.breakers = CircuitBreakers(
            config.circuit_breakers, self.state_dir / "breakers.json"
        )
        self.state = state or BotState.load(self.state_path)
        if not self.state.symbol:
            self.state.symbol = symbol
        if self.state.equity <= 0:
            self.state.equity = float(config.risk.start_equity)
        self.decisions: list[Decision] = []
        self._warned: set[str] = set()
        bot_id = f"{slug}-{config.timeframe}-{strategy.name}"
        self.bot_id = bot_id
        self.portfolio = PortfolioGuard(
            PortfolioConfig(**vars(config.portfolio)), bot_id, root=self.root
        )
        #: The backtester can rest limit orders; the exchange adapter here still
        #: sends market orders. Running a limit backtest against market execution
        #: is a silent lie, so say it out loud once per process.
        self.execution_mismatch = str(getattr(config.costs, "order_type", "market")) != "market"
        if self.execution_mismatch and "execution-mismatch" not in self._warned:
            self._warned.add("execution-mismatch")
            log.warning(
                "backtest uses %r execution but the live adapter sends market orders — "
                "the measured edge is optimistic until limit execution is wired in",
                config.costs.order_type,
            )

        #: catalog step 26 — how much real capital this bot has *earned*
        self.scaling = ScalingLadder(
            config.scaling,
            bot_id,
            root=self.root,
            strategy=strategy.name,
            symbol=symbol,
            state_path=self.state_path,
        )
        #: how often to re-check that the exchange-side stop still exists
        self.stop_check_bars = int(getattr(config.live, "stop_check_bars", 12) or 0)
        self._bars_since_stop_check = 0
        self.reconciled: dict[str, Any] | None = None

    # -- persistence ------------------------------------------------------- #

    def save(self) -> None:
        self.state.save(self.state_path)
        self.breakers.save()

    def _log_decision(self, decision: Decision, *, console: bool = True) -> None:
        self.decisions.append(decision)
        day = decision.ts[:10]
        path = self.log_dir / f"decisions-{day}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(decision.to_dict(), default=str, ensure_ascii=False) + "\n")
        if not console:
            log.debug("%s %s %s", decision.action, self.symbol, decision.reason)
            return
        log_fn = log.warning if decision.action in ("halt", "error", "breaker") else log.info
        log_fn("%s %s %s @ %s (%s)", decision.action, self.symbol, decision.reason,
               f"{decision.price:,.4f}" if decision.price else "-", decision.regime)

    def _alert(self, level: str, title: str, body: str = "") -> None:
        self.notifier.send(level, title, body, dry_run=self.dry_run)

    # -- market view ------------------------------------------------------- #

    def _prepare(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        prepared = prepare_multi_timeframe(
            frame,
            higher_timeframe=self.config.higher_timeframe,
            fast=int(self.strategy.params["trend_ema_fast"]),
            slow=int(self.strategy.params["trend_ema_slow"]),
        )
        regimes = detect_regime(
            prepared,
            fast=int(self.strategy.params["trend_ema_fast"]),
            slow=int(self.strategy.params["trend_ema_slow"]),
            adx_min=max(15.0, float(self.strategy.params["adx_min"]) - 5.0),
        )
        signals = self.strategy.prepare(prepared)
        signals = signals.join(regimes[["regime", "trend_score"]], how="left")
        signals = signals.replace([np.inf, -np.inf], np.nan)
        return signals, regimes.iloc[-1]

    # -- position management ---------------------------------------------- #

    def _close(
        self, qty: float, price: float, reason: str, *, final: bool = False, ts: Any = None
    ) -> bool:
        pos = self.state.position
        if not pos:
            return False
        side = "sell" if pos["side"] == "long" else "buy"
        qty = min(qty, float(pos["qty"]))
        if qty <= 0:
            return False
        fill: Fill = self.executor.market_order(
            self.symbol,
            side,
            qty,
            ref_price=price,
            reason=reason,
            reduce_only=True,
            client_id=client_order_id(
                "exit", self.symbol, side, datetime.now(timezone.utc).isoformat(timespec="minutes")
            ),
        )
        sign = 1 if pos["side"] == "long" else -1
        pnl = (fill.price - float(pos["entry"])) * qty * sign - fill.fee
        pos["qty"] = float(pos["qty"]) - qty
        pos["realized"] = float(pos.get("realized", 0.0)) + pnl
        pos["fees"] = float(pos.get("fees", 0.0)) + fill.fee
        self.state.equity += pnl
        self.state.realized_pnl += pnl
        self.state.total_fees += fill.fee

        # every close is a first-class decision: the drift report pairs it with the
        # entry to measure holding time and win rate on real executions
        self._log_decision(
            Decision(
                (ts.isoformat() if hasattr(ts, "isoformat") else str(ts)) if ts is not None
                else datetime.now(timezone.utc).isoformat(),
                "exit", reason, self.symbol,
                fill.price, qty, self.state.equity, str(pos.get("regime") or ""),
                {"final": bool(final or pos["qty"] <= 1e-12), "pnl": round(pnl, 6),
                 "fee": round(fill.fee, 6), "entry": float(pos["entry"])},
            )
        )

        if final or pos["qty"] <= 1e-12:
            self.state.trades += 1
            if float(pos["realized"]) > 0:
                self.state.wins += 1
            self._alert(
                "trade",
                f"إغلاق {'شراء' if pos['side'] == 'long' else 'بيع'} {self.symbol}",
                f"reason: `{reason}`\nPnL: `{pos['realized']:+,.2f}`\n"
                f"equity: `{self.state.equity:,.2f}`",
            )
            try:
                self.executor.cancel_all(self.symbol)  # type: ignore[attr-defined]
            except Exception:
                pass
            self.state.position = None
        return True

    def _vol_multiplier(self, row: pd.Series, price: float) -> float:
        """Same volatility target as the backtester (never above 1.0)."""
        risk = self.config.risk
        if risk.sizing_mode != "vol_target":
            return 1.0
        atr = row.get("atr")
        if atr is None or not np.isfinite(float(atr)) or price <= 0:
            return 1.0
        bars_per_day = max(24.0 / max(self._bar_hours(), 1e-6), 1.0)
        daily_move = (float(atr) / price) * np.sqrt(bars_per_day)
        if daily_move <= 0:
            return risk.vol_max_mult
        return float(min(max(risk.vol_target_daily / daily_move, risk.vol_min_mult), risk.vol_max_mult))

    def _bar_hours(self) -> float:
        """Length of one bar in hours, from the configured timeframe."""
        from .data import timeframe_to_offset

        try:
            return max(float(timeframe_to_offset(self.config.timeframe).total_seconds()) / 3600.0, 1e-6)
        except Exception:  # unknown timeframe string: assume hourly
            return 1.0

    def _exit_horizon(self) -> int:
        bars_per_day = 24.0 / max(timeframe_to_offset(self.config.timeframe).total_seconds() / 3600.0, 1e-9)
        return int(self.strategy.exit_horizon(bars_per_day))

    def _open_risk(self) -> float:
        """Current open risk in quote currency (0 when flat)."""
        pos = self.state.position
        if not pos:
            return 0.0
        return abs(float(pos.get("entry", 0.0)) - float(pos.get("stop", 0.0))) * float(pos.get("qty") or 0.0)

    def _record_portfolio(self) -> None:
        try:
            self.portfolio.record(
                equity=self.state.equity,
                open_risk=self._open_risk(),
                in_position=self.state.position is not None,
                symbol=self.symbol,
                strategy=self.strategy.name,
            )
        except OSError as exc:  # a read-only FS must not stop trading
            log.warning("could not record portfolio state: %s", exc)

    # -- reconciliation & stop watchdog ------------------------------------ #

    def reconcile(self) -> dict[str, Any]:
        """Compare the persisted position with the exchange's book.

        Called once at start-up (before the first bar) so a lost order response or
        a stop that fired while the bot was down cannot turn into a ghost trade.
        """
        if self.dry_run or not hasattr(self.executor, "fetch_positions"):
            self.reconciled = {"verdict": "ok", "reason": "paper/dry-run: nothing to reconcile"}
            return self.reconciled
        try:
            positions = self.executor.fetch_positions()
        except Exception as exc:
            self.reconciled = {"verdict": "unknown", "reason": f"could not read positions: {exc}"}
            self._alert("warning", "تعذّرت مصالحة المراكز", f"`{exc}` — سيتابع البوت بلا تحقق")
            return self.reconciled

        exchange_qty = float(positions.get(self.symbol, 0.0))
        result = reconcile_position(self.state.position, exchange_qty)
        payload = result.to_dict()
        self.reconciled = payload

        if result.verdict == "halt":
            halt(self.state_dir, f"reconcile: {result.reason}")
            self._alert("error", "توقف: مركز مجهول على المنصة", f"`{result.reason}`")
            self._log_decision(
                Decision(
                    datetime.now(timezone.utc).isoformat(),
                    "halt",
                    result.reason,
                    self.symbol,
                    equity=self.state.equity,
                    details=payload,
                )
            )
        elif result.verdict == "clear-local":
            self.state.position = None
            self._alert("warning", "تصحيح: لا مركز على المنصة", f"`{result.reason}`")
            self._log_decision(
                Decision(
                    datetime.now(timezone.utc).isoformat(),
                    "reconcile",
                    result.reason,
                    self.symbol,
                    equity=self.state.equity,
                    details=payload,
                )
            )
        elif result.verdict == "adopt":
            pos = self.state.position or {}
            pos["qty"] = abs(exchange_qty)
            pos["side"] = "long" if exchange_qty > 0 else "short"
            self.state.position = pos
            self._alert("warning", "تصحيح الحجم من المنصة", f"`{result.reason}`")
        self.save()
        return payload

    def _verify_stop(self, pos: dict[str, Any]) -> None:
        """Re-place the protective stop if the exchange no longer has it."""
        if self.dry_run or not self.stop_check_bars:
            return
        order_id = pos.get("stop_order_id")
        if not order_id or not hasattr(self.executor, "order_status"):
            return
        status = self.executor.order_status(self.symbol, str(order_id))
        if not stop_is_gone(status):
            return

        self._alert(
            "warning",
            "أمر الوقف اختفى من المنصة",
            f"الحالة: `{status}` — إعادة إنشاء الأمر على `{pos.get('stop')}`",
        )
        try:
            new_id = self.executor.protective_stop(
                self.symbol,
                str(pos.get("side")),
                float(pos.get("qty") or 0.0),
                float(pos.get("stop") or 0.0),
                client_id=client_order_id(
                    "stop", self.symbol, str(pos.get("side")), datetime.now(timezone.utc).isoformat(timespec="hours")
                ),
            )
        except Exception as exc:
            self._alert("error", "فشل إعادة إنشاء أمر الوقف", f"`{exc}` — إغلاق المركز فوراً")
            self._close(float(pos.get("qty") or 0.0), float(pos.get("stop") or 0.0), "no-protective-stop", final=True)
            return
        if new_id:
            pos["stop_order_id"] = new_id
            self._log_decision(
                Decision(
                    datetime.now(timezone.utc).isoformat(),
                    "repair",
                    "protective stop re-placed",
                    self.symbol,
                    price=float(pos.get("stop") or 0.0),
                    equity=self.state.equity,
                    details={"old_status": status, "new_stop_id": new_id},
                )
            )
            self.save()

    def _manage(self, bar: pd.Series, row: pd.Series, ts: pd.Timestamp) -> bool:
        """Returns True if a position was closed this bar."""
        pos = self.state.position
        if not pos:
            return False
        pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
        self._bars_since_stop_check += 1
        if self.stop_check_bars and self._bars_since_stop_check >= self.stop_check_bars:
            self._bars_since_stop_check = 0
            self._verify_stop(pos)
            if not self.state.position:  # the watchdog had to flatten
                return True
            pos = self.state.position
        side = pos["side"]
        stop = float(pos["stop"])
        o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
        if self.config.costs.funding_carry:
            # A perp long pays when funding is positive; the exchange takes it from
            # the account every 8h. Paper mode must feel the same charge or the
            # rehearsal is free money that reality will not lend.
            rate = float(row.get("funding", np.nan)) if "funding" in row.index else float("nan")
            if not np.isfinite(rate) and "funding_apr" in row.index:
                apr = float(row.get("funding_apr", np.nan))
                rate = apr / (365.0 * 3.0) if np.isfinite(apr) else float("nan")
            if np.isfinite(rate) and rate:
                hours = self._bar_hours()
                charge = float(pos["qty"]) * c * (1 if side == "long" else -1) * rate * (hours / 8.0)
                self.state.equity -= charge
                pos["funding"] = float(pos.get("funding") or 0.0) + charge
                self.state.position = pos  # type: ignore[assignment]
        r_unit = float(pos.get("risk_per_unit") or 0.0) or 1e-9
        sign = 1 if side == "long" else -1
        favourable = h if sign > 0 else l
        pos["mfe_r"] = max(float(pos.get("mfe_r") or 0.0), (favourable - float(pos["entry"])) * sign / r_unit)

        gapped = (o <= stop) if side == "long" else (o >= stop)
        touched = (l <= stop) if side == "long" else (h >= stop)
        if gapped or touched:
            return self._close(float(pos["qty"]), o if gapped else stop,
                               "stop-gap" if gapped else "stop", ts=ts)

        for target in pos.get("targets", []):
            if target.get("filled"):
                continue
            hit = (h >= float(target["price"])) if side == "long" else (l <= float(target["price"]))
            if not hit:
                continue
            qty = float(pos["qty"]) * float(target["fraction"])
            if qty * c < self.config.risk.min_notional:
                continue
            self._close(qty, float(target["price"]), target.get("label", "tp"), ts=ts)
            target["filled"] = True
            if target.get("label") == "tp1" and self.config.risk.move_stop_to_be_after_tp1:
                pos = self.state.position
                if pos:
                    entry = float(pos["entry"])
                    buffer = 0.1 * float(pos.get("risk_per_unit", 0.0))
                    pos["stop"] = (
                        max(float(pos["stop"]), entry + buffer)
                        if side == "long"
                        else min(float(pos["stop"]), entry - buffer)
                    )
            break

        pos = self.state.position
        if pos and pos["qty"] > 1e-12 and self.config.risk.trailing_enabled:
            # Same rule as the backtester: tighten *after* this bar's stop/target
            # checks, so the bar's own high cannot both trail the stop and escape it.
            r_unit = float(pos.get("risk_per_unit") or 0.0) or 1e-9
            mfe_r = float(pos.get("mfe_r") or 0.0)
            if mfe_r >= self.config.risk.trailing_after_r:
                locked = (mfe_r - self.config.risk.trailing_gap_r) * r_unit
                candidate = float(pos["entry"]) + (1 if side == "long" else -1) * locked
                current = float(pos["stop"])
                if side == "long" and candidate > current:
                    pos["stop"] = candidate
                    self.state.position = pos  # type: ignore[assignment]
                elif side == "short" and candidate < current:
                    pos["stop"] = candidate
                    self.state.position = pos  # type: ignore[assignment]

        pos = self.state.position
        if pos and pos["qty"] > 1e-12:
            strat_exit = bool(row.get("exit_long" if side == "long" else "exit_short"))
            timed_out = int(pos.get("bars_held", 0)) >= int(self.strategy.exit_horizon())
            if strat_exit:
                return self._close(float(pos["qty"]), c, "strategy", final=True, ts=ts)
            if timed_out:
                return self._close(float(pos["qty"]), c, "time", final=True, ts=ts)
        return False

    # -- entry ------------------------------------------------------------- #

    def _entry(self, row: pd.Series, price: float, side: str, regime: str, ts: pd.Timestamp) -> bool:
        stop_raw = float(row.get("stop_long" if side == "long" else "stop_short", np.nan))
        if not np.isfinite(stop_raw):
            return False
        portfolio_mult = self.portfolio.risk_multiplier(float(self.config.risk.risk_per_trade))
        ladder_mult = self.scaling.multiplier()
        if ladder_mult <= 0:
            ladder = self.scaling.status()
            self._log_decision(
                Decision(
                    ts.isoformat(),
                    "blocked",
                    f"ladder stage '{ladder.get('stage')}' allows no real capital",
                    self.symbol,
                    price,
                    equity=self.state.equity,
                    regime=regime,
                    details={"ladder": ladder},
                )
            )
            return False
        risk_mult = portfolio_mult * ladder_mult * self._vol_multiplier(row, price)
        if risk_mult <= 0:
            self._log_decision(
                Decision(
                    ts.isoformat(),
                    "blocked",
                    "portfolio risk budget exhausted (5% ceiling)",
                    self.symbol,
                    price,
                    equity=self.state.equity,
                    regime=regime,
                    details={"portfolio": self.portfolio.snapshot()},
                )
            )
            return False
        sizing = size_position(
            equity=self.state.equity,
            entry=price,
            stop=stop_raw,
            side=side,
            cfg=self.config.risk,
            risk_multiplier=risk_mult,
        )
        if not sizing.ok:
            self._log_decision(
                Decision(ts.isoformat(), "reject", sizing.reject_reason, self.symbol, price, sizing.qty,
                         self.state.equity, regime, {"sizing": sizing.to_dict()})
            )
            return False

        order_side = "buy" if side == "long" else "sell"
        fill = self.executor.market_order(
            self.symbol,
            order_side,
            sizing.qty,
            ref_price=price,
            reason=str(row.get("reason") or f"{self.strategy.name}-entry"),
            client_id=client_order_id("entry", self.symbol, order_side, ts.isoformat()),
        )
        targets = plan_targets(
            price=fill.price,
            stop=sizing.stop,
            side=side,
            strategy=self.strategy,
            tp1_fraction=float(self.config.risk.tp1_fraction),
            width=float(row.get("range_width", np.nan) or 0.0),
        )

        self.state.equity -= fill.fee
        self.state.total_fees += fill.fee
        self.state.position = {
            "side": side,
            "qty": fill.qty,
            "initial_qty": fill.qty,
            "entry": fill.price,
            "stop": sizing.stop,
            "initial_stop": sizing.stop,
            "risk_per_unit": abs(fill.price - sizing.stop),
            "targets": targets,
            "bars_held": 0,
            "mfe_r": 0.0,
            "funding": 0.0,
            "opened_at": fill.ts,
            "reason": str(row.get("reason") or self.strategy.name),
            "realized": 0.0,
            "fees": fill.fee,
        }
        self.breakers.register_trade(ts)

        stop_id = None
        try:
            stop_id = self.executor.protective_stop(
                self.symbol,
                side,
                fill.qty,
                sizing.stop,
                client_id=client_order_id("stop", self.symbol, order_side, ts.isoformat()),
            )
        except Exception as exc:  # a missing protective stop is an emergency
            self._alert("error", "فشل وضع وقف الخسارة", f"`{exc}` — إغلاق المركز فوراً")
            self._log_decision(
                Decision(ts.isoformat(), "error", f"protective stop failed: {exc}", self.symbol,
                         price, fill.qty, self.state.equity, regime)
            )
            self._close(fill.qty, price, "no-protective-stop", final=True, ts=ts)
            return False
        if stop_id:
            self.state.position["stop_order_id"] = stop_id  # type: ignore[index]

        self._log_decision(
            Decision(
                ts.isoformat(), "entry", str(row.get("reason") or self.strategy.name),
                self.symbol, fill.price, fill.qty, self.state.equity, regime,
                {
                    "stop": round(sizing.stop, 8),
                    "targets": [round(t["price"], 8) for t in targets],
                    "risk_amount": round(sizing.risk_amount, 4),
                    "leverage": round(sizing.leverage, 3),
                    "ladder_multiplier": round(ladder_mult, 6),
                },
            )
        )
        self._alert(
            "trade",
            f"دخول {'شراء' if side == 'long' else 'بيع'} {self.symbol}",
            format_trade(side, self.symbol, fill.price, fill.qty, str(row.get("reason") or ""), self.state.equity)
            + f"\nstop: `{sizing.stop:,.4f}`",
        )
        return True

    # -- one cycle --------------------------------------------------------- #

    def step(self, *, now: datetime | pd.Timestamp | None = None, force: bool = False) -> Decision | None:
        ts_now = pd.Timestamp(now or datetime.now(timezone.utc))
        if ts_now.tzinfo is None:
            ts_now = ts_now.tz_localize("UTC")

        if is_halted(self.state_dir):
            decision = Decision(ts_now.isoformat(), "halt", "kill switch active (state/HALT)",
                                self.symbol, equity=self.state.equity)
            self._log_decision(decision)
            return decision

        try:
            frame = self.feed.history(self.symbol, self.config.timeframe, 600)
        except Exception as exc:
            decision = Decision(ts_now.isoformat(), "error", f"data unavailable: {exc}",
                                self.symbol, equity=self.state.equity)
            self._log_decision(decision)
            self._alert("error", "تعذّر جلب البيانات", f"`{exc}`")
            return decision

        if len(frame) < self.config.engine.warmup_bars + 10:
            return None

        signals, regime_row = self._prepare(frame)
        bar = signals.iloc[-1]
        ts = signals.index[-1]
        if not force and self.state.last_bar_ts == ts.isoformat():
            return None

        # ---- staleness guard: never trade on a dead feed ----------------- #
        if isinstance(self.feed, CcxtFeed):
            tf = timeframe_to_offset(self.config.timeframe)
            age = (pd.Timestamp.now(tz="UTC").floor(tf) - ts) / tf
            if age > int(self.config.live.max_bars_stale):
                if "stale" not in self._warned:
                    self._warned.add("stale")
                    self._log_decision(
                        Decision(ts.isoformat(), "error",
                                 f"stale data: last closed bar is {int(age)} bars old",
                                 self.symbol, equity=self.state.equity)
                    )
                    self._alert("warning", "بيانات قديمة", f"آخر شمعة مغلقة عمرها {int(age)} شمعة")
                return None

        # ---- breakers (mark to market) ---------------------------------- #
        mtm = self.state.equity
        if self.state.position:
            pos = self.state.position
            sign = 1 if pos["side"] == "long" else -1
            mtm += (float(bar["close"]) - float(pos["entry"])) * float(pos["qty"]) * sign
        for event in self.breakers.observe(ts, mtm):
            self._log_decision(
                Decision(ts.isoformat(), "breaker", event.reason, self.symbol,
                         float(bar["close"]), equity=mtm, regime=str(regime_row["regime"]),
                         details=event.to_dict())
            )
            self._alert("breaker", "دائرة أمان — إيقاف التداول", f"{event.reason}\nhalts until `{event.halt_until}`")
            if self.state.position:
                self._close(float(self.state.position["qty"]), float(bar["close"]), "breaker",
                            final=True, ts=ts)

        if hasattr(self.executor, "clock"):  # replay: fills carry the market's time
            self.executor.clock = lambda: ts.isoformat()

        # ---- manage ------------------------------------------------------ #
        closed = self._manage(bar, bar, ts)

        # ---- enter ------------------------------------------------------- #
        can_trade, why = self.breakers.can_trade(ts)
        regime = str(regime_row["regime"])
        if (
            not closed
            and self.state.position is None
            and can_trade
            and self.strategy.regime_ok(regime)
            and self.breakers.trades_today(ts) < self.config.risk.max_daily_trades
        ):
            side = None
            if bool(bar.get("sig_long")):
                side = "long"
            elif bool(bar.get("sig_short")) and self.config.engine.allow_short:
                side = "short"
            if side:
                self._entry(bar, float(bar["close"]), side, regime, ts)
        elif self.state.position is None and not can_trade:
            if "breaker" not in self._warned:
                self._warned.add("breaker")
                self._log_decision(
                    Decision(ts.isoformat(), "halt", why, self.symbol, float(bar["close"]),
                             equity=mtm, regime=regime)
                )

        self.state.last_bar_ts = ts.isoformat()
        self._record_portfolio()
        self.save()
        cycle = Decision(
            ts.isoformat(),
            "manage" if self.state.position else "idle",
            "cycle",
            self.symbol,
            float(bar["close"]),
            equity=round(mtm, 2),
            regime=regime,
            details={
                "in_position": self.state.position is not None,
                "available_to_trade": can_trade,
                "trades_today": self.breakers.trades_today(ts),
            },
        )
        # every cycle is journalled (audit trail), but only events are printed
        self._log_decision(cycle, console=False)
        return cycle

    # -- loop -------------------------------------------------------------- #

    def run(self, *, iterations: int | None = None, poll_seconds: int | None = None) -> dict[str, Any]:
        poll = float(poll_seconds if poll_seconds is not None else self.config.live.poll_seconds)
        executed = 0
        started = time.time()
        log.info(
            "bot start: %s %s %s (%s) source=%s dry_run=%s",
            self.symbol, self.config.timeframe, self.strategy.name,
            "paper" if self.dry_run else "LIVE", type(self.feed).__name__, self.dry_run,
        )
        self.reconcile()
        try:
            while True:
                decision = self.step()
                if decision is not None:
                    executed += 1
                if iterations is not None and executed >= iterations:
                    break
                if self.feed.exhausted:
                    break
                if not self.feed.advance():
                    break
                if isinstance(self.feed, CcxtFeed):
                    time.sleep(max(1.0, poll))
        except KeyboardInterrupt:  # pragma: no cover - interactive
            log.info("interrupted — state saved")
        finally:
            self.save()
        return {
            "cycles": executed,
            "elapsed_s": round(time.time() - started, 2),
            "state": self.state.summary(),
            "breakers": self.breakers.summary(),
            "decisions_logged": len(self.decisions),
        }


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #


@dataclass
class BotBundle:
    bot: TradingBot
    executor: Executor
    feed: Feed


def build_bot(
    config: Config,
    strategy: Strategy,
    *,
    symbol: str,
    source: str = "ccxt",
    data_path: str | Path | None = None,
    root: str | Path = ".",
    dry_run: bool = True,
    allow_live: bool = False,
    funding_path: str | Path | None = None,
) -> BotBundle:
    """Wire a feed + executor + bot from configuration."""
    root = Path(root)
    session = None
    if source == "ccxt":
        from .data import ExchangeSession

        key, secret = config.exchange.credentials()
        session = ExchangeSession(
            exchange_id=config.exchange.id,
            market_type=config.exchange.market_type,
            api_key=key,
            secret=secret,
            sandbox=config.exchange.sandbox,
        )
        ds = DataSource(
            source="ccxt",
            cache_dir=root / config.data.cache_dir,
            exchange=session,
            synthetic_seed=config.data.synthetic_seed,
            synthetic_bars=config.data.synthetic_bars,
        )
        feed: Feed = CcxtFeed(ds, poll_seconds=config.live.poll_seconds)
    elif source == "csv":
        from .data import read_csv, read_funding_csv

        path = Path(data_path) if data_path else root / "data" / "replay.csv"
        frame = read_csv(path)
        if funding_path:  # replay the funding bot through the live code path too
            from .data import attach_funding

            frame = attach_funding(frame, read_funding_csv(funding_path))
        feed = ReplayFeed(frame, warmup=config.engine.warmup_bars + 20)
    else:
        from .data import generate_synthetic

        df = generate_synthetic(
            bars=max(config.data.synthetic_bars, config.engine.warmup_bars + 400),
            timeframe=config.timeframe,
            seed=config.data.synthetic_seed,
            start_price=_price_for(symbol),
        )
        feed = ReplayFeed(df, warmup=config.engine.warmup_bars + 20)

    if not dry_run and not allow_live:
        raise RuntimeError("live trading requires allow_live=True (and an explicit CLI confirmation)")
    if session is None and not dry_run:  # live without an exchange session is nonsense
        raise RuntimeError("live trading requires the ccxt data source and API credentials")

    if session is not None:
        executor: Executor = CcxtExecutor(
            config, session, dry_run=dry_run, state_dir=root / config.live.state_dir
        )
    else:
        executor = PaperExecutor(config, root / config.live.state_dir / "paper-fills.jsonl")

    bot = TradingBot(
        config, strategy, feed, executor, symbol=symbol, root=root, dry_run=dry_run
    )
    return BotBundle(bot=bot, executor=executor, feed=feed)


def _price_for(symbol: str) -> float:
    from .data import _seed_price

    return _seed_price(symbol)
