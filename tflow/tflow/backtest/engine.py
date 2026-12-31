"""Event-driven backtest engine (catalog steps 6–9, 13–18).

Execution model — deliberately pessimistic, because optimistic backtests are how
people lose real money:

* signals are evaluated on a **closed** bar and filled at the **next bar's open**
  (``engine.fill_on: next_open``) with slippage;
* fees are charged on both sides of every fill;
* when a bar's range touches both the stop and a target, the **stop** is assumed
  to have been hit first;
* gaps through the stop are filled at the open, not at the stop price;
* sizing uses *closed* equity, so a single bad trade cannot silently lever up the
  next one.

The engine also enforces circuit breakers, partial take-profits, break-even
stops, time exits and a maximum number of trades per day.

Performance note: the bar loop runs on pre-extracted numpy arrays. Touching
``DataFrame.iloc[i]`` per bar is ~50x slower (pandas 3 deep-copies ``attrs``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..config import Config
from ..data import normalize_ohlcv, prepare_multi_timeframe
from ..regime import detect as detect_regime
from ..risk import BreakerEvent, CircuitBreakers, Sizing, size_position
from ..strategies.base import Strategy

# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #


@dataclass
class Target:
    price: float
    fraction: float
    label: str
    filled: bool = False


@dataclass
class Position:
    side: str
    entry: float
    qty: float
    initial_qty: float
    stop: float
    initial_stop: float
    targets: list[Target]
    time_exit_bars: int
    reason: str
    entry_ts: pd.Timestamp
    entry_fee: float
    risk_per_unit: float
    bars_held: int = 0
    realized_pnl: float = 0.0
    fees: float = 0.0
    exit_prices: list[tuple[float, float]] = field(default_factory=list)
    mae_r: float = 0.0
    mfe_r: float = 0.0
    be_moved: bool = False
    trailed: bool = False
    #: funding carry actually charged while the position was open (+ = paid)
    funding: float = 0.0

    @property
    def sign(self) -> int:
        return 1 if self.side == "long" else -1

    def unrealized(self, price: float) -> float:
        return (price - self.entry) * self.qty * self.sign

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "entry": round(self.entry, 8),
            "qty": round(self.qty, 10),
            "stop": round(self.stop, 8),
            "targets": [
                {"price": round(t.price, 8), "label": t.label, "filled": t.filled} for t in self.targets
            ],
            "bars_held": self.bars_held,
            "realized_pnl": round(self.realized_pnl, 4),
            "entry_ts": self.entry_ts.isoformat(),
            "reason": self.reason,
        }


@dataclass
class Trade:
    side: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry: float
    exit: float
    qty: float
    pnl: float
    pnl_pct: float
    r_multiple: float
    fees: float
    bars_held: int
    entry_reason: str
    exit_reason: str
    mae_r: float
    mfe_r: float
    funding: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "entry_ts": self.entry_ts.isoformat(),
            "exit_ts": self.exit_ts.isoformat(),
            "entry": round(self.entry, 8),
            "exit": round(self.exit, 8),
            "qty": round(self.qty, 10),
            "pnl": round(self.pnl, 4),
            "pnl_pct": round(self.pnl_pct, 6),
            "r_multiple": round(self.r_multiple, 4),
            "fees": round(self.fees, 4),
            "bars_held": self.bars_held,
            "entry_reason": self.entry_reason,
            "exit_reason": self.exit_reason,
            "mae_r": round(self.mae_r, 4),
            "mfe_r": round(self.mfe_r, 4),
            "funding": round(self.funding, 4),
        }


@dataclass
class BacktestResult:
    symbol: str
    timeframe: str
    strategy: str
    params: dict[str, float]
    equity: pd.Series
    benchmark: pd.Series
    trades: list[Trade]
    events: list[dict[str, Any]]
    start_equity: float
    bars: int
    start: pd.Timestamp
    end: pd.Timestamp
    metrics: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def trade_dicts(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self.trades]

    def equity_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"equity": self.equity, "benchmark": self.benchmark.reindex(self.equity.index)}
        )


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #


def to_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Coerce anything datetime-ish to a tz-aware UTC Timestamp."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _volatility_multipliers(
    frame: pd.DataFrame,
    signals: pd.DataFrame,
    bars_per_day: float | None,
    mode: str,
    target_daily: float,
    min_mult: float,
    max_mult: float,
) -> np.ndarray | None:
    """Risk multiplier that keeps the *daily* swing of a position roughly constant.

    A 1.25 % risk on a quiet market and on a violent one are not the same bet: the
    second moves three times as far per day. This scales risk down when the typical
    daily range is above target — never up, because "volatility is low" is not a
    reason to bet more.
    """
    if mode != "vol_target":
        return None
    if "atr" in signals.columns:
        atr_series = signals["atr"].astype(float)
    else:  # a scripted or external strategy may not compute features itself
        from ..indicators import atr as _atr

        atr_series = _atr(frame).astype(float)
    per_day = float(bars_per_day or 24.0)
    daily_move = (atr_series / frame["close"].astype(float)) * np.sqrt(max(per_day, 1.0))
    ratio = target_daily / daily_move.replace(0.0, np.nan)
    mult = ratio.clip(lower=min_mult, upper=max_mult).fillna(max_mult)
    return np.asarray(mult.to_numpy(dtype=float))


def _bar_hours(index: pd.DatetimeIndex) -> float:
    """Length of one bar in hours (1.0 on 1h, 4.0 on 4h …)."""
    if index is None or len(index) < 3:
        return 1.0
    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return 1.0
    return max(float(deltas.dt.total_seconds().median()) / 3600.0, 1e-6)


def _funding_per_bar(
    frame: pd.DataFrame, bar_hours: float, fallback_pct_per_day: float
) -> np.ndarray | None:
    """Funding charge per bar for a **long of one unit** (short pays the negative).

    Returns ``None`` when the run has no funding information at all, which keeps
    spot backtests exactly as they were.
    """
    if "funding" in frame.columns:  # raw 8-hourly rate
        rate = frame["funding"].to_numpy(dtype=float)
        per_bar = rate * (bar_hours / 8.0)
    elif "funding_apr" in frame.columns:  # annualised fraction
        rate = frame["funding_apr"].to_numpy(dtype=float)
        per_bar = rate / (365.0 * 24.0 / bar_hours)
    elif fallback_pct_per_day:
        per_bar = np.full(len(frame), float(fallback_pct_per_day) * (bar_hours / 24.0))
    else:
        return None
    return np.where(np.isfinite(per_bar), per_bar, 0.0)


def _bars_per_day(index: pd.DatetimeIndex) -> float | None:
    """How many bars of this frame fit in a day (24 for 1h, 6 for 4h …)."""
    if index is None or len(index) < 3:
        return None
    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return None
    mode = deltas.mode()
    if mode.empty:
        return None
    seconds = float(mode.iloc[0].total_seconds())
    return 86_400.0 / seconds if seconds > 0 else None


class Backtester:
    def __init__(self, config: Config, strategy: Strategy, *, symbol: str = "SYNTH") -> None:
        self.config = config
        self.strategy = strategy
        self.symbol = symbol

    # -- public ------------------------------------------------------------ #

    def run(
        self,
        df: pd.DataFrame,
        *,
        start_equity: float | None = None,
        warmup_bars: int | None = None,
        breakers: CircuitBreakers | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        symbol: str | None = None,
    ) -> BacktestResult:
        cfg = self.config
        if symbol:
            self.symbol = symbol

        frame = normalize_ohlcv(df)
        # ``start`` limits *trading*, not indicator warm-up: the full frame is
        # kept so EMAs/ATR are warm at the first tradeable bar. That is what
        # makes walk-forward segments honest.
        if end is not None:
            frame = frame.loc[frame.index <= to_utc_timestamp(end)]
        if len(frame) < 40:
            raise ValueError("not enough bars to backtest (need at least 40)")

        if "htf_trend" not in frame.columns:
            frame = prepare_multi_timeframe(
                frame,
                higher_timeframe=cfg.higher_timeframe,
                fast=int(self.strategy.params["trend_ema_fast"]),
                slow=int(self.strategy.params["trend_ema_slow"]),
            )

        regimes = detect_regime(
            frame,
            fast=int(self.strategy.params["trend_ema_fast"]),
            slow=int(self.strategy.params["trend_ema_slow"]),
            adx_min=max(15.0, float(self.strategy.params["adx_min"]) - 5.0),
        )
        signals = self.strategy.prepare(frame)
        signals = signals.join(regimes[["regime", "trend_score"]], how="left")
        signals = signals.replace([np.inf, -np.inf], np.nan)

        warmup = int(warmup_bars if warmup_bars is not None else cfg.engine.warmup_bars)
        warmup = max(10, min(warmup, len(frame) - 10))
        loop_start = warmup
        if start is not None:
            loop_start = max(warmup, int(frame.index.searchsorted(to_utc_timestamp(start))))
        if loop_start >= len(frame) - 5:
            raise ValueError("start is too late: not enough bars left to trade")

        # --- extract the loop inputs once -------------------------------- #
        index = frame.index
        open_a = frame["open"].to_numpy(dtype=float)
        high_a = frame["high"].to_numpy(dtype=float)
        low_a = frame["low"].to_numpy(dtype=float)
        close_a = frame["close"].to_numpy(dtype=float)
        stop_long_a = signals["stop_long"].to_numpy(dtype=float)
        stop_short_a = signals["stop_short"].to_numpy(dtype=float)
        # writable copies: the cooldown mutes signals per bar
        sig_long_a = signals["sig_long"].fillna(False).to_numpy(dtype=bool).copy()
        sig_short_a = signals["sig_short"].fillna(False).to_numpy(dtype=bool).copy()
        exit_long_a = signals["exit_long"].fillna(False).to_numpy(dtype=bool)
        exit_short_a = signals["exit_short"].fillna(False).to_numpy(dtype=bool)
        bars_per_day = _bars_per_day(index)
        width_a = (
            signals["range_width"].to_numpy(dtype=float)
            if "range_width" in signals
            else np.full(len(frame), np.nan)
        )
        reason_a = signals["reason"].fillna("").astype(str).to_numpy()
        regime_a = signals["regime"].fillna("chop").astype(str).to_numpy()
        dates = index.date

        fees_pct = float(cfg.costs.fee_pct)
        slip = float(cfg.costs.slippage_pct)
        order_type = str(getattr(cfg.costs, "order_type", "market") or "market")
        maker_pct = float(getattr(cfg.costs, "maker_fee_pct", fees_pct))
        limit_offset = float(getattr(cfg.costs, "limit_offset_pct", 0.0) or 0.0)
        limit_wait = int(getattr(cfg.costs, "limit_wait_bars", 1) or 1)
        use_maker = order_type == "limit"

        # ---- funding carry (perpetuals pay to hold) ------------------------ #
        # The frame may carry the raw 8-hourly rate ("funding") or the annualised
        # one ("funding_apr"). A long pays when the rate is positive; a short is
        # paid. Ignoring this made every long look free and the funding bot's own
        # thesis invisible in its P&L.
        bar_hours = _bar_hours(index)
        funding_per_bar = (
            _funding_per_bar(frame, bar_hours, cfg.costs.funding_pct_per_day)
            if cfg.costs.funding_carry
            else None
        )
        equity_start = float(start_equity if start_equity is not None else cfg.risk.start_equity)

        vol_mult_a = _volatility_multipliers(
            frame, signals, bars_per_day, cfg.risk.sizing_mode,
            cfg.risk.vol_target_daily, cfg.risk.vol_min_mult, cfg.risk.vol_max_mult,
        )

        equity_values = np.full(len(frame), np.nan)
        cash = equity_start
        pos: Position | None = None
        pending_side: str | None = None
        pending_idx: int | None = None
        pending_limit: float | None = None
        pending_expires: int = 0
        trades: list[Trade] = []
        events: list[dict[str, Any]] = []
        breaker_events: list[BreakerEvent] = []
        halted_until: pd.Timestamp | None = None
        cooldown_until_idx = -1
        monthly_stop = False
        trades_today = 0
        current_day = None

        def record(event: str, ts: pd.Timestamp, **payload: Any) -> None:
            events.append({"ts": ts.isoformat(), "event": event, **payload})

        def close_position(
            ts: pd.Timestamp,
            price: float,
            fraction: float,
            reason: str,
            apply_slip: bool = True,
            bar_idx: int | None = None,
            maker: bool = False,
        ) -> None:
            nonlocal pos, cash, cooldown_until_idx
            assert pos is not None
            qty = pos.qty * fraction
            if qty <= 0:
                return
            fill = price * (1 - pos.sign * slip) if apply_slip else price
            fee = abs(fill * qty) * (maker_pct if (maker and use_maker) else fees_pct)
            pnl = (fill - pos.entry) * qty * pos.sign - fee
            cash += pnl
            pos.realized_pnl += pnl
            pos.fees += fee
            pos.qty -= qty
            pos.exit_prices.append((fill, qty))
            record("exit", ts, side=pos.side, price=round(fill, 8), qty=round(qty, 10), reason=reason)

            if pos.qty <= 1e-12:
                total_qty = sum(q for _, q in pos.exit_prices)
                avg_exit = sum(p * q for p, q in pos.exit_prices) / total_qty if total_qty else fill
                net = pos.realized_pnl - pos.funding
                r_mult = net / (pos.initial_qty * pos.risk_per_unit) if pos.risk_per_unit else 0.0
                trades.append(
                    Trade(
                        side=pos.side,
                        entry_ts=pos.entry_ts,
                        exit_ts=ts,
                        entry=pos.entry,
                        exit=avg_exit,
                        qty=pos.initial_qty,
                        pnl=net,
                        pnl_pct=net / max(abs(pos.entry * pos.initial_qty), 1e-9),
                        r_multiple=r_mult,
                        fees=pos.fees,
                        bars_held=pos.bars_held,
                        entry_reason=pos.reason,
                        exit_reason=reason,
                        mae_r=pos.mae_r,
                        mfe_r=pos.mfe_r,
                        funding=pos.funding,
                    )
                )
                pos = None
                if bar_idx is not None and reason.startswith("stop"):
                    pad = int(getattr(self.strategy, "cooldown_bars", 0) or 0)
                    if pad > 0:
                        cooldown_until_idx = bar_idx + pad

        def open_position(
            ts: pd.Timestamp, price: float, side: str, sig_idx: int, *, maker: bool = False
        ) -> None:
            nonlocal pos, cash, trades_today
            raw_stop = stop_long_a[sig_idx] if side == "long" else stop_short_a[sig_idx]
            if not np.isfinite(raw_stop):
                return
            risk_mult = float(vol_mult_a[sig_idx]) if vol_mult_a is not None else 1.0
            sizing: Sizing = size_position(
                equity=cash, entry=price, stop=float(raw_stop), side=side, cfg=cfg.risk,
                risk_multiplier=risk_mult,
            )
            if not sizing.ok:
                record("reject", ts, side=side, reason=sizing.reject_reason)
                return
            targets: list[Target] = []
            r_unit = abs(price - sizing.stop)
            r_levels = getattr(self.strategy, "target_r", None)
            width = float(width_a[sig_idx]) if np.isfinite(width_a[sig_idx]) else 0.0
            if r_levels is not None:
                # strategy-specific levels in R; an empty tuple means "no target —
                # let the thesis exit (funding normalisation, time stop) decide"
                if r_levels and r_unit > 0:
                    sgn = 1 if side == "long" else -1
                    fracs: list[float] = []
                    remaining = 1.0
                    for _ in r_levels[:-1]:
                        fracs.append(min(float(cfg.risk.tp1_fraction), remaining))
                        remaining -= fracs[-1]
                    fracs.append(max(remaining, 0.0))
                    targets = [
                        Target(price + sgn * float(r) * r_unit, fracs[k], f"tp{k + 1}")
                        for k, r in enumerate(r_levels)
                        if fracs[k] > 0
                    ]
            elif width > 0:
                sgn = 1 if side == "long" else -1
                t1 = width * float(self.strategy.params["tp1_range_mult"])
                t2 = width * float(self.strategy.params["tp2_range_mult"])
                targets = [
                    Target(price + sgn * t1, float(cfg.risk.tp1_fraction), "tp1"),
                    Target(price + sgn * t2, 1.0 - float(cfg.risk.tp1_fraction), "tp2"),
                ]
            # ---- cost filter: a target that cannot pay the round trip is noise ---- #
            min_edge = float(getattr(self.strategy, "min_edge_cost_mult", 0.0) or 0.0)
            if min_edge > 0 and targets:
                first_target = min(targets, key=lambda t: abs(t.price - price))
                edge = abs(first_target.price - price)
                round_trip = price * 2.0 * (fees_pct + slip)
                if edge < min_edge * round_trip:
                    record(
                        "reject",
                        ts,
                        side=side,
                        reason=(
                            f"edge {edge / price:.4%} < {min_edge:g}x round-trip cost "
                            f"{round_trip / price:.4%}"
                        ),
                    )
                    return

            fee = sizing.notional * (maker_pct if (maker and use_maker) else fees_pct)
            cash -= fee
            reason = reason_a[sig_idx] or side
            pos = Position(
                side=side,
                entry=price,
                qty=sizing.qty,
                initial_qty=sizing.qty,
                stop=sizing.stop,
                initial_stop=sizing.stop,
                targets=targets,
                time_exit_bars=int(self.strategy.exit_horizon(bars_per_day)),
                reason=str(reason),
                entry_ts=ts,
                entry_fee=fee,
                risk_per_unit=abs(price - sizing.stop),
                fees=fee,
            )
            trades_today += 1
            record(
                "entry",
                ts,
                side=side,
                price=round(price, 8),
                qty=round(sizing.qty, 10),
                stop=round(sizing.stop, 8),
                reason=str(reason),
                risk_pct=round(sizing.risk_amount / max(cash, 1e-9), 5),
            )

        for i in range(loop_start, len(frame)):
            ts = index[i]
            o, h, l, c = open_a[i], high_a[i], low_a[i], close_a[i]

            if current_day != dates[i]:
                current_day = dates[i]
                trades_today = 0

            # ---- 0. honour the post-stop cooldown ---------------------------- #
            if cooldown_until_idx > i:
                sig_long_a[i] = False
                sig_short_a[i] = False

            # ---- 1. fill a pending entry at this bar's open ------------------ #
            if pending_side is not None and pos is None:
                side = pending_side
                can_trade = halted_until is None or ts >= halted_until
                if use_maker and pending_limit is not None:
                    touched = (l <= pending_limit) if side == "long" else (h >= pending_limit)
                    if touched and not monthly_stop and can_trade:
                        open_position(ts, float(pending_limit), side, int(pending_idx), maker=True)
                        pending_side = None
                        pending_idx = None
                        pending_limit = None
                    elif i >= pending_expires:
                        # The market never came back to us: a missed trade is a
                        # real outcome of resting orders, not something to hide.
                        record("missed", ts, side=side, limit=round(float(pending_limit), 8))
                        pending_side = None
                        pending_idx = None
                        pending_limit = None
                else:
                    entry = o * (1 + slip) if side == "long" else o * (1 - slip)
                    if not monthly_stop and can_trade:
                        open_position(ts, entry, side, int(pending_idx))
                    pending_side = None
                    pending_idx = None

            # ---- 2. manage the open position intrabar ---------------------- #
            if pos is not None:
                pos.bars_held += 1
                if funding_per_bar is not None:
                    charge = pos.qty * c * pos.sign * funding_per_bar[i]
                    if charge:
                        cash -= charge
                        pos.funding += charge
                r_unit = pos.risk_per_unit if pos.risk_per_unit else 1e-9
                favorable = h if pos.side == "long" else l
                adverse = l if pos.side == "long" else h
                pos.mfe_r = max(pos.mfe_r, (favorable - pos.entry) * pos.sign / r_unit)
                pos.mae_r = min(pos.mae_r, (adverse - pos.entry) * pos.sign / r_unit)

                # gap through the stop -> fill at the open (worse than the stop)
                gapped = (o <= pos.stop) if pos.side == "long" else (o >= pos.stop)
                if gapped:
                    close_position(ts, o, 1.0, "stop-gap", bar_idx=i)
                elif (l <= pos.stop) if pos.side == "long" else (h >= pos.stop):
                    close_position(ts, pos.stop, 1.0, "stop", bar_idx=i)
                else:
                    for t in pos.targets:
                        if t.filled or pos.qty <= 1e-12:
                            continue
                        hit = (h >= t.price) if pos.side == "long" else (l <= t.price)
                        if not hit:
                            continue
                        close_position(
                            ts, t.price, min(t.fraction, 1.0), t.label, apply_slip=False, maker=True
                        )
                        t.filled = True
                        if t.label == "tp1" and cfg.risk.move_stop_to_be_after_tp1 and pos is not None:
                            # break-even *after fees*: entry +/- 10 % of 1R, so a
                            # flat market cannot stop the trade out for nothing
                            buffer = 0.1 * pos.risk_per_unit
                            pos.stop = (
                                max(pos.stop, pos.entry + buffer)
                                if pos.side == "long"
                                else min(pos.stop, pos.entry - buffer)
                            )
                            pos.be_moved = True

                if pos is None and cooldown_until_idx > i:
                    # stopped out this bar: any entry armed earlier is void
                    pending_side = None
                    pending_idx = None

                if pos is not None and cfg.risk.trailing_enabled:
                    # The trail is applied *after* this bar's stop/target checks, so the
                    # bar's own high cannot both tighten the stop and escape it.
                    if pos.mfe_r >= cfg.risk.trailing_after_r:
                        locked = (pos.mfe_r - cfg.risk.trailing_gap_r) * pos.risk_per_unit
                        candidate = pos.entry + pos.sign * locked
                        pos.stop = (
                            max(pos.stop, candidate) if pos.side == "long" else min(pos.stop, candidate)
                        )
                        pos.trailed = True

                if pos is not None:
                    strat_exit = bool(exit_long_a[i] if pos.side == "long" else exit_short_a[i])
                    timed_out = pos.bars_held >= pos.time_exit_bars
                    if strat_exit and pos.bars_held >= 1:
                        close_position(ts, c, 1.0, "strategy")
                    elif timed_out:
                        close_position(ts, c, 1.0, "time")

            # ---- 3. mark to market ----------------------------------------- #
            mtm = cash + (pos.unrealized(c) if pos is not None else 0.0)
            equity_values[i] = mtm

            # ---- 4. circuit breakers --------------------------------------- #
            if cfg.circuit_breakers.enabled and not monthly_stop and breakers is not None:
                for ev in breakers.observe(ts, mtm):
                    breaker_events.append(ev)
                    record(
                        "circuit_breaker",
                        ts,
                        level=ev.level,
                        drawdown=ev.drawdown,
                        halt_until=ev.halt_until,
                    )
                    if ev.level == "monthly":
                        monthly_stop = True
                    halted_until = to_utc_timestamp(ev.halt_until) if ev.halt_until else None
                    if pos is not None:
                        close_position(ts, c, 1.0, "breaker")
                        equity_values[i] = cash

            # ---- 5. new signal at the close --------------------------------- #
            if pos is None and not monthly_stop and i < len(frame) - 1 and cooldown_until_idx <= i:
                can_trade = halted_until is None or ts >= halted_until
                regime_ok = self.strategy.regime_ok(str(regime_a[i]))
                if can_trade and regime_ok and trades_today < cfg.risk.max_daily_trades:
                    side = None
                    if sig_long_a[i]:
                        side = "long"
                    elif sig_short_a[i] and cfg.engine.allow_short:
                        side = "short"
                    if side is not None:
                        if cfg.engine.fill_on == "close":
                            entry = c * (1 + slip) if side == "long" else c * (1 - slip)
                            open_position(ts, entry, side, i)
                            equity_values[i] = cash if pos is None else cash + pos.unrealized(c)
                        else:
                            pending_side, pending_idx = side, i
                            if use_maker:
                                offset = c * limit_offset
                                pending_limit = c - offset if side == "long" else c + offset
                                pending_expires = i + limit_wait

        # ---- close anything left at the end -------------------------------- #
        last_ts = index[-1]
        if pos is not None:
            close_position(last_ts, float(close_a[-1]), 1.0, "end")
        equity_values[-1] = cash

        equity_series = pd.Series(equity_values, index=index, dtype=float)
        equity_series = equity_series.ffill().bfill().fillna(equity_start)
        equity_series = equity_series.loc[index[loop_start]:]
        benchmark = self._benchmark(close_a, index, loop_start, equity_start)

        result = BacktestResult(
            symbol=self.symbol,
            timeframe=cfg.timeframe,
            strategy=self.strategy.name,
            params=dict(self.strategy.params),
            equity=equity_series,
            benchmark=benchmark,
            trades=trades,
            events=events,
            start_equity=equity_start,
            bars=len(frame) - loop_start,
            start=index[loop_start],
            end=last_ts,
            meta={
                "fee_pct": fees_pct,
                "slippage_pct": slip,
                "order_type": order_type,
                "sizing_mode": cfg.risk.sizing_mode,
                "maker_fee_pct": maker_pct if use_maker else None,
                "missed_entries": sum(1 for e in events if e["event"] == "missed"),
                "funding_charged": bool(funding_per_bar is not None),
                "funding_total": round(sum(t.funding for t in trades), 4),
                "warmup_bars": warmup,
                "loop_start": loop_start,
                "allowed_regimes": list(self.strategy.allowed_regimes),
                "breaker_events": [e.to_dict() for e in breaker_events],
            },
        )
        from .metrics import compute_metrics  # local import avoids a cycle

        result.metrics = compute_metrics(
            result.equity,
            trades,
            timeframe=cfg.timeframe,
            start_equity=equity_start,
            benchmark=benchmark,
        )
        return result

    # -- helpers ------------------------------------------------------------ #

    @staticmethod
    def _benchmark(close: np.ndarray, index: pd.DatetimeIndex, loop_start: int, start_equity: float) -> pd.Series:
        window = close[loop_start:]
        if window.size == 0:
            return pd.Series(dtype=float)
        return pd.Series(start_equity * window / window[0], index=index[loop_start:])


def run_backtest(
    config: Config,
    df: pd.DataFrame,
    strategy: Strategy,
    *,
    symbol: str = "SYNTH",
    **kwargs: Any,
) -> BacktestResult:
    return Backtester(config, strategy, symbol=symbol).run(df, **kwargs)


def combine_equity(results: Iterable[BacktestResult]) -> pd.Series:
    """Average-normalised equity across symbols/strategies (for portfolio views)."""
    frames = [r.equity / r.start_equity for r in results]
    if not frames:
        return pd.Series(dtype=float)
    joined = pd.concat(frames, axis=1).sort_index().ffill().fillna(1.0)
    return joined.mean(axis=1)
