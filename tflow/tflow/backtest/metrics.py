"""Performance metrics and the go/no-go scorecard (catalog step 8).

The catalog's acceptance table is encoded in :data:`TARGETS` and evaluated by
:func:`scorecard`, so every backtest answers one question: *does this strategy
still deserve to exist?*
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..data import TIMEFRAME_MINUTES

TRADING_DAYS = 365.0  # crypto trades every day


def bars_per_year(timeframe: str) -> float:
    minutes = TIMEFRAME_MINUTES.get(timeframe, 60)
    return TRADING_DAYS * 24 * 60 / minutes


TARGETS: dict[str, dict[str, Any]] = {
    "total_return_pct": {"op": ">", "value": 1.0, "label": "عائد إجمالي > 1%"},
    "max_drawdown_pct": {"op": "<", "value": 20.0, "label": "أقصى تراجع < 20%"},
    "sharpe": {"op": ">", "value": 1.0, "label": "شارب > 1.0"},
    "win_rate_pct": {"op": "between", "value": (30.0, 60.0), "label": "نسبة الفوز 30–60%"},
    "profit_factor": {"op": ">", "value": 1.3, "label": "عامل الربح > 1.3"},
    "num_trades": {"op": ">", "value": 10, "label": "عدد صفقات كافٍ إحصائياً"},
}


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den == 0 or not np.isfinite(den):
        return default
    value = num / den
    return float(value) if np.isfinite(value) else default


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Return (max drawdown as a positive fraction, longest underwater bars)."""
    if equity.empty:
        return 0.0, 0
    peak = equity.cummax()
    dd = equity / peak - 1.0
    mdd = float(-dd.min()) if len(dd) else 0.0
    underwater = (dd < -1e-12).astype(int)
    longest = run = 0
    for flag in underwater:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return mdd, int(longest)


def ulcer_index(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    dd = (equity / equity.cummax() - 1.0) * 100
    return float(np.sqrt(np.mean(np.square(dd))))


def compute_metrics(
    equity: pd.Series,
    trades: Sequence[Any],
    *,
    timeframe: str = "1h",
    start_equity: float | None = None,
    benchmark: pd.Series | None = None,
    risk_free: float = 0.0,
) -> dict[str, Any]:
    equity = pd.Series(equity).dropna()
    if equity.empty:
        return {}
    start_equity = float(start_equity if start_equity is not None else equity.iloc[0])
    ppy = bars_per_year(timeframe)

    rets = equity.pct_change().dropna()
    total_return = float(equity.iloc[-1] / start_equity - 1.0)
    bars = max(len(equity) - 1, 1)
    years = bars / ppy if ppy else 0.0
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 and total_return > -1 else 0.0

    vol = float(rets.std(ddof=0) * math.sqrt(ppy)) if len(rets) > 2 else 0.0
    rf_per_bar = risk_free / ppy
    excess = rets - rf_per_bar
    sharpe = _safe_div(float(excess.mean()) * ppy, float(excess.std(ddof=0)) * math.sqrt(ppy)) if len(excess) > 2 else 0.0
    downside = excess[excess < 0]
    sortino = (
        _safe_div(float(excess.mean()) * ppy, float(downside.std(ddof=0)) * math.sqrt(ppy))
        if len(downside) > 2
        else 0.0
    )

    mdd, dd_bars = max_drawdown(equity)
    calmar = _safe_div(cagr, mdd)
    recovery = _safe_div(total_return, mdd)

    pnls = np.array([float(getattr(t, "pnl", 0.0)) for t in trades], dtype=float)
    rs = np.array([float(getattr(t, "r_multiple", 0.0)) for t in trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    gross_win = float(wins.sum()) if wins.size else 0.0
    gross_loss = float(-losses.sum()) if losses.size else 0.0
    win_rate = _safe_div(float(wins.size), float(pnls.size)) * 100.0 if pnls.size else 0.0
    profit_factor = _safe_div(gross_win, gross_loss, default=float("inf") if gross_win > 0 else 0.0)
    expectancy = float(pnls.mean()) if pnls.size else 0.0
    expectancy_r = float(rs.mean()) if rs.size else 0.0
    avg_bars = float(np.mean([getattr(t, "bars_held", 0) for t in trades])) if trades else 0.0

    # exposure: share of bars with a position implied by trade durations
    exposure = min(1.0, (sum(getattr(t, "bars_held", 0) for t in trades)) / bars) if bars else 0.0

    bench_total = None
    alpha = None
    if benchmark is not None and len(benchmark.dropna()) > 1:
        b = pd.Series(benchmark).dropna().reindex(equity.index).ffill().dropna()
        if len(b) > 1:
            bench_total = float(b.iloc[-1] / b.iloc[0] - 1.0)
            alpha = total_return - bench_total

    streak_win, streak_loss = _streaks(pnls)

    metrics: dict[str, Any] = {
        "start_equity": round(start_equity, 2),
        "end_equity": round(float(equity.iloc[-1]), 2),
        "total_return_pct": round(total_return * 100, 3),
        "cagr_pct": round(cagr * 100, 3),
        "volatility_annual_pct": round(vol * 100, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown_pct": round(mdd * 100, 3),
        "max_drawdown_bars": dd_bars,
        "calmar": round(calmar, 3),
        "recovery_factor": round(recovery, 3),
        "ulcer_index": round(ulcer_index(equity), 3),
        "num_trades": int(pnls.size),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else None,
        "expectancy": round(expectancy, 4),
        "expectancy_r": round(expectancy_r, 4),
        "avg_win": round(float(wins.mean()), 4) if wins.size else 0.0,
        "avg_loss": round(float(losses.mean()), 4) if losses.size else 0.0,
        "largest_win": round(float(pnls.max()), 4) if pnls.size else 0.0,
        "largest_loss": round(float(pnls.min()), 4) if pnls.size else 0.0,
        "gross_profit": round(gross_win, 2),
        "gross_loss": round(gross_loss, 2),
        "fees_paid": round(float(sum(getattr(t, "fees", 0.0) for t in trades)), 4),
        "avg_bars_held": round(avg_bars, 2),
        "exposure_pct": round(exposure * 100, 2),
        "max_consecutive_wins": streak_win,
        "max_consecutive_losses": streak_loss,
        "trades_per_month": round(pnls.size / max(years * 12, 1e-9), 2) if years else 0.0,
        "buy_hold_return_pct": round(bench_total * 100, 3) if bench_total is not None else None,
        "alpha_vs_buy_hold_pct": round(alpha * 100, 3) if alpha is not None else None,
        "period_start": equity.index[0].isoformat(),
        "period_end": equity.index[-1].isoformat(),
        "bars": bars,
    }
    metrics["profit_factor"] = (
        round(profit_factor, 3) if np.isfinite(profit_factor) else None
    )
    return metrics


def _streaks(pnls: np.ndarray) -> tuple[int, int]:
    best_win = best_loss = cur_win = cur_loss = 0
    for p in pnls:
        if p > 0:
            cur_win += 1
            cur_loss = 0
        elif p < 0:
            cur_loss += 1
            cur_win = 0
        best_win = max(best_win, cur_win)
        best_loss = max(best_loss, cur_loss)
    return best_win, best_loss


def _check(metric: float | None, rule: dict[str, Any]) -> bool:
    if metric is None:
        return False
    op, value = rule["op"], rule["value"]
    if op == ">":
        return metric > value
    if op == "<":
        return metric < value
    if op == "between":
        lo, hi = value
        return lo <= metric <= hi
    return False


def scorecard(metrics: dict[str, Any], targets: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Evaluate the catalog's acceptance table and return a pass/fail verdict."""
    targets = targets or TARGETS
    checks = []
    for key, rule in targets.items():
        actual = metrics.get(key)
        passed = _check(actual, rule)
        checks.append(
            {
                "metric": key,
                "label": rule["label"],
                "actual": actual,
                "rule": f"{rule['op']} {rule['value']}",
                "passed": passed,
            }
        )
    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "checks": checks,
        "passed": passed_count,
        "total": len(checks),
        "verdict": "pass" if passed_count == len(checks) else "fail",
        "score": round(passed_count / len(checks), 3),
    }
