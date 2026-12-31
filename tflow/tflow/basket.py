"""Many bots, one curve: does diversification actually buy anything?

A single bot on a single asset has one drawdown history. Put two weakly correlated
bots side by side and the *portfolio* drawdown is usually smaller than either —
that is the only free lunch in this business, and like every free lunch it has to
be checked rather than assumed.

This module answers one narrow, honest question: given several independently
tested (asset, timeframe, strategy) combinations, what does an equal-weight daily
portfolio of them look like — return, drawdown, Sharpe, and how correlated the
members really were?

It is deliberately **not** a new risk engine: each member runs with the same
per-trade risk as always, and the 5 % portfolio ceiling still lives in
:mod:`tflow.portfolio`. What changes here is only how the *curves* combine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .backtest.engine import run_backtest
from .backtest.metrics import compute_metrics
from .config import Config
from .strategies import get_strategy


@dataclass
class Member:
    symbol: str
    timeframe: str
    strategy: str
    frame: pd.DataFrame
    funding: pd.Series | None = None


def _daily_returns(result: Any) -> pd.Series:
    """Daily equity returns of one member (resampled, not rescaled)."""
    equity = result.equity.dropna()
    if equity.empty:
        return pd.Series(dtype=float)
    daily = equity.resample("1D").last().ffill().dropna()
    return daily.pct_change().dropna()


def basket_backtest(
    config: Config,
    members: Iterable[Member],
    *,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run each member, then combine their daily returns into one curve."""
    runs: dict[str, dict[str, Any]] = {}
    returns: dict[str, pd.Series] = {}
    curves: dict[str, pd.Series] = {}

    for member in members:
        name = f"{member.strategy}@{member.symbol}:{member.timeframe}"
        cfg = config.with_overrides(symbols=[member.symbol], timeframe=member.timeframe)
        frame = member.frame
        if member.funding is not None:
            from .data import attach_funding

            frame = attach_funding(frame, member.funding)
        try:
            result = run_backtest(
                cfg, frame, get_strategy(member.strategy, cfg.strategy.params), symbol=member.symbol
            )
        except Exception as exc:  # one broken member must not kill the basket
            runs[name] = {"error": str(exc)}
            continue
        runs[name] = {
            "symbol": member.symbol,
            "timeframe": member.timeframe,
            "strategy": member.strategy,
            "metrics": result.metrics,
        }
        returns[name] = _daily_returns(result)
        curves[name] = result.equity

    usable = {k: v for k, v in returns.items() if len(v) > 10}
    if not usable:
        return {"error": "no member produced a usable equity curve", "members": runs}

    # --- weights: equal by default, normalised over what actually ran --------- #
    if weights:
        total = sum(max(0.0, weights.get(k, 0.0)) for k in usable)
        w = {k: (max(0.0, weights.get(k, 0.0)) / total if total else 1 / len(usable)) for k in usable}
    else:
        w = {k: 1.0 / len(usable) for k in usable}

    panel = pd.DataFrame(usable).sort_index().fillna(0.0)
    portfolio_ret = sum(panel[k] * w[k] for k in usable)
    equity = float(config.risk.start_equity) * (1.0 + portfolio_ret).cumprod()
    equity.index.name = "timestamp"

    metrics = compute_metrics(
        equity, [], timeframe="1d", start_equity=float(config.risk.start_equity)
    )

    corr = panel.corr() if panel.shape[1] > 1 else pd.DataFrame([[1.0]], index=panel.columns, columns=panel.columns)
    member_dd = {
        k: float(((v / v.cummax()) - 1.0).min() * 100.0)
        for k, v in curves.items()
        if not v.dropna().empty
    }

    return {
        "members": runs,
        "weights": {k: round(v, 4) for k, v in w.items()},
        "metrics": metrics,
        "equity": equity,
        "correlation": corr,
        "member_drawdowns_pct": {k: round(v, 2) for k, v in member_dd.items()},
        "worst_member_drawdown_pct": round(min(member_dd.values()), 2) if member_dd else None,
        "diversification": {
            "portfolio_drawdown_pct": round(float(metrics.get("max_drawdown_pct") or 0.0), 2),
            "worst_member_drawdown_pct": round(min(member_dd.values()), 2) if member_dd else None,
            "average_pair_correlation": round(
                float(corr.where(~np.eye(len(corr), dtype=bool)).stack().mean()), 3
            )
            if len(corr) > 1
            else None,
            "tradeable_days": int(len(panel)),
            "start": panel.index[0].isoformat() if len(panel) else None,
            "end": panel.index[-1].isoformat() if len(panel) else None,
        },
    }
