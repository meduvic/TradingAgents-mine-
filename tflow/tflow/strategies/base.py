"""Strategy interface.

A strategy never talks to an exchange and never decides position size. It turns
market data into three things per bar:

* ``sig_long`` / ``sig_short`` — entry signals (evaluated on the **closed** bar)
* ``stop_long`` / ``stop_short`` — the protective stop that defines 1R
* ``exit_long`` / ``exit_short`` — optional strategy-specific exits

The engine owns stops, targets, fees, sizing and safety. Keeping that split is
what makes every strategy testable in exactly the same harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..config import DEFAULT_PARAMS


@dataclass
class TradePlan:
    """A fully specified entry, produced by the engine (not the strategy)."""

    side: str                      # "long" | "short"
    entry: float
    stop: float
    qty: float
    targets: list[dict[str, float]] = field(default_factory=list)
    time_exit_bars: int = 10
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def risk_per_unit(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def notional(self) -> float:
        return self.entry * self.qty


class StrategyDataError(ValueError):
    """Raised when a strategy needs a data column the frame does not carry."""


class Strategy(ABC):
    """Base class for all strategies."""

    name: ClassVar[str] = "base"
    description: ClassVar[str] = ""
    #: regimes this strategy is allowed to trade in (empty = any)
    allowed_regimes: ClassVar[tuple[str, ...]] = ()
    #: extra data columns beyond OHLCV that ``prepare`` needs
    requires: ClassVar[tuple[str, ...]] = ()
    #: force-exit horizon in bars; ``None`` -> use params["time_exit_bars"].
    #: A carry/positioning thesis lives for days, a breakout for hours.
    time_exit_bars: ClassVar[int | None] = None
    #: horizon in *days* — preferred over ``time_exit_bars`` because a 7-day
    #: funding trade means 168 bars on 1h and 42 on 4h, not "168 bars" either way.
    time_exit_days: ClassVar[float | None] = None
    #: take-profit levels in R multiples; when set they replace the range-based
    #: targets. ``None`` -> params["tp1_range_mult"] / ["tp2_range_mult"].
    target_r: ClassVar[tuple[float, ...] | None] = None
    #: minimum distance to the first target, measured in round-trip costs.
    #: Below it the trade is a donation to the exchange: 4.0 means "I only take
    #: trades whose first target covers at least 4x fees+slippage".
    min_edge_cost_mult: ClassVar[float] = 0.0
    #: bars to wait after a stop-out before taking a new signal (0 = immediate).
    #: Stops in a cascade come in clusters; re-entering every bar is how a bot
    #: bleeds. A cooldown is cheaper than a smarter entry.
    cooldown_bars: ClassVar[int] = 0

    def exit_horizon(self, bars_per_day: float | None = None) -> int:
        """Bars after which the engine force-closes a position.

        ``bars_per_day`` comes from the data (or the configured timeframe); when
        the strategy declares ``time_exit_days`` the horizon follows the bar size
        instead of silently meaning 28 days on a 4h chart.
        """
        if self.time_exit_days is not None and bars_per_day:
            return max(1, int(round(float(self.time_exit_days) * float(bars_per_day))))
        if self.time_exit_bars is not None:
            return int(self.time_exit_bars)
        return int(self.params["time_exit_bars"])

    def __init__(self, params: dict[str, float] | None = None) -> None:
        merged = dict(DEFAULT_PARAMS)
        merged.update(params or {})
        self.params = merged

    # -- required ---------------------------------------------------------- #

    @abstractmethod
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with signal/stop/exit columns added."""

    # -- helpers ----------------------------------------------------------- #

    def _empty_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["sig_long"] = False
        out["sig_short"] = False
        out["exit_long"] = False
        out["exit_short"] = False
        out["stop_long"] = np.nan
        out["stop_short"] = np.nan
        out["reason"] = ""
        return out

    def regime_ok(self, regime: str) -> bool:
        return not self.allowed_regimes or regime in self.allowed_regimes

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r}>"


def apply_regime_filter(signals: pd.DataFrame, regimes: pd.Series) -> pd.DataFrame:
    """Blank out signals in regimes the strategy must not trade."""
    out = signals.copy()
    chop = regimes.reindex(out.index).eq("chop")
    # strategies are filtered by their own allowed_regimes via the engine; this
    # helper is used by the scanner and by walk-forward reports.
    out.loc[chop.fillna(True), ["sig_long", "sig_short"]] = False
    return out
