"""Strategy registry — the "portfolio of bots" from catalog step 24.

Adding a strategy is one file + one dict entry. Every strategy is immediately
usable by the backtester, the validator, the scanner and the live runner, so a
new idea can only reach production after it has survived the same harness.
"""

from __future__ import annotations

from typing import Type

from .base import Strategy, StrategyDataError, TradePlan
from .breakout import BreakoutStrategy
from .funding import FundingStrategy
from .meanrev import MeanReversionStrategy
from .trend import TrendStrategy

REGISTRY: dict[str, Type[Strategy]] = {
    BreakoutStrategy.name: BreakoutStrategy,
    TrendStrategy.name: TrendStrategy,
    MeanReversionStrategy.name: MeanReversionStrategy,
    FundingStrategy.name: FundingStrategy,
}


def get_strategy(name: str, params: dict[str, float] | None = None) -> Strategy:
    key = (name or "").strip().lower()
    if key not in REGISTRY:
        raise KeyError(f"unknown strategy '{name}'. available: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[key](params)


def available() -> list[str]:
    return sorted(REGISTRY)


__all__ = [
    "Strategy",
    "TradePlan",
    "BreakoutStrategy",
    "TrendStrategy",
    "MeanReversionStrategy",
    "FundingStrategy",
    "StrategyDataError",
    "REGISTRY",
    "get_strategy",
    "available",
]
