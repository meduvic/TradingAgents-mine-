"""Helpers shared by the test-suite."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tflow.strategies.base import Strategy


def make_frame(closes, *, spread: float = 0.5, volume: float = 100.0) -> pd.DataFrame:
    """Build an OHLCV frame with a controlled close path."""
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes + spread,
            "low": closes - spread,
            "close": closes,
            "volume": np.full(len(closes), volume),
        },
        index=idx,
    )


class ScriptedStrategy(Strategy):
    """Emits signals at exact bar positions — isolates engine behaviour."""

    name = "scripted"
    allowed_regimes = ()

    def __init__(self, long_at=(), short_at=(), stop_distance=2.0, exit_long_at=(), time_exit=10):
        super().__init__({"time_exit_bars": time_exit})
        self.long_at = tuple(long_at)
        self.short_at = tuple(short_at)
        self.exit_long_at = tuple(exit_long_at)
        self.stop_distance = stop_distance

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self._empty_signals(df)
        out["range_width"] = 4.0
        idx = out.index
        if self.long_at:
            out.loc[idx[list(self.long_at)], "sig_long"] = True
        if self.short_at:
            out.loc[idx[list(self.short_at)], "sig_short"] = True
        if self.exit_long_at:
            out.loc[idx[list(self.exit_long_at)], "exit_long"] = True
        out["stop_long"] = out["close"] - self.stop_distance
        out["stop_short"] = out["close"] + self.stop_distance
        return out
