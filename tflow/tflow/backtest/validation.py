"""Anti-overfitting: out-of-sample, walk-forward, permutation and Monte-Carlo
(catalog step 9).

The catalog is blunt about this: *if the results look too good to be true, they
are*. Every check here is designed to take a pretty equity curve and try to break
it before real money does.

* **Out-of-sample** — optimise on the first part, judge on the last part.
* **Walk-forward** — repeat that on rolling windows; a strategy that only works
  in one window is a coincidence with a logo.
* **Permutation** — destroy the serial structure of returns (shuffle them) and
  re-run. If the shuffled markets produce similar results, the edge was noise.
* **Monte-Carlo trades** — bootstrap the trade sequence to see the range of
  drawdowns the *same* edge could have produced.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..config import Config
from ..data import normalize_ohlcv
from ..strategies import get_strategy
from .engine import run_backtest
from .metrics import compute_metrics

#: Small, deliberately coarse grids. Wide grids are how overfitting happens.
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "breakout": {
        "donchian": [15, 20, 30],
        "volume_mult": [1.2, 1.5, 2.0],
        "adx_min": [18, 25],
        "squeeze_lookback": [3, 6],
    },
    "trend": {
        "trend_ema_fast": [20, 34, 50],
        "atr_stop_mult": [1.5, 2.0, 2.5],
        "rsi_long_min": [45, 50, 55],
    },
    "meanrev": {
        "bb_std": [1.6, 2.0, 2.5],
        "rsi_oversold": [20, 25, 30],
        "atr_stop_mult": [1.5, 2.0],
    },
    "funding": {
        "funding_lookback_days": [14, 30, 60],
        "funding_low_pct": [0.05, 0.10, 0.20],
        "funding_z_entry": [0.75, 1.0, 1.5],
    },
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def split_oos(df: pd.DataFrame, fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    cut = int(round(n * (1.0 - fraction)))
    cut = min(max(cut, 1), n - 1)
    return df.iloc[:cut], df.iloc[cut:]


def grid_combinations(grid: dict[str, Iterable[Any]], max_combos: int = 24) -> list[dict[str, Any]]:
    keys = list(grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    if len(combos) > max_combos:
        step = len(combos) / max_combos
        combos = [combos[int(i * step)] for i in range(max_combos)]
    return combos


def _objective_value(metrics: dict[str, Any], objective: str, min_trades: int) -> float:
    if not metrics or metrics.get("num_trades", 0) < min_trades:
        return float("-inf")
    mdd = float(metrics.get("max_drawdown_pct") or 0.0) / 100.0
    if mdd > 0.35:
        return float("-inf")
    key = {
        "sharpe": "sharpe",
        "sortino": "sortino",
        "calmar": "calmar",
        "return": "total_return_pct",
        "profit_factor": "profit_factor",
    }.get(objective, "sharpe")
    value = metrics.get(key)
    if value is None:
        return float("-inf")
    value = float(value)
    if key in ("total_return_pct",):
        value = value / 100.0
    # small explicit penalty for drawdown keeps the search honest
    return value - 0.75 * max(0.0, mdd - 0.15)


@dataclass
class Candidate:
    params: dict[str, float]
    metrics: dict[str, Any]
    score: float
    start_equity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"params": self.params, "score": round(self.score, 4), "metrics": self.metrics}


@dataclass
class OptimizationResult:
    strategy: str
    objective: str
    best: Candidate | None
    candidates: list[Candidate] = field(default_factory=list)
    grid: dict[str, list[Any]] = field(default_factory=dict)
    bars: int = 0

    @property
    def best_params(self) -> dict[str, float]:
        return dict(self.best.params) if self.best else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "objective": self.objective,
            "grid": self.grid,
            "bars": self.bars,
            "best": self.best.to_dict() if self.best else None,
            "candidates": [c.to_dict() for c in sorted(self.candidates, key=lambda c: -c.score)],
        }


# --------------------------------------------------------------------------- #
# optimisation
# --------------------------------------------------------------------------- #


def optimize(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    grid: dict[str, Iterable[Any]] | None = None,
    max_combos: int = 24,
    objective: str | None = None,
    min_trades: int = 8,
    start_equity: float | None = None,
    symbol: str = "SYNTH",
) -> OptimizationResult:
    """Coarse grid search. Always returns the full table, never just a winner."""
    name = strategy_name or config.strategy.name
    base_params = dict(config.strategy.params)
    search_grid = grid or PARAM_GRIDS.get(name, {})
    combos = grid_combinations(search_grid, max_combos=max_combos) if search_grid else [{}]
    objective = objective or config.validation.objective
    start_equity = float(start_equity if start_equity is not None else config.risk.start_equity)

    candidates: list[Candidate] = []
    for combo in combos:
        params = {**base_params, **{k: v for k, v in combo.items()}}
        try:
            strategy = get_strategy(name, params)
            result = run_backtest(
                config, df, strategy, symbol=symbol, start_equity=start_equity
            )
        except Exception:  # a bad parameter set must not kill the search
            continue
        score = _objective_value(result.metrics, objective, min_trades)
        candidates.append(Candidate(params=params, metrics=result.metrics, score=score))
    valid = [c for c in candidates if np.isfinite(c.score)]
    best = max(valid, key=lambda c: c.score) if valid else None
    return OptimizationResult(
        strategy=name,
        objective=objective,
        best=best,
        candidates=candidates,
        grid={k: list(v) for k, v in search_grid.items()},
        bars=len(df),
    )


# --------------------------------------------------------------------------- #
# out-of-sample
# --------------------------------------------------------------------------- #


def out_of_sample(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    fraction: float | None = None,
    grid: dict[str, Iterable[Any]] | None = None,
    max_combos: int = 24,
    objective: str | None = None,
    symbol: str = "SYNTH",
) -> dict[str, Any]:
    """Optimise in-sample, then run the winner untouched on the held-out tail."""
    name = strategy_name or config.strategy.name
    frac = fraction if fraction is not None else config.validation.oos_fraction
    train, test = split_oos(df, frac)
    if len(train) < 300 or len(test) < 100:
        raise ValueError("not enough data for an out-of-sample split (need ~400+ bars)")

    opt = optimize(
        config, train, name, grid=grid, max_combos=max_combos, objective=objective, symbol=symbol
    )
    if opt.best is None:
        return {"strategy": name, "error": "no parameter set produced enough trades in-sample", "optimization": opt.to_dict()}

    best_params = opt.best_params
    is_result = run_backtest(config, train, get_strategy(name, best_params), symbol=symbol)
    oos_start = test.index[0]
    oos_result = run_backtest(
        config, df, get_strategy(name, best_params), symbol=symbol, start=oos_start
    )
    return {
        "strategy": name,
        "split": {
            "train_start": train.index[0].isoformat(),
            "train_end": train.index[-1].isoformat(),
            "test_start": test.index[0].isoformat(),
            "test_end": test.index[-1].isoformat(),
            "train_bars": len(train),
            "test_bars": len(test),
            "oos_fraction": frac,
        },
        "best_params": best_params,
        "in_sample": is_result.metrics,
        "out_of_sample": oos_result.metrics,
        "degradation": _degradation(is_result.metrics, oos_result.metrics),
        "optimization": opt.to_dict(),
        "oos_result": oos_result,
        "is_result": is_result,
    }


def _degradation(ins: dict[str, Any], oos: dict[str, Any]) -> dict[str, Any]:
    def pct(key: str) -> float | None:
        a, b = ins.get(key), oos.get(key)
        if a is None or b is None or a == 0:
            return None
        return round((float(b) - float(a)) / abs(float(a)) * 100, 2)

    return {
        "sharpe_change_pct": pct("sharpe"),
        "return_change_pct": pct("total_return_pct"),
        "drawdown_change_pct": pct("max_drawdown_pct"),
        "verdict": "robust"
        if (oos.get("num_trades", 0) >= 5 and (oos.get("sharpe") or 0) > 0.3)
        else "fragile",
    }


# --------------------------------------------------------------------------- #
# walk-forward
# --------------------------------------------------------------------------- #


#: A test window with fewer trades than this cannot judge a strategy — it is not
#: evidence *against* it either, so it is marked invalid instead of counted as a loss.
MIN_WINDOW_TRADES = 3

#: A verdict needs at least this many judgeable windows, and at least this share of
#: them. The absolute count matters more than the share: pre-2021 windows are
#: structurally unusable for a funding bot (no funding history exists), so a fixed
#: share would reject it forever however good the edge — but three windows is still
#: the minimum for the word "consistency" to mean anything.
MIN_VALID_WINDOWS = 3
MIN_VALID_WINDOW_SHARE = 0.5

#: Pre-registered pass thresholds (fixed *before* looking at any result, so the gate
#: cannot be tuned into a rubber stamp). See ``docs/validation-gate.md``.
WF_CRITERIA = {
    "min_valid_windows": MIN_VALID_WINDOWS,
    "min_valid_share": MIN_VALID_WINDOW_SHARE,
    "min_positive_share": 0.6,
    "min_median_return_pct": 0.0,
    "min_aggregate_return_pct": 0.0,
    "max_bootstrap_p": 0.10,
    "min_efficiency": 0.3,
}


#: A window where less than this share of the strategy's required inputs exists
#: cannot be traded by construction — it is a data gap, not a bad edge.
MIN_INPUT_COVERAGE = 0.5


def _window_coverage(seg: pd.DataFrame, strategy: Any) -> str | None:
    """Return a reason when a window lacks the inputs the strategy *requires*.

    Price history runs from 2017, funding history from 2021. A funding bot tested
    on a 2017–2020 window cannot trade *by construction*; counting that window as
    a loss punishes the bot for missing data instead of missing edge. Only
    ``strategy.requires`` is checked — a breakout bot ignores funding columns that
    happen to sit in the frame.
    """
    for col in getattr(strategy, "requires", ()) or ():
        # ``requires`` names the *input* (e.g. "funding"); the frame carries the
        # derived columns ("funding_z", "funding_pct", …). Accept either spelling.
        candidates = [c for c in seg.columns if c == col or c.startswith(f"{col}_")]
        if not candidates:
            return f"strategy requires '{col}' but the frame has no such column"
        coverage = max(float(seg[c].notna().mean()) for c in candidates)
        if coverage < MIN_INPUT_COVERAGE:
            return f"'{col}' covers only {coverage:.0%} of this window (needs {MIN_INPUT_COVERAGE:.0%})"
    return None


def _block_bootstrap_p(returns: np.ndarray, *, runs: int, block: int, seed: int) -> float:
    """One-sided p-value for "the mean bar return is > 0" under a block bootstrap.

    Returns are serially dependent (volatility clusters), so i.i.d. resampling
    understates the variance. Blocks of ~2 days at 4h keep the dependence.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 20:
        return 1.0
    block = max(1, min(block, r.size // 4))
    n_blocks = int(np.ceil(r.size / block))
    starts = np.arange(0, r.size - block + 1)
    rng = np.random.default_rng(seed)
    means = np.empty(runs, dtype=float)
    for i in range(runs):
        idx = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([r[j: j + block] for j in idx])[: r.size]
        means[i] = sample.mean()
    return float(np.mean(means <= 0.0))


def walk_forward(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    windows: int | None = None,
    train_frac: float = 0.6,
    grid: dict[str, Iterable[Any]] | None = None,
    max_combos: int = 12,
    objective: str | None = None,
    symbol: str = "SYNTH",
    bootstrap_runs: int = 500,
) -> dict[str, Any]:
    """Rolling optimise-then-trade, judged only on windows that can be judged.

    The stitched test equity is the honest curve. Windows are declared **invalid**
    (and excluded from the verdict) when they cannot test anything:

    * the strategy's optional inputs (funding, liquidations) do not cover the block;
    * the in-sample optimiser found no parameter set with enough trades;
    * the test block produced fewer than :data:`MIN_WINDOW_TRADES` trades.

    A verdict needs evidence: at least :data:`MIN_VALID_WINDOW_SHARE` of the windows
    valid, and then each pre-registered check in :data:`WF_CRITERIA` must pass —
    positive share, median window, aggregate return, a block-bootstrap p-value on
    the mean return, and walk-forward efficiency (OOS Sharpe / in-sample Sharpe).
    """
    name = strategy_name or config.strategy.name
    windows = windows or config.validation.walk_forward_windows
    df = normalize_ohlcv(df)
    warmup = config.engine.warmup_bars
    usable = df.iloc[warmup:]
    if len(usable) < windows * 150:
        raise ValueError(f"need ~{windows * 150 + warmup} bars for {windows} walk-forward windows")

    bounds = np.linspace(0, len(usable), windows + 1).astype(int)
    equity = float(config.risk.start_equity)
    curve_parts: list[pd.Series] = []
    window_reports: list[dict[str, Any]] = []
    stitched_trades: list[Any] = []
    is_sharpes: list[float] = []
    probe = get_strategy(name, config.strategy.params)

    for w in range(windows):
        seg = usable.iloc[bounds[w]: bounds[w + 1]]
        cut = int(len(seg) * train_frac)
        train_seg = seg.iloc[:cut]
        test_seg = seg.iloc[cut:]
        base_report: dict[str, Any] = {
            "window": w,
            "train_start": train_seg.index[0].isoformat() if len(train_seg) else None,
            "train_end": train_seg.index[-1].isoformat() if len(train_seg) else None,
            "test_start": test_seg.index[0].isoformat() if len(test_seg) else None,
            "test_end": test_seg.index[-1].isoformat() if len(test_seg) else None,
        }
        if len(train_seg) < 150 or len(test_seg) < 30:
            window_reports.append(
                {**base_report, "valid": False, "invalid_reason": "window too small to judge"}
            )
            continue
        missing = _window_coverage(seg, probe)
        if missing:
            window_reports.append({**base_report, "valid": False, "invalid_reason": missing})
            continue
        try:
            opt = optimize(
                config, train_seg, name, grid=grid, max_combos=max_combos,
                objective=objective, min_trades=5, start_equity=equity, symbol=symbol,
            )
        except Exception as exc:  # pragma: no cover - defensive
            window_reports.append(
                {**base_report, "valid": False, "invalid_reason": f"optimiser failed: {exc}"}
            )
            continue
        if opt.best is None:
            # Falling back to defaults here would secretly test a parameter set the
            # window never earned; say so instead.
            window_reports.append(
                {**base_report, "valid": False,
                 "invalid_reason": "no in-sample parameter set produced enough trades"}
            )
            continue
        params = opt.best_params
        test_start = test_seg.index[0]
        test_end = test_seg.index[-1]
        result = run_backtest(
            config, df, get_strategy(name, params), symbol=symbol,
            start=test_start, end=test_end, start_equity=equity,
        )
        trades = int(result.metrics.get("num_trades") or 0)
        if trades < MIN_WINDOW_TRADES:
            window_reports.append(
                {**base_report, "valid": False,
                 "invalid_reason": f"only {trades} test trades (< {MIN_WINDOW_TRADES})",
                 "test_metrics": result.metrics}
            )
            continue
        equity = float(result.equity.iloc[-1])
        curve_parts.append(result.equity)
        stitched_trades.extend(result.trades)
        is_sharpes.append(float(opt.best.metrics.get("sharpe") or 0.0))
        window_reports.append(
            {
                **base_report,
                "valid": True,
                "params": params,
                "in_sample_score": round(opt.best.score, 4),
                "in_sample_sharpe": float(opt.best.metrics.get("sharpe") or 0.0),
                "test_metrics": result.metrics,
            }
        )

    valid_windows = [w for w in window_reports if w.get("valid")]
    if not curve_parts:
        causes: dict[str, list[int]] = {}
        for w in window_reports:
            causes.setdefault(str(w.get("invalid_reason") or "unknown"), []).append(int(w["window"]))
        detail = "; ".join(f"w{ws} — {reason}" for reason, ws in causes.items())
        raise ValueError(f"walk-forward produced no usable test windows ({detail})")

    curve = pd.concat(curve_parts).sort_index()
    curve = curve[~curve.index.duplicated(keep="last")]
    aggregate = compute_metrics(
        curve, stitched_trades, timeframe=config.timeframe,
        start_equity=config.risk.start_equity,
    )

    returns = [w["test_metrics"].get("total_return_pct") for w in valid_windows]
    returns = [float(r) for r in returns if r is not None]
    positive_share = round(float(np.mean([r > 0 for r in returns])), 3) if returns else 0.0
    median_return = round(float(np.median(returns)), 4) if returns else 0.0
    valid_share = round(len(valid_windows) / max(1, len(window_reports)), 3)

    bar_returns = curve.pct_change().dropna().to_numpy(dtype=float)
    bootstrap_p = _block_bootstrap_p(
        bar_returns, runs=bootstrap_runs, block=12, seed=config.validation.seed
    )

    oos_sharpe = float(aggregate.get("sharpe") or 0.0)
    is_sharpe = float(np.mean(is_sharpes)) if is_sharpes else 0.0
    efficiency = round(oos_sharpe / is_sharpe, 3) if is_sharpe > 0 else 0.0

    checks = {
        "enough_valid_windows": (
            len(valid_windows) >= WF_CRITERIA["min_valid_windows"]
            and valid_share >= WF_CRITERIA["min_valid_share"]
        ),
        "windows_consistent": positive_share >= WF_CRITERIA["min_positive_share"],
        "median_window_positive": median_return > WF_CRITERIA["min_median_return_pct"],
        "aggregate_positive": (aggregate.get("total_return_pct") or 0) > WF_CRITERIA["min_aggregate_return_pct"],
        "mean_return_significant": bootstrap_p < WF_CRITERIA["max_bootstrap_p"],
        "walk_forward_efficiency": efficiency >= WF_CRITERIA["min_efficiency"],
    }
    return {
        "strategy": name,
        "windows": windows,
        "train_frac": train_frac,
        "window_reports": window_reports,
        "valid_windows": len(valid_windows),
        "invalid_windows": len(window_reports) - len(valid_windows),
        "valid_share": valid_share,
        "aggregate": aggregate,
        "oos_positive_window_share": positive_share,
        "median_window_return_pct": median_return,
        "bootstrap_p": round(bootstrap_p, 4),
        "in_sample_sharpe": round(is_sharpe, 3),
        "oos_sharpe": round(oos_sharpe, 3),
        "walk_forward_efficiency": efficiency,
        "checks": checks,
        "criteria": dict(WF_CRITERIA),
        "robust": bool(all(checks.values())),
        "equity": curve,
        "trades": [t.to_dict() for t in stitched_trades],
    }


def walk_forward_verdict(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    specs: Sequence[int] = (4, 6),
    **kwargs: Any,
) -> dict[str, Any]:
    """Judge walk-forward at **more than one window count** and require agreement.

    A four-window verdict and a six-window verdict are two different views of the
    same history. If one passes and the other fails, the "robustness" is really a
    choice of specification — which is just overfitting by another name. Requiring
    both to pass is stricter than either alone and removes the temptation to pick
    the flattering window count.
    """
    runs: dict[int, dict[str, Any]] = {}
    for n in specs:
        try:
            runs[int(n)] = walk_forward(config, df, strategy_name, windows=int(n), **kwargs)
        except ValueError as exc:  # not enough data at this specification
            runs[int(n)] = {"windows": int(n), "robust": False, "checks": {}, "error": str(exc)}

    primary = runs[int(specs[0])]
    checks = {
        f"{n}w:{name}": bool(ok)
        for n, run in runs.items()
        for name, ok in (run.get("checks") or {}).items()
    }
    robust = bool(runs) and all(bool(run.get("robust")) for run in runs.values())
    verdict = {k: v for k, v in primary.items()}
    verdict.update(
        {
            "robust": robust,
            "checks": checks,
            "specs": [int(n) for n in specs],
            "by_spec": {
                n: {
                    "robust": bool(run.get("robust")),
                    "valid_windows": run.get("valid_windows"),
                    "windows": run.get("windows"),
                    "positive_share": run.get("oos_positive_window_share"),
                    "median_window_return_pct": run.get("median_window_return_pct"),
                    "bootstrap_p": run.get("bootstrap_p"),
                    "walk_forward_efficiency": run.get("walk_forward_efficiency"),
                    "checks": run.get("checks", {}),
                    "error": run.get("error"),
                }
                for n, run in runs.items()
            },
        }
    )
    return verdict


# --------------------------------------------------------------------------- #
# permutation
# --------------------------------------------------------------------------- #


def _shuffle_market(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle log-returns, keep OHLC geometry and volume."""
    close = df["close"].to_numpy(dtype=float)
    log_ret = np.diff(np.log(close), prepend=np.log(close[0]))
    shuffled = rng.permutation(log_ret[1:])
    new_close = close[0] * np.exp(np.cumsum(np.concatenate([[0.0], shuffled])))
    scale = new_close / close
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = df[col].to_numpy(dtype=float) * scale
    return normalize_ohlcv(out)


def permutation_test(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    params: dict[str, float] | None = None,
    runs: int | None = None,
    metric: str = "total_return_pct",
    seed: int | None = None,
    symbol: str = "SYNTH",
) -> dict[str, Any]:
    """How often does a structureless market beat the real result?"""
    name = strategy_name or config.strategy.name
    params = params or dict(config.strategy.params)
    runs = int(runs or config.validation.permutation_runs)
    rng = np.random.default_rng(seed if seed is not None else config.validation.seed)

    base = run_backtest(config, df, get_strategy(name, params), symbol=symbol)
    actual = float(base.metrics.get(metric) or 0.0)
    null: list[float] = []
    for _ in range(runs):
        shuffled = _shuffle_market(df, rng)
        try:
            res = run_backtest(config, shuffled, get_strategy(name, params), symbol=symbol)
        except Exception:
            continue
        value = res.metrics.get(metric)
        if value is not None:
            null.append(float(value))
    arr = np.array(null, dtype=float)
    if arr.size == 0:
        return {"runs": 0, "error": "no permutation runs completed"}
    p_value = float((1 + int((arr >= actual).sum())) / (1 + arr.size))
    return {
        "strategy": name,
        "metric": metric,
        "actual": round(actual, 4),
        "runs": int(arr.size),
        "null_mean": round(float(arr.mean()), 4),
        "null_p95": round(float(np.percentile(arr, 95)), 4),
        "p_value": round(p_value, 4),
        "significant": bool(p_value <= 0.05),
        "interpretation": (
            "النتيجة أفضل من 95% من الأسواق العشوائية — الألفا محتملة"
            if p_value <= 0.05
            else "النتيجة قابلة للتفسير بالعشوائية — لا تثق بها"
        ),
        "distribution": [round(float(x), 4) for x in arr.tolist()],
    }


# --------------------------------------------------------------------------- #
# monte-carlo on trades
# --------------------------------------------------------------------------- #


def monte_carlo_trades(
    trades: Sequence[Any],
    *,
    runs: int = 500,
    start_equity: float = 10_000.0,
    risk_fraction: float = 0.0125,
    seed: int = 7,
) -> dict[str, Any]:
    """Bootstrap the trade sequence to bound the *plausible* drawdown."""
    r_multiples = np.array([float(getattr(t, "r_multiple", 0.0)) for t in trades], dtype=float)
    if r_multiples.size < 5:
        return {"error": "not enough trades for a Monte-Carlo (<5)", "trades": int(r_multiples.size)}
    rng = np.random.default_rng(seed)
    n = r_multiples.size
    finals: list[float] = []
    dds: list[float] = []
    for _ in range(runs):
        sample = rng.choice(r_multiples, size=n, replace=True)
        equity = start_equity
        peak = equity
        worst = 0.0
        for r in sample:
            equity *= 1.0 + risk_fraction * r
            peak = max(peak, equity)
            worst = max(worst, 1.0 - equity / peak)
        finals.append(equity / start_equity - 1.0)
        dds.append(worst)
    finals_arr = np.array(finals)
    dds_arr = np.array(dds)
    return {
        "runs": runs,
        "trades": int(n),
        "expected_return_pct": round(float(finals_arr.mean()) * 100, 2),
        "return_p05_pct": round(float(np.percentile(finals_arr, 5)) * 100, 2),
        "return_p50_pct": round(float(np.percentile(finals_arr, 50)) * 100, 2),
        "return_p95_pct": round(float(np.percentile(finals_arr, 95)) * 100, 2),
        "prob_loss_pct": round(float((finals_arr < 0).mean()) * 100, 2),
        "dd_p50_pct": round(float(np.percentile(dds_arr, 50)) * 100, 2),
        "dd_p95_pct": round(float(np.percentile(dds_arr, 95)) * 100, 2),
        "dd_worst_pct": round(float(dds_arr.max()) * 100, 2),
    }


# --------------------------------------------------------------------------- #
# full validation pipeline
# --------------------------------------------------------------------------- #


def validate(
    config: Config,
    df: pd.DataFrame,
    strategy_name: str | None = None,
    *,
    symbol: str = "SYNTH",
    quick: bool = False,
    grid: dict[str, Iterable[Any]] | None = None,
) -> dict[str, Any]:
    """Run the whole anti-overfitting battery and return one report dict."""
    name = strategy_name or config.strategy.name
    runs = 60 if quick else config.validation.permutation_runs
    windows = 3 if quick else config.validation.walk_forward_windows
    max_combos = 6 if quick else 24

    oos = out_of_sample(config, df, name, grid=grid, max_combos=max_combos, symbol=symbol)
    spec_list = (windows,) if quick else (windows, 4 if windows != 4 else 6)
    wf = walk_forward_verdict(
        config, df, name, specs=spec_list,
        grid=grid, max_combos=int(config.validation.wf_max_combos), symbol=symbol,
    )
    params = oos.get("best_params") or dict(config.strategy.params)
    perm = permutation_test(config, df, name, params=params, runs=runs, symbol=symbol)
    mc = monte_carlo_trades(
        oos["oos_result"].trades if "oos_result" in oos else [],
        runs=1000 if quick else config.validation.monte_carlo_runs,
        start_equity=config.risk.start_equity,
        risk_fraction=config.risk.risk_per_trade,
        seed=config.validation.seed,
    )

    checks = {
        "out_of_sample_positive": (oos.get("out_of_sample", {}).get("total_return_pct") or 0) > 0,
        "oos_enough_trades": (oos.get("out_of_sample", {}).get("num_trades") or 0) >= 5,
        "walk_forward_robust": bool(wf.get("robust")),
        "permutation_significant": bool(perm.get("significant")),
        "monte_carlo_survives": (mc.get("dd_p95_pct") or 100) < 35,
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "strategy": name,
        "symbol": symbol,
        "bars": len(df),
        "checks": checks,
        "passed": passed,
        "total": len(checks),
        "verdict": "production-candidate" if passed == len(checks) else "needs-work",
        "out_of_sample": oos,
        "walk_forward": {k: v for k, v in wf.items() if k not in ("equity",)},
        "permutation": {k: v for k, v in perm.items() if k != "distribution"},
        "monte_carlo": mc,
        "best_params": params,
    }
