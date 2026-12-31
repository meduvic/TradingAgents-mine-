"""Live versus backtest: is the bot behaving the way the test said it would?

A backtest is a claim. Paper trading (and then tiny real money) is the audit of
that claim. This module reads what actually happened — fills, decisions, bot
state — and compares it against the assumptions baked into the backtest:

===========================  ==========================================  ==============
what                         live number                                 expected
===========================  ==========================================  ==============
slippage per fill            |fill.price − fill.ref_price| / ref_price   costs.slippage_pct
fee rate per fill            fee / notional                              costs.fee_pct (or maker)
trades per day               entries in decisions-*.jsonl ÷ days         num_trades in trades.csv
average holding              entry→exit pairs ÷ timeframe                mean bars_held
win rate                     wins / trades from bot state               win_rate_pct
===========================  ==========================================  ==============

Each check gets a tolerance band. Anything outside the band is *drift*, and the
report says which assumption broke rather than hiding it inside a single
verdict. No live logs means **no verdict** — not a pass.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Config

# tolerance bands: wide enough for noise, tight enough to catch a broken assumption
TOLERANCES = {
    "slippage": 1.5,  # live may be up to 1.5x the assumed slip before we call it drift
    "fee": 1.25,
    "frequency_low": 0.5,  # live trades/day may be half ...
    "frequency_high": 2.0,  # ... or double the backtest before it is drift
    "holding_low": 0.4,
    "holding_high": 2.5,
    "win_rate_z": 1.96,  # two-sided 95 % binomial band, not a flat percentage gap
    "min_trades": 30,  # below this, live statistics are noise
}


@dataclass
class Check:
    name: str
    live: float | None
    expected: float | None
    ok: bool | None  # None = not enough data
    drift_ratio: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DriftReport:
    checks: list[Check] = field(default_factory=list)
    live: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    verdict: str = "no-data"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "checks": [c.to_dict() for c in self.checks],
            "live": self.live,
            "expected": self.expected,
            "sources": self.sources,
            "notes": self.notes,
        }

    def summary(self) -> str:
        failed = [c.name for c in self.checks if c.ok is False]
        if self.verdict == "no-data":
            return "لا بيانات حيّة كافية للمقارنة"
        if failed:
            return "انحراف في: " + "، ".join(failed)
        return "كل الافتراضات داخل حدود التسامح"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _parse_ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def bars_per_day(timeframe: str) -> float:
    from .backtest.metrics import bars_per_year

    return max(bars_per_year(timeframe) / 365.0, 1e-9)


# --------------------------------------------------------------------------- #
# what actually happened
# --------------------------------------------------------------------------- #


def live_fills(root: Path) -> list[dict[str, Any]]:
    """Every fills file the executors write (paper, live, or an older name)."""
    state_dir = root / "state"
    if not state_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(state_dir.glob("*fills*.jsonl")):
        rows.extend(_read_jsonl(path))
    return rows


def live_decisions(root: Path) -> list[dict[str, Any]]:
    log_dir = root / "logs"
    if not log_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(log_dir.glob("decisions-*.jsonl")):
        rows.extend(_read_jsonl(path))
    return rows


def live_state(root: Path, config: Config, symbol: str | None = None) -> dict[str, Any]:
    state_dir = root / "state"
    if not state_dir.exists():
        return {}
    slug = (symbol or (config.symbols[0] if config.symbols else "BTC/USDT")).replace("/", "-")
    tf = config.timeframe.lower()
    candidates = []
    for path in state_dir.glob("live-*.json"):
        stem = path.stem.lower()
        if not stem.startswith("live-") or not stem.endswith(f"-{tf}"):
            continue
        symbol_part = stem[len("live-"):-len(f"-{tf}")]
        if symbol_part.replace("-", "").replace("_", "") == slug.replace("-", "").lower():
            candidates.append(path)
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return {}


def measure_execution(fills: list[dict[str, Any]]) -> dict[str, Any]:
    """Realised slippage and fee rate from recorded fills."""
    slips: list[float] = []
    fees: list[float] = []
    for fill in fills:
        price = float(fill.get("price") or 0.0)
        ref = fill.get("ref_price")
        qty = float(fill.get("qty") or 0.0)
        if price > 0 and ref:
            slips.append(abs(price - float(ref)) / float(ref))
        notional = abs(price * qty)
        if notional > 0:
            fees.append(float(fill.get("fee") or 0.0) / notional)
    return {
        "fills": len(fills),
        "slippage_pct": round(100 * sum(slips) / len(slips), 5) if slips else None,
        "fee_pct": round(100 * sum(fees) / len(fees), 5) if fees else None,
        "slippage_samples": len(slips),
    }


def measure_activity(
    decisions: list[dict[str, Any]], config: Config
) -> dict[str, Any]:
    """Trades per day and average holding, straight from the decision log."""
    entries = [d for d in decisions if d.get("action") == "entry"]
    exits = [d for d in decisions if d.get("action") == "exit"]
    stamps = [t for t in (_parse_ts(d.get("ts")) for d in decisions) if t is not None]
    if not stamps:
        return {"entries": 0, "exits": 0, "trades_per_day": None, "avg_holding_days": None}

    days = max((max(stamps) - min(stamps)).total_seconds() / 86400.0, 1e-9)
    holdings: list[float] = []
    open_entries: list[datetime] = []
    for decision in sorted(decisions, key=lambda d: str(d.get("ts"))):
        ts = _parse_ts(decision.get("ts"))
        if ts is None:
            continue
        if decision.get("action") == "entry":
            open_entries.append(ts)
        elif decision.get("action") == "exit" and open_entries:
            entry_ts = open_entries.pop(0)
            holdings.append((ts - entry_ts).total_seconds() / 86400.0)
    return {
        "entries": len(entries),
        "exits": len(exits),
        "days": round(days, 3),
        "trades_per_day": round(len(entries) / days, 4) if days > 0 else None,
        "avg_holding_days": round(sum(holdings) / len(holdings), 4) if holdings else None,
    }


# --------------------------------------------------------------------------- #
# what the backtest promised
# --------------------------------------------------------------------------- #


def backtest_expectations(
    root: Path, strategy: str, symbol: str
) -> tuple[dict[str, Any], str | None]:
    """Expected frequency/holding/win-rate from a backtest report directory."""
    slug = symbol.replace("/", "-")
    flat = symbol.replace("/", "")  # reports are named BTCUSDT, state is named BTC-USDT
    # validate-* is regenerated on demand, so prefer it over the older backtest-*
    candidates = [root / "reports" / f"validate-{strategy}-{name}" / "trades.csv" for name in (flat, slug)]
    candidates += [root / "reports" / f"backtest-{strategy}-{name}" / "trades.csv" for name in (flat, slug)]
    for path in candidates:
        if not path.exists():
            continue
        try:
            import pandas as pd

            trades = pd.read_csv(path)
        except Exception:
            continue
        if trades.empty:
            continue
        entry_ts = pd.to_datetime(trades["entry_ts"], utc=True, errors="coerce")
        exit_ts = pd.to_datetime(trades["exit_ts"], utc=True, errors="coerce")
        span_days = max((entry_ts.max() - entry_ts.min()).total_seconds() / 86400.0, 1e-9)
        pnl = pd.to_numeric(trades["pnl"], errors="coerce")
        # timestamps (not bars_held) keep this independent of the report's timeframe
        hold_days = (exit_ts - entry_ts).dt.total_seconds() / 86400.0
        return (
            {
                "trades": int(len(trades)),
                "trades_per_day": round(len(trades) / span_days, 4),
                "win_rate_pct": round(100.0 * float((pnl > 0).mean()), 2),
                "avg_holding_days": round(float(hold_days.mean()), 4) if hold_days.notna().any() else None,
            },
            str(path),
        )
    return {}, None


# --------------------------------------------------------------------------- #
# the comparison
# --------------------------------------------------------------------------- #


def measure_drift(
    config: Config,
    *,
    root: str | Path = ".",
    reports_root: str | Path | None = None,
    strategy: str | None = None,
    symbol: str | None = None,
) -> DriftReport:
    """Compare live logs in *root* against reports in *reports_root* (defaults to root)."""
    root = Path(root)
    reports_root = Path(reports_root) if reports_root is not None else root
    strategy = strategy or config.strategy.name
    symbol = symbol or (config.symbols[0] if config.symbols else "BTC/USDT")
    report = DriftReport()

    fills = live_fills(root)
    decisions = live_decisions(root)
    state = live_state(root, config, symbol)
    expected, trades_path = backtest_expectations(reports_root, strategy, symbol)

    execution = measure_execution(fills)
    activity = measure_activity(decisions, config)
    report.live = {**execution, **activity}
    report.expected = dict(expected)
    if fills:
        report.sources["fills"] = "state/fills.jsonl"
    if decisions:
        report.sources["decisions"] = "logs/decisions-*.jsonl"
    if state:
        report.sources["state"] = f"live-{symbol.replace('/', '-')}-{config.timeframe}.json"
    if trades_path:
        report.sources["backtest"] = trades_path

    # -- slippage ---------------------------------------------------------- #
    assumed_slip = 100.0 * float(config.costs.slippage_pct)
    report.live["assumed_slippage_pct"] = round(assumed_slip, 5)
    live_slip = report.live.get("slippage_pct")
    if live_slip is None:
        report.checks.append(Check("slippage", None, assumed_slip, None,
                                   note="لا توجد تنفيذات مسجّلة بـref_price (شغّل البوت الورقي أولاً)"))
    else:
        # limit/maker execution is supposed to beat the taker assumption
        ok = live_slip <= assumed_slip * TOLERANCES["slippage"] + 0.01
        report.checks.append(Check(
            "slippage", live_slip, round(assumed_slip, 5), ok,
            round(live_slip / assumed_slip, 3) if assumed_slip else None,
            note="انزلاق أعلى من الافتراض" if not ok else "",
        ))

    # -- fee --------------------------------------------------------------- #
    assumed_fee = 100.0 * (
        float(config.costs.maker_fee_pct) if config.costs.order_type == "limit"
        else float(config.costs.fee_pct)
    )
    report.live["assumed_fee_pct"] = round(assumed_fee, 5)
    live_fee = report.live.get("fee_pct")
    if live_fee is None:
        report.checks.append(Check("fee", None, round(assumed_fee, 5), None, note="لا تنفيذات"))
    else:
        ok = live_fee <= assumed_fee * TOLERANCES["fee"] + 0.001
        report.checks.append(Check(
            "fee", live_fee, round(assumed_fee, 5), ok,
            round(live_fee / assumed_fee, 3) if assumed_fee else None,
            note="المنصة تأخذ رسوماً أعلى من النموذج" if not ok else "",
        ))

    # -- frequency --------------------------------------------------------- #
    live_freq = activity.get("trades_per_day")
    expected_freq = expected.get("trades_per_day")
    if live_freq is None or expected_freq is None:
        report.checks.append(Check("frequency", live_freq, expected_freq, None,
                                   note="ينقص سجل حيّ أو تقرير اختبار رجعي"))
    else:
        ratio = live_freq / expected_freq if expected_freq else math.inf
        ok = TOLERANCES["frequency_low"] <= ratio <= TOLERANCES["frequency_high"]
        report.checks.append(Check(
            "frequency", live_freq, expected_freq, ok, round(ratio, 3),
            note="البوت يتداول أكثر/أقل بكثير مما اختُبر" if not ok else "",
        ))

    # -- holding time ------------------------------------------------------ #
    live_hold = activity.get("avg_holding_days")
    expected_hold = None
    expected_hold = expected.get("avg_holding_days")
    if live_hold is None or expected_hold is None:
        report.checks.append(Check("holding", live_hold, expected_hold, None,
                                   note="ينقص ازدواج دخول/خروج أو bars_held"))
    else:
        ratio = live_hold / expected_hold if expected_hold else math.inf
        ok = TOLERANCES["holding_low"] <= ratio <= TOLERANCES["holding_high"]
        report.checks.append(Check(
            "holding", live_hold, expected_hold, ok, round(ratio, 3),
            note="مدة الاحتفاظ مختلفة: الإشارات أو الوقف لا يعملان كما اختُبرا" if not ok else "",
        ))

    # -- win rate ---------------------------------------------------------- #
    trades = int(state.get("trades") or 0)
    wins = int(state.get("wins") or 0)
    live_win = round(100.0 * wins / trades, 2) if trades else None
    expected_win = expected.get("win_rate_pct")
    if live_win is None or expected_win is None:
        report.checks.append(Check("win_rate", live_win, expected_win, None,
                                   note="أقل من 10 صفقات حيّة أو لا تقرير"))
    else:
        gap = live_win - expected_win
        p0 = expected_win / 100.0
        z = (wins - trades * p0) / math.sqrt(trades * p0 * (1 - p0)) if 0 < p0 < 1 else 0.0
        if trades < TOLERANCES["min_trades"]:
            report.checks.append(Check(
                "win_rate", live_win, expected_win, None, round(gap, 2),
                note=f"{trades} صفقة فقط — الفرق قد يكون ضجيج عيّنة لا انحرافاً",
            ))
        else:
            ok = abs(z) <= TOLERANCES["win_rate_z"]
            report.checks.append(Check(
                "win_rate", live_win, expected_win, ok, round(gap, 2),
                note="" if ok else f"فرق يتجاوز الضجيج (z={z:+.2f}) — الوقف أو الإشارات تختلف",
            ))

    report.live["trades"] = trades
    report.live["wins"] = wins

    judged = [c for c in report.checks if c.ok is not None]
    if not judged:
        report.verdict = "no-data"
        report.notes.append("لا بيانات كافية: شغّل `tflow live` بالوضع الورقي على الأقل أسبوعين.")
    elif any(c.ok is False for c in judged):
        report.verdict = "drifting"
    else:
        report.verdict = "in-line"
    return report


def render_markdown(report: DriftReport) -> str:
    rows = ["| ما نقيسه | الحيّ | المتوقّع | الفرق | الحكم |", "|---|---:|---:|---:|---|"]
    labels = {
        "slippage": "الانزلاق لكل تنفيذ %",
        "fee": "الرسوم %",
        "frequency": "صفقات/يوم",
        "holding": "متوسط الاحتفاظ (يوم)",
        "win_rate": "معدل الفوز %",
    }
    for check in report.checks:
        verdict = "—" if check.ok is None else ("✅" if check.ok else "⚠️")
        live = "—" if check.live is None else f"{check.live:.4g}"
        expected = "—" if check.expected is None else f"{check.expected:.4g}"
        drift = "—" if check.drift_ratio is None else f"{check.drift_ratio:+.3f}"
        rows.append(f"| {labels.get(check.name, check.name)} | {live} | {expected} | {drift} | {verdict} |")
    lines = [
        "# تقرير الانحراف: الحيّ مقابل الاختبار الرجعي",
        "",
        f"**الحكم:** `{report.verdict}` — {report.summary()}",
        "",
        *rows,
        "",
    ]
    notes = [c.note for c in report.checks if c.note]
    if notes:
        lines += ["## ملاحظات", "", *[f"- {n}" for n in notes], ""]
    if report.notes:
        lines += [*[f"> {n}" for n in report.notes], ""]
    if report.sources:
        lines += ["## المصادر", "", *[f"- `{k}`: `{v}`" for k, v in report.sources.items()], ""]
    lines += [
        "## كيف تُقرأ",
        "",
        "* **داخل الحدود** = السلوك الحيّ يشبه الاختبار؛ هذا لا يعني أن الاستراتيجية رابحة.",
        "* **انحراف الانزلاق/الرسوم** = النموذج متفائل: اضبط `costs` قبل أي مال حقيقي.",
        "* **انحراف التكرار/الاحتفاظ** = البوت يرى إشارات مختلفة أو الوقف يعمل خلافاً للاختبار.",
        "* **انحراف معدل الفوز** = العيّنة الحيّة تُكذّب الاختبار، أو أن السوق تغيّر.",
    ]
    return "\n".join(lines) + "\n"
