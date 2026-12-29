"""Backtest reporting: CSV artefacts, Markdown and a self-contained HTML page.

No plotting library, no CDN, no external assets: the equity curve is inline SVG
so the report opens anywhere, including on a phone on a VPS.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .backtest.metrics import scorecard

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


REASON_LABELS = {
    "stop": "وقف",
    "stop-gap": "وقف (فجوة)",
    "tp1": "هدف 1",
    "tp2": "هدف 2",
    "strategy": "إشارة خروج",
    "time": "خروج زمني",
    "breaker": "دائرة أمان",
    "end": "نهاية البيانات",
    "long": "شراء",
    "short": "بيع",
    "squeeze-breakout-long": "اختراق ضغط (شراء)",
    "squeeze-breakout-short": "اختراق ضغط (بيع)",
    "trend-pullback-long": "ارتداد اتجاه (شراء)",
    "trend-pullback-short": "ارتداد اتجاه (بيع)",
    "meanrev-oversold-long": "تشبع بيع (شراء)",
    "meanrev-overbought-short": "تشبع شراء (بيع)",
}


def _reason(code: Any) -> str:
    text = str(code or "")
    return REASON_LABELS.get(text, text)


def _fmt(value: Any, suffix: str = "", digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}{suffix}"
    if isinstance(value, float):
        if not np.isfinite(value):
            return "—"
        return f"{value:,.{digits}f}{suffix}"
    return str(value)


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(f):
        return "—"
    return f"{f:+,.{digits}f}%"


def _sparkline(values: Sequence[float], width: int = 120, height: int = 24) -> str:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 2:
        return ""
    lo, hi = float(arr.min()), float(arr.max())
    span = hi - lo or 1.0
    step = width / max(arr.size - 1, 1)
    pts = " ".join(
        f"{i * step:.1f},{height - (v - lo) / span * height:.1f}" for i, v in enumerate(arr)
    )
    color = "#16a34a" if arr[-1] >= arr[0] else "#dc2626"
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'preserveAspectRatio="none"><polyline fill="none" stroke="{color}" '
        f'stroke-width="1.6" points="{pts}"/></svg>'
    )


def svg_equity_curve(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    *,
    width: int = 960,
    height: int = 300,
    padding: int = 34,
) -> str:
    """Two-series equity chart with a drawdown shading band underneath."""
    eq = pd.Series(equity).dropna()
    if eq.size < 2:
        return "<p>Not enough data for a chart.</p>"
    bench = pd.Series(benchmark).reindex(eq.index).ffill() if benchmark is not None else None
    series = [eq]
    if bench is not None and bench.notna().sum() > 1:
        series.append(bench)
    lo = min(float(s.min()) for s in series)
    hi = max(float(s.max()) for s in series)
    span = (hi - lo) or 1.0
    pad = span * 0.08
    lo, hi = lo - pad, hi + pad
    inner_w = width - 2 * padding
    inner_h = height - 2 * padding

    def path(s: pd.Series) -> str:
        vals = s.to_numpy(dtype=float)
        n = len(vals)
        pts = []
        for i, v in enumerate(vals):
            x = padding + inner_w * (i / max(n - 1, 1))
            y = padding + inner_h * (1 - (v - lo) / (hi - lo))
            pts.append(f"{x:.1f},{y:.1f}")
        return "M " + " L ".join(pts)

    # drawdown band (peak - equity), scaled to the bottom 18 % of the plot
    peak = eq.cummax()
    dd = (eq / peak - 1.0).to_numpy(dtype=float)
    worst = abs(dd.min()) if dd.size else 0.0
    band_h = inner_h * 0.18
    band_pts = []
    for i, d in enumerate(dd):
        x = padding + inner_w * (i / max(len(dd) - 1, 1))
        y = padding + inner_h - (abs(d) / worst * band_h if worst else 0.0)
        band_pts.append(f"{x:.1f},{y:.1f}")
    band = ""
    if len(band_pts) > 1:
        base_y = padding + inner_h
        band = (
            f'<polygon fill="#ef4444" opacity="0.15" points="{padding},{base_y} '
            + " ".join(band_pts)
            + f' {padding + inner_w},{base_y}"/>'
        )

    grid = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = padding + inner_h * frac
        level = hi - (hi - lo) * frac
        grid.append(
            f'<line x1="{padding}" y1="{y:.1f}" x2="{padding + inner_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
            f'<text x="{padding - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="#6b7280">{level:,.0f}</text>'
        )

    bench_path = (
        f'<path d="{path(bench)}" fill="none" stroke="#9ca3af" stroke-width="1.4" '
        f'stroke-dasharray="4 3"/>'
        if bench is not None and bench.notna().sum() > 1
        else ""
    )
    start_label = eq.index[0].strftime("%Y-%m-%d")
    end_label = eq.index[-1].strftime("%Y-%m-%d")
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Equity curve">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  {''.join(grid)}
  {band}
  {bench_path}
  <path d="{path(eq)}" fill="none" stroke="#2563eb" stroke-width="2"/>
  <text x="{padding}" y="{height - 8}" font-size="10" fill="#6b7280">{start_label}</text>
  <text x="{width - padding}" y="{height - 8}" font-size="10" fill="#6b7280" text-anchor="end">{end_label}</text>
</svg>"""


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #


def _metrics_table(metrics: dict[str, Any], sc: dict[str, Any]) -> str:
    labels = [
        ("total_return_pct", "إجمالي العائد", "%"),
        ("cagr_pct", "CAGR", "%"),
        ("max_drawdown_pct", "أقصى تراجع", "%"),
        ("sharpe", "شارب", ""),
        ("sortino", "سورتینو", ""),
        ("profit_factor", "عامل الربح", ""),
        ("win_rate_pct", "نسبة الفوز", "%"),
        ("expectancy_r", "التوقع (R)", ""),
        ("num_trades", "عدد الصفقات", ""),
        ("trades_per_month", "صفقات/شهر", ""),
        ("avg_bars_held", "متوسط مدة الصفقة (شموع)", ""),
        ("max_consecutive_losses", "أقصى خسائر متتالية", ""),
        ("buy_hold_return_pct", "الشراء والاحتفاظ", "%"),
        ("alpha_vs_buy_hold_pct", "الألفا مقابل الاحتفاظ", "%"),
        ("fees_paid", "الرسوم", ""),
    ]
    checks = {c["metric"]: c for c in sc["checks"]}
    rows = []
    for key, label, unit in labels:
        value = metrics.get(key)
        cell = _pct(value) if unit == "%" else _fmt(value, "", 2)
        badge = ""
        if key in checks:
            ok = checks[key]["passed"]
            badge = (
                '<span class="pill ok">✓</span>'
                if ok
                else '<span class="pill bad">✗</span>'
            )
        rows.append(f"<tr><td>{html.escape(label)}</td><td class='num'>{cell} {badge}</td></tr>")
    return "<table class='kv'>" + "".join(rows) + "</table>"


def _scorecard_html(sc: dict[str, Any]) -> str:
    rows = []
    for c in sc["checks"]:
        cls = "ok" if c["passed"] else "bad"
        rows.append(
            f"<tr class='{cls}'><td>{html.escape(c['label'])}</td>"
            f"<td class='num'>{html.escape(str(c['actual']))}</td>"
            f"<td class='num'>{html.escape(c['rule'])}</td>"
            f"<td>{'✓' if c['passed'] else '✗'}</td></tr>"
        )
    return (
        "<table class='kv'><thead><tr><th>المعيار</th><th>النتيجة</th><th>القاعدة</th><th></th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _trades_html(trades: Sequence[Any], limit: int = 60) -> str:
    if not trades:
        return "<p class='muted'>لا توجد صفقات في هذه الفترة.</p>"
    head = (
        "<thead><tr><th>#</th><th>الاتجاه</th><th>الدخول</th><th>الخروج</th>"
        "<th>الدخول عند</th><th>الخروج عند</th><th>P&L</th><th>R</th><th>السبب</th></tr></thead>"
    )
    rows = []
    for idx, t in enumerate(list(trades)[-limit:], start=1):
        pnl = float(getattr(t, "pnl", 0.0))
        cls = "ok" if pnl > 0 else "bad"
        side = "شراء" if getattr(t, "side", "") == "long" else "بيع"
        entry_ts = pd.Timestamp(getattr(t, "entry_ts")).strftime("%Y-%m-%d %H:%M")
        exit_ts = pd.Timestamp(getattr(t, "exit_ts")).strftime("%Y-%m-%d %H:%M")
        rows.append(
            f"<tr class='{cls}'><td>{idx}</td><td>{side}</td>"
            f"<td class='num'>{_fmt(float(getattr(t, 'entry', 0)), '', 2)}</td>"
            f"<td class='num'>{_fmt(float(getattr(t, 'exit', 0)), '', 2)}</td>"
            f"<td>{entry_ts}</td><td>{exit_ts}</td>"
            f"<td class='num'>{_fmt(pnl, '', 2)}</td>"
            f"<td class='num'>{_fmt(float(getattr(t, 'r_multiple', 0)), '', 2)}</td>"
            f"<td>{html.escape(_reason(getattr(t, 'exit_reason', '')))}</td></tr>"
        )
    return f"<table class='trades'>{head}<tbody>{''.join(rows)}</tbody></table>"


# --------------------------------------------------------------------------- #
# writers
# --------------------------------------------------------------------------- #


CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#f8fafc;color:#0f172a;font-family:"Segoe UI",system-ui,-apple-system,"Noto Naskh Arabic",Arial,sans-serif;line-height:1.55}
.wrap{max-width:1040px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px}
h2{font-size:18px;margin:30px 0 10px;border-bottom:2px solid #e2e8f0;padding-bottom:6px}
.muted{color:#64748b;font-size:13px}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:16px 18px;margin:12px 0;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.kpi{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 14px}
.kpi .label{font-size:12px;color:#64748b}
.kpi .value{font-size:22px;font-weight:700;margin-top:2px}
.pos{color:#15803d}.neg{color:#b91c1c}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:7px 9px;border-bottom:1px solid #eef2f7;text-align:left}
th{background:#f8fafc;font-weight:600;color:#475569}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.ok td:first-child{border-left:3px solid #22c55e}
tr.bad td:first-child{border-left:3px solid #ef4444}
.pill{display:inline-block;border-radius:999px;padding:0 6px;font-size:11px;font-weight:700}
.pill.ok{background:#dcfce7;color:#15803d}.pill.bad{background:#fee2e2;color:#b91c1c}
.verdict{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;font-size:14px}
.verdict.pass{background:#dcfce7;color:#166534}.verdict.fail{background:#fee2e2;color:#991b1b}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12px}
details summary{cursor:pointer;font-weight:600;margin:6px 0}
footer{margin-top:36px;color:#94a3b8;font-size:12px;text-align:center}
"""


def build_html(
    *,
    title: str,
    subtitle: str,
    metrics: dict[str, Any],
    scorecard_data: dict[str, Any],
    equity: pd.Series,
    benchmark: pd.Series | None,
    trades: Sequence[Any],
    sections: Iterable[tuple[str, str]] = (),
    footer: str = "",
) -> str:
    total = metrics.get("total_return_pct") or 0.0
    dd = metrics.get("max_drawdown_pct") or 0.0
    sharpe = metrics.get("sharpe") or 0.0
    pf = metrics.get("profit_factor")
    kpis = [
        ("إجمالي العائد", _pct(total), "pos" if total >= 0 else "neg"),
        ("أقصى تراجع", f"-{_fmt(dd, '%', 2)}", "neg" if dd > 0 else ""),
        ("شارب", _fmt(sharpe, "", 2), "pos" if sharpe >= 1 else ("neg" if sharpe < 0 else "")),
        ("عامل الربح", _fmt(pf, "", 2), "pos" if (pf or 0) >= 1.3 else "neg"),
        ("الصفقات", _fmt(metrics.get("num_trades"), "", 0), ""),
        ("نسبة الفوز", _fmt(metrics.get("win_rate_pct"), "%", 1), ""),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='label'>{html.escape(l)}</div>"
        f"<div class='value {cls}'>{html.escape(str(v))}</div></div>"
        for l, v, cls in kpis
    )
    verdict_cls = "pass" if scorecard_data["verdict"] == "pass" else "fail"
    verdict_txt = (
        "نجح في كل معايير الكتالوج ✅"
        if scorecard_data["verdict"] == "pass"
        else f"لم يجتز كل المعايير — نجح في {scorecard_data['passed']} من {scorecard_data['total']} ⚠️"
    )
    extra = "".join(
        f"<h2>{html.escape(heading)}</h2><div class='card'>{body}</div>" for heading, body in sections
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="muted">{html.escape(subtitle)}</p>
<div class="grid" style="margin-top:16px">{kpi_html}</div>
<h2>منحنى رأس المال</h2>
<div class="card">{svg_equity_curve(equity, benchmark)}
<p class="muted">الخط الأزرق: البوت — الخط المتقطع الرمادي: الشراء والاحتفاظ — المنطقة الحمراء: التراجع</p></div>
<h2>بطاقة التقييم</h2>
<div class="card"><p><span class="verdict {verdict_cls}">{verdict_txt}</span></p>{_scorecard_html(scorecard_data)}</div>
<h2>المقاييس</h2>
<div class="card">{_metrics_table(metrics, scorecard_data)}</div>
{extra}
<h2>الصفقات (آخر {min(len(trades), 60)})</h2>
<div class="card">{_trades_html(trades)}</div>
<footer>{html.escape(footer or 'TFlow — backtest report')} · {generated}</footer>
</div></body></html>"""


def write_report(
    out_dir: str | Path,
    *,
    title: str,
    subtitle: str,
    metrics: dict[str, Any],
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    trades: Sequence[Any] = (),
    events: Sequence[dict[str, Any]] = (),
    sections: Iterable[tuple[str, str]] = (),
    summary: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write summary.json / equity.csv / trades.csv / report.html (+ .md)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    eq = pd.DataFrame({"equity": equity})
    if benchmark is not None:
        eq["benchmark"] = pd.Series(benchmark).reindex(equity.index)
    eq.index.name = "timestamp"
    eq.to_csv(out / "equity.csv")
    paths["equity"] = out / "equity.csv"

    trade_dicts = [t.to_dict() if hasattr(t, "to_dict") else dict(t) for t in trades]
    pd.DataFrame(trade_dicts).to_csv(out / "trades.csv", index=False)
    paths["trades"] = out / "trades.csv"

    sc = scorecard(metrics)
    payload = {
        "title": title,
        "subtitle": subtitle,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "scorecard": sc,
        "events": list(events),
        **(summary or {}),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["summary"] = out / "summary.json"

    page = build_html(
        title=title,
        subtitle=subtitle,
        metrics=metrics,
        scorecard_data=sc,
        equity=equity,
        benchmark=benchmark,
        trades=trades,
        sections=sections,
    )
    (out / "report.html").write_text(page, encoding="utf-8")
    paths["html"] = out / "report.html"

    (out / "report.md").write_text(
        markdown_report(title, subtitle, metrics, sc, trades, sections), encoding="utf-8"
    )
    paths["markdown"] = out / "report.md"
    return paths


def markdown_report(
    title: str,
    subtitle: str,
    metrics: dict[str, Any],
    sc: dict[str, Any],
    trades: Sequence[Any],
    sections: Iterable[tuple[str, str]] = (),
) -> str:
    lines = [f"# {title}", "", f"_{subtitle}_", "", "## بطاقة التقييم", ""]
    verdict_ar = "نجح" if sc["verdict"] == "pass" else "لم يجتز"
    lines.append(f"**النتيجة:** {verdict_ar} ({sc['passed']}/{sc['total']})")
    lines += ["", "| المعيار | النتيجة | القاعدة | الحالة |", "|---|---|---|---|"]
    for c in sc["checks"]:
        lines.append(f"| {c['label']} | {c['actual']} | {c['rule']} | {'✅' if c['passed'] else '❌'} |")
    lines += ["", "## المقاييس", "", "| المقياس | القيمة |", "|---|---|"]
    for key in (
        "total_return_pct", "cagr_pct", "max_drawdown_pct", "sharpe", "sortino",
        "profit_factor", "win_rate_pct", "expectancy_r", "num_trades",
        "buy_hold_return_pct", "alpha_vs_buy_hold_pct", "fees_paid",
    ):
        lines.append(f"| {key} | {metrics.get(key)} |")
    for heading, body in sections:
        lines += ["", f"## {heading}", "", body]
    if trades:
        lines += ["", "## آخر الصفقات", "", "| الاتجاه | الدخول | الخروج | P&L | R | السبب |", "|---|---|---|---|---|---|"]
        for t in list(trades)[-25:]:
            lines.append(
                f"| {getattr(t, 'side', '')} | {float(getattr(t, 'entry', 0)):.2f} | "
                f"{float(getattr(t, 'exit', 0)):.2f} | {float(getattr(t, 'pnl', 0)):.2f} | "
                f"{float(getattr(t, 'r_multiple', 0)):.2f} | {getattr(t, 'exit_reason', '')} |"
            )
    return "\n".join(lines) + "\n"
