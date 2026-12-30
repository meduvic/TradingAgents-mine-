"""Read-only monitoring dashboard for the tflow bot (catalog step 20's "war room").

Design constraints that shaped this file:

* **No dependencies** — Python's stdlib ``http.server`` only, so the dashboard
  runs on a bare VPS next to the bot.
* **No external assets** — inline CSS and server-rendered inline SVG. The bot
  runs with an IP-restricted API key on a locked-down box; a CDN script tag is
  both a privacy leak and a supply-chain risk. It also means the page renders
  inside a sandboxed preview iframe (scripts blocked, no network) without
  breaking.
* **Read-only** — every route is a GET. The dashboard cannot place an order,
  move a stop, or clear the kill switch. Monitoring must never be a trading
  surface.
* **Missing data is normal** — ``state/``, ``logs/`` and ``reports/`` are
  gitignored runtime artefacts; on a fresh clone they do not exist yet and the
  dashboard must still render.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .config import Config
from .portfolio import PortfolioConfig, PortfolioGuard
from .risk import is_halted  # kill-switch file: state/HALT

ACCENT = "#6ee7b7"
NEG = "#fca5a5"
MUTED = "#94a3b8"
BG = "#0b1220"
CARD = "#131c2e"
LINE = "#243352"


# --------------------------------------------------------------------------- #
# data collection
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _latest_report(root: Path) -> Path | None:
    """Newest report directory that actually has an equity curve."""
    reports = root / "reports"
    if not reports.is_dir():
        return None
    candidates = [p for p in reports.iterdir() if p.is_dir() and (p / "equity.csv").exists()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "equity.csv").stat().st_mtime)


def _load_equity(path: Path, max_points: int = 480) -> dict[str, Any]:
    """Parse ``equity.csv`` into a downsampled series (keeps first/last point)."""
    import pandas as pd

    df = pd.read_csv(path)
    if "equity" not in df.columns:
        return {"timestamps": [], "equity": [], "benchmark": []}
    step = max(1, len(df) // max_points)
    trimmed = df.iloc[::step]
    if len(df) and trimmed.index[-1] != df.index[-1]:
        trimmed = pd.concat([trimmed, df.iloc[[-1]]])
    bench = (
        trimmed["benchmark"].tolist()
        if "benchmark" in trimmed.columns and trimmed["benchmark"].notna().any()
        else []
    )
    return {
        "timestamps": [str(t) for t in trimmed.get("timestamp", trimmed.index)],
        "equity": [float(v) for v in trimmed["equity"].ffill().fillna(0.0)],
        "benchmark": [float(v) for v in bench],
    }


def _load_decisions(log_dir: Path, limit: int = 200, event: str | None = None) -> list[dict[str, Any]]:
    if not log_dir.is_dir():
        return []
    files = sorted(log_dir.glob("decisions-*.jsonl"))
    rows: list[dict[str, Any]] = []
    for path in files[-3:]:
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # live.py writes `action`, older logs may write `event`
                row["event"] = row.get("event") or row.get("action") or "unknown"
                if event and row["event"] != event:
                    continue
                rows.append(row)
        except OSError:
            continue
    return rows[-limit:][::-1]


def _open_positions(state_dir: Path) -> list[dict[str, Any]]:
    if not state_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(state_dir.glob("live-*.json")):
        data = _read_json(path)
        if isinstance(data, dict) and data.get("position"):
            pos = data["position"]
            out.append(
                {
                    "file": path.name,
                    "side": pos.get("side"),
                    "entry": pos.get("entry"),
                    "stop": pos.get("stop"),
                    "qty": pos.get("qty"),
                    "bars_held": pos.get("bars_held"),
                    "symbol": data.get("symbol"),
                    "timeframe": data.get("timeframe"),
                }
            )
    return out


def _reports_index(root: Path) -> list[dict[str, Any]]:
    reports = root / "reports"
    if not reports.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(reports.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_dir():
            continue
        summary = _read_json(path / "summary.json") or {}
        metrics = summary.get("metrics", {})
        validation = _read_json(path / "validation.json") or {}
        rows.append(
            {
                "name": path.name,
                "has_html": (path / "report.html").exists(),
                "mtime": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M"
                ),
                "title": summary.get("title") or path.name,
                "return_pct": metrics.get("total_return_pct"),
                "sharpe": metrics.get("sharpe"),
                "trades": metrics.get("num_trades"),
                "verdict": validation.get("verdict"),
                "passed": validation.get("passed"),
                "total": validation.get("total"),
            }
        )
    return rows


@dataclass
class Snapshot:
    """Everything the dashboard shows, collected once per request."""

    cfg: Config
    root: Path
    generated_at: str = ""
    halted: bool = False
    latest_report: str | None = None
    equity: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    scorecard: dict[str, Any] = field(default_factory=dict)
    positions: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    reports: list[dict[str, Any]] = field(default_factory=list)
    log_files: list[str] = field(default_factory=list)
    portfolio: dict[str, Any] = field(default_factory=dict)
    ladder: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "version": __version__,
            "dry_run": self.cfg.live.dry_run,
            "strategy": self.cfg.strategy.name,
            "symbols": list(self.cfg.symbols),
            "timeframe": self.cfg.timeframe,
            "exchange": self.cfg.exchange.id,
            "halted": self.halted,
            "latest_report": self.latest_report,
            "metrics": self.metrics,
            "scorecard": self.scorecard,
            "positions": self.positions,
            "portfolio": self.portfolio,
            "ladder": self.ladder,
            "reports": self.reports,
            "decisions": self.decisions[:50],
        }


def snapshot(cfg: Config, root: Path | str = ".") -> Snapshot:
    root = Path(root)
    snap = Snapshot(cfg=cfg, root=root)
    snap.generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    snap.halted = is_halted(root / cfg.live.state_dir)
    snap.positions = _open_positions(root / cfg.live.state_dir)
    snap.reports = _reports_index(root)
    snap.decisions = _load_decisions(root / cfg.live.log_dir, limit=200)
    log_dir = root / cfg.live.log_dir
    if log_dir.is_dir():
        snap.log_files = sorted(p.name for p in log_dir.glob("decisions-*.jsonl"))[-7:]

    try:
        snap.portfolio = PortfolioGuard(
            PortfolioConfig(**vars(cfg.portfolio)), bot_id="dashboard", root=root
        ).snapshot()
    except Exception:
        snap.portfolio = {}

    try:
        from .scaling import ScalingLadder

        slug = cfg.symbols[0].replace("/", "").replace(":", "_").lower()
        bot_id = f"{slug}-{cfg.timeframe}-{cfg.strategy.name}"
        snap.ladder = ScalingLadder(
            cfg.scaling,
            bot_id,
            root=root,
            strategy=cfg.strategy.name,
            symbol=cfg.symbols[0],
            state_path=root / cfg.live.state_dir / f"live-{slug}-{cfg.timeframe}.json",
        ).status()
    except Exception:
        snap.ladder = {}

    latest = _latest_report(root)
    if latest is not None:
        snap.latest_report = latest.name
        summary = _read_json(latest / "summary.json") or {}
        snap.metrics = summary.get("metrics", {})
        snap.scorecard = summary.get("scorecard", {})
        snap.equity = _load_equity(latest / "equity.csv")
    return snap


# --------------------------------------------------------------------------- #
# rendering helpers
# --------------------------------------------------------------------------- #
def _svg_curve(series: list[float], width: int = 920, height: int = 260, color: str = ACCENT) -> str:
    if len(series) < 2:
        return '<p class="muted">لا توجد بيانات كافية لرسم المنحنى.</p>'
    lo, hi = min(series), max(series)
    span = (hi - lo) or 1.0
    pad = 8
    n = len(series)
    pts = []
    for i, value in enumerate(series):
        x = pad + i * (width - 2 * pad) / (n - 1)
        y = height - pad - (value - lo) * (height - 2 * pad) / span
        pts.append(f"{x:.1f},{y:.1f}")
    flat = " ".join(pts)
    area = f"{pad},{height - pad} {flat} {width - pad},{height - pad}"
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" height="{height}"
     role="img" aria-label="equity curve" preserveAspectRatio="none">
  <polygon points="{area}" fill="{color}" opacity="0.10"></polygon>
  <polyline points="{flat}" fill="none" stroke="{color}" stroke-width="2"
            stroke-linejoin="round" stroke-linecap="round"></polyline>
  <text x="{pad}" y="16" fill="{MUTED}" font-size="12">{hi:,.0f}</text>
  <text x="{pad}" y="{height - 2}" fill="{MUTED}" font-size="12">{lo:,.0f}</text>
</svg>"""


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "نعم" if value else "لا"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}{suffix}"
    return html.escape(str(value))


def _badge(text: str, color: str) -> str:
    return (
        f'<span class="badge" style="border-color:{color};color:{color}">{html.escape(text)}</span>'
    )


def _detail(row: dict[str, Any]) -> str:
    """Human-readable one-liner for a decision row (reason + a few details)."""
    reason = row.get("reason")
    details = row.get("details") or {}
    parts: list[str] = []
    if reason:
        parts.append(str(reason))
    if isinstance(details, dict):
        for key in ("in_position", "available_to_trade", "trades_today", "side", "qty", "level", "stop"):
            if key in details and details[key] not in (None, ""):
                parts.append(f"{key}={details[key]}")
    if not parts:
        parts.append(str(row.get("detail") or row.get("note") or ""))
    return " · ".join(p for p in parts if p)


def _page(title: str, body: str, nav_active: str = "status", refresh: int = 60) -> str:
    tabs = [("status", "/", "الحالة"), ("equity", "/equity", "المنحنى"), ("logs", "/logs", "السجلات"),
            ("reports", "/reports", "التقارير")]
    links = "".join(
        f'<a href="{href}" class="{"on" if key == nav_active else ""}">{label}</a>'
        for key, href, label in tabs
    )
    meta_refresh = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{meta_refresh}
<title>{html.escape(title)} · tflow</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:{BG}; color:#e6edf7;
         font-family: "SF Arabic","Segoe UI",Tahoma,Arial,sans-serif; line-height:1.6; }}
  header {{ border-bottom:1px solid {LINE}; padding:14px 22px; display:flex; gap:18px;
            align-items:center; flex-wrap:wrap; background:#0e1728; }}
  header h1 {{ font-size:18px; margin:0; font-weight:600; letter-spacing:.2px; }}
  nav a {{ color:{MUTED}; text-decoration:none; padding:6px 12px; border-radius:8px; font-size:14px; }}
  nav a:hover {{ background:#1b2740; color:#fff; }}
  nav a.on {{ background:#1d2b45; color:#fff; border:1px solid {LINE}; }}
  main {{ max-width:1080px; margin:0 auto; padding:22px; }}
  .grid {{ display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); }}
  .card {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:16px; }}
  .card h2 {{ font-size:13px; margin:0 0 10px; color:{MUTED}; font-weight:600;
              text-transform:uppercase; letter-spacing:.6px; }}
  .kpi {{ font-size:26px; font-weight:700; font-variant-numeric:tabular-nums; }}
  .badge {{ display:inline-block; border:1px solid; border-radius:999px; padding:2px 10px;
            font-size:12px; margin-inline-start:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ text-align:right; padding:7px 8px; border-bottom:1px solid {LINE}; white-space:nowrap; }}
  th {{ color:{MUTED}; font-weight:600; }}
  td {{ font-variant-numeric:tabular-nums; }}
  .muted {{ color:{MUTED}; }}
  .pos {{ color:{ACCENT}; }} .neg {{ color:{NEG}; }}
  .scroll {{ overflow-x:auto; }}
  footer {{ max-width:1080px; margin:0 auto; padding:8px 22px 30px; color:#5f6f8a; font-size:12px; }}
  code {{ background:#0b1524; padding:1px 6px; border-radius:6px; font-size:12.5px; }}
  a {{ color:#93c5fd; }}
</style>
</head>
<body>
<header>
  <h1>tflow · لوحة المراقبة</h1>
  <nav>{links}</nav>
</header>
<main>{body}</main>
<footer>قراءة فقط · لا تُرسل هذه اللوحة أي أمر تداول · tflow {html.escape(__version__)}</footer>
</body>
</html>"""


def render_status(snap: Snapshot) -> str:
    m = snap.metrics
    ret = m.get("total_return_pct")
    ret_cls = "pos" if isinstance(ret, (int, float)) and ret >= 0 else "neg"
    dd = m.get("max_drawdown_pct")
    halt = (
        _badge("متوقف — state/HALT", NEG)
        if snap.halted
        else _badge("يعمل", ACCENT)
    )
    dry = _badge("DRY_RUN", "#fcd34d") if snap.cfg.live.dry_run else _badge("LIVE", NEG)
    cards = f"""
<div class="grid">
  <div class="card"><h2>العائد الكلي</h2>
    <div class="kpi {ret_cls}">{_fmt(ret, suffix='%')}</div>
    <div class="muted">آخر تقرير: {html.escape(snap.latest_report or 'لا يوجد')}</div></div>
  <div class="card"><h2>أقصى تراجع</h2><div class="kpi neg">{_fmt(dd, suffix='%')}</div></div>
  <div class="card"><h2>شارب</h2><div class="kpi">{_fmt(m.get('sharpe'))}</div></div>
  <div class="card"><h2>عدد الصفقات</h2><div class="kpi">{_fmt(m.get('num_trades'), 0)}</div></div>
</div>
<div class="grid" style="margin-top:14px">
  <div class="card"><h2>الوضع</h2>
    <div>{halt} {dry}</div>
    <div class="muted" style="margin-top:8px">
      الاستراتيجية: <code>{html.escape(snap.cfg.strategy.name)}</code> ·
      الإطار: <code>{html.escape(snap.cfg.timeframe)}</code> ·
      المنصة: <code>{html.escape(snap.cfg.exchange.id)}</code>
    </div></div>
  <div class="card"><h2>الأصول</h2>
    <div>{html.escape(', '.join(snap.cfg.symbols))}</div>
    <div class="muted" style="margin-top:8px">رأس المال: {_fmt(snap.cfg.risk.start_equity, 0, ' $')}</div></div>
  <div class="card"><h2>مخاطرة المحفظة</h2>
    <div class="kpi">{_fmt(snap.portfolio.get('total_open_risk', 0) * 100, 2, '%')}</div>
    <div class="muted">
      السقف: {_fmt(snap.portfolio.get('max_total_risk', 0) * 100, 0, '%')} ·
      المتاح: {_fmt(snap.portfolio.get('remaining_budget', 0) * 100, 2, '%')}<br>
      بوتات نشطة: {len(snap.portfolio.get('bots') or {})}
    </div></div>
  <div class="card"><h2>سلّم التوسّع</h2>
    <div class="kpi">×{_fmt(snap.ladder.get('multiplier', 1.0), 3)}</div>
    <div class="muted">
      المرحلة: {html.escape(str(snap.ladder.get('stage') or 'غير مُدار'))}<br>
      البوابات: {_fmt(snap.ladder.get('gates', {}).get('passed', 0), 0)}/
      {_fmt(snap.ladder.get('gates', {}).get('total', 5), 0)} ·
      {_fmt(snap.ladder.get('days_in_stage', 0), 0)} يوم
    </div></div>
  <div class="card"><h2>المخاطرة</h2>
    <div class="muted">
      لكل صفقة: {_fmt(snap.cfg.risk.risk_per_trade * 100, 2, '%')} ·
      وقف صارم: {_fmt(snap.cfg.risk.hard_stop_pct * 100, 1, '%')}<br>
      القواطع: {_fmt(snap.cfg.circuit_breakers.daily * 100, 0, '%')} /
      {_fmt(snap.cfg.circuit_breakers.weekly * 100, 0, '%')} /
      {_fmt(snap.cfg.circuit_breakers.monthly * 100, 0, '%')}
    </div></div>
</div>"""
    pos_rows = "".join(
        f"<tr><td>{html.escape(str(p.get('symbol')))}</td><td>{html.escape(str(p.get('side')))}</td>"
        f"<td>{_fmt(p.get('entry'), 2)}</td><td>{_fmt(p.get('stop'), 2)}</td>"
        f"<td>{_fmt(p.get('bars_held'), 0)}</td></tr>"
        for p in snap.positions
    ) or '<tr><td colspan="5" class="muted">لا توجد مراكز مفتوحة.</td></tr>'
    dec_rows = "".join(
        f"<tr><td>{html.escape(str(d.get('ts', '')))}</td>"
        f"<td>{html.escape(str(d.get('event', '')))}</td>"
        f"<td>{html.escape(str(d.get('symbol', '')))}</td>"
        f"<td>{html.escape(str(d.get('reason') or d.get('detail') or d.get('note') or ''))}</td></tr>"
        for d in snap.decisions[:15]
    ) or '<tr><td colspan="4" class="muted">لا قرارات مسجّلة بعد — شغّل <code>tflow paper</code>.</td></tr>'

    body = f"""
{cards}
<div class="card" style="margin-top:14px"><h2>المراكز المفتوحة</h2>
  <div class="scroll"><table>
    <tr><th>الأصل</th><th>الاتجاه</th><th>الدخول</th><th>الوقف</th><th>شموع</th></tr>
    {pos_rows}
  </table></div></div>
<div class="card" style="margin-top:14px"><h2>آخر القرارات</h2>
  <div class="scroll"><table>
    <tr><th>الوقت</th><th>القرار</th><th>الأصل</th><th>السعر</th><th>الرصيد</th><th>السبب</th></tr>
    {dec_rows}
  </table></div></div>
<p class="muted">آخر تحديث: {html.escape(snap.generated_at)}</p>"""
    return _page("الحالة", body, "status")


def render_equity(snap: Snapshot) -> str:
    m = snap.metrics
    curve = _svg_curve(snap.equity.get("equity", []))
    bench_curve = (
        _svg_curve(snap.equity.get("benchmark", []), height=140, color="#93c5fd")
        if snap.equity.get("benchmark")
        else ""
    )
    checks = snap.scorecard.get("checks", []) or []
    rows = "".join(
        f"<tr><td>{html.escape(str(c.get('label') or c.get('name') or ''))}</td>"
        f"<td class=\"{'pos' if c.get('passed') else 'neg'}\">{'✓' if c.get('passed') else '✗'}</td>"
        f"<td class=\"muted\">{html.escape(str(c.get('detail') or c.get('value') or ''))}</td></tr>"
        for c in checks
    )
    scorecard = (
        f'<div class="card" style="margin-top:14px"><h2>بطاقة التقييم</h2>'
        f'<div class="scroll"><table><tr><th>البند</th><th>النتيجة</th><th>التفصيل</th></tr>{rows}</table></div></div>'
        if checks
        else ""
    )
    body = f"""
<div class="card"><h2>منحنى رأس المال — {html.escape(snap.latest_report or 'لا يوجد تقرير')}</h2>
  {curve}
  <div class="grid" style="margin-top:12px">
    <div><h2>الرأس المال النهائي</h2><div class="kpi">{_fmt(m.get('end_equity'), 0, ' $')}</div></div>
    <div><h2>الاحتمالية (R)</h2><div class="kpi">{_fmt(m.get('expectancy_r'))}</div></div>
    <div><h2>معامل الربح</h2><div class="kpi">{_fmt(m.get('profit_factor'))}</div></div>
    <div><h2>نسبة الفوز</h2><div class="kpi">{_fmt(m.get('win_rate_pct'), 1, '%')}</div></div>
  </div>
</div>
{"<div class='card' style='margin-top:14px'><h2>المرجع: الشراء والاحتفاظ</h2>" + bench_curve + "</div>" if bench_curve else ""}
{scorecard}
<p class="muted">الفترة: {html.escape(str(m.get('period_start', '—')))} → {html.escape(str(m.get('period_end', '—')))}</p>"""
    return _page("المنحنى", body, "equity")


def render_logs(snap: Snapshot, event: str | None = None, limit: int = 200) -> str:
    rows_data = _load_decisions(snap.root / snap.cfg.live.log_dir, limit=limit, event=event)
    rows = "".join(
        f"<tr><td>{html.escape(str(d.get('ts', '')))}</td>"
        f"<td>{html.escape(str(d.get('event', '')))}</td>"
        f"<td>{html.escape(str(d.get('symbol', '')))}</td>"
        f"<td>{_fmt(d.get('price'))}</td>"
        f"<td>{_fmt(d.get('equity'), 0)}</td>"
        f"<td>{html.escape(str(d.get('regime') or ''))}</td>"
        f"<td class=\"muted\">{html.escape(_detail(d))}</td></tr>"
        for d in rows_data
    ) or '<tr><td colspan="7" class="muted">لا سجلات بعد. السجلات تُكتب في <code>logs/decisions-*.jsonl</code>.</td></tr>'
    files = " · ".join(f"<code>{html.escape(f)}</code>" for f in snap.log_files) or '<span class="muted">—</span>'
    events = ["", "idle", "manage", "entry", "exit", "blocked", "skip", "halt", "error", "reject"]
    chips = " ".join(
        f'<a class="{"on" if (event or "") == e else ""}" href="/logs{("?event=" + e) if e else ""}">'
        f"{html.escape(e or 'الكل')}</a>"
        for e in events
    )
    body = f"""
<div class="card"><h2>ملفات السجل</h2>{files}
  <div style="margin-top:10px" class="chips">
    <nav style="display:flex;gap:6px;flex-wrap:wrap">{chips}</nav>
  </div></div>
<div class="card" style="margin-top:14px"><h2>سجل القرارات ({len(rows_data)})</h2>
  <div class="scroll"><table>
    <tr><th>الوقت</th><th>القرار</th><th>الأصل</th><th>السعر</th><th>الرصيد</th><th>النظام</th><th>التفصيل</th></tr>
    {rows}
  </table></div></div>"""
    return _page("السجلات", body, "logs")


def render_reports(snap: Snapshot) -> str:
    cells: list[str] = []
    for r in snap.reports:
        name = html.escape(r["name"])
        label = f'<a href="/report/{name}">{name}</a>' if r["has_html"] else name
        cells.append(
            f"<tr><td>{label}</td>"
            f"<td>{_fmt(r.get('return_pct'), suffix='%')}</td>"
            f"<td>{_fmt(r.get('sharpe'))}</td>"
            f"<td>{_fmt(r.get('trades'), 0)}</td>"
            f"<td>{html.escape(str(r.get('verdict') or '—'))}</td>"
            f"<td class='muted'>{html.escape(r['mtime'])}</td></tr>"
        )
    rows = "".join(cells) or '<tr><td colspan="6" class="muted">لا تقارير بعد. شغّل <code>tflow backtest</code>.</td></tr>'
    body = f"""
<div class="card"><h2>التقارير ({len(snap.reports)})</h2>
  <div class="scroll"><table>
    <tr><th>الاسم</th><th>العائد</th><th>شارب</th><th>صفقات</th><th>الحكم</th><th>آخر تعديل</th></tr>
    {rows}
  </table></div></div>
<p class="muted">افتح أي تقرير كصفحة HTML كاملة من الرابط أعلاه.</p>"""
    return _page("التقارير", body, "reports")


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
def _safe_report(root: Path, name: str) -> Path | None:
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    if not all(ch.isalnum() or ch in "-_.:" for ch in name):
        return None
    path = (root / "reports" / name / "report.html").resolve()
    reports_root = (root / "reports").resolve()
    if reports_root not in path.parents or not path.is_file():
        return None
    return path


def make_handler(cfg: Config, root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "tflow-dashboard"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep the console clean
            return

        def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _html(self, text: str, code: int = 200) -> None:
            self._send(code, text.encode("utf-8"))

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
            self.do_GET(head_only=True)

        def do_GET(self, head_only: bool = False) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)
            try:
                if path == "/healthz":
                    self._send(200, b"ok", "text/plain; charset=utf-8")
                    return
                snap = snapshot(cfg, root)
                if path == "/api/status":
                    payload = json.dumps(snap.as_dict(), ensure_ascii=False, default=str).encode()
                    self._send(200, payload, "application/json; charset=utf-8")
                    return
                if path == "/":
                    self._html(render_status(snap))
                elif path == "/equity":
                    self._html(render_equity(snap))
                elif path == "/logs":
                    event = (query.get("event") or [None])[0] or None
                    self._html(render_logs(snap, event=event))
                elif path == "/reports":
                    self._html(render_reports(snap))
                elif path.startswith("/report/"):
                    name = path.split("/report/", 1)[1]
                    target = _safe_report(root, name)
                    if target is None:
                        self._html(_page("غير موجود", '<div class="card">التقرير غير موجود.</div>'), 404)
                    else:
                        self._send(200, target.read_bytes())
                else:
                    self._html(_page("غير موجود", '<div class="card">الصفحة غير موجودة. <a href="/">الحالة</a></div>'), 404)
            except BrokenPipeError:
                return
            except Exception as exc:  # never let the dashboard die on bad data
                self._html(
                    _page("خطأ", f'<div class="card"><h2>خطأ</h2><pre>{html.escape(str(exc))}</pre></div>'),
                    500,
                )

    return Handler


def make_server(
    cfg: Config, root: Path | str = ".", host: str = "0.0.0.0", port: int = 8787
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(cfg, Path(root)))
    server.daemon_threads = True
    return server


def serve(cfg: Config, root: Path | str = ".", host: str = "0.0.0.0", port: int = 8787) -> None:
    server = make_server(cfg, root, host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"🖥️  لوحة المراقبة: {url}  (قراءة فقط · Ctrl+C للإيقاف)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 تم إيقاف اللوحة.")
    finally:
        server.server_close()
