"""Research journal (catalog step 5: organise research, Notion-style).

Every experiment writes one append-only JSONL record plus a human-readable
Markdown entry. The JSONL is the machine view (one line per run, easy to diff and
to load into Notion/Airtable via their APIs or a CSV import); the Markdown is
what you read when you ask *"why did I believe this worked?"* three months later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import Config


@dataclass
class JournalEntry:
    strategy: str
    symbol: str
    timeframe: str
    stage: str                      # research | backtest | validate | paper | live
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    verdict: str = ""
    notes: str = ""
    source: str = ""
    tags: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "strategy": self.strategy,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "stage": self.stage,
            "params": self.params,
            "metrics": self.metrics,
            "verdict": self.verdict,
            "notes": self.notes,
            "source": self.source,
            "tags": self.tags,
            "artifacts": self.artifacts,
        }


class Journal:
    def __init__(self, root: str | Path = "journal") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.root / "experiments.jsonl"
        self.markdown = self.root / "research-log.md"

    def add(self, entry: JournalEntry) -> dict[str, Any]:
        record = entry.to_dict()
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
        if not self.markdown.exists():
            self.markdown.write_text(
                "# سجل البحث — TFlow\n\nكل تجربة تُسجَّل هنا: الفكرة، الاختبار، النتيجة، والقرار.\n",
                encoding="utf-8",
            )
        metrics_line = " · ".join(
            f"{k}={record['metrics'][k]}"
            for k in ("total_return_pct", "sharpe", "max_drawdown_pct", "num_trades")
            if k in record["metrics"]
        )
        with self.markdown.open("a", encoding="utf-8") as fh:
            fh.write(
                f"\n## {record['ts'][:16]} — {entry.strategy} / {entry.symbol} ({entry.stage})\n\n"
                f"- **الحكم:** {entry.verdict or '—'}\n"
                f"- **المقاييس:** {metrics_line or '—'}\n"
                f"- **المصدر:** {entry.source or '—'}\n"
                f"- **ملاحظات:** {entry.notes or '—'}\n"
            )
        return record

    def entries(self) -> list[dict[str, Any]]:
        if not self.jsonl.exists():
            return []
        out = []
        for line in self.jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def to_csv(self, path: str | Path | None = None) -> Path:
        """Flat CSV for a Notion / spreadsheet import (one row per experiment)."""
        import csv

        out = Path(path) if path else self.root / "experiments.csv"
        rows = self.entries()
        fields = ["ts", "strategy", "symbol", "timeframe", "stage", "verdict", "source",
                  "total_return_pct", "sharpe", "max_drawdown_pct", "num_trades"]
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                flat = {**row, **{k: row.get("metrics", {}).get(k) for k in fields if k in ("total_return_pct", "sharpe", "max_drawdown_pct", "num_trades")}}
                writer.writerow(flat)
        return out


# --------------------------------------------------------------------------- #
# research checklist (catalog phases 1 & 6)
# --------------------------------------------------------------------------- #

CHECKLIST: list[tuple[str, str]] = [
    ("research", "اكتب الفكرة ومصدرها (ورقة، فيديو، كتاب)"),
    ("research", "صنّف نظام السوق المستهدف: bull / bear / chop"),
    ("research", "حدّد الأطر الزمنية: تأكيد الاتجاه على 4h والدخول على 1h"),
    ("backtest", "شغّل اختباراً رجعياً على 2000+ شمعة مع رسوم وانزلاق"),
    ("backtest", "قارن النتيجة مع الشراء والاحتفاظ"),
    ("validate", "اختبار خارج العينة (Out-of-Sample)"),
    ("validate", "اختبار المشي للأمام (Walk-Forward) — 3 نوافذ على الأقل"),
    ("validate", "اختبار التبادل (Permutation) — p ≤ 0.05"),
    ("validate", "محاكاة مونت كارلو للصفقات — DD95 < 35%"),
    ("paper", "تشغيل ورقي 30 يوماً على الأقل على بيانات حقيقية"),
    ("live", "بدء بمبلغ رمزي (1$) لمدة 30 يوماً"),
    ("live", "مقارنة الأداء الحي مع الاختبار الرجعي أسبوعياً"),
    ("live", "زيادة الحجم 25% فقط بعد 30 يوماً ناجحة"),
]


def checklist_markdown(config: Config | None = None, done: Iterable[str] = ()) -> str:
    done_set = set(done)
    lines = ["# قائمة التحقق قبل المال الحقيقي", ""]
    for i, (stage, item) in enumerate(CHECKLIST, start=1):
        mark = "x" if f"{stage}:{i}" in done_set else " "
        lines.append(f"- [{mark}] **{stage}** — {item}")
    if config:
        lines += [
            "",
            "## إعدادات هذا البوت",
            "",
            f"- الرمز: `{', '.join(config.symbols)}` — الإطار: `{config.timeframe}` (تأكيد `{config.higher_timeframe}`)",
            f"- الاستراتيجية: `{config.strategy.name}`",
            f"- المخاطرة لكل صفقة: `{config.risk.risk_per_trade:.2%}` — أقصى رافعة: `{config.risk.max_leverage:g}x`",
            f"- دوائر الأمان: يومي `{config.circuit_breakers.daily:.0%}` / أسبوعي `{config.circuit_breakers.weekly:.0%}` / شهري `{config.circuit_breakers.monthly:.0%}`",
        ]
    return "\n".join(lines) + "\n"
