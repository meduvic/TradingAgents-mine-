"""The scaling ladder: how much real money a bot has earned the right to touch.

The catalogue (step 26) does not say "go live when the backtest looks good". It
says: backtest and validate, then thirty days on paper, then a tiny real amount,
and only then grow by 1.25x every thirty days. That is a *ladder*, and a ladder
is worth nothing if the levels are judgement calls remembered only in someone's
head. This module turns it into state on disk.

Three properties matter:

1. **Promotion needs evidence, not enthusiasm.** Moving to ``validated`` requires
   five out of five gates in the newest ``reports/validate-*/validation.json``;
   moving from ``paper`` to ``micro`` requires thirty days *on paper*; growing on
   ``ramp`` requires thirty days and a positive measured return for that stage.
2. **The ladder can only shrink risk, never grow it.** Each stage maps to a
   multiplier that is applied *on top of* the portfolio guard, so a bot the ladder
   distrusts still cannot exceed the 5 % portfolio ceiling.
3. **A fresh install is unmanaged, not restricted.** If no ladder file exists the
   multiplier is 1.0 and behaviour is exactly what it was before — so old tests,
   old state and old deployments keep working until someone opts in with
   ``tflow scale init``.

Once a file exists, ``research`` / ``validated`` / ``paper`` all map to a
multiplier of **zero**: not "small", zero. Paper trading is simulated by
:class:`tflow.broker.PaperExecutor`; a live bot parked on the paper rung has no
business sending orders at all.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ScalingConfig

Stage = str


class ScalingError(RuntimeError):
    """A promotion was refused, with a reason the operator can act on."""


@dataclass(frozen=True)
class Rung:
    key: Stage
    label: str
    capital: str
    min_days: int
    min_gates: int

    @property
    def needs_money(self) -> bool:
        return self.key in ("micro", "ramp")


# Order matters: promotion walks this tuple.
RUNGS: tuple[Rung, ...] = (
    Rung("research", "بحث واختبار رجعي", "لا مال", 0, 0),
    Rung("validated", "اجتاز البوابات الخمس", "لا مال", 0, 5),
    Rung("paper", "تداول ورقي", "لا مال", 0, 5),
    Rung("micro", "مبلغ حقيقي صغير", "حقيقي · صغير", 30, 5),
    Rung("ramp", "تصعيد ×1.25 كل 30 يوماً", "حقيقي · متزايد", 30, 5),
)
RUNGS_BY_KEY = {r.key: r for r in RUNGS}
KEYS = [r.key for r in RUNGS]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        parsed = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _days_between(start: str | None, end: datetime | None = None) -> float:
    began = _parse(start)
    if began is None:
        return 0.0
    return max(0.0, ((end or datetime.now(timezone.utc)) - began).total_seconds() / 86_400)


# --------------------------------------------------------------------------- #
# validation evidence
# --------------------------------------------------------------------------- #


@dataclass
class Gates:
    passed: int = 0
    total: int = 0
    verdict: str = "none"
    source: str = ""

    @property
    def ok(self) -> bool:
        return self.total > 0 and self.passed == self.total

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def latest_gates(reports_dir: str | Path, strategy: str, symbol: str = "") -> Gates:
    """Read the newest validation report for ``strategy`` on ``symbol``.

    ``symbol`` matters: BTC gates say nothing about an ETH bot, and mixing the two
    is exactly the kind of quiet optimism the ladder exists to prevent.
    """
    root = Path(reports_dir)
    if not root.is_dir():
        return Gates(source=f"no reports directory at {root}")
    slug = symbol.replace("/", "").replace(":", "_").upper()
    pattern = f"validate-{strategy}-{slug}*" if slug else f"validate-{strategy}-*"
    candidates = [
        p / "validation.json"
        for p in root.glob(pattern)
        if (p / "validation.json").is_file()
    ]
    if not candidates:
        return Gates(source=f"no validation.json for '{strategy}' in {root}")
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    try:
        raw = json.loads(newest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Gates(source=f"unreadable {newest}: {exc}")
    return Gates(
        passed=int(raw.get("passed") or 0),
        total=int(raw.get("total") or 0),
        verdict=str(raw.get("verdict") or "unknown"),
        source=str(newest),
    )


# --------------------------------------------------------------------------- #
# per-bot ladder state
# --------------------------------------------------------------------------- #


@dataclass
class LadderState:
    bot: str
    stage: Stage = "research"
    since: str = field(default_factory=_now)
    ramp_step: int = 0
    equity_ref: float | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ScalingLadder:
    """The ladder for one bot, persisted in ``state/scaling.json``."""

    def __init__(
        self,
        cfg: ScalingConfig,
        bot_id: str,
        *,
        root: str | Path = ".",
        strategy: str = "",
        symbol: str = "",
        state_path: str | Path | None = None,
        reports_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.bot_id = bot_id
        self.root = Path(root)
        self.strategy = strategy or bot_id
        self.symbol = symbol
        self.path = self.root / cfg.state_file
        self.state_path = Path(state_path) if state_path else None
        self.reports_dir = Path(reports_dir) if reports_dir else self.root / cfg.reports_dir

    # -- storage ----------------------------------------------------------- #

    def _read_all(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"bots": {}}
        if not isinstance(data.get("bots"), dict):
            return {"bots": {}}
        return data

    def _write_all(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data["updated_at"] = _now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def load(self) -> LadderState | None:
        raw = (self._read_all().get("bots") or {}).get(self.bot_id)
        if not isinstance(raw, dict):
            return None
        known = {f for f in LadderState.__dataclass_fields__}
        return LadderState(**{k: v for k, v in raw.items() if k in known and k != "bot"} | {"bot": self.bot_id})

    def save(self, state: LadderState) -> None:
        data = self._read_all()
        bots = data.setdefault("bots", {})
        bots[self.bot_id] = {k: v for k, v in state.to_dict().items() if k != "bot"}
        self._write_all(data)

    # -- derived facts ----------------------------------------------------- #

    def multiplier(self) -> float:
        """Risk multiplier for this bot right now (1.0 while unmanaged)."""
        state = self.load()
        if state is None or not self.cfg.enabled:
            return 1.0
        return self._multiplier_for(state.stage, state.ramp_step)

    def min_days(self, target: Rung) -> int:
        """How long the rung must last before the next promotion (config-driven)."""
        if target.key == "micro":
            return self.cfg.paper_days
        if target.key == "ramp":
            return self.cfg.live_days
        return target.min_days

    def _multiplier_for(self, stage: Stage, ramp_step: int) -> float:
        if stage in ("research", "validated", "paper"):
            return 0.0
        base = max(0.0, self.cfg.micro_multiplier)
        if stage == "micro":
            return min(1.0, base)
        return min(1.0, base * (self.cfg.ramp_factor ** max(0, ramp_step)))

    def _equity_now(self) -> float | None:
        if self.state_path is None or not self.state_path.is_file():
            return None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        equity = raw.get("equity")
        try:
            return float(equity) if equity is not None else None
        except (TypeError, ValueError):
            return None

    def stage_return_pct(self, state: LadderState | None = None, override: float | None = None) -> float | None:
        """Return since the current rung began, or ``override`` when supplied."""
        if override is not None:
            return float(override)
        state = state or self.load()
        if state is None or not state.equity_ref:
            return None
        equity = self._equity_now()
        if equity is None:
            return None
        return (equity / float(state.equity_ref) - 1.0) * 100.0

    # -- reads ------------------------------------------------------------- #

    def status(self, *, override_return: float | None = None) -> dict[str, Any]:
        state = self.load()
        gates = latest_gates(self.reports_dir, self.strategy, self.symbol)
        if state is None:
            return {
                "bot": self.bot_id,
                "managed": False,
                "stage": None,
                "label": "غير مُدار — المضاعف 1.0",
                "multiplier": 1.0,
                "days_in_stage": 0.0,
                "gates": gates.to_dict(),
                "next": None,
                "blockers": ["لم يُبدأ السلّم: نفّذ `tflow scale init` لتقييد هذا البوت"],
                "history": [],
            }
        rung = RUNGS_BY_KEY.get(state.stage, RUNGS[0])
        days = _days_between(state.since)
        nxt = KEYS[KEYS.index(rung.key) + 1] if KEYS.index(rung.key) + 1 < len(KEYS) else None
        blockers: list[str] = []
        if nxt:
            blockers = self._blockers(state, RUNGS_BY_KEY[nxt], gates, days, override_return)
        return {
            "bot": self.bot_id,
            "managed": True,
            "stage": state.stage,
            "label": rung.label,
            "capital": rung.capital,
            "multiplier": self._multiplier_for(state.stage, state.ramp_step),
            "since": state.since,
            "days_in_stage": round(days, 2),
            "days_required": self.min_days(RUNGS_BY_KEY[nxt]) if nxt else 0,
            "ramp_step": state.ramp_step,
            "stage_return_pct": (
                round(v, 4) if (v := self.stage_return_pct(state, override_return)) is not None else None
            ),
            "gates": gates.to_dict(),
            "next": nxt,
            "next_label": RUNGS_BY_KEY[nxt].label if nxt else None,
            "blockers": blockers,
            "history": state.history[-10:],
        }

    def _blockers(
        self,
        state: LadderState,
        target: Rung,
        gates: Gates,
        days: float,
        override_return: float | None,
    ) -> list[str]:
        blockers: list[str] = []
        if gates.passed < target.min_gates:
            blockers.append(
                f"البوابات {gates.passed}/{gates.total or 5} — المطلوب {target.min_gates}/{5} ({gates.source})"
            )
        required = self.min_days(target)
        if required and days < required:
            blockers.append(f"أيام المرحلة {days:.1f} — المطلوب {required}")
        if target.key == "ramp":
            grew = self.stage_return_pct(state, override_return)
            if grew is None:
                blockers.append("لا عائد مقاس لهذه المرحلة — مرّر --return-pct أو شغّل البوت ليسجّل رأس المال")
            elif grew <= 0:
                blockers.append(f"عائد المرحلة {grew:.2f}% — التصعيد لا يبدأ بخسارة")
        return blockers

    # -- writes ------------------------------------------------------------ #

    def init(self, stage: Stage = "research", note: str = "") -> LadderState:
        if stage not in RUNGS_BY_KEY:
            raise ScalingError(f"مرحلة غير معروفة: {stage} (المتاح: {', '.join(KEYS)})")
        existing = self.load()
        if existing is not None:
            raise ScalingError(f"السلّم موجود بالفعل لهذا البوت عند '{existing.stage}' — استخدم promote/demote")
        state = LadderState(bot=self.bot_id, stage=stage, equity_ref=self._equity_now())
        state.history.append({"at": _now(), "action": "init", "stage": stage, "note": note})
        self.save(state)
        return state

    def promote(self, note: str = "", *, confirm: bool = False, return_pct: float | None = None) -> dict[str, Any]:
        state = self.load()
        if state is None:
            raise ScalingError("لا يوجد سلّم لهذا البوت — ابدأ بـ `tflow scale init`")
        idx = KEYS.index(state.stage)
        if idx + 1 >= len(KEYS):
            raise ScalingError("البوت في أعلى السلّم (ramp) — التصعيد التالي بعد 30 يوماً: `promote` مرة أخرى")
        target = RUNGS[idx + 1]
        gates = latest_gates(self.reports_dir, self.strategy, self.symbol)
        days = _days_between(state.since)
        blockers = self._blockers(state, target, gates, days, return_pct)
        if blockers:
            raise ScalingError(" · ".join(blockers))
        if target.needs_money and not confirm:
            raise ScalingError(f"'{target.label}' يعني مالاً حقيقياً — أعد الأمر مع --confirm-live")

        prev_equity = self._equity_now()
        state.stage = target.key
        state.since = _now()
        if target.key == "ramp":
            state.ramp_step += 1
        if prev_equity is not None:
            state.equity_ref = prev_equity
        state.history.append(
            {
                "at": _now(),
                "action": "promote",
                "stage": target.key,
                "from": RUNGS[idx].key,
                "days_in_prev": round(days, 2),
                "gates": f"{gates.passed}/{gates.total}",
                "return_pct": return_pct,
                "multiplier": self._multiplier_for(state.stage, state.ramp_step),
                "note": note,
            }
        )
        self.save(state)
        return self.status()

    def demote(self, reason: str = "", to: Stage = "research") -> dict[str, Any]:
        if to not in RUNGS_BY_KEY:
            raise ScalingError(f"مرحلة غير معروفة: {to}")
        state = self.load()
        if state is None:
            raise ScalingError("لا يوجد سلّم لهذا البوت")
        previous = state.stage
        state.stage = to
        state.since = _now()
        state.ramp_step = 0
        state.equity_ref = self._equity_now()
        state.history.append(
            {"at": _now(), "action": "demote", "to": to, "from": previous, "reason": reason}
        )
        self.save(state)
        return self.status()


def is_money_stage(stage: Stage | None) -> bool:
    return stage in ("micro", "ramp")
