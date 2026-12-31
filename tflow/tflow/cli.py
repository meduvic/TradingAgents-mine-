"""TFlow command line.

Typical first session (no exchange, no keys, nothing to lose):

    python -m tflow backtest --source synthetic --strategy breakout
    python -m tflow validate --source synthetic --quick
    python -m tflow paper --source synthetic --iterations 200
    python -m tflow status

Then, with real data and a trade-only API key:

    python -m tflow fetch --symbol BTC/USDT --timeframe 1h --bars 5000
    python -m tflow backtest --source csv --csv data/BTCUSDT_1h.csv
    python -m tflow paper --source ccxt --symbol BTC/USDT
    python -m tflow live  --symbol BTC/USDT --i-understand-live-trading
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import __version__
from .backtest.engine import run_backtest
from .backtest.metrics import scorecard
from .backtest.validation import (
    PARAM_GRIDS,
    optimize,
    validate,
    walk_forward,
)
from .broker import BotState
from .config import Config, ConfigError, load_config
from .data import (
    DataError,
    DataSource,
    ExchangeSession,
    attach_funding,
    attach_liquidations,
    generate_synthetic,
    infer_timeframe,
    prepare_multi_timeframe,
    read_csv,
    read_funding_csv,
    read_liquidations_csv,
    resample_ohlcv,
    synthetic_funding,
    synthetic_liquidations,
    write_csv,
)
from .journal import Journal, JournalEntry, checklist_markdown
from .live import build_bot
from .report import write_report
from .risk import CircuitBreakers, halt, is_halted, resume
from .strategies import available, get_strategy

log = logging.getLogger("tflow")

ROOT = Path(".").resolve()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _setup_logging(verbose: bool, quiet: bool = False) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv  # noqa: PLC0415 - optional

        load_dotenv(override=False)
    except ImportError:
        pass


def _config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config) if args.config else Config.load()
    overrides: dict[str, Any] = {}
    if getattr(args, "symbol", None):
        overrides["symbols"] = [args.symbol]
    if getattr(args, "timeframe", None):
        overrides["timeframe"] = args.timeframe
    if getattr(args, "higher_timeframe", None):
        overrides["higher_timeframe"] = args.higher_timeframe
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    if getattr(args, "strategy", None):
        cfg.strategy.name = args.strategy
    return cfg


def _data(
    cfg: Config,
    args: argparse.Namespace,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    allow_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Return (bars, source_label). Never fabricates data silently in live paths."""
    symbol = symbol or cfg.symbols[0]
    timeframe = timeframe or cfg.timeframe
    source = getattr(args, "source", "auto") or "auto"
    bars = int(getattr(args, "bars", 0) or cfg.data.synthetic_bars)
    seed = int(getattr(args, "seed", 0) or cfg.data.synthetic_seed)
    scale = float(getattr(args, "data_scale", 1.0) or 1.0)
    bars = max(int(bars * scale), 300)

    def synthetic(reason: str = "") -> tuple[pd.DataFrame, str]:
        if reason:
            print(f"⚠️  {reason} — falling back to synthetic data (offline demo).", file=sys.stderr)
        df = generate_synthetic(
            bars=bars, timeframe=timeframe, seed=seed, start_price=_seed_price(symbol)
        )
        return df, "synthetic"

    if source == "synthetic":
        return synthetic()
    if source == "csv":
        path = getattr(args, "csv", None)
        if not path:
            raise DataError("--csv is required when --source csv")
        raw = read_csv(path)
        native = infer_timeframe(raw.index)
        label = f"csv:{path}"
        if native and native != timeframe:
            raw = resample_ohlcv(raw, timeframe)
            label = f"{label} ({native}→{timeframe})"
        return raw, label

    session = ExchangeSession(
        exchange_id=cfg.exchange.id,
        market_type=cfg.exchange.market_type,
        sandbox=cfg.exchange.sandbox,
        **dict(zip(("api_key", "secret"), cfg.exchange.credentials())),
    )
    ds = DataSource(
        source="ccxt",
        cache_dir=Path(cfg.data.cache_dir),
        exchange=session,
        synthetic_seed=seed,
        synthetic_bars=bars,
    )
    try:
        df = ds.load(symbol, timeframe, bars=bars, refresh=bool(getattr(args, "refresh", False)))
        label = f"ccxt:{cfg.exchange.id}"
        if len(df) < 250 and allow_synthetic_fallback:
            return synthetic(f"only {len(df)} candles available")
        return df, label
    except Exception as exc:
        if allow_synthetic_fallback and source == "auto":
            return synthetic(f"exchange unavailable ({str(exc).splitlines()[0][:90]})")
        raise


def _seed_price(symbol: str) -> float:
    from .data import _seed_price as sp

    return sp(symbol)


def _with_liquidations(
    df: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, str | None]:
    """Attach liquidation pressure from a CSV or synthetic bursts (step 1)."""
    explicit = getattr(args, "liquidations_csv", None)
    path: Path | None = None
    if explicit:
        path = Path(explicit)
    else:
        csv_path = getattr(args, "csv", None)
        if csv_path:
            candidates = sorted(Path(csv_path).parent.glob("*liquid*.csv"))
            if candidates:
                path = candidates[0]
    if path is not None:
        series = read_liquidations_csv(path)
        return attach_liquidations(df, series), f"liquidations:{path.name} ({len(series):,})"
    if getattr(args, "synthetic_liquidations", False):
        series = synthetic_liquidations(df)
        return attach_liquidations(df, series), "liquidations:synthetic"
    return df, None


def _with_funding(
    df: pd.DataFrame,
    cfg: Config,
    args: argparse.Namespace,
    source: str,
) -> tuple[pd.DataFrame, str | None]:
    """Attach funding features when requested, discoverable, or required."""
    strategy = get_strategy(cfg.strategy.name, cfg.strategy.params)
    explicit = getattr(args, "funding_csv", None)
    path: Path | None = Path(explicit) if explicit else None

    # convention: `.../BTCUSDT_1h.csv` next to `.../BTCUSDT_funding.csv`
    if path is None:
        csv_path = getattr(args, "csv", None)
        if csv_path:
            folder = Path(csv_path).parent
            candidates = sorted(folder.glob("*funding*.csv"))
            if candidates:
                path = candidates[0]

    lookback = int(cfg.strategy.params.get("funding_lookback_days", 30))
    if path is not None:
        funding = read_funding_csv(path)
        out = attach_funding(df, funding, lookback_days=lookback)
        return out, f"funding:{path.name} ({len(funding):,} prints)"
    # `backtest` with no --strategy runs every registered bot, so attach funding
    # whenever *any* of them needs it (the funding bot then runs on synthetic
    # prints, clearly labelled as such in the report subtitle)
    runs_all = getattr(args, "strategy", "unset") is None
    needs_funding = ("funding" in strategy.requires) or runs_all
    if getattr(args, "synthetic_funding", False) or needs_funding:
        funding = synthetic_funding(df, seed=int(cfg.data.synthetic_seed))
        out = attach_funding(df, funding, lookback_days=lookback)
        return out, "funding:synthetic"
    return df, None


def _prepared(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    htf = cfg.higher_timeframe
    if htf == cfg.timeframe:  # a 4h bot needs a 1d confirmation, not itself
        htf = "1d"
    return prepare_multi_timeframe(
        df,
        higher_timeframe=htf,
        fast=int(cfg.strategy.params["trend_ema_fast"]),
        slow=int(cfg.strategy.params["trend_ema_slow"]),
    )


def _monthly_table(equity: pd.Series) -> str:
    if equity.empty:
        return "<p>—</p>"
    monthly = equity.resample("ME").last()
    rets = monthly.pct_change().dropna() * 100.0
    if rets.empty:
        return "<p>—</p>"
    rows = "".join(
        f"<tr><td>{idx.strftime('%Y-%m')}</td>"
        f"<td class='num' style='color:{'#15803d' if v >= 0 else '#b91c1c'}'>{v:+.2f}%</td></tr>"
        for idx, v in rets.items()
    )
    return f"<table class='kv'><thead><tr><th>الشهر</th><th>العائد</th></tr></thead><tbody>{rows}</tbody></table>"


def _validation_sections(report: dict[str, Any]) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    oos = report.get("out_of_sample", {})
    if oos:
        sections.append(
            (
                "الاختبار خارج العينة",
                "<p>تم تحسين المعاملات على الجزء الأول ثم اختبارها على الجزء المحجوز.</p>"
                + _kv_html(
                    {
                        "عائد داخل العينة": f"{oos.get('in_sample', {}).get('total_return_pct')}%",
                        "عائد خارج العينة": f"{oos.get('out_of_sample', {}).get('total_return_pct')}%",
                        "شارب OOS": oos.get("out_of_sample", {}).get("sharpe"),
                        "صفقات OOS": oos.get("out_of_sample", {}).get("num_trades"),
                        "الحكم": oos.get("degradation", {}).get("verdict"),
                        "أفضل المعاملات": json.dumps(oos.get("best_params", {}), ensure_ascii=False),
                    }
                ),
            )
        )
    wf = report.get("walk_forward", {})
    if wf:
        agg = wf.get("aggregate", {})
        by_spec = wf.get("by_spec") or {}
        rows = {
            "عائد مجمّع": f"{agg.get('total_return_pct')}%",
            "شارب مجمّع": agg.get("sharpe"),
            "نوافذ صالحة": f"{wf.get('valid_windows')}/{wf.get('windows')}",
            "نوافذ موجبة": wf.get("oos_positive_window_share"),
            "وسيط النوافذ": f"{wf.get('median_window_return_pct')}%",
            "قيمة p (bootstrap)": wf.get("bootstrap_p"),
            "كفاءة المشي للأمام": wf.get("walk_forward_efficiency"),
            "متين": "نعم — على كل عدد نوافذ" if wf.get("robust") else "لا",
        }
        for n, spec in by_spec.items():
            rows[f"نوافذ {n}: الحكم"] = (
                ("متين" if spec.get("robust") else "غير متين")
                + f" · صالح {spec.get('valid_windows')}/{spec.get('windows')}"
                + f" · p={spec.get('bootstrap_p')}"
                + (f" · {spec['error']}" if spec.get("error") else "")
            )
        failed = [k for k, v in (wf.get("checks") or {}).items() if not v]
        if failed:
            rows["الشروط الفاشلة"] = "، ".join(failed)
        invalid = [
            f"w{w['window']}: {w.get('invalid_reason')}"
            for w in (wf.get("window_reports") or [])
            if not w.get("valid")
        ]
        if invalid:
            rows["نوافذ مستبعدة"] = " · ".join(invalid)
        sections.append(("اختبار المشي للأمام", _kv_html(rows)))
    perm = report.get("permutation", {})
    if perm:
        sections.append(
            (
                "اختبار التبادل (Permutation)",
                _kv_html(
                    {
                        "النتيجة الفعلية": f"{perm.get('actual')}%",
                        "متوسط الأسواق العشوائية": f"{perm.get('null_mean')}%",
                        "قيمة p": perm.get("p_value"),
                        "دال إحصائياً": "نعم" if perm.get("significant") else "لا",
                        "التفسير": perm.get("interpretation"),
                    }
                ),
            )
        )
    mc = report.get("monte_carlo", {})
    if mc and "error" not in mc:
        sections.append(
            (
                "محاكاة مونت كارلو",
                _kv_html(
                    {
                        "العائد المتوقع": f"{mc.get('expected_return_pct')}%",
                        "السيناريو السيئ (5%)": f"{mc.get('return_p05_pct')}%",
                        "احتمال الخسارة": f"{mc.get('prob_loss_pct')}%",
                        "تراجع 95%": f"{mc.get('dd_p95_pct')}%",
                        "أسوأ تراجع": f"{mc.get('dd_worst_pct')}%",
                    }
                ),
            )
        )
    checks = report.get("checks", {})
    if checks:
        rows = "".join(
            f"<tr class='{'ok' if v else 'bad'}'><td>{k}</td><td>{'✓' if v else '✗'}</td></tr>"
            for k, v in checks.items()
        )
        sections.append(
            (
                "بوابات الإنتاج",
                f"<table class='kv'><tbody>{rows}</tbody></table>"
                f"<p><strong>{report.get('verdict')}</strong> — {report.get('passed')}/{report.get('total')}</p>",
            )
        )
    return sections


def _kv_html(data: dict[str, Any]) -> str:
    from html import escape

    rows = "".join(
        f"<tr><td>{escape(str(k))}</td><td class='num'>{escape(str(v))}</td></tr>" for k, v in data.items()
    )
    return f"<table class='kv'><tbody>{rows}</tbody></table>"


def _print_table(rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    if not rows:
        print("(no rows)")
        return
    widths = {c: max(len(c), max(len(_cell(r.get(c))) for r in rows)) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("  ".join("-" * widths[c] for c in columns))
    for r in rows:
        print("  ".join(_cell(r.get(c)).ljust(widths[c]) for c in columns))


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


def cmd_strategies(args: argparse.Namespace) -> int:
    rows = []
    for name in available():
        strategy = get_strategy(name)
        rows.append(
            {
                "name": name,
                "regimes": ",".join(strategy.allowed_regimes) or "any",
                "data": ",".join(strategy.requires) or "ohlcv",
                "description": strategy.description,
            }
        )
    _print_table(rows, ["name", "regimes", "data", "description"])
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    timeframe = args.timeframe or cfg.timeframe
    slug = symbol.replace("/", "").replace(":", "_")
    session = None
    if args.source == "synthetic":
        df = generate_synthetic(bars=args.bars, timeframe=timeframe, seed=args.seed, start_price=_seed_price(symbol))
        label = "synthetic"
    else:
        session = ExchangeSession(
            exchange_id=cfg.exchange.id,
            market_type=cfg.exchange.market_type,
            sandbox=cfg.exchange.sandbox,
            **dict(zip(("api_key", "secret"), cfg.exchange.credentials())),
        )
        df = session.fetch_ohlcv_range(symbol, timeframe, bars=args.bars)
        label = cfg.exchange.id
    out = Path(args.out or f"data/{slug}_{timeframe}.csv")
    write_csv(df, out)
    print(f"✅ {len(df):,} candles ({label}) → {out}")
    print(f"   {df.index[0]}  →  {df.index[-1]}")

    if args.liquidations:
        liq_path = Path(args.liquidations_out or out.with_name(f"{slug}_liquidations.csv"))
        if args.source == "synthetic":
            liq = synthetic_liquidations(df, seed=args.seed)
        else:
            assert session is not None
            liq = session.fetch_liquidations(symbol, limit=max(100, args.bars))
        frame = pd.DataFrame({"timestamp": liq.index, "liquidations": liq.to_numpy()})
        liq_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(liq_path, index=False)
        print(f"✅ {len(liq):,} liquidation prints → {liq_path}")
        print(f"   {liq.index[0]}  →  {liq.index[-1]} · الوسيط ${liq.median():,.0f}")

    if args.funding:
        funding_path = Path(args.funding_out or out.with_name(f"{slug}_funding.csv"))
        if args.source == "synthetic":
            funding = synthetic_funding(df, seed=args.seed)
        else:
            assert session is not None
            prints = max(100, args.bars // 8)
            funding = session.fetch_funding_rate_history(symbol, limit=prints)
        frame = pd.DataFrame({"timestamp": funding.index, "funding": funding.to_numpy()})
        funding_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(funding_path, index=False)
        apr = float(funding.mean()) * 3 * 365 * 100
        print(f"✅ {len(funding):,} funding prints → {funding_path}")
        print(f"   {funding.index[0]}  →  {funding.index[-1]} · متوسط APR {apr:+.2f}%")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    df, label = _data(cfg, args, symbol=symbol)
    df, funding_label = _with_funding(df, cfg, args, label)
    if funding_label:
        label = f"{label} · {funding_label}"
    df, liq_label = _with_liquidations(df, args)
    if liq_label:
        label = f"{label} · {liq_label}"
    df = _prepared(df, cfg)

    strategies = [args.strategy] if args.strategy else available()
    results = []
    for name in strategies:
        strategy = get_strategy(name, cfg.strategy.params)
        try:
            res = run_backtest(cfg, df, strategy, symbol=symbol)
        except Exception as exc:
            print(f"✗ {name}: {exc}", file=sys.stderr)
            continue
        results.append(res)
        m = res.metrics
        sc = scorecard(m)
        print(
            f"\n=== {name} ==="
            f"\n  عائد: {m['total_return_pct']:+.2f}%   تراجع: -{m['max_drawdown_pct']:.2f}%"
            f"   شارب: {m['sharpe']:.2f}   صفقات: {m['num_trades']}"
            f"   فوز: {m['win_rate_pct']:.1f}%   PF: {m['profit_factor']}"
            f"\n  شراء واحتفاظ: {m['buy_hold_return_pct']:+.2f}%   ألفا: {m['alpha_vs_buy_hold_pct']:+.2f}%"
            f"   بطاقة التقييم: {sc['passed']}/{sc['total']}"
        )
        if args.verbose:
            for check in sc["checks"]:
                print(f"    {'✓' if check['passed'] else '✗'} {check['label']} = {check['actual']}")

    if not results:
        print("no strategy ran successfully", file=sys.stderr)
        return 1

    best = max(results, key=lambda r: (r.metrics.get("sharpe") or -99))
    out_dir = Path(args.out or f"reports/backtest-{best.strategy}-{symbol.replace('/', '')}")
    sections = [
        ("جدول شهري", _monthly_table(best.equity)),
        (
            "إعدادات التنفيذ",
            _kv_html(
                {
                    "البيانات": label,
                    "الشموع": f"{len(df):,}",
                    "الفترة": f"{df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}",
                    "الإطار الزمني": cfg.timeframe,
                    "الرسوم لكل جانب": f"{cfg.costs.fee_pct:.4%}",
                    "الانزلاق": f"{cfg.costs.slippage_pct:.4%}",
                    "المخاطرة/صفقة": f"{cfg.risk.risk_per_trade:.2%}",
                    "دائرة أمان يومية": f"{cfg.circuit_breakers.daily:.0%}",
                }
            ),
        ),
    ]
    if best.events:
        events = [e for e in best.events if e["event"] == "circuit_breaker"]
        if events:
            sections.append(
                (
                    "دوائر الأمان التي انطلقت",
                    _kv_html({e["ts"][:16]: f"{e['level']} {e['drawdown']:.2%}" for e in events}),
                )
            )
    paths = write_report(
        out_dir,
        title=f"اختبار رجعي — {best.strategy}",
        subtitle=f"{symbol} · {cfg.timeframe} · {label} · {len(df):,} شمعة",
        metrics=best.metrics,
        equity=best.equity,
        benchmark=best.benchmark,
        trades=best.trades,
        events=best.events,
        sections=sections,
        summary={"strategy": best.strategy, "symbol": symbol, "source": label, "params": best.params},
    )
    print(f"\n📄 التقرير: {paths['html']}")
    print(f"   JSON:    {paths['summary']}")
    if label == "synthetic":
        print("⚠️  هذه بيانات اصطناعية للعرض فقط — لا تستنتج منها أي توقّع حقيقي.")

    if args.journal:
        Journal(Path(args.journal_dir)).add(
            JournalEntry(
                strategy=best.strategy,
                symbol=symbol,
                timeframe=cfg.timeframe,
                stage="backtest",
                params=best.params,
                metrics=best.metrics,
                verdict=scorecard(best.metrics)["verdict"],
                notes=f"source={label}",
                source=label,
                artifacts=[str(p) for p in paths.values()],
            )
        )
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    df, label = _data(cfg, args, symbol=symbol)
    df, _ = _with_funding(df, cfg, args, label)
    opt = optimize(cfg, _prepared(df, cfg), cfg.strategy.name, max_combos=args.max_combos,
                   objective=args.objective, symbol=symbol)
    rows = []
    for c in sorted(opt.candidates, key=lambda c: -c.score)[:15]:
        rows.append(
            {
                "score": round(c.score, 3) if np.isfinite(c.score) else None,
                "return%": c.metrics.get("total_return_pct"),
                "sharpe": c.metrics.get("sharpe"),
                "dd%": c.metrics.get("max_drawdown_pct"),
                "trades": c.metrics.get("num_trades"),
                **{k: c.params[k] for k in (PARAM_GRIDS.get(cfg.strategy.name) or {})},
            }
        )
    _print_table(rows, list(rows[0].keys()) if rows else ["score"])
    out = Path(args.out or f"reports/optimize-{cfg.strategy.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(opt.to_dict(), indent=2, default=str), encoding="utf-8")
    print(f"\n💾 {out}")
    print("⚠️  أفضل نتيجة على مجموعة معاملات كبيرة = إفراط في التخصيص. تحقّق دائماً بـ `tflow validate`.")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    df, label = _data(cfg, args, symbol=symbol)
    df, funding_label = _with_funding(df, cfg, args, label)
    if funding_label:
        label = f"{label} · {funding_label}"
    df, liq_label = _with_liquidations(df, args)
    if liq_label:
        label = f"{label} · {liq_label}"
    df = _prepared(df, cfg)
    report = validate(cfg, df, cfg.strategy.name, symbol=symbol, quick=args.quick)
    tuned = {k: v for k, v in (report.get("best_params") or {}).items() if k in (PARAM_GRIDS.get(cfg.strategy.name) or {})}
    print(json.dumps({"strategy": report["strategy"], "verdict": report["verdict"],
                      "passed": f"{report['passed']}/{report['total']}", "tuned_params": tuned},
                     indent=2, ensure_ascii=False))
    print(f"\nالبوابات: {report['passed']}/{report['total']}  →  {report['verdict']}")
    for name, ok in report["checks"].items():
        print(f"  {'✓' if ok else '✗'} {name}")

    out_dir = Path(args.out or f"reports/validate-{cfg.strategy.name}-{symbol.replace('/', '')}")
    oos = report["out_of_sample"]
    oos_result = oos.get("oos_result")
    metrics = oos_result.metrics if oos_result is not None else {}
    paths = write_report(
        out_dir,
        title=f"تحقق من المتانة — {cfg.strategy.name}",
        subtitle=f"{symbol} · {cfg.timeframe} · {label} · {len(df):,} شمعة",
        metrics=metrics,
        equity=oos_result.equity if oos_result is not None else pd.Series(dtype=float),
        benchmark=oos_result.benchmark if oos_result is not None else None,
        trades=oos_result.trades if oos_result is not None else [],
        sections=_validation_sections(report),
        summary={"validation": {k: v for k, v in report.items() if k not in ("out_of_sample",)}},
    )
    (out_dir / "validation.json").write_text(
        json.dumps(report, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
    )
    print(f"📄 {paths['html']}")
    if args.journal:
        Journal(Path(args.journal_dir)).add(
            JournalEntry(
                strategy=cfg.strategy.name, symbol=symbol, timeframe=cfg.timeframe, stage="validate",
                params=report.get("best_params", {}), metrics=metrics,
                verdict=report["verdict"], notes=json.dumps(report["checks"]),
                source=label, artifacts=[str(p) for p in paths.values()],
            )
        )
    return 0 if report["verdict"] == "production-candidate" else 2


def cmd_walkforward(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    df, label = _data(cfg, args, symbol=symbol)
    df, _ = _with_funding(df, cfg, args, label)
    wf = walk_forward(cfg, _prepared(df, cfg), cfg.strategy.name, windows=args.windows,
                      max_combos=args.max_combos or cfg.validation.wf_max_combos, symbol=symbol)
    rows = []
    for w in wf["window_reports"]:
        tm = w.get("test_metrics", {})
        rows.append(
            {
                "window": w["window"],
                "test_start": (w.get("test_start") or "")[:10],
                "test_end": (w.get("test_end") or "")[:10],
                "return%": tm.get("total_return_pct"),
                "sharpe": tm.get("sharpe"),
                "trades": tm.get("num_trades"),
                "dd%": tm.get("max_drawdown_pct"),
                "valid": bool(w.get("valid", True)),
                "note": w.get("invalid_reason", ""),
            }
        )
    _print_table(rows, ["window", "test_start", "test_end", "return%", "sharpe", "trades", "dd%", "valid", "note"])
    agg = wf["aggregate"]
    print(f"\nالإجمالي: {agg['total_return_pct']:+.2f}% · شارب {agg['sharpe']:.2f} · "
          f"نوافذ موجبة {wf['oos_positive_window_share']:.0%} · "
          f"صالحة {wf.get('valid_windows')}/{wf.get('windows')} · "
          f"p={wf.get('bootstrap_p')} · متين: {'نعم' if wf['robust'] else 'لا'}")
    for name, ok in (wf.get("checks") or {}).items():
        print(f"  {'✓' if ok else '✗'} {name}")
    out = Path(args.out or f"reports/walkforward-{cfg.strategy.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in wf.items() if k != "equity"}
    out.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"💾 {out}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    """Volume / regime scan (catalog steps 2–4)."""
    cfg = _config(args)
    symbols = args.symbols or cfg.symbols
    rows = []
    for symbol in symbols:
        try:
            df, label = _data(cfg, args, symbol=symbol, allow_synthetic_fallback=True)
            df, _ = _with_funding(df, cfg, args, label)
            prepared = _prepared(df, cfg)
            strategy = get_strategy(cfg.strategy.name, cfg.strategy.params)
            signals = strategy.prepare(prepared)
            from .regime import detect, volatility_state

            regimes = detect(prepared)
            vol = volatility_state(prepared)
            last = signals.iloc[-1]
            quote_vol = float((df["close"] * df["volume"]).tail(24).mean())
            rows.append(
                {
                    "symbol": symbol,
                    "price": round(float(df["close"].iloc[-1]), 4),
                    "24b_quote_vol": round(quote_vol, 0),
                    "regime": regimes["regime"].iloc[-1],
                    "vol": vol["vol_state"].iloc[-1],
                    "adx": round(float(signals["adx"].iloc[-1]), 1),
                    "rsi": round(float(signals["rsi"].iloc[-1]), 1),
                    "signal": "LONG" if last["sig_long"] else ("SHORT" if last["sig_short"] else "-"),
                    "funding_apr": (
                        round(float(signals["funding_apr"].iloc[-1]) * 100, 1)
                        if "funding_apr" in signals and pd.notna(signals["funding_apr"].iloc[-1])
                        else None
                    ),
                }
            )
        except Exception as exc:
            rows.append({"symbol": symbol, "regime": f"error: {str(exc)[:40]}"})
    _print_table(
        rows, ["symbol", "price", "24b_quote_vol", "regime", "vol", "adx", "rsi", "funding_apr", "signal"]
    )
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    cfg = _config(args)
    # default to offline replay so the first run needs no keys and no network
    source = args.source if args.source in ("ccxt", "csv") else "synthetic"
    symbol = args.symbol or cfg.symbols[0]
    print(f"🧪 وضع ورقي — المصدر: {source} — الرمز: {symbol} — الاستراتيجية: {cfg.strategy.name}")
    bundle = build_bot(
        cfg,
        get_strategy(cfg.strategy.name, cfg.strategy.params),
        symbol=symbol,
        source=source,
        data_path=args.csv,
        dry_run=True,
    )
    result = bundle.bot.run(iterations=args.iterations)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(f"\n📝 السجلات: {Path(cfg.live.log_dir)}/decisions-*.jsonl")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    if is_halted(cfg.live.state_dir):
        print("🛑 المفتاح القاتل مفعّل (state/HALT). نفّذ `tflow resume` أولاً.", file=sys.stderr)
        return 1
    if not args.i_understand_live_trading:
        print(
            "🛑 الأوامر الحقيقية تتطلب تأكيداً صريحاً:\n"
            "    python -m tflow live --symbol BTC/USDT --i-understand-live-trading\n"
            "وتأكد أولاً أن `dry_run: false` في الإعدادات وأن المفتاح بصلاحية تداول فقط.",
            file=sys.stderr,
        )
        return 1
    if cfg.live.dry_run:
        print("ℹ️  live.dry_run=true — سيتم التداول ورقياً فقط. غيّر الإعدادات لتداول حقيقي.", file=sys.stderr)
    bundle = build_bot(
        cfg,
        get_strategy(cfg.strategy.name, cfg.strategy.params),
        symbol=symbol,
        source="ccxt",
        dry_run=cfg.live.dry_run,
        allow_live=True,
    )
    result = bundle.bot.run(iterations=args.iterations)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """شغّل منطق البوت الحيّ على بيانات تاريخية (بلا منصة) لتوليد سجلات قابلة للمقارنة."""
    cfg = _config(args)
    symbol = args.symbol or cfg.symbols[0]
    bundle = build_bot(
        cfg,
        get_strategy(cfg.strategy.name, cfg.strategy.params),
        symbol=symbol,
        source="synthetic" if args.source == "synthetic" else "csv",
        data_path=args.csv,
        root=args.root,
        dry_run=True,
        allow_live=False,
        funding_path=args.funding_csv,
    )
    result = bundle.bot.run(iterations=args.iterations)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(f"\nالحالة والسجلات في: {Path(args.root).resolve()}")
    print("التالي: python -m tflow drift --root " + args.root)
    return 0


def cmd_notify(args: argparse.Namespace) -> int:
    """Send an alert from outside the bot (systemd OnFailure, cron heartbeat).

    A bot that dies silently is worse than a bot that loses money: you find out
    weeks later. `tflow notify` is the one-line hook systemd needs.
    """
    from .alerts import Notifier, format_status

    cfg = _config(args)
    notifier = Notifier(
        cfg.alerts.telegram_token_env, cfg.alerts.telegram_chat_env, cfg.alerts.enabled
    )
    if args.heartbeat:
        state_dir = Path(cfg.live.state_dir)
        bots = []
        for path in sorted(state_dir.glob("live-*.json")):
            try:
                bots.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        payload = {
            "kill_switch": is_halted(state_dir),
            "bots": [
                {
                    "symbol": b.get("symbol"),
                    "equity": b.get("equity"),
                    "in_position": b.get("position") is not None,
                    "last_bar": b.get("last_bar_ts"),
                }
                for b in bots
            ],
        }
        title = "نبضة دورية — tflow"
        body = format_status(payload)
        level = "info"
    else:
        title = args.title or "تنبيه tflow"
        body = args.body or ""
        level = args.level

    if not notifier.configured:
        print("⚠️  تلغرام غير مهيأ (TFLOW_TELEGRAM_TOKEN/CHAT) — لم يُرسل شيء.")
        print(f"   كان سيُرسل: [{level}] {title}\n   {body[:300]}")
        return 0
    ok = notifier.send(level, title, body, dry_run=cfg.live.dry_run)
    print(("✅ أُرسل التنبيه." if ok else "✗ فشل إرسال التنبيه — راجع السجلات."))
    return 0 if ok else 2


def _ladder(cfg, args):
    """Build the ladder for the configured bot (one bot = strategy + symbol + tf)."""
    from .scaling import ScalingLadder

    symbol = args.symbol or cfg.symbols[0]
    slug = symbol.replace("/", "").replace(":", "_").lower()
    bot_id = f"{slug}-{cfg.timeframe}-{cfg.strategy.name}"
    paths = cfg.live.paths(Path.cwd())
    return ScalingLadder(
        cfg.scaling,
        bot_id,
        root=Path.cwd(),
        strategy=cfg.strategy.name,
        symbol=symbol,
        state_path=paths["state"] / f"live-{slug}-{cfg.timeframe}.json",
        reports_dir=cfg.scaling.reports_dir,
    )


def _parse_member(spec: str, default_strategy: str) -> tuple[str, str, str, str, str | None]:
    """Parse ``SYMBOL,TIMEFRAME,CSV[,STRATEGY[,FUNDING_CSV]]``."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) < 3:
        raise ValueError(f"member '{spec}' must be SYMBOL,TIMEFRAME,CSV[,STRATEGY[,FUNDING_CSV]]")
    symbol, timeframe, csv = parts[0], parts[1], parts[2]
    strategy = parts[3] if len(parts) > 3 and parts[3] else default_strategy
    funding = parts[4] if len(parts) > 4 and parts[4] else None
    return symbol, timeframe, csv, strategy, funding


def cmd_basket(args: argparse.Namespace) -> int:
    """Several bots, one curve: is the diversification real or assumed? (step 24)"""
    from .basket import Member, basket_backtest
    from .data import read_csv, read_funding_csv, resample_ohlcv

    cfg = _config(args)
    members = []
    for spec in args.member or []:
        try:
            symbol, timeframe, csv, strategy, funding_path = _parse_member(spec, cfg.strategy.name)
        except ValueError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 2
        frame = read_csv(csv)
        if timeframe and timeframe != cfg.timeframe:
            frame = resample_ohlcv(frame, timeframe)
        members.append(
            Member(
                symbol, timeframe, strategy, frame,
                read_funding_csv(funding_path) if funding_path else None,
            )
        )
    if len(members) < 2:
        print("✗ المحفظة تحتاج عضوين على الأقل: --member SYMBOL,TF,CSV,STRATEGY,FUNDING", file=sys.stderr)
        return 2

    result = basket_backtest(cfg, members)
    if args.json:
        payload = {k: v for k, v in result.items() if k not in ("equity", "correlation")}
        payload["correlation"] = result.get("correlation", pd.DataFrame()).round(3).to_dict()
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return 0

    print("\n=== المحفظة ===")
    for name, row in (result.get("members") or {}).items():
        if row.get("error"):
            print(f"  ✗ {name}: {row['error']}")
            continue
        m = row["metrics"]
        print(f"  · {name:28s} عائد {m['total_return_pct']:+7.2f}% · DD {m['max_drawdown_pct']:5.2f}% · "
              f"شارب {m['sharpe']:+5.2f} · {m['num_trades']:3d} صفقة")
    if result.get("error"):
        print(f"✗ {result['error']}", file=sys.stderr)
        return 1
    m = result["metrics"]
    div = result.get("diversification") or {}
    print(f"\nالمجمّع: عائد {m['total_return_pct']:+.2f}% · تراجع {m['max_drawdown_pct']:.2f}% · شارب {m['sharpe']:.2f}")
    print(f"  أسوأ عضو منفرداً: {div.get('worst_member_drawdown_pct')}% · "
          f"المحفظة: {div.get('portfolio_drawdown_pct')}% · "
          f"متوسط الارتباط: {div.get('average_pair_correlation')}")
    corr = result.get("correlation")
    if corr is not None and len(corr) > 1:
        print("\nمصفوفة الارتباط اليومي:")
        print(corr.round(2).to_string())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({k: v for k, v in result.items() if k != "equity"}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"📄 {out}")
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    """الحيّ مقابل الاختبار الرجعي: هل يعمل البوت كما اختُبر؟ (خطوة 12)"""
    from .drift import measure_drift, render_markdown

    cfg = _config(args)
    report = measure_drift(
        cfg, root=args.root, reports_root=args.reports_root,
        strategy=args.strategy, symbol=args.symbol,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        labels = {
            "slippage": "الانزلاق %",
            "fee": "الرسوم %",
            "frequency": "صفقات/يوم",
            "holding": "الاحتفاظ (يوم)",
            "win_rate": "معدل الفوز %",
        }
        print("\n=== الحيّ مقابل الاختبار الرجعي ===")
        print(f"{'البند':18s} {'الحيّ':>10s} {'المتوقّع':>10s}  الحكم")
        for check in report.checks:
            verdict = "—" if check.ok is None else ("✓" if check.ok else "✗")
            live = "—" if check.live is None else f"{check.live:.4g}"
            expected = "—" if check.expected is None else f"{check.expected:.4g}"
            print(f"{labels.get(check.name, check.name):18s} {live:>10s} {expected:>10s}  {verdict}")
            if check.note:
                print(f"  ↳ {check.note}")
        print(f"\nالحكم: {report.verdict} — {report.summary()}")
        for note in report.notes:
            print(f"  ⚠ {note}")
        if not report.sources:
            print("  (لا سجلات حيّة ولا تقرير اختبار في هذا المجلد)")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(report), encoding="utf-8")
        print(f"📄 {out}")
    return 0 if report.verdict != "drifting" else 1


def cmd_scale(args: argparse.Namespace) -> int:
    """The promotion ladder of catalog step 26, as state instead of memory."""
    from .scaling import ScalingError

    cfg = _config(args)
    ladder = _ladder(cfg, args)
    try:
        if args.action == "init":
            ladder.init(args.stage or "research", note=args.note or "")
            status = ladder.status()
        elif args.action == "promote":
            status = ladder.promote(args.note or "", confirm=args.confirm_live, return_pct=args.return_pct)
        elif args.action == "demote":
            status = ladder.demote(args.reason or args.note or "", to=args.stage or "research")
        else:
            status = ladder.status(override_return=args.return_pct)
    except ScalingError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2

    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False, default=str))
        return 0

    if not status["managed"]:
        print(f"\n=== سلّم التوسّع — {status['bot']} ===")
        print("  الحالة: غير مُدار (المضاعف 1.0، لا قيود)")
        print(f"  البوابات: {status['gates']['passed']}/{status['gates']['total'] or 5} — {status['gates']['source']}")
        print("  ابدأ التقييد:  python -m tflow scale init")
        return 0

    print(f"\n=== سلّم التوسّع — {status['bot']} ===")
    print(f"  المرحلة: {status['stage']}  ({status['label']} · {status.get('capital','')})")
    print(f"  المضاعف: ×{status['multiplier']:.4f} من المخاطرة لكل صفقة")
    print(f"  المدة: {status['days_in_stage']:.1f} يوم" + (f" / {status['days_required']} مطلوبة" if status['days_required'] else ""))
    if status.get("stage_return_pct") is not None:
        print(f"  عائد المرحلة: {status['stage_return_pct']:.2f}%")
    gates = status["gates"]
    print(f"  البوابات: {gates['passed']}/{gates['total'] or 5} — {gates['verdict']}")
    if status["next"]:
        print(f"  التالي: {status['next']}  ({status['next_label']})")
        for blocker in status["blockers"]:
            print(f"    ✗ {blocker}")
        if not status["blockers"]:
            print("    ✓ جاهز للترقية:  python -m tflow scale promote --note \"...\"")
    else:
        print("  التالي: أعلى السلّم — 30 يوماً أخرى ثم promote لتصعيد ×1.25")
        for blocker in status["blockers"]:
            print(f"    ✗ {blocker}")
    if status["history"]:
        print("  آخر الأحداث:")
        for row in status["history"][-4:]:
            print(f"    · {row.get('at','')[:10]}  {row.get('action')} → {row.get('stage') or row.get('to')}"
                  f"{'  ' + str(row.get('note')) if row.get('note') else ''}")
    return 0


def cmd_portfolio(args: argparse.Namespace) -> int:
    """Shared risk budget across every bot on this account (catalog step 24)."""
    from .portfolio import PortfolioConfig, PortfolioGuard

    cfg = _config(args)
    guard = PortfolioGuard(PortfolioConfig(**vars(cfg.portfolio)), bot_id="cli", root=Path.cwd())
    snap = guard.snapshot()
    if args.json:
        print(json.dumps(snap, indent=2, ensure_ascii=False, default=str))
        return 0 if not args.strict or snap["total_open_risk"] <= snap["max_total_risk"] else 1

    print(f"\n=== المحفظة ===  ({len(snap['bots'])} بوت نشط)")
    print(f"  رأس المال الإجمالي: {snap['portfolio_equity']:,.2f}")
    print(f"  المخاطرة المفتوحة: {snap['total_open_risk']:.2%} من أصل {snap['max_total_risk']:.0%}")
    print(f"  المتاح لصفقة جديدة: {snap['remaining_budget']:.2%}")
    if snap["bots"]:
        rows = [
            {
                "bot": name,
                "equity": round(float(row.get("equity") or 0), 2),
                "open_risk": round(float(row.get("open_risk") or 0), 2),
                "in_position": "نعم" if row.get("in_position") else "لا",
                "symbol": row.get("symbol") or "",
                "updated": str(row.get("updated_at") or "")[:19],
            }
            for name, row in snap["bots"].items()
        ]
        _print_table(rows, ["bot", "equity", "open_risk", "in_position", "symbol", "updated"])
    else:
        print("  لا بوتات مسجّلة بعد — تُسجّل نفسها عند أول دورة تشغيل.")
    over = snap["total_open_risk"] > snap["max_total_risk"]
    if over:
        print("  ⚠ تجاوز السقف — أوقف بوتاً أو أغلق مركزاً قبل أي دخول جديد.", file=sys.stderr)
    return 0 if not (args.strict and over) else 1


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _config(args)
    state_dir = Path(cfg.live.state_dir)
    breakers = CircuitBreakers(cfg.circuit_breakers, state_dir / "breakers.json")
    from .portfolio import PortfolioConfig, PortfolioGuard

    guard = PortfolioGuard(PortfolioConfig(**vars(cfg.portfolio)), bot_id="cli", root=Path.cwd())
    summary: dict[str, Any] = {
        "kill_switch": is_halted(state_dir),
        "breakers": breakers.summary(),
        "trading_now": breakers.can_trade(datetime.now(timezone.utc))[0] and not is_halted(state_dir),
        "portfolio": {
            k: guard.snapshot()[k]
            for k in ("max_total_risk", "total_open_risk", "remaining_budget", "portfolio_equity")
        },
    }
    states = []
    for path in sorted(state_dir.glob("live-*.json")):
        s = BotState.load(path)
        states.append({"file": path.name, **s.summary()})
    print(json.dumps({**summary, "bots": states}, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_halt(args: argparse.Namespace) -> int:
    cfg = _config(args)
    path = halt(cfg.live.state_dir, args.reason or "manual")
    print(f"🛑 kill switch active: {path}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    cfg = _config(args)
    removed = resume(cfg.live.state_dir)
    print("✅ kill switch cleared" if removed else "ℹ️  kill switch was not active")
    return 0


def cmd_reset_breaker(args: argparse.Namespace) -> int:
    cfg = _config(args)
    path = Path(cfg.live.state_dir) / "breakers.json"
    breakers = CircuitBreakers(cfg.circuit_breakers, path)
    breakers.reset(args.level)
    print(f"✅ تم إعادة ضبط دائرة الأمان ({args.level}). الحالة: {breakers.summary()}")
    return 0


def cmd_checklist(args: argparse.Namespace) -> int:
    cfg = _config(args)
    out = Path(args.out or "reports/checklist.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(checklist_markdown(cfg), encoding="utf-8")
    print(f"✅ {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .dashboard import serve

    cfg = _config(args)
    serve(cfg, root=Path.cwd(), host=args.host, port=args.port)
    return 0


def cmd_journal(args: argparse.Namespace) -> int:
    journal = Journal(Path(args.journal_dir))
    if getattr(args, "push_notion", False):
        try:
            result = journal.push_notion()
        except ValueError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 2
        print(f"✅ Notion: أُرسل {result['sent']} من {result['total']}")
        for row in result["failed"][:5]:
            print(f"   ✗ {row['ts']}: {row['error']}", file=sys.stderr)
        return 0 if not result["failed"] else 1
    if args.export_csv:
        path = journal.to_csv()
        print(f"✅ {path}")
    else:
        entries = journal.entries()
        print(f"{len(entries)} entries — {journal.markdown}")
        for e in entries[-10:]:
            print(f"  {e['ts'][:16]}  {e['strategy']:10s} {e['stage']:9s} {e.get('verdict') or '-'}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Environment + safety self-check before risking anything."""
    from .health import check_clock, check_key_permissions

    cfg = _config(args)
    checks: list[tuple[str, bool, str]] = []
    warnings: list[tuple[str, str]] = []
    checks.append(("python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0]))
    try:
        import ccxt  # noqa: F401,PLC0415

        checks.append(("ccxt installed", True, ""))
    except ImportError:
        checks.append(("ccxt installed", False, "pip install 'tflow[exchange]'"))
    key, secret = cfg.exchange.credentials()
    checks.append(("API key present", bool(key and secret), cfg.exchange.api_key_env))
    checks.append(("dry_run enabled", cfg.live.dry_run, f"live.dry_run={cfg.live.dry_run}"))
    checks.append(("kill switch clear", not is_halted(cfg.live.state_dir), "state/HALT"))
    checks.append(("risk per trade <= 1.5%", cfg.risk.risk_per_trade <= 0.015, f"{cfg.risk.risk_per_trade:.2%}"))
    checks.append(
        ("net open risk <= 5%",
         cfg.risk.risk_per_trade * cfg.risk.max_open_positions <= 0.05,
         f"{cfg.risk.risk_per_trade * cfg.risk.max_open_positions:.2%}")
    )
    checks.append(("hit BTC volume symbol", "BTC/USDT" in cfg.symbols or bool(cfg.symbols), ",".join(cfg.symbols)))

    try:
        ladder = _ladder(cfg, args).status()
    except Exception as exc:  # a broken ladder file must not hide the other checks
        ladder = {}
        warnings.append(("scaling ladder", f"unreadable: {exc}"))
    if str(getattr(cfg.costs, "order_type", "market")) != "market":
        warnings.append(
            (
                "execution model",
                f"costs.order_type={cfg.costs.order_type}: الاختبار الرجعي يفترض أوامر limit "
                "والمنفّذ الحيّ يرسل market — لا تعتمد أرقام الاختبار حتى يُوحَّد الاثنان",
            )
        )
    if ladder:
        if ladder.get("managed"):
            checks.append(
                (
                    f"ladder stage '{ladder['stage']}'",
                    bool(ladder["multiplier"]) or bool(cfg.live.dry_run),
                    f"×{ladder['multiplier']:.3f} · {ladder['days_in_stage']:.0f} days · "
                    f"gates {ladder['gates']['passed']}/{ladder['gates']['total'] or 5}",
                )
            )
            if not ladder["multiplier"] and not cfg.live.dry_run:
                warnings.append(
                    ("scaling ladder", f"المرحلة '{ladder['stage']}' تمنع أي رأس مال حقيقي — لن تُنفَّذ صفقات")
                )
        else:
            warnings.append(
                ("scaling ladder", "غير مُدار: `tflow scale init` يقيّد البوت بسلّم التوسّع (خطوة 26)")
            )

    # ---- clock + key permissions: only the venue (or the OS) can answer ---- #
    client = None
    if key and secret and not getattr(args, "offline", False):
        try:
            from .data import ExchangeSession

            client = ExchangeSession(
                exchange_id=cfg.exchange.id,
                market_type=cfg.exchange.market_type,
                sandbox=cfg.exchange.sandbox,
                api_key=key,
                secret=secret,
            ).client
        except Exception as exc:
            warnings.append(("exchange session", f"could not connect: {exc}"))

    clock = check_clock(client)
    if clock.synchronized is None:
        warnings.append(("clock", f"{clock.source}: {clock.detail}"))
    else:
        checks.append(("clock synchronized", bool(clock.synchronized), clock.detail))

    if client is not None:
        perms = check_key_permissions(client, cfg.exchange.id)
        if perms.safe is None:
            warnings.append(("API key permissions", perms.detail))
        else:
            checks.append(
                ("API key cannot withdraw", bool(perms.safe),
                 "withdrawals " + ("ENABLED — revoke this key" if perms.withdrawals_enabled else "disabled"))
            )

    for name, ok, detail in checks:
        print(f"  {'✓' if ok else '✗'} {name}" + (f"  ({detail})" if detail else ""))
    for name, detail in warnings:
        print(f"  ⚠ {name}  ({detail})")
    hard_fail = [
        c for c in checks
        if not c[1] and c[0] in ("risk per trade <= 1.5%", "net open risk <= 5%", "API key cannot withdraw")
    ]
    return 0 if not hard_fail else 1


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tflow",
        description="TFlow — بوت تداول آلي بلا عواطف: بحث → اختبار رجعي → تنفيذ",
    )
    parser.add_argument("--version", action="version", version=f"tflow {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="تفاصيل أكثر")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, *, data: bool = True) -> None:
        p.add_argument("--config", help="مسار config.yaml")
        p.add_argument("--strategy", help=f"الاستراتيجية ({', '.join(available())})")
        p.add_argument("--symbol", help="مثال: BTC/USDT")
        p.add_argument("--timeframe", help="1h / 4h / 15m ...")
        p.add_argument("--higher-timeframe", dest="higher_timeframe", help="إطار التأكيد (4h)")
        p.add_argument("--journal", action="store_true", help="سجّل التجربة في سجل البحث")
        p.add_argument("--journal-dir", default="journal", help="مجلد سجل البحث")
        if data:
            p.add_argument("--source", choices=["auto", "ccxt", "csv", "synthetic"], default="auto")
            p.add_argument("--csv", help="مسار ملف CSV (مع --source csv)")
            p.add_argument("--bars", type=int, default=6000, help="عدد الشموع للبيانات الاصطناعية")
            p.add_argument("--seed", type=int, default=42, help="بذرة البيانات الاصطناعية")
            p.add_argument("--refresh", action="store_true", help="تجاهل الكاش وأعد التحميل")
            p.add_argument("--funding-csv", dest="funding_csv", help="ملف معدلات التمويل (timestamp,funding)")
            p.add_argument(
                "--synthetic-funding",
                dest="synthetic_funding",
                action="store_true",
                help="أضف معدلات تمويل اصطناعية (للعرض فقط)",
            )
            p.add_argument(
                "--liquidations-csv",
                dest="liquidations_csv",
                help="ملف تصفيات (timestamp,liquidations)",
            )
            p.add_argument(
                "--synthetic-liquidations",
                dest="synthetic_liquidations",
                action="store_true",
                help="أضف تصفيات اصطناعية (للعرض فقط)",
            )
            p.add_argument("--out", help="مسار الإخراج")

    p = sub.add_parser("strategies", help="اعرض الاستراتيجيات المتاحة")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("fetch", help="حمّل الشموع إلى CSV (أو ولّد بيانات اصطناعية)")
    common(p)
    p.add_argument("--funding", action="store_true", help="اجلب أيضاً تاريخ معدلات التمويل (perp)")
    p.add_argument("--funding-out", dest="funding_out", help="مسار ملف التمويل")
    p.add_argument("--liquidations", action="store_true", help="اجلب أيضاً التصفيات (إن دعمتها المنصة)")
    p.add_argument("--liquidations-out", dest="liquidations_out", help="مسار ملف التصفيات")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest", help="اختبار رجعي + تقرير HTML")
    common(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("optimize", help="بحث شبكي للمعاملات (احذر الإفراط)")
    common(p)
    p.add_argument("--max-combos", dest="max_combos", type=int, default=24)
    p.add_argument("--objective", default="sharpe", choices=["sharpe", "sortino", "calmar", "return", "profit_factor"])
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("validate", help="حزمة مقاومة الإفراط: OOS + Walk-Forward + Permutation + Monte-Carlo")
    common(p)
    p.add_argument("--quick", action="store_true", help="نسخة سريعة (تشغيلات أقل)")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("walkforward", help="اختبار المشي للأمام فقط")
    common(p)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--max-combos", dest="max_combos", type=int, default=None,
                   help="عدد التركيبات لكل نافذة (افتراضياً validation.wf_max_combos)")
    p.set_defaults(func=cmd_walkforward)

    p = sub.add_parser("scan", help="مسح الأحجام وأنظمة السوق (بدون تنفيذ)")
    common(p)
    p.add_argument("--symbols", nargs="*", help="قائمة الرموز")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("paper", help="تشغيل ورقي (بدون أموال حقيقية)")
    common(p)
    p.add_argument("--iterations", type=int, default=300, help="عدد الشموع في وضع الإعادة")
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("live", help="تشغيل حقيقي (يتطلب تأكيداً صريحاً)")
    common(p)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--i-understand-live-trading", dest="i_understand_live_trading", action="store_true")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("notify", help="أرسل تنبيهاً (systemd OnFailure / نبضة دورية)")
    common(p, data=False)
    p.add_argument("--level", default="error", choices=["info", "warning", "error", "trade"])
    p.add_argument("--title", help="عنوان التنبيه")
    p.add_argument("--body", help="نص التنبيه")
    p.add_argument("--heartbeat", action="store_true", help="أرسل ملخص الحالة بدل نص حر")
    p.set_defaults(func=cmd_notify)

    p = sub.add_parser("replay", help="شغّل منطق البوت الحيّ على بيانات تاريخية (ورقي، بلا منصة)")
    common(p)  # --source already comes from common(data=True)
    p.add_argument("--iterations", type=int, default=500, help="عدد الشموع التي يستهلكها البوت")
    p.add_argument("--root", default="replay-run", help="مجلد السجلات والحالة")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("drift", help="الحيّ مقابل الاختبار: الانزلاق والتكرار والاحتفاظ والفوز (خطوة 12)")
    common(p, data=False)
    p.add_argument("--root", default=".", help="مجلد السجلات والحالة (الافتراضي: الحالي)")
    p.add_argument("--reports-root", dest="reports_root", default=".",
                   help="مجلد reports/ الذي فيه تقارير الاختبار (الافتراضي: الحالي)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="اكتب تقرير Markdown لهذا المسار")
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("basket", help="محفظة أعضاء متعددين: هل التنويع حقيقي؟ (خطوة 24)")
    common(p, data=False)
    p.add_argument("--member", action="append",
                   help="SYMBOL,TIMEFRAME,CSV[,STRATEGY[,FUNDING_CSV]] — كرّرها لكل عضو")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="اكتب ملخص JSON لهذا المسار")
    p.set_defaults(func=cmd_basket)

    p = sub.add_parser("scale", help="سلّم التوسّع: من البحث إلى مال حقيقي (خطوة 26)")
    common(p, data=False)
    p.add_argument("action", nargs="?", default="status", choices=["status", "init", "promote", "demote"])
    p.add_argument("--stage", help="مرحلة البداية/النزول (init/demote)")
    p.add_argument("--note", help="سبب القرار — يُحفظ في السجل")
    p.add_argument("--reason", help="سبب النزول (demote)")
    p.add_argument("--return-pct", type=float, dest="return_pct", help="عائد المرحلة المقاس (بديل عن قراءة state)")
    p.add_argument("--confirm-live", dest="confirm_live", action="store_true", help="تأكيد أن الترقية تعني مالاً حقيقياً")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("portfolio", help="مخاطرة المحفظة المشتركة بين كل البوتات")
    common(p, data=False)
    p.add_argument("--json", action="store_true")
    p.add_argument("--strict", action="store_true", help="اخرج بكود 1 إن تجاوزت المخاطرة السقف")
    p.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("status", help="حالة البوتات ودوائر الأمان")
    common(p, data=False)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("halt", help="أوقف كل التداول فوراً (مفتاح قاتل)")
    common(p, data=False)
    p.add_argument("--reason", default="manual")
    p.set_defaults(func=cmd_halt)

    p = sub.add_parser("resume", help="أزل مفتاح الإيقاف")
    common(p, data=False)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("reset-breaker", help="أعد ضبط دائرة أمان (بعد مراجعة يدوية)")
    common(p, data=False)
    p.add_argument("--level", default="all", choices=["all", "daily", "weekly", "monthly"])
    p.set_defaults(func=cmd_reset_breaker)

    p = sub.add_parser("checklist", help="اكتب قائمة التحقق قبل المال الحقيقي")
    common(p, data=False)
    p.add_argument("--out", default="reports/checklist.md")
    p.set_defaults(func=cmd_checklist)

    p = sub.add_parser("serve", help="لوحة مراقبة محلية (قراءة فقط)")
    common(p, data=False)
    p.add_argument("--host", default="0.0.0.0", help="عنوان الاستماع (0.0.0.0 للوصول من الشبكة)")
    p.add_argument("--port", type=int, default=8787, help="المنفذ")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("journal", help="سجل البحث (تصدير CSV لـ Notion)")
    common(p, data=False)
    p.add_argument("--export-csv", dest="export_csv", action="store_true")
    p.add_argument(
        "--push-notion",
        dest="push_notion",
        action="store_true",
        help="أرسل كل التجارب إلى قاعدة Notion (TFLOW_NOTION_TOKEN + TFLOW_NOTION_DB)",
    )
    p.set_defaults(func=cmd_journal)

    p = sub.add_parser("doctor", help="فحص البيئة والأمان")
    common(p, data=False)
    p.add_argument("--offline", action="store_true", help="تخطَّ فحص المنصة (ساعة/صلاحيات المفتاح)")
    p.set_defaults(func=cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _load_dotenv()
    _setup_logging(getattr(args, "verbose", False))
    try:
        return int(args.func(args))
    except (ConfigError, DataError) as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # pragma: no cover - top-level guard
        if getattr(args, "verbose", False):
            raise
        print(f"✗ {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
