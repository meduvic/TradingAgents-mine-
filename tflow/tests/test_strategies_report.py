from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tflow.backtest.engine import run_backtest
from tflow.data import attach_funding, generate_synthetic, prepare_multi_timeframe, synthetic_funding
from tflow.journal import Journal, JournalEntry
from tflow.report import svg_equity_curve, write_report
from tflow.strategies import REGISTRY, StrategyDataError, available, get_strategy


@pytest.fixture()
def prepared() -> pd.DataFrame:
    df = generate_synthetic(bars=1_500, timeframe="1h", seed=13)
    return prepare_multi_timeframe(df, higher_timeframe="4h")


@pytest.fixture()
def prepared_with_funding(prepared: pd.DataFrame) -> pd.DataFrame:
    return attach_funding(prepared, synthetic_funding(prepared, seed=3))


def test_registry_lists_all_strategies():
    assert set(available()) == {"breakout", "trend", "meanrev", "funding"}
    assert all(cls.name in REGISTRY for cls in REGISTRY.values())
    with pytest.raises(KeyError):
        get_strategy("does-not-exist")


def test_each_strategy_emits_well_formed_signals(prepared, prepared_with_funding):
    frames = {"funding": prepared_with_funding}
    for name in available():
        strategy = get_strategy(name)
        out = strategy.prepare(frames.get(name, prepared))
        for col in ("sig_long", "sig_short", "exit_long", "exit_short", "stop_long", "stop_short"):
            assert col in out.columns, (name, col)
        assert out["sig_long"].dtype == bool and out["sig_short"].dtype == bool
        # signals must exist somewhere on a 1500-bar synthetic market
        assert int(out["sig_long"].sum() + out["sig_short"].sum()) > 0, name
        longs = out[out["sig_long"]]
        if not longs.empty:
            assert (longs["stop_long"] < longs["close"]).all()
        shorts = out[out["sig_short"]]
        if not shorts.empty:
            assert (shorts["stop_short"] > shorts["close"]).all()


def test_funding_strategy_requires_funding_data(prepared):
    with pytest.raises(StrategyDataError, match="funding"):
        get_strategy("funding").prepare(prepared)


def test_funding_strategy_trades_extremes(prepared_with_funding):
    out = get_strategy("funding").prepare(prepared_with_funding)
    signals = int(out["sig_long"].sum() + out["sig_short"].sum())
    assert signals > 0
    long_rows = out[out["sig_long"]]
    assert (long_rows["funding_pct"] <= 0.10 + 1e-9).all()
    assert (long_rows["funding_z"] <= -1.0 + 1e-9).all()
    assert (long_rows["rsi"] > 30.0).all()  # never buy the free-fall


def test_funding_strategy_is_long_only_by_default(prepared_with_funding, cfg):
    out = get_strategy("funding").prepare(prepared_with_funding)
    assert not out["sig_short"].any()
    # the short leg exists as a hypothesis, behind an explicit switch
    params = dict(cfg.strategy.params, funding_shorts_enabled=1.0)
    with_shorts = get_strategy("funding", params).prepare(prepared_with_funding)
    assert with_shorts["sig_short"].sum() >= 0


def test_regime_gating_is_respected():
    assert "chop" in get_strategy("meanrev").allowed_regimes
    assert "chop" not in get_strategy("trend").allowed_regimes
    assert get_strategy("meanrev").regime_ok("chop")
    assert not get_strategy("meanrev").regime_ok("bull")
    assert get_strategy("breakout").regime_ok("bull")


def test_strategy_backtests_are_consistent(prepared, prepared_with_funding, cfg):
    frames = {"funding": prepared_with_funding}
    for name in available():
        res = run_backtest(cfg, frames.get(name, prepared), get_strategy(name))
        assert res.metrics["num_trades"] >= 0
        assert len(res.equity) > 0
        assert res.equity.iloc[-1] > 0
        if res.trades:
            assert all(t.entry_ts <= t.exit_ts for t in res.trades)
            assert all(t.qty > 0 for t in res.trades)
            assert all(np.isfinite(t.pnl) for t in res.trades)


def test_svg_curve_handles_short_and_empty_series():
    assert "Not enough" in svg_equity_curve(pd.Series([1.0]))
    idx = pd.date_range("2024-01-01", periods=50, freq="1h", tz="UTC")
    svg = svg_equity_curve(pd.Series(np.linspace(100, 120, 50), index=idx))
    assert "<svg" in svg and "polyline" in svg or "<path" in svg


def test_write_report_creates_all_artefacts(tmp_path, prepared, cfg):
    res = run_backtest(cfg, prepared, get_strategy("breakout"))
    paths = write_report(
        tmp_path / "out",
        title="اختبار",
        subtitle="BTC/USDT 1h",
        metrics=res.metrics,
        equity=res.equity,
        benchmark=res.benchmark,
        trades=res.trades,
        events=res.events,
        sections=[("قسم", "<p>hello</p>")],
    )
    for key in ("html", "markdown", "summary", "trades", "equity"):
        assert paths[key].exists(), key
    html = paths["html"].read_text(encoding="utf-8")
    assert "اختبار" in html and "svg" in html
    assert "بطاقة التقييم" in html
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "# اختبار" in md
    summary = paths["summary"].read_text(encoding="utf-8")
    assert '"scorecard"' in summary


def test_journal_writes_jsonl_markdown_and_csv(tmp_path):
    journal = Journal(tmp_path / "journal")
    journal.add(
        JournalEntry(
            strategy="breakout",
            symbol="BTC/USDT",
            timeframe="1h",
            stage="backtest",
            metrics={"total_return_pct": 4.2, "sharpe": 1.3},
            verdict="pass",
            notes="first idea",
        )
    )
    journal.add(JournalEntry(strategy="trend", symbol="ETH/USDT", timeframe="4h", stage="validate"))
    assert len(journal.entries()) == 2
    markdown = (tmp_path / "journal" / "research-log.md").read_text(encoding="utf-8")
    assert "breakout" in markdown and "4.2" in markdown
    csv_path = journal.to_csv()
    assert csv_path.exists() and "strategy" in csv_path.read_text(encoding="utf-8")
