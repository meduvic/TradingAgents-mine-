#!/usr/bin/env python3
"""Fetch the real BTCUSDT datasets used by the live-data report (no exchange API).

Why GitHub instead of the exchange? Because ``data-api.binance.vision`` and the
futures REST endpoints are frequently blocked (corporate proxies, CI runners,
sandboxes, some countries). The series below are byte-identical copies of
Binance's public dumps that other people keep in git; the script verifies the
price file against its published sha256 so a corrupted/hijacked mirror cannot
silently poison your research.

Usage::

    python scripts/download_data.py                # writes tflow/data/*.csv
    python scripts/download_data.py --out data/real

Outputs (both ``data/`` and the dashboard/CLI pick them up automatically):

* ``BTCUSDT_1h.csv``      — ``timestamp,open,high,low,close,volume`` (bar OPEN time, UTC)
* ``BTCUSDT_funding.csv`` — ``timestamp,funding`` (8 h prints, UTC)

Nothing here touches the exchange, so it is safe to run in CI and on a locked
down box. It needs only the standard library plus pandas (already a dependency).

Provenance (checked 2026-12):

* price:  github.com/KevinZorro/trading  → datasets/binance/BTCUSDT-1h.csv.gz
          79,759 rows · 2017-08-17 → 2026-09-27 · sha256 of the .gz is pinned below
* funding: github.com/olaxbt/ai-market-maker → data/derivatives/funding_BTCUSDT.csv
          6,114 prints · 2021-01-01 → 2026-07-31

Both are *research copies*, not a data vendor: verify the coverage and the
cadence before trusting them, and prefer your own exchange dump for production.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

PRICE_SHA256 = "0876183cf3d243151bda723455767e368d8df7aa7c843d72e88aef933a54c6e3"
# GitHub Contents API with the raw media type: works where raw.githubusercontent.com
# is blocked (it is on many corporate/CI networks) and never rate-limits as hard.
SOURCES = {
    # BTC: hourly, 2017-08 → 2026-09 (the series this repo validated)
    "price": ("KevinZorro", "trading", "datasets/binance/BTCUSDT-1h.csv.gz"),
    "funding": ("olaxbt", "ai-market-maker", "data/derivatives/funding_BTCUSDT.csv"),
    # ETH: daily, 2021-01 → 2026-07 — the only multi-year public ETH series that
    # survives the "is it long enough to validate?" test. Daily is *not* the
    # deployment timeframe; it is the cross-asset check.
    "eth_price": ("olaxbt", "ai-market-maker", "data/ohlcv/ETH_USDT_1d.csv"),
    "eth_funding": ("olaxbt", "ai-market-maker", "data/derivatives/funding_ETHUSDT.csv"),
}

PRICE_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def _get(url: str, timeout: int = 120, headers: dict[str, str] | None = None) -> bytes:
    hdrs = {"User-Agent": "tflow-data/1.0"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _github_blob(owner: str, repo: str, path: str) -> bytes:
    """Download a file from a public repo via the Contents API (raw media type)."""
    api = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    headers = {"Accept": "application/vnd.github.raw", "X-GitHub-Api-Version": "2022-11-28"}
    try:
        return _get(api, headers=headers)
    except urllib.error.HTTPError as exc:
        if exc.code not in (403, 404, 415):
            raise
        # fall back to the JSON envelope (contents are base64-encoded there)
        payload = json.loads(_get(api, headers={**headers, "Accept": "application/vnd.github+json"}))
        return base64.b64decode(payload["content"])
    except urllib.error.URLError:
        # some networks block api.github.com: last resort, the plain raw host
        return _get(f"https://raw.githubusercontent.com/{owner}/{repo}/main/{path}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_price(out_dir: Path) -> Path:
    owner, repo, path = SOURCES["price"]
    print(f"↓ github.com/{owner}/{repo} :: {path}")
    blob = _github_blob(owner, repo, path)
    digest = _sha256(blob)
    if PRICE_SHA256 and digest != PRICE_SHA256:
        raise SystemExit(
            f"✗ checksum mismatch for {owner}/{repo}/{path}\n  expected {PRICE_SHA256}\n  got      {digest}\n"
            "  refusing to write a file that is not the dataset this repo validated."
        )
    raw = gzip.decompress(blob)

    import pandas as pd

    df = pd.read_csv(io.BytesIO(raw))
    if "open_time" not in df.columns:
        raise SystemExit(f"✗ unexpected columns: {list(df.columns)[:8]}")
    # the upstream `timestamp` column is the bar CLOSE; we trade on open times
    df["timestamp"] = pd.to_datetime(df["open_time"], utc=True)
    clean = df[PRICE_COLS].sort_values("timestamp")
    target = out_dir / "BTCUSDT_1h.csv"
    clean.to_csv(target, index=False)

    gaps = int((clean["timestamp"].diff().dropna() != pd.Timedelta(hours=1)).sum())
    print(f"✓ {len(clean):,} bars → {target}")
    print(f"  {clean['timestamp'].iloc[0]} → {clean['timestamp'].iloc[-1]} · non-1h steps: {gaps}")
    return target


def fetch_funding(out_dir: Path) -> Path:
    owner, repo, path = SOURCES["funding"]
    print(f"↓ github.com/{owner}/{repo} :: {path}")
    raw = _github_blob(owner, repo, path)

    import pandas as pd

    df = pd.read_csv(io.BytesIO(raw))
    if "timestamp_ms" in df.columns:
        ts = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True).dt.floor("s")
    else:
        ts = pd.to_datetime(df.iloc[:, 0], utc=True)
    rate_col = next((c for c in ("funding_rate", "funding", "rate") if c in df.columns), None)
    if rate_col is None:
        raise SystemExit(f"✗ no funding-rate column in {list(df.columns)}")
    clean = (
        pd.DataFrame({"timestamp": ts, "funding": df[rate_col].astype(float)})
        .dropna()
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
    )
    target = out_dir / "BTCUSDT_funding.csv"
    clean.to_csv(target, index=False)

    steps = clean["timestamp"].diff().dropna().dt.total_seconds().div(3600).value_counts()
    apr = float(clean["funding"].mean()) * 3 * 365 * 100
    print(f"✓ {len(clean):,} funding prints → {target}")
    print(
        f"  {clean['timestamp'].iloc[0]} → {clean['timestamp'].iloc[-1]} · "
        f"cadence {steps.index[0]:.0f}h · mean APR {apr:+.2f}%"
    )
    return target


def fetch_eth(out_dir: Path) -> tuple[Path, Path]:
    owner, repo, path = SOURCES["eth_price"]
    print(f"↓ github.com/{owner}/{repo} :: {path}")
    raw = _github_blob(owner, repo, path)

    import pandas as pd

    df = pd.read_csv(io.BytesIO(raw))
    ts = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    clean = (
        pd.DataFrame(
            {
                "timestamp": ts,
                "open": df["open"].astype(float),
                "high": df["high"].astype(float),
                "low": df["low"].astype(float),
                "close": df["close"].astype(float),
                "volume": df["volume"].astype(float),
            }
        )
        .dropna()
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
    )
    price_path = out_dir / "ETHUSDT_1d.csv"
    clean.to_csv(price_path, index=False)
    print(f"✓ {len(clean):,} bars → {price_path}")
    print(f"  {clean['timestamp'].iloc[0]} → {clean['timestamp'].iloc[-1]} (daily)")

    owner, repo, path = SOURCES["eth_funding"]
    print(f"↓ github.com/{owner}/{repo} :: {path}")
    fraw = pd.read_csv(io.BytesIO(_github_blob(owner, repo, path)))
    fts = pd.to_datetime(fraw["timestamp_ms"], unit="ms", utc=True).dt.floor("s")
    fund = (
        pd.DataFrame({"timestamp": fts, "funding": fraw["funding_rate"].astype(float)})
        .dropna()
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
    )
    funding_path = out_dir / "ETHUSDT_funding.csv"
    fund.to_csv(funding_path, index=False)
    print(f"✓ {len(fund):,} funding prints → {funding_path}")
    return price_path, funding_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download the real BTCUSDT research datasets")
    ap.add_argument("--out", default="data", help="target directory (default: data/)")
    ap.add_argument("--price-only", action="store_true")
    ap.add_argument("--funding-only", action="store_true")
    ap.add_argument("--eth", action="store_true", help="also fetch ETHUSDT daily + ETH funding (cross-asset)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not args.funding_only:
            fetch_price(out_dir)
        if not args.price_only:
            fetch_funding(out_dir)
        if args.eth:
            fetch_eth(out_dir)
    except urllib.error.URLError as exc:
        print(f"✗ network error: {exc}", file=sys.stderr)
        return 1
    print("\nNext:\n  tflow backtest --source csv --csv %s/BTCUSDT_1h.csv "
          "--funding-csv %s/BTCUSDT_funding.csv --strategy funding" % (out_dir, out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
