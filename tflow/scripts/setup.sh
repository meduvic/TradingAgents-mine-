#!/usr/bin/env bash
# TFlow bootstrap: venv + deps + example config. Safe to re-run.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

echo "==> Python: $("$PYTHON" -V)"
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Installing dependencies"
pip install --quiet --upgrade pip
pip install --quiet -e '.[exchange,dev]'

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "==> Created config.yaml from the example"
fi

if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
  echo "==> Created .env (chmod 600) — add your trade-only API keys there"
fi

echo "==> Self-check"
python -m tflow doctor || true

cat <<'EOF'

✅ Ready. Suggested first session (no keys, no money, no internet needed):

  source .venv/bin/activate
  python -m tflow strategies
  python -m tflow backtest --source synthetic --strategy breakout
  python -m tflow validate --source synthetic --quick
  python -m tflow paper --source synthetic --iterations 400
  open reports/backtest-*/report.html

Then read docs/production-checklist.md before touching real money.
EOF
