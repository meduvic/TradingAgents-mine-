#!/usr/bin/env bash
# انقل مجلد tflow إلى مستودع مستقل بتاريخه الكامل.
#
#   ./scripts/split-tflow-to-own-repo.sh                  # ينشئ meduvic/tflow (خاص) ويدفع
#   ./scripts/split-tflow-to-own-repo.sh owner/name       # اسم آخر
#   ./scripts/split-tflow-to-own-repo.sh /tmp/probe.git   # هدف محلي (للتجربة بلا GitHub)
#
# لماذا السكربت بدل أوامر متفرّقة؟ لأن `git subtree split` يجب أن تنفَّذ على نسخة
# نظيفة: لو نفّذتها في مجلد العمل تُنشئ فرعاً محلياً ثالثاً، ولو أخطأت في الترتيب
# دفعت تاريخاً بلا الملفات. السكربت يعمل في مجلد مؤقت ويحذفه.
#
# لا يحذف tflow من هذا المستودع. الحذف خطوة لاحقة ومقصودة (انظر README): لا تحذف
# المصدر الوحيد العامل قبل أن تتأكّد أن المستودع الجديد يستنسخ ويعمل.
set -euo pipefail

TARGET="${1:-meduvic/tflow}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "▸ المصدر: $SRC"
echo "▸ الهدف:  $TARGET"
echo "▸ مجلد مؤقت: $WORK"

git clone --quiet --no-local "$SRC" "$WORK/src"
cd "$WORK/src"
git subtree split --prefix=tflow -b tflow-main >/dev/null

git clone --quiet --branch tflow-main --single-branch "file://$WORK/src" "$WORK/out"
cd "$WORK/out"
git checkout --quiet -B main

# --------------------------------------------------------------------------- #
# ما يحتاجه المستودع المستقل ولا يعنيه تاريخ tflow
# --------------------------------------------------------------------------- #
cp "$WORK/src/LICENSE" LICENSE

mkdir -p .github/workflows
cat > .github/workflows/ci.yml <<'YAML'
name: ci

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

jobs:
  test:
    name: python ${{ matrix.python }}
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python: ["3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python }}
          cache: pip
          cache-dependency-path: requirements.txt

      - name: Install
        run: |
          python -m pip install --upgrade pip
          pip install -e '.[dev]'

      - name: Lint (dead code / syntax)
        run: |
          pip install ruff
          ruff check tflow tests --select F,E9

      - name: Tests
        run: pytest -q

      - name: Offline smoke run
        run: |
          python -m tflow doctor
          python -m tflow backtest --source synthetic --strategy breakout --bars 1500
          python -m tflow paper --source synthetic --iterations 40
YAML

python3 - <<'PY'
import pathlib
p = pathlib.Path("README.md")
s = p.read_text()
anchor = "TFlow هو تنفيذ عملي لكتالوج بناء بوت التداول"
note = (
    "> **هذا المستودع هو البيت المستقل لـ tflow.** كان التطوير يحدث داخل\n"
    "> [`meduvic/TradingAgents-mine-`](https://github.com/meduvic/TradingAgents-mine-) تحت\n"
    "> المجلد `tflow/`، ونُقل هنا بتاريخه الكامل وأُضيف له CI خاص.\n\n"
)
if anchor in s and "البيت المستقل" not in s:
    s = s.replace(anchor, note + anchor, 1)
    p.write_text(s)
PY

git add -A
git -c user.name="tflow split" -c user.email="noreply@example.com" \
    commit --quiet -m "Stand alone: own CI, own LICENSE, and a note on where it came from

tflow was developed as a subdirectory of meduvic/TradingAgents-mine-. This
repository is now its home: the full history was carried over by git subtree
split, the path-filtered workflow was replaced by a root-level one, and the
LICENSE travels with the code it covers."

# --------------------------------------------------------------------------- #
# الإنشاء والدفع
# --------------------------------------------------------------------------- #
if [[ "$TARGET" == /* || "$TARGET" == file://* || "$TARGET" == git@* || "$TARGET" == https://* ]]; then
    echo "▸ هدف محلي/صريح — تخطّي gh repo create"
    git push --quiet "$TARGET" main
else
    if ! gh repo view "$TARGET" >/dev/null 2>&1; then
        gh repo create "$TARGET" --private \
            --description "tflow — بوت تداول كمي بالعربية: اختبار رجعي، بوابات مقاومة الإفراط، تداول ورقي وحيّ"
    fi
    git push --quiet "https://github.com/$TARGET.git" main
fi

echo
echo "✓ تم. المستودع الجديد يحتوي:"
git log --oneline | sed 's/^/    /'
echo
echo "الخطوة التالية (يدوياً، بعد التأكّد): احذف tflow/ من المستودع الأصلي."
