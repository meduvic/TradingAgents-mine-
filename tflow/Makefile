# TFlow shortcuts. `make demo` needs no keys, no network, no money.
PY ?= python3

.PHONY: help install test lint demo backtest validate paper status portfolio doctor checklist serve data clean

help:
	@echo "make install    # venv + deps + config.yaml/.env"
	@echo "make test       # pytest (~20s)"
	@echo "make lint       # ruff: dead code / syntax"
	@echo "make demo       # backtest + validate + paper, all offline"
	@echo "make backtest   # backtest on synthetic data + HTML report"
	@echo "make validate   # anti-overfitting gates (quick)"
	@echo "make paper      # 300-bar paper-trading replay"
	@echo "make serve      # read-only monitoring dashboard -> http://localhost:8787"
	@echo "make data       # download real BTCUSDT + funding data (checksummed)"
	@echo "make status     # bot state + circuit breakers"
	@echo "make portfolio  # shared 5% risk budget across bots"
	@echo "make doctor     # environment / safety self-check"
	@echo "make checklist  # pre-live checklist -> reports/checklist.md"
	@echo "make clean      # remove runtime artefacts"

install:
	./scripts/setup.sh

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check tflow tests --select F,E9

demo: backtest validate paper
	@echo ""
	@echo "Demo complete. Open: reports/backtest-*/report.html"

backtest:
	$(PY) -m tflow backtest --source synthetic --strategy breakout

validate:
	$(PY) -m tflow validate --source synthetic --strategy breakout --quick

paper:
	$(PY) -m tflow paper --source synthetic --iterations 300

status:
	$(PY) -m tflow status

portfolio:
	$(PY) -m tflow portfolio

serve:
	$(PY) -m tflow serve

data:
	$(PY) scripts/download_data.py

doctor:
	$(PY) -m tflow doctor

checklist:
	$(PY) -m tflow checklist

clean:
	rm -rf reports state logs data journal .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
