PY ?= .venv/bin/python
Q ?= Who leads the team that owns the Risk Engine?

.PHONY: install ui eval ask test lint typecheck check

install:        ## create venv and install with the neural embedder and dev tools
	python3 -m venv .venv && $(PY) -m pip install -e ".[semantic,dev]"

ui:             ## web console at http://localhost:8095
	$(PY) -m agrag.cli ui

eval:           ## ablation table, also written to eval/results.md
	$(PY) -m agrag.cli eval --out eval/results.md

ask:            ## make ask Q="your question"
	$(PY) -m agrag.cli ask --trace "$(Q)"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

typecheck:
	$(PY) -m mypy

check: lint typecheck test
