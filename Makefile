.PHONY: setup install test lint typecheck check validate demo data-update data-validate candidates-build candidates-validate judgment-build judgment-validate clean

PYTHON ?= python

setup: install

install:
	$(PYTHON) -m pip install -e ".[dev,ml]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy src

check: lint typecheck test validate

validate:
	PYTHONPATH=src $(PYTHON) -m darkforest_one validate-config

demo:
	PYTHONPATH=src $(PYTHON) -m darkforest_one demo-candidate --bandwidth-atr 0.20 --volatility-percentile 0.20

data-update:
	PYTHONPATH=src $(PYTHON) -m darkforest_one data update

data-validate:
	PYTHONPATH=src $(PYTHON) -m darkforest_one data validate

candidates-build:
	PYTHONPATH=src $(PYTHON) -m darkforest_one candidates build

candidates-validate:
	PYTHONPATH=src $(PYTHON) -m darkforest_one candidates validate

judgment-build:
	PYTHONPATH=src $(PYTHON) -m darkforest_one judgment build

judgment-validate:
	PYTHONPATH=src $(PYTHON) -m darkforest_one judgment validate

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info
