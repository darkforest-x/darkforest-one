.PHONY: setup install test lint typecheck check validate demo data-update data-validate candidates-build candidates-validate clean

setup: install

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	python -m ruff check src tests

typecheck:
	python -m mypy src

check: lint typecheck test validate

validate:
	PYTHONPATH=src python -m darkforest_one validate-config

demo:
	PYTHONPATH=src python -m darkforest_one demo-candidate --bandwidth-atr 0.20 --volatility-percentile 0.20

data-update:
	PYTHONPATH=src python -m darkforest_one data update

data-validate:
	PYTHONPATH=src python -m darkforest_one data validate

candidates-build:
	PYTHONPATH=src python -m darkforest_one candidates build

candidates-validate:
	PYTHONPATH=src python -m darkforest_one candidates validate

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info
