.PHONY: setup install test lint check validate demo clean

setup: install

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	python -m ruff check src tests

check: lint test validate

validate:
	PYTHONPATH=src python -m darkforest_x validate-config

demo:
	PYTHONPATH=src python -m darkforest_x demo-candidate --bandwidth-atr 0.20 --volatility-percentile 0.20

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info
