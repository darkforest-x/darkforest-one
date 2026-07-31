# darkforest-x

A minimal causal research and paper-trading engine extracted from the larger Fable Trading project.

## Scope v0.1

- Exchange: OKX
- Instrument: ETH-USDT-SWAP
- Timeframe: 15m
- Direction: short-only
- Candidate source: numerical moving-average density detector
- Judgment model: LightGBM regression (P2)
- Execution: deterministic historical replay and paper simulation
- Live trading: intentionally absent

## Pipeline

```text
closed 15m bars
  -> causal features
  -> candidate generation
  -> model prediction
  -> fixed policy
  -> replay/paper execution
  -> immutable ledger
  -> evaluation report
```

## Development status

P0 establishes the frozen protocol, typed domain contracts, strict fail-closed configuration,
artifact fingerprints, deterministic candidate baseline, causal replay stream, CI, tests, and CLI.
OKX ingestion and candidate-dataset construction are the next milestone.

## Local setup

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
make setup
make check
```

Without installing the package, the current skeleton can be exercised with:

```bash
PYTHONPATH=src python -m darkforest_x validate-config
PYTHONPATH=src python -m darkforest_x demo-candidate \
  --bandwidth-atr 0.20 \
  --volatility-percentile 0.20
python -m pytest -q
```

## Documentation

- [`ROADMAP.md`](ROADMAP.md): phased delivery plan and exit gates
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): module boundaries and dependency direction
- [`docs/PROTOCOL.md`](docs/PROTOCOL.md): frozen `dx-15m-short-v1` semantics
- [`docs/decisions/0001-minimal-causal-core.md`](docs/decisions/0001-minimal-causal-core.md): first architecture decision
- [`AGENTS.md`](AGENTS.md): constraints for future coding agents

## Safety boundary

This repository must not submit real exchange orders in v0.1. Research results do not enter
replay or paper without a versioned protocol or manifest and regression tests.
