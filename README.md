# darkforest-x

Minimal causal research and paper-trading engine extracted from the larger Fable Trading project.

## Scope v0.1

- Exchange: OKX
- Instrument: ETH-USDT-SWAP
- Timeframe: 15m
- Direction: short-only
- Candidate source: numerical moving-average density detector
- Judgment model: LightGBM regression
- Execution: deterministic historical replay and paper simulation
- Live trading: intentionally disabled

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

The initial commit establishes the protocol, domain contracts, deterministic candidate baseline, configuration, tests, and CLI skeleton. Model training and OKX ingestion are explicit next milestones.

## Commands

```bash
python -m darkforest_x validate-config
python -m darkforest_x demo-candidate
pytest
```

## Safety boundary

This repository must not submit real exchange orders in v0.1. Research results do not enter the active pipeline without a new protocol version and regression tests.
