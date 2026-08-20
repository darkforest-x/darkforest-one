# ARCHIVED

This repository has been consolidated into `darkforest-x/fable-trading`.

- Canonical repository: `darkforest-x/fable-trading`
- Source frozen commit: `fd36dd1adc5844f241122c3853eb4d3e675a9c11`
- Migration PR: https://github.com/darkforest-x/fable-trading/pull/1
- Migration merge commit: `31d6b2aa39cc8cc454144228980c8eb427f868c4` (PR #1, merged into main)
- Canonical module: `yoyo/data/continuity.py, yoyo/artifacts/lineage.py, yoyo/evaluation/, experiments/historical/darkforest_one/`
- Status: read-only historical research — superseded — P1 complete, P2 never started

No further development occurs in this repository. Its conclusions, including the
negative ones, are registered in `experiments/registry.yaml` and summarised in
`experiments/historical/` in the canonical repository. Nothing here was deleted.

---

# Darkforest One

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
P1-A adds public OKX history ingestion, idempotent incremental updates, canonical Parquet
snapshots, lineage manifests, and strict closed-bar continuity/freshness checks. P1-B adds the
causal MA-density dataset, deterministic density diagnostics, exact-stratum matched random
controls, and a second fail-closed artifact manifest. P2 adds fixed next-bar-open labels,
separated costs, purged LightGBM walk-forward evaluation, matched-control comparison, and a third
fail-closed artifact manifest. The first real-data P2 run is reproducible but does not pass the
economic promotion gate, so P3 remains blocked.

## Local setup

Python 3.11 through 3.13 is supported.

```bash
python -m venv .venv
source .venv/bin/activate
make setup
make check
```

After installation, the current skeleton can be exercised with:

```bash
dfone validate-config
dfone demo-candidate \
  --bandwidth-atr 0.20 \
  --volatility-percentile 0.20
python -m pytest -q

# Public market data only; no API key is required.
dfone data update
dfone data validate

# Offline: reads only the verified canonical snapshot.
dfone candidates build
dfone candidates validate

# Offline development only; refuses data beyond the frozen P2 cutoff.
dfone judgment build
dfone judgment validate
```

The equivalent module entry point is `python -m darkforest_one`.

## Documentation

- [`ROADMAP.md`](ROADMAP.md): phased delivery plan and exit gates
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): module boundaries and dependency direction
- [`docs/PROTOCOL.md`](docs/PROTOCOL.md): frozen `df1-eth-15m-short-v1` semantics
- [`docs/decisions/0001-minimal-causal-core.md`](docs/decisions/0001-minimal-causal-core.md): first architecture decision
- [`docs/decisions/0002-canonical-okx-data.md`](docs/decisions/0002-canonical-okx-data.md): canonical data decision
- [`docs/decisions/0003-causal-candidates-and-controls.md`](docs/decisions/0003-causal-candidates-and-controls.md): P1-B candidate and control decision
- [`docs/decisions/0004-fixed-labels-and-walk-forward.md`](docs/decisions/0004-fixed-labels-and-walk-forward.md): P2 labels, splits, and judgment decision
- [`AGENTS.md`](AGENTS.md): constraints for future coding agents

## Safety boundary

This repository must not submit real exchange orders in v0.1. Research results do not enter
replay or paper without a versioned protocol or manifest and regression tests. Generated market
data and manifests stay outside Git history.
