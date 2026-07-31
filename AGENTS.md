# AGENTS.md

## Mission

Build `darkforest-one` as a small, causal, reproducible research and paper-trading engine. The v0.1 scope is deliberately frozen to OKX `ETH-USDT-SWAP`, 15-minute closed bars, and short-only decisions.

## Non-negotiable boundaries

- Never add real-order submission in v0.1.
- Never consume an unclosed bar or a feature unavailable at `available_time`.
- Never add a second symbol, timeframe, or direction without a new protocol version.
- Never tune against the frozen test period.
- Never promote a research artifact automatically.
- Every trade must retain candidate, model, strategy, configuration, and cost lineage.

## Change workflow

1. State the hypothesis and affected protocol fields.
2. Add or update regression tests before changing behavior.
3. Run `make check`.
4. Record meaningful scope or protocol changes in `ROADMAP.md` and `docs/PROTOCOL.md`.
5. Keep commits small and single-purpose.

## Current implementation order

1. P1 data ingestion and validation.
2. P1 deterministic candidate dataset and matched controls.
3. P2 fixed-protocol labels and LightGBM walk-forward evaluation.
4. P3 replay parity and immutable ledger.
5. P4 paper mode.
6. P5 optional YOLO candidate adapter.
