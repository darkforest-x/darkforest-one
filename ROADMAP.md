# Roadmap

## P0 — Protocol and skeleton

- [x] Freeze ETH-USDT-SWAP / 15m / short-only scope
- [x] Add immutable domain contracts
- [x] Add fail-closed configuration validation
- [x] Add deterministic numerical candidate baseline
- [x] Add causal replay stream skeleton

## P1 — Data and candidates

- [ ] Implement OKX historical and incremental bar ingestion
- [ ] Persist canonical Parquet bars
- [ ] Add gap, duplicate, freshness, and closed-bar validation
- [ ] Build MA-density candidate dataset
- [ ] Add matched random controls

## P2 — Judgment

- [ ] Generate fixed-protocol net-return labels
- [ ] Train LightGBM regressor
- [ ] Add walk-forward train/calibration/test splits
- [ ] Freeze threshold and model manifest

## P3 — Replay

- [ ] Implement next-bar-open entry
- [ ] Implement pessimistic intrabar TP/SL resolution
- [ ] Record fees, slippage, and immutable trade ledger
- [ ] Reconcile replay results against labeling outputs

## P4 — Paper

- [ ] Incremental closed-bar scheduler
- [ ] Idempotent virtual order and position state
- [ ] Restart-safe ledger
- [ ] Replay/paper parity regression tests

## P5 — Candidate plugins

- [ ] Add causal right-edge YOLO adapter only after baseline validation
- [ ] Compare numerical, YOLO, and hybrid candidates under identical controls
