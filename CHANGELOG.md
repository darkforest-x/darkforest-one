# Changelog

All notable changes to Darkforest One will be documented here.

## Unreleased

- Add fixed next-bar-open short labels with ATR exits and separated gross/cost/net returns.
- Add deterministic, purged LightGBM walk-forward evaluation and matched-control reporting.
- Add fail-closed P2 artifacts, reproducibility validation, and frozen pre-holdout cutoff.
- Add `dfone judgment build` and `dfone judgment validate`.
- Add public OKX 15-minute history ingestion with bounded pagination and retries.
- Add idempotent incremental canonical-bar updates.
- Add atomic Parquet snapshots with content and artifact hashes in a JSON manifest.
- Reject malformed, conflicting, gapped, unclosed, future, and stale bar sequences.
- Add `dfone data update` and `dfone data validate`.
- Rename the project to Darkforest One.
- Rename the Python package to `darkforest_one` and the CLI to `dfone`.
- Freeze the initial protocol identifier as `df1-eth-15m-short-v1`.

## 0.1.0 — Foundation

- Freeze the ETH-USDT-SWAP / 15m / short-only / paper-only protocol.
- Define typed domain and configuration contracts.
- Add the numerical MA-density candidate baseline.
- Add causal bar replay primitives and data validation.
- Add tests, CI, contribution rules, architecture documentation, and roadmap.
