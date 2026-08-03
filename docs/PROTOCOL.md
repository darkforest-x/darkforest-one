# Frozen Protocol: df1-eth-15m-short-v1

## Market scope

- Exchange: OKX
- Instrument: ETH-USDT-SWAP
- Timeframe: 15 minutes
- Direction: short only
- Input: closed OHLCV bars in UTC
- Canonical history start: `2024-01-01T00:00:00Z`
- Canonical storage: contiguous 15m Parquet snapshot plus a verified lineage manifest
- Canonical volume: OKX `vol` field; for the swap instrument this is contract volume
- Data lineage hash: protocol + market + data configuration only

## Candidate baseline

The initial candidate source is `ma-density-v1`, based on the normalized spread of SMA/EMA 20, 60, and 120. Candidate generation is causal and produces no order by itself.

## Initial execution assumptions

- Entry: next-bar open after an accepted signal
- Stop: 2 ATR
- Target: 4 ATR
- Timeout: 48 bars
- Risk budget: 0.20% of simulated equity
- Maximum concurrent positions: 1
- Round-trip fee assumption: 8 bps
- Round-trip slippage assumption: 4 bps
- Same-bar stop and target collision: pessimistic resolution

## Versioning rule

Changing the symbol, timeframe, direction, candidate definition, label, entry timing, cost model, stop, target, timeout, feature availability, model, or threshold requires a new manifest and—when semantics change—a new protocol version.

## Promotion rule

Research artifacts may enter replay or paper only after deterministic regeneration, walk-forward validation, matched-control comparison, versioned manifests, and regression tests. No automatic promotion is allowed.
