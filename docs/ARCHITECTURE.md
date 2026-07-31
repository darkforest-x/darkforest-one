# Architecture

## Design objective

`darkforest-one` is a deliberately narrow vertical slice extracted from `fable-trading`. It exists to answer whether one causal ETH 15-minute short signal can survive selection, costs, replay, and forward paper validation.

## Main flow

```text
closed canonical bar
  -> causal feature snapshot
  -> candidate generator
  -> judgment prediction
  -> fixed decision policy
  -> replay or paper execution
  -> immutable ledger
  -> evaluation report
```

## Module contracts

- `data`: acquire, canonicalize, persist, and validate closed bars.
- `features`: produce point-in-time features from available history only.
- `candidate`: propose opportunities; it does not decide whether to trade.
- `judgment`: estimate net outcome under the frozen execution protocol.
- `strategy`: turn a prediction into an accepted or rejected decision.
- `execution`: replay or simulate positions using shared semantics.
- `evaluation`: compare candidates, accepted trades, controls, and costs.
- `governance`: validate protocol scope and artifact lineage.

## Dependency direction

Domain objects have no infrastructure dependencies. Candidate, judgment, strategy, and execution depend on domain contracts. Infrastructure modules must not leak exchange-specific payloads into the domain layer.

## Modes

- `replay`: historical bars are yielded one at a time.
- `paper`: only newly closed bars are processed; no exchange order is submitted.
- `live`: intentionally absent in v0.1.
