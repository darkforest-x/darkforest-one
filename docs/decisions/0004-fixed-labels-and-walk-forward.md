# ADR 0004: Fixed labels and purged walk-forward judgment

## Status

Accepted

## Context

P1 produces causal opportunities and retrospective matched controls, but it intentionally reads no
future outcome. P2 must determine whether candidate quality can be estimated after conservative
costs without allowing outcome data, reused controls, or the frozen holdout to leak into model
selection.

The initial real dataset contains only 53 candidate events. This is enough to exercise a narrow
walk-forward protocol, but not enough to justify broad hyperparameter search or causal claims.

## Decision

Use a fixed short outcome: enter at the next bar open, stop at 2 signal ATR, target at 4 signal
ATR, time out after 48 bars, resolve same-bar collisions at the stop, fill stop gaps at the worse
bar open, cap favorable target gaps at the target, and subtract fixed 8 bps fee plus 4 bps
slippage costs. Preserve candidate/control pairs and censor pairs that cannot observe the full
horizon.

Fit `lgbm-net-return-v1` only on candidate rows with five frozen point-in-time P1 features. Use
expanding folds with at least 20 post-purge train rows, at least 8 post-purge calibration rows, 8
test rows, and an 8-candidate step. Move a test boundary forward when labels unavailable at the
next split would violate those minimums. Keep the threshold fixed at predicted net return zero;
matched controls are evaluation-only, and the gate compares accepted candidates only with their
own paired controls.

Persist labels, OOS predictions, metrics, and a final research model with semantic and byte hashes.
Bind them to upstream content, configuration, dependency versions, source commits, and the frozen
development cutoff. Validation regenerates the whole result.

## Consequences

- P2 results are time-ordered, cost-aware, and reproducible.
- The final research model is distinct from OOS fold models and never supports the reported OOS
  metrics.
- Small samples and sparse folds remain an explicit limitation.
- A failed economic gate blocks P3 and promotion; it is not repaired by searching the holdout.
- Funding, portfolio sizing, concurrent-position effects, and equity-curve replay remain outside P2.
