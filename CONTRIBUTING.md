# Contributing

Darkforest One is intentionally narrow. Contributions should strengthen causal correctness,
reproducibility, or the single approved pipeline rather than broaden scope.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
make setup
make check
```

## Change process

1. Start from `main` on a branch named `agent/<description>`.
2. Make the smallest coherent change.
3. Add or update deterministic tests.
4. Run `make check`.
5. Open a draft pull request and complete the protocol and safety checklist.

A change to labels, entry timing, transaction costs, stop/target logic, candidate semantics,
or market scope requires both:

- a new ADR in `docs/decisions/`; and
- an intentional `protocol_version` bump.

Research notebooks, failed experiments, model dumps, market data, credentials, and generated
reports do not belong in Git history.
