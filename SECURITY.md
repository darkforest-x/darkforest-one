# Security and trading safety

Darkforest One v0.1 is paper-only. It must not submit real orders.

- Never commit API keys, account identifiers, cookies, private endpoints, or `.env` files.
- Use read-only credentials when market-data authentication is eventually required.
- Treat any path capable of placing, amending, or cancelling a real order as a critical vulnerability.
- Treat look-ahead leakage, silent data gaps, side inversion, cost omission, and replay/paper divergence as safety defects.
- Do not include exploitable credential details in public issues. Report them privately to the repository owner.
