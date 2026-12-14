# Notes for AI agents working on Equipoise

Run with `PYTHONPATH=src` (pure Python + NumPy; the optional C++ extension is built from `cpp/`).

## Verification rules (read before writing a test or a cross-check)

Follow [docs/verification_policy.md](docs/verification_policy.md). In short:

- Say what a check compares against: analytic, independent implementation, literature, self-consistency,
  or a same-code regression. In `cross_check.py`, declare component checks as
  `verification.CheckRecord(name, measured, tolerance, reference_kind, signal_scale)`.
- Do not make a test pass by fitting or tuning to the code's own output. If an expected value is the
  code's own output, tag it `# snapshot:`. If an input was chosen to reproduce it, tag it `# calibrated:`.
  If a threshold was set on this very case, tag it `# tuned:`. Cite real references with `# ref:`.
- State tolerances relative to the signal or in units of an error bar. Compare stochastic results in
  units of their standard error (`verification.batch_zscore`).
- Audit sum rules, positivity and detailed balance on raw output, before clipping, projection or
  overwriting. A property enforced by construction is not a test of it.
- Validate calibrated or fitted parameters on held-out data.
- Show that a new check can fail: add a negative control (`verification.assert_falsifiable`).
- In verdict code, use `worst()` and `within()`, never builtin `max`/`min` or bare `<=`.

Before pushing, run `python tools/check_verification_rules.py --diff-base origin/main`. CI runs it too.
