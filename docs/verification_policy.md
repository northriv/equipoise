# Verification policy

[日本語版](./verification_policy.ja.md)

Equipoise claims that its solvers are mutually cross-validated. That claim is only as good as the checks
behind it. A December 2026 audit found checks that could not fail or that compared the code with itself:

- NaN discrepancies passed because builtin `max(0.0, nan)` returns `0.0`.
- Sum rules and positivity were verified after the data had been clipped or renormalized to satisfy them.
- A "KMS audit" evaluated an identity of the spectrum construction (`S(-ω) := e^{-βω} S(ω)`).
- A calibration was "validated" on the very site it was fitted to.
- A six-parameter fit to six data points was "tested" with `f12 > 0`, which its lower bound guaranteed.
- Expected values in tests were snapshots of the code's own output, and some thresholds were tuned on
  the very case they were asserted on.
- Several tolerances were larger than the compared signal, so an all-zero result would have passed.

This page lists the rules that keep those patterns out. The mechanical rules run in CI
(`tools/check_verification_rules.py`). The rest are review rules for anyone writing or reviewing a
check, whether a person or an AI agent.

## 1. Every check says what it is compared against

A reference is one of these kinds (`equipoise.verification.REFERENCE_KINDS`), from strongest to weakest:

| kind | meaning |
| --- | --- |
| `analytic` | closed-form result or exact identity of the physics (not of the code) |
| `independent_implementation` | a different algorithm or code path computing the same quantity |
| `literature` | a published value, with the citation in the code |
| `self_consistency` | an internal relation of one code path; both sides share the same bugs |
| `same_code_regression` | a pinned output of the code under test; detects change, not correctness |

Cross-check suites declare their component checks as `CheckRecord`s with this kind and the size of the
compared signal (`signal_scale`), and name the modules under test (`subject`) and the modules or
reference they are compared against (`against`, `reference`). `equipoise verify` prints a `Checks` column
(`declared`: no weak component; `mixed`: strong checks plus weak ones; `WEAK`: every component weak;
`undeclared`) and lists every weak component. `equipoise verify --graph` draws the verification map
(`docs/verification_map.html`) from these declarations. A check is weak if its tolerance exceeds 0.1 × the signal,
if its reference is `self_consistency` or `same_code_regression`, or if it carries a stated `weakness`.
Weak checks may stay as guards, but they are never presented as validation.

## 2. Tolerances follow from the signal or from an error bar

- State a tolerance relative to the signal (`|Δ| / |signal|`) or in units of an error bar, never as a bare
  number that happens to pass. If every compared quantity is smaller than the tolerance, the check is void.
- Stochastic methods (TPQ, Monte Carlo, METTS) are compared in units of their standard error. Use
  `verification.batch_zscore` with independent seeds when the method has no error bar of its own.
  Give such a `CheckRecord` the `error_bar` of the compared quantity: a z-test only resolves errors larger
  than `tolerance x error_bar`, and the check is reported as weak when that exceeds 10 % of the signal.
- When the reference is computed exactly (exact diagonalization and Lehmann sums over its spectrum, a sum
  over every state, an exact free-fermion solution), set `exact_reference` (a key of
  `verification.EXACT_REFERENCE_METHODS`). The map and the README tables show these references apart from
  approximate ones, because they introduce no approximation error on the reference side when evaluating the
  method under test at the specified model, system size, parameters, and observable.
- Write down where the tolerance comes from: a perturbative order (`2 J_weak / J_strong`), a statistical
  z-limit, a discretization error, or a measured residual plus a reason.

## 3. Expected values say where they come from

A numeric literal with four or more significant digits in a test assertion carries a provenance tag on
its line or in the comment lines just above it (CI rule V1):

| tag | use for |
| --- | --- |
| `# ref: <source>` | literature, analytic or independent-code value |
| `# analytic: <formula>` | closed form (better: write the formula in the assertion) |
| `# snapshot: <what>` | pinned output of this code (regression only) |
| `# calibrated: <what>` | an input was chosen to reproduce this value (input check, not a test) |
| `# tuned: <what>` | a threshold or parameter was chosen on this very case |
| `# definition: <what>` | the value holds by construction |

When a snapshot pins a physical quantity, also assert it against the physics with a justified tolerance
(for example the CFT slope `1/(2π²)` next to the pinned fit `0.05125`).

## 4. Audit raw output, before any clipping or renormalization

Sum rules, positivity, causality and detailed balance are evaluated on the raw result. If the code then
clips (`np.maximum(0, ·)`), projects (causal projection of `Σ`) or overwrites (`Re Σ = U/2`), report the
size of that correction separately (`*_raw_*`, `*_projection_applied`). A property enforced by
construction is not a check of that property.

## 5. Fitted or calibrated parameters are validated on held-out data

- A calibrated point reproduces its reference by construction: flag it (`calibrated_on`) and validate on
  the other points (`calibration_validation`).
- A fit with no residual degrees of freedom validates nothing. Report `residual_dof`, list unidentified
  parameters, and test on held-out data (`holdout_kmc_result`).

## 6. A check must be able to fail

Show a negative control: the check rejects an input that is known to be wrong, such as a perturbed
coupling, the wrong temperature, a dropped projection or a NaN. In tests use
`verification.assert_falsifiable(passes, good, bad)`. Recent examples:

- The parity-projected Kitaev energy vs ED, where the unprojected value must fail.
- The TPQ spectrum vs exact Lehmann. Over six seeds the exact spectrum at 1.5 × T gave z ≥ 3.7, against a
  limit of 3.5 (recorded in the suite).
- The continuation L1 error, compared with the L1 distance to a 20 %-wrong model.

## 7. Verdict code is NaN-safe

In `cross_check.py`, combine discrepancies with `verification.worst(...)`, never builtin `max`/`min`
(CI rule V2). Decide verdicts with `verification.within(value, tol)`, which rejects NaN and inf, rather
than with bare `<`/`<=` (CI rule V3). `CrossCheckItem` also fails any verdict whose discrepancy is not
finite or whose component checks fail.

## CI

```bash
python tools/check_verification_rules.py --diff-base origin/main   # lines added since main (CI mode)
python tools/check_verification_rules.py --all                     # report everything (legacy included)
```

The CI job checks only lines added by the push or pull request, so legacy expectations do not block work.
Untagged legacy values are listed by `--all`, and they are tagged as they are touched. A justified
exception is marked with a trailing `# verification: ok (<reason>)`.
