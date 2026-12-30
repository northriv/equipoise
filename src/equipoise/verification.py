"""
Verification primitives: make every check falsifiable and say what it is compared against.

The 2026-12 audit found checks that could not fail or that compared a code with itself:
`max(0.0, nan) == 0.0` let NaN discrepancies pass, sum rules were verified after the data had been
clipped to satisfy them, a "KMS audit" evaluated an identity, a calibration was "validated" on the very
points it was fitted to, and test expectations were snapshots of the code's own output. This module
gives the cross-check suites and the tests a small vocabulary that rules these out:

- `worst(...)`: the maximum of discrepancies that PROPAGATES NaN/inf (builtin `max` drops a NaN unless
  it comes first), so a failed computation can never pass a tolerance.
- `within(value, tol)`: `True` only for a finite `value <= tol`.
- `CheckRecord`: one verdict with the kind of reference it was compared against
  (`REFERENCE_KINDS`) and the size of the compared signal, so a report can show the tolerance relative
  to the signal and flag checks that are weak by construction.
- `assert_falsifiable(...)`: a negative control. A check is only meaningful if it rejects an input that
  is known to be wrong; tests call this with a deliberately perturbed input.
- `batch_zscore(...)`: compares a stochastic estimate (independent batches) with a reference in units of
  its own standard error, so the tolerance of a sampling method follows from its error bar instead of
  being a number chosen to pass.

Rules the repository follows (see `docs/verification_policy.md`; `tools/check_verification_rules.py`
enforces the mechanical ones in CI):

1. A tolerance is stated relative to the signal or to an error bar, never as a bare number that happens
   to pass. `tolerance / signal_scale > 0.1` is reported as WEAK.
2. A reference is an analytic result, an independent implementation, or a cited literature value.
   A pinned value produced by the code under test is a regression snapshot and must be labelled as such.
3. Sum rules, positivity and detailed balance are audited on the RAW output, before any clipping or
   renormalization that would enforce them.
4. Fitted or calibrated parameters are validated on data that were not used in the fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Tuple

import numpy as np

__all__ = [
    "EXACT_REFERENCE_METHODS",
    "REFERENCE_KINDS",
    "WEAK_TOLERANCE_RATIO",
    "CheckRecord",
    "assert_falsifiable",
    "batch_zscore",
    "worst",
    "within",
]

#: Kinds of reference a check may be compared against, strongest first.
REFERENCE_KINDS = (
    "analytic",  # closed-form result or exact identity of the physics (not of the code)
    "independent_implementation",  # a different algorithm or code path computing the same quantity
    "literature",  # a published value with a citation
    "self_consistency",  # an internal relation of one code path (weak: both sides share the same bugs)
    "same_code_regression",  # a pinned output of the code under test (detects change, not correctness)
)

#: Exact methods a reference can be computed with (`CheckRecord.exact_reference`). The reference is then
#: exact up to rounding, not an approximation with its own error, so the check evaluates the discrepancy at the
#: tested model, system size, parameters, and observable without reference-side approximation error.
#: Shown separately on the verification map and in the README tables.
EXACT_REFERENCE_METHODS = {
    "ED": "exact diagonalization (full, symmetry-sector or converged Lanczos) and Lehmann sums over its spectrum",
    "exact_enumeration": "explicit sum over every state of the configuration space (exact partition function)",
    "free_fermion": "exact solution of a quadratic fermion / Majorana Hamiltonian (real space or Bloch)",
}

#: Tolerance-to-signal ratio above which a check is reported as weak.
WEAK_TOLERANCE_RATIO = 0.1


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        arr = np.asarray(v, dtype=np.float64)
        if arr.size == 0:
            return math.nan
        if not np.all(np.isfinite(arr)):
            return math.nan if np.any(np.isnan(arr)) else math.inf
        return float(np.max(arr))


def worst(*values: Any) -> Any:
    """
    Largest of the given discrepancies, propagating non-finite values: returns NaN if any value (or any
    element of an array argument) is NaN, `inf` if any is infinite (`+inf` or `-inf`), otherwise the
    largest value itself (type preserved for scalars). Accepts scalars, arrays, or a single iterable,
    like builtin `max`. Unlike `max`, the result never depends on where a NaN sits in the argument list.
    """
    items: Iterable[Any]
    if len(values) == 1 and not isinstance(values[0], (int, float, np.floating, np.integer, np.ndarray)):
        items = list(values[0])
    else:
        items = values
    best: Any = None
    best_f = -math.inf
    saw_inf = False
    for v in items:
        if isinstance(v, np.ndarray) and v.size == 0:
            continue
        if not isinstance(v, (int, float, np.floating, np.integer, np.ndarray)):
            arr_chk = np.asarray(v, dtype=np.float64)
            if arr_chk.size == 0:
                continue
        f = _as_float(v)
        if math.isnan(f):
            return math.nan
        if math.isinf(f):
            saw_inf = True
            continue
        if best is None or f > best_f:
            best, best_f = (v if np.ndim(v) == 0 else f), f
    if saw_inf:
        return math.inf
    if best is None:
        raise ValueError("worst() of an empty sequence")
    return best


def within(value: Any, tol: float) -> bool:
    """`True` only if `value` and `tol` are finite and `0 <= value <= tol` (a NaN, inf, or negative discrepancy never passes)."""
    f = _as_float(value)
    t = float(tol)
    return bool(math.isfinite(f) and math.isfinite(t) and 0.0 <= f <= t)


@dataclass(frozen=True)
class CheckRecord:
    """
    One verdict: `measured` discrepancy against `tolerance`, the kind of reference used, and the typical
    magnitude `signal_scale` of the compared quantity (so `tolerance / signal_scale` can be judged).
    """

    name: str
    measured: float
    tolerance: float
    reference_kind: str
    signal_scale: float | None = None
    note: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    #: A known limitation that makes this check weak even if its numbers look fine (shown as WEAK).
    weakness: str = ""
    #: `equipoise` modules whose output is being checked (for the verification map, `verification_map`).
    subject: Tuple[str, ...] = ()
    #: `equipoise` modules that compute the reference; empty for an analytic or literature reference.
    against: Tuple[str, ...] = ()
    #: Short name of the reference itself, e.g. "Fisher (1964)" or "Rau-Lee-Kee closed form".
    reference: str = ""
    #: For a check in units of an error bar (`measured` and `tolerance` are z-scores): the standard error
    #: of the compared quantity, in the units of `signal_scale`. `tolerance * error_bar / signal_scale` is
    #: then the smallest relative error the check can detect, and is judged like `tolerance / signal_scale`
    #: (a z-test with a large error bar passes almost anything).
    error_bar: float | None = None
    #: The exact method (a key of `EXACT_REFERENCE_METHODS`, e.g. "ED") that computes the reference, if any.
    exact_reference: str = ""

    def __post_init__(self) -> None:
        if self.reference_kind not in REFERENCE_KINDS:
            raise ValueError(f"reference_kind {self.reference_kind!r} not in {REFERENCE_KINDS}")
        if self.exact_reference:
            if self.exact_reference not in EXACT_REFERENCE_METHODS:
                raise ValueError(f"exact_reference {self.exact_reference!r} not in {tuple(EXACT_REFERENCE_METHODS)}")
            if self.reference_kind not in ("independent_implementation", "literature"):
                raise ValueError(f"{self.name}: exact_reference applies to an independent or literature reference")
        for name in tuple(self.subject) + tuple(self.against):
            if not str(name).isidentifier():
                raise ValueError(f"module name {name!r} in subject/against is not an identifier")
        if self.reference_kind == "independent_implementation" and self.subject and not self.against:
            raise ValueError(f"{self.name}: an independent-implementation check must name the module it is compared against")

    @property
    def passed(self) -> bool:
        return within(self.measured, self.tolerance)

    @property
    def tolerance_to_signal(self) -> float | None:
        """Smallest relative error the check can detect: `tolerance` (times `error_bar` for a z-test) over the signal."""
        if self.signal_scale is None or not math.isfinite(float(self.signal_scale)) or float(self.signal_scale) <= 0.0:
            return None
        if self.error_bar is not None:
            eb = float(self.error_bar)
            return float(self.tolerance) * eb / float(self.signal_scale) if math.isfinite(eb) else math.inf
        return float(self.tolerance) / float(self.signal_scale)

    @property
    def weak_reasons(self) -> list:
        out = []
        r = self.tolerance_to_signal
        if r is None:
            out.append("no signal_scale given")
        elif r > WEAK_TOLERANCE_RATIO:
            if self.error_bar is not None:
                out.append(f"z tolerance x error bar is {r:.2g} x the signal")
            else:
                out.append(f"tolerance is {r:.2g} x the signal")
        if self.reference_kind in ("self_consistency", "same_code_regression"):
            out.append(f"reference is {self.reference_kind.replace('_', ' ')}")
        if self.weakness:
            out.append(self.weakness)
        return out

    @property
    def is_weak(self) -> bool:
        return bool(self.weak_reasons)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "measured": self.measured,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "reference_kind": self.reference_kind,
            "signal_scale": self.signal_scale,
            "tolerance_to_signal": self.tolerance_to_signal,
            "weak": self.is_weak,
            "weak_reasons": self.weak_reasons,
            "note": self.note,
            "details": self.details,
            "weakness": self.weakness,
            "subject": list(self.subject),
            "against": list(self.against),
            "reference": self.reference,
            "error_bar": self.error_bar,
            "exact_reference": self.exact_reference,
        }


def assert_falsifiable(
    passes: Callable[[Any], bool],
    good_input: Any,
    bad_input: Any,
    *,
    what: str = "check",
) -> None:
    """
    Negative control for a check `passes(x) -> bool`: it must accept `good_input` and REJECT `bad_input`
    (an input known to be wrong, e.g. a perturbed coupling, a dropped term, a NaN). Raises
    `AssertionError` otherwise. A check that cannot reject a wrong input verifies nothing.
    """
    if not passes(good_input):
        raise AssertionError(f"{what}: rejects the correct input")
    if passes(bad_input):
        raise AssertionError(f"{what}: accepts a known-wrong input, so it cannot detect this error")


def _student_t_two_sided_log_p(t_abs: float, df: int) -> float:
    """
    Log of the two-sided tail probability `P(|T_df| >= t_abs) = I_x(df/2, 1/2)`, `x = df / (df + t^2)`, for
    `t_abs >= 0`, by the continued fraction of the incomplete beta function (modified Lentz). The fraction is
    taken for `I_x` when `x < (a + 1) / (a + b + 2)`, otherwise for the complement `1 - I_x` (then `t^2 < ~3`,
    the probability is of order one, and the subtraction loses no digits).
    """
    if t_abs <= 0.0:
        return 0.0
    a, b = 0.5 * float(df), 0.5
    r = (t_abs * t_abs) / float(df)
    x, y = 1.0 / (1.0 + r), r / (1.0 + r)
    log_x = -math.log1p(r)
    log_front = a * log_x + b * math.log(y) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)

    def _beta_cf(p: float, q: float, u: float) -> float:
        tiny = 1.0e-300
        c, d = 1.0, 1.0 - (p + q) * u / (p + 1.0)
        d = 1.0 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 1001):
            for num in (
                m * (q - m) * u / ((p + 2 * m - 1.0) * (p + 2 * m)),
                -(p + m) * (p + q + m) * u / ((p + 2 * m) * (p + 2 * m + 1.0)),
            ):
                d = 1.0 + num * d
                d = 1.0 / (d if abs(d) > tiny else tiny)
                c = 1.0 + num / c
                c = c if abs(c) > tiny else tiny
                h *= d * c
            if abs(d * c - 1.0) < 1.0e-15:
                return h
        raise ArithmeticError(f"incomplete beta continued fraction did not converge (t={t_abs}, df={df})")

    if x < (a + 1.0) / (a + b + 2.0):
        return min(0.0, log_front + math.log(_beta_cf(a, b, x) / a))
    return math.log1p(-math.exp(log_front) * _beta_cf(b, a, y) / b)


def _normal_two_sided_z_from_log_p(log_p: float) -> float:
    """
    Inverts `p = erfc(z / sqrt(2))` (`log_p = ln p <= 0`) to `z >= 0` across both moderate and extreme tails.
    """
    if not math.isfinite(log_p):
        return math.nan
    if log_p >= 0.0:
        return 0.0
    if log_p > -650.0:
        p = math.exp(log_p)
        if p >= 1.0:
            return 0.0
        # Initial guess from asymptotic / rational tail, refined by Halley steps on f(z) = erfc(z / sqrt(2)) - p
        if p > 0.5:
            z = math.sqrt(0.5 * math.pi) * (1.0 - p)
        else:
            u = -math.log(max(1.0e-300, math.sqrt(0.5 * math.pi) * p))
            z = math.sqrt(max(1.0e-12, 2.0 * u - math.log(max(1.0, 2.0 * u))))
        inv_s2 = 1.0 / math.sqrt(2.0)
        pdf_pref = math.sqrt(2.0 / math.pi)
        for _ in range(4):
            f = math.erfc(z * inv_s2) - p
            fp = -pdf_pref * math.exp(-0.5 * z * z)
            if abs(fp) <= 1.0e-300:
                break
            step = f / (fp - 0.5 * f * z)
            z = max(0.0, z - step)
            if abs(step) <= 1.0e-15 * max(1.0, z):
                break
        return z

    # Extreme tail (log_p <= -650): erfc(z / sqrt(2)) ~ sqrt(2/pi) * exp(-z^2/2) / z * (1 - 1/z^2 + 3/z^4)
    u = -log_p - 0.5 * math.log(0.5 * math.pi)
    z = math.sqrt(2.0 * u - math.log(2.0 * u))
    for _ in range(3):
        z2 = z * z
        asymp_corr = math.log1p(-1.0 / z2 + 3.0 / (z2 * z2)) if z2 > 16.0 else 0.0
        g = -0.5 * z2 - math.log(z) + 0.5 * math.log(2.0 / math.pi) + asymp_corr - log_p
        gp = -z - 1.0 / z
        z -= g / gp
    return z


def batch_zscore(batches: Any, reference: Any) -> Dict[str, float]:
    """
    Compares the mean of `B >= 6` statistically independent batch estimates (array `(B, ...)`, e.g. spectra
    from TPQ / Monte Carlo runs with different seeds) with a `reference` of the same shape, in units of the
    standard error of that mean.

    Refuses `B < 6` (`df < 5`), where the heavy Student-`t` tail makes raw `err / sem` unfit for a `3 sigma`
    `z`-test (e.g. `B = 2` exceeds `3` in `20.5%` of unbiased Gaussian draws).

    Returns `rel_l2_err = ||mean - ref|| / ||ref||`, `rel_l2_sem = sqrt(sum var / B) / ||ref||` (the L2 norm
    of the per-point standard error of the mean, with the unbiased batch variance), `z = rel_l2_err / rel_l2_sem`
    (so `z <= z_max` detects shifts above `z_max * sem`, matching `CheckRecord.tolerance_to_signal`), together
    with `student_t_two_sided_p = P(|T_{B-1}| >= z)` and `z_normal_equiv` (`P(|Z| >= z_normal_equiv) == P(|T_{B-1}| >= z)`).
    `z` is NaN if the batches have zero spread or anything is non-finite, so it can never pass silently.
    """
    arr = np.asarray(batches)
    ref = np.asarray(reference)
    if arr.ndim < 1 or arr.shape[0] < 6:
        raise ValueError(
            f"batch_zscore requires at least 6 independent batches (df >= 5) to estimate standard errors; "
            f"got {arr.shape[0] if arr.ndim >= 1 else 0}"
        )
    if arr.shape[1:] != ref.shape:
        raise ValueError(f"batch shape {arr.shape[1:]} does not match reference shape {ref.shape}")
    n_b = int(arr.shape[0])
    mean = np.mean(arr, axis=0)
    ref_norm = float(np.linalg.norm(ref))
    err = float(np.linalg.norm(mean - ref))
    var = np.sum(np.abs(arr - mean[None, ...]) ** 2, axis=0) / float(n_b - 1)
    sem = math.sqrt(float(np.sum(var)) / float(n_b))
    if not (math.isfinite(err) and math.isfinite(sem) and ref_norm > 0.0) or sem <= 0.0:
        return {
            "rel_l2_err": math.nan,
            "rel_l2_sem": math.nan,
            "z": math.nan,
            "z_normal_equiv": math.nan,
            "student_t_two_sided_p": math.nan,
            "n_batches": float(n_b),
        }
    z_raw = err / sem
    log_p = _student_t_two_sided_log_p(z_raw, n_b - 1)
    return {
        "rel_l2_err": err / ref_norm,
        "rel_l2_sem": sem / ref_norm,
        "z": z_raw,
        "z_normal_equiv": _normal_two_sided_z_from_log_p(log_p),
        "student_t_two_sided_p": math.exp(log_p) if log_p > -745.0 else 0.0,
        "n_batches": float(n_b),
    }
