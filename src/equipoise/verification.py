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
from typing import Any, Callable, Dict, Iterable

import numpy as np

__all__ = [
    "REFERENCE_KINDS",
    "WEAK_TOLERANCE_RATIO",
    "CheckRecord",
    "assert_falsifiable",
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

#: Tolerance-to-signal ratio above which a check is reported as weak.
WEAK_TOLERANCE_RATIO = 0.1


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        arr = np.asarray(v, dtype=np.float64)
        if arr.size == 0:
            return -math.inf
        if not np.all(np.isfinite(arr)):
            return math.nan if np.any(np.isnan(arr)) else math.inf
        return float(np.max(arr))


def worst(*values: Any) -> Any:
    """
    Largest of the given discrepancies, propagating non-finite values: returns NaN if any value (or any
    element of an array argument) is NaN, `inf` if any is infinite, otherwise the largest value itself
    (type preserved for scalars). Accepts scalars, arrays, or a single iterable, like builtin `max`.
    Unlike `max`, the result never depends on where a NaN sits in the argument list.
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
        f = _as_float(v)
        if math.isnan(f):
            return math.nan
        if math.isinf(f) and f > 0:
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
    """`True` only if `value` is finite and `<= tol` (a NaN or inf discrepancy never passes)."""
    f = _as_float(value)
    return bool(math.isfinite(f) and f <= float(tol))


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

    def __post_init__(self) -> None:
        if self.reference_kind not in REFERENCE_KINDS:
            raise ValueError(f"reference_kind {self.reference_kind!r} not in {REFERENCE_KINDS}")

    @property
    def passed(self) -> bool:
        return within(self.measured, self.tolerance)

    @property
    def tolerance_to_signal(self) -> float | None:
        if self.signal_scale is None or not math.isfinite(float(self.signal_scale)) or float(self.signal_scale) <= 0.0:
            return None
        return float(self.tolerance) / float(self.signal_scale)

    @property
    def weak_reasons(self) -> list:
        out = []
        r = self.tolerance_to_signal
        if r is not None and r > WEAK_TOLERANCE_RATIO:
            out.append(f"tolerance is {r:.2g} x the signal")
        if self.reference_kind in ("self_consistency", "same_code_regression"):
            out.append(f"reference is {self.reference_kind.replace('_', ' ')}")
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
