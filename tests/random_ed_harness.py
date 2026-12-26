# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Shared harness of the randomized solver tests (`tests/test_random_ed_*.py`): every solver against the independent
exact diagonalization of `tests/exact_reference.py` on small random models.

How a suite works
- A generator draws a random model per case, so a fix has to hold for sizes, values and boundaries nobody chose.
- Every solver route is run on it and each quantity is entered in a `Ledger` with the exact value.
- A route may refuse a model with an explicit error (`refusal_types`). Refusals are counted, and every route must
  still reach a minimum number of real comparisons, so refusing everything cannot pass.
- Any other exception, a non-finite value and a wrong value are failures. The message holds a replay command.

Known defects
- A mismatch that an audit has already reported is declared in the suite as a `KnownDefect` with its audit ID and
  the narrowest condition that describes it. It is printed in every run and shows up as an expected failure.
- When a declared defect no longer reproduces, the suite FAILS and asks to delete the entry, so the list only shrinks.
  Entries with `always=False` (they depend on the random start or the platform) are exempt; check those in strict mode.
- `EQUIPOISE_RANDOM_ED_STRICT=1` ignores the list: every defect is a failure. A fix is complete when this passes.

Environment
- `EQUIPOISE_RANDOM_ED_SEED`: base seed (default `DEFAULT_SEED`). Use other seeds to check a fix on unseen models.
- `EQUIPOISE_RANDOM_ED_CASES`: multiplies the number of cases per generator (default 1).
- `EQUIPOISE_RANDOM_ED_ONLY`: `generator:index` runs one case only (the replay command sets it).
"""

from __future__ import annotations

import fnmatch
import importlib.util
import linecache
import os
import sys
import unittest
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

DEFAULT_SEED = 20261225
BASE_SEED = int(os.environ.get("EQUIPOISE_RANDOM_ED_SEED", DEFAULT_SEED))
CASE_FACTOR = max(1, int(os.environ.get("EQUIPOISE_RANDOM_ED_CASES", "1")))
STRICT = os.environ.get("EQUIPOISE_RANDOM_ED_STRICT", "0") not in ("", "0")
ONLY = os.environ.get("EQUIPOISE_RANDOM_ED_ONLY", "")

import equipoise  # noqa: E402, F401  (it adds an in-tree `cpp/` to the path: look for the extension only after that)

_CPP_SPEC = importlib.util.find_spec("equipoise_cpp")
HAS_CPP = _CPP_SPEC is not None
#: `use_cpp` values worth running: both backends when the extension is importable, else pure Python only.
BACKENDS: Tuple[bool, ...] = (True, False) if HAS_CPP else (False,)


def _warn_about_stale_extension() -> None:
    """A local extension built before the last change of `cpp/` tests old code; CI always builds a new one."""
    if _CPP_SPEC is None or not _CPP_SPEC.origin:
        return
    folder = os.path.dirname(_CPP_SPEC.origin)
    sources = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith((".hpp", ".cpp"))]
    if sources and os.path.getmtime(_CPP_SPEC.origin) < max(map(os.path.getmtime, sources)):
        print(f"WARNING: {_CPP_SPEC.origin} is older than its sources; rebuild it first", file=sys.stderr)


_warn_about_stale_extension()


def backend_name(use_cpp: bool) -> str:
    return "cpp" if use_cpp else "py"


@dataclass(frozen=True)
class Case:
    """One random model. `params` is what the generator drew; `features` are tags used by `KnownDefect.when`."""

    generator: str
    index: int
    params: Mapping[str, Any]
    features: frozenset = frozenset()

    def __str__(self) -> str:
        shown = ", ".join(f"{k}={_short(v)}" for k, v in self.params.items())
        return f"{self.generator}:{self.index} ({shown})"

    def tagged(self, *tags: str) -> "Case":
        """The same case with more features, for conditions that only the exact solution can tell."""
        return Case(self.generator, self.index, self.params, self.features | frozenset(tags))


def _short(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    if isinstance(v, (tuple, list, np.ndarray)):
        return "(" + ", ".join(_short(u) for u in list(v)[:12]) + (", ..." if len(v) > 12 else "") + ")"
    return str(v)


def draw_cases(
    generator: str, count: int, draw: Callable[[np.random.Generator, int], Tuple[Mapping[str, Any], Sequence[str]]]
) -> Iterator[Case]:
    """
    Yields `count * EQUIPOISE_RANDOM_ED_CASES` cases. Each has its own random stream, so a case does not change when
    the number of cases or the order of the generators does.
    """
    only, _, one = ONLY.rpartition(":")
    for index in ([int(one)] if only == generator else []) if ONLY else range(count * CASE_FACTOR):
        rng = np.random.default_rng([BASE_SEED, zlib.crc32(generator.encode()), index])
        params, features = draw(rng, index)
        yield Case(generator, index, dict(params), frozenset(features))


@dataclass(frozen=True)
class KnownDefect:
    """
    A defect that is already reported. `route` and `quantity` are `fnmatch` patterns and `when(case)` states the
    condition under which the wrong result appears. Keep all three as narrow as the report allows: a broad entry
    would hide new errors.
    """

    id: str
    route: str
    quantity: str
    when: Callable[[Case], bool]
    note: str
    #: False for a defect that depends on the random start or on the platform: it need not show up in every run.
    always: bool = True

    def covers(self, case: Case, route: str, quantity: str) -> bool:
        return (
            fnmatch.fnmatchcase(route, self.route)
            and fnmatch.fnmatchcase(quantity, self.quantity)
            and bool(self.when(case))
        )


def _raised_on_purpose(exc: BaseException) -> bool:
    """
    True if the package itself refused: the innermost frame is a `raise` statement in `equipoise`. A `ValueError` from
    inside NumPy (shape mismatch, NaN in `eigh`) or from the C++ extension (internal array checks) is a crash: the
    Python layer accepted the model. List deliberate C++ messages in `Ledger.cpp_refusals`.
    """
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is None:
        return False
    filename = tb.tb_frame.f_code.co_filename
    line = linecache.getline(filename, tb.tb_lineno).strip()
    return os.path.basename(os.path.dirname(filename)) == "equipoise" and line.startswith("raise")


@dataclass
class Ledger:
    """Collects the comparisons of one suite. Nothing is judged until `Suite` reads it."""

    suite: str
    known: Sequence[KnownDefect] = ()
    refusal_types: Tuple[type, ...] = (ValueError, NotImplementedError)
    cpp_refusals: Sequence[str] = ()  # fnmatch patterns of deliberate refusal messages of the C++ extension
    compared: Counter = field(default_factory=Counter)  # (route, quantity) -> number of comparisons
    refused: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    failures: Dict[Tuple[str, int], List[str]] = field(default_factory=lambda: defaultdict(list))
    cases: Dict[Tuple[str, int], Case] = field(default_factory=dict)
    known_hits: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    known_tried: Counter = field(default_factory=Counter)

    def _record(self, case: Case, route: str, quantity: str, ok: bool, message: str) -> None:
        entries = [d for d in self.known if d.covers(case, route, quantity)]
        for d in entries:
            self.known_tried[d.id] += 1
        if ok:
            return
        text = f"[{route}] {quantity}: {message}"
        if entries and not STRICT:
            for d in entries:
                self.known_hits[d.id].append(f"{text}  in {case.generator}:{case.index}")
        else:
            self.failures[(case.generator, case.index)].append(text)
            self.cases[(case.generator, case.index)] = case

    def report(self, max_cases: int = 15, max_lines: int = 12) -> str:
        """Failures grouped by model, each group with the command that replays it."""
        out = [f"{sum(map(len, self.failures.values()))} result(s) of {len(self.failures)} random model(s) are wrong"]
        for key, lines in list(self.failures.items())[:max_cases]:
            case = self.cases[key]
            out.append(f"{case}")
            out += [f"    {line}" for line in lines[:max_lines]]
            if len(lines) > max_lines:
                out.append(f"    ... and {len(lines) - max_lines} more")
            out.append(
                f"    replay: EQUIPOISE_RANDOM_ED_SEED={BASE_SEED} EQUIPOISE_RANDOM_ED_ONLY={case.generator}:"
                f"{case.index} python -m unittest tests.{self.suite}"
            )
        if len(self.failures) > max_cases:
            rest = [f"{generator}:{index}" for generator, index in list(self.failures)[max_cases:]]
            out.append(f"... and {len(rest)} more models: {', '.join(rest)}")
        return "\n".join(out)

    def compare(self, case: Case, route: str, quantity: str, got: Any, want: Any, tol: float) -> bool:
        """
        Requires `max |got - want| <= tol` (absolute; derive `tol` from the signal, for example `1e-7 * |E|`, or from
        an error bar). Shapes must agree and every value must be finite.
        """
        self.compared[(route, quantity)] += 1
        try:
            g, w = np.asarray(got, dtype=complex), np.asarray(want, dtype=complex)
        except (TypeError, ValueError):
            self._record(case, route, quantity, False, f"no numeric value ({got!r:.80})")
            return False
        if g.shape != w.shape:
            self._record(case, route, quantity, False, f"shape {g.shape}, exact {w.shape}")
            return False
        diff = np.abs(g - w)
        worst = float(diff.max()) if diff.size else 0.0
        ok = bool(np.all(np.isfinite(g)) and np.isfinite(worst) and worst <= tol)
        if ok:
            self._record(case, route, quantity, True, "")
            return True
        k = int(np.argmax(np.where(np.isfinite(diff), diff, np.inf))) if diff.size else 0
        where = "" if diff.size == 1 else f" at {np.unravel_index(k, diff.shape)}"
        gk, wk = (complex(a.ravel()[k]) for a in (g, w))
        if abs(gk.imag) + abs(wk.imag) == 0.0:
            gk, wk = gk.real, wk.real  # type: ignore[assignment]
        self._record(case, route, quantity, False, f"got {gk:.9g}, exact {wk:.9g}{where} (tolerance {tol:.1e})")
        return False

    def run(self, case: Case, route: str, call: Callable[[], Any]) -> Any:
        """Runs a solver. Returns its result, or `None` after recording a refusal or a crash."""
        try:
            return call()
        except Exception as exc:  # noqa: BLE001  (an exception that is no refusal is a finding)
            refusal = _raised_on_purpose(exc) or any(fnmatch.fnmatchcase(str(exc), m) for m in self.cpp_refusals)
            if isinstance(exc, self.refusal_types) and refusal:
                self.refused[route].append(f"{case.generator}:{case.index} {type(exc).__name__}: {str(exc)[:160]}")
            else:
                self._record(case, route, "no crash", False, f"{type(exc).__name__}: {str(exc)[:200]}")
        return None

    def count(self, route: str) -> int:
        return sum(n for (r, _), n in self.compared.items() if fnmatch.fnmatchcase(r, route))


class Suite(unittest.TestCase):
    """
    Base class. A suite sets `ledger` in `setUpClass` (after running its cases) and `minimum` (route pattern ->
    smallest number of comparisons at the default seed). It inherits the verdicts below.
    """

    ledger: Ledger
    minimum: Mapping[str, int] = {}

    @classmethod
    def setUpClass(cls) -> None:
        if cls is Suite:
            raise unittest.SkipTest("base class")

    def test_every_route_matches_exact_diagonalization(self) -> None:
        if self.ledger.failures:
            self.fail(self.ledger.report())

    def test_every_route_was_really_compared(self) -> None:
        if ONLY:
            self.skipTest("replay of one case")
        for route, least in self.minimum.items():
            eff_least = (
                least
                if BASE_SEED == DEFAULT_SEED
                else (max(1, int(0.65 * least)) if least > 0 else 0)
            )
            with self.subTest(route=route):
                refused = [m for r, ms in self.ledger.refused.items() if fnmatch.fnmatchcase(r, route) for m in ms]
                self.assertGreaterEqual(
                    self.ledger.count(route),
                    eff_least,
                    f"{route}: too few comparisons; refusals: {refused[:5]}",
                )

    def test_known_defects_still_reproduce(self) -> None:
        if ONLY or BASE_SEED != DEFAULT_SEED or STRICT:
            self.skipTest("only meaningful for the full default run")
        for d in self.ledger.known:
            if not d.always or (not HAS_CPP and "cpp" in d.route):
                continue
            with self.subTest(defect=d.id):
                hits = len(self.ledger.known_hits.get(d.id, ()))
                self.assertGreater(
                    hits,
                    0,
                    f"{d.id} no longer reproduces ({self.ledger.known_tried[d.id]} comparisons tried): delete its "
                    f"KnownDefect entry so that the test guards the fix. Entry: {d.note}",
                )

    def test_no_known_defects(self) -> None:
        """Expected failure as long as declared defects remain; the report names each one."""
        hits = self.ledger.known_hits
        if not hits:
            return
        lines = [f"{self.ledger.suite}: {len(hits)} known defect(s) still give wrong results"]
        for d in self.ledger.known:
            if d.id in hits:
                lines.append(f"  {d.id} ({len(hits[d.id])}x): {d.note}\n    e.g. {hits[d.id][0]}")
        print("\n".join(lines), file=sys.stderr)
        raise _KnownDefectsRemain("\n".join(lines))

    def run(self, result: unittest.TestResult | None = None) -> unittest.TestResult | None:
        # `test_no_known_defects` is an expected failure exactly when declared defects were hit, so unittest reports
        # "expected failures=1" instead of hiding them or turning the run red.
        if self._testMethodName == "test_no_known_defects" and type(self).ledger.known_hits:
            method = type(self).test_no_known_defects

            def expected() -> None:
                method(self)

            expected.__unittest_expecting_failure__ = True  # type: ignore[attr-defined]
            setattr(self, "test_no_known_defects", expected)
        return super().run(result)


class _KnownDefectsRemain(AssertionError):
    pass


def rejects(tol: float, right: Any, wrong: Any) -> bool:
    """Negative control: would the tolerance reject the exact answer of a deliberately wrong model?"""
    return bool(np.max(np.abs(np.asarray(right) - np.asarray(wrong))) > 10.0 * tol)
