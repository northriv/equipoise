#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Mechanical checks of the verification policy (docs/verification_policy.md).

The rules catch the patterns found in the 2026-12 verification audit that can be recognised from the
source text alone. They do not judge physics; they make every expected value and every verdict say what
it rests on, so that a reviewer can see it.

  V1  tests: a numeric literal with >= 4 significant digits inside an assertion needs a provenance tag
      on the same line or in the comment lines just above it:
          # ref: <source>        literature / analytic / independent code
          # analytic: <formula>  closed form
          # snapshot: <what>     pinned output of this code (regression only)
          # calibrated: <what>   an input chosen to reproduce this value (input check, not a test)
          # tuned: <what>        a threshold or parameter chosen on this very case
          # definition: <what>   holds by construction
  V2  src/equipoise/cross_check.py: no builtin max()/min() (they drop a NaN unless it comes first);
      use verification.worst() or numpy.
  V3  src/equipoise/cross_check.py: a `passed=` verdict compares with within(...), not with bare < / <=
      (one uniform NaN/inf-rejecting test: `inf <= inf` and `not (nan > tol)` are both True).

A line may opt out with a trailing `# verification: ok (<reason>)`.

Usage:
  python tools/check_verification_rules.py --diff-base origin/main   # only lines added since that ref
  python tools/check_verification_rules.py --all                     # every line (reports, exit 0)
  python tools/check_verification_rules.py --all --strict            # every line, non-zero exit
  python tools/check_verification_rules.py --paths a.py b.py         # explicit test/cross-check files (strict)
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

PROVENANCE_TAGS = ("ref:", "analytic:", "snapshot:", "calibrated:", "tuned:", "definition:")
OPT_OUT = "verification: ok"
ASSERT_RE = re.compile(
    r"\b(assert\w*|assert_allclose|assert_array_almost_equal|assert_almost_equal|assert_equal)\b|^\s*assert\b"
)
NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")
LOOKBACK_COMMENT_LINES = 4


@dataclass
class Violation:
    rule: str
    path: str
    line: int
    text: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} {self.message}\n    {self.text.strip()}"


def significant_digits(literal: str) -> int:
    """
    Significant digits of a decimal literal, ignoring trailing zeros (`0.05125` -> 4, `1.0e-12` -> 1,
    `100.0e-6` -> 1, `-7.14229636` -> 9): round numbers are usually inputs, not measured expectations.
    """
    s = literal.lstrip("+-").lower()
    mant = s.split("e")[0].replace(".", "")
    digits = mant.strip("0")
    return len(digits) if digits else 1


def _code_without_strings_and_comments(line: str) -> str:
    """The line with string literals and the comment blanked out in place (columns preserved)."""
    chars = list(line)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(line).readline):
            if tok.type in (tokenize.STRING, tokenize.COMMENT) and tok.start[0] == 1:
                end = tok.end[1] if tok.end[0] == 1 else len(chars)
                for c in range(tok.start[1], min(end, len(chars))):
                    chars[c] = " "
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.sub(r"#.*$", "", re.sub(r"(\"[^\"]*\"|'[^']*')", "", line))
    return "".join(chars)


def _has_provenance(lines: List[str], idx: int) -> bool:
    """Tag on line `idx` itself or on the comment-only lines directly above it (0-based index)."""
    if any(t in lines[idx] for t in PROVENANCE_TAGS) or OPT_OUT in lines[idx]:
        return True
    j = idx - 1
    seen = 0
    while j >= 0 and seen < LOOKBACK_COMMENT_LINES:
        stripped = lines[j].strip()
        if not stripped.startswith("#"):
            # allow the tag on a preceding line of the same (multi-line) assertion call
            if stripped.endswith(("(", ",")) and any(t in lines[j] for t in PROVENANCE_TAGS):
                return True
            break
        if any(t in stripped for t in PROVENANCE_TAGS):
            return True
        j -= 1
        seen += 1
    return False


def _assertion_context(lines: List[str], idx: int) -> bool:
    """True if line `idx` is part of an assertion statement (the call may start a few lines above)."""
    for k in range(idx, max(-1, idx - 6), -1):
        code = _code_without_strings_and_comments(lines[k])
        if ASSERT_RE.search(code):
            return True
        if k < idx and not lines[k].rstrip().endswith(("(", ",", "[", "+", "-", "*", "/")):
            return False
    return False


def check_test_line(path: str, lines: List[str], idx: int) -> Optional[Violation]:
    line = lines[idx]
    if OPT_OUT in line or not _assertion_context(lines, idx):
        return None
    code = _code_without_strings_and_comments(line)
    long_literals = [m.group(0) for m in NUMBER_RE.finditer(code) if significant_digits(m.group(0)) >= 4]
    if not long_literals or _has_provenance(lines, idx):
        return None
    return Violation(
        "V1",
        path,
        idx + 1,
        line,
        f"expected value(s) {', '.join(long_literals)} without provenance tag "
        "(# ref: / # analytic: / # snapshot: / # calibrated: / # tuned: / # definition:)",
    )


BUILTIN_MINMAX_RE = re.compile(r"(?<![\w.])(max|min)\s*\(")
PASSED_RE = re.compile(r"\bpassed\s*=")
COMPARE_RE = re.compile(r"(?<![<>=!])(<=|>=|<|>)(?![<>=])")


def check_cross_check_ast(path: str, lines: List[str], only_lines: Optional[Set[int]] = None) -> List[Violation]:
    """
    AST-level V2/V3 verifier for `cross_check.py`:
      - V2: catches builtin `max(...)` / `min(...)` even across line breaks (e.g. `max\\n(...)`).
      - V3: catches `<`, `<=`, `>`, `>=` inside any `passed=` keyword expression, including multi-line
            expressions, expressions that mix `within(...)` with a bare comparison, and boolean helper
            variables (`ok = ...; CrossCheckItem(..., passed=ok)`).
    """
    src = "\n".join(lines)
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError:
        out_fb: List[Violation] = []
        for idx in range(len(lines)):
            if only_lines is None or (idx + 1) in only_lines:
                out_fb.extend(check_cross_check_line(path, lines, idx))
        return out_fb

    seen: Set[Tuple[str, int]] = set()
    out: List[Violation] = []

    def _emit(rule: str, lineno: int, msg: str) -> None:
        if lineno < 1 or lineno > len(lines):
            return
        if OPT_OUT in lines[lineno - 1]:
            return
        if only_lines is not None and lineno not in only_lines:
            return
        key = (rule, lineno)
        if key not in seen:
            seen.add(key)
            out.append(Violation(rule, path, lineno, lines[lineno - 1], msg))

    # V2: builtin max/min anywhere in cross_check.py
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min"):
            _emit("V2", node.lineno, "builtin max()/min() drops NaN; use worst() or numpy")

    # V3: inspect passed= keyword arguments and any local boolean helper assignments they reference
    def _scan_verdict_expr(expr: ast.AST, assigns: Dict[str, List[ast.AST]], visited_vars: Set[str], fallback_line: int) -> None:
        if isinstance(expr, ast.Call):
            fn = expr.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name == "within":
                # Arguments inside within(value, tol) are already guarded by within()
                return
            for arg in expr.args:
                _scan_verdict_expr(arg, assigns, visited_vars, fallback_line)
            for kw_sub in expr.keywords:
                _scan_verdict_expr(kw_sub.value, assigns, visited_vars, fallback_line)
            return
        if isinstance(expr, ast.Compare):
            if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in expr.ops):
                ln = getattr(expr, "lineno", fallback_line)
                if only_lines is not None and ln not in only_lines and fallback_line in only_lines:
                    ln = fallback_line
                _emit("V3", ln, "verdict uses a bare comparison; use within(value, tol)")
            return
        if isinstance(expr, ast.Name):
            if expr.id in assigns and expr.id not in visited_vars:
                visited_vars.add(expr.id)
                for val in assigns[expr.id]:
                    _scan_verdict_expr(val, assigns, visited_vars, fallback_line)
            return
        if isinstance(expr, ast.comprehension):  # `for x in xs if x > 0` selects items, it does not judge them
            return
        for child in ast.iter_child_nodes(expr):
            _scan_verdict_expr(child, assigns, visited_vars, fallback_line)

    scopes: List[ast.AST] = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for scope in scopes:
        body = getattr(scope, "body", [])
        assigns: Dict[str, List[ast.AST]] = {}  # every value a name gets in this scope, in source order

        def _bind(target: ast.AST, value: ast.AST) -> None:
            if isinstance(target, ast.Name):
                assigns.setdefault(target.id, []).append(value)
            elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
                for t_el, v_el in zip(target.elts, value.elts):
                    _bind(t_el, v_el)

        for stmt in body:
            for sub_st in ast.walk(stmt):
                if isinstance(sub_st, ast.Assign):
                    for tgt in sub_st.targets:
                        _bind(tgt, sub_st.value)
                elif isinstance(sub_st, (ast.AnnAssign, ast.AugAssign)) and sub_st.value is not None:
                    _bind(sub_st.target, sub_st.value)
        # Only inspect calls directly belonging to this function/module scope (avoid duplicate walks in nested defs)
        nested_defs = {n for n in ast.walk(scope) if n is not scope and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        nested_nodes = {sub for nd in nested_defs for sub in ast.walk(nd)}
        for node in ast.walk(scope):
            if node in nested_nodes:
                continue
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "passed":
                        _scan_verdict_expr(kw.value, assigns, set(), kw.lineno)

    out.sort(key=lambda v: (v.line, v.rule))
    return out
def check_cross_check_line(path: str, lines: List[str], idx: int) -> List[Violation]:
    line = lines[idx]
    if OPT_OUT in line:
        return []
    code = _code_without_strings_and_comments(line)
    out: List[Violation] = []
    if BUILTIN_MINMAX_RE.search(code):
        out.append(Violation("V2", path, idx + 1, line, "builtin max()/min() drops NaN; use worst() or numpy"))
    if PASSED_RE.search(code) and COMPARE_RE.search(code.split("passed", 1)[1]) and "within(" not in code:
        out.append(Violation("V3", path, idx + 1, line, "verdict uses a bare comparison; use within(value, tol)"))
    return out


def _is_test_file(rel: str) -> bool:
    return (rel.startswith("tests/") and rel.endswith(".py")) or rel == "cpp/test_cpp.py"


def _is_cross_check(rel: str) -> bool:
    return rel == "src/equipoise/cross_check.py"


def check_file(rel: str, only_lines: Optional[Set[int]] = None) -> List[Violation]:
    path = ROOT / rel
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if _is_cross_check(rel):
        return check_cross_check_ast(rel, lines, only_lines)
    out: List[Violation] = []
    for idx in range(len(lines)):
        if only_lines is not None and (idx + 1) not in only_lines:
            continue
        if _is_test_file(rel):
            v = check_test_line(rel, lines, idx)
            if v is not None:
                out.append(v)
    return out


def added_lines_since(base: str) -> Dict[str, Set[int]]:
    """{relative path: set of 1-based line numbers added or changed in the working tree since `base`}."""
    diff = subprocess.run(
        ["git", "diff", "-U0", "--no-color", base, "--", "tests", "cpp/test_cpp.py", "src/equipoise/cross_check.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    out: Dict[str, Set[int]] = {}
    cur: Optional[str] = None
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            p = ln[4:].strip()
            cur = p[2:] if p.startswith("b/") else None
            if cur is not None:
                out.setdefault(cur, set())
        elif ln.startswith("@@") and cur is not None:
            m = re.search(r"\+(\d+)(?:,(\d+))?", ln)
            if m:
                start, count = int(m.group(1)), int(m.group(2) or "1")
                out[cur].update(range(start, start + count))
    return out


def all_files() -> Iterable[str]:
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        yield str(p.relative_to(ROOT))
    yield "cpp/test_cpp.py"
    yield "src/equipoise/cross_check.py"


def check_explicit_path(raw_path: str) -> List[Violation]:
    """Checks an explicit file path (inside or outside `ROOT`) using V1 or V2/V3 rules."""
    p = Path(raw_path)
    if not p.is_file():
        alt = ROOT / raw_path
        if alt.is_file():
            p = alt
        else:
            raise FileNotFoundError(f"Path not found: {raw_path}")
    resolved = p.resolve()
    try:
        label = str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        label = str(raw_path)
    lines = p.read_text(encoding="utf-8").splitlines()
    is_cc = resolved == (ROOT / "src/equipoise/cross_check.py").resolve() or p.name == "cross_check.py"
    if is_cc:
        return check_cross_check_ast(label, lines)
    out: List[Violation] = []
    for idx in range(len(lines)):
        v = check_test_line(label, lines, idx)
        if v is not None:
            out.append(v)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--diff-base", help="git ref; check only lines added since it (CI mode, non-zero exit on violation)")
    g.add_argument("--all", action="store_true", help="check every line (report; exit 0 unless --strict)")
    g.add_argument(
        "--paths",
        nargs="+",
        metavar="PATH",
        help="check explicit test or cross_check file path(s) (non-zero exit on missing path or violation)",
    )
    ap.add_argument("--strict", action="store_true", help="with --all: exit non-zero on any violation")
    args = ap.parse_args(argv)

    violations: List[Violation] = []
    if args.diff_base:
        for rel, nums in sorted(added_lines_since(args.diff_base).items()):
            if _is_test_file(rel) or _is_cross_check(rel):
                violations.extend(check_file(rel, nums))
    elif args.paths:
        for raw_p in args.paths:
            try:
                violations.extend(check_explicit_path(raw_p))
            except FileNotFoundError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
    else:
        for rel in all_files():
            violations.extend(check_file(rel))

    for v in violations:
        print(v.format())
    n = len(violations)
    print(f"verification rules: {n} violation(s)" + ("" if n else " - OK"))
    if n and (args.diff_base or args.strict or args.paths):
        print("See docs/verification_policy.md. Tag the provenance of expected values, use worst()/within() in verdicts.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
