# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for `tools/check_verification_rules.py` (the mechanical part of docs/verification_policy.md),
including negative controls: every rule must flag the pattern it exists for and accept the fixed form.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

_TOOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "check_verification_rules.py"
_spec = importlib.util.spec_from_file_location("check_verification_rules", _TOOL)
assert _spec is not None and _spec.loader is not None
lint = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = lint  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(lint)


def _test_hits(src: str):
    lines = src.splitlines()
    return [v for i in range(len(lines)) if (v := lint.check_test_line("tests/x.py", lines, i)) is not None]


def _cc_hits(src: str):
    lines = src.splitlines()
    return [v for i in range(len(lines)) for v in lint.check_cross_check_line("src/equipoise/cross_check.py", lines, i)]


class TestVerificationRulesLint(unittest.TestCase):
    def test_significant_digits(self) -> None:
        self.assertEqual(lint.significant_digits("0.05125"), 4)
        self.assertEqual(lint.significant_digits("-7.14229636"), 9)
        self.assertEqual(lint.significant_digits("1.0e-12"), 1)
        self.assertEqual(lint.significant_digits("3e-4"), 1)
        self.assertEqual(lint.significant_digits("100.0e-6"), 1)
        self.assertEqual(lint.significant_digits("2.5e-3"), 2)

    def test_v1_untagged_expected_value_is_flagged_and_tags_accept_it(self) -> None:
        bad = '        self.assertAlmostEqual(res["slope"], 0.05125, delta=3e-4)\n'
        self.assertEqual([v.rule for v in _test_hits(bad)], ["V1"])
        for tag in ("# ref: Hutchings Table VI", "# snapshot: L=16 fit", "# calibrated: input", "# analytic: 1/(2 pi^2)"):
            self.assertEqual(_test_hits(bad.rstrip("\n") + "  " + tag + "\n"), [], msg=tag)
            self.assertEqual(_test_hits("        " + tag + "\n" + bad), [], msg=tag)
        # round tolerances and short values are not expected values
        self.assertEqual(_test_hits("        self.assertLess(err, 2.5e-3)\n"), [])
        self.assertEqual(_test_hits("        self.assertAlmostEqual(x, 0.375, places=12)\n"), [])
        # digits inside strings / messages do not count; non-assertion lines are ignored
        self.assertEqual(_test_hits('        self.assertTrue(ok, msg="got 0.051254")\n'), [])
        self.assertEqual(_test_hits("        j = 0.4210\n"), [])
        # continuation line of a multi-line assertion is checked
        multi = "        np.testing.assert_allclose(\n            got,\n            -1.0338482623,\n        )\n"
        self.assertEqual([v.line for v in _test_hits(multi)], [3])

    def test_v2_builtin_max_min_in_cross_check(self) -> None:
        self.assertEqual([v.rule for v in _cc_hits("    disc = max(err_a, err_b)\n")], ["V2"])
        self.assertEqual(_cc_hits("    disc = worst(err_a, err_b)\n"), [])
        self.assertEqual(_cc_hits("    s = float(np.max(np.abs(a)))\n"), [])
        self.assertEqual(_cc_hits("    n = max(1, k)  # verification: ok (integer count)\n"), [])

    def test_v3_bare_comparison_in_verdict(self) -> None:
        self.assertEqual([v.rule for v in _cc_hits("        passed=(disc <= tol),\n")], ["V3"])
        self.assertEqual(_cc_hits("        passed=within(disc, tol),\n"), [])
        self.assertEqual(_cc_hits("        passed=bool(ok and within(disc, tol)),\n"), [])

    def test_repository_cross_check_module_is_clean(self) -> None:
        self.assertEqual(lint.check_file("src/equipoise/cross_check.py"), [])

    def test_paths_mode_checks_external_files_and_flags_violations(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bad_file = tmp / "test_external_bad.py"
            bad_file.write_text(
                "def test_x():\n    assert abs(val - 0.05125) < 1e-4\n",
                encoding="utf-8",
            )
            good_file = tmp / "test_external_good.py"
            good_file.write_text(
                "def test_x():\n    # analytic: 1/(2 pi^2)\n    assert abs(val - 0.05125) < 1e-4\n",
                encoding="utf-8",
            )
            missing_file = tmp / "does_not_exist.py"

            self.assertEqual(lint.main(["--paths", str(bad_file)]), 1)
            self.assertEqual(lint.main(["--paths", str(good_file)]), 0)
            self.assertEqual(lint.main(["--paths", str(missing_file)]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
