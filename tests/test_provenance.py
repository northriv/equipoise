# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Tests for `equipoise.provenance` (software version / commit record and symmetry-reduction audit)."""

from __future__ import annotations

import json
import re
import unittest

import equipoise as eq


class TestProvenance(unittest.TestCase):
    def test_software_provenance_is_json_ready_and_matches_package_version(self) -> None:
        prov = eq.software_provenance()
        json.dumps(prov)
        self.assertEqual(prov["equipoise_version"], eq.__version__)
        self.assertRegex(prov["timestamp_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        if prov["git_commit"] is not None:
            self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", prov["git_commit"]))
            self.assertIsInstance(prov["git_dirty"], bool)

    def test_symmetry_reduction_audit_names_the_reduction_and_reports_residuals(self) -> None:
        sp = eq.SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", Jx=1.0, Jy=1.0, Jz=1.3,
            Dm=(0.0, 0.0, 0.35),
        )
        audit = eq.symmetry_reduction_audit(sp, temperatures_K=(2.0, 20.0))
        json.dumps(audit)
        red = audit["reduction"]
        self.assertEqual(red["continuous_spin_symmetry"], "U(1)")
        self.assertEqual(red["translation_group_order"], 6)
        self.assertTrue(red["dimension_sum_verified"])
        self.assertTrue(any("U(1)" in s for s in red["symmetries_used"]))
        self.assertTrue(any("translations" in s for s in red["symmetries_used"]))
        cmp_ = audit["comparison"]
        self.assertTrue(cmp_["performed"])
        self.assertTrue(cmp_["all_exact_within_rounding"])
        self.assertLess(cmp_["spectral_residual_meV"], 1.0e-10)
        self.assertTrue(cmp_["dynamics_compared"])
        # The reduced Hamiltonian is listed block by block; block dimensions times degeneracies fill the space
        self.assertFalse(audit["blocks_truncated"])
        self.assertEqual(sum(b["dim"] * b["degeneracy"] for b in audit["blocks"]), 2 ** 6)
        one_dim = [b for b in audit["blocks"] if b["dim"] == 1]
        self.assertTrue(one_dim)
        self.assertAlmostEqual(one_dim[0]["matrix_meV"][0][0], one_dim[0]["eigenvalues_meV"][0], places=12)
        self.assertIn("N = 6", audit["scope_statement"])
        self.assertEqual(audit["software"]["equipoise_version"], eq.__version__)

    def test_audit_does_not_claim_agreement_without_a_reference_run(self) -> None:
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0)
        audit = eq.symmetry_reduction_audit(sp, max_unreduced_hilbert_dim=32)
        self.assertFalse(audit["comparison"]["performed"])
        self.assertIn("exceeds", audit["comparison"]["reason"])
        self.assertIn("no numerical agreement", audit["scope_statement"])
        self.assertEqual(audit["reduction"]["continuous_spin_symmetry"], "SU(2)")


if __name__ == "__main__":
    unittest.main()
