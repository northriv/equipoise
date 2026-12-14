"""
Regression tests for defects found by the 2026-12 verification audit. Each test compares against an
independent reference (character tables, exact diagonalization) and would have failed before the fix.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.defect_screening import _build_point_group_table, _decompose_character
from equipoise.thermo_dynamics import _broadened_kms_residual, exact_lehmann_dynamical_spin_correlations
from equipoise.verification import assert_falsifiable, within, worst


def _vector_parts(pg_name: str) -> dict:
    pg = _build_point_group_table(pg_name)
    out = {}
    for lbl, fn in (
        ("z", lambda g: g[2, 2]),
        ("xy", lambda g: g[0, 0] + g[1, 1]),
        ("Rz", lambda g: np.linalg.det(g) * g[2, 2]),
        ("Rxy", lambda g: np.linalg.det(g) * (g[0, 0] + g[1, 1])),
    ):
        out[lbl] = _decompose_character(pg, np.array([fn(g) for g in pg.elements_o3]))
    return out


class TestPointGroupCharacterTables(unittest.TestCase):
    def test_mulliken_labels_of_vector_and_axial_vector(self) -> None:
        # ref: standard character tables (e.g. Altmann & Herzig, Point-Group Theory Tables):
        #   C3: z, Rz -> A; (x, y), (Rx, Ry) -> E (real pair E+ + E-, counted once)
        #   D3d: z -> A2u, (x, y) -> Eu, Rz -> A2g, (Rx, Ry) -> Eg
        #   D3h: z -> A2", (x, y) -> E', Rz -> A2', (Rx, Ry) -> E"
        expect = {
            "C3": {"z": {"A": 1}, "xy": {"E": 1}, "Rz": {"A": 1}, "Rxy": {"E": 1}},
            "D3d": {"z": {"A2u": 1}, "xy": {"Eu": 1}, "Rz": {"A2g": 1}, "Rxy": {"Eg": 1}},
            "D3h": {"z": {'A2"': 1}, "xy": {"E'": 1}, "Rz": {"A2'": 1}, "Rxy": {'E"': 1}},
            "C3v": {"z": {"A1": 1}, "xy": {"E": 1}, "Rz": {"A2": 1}, "Rxy": {"E": 1}},
        }
        for pg_name, parts in expect.items():
            got = _vector_parts(pg_name)
            for lbl, ir in parts.items():
                self.assertEqual(got[lbl], ir, msg=f"{pg_name} {lbl}")
        # Cubic groups mix z with x, y: only the full vector and axial vector are representations.
        for pg_name, vec_ir, ax_ir in (("Td", {"T2": 1}, {"T1": 1}), ("Oh", {"T1u": 1}, {"T1g": 1})):
            pg = _build_point_group_table(pg_name)
            self.assertEqual(_decompose_character(pg, np.array([np.trace(g) for g in pg.elements_o3])), vec_ir)
            self.assertEqual(
                _decompose_character(pg, np.array([np.linalg.det(g) * np.trace(g) for g in pg.elements_o3])), ax_ir
            )

    def test_decomposition_rejects_characters_outside_the_table(self) -> None:
        pg = _build_point_group_table("C3v")
        with self.assertRaises(ValueError):
            _decompose_character(pg, np.array([1.0, 0.5, 0.5, 0.0, 0.0, 0.0]))


class TestSseNmrRelaxationRequiresIsotropy(unittest.TestCase):
    def test_xxz_chain_reports_no_t1_instead_of_zero(self) -> None:
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", Jx=1.0, Jy=1.0, Jz=1.6)
        mc = eq.run_sse_thermodynamics(
            sp, [12.0], n_therm=300, n_sweeps=1200, n_bins=6, q_vectors=[[0.0], [math.pi]], n_matsubara=6,
            use_cpp=False, seed=5,
        )
        cont = eq.continue_sse_dynamical_structure_factor(
            mc, temp_index=0, omegas_meV=np.linspace(-4.0, 4.0, 81), method="maxent", nmr_isotope="63Cu"
        )
        # Before the fix: S_ab = S^nn n_a n_b with the field along n gave exactly 1/T1 = 0.
        self.assertIsNone(cont.nmr_inv_t1_s_inv)
        self.assertIn("not SU(2) isotropic", str(cont.audit.get("nmr_inv_t1_note")))


class TestMettsEntropyAgainstExact(unittest.TestCase):
    def test_spin1_chain_entropy_on_a_fine_grid(self) -> None:
        # Spin-1 chain with D (S^z)^2: Tr(H) / 3^N = (2/3) D N is not the identity coefficient of H, which the
        # former beta -> 0 limit used; S(300 K) then exceeded R ln 3. Exact reference: run_ftlm(..., "exact_full").
        sp = eq.SpinModelSpec(
            family="spin1_haldane_chain", n_sites=4, boundary="open", J=1.0, D_aniso=2.5, metadata={"energy_unit": "meV"}
        )
        temps = [2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 100.0, 300.0]
        ex = eq.run_ftlm_thermodynamics(sp, temps, method="exact_full")
        mt = eq.run_metts_thermodynamics(sp, temps, chi_max=12, n_samples=32, n_warmup=8, n_jackknife_blocks=8, seed=42)
        s_max = eq.units.R_GAS_J_PER_MOL_K * math.log(3.0)
        for i_t in range(len(temps)):
            s_m, s_e, s_x = float(mt.entropy_J_per_mol_K[i_t]), float(mt.entropy_err_J_per_mol_K[i_t]), float(ex.entropy_J_per_mol_K[i_t])
            self.assertTrue(math.isfinite(s_m), msg=f"T = {temps[i_t]}")
            self.assertLessEqual(abs(s_m - s_x), 3.5 * s_e, msg=f"T = {temps[i_t]}: {s_m} vs {s_x} +- {s_e}")
        self.assertLessEqual(float(mt.entropy_J_per_mol_K[-1]), s_max + 3.0 * float(mt.entropy_err_J_per_mol_K[-1]))



class TestDetailedBalanceIsAGenuineCheck(unittest.TestCase):
    def test_kms_residual_vanishes_for_exact_dynamics_and_rejects_a_wrong_temperature(self) -> None:
        # The former audit, chi''(q, -w) == -chi''(-q, w) with chi'' := (S(q, w) - S(-q, -w)) / 2, held by
        # construction. The raw-spectrum residual instead tests the thermal correlator itself.
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, J=1.4, hz=0.30, boundary="open")
        temps = np.array([36.0, 12.0])
        w_grid = np.linspace(-9.0, 9.0, 121)
        ex = exact_lehmann_dynamical_spin_correlations(
            sp, temps, omegas_meV=w_grid, t_max_meV_inv=12.0, dt_meV_inv=0.09, source_sites="all", eta_broadening_meV=0.6
        )
        self.assertLess(ex.detailed_balance_max_rel_error, 1.0e-10)  # window decayed: eta * t_max = 7.2

        def kms_ok(t_labels: np.ndarray) -> bool:
            r = _broadened_kms_residual(ex.wightman_qt, t_labels, ex.times_meV_inv, w_grid, ex.q_vectors, 0.6)
            return within(r, 1.0e-6)

        # Negative control: the same correlators labelled with swapped temperatures must fail.
        assert_falsifiable(kms_ok, temps, temps[::-1].copy(), what="raw-spectrum KMS residual")


class TestNanSafeVerdicts(unittest.TestCase):
    def test_worst_propagates_nan_wherever_it_sits(self) -> None:
        self.assertEqual(max(1.0, float("nan")), 1.0)  # the builtin drops a trailing NaN
        for args in ((float("nan"), 1.0), (1.0, float("nan")), (0.0, np.array([0.1, np.nan]))):
            self.assertTrue(math.isnan(worst(*args)))
        self.assertEqual(worst(1, 3, 2), 3)
        self.assertEqual(worst([0.1, 0.4]), 0.4)
        self.assertTrue(math.isinf(worst(1.0, float("inf"))))
        self.assertFalse(within(float("nan"), 1.0))
        self.assertFalse(within(float("inf"), 1.0))

    def test_cross_check_item_with_nan_discrepancy_fails(self) -> None:
        from equipoise.cross_check import CrossCheckItem

        it = CrossCheckItem("s", "t", ("a", "b"), "m", float("nan"), 1.0, True, 0.0)
        self.assertFalse(it.passed)


class TestCrossCheckComponentChecks(unittest.TestCase):
    """A suite item states what each component compares against; failing or weak components are visible."""

    def _item(self, *checks):
        from equipoise.cross_check import CrossCheckItem

        return CrossCheckItem("s", "t", ("a", "b"), "m", 0.5, 1.0, True, 0.0, checks=tuple(checks))

    def test_failed_component_fails_the_item_even_if_the_aggregate_passes(self) -> None:
        from equipoise.verification import CheckRecord

        ok = CheckRecord("energy", 1e-12, 1e-10, "analytic", signal_scale=1.0)
        bad = CheckRecord("chi", 2e-3, 1e-3, "independent_implementation", signal_scale=1.0)
        self.assertTrue(self._item(ok).passed)
        self.assertFalse(self._item(ok, bad).passed)

    def test_strength_reports_undeclared_declared_mixed_and_weak(self) -> None:
        from equipoise.verification import CheckRecord

        self.assertEqual(self._item().strength, "undeclared")
        strong = CheckRecord("energy", 1e-12, 1e-10, "analytic", signal_scale=1.0)
        self.assertEqual(self._item(strong).strength, "declared")
        loose = CheckRecord("chi", 0.01, 0.5, "independent_implementation", signal_scale=1.0)
        circular = CheckRecord("kms", 1e-14, 1e-12, "self_consistency", signal_scale=1.0)
        flagged = CheckRecord("maxent", 0.1, 0.2, "independent_implementation", signal_scale=10.0, weakness="known bias")
        for weak in (loose, circular, flagged):
            it = self._item(strong, weak)
            self.assertEqual(it.strength, "mixed")
            self.assertTrue(it.weak_reasons and all(r.startswith(weak.name + ":") for r in it.weak_reasons))
            self.assertEqual(self._item(weak).strength, "WEAK")
        self.assertEqual(self._item(loose, circular).strength, "WEAK")
        d = self._item(strong, circular).to_dict()
        self.assertEqual(d["strength"], "mixed")
        self.assertEqual([c["name"] for c in d["checks"]], ["energy", "kms"])

    def test_unknown_reference_kind_is_rejected(self) -> None:
        from equipoise.verification import CheckRecord

        with self.assertRaises(ValueError):
            CheckRecord("x", 0.0, 1.0, "trust_me")


if __name__ == "__main__":
    unittest.main()
