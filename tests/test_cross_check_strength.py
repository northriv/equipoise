"""
Negative controls for the strengthened cross-checks: each check must reject an input that is known to be wrong.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import SpinModelSpec
from equipoise.cross_check import _dense_sw_tj_ring_spectra, _richardson_order, _z_check
from equipoise.ftlm import run_ftlm_thermodynamics
from equipoise.kitaev3d import KitaevHyperhoneycomb3D
from equipoise.tj_model import TJLatticeModel, compute_tj_dynamical_response
from equipoise.verification import CheckRecord, assert_falsifiable


class _Pt:
    def __init__(self, u: float, err: float) -> None:
        self.control_value = u
        self.energy_abs_error = err


class TestZScoreChecks(unittest.TestCase):
    def test_large_error_bar_is_weak(self):
        # definition: a z bound of 5 with an error bar of 4 % of the signal resolves only a 20 % error.
        loose = CheckRecord("z", 1.0, 5.0, "independent_implementation", 1.0, error_bar=0.04)
        tight = CheckRecord("z", 1.0, 5.0, "independent_implementation", 1.0, error_bar=0.01)
        self.assertTrue(loose.is_weak)
        self.assertFalse(tight.is_weak)

    def test_z_check_rejects_a_biased_estimate_and_a_zero_error_bar(self):
        ref = np.array([1.0, 2.0, 3.0])
        err = np.array([0.01, 0.01, 0.01])

        def passes(est):
            return _z_check("c", est, err, ref, subject=("tpq",), against=("ftlm",), reference_label="").passed

        assert_falsifiable(passes, ref + 0.01, ref + 0.1, what="z-check against a 10-sigma bias")
        zero = _z_check("c", ref + 1.0e-3, np.zeros(3), ref, subject=("tpq",), against=("ftlm",), reference_label="")
        self.assertFalse(zero.passed)
        nan = _z_check("c", ref + np.nan, err, ref, subject=("tpq",), against=("ftlm",), reference_label="")
        self.assertFalse(nan.passed)


class TestPurificationTolerance(unittest.TestCase):
    def test_one_percent_coupling_error_exceeds_the_tolerance(self):
        # The finite-T suite holds purification to 1e-3 of max |u|; a 1 % error in J must exceed that.
        temps = (6.0, 20.0, 60.0)
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.0, Jy=2.0, Jz=0.0)
        sp_bad = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.02, Jy=2.02, Jz=0.0)
        u = run_ftlm_thermodynamics(sp, temps, method="exact_full").internal_energy_per_site_meV
        u_bad = run_ftlm_thermodynamics(sp_bad, temps, method="exact_full").internal_energy_per_site_meV
        self.assertGreater(float(np.max(np.abs(u_bad - u))), 1.0e-3 * float(np.max(np.abs(u))))


class TestRichardsonOrder(unittest.TestCase):
    def test_order_two_with_first_order_correction(self):
        pts = [_Pt(u, 3.0 / u**2 * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        p, perr, _ = _richardson_order(pts)
        self.assertLessEqual(abs(p - 2.0), perr)

    def test_first_order_law_is_rejected(self):
        # Negative control: an O(1/U) error (no 3-site terms) must not pass as order 2.
        def passes(points):
            p, perr, _ = _richardson_order(points)
            return abs(p - 2.0) <= perr

        good = [_Pt(u, 3.0 / u**2 * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        bad = [_Pt(u, 0.4 / u * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        assert_falsifiable(passes, good, bad, what="Schrieffer-Wolff order")


class TestTJSpectraAgainstDenseSchriefferWolff(unittest.TestCase):
    def test_three_site_coefficient_error_is_detected(self):
        u_par = 10.0
        ks = [0.5 * math.pi * k for k in range(4)]
        w = np.linspace(-6.0, 6.0, 121)
        ref_add, ref_rem, _ = _dense_sw_tj_ring_spectra(4, 1.0, u_par, 1, 1, ks, w, 0.15)
        scale = float(max(np.max(np.abs(ref_add)), np.max(np.abs(ref_rem))))

        def err(three_site_scale):
            m = TJLatticeModel(lx=4, ly=1, n_layers=1, bc_x="periodic", t=1.0, J=4.0 / u_par, include_three_site=True,
                               U_parent=u_par, three_site_scale=three_site_scale, n_up=1, n_down=1)
            d = compute_tj_dynamical_response(m, [[k] for k in ks], w, channel="single_particle", eta_broadening_meV=0.15)
            return float(max(np.max(np.abs(np.asarray(d["spectral_addition"]) - ref_add)),
                             np.max(np.abs(np.asarray(d["spectral_removal"]) - ref_rem))))

        assert_falsifiable(lambda s: err(s) <= 1.0e-9 * scale, 1.0, 0.9, what="t-J spectra vs dense SW Hubbard")


class TestHyperhoneycombBands(unittest.TestCase):
    def test_flipped_bond_breaks_real_space_vs_bloch(self):
        hh = KitaevHyperhoneycomb3D(2, 3, 4, jx=1.0, jy=0.8, jz=1.3)
        ev_bloch = np.sort(np.concatenate([
            np.linalg.eigvalsh(hh.bloch_matrix(2.0 * math.pi * a / 2, 2.0 * math.pi * b / 3, 2.0 * math.pi * c / 4))
            for a in range(2) for b in range(3) for c in range(4)
        ]))

        def passes(u_vec):
            ev = np.sort(np.linalg.eigvalsh(1j * hh.majorana_matrix(u_vec)))
            return float(np.max(np.abs(ev - ev_bloch))) <= 1.0e-10 * float(np.max(np.abs(ev)))

        flipped = np.ones(len(hh.bonds))
        flipped[0] = -1.0
        assert_falsifiable(passes, np.ones(len(hh.bonds)), flipped, what="hyperhoneycomb real-space vs Bloch")


class TestNevanlinnaVerdictUnderInputRounding(unittest.TestCase):
    """The noise-free Nevanlinna continuation is set by the rounding of its float64 input (the Pick matrix is
    numerically singular), so the verdict of the continuation check must not change under 1e-16 input noise,
    while the continued data of a wrong model (U x 1.2) must still be rejected."""

    def test_verdict_is_stable_and_a_wrong_model_is_rejected(self):
        from equipoise.analytic_continuation import _trapezoid_weights, continue_nevanlinna
        from equipoise.dmft import solve_finite_t_anderson_impurity

        w = np.linspace(-6.0, 6.0, 201)
        dw = _trapezoid_weights(w)
        kw = dict(bath_geometry="chain", n_bath=3, t_bath_meV=1.0, V_hyb_meV=0.55, n_matsubara=48, omegas_meV=w,
                  eta_broadening_meV=0.25, method="exact_sector_lehmann", compute_susceptibility=False)

        def solve(u_f, eps_f):
            return solve_finite_t_anderson_impurity([15.0], U_f_meV=u_f, eps_f_meV=eps_f, **kw)

        imp = solve(3.2, -1.6)
        a_exact = imp.spectral_A_f_per_meV[0]
        a_norm = float(np.sum(dw * np.abs(a_exact)))
        min_control = min(
            float(np.sum(dw * np.abs(solve(u, e).spectral_A_f_per_meV[0] - a_exact))) / a_norm
            for u, e in ((0.8 * 3.2, -1.6), (1.2 * 3.2, -1.6), (3.2, -1.3))
        )
        wn = imp.matsubara_omegas_meV[0]
        rng = np.random.default_rng(11)

        def passes(g_iw):
            ratios = []
            for _ in range(6):
                noise = 1.0e-16 * (rng.standard_normal(g_iw.shape) + 1j * rng.standard_normal(g_iw.shape))
                res = continue_nevanlinna(wn, g_iw * (1.0 + noise), w, eta_meV=0.25, norm_m0=1.0)
                ratios.append(float(np.sum(dw * np.abs(res.spectral_density - a_exact))) / a_norm / min_control)
            # definition: the cross-check tolerance, "resolves a 20 % change of U" (ratio < 1), must hold for
            # every rounding of the input, not only for the one this platform happens to produce.
            return all(r < 1.0 for r in ratios)

        assert_falsifiable(passes, imp.greens_f_matsubara[0], solve(1.2 * 3.2, -1.6).greens_f_matsubara[0],
                           what="Nevanlinna L1 ratio under 1e-16 input rounding")


class TestLiteratureValues(unittest.TestCase):
    """Each published-value check must reject a model that differs slightly from the published one."""

    def test_kitaev_vortex_free_energy_rejects_a_one_percent_jz(self):
        from equipoise.cross_check import KITAEV2006_VORTEX_FREE_E0_PER_CELL, _kitaev_vortex_free_e0_per_cell

        def passes(jz):
            # definition: half a unit in the last digit of the published -1.5746; a 24 x 24 torus is within 3e-5.
            return abs(_kitaev_vortex_free_e0_per_cell(24, jz=jz) - KITAEV2006_VORTEX_FREE_E0_PER_CELL) <= 5.0e-5

        assert_falsifiable(passes, 1.0, 1.01, what="Kitaev (2006) vortex-free energy")

    def test_spin1_ring_table_rejects_a_coupling_off_by_1e_8(self):
        from equipoise.cross_check import GOLINELLI1994_SPIN1_RING_E0_GAP, _spin1_ring_e0_and_gap

        e_lit, gap_lit = GOLINELLI1994_SPIN1_RING_E0_GAP[8]

        def passes(j):
            e0, gap = _spin1_ring_e0_and_gap(8, J=j)
            # definition: 10 x the precision stated with the published exact-diagonalization table.
            return abs(e0 - e_lit) <= 1.0e-10 and abs(gap - gap_lit) <= 1.0e-10

        assert_falsifiable(passes, 1.0, 1.0 + 1.0e-8, what="Golinelli et al. (1994) spin-1 ring")

    def test_square_4x4_rejects_a_small_next_nearest_neighbour_coupling(self):
        from equipoise.cross_check import SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI, _square_heisenberg_4x4_e_and_s_pipi

        e_lit, s_lit = SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI

        def passes(j2):
            e, s_pipi = _square_heisenberg_4x4_e_and_s_pipi(j2=j2)
            # definition: printed precision of the published -0.701780 and 1.47481.
            return abs(e - e_lit) <= 5.0e-7 and abs(s_pipi - s_lit) <= 5.0e-6

        assert_falsifiable(passes, 0.0, 0.01, what="Sandvik (1997) exact 4x4 values")


class TestExactReferenceField(unittest.TestCase):
    def test_unknown_method_and_wrong_kind_are_refused(self):
        CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="ED")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="DMRG")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "self_consistency", 1.0, exact_reference="ED")


if __name__ == "__main__":
    unittest.main()
