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


if __name__ == "__main__":
    unittest.main()
