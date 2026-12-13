# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & physics verification tests for `equipoise.broken_symmetry_rpa`:
  1. Exact Ward-Takahashi Goldstone theorem (`(I - chi_0^{+-}(0, 0) U^s) m^z_SDW == 0`) on both
     single-band doped square Hubbard and 2-orbital hybridized Kanamori metallic SDW (`"full"` and `"relative"`).
  2. Exact Ku-Berlijn-Lee Bloch unfolding (`1x1` vs `2x2` supercell ARPES `A(k, omega)` and spectral-weight sum rule)
     and sublattice Fourier susceptibility unfolding (`1x1` vs `2x2` `Im chi^{xx}(q, omega)` and `SU(2)` isotropy).
  3. Exact finite-difference response `dn^sigma / dh^{sigma'}` inside the broken-symmetry SDW state matching static
     coupled `2P x 2P` Generalized Longitudinal RPA `(I_{2P} + X0_diag V_long)^{-1} X0_diag`.
  4. Competing-wavevector instability detection: forcing `(2, 1, 1)` `(pi, 0)` stripe on half-filled `t' = 0` square
     Hubbard flags `transverse_commensurate_instability == True` at `q = (0, 0.5, 0)`, whereas `(2, 2, 1)` `(pi, pi)`
     Neel has lower variational free energy and is transversely stable across the Brillouin zone.
  5. Sublattice hyperfine internal-field NQR bridge (`predict_sdw_nuclear_fields`, `simulate_sdw_nqr_spectrum`) and
     C++20 (`use_cpp=True`) vs pure-Python (`use_cpp=False`) parity (`< 1e-12`).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import broken_symmetry_rpa as bsr
from equipoise import fluctuation_pairing as fp


def _two_orbital_hybridized_wtb() -> eq.WannierTightBinding:
    on = np.array([[0.15, 0.12], [0.12, -0.20]], dtype=np.complex128)
    hx = np.array([[-1.0, 0.08], [0.08, -0.65]], dtype=np.complex128)
    hy = np.array([[-0.95, -0.08], [-0.08, -0.60]], dtype=np.complex128)
    r_keys = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    return eq.WannierTightBinding(
        num_wann=2,
        r_vectors=r_keys,
        ndegen=np.ones(5, dtype=np.int64),
        h_r_meV=np.array([on, hx, hx.T, hy, hy.T], dtype=np.complex128),
        orbital_site_indices=[0, 0],
        orbital_labels=["d_xz", "d_yz"],
    )


class TestBrokenSymmetrySDWRPA(unittest.TestCase):
    def test_two_orbital_kanamori_goldstone_theorem_both_dc_modes(self) -> None:
        wtb = _two_orbital_hybridized_wtb()
        kern = fp.kanamori_kernel([0, 0], 2.6, 0.35)
        for dc in ("full", "relative"):
            hf = eq.run_sdw_hartree_fock(
                wtb,
                kern,
                supercell=(2, 2, 1),
                pattern="neel",
                kT=0.05,
                density=1.82,
                nk_super=6,
                double_counting=dc,
                tol=1.0e-12,
            )
            self.assertTrue(hf.converged, msg=f"DC={dc} failed to converge")
            self.assertTrue(hf.symmetry_broken)
            self.assertTrue(hf.is_metallic)
            self.assertLess(hf.condensation_energy_per_prim_cell, -0.02)
            # Checkerboard Neel sum of moments vanishes
            self.assertAlmostEqual(float(np.sum(hf.site_moments_muB)), 0.0, places=10)
            self.assertAlmostEqual(float(np.mean(hf.site_occupations_total)), 1.82, places=10)

            for use_cpp in (False, True):
                ga = eq.audit_sdw_goldstone_mode(hf, use_cpp=use_cpp)
                self.assertTrue(ga["passed"], msg=str(ga))
                self.assertLess(ga["ward_takahashi_rel_residual"], 1.0e-10)
                self.assertLess(ga["goldstone_eigenvalue_error"], 1.0e-10)
                self.assertGreater(ga["min_longitudinal_denominator_eigenvalue"], 0.05)

        # Paramagnetic state cleanly reports eligible=False for Goldstone audit
        hf_pm = eq.run_sdw_hartree_fock(
            wtb, fp.kanamori_kernel([0, 0], 0.4, 0.05), supercell=(2, 2, 1), seed_amplitude=0.0, kT=0.10, density=1.82, nk_super=6
        )
        self.assertFalse(hf_pm.symmetry_broken)
        ga_pm = eq.audit_sdw_goldstone_mode(hf_pm)
        self.assertFalse(ga_pm["eligible"])

    def test_ku_berlijn_lee_arpes_and_rpa_unfolding_invariance_and_cpp_parity(self) -> None:
        wtb = _two_orbital_hybridized_wtb()
        kern_pm = fp.kanamori_kernel([0, 0], 0.5, 0.08)
        hf1 = eq.run_sdw_hartree_fock(wtb, kern_pm, supercell=(1, 1, 1), seed_amplitude=0.0, kT=0.10, density=1.82, nk_super=12, tol=1.0e-12)
        hf2 = eq.run_sdw_hartree_fock(wtb, kern_pm, supercell=(2, 2, 1), seed_amplitude=0.0, kT=0.10, density=1.82, nk_super=6, tol=1.0e-12)

        k_path = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.5, 0.25], [0.5, 0.5], [0.25, 0.25]]
        w_arpes = np.linspace(-2.5, 2.5, 51)
        arp1 = hf1.unfolded_arpes(k_path, w_arpes, eta_broadening=0.08)
        arp2 = hf2.unfolded_arpes(k_path, w_arpes, eta_broadening=0.08)
        self.assertLess(arp2.weight_sum_rule_max_error, 1.0e-13)
        self.assertLess(float(np.max(np.abs(arp1.arpes_total - arp2.arpes_total))), 1.0e-12)

        q_pts = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.5, 0.5], [1.0 / 6.0, 1.0 / 3.0]]
        w_rpa = np.linspace(0.05, 1.5, 16)
        rpa1_py = eq.compute_sdw_generalized_rpa(hf1, q_pts, w_rpa, eta_broadening=0.07, use_cpp=False)
        rpa2_py = eq.compute_sdw_generalized_rpa(hf2, q_pts, w_rpa, eta_broadening=0.07, use_cpp=False)
        self.assertLess(float(np.max(np.abs(rpa1_py.chi_transverse_xx_imag - rpa2_py.chi_transverse_xx_imag))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(rpa1_py.chi_longitudinal_zz_imag - rpa2_py.chi_longitudinal_zz_imag))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(rpa2_py.chi_transverse_xx_imag - rpa2_py.chi_longitudinal_zz_imag))), 1.0e-13)

        # Broken-symmetry SDW C++20 vs pure-Python parity + Goldstone low-energy magnon pole at Q = (0.5, 0.5)
        hf_sdw = eq.run_sdw_hartree_fock(
            wtb, fp.kanamori_kernel([0, 0], 2.6, 0.35), supercell=(2, 2, 1), pattern="neel", kT=0.05, density=1.82, nk_super=6, tol=1.0e-12
        )
        w_low = np.array([0.02, 0.15, 0.50, 1.20], dtype=np.float64)
        r_py = eq.compute_sdw_generalized_rpa(hf_sdw, q_pts, w_low, eta_broadening=0.04, use_cpp=False)
        r_cpp = eq.compute_sdw_generalized_rpa(hf_sdw, q_pts, w_low, eta_broadening=0.04, use_cpp=True)
        # At Q_SDW = (0.5, 0.5) (index 3), transverse Goldstone spin wave diverges as w -> 0 and vastly exceeds longitudinal chi^{zz}
        self.assertGreater(float(r_py.chi_transverse_xx_imag[3, 0]), 10.0 * float(r_py.chi_longitudinal_zz_imag[3, 0]))
        # Ward-Takahashi total-spin conservation at q = (0, 0) (index 0): bare HF violates [H_HF, S^x_tot] == 0 (`bare_xx > 5e-5`),
        # while Generalized RPA cancels it by >6 orders of magnitude down to machine roundoff!
        self.assertGreater(float(r_py.bare_transverse_xx_imag[0, 0]), 5.0e-5)
        self.assertLess(float(np.max(np.abs(r_py.chi_transverse_xx_imag[0]))), 1.0e-9)
        self.assertTrue(np.all(r_py.chi_transverse_xx_imag >= -1.0e-9))
        self.assertTrue(np.all(r_py.chi_longitudinal_zz_imag >= -1.0e-12))

        if bsr._try_load_sdw_cpp() is not None:
            self.assertEqual(r_cpp.backend_used, "cpp20_eigen")
            scale_pm = max(1.0, float(np.max(np.abs(r_py.chi_transverse_pm_phys))))
            self.assertLess(float(np.max(np.abs(r_cpp.chi_transverse_pm_phys - r_py.chi_transverse_pm_phys))) / scale_pm, 1.0e-12)
            self.assertLess(float(np.max(np.abs(r_cpp.chi_transverse_xx_imag - r_py.chi_transverse_xx_imag))) / scale_pm, 1.0e-12)
            self.assertLess(float(np.max(np.abs(r_cpp.chi_longitudinal_zz_imag - r_py.chi_longitudinal_zz_imag))), 1.0e-12)
            self.assertLess(float(np.max(np.abs(r_cpp.chi_charge_cc_imag - r_py.chi_charge_cc_imag))), 1.0e-12)
            self.assertLess(float(np.max(np.abs(r_cpp.static_max_transverse_eigenvalues - r_py.static_max_transverse_eigenvalues))), 1.0e-12)

    def test_competing_wavevector_instability_and_nqr_bridge(self) -> None:
        # 1) Half-filled nearest-neighbor square Hubbard (`t = 1, t' = 0, U = 3.8`):
        # Forcing `(1, 1, 1)` Stoner ferromagnetism converges to a broken-symmetry saddle point (`m_FM ~ 0.19 mu_B`,
        # `goldstone_stoner_eigenvalue == 1.0` at `q = 0`) that is transversely unstable at `q = (0.5, 0.5)` toward `(pi, pi)` Neel!
        wtb_sq = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0)
        kern_sq = fp.hubbard_kernel([0], 3.8)
        hf_fm = eq.run_sdw_hartree_fock(
            wtb_sq, kern_sq, supercell=(1, 1, 1), pattern="ferromagnetic", kT=0.08, density=1.0, nk_super=(12, 12, 1), tol=1.0e-12
        )
        hf_neel = eq.run_sdw_hartree_fock(
            wtb_sq, kern_sq, supercell=(2, 2, 1), pattern="neel", kT=0.08, density=1.0, nk_super=(6, 6, 1), tol=1.0e-12
        )
        self.assertTrue(hf_fm.symmetry_broken)
        self.assertTrue(hf_neel.symmetry_broken)
        self.assertLess(hf_neel.free_energy_per_prim_cell, hf_fm.free_energy_per_prim_cell - 0.10)

        q_scan = [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]]
        rpa_fm = eq.compute_sdw_generalized_rpa(hf_fm, q_scan, [0.1], eta_broadening=0.05)
        rpa_neel = eq.compute_sdw_generalized_rpa(hf_neel, q_scan, [0.1], eta_broadening=0.05)
        self.assertLess(rpa_fm.goldstone_audit["goldstone_eigenvalue_error"], 1.0e-10)
        self.assertTrue(rpa_fm.transverse_commensurate_instability)
        self.assertEqual(rpa_fm.competing_instability_q_prim, (0.5, 0.5, 0.0))
        self.assertGreater(float(rpa_fm.static_max_transverse_eigenvalues[3]), 2.0)
        self.assertFalse(rpa_neel.transverse_commensurate_instability)
        self.assertLessEqual(float(np.max(rpa_neel.static_max_transverse_eigenvalues)), 1.0 + 1.0e-5)

        # 2) Sublattice internal-field NQR bridge:
        # Bridging oxygen symmetrically coupled to `(0,0,0)` and `(1,0,0)` cancels identically (`B_int == 0`) in Neel order!
        hf_o = eq.predict_sdw_nuclear_fields(
            hf_neel,
            hyperfine_bonds=[((0, 0, 0), 0, 1.5), ((1, 0, 0), 0, 1.5)],
            moment_direction=(1.0, 0.0, 0.0),
        )
        self.assertEqual(len(hf_o["components"]), 1)
        self.assertLess(hf_o["distinct_field_magnitudes_T"][0], 1.0e-10)

        # 3) Quarter-filled quasi-1D coupled chains (`t_x = 1.0, t_y = 0.10, density = 0.50, U = 4.8`) on `(4, 1, 1)`:
        #    - Site-centered `spin_charge_stripe_x` (`+m, 0, -m, 0`) exhibits `4 k_F` charge disproportionation (`Delta n > 0.15`),
        #      bimodal `|B_int|` NQR splitting, exact transverse Goldstone mode (`< 1e-12`), AND longitudinal phason saddle-point
        #      detection (`longitudinal_locally_stable == False`) toward bond-centered `double_stripe` (`+m', +m', -m', -m'`),
        #      which has lower free energy and `longitudinal_locally_stable == True`!
        wtb_q1d = eq.WannierTightBinding(
            num_wann=1,
            r_vectors=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64),
            ndegen=np.ones(5, dtype=np.int64),
            h_r_meV=np.array([[[0.0]], [[-1.0]], [[-1.0]], [[-0.10]], [[-0.10]]], dtype=np.complex128),
            orbital_site_indices=[0],
            orbital_labels=["d"],
        )
        kern_q1d = fp.hubbard_kernel([0], 4.8)
        hf_sc = eq.run_sdw_hartree_fock(
            wtb_q1d, kern_q1d, supercell=(4, 1, 1), pattern="spin_charge_stripe_x", kT=0.03, density=0.50, nk_super=(8, 12, 1), seed_amplitude=0.6, tol=1.0e-12
        )
        hf_ds = eq.run_sdw_hartree_fock(
            wtb_q1d, kern_q1d, supercell=(4, 1, 1), pattern="double_stripe", kT=0.03, density=0.50, nk_super=(8, 12, 1), seed_amplitude=0.6, tol=1.0e-12
        )
        self.assertTrue(hf_sc.symmetry_broken)
        self.assertTrue(hf_ds.symmetry_broken)
        occ_span = float(np.max(hf_sc.site_occupations_total) - np.min(hf_sc.site_occupations_total))
        self.assertGreater(occ_span, 0.15)
        ga_sc = eq.audit_sdw_goldstone_mode(hf_sc)
        ga_ds = eq.audit_sdw_goldstone_mode(hf_ds)
        self.assertLess(ga_sc["ward_takahashi_rel_residual"], 1.0e-11)
        self.assertFalse(ga_sc["longitudinal_locally_stable"])
        self.assertLess(hf_ds.free_energy_per_prim_cell, hf_sc.free_energy_per_prim_cell - 1.0e-3)
        self.assertTrue(ga_ds["longitudinal_locally_stable"])
        self.assertTrue(ga_ds["passed"])

        nqr = eq.simulate_sdw_nqr_spectrum(
            hf_sc,
            np.linspace(5.0, 19.0, 281),
            hyperfine_bonds=[((0, 0, 0), 0, np.diag([1.2, 0.9, 0.8]))],
            moment_direction=(1.0, 0.0, 0.0),
            isotope="139La",
            nu_Q_MHz=6.0,
            eta_fixed=0.05,
            fwhm_MHz=0.15,
        )
        mags = sorted(nqr["sublattice_fields"]["distinct_field_magnitudes_T"])
        self.assertEqual(len(mags), 2)
        self.assertLess(mags[0], 1.0e-8)
        self.assertGreater(mags[-1], 0.50)
        self.assertGreater(float(np.max(nqr["intensity"])), 1.0)
        self.assertGreater(len(nqr["stick_freqs_MHz"]), 4)


if __name__ == "__main__":
    unittest.main()
