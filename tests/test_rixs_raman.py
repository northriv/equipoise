# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification tests for Resonant Inelastic X-Ray Scattering (RIXS) and
Polarization-Resolved Loudon-Fleury Magnetic Raman Spectroscopy (`equipoise.rixs_raman`).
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


class TestRixsAndMagneticRaman(unittest.TestCase):
    def test_kitaev_majorana_vs_ed_raman_and_knolle_polarization_isotropy(self) -> None:
        w_grid = np.linspace(0.0, 14.0, 281, dtype=np.float64)

        # 1. Anisotropic 2x2 Kitaev honeycomb torus: co-tree parity-projected Majorana BdG vs Full-2^8 Spin ED
        sp_aniso = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=2,
            l2=2,
            boundary="torus",
            Kx=-2.8,
            Ky=-3.2,
            Kz=-6.4,
        )
        r_maj = eq.compute_magnetic_raman(
            sp_aniso,
            omegas_meV=w_grid,
            polarization="Eg_1",
            method="free_majorana",
            eta_broadening_meV=0.22,
        )
        r_ed_cpp = eq.compute_magnetic_raman(
            sp_aniso,
            omegas_meV=w_grid,
            polarization="Eg_1",
            method="exact_lanczos_ed",
            eta_broadening_meV=0.22,
            use_cpp=True,
        )
        r_ed_py = eq.compute_magnetic_raman(
            sp_aniso,
            omegas_meV=w_grid,
            polarization="Eg_1",
            method="exact_lanczos_ed",
            eta_broadening_meV=0.22,
            use_cpp=False,
        )
        self.assertLess(float(np.max(np.abs(r_maj.intensity_per_site - r_ed_cpp.intensity_per_site))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(r_ed_cpp.intensity_per_site - r_ed_py.intensity_per_site))), 1.0e-11)
        self.assertAlmostEqual(r_maj.inelastic_total_weight, r_ed_cpp.inelastic_total_weight, places=12)

        # 2. Isotropic 2x2 Kitaev torus: Knolle PRL 113, 187201 polarization isotropy I_xx(w) == I_xy(w) & A1g vanishing
        sp_iso = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=2,
            l2=2,
            boundary="torus",
            K=-4.0,
        )
        ang_kit = eq.scan_raman_polarization_angle(
            sp_iso,
            angles_deg=(0.0, 22.5, 45.0, 67.5, 90.0),
            omegas_meV=w_grid,
            mode="crossed",
            method="exact_lanczos_ed",
            eta_broadening_meV=0.25,
        )
        self.assertTrue(bool(ang_kit["is_angle_isotropic"]))
        self.assertLess(float(ang_kit["anisotropy_ratio"]), 1.0e-11)

        r_xx = eq.compute_magnetic_raman(sp_iso, omegas_meV=w_grid, polarization="xx", method="free_majorana", eta_broadening_meV=0.25)
        r_xy = eq.compute_magnetic_raman(sp_iso, omegas_meV=w_grid, polarization="xy", method="free_majorana", eta_broadening_meV=0.25)
        self.assertLess(float(np.max(np.abs(r_xx.intensity_per_site - r_xy.intensity_per_site))), 1.0e-12)

        # Also verify bulk `12x12` (`P = 288`) periodic torus preserves exact C_3 E_g angle isotropy
        # across the 3-fold degenerate antiperiodic homology ground-state manifold!
        sp_iso_288 = eq.SpinModelSpec(family="kitaev_honeycomb", l1=12, l2=12, boundary="torus", K=-4.0)
        ang_kit_288 = eq.scan_raman_polarization_angle(
            sp_iso_288,
            angles_deg=(0.0, 30.0, 45.0, 90.0),
            omegas_meV=w_grid,
            mode="crossed",
            method="free_majorana",
            eta_broadening_meV=0.25,
        )
        self.assertTrue(bool(ang_kit_288["is_angle_isotropic"]))
        self.assertLess(float(ang_kit_288["anisotropy_ratio"]), 1.0e-12)

        # In pure isotropic Kitaev, R_{A1g} is proportional to H_K itself => [H_K, R_{A1g}] == 0 => zero inelastic Raman!
        r_a1g = eq.compute_magnetic_raman(sp_iso, omegas_meV=w_grid, polarization="A1g", method="exact_lanczos_ed", eta_broadening_meV=0.25)
        self.assertLess(r_a1g.inelastic_total_weight, 1.0e-12)
        self.assertGreater(r_a1g.elastic_weight, 1.0e-2)

        # Contrast with square-lattice J1-J2 antiferromagnet: strong angle anisotropy between B1g and B2g
        g_sq = eq.CrystalSpinGraph.square_j1_j2(3, 2, J1=1.0, J2=0.25, bc_x="periodic", bc_y="open")
        ang_sq = eq.scan_raman_polarization_angle(
            g_sq.to_spec(),
            angles_deg=(0.0, 45.0),
            omegas_meV=np.linspace(0.0, 6.0, 121),
            mode="crossed",
            method="exact_lanczos_ed",
        )
        self.assertFalse(bool(ang_sq["is_angle_isotropic"]))

        # 3. Finite-temperature KMS detailed balance & 3-way solver comparison + 24-spin beyond-ED CAMPS Raman
        r_ft = eq.compute_magnetic_raman(
            sp_aniso,
            omegas_meV=np.linspace(-8.0, 8.0, 161),
            polarization="Eg_1",
            method="exact_lehmann",
            temperature_K=18.0,
            eta_broadening_meV=0.25,
        )
        self.assertIsNotNone(r_ft.detailed_balance_max_rel_error)
        # Self-consistency guard only: pole-level KMS is an identity of a Hermitian Raman operator + Boltzmann
        # weights. The broadened lineshape is cross-checked against independent solvers below.
        self.assertLess(float(r_ft.detailed_balance_max_rel_error), 1.0e-12)

        cmp_ram = eq.compare_raman_solvers(
            sp_aniso,
            omegas_meV=w_grid,
            polarization="Eg_1",
            methods=("free_majorana", "exact_lanczos_ed", "camps_chebyshev"),
            chi_gs=20,
            chi_dyn=24,
            n_cheb=80,
            eta_broadening_meV=0.30,
        )
        self.assertTrue(bool(cmp_ram["all_consistent"]))
        # Line shapes at EQUAL resolution (exact poles re-broadened with each method's own kernel); with the
        # raw spectra the Lorentzian (eta = 0.30) and Jackson KPM (~0.5 meV) curves differ by 31 % in L2.
        self.assertTrue(bool(cmp_ram["lineshape_compared"]))
        self.assertEqual(cmp_ram["lineshape_reference"], "exact_lanczos_ed")
        self.assertLess(float(cmp_ram["max_lineshape_rel_l2_diff"]), 1.0e-8)

        sp_24 = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=4,
            l2=3,
            boundary="cylinder",
            K=-2.0,
            h111=0.10,
        )
        r24 = eq.compute_magnetic_raman(
            sp_24,
            omegas_meV=np.linspace(0.0, 6.0, 121),
            polarization="Eg_1",
            method="camps_chebyshev",
            chi_gs=12,
            chi_dyn=14,
            n_cheb=44,
            gs_sweeps=4,
            gs_trials=1,
            eta_broadening_meV=0.25,
        )
        self.assertEqual(r24.num_sites, 24)
        self.assertGreater(r24.inelastic_total_weight, 1.0e-3)

    def test_rixs_kramers_heisenberg_ucl_convergence_and_selection_rules(self) -> None:
        # 1. Exact Kramers-Heisenberg -> UCL O(1/Gamma_c^2) asymptotic convergence on non-commuting XYZ+DM+field ring
        sp_ring = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=6,
            boundary="periodic",
            Jx=1.2,
            Jy=0.8,
            Jz=1.5,
            Dm=(0.0, 0.0, 0.25),
            B_cubic=(0.15, 0.0, 0.35),
        )
        qs = np.array([[0.0], [np.pi / 3.0], [np.pi]], dtype=np.float64)
        w_loss = np.linspace(0.0, 6.0, 151, dtype=np.float64)

        cmp_g10 = eq.compare_rixs_kramers_heisenberg_and_ucl(
            sp_ring,
            q_vectors=qs,
            omega_loss_meV=w_loss,
            gamma_core_meV=10.0,
            core_hole_potential_meV=1.2,
            eta_broadening_meV=0.22,
        )
        cmp_g60 = eq.compare_rixs_kramers_heisenberg_and_ucl(
            sp_ring,
            q_vectors=qs,
            omega_loss_meV=w_loss,
            gamma_core_meV=60.0,
            core_hole_potential_meV=1.2,
            eta_broadening_meV=0.22,
        )
        self.assertTrue(bool(cmp_g60["all_consistent"]))
        self.assertLess(float(cmp_g60["spin_conserving_rel_l2_diff"]), 1.5e-2)
        self.assertLess(float(cmp_g60["spin_flip_rel_l2_diff"]), 1.5e-2)
        self.assertLess(
            float(cmp_g60["spin_flip_rel_l2_diff"]),
            0.15 * float(cmp_g10["spin_flip_rel_l2_diff"]),
        )

        # C++20 BiCGSTAB vs Pure-Python dense LU parity across multi-point omega_in resonance scan
        win_scan = np.linspace(-2.5, 3.5, 5, dtype=np.float64)
        kh_cpp = eq.compute_rixs_spectrum(
            sp_ring,
            q_vectors=qs,
            omega_loss_meV=w_loss,
            omega_in_meV=win_scan,
            eps_in=(1.0, 0.0, 0.0),
            eps_out=(0.6, 0.8, 0.0),
            method="kramers_heisenberg",
            gamma_core_meV=1.5,
            core_hole_potential_meV=1.4,
            eta_broadening_meV=0.20,
            use_cpp=True,
        )
        kh_py = eq.compute_rixs_spectrum(
            sp_ring,
            q_vectors=qs,
            omega_loss_meV=w_loss,
            omega_in_meV=win_scan,
            eps_in=(1.0, 0.0, 0.0),
            eps_out=(0.6, 0.8, 0.0),
            method="kramers_heisenberg",
            gamma_core_meV=1.5,
            core_hole_potential_meV=1.4,
            eta_broadening_meV=0.20,
            use_cpp=False,
        )
        self.assertTrue(np.all(kh_cpp.xas_intensity > 0.0))
        self.assertLess(float(np.max(np.abs(kh_cpp.xas_intensity - kh_py.xas_intensity))), 1.0e-6)
        self.assertLess(float(np.max(np.abs(kh_cpp.rixs_total - kh_py.rixs_total))), 1.0e-5)

        # 2. Polarization & SU(2) 1D nearest-neighbor bimagnon selection rules:
        #    Parallel polarization (eps_in == eps_out == x): pure SC (NSC == 0); on a 1D NN Heisenberg ring,
        #    V_c(q) ~ cos(q/2) sum_j e^{-iqj} H_{j,j+1} vanishes identically at BOTH q = 0 ([H, V_c(0)] == 0)
        #    AND q = pi (cos(pi/2) == 0), while peaking at intermediate q = 2*pi/3!
        sp_heis = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0)
        ucl_par = eq.compute_rixs_spectrum(
            sp_heis,
            q_vectors=np.array([[0.0], [2.0 * np.pi / 3.0], [np.pi]]),
            omega_loss_meV=w_loss,
            eps_in=(1.0, 0.0, 0.0),
            eps_out=(1.0, 0.0, 0.0),
            method="ucl_ed",
            core_hole_potential_meV=1.5,
            eta_broadening_meV=0.20,
        )
        self.assertEqual(float(np.max(np.abs(ucl_par.rixs_spin_flip))), 0.0)
        self.assertLess(float(np.max(np.abs(ucl_par.rixs_spin_conserving[0]))), 1.0e-12)
        self.assertGreater(float(np.max(ucl_par.rixs_spin_conserving[1])), 1.0e-5)
        self.assertLess(float(np.max(np.abs(ucl_par.rixs_spin_conserving[2]))), 1.0e-12)

        # Crossed polarization (eps_in = x, eps_out = y): pure NSC Delta S = 1 spin-flip (SC == 0), vanishing at q = 0 by [H, S_tot^z] == 0!
        kh_cross = eq.compute_rixs_spectrum(
            sp_heis,
            q_vectors=np.array([[0.0], [np.pi]]),
            omega_loss_meV=w_loss,
            eps_in=(1.0, 0.0, 0.0),
            eps_out=(0.0, 1.0, 0.0),
            method="kramers_heisenberg",
            gamma_core_meV=2.0,
            core_hole_potential_meV=1.5,
            eta_broadening_meV=0.20,
        )
        self.assertEqual(float(np.max(np.abs(kh_cross.rixs_spin_conserving))), 0.0)
        self.assertLess(float(np.max(np.abs(kh_cross.rixs_spin_flip[0]))), 1.0e-11)
        self.assertGreater(float(np.max(kh_cross.rixs_spin_flip[1])), 1.0e-3)

        # 3. Beyond-ED 24-spin UCL CAMPS-Chebyshev RIXS (SC + NSC channels)
        sp24 = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=24, boundary="open", J=1.0, Jz=1.2)
        ucl24 = eq.compute_rixs_spectrum(
            sp24,
            q_vectors=np.array([[np.pi / 2.0], [np.pi]]),
            omega_loss_meV=np.linspace(0.0, 5.0, 101),
            eps_in=(1.0, 0.0, 0.0),
            eps_out=(0.6, 0.8, 0.0),
            method="ucl_camps_chebyshev",
            chi_gs=14,
            chi_dyn=16,
            n_cheb=48,
            gs_sweeps=4,
            gs_trials=1,
        )
        self.assertEqual(ucl24.num_sites, 24)
        self.assertGreater(float(np.max(ucl24.rixs_spin_conserving)), 1.0e-5)
        self.assertGreater(float(np.max(ucl24.rixs_spin_flip)), 1.0e-4)

    def test_guardrail_refusals(self) -> None:
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_magnetic_raman(eq.SpinModelSpec(family="toric_code_2d", l1=2, l2=2))
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_magnetic_raman(
                eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0, h111=0.2),
                method="free_majorana",
            )
        with self.assertRaises(eq.SolverRefusalError):
            eq.compute_rixs_spectrum(
                eq.SpinModelSpec(family="hubbard_1d", n_sites=4, t=1.0, U=4.0),
                q_vectors=[[0.0]],
            )


if __name__ == "__main__":
    unittest.main()
