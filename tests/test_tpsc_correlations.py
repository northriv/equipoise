# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit & falsifiability tests for `equipoise.tpsc_correlations`."""

from __future__ import annotations

import unittest

import numpy as np

from equipoise.fluctuation_flex import run_flex
from equipoise.fluctuation_pairing import (
    FluctuationPairingRefusal,
    hubbard_kernel,
    layered_stack_wannier,
)
from equipoise.spin_orbit_pairing import SpinorTightBinding
from equipoise.tpsc_correlations import (
    _schwinger_3d_cell_integral,
    find_tpsc_3d_ordering_temperature,
    quasi2d_periodic_wannier,
    run_spinor_tpsc,
    run_tpsc,
    scan_tpsc_temperature,
    solve_spinor_tpsc_pairing_gap,
    solve_tpsc_pairing_gap,
    tpsc_to_flex_result,
)
from equipoise.verification import assert_falsifiable


class TestTPSCCorrelations(unittest.TestCase):
    def test_pauli_sum_rule_mermin_wagner_and_particle_hole_symmetry(self) -> None:
        # 2D square Hubbard at U = 4t, kT = 0.25t: bare RPA is Stoner-unstable (alpha_RPA > 1),
        # while TPSC enforces alpha_S < 1, exact Pauli consistency D_spin == D_charge, and PH symmetry n <-> 2 - n.
        wtb = layered_stack_wannier(t=1.0, t_prime=0.0, n_layers=1)
        res_08 = run_tpsc(wtb, U=4.0, nk=8, kT=0.25, density=0.80, n_freq=64, compute_self_energy=True)
        res_12 = run_tpsc(wtb, U=4.0, nk=8, kT=0.25, density=1.20, n_freq=64, compute_self_energy=False)

        self.assertTrue(res_08.converged and res_12.converged)
        self.assertGreater(res_08.alpha_spin_bare_rpa, 1.0)
        self.assertLess(res_08.alpha_spin_tpsc, 1.0)
        self.assertGreater(res_08.alpha_spin_tpsc, 0.5)
        # Exact Pauli sum rule & Vilk-Tremblay ansatz
        self.assertLess(res_08.pauli_sum_rule_residual, 1.0e-10)
        self.assertLess(res_08.ansatz_residual, 1.0e-10)
        self.assertLess(res_12.pauli_sum_rule_residual, 1.0e-10)
        # Kanamori screening: U_sp < U < U_ch
        self.assertLess(float(res_08.u_spin_sites[0]), 4.0)
        self.assertGreater(float(res_08.u_charge_sites[0]), 4.0)
        # Exact particle-hole symmetry on bipartite square lattice (t' = 0)
        self.assertAlmostEqual(float(res_08.u_spin_sites[0]), float(res_12.u_spin_sites[0]), places=9)
        self.assertAlmostEqual(float(res_08.u_charge_sites[0]), float(res_12.u_charge_sites[0]), places=9)

        # Galitskii-Migdal potential-energy consistency: Tr[Sigma^(1) G^(0)] == U (D^* - n^2 / 4)
        assert res_08.galitskii_migdal_consistency_error is not None
        self.assertLess(res_08.galitskii_migdal_consistency_error, 1.5e-2)

        # Negative control: adding next-nearest hopping t' breaks particle-hole symmetry n <-> 2 - n
        def passes_ph(t_prime_val: float) -> bool:
            w = layered_stack_wannier(t=1.0, t_prime=t_prime_val, n_layers=1)
            r_a = run_tpsc(w, U=4.0, nk=6, kT=0.25, density=0.80, n_freq=48, compute_self_energy=False)
            r_b = run_tpsc(w, U=4.0, nk=6, kT=0.25, density=1.20, n_freq=48, compute_self_energy=False)
            return abs(float(r_a.u_spin_sites[0]) - float(r_b.u_spin_sites[0])) <= 1.0e-6

        assert_falsifiable(passes_ph, 0.0, -0.25, what="bipartite TPSC particle-hole symmetry")

    def test_weak_coupling_self_energy_matches_flex(self) -> None:
        wtb = layered_stack_wannier(t=1.0, t_prime=0.0, n_layers=1)
        u_s, kt_s, den_s, n_f = 0.06, 0.25, 0.70, 48
        tpsc = run_tpsc(wtb, U=u_s, nk=6, kT=kt_s, density=den_s, n_freq=n_f, compute_self_energy=True)
        flx = run_flex(wtb, hubbard_kernel([0], u_s), kT=kt_s, density=den_s, nk=6, n_freq=n_f, tol=1.0e-11, max_iter=80)
        assert tpsc.sigma_tpsc is not None
        mid = slice(n_f - 8, n_f + 8)
        scale = float(np.max(np.abs(flx.sigma[mid])))
        rel_err = float(np.max(np.abs(tpsc.sigma_tpsc[mid] - flx.sigma[mid]))) / scale
        self.assertLess(rel_err, 2.5e-2)

        # Bridge to FlexResult preserves dimensions and quasiparticle weight < 1
        fr = tpsc_to_flex_result(tpsc)
        self.assertEqual(fr.sigma.shape, flx.sigma.shape)
        assert tpsc.quasiparticle_z_band is not None
        self.assertTrue(np.all(tpsc.quasiparticle_z_band > 0.0))
        self.assertTrue(np.all(tpsc.quasiparticle_z_band <= 1.0))

    def test_tpsc_dwave_pairing_and_temperature_scan(self) -> None:
        wtb = layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=1)
        tpsc = run_tpsc(wtb, U=4.0, nk=8, kT=0.20, density=0.85, n_freq=48, compute_self_energy=True)
        gap = solve_tpsc_pairing_gap(tpsc, channel="singlet", greens_mode="dressed", vertex_mode="dynamic", n_eig=2)
        self.assertGreater(float(gap.eigenvalues[0]), 0.0)
        self.assertLess(gap.max_imag_eigenvalue, 1.0e-5)
        self.assertEqual(gap.static_fs_irrep, "B1g")

        scan = scan_tpsc_temperature(
            wtb, U=4.0, temperatures_kT=[0.40, 0.25], density=0.85, nk=6, n_freq=32, solve_pairing=True
        )
        # Lower temperature increases spin correlation length and Stoner factor while staying < 1
        self.assertLess(float(scan["alpha_spin_tpsc"][0]), float(scan["alpha_spin_tpsc"][1]))
        self.assertLess(float(scan["alpha_spin_tpsc"][1]), 1.0)
        self.assertGreater(float(scan["leading_pairing_eigenvalue"][1]), float(scan["leading_pairing_eigenvalue"][0]))

    def test_bilayer_and_guardrails(self) -> None:
        wtb_bi = layered_stack_wannier(t=1.0, t_prime=-0.15, t_perp=0.6, n_layers=2)
        res_bi = run_tpsc(wtb_bi, U=3.0, nk=6, kT=0.25, density=1.70, n_freq=32, compute_self_energy=False)
        self.assertTrue(res_bi.converged)
        self.assertLess(res_bi.pauli_sum_rule_residual, 1.0e-10)
        self.assertAlmostEqual(float(res_bi.u_spin_sites[0]), float(res_bi.u_spin_sites[1]), places=10)

        # Spinor Wannier refusal guardrail
        stb = SpinorTightBinding.from_spinless_wannier(layered_stack_wannier(t=1.0, n_layers=1), rashba_soc=0.2)
        with self.assertRaises(FluctuationPairingRefusal):
            run_tpsc(stb.wtb, U=2.0, nk=6, kT=0.25, density=0.8)

    def test_3d_tpsc_dimensional_crossover_and_finite_tsdw(self) -> None:
        # 1. Exact 2D vs degenerate 3D-slice (n3 = 1) parity
        wtb_2d = layered_stack_wannier(t=1.0, t_prime=-0.15, n_layers=1)
        r2 = run_tpsc(wtb_2d, U=3.0, nk=(6, 6), kT=0.25, density=0.85, n_freq=32, compute_self_energy=True)
        r3_slice = run_tpsc(wtb_2d, U=3.0, nk=(6, 6, 1), kT=0.25, density=0.85, n_freq=32, compute_self_energy=True)
        self.assertEqual(r2.periodic_dim, 2)
        self.assertEqual(r3_slice.periodic_dim, 2)
        self.assertFalse(r3_slice.ordered_3d_sdw)
        self.assertAlmostEqual(float(r2.u_spin_sites[0]), float(r3_slice.u_spin_sites[0]), places=10)
        self.assertAlmostEqual(float(r2.u_charge_sites[0]), float(r3_slice.u_charge_sites[0]), places=10)
        self.assertAlmostEqual(float(r2.double_occupancy_orbitals[0]), float(r3_slice.double_occupancy_orbitals[0]), places=10)
        assert r2.sigma_tpsc is not None and r3_slice.sigma_tpsc is not None
        self.assertLess(float(np.max(np.abs(r2.sigma_tpsc - r3_slice.sigma_tpsc[:, :, :, 0]))), 1.0e-10)

        # 2. Pure 2D dispersion (t_z = 0) on a 3D mesh (6, 6, 6) still obeys Mermin-Wagner (alpha_S < 1)
        wtb_tz0 = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.0)
        r_tz0 = run_tpsc(wtb_tz0, U=4.0, nk=(6, 6, 6), kT=0.25, density=1.0, n_freq=24, compute_self_energy=False)
        self.assertFalse(r_tz0.ordered_3d_sdw)
        self.assertGreater(r_tz0.alpha_spin_bare_rpa, 1.0)
        self.assertLess(r_tz0.alpha_spin_tpsc, 1.0)

        # 3. 3D cubic (t_z = 1.0) and quasi-2D (t_z = 0.35) exhibit finite T_SDW^TPSC < T_SDW^RPA
        wtb_3d = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=1.0)
        wtb_q2d = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.35)
        ord_3d = find_tpsc_3d_ordering_temperature(
            wtb_3d, U=4.0, density=1.0, nk=(8, 8, 8), kT_min=0.05, kT_max=2.0, n_freq=24, tol_kT=2.0e-3
        )
        ord_q2d = find_tpsc_3d_ordering_temperature(
            wtb_q2d, U=4.0, density=1.0, nk=(8, 8, 8), kT_min=0.05, kT_max=2.0, n_freq=24, tol_kT=2.0e-3
        )
        self.assertTrue(ord_3d.bracket_converged and ord_q2d.bracket_converged)
        self.assertGreater(ord_q2d.kT_sdw_tpsc, 0.0)
        self.assertLess(ord_q2d.kT_sdw_tpsc, ord_3d.kT_sdw_tpsc)
        self.assertLess(ord_3d.kT_sdw_tpsc, ord_3d.kT_sdw_rpa)
        self.assertLess(ord_3d.suppression_ratio, 0.85)

        # ref: independent tau-FFT bubble + Watson-integral q sum, extrapolated mesh: T_SDW(t_z = 1, U = 4) = 0.2451, T_SDW(0.35) = 0.2365
        self.assertLess(abs(ord_3d.kT_sdw_tpsc - 0.2451), 0.03 * 0.2451)
        self.assertLess(abs(ord_q2d.kT_sdw_tpsc - 0.2365), 0.03 * 0.2365)  # ref: same independent calculation

        # Below T_SDW^TPSC the paramagnetic theory gives the phase flag only
        r_ord = run_tpsc(
            wtb_3d, U=4.0, nk=(8, 8, 8), kT=0.5 * ord_3d.kT_sdw_tpsc, density=1.0, n_freq=24, compute_self_energy=False
        )
        self.assertTrue(r_ord.ordered_3d_sdw)
        self.assertEqual(r_ord.alpha_spin_tpsc, 1.0)
        self.assertFalse(r_ord.converged)
        self.assertTrue(np.isnan(r_ord.sdw_order_parameter_moment) and np.all(np.isnan(r_ord.u_charge_sites)))
        with self.assertRaises(FluctuationPairingRefusal):
            run_tpsc(wtb_3d, U=4.0, nk=(8, 8, 8), kT=0.5 * ord_3d.kT_sdw_tpsc, density=1.0, n_freq=24)

        # 3D paramagnetic pairing gap solver works cleanly
        r_pm = run_tpsc(wtb_q2d, U=3.5, nk=(6, 6, 4), kT=0.30, density=0.85, n_freq=24, compute_self_energy=True)
        self.assertFalse(r_pm.ordered_3d_sdw)
        gap_3d = solve_tpsc_pairing_gap(r_pm, channel="singlet", greens_mode="dressed", vertex_mode="dynamic", n_eig=2)
        self.assertGreater(float(gap_3d.eigenvalues[0]), 0.0)
        self.assertLess(gap_3d.max_imag_eigenvalue, 1.0e-5)

        # Negative control: t_z = 0 cannot produce finite 3D ordering
        def orders_in_3d(tz_val: float) -> bool:
            w = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=tz_val)
            r = run_tpsc(w, U=4.0, nk=(6, 6, 6), kT=0.20, density=1.0, n_freq=24, compute_self_energy=False)
            return bool(r.ordered_3d_sdw)

        assert_falsifiable(orders_in_3d, 1.0, 0.0, what="3D TPSC finite-T ordering requires nonzero t_z")

    def test_spinor_tpsc_su2_parity_and_soc_anisotropy(self) -> None:
        wtb = layered_stack_wannier(t=1.0, t_prime=-0.20, n_layers=1)
        ref = run_tpsc(wtb, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=32, compute_self_energy=True)

        # 1. Exact SU(2) zero-SOC parity
        stb_su2 = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=0.0, rashba_soc=0.0)
        sp_su2 = run_spinor_tpsc(stb_su2, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=32)
        self.assertTrue(sp_su2.converged)
        self.assertLess(sp_su2.pauli_sum_rule_residual, 1.0e-10)
        self.assertLess(sp_su2.ansatz_residual, 1.0e-10)
        self.assertAlmostEqual(float(sp_su2.u_spin_sites[0]), float(ref.u_spin_sites[0]), places=9)
        self.assertAlmostEqual(float(sp_su2.u_charge_sites[0]), float(ref.u_charge_sites[0]), places=9)
        self.assertAlmostEqual(float(sp_su2.double_occupancy_orbitals[0]), float(ref.double_occupancy_orbitals[0]), places=9)
        self.assertAlmostEqual(sp_su2.alpha_spin_tpsc, ref.alpha_spin_tpsc, places=9)
        # Spin isotropy: <S_x^2> == <S_y^2> == <S_z^2>
        sx2, sy2, sz2 = (float(sp_su2.local_spin_sq_xyz[0, i]) for i in (0, 1, 2))
        self.assertAlmostEqual(sx2, sy2, places=11)
        self.assertAlmostEqual(sx2, sz2, places=11)
        self.assertAlmostEqual(sp_su2.spin_anisotropy_zz_over_xx, 1.0, places=10)

        gap_su2 = solve_spinor_tpsc_pairing_gap(sp_su2, n_eig=4, vertex_symmetry="asymmetric")
        self.assertGreater(float(gap_su2.eigenvalues[0]), 0.0)
        self.assertLess(gap_su2.hermiticity_residual, 1.0e-10)
        # definition: pure spin-singlet mode has singlet weight > 0.9999 in SU(2) limit
        self.assertGreater(float(gap_su2.singlet_weights[0]), 0.9999)

        # 2. Finite Ising + Rashba SOC lifts spin isotropy and mixes singlet + triplet pairing
        stb_soc = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=0.30, rashba_soc=0.25)
        sp_soc = run_spinor_tpsc(stb_soc, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=32)
        self.assertTrue(sp_soc.converged)
        self.assertLess(sp_soc.pauli_sum_rule_residual, 1.0e-10)
        self.assertLess(sp_soc.ansatz_residual, 1.0e-10)
        self.assertLess(sp_soc.alpha_max_tpsc, 1.0)
        # analytic: S_alpha^2 = (n - 2 n_up n_dn) / 4 in one orbital, for every axis and any spin-orbit coupling
        s2_exact = 0.25 * (0.85 - 2.0 * float(sp_soc.double_occupancy_orbitals[0]))
        self.assertLess(float(np.max(np.abs(sp_soc.local_spin_sq_xyz[0] - s2_exact))), 1.0e-9)
        self.assertGreater(abs(sp_soc.spin_anisotropy_zz_over_xx - 1.0), 5.0e-3)

        gap_soc = solve_spinor_tpsc_pairing_gap(sp_soc, n_eig=4, vertex_symmetry="asymmetric")
        self.assertGreater(float(gap_soc.eigenvalues[0]), 0.0)
        self.assertLess(gap_soc.hermiticity_residual, 1.0e-10)
        self.assertGreater(float(gap_soc.singlet_weights[0]), 1.0e-3)
        self.assertGreater(float(gap_soc.triplet_weights[0]), 1.0e-3)

        # Negative control: Ising SOC breaks spin isotropy
        def is_spin_isotropic(ising_val: float) -> bool:
            st = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=ising_val)
            r = run_spinor_tpsc(st, U=3.0, nk=(6, 6), kT=0.25, density=0.85, n_freq=24)
            return abs(r.spin_anisotropy_zz_over_xx - 1.0) <= 1.0e-6

        assert_falsifiable(is_spin_isotropic, 0.0, 0.30, what="zero-SOC spinor TPSC spin isotropy")


if __name__ == "__main__":
    unittest.main()
