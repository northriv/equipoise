# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Rigorous mathematical and physical verification tests for `equipoise.jkgamma`."""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from equipoise import (
    CRYST_TO_CUBIC_MATRIX,
    JKGammaJ3Honeycomb,
    KitaevMagneticHoneycomb,
    apply_clifford_gates_statevector,
    field_cryst_to_cubic,
    run_jkgamma_camps,
    stabilizer_renyi_entropy_exact_statevector,
    stabilizer_renyi_entropy_mps_markov,
    uniaxial_g_tensor_cubic,
)


class TestJKGammaJ3Honeycomb(unittest.TestCase):
    def test_crystallographic_frame_and_g_tensor_identities(self):
        # 1. Orthonormality and right-handedness (det = +1) of [a_hat, b_hat, c*_hat]
        r = CRYST_TO_CUBIC_MATRIX
        self.assertTrue(np.allclose(r.T @ r, np.eye(3), atol=1e-15))
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=14)

        # 2. Uniaxial g-tensor maps c*=[111]/sqrt(3) by g_c and a/b in-plane vectors by g_ab
        g_cub = uniaxial_g_tensor_cubic(g_ab=2.3, g_c=1.4)
        self.assertTrue(np.allclose(g_cub, g_cub.T, atol=1e-15))
        b_c = np.array(field_cryst_to_cubic(1.5, theta_deg=0.0, phi_deg=0.0))
        b_a = np.array(field_cryst_to_cubic(1.5, theta_deg=90.0, phi_deg=0.0))
        b_b = np.array(field_cryst_to_cubic(1.5, theta_deg=90.0, phi_deg=90.0))
        self.assertTrue(np.allclose(g_cub @ b_c, 1.4 * b_c, atol=1e-14))
        self.assertTrue(np.allclose(g_cub @ b_a, 2.3 * b_a, atol=1e-14))
        self.assertTrue(np.allclose(g_cub @ b_b, 2.3 * b_b, atol=1e-14))

    def test_hermiticity_h_squared_and_majorana_zero_field_parity(self):
        # 1. Exact zero-field Majorana parity (S = sigma/2 => E_0(K) = (K/4) E_0^{Pauli}(J=-1))
        m_3x2 = JKGammaJ3Honeycomb(3, 2, J=0.0, K=1.2, Gamma=0.0, J3=0.0, bc_x="periodic", bc_y="periodic")
        p_3x2 = KitaevMagneticHoneycomb(3, 2, jx=-0.3, jy=-0.3, jz=-0.3, bc_x="periodic", bc_y="periodic")
        e_maj_12 = m_3x2.zero_field_majorana_ground_energy()
        self.assertAlmostEqual(e_maj_12, p_3x2.zero_field_majorana_ground_energy(), places=12)
        ed_12 = m_3x2.exact_lanczos_ed(compute_gap=False, compute_magic=False)
        self.assertAlmostEqual(float(ed_12["energy"]), e_maj_12, places=10)
        self.assertLess(float(ed_12["energy_variance"]), 1e-20)
        cam_12 = run_jkgamma_camps(m_3x2, chi_max=16, mode="camps_flux", n_sweeps=8, seed=7)
        self.assertAlmostEqual(float(cam_12["energy"]), e_maj_12, places=9)
        self.assertAlmostEqual(float(cam_12["mean_flux"]), 1.0, places=8)
        self.assertAlmostEqual(float(cam_12["nn_flux_corr"]), 1.0, places=8)

        # On 3x3 cylinder (L1=3, L2=3, P=18), there is no L2=2 self-wrap degeneracy so ED itself is uniquely W_p = +1
        m_3x3 = JKGammaJ3Honeycomb(3, 3, J=0.0, K=1.0, Gamma=0.0, J3=0.0, bc_x="open", bc_y="periodic")
        e_maj_18 = m_3x3.zero_field_majorana_ground_energy()
        ed_18 = m_3x3.exact_lanczos_ed(compute_gap=False, compute_magic=False, max_iter=180, tol=1e-11)
        self.assertAlmostEqual(float(ed_18["energy"]), e_maj_18, places=7)
        self.assertAlmostEqual(float(ed_18["mean_flux"]), 1.0, places=5)
        self.assertAlmostEqual(float(ed_18["nn_flux_corr"]), 1.0, places=5)

        # 2. Full J-K-Gamma-J3 + anisotropic B*g Hermiticity and exact H^2 operator table parity on 2x2 (P=8)
        g_aniso = uniaxial_g_tensor_cubic(g_ab=2.4, g_c=1.3)
        b_tilt = field_cryst_to_cubic(0.35, theta_deg=55.0, phi_deg=30.0)
        m8 = JKGammaJ3Honeycomb(
            2, 2, J=-0.25, K=1.0, Gamma=0.30, J3=0.22, B_field=b_tilt, g_tensor=g_aniso, bc_x="periodic", bc_y="periodic"
        )
        h_tab = m8.hamiltonian_pauli_table()
        dim = 1 << m8.P
        eye = np.eye(dim, dtype=np.complex128)
        h_mat = np.column_stack([h_tab.apply_to_statevector(eye[:, c]) for c in range(dim)])
        self.assertLess(float(np.max(np.abs(h_mat - h_mat.conj().T))), 1e-15)

        c0_sq, h2_tab = m8.hamiltonian_squared_pauli_table()
        rng = np.random.default_rng(123)
        psi_rand = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
        psi_rand /= np.linalg.norm(psi_rand)
        h_psi = h_tab.apply_to_statevector(psi_rand)
        exp_h2_direct = float(np.real(np.vdot(h_psi, h_psi)))
        exp_h2_table = c0_sq + float(np.real(np.vdot(psi_rand, h2_tab.apply_to_statevector(psi_rand))))
        self.assertAlmostEqual(exp_h2_direct, exp_h2_table, places=12)

    def test_magic_m2_clifford_invariance_and_mps_markov_parity(self):
        # 1. Pure stabilizer state has M_2 == 0 identically; non-Clifford state has M_2 > 0
        #    and M_2(C |psi>) == M_2(|psi>) under arbitrary entangling Clifford circuit C!
        m8 = JKGammaJ3Honeycomb(
            2, 2, J=-0.15, K=1.0, Gamma=0.25, J3=0.15,
            B_field=field_cryst_to_cubic(0.25, 35.0, 20.0), bc_x="open", bc_y="periodic"
        )
        psi_stab = np.zeros(1 << m8.P, dtype=np.complex128)
        psi_stab[0] = 1.0
        gates_flux, _, _ = m8.build_flux_disentangler()
        psi_bell_stab = apply_clifford_gates_statevector(psi_stab, m8.P, gates_flux, inverse=False)
        self.assertAlmostEqual(stabilizer_renyi_entropy_exact_statevector(psi_bell_stab, m8.P), 0.0, places=12)

        res_cam = run_jkgamma_camps(
            m8, chi_max=16, mode="camps_flux", n_sweeps=8, n_trials=2, compute_magic=True, compute_gap=True, seed=19
        )
        ed8 = m8.exact_lanczos_ed(compute_gap=True, compute_magic=True)
        self.assertAlmostEqual(float(res_cam["energy"]), float(ed8["energy"]), places=8)
        self.assertAlmostEqual(float(res_cam["gap"]), float(ed8["gap"]), places=5)
        self.assertGreater(float(ed8["magic_m2"]), 0.1)
        # Verify exact Clifford invariance: M_2(|Psi>) == M_2(|Phi_MPS>)
        _, phi_tensors = res_cam["warm_state"]
        phi_vec = phi_tensors[0].reshape(1, 2, phi_tensors[0].shape[2])
        for q in range(1, m8.P):
            phi_vec = np.tensordot(phi_vec, phi_tensors[q], axes=([2], [0])).reshape(
                1, 1 << (q + 1), phi_tensors[q].shape[2]
            )
        m2_phi_exact = stabilizer_renyi_entropy_exact_statevector(phi_vec.reshape(-1), m8.P)
        self.assertAlmostEqual(m2_phi_exact, float(ed8["magic_m2"]), places=7)

        m2_mc = stabilizer_renyi_entropy_mps_markov(
            phi_tensors, bond_pairs=m8.all_bond_pairs(), n_samples=4096, seed=77
        )
        self.assertAlmostEqual(m2_mc, m2_phi_exact, delta=0.05)

        # 2. Regression: unnormalized MPS scale invariance + 6-qubit T-deformed GHZ cat state (-ln(3/4))
        unnorm_tensors = [t.copy() for t in phi_tensors]
        unnorm_tensors[0] *= 2.75
        m2_unnorm = stabilizer_renyi_entropy_mps_markov(unnorm_tensors, n_samples=4096, seed=77)
        self.assertAlmostEqual(m2_unnorm, m2_mc, places=12)

        t0_cat = np.zeros((1, 2, 2), dtype=np.complex128)
        t0_cat[0, 0, 0] = 1.0 / math.sqrt(2.0)
        t0_cat[0, 1, 1] = np.exp(1.0j * math.pi / 4.0) / math.sqrt(2.0)
        tm_cat = np.zeros((2, 2, 2), dtype=np.complex128)
        tm_cat[0, 0, 0] = 1.0
        tm_cat[1, 1, 1] = 1.0
        tl_cat = np.zeros((2, 2, 1), dtype=np.complex128)
        tl_cat[0, 0, 0] = 1.0
        tl_cat[1, 1, 0] = 1.0
        ghz6 = [t0_cat, tm_cat, tm_cat, tm_cat, tm_cat, tl_cat]
        m2_ghz6 = stabilizer_renyi_entropy_mps_markov(ghz6, n_samples=6000, seed=19)
        self.assertAlmostEqual(m2_ghz6, -math.log(0.75), delta=0.025)

        # 3. Regression: chi_max=1 strict post-truncation energy & variance consistency and spin-1/2 mag_111
        self.assertAlmostEqual(float(res_cam["mag_111"]), float(res_cam["mag_c_star"]), places=14)
        res_chi1 = run_jkgamma_camps(m8, chi_max=1, mode="mps", n_sweeps=6, compute_variance=True, seed=42)
        _, t_chi1 = res_cam_1_ws = res_chi1["warm_state"]
        psi_chi1 = t_chi1[0]
        for tq in t_chi1[1:]:
            psi_chi1 = np.tensordot(psi_chi1, tq, axes=([-1], [0]))
        psi_chi1 = psi_chi1.reshape(-1)
        h_psi1 = m8.hamiltonian_pauli_table().apply_to_statevector(psi_chi1)
        true_e1 = float(np.real(np.vdot(psi_chi1, h_psi1)))
        true_v1 = float(np.real(np.vdot(h_psi1, h_psi1))) - true_e1 * true_e1
        self.assertAlmostEqual(float(res_chi1["energy"]), true_e1, places=11)
        self.assertAlmostEqual(float(res_chi1["energy_variance"]), true_v1, places=10)
        self.assertGreaterEqual(float(res_chi1["energy"]), float(ed8["energy"]) - 1e-12)

    def test_neel_vs_zigzag_orders_dynamical_sqw_sum_rule_and_12spin_camps(self):
        # 1. 3x2 (P = 12) Néel regime (J = +0.5, K = 1.0, Gamma = 0.1, J3 = 0.0) vs
        #    2x2 / 3x2 zigzag regime (J = -0.3, K = 1.0, Gamma = 0.15, J3 = +0.4)
        b_vec = field_cryst_to_cubic(0.20, theta_deg=0.0)
        m_neel = JKGammaJ3Honeycomb(3, 2, J=0.50, K=1.0, Gamma=0.10, J3=0.0, B_field=b_vec, bc_x="open", bc_y="periodic")
        ed_n = m_neel.exact_lanczos_ed(compute_gap=True, compute_magic=False)
        cam_n = run_jkgamma_camps(
            m_neel, chi_max=24, mode="camps_id", n_sweeps=9, n_trials=2, compute_variance=True, compute_gap=True, seed=11
        )
        self.assertGreater(float(ed_n["s_neel_conn"]), float(ed_n["s_zigzag_conn_max"]))
        self.assertAlmostEqual(float(cam_n["energy"]), float(ed_n["energy"]), delta=1.5e-5)
        self.assertAlmostEqual(float(cam_n["s_neel_conn"]), float(ed_n["s_neel_conn"]), delta=5e-4)
        self.assertAlmostEqual(float(cam_n["mean_flux"]), float(ed_n["mean_flux"]), delta=5e-4)
        self.assertLess(float(cam_n["energy_variance"]), 2e-4)
        self.assertAlmostEqual(float(cam_n["gap"]), float(ed_n["gap"]), delta=5e-3)

        # Verify dynamical S(q, omega) Lorentzian integral matches static connected S_neel_conn!
        w_grid = np.linspace(-4.0, 10.0, 5601)
        dyn = m_neel.dynamical_structure_factor_ed(w_grid, pattern="neel", eta=0.025, ed_result=ed_n)
        integral = float(np.trapezoid(dyn["sqw"], w_grid))
        self.assertAlmostEqual(float(dyn["static_sum_rule"]), float(ed_n["s_neel_conn"]), places=10)
        self.assertAlmostEqual(integral, float(ed_n["s_neel_conn"]), delta=0.02)

        # 2. Commensurate 2x2 torus zigzag regime (J = -0.55, K = 1.0, Gamma = 0.20, J3 = +0.55):
        #    off-diagonal zigzag correlation (S - 3/4) dominates Néel by > 2.5x AND all 3 M-domains are C3-symmetric!
        m_zz = JKGammaJ3Honeycomb(
            2, 2, J=-0.55, K=1.0, Gamma=0.20, J3=0.55, B_field=b_vec, bc_x="periodic", bc_y="periodic"
        )
        ed_z = m_zz.exact_lanczos_ed(compute_gap=True, compute_magic=False)
        self.assertGreater(float(ed_z["s_zigzag_conn_max"]) - 0.75, 2.5 * max(0.0, float(ed_z["s_neel_conn"]) - 0.75))
        zz_domains = ed_z["s_zigzag_conn_xyz"]
        self.assertAlmostEqual(float(zz_domains[0]), float(zz_domains[1]), places=8)
        self.assertAlmostEqual(float(zz_domains[1]), float(zz_domains[2]), places=8)

        # 3. Exact 4-sublattice Klein duality (J, K) <-> (-J, K + 2J) on even×even 2x2 periodic torus:
        #    FM (-0.5, 0.0) <-> Stripy (+0.5, -1.0) and Néel (+0.5, 0.0) <-> Zigzag (-0.5, +1.0)
        ed_fm = JKGammaJ3Honeycomb(2, 2, J=-0.5, K=0.0, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()
        ed_st = JKGammaJ3Honeycomb(2, 2, J=0.5, K=-1.0, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()
        self.assertAlmostEqual(float(ed_fm["energy_per_spin"]), -0.1875, places=12)
        self.assertAlmostEqual(float(ed_st["energy_per_spin"]), -0.1875, places=12)
        self.assertGreater(float(ed_st["m_stripy_bragg"]), 0.25)
        self.assertLess(float(ed_st["m_neel_bragg"]), 1e-6)
        self.assertLess(float(ed_st["m_zigzag_bragg"]), 1e-6)

        ed_nl0 = JKGammaJ3Honeycomb(2, 2, J=0.5, K=0.0, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()
        ed_zz0 = JKGammaJ3Honeycomb(2, 2, J=-0.5, K=1.0, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()
        self.assertAlmostEqual(float(ed_nl0["energy"]), float(ed_zz0["energy"]), places=11)
        self.assertAlmostEqual(float(ed_nl0["m_neel_bragg"]), float(ed_zz0["m_zigzag_bragg"]), places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
