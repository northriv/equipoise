# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & Physics Cross-Validation Tests for:
  1. Full 3x3 Off-Diagonal Dynamical Structure-Factor Tensor `S_{ab}(q, omega; T)` &
     Tensorial Moriya NMR `1 / T_1(T)` (`equipoise.thermo_dynamics`),
  2. Arbitrary-`d` Mutually Unbiased Bases (MUBs) & Multi-Level CEF Lattice (`LocalMultipletExpansion`)
     Scaling via Super-Site Purification, General-`d` METTS, and Barthel Real-Time Dynamics
     with Zero `chi_VV` Double-Counting (`equipoise.multiplet_lattice`, `purification`, `metts`),
  3. `EffectiveModel`, `LimitCertificate`, and `ResidualCoupling` (`equipoise.effective_models`).
"""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq
from equipoise.metts import _local_collapse_bases


class TestTensorDynamicsMultilevelAndLimits(unittest.TestCase):
    def test_full_3x3_off_diagonal_sqw_tensor_and_moriya_nmr_t1(self) -> None:
        # 4-site 1D XYZ + chiral DM + tilted-field chain generating strong off-diagonal S_{xy}, S_{yz}, S_{zx}
        sp = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            l1=4,
            bc_x="open",
            Jx=1.2,
            Jy=0.7,
            Jz=1.5,
            Dm=(0.35, -0.25, 0.55),
            hz=0.4,
            hx=0.3,
        )
        a_aniso = np.array(
            [[2.2, 0.9, 0.4], [0.9, 1.8, -0.3], [0.4, -0.3, 2.5]], dtype=np.float64
        )
        b_dir = (0.5, 0.3, 0.81240384)
        w_grid = np.linspace(-8.0, 8.0, 161)
        temps = [20.0, 8.0]

        ex = eq.exact_lehmann_dynamical_spin_correlations(
            sp,
            temps,
            omegas_meV=w_grid,
            t_max_meV_inv=2.4,
            dt_meV_inv=0.08,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=a_aniso,
            field_direction=b_dir,
        )
        bt_py = eq.run_finite_t_spin_dynamics(
            sp,
            temps,
            method="barthel_tfd",
            omegas_meV=w_grid,
            t_max_meV_inv=2.4,
            dt_meV_inv=0.08,
            chi_cool=20,
            chi_dyn=24,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=a_aniso,
            field_direction=b_dir,
            use_cpp=False,
        )

        self.assertIsNotNone(ex.sqw_tensor)
        self.assertIsNotNone(bt_py.sqw_tensor)
        assert ex.sqw_tensor is not None and bt_py.sqw_tensor is not None
        self.assertEqual(ex.sqw_tensor.shape, (2, 3, 3, ex.q_vectors.shape[0], w_grid.size))

        # 3x3 Hermiticity & Positive-Semidefiniteness at every (T, q, omega)
        s_tqw33 = bt_py.sqw_tensor.transpose(0, 3, 4, 1, 2)
        herm_diff = float(np.max(np.abs(s_tqw33 - np.swapaxes(s_tqw33.conj(), -1, -2))))
        self.assertLess(herm_diff, 1.0e-12)
        min_eig = float(np.min(np.linalg.eigvalsh(s_tqw33)))
        self.assertGreaterEqual(min_eig, -1.0e-12)

        # Detailed balance of the diagonal tensor components on the raw spectra: with t_max = 2.4 the window is
        # truncated, so the exact correlator itself has a residual; Barthel must reproduce it (same window).
        assert ex.tensor_kms_antisym_error is not None and bt_py.tensor_kms_antisym_error is not None
        self.assertLess(abs(bt_py.tensor_kms_antisym_error - ex.tensor_kms_antisym_error), 2.0e-2)

        # Non-trivial complex off-diagonal correlations & tensorial NMR 1/T1 contribution
        self.assertGreater(float(np.max(np.abs(ex.sqw_tensor[:, 0, 1]))), 1.0e-2)
        assert (
            ex.nmr_inv_t1_s_inv is not None
            and ex.nmr_inv_t1_diagonal_only_s_inv is not None
            and ex.nmr_off_diagonal_t1_contribution_s_inv is not None
            and bt_py.nmr_inv_t1_s_inv is not None
        )
        self.assertGreater(float(np.max(np.abs(ex.nmr_off_diagonal_t1_contribution_s_inv))), 50.0)
        self.assertTrue(
            np.allclose(
                ex.nmr_inv_t1_s_inv,
                ex.nmr_inv_t1_diagonal_only_s_inv + ex.nmr_off_diagonal_t1_contribution_s_inv,
                atol=1.0e-10,
            )
        )
        diag_only_proj = ex.compute_nmr_t1(
            "63Cu",
            hyperfine_T_per_muB=a_aniso,
            field_direction=b_dir,
            use_off_diagonal_correlations=False,
        )
        self.assertTrue(np.allclose(diag_only_proj["inv_t1_s_inv"], ex.nmr_inv_t1_diagonal_only_s_inv, atol=1.0e-10))

        # Pure-Python Barthel TFD matches exact Lehmann across the full 3x3 tensor & 1/T1
        self.assertLessEqual(int(np.max(bt_py.max_bond_dim_used)), 24)
        self.assertTrue(np.allclose(bt_py.sqw_tensor, ex.sqw_tensor, atol=4.0e-3))
        self.assertTrue(np.allclose(bt_py.nmr_inv_t1_s_inv, ex.nmr_inv_t1_s_inv, rtol=1.5e-2))

    def test_general_d_mubs_and_multilevel_cef_purification_metts_and_scaling(self) -> None:
        # 1. Exact MUB property |<b_m | b'_n>|^2 == 1 / d across all d = 2 .. 10
        expected_counts = {2: 3, 3: 4, 4: 5, 5: 6, 6: 3, 7: 8, 8: 3, 9: 3, 10: 3}
        for d, n_exp in expected_counts.items():
            bases = _local_collapse_bases(d)
            self.assertEqual(len(bases), n_exp)
            for i, bi in enumerate(bases):
                self.assertTrue(np.allclose(bi.conj().T @ bi, np.eye(d), atol=1.0e-12))
                for j in range(i + 1, len(bases)):
                    ov_sq = np.abs(bi.conj().T @ bases[j]) ** 2
                    self.assertTrue(np.allclose(ov_sq, np.full((d, d), 1.0 / float(d)), atol=1.0e-12))

        # 2. Tetragonal Yb3+ (4f13, D_ion = 8) retaining d_keep = 4 (two Kramers doublets) on L = 3 (dim = 64)
        ion = eq.solve_single_ion(
            {"shell": "4f13", "crystal_field": {"B40": 0.015, "B44": 0.075, "B20": -0.35}}
        )
        j_aniso = np.array([[0.25, 0.08, 0.0], [0.08, 0.20, 0.04], [0.0, 0.04, 0.35]], dtype=np.float64)
        lme3 = eq.LocalMultipletExpansion.from_angular_momentum_exchange(
            ion,
            keep=4,
            num_sites=3,
            bonds=[(0, 1, "nn"), (1, 2, "nn")],
            bond_j_tensors_meV={"nn": j_aniso},
        )
        temps = [40.0, 15.0]
        a_hf = np.array([[1.8, 0.5, 0.0], [0.5, 1.6, 0.3], [0.0, 0.3, 2.2]], dtype=np.float64)
        r_ex = lme3.solve(
            temps,
            method="exact_lehmann",
            compute_dynamics=True,
            eta_broadening_meV=0.55,
            nmr_isotope="35Cl",
            hyperfine_T_per_muB=a_hf,
            field_direction=(0.3, 0.4, 0.8660254),
        )
        r_pu = lme3.solve(
            temps,
            method="purification",
            chi_max=24,
            compute_dynamics=True,
            dynamics_method="barthel_tfd",
            chi_cool=24,
            chi_dyn=24,
            t_max_meV_inv=4.8,
            dt_meV_inv=0.08,
            eta_broadening_meV=0.55,
            source_sites="all",
            nmr_isotope="35Cl",
            hyperfine_T_per_muB=a_hf,
            field_direction=(0.3, 0.4, 0.8660254),
            use_cpp=True,
        )
        self.assertEqual(r_pu.method_used, "multilevel_purification")
        self.assertFalse(r_pu.is_exact)
        self.assertTrue(np.allclose(r_pu.internal_energy_per_site_meV, r_ex.internal_energy_per_site_meV, atol=2.0e-3))
        self.assertTrue(np.allclose(r_pu.free_energy_per_site_meV, r_ex.free_energy_per_site_meV, atol=2.0e-3))
        self.assertTrue(np.allclose(r_pu.specific_heat_J_per_mol_K, r_ex.specific_heat_J_per_mol_K, atol=2.0e-2))
        self.assertTrue(np.allclose(r_pu.chi_iso_emu_per_mol, r_ex.chi_iso_emu_per_mol, rtol=1.5e-2))

        # Zero chi_VV double-counting audit: chi_kubo == chi_retained + chi_unkept_residual_vv
        self.assertTrue(
            np.allclose(
                r_pu.chi_kubo_tensor_emu_per_mol,
                r_pu.chi_retained_lattice_emu_per_mol + r_pu.chi_unkept_residual_vv_emu_per_mol,
                atol=1.0e-14,
            )
        )
        self.assertGreater(float(np.max(np.abs(r_pu.chi_unkept_residual_vv_emu_per_mol))), 1.0e-3)
        assert r_ex.nmr_inv_t1_s_inv is not None and r_pu.nmr_inv_t1_s_inv is not None
        assert r_ex.nmr_off_diagonal_t1_contribution_s_inv is not None
        self.assertGreater(float(np.max(np.abs(r_ex.nmr_off_diagonal_t1_contribution_s_inv))), 100.0)
        self.assertTrue(np.allclose(r_pu.nmr_inv_t1_s_inv, r_ex.nmr_inv_t1_s_inv, rtol=3.5e-2))

        # d = 4 METTS (5-basis stabilizer MUBs) agrees with exact Lehmann within 3.5 sigma
        r_mt = lme3.solve([40.0], method="metts", chi_max=16, n_samples=24, metts_n_warmup=4, seed=17, use_cpp=True)
        self.assertEqual(r_mt.method_used, "multilevel_metts")
        u_diff = abs(float(r_mt.internal_energy_per_site_meV[0] - r_ex.internal_energy_per_site_meV[0]))
        self.assertLessEqual(u_diff, max(0.05, 3.5 * float(r_mt.internal_energy_err_meV[0])))

        # 3. Scale d_keep = 4 chain beyond old 65,536 FTLM limit: L = 9 (dim = 4^9 = 262,144) via auto -> purification
        lme9 = eq.LocalMultipletExpansion.from_angular_momentum_exchange(
            ion,
            keep=4,
            num_sites=9,
            bonds=[(i, i + 1, "nn") for i in range(8)],
            bond_j_tensors_meV={"nn": 0.20},
        )
        self.assertEqual(lme9.lattice_hilbert_dim, 262144)
        r9 = lme9.solve([40.0, 15.0], method="auto", chi_max=12, use_cpp=True)
        self.assertEqual(r9.method_used, "multilevel_purification")
        self.assertTrue(np.all(np.isfinite(r9.chi_iso_emu_per_mol)))
        self.assertTrue(np.all(r9.chi_iso_emu_per_mol > 0.0))

    def test_effective_model_limit_certificates_and_verdicts(self) -> None:
        # 1. Symmetric Periodic Anderson -> Kondo Lattice (O(1 / U_f))
        em_pam = eq.EffectiveModel.pam_to_kondo_lattice(
            n_sites=3,
            J_K_target=1.6,
            U_f_operating=48.0,
            U_f_sequence=(12.0, 24.0, 48.0, 96.0, 192.0),
        )
        self.assertEqual(em_pam.stage_kind, eq.StageKind.SUBSPACE_PROJECTION)
        cert_tight = em_pam.certify_limit(observable_rel_tol=0.04)
        self.assertFalse(cert_tight.is_exact)
        self.assertTrue(cert_tight.passed_asymptotic_convergence)
        self.assertFalse(cert_tight.passed_operating_tolerance)
        self.assertEqual(cert_tight.verdict, "asymptotic_converging_but_large_finite_residual")
        self.assertGreater(cert_tight.empirical_energy_exponent, 0.80)

        cert_deep = em_pam.certify_limit(operating_value=192.0, observable_rel_tol=0.05, energy_tol=0.03)
        self.assertEqual(cert_deep.verdict, "certified_within_tol")

        # 2. Multi-level CEF + exchange -> Ground pseudospin + chi_VV (O(1 / lambda_CEF))
        em_cef = eq.EffectiveModel.multilevel_cef_to_pseudospin(
            {"shell": "4f13", "crystal_field": {"B40": 0.015, "B44": 0.075, "B20": -0.35}},
            num_sites=3,
            bond_j_tensors_meV={"nn": 0.18},
            temperature_K=6.0,
            cef_scale_operating=4.0,
            cef_scale_sequence=(0.5, 1.0, 2.0, 4.0, 8.0),
        )
        cert_cef = em_cef.certify_limit(observable_rel_tol=0.05)
        self.assertEqual(cert_cef.verdict, "certified_within_tol")
        self.assertGreater(cert_cef.empirical_energy_exponent, 0.85)

        # 3. Soft-core Bose-Hubbard -> Hard-core boson (O(t / U)) + n_bosons > n_sites refusal
        with self.assertRaises(eq.ProjectionRefusalError):
            eq.EffectiveModel.softcore_to_hardcore_boson(n_sites=4, n_bosons=5)
        em_bh = eq.EffectiveModel.softcore_to_hardcore_boson(
            n_sites=4, n_bosons=2, V=0.5, U_operating=64.0, U_sequence=(8.0, 16.0, 32.0, 64.0)
        )
        cert_bh = em_bh.certify_limit(observable_rel_tol=0.05, energy_tol=0.04)
        self.assertEqual(cert_bh.verdict, "certified_within_tol")
        self.assertGreater(cert_bh.empirical_energy_exponent, 0.85)

        # 4. 2-Ion Fock Cluster -> 2nd-order SW Spin Exchange (quadratic O((t / U)^2)!)
        em_fock = eq.EffectiveModel.fock_cluster_to_spin_exchange(
            {
                "shell": "t2g5",
                "U": 2500.0,
                "hund": 300.0,
                "soc": 140.0,
                "crystal_field": {"trigonal": -20.0},
            },
            bond_spec={"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0},
            hopping_scale_operating=0.25,
            hopping_scale_sequence=(1.0, 0.5, 0.25, 0.125),
        )
        cert_fock = em_fock.certify_limit(observable_rel_tol=0.04, energy_tol=0.05)
        self.assertEqual(cert_fock.verdict, "certified_within_tol")
        self.assertGreater(cert_fock.empirical_energy_exponent, 1.75)
        self.assertGreater(cert_fock.empirical_observable_exponent, 1.75)
        summary = cert_fock.to_summary_dict()
        self.assertEqual(summary["stage_kind"], "subspace_projection")

    def test_residual_coupling_cpt_rpa_and_2nd_order_perturbation(self) -> None:
        # 1. Exact Curie-Weiss match for single-ion S = 1/2 (g = 2) coupled by AFM J_perp = +0.5 meV (z_perp = 2)
        temps_cw = np.array([60.0, 25.0, 10.0], dtype=np.float64)
        chi0_mol = (
            eq.CHI_ION_MEV_TO_EMU_PER_MOL / (eq.KB_MEV_PER_K * temps_cw)
        )[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
        bonds_inter = [([1.0], 0.5), ([-1.0], 0.5)]
        cpt = eq.cluster_perturbation_susceptibility(
            chi0_mol, bonds_inter, temperatures_K=temps_cw, g_tensor=2.0
        )
        self.assertFalse(cpt.is_exact)
        self.assertTrue(cpt.is_paramagnetic_stable)
        chi_cw_exact = eq.CHI_ION_MEV_TO_EMU_PER_MOL / (eq.KB_MEV_PER_K * temps_cw + 0.25)
        self.assertTrue(np.allclose(cpt.chi_cpt_q0_iso_emu_per_mol, chi_cw_exact, rtol=1.0e-12))

        # Stoner ordering instability refusal below T_N^CPT = 0.25 / k_B ~ 2.901 K
        temps_unstable = np.array([10.0, 2.0], dtype=np.float64)
        chi0_unstable = (
            eq.CHI_ION_MEV_TO_EMU_PER_MOL / (eq.KB_MEV_PER_K * temps_unstable)
        )[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
        with self.assertRaises(eq.ProjectionRefusalError):
            eq.cluster_perturbation_susceptibility(
                chi0_unstable, bonds_inter, temperatures_K=temps_unstable, g_tensor=2.0, strict=True
            )

        # Dynamical 3x3 CPT dressing on a 2-site dimer Lehmann result
        sp_dimer = eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=2, bc_x="open", J=1.5)
        dyn0 = eq.exact_lehmann_dynamical_spin_correlations(
            sp_dimer, [25.0], omegas_meV=np.linspace(-6.0, 6.0, 121), q_vectors=[[0.0], [np.pi]]
        )
        cpt_dyn = eq.cluster_perturbation_susceptibility(
            dyn0, [([1.0], 0.2), ([-1.0], 0.2)], q_vectors=[[0.0], [np.pi]], g_tensor=2.0
        )
        self.assertIsNotNone(cpt_dyn.sqw_cpt_tensor_muB2_per_meV)
        assert cpt_dyn.sqw_cpt_tensor_muB2_per_meV is not None
        sqw_cpt_tqw = cpt_dyn.sqw_cpt_tensor_muB2_per_meV.transpose(0, 3, 4, 1, 2)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(sqw_cpt_tqw))), -1.0e-12)

        # Quantitative alternating dimer chain check (Fable 5.2 audit):
        # 2-site dimers (J = 1.5 meV) linked by J' = 0.2 meV vs exact 8-site periodic alternating chain ED
        temps_alt = np.array([60.0, 25.0, 10.0], dtype=np.float64)
        dimer_th = eq.SectorResolvedThermalSolver(
            eq.SectorDecomposition.from_u1_sz(
                eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=2, bc_x="open", J=1.5, metadata={"energy_unit": "meV"})
            )
        ).solve(temps_alt, method="exact_sector_lehmann", include_van_vleck=False)
        cpt_alt = eq.cluster_perturbation_susceptibility(
            dimer_th, [([1.0], 0.2), ([-1.0], 0.2)], g_tensor=2.0
        )
        # Build exact 8-site periodic alternating chain H = sum_{k=0..3} [1.5 S_{2k}.S_{2k+1} + 0.2 S_{2k+1}.S_{2k+2}]
        sx = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
        sy = np.array([[0.0, -0.5j], [0.5j, 0.0]], dtype=np.complex128)
        sz = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.float64)
        id2 = np.eye(2, dtype=np.complex128)

        def site_op8(op2: np.ndarray, idx: int) -> np.ndarray:
            out = np.array([[1.0 + 0.0j]])
            for s_i in range(8):
                out = np.kron(out, op2 if s_i == idx else id2)
            return out

        s_ops8 = [(site_op8(sx, i), site_op8(sy, i), site_op8(sz, i)) for i in range(8)]
        h_alt8 = np.zeros((256, 256), dtype=np.complex128)
        mz_tot8 = np.zeros((256, 256), dtype=np.complex128)
        for i in range(8):
            j_bond = 1.5 if (i % 2 == 0) else 0.2
            j_next = (i + 1) % 8
            for c_a in range(3):
                h_alt8 += j_bond * (s_ops8[i][c_a] @ s_ops8[j_next][c_a])
            mz_tot8 += 2.0 * s_ops8[i][2]
        ew8, ev8 = np.linalg.eigh(h_alt8)
        mz2_diag8 = np.real(np.diag(mz_tot8)) ** 2
        mz2_eig8 = np.real(np.einsum("im,im->m", np.conj(ev8), mz2_diag8[:, None] * ev8))
        betas_alt = 1.0 / (eq.KB_MEV_PER_K * temps_alt)
        chi_ed8 = np.zeros_like(temps_alt)
        for ti, bt in enumerate(betas_alt):
            w8 = np.exp(-bt * (ew8 - ew8[0]))
            w8 /= np.sum(w8)
            chi_ed8[ti] = eq.CHI_ION_MEV_TO_EMU_PER_MOL * bt * float(np.sum(w8 * mz2_eig8)) / 8.0
        rel_err_cpt = np.abs(cpt_alt.chi_cpt_q0_iso_emu_per_mol - chi_ed8) / chi_ed8
        self.assertLess(float(np.max(rel_err_cpt)), 2.5e-3)

        # 2. 2nd-order Schrieffer-Wolff residual perturbation & dressed observable pullback
        h0 = np.diag([0.0, 0.2, 4.0, 4.5]).astype(np.complex128)
        v = np.array(
            [
                [0.0, 0.05, 0.25, -0.15j],
                [0.05, 0.0, 0.18j, 0.22],
                [0.25, -0.18j, 0.0, 0.10],
                [0.15j, 0.22, 0.10, 0.0],
            ],
            dtype=np.complex128,
        )
        obs_z = np.array(
            [
                [1.0, 0.0, 0.8, 0.0],
                [0.0, -1.0, 0.0, 0.7],
                [0.8, 0.0, 0.5, 0.0],
                [0.0, 0.7, 0.0, -0.5],
            ],
            dtype=np.complex128,
        )
        pr = eq.project_residual_perturbation(h0, v, keep_dim=2, observables={"Oz": obs_z})
        self.assertEqual(pr.stage_kind, eq.StageKind.SUBSPACE_PROJECTION)
        self.assertFalse(pr.is_exact)
        self.assertTrue(
            np.allclose(
                pr.dressed_subspace_isometry.conj().T @ pr.dressed_subspace_isometry,
                np.eye(2),
                atol=1.0e-12,
            )
        )
        self.assertLess(pr.spectrum_max_err_2nd, 0.03 * pr.spectrum_max_err_1st)
        self.assertLess(pr.observable_ground_errors_2nd["Oz"], 0.05 * pr.observable_ground_errors_1st["Oz"])

        # Refuse cutting across a degenerate ground doublet (keep_dim = 1 when E_0 == E_1)
        h0_deg = np.diag([0.0, 0.0, 3.0]).astype(np.complex128)
        with self.assertRaises(eq.ProjectionRefusalError):
            eq.project_residual_perturbation(h0_deg, np.zeros((3, 3), dtype=np.complex128), keep_dim=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
