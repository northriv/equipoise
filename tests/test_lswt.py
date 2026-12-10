# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.lab import SolverRefusalError, SpinModelSpec
from equipoise.lswt import (
    CrystalBond,
    LinearSpinWaveModel,
    build_kagome_3sublattice_crystal_lswt,
    build_square_neel_crystal_lswt,
    build_triangular_3sublattice_crystal_lswt,
    compare_triangular_uud_coplanar_zpe,
    run_lswt_experiment,
)
from equipoise.spin1 import Spin1HaldaneChain
from equipoise.units import MEV_TO_GHZ


class TestLinearSpinWaveTheory(unittest.TestCase):
    def test_guardrails_nonstationary_torque_and_nonbilinear_refusals(self) -> None:
        # 1. Fermionic, Toric Code, chiral kappa, and biquadratic Spin-1 models are deterministically refused
        for bad_spec in (
            SpinModelSpec(family="hubbard_1d", n_sites=6, U=4.0),
            SpinModelSpec(family="toric_code_2d", l1=3, l2=3),
            SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, kappa=0.15),
            SpinModelSpec(family="spin1_haldane_chain", l1=6, J=1.0, beta_bq=1.0 / 3.0),
        ):
            with self.assertRaises(SolverRefusalError) as ctx:
                LinearSpinWaveModel.from_spec(bad_spec)
            self.assertEqual(ctx.exception.structured["solver"], "lswt")

        # 2. Non-stationary reference spin configuration (nonzero torque ||S x h_mol|| != 0) is refused!
        sq_mod, _ = build_square_neel_crystal_lswt(J_meV=1.0, field_z_meV=1.5, spin_s=0.5)
        # Collinear Neel in non-zero transverse/axial mismatch or arbitrary tilted angle with net torque
        bad_dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        with self.assertRaises(SolverRefusalError) as ctx2:
            sq_mod.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=bad_dirs)
        self.assertIn("non-stationary", str(ctx2.exception))

    def test_exact_1magnon_ed_parity_triangular_xxz_dm_and_spin1_anisotropy(self) -> None:
        # 1. Bernu-12 Triangular XXZ + out-of-plane DM above saturation field: all 12 modes match exact ED!
        sp_tri = SpinModelSpec(
            family="triangular_2d",
            cluster_preset="bernu_12",
            J=1.0,
            Jz=1.35,
            Dm=(0.0, 0.0, 0.25),
            B_cubic=(0.0, 0.0, 8.0),
        )
        f_mod = sp_tri.to_frustrated_2d_model()
        e0_sat = f_mod.exact_u1_sector_ed(0)["energy"]
        sec1 = f_mod.exact_u1_sector_ed(1, k_lowest=12)
        ed_gaps = np.sort(np.asarray(sec1["lowest_eigenvalues"], dtype=np.float64) - e0_sat)

        lswt_tri = LinearSpinWaveModel.from_spec(sp_tri)
        up12 = np.tile([0.0, 0.0, 1.0], (12, 1))
        out_tri = lswt_tri.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=up12)
        w12 = np.sort(np.asarray(out_tri["omegas_meV"][0], dtype=np.float64))
        self.assertAlmostEqual(e0_sat, out_tri["lswt_ground_energy_per_cell_meV"], places=12)
        np.testing.assert_allclose(w12, ed_gaps, atol=1.0e-12, rtol=1.0e-12)

        # 2. Spin-1 periodic chain with easy-axis single-ion anisotropy D = -0.6 in saturating field hz = 15:
        # Coherent-state renormalization kappa = 1 - 1/(2S) = 1/2 reproduces E0 AND all 5 1-magnon modes to < 10^-12!
        sp_s1 = SpinModelSpec(
            family="spin1_haldane_chain",
            l1=5,
            J=1.0,
            D_aniso=-0.6,
            hz=15.0,
            boundary="periodic",
        )
        s1_mod = Spin1HaldaneChain(n_sites=5, J=1.0, D=-0.6, hz=15.0, bc="periodic")
        eigs_s1 = np.linalg.eigvalsh(s1_mod.build_mpo().to_dense_matrix())
        lswt_s1 = LinearSpinWaveModel.from_spec(sp_s1)
        out_s1 = lswt_s1.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=np.tile([0.0, 0.0, 1.0], (5, 1)))
        w_s1 = np.sort(np.asarray(out_s1["omegas_meV"][0], dtype=np.float64))
        self.assertAlmostEqual(float(eigs_s1[0]), out_s1["lswt_ground_energy_per_cell_meV"], places=12)
        np.testing.assert_allclose(w_s1, eigs_s1[1:6] - eigs_s1[0], atol=1.0e-12, rtol=1.0e-12)

        # 3. For Spin-1/2, single-ion quadratic anisotropy (S^z)^2 = 1/4 I has kappa = 1 - 1/(2*0.5) = 0 (no bogus gap!)
        mod_half = LinearSpinWaveModel(
            num_sublattices=1,
            bonds=[],
            spin_lengths=0.5,
            onsite_anisotropy_meV=np.diag([0.0, 0.0, -2.5]),
            eff_field_meV=(0.0, 0.0, 3.0),
        )
        out_half = mod_half.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=np.array([[0.0, 0.0, 1.0]]))
        self.assertAlmostEqual(out_half["omegas_meV"][0][0], 3.0, places=13)

    def test_anderson_2d_square_afm_and_1d_mermin_wagner_contraction_guardrail(self) -> None:
        # 1. Anderson (1952) 2D Square Spin-1/2 AFM zero-point energy (-0.65795 J) & m_stag (~0.3034)
        sq_mod, sq_dirs = build_square_neel_crystal_lswt(J_meV=1.0, spin_s=0.5)
        b1 = np.array([math.pi, math.pi, 0.0])
        b2 = np.array([math.pi, -math.pi, 0.0])
        u_f = (np.arange(48) + 0.5) / 48.0
        q_sq = np.array([x * b1 + y * b2 for x in u_f for y in u_f], dtype=np.float64)
        res_sq = sq_mod.solve_spectrum(q_sq, spin_dirs=sq_dirs)
        self.assertTrue(res_sq["dynamically_stable"])
        self.assertTrue(res_sq["one_over_s_order_valid"])
        self.assertLess(res_sq["max_paraunitary_residual"], 1.0e-12)
        self.assertAlmostEqual(res_sq["lswt_ground_energy_per_spin_meV"], -0.65795, delta=2.0e-4)
        self.assertAlmostEqual(res_sq["ordered_spin_length_t0"][0], 0.3034, delta=7.0e-3)

        # 2. 1D Spin-1/2 Heisenberg AFM chain: E_LSWT/N -> -(3/4 - 1/pi) J = -0.431690 J,
        # while logarithmic IR divergence triggers Delta S >= S (one_over_s_order_valid == False)!
        j_mat = np.eye(3, dtype=np.float64)
        chain_afm = LinearSpinWaveModel(
            num_sublattices=2,
            bonds=[
                CrystalBond(0, 1, np.array([1.0, 0.0, 0.0]), j_mat),
                CrystalBond(0, 1, np.array([-1.0, 0.0, 0.0]), j_mat),
            ],
            spin_lengths=0.5,
            sublattice_positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            label="chain_1d_afm",
        )
        n_q = 400
        q_1d = np.zeros((n_q, 3), dtype=np.float64)
        q_1d[:, 0] = (np.arange(n_q, dtype=np.float64) + 0.5) * (math.pi / float(n_q))
        res_1d = chain_afm.solve_spectrum(q_1d, spin_dirs=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]))
        self.assertAlmostEqual(res_1d["lswt_ground_energy_per_spin_meV"], -(0.75 - 1.0 / math.pi), delta=5.0e-4)
        self.assertFalse(res_1d["one_over_s_order_valid"])
        self.assertTrue(any("Delta S >= S" in w for w in res_1d["warnings"]))

    def test_triangular_13_quantum_order_by_disorder_kagome_flat_band_and_esr(self) -> None:
        # 1. Chubukov-Golosov quantum ZPE selection of collinear uud over continuous coplanar manifold at h = 3 J S
        obd = compare_triangular_uud_coplanar_zpe(J_meV=1.0, spin_s=0.5, n_q_grid=18)
        self.assertLess(obd["classical_energy_spread_meV"], 1.0e-13)
        self.assertTrue(obd["collinear_uud_selected_by_quantum_zpe"])
        self.assertGreater(obd["zpe_stabilization_gain_meV"], 0.002)
        max_coplanar_e = max(p["lswt_energy_per_spin_meV"] for p in obd["manifold_scan"])
        self.assertGreater(max_coplanar_e - obd["uud_lswt_energy_per_spin_meV"], 0.020)

        # 2. Kagome q=0 120-degree coplanar state exhibits an exact flat zero-energy weathervane band across the BZ
        kag_mod, kag_dirs = build_kagome_3sublattice_crystal_lswt(J_meV=1.0, Dm_z_meV=0.0, field_z_meV=0.0)
        q_test = np.array([[0.25, 0.4, 0.0], [1.1, 0.7, 0.0], [2.0, -0.5, 0.0]], dtype=np.float64)
        kag_out = kag_mod.solve_spectrum(q_test, spin_dirs=kag_dirs)
        lowest_band = np.asarray(kag_out["omegas_meV"], dtype=np.float64)[:, 0]
        np.testing.assert_allclose(lowest_band, 0.0, atol=1.0e-6)

        # 3. INS transverse sum rule & Larmor q = 0 ESR resonance on canted 2D Square AFM (Kohn/Larmor theorem:
        # for isotropic Heisenberg exchange J S_i . S_j - h sum S_i^z, [H_exch, S_tot] = 0 so the ESR-active q = 0
        # uniform precession mode sits at exact Larmor frequency omega_ESR == h!)
        h_larmor = 1.8
        sq_cant, cant_dirs = build_square_neel_crystal_lswt(J_meV=1.0, field_z_meV=h_larmor, spin_s=0.5)
        esr = sq_cant.solve_esr_afmr_modes(spin_dirs=cant_dirs, rf_polarization=(1.0, 0.0, 0.0))
        self.assertEqual(len(esr["active_modes"]), 1)
        self.assertAlmostEqual(esr["active_modes"][0]["frequency_meV"], h_larmor, places=10)
        self.assertAlmostEqual(esr["active_modes"][0]["frequency_GHz"], h_larmor * MEV_TO_GHZ, places=8)

        # 4. High-level run_lswt_experiment smoke check on JKGammaJ3
        sp_jkg = SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, J=-0.2, K=-1.0, Gamma=0.25, B_cubic=(5.0, 5.0, 5.0))
        exp_out = run_lswt_experiment(sp_jkg, n_q_path=15)
        self.assertTrue(exp_out["dynamically_stable"])
        self.assertGreater(exp_out["gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
