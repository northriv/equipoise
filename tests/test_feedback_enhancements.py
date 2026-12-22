# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Falsifiable unit and cross-solver verification tests for the upstream enhancements:
  1. Small-rate nullspace conditioning in `RateEquationEngine.solve_steady_state` and
     `_solve_liouvillian_steady_state` (`open_system.py`);
  2. Public snapshot sampling in `PyrochloreSpinIceModel.run_cmc` (`spin_ice.py`) audited
     against exact 2^16 Boltzmann enumeration via `batch_zscore`;
  3. LSWT annihilation magnetic-moment weights (`moment_structure_weights_minus_muB2`) KMS
     detailed balance, 3-way single-spin Zeeman cross-solver parity (`single_ion` + real-space
     dipole vs `evaluate_lswt_stray_field_t1_rate` `M_sub=1` & `M_sub=2` vs closed-form analytic),
     and chiral Halbach one-sided cancellation (`lswt.py`, `resonance.py`);
  4. Two-point magnetic-gradient singlet-triplet evanescent kernels (`d^-6`, `2x` dipole
     anisotropy, quadratic `finite_bond` -> `gradient` convergence, multi-layer depth form
     factor, and Pearl/London screening) (`resonance.py`, `superconducting_nambu.py`);
  5. Finite-frequency Nambu-Gor'kov dynamic spin susceptibility (`compute_nambu_dynamic_spin_susceptibility`):
     static/slope parity, causality-preserving symmetry reduction, raw dissipative positivity,
     `s+-` vs `s++` sub-gap spin resonance, and triplet / Stoner refusals (`superconducting_nambu.py`).
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import (
    fluctuation_pairing as fp,
    lswt,
    open_system,
    resonance,
    single_ion,
    spin_ice,
    superconducting_nambu as sn,
    units,
)
from equipoise.verification import assert_falsifiable, batch_zscore, within, worst


class TestRateEquationSmallRateConditioning(unittest.TestCase):
    def test_ultra_small_physical_rate_matches_exact_boltzmann_and_refuses_zero(self) -> None:
        # Three-level unpumped system with energies (0, 5, 15) meV at T = 30 K and k0 = 1e-22 s^-1
        # (well below float64 machine epsilon relative to the unit normalization row 1^T).
        e_meV = np.array([0.0, 5.0, 15.0], dtype=np.float64)
        t_k = 30.0
        beta = 1.0 / (units.KB_MEV_PER_K * t_k)
        boltz = np.exp(-beta * e_meV)
        boltz /= float(np.sum(boltz))

        spec = {
            "unit": "meV",
            "detailed_balance_convention": "strict_manifold",
            "levels": {
                "g": {"manifold": {"g0": 0.0}, "A_rad": 0.0},
                "e1": {"manifold": {"e10": 5.0}, "A_rad": 0.0},
                "e2": {"manifold": {"e20": 15.0}, "A_rad": 0.0},
            },
            "pump": {},
            "transfers": [
                {
                    "from": "e1",
                    "to": "g",
                    "law": "constant",
                    "rate": 1.0e-22,
                    "reverse": {"detailed_balance": True},
                },
                {
                    "from": "e2",
                    "to": "e1",
                    "law": "constant",
                    "rate": 2.0e-22,
                    "reverse": {"detailed_balance": True},
                },
            ],
        }
        eng = eq.RateEquationEngine(spec)
        res = eng.solve_steady_state(t_k)
        pops = np.asarray(res["populations"], dtype=np.float64)
        err = float(np.max(np.abs(pops - boltz)))

        self.assertTrue(within(err, 1.0e-11))
        self.assertTrue(within(float(res["max_flux_conservation_error"]), 1.0e-11))

        # Negative control: unscaled lstsq collapses ultra-small rates to uniform 1/3
        uniform_pops = np.full(3, 1.0 / 3.0, dtype=np.float64)
        assert_falsifiable(
            lambda p: within(float(np.max(np.abs(p - boltz))), 1.0e-11),
            pops,
            uniform_pops,
            what="small-rate steady state vs uniform collapse",
        )

        # Identically zero multi-level generator has no unique steady state -> must refuse
        spec_zero = {
            "unit": "meV",
            "levels": {
                "g": {"manifold": {"g0": 0.0}, "A_rad": 0.0},
                "e1": {"manifold": {"e10": 5.0}, "A_rad": 0.0},
            },
            "pump": {},
            "transfers": [{"from": "e1", "to": "g", "law": "constant", "rate": 0.0}],
        }
        eng_zero = eq.RateEquationEngine(spec_zero)
        with self.assertRaises(eq.SolverRefusalError):
            eng_zero.solve_steady_state(t_k)

    def test_liouvillian_steady_state_survives_tiny_scale_and_refuses_zero(self) -> None:
        # 2-level thermal amplitude-damping Liouvillian scaled by 1e-22:
        #   L |rho> = gamma_dn * D[sigma_-](rho) + gamma_up * D[sigma_+](rho)
        g_dn = 3.0e-22
        g_up = 1.0e-22
        # Basis order (rho_00, rho_01, rho_10, rho_11) -> exact steady state (3/4, 0, 0, 1/4)
        l_mat = np.array(
            [
                [-g_up, 0.0, 0.0, +g_dn],
                [0.0, -0.5 * (g_dn + g_up), 0.0, 0.0],
                [0.0, 0.0, -0.5 * (g_dn + g_up), 0.0],
                [+g_up, 0.0, 0.0, -g_dn],
            ],
            dtype=np.complex128,
        )
        rho_vec = open_system._solve_liouvillian_steady_state(l_mat)
        expected = np.array([g_dn / (g_dn + g_up), 0.0, 0.0, g_up / (g_dn + g_up)], dtype=np.complex128)
        err = float(np.max(np.abs(rho_vec - expected)))
        self.assertTrue(within(err, 1.0e-11))

        assert_falsifiable(
            lambda v: within(float(np.max(np.abs(v - expected))), 1.0e-11),
            rho_vec,
            np.array([0.5, 0.0, 0.0, 0.5], dtype=np.complex128),
            what="tiny Liouvillian steady state vs maximally mixed collapse",
        )

        with self.assertRaises(eq.SolverRefusalError):
            open_system._solve_liouvillian_steady_state(np.zeros((4, 4), dtype=np.complex128))


class TestSpinIcePublicSnapshots(unittest.TestCase):
    def test_run_cmc_exposes_sampled_sigmas_matching_exact_enumeration(self) -> None:
        mod = spin_ice.PyrochloreSpinIceModel(lx=1, material_preset="nn_spin_ice")
        # Default snapshot_stride=0 returns None
        res_default = mod.run_cmc([3.0], n_therm=40, n_meas=80, use_cpp=False, seed=7)
        self.assertIsNone(res_default["sampled_sigmas_per_T"])

        # Public snapshot sampling across two temperatures (passed unsorted to verify descending alignment)
        res = mod.run_cmc(
            [2.0, 5.0],
            n_therm=300,
            n_meas=600,
            snapshot_stride=5,
            max_snapshots_per_T=80,
            seed=17,
        )
        self.assertEqual(res["temperatures_K"], [5.0, 2.0])
        snaps = res["sampled_sigmas_per_T"]
        self.assertIsNotNone(snaps)
        assert snaps is not None
        self.assertEqual(len(snaps), 2)
        for s_list in snaps:
            self.assertGreater(len(s_list), 20)
            self.assertLessEqual(len(s_list), 80)
            for s_arr in s_list:
                self.assertEqual(s_arr.dtype, np.int8)
                self.assertEqual(s_arr.shape, (16,))
                self.assertTrue(np.all(np.isin(s_arr, (-1, 1))))

        # Exact 2^16 = 65,536 Boltzmann enumeration for energy per spin at T = 5.0 K and T = 2.0 K
        ints = np.arange(1 << 16, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(16, dtype=np.uint32)[None, :]) & 1
        sig_all = np.where(bits == 0, 1.0, -1.0)
        e_all = 0.5 * np.einsum("mi,ij,mj->m", sig_all, mod.m_total_K, sig_all) - sig_all @ mod.h_zeeman_K
        e_min = float(np.min(e_all))

        for idx_t, t_val in enumerate(res["temperatures_K"]):
            w_ex = np.exp(-(e_all - e_min) / t_val)
            e_exact_per_spin = float(np.dot(w_ex, e_all) / np.sum(w_ex)) / 16.0

            sig_mat = np.asarray(snaps[idx_t], dtype=np.float64)
            e_snap_per_spin = (
                0.5 * np.einsum("mi,ij,mj->m", sig_mat, mod.m_total_K, sig_mat) - sig_mat @ mod.h_zeeman_K
            ) / 16.0
            # Group into 8 chronological blocks for standard-error batch z-score
            n_blk = 8
            trim = (e_snap_per_spin.size // n_blk) * n_blk
            blk_means = np.mean(e_snap_per_spin[:trim].reshape(n_blk, -1), axis=1)
            z_res = batch_zscore(blk_means, e_exact_per_spin)
            self.assertTrue(within(z_res["z"], 3.5), msg=f"T={t_val} K z={z_res}")
            assert_falsifiable(
                lambda b: within(batch_zscore(b, e_exact_per_spin)["z"], 3.5),
                blk_means,
                blk_means + 0.5,
                what=f"spin-ice snapshot energy vs exact at T={t_val} K",
            )


class TestLSWTMinusWeightsAndSingleIonStrayFieldBridge(unittest.TestCase):
    def test_lswt_moment_weights_minus_satisfy_kms_detailed_balance(self) -> None:
        # Non-centrosymmetric kagome FM + DM model has distinct omega_+(q) and omega_-(-q)
        mod, spin_dirs = lswt.build_kagome_ferromagnet_dm_lswt(J_fm_meV=1.5, Dm_z_meV=0.35, field_z_meV=0.8)
        q_pos = np.array([[0.45, 0.25, 0.0], [-0.30, 0.60, 0.0]], dtype=np.float64)
        q_neg = -q_pos
        t_k = 25.0
        beta = 1.0 / (units.KB_MEV_PER_K * t_k)

        sp_p = mod.solve_spectrum(q_pos, spin_dirs=spin_dirs, temperature_K=t_k)
        sp_m = mod.solve_spectrum(q_neg, spin_dirs=spin_dirs, temperature_K=t_k)

        w_plus_q = np.asarray(sp_p["moment_structure_weights_plus_muB2"], dtype=np.complex128)
        w_minus_mq = np.asarray(sp_m["moment_structure_weights_minus_muB2"], dtype=np.complex128)
        om_p_q = np.asarray(sp_p["omegas_meV"], dtype=np.float64)
        om_m_mq = np.asarray(sp_m["omegas_minus_meV"], dtype=np.float64)

        self.assertTrue(within(float(np.max(np.abs(om_p_q - om_m_mq))), 1.0e-11))
        # Exact KMS identity: W_M^{(-)}(-q)_{ab} == exp(-beta omega_+(q)) * W_M^{(+)}(+q)_{ba}
        kms_target = np.exp(-beta * om_p_q)[:, :, None, None] * np.swapaxes(w_plus_q, -1, -2)
        kms_err = float(np.max(np.abs(w_minus_mq - kms_target)))
        scale = float(np.max(np.abs(kms_target)))
        self.assertTrue(within(kms_err / max(scale, 1.0e-30), 1.0e-11))

        # Negative control: omitting the transpose violates chiral off-diagonal KMS sign
        wrong_untransposed = np.exp(-beta * om_p_q)[:, :, None, None] * w_plus_q
        assert_falsifiable(
            lambda target: within(float(np.max(np.abs(w_minus_mq - target))) / max(scale, 1.0e-30), 1.0e-11),
            kms_target,
            wrong_untransposed,
            what="KMS detailed balance transpose on chiral moment_structure_weights_minus_muB2",
        )

    def test_single_spin_zeeman_three_way_cross_solver_and_halbach_chirality(self) -> None:
        # Pure-spin Gd3+ (J = S = 7/2, L = 0, g = 2.0) in in-plane field B_x = 10 T at T = 0 K:
        # Cross-check 4 independent evaluations of NV 1/T_1 at standoff d = 3.5 A on a square lattice a = 4.0 A:
        #   1. Closed-form analytical 2D evanescent integral;
        #   2. `single_ion.solve_single_ion("Gd3+")` + real-space 2D dipole grid (`point_dipole_field_tensor_T_per_muB`);
        #   3. `evaluate_lswt_stray_field_t1_rate` on primitive M_sub=1 cell;
        #   4. `evaluate_lswt_stray_field_t1_rate` on doubled M_sub=2 rectangular supercell (2a x a).
        s_val = 3.5
        g_val = 2.0
        b_x_T = 10.0
        delta_e_meV = g_val * units.MUB_MEV_PER_T * b_x_T
        a_lat_A = 4.0
        d_A = 3.5
        sigma_meV = 0.45
        nv_axis = (0.0, 0.0, 1.0)
        sensor_g = 2.0028

        # Path 1: Closed-form analytic rate
        # At T = 0, W_{yy}^{(+)} = W_{zz}^{(+)} = g^2 S / 2 = 7.0 mu_B^2, W_{xx} = 0.
        # Fourier-time peak: S_perp(Delta E) = sqrt(2 pi) / sigma * W_perp.
        # Exact integral for nv_axis || z and S = diag(0, S_perp, S_perp):
        #   Gamma_1 = [9 * gamma_e^2 * mu_0^2 / (256 * pi * d^4)] * S_{2D, perp}.
        w_perp_muB2 = 0.5 * (g_val ** 2) * s_val
        s_fourier_peak_muB2_per_meV = (math.sqrt(2.0 * math.pi) / sigma_meV) * w_perp_muB2
        a_site_m2 = (a_lat_A * 1.0e-10) ** 2
        s2d_perp_SI = (units.MUB_J_PER_T ** 2) * resonance._HBAR_MEV_S_SI * s_fourier_peak_muB2_per_meV / a_site_m2
        gamma_e = sensor_g * units.MUB_J_PER_T / units.PLANCK_HBAR_J_S
        d_m = d_A * 1.0e-10
        rate_analytic = (9.0 * (gamma_e ** 2) * (resonance._MU0_SI ** 2) / (256.0 * math.pi * (d_m ** 4))) * s2d_perp_SI

        # Path 2: Independent `single_ion` Gd3+ solver + 2D real-space point-dipole Parseval integral
        ion_res = single_ion.solve_single_ion(single_ion.SingleIonSpec(shell="Gd3+", g_spin=2.0))
        mod_ion = ion_res.model
        h_tot = mod_ion.H_ion_meV - units.MUB_MEV_PER_T * b_x_T * mod_ion.Mx
        h_tot = 0.5 * (h_tot + h_tot.conj().T)
        ev_ion, vec_ion = np.linalg.eigh(h_tot)
        ev_ion -= float(ev_ion[0])
        m_eig = [vec_ion.conj().T @ op @ vec_ion for op in (mod_ion.Mx, mod_ion.My, mod_ion.Mz)]
        # Connected fluctuation operators dM_a = M_a - <0|M_a|0> I (excludes static Bragg moment at w = 0)
        dm_eig = [m_op - float(np.real(m_op[0, 0])) * np.eye(ev_ion.size, dtype=np.complex128) for m_op in m_eig]
        # T = 0 Lehmann tensor S_M^{ab}(omega = Delta E) in Fourier-2pi convention
        de_n0 = ev_ion  # E_n - E_0
        g_w_fourier = (math.sqrt(2.0 * math.pi) / sigma_meV) * np.exp(-0.5 * (((delta_e_meV - de_n0) / sigma_meV) ** 2))
        s_ion_33 = np.zeros((3, 3), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                # <0|dM_a|n><n|dM_b|0> = conj(dM_a[n, 0]) * dM_b[n, 0]
                s_ion_33[a, b] = np.sum(np.conj(dm_eig[a][:, 0]) * dm_eig[b][:, 0] * g_w_fourier)

        # Real-space 2D Parseval integral: (1 / A_site) int d^2 r_par Tr[P_perp G(r_par, d) S_M G(r_par, d)^T]
        # Vectorized evaluation of the exact point-dipole tensor (audited against point_dipole_field_tensor_T_per_muB)
        r_max_A = 40.0
        n_r = 161
        r_ax = np.linspace(-r_max_A, r_max_A, n_r, dtype=np.float64)
        dr_A = float(r_ax[1] - r_ax[0])
        rx_g, ry_g = np.meshgrid(r_ax, r_ax, indexing="ij")
        r_vecs = np.column_stack([rx_g.reshape(-1), ry_g.reshape(-1), np.full(rx_g.size, d_A, dtype=np.float64)])
        r_m = r_vecs * 1.0e-10
        r_norm = np.linalg.norm(r_m, axis=1)
        r_hat = r_m / r_norm[:, None]
        pref_dip = (resonance._MU0_SI * units.MUB_J_PER_T) / (4.0 * math.pi * (r_norm ** 3))
        g_all = pref_dip[:, None, None] * (3.0 * np.einsum("na,nb->nab", r_hat, r_hat) - np.eye(3)[None, :, :])
        # Verify vectorized dipole tensor matches resonance.point_dipole_field_tensor_T_per_muB at a sample point
        g_ref0 = resonance.point_dipole_field_tensor_T_per_muB(r_vecs[0])
        self.assertTrue(within(float(np.max(np.abs(g_all[0] - g_ref0))) / max(float(np.max(np.abs(g_ref0))), 1.0e-30), 1.0e-12))
        p_perp = np.diag([1.0, 1.0, 0.0])
        gs_all = np.einsum("nab,bc->nac", g_all, s_ion_33)
        gsg_all = np.einsum("nac,ndc->nad", gs_all, g_all)
        acc_real = float(np.sum(np.real(np.einsum("ad,nda->n", p_perp, gsg_all))))
        sb_real = ((dr_A * dr_A) / (a_lat_A * a_lat_A)) * resonance._HBAR_MEV_S_SI * acc_real
        rate_single_ion_real = 0.5 * (gamma_e ** 2) * sb_real

        # Path 3: LSWT M_sub = 1 primitive cell via `evaluate_lswt_stray_field_t1_rate`
        m1 = lswt.LinearSpinWaveModel(
            1,
            [],
            sublattice_positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            spin_lengths=[s_val],
            g_tensors=np.array([g_val * np.eye(3)], dtype=np.float64),
            eff_field_meV=[delta_e_meV, 0.0, 0.0],
            lattice_vectors=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64),
            label="decoupled_1site",
        )
        res_m1 = eq.evaluate_lswt_stray_field_t1_rate(
            m1,
            np.array([[1.0, 0.0, 0.0]]),
            standoff_distance_angstrom=d_A,
            probe_omega_meV=delta_e_meV,
            lattice_scale_angstrom=a_lat_A,
            temperature_K=0.0,
            sigma_magnon_meV=sigma_meV,
            n_q_1bz=16,
            nv_axis=nv_axis,
            sensor_g_factor=sensor_g,
            q_cutoff_factor=12.0,
            max_umklapp_shell=10,
        )

        # Path 4: LSWT M_sub = 2 rectangular supercell (2a x a) -> must be supercell-invariant
        m2 = lswt.LinearSpinWaveModel(
            2,
            [],
            sublattice_positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
            spin_lengths=[s_val, s_val],
            g_tensors=np.array([g_val * np.eye(3), g_val * np.eye(3)], dtype=np.float64),
            eff_field_meV=[delta_e_meV, 0.0, 0.0],
            lattice_vectors=np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64),
            label="decoupled_2site_supercell",
        )
        res_m2 = eq.evaluate_lswt_stray_field_t1_rate(
            m2,
            np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            standoff_distance_angstrom=d_A,
            probe_omega_meV=delta_e_meV,
            lattice_scale_angstrom=a_lat_A,
            temperature_K=0.0,
            sigma_magnon_meV=sigma_meV,
            n_q_1bz=18,
            nv_axis=nv_axis,
            sensor_g_factor=sensor_g,
            q_cutoff_factor=12.0,
            max_umklapp_shell=12,
        )

        err_ion = abs(rate_single_ion_real - rate_analytic) / rate_analytic
        err_m1 = abs(res_m1["rate_per_s"] - rate_analytic) / rate_analytic
        err_m2 = abs(res_m2["rate_per_s"] - rate_analytic) / rate_analytic
        err_sc = abs(res_m2["rate_per_s"] - res_m1["rate_per_s"]) / rate_analytic

        self.assertTrue(within(worst(err_ion, err_m1, err_m2, err_sc), 3.0e-3))
        self.assertGreaterEqual(res_m1["min_q_integrand_raw"], -1.0e-18)
        self.assertGreaterEqual(res_m2["min_q_integrand_raw"], -1.0e-18)

        # Negative control: forgetting the 2*pi unit_area -> fourier_2pi bridge fails by 2*pi (~6.28x)
        wrong_2pi_rate = res_m1["rate_per_s"] / (2.0 * math.pi)
        assert_falsifiable(
            lambda r: within(abs(r - rate_analytic) / rate_analytic, 3.0e-3),
            res_m1["rate_per_s"],
            wrong_2pi_rate,
            what="LSWT unit_area vs fourier_2pi 2*pi normalization bridge",
        )

        # Chiral Halbach single-wavevector check: q = (0, +0.4) A^-1 with M_0 || +x
        # Constructive on upper surface_side=+1, exact zero on lower surface_side=-1
        q_single = np.array([[0.0, 0.4]], dtype=np.float64)
        spec_1q = m1.solve_spectrum(np.array([[0.0, 0.4 * a_lat_A, 0.0]]), spin_dirs=np.array([[1.0, 0.0, 0.0]]), temperature_K=0.0)
        w_1q = np.asarray(spec_1q["moment_structure_weights_plus_muB2"][:, 0], dtype=np.complex128)  # (1, 3, 3)
        r_upper = eq.nv_stray_field_t1_rate(
            q_single,
            w_1q,
            d_A,
            nv_axis=nv_axis,
            sqw_is_magnetic_moment_meV_inv=True,
            sqw_frequency_convention="unit_area",
            site_area_angstrom2=a_lat_A * a_lat_A,
            dq_area_inv_angstrom2=0.01,
            surface_side=+1,
        )
        r_lower = eq.nv_stray_field_t1_rate(
            q_single,
            w_1q,
            d_A,
            nv_axis=nv_axis,
            sqw_is_magnetic_moment_meV_inv=True,
            sqw_frequency_convention="unit_area",
            site_area_angstrom2=a_lat_A * a_lat_A,
            dq_area_inv_angstrom2=0.01,
            surface_side=-1,
        )
        self.assertGreater(r_upper["rate_per_s"], 0.0)
        self.assertTrue(within(r_lower["rate_per_s"] / r_upper["rate_per_s"], 1.0e-14))


class TestSingletTripletGradientAndPearlKernels(unittest.TestCase):
    def test_d_minus_6_scaling_anisotropy_finite_bond_and_multilayer(self) -> None:
        d_list = [3.0, 4.5, 6.0]
        res_z = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            d_list,
            transition_dipole_angstrom=(0.0, 0.0, 0.42),
            n_q_axis=121,
            q_cutoff_factor=14.0,
        )
        self.assertTrue(within(res_z["max_relative_error"], 2.5e-3))
        self.assertTrue(within(abs(res_z["fitted_power_law_exponent"] + 6.0), 1.0e-2))

        # Exact 2.0x out-of-plane vs in-plane dipole anisotropy
        res_x = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [4.0],
            transition_dipole_angstrom=(0.42, 0.0, 0.0),
            n_q_axis=121,
            q_cutoff_factor=14.0,
        )
        res_z4 = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [4.0],
            transition_dipole_angstrom=(0.0, 0.0, 0.42),
            n_q_axis=121,
            q_cutoff_factor=14.0,
        )
        aniso_ratio = float(res_z4["rates_per_s"][0] / res_x["rates_per_s"][0])
        self.assertTrue(within(abs(aniso_ratio - 2.0), 2.5e-3))
        assert_falsifiable(
            lambda r: within(abs(r - 2.0), 2.5e-3),
            aniso_ratio,
            1.0,
            what="out-of-plane vs in-plane gradient transition-dipole anisotropy",
        )

        # Quadratic O((r_0 / d)^2) convergence of finite_bond to gradient
        r_big = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [4.0], transition_dipole_angstrom=(0.0, 0.0, 0.74), kernel_mode="finite_bond", n_q_axis=101
        )
        r_half = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [4.0], transition_dipole_angstrom=(0.0, 0.0, 0.37), kernel_mode="finite_bond", n_q_axis=101
        )
        rel_big = float(r_big["max_relative_error"])
        rel_half = float(r_half["max_relative_error"])
        self.assertGreater(rel_big, 0.0)
        self.assertTrue(within(abs((rel_big / rel_half) - 4.0), 0.35))

        # Multi-layer (n_q, 2, 2) anti-phase mode vanishes at delta_z = 0 and activates at delta_z > 0
        q_ax = np.linspace(-2.0, 2.0, 25, dtype=np.float64)
        dq = float(q_ax[1] - q_ax[0])
        qx, qy = np.meshgrid(q_ax, q_ax, indexing="ij")
        q_grid = np.column_stack([qx.reshape(-1), qy.reshape(-1)])
        anti_phase = np.broadcast_to(np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128), (q_grid.shape[0], 2, 2))
        r_coplanar = eq.stray_field_singlet_triplet_gradient_rate(
            q_grid,
            anti_phase,
            standoff_distance_angstrom=3.5,
            layer_depths_angstrom=(0.0, 0.0),
            dq_area_inv_angstrom2=dq * dq,
        )
        r_bilayer = eq.stray_field_singlet_triplet_gradient_rate(
            q_grid,
            anti_phase,
            standoff_distance_angstrom=3.5,
            layer_depths_angstrom=(0.0, 2.5),
            dq_area_inv_angstrom2=dq * dq,
        )
        self.assertGreaterEqual(r_coplanar["min_q_integrand_raw"], -1.0e-30)
        self.assertGreaterEqual(r_bilayer["min_q_integrand_raw"], -1.0e-30)
        self.assertTrue(within(r_coplanar["rate_per_s"], 1.0e-25))
        self.assertGreater(r_bilayer["rate_per_s"], 0.0)

    def test_pearl_screening_length_and_meissner_suppression(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0)
        kern = fp.hubbard_kernel([0], U=-2.6)
        bdg = sn.run_nambu_bdg(wtb, kern, kT=0.04, nk=24, density=0.85, channel="singlet", pairing_source="bare")
        self.assertTrue(bdg.superconducting)

        st = sn.compute_superfluid_stiffness(bdg)
        pl = eq.compute_pearl_and_london_lengths(bdg, layer_thickness_angstrom=6.5)
        self.assertTrue(math.isfinite(pl.pearl_lambda_angstrom))
        self.assertTrue(math.isfinite(pl.london_lambda_3d_nm))

        # Exact analytical relation: Lambda_Pearl = hbar^2 / (2 mu_0 e^2 J_s) and lambda_L = sqrt(Lambda_Pearl d / 2)
        js_J = st.phase_stiffness_isotropic * units.energy_to_mev(1.0, bdg.energy_unit) * units.MEV_TO_J
        expected_pearl_A = (
            (units.PLANCK_HBAR_J_S ** 2) / (2.0 * resonance._MU0_SI * (units.EV_TO_J ** 2) * js_J)
        ) * 1.0e10
        expected_london_nm = math.sqrt(0.5 * (expected_pearl_A * 1.0e-10) * (6.5e-10)) * 1.0e9
        self.assertTrue(within(abs(pl.pearl_lambda_angstrom - expected_pearl_A) / expected_pearl_A, 1.0e-12))
        self.assertTrue(within(abs(pl.london_lambda_3d_nm - expected_london_nm) / expected_london_nm, 1.0e-12))
        self.assertEqual(pl.to_dict()["layer_thickness_angstrom"], 6.5)

        # Pearl filter suppresses long-wavelength d >> Lambda_Pearl and is transparent at d << Lambda_Pearl
        r_unscr_far = eq.evaluate_uncorrelated_2d_sheet_gradient_rate([200.0], n_q_axis=81)["rates_per_s"][0]
        r_scr_far = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [200.0], pearl_lambda_angstrom=10.0, n_q_axis=81
        )["rates_per_s"][0]
        r_unscr_near = eq.evaluate_uncorrelated_2d_sheet_gradient_rate([3.0], n_q_axis=81)["rates_per_s"][0]
        r_scr_near = eq.evaluate_uncorrelated_2d_sheet_gradient_rate(
            [3.0], pearl_lambda_angstrom=1.0e5, n_q_axis=81
        )["rates_per_s"][0]
        self.assertLess(r_scr_far / r_unscr_far, 0.05)
        self.assertTrue(within(abs(r_scr_near / r_unscr_near - 1.0), 1.0e-3))


class TestDynamicNambuSpinSusceptibility(unittest.TestCase):
    def test_static_slope_symmetry_causality_and_refusals(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.15, t_perp=0.4)
        kern = fp.hubbard_kernel([0, 1], U=1.2)
        delta_const = np.broadcast_to(np.diag([0.15, -0.15]).astype(np.complex128), (12, 12, 2, 2)).copy()
        bdg = sn.run_nambu_bdg(
            wtb,
            None,
            kT=0.05,
            nk=12,
            mu=-0.2,
            channel="singlet",
            pairing_source="fixed_gap",
            fixed_delta_k=delta_const,
        )

        # 1. Static Matsubara omega = 0 matches nambu_spin_susceptibility_and_slope to machine precision
        ref_stat = sn.nambu_spin_susceptibility_and_slope(
            bdg, kern, eta=0.08, kernel_type="lorentzian", reduce_symmetry=True, use_cpp=False
        )
        dyn_stat = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg, kern, omegas=(0.0,), imaginary_frequency=True, reduce_symmetry=True
        )
        err_x0 = float(np.max(np.abs(dyn_stat.x0[0] - ref_stat["x0"])))
        err_cs = float(np.max(np.abs(dyn_stat.chi_spin[0] - ref_stat["chi_spin"])))
        self.assertTrue(within(worst(err_x0, err_cs), 1.0e-12))

        # 2. Low-frequency Lorentzian slope Im chi_0(q, w0 + i eta) / w0 matches y0
        w0 = 1.0e-4
        dyn_slope = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg, None, omegas=(w0,), eta=0.08, reduce_symmetry=True
        )
        him_w0 = 0.5 * (dyn_slope.x0[0] - np.conj(np.swapaxes(dyn_slope.x0[0], -1, -2))) / (1.0j * w0)
        slope_rel = float(np.max(np.abs(him_w0 - ref_stat["y0"]))) / max(float(np.max(np.abs(ref_stat["y0"]))), 1.0e-12)
        self.assertTrue(within(slope_rel, 1.0e-4))

        # 3. Causality-preserving symmetry reduction matches unreduced calculation across full BZ
        dyn_red = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg, kern, omegas=(0.22,), eta=0.06, reduce_symmetry=True
        )
        dyn_full = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg, kern, omegas=(0.22,), eta=0.06, reduce_symmetry=False
        )
        sym_err = float(np.max(np.abs(dyn_red.chi_spin - dyn_full.chi_spin)))
        self.assertTrue(within(sym_err, 1.0e-12))
        self.assertLess(dyn_red.n_q_computed, dyn_red.n_q_total)
        self.assertGreaterEqual(dyn_red.min_imag_eigenvalue_raw_x0, -1.0e-13)
        self.assertGreaterEqual(dyn_red.min_imag_eigenvalue_raw_chis, -1.0e-13)

        # Negative control: flipping +i eta -> -i eta on conjugated orbits breaks agreement
        wrong_branch = np.conj(dyn_red.chi_spin)
        assert_falsifiable(
            lambda arr: within(float(np.max(np.abs(arr - dyn_full.chi_spin))), 1.0e-12),
            dyn_red.chi_spin,
            wrong_branch,
            what="causality-preserving symmetry reduction",
        )

        # 4. Refusal on triplet channel
        k1_8 = np.arange(8, dtype=np.float64) / 8.0
        delta_trip = np.zeros((8, 8, 2, 2), dtype=np.complex128)
        for i1 in range(8):
            delta_trip[i1, :, :, :] = math.sin(2.0 * math.pi * k1_8[i1]) * np.eye(2, dtype=np.complex128)
        bdg_trip = sn.run_nambu_bdg(
            wtb,
            None,
            kT=0.05,
            nk=8,
            mu=-0.2,
            channel="triplet",
            pairing_source="fixed_gap",
            fixed_delta_k=delta_trip,
        )
        with self.assertRaises(fp.FluctuationPairingRefusal):
            eq.compute_nambu_dynamic_spin_susceptibility(bdg_trip, None, omegas=(0.1,), eta=0.05)

        # 5. Refusal on static Stoner instability (alpha_S >= 1)
        kern_unstable = fp.hubbard_kernel([0, 1], U=12.0)
        with self.assertRaises(fp.FluctuationPairingRefusal):
            eq.compute_nambu_dynamic_spin_susceptibility(bdg, kern_unstable, omegas=(0.1,), eta=0.05)

    def test_s_plus_minus_subgap_spin_resonance_exceeds_s_plus_plus(self) -> None:
        # Single-orbital nested square lattice with sign-reversing gap Delta(k) = (d0 / 2) (cos kx - cos ky)
        # (so Delta(k + Q) = -Delta(k) at Q = (pi, pi)) vs sign-preserving |Delta(k)| of identical gap magnitude:
        # At Q = (pi, pi) and sub-gap omega = 1.4 d0, Type-II spin coherence strongly enhances sign-reversing pairing.
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0)
        kern = fp.hubbard_kernel([0], U=2.0)
        nk = 16
        d0 = 0.25

        k_ax = np.arange(nk, dtype=np.float64) / float(nk)
        c1, c2 = np.meshgrid(np.cos(2.0 * math.pi * k_ax), np.cos(2.0 * math.pi * k_ax), indexing="ij")
        delta_spm = (0.5 * d0 * (c1 - c2))[:, :, None, None].astype(np.complex128)
        delta_spp = (0.5 * d0 * np.abs(c1 - c2))[:, :, None, None].astype(np.complex128)

        bdg_spm = sn.run_nambu_bdg(
            wtb, None, kT=0.02, nk=nk, mu=0.0, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=delta_spm
        )
        bdg_spp = sn.run_nambu_bdg(
            wtb, None, kT=0.02, nk=nk, mu=0.0, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=delta_spp
        )

        w_sub = 1.4 * d0
        q_pi = [(nk // 2, nk // 2)]
        dyn_spm = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg_spm, kern, omegas=(w_sub,), eta=0.04, q_indices=q_pi, refuse_stoner_instability=False
        )
        dyn_spp = eq.compute_nambu_dynamic_spin_susceptibility(
            bdg_spp, kern, omegas=(w_sub,), eta=0.04, q_indices=q_pi, refuse_stoner_instability=False
        )
        im_spm = float(np.real(dyn_spm.imag_chi_spin_density[0, nk // 2, nk // 2, 0, 0]))
        im_spp = float(np.real(dyn_spp.imag_chi_spin_density[0, nk // 2, nk // 2, 0, 0]))
        self.assertGreater(im_spm, 0.0)
        self.assertGreater(im_spp, 0.0)
        ratio = im_spm / im_spp
        self.assertGreater(ratio, 3.0)
        assert_falsifiable(
            lambda r: bool(math.isfinite(r) and r > 3.0),
            ratio,
            1.0 / ratio,
            what="s+- vs s++ sub-gap spin-resonance coherence enhancement",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
