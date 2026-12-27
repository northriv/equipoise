# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & physics verification tests for `equipoise.superconducting_nambu`:
  1. BCS s-wave bifurcation, fixed-density conservation, variational condensation energy Delta F < 0,
     spectral sum rule, U-shaped STM DOS, and Yosida Knight shift K_s(T -> 0) -> 0;
  2. Nonlinear Matsubara Nambu-Eliashberg bifurcation at lambda_lin = 1, universal BCS ratio
     2 Delta(i w_0) / k_B T_c -> 2 pi / exp(gamma) = 3.5278, and repulsive bilayer Hubbard end-to-end run;
  3. C++20 vs pure-Python parity (< 1e-12), 0-ULP thread-count invariance, exact Delta = 0 parity with
     `fluctuation_pairing` / `fluctuation_nmr`, symmetry-reduction parity, and triplet NMR refusal;
  4. Three-way experimental smoking gun: isotropic s++ (Hebel-Slichter peak + U-gap) vs
     d_{x^2-y^2} (suppressed peak + V-shaped nodal DOS) vs bilayer s+- (suppressed peak + U-gap).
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
    fluctuation_instability as fi,
    fluctuation_nmr as fn,
    fluctuation_pairing as fp,
    superconducting_nambu as sn,
)

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]
except Exception:
    _cpp = None


class TestSuperconductingNambu(unittest.TestCase):
    def test_bcs_swave_bifurcation_condensation_yosida_and_sum_rules(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
        kern_att = fp.hubbard_kernel([0], U=-2.6)

        # Above T_c: lambda_BdG < 1 -> normal state
        bdg_hi = sn.run_nambu_bdg(
            wtb, kern_att, kT=0.45, nk=24, density=0.85, channel="singlet", pairing_source="bare"
        )
        self.assertFalse(bdg_hi.superconducting)
        self.assertTrue(bdg_hi.converged)
        self.assertIsNotNone(bdg_hi.linearized_eigenvalue)
        assert bdg_hi.linearized_eigenvalue is not None
        self.assertLess(bdg_hi.linearized_eigenvalue, 1.0)
        self.assertAlmostEqual(bdg_hi.max_gap, 0.0, places=12)

        # Well below T_c: superconducting, Delta F < 0, fixed density conserved, U-gap & Yosida -> 0
        bdg_lo = sn.run_nambu_bdg(
            wtb, kern_att, kT=0.04, nk=24, density=0.85, channel="singlet", pairing_source="bare"
        )
        self.assertTrue(bdg_lo.superconducting)
        self.assertTrue(bdg_lo.converged)
        self.assertTrue(bdg_lo.tc_claim_refused)
        self.assertGreater(bdg_lo.max_gap, 0.20)
        self.assertLess(bdg_lo.condensation_energy, -1.0e-3)
        self.assertAlmostEqual(bdg_lo.density, 0.85, places=8)
        self.assertLess(bdg_lo.pauli_symmetry_error, 1.0e-12)
        assert bdg_lo.symmetry_classification is not None
        self.assertEqual(bdg_lo.symmetry_classification["irrep"], "A1g")

        # Bogoliubov spectroscopy: spectral sum rule & U-shaped full gap + ARPES
        k_path = np.column_stack([np.linspace(0.0, 0.5, 16), np.zeros(16)])
        spec = sn.compute_superconducting_spectroscopy(bdg_lo, n_omega=301, eta=0.06, k_path=k_path)
        self.assertAlmostEqual(spec.spectral_sum_rule_per_spin, 1.0, delta=0.02)
        self.assertLess(spec.zero_bias_dos_ratio, 0.02)
        self.assertEqual(spec.gap_morphology, "full_gap_u_shaped")
        assert spec.arpes_a_kw is not None
        self.assertEqual(spec.arpes_a_kw.shape, (16, 301))

        # Yosida Knight shift vanishes exponentially at T << Delta_0
        nuc = fn.NuclearSite("Cu", gamma_MHz_per_T=11.285, couplings=[(0, (0, 0), 10.0)])
        nmr_lo = sn.superconducting_nmr_observables(bdg_lo, [nuc], kernel=None, energy_unit_eV=0.25)
        self.assertLess(nmr_lo["nuclei"][0]["yosida_knight_ratio"], 2.0e-3)

    def test_nonlinear_eliashberg_bifurcation_and_bcs_gap_ratio(self) -> None:
        # 1. Isotropic static BCS kernel with fixed Omega_cut: verify bifurcation & 2 Delta_0 / k_B T_c = 3.5278
        nf = 8
        weights = np.full(nf, 1.0 / nf, dtype=np.float64)
        lam_0 = 0.22  # V_0 * N(0) = 0.22
        om_cut = 24.0
        # Analytic BCS T_c for static kernel with cutoff om_cut: kT_c = (2 * exp(gamma) / pi) * om_cut * exp(-1 / lam_0)
        gamma_euler = 0.5772156649015329
        kt_c = (2.0 * math.exp(gamma_euler) / math.pi) * om_cut * math.exp(-1.0 / lam_0)

        # Just above T_c -> normal
        kt_above = 1.20 * kt_c
        n_ab = fi.matsubara_count_for_cutoff(kt_above, om_cut, n_min=4)
        k_ab = np.full((2 * n_ab, nf, nf), -lam_0, dtype=np.float64)
        res_ab = sn.solve_nonlinear_eliashberg(weights, k_ab, kT=kt_above, n_matsubara=n_ab, pairing_asymptote=-lam_0)
        self.assertFalse(res_ab.superconducting)
        self.assertLess(res_ab.linearized_eigenvalue, 1.0)

        # Deep below T_c -> 2 Delta_0 / k_B T_c -> 2 pi / exp(gamma) = 3.52775
        kt_deep = 0.15 * kt_c
        n_dp = fi.matsubara_count_for_cutoff(kt_deep, om_cut, n_min=4)
        k_dp = np.full((2 * n_dp, nf, nf), -lam_0, dtype=np.float64)
        res_dp = sn.solve_nonlinear_eliashberg(weights, k_dp, kT=kt_deep, n_matsubara=n_dp, pairing_asymptote=-lam_0)
        self.assertTrue(res_dp.superconducting)
        self.assertTrue(res_dp.converged)
        self.assertGreater(res_dp.linearized_eigenvalue, 1.0)
        bcs_ratio = 2.0 * res_dp.max_gap_omega0 / kt_c
        self.assertAlmostEqual(bcs_ratio, 2.0 * math.pi / math.exp(gamma_euler), delta=0.14)

        # 2. End-to-end repulsive bilayer Hubbard run_nonlinear_eliashberg + lifted BdG
        wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.85)
        kern2 = fp.hubbard_kernel([0, 1], U=2.4)
        ns2 = fp.normal_state(wtb2, nk=16, kT=0.05, density=1.7)
        nl_out = sn.run_nonlinear_eliashberg(ns2, kern2, n_matsubara=12, nk_fs=12, wtb=wtb2)
        self.assertTrue(nl_out["tc_claim_refused"])
        self.assertIsNotNone(nl_out["lifted_bdg"])
        self.assertTrue(nl_out["solution"].converged)

    def test_nambu_spin_response_cpp_python_parity_zero_ulp_and_normal_limit(self) -> None:
        # 1. Exact Delta = 0 parity with fluctuation_pairing.bare_susceptibility & fluctuation_nmr.bare_spin_spectral_slope
        wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.75)
        ns2 = fp.normal_state(wtb2, nk=12, kT=0.08, density=1.7)
        pb = fp.same_site_pairs(ns2.orbital_site_indices)
        eta_ref = 0.12
        bdg_zero = sn.run_nambu_bdg(
            wtb2,
            None,
            kT=0.08,
            nk=12,
            mu=ns2.mu,
            channel="singlet",
            pairing_source="fixed_gap",
            fixed_delta_k=np.zeros((12, 12, 2, 2), dtype=np.complex128),
        )
        x0_ref = fp.bare_susceptibility(ns2, pb).x0
        y0_ref = fn.bare_spin_spectral_slope(ns2, pb, eta=eta_ref)
        sc_lor = sn.nambu_spin_susceptibility_and_slope(
            bdg_zero, kernel=None, pairs=pb, eta=eta_ref, kernel_type="lorentzian", use_cpp=True
        )
        np.testing.assert_allclose(sc_lor["x0"], x0_ref, atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(sc_lor["y0"], y0_ref, atol=1.0e-12, rtol=1.0e-12)

        # 2. Finite bilayer s+- gap: C++ vs Python parity (< 1e-12), symmetry parity (< 1e-12), & 0-ULP thread invariance
        d_spm = np.zeros((12, 12, 2, 2), dtype=np.complex128)
        d_spm[..., 0, 1] = 0.25
        d_spm[..., 1, 0] = 0.25
        bdg_cpp = sn.run_nambu_bdg(
            wtb2, None, kT=0.07, nk=12, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_spm, use_cpp=True
        )
        bdg_py = sn.run_nambu_bdg(
            wtb2, None, kT=0.07, nk=12, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_spm, use_cpp=False
        )
        np.testing.assert_allclose(bdg_cpp.evals, bdg_py.evals, atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(bdg_cpp.phi_k, bdg_py.phi_k, atol=1.0e-12, rtol=1.0e-12)

        r_cpp = sn.nambu_spin_susceptibility_and_slope(
            bdg_cpp, pairs=pb, eta=0.10, kernel_type="gaussian", reduce_symmetry=True, use_cpp=True
        )
        r_py = sn.nambu_spin_susceptibility_and_slope(
            bdg_py, pairs=pb, eta=0.10, kernel_type="gaussian", reduce_symmetry=True, use_cpp=False
        )
        r_nosym = sn.nambu_spin_susceptibility_and_slope(
            bdg_cpp, pairs=pb, eta=0.10, kernel_type="gaussian", reduce_symmetry=False, use_cpp=True
        )
        np.testing.assert_allclose(r_cpp["x0"], r_py["x0"], atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(r_cpp["y0"], r_py["y0"], atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(r_cpp["x0"], r_nosym["x0"], atol=1.0e-12, rtol=1.0e-12)
        np.testing.assert_allclose(r_cpp["y0"], r_nosym["y0"], atol=1.0e-12, rtol=1.0e-12)

        if _cpp is not None and hasattr(_cpp, "set_max_threads"):
            prev_th = int(_cpp.get_max_threads()) if hasattr(_cpp, "get_max_threads") else 0
            try:
                _cpp.set_max_threads(1)
                r1 = sn.nambu_spin_susceptibility_and_slope(bdg_cpp, pairs=pb, eta=0.10, use_cpp=True)
                _cpp.set_max_threads(4)
                r4 = sn.nambu_spin_susceptibility_and_slope(bdg_cpp, pairs=pb, eta=0.10, use_cpp=True)
                np.testing.assert_array_equal(r1["x0"], r4["x0"])
                np.testing.assert_array_equal(r1["y0"], r4["y0"])
            finally:
                _cpp.set_max_threads(prev_th)

        # 3. Spin-triplet NMR guardrail refusal
        bdg_trip = sn.run_nambu_bdg(
            wtb2, None, kT=0.07, nk=8, mu=ns2.mu, channel="triplet", pairing_source="fixed_gap", fixed_delta_k=np.zeros((8, 8, 2, 2))
        )
        nuc = fn.NuclearSite("O", gamma_MHz_per_T=5.772, couplings=[(0, (0, 0), 5.0)])
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx:
            sn.superconducting_nmr_observables(bdg_trip, [nuc])
        self.assertEqual(ctx.exception.structured["reason"], "triplet_d_vector_orientation_required")

    def test_three_way_hebel_slichter_and_stm_dos_smoking_gun(self) -> None:
        """
        Compares three canonical pairing states on 2D meshes:
          (a) Conventional s++ (attractive U): strong Hebel-Slichter peak + U-shaped full gap;
          (b) Unconventional d_{x^2-y^2} (NN exchange): suppressed peak + V-shaped nodal DOS;
          (c) Bilayer s+- (large-t_perp interlayer singlet): suppressed peak + U-shaped full gap.
        """
        nuc1 = fn.NuclearSite("Cu", gamma_MHz_per_T=11.285, couplings=[(0, (0, 0), 10.0)])
        nuc2 = fn.NuclearSite("Ni0", gamma_MHz_per_T=10.0, couplings=[(0, (0, 0), 10.0)])

        # (a) Isotropic s++ (attractive Hubbard U = -2.6, T_c ~ 0.20)
        wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
        kern_s = fp.hubbard_kernel([0], U=-2.6)
        cal_s = sn.calibrate_nambu_coupling_to_instability(
            wtb1, kern_s, kT_inst=0.20, nk=28, density=0.85, channel="singlet", pairing_source="bare"
        )
        scan_s = sn.scan_superconducting_temperature_evolution(
            wtb1,
            kern_s,
            kT_values=[0.22, 0.18, 0.16, 0.14, 0.10, 0.05],
            nuclei=[nuc1],
            nk=28,
            density=0.85,
            pairing_source="bare",
            vertex_scale=cal_s["vertex_scale"],
            eta_nmr=0.08,
        )
        self.assertTrue(scan_s["has_hebel_slichter_peak"])
        self.assertGreater(scan_s["hebel_slichter_peak_ratio"], 1.25)
        bdg_s_lo = sn.run_nambu_bdg(
            wtb1, kern_s, kT=0.04, nk=28, density=0.85, pairing_source="bare", vertex_scale=cal_s["vertex_scale"]
        )
        spec_s = sn.compute_superconducting_spectroscopy(bdg_s_lo, n_omega=301, eta=0.06)
        self.assertLess(spec_s.zero_bias_dos_ratio, 0.03)
        self.assertEqual(spec_s.gap_morphology, "full_gap_u_shaped")

        # (b) Unconventional d_{x^2-y^2} (NN antiferromagnetic exchange J -> B1g pairing, calibrated to kT_inst = 0.20)
        kern_d = fp.with_intersite_terms(
            fp.hubbard_kernel([0], U=0.0),
            exchange_bonds=[(0, 0, (1, 0), 1.0), (0, 0, (0, 1), 1.0)],
            exchange_origin="independent_exchange",
        )
        cal_d = sn.calibrate_nambu_coupling_to_instability(
            wtb1, kern_d, kT_inst=0.20, nk=28, density=0.85, channel="singlet", pairing_source="bare"
        )
        scan_d = sn.scan_superconducting_temperature_evolution(
            wtb1,
            kern_d,
            kT_values=[0.22, 0.18, 0.16, 0.14, 0.10, 0.05],
            nuclei=[nuc1],
            nk=28,
            density=0.85,
            pairing_source="bare",
            vertex_scale=cal_d["vertex_scale"],
            eta_nmr=0.08,
        )
        self.assertLess(scan_d["hebel_slichter_peak_ratio"], 1.05)
        bdg_d_lo = sn.run_nambu_bdg(
            wtb1, kern_d, kT=0.04, nk=28, density=0.85, pairing_source="bare", vertex_scale=cal_d["vertex_scale"]
        )
        assert bdg_d_lo.symmetry_classification is not None
        self.assertEqual(bdg_d_lo.symmetry_classification["irrep"], "B1g")
        spec_d = sn.compute_superconducting_spectroscopy(bdg_d_lo, n_omega=301, eta=0.06)
        self.assertEqual(spec_d.gap_morphology, "nodal_v_shaped")
        self.assertGreater(spec_d.zero_bias_dos_ratio, spec_s.zero_bias_dos_ratio)

        # (c) Bilayer s+- (large t_perp = 1.2 + interlayer J_perp -> A1g with bonding/antibonding sign reversal)
        wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.2)
        kern_spm = fp.with_intersite_terms(
            fp.hubbard_kernel([0, 1], U=0.0),
            exchange_bonds=[(0, 1, (0, 0), 1.0)],
            exchange_origin="independent_exchange",
        )
        cal_spm = sn.calibrate_nambu_coupling_to_instability(
            wtb2, kern_spm, kT_inst=0.20, nk=28, density=1.7, channel="singlet", pairing_source="bare"
        )
        scan_spm = sn.scan_superconducting_temperature_evolution(
            wtb2,
            kern_spm,
            kT_values=[0.22, 0.18, 0.16, 0.14, 0.10, 0.05],
            nuclei=[nuc2],
            nk=28,
            density=1.7,
            pairing_source="bare",
            vertex_scale=cal_spm["vertex_scale"],
            eta_nmr=0.08,
        )
        self.assertLess(scan_spm["hebel_slichter_peak_ratio"], scan_s["hebel_slichter_peak_ratio"] - 0.15)
        self.assertLess(scan_spm["hebel_slichter_peak_ratio"], 1.08)
        bdg_spm_lo = sn.run_nambu_bdg(
            wtb2, kern_spm, kT=0.04, nk=28, density=1.7, pairing_source="bare", vertex_scale=cal_spm["vertex_scale"]
        )
        assert bdg_spm_lo.symmetry_classification is not None
        self.assertTrue(bdg_spm_lo.symmetry_classification["is_s_plus_minus"])
        spec_spm = sn.compute_superconducting_spectroscopy(bdg_spm_lo, n_omega=301, eta=0.06)
        self.assertLess(spec_spm.zero_bias_dos_ratio, 0.05)
        self.assertEqual(spec_spm.gap_morphology, "full_gap_u_shaped")

    def test_superfluid_stiffness_peierls_finite_difference_normal_zero_and_bkt_bound(self) -> None:
        # 1. Exact agreement (< 1e-7) with direct central finite difference d^2(Omega/Nk)/dq_phi^2 on 2-orbital bilayer s+-
        wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.1)
        ns2 = fp.normal_state(wtb2, nk=16, kT=0.06, density=1.7)
        d_spm = np.zeros((16, 16, 2, 2), dtype=np.complex128)
        d_spm[..., 0, 1] = 0.28
        d_spm[..., 1, 0] = 0.28
        bdg2 = sn.run_nambu_bdg(
            wtb2, None, kT=0.06, nk=16, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_spm
        )
        st2 = sn.compute_superfluid_stiffness(bdg2)
        self.assertGreater(st2.phase_stiffness_tensor[0, 0], 0.05)
        self.assertAlmostEqual(st2.phase_stiffness_tensor[0, 0], st2.phase_stiffness_tensor[1, 1], places=12)
        self.assertLess(abs(st2.phase_stiffness_tensor[0, 1]), 1.0e-12)

        from equipoise.fluctuation_pairing import _TightBindingData, _mesh_k

        tb2 = _TightBindingData.from_wannier(wtb2, shift_fermi=True)
        kf = _mesh_k(16, 16)
        m = 2
        eye_m = np.eye(m, dtype=np.complex128)[None, :, :]
        dk_flat = bdg2.delta_k.reshape(-1, m, m)

        def _omega_q(qx: float, qy: float) -> float:
            dq_frac = np.array([qx / (2.0 * math.pi), qy / (2.0 * math.pi)], dtype=np.float64)
            hp = tb2.bloch(kf + 0.5 * dq_frac) - bdg2.mu * eye_m
            hm = tb2.bloch(-kf + 0.5 * dq_frac) - bdg2.mu * eye_m
            hb = np.empty((kf.shape[0], 2 * m, 2 * m), dtype=np.complex128)
            hb[:, :m, :m] = hp
            hb[:, m:, m:] = -np.swapaxes(hm, -1, -2)
            hb[:, :m, m:] = dk_flat
            hb[:, m:, :m] = np.conj(np.swapaxes(dk_flat, -1, -2))
            hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -1, -2)))
            ev = np.linalg.eigvalsh(hb)
            return float(-bdg2.kT * np.sum(np.logaddexp(0.0, -ev / bdg2.kT)) / kf.shape[0])

        dq = 2.0e-3
        om0 = _omega_q(0.0, 0.0)
        d2_xx = (-_omega_q(2.0 * dq, 0.0) + 16.0 * _omega_q(dq, 0.0) - 30.0 * om0 + 16.0 * _omega_q(-dq, 0.0) - _omega_q(-2.0 * dq, 0.0)) / (12.0 * dq * dq)
        d2_yy = (-_omega_q(0.0, 2.0 * dq) + 16.0 * _omega_q(0.0, dq) - 30.0 * om0 + 16.0 * _omega_q(0.0, -dq) - _omega_q(0.0, -2.0 * dq)) / (12.0 * dq * dq)
        st2_raw = st2.phase_stiffness_tensor_raw_mesh if st2.phase_stiffness_tensor_raw_mesh is not None else st2.phase_stiffness_tensor
        self.assertLess(abs(st2_raw[0, 0] - d2_xx), 1.0e-9)
        self.assertLess(abs(st2_raw[1, 1] - d2_yy), 1.0e-9)
        # Also verify the public refined `phase_stiffness_tensor` against an independent fine-mesh twisted FD (X4-7/X8-15).
        kf_fine = fp._mesh_k(60, 60)
        dk_fine = sn._resize_delta_fourier(bdg2.delta_k, (60, 60)).reshape(-1, m, m)

        def _omega_q_fine(qx: float) -> float:
            dq_frac = np.array([qx / (2.0 * math.pi), 0.0], dtype=np.float64)
            hp = tb2.bloch(kf_fine + 0.5 * dq_frac) - bdg2.mu * eye_m
            hm = tb2.bloch(-kf_fine + 0.5 * dq_frac) - bdg2.mu * eye_m
            hb = np.empty((kf_fine.shape[0], 2 * m, 2 * m), dtype=np.complex128)
            hb[:, :m, :m] = hp
            hb[:, m:, m:] = -np.swapaxes(hm, -1, -2)
            hb[:, :m, m:] = dk_fine
            hb[:, m:, :m] = np.conj(np.swapaxes(dk_fine, -1, -2))
            hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -1, -2)))
            ev = np.linalg.eigvalsh(hb)
            return float(-bdg2.kT * np.sum(np.logaddexp(0.0, -ev / bdg2.kT)) / kf_fine.shape[0])

        d2_xx_fine = (-_omega_q_fine(2.0 * dq) + 16.0 * _omega_q_fine(dq) - 30.0 * _omega_q_fine(0.0) + 16.0 * _omega_q_fine(-dq) - _omega_q_fine(-2.0 * dq)) / (12.0 * dq * dq)
        self.assertLess(abs(st2.phase_stiffness_tensor[0, 0] - d2_xx_fine) / max(1.0e-12, abs(d2_xx_fine)), 2.0e-2)

        # 2. Exact vanishing in the normal state (Delta = 0) on a thermally resolved mesh (L * kT >> v_F)
        wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
        ns1 = fp.normal_state(wtb1, nk=48, kT=0.35, density=0.85)
        bdg_zero = sn.run_nambu_bdg(
            wtb1, None, kT=0.35, nk=48, mu=ns1.mu, channel="singlet", pairing_source="fixed_gap",
            fixed_delta_k=np.zeros((48, 48, 1, 1), dtype=np.complex128),
        )
        st_zero = sn.compute_superfluid_stiffness(bdg_zero)
        self.assertLess(float(np.max(np.abs(st_zero.phase_stiffness_tensor))), 1.0e-10)

        # 3. 2D BKT bound: stronger phase-fluctuation suppression at low carrier density (small E_F) vs optimal density
        kern_s = fp.hubbard_kernel([0], U=-2.5)
        cal_hi = sn.calibrate_nambu_coupling_to_instability(wtb1, kern_s, kT_inst=0.22, nk=24, density=0.85, pairing_source="bare")
        bkt_hi = sn.estimate_bkt_temperature(
            wtb1, kern_s, kT_inst=0.22, nk=24, density=0.85, pairing_source="bare", vertex_scale=cal_hi["vertex_scale"], n_grid=8
        )
        cal_lo = sn.calibrate_nambu_coupling_to_instability(wtb1, kern_s, kT_inst=0.22, nk=24, density=0.14, pairing_source="bare")
        bkt_lo = sn.estimate_bkt_temperature(
            wtb1, kern_s, kT_inst=0.22, nk=24, density=0.14, pairing_source="bare", vertex_scale=cal_lo["vertex_scale"], n_grid=8
        )
        self.assertTrue(bkt_hi["tc_claim_refused"])
        self.assertGreater(bkt_hi["kT_bkt"], 0.0)
        self.assertLess(bkt_hi["kT_bkt"], 0.22)
        self.assertGreater(bkt_lo["kT_bkt"], 0.0)
        self.assertLess(bkt_lo["bkt_to_mean_field_ratio"], bkt_hi["bkt_to_mean_field_ratio"] - 0.15)

    def test_electronic_raman_backflow_screening_and_dwave_b1g_vs_b2g(self) -> None:
        # 1. Exact gauge-shift invariance of screened A1g Raman and strong screening in 1-band NN isotropic s++
        wtb_nn = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0)
        ns_nn = fp.normal_state(wtb_nn, nk=28, kT=0.03, density=0.85)
        d_s = np.full((28, 28, 1, 1), 0.25, dtype=np.complex128)
        bdg_s = sn.run_nambu_bdg(
            wtb_nn, None, kT=0.03, nk=28, mu=ns_nn.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_s
        )
        ram_s = sn.compute_superconducting_electronic_raman(bdg_s, channels=("A1g",), omega_max=0.90, n_omega=121, eta=0.025)
        self.assertLess(ram_s.backflow_suppression_ratio["A1g"], 0.45)

        # Constant vertex gamma = I is 100% screened by Coulomb backflow (< 1e-12)
        ram_c = sn.compute_superconducting_electronic_raman(
            bdg_s, channels=("const",), custom_vertices={"const": np.ones((28, 28, 1, 1), dtype=np.complex128)},
            omega_max=0.90, n_omega=121, eta=0.025,
        )
        self.assertLess(float(np.max(ram_c.chi_imag_screened["const"])), 1.0e-12)

        # Gauge shift gamma -> gamma + 3.5 * I leaves screened A1g identical to < 1e-12
        _vx, _vy, txx, tyy, _txy = sn._bloch_derivatives_2d(wtb_nn, (28, 28))
        gam_shift = 0.5 * (txx + tyy) + 3.5 * np.ones((28, 28, 1, 1), dtype=np.complex128)
        ram_sh = sn.compute_superconducting_electronic_raman(
            bdg_s, channels=("A1g_shift",), custom_vertices={"A1g_shift": gam_shift}, omega_max=0.90, n_omega=121, eta=0.025
        )
        np.testing.assert_allclose(ram_s.chi_imag_screened["A1g"], ram_sh.chi_imag_screened["A1g_shift"], atol=1.0e-12, rtol=1.0e-12)

        # 2. Nodal d_{x^2-y^2}: B1g has zero backflow mixing, peaks near 2 Delta_0, and is steeper than B2g at low omega
        wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
        ns1 = fp.normal_state(wtb1, nk=32, kT=0.02, density=0.85)
        i, j = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
        kx, ky = 2.0 * math.pi * i / 32.0, 2.0 * math.pi * j / 32.0
        d_dw = (0.18 * (np.cos(kx) - np.cos(ky)))[..., None, None].astype(np.complex128)
        bdg_dw = sn.run_nambu_bdg(
            wtb1, None, kT=0.02, nk=32, mu=ns1.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_dw
        )
        ram_dw = sn.compute_superconducting_electronic_raman(
            bdg_dw, channels=("A1g", "B1g", "B2g"), omega_max=1.0, n_omega=161, eta=0.025
        )
        np.testing.assert_allclose(ram_dw.chi_imag_unscreened["B1g"], ram_dw.chi_imag_screened["B1g"], atol=1.0e-12, rtol=1.0e-12)
        self.assertGreater(ram_dw.peak_omega_over_2max_gap["B1g"], 0.65)
        # At low sub-gap frequency (~0.35 * max_gap), normalized B2g exceeds B1g (omega^1 vs omega^3)
        i_low = int(np.argmin(np.abs(ram_dw.omegas - 0.35 * bdg_dw.max_gap)))
        b1g_norm = ram_dw.chi_imag_screened["B1g"][i_low] / max(float(np.max(ram_dw.chi_imag_screened["B1g"])), 1.0e-30)
        b2g_norm = ram_dw.chi_imag_screened["B2g"][i_low] / max(float(np.max(ram_dw.chi_imag_screened["B2g"])), 1.0e-30)
        self.assertLess(b1g_norm, b2g_norm)

    def test_bogoliubov_arpes_nodal_vs_antinodal_gap_anisotropy(self) -> None:
        wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
        ns1 = fp.normal_state(wtb1, nk=24, kT=0.03, density=0.85)
        i, j = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
        kx, ky = 2.0 * math.pi * i / 24.0, 2.0 * math.pi * j / 24.0
        d_dw = (0.20 * (np.cos(kx) - np.cos(ky)))[..., None, None].astype(np.complex128)
        bdg_dw = sn.run_nambu_bdg(
            wtb1, None, kT=0.03, nk=24, mu=ns1.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_dw
        )
        cut_nodal = sn.compute_bogoliubov_arpes_cut(bdg_dw, preset="nodal_cut", points_per_segment=120, n_omega=121)
        cut_anti = sn.compute_bogoliubov_arpes_cut(bdg_dw, preset="antinodal_cut", points_per_segment=120, n_omega=121)
        self.assertLess(cut_nodal["min_quasiparticle_energy"], 0.08 * bdg_dw.max_gap)
        self.assertGreater(cut_anti["min_quasiparticle_energy"], 0.60 * bdg_dw.max_gap)
        self.assertEqual(cut_nodal["arpes_a_kw"].shape[0], 120)

        # Isotropic s++ is gapped on both nodal and antinodal cuts
        d_s = np.full((24, 24, 1, 1), 0.25, dtype=np.complex128)
        bdg_s = sn.run_nambu_bdg(
            wtb1, None, kT=0.03, nk=24, mu=ns1.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_s
        )
        cut_s_n = sn.compute_bogoliubov_arpes_cut(bdg_s, preset="nodal_cut", points_per_segment=60, n_omega=121)
        cut_s_a = sn.compute_bogoliubov_arpes_cut(bdg_s, preset="antinodal_cut", points_per_segment=60, n_omega=121)
        self.assertGreater(cut_s_n["min_quasiparticle_energy"], 0.90 * 0.25)
        self.assertGreater(cut_s_a["min_quasiparticle_energy"], 0.90 * 0.25)


if __name__ == "__main__":
    unittest.main()
