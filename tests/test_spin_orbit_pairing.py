# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit & falsifiability tests for `equipoise.spin_orbit_pairing`."""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise.abinitio import WannierTightBinding
from equipoise.fluctuation_pairing import (
    FluctuationPairingRefusal,
    bare_susceptibility,
    hubbard_kernel,
    layered_stack_wannier,
    normal_state,
    rpa_susceptibility,
)
from equipoise.spin_orbit_pairing import (
    SpinorTightBinding,
    compute_2d_crpa_screened_interactions,
    compute_ising_pauli_critical_field,
    compute_quantum_geometric_superfluid_weight,
    compute_spinful_pauli_rpa,
    run_spinful_nambu_bdg,
    solve_spin_orbit_pairing_gap,
)
from equipoise.verification import assert_falsifiable


def _phase_twisted_grand_potential_meV(
    stb: SpinorTightBinding,
    delta_k: np.ndarray,
    q_pair: Tuple[float, float],
    nk: Tuple[int, int],
    kT: float,
    mu: float,
) -> float:
    """Exact phase-twisted BdG grand potential `Omega(Q/2)` for finite-difference stiffness verification."""
    n1, n2 = nk
    ns = 2 * stb.num_spatial_orbitals
    q_half = (0.5 * q_pair[0], 0.5 * q_pair[1])
    k_frac = np.stack(
        np.meshgrid(np.arange(n1) / float(n1), np.arange(n2) / float(n2), indexing="ij"),
        axis=-1,
    )
    r_xy = stb.wtb.r_vectors[:, :2].astype(np.float64)
    inv_nd = 1.0 / stb.wtb.ndegen.astype(np.float64)
    hr_eff = stb.wtb.h_r_meV * inv_nd[:, None, None]
    shift = float(mu) + float(stb.wtb.fermi_energy_meV)
    eye_ns = np.eye(ns, dtype=np.complex128)

    # Particle block: H_0(k + Q/2) - mu; Hole block: -(H_0(-k + Q/2) - mu)^T
    # Phase in radians: 2 pi k_frac . R + q_half . R
    arg_p = 2.0 * math.pi * np.einsum("ijc,rc->ijr", k_frac, r_xy) + (
        q_half[0] * r_xy[:, 0] + q_half[1] * r_xy[:, 1]
    )[None, None, :]
    arg_h = -2.0 * math.pi * np.einsum("ijc,rc->ijr", k_frac, r_xy) + (
        q_half[0] * r_xy[:, 0] + q_half[1] * r_xy[:, 1]
    )[None, None, :]
    h_p = np.einsum("ijr,rab->ijab", np.exp(1.0j * arg_p), hr_eff) - shift * eye_ns[None, None, :, :]
    h_h = np.einsum("ijr,rab->ijab", np.exp(1.0j * arg_h), hr_eff) - shift * eye_ns[None, None, :, :]
    h_p = 0.5 * (h_p + np.conj(np.swapaxes(h_p, -2, -1)))
    h_h = 0.5 * (h_h + np.conj(np.swapaxes(h_h, -2, -1)))

    h_bdg = np.zeros((n1, n2, 2 * ns, 2 * ns), dtype=np.complex128)
    h_bdg[:, :, :ns, :ns] = h_p
    h_bdg[:, :, :ns, ns:] = delta_k
    h_bdg[:, :, ns:, :ns] = np.conj(np.swapaxes(delta_k, -2, -1))
    h_bdg[:, :, ns:, ns:] = -np.swapaxes(h_h, -2, -1)
    h_bdg = 0.5 * (h_bdg + np.conj(np.swapaxes(h_bdg, -2, -1)))
    ev = np.linalg.eigvalsh(h_bdg)
    # Omega = (1 / (2 N_k)) sum_k [Tr(H_p) - kT sum_A log(2 cosh(E_A / (2 kT)))]
    tr_hp = np.real(np.trace(h_p, axis1=-2, axis2=-1))
    x = np.abs(ev) / (2.0 * kT)
    log_2cosh = x + np.log1p(np.exp(-2.0 * np.minimum(x, 350.0)))
    return float(0.5 * np.mean(tr_hp - kT * np.sum(log_2cosh, axis=-1)))


class TestSpinOrbitPairing(unittest.TestCase):
    def test_su2_zero_soc_parity_with_fluctuation_pairing_and_rashba_mixing(self) -> None:
        wtb = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        stb_su2 = SpinorTightBinding.from_spinless_wannier(wtb)
        kern = hubbard_kernel(wtb.orbital_site_indices, U=220.0)
        nk, kt, mu = (8, 8), 20.0, -30.0

        # 1. Exact SU(2) parity of 4P x 4P Pauli RPA vs spinless fluctuation_pairing.rpa_susceptibility
        ns_ref = normal_state(wtb, nk=nk, kT=kt, mu=mu)
        x0_ref = bare_susceptibility(ns_ref, kern.pairs, use_cpp=False)
        rpa_ref = rpa_susceptibility(x0_ref, kern)
        rpa_sp = compute_spinful_pauli_rpa(stb_su2, kern, nk=nk, kT=kt, mu=mu)

        self.assertTrue(rpa_sp.stable and rpa_ref.stable)
        self.assertAlmostEqual(rpa_sp.alpha_spin, rpa_ref.alpha_spin, places=11)
        self.assertAlmostEqual(rpa_sp.alpha_charge, rpa_ref.alpha_charge, places=11)
        self.assertLess(float(np.max(np.abs(rpa_sp.x0_pauli[:, :, 0::4, 0::4] - x0_ref.x0))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(rpa_sp.x0_pauli[:, :, 3::4, 3::4] - x0_ref.x0))), 1.0e-12)
        assert rpa_sp.chi_pauli is not None and rpa_ref.chi_spin is not None and rpa_ref.chi_charge is not None
        self.assertLess(float(np.max(np.abs(rpa_sp.chi_pauli[:, :, 0::4, 0::4] - rpa_ref.chi_charge))), 1.0e-11)
        self.assertLess(float(np.max(np.abs(rpa_sp.chi_pauli[:, :, 1::4, 1::4] - rpa_ref.chi_spin))), 1.0e-11)

        # 2. SU(2) gap eigenvalues: pure singlet (weight 1.0) and pure triplet (weight 1.0)
        gap_su2 = solve_spin_orbit_pairing_gap(stb_su2, rpa_sp, kern, n_eig=6)
        self.assertLess(gap_su2.hermiticity_residual, 1.0e-12)
        self.assertLess(float(np.max(gap_su2.antisymmetry_residuals)), 1.0e-12)
        # In SU(2) limit, leading d-wave mode is pure spin-singlet
        self.assertGreater(gap_su2.eigenvalues[0], 0.0)
        self.assertAlmostEqual(float(gap_su2.singlet_weights[0]), 1.0, places=9)

        # 3. Rashba SOC breaks inversion -> mixes singlet and triplet!
        stb_rashba = SpinorTightBinding.from_spinless_wannier(wtb, rashba_soc=45.0)
        rpa_r = compute_spinful_pauli_rpa(stb_rashba, kern, nk=nk, kT=kt, mu=mu)
        gap_r = solve_spin_orbit_pairing_gap(stb_rashba, rpa_r, kern, n_eig=4)
        self.assertLess(gap_r.hermiticity_residual, 1.0e-12)
        self.assertLess(float(np.max(gap_r.antisymmetry_residuals)), 1.0e-12)
        self.assertGreater(float(gap_r.triplet_weights[0]), 1.0e-3)
        self.assertGreater(float(gap_r.singlet_weights[0]), 1.0e-3)

        # 4. Stoner refusal guardrail when U exceeds Stoner threshold
        kern_big = hubbard_kernel(wtb.orbital_site_indices, U=2000.0)
        rpa_bad = compute_spinful_pauli_rpa(stb_su2, kern_big, nk=nk, kT=kt, mu=mu)
        self.assertFalse(rpa_bad.stable)
        with self.assertRaises(FluctuationPairingRefusal):
            solve_spin_orbit_pairing_gap(stb_su2, rpa_bad, kern_big)

    def test_ising_soc_pauli_limit_enhancement(self) -> None:
        wtb = layered_stack_wannier(t=100.0, t_prime=0.0, n_layers=1)
        stb_0 = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=0.0)
        stb_so = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=50.0, ising_bond_axis="x")
        res_0 = compute_ising_pauli_critical_field(stb_0, kT_c0=6.0, kT_eval=1.5, field_direction=(1.0, 0.0, 0.0), nk=16)
        res_so_x = compute_ising_pauli_critical_field(stb_so, kT_c0=6.0, kT_eval=1.5, field_direction=(1.0, 0.0, 0.0), nk=16)
        res_so_z = compute_ising_pauli_critical_field(stb_so, kT_c0=6.0, kT_eval=1.5, field_direction=(0.0, 0.0, 1.0), nk=16)
        # Ising SOC locks spins out-of-plane -> strongly enhances in-plane B_c2 (x) while out-of-plane (z) remains Pauli-limited
        self.assertGreater(res_so_x["b_c2_T"], 2.0 * res_0["b_c2_T"])
        self.assertGreater(res_so_x["b_c2_T"], 2.0 * res_so_z["b_c2_T"])
        # ref: independent 4-branch spin-projector Cooper susceptibility root on 16x16 mesh (kT_c0=6 meV, kT_eval=1.5 meV)
        self.assertAlmostEqual(res_so_x["pauli_enhancement_ratio"], 1.683128871356676, places=7)
        res_0_z = compute_ising_pauli_critical_field(
            stb_0, kT_c0=6.0, kT_eval=1.5, field_direction=(0.0, 0.0, 1.0), nk=16
        )
        self.assertAlmostEqual(res_0_z["b_c2_T"] / res_0["b_c2_T"], 1.0, places=8)

    def test_quantum_geometric_stiffness_vs_phase_twist_and_flat_band_metric(self) -> None:
        # 1. Exact agreement of spinful Rashba BdG stiffness J_s vs 4th-order phase-twist d^2 Omega / dQ^2
        wtb = layered_stack_wannier(t=100.0, t_prime=-20.0, n_layers=1)
        stb_r = SpinorTightBinding.from_spinless_wannier(wtb, rashba_soc=30.0)
        nk = (12, 12)
        bdg_r = run_spinful_nambu_bdg(stb_r, uniform_singlet_gap_meV=20.0, nk=nk, kT=5.0, mu=-25.0)
        stiff_r = compute_quantum_geometric_superfluid_weight(bdg_r)
        h = 1.0e-3
        om0 = _phase_twisted_grand_potential_meV(stb_r, bdg_r.delta_k, (0.0, 0.0), nk, 5.0, -25.0)
        omp = _phase_twisted_grand_potential_meV(stb_r, bdg_r.delta_k, (h, 0.0), nk, 5.0, -25.0)
        omm = _phase_twisted_grand_potential_meV(stb_r, bdg_r.delta_k, (-h, 0.0), nk, 5.0, -25.0)
        omp2 = _phase_twisted_grand_potential_meV(stb_r, bdg_r.delta_k, (2.0 * h, 0.0), nk, 5.0, -25.0)
        omm2 = _phase_twisted_grand_potential_meV(stb_r, bdg_r.delta_k, (-2.0 * h, 0.0), nk, 5.0, -25.0)
        js_xx_fd = (-omp2 + 16.0 * omp - 30.0 * om0 + 16.0 * omm - omm2) / (12.0 * h * h)
        self.assertLess(abs(stiff_r.phase_stiffness_total_meV[0, 0] - js_xx_fd) / abs(js_xx_fd), 1.0e-7)

        # 2. Isolated topological flat band: J_{s,conv} == 0 and J_{s,geom} == (Delta^2 / E_1) * g_bar (Peotta-Torma)
        gap_band = 400.0
        delta_sc = 1.0
        stb_fb = SpinorTightBinding.two_band_topological_flat_band(
            gap_meV=gap_band, flatness_ratio=0.0, m_mass=1.0, mu_offset_from_lower_meV=0.0, nk_flatten=21
        )
        bdg_fb = run_spinful_nambu_bdg(stb_fb, uniform_singlet_gap_meV=delta_sc, nk=(21, 21), kT=0.05, mu=0.0)
        stiff_fb = compute_quantum_geometric_superfluid_weight(bdg_fb)
        # Conventional intraband stiffness is negligible (< 1e-3 of total) on a flattened band
        js_tot_xx = float(stiff_fb.phase_stiffness_total_meV[0, 0])
        self.assertLess(float(np.max(np.abs(stiff_fb.phase_stiffness_conventional_meV))), 1.0e-3 * abs(js_tot_xx))
        self.assertGreater(stiff_fb.geometric_fraction, 0.999)
        # Peotta-Torma exact formula at half-filling (xi_0 = 0, E_1 = delta_sc) for 2 spin species:
        # J_{s,geom}^{xx} = delta_sc * g_xx + O(delta_sc / gap_band)
        js_pt_ref = delta_sc * float(stiff_fb.fubini_study_metric_avg[0, 0])
        self.assertLess(abs(stiff_fb.phase_stiffness_geometric_meV[0, 0] - js_pt_ref) / js_pt_ref, 5.0e-3)

        # Negative control: perturbing delta_sc breaks Peotta-Torma agreement
        def passes_pt(d_val: float) -> bool:
            b = run_spinful_nambu_bdg(stb_fb, uniform_singlet_gap_meV=d_val, nk=(16, 16), kT=0.05, mu=0.0)
            s = compute_quantum_geometric_superfluid_weight(b)
            return abs(s.phase_stiffness_geometric_meV[0, 0] - js_pt_ref) <= 2.0e-2 * js_pt_ref

        assert_falsifiable(passes_pt, delta_sc, delta_sc * 1.15, what="Peotta-Torma flat-band geometric stiffness")

    def test_2d_crpa_two_stage_identity_and_screening(self) -> None:
        # 2-orbital d-p model: target d orbital (0) hybridized with ligand p orbital (1)
        blocks = {
            (0, 0, 0): np.array([[0.0, 120.0], [120.0, -450.0]], dtype=np.complex128),
            (1, 0, 0): np.array([[-80.0, 40.0], [40.0, -150.0]], dtype=np.complex128),
            (-1, 0, 0): np.array([[-80.0, 40.0], [40.0, -150.0]], dtype=np.complex128),
            (0, 1, 0): np.array([[-80.0, -40.0], [-40.0, -150.0]], dtype=np.complex128),
            (0, -1, 0): np.array([[-80.0, -40.0], [-40.0, -150.0]], dtype=np.complex128),
        }
        r_list = sorted(blocks.keys())
        wtb_dp = WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(r_list, dtype=np.int64),
            ndegen=np.ones(len(r_list), dtype=np.int64),
            h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
            orbital_site_indices=[0, 1],
            orbital_labels=["d", "p"],
        )
        crpa = compute_2d_crpa_screened_interactions(
            wtb_dp,
            target_orbitals=(0,),
            u_bare_onsite_meV=(6000.0, 3000.0),
            v_2d_long_range_meV=500.0,
            screening_length_r_star_cell=0.5,
            nk=(8, 8),
            kT=25.0,
            mu=0.0,
        )
        self.assertLess(crpa.two_stage_identity_residual, 1.0e-12)
        # Screening reduces U_eff strictly below U_bare
        self.assertGreater(float(crpa.u_eff_target_onsite_meV[0]), 0.0)
        self.assertLess(float(crpa.u_eff_target_onsite_meV[0]), 6000.0)


if __name__ == "__main__":
    unittest.main()
