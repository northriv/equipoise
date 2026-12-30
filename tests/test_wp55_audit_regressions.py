# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""WP55 regression & mutation-coverage tests for `equipoise.tpsc_correlations` (V33-1..V33-14)."""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from equipoise.abinitio import WannierTightBinding
from equipoise.fluctuation_pairing import FluctuationPairingRefusal, layered_stack_wannier
from equipoise.spin_orbit_pairing import SpinorTightBinding
from equipoise.tpsc_correlations import (
    find_tpsc_3d_ordering_temperature,
    quasi2d_periodic_wannier,
    run_spinor_tpsc,
    run_tpsc,
    scan_tpsc_temperature,
    solve_spinor_tpsc_pairing_gap,
    solve_tpsc_pairing_gap,
)


def _single_band_dispersion(nk: tuple[int, ...], t_prime: float = 0.0, t_z: float = 0.0) -> np.ndarray:
    grids = np.meshgrid(*[2.0 * np.pi * np.arange(n) / float(n) for n in nk], indexing="ij")
    eps = -2.0 * (np.cos(grids[0]) + np.cos(grids[1])) - 4.0 * t_prime * np.cos(grids[0]) * np.cos(grids[1])
    if len(nk) == 3:
        eps = eps - 2.0 * t_z * np.cos(grids[2])
    return eps


def _dense_static_gap_eigenvalues(
    eps: np.ndarray,
    mu: float,
    kT: float,
    v_q: np.ndarray,
    parity_sign: int,
) -> np.ndarray:
    """Exact dense eigenvalues of `-sqrt(P) V(k-k') sqrt(P) / N_k` in the even (+1) or odd (-1) subspace."""
    nk = eps.shape
    coords = np.indices(nk).reshape(len(nk), -1).T
    xi = (eps - mu).ravel()
    small = np.abs(xi) < 1.0e-9
    p_k = np.where(small, 0.25 / kT, np.tanh(np.where(small, 1.0, xi) / (2.0 * kT)) / (2.0 * np.where(small, 1.0, xi)))
    q_diff = (coords[:, None] - coords[None]) % np.array(nk)
    mat = -v_q.reshape(nk)[tuple(q_diff.transpose(2, 0, 1))] * np.sqrt(np.outer(p_k, p_k)) / float(len(coords))
    inv_idx = np.ravel_multi_index(tuple((-coords.T) % np.array(nk)[:, None]), nk)
    proj = 0.5 * (np.eye(len(coords)) + float(parity_sign) * np.eye(len(coords))[inv_idx])
    w_p, q_p = np.linalg.eigh(proj)
    basis = q_p[:, w_p > 0.5]
    return np.sort(np.linalg.eigvalsh(basis.T @ mat @ basis))[::-1]


class TestWP55AuditRegressions(unittest.TestCase):
    def test_v33_1_v33_2_v33_6_near_critical_gm_and_below_tsdw_refusal(self) -> None:
        # V33-1: 2D near-instability (1 - U_sp chi_0 < 0.05) preserves Galitskii-Migdal & finite Z,
        # and warns when xi_sp exceeds min(nk).
        wtb_2d = layered_stack_wannier(t=1.0, t_prime=0.0, n_layers=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            r_2d = run_tpsc(wtb_2d, U=4.0, nk=16, kT=0.15, density=1.0, n_freq=32, compute_self_energy=True)
        self.assertTrue(r_2d.converged)
        self.assertLess(1.0 - r_2d.alpha_spin_tpsc, 0.05)  # definition: near-critical 2D regime 1 - alpha_S < 0.05
        assert r_2d.galitskii_migdal_consistency_error is not None
        assert r_2d.quasiparticle_z_band is not None
        self.assertLess(r_2d.galitskii_migdal_consistency_error, 0.015)  # analytic: Vilk-Tremblay Tr[Sigma G] = U(D - n^2/4)
        self.assertGreater(float(np.min(r_2d.quasiparticle_z_band)), 0.2)  # ref: WP55 audit Z_min ~ 0.303 vs broken 0.0017
        self.assertGreater(r_2d.spin_correlation_length_cells, 16.0)  # definition: finite-size regime xi > L = 16
        self.assertTrue(any("correlation length" in str(w.message) for w in caught))

        # V33-2: 3D just above T_SDW preserves Galitskii-Migdal and static pairing parity vs dense matrix.
        wtb_3d = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=1.0)
        nk_3d = (6, 6, 6)
        ord_3d = find_tpsc_3d_ordering_temperature(
            wtb_3d, U=4.0, density=1.0, nk=nk_3d, kT_min=0.1, kT_max=2.0, n_freq=32
        )
        r_above = run_tpsc(wtb_3d, U=4.0, nk=nk_3d, kT=1.02 * ord_3d.kT_sdw_tpsc, density=1.0, n_freq=32, compute_self_energy=True)
        self.assertTrue(r_above.converged and not r_above.ordered_3d_sdw)
        assert r_above.galitskii_migdal_consistency_error is not None
        self.assertLess(r_above.galitskii_migdal_consistency_error, 0.015)  # analytic: 3D Galitskii-Migdal identity above T_SDW
        gap_3d = solve_tpsc_pairing_gap(r_above, channel="singlet", vertex_mode="static", greens_mode="bare", n_eig=1)
        v_3d = 4.0 * (
            1.0
            + 1.5 * float(r_above.u_spin_sites[0]) * r_above.chi_spin_static[..., 0, 0].real
            - 0.5 * float(r_above.u_charge_sites[0]) * r_above.chi_charge_static[..., 0, 0].real
        )
        eig_ref = float(_dense_static_gap_eigenvalues(_single_band_dispersion(nk_3d, 0.0, 1.0), 0.0, r_above.kT, v_3d, +1)[0])
        self.assertLess(abs(float(gap_3d.eigenvalues[0]) - eig_ref), 0.01 * eig_ref)  # analytic: dense 3D static gap matrix

        # V33-6: Below 3D T_SDW returns ordered flag only (converged=False, NaN ordered fields) and refuses Sigma / pairing.
        r_below = run_tpsc(wtb_3d, U=4.0, nk=nk_3d, kT=0.5 * ord_3d.kT_sdw_tpsc, density=1.0, n_freq=24, compute_self_energy=False)
        self.assertTrue(r_below.ordered_3d_sdw)
        self.assertFalse(r_below.converged)
        self.assertTrue(math.isnan(r_below.sdw_order_parameter_moment))
        self.assertTrue(np.all(np.isnan(r_below.double_occupancy_orbitals)))
        self.assertTrue(np.all(np.isnan(r_below.u_charge_sites)))
        with self.assertRaises(FluctuationPairingRefusal):
            run_tpsc(wtb_3d, U=4.0, nk=nk_3d, kT=0.5 * ord_3d.kT_sdw_tpsc, density=1.0, n_freq=24, compute_self_energy=True)
        with self.assertRaises(FluctuationPairingRefusal):
            solve_tpsc_pairing_gap(r_below, n_eig=1)

    def test_v33_3_v33_4_v33_5_v33_8_v33_10_3d_ordering_and_spinor_symmetry(self) -> None:
        # V33-3 (mutation gap: 3D curvature x3 / +20% T_SDW): weak t_z=0.05 T_SDW vs Watson-integral reference.
        wtb_w = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.05)
        ord_w = find_tpsc_3d_ordering_temperature(
            wtb_w, U=4.0, density=1.0, nk=(12, 12, 8), kT_min=0.08, kT_max=1.0, n_freq=16, tol_kT=2.0e-3
        )
        self.assertTrue(ord_w.bracket_converged)
        # ref: independent Watson-integral 3D TPSC reference (0.199 at U=4, t_z=0.05; Dare & Albinet PRB 61, 4567 (2000))
        self.assertLess(abs(ord_w.kT_sdw_tpsc - 0.199), 0.05 * 0.199)

        # V33-5: uncoupled layers (t_z = 0) on 3D mesh equal 2D mesh in both scalar and spinor TPSC.
        wtb_tz0 = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.0)
        r_2d = run_tpsc(wtb_tz0, U=4.0, nk=(6, 6), kT=0.25, density=1.0, n_freq=32, compute_self_energy=False)
        r_3d = run_tpsc(wtb_tz0, U=4.0, nk=(6, 6, 6), kT=0.25, density=1.0, n_freq=32, compute_self_energy=False)
        sp_3d = run_spinor_tpsc(SpinorTightBinding.from_spinless_wannier(wtb_tz0), U=4.0, nk=(6, 6, 6), kT=0.25, density=1.0, n_freq=32)
        self.assertLess(abs(float(r_3d.u_spin_sites[0]) - float(r_2d.u_spin_sites[0])), 1.0e-8)  # analytic: t_z=0 k_z invariance
        self.assertLess(abs(float(sp_3d.u_spin_sites[0]) - float(r_2d.u_spin_sites[0])), 1.0e-8)  # analytic: spinor t_z=0 invariance

        # V33-4: 3D zero-SOC spinor matches scalar ordering & spin isotropy.
        wtb_3d = quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.8)
        r_sc = run_tpsc(wtb_3d, U=4.0, nk=(6, 6, 6), kT=0.28, density=1.0, n_freq=24, compute_self_energy=False)
        r_sp = run_spinor_tpsc(SpinorTightBinding.from_spinless_wannier(wtb_3d), U=4.0, nk=(6, 6, 6), kT=0.28, density=1.0, n_freq=24)
        self.assertEqual(r_sc.ordered_3d_sdw, r_sp.ordered_3d_sdw)
        self.assertLess(abs(float(r_sc.u_spin_sites[0]) - float(r_sp.u_spin_sites[0])), 1.0e-6)  # analytic: SU(2) 3D parity
        self.assertLess(float(np.ptp(r_sp.chi_spin_xyz_qmax)), 1.0e-6 * float(np.max(r_sp.chi_spin_xyz_qmax)))  # analytic: SU(2) isotropy

        # V33-8: ordering temperature independent of kT_min, validates tol_kT, reports unattainable tol honestly.
        ord_a = find_tpsc_3d_ordering_temperature(wtb_3d, U=4.0, nk=(6, 6, 6), kT_min=0.10, kT_max=1.5, n_freq=12)
        ord_b = find_tpsc_3d_ordering_temperature(wtb_3d, U=4.0, nk=(6, 6, 6), kT_min=0.015, kT_max=1.5, n_freq=12)
        self.assertLess(abs(ord_a.kT_sdw_tpsc - ord_b.kT_sdw_tpsc), 0.01 * ord_a.kT_sdw_tpsc)  # definition: kT_min invariance
        for bad_tol in (-1.0, 0.0, float("nan")):
            with self.assertRaises(ValueError):
                find_tpsc_3d_ordering_temperature(wtb_3d, U=4.0, nk=(6, 6, 6), kT_min=0.10, kT_max=1.5, n_freq=12, tol_kT=bad_tol)
        ord_tight = find_tpsc_3d_ordering_temperature(wtb_3d, U=4.0, nk=(6, 6, 6), kT_min=0.10, kT_max=1.5, n_freq=12, tol_kT=1.0e-20)
        self.assertFalse(ord_tight.bracket_converged)

        # V33-10: unsampled k_z meshes refused when R_z != 0.
        stb_3d = SpinorTightBinding.from_spinless_wannier(wtb_3d)
        with self.assertRaises((ValueError, FluctuationPairingRefusal)):
            run_tpsc(wtb_3d, U=4.0, nk=(6, 6, 1), kT=0.4, density=1.0, n_freq=16, compute_self_energy=False)
        with self.assertRaises((ValueError, FluctuationPairingRefusal)):
            run_spinor_tpsc(stb_3d, U=4.0, nk=6, kT=0.4, density=1.0, n_freq=16)
        with self.assertRaises((ValueError, FluctuationPairingRefusal)):
            run_spinor_tpsc(stb_3d, U=4.0, nk=(6, 6, 1), kT=0.4, density=1.0, n_freq=16)

    def test_v33_13_v33_14_dense_singlet_triplet_and_spinor_vertex_parity(self) -> None:
        # Mutation gaps: singlet 1.5 -> 1.3, triplet sign flip, missing 2-fold triplet degeneracy (V33-13),
        # spinor pairing sign flip, and asymmetric vs symmetric spinor vertex.
        wtb = layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=1)
        nk = (6, 6)
        u_val, kT_val, dens_val = 3.5, 0.25, 0.85
        r_sc = run_tpsc(wtb, U=u_val, nk=nk, kT=kT_val, density=dens_val, n_freq=48, compute_self_energy=True)
        eps = _single_band_dispersion(nk, -0.2)
        chi_s = r_sc.chi_spin_static[..., 0, 0].real
        chi_c = r_sc.chi_charge_static[..., 0, 0].real
        u_sp = float(r_sc.u_spin_sites[0])
        u_ch = float(r_sc.u_charge_sites[0])

        v_sing_asym = u_val * (1.0 + 1.5 * u_sp * chi_s - 0.5 * u_ch * chi_c)
        v_trip_asym = u_val * (1.0 - 0.5 * u_sp * chi_s - 0.5 * u_ch * chi_c)
        v_sing_sym = u_val + 1.5 * (u_sp * u_sp) * chi_s - 0.5 * (u_ch * u_ch) * chi_c

        ref_s = _dense_static_gap_eigenvalues(eps, r_sc.mu0, kT_val, v_sing_asym, +1)[:3]
        ref_t = _dense_static_gap_eigenvalues(eps, r_sc.mu0, kT_val, v_trip_asym, -1)[:4]
        ref_s_sym = _dense_static_gap_eigenvalues(eps, r_sc.mu0, kT_val, v_sing_sym, +1)[:2]

        gap_s = solve_tpsc_pairing_gap(r_sc, channel="singlet", vertex_mode="static", greens_mode="bare", n_eig=3)
        gap_t = solve_tpsc_pairing_gap(r_sc, channel="triplet", vertex_mode="static", greens_mode="bare", n_eig=4)
        self.assertLess(float(np.max(np.abs(gap_s.eigenvalues - ref_s))), 1.0e-4)  # analytic: exact dense singlet matrix (+1.5, O(n_freq^-2) Matsubara tail)
        self.assertLess(float(np.max(np.abs(gap_t.eigenvalues - ref_t))), 1.0e-4)  # analytic: exact dense triplet matrix (-0.5, O(n_freq^-2) Matsubara tail)
        self.assertLess(abs(float(gap_t.eigenvalues[0]) - float(gap_t.eigenvalues[1])), 1.0e-10)  # analytic: 2-fold Eu degeneracy

        # Spinor zero-SOC static pairing matches BOTH scalar singlet & 3x-degenerate scalar triplet,
        # and distinguishes asymmetric vs symmetric vertices.
        stb_su2 = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=0.0, rashba_soc=0.0)
        r_sp = run_spinor_tpsc(stb_su2, U=u_val, nk=nk, kT=kT_val, density=dens_val, n_freq=48)
        g_asym = solve_spinor_tpsc_pairing_gap(r_sp, n_eig=8, vertex_symmetry="asymmetric")
        g_sym = solve_spinor_tpsc_pairing_gap(r_sp, n_eig=4, vertex_symmetry="symmetric")
        sing_mask = g_asym.singlet_weights > 0.999
        trip_mask = g_asym.triplet_weights > 0.999
        self.assertTrue(np.any(sing_mask) and np.any(trip_mask))
        self.assertLess(abs(float(g_asym.eigenvalues[sing_mask][0]) - float(ref_s[0])), 1.0e-8)  # analytic: spinor vs scalar singlet
        self.assertLess(abs(float(g_asym.eigenvalues[trip_mask][0]) - float(ref_t[0])), 1.0e-8)  # analytic: spinor vs scalar triplet
        self.assertGreater(abs(float(g_asym.eigenvalues[0]) - float(g_sym.eigenvalues[0])), 1.0e-2)  # definition: asym != sym vertex
        self.assertLess(abs(float(g_sym.eigenvalues[0]) - float(ref_s_sym[0])), 1.0e-8)  # analytic: symmetric vertex parity

        # V33-14: U = 0 refuses pairing cleanly (no IndexError) and scan_tpsc_temperature returns 0.0.
        r_u0 = run_tpsc(wtb, U=0.0, nk=nk, kT=kT_val, density=dens_val, n_freq=16, compute_self_energy=True)
        with self.assertRaises(FluctuationPairingRefusal):
            solve_tpsc_pairing_gap(r_u0, vertex_mode="static")
        with self.assertRaises(FluctuationPairingRefusal):
            solve_tpsc_pairing_gap(r_u0, vertex_mode="dynamic")
        scan_u0 = scan_tpsc_temperature(wtb, U=0.0, nk=nk, temperatures_kT=[kT_val], density=dens_val, n_freq=16, solve_pairing=True)
        self.assertEqual(float(scan_u0["leading_pairing_eigenvalue"][0]), 0.0)

    def test_correlation_length_matches_chi_second_moment(self) -> None:
        # Mutation gap: xi * 2 undetected without checking returned chi_spin_static curvature.
        wtb = layered_stack_wannier(t=1.0, t_prime=0.0, n_layers=1)
        nk_side = 16
        res = run_tpsc(wtb, U=4.0, nk=nk_side, kT=0.25, density=1.0, n_freq=48, compute_self_energy=False)
        chi_q = res.chi_spin_static[..., 0, 0].real
        q_idx = np.unravel_index(int(np.argmax(chi_q)), chi_q.shape)
        c_max = float(chi_q[q_idx])
        c_nb = 0.25 * (
            float(chi_q[(q_idx[0] + 1) % nk_side, q_idx[1]])
            + float(chi_q[(q_idx[0] - 1) % nk_side, q_idx[1]])
            + float(chi_q[q_idx[0], (q_idx[1] + 1) % nk_side])
            + float(chi_q[q_idx[0], (q_idx[1] - 1) % nk_side])
        )
        dq = 2.0 * math.pi / float(nk_side)
        xi_ref = math.sqrt((c_max / c_nb - 1.0) / (2.0 * (1.0 - math.cos(dq))))
        self.assertGreater(xi_ref, 1.0)  # definition: non-trivial finite correlation length > 1 cell
        self.assertLess(abs(res.spin_correlation_length_cells - xi_ref) / xi_ref, 0.02)  # analytic: Ornstein-Zernike curvature

    def test_v33_7_v33_9_v33_11_v33_12_multiorbital_hund_layers_low_t_and_local_s2(self) -> None:
        # V33-7 + mutation gap (dropping Hund J): 2-orbital 1-site model.
        h_r = [np.diag([-0.2, 0.2])] + [-np.diag([1.0, 0.8])] * 4
        wtb_2o = WannierTightBinding(
            num_wann=2,
            r_vectors=np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]),
            ndegen=np.ones(5, dtype=int),
            h_r_meV=np.array(h_r, dtype=complex),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
            spinor=False,
        )
        with self.assertRaises(FluctuationPairingRefusal):
            run_tpsc(wtb_2o, U=3.0, J_hund=0.0, nk=6, kT=0.30, density=1.6, n_freq=24)
        with self.assertRaises(FluctuationPairingRefusal):
            run_spinor_tpsc(SpinorTightBinding.from_spinless_wannier(wtb_2o), U=3.0, J_hund=0.0, nk=4, kT=0.30, density=1.6, n_freq=16)

        r_split = run_tpsc(wtb_2o, U=3.0, J_hund=0.75, nk=6, kT=0.30, density=1.6, n_freq=24, compute_self_energy=True)
        self.assertIsNone(r_split.galitskii_migdal_consistency_error)
        self.assertLess(float(np.max(np.abs(r_split.u_charge_sites))), 1.0e3)  # definition: finite U_ch below charge instability

        # Degenerate 2-orbital 1-site Kanamori model: exact per-orbital Pauli sum rules & Hund J sensitivity.
        h_deg = [np.zeros((2, 2))] + [-np.eye(2)] * 4
        wtb_deg = WannierTightBinding(
            num_wann=2,
            r_vectors=np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]),
            ndegen=np.ones(5, dtype=int),
            h_r_meV=np.array(h_deg, dtype=complex),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
            spinor=False,
        )
        r_j25 = run_tpsc(wtb_deg, U=3.0, J_hund=0.75, nk=6, kT=0.30, density=1.6, n_freq=24, compute_self_energy=True)
        r_j30 = run_tpsc(wtb_deg, U=3.0, J_hund=0.90, nk=6, kT=0.30, density=1.6, n_freq=24, compute_self_energy=False)
        self.assertTrue(r_j25.converged and r_j30.converged)
        self.assertIsNone(r_j25.galitskii_migdal_consistency_error)
        # analytic: per-orbital Pauli local-moment sum rule D_spin_a == D_charge_a in both orbitals
        self.assertLess(float(np.max(np.abs(r_j25.double_occupancy_spin_check - r_j25.double_occupancy_charge_check))), 1.0e-9)
        self.assertLess(float(np.max(np.abs(r_j30.double_occupancy_spin_check - r_j30.double_occupancy_charge_check))), 1.0e-9)
        # definition: changing Hund's coupling J/U from 0.25 to 0.30 shifts U_ch and U_sp appreciably
        self.assertGreater(abs(float(r_j30.u_charge_sites[0]) - float(r_j25.u_charge_sites[0])), 0.1)
        self.assertGreater(abs(float(r_j30.u_spin_sites[0]) - float(r_j25.u_spin_sites[0])), 0.01)

        # V33-9: inequivalent 3-layer half-filled stack & asymmetric 2-layer scalar/spinor parity.
        r_3l = run_tpsc(layered_stack_wannier(t=1.0, t_prime=0.0, t_perp=0.65, n_layers=3), U=3.0, nk=6, kT=0.30, density=3.0, n_freq=24, compute_self_energy=False)
        self.assertTrue(r_3l.converged)
        self.assertLess(r_3l.pauli_sum_rule_residual, 1.0e-8)  # analytic: 3-layer Pauli sum rule
        self.assertLess(r_3l.ansatz_residual, 1.0e-8)  # analytic: 3-layer ansatz sum rule
        self.assertGreater(abs(float(r_3l.u_spin_sites[0]) - float(r_3l.u_spin_sites[1])), 1.0e-3)  # definition: outer != inner layer

        w_2l = layered_stack_wannier(t=1.0, t_prime=-0.1, t_perp=0.6, n_layers=2)
        r_2l_sc = run_tpsc(w_2l, U=[2.0, 4.0], nk=4, kT=0.30, density=1.8, n_freq=24, compute_self_energy=False)
        r_2l_sp = run_spinor_tpsc(SpinorTightBinding.from_spinless_wannier(w_2l), U=[2.0, 4.0], nk=4, kT=0.30, density=1.8, n_freq=24)
        self.assertTrue(r_2l_sc.converged and r_2l_sp.converged)
        self.assertLess(float(np.max(np.abs(r_2l_sc.u_spin_sites - r_2l_sp.u_spin_sites))), 1.0e-5)  # analytic: SU(2) multi-site parity
        self.assertLess(float(np.max(np.abs(r_2l_sc.u_charge_sites - r_2l_sp.u_charge_sites))), 1.0e-3)  # analytic: SU(2) multi-site parity

        # V33-11: low-T internal Matsubara floor makes n_freq=8 agree with n_freq=96.
        w_sq = quasi2d_periodic_wannier(t=1.0, t_prime=-0.2, t_z=0.0)
        r_nf8 = run_tpsc(w_sq, U=4.0, nk=6, kT=0.02, density=0.85, n_freq=8, compute_self_energy=False)
        r_nf96 = run_tpsc(w_sq, U=4.0, nk=6, kT=0.02, density=0.85, n_freq=96, compute_self_energy=False)
        self.assertTrue(r_nf8.converged and r_nf96.converged)
        self.assertLess(abs(float(r_nf8.u_spin_sites[0]) - float(r_nf96.u_spin_sites[0])), 5.0e-3 * float(r_nf96.u_spin_sites[0]))  # analytic: Matsubara convergence
        self.assertLess(abs(float(r_nf8.u_charge_sites[0]) - float(r_nf96.u_charge_sites[0])), 5.0e-3 * float(r_nf96.u_charge_sites[0]))  # analytic: Matsubara convergence

        # V33-12: single-orbital <S_alpha^2> == (n - 2 D)/4 <= 0.25 even under strong exchange anisotropy.
        stb_aniso = SpinorTightBinding.from_spinless_wannier(w_sq, ising_soc=0.3, rashba_soc=0.25)
        r_an = run_spinor_tpsc(stb_aniso, U=3.5, nk=6, kT=0.25, density=0.85, n_freq=32, spin_exchange_anisotropy=(1.0, 1.0, 7.0))
        s2_exact = 0.25 * (0.85 - 2.0 * float(r_an.double_occupancy_orbitals[0]))
        self.assertLessEqual(s2_exact, 0.25)  # analytic: spin-1/2 single-orbital operator bound S_a^2 <= 1/4
        self.assertLess(float(np.max(np.abs(r_an.local_spin_sq_xyz[0] - s2_exact))), 1.0e-9)  # analytic: S_a^2 = (n - 2 D)/4
        assert r_an.local_spin_sq_channel_xyz is not None
        self.assertGreater(abs(float(r_an.local_spin_sq_channel_xyz[0, 2]) - float(r_an.local_spin_sq_channel_xyz[0, 0])), 1.0e-2)  # definition: per-channel anisotropy retained


if __name__ == "__main__":
    unittest.main()
