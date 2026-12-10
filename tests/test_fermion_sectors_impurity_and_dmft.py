# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Regression and exact-limit cross-check test suite for:
  - Stage 1: Conserved fermionic `(N_up, N_dn)`, spinless `U(1)_N`, and hybrid Kondo `(N_c, 2Sz)`
    sectors and finite-temperature single-particle Green's functions (`exact_sector_lehmann` and
    two-sector `sector_ftlm`) vs independent dense `2^P x 2^P` Fock-space diagonalization.
  - Stage 2: General-bath finite-temperature Anderson impurity solver (`U=0` resolvent, PH symmetry,
    causality, high-frequency Matsubara moments, local/incremental Kubo susceptibility, and `T -> 0`
    convergence to `SingleImpurityAndersonChain.exact_sector_ed`).
  - Stage 3: Single-band ED-DMFT self-consistent loop (`U=0` benchmark, correlated metal vs Mott
    insulator on the Bethe lattice, and `audit_ed_dmft_bath_sensitivity`).
  - Stage 4: Normal-state 2-site Bilayer Rung Cellular DMFT (`U=0` bilayer DOS, `t=0` isolated
    Hubbard-Heisenberg dimer, `t_perp=0` machine-precision decoupling to Stage-3 single-site
    ED-DMFT, `N_b = 2 <-> 4` bath audit, finite-cluster comparison, and deterministic
    `SolverRefusalError` guardrails), plus runtime general-`d` MUB verification.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.metts import _local_collapse_bases


def _dense_pauli_matrix(h_tab: eq.PauliSumTable, const_shift: float = 0.0) -> np.ndarray:
    """Independent dense `2^P x 2^P` matrix builder for a `PauliSumTable`."""
    p_q = int(h_tab.num_qubits)
    dim = 1 << p_q
    id2 = np.eye(2, dtype=np.complex128)
    px = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    py = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    out = float(const_shift) * np.eye(dim, dtype=np.complex128)
    sw = h_tab.signed_weights()
    for m_i in range(h_tab.num_terms):
        wm = float(sw[m_i])
        if abs(wm) <= 1.0e-15:
            continue
        term = np.array([[1.0 + 0.0j]])
        for q in range(p_q):
            xq = int(h_tab.x_bits[m_i, q])
            zq = int(h_tab.z_bits[m_i, q])
            op = id2 if (xq == 0 and zq == 0) else (px if zq == 0 else (pz if xq == 0 else py))
            term = np.kron(term, op)
        out += wm * term
    return 0.5 * (out + out.conj().T)


def _dense_jw_annihilation(p_qubits: int, target_q: int, ferm_qubits: tuple[int, ...]) -> np.ndarray:
    """Independent dense `2^P x 2^P` Jordan-Wigner annihilation matrix `c_{target_q}`."""
    id2 = np.eye(2, dtype=np.complex128)
    pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    c_loc = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)  # |1> -> |0>
    jw_set = {q for q in ferm_qubits if q < target_q}
    out = np.array([[1.0 + 0.0j]])
    for q in range(p_qubits):
        op = c_loc if q == target_q else (pz if q in jw_set else id2)
        out = np.kron(out, op)
    return out


class TestFermionSectorsImpurityAndDMFT(unittest.TestCase):
    def test_stage1_fermion_and_kondo_sectors_vs_dense_ed_and_ftlm(self) -> None:
        specs = [
            eq.SpinModelSpec(
                family="hubbard_1d", l1=3, bc_x="open", t=1.0, U=3.5, hz=0.2, metadata={"energy_unit": "meV"}
            ),
            eq.SpinModelSpec(
                family="tv_chain_1d", l1=4, bc_x="periodic", t=1.0, V=1.8, metadata={"energy_unit": "meV"}
            ),
            eq.SpinModelSpec(
                family="kondo_lattice_1d", l1=2, bc_x="open", t=1.0, J_K=1.6, J_H=0.4, metadata={"energy_unit": "meV"}
            ),
            eq.SpinModelSpec(
                family="multilayer_hubbard_2d",
                l1=2,
                l2=1,
                n_layers=2,
                bc_x="open",
                bc_y="open",
                t=0.9,
                t_perp=1.2,
                U=5.0,
                J_perp=0.5,
                metadata={"energy_unit": "meV"},
            ),
        ]
        temps = np.array([4.0, 18.0], dtype=np.float64)

        for sp in specs:
            decomp = eq.SectorDecomposition.from_spec(sp, mu_meV=0.35)
            self.assertTrue(decomp.dimension_sum_verified)
            self.assertLessEqual(decomp.commutator_leakage_norm, 1.0e-13)

            solver = eq.SectorResolvedThermalSolver(decomp)
            fg = solver.solve_fermionic_greens(
                temps, orbitals=(0, 1), spin="up", method="exact_sector_lehmann", n_matsubara=16
            )
            self.assertTrue(fg.is_exact)
            self.assertLess(fg.pole_sum_rule_max_abs_error, 1.0e-13)
            self.assertLess(fg.kms_tau_boundary_max_abs_error, 1.0e-13)

            # Independent full 2^P dense Lehmann reference
            p_q = int(decomp.metadata["num_qubits"])
            ferm_q = tuple(int(q) for q in decomp.metadata["fermion_mode_qubits"])
            if sp.family == "tv_chain_1d":
                fm = sp.to_fermionic_model()
                c0, h_raw = fm.physical_hamiltonian_pauli_table()
                q0, q1 = 0, 1
            elif sp.family == "hubbard_1d":
                fm = sp.to_fermionic_model()
                c0, h_raw = fm.physical_hamiltonian_pauli_table()
                q0, q1 = 0, 2
            elif sp.family == "kondo_lattice_1d":
                km = sp.to_kondo_lattice_model()
                h_raw, c0 = km.build_pauli_hamiltonian(penalty_weight=0.0)
                q0, q1 = 0, 3
            else:
                mm = sp.to_multilayer_hubbard_model()
                c0, h_raw = mm.physical_hamiltonian_pauli_table()
                q0, q1 = int(mm.mode_index(0, 0)), int(mm.mode_index(1, 0))

            h_dense = _dense_pauli_matrix(h_raw, c0)
            n_tot_diag = np.zeros(1 << p_q, dtype=np.float64)
            for fq in ferm_q:
                bit = 1 << (p_q - 1 - fq)
                n_tot_diag += ((np.arange(1 << p_q) & bit) != 0).astype(np.float64)
            h_gc = h_dense - 0.35 * np.diag(n_tot_diag)
            ew, ev = np.linalg.eigh(h_gc)

            c0_mat = ev.conj().T @ _dense_jw_annihilation(p_q, q0, ferm_q) @ ev
            c1_mat = ev.conj().T @ _dense_jw_annihilation(p_q, q1, ferm_q) @ ev
            for ti, tk in enumerate(temps):
                beta = 1.0 / (eq.KB_MEV_PER_K * float(tk))
                p_m = np.exp(-beta * (ew - ew[0]))
                p_m /= np.sum(p_m)
                u_ref = float(np.sum(p_m * ew)) / float(decomp.num_sites)
                assert fg.thermodynamics is not None
                self.assertAlmostEqual(float(fg.thermodynamics.internal_energy_per_site_meV[ti]), u_ref, places=11)

                # Compare G_{00}(i*w_n) and off-diagonal G_{01}(i*w_n)
                de_nm = ew[:, None] - ew[None, :]  # E_n - E_m for <m|c_a|n><n|c_b^dag|m>
                p_sum = p_m[None, :] + p_m[:, None]
                num_00 = (c0_mat.T * np.conj(c0_mat.T)) * p_sum  # c0_mat[m, n] * conj(c0_mat[m, n])
                num_01 = (c0_mat.T * np.conj(c1_mat.T)) * p_sum  # <m|c_0|n><n|c_1^dag|m>
                for ni in range(6):
                    z_iw = 1j * float(fg.matsubara_omegas_meV[ti, ni])
                    g00_ref = np.sum(num_00 / (z_iw - de_nm))
                    g01_ref = np.sum(num_01 / (z_iw - de_nm))
                    self.assertAlmostEqual(complex(fg.greens_matsubara[ti, ni, 0, 0]), complex(g00_ref), places=11)
                    self.assertAlmostEqual(complex(fg.greens_matsubara[ti, ni, 0, 1]), complex(g01_ref), places=11)

        # Two-sector FTLM agrees with exact Lehmann within Jackknife uncertainty
        sp_ft = eq.SpinModelSpec(
            family="hubbard_1d", l1=4, bc_x="open", t=1.0, U=3.0, metadata={"energy_unit": "meV"}
        )
        dec_ft = eq.SectorDecomposition.from_spec(sp_ft)
        sol_ft = eq.SectorResolvedThermalSolver(dec_ft)
        fg_ex = sol_ft.solve_fermionic_greens([12.0], orbitals=(0,), method="exact_sector_lehmann", n_matsubara=12)
        fg_kr = sol_ft.solve_fermionic_greens(
            [12.0],
            orbitals=(0,),
            method="sector_ftlm",
            n_matsubara=12,
            exact_sector_dim_cutoff=4,
            krylov_dim=24,
            n_samples_per_sector=12,
            n_deflate=3,
            seed=19,
        )
        self.assertFalse(fg_kr.is_exact)
        diff_iw = np.abs(fg_kr.greens_matsubara[0, :, 0, 0] - fg_ex.greens_matsubara[0, :, 0, 0])
        tol_iw = np.maximum(2.5e-3, 4.0 * fg_kr.greens_matsubara_err[0, :, 0, 0])
        self.assertTrue(np.all(diff_iw <= tol_iw))

        # Condition A: transverse hx field breaks (N_up, N_dn) conservation -> SectorConservationError
        sp_bad = eq.SpinModelSpec(family="hubbard_1d", l1=3, bc_x="open", t=1.0, U=2.0, hx=0.35)
        with self.assertRaises(eq.SectorConservationError):
            eq.SectorDecomposition.from_spec(sp_bad)

    def test_stage2_finite_t_anderson_impurity_audits_and_zero_t_limit(self) -> None:
        # 1. Non-interacting U_f = 0 exact single-particle resolvent parity across temperatures
        r0 = eq.solve_finite_t_anderson_impurity(
            [1.5, 12.0, 50.0],
            U_f_meV=0.0,
            eps_f_meV=0.30,
            mu_meV=-0.10,
            bath_geometry="star",
            bath_energies_meV=[-1.1, -0.25, 0.4, 1.25],
            bath_hybridizations_meV=[0.35, 0.50, 0.30, 0.45],
        )
        assert r0.noninteracting_resolvent_max_abs_error is not None
        self.assertLess(r0.noninteracting_resolvent_max_abs_error, 1.0e-11)
        self.assertLess(float(np.max(np.abs(r0.self_energy_matsubara_meV))), 1.0e-10)

        # 2. Interacting PH-symmetric star bath: PH symmetry, causality, Matsubara moments, and Kondo screening
        r_int = eq.solve_finite_t_anderson_impurity(
            [1.0, 6.0, 30.0, 120.0],
            U_f_meV=4.0,
            bath_geometry="star",
            bath_energies_meV=[-1.2, -0.3, 0.3, 1.2],
            bath_hybridizations_meV=[0.35, 0.45, 0.45, 0.35],
            n_matsubara=128,
        )
        self.assertTrue(r_int.is_particle_hole_symmetric)
        assert r_int.ph_symmetry_max_abs_error is not None
        self.assertLess(r_int.ph_symmetry_max_abs_error, 1.0e-12)
        self.assertLessEqual(r_int.causality_max_violation_meV, 1.0e-13)
        self.assertLess(r_int.hartree_high_freq_abs_error_meV, 5.0e-4)
        self.assertLess(r_int.moment1_high_freq_abs_error_meV2, 5.0e-3)
        # Curie*T decreases at low T due to Kondo singlet screening
        t_chi = r_int.temperatures_K * r_int.chi_f_local_kubo_emu_per_mol
        self.assertLess(float(t_chi[0]), float(t_chi[1]))

        # 3. Low-T convergence to independent zero-T continued-fraction Lanczos solver
        cmp0 = eq.compare_finite_t_impurity_with_zero_t_lanczos(n_sites=4, low_temperature_K=0.05)
        self.assertLess(cmp0["occupancy_abs_diff"], 1.0e-12)
        self.assertLess(cmp0["double_occupancy_abs_diff"], 1.0e-12)
        self.assertLess(cmp0["retarded_greens_max_abs_diff"], 1.0e-10)
        self.assertLess(cmp0["spectral_A_max_abs_diff"], 1.0e-10)

    def test_stage3_single_band_ed_dmft_mott_transition_and_bath_audit(self) -> None:
        # 1. U = 0 non-interacting Bethe-lattice fixed point
        dmft_u0 = eq.run_ed_dmft(U_meV=0.0, t_meV=1.0, temperature_K=2.0, lattice="bethe", n_bath=4)
        self.assertTrue(dmft_u0.converged)
        self.assertEqual(dmft_u0.phase_diagnosis, "noninteracting_metal")
        self.assertLess(float(np.max(np.abs(dmft_u0.self_energy_matsubara_meV))), 1.0e-11)
        self.assertAlmostEqual(dmft_u0.quasiparticle_weight_z, 1.0, places=10)

        # 2. Correlated Fermi liquid (U = D = 2 meV) vs Mott insulator (U = 3.6 D = 7.2 meV)
        dmft_fl = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4)
        dmft_mi = eq.run_ed_dmft(
            U_meV=7.2, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4, initial_guess="insulating"
        )
        self.assertTrue(dmft_fl.converged)
        self.assertTrue(dmft_mi.converged)
        self.assertEqual(dmft_fl.phase_diagnosis, "correlated_fermi_liquid")
        self.assertEqual(dmft_mi.phase_diagnosis, "mott_insulator")
        self.assertGreater(dmft_fl.quasiparticle_weight_z, 0.60)
        self.assertLess(dmft_mi.quasiparticle_weight_z, 0.06)
        self.assertLess(dmft_mi.double_occupancy, 0.25 * dmft_fl.double_occupancy)

        # 3. Bath-discretization & frequency-weight sensitivity audit
        audit = eq.audit_ed_dmft_bath_sensitivity(
            U_meV=2.0,
            t_meV=1.0,
            temperature_K=1.5,
            n_bath_values=(2, 4),
            weight_powers=(0.5, 1.0),
            initial_guesses=("metallic",),
        )
        self.assertTrue(audit.consistent_phase_across_runs)
        self.assertLess(audit.z_spread, 0.08)

    def test_stage4_bilayer_rung_cdmft_exact_limits_guardrails_and_mubs(self) -> None:
        # 1. Exact U = 0, J_perp = 0 bilayer metal
        c_u0 = eq.run_bilayer_rung_cdmft(
            U_meV=0.0, t_meV=1.0, t_perp_meV=0.6, J_perp_meV=0.0, temperature_K=2.0, n_bath=4
        )
        self.assertTrue(c_u0.converged)
        self.assertLess(float(np.max(np.abs(c_u0.sigma_bonding_matsubara_meV))), 1.0e-11)
        self.assertGreater(c_u0.bonding_occupancy, c_u0.antibonding_occupancy)

        # 2. Exact t = 0 atomic 16-state Hubbard-Heisenberg dimer limit
        c_at2 = eq.run_bilayer_rung_cdmft(
            U_meV=5.0, t_meV=0.0, t_perp_meV=1.1, J_perp_meV=0.6, temperature_K=2.5, n_bath=2
        )
        c_at0 = eq.run_bilayer_rung_cdmft(
            U_meV=5.0, t_meV=0.0, t_perp_meV=1.1, J_perp_meV=0.6, temperature_K=2.5, n_bath=0
        )
        self.assertLess(float(np.max(np.abs(c_at2.g_bonding_matsubara - c_at0.g_bonding_matsubara))), 1.0e-13)
        self.assertAlmostEqual(c_at2.rung_spin_corr_s0_dot_s1, c_at0.rung_spin_corr_s0_dot_s1, places=12)

        # 3. Exact t_perp = 0, J_perp = 0 decoupling into two Stage-3 single-site ED-DMFT copies
        d1 = eq.run_ed_dmft(U_meV=3.0, t_meV=1.0, temperature_K=1.8, lattice="bethe", n_bath=2, tol_meV=1.0e-7)
        c2 = eq.run_bilayer_rung_cdmft(
            U_meV=3.0,
            t_meV=1.0,
            t_perp_meV=0.0,
            J_perp_meV=0.0,
            temperature_K=1.8,
            lattice="bethe",
            n_bath=4,
            tol_meV=1.0e-7,
        )
        self.assertLess(float(np.max(np.abs(c2.g00_matsubara - d1.g_imp_matsubara))), 1.0e-7)
        self.assertLess(float(np.max(np.abs(c2.g01_matsubara))), 1.0e-13)
        self.assertLess(abs(c2.rung_spin_corr_s0_dot_s1), 1.0e-13)

        # 4. Bath-discretization audit (N_b = 2 <-> 4) & finite-cluster comparison across J_perp
        c_j = eq.run_bilayer_rung_cdmft(
            U_meV=6.0,
            t_meV=1.0,
            t_perp_meV=1.0,
            J_perp_meV=0.8,
            temperature_K=2.0,
            n_bath=2,
            audit_bath_discretization=True,
        )
        self.assertIsNotNone(c_j.bath_size_sensitivity_audit)
        self.assertLess(c_j.rung_spin_corr_s0_dot_s1, -0.45)

        cmp_cl = eq.compare_bilayer_cdmft_and_clusters(
            U_meV=6.0,
            t_meV=1.0,
            t_perp_meV=1.0,
            J_perp_values_meV=(0.0, 1.0),
            n_bath=2,
            cluster_geometries=((2, 2),),
        )
        r_j0, r_j1 = cmp_cl["records"][0], cmp_cl["records"][1]
        self.assertLess(r_j1["cdmft"]["rung_spin_corr_s0_dot_s1"], r_j0["cdmft"]["rung_spin_corr_s0_dot_s1"])
        self.assertLess(
            r_j1["finite_clusters"][0]["interlayer_rung_spin_corr"],
            r_j0["finite_clusters"][0]["interlayer_rung_spin_corr"],
        )

        # 5. Deterministic guardrails against intractable 2x2x2+bath thermal ED and broken-symmetry Nambu baths
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_bilayer_rung_cdmft(n_cluster_sites=8)
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_bilayer_rung_cdmft(allow_broken_symmetry_superconductivity=True)

        # 6. Runtime MUB mutual-unbiasedness verification across prime, prime-power, and composite dimensions d = 2..12
        for d in range(2, 13):
            bases = _local_collapse_bases(d)
            self.assertGreaterEqual(len(bases), 2)
            for ia in range(len(bases)):
                self.assertTrue(np.allclose(bases[ia].conj().T @ bases[ia], np.eye(d), atol=1.0e-12))
                for ib in range(ia + 1, len(bases)):
                    ov_sq = np.abs(bases[ia].conj().T @ bases[ib]) ** 2
                    self.assertTrue(np.allclose(ov_sq, np.full((d, d), 1.0 / float(d)), atol=1.0e-11))


if __name__ == "__main__":
    unittest.main(verbosity=2)
