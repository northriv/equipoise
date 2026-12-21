# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Lightweight single-CPU unit tests for `equipoise.cluster_expansion`:
  - Sanchez-Ducastelle-Gratias [Physica A 128, 334 (1984)] orthonormal point basis for M = 2, 3, 4,
  - Space-group discovery & correlation-vector invariance under crystal symmetries and non-diagonal
    sqrt(2) x sqrt(2) x 1 supercells,
  - Exact analytic Hat-matrix LOOCV parity against brute-force N-fold leave-one-out refitting,
    LASSO sparse ECI recovery, and held-out out-of-sample validation,
  - Multi-sublattice coupled cation + anion canonical Kawasaki swap detailed balance (never swapping
    cations onto anion sites) and Parallel-Tempering MC vs exact partition-function enumeration,
  - Falsifiability negative controls (`assert_falsifiable`).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.verification import assert_falsifiable, batch_zscore, within


def _make_layered_cation_anion_cell() -> eq.CrystalStructure:
    """
    Generic tetragonal layered unit cell with:
      - site 0 (`A_inner`, z=0): 12-coord inner perovskite cation site,
      - site 1 (`A_spacer`, z=0.28): 9-coord rock-salt spacer cation site,
      - site 2 (`X_apical_in`, z=0.5): inner bridging apical anion site,
      - site 3 (`X_apical_out`, z=0.18): outer rock-salt apical anion site,
      - site 4 (`B_fixed`, z=0.09): spectator transition-metal site.
    """
    lat = np.diag([3.85, 3.85, 14.0])
    specs = [
        ("A_in", "La", (0.0, 0.0, 0.00)),
        ("A_sp", "La", (0.5, 0.5, 0.28)),
        ("X_in", "O", (0.0, 0.0, 0.50)),
        ("X_out", "O", (0.0, 0.0, 0.18)),
        ("B_tm", "Ni", (0.0, 0.0, 0.09)),
    ]
    sites = [
        eq.CrystalSite(
            index=i,
            label=lbl,
            element=el,
            frac_coords=fc,
            cart_coords_angstrom=tuple(float(c) for c in (np.asarray(fc) @ lat)),
        )
        for i, (lbl, el, fc) in enumerate(specs)
    ]
    return eq.CrystalStructure(lattice_vectors_angstrom=lat, sites=sites, formula="La2NiO2")


class TestClusterExpansionAndSwapMC(unittest.TestCase):
    def test_sanchez_orthonormal_point_basis_and_ising_reduction(self) -> None:
        phi1 = eq.sanchez_point_basis(1)
        self.assertEqual(phi1.shape, (1, 0))

        phi2 = eq.sanchez_point_basis(2)
        # analytic: Sanchez-Ducastelle-Gratias M=2 binary basis is [-1, +1]^T
        np.testing.assert_allclose(phi2[:, 0], np.array([-1.0, 1.0]), atol=1.0e-14)

        for m in (2, 3, 4, 5):
            phi = eq.sanchez_point_basis(m)
            self.assertEqual(phi.shape, (m, m - 1))
            # analytic: zero uniform average (1/M) sum_s phi_alpha(s) = 0
            np.testing.assert_allclose(np.mean(phi, axis=0), np.zeros(m - 1), atol=1.0e-13)
            # analytic: discrete orthonormality (1/M) Phi^T Phi = I_{M-1}
            gram = (phi.T @ phi) / float(m)
            np.testing.assert_allclose(gram, np.eye(m - 1), atol=1.0e-13)

    def test_space_group_invariance_and_nondiagonal_supercell_correlations(self) -> None:
        prim = _make_layered_cation_anion_cell()
        cs = eq.build_cluster_space(
            prim,
            {
                "A_in": ("La", "Pr", "Ba"),
                "A_sp": ("La", "Ba"),
                "X_in": ("O", "F"),
                "X_out": ("O", "F"),
                "B_tm": ("Ni",),
            },
            sublattice_labels={0: "A_in", 1: "A_sp", 2: "X_in", 3: "X_out", 4: "B_tm"},
            pair_cutoff_angstrom=4.2,
            triplet_cutoff_angstrom=4.0,
        )
        # C_4v tetragonal symmetry (8 operations preserving oriented z coords)
        self.assertGreaterEqual(len(cs.space_group_ops), 8)
        # Spectator site B_tm has M=1 and must not appear in active_site_indices
        self.assertEqual(cs.active_site_indices, (0, 1, 2, 3))

        # Non-diagonal sqrt(2) x sqrt(2) x 1 supercell P = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]] (det = 2)
        p_rot = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        mp_rot = eq.build_supercell_mapping(cs, p_rot)
        self.assertEqual(mp_rot.num_primitive_cells, 2)

        occ = eq.build_random_supercell_configuration(mp_rot, seed=7)
        st = mp_rot.decode_structure(occ)
        corr_direct = eq.compute_correlation_vector(cs, st)
        corr_from_occ = eq.compute_correlation_vector(cs, occ, mapping=mp_rot)
        np.testing.assert_allclose(corr_direct, corr_from_occ, atol=1.0e-13)

        # Rotate the supercell configuration by 90 deg in the ab plane: x' = -y, y' = x
        q_90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rot_sites = []
        rot_lat = mp_rot.template_supercell.lattice_vectors_angstrom @ q_90
        # Map rotated Cartesian sites back onto mp_rot's lattice
        sc_inv = np.linalg.inv(mp_rot.template_supercell.lattice_vectors_angstrom)
        for s in st.sites:
            r_new = np.asarray(s.cart_coords_angstrom) @ q_90
            f_new = np.mod(r_new @ sc_inv, 1.0)
            c_new = f_new @ mp_rot.template_supercell.lattice_vectors_angstrom
            rot_sites.append(
                eq.CrystalSite(
                    index=s.index,
                    label=s.label,
                    element=s.element,
                    frac_coords=(float(f_new[0]), float(f_new[1]), float(f_new[2])),
                    cart_coords_angstrom=(float(c_new[0]), float(c_new[1]), float(c_new[2])),
                )
            )
        st_rot = eq.CrystalStructure(
            lattice_vectors_angstrom=mp_rot.template_supercell.lattice_vectors_angstrom.copy(),
            sites=rot_sites,
            formula=st.formula,
        )
        _ = rot_lat
        corr_rot = eq.compute_correlation_vector(cs, st_rot)
        # analytic: C4 symmetry operation of the crystal must leave every orbit correlation strictly invariant
        np.testing.assert_allclose(corr_rot, corr_direct, atol=1.0e-12)

    def test_ridge_analytic_loocv_lasso_sparsity_and_holdout_recovery(self) -> None:
        prim = _make_layered_cation_anion_cell()
        cs = eq.build_cluster_space(
            prim,
            {"A_in": ("La", "Sr"), "A_sp": ("La", "Sr"), "X_in": ("O", "F"), "X_out": ("O", "F"), "B_tm": ("Ni",)},
            sublattice_labels={0: "A_in", 1: "A_sp", 2: "X_in", 3: "X_out", 4: "B_tm"},
            pair_cutoff_angstrom=4.5,
        )
        # Sparse ground-truth ECI vector (only 4 non-zero orbits out of cs.num_orbits)
        true_eci = np.zeros(cs.num_orbits, dtype=np.float64)
        true_eci[0] = -12.5
        true_eci[1] = 0.08
        true_eci[2] = -0.07
        if cs.num_orbits > 5:
            true_eci[5] = -0.035  # attractive Sr-F or in-plane pair coupling

        entries = []
        mp_a = eq.build_supercell_mapping(cs, (2, 1, 1))
        mp_b = eq.build_supercell_mapping(cs, (2, 2, 1))
        for k in range(22):
            mp_k = mp_a if k < 10 else mp_b
            occ_k = eq.build_random_supercell_configuration(mp_k, seed=300 + k)
            ham_true = eq.compile_supercell_hamiltonian(cs, mp_k.template_supercell, eci_eV=true_eci)
            e_tot = ham_true.total_energy_eV(occ_k)
            # Also verify compiled Hamiltonian == N_cells * sum(m_nu * J_nu * Pi_nu) identically (even at L=1,2!)
            corr_k = eq.compute_correlation_vector(cs, occ_k, mapping=mp_k)
            mults = np.array([o.multiplicity for o in cs.orbits], dtype=np.float64)
            e_from_corr = float(mp_k.num_primitive_cells) * float(np.dot(corr_k, mults * true_eci))
            self.assertAlmostEqual(e_tot, e_from_corr, places=11)
            entries.append((mp_k.decode_structure(occ_k), e_tot))

        # 1) Verify closed-form Hat-matrix Ridge LOOCV against brute-force N-fold leave-one-out refits
        alpha_test = 1.0e-2
        fit_ridge = eq.fit_cluster_expansion(
            cs, entries, method="ridge", alpha=alpha_test, holdout_indices=(18, 19, 20, 21)
        )
        tr_entries = entries[:18]
        brute_sq = []
        for leave_out in range(len(tr_entries)):
            sub = [tr_entries[j] for j in range(len(tr_entries)) if j != leave_out]
            sub_fit = eq.fit_cluster_expansion(cs, sub, method="ridge", alpha=alpha_test)
            st_lo, e_lo = tr_entries[leave_out]
            mp_lo = eq.build_supercell_mapping(cs, st_lo)
            pred_lo = sub_fit.predict_energy_per_prim_eV(st_lo, mapping=mp_lo)
            actual_lo = e_lo / float(mp_lo.num_primitive_cells)
            brute_sq.append((actual_lo - pred_lo) ** 2)
        brute_loocv_meV = 1000.0 * math.sqrt(float(np.mean(brute_sq)))
        # analytic: Sherman-Morrison Hat-matrix identity r_i / (1 - H_ii) equals exact N-fold LOO refit
        self.assertAlmostEqual(fit_ridge.certificate.loocv_rmse_meV_per_prim, brute_loocv_meV, places=8)

        # 2) Sparse LASSO recovery on held-out structures
        fit_lasso = eq.fit_cluster_expansion(
            cs, entries, method="lasso", alpha=1.0e-6, holdout_indices=(18, 19, 20, 21)
        )
        self.assertGreater(fit_lasso.certificate.residual_dof, 0)
        assert fit_lasso.certificate.holdout_rmse_meV_per_prim is not None
        self.assertLess(fit_lasso.certificate.holdout_rmse_meV_per_prim, 0.2)
        np.testing.assert_allclose(fit_lasso.eci_eV, true_eci, atol=1.0e-4)

    def test_coupled_cation_anion_swap_mc_detailed_balance_and_exact_enumeration(self) -> None:
        """
        Simultaneously equilibrates partially overlapping cation sublattices (`A_in`: La/Pr/Ba,
        `A_sp`: La/Ba) and anion sublattices (`X_in`: O/F, `X_out`: O/F), verifying:
          1. Cations never leak onto anion sites and `Pr` never leaks onto `A_sp`,
          2. Exact detailed balance holds on the multi-domain canonical Markov matrix,
          3. Multi-seed Parallel-Tempering MC matches `exact_configurational_thermodynamics` for
             site preferences (`Ba` -> `A_sp`, `Pr` -> `A_in`, `F` -> `X_out`) and energy.
        """
        prim = _make_layered_cation_anion_cell()
        cs = eq.build_cluster_space(
            prim,
            {
                "A_in": ("La", "Pr", "Ba"),
                "A_sp": ("La", "Ba"),
                "X_in": ("O", "F"),
                "X_out": ("O", "F"),
                "B_tm": ("Ni",),
            },
            sublattice_labels={0: "A_in", 1: "A_sp", 2: "X_in", 3: "X_out", 4: "B_tm"},
            pair_cutoff_angstrom=3.5,
        )
        # Assign strong physical site preferences via singlet ECIs:
        #   - Ba strongly prefers A_sp over A_in;
        #   - F prefers X_out over X_in (protecting inner bridging O!).
        eci = np.zeros(cs.num_orbits, dtype=np.float64)
        for orb in cs.orbits:
            if orb.label == "singlet:A_sp[phi1]":
                eci[orb.orbit_index] = -0.11  # phi1(La)=-1, phi1(Ba)=+1 -> favors Ba on A_sp
            elif orb.label == "singlet:A_in[phi1]":
                eci[orb.orbit_index] = +0.09  # phi1=(-sqrt(3/2), 0, +sqrt(3/2)) for (La, Pr, Ba) -> penalizes Ba on A_in
            elif orb.label == "singlet:X_in[phi1]":
                eci[orb.orbit_index] = +0.12  # phi1(O)=-1, phi1(F)=+1 -> penalizes F on inner apical site
            elif orb.label == "singlet:X_out[phi1]":
                eci[orb.orbit_index] = -0.08  # favors F on outer apical site
            elif orb.order == 2:
                eci[orb.orbit_index] = -0.025  # local Ba-F attraction across spacer-apical bond (2.38 A)

        ham = eq.compile_supercell_hamiltonian(cs, (2, 1, 1), eci_eV=eci)
        # Stoichiometry in (2, 1, 1) (2 A_in, 2 A_sp, 2 X_in, 2 X_out):
        # Cations: La=2, Pr=1, Ba=1; Anions: O=3, F=1
        counts = {"La": 2, "Pr": 1, "Ba": 1, "O": 3, "F": 1}

        db = eq.audit_canonical_swap_detailed_balance(ham, counts, temperature_K=900.0)
        self.assertLess(db["max_row_sum_error"], 1.0e-14)
        self.assertLess(db["max_detailed_balance_violation"], 1.0e-14)
        self.assertLess(db["max_stationary_distribution_error"], 1.0e-14)

        temps = (600.0, 1200.0)
        exact = eq.exact_configurational_thermodynamics(
            ham, temperatures_K=temps, ensemble="canonical", species_counts=counts
        )
        ref_600 = exact["points"][0]
        # Physics check on exact reference: Ba prefers A_sp (>0.5 possible up to 0.5 since 1 Ba / 2 A_sp sites)
        self.assertGreater(ref_600["sublattice_occupancies"]["A_sp"]["Ba"], 0.40)
        self.assertGreater(ref_600["sublattice_occupancies"]["X_out"]["F"], 0.40)
        # Pr is strictly forbidden on A_sp, so all 1 Pr must sit on A_in (occupancy = 1/2 = 0.5 identically)
        self.assertAlmostEqual(ref_600["sublattice_occupancies"]["A_in"]["Pr"], 0.5, places=12)

        ref_vec = np.array(
            [
                ref_600["mean_energy_eV_per_prim"],
                ref_600["sublattice_occupancies"]["A_sp"]["Ba"],
                ref_600["sublattice_occupancies"]["X_out"]["F"],
            ],
            dtype=np.float64,
        )
        batches = []
        for b in range(6):
            mc = eq.run_configurational_mc(
                ham,
                species_counts=counts,
                temperatures_K=temps,
                n_equilibration_sweeps=100,
                n_production_sweeps=260,
                sample_interval_sweeps=1,
                seed=50 + 17 * b,
            )
            self.assertLess(mc.max_energy_drift_eV, 1.0e-12)
            p600 = mc.point_at(600.0)
            self.assertAlmostEqual(p600.sublattice_occupancies["A_in"]["Pr"], 0.5, places=12)
            batches.append(
                [
                    p600.mean_energy_eV_per_prim,
                    p600.sublattice_occupancies["A_sp"]["Ba"],
                    p600.sublattice_occupancies["X_out"]["F"],
                ]
            )

        zs = batch_zscore(np.array(batches, dtype=np.float64), ref_vec)
        # tuned: 3.5-sigma multi-batch z-test against exact partition function
        self.assertTrue(within(zs["z"], 3.5), msg=f"Canonical MC z-score too large: {zs}")

        # Falsifiability negative control: comparing T=600 K MC batches against T=1800 K exact reference MUST fail
        exact_wrong_T = eq.exact_configurational_thermodynamics(
            ham, temperatures_K=(1800.0,), ensemble="canonical", species_counts=counts
        )["points"][0]
        wrong_vec = np.array(
            [
                exact_wrong_T["mean_energy_eV_per_prim"],
                exact_wrong_T["sublattice_occupancies"]["A_sp"]["Ba"],
                exact_wrong_T["sublattice_occupancies"]["X_out"]["F"],
            ],
            dtype=np.float64,
        )
        arr_batches = np.array(batches, dtype=np.float64)
        assert_falsifiable(
            lambda target_ref: within(batch_zscore(arr_batches, target_ref)["z"], 3.5),
            ref_vec,
            wrong_vec,
            what="canonical_swap_mc_vs_exact_enumeration",
        )

    def test_semi_grand_canonical_mc_and_warren_cowley_sro(self) -> None:
        lat = np.diag([3.0, 3.0, 10.0])
        prim = eq.CrystalStructure(
            lattice_vectors_angstrom=lat,
            sites=[eq.CrystalSite(0, "X", "O", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
            formula="O",
        )
        cs = eq.build_cluster_space(prim, {0: ("O", "F")}, pair_cutoff_angstrom=3.2)
        # Antiferromagnetic / checkerboard O-F ordering: J_pair > 0 gives negative Warren-Cowley alpha_1(O-F) < 0
        eci = np.array([0.0, 0.0, 0.035], dtype=np.float64)
        mu = {"F": 0.02}
        ham = eq.compile_supercell_hamiltonian(cs, (2, 2, 1), eci_eV=eci, chemical_potentials_eV=mu)

        exact = eq.exact_configurational_thermodynamics(
            ham, temperatures_K=(700.0,), ensemble="semi_grand_canonical", sro_cutoff_angstrom=3.2
        )["points"][0]
        ref_vec = np.array(
            [exact["mean_energy_eV_per_prim"], exact["sublattice_occupancies"]["X"]["F"]],
            dtype=np.float64,
        )
        # Checkerboard O-F attraction must yield negative 1NN Warren-Cowley alpha^{O-F} < 0
        self.assertLess(exact["warren_cowley_shells"][0]["warren_cowley_alpha"]["O-F"], -0.15)

        batches = []
        for b in range(6):
            mc = eq.run_configurational_mc(
                ham,
                ensemble="semi_grand_canonical",
                temperatures_K=(700.0, 1500.0),
                n_equilibration_sweeps=100,
                n_production_sweeps=250,
                sample_interval_sweeps=1,
                sro_cutoff_angstrom=3.2,
                seed=900 + 23 * b,
            )
            p = mc.point_at(700.0)
            batches.append([p.mean_energy_eV_per_prim, p.sublattice_occupancies["X"]["F"]])

        zs = batch_zscore(np.array(batches, dtype=np.float64), ref_vec)
        # tuned: 3.5-sigma multi-batch z-test against exact 2^4=16 semi-grand-canonical partition function
        self.assertTrue(within(zs["z"], 3.5), msg=f"Semi-grand-canonical MC z-score too large: {zs}")


if __name__ == "__main__":
    unittest.main()
