# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Golden-value regression test suite across all 15 supported Equipoise model families.

Pins exact numerical benchmarks cited in `README.md` and `README.ja.md` (cross-checked via
independent exact diagonalization) so any change to Hamiltonian conventions, symmetry sector
projections, or `UnitaryFrame` / `EffectiveModel` transformations is immediately detected.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.lab import SolverRefusalError, SpinModelSpec, list_supported_models, run_experiment  # noqa: E402


class TestReadmeGolden15Families(unittest.TestCase):
    def test_all_15_model_families_registered(self):
        families = {m["family"] for m in list_supported_models()}
        expected = {
            "kitaev_honeycomb",
            "kitaev_heisenberg",
            "jkgamma_j3",
            "toric_code_2d",
            "heisenberg_xyz_chain",
            "hyperhoneycomb_3d",
            "hubbard_1d",
            "hubbard_2d",
            "tv_chain_1d",
            "spin1_haldane_chain",
            "bose_hubbard_1d",
            "anderson_impurity_1d",
            "kondo_lattice_1d",
            "periodic_anderson_1d",
            "multilayer_hubbard_2d",
            "tj_lattice",
            "triangular_2d",
            "kagome_2d",
            "shastry_sutherland_2d",
            "custom_spin_lattice",
            "custom_fermion_lattice",
        }
        self.assertEqual(families, expected)

    def test_spin_half_topological_and_frustrated_families_1_to_6(self):
        # 1. kitaev_honeycomb: zero-field free_majorana vs ED & CAMPS + finite-field QMC refusal
        sp_kit0 = SpinModelSpec(family="kitaev_honeycomb", l1=3, l2=2, boundary="cylinder", K=1.0)
        r_maj = run_experiment(sp_kit0, solver="free_majorana", use_cpp=False)
        r_ed0 = run_experiment(sp_kit0, solver="ed", compute_gap=False, use_cpp=False)
        r_camps0 = run_experiment(sp_kit0, solver="camps", chi_max=16, n_sweeps=8, n_trials=1, use_cpp=False)
        self.assertAlmostEqual(r_maj["observables"]["mean_flux"], 1.0, places=12)
        self.assertAlmostEqual(
            r_ed0["observables"]["energy_per_spin"],
            r_maj["observables"]["energy_per_spin"],
            delta=1e-10,
        )
        self.assertAlmostEqual(
            r_camps0["observables"]["energy_per_spin"],
            r_maj["observables"]["energy_per_spin"],
            delta=1e-5,
        )
        sp_kit_h = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=1.0, h111=0.20)
        with self.assertRaises(SolverRefusalError):
            run_experiment(sp_kit_h, solver="majorana_qmc", use_cpp=False)

        # 2. kitaev_heisenberg: exact 4-sublattice Klein duality (J, K) <-> (-J, K + 2J) on 2x2 torus
        sp_kh1 = SpinModelSpec(family="kitaev_heisenberg", l1=2, l2=2, boundary="torus", J=0.30, K=0.50)
        sp_kh2 = SpinModelSpec(family="kitaev_heisenberg", l1=2, l2=2, boundary="torus", J=-0.30, K=1.10)
        r_kh1 = run_experiment(sp_kh1, solver="ed", compute_gap=False, use_cpp=False)
        r_kh2 = run_experiment(sp_kh2, solver="ed", compute_gap=False, use_cpp=False)
        self.assertAlmostEqual(
            r_kh1["observables"]["energy_per_spin"],
            r_kh2["observables"]["energy_per_spin"],
            delta=1e-10,
        )

        # 3. jkgamma_j3: magnetic-field AFM J-K-Gamma-J3 ED vs CAMPS parity on 2x2 torus
        sp_jkg = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="torus",
            J=0.40,
            K=1.0,
            Gamma=0.15,
            J3=0.10,
            B_cryst=(0.20, 0.0, 0.0),
        )
        r_jkg_ed = run_experiment(sp_jkg, solver="ed", compute_gap=False, use_cpp=False)
        r_jkg_c = run_experiment(sp_jkg, solver="camps", chi_max=16, n_sweeps=8, n_trials=1, use_cpp=False)
        self.assertAlmostEqual(
            r_jkg_c["observables"]["energy_per_spin"],
            r_jkg_ed["observables"]["energy_per_spin"],
            delta=5e-5,
        )

        # 4. toric_code_2d: stabilizer exact ground state on 4x4 torus (P = 32)
        sp_tc = SpinModelSpec(family="toric_code_2d", l1=4, l2=4, boundary="torus")
        r_tc = run_experiment(sp_tc, solver="stabilizer", use_cpp=False)
        self.assertAlmostEqual(r_tc["observables"]["energy_per_spin"], -1.0, places=12)
        self.assertAlmostEqual(r_tc["observables"]["mean_flux"], 1.0, places=12)
        self.assertAlmostEqual(r_tc["observables"]["mean_star"], 1.0, places=12)

        # 5. heisenberg_xyz_chain: README L=16 PBC Heisenberg & XX CFT chord-length <S_R^2> slopes + open-chain (vacancy) slope
        sp_heis16 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=16, boundary="periodic", J=1.0)
        ob_h16 = run_experiment(sp_heis16, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_h16["energy"], -7.14229636, delta=1e-5)  # ref: N=16 PBC Heisenberg ED (Bethe ansatz)
        # CFT: <S_R^2> = 3 Var(S^z_R) grows as (3 K / (2 pi^2)) ln(chord), K = 1/2 -> 3/(2 pi^2) = 0.15198;
        # at L = 16 the marginal log corrections shift the fit by +2.8%, so allow 5%.
        self.assertAlmostEqual(ob_h16["tll_cft_s2_slope_fitted"], 3.0 / (2.0 * math.pi ** 2), delta=0.05 * 3.0 / (2.0 * math.pi ** 2))
        self.assertAlmostEqual(ob_h16["tll_cft_s2_slope_fitted"], 0.15631, delta=3e-4)  # snapshot: L=16 fit
        # snapshot: block <S^2> profile of this code at L=16 (regression; R=1 is exactly 3/4)
        for got, exp in zip(ob_h16["block_s2_profile"][:4], [0.7500, 0.6072, 0.8349, 0.7448]):
            self.assertAlmostEqual(got, exp, delta=3e-4)

        sp_xx16 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=16, boundary="periodic", Jx=1.0, Jy=1.0, Jz=0.0)
        ob_xx16 = run_experiment(sp_xx16, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        # CFT (free fermions, K = 1): Var(S^z_R) slope 1/pi^2 = 0.10132; L = 16 fit is 2.0% below.
        self.assertAlmostEqual(ob_xx16["tll_cft_sz2_slope_fitted"], 1.0 / math.pi ** 2, delta=0.05 / math.pi ** 2)
        self.assertAlmostEqual(ob_xx16["tll_cft_sz2_slope_fitted"], 0.09929, delta=3e-4)  # snapshot: L=16 fit

        sp_xx_vac = SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=17, boundary="periodic", Jx=1.0, Jy=1.0, Jz=0.0, vacancy_sites=[0]
        )
        ob_xx_vac = run_experiment(sp_xx_vac, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        # Open chain after the vacancy: even/odd-resolved fit of the smooth part. Boundary CFT halves the slope,
        # 1 / (2 pi^2) = 0.05066 (the earlier fit with a decaying staggered term gave 0.04148, 18% low, which
        # this 5% bound rejects); the L = 16 fit is 1.2% above.
        self.assertAlmostEqual(ob_xx_vac["tll_cft_sz2_slope_fitted"], 1.0 / (2.0 * math.pi ** 2), delta=0.05 / (2.0 * math.pi ** 2))
        self.assertAlmostEqual(ob_xx_vac["tll_cft_sz2_slope_fitted"], 0.05125, delta=3e-4)  # snapshot: L=16 fit

        # 6. hyperhoneycomb_3d: ground state of the 32 spins of the 2x2x2 torus (S = sigma/2). Loops around this small torus
        #    are shorter than the decagons, and the lowest state has flux -1 in every decagon.
        sp_hh = SpinModelSpec(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, K=1.0)
        ob_hh = run_experiment(sp_hh, solver="free_majorana", use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_hh["mean_flux"], -1.0, places=12)
        # ref: exact diagonalisation in flux sectors, docs/audits/audit_repro_wp60.py (V38-1): -7.766563146 at K = 1.2
        self.assertAlmostEqual(ob_hh["energy_per_spin"], -7.766563146 / 1.2 / 32, places=9)

    def test_fermionic_chains_and_ladders_7_to_9(self):
        # 7. hubbard_1d: README L=6 open doped chain (N = 2 up + 2 dn) Wick zero, attractive U=-3, repulsive U=+4
        for u_val, exp_pair in [(0.0, 0.0), (-3.0, 0.317390), (4.0, -0.082288)]:
            sp_h1 = SpinModelSpec(
                family="hubbard_1d", n_sites=6, boundary="open", t=1.0, U=u_val, n_up=2, n_down=2
            )
            ob_h1 = run_experiment(sp_h1, solver="ed", compute_gap=False, use_cpp=False)["observables"]
            self.assertAlmostEqual(ob_h1["pair_swave_conn_nonlocal_sum"], exp_pair, delta=3e-5)

        # 8. hubbard_2d: README 4x2 doped repulsive ladder (U=4, t_perp=1.2, N=3 up + 3 dn) d-wave-like sign reversal
        sp_lad = SpinModelSpec(
            family="hubbard_2d", l1=4, l2=2, boundary="open", t=1.0, t_perp=1.2, U=4.0, n_up=3, n_down=3
        )
        ob_lad = run_experiment(sp_lad, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_lad["pair_rung_singlet_conn_nonlocal_sum"], 0.0896, delta=3e-4)
        self.assertAlmostEqual(ob_lad["pair_rung_leg_cross_conn_sum"], -0.0498, delta=3e-4)
        self.assertAlmostEqual(ob_lad["spin_gap"], 0.1167, delta=3e-4)

        sp_weak = SpinModelSpec(
            family="hubbard_2d", l1=4, l2=2, boundary="open", t=1.0, t_perp=0.2, U=4.0, n_up=3, n_down=3
        )
        ob_weak = run_experiment(sp_weak, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        self.assertEqual(ob_weak["dominant_pairing_candidate"], "weak_rung_coupling")

        # 9. tv_chain_1d: README L=10 open half-filled V/t=2.0 (~60% half-cut S_EE reduction in 12-coset CAMPS)
        sp_tv = SpinModelSpec(family="tv_chain_1d", n_sites=10, boundary="open", t=1.0, V=2.0, n_elec=5)
        ob_tv_ed = run_experiment(sp_tv, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        ob_tv_c = run_experiment(
            sp_tv, solver="camps", chi_max=8, n_sweeps=8, n_trials=2, use_cpp=False
        )["observables"]
        self.assertAlmostEqual(ob_tv_c["energy_per_spin"], ob_tv_ed["energy_per_spin"], delta=1e-4)
        self.assertLess(ob_tv_c["half_cut_entropy"], 0.35)

    def test_spin1_and_bose_hubbard_families_10_to_11(self):
        # 10. spin1_haldane_chain: README AKLT L=10 open & Heisenberg L=8 open
        sp_aklt = SpinModelSpec(
            family="spin1_haldane_chain", n_sites=10, boundary="open", J=1.0, beta_bq=1.0 / 3.0
        )
        ob_aklt = run_experiment(sp_aklt, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_aklt["energy"] / 9.0, -2.0 / 3.0, delta=1e-9)
        self.assertAlmostEqual(ob_aklt["haldane_gap"], 0.739689, delta=1e-5)
        self.assertLess(ob_aklt["edge_triplet_splitting"], 1e-11)
        self.assertAlmostEqual(ob_aklt["string_order_bulk"], 0.44451, delta=2e-4)

        sp_s1_h8 = SpinModelSpec(family="spin1_haldane_chain", n_sites=8, boundary="open", J=1.0, beta_bq=0.0)
        ob_s1_h8 = run_experiment(sp_s1_h8, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_s1_h8["energy"], -10.1246372, delta=1e-5)
        self.assertAlmostEqual(ob_s1_h8["edge_triplet_splitting"], 0.201879, delta=2e-5)

        # 11. bose_hubbard_1d: README Free Boson L=6 PBC + Unit-filled L=10 open U=1.5 (with cutoff warning) & U=8.0
        sp_b0 = SpinModelSpec(
            family="bose_hubbard_1d", n_sites=6, n_bosons=6, n_max=6, boundary="periodic", t=1.0, U=0.0, V=0.0
        )
        ob_b0 = run_experiment(sp_b0, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_b0["energy"], -12.0, delta=1e-9)
        self.assertAlmostEqual(ob_b0["condensate_fraction"], 1.0, delta=1e-9)

        sp_b15 = SpinModelSpec(
            family="bose_hubbard_1d", n_sites=10, n_bosons=10, n_max=3, boundary="open", t=1.0, U=1.5
        )
        r_b15 = run_experiment(sp_b15, solver="ed", compute_gap=True, use_cpp=False)
        ob_b15 = r_b15["observables"]
        self.assertAlmostEqual(ob_b15["energy_per_site"], -1.33033859, delta=1e-6)
        self.assertAlmostEqual(ob_b15["condensate_fraction"], 0.83951, delta=5e-5)
        self.assertAlmostEqual(ob_b15["luttinger_K_est"], 3.1209, delta=5e-4)
        self.assertAlmostEqual(ob_b15["mott_charge_gap"], 0.17062, delta=5e-5)
        self.assertIn("fock_cutoff_warning", r_b15["certificate"])

        sp_b8 = SpinModelSpec(
            family="bose_hubbard_1d", n_sites=10, n_bosons=10, n_max=3, boundary="open", t=1.0, U=8.0
        )
        ob_b8 = run_experiment(sp_b8, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_b8["energy_per_site"], -0.43994270, delta=1e-6)
        self.assertAlmostEqual(ob_b8["condensate_fraction"], 0.27234, delta=5e-5)
        self.assertAlmostEqual(ob_b8["mott_charge_gap"], 3.21119, delta=5e-5)

    def test_impurity_kondo_pam_and_multilayer_families_12_to_15(self):
        # 12. anderson_impurity_1d: README L=8 open U=6, V_hyb=0.5 & U=0 sum-rule check
        sp_siam0 = SpinModelSpec(family="anderson_impurity_1d", n_sites=6, U=0.0, V_hyb=0.45)
        ob_siam0 = run_experiment(sp_siam0, solver="ed", use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_siam0["impurity_s2"], 0.375, delta=1e-9)
        self.assertAlmostEqual(ob_siam0["spectral_weight_sum"], 1.0, delta=2e-3)

        sp_siam8 = SpinModelSpec(family="anderson_impurity_1d", n_sites=8, U=6.0, V_hyb=0.50)
        ob_siam8 = run_experiment(sp_siam8, solver="ed", use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_siam8["impurity_s2"], 0.71940, delta=5e-5)
        self.assertAlmostEqual(ob_siam8["impurity_bath_singlet_sum"], -0.71940, delta=5e-5)

        # 13. kondo_lattice_1d: README L=6 open Doniach J_H=0.5, J_K=1.25 & doped TSU ferromagnetism
        sp_klm = SpinModelSpec(family="kondo_lattice_1d", n_sites=6, boundary="open", J_K=1.25, J_H=0.50)
        ob_klm = run_experiment(sp_klm, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_klm["energy_per_cell"], -1.554228, delta=2e-5)
        self.assertAlmostEqual(ob_klm["mean_local_kondo_singlet"], -0.3395, delta=3e-4)
        self.assertAlmostEqual(ob_klm["mean_nn_f_spin_corr"], -0.3857, delta=3e-4)
        self.assertAlmostEqual(ob_klm["s_ff_qpi"], 1.7354, delta=5e-4)
        self.assertAlmostEqual(ob_klm["spin_gap"], 0.5340, delta=3e-4)
        self.assertAlmostEqual(ob_klm["charge_gap"], 1.4216, delta=3e-4)

        sp_klm_fm = SpinModelSpec(
            family="kondo_lattice_1d", n_sites=6, boundary="open", n_elec=4, J_K=3.20, J_H=0.0
        )
        ob_klm_fm = run_experiment(sp_klm_fm, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_klm_fm["total_spin_s2"], 2.0, delta=1e-4)

        # 14. periodic_anderson_1d: README L=4 open U=6, V_hyb=0.80, eta=0.12 & Schrieffer-Wolff J_K^SW = 1.6
        sp_pam = SpinModelSpec(
            family="periodic_anderson_1d", n_sites=4, boundary="open", U=6.0, V_hyb=0.80, eta=0.12
        )
        ob_pam = run_experiment(sp_pam, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_pam["quasiparticle_pole_gap_f"], 0.8733, delta=5e-4)
        self.assertAlmostEqual(ob_pam["spin_gap"], 0.0657, delta=3e-4)

        sp_pam_sw = SpinModelSpec(
            family="periodic_anderson_1d", n_sites=4, boundary="open", U=6.0, V_hyb=math.sqrt(1.2)
        )
        ob_pam_sw = run_experiment(sp_pam_sw, solver="ed", compute_gap=True, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_pam_sw["mean_f_double_occupancy"], 0.07414, delta=5e-5)
        self.assertAlmostEqual(ob_pam_sw["mean_f_local_moment_s2"], 0.63879, delta=5e-5)
        self.assertAlmostEqual(ob_pam_sw["mean_local_kondo_singlet"], -0.33499, delta=5e-5)
        self.assertAlmostEqual(ob_pam_sw["spin_gap"], 0.25029, delta=5e-5)

        # 15. multilayer_hubbard_2d: README 2x2x2 bilayer (t_perp=1.4, U=6, J_perp=0.8) & 2x1x2 dimer 4.40x reduction
        sp_ml = SpinModelSpec(
            family="multilayer_hubbard_2d",
            l1=2,
            l2=2,
            n_layers=2,
            boundary="open",
            t=1.0,
            t_perp=1.4,
            U=6.0,
            J_perp=0.8,
            n_up=3,
            n_down=3,
        )
        ob_ml = run_experiment(sp_ml, solver="ed", compute_gap=False, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_ml["energy_per_site"], -1.193580, delta=2e-6)
        self.assertAlmostEqual(ob_ml["pair_interlayer_nonlocal_nn_mean"], 0.01789, delta=3e-5)

        sp_dimer = SpinModelSpec(
            family="multilayer_hubbard_2d",
            l1=2,
            l2=1,
            n_layers=2,
            boundary="open",
            t=0.0,
            t_perp=1.2,
            U=6.0,
            J_perp=0.8,
            n_up=2,
            n_down=2,
        )
        ob_dim_c = run_experiment(sp_dimer, solver="camps", chi_max=16, n_sweeps=6, use_cpp=False)["observables"]
        ob_dim_m = run_experiment(sp_dimer, solver="mps", chi_max=16, n_sweeps=6, use_cpp=False)["observables"]
        self.assertAlmostEqual(ob_dim_c["energy_per_site"], -0.690221, delta=2e-5)
        self.assertAlmostEqual(ob_dim_c["mean_interlayer_bond_entropy"], 0.15769, delta=2e-3)
        self.assertAlmostEqual(ob_dim_m["mean_interlayer_bond_entropy"], math.log(2.0), delta=2e-3)


if __name__ == "__main__":
    unittest.main()
