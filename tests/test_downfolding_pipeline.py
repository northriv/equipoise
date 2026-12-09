# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Literature & mathematical verification tests for Stage 3 (`exchange`) and Stage 4
(`lattice` bridge) in `equipoise.downfolding`:

  1. Jackeli-Khaliullin [PRL 102, 017205 (2009)] mechanism on `t2g^5` (`Ir4+` / `Ru3+`):
     - `90`-degree edge-sharing bond (`t2` oxygen `d-p-d` hopping): exact destructive
       interference `J = K = 0` at `J_H = 0`, pure ferromagnetic Kitaev `K < 0, J = Gamma = 0`
       at `J_H > 0`, exact convergence to `K_JK = -(4 t_2^2 / 3)(1/(U-3J_H) - 1/(U-J_H))`,
       and exact `C_3` cyclic permutation across `x, y, z` bonds.
     - `180`-degree corner-sharing bond (`t_pi` on `d_yz, d_zx` only, `J_H = 0`): pure
       `SU(2)`-isotropic antiferromagnetic Heisenberg `J = +16 t_pi^2 / (9 U) > 0, K = 0`.
  2. Rau-Lee-Kee [PRL 112, 077204 (2014)] `(J, K, Gamma, Gamma')` analytical limit and
     exact `O(t^4 / U^3)` 4th-order scaling between non-perturbative 2-site Löwdin ED
     (`exact_lowdin`) and exact full-multiplet 2nd-order Schrieffer-Wolff (`second_order_sw`).
  3. Full 5-orbital `d^9 - d^9` (`Cu2+`, `dim = 190`) `180`-degree cuprate superexchange and
     `d^8 - d^8` (`Ni2+`, `dim = 4,845` Block Krylov Lanczos) Spin-1 superexchange connected
     into `spin1_haldane_chain`.
  4. Full 5-orbital `d^5` and `t2g^5` declarative 4-stage pipeline (`single_ion -> project ->
     exchange -> lattice`) into `jkgamma_j3` under physical Tesla magnetic field, verifying
     StageKind provenance and spin + Van Vleck magnetic-moment pullback.
  5. Mott / charge-transfer breakdown guardrail (`ProjectionRefusalError` when `t / U` produces
     excessive subspace leakage).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import equipoise as eq  # noqa: E402
from equipoise.downfolding import (  # noqa: E402
    downfold_two_site_exchange,
    rau_lee_kee_perturbative_jkgamma,
    run_downfolding_pipeline,
)
from equipoise.single_ion import (  # noqa: E402
    ProjectionRefusalError,
    project_low_energy_multiplet,
    solve_single_ion,
)


class TestTwoSiteDownfoldingAndPipeline(unittest.TestCase):
    def test_jackeli_khaliullin_90deg_kitaev_vs_180deg_heisenberg_and_c3_bonds(self):
        # 1. 90-deg edge-sharing bond at J_H = 0: exact destructive interference cancels J and K!
        u_val = 4000.0
        ion_jh0 = solve_single_ion({"shell": "t2g5", "U": u_val, "hund": 0.0, "soc": 300.0})
        proj_jh0 = project_low_energy_multiplet(ion_jh0, keep="lowest_kramers_doublet")
        b90_jh0 = downfold_two_site_exchange(
            proj_jh0, {"angle": 90, "axis": "z", "t2": 10.0}, bond_label="z"
        )
        self.assertEqual(b90_jh0.method_used, "exact_lowdin")
        self.assertEqual(b90_jh0.cluster_hilbert_dim, 66)
        self.assertLess(abs(b90_jh0.J_meV), 1e-7)
        self.assertLess(abs(b90_jh0.K_meV), 1e-7)
        self.assertLess(abs(b90_jh0.Gamma_meV), 1e-9)

        # 2. 180-deg corner-sharing bond at J_H = 0: pure isotropic AFM Heisenberg J = 16 t^2 / (9 U), K = 0!
        t_pi = 5.0
        b180 = downfold_two_site_exchange(
            proj_jh0, {"angle": 180, "axis": "z", "t_pi": t_pi}, bond_label="z"
        )
        j_180_analytic = 16.0 * (t_pi ** 2) / (9.0 * u_val)
        self.assertAlmostEqual(b180.J_meV, j_180_analytic, delta=1e-6)
        self.assertAlmostEqual(b180.K_meV, 0.0, places=9)
        self.assertAlmostEqual(b180.Gamma_meV, 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(b180.dm_vector_meV)), 0.0, places=10)

        # 3. 90-deg edge-sharing bond with Hund coupling J_H > 0: pure ferromagnetic Kitaev K < 0!
        jh_val = 400.0
        ion_jk = solve_single_ion({"shell": "t2g5", "U": 8000.0, "hund": jh_val, "soc": 15.0})
        proj_jk = project_low_energy_multiplet(ion_jk, keep="lowest_kramers_doublet")
        t2_val = 4.0
        bx = downfold_two_site_exchange(proj_jk, {"angle": 90, "axis": "x", "t2": t2_val}, bond_label="x")
        by = downfold_two_site_exchange(proj_jk, {"angle": 90, "axis": "y", "t2": t2_val}, bond_label="y")
        bz = downfold_two_site_exchange(proj_jk, {"angle": 90, "axis": "z", "t2": t2_val}, bond_label="z")

        k_jk_analytic = -(4.0 * (t2_val ** 2) / 3.0) * (
            1.0 / (8000.0 - 3.0 * jh_val) - 1.0 / (8000.0 - jh_val)
        )
        self.assertLess(bz.K_meV, 0.0)
        self.assertAlmostEqual(bz.K_meV, k_jk_analytic, delta=abs(k_jk_analytic) * 0.025)
        self.assertAlmostEqual(bz.J_meV, 0.0, places=8)
        self.assertAlmostEqual(bz.Gamma_meV, 0.0, places=9)
        # Cyclic x, y, z bond tensors: diag(K, 0, 0), diag(0, K, 0), diag(0, 0, K)
        self.assertAlmostEqual(bx.K_meV, bz.K_meV, places=11)
        self.assertAlmostEqual(by.K_meV, bz.K_meV, places=11)
        self.assertTrue(np.allclose(bx.exchange_tensor_meV, np.diag([bz.K_meV, 0.0, 0.0]), atol=1e-8))
        self.assertTrue(np.allclose(by.exchange_tensor_meV, np.diag([0.0, bz.K_meV, 0.0]), atol=1e-8))
        self.assertTrue(np.allclose(bz.exchange_tensor_meV, np.diag([0.0, 0.0, bz.K_meV]), atol=1e-8))

    def test_rau_lee_kee_gamma_gammap_and_quartic_t4_scaling_lowdin_vs_sw2(self):
        # 1. Compare general (t1, t2, t3, t4) bond against analytical Rau-Lee-Kee Eq. (3) at zeta << J_H << U
        u_val, jh_val, zeta = 10000.0, 1000.0, 15.0
        t1, t2, t3, t4 = 2.0, 5.0, -3.0, 1.5
        ion = solve_single_ion({"shell": "t2g5", "U": u_val, "hund": jh_val, "soc": zeta})
        proj = project_low_energy_multiplet(ion, keep="lowest_kramers_doublet")
        b_full = downfold_two_site_exchange(
            proj, {"angle": 90, "axis": "z", "t1": t1, "t2": t2, "t3": t3, "t4": t4}
        )
        rlk = rau_lee_kee_perturbative_jkgamma(t1=t1, t2=t2, t3=t3, t4=t4, U=u_val, J_hund=jh_val)
        self.assertAlmostEqual(b_full.J_meV, rlk["J_meV"], delta=abs(rlk["J_meV"]) * 0.03)
        self.assertAlmostEqual(b_full.K_meV, rlk["K_meV"], delta=abs(rlk["K_meV"]) * 0.03)
        self.assertAlmostEqual(b_full.Gamma_meV, rlk["Gamma_meV"], delta=abs(rlk["Gamma_meV"]) * 0.03)
        self.assertAlmostEqual(
            b_full.Gamma_prime_meV, rlk["Gamma_prime_meV"], delta=abs(rlk["Gamma_prime_meV"]) * 0.03
        )
        # Also verify pure-t1, pure-t3, pure-t4, and mixed (3, 5, -4, 0) sign-reversal J cases at zeta = 5 meV
        ion_atomic = solve_single_ion({"shell": "t2g5", "U": 8000.0, "hund": 800.0, "soc": 5.0})
        proj_atomic = project_low_energy_multiplet(ion_atomic, keep="lowest_kramers_doublet")
        for c_t1, c_t2, c_t3, c_t4 in [(5.0, 0.0, 0.0, 0.0), (0.0, 0.0, 5.0, 0.0), (0.0, 0.0, 0.0, 5.0), (3.0, 5.0, -4.0, 0.0)]:
            b_c = downfold_two_site_exchange(
                proj_atomic,
                {"angle": 90, "axis": "z", "t1": c_t1, "t2": c_t2, "t3": c_t3, "t4": c_t4},
                method="second_order_sw",
            )
            rlk_c = rau_lee_kee_perturbative_jkgamma(
                t1=c_t1, t2=c_t2, t3=c_t3, t4=c_t4, U=8000.0, J_hund=800.0
            )
            self.assertAlmostEqual(b_c.J_meV, rlk_c["J_meV"], delta=max(1e-6, abs(rlk_c["J_meV"]) * 0.01))
            self.assertAlmostEqual(b_c.K_meV, rlk_c["K_meV"], delta=max(1e-6, abs(rlk_c["K_meV"]) * 0.01))
            self.assertAlmostEqual(b_c.Gamma_meV, rlk_c["Gamma_meV"], delta=max(1e-6, abs(rlk_c["Gamma_meV"]) * 0.01))

        # 2. Non-perturbative Löwdin vs 2nd-order SW difference scales strictly as O(t^4 / U^3) (16x drop when t -> t/2)!
        ion_tr = solve_single_ion(
            {"shell": "Ir4+", "U": 2500.0, "hund": 300.0, "soc": 400.0, "crystal_field": {"trigonal": -40.0}}
        )
        proj_tr = project_low_energy_multiplet(ion_tr, keep="lowest_kramers_doublet")
        b_hi = downfold_two_site_exchange(
            proj_tr, {"angle": 90, "axis": "z", "t1": 20.0, "t2": 60.0, "t3": -30.0, "t4": 10.0}
        )
        b_lo = downfold_two_site_exchange(
            proj_tr, {"angle": 90, "axis": "z", "t1": 10.0, "t2": 30.0, "t3": -15.0, "t4": 5.0}
        )
        assert b_hi.higher_order_t4_correction_meV is not None
        assert b_lo.higher_order_t4_correction_meV is not None
        ratio_t4 = b_hi.higher_order_t4_correction_meV / b_lo.higher_order_t4_correction_meV
        self.assertAlmostEqual(ratio_t4, 16.0, delta=1.5)

    def test_cu2_d9_superexchange_and_ni2_d8_block_krylov_spin1_haldane_pipeline(self):
        # 1. 5-orbital Cu2+ (d^9 - d^9, dim = 190) 180-deg in-plane x-bond superexchange:
        #    Hole in d_{x^2-y^2} has active x-axis e_g sigma amplitude (sqrt(3)/2)^2 = 3/4 => t_eff = (3/4) t_sigma,
        #    giving J ~ 4 * t_eff^2 / U = (9/4) t_sigma^2 / U > 0!
        u_cu, t_sig = 4000.0, 80.0
        cu_ion = solve_single_ion(
            {
                "shell": "Cu2+",
                "U": u_cu,
                "hund": 600.0,
                "soc": 40.0,
                "crystal_field": {"ten_Dq": 1500.0, "tetragonal_eg": 500.0, "tetragonal_t2g": 100.0},
            }
        )
        cu_proj = project_low_energy_multiplet(cu_ion, keep="lowest_kramers_doublet")
        b_cu = downfold_two_site_exchange(
            cu_proj, {"angle": 180, "axis": "x", "t_sigma": t_sig}, bond_label="x"
        )
        self.assertEqual(b_cu.cluster_hilbert_dim, 190)
        j_cu_est = 2.25 * (t_sig ** 2) / u_cu  # 3.6 meV
        self.assertAlmostEqual(b_cu.J_meV, j_cu_est, delta=0.25)

        # 2. 5-orbital Ni2+ (d^8 - d^8, dim = 4,845 via Block Krylov!) -> Spin-1 Haldane chain pipeline!
        pipe_ni = run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "Ni2+",
                    "crystal_field": {"ten_Dq": 1400.0, "tetragonal_eg": 120.0, "tetragonal_t2g": 40.0},
                    "soc": 60.0,
                    "U": 4500.0,
                    "hund": 800.0,
                },
                {
                    "stage": "project",
                    "keep": "triplet",
                },
                {
                    "stage": "exchange",
                    "bonds": {"chain": {"angle": 180, "axis": "z", "t_sigma": 140.0}},
                },
                {
                    "stage": "lattice",
                    "family": "spin1_haldane_chain",
                    "n_sites": 6,
                    "boundary": "periodic",
                    "solver": "ed",
                    "use_cpp": False,
                },
            ]
        )
        self.assertTrue(pipe_ni.all_certificates_valid)
        b_ni = pipe_ni.exchange_bonds["chain"]
        self.assertEqual(b_ni.cluster_hilbert_dim, 4845)
        self.assertEqual(b_ni.method_used, "exact_lowdin")
        self.assertGreater(b_ni.J_spin1_haldane_meV, 1.5)
        assert pipe_ni.lattice_spec is not None
        self.assertEqual(pipe_ni.lattice_spec.family, "spin1_haldane_chain")
        self.assertAlmostEqual(pipe_ni.lattice_spec.D_aniso, pipe_ni.projection.operator_dictionary.zfs_D_meV)
        self.assertLess(pipe_ni.experimental_observables["energy_per_site_meV"], -1.5)
        self.assertGreater(pipe_ni.experimental_observables["gap_meV"], 0.5)

    def test_declarative_5orbital_d5_pipeline_to_jkgamma_with_field_and_van_vleck(self):
        # Exact YAML-style user configuration with full 5-orbital `shell: "d5"` (dim_1ion = 252,
        # dim_2site = 184,756 handled seamlessly via factored full-multiplet `second_order_sw`),
        # `(U, hund)` specified on `stage: exchange`, and external field `B_cryst_T` in Tesla!
        res = run_downfolding_pipeline(
            {
                "pipeline": [
                    {
                        "stage": "single_ion",
                        "shell": "d5",
                        "crystal_field": {"Dq": 320.0, "trigonal": -20.0},
                        "soc": 400.0,
                    },
                    {
                        "stage": "project",
                        "keep": "lowest_kramers_doublet",
                    },
                    {
                        "stage": "exchange",
                        "U": 2500.0,
                        "hund": 300.0,
                        "bonds": {
                            "z": {"angle": 90, "t2": 140.0, "t1": 25.0, "t3": -35.0},
                        },
                    },
                    {
                        "stage": "lattice",
                        "family": "jkgamma_j3",
                        "l1": 2,
                        "l2": 2,
                        "boundary": "torus",
                        "B_cryst_T": (0.0, 0.0, 6.0),
                        "solver": "ed",
                        "use_cpp": False,
                    },
                ]
            }
        )
        self.assertTrue(res.all_certificates_valid)
        # Stage ledger strictly distinguishes exact_solver vs subspace_projection
        kinds = {entry["stage"]: entry["stage_kind"] for entry in res.stage_ledger}
        self.assertEqual(kinds["single_ion"], "exact_solver")
        self.assertEqual(kinds["project"], "subspace_projection")
        self.assertEqual(kinds["exchange"], "subspace_projection")
        self.assertEqual(kinds["lattice"], "exact_solver")

        bz = res.exchange_bonds["z"]
        self.assertEqual(bz.method_used, "second_order_sw")
        self.assertLess(bz.K_meV, -1.0)  # Strong ferromagnetic Kitaev coupling in meV
        self.assertGreater(bz.Gamma_meV, 0.2)  # Positive Rau-Lee-Kee Gamma > 0

        obs = res.experimental_observables
        # Verify Van Vleck paramagnetic induced moment at 6 T is non-zero and added to total moment
        vv_vec = np.asarray(obs["magnetic_moment_van_vleck_muB"])
        sp_vec = np.asarray(obs["magnetic_moment_spin_muB"])
        tot_vec = np.asarray(obs["magnetic_moment_total_muB"])
        self.assertGreater(float(np.linalg.norm(vv_vec)), 1e-3)
        self.assertTrue(np.allclose(tot_vec, sp_vec + vv_vec, atol=1e-12))

    def test_leakage_breakdown_guardrail_refuses_metallic_t_over_u(self):
        # When hopping t2 ~ U destroys Mott localization (leakage_weight > 0.15), pipeline MUST refuse!
        with self.assertRaises(ProjectionRefusalError):
            run_downfolding_pipeline(
                [
                    {"stage": "single_ion", "shell": "t2g5", "soc": 300.0, "U": 1200.0, "hund": 200.0},
                    {"stage": "project", "keep": "lowest_kramers_doublet"},
                    {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 900.0}}},
                ]
            )


if __name__ == "__main__":
    unittest.main()
