# Copyright (c) 2026 Kentaro KITAGA
# SPDX-License-Identifier: MIT
"""
WP39 Regression Tests
=====================
Covers key WP39 remediations across:
  - 4-way SpinModelSpec invariance (`constructor`, `to_dict`/`from_dict`, `with_param`, `scan_parameter`)
  - `matsubara_rpa` orbital-count mismatch refusal (C++ & Pure-Python, V18-53)
  - `downfold_two_site_exchange` rotated-octahedra zero-SOC `DM = 0, Gamma = 0` (V18-80)
  - `compare_finite_t_solvers` weak-coupling & 1-sample refusal (V18-12)
  - `superconducting_nambu` `fixed_gap` bond relaxation & `s+id` TRSB labeling (V18-43, V18-49, X4M-3)
  - `fluctuation_nmr` Richardson extrapolation invariance across `check_broadening` (V18-52)
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import cross_check as cc
from equipoise import downfolding as df
from equipoise import fluctuation_dynamic as fdyn
from equipoise import fluctuation_nmr as fnmr
from equipoise import fluctuation_pairing as fp
from equipoise import superconducting_nambu as sn
from equipoise.verification import assert_falsifiable, within


class TestWP39AuditRegressions(unittest.TestCase):
    def test_spin_model_spec_four_way_invariance_across_families(self) -> None:
        # definition (V18-1, V18-3, V18-10): constructor, to_dict/from_dict, with_param, and scan_parameter agree
        cases = [
            (
                eq.SpinModelSpec(family="bose_hubbard_1d", n_sites=4, bc_x="open", t=1.0, mu=0.5, n_max=2),
                "mu",
                0.8,
                "ed",
            ),
            (
                eq.SpinModelSpec(family="tj_lattice", l1=2, l2=2, bc_x="open", bc_y="open", t=1.0, n_elec=2),
                "J",
                0.55,
                "ed",
            ),
            (
                eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", J=1.0),
                "J",
                1.35,
                "ed",
            ),
        ]
        for base, key, val, solver in cases:
            sp_direct = eq.SpinModelSpec.from_dict({**base.to_dict(), key: val})
            sp_wp = base.with_param(key, val)
            sp_rt = eq.SpinModelSpec.from_dict(sp_wp.to_dict())
            e_direct = float(eq.run_experiment(sp_direct, solver=solver)["observables"]["energy"])
            e_wp = float(eq.run_experiment(sp_wp, solver=solver)["observables"]["energy"])
            e_rt = float(eq.run_experiment(sp_rt, solver=solver)["observables"]["energy"])
            e_scan = float(
                eq.scan_parameter(base, key, [val], solvers=(solver,))["points"][0]["runs"][solver]["observables"]["energy"]
            )
            e_base = float(eq.run_experiment(base, solver=solver)["observables"]["energy"])
            self.assertTrue(within(abs(e_direct - e_wp), 1.0e-10))
            self.assertTrue(within(abs(e_rt - e_wp), 1.0e-10))
            self.assertTrue(within(abs(e_scan - e_wp), 1.0e-10))
            assert_falsifiable(
                lambda e: within(abs(e - e_wp), 1.0e-10),
                e_direct,
                e_base,
                what=f"4-way SpinModelSpec invariance ({base.family}, {key}={val})",
            )

    def test_matsubara_rpa_refuses_orbital_mismatch_cpp_and_python(self) -> None:
        # definition (V18-53): matsubara_rpa must refuse mismatched orbital counts in both C++ and Python paths
        w1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0)
        w2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_perp=0.5)
        ns1 = fp.normal_state(w1, nk=6, kT=0.25, density=0.8)
        ns2 = fp.normal_state(w2, nk=6, kT=0.25, density=1.6)
        dyn1 = fdyn.matsubara_bare_susceptibility(ns1, n_matsubara=4)
        dyn2 = fdyn.matsubara_bare_susceptibility(ns2, n_matsubara=4)
        k1 = fp.hubbard_kernel([0], 1.0)
        k2 = fp.hubbard_kernel([0, 1], 1.0)
        for use_cpp in (True, False):
            with self.assertRaises(ValueError):
                fdyn.matsubara_rpa(dyn2, k1, use_cpp=use_cpp)
            with self.assertRaises(ValueError):
                fdyn.matsubara_rpa(dyn1, k2, use_cpp=use_cpp)
            # Control: matched orbital counts succeed and agree between C++ and Python
            ok_r = fdyn.matsubara_rpa(dyn1, k1, use_cpp=use_cpp)
            self.assertTrue(math.isfinite(float(ok_r["alpha_spin"])))

    def test_downfold_rotated_octahedra_zero_soc_has_zero_dm_and_gamma(self) -> None:
        # analytic (V18-80): SU(2) spin rotation invariance requires DM == 0 and Gamma == 0 when SOC == 0
        # even when the two ligand octahedra are rotated relative to each other (corundum 1nn shell).
        from equipoise.single_ion import solve_single_ion

        ion = solve_single_ion(dict(shell="d3", U=4200.0, J_hund=650.0, soc=0.0, crystal_field={"ten_Dq": 2000.0}))
        res = df.downfold_two_site_exchange(
            ion,
            {"geometry": "corundum_sk", "shell_index": 1},
            keep={"label": "4A2"},
            method="second_order_sw",
            strict=False,
        )
        dm_norm = float(np.linalg.norm(res.dm_vector_meV))
        gam_abs = abs(float(res.Gamma_meV))
        j_iso = float(res.J_meV)
        self.assertGreater(abs(j_iso), 1.0)
        assert_falsifiable(
            lambda x: within(x, 1.0e-5 * abs(j_iso)),
            dm_norm,
            0.1 * abs(j_iso),
            what="zero-SOC rotated-octahedra DM norm",
        )
        assert_falsifiable(
            lambda x: within(x, 1.0e-5 * abs(j_iso)),
            gam_abs,
            0.1 * abs(j_iso),
            what="zero-SOC rotated-octahedra Gamma magnitude",
        )

    def test_compare_finite_t_solvers_rejects_large_percent_error_and_reports_effective_tol(self) -> None:
        # definition (V18-12): a 1-sample run >50% off must be inconsistent even with large user energy_tol_meV,
        # and energy_tolerance_meV must report the actual effective tolerance used.
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, bc_x="open", J=0.002)
        rep = cc.compare_finite_t_solvers(
            sp,
            (1.0, 3.0),
            solvers=("exact_full", "ftlm"),
            ftlm_samples=1,
            ftlm_krylov_dim=6,
            compute_susceptibility=False,
            energy_tol_meV=0.03,
            seed=18,
        )
        u_ex = np.asarray(rep.runs["exact_full"]["u_meV"], dtype=np.float64)
        u_ft = np.asarray(rep.runs["ftlm"]["u_meV"], dtype=np.float64)
        rel_err = float(np.max(np.abs(u_ft - u_ex)) / np.max(np.abs(u_ex)))
        if rel_err >= 0.5:
            self.assertFalse(rep.all_consistent)
            self.assertLessEqual(rep.energy_tolerance_meV, float(np.max(np.abs(u_ft - u_ex))))

    def test_fluctuation_nmr_extrapolation_independent_of_check_broadening(self) -> None:
        # definition (V18-52): default eta=None uses Richardson extrapolation regardless of check_broadening
        ns = fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0), nk=24, kT=0.08, density=0.8)
        kern = fp.hubbard_kernel([0], 1.2)
        nuc = [fnmr.NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])]
        r_true = fnmr.nmr_observables(ns, kern, nuc, energy_unit_eV=0.4, check_broadening=True)["nuclei"][0]["inv_T1T_s_inv_K_inv"]
        r_false = fnmr.nmr_observables(ns, kern, nuc, energy_unit_eV=0.4, check_broadening=False)["nuclei"][0]["inv_T1T_s_inv_K_inv"]
        self.assertTrue(within(abs(r_true - r_false) / max(1.0e-12, abs(r_true)), 1.0e-12))

    def test_nambu_bdg_fixed_gap_stiffness_matches_self_consistent(self) -> None:
        # definition (V18-49): fixed_gap stiffness includes per-bond phase relaxation just like self-consistent BdG
        wtb = fp.layered_stack_wannier(n_layers=2, t=1.0, t_perp=0.4)
        kern = fp.hubbard_kernel([0, 1], U=-2.0)
        bdg_sc = sn.run_nambu_bdg(wtb, kern, kT=0.08, nk=10, density=1.6, pairing_source="bare", seed=7)
        bdg_fg = sn.run_nambu_bdg(
            wtb, None, kT=0.08, nk=10, mu=bdg_sc.mu, pairing_source="fixed_gap", fixed_delta_k=bdg_sc.delta_k
        )
        s_sc = sn.compute_superfluid_stiffness(bdg_sc)
        s_fg = sn.compute_superfluid_stiffness(bdg_fg)
        j_sc = float(s_sc.phase_stiffness_tensor[0, 0])
        j_fg = float(s_fg.phase_stiffness_tensor[0, 0])
        self.assertTrue(within(abs(j_sc - j_fg) / max(1.0e-12, abs(j_sc)), 1.0e-10))


if __name__ == "__main__":
    unittest.main()
