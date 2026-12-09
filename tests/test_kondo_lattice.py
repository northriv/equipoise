# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit tests for 1D Kondo-Heisenberg Lattice (`KondoLatticeChain`), 1D Periodic Anderson Model
(`PeriodicAndersonChain`), Bond-Selective (12, 4, 4) Z_2^F Hybrid Fermion-Spin CAMPS,
Lab/CLI/MCP integration, and `heisenberg_xyz_chain` `n_sites` resolution regression.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from equipoise import (
    CL2_FERMION_SPIN_FS_COSETS,
    CL2_SPIN_FERMION_SF_COSETS,
    KondoLatticeChain,
    PeriodicAndersonChain,
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    build_kondo_hybrid_bond_cosets,
    list_supported_models,
    render_kondo_doniach_pam_html,
    run_experiment,
    run_kondo_lattice_camps,
    run_periodic_anderson_camps,
    scan_parameter,
)


class TestKondoLatticeAndPeriodicAnderson(unittest.TestCase):
    def test_hybrid_fermion_spin_clifford_cosets_preserve_fermion_parity(self):
        self.assertEqual(len(CL2_FERMION_SPIN_FS_COSETS), 4)
        self.assertEqual(len(CL2_SPIN_FERMION_SF_COSETS), 4)
        z0_i1 = np.kron(np.diag([1.0, -1.0]), np.eye(2)).astype(np.complex128)
        i0_z1 = np.kron(np.eye(2), np.diag([1.0, -1.0])).astype(np.complex128)
        for c in CL2_FERMION_SPIN_FS_COSETS:
            self.assertLess(float(np.linalg.norm(c.unitary_dag @ z0_i1 @ c.unitary - z0_i1)), 1e-12)
        for c in CL2_SPIN_FERMION_SF_COSETS:
            self.assertLess(float(np.linalg.norm(c.unitary_dag @ i0_z1 @ c.unitary - i0_z1)), 1e-12)
        sched = build_kondo_hybrid_bond_cosets(4)
        self.assertEqual(len(sched), 11)
        self.assertEqual([len(s) for s in sched[:3]], [12, 4, 4])

    def test_kondo_lattice_ed_matches_dense_512_pauli_matrix_across_sectors(self):
        for bc, nc, tsz in [("open", 3, 0), ("open", 2, 1), ("periodic", 3, 0), ("open", 4, 1)]:
            m = KondoLatticeChain(
                n_sites=3,
                bc=bc,
                t=1.0,
                J_K=1.7,
                J_H=0.35,
                U_c=0.8,
                hz=0.12,
                n_elec=nc,
                two_sz=tsz,
            )
            ed = m.exact_sector_ed(use_cpp=False)
            h_tab, c0 = m.build_pauli_hamiltonian(penalty_weight=0.0)
            dim = 1 << m.P
            eye = np.eye(dim, dtype=np.complex128)
            h_full = c0 * eye + np.column_stack([h_tab.apply_to_statevector(eye[:, c]) for c in range(dim)])

            idx = []
            for s in range(dim):
                ne_s, ts_s = 0, 0
                for i in range(3):
                    bu = (s >> (m.P - 1 - 3 * i)) & 1
                    bd = (s >> (m.P - 1 - (3 * i + 1))) & 1
                    bf = (s >> (m.P - 1 - (3 * i + 2))) & 1
                    ne_s += bu + bd
                    ts_s += (bu - bd) + (1 - 2 * bf)
                if ne_s == nc and ts_s == tsz:
                    idx.append(s)

            ev, ec = np.linalg.eigh(h_full[np.ix_(idx, idx)])
            self.assertAlmostEqual(ed["energy"], float(ev[0]), places=12)
            self.assertAlmostEqual(ed["intra_sector_gap"], float(ev[1] - ev[0]), places=12)

            if ev[1] - ev[0] > 1e-6:
                psi_full = np.zeros(dim, dtype=np.complex128)
                psi_full[idx] = ec[:, 0]
                sv = np.linalg.svd(psi_full.reshape(1 << 3, -1), compute_uv=False)
                ps = sv * sv
                ps = ps[ps > 1e-15]
                s_ee = -float(np.sum(ps * np.log(ps)))
                self.assertAlmostEqual(ed["half_cut_entropy"], s_ee, places=12)

    def test_hybrid_camps_disentangles_kondo_bell_singlets_and_matches_ed(self):
        # 1. Atomic Kondo limit (t = 0, J_K = 3.0, L = 4): exact product of 4 Bell singlets -> E = -9.0, S_EE -> 0
        m_atom = KondoLatticeChain(n_sites=4, bc="open", t=0.0, J_K=3.0, n_elec=4, two_sz=0)
        c_atom = run_kondo_lattice_camps(m_atom, method="camps", chi_max=8, n_sweeps=6, use_cpp=False)
        mps_atom = run_kondo_lattice_camps(m_atom, method="mps", chi_max=8, n_sweeps=6, use_cpp=False)
        self.assertAlmostEqual(c_atom["energy"], -9.0, places=5)
        self.assertAlmostEqual(c_atom["mean_local_kondo_singlet"], -0.75, places=5)
        self.assertAlmostEqual(abs(c_atom["fermion_parity_expectation"]), 1.0, places=6)
        self.assertLess(c_atom["mps_max_entropy"], 0.05)
        self.assertGreater(mps_atom["mps_max_entropy"], 0.65)

        # 2. Finite hopping Kondo insulator (t = 1.0, J_K = 2.5, J_H = 0.2, L = 4)
        m_ins = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=2.5, J_H=0.2, n_elec=4, two_sz=0)
        ed_ins = m_ins.exact_sector_ed(use_cpp=False)
        c_ins = run_kondo_lattice_camps(m_ins, method="camps", chi_max=16, n_sweeps=6, use_cpp=False)
        mps_ins = run_kondo_lattice_camps(m_ins, method="mps", chi_max=16, n_sweeps=6, use_cpp=False)
        self.assertLess(abs(c_ins["energy"] - ed_ins["energy"]), 1e-3)
        self.assertLess(c_ins["mps_max_entropy"], 0.75 * mps_ins["mps_max_entropy"])

    def test_doniach_competition_and_doped_tsunetsugu_ferromagnetism(self):
        # 1. Half-filled Doniach crossover on L = 4: large J_H/J_K vs large J_K/J_H
        m_rkky = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=0.4, J_H=1.2, n_elec=4, two_sz=0)
        m_kondo = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=3.0, J_H=0.2, n_elec=4, two_sz=0)
        r_rkky = m_rkky.exact_sector_ed(compute_charge_gap=False, use_cpp=False)
        r_kondo = m_kondo.exact_sector_ed(compute_charge_gap=True, use_cpp=False)

        self.assertLess(r_rkky["mean_nn_f_spin_corr"], -0.35)
        self.assertGreater(r_rkky["s_ff_qpi"], r_kondo["s_ff_qpi"])
        self.assertLess(r_kondo["mean_local_kondo_singlet"], -0.60)
        self.assertGreater(r_kondo["spin_gap"], 0.5)
        self.assertGreater(r_kondo["charge_gap"], r_kondo["spin_gap"])
        self.assertEqual(r_kondo["phase_diagnosis"], "kondo_insulator")

        # 2. Doped Kondo lattice (L = 4, N_c = 2 => S_max = (4 - 2)/2 = 1, <S_tot^2>_FM = 2.0):
        #    Weak J_K -> S_tot = 0 paramagnet (<S_tot^2> = 0); Strong J_K -> kinetic ferromagnet (<S_tot^2> = 2.0)!
        m_pm = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=0.5, J_H=0.0, n_elec=2, two_sz=0)
        m_fm = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=6.0, J_H=0.0, n_elec=2, two_sz=0)
        m_fm_suppressed = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=6.0, J_H=0.8, n_elec=2, two_sz=0)
        r_pm = m_pm.exact_sector_ed(compute_gap=False, compute_charge_gap=False, use_cpp=False)
        r_fm = m_fm.exact_sector_ed(compute_gap=False, compute_charge_gap=False, use_cpp=False)
        r_sup = m_fm_suppressed.exact_sector_ed(compute_gap=False, compute_charge_gap=False, use_cpp=False)

        self.assertLess(r_pm["total_spin_s2"], 1e-6)
        self.assertEqual(r_pm["phase_diagnosis"], "heavy_fermion_tll_paramagnet")
        self.assertAlmostEqual(r_fm["total_spin_s2"], 2.0, places=5)
        self.assertEqual(r_fm["phase_diagnosis"], "ferromagnetic_kondo_metal")
        self.assertGreater(r_fm["s_ff_q0"], r_pm["s_ff_q0"])
        self.assertLess(r_sup["total_spin_s2"], 0.1)

    def test_periodic_anderson_spectral_sum_rules_and_schrieffer_wolff_limit(self):
        # 1. Non-interacting U = 0 spectral benchmark against exact single-particle resolvent
        pam0 = PeriodicAndersonChain(n_sites=3, bc="open", t=1.0, V_hyb=0.6, U=0.0)
        r0 = pam0.exact_sector_ed(use_cpp=False, n_omega=121)
        self.assertLess(r0["free_fermion_spectral_max_error"], 1e-11)
        self.assertAlmostEqual(r0["spectral_sum_rule_c"], 1.0, places=10)
        self.assertAlmostEqual(r0["spectral_sum_rule_f"], 1.0, places=10)

        # 2. Interacting PAM dense 4096x4096 verification + CAMPS parity on L = 3
        pam = PeriodicAndersonChain(n_sites=3, bc="open", t=1.0, V_hyb=0.65, U=5.0)
        ed_p = pam.exact_sector_ed(use_cpp=False, n_omega=101)
        hp_tab, cp0 = pam.build_pauli_hamiltonian()
        dim_p = 1 << pam.P
        eye_p = np.eye(dim_p, dtype=np.complex128)
        hp_full = cp0 * eye_p + np.column_stack([hp_tab.apply_to_statevector(eye_p[:, c]) for c in range(dim_p)])
        idx_p = [
            s
            for s in range(dim_p)
            if sum((s >> (pam.P - 1 - 2 * o)) & 1 for o in range(6)) == 3
            and sum((s >> (pam.P - 1 - (2 * o + 1))) & 1 for o in range(6)) == 3
        ]
        ev_p = np.linalg.eigvalsh(hp_full[np.ix_(idx_p, idx_p)])
        self.assertAlmostEqual(ed_p["energy"], float(ev_p[0]), places=10)
        self.assertAlmostEqual(ed_p["spectral_sum_rule_c"], 1.0, places=10)
        self.assertAlmostEqual(ed_p["spectral_sum_rule_f"], 1.0, places=10)
        self.assertGreater(ed_p["quasiparticle_pole_gap_c"], 0.2)

        cp_p = run_periodic_anderson_camps(pam, method="camps", chi_max=16, n_sweeps=6, use_cpp=False)
        self.assertLess(abs(cp_p["energy"] - ed_p["energy"]), 5e-3)

        # 3. Schrieffer-Wolff monotonic convergence toward KondoLatticeChain at fixed J_K^SW = 1.2 on L = 3
        jk_sw = 1.2
        klm_ref = KondoLatticeChain(n_sites=3, bc="open", t=1.0, J_K=jk_sw, n_elec=3, two_sz=0).exact_sector_ed(
            compute_charge_gap=False, use_cpp=False
        )
        errs = []
        sf2s = []
        for u_val in (8.0, 20.0, 48.0):
            v_val = math.sqrt(jk_sw * u_val / 8.0)
            rp = PeriodicAndersonChain(n_sites=3, bc="open", t=1.0, V_hyb=v_val, U=u_val).exact_sector_ed(
                compute_spectral=False, use_cpp=False
            )
            self.assertAlmostEqual(rp["schrieffer_wolff_J_K"], jk_sw, places=10)
            errs.append(abs(rp["mean_local_kondo_singlet"] - klm_ref["mean_local_kondo_singlet"]))
            sf2s.append(rp["mean_f_local_moment_s2"])
        self.assertTrue(errs[0] > errs[1] > errs[2])
        self.assertTrue(sf2s[0] < sf2s[1] < sf2s[2] < 0.75)
        self.assertLess(errs[-1], 0.04)

    def test_lab_cli_guardrails_html_and_heisenberg_n_sites_regression(self):
        self.assertEqual(len(list_supported_models()), 15)

        # Regression test for heisenberg_xyz_chain n_sites / --sites resolution bug
        s_ns = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=12, J=1.0, boundary="periodic")
        s_l1 = SpinModelSpec(family="heisenberg_xyz_chain", l1=12, J=1.0, boundary="periodic")
        self.assertEqual(s_ns.P, 12)
        r_ns = run_experiment(s_ns, solver="ed", compute_gap=False)
        r_l1 = run_experiment(s_l1, solver="ed", compute_gap=False)
        self.assertAlmostEqual(r_ns["observables"]["energy"], r_l1["observables"]["energy"], places=12)
        self.assertEqual(len(r_ns["observables"]["block_s2_profile"]), 12)

        # Lab guardrails & scan on kondo_lattice_1d
        sk = SpinModelSpec(family="kondo_lattice_1d", n_sites=3, J_K=2.0)
        ak = analyze_model(sk)
        self.assertTrue(ak["symmetries"]["su2_spin_rotation_conserved"])
        for refused in ("majorana_qmc", "camps_u1", "aklt_exact", "free_majorana"):
            with self.assertRaises(SolverRefusalError):
                run_experiment(sk, solver=refused)

        sc = scan_parameter(sk, "J_K", [1.0, 2.5], solvers=["ed"], compute_gap=False)
        self.assertEqual(len(sc["points"]), 2)

        # CLI check for --model kondo_lattice_1d --sites 3 --J-K 2.0 --json
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "equipoise.cli",
                "run",
                "--model",
                "kondo_lattice_1d",
                "--sites",
                "3",
                "--J-K",
                "2.0",
                "--solver",
                "ed",
                "--no-gap",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(Path(__file__).resolve().parents[1] / "src")]
                    + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
                ),
            },
        )
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out["spec"]["family"], "kondo_lattice_1d")
        self.assertEqual(cli_out["spec"]["P"], 9)

        # Verify default PAM spectral broadening eta = 0.12 reproduces README A_c(0) = 0.0371, and --eta override works
        pam_default = run_experiment(
            SpinModelSpec(family="periodic_anderson_1d", n_sites=4, boundary="open", V_hyb=0.0, U=6.0),
            solver="ed",
            compute_gap=False,
        )
        self.assertAlmostEqual(pam_default["observables"]["spectral_eta"], 0.12, places=12)
        self.assertAlmostEqual(pam_default["observables"]["spectral_A_c_zero"], 0.0371, places=4)
        pam_custom_eta = run_experiment(
            SpinModelSpec.from_dict({"family": "periodic_anderson_1d", "n_sites": 4, "boundary": "open", "V_hyb": 0.0, "U": 6.0, "eta": 0.08}),
            solver="ed",
            compute_gap=False,
        )
        self.assertAlmostEqual(pam_custom_eta["observables"]["spectral_eta"], 0.08, places=12)
        self.assertAlmostEqual(pam_custom_eta["observables"]["spectral_A_c_zero"], 0.0251, places=4)

        # Standalone zero-CDN HTML explorer render check
        r_ed = sk.to_kondo_lattice_model().exact_sector_ed(compute_charge_gap=False)
        r_cm = run_kondo_lattice_camps(sk.to_kondo_lattice_model(), method="camps", chi_max=8, n_sweeps=4)
        r_mp = run_kondo_lattice_camps(sk.to_kondo_lattice_model(), method="mps", chi_max=8, n_sweeps=4)
        r_ed["x_val"] = 2.0
        pam_r = PeriodicAndersonChain(n_sites=3, V_hyb=0.5, U=4.0).exact_sector_ed(n_omega=41)
        pam_r["label"] = "V=0.5"
        html = render_kondo_doniach_pam_html(
            {
                "doniach_scan": [r_ed],
                "doped_scan": [r_ed],
                "pam_spectral": [pam_r],
                "sw_convergence": [],
                "camps_benchmark": {"ed": r_ed, "camps": r_cm, "mps": r_mp},
            }
        )
        self.assertIn("<!DOCTYPE html>", html)
        self.assertNotIn("https://cdn", html)


if __name__ == "__main__":
    unittest.main()
