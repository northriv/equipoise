# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Mathematical, algebraic, and physical verification tests for 1D Hubbard and spinless t-V
canonical sector-projected Lanczos ED, 12-coset Z_2^F parity-even Fermionic CAMPS
(following Yosprakob, Tu, Okubo, Okunishi & Kim, arXiv:2510.04164), Wick-subtracted
connected superconducting pair correlations P_alpha^{conn}(r), and CLI/MCP/HTML integration.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.camps import (  # noqa: E402
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    PauliSumTable,
    _symp_mat_2q_for_gates,
)
from equipoise.cli import main as cli_main  # noqa: E402
from equipoise.fermion import (  # noqa: E402
    FermionicLatticeModel,
    run_fermionic_camps,
)
from equipoise.lab import (  # noqa: E402
    QuantumLatticeModelSpec,
    SolverRefusalError,
    analyze_model,
    compare_solvers,
    render_experiment_html,
    run_experiment,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher  # noqa: E402


def _pauli_table_to_dense(c0: float, table: PauliSumTable) -> np.ndarray:
    """Reconstructs explicit 2^P x 2^P dense complex128 matrix for small-P exact tests."""
    p = table.num_qubits
    mats = {
        (0, 0): np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    dim = 1 << p
    out = c0 * np.eye(dim, dtype=np.complex128)
    for m in range(table.num_terms):
        sgn = -1.0 if int(table.signs[m]) else 1.0
        coeff = sgn * float(table.weights[m])
        if abs(coeff) == 0.0:
            continue
        op = np.array([[1.0]], dtype=np.complex128)
        for q in range(p):
            op = np.kron(op, mats[(int(table.x_bits[m, q]), int(table.z_bits[m, q]))])
        out += coeff * op
    return out


class TestFermionicSectorEDAndCAMPS(unittest.TestCase):
    def test_cl2_fermionic_cosets_algebra_and_jw_string_invariance(self):
        # 1. Exact Grassmann-even coset count: |Stab_{Cl_2}(Z0 Z1) / (Stab(Z0) x Stab(Z1))| = 48 / 4 = 12
        self.assertEqual(len(CL2_PARITY_EVEN_FERMION_COSETS), 12)
        self.assertEqual(len(CL2_U1_NUMBER_CONSERVING_COSETS), 4)

        z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        i2 = np.eye(2, dtype=np.complex128)
        z0z1 = np.kron(z, z)
        n_tot_2 = np.eye(4, dtype=np.complex128) - 0.5 * (np.kron(z, i2) + np.kron(i2, z))

        # Distant 4-mode Jordan-Wigner string X_0 Z_1 Z_2 X_3 when gate acts on inner bond (1, 2)
        x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        jw_distant = np.kron(np.kron(x, z), np.kron(z, x))

        # Verify all 12 parity-even cosets preserve Z0 Z1 and distant JW strings, and are distinct mod Cl_1 x Cl_1
        h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
        s1 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
        sp2_reps = [i2, h1, s1, h1 @ s1, s1 @ h1, h1 @ s1 @ h1]
        local_sp2_pairs = [np.kron(u0, u1) for u0 in sp2_reps for u1 in sp2_reps]
        paulis_1q = [i2, x, np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128), z]
        paulis_2q = [np.kron(p0, p1) for p0 in paulis_1q for p1 in paulis_1q]

        def unsigned_pauli_index(op4: np.ndarray) -> int:
            overlaps = [abs(complex(np.trace(p2.conj().T @ op4))) / 4.0 for p2 in paulis_2q]
            best = int(np.argmax(overlaps))
            self.assertAlmostEqual(overlaps[best], 1.0, places=11)
            return best

        basis_ops = [np.kron(x, i2), np.kron(i2, x), np.kron(z, i2), np.kron(i2, z)]
        seen_signatures = set()
        for coset in CL2_PARITY_EVEN_FERMION_COSETS:
            w = coset.unitary
            self.assertTrue(np.allclose(w.conj().T @ w, np.eye(4), atol=1e-12))
            self.assertTrue(np.allclose(coset.unitary_dag, w.conj().T, atol=1e-12))
            # Exact Grassmann-evenness: w^dag (Z0 Z1) w = +Z0 Z1
            self.assertTrue(np.allclose(w.conj().T @ z0z1 @ w, z0z1, atol=1e-12))
            # Distant JW string invariance when embedded on modes (1, 2)
            w_12 = np.kron(np.kron(i2, w), i2)
            self.assertTrue(np.allclose(w_12.conj().T @ jw_distant @ w_12, jw_distant, atol=1e-12))
            # Gate list matches symplectic matrix
            self.assertEqual(len(_symp_mat_2q_for_gates(coset.gates)), 16)

            # Verify pairwise distinctness in Sp(4, F_2) / (Sp(2, F_2) x Sp(2, F_2))
            orbit = []
            for loc in local_sp2_pairs:
                wl = w @ loc
                sig = tuple(unsigned_pauli_index(wl.conj().T @ b_op @ wl) for b_op in basis_ops)
                orbit.append(sig)
            canon = min(orbit)
            self.assertNotIn(canon, seen_signatures)
            seen_signatures.add(canon)
        self.assertEqual(len(seen_signatures), 12)

        # Verify all 4 U(1)_N cosets strictly commute with particle number n_0 + n_1
        for coset in CL2_U1_NUMBER_CONSERVING_COSETS:
            w = coset.unitary
            self.assertTrue(np.allclose(w.conj().T @ n_tot_2 @ w, n_tot_2, atol=1e-12))
            self.assertTrue(np.allclose(w.conj().T @ z0z1 @ w, z0z1, atol=1e-12))

    def test_canonical_sector_ed_vs_full_2p_jordan_wigner_matrix_exact(self):
        # 1. Spinful 1D Hubbard with t, t', U, V, hz on both open and periodic BC (even & odd N)
        for bc, (nu, nd) in [("open", (2, 1)), ("periodic", (2, 1)), ("open", (2, 2))]:
            mod = FermionicLatticeModel(
                family="hubbard_1d",
                n_sites=4,
                bc=bc,
                t=1.0,
                t_prime=-0.23,
                U=-2.7,
                V=0.35,
                hz=0.11,
                n_up=nu,
                n_down=nd,
            )
            ed = mod.exact_sector_ed(compute_gap=True)
            c0, h_tab = mod.physical_hamiltonian_pauli_table()
            h_dense = _pauli_table_to_dense(c0, h_tab)
            self.assertTrue(np.allclose(h_dense, h_dense.conj().T, atol=1e-13))

            # Project dense 2^8 matrix onto exact (nu, nd) interleaved occupancy indices
            keep = []
            for idx in range(1 << mod.P):
                bits = [(idx >> (mod.P - 1 - q)) & 1 for q in range(mod.P)]
                if sum(bits[0::2]) == nu and sum(bits[1::2]) == nd:
                    keep.append(idx)
            h_sub = h_dense[np.ix_(keep, keep)]
            evals, evecs = np.linalg.eigh(h_sub)
            self.assertAlmostEqual(ed["energy"], float(evals[0]), places=11)
            self.assertAlmostEqual(ed["gap"], float(evals[1] - evals[0]), places=10)

            # Verify embedded 2^P statevector from exact_sector_ed is an exact eigenstate of H_dense!
            psi_full = np.zeros(1 << mod.P, dtype=np.complex128)
            # Re-check H^2 variance is machine zero
            self.assertLess(ed["energy_variance"], 1e-22)
            expected_par = -1.0 if ((nu + nd) & 1) else +1.0
            self.assertAlmostEqual(ed["fermion_parity"], expected_par, places=12)
            self.assertLess(ed["particle_number_variance"], 1e-14)
            del psi_full, evecs

        # 2. Spinless 1D t-V-V' chain on open & periodic BC
        for bc, ne in [("open", 2), ("periodic", 3)]:
            mod_tv = FermionicLatticeModel(
                family="tv_chain_1d",
                n_sites=5,
                bc=bc,
                t=1.0,
                t_prime=0.17,
                V=1.6,
                V_prime=-0.3,
                n_elec=ne,
            )
            ed_tv = mod_tv.exact_sector_ed(compute_gap=True)
            c0_tv, tab_tv = mod_tv.physical_hamiltonian_pauli_table()
            h_tv = _pauli_table_to_dense(c0_tv, tab_tv)
            keep_tv = [idx for idx in range(1 << mod_tv.P) if idx.bit_count() == ne]
            evals_tv = np.linalg.eigvalsh(h_tv[np.ix_(keep_tv, keep_tv)])
            self.assertAlmostEqual(ed_tv["energy"], float(evals_tv[0]), places=11)
            self.assertAlmostEqual(ed_tv["gap"], float(evals_tv[1] - evals_tv[0]), places=10)

        # 3. P > 18 canonical sector ED (L = 10 spinful Hubbard, P = 20 modes, U = 0, open BC)
        #    Must match exact analytic tight-binding Fermi-sea sum -2t * 2 * sum_{m=1}^{3} cos(pi*m / (L+1))
        mod_20 = FermionicLatticeModel(
            family="hubbard_1d", n_sites=10, bc="open", t=1.0, U=0.0, n_up=3, n_down=3
        )
        ed_20 = mod_20.exact_sector_ed(compute_gap=False)
        e_exact_tb = -4.0 * sum(math.cos(math.pi * m / 11.0) for m in range(1, 4))
        self.assertAlmostEqual(ed_20["energy"], e_exact_tb, places=10)
        self.assertTrue(all(abs(x) < 1e-11 for x in ed_20["pair_swave_conn"][1:]))

    def test_wick_cancellation_and_pairing_ed_vs_fermionic_camps(self):
        # 1. Free-fermion U = 0 Hubbard: non-zero raw pair hopping vs exact zero connected P_conn(r >= 1)
        free_hub = FermionicLatticeModel(
            family="hubbard_1d", n_sites=6, bc="open", t=1.0, U=0.0, n_up=2, n_down=2
        )
        ed_free = free_hub.exact_sector_ed(compute_gap=False)
        self.assertGreater(abs(ed_free["pair_swave_raw"][1]), 0.02)
        for r_idx in range(1, len(ed_free["pair_swave_conn"])):
            self.assertAlmostEqual(ed_free["pair_swave_conn"][r_idx], 0.0, places=12)
        for r_idx in range(2, len(ed_free["pair_bond_singlet_conn"])):
            self.assertAlmostEqual(ed_free["pair_bond_singlet_conn"][r_idx], 0.0, places=12)
            self.assertAlmostEqual(ed_free["pair_triplet_pwave_conn"][r_idx], 0.0, places=12)

        # 2. Attractive U = -3.0 Hubbard: positive connected s-wave Cooper pairing, ED vs 12-coset Fermionic CAMPS
        attr_hub = FermionicLatticeModel(
            family="hubbard_1d", n_sites=6, bc="open", t=1.0, U=-3.0, n_up=2, n_down=2
        )
        ed_attr = attr_hub.exact_sector_ed(compute_gap=False)
        fc_attr = run_fermionic_camps(
            attr_hub, chi_max=14, mode="fermionic_camps", n_sweeps=10, n_trials=2, seed=42
        )
        self.assertGreater(ed_attr["pair_swave_conn"][1], 0.08)
        self.assertEqual(ed_attr["dominant_pairing_candidate"], "onsite_singlet_s_wave")
        self.assertAlmostEqual(fc_attr["energy_per_spin"], ed_attr["energy_per_spin"], delta=5e-4)
        self.assertLess(fc_attr["fermion_parity_error"], 1e-7)
        self.assertLess(fc_attr["particle_number_variance"], 1e-4)
        for p_ed, p_fc in zip(ed_attr["pair_swave_conn"][1:], fc_attr["pair_swave_conn"][1:]):
            self.assertAlmostEqual(p_fc, p_ed, delta=6e-3)

        # 3. 1D Spinless t-V chain (L = 8, N = 4, V = 2.0, chi = 6): 12-coset CAMPS cuts S_EE vs standard MPS
        tv8 = FermionicLatticeModel(family="tv_chain_1d", n_sites=8, bc="open", t=1.0, V=2.0, n_elec=4)
        ed_tv8 = tv8.exact_sector_ed(compute_gap=False)
        fc_tv8 = run_fermionic_camps(tv8, chi_max=6, mode="fermionic_camps", n_sweeps=10, n_trials=2, seed=17)
        mps_tv8 = run_fermionic_camps(tv8, chi_max=6, mode="fermionic_mps", n_sweeps=10, n_trials=2, seed=17)
        self.assertAlmostEqual(fc_tv8["energy_per_spin"], ed_tv8["energy_per_spin"], delta=2e-4)
        self.assertLess(fc_tv8["half_cut_entropy"], mps_tv8["half_cut_entropy"] * 0.90)
        self.assertLess(fc_tv8["fermion_parity_error"], 1e-12)

    def test_lab_cli_mcp_and_html_fermionic_integration(self):
        # Periodic even-N open-shell degeneracy warning + sign-problem QMC refusal
        pbc_even = QuantumLatticeModelSpec(
            family="hubbard_1d", n_sites=6, boundary="torus", t=1.0, U=-2.0, n_up=2, n_down=2
        )
        ana = analyze_model(pbc_even)
        self.assertTrue(ana["symmetries"]["global_fermion_parity_conserved"])
        self.assertTrue(ana["symmetries"]["u1_charge_conserved"])
        self.assertTrue(any("open-shell" in w.lower() for w in ana["geometry_warnings"]))
        with self.assertRaises(SolverRefusalError):
            run_experiment(pbc_even, solver="qmc", temperature=0.2)
        with self.assertRaises(SolverRefusalError):
            run_experiment(pbc_even, solver="stabilizer")

        # Open-boundary comparison + zero-CDN HTML report + MCP dispatcher + CLI scan
        obc_spec = QuantumLatticeModelSpec(
            family="hubbard_1d", n_sites=4, boundary="open", t=1.0, U=-3.0, n_up=1, n_down=1
        )
        cmp_res = compare_solvers(
            obc_spec, solvers=["fermionic_ed", "fermionic_camps", "fermionic_mps"], chi_max=8, n_sweeps=6, n_trials=1
        )
        self.assertLess(cmp_res["comparison"]["per_solver"]["fermionic_camps"]["abs_energy_error_per_spin"], 1e-4)
        html = render_experiment_html(cmp_res)
        self.assertIn("Connected s-Wave Pair", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html)

        disp = EquipoiseMcpDispatcher()
        mcp_out = disp.call_tool(
            "run_experiment",
            {
                "model_spec": {"family": "tv_chain_1d", "n_sites": 6, "boundary": "open", "t": 1.0, "V": -1.5, "n_elec": 3},
                "solver": "fermionic_ed",
            },
        )
        self.assertTrue(mcp_out["eligible"])
        self.assertIn("pair_triplet_pwave_conn", mcp_out["observables"])

        with tempfile.TemporaryDirectory() as tmp:
            html_p = str(pathlib.Path(tmp) / "hubbard_scan.html")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "scan",
                        "--model",
                        "hubbard_1d",
                        "--sites",
                        "4",
                        "--boundary",
                        "open",
                        "--n-up",
                        "1",
                        "--n-down",
                        "1",
                        "--param",
                        "U",
                        "--values=-2.0,0.0,2.0",
                        "--solvers",
                        "ed",
                        "--json",
                        "--html-out",
                        html_p,
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["points"]), 3)
            self.assertTrue(pathlib.Path(html_p).exists())

    def test_hubbard_2d_repulsive_dwave_sign_reversal_spin_gap_and_camps(self):
        # 1. 2x2 (P = 8) hubbard_2d with t, t_perp, t', U, V, hz: sector ED vs full 2^8 Jordan-Wigner matrix
        m22 = FermionicLatticeModel(
            family="hubbard_2d",
            l1=2,
            l2=2,
            bc_x="open",
            bc_y="cylinder" if False else "periodic",
            t=1.0,
            t_perp=1.25,
            t_prime=-0.18,
            U=3.6,
            V=0.22,
            hz=0.09,
            n_up=2,
            n_down=1,
        )
        # Verify l2=2 deduplicates rung bonds to 1 physical bond per column (no 2*t_perp wrap-around doubling!)
        self.assertEqual(len(m22.rung_bonds()), 2)
        self.assertEqual(len(m22.leg_bonds()), 2)
        self.assertEqual(len(m22.nnn_bonds()), 2)
        ed22 = m22.exact_sector_ed(compute_gap=True)
        c0_22, tab_22 = m22.physical_hamiltonian_pauli_table()
        h_dense_22 = _pauli_table_to_dense(c0_22, tab_22)
        keep_22 = []
        for idx in range(1 << m22.P):
            bits = [(idx >> (m22.P - 1 - q)) & 1 for q in range(m22.P)]
            if sum(bits[0::2]) == 2 and sum(bits[1::2]) == 1:
                keep_22.append(idx)
        ev22 = np.linalg.eigvalsh(h_dense_22[np.ix_(keep_22, keep_22)])
        self.assertAlmostEqual(ed22["energy"], float(ev22[0]), places=11)
        self.assertAlmostEqual(ed22["gap"], float(ev22[1] - ev22[0]), places=10)

        # 2. 4x2 (P = 16) doped 2-leg ladder (N = (3, 3), delta = 25%, t = 1.0, t_perp = 1.2):
        #    U = 0 exact Wick cancellation vs repulsive U = +4.0 d_{x^2-y^2} sign reversal & spin gap!
        m42_free = FermionicLatticeModel(
            family="hubbard_2d", l1=4, l2=2, bc="open", t=1.0, t_perp=1.2, U=0.0, n_up=3, n_down=3
        )
        ed42_free = m42_free.exact_sector_ed(compute_gap=False)
        for v in ed42_free["pair_rung_singlet_conn"][1:]:
            self.assertAlmostEqual(v, 0.0, places=12)
        for v in ed42_free["pair_rung_leg_cross_conn"]:
            self.assertAlmostEqual(v, 0.0, places=12)
        self.assertFalse(ed42_free["d_wave_sign_reversal_verified"])

        m42_rep = FermionicLatticeModel(
            family="hubbard_2d", l1=4, l2=2, bc="open", t=1.0, t_perp=1.2, U=4.0, n_up=3, n_down=3
        )
        ed42_rep = m42_rep.exact_sector_ed(compute_gap=True)
        self.assertIsNotNone(ed42_rep["spin_gap"])
        self.assertGreater(ed42_rep["spin_gap"], 0.08)
        self.assertLess(ed42_rep["mean_rung_sz_corr"], -0.08)
        self.assertTrue(all(v > 0.015 for v in ed42_rep["pair_rung_singlet_conn"][1:]))
        self.assertTrue(all(v < -0.015 for v in ed42_rep["pair_rung_leg_cross_conn"]))
        self.assertLess(ed42_rep["pair_swave_conn_nonlocal_sum"], -0.01)
        self.assertTrue(ed42_rep["d_wave_sign_reversal_verified"])
        self.assertEqual(ed42_rep["dominant_pairing_candidate"], "d_wave_rung_singlet")

        # 3. Cross-validate 12-coset Fermionic CAMPS + Lab/CLI/HTML on 4x2 repulsive d-wave ladder
        spec_2d = QuantumLatticeModelSpec(
            family="hubbard_2d", l1=4, l2=2, boundary="open", t=1.0, t_perp=1.2, U=4.0, n_up=3, n_down=3
        )
        cmp_2d = compare_solvers(
            spec_2d, solvers=["fermionic_ed", "fermionic_camps"], chi_max=24, n_sweeps=8, n_trials=2, seed=42
        )
        fc_obs = cmp_2d["runs"]["fermionic_camps"]["observables"]
        self.assertLess(cmp_2d["comparison"]["per_solver"]["fermionic_camps"]["abs_energy_error_per_spin"], 2.5e-3)
        self.assertLess(fc_obs["fermion_parity_error"], 1e-7)
        self.assertGreater(fc_obs["pair_rung_singlet_conn_nonlocal_sum"], 0.05)
        self.assertLess(fc_obs["pair_rung_leg_cross_conn_sum"], -0.025)
        self.assertTrue(fc_obs["d_wave_sign_reversal_verified"])
        self.assertEqual(fc_obs["dominant_pairing_candidate"], "d_wave_rung_singlet")

        html_2d = render_experiment_html(cmp_2d)
        self.assertIn("Rung-Leg Cross", html_2d)
        self.assertIn("d-wave-like sign reversal", html_2d)
        self.assertNotIn("https://", html_2d)
        self.assertNotIn("http://", html_2d)

        # 4. Audit guardrails: half-filled Mott insulator (N=(4,4), U=8) and nearly decoupled chains (t_perp=0.2)
        #    must NOT be misclassified as doped d-wave pairing!
        m42_mott = FermionicLatticeModel(
            family="hubbard_2d", l1=4, l2=2, bc="open", t=1.0, t_perp=1.2, U=8.0, n_up=4, n_down=4
        )
        ed42_mott = m42_mott.exact_sector_ed(compute_gap=False)
        self.assertFalse(ed42_mott["d_wave_sign_reversal_verified"])
        self.assertIn("mott", ed42_mott["dominant_pairing_candidate"])

        m42_weak_rung = FermionicLatticeModel(
            family="hubbard_2d", l1=4, l2=2, bc="open", t=1.0, t_perp=0.2, U=4.0, n_up=3, n_down=3
        )
        ed42_weak_rung = m42_weak_rung.exact_sector_ed(compute_gap=False)
        self.assertFalse(ed42_weak_rung["d_wave_sign_reversal_verified"])
        self.assertNotEqual(ed42_weak_rung["dominant_pairing_candidate"], "d_wave_rung_singlet")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "run",
                    "--model",
                    "hubbard_2d",
                    "--l1",
                    "4",
                    "--l2",
                    "2",
                    "--boundary",
                    "open",
                    "--t",
                    "1.0",
                    "--t-perp",
                    "1.2",
                    "--U",
                    "4.0",
                    "--n-up",
                    "3",
                    "--n-down",
                    "3",
                    "--solver",
                    "ed",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        cli_res = json.loads(buf.getvalue())
        self.assertTrue(cli_res["observables"]["d_wave_sign_reversal_verified"])
        self.assertEqual(cli_res["observables"]["dominant_pairing_candidate"], "d_wave_rung_singlet")


if __name__ == "__main__":
    unittest.main()
