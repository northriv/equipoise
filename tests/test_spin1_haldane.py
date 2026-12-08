# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Mathematical, algebraic, and physical verification tests for generalized d >= 2
LocalHilbertSpace, exact Finite-State-Automaton (FSA) LocalOperatorMPO, bipartite
U(1) sector-projected Spin-1 Lanczos ED, analytical AKLT Valence-Bond-Solid MPS,
2-site FSA-MPO DMRG, and Lab / CLI / MCP / zero-CDN HTML integration.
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

from equipoise.cli import main as cli_main  # noqa: E402
from equipoise.lab import (  # noqa: E402
    QuantumLatticeModelSpec,
    SolverRefusalError,
    analyze_model,
    build_pauli_hamiltonian,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher  # noqa: E402
from equipoise.spin1 import (  # noqa: E402
    LocalHilbertSpace,
    LocalOperatorMPO,
    Spin1HaldaneChain,
    aklt_exact_mps_tensors,
    run_spin1_mps,
)


def mps_to_dense_vector(mps_tensors: list[np.ndarray]) -> np.ndarray:
    """Contracts an arbitrary-d MPS [M_0, ..., M_{L-1}] into a 1D complex128 statevector."""
    acc = mps_tensors[0]  # (1, d_0, chi_1)
    for t in mps_tensors[1:]:
        acc = np.tensordot(acc, t, axes=([2], [0])).reshape(1, acc.shape[1] * t.shape[1], t.shape[2])
    return acc.reshape(-1)


def _dense_spin1_hamiltonian(model: Spin1HaldaneChain, u1_penalty_weight: float = 0.0) -> np.ndarray:
    """Explicit 3^L x 3^L dense Kronecker reference Hamiltonian for exact verification."""
    n = model.n_sites
    dim = 3 ** n
    i3 = np.eye(3, dtype=np.complex128)
    h = np.zeros((dim, dim), dtype=np.complex128)
    h1 = model.onsite_operator_3x3()
    if float(np.linalg.norm(h1)) > 0.0:
        for site in range(n):
            op = np.array([[1.0]], dtype=np.complex128)
            for k in range(n):
                op = np.kron(op, h1 if k == site else i3)
            h += op

    sx = model.local_space.op("Sx")
    sy = model.local_space.op("Sy")
    sz = model.local_space.op("Sz")
    for i, j in model.bonds():
        ss = np.zeros((dim, dim), dtype=np.complex128)
        for s_op in (sx, sy, sz):
            term = np.array([[1.0]], dtype=np.complex128)
            for k in range(n):
                term = np.kron(term, s_op if (k == i or k == j) else i3)
            ss += term
        h += model.J * (ss + model.beta_bq * (ss @ ss))

    if u1_penalty_weight > 0.0 and model.u1_sz_conserved:
        sz_tot = np.zeros((dim, dim), dtype=np.complex128)
        for site in range(n):
            term = np.array([[1.0]], dtype=np.complex128)
            for k in range(n):
                term = np.kron(term, sz if k == site else i3)
            sz_tot += term
        diff = sz_tot - float(model.sz_target) * np.eye(dim, dtype=np.complex128)
        h += u1_penalty_weight * (diff @ diff)
    return 0.5 * (h + h.conj().T)


class TestSpin1HaldaneAndLocalHilbertSpace(unittest.TestCase):
    def test_local_hilbert_space_spin_s_and_boson_algebras(self):
        # 1. Spin-1 (d = 3) SU(2) Lie algebra [S^x, S^y] = i S^z and Casimir S(S+1) = 2 I_3
        s1 = LocalHilbertSpace.spin_1()
        self.assertEqual(s1.dim, 3)
        sx, sy, sz = s1.op("Sx"), s1.op("Sy"), s1.op("Sz")
        self.assertTrue(np.allclose(sx @ sy - sy @ sx, 1.0j * sz, atol=1e-13))
        self.assertTrue(np.allclose(sy @ sz - sz @ sy, 1.0j * sx, atol=1e-13))
        self.assertTrue(np.allclose(sz @ sx - sx @ sz, 1.0j * sy, atol=1e-13))
        casimir = sx @ sx + sy @ sy + sz @ sz
        self.assertTrue(np.allclose(casimir, 2.0 * np.eye(3), atol=1e-13))

        # 2. Spin-3/2 (d = 4) Casimir S(S+1) = (15/4) I_4
        s32 = LocalHilbertSpace.spin_s(3)
        self.assertEqual(s32.dim, 4)
        c32 = s32.op("Sx") @ s32.op("Sx") + s32.op("Sy") @ s32.op("Sy") + s32.op("Sz") @ s32.op("Sz")
        self.assertTrue(np.allclose(c32, 3.75 * np.eye(4), atol=1e-13))

        # 3. Truncated Fock Boson (n_max = 3, d = 4) for Bose-Hubbard readiness
        bos = LocalHilbertSpace.boson(3)
        self.assertEqual(bos.dim, 4)
        b_op, bdag_op, n_op = bos.op("b"), bos.op("bdag"), bos.op("n")
        self.assertTrue(np.allclose(bdag_op @ b_op, n_op, atol=1e-13))
        self.assertTrue(np.allclose(np.diag(n_op), [0.0, 1.0, 2.0, 3.0], atol=1e-13))
        self.assertTrue(np.allclose(np.diag(b_op @ bdag_op - bdag_op @ b_op), [1.0, 1.0, 1.0, -3.0], atol=1e-13))

    def test_fsa_mpo_exact_dense_matrix_and_h_h2_contractions(self):
        for bc, pen in [("open", 0.0), ("periodic", 0.0), ("open", 7.5)]:
            hx_v = 0.0 if pen > 0.0 else 0.17
            mod = Spin1HaldaneChain(
                n_sites=4, bc=bc, J=1.15, beta_bq=0.27, D=-0.35, hz=0.13, hx=hx_v, sz_target=1
            )
            mpo: LocalOperatorMPO = mod.build_mpo(u1_penalty_weight=pen)
            h_mpo = mpo.to_dense_matrix()
            h_ref = _dense_spin1_hamiltonian(mod, u1_penalty_weight=pen)
            self.assertTrue(np.allclose(h_mpo, h_ref, atol=1e-12), msg=f"MPO mismatch for bc={bc}, pen={pen}")

            # Verify O(L) MPS <H> and <H^2> contractions against dense statevector on a random d=3 MPS
            rng = np.random.default_rng(123)
            chis = [1, 4, 5, 3, 1]
            mps = [
                (rng.standard_normal((chis[i], 3, chis[i + 1])) + 1j * rng.standard_normal((chis[i], 3, chis[i + 1])))
                for i in range(4)
            ]
            psi = mps_to_dense_vector(mps)
            nrm = float(np.linalg.norm(psi))
            mps[0] /= nrm
            psi /= nrm
            e_mpo = mpo.expectation(mps)
            e2_mpo = mpo.expectation_squared(mps)
            e_ref = float(np.real(np.vdot(psi, h_ref @ psi)))
            hpsi = h_ref @ psi
            e2_ref = float(np.real(np.vdot(hpsi, hpsi)))
            self.assertAlmostEqual(e_mpo, e_ref, places=11)
            self.assertAlmostEqual(e2_mpo, e2_ref, places=10)

    def test_spin1_sector_ed_vs_dense_3l_matrix_open_and_periodic(self):
        # 1. U(1)-conserving open and periodic L = 5 chains (3^5 = 243)
        for bc, sz_t in [("open", 0), ("periodic", 0), ("open", 1)]:
            mod = Spin1HaldaneChain(
                n_sites=5, bc=bc, J=1.0, beta_bq=0.19, D=0.28, hz=0.0, hx=0.0, sz_target=sz_t
            )
            ed = mod.exact_sector_ed(compute_gap=True)
            h_full = _dense_spin1_hamiltonian(mod)
            sz_1 = np.array([1.0, 0.0, -1.0])
            # Filter indices matching S_tot^z == sz_t
            keep_t = []
            keep_p1 = []
            for idx in range(3 ** 5):
                tmp = idx
                s_sum = 0
                for _ in range(5):
                    s_sum += int(sz_1[tmp % 3])
                    tmp //= 3
                if s_sum == sz_t:
                    keep_t.append(idx)
                elif s_sum == sz_t + 1:
                    keep_p1.append(idx)
            self.assertEqual(ed["sector_dimension"], len(keep_t))
            ev_t = np.linalg.eigvalsh(h_full[np.ix_(keep_t, keep_t)])
            self.assertAlmostEqual(ed["energy"], float(ev_t[0]), places=10)
            self.assertAlmostEqual(ed["intra_sector_gap"], float(ev_t[1] - ev_t[0]), places=9)
            self.assertLess(ed["energy_variance"], 1e-12)
            if bc == "periodic" and sz_t == 0:
                ev_p1 = np.linalg.eigvalsh(h_full[np.ix_(keep_p1, keep_p1)])
                self.assertAlmostEqual(ed["haldane_gap"], float(ev_p1[0] - ev_t[0]), places=9)

        # 2. U(1)-breaking transverse field hx != 0 on L = 4 periodic ring (3^4 = 81)
        mod_hx = Spin1HaldaneChain(n_sites=4, bc="periodic", J=1.0, beta_bq=-0.15, D=0.4, hz=0.11, hx=0.23)
        ed_hx = mod_hx.exact_sector_ed(compute_gap=True)
        ev_hx = np.linalg.eigvalsh(_dense_spin1_hamiltonian(mod_hx))
        self.assertEqual(ed_hx["sector_dimension"], 81)
        self.assertAlmostEqual(ed_hx["energy"], float(ev_hx[0]), places=10)
        self.assertAlmostEqual(ed_hx["gap"], float(ev_hx[1] - ev_hx[0]), places=9)

    def test_aklt_exact_analytic_identities_and_3way_cross_validation(self):
        # 1. Open L = 8 AKLT chain: E_0 = -(2/3) J (L - 1) = -14/3, Delta_edge = 0, {0.5, 0.5} SPT doublet
        ak_open = Spin1HaldaneChain(n_sites=8, bc="open", J=1.0, beta_bq=1.0 / 3.0, D=0.0)
        r_ak = ak_open.exact_aklt_observables()
        r_ed = ak_open.exact_sector_ed(compute_gap=True)
        r_mp = run_spin1_mps(ak_open, chi_max=12, n_sweeps=8, n_trials=2, compute_gap=True, seed=42)

        e_exact = -(2.0 / 3.0) * 7.0
        for r in (r_ak, r_ed, r_mp):
            self.assertAlmostEqual(r["energy"], e_exact, places=9)
            self.assertAlmostEqual(r["energy_per_bond"], -2.0 / 3.0, places=9)
            self.assertLess(r["energy_variance"], 1e-10)
            self.assertLess(r["edge_triplet_splitting"], 1e-9)
            self.assertLess(r["spt_entanglement_doublet_splitting"], 1e-9)
            self.assertAlmostEqual(r["edge_spin_left_polarized"], 0.5, places=6)
            self.assertAlmostEqual(r["edge_spin_right_polarized"], 0.5, places=6)
            self.assertAlmostEqual(r["string_order_bulk"], 4.0 / 9.0, delta=1e-3)
        # Open-chain AKLT string order is strictly independent of separation r (finite-L shift only)
        self.assertLess(max(r_ak["string_order_corr"]) - min(r_ak["string_order_corr"]), 1e-12)
        # Edge Spin-1/2 magnetization profile decays exponentially from the chain ends (~ (-1/3)^i)
        prof = r_ed["edge_polarized_sz_profile"]
        self.assertAlmostEqual(float(prof[0]), 2.0 / 3.0, delta=2e-3)
        self.assertAlmostEqual(float(prof[1]), -2.0 / 9.0, delta=2e-3)

        # Exact AKLT MPS statevector is a strict zero-variance eigenstate of H_AKLT
        ak_small = Spin1HaldaneChain(n_sites=5, bc="open", J=1.0, beta_bq=1.0 / 3.0)
        h5 = _dense_spin1_hamiltonian(ak_small)
        for edge_sec in (-1, 0, +1):
            psi_ak = mps_to_dense_vector(aklt_exact_mps_tensors(5, bc="open", edge_sz_sector=edge_sec))
            psi_ak /= np.linalg.norm(psi_ak)
            res_vec = h5 @ psi_ak - (-(2.0 / 3.0) * 4.0) * psi_ak
            self.assertLess(float(np.linalg.norm(res_vec)), 1e-12)

        # 2. Periodic L = 10 AKLT ring: E_0 = -(2/3) J L = -20/3, string order -> 4/9
        ak_pbc = Spin1HaldaneChain(n_sites=10, bc="periodic", J=1.0, beta_bq=1.0 / 3.0)
        rp_ak = ak_pbc.exact_aklt_observables()
        rp_ed = ak_pbc.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(rp_ak["energy"], -20.0 / 3.0, places=11)
        self.assertAlmostEqual(rp_ed["energy"], -20.0 / 3.0, places=10)
        self.assertAlmostEqual(rp_ak["string_order_bulk"], rp_ed["string_order_bulk"], places=8)
        self.assertAlmostEqual(rp_ak["string_order_bulk"], 4.0 / 9.0, delta=3e-3)

    def test_anisotropy_phases_and_lab_cli_mcp_guardrails(self):
        # 1. Three physical phases across single-ion anisotropy D on L = 8 open chain
        neel = Spin1HaldaneChain(n_sites=8, bc="open", J=1.0, beta_bq=0.0, D=-1.2).exact_sector_ed(compute_gap=False)
        hald = Spin1HaldaneChain(n_sites=8, bc="open", J=1.0, beta_bq=0.0, D=0.0).exact_sector_ed(compute_gap=True)
        triv = Spin1HaldaneChain(n_sites=8, bc="open", J=1.0, beta_bq=0.0, D=2.4).exact_sector_ed(compute_gap=True)
        self.assertIn("ising_neel_afm", neel["phase_diagnosis"])
        self.assertGreater(neel["staggered_zz_bulk"], 0.65)
        self.assertEqual(hald["phase_diagnosis"], "haldane_spt")
        self.assertGreater(hald["string_order_bulk"], 0.30)
        self.assertLess(hald["spt_entanglement_doublet_splitting"], 1e-10)
        self.assertEqual(triv["phase_diagnosis"], "trivial_large_d_or_polarized")
        self.assertLess(triv["string_order_bulk"], 0.035)
        self.assertGreater(triv["entanglement_spectrum"][0], 0.88)

        # 2. Hard architectural guardrails: no forced d=2 Pauli encoding, qubit CAMPS & QMC refused cleanly
        sp_s1 = QuantumLatticeModelSpec(family="spin1_haldane_chain", n_sites=8, boundary="open", J=1.0, beta_bq=0.0)
        self.assertEqual(sp_s1.local_hilbert_dim, 3)
        with self.assertRaises(ValueError):
            build_pauli_hamiltonian(sp_s1)
        ana = analyze_model(sp_s1)
        self.assertEqual(ana["hamiltonian_summary"]["local_hilbert_dim"], 3)
        self.assertFalse(ana["solver_eligibility"]["camps"]["eligible"])
        self.assertTrue(ana["solver_eligibility"]["mps"]["eligible"])
        with self.assertRaises(SolverRefusalError) as ctx_c:
            run_experiment(sp_s1, solver="camps")
        self.assertIn("mps", ctx_c.exception.structured["recommended_alternatives"])
        with self.assertRaises(SolverRefusalError):
            run_experiment(sp_s1, solver="qmc", temperature=0.2)

        # 3. Lab compare_solvers + scan_parameter + zero-CDN HTML + CLI + MCP dispatcher
        sp_ak6 = QuantumLatticeModelSpec(
            family="spin1_haldane_chain", n_sites=6, boundary="open", J=1.0, beta_bq=1.0 / 3.0
        )
        cmp6 = compare_solvers(sp_ak6, solvers=["aklt_exact", "ed", "mps", "camps"], chi_max=10, n_sweeps=6, n_trials=1)
        self.assertTrue(cmp6["comparison"]["per_solver"]["aklt_exact"]["eligible"])
        self.assertFalse(cmp6["comparison"]["per_solver"]["camps"]["eligible"])
        self.assertLess(cmp6["comparison"]["per_solver"]["mps"]["abs_energy_error_per_spin"], 1e-8)
        html_cmp = render_experiment_html(cmp6)
        self.assertIn("String Order O_str^z(r)", html_cmp)
        self.assertNotIn("https://", html_cmp)
        self.assertNotIn("http://", html_cmp)

        sc = scan_parameter(sp_s1, "D", [-0.8, 0.0, 1.8], solvers=["mps"], chi_max=14, n_sweeps=6, compute_gap=False)
        html_sc = render_experiment_html(sc)
        self.assertIn("String Order O_str^z (bulk)", html_sc)
        self.assertNotIn("https://", html_sc)

        disp = EquipoiseMcpDispatcher()
        # Direct Python keyword aliases D= and beta= on QuantumLatticeModelSpec
        sp_alias = QuantumLatticeModelSpec(family="spin1_haldane_chain", n_sites=6, boundary="open", D=0.5, beta=1.0 / 3.0)
        self.assertAlmostEqual(sp_alias.D_aniso, 0.5, places=12)
        self.assertAlmostEqual(sp_alias.D, 0.5, places=12)
        self.assertAlmostEqual(sp_alias.beta_bq, 1.0 / 3.0, places=12)
        mcp_ak = disp.call_tool(
            "run_experiment",
            {
                "model_spec": {"family": "spin1_haldane_chain", "n_sites": 8, "boundary": "open", "beta_bq": 1.0 / 3.0},
                "solver": "aklt_exact",
            },
        )
        self.assertTrue(mcp_ak["eligible"])
        self.assertAlmostEqual(mcp_ak["observables"]["energy_per_bond"], -2.0 / 3.0, places=8)

        with tempfile.TemporaryDirectory() as tmp:
            hp = str(pathlib.Path(tmp) / "spin1_cli.html")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        "--model",
                        "spin1_haldane_chain",
                        "--sites",
                        "6",
                        "--boundary",
                        "open",
                        "--J",
                        "1.0",
                        "--beta-bq",
                        str(1.0 / 3.0),
                        "--solver",
                        "ed",
                        "--json",
                        "--html-out",
                        hp,
                    ]
                )
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertAlmostEqual(cli_out["observables"]["energy_per_bond"], -2.0 / 3.0, places=8)
            self.assertTrue(pathlib.Path(hp).exists())


if __name__ == "__main__":
    unittest.main()
