# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit tests for the 1D Extended Bose-Hubbard Model (d = n_max + 1), Penrose-Onsager
Quasi-Condensate Fraction, Mott Charge Gap, and Analytical Bosonization / Bethe-Ansatz K_LL
(`equipoise.boson`, `equipoise.lab`, `equipoise.cli`, and `equipoise.mcp_server`).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.boson import BoseHubbardChain, run_bose_hubbard_mps  # noqa: E402
from equipoise.cli import main as cli_main  # noqa: E402
from equipoise.lab import (  # noqa: E402
    QuantumLatticeModelSpec,
    SolverRefusalError,
    analyze_model,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher  # noqa: E402


class TestBoseHubbardAndBosonization(unittest.TestCase):
    def test_mpo_dense_hamiltonian_and_1rdm_positivity_trace(self):
        """Verifies FSA-MPO == dense (n_max+1)^L Hamiltonian and 1-RDM Tr(rho^(1)) = N, rho^(1) >= 0."""
        for bc in ("open", "periodic"):
            model = BoseHubbardChain(n_sites=4, bc=bc, n_max=2, n_bosons=4, t=1.0, U=2.3, V=0.7, mu=0.4)
            mpo = model.build_mpo(include_mu=True)
            h_mpo = mpo.to_dense_matrix()
            h_ref = model.dense_hamiltonian_full_fock(include_mu=True)
            self.assertLess(float(np.max(np.abs(h_mpo - h_ref))), 1e-12)

            # Restrict dense full-Fock matrix directly onto the N_bosons = 4 subspace and verify ground energy
            n_op_full = np.zeros_like(h_ref)
            n1 = np.real(model.local_space.op("n")).astype(np.float64)
            id1 = np.eye(3, dtype=np.float64)
            for site in range(4):
                op = np.array([[1.0]], dtype=np.float64)
                for k in range(4):
                    op = np.kron(op, n1 if k == site else id1)
                n_op_full += op
            mask_n4 = np.abs(np.diag(n_op_full) - 4.0) < 1e-9
            e0_dense_sec = float(np.linalg.eigvalsh(h_ref[np.ix_(mask_n4, mask_n4)])[0])
            ed = model.exact_sector_ed(compute_gap=True)
            self.assertAlmostEqual(float(ed["energy"]), e0_dense_sec, places=10)
            self.assertAlmostEqual(float(ed["n_bosons_expectation"]), 4.0, places=10)
            self.assertLess(float(ed["particle_number_variance"]), 1e-11)
            nat_occ = np.asarray(ed["natural_orbital_occupations"], dtype=np.float64)
            self.assertTrue(np.all(nat_occ >= -1e-12))
            self.assertAlmostEqual(float(np.sum(nat_occ)), 4.0, places=9)

    def test_ideal_bec_limit_condensate_fraction_unity(self):
        """At U = V = 0 with n_max >= N_bosons, all bosons condense into the lowest Bloch/standing orbital (f_cond = 1)."""
        pbc = BoseHubbardChain(n_sites=5, bc="periodic", n_max=5, n_bosons=5, t=1.0, U=0.0, V=0.0)
        r_pbc = pbc.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(float(r_pbc["energy"]), -10.0, places=10)
        self.assertAlmostEqual(float(r_pbc["condensate_fraction"]), 1.0, places=10)
        self.assertAlmostEqual(float(r_pbc["n_k0_fraction"]), 1.0, places=10)
        self.assertEqual(r_pbc["phase_diagnosis"], "ideal_bec_condensate")

        obc = BoseHubbardChain(n_sites=5, bc="open", n_max=5, n_bosons=5, t=1.0, U=0.0, V=0.0)
        r_obc = obc.exact_sector_ed(compute_gap=False)
        e_exact_obc = -2.0 * 5.0 * math.cos(math.pi / 6.0)
        self.assertAlmostEqual(float(r_obc["energy"]), e_exact_obc, places=10)
        self.assertAlmostEqual(float(r_obc["condensate_fraction"]), 1.0, places=10)

    def test_tonks_girardeau_and_bethe_ansatz_bosonization_k_ll(self):
        """Verifies exact K_LL = 1 at V = 0 on both OBC and PBC, and Bethe-ansatz K_LL across V/t + CDW transition."""
        for bc in ("open", "periodic"):
            tg = BoseHubbardChain(n_sites=10, bc=bc, n_max=1, n_bosons=5, t=1.0, U=0.0, V=0.0)
            r_tg = tg.exact_sector_ed(compute_gap=False)
            self.assertAlmostEqual(float(r_tg["luttinger_K_est"]), 1.0, places=9)
            self.assertAlmostEqual(float(r_tg["luttinger_K_analytic"]), 1.0, places=10)

        # Bethe-ansatz check on L = 12 periodic ring across V = -1.0 (K = 1.5), V = +1.0 (K = 0.75), and V = +4.0 (CDW)
        m_att = BoseHubbardChain(n_sites=12, bc="periodic", n_max=1, n_bosons=6, t=1.0, V=-1.0)
        r_att = m_att.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(float(r_att["luttinger_K_analytic"]), 1.5, places=9)
        self.assertAlmostEqual(float(r_att["luttinger_K_est"]), 1.5, delta=0.08)

        m_rep = BoseHubbardChain(n_sites=12, bc="periodic", n_max=1, n_bosons=6, t=1.0, V=1.0)
        r_rep = m_rep.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(float(r_rep["luttinger_K_analytic"]), 0.75, places=9)
        self.assertAlmostEqual(float(r_rep["luttinger_K_est"]), 0.75, delta=0.025)

        m_cdw = BoseHubbardChain(n_sites=12, bc="periodic", n_max=1, n_bosons=6, t=1.0, V=4.0)
        r_cdw = m_cdw.exact_sector_ed(compute_gap=False)
        self.assertEqual(r_cdw["phase_diagnosis"], "cdw_insulator")
        self.assertGreater(float(r_cdw["staggered_density_bulk"]), 0.10)

    def test_superfluid_to_mott_transition_and_pure_python_mps_parity(self):
        """Verifies pure-Python ED vs pure-Python FSA-MPO DMRG across Superfluid (U=1.2) and Mott Insulator (U=8.0)."""
        sf = BoseHubbardChain(n_sites=6, bc="open", n_max=3, n_bosons=6, t=1.0, U=1.2)
        mott = BoseHubbardChain(n_sites=6, bc="open", n_max=3, n_bosons=6, t=1.0, U=8.0)

        ed_sf = sf.exact_sector_ed(compute_gap=True)
        mps_sf = run_bose_hubbard_mps(sf, chi_max=28, n_sweeps=8, n_trials=1, seed=42)
        self.assertEqual(ed_sf["phase_diagnosis"], "tomonaga_luttinger_superfluid")
        self.assertAlmostEqual(float(mps_sf["energy"]), float(ed_sf["energy"]), delta=1e-4)
        self.assertAlmostEqual(float(mps_sf["condensate_fraction"]), float(ed_sf["condensate_fraction"]), delta=2e-3)
        self.assertLess(float(mps_sf["energy_variance"]) / 36.0, 1e-5)

        ed_mi = mott.exact_sector_ed(compute_gap=True)
        mps_mi = run_bose_hubbard_mps(mott, chi_max=28, n_sweeps=8, n_trials=1, seed=42)
        self.assertEqual(ed_mi["phase_diagnosis"], "mott_insulator")
        self.assertAlmostEqual(float(mps_mi["energy"]), float(ed_mi["energy"]), delta=1e-5)
        self.assertGreater(float(ed_mi["condensate_fraction"]), 0.0)
        self.assertGreater(float(ed_sf["condensate_fraction"]), float(ed_mi["condensate_fraction"]) + 0.35)
        self.assertGreater(float(ed_mi["mott_charge_gap"]), float(ed_sf["mott_charge_gap"]) + 2.5)
        self.assertGreater(float(ed_sf["luttinger_K_est"]), 2.0)
        self.assertLess(float(ed_mi["luttinger_K_est"]), 0.5)

    def test_lab_guardrails_fock_cutoff_warning_cli_mcp_and_html(self):
        """Verifies Lab guardrails (CAMPS/QMC refused), Fock-cutoff certificate warning, CLI, MCP, and zero-CDN HTML."""
        sp_low_cut = QuantumLatticeModelSpec(
            family="bose_hubbard_1d", n_sites=6, bc_x="open", n_max=2, n_bosons=6, t=1.0, U=0.4
        )
        ana = analyze_model(sp_low_cut)
        self.assertEqual(ana["hamiltonian_summary"]["local_hilbert_dim"], 3)
        self.assertTrue(ana["solver_eligibility"]["ed"]["eligible"])
        self.assertTrue(ana["solver_eligibility"]["mps"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["camps"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["majorana_qmc"]["eligible"])
        self.assertTrue(any("Hohenberg" in w or "Mermin-Wagner" in w for w in ana["geometry_warnings"]))

        with self.assertRaises(SolverRefusalError):
            run_experiment(sp_low_cut, solver="camps")
        with self.assertRaises(SolverRefusalError):
            run_experiment(sp_low_cut, solver="qmc")

        res_low = run_experiment(sp_low_cut, solver="ed", use_cpp=False, compute_gap=False)
        self.assertIn("fock_cutoff_warning", res_low["certificate"])

        cmp_res = compare_solvers(
            QuantumLatticeModelSpec(family="bec", n_sites=6, n_max=3, n_bosons=6, U=2.0),
            solvers=("ed", "mps", "camps"),
            chi_max=24,
            n_sweeps=6,
            n_trials=1,
            use_cpp=False,
        )
        html_cmp = render_experiment_html(cmp_res)
        self.assertIn("1-Body Corr", html_cmp)
        self.assertIn("Momentum Dist n(k)", html_cmp)
        self.assertNotIn("https://", html_cmp)

        sc_res = scan_parameter(
            QuantumLatticeModelSpec(family="bosonization", n_sites=6, bc_x="periodic", n_max=1, n_bosons=3, V=0.0),
            "V",
            [0.0, 1.0, 4.0],
            solvers=("ed",),
            compute_gap=False,
            use_cpp=False,
        )
        html_sc = render_experiment_html(sc_res)
        self.assertIn("Penrose-Onsager f_cond", html_sc)
        self.assertIn("Bethe K_LL", html_sc)

        # CLI & MCP JSON-RPC check
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                ["run", "--model", "bose_hubbard_1d", "--sites", "6", "--n-max", "1", "--boundary", "torus", "--V", "0.0", "--solver", "ed", "--no-cpp", "--json"]
            )
        self.assertEqual(rc, 0)
        cli_payload = json.loads(buf.getvalue())
        self.assertAlmostEqual(float(cli_payload["observables"]["luttinger_K_est"]), 1.0, places=8)

        disp = EquipoiseMcpDispatcher()
        mcp_res = disp.call_tool(
            "run_experiment",
            {"model_spec": {"family": "bose_hubbard_1d", "n_sites": 6, "n_max": 3, "U": 2.0}, "solver": "ed", "compute_gap": True},
        )
        self.assertTrue(mcp_res["eligible"])
        self.assertGreater(float(mcp_res["observables"]["condensate_fraction"]), 0.7)


if __name__ == "__main__":
    unittest.main()
