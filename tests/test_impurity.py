# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Mathematical, physical, spectral sum-rule, and <S^2>(R) distance-dependence unit tests
for Milestone 3: Single-Impurity Anderson / Kondo Model (`anderson_impurity_1d`),
non-magnetic lattice vacancies, and Haldane vs Tomonaga-Luttinger-liquid vs Kondo
bipartite spin-fluctuation profiles.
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

from equipoise.camps import PauliSumTable  # noqa: E402
from equipoise.cli import main as cli_main  # noqa: E402
from equipoise.fermion import FermionicLatticeModel, fermion_monomial_hermitian_pauli_terms  # noqa: E402
from equipoise.impurity import (  # noqa: E402
    SingleImpurityAndersonChain,
    SpinHalfXXZChain,
    compare_haldane_tll_kondo_s2_profiles,
    render_haldane_tll_kondo_s2_html,
    run_anderson_impurity_camps,
)
from equipoise.lab import (  # noqa: E402
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from equipoise.mcp_server import EquipoiseMcpDispatcher  # noqa: E402
from equipoise.spin1 import Spin1HaldaneChain  # noqa: E402


def _pauli_table_to_dense(c0: float, table: PauliSumTable) -> np.ndarray:
    """Reconstructs explicit 2^P x 2^P dense complex128 matrix for small-L exact verification."""
    p = table.num_qubits
    mats = {
        (0, 0): np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    dim = 1 << p
    out = float(c0) * np.eye(dim, dtype=np.complex128)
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


def _jw_creation_dense(num_modes: int, mode_q: int) -> np.ndarray:
    """Explicit 2^P x 2^P Jordan-Wigner creation operator c_q^dag = Z_0 ... Z_{q-1} (X_q - i Y_q)/2."""
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sp = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)  # |1><0| since Z|0>=+|0>, Z|1>=-|1| => n=(1-Z)/2
    op = np.array([[1.0]], dtype=np.complex128)
    for q in range(num_modes):
        op = np.kron(op, z2 if q < mode_q else (sp if q == mode_q else i2))
    return op


class TestImpurityKondoAndS2Profiles(unittest.TestCase):
    def test_siam_sector_ed_vs_dense_4l_jordan_wigner_matrix_exact(self):
        """
        Independent 2^{2L} = 256 dense Jordan-Wigner verification on L = 4 SIAM:
        checks E_0, gap, <S_i . S_j>, <S_cloud(R)^2>, 4-state impurity RDM, and exact Lehmann G_f^R(omega + i*eta).
        """
        model = SingleImpurityAndersonChain(
            n_sites=4,
            bc="open",
            t=1.0,
            V_hyb=0.55,
            U=5.2,
            eps_f=-2.1,
            U_bath=0.8,
            mu_bath=0.35,
            hz_imp=0.18,
            n_up=2,
            n_down=2,
        )
        ed = model.exact_sector_ed(
            compute_gap=True,
            compute_spectral=True,
            omega_min=-6.0,
            omega_max=6.0,
            num_omega=61,
            eta=0.15,
            use_cpp=False,
        )

        P = model.P
        c0, tab = model.build_pauli_hamiltonian(penalty_weight=0.0)
        h_full = _pauli_table_to_dense(c0, tab)
        self.assertTrue(np.allclose(h_full, h_full.conj().T, atol=1e-13))

        # Extract basis indices for any (nu, nd) sector in big-endian qubit basis |q_0 q_1 ... q_{P-1}>
        def sector_indices(nu: int, nd: int) -> np.ndarray:
            keep = []
            for idx in range(1 << P):
                cnt_u = sum((idx >> (P - 1 - 2 * i)) & 1 for i in range(model.n_sites))
                cnt_d = sum((idx >> (P - 1 - (2 * i + 1))) & 1 for i in range(model.n_sites))
                if cnt_u == nu and cnt_d == nd:
                    keep.append(idx)
            return np.asarray(keep, dtype=np.int64)

        idx_gs = sector_indices(2, 2)
        self.assertEqual(len(idx_gs), model.sector_dimension)
        evals_gs, evecs_gs = np.linalg.eigh(h_full[np.ix_(idx_gs, idx_gs)])
        self.assertAlmostEqual(ed["energy"], float(evals_gs[0]), places=12)
        self.assertAlmostEqual(ed["gap"], float(evals_gs[1] - evals_gs[0]), places=12)

        psi_full = np.zeros(1 << P, dtype=np.complex128)
        psi_full[idx_gs] = evecs_gs[:, 0]

        # Build exact spin operators S_i^alpha in full 256-dim space and compare C_{ij} = <S_i . S_j>
        cre = [_jw_creation_dense(P, q) for q in range(P)]
        ann = [c.conj().T for c in cre]
        sx_ops, sy_ops, sz_ops = [], [], []
        for i in range(model.n_sites):
            sp_i = cre[2 * i] @ ann[2 * i + 1]
            sm_i = cre[2 * i + 1] @ ann[2 * i]
            sx_ops.append(0.5 * (sp_i + sm_i))
            sy_ops.append(-0.5j * (sp_i - sm_i))
            sz_ops.append(0.5 * (cre[2 * i] @ ann[2 * i] - cre[2 * i + 1] @ ann[2 * i + 1]))

        ss_dense = np.zeros((model.n_sites, model.n_sites), dtype=np.float64)
        for i in range(model.n_sites):
            for j in range(model.n_sites):
                op_ij = sx_ops[i] @ sx_ops[j] + sy_ops[i] @ sy_ops[j] + sz_ops[i] @ sz_ops[j]
                ss_dense[i, j] = float(np.real(np.vdot(psi_full, op_ij @ psi_full)))

        self.assertTrue(np.allclose(ed["local_s2_profile"], np.diag(ss_dense), atol=1e-12))
        self.assertTrue(np.allclose(ed["impurity_spin_corr"], ss_dense[0, :], atol=1e-12))
        cum_dense = [float(np.sum(ss_dense[: r + 1, : r + 1])) for r in range(model.n_sites)]
        self.assertTrue(np.allclose(ed["cumulative_screening_s2"], cum_dense, atol=1e-12))

        # Exact Lehmann spectral representation of G_f^R(omega + i*eta) across all 256 eigenstates
        ev_all, ec_all = np.linalg.eigh(h_full)
        e0_exact = float(evals_gs[0])
        w_grid = np.asarray(ed["omega_grid"], dtype=np.float64)
        z_grid = w_grid.astype(np.complex128) + 1j * 0.15
        g_lehmann_avg = np.zeros_like(z_grid)
        for q_imp in (0, 1):
            v_add = ec_all.conj().T @ (cre[q_imp] @ psi_full)
            v_rem = ec_all.conj().T @ (ann[q_imp] @ psi_full)
            w_add = np.abs(v_add) ** 2
            w_rem = np.abs(v_rem) ** 2
            g_q = np.sum(w_add[None, :] / (z_grid[:, None] - (ev_all[None, :] - e0_exact)), axis=1) + np.sum(
                w_rem[None, :] / (z_grid[:, None] - (e0_exact - ev_all[None, :])), axis=1
            )
            g_lehmann_avg += 0.5 * g_q

        g_lanczos = np.asarray(ed["greens_re_imp"]) + 1j * np.asarray(ed["greens_im_imp"])
        self.assertLess(float(np.max(np.abs(g_lanczos - g_lehmann_avg))), 1e-12)

    def test_greens_function_sum_rules_noninteracting_resolvent_and_particle_hole_symmetry(self):
        # 1. Non-interacting U = 0 resonant level matches single-particle resolvent [(z I - h_1p)^{-1}]_{00}
        m_free = SingleImpurityAndersonChain(n_sites=8, bc="open", t=1.0, V_hyb=0.45, U=0.0, eps_f=0.3, hz_imp=0.2)
        r_free = m_free.exact_sector_ed(compute_gap=False, compute_spectral=True, eta=0.09, use_cpp=False)
        self.assertLess(float(r_free["noninteracting_gf_max_error"]), 1e-12)
        self.assertAlmostEqual(float(r_free["spectral_weight_sum"]), 1.0, places=12)
        self.assertLess(float(r_free["spectral_first_moment_error"]), 1e-12)

        # 2. Symmetric Kondo regime (L = 8, U = 6, eps_f = -3, V_hyb = 0.5): sum rules + A(-omega) == A(+omega)
        m_kondo = SingleImpurityAndersonChain(n_sites=8, bc="open", t=1.0, V_hyb=0.5, U=6.0)
        r_kondo = m_kondo.exact_sector_ed(
            compute_gap=True,
            compute_spectral=True,
            omega_min=-6.0,
            omega_max=6.0,
            num_omega=241,
            eta=0.12,
            use_cpp=False,
        )
        self.assertAlmostEqual(float(r_kondo["spectral_weight_sum"]), 1.0, places=12)
        self.assertAlmostEqual(float(r_kondo["spectral_first_moment"]), 0.0, places=11)
        self.assertLess(float(r_kondo["spectral_first_moment_error"]), 1e-12)
        a_imp = np.asarray(r_kondo["spectral_A_imp"], dtype=np.float64)
        self.assertTrue(np.all(a_imp >= -1e-14))
        # L = 8 with 80 Krylov poles approximates 3,920-dim particle/hole continua to ~3e-6 PH symmetry;
        # L = 6 with lanczos_poles = 300 saturates the full 300-dim Krylov space to machine precision (<1e-12):
        self.assertTrue(np.allclose(a_imp, a_imp[::-1], atol=1e-5))
        r_k6_full = SingleImpurityAndersonChain(n_sites=6, bc="open", t=1.0, V_hyb=0.5, U=6.0).exact_sector_ed(
            compute_gap=False, compute_spectral=True, omega_min=-6.0, omega_max=6.0, num_omega=121, lanczos_poles=300, use_cpp=False
        )
        a_k6 = np.asarray(r_k6_full["spectral_A_imp"], dtype=np.float64)
        self.assertTrue(np.allclose(a_k6, a_k6[::-1], atol=1e-12))
        self.assertAlmostEqual(float(r_kondo["impurity_occupancy"]), 1.0, places=11)
        self.assertGreater(float(r_kondo["impurity_s2"]), 0.68)
        self.assertLess(float(r_kondo["impurity_bath_singlet_sum"]), -0.68)
        self.assertAlmostEqual(float(r_kondo["total_spin_s2"]), 0.0, places=10)
        self.assertEqual(r_kondo["regime_diagnosis"], "kondo_local_moment_singlet")
        self.assertIsNotNone(r_kondo["hubbard_satellite_omega_pos"])
        self.assertGreater(float(r_kondo["hubbard_satellite_omega_pos"]), 1.8)

    def test_12coset_fermionic_camps_vs_sector_ed_and_even_odd_kondo_screening(self):
        # Even L = 6 accommodates a full global Kondo singlet (<S_cloud(L-1)^2> == 0)
        m6 = SingleImpurityAndersonChain(n_sites=6, bc="open", t=1.0, V_hyb=0.5, U=6.0)
        ed6 = m6.exact_sector_ed(compute_gap=False, compute_spectral=False, use_cpp=False)
        camps6 = run_anderson_impurity_camps(m6, method="camps", chi_max=22, n_sweeps=8, seed=42)
        self.assertAlmostEqual(camps6["energy_per_spin"], ed6["energy_per_spin"], delta=1.5e-3)
        self.assertLess(camps6["fermion_parity_error"], 1e-6)
        self.assertAlmostEqual(camps6["impurity_s2"], ed6["impurity_s2"], delta=0.025)
        self.assertLess(camps6["total_spin_s2"], 0.05)

        # Odd L = 5 (N_up = 3, N_dn = 2) leaves one uncompensated S_tot = 1/2 (<S_cloud(L-1)^2> = 3/4 = 0.75)
        m5 = SingleImpurityAndersonChain(n_sites=5, bc="open", t=1.0, V_hyb=0.5, U=6.0)
        ed5 = m5.exact_sector_ed(compute_gap=False, compute_spectral=False, use_cpp=False)
        self.assertAlmostEqual(float(ed5["total_spin_s2"]), 0.75, places=10)

    def test_haldane_aklt_and_tll_s2_distance_dependence_and_lattice_vacancies(self):
        # 1. AKLT geometric decay <S_R^2> -> 3/2 + (1/2)(-1/3)^{R-1} (saturation to 3/2 = 3/4 + 3/4)
        ak10 = Spin1HaldaneChain(n_sites=10, bc="open", J=1.0, beta_bq=1.0 / 3.0, sz_target=1)
        r_ak10 = ak10.exact_aklt_observables()
        asymp = r_ak10["aklt_block_s2_asymptotic"]
        # Prefix block [0..R-1] on open chain has 1 bulk cut + 1 polarized left edge -> check bulk periodic ring saturation:
        ak8_ring = Spin1HaldaneChain(n_sites=8, bc="periodic", J=1.0, beta_bq=1.0 / 3.0)
        r_ak8_ring = ak8_ring.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(r_ak8_ring["block_s2_profile"][0], 2.0, places=10)
        self.assertAlmostEqual(r_ak8_ring["block_s2_profile"][1], 4.0 / 3.0, delta=0.01)
        self.assertAlmostEqual(r_ak8_ring["block_s2_profile"][3], 1.5, delta=0.05)
        self.assertAlmostEqual(r_ak8_ring["block_s2_profile"][-1], 0.0, places=10)
        self.assertAlmostEqual(asymp[0], 2.0, places=12)
        self.assertAlmostEqual(asymp[1], 4.0 / 3.0, places=12)

        # 2. Spin-1 periodic ring (L = 7) with 1 non-magnetic vacancy == open L = 6 Spin-1 Haldane chain!
        ring_vac = Spin1HaldaneChain(n_sites=7, bc="periodic", J=1.0, vacancy_sites=[0])
        open_6 = Spin1HaldaneChain(n_sites=6, bc="open", J=1.0)
        rv_ed = ring_vac.exact_sector_ed(compute_gap=True)
        o6_ed = open_6.exact_sector_ed(compute_gap=True)
        self.assertAlmostEqual(rv_ed["energy"], o6_ed["energy"], places=8)
        self.assertAlmostEqual(rv_ed["local_s2_profile"][0], 0.0, places=12)
        self.assertTrue(np.allclose(rv_ed["block_s2_profile"], o6_ed["block_s2_profile"], atol=1e-7))

        # 3. 1D Spin-1/2 XX TLL (Delta = 0, K = 1, L = 16): 2-cut PBC slope 1/pi^2 vs 1-cut vacancy half-slope 1/(2 pi^2)
        xx_pbc = SpinHalfXXZChain(n_sites=16, bc="periodic", J=1.0, delta=0.0).exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(xx_pbc["tll_cft_sz2_slope_analytic"], 1.0 / (math.pi ** 2), places=12)
        self.assertAlmostEqual(xx_pbc["tll_cft_sz2_slope_fitted"], 1.0 / (math.pi ** 2), delta=3e-3)

        xx_vac = SpinHalfXXZChain(n_sites=17, bc="periodic", J=1.0, delta=0.0, vacancy_sites=[0]).exact_sector_ed(
            compute_gap=False
        )
        self.assertAlmostEqual(xx_vac["local_s2_profile"][0], 0.0, places=12)
        self.assertAlmostEqual(xx_vac["tll_cft_sz2_slope_analytic"], 1.0 / (2.0 * math.pi ** 2), places=12)
        # Finite-size O(1/L) Friedel boundary correction at L_act = 16 gives ~0.0415 vs 1/(2 pi^2) = 0.05066
        self.assertAlmostEqual(xx_vac["tll_cft_sz2_slope_fitted"], 1.0 / (2.0 * math.pi ** 2), delta=0.011)
        self.assertLess(xx_vac["tll_cft_sz2_slope_fitted"], 0.55 * xx_pbc["tll_cft_sz2_slope_fitted"])

        # 4. 1D Repulsive Hubbard potential vacancy (V_imp = 60.0) & multi-regime <S^2>(R) HTML explorer
        hub_vac = FermionicLatticeModel(
            "hubbard_1d", n_sites=6, bc="periodic", t=1.0, U=4.0, impurity_site=0, V_imp=60.0
        ).exact_sector_ed(compute_gap=False)
        self.assertLess(hub_vac["local_density"][0], 0.005)
        self.assertLess(hub_vac["local_s2_profile"][0], 0.005)

        cmp_s2 = compare_haldane_tll_kondo_s2_profiles(
            l_haldane=8, l_tll=12, l_hubbard=6, l_kondo=6, u_kondo=6.0, v_hyb=0.5, use_cpp=False
        )
        html_s2 = render_haldane_tll_kondo_s2_html(cmp_s2)
        self.assertIn("<canvas", html_s2)
        self.assertNotIn("https://cdn", html_s2)

    def test_lab_guardrails_cli_mcp_and_html_export(self):
        sp = SpinModelSpec(family="anderson_impurity_1d", n_sites=6, U=5.0, V_hyb=0.5)
        ana = analyze_model(sp)
        self.assertTrue(ana["symmetries"]["global_fermion_parity_conserved"])
        for bad_solver in ("stabilizer", "free_majorana", "majorana_qmc", "aklt_exact"):
            with self.assertRaises(SolverRefusalError):
                run_experiment(sp, solver=bad_solver, use_cpp=False)

        sc = scan_parameter(
            SpinModelSpec(family="anderson_impurity_1d", n_sites=4, V_hyb=0.5),
            param_name="U",
            values=[0.0, 4.0],
            solvers=["ed"],
            use_cpp=False,
        )
        html_exp = render_experiment_html(sc)
        self.assertIn("<canvas", html_exp)
        self.assertNotIn("<script src=", html_exp)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "run",
                    "--model",
                    "anderson_impurity_1d",
                    "--sites",
                    "4",
                    "--U",
                    "4.0",
                    "--V-hyb",
                    "0.5",
                    "--solver",
                    "ed",
                    "--no-cpp",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        cli_res = json.loads(buf.getvalue())
        self.assertTrue(cli_res["eligible"])
        self.assertAlmostEqual(cli_res["observables"]["spectral_weight_sum"], 1.0, places=9)

        disp = EquipoiseMcpDispatcher()
        mcp_res = disp.call_tool(
            "run_experiment",
            {
                "model_spec": {"family": "anderson_impurity_1d", "n_sites": 4, "U": 4.0, "V_hyb": 0.5},
                "solver": "ed",
                "use_cpp": False,
            },
        )
        self.assertTrue(mcp_res["eligible"])


if __name__ == "__main__":
    unittest.main()
