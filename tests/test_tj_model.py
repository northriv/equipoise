# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit & physics-invariant tests for the no-double-occupancy (`d = 3`) `t-J` and multilayer
`t-t_perp-J-J_perp` correlated electron engine (`equipoise.tj_model`).
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise.effective_models import EffectiveModel


class TestTJLatticeModel(unittest.TestCase):
    def test_dense_mpo_vs_combinadic_hamiltonian_all_three_site_orderings(self) -> None:
        # Inhomogeneous 4-site graph exercising all three 3-site orderings:
        # j < a < c, a < j < c (middle site inside JW string -> F_j @ B_j), and a < c < j.
        hops = [(0, 2, 1.1), (2, 3, 0.85), (0, 3, 0.45), (1, 3, 0.95), (0, 1, 0.65)]
        exchs = [(0, 2, 0.48), (2, 3, 0.31), (1, 3, 0.37), (0, 1, 0.22)]
        dens = [(0, 3, 0.15), (1, 2, -0.10)]
        pots = [0.20, -0.15, 0.05, -0.10]

        for nu, nd in ((1, 1), (2, 1)):
            m = eq.TJLatticeModel.from_custom_graph(
                4,
                hops,
                exchs,
                density_bonds=dens,
                U_parent=9.0,
                include_three_site=True,
                three_site_scale=1.0,
                alpha_nn=1.0,
                site_potentials=pots,
                hz=0.18,
                n_up=nu,
                n_down=nd,
            )
            self.assertGreaterEqual(len(m.three_site_triples), 6)
            h_mpo_full = m.build_mpo(penalty_weight=0.0, real_dtype=True).to_dense_matrix()
            self.assertEqual(h_mpo_full.shape, (81, 81))
            self.assertLess(float(np.max(np.abs(h_mpo_full - h_mpo_full.conj().T))), 1.0e-14)

            # Project full 3^4 MPO matrix onto site-ordered Gutzwiller `(nu, nd)` basis (`0->0, up->1, dn->2`)
            ops = m._build_sector_operator_py(nu, nd)
            ne = nu + nd
            basis_3n_idx = []
            for oi in range(ops["d_occ"]):
                m_occ = int(ops["occ_masks"][oi])
                occ_sites = [s for s in range(4) if (m_occ >> s) & 1]
                for si in range(ops["d_spin"]):
                    s_mask = int(ops["spin_masks"][si])
                    digits = [0, 0, 0, 0]
                    for slot, site in enumerate(occ_sites):
                        digits[site] = 1 if ((s_mask >> slot) & 1) else 2
                    idx_3 = ((digits[0] * 3 + digits[1]) * 3 + digits[2]) * 3 + digits[3]
                    basis_3n_idx.append(idx_3)
            b_idx = np.asarray(basis_3n_idx, dtype=np.int64)
            h_mpo_sec = np.real(h_mpo_full[np.ix_(b_idx, b_idx)])

            dim = ops["dim"]
            h_comb = np.column_stack([ops["matvec"](np.eye(dim, dtype=np.float64)[:, k]) for k in range(dim)])
            self.assertLess(float(np.max(np.abs(h_mpo_sec - h_comb))), 1.0e-14)

    def test_undoped_heisenberg_limit_and_nagaoka_ferromagnet(self) -> None:
        # 1. At 0 holes (x = 0) and alpha_nn = 0, t-J reduces identically to the S = 1/2 Heisenberg model
        m_tj0 = eq.TJLatticeModel(
            lx=2,
            ly=2,
            n_layers=1,
            bc_x="open",
            bc_y="open",
            t=1.0,
            J=1.0,
            alpha_nn=0.0,
            include_three_site=True,
            n_holes=0,
        )
        r_tj0 = m_tj0.exact_sector_ed(compute_gap=True)
        # 4-site open Heisenberg square plaquette (4 bonds, J=1): exact ground energy is -2.0 (E/N = -0.5)
        self.assertAlmostEqual(float(r_tj0["energy"]), -2.0, places=11)
        # With alpha_nn = 1.0, -(1/4) J n_i n_j shifts each of the 4 bonds by -0.25 -> -3.0
        m_tj_shift = eq.TJLatticeModel(
            lx=2, ly=2, n_layers=1, bc_x="open", bc_y="open", t=1.0, J=1.0, alpha_nn=1.0, n_holes=0
        )
        self.assertAlmostEqual(float(m_tj_shift.exact_sector_ed()["energy"]), -3.0, places=11)

        # 2. Nagaoka ferromagnetism at J = 0 with 1 hole on a 3-site triangle:
        # With negative hopping t = -1.0 (hole-frustrated Nagaoka sign), the S = 1 ferromagnetic triplet
        # is the ground manifold (E_0(nu=2,nd=0) == E_0(nu=1,nd=1) == -2.0, with the lowest S = 0 singlet
        # E-doublet at E_1 = -1.0 -> intra_sector_gap == 1.0), whereas flipping to t = +1.0 stabilizes
        # a unique S = 0 singlet (E_0(nu=1,nd=1) = -2.0 < E_0(nu=2,nd=0) = -1.0)!
        tri_fm = eq.TJLatticeModel.from_custom_graph(
            3, [(0, 1, -1.0), (1, 2, -1.0), (0, 2, -1.0)], [(0, 1, 0.0), (1, 2, 0.0), (0, 2, 0.0)], n_up=2, n_down=0
        ).exact_sector_ed()
        tri_sz0_nag = eq.TJLatticeModel.from_custom_graph(
            3, [(0, 1, -1.0), (1, 2, -1.0), (0, 2, -1.0)], [(0, 1, 0.0), (1, 2, 0.0), (0, 2, 0.0)], n_up=1, n_down=1
        ).exact_sector_ed(compute_gap=True)
        self.assertAlmostEqual(float(tri_fm["energy"]), -2.0, places=12)
        self.assertAlmostEqual(float(tri_sz0_nag["energy"]), -2.0, places=12)
        self.assertAlmostEqual(float(tri_sz0_nag["intra_sector_gap"]), 1.0, places=11)

        tri_pos_fm = eq.TJLatticeModel.from_custom_graph(
            3, [(0, 1, +1.0), (1, 2, +1.0), (0, 2, +1.0)], [(0, 1, 0.0), (1, 2, 0.0), (0, 2, 0.0)], n_up=2, n_down=0
        ).exact_sector_ed()
        tri_pos_s0 = eq.TJLatticeModel.from_custom_graph(
            3, [(0, 1, +1.0), (1, 2, +1.0), (0, 2, +1.0)], [(0, 1, 0.0), (1, 2, 0.0), (0, 2, 0.0)], n_up=1, n_down=1
        ).exact_sector_ed()
        self.assertLess(float(tri_pos_s0["energy"]), float(tri_pos_fm["energy"]) - 0.99)

    def test_bilayer_spm_pairing_pair_binding_and_trilayer_self_doping(self) -> None:
        # 1. Doped 2x2x2 bilayer t-J + 3-site term: Python ED vs DMRG & negative interband s_+- pairing
        bl = eq.TJLatticeModel(
            lx=2,
            ly=2,
            n_layers=2,
            bc_x="open",
            bc_y="open",
            t=1.0,
            t_perp=0.8,
            J=0.4,
            J_perp=1.2,
            include_three_site=True,
            U_parent=10.0,
            n_up=3,
            n_down=3,
        )
        r_py = bl.exact_sector_ed(compute_gap=True, compute_spin_gap=True, compute_pairing=True, use_cpp=False)
        r_dm = bl.run_dmrg(chi_max=81, n_sweeps=6, n_trials=1, compute_variance=True, compute_pairing=True, use_cpp=False)
        self.assertAlmostEqual(float(r_py["energy"]), float(r_dm["energy"]), places=9)
        self.assertAlmostEqual(float(r_py["pair_interband_BA_conn"]), float(r_dm["pair_interband_BA_conn"]), places=7)
        self.assertLess(float(r_py["pair_interband_BA_conn"]), -1.0e-2)
        self.assertEqual(float(r_py["double_occupancy_mean"]), 0.0)
        self.assertEqual(float(r_dm["double_occupancy_mean"]), 0.0)

        # 2. 2-hole pair-binding energy: strong interlayer J_perp binds two holes into a vertical rung singlet
        bl_bind = eq.TJLatticeModel(
            lx=2, ly=2, n_layers=2, t=1.0, t_perp=0.4, J=0.3, J_perp=2.2, n_holes=2
        )
        pb = eq.compute_tj_pair_binding(bl_bind, solver="ed")
        self.assertTrue(pb["is_bound_pair"])
        self.assertLess(float(pb["pair_binding_energy"]), -0.20)

        # 3. Doped 2x2x3 trilayer outer/inner self-doping and mirror symmetry
        tl = eq.TJLatticeModel(
            lx=2,
            ly=2,
            n_layers=3,
            t=1.0,
            t_perp=0.7,
            J=0.4,
            J_perp=0.5,
            delta_eps_inner=0.65,
            n_holes=2,
        )
        r_tl = tl.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=False)
        ld = r_tl["layer_densities"]
        self.assertEqual(len(ld), 3)
        self.assertLess(abs(float(ld[0]) - float(ld[2])), 1.0e-11)
        # Positive inner-plane potential delta_eps_inner > 0 pushes holes into the inner plane (n_IP < n_OP)
        self.assertLess(float(r_tl["inner_layer_density"]), float(r_tl["outer_layer_density"]) - 0.03)

    def test_schrieffer_wolff_hubbard_to_tj_3site_vs_2site_convergence(self) -> None:
        u_seq = (16.0, 32.0, 64.0)
        c_3s = EffectiveModel.hubbard_to_tj(
            lx=2,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=0.8,
            J_perp_bare=0.4,
            include_three_site=True,
            n_holes=2,
            U_operating=64.0,
            U_sequence=u_seq,
        ).certify_limit()
        c_2s = EffectiveModel.hubbard_to_tj(
            lx=2,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=0.8,
            J_perp_bare=0.4,
            include_three_site=False,
            n_holes=2,
            U_operating=64.0,
            U_sequence=u_seq,
        ).certify_limit()
        self.assertTrue(c_3s.passed_asymptotic_convergence)
        self.assertEqual(c_3s.theoretical_error_order, 2)
        self.assertEqual(c_2s.theoretical_error_order, 1)
        self.assertGreater(c_3s.empirical_energy_exponent, 1.90)
        self.assertLess(c_2s.empirical_energy_exponent, 1.25)
        self.assertLess(
            c_3s.operating_point.energy_abs_error,
            0.15 * c_2s.operating_point.energy_abs_error,
        )

    def test_mott_2x_spectral_weight_transfer_and_finite_t_thermodynamics(self) -> None:
        # 1. Eskes-Meinders-Sawatzky Mott spectral-weight transfer on 6-site ring (x = 1/3)
        ring = eq.TJLatticeModel(
            lx=6, ly=1, n_layers=1, bc_x="periodic", t=1.0, J=0.4, include_three_site=True, n_up=2, n_down=2
        )
        qs = [[2.0 * math.pi * k / 6.0] for k in range(6)]
        ws = np.linspace(-6.0, 6.0, 81)
        sp_res = eq.compute_tj_dynamical_response(ring, qs, ws, channel="single_particle", eta_broadening_meV=0.12)
        self.assertAlmostEqual(float(sp_res["mean_removal_weight_per_site"]), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(float(sp_res["mean_addition_weight_per_site"]), 2.0 / 3.0, places=12)

        sz_res = eq.compute_tj_dynamical_response(ring, [[math.pi]], np.linspace(0.0, 4.0, 41), channel="spin_z")
        ch_res = eq.compute_tj_dynamical_response(ring, [[math.pi]], np.linspace(0.0, 6.0, 41), channel="charge")
        self.assertTrue(np.all(sz_res["sqw"] >= -1.0e-14))
        self.assertTrue(np.all(ch_res["nqw"] >= -1.0e-14))
        self.assertGreater(float(sz_res["static_structure_factor"][0]), 0.05)

        # 2. Finite-T canonical_n Exact Gibbs vs cTPQ, and grand_canonical Exact Gibbs vs Purification
        th_m = eq.TJLatticeModel(lx=4, ly=1, n_layers=1, bc_x="open", t=1.0, J=0.5, include_three_site=True, n_up=1, n_down=1)
        t_grid = [15.0, 40.0]
        g_can = eq.run_tj_thermodynamics(th_m, t_grid, method="exact_gibbs", ensemble="canonical_n")
        tpq_can = eq.run_tj_thermodynamics(th_m, t_grid, method="ctpq", ensemble="canonical_n", n_samples=24, seed=19)
        self.assertLess(
            float(np.max(np.abs(g_can.internal_energy_per_site_meV - tpq_can.internal_energy_per_site_meV))),
            0.06,
        )
        self.assertGreater(float(g_can.chi_spin_zz_emu_per_mol[0]), 0.0)

        g_gc = eq.run_tj_thermodynamics(th_m, t_grid, method="exact_gibbs", ensemble="grand_canonical")
        pur_gc = eq.run_purification_thermodynamics(th_m, t_grid, chi_max=20, compute_susceptibility=True)
        self.assertLess(
            float(np.max(np.abs(g_gc.internal_energy_per_site_meV - pur_gc.internal_energy_per_site_meV))),
            1.0e-3,
        )

    def test_lab_integration_and_guardrail_refusals(self) -> None:
        sp = eq.SpinModelSpec(
            family="bilayer_tj",
            l1=2,
            l2=2,
            t=1.0,
            t_perp=0.8,
            J=0.4,
            J_perp=0.6,
            include_three_site=True,
            U_parent=10.0,
            n_holes=2,
        )
        ana = eq.analyze_model(sp)
        self.assertEqual(ana["hamiltonian_summary"]["local_hilbert_dim"], 3)
        self.assertEqual(ana["hamiltonian_summary"]["canonical_sector_dim"], 560)
        self.assertTrue(ana["solver_eligibility"]["ed"]["eligible"])
        self.assertTrue(ana["solver_eligibility"]["mps"]["eligible"])
        self.assertFalse(ana["solver_eligibility"]["camps"]["eligible"])

        est = eq.estimate_resources(sp, solver="ed")
        self.assertTrue(est["eligible"])

        r_ed = eq.run_experiment(sp, solver="ed")
        r_mps = eq.run_experiment(sp, solver="mps", chi_max=81, n_sweeps=6, n_trials=1)
        self.assertAlmostEqual(
            float(r_ed["observables"]["energy_per_site"]),
            float(r_mps["observables"]["energy_per_site"]),
            places=8,
        )

        # Guardrail refusals: inapplicable solvers and no-double-occupancy violation n_elec > n_sites
        for bad_solver in ("camps", "majorana_qmc", "free_majorana", "stabilizer", "lswt"):
            with self.assertRaises(eq.SolverRefusalError):
                eq.run_experiment(sp, solver=bad_solver)

        with self.assertRaises(eq.SolverRefusalError):
            eq.TJLatticeModel(lx=4, ly=1, n_layers=1, n_elec=5)

        sp_hx = eq.SpinModelSpec(family="tj_1d", n_sites=4, t=1.0, J=0.4, B_cubic=(0.3, 0.0, 0.0), n_holes=1)
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_experiment(sp_hx, solver="ed")


if __name__ == "__main__":
    unittest.main()
