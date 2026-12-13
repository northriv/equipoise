# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit and cross-method parity tests for `CrystalSpinGraph` and `FermionGraphModel`."""

from __future__ import annotations

import json
import unittest

import numpy as np

import equipoise as eq


class TestLatticeGraphGeneralization(unittest.TestCase):
    def test_rcm_bandwidth_reduction_and_spectrum_invariance(self) -> None:
        g_raw = eq.CrystalSpinGraph.breathing_kagome_2d(
            3, 3, J_up=1.0, J_down=0.7, optimize_1d_ordering=False
        )
        g_rcm = eq.CrystalSpinGraph.breathing_kagome_2d(
            3, 3, J_up=1.0, J_down=0.7, optimize_1d_ordering=True
        )
        self.assertLess(
            g_rcm.bandwidth_stats["max_span_after"],
            g_raw.bandwidth_stats["max_span_before"],
        )
        self.assertEqual(int(g_rcm.bandwidth_stats["max_span_after"]), 12)

        # Full non-U(1) anisotropic 2x3 graph: exact spectrum must be strictly invariant under RCM permutation
        j_aniso = np.array([[1.1, 0.25, 0.1], [-0.15, 0.85, 0.05], [0.1, 0.05, 1.3]], dtype=np.float64)
        bonds = []
        for x in range(3):
            for y in range(2):
                u = x + 3 * y
                v1 = ((x + 1) % 3) + 3 * y
                v2 = x + 3 * ((y + 1) % 2)
                bonds.append((u, v1, j_aniso))
                bonds.append((u, v2, 0.7 * j_aniso.T))
        g0 = eq.CrystalSpinGraph(6, bonds, B_field=(0.2, -0.1, 0.35), optimize_1d_ordering=False)
        g1 = eq.CrystalSpinGraph(6, bonds, B_field=(0.2, -0.1, 0.35), optimize_1d_ordering=True)
        r0 = eq.run_experiment(g0.to_spec(), solver="ed", compute_gap=True)
        r1 = eq.run_experiment(g1.to_spec(), solver="ed", compute_gap=True)
        self.assertAlmostEqual(r0["observables"]["energy"], r1["observables"]["energy"], places=12)
        self.assertAlmostEqual(r0["observables"]["gap"], r1["observables"]["gap"], places=12)

    def test_crystal_spin_graph_zero_overhead_parity_with_kagome_2d(self) -> None:
        sp_ref = eq.SpinModelSpec(family="kagome_2d", l1=3, l2=2, boundary="torus", J=1.0, Jz=1.15, Dm=(0.0, 0.0, 0.0))
        g_gen = eq.CrystalSpinGraph.from_unit_cell(
            [[1.0, 0.0], [0.5, 0.5 * np.sqrt(3.0)]],
            [[0.0, 0.0], [0.5, 0.0], [0.25, 0.25 * np.sqrt(3.0)]],
            [
                (0, 1, (0, 0), {"J": 1.0, "Jz": 1.15}),
                (1, 2, (0, 0), {"J": 1.0, "Jz": 1.15}),
                (2, 0, (0, 0), {"J": 1.0, "Jz": 1.15}),
                (1, 0, (1, 0), {"J": 1.0, "Jz": 1.15}),
                (2, 0, (0, 1), {"J": 1.0, "Jz": 1.15}),
                (2, 1, (-1, 1), {"J": 1.0, "Jz": 1.15}),
            ],
            shape=(3, 2),
            bc=("periodic", "periodic"),
            optimize_1d_ordering=True,
        )
        p_ref = eq.solve_magnetization_plateaus(sp_ref)
        p_gen = eq.solve_magnetization_plateaus(g_gen.to_spec())
        self.assertEqual(len(p_ref.sectors), len(p_gen.sectors))
        for s_r, s_g in zip(p_ref.sectors, p_gen.sectors):
            self.assertEqual(s_r["dim"], s_g["dim"])
            self.assertAlmostEqual(s_r["energy_zero_field"], s_g["energy_zero_field"], places=11)
        self.assertAlmostEqual(p_ref.saturation_field_h, p_gen.saturation_field_h, places=11)

    def test_maple_leaf_2d_z5_archimedian_and_dimer_singlet_limit(self) -> None:
        # Full z=5 Archimedian (3^4.6) Maple-Leaf geometry check on 2x2 periodic supercell (24 sites):
        # all minimum-image bond lengths == 1.0, uniform degree 5, and 8 triangles per 6-site unit cell!
        s3 = float(np.sqrt(3.0))
        a_super = np.array([[5.0, s3], [1.0, 3.0 * s3]], dtype=np.float64)
        a_inv = np.linalg.inv(a_super)
        g_ml24 = eq.CrystalSpinGraph.maple_leaf_2d(
            2, 2, J_dimer=1.4, J_tri=1.0, J_hex=1.0, bc_x="periodic", bc_y="periodic", optimize_1d_ordering=False
        )
        deg = np.zeros(g_ml24.num_sites, dtype=int)
        adj = {i: set() for i in range(g_ml24.num_sites)}
        for u, v, _, _ in g_ml24.bonds:
            deg[u] += 1
            deg[v] += 1
            adj[u].add(v)
            adj[v].add(u)
            dr = g_ml24.site_positions[v, :2] - g_ml24.site_positions[u, :2]
            frac = dr @ a_inv
            frac -= np.round(frac)
            self.assertAlmostEqual(float(np.linalg.norm(frac @ a_super)), 1.0, places=12)
        self.assertEqual(set(deg.tolist()), {5})
        n_tris = sum(
            1 for u in range(g_ml24.num_sites) for v in adj[u] if v > u for w in (adj[u] & adj[v]) if w > v
        )
        self.assertEqual(n_tris, 8 * 4)

        # Ghosh-Siddharthan-Shastry exact dimer theorem (PRB 106, L180403): even at non-zero J_tri == J_hex == 1.0,
        # for J_dimer = 2.5 >= 2.0 the exact ground state is the product of dimer singlets E0/N = -(3/8) J_dimer!
        g_gss = eq.CrystalSpinGraph.maple_leaf_2d(
            2, 1, J_dimer=2.5, J_tri=1.0, J_hex=1.0, bc_x="periodic", bc_y="periodic"
        )
        r_gss = eq.run_experiment(g_gss.to_spec(), solver="ed")
        self.assertAlmostEqual(r_gss["observables"]["energy_per_spin"], -0.375 * 2.5, places=11)

        # 1x1 periodic Maple-Leaf (N=6, K_6 with 3 J_dimer + 6 J_tri + 6 J_hex, zero multi-edges): ED vs CAMPS
        g_ml6 = eq.CrystalSpinGraph.maple_leaf_2d(
            1, 1, J_dimer=1.5, J_tri=1.0, J_hex=0.8, bc_x="periodic", bc_y="periodic"
        )
        self.assertFalse(g_ml6.has_periodic_wrap_multiedges)
        self.assertEqual(len(g_ml6.bonds), 15)
        r_ed = eq.run_experiment(g_ml6.to_spec(), solver="ed")
        r_ca = eq.run_experiment(g_ml6.to_spec(), solver="camps", chi_max=16, n_sweeps=8, seed=11)
        self.assertAlmostEqual(r_ed["observables"]["energy"], r_ca["observables"]["energy"], places=6)

    def test_custom_spin_lattice_across_plateaus_nmr_thermo_dynamics_cmc_lswt(self) -> None:
        g_sq = eq.CrystalSpinGraph.square_j1_j2(2, 3, J1=1.0, J2=0.45, Dm_z=0.15, optimize_1d_ordering=True)
        sp_sq = eq.SpinModelSpec.from_dict(json.loads(json.dumps(g_sq.to_spec().to_dict())))

        # 1. Plateaus & NMR
        plat = eq.solve_magnetization_plateaus(sp_sq, temperatures_K=[2.0, 8.0])
        self.assertGreater(plat.saturation_field_h, 0.0)
        nmr = eq.simulate_plateau_nmr_spectrum(sp_sq, target_m_over_msat=(1, 3), isotope="63Cu", b_ext_T=10.0)
        self.assertGreaterEqual(int(nmr["num_distinct_nmr_sites"]), 1)

        # 2. 4-way finite-T & real-time dynamical cross-checks on open 2x2 J1-J2 + Dz square graph
        g_sq4 = eq.CrystalSpinGraph.square_j1_j2(
            2, 2, J1=1.0, J2=0.45, Dm_z=0.15, bc_x="open", bc_y="open", optimize_1d_ordering=True
        )
        sp_sq4 = eq.SpinModelSpec.from_dict(json.loads(json.dumps(g_sq4.to_spec().to_dict())))
        th_cmp = eq.compare_finite_t_solvers(
            sp_sq4,
            [4.0, 15.0],
            solvers=("exact_full", "sector_exact", "purification", "ftlm"),
            chi_max=20,
            ftlm_samples=20,
            seed=19,
        )
        self.assertTrue(th_cmp.all_consistent)
        self.assertLess(th_cmp.runs["sector_exact"]["max_abs_energy_diff_meV"], 1.0e-12)

        # 3. Finite-T dynamical S(q, w; T) & Moriya NMR 1/T1 cross-check (Exact Lehmann vs Barthel TFD)
        dyn_cmp = eq.compare_dynamical_solvers(
            sp_sq4,
            temperatures_K=[10.0],
            chi_cool=20,
            chi_dyn=24,
            t_max_meV_inv=2.5,
            dt_meV_inv=0.125,
            eta_broadening_meV=0.45,
        )
        self.assertTrue(dyn_cmp.passed)

        # 4. Classical Parallel-Tempering MC & Colpa LSWT
        cmc = eq.run_classical_spin_mc(sp_sq, temperatures_K=[0.5, 4.0], n_therm=60, n_sweeps=60, seed=7)
        self.assertLess(float(cmc.internal_energy_per_site_meV[0]), float(cmc.internal_energy_per_site_meV[1]))

        g_fm = eq.CrystalSpinGraph.square_j1_j2(
            2, 2, J1=-1.0, J2=0.0, B_field=(0.0, 0.0, 1.75), optimize_1d_ordering=False
        )
        spec_lswt = eq.LinearSpinWaveModel.from_spec(g_fm.to_spec()).solve_spectrum([[0.0, 0.0, 0.0]])
        w0 = min(float(x) for x in spec_lswt["omegas_meV"][0])
        #Note: g_phys defaults to 2.0 when g_tensor == I and B_field is dimensionless in meV (h_eff = 1.75 meV)
        self.assertAlmostEqual(w0, 1.75, places=7)

    def test_breathing_pyrochlore_3d_isolated_and_coupled_tetrahedra(self) -> None:
        # J_B = 0 on 1x2x2 (16 sites = 4 decoupled S=1/2 A-tetrahedra): each tetrahedron has E0 = -(3/2) J_A
        g_iso = eq.CrystalSpinGraph.breathing_pyrochlore_3d(1, 2, 2, J_A=1.2, J_B=0.0)
        self.assertEqual(g_iso.num_sites, 16)
        r_iso = eq.run_experiment(g_iso.to_spec(), solver="ed")
        self.assertAlmostEqual(r_iso["observables"]["energy"], 4.0 * (-1.5 * 1.2), places=10)

        g_cpl = eq.CrystalSpinGraph.breathing_pyrochlore_3d(1, 2, 2, J_A=1.0, J_B=0.4)
        r_cpl = eq.run_experiment(g_cpl.to_spec(), solver="ed")
        self.assertLess(r_cpl["observables"]["energy"], -6.0)

    def test_fermion_graph_model_12digit_parity_with_multilayer_hubbard(self) -> None:
        ml = eq.MultilayerHubbardModel(
            lx=2, ly=2, n_layers=2, t=1.0, t_perp=0.65, U=6.0, V_perp=0.4, J_perp=0.35, n_up=3, n_down=3
        )
        r_ml = ml.exact_sector_ed(compute_gap=True)

        # Build the exact same 8-orbital bilayer graph in FermionGraphModel
        hops = []
        dens = []
        exch = []
        for layer in range(2):
            off = 4 * layer
            for u_loc, v_loc in ((0, 1), (2, 3), (0, 2), (1, 3)):
                hops.append((off + u_loc, off + v_loc, 1.0))
        for site_xy in range(4):
            u, v = site_xy, 4 + site_xy
            hops.append((u, v, 0.65))
            dens.append((u, v, 0.4))
            exch.append((u, v, 0.35))

        fg = eq.FermionGraphModel(
            8,
            hops,
            U=6.0,
            density_bonds=dens,
            exchange_bonds=exch,
            n_up=3,
            n_down=3,
            optimize_1d_ordering=True,
        )
        r_fg = fg.exact_sector_ed(compute_gap=True)
        self.assertAlmostEqual(r_ml["energy"], r_fg["energy"], places=11)
        self.assertAlmostEqual(
            float(np.mean(r_ml["site_double_occupancy"])),
            float(r_fg["double_occupancy_mean"]),
            places=11,
        )
        self.assertAlmostEqual(r_ml["total_spin_s2"], r_fg["total_spin_s2"], places=10)
        self.assertAlmostEqual(r_ml["spin_gap"], r_fg["spin_gap"], places=10)

    def test_two_orbital_kanamori_camps_mps_and_matsubara_greens(self) -> None:
        fg = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=2,
            t_a=1.0,
            t_b=0.6,
            t_ab=0.3,
            U_a=4.0,
            U_b=3.5,
            U_interorb=2.0,
            J_hund=-0.7,
            delta_cf=0.25,
            n_up=2,
            n_down=2,
        )
        sp_fg = eq.SpinModelSpec.from_dict(json.loads(json.dumps(fg.to_spec().to_dict())))
        r_ed = eq.run_experiment(sp_fg, solver="ed", compute_gap=True)
        r_ca = eq.run_experiment(sp_fg, solver="camps", chi_max=32, n_sweeps=8, seed=7)
        r_mp = eq.run_experiment(sp_fg, solver="mps", chi_max=32, n_sweeps=8, seed=7)

        self.assertAlmostEqual(r_ed["observables"]["energy"], r_ca["observables"]["energy"], places=6)
        self.assertAlmostEqual(r_ed["observables"]["energy"], r_mp["observables"]["energy"], places=6)
        self.assertAlmostEqual(r_ca["observables"]["fermion_parity"], 1.0, places=6)

        # Finite-T Matsubara Green's function via SectorDecomposition
        decomp = eq.SectorDecomposition.from_spec(sp_fg)
        gf = eq.SectorResolvedThermalSolver(decomp).solve_fermionic_greens(
            [15.0], orbitals=(0, 1), spin="up", n_matsubara=16
        )
        self.assertTrue(gf.is_exact)
        self.assertLess(float(np.imag(gf.greens_matsubara[0, 0, 0, 0])), 0.0)
        self.assertLess(gf.pole_sum_rule_max_abs_error, 1.0e-12)
        self.assertLess(gf.kms_tau_boundary_max_abs_error, 1.0e-12)

        # Triangular & Kagome Hubbard crystal builders
        fg_tri = eq.FermionGraphModel.triangular_hubbard(2, 2, t=1.0, U=4.0, bc_x="open", bc_y="open")
        r_tri = eq.run_experiment(fg_tri.to_spec(), solver="ed")
        self.assertLess(r_tri["observables"]["energy_variance"], 1.0e-20)

        fg_kag = eq.FermionGraphModel.kagome_hubbard(1, 2, t=1.0, U=4.0, n_up=3, n_down=3, bc_x="open", bc_y="open")
        r_kag = eq.run_experiment(fg_kag.to_spec(), solver="ed")
        self.assertLess(r_kag["observables"]["energy_variance"], 1.0e-20)

        # Full rotationally-invariant Kanamori (with pair-hopping J_H) 1-site & 2-cell checks
        fg_kan1 = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=1, t_a=0.0, t_b=0.0, t_ab=0.0, U_a=5.0, U_b=5.0, U_interorb=None, kanamori_J_H=0.6, delta_cf=0.0, n_up=1, n_down=1
        )
        ew_kan1, _, _, _ = fg_kan1._solve_sector_lanczos(1, 1, k_states=4)
        np.testing.assert_allclose(ew_kan1, [3.2, 4.4, 4.4, 5.6], atol=1.0e-12)

        fg_kan2 = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=2, t_a=1.0, t_b=0.5, t_ab=0.25, U_a=4.5, U_b=4.5, U_interorb=None, kanamori_J_H=0.5, delta_cf=0.2, n_up=2, n_down=2
        )
        sp_kan2 = eq.SpinModelSpec.from_dict(json.loads(json.dumps(fg_kan2.to_spec().to_dict())))
        r_k2_ed = eq.run_experiment(sp_kan2, solver="ed")
        r_k2_ca = eq.run_experiment(sp_kan2, solver="camps", chi_max=32, n_sweeps=8, seed=5)
        self.assertAlmostEqual(r_k2_ed["observables"]["energy"], r_k2_ca["observables"]["energy"], places=6)

    def test_from_wannier_cluster_bridge_and_graph_parameter_scans(self) -> None:
        from equipoise import fluctuation_pairing as fp

        # Multilayer Hubbard + J_perp + V_perp compiled via WannierTightBinding + InteractionKernel must match MultilayerHubbardModel
        mm = eq.MultilayerHubbardModel(lx=2, ly=2, n_layers=2, bc_x="open", bc_y="open", t=1.0, t_perp=1.2, U=5.0, J_perp=0.4, V_perp=0.25, n_up=3, n_down=3)
        wtb_m = fp.multilayer_hubbard_wannier(mm)
        kern_m = fp.with_intersite_terms(
            fp.hubbard_kernel([0, 1], 5.0),
            density_bonds=[(0, 1, (0, 0), 0.25)],
            exchange_bonds=[(0, 1, (0, 0), 0.4)],
            exchange_origin="independent_exchange",
        )
        fg_m = eq.FermionGraphModel.from_wannier_cluster(wtb_m, kern_m, shape=(2, 2), bc=("open", "open"), density=1.5)
        ed_mm = mm.exact_sector_ed(compute_gap=False)
        ed_fg = fg_m.exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(ed_fg["energy"], ed_mm["energy"], places=10)

        # Kanamori 2-orbital Wannier cluster must match two_orbital_chain_or_ladder(kanamori_J_H=...)
        blocks = {
            (0, 0, 0): [[0.0, 0.0], [0.0, 0.3]],
            (1, 0, 0): [[-1.0, -0.15], [-0.15, -0.25]],
            (-1, 0, 0): [[-1.0, -0.15], [-0.15, -0.25]],
        }
        r_keys = sorted(blocks)
        wtb_k = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(r_keys, dtype=np.int64),
            ndegen=np.ones(len(r_keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in r_keys], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )
        kern_k = fp.kanamori_kernel([0, 0], 6.0, 0.5)
        fg_wk = eq.FermionGraphModel.from_wannier_cluster(wtb_k, kern_k, shape=(2,), bc="open", density=2.0, optimize_1d_ordering=False)
        fg_ref = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=2, t_a=1.0, t_b=0.25, t_ab=0.15, U_a=6.0, U_b=6.0, U_interorb=None, kanamori_J_H=0.5, delta_cf=0.3, n_up=2, n_down=2, bc="open"
        )
        self.assertAlmostEqual(fg_wk.exact_sector_ed(compute_gap=False)["energy"], fg_ref.exact_sector_ed(compute_gap=False)["energy"], places=10)

        sc = eq.FermionGraphModel.scan_parameter_stm(
            lambda u_val: eq.FermionGraphModel.from_wannier_cluster(wtb_k, fp.kanamori_kernel([0, 0], u_val, 0.3), shape=(2,), bc="open", density=2.0),
            "U",
            [2.0, 4.0],
            chi_max=24,
            n_sweeps=6,
            n_trials=2,
        )
        self.assertEqual(len(sc["results"]), 2)
        self.assertTrue(np.all(np.isfinite(sc["energies"])))

        # Passing a 1D shape to a 2D Wannier Hamiltonian must refuse rather than drop transverse R_y hoppings
        with self.assertRaises(ValueError):
            eq.FermionGraphModel.from_wannier_cluster(wtb_m, kern_m, shape=(2,), bc="open", density=1.5)

        # Non-Kanamori correlated-hopping 4-index terms must refuse rather than silently drop
        bad_u4 = eq.build_kanamori_four_index_tensor(2, 4.0, 0.5)
        bad_u4[0, 0, 0, 1] = bad_u4[0, 0, 1, 0] = bad_u4[0, 1, 0, 0] = bad_u4[1, 0, 0, 0] = 0.3
        bad_kern = fp.local_interaction_kernel([0, 0], {0: bad_u4})
        with self.assertRaises(ValueError):
            eq.FermionGraphModel.from_wannier_cluster(wtb_k, bad_kern, shape=(2,), bc="open", density=2.0)

        # Site-dependent U_onsite must refuse scalar with_param("U", ...) override
        fg_site_u = eq.FermionGraphModel(2, [(0, 1, 1.0)], U=[6.0, 1.5], n_up=1, n_down=1)
        with self.assertRaises(ValueError):
            fg_site_u.to_spec().with_param("U", 4.0)


if __name__ == "__main__":
    unittest.main()
