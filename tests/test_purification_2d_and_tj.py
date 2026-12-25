# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit, cross-verification, 0-ULP determinism, and N = 24--27 scaling tests for B2:
  1. FSA-preserving internal MPO compression (`LocalOperatorMPO.compress_fsa_internal`)
  2. Automatic 2D Reverse Cuthill-McKee (`optimize_1d_ordering="auto"`) & C++20 sparse-MPO
     imaginary-time `tdvp1` / `hybrid_tdvp` purification on frustrated 2D spin graphs
  3. Canonical-`N_e` & grand-canonical `d = 3` `t-J` / multilayer `t-J` TFD purification
     (`build_canonical_tj_tfd_super_mps`, `run_tj_thermodynamics(..., method="purification")`),
     including 4-point Wick-subtracted superconducting pairing and `U(1)_{Sz}`-breaking `hx != 0`.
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
from equipoise.purification import (
    _extract_purification_hamiltonian,
    _init_tfd_super_mps,
    _w1_complex_2nd_order_sweep,
)
from equipoise.verification import assert_falsifiable, within, worst

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]
except Exception:
    _cpp = None


class TestPurification2DRcmAndTJ(unittest.TestCase):
    def test_fsa_mpo_compression_exactness_and_zaletel_w1_invariance(self) -> None:
        # 1. 2D Kagome 3x2 (N = 18) and Bernu-12 Triangular XXZ
        for sp in (
            eq.SpinModelSpec(family="kagome_2d", l1=3, l2=2, boundary="open", J=1.0),
            eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2),
            eq.SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", J=0.35, K=-1.0, Gamma=0.2, h111=0.15),
        ):
            ext_raw = _extract_purification_hamiltonian(sp, energy_scale_meV=1.0, optimize_1d_ordering=False, compress_mpo=False)
            ext_cmp = _extract_purification_hamiltonian(sp, energy_scale_meV=1.0, optimize_1d_ordering=False, compress_mpo=True)
            self.assertLess(ext_cmp.mpo_bond_dim_compressed, ext_raw.mpo_bond_dim_raw)
            self.assertLessEqual(ext_cmp.mpo_bond_dim_compressed, int(0.65 * ext_raw.mpo_bond_dim_raw))

            rng = np.random.default_rng(1234)
            n = ext_raw.num_sites
            d = ext_raw.local_space.dim
            mps = []
            for k in range(n):
                cl = 1 if k == 0 else 5
                cr = 1 if k == n - 1 else 5
                tk = rng.standard_normal((cl, d, cr)) + 1.0j * rng.standard_normal((cl, d, cr))
                mps.append(tk / np.linalg.norm(tk))
            self.assertAlmostEqual(
                ext_raw.mpo_meV.expectation(mps),
                ext_cmp.mpo_meV.expectation(mps),
                places=11,
            )
            self.assertAlmostEqual(
                ext_raw.mpo_meV.expectation_squared(mps),
                ext_cmp.mpo_meV.expectation_squared(mps),
                places=10,
            )

            # Zaletel 2nd-order complex-step W^I evolution must match identically on compressed FSA MPO!
            tfd_a, _ = _init_tfd_super_mps(n, ext_raw.local_space)
            tfd_b = [t.copy() for t in tfd_a]
            dl_a, _, _ = _w1_complex_2nd_order_sweep(
                tfd_a,
                ext_raw.mpo_meV,
                dtau_total=0.04,
                chi_max=32,
                ancilla_gauge="none",
                u1_anc_sectors=None,
                n_disentangle_iters=0,
                chi_zip_override=512,
            )
            dl_b, _, _ = _w1_complex_2nd_order_sweep(
                tfd_b,
                ext_cmp.mpo_meV,
                dtau_total=0.04,
                chi_max=32,
                ancilla_gauge="none",
                u1_anc_sectors=None,
                n_disentangle_iters=0,
                chi_zip_override=512,
            )
            self.assertAlmostEqual(dl_a, dl_b, places=10)

        # 2. Bilayer d = 3 t-J (+ 3-site correlated hopping) MPO compression (>= 2.5x reduction!)
        m_bl = eq.TJLatticeModel(
            lx=3, ly=2, n_layers=2, t=1.0, t_perp=0.7, J=0.4, J_perp=0.5, include_three_site=True, U_parent=10.0, n_holes=2
        )
        mpo_raw = m_bl.build_mpo(penalty_weight=0.0, real_dtype=False)
        mpo_cmp = mpo_raw.compress_fsa_internal()
        self.assertLessEqual(mpo_cmp.max_bond_dim, mpo_raw.max_bond_dim // 2)

    def test_2d_frustrated_spin_rcm_hybrid_tdvp_and_zero_ulp_determinism(self) -> None:
        # 2x4 frustrated Kitaev-Gamma-DM 2D graph with scrambled indices -> triggers RCM
        perm_scramble = [0, 4, 1, 5, 2, 6, 3, 7]
        j_a = np.array([[1.0, 0.0, 0.0], [0.0, 0.45, 0.2], [0.0, 0.2, 0.45]], dtype=np.float64)
        j_b = np.array([[0.75, 0.15, 0.0], [-0.15, 0.75, 0.0], [0.0, 0.0, 1.1]], dtype=np.float64)
        bonds = []
        for x in range(3):
            for y in range(2):
                bonds.append((perm_scramble[2 * x + y], perm_scramble[2 * (x + 1) + y], j_b))
                if y == 0:
                    bonds.append((perm_scramble[2 * x], perm_scramble[2 * (x + 1) + 1], j_a))
        for x in range(4):
            bonds.append((perm_scramble[2 * x], perm_scramble[2 * x + 1], j_a))
        sp = eq.CrystalSpinGraph(8, bonds, B_field=(0.2, -0.15, 0.3), optimize_1d_ordering=False).to_spec()

        temps = [7.0, 18.0, 45.0]
        ex = eq.run_ftlm_thermodynamics(sp, temps, method="exact_full", compute_susceptibility=True)
        pur_cpp = eq.run_purification_thermodynamics(
            sp,
            temps,
            chi_max=28,
            evolver="hybrid_tdvp",
            ancilla_gauge="hauschild_u4",
            optimize_1d_ordering="auto",
            compress_mpo=True,
            compute_susceptibility=True,
            use_cpp=True,
        )
        self.assertTrue(pur_cpp.used_rcm_ordering)
        self.assertLess(pur_cpp.mpo_bond_dim_compressed, pur_cpp.mpo_bond_dim_raw)
        self.assertLess(float(np.max(np.abs(ex.internal_energy_per_site_meV - pur_cpp.internal_energy_per_site_meV))), 4.0e-3)
        self.assertLess(float(np.max(np.abs(ex.entropy_J_per_mol_K - pur_cpp.entropy_J_per_mol_K))), 4.0e-2)
        self.assertLess(
            float(np.max(np.abs(ex.chi_kubo_tensor_emu_per_mol - pur_cpp.chi_kubo_tensor_emu_per_mol)))
            / float(np.max(np.abs(ex.chi_kubo_tensor_emu_per_mol))),
            2.5e-2,
        )

        # C++20 vs Python parity on hybrid_tdvp
        pur_py = eq.run_purification_thermodynamics(
            sp,
            [18.0],
            chi_max=16,
            evolver="hybrid_tdvp",
            ancilla_gauge="none",
            optimize_1d_ordering="auto",
            compute_susceptibility=False,
            use_cpp=False,
        )
        pur_c1 = eq.run_purification_thermodynamics(
            sp,
            [18.0],
            chi_max=16,
            evolver="hybrid_tdvp",
            ancilla_gauge="none",
            optimize_1d_ordering="auto",
            compute_susceptibility=False,
            use_cpp=True,
        )
        self.assertLess(abs(float(pur_py.internal_energy_per_site_meV[0] - pur_c1.internal_energy_per_site_meV[0])), 1.0e-9)

        # Strict 0-ULP thread-count invariance when C++20 extension is compiled
        if _cpp is not None and hasattr(_cpp, "set_max_threads"):
            prev_th = int(_cpp.get_max_threads()) if hasattr(_cpp, "get_max_threads") else 0
            try:
                _cpp.set_max_threads(1)
                r1 = eq.run_purification_thermodynamics(
                    sp, temps, chi_max=20, evolver="hybrid_tdvp", ancilla_gauge="hauschild_u4", compute_susceptibility=True, use_cpp=True
                )
                _cpp.set_max_threads(4)
                r4 = eq.run_purification_thermodynamics(
                    sp, temps, chi_max=20, evolver="hybrid_tdvp", ancilla_gauge="hauschild_u4", compute_susceptibility=True, use_cpp=True
                )
                np.testing.assert_array_equal(r1.internal_energy_per_site_meV, r4.internal_energy_per_site_meV)
                np.testing.assert_array_equal(r1.specific_heat_J_per_mol_K, r4.specific_heat_J_per_mol_K)
                np.testing.assert_array_equal(r1.chi_kubo_tensor_emu_per_mol, r4.chi_kubo_tensor_emu_per_mol)
            finally:
                _cpp.set_max_threads(prev_th)

    def test_canonical_and_grand_canonical_tj_purification_pairing_and_hx(self) -> None:
        # 1. Exact analytical canonical-N_e initial TFD super-MPS audit
        tfd_6_4, ln_z0 = eq.build_canonical_tj_tfd_super_mps(6, 4)
        self.assertAlmostEqual(ln_z0, math.log(math.comb(6, 4) * (2 ** 4)), places=13)
        self.assertEqual(max(t.shape[3] for t in tfd_6_4), 3)  # min(4, 2) + 1 == 3
        for tk in tfd_6_4:
            cl, _, _, cr = tk.shape
            m = tk.reshape(cl, 9 * cr)
            np.testing.assert_allclose(m @ m.conj().T, np.eye(cl), atol=1.0e-14)
        sp_tj = eq.local_tj_space()
        vals = eq.evaluate_super_product_strings_batch([tfd_6_4], list(range(6)), [[sp_tj.op("n")] for _ in range(6)])
        self.assertAlmostEqual(float(np.real(np.sum(vals[0]))), 4.0, places=13)

        # 2. Canonical-N_e doped 2x3 t-J (+ 3-site SW) ladder (RCM active: 2x3 -> 3x2, D: 90 -> 26): Exact Gibbs vs Purification
        m_lad = eq.TJLatticeModel(
            lx=2, ly=3, n_layers=1, bc_x="open", bc_y="open", t=1.0, J=0.5, include_three_site=True, U_parent=8.0, n_holes=2
        )
        t_grid = [9.0, 18.0, 32.0]
        g_ex = eq.run_tj_thermodynamics(m_lad, t_grid, method="exact_gibbs", ensemble="canonical_n")
        g_pur = eq.run_tj_thermodynamics(
            m_lad, t_grid, method="purification", ensemble="canonical_n", chi_max=72, evolver="hybrid_tdvp", optimize_1d_ordering="auto"
        )
        self.assertTrue(g_pur.used_rcm_ordering)
        self.assertLessEqual(g_pur.mpo_bond_dim_compressed or 99, 28)
        assert g_pur.electron_density_per_site is not None and g_pur.entropy_J_per_mol_K is not None and g_ex.entropy_J_per_mol_K is not None
        np.testing.assert_allclose(g_pur.electron_density_per_site, 4.0 / 6.0, atol=1.0e-10)
        np.testing.assert_allclose(g_pur.internal_energy_per_site_meV, g_ex.internal_energy_per_site_meV, atol=6.5e-3)
        np.testing.assert_allclose(g_pur.entropy_J_per_mol_K, g_ex.entropy_J_per_mol_K, atol=5.0e-2)
        # analytic: exact canonical-N_e Gibbs 4-point connected pairing (2.27e-3 perp signal at 9 K; zeroing perp fails)
        np.testing.assert_allclose(g_pur.pair_intralayer_parallel_conn, g_ex.pair_intralayer_parallel_conn, atol=1.2e-3)
        np.testing.assert_allclose(g_pur.pair_intralayer_perp_conn, g_ex.pair_intralayer_perp_conn, atol=1.2e-3)
        np.testing.assert_allclose(g_pur.chi_spin_zz_emu_per_mol, g_ex.chi_spin_zz_emu_per_mol, rtol=3.0e-2, atol=1.0e-3)

        # 3. Bilayer t-t_perp-J-J_perp (`2x1x2`, N=4, N_e=2, exact Schmidt rank 42) interlayer rung pairing + C++ vs Python
        m_bi = eq.TJLatticeModel(lx=2, ly=1, n_layers=2, t=1.0, t_perp=0.8, J=0.4, J_perp=0.9, n_holes=2)
        bi_ex = eq.run_tj_thermodynamics(m_bi, [6.0, 18.0], method="exact_gibbs", ensemble="canonical_n")
        bi_cpp = eq.run_tj_thermodynamics(m_bi, [6.0, 18.0], method="purification", ensemble="canonical_n", chi_max=48, use_cpp=True)
        bi_py = eq.run_tj_thermodynamics(m_bi, [6.0, 18.0], method="purification", ensemble="canonical_n", chi_max=48, use_cpp=False)
        np.testing.assert_allclose(bi_cpp.pair_interlayer_rung_conn, bi_ex.pair_interlayer_rung_conn, atol=1.0e-4)
        np.testing.assert_allclose(bi_py.pair_interlayer_rung_conn, bi_cpp.pair_interlayer_rung_conn, atol=1.0e-4)
        self.assertGreater(float(bi_cpp.pair_interlayer_rung_conn[0]), 0.05)

        # 4. Broken U(1)_{Sz} transverse field hx != 0: exact_gibbs refuses, purification succeeds & conserves N_e!
        m_hx = eq.TJLatticeModel(lx=4, ly=1, n_layers=1, t=1.0, J=0.45, hx=0.35, n_holes=2)
        with self.assertRaises(eq.SolverRefusalError):
            eq.run_tj_thermodynamics(m_hx, [10.0], method="exact_gibbs", ensemble="canonical_n")
        res_hx = eq.run_tj_thermodynamics(m_hx, [8.0, 20.0], method="auto", ensemble="canonical_n", chi_max=28)
        self.assertEqual(res_hx.method, "purification")
        assert res_hx.electron_density_per_site is not None
        np.testing.assert_allclose(res_hx.electron_density_per_site, 0.5, atol=1.0e-10)
        self.assertTrue(np.all(res_hx.chi_spin_zz_emu_per_mol > 0.0))

    @unittest.skipUnless(_cpp is not None and hasattr(_cpp, "set_mpo_dense_fill_threshold"), "needs the C++ extension")
    def test_dense_gemm_and_entry_loop_mpo_contractions_agree(self) -> None:
        # The C++ cooling contracts an MPO site with GEMMs once its fill fraction reaches
        # get_mpo_dense_fill_threshold() and with per-entry row updates below it: two separate codings of
        # the same contractions (H_eff, environments, W^I zip-up, <H^2>). The 2x2 t-J plaquette with
        # three-site terms has a compressed MPO of D = 26 whose inner sites are 45 % and 61 % filled; it is
        # run on each path with the threshold forced to 0 and to 2.
        m_tj = eq.TJLatticeModel(
            lx=2, ly=2, n_layers=1, bc_x="open", bc_y="open", t=1.0, J=0.45, include_three_site=True, U_parent=9.0, n_holes=1
        )
        temps = [10.0, 22.0]

        def run(threshold: float, model: eq.TJLatticeModel = m_tj, threads: int = 0) -> eq.TJThermodynamicsResult:
            prev = float(_cpp.get_mpo_dense_fill_threshold())
            prev_th = int(_cpp.get_max_threads()) if hasattr(_cpp, "get_max_threads") else 0
            try:
                _cpp.set_mpo_dense_fill_threshold(threshold)
                _cpp.set_max_threads(threads)
                return eq.run_tj_thermodynamics(
                    model, temps, method="purification", ensemble="canonical_n", chi_max=24, evolver="hybrid_tdvp",
                    optimize_1d_ordering="auto", use_cpp=True,
                )
            finally:
                _cpp.set_mpo_dense_fill_threshold(prev)
                _cpp.set_max_threads(prev_th)

        loops, gemm = run(2.0), run(0.0)

        def rel_gap(res: eq.TJThermodynamicsResult) -> float:
            gaps = []
            for name in ("internal_energy_per_site_meV", "specific_heat_J_per_mol_K", "entropy_J_per_mol_K", "chi_spin_zz_emu_per_mol"):
                a, b = np.asarray(getattr(res, name), dtype=float), np.asarray(getattr(loops, name), dtype=float)
                gaps.append(float(np.max(np.abs(a - b))) / float(np.max(np.abs(b))))
            return float(worst(gaps))

        # Round-off only: the codings agree to ~1e-15 per contraction on random tensors and the cooling
        # chains ~10^4 of them; 1e-9 is the bound of the C++/Python parity check in the 2D spin test above.
        tol = 1.0e-9
        self.assertTrue(within(rel_gap(gemm), tol), rel_gap(gemm))
        # Negative control: a 1e-6 relative change of J must show up as a gap far above the tolerance.
        perturbed = eq.TJLatticeModel(
            lx=2, ly=2, n_layers=1, bc_x="open", bc_y="open", t=1.0, J=0.45 * (1.0 + 1.0e-6), include_three_site=True,
            U_parent=9.0, n_holes=1,
        )
        assert_falsifiable(lambda r: within(rel_gap(r), tol), gemm, run(0.0, model=perturbed), what="GEMM vs entry-loop MPO kernels")
        # The GEMM path splits work over fixed bond blocks, so it is bit-identical for 1 and 4 worker threads.
        one_thread = run(0.0, threads=1)
        four_threads = run(0.0, threads=4)
        np.testing.assert_array_equal(one_thread.internal_energy_per_site_meV, four_threads.internal_energy_per_site_meV)
        np.testing.assert_array_equal(one_thread.specific_heat_J_per_mol_K, four_threads.specific_heat_J_per_mol_K)
        np.testing.assert_array_equal(one_thread.chi_spin_zz_emu_per_mol, four_threads.chi_spin_zz_emu_per_mol)

    def test_large_scale_n24_to_n27_frustrated_2d_and_doped_tj_ladder_scaling(self) -> None:
        # 1. N = 27 frustrated 2D Kagome cluster (2^27 Hilbert space) with RCM + FSA compression + hybrid_tdvp
        sp_kag27 = eq.SpinModelSpec(family="kagome_2d", l1=3, l2=3, boundary="open", J=1.0)
        res_kag = eq.run_purification_thermodynamics(
            sp_kag27,
            [15.0, 40.0],
            chi_max=16,
            evolver="hybrid_tdvp",
            ancilla_gauge="none",
            optimize_1d_ordering="auto",
            compress_mpo=True,
            compute_susceptibility=True,
        )
        self.assertEqual(res_kag.num_sites, 27)
        self.assertTrue(res_kag.used_rcm_ordering)
        self.assertLess(res_kag.mpo_bond_dim_compressed, res_kag.mpo_bond_dim_raw)
        self.assertTrue(np.all(res_kag.specific_heat_J_per_mol_K >= 0.0))
        self.assertTrue(np.all(res_kag.chi_iso_emu_per_mol > 0.0))

        # 2. N = 24 (`12x2`, 3^24 ~ 2.8e11 Hilbert space, 4 holes -> N_e = 20) doped 2-leg t-J ladder:
        #    method="auto" automatically routes past ED/cTPQ dimension wall to canonical-N_e purification!
        m_lad24 = eq.TJLatticeModel(lx=12, ly=2, n_layers=1, t=1.0, J=0.4, n_holes=4)
        res_tj24 = eq.run_tj_thermodynamics(
            m_lad24,
            [15.0, 35.0],
            method="auto",
            ensemble="canonical_n",
            chi_max=16,
            ancilla_gauge="none",
            evolver="hybrid_tdvp",
        )
        self.assertEqual(res_tj24.method, "purification")
        self.assertEqual(res_tj24.num_sites, 24)
        assert res_tj24.electron_density_per_site is not None
        np.testing.assert_allclose(res_tj24.electron_density_per_site, 20.0 / 24.0, atol=1.0e-10)
        self.assertTrue(np.all(res_tj24.specific_heat_J_per_mol_K >= 0.0))
        self.assertTrue(np.all(res_tj24.chi_spin_zz_emu_per_mol > 0.0))
        self.assertTrue(np.all(np.isfinite(res_tj24.pair_intralayer_parallel_conn)))
        self.assertTrue(np.all(np.isfinite(res_tj24.pair_intralayer_perp_conn)))


if __name__ == "__main__":
    unittest.main()
