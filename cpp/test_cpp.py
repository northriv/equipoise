# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
"""Bit-exact parity & Classical Shadow tests comparing `equipoise_cpp` against pure-NumPy `equipoise`."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cpp"))

from equipoise import (  # noqa: E402
    CIRCLE_ORDER,
    P_MERSENNE,
    VERSOR_ORDER,
    FiniteUnitaryMeshM13,
    QuantumExpanderSimulator,
    SymplecticCliffordSimulator,
    Versor,
    affine_flag_born_pin,
)
import equipoise_cpp as cpp  # noqa: E402


class TestEquipoiseCppExtras(unittest.TestCase):
    def test_versor_and_naive_sl2_parity(self):
        rng = np.random.default_rng(2026)
        eng = cpp.VersorEngineCpp()

        idx = np.concatenate(
            [
                np.array([0, 1, 8191, 8192, 16383, 16384, VERSOR_ORDER - 1], dtype=np.int64),
                Versor.sample_uniform(rng, 1000),
            ]
        )
        su2_py = Versor.index_to_su2(idx)
        su2_cpp = eng.index_to_su2(idx)
        for col, arr_py in enumerate(su2_py):
            self.assertTrue(np.array_equal(arr_py, su2_cpp[:, col]))
        self.assertTrue(np.array_equal(idx, eng.su2_to_index(*su2_py)))

        sl2_py = Versor.index_to_sl2(idx)
        sl2_cpp = eng.index_to_sl2_flat(idx).reshape(-1, 2, 2)
        self.assertTrue(np.array_equal(sl2_py, sl2_cpp))
        self.assertTrue(np.array_equal(idx, eng.sl2_flat_to_index(sl2_py.reshape(-1, 4))))

        rhs = Versor.sample_uniform(rng, len(idx))
        self.assertTrue(np.array_equal(Versor.multiply_indices(idx, rhs), eng.multiply_indices(idx, rhs)))
        self.assertTrue(np.array_equal(Versor.inverse_index(idx), eng.inverse_index(idx)))

        naive_mats = eng.naive_sl2_unrank_flat(idx)
        dets = (naive_mats[:, 0] * naive_mats[:, 3] - naive_mats[:, 1] * naive_mats[:, 2]) % P_MERSENNE
        self.assertTrue(np.all(dets == 1))
        self.assertTrue(np.array_equal(eng.naive_sl2_rank_flat(naive_mats), idx))

    def test_mzi_mesh_neon_parity(self):
        rng = np.random.default_rng(99)
        mesh_py = FiniteUnitaryMeshM13(num_modes=4, dim_n=32, depth=5, compact_row0=False)
        mesh_cpp = cpp.FiniteUnitaryMeshCpp(num_modes=4, dim_n=32, depth=5, compact_row0=False)
        phases = [rng.integers(0, CIRCLE_ORDER, size=31, dtype=np.int64) for _ in range(4)]
        layers = mesh_py.sample_mesh(rng)
        circ_cpp = cpp.MziMeshCircuitCpp.from_python_layers(4, 32, False, layers)

        vr_py, vi_py = mesh_py.forward_mesh(phases, layers)
        vr_cpp, vi_cpp = mesh_cpp.forward_mesh(np.vstack(phases), circ_cpp)
        self.assertTrue(np.array_equal(vr_py, vr_cpp))
        self.assertTrue(np.array_equal(vi_py, vi_cpp))

        rec_py = mesh_py.inverse_mesh(vr_py, vi_py, layers)
        rec_cpp = mesh_cpp.inverse_mesh(vr_cpp, vi_cpp, circ_cpp)
        self.assertTrue(np.array_equal(np.vstack(rec_py), rec_cpp))

        for dm_py, dm_cpp in zip(
            mesh_py.lift_to_density_matrices(vr_py, vi_py),
            mesh_cpp.lift_to_density_matrices(vr_cpp, vi_cpp),
        ):
            self.assertTrue(np.allclose(dm_py, dm_cpp, atol=1e-14))

    def test_clifford_144qubit_rref_born_pinning_and_classical_shadows(self):
        rng = np.random.default_rng(144)
        sim_py = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
        kernel = cpp.SymplecticCliffordKernel(num_data=16, num_syndrome=128)

        bell_py = sim_py.bell_pairs_tableau(16)
        bell_cpp = cpp.BitPackedTableau.from_dense(bell_py)
        circ_py = sim_py.sample_clifford_circuit(rng)
        circ_cpp = cpp.CliffordCircuit.from_python_tuple(
            np.ascontiguousarray(circ_py[0], dtype=np.uint8),
            np.ascontiguousarray(np.vstack(circ_py[1]), dtype=np.uint8),
        )

        enc_py = sim_py.encode_with_ancillas(bell_py, circ_py)
        enc_cpp = kernel.encode_with_ancillas(bell_cpp, circ_cpp)
        self.assertTrue(np.array_equal(enc_py, enc_cpp.to_dense()))
        self.assertEqual(sim_py.pack_tableau(enc_py), enc_cpp.pack_canonical_bytes())

        perm144 = rng.permutation(144)
        cmask144 = rng.integers(0, 2, size=144, dtype=np.uint8)
        x_py = affine_flag_born_pin(enc_py, perm=perm144, c_mask=cmask144)
        x_cpp = kernel.affine_flag_born_pin(enc_cpp, perm144, cmask144)
        self.assertTrue(np.array_equal(x_py, x_cpp))

        # Inject Pauli X_0 error and verify Born-pinned projection matches Python identically
        xe = np.zeros(144, dtype=np.uint8)
        ze = np.zeros(144, dtype=np.uint8)
        xe[0] = 1
        err_py = sim_py.apply_pauli_operator(enc_py, xe, ze)
        err_cpp = cpp.BitPackedTableau.from_dense(err_py)

        def pin_cb(canon_bytes: bytes, k: int) -> np.ndarray:
            c = zlib.crc32(canon_bytes)
            return np.array([(c >> i) & 1 for i in range(k)], dtype=np.uint8)

        ok_py, prob_py, nk_py, post_py = sim_py.project_ancilla_syndromes(err_py, circ_py, pin_cb)
        ok_syn, prob_cpp, nk_cpp, canon_b, post_cpp = kernel.project_ancilla_core(err_cpp, circ_cpp)
        if not ok_syn:
            self.assertFalse(ok_py)
            self.assertEqual(prob_py, 0.0)
        else:
            coins = pin_cb(canon_b, nk_cpp) if nk_cpp > 0 else np.zeros(0, dtype=np.uint8)
            self.assertEqual(ok_py, bool(np.all(coins == 0)))
            self.assertEqual(prob_py, prob_cpp)
            self.assertEqual(nk_py, nk_cpp)
            self.assertTrue(np.array_equal(post_py, post_cpp.to_dense()))

        # Multi-core GCD Classical Shadow batch vs single-snapshot sequential sum
        k4 = cpp.SymplecticCliffordKernel(num_data=2, num_syndrome=2)
        obs = np.zeros((3, 9), dtype=np.uint8)
        obs[0, 0] = obs[0, 1] = 1
        obs[1, 4] = obs[1, 5] = 1
        obs[2, 0] = obs[2, 5] = 1
        obs_p = cpp.BitPackedTableau.from_dense(obs)
        seeds = np.arange(500, 628, dtype=np.uint64)
        outcomes = rng.integers(0, 2, size=(len(seeds), 4), dtype=np.uint8)
        batch_sum = k4.classical_shadow_batch_seeded(obs_p, seeds, outcomes)
        seq_sum = np.zeros(3, dtype=np.int64)
        for s_val, b_row in zip(seeds, outcomes):
            seq_sum += k4.classical_shadow_signs(obs_p, k4.sample_clifford_circuit_seeded(int(s_val)), b_row)
        self.assertTrue(np.array_equal(batch_sum, seq_sum))

    def test_statevector_expander_parity(self):
        rng = np.random.default_rng(55)
        q_py = QuantumExpanderSimulator(num_data=3, num_ancillas=5, depth=12)
        q_cpp = cpp.QuantumExpanderCpp(num_data=3, num_ancillas=5, depth=12)
        psi = rng.normal(size=8) + 1j * rng.normal(size=8)
        psi /= np.linalg.norm(psi)
        circ_py = q_py.sample_circuit(rng)
        circ_cpp = cpp.ExpanderCircuitCpp.from_python_tuple(circ_py)

        scr_py = q_py.forward_circuit(psi, circ_py)
        scr_cpp = q_cpp.forward_circuit(psi, circ_cpp)
        self.assertTrue(np.allclose(scr_py, scr_cpp, atol=1e-13))

        p_py, rec_py = q_py.ancilla_zero_probability(scr_py, circ_py)
        p_cpp, rec_cpp = q_cpp.ancilla_zero_probability(scr_cpp, circ_cpp)
        self.assertAlmostEqual(p_py, p_cpp, places=13)
        self.assertTrue(np.allclose(rec_py, rec_cpp, atol=1e-13))

    def test_cpp_1024_spin_clifford_and_born_pinning(self):
        from equipoise import KitaevToricCode

        rng = np.random.default_rng(1024)
        tc = KitaevToricCode(lx=16, ly=32)  # P = 1,024 spins
        gs = tc.ground_state_tableau(logical_basis="Z", sector=(1, 1))
        perm = rng.permutation(1024).astype(np.int64)
        cmask = rng.integers(0, 2, size=1024, dtype=np.uint8)

        packed_gs = cpp.BitPackedTableau.from_dense(gs)
        pin_cpp = cpp.SymplecticCliffordKernel.affine_flag_born_pin(packed_gs, perm, cmask)
        pin_graph = tc.sample_closed_loop_config_graph(logical_basis="Z", sector=(1, 1), perm=perm, c_mask=cmask)
        self.assertTrue(np.array_equal(pin_cpp, pin_graph))

        ker = cpp.SymplecticCliffordKernel(32, 992)
        bell32 = cpp.SymplecticCliffordKernel.bell_pairs_packed(32)
        circ = ker.sample_clifford_circuit_seeded(2026)
        enc = ker.encode_with_ancillas(bell32, circ)
        ok, prob, _, _, rec = ker.project_ancilla_core(enc, circ)
        self.assertTrue(ok)
        self.assertEqual(prob, 1.0)
        self.assertTrue(np.array_equal(rec.to_dense(), bell32.to_dense()))

    def test_cpp_kitaev_toric_100k_sparse_kato_and_neon_chebyshev(self):
        from equipoise import KitaevHoneycombModel, KitaevToricCode

        rng = np.random.default_rng(77)
        tc_py = KitaevToricCode(14, 16)
        tc_c = cpp.ToricCodeCpp(14, 16)
        perm = rng.permutation(tc_py.P).astype(np.int64)
        cm = rng.integers(0, 2, size=tc_py.P, dtype=np.uint8)
        self.assertTrue(
            np.array_equal(
                tc_py.sample_closed_loop_config_graph(logical_basis="Z", sector=(1, 1), perm=perm, c_mask=cm),
                tc_c.sample_closed_loop_config_graph(True, 1, 1, perm, cm),
            )
        )
        tc_100k = cpp.ToricCodeCpp(200, 250)  # P = 100,000 spins
        b_100k = tc_100k.sample_closed_loop_config_seeded(True, 1, 0, 2026)
        ok_100k, w_100k = tc_100k.verify_closed_loop_config(b_100k)
        self.assertTrue(ok_100k)
        self.assertEqual(w_100k, (1, 0))

        # Sparse SimplicialLDLT Kato 4-vortex braiding parity with Python dense solver at 12x12
        hc_py = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
        hc_c = cpp.KitaevHoneycombCpp(12, 12, 1.0, 1.0, 1.0, 0.25)
        _, o12_py, o23_py = hc_py.braid_four_vortices_kato(kappa=0.25, n_interp=5)
        _, o12_c, o23_c, dens = hc_c.braid_four_vortices_sparse(0.25, 5)
        c_py = float(np.linalg.norm(o12_py @ o23_py - o23_py @ o12_py))
        c_cpp = float(np.linalg.norm(o12_c @ o23_c - o23_c @ o12_c))
        self.assertAlmostEqual(c_py, c_cpp, places=3)
        self.assertAlmostEqual(float(np.sum(dens)), 4.0, places=5)

        # NEON Bessel-Chebyshev real-time Majorana propagation at P = 20,000 spins
        hc_20k = cpp.KitaevHoneycombCpp(100, 100, 1.0, 1.0, 1.0, -0.25)
        v0 = np.zeros(hc_20k.P, dtype=np.float64)
        v0[hc_20k.site_index(10, 0, 1)] = 1.0
        vt = hc_20k.propagate_majorana_chebyshev(v0, 6.0, True, 14)
        self.assertAlmostEqual(float(np.linalg.norm(vt)), 1.0, places=11)

        # Multi-core GCD parallel Majorana QMC thermodynamics parity with Python exact unprojected reference
        hc_small_py = KitaevHoneycombModel(2, 3, jx=1.0, jy=0.8, jz=1.2, kappa=0.0)
        hc_small_c = cpp.KitaevHoneycombCpp(2, 3, 1.0, 0.8, 1.2, 0.0)
        t_qmc = np.geomspace(0.03, 12.0, 14)
        ref_u = hc_small_py.thermodynamics_exact_sectors(t_qmc, parity_projection=False)
        res_c = hc_small_c.thermodynamics_qmc_parallel(t_qmc, n_therm=80, n_sweeps=260, swap_interval=2, seed=2026)
        self.assertLess(float(np.max(np.abs(res_c["energy_per_spin"] - ref_u["energy_per_spin"]))), 0.025)
        self.assertAlmostEqual(float(res_c["entropy_per_spin"][-1]) / np.log(2.0), 1.0, delta=0.02)

        hc_6x6 = cpp.KitaevHoneycombCpp(6, 6, 1.0, 1.0, 1.0, 0.0)
        res_6x6 = hc_6x6.thermodynamics_qmc_parallel(
            np.geomspace(0.02, 12.0, 16), n_therm=40, n_sweeps=100, swap_interval=2, seed=7, n_bins=5
        )
        self.assertGreater(float(res_6x6["mean_flux"][0]), 0.95)
        self.assertEqual(len(res_6x6["specific_heat_err"]), 16)
        self.assertEqual(len(res_6x6["flux_susceptibility"]), 16)
        self.assertEqual(len(res_6x6["swap_acceptance_rate"]), 15)
        self.assertGreater(float(np.max(res_6x6["flux_susceptibility"])), 0.2)

        # 3D Hyperhoneycomb (10,3)b QMC kernel sanity check on 3x3x3 (P = 108 spins)
        hh3_c = cpp.KitaevHyperhoneycomb3DCpp(3, 3, 3, 1.0, 1.0, 1.0)
        self.assertEqual(hh3_c.P, 108)
        res_hh = hh3_c.thermodynamics_qmc_parallel(
            np.geomspace(0.005, 14.0, 16), n_therm=25, n_sweeps=60, swap_interval=2, n_bins=4, seed=2026
        )
        self.assertGreater(float(res_hh["mean_flux_10"][0]), 0.92)
        self.assertAlmostEqual(float(res_hh["entropy_per_spin"][-1]) / np.log(2.0), 1.0, delta=0.02)

    def test_majorana_qmc_bkl_da_exact_flux_distribution_and_waiting_weights(self):
        def tv_vs_exact(samples, ex_masks, ex_probs):
            idx = {int(m): i for i, m in enumerate(ex_masks)}
            cnt = np.zeros(len(ex_probs), dtype=np.float64)
            for s in samples:
                k = idx.get(int(s), -1)
                if k >= 0:
                    cnt[k] += 1.0
            emp = cnt / max(1.0, float(len(samples)))
            return 0.5 * float(np.sum(np.abs(emp - ex_probs)))

        # 1a. 2D Honeycomb (2x2, P=8, n_co=5 -> 32 gauge states, 8 flux sectors) tight TV < 0.012 parity
        hc2 = cpp.KitaevHoneycombCpp(2, 2, 1.0, 1.0, 1.0, 0.0)
        ex_m2s, ex_p2s = hc2.exact_plaquette_flux_distribution(0.085)
        self.assertAlmostEqual(float(np.sum(ex_p2s)), 1.0, places=12)
        r2s_mh = hc2.audit_qmc_single_chain(0.085, n_therm=2000, n_sweeps=60000, mode=0, seed=11)
        r2s_hy = hc2.audit_qmc_single_chain(0.085, n_therm=2000, n_sweeps=60000, mode=1, seed=22)
        self.assertLess(tv_vs_exact(r2s_mh["sweep_plaq_masks"], ex_m2s, ex_p2s), 0.012)
        self.assertLess(tv_vs_exact(r2s_hy["sweep_plaq_masks"], ex_m2s, ex_p2s), 0.012)

        # 1b. 2D Honeycomb (3x3, P=18, n_co=10 -> 1,024 gauge states, 256 flux sectors) exact Boltzmann distribution parity
        hc3 = cpp.KitaevHoneycombCpp(3, 3, 1.0, 1.0, 1.0, 0.0)
        ex_m2, ex_p2 = hc3.exact_plaquette_flux_distribution(0.075)
        self.assertAlmostEqual(float(np.sum(ex_p2)), 1.0, places=12)
        r2_mh = hc3.audit_qmc_single_chain(0.075, n_therm=2000, n_sweeps=65000, mode=0, seed=101)
        r2_hy = hc3.audit_qmc_single_chain(0.075, n_therm=2000, n_sweeps=65000, mode=1, seed=202)
        r2_da = hc3.audit_qmc_single_chain(0.075, n_therm=2000, n_sweeps=65000, mode=2, seed=303)
        self.assertLess(tv_vs_exact(r2_mh["sweep_plaq_masks"], ex_m2, ex_p2), 0.068)
        self.assertLess(tv_vs_exact(r2_hy["sweep_plaq_masks"], ex_m2, ex_p2), 0.068)
        self.assertLess(tv_vs_exact(r2_da["sweep_plaq_masks"], ex_m2, ex_p2), 0.068)
        self.assertGreater(tv_vs_exact(r2_hy["unweighted_jump_masks"], ex_m2, ex_p2), 0.30)

        # 2. 3D Hyperhoneycomb (2x2x1, P=16, n_flip=12 -> 4,096 gauge states, 64 decagon sectors) exact Boltzmann parity
        hh_small = cpp.KitaevHyperhoneycomb3DCpp(2, 2, 1, 1.0, 1.0, 1.0)
        ex_m3, ex_p3 = hh_small.exact_plaquette_flux_distribution(0.085)
        self.assertAlmostEqual(float(np.sum(ex_p3)), 1.0, places=12)
        r3_mh = hh_small.audit_qmc_single_chain(0.085, n_therm=1500, n_sweeps=25000, mode=0, seed=404)
        r3_hy = hh_small.audit_qmc_single_chain(0.085, n_therm=1500, n_sweeps=25000, mode=1, seed=505)
        self.assertLess(tv_vs_exact(r3_mh["sweep_plaq_masks"], ex_m3, ex_p3), 0.030)
        self.assertLess(tv_vs_exact(r3_hy["sweep_plaq_masks"], ex_m3, ex_p3), 0.030)
        self.assertGreater(tv_vs_exact(r3_hy["unweighted_jump_masks"], ex_m3, ex_p3), 0.35)
        self.assertLess(r3_hy["total_eigen_evals"], r3_mh["total_eigen_evals"])

        # 3. Ultra-cold p_av == 0 (beta * dE > 709) multi-chunk swap_interval=1 regression check
        hc4 = cpp.KitaevHoneycombCpp(4, 4, 1.0, 1.0, 1.0, 0.0)
        res_cold = hc4.thermodynamics_qmc_parallel(
            np.array([1e-4, 2e-4, 0.5]), n_therm=5, n_sweeps=10, swap_interval=1, seed=77, n_bins=2
        )
        self.assertEqual(float(res_cold["mean_flux"][0]), 1.0)
        self.assertEqual(float(res_cold["acceptance_rate"][0]), 0.0)

    def test_magnetic_field_kitaev_camps_cpp(self):
        # 1. Zero-field 3x3 cylinder (P = 18): Majorana == 2^18 ED == CAMPS(chi=14), >80% entanglement removal
        km0 = cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, False, True)
        e_maj = float(km0.zero_field_majorana_ground_energy())
        ed0 = km0.exact_ground_state_ed(max_iter=180, tol=1e-11, seed=42)
        self.assertAlmostEqual(float(ed0["energy"]), e_maj, places=7)
        self.assertAlmostEqual(float(ed0["mean_flux"]), 1.0, places=6)

        r_mps0 = km0.run_camps(chi_max=14, n_sweeps=10, mode=0, seed=7, n_trials=2)
        r_cam0 = km0.run_camps(chi_max=14, n_sweeps=10, mode=2, use_flux_init=True, seed=7, n_trials=2)
        self.assertLess(abs(float(r_cam0["energy"]) - e_maj), 1e-5)
        self.assertLess(abs(float(r_cam0["energy"]) - e_maj), 0.01 * abs(float(r_mps0["energy"]) - e_maj))
        self.assertLess(float(r_cam0["mps_half_cut_entropy"]), 0.30 * float(ed0["half_cut_entropy"]))
        self.assertAlmostEqual(float(r_cam0["mean_flux"]), 1.0, places=5)

        # 2. Nonzero [111] magnetic field (h = 0.25) on 3x3 cylinder (P = 18)
        hc = 0.25 / np.sqrt(3.0)
        km_h = cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, hc, hc, hc, False, True)
        ed_h = km_h.exact_ground_state_ed(max_iter=180, tol=1e-11, seed=42)
        r_mps_h = km_h.run_camps(chi_max=20, n_sweeps=12, mode=0, seed=17, n_trials=3)
        r_cam_h = km_h.run_camps(chi_max=20, n_sweeps=12, mode=2, use_flux_init=True, seed=17, n_trials=3)
        err_mps = abs(float(r_mps_h["energy"]) - float(ed_h["energy"]))
        err_cam = abs(float(r_cam_h["energy"]) - float(ed_h["energy"]))
        self.assertLess(err_cam, err_mps)
        self.assertLess(float(r_cam_h["mps_half_cut_entropy"]), 0.45 * float(ed_h["half_cut_entropy"]))

    def test_kamestm_wavefront_qmc_parity_pool_stats_and_cooperative_camps(self):
        # 1. Live 4-tier lock-free kamepoolalloc verification
        st0 = cpp.kame_pool_stats()
        self.assertGreaterEqual(int(st0["version_supported"]), 2)

        # 2. Schedule-invariant bit-for-bit parity (TV = 0) between kamestm causal-wavefront QMC
        #    and synchronous global-barrier QMC on 2D Honeycomb (5x5, 20 replicas)
        hc5 = cpp.KitaevHoneycombCpp(5, 5, 1.0, 1.0, 1.0, 0.0)
        temps_2d = np.geomspace(0.015, 8.0, 20)
        r2_stm = hc5.thermodynamics_qmc_parallel(
            temps_2d, n_therm=30, n_sweeps=80, swap_interval=2, seed=2026, n_bins=5, use_stm_wavefront=True
        )
        r2_bar = hc5.thermodynamics_qmc_parallel(
            temps_2d, n_therm=30, n_sweeps=80, swap_interval=2, seed=2026, n_bins=5, use_stm_wavefront=False
        )
        self.assertGreater(int(r2_stm["stm_commits"]), 200)
        self.assertEqual(int(r2_bar["stm_commits"]), 0)
        self.assertEqual(int(r2_stm["total_eigen_evals"]), int(r2_bar["total_eigen_evals"]))
        self.assertTrue(np.allclose(r2_stm["swap_acceptance_rate"], r2_bar["swap_acceptance_rate"], atol=1e-14))
        self.assertTrue(np.allclose(r2_stm["energy_per_spin"], r2_bar["energy_per_spin"], atol=1e-13))
        self.assertTrue(np.allclose(r2_stm["specific_heat_per_spin"], r2_bar["specific_heat_per_spin"], atol=1e-13))
        self.assertTrue(np.allclose(r2_stm["mean_flux"], r2_bar["mean_flux"], atol=1e-14))

        # 3. Schedule-invariant parity on 3D Hyperhoneycomb (3x3x2, P = 72, 18 replicas)
        hh3 = cpp.KitaevHyperhoneycomb3DCpp(3, 3, 2, 1.0, 1.0, 1.0)
        temps_3d = np.geomspace(0.008, 8.0, 18)
        r3_stm = hh3.thermodynamics_qmc_parallel(
            temps_3d, n_therm=20, n_sweeps=50, swap_interval=2, n_bins=5, seed=2026, use_stm_wavefront=True
        )
        r3_bar = hh3.thermodynamics_qmc_parallel(
            temps_3d, n_therm=20, n_sweeps=50, swap_interval=2, n_bins=5, seed=2026, use_stm_wavefront=False
        )
        self.assertGreater(int(r3_stm["stm_commits"]), 150)
        self.assertEqual(int(r3_bar["stm_commits"]), 0)
        self.assertEqual(int(r3_stm["total_eigen_evals"]), int(r3_bar["total_eigen_evals"]))
        self.assertTrue(np.allclose(r3_stm["swap_acceptance_rate"], r3_bar["swap_acceptance_rate"], atol=1e-14))
        self.assertTrue(np.allclose(r3_stm["energy_per_spin"], r3_bar["energy_per_spin"], atol=1e-13))
        self.assertTrue(np.allclose(r3_stm["mean_flux_10"], r3_bar["mean_flux_10"], atol=1e-14))

        # 4. Cooperative cross-field [111] CAMPS scan via kamestm + kamepoolalloc slabs
        h_vals = np.array([0.0, 0.25, 0.45, 0.60, 0.80]) / np.sqrt(3.0)
        scan_indep = cpp.KitaevMagneticCampsCpp.scan_field_111_stm(
            l1=3,
            l2=3,
            jx=-1.0,
            jy=-1.0,
            jz=-1.0,
            periodic_x=False,
            periodic_y=True,
            h_values=h_vals,
            chi_max=14,
            n_sweeps=8,
            n_trials=2,
            coop_rounds=0,
            seed=99,
        )
        scan_coop = cpp.KitaevMagneticCampsCpp.scan_field_111_stm(
            l1=3,
            l2=3,
            jx=-1.0,
            jy=-1.0,
            jz=-1.0,
            periodic_x=False,
            periodic_y=True,
            h_values=h_vals,
            chi_max=14,
            n_sweeps=8,
            n_trials=2,
            coop_rounds=1,
            seed=99,
        )
        self.assertGreaterEqual(int(scan_coop["stm_commits"]), 5)
        self.assertGreater(float(scan_coop["mean_fluxes"][0]), 0.9999)
        self.assertLess(float(scan_coop["mean_fluxes"][-1]), 0.25)
        self.assertLess(abs(float(scan_coop["mag_111"][0])), 1e-4)
        self.assertGreater(float(scan_coop["mag_111"][-1]), 0.32)
        # Rayleigh-Ritz variational monotonicity: cooperative cross-field STM seeding never worsens ground energy
        self.assertTrue(np.all(scan_coop["energies"] <= scan_indep["energies"] + 1e-11))

        # Confirm kamepoolalloc served regions & chunks during QMC + CAMPS runs
        st1 = cpp.kame_pool_stats()
        self.assertGreaterEqual(int(st1["regions_populated"]), 1)
        self.assertGreaterEqual(int(st1["bytes_reserved"]), 32 * 1024 * 1024)
        cpp.kame_pool_trim()

    def test_jkgamma_j3_16_and_18_spin_camps_vs_lanczos_ed(self):
        from equipoise import JKGammaJ3Honeycomb, field_cryst_to_cubic, uniaxial_g_tensor_cubic

        g_aniso = uniaxial_g_tensor_cubic(g_ab=2.3, g_c=1.4)
        b_tilt = np.array(field_cryst_to_cubic(0.28, theta_deg=42.0, phi_deg=25.0), dtype=np.float64)

        # 1. Exact Python <-> C++ parity on 3x2 (P = 12) tilted-field J-K-Gamma-J3 model + S(q, omega)
        py12 = JKGammaJ3Honeycomb(
            3, 2, J=-0.20, K=1.0, Gamma=0.25, J3=0.18, B_field=b_tilt, g_tensor=g_aniso, bc_x="open", bc_y="periodic"
        )
        cpp12 = cpp.JKGammaJ3CampsCpp(3, 2, -0.20, 1.0, 0.25, 0.18, b_tilt, g_aniso, 1.0, False, True)
        ed_py12 = py12.exact_lanczos_ed(compute_gap=True, compute_magic=False)
        ed_cpp12 = cpp12.exact_lanczos_ed(compute_gap=True)
        self.assertAlmostEqual(float(ed_py12["energy"]), float(ed_cpp12["energy"]), places=10)
        self.assertAlmostEqual(float(ed_py12["gap"]), float(ed_cpp12["gap"]), places=8)
        self.assertAlmostEqual(float(ed_py12["s_neel_conn"]), float(ed_cpp12["s_neel_conn"]), places=9)
        self.assertTrue(np.allclose(ed_py12["s_zigzag_conn_xyz"], ed_cpp12["s_zigzag_conn_xyz"], atol=1e-9))
        self.assertTrue(np.allclose(ed_py12["s_stripy_conn_xyz"], ed_cpp12["s_stripy_conn_xyz"], atol=1e-9))
        self.assertAlmostEqual(float(ed_py12["m_stripy_bragg"]), float(ed_cpp12["m_stripy_bragg"]), places=9)
        self.assertAlmostEqual(float(ed_py12["m_fm_bragg"]), float(ed_cpp12["m_fm_bragg"]), places=9)
        self.assertAlmostEqual(float(ed_py12["mean_flux"]), float(ed_cpp12["mean_flux"]), places=9)
        self.assertAlmostEqual(float(ed_py12["nn_flux_corr"]), float(ed_cpp12["nn_flux_corr"]), places=9)

        # Multi-core 3D (J, K, h) grid ED batch kernel parity & 4x2 Klein duality check
        grid_ed = cpp.JKGammaJ3CampsCpp.scan_jkh_grid_ed(
            l1=4,
            l2=2,
            J_values=np.array([-0.5, 0.5], dtype=np.float64),
            K_values=np.array([-1.0, 0.0, 1.0], dtype=np.float64),
            h_values=np.array([0.0, 0.25], dtype=np.float64),
            periodic_x=True,
            periodic_y=True,
            compute_gap=True,
            max_iter=160,
            tol=1e-11,
            seed=77,
        )
        # Index helper: (iJ * 3 + iK) * 2 + ih
        # (-0.5, 0.0, h=0) [idx 2] <-> (+0.5, -1.0, h=0) [idx 6]: FM <-> Stripy Klein duality!
        self.assertAlmostEqual(float(grid_ed["energy_per_spin"][2]), -0.1875, places=10)
        self.assertAlmostEqual(float(grid_ed["energy_per_spin"][6]), -0.1875, places=10)
        self.assertGreater(float(grid_ed["m_stripy_bragg"][6]), 0.28)
        # (+0.5, 0.0, h=0) [idx 8] <-> (-0.5, +1.0, h=0) [idx 4]: Néel <-> Zigzag Klein duality!
        self.assertAlmostEqual(float(grid_ed["energy_per_spin"][8]), float(grid_ed["energy_per_spin"][4]), places=9)
        self.assertAlmostEqual(float(grid_ed["m_neel_bragg"][8]), float(grid_ed["m_zigzag_bragg"][4]), places=5)

        w_grid = np.linspace(0.0, 3.0, 61)
        dyn_py = py12.dynamical_structure_factor_ed(w_grid, pattern="neel", eta=0.06, ed_result=ed_py12)
        dyn_cpp = cpp12.dynamical_structure_factor_ed(w_grid, pattern_id=0, eta=0.06)
        self.assertAlmostEqual(float(dyn_py["static_sum_rule"]), float(dyn_cpp["static_sum_rule"]), places=9)
        self.assertTrue(np.allclose(dyn_py["sqw"], dyn_cpp["sqw"], rtol=1e-4, atol=5e-4))

        # 2. 16-Spin (4x2 cylinder, P = 16, zigzag-commensurate!) CAMPS vs 2^16 Lanczos ED
        cpp16 = cpp.JKGammaJ3CampsCpp(4, 2, -0.40, 1.0, 0.20, 0.40, b_tilt, g_aniso, 1.0, False, True)
        ed16 = cpp16.exact_lanczos_ed(compute_gap=True)
        cam16 = cpp16.run_camps(
            chi_max=28, n_sweeps=11, mode=1, polish_sweeps=2, seed=42, n_trials=2, compute_variance=True, compute_magic=True
        )
        self.assertGreater(float(ed16["s_zigzag_conn_max"]), float(ed16["s_neel_conn"]))
        self.assertLess(abs(float(cam16["energy"]) - float(ed16["energy"])) / 16.0, 2e-4)
        self.assertGreaterEqual(float(cam16["energy"]), float(ed16["energy"]) - 1e-11)
        self.assertAlmostEqual(float(cam16["s_zigzag_conn_max"]), float(ed16["s_zigzag_conn_max"]), delta=2.5e-2)
        self.assertAlmostEqual(float(cam16["mean_flux"]), float(ed16["mean_flux"]), delta=2.5e-2)
        self.assertGreater(float(cam16["magic_m2"]), 0.2)

        # 2b. Complex-state C++ magic M_2 parity against exact statevector M_2 + chi_max=1 & lanczos_iter=3 audit guards
        py8 = JKGammaJ3Honeycomb(
            2, 2, J=-0.20, K=1.0, Gamma=0.45, J3=0.15, B_field=(0.21, 0.37, -0.19), bc_x="periodic", bc_y="periodic"
        )
        cpp8 = cpp.JKGammaJ3CampsCpp(
            2, 2, -0.20, 1.0, 0.45, 0.15, np.array([0.21, 0.37, -0.19]), np.eye(3), 1.0, True, True
        )
        ed8_py = py8.exact_lanczos_ed(compute_gap=True, compute_magic=True)
        cam8_cpp = cpp8.run_camps(
            chi_max=16, n_sweeps=10, mode=2, seed=42, compute_variance=True, compute_gap=True, compute_magic=True, magic_samples=6000
        )
        self.assertAlmostEqual(float(cam8_cpp["energy"]), float(ed8_py["energy"]), places=10)
        self.assertAlmostEqual(float(cam8_cpp["gap"]), float(ed8_py["gap"]), places=5)
        self.assertAlmostEqual(float(cam8_cpp["magic_m2"]), float(ed8_py["magic_m2"]), delta=0.05)
        chi1_cpp = cpp8.run_camps(chi_max=1, n_sweeps=6, mode=0, seed=42, compute_variance=True)
        self.assertGreaterEqual(float(chi1_cpp["energy"]), float(ed8_py["energy"]) - 1e-12)
        l3_cpp = cpp8.run_camps(chi_max=8, n_sweeps=4, mode=0, lanczos_iter=3, seed=42, compute_gap=True)
        self.assertLess(float(l3_cpp["energy"]), -2.5)
        self.assertTrue(np.isfinite(float(l3_cpp["first_excited_energy"])))

        # 3. Milestone 1: 18-Spin (3x3 cylinder, P = 18) Néel + Kitaev J-K-Gamma-J3 + B CAMPS vs 2^18 Lanczos ED
        b_18 = np.array(field_cryst_to_cubic(0.24, theta_deg=25.0, phi_deg=15.0), dtype=np.float64)
        cpp18 = cpp.JKGammaJ3CampsCpp(3, 3, 0.45, 1.0, 0.15, 0.10, b_18, g_aniso, 1.0, False, True)
        ed18 = cpp18.exact_lanczos_ed(compute_gap=True, max_iter=200, tol=1e-11)
        mps18 = cpp18.run_camps(chi_max=24, n_sweeps=11, mode=0, polish_sweeps=2, seed=77, n_trials=2, compute_variance=True)
        cam18 = cpp18.run_camps(
            chi_max=32, n_sweeps=12, mode=1, polish_sweeps=3, seed=77, n_trials=3, compute_variance=True, compute_gap=True
        )
        self.assertGreater(float(ed18["s_neel_conn"]), float(ed18["s_zigzag_conn_max"]))
        self.assertLess(abs(float(cam18["energy"]) - float(ed18["energy"])) / 18.0, 1.5e-4)
        self.assertLess(abs(float(cam18["energy"]) - float(ed18["energy"])), abs(float(mps18["energy"]) - float(ed18["energy"])))
        self.assertAlmostEqual(float(cam18["m_neel"]), float(ed18["m_neel"]), delta=1.2e-2)
        self.assertAlmostEqual(float(cam18["s_neel_conn"]), float(ed18["s_neel_conn"]), delta=4.0e-2)
        self.assertAlmostEqual(float(cam18["mean_flux"]), float(ed18["mean_flux"]), delta=2.0e-2)
        self.assertAlmostEqual(float(cam18["nn_flux_corr"]), float(ed18["nn_flux_corr"]), delta=2.5e-2)
        self.assertLess(float(cam18["excited_overlap"]), 1e-3)

        # 4. Bidirectional cooperative kamestm scan across 4 magnetic-field magnitudes
        b_list = np.vstack([field_cryst_to_cubic(bm, theta_deg=25.0, phi_deg=15.0) for bm in (0.0, 0.15, 0.30, 0.45)])
        scan0 = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=2, J=0.40, K=1.0, Gamma=0.15, J3=0.10, B_fields=b_list, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=18, n_sweeps=8, mode=1,
            n_trials=2, coop_rounds=0, compute_variance=True, seed=55
        )
        scan1 = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=2, J=0.40, K=1.0, Gamma=0.15, J3=0.10, B_fields=b_list, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=18, n_sweeps=8, mode=1,
            n_trials=2, coop_rounds=1, compute_variance=True, seed=55
        )
        self.assertGreaterEqual(int(scan1["stm_commits"]), 4)
        self.assertTrue(np.all(scan1["energies"] <= scan0["energies"] + 1e-11))

    def test_fermionic_hubbard_and_tv_sector_ed_camps_and_stm_parity(self):
        from equipoise.fermion import FermionicLatticeModel

        self.assertEqual(cpp.FermionicCampsCpp.parity_even_coset_count(), 12)
        self.assertEqual(cpp.FermionicCampsCpp.u1_number_coset_count(), 4)

        # 1. Exact 11-digit C++20 vs Python parity on non-degenerate spinful 1D Hubbard (open & closed-shell periodic, t, t', U, V, hz)
        for bc_flag, bc_str, nu, nd in [(False, "open", 2, 2), (True, "periodic", 3, 1)]:
            py_h = FermionicLatticeModel(
                family="hubbard_1d", n_sites=5, bc=bc_str, t=1.0, t_prime=-0.22, U=-2.8, V=0.30, hz=0.12, n_up=nu, n_down=nd
            )
            cpp_h = cpp.FermionicCampsCpp("hubbard_1d", 5, bc_flag, 1.0, -0.22, -2.8, 0.30, 0.0, 0.12, nu, nd, -1)
            ed_py = py_h.exact_sector_ed(compute_gap=True, compute_magic=True)
            ed_cpp = cpp_h.exact_sector_ed(compute_gap=True, compute_magic=True)
            self.assertGreater(float(ed_py["gap"]), 1e-3)
            self.assertAlmostEqual(float(ed_cpp["energy"]), float(ed_py["energy"]), places=11)
            self.assertAlmostEqual(float(ed_cpp["gap"]), float(ed_py["gap"]), places=10)
            self.assertAlmostEqual(float(ed_cpp["half_cut_entropy"]), float(ed_py["half_cut_entropy"]), places=10)
            self.assertAlmostEqual(float(ed_cpp["magic_m2"]), float(ed_py["magic_m2"]), places=10)
            for k_arr in ("pair_swave_conn", "pair_bond_singlet_conn", "pair_triplet_pwave_conn", "density_corr_conn", "spin_zz_corr"):
                self.assertTrue(np.allclose(ed_cpp[k_arr], ed_py[k_arr], atol=1e-11), msg=f"Mismatch in {k_arr}")

        # 2. Free-fermion U = 0 Wick cancellation + Attractive U = -3.0 12-coset Fermionic CAMPS + magic M_2
        cpp_free = cpp.FermionicCampsCpp("hubbard_1d", 6, False, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2, 2, -1)
        ed_free = cpp_free.exact_sector_ed(compute_gap=False)
        self.assertGreater(abs(float(ed_free["pair_swave_raw"][1])), 0.02)
        self.assertTrue(np.allclose(ed_free["pair_swave_conn"][1:], 0.0, atol=1e-12))

        cpp_attr = cpp.FermionicCampsCpp("hubbard_1d", 6, False, 1.0, 0.0, -3.0, 0.0, 0.0, 0.0, 2, 2, -1)
        ed_attr = cpp_attr.exact_sector_ed(compute_gap=False)
        fc_attr = cpp_attr.run_camps(
            chi_max=16, n_sweeps=10, mode=2, polish_sweeps=2, seed=42, n_trials=2, compute_variance=True, compute_magic=True
        )
        self.assertAlmostEqual(float(fc_attr["energy_per_spin"]), float(ed_attr["energy_per_spin"]), delta=3e-4)
        self.assertLess(float(fc_attr["fermion_parity_error"]), 1e-6)
        self.assertLess(float(fc_attr["particle_number_variance"]), 1e-4)
        self.assertTrue(np.allclose(fc_attr["pair_swave_conn"][1:], ed_attr["pair_swave_conn"][1:], atol=6e-3))
        self.assertTrue(np.isfinite(float(fc_attr["magic_m2"])))

        # 3. Spinless 1D t-V (L = 10, N = 5, V = 2.0, chi = 8): 12-coset CAMPS cuts S_EE vs standard MPS
        cpp_tv = cpp.FermionicCampsCpp("tv_chain_1d", 10, False, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, -1, -1, 5)
        ed_tv = cpp_tv.exact_sector_ed(compute_gap=False)
        fc_tv = cpp_tv.run_camps(chi_max=8, n_sweeps=10, mode=2, seed=42, n_trials=2)
        mps_tv = cpp_tv.run_camps(chi_max=8, n_sweeps=10, mode=0, seed=42, n_trials=2)
        self.assertAlmostEqual(float(fc_tv["energy_per_spin"]), float(ed_tv["energy_per_spin"]), delta=1e-4)
        self.assertLess(float(fc_tv["half_cut_entropy"]), float(mps_tv["half_cut_entropy"]) * 0.85)

        # 4. Lock-free kamestm cooperative interaction scan across U = [-3.0, -1.5, 0.0, 2.0]
        u_grid = np.array([-3.0, -1.5, 0.0, 2.0], dtype=np.float64)
        stm_u = cpp.FermionicCampsCpp.scan_interaction_stm(
            family="hubbard_1d", n_sites=6, periodic=False, t=1.0, t_prime=0.0,
            param_name="U", values=u_grid, base_U=0.0, base_V=0.0, base_V_prime=0.0, hz=0.0,
            n_up=2, n_down=2, n_elec=-1, chi_max=16, n_sweeps=8, mode=2, n_trials=2, coop_rounds=1, seed=42
        )
        self.assertGreaterEqual(int(stm_u["stm_commits"]), 4)
        self.assertGreater(float(stm_u["pair_nonlocal_sums"][0]), 0.25)
        # chi = 16 is untruncated for L = 6, N = (2, 2): the Wick-subtracted U = 0 pair sum must vanish
        # to round-off (chi = 14 leaves a -2.0e-3 truncation residual that sat on the old tolerance edge).
        self.assertAlmostEqual(float(stm_u["pair_nonlocal_sums"][2]), 0.0, delta=1e-8)
        self.assertLess(float(stm_u["pair_nonlocal_sums"][3]), -0.02)

        # 5. 2-Leg Ladder & 2D Cylinder Repulsive Hubbard (hubbard_2d): 11-digit C++20 vs Python parity + d-wave kamestm scan
        for cfg in [
            dict(l1=3, l2=3, bc_x="open", bc_y="periodic", t=1.0, t_perp=1.15, t_prime=-0.20, U=3.5, V=0.25, hz=0.10, n_up=3, n_down=3),
            dict(l1=4, l2=2, bc_x="open", bc_y="open", t=1.0, t_perp=1.20, t_prime=-0.15, U=4.0, V=0.10, hz=0.0, n_up=3, n_down=3),
            dict(l1=4, l2=2, bc_x="periodic", bc_y="periodic", t=1.0, t_perp=1.20, t_prime=0.0, U=4.0, V=0.0, hz=0.0, n_up=3, n_down=3),
        ]:
            py_2d = FermionicLatticeModel("hubbard_2d", **cfg)
            cpp_2d = cpp.FermionicCampsCpp(
                "hubbard_2d", py_2d.n_sites, py_2d.periodic_x, py_2d.t, py_2d.t_prime, py_2d.U, py_2d.V, 0.0, py_2d.hz,
                py_2d.n_up, py_2d.n_down, py_2d.n_elec, l1=py_2d.lx, l2=py_2d.ly,
                periodic_x=py_2d.periodic_x, periodic_y=py_2d.periodic_y, t_perp=py_2d.t_perp,
            )
            rp_2d = py_2d.exact_sector_ed(compute_gap=True)
            rc_2d = cpp_2d.exact_sector_ed(compute_gap=True)
            self.assertGreater(float(rp_2d["gap"]), 1e-3)
            for k_sc in (
                "energy", "gap", "half_cut_entropy", "double_occupancy", "mean_rung_sz_corr",
                "pair_rung_singlet_conn_nonlocal_sum", "pair_leg_singlet_conn_nonlocal_sum",
                "pair_rung_leg_cross_conn_sum", "pair_swave_conn_nonlocal_sum",
            ):
                self.assertAlmostEqual(float(rc_2d[k_sc]), float(rp_2d[k_sc]), places=10, msg=f"hubbard_2d {k_sc}")
            if rp_2d["spin_gap"] is not None:
                self.assertAlmostEqual(float(rc_2d["spin_gap"]), float(rp_2d["spin_gap"]), places=10)
            for k_ar in ("pair_rung_singlet_conn", "pair_leg_singlet_conn", "pair_rung_leg_cross_conn", "pair_swave_conn"):
                self.assertTrue(np.allclose(rc_2d[k_ar], rp_2d[k_ar], atol=1e-10), msg=f"hubbard_2d {k_ar}")
            self.assertEqual(rc_2d["d_wave_sign_reversal_verified"], rp_2d["d_wave_sign_reversal_verified"])
            self.assertEqual(rc_2d["dominant_pairing_candidate"], rp_2d["dominant_pairing_candidate"])

        u_grid_2d = np.array([-3.0, 0.0, 4.0, 8.0], dtype=np.float64)
        stm_2d = cpp.FermionicCampsCpp.scan_interaction_stm(
            family="hubbard_2d", n_sites=8, periodic=False, t=1.0, t_prime=0.0,
            param_name="U", values=u_grid_2d, base_U=0.0, base_V=0.0, base_V_prime=0.0, hz=0.0,
            n_up=3, n_down=3, n_elec=-1, chi_max=28, n_sweeps=9, mode=2, n_trials=2, coop_rounds=1, seed=42,
            l1=4, l2=2, periodic_x=False, periodic_y=False, base_t_perp=1.2,
        )
        res_2d = stm_2d["results"]
        self.assertEqual(res_2d[0]["dominant_pairing_candidate"], "onsite_singlet_s_wave")
        self.assertAlmostEqual(float(res_2d[1]["pair_rung_singlet_conn_nonlocal_sum"]), 0.0, delta=1e-3)
        self.assertAlmostEqual(float(res_2d[1]["pair_rung_leg_cross_conn_sum"]), 0.0, delta=1e-3)
        for idx_rep in (2, 3):
            self.assertTrue(res_2d[idx_rep]["d_wave_sign_reversal_verified"])
            self.assertEqual(res_2d[idx_rep]["dominant_pairing_candidate"], "d_wave_rung_singlet")
            self.assertGreater(float(res_2d[idx_rep]["pair_rung_singlet_conn_nonlocal_sum"]), 0.05)
            self.assertLess(float(res_2d[idx_rep]["pair_rung_leg_cross_conn_sum"]), -0.025)

        # Half-filled Mott insulator (N=(4,4), U=8) and weak-rung chains (t_perp=0.2) audit guardrails in C++20
        cpp_mott = cpp.FermionicCampsCpp(
            "hubbard_2d", 8, False, 1.0, 0.0, 8.0, 0.0, 0.0, 0.0, 4, 4, -1,
            l1=4, l2=2, periodic_x=False, periodic_y=False, t_perp=1.2,
        )
        ed_mott_c = cpp_mott.exact_sector_ed(compute_gap=False)
        self.assertFalse(ed_mott_c["d_wave_sign_reversal_verified"])
        self.assertIn("mott", ed_mott_c["dominant_pairing_candidate"])

        cpp_weak_rung = cpp.FermionicCampsCpp(
            "hubbard_2d", 8, False, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3, 3, -1,
            l1=4, l2=2, periodic_x=False, periodic_y=False, t_perp=0.2,
        )
        ed_wr_c = cpp_weak_rung.exact_sector_ed(compute_gap=False)
        self.assertFalse(ed_wr_c["d_wave_sign_reversal_verified"])
        self.assertNotEqual(ed_wr_c["dominant_pairing_candidate"], "d_wave_rung_singlet")

    def test_spin1_haldane_aklt_sector_ed_fsa_dmrg_and_kamestm_parity(self):
        from equipoise.spin1 import Spin1HaldaneChain

        # 1. Exact 10-digit Python <-> C++20 parity on AKLT (open & periodic) and sector ED (U(1) & hx != 0)
        for periodic_flag, bc_str in [(False, "open"), (True, "periodic")]:
            py_ak = Spin1HaldaneChain(n_sites=8, bc=bc_str, J=1.0, beta_bq=1.0 / 3.0, D=0.0)
            cpp_ak = cpp.Spin1HaldaneCpp(8, periodic_flag, 1.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0)
            ak_py = py_ak.exact_aklt_observables()
            ak_cpp = cpp_ak.exact_aklt_observables()
            ed_py = py_ak.exact_sector_ed(compute_gap=True)
            ed_cpp = cpp_ak.exact_sector_ed(compute_gap=True)
            self.assertAlmostEqual(float(ak_cpp["energy"]), float(ak_py["energy"]), places=11)
            self.assertAlmostEqual(float(ed_cpp["energy"]), float(ed_py["energy"]), places=10)
            self.assertAlmostEqual(float(ed_cpp["haldane_gap"]), float(ed_py["haldane_gap"]), places=9)
            self.assertAlmostEqual(float(ak_cpp["string_order_bulk"]), float(ak_py["string_order_bulk"]), places=10)
            self.assertTrue(np.allclose(ak_cpp["string_order_corr"], ak_py["string_order_corr"], atol=1e-10))
            if periodic_flag:
                self.assertAlmostEqual(float(ed_cpp["string_order_bulk"]), float(ed_py["string_order_bulk"]), places=9)
            else:
                # Open AKLT has exact 2-fold S_tot=0 / S_tot=1 degeneracy inside S_tot^z=0 (differing by O(3^-r)),
                # whereas S_tot^z=+1 is unique and matches to 10 digits:
                self.assertAlmostEqual(float(ed_cpp["string_order_bulk"]), float(ak_py["string_order_bulk"]), delta=1e-3)
                py_ak1 = Spin1HaldaneChain(n_sites=8, bc="open", J=1.0, beta_bq=1.0 / 3.0, D=0.0, sz_target=1)
                cpp_ak1 = cpp.Spin1HaldaneCpp(8, False, 1.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 1)
                self.assertAlmostEqual(
                    float(cpp_ak1.exact_sector_ed(compute_gap=False)["string_order_bulk"]),
                    float(py_ak1.exact_sector_ed(compute_gap=False)["string_order_bulk"]),
                    places=10,
                )
                self.assertLess(float(ed_cpp["edge_triplet_splitting"]), 1e-9)
                self.assertLess(float(ed_cpp["spt_entanglement_doublet_splitting"]), 1e-9)
                self.assertTrue(
                    np.allclose(ed_cpp["edge_polarized_sz_profile"], ed_py["edge_polarized_sz_profile"], atol=1e-9)
                )

        for cfg in [
            dict(n_sites=7, periodic=False, J=1.0, beta_bq=0.15, D=0.35, hz=0.0, hx=0.0, sz_target=0),
            dict(n_sites=6, periodic=True, J=1.0, beta_bq=-0.12, D=-0.25, hz=0.0, hx=0.0, sz_target=0),
            dict(n_sites=5, periodic=False, J=1.0, beta_bq=0.10, D=0.20, hz=0.09, hx=0.19, sz_target=0),
        ]:
            py_s1 = Spin1HaldaneChain(
                n_sites=cfg["n_sites"],
                bc="periodic" if cfg["periodic"] else "open",
                J=cfg["J"],
                beta_bq=cfg["beta_bq"],
                D=cfg["D"],
                hz=cfg["hz"],
                hx=cfg["hx"],
                sz_target=cfg["sz_target"],
            )
            cpp_s1 = cpp.Spin1HaldaneCpp(**cfg)
            ep = py_s1.exact_sector_ed(compute_gap=True)
            ec = cpp_s1.exact_sector_ed(compute_gap=True)
            self.assertAlmostEqual(float(ec["energy"]), float(ep["energy"]), places=10)
            self.assertAlmostEqual(float(ec["half_cut_entropy"]), float(ep["half_cut_entropy"]), places=9)
            self.assertAlmostEqual(float(ec["string_order_bulk"]), float(ep["string_order_bulk"]), places=9)
            self.assertTrue(np.allclose(ec["string_order_corr"], ep["string_order_corr"], atol=1e-9))
            self.assertTrue(np.allclose(ec["staggered_zz_corr"], ep["staggered_zz_corr"], atol=1e-9))
            if ep["haldane_gap"] is not None:
                self.assertAlmostEqual(float(ec["haldane_gap"]), float(ep["haldane_gap"]), places=8)

        # 2. C++20 Sparse FSA-MPO DMRG vs Sector ED on L = 10 Spin-1 Heisenberg chain (3^10 = 59,049)
        cpp_h10 = cpp.Spin1HaldaneCpp(10, False, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
        ed_h10 = cpp_h10.exact_sector_ed(compute_gap=True)
        mps_h10 = cpp_h10.run_mps(chi_max=32, n_sweeps=10, n_trials=2, compute_gap=True, compute_variance=True, seed=42)
        self.assertAlmostEqual(float(mps_h10["energy_per_spin"]), float(ed_h10["energy_per_spin"]), delta=2e-5)
        self.assertAlmostEqual(float(mps_h10["haldane_gap"]), float(ed_h10["haldane_gap"]), delta=3e-3)
        self.assertAlmostEqual(float(mps_h10["string_order_bulk"]), float(ed_h10["string_order_bulk"]), delta=3e-3)
        self.assertLess(float(mps_h10["energy_variance"]) / 100.0, 1e-5)

        # 3. Lock-free kamestm cooperative single-ion anisotropy scan across D in [-0.8, 0.0, 0.8, 1.8] on L = 12
        d_grid = np.array([-0.8, 0.0, 0.8, 1.8], dtype=np.float64)
        sc0 = cpp.Spin1HaldaneCpp.scan_parameter_stm(
            n_sites=12, periodic=False, param_name="D", values=d_grid,
            chi_max=28, n_sweeps=8, n_trials=2, coop_rounds=0, seed=42,
        )
        sc1 = cpp.Spin1HaldaneCpp.scan_parameter_stm(
            n_sites=12, periodic=False, param_name="D", values=d_grid,
            chi_max=28, n_sweeps=8, n_trials=2, coop_rounds=1, seed=42,
        )
        self.assertGreaterEqual(int(sc1["stm_commits"]), 4)
        self.assertTrue(np.all(sc1["energies"] <= sc0["energies"] + 1e-8))
        r_list = sc1["results"]
        self.assertGreater(float(r_list[0]["staggered_zz_bulk"]), 0.60)
        self.assertGreater(float(r_list[1]["string_order_bulk"]), 0.30)
        self.assertLess(float(r_list[3]["string_order_bulk"]), 0.03)

    def test_bose_hubbard_bec_1rdm_bosonization_and_kamestm_parity(self):
        from equipoise.boson import BoseHubbardChain, run_bose_hubbard_mps

        # 1. Exact Sector ED 1-RDM, S_n(q), K_LL, and Mott charge gap parity across open/periodic BEC, SF, Mott, CDW
        for bc, per in [("open", False), ("periodic", True)]:
            for u_val, v_val in [(0.0, 0.0), (1.5, 0.0), (8.0, 0.0), (2.0, 3.0)]:
                py_m = BoseHubbardChain(n_sites=6, bc=bc, n_max=3, n_bosons=6, t=1.0, U=u_val, V=v_val)
                cpp_m = cpp.BoseHubbardCpp(6, per, 3, 6, 1.0, u_val, v_val, 0.0)
                r_py = py_m.exact_sector_ed(compute_gap=True)
                r_cpp = cpp_m.exact_sector_ed(compute_gap=True, max_iter=150, tol=1e-12, seed=42)
                for key in (
                    "energy",
                    "condensate_fraction",
                    "n_k0_fraction",
                    "mott_charge_gap",
                    "luttinger_K_est",
                    "onsite_number_variance",
                    "max_cutoff_occupancy_prob",
                    "half_cut_entropy",
                    "staggered_density_bulk",
                ):
                    self.assertAlmostEqual(float(r_cpp[key]), float(r_py[key]), places=6, msg=f"{bc} U={u_val} V={v_val} {key}")
                self.assertEqual(r_cpp["phase_diagnosis"], r_py["phase_diagnosis"])
                self.assertLess(float(np.max(np.abs(np.asarray(r_cpp["one_body_corr"]) - np.asarray(r_py["one_body_corr"])))), 1e-6)
                self.assertLess(float(np.max(np.abs(np.asarray(r_cpp["momentum_distribution"]) - np.asarray(r_py["momentum_distribution"])))), 1e-6)
                self.assertLess(float(np.max(np.abs(np.asarray(r_cpp["density_structure_factor"]) - np.asarray(r_py["density_structure_factor"])))), 1e-6)

        # 2. Hard-core L = 16 periodic ring Bethe-ansatz K_LL cross-validation
        hc_tg = cpp.BoseHubbardCpp(16, True, 1, 8, 1.0, 0.0, 0.0, 0.0).exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(float(hc_tg["luttinger_K_est"]), 1.0, places=9)
        hc_rep = cpp.BoseHubbardCpp(16, True, 1, 8, 1.0, 0.0, 1.0, 0.0).exact_sector_ed(compute_gap=False)
        self.assertAlmostEqual(float(hc_rep["luttinger_K_est"]), 0.75, delta=0.015)

        # 3. Arbitrary-d (d = 4, n_max = 3) FSA-MPO DMRG parity on L = 8 open chain + kamestm U-scan on L = 12
        py_sf8 = BoseHubbardChain(n_sites=8, bc="open", n_max=3, n_bosons=8, t=1.0, U=1.8)
        cpp_sf8 = cpp.BoseHubbardCpp(8, False, 3, 8, 1.0, 1.8, 0.0, 0.0)
        ed_sf8 = cpp_sf8.exact_sector_ed(compute_gap=False)
        mps_py8 = run_bose_hubbard_mps(py_sf8, chi_max=32, n_sweeps=8, n_trials=1, seed=42)
        mps_cpp8 = cpp_sf8.run_mps(chi_max=32, n_sweeps=8, n_trials=1, compute_gap=False, compute_variance=True, seed=42)
        self.assertAlmostEqual(float(mps_cpp8["energy_per_site"]), float(ed_sf8["energy_per_site"]), delta=5e-5)
        self.assertAlmostEqual(float(mps_py8["energy_per_site"]), float(ed_sf8["energy_per_site"]), delta=5e-5)
        self.assertAlmostEqual(float(mps_cpp8["condensate_fraction"]), float(ed_sf8["condensate_fraction"]), delta=3e-3)
        self.assertLess(float(mps_cpp8["energy_variance"]) / 64.0, 1e-5)

        u_grid = np.array([1.0, 2.5, 5.0, 8.0], dtype=np.float64)
        sc0 = cpp.BoseHubbardCpp.scan_parameter_stm(
            n_sites=12, periodic=False, n_max=3, n_bosons=12, param_name="U", values=u_grid,
            chi_max=28, n_sweeps=8, n_trials=2, coop_rounds=0, seed=42,
        )
        sc1 = cpp.BoseHubbardCpp.scan_parameter_stm(
            n_sites=12, periodic=False, n_max=3, n_bosons=12, param_name="U", values=u_grid,
            chi_max=28, n_sweeps=8, n_trials=2, coop_rounds=1, seed=42,
        )
        self.assertGreaterEqual(int(sc1["stm_commits"]), 4)
        self.assertTrue(np.all(sc1["energies"] <= sc0["energies"] + 1e-8))
        res_u = sc1["results"]
        self.assertEqual(res_u[0]["phase_diagnosis"], "tomonaga_luttinger_superfluid")
        self.assertEqual(res_u[3]["phase_diagnosis"], "mott_insulator")
        self.assertGreater(float(res_u[0]["condensate_fraction"]), float(res_u[3]["condensate_fraction"]) + 0.45)

    def test_anderson_impurity_greens_function_kondo_cloud_and_kamestm_parity(self):
        from equipoise.impurity import SingleImpurityAndersonChain
        from equipoise.spin1 import Spin1HaldaneChain

        # 0. Spin-1 C++20 block <S^2>(R) & AKLT geometric asymptotic parity
        py_ak8 = Spin1HaldaneChain(n_sites=8, bc="periodic", J=1.0, beta_bq=1.0 / 3.0)
        cpp_ak8 = cpp.Spin1HaldaneCpp(8, True, 1.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0)
        r_ak_py = py_ak8.exact_sector_ed(compute_gap=False)
        r_ak_cpp = cpp_ak8.exact_sector_ed(compute_gap=False)
        self.assertTrue(np.allclose(r_ak_cpp["block_s2_profile"], r_ak_py["block_s2_profile"], atol=1e-9))
        self.assertTrue(np.allclose(r_ak_cpp["aklt_block_s2_asymptotic"], r_ak_py["aklt_block_s2_asymptotic"], atol=1e-12))

        # 1. Exact Python <-> C++20 SIAM Sector ED + Continued-Fraction G_f^R(omega + i*eta) parity
        configs = [
            dict(n_sites=6, bc="open", t=1.0, V_hyb=0.5, U=0.0, eps_f=0.0, U_bath=0.0, mu_bath=0.0, hz_imp=0.0, n_up=3, n_down=3),
            dict(n_sites=6, bc="open", t=1.0, V_hyb=0.5, U=6.0, eps_f=-3.0, U_bath=0.0, mu_bath=0.0, hz_imp=0.0, n_up=3, n_down=3),
            dict(n_sites=6, bc="periodic", t=1.0, V_hyb=0.45, U=5.0, eps_f=-2.5, U_bath=1.5, mu_bath=0.75, hz_imp=0.0, n_up=3, n_down=3),
            dict(n_sites=5, bc="open", t=1.0, V_hyb=0.6, U=4.0, eps_f=-0.5, U_bath=0.0, mu_bath=0.0, hz_imp=0.25, n_up=3, n_down=2),
        ]
        for cfg in configs:
            m_py = SingleImpurityAndersonChain(**cfg)
            r_py = m_py.exact_sector_ed(compute_gap=True, compute_spectral=True, num_omega=121, eta=0.10, lanczos_poles=300, use_cpp=False, seed=42)
            r_cpp = m_py.exact_sector_ed(compute_gap=True, compute_spectral=True, num_omega=121, eta=0.10, lanczos_poles=300, use_cpp=True, seed=42)
            for k_sc in (
                "energy",
                "gap",
                "half_cut_entropy",
                "impurity_entanglement_entropy",
                "impurity_occupancy",
                "impurity_double_occupancy",
                "impurity_s2",
                "impurity_bath_singlet_sum",
                "total_spin_s2",
                "spectral_weight_sum",
                "spectral_first_moment",
                "kondo_peak_A0",
            ):
                self.assertAlmostEqual(float(r_cpp[k_sc]), float(r_py[k_sc]), places=8, msg=f"{cfg} {k_sc}")
            self.assertAlmostEqual(float(r_cpp["spectral_weight_sum"]), 1.0, places=12)
            self.assertLess(float(r_cpp["spectral_first_moment_error"]), 1e-11)
            self.assertEqual(r_cpp["regime_diagnosis"], r_py["regime_diagnosis"])
            for k_vec in (
                "local_density",
                "local_s2_profile",
                "impurity_spin_corr",
                "cumulative_screening_s2",
                "spectral_A_imp",
                "greens_re_imp",
                "greens_im_imp",
            ):
                self.assertTrue(np.allclose(r_cpp[k_vec], r_py[k_vec], atol=1e-9), msg=f"{cfg} {k_vec}")
            if cfg["U"] == 0.0 and cfg["U_bath"] == 0.0:
                self.assertLess(float(r_cpp["noninteracting_gf_max_error"]), 1e-11)

        # 2. C++20 12-Coset Parity-Even (Z_2^F) Fermionic CAMPS vs Sector ED on L = 6 Kondo Impurity
        cpp_k6 = cpp.AndersonImpurityCpp(6, False, 1.0, 0.5, 6.0, -3.0, 0.0, 0.0, 0.0, 3, 3)
        ed_k6 = cpp_k6.exact_sector_ed(compute_gap=False, compute_spectral=False)
        camps_k6 = cpp_k6.run_camps(chi_max=24, n_sweeps=8, mode=2, polish_sweeps=2, lanczos_iter=24, tol=1e-9, seed=42, n_trials=2, compute_variance=True)
        self.assertAlmostEqual(float(camps_k6["energy_per_spin"]), float(ed_k6["energy_per_spin"]), delta=1.5e-3)
        self.assertLess(float(camps_k6["fermion_parity_error"]), 1e-6)
        self.assertAlmostEqual(float(camps_k6["impurity_s2"]), float(ed_k6["impurity_s2"]), delta=0.02)
        self.assertLess(float(camps_k6["total_spin_s2"]), 0.05)

        # 3. Lock-free kamestm cooperative U-scan across U = [0, 2, 5, 8] (symmetric eps_f = -U/2) on L = 8 (P = 16 modes)
        u_vals = np.array([0.0, 2.0, 5.0, 8.0], dtype=np.float64)
        stm0 = cpp.AndersonImpurityCpp.scan_parameter_stm(
            n_sites=8, periodic_bath=False, param_name="U", values=u_vals,
            base_t=1.0, base_V_hyb=0.5, base_U=0.0, base_eps_f=0.0, symmetric_eps_f=True,
            chi_max=22, n_sweeps=7, mode=2, n_trials=2, coop_rounds=0, seed=42,
        )
        stm1 = cpp.AndersonImpurityCpp.scan_parameter_stm(
            n_sites=8, periodic_bath=False, param_name="U", values=u_vals,
            base_t=1.0, base_V_hyb=0.5, base_U=0.0, base_eps_f=0.0, symmetric_eps_f=True,
            chi_max=22, n_sweeps=7, mode=2, n_trials=2, coop_rounds=1, seed=42,
        )
        self.assertGreaterEqual(int(stm1["stm_commits"]), 4)
        # A cooperative round commits a candidate only if it lowers the penalized objective (energy plus
        # sector penalty), so that objective can only go down. Check it within one run: comparing the
        # physical energy of two separate multi-threaded runs assumes both reproduce the independent
        # trials bit for bit and that the penalty part never trades against the physical energy.
        self.assertTrue(np.all(np.asarray(stm1["penalized_energies"]) <= np.asarray(stm1["phase1_penalized_energies"]) + 1e-10))
        self.assertTrue(np.all(np.asarray(stm0["penalized_energies"]) == np.asarray(stm0["phase1_penalized_energies"])))
        for k_u, u_v in enumerate(u_vals):
            e_ed = float(
                cpp.AndersonImpurityCpp(8, False, 1.0, 0.5, float(u_v), -0.5 * float(u_v), 0.0, 0.0, 0.0, -1, -1)
                .exact_sector_ed(compute_gap=False, compute_spectral=False)["energy"]
            )
            self.assertGreaterEqual(float(stm1["energies"][k_u]), e_ed - 1e-8)  # variational
            self.assertLess((float(stm1["energies"][k_u]) - e_ed) / 16.0, 1.5e-3)
        self.assertAlmostEqual(float(stm1["impurity_s2s"][0]), 0.375, delta=0.02)
        self.assertGreater(float(stm1["impurity_s2s"][3]), 0.68)
        self.assertLess(float(stm1["impurity_bath_singlet_sums"][3]), -0.60)

    def test_kondo_lattice_and_periodic_anderson_doniach_sw_and_kamestm_parity(self):
        from equipoise.kondo import (
            KondoLatticeChain,
            PeriodicAndersonChain,
            run_kondo_lattice_camps,
            run_periodic_anderson_camps,
        )

        # 1. Machine-precision C++20 vs Python parity on KondoLatticeChain ED (integer & half-integer 2*Sz, OBC & PBC)
        for bc, nc, tsz in [("open", 4, 0), ("periodic", 3, 1)]:
            kl = KondoLatticeChain(n_sites=4, bc=bc, t=1.0, J_K=2.2, J_H=0.3, U_c=0.5, n_elec=nc, two_sz=tsz)
            r_py = kl.exact_sector_ed(use_cpp=False)
            r_cpp = kl.exact_sector_ed(use_cpp=True)
            self.assertEqual(r_cpp["backend"], "cpp20_eigen_lanczos")
            self.assertAlmostEqual(r_py["energy"], r_cpp["energy"], places=11)
            self.assertAlmostEqual(r_py["total_spin_s2"], r_cpp["total_spin_s2"], places=10)
            self.assertAlmostEqual(r_py["mean_local_kondo_singlet"], r_cpp["mean_local_kondo_singlet"], places=10)
            self.assertAlmostEqual(r_py["mean_nn_f_spin_corr"], r_cpp["mean_nn_f_spin_corr"], places=10)
            self.assertAlmostEqual(r_py["half_cut_entropy"], r_cpp["half_cut_entropy"], places=10)
            if r_py["spin_gap"] is not None:
                self.assertAlmostEqual(r_py["spin_gap"], r_cpp["spin_gap"], places=10)
            if r_py["charge_gap"] is not None:
                self.assertAlmostEqual(r_py["charge_gap"], r_cpp["charge_gap"], places=10)

        # 2. C++20 Hybrid (12, 4, 4) Z_2^F CAMPS vs ED & kamestm cooperative J_K scan
        kl_ins = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=2.8, J_H=0.15, n_elec=4, two_sz=0)
        ed_ins = kl_ins.exact_sector_ed(use_cpp=True)
        c_ins = run_kondo_lattice_camps(kl_ins, method="camps", chi_max=18, n_sweeps=6, use_cpp=True)
        m_ins = run_kondo_lattice_camps(kl_ins, method="mps", chi_max=18, n_sweeps=6, use_cpp=True)
        self.assertLess(abs(c_ins["energy"] - ed_ins["energy"]), 1e-3)
        self.assertAlmostEqual(abs(c_ins["fermion_parity_expectation"]), 1.0, places=6)
        self.assertLess(c_ins["mps_max_entropy"], 0.75 * m_ins["mps_max_entropy"])

        jk_vals = np.array([1.2, 2.0, 3.0], dtype=np.float64)
        stm_kl = cpp.KondoLatticeCpp.scan_parameter_stm(
            n_sites=4, periodic=False, param_name="J_K", values=jk_vals,
            base_t=1.0, base_J_K=2.0, base_J_H=0.1, chi_max=16, n_sweeps=6,
            use_clifford=True, n_trials=2, coop_rounds=1, seed=42,
        )
        self.assertGreaterEqual(int(stm_kl["stm_commits"]), 3)
        self.assertEqual(len(stm_kl["energies"]), 3)

        # 3. Machine-precision C++20 vs Python parity on PeriodicAndersonChain ED + A_c(omega), A_f(omega) + kamestm
        pam0 = PeriodicAndersonChain(n_sites=3, bc="open", t=1.0, V_hyb=0.6, U=0.0)
        rp0_cpp = pam0.exact_sector_ed(use_cpp=True, n_omega=101)
        self.assertLess(rp0_cpp["free_fermion_spectral_max_error"], 1e-11)

        pam = PeriodicAndersonChain(n_sites=4, bc="open", t=1.0, V_hyb=0.65, U=5.0)
        rp_py = pam.exact_sector_ed(use_cpp=False, n_omega=121, n_lanczos_spectral=200, tol=1e-13, max_iter=240)
        rp_cpp = pam.exact_sector_ed(use_cpp=True, n_omega=121, n_lanczos_spectral=200, tol=1e-13, max_iter=240)
        self.assertAlmostEqual(rp_py["energy"], rp_cpp["energy"], places=10)
        self.assertAlmostEqual(rp_py["spin_gap"], rp_cpp["spin_gap"], places=9)
        self.assertAlmostEqual(rp_py["mean_f_local_moment_s2"], rp_cpp["mean_f_local_moment_s2"], places=9)
        self.assertAlmostEqual(rp_py["mean_local_kondo_singlet"], rp_cpp["mean_local_kondo_singlet"], places=9)
        self.assertAlmostEqual(rp_cpp["spectral_sum_rule_c"], 1.0, places=9)
        self.assertAlmostEqual(rp_cpp["spectral_sum_rule_f"], 1.0, places=9)
        self.assertLess(float(np.max(np.abs(np.asarray(rp_py["spectral_A_c"]) - np.asarray(rp_cpp["spectral_A_c"])))), 1e-3)
        self.assertLess(float(np.max(np.abs(np.asarray(rp_py["spectral_A_f"]) - np.asarray(rp_cpp["spectral_A_f"])))), 1e-3)

        cp_pam = run_periodic_anderson_camps(pam, method="camps", chi_max=20, n_sweeps=6, use_cpp=True)
        self.assertLess(abs(cp_pam["energy"] - rp_cpp["energy"]), 1.5e-2)

        stm_pam = cpp.PeriodicAndersonCpp.scan_parameter_stm(
            n_sites=3, periodic=False, param_name="V_hyb", values=np.array([0.4, 0.7], dtype=np.float64),
            base_t=1.0, base_V_hyb=0.5, base_U=4.0, base_eps_f=-2.0, symmetric_eps_f=True,
            chi_max=16, n_sweeps=5, mode=2, n_trials=2, coop_rounds=1, seed=42,
        )
        self.assertGreaterEqual(int(stm_pam["stm_commits"]), 2)

    def test_multilayer_hubbard_bilayer_trilayer_spm_dwave_and_kamestm_parity(self):
        from equipoise.lab import SpinModelSpec, scan_parameter
        from equipoise.multilayer_hubbard import MultilayerHubbardModel, run_multilayer_hubbard_camps

        # 1. Machine-precision Python <-> C++20 ED parity on Bilayer (3x2x2) & Trilayer (2x2x3)
        cases = [
            dict(lx=2, ly=2, n_layers=2, t=1.0, t_prime=-0.15, t_perp=1.2, U=8.0, J_perp=0.6, V_perp=0.25, V_intra=0.1, n_up=3, n_down=3),
            dict(lx=3, ly=2, n_layers=2, t=1.0, t_perp=0.25, U=8.0, J_perp=0.0, n_up=4, n_down=4),
            dict(lx=2, ly=1, n_layers=3, t=1.0, t_perp=0.7, U=6.0, J_perp=0.35, delta_eps_inner=-0.45, n_up=2, n_down=2),
        ]
        for cfg in cases:
            m = MultilayerHubbardModel(**cfg)
            compute_g = m.sector_dimension <= 50000
            r_py = m.exact_sector_ed(compute_gap=compute_g, compute_charge_gap=compute_g, use_cpp=False)
            r_cpp = m.exact_sector_ed(compute_gap=compute_g, compute_charge_gap=compute_g, use_cpp=True)
            self.assertEqual(r_cpp["backend"], "cpp20_eigen_multilayer_kronecker_lanczos")
            for k_sc in (
                "energy",
                "half_cut_entropy",
                "total_spin_s2",
                "mean_interlayer_rung_spin_corr",
                "mean_intralayer_nn_spin_corr",
                "pair_onsite_swave_nonlocal_sum",
                "pair_interlayer_nonlocal_nn_mean",
                "pair_interlayer_nonlocal_sum",
                "pair_intralayer_parallel_disjoint_mean",
                "pair_intralayer_perp_disjoint_mean",
            ):
                self.assertAlmostEqual(float(r_cpp[k_sc]), float(r_py[k_sc]), places=9, msg=f"{cfg} {k_sc}")
            if m.n_layers == 2:
                self.assertAlmostEqual(
                    float(r_cpp["pair_band_BA_interband_nonlocal_sum"]),
                    float(r_py["pair_band_BA_interband_nonlocal_sum"]),
                    places=9,
                )
            if compute_g and r_py["spin_gap"] is not None:
                self.assertAlmostEqual(float(r_cpp["spin_gap"]), float(r_py["spin_gap"]), places=9)
            if compute_g and r_py["charge_gap"] is not None:
                self.assertAlmostEqual(float(r_cpp["charge_gap"]), float(r_py["charge_gap"]), places=9)
            self.assertEqual(r_cpp["dominant_pairing_regime"], r_py["dominant_pairing_regime"])
            self.assertTrue(np.allclose(r_cpp["site_density"], r_py["site_density"], atol=1e-9))
            self.assertTrue(np.allclose(r_cpp["spin_corr_matrix"], r_py["spin_corr_matrix"], atol=1e-9))

        # 2. C++20 12-coset Z_2^F CAMPS: exact chi=1 (S_EE=0) dimer disentangling + 2x2x2 ED parity
        dimer = MultilayerHubbardModel(lx=2, ly=1, n_layers=2, t=0.0, t_perp=1.5, U=0.0, n_up=2, n_down=2)
        rc_dimer = run_multilayer_hubbard_camps(dimer, method="camps", chi_max=8, n_sweeps=6, use_cpp=True)
        rm_dimer = run_multilayer_hubbard_camps(dimer, method="mps", chi_max=8, n_sweeps=6, use_cpp=True)
        self.assertAlmostEqual(float(rc_dimer["energy"]), -6.0, places=9)
        self.assertLess(float(rc_dimer["mean_interlayer_bond_entropy"]), 1e-10)
        self.assertGreater(float(rm_dimer["mean_interlayer_bond_entropy"]), 0.68)

        bi_222 = MultilayerHubbardModel(lx=2, ly=2, n_layers=2, t=1.0, t_perp=1.2, U=6.0, J_perp=0.6, n_up=3, n_down=3)
        r_ed_222 = bi_222.exact_sector_ed(compute_gap=False, use_cpp=True)
        r_camps_cpp = run_multilayer_hubbard_camps(bi_222, method="camps", chi_max=36, n_sweeps=10, n_trials=2, use_cpp=True)
        self.assertLess(abs(float(r_camps_cpp["energy_per_spin"]) - float(r_ed_222["energy_per_spin"])), 5e-3)
        self.assertAlmostEqual(float(r_camps_cpp["fermion_parity_expectation"]), 1.0, delta=1e-5)

        # 3. Lock-free kamestm cooperative scan across J_perp via both C++ API and Lab scan_parameter
        sp_lab = SpinModelSpec(
            family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, t=1.0, t_perp=1.1, U=6.0, n_up=1, n_down=1
        )
        sc_lab = scan_parameter(sp_lab, "J_perp", [0.0, 0.5, 1.0], solvers=["camps"], chi_max=16, n_sweeps=6, n_trials=2, use_cpp=True)
        self.assertEqual(len(sc_lab["points"]), 3)
        self.assertEqual(sc_lab["points"][0]["runs"]["camps"]["certificate"]["backend_used"], "cpp20_kamestm_fermionic_camps")
        self.assertGreaterEqual(int(sc_lab["points"][0]["runs"]["camps"]["certificate"]["stm_commits"]), 3)

    def test_stm_run_handle_live_qmc_wavefront_and_krylov_snapshots(self):
        import threading

        # 1. Krylov Lanczos ED telemetry on 3x2x2 bilayer (dim = 245,025)
        h_ed = cpp.StmRunHandleCpp("ed_live", "multilayer_hubbard_2d", "ed")
        cpp.set_thread_run_handle(h_ed)
        try:
            m_bi = cpp.MultilayerHubbardCpp(3, 2, 2, False, False, 1.0, 0.0, 0.5, 8.0, 0.6, 0.0, 0.0, [0.0, 0.0], 0.0, 4, 4)
            obs_ed = m_bi.exact_sector_ed(compute_gap=False, compute_charge_gap=False, max_iter=120, tol=1e-11, seed=42)
        finally:
            cpp.clear_thread_run_handle()
        snap_ed = h_ed.snapshot_dict()
        self.assertEqual(snap_ed["kind"], "krylov_ed")
        self.assertEqual(int(snap_ed["sector_dim"]), 245025)
        self.assertGreater(int(snap_ed["lanczos_iter"]), 15)
        self.assertGreater(len(snap_ed["ritz_energies"]), 0)
        self.assertGreater(float(obs_ed["energy"]), -100.0)

        # 2. Causal-wavefront QMC live snapshot & cooperative mid-run request_stop()
        h_qmc = cpp.StmRunHandleCpp("qmc_live", "kitaev_honeycomb", "majorana_qmc")
        temps = np.geomspace(0.03, 1.5, 12)
        err_holder = []

        def _qmc_worker():
            cpp.set_thread_run_handle(h_qmc)
            try:
                eng_k = cpp.KitaevHoneycombCpp(6, 6, 1.0, 1.0, 1.0, 0.0)
                eng_k.thermodynamics_qmc_parallel(temps, n_therm=200, n_sweeps=1200, swap_interval=10, seed=42)
            except Exception as exc:
                err_holder.append(str(exc))
            finally:
                cpp.clear_thread_run_handle()

        th = threading.Thread(target=_qmc_worker)
        th.start()
        t0 = time.time()
        saw_wavefront = False
        while th.is_alive() and time.time() - t0 < 10.0:
            sq = h_qmc.snapshot_dict()
            if sq["kind"] == "qmc_parallel_tempering" and int(np.max(sq["swept_sweeps"])) > 0:
                saw_wavefront = True
                # definition: internal dense temperature ladder expands sparse requested grid (>= 12 replicas)
                self.assertGreaterEqual(int(sq["n_replicas"]), 12)
                h_qmc.request_stop()
                break
            time.sleep(0.005)
        th.join(timeout=10.0)
        self.assertFalse(th.is_alive())
        for e_msg in err_holder:
            self.assertIn("EQUIPOISE_JOB_STOPPED", e_msg)
        sq_end = h_qmc.snapshot_dict()
        self.assertEqual(sq_end["kind"], "qmc_parallel_tempering")
        self.assertEqual(len(sq_end["temperatures"]), int(sq_end["n_replicas"]))

    def test_cpp20_purification_metts_barthel_dynamics_and_stm(self):
        import threading
        from equipoise import (
            SpinModelSpec,
            exact_lehmann_dynamical_spin_correlations,
            run_finite_t_spin_dynamics,
            run_metts_thermodynamics,
            run_purification_thermodynamics,
        )
        from equipoise.stm import JobStoppedError, Root, RunNode, Snapshot, bind_run

        # 1. C++20 vs Python machine-precision parity on 1D U(1) Hauschild & 2D U(4) Hauschild Purification
        sp1d = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, J=1.2, boundary="open")
        temps = [30.0, 10.0, 4.0]
        p_cpp = run_purification_thermodynamics(sp1d, temps, chi_max=16, ancilla_gauge="hauschild_u1", use_cpp=True)
        p_py = run_purification_thermodynamics(sp1d, temps, chi_max=16, ancilla_gauge="hauschild_u1", use_cpp=False)
        self.assertEqual(p_cpp.backend_used, "cpp20_kamestm")
        self.assertEqual(p_py.backend_used, "python")
        self.assertTrue(np.allclose(p_cpp.internal_energy_per_site_meV, p_py.internal_energy_per_site_meV, atol=1e-10))
        self.assertTrue(np.allclose(p_cpp.chi_iso_emu_per_mol, p_py.chi_iso_emu_per_mol, atol=1e-10))
        self.assertTrue(np.allclose(p_cpp.entropy_J_per_mol_K, p_py.entropy_J_per_mol_K, atol=1e-9))

        sp2d = SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=-0.5, K=-3.0, Gamma=1.2)
        p2_cpp = run_purification_thermodynamics(sp2d, [50.0, 18.0], chi_max=16, ancilla_gauge="hauschild_u4", use_cpp=True)
        p2_py = run_purification_thermodynamics(sp2d, [50.0, 18.0], chi_max=16, ancilla_gauge="hauschild_u4", use_cpp=False)
        self.assertEqual(p2_cpp.backend_used, "cpp20_kamestm")
        self.assertTrue(np.allclose(p2_cpp.internal_energy_per_site_meV, p2_py.internal_energy_per_site_meV, atol=1e-10))
        self.assertTrue(np.allclose(p2_cpp.chi_iso_emu_per_mol, p2_py.chi_iso_emu_per_mol, atol=1e-10))

        # 2. C++20 vs Python seed-identical parity on Spin-1 METTS (d = 3 Wootters-Fields MUB collapse + CRN Kubo)
        sp_s1 = SpinModelSpec(family="spin1_haldane_chain", n_sites=4, J=1.0, D=1.2, boundary="open")
        m_cpp = run_metts_thermodynamics(sp_s1, [20.0, 8.0], chi_max=12, n_samples=10, n_warmup=2, seed=19, use_cpp=True)
        m_py = run_metts_thermodynamics(sp_s1, [20.0, 8.0], chi_max=12, n_samples=10, n_warmup=2, seed=19, use_cpp=False)
        self.assertEqual(m_cpp.backend_used, "cpp20_kamestm")
        self.assertTrue(np.allclose(m_cpp.internal_energy_per_site_meV, m_py.internal_energy_per_site_meV, atol=1e-10))
        self.assertTrue(np.allclose(m_cpp.chi_iso_emu_per_mol, m_py.chi_iso_emu_per_mol, atol=1e-10))

        # 3. C++20 parallel Barthel real-time TFD dynamics vs Python & exact Lehmann + SI NMR 1/T1
        sp_dyn = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, J=1.4, hz=0.2, boundary="open")
        w_grid = np.linspace(-8.0, 8.0, 161)
        ex_d = exact_lehmann_dynamical_spin_correlations(
            sp_dyn, [35.0, 12.0], omegas_meV=w_grid, t_max_meV_inv=4.0, dt_meV_inv=0.08,
            source_sites="all", nmr_isotope="63Cu", hyperfine_T_per_muB=2.0
        )
        d_cpp = run_finite_t_spin_dynamics(
            sp_dyn, [35.0, 12.0], method="barthel_tfd", omegas_meV=w_grid, t_max_meV_inv=4.0, dt_meV_inv=0.08,
            chi_cool=24, chi_dyn=32, source_sites="all", nmr_isotope="63Cu", hyperfine_T_per_muB=2.0, use_cpp=True
        )
        d_py = run_finite_t_spin_dynamics(
            sp_dyn, [35.0, 12.0], method="barthel_tfd", omegas_meV=w_grid, t_max_meV_inv=4.0, dt_meV_inv=0.08,
            chi_cool=24, chi_dyn=32, source_sites="all", nmr_isotope="63Cu", hyperfine_T_per_muB=2.0, use_cpp=False
        )
        self.assertEqual(d_cpp.backend_used, "cpp20_kamestm")
        self.assertLessEqual(int(np.max(d_cpp.max_bond_dim_used)), 32)
        self.assertLessEqual(int(np.max(d_py.max_bond_dim_used)), 32)
        err_cpp_ex = np.abs(d_cpp.wightman_spacetime - ex_d.wightman_spacetime)
        err_py_ex = np.abs(d_py.wightman_spacetime - ex_d.wightman_spacetime)
        err_cpp_py = np.abs(d_cpp.wightman_spacetime - d_py.wightman_spacetime)
        idx_ce = np.unravel_index(int(np.argmax(err_cpp_ex)), err_cpp_ex.shape)
        idx_cp = np.unravel_index(int(np.argmax(err_cpp_py)), err_cpp_py.shape)
        self.assertLess(
            float(err_cpp_ex[idx_ce]),
            5e-3,
            msg=f"max|cpp - exact|={float(err_cpp_ex[idx_ce]):.3e} at {idx_ce} "
                f"(cpp={d_cpp.wightman_spacetime[idx_ce]}, ex={ex_d.wightman_spacetime[idx_ce]})",
        )
        self.assertLess(float(np.max(err_py_ex)), 5e-3)
        self.assertLess(
            float(err_cpp_py[idx_cp]),
            5e-3,
            msg=f"max|cpp - py|={float(err_cpp_py[idx_cp]):.3e} at {idx_cp}",
        )
        self.assertTrue(np.allclose(d_cpp.nmr_inv_t1_s_inv, ex_d.nmr_inv_t1_s_inv, rtol=5e-3))

        shot_done = Snapshot(Root()["active"])
        self.assertEqual(shot_done.kind, "finite_temperature_dynamics")
        self.assertFalse(shot_done.provisional)
        self.assertTrue(np.all(np.isfinite(shot_done.nmr_inv_t1_s_inv)))

        # 4. Cooperative mid-run stop_job propagation into C++20 Purification worker threads
        stopped_ok = []

        def _purif_worker():
            try:
                sp_big = SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", K=-5.0, Gamma=2.0)
                run_purification_thermodynamics(sp_big, [40.0, 15.0, 5.0, 2.0], chi_max=28, use_cpp=True)
            except JobStoppedError:
                stopped_ok.append(True)

        th_p = threading.Thread(target=_purif_worker)
        th_p.start()
        t_start = time.time()
        while th_p.is_alive() and time.time() - t_start < 10.0:
            s_mid = Snapshot(Root()["active"])
            if s_mid.kind == "finite_temperature" and s_mid.solver == "purification" and s_mid.status == "running":
                self.assertTrue(s_mid.provisional)
                Root().active_run.request_stop()
                break
            time.sleep(0.005)
        th_p.join(timeout=10.0)
        self.assertFalse(th_p.is_alive())
        self.assertTrue(bool(stopped_ok))
        self.assertEqual(Snapshot(Root()["active"]).status, "stopped")

    def test_cpp20_full_3x3_off_diagonal_dynamics_and_d4_multilevel_cef_parity(self) -> None:
        from equipoise import (
            LocalMultipletExpansion,
            SpinModelSpec,
            run_finite_t_spin_dynamics,
            solve_single_ion,
        )

        # 1. C++20 vs Python exact bit-level parity on 3x3 off-diagonal S_{ab}(q, w; T) & tensorial NMR 1/T1
        sp_dm = SpinModelSpec(
            family="heisenberg_xyz_chain",
            l1=4,
            bc_x="open",
            Jx=1.2,
            Jy=0.7,
            Jz=1.5,
            Dm=(0.35, -0.25, 0.55),
            hz=0.4,
            hx=0.3,
        )
        a_hf = np.array([[2.2, 0.9, 0.4], [0.9, 1.8, -0.3], [0.4, -0.3, 2.5]], dtype=np.float64)
        w_grid = np.linspace(-8.0, 8.0, 121)
        dc = run_finite_t_spin_dynamics(
            sp_dm,
            [20.0, 8.0],
            method="barthel_tfd",
            omegas_meV=w_grid,
            t_max_meV_inv=2.4,
            dt_meV_inv=0.08,
            chi_cool=20,
            chi_dyn=24,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=a_hf,
            field_direction=(0.5, 0.3, 0.81240384),
            use_cpp=True,
        )
        dp = run_finite_t_spin_dynamics(
            sp_dm,
            [20.0, 8.0],
            method="barthel_tfd",
            omegas_meV=w_grid,
            t_max_meV_inv=2.4,
            dt_meV_inv=0.08,
            chi_cool=20,
            chi_dyn=24,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=a_hf,
            field_direction=(0.5, 0.3, 0.81240384),
            use_cpp=False,
        )
        self.assertEqual(dc.backend_used, "cpp20_kamestm")
        self.assertEqual(dp.backend_used, "python")
        self.assertTrue(np.allclose(dc.sqw_tensor, dp.sqw_tensor, atol=1.0e-10))
        self.assertTrue(np.allclose(dc.nmr_inv_t1_s_inv, dp.nmr_inv_t1_s_inv, rtol=1.0e-10))
        self.assertGreater(float(np.max(np.abs(dc.nmr_off_diagonal_t1_contribution_s_inv))), 50.0)

        # 2. C++20 vs Python parity on d_keep = 4 multi-level Yb3+ CEF Purification & 5-basis MUB METTS
        ion = solve_single_ion(
            {"shell": "4f13", "crystal_field": {"B40": 0.015, "B44": 0.075, "B20": -0.35}}
        )
        lme = LocalMultipletExpansion.from_angular_momentum_exchange(
            ion, keep=4, num_sites=3, bonds=[(0, 1, "nn"), (1, 2, "nn")], bond_j_tensors_meV={"nn": 0.25}
        )
        pc = lme.solve([40.0, 15.0], method="purification", chi_max=20, use_cpp=True)
        pp = lme.solve([40.0, 15.0], method="purification", chi_max=20, use_cpp=False)
        self.assertEqual(pc.backend_used, "cpp20_kamestm")
        self.assertEqual(pp.backend_used, "python")
        self.assertTrue(np.allclose(pc.internal_energy_per_site_meV, pp.internal_energy_per_site_meV, atol=1.0e-9))
        self.assertTrue(np.allclose(pc.chi_iso_emu_per_mol, pp.chi_iso_emu_per_mol, atol=1.0e-9))

        mc = lme.solve([30.0], method="metts", chi_max=12, n_samples=8, metts_n_warmup=2, seed=23, use_cpp=True)
        mp = lme.solve([30.0], method="metts", chi_max=12, n_samples=8, metts_n_warmup=2, seed=23, use_cpp=False)
        self.assertEqual(mc.backend_used, "cpp20_kamestm")
        self.assertTrue(np.allclose(mc.internal_energy_per_site_meV, mp.internal_energy_per_site_meV, atol=1.0e-9))
        self.assertTrue(np.allclose(mc.chi_iso_emu_per_mol, mp.chi_iso_emu_per_mol, atol=1.0e-9))

    def test_cpp20_bipartite_u1_sz_lanczos_reorth_3term_and_kagome36_parity(self) -> None:
        from equipoise import FrustratedSpin2DModel, SpinModelSpec, solve_magnetization_plateaus

        # 1. Exact parity between C++20 (both full-reorth and forced 3-term 2-pass) and Python U(1)_Sz ED
        # including complex out-of-plane Dzyaloshinskii-Moriya D_z != 0 and sublattice pinning
        mod = FrustratedSpin2DModel(
            "triangular_2d",
            cluster_preset="bernu_12",
            J=1.0,
            Jz=1.25,
            Dm=(0.0, 0.0, 0.22),
            pinning_field=0.04,
        )
        hz_act = [0.04 if int(mod.three_color_labels[s]) == 0 else 0.0 for s in range(12)]
        btups = [(b.u, b.v, b.j_xy, b.j_z, b.dm_vec[2]) for b in mod.bonds]
        for nd in (0, 2, 4, 6):
            r_py = mod.exact_u1_sector_ed(n_down=nd, include_zeeman=True, compute_gap=True, compute_correlations=True, use_cpp=False)
            r_cpp = mod.exact_u1_sector_ed(n_down=nd, include_zeeman=True, compute_gap=True, compute_correlations=True, use_cpp=True)
            r_3t = cpp.u1_sz_sector_lanczos(
                12, nd, hz_act, btups, k_lowest=2, compute_local_sz=True, compute_szz=True, full_reorth_max_dim=140
            )
            self.assertAlmostEqual(float(r_cpp["energy"]), float(r_py["energy"]), places=11)
            self.assertAlmostEqual(float(r_3t["energy"]), float(r_py["energy"]), places=11)
            self.assertTrue(np.allclose(r_cpp["local_sz"], r_py["local_sz"], atol=1.0e-8))
            self.assertTrue(np.allclose(r_3t["local_sz_active"], r_py["local_sz"], atol=1.0e-7))
            self.assertTrue(np.allclose(r_cpp["szz_corr_matrix"], r_py["szz_corr_matrix"], atol=1.0e-8))

        # 2. C++20 vs Python convex-hull plateau parity on 36-site D_6 Kagome (`kagome_36`, n_down = 0..5)
        sp36 = SpinModelSpec(family="kagome_2d", cluster_preset="kagome_36", J=1.0, Jz=1.1)
        p_cpp = solve_magnetization_plateaus(sp36, max_n_down=5, compute_correlations_on_hull=False, use_cpp=True)
        p_py = solve_magnetization_plateaus(sp36, max_n_down=5, compute_correlations_on_hull=False, use_cpp=False)
        for s_c, s_p in zip(p_cpp.sectors, p_py.sectors):
            self.assertAlmostEqual(float(s_c["energy_zero_field"]), float(s_p["energy_zero_field"]), places=10)

    def test_cpp20_spin_ice_deterministic_cmc_wavefront_parity(self) -> None:
        import math
        from equipoise import PyrochloreSpinIceModel

        b111 = (0.12 / math.sqrt(3.0), 0.12 / math.sqrt(3.0), 0.12 / math.sqrt(3.0))
        mod = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", field_tesla=b111)
        t_grid = [25.0, 6.0, 1.8, 0.55, 0.20]
        r_stm = mod.run_cmc(t_grid, n_therm=40, n_meas=100, chunk_sweeps=5, loop_moves_per_sweep=3, use_stm_wavefront=True, use_cpp=True, seed=98765)
        r_sync = mod.run_cmc(t_grid, n_therm=40, n_meas=100, chunk_sweeps=5, loop_moves_per_sweep=3, use_stm_wavefront=False, use_cpp=True, seed=98765)
        r_py = mod.run_cmc(t_grid, n_therm=40, n_meas=100, chunk_sweeps=5, loop_moves_per_sweep=3, use_cpp=False, seed=98765)

        self.assertEqual(r_stm["backend"], "cpp20_kamestm_causal_wavefront_spin_ice_cmc")
        self.assertGreater(r_stm["stm_commits"], 0)
        self.assertEqual(r_stm["total_single_flips"], r_sync["total_single_flips"])
        self.assertEqual(r_stm["total_bkl_jumps"], r_sync["total_bkl_jumps"])
        self.assertEqual(r_stm["total_loop_accepts"], r_sync["total_loop_accepts"])
        self.assertEqual(r_stm["final_low_T_sigma"], r_py["final_low_T_sigma"])
        self.assertTrue(np.allclose(r_stm["energy_per_spin_K"], r_sync["energy_per_spin_K"], atol=1.0e-14))
        self.assertTrue(np.allclose(r_stm["energy_per_spin_K"], r_py["energy_per_spin_K"], atol=1.0e-13))

    def test_cpp20_flex_multiorbital_3d_diis_gap_and_kamestm_scan_parity(self) -> None:
        import equipoise as eq
        from equipoise import fluctuation_flex as ff
        from equipoise import fluctuation_flex_gap as fg
        from equipoise import fluctuation_pairing as fp
        from equipoise.abinitio import rotate_four_index_coulomb_tensor

        # 1. 2D 2-orbital complex-gauge site + inter-site V(q) on non-power-of-2 mesh (nk=6, n_freq=24 -> nt=48 Bluestein)
        blocks_2d = {
            (0, 0, 0): [[0.3, 0.15], [0.15, -0.4]],
            (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
            (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
            (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]],
            (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]],
        }
        keys_2d = sorted(blocks_2d)
        wtb_base = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(keys_2d, dtype=np.int64),
            ndegen=np.ones(len(keys_2d), dtype=np.int64),
            h_r_meV=np.array([blocks_2d[k] for k in keys_2d], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )
        th = 0.37
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, np.exp(0.6j)])
        wtb_2d = wtb_base.apply_local_orbital_gauge({0: rot})
        t4_rot = rotate_four_index_coulomb_tensor(eq.build_kanamori_four_index_tensor(2, 1.4, 0.22), rot)
        kern_2d = fp.with_intersite_terms(
            fp.local_interaction_kernel([0, 0], {0: t4_rot}),
            density_bonds=[(0, 0, (1, 0), 0.12), (1, 1, (0, 1), 0.08)],
        )

        r_cpp = ff.run_flex(wtb_2d, kern_2d, kT=0.25, density=1.6, nk=6, n_freq=24, tol=1.0e-9, use_cpp=True)
        r_py = ff.run_flex(wtb_2d, kern_2d, kT=0.25, density=1.6, nk=6, n_freq=24, tol=1.0e-9, use_cpp=False)
        self.assertEqual(r_cpp.backend_used, "cpp20_kamestm")
        self.assertEqual(r_py.backend_used, "python")
        self.assertEqual(r_cpp.iterations, r_py.iterations)
        self.assertAlmostEqual(r_cpp.mu, r_py.mu, places=11)
        self.assertAlmostEqual(r_cpp.alpha_spin, r_py.alpha_spin, places=11)
        self.assertAlmostEqual(r_cpp.alpha_charge, r_py.alpha_charge, places=11)
        self.assertTrue(np.allclose(r_cpp.sigma, r_py.sigma, atol=1.0e-10))
        self.assertTrue(np.allclose(r_cpp.green, r_py.green, atol=1.0e-10))
        self.assertTrue(np.allclose(r_cpp.x0, r_py.x0, atol=1.0e-10))
        self.assertTrue(np.allclose(r_cpp.x0_jump, r_py.x0_jump, atol=1.0e-11))
        aud_cpp = ff.audit_flex(r_cpp)
        self.assertTrue(aud_cpp["passed"], aud_cpp)
        self.assertLess(aud_cpp["matsubara_symmetry_error_at_cutoff"], 1.0e-10)

        for ch, vert in (("singlet", "dynamic"), ("triplet", "dynamic"), ("singlet", "static")):
            g_cpp = fg.solve_flex_gap(r_cpp, channel=ch, vertex=vert, n_eig=3, tol=1.0e-9, use_cpp=True)
            g_py = fg.solve_flex_gap(r_py, channel=ch, vertex=vert, n_eig=3, tol=1.0e-9, use_cpp=False)
            self.assertEqual(g_cpp.backend_used, "cpp20_kamestm")
            self.assertEqual(g_py.backend_used, "python")
            self.assertTrue(g_cpp.converged)
            self.assertTrue(np.allclose(g_cpp.eigenvalues, g_py.eigenvalues, atol=1.0e-9))
            self.assertTrue(np.allclose(g_cpp.frequency_parity, g_py.frequency_parity, atol=1.0e-8))

        # 2. Genuine 3D kz-dispersive 2-sublattice lattice (nk=(4, 4, 3)) + DIIS acceleration
        blocks_3d = {
            (0, 0, 0): [[0.2, -0.45], [-0.45, -0.1]],
            (1, 0, 0): [[-0.9, 0.0], [0.0, -0.7]],
            (-1, 0, 0): [[-0.9, 0.0], [0.0, -0.7]],
            (0, 1, 0): [[-0.9, 0.0], [0.0, -0.7]],
            (0, -1, 0): [[-0.9, 0.0], [0.0, -0.7]],
            (0, 0, 1): [[-0.35, -0.15], [-0.15, -0.25]],
            (0, 0, -1): [[-0.35, -0.15], [-0.15, -0.25]],
        }
        keys_3d = sorted(blocks_3d)
        wtb_3d = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(keys_3d, dtype=np.int64),
            ndegen=np.ones(len(keys_3d), dtype=np.int64),
            h_r_meV=np.array([blocks_3d[k] for k in keys_3d], dtype=np.complex128),
            orbital_site_indices=[0, 1],
            orbital_labels=["s0", "s1"],
        )
        kern_3d = fp.hubbard_kernel([0, 1], [1.8, 1.5])
        r3_cpp = ff.run_flex(wtb_3d, kern_3d, kT=0.25, density=1.75, nk=(4, 4, 3), n_freq=20, tol=1.0e-8, use_cpp=True)
        r3_py = ff.run_flex(wtb_3d, kern_3d, kT=0.25, density=1.75, nk=(4, 4, 3), n_freq=20, tol=1.0e-8, use_cpp=False)
        r3_diis = ff.run_flex(wtb_3d, kern_3d, kT=0.25, density=1.75, nk=(4, 4, 3), n_freq=20, tol=1.0e-8, diis_history=5, use_cpp=True)
        self.assertTrue(np.allclose(r3_cpp.sigma, r3_py.sigma, atol=1.0e-10))
        self.assertAlmostEqual(r3_diis.mu, r3_cpp.mu, places=7)
        self.assertAlmostEqual(r3_diis.alpha_spin, r3_cpp.alpha_spin, places=7)
        self.assertTrue(ff.audit_flex(r3_diis)["passed"])
        g3_cpp = fg.solve_flex_gap(r3_cpp, n_eig=2, tol=1.0e-8, use_cpp=True)
        g3_py = fg.solve_flex_gap(r3_py, n_eig=2, tol=1.0e-8, use_cpp=False)
        self.assertTrue(np.allclose(g3_cpp.eigenvalues, g3_py.eigenvalues, atol=1.0e-8))

        # 3. Lock-free kamestm cooperative multi-point cooling scan with live dynamic gap eigenvalues
        t_scan = [0.35, 0.28, 0.22, 0.18]
        sc_cpp = ff.scan_flex_parameter_stm(
            wtb_base,
            fp.kanamori_kernel([0, 0], 1.3, 0.2),
            "kT",
            t_scan,
            density=1.6,
            nk=6,
            n_freq=20,
            tol=1.0e-7,
            diis_history=5,
            coop_rounds=1,
            solve_gap=True,
            gap_n_eig=2,
            gap_tol=1.0e-7,
            use_cpp=True,
        )
        sc_py = ff.scan_flex_parameter_stm(
            wtb_base,
            fp.kanamori_kernel([0, 0], 1.3, 0.2),
            "kT",
            t_scan,
            density=1.6,
            nk=6,
            n_freq=20,
            tol=1.0e-7,
            diis_history=5,
            coop_rounds=1,
            solve_gap=True,
            gap_n_eig=2,
            gap_tol=1.0e-7,
            use_cpp=False,
        )
        self.assertEqual(sc_cpp["backend"], "cpp20_kamestm")
        self.assertGreaterEqual(sc_cpp["stm_commits"], len(t_scan))
        for p_c, p_p in zip(sc_cpp["points"], sc_py["points"]):
            self.assertTrue(p_c["converged"])
            self.assertTrue(p_c["gap_converged"])
            self.assertAlmostEqual(float(p_c["mu"]), float(p_p["mu"]), places=6)
            self.assertAlmostEqual(float(p_c["alpha_spin"]), float(p_p["alpha_spin"]), places=6)
            self.assertTrue(np.allclose(p_c["gap_eigenvalues"], p_p["gap_eigenvalues"], atol=1.0e-5))

        # 4. Integrated C++20 single-loop Hartree-Fock + FLEX & kamestm HF continuation scan
        from equipoise import fluctuation_flex_hf as fh

        hf_cpp = fh.run_flex_hartree_fock(
            wtb_2d, kern_2d, kT=0.25, density=1.6, nk=6, n_freq=24,
            mode="relative", dynamic=True, tol=1.0e-9, hf_tol=1.0e-9, diis_history=5, use_cpp=True,
        )
        hf_py = fh.run_flex_hartree_fock(
            wtb_2d, kern_2d, kT=0.25, density=1.6, nk=6, n_freq=24,
            mode="relative", dynamic=True, tol=1.0e-9, hf_tol=1.0e-9, use_cpp=False,
        )
        self.assertEqual(hf_cpp.backend_used, "cpp20_kamestm")
        self.assertTrue(hf_cpp.converged and hf_py.converged)
        self.assertTrue(ff.audit_flex(hf_cpp.flex)["passed"])
        self.assertTrue(np.allclose(hf_cpp.sigma_static, hf_py.sigma_static, atol=5.0e-8))
        self.assertTrue(np.allclose(hf_cpp.density_matrix, hf_py.density_matrix, atol=5.0e-8))
        self.assertTrue(np.allclose(hf_cpp.flex.sigma, hf_py.flex.sigma, atol=5.0e-8))

        sc_hf_cpp = ff.scan_flex_parameter_stm(
            wtb_3d, kern_3d, "kT", [0.32, 0.25, 0.20],
            density=1.75, nk=(4, 4, 3), n_freq=18, tol=1.0e-7, hf_tol=1.0e-7,
            hf_mode="relative", dynamic=True, diis_history=5, coop_rounds=1,
            solve_gap=True, gap_n_eig=2, gap_tol=1.0e-7, use_cpp=True,
        )
        sc_hf_py = ff.scan_flex_parameter_stm(
            wtb_3d, kern_3d, "kT", [0.32, 0.25, 0.20],
            density=1.75, nk=(4, 4, 3), n_freq=18, tol=1.0e-7, hf_tol=1.0e-7,
            hf_mode="relative", dynamic=True, diis_history=5, coop_rounds=1,
            solve_gap=True, gap_n_eig=2, gap_tol=1.0e-7, use_cpp=False,
        )
        for p_c, p_p in zip(sc_hf_cpp["points"], sc_hf_py["points"]):
            self.assertTrue(p_c["converged"] and p_p["converged"])
            self.assertTrue(np.allclose(p_c["sigma_static"], p_p["sigma_static"], atol=1.0e-5))
            self.assertTrue(np.allclose(p_c["gap_eigenvalues"], p_p["gap_eigenvalues"], atol=2.0e-5))

    def test_cpp20_flex_hartree_fock_modes_iteration_limits_and_warm_start(self):
        import equipoise as eq
        from equipoise import fluctuation_flex as ff
        from equipoise import fluctuation_flex_hf as fh
        from equipoise import fluctuation_pairing as fp

        # two orbitals on one site with an on-site hybridization: the static self-energy has an off-diagonal part
        hop_x = np.array([[-1.0, 0.1], [0.1, -0.6]])
        hop_y = np.array([[-0.8, -0.1], [-0.1, -0.5]])
        blocks = {(0, 0, 0): np.array([[0.2, 0.15], [0.15, -0.3]]), (1, 0, 0): hop_x, (-1, 0, 0): hop_x.T, (0, 1, 0): hop_y, (0, -1, 0): hop_y.T}
        keys = sorted(blocks)
        wtb = eq.WannierTightBinding(
            num_wann=2, r_vectors=np.array(keys, dtype=np.int64), ndegen=np.ones(len(keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"],
        )
        # J != U / 5, so that the orbital-diagonal Hartree-Fock shift is not uniform; plus an in-plane V
        kern = fp.with_intersite_terms(fp.kanamori_kernel([0, 0], 1.0, 0.1), density_bonds=[(0, 0, (1, 0), 0.1), (1, 1, (0, 1), 0.07), (0, 1, (1, 0), 0.05)])
        kw = dict(kT=0.25, density=1.6, nk=6, n_freq=24, tol=1.0e-9, hf_tol=1.0e-9, hf_max_iter=300)

        for mode in ("full", "relative"):
            for dynamic in (True, False):
                for diis in (0, 5):
                    r_py = fh.run_flex_hartree_fock(wtb, kern, mode=mode, dynamic=dynamic, use_cpp=False, **kw)
                    r_cpp = fh.run_flex_hartree_fock(wtb, kern, mode=mode, dynamic=dynamic, diis_history=diis, use_cpp=True, **kw)
                    tag = (mode, dynamic, diis)
                    self.assertEqual(r_cpp.backend_used, "cpp20_kamestm", tag)
                    self.assertTrue(r_py.converged and r_cpp.converged, tag)
                    self.assertLess(float(np.max(np.abs(r_cpp.sigma_static - r_py.sigma_static))), 5.0e-8, tag)
                    self.assertLess(float(np.max(np.abs(r_cpp.density_matrix - r_py.density_matrix))), 5.0e-8, tag)
                    self.assertLess(float(np.max(np.abs(r_cpp.flex.sigma - r_py.flex.sigma))), 5.0e-8, tag)
                    self.assertAlmostEqual(r_cpp.flex.alpha_charge, r_py.flex.alpha_charge, places=7)
                    if mode == "full":  # the comparison is not vacuous: a large, orbital-dependent, off-diagonal shift
                        hf = r_cpp.sigma_static
                        self.assertGreater(abs(hf[0, 0].real - hf[1, 1].real), 1.0e-2, tag)
                        self.assertGreater(abs(hf[0, 1]), 1.0e-3, tag)
                    elif dynamic:
                        self.assertGreater(float(np.max(np.abs(r_cpp.sigma_static))), 1.0e-4, tag)

        # `max_iter` limits the joint loop per ramp stage; the unconverged state is flagged and self-consistent in its labels
        ref = fh.run_flex_hartree_fock(wtb, kern, mode="full", use_cpp=True, **kw)
        cut = fh.run_flex_hartree_fock(wtb, kern, mode="full", use_cpp=True, max_iter=3, ramp=(0.5, 1.0), **kw)
        self.assertFalse(cut.converged)
        self.assertLessEqual(cut.iterations, 3)
        self.assertAlmostEqual(cut.history[-1]["fraction"], 0.5, places=12)
        # Stoner factor of the returned bubble with the interaction fraction that was reached, not the full one
        stat = 0.5 * (cut.flex.x0[0] + np.conj(np.swapaxes(cut.flex.x0[0], -1, -2)))
        a_half = fp.stoner_factors(stat, kern.scaled(0.5))[0]
        a_full = fp.stoner_factors(stat, kern)[0]
        self.assertAlmostEqual(cut.flex.alpha_spin, float(a_half), places=8)
        self.assertGreater(abs(float(a_full) - float(a_half)), 1.0e-2)
        plain_cut = ff.run_flex(wtb, kern, kT=0.25, density=1.6, nk=6, n_freq=24, tol=1.0e-9, max_iter=3, ramp=(0.5, 1.0), use_cpp=True)
        self.assertFalse(plain_cut.converged)
        self.assertLessEqual(plain_cut.iterations, 3)

        # warm start from the converged solution: converges at once and to the same state
        warm = fh.run_flex_hartree_fock(
            wtb, kern, mode="full", use_cpp=True, initial_sigma=ref.flex.sigma, initial_mu=ref.flex.mu, initial_sigma_static=ref.sigma_static, **kw
        )
        self.assertTrue(warm.converged and warm.warm_started)
        self.assertLessEqual(warm.iterations, 3)
        self.assertLess(float(np.max(np.abs(warm.sigma_static - ref.sigma_static))), 1.0e-8)
        self.assertLess(float(np.max(np.abs(warm.flex.sigma - ref.flex.sigma))), 1.0e-8)

    def test_cpp20_lattice_graph_camps_ed_wannier_cluster_and_kamestm_parity(self):
        import equipoise as eq
        from equipoise import fluctuation_pairing as fp

        # 1. Arbitrary frustrated spin graph: Maple-Leaf exact dimer phase + Breathing Kagome with DM & transverse Bx
        ml = eq.CrystalSpinGraph.maple_leaf_2d(1, 1, J_dimer=2.0, J_tri=0.4, J_hex=0.4, optimize_1d_ordering=True)
        r_ml = ml.run_camps(method="camps", chi_max=16, n_sweeps=6, n_trials=2, compute_spin_corr=True, use_cpp=True)
        self.assertEqual(r_ml["backend"], "cpp20_eigen_20coset_spin_graph_camps")
        self.assertAlmostEqual(r_ml["energy_per_spin"], -0.375 * 2.0, places=6)
        self.assertLess(r_ml["energy_variance"], 1.0e-8)

        bk = eq.CrystalSpinGraph.breathing_kagome_2d(
            1, 2, J_up=1.0, J_down=0.45, Dm_z=0.18, B_field=(0.25, 0.0, 0.35), bc_x="open", bc_y="open", optimize_1d_ordering=True
        )
        ed_bk = eq.run_experiment(bk.to_spec(), solver="ed")
        ca_bk = bk.run_camps(method="camps", chi_max=28, n_sweeps=8, n_trials=2, compute_magic=True, use_cpp=True)
        self.assertAlmostEqual(ca_bk["energy"], ed_bk["observables"]["energy"], places=6)
        self.assertTrue(np.isfinite(ca_bk["magic_m2"]))

        bx_vals = [0.0, 0.25, 0.5, 0.75]
        sc_spin = eq.scan_parameter(bk.to_spec(), "Bx", bx_vals, solvers=("camps",), chi_max=20, n_sweeps=6, n_trials=2, use_cpp=True)
        self.assertEqual(sc_spin["points"][0]["runs"]["camps"]["certificate"]["backend_used"], "cpp20_kamestm_spin_graph_camps")
        self.assertGreaterEqual(sc_spin["points"][0]["runs"]["camps"]["certificate"]["stm_commits"], len(bx_vals))

        # 2. Multi-orbital Kanamori & RCM-reordered Kagome Hubbard: C++20 Kronecker ED vs Python ED + C++20 12-coset CAMPS
        fg_kag = eq.FermionGraphModel.kagome_hubbard(1, 2, t=1.0, U=4.0, V=0.3, n_up=3, n_down=3, bc_x="open", bc_y="open", optimize_1d_ordering=True)
        ed_cpp = fg_kag.exact_sector_ed(compute_gap=True, compute_charge_gap=True, compute_pair_corr=True, use_cpp=True)
        ed_py = fg_kag.exact_sector_ed(compute_gap=True, compute_charge_gap=True, use_cpp=False)
        self.assertEqual(ed_cpp["backend"], "cpp20_eigen_kronecker_fermion_graph_lanczos")
        self.assertAlmostEqual(ed_cpp["energy"], ed_py["energy"], places=11)
        self.assertAlmostEqual(ed_cpp["gap"], ed_py["gap"], places=10)
        self.assertAlmostEqual(ed_cpp["spin_gap"], ed_py["spin_gap"], places=10)
        self.assertAlmostEqual(ed_cpp["mott_charge_gap"], ed_py["mott_charge_gap"], places=10)
        self.assertAlmostEqual(ed_cpp["total_spin_s2"], ed_py["total_spin_s2"], places=10)
        self.assertTrue(np.allclose(ed_cpp["orbital_occupancies"], ed_py["orbital_occupancies"], atol=1.0e-10))
        self.assertTrue(np.allclose(ed_cpp["natural_orbital_occupancies"], ed_py["natural_orbital_occupancies"], atol=1.0e-10))

        # Non-interacting Wick-subtracted s-wave pair correlation matrix must vanish identically
        fg_free = eq.FermionGraphModel.kagome_hubbard(1, 2, t=1.0, U=0.0, V=0.0, n_up=2, n_down=2, bc_x="open", bc_y="open")
        ed_free = fg_free.exact_sector_ed(compute_gap=False, compute_pair_corr=True, use_cpp=True)
        self.assertLess(np.max(np.abs(ed_free["pair_onsite_swave_conn_matrix"])), 1.0e-12)

        # 3. WannierTightBinding + InteractionKernel -> FermionGraphModel.from_wannier_cluster bridge (Kanamori & Complex Hopping)
        phi = 0.32
        ep = complex(np.cos(phi), np.sin(phi))
        blocks_kan = {
            (0, 0, 0): [[0.0, 0.0], [0.0, 0.25]],
            (1, 0, 0): [[-1.0 * ep, -0.2], [-0.2, -0.5 * np.conj(ep)]],
            (-1, 0, 0): [[-1.0 * np.conj(ep), -0.2], [-0.2, -0.5 * ep]],
        }
        r_keys = sorted(blocks_kan)
        wtb_kan = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(r_keys, dtype=np.int64),
            ndegen=np.ones(len(r_keys), dtype=np.int64),
            h_r_meV=np.array([blocks_kan[k] for k in r_keys], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["eg1", "eg2"],
        )
        kern_kan = fp.with_intersite_terms(
            fp.kanamori_kernel([0, 0], 4.2, 0.45),
            exchange_bonds=[(0, 0, (1, 0), 0.3)],
            density_bonds=[(1, 1, (1, 0), 0.2)],
            exchange_origin="independent_exchange",
        )
        fg_w = eq.FermionGraphModel.from_wannier_cluster(wtb_kan, kern_kan, shape=(2,), bc="open", density=2.0)
        self.assertTrue(fg_w.has_complex_hoppings)
        ed_w = fg_w.exact_sector_ed(compute_gap=True, compute_pair_corr=True, use_cpp=True)
        ca_w = fg_w.run_camps(method="camps", chi_max=32, n_sweeps=8, n_trials=2, compute_pair_corr=True, use_cpp=True)
        self.assertEqual(ca_w["backend"], "cpp20_eigen_12coset_fermion_graph_camps")
        self.assertAlmostEqual(ca_w["energy"], ed_w["energy"], places=5)
        self.assertTrue(np.allclose(ca_w["spin_corr_matrix"], ed_w["spin_corr_matrix"], atol=1.0e-3))

        # 4. kamestm cooperative multi-point interaction scan on custom_fermion_lattice
        fg_kan2 = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=2, t_a=1.0, t_b=0.5, t_ab=0.2, U_a=4.0, U_b=4.0, U_interorb=None, kanamori_J_H=0.4, delta_cf=0.2, n_up=2, n_down=2
        )
        u_vals = [1.0, 2.5, 4.0, 5.5]
        sc_fg = eq.scan_parameter(fg_kan2.to_spec(), "U", u_vals, solvers=("camps",), chi_max=28, n_sweeps=7, n_trials=2, use_cpp=True)
        self.assertEqual(sc_fg["points"][0]["runs"]["camps"]["certificate"]["backend_used"], "cpp20_kamestm_fermion_graph_camps")
        self.assertGreaterEqual(sc_fg["points"][0]["runs"]["camps"]["certificate"]["stm_commits"], len(u_vals))
        for u_v, pt in zip(u_vals, sc_fg["points"]):
            ref_ed = eq.run_experiment(fg_kan2.to_spec().with_param("U", u_v), solver="ed", use_cpp=True)
            self.assertAlmostEqual(pt["runs"]["camps"]["observables"]["energy"], ref_ed["observables"]["energy"], places=5)

        # 5. Thread cap, uncomputed variance None, large onsite potential sector lock, degenerate ED gap, and worker exception safety
        import equipoise_cpp as _ecpp
        from equipoise import fluctuation_flex as ff

        _ecpp.set_max_threads(1)
        try:
            self.assertEqual(int(_ecpp.get_effective_threads()), 1)
            no_var = fg_kan2.run_camps(method="camps", chi_max=16, n_sweeps=4, n_trials=1, compute_variance=False, use_cpp=True)
            self.assertIsNone(no_var["energy_variance"])

            # Large crystal-field splitting (Delta eps = 24) with small U = 0.2 must stay locked in (n_up=2, n_down=2)
            fg_cf = eq.FermionGraphModel(
                4,
                [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
                U=0.2,
                onsite_potentials=[-12.0, -12.0, 12.0, 12.0],
                n_up=2,
                n_down=2,
            )
            ed_cf = fg_cf.exact_sector_ed(compute_gap=False, use_cpp=True)
            ca_cf = fg_cf.run_camps(method="camps", chi_max=20, n_sweeps=6, n_trials=2, use_cpp=True)
            self.assertAlmostEqual(ca_cf["n_elec_expectation"], 4.0, places=5)
            self.assertAlmostEqual(ca_cf["energy"], ed_cf["energy"], places=5)

            # Degenerate ground state on dim > 64 sector (8 orbitals, 4 decoupled identical dimers at 1/4 filling: (2, 2), dim = 28^2 = 784)
            fg_deg = eq.FermionGraphModel(
                8,
                [(0, 1, 1.0), (2, 3, 1.0), (4, 5, 1.0), (6, 7, 1.0)],
                U=0.0,
                n_up=2,
                n_down=1,
            )
            ed_deg = fg_deg.exact_sector_ed(compute_gap=True, use_cpp=True)
            self.assertGreater(ed_deg["sector_dimension"], 64)
            self.assertAlmostEqual(ed_deg["gap"], 0.0, places=9)

            # Invalid kT <= 0 in scan_flex_parameter_stm and invalid gap_vertex inside C++ worker threads must raise ValueError cleanly (never std::terminate)
            with self.assertRaises(ValueError):
                ff.scan_flex_parameter_stm(wtb_kan, fp.kanamori_kernel([0, 0], 1.0, 0.1), "kT", [0.2, 0.0], density=1.5, nk=4, n_freq=8, use_cpp=True)
        finally:
            _ecpp.set_max_threads(0)
        with self.assertRaises(ValueError):
            ff.scan_flex_parameter_stm(
                wtb_kan,
                fp.kanamori_kernel([0, 0], 0.8, 0.1),
                "kT",
                [0.35, 0.28],
                density=1.5,
                nk=4,
                n_freq=8,
                solve_gap=True,
                gap_vertex="invalid_vertex_mode",
                use_cpp=True,
            )

    def test_cpp20_dmft_impurity_cdmft_and_nb6_kamestm_parity(self) -> None:
        import equipoise as eq

        # 1. General asymmetric Anderson impurity (hz_imp != 0) exact Lehmann parity: C++20 vs pure Python
        temps = [1.8, 9.0, 35.0]
        eb = [-1.35, -0.32, 0.41, 1.28]
        vb = [0.34, 0.48, 0.44, 0.31]
        imp_cpp = eq.solve_finite_t_anderson_impurity(
            temps,
            U_f_meV=3.8,
            eps_f_meV=-1.55,
            mu_meV=0.15,
            hz_imp_meV=0.25,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            n_matsubara=48,
            use_cpp=True,
        )
        imp_py = eq.solve_finite_t_anderson_impurity(
            temps,
            U_f_meV=3.8,
            eps_f_meV=-1.55,
            mu_meV=0.15,
            hz_imp_meV=0.25,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            n_matsubara=48,
            use_cpp=False,
        )
        np.testing.assert_allclose(imp_cpp.greens_f_matsubara, imp_py.greens_f_matsubara, atol=1.0e-12)
        np.testing.assert_allclose(imp_cpp.self_energy_matsubara_meV, imp_py.self_energy_matsubara_meV, atol=1.0e-10)
        np.testing.assert_allclose(imp_cpp.greens_f_retarded, imp_py.greens_f_retarded, atol=1.0e-12)
        np.testing.assert_allclose(imp_cpp.greens_f_tau, imp_py.greens_f_tau, atol=1.0e-12)
        np.testing.assert_allclose(imp_cpp.impurity_occupancy, imp_py.impurity_occupancy, atol=1.0e-12)
        np.testing.assert_allclose(imp_cpp.impurity_double_occupancy, imp_py.impurity_double_occupancy, atol=1.0e-12)
        np.testing.assert_allclose(
            imp_cpp.chi_f_local_kubo_emu_per_mol, imp_py.chi_f_local_kubo_emu_per_mol, rtol=1.0e-11, atol=1.0e-12
        )
        np.testing.assert_allclose(
            imp_cpp.chi_imp_incremental_emu_per_mol, imp_py.chi_imp_incremental_emu_per_mol, rtol=1.0e-11, atol=1.0e-12
        )

        # Two-sector C++20 FTLM agrees with exact Lehmann within Jackknife uncertainty
        imp_ftlm = eq.solve_finite_t_anderson_impurity(
            [8.0],
            U_f_meV=3.6,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            method="sector_ftlm",
            compute_susceptibility=False,
            exact_sector_dim_cutoff=4,
            krylov_dim=28,
            n_samples_per_sector=14,
            n_deflate=3,
            n_matsubara=24,
            seed=23,
            use_cpp=True,
        )
        imp_ex8 = eq.solve_finite_t_anderson_impurity(
            [8.0],
            U_f_meV=3.6,
            bath_geometry="star",
            bath_energies_meV=eb,
            bath_hybridizations_meV=vb,
            method="exact_sector_lehmann",
            compute_susceptibility=False,
            n_matsubara=24,
            use_cpp=True,
        )
        self.assertFalse(imp_ftlm.is_exact)
        diff_ft = np.abs(imp_ftlm.greens_f_matsubara[0] - imp_ex8.greens_f_matsubara[0])
        tol_ft = np.maximum(3.0e-3, 4.5 * imp_ftlm.greens_matsubara_err[0])
        self.assertTrue(np.all(diff_ft <= tol_ft))

        # 2. Single-site ED-DMFT parity (Bethe & doped 2D square) + fast N_b = 6 (4^7 = 16,384 states/iter)
        d_cpp = eq.run_ed_dmft(U_meV=2.4, t_meV=1.0, temperature_K=1.5, lattice="bethe", n_bath=4, tol_meV=1.0e-6, use_cpp=True)
        d_py = eq.run_ed_dmft(U_meV=2.4, t_meV=1.0, temperature_K=1.5, lattice="bethe", n_bath=4, tol_meV=1.0e-6, use_cpp=False)
        self.assertTrue(d_cpp.converged)
        self.assertEqual(d_cpp.phase_diagnosis, d_py.phase_diagnosis)
        self.assertAlmostEqual(d_cpp.quasiparticle_weight_z, d_py.quasiparticle_weight_z, delta=2.0e-3)
        self.assertAlmostEqual(d_cpp.double_occupancy, d_py.double_occupancy, delta=1.0e-3)
        self.assertAlmostEqual(d_cpp.chi_local_kubo_emu_per_mol, d_py.chi_local_kubo_emu_per_mol, delta=2.0e-3)

        # N_b = 6 (4^7 = 16,384 states per iteration; > 10 min in pure Python, tens of seconds in C++20)
        d_nb6 = eq.run_ed_dmft(
            U_meV=2.4,
            t_meV=1.0,
            temperature_K=1.5,
            lattice="bethe",
            n_bath=6,
            allow_large_bath=True,
            max_iter=25,
            tol_meV=2.0e-4,
            use_cpp=True,
        )
        self.assertTrue(d_nb6.converged)
        self.assertEqual(d_nb6.phase_diagnosis, "correlated_fermi_liquid")
        self.assertLess(d_nb6.gloc_gimp_matsubara_max_diff, 1.0e-3)

        # 3. Bilayer-rung CDMFT C++20 vs pure-Python parity
        cd_cpp = eq.run_bilayer_rung_cdmft(
            U_meV=5.5, t_meV=1.0, t_perp_meV=0.9, J_perp_meV=0.6, temperature_K=2.0, n_bath=4, tol_meV=1.0e-5, use_cpp=True
        )
        cd_py = eq.run_bilayer_rung_cdmft(
            U_meV=5.5, t_meV=1.0, t_perp_meV=0.9, J_perp_meV=0.6, temperature_K=2.0, n_bath=4, tol_meV=1.0e-5, use_cpp=False
        )
        self.assertTrue(cd_cpp.converged)
        self.assertEqual(cd_cpp.regime_diagnosis, cd_py.regime_diagnosis)
        np.testing.assert_allclose(cd_cpp.g_bonding_matsubara, cd_py.g_bonding_matsubara, atol=2.0e-4)
        self.assertAlmostEqual(cd_cpp.rung_spin_corr_s0_dot_s1, cd_py.rung_spin_corr_s0_dot_s1, delta=5.0e-4)
        self.assertAlmostEqual(
            cd_cpp.chi_interlayer_pair_kubo_per_meV, cd_py.chi_interlayer_pair_kubo_per_meV, delta=5.0e-4
        )
        self.assertAlmostEqual(
            cd_cpp.chi_spin_per_site_emu_per_mol, cd_py.chi_spin_per_site_emu_per_mol, delta=5.0e-4
        )

        # 4. Lock-free kamestm multi-point DMFT scan across U_meV
        sc = eq.scan_ed_dmft_stm(
            "U_meV",
            [0.0, 2.0, 4.5, 7.2],
            t_meV=1.0,
            temperature_K=1.4,
            n_bath=4,
            coop_rounds=1,
            use_cpp=True,
        )
        self.assertEqual(sc["backend_used"], "cpp20_kamestm")
        self.assertGreater(sc["stm_commits"], 0)
        z_vals = [pt["quasiparticle_weight_z"] for pt in sc["points"]]
        self.assertAlmostEqual(z_vals[0], 1.0, places=8)
        self.assertGreater(z_vals[1], 0.60)
        self.assertLess(z_vals[3], 0.08)

    def test_cpp20_classical_spin_mc_wavefront_stm_invariance_and_fisher_parity(self) -> None:
        import equipoise as eq

        # 1. Bitwise schedule & thread-count invariance (`max |dE| == 0.0`) of 1D causal-wavefront kamestm PT
        sp_aniso = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=12,
            boundary="periodic",
            J=0.8,
            beta_bq=0.0,
            D=-1.4,
            hz=0.25,
            metadata={"energy_unit": "meV"},
        )
        t_ladder = [1.2, 2.4, 4.8, 9.6, 18.0, 32.0]
        q_pts = [[0.0], [np.pi / 2.0], [np.pi]]
        r_wf4 = eq.run_classical_spin_mc(
            sp_aniso,
            t_ladder,
            n_therm=180,
            n_sweeps=360,
            n_overrelaxation=3,
            q_grid=q_pts,
            seed=777,
            use_cpp=True,
            use_stm_wavefront=True,
            n_threads=4,
        )
        r_wf1 = eq.run_classical_spin_mc(
            sp_aniso,
            t_ladder,
            n_therm=180,
            n_sweeps=360,
            n_overrelaxation=3,
            q_grid=q_pts,
            seed=777,
            use_cpp=True,
            use_stm_wavefront=True,
            n_threads=1,
        )
        r_sync = eq.run_classical_spin_mc(
            sp_aniso,
            t_ladder,
            n_therm=180,
            n_sweeps=360,
            n_overrelaxation=3,
            q_grid=q_pts,
            seed=777,
            use_cpp=True,
            use_stm_wavefront=False,
        )
        np.testing.assert_array_equal(r_wf4.internal_energy_per_site_meV, r_wf1.internal_energy_per_site_meV)
        np.testing.assert_array_equal(r_wf4.internal_energy_per_site_meV, r_sync.internal_energy_per_site_meV)
        np.testing.assert_array_equal(r_wf4.chi_spin_tensor_emu_per_mol, r_wf1.chi_spin_tensor_emu_per_mol)
        np.testing.assert_array_equal(r_wf4.swap_acceptance_rates, r_sync.swap_acceptance_rates)
        np.testing.assert_array_equal(r_wf4.energy_tau_int_sweeps, r_sync.energy_tau_int_sweeps)
        assert r_wf4.static_structure_factor_sq is not None and r_sync.static_structure_factor_sq is not None
        np.testing.assert_array_equal(r_wf4.static_structure_factor_sq, r_sync.static_structure_factor_sq)

        # 2. Exact analytical Fisher 1D open chain parity
        sp_f = eq.SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=12, boundary="open", J=1.1, metadata={"energy_unit": "meV"}
        )
        ts_f = [1.5, 4.5, 14.0]
        fisher = eq.exact_fisher_1d_classical_chain(ts_f, num_sites=12, J_meV=1.1, spin_length=0.5, g_iso=2.0)
        mc_f = eq.run_classical_spin_mc(
            sp_f, ts_f, spin_length=0.5, n_therm=600, n_sweeps=2400, n_overrelaxation=3, seed=4242, use_cpp=True
        )
        for i in range(len(ts_f)):
            self.assertLessEqual(
                abs(float(mc_f.internal_energy_per_site_meV[i]) - float(fisher["internal_energy_per_site_meV"][i])),
                max(4.5 * float(mc_f.internal_energy_per_site_err_meV[i]), 0.010),
            )
            self.assertLessEqual(
                abs(float(mc_f.chi_iso_emu_per_mol[i]) - float(fisher["chi_iso_emu_per_mol"][i])),
                max(4.5 * float(mc_f.chi_iso_err_emu_per_mol[i]), 0.07 * float(fisher["chi_iso_emu_per_mol"][i])),
            )

    def test_cpp20_automatic_symmetry_reduction_irrep_and_selection_rule_dynamics_parity(self) -> None:
        import equipoise as eq

        cases = [
            # Mode 0: SU(2) Wigner-Eckart highest-weight + non-Abelian D_6 + 12 translations (Bernu-12, 4096 -> 26)
            eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0),
            # Mode 1: Aligned U(1) + uniform DM_z breaking E(M, k) == E(M, -k)
            eq.SpinModelSpec(
                family="heisenberg_xyz_chain",
                n_sites=8,
                boundary="periodic",
                Jx=1.0,
                Jy=1.0,
                Jz=1.35,
                Dm=(0.0, 0.0, 0.35),
            ),
            # Mode 2: Coupled C_{3v} Spin-Space Group without continuous U(1) (2x2 J-K-Gamma under [111] field)
            eq.SpinModelSpec(
                family="jkgamma_j3",
                l1=2,
                l2=2,
                boundary="torus",
                J=-0.6,
                K=-4.5,
                Gamma=2.2,
                B_cryst=(0.0, 0.0, 2.5),
            ),
        ]
        temps = (6.0, 24.0)
        for sp in cases:
            sol_cpp = eq.SymmetryReducedSolver(sp, use_cpp=True)
            sol_py = eq.SymmetryReducedSolver(sp, use_cpp=False)

            np.testing.assert_allclose(sol_cpp.full_spectrum_meV(), sol_py.full_spectrum_meV(), atol=1.0e-11)
            th_cpp = sol_cpp.solve_thermodynamics(temps, method="exact_irrep_lehmann")
            th_py = sol_py.solve_thermodynamics(temps, method="exact_irrep_lehmann")
            np.testing.assert_allclose(
                th_cpp["internal_energy_per_site_meV"], th_py["internal_energy_per_site_meV"], atol=1.0e-12
            )
            np.testing.assert_allclose(
                th_cpp["chi_total_emu_per_mol"], th_py["chi_total_emu_per_mol"], atol=1.0e-11
            )

            dyn_cpp = sol_cpp.solve_dynamical_correlations(
                temps,
                t_max_meV_inv=4.0,
                dt_meV_inv=0.2,
                eta_broadening_meV=0.45,
                nmr_isotope="63Cu",
                hyperfine_T_per_muB=1.2,
                use_cpp=True,
            )
            dyn_py = sol_py.solve_dynamical_correlations(
                temps,
                t_max_meV_inv=4.0,
                dt_meV_inv=0.2,
                eta_broadening_meV=0.45,
                nmr_isotope="63Cu",
                hyperfine_T_per_muB=1.2,
                use_cpp=False,
            )
            self.assertEqual(dyn_cpp.backend_used, "cpp20_irrep_selection_rules")
            self.assertEqual(dyn_py.backend_used, "python_irrep_selection_rules")
            self.assertEqual(
                dyn_cpp.selection_rule_stats["evaluated_block_pairs"],
                dyn_py.selection_rule_stats["evaluated_block_pairs"],
            )
            assert dyn_cpp.sqw_tensor is not None and dyn_py.sqw_tensor is not None
            np.testing.assert_allclose(dyn_cpp.sqw_tensor, dyn_py.sqw_tensor, atol=1.0e-11)
            assert dyn_cpp.nmr_inv_t1_s_inv is not None and dyn_py.nmr_inv_t1_s_inv is not None
            np.testing.assert_allclose(dyn_cpp.nmr_inv_t1_s_inv, dyn_py.nmr_inv_t1_s_inv, rtol=1.0e-11, atol=1.0e-12)

    def test_cpp20_fluctuation_rpa_dynamic_eliashberg_and_nmr_parity(self) -> None:
        import equipoise as eq
        from equipoise import fluctuation_dynamic as fd
        from equipoise import fluctuation_eliashberg as fe
        from equipoise import fluctuation_nmr as fn
        from equipoise import fluctuation_pairing as fp

        # 1. Multi-orbital site (non-periodic chi0(tau) jump) + bilayer with intersite J_perp & V
        blocks = {
            (0, 0, 0): [[0.25, 0.14], [0.14, -0.35]],
            (1, 0, 0): [[-1.0, 0.22], [0.22, -0.40]],
            (-1, 0, 0): [[-1.0, 0.22], [0.22, -0.40]],
            (0, 1, 0): [[-0.85, -0.18], [-0.18, -0.50]],
            (0, -1, 0): [[-0.85, -0.18], [-0.18, -0.50]],
        }
        keys = sorted(blocks)
        wtb_2orb = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(keys),
            ndegen=np.ones(len(keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )
        ns_2orb = fp.normal_state(wtb_2orb, nk=8, kT=0.22, density=1.65)
        kern_2orb = fp.kanamori_kernel([0, 0], 0.9, 0.18)

        b_cpp = fp.bare_susceptibility(ns_2orb, kern_2orb.pairs, use_cpp=True)
        b_py = fp.bare_susceptibility(ns_2orb, kern_2orb.pairs, use_cpp=False)
        self.assertEqual(b_cpp.n_q_computed, b_py.n_q_computed)
        np.testing.assert_allclose(b_cpp.x0, b_py.x0, atol=1.0e-12)

        has_filon = "filon" in getattr(fp._try_load_rpa_cpp(), "MATSUBARA_BARE_METHODS", ())
        for method in ("filon", "direct", "fft"):  # fft last: `dyn_cpp` feeds the RPA checks below
            if method == "filon" and not has_filon:
                continue
            dyn_cpp = fd.matsubara_bare_susceptibility(ns_2orb, kern_2orb.pairs, n_matsubara=6, method=method, use_cpp=True)
            dyn_py = fd.matsubara_bare_susceptibility(ns_2orb, kern_2orb.pairs, n_matsubara=6, method=method, use_cpp=False)
            if method == "filon":
                self.assertEqual(dyn_cpp.tau_quadrature["backend"], "cpp")
                self.assertEqual(dyn_cpp.n_tau, dyn_py.n_tau)
                self.assertEqual(dyn_cpp.dtau_times_bandwidth, dyn_py.dtau_times_bandwidth)
            np.testing.assert_allclose(dyn_cpp.x0, dyn_py.x0, atol=1.0e-12)
            np.testing.assert_allclose(dyn_cpp.tail, dyn_py.tail, atol=1.0e-12)
            np.testing.assert_allclose(dyn_cpp.chi_tau0, dyn_py.chi_tau0, atol=1.0e-12)
            assert dyn_cpp.chi_tau_beta is not None and dyn_py.chi_tau_beta is not None
            np.testing.assert_allclose(dyn_cpp.chi_tau_beta, dyn_py.chi_tau_beta, atol=1.0e-12)

        rpa_cpp = fd.matsubara_rpa(dyn_cpp, kern_2orb, use_cpp=True)
        rpa_py = fd.matsubara_rpa(dyn_cpp, kern_2orb, use_cpp=False)
        self.assertAlmostEqual(rpa_cpp["alpha_spin"], rpa_py["alpha_spin"], places=12)
        np.testing.assert_allclose(rpa_cpp["chi_spin"], rpa_py["chi_spin"], atol=1.0e-12)
        np.testing.assert_allclose(rpa_cpp["chi_charge"], rpa_py["chi_charge"], atol=1.0e-12)

        # 2. Bilayer with intersite J_perp + V: static/dynamic Fermi-surface vertices, Eliashberg, & NMR
        ns_bi = fp.normal_state(fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.18, t_perp=0.85), nk=12, kT=0.09, density=1.75)
        k_base = fp.hubbard_kernel(ns_bi.orbital_site_indices, 1.4)
        kern_bi = fp.with_intersite_terms(
            k_base,
            density_bonds=[(0, 1, (0, 0), 0.12)],
            exchange_bonds=[(0, 1, (0, 0), 0.25)],
            exchange_origin="independent_exchange",
        )
        fs_bi = fp.fermi_surface(ns_bi, nk_fs=10)
        x0_bi = fp.bare_susceptibility(ns_bi, kern_bi.pairs, use_cpp=True)
        pv_cpp = fp.pairing_vertex(fs_bi, x0_bi, kern_bi, channel="singlet", use_cpp=True)
        pv_py = fp.pairing_vertex(fs_bi, x0_bi, kern_bi, channel="singlet", use_cpp=False)
        np.testing.assert_allclose(pv_cpp.total, pv_py.total, atol=1.0e-12)
        np.testing.assert_allclose(pv_cpp.intersite, pv_py.intersite, atol=1.0e-12)

        el_cpp = fe.run_linearized_eliashberg(ns_bi, kern_bi, n_matsubara=6, nk_fs=10, method="lanczos", use_cpp=True)
        el_py = fe.run_linearized_eliashberg(ns_bi, kern_bi, n_matsubara=6, nk_fs=10, method="lanczos", use_cpp=False)
        np.testing.assert_allclose(el_cpp["eigenvalues"], el_py["eigenvalues"], atol=1.0e-10)
        np.testing.assert_allclose(el_cpp["solution"].z, el_py["solution"].z, atol=1.0e-11)

        static_k8 = np.broadcast_to(pv_cpp.total.real, (8,) + pv_cpp.total.real.shape)
        el_d_cpp, _ = fe.solve_linearized_eliashberg(
            fs_bi.weight, static_k8, kT=ns_bi.kT, n_matsubara=4, method="dense", use_cpp=True
        )
        el_d_py, _ = fe.solve_linearized_eliashberg(
            fs_bi.weight, static_k8, kT=ns_bi.kT, n_matsubara=4, method="dense", use_cpp=False
        )
        np.testing.assert_allclose(el_d_cpp.eigenvalues, el_d_py.eigenvalues, atol=1.0e-11)

        sites = [
            fn.NuclearSite("apical_sym", 5.772, [(0, (0, 0), 2.4), (1, (0, 0), 2.4)]),
            fn.NuclearSite("planar", 11.26, [(0, (0, 0), (1.2, 1.2, -3.5)), (0, (1, 0), 0.65)]),
        ]
        nmr_cpp = fn.nmr_observables(
            ns_bi, kern_bi, sites, energy_unit_eV=0.4, mirror_permutation=[1, 0], check_broadening=True, use_cpp=True
        )
        nmr_py = fn.nmr_observables(
            ns_bi, kern_bi, sites, energy_unit_eV=0.4, mirror_permutation=[1, 0], check_broadening=True, use_cpp=False
        )
        for nc, npy in zip(nmr_cpp["nuclei"], nmr_py["nuclei"]):
            self.assertAlmostEqual(nc["K_spin"], npy["K_spin"], places=12)
            self.assertAlmostEqual(nc["inv_T1T_s_inv_K_inv"], npy["inv_T1T_s_inv_K_inv"], places=11)
            self.assertAlmostEqual(nc["broadening_sensitivity_rel"], npy["broadening_sensitivity_rel"], places=11)
            self.assertAlmostEqual(nc["parity_contributions"]["even"], npy["parity_contributions"]["even"], places=11)

    def test_cpp20_fermi_surface_vertices_premultiplied_route(self) -> None:
        """
        q-independent interaction with `P > 1` pair channels: the C++ kernel uses `A = X0 U` on the mesh and
        two-right-hand-side solves. Reference: the NumPy route (`use_cpp=False`), which forms
        `chi = (1 -/+ X0 U)^{-1} X0` and the products `U chi U` explicitly (independent implementation).
        """
        import equipoise as eq
        from equipoise import fluctuation_dynamic as fd
        from equipoise import fluctuation_eliashberg as fe
        from equipoise import fluctuation_pairing as fp
        from equipoise import verification

        blocks = {
            (0, 0, 0): [[0.25, 0.14], [0.14, -0.35]],
            (1, 0, 0): [[-1.0, 0.22], [0.22, -0.40]],
            (-1, 0, 0): [[-1.0, 0.22], [0.22, -0.40]],
            (0, 1, 0): [[-0.85, -0.18], [-0.18, -0.50]],
            (0, -1, 0): [[-0.85, -0.18], [-0.18, -0.50]],
        }
        keys = sorted(blocks)
        wtb = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(keys),
            ndegen=np.ones(len(keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )
        ns = fp.normal_state(wtb, nk=12, kT=0.12, density=1.65)
        kern = fp.kanamori_kernel([0, 0], 1.1, 0.22)
        self.assertGreater(kern.pairs.size, 1)
        self.assertIsNone(kern.q_dependent)
        fs = fp.fermi_surface(ns, nk_fs=8)
        dyn = fd.matsubara_bare_susceptibility(ns, kern.pairs, n_matsubara=5, method="direct", use_cpp=True)

        def rel(a, b, scale=None):
            s = float(np.max(np.abs(np.asarray(b)))) if scale is None else float(scale)
            self.assertGreater(s, 0.0)
            return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) / s

        # rounding-level agreement: both routes evaluate the same algebra in double precision (measured <= 1.7e-15)
        for channel in ("singlet", "triplet"):
            v_cpp = fe.dynamic_vertices(fs, dyn, kern, channel=channel, include_z=True, use_cpp=True)
            v_py = fe.dynamic_vertices(fs, dyn, kern, channel=channel, include_z=True, use_cpp=False)
            self.assertLess(rel(v_cpp["pairing"], v_py["pairing"]), 1.0e-12, msg=channel)
            self.assertLess(rel(v_cpp["normal"], v_py["normal"]), 1.0e-12, msg=channel)
            # the local triplet asymptote vanishes, so it is measured on the scale of the pairing vertex
            scale = float(np.max(np.abs(v_py["pairing"])))
            self.assertLess(rel(v_cpp["pairing_asymptote"], v_py["pairing_asymptote"], scale), 1.0e-12, msg=channel)
        static_cpp = fp.pairing_vertex(fs, dyn.x0[0], kern, channel="singlet", use_cpp=True)
        static_py = fp.pairing_vertex(fs, dyn.x0[0], kern, channel="singlet", use_cpp=False)
        for part in ("total", "spin", "charge"):
            self.assertLess(rel(getattr(static_cpp, part), getattr(static_py, part)), 1.0e-12, msg=part)
        self.assertLess(rel(fe.projected_normal_vertex(fs, dyn.x0[0], kern, use_cpp=True),
                            fe.projected_normal_vertex(fs, dyn.x0[0], kern, use_cpp=False)), 1.0e-12)

        # negative control: a 1e-6 change of U must fail the same comparison
        v_py = fe.dynamic_vertices(fs, dyn, kern, channel="singlet", include_z=True, use_cpp=False)
        kern_off = fp.kanamori_kernel([0, 0], 1.1 * (1.0 + 1.0e-6), 0.22)
        verification.assert_falsifiable(
            lambda k: rel(fe.dynamic_vertices(fs, dyn, k, channel="singlet", include_z=True, use_cpp=True)["pairing"],
                          v_py["pairing"]) < 1.0e-12,
            kern,
            kern_off,
            what="premultiplied C++ pairing vertex against the NumPy route",
        )

        # bitwise thread-count invariance
        mod = fp._try_load_rpa_cpp()
        if mod is not None and hasattr(mod, "set_max_threads"):
            prev = int(mod.get_max_threads()) if hasattr(mod, "get_max_threads") else 0
            try:
                mod.set_max_threads(1)
                v1 = fe.dynamic_vertices(fs, dyn, kern, channel="singlet", include_z=True, use_cpp=True)
                mod.set_max_threads(4)
                v4 = fe.dynamic_vertices(fs, dyn, kern, channel="singlet", include_z=True, use_cpp=True)
            finally:
                mod.set_max_threads(prev)
            np.testing.assert_array_equal(v1["pairing"], v4["pairing"])
            np.testing.assert_array_equal(v1["normal"], v4["normal"])

    def test_cpp20_cce_orders_1_to_4_and_quadrupole_hbn_parity(self) -> None:
        import equipoise as eq
        from dataclasses import replace

        # 1. Quadrupolar I >= 1 dense bath (`hbn_vb_minus`: 11B I=3/2, 10B I=3, 14N I=1) up to CCE-3
        sp_hbn = replace(
            eq.get_cce_host_preset("hbn_vb_minus", b_field_T=0.08, n_realizations=2, order=3, seed=77),
            bath_radius_A=5.6,
            pair_cutoff_A=3.4,
            triple_cutoff_A=2.7,
            max_pairs=180,
            max_triples=36,
        )
        t_hbn = np.linspace(0.0, 0.06, 17)
        r_hbn_cpp = eq.compute_cce_hahn_echo_t2(sp_hbn, times_ms=t_hbn, use_cpp=True)
        r_hbn_py = eq.compute_cce_hahn_echo_t2(sp_hbn, times_ms=t_hbn, use_cpp=False)
        self.assertEqual(r_hbn_cpp["backend_used"], "cpp20_eigen")
        self.assertEqual(r_hbn_py["backend_used"], "python_numpy")
        np.testing.assert_allclose(r_hbn_cpp["coherence_cce1_mean"], r_hbn_py["coherence_cce1_mean"], atol=1.0e-12)
        np.testing.assert_allclose(r_hbn_cpp["coherence_cce2_mean"], r_hbn_py["coherence_cce2_mean"], atol=1.0e-12)
        np.testing.assert_allclose(r_hbn_cpp["coherence_mean"], r_hbn_py["coherence_mean"], atol=1.0e-11)

        # 2. CCE-4 connected 4-spin irreducible factorization + custom DFT hyperfine override parity
        sp_cce4 = replace(
            eq.get_cce_host_preset("diamond_nv_minus", b_field_T=0.03, n_realizations=2, order=4, seed=2026),
            abundance_overrides={"13C": 0.12},
            bath_radius_A=8.5,
            pair_cutoff_A=5.5,
            triple_cutoff_A=4.4,
            quad_cutoff_A=3.8,
            max_pairs=240,
            max_triples=60,
            max_quads=24,
        )
        t_nv = np.linspace(0.0, 0.4, 15)
        ov_hf = {0: np.diag([1.2e5, 1.2e5, 2.5e5])}
        ev_cpp = eq.evaluate_cce_realization(sp_cce4, t_nv, realization_seed=101, custom_site_hyperfine_Hz=ov_hf, use_cpp=True)
        ev_py = eq.evaluate_cce_realization(sp_cce4, t_nv, realization_seed=101, custom_site_hyperfine_Hz=ov_hf, use_cpp=False)
        self.assertGreater(ev_cpp["n_quads"], 0)
        self.assertEqual(ev_cpp["n_quads"], ev_py["n_quads"])
        np.testing.assert_allclose(ev_cpp["coherence_cce3"], ev_py["coherence_cce3"], atol=1.0e-12)
        np.testing.assert_allclose(ev_cpp["coherence_cce4"], ev_py["coherence_cce4"], atol=1.0e-12)
        np.testing.assert_allclose(ev_cpp["coherence"], ev_py["coherence"], atol=1.0e-12)

    def test_cpp20_camps_persistent_pool_intra_sweep_and_h2_thread_invariance(self) -> None:
        from equipoise.lattice_graph import CrystalSpinGraph

        try:
            # 1. JKGammaJ3CampsCpp (3x2 cylinder, P = 12, chi_max = 28): 20-coset Cl_2, <H^2> variance & Magic M_2
            jkg = cpp.JKGammaJ3CampsCpp(
                3, 2, -0.18, 1.0, 0.32, 0.10, np.array([0.16, 0.22, -0.14]), np.eye(3), 1.0, False, True
            )
            cpp.set_max_threads(1)
            r_jkg_1 = jkg.run_camps(
                chi_max=28, n_sweeps=6, mode=2, polish_sweeps=1, seed=2026,
                n_trials=1, compute_variance=True, compute_magic=True, magic_samples=256,
            )
            cpp.set_max_threads(4)
            r_jkg_4 = jkg.run_camps(
                chi_max=28, n_sweeps=6, mode=2, polish_sweeps=1, seed=2026,
                n_trials=1, compute_variance=True, compute_magic=True, magic_samples=256,
            )
            self.assertEqual(int(r_jkg_1["disentangle_moves"]), int(r_jkg_4["disentangle_moves"]))
            self.assertEqual(int(r_jkg_1["num_clifford_gates"]), int(r_jkg_4["num_clifford_gates"]))
            self.assertAlmostEqual(float(r_jkg_1["energy"]), float(r_jkg_4["energy"]), places=11)
            self.assertAlmostEqual(float(r_jkg_1["energy_variance"]), float(r_jkg_4["energy_variance"]), places=10)
            self.assertAlmostEqual(float(r_jkg_1["magic_m2"]), float(r_jkg_4["magic_m2"]), places=12)

            # 2. FermionicCampsCpp (4x2 Hubbard ladder, P = 16, chi_max = 28): 12-coset Z_2^F, <H^2> & pair correlations
            f2d = cpp.FermionicCampsCpp(
                "hubbard_2d", 8, False, 1.0, -0.15, 4.0, 0.20, 0.0, 0.0, 3, 3, -1,
                l1=4, l2=2, periodic_x=False, periodic_y=False, t_perp=1.15,
            )
            cpp.set_max_threads(1)
            r_f_1 = f2d.run_camps(
                chi_max=28, n_sweeps=5, mode=2, polish_sweeps=1, seed=77,
                n_trials=1, compute_variance=True, compute_magic=True, magic_samples=192,
            )
            cpp.set_max_threads(4)
            r_f_4 = f2d.run_camps(
                chi_max=28, n_sweeps=5, mode=2, polish_sweeps=1, seed=77,
                n_trials=1, compute_variance=True, compute_magic=True, magic_samples=192,
            )
            self.assertEqual(int(r_f_1["disentangle_moves"]), int(r_f_4["disentangle_moves"]))
            self.assertAlmostEqual(float(r_f_1["energy"]), float(r_f_4["energy"]), places=11)
            self.assertAlmostEqual(float(r_f_1["energy_variance"]), float(r_f_4["energy_variance"]), places=10)
            self.assertAlmostEqual(float(r_f_1["magic_m2"]), float(r_f_4["magic_m2"]), places=12)
            np.testing.assert_allclose(r_f_1["pair_rung_singlet_conn"], r_f_4["pair_rung_singlet_conn"], atol=1.0e-11)

            # 3. GenericSpinGraphCampsCpp (12-site 2x2 breathing Kagome with DM & Bx, P = 12, chi_max = 28) + nested scan_parameter
            bk = CrystalSpinGraph.breathing_kagome_2d(
                2, 2, J_up=1.0, J_down=0.55, Dm_z=0.18, B_field=(0.20, 0.0, 0.35),
                bc_x="open", bc_y="open", optimize_1d_ordering=True,
            )
            cpp.set_max_threads(1)
            r_bk_1 = bk.run_camps(chi_max=28, n_sweeps=5, n_trials=1, compute_variance=True, compute_magic=True, seed=99)
            cpp.set_max_threads(4)
            r_bk_4 = bk.run_camps(chi_max=28, n_sweeps=5, n_trials=1, compute_variance=True, compute_magic=True, seed=99)
            self.assertEqual(int(r_bk_1["disentangle_moves"]), int(r_bk_4["disentangle_moves"]))
            self.assertAlmostEqual(float(r_bk_1["energy"]), float(r_bk_4["energy"]), places=11)
            self.assertAlmostEqual(float(r_bk_1["energy_variance"]), float(r_bk_4["energy_variance"]), places=10)
            self.assertAlmostEqual(float(r_bk_1["magic_m2"]), float(r_bk_4["magic_m2"]), places=12)

            from equipoise.lab import scan_parameter

            sc_nest = scan_parameter(
                bk.to_spec(), "Bx", [0.0, 0.25], solvers=("camps",), chi_max=16, n_sweeps=4, n_trials=2, use_cpp=True
            )
            self.assertEqual(len(sc_nest["points"]), 2)

            # 4. Spin1HaldaneCpp FSA-MPO 2-site DMRG (`chi_max = 36`, `L = 12`): exact real matvec determinism
            s1 = cpp.Spin1HaldaneCpp(12, False, 1.0, 0.12, 0.25, 0.0, 0.0, 0)
            cpp.set_max_threads(1)
            r_s1_1 = s1.run_mps(chi_max=36, n_sweeps=6, n_trials=1, compute_gap=False, compute_variance=True, seed=314)
            cpp.set_max_threads(4)
            r_s1_4 = s1.run_mps(chi_max=36, n_sweeps=6, n_trials=1, compute_gap=False, compute_variance=True, seed=314)
            self.assertAlmostEqual(float(r_s1_1["energy"]), float(r_s1_4["energy"]), places=12)
            self.assertAlmostEqual(float(r_s1_1["energy_variance"]), float(r_s1_4["energy_variance"]), places=11)
            self.assertAlmostEqual(float(r_s1_1["string_order_bulk"]), float(r_s1_4["string_order_bulk"]), places=12)
        finally:
            cpp.set_max_threads(0)

    def test_cpp20_ftlm_and_tpq_spin_fermion_dynamics_parity(self):
        from equipoise.fermion import FermionicLatticeModel
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.lab import SpinModelSpec
        from equipoise.tpq import (
            run_fermion_tpq_thermodynamics,
            run_tpq_dynamical_correlations,
            run_tpq_thermodynamics,
        )

        # 1. C++20 Two-Krylov Kubo FTLM + cTPQ/mTPQ tangent Chebyshev Kubo on non-commuting J-K-Gamma + B (P = 6)
        spec_jkg = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            J=-0.25,
            K=1.0,
            Gamma=0.35,
            B_cubic=(0.18, -0.11, 0.24),
            bc_x="periodic",
            bc_y="periodic",
        )
        temps = [0.6, 2.5, 10.0, 35.0]
        ex = run_ftlm_thermodynamics(
            spec_jkg, temperatures_K=temps, method="exact_full", use_cpp=True
        )
        self.assertEqual(ex.backend_used, "cpp20_kamestm")
        try:
            cpp.set_max_threads(1)
            ft1 = run_ftlm_thermodynamics(
                spec_jkg, temperatures_K=temps, method="ftlm",
                n_samples=10, n_krylov=36, n_deflate=2, seed=42, use_cpp=True,
            )
            cpp.set_max_threads(4)
            ft4 = run_ftlm_thermodynamics(
                spec_jkg, temperatures_K=temps, method="ftlm",
                n_samples=10, n_krylov=36, n_deflate=2, seed=42, use_cpp=True,
            )
            self.assertEqual(ft4.backend_used, "cpp20_kamestm")
            np.testing.assert_array_equal(ft1.internal_energy_per_site_meV, ft4.internal_energy_per_site_meV)
            np.testing.assert_array_equal(ft1.chi_kubo_tensor_emu_per_mol, ft4.chi_kubo_tensor_emu_per_mol)
            np.testing.assert_allclose(ft4.internal_energy_per_site_meV, ex.internal_energy_per_site_meV, atol=1.5e-2)
            np.testing.assert_allclose(ft4.chi_iso_emu_per_mol, ex.chi_iso_emu_per_mol, rtol=3.5e-2, atol=2.0e-3)
        finally:
            cpp.set_max_threads(0)

        tpq_both = run_tpq_thermodynamics(
            spec_jkg, temperatures_K=temps, ensemble="both",
            n_samples=16, n_deflate=2, mtpq_max_steps=140, seed=77, use_cpp=True,
        )
        self.assertEqual(tpq_both.backend_used, "cpp20_kamestm")
        np.testing.assert_allclose(tpq_both.internal_energy_per_site_meV, ex.internal_energy_per_site_meV, atol=2.0e-2)
        np.testing.assert_allclose(tpq_both.chi_iso_emu_per_mol, ex.chi_iso_emu_per_mol, rtol=4.5e-2, atol=3.0e-3)
        self.assertTrue(bool(tpq_both.ensemble_equivalence_audit["ctpq_vs_mtpq_legendre_consistent"]))

        # 2. U(1)_{S^z} sector exact & hybrid cTPQ vs exact_full on XXZ + B_z chain (L = 8)
        spec_xxz = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, J=1.0, Jz=1.3, hz=0.22, bc_x="periodic")
        ex_xxz = run_ftlm_thermodynamics(spec_xxz, temperatures_K=[1.5, 8.0, 25.0], method="exact_full", use_cpp=True)
        u1_ex = run_tpq_thermodynamics(
            spec_xxz, temperatures_K=[1.5, 8.0, 25.0], ensemble="ctpq", use_u1_sectors=True,
            exact_sector_cutoff=100, use_cpp=True,
        )
        self.assertEqual(u1_ex.method_used, "u1_sector_exact")
        np.testing.assert_allclose(u1_ex.internal_energy_per_site_meV, ex_xxz.internal_energy_per_site_meV, atol=1.0e-13)
        np.testing.assert_allclose(
            u1_ex.chi_kubo_tensor_emu_per_mol[:, 2, 2], ex_xxz.chi_kubo_tensor_emu_per_mol[:, 2, 2], atol=1.0e-13
        )

        ex_xxz_hi = run_ftlm_thermodynamics(spec_xxz, temperatures_K=[8.0, 20.0, 45.0], method="exact_full", use_cpp=True)
        u1_tpq = run_tpq_thermodynamics(
            spec_xxz, temperatures_K=[8.0, 20.0, 45.0], ensemble="ctpq", use_u1_sectors=True,
            exact_sector_cutoff=30, n_samples=20, seed=19, use_cpp=True,
        )
        self.assertEqual(u1_tpq.backend_used, "cpp20_kamestm")
        self.assertEqual(u1_tpq.method_used, "u1_sector_ctpq")
        np.testing.assert_allclose(u1_tpq.internal_energy_per_site_meV, ex_xxz_hi.internal_energy_per_site_meV, atol=1.5e-2)
        np.testing.assert_allclose(
            u1_tpq.chi_kubo_tensor_emu_per_mol[:, 2, 2], ex_xxz_hi.chi_kubo_tensor_emu_per_mol[:, 2, 2], rtol=7.5e-2
        )
        self.assertTrue(
            np.all(
                np.abs(u1_tpq.chi_kubo_tensor_emu_per_mol[:, 2, 2] - ex_xxz_hi.chi_kubo_tensor_emu_per_mol[:, 2, 2])
                <= 3.5 * u1_tpq.chi_kubo_tensor_err_emu_per_mol[:, 2, 2] + 5.0e-4
            )
        )

        # 3. Canonical (N_up, N_dn) Fermion cTPQ U = 0 Wick-zero guardrail
        f_free = FermionicLatticeModel(family="hubbard_2d", l1=3, l2=2, t=1.0, t_perp=1.1, U=0.0, n_up=2, n_down=2)
        tpq_free = run_fermion_tpq_thermodynamics(
            f_free, temperatures_K=[300.0, 900.0], ensemble="ctpq", n_samples=8, seed=11, use_cpp=True
        )
        self.assertEqual(tpq_free.backend_used, "cpp20_kamestm")
        self.assertLess(float(np.max(np.abs(tpq_free.pair_singlet_conn))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(tpq_free.pair_onsite_swave_nonlocal_sum))), 1.0e-12)

        # 4. Two-vector Bessel-Chebyshev real-time cTPQ dynamics vs exact Lehmann + Moriya NMR 1/T_1.
        # TPQ satisfies KMS only up to its sampling error, so the spectra are compared with the exact Lehmann
        # spectra on the same time window, in units of the TPQ standard error from independent seeds.
        from equipoise.thermo_dynamics import exact_lehmann_dynamical_spin_correlations
        from equipoise.verification import batch_zscore

        spec_dyn = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, J=1.0, Jz=1.0, bc_x="periodic")
        dyn_batches = []
        for k_seed in range(6):
            dyn = run_tpq_dynamical_correlations(
                spec_dyn,
                temperatures_K=[8.0, 25.0],
                t_max_meV_inv=5.0,
                dt_meV_inv=0.10,
                n_samples=16,
                nmr_isotope="63Cu",
                hyperfine_T_per_muB=5.0,
                seed=23 + k_seed,
                use_cpp=True,
            )
            self.assertEqual(dyn.backend_used, "cpp20_kamestm")
            self.assertTrue(np.all(dyn.nmr_inv_t1_s_inv > 0.0))
            dyn_batches.append(np.asarray(dyn.sqw_total))
        ex_dyn = exact_lehmann_dynamical_spin_correlations(
            spec_dyn,
            [8.0, 25.0],
            omegas_meV=dyn.omegas_meV,
            q_vectors=dyn.q_vectors,
            t_max_meV_inv=5.0,
            dt_meV_inv=0.10,
            eta_broadening_meV=dyn.eta_broadening_meV,
            source_sites=dyn.source_sites,
            components=dyn.components,
        )
        self.assertLess(batch_zscore(dyn_batches, np.asarray(ex_dyn.sqw_total))["z"], 3.5)

    def test_cpp20_zero_t_camps_chebyshev_and_tdvp2_dynamics(self):
        from equipoise.lab import SpinModelSpec
        from equipoise.mps_dynamics import (
            compare_zero_t_dynamics_solvers,
            run_zero_t_mps_dynamical_structure_factor,
        )

        spec = SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            bc_x="periodic",
            bc_y="periodic",
            J=-0.25,
            K=1.0,
            Gamma=0.30,
            B_cubic=(0.15, -0.10, 0.20),
        )
        qs = np.array([[0.0, 0.0], [np.pi, 0.0]], dtype=np.float64)
        w_grid = np.linspace(-0.6, 5.0, 161, dtype=np.float64)
        comp = compare_zero_t_dynamics_solvers(
            spec,
            q_vectors=qs,
            omegas_meV=w_grid,
            methods=("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
            chi_gs=20,
            chi_dyn=24,
            n_cheb=80,
            t_max_meV_inv=6.4,
            dt_meV_inv=0.08,
            eta_broadening_meV=0.30,
            seed=42,
            use_cpp=True,
        )
        self.assertEqual(comp["results"]["chebyshev_mps"].backend_used, "cpp20_kamestm")
        self.assertEqual(comp["results"]["tdvp2"].backend_used, "cpp20_kamestm")
        self.assertTrue(bool(comp["all_consistent"]), msg=str(comp["max_first_moment_diff_meV"]))

        # Verify >18-qubit scalability (`3 x 4` = 24-spin honeycomb cylinder)
        spec24 = SpinModelSpec(
            family="kitaev_honeycomb", l1=4, l2=3, bc_x="open", bc_y="periodic", K=-1.0, B_cubic=(0.08, 0.08, 0.08)
        )
        r24 = run_zero_t_mps_dynamical_structure_factor(
            spec24, q_vectors=qs, omegas_meV=w_grid, method="chebyshev_mps", gs_mode="camps_flux",
            chi_gs=12, chi_dyn=14, n_cheb=40, gs_sweeps=4, gs_polish_sweeps=1, gs_trials=1, use_cpp=True,
        )
        self.assertEqual(r24.backend_used, "cpp20_kamestm")
        self.assertEqual(r24.num_sites, 24)
        self.assertGreater(r24.gs_num_clifford_gates, 0)

    def test_cpp20_rixs_and_magnetic_raman(self):
        from equipoise.lab import SpinModelSpec
        from equipoise.rixs_raman import (
            compare_raman_solvers,
            compare_rixs_kramers_heisenberg_and_ucl,
            compute_magnetic_raman,
            compute_rixs_spectrum,
        )

        # 1. 2D Kitaev torus Raman: Free-Majorana BdG vs C++20 Lanczos ED vs C++20 CAMPS-Chebyshev
        sp_kit = SpinModelSpec(
            family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=-2.8, Ky=-3.2, Kz=-6.4
        )
        w_ram = np.linspace(0.0, 14.0, 201, dtype=np.float64)
        cmp_ram = compare_raman_solvers(
            sp_kit, omegas_meV=w_ram, polarization="Eg_1",
            methods=("free_majorana", "exact_lanczos_ed", "camps_chebyshev"),
            chi_gs=20, chi_dyn=24, n_cheb=80, eta_broadening_meV=0.30, use_cpp=True,
        )
        self.assertEqual(cmp_ram["results"]["exact_lanczos_ed"].backend_used, "cpp20_kamestm")
        self.assertEqual(cmp_ram["results"]["camps_chebyshev"].backend_used, "cpp20_kamestm")
        self.assertTrue(bool(cmp_ram["all_consistent"]))
        self.assertLess(
            float(np.max(np.abs(
                cmp_ram["results"]["free_majorana"].intensity_per_site
                - cmp_ram["results"]["exact_lanczos_ed"].intensity_per_site
            ))),
            1.0e-12,
        )

        # 24-spin beyond-ED CAMPS Raman
        sp_kit24 = SpinModelSpec(family="kitaev_honeycomb", l1=4, l2=3, boundary="cylinder", K=-2.0, h111=0.10)
        ram24 = compute_magnetic_raman(
            sp_kit24, omegas_meV=np.linspace(0.0, 6.0, 101), polarization="Eg_1",
            method="camps_chebyshev", chi_gs=12, chi_dyn=14, n_cheb=40, gs_sweeps=4, gs_trials=1, use_cpp=True,
        )
        self.assertEqual(ram24.backend_used, "cpp20_kamestm")
        self.assertEqual(ram24.num_sites, 24)

        # 2. C++20 Kramers-Heisenberg BiCGSTAB vs C++20 UCL ED asymptotic convergence
        sp_ring = SpinModelSpec(
            family="heisenberg_xyz_chain", n_sites=6, boundary="periodic",
            Jx=1.2, Jy=0.8, Jz=1.5, Dm=(0.0, 0.0, 0.25), B_cubic=(0.15, 0.0, 0.35),
        )
        cmp_rixs = compare_rixs_kramers_heisenberg_and_ucl(
            sp_ring, q_vectors=np.array([[0.0], [np.pi]]), omega_loss_meV=np.linspace(0.0, 6.0, 121),
            gamma_core_meV=60.0, core_hole_potential_meV=1.2, eta_broadening_meV=0.22, use_cpp=True,
        )
        self.assertEqual(cmp_rixs["kramers_heisenberg"].backend_used, "cpp20_kamestm")
        self.assertEqual(cmp_rixs["ucl_ed"].backend_used, "cpp20_kamestm")
        self.assertTrue(bool(cmp_rixs["all_consistent"]))

        # 24-spin beyond-ED UCL CAMPS-Chebyshev RIXS
        sp24 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=24, boundary="open", J=1.0, Jz=1.2)
        ucl24 = compute_rixs_spectrum(
            sp24, q_vectors=np.array([[np.pi]]), omega_loss_meV=np.linspace(0.0, 5.0, 81),
            eps_in=(1.0, 0.0, 0.0), eps_out=(0.6, 0.8, 0.0), method="ucl_camps_chebyshev",
            chi_gs=12, chi_dyn=14, n_cheb=44, gs_sweeps=4, gs_trials=1, use_cpp=True,
        )
        self.assertEqual(ucl24.backend_used, "cpp20_kamestm")
        self.assertEqual(ucl24.num_sites, 24)

    def test_broken_symmetry_sdw_rpa_cpp_parity(self) -> None:
        import equipoise as eq
        from equipoise import fluctuation_pairing as fp

        on = np.array([[0.15, 0.12], [0.12, -0.20]], dtype=np.complex128)
        hx = np.array([[-1.0, 0.08], [0.08, -0.65]], dtype=np.complex128)
        hy = np.array([[-0.95, -0.08], [-0.08, -0.60]], dtype=np.complex128)
        r_keys = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
        wtb = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=r_keys,
            ndegen=np.ones(5, dtype=np.int64),
            h_r_meV=np.array([on, hx, hx.T, hy, hy.T], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )
        kern = fp.kanamori_kernel([0, 0], 2.6, 0.35)
        hf = eq.run_sdw_hartree_fock(
            wtb, kern, supercell=(2, 2, 1), pattern="neel", kT=0.05, density=1.82, nk_super=6, tol=1.0e-12
        )
        ga_cpp = eq.audit_sdw_goldstone_mode(hf, use_cpp=True)
        ga_py = eq.audit_sdw_goldstone_mode(hf, use_cpp=False)
        self.assertTrue(ga_cpp["passed"])
        self.assertLess(abs(ga_cpp["ward_takahashi_rel_residual"] - ga_py["ward_takahashi_rel_residual"]), 1.0e-12)

        q_pts = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.5, 0.5], [1.0 / 6.0, 1.0 / 3.0]]
        w_grid = np.linspace(0.02, 1.40, 15, dtype=np.float64)
        r_cpp = eq.compute_sdw_generalized_rpa(hf, q_pts, w_grid, eta_broadening=0.05, use_cpp=True)
        r_py = eq.compute_sdw_generalized_rpa(hf, q_pts, w_grid, eta_broadening=0.05, use_cpp=False)
        self.assertEqual(r_cpp.backend_used, "cpp20_eigen")
        self.assertEqual(r_py.backend_used, "python_numpy")
        scale_pm = max(1.0, float(np.max(np.abs(r_py.chi_transverse_pm_phys))))
        self.assertLess(float(np.max(np.abs(r_cpp.chi_transverse_pm_phys - r_py.chi_transverse_pm_phys))) / scale_pm, 1.0e-12)
        self.assertLess(float(np.max(np.abs(r_cpp.chi_transverse_xx_imag - r_py.chi_transverse_xx_imag))) / scale_pm, 1.0e-12)
        self.assertLess(float(np.max(np.abs(r_cpp.chi_longitudinal_zz_imag - r_py.chi_longitudinal_zz_imag))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(r_cpp.chi_charge_cc_imag - r_py.chi_charge_cc_imag))), 1.0e-12)

    def test_directed_loop_sse_qmc_cpp_thread_invariance_and_large_lattice(self) -> None:
        import os
        import equipoise as eq

        prev_thr = os.environ.get("EQUIPOISE_NUM_THREADS")
        try:
            g_sq = eq.CrystalSpinGraph.square_j1_j2(12, 12, J1=1.0, J2=0.0)
            sp = g_sq.to_spec()
            os.environ["EQUIPOISE_NUM_THREADS"] = "1"
            r1 = eq.run_sse_thermodynamics(
                sp, [6.0, 12.0], n_therm=400, n_sweeps=1200, n_bins=6, q_vectors=[[0.0, 0.0], [np.pi, np.pi]], n_matsubara=4, seed=77, use_cpp=True
            )
            os.environ["EQUIPOISE_NUM_THREADS"] = "4"
            r4 = eq.run_sse_thermodynamics(
                sp, [6.0, 12.0], n_therm=400, n_sweeps=1200, n_bins=6, q_vectors=[[0.0, 0.0], [np.pi, np.pi]], n_matsubara=4, seed=77, use_cpp=True
            )
            self.assertEqual(r1.backend_used, "cpp20_kamestm")
            self.assertEqual(r1.num_sites, 144)
            # Strict 0-ULP determinism across thread counts!
            self.assertEqual(float(np.max(np.abs(r1.internal_energy_per_site_meV - r4.internal_energy_per_site_meV))), 0.0)
            self.assertEqual(float(np.max(np.abs(r1.spin_stiffness_2d_meV - r4.spin_stiffness_2d_meV))), 0.0)
            assert r1.chi_zz_matsubara is not None and r4.chi_zz_matsubara is not None
            self.assertEqual(float(np.max(np.abs(r1.chi_zz_matsubara - r4.chi_zz_matsubara))), 0.0)

            # N = 400 (`20 x 20` 2D square Heisenberg antiferromagnet, Hilbert space `2^400`) at T = 0.5 J / k_B (~ 5.8 K):
            g_sq20 = eq.CrystalSpinGraph.square_j1_j2(20, 20, J1=1.0, J2=0.0)
            r400 = eq.run_sse_thermodynamics(g_sq20.to_spec(), [5.8], n_therm=400, n_sweeps=1200, n_bins=6, seed=99, use_cpp=True)
            self.assertEqual(r400.num_sites, 400)
            # Known 2D square S=1/2 Heisenberg energy at T = 0.5 J is ~ -0.635 J (strictly between -0.675 and -0.580)
            self.assertGreater(float(r400.internal_energy_per_site_meV[0]), -0.675)
            self.assertLess(float(r400.internal_energy_per_site_meV[0]), -0.580)
            self.assertGreater(float(r400.staggered_structure_factor_zz[0]), 2.5)
        finally:
            if prev_thr is None:
                os.environ.pop("EQUIPOISE_NUM_THREADS", None)
            else:
                os.environ["EQUIPOISE_NUM_THREADS"] = prev_thr

    def test_tj_lattice_cpp_parity_thread_invariance_and_4x2x2_bilayer(self) -> None:
        import os
        import equipoise as eq

        prev_thr = os.environ.get("EQUIPOISE_NUM_THREADS")
        try:
            # 1) Python vs C++20 ED & DMRG parity on doped 2x2x2 bilayer with 3-site correlated hopping
            bl8 = eq.TJLatticeModel(
                lx=2,
                ly=2,
                n_layers=2,
                t=1.0,
                t_perp=0.8,
                J=0.4,
                J_perp=0.6,
                include_three_site=True,
                U_parent=10.0,
                n_up=3,
                n_down=3,
            )
            ed_py = bl8.exact_sector_ed(compute_gap=True, compute_spin_gap=True, compute_pairing=True, use_cpp=False)
            ed_cpp = bl8.exact_sector_ed(compute_gap=True, compute_spin_gap=True, compute_pairing=True, use_cpp=True)
            self.assertIn("cpp20", ed_cpp["backend_used"])
            self.assertLess(abs(float(ed_py["energy"]) - float(ed_cpp["energy"])), 1.0e-12)
            self.assertLess(abs(float(ed_py["spin_gap"]) - float(ed_cpp["spin_gap"])), 1.0e-11)
            self.assertLess(abs(float(ed_py["pair_interband_BA_conn"]) - float(ed_cpp["pair_interband_BA_conn"])), 1.0e-12)

            dm_cpp = bl8.run_dmrg(chi_max=81, n_sweeps=6, n_trials=1, compute_variance=True, compute_pairing=True, use_cpp=True)
            self.assertIn("cpp20", dm_cpp["backend_used"])
            self.assertLess(abs(float(ed_cpp["energy"]) - float(dm_cpp["energy"])), 1.0e-9)

            # 2) Strict 0-ULP thread-count invariance on 3x2x2 bilayer + 3-site term (dim = 16,632)
            bl12 = eq.TJLatticeModel(
                lx=3,
                ly=2,
                n_layers=2,
                t=1.0,
                t_perp=0.8,
                J=0.4,
                J_perp=0.6,
                include_three_site=True,
                U_parent=10.0,
                n_up=5,
                n_down=5,
            )
            cargs = bl12._pack_cpp_args()
            v_in = np.random.default_rng(123).standard_normal(bl12.sector_dimension)
            os.environ["EQUIPOISE_NUM_THREADS"] = "1"
            y1 = cpp.apply_tj_hamiltonian_cpp(
                cargs["n_sites"],
                bl12.n_up,
                bl12.n_down,
                cargs["hop_bonds"],
                cargs["hop_amps"],
                cargs["exch_bonds"],
                cargs["exch_amps"],
                cargs["dens_bonds"],
                cargs["dens_amps"],
                cargs["alpha_nn"],
                cargs["three_triples"],
                cargs["three_amps"],
                cargs["site_potentials"],
                cargs["site_hz"],
                v_in,
            )
            e1 = bl12.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=True, use_cpp=True)
            os.environ["EQUIPOISE_NUM_THREADS"] = "4"
            y4 = cpp.apply_tj_hamiltonian_cpp(
                cargs["n_sites"],
                bl12.n_up,
                bl12.n_down,
                cargs["hop_bonds"],
                cargs["hop_amps"],
                cargs["exch_bonds"],
                cargs["exch_amps"],
                cargs["dens_bonds"],
                cargs["dens_amps"],
                cargs["alpha_nn"],
                cargs["three_triples"],
                cargs["three_amps"],
                cargs["site_potentials"],
                cargs["site_hz"],
                v_in,
            )
            e4 = bl12.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=True, use_cpp=True)
            self.assertEqual(float(np.max(np.abs(y1 - y4))), 0.0)
            self.assertEqual(float(e1["energy"]), float(e4["energy"]))
            self.assertEqual(float(e1["pair_interband_BA_conn"]), float(e4["pair_interband_BA_conn"]))

            # 3) Beyond-Hubbard-ED 4x2x2 doped bilayer (N = 16, 2 holes, dim = 411,840 vs Hubbard 1.31e8)
            bl16 = eq.TJLatticeModel(
                lx=4,
                ly=2,
                n_layers=2,
                t=1.0,
                t_perp=0.8,
                J=0.4,
                J_perp=0.8,
                n_up=7,
                n_down=7,
            )
            self.assertEqual(bl16.sector_dimension, 411_840)
            r16 = bl16.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=True, use_cpp=True)
            self.assertLess(float(r16["energy_variance"]), 1.0e-18)
            self.assertLess(float(r16["pair_interband_BA_conn"]), -0.05)
            self.assertEqual(float(r16["double_occupancy_mean"]), 0.0)
        finally:
            if prev_thr is None:
                os.environ.pop("EQUIPOISE_NUM_THREADS", None)
            else:
                os.environ["EQUIPOISE_NUM_THREADS"] = prev_thr


if __name__ == "__main__":
    unittest.main(verbosity=2)
