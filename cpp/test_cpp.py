# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Bit-exact parity & Classical Shadow tests comparing `equipoise_cpp` against pure-NumPy `equipoise`."""

from __future__ import annotations

from pathlib import Path
import sys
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
