# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Unit tests for the standalone Equipoise mathematical & quantum simulation package.
"""

import itertools
import math
import unittest
import zlib

import numpy as np

from equipoise import (
    CIRCLE_ORDER,
    P_MERSENNE,
    SL2_ORDER,
    VERSOR_ORDER,
    ExchangeSpinSimulator,
    FiniteUnitaryMeshM13,
    KitaevHoneycombModel,
    KitaevHyperhoneycomb3D,
    KitaevToricCode,
    KitaevToricCode3D,
    QuantumExpanderSimulator,
    SymplecticCliffordSimulator,
    Versor,
    VersorGroupM13,
    adjacent_gap_ratio,
    affine_flag_born_pin,
    kramers_doublet_splittings,
    spinor_fock_lift_so4,
)
from equipoise.clifford import _pauli_g_phase_rows, _transvections_mapping_e0f0
from equipoise.statevector import apply_1q_gate
from equipoise.versor import _CIRCLE_IM, _CIRCLE_RE, _REP_IM, _REP_RE


class TestEquipoisePackage(unittest.TestCase):
    def test_canonical_m13_constants_and_versor_sl2_isomorphism(self):
        self.assertEqual(VERSOR_ORDER, 549_554_503_680)
        self.assertEqual(VERSOR_ORDER, SL2_ORDER)
        self.assertEqual((int(_CIRCLE_RE[1]), int(_CIRCLE_IM[1])), (5781, 1445))
        self.assertEqual((int(_REP_RE[2]), int(_REP_IM[2])), (0, 8063))

        eye2 = np.eye(2, dtype=np.int64)
        self.assertTrue(np.array_equal(Versor.index_to_sl2(0), eye2))
        self.assertEqual(Versor.sl2_to_index(eye2), 0)

        rng = np.random.default_rng(8191)
        idx = np.concatenate(
            [
                np.array([0, 1, 8191, 8192, 16383, 16384, VERSOR_ORDER - 1], dtype=np.int64),
                Versor.sample_uniform(rng, 500),
            ]
        )
        mats = Versor.index_to_sl2(idx)
        dets = (mats[:, 0, 0] * mats[:, 1, 1] - mats[:, 0, 1] * mats[:, 1, 0]) % P_MERSENNE
        self.assertTrue(np.all(dets == 1))
        self.assertTrue(np.array_equal(Versor.sl2_to_index(mats), idx))

        a = Versor.sample_uniform(rng, 200)
        b = Versor.sample_uniform(rng, 200)
        ab = Versor.multiply_indices(a, b)
        ma, mb = Versor.index_to_sl2(a), Versor.index_to_sl2(b)
        self.assertTrue(np.array_equal(Versor.index_to_sl2(ab), np.einsum("nij,njk->nik", ma, mb) % P_MERSENNE))
        self.assertTrue(np.all(Versor.multiply_indices(a, Versor.inverse_index(a)) == 0))

    def test_versor_38_39bit_serialization_roundtrip(self):
        rng = np.random.default_rng(7)
        for length in (0, 1, 19, 38, 1024):
            raw = rng.bytes(length)
            v_idx = VersorGroupM13.bytes_to_versors(raw)
            packed = VersorGroupM13.pack_indices_39bit(v_idx)
            unpacked = VersorGroupM13.unpack_indices_39bit(packed)
            self.assertEqual(VersorGroupM13.versors_to_bytes(unpacked), raw)

    def test_finite_unitary_mesh_exact_inversion_and_psd_lift(self):
        rng = np.random.default_rng(99)
        mesh = FiniteUnitaryMeshM13(num_modes=4, dim_n=32, depth=5, compact_row0=False)
        phases = [rng.integers(0, CIRCLE_ORDER, size=mesh.N - 1, dtype=np.int64) for _ in range(mesh.P)]
        layers = mesh.sample_mesh(rng)
        v_re, v_im = mesh.forward_mesh(phases, layers)
        rec = mesh.inverse_mesh(v_re, v_im, layers)
        for x, y in zip(phases, rec):
            self.assertTrue(np.array_equal(x, y))
        for dm in mesh.lift_to_density_matrices(v_re, v_im):
            self.assertAlmostEqual(float(np.real(np.trace(dm))), 1.0, places=12)
            self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(dm))), 1.0 / (2.0 * mesh.N) - 1e-12)

    def test_koenig_smolin_exhaustive_sp4_f2_bijection(self):
        # Exhaustively verify all 720 choices for P=2 map 1-to-1 onto Sp(4, F_2) (TV == 0)
        p_qubits = 2
        spaces = [
            list(itertools.product(range(1, 1 << (2 * (p_qubits - k))), range(1 << (2 * (p_qubits - k) - 1))))
            for k in range(p_qubits - 1, -1, -1)
        ]
        seen = set()
        for combo in itertools.product(*spaces):
            tv = []
            for ci, k in enumerate(range(p_qubits - 1, -1, -1)):
                m = p_qubits - k
                val, free = combo[ci]
                x_sub = np.array([(val >> i) & 1 for i in range(2 * m)], dtype=np.uint8)
                ox = np.concatenate([x_sub[m:], x_sub[:m]])
                j = int(np.argmax(ox))
                fb = np.array([(free >> i) & 1 for i in range(2 * m - 1)], dtype=np.uint8)
                z_sub = np.zeros(2 * m, dtype=np.uint8)
                if j > 0:
                    z_sub[:j] = fb[:j]
                if j + 1 < 2 * m:
                    z_sub[j + 1 :] = fb[j:]
                z_sub[j] = np.uint8(1 ^ (int(np.sum(ox & z_sub)) & 1))
                for hs in _transvections_mapping_e0f0(x_sub, z_sub, m):
                    hf = np.zeros(2 * p_qubits, dtype=np.uint8)
                    hf[k:p_qubits] = hs[:m]
                    hf[p_qubits + k : 2 * p_qubits] = hs[m:]
                    tv.append(hf)
            mat = np.zeros((4, 4), dtype=np.uint8)
            for r in range(4):
                v = np.zeros(4, dtype=np.uint8)
                v[r] = 1
                for h in tv:
                    if (int(np.sum(v[:2] & h[2:])) + int(np.sum(v[2:] & h[:2]))) & 1:
                        v = v ^ h
                mat[r] = v
            seen.add(mat.tobytes())
        self.assertEqual(len(seen), 720)

    def test_clifford_144qubit_syndrome_and_born_pinning_basis_invariance(self):
        rng = np.random.default_rng(144)
        sim = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
        bell = sim.bell_pairs_tableau(16)
        circ = sim.sample_clifford_circuit(rng)
        enc = sim.encode_with_ancillas(bell, circ)
        packed = sim.pack_tableau(enc)
        self.assertEqual(len(packed), 5202)
        ok, prob, nk, rec = sim.project_ancilla_syndromes(sim.unpack_tableau(packed, 144), circ, rng)
        self.assertTrue(ok)
        self.assertEqual(prob, 1.0)
        self.assertEqual(nk, 0)
        self.assertTrue(np.array_equal(rec, bell))

        # Born pinning via deterministic callback over canonical RREF bytes: invariant under GL(P, F_2) row ops
        sim_small = SymplecticCliffordSimulator(num_data=2, num_syndrome=2)
        repl = sim_small.computational_basis_tableau([0, 0, 0, 0])
        alt = repl.copy()
        gs = int(np.sum(_pauli_g_phase_rows(alt[0, :4], alt[0, 4:8], alt[1, :4], alt[1, 4:8])))
        alt[0, 8] ^= np.uint8(int(alt[1, 8]) ^ int((gs & 3) == 2))
        alt[0, :8] ^= alt[1, :8]
        alt = alt[[3, 0, 2, 1]]

        def pinned_coins(canon_bytes: bytes, k: int) -> np.ndarray:
            crc = zlib.crc32(canon_bytes)
            return np.array([(crc >> i) & 1 for i in range(k)], dtype=np.uint8)

        for _ in range(30):
            c_s = sim_small.sample_clifford_circuit(rng)
            ok1, _, nk1, _ = sim_small.project_ancilla_syndromes(repl, c_s, pinned_coins)
            ok2, _, nk2, _ = sim_small.project_ancilla_syndromes(alt, c_s, pinned_coins)
            if nk1 is not None and nk1 > 0:
                self.assertEqual(nk1, nk2)
                self.assertEqual(ok1, ok2)
                break
        else:
            self.fail("no sampled circuit produced random ancilla outcomes")

    def test_affine_flag_born_pinning_order_history_and_tv_zero(self):
        rng = np.random.default_rng(31415)
        sim5 = SymplecticCliffordSimulator(num_data=2, num_syndrome=3)

        # 1. Generator gauge invariance, sequential order invariance, and history invariance
        for _ in range(40):
            circ = sim5.sample_clifford_circuit(rng)
            tab = sim5.encode_with_ancillas(sim5.bell_pairs_tableau(2), circ)
            perm = rng.permutation(5)
            c_mask = rng.integers(0, 2, size=5, dtype=np.uint8)

            # Apply a GL(5, F_2) row operation + row permutation to verify gauge invariance
            gauged = tab.copy()
            gs = int(np.sum(_pauli_g_phase_rows(gauged[0, :5], gauged[0, 5:10], gauged[1, :5], gauged[1, 5:10])))
            gauged[0, 10] ^= np.uint8(int(gauged[1, 10]) ^ int((gs & 3) == 2))
            gauged[0, :10] ^= gauged[1, :10]
            gauged = gauged[[4, 0, 2, 1, 3]]

            x_joint = affine_flag_born_pin(tab, perm=perm, c_mask=c_mask)
            self.assertTrue(np.array_equal(x_joint, affine_flag_born_pin(gauged, perm=perm, c_mask=c_mask)))

            ord1 = rng.permutation(5)
            ord2 = rng.permutation(5)
            b1, post1 = sim5.measure_z(tab, ord1, coin_source=(perm, c_mask))
            b2, post2 = sim5.measure_z(gauged, ord2, coin_source=(perm, c_mask))
            u1 = np.empty(5, dtype=np.uint8)
            u2 = np.empty(5, dtype=np.uint8)
            u1[ord1] = b1
            u2[ord2] = b2
            self.assertTrue(np.array_equal(u1, x_joint))
            self.assertTrue(np.array_equal(u2, x_joint))
            self.assertTrue(np.array_equal(post1, post2))

            # Split 2-stage partial measurement (separate stateless calls) vs reversed 2-stage measurement
            b_s1, mid_a = sim5.measure_z(tab, [0], coin_source=(perm, c_mask))
            b_s2, mid_a = sim5.measure_z(mid_a, [2], coin_source=(perm, c_mask))
            b_r1, mid_b = sim5.measure_z(tab, [2], coin_source=(perm, c_mask))
            b_r2, mid_b = sim5.measure_z(mid_b, [0], coin_source=(perm, c_mask))
            self.assertEqual((int(b_s1[0]), int(b_s2[0])), (int(x_joint[0]), int(x_joint[2])))
            self.assertEqual((int(b_r2[0]), int(b_r1[0])), (int(x_joint[0]), int(x_joint[2])))
            self.assertTrue(np.array_equal(mid_a, mid_b))

        # 2. Exhaustive TV == 0 Born rule check over all c_mask in {0, 1}^4
        sim4 = SymplecticCliffordSimulator(num_data=2, num_syndrome=2)
        for _ in range(15):
            tab4 = sim4.encode_with_ancillas(sim4.bell_pairs_tableau(2), sim4.sample_clifford_circuit(rng))
            perm4 = rng.permutation(4)
            counts = {}
            for m_int in range(16):
                c_vec = np.array([(m_int >> i) & 1 for i in range(4)], dtype=np.uint8)
                key = tuple(int(v) for v in affine_flag_born_pin(tab4, perm=perm4, c_mask=c_vec))
                counts[key] = counts.get(key, 0) + 1
            expected_hits = 16 // len(counts)
            self.assertTrue(all(v == expected_hits for v in counts.values()))

    def test_statevector_expander_and_neg_zero_canonicalization(self):
        rng = np.random.default_rng(55)
        qsim = QuantumExpanderSimulator(num_data=3, num_ancillas=5, depth=12)
        psi = np.ones(8, dtype=np.complex128) / np.sqrt(8.0)
        circ = qsim.sample_circuit(rng)
        scr = qsim.forward_circuit(psi, circ)
        ok, prob, rec = qsim.project_ancillas(scr, circ, rng)
        self.assertTrue(ok)
        self.assertAlmostEqual(prob, 1.0, places=11)
        self.assertAlmostEqual(float(abs(np.vdot(psi, rec)) ** 2), 1.0, places=11)

        a1 = scr.copy()
        a1[0] = 0.0 + 0.0j
        a1 /= np.linalg.norm(a1)
        a2 = a1.copy()
        a2[0] = complex(-0.0, -0.0)
        self.assertEqual(qsim.canonical_state_bytes(a1), qsim.canonical_state_bytes(a2))

        z_gate = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        scr_z_err = apply_1q_gate(scr, qsim.P, 0, z_gate)
        pz, _ = qsim.ancilla_zero_probability(scr_z_err, circ)
        self.assertLess(pz, 0.25)

    def test_pure_exchange_rvb_singlet_invariance_and_kramers_cse(self):
        rng = np.random.default_rng(1928)

        # 1. Isotropic Heisenberg RVB singlet evolution: exact SU(2) global rotation immunity
        heis = ExchangeSpinSimulator(num_data=4, num_ancillas=6, depth=10, interaction="heisenberg")
        psi0 = heis.singlet_dimer_state(4)
        circ = heis.sample_circuit(rng)
        evolved = heis.forward_with_singlet_ancillas(psi0, circ)

        # Global SU(2) rotation exp(-i * 0.73 * Y / 2)^{otimes 10} leaves S_tot = 0 RVB state strictly invariant
        theta = 0.73
        ry = np.array(
            [[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]],
            dtype=np.complex128,
        )
        rotated = evolved.copy()
        for site in range(heis.P):
            rotated = apply_1q_gate(rotated, heis.P, site, ry)
        p_clean, rec = heis.project_singlet_ancillas(rotated, circ)
        self.assertAlmostEqual(p_clean, 1.0, places=12)
        self.assertAlmostEqual(float(abs(np.vdot(psi0, rec)) ** 2), 1.0, places=12)

        # Local single-spin Z perturbation excites S_tot = 0 -> 1 triplet sector
        z_gate = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        p_err, _ = heis.project_singlet_ancillas(apply_1q_gate(evolved, heis.P, 0, z_gate), circ)
        self.assertLess(p_err, 0.35)

        # 2. Odd-P Kramers degeneracy (Theta^2 = -1), Floquet TRS, and CSE vs chiral CUE control
        cse = ExchangeSpinSimulator(num_data=7, num_ancillas=0, depth=6, interaction="xyz_dm", palindromic=True)
        circ_cse = cse.sample_circuit(rng)
        self.assertLess(cse.floquet_time_reversal_error(circ_cse), 1e-13)
        phases = cse.floquet_eigenphases(circ_cse)
        _, splits = kramers_doublet_splittings(phases)
        self.assertLess(float(np.max(splits)), 1e-12)
        # Raw un-collapsed gap ratio must reflect zero intra-doublet spacings (~0), while Kramers collapse yields CSE
        self.assertLess(adjacent_gap_ratio(phases, kramers_doublets=False), 1e-10)
        self.assertGreater(adjacent_gap_ratio(phases, kramers_doublets=True), 0.56)

        # Chiral non-palindromic driving with the SAME Theta-even XYZ+DM bonds breaks Theta U_F Theta^-1 = U_F^-1
        chiral_odd = ExchangeSpinSimulator(num_data=7, num_ancillas=0, depth=10, interaction="xyz_dm", palindromic=False)
        circ_chiral = chiral_odd.sample_circuit(rng)
        self.assertGreater(chiral_odd.floquet_time_reversal_error(circ_chiral), 0.5)
        phases_chiral = chiral_odd.floquet_eigenphases(circ_chiral)
        with self.assertRaises(ValueError):
            adjacent_gap_ratio(phases_chiral, kramers_doublets=True)

        # Branch-cut invariance when a Kramers doublet straddles +-pi on S^1
        base_centers = np.array([-3.141592653589793, -1.7, -0.4, 1.1, 2.3], dtype=np.float64)
        straddled = np.sort(np.concatenate([base_centers - 4e-15, base_centers + 4e-15]))
        shifted = np.mod(straddled + 0.5 + np.pi, 2.0 * np.pi) - np.pi
        _, sp_straddled = kramers_doublet_splittings(straddled)
        self.assertLess(float(np.max(sp_straddled)), 1e-13)
        self.assertAlmostEqual(
            adjacent_gap_ratio(straddled, kramers_doublets=True),
            adjacent_gap_ratio(shifted, kramers_doublets=True),
            places=12,
        )

        # Unitarity of symmetry-resolved Floquet blocks across all (interaction, P % 2) combinations
        for p_test, inter in [(6, "heisenberg"), (7, "heisenberg"), (6, "xyz"), (7, "xyz"), (6, "xyz_dm")]:
            sim_u = ExchangeSpinSimulator(num_data=p_test, num_ancillas=0, depth=4, interaction=inter, palindromic=True)
            u_sec = sim_u.floquet_operator(sim_u.sample_circuit(rng), resolve_symmetry=True)
            self.assertLess(float(np.linalg.norm(u_sec.conj().T @ u_sec - np.eye(u_sec.shape[0]))), 1e-12)

    def test_kitaev_toric_code_and_honeycomb_nonabelian_phases(self):
        rng = np.random.default_rng(2006)

        # 1. Abelian Z_2 Toric Code: closed-loop Born pinning, e-m braiding (-1), and Kitaev-Preskill S_topo = -1
        tc = KitaevToricCode(lx=6, ly=6)
        for sx in (0, 1):
            for sy in (0, 1):
                gs = tc.ground_state_tableau(logical_basis="Z", sector=(sx, sy))
                loop = tc.sample_closed_loop_config(
                    gs, perm=rng.permutation(tc.P), c_mask=rng.integers(0, 2, size=tc.P, dtype=np.uint8)
                )
                closed, wind = tc.verify_closed_loop_config(loop)
                self.assertTrue(closed)
                self.assertEqual(wind, (sx, sy))

        # Verify O(P) graphic-matroid Born pinning matches dense O(P^3) affine_flag_born_pin bit-for-bit
        for l_basis in ("Z", "X"):
            for sec in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                gs_b = tc.ground_state_tableau(logical_basis=l_basis, sector=sec)
                p_ord = rng.permutation(tc.P)
                c_vec = rng.integers(0, 2, size=tc.P, dtype=np.uint8)
                self.assertTrue(
                    np.array_equal(
                        affine_flag_born_pin(gs_b, perm=p_ord, c_mask=c_vec),
                        tc.sample_closed_loop_config_graph(logical_basis=l_basis, sector=sec, perm=p_ord, c_mask=c_vec),
                    )
                )
        tc2k = KitaevToricCode(lx=50, ly=20)  # P = 2,000 link spins
        ok2k, w2k = tc2k.verify_closed_loop_config(
            tc2k.sample_closed_loop_config_graph(
                logical_basis="Z",
                sector=(1, 1),
                perm=rng.permutation(tc2k.P),
                c_mask=rng.integers(0, 2, size=tc2k.P, dtype=np.uint8),
            )
        )
        self.assertTrue(ok2k)
        self.assertEqual(w2k, (1, 1))

        gs0 = tc.ground_state_tableau(logical_basis="Z", sector=(0, 0))
        self.assertEqual(tc.kitaev_preskill_topological_entropy(gs0, margin=1.0), -1)
        tc8 = KitaevToricCode(lx=8, ly=8)
        gs8 = tc8.ground_state_tableau(logical_basis="X", sector=(1, 0))
        self.assertEqual(tc8.kitaev_preskill_topological_entropy(gs8, margin=1.0), -1)
        self.assertEqual(tc8.kitaev_preskill_topological_entropy(gs8, margin=1.5), -1)
        triv8 = np.zeros((tc8.P, 2 * tc8.P + 1), dtype=np.uint8)
        triv8[np.arange(tc8.P), np.arange(tc8.P)] = 1
        self.assertEqual(tc8.kitaev_preskill_topological_entropy(triv8, margin=1.0), 0)
        m_pair = tc.apply_m_string(gs0, [tc.h_link(1, 2), tc.h_link(1, 3)])
        stars, plaqs = tc.syndromes(m_pair)
        self.assertTrue(np.all(stars == 1))
        self.assertEqual(int(np.sum(plaqs == -1)), 2)
        z_loop = np.zeros(tc.P, dtype=np.uint8)
        z_loop[tc.plaquette_links(1, 1)] = 1
        zeros = np.zeros(tc.P, dtype=np.uint8)
        self.assertEqual(tc.pauli_expectation(gs0, zeros, z_loop), 1)
        self.assertEqual(tc.pauli_expectation(m_pair, zeros, z_loop), -1)

        # 2. Exact 2^8 spin-space vs Majorana cross-check on 2x2 honeycomb torus
        hc8 = KitaevHoneycombModel(2, 2, jx=1.0, jy=0.9, jz=1.1, kappa=0.22)
        e_spin, e_maj, comm_err = hc8.exact_spin_flux_free_check()
        self.assertLess(comm_err, 1e-13)
        self.assertAlmostEqual(e_spin, e_maj, places=12)

        # 3. Chern numbers & pi-flux Majorana zero modes (static & zero-field chiral 3-step Floquet)
        hc_a = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=2.5, kappa=0.25)
        hc_b = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
        self.assertEqual(hc_a.chern_number(nk=21), 0)
        self.assertEqual(hc_b.chern_number(nk=21), 1)
        self.assertEqual(hc_b.chern_number(nk=21, floquet_tau=0.35, floquet_order="xyz"), 1)
        self.assertEqual(hc_b.chern_number(nk=21, floquet_tau=0.35, floquet_order="zyx"), -1)
        # Anomalous chiral Floquet phase at tau=0.70: band Chern nu_F = 0, yet RLBL (W_0, W_pi) = (1, 1)
        hc_f = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        self.assertEqual(hc_f.floquet_winding_numbers(0.35, nk=18, nt_seg=8), (1, 0))
        self.assertEqual(hc_f.floquet_winding_numbers(0.70, nk=18, nt_seg=8), (1, 1))
        self.assertEqual(hc_f.chern_number(nk=21, floquet_tau=0.70, floquet_order="xyz"), 0)

        u_va = hc_a.insert_vortex_pair(hc_a.uniform_flux_bonds(), (2, 2), (2, 8))
        u_vb = hc_b.insert_vortex_pair(hc_b.uniform_flux_bonds(), (2, 2), (2, 8))
        self.assertGreater(float(np.min(np.abs(hc_a.majorana_spectrum(u_va)))), 0.4)
        self.assertLess(float(np.min(np.abs(hc_b.majorana_spectrum(u_vb)))), 1e-3)

        # 4. Microscopic Kato 4-vortex braiding: gap protection, path invariance & Spin(4) physical SU(2) lift
        zm4, o12, o23, min_gap = hc_b.braid_four_vortices_kato(
            kappa=0.25, n_interp=5, detour_offset=(3, 3), return_min_gap=True
        )
        _, o12_alt, _ = hc_b.braid_four_vortices_kato(kappa=0.25, n_interp=5, detour_offset=(4, 3))
        self.assertGreater(min_gap, 0.25)
        self.assertLess(float(np.linalg.norm(o12 - o12_alt)), 0.15)
        self.assertLess(float(np.linalg.norm(o12.T @ o12 - np.eye(4))), 1e-12)
        self.assertLess(float(np.linalg.norm(o23.T @ o23 - np.eye(4))), 1e-12)
        self.assertAlmostEqual(float(np.linalg.det(o12)), 1.0, places=11)
        self.assertGreater(float(np.linalg.norm(o12 @ o23 - o23 @ o12)), 1.9)

        _, u12_even, u12_odd = spinor_fock_lift_so4(o12)
        _, u23_even, u23_odd = spinor_fock_lift_so4(o23)
        for u12_p, u23_p in [(u12_even, u23_even), (u12_odd, u23_odd)]:
            proj_comm = 0.5 * abs(complex(np.trace(u12_p @ u23_p @ u12_p.conj().T @ u23_p.conj().T)))
            self.assertAlmostEqual(proj_comm, 0.5, delta=0.12)

    def test_kitaev_3d_models_and_realtime_dynamics(self):
        rng = np.random.default_rng(3103)

        # 1. 3D Toric Code on T^3: 8 homology sectors, cube Bianchi law, and point-loop Hopf linking (-1)
        tc3 = KitaevToricCode3D(lx=4, ly=4, lz=3)
        for sec in [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
            gs = tc3.ground_state_tableau(logical_basis="Z", sector=sec)
            bits = tc3.sample_flat_z2_connection(
                gs, perm=rng.permutation(tc3.P), c_mask=rng.integers(0, 2, size=tc3.P, dtype=np.uint8)
            )
            flat, hol = tc3.verify_flat_z2_connection(bits)
            self.assertTrue(flat)
            self.assertEqual(hol, sec)

        gs0 = tc3.ground_state_tableau(logical_basis="Z", sector=(0, 0, 0))
        m_ring = tc3.apply_m_membrane_patch(
            gs0, [tc3.z_link(1, 1, 1), tc3.z_link(2, 1, 1), tc3.z_link(1, 2, 1), tc3.z_link(2, 2, 1)]
        )
        bianchi_ok, n_flip = tc3.verify_cube_bianchi_law(m_ring)
        self.assertTrue(bianchi_ok)
        self.assertEqual(n_flip, 8)
        linked_z = np.zeros(tc3.P, dtype=np.uint8)
        for q in [
            tc3.z_link(1, 1, 1),
            tc3.x_link(1, 1, 2),
            tc3.x_link(2, 1, 2),
            tc3.z_link(3, 1, 1),
            tc3.x_link(2, 1, 1),
            tc3.x_link(1, 1, 1),
        ]:
            linked_z[q] = 1
        zeros = np.zeros(tc3.P, dtype=np.uint8)
        self.assertEqual(tc3.pauli_expectation(gs0, zeros, linked_z), 1)
        self.assertEqual(tc3.pauli_expectation(m_ring, zeros, linked_z), -1)

        # 2. 3D Hyperhoneycomb (10,3)b: girth == 10, 4*L^3 elementary decagon loops, and 3D Weyl slice Chern jumps
        hh = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
        self.assertEqual(hh.shortest_loop_girth(), 10)
        w10_u0 = hh.plaquette_10_fluxes()
        self.assertEqual(w10_u0.shape, (4, 4, 4, 4))
        self.assertTrue(np.all(w10_u0 == 1.0))
        u_zflip = np.ones(len(hh.bonds), dtype=np.float64)
        u_zflip[0] = -1.0  # single bond flip inverts 8 crystal-symmetric 10-cycles (4 independent elementary loops)
        self.assertEqual(int(np.sum(hh.plaquette_10_fluxes(u_zflip) == -1.0)), 8)
        c_prof = hh.slice_chern_profile(axis=0, k_slices=[0.4, np.pi, 2.0 * np.pi - 0.4], nk=17)
        self.assertEqual(c_prof, [-1, 0, -1])
        hh_f = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        cf_prof = hh_f.slice_chern_profile(
            axis=0, k_slices=[0.4, np.pi, 2.0 * np.pi - 0.4], nk=17, floquet_tau=0.32, floquet_order="xyz"
        )
        self.assertEqual(cf_prof, [-1, 0, -1])

        # 3. Exact real-time dynamical spin correlations vs 2^8 spin evolution & chiral edge vacancy detour
        hc8 = KitaevHoneycombModel(2, 2, jx=1.0, jy=0.85, jz=1.15, kappa=0.23)
        err_aa, err_ab, max_far = hc8.exact_spin_dynamical_correlation_check(np.linspace(0.0, 2.5, 16), bond_type="z")
        self.assertLess(err_aa, 1e-13)
        self.assertLess(err_ab, 1e-13)
        self.assertLess(max_far, 1e-13)

        cyl_r = KitaevHoneycombModel(16, 6, jx=1.0, jy=1.0, jz=1.0, kappa=-0.25)
        cyl_l = KitaevHoneycombModel(16, 6, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
        nrm_r, ret_r, sh_r = cyl_r.propagate_chiral_edge_packet(6.0, center_r1=4, vacancy_r1=7)
        nrm_l, ret_l, sh_l = cyl_l.propagate_chiral_edge_packet(6.0, center_r1=4, vacancy_r1=7)
        self.assertAlmostEqual(nrm_r, 1.0, places=11)
        self.assertAlmostEqual(nrm_l, 1.0, places=11)
        self.assertGreater(ret_r, 0.95)
        self.assertGreater(ret_l, 0.95)
        self.assertGreater(sh_r, 3.5)
        self.assertLess(sh_l, -2.5)

    def test_kitaev_thermodynamics_thermal_hall_and_sqw(self):
        # 1. Half-integer quantized Majorana thermal Hall conductance kappa_xy / T -> nu / 2
        hc_minus = KitaevHoneycombModel(6, 6, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
        hc_plus = KitaevHoneycombModel(6, 6, jx=1.0, jy=1.0, jz=1.0, kappa=-0.25)
        hc_abel = KitaevHoneycombModel(6, 6, jx=1.0, jy=1.0, jz=2.8, kappa=0.20)
        hc_trs = KitaevHoneycombModel(6, 6, jx=1.0, jy=0.9, jz=1.1, kappa=0.0)
        k_minus = hc_minus.thermal_hall_conductance([0.08, 50.0], nk=41)
        k_plus = hc_plus.thermal_hall_conductance([0.08, 50.0], nk=41)
        k_abel = hc_abel.thermal_hall_conductance([0.08, 1.0], nk=31)
        k_trs = hc_trs.thermal_hall_conductance([0.08, 1.0, 10.0], nk=31)
        self.assertAlmostEqual(float(k_minus[0]), 0.5, places=4)
        self.assertAlmostEqual(float(k_plus[0]), -0.5, places=4)
        self.assertLess(abs(float(k_minus[1])), 0.02)
        self.assertLess(abs(float(k_abel[0])), 1e-4)
        self.assertLess(float(np.max(np.abs(k_trs))), 1e-14)

        # 2. Exact parity-projected sector sum vs full 2^P spin canonical ensemble on 2x3 (P = 12)
        hc12 = KitaevHoneycombModel(2, 3, jx=1.0, jy=0.8, jz=1.2, kappa=0.0)
        P = hc12.P
        dim = 1 << P
        idx = np.arange(dim)

        def apply_pauli(mat: np.ndarray, ops: list[tuple[int, str]]) -> np.ndarray:
            xm = 0
            zm = 0
            ph = 1.0 + 0.0j
            for q, ch in ops:
                bit = 1 << (P - 1 - q)
                if ch == "x":
                    xm |= bit
                elif ch == "z":
                    zm |= bit
                else:
                    xm |= bit
                    zm |= bit
                    ph *= 1j
            sg = np.where((np.bitwise_count(idx & zm) & 1) == 1, -1.0, 1.0)
            return ph * sg[:, None] * mat[idx ^ xm]

        eye = np.eye(dim, dtype=np.complex128)
        h_spin = np.zeros((dim, dim), dtype=np.complex128)
        for a, b, ch, jv in hc12.bonds:
            h_spin -= jv * apply_pauli(eye, [(a, ch), (b, ch)])
        ev_s = np.linalg.eigvalsh(h_spin)
        t_grid = np.array([0.15, 0.45, 1.8])
        exact_maj = hc12.thermodynamics_exact_sectors(t_grid, parity_projection=True)
        for k, temp in enumerate(t_grid):
            beta = 1.0 / temp
            w = np.exp(-beta * (ev_s - ev_s[0]))
            z_sp = float(np.sum(w))
            e_sp = float(np.sum(w * ev_s)) / z_sp
            e2_sp = float(np.sum(w * (ev_s**2))) / z_sp
            cv_sp = (beta * beta * (e2_sp - e_sp * e_sp)) / P
            s_sp = (math.log(z_sp) - beta * ev_s[0] + beta * e_sp) / P
            self.assertAlmostEqual(float(exact_maj["energy_per_spin"][k]), e_sp / P, places=12)
            self.assertAlmostEqual(float(exact_maj["specific_heat_per_spin"][k]), cv_sp, places=12)
            self.assertAlmostEqual(float(exact_maj["entropy_per_spin"][k]), s_sp, places=12)

        # 3. Sign-problem-free Majorana QMC consistency & Knolle S(omega) sum rule + 2-vison gap
        unproj_ref = hc12.thermodynamics_exact_sectors([0.04, 0.5, 10.0], parity_projection=False)
        qmc = hc12.thermodynamics_majorana_qmc(
            np.geomspace(0.04, 10.0, 10), n_therm=40, n_sweeps=120, rng=np.random.default_rng(123)
        )
        self.assertAlmostEqual(float(qmc["energy_per_spin"][0]), float(unproj_ref["energy_per_spin"][0]), delta=0.02)
        self.assertAlmostEqual(float(qmc["energy_per_spin"][-1]), float(unproj_ref["energy_per_spin"][-1]), delta=0.02)
        self.assertAlmostEqual(float(qmc["entropy_per_spin"][-1]) / math.log(2.0), 1.0, delta=0.02)

        hc4 = KitaevHoneycombModel(4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        qmc4 = hc4.thermodynamics_majorana_qmc(
            np.geomspace(0.025, 10.0, 12), n_therm=30, n_sweeps=80, rng=np.random.default_rng(7)
        )
        self.assertGreater(float(qmc4["mean_flux"][0]), 0.90)

        hc_dyn = KitaevHoneycombModel(4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        omegas = np.linspace(-18.0, 18.0, 721)
        sqw = hc_dyn.dynamical_structure_factor(omegas, t_max=28.0, n_times=420, eta=0.12)
        dw = float(omegas[1] - omegas[0])
        sum_rule = float(np.trapezoid(sqw["s_local"], dx=dw))
        self.assertAlmostEqual(sum_rule, 1.0, delta=0.025)
        self.assertGreater(float(sqw["two_vison_gap"]), 0.22)
        zero_idx = int(np.argmin(np.abs(omegas)))
        # definition: two-vison gap suppresses omega=0 weight relative to the continuum peak
        self.assertLess(float(sqw["s_q0"][zero_idx]), 0.10 * float(np.max(sqw["s_q0"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
