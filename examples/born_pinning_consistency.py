# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Comparison of naive state-hash Born pinning vs O(P^3) affine-flag Born pinning:
  1. Sequential commuting Z-measurement order invariance (naive hash fails ~92%, affine flag 0%).
  2. Exact Born marginal & conditional distribution (TV == 0 over c_mask in {0, 1}^P).
  3. Bell / Bohmian non-locality boundary under space-like separated local Hadamard gates.
"""

from __future__ import annotations

import collections
import hashlib
import itertools

import numpy as np

from equipoise import (
    SymplecticCliffordSimulator,
    affine_flag_born_pin,
    canonicalize_stabilizer_rref,
)


def main() -> None:
    rng = np.random.default_rng(1234)
    P = 5
    sim = SymplecticCliffordSimulator(num_data=2, num_syndrome=3)

    # 1. Sequential commuting Z-measurement order invariance across 200 random 5-qubit stabilizer states
    naive_mismatches = 0
    flag_mismatches = 0
    n_trials = 200

    for t in range(n_trials):
        circ = sim.sample_clifford_circuit(rng)
        state_tab = sim.encode_with_ancillas(sim.computational_basis_tableau([0, 0]), circ)
        order_a = rng.permutation(P)
        order_b = rng.permutation(P)

        def state_hash_coin(canon_bytes: bytes, q: int, trial: int = t) -> int:
            return hashlib.sha256(canon_bytes + bytes([q, trial & 0xFF])).digest()[0] & 1

        bits_a_hash, _ = sim.measure_z(state_tab, order_a, coin_source=state_hash_coin)
        bits_b_hash, _ = sim.measure_z(state_tab, order_b, coin_source=state_hash_coin)
        out_a_hash = np.empty(P, dtype=np.uint8)
        out_b_hash = np.empty(P, dtype=np.uint8)
        out_a_hash[order_a] = bits_a_hash
        out_b_hash[order_b] = bits_b_hash
        if not np.array_equal(out_a_hash, out_b_hash):
            naive_mismatches += 1

        perm_key = rng.permutation(P)
        c_key = rng.integers(0, 2, size=P, dtype=np.uint8)
        bits_a_flag, post_a = sim.measure_z(state_tab, order_a, coin_source=(perm_key, c_key))
        bits_b_flag, post_b = sim.measure_z(state_tab, order_b, coin_source=(perm_key, c_key))
        out_a_flag = np.empty(P, dtype=np.uint8)
        out_b_flag = np.empty(P, dtype=np.uint8)
        out_a_flag[order_a] = bits_a_flag
        out_b_flag[order_b] = bits_b_flag
        x_joint = affine_flag_born_pin(state_tab, perm=perm_key, c_mask=c_key)
        if not (
            np.array_equal(out_a_flag, out_b_flag)
            and np.array_equal(out_a_flag, x_joint)
            and np.array_equal(post_a, post_b)
        ):
            flag_mismatches += 1

    print(f"1. Sequential Z-measurement order mismatches ({n_trials} random 5Q stabilizer states)")
    print(f"   Naive Hash(canonical_RREF) : {naive_mismatches}/{n_trials} mismatches")
    print(f"   Affine-Flag Born pinning   : {flag_mismatches}/{n_trials} mismatches")

    # 2. Exhaustive TV == 0 Born distribution check over all 2^4 = 16 c_mask keys on 4-qubit states
    sim4 = SymplecticCliffordSimulator(num_data=2, num_syndrome=2)
    max_tv = 0.0
    for _ in range(30):
        tab4 = sim4.encode_with_ancillas(sim4.bell_pairs_tableau(2), sim4.sample_clifford_circuit(rng))
        counts = collections.Counter()
        for mask_int in range(16):
            c_vec = np.array([(mask_int >> i) & 1 for i in range(4)], dtype=np.uint8)
            counts[tuple(int(v) for v in affine_flag_born_pin(tab4, c_mask=c_vec))] += 1
        probs = np.array(list(counts.values()), dtype=np.float64) / 16.0
        tv = 0.5 * float(np.sum(np.abs(probs - 1.0 / len(counts))))
        max_tv = max(max_tv, tv)
    print(f"\n2. Exhaustive Born distribution check (30 random 4Q entangled states): max TV = {max_tv:.1f}")

    # 3. Bell / Bohmian non-locality boundary under Bob's local Hadamard gate on a Bell pair
    bell2 = SymplecticCliffordSimulator.bell_pairs_tableau(2)
    gb, sb = bell2[:, :4].copy(), bell2[:, 4].copy()
    gb[:, [1, 3]] = gb[:, [3, 1]]  # Local Hadamard H_1 on Bob's qubit
    gb_c, sb_c = canonicalize_stabilizer_rref(gb, sb, 2)
    bell2_bob_h = np.hstack([gb_c, sb_c[:, None]])

    flips = 0
    for perm2 in ([0, 1], [1, 0]):
        for c0, c1 in itertools.product([0, 1], repeat=2):
            z0_before = int(affine_flag_born_pin(bell2, perm=perm2, c_mask=[c0, c1])[0])
            z0_after = int(affine_flag_born_pin(bell2_bob_h, perm=perm2, c_mask=[c0, c1])[0])
            flips += int(z0_before != z0_after)
    print(f"\n3. Bell non-locality boundary on |Phi+>: Alice Z_0 flipped on {flips}/8 keys under Bob H_1")


if __name__ == "__main__":
    main()
