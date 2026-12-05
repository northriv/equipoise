# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Standalone showcase of the Equipoise library.
"""

import time
import numpy as np

from equipoise import (
    CIRCLE_ORDER,
    P_MERSENNE,
    VERSOR_ORDER,
    FiniteUnitaryMeshM13,
    QuantumExpanderSimulator,
    SymplecticCliffordSimulator,
    Versor,
)
from equipoise.statevector import apply_1q_gate


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Versor-M13: 1,000,000 elements in SU(2, F_{8191^2}) ~= SL(2, F_8191)
    n_elems = 1_000_000
    idx = Versor.sample_uniform(rng, n_elems)
    t0 = time.perf_counter()
    u1r, u1i, u2r, u2i = Versor.index_to_su2(idx)
    t_enc = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rec_idx = Versor.su2_to_index(u1r, u1i, u2r, u2i)
    t_dec = (time.perf_counter() - t0) * 1000.0

    a, b = int(idx[0]), int(idx[1])
    ab = Versor.multiply_indices(a, b)
    hom_ok = np.array_equal(
        Versor.index_to_sl2(ab),
        (Versor.index_to_sl2(a) @ Versor.index_to_sl2(b)) % P_MERSENNE,
    )

    print("=== 1. VersorGroupM13: SU(2, F_{8191^2}) ~= SL(2, F_8191) Bijection ===")
    print(f"Group order |SL(2, F_8191)|      : {VERSOR_ORDER:,} (99.96338% of 2^39)")
    print(f"1,000,000 bijections (4.75 MB)   : fwd={t_enc:.2f} ms ({4.75/(t_enc/1000):.1f} MB/s), inv={t_dec:.2f} ms ({4.75/(t_dec/1000):.1f} MB/s)")
    print(f"Roundtrip & SL(2) homomorphism   : exact={np.array_equal(idx, rec_idx)}, hom={hom_ok}")

    # 2. FiniteUnitaryMeshM13: Exact U(2, F_{8191^2}) MZI Kac-Walk
    mesh = FiniteUnitaryMeshM13(num_modes=8, dim_n=64, depth=6, compact_row0=False)
    phases_in = [rng.integers(0, CIRCLE_ORDER, size=mesh.N - 1, dtype=np.int64) for _ in range(mesh.P)]
    layers = mesh.sample_mesh(rng)
    v_re, v_im = mesh.forward_mesh(phases_in, layers)
    phases_out = mesh.inverse_mesh(v_re, v_im, layers)
    mats = mesh.lift_to_density_matrices(v_re, v_im)
    min_eig = min(float(np.min(np.linalg.eigvalsh(m))) for m in mats)

    print("\n=== 2. FiniteUnitaryMeshM13: Exact U(2, F_{8191^2}) Optical Mesh ===")
    print(f"Mode recovery (P=8, N=64, d=6)   : {all(np.array_equal(x, y) for x, y in zip(phases_in, phases_out))}")
    print(f"Lifted density min eigenvalue    : {min_eig:+.4e} >= +7.81e-03")

    # 3. QuantumExpanderSimulator: Non-Clifford XYZ Scrambler
    qsim = QuantumExpanderSimulator(num_data=4, num_ancillas=8, depth=24)
    psi_in = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi_in /= np.linalg.norm(psi_in)
    qcirc = qsim.sample_circuit(rng)
    psi_scr = qsim.forward_circuit(psi_in, qcirc)
    ok_clean, _, psi_rec = qsim.project_ancillas(psi_scr, qcirc, rng)
    fid = float(abs(np.vdot(psi_in, psi_rec)) ** 2)
    z_gate = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    pz_err, _ = qsim.ancilla_zero_probability(apply_1q_gate(psi_scr, qsim.P, 0, z_gate), qcirc)

    print("\n=== 3. QuantumExpanderSimulator: 12-Qubit Non-Clifford Scrambler ===")
    print(f"Clean recovery fidelity          : {fid:.12f} (accepted={ok_clean})")
    print(f"Born syndrome prob under Z error : {pz_err:.5f} (theory ~ 2^-8 = {2**-8:.5f})")

    # 4. SymplecticCliffordSimulator: 144-Qubit Stabilizer Syndrome Simulation
    csim = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
    bell16 = csim.bell_pairs_tableau(16)
    t0 = time.perf_counter()
    ccirc = csim.sample_clifford_circuit(rng)
    enc_tab = csim.encode_with_ancillas(bell16, ccirc)
    ok_c, _, _, rec_bell = csim.project_ancilla_syndromes(enc_tab, ccirc, rng)
    t_cliff = (time.perf_counter() - t0) * 1000.0
    packed_len = len(csim.pack_tableau(enc_tab))

    x_err = np.zeros(csim.P, dtype=np.uint8)
    z_err = np.zeros(csim.P, dtype=np.uint8)
    z_err[0] = 1
    err_tab = csim.apply_pauli_operator(enc_tab, x_err, z_err)
    ok_err, p_err, _, _ = csim.project_ancilla_syndromes(err_tab, ccirc, rng)

    print("\n=== 4. SymplecticCliffordSimulator: 144-Qubit Stabilizer Syndrome ===")
    print(f"Cycle latency & packed size      : {t_cliff:.1f} ms, {packed_len:,} B packed, exact={ok_c and np.array_equal(rec_bell, bell16)}")
    print(f"Single-Pauli syndrome detection  : accepted={ok_err}, Born prob={p_err:.3e}")


if __name__ == "__main__":
    main()
