# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
"""Benchmark comparing pure-NumPy `equipoise` against standalone `cpp/equipoise_cpp`."""

from __future__ import annotations

from pathlib import Path
import sys
import time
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
)
from equipoise.clifford import _pauli_g_phase_rows  # noqa: E402
import equipoise_cpp as cpp  # noqa: E402


def _naive_inverse_table(p: int) -> np.ndarray:
    inv = np.zeros(p, dtype=np.int64)
    inv[1:] = [pow(x, p - 2, p) for x in range(1, p)]
    return inv


def _naive_unrank_np(idx: np.ndarray, p: int, inv: np.ndarray) -> np.ndarray:
    r, t = idx // p + 1, idx % p
    a, c = r // p, r % p
    nz = a != 0
    b = np.where(nz, t, (-inv[c]) % p)
    d = np.where(nz, ((1 + t * c) % p) * inv[a] % p, t)
    mats = np.empty(idx.shape + (2, 2), dtype=np.int64)
    mats[..., 0, 0], mats[..., 0, 1], mats[..., 1, 0], mats[..., 1, 1] = a, b, c, d
    return mats


def _naive_rank_np(mats: np.ndarray, p: int) -> np.ndarray:
    a, b, c, d = mats[..., 0, 0], mats[..., 0, 1], mats[..., 1, 0], mats[..., 1, 1]
    return (a * p + c - 1) * p + np.where(a != 0, b, d)


def _py_classical_shadow_signs(observables: np.ndarray, circuit, outcome_bits: np.ndarray) -> np.ndarray:
    tab = observables.copy()
    P = len(outcome_bits)
    pauli_bits, transvections = circuit
    G = tab[:, : 2 * P]
    s = tab[:, 2 * P]
    s ^= (((G[:, :P] @ pauli_bits[P:]) ^ (G[:, P:] @ pauli_bits[:P])) & 1).astype(np.uint8)
    for h in transvections:
        ips = ((G[:, :P] @ h[P:]) ^ (G[:, P:] @ h[:P])) & 1
        ac = np.flatnonzero(ips)
        if len(ac) > 0:
            gs = np.sum(_pauli_g_phase_rows(G[ac, :P], G[ac, P:], h[:P], h[P:]), axis=1)
            s[ac] ^= (((gs - 1) & 3) == 2).astype(np.uint8)
            G[ac] ^= h[None, :]
    any_x = np.any(G[:, :P] != 0, axis=1)
    parity = (s ^ ((G[:, P : 2 * P] @ outcome_bits) & 1)) & 1
    out = np.where(parity == 1, -1, 1).astype(np.int8)
    out[any_x] = 0
    return out


def main() -> None:
    rng = np.random.default_rng(42)
    print("Equipoise Bonus Benchmark — Pure NumPy vs C++20 + Eigen + NEON + Smart Pointers")
    print("=" * 80)

    # 1. SL(2, F_8191) Bijection (1,000,000 elements)
    n_items = 1_000_000
    idx = rng.integers(0, VERSOR_ORDER, size=n_items, dtype=np.int64)
    inv_tbl = _naive_inverse_table(P_MERSENNE)
    v_cpp = cpp.VersorEngineCpp()
    _ = v_cpp.index_to_sl2_flat(idx[:1024])

    t0 = time.perf_counter()
    m_np_naive = _naive_unrank_np(idx, P_MERSENNE, inv_tbl)
    t1 = time.perf_counter()
    _ = _naive_rank_np(m_np_naive, P_MERSENNE)
    t2 = time.perf_counter()

    t3 = time.perf_counter()
    m_np_versor = Versor.index_to_sl2(idx)
    t4 = time.perf_counter()
    _ = Versor.sl2_to_index(m_np_versor)
    t5 = time.perf_counter()

    t6 = time.perf_counter()
    m_cpp_naive = v_cpp.naive_sl2_unrank_flat(idx)
    t7 = time.perf_counter()
    _ = v_cpp.naive_sl2_rank_flat(m_cpp_naive)
    t8 = time.perf_counter()

    t9 = time.perf_counter()
    m_cpp_versor = v_cpp.index_to_sl2_flat(idx)
    t10 = time.perf_counter()
    _ = v_cpp.sl2_flat_to_index(m_cpp_versor)
    t11 = time.perf_counter()

    print("\n[1] SL(2, F_8191) Bijection (1,000,000 elements)")
    print(f"  NumPy naive_sl2   : unrank {1e3*(t1-t0):6.2f} ms | rank {1e3*(t2-t1):6.2f} ms")
    print(f"  NumPy Versor      : unrank {1e3*(t4-t3):6.2f} ms | rank {1e3*(t5-t4):6.2f} ms")
    print(f"  C++   naive_sl2   : unrank {1e3*(t7-t6):6.2f} ms | rank {1e3*(t8-t7):6.2f} ms")
    print(f"  C++   Versor      : unrank {1e3*(t10-t9):6.2f} ms | rank {1e3*(t11-t10):6.2f} ms")

    # 2. FiniteUnitaryMeshM13 (P=8, N=64, depth=8)
    mesh_py = FiniteUnitaryMeshM13(num_modes=8, dim_n=64, depth=8, compact_row0=False)
    mesh_cpp = cpp.FiniteUnitaryMeshCpp(num_modes=8, dim_n=64, depth=8, compact_row0=False)
    phases_list = [rng.integers(0, CIRCLE_ORDER, size=63, dtype=np.int64) for _ in range(8)]
    phases_mat = np.vstack(phases_list)
    layers_py = mesh_py.sample_mesh(rng)
    circ_mzi_cpp = mesh_cpp.sample_mesh_seeded(77)

    t0 = time.perf_counter()
    vr_p, vi_p = mesh_py.forward_mesh(phases_list, layers_py)
    _ = mesh_py.inverse_mesh(vr_p, vi_p, layers_py)
    _ = mesh_py.lift_to_density_matrices(vr_p, vi_p)
    t_mzi_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    vr_c, vi_c = mesh_cpp.forward_mesh(phases_mat, circ_mzi_cpp)
    _ = mesh_cpp.inverse_mesh(vr_c, vi_c, circ_mzi_cpp)
    _ = mesh_cpp.lift_to_density_matrices(vr_c, vi_c)
    t_mzi_cpp = time.perf_counter() - t0
    print("\n[2] FiniteUnitaryMeshM13 (P=8 modes, N=64, depth=8: forward + inverse + PSD lift)")
    print(f"  NumPy : {1e3*t_mzi_py:7.2f} ms | C++ Eigen/NEON : {1e3*t_mzi_cpp:7.2f} ms ({t_mzi_py/t_mzi_cpp:5.1f}x speedup)")

    # 3. 144-Qubit Stabilizer Pipeline
    n_trials = 25
    sim_py = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
    kernel = cpp.SymplecticCliffordKernel(num_data=16, num_syndrome=128)
    bell_py = sim_py.bell_pairs_tableau(16)
    bell_cpp = kernel.bell_pairs_packed(16)

    def born_pin(canon_bytes: bytes, k: int) -> np.ndarray:
        c = zlib.crc32(canon_bytes)
        return np.array([(c >> i) & 1 for i in range(k)], dtype=np.uint8)

    t0 = time.perf_counter()
    for _ in range(n_trials):
        c_py = sim_py.sample_clifford_circuit(rng)
    t_samp_py = (time.perf_counter() - t0) / n_trials

    t0 = time.perf_counter()
    for s in range(n_trials):
        c_cpp = kernel.sample_clifford_circuit_seeded(10_000 + s)
    t_samp_cpp = (time.perf_counter() - t0) / n_trials

    t0 = time.perf_counter()
    for _ in range(n_trials):
        enc_p = sim_py.encode_with_ancillas(bell_py, c_py)
        _ = sim_py.project_ancilla_syndromes(enc_p, c_py, born_pin)
    t_pipe_py = (time.perf_counter() - t0) / n_trials

    t0 = time.perf_counter()
    for _ in range(n_trials):
        enc_c = kernel.encode_with_ancillas(bell_cpp, c_cpp)
        _ = kernel.project_ancilla_core(enc_c, c_cpp)
    t_pipe_cpp = (time.perf_counter() - t0) / n_trials

    print("\n[3] 144-Qubit Stabilizer Pipeline (Sp(288, F_2), per shot)")
    print(
        f"  Koenig-Smolin sample : NumPy {1e3*t_samp_py:7.3f} ms | C++ {1e6*t_samp_cpp:7.1f} us "
        f"({t_samp_py/t_samp_cpp:5.1f}x speedup)"
    )
    print(
        f"  Encode + RREF + proj : NumPy {1e3*t_pipe_py:7.3f} ms | C++ {1e6*t_pipe_cpp:7.1f} us "
        f"({t_pipe_py/t_pipe_cpp:5.1f}x speedup)"
    )

    # 4. 144-Qubit Global Clifford Classical Shadows
    k_obs = 16
    obs_py = rng.integers(0, 2, size=(k_obs, 2 * 144 + 1), dtype=np.uint8)
    obs_cpp = cpp.BitPackedTableau.from_dense(obs_py)
    b_out = rng.integers(0, 2, size=144, dtype=np.uint8)
    circuits_cpp = [kernel.sample_clifford_circuit_seeded(50_000 + i) for i in range(200)]
    circuits_py = []
    for cc in circuits_cpp[:20]:
        pb, tvm = cc.to_python_tuple()
        circuits_py.append((pb, [tvm[r] for r in range(tvm.shape[0])]))

    t0 = time.perf_counter()
    for cp in circuits_py:
        _ = _py_classical_shadow_signs(obs_py, cp, b_out)
    t_sh_py = (time.perf_counter() - t0) / len(circuits_py)

    t0 = time.perf_counter()
    for cc in circuits_cpp:
        _ = kernel.classical_shadow_signs(obs_cpp, cc, b_out)
    t_sh_cpp = (time.perf_counter() - t0) / len(circuits_cpp)

    m_batch = 1_000
    seeds_b = np.arange(100_000, 100_000 + m_batch, dtype=np.uint64)
    outcomes_b = rng.integers(0, 2, size=(m_batch, 144), dtype=np.uint8)
    _ = kernel.classical_shadow_batch_seeded(obs_cpp, seeds_b[:32], outcomes_b[:32])
    t0 = time.perf_counter()
    _ = kernel.classical_shadow_batch_seeded(obs_cpp, seeds_b, outcomes_b)
    t_batch_cpp = time.perf_counter() - t0
    est_batch_py = m_batch * (t_samp_py + t_sh_py)

    print(f"\n[4] 144-Qubit Global Clifford Classical Shadows (k={k_obs} observables)")
    print(
        f"  1-Core NEON shadow   : NumPy {1e3*t_sh_py:7.3f} ms | C++ {1e6*t_sh_cpp:7.1f} us "
        f"({t_sh_py/t_sh_cpp:5.1f}x speedup)"
    )
    print(
        f"  Multi-Core batch     : 1,000 full snapshots in {1e3*t_batch_cpp:6.2f} ms "
        f"(vs ~{1e3*est_batch_py:,.0f} ms NumPy => {est_batch_py/t_batch_cpp:6.1f}x speedup)"
    )

    # 5. Statevector QuantumExpanderSimulator (14 qubits, depth=24)
    q_py = QuantumExpanderSimulator(num_data=6, num_ancillas=8, depth=24)
    q_cpp = cpp.QuantumExpanderCpp(num_data=6, num_ancillas=8, depth=24)
    psi_d = rng.normal(size=64) + 1j * rng.normal(size=64)
    psi_d /= np.linalg.norm(psi_d)
    q_circ_py = q_py.sample_circuit(rng)
    q_circ_cpp = cpp.ExpanderCircuitCpp.from_python_tuple(q_circ_py)

    t0 = time.perf_counter()
    scr_p = q_py.forward_circuit(psi_d, q_circ_py)
    _ = q_py.ancilla_zero_probability(scr_p, q_circ_py)
    t_sv_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    scr_c = q_cpp.forward_circuit(psi_d, q_circ_cpp)
    _ = q_cpp.ancilla_zero_probability(scr_c, q_circ_cpp)
    t_sv_cpp = time.perf_counter() - t0

    print("\n[5] Non-Clifford Statevector Expander (P=14 qubits, depth=24, forward + inverse)")
    print(f"  NumPy : {1e3*t_sv_py:7.2f} ms | C++ Eigen : {1e3*t_sv_cpp:7.2f} ms ({t_sv_py/t_sv_cpp:5.1f}x speedup)")

    # 6. kamestm Causal-Wavefront QMC & Cooperative [111] CAMPS + kamepoolalloc Telemetry
    hc8 = cpp.KitaevHoneycombCpp(8, 8, 1.0, 1.0, 1.0, 0.0)
    temps_qmc = np.geomspace(0.01, 10.0, 32)
    _ = hc8.thermodynamics_qmc_parallel(temps_qmc, n_therm=4, n_sweeps=8, swap_interval=1, seed=1, use_stm_wavefront=True)
    t0 = time.perf_counter()
    r_bar = hc8.thermodynamics_qmc_parallel(
        temps_qmc, n_therm=30, n_sweeps=90, swap_interval=1, seed=2026, n_bins=5, use_stm_wavefront=False
    )
    dt_bar = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_stm = hc8.thermodynamics_qmc_parallel(
        temps_qmc, n_therm=30, n_sweeps=90, swap_interval=1, seed=2026, n_bins=5, use_stm_wavefront=True
    )
    dt_stm = time.perf_counter() - t0
    max_de = float(np.max(np.abs(r_stm["energy_per_spin"] - r_bar["energy_per_spin"])))

    h_vals = np.linspace(0.0, 0.80, 9) / np.sqrt(3.0)
    t0 = time.perf_counter()
    for i, hv in enumerate(h_vals):
        km = cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, float(hv), float(hv), float(hv), False, True)
        _ = km.run_camps(chi_max=14, n_sweeps=8, mode=2, seed=42 + 1000 * i, n_trials=2)
    dt_c_seq = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_stm = cpp.KitaevMagneticCampsCpp.scan_field_111_stm(
        l1=3, l2=3, jx=-1.0, jy=-1.0, jz=-1.0, periodic_x=False, periodic_y=True,
        h_values=h_vals, chi_max=14, n_sweeps=8, n_trials=2, coop_rounds=1, seed=42
    )
    dt_c_stm = time.perf_counter() - t0
    pst = cpp.kame_pool_stats()

    print("\n[6] kamestm & kamepoolalloc Lock-Free Concurrency")
    print(
        f"  32-Replica 2D QMC    : Barrier {1e3*dt_bar:7.1f} ms | kamestm Wavefront {1e3*dt_stm:7.1f} ms "
        f"({dt_bar/dt_stm:4.2f}x, commits={int(r_stm['stm_commits'])}, max|dE|={max_de:.1e})"
    )
    print(
        f"  9-Field [111] CAMPS  : Per-field {1e3*dt_c_seq:7.1f} ms | kamestm Coop {1e3*dt_c_stm:7.1f} ms "
        f"({dt_c_seq/dt_c_stm:4.2f}x, commits={int(c_stm['stm_commits'])}, coop_gains={int(c_stm['coop_improvements'])})"
    )
    print(
        f"  kamepoolalloc stats  : regions={int(pst['regions_populated'])}, "
        f"reserved={int(pst['bytes_reserved'])//(1024*1024)} MiB, chunks_live={int(pst['chunks_live'])}"
    )


if __name__ == "__main__":
    main()
