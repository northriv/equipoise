# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Reproducible scale, representation-payload memory, and wall-clock runtime benchmarks
across Equipoise's algebraic, stabilizer, Majorana, and full-statevector engines:
  - P = 144 & P = 1,024 Pauli stabilizer + `affine_flag_born_pin` (NumPy + optional C++20 NEON)
  - P = 10,000 (`100x50` torus) `KitaevToricCode` exact closed-loop Born pinning (`O(P alpha(P))`)
  - P = 1,152 (`24x24` torus) `KitaevHoneycombModel` Majorana spectrum & P = 512 (`16x16`) Kato braiding
  - P = 18 (`2^18 = 262,144` dim) full `complex128` statevector pure-exchange Floquet evolution
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

from equipoise import (
    ExchangeSpinSimulator,
    KitaevHoneycombModel,
    KitaevToricCode,
    SymplecticCliffordSimulator,
    affine_flag_born_pin,
)

CPP_DIR = pathlib.Path(__file__).resolve().parent.parent / "cpp"
if CPP_DIR.exists():
    sys.path.insert(0, str(CPP_DIR))
try:
    import equipoise_cpp as _ecpp  # type: ignore[import-not-found]
except Exception:
    _ecpp = None


def _fmt_bytes(n_bytes: int) -> str:
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f} KiB"
    return f"{n_bytes / (1024 * 1024):.2f} MiB"


def main() -> None:
    rng = np.random.default_rng(2026)
    print("Equipoise Scale & Representation Benchmarks (payload sizes exclude Python interpreter overhead)\n")

    # 1. P = 144 Stabilizer Clifford + Born pinning
    sim144 = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
    bell16 = sim144.bell_pairs_tableau(16)
    t0 = time.perf_counter()
    c144 = sim144.sample_clifford_circuit(rng)
    enc144 = sim144.encode_with_ancillas(bell16, c144)
    t_enc144_py = (time.perf_counter() - t0) * 1e3
    perm144 = rng.permutation(144).astype(np.int64)
    cm144 = rng.integers(0, 2, size=144, dtype=np.uint8)
    t0 = time.perf_counter()
    pin144_py = affine_flag_born_pin(enc144, perm=perm144, c_mask=cm144)
    t_pin144_py = (time.perf_counter() - t0) * 1e3
    b144 = len(sim144.pack_tableau(enc144))

    cpp144_note = ""
    if _ecpp is not None:
        k144 = _ecpp.SymplecticCliffordKernel(16, 128)
        b_cpp = _ecpp.BitPackedTableau.from_dense(enc144)
        t0 = time.perf_counter()
        pin144_cpp = _ecpp.SymplecticCliffordKernel.affine_flag_born_pin(b_cpp, perm144, cm144)
        t_pin144_cpp = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        cc144 = k144.sample_clifford_circuit_seeded(42)
        _ = k144.encode_with_ancillas(_ecpp.SymplecticCliffordKernel.bell_pairs_packed(16), cc144)
        t_enc144_cpp = (time.perf_counter() - t0) * 1e3
        assert np.array_equal(pin144_py, pin144_cpp)
        cpp144_note = f" | C++ NEON: encode {t_enc144_cpp:.2f} ms, Born pin {t_pin144_cpp:.2f} ms"
    print(
        f"1. Clifford Stabilizer (P=144)   : packed {_fmt_bytes(b144)} | "
        f"Py+NumPy: encode {t_enc144_py:.1f} ms, Born pin {t_pin144_py:.2f} ms{cpp144_note}"
    )

    # 2. P = 1,024 Stabilizer Clifford + Born pinning
    tc1024 = KitaevToricCode(lx=16, ly=32)  # P = 2 * 16 * 32 = 1,024 spins
    gs1024 = tc1024.ground_state_tableau(logical_basis="Z", sector=(1, 0))
    b1024 = len(SymplecticCliffordSimulator.pack_tableau(gs1024))
    perm1024 = rng.permutation(1024).astype(np.int64)
    cm1024 = rng.integers(0, 2, size=1024, dtype=np.uint8)
    t0 = time.perf_counter()
    pin1024_py = affine_flag_born_pin(gs1024, perm=perm1024, c_mask=cm1024)
    t_pin1024_py = (time.perf_counter() - t0) * 1e3

    cpp1024_note = ""
    if _ecpp is not None:
        k1024 = _ecpp.SymplecticCliffordKernel(64, 960)
        b1024_cpp = _ecpp.BitPackedTableau.from_dense(gs1024)
        t0 = time.perf_counter()
        pin1024_cpp = _ecpp.SymplecticCliffordKernel.affine_flag_born_pin(b1024_cpp, perm1024, cm1024)
        t_pin1024_cpp = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        cc1024 = k1024.sample_clifford_circuit_seeded(99)
        _ = k1024.encode_with_ancillas(_ecpp.SymplecticCliffordKernel.bell_pairs_packed(64), cc1024)
        t_enc1024_cpp = (time.perf_counter() - t0) * 1e3
        assert np.array_equal(pin1024_py, pin1024_cpp)
        cpp1024_note = f" | C++ NEON: global Sp(2048) encode {t_enc1024_cpp:.1f} ms, Born pin {t_pin1024_cpp:.2f} ms"
    print(
        f"2. Clifford Stabilizer (P=1,024) : packed {_fmt_bytes(b1024)} | "
        f"Py+NumPy uint64 Born pin {t_pin1024_py:.1f} ms{cpp1024_note}"
    )

    # 3. P = 10,000 Toric Code Closed-Loop Born Pinning (100 x 50 torus)
    tc10k = KitaevToricCode(lx=100, ly=50)
    perm10k = rng.permutation(tc10k.P).astype(np.int64)
    cm10k = rng.integers(0, 2, size=tc10k.P, dtype=np.uint8)
    t0 = time.perf_counter()
    loop10k = tc10k.sample_closed_loop_config_graph(logical_basis="Z", sector=(1, 1), perm=perm10k, c_mask=cm10k)
    t_10k = (time.perf_counter() - t0) * 1e3
    ok10k, wind10k = tc10k.verify_closed_loop_config(loop10k)
    assert ok10k and wind10k == (1, 1)
    assert np.array_equal(
        pin1024_py,
        tc1024.sample_closed_loop_config_graph(logical_basis="Z", sector=(1, 0), perm=perm1024, c_mask=cm1024),
    )
    print(
        f"3. Toric Code Loop Pin (P=10,000): state {_fmt_bytes((tc10k.P + 7) // 8)} (100x50 torus) | "
        f"Py+NumPy O(P) graphic Born pin {t_10k:.1f} ms"
    )

    # 4. P = 1,152 Kitaev Honeycomb Majorana Spectrum (24 x 24 torus) & P = 512 Kato 4-Vortex Braiding
    hc1152 = KitaevHoneycombModel(24, 24, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    u1152 = hc1152.insert_vortex_pair(hc1152.uniform_flux_bonds(), (4, 4), (4, 16))
    k_mat1152 = hc1152.majorana_matrix(u1152)
    t0 = time.perf_counter()
    spec1152 = hc1152.majorana_spectrum(u1152)
    t_maj1152 = (time.perf_counter() - t0) * 1e3
    mzm1152 = float(np.min(np.abs(spec1152)))
    print(
        f"4. Kitaev Honeycomb    (P=1,152) : K(u) {_fmt_bytes(k_mat1152.nbytes)} (24x24 torus) | "
        f"Py+NumPy spectrum {t_maj1152:.1f} ms (2-vortex |E_0| = {mzm1152:.2e})"
    )

    hc512 = KitaevHoneycombModel(16, 16, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    t0 = time.perf_counter()
    _, o12, o23 = hc512.braid_four_vortices_kato(kappa=0.25, n_interp=6)
    t_braid512 = (time.perf_counter() - t0) * 1e3
    print(
        f"5. Kato 4-Vortex Braid (P=512)   : K(u) {_fmt_bytes(hc512.P * hc512.P * 8)} (16x16 torus) | "
        f"Py+NumPy 132-step Kato transport {t_braid512 / 1e3:.2f} s (||[O12,O23]||_F = {np.linalg.norm(o12 @ o23 - o23 @ o12):.4f})"
    )

    # 6. P = 18 Full Statevector Pure-Exchange Floquet Evolution
    ex18 = ExchangeSpinSimulator(num_data=18, num_ancillas=0, depth=8, interaction="heisenberg")
    psi18 = ex18.singlet_dimer_state(18)
    circ18 = ex18.sample_circuit(rng)
    t0 = time.perf_counter()
    psi18_out = ex18.evolve_state(psi18, circ18)
    t_sv18 = (time.perf_counter() - t0) * 1e3
    print(
        f"6. Full Statevector    (P=18)    : psi {_fmt_bytes(psi18_out.nbytes)} (2^18 = 262,144 dim) | "
        f"Py+NumPy 72-gate exchange {t_sv18:.1f} ms"
    )


if __name__ == "__main__":
    main()
