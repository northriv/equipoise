# Optional C++20 + Eigen + pybind11 Extras (`cpp/`)

Standalone C++20 + `Eigen` (`pybind11`) implementation of the `Equipoise` kernels, kept completely separate from the pure Python + NumPy package in `src/equipoise/` so the main package requires zero C++ build dependencies.

## Highlights

- **Strict Smart-Pointer RAII**: Zero raw `new` / `delete` / `malloc`; all lookup tables, circuits, and bit-packed tableaus are managed via `std::shared_ptr` and `std::unique_ptr`.
- **Bit-Packed `SymplecticCliffordKernel` (`clifford_eigen.hpp`)**:
  - 64-bit word-separated `(X | Z)` layout on `Eigen::Matrix<uint64_t, Dynamic, Dynamic, RowMajor>` (`W = 3` words per block at $P = 144$, scaling up to $P \le 4{,}096$ with NEON word-packed RREF Born pinning).
  - Register-resident ARM64 NEON (`uint64x2_t` / `vbicq_u64` / `vcntq_u8`) symplectic inner product and $\bmod 4$ Pauli $g$-phase sum, plus portable `std::popcount` fallback.
  - Direct $O(k P^2 / 64)$ transvection Pauli conjugation & multi-core **Global Clifford Classical Shadows** (`classical_shadow_batch_seeded`, releasing the Python GIL via Apple GCD / `std::thread`).
- **Large-Scale Kitaev Topological Kernels (`kitaev_eigen.hpp`)**:
  - `ToricCodeCpp`: $O(P\alpha(P))$ flat spanning-forest Born pinning (`P = 1,000,000` spins on a $500 \times 1{,}000$ torus in ~58 ms, bit-for-bit identical to Python).
  - `KitaevHoneycombCpp`: `Eigen::SimplicialLDLT` shift-invert + warm-started subspace Kato parallel transport (`48 x 48` / `P = 4,608` microscopic 4-vortex non-Abelian Ising braiding with Apple GCD leg parallelization), plus ARM64 NEON `vfmaq_f64` ELLPACK-9 Bessel–Chebyshev real-time Majorana propagation (`P = 100,000` spins in ~28 ms).
- **4-Wide SIMD `FiniteUnitaryMeshCpp` (`versor_eigen.hpp`)**:
  - ARM64 NEON `uint32x4_t` branchless Mersenne reduction `(v & 0x1FFF) + (v >> 13)` across mode pairs and in-place 2D Walsh–Hadamard Hermitian lift.
  - Also includes C++ `naive_sl2_unrank_flat` / `naive_sl2_rank_flat` alongside `VersorEngineCpp` for direct C++-to-C++ comparison.
- **Gate-Fused `QuantumExpanderCpp` (`statevector_eigen.hpp`)**:
  - Fuses $1\text{Q}$ $T^k H$ layers into $2\text{Q}$ XYZ entanglers $E_e (G_u \otimes G_v)$ with 9+9-bit split LUT qubit permutation.

## Build, Test, and Benchmark

Requires a C++20 compiler, `Eigen3` headers (auto-detected via `/opt/homebrew/include/eigen3`, `/usr/include/eigen3`, `pkg-config`, or `EIGEN3_INCLUDE_DIR`), `pybind11`, and `setuptools`:

```bash
python3 cpp/setup.py build_ext --inplace
python3 cpp/test_cpp.py
python3 cpp/benchmark.py
```
