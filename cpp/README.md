# Optional C++20 + Eigen + pybind11 Extras (`cpp/`)

Standalone C++20 + `Eigen` (`pybind11`) implementation of the `Equipoise` kernels, kept completely separate from the pure Python + NumPy package in `src/equipoise/` so the main package requires zero C++ build dependencies.

## Highlights

- **Strict Smart-Pointer RAII**: Zero raw `new` / `delete` / `malloc`; all lookup tables, circuits, and bit-packed tableaus are managed via `std::shared_ptr` and `std::unique_ptr`.
- **Bit-Packed `SymplecticCliffordKernel` (`clifford_eigen.hpp`)**:
  - 64-bit word-separated `(X | Z)` layout on `Eigen::Matrix<uint64_t, Dynamic, Dynamic, RowMajor>` (`W = 3` words per block at `P = 144`, scaling up to `P <= 4,096` with NEON word-packed RREF Born pinning).
  - Register-resident ARM64 NEON (`uint64x2_t` / `vbicq_u64` / `vcntq_u8`) symplectic inner product and mod-4 Pauli phase sum, plus portable `std::popcount` fallback.
  - Direct `O(k P^2 / 64)` transvection Pauli conjugation & multi-core **Global Clifford Classical Shadows** (`classical_shadow_batch_seeded`, releasing the Python GIL via Apple GCD / `std::thread`).
- **Large-Scale Kitaev Topological Kernels (`kitaev_eigen.hpp`)**:
  - `ToricCodeCpp`: $O(P\alpha(P))$ flat spanning-forest Born pinning (`P = 1,000,000` spins on a `500 × 1,000` torus in ~58 ms, bit-for-bit identical to Python).
  - `KitaevHoneycombCpp`: `Eigen::SimplicialLDLT` shift-invert + warm-started subspace Kato parallel transport (`48 × 48` / `P = 4,608` microscopic 4-vortex non-Abelian Ising braiding with Apple GCD leg parallelization), multi-core GCD 56-replica parallel-tempering Majorana QMC with 2-pass `(x, y)`-tree gauge fixing, `O(1)` 4-entry bipartite `G = MᵀM` rank updates, unified `KAME`-inspired discrete geometric residence-time BKL tower selection + ping-pong cache (`sum_p <= 3`) and 2-stage plaquette delayed-acceptance Metropolis (`sum_p > 3`) sharing the identical single-trial transition kernel $P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$ (`TV = 0` across the mode-switch boundary, verified via `exact_plaquette_flux_distribution` and `audit_qmc_single_chain`), and 10-bin Jackknife error bars (`L = 8, 10, 12, 16` / `P = 128..512`, up to 450 sweeps at `16 × 16`, 34.39M MC bond-flip steps), plus ARM64 NEON `vfmaq_f64` ELLPACK-9 Bessel–Chebyshev real-time Majorana propagation (`P = 100,000` spins in ~28 ms).
  - `KitaevHyperhoneycomb3DCpp`: 3D `(10,3)b` hyperhoneycomb sign-problem-free Majorana QMC with translation-symmetric local decagon-loop updates, `O(1)` bipartite rank updates, unified discrete geometric residence-time BKL tower selection + ping-pong cache (`sum_p <= 3`) and Peskun-lossless vacuum-loop 2-stage delayed-acceptance Metropolis (`sum_p > 3`, $P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$, `TV = 0`), 1st-moment free-energy $\beta$ integration for entropy, 10-bin Jackknife error estimation, exact Boltzmann / autocorrelation audit hooks (`exact_plaquette_flux_distribution`, `audit_qmc_single_chain`, `use_hybrid_accel`), and 56-replica GCD parallel tempering (`L = 3, 4, 5, 6` / `P = 108..864`, up to `450` sweeps at `6 × 6 × 6`, `44.68M` MC bond-flip steps in `33.09M` eigensolves).
- **Clifford-Augmented MPS for Magnetic-Field Kitaev Spin Liquids (`camps_eigen.hpp`)**:
  - `KitaevMagneticCampsCpp`: Bit-packed `uint64_t` rank-1 Pauli-sum Hamiltonian (`P <= 256`, `O(1)` bitmask left/right identity environment collapse, zero MPO blowup), analytical symplectic plaquette disentangler `C_flux` ($W_p \mapsto +Z_{q_p}$), `Eigen` BLAS-3 2-site Lanczos DMRG + 20-coset $\mathrm{Cl}_2 / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ entanglement minimization, matrix-free $2^P$ Lanczos ED (`P <= 18`), and Apple GCD multi-trial Rayleigh–Ritz variational selection (`3 × 3` to `5 × 3` cylinders, up to $\dim = 2^{30}$).
- **4-Wide SIMD `FiniteUnitaryMeshCpp` (`versor_eigen.hpp`)**:
  - ARM64 NEON `uint32x4_t` branchless Mersenne reduction `(v & 0x1FFF) + (v >> 13)` across mode pairs and in-place 2D Walsh–Hadamard Hermitian lift.
  - Also includes C++ `naive_sl2_unrank_flat` / `naive_sl2_rank_flat` alongside `VersorEngineCpp` for direct C++-to-C++ comparison.
- **Gate-Fused `QuantumExpanderCpp` (`statevector_eigen.hpp`)**:
  - Fuses 1-qubit `T^k H` layers into 2-qubit XYZ entanglers $E_e (G_u \otimes G_v)$ with 9+9-bit split LUT qubit permutation.

## Build, Test, and Benchmark

Requires a C++20 compiler, `Eigen3` headers (auto-detected via `/opt/homebrew/include/eigen3`, `/usr/include/eigen3`, `pkg-config`, or `EIGEN3_INCLUDE_DIR`), `pybind11`, and `setuptools`:

```bash
python3 cpp/setup.py build_ext --inplace
python3 cpp/test_cpp.py
python3 cpp/benchmark.py
```
