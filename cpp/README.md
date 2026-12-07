# Optional C++20 + Eigen + kamestm/kamepoolalloc Extras (`cpp/`)

Standalone C++20 + `Eigen` (`pybind11`) implementation of the `Equipoise` kernels powered by **KAME**'s formally verified lock-free Software Transactional Memory (`kamestm`) and 4-tier lock-free pool allocator (`kamepoolalloc`), kept completely separate from the pure Python + NumPy package in `src/equipoise/` so the main package stays `MIT`-licensed with zero C++ build dependencies.

## Highlights

- **Lock-Free `kamestm` & `kamepoolalloc` Concurrency (`kame_concurrency.hpp`, `third_party/`)**:
  - **4-Tier Lock-Free Pool Allocation (`kamepoolalloc`)**: Explicit pool routing (`KamePooledObject`, `kame_make_shared`, 64-byte-aligned `PooledComplexMatrixSlab`, and `Transactional::allocator<T>`) with `KAMEPOOLALLOC_EXPLICIT_ONLY` boundary safety across CPython `MH_BUNDLE` modules, plus live telemetry (`equipoise_cpp.kame_pool_stats()`, `equipoise_cpp.kame_pool_trim()`).
  - **Barrier-Free 1D Causal-Wavefront Parallel Tempering QMC (`kamestm`)**: Replaces the 56-replica global synchronization barrier in both 2D `KitaevHoneycombCpp` and 3D `KitaevHyperhoneycomb3DCpp` with a hard-linked 2-level 1D pair-bond STM graph (`bond_nodes[b] -> {rep_nodes[b], rep_nodes[b+1]}`), lock-free MPMC `atomic_nonzero_pod_queue` work-stealing, Dekker `seq_cst` StoreLoad visibility, and deterministic SplitMix64 swap draws — achieving **exact floating-point parity (`max |dE| = 0.0`, `TV = 0`)** with synchronous parallel tempering while eliminating cold/critical straggler stalls (`1.20x` faster on 56-replica 2D `10 × 10`, `1.11x` faster on 56-replica 3D `4 × 4 × 4`, ~13,500 lock-free STM commits/run).
  - **Cooperative Cross-Field `[111]` `CAMPS` Phase Scanner (`scan_field_111_stm`)**: Flattens `(field, trial)` optimizations across all cores via `atomic_nonzero_pod_queue` (`5.80x` faster than per-field GCD on an 11-field `4 × 3` cylinder scan), replaces `O(M)` per-bond `MatrixXcd` heap allocations with a single intrusive `local_shared_ptr<PooledComplexMatrixSlab>`, and cross-seeds adjacent magnetic fields $h_{i \pm 1}$ via $O(1)$ wait-free `Transactional::Snapshot` reads + `iterate_commit_while` Rayleigh–Ritz acceptance (`3.35x` faster with up to `0.218 J` lower variational ground-state energy across QSL-to-polarized phase boundaries).
- **Bit-Packed `SymplecticCliffordKernel` (`clifford_eigen.hpp`)**:
  - Pool-backed 64-bit word-separated `(X | Z)` layout on `Eigen::Matrix<uint64_t, Dynamic, Dynamic, RowMajor>` (`W = 3` words per block at `P = 144`, scaling up to `P <= 4,096` with NEON word-packed RREF Born pinning).
  - Register-resident ARM64 NEON (`uint64x2_t` / `vbicq_u64` / `vcntq_u8`) symplectic inner product and mod-4 Pauli phase sum, plus portable `std::popcount` fallback.
  - Direct `O(k P^2 / 64)` transvection Pauli conjugation & multi-core **Global Clifford Classical Shadows** (`classical_shadow_batch_seeded`, reusing pooled per-worker scratch tableaus while releasing the Python GIL).
- **Large-Scale Kitaev Topological Kernels (`kitaev_eigen.hpp`)**:
  - `ToricCodeCpp`: $O(P\alpha(P))$ flat spanning-forest Born pinning (`P = 1,000,000` spins on a `500 × 1,000` torus in ~58 ms, bit-for-bit identical to Python).
  - `KitaevHoneycombCpp`: `Eigen::SimplicialLDLT` shift-invert + warm-started subspace Kato parallel transport (`48 × 48` / `P = 4,608` microscopic 4-vortex non-Abelian Ising braiding with Apple GCD leg parallelization), barrier-free `kamestm` 56-replica causal-wavefront Majorana QMC with 2-pass `(x, y)`-tree gauge fixing, `O(1)` 4-entry bipartite `G = MᵀM` rank updates, unified `KAME`-inspired discrete geometric residence-time BKL tower selection + ping-pong cache (`sum_p <= 3`) and 2-stage plaquette delayed-acceptance Metropolis (`sum_p > 3`) sharing the identical single-trial transition kernel $P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$ (`TV = 0` across the mode-switch boundary, verified via `exact_plaquette_flux_distribution` and `audit_qmc_single_chain`), and 10-bin Jackknife error bars (`L = 8, 10, 12, 16` / `P = 128..512`, up to 450 sweeps at `16 × 16`, 34.39M MC bond-flip steps), plus ARM64 NEON `vfmaq_f64` ELLPACK-9 Bessel–Chebyshev real-time Majorana propagation (`P = 100,000` spins in ~28 ms).
  - `KitaevHyperhoneycomb3DCpp`: 3D `(10,3)b` hyperhoneycomb sign-problem-free Majorana QMC with translation-symmetric local decagon-loop updates, `O(1)` bipartite rank updates, unified discrete geometric residence-time BKL tower selection + ping-pong cache (`sum_p <= 3`) and Peskun-lossless vacuum-loop 2-stage delayed-acceptance Metropolis (`sum_p > 3`, $P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$, `TV = 0`), 1st-moment free-energy $\beta$ integration for entropy, 10-bin Jackknife error estimation, exact Boltzmann / autocorrelation audit hooks (`exact_plaquette_flux_distribution`, `audit_qmc_single_chain`, `use_hybrid_accel`), and barrier-free `kamestm` 56-replica causal-wavefront parallel tempering (`L = 3, 4, 5, 6` / `P = 108..864`, up to `450` sweeps at `6 × 6 × 6`, `44.68M` MC bond-flip steps in `33.09M` eigensolves).
- **Clifford-Augmented MPS for Magnetic-Field Kitaev Spin Liquids (`camps_eigen.hpp`)**:
  - `KitaevMagneticCampsCpp`: Bit-packed `uint64_t` rank-1 Pauli-sum Hamiltonian (`P <= 256`, `O(1)` bitmask left/right identity environment collapse, zero MPO blowup), 64-byte-aligned `PooledComplexMatrixSlab` bond environments, analytical symplectic plaquette disentangler `C_flux` ($W_p \mapsto +Z_{q_p}$), `Eigen` BLAS-3 2-site Lanczos DMRG + 20-coset $\mathrm{Cl}_2 / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ entanglement minimization, matrix-free $2^P$ Lanczos ED (`P <= 18`), and cooperative `kamestm` cross-field `[111]` phase scanning (`scan_field_111_stm`, `3 × 3` to `5 × 3` cylinders, up to $\dim = 2^{30}$).
- **4-Wide SIMD `FiniteUnitaryMeshCpp` (`versor_eigen.hpp`)**:
  - ARM64 NEON `uint32x4_t` branchless Mersenne reduction `(v & 0x1FFF) + (v >> 13)` across mode pairs and in-place 2D Walsh–Hadamard Hermitian lift.
  - Also includes C++ `naive_sl2_unrank_flat` / `naive_sl2_rank_flat` alongside `VersorEngineCpp` for direct C++-to-C++ comparison.
- **Gate-Fused `QuantumExpanderCpp` (`statevector_eigen.hpp`)**:
  - Fuses 1-qubit `T^k H` layers into 2-qubit XYZ entanglers $E_e (G_u \otimes G_v)$ with 9+9-bit split LUT qubit permutation.

## Build, Test, and Benchmark

Requires a C++20 compiler, `Eigen3` headers (auto-detected via `/opt/homebrew/include/eigen3`, `/usr/include/eigen3`, `pkg-config`, or `EIGEN3_INCLUDE_DIR`), `pybind11`, and `setuptools` (`kamestm` and `kamepoolalloc` are vendored directly under `cpp/third_party/`):

```bash
python3 cpp/setup.py build_ext --inplace
python3 cpp/test_cpp.py
python3 cpp/benchmark.py
```

## License

`cpp/` bundles `kamestm` and `kamepoolalloc` from [KAME](https://github.com/northriv/KAME) (`Apache-2.0 OR GPL-2.0-or-later`) alongside Equipoise's `MIT` C++20 kernels, and is therefore distributed under `MIT AND (Apache-2.0 OR GPL-2.0-or-later)` (see [cpp/LICENSE](./LICENSE), [`third_party/kamestm/LICENSE`](./third_party/kamestm/LICENSE), and [`third_party/kamepoolalloc/LICENSE`](./third_party/kamepoolalloc/LICENSE)). The pure-Python package in `src/equipoise/` remains pure `MIT`.
