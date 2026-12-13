# Equipoise Benchmarks & Representation Payloads

[← Back to `README.md`](../README.md) | [日本語トップ (`README.ja.md`)](../README.ja.md) | [Detailed Physics & Validation (`docs/physics_validation.md`)](./physics_validation.md)

## Full Representation Payload & Runtime Table

Payload denotes the size of the mathematical data structure itself, excluding Python interpreter process overhead. All wall-clock timings below were measured on an Apple M5 Max (18 cores, macOS ARM64, Apple Accelerate BLAS / `Eigen` `-mcpu=native`) and vary across CPU architectures, thread counts, and BLAS implementations.

| Model / Operation | System Scale | Representation Payload | Runtime (Python + NumPy) | Runtime (Optional [`cpp/`](../cpp/README.md) Sparse / NEON / `kamestm`) |
| :--- | :---: | :---: | :---: | :---: |
| Clifford stabilizer + `affine_flag_born_pin` | `144` spins | `5.1 KiB` (packed tableau) | encode `23.1 ms` / pin `2.4 ms` | encode `0.31 ms` / pin `0.02 ms` |
| Clifford stabilizer + `affine_flag_born_pin` | `1,024` spins | `256.1 KiB` (packed tableau) | `uint64` pin `645 ms` | `Sp(2048)` encode `31.8 ms` / pin `2.5 ms` |
| 2D Toric Code closed-loop Born pinning | `10,000` / `1,000,000` spins | `1.2 KiB` / `122 KiB` | `10,000` spins `14.7 ms` | **`1,000,000` spins (`500×1000`) `58.2 ms`** |
| 2D Kitaev microscopic Kato 4-vortex braid | `512` (`16×16`) | `2.00 MiB` (dense) / `~75 KiB` (sparse) | 132-step dense `eigh` `13.5 s` | **`SimplicialLDLT` inverse iter `0.30 s` (`45x`)** |
| 2D Kitaev microscopic Kato 4-vortex braid | `4,608` (`48×48`) | `~660 KiB` (sparse matrix) | — | **`24.6 s` (SU(2) trace `0.50002`)** |
| 2D Kitaev Majorana QMC (`C_v`, `S`) | `128` (`8×8`, 20 replicas × 70 sweeps) | `32 KiB` (bipartite `G=MᵀM`) | `17.0 s` (91k MC steps) | **Replica exchange `0.65 s` (`26x`)** |
| 2D Honeycomb Majorana QMC finite-size scaling | `128`–`512` (`8²`–`16²`, 56 replicas) | `32 KiB`–`512 KiB` (`G=MᵀM`) | — | **34.4M MC steps (size-converged `C_v ≈ 0.31–0.34`)** |
| 3D Hyperhoneycomb Majorana QMC transition | `108`–`864` (`3³`–`6³`, 56 replicas) | `23 KiB`–`1.42 MiB` (`G=MᵀM`) | — | **44.7M MC steps (`C_v` peak `10.72±2.07`, `χ_W = 76.9`, `103.9 min`)** |
| `[111]`-field AFM Kitaev CAMPS (`C_flux` / `I` + `Cl_2` + MPS) | `18`–`36` (`3×3`–`6×3` cyl., `dim = 2^36`, 25 fields) | `~36 KiB`–`~540 KiB` (Pauli table + MPS) | `P=12` (`χ=8`) `0.5 s` | **`P=36` (`h=0`) err `5.6e-16` / `P=18` (`χ=48`) max err `4.3e-4` / `2^36` scan (`117.7 min`)** |
| Magnetic-field `J-K-Γ-J3` AFM CAMPS + unapproximated MPS `H^2` variance & Pauli-sampled magic | `16`–`32` (`4×2`–`5×3`, `4×4` cyl., `dim = 2^32`) | `~48 KiB`–`~320 KiB` (Pauli table + `H^2` + MPS) | `P=12` (`χ=8`) `1.2 s` | **Néel `P=18` (`χ=32`) err `1.6e-4`, var `6.4e-4` / `P=30, 32` field response (`21.4 min`)** |
| Orthogonal 3D `(J, K, h_[111])` Kitaev–Heisenberg phase diagram | `16`–`32` (`4×2` torus, `3×3`, `4×4` cyl., `17×17×13` voxels) | `~320 KiB`–`4.00 MiB` (`2^18` state / CAMPS) | `P=12` slice `0.8 s` | **`3,757` (`2^18`) voxels + `3,757` (`2^16` gap) + `84` (`2^32` `4×4` CAMPS, `χ=32`, `99.3 min`)** |
| 1D/2D Hubbard (2-leg ladder) & spinless `t-V` sector ED + 12-coset Fermionic CAMPS | `8`–`24` modes (`L=6..12`, `6×2`, sector dim `<= 650,000`) | `~16 KiB`–`4.96 MiB` (real sector vector) | `t-V` `L=10` (`χ=8`) `0.67 s` / 8-pt scan `5.9 s` | **`t-V` `L=10` `0.11 s` (`6.2x`) / `6×2` (`P=24`, `dim=627,264`) ladder ED `11.7 s`** |
| Spin-1 (`d = 3`) Haldane / AKLT chain bipartite `U(1)` sector ED + sparse FSA-MPO DMRG | `6`–`64` sites (ED `L<=14` [`3^14 = 4.78M`], DMRG `L<=64`) | `~8 KiB`–`4.70 MiB` (real sector vector / FSA-MPO) | `L=10` ED+gap `3.1 s` / MPS (`χ=32`) `5.4 s` | **`L=10` ED+gap `0.091 s` (`34x`) / `L=14` PBC (`dim=616,227`) `4.65 s` / `L=16` `D/J` scan `5.47 s`** |
| 1D Extended Bose–Hubbard (`d = n_max + 1`) quasi-condensation, Mott gap & `K_LL` | `6`–`64` sites (ED dim `<= 650,000`, DMRG `L<=64`) | `~8 KiB`–`1.41 MiB` (real sector vector / 1-RDM) | `L=10` (`4^10`) ED+gap `1.04 s` / MPS (`χ=36`) `5.33 s` | **`L=10` ED+gap `0.087 s` (`12x`) / `L=20` PBC hard-core `0.158 s` / `L=20` `U/t` scan `12.88 s`** |
| 1D Single-Impurity Anderson / Kondo (`G_f^R(ω)` & screening cloud) + Haldane / TLL `<S^2>(R)` | `8`–`64` modes (`L=4..32`, ED dim `<= 650,000`) | `~16 KiB`–`496 KiB` (sector vector / Lanczos poles) | `L=10` (`P=20`, `dim=63,504`) ED+`G_f^R(ω)` `3.14 s` | **`L=10` ED+`G_f^R(ω)` `0.300 s` (`10.5x`) / `L=12` (`P=24`) 5-pt `U_f` scan `49.0 s`** |
| 1D Kondo–Heisenberg Lattice (`P=3L`) & Periodic Anderson (`P=4L`) + `(12,4,4)` Hybrid CAMPS | `8`–`30` modes (`L=4..10`, ED dim `<= 860,000`) | `~16 KiB`–`5.64 MiB` (sector vector / Hybrid CAMPS) | `KLM L=6` (`P=18`, `dim=15,184`) ED+gaps `0.43 s` | **`KLM L=6` ED+gaps `0.116 s` (`3.7x`) / `L=8` (`dim=739,162`) ED `7.10 s` / `L=8` `J_K` scan `20.5 s`** |
| Multilayer (Bilayer & Trilayer) 2D Hubbard / Hubbard–`J_perp` (`s_±` vs `d_{x^2-y^2}` & self-doping) + CAMPS | `8`–`32` modes (`3×2×2`, `2×2×3`, `4×2×2`, ED dim `<= 860,000`) | `~16 KiB`–`4.79 MiB` (real Kronecker vector / CAMPS) | `3×2×2` (`dim=245,025`) ED+gap `2.41 s` / `2×2×3` (`dim=627,264`) ED `2.09 s` | **`2×2×2` 4-pt `kamestm` `J_perp` scan (`χ=28`) `14.23 s` / `4×2×2` (`P=32`, `dim_sec=6.41e7`) CAMPS** |
| Layered-lattice spin/charge-fluctuation pairing: static multi-orbital RPA + Fermi-surface linearized gap equation (`fluctuation_pairing.py`, NumPy only) | `1`–`3` layers, `64×64` `k`/`q` mesh, `256`–`464` Fermi-surface points | `~128 MiB` peak (traced, bilayer `64×64`) | — | Pure NumPy, 1 thread: bilayer Hubbard `64×64` (`nk_fs=32`) `0.6`–`0.8 s` per parameter point; 8-point `t_perp` scan (`d_{x^2-y^2}` → `s_±` between `t_perp/t = 0.75` and `1.0` at `α_S = 0.95`) `5.8 s`; eigen-residual `< 2e-15`; `q`-mesh symmetry reduction to `~14 %` |
| NMR from static RPA (`fluctuation_nmr.py`): Knight shift, `1/(T_1 T)`, layer-parity split, including the `2η` sensitivity check | `1`–`2` layers, `48×48`–`96×96` mesh, `1`–`3` nuclei | — | — | Pure NumPy, 1 thread: single band `0.1 s` (`48×48`), `0.2 s` (`64×64`), `0.7 s` (`96×96`); Korringa ratio `0.990`–`1.010` |
| Matsubara-frequency bare / RPA susceptibilities and equal-time correlators (`fluctuation_dynamic.py`): imaginary-time FFT with analytic tail, direct band sum as reference | bilayer, `8×8`–`24×24` mesh, `8`–`64` frequencies, `512`–`1024` `τ` points | `16 B × n_Ω × n_q × P²` for `χ0(q, iΩ)` (default limit `2 GB`) | — | Pure NumPy, 1 thread: `24×24`, `48` frequencies `3`–`6 s` including audit and frequency sum; FFT error `4e-4` at `Δτ·W = 0.2`, second order in `Δτ` |
| Frequency-dependent linearized Eliashberg equation on the Fermi surface with `Z` (`fluctuation_eliashberg.py`): matrix-free Lanczos, dense reference | `16×16` mesh, `96`–`128` Fermi-surface points, `8`–`16` fermionic and `16`–`32` bosonic frequencies (dimension `768`–`2048`) | `8 B × 2N × n_FS²` per stored kernel | — | Pure NumPy, 1 thread: `0.3`–`2.2 s` per run including `χ0(q, iΩ)`, all vertices and three solves; one static-vertex build per bosonic frequency; static-limit error `< 2e-15` |
| Self-consistent FLEX normal state and the gap equation with the dressed Green's function (`fluctuation_flex.py`, `fluctuation_flex_gap.py`, optional `flex_eigen.hpp`): `τ`/Matsubara FFT with analytic tails, Arnoldi | one-orbital layers `16×16`, `2N = 128` frequencies; two-orbital bilayer (4 orbitals, 8 pairs) `24×24`, `2N = 192` | `16 B × 2N × n_k × (3P² + 4M²)` for FLEX (default limit `2 GB`); `16 B × 2N × n_k × M²` per Arnoldi vector (default limit `4 GB`) | Pure NumPy, 1 thread (`use_cpp=False`, or no extension): bilayer `16×16` FLEX `4 s` (41 iterations), gap `0.2`–`0.5 s`; two-orbital bilayer `24×24` `~100`–`120 s` | **C++20/`kamestm`, the default when the extension is built (`use_cpp=True`): streaming positive-`Ω_m` Hermiticity reduction + Bluestein 3D FFT + `scan_flex_parameter_stm` (`EQUIPOISE_NUM_THREADS` / `set_max_threads`)** |
| Finite-temperature Kubo thermodynamics (FTLM / Hauschild Purification / METTS) + Barthel $3\times 3$ $S_{\alpha\beta}(\mathbf{q},\omega;T)$ & Moriya NMR $1/T_1(T)$ | `4`–`32` sites (`L=32` 1D, `5×2` [`P=20`], `4×3` [`P=24`] 2D cyl., `d_keep=4` `L=9` CEF) | `~12 KiB`–`4.00 MiB` (super-site TFD / pure MPS / FTLM) | `L=32` $U(1)$ Purif `2.91 s` / `5×2` Purif+Kubo `22.1 s` / `S=1` METTS `9.33 s` | **`5×2` Purif+Kubo `6.04 s` (`3.7x`) / `L=16` XYZ+DM Hauschild `1.69 s` (`3.3x`) / Barthel `L=6` $3\times 3$ $S_{\alpha\beta}+1/T_1$ `2.26 s`** |
| $O(D)$-memory `cTPQ` / `mTPQ` + tangent-Chebyshev Kubo $\chi_{\alpha\beta}(T)$ (`ftlm_tpq_eigen.hpp`) & zero-$T$ `CAMPS` Chebyshev-MPS / TDVP2 $S_{\alpha\beta}(\mathbf{q},\omega;T=0)$ (`mps_dynamics_eigen.hpp`) | `P = 12..26` (`cTPQ` / $U(1)_{S^z}$ `cTPQ`), `P = 24..64` ($T=0$ `CAMPS` Chebyshev-MPS) | `~64 KiB`–`64 MiB` (2–4 statevectors or `PooledComplexMatrixSlab` MPS) | `P=8` `cTPQ`+`mTPQ` `0.19 s` / `P=8` Chebyshev-MPS `1.4 s` | **Multi-core `P=20` Kubo FTLM + `P=24` `4×3` honeycomb cylinder `CAMPS` Chebyshev-MPS $S(\mathbf{q},\omega)$ `~1.8 s`** |
| Causal Matsubara analytic continuation (`Nevanlinna` / `Bryan-MaxEnt` / `Padé`), real-frequency `FLEX` ARPES + Wannier Kubo optical $\sigma_{\alpha\alpha}(\Omega)$, & `RIXS` / Loudon–Fleury Raman (`rixs_raman_eigen.hpp`) | `N_{i\omega} = 32..128`, `16×16` `FLEX`, `P <= 14` Kramers–Heisenberg BiCGSTAB RIXS, `P <= 64` UCL/Raman `CAMPS`, `P <= 2,048` Kitaev Majorana Raman | `~32 KiB`–`8 MiB` | 80-digit Nevanlinna + Pick PSD + Bryan MaxEnt + Padé `0.15`–`0.45 s` / `16×16` `FLEX` ARPES+$\sigma(\Omega)$ `~0.4 s` | **2D Kitaev Majorana Raman (`P <= 2,048`) `< 15 ms` / `P=8..12` KH BiCGSTAB RIXS `0.02`–`0.4 s` / `P=24` `CAMPS` Raman & UCL RIXS `~0.6 s`** |
| Conserved-sector finite-$T$ fermionic Green's functions, finite-$T$ SIAM, single-band ED-DMFT & 2-site Bilayer Rung CDMFT | `N_orb = 2..8` (`P <= 16` full thermal multi-sector Lehmann / two-sector FTLM) | `~16 KiB`–`2.00 MiB` (block eigenbases + Matsubara arrays) | `N_b=4` finite-$T$ SIAM `0.02 s` / Bethe ED-DMFT (`N_b=4`) `~0.25 s` / Bilayer Rung CDMFT (`N_c=2, N_b=4`) `~0.9 s` | Pure Python + NumPy BLAS `eigh` + analytic-Jacobian multi-start Levenberg–Marquardt bath fitting |
| 2D Kitaev real-time Majorana edge wavepacket | `100,000` (`250×200`) | `~14 MiB` (ELLPACK-9) | — | **NEON Bessel–Chebyshev (`t=10`) `28.2 ms`** |
| Full statevector pure-exchange Floquet | `18` spins | `4.00 MiB` (`complex128` vector) | 72-gate Floquet evolution `33.7 ms` | — |

## Reproducing Benchmarks & Demo Scripts

```bash
# Run full unit-test regression suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Core physics & scaling demos
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/scale_benchmarks.py
PYTHONPATH=src python3 examples/kitaev_topological_phases.py
PYTHONPATH=src python3 examples/kitaev_3d_and_dynamics.py
PYTHONPATH=src:cpp python3 examples/kitaev_thermodynamics_and_spectra.py
PYTHONPATH=src:cpp python3 examples/honeycomb_2d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/hyperhoneycomb_3d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_magnetic_field_camps.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_jkgamma_magnetic_response.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_heisenberg_jkh_3d_phase_diagram.py --quick
PYTHONPATH=src:cpp python3 examples/fermionic_hubbard_camps_demo.py --quick
PYTHONPATH=src:cpp python3 examples/repulsive_hubbard_ladder_dwave_demo.py
PYTHONPATH=src:cpp python3 examples/spin1_haldane_aklt_demo.py
PYTHONPATH=src:cpp python3 examples/bose_hubbard_bosonization_demo.py
PYTHONPATH=src:cpp python3 examples/impurity_kondo_haldane_tll_s2_demo.py
PYTHONPATH=src:cpp python3 examples/kondo_lattice_doniach_pam_demo.py
PYTHONPATH=src:cpp python3 examples/multilayer_hubbard_superconductivity_demo.py
```
