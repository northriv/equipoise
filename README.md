# Agentic Quantum Spin Laboratory, Equipoise

**English** | [日本語](./README.ja.md) | [Interactive Explorers (GitHub Pages)](https://northriv.github.io/equipoise/) | [Physics & Validation](./docs/physics_validation.md) | [Benchmarks](./docs/benchmarks.md) | [References](./docs/references.md)

**Equipoise** is a pure Python + NumPy laboratory (zero `scipy`/`sympy` runtime dependencies, MIT License; optional C++20 / `Eigen` / `kamestm` extension in [`cpp/`](./cpp/README.md)) for taking quantum spin ($S = 1/2, S = 1$), correlated fermionic, multilayer Hubbard, Kondo / heavy-fermion, quantum impurity, bosonic, and crystal-electric-field (CEF) models from declarative Hamiltonian construction and exact symmetry audits through multi-solver computation, finite-temperature dynamics, and experimental forward probes (NMR / ESR / ODMR) on a single laptop.

## Core Differentiators

| Core Technology | Role & Scientific Guardrail |
| :--- | :--- |
| **Agentic Validation & Guardrails** | Previews exact operator conventions (`analyze_model`), checks polynomial-time Pauli commutators ($\lVert [H, W_p] \rVert_{\mathrm{HS}}$, $\lVert [H, \mathbf{S}_{\mathrm{tot}}] \rVert_{\mathrm{HS}}$, Klein duality), deterministically refuses invalid solver calls (`SolverRefusalError`), and issues `ValidationCertificate` records (`provisional == False` only upon completion). |
| **`UnitaryFrame` & `FrameBenchmark`** | Separates exact unitary basis transformations (`StageKind.EXACT_UNITARY`: `CliffordFrame`, Fermionic `GaussianOrbitalFrame`, `CompositeFrame` with `SpectrumInvarianceCertificate`) from projections, benchmarking candidate frames at **both equal $\chi$ and equal wall-clock time** to reject `entanglement_only_trap` cases. |
| **Sector-Resolved Thermodynamics, Dynamics & DMFT** | Decomposes verified conserved symmetries ($\lVert [H, P_q] \rVert = 0$: spin $U(1)_{S^z}$, Kitaev $\mathbb{Z}_2$ flux, fermionic $(N_\uparrow, N_\downarrow)$ & $U(1)_N$, Kondo $(N_c, 2 S_{\mathrm{tot}}^z)$) for `log-sum-exp` $Z = \sum_q Z_q$, selection-rule $S_{AB}(\omega; T)$, finite-$T$ Green's functions $G(i\omega_n; T)$, finite-$T$ Anderson impurity, single-band ED-DMFT, and normal-state 2-site Bilayer Rung CDMFT. |
| **`EffectiveModel` & Empirical `LimitCertificate`** | Audits non-exact subspace reductions (`StageKind.SUBSPACE_PROJECTION`) with operator pullback dictionaries and **measured small-cluster exact-ED residuals**, paired with per-ion normalized CPT/RPA (`cluster_perturbation_susceptibility`) and 2nd-order Schrieffer–Wolff residual projection. |
| **Microscopic-to-Observable Pipeline** | Connects $4f^n$ Stevens and $3d/4d/5d$ Fock CEF+SOC single-ion ED, 2-site Löwdin exchange downfolding, and multi-level CEF lattices (`LocalMultipletExpansion`) directly to $[H, \mathcal{M}_\alpha] \neq 0$-safe Kubo $\chi_{\alpha\beta}(T)$, full $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$, 118-isotope IUPAC $\Xi$ NMR/NQR ($K(T)$, tensorial Moriya $1/T_1$), ESR, and ODMR. |

## Supported Model Families (15 Registered Families + CEF & Impurity/DMFT)

| Category | Model Families (`SpinModelSpec.family`) | Primary Representations & Diagnostics |
| :--- | :--- | :--- |
| **Topological & Frustrated $S = 1/2$** | `toric_code_2d`, `kitaev_honeycomb`, `hyperhoneycomb_3d`, `kitaev_heisenberg`, `jkgamma_j3`, `heisenberg_xyz_chain` | Pauli stabilizer (`P <= 4,096`; `10^6`-spin Toric loops), free Majorana (`P <= 10^5`), 56-replica Majorana QMC (`P <= 864`), 20-coset Spin CAMPS (`P <= 36`), $U(1)$ XXZ Lanczos & TLL CFT $\langle \mathbf{S}_R^2 \rangle$. |
| **Correlated Fermions & Multilayer Hubbard** | `hubbard_1d`, `hubbard_2d` (2-leg ladder), `tv_chain_1d` (spinless), `multilayer_hubbard_2d` (bilayer $\mathrm{La_3Ni_2O_7}$ & trilayer $\mathrm{La_4Ni_3O_{10}}$ / cuprate) | Canonical $(N_\uparrow, N_\downarrow)$ / $U(1)_N$ Kronecker Lanczos ED ($\dim \le 860{,}000$), 12-coset $\mathbb{Z}_2^F$ Fermionic CAMPS (`P <= 32`), 4-term Wick-subtracted site-disjoint $d_{x^2-y^2}$ vs. interlayer $s_\pm$ pairing, and 2-site Bilayer Rung CDMFT. |
| **Quantum Impurity, Kondo & Heavy Fermions** | `anderson_impurity_1d`, `kondo_lattice_1d`, `periodic_anderson_1d` | $T = 0$ continued-fraction & finite-$T$ Lehmann/FTLM $G_f(i\omega_n; T), A_{c,f}(\omega)$, Kondo screening cloud $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$, $(N_c, 2 S_{\mathrm{tot}}^z)$ ED, `(12, 4, 4)` Hybrid CAMPS, and single-band ED-DMFT (`run_ed_dmft`). |
| **$S = 1$ SPT & Lattice Bosons ($d \ge 3$)** | `spin1_haldane_chain` ($d = 3$), `bose_hubbard_1d` ($d = n_{\max} + 1$) | Analytical `aklt_exact` MPS, bipartite $U(1)$ sector ED, sparse FSA-MPO DMRG (`L <= 64`), string order $O_{\mathrm{str}}^z$, 1-RDM quasi-condensate $f_{\mathrm{cond}}$, Bethe-ansatz $K_{\mathrm{LL}}$, and Fock-cutoff audit. |

![Kitaev Topological Spin Liquids & Real-Time Dynamics Showcase](./docs/kitaev_showcase.png)

*Live interactive explorers ([GitHub Pages](https://northriv.github.io/equipoise/)):*
[2D Kitaev Braiding & Toric Loops](https://northriv.github.io/equipoise/kitaev_explorer.html) ·
[Majorana QMC, Thermal Hall & $S(\mathbf{q},\omega)$](https://northriv.github.io/equipoise/kitaev_thermo_sqw.html) ·
[2D Honeycomb QMC Scaling](https://northriv.github.io/equipoise/honeycomb_2d_qmc_explorer.html) ·
[3D Hyperhoneycomb Transition](https://northriv.github.io/equipoise/hyperhoneycomb_3d_explorer.html) ·
[3D $(J, K, h_{[111]})$ Phase Domes](https://northriv.github.io/equipoise/kitaev_jkh_3d_explorer.html) ·
[Haldane / TLL / Kondo $\langle \mathbf{S}^2(R) \rangle$ & $A_f(\omega)$](https://northriv.github.io/equipoise/haldane_tll_kondo_s2_explorer.html) ·
[Kondo Doniach & Periodic Anderson](https://northriv.github.io/equipoise/kondo_doniach_pam_explorer.html) ·
[Multilayer 2D Hubbard $s_\pm$ / $d$-Wave](https://northriv.github.io/equipoise/multilayer_hubbard_sc_explorer.html)

## Solver & Finite-Temperature Selection Guide

Equipoise strictly separates **conserved symmetry sectors** ($\lVert [H, P_q] \rVert = 0$, solved independently via `SectorDecomposition`) from **non-conserved CEF excited subspaces** ($[H_{\mathrm{CEF}} + H_{\mathrm{exchange}}, P_n] \neq 0$, retained explicitly in `LocalMultipletExpansion`):

| Regime & Problem Type | Recommended Solver | Guardrail & Error Profile |
| :--- | :--- | :--- |
| Pure 2D/3D Kitaev ($\lVert [H, W_p] \rVert = 0$, `P <= 864`) | `thermodynamics_majorana_qmc` / `free_majorana` | Refuses $[H, W_p] \neq 0$ (`SolverRefusalError`); 10-bin Jackknife MC errors. |
| Conserved spin $U(1)_{S^z}$, Kitaev flux, fermion $(N_\uparrow, N_\downarrow), U(1)_N$, Kondo $(N_c, 2 S^z)$ | `SectorResolvedThermalSolver` (`.solve`, `.solve_fermionic_greens`) | Refuses $\lVert [H, P_q] \rVert > 0$ (`SectorConservationError`); separates `exact_sector_lehmann` (`is_exact=True`) from stochastic `sector_ftlm` (`is_exact=False`). |
| Frustrated small clusters (`P <= 18`, Spin-1 `L <= 9`, $d_{\mathrm{keep}}^N \le 65{,}536$) | `run_ftlm_thermodynamics` / `exact_lehmann_dynamical_spin_correlations` | Imaginary-time Kubo $\chi_{\alpha\beta}^{\mathrm{Kubo}}(T)$ avoids false $1/T$ equal-time variance divergence when $[H, \mathcal{M}_\alpha] \neq 0$. |
| 1D chains, width-2/3 2D cylinders (`P = 20..32+`), & multi-level CEF ($d_{\mathrm{keep}}^N > 65{,}536$) | `run_purification_thermodynamics` (intermediate/high $T$) or `run_metts_thermodynamics` (low $T$) | Purification has zero MC sampling noise (with deterministic SVD/Trotter/TDVP errors); METTS uses runtime-verified MUB / orthonormal collapse + CRN Kubo $\chi_{\alpha\beta}$ with block-Jackknife errors. |
| Real-time $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ & tensorial Moriya NMR $1/T_1(T)$ | `run_finite_t_spin_dynamics` / `LocalMultipletExpansion.solve` | Barthel ancilla-backwards TFD $\mathcal{L} = H \otimes I - I \otimes H^*$ (3 trajectories/source, strict `chi_dyn` cap; finite-$(t_{\max}, \eta)$ windowing). |
| Finite-$T$ quantum impurity, single-band Mott transition & bilayer dimer correlations | `solve_finite_t_anderson_impurity`, `run_ed_dmft`, `run_bilayer_rung_cdmft` | Broadening-free Matsubara $G(i\omega_n), \Sigma(i\omega_n)$ + bath-sensitivity audits (`audit_ed_dmft_bath_sensitivity`); refuses `2×2×2 + bath` thermal ED & small-bath broken-symmetry Nambu claims. |
| Weakly coupled ions/dimers above $T_c$ ($H = H_0 + V_{\mathrm{inter}}$) | `cluster_perturbation_susceptibility` / `EffectiveModel.certify_limit` | Per-ion normalized CPT/RPA (`bonds_normalization="per_cluster"`); refuses Stoner instabilities $\lambda_{\max}(T) \ge 1$. |

## Representative Benchmarks

Full 21-row payload, memory, and timing tables (Python + NumPy vs. C++20 / NEON / `kamestm`) are documented in [`docs/benchmarks.md`](./docs/benchmarks.md).

| Domain | Representative Scale | Representative Result (Apple M5 Max) |
| :--- | :---: | :--- |
| Pauli Stabilizer & Toric Code | `4,096` / `1,000,000` spins | Polynomial-time Clifford tableau & `58.2 ms` `500×1000` closed-loop Born pinning |
| 2D/3D Kitaev Majorana & QMC | `864` (`6³`) / `100,000` spins | 56-replica 3D hyperhoneycomb loop transition & `28.2 ms` Chebyshev edge wavepacket |
| Frustrated Spin-1/2 CAMPS | `36` spins (`6×3` cyl., $2^{36}$) | $5.6 \times 10^{-16}$ zero-field Majorana parity & 25-field `[111]` phase scan |
| Fermionic & Hybrid CAMPS / Sector ED | `24`–`32` modes (`6×2`, `3×2×2`, `4×2×2`) | $\dim \le 860{,}000$ Kronecker ED in `2–12 s` & 32-qubit bilayer 12-coset $\mathbb{Z}_2^F$ CAMPS |
| Spin-1 SPT & Extended Bosons | `14`–`64` sites ($d = 3, n_{\max}+1$) | `L = 14` PBC Haldane gap (`4.65 s`), `L = 20` Bethe-ansatz $K_{\mathrm{LL}}$ & $U/t$ DMRG scan |
| Finite-Temperature Purification & METTS | `32` sites (1D) / `24` spins (`4×3` cyl.) | `L = 32` $U(1)$ Purification (`2.91 s`), `5×2` Kubo $\chi(T)$ (`6.04 s`), general-$d$ CEF METTS |
| $3\times 3$ Real-Time Dynamics & NMR $1/T_1$ | `6`–`12` sites ($d \ge 2$) | Barthel off-diagonal DM/CEF $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ & SI-calibrated Moriya $1/T_1(T)$ (`2.26 s`) |
| Fermion Sectors, Finite-$T$ SIAM & DMFT | `N_orb = 2..6` (`N_b = 2..4`) | Exact multi-sector $G(i\omega_n; T)$, Bethe Mott transition (`~0.25 s`) & 2-site Bilayer Rung CDMFT (`~0.9 s`) |

## Installation & Quickstart

```bash
# 1. Pure Python + NumPy (zero build step required; Python >= 3.10)
pip install -e .

# 2. Optional: build C++20 + Eigen + pybind11 + kamestm acceleration extension
python3 -m pip install pybind11
python3 cpp/setup.py build_ext --inplace
```

```python
import numpy as np
import equipoise as eq

# 1. Pre-flight algebraic symmetry audit & ground-state cross-check on a J-K-Gamma cylinder
spec = eq.SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", J=0.35, K=1.0, Gamma=0.15, h111=0.20)
audit = eq.analyze_model(spec)
cmp_gs = eq.compare_solvers(spec, solvers=["ed", "camps", "mps"], chi_max=20, n_sweeps=6)

# 2. Microscopic CEF+SOC -> 2-site Lowdin exchange -> Kubo chi(T) + 35Cl NMR / ESR pipeline
pipe = eq.run_downfolding_pipeline([
    {"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0},
    {"stage": "project", "keep": "lowest_kramers_doublet"},
    {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}},
    {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "solver": "ed"},
    {"stage": "observe", "temperatures_K": [5.0, 20.0, 100.0], "nmr": {"isotope": "35Cl", "hyperfine_T_per_muB": 1.2}},
])

# 3. Conserved-sector finite-T Green's function & single-band Bethe ED-DMFT Mott transition
dmft_fl = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4)
dmft_mi = eq.run_ed_dmft(U_meV=7.2, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4, initial_guess="insulating")
assert dmft_fl.quasiparticle_weight_z > 0.60 and dmft_mi.quasiparticle_weight_z < 0.06
```

## CLI & Agentic MCP Server (`Snapshot` CoW Telemetry)

```bash
# 1. Serverless standalone CLI: list models, audit symmetries, compare solvers, export zero-CDN HTML
PYTHONPATH=src:cpp python3 -m equipoise models
PYTHONPATH=src:cpp python3 -m equipoise analyze --model jkgamma_j3 --l1 3 --l2 3 --boundary cylinder --J 0.35 --K 0.65 --Gamma 0.12 --h111 0.20
PYTHONPATH=src:cpp python3 -m equipoise scan --model multilayer_hubbard_2d --l1 3 --l2 2 --layers 2 --t 1.0 --t-perp 0.25 --U 8.0 --n-up 4 --n-down 4 --param J_perp --values=0.0,0.3,0.6,1.0,1.5 --solvers ed --html-out bilayer_spm.html

# 2. KAME-style embedded-kernel, lock-free STM Snapshot & .ipynb MCP stdio server (12 tools)
PYTHONPATH=src:cpp python3 -m equipoise mcp --notebook equipoise_lab.ipynb
```

During asynchronous MCP runs (`execute_code_async`), solvers publish Copy-on-Write progress arrays under `Root()["active"]`. Inspect `shot = Snapshot(Root()["active"])` (`shot.summary()`, `shot.table()`) without blocking workers or inflating context windows; intermediate snapshots carry `shot.provisional == True` (`PROVISIONAL_UNCERTIFIED`) until completion, and `stop_job` halts Python and C++20 loops cooperatively (`execute_code` runs within the host Python trust boundary to orchestrate verified `eq.*` solvers and post-processing). An Antigravity plugin is bundled in [`plugins/equipoise-spin-lab/`](./plugins/equipoise-spin-lab/README.md).

## Verification, Technical Scope & Constraints

Detailed derivations and validations are provided in [`docs/physics_validation.md`](./docs/physics_validation.md). Key methodological boundaries enforced across the codebase:

- **CEF projection & residual Van Vleck scope**: Ground-multiplet projection requires **both** $k_B T_{\max} / \Delta_{\mathrm{CEF}} \ll 1$ (equivalently $\Delta_{\mathrm{CEF}} / (k_B T_{\max}) \gg 1$) **and** $\lVert H_{\mathrm{exchange}} \rVert / \Delta_{\mathrm{CEF}} \ll 1$. In `LocalMultipletExpansion`, adding the cross-subspace residual `chi_unkept_residual_vv` ($m < d_{\mathrm{keep}} \leftrightarrow n \ge d_{\mathrm{keep}}$) avoids double-counting within kept levels and is an approximation valid only while thermal occupancy and exchange mixing of unkept levels ($n \ge d_{\mathrm{keep}}$) remain negligible. Per-bond bare-CEF subtraction removes 1-body on-site double-counting within 2-site additive bond models (excluding multi-spin/ring exchange).
- **Fluctuation–Dissipation tensor convention**: For $S_{\alpha\beta}(\mathbf{q}, \omega) = \int dt\,e^{i\omega t}\langle \delta\mathcal{M}_\alpha(\mathbf{q}, t)\delta\mathcal{M}_\beta(-\mathbf{q}, 0)\rangle_T$, KMS detailed balance is $S_{\beta\alpha}(-\mathbf{q}, -\omega) = e^{-\beta\hbar\omega} S_{\alpha\beta}(\mathbf{q}, +\omega)$ and the dissipative susceptibility tensor (`chi_imag_tensor`) is $\chi''_{\alpha\beta}(\mathbf{q}, \omega) = \frac{1}{2}[S_{\alpha\beta}(\mathbf{q}, +\omega) - S_{\beta\alpha}(-\mathbf{q}, -\omega)] = \frac{1 - e^{-\beta\hbar\omega}}{2} S_{\alpha\beta}(\mathbf{q}, \omega)$.
- **METTS collapse bases & Purification systematics**: Complete $d + 1$ MUBs are used for prime/prime-power $d$ ($d = 2, 4$, odd primes); for composite $d \ge 6$, candidate bases are verified for $\lvert \langle b_i \vert b'_j \rangle \rvert^2 = 1/d$ at runtime with orthonormal fallback $(I_d, F_d)$. Low-$T$ bond scaling $\chi_{\mathrm{METTS}} \sim \chi_{\mathrm{GS}}$ vs. $\chi_{\mathrm{Purification}} \sim \chi_{\mathrm{GS}}^2$ is a typical non-degenerate heuristic trend rather than a general complexity guarantee. Purification eliminates Monte Carlo sampling noise while retaining deterministic SVD truncation and Trotter/TDVP discretization errors.
- **Variational $H^2$ variance, `TV = 0` targets & empirical `LimitCertificate`**: $\sigma_H^2$ evaluates $\langle H^2 \rangle - \langle H \rangle^2$ without additional MPO approximation on the **given variational MPS**. `LimitCertificate` provides an **empirical convergence audit** over tested finite cluster sizes and parameter grids rather than a mathematical convergence proof. Each `TV = 0` guarantee applies to its specific discrete target measure (see [Section 1 of `docs/physics_validation.md`](./docs/physics_validation.md#1-architecture-exact-sampling-tv--0-target-distributions--unitaryframe)); Monte Carlo estimators of thermal averages and $M_2$ retain finite-sample statistical uncertainties.

## Documentation, Origin & License

- **Detailed Documentation**: [`docs/physics_validation.md`](./docs/physics_validation.md) ([日本語](./docs/physics_validation.ja.md)) · [`docs/benchmarks.md`](./docs/benchmarks.md) · [`docs/references.md`](./docs/references.md) · [`cpp/README.md`](./cpp/README.md) · [`plugins/equipoise-spin-lab/README.md`](./plugins/equipoise-spin-lab/README.md)
- **Origin & Making-Of**: Built through repeated rounds of adversarial collaboration between **Gemini 4 Carbon** (mathematical design and implementation) and **Opus 5.0/5.5** and **Fable 5.2** (independent critique via executable Python counterexamples, exhaustive enumeration, independent exact-diagonalization cross-checks, and literature verification).
- **License**: Core Python package (`src/equipoise/`, `tests/`, `examples/`) under [MIT License](./LICENSE); optional `cpp/` extension bundling `kamestm` / `kamepoolalloc` under `MIT AND (Apache-2.0 OR GPL-2.0-or-later)` ([`cpp/LICENSE`](./cpp/LICENSE)).
