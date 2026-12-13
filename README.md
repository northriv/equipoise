# Agentic Quantum Spin Laboratory, Equipoise

**English** | [日本語](./README.ja.md) | [Interactive Explorers (GitHub Pages)](https://northriv.github.io/equipoise/) | [Physics & Validation](./docs/physics_validation.md) | [Benchmarks](./docs/benchmarks.md) | [References](./docs/references.md)

**Equipoise** is a lightweight Python + NumPy experimental laboratory (zero `scipy`/`sympy` runtime dependencies, MIT License; with optional C++20 / NEON / `kamestm` kernels in [`cpp/`](./cpp/README.md)) enabling researchers, students, and LLM agents to take quantum spin ($S = 1/2$ and $S = 1$), correlated fermionic, multilayer (bilayer & trilayer) 2D Hubbard / Hubbard–Heisenberg superconductivity (intralayer $d_{x^2-y^2}$ vs interlayer singlet $s_\pm$ pairing, pressurized `La3Ni2O7` / `La4Ni3O10`-type $J_\perp$ exchange, and trilayer inner/outer self-doping), Kondo lattice / heavy-fermion (Doniach RKKY–Kondo competition & Periodic Anderson hybridization gap), magnetic/non-magnetic impurity (Single-Impurity Anderson / Kondo, lattice vacancy, and ED-DMFT / Bilayer Rung CDMFT), lattice bosonic (superfluid–Mott & bosonization), and crystal-electric-field (CEF+SOC to NMR / ESR / ODMR) models from Hamiltonian construction and exact symmetry diagnosis through multi-solver computation, mutual cross-validation, finite-temperature dynamics, and interactive visualization. Rather than competing on cluster-scale raw speed against dedicated HPC solvers, Equipoise is built around two core strengths: **Agentic AI affinity with deterministic scientific guardrails** and **single-laptop tractability (milliseconds to ~2 hours)**:

- **Agent Affinity & Algebraic Guardrails (two-layer separation: verified solvers + notebook orchestration)**: From a declarative specification (`SpinModelSpec`), Equipoise builds the Pauli-string Hamiltonian, previews the exact operator formula, units, and potentially ambiguous conventions upfront (`hamiltonian_preview` / `assumption_checklist`), evaluates polynomial-time operator commutators and symmetries ($\lVert [H, W_p] \rVert_{\mathrm{HS}}$, 4-sublattice Klein duality, Kramers doublets), enforces registered solver guardrails (`SolverRefusalError`), cross-validates **ED ↔ CAMPS ↔ Free Majorana / Sign-Free Majorana QMC / Pauli Stabilizer / Finite-T Kubo & Sector Solvers** on the identical model, and emits a machine-checked `ValidationCertificate` (variational $\sigma_H^2 / P^2$ variance, statistical error, finite-size constraints, environment, and seed) alongside zero-CDN interactive HTML reports—usable identically via `stdio` MCP or serverless standalone CLI. Rather than letting an LLM write unchecked many-body solver kernels from scratch, MCP's KAME-style `execute_code` / `.ipynb` notebook layer executes host Python to orchestrate Equipoise's verified solvers, inspect live CoW `Snapshot` intermediate arrays (`provisional == True`), and run custom post-processing or plotting (scientific certification applies strictly to completed `provisional == False` solver outputs carrying a `ValidationCertificate`, and `execute_code` operates within the host Python trust boundary).
- **Single-Laptop Tractability (milliseconds to a few hours)**: By switching representations where algebraic or gauge structure allows (see [Physics & Validation](./docs/physics_validation.md)) and disentangling stabilizer or orbital structure via verified `UnitaryFrame` circuits, interactive symmetry checks and small-cluster cross-validations (`P <= 18`) finish in **milliseconds to seconds**, while full production phase-diagram and finite-size scaling runs—such as `3,757`-voxel 3D phase diagrams (`99.3 min`), `36`-spin ($\dim = 2^{36}$) magnetic-field scans (`117.7 min`), and `864`-spin 56-replica 3D Majorana QMC (`103.9 min`)—complete in **minutes to ~2 hours on a standard laptop** (integrating uniform discrete Clifford group sampling and `1,000,000`-spin Toric Code closed-loop computational-basis Born pinning inside one codebase).

## Core Differentiators

| Core Technology | Role & Scientific Guardrail |
| :--- | :--- |
| **Agentic Validation & Guardrails** | Previews exact operator conventions (`analyze_model`), checks polynomial-time Pauli commutators ($\lVert [H, W_p] \rVert_{\mathrm{HS}}$, $\lVert [H, \mathbf{S}_{\mathrm{tot}}] \rVert_{\mathrm{HS}}$, Klein duality), deterministically refuses invalid solver calls (`SolverRefusalError`), and issues `ValidationCertificate` records (`provisional == False` only upon completion). |
| **`UnitaryFrame` & `FrameBenchmark`** | Separates exact unitary basis transformations (`StageKind.EXACT_UNITARY`: `CliffordFrame`, Fermionic `GaussianOrbitalFrame`, `CompositeFrame` with `SpectrumInvarianceCertificate`) from projections, benchmarking candidate frames at **both equal $\chi$ and equal wall-clock time** to reject `entanglement_only_trap` cases. |
| **Sector-Resolved & Automatic Irrep Reduction (`SymmetryReducedSolver`)** | Decomposes verified conserved symmetries ($\lVert [H, P_q] \rVert = 0$: spin $U(1)_{S^z}$, tilted $U(1)_{\hat{\mathbf{n}}}$ with $[P_q, U_g] = 0$ stabilizer audit, highest-weight Wigner–Eckart $SU(2)$, Bravais translations, factor-system-audited coupled spin-space irreps $J_{g(i)g(j)} = R_g J_{ij} R_g^T$, term-wise GF(2) Kitaev $\mathbb{Z}_2$ flux, fermionic $(N_\uparrow, N_\downarrow)$ & Kondo $(N_c, 2 S_{\mathrm{tot}}^z)$) for `log-sum-exp` $Z = \sum_q Z_q$, selection-rule $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$, INS, Moriya $1/T_1$, finite-$T$ $G(i\omega_n; T)$, and ED-DMFT / 2-site Bilayer Rung CDMFT. |
| **`EffectiveModel` & Empirical `LimitCertificate`** | Audits non-exact subspace reductions (`StageKind.SUBSPACE_PROJECTION`) with operator pullback dictionaries and **measured small-cluster exact-ED residuals**, paired with per-ion normalized CPT/RPA (`cluster_perturbation_susceptibility`) and 2nd-order Schrieffer–Wolff residual projection. |
| **Microscopic-to-Observable & Ab Initio (`CIF`/`QE`/`Wannier90`/`GIPAW`) Pipeline** | Connects crystallographic `.cif` (`parse_cif_structure`, primitive reduction preserving crystal axes, `export_qe_pw_input`), Quantum ESPRESSO `pw.x`, Wannier90 `_hr.dat` ($t_{mn}(\mathbf{R})$ & 4-index $U_{mnpq}$ gauge tools), QE-GIPAW ($V_n^{\mathrm{EFG}} \to C_Q, \nu_Q, \eta_Q$; shielding $\boldsymbol{\sigma}_n \to K_{\mathrm{chem}}$; $3\times 3$ hyperfine $A_{ni}$ with `include_core_relax`), `TB2J`, QE `ph.x` DFPT at $\Gamma$ (`parse_qe_fildyn` → `analyze_gamma_dielectric`: $\varepsilon_\infty$, Born $Z^*$, factor-group-labelled TO modes with IR/Raman activity, mode-resolved $\varepsilon_0$ cross-checked against $\Phi^+$, field-induced ionic displacements, which drive superposition-model crystal-field Stark operators (`fit_superposition_cef` → `stark_operators_from_displacements`) whose static polarizability comes from `static_operator_susceptibility`; $\varepsilon_0$ feeds the anisotropic eFNV correction; symmetry-allowed property tensors from `invariant_tensor_basis`), $4f^n$ Stevens / $3d\text{–}5d$ Fock CEF+SOC single-ion ED, and 2-site Löwdin $J_{ij} \in \mathbb{R}^{3\times 3}$ (`9 = 1 + 5 + 3`, local $R_i \in SO(3)$ frames) directly to $[H, \mathcal{M}_\alpha] \neq 0$-safe Kubo $\chi_{\alpha\beta}(T)$, full $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$, 118-isotope IUPAC $\Xi$ NMR/NQR ($K(T)$, tensorial Moriya $1/T_1$), ESR, and ODMR (`AbInitioMaterialModel`). |

## Supported Model Families (20 Registered Families + CEF & Impurity/DMFT)

| Category | Model Families (`SpinModelSpec.family`) | Primary Representations & Diagnostics |
| :--- | :--- | :--- |
| **Topological & Frustrated $S = 1/2$** | `toric_code_2d`, `kitaev_honeycomb`, `hyperhoneycomb_3d`, `kitaev_heisenberg`, `jkgamma_j3`, `heisenberg_xyz_chain`, `triangular_2d`, `kagome_2d`, `shastry_sutherland_2d`, `custom_spin_lattice` (`CrystalSpinGraph`: arbitrary 1D/2D/3D Bravais unit cells & $3\times 3$ bond graphs + RCM ordering, e.g. $J_1$–$J_2$ square, $z = 5$ Maple-Leaf, breathing Kagome / 3D Pyrochlore) | Pauli stabilizer (`P <= 4,096`; `10^6`-spin Toric loops), free Majorana (`P <= 10^5`), 56-replica Majorana QMC (`P <= 864`), 20-coset Spin CAMPS (`P <= 36`; $\chi = 1$ SS dimer disentangling), $U(1)_{S^z}$ convex-hull magnetization plateaus (`P <= 36`), OYA commensurability & superlattice NMR line splitting. |
| **Correlated Fermions & Multilayer Hubbard** | `hubbard_1d`, `hubbard_2d` (2-leg ladder), `tv_chain_1d` (spinless), `multilayer_hubbard_2d` (bilayer $\mathrm{La_3Ni_2O_7}$ & trilayer $\mathrm{La_4Ni_3O_{10}}$ / cuprate), `custom_fermion_lattice` (`FermionGraphModel`: arbitrary graphs, Hund spin-exchange $J_{\mathrm{hund}} \mathbf{S}_a \cdot \mathbf{S}_b$ & full pair-hopping Kanamori `kanamori_J_H`) | Canonical $(N_\uparrow, N_\downarrow)$ / $U(1)_N$ BLAS-Kronecker Lanczos ED ($\dim \le 860{,}000$), 12-coset $\mathbb{Z}_2^F$ Fermionic CAMPS (`P <= 32`), 4-term Wick-subtracted site-disjoint $d_{x^2-y^2}$ vs. interlayer $s_\pm$ pairing, finite-$T$ multi-sector $G_{ab}(i\omega_n; T)$, and 2-site Bilayer Rung CDMFT. |
| **Quantum Impurity, Kondo & Heavy Fermions** | `anderson_impurity_1d`, `kondo_lattice_1d`, `periodic_anderson_1d` | $T = 0$ continued-fraction & finite-$T$ Lehmann/FTLM $G_f(i\omega_n; T), A_{c,f}(\omega)$, Kondo screening cloud $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$, $(N_c, 2 S_{\mathrm{tot}}^z)$ ED, `(12, 4, 4)` Hybrid CAMPS, and single-band ED-DMFT (`run_ed_dmft`). |
| **$S = 1$ SPT & Lattice Bosons ($d \ge 3$)** | `spin1_haldane_chain` ($d = 3$), `bose_hubbard_1d` ($d = n_{\max} + 1$) | Analytical `aklt_exact` MPS, bipartite $U(1)$ sector ED, sparse FSA-MPO DMRG (`L <= 64`), string order $O_{\mathrm{str}}^z$, 1-RDM quasi-condensate $f_{\mathrm{cond}}$, Bethe-ansatz $K_{\mathrm{LL}}$, and Fock-cutoff audit. |

![Kitaev Topological Spin Liquids & Real-Time Dynamics Showcase](./docs/kitaev_showcase.png)

*Interactive viewer: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_explorer.html) ([source `./docs/kitaev_explorer.html`](./docs/kitaev_explorer.html)) — 4-vortex Kato non-Abelian braiding, chiral edge vacancy detour & Toric Code loop Born pinning*

![Kitaev Honeycomb Majorana QMC Thermodynamics, Half-Integer Thermal Hall & Dynamical Spin Structure Factor](./docs/kitaev_thermodynamics_sqw.png)

*Interactive viewer: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_thermo_sqw.html) ([source `./docs/kitaev_thermo_sqw.html`](./docs/kitaev_thermo_sqw.html)) — Majorana QMC fractionalized entropy, half-integer thermal Hall conductance & dynamical spin structure factor*

![2D Kitaev Honeycomb Finite-Temperature Crossover Convergence & Finite-Size Scaling](./docs/honeycomb_2d_qmc.png)

*Interactive viewer: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/honeycomb_2d_qmc_explorer.html) ([source `./docs/honeycomb_2d_qmc_explorer.html`](./docs/honeycomb_2d_qmc_explorer.html)) — 2D honeycomb Majorana QMC finite-size scaling (`8²`–`16²`, 56 temperature replicas)*

![3D Hyperhoneycomb (10,3)b Finite-Temperature Topological Phase Transition & Finite-Size Scaling](./docs/hyperhoneycomb_3d_qmc.png)

*Interactive viewer: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/hyperhoneycomb_3d_explorer.html) ([source `./docs/hyperhoneycomb_3d_explorer.html`](./docs/hyperhoneycomb_3d_explorer.html)) — 3D hyperhoneycomb `(10,3)b` loop-proliferation phase transition scaling (`3³`–`6³`, `P <= 864`)*

![[111]-Field Antiferromagnetic Kitaev Honeycomb CAMPS Entanglement Decomposition & Phase Diagram](./docs/kitaev_magnetic_field_camps.png?v=2)

![Magnetic-Field Response of Antiferromagnetic J-K-Gamma-J3 Honeycomb Models: 7-Metric CAMPS Validation, Gap Softening & 30/32-Spin Cylinders](./docs/kitaev_jkgamma_magnetic_response.png)

![Orthogonal 3D (J, K, h_[111]) Phase Diagram of the Spin-1/2 Kitaev-Heisenberg Honeycomb Model, Klein Duality & 32-Spin CAMPS Cross-Sections](./docs/kitaev_jkh_3d_phase_diagram.png)

*Interactive 3D phase diagram: [**Live 3D Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_jkh_3d_explorer.html) ([source `./docs/kitaev_jkh_3d_explorer.html`](./docs/kitaev_jkh_3d_explorer.html)) — rotatable orthogonal 3D `(J, K, h_[111])` phase domes, `h_[111] / K / J` cross-section slices & `4×4` (`2^32` CAMPS) overlay*

*Interactive $\langle \mathbf{S}^2(R) \rangle$ & impurity spectral viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/haldane_tll_kondo_s2_explorer.html) ([source `./docs/haldane_tll_kondo_s2_explorer.html`](./docs/haldane_tll_kondo_s2_explorer.html)) — AKLT/Haldane SPT bounded block-spin variance, vacancy-nucleated $S = 1/2$ edge moments, 1D TLL CFT chord-logarithm growth, Kondo singlet screening cloud $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$ & impurity retarded spectral density $A_f(\omega)$ explorer*

*Interactive Kondo lattice & Periodic Anderson heavy-fermion viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/kondo_doniach_pam_explorer.html) ([source `./docs/kondo_doniach_pam_explorer.html`](./docs/kondo_doniach_pam_explorer.html)) — 4-tab explorer covering half-filled Doniach RKKY $\leftrightarrow$ Kondo-insulator crossover, doped Tsunetsugu–Sigrist–Ueda kinetic ferromagnetism, Periodic Anderson orbital-resolved spectral hybridization gap $A_c(\omega), A_f(\omega)$ & Schrieffer–Wolff convergence, and bond-selective `(12, 4, 4)` Hybrid CAMPS*

*Interactive Multilayer 2D Hubbard superconductivity viewer (bilayer $s_\pm$ vs $d_{x^2-y^2}$, $\mathrm{La_3Ni_2O_7}$ $J_\perp$, and trilayer OP/IP self-doping): [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/multilayer_hubbard_sc_explorer.html) ([source `./docs/multilayer_hubbard_sc_explorer.html`](./docs/multilayer_hubbard_sc_explorer.html)) — 4-tab explorer covering 4-point Wick-subtracted site-disjoint bilayer $t_\perp / t$ pairing domes & interband $P_{BA}^{\mathrm{conn}} \lt 0$, $\mathrm{La_3Ni_2O_7}$ `3×2×2` $J_\perp / t$ crossover, `2×2×3` trilayer inner/outer plane self-doping & mirror symmetry, and vertical-rung 12-coset $\mathbb{Z}_2^F$ Fermionic CAMPS up to `4×2×2` (`P = 32`)*

*Interactive Frustrated 2D Magnetization Plateaus, Classical Order-by-Disorder & Superlattice NMR viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/frustrated_plateaus_nmr_explorer.html) ([source `./docs/frustrated_plateaus_nmr_explorer.html`](./docs/frustrated_plateaus_nmr_explorer.html)) — 4-tab explorer covering Triangular $1/3$ (`uud`) quantum zero-point vs. classical $O(3)$ thermal order-by-disorder plateaus, single-cluster full-$[0, 1]$ $3\times 3$ Kagome ($N = 27$, certifying $1/3$ & $7/9$ plateaus) plus high-field $m \ge 1/2$ $D_6$-symmetric 36-site Kagome (`kagome_36`, $N = 36$, $2^{36}$, certifying $5/9$ & $7/9$ plateaus + $\Delta m = 2/9$ jump, with `meV`/`K` & `J`/`T` unit switching), Shastry–Sutherland orthogonal-dimer ($J, J'$) $\chi = 1$ Spin CAMPS disentangling, and quadrupolar ${}^{59}\mathrm{Co}$ / ${}^{11}\mathrm{B}$ / ${}^{63}\mathrm{Cu}$ superlattice NMR line splitting*

*Interactive spin-wave viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spin_wave_explorer.html) ([source `./docs/spin_wave_explorer.html`](./docs/spin_wave_explorer.html)) — magnon dispersions and inelastic neutron cross-sections of non-collinear magnets, and zero-point selection of the triangular $1/3$ up-up-down state (linear spin-wave theory, checked against exact one-magnon states).*

*Interactive pyrochlore spin-ice viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spin_ice_explorer.html) ([source `./docs/spin_ice_explorer.html`](./docs/spin_ice_explorer.html)) — Pauling residual entropy, neutron pinch points, the $[111]$ kagome-ice plateau and ${}^{17}\mathrm{O}$ NMR local fields from monopoles (classical Monte Carlo of dipolar Ising spins).*

*Interactive thermal Hall viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/thermal_hall_explorer.html) ([source `./docs/thermal_hall_explorer.html`](./docs/thermal_hall_explorer.html)) — half-quantized Majorana plateau of the Kitaev spin liquid versus magnon (kagome, polarized $\alpha\text{-}\mathrm{RuCl_3}$) and triplon ($\mathrm{SrCu_2(BO_3)_2}$) thermal Hall signals, with a finite-cluster check of the Kubo formula.*

*Interactive $\mathrm{YbCl_3}$ quantum-critical viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/ybcl3_saturation_qcp_explorer.html) ([source `./docs/ybcl3_saturation_qcp_explorer.html`](./docs/ybcl3_saturation_qcp_explorer.html)) — magnon condensation, quantum critical fan, magnetization, magnon gap and ${}^{35}\mathrm{Cl}$ NMR $1/T_1$ near the saturation field $H_s = 5.93\text{ T}$ (dilute Bose-gas theory compared with 12-site exact diagonalization).*

*Interactive Quenched Bond Disorder, Strong-Disorder RG Random-Singlet State & Inhomogeneous NMR / Stretched-$T_1$ viewer: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/random_singlet_nmr_explorer.html) ([source `./docs/random_singlet_nmr_explorer.html`](./docs/random_singlet_nmr_explorer.html)) — 4-tab explorer covering 1D random-bond XXZ Dasgupta–Ma–Fisher Strong-Disorder RG (non-crossing random-singlet arches, Fisher infinite-randomness activated tunneling $\ln(\Omega_0/\Omega) \propto \sqrt{r}$, $P(r) \propto r^{-2}$, and 4-level RG-dimer $\chi(T), C(T)/T$) and exact conserved-$U(1)_{S^z}$ quenched-disorder frustrated 2D Kagome / Honeycomb ensembles, exposing the experimental $K_{\mathrm{peak}}(T) \neq \langle K \rangle(T)$ Knight-shift paradox ($\langle K \rangle \equiv K_{\mathrm{orb}} + A_{\mathrm{hf}} m_{\mathrm{bulk}}/B_0$) and stretched-exponential nuclear spin-lattice relaxation $R(t) \approx \exp[-(t/T_1^*)^\beta]$ alongside Johnston's exact first-moment $\langle T_1 \rangle = (T_1^*/\beta)\Gamma(1/\beta)$*

*Interactive spectroscopy viewer (ARPES, optical conductivity, RIXS, Raman & beyond-ED $S(\mathbf{q},\omega)$): [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spectroscopy_arpes_rixs_explorer.html) ([source `./docs/spectroscopy_arpes_rixs_explorer.html`](./docs/spectroscopy_arpes_rixs_explorer.html)) — real-frequency `FLEX` ARPES $A(\mathbf{k},\omega)$ and Kubo optical conductivity $\sigma(\Omega)$ paired with 4-way causal Matsubara continuation (80-digit Nevanlinna, Bryan MaxEnt $\pm 1\sigma$, Thiele Padé vs exact Lehmann), Kramers–Heisenberg core-hole RIXS & XAS versus ultra-short lifetime `UCL`, and polarization-angle-resolved Loudon–Fleury Raman (Knolle angle-isotropic Kitaev Majorana continuum vs $J_1$–$J_2$ square magnet) alongside 24-spin ($2^{24}$) `CAMPS` Chebyshev-MPS $S(\mathbf{q},\omega)$.*

## Solver & Finite-Temperature Selection Guide

Equipoise strictly separates **conserved symmetry sectors** ($\lVert [H, P_q] \rVert = 0$, solved independently via `SectorDecomposition`) from **non-conserved CEF excited subspaces** ($[H_{\mathrm{CEF}} + H_{\mathrm{exchange}}, P_n] \neq 0$, retained explicitly in `LocalMultipletExpansion`):

| Regime & Problem Type | Recommended Solver | Guardrail & Error Profile |
| :--- | :--- | :--- |
| Pure 2D/3D Kitaev ($\lVert [H, W_p] \rVert = 0$, `P <= 864`) | `thermodynamics_majorana_qmc` / `free_majorana` | Refuses $[H, W_p] \neq 0$ (`SolverRefusalError`); 10-bin Jackknife MC errors. |
| Conserved spin $U(1)_{S^z}$, Kitaev flux, fermion $(N_\uparrow, N_\downarrow), U(1)_N$, Kondo $(N_c, 2 S^z)$ | `SectorResolvedThermalSolver` (`.solve`, `.solve_fermionic_greens`) | Refuses $\lVert [H, P_q] \rVert > 0$ (`SectorConservationError`); separates `exact_sector_lehmann` (`is_exact=True`) from stochastic `sector_ftlm` (`is_exact=False`). |
| Automatic Hamiltonian symmetry discovery & irrep block reduction (`SU(2)`, tilted `U(1)_n`, translations, coupled spin-space point groups) | `SymmetryReducedSolver` (`discover_symmetries`, `build_irrep_decomposition`, `verify_symmetry_reduction_against_unreduced`) | Audits `[P_q, U_g] = 0` fixed-$M$ stabilizers, projective ray factors (deterministic cyclic fallback), & $\sum g_b \dim H_b = D_{\mathrm{Hilbert}}$; single-channel Wigner–Eckart $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$, INS & Moriya $1/T_1$ with separate $R_{\mathrm{dim}}$ and $R_{\mathrm{time}}$ reporting. |
| Frustrated small clusters (`P <= 20`, Spin-1 `L <= 11`, $d_{\mathrm{keep}}^N \le 65{,}536$) & $O(D)$-memory larger clusters (`P <= 24`, $U(1)_{S^z}$ `N <= 26`) | `run_ftlm_thermodynamics`, `run_tpq_thermodynamics` (`cTPQ`/`mTPQ`), `run_fermion_tpq_thermodynamics`, `run_tpq_dynamical_correlations` | Multi-core two-Krylov Kubo `FTLM` and $O(D)$-memory forward-mode tangent-Chebyshev `cTPQ` avoid false $1/T$ equal-time variance divergence when $[H, \mathcal{M}_\alpha] \neq 0$, audited against 2-vector `mTPQ` Legendre transformation & KMS-exact real-time `cTPQ`. |
| Beyond-ED $T = 0$ $3\times 3$ dynamical structure factor (`P = 24..64`), `RIXS` (`P <= 14` KH, `P <= 64` UCL) & Loudon–Fleury Magnetic Raman (`P <= 2,048` Kitaev, `P <= 64` general) | `run_zero_t_mps_dynamical_structure_factor` (`chebyshev_mps` / `tdvp2`), `compute_magnetic_raman`, `compute_rixs_spectrum` | Two-sided 2-qubit Weyl bounds ($\|\widetilde{H}\|_\infty \le 0.97$) + Chebyshev doubling audit inside `CAMPS` frame $C_0$; preconditioned complex BiCGSTAB core-hole Kramers–Heisenberg RIXS (`SC` $\Delta S = 0$ & `NSC` $\Delta S = 1$ + XAS) cross-checked against `UCL` & Majorana BdG Raman. |
| Causal Matsubara analytic continuation & real-frequency `FLEX` ARPES / optical conductivity / `ED-DMFT` / `RPA` spectroscopy | `continue_nevanlinna`, `continue_maxent`, `continue_pade`, `flex_real_frequency_arpes`, `dmft_real_frequency_spectrum`, `continue_dynamic_susceptibility` | 80-digit Nevanlinna–Schur + Pick PSD causality audit + simplex NNLS causal-cone denoising, Bryan SVD MaxEnt (fermionic & bosonic kernels with posterior $1\sigma$ bars), matrix-Dyson `FLEX` ARPES $A(\mathbf{k},\omega)$ & Wannier-velocity Kubo optical $\sigma_{\alpha\alpha}(\Omega)$. |
| 1D chains, width-2/3 2D cylinders (`P = 20..32+`), & multi-level CEF ($d_{\mathrm{keep}}^N > 65{,}536$) | `run_purification_thermodynamics` (intermediate/high $T$) or `run_metts_thermodynamics` (low $T$) | Purification has zero MC sampling noise (with deterministic SVD/Trotter/TDVP errors); METTS uses runtime-verified MUB / orthonormal collapse + CRN Kubo $\chi_{\alpha\beta}$ with block-Jackknife errors. |
| Real-time $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ & tensorial Moriya NMR $1/T_1(T)$ | `run_finite_t_spin_dynamics` / `LocalMultipletExpansion.solve` | Barthel ancilla-backwards TFD $\mathcal{L} = H \otimes I - I \otimes H^*$ (3 trajectories/source, strict `chi_dyn` cap; finite-$(t_{\max}, \eta)$ windowing). |
| Frustrated 2D magnetization plateaus ($1/3, 5/9, 7/9$, SS triplons) & high-field NMR | `solve_magnetization_plateaus` / `simulate_plateau_nmr_spectrum` / `scan_field_magnetization` | Single-pass $U(1)_{S^z}$ lower convex hull (`SectorConservationError` if $[H_0, S^z] \neq 0$), OYA + Bragg-peak finite-size filtering (`unscaled_finite_cluster_candidate`, `hc1_within_scanned_window`), & `NMRProbe` superlattice splitting (`1:2` `uud`, ${}^{11}\mathrm{B}$ / ${}^{63}\mathrm{Cu}$). |
| Classical $O(3)$ spin thermodynamics & thermal order-by-disorder (`N <= 1,000+`) | `run_classical_spin_mc` / `luttinger_tisza_lower_bound` / `compare_quantum_and_classical_plateaus` | Color-sublattice-vectorized Parallel-Tempering spherical Heatbath + Overrelaxation across arbitrary $3\times 3$ exchange + DM + single-ion anisotropy (refuses 4-spin / itinerant models; warns on $S^2$ vs. $S(S+1)$ Curie ratio & classical $C \to k_B$ equipartition). |
| Non-collinear magnon dispersions, INS $I(\mathbf{q}, \omega)$, $\mathbf{q} = \mathbf{0}$ ESR/AFMR & quantum ZPE | `LinearSpinWaveModel` / `run_experiment(..., solver="lswt")` | Refuses non-stationary states ($\lVert \mathbf{S}_i \times \mathbf{h}_i^{\mathrm{mol}} \rVert > \varepsilon \to$ `SolverRefusalError`), applies coherent-state $(1 - \frac{1}{2S})$ single-ion renormalization, audits Colpa dynamical stability & $1/S$ spin contraction ($\Delta S_\mu \ge S_\mu$). |
| 3D Pyrochlore Nearest-Neighbor & Ewald Dipolar Spin Ice ($\mathrm{Dy_2Ti_2O_7}, \mathrm{Ho_2Ti_2O_7}$) & ${}^{17}\mathrm{O}(1)/{}^{17}\mathrm{O}(2)$ NMR | `PyrochloreSpinIceModel.run_cmc` / `scan_kagome_ice_111_field` / `simulate_spin_ice_17o_nmr` | Schedule-invariant `kamestm` 1D causal-wavefront PT + reversible Melko–Barkema `2-in-2-out` short-loop worm updates + discrete-geometric BKL (`P_BKL == P_Metropolis`, bit-for-bit `max |dE| = 0.0` across C++20 & Python; 3D periodic Ewald dipolar + $6\times 6$ $I = 5/2$ $C_{2v}$ quadrupolar ${}^{17}\mathrm{O}$ NMR for both `8a/8b` & `48f` Wyckoff sites, Ewald $\alpha$-invariance $< 10^{-12}\text{ T}$). |
| Transverse topological thermal Hall (Majorana, LSWT magnons, SS triplons & open-cluster Kubo+$2M_E^z/T$) | `compute_magnon_thermal_hall`, `compute_triplon_thermal_hall`, `compute_open_cluster_kubo_thermal_hall` | 4-corner Cayley non-Abelian Wilson-loop $c_2(\rho)$ Berry curvature ($\sum C_\nu = 0$, $< 10^{-15}$ $\mathbf{B} \to -\mathbf{B}$ antisymmetry; refuses unstable/gapless modes, $J'/J \ge 0.675$, triplon BEC & torus $M_E^z$; tags open-cluster broadened Kubo `open_cluster_finite_eta_diagnostic_only` with $\eta \to 0^+$ Ward audit). |
| Quasi-2D honeycomb Kramers-doublet magnon BEC quantum criticality ($\mathrm{YbCl_3}$, $H_s \approx 5.93\text{ T}$ for $\mathbf{H} \parallel a$) | `Quasi2DMagnonBECModel.scan_phase_diagram`, `Quasi2DMagnonBECModel.point_state`, `solve_ybcl3_single_ion_cef`, `exact_honeycomb_cluster_thermodynamics` | Stage 1–2 $\mathrm{Yb^{3+}}$ CEF ($\Delta_1 \approx 21\text{ meV}, g_a \approx 3.68$), 2D logarithmic T-matrix repulsion renormalization inside a $C^1$ Bogoliubov–Popov potential $\Omega(T, H)$ (strict-2D $T_c^{\mathrm{3D}}(J_\perp = 0) \equiv 0$ vs 2D BKT `estimate_2d_bkt_temperature_K`, dilute validity guardrail $H \ge 0.65 H_s$, Maxwell residual $< 10^{-11}$, ${}^{35}\mathrm{Cl}$ NMR $1/T_1$ & $P=12$ $U(1)_{S^z}$ ED parity). |
| Quenched bond disorder, 1D random-singlet SDRG & inhomogeneous NMR / stretched-$T_1$ diagnostics | `run_dasgupta_ma_sdrg`, `run_disordered_spin_ensemble`, `simulate_disordered_nmr_and_stretched_t1` | Underflow-free log-variable XXZ Dasgupta–Ma–Fisher SDRG ($L \le 4000$, refuses $J \le 0$ & $\Delta > 1$; flags weak-disorder pre-asymptotic regime) + conserved-$U(1)_{S^z}$ full-Lehmann disorder/vacancy ensembles (`P_active <= 12`), certifying $\lvert P^{-1}\sum_i \chi_i^{\mathrm{unif}} - \chi_{\mathrm{bulk}}^{zz}\rvert < 10^{-15}$, $\langle K \rangle_{\mathrm{spec}} \equiv K_{\mathrm{orb}} + A_{\mathrm{hf}} m_{\mathrm{bulk}}/B_0$ vs $K_{\mathrm{peak}}(T)$, and Johnston $\langle T_1 \rangle = (T_1^*/\beta)\Gamma(1/\beta)$. |
| Finite-$T$ quantum impurity, single-band Mott crossover/transition & bilayer dimer correlations | `solve_finite_t_anderson_impurity`, `run_ed_dmft`, `run_bilayer_rung_cdmft` | Broadening-free Matsubara $G(i\omega_n), \Sigma(i\omega_n)$ + bath-sensitivity audits (`N_b in {2..4}` interactive; flags `unconverged_*`); refuses `2×2×2 + bath` thermal ED & small-bath broken-symmetry Nambu claims. |
| Weakly coupled ions/dimers above $T_c$ ($H = H_0 + V_{\mathrm{inter}}$) | `cluster_perturbation_susceptibility` / `EffectiveModel.certify_limit` | Per-ion normalized CPT/RPA (`bonds_normalization="per_cluster"`); refuses Stoner instabilities $\lambda_{\max}(T) \ge 1$. |
| First-principles `QE` + `Wannier90` + `QE-GIPAW` / `TB2J` material bridge | `AbInitioMaterialModel` (`derive_exchange_from_wannier`, `simulate_many_body_nmr`, `audit_abinitio_consistency`) | First-class $J_{ij} \in \mathbb{R}^{3\times 3}$ (`9 = 1 + 5 + 3`) + site $R_i \in SO(3)$ covariance ($< 10^{-13}$), signed $C_Q$ vs $\nu_Q$ (`234.965 MHz/(barn·a.u.)`), $K_{\mathrm{chem}} \approx \sigma_{\mathrm{ref}} I - \boldsymbol{\sigma}$ sign guardrail, and `site_summed` vs multi-config `bond_resolved` $A_{ni}$ Moriya-$T_1$ refusal (`SolverRefusalError`). |

## Multi-Method Cross-Verification Matrix & One-Command Reproducibility

Every regime in Equipoise that admits **two or more mathematically independent representations or algorithms** can be cross-checked directly on the identical Hamiltonian—either across all **18 canonical domain suites** in one command (~12 s on a laptop) or ad hoc on any user-defined `SpinModelSpec`:

```bash
# 1. Run all 18 built-in multi-method verification suites (or pass --suite kitaev,thermo,dynamics,spin_ice,abinitio,symmetry,tpq,continuation,rixs)
PYTHONPATH=src:cpp python3 -m equipoise verify

# 2. Ad-hoc multi-solver cross-checks on any model at T = 0, finite-T thermodynamics, or real-time dynamics & NMR 1/T1
PYTHONPATH=src:cpp python3 -m equipoise compare --model kitaev_honeycomb --l1 3 --l2 2 --boundary torus --K -4.0 --solvers ed,free_majorana,camps
PYTHONPATH=src:cpp python3 -m equipoise compare-thermo --model kitaev_honeycomb --l1 2 --l2 2 --boundary torus --K -4.0 --temperatures 4.0,15.0,60.0
PYTHONPATH=src:cpp python3 -m equipoise compare-dynamics --model heisenberg_xyz_chain --sites 4 --boundary open --Jx 1.0 --Jy 0.7 --Jz 1.3 --Dm 0.0,0.0,0.35 --temperatures 8.0
```

| Suite Key (`--suite`) | Physical Problem & Observable | Independent Methods Cross-Checked Head-to-Head | Verified Discrepancy |
| :--- | :--- | :--- | :---: |
| `kitaev` (`kitaev_representations`) | 2D Kitaev torus $E_0/P$, $u(T)$, & 2-vison quench $S^{\alpha\alpha}(t)$ | Statevector Lanczos ED $\leftrightarrow$ Free Majorana BdG $\leftrightarrow$ 32 Spin $\mathbb{Z}_2$ Flux Sectors $\leftrightarrow$ 20-Coset Spin CAMPS | $2.0 \times 10^{-11}$ |
| `toric` (`stabilizer_toric_code`) | 2D Toric Code ground-state energy $E_0/P$ | Symplectic Pauli Stabilizer Tableau $\leftrightarrow$ Lanczos ED $\leftrightarrow$ $\chi = 1$ Spin CAMPS | $< 10^{-14}$ |
| `spin1` (`spin1_aklt_spt`) | $S = 1$ AKLT bond energy ($-2/3$) & $E_0/L$ | Analytical $\chi = 2$ `aklt_exact` MPS $\leftrightarrow$ $U(1)_{S^z}$ Sector ED $\leftrightarrow$ Sparse FSA-MPO DMRG | $3.3 \times 10^{-11}$ |
| `fermion` (`fermion_kondo_camps`) | $2\times 2$ Hubbard ladder & $L = 3$ Kondo lattice $E_0$ | Canonical $(N_\uparrow, N_\downarrow)$ / $(N_c, 2S^z)$ Kronecker ED $\leftrightarrow$ 12-Coset $\mathbb{Z}_2^F$ CAMPS $\leftrightarrow$ `(12,4,4)` Hybrid CAMPS & MPS | $< 10^{-12}$ |
| `thermo` (`finite_t_four_way`) | Open 1D XX chain $u(T), C(T), \chi_{zz}^{\mathrm{Kubo}}(T)$ (plus 5-way Kitaev torus with `ftlm` & `majorana_qmc`) | Analytical Jordan–Wigner Free Fermions $\leftrightarrow$ Full-$2^L$ Lehmann Gibbs $\leftrightarrow$ $U(1)_{S^z}$ Sector Gibbs $\leftrightarrow$ Hauschild TFD MPS Purification | $4.0 \times 10^{-6}$ |
| `dynamics` (`dynamics_barthel_vs_lehmann`) | Off-diagonal XYZ+DM $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ & SI Moriya ${}^{63}\mathrm{Cu}$ $1/T_1(T)$ | Exact Full-Spectrum Lehmann Trace $\leftrightarrow$ Barthel Ancilla-Backwards TFD Real-Time MPS | $1.0 \times 10^{-3}$ ($< 0.5\%$ in $1/T_1$) |
| `cef` (`cef_downfolding_multilevel`) | $t_{2g}^5$ exchange $(J, K, \Gamma, \Gamma')$ ($\zeta \ll U$) & $\mathrm{Yb^{3+}}$ $d_{\mathrm{keep}}=4$ multi-level CEF $\chi_{\alpha\beta}(T)$ | 36-State 2-Site Fock Downfolding $\leftrightarrow$ Closed-Form Rau–Lee–Kee Formula; Multi-Level CEF `exact_full` $\leftrightarrow$ General-$d$ TFD Purification | $3.1 \times 10^{-6}$ |
| `impurity` (`impurity_and_dmft`) | Anderson impurity $A_f(\omega)$, $U = 0$ $G_0(i\omega_n)$, & Bethe lattice fixed point | Finite-$T \to 0$ Multi-Sector Lehmann $\leftrightarrow$ $T = 0$ Continued-Fraction Lanczos; Analytic $U=0$ Resolvent; Bethe $\lvert \Delta - t^2 G_{\mathrm{imp}}\rvert$ (`N_b = 4`) | $6.6 \times 10^{-4}$ ($2 \times 10^{-14}$ exact limits) |
| `plateaus` (`plateaus_lswt_classical`) | Saturated `bernu_12` XXZ+DM modes, $2\times 2$ Shastry–Sutherland $E_0/P$, & 1D $O(3)$ $u(T)$ | 12-Mode 1-Magnon Quantum ED $\leftrightarrow$ $24\times 24$ Colpa LSWT ($< 10^{-13}$); $U(1)_{S^z}$ Plateau ED $\leftrightarrow$ $\chi = 1$ CAMPS ($-3/8$); Fisher (1964) Exact $\leftrightarrow$ PT Classical $O(3)$ MC | $9.1 \times 10^{-4}$ |
| `spin_ice` (`spin_ice_cmc_and_ewald`) | $1\times 1\times 1$ ($N = 16$) Dipolar Spin Ice $u(T)$ & magnetized $\mathbf{q}=\mathbf{0}$ ${}^{17}\mathrm{O}$ internal field | Exact $2^{16} = 65{,}536$-State Boltzmann Partition Function $\leftrightarrow$ Loop+BKL Deterministic CMC; 3D Periodic Ewald ($N_d = 1/3$) $\leftrightarrow$ Direct Open-Sphere Lattice Sum | $2.4 \times 10^{-2}\text{ K}$ / $2.2 \times 10^{-3}\text{ T}$ |
| `thermal_hall` (`thermal_hall_and_bec_qcp`) | Kagome+DM Berry curvature, isolated SS dimer, open-cluster $\kappa_{xy}$, & $\mathrm{YbCl_3}$ BEC-QCP | Colpa Symplectic $c_2$ Wilson Loop $\leftrightarrow$ 1-Magnon Spin-Flip Bloch; Triplon BdG $\leftrightarrow$ 16-State 4-Spin ED; Lehmann Kubo $+ 2M_E^z/T$ Ward Identity; Maxwell $(\partial M/\partial T)_H = (\partial S/\partial H)_T$ | $1.5 \times 10^{-12}$ |
| `disorder` (`disorder_sdrg_stretched_nmr`) | Inhomogeneous 4-spin XXZ gap, quenched-disorder NMR $\langle K \rangle$, & $\beta = 1/2$ recovery | Log-Variable Dasgupta–Ma SDRG $\leftrightarrow$ 4-Spin ED; Site-Resolved vs Bulk $\chi_{zz}$ & First-Moment Knight-Shift Sum Rule; Pollak–Johnston Laplace Identity $\langle T_1 \rangle = 2 T_1^*$ | $3.4 \times 10^{-7}$ |
| `abinitio` (`abinitio_wannier_gipaw_covariance`) | Wannier90 `_hr.dat` $t_{mn}(\mathbf{R}) \to J_{ij}$, local $SO(3)^N$ frames, & GIPAW EFG NMR | 2-Site Löwdin $3\times 3$ $J_{ij}$ $\leftrightarrow$ Rau–Lee–Kee; Global vs Random Site-Rotated $SO(3)^N$ $E_0(\mathbf{B}), \chi_{\alpha\beta}(T)$; Wannier $U(N_{\mathrm{orb}})$ Gauge; Cartesian `nu_Q_tensor` $\leftrightarrow$ PAS $H_Q$ | $3.2 \times 10^{-5}$ ($< 10^{-14}$ exact covariances) |
| `symmetry` (`automatic_symmetry_reduction`) | $SU(2)$ ring, tilted-axis $U(1)_{\hat{\mathbf{n}}}$+DM, & `[111]`-field $J$-$K$-$\Gamma$ $3\times 3$ $S(\mathbf{q}, \omega; T)$ & $1/T_1$ | Wigner–Eckart Highest-Weight $(S, \mathbf{k}, G_{\mathbf{k}})$ Irreps & Tilted $U(1)_{\hat{\mathbf{n}}}$ / Coupled $C_{3v}$ Spin-Space Irreps $\leftrightarrow$ Unreduced Full-$2^N$ Spectrum, Kubo $\chi_{\alpha\beta}(T)$ & Lehmann $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ | $1.4 \times 10^{-13}$ |
| `rpa` (`fluctuation_pairing_rpa`) | Bilayer & square Hubbard spin/charge susceptibilities & Fermi-surface pairing gap | $\mathbf{k}$-Space Multi-Orbital RPA $\leftrightarrow$ Real-Space Cluster RPA $\leftrightarrow$ Scalar Hubbard Formula & Linearized FS $d_{x^2-y^2}$ ($B_{1g}$) Gap Audit | $< 10^{-12}$ |
| `tpq` (`tpq_and_zero_t_mps_dynamics`) | Non-commuting XYZ+DM+field ring $u(T), \chi_{\alpha\beta}^{\mathrm{Kubo}}(T)$, KMS, & $T=0$ $S_{\alpha\beta}(\mathbf{q}, \omega)$ | Forward-Mode Tangent `cTPQ` $\leftrightarrow$ `mTPQ` Legendre $\leftrightarrow$ Full Gibbs (`KMS < 10^{-13}`); $T=0$ Lanczos ED $\leftrightarrow$ `CAMPS` Chebyshev-MPS $\leftrightarrow$ 2-Site TDVP | $< 1.5 \times 10^{-2}$ |
| `continuation` (`analytic_continuation_spectroscopy`) | Correlated Anderson impurity $A_f(\omega)$, Pick causality, & `FLEX` ARPES / optical $\sigma_{\alpha\alpha}(\Omega)$ | 80-Digit Nevanlinna + Pick PSD $\leftrightarrow$ Bryan SVD MaxEnt $\leftrightarrow$ 80-Digit Thiele Padé $\leftrightarrow$ Exact Multi-Sector Lehmann & $C_4$ Wannier Kubo Drude Audit | $< 1.5 \times 10^{-2}$ ($C_4 < 10^{-14}$) |
| `rixs` (`rixs_and_magnetic_raman`) | 2D Kitaev Loudon–Fleury Raman, Knolle $E_g$ isotropy, & core-hole RIXS `SC`/`NSC` channels | Co-Tree Parity-Projected 2-Majorana BdG $\leftrightarrow$ Full-$2^P$ Quantum Spin ED ($< 10^{-13}$, $I_{xx}=I_{xy}$); Complex BiCGSTAB Kramers–Heisenberg $\leftrightarrow$ Asymptotic `UCL` RIXS & $q=0,\pi$ Selection Rules | $< 1.5 \times 10^{-2}$ (Raman $< 10^{-13}$) |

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
| Frustrated 2D Magnetization Plateaus & NMR | `12`–`36` spins (`bernu_12`, `3×3` & `kagome_36` `P=27,36`, `2×2` SS) | Triangular $1/3$ `uud` (`2:1` ${}^{59}\mathrm{Co}$ NMR, `0.34 s`), full-$[0,1]$ `N=27` & `N=36` Kagome $5/9, 7/9$ & $\Delta m = 2/9$ jump ($\dim \le 9.4 \times 10^7$), SS $\chi = 1$ CAMPS & ${}^{11}\mathrm{B}$ NMR |
| Fermion Sectors, Finite-$T$ SIAM & DMFT | `N_orb = 2..5` (`N_b = 2..4` interactive) | Exact multi-sector $G(i\omega_n; T)$, Bethe Mott metal–insulator crossover (`~0.25 s`) & 2-site Bilayer Rung CDMFT (`~0.9 s`) |

## Installation & Quickstart

> **Note (`Python >= 3.10`):** Direct Python `import equipoise` requires **Python 3.10 or newer** (e.g. `int.bit_count()` in Fock-space bitmask kernels; macOS system `/usr/bin/python3` 3.9 is not supported—use Homebrew/pyenv/conda `python3.10+` or `uv run`, as the MCP server launcher `mcp_entry.py` does automatically).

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

# 1. One-call 18-domain cross-method verification suite + ad-hoc ground-state & finite-T multi-solver checks
report = eq.verify_cross_methods("all", raise_on_failure=True)  # 18/18 multi-representation checks
spec = eq.SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", J=0.35, K=1.0, Gamma=0.15, h111=0.20)
audit = eq.analyze_model(spec)
cmp_gs = eq.compare_solvers(spec, solvers=["ed", "camps", "mps"], chi_max=20, n_sweeps=6)
cmp_th = eq.compare_finite_t_solvers(
    eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.0, Jy=2.0, Jz=0.0),
    temperatures_K=[6.0, 20.0, 60.0],  # compares free_xx_exact, exact_full, sector_exact, purification, ftlm
)

# 2. Microscopic CEF+SOC -> 2-site Lowdin exchange -> Kubo chi(T) + 35Cl NMR / ESR pipeline
pipe = eq.run_downfolding_pipeline([
    {"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0},
    {"stage": "project", "keep": "lowest_kramers_doublet"},
    {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}},
    {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "solver": "ed"},
    {"stage": "observe", "temperatures_K": [5.0, 20.0, 100.0], "nmr": {"isotope": "35Cl", "hyperfine_T_per_muB": 1.2}},
])

# 3. Conserved-sector finite-T Green's function & single-band Bethe ED-DMFT Mott crossover (k_B T / D ~ 0.05)
dmft_fl = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4)
dmft_mi = eq.run_ed_dmft(U_meV=7.2, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4, initial_guess="insulating")
assert dmft_fl.quasiparticle_weight_z > 0.60 and dmft_mi.quasiparticle_weight_z < 0.06

# 4. Frustrated 2D magnetization plateaus (U(1)_Sz convex hull + OYA audit + 2:1 uud 59Co NMR splitting)
sp_tri = eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2)
plat = eq.solve_magnetization_plateaus(sp_tri)
nmr_uud = eq.simulate_plateau_nmr_spectrum(sp_tri, target_m_over_msat=(1, 3), isotope="59Co", b_ext_T=10.0, hyperfine_T_per_muB=-5.0)
assert nmr_uud["num_distinct_nmr_sites"] == 2  # 2:1 (8 up : 4 down) bimodal uud splitting

# 5. Zero-overhead arbitrary crystal graphs (z=5 Ghosh-Shastry Maple-Leaf & full pair-hopping Kanamori 2-orbital chain)
g_maple = eq.CrystalSpinGraph.maple_leaf_2d(2, 1, J_dimer=2.5, J_tri=1.0, J_hex=1.0, bc_x="periodic", bc_y="periodic")
assert abs(eq.run_experiment(g_maple.to_spec(), solver="ed")["observables"]["energy_per_spin"] - (-0.375 * 2.5)) < 1e-11
fg_2orb = eq.FermionGraphModel.two_orbital_chain_or_ladder(n_cells=2, U_a=4.5, U_b=4.5, U_interorb=None, kanamori_J_H=0.5)
res_2orb = eq.run_experiment(fg_2orb.to_spec(), solver="ed", compute_gap=True)

# 6. Automatic Hamiltonian symmetry discovery & Wigner-Eckart / spin-space irrep solver (157x dim compression on Bernu-12)
sym = eq.SymmetryReducedSolver(sp_tri)
th_sym = sym.solve_thermodynamics([5.0, 20.0], method="exact_irrep_lehmann")

# 7. Loudon-Fleury Magnetic Raman (exact Majorana BdG vs Spin ED / CAMPS) & Kramers-Heisenberg core-hole RIXS
sp_kit = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=-2.8, Ky=-3.2, Kz=-6.4)
ram_maj = eq.compute_magnetic_raman(sp_kit, polarization="Eg_1", method="free_majorana")
ram_ed = eq.compute_magnetic_raman(sp_kit, polarization="Eg_1", method="exact_lanczos_ed")
assert np.max(np.abs(ram_maj.intensity_per_site - ram_ed.intensity_per_site)) < 1e-12
rixs = eq.compute_rixs_spectrum(sp_kit, q_vectors=[[0.0, 0.0], [np.pi, 0.0]], method="kramers_heisenberg", gamma_core_meV=2.0)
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
- **Fluctuation–Dissipation tensor convention**: For $S_{\alpha\beta}(\mathbf{q}, \omega) = \int dt\,e^{i\omega t}\langle \delta\mathcal{M}_\alpha(\mathbf{q}, t)\delta\mathcal{M}_\beta(-\mathbf{q}, 0)\rangle_T$, KMS detailed balance is $S_{\beta\alpha}(-\mathbf{q}, -\omega) = e^{-\beta\hbar\omega} S_{\alpha\beta}(\mathbf{q}, +\omega)$ and the dissipative susceptibility tensor is $\chi''_{\alpha\beta}(\mathbf{q}, \omega) = \frac{1}{2\hbar}[S_{\alpha\beta}(\mathbf{q}, +\omega) - S_{\beta\alpha}(-\mathbf{q}, -\omega)] = \frac{1 - e^{-\beta\hbar\omega}}{2\hbar} S_{\alpha\beta}(\mathbf{q}, \omega)$ (`chi_imag_tensor` is stored in $\hbar = 1$ energy units `meV^-1`).
- **METTS collapse bases & Purification systematics**: Complete $d + 1$ MUBs are used for prime/prime-power $d$ ($d = 2, 4$, odd primes); for composite $d \ge 6$, candidate bases are verified for $\lvert \langle b_i \vert b'_j \rangle \rvert^2 = 1/d$ at runtime with orthonormal fallback $(I_d, F_d)$. Low-$T$ bond scaling $\chi_{\mathrm{METTS}} \sim \chi_{\mathrm{GS}}$ vs. $\chi_{\mathrm{Purification}} \sim \chi_{\mathrm{GS}}^2$ is a typical non-degenerate heuristic trend rather than a general complexity guarantee. Purification eliminates Monte Carlo sampling noise while retaining deterministic SVD truncation and Trotter/TDVP discretization errors.
- **Variational $H^2$ variance, `TV = 0` targets & empirical `LimitCertificate`**: $\sigma_H^2$ evaluates $\langle H^2 \rangle - \langle H \rangle^2$ without additional MPO approximation on the **given variational MPS**. `LimitCertificate` provides an **empirical convergence audit** over tested finite cluster sizes and parameter grids rather than a mathematical convergence proof. Each `TV = 0` guarantee applies to its specific discrete target measure (see [Section 1 of `docs/physics_validation.md`](./docs/physics_validation.md#1-architecture-exact-sampling-tv--0-target-distributions--unitaryframe)); Monte Carlo estimators of thermal averages and $M_2$ retain finite-sample statistical uncertainties.
- **Wannier 4-index $U_{mnpq}$ vs $O(N_{\mathrm{orb}})$ Kanamori, `TB2J` vs Löwdin, & `ValidationCertificate` scope**: Under general complex Wannier orbital gauge transformations $W \in U(N_{\mathrm{orb}})$, exact many-body spectrum invariance requires co-rotating $(H_1, U_{mnpq})$ (`rotate_four_index_coulomb_tensor`); the 3-parameter real Kanamori form is closed only under real orthogonal $O(N_{\mathrm{orb}})$ rotations (`project_four_index_to_kanamori`). `parse_tb2j_exchange` ingests magnetic-force-theorem Green's-function exchange around a reference state (distinct from strong-coupling 2-site Fock/Löwdin `derive_exchange_from_wannier`). Finally, `ValidationCertificate` records mathematical/numerical consistency **within the specified model Hamiltonian and declared representation scope** rather than guaranteeing agreement with an arbitrary real material outside the model's assumptions.

## Documentation, Origin & License

- **Detailed Documentation**: [`docs/physics_validation.md`](./docs/physics_validation.md) ([Japanese / 日本語](./docs/physics_validation.ja.md)) · [`docs/benchmarks.md`](./docs/benchmarks.md) · [`docs/references.md`](./docs/references.md) · [`cpp/README.md`](./cpp/README.md) · [`plugins/equipoise-spin-lab/README.md`](./plugins/equipoise-spin-lab/README.md)
- **Origin & Making-Of**: Built through repeated rounds of adversarial collaboration between **Gemini 4 Carbon** (mathematical design and implementation) and **Opus 5.0/5.5** and **Fable 5.2** (independent critique via executable Python counterexamples, exhaustive enumeration, independent exact-diagonalization cross-checks, and literature verification).
- **License**: Core Python package (`src/equipoise/`, `tests/`, `examples/`) under [MIT License](./LICENSE); optional `cpp/` extension bundling `kamestm` / `kamepoolalloc` under `MIT AND (Apache-2.0 OR GPL-2.0-or-later)` ([`cpp/LICENSE`](./cpp/LICENSE)).

---

*This README was generated by Gemini 4 Carbon.*
