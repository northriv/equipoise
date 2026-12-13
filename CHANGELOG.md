# Changelog

All notable changes to Equipoise are listed here, newest first.

## [Unreleased]

## [0.8.2] - 2026-12-13

Equipoise 0.8.2 corrects the second-order term of the FLEX and linearized Eliashberg self-energy for models with several orbitals on one site, adds the static (Hartree–Fock) self-energy around the FLEX normal state, and adds C++ backends for FLEX, the fluctuation RPA, CAMPS on arbitrary graphs, DMFT and classical Monte Carlo. FLEX uses the C++ backend by default when the extension is built. Fermion models whose orbitals are not all connected by hopping are now detected, and each connected group can be solved separately.

Results of version 0.8.1 for FLEX and for the mass renormalization of the linearized Eliashberg equation change for models with more than one orbital per site; models with one orbital per site are unaffected.

### Fixed

- **Multi-orbital second-order subtraction in FLEX and linearized Eliashberg** (`fluctuation_flex.py`, `fluctuation_eliashberg.py`): the normal fluctuation vertex previously subtracted `(1/4)(U^s + U^c) chi0 (U^s + U^c)`, which agrees with the conserving second-order subtraction for a single orbital per site (`U^s = U^c = U`) but overcounts inter-orbital second-order terms (`3 U'^2` instead of `2 U'^2`). It now uses `(3/2) U^s (chi_s - (1/2) chi0) U^s + (1/2) U^c (chi_c - (1/2) chi0) U^c`, matching the exact second-order Kanamori diagram sum for arbitrary `(U, U', J)`. Single-orbital-per-site models are unchanged; multi-orbital-site results from 0.8.1 change at second order.
- **Bosonic `1/(i Omega_m)` jump tail and Nyquist Hermiticity in Matsubara transforms** (`fluctuation_flex.py`, `fluctuation_flex_gap.py`, `fluctuation_dynamic.py`): inter-orbital pair components of `chi0(tau)` have a discontinuity `c1 = chi0(beta^-) - chi0(0^+)` that produces a `c1 / (i Omega_m)` high-frequency tail. `_boson_to_tau` now subtracts this tail analytically (`c1 * (tau / beta - 1/2)`) and projects the Nyquist slot onto its Hermitian part, reducing the Matsubara symmetry error `Sigma(-i omega_n) - Sigma(i omega_n)^dagger` at the frequency cutoff from `O(1/N)` to `< 1e-13`; `audit_dynamic_susceptibility` and `equal_time_correlations` account for the same `c1` tail.
- **Two-dimensional `Eu` pairing-irrep purity** (`fluctuation_pairing.py`): `classify_pairing_symmetry` now normalizes the two-component `(p_x, p_y)` projection by the combined subspace weight rather than a single partner component.
- **Point-group subgroup closure in property-tensor projection** (`property_tensors.py`): `_symmetrizer` closes caller-supplied operation lists under multiplication before averaging so generator sets produce exact group projections.
- **Periodic ligand shells and NQR internal-field stick windows** (`cef_superposition.py`, `resonance.py`, `charge_environment.py`): `ligand_shell` wraps fractional relative coordinates before image enumeration so unwrapped atomic coordinates find all neighbors; `simulate_nqr_internal_field_spectrum` scales its stick-collection margin with `fwhm_MHz` and empirical kernel width while keeping uniform Gaussian quadrature; `sample_charge_configuration` snaps the uncorrelated compensating donor onto a valid diamond carbon site without altering the caller's RNG stream consumption.
- **Zero-projection sector connected shift in `SectorResolvedThermalSolver.solve(..., probe_operator_b=...)`** (`sectors.py`): sectors `q` with `P_q B P_q == 0` (such as `(N_up = 0, N_dn = 0)`) were previously skipped when subtracting `<B>_T`, omitting `|<B>_T|^2 w_q(T)` from the 0th spectral moment and `beta |<B>_T|^2 w_q(T)` from `chi_kubo_from_spectrum_ion_meV_inv` under finite `hz` or non-zero `<B>_T`; both `exact_sector_lehmann` and `sector_ftlm` now include the exact zero-frequency connected shift across all sectors.

### Added

- **Charge-conserving components of a fermion graph model** (`equipoise.lattice_graph_components`; `FermionGraphModel.charge_components`, `FermionGraphModel.solve_charge_components`): when hoppings do not connect all orbitals (for example blocks of a layered structure without inter-block hopping), the electron number of each connected group is conserved. Sector exact diagonalization finds the minimum over all distributions, but a matrix-product-state solver keeps the distribution of its starting state and converges, with a small energy variance, to the lowest state of that distribution only. `run_camps` now issues a `ChargeComponentWarning` in that case and the result names the distribution it stayed in (`component_electron_numbers`, `charge_component_warning`); `exact_sector_ed` reports the distribution of the ground state. If no interaction couples the groups, `solve_charge_components` solves each group in the particle-number sectors near its share (exact diagonalization or CAMPS) and selects the distribution of the lowest total energy, which is exact and replaces one large problem by several small ones; it also returns the energy distance to the next distribution. Groups coupled by an interaction are refused with an explanation. Without a field, with spin-independent hoppings and `|n_up - n_down| <= 1`, only one sector per electron number is solved (spin symmetry), about half as many. `discover_symmetries` lists the groups for a `FermionGraphModel` (`SymmetryDiscoveryReport.charge_components`, tag `ComponentCharges(U(1)^n)`); its term-wise `Z_2` generators see only the parities of the conserved numbers.
- **C++20 / `kamestm` finite-temperature fermion Green's function, ED-DMFT / bilayer-rung CDMFT, classical `O(3)` spin MC, and automatic symmetry-reduction backends** (`cpp/dmft_eigen.hpp`, `cpp/classical_mc_eigen.hpp`, `cpp/symmetry_eigen.hpp`, `use_cpp=True` by default when `equipoise_cpp` is built):
  - **Finite-T Anderson impurity, ED-DMFT, and bilayer-rung CDMFT** (`solve_finite_t_anderson_impurity`, `run_ed_dmft`, `audit_ed_dmft_bath_sensitivity`, `run_bilayer_rung_cdmft`, and new cooperative parameter scanner `scan_ed_dmft_stm`): real-symmetric Kronecker `(N_up, N_dn)` multi-sector Lehmann (`exact_sector_lehmann`) and matrix-free deflated two-sector Krylov (`sector_ftlm` with Leave-One-Out Jackknife errors), analytic-Jacobian multi-start Levenberg–Marquardt star-bath fitting, `n_bath = 6` (`4^7 = 16,384` states/iter in tens of seconds with `allow_large_bath=True`, down from `> 10 min` in pure Python, and up to `n_bath = 7` via `sector_ftlm`), and lock-free `kamestm` (`CampsFieldStmNode`) neighbor bath warm-starting.
  - **Classical `O(3)` vector-spin Parallel-Tempering Monte Carlo** (`run_classical_spin_mc`, `compare_quantum_and_classical_plateaus`): color-sublattice spherical Heatbath + microcanonical Overrelaxation + single-ion quadratic anisotropy Metropolis on a barrier-free 1D causal-wavefront `kamestm` (`QmcLadderStmNode`) temperature ladder with deterministic slot/sweep SplitMix64 streams (`max |dE| == 0.0` thread-count invariance across `n_threads`), radix-2 FFT Madras–Sokal `tau_int`, and 10-bin Jackknife statistics.
  - **Automatic symmetry reduction and selection-rule dynamics** (`build_irrep_decomposition`, `SymmetryReducedSolver`, `verify_symmetry_reduction_against_unreduced`): C++20 `std::popcount` `x_mask`-grouped Pauli sparse COO builder, zero-buffer `H @ V` isometry projection, translation Bloch basis builder, parallel Hermitian irrep diagonalization, and zero-3D-buffer geometric-phasor selection-rule `C_{ab}(q, t; T)` across `SU(2)` Wigner–Eckart highest-weight, aligned `U(1)`, and general `Z_2 x k` spin-space-group regimes.
  - **Static/dynamic multi-orbital RPA, Fermi-surface linearized Eliashberg, and fluctuation NMR** (`cpp/fluctuation_rpa_eigen.hpp`; `bare_susceptibility`, `pairing_vertex`, `matsubara_bare_susceptibility` for both `method="fft"` and `method="direct"`, `matsubara_rpa`, `projected_normal_vertex`, `dynamic_vertices`, `solve_linearized_eliashberg`, `run_linearized_eliashberg`, `bare_spin_spectral_slope`, `rpa_spin_spectral_slope`, and `nmr_observables`): fused symmetry-reduced mesh evaluation of `(X0, Y0(eta), Y0(2*eta))`, multi-core imaginary-time FFT and direct band-sum bubbles sharing `FlexFft3DPlan` / `KameComplexBuf`, single-pass Cooper + normal Fermi-surface RPA vertex contraction, and multi-core block-Toeplitz/Hankel Lanczos Eliashberg solver.
  - **Multi-core nuclear-spin-bath `CCE-1..4` Hahn-echo `T_2` engine** (`cpp/cce_eigen.hpp`; `CCESpec` extended with `order = 4`, `quad_cutoff_A`, `max_quads` in both Python and C++20; `evaluate_cce_realization`, `compute_cce_hahn_echo_t2`, `compare_host_coherence_kanai2022`): L1/L2-resident `D x D` eigenbasis Hahn-echo cluster traces supporting `I >= 1` quadrupolar nuclei (`14N`, `11B`, `10B`) and connected 4-spin irreducible cluster factorization with work-stealing parallelization across realizations and clusters.
  - **Intra-run multi-core `CAMPS` & 2-site `DMRG` parallelization** (`cpp/kame_concurrency.hpp`, `cpp/camps_eigen.hpp`, `cpp/jkgamma_eigen.hpp`, `cpp/fermion_camps_eigen.hpp`, `cpp/impurity_eigen.hpp`, `cpp/kondo_eigen.hpp`, `cpp/multilayer_hubbard_eigen.hpp`, `cpp/lattice_graph_camps_eigen.hpp`, `cpp/spin1_eigen.hpp`, `cpp/boson_eigen.hpp`): condition-variable-parked (`0%` idle CPU) persistent chunk worker pool (`PersistentChunkWorkerPool`) with FLOP-threshold and outer-pool nesting guards (`ScopedParallelNestingGuard` / `WorkerPoolGuard`), accelerating Pauli-slab bond environment updates, zero-slab support-bounded `[q_min, q_max]` `<H^2>` variance and observable contractions, deterministic per-sample SplitMix64 Perfect Pauli Sampling for Stabilizer Rényi Entropy `M_2`, 20/12/4-coset `Cl_2` Gram eigensolves, and large-`chi` 2-site Lanczos `H_eff` matrix-vector products with deterministic thread-count-invariant reductions (`set_max_threads(1)` vs `set_max_threads(N)`).
- **Static (Hartree–Fock) self-energy around the FLEX normal state** (`equipoise.fluctuation_flex_hf`: `run_flex_hartree_fock`, `FlexHartreeFockResult`, `density_matrix`, `static_self_energy`; integrated C++20 / `kamestm` engine in `cpp/flex_eigen.hpp`): the frequency-independent self-energy `U^c(q = 0) (n - n_ref)` in the same-site pair basis, iterated to self-consistency with `run_flex` or alone (`dynamic=False`). With `use_cpp=True` (and in `scan_flex_parameter_stm(..., hf_mode=...)`), `Sigma(k, i w_n)` and `Sigma^HF` are updated simultaneously inside a single C++20 + `kamepoolalloc` SCF loop with optional joint Pulay/DIIS acceleration and lock-free `kamestm` neighbor warm-starting, and `dynamic=False` skips intermediate bubble FFTs. `mode="relative"` subtracts the static self-energy of the non-interacting occupations, for Hamiltonians that already contain a mean field; `mode="full"` does not. The uniform static charge response of the Hartree–Fock state equals the RPA charge susceptibility (tested by finite differences, including orbital-off-diagonal fields). `run_flex` itself is unchanged.
- **Optional C++20 / `kamestm` FLEX and graph CAMPS/ED backends** (`cpp/flex_eigen.hpp`, `cpp/lattice_graph_camps_eigen.hpp`): C++20 engines (`use_cpp=True`, the default when the extension is built) for 2D/3D multi-orbital `run_flex` (with optional DIIS acceleration), `solve_flex_gap`, `scan_flex_parameter_stm`, `CrystalSpinGraph` (`GenericSpinGraphCampsCpp`), and `FermionGraphModel` (`FermionGraphCampsCpp`, real/complex Kronecker sector Lanczos ED, 12-coset `Z_2^F` / 4-coset `U(1)_N` CAMPS, and `FermionGraphModel.from_wannier_cluster`), with worker thread count controlled via `EQUIPOISE_NUM_THREADS`, `OMP_NUM_THREADS`, or `equipoise_cpp.set_max_threads`.

### Changed

- **FLEX uses the C++ backend by default when `equipoise_cpp` is built** (`run_flex`, `solve_flex_gap`, `run_flex_gap`, `run_flex_hartree_fock`: `use_cpp=True`). Without the extension nothing changes: the NumPy implementation runs, and `use_cpp=False` selects it explicitly. The two agree to `1e-8` or better in the self-energy, the density matrix and the gap eigenvalues (tested for several orbitals per site, intersite terms, both double-counting modes, with and without the dynamical part). The result records the backend (`backend_used`). The C++ backend runs on all cores unless `EQUIPOISE_NUM_THREADS` or `OMP_NUM_THREADS` is set (or `equipoise_cpp.set_max_threads` is called); with one thread it is still several times faster than NumPy. For `run_flex_hartree_fock` the two backends iterate differently (one joint loop in C++, an outer loop around `run_flex` in NumPy): converged results agree, but `iterations` and the state returned when a limit is reached do not have the same meaning.
- **Iteration limits of the C++ FLEX backend** (`cpp/flex_eigen.hpp`): the joint Hartree–Fock + FLEX loop is limited by `max_iter` per ramp stage (`hf_max_iter` applies to `dynamic=False` only). A run that ends before the interaction ramp is finished returns `converged=False` and the Stoner factors of the interaction fraction it reached.

**Full changes**: https://github.com/northriv/equipoise/compare/v0.8.1...v0.8.2

## [0.8.1] - 2026-12-13

Equipoise 0.8.1 fixes the Matsubara bubble for models with several orbitals on one site and adds a self-consistent fluctuation-exchange (FLEX) normal state with its gap equation, generic response and symmetry tools, and a superposition-model crystal field.

### Fixed

- **Matsubara bubble with several orbitals per site** (`matsubara_bare_susceptibility`, `method="fft"`): for pairs of different orbitals `chi0(tau)` is not periodic, and the transform to frequency treated it as periodic. The error decreased only as `1/N` in the number of `tau` points, about 0.3 % in a two-orbital bilayer at the default settings. The two end points are now treated separately and the error is second order again. Models with one orbital per site are unaffected. Results of 0.8.0 that use the dynamic susceptibility of a multi-orbital-site model (`run_linearized_eliashberg`, `matsubara_rpa`, `equal_time_correlations`) change at that level.

### Added

- **Self-consistent FLEX normal state** (`equipoise.fluctuation_flex`: `run_flex`, `FlexResult`, `audit_flex`): the Green's function dressed by the self-energy from its own spin and charge fluctuations, at fixed density, with an adaptive ramp of the interaction and an audit of density, self-consistency, Matsubara symmetry and causality. The frequency-independent (Hartree–Fock) self-energy is dropped.
- **Gap equation with the dressed Green's function** (`equipoise.fluctuation_flex_gap`: `run_flex_gap`, `solve_flex_gap`, `noninteracting_reference`): the linearized gap equation on all mesh momenta and Matsubara frequencies in the orbital basis, for a FLEX solution or for a bare reference on the same grids. Solutions carry their point-group label, frequency parity and Fermi-surface weight; inter-band pairs that open no gap on the Fermi surface are listed separately. No transition temperature is reported.
- **Static-vertex diagnostics** (`leading_spin_mode_width`, `channel_frequency_profiles`, `static_ranking_caveat`): the frequency width of the leading spin mode and the frequency dependence of the coupling in each static pairing channel. Near a magnetic instability a static vertex overweights the channels carried by the critical mode; the results now say so.
- **Magnon-BEC point state** (`Quasi2DMagnonBECModel.point_state`, `MagnonBECPointState`): the stationary state of the Hartree–Fock–Popov potential at one `(T, H)` point, with `M`, `dM/dH` and the spin susceptibility. `M(H)` is odd and `M(0) = 0`.
- **Static operator susceptibility** (`static_operator_susceptibility`): the isothermal Kubo (Lehmann) susceptibility of any Hermitian operators for any finite level scheme, for example a crystal-field multiplet in a magnetic field with Stark, quadrupole or strain operators. It uses the same overflow-free kernel as the magnetic `susceptibility_tensor_vs_T`.
- **Property-tensor symmetry** (`equipoise.property_tensors`): projection onto, and a basis of, the tensors a point group allows. Each index is polar or axial, and an optional one-dimensional character covers sublattice parity or time reversal. Symmetric index pairs are supported. Ill-formed characters are refused.
- **Superposition-model crystal field** (`equipoise.cef_superposition`):
  - Newman superposition Hamiltonian on any `J` multiplet, ligand shells with periodic images, and a least-squares fit of the intrinsic parameters with a choice of target orientation.
  - Stevens coefficients of a Hamiltonian.
  - Stark operators `dH/dE` from field-induced ionic displacements (`dfpt.field_induced_displacements`).
- **Public Nelder–Mead** (`nelder_mead_minimize`, `NelderMeadResult`): bounded, deterministic, with an iteration callback. The NQR internal-field fit now calls it and gives the same results as before.

### Changed

- `audit_flex` tests `Sigma(-i w) = Sigma(i w)^dagger` below half the frequency cutoff, where the `tau` discretization does not spoil it, and reports the value over all frequencies separately.
- `stevens_operators` now returns all `2k + 1` operators of each rank: it adds `O41`, `O4-1`, `O61`, `O6-1`, `O65` and `O6-5`, following Hutchings. Existing keys are unchanged. The docstring now notes that `O43`, `O4-3`, `O63` and `O6-3` are half of Hutchings' normalization.

**Full changes**: https://github.com/northriv/equipoise/compare/v0.8.0...v0.8.1

## [0.8.0] - 2026-12-12

Equipoise 0.8.0 adds open-system ODMR and NMR modelling of color centers, spin-stress coupling for any host crystal, multilayer spin/charge-fluctuation pairing, and new Quantum ESPRESSO bridges. Everything stays pure NumPy, with no SciPy dependency. First tagged release; it covers all changes since the 0.7.0 version bump (6d93708).

### Color centers and ODMR

- **Open-system optical cycle**: Lindblad optical-cycle model with CW steady state, adiabatic elimination and pulse propagation, a declarative rate-equation engine, and a pulsed-ODMR protocol layer.
- **Single-ion and pair models**: d³ (Cr³⁺) extensions (Racah B and C, trigonal v and v′, C₃ frame), multiplet selection with orbital reduction, Cr pair and excited-pair subspaces, excitation-transfer kinetic Monte Carlo, and nonlinear (Auger) quenching.
- **Spin baths and coherence**: nuclear spin baths on substitutional lattices from CIF neighbor shells, CCE Hahn-echo T₂, relaxometry, and ODMR uncertainty analysis.
- **Static P1 bath for NV ODMR** (`equipoise.p1_bath`): the spectrum of one NV⁻ with its ¹⁴N in a random P1 bath. Near shells are diagonalized exactly; the far bath enters through the exact characteristic function. NV–P1 cross relaxation and the GSLAC, where a static bath fails, are refused.
- **Charge states and electric fields** (`equipoise.charge_neutrality`, `equipoise.charge_environment`): self-consistent Fermi level and charge-state fractions of frozen defects, N⁺ and acceptor placement models, screened point-charge fields, and the C₃ᵥ NV⁻ ground-state Stark coupling.
- **Defect search and fitting**: defect candidate enumeration with DFT exporters, symmetry screening, a `.magres` parser with ZFS and parameter provenance, resonance inverse problems with DFT priors, and declarative multi-dataset fitting that refuses rank-deficient fits.

### Stress and strain

- **NV spin–stress** (`equipoise.nv_stress`): hybrid-form spin–stress Hamiltonian for all four NV orientations, with experimental, Hsieh 2019 and DFT parameter sets, diamond Hooke's law, and coupling fits from ZFS tensors.
- **Any host and site symmetry** (`equipoise.spin_stress`, `equipoise.elasticity`): symmetry-adapted linear coupling of a rank-2 spin tensor to stress or strain, built by projection onto site-group invariants. Includes anisotropic stiffness and host presets for diamond, hBN, 4H-SiC and α-Al₂O₃, plus V_B⁻ in hBN and Cr³⁺ in Al₂O₃ defect frames.
- **No double counting**: a supplied first-principles ZFS carries its reference stress, and only the increment is added. Applying stress to a ZFS without a reference is refused.
- `ODMRProbe` and the `OpticalCycleModel` presets for NV⁻, V_B⁻ and Cr³⁺ accept `stress_GPa`. The P1 bath model also compresses the bath lattice.

### Multilayer fluctuation pairing

- Static multi-orbital RPA with q-mesh symmetry reduction, Fermi-surface extraction, a linearized gap equation, and point-group classification of gap functions with a `PairingCertificate`. This adds a 15th cross-check suite.
- Kanamori multi-orbital kernels, intersite V and J⊥ terms, a pairing sensitivity map, and a comparison of periodic RPA with cluster exact diagonalization.
- NMR observables from the RPA: Knight shift, 1/(T₁T), Korringa ratio, and per-nucleus hyperfine form factors.
- Matsubara-frequency susceptibilities and equal-time RPA correlators.
- The frequency-dependent linearized Eliashberg equation on the Fermi surface. It is non-self-consistent, and no transition temperature is reported.

### Quantum ESPRESSO and DFT bridges

- Native pure-NumPy space-group symmetry, spin-dipolar ZFS from QE `wfc.dat`, and anisotropic eFNV defect thermodynamics.
- **DFPT dielectric analysis** (`equipoise.dfpt`): ph.x Γ force constants, ε∞, Born charges and labelled TO modes (irreps from the factor group), ε₀, and field-induced displacements.
- Fixed-frame EFG analysis, NQR and NMR fitting workflows, and mCIF and QE-GIPAW bridges.
- Identifies the `two_fermi_energies` truncation bug in qe-gipaw up to 7.4. Adds UPF v1 support and warnings on cutoff fallbacks.

### Other changes

- CAMPS runners return the learned Clifford gates. `PauliSumTable.to_terms()` and `format()` print Hamiltonians before and after a frame change.
- Continuous spin symmetry is now detected from the SVD of the commutator matrix. This fixes an intermittent misdetection on Python 3.13.
- Explorer pages separate physics text from method notes. Two pages were split by topic; their old URLs remain as short pages linking to the new ones.
- An explorer reduction audit was added, and example outputs now record software provenance.

**Full changes**: https://github.com/northriv/equipoise/compare/6d93708...v0.8.0
