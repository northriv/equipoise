# Changelog

All notable changes to Equipoise are listed here, newest first.

## [Unreleased]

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
