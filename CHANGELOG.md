# Changelog

All notable changes to Equipoise are listed here, newest first.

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
