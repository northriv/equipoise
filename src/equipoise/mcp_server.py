# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
mcp_server.py — Zero-Dependency KAME-Style Embedded-Kernel & Jupyter Notebook
Model Context Protocol (MCP) JSON-RPC 2.0 Server for the Equipoise Quantum Spin Laboratory
(`python3 -m equipoise mcp`).

Architecture (modeled directly on KAME's embedded IPython + STM `Snapshot` MCP interface):
  1. Persistent in-process interactive kernel (`execute_code`, `execute_code_async`,
     `get_result`, `stop_job`) sharing zero-copy process memory with Equipoise's C++20
     `kamestm` transactional nodes (`RunTelemetryStmNode`, `CampsFieldStmNode`,
     `QmcLadderStmNode`).
  2. Wait-free Copy-on-Write (`Payload`) intermediate-state inspection via
     `shot = Snapshot(Root()["active"])` inside `execute_code` as well as non-blocking
     `tree` and `lab_status` tools that bypass the execution lock.
  3. On-disk `.ipynb` Jupyter notebook session tools (`notebook_status`, `notebook_read`,
     `notebook_edit`) + optional ZMQ `ipykernel` connection-file publishing so human
     physicists and AI agents share the same reproducible laboratory notebook.
  4. Preserves pre-flight algebraic symmetry/guardrail tools (`analyze_model`,
     `estimate_resources`, `list_models`) and backward-compatible declarative dispatch.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import threading
import time
import traceback
import uuid
from typing import Any, BinaryIO, Dict, List, Mapping, Set, Tuple

from . import __version__
from .lab import (
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    estimate_resources,
    list_supported_models,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from .notebook_kernel import EmbeddedLabKernel
from .stm import RunNode

EQUIPOISE_MCP_INSTRUCTIONS = """\
You are connected to the Equipoise Quantum Spin Laboratory via its embedded interactive Python kernel and Copy-on-Write Software Transactional Memory (STM) tree (`kamestm`).
Pre-imported kernel globals: `eq` (`equipoise`), `np` (`numpy`), `SpinModelSpec`, `Root()`, `Snapshot()`, `Transaction()`, `RunNode`, `sleep(sec)`, and `mcp_checkpoint(progress)`.

IMPORTANT: Call `equipoise_api` first to learn the Python API, the 21 supported quantum lattice model families, scientific guardrails, and the `Snapshot(Root()["active"])` intermediate-state payload interface.

Workflow for calculations & live intermediate-state inspection:
1. Pre-flight audit: Always run `eq.analyze_model(spec)` (or the `analyze_model` tool) first, display `hamiltonian_preview`, and verify `assumption_checklist`, `geometry_warnings`, and `solver_eligibility`.
2. Long-running scans / QMC / DMRG / CAMPS: Launch via `execute_code_async('''...''')` and store the final output in a kernel global variable.
3. Live intermediate state (zero context-window bloat, thread-safe CoW `Payload`):
   - Quick status: `get_result(job_id)` or `tree("active", depth=2)` (never blocks even while C++20 workers run).
   - Rich slicing / fitting / plotting mid-run: call `execute_code` with:
         shot = Snapshot(Root()["active"])
         shot.summary()          # or shot.values, shot.energies_per_spin, shot.generations, shot.swept_sweeps, shot.table()
     All arrays on `shot` are immutable (`writeable=False`) wait-free STM snapshots. Never read raw mutable Python lists/dicts being written by a running background thread; read `Snapshot(...)` until `get_result(job_id)` reports `"done"` or `"stopped"`.
   - Scientific guardrail: Whenever `shot.provisional` is `True` (`certificate_issued == False`), treat intermediate energies/observables strictly as provisional convergence diagnostics — never cite them as converged `ValidationCertificate` results.
   - Early cancellation: `stop_job(job_id)` halts both Python `mcp_checkpoint()` / `sleep()` loops and in-flight C++20 `kamestm` / Lanczos / DMRG / QMC kernels cleanly while preserving partial `Snapshot` data.
4. Shared Jupyter `.ipynb` workflow: `notebook_status` -> `notebook_read` -> `notebook_edit` (always relay `reload_notice` to the user after editing `.ipynb` on disk).
5. In `execute_code`, put a bare expression on the last line to return values rather than `print(...)`.
"""

EQUIPOISE_API_REFERENCE: Dict[str, str] = {
    "overview": """\
# Equipoise Embedded Kernel & Python API Quick Reference

Pre-imported globals in `execute_code` / `execute_code_async`:
- `eq` (`equipoise`), `np` (`numpy`), `SpinModelSpec`, `QuantumLatticeModelSpec`
- `Root()` — global STM root node (`Root()["active"]`, `Root()["runs"]`, `Root()["jobs"]`, `Root()["scratch"]`)
- `Snapshot(node=None)` — immutable Copy-on-Write read view (`Snapshot(Root()["active"])` -> `RunSnapshot`)
- `Transaction(node)` / `node.iterate_commit(fn)` — optimistic atomic write on `ValueStmNode`s
- `mcp_checkpoint(progress)` — publish progress string & check cooperative `stop_job` flag
- `sleep(sec)` — interruptible sleep checking `mcp_checkpoint` every 20 ms

Core functions (`import equipoise as eq`):
- `eq.list_supported_models()` -> list of all 21 quantum lattice model families
- `g_sp = eq.CrystalSpinGraph.from_unit_cell(bravais, sublattices, bonds, shape=(3, 3), bc="periodic")` (or `.square_j1_j2`, `.maple_leaf_2d`, `.breathing_kagome_2d`, `.breathing_pyrochlore_3d`) -> `g_sp.to_spec()` (`family="custom_spin_lattice"`, zero-overhead dispatch across C++20 `u1_sz_sector_lanczos` up to `N = 36`, 20-coset `CAMPS`, `Purification`, `METTS`, `Barthel` `3x3` dynamics, `solve_magnetization_plateaus`, `NMR`, `ClassicalSpinLattice` MC, and Colpa `LSWT`, with RCM 1D MPS bandwidth minimization); `fg = eq.FermionGraphModel(n_orb, hoppings, U=..., density_bonds=..., exchange_bonds=...)` (or `.two_orbital_chain_or_ladder`, `.triangular_hubbard`, `.kagome_hubbard`) -> `fg.to_spec()` (`family="custom_fermion_lattice"`, BLAS-Kronecker `(N_up, N_dn)` ED + 12-coset `Z_2^F` CAMPS + `SectorDecomposition` Matsubara `G_{ab}(i*omega_n; T)`)
- `spec = SpinModelSpec(family="multilayer_hubbard_2d", l1=3, l2=2, n_layers=2, t=1.0, t_perp=1.25, U=8.0, n_up=5, n_down=5)`
- `ana = eq.analyze_model(spec)` -> `hamiltonian_preview`, `symmetries`, `geometry_warnings`, `solver_eligibility`, `assumption_checklist`
- `est = eq.estimate_resources(spec, solver="auto", chi_max=32, n_sweeps=8)`
- `res = eq.run_experiment(spec, solver="auto", chi_max=32, n_sweeps=8, compute_gap=True)`
- `cmp = eq.compare_solvers(spec, solvers=["ed", "camps", "mps"], chi_max=24, n_sweeps=8)`
- `vrep = eq.verify_cross_methods("all")` (or `eq.list_cross_check_suites()`, `eq.compare_finite_t_solvers(spec, [6.0, 20.0, 60.0])`, `eq.compare_dynamical_solvers(spec, [8.0])`) -> one-call multi-method cross-verification across 21 canonical solver/representation pairs (`ED` vs `Majorana` vs `Z2 flux` vs `CAMPS` vs `Stabilizer` vs `AKLT` vs `Jordan-Wigner` vs `Purification` vs `FTLM` vs `cTPQ/mTPQ` vs `METTS` vs `Barthel TFD` vs `Rau-Lee-Kee` vs `Colpa LSWT` vs `Fisher O(3)` vs `Spin-Ice Loop/BKL CMC` vs `Ewald/Sphere` vs `Log-SDRG` vs `AbInitio Wannier/GIPAW/SO(3)` vs `SU(2) Wigner-Eckart / Tilted U(1)_n / Spin-Space Irreps` vs `k-space / real-space RPA + FS gap equation` vs `T=0 CAMPS Chebyshev-MPS / TDVP2` vs `Nevanlinna / Bryan-MaxEnt / Pade / FLEX ARPES & Optical` vs `Loudon-Fleury Raman & Kramers-Heisenberg / UCL RIXS` vs `Broken-Symmetry SDW HF + Generalized RPA Ward-Takahashi Goldstone & Ku-Berlijn-Lee Unfolding` vs `Directed-Loop SSE QMC + Winding Spin Stiffness & Matsubara-MaxEnt Dynamics` vs `No-Double-Occupancy d=3 t-J (+3-Site) Combinadic ED / Graded FSA-DMRG / Hubbard O((t/U)^2) SW Limit & Mott 2x Transfer`)
- `sym = eq.SymmetryReducedSolver.from_spec(spec)` (or `eq.discover_symmetries(spec)`, `eq.build_irrep_decomposition(spec)`, `eq.verify_symmetry_reduction_against_unreduced(spec, [5.0, 20.0])`) -> 3-layer automatic Hamiltonian symmetry discovery & exact `StageKind.EXACT_UNITARY` irrep solver across continuous `SU(2)` (Wigner-Eckart tensor-channel reduction), arbitrary tilted `U(1)_n` axes (with explicit `[P_q, U_g] == 0` stabilizer audit), Bravais translations, coupled spin-space point groups `J_{g(i)g(j)} == R_g J_{ij} R_g^T` (with projective ray-factor audit & deterministic cyclic fallback), term-wise GF(2) Pauli `Z_2` flux stabilizers, and antiunitary Kramers audits
- `cif = eq.parse_cif_structure("crystal.cif", magnetic_elements=["Ni"], reduce_to_primitive=True)` & `eq.export_qe_pw_input(cif["structure"], site_starting_magnetization={"Ni1": 0.5, "Ni2": -0.5}, hubbard_u_eV={"Ni-3d": 3.5})`; `mat = eq.AbInitioMaterialModel(name, structure=cif["structure"], wannier=eq.parse_wannier90_hr(hr_txt, ...), **eq.parse_qe_gipaw_output(gipaw_txt, include_core_relax=False))` -> `mat.derive_exchange_from_wannier(bonds, shell="t2g5")` (`J_{ij} in R^{3x3}`, `9 = 1 + 5 + 3` `mat.decompose_exchange(...)`, local `R_i in SO(3)` `mat.transform_local_spin_frames(...)`), 4-index Wannier `U_{mnpq}` `eq.rotate_four_index_coulomb_tensor(...)` & `eq.project_four_index_to_kanamori(...)`, `mat.to_spin_spec()`, `mat.to_fermion_graph()`, `mat.to_lswt()`, `mat.to_nmr_probe(nuc)`, `mat.simulate_many_body_nmr(nuc, [5.0, 25.0], sigma_ref_ppm=...)`, `eq.fit_transferred_hyperfine_from_configurations(...)`, `eq.parse_tb2j_exchange(...)`, and `eq.audit_abinitio_consistency(mat)`
- `fb = eq.benchmark_frames(spec, chi_max=20, n_sweeps=8, include_equal_time_mps=True, include_gaussian_frames=True)` -> equal-`chi` & equal-wall-time `UnitaryFrame` benchmark (`IdentityFrame`, `CliffordFrame`, `GaussianOrbitalFrame`, `CompositeFrame`; `|E - E_ED|/unit`, `sigma_H^2/P^2`, `M_eff/M_0`, `Span_eff/Span_0`, `'strict_win'` [only when equal-wall-time MPS is run and beaten] vs `'equal_chi_win'` vs `'entanglement_only_trap'`)
- `uf = eq.GaussianOrbitalFrame.hartree_fock_natural_orbital_frame(spec)` (or `.rung_bonding_frame(spec)` / `.kinetic_band_frame(spec)` / `eq.CliffordFrame.from_kitaev_flux_disentangler(spec)`); `uf.verify_spectrum_invariance(h_tab)` -> `SpectrumInvarianceCertificate`; `eq.run_framed_experiment(spec, uf, post_solver="mps", chi_max=16)` -> exact `StageKind.EXACT_UNITARY` solver & observable pullback
- `ion = eq.solve_single_ion({"shell": "t2g5", "crystal_field": {"trigonal": -40.0}, "soc": 400.0})` & `proj = eq.project_low_energy_multiplet(ion, keep="lowest_kramers_doublet")` -> exact `4f^n` / `d^n` CEF+SOC ED, gauge-fixed `g`-tensor, `S >= 1` ZFS `(D, E)`, Van Vleck `chi_VV`, and single-ion `chi(T), M(H), C(T)`
- `pipe = eq.run_downfolding_pipeline([{"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0}, {"stage": "project", "keep": "lowest_kramers_doublet"}, {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}}, {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "B_cryst_T": (0.0, 0.0, 5.0), "solver": "ed"}, {"stage": "observe", "thermo_method": "auto", "temperatures_K": [2.0, 10.0, 50.0, 200.0], "nmr": {"isotope": "35Cl", "nu_Q_MHz": 4.8, "hyperfine_T_per_muB": 1.2}, "esr": {"freq_GHz": 9.4}}])` -> 5-stage downfolding + physical experimental forward probes (`chi(T) + chi_VV`, `C(T)`, `S(T)`, `M(H)`, `NMR`/`NQR`, `ESR`, `ODMR`; `thermo_method="auto"` dispatches exact/FTLM for `P <= 18` / `L_spin1 <= 9` and automatically upgrades to MPS `"purification"` for larger 1D chains and 2D cylinders, or accepts `"purification"` / `"metts"` explicitly)
- `ft = eq.run_ftlm_thermodynamics(spec, [2.0, 10.0, 50.0, 200.0])` -> multi-core C++20 Kubo Finite-Temperature Lanczos (`P <= 20`, Spin-1 `L <= 11`, `[H, M_a] != 0` safe, exact low-eigenstate deflation + Leave-One-Out Jackknife 1-sigma error bars); `tpq = eq.run_tpq_thermodynamics(spec, [2.0, 10.0, 50.0], ensemble="both", use_u1_sectors=True)` / `eq.run_fermion_tpq_thermodynamics(f_mod, [100.0, 300.0])` / `eq.run_tpq_dynamical_correlations(spec, [8.0, 25.0])` -> `O(D)`-memory `cTPQ` (`P <= 24` with `n_deflate=0`, `U(1)_{Sz}` `N <= 26`) with step-size-free forward-mode tangent Chebyshev Kubo `chi_{ab}(T)`, 2-vector `mTPQ` + Legendre ensemble-equivalence audit, canonical `(N_up, N_dn)` fermion `cTPQ`/`mTPQ` with 1RDM-Wick-subtracted connected pairing, and KMS-exact real-time `cTPQ` dynamics & Moriya NMR `1/T_1(T)`
- `zdyn = eq.run_zero_t_mps_dynamical_structure_factor(spec, q_vectors, omegas_meV, method="chebyshev_mps", chi_gs=24, chi_dyn=32, n_cheb=120)` & `eq.compare_zero_t_dynamics_solvers(spec, ...)` -> beyond-ED (`N = 24-64`) zero-temperature `3x3` `S_{ab}(q, omega; T=0)` inside the disentangled `CAMPS` Clifford frame `C_0` via two-sided Weyl-bounded Jackson-Chebyshev MPS moments or 2-site Krylov TDVP
- `ac = eq.continue_matsubara(iw_n, g_iw, omegas_meV, method="nevanlinna")` (or `continue_nevanlinna`, `continue_maxent`, `continue_pade`, `compare_analytic_continuation_methods`, `compute_pick_causality_audit`, `project_onto_causal_cone`) -> 80-digit Nevanlinna-Schur causal continuation + Pick PSD audit, Bryan SVD MaxEnt (fermionic & bosonic kernels with posterior `1-sigma` bars), and 80-digit Thiele Pade; `arpes = eq.flex_real_frequency_arpes(flex_res, wannier, k_path, compute_optical=True)` (`A(k, omega)`, `Z_k`, & Wannier-velocity Kubo optical conductivity `sigma_{aa}(Omega)`), `eq.dmft_real_frequency_spectrum(dmft_res)`, & `eq.continue_dynamic_susceptibility(chi_iw)`
- `ram = eq.compute_magnetic_raman(spec, omegas_meV, polarization="Eg_1", method="auto")` (`"free_majorana"` up to `P <= 2048` on 2D Kitaev tori, `"exact_lanczos_ed"` up to `P <= 18`, `"camps_chebyshev"` up to `P <= 64`, `"exact_lehmann"` at `T > 0`), `eq.scan_raman_polarization_angle(spec)`, & `eq.compare_raman_solvers(spec)`; `rixs = eq.compute_rixs_spectrum(spec, q_vectors, omega_loss_meV, omega_in_meV=..., eps_in=..., eps_out=..., method="kramers_heisenberg")` (C++20 complex BiCGSTAB core-hole resolvent up to `P <= 14`, `"ucl_ed"` up to `P <= 18`, `"ucl_camps_chebyshev"` up to `P <= 64`, separating XAS, elastic, spin-conserving `Delta S = 0`, and spin-flip `Delta S = 1`) & `eq.compare_rixs_kramers_heisenberg_and_ucl(spec, ...)`
- `sdw = eq.run_sdw_hartree_fock(wtb, kernel, supercell=(2, 2, 1), pattern="neel", kT=0.05, density=1.82)`, `sdw.unfolded_arpes(k_path, omegas)`, `eq.audit_sdw_goldstone_mode(sdw)`, `eq.compute_sdw_generalized_rpa(sdw, q_pts, omegas)`, `eq.predict_sdw_nuclear_fields(sdw, hyperfine_bonds)`, & `eq.simulate_sdw_nqr_spectrum(sdw, freqs_MHz, hyperfine_bonds, isotope="139La", nu_Q_MHz=...)` -> broken-symmetry collinear Spin-Density-Wave / antiferromagnetic metal multi-orbital Hartree-Fock + collective-mode Generalized RPA (`Im chi^{xx}(q, w)`, `Im chi^{zz}(q, w)`, `Im chi^{cc}(q, w)`, exact Ward-Takahashi Goldstone mode `(I - chi_0^{+-}(0, 0) U^s) m^z_SDW == 0`, competing-wavevector instability detection, Ku-Berlijn-Lee Bloch ARPES unfolding, and sublattice hyperfine internal-field NQR spectra)
- `sse = eq.run_sse_thermodynamics(spec, [1.5, 4.0, 12.0], q_vectors=[[0.0, 0.0], [np.pi, np.pi]], n_matsubara=24)`, `eq.audit_sse_sign_problem(spec)`, & `eq.continue_sse_dynamical_structure_factor(sse, temp_index=0, omegas_meV=np.linspace(0.0, 6.0, 121), nmr_isotope="35Cl", hyperfine_coupling_T_per_muB=1.2)` -> sign-problem-free Syljuasen-Sandvik Directed-Loop Stochastic Series Expansion QMC (`N <= 1,000+` in 1D/2D/3D, auto-detecting tilted `U(1)_n` axes such as `YbCl3` `H || a` and refusing frustrated XY odd cycles via `SolverRefusalError` with an explicit cycle witness; exact `u(T), C_v(T), m(T, H), chi_parallel(T)`, Pollock-Ceperley winding-number spin stiffness `rho_s(T, H)`, Dirichlet/order-statistic Matsubara `chi^{zz}(q, i*Omega_m)` + `f`-sum rule `C_2^{zz}(q)`, and `MaxEnt`/`Nevanlinna`/`Pade` real-frequency `S^{zz}(q, omega; T)` + Moriya NMR `1/T_1(T)`, a mean over the `q_vectors` of the run: for the rate of a nucleus give all wave vectors of the cluster)
- `tj = eq.TJLatticeModel(lx=4, ly=2, n_layers=2, t=1.0, t_perp=0.8, J=0.4, J_perp=0.8, include_three_site=True, n_holes=2)` (`SpinModelSpec(family="tj_lattice" | "bilayer_tj" | "trilayer_tj", ...)`), `tj.exact_sector_ed()`, `tj.run_dmrg(chi_max=96)`, `eq.compute_tj_pair_binding(tj)`, `eq.run_tj_thermodynamics(tj, [15.0, 50.0], method="ctpq")`, `eq.compute_tj_dynamical_response(tj, q_vectors, omegas_meV, channel="single_particle")`, & `eq.EffectiveModel.hubbard_to_tj(lx=2, ly=2, n_layers=2, include_three_site=True).certify_limit()` -> no-double-occupancy (`d = 3`: `{|0>, |up>, |dn>}`, `n_i <= 1`) `t-J` & multilayer `t-t_perp-J-J_perp` engine with optional full `O(t^2/U)` 3-site correlated hopping (`0-ULP` C++20 combinadic `(D_occ, D_spin)` Lanczos ED reaching `4x4` square & `4x2x2` bilayer `dim = 411,840` in `< 1 s`, real-valued graded-JW `d = 3` FSA-MPO 2-site DMRG with White subspace mixing up to `N = 64`, 4-point Wick-subtracted `d_{x^2-y^2}` vs `s_+-` pairing & 2-hole pair binding, and Eskes-Meinders-Sawatzky `1-x` / `2x` Mott spectral-weight transfer)
- `pu = eq.run_purification_thermodynamics(spec, [4.0, 15.0, 60.0, 200.0], chi_max=24, ancilla_gauge="hauschild_u4")` & `eq.benchmark_purification_gauges(spec, ...)` -> sign-problem-free `d = 2, 3` super-site MPS Purification (`U(1)`-block TEBD & `W^I`+2-site TDVP from `chi = 1` at `beta = 0`, `[H, M_a] != 0`-safe Kubo `chi_{ab}(T)`, continuous Hauschild `U(d^2)` / `U(1)` ancilla gauges & bilateral Choi-conjugate `U (x) U^*` physical frames)
- `mt = eq.run_metts_thermodynamics(spec, [1.5, 6.0, 20.0], chi_max=12, n_samples=24)` & `eq.compare_purification_and_metts(spec, ...)` -> pure-state Minimally Entangled Typical Thermal States (`d` sites, `chi ~ chi_GS` low-T bond compression, exact general-`d` MUB collapse across `d = 2` Pauli, `d = 4` 5-basis two-qubit stabilizer, odd-prime `d + 1` Wootters-Fields, and universal 3-basis Gauss-sum MUBs, `[H, M_a] != 0`-safe CRN Boltzmann-reweighted Kubo `chi_{ab}(T)`, and Block-Jackknife 1-sigma error bars)
- `dyn = eq.run_finite_t_spin_dynamics(spec, [4.0, 15.0, 50.0], chi_cool=24, chi_dyn=32, nmr_isotope="63Cu", hyperfine_T_per_muB=2.5)` (time window and step follow the largest coupling unless given) -> Barthel ancilla-backwards TFD real-time full `3x3` Hermitian PSD `S_{ab}(q, omega; T)` (`sqw_tensor`), `chi''_{ab}(q, omega; T)` (`chi_imag_tensor`), Kramers-Kronig Kubo sum rule, & SI-calibrated tensorial Moriya NMR `1 / T_1(T)` [`s^-1`] (reporting `nmr_inv_t1_diagonal_only_s_inv` and `nmr_off_diagonal_t1_contribution_s_inv`)
- `sec = eq.SectorDecomposition.from_spec(spec)` (auto-dispatching `.from_u1_sz`, `.from_kitaev_flux`, and `.from_fermion_number` across `(N_up, N_dn)`, `U(1)_N`, and `(N_c, 2Sz)` with `||[H, P_q]|| == 0` refusing broken symmetries via `SectorConservationError`); `eq.SectorResolvedThermalSolver(sec).solve([2.0, 10.0, 40.0], probe_operator_b=...)` and `.solve_fermionic_greens([2.0, 10.0, 40.0], orbitals=(0,))` -> `G_{ab}(i*omega_n; T)`, `G_{ab}^R(omega + i*eta; T)`, `A_{ab}(omega; T)`, and `G_{ab}(tau; T)` (`exact_sector_lehmann` vs two-sector `sector_ftlm`)
- `imp_T = eq.solve_finite_t_anderson_impurity([1.0, 5.0, 20.0], U_f_meV=4.0, bath_geometry="star")` & `eq.compare_finite_t_impurity_with_zero_t_lanczos()` -> general star/chain bath finite-T SIAM (`G_f(i*omega_n; T)`, Dyson `Sigma_f(i*omega_n; T)`, `chi_{f,loc}^{Kubo}(T)`, `chi_{imp}(T)`, causality & high-frequency moment audits); `dmft = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, lattice="bethe", n_bath=4)` & `eq.audit_ed_dmft_bath_sensitivity(...)` -> single-band ED-DMFT with multi-start LM bath-fitting audits; `cdmft = eq.run_bilayer_rung_cdmft(U_meV=6.0, t_meV=1.0, t_perp_meV=1.0, J_perp_meV=0.5, n_bath=4, audit_bath_discretization=True)` & `eq.compare_bilayer_cdmft_and_clusters(...)` -> normal-state 2-site Bilayer Rung Cellular DMFT + finite-cluster scaling (refusing intractable `2x2x2 + bath` thermal ED and small-bath broken-symmetry Nambu claims via `SolverRefusalError`)
- `lme = eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep="ground_plus_first_excited", num_sites=10, bonds=[(i,i+1,"b") for i in range(9)], bond_j_tensors_meV={"b": 0.2})` (or `.from_fock_downfolding(...)`) & `lme.solve([4.0, 15.0, 40.0], method="auto", chi_max=24)` -> non-conserved multi-level CEF + exchange lattice (`[H, P_n] != 0`), dual `CEFCutoffAudit`, zero-`chi_VV`-double-counted Schottky `C(T)`, `chi(T)`, full `3x3` `S_{ab}(q, omega; T)`, & NMR `1/T_1(T)`, scaling beyond `d_keep^N = 65,536` via general-`d` MPS `"purification"`, `"metts"`, and `"barthel_tfd"` dynamics
- `em = eq.EffectiveModel.pam_to_kondo_lattice(n_sites=4, J_K_target=1.6)` (or `.multilevel_cef_to_pseudospin(...)` / `.softcore_to_hardcore_boson(...)` / `.fock_cluster_to_spin_exchange(...)`); `cert = em.certify_limit()` -> `StageKind.SUBSPACE_PROJECTION` `LimitCertificate` auditing small-cluster ED residuals, operator pullbacks, and empirical power-law `O(epsilon^p)` convergence; plus `eq.cluster_perturbation_susceptibility(...)` (CPT/RPA inter-cluster magnetic dressing with Stoner `T_N` audit) and `eq.project_residual_perturbation(...)` (2nd-order Schrieffer-Wolff residual projection & dressed observable pullback)
- `nmr = eq.NMRProbe("139La", nu_Q_MHz=5.952, eta=0.05)` / `esr = eq.ESRProbe.from_projected_multiplet(proj)` / `nv = eq.ODMRProbe.diamond_nv_minus(host_nitrogen="14N")` -> unified local-spin magnetic resonance spectra, Redfield `T_1` normal modes, & `moriya_t1_form_factor_rate` / `nv_stray_field_t1_rate`
- `plat = eq.solve_magnetization_plateaus(SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0))` (or `"kagome_2d"`, `"shastry_sutherland_2d"` [Miyahara-Ueda convention: `J` = intradimer diagonal, `J_prime` = interdimer square]), `eq.audit_plateau_commensurability(spec, (1, 3))`, `eq.simulate_plateau_nmr_spectrum(spec, target_m_over_msat=(1, 3), isotope="59Co")`, `eq.scan_field_magnetization(spec, fields_h)`, & `eq.render_frustrated_plateaus_nmr_html()` -> exact single-pass `U(1)_{S^z}` convex-hull `M(H, T)`, OYA commensurability & 1st-order localized-magnon / metamagnetic jump audits (`hc1_within_scanned_window`, `thermodynamic_certification="unscaled_finite_cluster_candidate"`), & superlattice NMR line splitting
- `cmc = eq.run_classical_spin_mc(spec, [0.5, 2.0, 10.0, 40.0], n_therm=400, n_sweeps=1000, n_overrelaxation=3)`, `eq.luttinger_tisza_lower_bound(spec)`, `eq.exact_fisher_1d_classical_chain(temps)`, & `eq.compare_quantum_and_classical_plateaus(J_meV=1.0)` -> color-sublattice-vectorized classical `O(3)` spin Parallel-Tempering spherical Heatbath + Overrelaxation MC across arbitrary `3x3` bond exchange + DM + single-ion anisotropy (with live STM `qmc_parallel_tempering` snapshots, Jackknife errors, `tau_int`, Luttinger-Tisza lower bounds, and `S^2` vs `S(S+1)` / classical equipartition guardrails)
- `lswt = eq.run_experiment(spec, solver="lswt")` / `eq.LinearSpinWaveModel.from_spec(spec)` / `eq.compare_triangular_uud_coplanar_zpe(J_meV=1.0)` -> general non-collinear multi-sublattice Holstein-Primakoff Linear Spin-Wave Theory with classical torque stationarity guardrail (`SolverRefusalError`), Colpa `J`-orthogonal para-unitary Bogoliubov diagonalization, `SU(2)` coherent-state `1 - 1/(2S)` single-ion renormalization, quantum zero-point energy, `1/S` spin-contraction audit, INS `S^{ab}(q, omega)` & `q = 0` ESR/AFMR modes
- `ice = eq.PyrochloreSpinIceModel(lx=2, material_preset="dy2ti2o7").run_cmc()`, `.compute_hhl_pinch_point_map(ice["spin_corr_low_T"])`, & `eq.simulate_spin_ice_17o_nmr(temperatures_K=[0.35, 1.2, 4.5], oxygen_site="both")` -> KAME-style schedule-invariant 3D Pyrochlore Nearest-Neighbor & Ewald Dipolar Spin-Ice Deterministic CMC (`kamestm` 1D causal-wavefront Parallel Tempering + reversible Melko-Barkema `2-in-2-out` short-loop worm updates + discrete-geometric BKL low-T monopole jumps, `TV == 0` bit-for-bit parity across C++20 and pure Python, Ramirez Pauling `(1/2) ln(3/2)` entropy, `[111]` kagome-ice plateau, `[h, h, l]` neutron pinch points, and site-selective `17O` [`I = 5/2`] NMR across both `8a/8b` tetrahedral-center and `48f` `C_{2v}` quadrupolar oxygen sites)
- `th = eq.compare_thermal_hall_mechanisms()` / `eq.compute_magnon_thermal_hall(mod, temps_K)` / `eq.compute_triplon_thermal_hall(temps_K, field_z_tesla=1.4)` / `eq.compute_open_cluster_kubo_thermal_hall(pos, bonds, temps_K)` -> generalized transverse topological thermal Hall suite across 2D Chiral Kitaev Majorana `+-1/2` plateaus, high-field tilted `alpha-RuCl3` `J-K-Gamma-J3` & Kagome+DM (`Lu2V2O7`) symplectic `c_2` magnon Berry curvature, `SrCu2(BO3)2` Shastry-Sutherland `12x12` bond-operator triplon BdG (`C_comp = (+2, 0, -2)`), and open-cluster Lehmann energy-current Kubo + Qin-Niu-Shi `+2 M_E^z / T` Ward-certified diagnostics
- `bec = eq.Quasi2DMagnonBECModel().scan_phase_diagram(temps_K, fields_T)` & `eq.solve_ybcl3_single_ion_cef()` & `eq.exact_honeycomb_cluster_thermodynamics(temps_K, fields_T, l1=3, l2=2)` -> `YbCl3` quasi-2D honeycomb Kramers-doublet magnon BEC-QCP suite (`H_s ~ 5.93 T` for `H || a`, 2D logarithmic T-matrix repulsion renormalization, `J_perp`-stabilized BEC dome `T_c(H)` vs strict-2D Mermin-Wagner `T_c(0) == 0` & 2D BKT crossover, dilute validity window `H >= 0.65 H_s`, Maxwell `(dM/dT)_H == (dS/dH)_T` ridge, & `35Cl` NMR `1/T_1`)
- `sdrg = eq.run_dasgupta_ma_sdrg(240, distribution="power_law", power_law_delta=2.0)` & `ens = eq.run_disordered_spin_ensemble("kagome_2d", disorder_delta=0.75, n_samples=16)` & `dnmr = eq.simulate_disordered_nmr_and_stretched_t1(ens, isotope="1H", hyperfine_T_per_muB=-0.35)` -> 1D Dasgupta-Ma-Fisher Strong-Disorder RG random-singlet state (`ln(Omega_0/Omega) ~ sqrt(r)` IRFP scaling, RG-dimer `chi(T), C(T), S(T)`), quenched-disorder & site-dilution conserved-`U(1)_{Sz}` exact ensembles (`kagome_2d`, `triangular_2d`, `honeycomb_2d`, `1d_chain`, `P_active <= 12`), inhomogeneous NMR Knight-shift broadening (`K_peak(T)` vs exact first-moment `<K>(T)` center-of-gravity trap), and stretched-exponential `1 / T_1^*(T), beta(T)` with Johnston's exact `<T_1> = (T_1^* / beta) Gamma(1/beta)`
- `scn = eq.scan_parameter(spec, "t_perp", [0.5, 1.0, 1.25, 1.5, 2.5], solvers=["ed"])`
- `html = eq.render_experiment_html(scn)` (returning an HTML/SVG string or open `matplotlib` figure from `execute_code` auto-saves it under `.equipoise_mcp/plots/`!)
""",
    "stm_snapshot": """\
# Reading Intermediate States Safely via STM `Snapshot` (`RunSnapshot` CoW Payload)

Every `eq.run_experiment`, `eq.scan_parameter`, and `eq.compare_solvers` call automatically registers a live `RunNode` at `Root()["active"]` (and `Root()["runs"][run_id]`), backed in C++20 by lock-free `kamestm` nodes (`RunTelemetryStmNode`, `CampsFieldStmNode`, `QmcLadderStmNode`).

Pattern:
1. Launch asynchronously:
   `execute_code_async('''scn = eq.scan_parameter(spec, "J_perp", [0.0, 0.3, 0.6, 1.0, 1.5], solvers=["camps"], chi_max=32, n_sweeps=10)''')`
2. Inspect live intermediate state without blocking workers (via `execute_code` or `tree`):
   ```python
   shot = Snapshot(Root()["active"])
   shot.summary()              # compact dict with guardrail='PROVISIONAL_UNCERTIFIED' while running
   shot.provisional            # True until solver finishes and ValidationCertificate is issued
   shot.table()                # compact per-point / per-replica / per-sweep list of dicts
   ```
3. Read-only (`writeable=False`) NumPy arrays on `RunSnapshot` by `shot.kind`:
   - `kind == "parameter_scan"`: `shot.param_name`, `shot.values`, `shot.energies_per_spin` (`NaN` if unseeded), `shot.generations`, `shot.coop_improvements`, `shot.half_cut_entropies`, `shot.max_bond_dims`, `shot.states`, `shot.point(i)`
   - `kind == "qmc_parallel_tempering"`: `shot.temperatures` (as given to the solver), `shot.swept_sweeps`, `shot.total_sweeps`, `shot.thermalization_sweeps`, `shot.swap_accept_rates`, `shot.log_zf`, `shot.gs_hamming`, `shot.running_energy_per_spin` (of the configuration that each replica holds; in pure Python the mean over the sweeps measured so far)
   - `kind == "variational_sweeps"`: `shot.trial`, `shot.n_trials`, `shot.sweep`, `shot.n_sweeps`, `shot.sweep_energies`, `shot.best_energy_per_spin`, `shot.max_bond_dim_used`, `shot.disentangle_moves`
   - `kind == "krylov_ed"`: `shot.stage`, `shot.sector_dim`, `shot.lanczos_iter`, `shot.ritz_energies`, `shot.residual_norm`
   - `kind == "solver_comparison"`: `shot["completed_solvers"]`, `shot["pending_solvers"]`
   - `kind == "finite_temperature"`: `shot.temperatures_K`, `shot.internal_energy_per_site_meV`, `shot.specific_heat_J_per_mol_K`, `shot.entropy_J_per_mol_K`, `shot.chi_iso_emu_per_mol`, `shot.half_cut_entropies`, `shot.max_bond_dims`, `shot.completed_samples`, `shot.total_samples` (populated live by `run_purification_thermodynamics`, `run_metts_thermodynamics`, `run_ftlm_thermodynamics`, and `run_tpq_thermodynamics`, with cooperative `stop_job`)
   - `kind == "finite_temperature_dynamics"`: `shot.temperatures_K`, `shot.times_meV_inv`, `shot.completed_time_steps`, `shot.total_time_steps`, `shot.local_autocorr_re`, `shot.nmr_inv_t1_s_inv`, `shot.half_cut_entropies`, `shot.max_bond_dims` (populated live by `run_finite_t_spin_dynamics`, `run_tpq_dynamical_correlations`, and `run_zero_t_mps_dynamical_structure_factor`, with cooperative `stop_job`)
4. Custom multi-step async loops:
   ```python
   out_rows = []
   for idx, j_val in enumerate(np.linspace(0.0, 1.5, 8)):
       mcp_checkpoint(f"{idx}/8 J_perp={j_val:.2f}")
       r = eq.run_experiment(spec.with_param("J_perp", float(j_val)), solver="ed")
       Root()["scratch"]["latest_j"] = float(j_val)
       out_rows.append((float(j_val), r["observables"]["pair_interlayer_nonlocal_nn_mean"]))
   ```
   Wait for `get_result(job_id)["status"] in ("done", "stopped")` before reading `out_rows` or `scn`; during execution, read `Snapshot(Root()["active"])` or `Snapshot(Root()["scratch"]["latest_j"])`.
""",
    "guardrails": """\
# Equipoise Scientific Integrity & Solver Guardrails

1. Confirm Hamiltonian conventions (`S = sigma/2`, `K > 0` AFM vs `K < 0` FM, field axis, `g`-tensor, cluster geometry/BC) via `analyze_model` before heavy runs.
2. Never bypass `SolverRefusalError` (`eligible == False`):
   - `majorana_qmc` is restricted to static Z2 gauge-flux bilinear Majorana models with `||[H, W_p]||_HS == 0`.
   - `run_sse_thermodynamics` (`sse_qmc`) refuses Hamiltonians without a continuous `U(1)_n` conservation axis or with frustrated off-diagonal XY odd cycles (use `'ftlm'`, `'tpq'`, `'purification'`, or `'metts'`).
   - Qubit `camps` (`d = 2`) refuses `d = 3` `spin1_haldane_chain` and `d = n_max + 1` `bose_hubbard_1d` (use `'mps'` or `'ed'`).
3. Provisional intermediate snapshots (`shot.provisional == True`) do NOT carry a `ValidationCertificate` and must never be reported as converged ground-state or thermodynamic quantities.
4. Superconductivity diagnostics (`hubbard_2d`, `multilayer_hubbard_2d`): always report Wick-subtracted site-disjoint connected pair correlations (`pair_interlayer_nonlocal_nn_mean`, `pair_interband_BA_conn`, `pair_intralayer_parallel_disjoint_mean` vs `pair_intralayer_perp_disjoint_mean`) and use neutral finite-cluster crossover phrasing (no thermodynamic 2D ODLRO claims from P <= 32 clusters).
5. Bose-Hubbard 1D: report `f_cond` as 1D TLL quasi-condensation (Pitaevskii-Stringari, no true 1D T=0 BEC for U > 0), treat `luttinger_K_est` in gapped Mott/CDW regimes solely as an O(1/L) structure-factor estimator, and check `max_cutoff_occupancy_prob <= 0.02`.
""",
}

MODEL_SPEC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "Declarative quantum lattice model specification across all 20 supported model families.",
    "properties": {
        "family": {
            "type": "string",
            "description": (
                "Model family: 'kitaev_honeycomb', 'kitaev_heisenberg', 'jkgamma_j3', 'toric_code_2d', "
                "'heisenberg_xyz_chain', 'hyperhoneycomb_3d', 'triangular_2d', 'kagome_2d', "
                "'shastry_sutherland_2d', 'custom_spin_lattice', 'hubbard_1d', 'hubbard_2d', "
                "'multilayer_hubbard_2d', 'tv_chain_1d', 'custom_fermion_lattice', 'spin1_haldane_chain', "
                "'bose_hubbard_1d', 'anderson_impurity_1d', 'kondo_lattice_1d', or 'periodic_anderson_1d'."
            ),
        },
        "l1": {"type": "integer"},
        "l2": {"type": "integer"},
        "l3": {"type": "integer"},
        "num_spins": {"type": "integer"},
        "n_sites": {"type": "integer"},
        "n_layers": {"type": "integer"},
        "boundary": {"type": "string", "enum": ["cylinder", "torus", "open"]},
        "bc_x": {"type": "string", "enum": ["open", "periodic"]},
        "bc_y": {"type": "string", "enum": ["open", "periodic"]},
        "J": {"type": "number"},
        "K": {"type": "number"},
        "Kx": {"type": "number"},
        "Ky": {"type": "number"},
        "Kz": {"type": "number"},
        "Gamma": {"type": "number"},
        "J3": {"type": "number"},
        "kappa": {"type": "number"},
        "Jx": {"type": "number"},
        "Jy": {"type": "number"},
        "Jz": {"type": "number"},
        "Dm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "Je": {"type": "number"},
        "Jm": {"type": "number"},
        "hx_toric": {"type": "number"},
        "hz_toric": {"type": "number"},
        "h111": {"type": "number"},
        "B_cubic": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "B_cryst": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "g_ab": {"type": "number"},
        "g_c": {"type": "number"},
        "mu_b": {"type": "number"},
        "t": {"type": "number"},
        "t_perp": {"type": "number"},
        "t_prime": {"type": "number"},
        "U": {"type": "number"},
        "V": {"type": "number"},
        "V_prime": {"type": "number"},
        "n_up": {"type": "integer"},
        "n_down": {"type": "integer"},
        "n_elec": {"type": "integer"},
        "beta_bq": {"type": "number"},
        "D_aniso": {"type": "number"},
        "D": {"type": "number"},
        "sz_target": {"type": "integer"},
        "n_max": {"type": "integer"},
        "n_bosons": {"type": "integer"},
        "mu": {"type": "number"},
        "V_hyb": {"type": "number"},
        "eps_f": {"type": "number"},
        "U_bath": {"type": "number"},
        "hz_imp": {"type": "number"},
        "vacancy_sites": {"type": "array", "items": {"type": "integer"}},
        "impurity_site": {"type": "integer"},
        "V_imp": {"type": "number"},
        "J_K": {"type": "number"},
        "J_H": {"type": "number"},
        "U_c": {"type": "number"},
        "t_f": {"type": "number"},
        "two_sz": {"type": "integer"},
        "spectral_eta": {"type": "number"},
        "J_perp": {"type": "number"},
        "V_perp": {"type": "number"},
        "V_intra": {"type": "number"},
        "delta_eps_inner": {"type": "number"},
        "layer_potentials": {"type": "array", "items": {"type": "number"}},
        "hz": {"type": "number"},
        "hx": {"type": "number"},
        "custom_bonds": {"type": "array", "items": {"type": "object"}},
        "custom_hoppings": {"type": "array", "items": {"type": "object"}},
        "site_positions": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "sublattice_labels": {"type": "array", "items": {"type": "integer"}},
    },
}


MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "equipoise_api",
        "description": (
            "Retrieve the Equipoise embedded Python kernel API, all 20 supported quantum lattice "
            "model families, the KAME-style STM `Root()` / `Snapshot()` intermediate-state payload "
            "reference, and scientific guardrail rules. Call this before writing `execute_code` scripts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["all", "overview", "stm_snapshot", "models", "guardrails"],
                    "default": "all",
                }
            },
        },
    },
    {
        "name": "execute_code",
        "description": (
            "Execute Python code synchronously in Equipoise's persistent embedded kernel. "
            "Pre-imported globals: `eq` (`equipoise`), `np`, `SpinModelSpec`, `Root()`, `Snapshot()`, "
            "`Transaction()`, `RunNode`, `sleep(sec)`, `mcp_checkpoint(msg)`. "
            "Put a bare expression on the last line to return results (slice/summarize arrays in Python "
            "to keep output compact). Captures stdout/stderr, open `matplotlib` PNG plots, and returned HTML/SVG reports."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code to execute in the kernel."}},
            "required": ["code"],
        },
    },
    {
        "name": "execute_code_async",
        "description": (
            "Execute long-running Python code (parameter scans, multi-trial CAMPS/DMRG, 56-replica "
            "Majorana QMC, custom multi-step loops) on a background kernel thread while keeping "
            "`execute_code`, `tree`, `get_result`, and `stop_job` immediately responsive. "
            "While running, read live Copy-on-Write intermediate states safely via `tree('active')` "
            "or `execute_code('shot = Snapshot(Root()[\"active\"]); shot.table()')`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Long-running Python code to run asynchronously."}},
            "required": ["code"],
        },
    },
    {
        "name": "get_result",
        "description": (
            "Check the status of an async job started with `execute_code_async`. "
            "Returns compact JSON with `status` ('running', 'done', 'stopped', or 'error'), "
            "`progress` (latest `mcp_checkpoint` string), and `snapshot` (live STM `RunSnapshot` summary)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "stop_job",
        "description": (
            "Request a cooperative stop of an async job (`execute_code_async`). "
            "Sets both the Python `mcp_checkpoint` stop flag and the C++20 `kamestm` / Lanczos / DMRG / QMC "
            "atomic stop flag, terminating cleanly while preserving partial `Snapshot` data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "tree",
        "description": (
            "Non-blocking KAME-style indented STM tree view of `Snapshot(Root())` at `path` "
            "(e.g. '', 'active', 'runs', 'runs/<run_id>', 'jobs', 'scratch'). "
            "Safe to call even while synchronous cells or multi-core C++20 solvers are busy."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": ""},
                "depth": {"type": "integer", "default": 2},
            },
        },
    },
    {
        "name": "lab_status",
        "description": "Check Equipoise laboratory status, C++20 `kamestm`/`kamepoolalloc` telemetry, active STM runs, and kernel/notebook state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "notebook_status",
        "description": (
            "Overview of the bound `.ipynb` Jupyter notebook, kernel busy/idle state, running cell index, "
            "and active async jobs. Always call before `notebook_edit`."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "notebook_read",
        "description": "Read `.ipynb` notebook cells with 0-based indices (and optional trimmed outputs) for `notebook_edit`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": ""},
                "with_outputs": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "notebook_edit",
        "description": (
            "Replace, insert, or delete a `.ipynb` notebook cell on disk (`mode`: 'replace', 'insert', or 'delete'; "
            "`index = -1` appends on 'insert'). Never edit an actively executing cell; always relay `reload_notice` to the user."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": ""},
                "index": {"type": "integer"},
                "source": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["replace", "insert", "delete"], "default": "replace"},
                "cell_type": {"type": "string", "enum": ["code", "markdown"], "default": "code"},
            },
            "required": ["index"],
        },
    },
    {
        "name": "analyze_model",
        "description": (
            "Evaluate exact symbolic symmetries (`||[H, W_p]||_HS`, `[H, S_tot]`, SPT/integrability, time-reversal, "
            "Klein duality), Hamiltonian convention preview, finite-size geometry warnings, and solver eligibility."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"model_spec": MODEL_SPEC_SCHEMA},
            "required": ["model_spec"],
        },
    },
    {
        "name": "estimate_resources",
        "description": "Estimate RAM footprint (MiB), runtime (s), and solver eligibility before running a calculation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_spec": MODEL_SPEC_SCHEMA,
                "solver": {"type": "string", "default": "auto"},
                "chi_max": {"type": "integer", "default": 24},
                "n_sweeps": {"type": "integer", "default": 10},
                "n_temperatures": {"type": "integer", "default": 16},
            },
            "required": ["model_spec"],
        },
    },
]


class EquipoiseMcpDispatcher:
    """In-process KAME-style embedded-kernel, STM & declarative MCP dispatcher."""

    _TOOL_ALLOWED_ARGS: Dict[str, Set[str]] = {
        **{
            str(t["name"]): set((t.get("inputSchema") or {}).get("properties", {}).keys())
            for t in MCP_TOOLS
        },
        "list_models": set(),
        "run_experiment": {
            "model_spec",
            "solver",
            "temperature",
            "temperatures",
            "chi_max",
            "n_sweeps",
            "n_trials",
            "compute_gap",
            "compute_magic",
            "seed",
            "use_cpp",
            "json_out",
            "html_out",
            "_run_node",
        },
        "compare_solvers": {
            "model_spec",
            "solvers",
            "chi_max",
            "n_sweeps",
            "n_trials",
            "compute_gap",
            "compute_magic",
            "seed",
            "use_cpp",
            "json_out",
            "html_out",
            "_run_node",
        },
        "scan_parameter": {
            "model_spec",
            "param_name",
            "values",
            "solvers",
            "chi_max",
            "n_sweeps",
            "n_trials",
            "compute_gap",
            "compute_magic",
            "seed",
            "use_cpp",
            "json_out",
            "html_out",
            "_run_node",
        },
        "start_async_job": {"action", "params"},
        "get_job_status": {"job_id"},
    }
    _TOOL_REQUIRED_ARGS: Dict[str, Set[str]] = {
        **{
            str(t["name"]): set((t.get("inputSchema") or {}).get("required") or ())
            for t in MCP_TOOLS
        },
        "run_experiment": {"model_spec"},
        "compare_solvers": {"model_spec"},
        "scan_parameter": {"model_spec", "param_name", "values"},
        "start_async_job": {"action"},
        "get_job_status": {"job_id"},
    }

    def __init__(
        self,
        *,
        workspace_dir: str | pathlib.Path | None = None,
        notebook_path: str | pathlib.Path | None = None,
        redirect_global_stdio: bool = False,
        enable_zmq_kernel: bool = False,
        zmq_connection_file: str | pathlib.Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.kernel = EmbeddedLabKernel(
            workspace_dir=workspace_dir,
            notebook_path=notebook_path,
            redirect_global_stdio=redirect_global_stdio,
        )
        if enable_zmq_kernel or os.environ.get("EQUIPOISE_ZMQ_KERNEL") == "1":
            self.kernel.try_start_zmq_kernel(connection_file=zmq_connection_file)

    def _resolve_workspace_output_path(self, raw_path: Any) -> pathlib.Path:
        p = pathlib.Path(str(raw_path)).expanduser()
        if not p.is_absolute():
            p = self.kernel.workspace_dir / p
        resolved = p.resolve()
        ws_root = self.kernel.workspace_dir.resolve()
        if not resolved.is_relative_to(ws_root):
            raise ValueError(f"Output path {resolved} is outside workspace directory {ws_root}.")
        return resolved

    def _maybe_write_outputs(self, result: Dict[str, Any], args: Mapping[str, Any]) -> None:
        json_out = args.get("json_out")
        html_out = args.get("html_out")
        saved: Dict[str, str] = {}
        if json_out:
            jp = self._resolve_workspace_output_path(json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            saved["json_out"] = str(jp)
        if html_out and result.get("eligible", True):
            hp = self._resolve_workspace_output_path(html_out)
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(render_experiment_html(result), encoding="utf-8")
            saved["html_out"] = str(hp)
        if saved:
            result["saved_files"] = saved

    def _build_api_payload(self, topic: str) -> Dict[str, Any]:
        t = str(topic or "all").lower()
        valid_topics = ("all", "overview", "stm_snapshot", "models", "guardrails")
        if t not in valid_topics:
            raise ValueError(f"Unknown equipoise_api topic {topic!r}; expected one of {valid_topics}.")
        out: Dict[str, Any] = {"topic": t}
        if t in ("all", "overview"):
            out["overview"] = EQUIPOISE_API_REFERENCE["overview"]
        if t in ("all", "stm_snapshot"):
            out["stm_snapshot"] = EQUIPOISE_API_REFERENCE["stm_snapshot"]
        if t in ("all", "guardrails"):
            out["guardrails"] = EQUIPOISE_API_REFERENCE["guardrails"]
        if t in ("all", "models"):
            out["models"] = list_supported_models()
        return out

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        if name not in self._TOOL_ALLOWED_ARGS:
            raise ValueError(f"Unknown MCP tool {name!r}")
        if arguments is not None and not isinstance(arguments, Mapping):
            raise ValueError(f"MCP tool {name!r} arguments must be a JSON object / mapping.")
        args = dict(arguments or {})
        allowed_keys = self._TOOL_ALLOWED_ARGS[name]
        unknown_keys = sorted(str(k) for k in args.keys() if str(k) not in allowed_keys)
        if unknown_keys:
            raise ValueError(
                f"Unknown argument(s) {unknown_keys} for MCP tool {name!r}; "
                f"allowed arguments: {sorted(k for k in allowed_keys if not k.startswith('_'))}."
            )
        missing_req = sorted(k for k in self._TOOL_REQUIRED_ARGS.get(name, set()) if k not in args)
        if missing_req:
            raise ValueError(f"Missing required argument(s) {missing_req} for MCP tool {name!r}.")

        # --- Primary KAME-style embedded kernel, STM & notebook tools ---
        if name == "equipoise_api":
            return self._build_api_payload(str(args.get("topic", "all")))

        if name == "execute_code":
            return self.kernel.execute_code(str(args["code"]))

        if name == "execute_code_async":
            return self.kernel.execute_code_async(str(args["code"]))

        if name == "get_result":
            return self.kernel.get_result(str(args["job_id"]))

        if name == "stop_job":
            return self.kernel.stop_job(str(args["job_id"]))

        if name == "tree":
            return {
                "path": str(args.get("path", "")),
                "depth": int(args.get("depth", 2)),
                "tree": self.kernel.tree(path=str(args.get("path", "")), depth=int(args.get("depth", 2))),
            }

        if name == "lab_status":
            return self.kernel.lab_status()

        if name == "notebook_status":
            return self.kernel.notebook_status()

        if name == "notebook_read":
            return self.kernel.notebook_read(
                path=str(args.get("path", "")),
                with_outputs=bool(args.get("with_outputs", False)),
            )

        if name == "notebook_edit":
            return self.kernel.notebook_edit(
                path=str(args.get("path", "")),
                index=int(args["index"]),
                source=str(args.get("source", "")),
                mode=str(args.get("mode", "replace")),
                cell_type=str(args.get("cell_type", "code")),
            )

        # --- Pre-flight & backward-compatible declarative tools ---
        if name == "list_models":
            return {"models": list_supported_models()}

        if name == "analyze_model":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            return analyze_model(spec)

        if name == "estimate_resources":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            return estimate_resources(
                spec,
                solver=str(args.get("solver", "auto")),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_temperatures=int(args.get("n_temperatures", 16)),
            )

        if name == "run_experiment":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            r_node: RunNode | None = args.get("_run_node")
            res = run_experiment(
                spec,
                solver=str(args.get("solver", "auto")),
                temperature=float(args.get("temperature", 0.0)),
                temperatures=args.get("temperatures"),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", True)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
                use_cpp=bool(args.get("use_cpp", True)),
                allow_refusal_dict=True,
                run_node=r_node,
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "compare_solvers":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            r_node = args.get("_run_node")
            res = compare_solvers(
                spec,
                solvers=list(args.get("solvers", ["ed", "camps", "mps"])),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", False)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
                use_cpp=bool(args.get("use_cpp", True)),
                run_node=r_node,
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "scan_parameter":
            spec = SpinModelSpec.from_dict(args["model_spec"])
            r_node = args.get("_run_node")
            res = scan_parameter(
                spec,
                str(args["param_name"]),
                [float(x) for x in args["values"]],
                solvers=list(args.get("solvers", ["auto"])),
                chi_max=int(args.get("chi_max", 24)),
                n_sweeps=int(args.get("n_sweeps", 10)),
                n_trials=int(args.get("n_trials", 2)),
                compute_gap=bool(args.get("compute_gap", True)),
                compute_magic=bool(args.get("compute_magic", False)),
                seed=int(args.get("seed", 42)),
                use_cpp=bool(args.get("use_cpp", True)),
                run_node=r_node,
            )
            self._maybe_write_outputs(res, args)
            return res

        if name == "start_async_job":
            action = str(args["action"])
            if action not in ("run_experiment", "compare_solvers", "scan_parameter"):
                raise ValueError(f"Unsupported async action {action!r}")
            sub_params = dict(args.get("params") or {})
            job_id = uuid.uuid4().hex[:12]
            t_start = time.time()
            run_node = RunNode(f"run_{job_id}", action=action)
            sub_params["_run_node"] = run_node
            with self._lock:
                self._jobs[job_id] = {
                    "job_id": job_id,
                    "action": action,
                    "status": "running",
                    "started_at": t_start,
                    "_run_node": run_node,
                }

            def _worker() -> None:
                try:
                    out = self.call_tool(action, sub_params)
                    with self._lock:
                        self._jobs[job_id]["status"] = "completed"
                        self._jobs[job_id]["elapsed_s"] = round(time.time() - t_start, 3)
                        self._jobs[job_id]["result"] = out
                except Exception as exc:  # pragma: no cover - defensive worker capture
                    with self._lock:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["elapsed_s"] = round(time.time() - t_start, 3)
                        self._jobs[job_id]["error"] = str(exc)

            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            return {"job_id": job_id, "status": "running", "action": action, "run_path": f"runs/{run_node.run_id}"}

        if name == "get_job_status":
            job_id = str(args["job_id"])
            with self._lock:
                if job_id not in self._jobs:
                    raise KeyError(f"Unknown job_id {job_id!r}")
                raw_rec = dict(self._jobs[job_id])
            r_node = raw_rec.pop("_run_node", None)
            if raw_rec["status"] == "running":
                raw_rec["elapsed_s"] = round(time.time() - float(raw_rec["started_at"]), 3)
            if isinstance(r_node, RunNode):
                raw_rec["snapshot"] = r_node.take_snapshot().summary()
            return raw_rec

        raise ValueError(f"Unknown MCP tool {name!r}")

    @staticmethod
    def _format_execute_code_mcp_content(payload: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
        content: List[Dict[str, Any]] = []
        text_parts: List[str] = []
        if payload.get("stdout"):
            text_parts.append(str(payload["stdout"]).rstrip("\n"))
        if payload.get("stderr"):
            text_parts.append(f"[stderr]\n{str(payload['stderr']).rstrip()}")
        if payload.get("result") is not None:
            text_parts.append(str(payload["result"]))
        if payload.get("error"):
            text_parts.append(str(payload["error"]).rstrip())
        if text_parts:
            content.append({"type": "text", "text": "\n".join(text_parts)})

        for plot in payload.get("plots") or []:
            mime = plot.get("mimeType", "")
            if mime == "image/png" and plot.get("data"):
                content.append({"type": "image", "data": plot["data"], "mimeType": "image/png"})
                content.append({"type": "text", "text": f"Saved plot: {plot.get('path')}"})
            else:
                content.append(
                    {
                        "type": "text",
                        "text": f"Saved {mime} ({plot.get('bytes', 0)} bytes): {plot.get('path')}",
                    }
                )

        if not content:
            content.append({"type": "text", "text": f"(executed cell [{payload.get('execution_count')}], no output)"})
        return content, not bool(payload.get("ok", True))

    def handle_jsonrpc(self, msg: Mapping[str, Any]) -> Dict[str, Any] | None:
        """Handles a single JSON-RPC 2.0 message; returns `None` for notifications (no `id`)."""
        method = str(msg.get("method", ""))
        msg_id = msg.get("id", None)
        is_notification = "id" not in msg

        if is_notification:
            return None

        if method == "initialize":
            params = msg.get("params") or {}
            client_proto = str(params.get("protocolVersion", "2024-11-05"))
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "equipoise-spin-lab", "version": __version__},
                    "instructions": EQUIPOISE_MCP_INSTRUCTIONS,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            params = msg.get("params") or {}
            t_name = str(params.get("name", ""))
            t_args = params.get("arguments") or {}
            try:
                payload = self.call_tool(t_name, t_args)
                if t_name == "execute_code" and isinstance(payload, Mapping):
                    content_blocks, is_err = self._format_execute_code_mcp_content(payload)
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {"content": content_blocks, "isError": is_err},
                    }
                if t_name == "tree" and isinstance(payload, Mapping) and "tree" in payload:
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {"content": [{"type": "text", "text": str(payload["tree"])}], "isError": False},
                    }
                is_err = bool(isinstance(payload, dict) and payload.get("eligible") is False)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                        "isError": is_err,
                    },
                }
            except Exception as exc:
                err_body = {"error": str(exc), "type": exc.__class__.__name__, "traceback": traceback.format_exc(limit=4)}
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_body, indent=2, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    workspace_dir: str | pathlib.Path | None = None,
    notebook_path: str | pathlib.Path | None = None,
    enable_zmq_kernel: bool = False,
    zmq_connection_file: str | pathlib.Path | None = None,
) -> None:
    """
    Runs the MCP JSON-RPC 2.0 server loop over `stdin`/`stdout`, auto-detecting either:
      - Newline-delimited JSON-RPC 2.0 (`{...}\\n`, standard MCP 2024-11-05 / 2025-03-26 stdio), or
      - `Content-Length: N\\r\\n\\r\\n{...}` header-framed JSON-RPC 2.0.
    """
    using_real_stdio = stdin is None and stdout is None
    inp = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout.buffer
    dispatcher = EquipoiseMcpDispatcher(
        workspace_dir=workspace_dir,
        notebook_path=notebook_path,
        redirect_global_stdio=using_real_stdio,
        enable_zmq_kernel=enable_zmq_kernel,
        zmq_connection_file=zmq_connection_file,
    )
    use_content_length: bool | None = None

    while True:
        line = inp.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        try:
            if stripped.lower().startswith(b"content-length:"):
                use_content_length = True
                length = int(stripped.split(b":", 1)[1].strip())
                while True:
                    hline = inp.readline()
                    if not hline or hline in (b"\r\n", b"\n"):
                        break
                body = inp.read(length)
                if not body:
                    break
                req = json.loads(body.decode("utf-8"))
            else:
                if use_content_length is None:
                    use_content_length = False
                req = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            raw = json.dumps(err_resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                out.write(header + raw)
            else:
                out.write(raw + b"\n")
            out.flush()
            continue

        # Valid JSON that is not a request object (e.g. a number, array, or string) must not terminate the server
        if isinstance(req, dict):
            resp = dispatcher.handle_jsonrpc(req)
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: a JSON object is expected."},
            }
        if resp is not None:
            raw = json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                out.write(header + raw)
            else:
                out.write(raw + b"\n")
            out.flush()


if __name__ == "__main__":
    serve_stdio()
