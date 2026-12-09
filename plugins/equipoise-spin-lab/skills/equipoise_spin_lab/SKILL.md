---
name: equipoise-spin-lab
description: Construct, analyze, solve, cross-validate, and visualize frustrated quantum spin-1/2, correlated 1D/2D/multilayer fermionic, quantum impurity / Kondo lattice / Periodic Anderson heavy-fermion, d = 3 Spin-1 Haldane / AKLT SPT, and d = n_max + 1 1D Bose-Hubbard / Bosonization lattice Hamiltonians (15 model families including Kitaev honeycomb, Kitaev-Heisenberg, J-K-Gamma-J3 with magnetic fields, 2D Toric Code, 1D XYZ+DM chain, 3D hyperhoneycomb, 1D/2D Hubbard, Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg superconductivity, 1D spinless t-V chain, Single-Impurity Anderson / Kondo, 1D Kondo-Heisenberg Lattice, 1D Periodic Anderson, 1D Spin-1 Haldane / AKLT chain, and 1D extended Bose-Hubbard chain) using Equipoise via MCP tools or the standalone equipoise CLI.
---

# Equipoise Agentic Quantum Spin Laboratory

Use `Equipoise` so that **the LLM plans the physics investigation while `Equipoise` deterministically builds the Pauli or generalized `LocalHilbertSpace` (`d >= 2`) Hamiltonian, verifies exact operator symmetries, enforces solver guardrails, executes exact/variational solvers, and issues a machine-checked `ValidationCertificate`**. Never write ad-hoc Hamiltonian or Lanczos/DMRG/QMC scripts from scratch when `Equipoise` covers the model family.

## Dual Execution Modes (MCP Server OR Standalone CLI)

1. **MCP Tools (`equipoise_spin_lab` server — KAME-style Embedded Kernel, STM `Snapshot`, & `.ipynb` Notebook)**:
   - `equipoise_api` — retrieve the embedded Python kernel API, all 15 supported model families, the `Root()` / `Snapshot()` CoW intermediate-state payload reference, and scientific guardrails.
   - `execute_code` — execute Python synchronously in the persistent embedded kernel (`eq`, `np`, `SpinModelSpec`, `Root()`, `Snapshot()`, `Transaction()`, `RunNode`, `sleep(sec)`, `mcp_checkpoint(msg)` pre-imported; last bare expression returned; captures `matplotlib` PNGs and returned HTML/SVG reports).
   - `execute_code_async` / `get_result` / `stop_job` — run long parameter scans, multi-trial CAMPS/DMRG, or 56-replica Majorana QMC on a background kernel thread while keeping `execute_code` and `tree` immediately responsive; `stop_job` halts both Python `mcp_checkpoint()` loops and C++20 `kamestm` / Lanczos / DMRG / QMC workers cooperatively.
   - `tree` / `lab_status` — non-blocking wait-free `Snapshot(Root())` hierarchy & `kamestm`/`kamepoolalloc` status view (`active`, `runs/<id>`, `jobs/<id>`, `scratch`); inspect rich intermediate arrays (`shot.values`, `shot.energies_per_spin`, `shot.generations`, `shot.swept_sweeps`, `shot.temperatures_K`, `shot.internal_energy_per_site_meV`, `shot.chi_iso_emu_per_mol`, `shot.times_meV_inv`, `shot.local_autocorr_re`, `shot.nmr_inv_t1_s_inv`, `shot.table()`) via `shot = Snapshot(Root()["active"])` in `execute_code` across ground-state, QMC, `finite_temperature` (FTLM / Purification / METTS), and `finite_temperature_dynamics` (`run_finite_t_spin_dynamics`) runs (always respecting `shot.provisional == True` before completion).
   - `notebook_status` / `notebook_read` / `notebook_edit` — inspect and edit shared `.ipynb` Jupyter notebooks on disk (`reload_notice` relayed after edits).
   - `analyze_model` / `estimate_resources` — pre-flight exact symbolic commutator & symmetry audit (`||[H, W_p]||_HS`, `[H, S_tot]`, SPT/integrability, Klein duality, geometry warnings, solver eligibility) and RAM/wall-time estimation (declarative `run_experiment`, `compare_solvers`, `scan_parameter`, full `3x3` off-diagonal `run_finite_t_spin_dynamics` [`sqw_tensor`, tensorial Moriya NMR `1/T_1`], conserved-sector thermal/dynamical solvers `SectorDecomposition` / `InterSectorOperator` / `SectorResolvedThermalSolver`, multi-level CEF + exchange lattice solvers `LocalMultipletExpansion` [`method="auto" | "exact_lehmann" | "ftlm" | "purification" | "metts"`] / `single_ion_cef_lehmann_response` / `run_downfolding_pipeline`, and empirical ED-audited `EffectiveModel` / `LimitCertificate` / `cluster_perturbation_susceptibility` / `project_residual_perturbation` also run directly via `eq.*` in the kernel).

2. **Standalone CLI (no server required)**:
   ```bash
   python3 -m equipoise models
   python3 -m equipoise analyze --model jkgamma_j3 --l1 3 --l2 3 --boundary cylinder --J -0.1 --K 1.0 --Gamma 0.2 --h111 0.15
   python3 -m equipoise run --model jkgamma_j3 --l1 3 --l2 3 --J 0.4 --K 0.6 --h111 0.2 --solver auto --html-out report.html
   python3 -m equipoise compare --model kitaev_heisenberg --l1 3 --l2 2 --J 0.2 --K 0.8 --solvers ed,camps,mps --chi 24
   python3 -m equipoise scan --model kitaev_heisenberg --l1 3 --l2 2 --boundary torus --K 1.0 --param J --values 0.0,0.05,0.10,0.15,0.20 --html-out j_scan.html
   python3 -m equipoise scan --model hubbard_1d --sites 6 --boundary open --n-up 2 --n-down 2 --param U --values=-3.0,0.0,3.0 --solvers ed,camps --chi 14 --html-out hubbard_u.html
   python3 -m equipoise scan --model hubbard_2d --l1 4 --l2 2 --boundary open --t 1.0 --t-perp 1.2 --n-up 3 --n-down 3 --param U --values=-3.0,0.0,4.0,8.0 --solvers ed,camps --chi 32 --html-out hubbard_2leg_dwave.html
   python3 -m equipoise compare --model spin1_haldane_chain --sites 10 --boundary open --beta-bq 0.3333333333333333 --solvers aklt_exact,ed,mps,camps --chi 16 --gap
   python3 -m equipoise scan --model spin1_haldane_chain --sites 16 --boundary open --param D --values=-0.8,-0.2,0.0,0.5,1.4,2.0 --solvers mps --chi 36 --no-gap --html-out spin1_d_scan.html
   python3 -m equipoise scan --model bose_hubbard_1d --sites 20 --n-max 1 --boundary torus --param V --values=-1.0,-0.5,0.0,1.0,1.5,2.0,4.0 --solvers ed --no-gap --html-out bosonization_kll.html
   python3 -m equipoise scan --model bose_hubbard_1d --sites 20 --n-max 3 --boundary open --param U --values=0.5,1.5,2.5,3.4,5.0,8.0 --solvers mps --chi 36 --no-gap --html-out bose_sf_mott.html
   python3 -m equipoise scan --model kondo_lattice_1d --sites 6 --boundary open --J-H 0.5 --param J_K --values=0.25,1.25,3.5 --solvers ed --html-out kondo_doniach.html
   python3 -m equipoise scan --model multilayer_hubbard_2d --l1 3 --l2 2 --layers 2 --t 1.0 --t-perp 0.5 --U 8.0 --n-up 4 --n-down 4 --param J_perp --values=0.0,0.3,0.6,1.0,1.5 --solvers ed --html-out bilayer_spm.html
   ```

## Standard 4-Stage Scientific Workflow

1. **Hamiltonian Preview, Ambiguity Check & Symmetry Audit First (`analyze_model`)**:
   - Always call `analyze_model` first and **explicitly show `hamiltonian_preview` (operator formula, `S = sigma/2` vs `sigma` convention, `K > 0` AFM vs `K < 0` FM sign, field axis, `g`-tensor, cluster size, and boundary condition)** to the user.
   - Inspect `assumption_checklist`: if the user's natural-language prompt left critical physics conventions ambiguous (e.g. saying "apply a magnetic field to the AF Kitaev model" without specifying field direction `[111]` vs `a`/`b`, `g`-tensor anisotropy, boundary conditions, or lattice size), **ask the user to confirm before launching long calculations** (or state the exact defaults clearly upfront for quick exploratory runs).
   - Inspect `plaquette_flux_conserved`, `max_flux_commutator_hs_norm`, `klein_duality`, `geometry_warnings`, and `solver_eligibility` before picking a solver or cluster geometry.
   - Avoid a periodic length of 2 (`l1` or `l2`) when testing the zero-flux (`<W_p> = +1`) Kitaev ground state unless specifically studying topological $\pi$-flux handle degeneracy; prefer cylinders with periodic `l2 >= 3` such as `3x3` (`P = 18`) or `4x3` / `4x4` (`P = 24, 32` via `camps`). Small tori (`P <= 18`, including `3x3`) have ground states that are degenerate across flux sectors or outside the zero-flux sector, so check `gap` / `ground_state_degenerate` in the certificate before quoting `<W_p>`, entanglement, or order parameters from a single ED state.
   - For `majorana_qmc`, read `statistical_error.sampling_warnings`: a single-flip acceptance below 1% at the lowest temperature means the chain may be trapped in its initial flux sector, which the Jackknife errors do not reveal.
2. **Resource Check (`estimate_resources`)**:
   - Check estimated wall time; if `estimated_wall_time_s > 10` or scanning multiple points, launch via `execute_code_async` and monitor live intermediate CoW payloads via `tree("active")` / `get_result(job_id)` / `execute_code("shot = Snapshot(Root()['active']); shot.table()")` (never quoting `shot.provisional == True` intermediate numbers as certified results).
3. **Execute & Cross-Validate (`eq.run_experiment` / `eq.compare_solvers` / `eq.scan_parameter` via `execute_code` / `execute_code_async`)**:
   - Invoke `eq.run_experiment`, `eq.compare_solvers`, and `eq.scan_parameter` inside `execute_code` (quick runs) or `execute_code_async` (scans / multi-sweep runs) rather than writing ad-hoc many-body solver scripts from scratch; `execute_code` is the orchestration, `Snapshot` inspection, and plotting layer over Equipoise's verified solvers.
   - When `P <= 18`, cross-check `camps` against exact `ed` via `eq.compare_solvers` before scaling `camps` to `P = 24..36`.
   - Export `html_out` (or return `eq.render_*_html(...)` / `matplotlib` figures in `execute_code`) whenever the user asks for plots, phase scans, or educational visual demonstrations.
   - For finite-temperature CEF + exchange materials (`eq.run_downfolding_pipeline`), **never conflate non-conserved CEF multiplets (`[H_CEF + H_exchange, P_n] != 0`) with conserved symmetry sectors (`||[H, P_q]|| == 0`)**: use `SectorDecomposition` / `SectorResolvedThermalSolver` (`exact_sector_lehmann` with `is_exact=True` vs stochastic two-sector `sector_ftlm` with `is_exact=False` + Jackknife/Krylov audits) strictly for conserved symmetries (`U(1)` `S^z`, Kitaev `Z_2` flux), and use `LocalMultipletExpansion` (`family="multilevel_cef"`, scaling past `d_keep^N = 65,536` via `method="purification" | "metts" | "auto"` + full `3x3` off-diagonal `sqw_tensor` / tensorial Moriya NMR `1/T_1`) whenever `audit_cef_projection_cutoff` flags thermal occupancy (`Delta_CEF / k_B T`) or exchange mixing (`||H_exchange|| / Delta_CEF`), adding back only `chi_unkept_residual_vv` (`m < d_keep <-> n >= d_keep`) to avoid `chi_VV` double-counting. When invoking asymptotic effective models or perturbative residual couplings (`EffectiveModel`, `cluster_perturbation_susceptibility`, `project_residual_perturbation`), always inspect the empirical ED `LimitCertificate` verdict (`certified_within_tol` vs `asymptotic_converging_but_large_finite_residual` vs `breakdown_refused`).
4. **Phase-3 Scientific Audit Report**:
   - Separate your report into three explicit sections:
     1. **Exact Operator & Numerical Results** (`S = sigma/2` convention, `E/P`, `<W_p>`, `||[H, W_p]||_HS`, Bragg order `m_AFM`, excitation gap `Delta`).
     2. **Numerical Convergence & Validation Certificate** (`|E_CAMPS - E_ED|/P`, variance `sigma_H^2 / P^2`, QMC statistical `stderr`).
     3. **Finite-Size & Boundary Caveats** (`geometry_warnings` such as zigzag open-edge Curie modes or odd-circumference frustration of 4-sublattice Zigzag/Stripy order).
