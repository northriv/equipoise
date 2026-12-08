---
name: equipoise-spin-lab
description: Construct, analyze, solve, cross-validate, and visualize frustrated quantum spin-1/2, correlated 1D/2D/multilayer fermionic, quantum impurity / Kondo lattice / Periodic Anderson heavy-fermion, d = 3 Spin-1 Haldane / AKLT SPT, and d = n_max + 1 1D Bose-Hubbard / Bosonization lattice Hamiltonians (15 model families including Kitaev honeycomb, Kitaev-Heisenberg, J-K-Gamma-J3 with magnetic fields, 2D Toric Code, 1D XYZ+DM chain, 3D hyperhoneycomb, 1D/2D Hubbard, Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg superconductivity, 1D spinless t-V chain, Single-Impurity Anderson / Kondo, 1D Kondo-Heisenberg Lattice, 1D Periodic Anderson, 1D Spin-1 Haldane / AKLT chain, and 1D extended Bose-Hubbard chain) using Equipoise via MCP tools or the standalone equipoise CLI.
---

# Equipoise Agentic Quantum Spin Laboratory

Use `Equipoise` so that **the LLM plans the physics investigation while `Equipoise` deterministically builds the Pauli or generalized `LocalHilbertSpace` (`d >= 2`) Hamiltonian, verifies exact operator symmetries, enforces solver guardrails, executes exact/variational solvers, and issues a machine-checked `ValidationCertificate`**. Never write ad-hoc Hamiltonian or Lanczos/DMRG/QMC scripts from scratch when `Equipoise` covers the model family.

## Dual Execution Modes (MCP Server OR Standalone CLI)

1. **MCP Tools (`equipoise_spin_lab` server)**:
   - `list_models` — list all 15 supported model families (`d = 2` spin-1/2, correlated 1D/2D & multilayer Hubbard fermions, Anderson impurity, Kondo–Heisenberg lattice & Periodic Anderson heavy fermions, `d = 3` Spin-1 Haldane / AKLT, and `d = n_max + 1` 1D Bose–Hubbard / Bosonization), operator conventions, and native solver domains.
   - `analyze_model` — evaluate exact symbolic Pauli commutators (`||[H, W_p]||_HS`, `[H, S_tot]`, time-reversal `Theta`, Kramers doublets, 4-sublattice Klein duals), Spin-1 SPT symmetries (`Z_2 x Z_2` dihedral $\pi$ rotations, AKLT integrability), or Bosonic $U(1)_N$ / analytical Bethe-ansatz & Bogoliubov bosonization diagnostics, finite-size geometry warnings, and solver eligibility in polynomial time.
   - `estimate_resources` — estimate RAM (MiB) and runtime (s) before launching a calculation.
   - `run_experiment` — run `'auto'`, `'ed'` (`'fermionic_ed'` / `'spin1_ed'` / `'bose_ed'`), `'camps'` (`'fermionic_camps'` / `'cagmps'` / `'fermionic_camps_u1'`), `'mps'` (`'fermionic_mps'` / `'spin1_mps'` / `'bose_mps'`), `'aklt_exact'`, `'free_majorana'`, `'majorana_qmc'`, or `'stabilizer'` with a deterministic `ValidationCertificate` and optional `json_out` / `html_out`.
   - `compare_solvers` — compare `['ed', 'camps', 'mps']`, `['fermionic_ed', 'fermionic_camps', 'fermionic_mps']`, `['aklt_exact', 'spin1_ed', 'spin1_mps', 'camps']`, or `['bose_ed', 'bose_mps', 'camps']` head-to-head on the identical `SpinModelSpec` / `QuantumLatticeModelSpec`.
   - `scan_parameter` — sweep a 1D parameter (`J`, `K`, `Gamma`, `J3`, `h111`, `Bx`, `Ba`, `Bc_star`, `U`, `V`, `t_prime`, `D`, `beta_bq`, `mu`, etc.) while tracking symbolic `||[H, W_p]||_HS`, connected pair susceptibility, nonlocal string order $O_{\mathrm{str}}^z$, or Penrose–Onsager quasi-condensate fraction $f_{\mathrm{cond}}$ and Tomonaga–Luttinger $K_{\mathrm{LL}}$ alongside observables and exporting a standalone zero-CDN interactive HTML explorer (`html_out`).
   - `start_async_job` / `get_job_status` — background execution for multi-point or larger-cluster runs.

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
   - Check estimated wall time; if `estimated_wall_time_s > 15`, prefer `start_async_job` + `get_job_status` (or CLI `--json-out` / `--html-out`).
3. **Execute & Cross-Validate (`run_experiment` / `compare_solvers` / `scan_parameter`)**:
   - When `P <= 18`, cross-check `camps` against exact `ed` via `compare_solvers` before scaling `camps` to `P = 24..36`.
   - Export `html_out` whenever the user asks for plots, phase scans, or educational visual demonstrations.
4. **Phase-3 Scientific Audit Report**:
   - Separate your report into three explicit sections:
     1. **Exact Operator & Numerical Results** (`S = sigma/2` convention, `E/P`, `<W_p>`, `||[H, W_p]||_HS`, Bragg order `m_AFM`, excitation gap `Delta`).
     2. **Numerical Convergence & Validation Certificate** (`|E_CAMPS - E_ED|/P`, variance `sigma_H^2 / P^2`, QMC statistical `stderr`).
     3. **Finite-Size & Boundary Caveats** (`geometry_warnings` such as zigzag open-edge Curie modes or odd-circumference frustration of 4-sublattice Zigzag/Stripy order).
