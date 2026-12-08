#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
fermionic_hubbard_camps_demo.py — 1D Hubbard & Spinless t-V Fermionic CAMPS Showcase

Demonstrates Equipoise's correlated-electron & superconducting pairing diagnostics:
  1. 12-Coset Grassmann-Even (Z_2^F) Fermionic CAMPS vs 4-Coset U(1)_N CAMPS vs Standard DMRG/MPS
     on the 1D spinless t-V model (following Yosprakob, Tu, Okubo, Okunishi & Kim, arXiv:2510.04164).
  2. Doped 1D Spinful Hubbard Superconducting Pair Correlations across U in {-3.0, 0.0, +4.0}:
     - U = 0.0 : Exact Wick cancellation of free-electron hopping (P_s^{conn}(r) === 0 vs raw P_s(r) != 0).
     - U = -3.0: Attractive Cooper-pair enhancement (P_s^{conn}(r) > 0, ED vs Fermionic CAMPS cross-check).
     - U = +4.0: Repulsive Mott/SDW suppression of on-site s-wave pairing (P_s^{conn}(r) < 0).
  3. Beyond Unprojected Qubit ED + Solver Guardrails:
     - L = 10 spinful Hubbard (P = 20 spin-orbitals, 2^20 Fock space) solved via canonical (N_up, N_down)
       sector Lanczos ED and cross-checked against 12-coset Fermionic CAMPS, plus deterministic refusal of
       sign-problematic QMC and standalone zero-CDN interactive HTML report generation.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "cpp") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cpp"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from equipoise.camps import (  # noqa: E402
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
)
from equipoise.lab import (  # noqa: E402
    HAS_CPP,
    QuantumLatticeModelSpec,
    SolverRefusalError,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Equipoise 1D Hubbard & t-V Fermionic CAMPS Demo")
    parser.add_argument("--quick", action="store_true", help="Fast sub-4s benchmark sizes for CI / quick smoke runs")
    parser.add_argument("--no-cpp", action="store_true", help="Force pure-Python + NumPy execution")
    parser.add_argument(
        "--html-out",
        type=str,
        default="/tmp/equipoise_fermionic_camps_demo.html",
        help="Path to write standalone zero-CDN interactive HTML report",
    )
    args = parser.parse_args()
    use_cpp = (not args.no_cpp) and HAS_CPP

    print("=" * 98)
    print("EQUIPOISE — FERMIONIC CAMPS (Z_2^F 12-COSET) & SUPERCONDUCTING PAIRING DIAGNOSTICS")
    print("=" * 98)
    print(
        f"Loaded Z_2^F parity-even 2-mode Clifford cosets: {len(CL2_PARITY_EVEN_FERMION_COSETS)} "
        f"(vs {len(CL2_U1_NUMBER_CONSERVING_COSETS)} U(1)_N number-conserving cosets) | "
        f"Backend: {'C++20 Eigen + kamestm' if use_cpp else 'Pure Python + NumPy'}"
    )

    # ------------------------------------------------------------------
    # Scenario 1: 1D Spinless t-V Model (arXiv:2510.04164 benchmark)
    # ------------------------------------------------------------------
    l_tv = 8 if args.quick else 10
    n_tv = l_tv // 2
    chi_tv = 6 if args.quick else 8
    sweeps_tv = 8 if args.quick else 10
    tv_spec = QuantumLatticeModelSpec(
        family="tv_chain_1d",
        n_sites=l_tv,
        boundary="open",
        t=1.0,
        V=2.0,
        n_elec=n_tv,
    )
    print(f"\n[1] 1D Spinless t-V Chain (L = {l_tv}, N = {n_tv}, V/t = +2.0, open BC, chi = {chi_tv})")
    cmp_tv = compare_solvers(
        tv_spec,
        solvers=["fermionic_ed", "fermionic_camps", "fermionic_camps_u1", "fermionic_mps"],
        chi_max=chi_tv,
        n_sweeps=sweeps_tv,
        n_trials=2,
        use_cpp=use_cpp,
    )
    for sk, sv in cmp_tv["comparison"]["per_solver"].items():
        err_s = f"{sv['abs_energy_error_per_spin']:.2e}" if sv["abs_energy_error_per_spin"] is not None else "exact"
        print(
            f"    - {sk:18s}: E/L = {sv['energy_per_site']:+.8f} | |dE|/P = {err_s:>8s} | "
            f"S_EE = {sv['half_cut_entropy']:.4f} | <(-1)^N> = {sv['fermion_parity']:+.6f} | t = {sv['elapsed_s']:.3f}s"
        )
    if "camps_entanglement_reduction_pct" in cmp_tv["comparison"]:
        print(f"    -> 12-coset Fermionic CAMPS vs MPS S_EE reduction: {cmp_tv['comparison']['camps_entanglement_reduction_pct']}%")

    # ------------------------------------------------------------------
    # Scenario 2: Doped 1D Spinful Hubbard Pair Correlations across U
    # ------------------------------------------------------------------
    l_hub = 6
    chi_hub = 14 if args.quick else 16
    sweeps_hub = 8 if args.quick else 10
    hub_base = QuantumLatticeModelSpec(
        family="hubbard_1d",
        n_sites=l_hub,
        boundary="open",
        t=1.0,
        U=0.0,
        n_up=2,
        n_down=2,
    )
    print(f"\n[2] Doped 1D Spinful Hubbard Pairing Scan (L = {l_hub}, N = (2 up, 2 down), delta = 1/3, open BC)")
    u_vals = [-3.0, 0.0, 4.0]
    scan_u = scan_parameter(
        hub_base,
        "U",
        u_vals,
        solvers=["fermionic_ed", "fermionic_camps"],
        chi_max=chi_hub,
        n_sweeps=sweeps_hub,
        n_trials=2,
        use_cpp=use_cpp,
    )
    print(
        f"    {'U/t':>5s} | {'E_ED / L':>11s} | {'E_FCAMPS / L':>12s} | "
        f"{'P_s^raw(1)_ED':>13s} | {'Sigma P_conn (ED)':>17s} | {'Sigma P_conn (CAMPS)':>20s} | Dominant Channel"
    )
    print("    " + "-" * 110)
    for pt in scan_u["points"]:
        uv = pt["param_value"]
        ob_ed = pt["runs"]["fermionic_ed"]["observables"]
        ob_fc = pt["runs"]["fermionic_camps"]["observables"]
        print(
            f"    {uv:+5.1f} | {ob_ed['energy_per_site']:+11.7f} | {ob_fc['energy_per_site']:+12.7f} | "
            f"{ob_ed['pair_swave_raw'][1]:+13.6f} | {ob_ed['pair_swave_conn_nonlocal_sum']:+17.6f} | "
            f"{ob_fc['pair_swave_conn_nonlocal_sum']:+20.6f} | {ob_ed['dominant_pairing_candidate']}"
        )

    # ------------------------------------------------------------------
    # Scenario 3: Guardrails + Attractive Hubbard HTML Report Export
    # ------------------------------------------------------------------
    print("\n[3] Deterministic Guardrails & Interactive Pair-Correlation HTML Report")
    attr_hub = hub_base.with_param("U", -3.0)
    try:
        run_experiment(attr_hub, solver="qmc", temperature=0.1, use_cpp=use_cpp)
    except SolverRefusalError as exc:
        print(f"    * QMC Request on Doped 1D Hubbard -> REFUSED: {exc.structured['reason']}")

    if not args.quick:
        big_hub = QuantumLatticeModelSpec(
            family="hubbard_1d", n_sites=10, boundary="open", t=1.0, U=-2.5, n_up=3, n_down=3
        )
        r_ed10 = run_experiment(big_hub, solver="fermionic_ed", compute_gap=False, use_cpp=use_cpp)
        r_fc10 = run_experiment(big_hub, solver="fermionic_camps", chi_max=16, n_sweeps=8, n_trials=2, use_cpp=use_cpp)
        print(
            f"    * Beyond 2^18 Qubit ED (L = 10, P = 20 spin-orbitals, sector dim = {r_ed10['observables']['sector_dimension']}): "
            f"E_ED/L = {r_ed10['observables']['energy_per_site']:+.6f} ({r_ed10['observables']['elapsed_s']:.3f}s) vs "
            f"E_FCAMPS/L = {r_fc10['observables']['energy_per_site']:+.6f} ({r_fc10['observables']['elapsed_s']:.3f}s)"
        )

    cmp_attr = compare_solvers(
        attr_hub,
        solvers=["fermionic_ed", "fermionic_camps", "fermionic_mps"],
        chi_max=chi_hub,
        n_sweeps=sweeps_hub,
        n_trials=2,
        use_cpp=use_cpp,
    )
    out_path = pathlib.Path(args.html_out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_experiment_html(cmp_attr), encoding="utf-8")
    print(f"    * Saved standalone zero-CDN HTML report (with Connected Pair P_conn(r) tabs): {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
