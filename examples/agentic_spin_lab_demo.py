#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
agentic_spin_lab_demo.py — Seminar Showcase: "Agentic Quantum Spin Laboratory"
("Accelerating Condensed Matter Research with Agentic AI and Beyond")

Demonstrates three end-to-end capabilities using Equipoise's unified SpinModel + Guardrail API
(identical to what both the standalone `python3 -m equipoise ...` CLI and the `equipoise mcp`
JSON-RPC 2.0 server execute):

  1. Educational Experiment:
     "Why does adding Heisenberg exchange J break Kitaev's exact free-Majorana solution?"
     -> Symbolic [H, W_p] commutator norm ||[H, W_p]||_HS vs numerical <W_p>, E/P, and gap Delta.

  2. Algebraic Solver Guardrails:
     -> Hard refusal when requesting QMC on a frustrated J-K-Gamma-J3 + [111]-field model
        (fermionic sign problem, ||[H, W_p]||_HS > 0) or ED at P = 30 (16 GiB/vector RAM wall).

  3. Research Cross-Validation & Interactive HTML Export:
     -> AFM J-K-Gamma-J3 honeycomb cluster in a [111] magnetic field: head-to-head ED vs CAMPS
        vs standard MPS comparison with deterministic ValidationCertificate (sigma_H^2 / P^2,
        entanglement reduction S_EE, and finite-size boundary caveats).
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

from equipoise.lab import (  # noqa: E402
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Equipoise Agentic Quantum Spin Laboratory Showcase")
    parser.add_argument("--quick", action="store_true", help="Use P=12 (2x3) clusters for sub-3s CI/demo execution")
    parser.add_argument(
        "--html-out",
        type=str,
        default="/tmp/equipoise_spin_lab_demo.html",
        help="Path to write standalone zero-CDN interactive HTML report",
    )
    args = parser.parse_args()

    l1_torus = 2 if args.quick else 3
    l2_torus = 3  # l2 = 3 avoids the l2 = 2 topological pi-flux handle degeneracy!
    chi = 16 if args.quick else 28
    sweeps = 6 if args.quick else 10

    print("=" * 88)
    print("EQUIPOISE — AGENTIC QUANTUM SPIN LABORATORY DEMO")
    print("=" * 88)

    # ------------------------------------------------------------------
    # Scenario 1: Educational — Kitaev + Heisenberg perturbation J
    # ------------------------------------------------------------------
    print(f"\n[1] Educational Experiment: Kitaev + Heisenberg Perturbation ({l1_torus}x{l2_torus} Cylinder, P = {2 * l1_torus * l2_torus})")
    print("    Question: Why does Heisenberg J destroy Kitaev's exact Z_2 gauge-flux solution?")
    base_kitaev = SpinModelSpec(
        family="kitaev_heisenberg",
        l1=l1_torus,
        l2=l2_torus,
        boundary="cylinder",
        J=0.0,
        K=1.0,
    )
    j_values = [0.0, 0.05, 0.10, 0.20] if args.quick else [0.0, 0.04, 0.08, 0.12, 0.18, 0.25]
    scan_res = scan_parameter(
        base_kitaev,
        "J",
        j_values,
        solvers=["ed"],
        compute_gap=True,
    )
    print(f"    {'J':>6s} | {'||[H, W_p]||_HS':>15s} | {'Mean <W_p>':>11s} | {'E_0 / P':>12s} | {'Gap Delta':>10s} | Free-Majorana Check")
    print("    " + "-" * 78)
    for pt in scan_res["points"]:
        jv = pt["param_value"]
        ed_run = pt["runs"]["ed"]
        ob = ed_run["observables"]
        xc = ed_run["certificate"]["cross_checks"]
        maj_chk = (
            f"|dE|_Maj = {xc['abs_diff_vs_free_majorana_per_spin']:.1e}"
            if "abs_diff_vs_free_majorana_per_spin" in xc
            else "4-fermion + dynamic visons"
        )
        print(
            f"    {jv:6.3f} | {pt['max_flux_commutator_hs_norm']:15.6f} | "
            f"{ob['mean_flux']:+11.6f} | {ob['energy_per_spin']:+12.7f} | "
            f"{ob['gap']:10.6f} | {maj_chk}"
        )

    # ------------------------------------------------------------------
    # Scenario 2: Hard Algebraic & Resource Guardrails
    # ------------------------------------------------------------------
    print("\n[2] Deterministic Solver Guardrails (Preventing Invalid LLM Solver Choices)")

    frustrated_spec = SpinModelSpec(
        family="jkgamma_j3",
        l1=l1_torus,
        l2=3,
        bc_x="open",
        bc_y="periodic",
        J=0.35,
        K=0.65,
        Gamma=0.12,
        J3=0.05,
        h111=0.20,
    )
    try:
        run_experiment(frustrated_spec, solver="qmc", temperature=0.1)
    except SolverRefusalError as exc:
        print(f"    * QMC Request on J-K-Gamma-J3 + h_[111] -> REFUSED:")
        print(f"      Reason      : {exc.structured['reason']}")
        print(f"      Alternatives: {exc.structured['recommended_alternatives']}")

    large_spec = SpinModelSpec(
        family="jkgamma_j3",
        l1=5,
        l2=3,
        bc_x="open",
        bc_y="periodic",
        J=0.35,
        K=0.65,
        Gamma=0.12,
        h111=0.20,
    )
    try:
        run_experiment(large_spec, solver="ed")
    except SolverRefusalError as exc:
        print(f"    * ED Request on 5x3 Cylinder (P = {large_spec.P}) -> REFUSED:")
        print(f"      Reason      : {exc.structured['reason']}")
        print(f"      Alternatives: {exc.structured['recommended_alternatives']}")

    # ------------------------------------------------------------------
    # Scenario 3: Research Head-to-Head (ED vs CAMPS vs MPS) + Audit
    # ------------------------------------------------------------------
    print(f"\n[3] Research Cross-Validation: AFM J-K-Gamma-J3 + [111] Field ({l1_torus}x3 Cylinder, P = {frustrated_spec.P})")
    ana = analyze_model(frustrated_spec)
    cmp_res = compare_solvers(
        frustrated_spec,
        solvers=["ed", "camps", "mps"],
        chi_max=chi,
        n_sweeps=sweeps,
        n_trials=2,
        compute_gap=True,
    )
    for sk, sv in cmp_res["comparison"]["per_solver"].items():
        ob = cmp_res["runs"][sk]["observables"]
        err_s = f"{sv['abs_energy_error_per_spin']:.2e}" if sv["abs_energy_error_per_spin"] is not None else "0 (exact)"
        var_s = f"{sv['energy_variance']:.2e}" if sv["energy_variance"] is not None else "0"
        print(
            f"    - {sk:6s} | E/P = {sv['energy_per_spin']:+.8f} | |dE|/P = {err_s:>9s} | "
            f"Var = {var_s:>8s} | S_EE = {sv['half_cut_entropy']:.4f} | "
            f"m_Neel = {ob['m_neel_bragg']:.4f} | <W_p> = {ob['mean_flux']:+.4f}"
        )
    if "camps_entanglement_reduction_pct" in cmp_res["comparison"]:
        print(f"    Clifford Entanglement Reduction (CAMPS vs MPS): {cmp_res['comparison']['camps_entanglement_reduction_pct']}%")
    for w in ana["geometry_warnings"]:
        print(f"    [Finite-Size Caveat] {w}")

    html_path = pathlib.Path(args.html_out).expanduser().resolve()
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_experiment_html(scan_res), encoding="utf-8")
    print(f"\n    Exported standalone zero-CDN interactive HTML report -> {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
