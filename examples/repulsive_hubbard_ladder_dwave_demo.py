#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
repulsive_hubbard_ladder_dwave_demo.py — Short-Range d-Wave-Like Rung-Singlet Sign-Structure
Diagnostics in the Purely Repulsive 2-Leg Hubbard Ladder (Sector ED + 12-Coset Fermionic CAMPS).

Demonstrates Equipoise's 2D correlated-electron pairing-symmetry diagnostics
(`family="hubbard_2d"`), benchmarking short-range d_{x^2 - y^2}-like rung-singlet vs
rung-leg cross-orientation pair correlations on doped 2-leg repulsive Hubbard ladders
[Noack, White & Scalapino, Phys. Rev. Lett. 73, 882 (1994), doi:10.1103/PhysRevLett.73.882,
arXiv:cond-mat/9401013] and cross-validating 12-coset Grassmann-even (Z_2^F) Fermionic CAMPS
[Yosprakob et al., arXiv:2510.04164]:

  1. Interaction Regime Contrast on a 4 x 2 Doped Ladder (N = (3 up, 3 down), delta = 25%,
     t = 1.0, t_perp = 1.2) across U in {-3.0, 0.0, +4.0, +8.0}:
       - U = -3.0 (Attractive) : Conventional on-site s-wave pairing (Sigma P_s^conn > 0).
       - U =  0.0 (Free Fermi) : Exact Wick cancellation across all channels (P^conn === 0).
       - U = +4.0, +8.0 (Purely Repulsive): Short-range d-wave-like sign reversal with
         positive nonlocal rung-rung correlations (Sigma_{r>=1} P_rung^conn(r) > 0),
         negative rung-leg cross correlations (Sigma_{r>=1} P_{rung-leg}^conn(r) < 0),
         enhanced antiferromagnetic rung spin correlations relative to U = 0, and
         suppressed on-site s-wave pairing (Sigma P_s^conn < 0).
  2. Distance-Resolved Pairing Profile & 6 x 2 Optimal-Doping Ladder (P = 24 spin-orbitals in
     a 2^24 = 16,777,216 Fock space, N = (5 up, 5 down), delta = 1/6, sector dim = 627,264).
  3. Deterministic Guardrails & Zero-CDN Interactive HTML Report Generation.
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

from equipoise.camps import CL2_PARITY_EVEN_FERMION_COSETS  # noqa: E402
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
    parser = argparse.ArgumentParser(description="Equipoise 2-Leg Repulsive Hubbard d-Wave Superconductivity Demo")
    parser.add_argument("--quick", action="store_true", help="Fast sub-5s benchmark sizes for CI / smoke verification")
    parser.add_argument("--no-cpp", action="store_true", help="Force pure-Python + NumPy execution")
    parser.add_argument(
        "--html-out",
        type=str,
        default="/tmp/equipoise_repulsive_hubbard_dwave_demo.html",
        help="Path to write standalone zero-CDN interactive HTML report",
    )
    args = parser.parse_args()
    use_cpp = (not args.no_cpp) and HAS_CPP

    print("=" * 106)
    print("EQUIPOISE — 2-LEG REPULSIVE HUBBARD LADDER: SHORT-RANGE d-WAVE-LIKE SIGN STRUCTURE & 12-COSET FERMIONIC CAMPS")
    print("=" * 106)
    print(
        f"Z_2^F parity-even 2-mode Clifford cosets: {len(CL2_PARITY_EVEN_FERMION_COSETS)} | "
        f"Backend: {'C++20 Eigen + kamestm' if use_cpp else 'Pure Python + NumPy'}"
    )

    # ------------------------------------------------------------------
    # Scenario 1: 4 x 2 Doped Ladder Scan across U = [-3.0, 0.0, +4.0, +8.0]
    # ------------------------------------------------------------------
    chi_42 = 24 if args.quick else 32
    sweeps_42 = 8 if args.quick else 10
    ladder_42 = QuantumLatticeModelSpec(
        family="hubbard_2d",
        l1=4,
        l2=2,
        boundary="open",
        t=1.0,
        t_perp=1.2,
        U=4.0,
        n_up=3,
        n_down=3,
    )
    print(
        f"\n[1] 4 x 2 Doped 2-Leg Hubbard Ladder (P = 16 modes, N = (3 up, 3 down), delta = 25%, t = 1.0, t_perp = 1.2)"
    )
    u_vals = [-3.0, 0.0, 4.0, 8.0]
    scan_u = scan_parameter(
        ladder_42,
        "U",
        u_vals,
        solvers=["fermionic_ed", "fermionic_camps"],
        chi_max=chi_42,
        n_sweeps=sweeps_42,
        n_trials=2,
        use_cpp=use_cpp,
    )
    print(
        f"    {'U/t':>5s} | {'E_ED':>10s} | {'E_FCAMPS':>10s} | {'Delta_S=1':>10s} | "
        f"{'P_rung(ED/CAMPS)':>19s} | {'P_rl cross(ED/CAMPS)':>22s} | {'P_s(ED)':>9s} | Dominant Channel"
    )
    print("    " + "-" * 116)
    for pt in scan_u["points"]:
        uv = pt["param_value"]
        ed_o = pt["runs"]["fermionic_ed"]["observables"]
        fc_o = pt["runs"]["fermionic_camps"]["observables"]
        sg = f"{ed_o['spin_gap']:.5f}" if ed_o.get("spin_gap") is not None else "N/A"
        pr_str = f"{ed_o['pair_rung_singlet_conn_nonlocal_sum']:+.4f}/{fc_o['pair_rung_singlet_conn_nonlocal_sum']:+.4f}"
        pc_str = f"{ed_o['pair_rung_leg_cross_conn_sum']:+.4f}/{fc_o['pair_rung_leg_cross_conn_sum']:+.4f}"
        print(
            f"    {uv:+5.1f} | {ed_o['energy']:+10.5f} | {fc_o['energy']:+10.5f} | {sg:>10s} | "
            f"{pr_str:>19s} | {pc_str:>22s} | {ed_o['pair_swave_conn_nonlocal_sum']:+9.4f} | "
            f"{fc_o['dominant_pairing_candidate']}"
        )

    # ------------------------------------------------------------------
    # Scenario 2: Distance-Resolved d-Wave Profile & 6 x 2 Optimal-Doping Ladder
    # ------------------------------------------------------------------
    rep_42 = ladder_42.with_param("U", 4.0)
    cmp_42 = compare_solvers(
        rep_42,
        solvers=["fermionic_ed", "fermionic_camps", "fermionic_mps"],
        chi_max=chi_42,
        n_sweeps=sweeps_42,
        n_trials=2,
        use_cpp=use_cpp,
    )
    ed0 = scan_u["points"][1]["runs"]["fermionic_ed"]["observables"]
    ed4 = cmp_42["runs"]["fermionic_ed"]["observables"]
    fc4 = cmp_42["runs"]["fermionic_camps"]["observables"]
    print(f"\n[2] Real-Space d-Wave-Like Sign Structure at Repulsive U/t = +4.0 (4 x 2 Ladder, chi = {chi_42})")
    print(
        f"    * Rung-Rung P_rung^conn(r=1..3) [ED]    : {[round(x, 6) for x in ed4['pair_rung_singlet_conn'][1:]]}"
    )
    print(
        f"    * Rung-Rung P_rung^conn(r=1..3) [CAMPS] : {[round(x, 6) for x in fc4['pair_rung_singlet_conn'][1:]]}"
    )
    print(
        f"    * Rung-Leg  P_rl^conn(r=1..2)   [ED]    : {[round(x, 6) for x in ed4['pair_rung_leg_cross_conn']]}"
    )
    print(
        f"    * Rung-Leg  P_rl^conn(r=1..2)   [CAMPS] : {[round(x, 6) for x in fc4['pair_rung_leg_cross_conn']]}"
    )
    print(
        f"    * Mean Rung <S_0^z S_1^z> = {ed4['mean_rung_sz_corr']:+.6f} (vs U=0 baseline {ed0['mean_rung_sz_corr']:+.6f}, "
        f"interaction delta = {ed4['mean_rung_sz_corr'] - ed0['mean_rung_sz_corr']:+.6f}) | "
        f"d_wave_sign_reversal_verified = {fc4['d_wave_sign_reversal_verified']} | "
        f"<(-1)^N> = {fc4['fermion_parity']:+.8f}"
    )

    if not args.quick and use_cpp:
        ladder_62 = QuantumLatticeModelSpec(
            family="hubbard_2d",
            l1=6,
            l2=2,
            boundary="open",
            t=1.0,
            t_perp=1.2,
            U=6.0,
            n_up=5,
            n_down=5,
        )
        r62 = run_experiment(ladder_62, solver="fermionic_ed", compute_gap=False, use_cpp=True)
        o62 = r62["observables"]
        print(
            f"\n[3] Optimal-Doping 6 x 2 Repulsive Hubbard Ladder (P = 24 in 2^24 Fock space, N = (5, 5), delta = 1/6, "
            f"sector dim = {o62['sector_dimension']:,d}, t = {o62['elapsed_s']:.3f}s)"
        )
        print(
            f"    * E_0 = {o62['energy']:+.6f} (E/site = {o62['energy_per_site']:+.6f}) | "
            f"Dominant channel = {o62['dominant_pairing_candidate']}"
        )
        print(
            f"    * P_rung^conn(r=1..5)     = {[round(x, 6) for x in o62['pair_rung_singlet_conn'][1:]]}  "
            f"(sum = {o62['pair_rung_singlet_conn_nonlocal_sum']:+.6f} > 0)"
        )
        print(
            f"    * P_rung-leg^conn(r=1..4) = {[round(x, 6) for x in o62['pair_rung_leg_cross_conn']]}  "
            f"(sum = {o62['pair_rung_leg_cross_conn_sum']:+.6f} < 0)"
        )

    # ------------------------------------------------------------------
    # Scenario 3/4: Guardrails & Zero-CDN Interactive HTML Report
    # ------------------------------------------------------------------
    print("\n[Guardrails & Report]")
    try:
        run_experiment(rep_42, solver="qmc", temperature=0.1, use_cpp=use_cpp)
    except SolverRefusalError as exc:
        print(f"    * QMC Request on Doped 2D Repulsive Hubbard -> REFUSED: {exc.structured['reason']}")
    for w in cmp_42["geometry_warnings"]:
        print(f"    * [Certificate Guardrail] {w}")

    out_path = pathlib.Path(args.html_out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_experiment_html(cmp_42), encoding="utf-8")
    print(f"    * Saved standalone zero-CDN interactive d-wave HTML report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
