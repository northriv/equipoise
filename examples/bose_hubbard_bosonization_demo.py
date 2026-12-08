# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
bose_hubbard_bosonization_demo.py — 1D Extended Bose-Hubbard Model (d = n_max + 1),
Penrose-Onsager Quasi-Condensate Fraction, Superfluid <-> Mott Insulator BKT Crossover,
and Analytical Bethe-Ansatz Tomonaga-Luttinger Liquid Parameter K_LL Benchmark.

Demonstrates:
  1. Ideal Free-Boson BEC Limit (U = V = 0, f_cond = lambda_max(rho^(1)) / N_bosons = 1.0)
     and Exact Canonical Sector ED vs Arbitrary-d Sparse FSA-MPO 2-Site DMRG Parity on
     L = 10 unit-filling soft-core bosons (n_max = 3, d = 4, 4^10 = 1,048,576 Hilbert space,
     canonical sector dim = 44,803) across the Superfluid (U/t = 1.5) and Mott Insulator (U/t = 8.0).
  2. Analytical Bosonization & Bethe-Ansatz Cross-Validation on Hard-Core Extended Bose-Hubbard
     (n_max = 1, half-filling N_bosons = L/2 on a periodic ring: L = 20, dim = 184,756 with C++20
     or L = 14, dim = 3,432 in pure Python) comparing numerical S_n(q_1) -> K_LL directly against
     exact Bethe-ansatz K_LL^Bethe(Delta = V/(2t)) = pi / (2 * (pi - arccos(Delta))) across
     attractive, Tonks-Girardeau (V = 0, K_LL = 1 exact), repulsive Luttinger liquid, and
     gapped CDW crystal (V/t = 4.0 > 2) regimes.
  3. 1D Superfluid <-> Mott Insulator Sweep at unit filling (n = 1, n_max = 3, d = 4:
     L = 20 in 4^20 = 1.10e12 Hilbert space via C++20 kamestm cooperative DMRG, or L = 12
     in pure Python), tracking Penrose-Onsager f_cond, n(k=0)/N, Var(n_i), Fock-cutoff
     boundary occupancy P(n_max), and K_LL crossing K_c(n=1) = 2 near (U/t)_c ~ 3.37,
     plus algebraic solver guardrails and standalone zero-CDN HTML report export.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.lab import (  # noqa: E402
    HAS_CPP,
    QuantumLatticeModelSpec,
    SolverRefusalError,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 100)
    print("Equipoise Quantum Materials Lab — 1D Bose-Hubbard, Quasi-BEC & Analytical Bosonization Demo")
    print(f"C++20 Eigen + kamestm backend active: {HAS_CPP}")
    print("=" * 100)

    # 1. Ideal BEC limit (U = V = 0) & L = 10 Soft-Core ED vs MPS Head-to-Head
    print("\n[1] Ideal BEC Limit (U = V = 0) & Unit-Filling Soft-Core (L = 10, N = 10, n_max = 3, d = 4) ED vs MPS")
    sp_bec = QuantumLatticeModelSpec(
        family="bose_hubbard_1d",
        n_sites=6,
        bc_x="periodic",
        n_max=6,
        n_bosons=6,
        t=1.0,
        U=0.0,
        V=0.0,
    )
    r_bec = run_experiment(sp_bec, solver="ed", compute_gap=False)
    ob_bec = r_bec["observables"]
    print(
        f"  Ideal BEC (L=6 PBC, N=6, n_max=6, U=0): E_0 = {ob_bec['energy']:+.6f} "
        f"(exact -2*N*t = {-12.0:+.6f}), f_cond = {ob_bec['condensate_fraction']:.6f}, "
        f"n(k=0)/N = {ob_bec['n_k0_fraction']:.6f}, phase = {ob_bec['phase_diagnosis']}"
    )

    for label, u_val in [("1D Tomonaga-Luttinger Superfluid (U/t = 1.5)", 1.5), ("1D Mott Insulator (U/t = 8.0)", 8.0)]:
        sp10 = QuantumLatticeModelSpec(
            family="bose_hubbard_1d",
            n_sites=10,
            bc_x="open",
            n_max=3,
            n_bosons=10,
            t=1.0,
            U=u_val,
            V=0.0,
        )
        cmp10 = compare_solvers(sp10, solvers=("ed", "mps", "camps"), chi_max=36, n_sweeps=10, n_trials=2, compute_gap=False)
        ed_m = cmp10["comparison"]["per_solver"]["ed"]
        mps_m = cmp10["comparison"]["per_solver"]["mps"]
        camps_m = cmp10["comparison"]["per_solver"]["camps"]
        print(f"\n  {label} [L=10 OBC, 4^10 = 1,048,576 states, sector dim = 44,803]:")
        print(
            f"    ED  : E/L = {ed_m['energy_per_site']:+.8f} | f_cond = {ed_m['condensate_fraction']:.5f} | "
            f"n(k=0)/N = {ed_m['n_k0_fraction']:.5f} | K_LL = {ed_m['luttinger_K_est']:.4f} | "
            f"Delta_c = {ed_m['mott_charge_gap']:.5f} | Var(n) = {ed_m['onsite_number_variance']:.4f} | "
            f"P(n_max) = {ed_m['max_cutoff_occupancy_prob']:.4f} | {ed_m['phase_diagnosis']} ({ed_m['elapsed_s']:.3f}s)"
        )
        print(
            f"    MPS : E/L = {mps_m['energy_per_site']:+.8f} | |dE|/L = {mps_m['abs_energy_error_per_spin']:.2e} | "
            f"Var = {mps_m['energy_variance']:.2e} | f_cond = {mps_m['condensate_fraction']:.5f} | "
            f"K_LL = {mps_m['luttinger_K_est']:.4f} | Var(n) = {mps_m['onsite_number_variance']:.4f} | "
            f"{mps_m['phase_diagnosis']} ({mps_m['elapsed_s']:.3f}s)"
        )
        print(f"    CAMPS guardrail: eligible={camps_m['eligible']} ({camps_m['reason'][:92]}...)")
        if u_val < 2.0:
            r_nm5 = run_experiment(
                QuantumLatticeModelSpec(
                    family="bose_hubbard_1d", n_sites=10, bc_x="open", n_max=5, n_bosons=10, t=1.0, U=u_val, V=0.0
                ),
                solver="ed",
                compute_gap=True,
            )["observables"]
            print(
                f"    Fock-cutoff convergence check (n_max = 5, dim = {r_nm5['sector_dimension']:,d}): "
                f"E/L = {r_nm5['energy_per_site']:+.8f} | f_cond = {r_nm5['condensate_fraction']:.5f} | "
                f"K_LL = {r_nm5['luttinger_K_est']:.4f} | Delta_c = {r_nm5['mott_charge_gap']:.5f} | "
                f"P(n_max=5) = {r_nm5['max_cutoff_occupancy_prob']:.5f}"
            )

    # 2. Analytical Bosonization & Exact Bethe-Ansatz K_LL Cross-Validation on Hard-Core Ring
    l_hc = 20 if HAS_CPP else 14
    sp_hc_base = QuantumLatticeModelSpec(
        family="bose_hubbard_1d",
        n_sites=l_hc,
        bc_x="periodic",
        n_max=1,
        n_bosons=l_hc // 2,
        t=1.0,
        U=0.0,
        V=0.0,
    )
    v_grid = [-1.0, -0.5, 0.0, 1.0, 1.5, 2.0, 4.0]
    sec_hc = sp_hc_base.to_boson_model().sector_dimension
    print(
        f"\n[2] Analytical Bosonization & Bethe-Ansatz K_LL Cross-Check "
        f"(Hard-Core n_max = 1, L = {l_hc} PBC, N = {l_hc // 2}, sector dim = {sec_hc:,d})"
    )
    sc_hc = scan_parameter(sp_hc_base, "V", v_grid, solvers=("ed",), compute_gap=False)
    print(f"  {'V/t':>5s} | {'Delta':>6s} | {'E_0 / L':>11s} | {'K_LL (ED)':>10s} | {'K_Bethe':>10s} | {'|dK_LL|':>9s} | {'f_cond':>7s} | {'stag_CDW':>9s} | Phase")
    print("  " + "-" * 96)
    for pt in sc_hc["points"]:
        v_v = pt["param_value"]
        ob = pt["runs"]["ed"]["observables"]
        k_est = ob["luttinger_K_est"]
        k_bethe = ob.get("luttinger_K_analytic")
        kb_s = f"{k_bethe:10.5f}" if k_bethe is not None else f"{'gapped':>10s}"
        dk_s = f"{abs(k_est - k_bethe):9.5f}" if k_bethe is not None else f"{'—':>9s}"
        print(
            f"  {v_v:+5.2f} | {0.5 * v_v:+6.2f} | {ob['energy_per_site']:+11.6f} | {k_est:10.5f} | "
            f"{kb_s} | {dk_s} | {ob['condensate_fraction']:7.4f} | {ob['staggered_density_bulk']:+9.4f} | {ob['phase_diagnosis']}"
        )

    # 3. Large-L Unit-Filling Superfluid <-> Mott Insulator Sweep & Standalone HTML Report
    l_sf = 20 if HAS_CPP else 12
    u_grid = [0.5, 1.5, 2.5, 3.4, 5.0, 8.0]
    sp_sf_base = QuantumLatticeModelSpec(
        family="bose_hubbard_1d",
        n_sites=l_sf,
        bc_x="open",
        n_max=3,
        n_bosons=l_sf,
        t=1.0,
        U=2.0,
        V=0.0,
    )
    print(
        f"\n[3] 1D Superfluid <-> Mott Insulator BKT Crossover Sweep "
        f"(L = {l_sf} OBC, N = {l_sf}, n_max = 3, 4^{l_sf} = {4**l_sf:,d} states, chi = 36)"
    )
    sc_sf = scan_parameter(sp_sf_base, "U", u_grid, solvers=("mps",), chi_max=36, n_sweeps=8, n_trials=2, compute_gap=False)
    print(f"  {'U/t':>5s} | {'E_0 / L':>11s} | {'Var/L^2':>10s} | {'f_cond':>8s} | {'n(k=0)/N':>8s} | {'K_LL':>8s} | {'Var(n_i)':>8s} | {'P(n_max)':>8s} | Phase")
    print("  " + "-" * 96)
    for pt in sc_sf["points"]:
        u_v = pt["param_value"]
        run_m = pt["runs"]["mps"]
        ob = run_m["observables"]
        cert = run_m["certificate"]
        print(
            f"  {u_v:5.2f} | {ob['energy_per_site']:+11.6f} | {cert['energy_variance_per_spin2']:10.2e} | "
            f"{ob['condensate_fraction']:8.4f} | {ob['n_k0_fraction']:8.4f} | {ob['luttinger_K_est']:8.4f} | "
            f"{ob['onsite_number_variance']:8.4f} | {ob['max_cutoff_occupancy_prob']:8.4f} | {ob['phase_diagnosis']}"
        )

    # Guardrail refusal check for QMC
    try:
        run_experiment(sp_sf_base, solver="qmc")
    except SolverRefusalError as exc:
        print(f"\n[4] Registered Majorana QMC Guardrail Refusal Verified: {exc.structured['reason']}")

    html_path = pathlib.Path("/tmp/equipoise_bose_hubbard_demo.html")
    html_path.write_text(render_experiment_html(sc_sf), encoding="utf-8")
    print(f"\nSaved standalone zero-CDN interactive HTML report: {html_path} ({html_path.stat().st_size:,d} bytes)")
    print(f"Total demo wall time: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
