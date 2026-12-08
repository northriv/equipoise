#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
spin1_haldane_aklt_demo.py — Generalized d >= 2 LocalHilbertSpace & Spin-1 (d = 3)
Haldane / AKLT Symmetry-Protected Topological (SPT) Chain Benchmark.

Demonstrates Milestone 1 of Equipoise's generalized local state-space architecture
(`LocalHilbertSpace(d=3)`, sparse Finite-State-Automaton MPO 2-site DMRG, bipartite
U(1) sector-projected Lanczos ED up to 3^14, analytical chi = 2/4 AKLT MPS, and
C++20 Eigen + lock-free kamestm parameter continuation):

  1. Integrable Affleck-Kennedy-Lieb-Tasaki (AKLT) Valence-Bond-Solid Point
     [Phys. Rev. Lett. 59, 799 (1987), beta_bq = 1/3, D = 0, L = 10 open & periodic]:
       - Head-to-head cross-validation across `aklt_exact` (chi = 2/4 MPS), `spin1_ed`,
         and `spin1_mps` (FSA-MPO DMRG), plus deterministic guardrail refusal of
         qubit Cl_2 `camps` (d = 2) on a genuine d = 3 Spin-1 lattice.
       - Exact ground energy E_0 / (J * N_bonds) = -2/3, zero variance sigma_H^2 = 0,
         open-chain 4-fold edge degeneracy Delta_edge = 0, fractionalized Spin-1/2 edge
         magnetization (+1/2, +1/2) in S_tot^z = +1, exact {1/2, 1/2} SPT Schmidt
         entanglement doublet, and den Nijs-Rommelse string order O_str^z -> 4/9.
  2. Spin-1 Antiferromagnetic Heisenberg Haldane Chain [beta_bq = 0, D = 0]:
       - Finite-size progression of bulk Haldane gap Delta_Haldane(L) toward the
         White-Huse benchmark 0.41048 J [Phys. Rev. B 48, 3844 (1993)], exponential
         decay of open-chain edge triplet splitting Delta_edge(L), and persistent
         nonlocal string order O_str^z(L) ~ 0.374 [den Nijs & Rommelse, PRB 40, 4709 (1989)].
  3. Quantum Phase Transition Scan across Single-Ion Anisotropy D / J in [-0.8, +2.0]
     [Pollmann, Berg, Turner & Oshikawa, Phys. Rev. B 81, 064439 (2010), arXiv:0910.1811]:
       - Traces Z_2 Ising Neel AFM -> Haldane SPT -> Trivial Large-D via string order
         O_str^z, staggered spin correlations, and Schmidt doublet splitting |p_0 - p_1|,
         and exports a 100% standalone zero-CDN interactive HTML5 report.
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
    HAS_CPP,
    QuantumLatticeModelSpec,
    SolverRefusalError,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Equipoise Spin-1 (d=3) Haldane / AKLT SPT Benchmark Demo")
    parser.add_argument("--quick", action="store_true", help="Fast sub-5s benchmark sizes for CI / smoke verification")
    parser.add_argument("--no-cpp", action="store_true", help="Force pure-Python + NumPy execution")
    parser.add_argument(
        "--html-out",
        type=str,
        default="/tmp/equipoise_spin1_haldane_aklt_demo.html",
        help="Path to write standalone zero-CDN interactive HTML report",
    )
    args = parser.parse_args()
    use_cpp = (not args.no_cpp) and HAS_CPP

    print("=" * 108)
    print("EQUIPOISE — GENERALIZED d = 3 SPIN-1 HALDANE / AKLT SPT CHAIN (SECTOR ED + SPARSE FSA-MPO DMRG + KAMESTM)")
    print("=" * 108)
    print(
        f"Local Hilbert Space: d = 3 Spin-1 qutrit (|+1>, |0>, |-1>; S(S+1) = 2) | "
        f"Backend: {'C++20 Eigen + kamestm' if use_cpp else 'Pure Python + NumPy'}"
    )

    # ------------------------------------------------------------------
    # Scenario 1: Exact AKLT Valence-Bond-Solid Point (beta_bq = 1/3, L = 10)
    # ------------------------------------------------------------------
    l_aklt = 8 if args.quick else 10
    aklt_open = QuantumLatticeModelSpec(
        family="spin1_haldane_chain",
        n_sites=l_aklt,
        boundary="open",
        J=1.0,
        beta_bq=1.0 / 3.0,
        D_aniso=0.0,
    )
    cmp_aklt = compare_solvers(
        aklt_open,
        solvers=["aklt_exact", "spin1_ed", "spin1_mps", "camps"],
        chi_max=16,
        n_sweeps=8,
        n_trials=2,
        compute_gap=True,
        use_cpp=use_cpp,
    )
    print(f"\n[1] Integrable AKLT Point (beta_bq = 1/3, D = 0, L = {l_aklt} open chain, 3^{l_aklt} = {3 ** l_aklt:,d})")
    for s_key in ("aklt_exact", "spin1_ed", "spin1_mps", "camps"):
        sv = cmp_aklt["comparison"]["per_solver"][s_key]
        if not sv["eligible"]:
            print(f"    * {s_key:11s} -> REFUSED: {sv['reason']}")
            continue
        ob = cmp_aklt["runs"][s_key]["observables"]
        de_s = f"{ob['edge_triplet_splitting']:.2e}" if ob.get("edge_triplet_splitting") is not None else "0.00e+00"
        dh_s = f"{ob['haldane_gap']:.6f}" if ob.get("haldane_gap") is not None else "exact_GS"
        print(
            f"    * {s_key:11s} : E/bond = {ob['energy_per_bond']:+.8f} (exact -2/3 = {-2.0/3.0:+.8f}) | "
            f"Var = {ob['energy_variance']:.2e} | Delta_edge = {de_s:>8s} | "
            f"Delta_H = {dh_s:>8s} | O_str^z = {ob['string_order_bulk']:+.6f} | "
            f"|p0-p1| = {ob['spt_entanglement_doublet_splitting']:.2e}"
        )
    ed_ak = cmp_aklt["runs"]["spin1_ed"]["observables"]
    prof_half = [round(float(x), 4) for x in ed_ak["edge_polarized_sz_profile"][: l_aklt // 2]]
    print(
        f"    * Fractionalized Open-Edge Spin-1/2 Localization (S_tot^z = +1): "
        f"<S_i^z>_{{i=0..{l_aklt // 2 - 1}}} = {prof_half} (~(-1/3)^i), "
        f"half-chain sums = ({ed_ak['edge_spin_left_polarized']:+.6f}, {ed_ak['edge_spin_right_polarized']:+.6f})"
    )
    print(
        f"    * Half-Chain SPT Schmidt Spectrum (S_tot^z = +1): "
        f"{[round(x, 6) for x in (ed_ak.get('spt_entanglement_spectrum_sz1') or ed_ak['entanglement_spectrum'])[:4]]}"
    )

    # ------------------------------------------------------------------
    # Scenario 2: Spin-1 Heisenberg Haldane Chain (beta_bq = 0, D = 0) Finite-Size Progression
    # ------------------------------------------------------------------
    print("\n[2] Spin-1 Antiferromagnetic Heisenberg Haldane Chain (beta_bq = 0, D = 0)")
    print(
        f"    {'L (BC, Solver)':>22s} | {'Sector Dim':>10s} | {'E_0 / L':>11s} | "
        f"{'Delta_edge':>11s} | {'Delta_Haldane':>13s} | {'O_str^z(bulk)':>13s} | {'|p_0 - p_1|':>11s} | {'Time':>7s}"
    )
    print("    " + "-" * 114)

    ed_sizes = [6, 8] if args.quick else ([8, 10, 12] + ([14] if use_cpp else []))
    for l_val in ed_sizes:
        bc_mode = "torus" if (l_val == 14) else "open"
        sp_h = QuantumLatticeModelSpec(
            family="spin1_haldane_chain", n_sites=l_val, boundary=bc_mode, J=1.0, beta_bq=0.0, D_aniso=0.0
        )
        r_h = run_experiment(sp_h, solver="spin1_ed", compute_gap=True, use_cpp=use_cpp)
        oh = r_h["observables"]
        de_s = f"{oh['edge_triplet_splitting']:.5f}" if oh.get("edge_triplet_splitting") is not None else "PBC (none)"
        lbl = f"L={l_val:2d} ({'PBC' if bc_mode == 'torus' else 'OBC'}, ED)"
        print(
            f"    {lbl:>22s} | {oh['sector_dimension']:10,d} | {oh['energy_per_spin']:+11.7f} | "
            f"{de_s:>11s} | {oh['haldane_gap']:13.6f} | {oh['string_order_bulk']:+13.6f} | "
            f"{oh['spt_entanglement_doublet_splitting']:11.2e} | {oh['elapsed_s']:6.3f}s"
        )

    dmrg_sizes = [12] if args.quick else [16, 24]
    chi_h = 28 if args.quick else 48
    sweeps_h = 8 if args.quick else 12
    for l_val in dmrg_sizes:
        sp_m = QuantumLatticeModelSpec(
            family="spin1_haldane_chain", n_sites=l_val, boundary="open", J=1.0, beta_bq=0.0, D_aniso=0.0
        )
        r_m = run_experiment(
            sp_m, solver="spin1_mps", chi_max=chi_h, n_sweeps=sweeps_h, n_trials=2, compute_gap=True, use_cpp=use_cpp
        )
        om = r_m["observables"]
        lbl = f"L={l_val:2d} (OBC, MPS chi={chi_h})"
        print(
            f"    {lbl:>22s} | {'3^' + str(l_val):>10s} | {om['energy_per_spin']:+11.7f} | "
            f"{om['edge_triplet_splitting']:11.5f} | {om['haldane_gap']:13.6f} | "
            f"{om['string_order_bulk']:+13.6f} | {om['spt_entanglement_doublet_splitting']:11.2e} | {om['elapsed_s']:6.3f}s"
        )

    # ------------------------------------------------------------------
    # Scenario 3: Single-Ion Anisotropy Phase Scan D / J in [-0.8, +2.0]
    # ------------------------------------------------------------------
    l_scan = 10 if args.quick else 16
    chi_scan = 24 if args.quick else 36
    d_values = [-0.8, -0.2, 0.0, 0.5, 0.9, 1.4, 2.0]
    base_scan = QuantumLatticeModelSpec(
        family="spin1_haldane_chain", n_sites=l_scan, boundary="open", J=1.0, beta_bq=0.0, D_aniso=0.0
    )
    scan_d = scan_parameter(
        base_scan,
        "D",
        d_values,
        solvers=["spin1_mps"],
        chi_max=chi_scan,
        n_sweeps=8 if args.quick else 10,
        n_trials=2,
        compute_gap=False,
        use_cpp=use_cpp,
    )
    stm_backend = scan_d["points"][0]["runs"]["spin1_mps"]["certificate"]["backend_used"]
    print(
        f"\n[3] Single-Ion Anisotropy Scan D / J on L = {l_scan} Open Chain "
        f"(3^{l_scan} = {3 ** l_scan:,d}, chi = {chi_scan}, backend = {stm_backend}, wall = {scan_d['wall_time_s']:.3f}s)"
    )
    print(
        f"    {'D / J':>6s} | {'E_0 / L':>11s} | {'O_str^z(bulk)':>13s} | "
        f"{'(-1)^r<SzSz>':>13s} | {'S_EE':>8s} | {'p_0, p_1':>17s} | Phase Diagnosis"
    )
    print("    " + "-" * 106)
    for pt in scan_d["points"]:
        dv = pt["param_value"]
        ob = pt["runs"]["spin1_mps"]["observables"]
        es = ob["entanglement_spectrum"]
        p01 = f"{es[0]:.4f}, {es[1] if len(es) > 1 else 0.0:.4f}"
        print(
            f"    {dv:+6.2f} | {ob['energy_per_spin']:+11.6f} | {ob['string_order_bulk']:+13.6f} | "
            f"{ob['staggered_zz_bulk']:+13.6f} | {ob['half_cut_entropy']:8.4f} | {p01:>17s} | {ob['phase_diagnosis']}"
        )

    # Guardrail verification + zero-CDN HTML export
    print("\n[Guardrails & Report]")
    try:
        run_experiment(base_scan, solver="camps", use_cpp=use_cpp)
    except SolverRefusalError as exc:
        print(f"    * Qubit Cl_2 CAMPS Request on d = 3 Spin-1 Chain -> REFUSED: {exc.structured['reason']}")

    out_path = pathlib.Path(args.html_out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_experiment_html(scan_d), encoding="utf-8")
    print(f"    * Saved standalone zero-CDN interactive Spin-1 HTML report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
