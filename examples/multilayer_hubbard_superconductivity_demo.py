# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Flagship Milestone 5 Benchmark & 4-Tab Interactive HTML Explorer Generator:
Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg Superconductivity (`multilayer_hubbard_2d`).

Covers:
  1. Doped 3x2x2 Bilayer Hubbard t_perp / t Pairing Dome (N = 5 up + 5 dn, delta = 1/6, dim = 627,264):
     Non-monotonic interlayer singlet s_+- pairing dome, negative interband P_BA^conn < 0, and exact
     operator identity P_BB^conn + P_AA^conn - 2 P_BA^conn = 2 sum_{r!=r'} P_perp^conn(r, r').
  2. La_3Ni_2O_7-Inspired 3x2x2 Doped Bilayer Hubbard-Heisenberg J_perp / t Crossover
     (N = 4 up + 4 dn, delta = 1/3, dim = 245,025) + U = J_perp = 0 exact 4-point Wick zero check:
     Intralayer d_{x^2-y^2} sign reversal (parallel > 0, perpendicular < 0) at J_perp = 0 giving way
     to dominant non-local interlayer s_+- pairing at strong J_perp.
  3. 2x2x3 Doped 2D Trilayer Hubbard Inner/Outer Plane Self-Doping (N = 5 up + 5 dn, dim = 627,264):
     Exact outer-plane mirror symmetry |n_0 - n_2| < 1e-12 and OP vs IP charge/spin/pairing differentiation.
  4. Vertical-Rung 12-Coset Z_2^F Fermionic CAMPS vs 2-Site DMRG (MPS), kamestm scan, and Beyond-ED
     4x2x2 (P = 32 spin-orbitals, 2^32 = 4.29e9 Fock space, canonical dim = 64,128,064) scaling.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.lab import SpinModelSpec, scan_parameter  # noqa: E402
from equipoise.multilayer_hubbard import (  # noqa: E402
    HAS_CPP,
    MultilayerHubbardModel,
    render_multilayer_hubbard_html,
    run_multilayer_hubbard_camps,
)


def _strip_large_matrices(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    for k in (
        "spin_corr_matrix",
        "pair_interlayer_rung_matrix_conn",
        "pair_interlayer_rung_matrix_raw",
        "pair_intralayer_bond_matrix_conn",
    ):
        out.pop(k, None)
    return out


def run_demo(*, use_cpp: bool = True, html_out: str | None = None, json_out: str | None = None) -> Dict[str, Any]:
    t_all = time.perf_counter()
    print(f"=== Equipoise Milestone 5: Multilayer 2D Hubbard Superconductivity (HAS_CPP={HAS_CPP}, use_cpp={use_cpp}) ===")

    # 0. Non-interacting 4-point Wick zero verification on 3x2x2 (P = 24)
    m_wick = MultilayerHubbardModel(
        lx=3, ly=2, n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.85, U=0.0, J_perp=0.0, n_up=4, n_down=4
    )
    r_wick = m_wick.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=use_cpp)
    print(
        f"[0] Wick Zero Check (3x2x2, U=J_perp=0): E0/N = {r_wick['energy_per_site']:+.8f}, "
        f"P_perp(NN) = {r_wick['pair_interlayer_nonlocal_nn_mean']:+.2e}, "
        f"P_BA^conn = {r_wick['pair_band_BA_interband_nonlocal_sum']:+.2e}, "
        f"regime = {r_wick['dominant_pairing_regime']}"
    )

    # 1. Doped 3x2x2 Bilayer t_perp / t Pairing Dome (N = (5, 5), delta = 1/6, dim = 627,264)
    print("\n[1] 3x2x2 Doped Bilayer Hubbard t_perp / t Scan (N = 5 up + 5 dn, delta = 1/6, dim = 627,264, U = 8):")
    tperp_vals = [0.25, 0.75, 1.25, 1.80, 2.50]
    tperp_scan: List[Dict[str, Any]] = []
    for tp in tperp_vals:
        m_tp = MultilayerHubbardModel(
            lx=3, ly=2, n_layers=2, t=1.0, t_perp=tp, U=8.0, J_perp=0.0, n_up=5, n_down=5
        )
        r_tp = m_tp.exact_sector_ed(compute_gap=True, tol=1e-12, use_cpp=use_cpp)
        id_err = abs(r_tp["pair_spm_band_contrast_nonlocal_sum"] - 2.0 * r_tp["pair_interlayer_nonlocal_sum"])
        print(
            f"  t_perp = {tp:4.2f} | E0/N = {r_tp['energy_per_site']:+.6f} | <S0.S1>_perp = {r_tp['mean_interlayer_rung_spin_corr']:+.4f} | "
            f"Delta_s = {r_tp['spin_gap']:.4f} | P_perp(NN) = {r_tp['pair_interlayer_nonlocal_nn_mean']:+.5f} | "
            f"P_intra(par,perp) = ({r_tp['pair_intralayer_parallel_disjoint_mean']:+.5f}, {r_tp['pair_intralayer_perp_disjoint_mean']:+.5f}) | "
            f"P_BA = {r_tp['pair_band_BA_interband_nonlocal_sum']:+.5f} (|id_err|={id_err:.1e}) | {r_tp['dominant_pairing_regime']}"
        )
        tperp_scan.append(_strip_large_matrices(r_tp))

    # 2. La_3Ni_2O_7-Inspired 3x2x2 Doped Bilayer Hubbard-Heisenberg J_perp / t Scan (N = (4, 4), delta = 1/3, dim = 245,025)
    print("\n[2] 3x2x2 Doped Bilayer Hubbard-J_perp Scan (N = 4 up + 4 dn, delta = 1/3, dim = 245,025, t_perp = 0.25, U = 8):")
    jperp_vals = [0.0, 0.30, 0.60, 1.00, 1.50]
    jperp_scan: List[Dict[str, Any]] = []
    for jp in jperp_vals:
        m_jp = MultilayerHubbardModel(
            lx=3, ly=2, n_layers=2, t=1.0, t_perp=0.25, U=8.0, J_perp=jp, n_up=4, n_down=4
        )
        r_jp = m_jp.exact_sector_ed(compute_gap=True, tol=1e-12, use_cpp=use_cpp)
        print(
            f"  J_perp = {jp:4.2f} | E0/N = {r_jp['energy_per_site']:+.6f} | <S0.S1>_perp = {r_jp['mean_interlayer_rung_spin_corr']:+.4f} | "
            f"Delta_s = {r_jp['spin_gap']:.4f} | P_perp(NN) = {r_jp['pair_interlayer_nonlocal_nn_mean']:+.5f} | "
            f"P_intra(par,perp) = ({r_jp['pair_intralayer_parallel_disjoint_mean']:+.5f}, {r_jp['pair_intralayer_perp_disjoint_mean']:+.5f}) | "
            f"P_BA = {r_jp['pair_band_BA_interband_nonlocal_sum']:+.5f} | {r_jp['dominant_pairing_regime']}"
        )
        jperp_scan.append(_strip_large_matrices(r_jp))

    # 3. 2x2x3 Doped 2D Trilayer Hubbard OP vs IP Self-Doping Scan (N = (5, 5), bar_n = 5/6, dim = 627,264)
    print("\n[3] 2x2x3 Doped 2D Trilayer Hubbard Self-Doping Scan (N = 5 up + 5 dn, dim = 627,264, t_perp = 0.50, U = 8):")
    deps_vals = [-0.80, -0.40, 0.00, +0.40, +0.80]
    trilayer_scan: List[Dict[str, Any]] = []
    for de in deps_vals:
        m_tri = MultilayerHubbardModel(
            lx=2, ly=2, n_layers=3, t=1.0, t_perp=0.50, U=8.0, delta_eps_inner=de, n_up=5, n_down=5
        )
        r_tri = m_tri.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=use_cpp)
        print(
            f"  delta_eps_IP = {de:+5.2f} | E0/N = {r_tri['energy_per_site']:+.6f} | "
            f"n_OP = {r_tri['outer_plane_density']:.4f}, n_IP = {r_tri['inner_plane_density']:.4f} "
            f"(|n0-n2| = {r_tri['outer_layer_mirror_asymmetry']:.1e}) | "
            f"<S.S>_(OP,IP) = ({r_tri['layer_nn_spin_corr'][0]:+.4f}, {r_tri['layer_nn_spin_corr'][1]:+.4f}) | "
            f"P_d(OP,IP) = ({r_tri['layer_pair_dwave_disjoint_mean'][0]:+.5f}, {r_tri['layer_pair_dwave_disjoint_mean'][1]:+.5f})"
        )
        trilayer_scan.append(_strip_large_matrices(r_tri))

    # 4. Vertical-Rung 12-Coset Z_2^F Fermionic CAMPS vs 2-Site DMRG (MPS) & Beyond-ED 4x2x2 (P = 32)
    print("\n[4] Vertical-Rung 12-Coset Z_2^F Fermionic CAMPS vs MPS & Beyond-ED 4x2x2 (P = 32, dim_sec = 64,128,064):")
    camps_benchmarks: List[Dict[str, Any]] = []

    # 4a. Decoupled bonding dimers (2x1x2, t = 0, t_perp = 1.5, U = 0): exact S_EE = 0 (chi = 1)
    m_dimer0 = MultilayerHubbardModel(lx=2, ly=1, n_layers=2, t=0.0, t_perp=1.5, U=0.0, n_up=2, n_down=2)
    for meth in ("camps", "mps"):
        r_d0 = run_multilayer_hubbard_camps(m_dimer0, method=meth, chi_max=12, n_sweeps=6, seed=42, use_cpp=use_cpp)
        r_d0["label"] = "2×1×2 Bonding Dimer (U=0, P=8)"
        camps_benchmarks.append(_strip_large_matrices(r_d0))
        print(
            f"  [2x1x2 U=0 dimer] {meth.upper():5s} | E0/N = {r_d0['energy_per_site']:+.6f} | "
            f"S_EE(rung) = {r_d0['mean_interlayer_bond_entropy']:.5f} | <(-1)^N> = {r_d0['fermion_parity_expectation']:+.6f}"
        )

    # 4b. Correlated Hubbard-Heisenberg dimers (2x1x2, t = 0, t_perp = 1.2, U = 6, J_perp = 0.8)
    m_dimer_u = MultilayerHubbardModel(lx=2, ly=1, n_layers=2, t=0.0, t_perp=1.2, U=6.0, J_perp=0.8, n_up=2, n_down=2)
    for meth in ("camps", "mps"):
        r_du = run_multilayer_hubbard_camps(m_dimer_u, method=meth, chi_max=16, n_sweeps=8, seed=42, use_cpp=use_cpp)
        r_du["label"] = "2×1×2 Correlated Dimer (U=6, J_⊥=0.8)"
        camps_benchmarks.append(_strip_large_matrices(r_du))
        print(
            f"  [2x1x2 U=6 dimer] {meth.upper():5s} | E0/N = {r_du['energy_per_site']:+.6f} | "
            f"S_EE(rung) = {r_du['mean_interlayer_bond_entropy']:.5f} | <(-1)^N> = {r_du['fermion_parity_expectation']:+.6f}"
        )

    # 4c. 2x2x2 Doped 2D Bilayer Hubbard-Heisenberg (P = 16, N = (3, 3), t = 1, t_perp = 1.4, U = 6, J_perp = 0.8)
    m_222 = MultilayerHubbardModel(lx=2, ly=2, n_layers=2, t=1.0, t_perp=1.4, U=6.0, J_perp=0.8, n_up=3, n_down=3)
    r_222_ed = m_222.exact_sector_ed(compute_gap=False, use_cpp=use_cpp)
    r_222_ed["label"] = "2×2×2 Bilayer (P=16, Exact ED)"
    camps_benchmarks.append(_strip_large_matrices(r_222_ed))
    r_222_camps = run_multilayer_hubbard_camps(
        m_222, method="camps", chi_max=36, n_sweeps=10, n_trials=2, seed=42, use_cpp=use_cpp
    )
    r_222_camps["label"] = "2×2×2 Bilayer (P=16, χ=36)"
    r_222_mps = run_multilayer_hubbard_camps(
        m_222, method="mps", chi_max=36, n_sweeps=10, n_trials=2, seed=42, use_cpp=use_cpp
    )
    r_222_mps["label"] = "2×2×2 Bilayer (P=16, χ=36)"
    camps_benchmarks.append(_strip_large_matrices(r_222_camps))
    camps_benchmarks.append(_strip_large_matrices(r_222_mps))
    print(
        f"  [2x2x2 P=16]      ED    | E0/N = {r_222_ed['energy_per_site']:+.6f} | P_perp(NN) = {r_222_ed['pair_interlayer_nonlocal_nn_mean']:+.5f}"
    )
    print(
        f"  [2x2x2 P=16]      CAMPS | E0/N = {r_222_camps['energy_per_site']:+.6f} | S_max = {r_222_camps['mps_max_entropy']:.4f} | "
        f"S_rung = {r_222_camps['mean_interlayer_bond_entropy']:.4f} | P_perp(NN) = {r_222_camps['pair_interlayer_nonlocal_nn_mean']:+.5f}"
    )
    print(
        f"  [2x2x2 P=16]      MPS   | E0/N = {r_222_mps['energy_per_site']:+.6f} | S_max = {r_222_mps['mps_max_entropy']:.4f} | "
        f"S_rung = {r_222_mps['mean_interlayer_bond_entropy']:.4f} | P_perp(NN) = {r_222_mps['pair_interlayer_nonlocal_nn_mean']:+.5f}"
    )

    # 4d. Beyond-ED 4x2x2 Doped 2D Bilayer (P = 32 qubits, 2^32 = 4.29e9 space, canonical dim = 64,128,064)
    m_422 = MultilayerHubbardModel(lx=4, ly=2, n_layers=2, t=1.0, t_perp=1.5, U=6.0, J_perp=0.9, n_up=6, n_down=6)
    r_422_camps = run_multilayer_hubbard_camps(
        m_422, method="camps", chi_max=32, n_sweeps=8, n_trials=1, compute_variance=False, seed=42, use_cpp=use_cpp
    )
    r_422_camps["label"] = "4×2×2 Bilayer (P=32, dim=6.41×10⁷, χ=32)"
    r_422_mps = run_multilayer_hubbard_camps(
        m_422, method="mps", chi_max=32, n_sweeps=8, n_trials=1, compute_variance=False, seed=42, use_cpp=use_cpp
    )
    r_422_mps["label"] = "4×2×2 Bilayer (P=32, dim=6.41×10⁷, χ=32)"
    camps_benchmarks.append(_strip_large_matrices(r_422_camps))
    camps_benchmarks.append(_strip_large_matrices(r_422_mps))
    print(
        f"  [4x2x2 P=32]      CAMPS | E0/N = {r_422_camps['energy_per_site']:+.6f} | S_max = {r_422_camps['mps_max_entropy']:.4f} | "
        f"S_rung = {r_422_camps['mean_interlayer_bond_entropy']:.4f} | <(-1)^N> = {r_422_camps['fermion_parity_expectation']:+.6f} | "
        f"P_perp(NN) = {r_422_camps['pair_interlayer_nonlocal_nn_mean']:+.5f}"
    )
    print(
        f"  [4x2x2 P=32]      MPS   | E0/N = {r_422_mps['energy_per_site']:+.6f} | S_max = {r_422_mps['mps_max_entropy']:.4f} | "
        f"S_rung = {r_422_mps['mean_interlayer_bond_entropy']:.4f} | <(-1)^N> = {r_422_mps['fermion_parity_expectation']:+.6f} | "
        f"P_perp(NN) = {r_422_mps['pair_interlayer_nonlocal_nn_mean']:+.5f}"
    )

    # 4e. Lock-free kamestm cooperative J_perp scan on 2x2x2 (P = 16)
    sp_stm = SpinModelSpec(
        family="multilayer_hubbard_2d", l1=2, l2=2, n_layers=2, t=1.0, t_perp=1.2, U=6.0, n_up=3, n_down=3
    )
    stm_scan = scan_parameter(
        sp_stm, "J_perp", [0.0, 0.4, 0.8, 1.2], solvers=["camps"], chi_max=28, n_sweeps=8, n_trials=2, use_cpp=use_cpp
    )
    c0_cert = stm_scan["points"][0]["runs"]["camps"]["certificate"]
    print(
        f"  [kamestm 2x2x2 J_perp scan] backend = {c0_cert['backend_used']}, "
        f"stm_commits = {c0_cert.get('stm_commits', 0)}, wall = {stm_scan['wall_time_s']:.3f}s"
    )

    payload: Dict[str, Any] = {
        "wick_zero_check": _strip_large_matrices(r_wick),
        "bilayer_tperp_scan": tperp_scan,
        "bilayer_jperp_3x2x2_scan": jperp_scan,
        "trilayer_scan": trilayer_scan,
        "camps_benchmarks": camps_benchmarks,
        "camps_bond_profile": {
            "cluster": "4x2x2 (P = 32)",
            "camps": r_422_camps["mps_bond_entropies"],
            "mps": r_422_mps["mps_bond_entropies"],
        },
        "kamestm_scan_summary": {
            "backend_used": c0_cert["backend_used"],
            "stm_commits": c0_cert.get("stm_commits", 0),
            "wall_time_s": stm_scan["wall_time_s"],
            "energies_per_site": [
                pt["runs"]["camps"]["observables"]["energy_per_site"] for pt in stm_scan["points"]
            ],
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }
    payload["software_provenance"] = __import__("equipoise").software_provenance()

    if json_out:
        from equipoise.multilayer_hubbard import _json_clean_recursive

        jp = pathlib.Path(json_out).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(_json_clean_recursive(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"\nSaved JSON benchmark record: {jp}")

    if html_out:
        hp = pathlib.Path(html_out).expanduser().resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(render_multilayer_hubbard_html(payload), encoding="utf-8")
        print(f"Saved 4-tab zero-CDN HTML explorer: {hp}")

    print(f"Total Milestone 5 demo runtime: {payload['total_elapsed_s']:.2f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Multilayer 2D Hubbard Superconductivity Flagship Demo")
    parser.add_argument("--no-cpp", action="store_true", help="Run purely in Python + NumPy")
    parser.add_argument(
        "--html-out",
        type=str,
        default=os.path.join(REPO_ROOT, "docs", "multilayer_hubbard_sc_explorer.html"),
    )
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()
    run_demo(use_cpp=not args.no_cpp, html_out=args.html_out, json_out=args.json_out)


if __name__ == "__main__":
    main()
