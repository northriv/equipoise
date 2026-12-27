# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Zero-Temperature Magnetic-Field Response of Antiferromagnetically Ordered Extended Kitaev
Honeycomb Models (`J-K-Gamma-J3 + mu_B B . g . S`, `S^alpha = sigma^alpha / 2`) via
Clifford-Augmented Matrix Product States (CAMPS) & `kamestm`/`kamepoolalloc`:

  H = sum_{<ij>_gamma} [ J S_i . S_j + K S_i^gamma S_j^gamma
                         + Gamma (S_i^alpha S_j^beta + S_i^beta S_j^alpha) ]
      + J3 sum_{<ij>_3} S_i . S_j - mu_B sum_i B . (g_i S_i)

Evaluates:
  1. 7-metric head-to-head comparison of Standard MPS (`C = I`), Variational CAMPS from
     identity (`C_0 = I`, `camps_id`), and Flux-Initialized CAMPS (`C_0 = C_flux`, `camps_flux`)
     against exact `2^18` / `2^16` deflated 2-pass Lanczos ED across both Néel-ordered
     (`3x3` cylinder, `P = 18`) and zigzag-ordered (`4x2` cylinder, `P = 16`) regimes
     plus the proximate Kitaev QSL limit (`J -> 0`) to diagnose phase-dependent CAMPS efficacy.
  2. Contrasting field response of static AFM order (`m_Neel(B)`, `m_zigzag(B)`) vs low-energy
     excitations (`Delta(B) = E_1 - E_0`, dynamical spin structure factor `S(q_Neel, omega; B)`),
     plaquette flux correlations (`<W_p>`, `<W_p W_{p'}>`), entanglement `S_EE`, and
     Clifford-invariant 2nd Stabilizer Rényi Entropy (`M_2`, via `TV = 0` Perfect Pauli Sampling)
     for both in-plane `B || a` (`[1, 1, -2]/sqrt(6)`) and out-of-plane `B || c*` (`[1, 1, 1]/sqrt(3)`).
  3. Beyond-ED scaling to `30`-spin (`5x3` cylinder, `2^30`, Néel + Kitaev) and `32`-spin
     (`4x4` cylinder, `2^32`, zigzag-commensurate) cylinders comparing independent multi-trial
     ground-state search (`coop_rounds = 0`) against bidirectional `kamestm` cross-field
     adiabatic continuation (`0 -> B_max` and `B_max -> 0`, `coop_rounds = 1`).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CPP_DIR = ROOT / "cpp"
SRC_DIR = ROOT / "src"
for p in (str(SRC_DIR), str(CPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from equipoise import (  # noqa: E402
    JKGammaJ3Honeycomb,
    field_cryst_to_cubic,
    run_jkgamma_camps,
    uniaxial_g_tensor_cubic,
)

try:
    import equipoise_cpp as cpp  # type: ignore[import-not-found]

    HAS_CPP = hasattr(cpp, "JKGammaJ3CampsCpp")
except ImportError:
    cpp = None
    HAS_CPP = False


def _req_chi_for_tol(rows: list[dict], key: str, tol_target: float) -> int | None:
    for r in rows:
        if float(r[key]) <= tol_target:
            return int(r["chi"])
    return None


def run_suite(quick: bool = False) -> dict:
    t_all = time.perf_counter()
    g_aniso = uniaxial_g_tensor_cubic(g_ab=2.3, g_c=1.4)

    # Primary physical parameter sets (K = +1.0 AFM Kitaev):
    #   Regime N (Néel + AFM Kitaev):   J = +0.40, K = 1.0, Gamma = +0.15, J3 = +0.10
    #   Regime Z (Zigzag + AFM Kitaev): J = -0.35, K = 1.0, Gamma = +0.20, J3 = +0.38
    J_N, K_N, G_N, J3_N = 0.40, 1.0, 0.15, 0.10
    J_Z, K_Z, G_Z, J3_Z = -0.35, 1.0, 0.20, 0.38

    if quick:
        b_grid_18 = [0.00, 0.12, 0.28]
        b_grid_16 = [0.00, 0.15, 0.30]
        b_grid_cyl = [0.00, 0.16, 0.32]
        chi_list = [8, 16]
        chi_scan_18, chi_cyl = 16, 16
        sweeps_bm, sweeps_cyl = 7, 7
        trials_bm, trials_cyl = 1, 1
        magic_samples = 512
    else:
        b_grid_18 = [0.00, 0.08, 0.16, 0.24, 0.32, 0.40]
        b_grid_16 = [0.00, 0.08, 0.16, 0.24, 0.30, 0.38]
        b_grid_cyl = [0.00, 0.08, 0.16, 0.24, 0.32, 0.40]
        chi_list = [8, 12, 16, 24, 32]
        chi_scan_18, chi_cyl = 28, 32
        sweeps_bm, sweeps_cyl = 12, 11
        trials_bm, trials_cyl = 3, 3
        magic_samples = 2048

    print(
        f"Running Magnetic-Field J-K-Gamma-J3 CAMPS Suite (HAS_CPP={HAS_CPP}, quick={quick})...",
        flush=True,
    )

    # =========================================================================
    # 1. 7-Metric MPS vs 3-Mode CAMPS Benchmark on 3x3 (P=18) Néel+Kitaev
    #    AND Phase-Dependence Check vs Proximate Kitaev QSL (J=0.0, Gamma=0.02)
    # =========================================================================
    b_bench_18 = np.array(field_cryst_to_cubic(0.20, theta_deg=65.0, phi_deg=20.0), dtype=np.float64)
    chi_benchmark_neel = []
    phase_mode_comparison = []

    if HAS_CPP:
        cpp.kame_pool_trim()
        m18_bm = cpp.JKGammaJ3CampsCpp(3, 3, J_N, K_N, G_N, J3_N, b_bench_18, g_aniso, 1.0, False, True)
        ed18_bm = m18_bm.exact_lanczos_ed(compute_gap=True, max_iter=200, tol=1e-11, seed=42)
        e_ed18 = float(ed18_bm["energy"])
        s_ed18 = float(ed18_bm["half_cut_entropy"])
        gap_ed18 = float(ed18_bm["gap"])

        for chi_v in chi_list:
            do_extra = (chi_v == chi_list[-1])
            row_chi = {"chi": chi_v, "e_ed_per_spin": e_ed18 / 18.0, "s_ed_half": s_ed18, "gap_ed": gap_ed18}
            for mode_name, mode_id in [("mps", 0), ("camps_id", 1), ("camps_flux", 2)]:
                t0 = time.perf_counter()
                rc = m18_bm.run_camps(
                    chi_max=chi_v,
                    n_sweeps=sweeps_bm,
                    mode=mode_id,
                    polish_sweeps=2,
                    seed=101 + 17 * chi_v,
                    n_trials=trials_bm,
                    compute_variance=True,
                    compute_gap=(do_extra and mode_id in (0, 1)),
                    compute_magic=do_extra,
                    magic_samples=magic_samples,
                )
                dt = time.perf_counter() - t0
                pool_st = cpp.kame_pool_stats()
                err_ps = max(1e-15, abs(float(rc["energy"]) - e_ed18) / 18.0)
                var_ps = max(1e-16, float(rc["energy_variance"]) / 18.0)
                s_mps = float(rc["half_cut_entropy"])
                red_ratio = 1.0 - (s_mps / max(1e-12, s_ed18))
                pool_active = float(pool_st["cache_bytes"] + pool_st["dedicated_chunk_bytes"] + pool_st["large_alloc_bytes"])
                rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
                row_chi[mode_name] = {
                    "energy_per_spin": float(rc["energy_per_spin"]),
                    "energy_err_per_spin": err_ps,
                    "variance_per_spin": var_ps,
                    "mps_half_cut_entropy": s_mps,
                    "entanglement_reduction": red_ratio,
                    "time_s": round(dt, 4),
                    "pool_active_mb": round(pool_active / (1024.0 * 1024.0), 3),
                    "pool_reserved_mb": round(float(pool_st["bytes_reserved"]) / (1024.0 * 1024.0), 2),
                    "rss_peak_mb": round(rss_mb, 2),
                    "m_neel": float(rc["m_neel"]),
                    "mean_flux": float(rc["mean_flux"]),
                    "nn_flux_corr": float(rc["nn_flux_corr"]),
                    "gap": float(rc["gap"]) if (do_extra and mode_id in (0, 1)) else None,
                    "magic_m2": float(rc["magic_m2"]) if do_extra else None,
                }
            chi_benchmark_neel.append(row_chi)
            print(
                f"  [7-Metric 3x3 P=18] chi={chi_v:2d} | dE/P: mps={row_chi['mps']['energy_err_per_spin']:.2e}, "
                f"camps_id={row_chi['camps_id']['energy_err_per_spin']:.2e}, "
                f"camps_flux={row_chi['camps_flux']['energy_err_per_spin']:.2e} | "
                f"var/P: mps={row_chi['mps']['variance_per_spin']:.2e} -> camps_id={row_chi['camps_id']['variance_per_spin']:.2e}",
                flush=True,
            )

        # Also measure pure-Python tracemalloc peak memory on 3x2 (P=12) across all 3 modes
        py12_mem = JKGammaJ3Honeycomb(
            3, 2, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_field=b_bench_18, g_tensor=g_aniso, bc_x="open", bc_y="periodic"
        )
        py_tracemalloc_mb = {}
        for m_str in ("mps", "camps_id", "camps_flux"):
            rm_py = run_jkgamma_camps(
                py12_mem, chi_max=16, mode=m_str, n_sweeps=2, compute_variance=False, track_memory=True, seed=42
            )
            py_tracemalloc_mb[m_str] = round(float(rm_py["peak_memory_bytes"]) / (1024.0 * 1024.0), 3)

        # Phase-dependence diagnostic at chi = 16: Proximate Kitaev QSL vs Zigzag (P=16) vs Néel (P=18)
        chi_diag = chi_list[min(2, len(chi_list) - 1)]
        for label, (l1d, l2d, j_d, k_d, g_d, j3_d, b_mag_d) in [
            ("Proximate Kitaev QSL (3x3, J=0, G=0.02, B=0.08)", (3, 3, 0.0, 1.0, 0.02, 0.0, 0.08)),
            ("Zigzag + AFM Kitaev (4x2, J=-0.35, G=0.20, J3=0.38, B=0.16)", (4, 2, J_Z, K_Z, G_Z, J3_Z, 0.16)),
            ("Neel + AFM Kitaev (3x3, J=+0.40, G=0.15, J3=0.10, B=0.20)", (3, 3, J_N, K_N, G_N, J3_N, 0.20)),
        ]:
            bd_vec = np.array(field_cryst_to_cubic(b_mag_d, theta_deg=65.0, phi_deg=20.0), dtype=np.float64)
            md = cpp.JKGammaJ3CampsCpp(l1d, l2d, j_d, k_d, g_d, j3_d, bd_vec, g_aniso, 1.0, False, True)
            edd = md.exact_lanczos_ed(compute_gap=False, max_iter=190, tol=1e-11, seed=42)
            p_cnt = 2 * l1d * l2d
            rec_ph = {
                "regime": label,
                "P": p_cnt,
                "chi": chi_diag,
                "ed_half_cut_entropy": float(edd["half_cut_entropy"]),
                "ed_mean_flux": float(edd["mean_flux"]),
            }
            for mode_name, mode_id in [("mps", 0), ("camps_id", 1), ("camps_flux", 2)]:
                rd = md.run_camps(
                    chi_max=chi_diag,
                    n_sweeps=sweeps_bm,
                    mode=mode_id,
                    polish_sweeps=2,
                    seed=77,
                    n_trials=trials_bm,
                    compute_variance=True,
                )
                rec_ph[mode_name] = {
                    "energy_err_per_spin": abs(float(rd["energy"]) - float(edd["energy"])) / p_cnt,
                    "variance_per_spin": float(rd["energy_variance"]) / p_cnt,
                    "mps_half_cut_entropy": float(rd["half_cut_entropy"]),
                    "entanglement_reduction": 1.0
                    - float(rd["half_cut_entropy"]) / max(1e-12, float(edd["half_cut_entropy"])),
                }
            phase_mode_comparison.append(rec_ph)
    else:
        py_tracemalloc_mb = {}

    target_tol = 5e-4
    summary_7metrics = {
        "target_energy_err_per_spin": target_tol,
        "req_chi_mps": _req_chi_for_tol(
            [{"chi": r["chi"], "err": r["mps"]["energy_err_per_spin"]} for r in chi_benchmark_neel], "err", target_tol
        ),
        "req_chi_camps_id": _req_chi_for_tol(
            [{"chi": r["chi"], "err": r["camps_id"]["energy_err_per_spin"]} for r in chi_benchmark_neel],
            "err",
            target_tol,
        ),
        "req_chi_camps_flux": _req_chi_for_tol(
            [{"chi": r["chi"], "err": r["camps_flux"]["energy_err_per_spin"]} for r in chi_benchmark_neel],
            "err",
            target_tol,
        ),
        "python_tracemalloc_peak_mb_p12_chi16": py_tracemalloc_mb,
    }

    # =========================================================================
    # 2. 18-Spin (3x3 Cylinder) Field-Direction Anisotropy (B || a vs B || c*),
    #    Dynamical S(q_Neel, omega; B_a), and Independent vs Bidirectional STM
    # =========================================================================
    w_grid = np.linspace(0.0, 2.4, 161)
    scan_18_a = []
    scan_18_c = []
    dynamical_sqw_18 = {"omegas": [round(float(x), 4) for x in w_grid], "curves": []}

    if HAS_CPP:
        b_mats_a = np.vstack([field_cryst_to_cubic(bm, theta_deg=90.0, phi_deg=0.0) for bm in b_grid_18])
        b_mats_c = np.vstack([field_cryst_to_cubic(bm, theta_deg=0.0, phi_deg=0.0) for bm in b_grid_18])

        # Independent (coop_rounds=0) vs Bidirectional cooperative (coop_rounds=1) STM scan on 3x3
        stm18_indep = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_a, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_scan_18, n_sweeps=sweeps_bm,
            mode=1, polish_sweeps=2, n_trials=trials_bm, coop_rounds=0,
            compute_variance=True, compute_gap=False, compute_magic=False, seed=310,
        )
        stm18_coop = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_a, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_scan_18, n_sweeps=sweeps_bm,
            mode=1, polish_sweeps=2, n_trials=trials_bm, coop_rounds=1,
            compute_variance=True, compute_gap=True, compute_magic=True, magic_samples=magic_samples, seed=310,
        )
        stm18_c_coop = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_c, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_scan_18, n_sweeps=sweeps_bm,
            mode=1, polish_sweeps=2, n_trials=trials_bm, coop_rounds=1,
            compute_variance=True, compute_gap=True, compute_magic=True, magic_samples=magic_samples, seed=410,
        )

        ed0_cache = None
        for idx_b, bm in enumerate(b_grid_18):
            # In-plane B || a
            m_a = cpp.JKGammaJ3CampsCpp(3, 3, J_N, K_N, G_N, J3_N, b_mats_a[idx_b], g_aniso, 1.0, False, True)
            ed_a = m_a.exact_lanczos_ed(compute_gap=True, max_iter=200, tol=1e-11, seed=42 + idx_b)
            if idx_b == 0:
                ed0_cache = ed_a
            dsf = m_a.dynamical_structure_factor_ed(
                w_grid, pattern_id=0, eta=0.045, n_krylov=90, max_iter=190, tol=1e-11, seed=42 + idx_b
            )
            sqw_arr = np.asarray(dsf["sqw"], dtype=np.float64)
            peak_idx = int(np.argmax(sqw_arr))
            dynamical_sqw_18["curves"].append(
                {
                    "B_a": round(bm, 4),
                    "peak_omega": round(float(w_grid[peak_idx]), 4),
                    "peak_sqw": round(float(sqw_arr[peak_idx]), 5),
                    "static_sum_rule": round(float(dsf["static_sum_rule"]), 5),
                    "sqw": [round(float(v), 5) for v in sqw_arr],
                }
            )
            rc_a = stm18_coop["results"][idx_b]
            ri_a = stm18_indep["results"][idx_b]
            scan_18_a.append(
                {
                    "B": round(bm, 4),
                    "ed_energy_per_spin": float(ed_a["energy_per_spin"]),
                    "camps_energy_per_spin": float(rc_a["energy_per_spin"]),
                    "indep_energy_per_spin": float(ri_a["energy_per_spin"]),
                    "energy_err_per_spin": abs(float(rc_a["energy"]) - float(ed_a["energy"])) / 18.0,
                    "variance_per_spin": float(rc_a["energy_variance"]) / 18.0,
                    "ed_gap": float(ed_a["gap"]),
                    "camps_gap": float(rc_a["gap"]),
                    "ed_m_neel": float(ed_a["m_neel"]),
                    "camps_m_neel": float(rc_a["m_neel"]),
                    "ed_s_neel_conn": float(ed_a["s_neel_conn"]),
                    "camps_s_neel_conn": float(rc_a["s_neel_conn"]),
                    "ed_mag_parallel": float(ed_a["mag_parallel"]),
                    "camps_mag_parallel": float(rc_a["mag_parallel"]),
                    "ed_mean_flux": float(ed_a["mean_flux"]),
                    "ed_nn_flux_corr": float(ed_a["nn_flux_corr"]),
                    "ed_half_cut_entropy": float(ed_a["half_cut_entropy"]),
                    "camps_half_cut_entropy": float(rc_a["half_cut_entropy"]),
                    "camps_magic_m2": float(rc_a["magic_m2"]),
                }
            )

            # Out-of-plane B || c*
            if idx_b == 0 and ed0_cache is not None:
                ed_c = ed0_cache
            else:
                m_c = cpp.JKGammaJ3CampsCpp(3, 3, J_N, K_N, G_N, J3_N, b_mats_c[idx_b], g_aniso, 1.0, False, True)
                ed_c = m_c.exact_lanczos_ed(compute_gap=True, max_iter=200, tol=1e-11, seed=92 + idx_b)
            rc_c = stm18_c_coop["results"][idx_b]
            scan_18_c.append(
                {
                    "B": round(bm, 4),
                    "ed_energy_per_spin": float(ed_c["energy_per_spin"]),
                    "camps_energy_per_spin": float(rc_c["energy_per_spin"]),
                    "energy_err_per_spin": abs(float(rc_c["energy"]) - float(ed_c["energy"])) / 18.0,
                    "ed_gap": float(ed_c["gap"]),
                    "camps_gap": float(rc_c["gap"]),
                    "ed_m_neel": float(ed_c["m_neel"]),
                    "camps_m_neel": float(rc_c["m_neel"]),
                    "ed_mag_parallel": float(ed_c["mag_parallel"]),
                    "ed_half_cut_entropy": float(ed_c["half_cut_entropy"]),
                    "camps_half_cut_entropy": float(rc_c["half_cut_entropy"]),
                    "camps_magic_m2": float(rc_c["magic_m2"]),
                }
            )
            print(
                f"  [3x3 P=18] B={bm:.2f} | B||a: mN={ed_a['m_neel']:.4f} (CAMPS {rc_a['m_neel']:.4f}), "
                f"gap={ed_a['gap']:.4f} (CAMPS {rc_a['gap']:.4f}), dE/P={scan_18_a[-1]['energy_err_per_spin']:.2e} | "
                f"B||c*: mN={ed_c['m_neel']:.4f}, gap={ed_c['gap']:.4f}",
                flush=True,
            )

        summary_7metrics["stm_18_coop_improvements"] = int(stm18_coop["coop_improvements"])
        summary_7metrics["stm_18_max_coop_energy_gain_per_spin"] = float(
            np.max((stm18_indep["energies"] - stm18_coop["energies"]) / 18.0)
        )

    # =========================================================================
    # 3. 16-Spin (4x2 Zigzag-Commensurate Cylinder) Exact Lanczos ED vs CAMPS
    # =========================================================================
    scan_16_zz = []
    if HAS_CPP:
        b_mats_16 = np.vstack([field_cryst_to_cubic(bm, theta_deg=90.0, phi_deg=0.0) for bm in b_grid_16])
        stm16_coop = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=4, l2=2, J=J_Z, K=K_Z, Gamma=G_Z, J3=J3_Z, B_fields=b_mats_16, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_scan_18, n_sweeps=sweeps_bm,
            mode=1, polish_sweeps=2, n_trials=trials_bm, coop_rounds=1,
            compute_variance=True, compute_gap=True, compute_magic=True, magic_samples=magic_samples, seed=510,
        )
        for idx_b, bm in enumerate(b_grid_16):
            m16 = cpp.JKGammaJ3CampsCpp(4, 2, J_Z, K_Z, G_Z, J3_Z, b_mats_16[idx_b], g_aniso, 1.0, False, True)
            ed16 = m16.exact_lanczos_ed(compute_gap=True, max_iter=200, tol=1e-11, seed=62 + idx_b)
            rc16 = stm16_coop["results"][idx_b]
            scan_16_zz.append(
                {
                    "B_a": round(bm, 4),
                    "ed_energy_per_spin": float(ed16["energy_per_spin"]),
                    "camps_energy_per_spin": float(rc16["energy_per_spin"]),
                    "energy_err_per_spin": abs(float(rc16["energy"]) - float(ed16["energy"])) / 16.0,
                    "ed_gap": float(ed16["gap"]),
                    "camps_gap": float(rc16["gap"]),
                    "ed_m_zigzag": float(ed16["m_zigzag"]),
                    "camps_m_zigzag": float(rc16["m_zigzag"]),
                    "ed_s_zigzag_conn": float(ed16["s_zigzag_conn_max"]),
                    "ed_s_neel_conn": float(ed16["s_neel_conn"]),
                    "ed_mean_flux": float(ed16["mean_flux"]),
                    "camps_mean_flux": float(rc16["mean_flux"]),
                    "ed_nn_flux_corr": float(ed16["nn_flux_corr"]),
                    "camps_nn_flux_corr": float(rc16["nn_flux_corr"]),
                    "ed_half_cut_entropy": float(ed16["half_cut_entropy"]),
                    "camps_half_cut_entropy": float(rc16["half_cut_entropy"]),
                    "camps_magic_m2": float(rc16["magic_m2"]),
                }
            )
            print(
                f"  [4x2 P=16 Zigzag] B_a={bm:.2f} | mZZ={ed16['m_zigzag']:.4f} (CAMPS {rc16['m_zigzag']:.4f}) | "
                f"gap={ed16['gap']:.4f} | <WW>={ed16['nn_flux_corr']:.4f} (CAMPS {rc16['nn_flux_corr']:.4f}) | "
                f"dE/P={scan_16_zz[-1]['energy_err_per_spin']:.2e}",
                flush=True,
            )

    # =========================================================================
    # 4. Milestone 2: Beyond-ED 30-Spin (5x3, 2^30 Néel+Kitaev) & 32-Spin
    #    (4x4, 2^32 Zigzag-Commensurate) Cylinders via Bidirectional kamestm
    # =========================================================================
    scan_30_neel = []
    scan_32_zigzag = []
    if HAS_CPP:
        b_mats_cyl = np.vstack([field_cryst_to_cubic(bm, theta_deg=90.0, phi_deg=0.0) for bm in b_grid_cyl])

        # 30-Spin (5x3 cylinder, P = 30): Independent vs Bidirectional cooperative CAMPS + MPS baseline
        t30 = time.perf_counter()
        stm30_mps = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=5, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_cyl, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_cyl, n_sweeps=sweeps_cyl,
            mode=0, polish_sweeps=2, n_trials=max(1, trials_cyl - 1), coop_rounds=1,
            compute_variance=True, compute_gap=False, compute_magic=False, seed=710,
        )
        stm30_indep = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=5, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_cyl, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_cyl, n_sweeps=sweeps_cyl,
            mode=1, polish_sweeps=2, n_trials=trials_cyl, coop_rounds=0,
            compute_variance=False, compute_gap=False, compute_magic=False, seed=810,
        )
        stm30_coop = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=5, l2=3, J=J_N, K=K_N, Gamma=G_N, J3=J3_N, B_fields=b_mats_cyl, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_cyl, n_sweeps=sweeps_cyl,
            mode=1, polish_sweeps=2, n_trials=trials_cyl, coop_rounds=1,
            compute_variance=True, compute_gap=(not quick), compute_magic=True,
            magic_samples=magic_samples, seed=810,
        )
        dt30 = time.perf_counter() - t30
        for idx_b, bm in enumerate(b_grid_cyl):
            rc30 = stm30_coop["results"][idx_b]
            ri30 = stm30_indep["results"][idx_b]
            rm30 = stm30_mps["results"][idx_b]
            scan_30_neel.append(
                {
                    "B_a": round(bm, 4),
                    "camps_energy_per_spin": float(rc30["energy_per_spin"]),
                    "indep_energy_per_spin": float(ri30["energy_per_spin"]),
                    "mps_energy_per_spin": float(rm30["energy_per_spin"]),
                    "camps_variance_per_spin": float(rc30["energy_variance"]) / 30.0,
                    "mps_variance_per_spin": float(rm30["energy_variance"]) / 30.0,
                    "m_neel": float(rc30["m_neel"]),
                    "s_neel_conn": float(rc30["s_neel_conn"]),
                    "s_zigzag_conn_max": float(rc30["s_zigzag_conn_max"]),
                    "mag_parallel": float(rc30["mag_parallel"]),
                    "mean_flux": float(rc30["mean_flux"]),
                    "nn_flux_corr": float(rc30["nn_flux_corr"]),
                    "mps_half_cut_entropy_raw": float(rm30["half_cut_entropy"]),
                    "camps_half_cut_entropy": float(rc30["half_cut_entropy"]),
                    "camps_gap": float(rc30["gap"]) if (not quick) else None,
                    "magic_m2": float(rc30["magic_m2"]),
                }
            )
        print(
            f"  [5x3 P=30 dim=2^30] completed in {dt30:.2f}s | stm_commits={stm30_coop['stm_commits']}, "
            f"coop_improvements={stm30_coop['coop_improvements']} | "
            f"m_Neel(B=0 -> {b_grid_cyl[-1]:.2f}): {scan_30_neel[0]['m_neel']:.4f} -> {scan_30_neel[-1]['m_neel']:.4f}",
            flush=True,
        )
        summary_7metrics["stm_30_coop_improvements"] = int(stm30_coop["coop_improvements"])
        summary_7metrics["stm_30_max_coop_energy_gain_per_spin"] = float(
            np.max((stm30_indep["energies"] - stm30_coop["energies"]) / 30.0)
        )
        summary_7metrics["stm_30_wall_s"] = round(float(stm30_coop["wall_time_s"]), 3)

        # 32-Spin (4x4 cylinder, P = 32, zigzag-commensurate!): Bidirectional cooperative CAMPS
        t32 = time.perf_counter()
        stm32_indep = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=4, l2=4, J=J_Z, K=K_Z, Gamma=G_Z, J3=J3_Z, B_fields=b_mats_cyl, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_cyl, n_sweeps=sweeps_cyl,
            mode=1, polish_sweeps=2, n_trials=trials_cyl, coop_rounds=0,
            compute_variance=False, compute_gap=False, compute_magic=False, seed=910,
        )
        stm32_coop = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=4, l2=4, J=J_Z, K=K_Z, Gamma=G_Z, J3=J3_Z, B_fields=b_mats_cyl, g_tensor=g_aniso,
            mu_b=1.0, periodic_x=False, periodic_y=True, chi_max=chi_cyl, n_sweeps=sweeps_cyl,
            mode=1, polish_sweeps=2, n_trials=trials_cyl, coop_rounds=1,
            compute_variance=True, compute_gap=False, compute_magic=True,
            magic_samples=magic_samples, seed=910,
        )
        dt32 = time.perf_counter() - t32
        for idx_b, bm in enumerate(b_grid_cyl):
            rc32 = stm32_coop["results"][idx_b]
            ri32 = stm32_indep["results"][idx_b]
            scan_32_zigzag.append(
                {
                    "B_a": round(bm, 4),
                    "camps_energy_per_spin": float(rc32["energy_per_spin"]),
                    "indep_energy_per_spin": float(ri32["energy_per_spin"]),
                    "camps_variance_per_spin": float(rc32["energy_variance"]) / 32.0,
                    "m_zigzag": float(rc32["m_zigzag"]),
                    "s_zigzag_conn_max": float(rc32["s_zigzag_conn_max"]),
                    "s_neel_conn": float(rc32["s_neel_conn"]),
                    "mag_parallel": float(rc32["mag_parallel"]),
                    "mean_flux": float(rc32["mean_flux"]),
                    "nn_flux_corr": float(rc32["nn_flux_corr"]),
                    "camps_half_cut_entropy": float(rc32["half_cut_entropy"]),
                    "magic_m2": float(rc32["magic_m2"]),
                }
            )
        print(
            f"  [4x4 P=32 dim=2^32] completed in {dt32:.2f}s | stm_commits={stm32_coop['stm_commits']}, "
            f"coop_improvements={stm32_coop['coop_improvements']} | "
            f"m_zigzag(B=0 -> {b_grid_cyl[-1]:.2f}): {scan_32_zigzag[0]['m_zigzag']:.4f} -> {scan_32_zigzag[-1]['m_zigzag']:.4f}, "
            f"<WW>: {scan_32_zigzag[0]['nn_flux_corr']:.4f} -> {scan_32_zigzag[-1]['nn_flux_corr']:.4f}",
            flush=True,
        )
        summary_7metrics["stm_32_coop_improvements"] = int(stm32_coop["coop_improvements"])
        summary_7metrics["stm_32_max_coop_energy_gain_per_spin"] = float(
            np.max((stm32_indep["energies"] - stm32_coop["energies"]) / 32.0)
        )
        summary_7metrics["stm_32_wall_s"] = round(float(stm32_coop["wall_time_s"]), 3)
        cpp.kame_pool_trim()

    total_wall_s = round(time.perf_counter() - t_all, 2)
    return {
        "parameters": {
            "neel_regime": {"J": J_N, "K": K_N, "Gamma": G_N, "J3": J3_N},
            "zigzag_regime": {"J": J_Z, "K": K_Z, "Gamma": G_Z, "J3": J3_Z},
            "g_ab": 2.3,
            "g_c": 1.4,
            "chi_scan_18": chi_scan_18,
            "chi_cyl": chi_cyl,
        },
        "total_wall_s": total_wall_s,
        "summary_7metrics": summary_7metrics,
        "chi_benchmark_neel_18": chi_benchmark_neel,
        "phase_mode_comparison": phase_mode_comparison,
        "scan_18_inplane_a": scan_18_a,
        "scan_18_outofplane_c": scan_18_c,
        "dynamical_sqw_18": dynamical_sqw_18,
        "scan_16_zigzag": scan_16_zz,
        "scan_30_neel": scan_30_neel,
        "scan_32_zigzag": scan_32_zigzag,
    }


def render_png(data: dict, out_png: pathlib.Path) -> None:
    W, H = 1320, 860
    chi_cyl = int(data["parameters"]["chi_cyl"])
    tot_s = float(data["total_wall_s"])
    chi_bm = data["chi_benchmark_neel_18"]
    s18a = data["scan_18_inplane_a"]
    s18c = data["scan_18_outofplane_c"]
    s16z = data["scan_16_zigzag"]
    dsqw = data["dynamical_sqw_18"]
    s30 = data["scan_30_neel"]
    s32 = data["scan_32_zigzag"]
    m7 = data["summary_7metrics"]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; '
        'background:#f8fafc;">'
    ]

    # Top banner
    svg.append(
        '<text x="20" y="28" fill="#0f172a" font-size="15.2" font-weight="800">'
        'Equipoise CAMPS Extension: Magnetic-Field Response of Antiferromagnetic J–K–Γ–J₃ Honeycomb Models (S = σ/2, K &gt; 0)'
        "</text>"
    )
    svg.append(
        f'<text x="20" y="45" fill="#475569" font-size="10.6">'
        f'Uniaxial g_ab = 2.3, g_c* = 1.4 | Exact 2¹⁶–2¹⁸ Lanczos ED &amp; S(q, ω; B) validation + '
        f'30-spin (5×3, 2³⁰) &amp; 32-spin (4×4, 2³²) kamestm/kamepoolalloc cylinders (χ = {chi_cyl}, total {tot_s:.0f} s)'
        "</text>"
    )

    panels = [
        (
            16,
            56,
            636,
            390,
            "(a) 7-Metric MPS vs 3-Mode CAMPS Validation (3×3 Cylinder, P = 18 vs 2¹⁸ Lanczos ED)",
            "Néel + AFM Kitaev (J = +0.40, K = 1.0, Γ = 0.15, J₃ = 0.10, tilted B = 0.20): energy error |ΔE|/P &amp; variance σ_H²/P",
        ),
        (
            668,
            56,
            636,
            390,
            "(b) Stiff Static AFM Order vs Field-Sensitive Excitation Gap &amp; Flux Correlations",
            "Normalized order m(B)/m(0) (left axis) vs gap Δ(B) = E₁ − E₀ &amp; ⟨W_p W_{p'}⟩(B) (right axis) on 18- &amp; 16-spin cylinders",
        ),
        (
            16,
            458,
            636,
            388,
            "(c) Zero-Temperature Dynamical Spin Structure Factor S(q_Néel, ω; B_a) (3×3, P = 18)",
            "Exact Lanczos continued-fraction spectra (η = 0.045): low-energy excitation softening &amp; splitting under in-plane B || a",
        ),
        (
            668,
            458,
            636,
            388,
            f"(d) Beyond-ED 30-Spin (5×3, 2³⁰) &amp; 32-Spin (4×4, 2³²) Cylinders (Bidirectional kamestm, χ = {chi_cyl})",
            "Néel m_N(B_a) (5×3) &amp; zigzag m_ZZ(B_a), 5×|⟨W_p⟩| (4×4) alongside post-Clifford S_EE(Φ) and TV = 0 magic M₂(B_a)",
        ),
    ]
    for px, py, pw, ph, title_s, sub_s in panels:
        svg.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{px + 14}" y="{py + 22}" fill="#0f172a" font-size="12.2" font-weight="700">{title_s}</text>')
        svg.append(f'<text x="{px + 14}" y="{py + 38}" fill="#475569" font-size="9.6">{sub_s}</text>')
        svg.append(
            f'<line x1="{px + 12}" y1="{py + 46}" x2="{px + pw - 12}" y2="{py + 46}" stroke="#e2e8f0" stroke-width="1"/>'
        )

    # ================= PANEL (a): Bond-Dimension Scaling + 7-Metric Table =================
    if chi_bm:
        ax0, ay0, aw, ah = 74.0, 118.0, 290.0, 265.0
        chi_min = min(int(r["chi"]) for r in chi_bm)
        chi_max_v = max(int(r["chi"]) for r in chi_bm)
        lmin, lmax = -5.0, -1.2

        def map_pa(cv: float, val: float) -> tuple[float, float]:
            lv = max(lmin, min(lmax, math.log10(max(1e-15, val))))
            xx = ax0 + ((cv - chi_min) / max(1.0, float(chi_max_v - chi_min))) * aw
            yy = ay0 + ah - ((lv - lmin) / (lmax - lmin)) * ah
            return xx, yy

        for ey in (-5, -4, -3, -2):
            _, yy = map_pa(chi_min, 10.0 ** ey)
            svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(
                f'<text x="{ax0 - 34:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.0">10<tspan dy="-3.5" font-size="7.0">{ey}</tspan></text>'
            )
        for r in chi_bm:
            cv = int(r["chi"])
            xx, _ = map_pa(cv, 1e-3)
            svg.append(f'<line x1="{xx:.1f}" y1="{ay0 + ah}" x2="{xx:.1f}" y2="{ay0 + ah + 4}" stroke="#475569" stroke-width="1"/>')
            svg.append(f'<text x="{xx - 5:.1f}" y="{ay0 + ah + 15:.1f}" fill="#475569" font-size="9.2">{cv}</text>')

        svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
        svg.append(
            f'<text x="{ax0 + 78:.1f}" y="{ay0 + ah + 32:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">MPS / CAMPS bond dimension χ</text>'
        )
        svg.append(
            f'<text x="{ax0 - 46:.1f}" y="{ay0 + 178:.1f}" fill="#1e293b" font-size="9.8" font-weight="600" '
            f'transform="rotate(-90 {ax0 - 46:.1f} {ay0 + 178:.1f})">|E − E_ED|/P (solid) &amp; σ_H²/P (dashed)</text>'
        )

        series_pa = [
            ("mps", "energy_err_per_spin", "#dc2626", "", 2.1, "MPS (C = I) |ΔE|/P"),
            ("camps_flux", "energy_err_per_spin", "#d97706", "", 2.0, "CAMPS (C₀ = C_flux) |ΔE|/P"),
            ("camps_id", "energy_err_per_spin", "#4f46e5", "", 2.4, "CAMPS (C₀ = I) |ΔE|/P"),
            ("mps", "variance_per_spin", "#ef4444", "4 3", 1.5, "MPS σ_H²/P"),
            ("camps_id", "variance_per_spin", "#6366f1", "4 3", 1.7, "CAMPS (C₀ = I) σ_H²/P"),
        ]
        for m_key, f_key, col, dash, sw_w, _ in series_pa:
            pts = [map_pa(float(r["chi"]), float(r[m_key][f_key])) for r in chi_bm]
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw_w}"{d_attr} points="{p_str}"/>')
            for x, y in pts:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="{col}"/>')

        # Right-side 7-metric summary card inside Panel (a)
        tx0, ty0, tw, th = 378.0, 114.0, 260.0, 312.0
        svg.append(
            f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="{th}" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{tx0 + 10}" y="{ty0 + 18}" fill="#0f172a" font-size="10.0" font-weight="700">7-Metric Summary (χ = {chi_max_v}, 3×3 Néel)</text>'
        )
        last_r = chi_bm[-1]
        lines_card = [
            (
                "1. Energy |ΔE|/P",
                f"MPS {last_r['mps']['energy_err_per_spin']:.2e} → CAMPS {last_r['camps_id']['energy_err_per_spin']:.2e}",
                "#4f46e5",
            ),
            (
                "2. Variance σ_H²/P",
                f"MPS {last_r['mps']['variance_per_spin']:.2e} → CAMPS {last_r['camps_id']['variance_per_spin']:.2e}",
                "#0f766e",
            ),
            (
                "3. Req. χ (≤5e-4)",
                f"MPS: {m7.get('req_chi_mps') or ('>' + str(chi_max_v))} | CAMPS(I): {m7.get('req_chi_camps_id')}",
                "#0f172a",
            ),
            (
                "4. Wall time (3 trials)",
                f"MPS {last_r['mps']['time_s']:.2f}s | CAMPS {last_r['camps_id']['time_s']:.2f}s",
                "#334155",
            ),
            (
                "5. Pool / Py memory",
                f"C++ {last_r['camps_id']['pool_reserved_mb']:.0f}MB | Py12 {m7.get('python_tracemalloc_peak_mb_p12_chi16', {}).get('camps_id', 0):.1f}MB",
                "#334155",
            ),
            (
                "6. Half-cut S_EE",
                f"ED {last_r['s_ed_half']:.2f} → Φ {last_r['camps_id']['mps_half_cut_entropy']:.2f} (−{100*last_r['camps_id']['entanglement_reduction']:.0f}%)",
                "#0369a1",
            ),
            (
                "7. STM continuation",
                f"P=30 impr: {m7.get('stm_30_coop_improvements', 0)}, P=32: {m7.get('stm_32_coop_improvements', 0)}",
                "#7c3aed",
            ),
        ]
        for idx_l, (k_lbl, v_lbl, v_col) in enumerate(lines_card):
            yy = ty0 + 38 + idx_l * 31
            svg.append(f'<text x="{tx0 + 10}" y="{yy}" fill="#475569" font-size="8.6" font-weight="600">{k_lbl}</text>')
            svg.append(f'<text x="{tx0 + 10}" y="{yy + 13}" fill="{v_col}" font-size="8.9" font-weight="700">{v_lbl}</text>')

        # Legend at bottom of card
        ly_base = ty0 + 258
        for idx_s, (_, _, col, dash, sw_w, lbl) in enumerate(series_pa[:3]):
            ly = ly_base + idx_s * 15
            svg.append(f'<line x1="{tx0 + 10}" y1="{ly - 3}" x2="{tx0 + 28}" y2="{ly - 3}" stroke="{col}" stroke-width="{sw_w}"/>')
            svg.append(f'<text x="{tx0 + 34}" y="{ly}" fill="#1e293b" font-size="8.5">{lbl}</text>')

    # ================= PANEL (b): Stiff AFM Order vs Gap & Plaquette Correlation =================
    if s18a and s16z:
        bx0, by0, bw, bh = 718.0, 118.0, 528.0, 248.0
        b_max = max(max(float(r["B"]) for r in s18a), max(float(r["B_a"]) for r in s16z))
        # Left axis: normalized order m(B) / m(0) in [0.70, 1.15]
        m_min, m_max = 0.70, 1.15
        # Right axis: gap Delta(B) & <W_p W_{p'}>(B) in [0.00, 0.20]
        g_min, g_max = 0.00, 0.20

        def map_pb_left(bv: float, mv: float) -> tuple[float, float]:
            xx = bx0 + (bv / max(1e-9, b_max)) * bw
            yy = by0 + bh - ((max(m_min, min(m_max, mv)) - m_min) / (m_max - m_min)) * bh
            return xx, yy

        def map_pb_right(bv: float, gv: float) -> tuple[float, float]:
            xx = bx0 + (bv / max(1e-9, b_max)) * bw
            yy = by0 + bh - ((max(g_min, min(g_max, gv)) - g_min) / (g_max - g_min)) * bh
            return xx, yy

        for mv_t in (0.75, 0.85, 0.95, 1.00, 1.05, 1.15):
            _, yy = map_pb_left(0.0, mv_t)
            st_c = "#cbd5e1" if abs(mv_t - 1.0) < 1e-6 else "#f1f5f9"
            svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="{st_c}" stroke-width="1"/>')
            svg.append(f'<text x="{bx0 - 30:.1f}" y="{yy + 3.2:.1f}" fill="#1e293b" font-size="8.8">{mv_t:.2f}</text>')

        for gv_t in (0.00, 0.05, 0.10, 0.15, 0.20):
            _, yy = map_pb_right(0.0, gv_t)
            svg.append(f'<text x="{bx0 + bw + 6:.1f}" y="{yy + 3.2:.1f}" fill="#be123c" font-size="8.8">{gv_t:.2f}</text>')

        for xv in (0.0, 0.08, 0.16, 0.24, 0.32, 0.40):
            if xv > b_max + 0.01:
                continue
            xx, _ = map_pb_left(xv, 1.0)
            svg.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="#475569" stroke-width="1"/>')
            svg.append(f'<text x="{xx - 10:.1f}" y="{by0 + bh + 15:.1f}" fill="#475569" font-size="9.0">{xv:.2f}</text>')

        svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
        svg.append(
            f'<text x="{bx0 + 190:.1f}" y="{by0 + bh + 31:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">External field magnitude B / K</text>'
        )
        svg.append(
            f'<text x="{bx0 - 38:.1f}" y="{by0 + 178:.1f}" fill="#0f172a" font-size="9.6" font-weight="600" '
            f'transform="rotate(-90 {bx0 - 38:.1f} {by0 + 178:.1f})">Normalized order m(B) / m(0)</text>'
        )
        svg.append(
            f'<text x="{bx0 + bw + 44:.1f}" y="{by0 + 188:.1f}" fill="#be123c" font-size="9.6" font-weight="600" '
            f'transform="rotate(-90 {bx0 + bw + 44:.1f} {by0 + 188:.1f})">Gap Δ(B) &amp; flux ⟨W_p W_p\'⟩(B)</text>'
        )

        m0_18a = max(1e-9, float(s18a[0]["ed_m_neel"]))
        m0_18c = max(1e-9, float(s18c[0]["ed_m_neel"]))
        m0_16z = max(1e-9, float(s16z[0]["ed_m_zigzag"]))

        curves_pb = [
            ([(float(r["B"]), float(r["ed_m_neel"]) / m0_18a) for r in s18a], map_pb_left, "#1d4ed8", "", 2.3, "m_N(B||a)/m_N(0) [3×3 ED]"),
            ([(float(r["B"]), float(r["ed_m_neel"]) / m0_18c) for r in s18c], map_pb_left, "#0ea5e9", "", 2.0, "m_N(B||c*)/m_N(0) [3×3 ED]"),
            ([(float(r["B_a"]), float(r["ed_m_zigzag"]) / m0_16z) for r in s16z], map_pb_left, "#059669", "", 2.2, "m_ZZ(B||a)/m_ZZ(0) [4×2 ED]"),
            ([(float(r["B"]), float(r["ed_gap"])) for r in s18a], map_pb_right, "#e11d48", "5 3", 2.1, "Gap Δ_ED(B||a) [3×3 Néel]"),
            ([(float(r["B_a"]), float(r["ed_gap"])) for r in s16z], map_pb_right, "#d97706", "5 3", 2.0, "Gap Δ_ED(B||a) [4×2 Zigzag]"),
            ([(float(r["B_a"]), float(r["ed_nn_flux_corr"])) for r in s16z], map_pb_right, "#7c3aed", "2 2", 2.0, "⟨W_p W_{p'}⟩(B||a) [4×2 Zigzag]"),
        ]
        for xy_list, mapper, col, dash, sw_w, _ in curves_pb:
            pts = [mapper(xv, yv) for xv, yv in xy_list]
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw_w}"{d_attr} points="{p_str}"/>')
            for x, y in pts:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')

        # Overlay CAMPS hollow markers on m_N(B||a) and gap(B||a) to show ED <-> CAMPS agreement
        for r in s18a:
            xm, ym = map_pb_left(float(r["B"]), float(r["camps_m_neel"]) / m0_18a)
            svg.append(f'<circle cx="{xm:.1f}" cy="{ym:.1f}" r="4.0" fill="none" stroke="#1d4ed8" stroke-width="1.3"/>')
            xg, yg = map_pb_right(float(r["B"]), float(r["camps_gap"]))
            svg.append(f'<circle cx="{xg:.1f}" cy="{yg:.1f}" r="4.0" fill="none" stroke="#e11d48" stroke-width="1.3"/>')

        # Two-row compact legend below Panel (b)
        for idx_c, (_, _, col, dash, sw_w, lbl) in enumerate(curves_pb):
            col_i = idx_c % 3
            row_i = idx_c // 3
            lx = bx0 + col_i * 182.0
            ly = by0 + bh + 48.0 + row_i * 15.0
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 18:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="{sw_w}"{d_attr}/>')
            svg.append(f'<text x="{lx + 23:.1f}" y="{ly:.1f}" fill="#1e293b" font-size="8.3">{lbl}</text>')

    # ================= PANEL (c): Dynamical Spin Structure Factor S(q_Neel, omega; B) =================
    if dsqw.get("curves"):
        cx0, cy0, cw, ch = 68.0, 520.0, 562.0, 262.0
        omegas = [float(w) for w in dsqw["omegas"]]
        w_max = max(omegas)
        # Waterfall vertical offset so each field's spectrum & peak shift is crystal clear
        curves_d = dsqw["curves"]
        n_c = len(curves_d)
        max_raw = max(max(float(v) for v in c["sqw"]) for c in curves_d)
        y_step = max(0.35, 0.28 * max_raw)
        max_shifted = max(idx_c * y_step + max(float(v) for v in c["sqw"]) for idx_c, c in enumerate(curves_d))
        y_top = 1.12 * max_shifted

        def map_pc(wv: float, sv: float) -> tuple[float, float]:
            xx = cx0 + (wv / max(1e-9, w_max)) * cw
            yy = cy0 + ch - (min(y_top, max(0.0, sv)) / max(1e-9, y_top)) * ch
            return xx, yy

        for xv in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4):
            if xv > w_max + 0.01:
                continue
            xx, _ = map_pc(xv, 0.0)
            svg.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0 + ch}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(f'<text x="{xx - 8:.1f}" y="{cy0 + ch + 15:.1f}" fill="#475569" font-size="9.0">{xv:.1f}</text>')

        svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
        svg.append(
            f'<text x="{cx0 + 205:.1f}" y="{cy0 + ch + 32:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">Excitation frequency ω / K</text>'
        )
        svg.append(
            f'<text x="{cx0 - 40:.1f}" y="{cy0 + 196:.1f}" fill="#1e293b" font-size="9.6" font-weight="600" '
            f'transform="rotate(-90 {cx0 - 40:.1f} {cy0 + 196:.1f})">S_conn(q_Néel, ω; B_a) (offset by field)</text>'
        )

        palette_c = ["#0f172a", "#1d4ed8", "#0284c7", "#0d9488", "#d97706", "#e11d48"]
        for idx_c, c_rec in enumerate(curves_d):
            base_off = idx_c * y_step
            col = palette_c[idx_c % len(palette_c)]
            _, y_base = map_pc(0.0, base_off)
            svg.append(
                f'<line x1="{cx0}" y1="{y_base:.1f}" x2="{cx0 + cw}" y2="{y_base:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3" stroke-width="0.9"/>'
            )
            pts = [map_pc(omegas[i], base_off + float(c_rec["sqw"][i])) for i in range(len(omegas))]
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0" points="{p_str}"/>')
            # Mark peak omega
            xp, yp = map_pc(float(c_rec["peak_omega"]), base_off + float(c_rec["peak_sqw"]))
            svg.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="2.8" fill="{col}"/>')
            svg.append(
                f'<text x="{cx0 + cw - 178:.1f}" y="{y_base - 4:.1f}" fill="{col}" font-size="8.6" font-weight="700">'
                f'B_a = {c_rec["B_a"]:.2f} (ω_pk = {c_rec["peak_omega"]:.2f}, ∫S = {c_rec["static_sum_rule"]:.2f})</text>'
            )

    # ================= PANEL (d): 30-Spin (5x3) & 32-Spin (4x4) Cylinders =================
    if s30 and s32:
        dx0, dy0, dw, dh = 718.0, 520.0, 528.0, 248.0
        b_max_d = max(float(r["B_a"]) for r in s30)
        # Left axis: order parameters m_N, m_ZZ & |<W_p W_{p'}>| in [0.00, 0.56]
        yl_min, yl_max = 0.00, 0.56
        # Right axis: Post-Clifford S_EE & 2 * M_2 / P in [0.0, 2.0]
        yr_min, yr_max = 0.00, 2.00

        def map_pd_l(bv: float, yv: float) -> tuple[float, float]:
            xx = dx0 + (bv / max(1e-9, b_max_d)) * dw
            yy = dy0 + dh - ((max(yl_min, min(yl_max, yv)) - yl_min) / (yl_max - yl_min)) * dh
            return xx, yy

        def map_pd_r(bv: float, yv: float) -> tuple[float, float]:
            xx = dx0 + (bv / max(1e-9, b_max_d)) * dw
            yy = dy0 + dh - ((max(yr_min, min(yr_max, yv)) - yr_min) / (yr_max - yr_min)) * dh
            return xx, yy

        for yt in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            _, yy = map_pd_l(0.0, yt)
            svg.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(f'<text x="{dx0 - 26:.1f}" y="{yy + 3.2:.1f}" fill="#0f172a" font-size="8.8">{yt:.1f}</text>')

        for yt in (0.0, 0.5, 1.0, 1.5, 2.0):
            _, yy = map_pd_r(0.0, yt)
            svg.append(f'<text x="{dx0 + dw + 6:.1f}" y="{yy + 3.2:.1f}" fill="#6d28d9" font-size="8.8">{yt:.1f}</text>')

        for xv in (0.0, 0.08, 0.16, 0.24, 0.32, 0.40):
            if xv > b_max_d + 0.01:
                continue
            xx, _ = map_pd_l(xv, 0.0)
            svg.append(f'<line x1="{xx:.1f}" y1="{dy0 + dh}" x2="{xx:.1f}" y2="{dy0 + dh + 4}" stroke="#475569" stroke-width="1"/>')
            svg.append(f'<text x="{xx - 10:.1f}" y="{dy0 + dh + 15:.1f}" fill="#475569" font-size="9.0">{xv:.2f}</text>')

        svg.append(f'<rect x="{dx0}" y="{dy0}" width="{dw}" height="{dh}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
        svg.append(
            f'<text x="{dx0 + 182:.1f}" y="{dy0 + dh + 31:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">In-plane magnetic field B_a / K</text>'
        )
        svg.append(
            f'<text x="{dx0 - 36:.1f}" y="{dy0 + 188:.1f}" fill="#0f172a" font-size="9.5" font-weight="600" '
            f'transform="rotate(-90 {dx0 - 36:.1f} {dy0 + 188:.1f})">m_N (5×3), m_ZZ &amp; 5×|⟨W_p⟩| (4×4)</text>'
        )
        svg.append(
            f'<text x="{dx0 + dw + 40:.1f}" y="{dy0 + 188:.1f}" fill="#6d28d9" font-size="9.5" font-weight="600" '
            f'transform="rotate(-90 {dx0 + dw + 40:.1f} {dy0 + 188:.1f})">S_EE(Φ_MPS) &amp; 2×M₂/P</text>'
        )

        curves_pd = [
            ([(float(r["B_a"]), float(r["m_neel"])) for r in s30], map_pd_l, "#1d4ed8", "", 2.4, "5×3 (P=30) m_Néel(B_a)"),
            ([(float(r["B_a"]), float(r["m_zigzag"])) for r in s32], map_pd_l, "#059669", "", 2.3, "4×4 (P=32) m_zigzag(B_a)"),
            ([(float(r["B_a"]), 5.0 * abs(float(r["mean_flux"]))) for r in s32], map_pd_l, "#d97706", "", 2.0, "4×4 (P=32) 5×|⟨W_p⟩(B_a)|"),
            ([(float(r["B_a"]), float(r["camps_half_cut_entropy"])) for r in s30], map_pd_r, "#7c3aed", "5 3", 1.9, "5×3 post-Clifford S_EE(Φ)"),
            ([(float(r["B_a"]), 2.0 * float(r["magic_m2"]) / 30.0) for r in s30], map_pd_r, "#db2777", "2 2", 2.0, "5×3 magic 2×M₂(B_a)/P"),
            ([(float(r["B_a"]), 2.0 * float(r["magic_m2"]) / 32.0) for r in s32], map_pd_r, "#0891b2", "2 2", 1.9, "4×4 magic 2×M₂(B_a)/P"),
        ]
        for xy_list, mapper, col, dash, sw_w, _ in curves_pd:
            pts = [mapper(xv, yv) for xv, yv in xy_list]
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw_w}"{d_attr} points="{p_str}"/>')
            for x, y in pts:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')

        for idx_c, (_, _, col, dash, sw_w, lbl) in enumerate(curves_pd):
            col_i = idx_c % 3
            row_i = idx_c // 3
            lx = dx0 + col_i * 182.0
            ly = dy0 + dh + 48.0 + row_i * 15.0
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 18:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="{sw_w}"{d_attr}/>')
            svg.append(f'<text x="{lx + 23:.1f}" y="{ly:.1f}" fill="#1e293b" font-size="8.3">{lbl}</text>')

    svg.append("</svg>")
    svg_xml = "\n".join(svg)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "kitaev_jkgamma_magnetic_response.svg"
        tmp_svg.write_text(svg_xml, encoding="utf-8")
        if rsvg is not None:
            subprocess.run([rsvg, "-w", "2640", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2640", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast CI smoke test writing to /tmp")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from saved JSON")
    args = parser.parse_args()

    if args.quick:
        tmp_dir = pathlib.Path(tempfile.gettempdir())
        json_path = tmp_dir / "kitaev_jkgamma_magnetic_response_quick.json"
        png_path = tmp_dir / "kitaev_jkgamma_magnetic_response_quick.png"
    else:
        json_path = ROOT / "docs" / "kitaev_jkgamma_magnetic_response_results.json"
        png_path = ROOT / "docs" / "kitaev_jkgamma_magnetic_response.png"

    if args.plot_only and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        data = run_suite(quick=args.quick)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)

    render_png(data, png_path)
    print(f"Wrote {png_path} ({png_path.stat().st_size:,d} bytes)", flush=True)


if __name__ == "__main__":
    main()
