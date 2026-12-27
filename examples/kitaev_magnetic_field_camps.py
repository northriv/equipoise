# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
High-Precision Magnetic-Field Antiferromagnetic Kitaev Honeycomb Phase Diagram & Entanglement/Magic
Decomposition via Clifford-Augmented Matrix Product States (CAMPS), Analytical `C_flux` Disentangling,
`TV = 0` Perfect Pauli Sampling (`M_2`), and `kamestm`/`kamepoolalloc` Bidirectional Continuation:

  H = -sum_{<a,b>_alpha} J_alpha sigma_a^alpha sigma_b^alpha - sum_i h_[111] . sigma_i
  (Antiferromagnetic Kitaev coupling J_x = J_y = J_z = -1, h_[111] = (h, h, h) / sqrt(3);
   equivalently K = +4.0 in spin-1/2 units S^alpha = sigma^alpha / 2 with B = 2 h_[111])

Evaluates across a dense 25-point [111] field grid resolving both quantum phase transitions
(Chiral Non-Abelian Kitaev QSL -> Intermediate Gapless U(1) QSL at h_c1 ~ 0.72 -> [111] Polarized at h_c2 ~ 1.05
in Pauli norm h = |h_[111]| / |J_K|, corresponding to h_spin / K = h / 2 in [0.36, 0.525]):
  1. 3x3 cylinder (P = 18, dim = 262,144): exact 2^18 deflated 2-pass Lanczos ED (E_0, gap Delta_ED,
     <W_p>, <W_p W_{p'}>, m_[111], S_EE) + exact dynamical spin structure factor S_conn(q=0, omega; h)
     + h = 0 exact Majorana benchmark vs Standard MPS, C_flux-MPS, and high-chi CAMPS (chi = 20, 48)
     with exact H^2 energy variance sigma_H^2 / P and TV = 0 Perfect Pauli Sampling magic M_2(h) / P.
  2. Multi-regime bond-dimension scaling (chi = 4 .. 64) at h = 0.00 (Majorana QSL), h = 0.35
     (Chiral QSL), and h = 0.85 (Intermediate Gapless U(1) QSL).
  3. Multi-cylinder beyond-ED finite-size scaling across 4x3 (P = 24, dim = 2^24, chi = 48),
     5x3 (P = 30, dim = 2^30, chi = 48), and 6x3 (P = 36, dim = 2^36 = 6.87e10, chi = 44) cylinders
     using dual-frame (`camps_flux` + `camps_id`) bidirectional `kamestm` adiabatic continuation.

References:
  - X. Li, X. Qian, and M. Qin, Phys. Rev. B (2026) [doi:10.1103/7tdt-kx4l, arXiv:2511.20261].
  - X. Qian, J. Huang, and M. Qin, Phys. Rev. Lett. 133, 170402 (2024) [arXiv:2405.09217].
  - L. Lami and M. Collura, Phys. Rev. Lett. 131, 180401 (2023) [arXiv:2303.04882].
  - Z. Zhu, I. Kimchi, D. N. Sheng, and L. Fu, Phys. Rev. B 97, 241110(R) (2018) [arXiv:1710.07595].
  - M. Gohlke, R. Moessner, and F. Pollmann, Phys. Rev. B 98, 014418 (2018) [arXiv:1804.06811].
  - C. Hickey and S. Trebst, Nat. Commun. 10, 530 (2019) [arXiv:1805.05953].
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CPP_DIR = ROOT / "cpp"
SRC_DIR = ROOT / "src"
for p in (str(SRC_DIR), str(CPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from equipoise import CliffordAugmentedMPS, JKGammaJ3Honeycomb, KitaevMagneticHoneycomb, run_jkgamma_camps  # noqa: E402

try:
    import equipoise_cpp as cpp  # type: ignore[import-not-found]

    HAS_CPP = hasattr(cpp, "JKGammaJ3CampsCpp") and hasattr(cpp, "KitaevMagneticCampsCpp")
except ImportError:
    cpp = None
    HAS_CPP = False


def _b_fields_pauli_to_spin_half(h_grid: list[float]) -> np.ndarray:
    """
    Maps Pauli Zeeman field magnitude `h` (`-h_[111] . sigma_i`, `h_[111] = (h, h, h)/sqrt(3)`)
    to spin-1/2 `B_field` (`-B . S_i = -(B/2) . sigma_i` => `B = 2 * h_[111]`).
    """
    rows = []
    for hv in h_grid:
        bc = 2.0 * float(hv) / math.sqrt(3.0)
        rows.append([bc, bc, bc])
    return np.asarray(rows, dtype=np.float64)


def _central_diff(xs: list[float], ys: list[float]) -> list[float]:
    n = len(xs)
    if n < 2:
        return [0.0] * n
    out = [0.0] * n
    for i in range(n):
        if i == 0:
            dx = max(1e-12, xs[1] - xs[0])
            out[i] = (ys[1] - ys[0]) / dx
        elif i == n - 1:
            dx = max(1e-12, xs[-1] - xs[-2])
            out[i] = (ys[-1] - ys[-2]) / dx
        else:
            dx = max(1e-12, xs[i + 1] - xs[i - 1])
            out[i] = (ys[i + 1] - ys[i - 1]) / dx
    return out


def _dual_frame_scan_stm(
    l1: int,
    l2: int,
    b_fields: np.ndarray,
    *,
    chi_max: int,
    n_sweeps: int,
    polish_sweeps: int,
    n_trials: int,
    coop_rounds: int,
    compute_variance: bool,
    compute_gap: bool,
    compute_magic: bool,
    magic_samples: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """
    Runs bidirectional `kamestm` cooperative field scans in BOTH:
      - `mode = 2` (`camps_flux`, `C_0 = C_flux`, optimal across the low-field Kitaev QSL) and
      - `mode = 1` (`camps_id`, `C_0 = I`, optimal across the intermediate gapless & polarized phases),
    and selects the strict pointwise Rayleigh-Ritz lower-energy variational state at each field `h_i`,
    eliminating metastable hysteresis across `h_c1` and `h_c2`.
    """
    eye3 = np.eye(3, dtype=np.float64)
    t0 = time.perf_counter()
    s_flux = cpp.JKGammaJ3CampsCpp.scan_field_stm(
        l1=l1,
        l2=l2,
        J=0.0,
        K=4.0,
        Gamma=0.0,
        J3=0.0,
        B_fields=b_fields,
        g_tensor=eye3,
        mu_b=1.0,
        periodic_x=False,
        periodic_y=True,
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        mode=2,
        polish_sweeps=polish_sweeps,
        n_trials=n_trials,
        coop_rounds=coop_rounds,
        compute_variance=compute_variance,
        compute_gap=compute_gap,
        compute_magic=compute_magic,
        magic_samples=magic_samples,
        seed=seed,
    )
    s_id = cpp.JKGammaJ3CampsCpp.scan_field_stm(
        l1=l1,
        l2=l2,
        J=0.0,
        K=4.0,
        Gamma=0.0,
        J3=0.0,
        B_fields=b_fields,
        g_tensor=eye3,
        mu_b=1.0,
        periodic_x=False,
        periodic_y=True,
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        mode=1,
        polish_sweeps=polish_sweeps,
        n_trials=n_trials,
        coop_rounds=coop_rounds,
        compute_variance=compute_variance,
        compute_gap=compute_gap,
        compute_magic=compute_magic,
        magic_samples=magic_samples,
        seed=seed + 50021,
    )
    wall_s = time.perf_counter() - t0
    n_h = len(b_fields)
    best_list = []
    flux_wins = 0
    for i in range(n_h):
        rf = dict(s_flux["results"][i])
        ri = dict(s_id["results"][i])
        if float(rf["energy"]) <= float(ri["energy"]):
            rf["winning_frame"] = "camps_flux"
            best_list.append(rf)
            flux_wins += 1
        else:
            ri["winning_frame"] = "camps_id"
            best_list.append(ri)
    meta = {
        "wall_s": round(wall_s, 2),
        "stm_commits": int(s_flux["stm_commits"]) + int(s_id["stm_commits"]),
        "coop_improvements": int(s_flux["coop_improvements"]) + int(s_id["coop_improvements"]),
        "flux_frame_wins": flux_wins,
        "id_frame_wins": n_h - flux_wins,
    }
    return best_list, meta


def run_benchmark_suite(quick: bool = False, save_checkpoint_path: pathlib.Path | None = None) -> dict:
    t_start_all = time.perf_counter()
    if quick:
        h_grid = [0.00, 0.45, 0.85, 1.45]
        dsf_h_points = [0.00, 0.85, 1.45]
        chi_low, chi_high = 10, 16
        chi_p24, chi_p30, chi_p36 = 14, 16, 14
        sweeps_18, sweeps_cyl, sweeps_p36 = 7, 7, 6
        trials_18, trials_cyl, trials_p36 = 1, 1, 1
        coop_18, coop_cyl, coop_p36 = 1, 1, 1
        chi_scan_list = [6, 12, 16]
        magic_samples_18, magic_samples_cyl = 512, 512
        ed_max_iter, dsf_krylov = 120, 60
    else:
        h_grid = [
            0.00, 0.08, 0.16, 0.25, 0.35, 0.45, 0.55, 0.62,
            0.67, 0.70, 0.73, 0.76, 0.80, 0.85, 0.90, 0.96,
            1.02, 1.08, 1.14, 1.20, 1.27, 1.35, 1.43, 1.50, 1.58,
        ]
        dsf_h_points = [0.00, 0.45, 0.73, 0.90, 1.14, 1.50]
        chi_low, chi_high = 20, 48
        chi_p24, chi_p30, chi_p36 = 64, 48, 44
        sweeps_18, sweeps_cyl, sweeps_p36 = 15, 18, 14
        trials_18, trials_cyl, trials_p36 = 5, 6, 3
        coop_18, coop_cyl, coop_p36 = 3, 3, 2
        chi_scan_list = [4, 8, 12, 16, 24, 32, 48, 64]
        magic_samples_18, magic_samples_cyl = 6144, 4096
        ed_max_iter, dsf_krylov = 450, 300

    print(
        f"Running High-Precision AFM Kitaev [111] CAMPS Suite (HAS_CPP={HAS_CPP}, quick={quick}, N_h={len(h_grid)})...",
        flush=True,
    )

    b_fields = _b_fields_pauli_to_spin_half(h_grid)
    eye3 = np.eye(3, dtype=np.float64)
    w_grid = np.linspace(0.0, 4.2, 169)

    def _flush_ckpt(payload: dict) -> None:
        if save_checkpoint_path is not None:
            save_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    # =========================================================================
    # STAGE 1: 3x3 Cylinder (P = 18) Exact 2^18 Lanczos ED (Gap + Dynamical S(q,w))
    #          vs Bidirectional kamestm MPS(chi_low), C_flux-MPS(chi_low),
    #          CAMPS(chi_low), and High-Precision CAMPS(chi_high = 48)
    # =========================================================================
    t_st1 = time.perf_counter()
    e0_maj_18 = float(
        cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, False, True).zero_field_majorana_ground_energy()
        if HAS_CPP
        else KitaevMagneticHoneycomb(3, 3, jx=-1.0, jy=-1.0, jz=-1.0, bc_x="open", bc_y="periodic").zero_field_majorana_ground_energy()
    )

    ed_18_list = []
    dynamical_sqw_18 = {"omegas": [round(float(x), 4) for x in w_grid], "curves": []}
    dsf_set = {round(x, 4) for x in dsf_h_points}

    if HAS_CPP:
        for idx_h, hv in enumerate(h_grid):
            m18 = cpp.JKGammaJ3CampsCpp(3, 3, 0.0, 4.0, 0.0, 0.0, b_fields[idx_h], eye3, 1.0, False, True)
            ed = m18.exact_lanczos_ed(compute_gap=True, max_iter=ed_max_iter, tol=1e-12, seed=42 + idx_h)
            ed_18_list.append(ed)
            if round(hv, 4) in dsf_set:
                # pattern_id=4 with q=(0,0) measures connected Gamma-point dynamical spin structure factor
                # (multiplied by 4 to match Pauli spin convention sigma = 2 S)
                dsf = m18.dynamical_structure_factor_ed(
                    w_grid, pattern_id=4, qx=0.0, qy=0.0, eta=0.075, n_krylov=dsf_krylov, max_iter=ed_max_iter, tol=1e-12, seed=42 + idx_h
                )
                sqw_pauli = 4.0 * np.asarray(dsf["sqw"], dtype=np.float64)
                pk = int(np.argmax(sqw_pauli))
                dynamical_sqw_18["curves"].append(
                    {
                        "h": round(hv, 4),
                        "peak_omega": round(float(w_grid[pk]), 4),
                        "peak_sqw": round(float(sqw_pauli[pk]), 5),
                        "static_sum_rule": round(4.0 * float(dsf["static_sum_rule"]), 5),
                        "sqw": [round(float(v), 5) for v in sqw_pauli],
                    }
                )
        print(f"  [Stage 1a] Completed 25-point 2^18 Lanczos ED + S(q=0, omega) in {time.perf_counter()-t_st1:.1f}s", flush=True)

        stm18_mps = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=3, J=0.0, K=4.0, Gamma=0.0, J3=0.0, B_fields=b_fields, g_tensor=eye3, mu_b=1.0,
            periodic_x=False, periodic_y=True, chi_max=chi_low, n_sweeps=sweeps_18, mode=0, polish_sweeps=2,
            n_trials=max(1, trials_18 - 1), coop_rounds=max(1, coop_18 - 1),
            compute_variance=True, compute_gap=False, compute_magic=False, seed=1100,
        )
        stm18_flx = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=3, l2=3, J=0.0, K=4.0, Gamma=0.0, J3=0.0, B_fields=b_fields, g_tensor=eye3, mu_b=1.0,
            periodic_x=False, periodic_y=True, chi_max=chi_low, n_sweeps=sweeps_18, mode=3, polish_sweeps=2,
            n_trials=max(1, trials_18 - 1), coop_rounds=max(1, coop_18 - 1),
            compute_variance=True, compute_gap=False, compute_magic=False, seed=2100,
        )
        cam18_low_list, meta18_low = _dual_frame_scan_stm(
            3, 3, b_fields, chi_max=chi_low, n_sweeps=sweeps_18, polish_sweeps=2,
            n_trials=max(1, trials_18 - 1), coop_rounds=max(1, coop_18 - 1),
            compute_variance=True, compute_gap=False, compute_magic=False,
            magic_samples=magic_samples_18, seed=3100,
        )
        cam18_hi_list, meta18_hi = _dual_frame_scan_stm(
            3, 3, b_fields, chi_max=chi_high, n_sweeps=sweeps_18, polish_sweeps=3,
            n_trials=trials_18, coop_rounds=coop_18,
            compute_variance=True, compute_gap=True, compute_magic=True,
            magic_samples=magic_samples_18, seed=4100,
        )
    else:
        meta18_low, meta18_hi = {}, {}
        stm18_mps = {"results": []}
        stm18_flx = {"results": []}
        cam18_low_list, cam18_hi_list = [], []
        for idx_h, hv in enumerate(h_grid):
            py_m = JKGammaJ3Honeycomb(3, 3, J=0.0, K=4.0, B_field=b_fields[idx_h], bc_x="open", bc_y="periodic")
            ed_18_list.append(py_m.exact_lanczos_ed(compute_gap=True, compute_magic=False))
            stm18_mps["results"].append(run_jkgamma_camps(py_m, chi_max=chi_low, mode="mps", n_sweeps=6))
            stm18_flx["results"].append(run_jkgamma_camps(py_m, chi_max=chi_low, mode="flux_mps", n_sweeps=6))
            cam18_low_list.append(run_jkgamma_camps(py_m, chi_max=chi_low, mode="camps_flux", n_sweeps=6))
            cam18_hi_list.append(
                run_jkgamma_camps(py_m, chi_max=chi_high, mode="camps_flux", n_sweeps=6, compute_gap=True, compute_magic=True)
            )

    scan_18 = []
    for idx_h, hv in enumerate(h_grid):
        ed = ed_18_list[idx_h]
        rm = stm18_mps["results"][idx_h]
        rf = stm18_flx["results"][idx_h]
        rcl = cam18_low_list[idx_h]
        rch = cam18_hi_list[idx_h]
        e_ed = float(ed["energy"])
        s_ed = float(ed["half_cut_entropy"])
        s_cam = float(rch["half_cut_entropy"])
        rem_frac = max(0.0, 1.0 - s_cam / max(1e-12, s_ed))
        ed_gap_v = float(ed["gap"])
        camps_gap_v = float(rch["gap"])
        gap_ok = (
            camps_gap_v >= 0.0
            and not bool(rch.get("ground_state_missed", False))
            and abs(camps_gap_v - ed_gap_v) <= max(1.0e-3, 0.5 * ed_gap_v)
        )
        rec18 = {
                "h": round(hv, 4),
                "e_ed_per_spin": e_ed / 18.0,
                "ed_gap": ed_gap_v,
                "camps_gap": camps_gap_v,
                "gap_converged": gap_ok,
                "e_mps_low_per_spin": float(rm["energy_per_spin"]),
                "e_flux_low_per_spin": float(rf["energy_per_spin"]),
                "e_camps_low_per_spin": float(rcl["energy_per_spin"]),
                "e_camps_high_per_spin": float(rch["energy_per_spin"]),
                "err_mps16": max(1e-15, abs(float(rm["energy"]) - e_ed) / 18.0),
                "err_flux16": max(1e-15, abs(float(rf["energy"]) - e_ed) / 18.0),
                "err_camps16": max(1e-15, abs(float(rcl["energy"]) - e_ed) / 18.0),
                "err_camps28": max(1e-15, abs(float(rch["energy"]) - e_ed) / 18.0),
                "var_mps_low_per_spin": max(1e-16, float(rm["energy_variance"]) / 18.0),
                "var_camps_high_per_spin": max(1e-16, float(rch["energy_variance"]) / 18.0),
                "s_half_ed": s_ed,
                "s_half_mps16": float(rm["half_cut_entropy"]),
                "s_half_camps16": float(rcl["half_cut_entropy"]),
                "s_half_camps28": s_cam,
                "clifford_removed_fraction": rem_frac,
                "magic_m2": float(rch["magic_m2"]),
                "magic_m2_per_spin": float(rch["magic_m2"]) / 18.0,
                "flux_ed": float(ed["mean_flux"]),
                "flux_camps28": float(rch["mean_flux"]),
                "nn_flux_corr_ed": float(ed["nn_flux_corr"]),
                "nn_flux_corr_camps": float(rch["nn_flux_corr"]),
                "mag111_ed": 0.0 if abs(hv) < 1e-12 else 2.0 * float(ed["mag_c_star"]),
                "mag111_camps28": 0.0 if abs(hv) < 1e-12 else 2.0 * float(rch["mag_c_star"]),
                "winning_frame": rch.get("winning_frame", "camps_flux"),
            }
        if not gap_ok:
            rec18["note"] = (
                f"CAMPS excited-state gap is a variational upper bound / not converged to exact Lanczos gap at chi={chi_high}"
            )
        scan_18.append(rec18)

    # Low-field 2nd-order Majorana perturbation reference & finite-difference susceptibilities
    if len(scan_18) >= 2 and scan_18[1]["h"] > 0:
        dh0 = scan_18[1]["h"]
        de0 = (scan_18[0]["e_ed_per_spin"] - scan_18[1]["e_ed_per_spin"]) * 18.0
        chi2_fit = 2.0 * de0 / (dh0 * dh0)
    else:
        chi2_fit = 8.0
    chi_m_18 = _central_diff([r["h"] for r in scan_18], [r["mag111_ed"] for r in scan_18])
    dflux_18 = [-v for v in _central_diff([r["h"] for r in scan_18], [r["flux_ed"] for r in scan_18])]
    for idx_h, rec in enumerate(scan_18):
        e_pert = (e0_maj_18 - 0.5 * chi2_fit * (rec["h"] ** 2)) / 18.0
        rec["e_pert_per_spin"] = e_pert
        rec["err_pert"] = max(1e-15, abs(e_pert - rec["e_ed_per_spin"]))
        rec["chi_mag111_ed"] = round(chi_m_18[idx_h], 5)
        rec["neg_dflux_dh_ed"] = round(dflux_18[idx_h], 5)

    print(
        f"  [Stage 1] 3x3 (P=18) complete in {time.perf_counter()-t_st1:.1f}s | "
        f"max |dE|/P(CAMPS chi={chi_high}) = {max(r['err_camps28'] for r in scan_18):.2e} | "
        f"h=0 removed S_EE = {100*scan_18[0]['clifford_removed_fraction']:.1f}%",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Bond-Dimension & Runtime Scaling (chi = 4 .. 64) at 3 Regimes
    #          h = 0.00 (Majorana QSL), h = 0.22 (Chiral QSL), h = 0.58 (Int. QSL)
    # =========================================================================
    t_st2 = time.perf_counter()
    chi_scaling = []
    if HAS_CPP:
        h_tests = (0.00, 0.35, 0.85) if not quick else (0.00, 0.45, 0.85)
        for h_test in h_tests:
            bc = 2.0 * h_test / math.sqrt(3.0)
            m_t = cpp.JKGammaJ3CampsCpp(3, 3, 0.0, 4.0, 0.0, 0.0, np.array([bc, bc, bc]), eye3, 1.0, False, True)
            ed_t = m_t.exact_lanczos_ed(compute_gap=False, max_iter=ed_max_iter, tol=1e-12, seed=42)
            e_ref = float(ed_t["energy"])
            for chi_v in chi_scan_list:
                n_tr = 1 if quick else 3
                n_sw = 7 if quick else 14
                t_m0 = time.perf_counter()
                rm = m_t.run_camps(
                    chi_max=chi_v, n_sweeps=n_sw, mode=0, polish_sweeps=2, seed=55 + chi_v, n_trials=n_tr, compute_variance=True
                )
                dt_m = time.perf_counter() - t_m0

                t_c0 = time.perf_counter()
                rc_f = m_t.run_camps(
                    chi_max=chi_v, n_sweeps=n_sw, mode=2, polish_sweeps=2, seed=55 + chi_v, n_trials=n_tr, compute_variance=True
                )
                rc_i = m_t.run_camps(
                    chi_max=chi_v, n_sweeps=n_sw, mode=1, polish_sweeps=2, seed=1055 + chi_v, n_trials=n_tr, compute_variance=True
                )
                rc = rc_f if float(rc_f["energy"]) <= float(rc_i["energy"]) else rc_i
                dt_c = time.perf_counter() - t_c0
                chi_scaling.append(
                    {
                        "h": h_test,
                        "chi": chi_v,
                        "err_mps": max(1e-15, abs(float(rm["energy"]) - e_ref) / 18.0),
                        "err_camps": max(1e-15, abs(float(rc["energy"]) - e_ref) / 18.0),
                        "var_mps_per_spin": max(1e-16, float(rm["energy_variance"]) / 18.0),
                        "var_camps_per_spin": max(1e-16, float(rc["energy_variance"]) / 18.0),
                        "time_mps_s": round(dt_m, 4),
                        "time_camps_s": round(dt_c, 4),
                        "s_half_camps": float(rc["half_cut_entropy"]),
                    }
                )
        print(f"  [Stage 2] Multi-regime chi scaling complete in {time.perf_counter()-t_st2:.1f}s", flush=True)

    # =========================================================================
    # STAGE 3–5: Beyond-ED Multi-Cylinder Finite-Size Scaling
    #   - 4x3 cylinder (P = 24, dim = 2^24 = 1.68e7, chi = 48)
    #   - 5x3 cylinder (P = 30, dim = 2^30 = 1.07e9, chi = 48)
    #   - 6x3 cylinder (P = 36, dim = 2^36 = 6.87e10, chi = 44)
    # =========================================================================
    cylinders_out: dict[str, list[dict]] = {"scan_24": [], "scan_30": [], "scan_36": []}
    cylinders_meta: dict[str, dict] = {}
    e0_maj_map: dict[str, float] = {"18": e0_maj_18 / 18.0}

    if HAS_CPP:
        cyl_specs = [
            ("24", 4, 3, chi_p24, sweeps_cyl, trials_cyl, coop_cyl, 5100),
            ("30", 5, 3, chi_p30, sweeps_cyl, trials_cyl, coop_cyl, 6100),
            ("36", 6, 3, chi_p36, sweeps_p36, trials_p36, coop_p36, 7100),
        ]
        for key_p, l1_c, l2_c, chi_c, sw_c, tr_c, cp_c, sd_c in cyl_specs:
            p_tot = 2 * l1_c * l2_c
            e_maj_c = float(
                cpp.KitaevMagneticCampsCpp(l1_c, l2_c, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, False, True).zero_field_majorana_ground_energy()
            )
            e0_maj_map[key_p] = e_maj_c / float(p_tot)
            res_c, meta_c = _dual_frame_scan_stm(
                l1_c,
                l2_c,
                b_fields,
                chi_max=chi_c,
                n_sweeps=sw_c,
                polish_sweeps=3 if not quick else 2,
                n_trials=tr_c,
                coop_rounds=cp_c,
                compute_variance=True,
                compute_gap=False,
                compute_magic=True,
                magic_samples=magic_samples_cyl,
                seed=sd_c,
            )
            rows_c = []
            mags_c = [0.0 if abs(h_grid[idx_h]) < 1e-12 else 2.0 * float(r["mag_c_star"]) for idx_h, r in enumerate(res_c)]
            flxs_c = [float(r["mean_flux"]) for r in res_c]
            chi_mc = _central_diff(h_grid, mags_c)
            dflx_c = [-v for v in _central_diff(h_grid, flxs_c)]
            for idx_h, hv in enumerate(h_grid):
                rc = res_c[idx_h]
                rows_c.append(
                    {
                        "h": round(hv, 4),
                        "energy_per_spin": float(rc["energy_per_spin"]),
                        "variance_per_spin": float(rc["energy_variance"]) / float(p_tot),
                        "flux": flxs_c[idx_h],
                        "nn_flux_corr": float(rc["nn_flux_corr"]),
                        "mag111": mags_c[idx_h],
                        "chi_mag111": round(chi_mc[idx_h], 5),
                        "neg_dflux_dh": round(dflx_c[idx_h], 5),
                        "s_half_camps": float(rc["half_cut_entropy"]),
                        "magic_m2": float(rc["magic_m2"]),
                        "magic_m2_per_spin": float(rc["magic_m2"]) / float(p_tot),
                        "winning_frame": rc.get("winning_frame", "camps_flux"),
                    }
                )
            cylinders_out[f"scan_{key_p}"] = rows_c
            cylinders_meta[f"P{key_p}"] = meta_c
            print(
                f"  [Stage {l1_c}x{l2_c} P={p_tot} dim=2^{p_tot} chi={chi_c}] completed in {meta_c['wall_s']:.1f}s | "
                f"stm_commits={meta_c['stm_commits']}, coop_impr={meta_c['coop_improvements']} | "
                f"h=0 E/P={rows_c[0]['energy_per_spin']:.6f} (Maj {e0_maj_map[key_p]:.6f}, err={abs(rows_c[0]['energy_per_spin']-e0_maj_map[key_p]):.2e})",
                flush=True,
            )
            _flush_ckpt(
                {
                    "chi_low": chi_low,
                    "chi_high": chi_high,
                    "chi_p24": chi_p24,
                    "chi_p30": chi_p30,
                    "chi_p36": chi_p36,
                    "e0_majorana_18_per_spin": e0_maj_map["18"],
                    "e0_majorana_30_per_spin": e0_maj_map.get("30"),
                    "e0_majorana_per_spin_by_P": e0_maj_map,
                    "stm_metadata": {"P18_low": meta18_low, "P18_high": meta18_hi, **cylinders_meta},
                    "total_wall_s": round(time.perf_counter() - t_start_all, 2),
                    "scan_18": scan_18,
                    "dynamical_sqw_18": dynamical_sqw_18,
                    "chi_scaling": chi_scaling,
                    **cylinders_out,
                }
            )
        cpp.kame_pool_trim()

    total_wall = round(time.perf_counter() - t_start_all, 2)
    return {
        "chi_low": chi_low,
        "chi_high": chi_high,
        "chi_p24": chi_p24,
        "chi_p30": chi_p30,
        "chi_p36": chi_p36,
        "e0_majorana_18_per_spin": e0_maj_map["18"],
        "e0_majorana_30_per_spin": e0_maj_map.get("30"),
        "e0_majorana_per_spin_by_P": e0_maj_map,
        "stm_metadata": {"P18_low": meta18_low, "P18_high": meta18_hi, **cylinders_meta},
        "total_wall_s": total_wall,
        "scan_18": scan_18,
        "dynamical_sqw_18": dynamical_sqw_18,
        "chi_scaling": chi_scaling,
        **cylinders_out,
    }


def render_png(data: dict, out_png: pathlib.Path) -> None:
    W, H = 1340, 870
    chi_lo = int(data["chi_low"])
    chi_hi = int(data["chi_high"])
    chi_24 = int(data.get("chi_p24", 48))
    chi_30 = int(data.get("chi_p30", 48))
    chi_36 = int(data.get("chi_p36", 44))
    scan18 = data["scan_18"]
    scan24 = data.get("scan_24", [])
    scan30 = data.get("scan_30", [])
    scan36 = data.get("scan_36", [])
    dsqw = data.get("dynamical_sqw_18", {})
    tot_s = float(data["total_wall_s"])
    tot_min = tot_s / 60.0

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; '
        'background:#f8fafc;">'
    ]

    # Top title banner
    svg.append(
        '<text x="20" y="28" fill="#0f172a" font-size="15.4" font-weight="800">'
        "Antiferromagnetic Kitaev Honeycomb Model in a [111] Magnetic Field: CAMPS Entanglement, TV = 0 Magic &amp; Phase Diagram up to 2³⁶"
        "</text>"
    )
    svg.append(
        f'<text x="20" y="45" fill="#475569" font-size="10.6">'
        f"H = +∑ σ_i^γ σ_j^γ − ∑ h_[111]·σ_i ({len(scan18)} field points) | "
        f"3×3 (2¹⁸ Lanczos ED + CAMPS χ = {chi_hi}) → 4×3 (P = 24, χ = {chi_24}) → 5×3 (P = 30, χ = {chi_30}) → 6×3 (P = 36, χ = {chi_36}) "
        f"| Dual-frame kamestm/kamepoolalloc ({tot_min:.1f} min)"
        "</text>"
    )

    panels = [
        (
            16,
            56,
            646,
            394,
            f"(a) [111]-Field Ground-State Energy Error |ΔE|/P &amp; Variance σ_H²/P vs Exact 2¹⁸ Lanczos ED",
            f"3×3 AFM Kitaev cylinder (P = 18): Standard MPS vs C_flux-MPS vs Dual-Frame CAMPS (χ = {chi_lo}, {chi_hi})",
        ),
        (
            678,
            56,
            646,
            394,
            "(b) Stabilizer Entanglement Removal ΔS_EE vs TV = 0 Magic M₂/P &amp; Excitation Gap Δ(h)",
            "Half-cylinder S_ED(h) → post-Clifford S_CAMPS(h) (left) vs Perfect-Pauli-Sampled M₂(h)/P &amp; 2×Δ_ED(h) (right)",
        ),
        (
            16,
            462,
            646,
            392,
            "(c) Finite-Size Cylinder Phase Diagram up to P = 36 (2³⁶): ⟨W_p⟩(h), m_[111](h) &amp; Susceptibilities",
            f"Smooth dual-frame kamestm continuation across P = 18 (ED), 24 (χ={chi_24}), 30 (χ={chi_30}), 36 (χ={chi_36}) + dm/dh &amp; −d⟨W_p⟩/dh",
        ),
        (
            678,
            462,
            646,
            392,
            "(d) Dynamical Spin Structure Factor S_conn(q = 0, ω; h) &amp; Multi-Regime χ-Scaling (χ ≤ 64)",
            "Exact 2¹⁸ Lanczos spectra across Chiral QSL → Gapless U(1) QSL → [111] Polarized + bond-dimension convergence",
        ),
    ]
    for px, py, pw, ph, title_mk, sub_mk in panels:
        svg.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{px + 14}" y="{py + 22}" fill="#0f172a" font-size="12.2" font-weight="700">{title_mk}</text>')
        svg.append(f'<text x="{px + 14}" y="{py + 38}" fill="#475569" font-size="9.6">{sub_mk}</text>')
        svg.append(f'<line x1="{px + 12}" y1="{py + 46}" x2="{px + pw - 12}" y2="{py + 46}" stroke="#e2e8f0" stroke-width="1"/>')

    h_max = max(float(r["h"]) for r in scan18)
    hc1_shade, hc2_shade = 0.72, 1.05
    x_ticks_h = (0.0, 0.3, 0.6, 0.9, 1.2, 1.5)

    # ================= PANEL (a): Log10 Energy Error |E - E_ED| / P & Variance =================
    ax0, ay0, aw, ah = 74.0, 118.0, 562.0, 250.0
    log_min, log_max = -7.5, -1.0

    def map_a(hv: float, err_v: float) -> tuple[float, float]:
        lv = max(log_min, min(log_max, math.log10(max(1e-15, err_v))))
        xx = ax0 + (hv / max(1e-9, h_max)) * aw
        yy = ay0 + ah - ((lv - log_min) / (log_max - log_min)) * ah
        return xx, yy

    x_hc1, _ = map_a(hc1_shade, 1e-3)
    x_hc2, _ = map_a(min(h_max, hc2_shade), 1e-3)
    svg.append(
        f'<rect x="{x_hc1:.1f}" y="{ay0}" width="{max(0.0, x_hc2 - x_hc1):.1f}" height="{ah}" fill="#fef3c7" opacity="0.55"/>'
    )
    svg.append(f'<text x="{0.5 * (ax0 + x_hc1) - 32:.1f}" y="{ay0 + ah - 10:.1f}" fill="#0f766e" font-size="9.2" font-weight="700">Chiral Kitaev QSL</text>')
    svg.append(f'<text x="{0.5 * (x_hc1 + x_hc2) - 52:.1f}" y="{ay0 + ah - 10:.1f}" fill="#b45309" font-size="8.6" font-weight="700">Lit. U(1) QSL guide</text>')
    svg.append(f'<text x="{0.5 * (x_hc2 + ax0 + aw) - 36:.1f}" y="{ay0 + ah - 10:.1f}" fill="#475569" font-size="9.2" font-weight="700">[111] Polarized</text>')

    for exp_y in (-7, -6, -5, -4, -3, -2, -1):
        _, yy = map_a(0.0, 10.0 ** exp_y)
        svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(
            f'<text x="{ax0 - 34:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.0">10<tspan dy="-3.5" font-size="7.0">{exp_y}</tspan></text>'
        )

    for xv in x_ticks_h:
        if xv > h_max + 0.02:
            continue
        xx, _ = map_a(xv, 1e-3)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0 + ah}" x2="{xx:.1f}" y2="{ay0 + ah + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{ay0 + ah + 15:.1f}" fill="#475569" font-size="9.0">{xv:.1f}</text>')

    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
    svg.append(
        f'<text x="{ax0 + 215:.1f}" y="{ay0 + ah + 31:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">Magnetic field h_[111] / |J_K|</text>'
    )
    svg.append(
        f'<text x="{ax0 - 46:.1f}" y="{ay0 + 195:.1f}" fill="#1e293b" font-size="9.6" font-weight="600" '
        f'transform="rotate(-90 {ax0 - 46:.1f} {ay0 + 195:.1f})">|E − E_ED| / P (solid) &amp; σ_H² / P (dashed)</text>'
    )

    series_a = [
        ("err_pert", "#94a3b8", "4 3", 1.5, "h=0 Majorana + h² pert."),
        ("err_mps16", "#dc2626", "", 2.0, f"Standard MPS (χ={chi_lo})"),
        ("err_flux16", "#d97706", "", 1.9, f"C_flux-MPS (χ={chi_lo})"),
        ("err_camps16", "#0284c7", "", 2.1, f"CAMPS (χ={chi_lo})"),
        ("err_camps28", "#4f46e5", "", 2.5, f"CAMPS (χ={chi_hi}) |ΔE|/P"),
        ("var_camps_high_per_spin", "#7c3aed", "3 2", 1.8, f"CAMPS (χ={chi_hi}) σ_H²/P"),
    ]
    for key, col, dash, sw_w, _ in series_a:
        pts = []
        for r in scan18:
            if key == "err_pert" and float(r["h"]) == 0.0:
                continue
            if key not in r:
                continue
            pts.append(map_a(float(r["h"]), float(r[key])))
        if len(pts) >= 2:
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw_w}"{d_attr} points="{p_str}"/>')
        if not dash:
            for x, y in pts:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="{col}"/>')

    for idx_s, (_, col, dash, sw_w, lbl) in enumerate(series_a):
        col_x = ax0 + (idx_s % 3) * 190.0
        row_y = ay0 + ah + 47.0 + (idx_s // 3) * 15.0
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{col_x:.1f}" y1="{row_y - 3:.1f}" x2="{col_x + 17:.1f}" y2="{row_y - 3:.1f}" stroke="{col}" stroke-width="{sw_w}"{d_attr}/>')
        svg.append(f'<text x="{col_x + 22:.1f}" y="{row_y:.1f}" fill="#1e293b" font-size="8.5">{lbl}</text>')

    # ================= PANEL (b): Entanglement Decomposition + Magic M_2/P + Gap =================
    bx0, by0, bw, bh = 728.0, 118.0, 534.0, 250.0
    s_top = max(3.5, max(float(r["s_half_ed"]) for r in scan18) * 1.12)
    r_top = 0.65  # Right axis for Magic M_2/P (~0.0 .. 0.45) and 0.5*Gap_ED (~0.0 .. 0.55)

    def map_b_l(hv: float, sv: float) -> tuple[float, float]:
        xx = bx0 + (hv / max(1e-9, h_max)) * bw
        yy = by0 + bh - (min(max(sv, 0.0), s_top) / s_top) * bh
        return xx, yy

    def map_b_r(hv: float, rv: float) -> tuple[float, float]:
        xx = bx0 + (hv / max(1e-9, h_max)) * bw
        yy = by0 + bh - (min(max(rv, 0.0), r_top) / r_top) * bh
        return xx, yy

    bx_hc1, _ = map_b_l(hc1_shade, 0.0)
    bx_hc2, _ = map_b_l(hc2_shade, 0.0)
    svg.append(
        f'<rect x="{bx_hc1:.1f}" y="{by0}" width="{max(0.0, bx_hc2 - bx_hc1):.1f}" height="{bh}" fill="#fef3c7" opacity="0.52"/>'
    )

    for sv_y in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        if sv_y > s_top * 0.99:
            continue
        _, yy = map_b_l(0.0, sv_y)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{bx0 - 26:.1f}" y="{yy + 3.3:.1f}" fill="#0f172a" font-size="8.9">{sv_y:.1f}</text>')

    for rv_y in (0.0, 0.15, 0.30, 0.45, 0.60):
        _, yy = map_b_r(0.0, rv_y)
        svg.append(f'<text x="{bx0 + bw + 6:.1f}" y="{yy + 3.3:.1f}" fill="#be185d" font-size="8.8">{rv_y:.2f}</text>')

    for xv in x_ticks_h:
        if xv > h_max + 0.02:
            continue
        xx, _ = map_b_l(xv, 0.0)
        svg.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{by0 + bh + 15:.1f}" fill="#475569" font-size="9.0">{xv:.1f}</text>')

    pts_ed_b = [map_b_l(float(r["h"]), float(r["s_half_ed"])) for r in scan18]
    pts_cam_b = [map_b_l(float(r["h"]), float(r["s_half_camps28"])) for r in scan18]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pts_ed_b + list(reversed(pts_cam_b))))
    svg.append(f'<polygon points="{poly_pts}" fill="#6366f1" opacity="0.17"/>')

    for pts_c, col_c, sw_c in [(pts_ed_b, "#0f172a", 2.3), (pts_cam_b, "#4f46e5", 2.4)]:
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_c)
        svg.append(f'<polyline fill="none" stroke="{col_c}" stroke-width="{sw_c}" points="{p_str}"/>')
        for x, y in pts_c:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{col_c}"/>')

    # Plot TV = 0 Magic density M_2(h)/P (P=18 and P=36) and Exact 2.0*Gap_ED(h) on right axis
    if "magic_m2_per_spin" in scan18[0]:
        pts_m2_18 = [map_b_r(float(r["h"]), float(r["magic_m2_per_spin"])) for r in scan18]
        svg.append(
            f'<polyline fill="none" stroke="#db2777" stroke-width="2.2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_m2_18)
            + '"/>'
        )
        for x, y in pts_m2_18:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="#db2777"/>')

    if scan36 and "magic_m2_per_spin" in scan36[0]:
        pts_m2_36 = [map_b_r(float(r["h"]), float(r["magic_m2_per_spin"])) for r in scan36]
        svg.append(
            f'<polyline fill="none" stroke="#be185d" stroke-width="1.9" stroke-dasharray="4 2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_m2_36)
            + '"/>'
        )

    if "ed_gap" in scan18[0]:
        pts_gap = [map_b_r(float(r["h"]), 2.0 * max(0.0, float(r["ed_gap"]))) for r in scan18]
        svg.append(
            f'<polyline fill="none" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="3 2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_gap)
            + '"/>'
        )

    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
    rem0 = 100.0 * float(scan18[0]["clifford_removed_fraction"])
    svg.append(
        f'<text x="{bx0 + 12:.1f}" y="{by0 + 18:.1f}" fill="#3730a3" font-size="9.4" font-weight="700">'
        f"Clifford removes {rem0:.0f}% of S_EE at h = 0</text>"
    )
    svg.append(
        f'<text x="{bx0 + 195:.1f}" y="{by0 + bh + 31:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">Magnetic field h_[111] / |J_K|</text>'
    )
    svg.append(
        f'<text x="{bx0 - 38:.1f}" y="{by0 + 196:.1f}" fill="#0f172a" font-size="9.6" font-weight="600" '
        f'transform="rotate(-90 {bx0 - 38:.1f} {by0 + 196:.1f})">Half-cylinder entanglement S_EE</text>'
    )
    svg.append(
        f'<text x="{bx0 + bw + 44:.1f}" y="{by0 + 198:.1f}" fill="#be185d" font-size="9.5" font-weight="600" '
        f'transform="rotate(-90 {bx0 + bw + 44:.1f} {by0 + 198:.1f})">Magic M₂(h)/P &amp; 2×Δ_ED(h)</text>'
    )

    leg_b = [
        ("#0f172a", "", 2.3, "Exact physical S_ED (P=18)"),
        ("#4f46e5", "", 2.4, f"Post-Clifford S_CAMPS (χ={chi_hi})"),
        ("#db2777", "", 2.2, "TV=0 Magic M₂/P (P=18)"),
        ("#be185d", "4 2", 1.9, "TV=0 Magic M₂/P (P=36)"),
        ("#0d9488", "3 2", 2.0, "2 × Exact Gap Δ_ED(h)"),
    ]
    for idx_l, (col, dash, sw_w, lbl) in enumerate(leg_b):
        lx = bx0 + (idx_l % 3) * 182.0
        ly = by0 + bh + 47.0 + (idx_l // 3) * 15.0
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 17:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="{sw_w}"{d_attr}/>')
        svg.append(f'<text x="{lx + 22:.1f}" y="{ly:.1f}" fill="#1e293b" font-size="8.4">{lbl}</text>')

    # ================= PANEL (c): Multi-Cylinder Phase Diagram P = 18, 24, 30, 36 + Susceptibility =================
    cx0, cy0, cw, ch = 74.0, 524.0, 526.0, 250.0
    y_min_c, y_max_c = -0.08, 1.06
    chi_m_top = 1.25

    def map_c(hv: float, yv: float) -> tuple[float, float]:
        xx = cx0 + (hv / max(1e-9, h_max)) * cw
        yy = cy0 + ch - ((min(max(yv, y_min_c), y_max_c) - y_min_c) / (y_max_c - y_min_c)) * ch
        return xx, yy

    def map_c_r(hv: float, cv: float) -> tuple[float, float]:
        xx = cx0 + (hv / max(1e-9, h_max)) * cw
        yy = cy0 + ch - (min(max(cv, 0.0), chi_m_top) / chi_m_top) * ch
        return xx, yy

    cx_hc1, _ = map_c(hc1_shade, 0.0)
    cx_hc2, _ = map_c(min(h_max, hc2_shade), 0.0)
    svg.append(
        f'<rect x="{cx_hc1:.1f}" y="{cy0}" width="{max(0.0, cx_hc2 - cx_hc1):.1f}" height="{ch}" fill="#fef3c7" opacity="0.55"/>'
    )

    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        _, yy = map_c(0.0, yv)
        svg.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{cx0 - 30:.1f}" y="{yy + 3.3:.1f}" fill="#0f172a" font-size="8.9">{yv:.2f}</text>')

    for cv_t in (0.0, 0.3, 0.6, 0.9, 1.2):
        _, yy = map_c_r(0.0, cv_t)
        svg.append(f'<text x="{cx0 + cw + 6:.1f}" y="{yy + 3.3:.1f}" fill="#b45309" font-size="8.8">{cv_t:.1f}</text>')

    for xv in x_ticks_h:
        if xv > h_max + 0.02:
            continue
        xx, _ = map_c(xv, 0.0)
        svg.append(f'<line x1="{xx:.1f}" y1="{cy0 + ch}" x2="{xx:.1f}" y2="{cy0 + ch + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{cy0 + ch + 15:.1f}" fill="#475569" font-size="9.0">{xv:.1f}</text>')

    # Plot <W_p>(h) and m_[111](h) across P = 18 (ED), 24, 30, 36
    cyl_series = [
        (scan18, "flux_ed", "mag111_ed", "#94a3b8", "3 2", 1.5, False, "P=18 (2¹⁸ ED)"),
        (scan24, "flux", "mag111", "#38bdf8", "", 1.7, False, f"P=24 (4×3, χ={chi_24})"),
        (scan30, "flux", "mag111", "#0284c7", "", 2.0, False, f"P=30 (5×3, χ={chi_30})"),
        (scan36, "flux", "mag111", "#0f766e", "", 2.5, True, f"P=36 (6×3, χ={chi_36})"),
    ]
    for s_rows, fk, mk, col_w, dash, sw_w, show_dots, _ in cyl_series:
        if not s_rows:
            continue
        pts_w = [map_c(float(r["h"]), float(r[fk])) for r in s_rows]
        col_m = "#be185d" if show_dots else ("#f472b6" if col_w == "#0284c7" else ("#fbcfe8" if col_w == "#38bdf8" else "#cbd5e1"))
        pts_m = [map_c(float(r["h"]), float(r[mk])) for r in s_rows]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{col_w}" stroke-width="{sw_w}"{d_attr} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_w) + '"/>')
        svg.append(f'<polyline fill="none" stroke="{col_m}" stroke-width="{sw_w}"{d_attr} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_m) + '"/>')
        if show_dots:
            for r_row, (x, y) in zip(s_rows, pts_w):
                e_tot = abs(float(r_row.get("energy_per_spin", 1.0))) * 36.0
                var_tot = float(r_row.get("variance_per_spin", 0.0)) * 36.0
                rel_v = var_tot / max(1e-12, e_tot * e_tot)
                if rel_v > 5.0e-4 or r_row.get("converged") is False:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="#ffffff" stroke="{col_w}" stroke-width="1.2"/>')
                else:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{col_w}"/>')
            for r_row, (x, y) in zip(s_rows, pts_m):
                e_tot = abs(float(r_row.get("energy_per_spin", 1.0))) * 36.0
                var_tot = float(r_row.get("variance_per_spin", 0.0)) * 36.0
                rel_v = var_tot / max(1e-12, e_tot * e_tot)
                if rel_v > 5.0e-4 or r_row.get("converged") is False:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="#ffffff" stroke="{col_m}" stroke-width="1.2"/>')
                else:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{col_m}"/>')
        elif s_rows is scan24:
            for r_row, (x, y) in zip(s_rows, pts_w):
                if r_row.get("converged") is False:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="#ffffff" stroke="{col_w}" stroke-width="1.2"/>')
            for r_row, (x, y) in zip(s_rows, pts_m):
                if r_row.get("converged") is False:
                    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="#ffffff" stroke="{col_m}" stroke-width="1.2"/>')

    # Susceptibility dm_[111]/dh and 0.2 * (-d<W_p>/dh) on largest available cylinder
    ref_sus = scan36 if scan36 else (scan30 if scan30 else scan18)
    sus_key = "chi_mag111" if "chi_mag111" in ref_sus[0] else "chi_mag111_ed"
    dfl_key = "neg_dflux_dh" if "neg_dflux_dh" in ref_sus[0] else "neg_dflux_dh_ed"
    if sus_key in ref_sus[0]:
        pts_sus = [map_c_r(float(r["h"]), max(0.0, float(r[sus_key]))) for r in ref_sus]
        svg.append(
            f'<polyline fill="none" stroke="#d97706" stroke-width="1.9" stroke-dasharray="4 2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_sus)
            + '"/>'
        )
    if dfl_key in ref_sus[0]:
        pts_dfl = [map_c_r(float(r["h"]), max(0.0, 0.2 * float(r[dfl_key]))) for r in ref_sus]
        svg.append(
            f'<polyline fill="none" stroke="#7c3aed" stroke-width="1.7" stroke-dasharray="2 2" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_dfl)
            + '"/>'
        )
    if len(ref_sus) >= 10:
        svg.append(f'<text x="{cx0 + 8:.1f}" y="{cy0 + 78:.1f}" fill="#b45309" font-size="7.8" font-weight="600">open-edge 0-mode</text>')
        svg.append(f'<text x="{cx_hc1 - 24:.1f}" y="{cy0 + 46:.1f}" fill="#6d28d9" font-size="8.2" font-weight="700">h_c1</text>')
        svg.append(f'<text x="{cx_hc2 + 12:.1f}" y="{cy0 + 98:.1f}" fill="#b45309" font-size="8.2" font-weight="700">h_c2 (χ_m peak)</text>')

    svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
    svg.append(
        f'<text x="{cx0 + 195:.1f}" y="{cy0 + ch + 31:.1f}" fill="#1e293b" font-size="10.0" font-weight="600">Magnetic field h_[111] / |J_K|</text>'
    )
    svg.append(
        f'<text x="{cx0 - 40:.1f}" y="{cy0 + 195:.1f}" fill="#0f172a" font-size="9.6" font-weight="600" '
        f'transform="rotate(-90 {cx0 - 40:.1f} {cy0 + 195:.1f})">Plaquette flux ⟨W_p⟩ &amp; m_[111]</text>'
    )
    svg.append(
        f'<text x="{cx0 + cw + 42:.1f}" y="{cy0 + 210:.1f}" fill="#b45309" font-size="9.3" font-weight="600" '
        f'transform="rotate(-90 {cx0 + cw + 42:.1f} {cy0 + 210:.1f})">dm_[111]/dh &amp; 0.2×(−d⟨W_p⟩/dh)</text>'
    )

    leg_c = [
        ("#0f766e", "", 2.5, f"⟨W_p⟩ P=36 (6×3, χ={chi_36})"),
        ("#0284c7", "", 2.0, f"⟨W_p⟩ P=30 &amp; P=24"),
        ("#94a3b8", "3 2", 1.5, "⟨W_p⟩ / m_[111] P=18 ED"),
        ("#be185d", "", 2.5, f"m_[111] P=36 (6×3, χ={chi_36})"),
        ("#d97706", "4 2", 1.9, "Susceptibility dm_[111]/dh"),
        ("#7c3aed", "2 2", 1.7, "0.2 × (−d⟨W_p⟩/dh)"),
    ]
    for idx_l, (col, dash, sw_w, lbl) in enumerate(leg_c):
        lx = cx0 + (idx_l % 3) * 182.0
        ly = cy0 + ch + 47.0 + (idx_l // 3) * 15.0
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 17:.1f}" y2="{ly - 3:.1f}" stroke="{col}" stroke-width="{sw_w}"{d_attr}/>')
        svg.append(f'<text x="{lx + 22:.1f}" y="{ly:.1f}" fill="#1e293b" font-size="8.4">{lbl}</text>')

    # ================= PANEL (d): Dynamical S(q=0, omega; h) + Multi-Regime Chi Table =================
    dx0, dy0, dw, dh = 728.0, 520.0, 574.0, 186.0
    if dsqw.get("curves"):
        omegas = [float(w) for w in dsqw["omegas"]]
        w_max = max(omegas)
        curves_d = dsqw["curves"]
        max_raw = max(max(float(v) for v in c["sqw"]) for c in curves_d)
        y_step = max(0.35, 0.27 * max_raw)
        max_shifted = max(idx_c * y_step + max(float(v) for v in c["sqw"]) for idx_c, c in enumerate(curves_d))
        y_top = 1.12 * max_shifted

        def map_pd(wv: float, sv: float) -> tuple[float, float]:
            xx = dx0 + (wv / max(1e-9, w_max)) * dw
            yy = dy0 + dh - (min(y_top, max(0.0, sv)) / max(1e-9, y_top)) * dh
            return xx, yy

        for xv in (0.0, 0.7, 1.4, 2.1, 2.8, 3.5, 4.2):
            if xv > w_max + 0.02:
                continue
            xx, _ = map_pd(xv, 0.0)
            svg.append(f'<line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0 + dh}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(f'<text x="{xx - 8:.1f}" y="{dy0 + dh + 13:.1f}" fill="#475569" font-size="8.7">{xv:.1f}</text>')

        svg.append(f'<rect x="{dx0}" y="{dy0}" width="{dw}" height="{dh}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
        svg.append(
            f'<text x="{dx0 + 205:.1f}" y="{dy0 + dh + 26:.1f}" fill="#1e293b" font-size="9.6" font-weight="600">Frequency ω / |J_K|</text>'
        )
        svg.append(
            f'<text x="{dx0 - 34:.1f}" y="{dy0 + 148:.1f}" fill="#1e293b" font-size="9.2" font-weight="600" '
            f'transform="rotate(-90 {dx0 - 34:.1f} {dy0 + 148:.1f})">S_conn(q=0, ω; h)</text>'
        )

        pal_d = ["#0f766e", "#0284c7", "#d97706", "#b45309", "#7c3aed", "#be185d"]
        for idx_c, c_rec in enumerate(curves_d):
            boff = idx_c * y_step
            col = pal_d[idx_c % len(pal_d)]
            _, yb = map_pd(0.0, boff)
            svg.append(f'<line x1="{dx0}" y1="{yb:.1f}" x2="{dx0 + dw}" y2="{yb:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3" stroke-width="0.8"/>')
            pts = [map_pd(omegas[i], boff + float(c_rec["sqw"][i])) for i in range(len(omegas))]
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.9" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
            xp, yp = map_pd(float(c_rec["peak_omega"]), boff + float(c_rec["peak_sqw"]))
            svg.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="2.5" fill="{col}"/>')
            h_lbl = (
                f'h = {c_rec["h"]:.2f} (1 deg. GS, ω_pk = {c_rec["peak_omega"]:.2f})'
                if abs(float(c_rec["h"])) < 1e-12
                else f'h = {c_rec["h"]:.2f} (ω_pk = {c_rec["peak_omega"]:.2f})'
            )
            box_w = 166 if abs(float(c_rec["h"])) < 1e-12 else 128
            svg.append(
                f'<rect x="{dx0 + 6:.1f}" y="{yb - 13:.1f}" width="{box_w}" height="11.5" rx="2.5" fill="#ffffff" opacity="0.84"/>'
                f'<text x="{dx0 + 9:.1f}" y="{yb - 4:.1f}" fill="{col}" font-size="8.1" font-weight="700">'
                f'{h_lbl}</text>'
            )

    # Bottom of Panel (d): High-precision Chi-Scaling Table across Chiral QSL & Intermediate QSL
    all_cs = data.get("chi_scaling", [])
    h_vals_cs = sorted({float(r["h"]) for r in all_cs if float(r["h"]) > 0.0})
    h_a = h_vals_cs[0] if h_vals_cs else 0.22
    h_b = h_vals_cs[-1] if len(h_vals_cs) >= 2 else h_a
    tx0, ty0, tw, th = 700.0, 740.0, 604.0, 102.0
    svg.append(f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="{th}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(
        f'<text x="{tx0 + 10}" y="{ty0 + 15}" fill="#0f172a" font-size="9.2" font-weight="700">'
        f"Bond-Dimension Scaling on 3×3 Cylinder (P = 18): Chiral QSL (h = {h_a:.2f}) &amp; Intermediate QSL (h = {h_b:.2f})</text>"
    )
    svg.append(f'<line x1="{tx0 + 6}" y1="{ty0 + 21}" x2="{tx0 + tw - 6}" y2="{ty0 + 21}" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        f'<text x="{tx0 + 12}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">χ</text>'
        f'<text x="{tx0 + 58}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">MPS |ΔE|/P ({h_a:.2f})</text>'
        f'<text x="{tx0 + 168}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">CAMPS |ΔE|/P ({h_a:.2f})</text>'
        f'<text x="{tx0 + 282}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">Gain</text>'
        f'<text x="{tx0 + 340}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">MPS |ΔE|/P ({h_b:.2f})</text>'
        f'<text x="{tx0 + 452}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">CAMPS |ΔE|/P ({h_b:.2f})</text>'
        f'<text x="{tx0 + 562}" y="{ty0 + 33}" fill="#475569" font-size="8.3" font-weight="700">Gain</text>'
    )
    rows_a = {int(r["chi"]): r for r in all_cs if abs(float(r["h"]) - h_a) < 1e-6}
    rows_b = {int(r["chi"]): r for r in all_cs if abs(float(r["h"]) - h_b) < 1e-6}
    chis_avail = sorted(rows_a.keys())
    if len(chis_avail) > 4:
        picks = [chis_avail[1], chis_avail[3], chis_avail[-2], chis_avail[-1]]
    else:
        picks = chis_avail[:4]
    for idx_r, cv in enumerate(picks):
        ry = ty0 + 48 + idx_r * 13.5
        ra = rows_a[cv]
        rb = rows_b.get(cv, ra)
        ga = float(ra["err_mps"]) / max(1e-15, float(ra["err_camps"]))
        gb = float(rb["err_mps"]) / max(1e-15, float(rb["err_camps"]))
        svg.append(
            f'<text x="{tx0 + 12}" y="{ry:.1f}" fill="#0f172a" font-size="8.3" font-weight="700">{cv}</text>'
            f'<text x="{tx0 + 58}" y="{ry:.1f}" fill="#dc2626" font-size="8.3">{ra["err_mps"]:.2e}</text>'
            f'<text x="{tx0 + 168}" y="{ry:.1f}" fill="#4f46e5" font-size="8.3" font-weight="700">{ra["err_camps"]:.2e}</text>'
            f'<text x="{tx0 + 282}" y="{ry:.1f}" fill="#0f766e" font-size="8.3" font-weight="700">{ga:.1f}x</text>'
            f'<text x="{tx0 + 340}" y="{ry:.1f}" fill="#dc2626" font-size="8.3">{rb["err_mps"]:.2e}</text>'
            f'<text x="{tx0 + 452}" y="{ry:.1f}" fill="#4f46e5" font-size="8.3" font-weight="700">{rb["err_camps"]:.2e}</text>'
            f'<text x="{tx0 + 562}" y="{ry:.1f}" fill="#0f766e" font-size="8.3" font-weight="700">{gb:.1f}x</text>'
        )

    svg.append("</svg>")
    svg_xml = "\n".join(svg)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "kitaev_magnetic_field_camps.svg"
        tmp_svg.write_text(svg_xml, encoding="utf-8")
        if rsvg is not None:
            subprocess.run([rsvg, "-w", "2680", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2680", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")


def refresh_converged_suite(data: dict) -> dict:
    """Recompute converged 2^18 Lanczos ED (max_iter=450 on transition window) + S(q=0,w) (n_krylov=300),
    P=18 CAMPS low-field gaps, converged P=24 transition-window CAMPS (chi=56), and time-reversal-clean h=0 susceptibilities."""
    if not HAS_CPP:
        raise RuntimeError("--refresh-converged requires compiled equipoise_cpp extension.")
    t0 = time.perf_counter()
    scan18 = data["scan_18"]
    h_grid = [float(r["h"]) for r in scan18]
    b_fields = _b_fields_pauli_to_spin_half(h_grid)
    eye3 = np.eye(3, dtype=np.float64)
    w_grid = np.asarray(data["dynamical_sqw_18"]["omegas"], dtype=np.float64)
    dsf_set = {round(float(c["h"]), 4) for c in data["dynamical_sqw_18"]["curves"]}

    dynamical_sqw_18 = {"omegas": [round(float(x), 4) for x in w_grid], "curves": []}
    for idx_h, hv in enumerate(h_grid):
        rec = scan18[idx_h]
        if abs(hv) < 1e-12:
            rec["mag111_ed"] = 0.0
            rec["mag111_camps28"] = 0.0
        in_trans = 0.65 <= hv <= 0.82
        in_dsf = round(hv, 4) in dsf_set
        if not (in_trans or in_dsf):
            continue
        m18 = cpp.JKGammaJ3CampsCpp(3, 3, 0.0, 4.0, 0.0, 0.0, b_fields[idx_h], eye3, 1.0, False, True)
        if in_trans:
            ed = m18.exact_lanczos_ed(compute_gap=True, max_iter=450, tol=1e-12, seed=42 + idx_h)
            e_ed = float(ed["energy"])
            s_ed = float(ed["half_cut_entropy"])
            rec["e_ed_per_spin"] = e_ed / 18.0
            rec["ed_gap"] = float(ed["gap"])
            rec["s_half_ed"] = s_ed
            rec["flux_ed"] = float(ed["mean_flux"])
            rec["nn_flux_corr_ed"] = float(ed["nn_flux_corr"])
            rec["mag111_ed"] = 2.0 * float(ed["mag_c_star"])
            rec["err_mps16"] = max(1e-15, abs(float(rec["e_mps_low_per_spin"]) - e_ed / 18.0))
            rec["err_flux16"] = max(1e-15, abs(float(rec["e_flux_low_per_spin"]) - e_ed / 18.0))
            rec["err_camps16"] = max(1e-15, abs(float(rec["e_camps_low_per_spin"]) - e_ed / 18.0))
            rec["err_camps28"] = max(1e-15, abs(float(rec["e_camps_high_per_spin"]) - e_ed / 18.0))
            rec["clifford_removed_fraction"] = max(0.0, 1.0 - float(rec["s_half_camps28"]) / max(1e-12, s_ed))
            print(f"    [ED450] h={hv:.2f}: E/P={e_ed/18.0:.8f}, flux={rec['flux_ed']:.5f}, gap={rec['ed_gap']:.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if in_dsf:
            dsf = m18.dynamical_structure_factor_ed(
                w_grid, pattern_id=4, qx=0.0, qy=0.0, eta=0.075,
                n_krylov=300, max_iter=(450 if in_trans else 260), tol=1e-12, seed=42 + idx_h,
            )
            sqw_pauli = 4.0 * np.asarray(dsf["sqw"], dtype=np.float64)
            pk = int(np.argmax(sqw_pauli))
            dynamical_sqw_18["curves"].append(
                {
                    "h": round(hv, 4),
                    "peak_omega": round(float(w_grid[pk]), 4),
                    "peak_sqw": round(float(sqw_pauli[pk]), 5),
                    "static_sum_rule": round(4.0 * float(dsf["static_sum_rule"]), 5),
                    "sqw": [round(float(v), 5) for v in sqw_pauli],
                }
            )
            print(f"    [DSF300] h={hv:.2f}: peak={sqw_pauli[pk]:.4f} at w={w_grid[pk]:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    data["dynamical_sqw_18"] = dynamical_sqw_18
    chi_m_18 = _central_diff([r["h"] for r in scan18], [r["mag111_ed"] for r in scan18])
    dflux_18 = [-v for v in _central_diff([r["h"] for r in scan18], [r["flux_ed"] for r in scan18])]
    for idx_h, rec in enumerate(scan18):
        rec["chi_mag111_ed"] = round(chi_m_18[idx_h], 5)
        rec["neg_dflux_dh_ed"] = round(dflux_18[idx_h], 5)
    print(f"  [refresh 1/3] 2^18 ED + S(q=0,w) (n_krylov=300) done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Refresh P=18 CAMPS gaps on degenerate/near-degenerate points noted in CA-2 using fixed CP-2 excited solver
    t1 = time.perf_counter()
    gap_targets = {0.0, 0.08, 0.16, 0.55, 0.73}
    for idx_h, hv in enumerate(h_grid):
        if round(hv, 2) in gap_targets:
            m18 = cpp.JKGammaJ3CampsCpp(3, 3, 0.0, 4.0, 0.0, 0.0, b_fields[idx_h], eye3, 1.0, False, True)
            win_mode = 2 if scan18[idx_h].get("winning_frame", "camps_flux") == "camps_flux" else 1
            rc = m18.run_camps(chi_max=28, n_sweeps=10, mode=win_mode, polish_sweeps=2, seed=4100 + idx_h, n_trials=2, compute_variance=True, compute_gap=True)
            scan18[idx_h]["camps_gap"] = float(rc["gap"])
            print(f"    [GAP18] h={hv:.2f}: camps_gap={scan18[idx_h]['camps_gap']:.5f} (ed={scan18[idx_h]['ed_gap']:.5f})", flush=True)
    print(f"  [refresh 2/3] P=18 CAMPS gaps refreshed in {time.perf_counter()-t1:.1f}s", flush=True)

    # Refresh P=24 transition window (h in [0.70, 0.96]) with chi=56 & strict Rayleigh-Ritz selection
    t2 = time.perf_counter()
    scan24 = data.get("scan_24", [])
    win_idx = [i for i, r in enumerate(scan24) if 0.69 <= float(r["h"]) <= 0.97]
    if win_idx:
        b_win = _b_fields_pauli_to_spin_half([float(scan24[i]["h"]) for i in win_idx])
        res24, _ = _dual_frame_scan_stm(
            4, 3, b_win, chi_max=56, n_sweeps=16, polish_sweeps=3,
            n_trials=4, coop_rounds=2, compute_variance=True, compute_gap=False,
            compute_magic=True, magic_samples=4096, seed=9100,
        )
        for k_i, idx_r in enumerate(win_idx):
            rc = res24[k_i]
            if float(rc["energy_per_spin"]) <= float(scan24[idx_r]["energy_per_spin"]):
                scan24[idx_r]["energy_per_spin"] = float(rc["energy_per_spin"])
                scan24[idx_r]["variance_per_spin"] = float(rc["energy_variance"]) / 24.0
                scan24[idx_r]["flux"] = float(rc["mean_flux"])
                scan24[idx_r]["nn_flux_corr"] = float(rc["nn_flux_corr"])
                scan24[idx_r]["mag111"] = 2.0 * float(rc["mag_c_star"])
                scan24[idx_r]["s_half_camps"] = float(rc["half_cut_entropy"])
                scan24[idx_r]["magic_m2"] = float(rc["magic_m2"])
                scan24[idx_r]["magic_m2_per_spin"] = float(rc["magic_m2"]) / 24.0
                scan24[idx_r]["winning_frame"] = rc.get("winning_frame", "camps_flux")
        data["chi_p24"] = 56
    print(f"  [refresh 3/3] P=24 transition window (chi=56) done in {time.perf_counter()-t2:.1f}s", flush=True)

    # Enforce exact h=0 time-reversal symmetry mag111=0 before differentiating chi_mag111 across P=24,30,36
    for key_p, p_tot in (("scan_24", 24), ("scan_30", 30), ("scan_36", 36)):
        rows = data.get(key_p, [])
        if not rows:
            continue
        for r in rows:
            if abs(float(r["h"])) < 1e-12:
                r["mag111"] = 0.0
            e_tot = abs(float(r["energy_per_spin"])) * float(p_tot)
            var_tot = float(r["variance_per_spin"]) * float(p_tot)
            r["rel_energy_variance"] = float(var_tot / max(1e-12, e_tot * e_tot))
        hs = [float(r["h"]) for r in rows]
        chi_m = _central_diff(hs, [float(r["mag111"]) for r in rows])
        dflx = [-v for v in _central_diff(hs, [float(r["flux"]) for r in rows])]
        for idx_r, r in enumerate(rows):
            r["chi_mag111"] = round(chi_m[idx_r], 5)
            r["neg_dflux_dh"] = round(dflx[idx_r], 5)
    return _refresh_convergence_flags(data)


def _refresh_convergence_flags(data: dict) -> dict:
    """Apply consistent automatic convergence flags to scan_18 gaps and scan_24 variance rows."""
    chi_hi = int(data.get("chi_high", 28))
    for rec in data.get("scan_18", []):
        ed_gap_v = float(rec.get("ed_gap", 0.0))
        camps_gap_v = float(rec.get("camps_gap", 0.0))
        gap_ok = (
            camps_gap_v >= 0.0
            and abs(camps_gap_v - ed_gap_v) <= max(1.0e-3, 0.5 * ed_gap_v)
        )
        rec["gap_converged"] = bool(gap_ok)
        if not gap_ok:
            rec["note"] = (
                f"CAMPS excited-state gap is a variational upper bound / not converged to exact Lanczos gap at chi={chi_hi}"
            )
        else:
            rec.pop("note", None)
    for rec in data.get("scan_24", []):
        var_ps = float(rec.get("variance_per_spin", 0.0))
        rec["converged"] = bool(var_ps < 5.0e-4)
        if not rec["converged"]:
            rec["note"] = (
                f"P=24 CAMPS variance_per_spin={var_ps:.5f} >= 5e-4 at chi={data.get('chi_p24', 56)} "
                "(not converged to exact ground state in transition window)"
            )
        else:
            rec.pop("note", None)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke run writing to /tmp")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from saved JSON")
    parser.add_argument("--refresh-converged", action="store_true", help="Refresh converged ED, DSF, P=18 gaps, P=24 transition window & h=0 susceptibility")
    parser.add_argument("--refresh-flags", action="store_true", help="Re-evaluate convergence flags & re-render PNG from saved JSON")
    args = parser.parse_args()

    if args.quick:
        tmp_dir = pathlib.Path(tempfile.gettempdir())
        json_path = tmp_dir / "kitaev_magnetic_field_camps_quick.json"
        png_path = tmp_dir / "kitaev_magnetic_field_camps_quick.png"
    else:
        json_path = ROOT / "docs" / "kitaev_magnetic_field_camps_results.json"
        png_path = ROOT / "docs" / "kitaev_magnetic_field_camps.png"

    if args.refresh_converged and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        data = refresh_converged_suite(data)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved refreshed {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)
    elif args.refresh_flags and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        data = _refresh_convergence_flags(data)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved flag-refreshed {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)
    elif args.plot_only and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        ckpt = None if args.quick else json_path
        data = run_benchmark_suite(quick=args.quick, save_checkpoint_path=ckpt)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)

    render_png(data, png_path)
    print(f"Wrote {png_path} ({png_path.stat().st_size:,d} bytes)", flush=True)


if __name__ == "__main__":
    main()
