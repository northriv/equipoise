# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Magnetic-Field Kitaev Honeycomb Benchmark via Clifford Circuits Augmented Matrix Product States
(CAMPS) & Analytical Flux-Syndrome Stabilizer Disentangling (`C_flux`):

  H = -sum_{<a,b>_alpha} J_alpha sigma_a^alpha sigma_b^alpha - sum_i h_[111] . sigma_i
  (Antiferromagnetic Kitaev coupling J_x = J_y = J_z = -1, h_[111] = (h, h, h) / sqrt(3))

Evaluates accuracy, stabilizer vs non-Clifford ("magic") entanglement decomposition, flux
collapse <W_p>(h), magnetization m_[111](h), and bond-dimension / runtime scaling simultaneously:
  1. 3x3 cylinder (P = 18, dim = 262,144): exact 2^18 matrix-free Lanczos ED + h=0 Majorana
     exact benchmark vs Standard MPS(chi), Analytical C_flux-MPS(chi), and Full CAMPS(chi).
  2. 5x3 cylinder (P = 30, dim = 2^30 = 1,073,741,824): beyond-ED CAMPS(chi=32) phase scan
     across the Chiral Kitaev QSL -> Intermediate Gapless QSL -> [111] Polarized regimes.

References:
  - X. Li, X. Qian, and M. Qin, Phys. Rev. B (2026) [doi:10.1103/7tdt-kx4l, arXiv:2511.20261].
  - X. Qian, J. Huang, and M. Qin, Phys. Rev. Lett. 133, 170402 (2024) [arXiv:2405.09217].
  - Z. Zhu, I. Kimchi, D. N. Sheng, and L. Fu, Phys. Rev. B 97, 241110(R) (2018).
  - M. Gohlke, R. Moessner, and F. Pollmann, Phys. Rev. B 98, 014418 (2018) [arXiv:1804.06811].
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

from equipoise import CliffordAugmentedMPS, KitaevMagneticHoneycomb  # noqa: E402

try:
    import equipoise_cpp as cpp  # type: ignore[import-not-found]

    HAS_CPP = hasattr(cpp, "KitaevMagneticCampsCpp")
except ImportError:
    cpp = None
    HAS_CPP = False


def _run_best_camps_cpp(
    km_cpp,
    chi_max: int,
    n_sweeps: int,
    n_trials: int,
    seed: int,
) -> dict:
    """
    Evaluates variational CAMPS across both analytical flux-initialized (`C = C_flux * C_var`)
    and local-initialized (`C = C_var`) frames, returning the lower Rayleigh-Ritz variational
    energy state `|psi> = C |phi_MPS>`.
    """
    r_flx = km_cpp.run_camps(
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        mode=2,
        use_flux_init=True,
        polish_sweeps=2,
        seed=seed,
        n_trials=n_trials,
    )
    r_loc = km_cpp.run_camps(
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        mode=2,
        use_flux_init=False,
        polish_sweeps=2,
        seed=seed + 10007,
        n_trials=n_trials,
    )
    return r_flx if float(r_flx["energy"]) <= float(r_loc["energy"]) else r_loc


def _perturbative_majorana_energy_3x3(h_val: float, e0_maj: float, chi2_coeff: float) -> float:
    """2nd-order + Kitaev 3rd-order perturbative energy reference around the h=0 Majorana QSL."""
    return e0_maj - 0.5 * chi2_coeff * (h_val ** 2)


def run_benchmark_suite(quick: bool = False) -> dict:
    t_start_all = time.perf_counter()
    if quick:
        h_grid = [0.0, 0.25, 0.50, 0.85]
        chi_low, chi_high, chi_p30 = 10, 16, 16
        sweeps_18, sweeps_30 = 8, 8
        trials_18, trials_30 = 2, 2
        chi_scan_list = [6, 10, 16]
    else:
        h_grid = [0.00, 0.06, 0.14, 0.22, 0.32, 0.42, 0.50, 0.58, 0.66, 0.74, 0.82, 0.92, 1.02]
        chi_low, chi_high, chi_p30 = 16, 28, 32
        sweeps_18, sweeps_30 = 13, 13
        trials_18, trials_30 = 4, 3
        chi_scan_list = [4, 8, 12, 16, 24, 32]

    print(f"Running Magnetic-Field Kitaev CAMPS Suite (HAS_CPP={HAS_CPP}, quick={quick})...", flush=True)

    # 1. 3x3 Cylinder (P = 18) AFM Kitaev [111] scan against exact 2^18 Lanczos ED & Majorana
    scan_18 = []
    e0_maj_18 = 0.0
    for idx_h, h_val in enumerate(h_grid):
        t0 = time.perf_counter()
        hc = h_val / math.sqrt(3.0)
        if HAS_CPP:
            km = cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, hc, hc, hc, False, True)
            if idx_h == 0:
                e0_maj_18 = float(km.zero_field_majorana_ground_energy())
            ed = km.exact_ground_state_ed(max_iter=200, tol=1e-12, seed=42 + idx_h)
            r_mps = km.run_camps(
                chi_max=chi_low, n_sweeps=sweeps_18, mode=0, seed=100 + idx_h, n_trials=trials_18
            )
            r_flx = km.run_camps(
                chi_max=chi_low, n_sweeps=sweeps_18, mode=1, use_flux_init=True, seed=200 + idx_h, n_trials=trials_18
            )
            r_cam16 = _run_best_camps_cpp(km, chi_low, sweeps_18, trials_18, 300 + 31 * idx_h)
            r_cam28 = _run_best_camps_cpp(km, chi_high, sweeps_18, trials_18, 700 + 31 * idx_h)
        else:
            py_m = KitaevMagneticHoneycomb(
                3, 3, jx=-1.0, jy=-1.0, jz=-1.0, h_field=(hc, hc, hc), bc_x="open", bc_y="periodic"
            )
            if idx_h == 0:
                e0_maj_18 = py_m.zero_field_majorana_ground_energy()
            ed = py_m.exact_ground_state_ed(max_iter=160)
            r_mps = CliffordAugmentedMPS(py_m, chi_max=chi_low, mode="mps", seed=100 + idx_h).run(n_sweeps=8)
            r_flx = CliffordAugmentedMPS(py_m, chi_max=chi_low, mode="flux_mps", seed=200 + idx_h).run(n_sweeps=8)
            r_cam16 = CliffordAugmentedMPS(py_m, chi_max=chi_low, mode="camps", seed=300 + idx_h).run(n_sweeps=8)
            r_cam28 = CliffordAugmentedMPS(py_m, chi_max=chi_high, mode="camps", seed=400 + idx_h).run(n_sweeps=8)

        dt = time.perf_counter() - t0
        e_ed = float(ed["energy"])
        s_ed = float(ed["half_cut_entropy"])
        s_cam = float(r_cam28["mps_half_cut_entropy"])
        removed_frac = max(0.0, 1.0 - s_cam / max(1e-12, s_ed))

        rec = {
            "h": round(h_val, 4),
            "e_ed_per_spin": e_ed / 18.0,
            "e_mps16_per_spin": float(r_mps["energy"]) / 18.0,
            "e_flux16_per_spin": float(r_flx["energy"]) / 18.0,
            "e_camps16_per_spin": float(r_cam16["energy"]) / 18.0,
            "e_camps28_per_spin": float(r_cam28["energy"]) / 18.0,
            "err_mps16": max(1e-15, abs(float(r_mps["energy"]) - e_ed) / 18.0),
            "err_flux16": max(1e-15, abs(float(r_flx["energy"]) - e_ed) / 18.0),
            "err_camps16": max(1e-15, abs(float(r_cam16["energy"]) - e_ed) / 18.0),
            "err_camps28": max(1e-15, abs(float(r_cam28["energy"]) - e_ed) / 18.0),
            "s_half_ed": s_ed,
            "s_half_mps16": float(r_mps["mps_half_cut_entropy"]),
            "s_half_camps16": float(r_cam16["mps_half_cut_entropy"]),
            "s_half_camps28": s_cam,
            "clifford_removed_fraction": removed_frac,
            "flux_ed": float(ed["mean_flux"]),
            "flux_mps16": float(r_mps["mean_flux"]),
            "flux_camps28": float(r_cam28["mean_flux"]),
            "mag111_ed": float(ed["mag_111"]),
            "mag111_camps28": float(r_cam28["mag_111"]),
            "elapsed_s": round(dt, 3),
        }
        scan_18.append(rec)
        print(
            f"  [3x3 P=18] h={h_val:.2f} | dE/P: MPS({chi_low})={rec['err_mps16']:.2e}, "
            f"CAMPS({chi_low})={rec['err_camps16']:.2e}, CAMPS({chi_high})={rec['err_camps28']:.2e} | "
            f"S_half: ED={s_ed:.3f} -> CAMPS={s_cam:.3f} ({100*removed_frac:.1f}% removed) | "
            f"<W>={rec['flux_ed']:.3f}/{rec['flux_camps28']:.3f} ({dt:.2f}s)",
            flush=True,
        )

    # Fit 2nd-order low-field magnetic susceptibility from h=0 -> h_1 to show perturbative departure
    if len(scan_18) >= 2 and scan_18[1]["h"] > 0:
        dh = scan_18[1]["h"]
        de = (scan_18[0]["e_ed_per_spin"] - scan_18[1]["e_ed_per_spin"]) * 18.0
        chi2_fit = 2.0 * de / (dh * dh)
    else:
        chi2_fit = 8.0
    for rec in scan_18:
        e_pert = _perturbative_majorana_energy_3x3(rec["h"], e0_maj_18, chi2_fit) / 18.0
        rec["e_pert_per_spin"] = e_pert
        rec["err_pert"] = max(1e-15, abs(e_pert - rec["e_ed_per_spin"]))

    # 2. Bond-dimension & runtime scaling at h = 0.00 and h = 0.22 on 3x3 cylinder (P = 18)
    chi_scaling = []
    for h_test in (0.00, 0.22):
        hc = h_test / math.sqrt(3.0)
        if HAS_CPP:
            km_t = cpp.KitaevMagneticCampsCpp(3, 3, -1.0, -1.0, -1.0, hc, hc, hc, False, True)
            e_ref = float(km_t.exact_ground_state_ed(max_iter=200, tol=1e-12, seed=42)["energy"])
            for chi_v in chi_scan_list:
                t_m0 = time.perf_counter()
                rm = km_t.run_camps(chi_max=chi_v, n_sweeps=11, mode=0, seed=55, n_trials=2)
                dt_m = time.perf_counter() - t_m0

                t_c0 = time.perf_counter()
                rc = km_t.run_camps(chi_max=chi_v, n_sweeps=11, mode=2, use_flux_init=True, seed=55, n_trials=2)
                dt_c = time.perf_counter() - t_c0
                chi_scaling.append(
                    {
                        "h": h_test,
                        "chi": chi_v,
                        "err_mps": max(1e-15, abs(float(rm["energy"]) - e_ref) / 18.0),
                        "err_camps": max(1e-15, abs(float(rc["energy"]) - e_ref) / 18.0),
                        "time_mps_s": round(dt_m, 4),
                        "time_camps_s": round(dt_c, 4),
                        "s_half_camps": float(rc["mps_half_cut_entropy"]),
                    }
                )

    # 3. Beyond-ED 5x3 Cylinder (P = 30 spins, dim = 2^30 = 1.07e9) [111] Phase Scan
    scan_30 = []
    e0_maj_30 = 0.0
    if HAS_CPP:
        for idx_h, h_val in enumerate(h_grid):
            t0 = time.perf_counter()
            hc = h_val / math.sqrt(3.0)
            km30 = cpp.KitaevMagneticCampsCpp(5, 3, -1.0, -1.0, -1.0, hc, hc, hc, False, True)
            if idx_h == 0:
                e0_maj_30 = float(km30.zero_field_majorana_ground_energy())
            rc30 = _run_best_camps_cpp(km30, chi_p30, sweeps_30, trials_30, 900 + 37 * idx_h)
            dt = time.perf_counter() - t0
            scan_30.append(
                {
                    "h": round(h_val, 4),
                    "energy_per_spin": float(rc30["energy_per_spin"]),
                    "flux": float(rc30["mean_flux"]),
                    "mag111": float(rc30["mag_111"]),
                    "s_half_camps": float(rc30["mps_half_cut_entropy"]),
                    "elapsed_s": round(dt, 3),
                }
            )
            print(
                f"  [5x3 P=30 dim=2^30] h={h_val:.2f} | E/P={rc30['energy_per_spin']:.6f} "
                f"(h=0 Maj/P={e0_maj_30/30.0:.6f}) | <W>={rc30['mean_flux']:.3f} "
                f"m111={rc30['mag_111']:.3f} S_CAMPS={rc30['mps_half_cut_entropy']:.3f} ({dt:.2f}s)",
                flush=True,
            )

    total_wall = round(time.perf_counter() - t_start_all, 2)
    return {
        "chi_low": chi_low,
        "chi_high": chi_high,
        "chi_p30": chi_p30,
        "e0_majorana_18_per_spin": e0_maj_18 / 18.0,
        "e0_majorana_30_per_spin": (e0_maj_30 / 30.0) if e0_maj_30 != 0.0 else None,
        "total_wall_s": total_wall,
        "scan_18": scan_18,
        "chi_scaling": chi_scaling,
        "scan_30": scan_30,
    }


def render_png(data: dict, out_png: pathlib.Path) -> None:
    W, H = 1260, 445
    chi_lo = int(data["chi_low"])
    chi_hi = int(data["chi_high"])
    chi_30 = int(data["chi_p30"])
    scan18 = data["scan_18"]
    scan30 = data.get("scan_30", [])
    tot_s = float(data["total_wall_s"])

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; '
        'background:#f8fafc;">'
    ]

    headers = [
        (
            16,
            404,
            '(a) [111] Field Energy Error |Δ<tspan font-style="italic">E</tspan>|/<tspan font-style="italic">P</tspan> vs Exact 2<tspan dy="-4" font-size="8.5">18</tspan><tspan dy="4" dx="3">ED</tspan>',
            f"3×3 AFM Kitaev cylinder (P = 18): MPS vs C_flux-MPS vs CAMPS (χ = {chi_lo}, {chi_hi})",
        ),
        (
            432,
            396,
            '(b) Stabilizer vs Non-Clifford ("Magic") Entanglement',
            "Half-cylinder cut S_ED(h) vs post-Clifford S_CAMPS(h) (Li–Qian–Qin 2026)",
        ),
        (
            840,
            404,
            '(c) Phase Diagram ⟨<tspan font-style="italic">W</tspan><tspan dy="2.5" font-size="9">p</tspan><tspan dy="-2.5" dx="3">⟩ &amp; </tspan><tspan font-style="italic">m</tspan><tspan dy="2.5" font-size="8.2">[111]</tspan><tspan dy="-2.5" dx="3.5">up to </tspan><tspan dx="2.5" font-style="italic">P</tspan> = 30 (2<tspan dy="-4" font-size="8.5">30</tspan><tspan dy="4">)</tspan>',
            f"3×3 ED/CAMPS + 5×3 cylinder CAMPS (χ = {chi_30}) in {tot_s:.0f} s (C++20 + GCD)",
        ),
    ]
    for px, pw, title_mk, sub_mk in headers:
        svg.append(
            f'<rect x="{px}" y="14" width="{pw}" height="{H - 28}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{px + 14}" y="36" fill="#0f172a" font-size="12.8" font-weight="700">{title_mk}</text>')
        svg.append(f'<text x="{px + 14}" y="53" fill="#475569" font-size="10.0">{sub_mk}</text>')
        svg.append(f'<line x1="{px + 12}" y1="62" x2="{px + pw - 12}" y2="62" stroke="#e2e8f0" stroke-width="1"/>')

    h_max = max(float(r["h"]) for r in scan18)

    # ================= PANEL (a): Log10 Energy Error |E - E_ED| / P =================
    ax0, ay0, aw, ah = 58.0, 80.0, 344.0, 258.0
    log_min, log_max = -7.5, -0.3

    def map_a(hv: float, err_v: float) -> tuple[float, float]:
        lv = max(log_min, min(log_max, math.log10(max(1e-15, err_v))))
        xx = ax0 + (hv / h_max) * aw
        yy = ay0 + ah - ((lv - log_min) / (log_max - log_min)) * ah
        return xx, yy

    # Shade AFM Kitaev intermediate QSL window (h_c1 ~ 0.42, h_c2 ~ 0.74)
    x_hc1, _ = map_a(0.42, 1e-3)
    x_hc2, _ = map_a(0.74, 1e-3)
    svg.append(
        f'<rect x="{x_hc1:.1f}" y="{ay0}" width="{max(0.0, x_hc2 - x_hc1):.1f}" height="{ah}" fill="#fef3c7" opacity="0.52"/>'
    )

    for exp_y in (-7, -6, -5, -4, -3, -2, -1):
        _, yy = map_a(0.0, 10.0 ** exp_y)
        svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(
            f'<text x="{ax0 - 34:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.2">10<tspan dy="-3.5" font-size="7.2">{exp_y}</tspan></text>'
        )

    for xv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        if xv > h_max + 0.01:
            continue
        xx, _ = map_a(xv, 1e-3)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0 + ah}" x2="{xx:.1f}" y2="{ay0 + ah + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{ay0 + ah + 16:.1f}" fill="#475569" font-size="9.4">{xv:.1f}</text>')

    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
    svg.append(
        f'<text x="{ax0 + 115:.1f}" y="{ay0 + ah + 33:.1f}" fill="#1e293b" font-size="10.3" font-weight="600">Magnetic field h_[111] / |J|</text>'
    )

    series_a = [
        ("err_pert", "#94a3b8", "4 3", 1.5, f"h=0 Majorana + h² pert."),
        ("err_mps16", "#ef4444", "", 2.0, f"Standard MPS (χ={chi_lo})"),
        ("err_flux16", "#f59e0b", "", 1.9, f"C_flux-MPS (χ={chi_lo})"),
        ("err_camps16", "#0ea5e9", "", 2.1, f"CAMPS (χ={chi_lo})"),
        ("err_camps28", "#4f46e5", "", 2.4, f"CAMPS (χ={chi_hi})"),
    ]
    for key, col, dash, sw_w, _ in series_a:
        pts = []
        for r in scan18:
            if key == "err_pert" and float(r["h"]) == 0.0:
                continue
            pts.append(map_a(float(r["h"]), float(r[key])))
        if len(pts) >= 2:
            d_str = " M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<path d="{d_str[1:]}" fill="none" stroke="{col}" stroke-width="{sw_w}"{dash_attr}/>')
        if not dash:
            for x, y in pts:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="{col}"/>')

    # Legend (a)
    lx_a, ly_a = ax0 + 8, ay0 + ah + 47
    for idx_s, (_, col, dash, _, lbl) in enumerate(series_a):
        col_x = lx_a + (idx_s % 3) * 116
        row_y = ly_a + (idx_s // 3) * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'<line x1="{col_x}" y1="{row_y - 3}" x2="{col_x + 15}" y2="{row_y - 3}" stroke="{col}" stroke-width="2.1"{dash_attr}/>'
        )
        svg.append(f'<text x="{col_x + 19}" y="{row_y}" fill="#334155" font-size="8.9">{lbl}</text>')

    # ================= PANEL (b): Entanglement Entropy Decomposition =================
    bx0, by0, bw, bh = 470.0, 80.0, 340.0, 258.0
    s_top = max(3.5, max(float(r["s_half_ed"]) for r in scan18) * 1.12)

    def map_b(hv: float, sv: float) -> tuple[float, float]:
        xx = bx0 + (hv / h_max) * bw
        yy = by0 + bh - (min(max(sv, 0.0), s_top) / s_top) * bh
        return xx, yy

    bx_hc1, _ = map_b(0.42, 0.0)
    bx_hc2, _ = map_b(0.74, 0.0)
    svg.append(
        f'<rect x="{bx_hc1:.1f}" y="{by0}" width="{max(0.0, bx_hc2 - bx_hc1):.1f}" height="{bh}" fill="#fef3c7" opacity="0.52"/>'
    )

    for sv_y in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        if sv_y > s_top * 0.99:
            continue
        _, yy = map_b(0.0, sv_y)
        if sv_y > 0:
            svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{bx0 - 26:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.2">{sv_y:.1f}</text>')

    for xv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        if xv > h_max + 0.01:
            continue
        xx, _ = map_b(xv, 0.0)
        svg.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{by0 + bh + 16:.1f}" fill="#475569" font-size="9.4">{xv:.1f}</text>')

    # Shaded polygon between S_ED and S_CAMPS = Clifford-removed stabilizer entanglement!
    pts_ed_b = [map_b(float(r["h"]), float(r["s_half_ed"])) for r in scan18]
    pts_cam_b = [map_b(float(r["h"]), float(r["s_half_camps28"])) for r in scan18]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pts_ed_b + list(reversed(pts_cam_b))))
    svg.append(f'<polygon points="{poly_pts}" fill="#6366f1" opacity="0.17"/>')

    d_ed_b = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_ed_b)
    d_cam_b = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_cam_b)
    svg.append(f'<path d="{d_ed_b}" fill="none" stroke="#0f172a" stroke-width="2.3"/>')
    svg.append(f'<path d="{d_cam_b}" fill="none" stroke="#4f46e5" stroke-width="2.4"/>')
    for x, y in pts_ed_b:
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="#0f172a"/>')
    for x, y in pts_cam_b:
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="#4f46e5"/>')

    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')
    rem0 = 100.0 * float(scan18[0]["clifford_removed_fraction"])
    svg.append(
        f'<text x="{bx0 + 12:.1f}" y="{by0 + 20:.1f}" fill="#3730a3" font-size="9.6" font-weight="700">'
        f"Clifford removes {rem0:.0f}% of S_EE at h = 0</text>"
    )
    svg.append(
        f'<text x="{bx_hc1 + 6:.1f}" y="{by0 + 36:.1f}" fill="#b45309" font-size="8.9" font-weight="700">'
        "Intermediate QSL magic peak</text>"
    )
    svg.append(
        f'<text x="{bx0 + 112:.1f}" y="{by0 + bh + 33:.1f}" fill="#1e293b" font-size="10.3" font-weight="600">Magnetic field h_[111] / |J|</text>'
    )
    # Legend (b)
    ly_b = by0 + bh + 50
    svg.append(f'<line x1="{bx0 + 6}" y1="{ly_b - 3}" x2="{bx0 + 22}" y2="{ly_b - 3}" stroke="#0f172a" stroke-width="2.3"/>')
    svg.append(f'<text x="{bx0 + 26}" y="{ly_b}" fill="#334155" font-size="9.0">Exact physical S_ED (2¹⁸)</text>')
    svg.append(f'<line x1="{bx0 + 172}" y1="{ly_b - 3}" x2="{bx0 + 188}" y2="{ly_b - 3}" stroke="#4f46e5" stroke-width="2.4"/>')
    svg.append(f'<text x="{bx0 + 192}" y="{ly_b}" fill="#334155" font-size="9.0">Residual S_CAMPS (non-Clifford)</text>')
    svg.append(f'<rect x="{bx0 + 6}" y="{ly_b + 8}" width="14" height="8" fill="#6366f1" opacity="0.28"/>')
    svg.append(f'<text x="{bx0 + 26}" y="{ly_b + 15}" fill="#334155" font-size="8.9">Shaded gap = Clifford-removed stabilizer entanglement ΔS</text>')

    # ================= PANEL (c): <W_p> & m_[111] Phase Scan (P=18 & P=30) + Chi Table =================
    cx0, cy0, cw, ch = 880.0, 80.0, 344.0, 188.0
    y_min_c, y_max_c = -0.06, 1.06

    def map_c(hv: float, yv: float) -> tuple[float, float]:
        xx = cx0 + (hv / h_max) * cw
        yy = cy0 + ch - ((min(max(yv, y_min_c), y_max_c) - y_min_c) / (y_max_c - y_min_c)) * ch
        return xx, yy

    cx_hc1, _ = map_c(0.42, 0.0)
    cx_hc2, _ = map_c(0.74, 0.0)
    svg.append(
        f'<rect x="{cx_hc1:.1f}" y="{cy0}" width="{max(0.0, cx_hc2 - cx_hc1):.1f}" height="{ch}" fill="#fef3c7" opacity="0.52"/>'
    )
    svg.append(f'<text x="{cx0 + 22:.1f}" y="{cy0 + 62:.1f}" fill="#0f766e" font-size="9.0" font-weight="700">Kitaev QSL</text>')
    svg.append(f'<text x="{cx_hc1 + 10:.1f}" y="{cy0 + 20:.1f}" fill="#b45309" font-size="9.0" font-weight="700">Int. QSL</text>')
    svg.append(f'<text x="{cx_hc2 + 12:.1f}" y="{cy0 + 20:.1f}" fill="#475569" font-size="9.0" font-weight="700">Polarized</text>')

    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, yy = map_c(0.0, yv)
        svg.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{cx0 - 28:.1f}" y="{yy + 3.3:.1f}" fill="#475569" font-size="8.9">{yv:.2f}</text>')

    for xv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        if xv > h_max + 0.01:
            continue
        xx, _ = map_c(xv, 0.0)
        svg.append(f'<line x1="{xx:.1f}" y1="{cy0 + ch}" x2="{xx:.1f}" y2="{cy0 + ch + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 8:.1f}" y="{cy0 + ch + 14:.1f}" fill="#475569" font-size="8.9">{xv:.1f}</text>')

    # Plot <W_p> and m_[111] for 3x3 ED, 3x3 CAMPS, and 5x3 (P=30) CAMPS
    pts_w18 = [map_c(float(r["h"]), float(r["flux_ed"])) for r in scan18]
    pts_m18 = [map_c(float(r["h"]), float(r["mag111_ed"])) for r in scan18]
    svg.append(f'<path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_w18) + '" fill="none" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="3 2"/>')
    svg.append(f'<path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_m18) + '" fill="none" stroke="#db2777" stroke-width="1.6" stroke-dasharray="3 2"/>')

    if scan30:
        pts_w30 = [map_c(float(r["h"]), float(r["flux"])) for r in scan30]
        pts_m30 = [map_c(float(r["h"]), float(r["mag111"])) for r in scan30]
        svg.append(f'<path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_w30) + '" fill="none" stroke="#0f766e" stroke-width="2.3"/>')
        svg.append(f'<path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts_m30) + '" fill="none" stroke="#be185d" stroke-width="2.3"/>')
        for x, y in pts_w30:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="#0f766e"/>')
        for x, y in pts_m30:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="#be185d"/>')

    svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>')

    ly_c = cy0 + ch + 27
    svg.append(f'<line x1="{cx0}" y1="{ly_c - 3}" x2="{cx0 + 15}" y2="{ly_c - 3}" stroke="#0f766e" stroke-width="2.3"/>')
    svg.append(f'<text x="{cx0 + 19}" y="{ly_c}" fill="#334155" font-size="8.7">⟨W_p⟩ P=30 CAMPS (dash: P=18 ED)</text>')
    svg.append(f'<line x1="{cx0 + 188}" y1="{ly_c - 3}" x2="{cx0 + 203}" y2="{ly_c - 3}" stroke="#be185d" stroke-width="2.3"/>')
    svg.append(f'<text x="{cx0 + 207}" y="{ly_c}" fill="#334155" font-size="8.7">m_[111] P=30 (dash: ED)</text>')

    # Compact Chi-Scaling Summary Table at bottom of Panel (c)
    tx0, ty0, tw, th = 856.0, 308.0, 374.0, 108.0
    svg.append(f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="{th}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(
        f'<text x="{tx0 + 10}" y="{ty0 + 16}" fill="#0f172a" font-size="9.4" font-weight="700">'
        "Bond-Dimension Scaling (3×3 Cylinder P = 18, h = 0.22 |J|)</text>"
    )
    svg.append(f'<line x1="{tx0 + 6}" y1="{ty0 + 22}" x2="{tx0 + tw - 6}" y2="{ty0 + 22}" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        f'<text x="{tx0 + 12}" y="{ty0 + 35}" fill="#475569" font-size="8.6" font-weight="700">χ</text>'
        f'<text x="{tx0 + 62}" y="{ty0 + 35}" fill="#475569" font-size="8.6" font-weight="700">MPS |ΔE|/P</text>'
        f'<text x="{tx0 + 152}" y="{ty0 + 35}" fill="#475569" font-size="8.6" font-weight="700">CAMPS |ΔE|/P</text>'
        f'<text x="{tx0 + 248}" y="{ty0 + 35}" fill="#475569" font-size="8.6" font-weight="700">Gain</text>'
        f'<text x="{tx0 + 306}" y="{ty0 + 35}" fill="#475569" font-size="8.6" font-weight="700">Time</text>'
    )
    rows_h22 = [r for r in data.get("chi_scaling", []) if abs(float(r["h"]) - 0.22) < 1e-6]
    if len(rows_h22) > 4:
        pick_idx = [0, len(rows_h22) // 3, (2 * len(rows_h22)) // 3, len(rows_h22) - 1]
        rows_h22 = [rows_h22[i] for i in dict.fromkeys(pick_idx)]
    for idx_r, rr in enumerate(rows_h22[:4]):
        ry = ty0 + 51 + idx_r * 15
        gain = float(rr["err_mps"]) / max(1e-15, float(rr["err_camps"]))
        svg.append(
            f'<text x="{tx0 + 12}" y="{ry}" fill="#0f172a" font-size="8.6" font-weight="600">{rr["chi"]}</text>'
            f'<text x="{tx0 + 62}" y="{ry}" fill="#dc2626" font-size="8.6">{rr["err_mps"]:.2e}</text>'
            f'<text x="{tx0 + 152}" y="{ry}" fill="#4f46e5" font-size="8.6" font-weight="600">{rr["err_camps"]:.2e}</text>'
            f'<text x="{tx0 + 248}" y="{ry}" fill="#0f766e" font-size="8.6" font-weight="700">{gain:.1f}x</text>'
            f'<text x="{tx0 + 306}" y="{ry}" fill="#475569" font-size="8.6">{rr["time_camps_s"]:.2f}s</text>'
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
            subprocess.run([rsvg, "-w", "2520", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2520", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke run writing to /tmp")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from saved JSON")
    args = parser.parse_args()

    if args.quick:
        tmp_dir = pathlib.Path(tempfile.gettempdir())
        json_path = tmp_dir / "kitaev_magnetic_field_camps_quick.json"
        png_path = tmp_dir / "kitaev_magnetic_field_camps_quick.png"
    else:
        json_path = ROOT / "docs" / "kitaev_magnetic_field_camps_results.json"
        png_path = ROOT / "docs" / "kitaev_magnetic_field_camps.png"

    if args.plot_only and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        data = run_benchmark_suite(quick=args.quick)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Saved {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)

    render_png(data, png_path)
    print(f"Wrote {png_path} ({png_path.stat().st_size:,d} bytes)", flush=True)


if __name__ == "__main__":
    main()
