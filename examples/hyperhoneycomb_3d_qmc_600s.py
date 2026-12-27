# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
High-precision (~1 hour class) multi-size C++20 Sign-Problem-Free Majorana Quantum Monte Carlo
finite-size scaling study of the 3D Hyperhoneycomb (10,3)b Kitaev Spin Liquid (beta-Li_2IrO_3;
Nasu, Udagawa & Motome, Phys. Rev. Lett. 113, 197205 (2014)):

  - Lattices: L = 3 (P = 108), L = 4 (P = 256), L = 5 (P = 500), L = 6 (P = 864, dim = 2^864)
  - N_T = 56 parallel-tempering temperature replicas with 25 ultra-dense replicas (dT/T = 1.67%)
    across the 3D topological loop-proliferation phase transition T_c / J ~ 0.021 - 0.026
  - Uses KAME-style exact geometric waiting-time tower selection + ping-pong probability cache
    (sum_p <= 3.0) paired with conservative vacuum-loop 2-stage delayed-acceptance Metropolis
  - Saves full numerical tables, MC sweep/step counts, replica swap rates, and 10-bin Jackknife
    errors to `docs/hyperhoneycomb_3d_qmc_results.json` (with incremental per-L checkpointing)
    and renders `docs/hyperhoneycomb_3d_qmc.png` (use `--plot-only` to re-render from saved JSON).
"""

from __future__ import annotations

import argparse
import html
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

import equipoise_cpp as cpp  # type: ignore[import-not-found]


def _build_temperature_grid() -> np.ndarray:
    # N_T = 56 replicas: 25 ultra-dense points (dT/T = 1.67%) across T_c(L=4..6) in [0.0195, 0.0295]
    return np.unique(
        np.concatenate(
            [
                np.geomspace(0.0050, 0.0125, 5, endpoint=False),
                np.geomspace(0.0125, 0.0195, 9, endpoint=False),
                np.geomspace(0.0195, 0.0295, 25, endpoint=False),
                np.geomspace(0.0295, 0.2400, 9, endpoint=False),
                np.geomspace(0.2400, 24.000, 8),
            ]
        )
    )


def run_qmc_suite(
    quick: bool = False,
    only_l: int | None = None,
    checkpoint_json: pathlib.Path | None = None,
) -> dict:
    temps = _build_temperature_grid()
    n_replicas = int(len(temps))
    if quick:
        schedule = [
            (3, 80, 240, 2, 10),
            (4, 30, 90, 1, 10),
        ]
    else:
        # High-precision ~1-hour multi-size 3D scaling schedule (N_T = 56 replicas):
        #   L=3 (3x3x3, P=108, n_flip=72):  4,000 sweeps (800 therm + 3,200 meas) -> 16.13M MC steps
        #   L=4 (4x4x4, P=256, n_flip=160): 1,300 sweeps (280 therm + 1,020 meas) -> 11.65M MC steps
        #   L=5 (5x5x5, P=500, n_flip=300):   250 sweeps ( 50 therm +   200 meas) ->  4.20M MC steps
        #   L=6 (6x6x6, P=864, n_flip=504):   450 sweeps ( 90 therm +   360 meas) -> 12.70M MC steps
        schedule = [
            (3, 800, 3200, 2, 10),
            (4, 280, 1020, 1, 10),
            (5, 50, 200, 1, 10),
            (6, 90, 360, 1, 10),
        ]

    if only_l is not None:
        schedule = [row for row in schedule if row[0] == only_l]
        if not schedule:
            raise ValueError(f"Requested --only-l={only_l} not in schedule")

    # Compute clean 2D Honeycomb reference (8x8, P=128) on the same temperature grid for 3D vs 2D contrast
    hc2d = cpp.KitaevHoneycombCpp(8, 8, 1.0, 1.0, 1.0, 0.0)
    t0_2d = time.perf_counter()
    res_2d = hc2d.thermodynamics_qmc_parallel(temps, n_therm=160, n_sweeps=480, swap_interval=2, seed=137)
    dt_2d = time.perf_counter() - t0_2d

    t_start_all = time.perf_counter()
    runs: list[dict] = []
    total_evals_all = int(res_2d["total_eigen_evals"])
    total_mc_steps_all = 0

    for L, n_therm, n_sweeps, sw_int, n_bins in schedule:
        hh = cpp.KitaevHyperhoneycomb3DCpp(L, L, L, 1.0, 1.0, 1.0)
        n_flip = 2 * (L**3) + 2 * (L**2)
        tot_sw = n_therm + n_sweeps
        mc_steps_per_rep = tot_sw * n_flip
        mc_steps_total = mc_steps_per_rep * n_replicas
        print(
            f"[3D Hyperhoneycomb QMC] Starting L={L} ({L}x{L}x{L}, P={hh.P} spins, dim=2^{hh.P}): "
            f"N_T={n_replicas} replicas, sweeps={tot_sw} ({n_therm}+{n_sweeps}), "
            f"MC_steps={mc_steps_total:,d} ({n_flip}/sweep/replica) ...",
            flush=True,
        )
        t0 = time.perf_counter()
        r = hh.thermodynamics_qmc_parallel(
            temps,
            n_therm=n_therm,
            n_sweeps=n_sweeps,
            swap_interval=sw_int,
            n_bins=n_bins,
            seed=2026 + 101 * L,
        )
        dt = time.perf_counter() - t0
        evals = int(r["total_eigen_evals"])
        total_evals_all += evals
        total_mc_steps_all += mc_steps_total

        # Locate critical peak inside T < 0.06
        t_arr = np.asarray(r["temperatures"], dtype=np.float64)
        cv_arr = np.asarray(r["specific_heat_per_spin"], dtype=np.float64)
        cve_arr = np.asarray(r["specific_heat_err"], dtype=np.float64)
        chi_arr = np.asarray(r["flux_susceptibility"], dtype=np.float64)
        crit_mask = t_arr < 0.06
        idx_cv_pk = int(np.argmax(cv_arr[crit_mask]))
        idx_chi_pk = int(np.argmax(chi_arr[crit_mask]))

        print(
            f"[3D Hyperhoneycomb QMC] Finished L={L} (P={hh.P}) in {dt:.2f} s ({dt/tot_sw:.2f} s/sw) | "
            f"MC_steps={mc_steps_total:,d} ({mc_steps_total/dt:,.0f} steps/s), eigs={evals:,d} ({evals/dt:,.0f} eig/s) | "
            f"T_c(Cv)={t_arr[idx_cv_pk]:.5f} (Cv_max={cv_arr[idx_cv_pk]:.4f}+-{cve_arr[idx_cv_pk]:.4f}), "
            f"T_c(chi_W)={t_arr[idx_chi_pk]:.5f} (chi_max={chi_arr[idx_chi_pk]:.2f}), "
            f"min_swap={float(np.min(r['swap_acceptance_rate'])):.2f}",
            flush=True,
        )

        runs.append(
            {
                "L": L,
                "P": hh.P,
                "n_replicas": n_replicas,
                "n_therm": n_therm,
                "n_sweeps": n_sweeps,
                "total_sweeps": tot_sw,
                "swap_interval": sw_int,
                "n_bins": n_bins,
                "flippable_bonds_per_sweep": n_flip,
                "mc_steps_per_replica": mc_steps_per_rep,
                "mc_steps_total": mc_steps_total,
                "elapsed_s": round(dt, 3),
                "total_eigen_evals": evals,
                "mc_steps_per_s": round(mc_steps_total / max(dt, 1e-9), 1),
                "eig_per_s": round(evals / max(dt, 1e-9), 1),
                "tc_cv": round(float(t_arr[idx_cv_pk]), 5),
                "cv_max_low": round(float(cv_arr[idx_cv_pk]), 5),
                "cv_max_low_err": round(float(cve_arr[idx_cv_pk]), 5),
                "tc_chi": round(float(t_arr[idx_chi_pk]), 5),
                "chi_max": round(float(chi_arr[idx_chi_pk]), 3),
                "min_swap_rate": round(float(np.min(r["swap_acceptance_rate"])), 4),
                "energy_per_spin": [round(float(x), 6) for x in r["energy_per_spin"]],
                "specific_heat_per_spin": [round(float(x), 6) for x in r["specific_heat_per_spin"]],
                "specific_heat_err": [round(float(x), 6) for x in r["specific_heat_err"]],
                "entropy_per_spin": [round(float(x), 6) for x in r["entropy_per_spin"]],
                "itinerant_entropy_per_spin": [round(float(x), 6) for x in r["itinerant_entropy_per_spin"]],
                "mean_flux_10": [round(float(x), 6) for x in r["mean_flux_10"]],
                "flux_susceptibility": [round(float(x), 5) for x in r["flux_susceptibility"]],
                "acceptance_rate": [round(float(x), 4) for x in r["acceptance_rate"]],
                "swap_acceptance_rate": [round(float(x), 4) for x in r["swap_acceptance_rate"]],
            }
        )

        if checkpoint_json is not None and only_l is None:
            partial_wall = time.perf_counter() - t_start_all + dt_2d
            ckpt = {
                "n_replicas": n_replicas,
                "temperatures": [round(float(x), 6) for x in temps],
                "total_wall_s": round(partial_wall, 2),
                "total_mc_steps": total_mc_steps_all,
                "total_eigen_evals": total_evals_all,
                "runs_3d": runs,
                "ref_2d_honeycomb_P128": {
                    "elapsed_s": round(dt_2d, 3),
                    "specific_heat_per_spin": [round(float(x), 6) for x in res_2d["specific_heat_per_spin"]],
                    "entropy_per_spin": [round(float(x), 6) for x in res_2d["entropy_per_spin"]],
                    "mean_flux": [round(float(x), 6) for x in res_2d["mean_flux"]],
                },
            }
            checkpoint_json.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_json.write_text(json.dumps(ckpt, indent=2, allow_nan=False), encoding="utf-8")
            print(f"[Checkpoint] Saved L<={L} progress to {checkpoint_json}", flush=True)

    total_wall_s = time.perf_counter() - t_start_all + dt_2d
    return {
        "n_replicas": n_replicas,
        "temperatures": [round(float(x), 6) for x in temps],
        "total_wall_s": round(total_wall_s, 2),
        "total_mc_steps": total_mc_steps_all,
        "total_eigen_evals": total_evals_all,
        "runs_3d": runs,
        "ref_2d_honeycomb_P128": {
            "elapsed_s": round(dt_2d, 3),
            "specific_heat_per_spin": [round(float(x), 6) for x in res_2d["specific_heat_per_spin"]],
            "entropy_per_spin": [round(float(x), 6) for x in res_2d["entropy_per_spin"]],
            "mean_flux": [round(float(x), 6) for x in res_2d["mean_flux"]],
        },
    }


def render_png(data: dict, out_png: pathlib.Path) -> None:
    W, H = 1260, 460
    svg: list[str] = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif">'
    )
    svg.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>')

    tot_s = data["total_wall_s"]
    runs = data["runs_3d"]
    n_rep = int(data.get("n_replicas", len(data["temperatures"])))
    tot_mc_m = sum(
        int(r.get("mc_steps_total", (r["n_therm"] + r["n_sweeps"]) * (2 * r["L"] ** 3 + 2 * r["L"] ** 2) * n_rep))
        for r in runs
    ) / 1e6
    max_p = runs[-1]["P"]
    l_list_str = ", ".join(str(r["L"]) for r in runs)
    time_lbl = f"{tot_s / 60.0:.1f} min" if tot_s >= 900.0 else f"{tot_s:.0f} s"

    header_markups = [
        (
            16,
            404,
            '(a) 3D Hyperhoneycomb Phase Transition <tspan font-style="italic">C</tspan><tspan dy="2.5" font-size="9.5">v</tspan><tspan dy="-2.5">(</tspan><tspan font-style="italic">T</tspan>)',
            f'Scaling L = {l_list_str} (up to P = {max_p}, dim = 2<tspan dy="-4" font-size="7.5">{max_p}</tspan><tspan dy="4">) vs 2D crossover</tspan>',
        ),
        (
            432,
            396,
            '(b) ½ ln 2 Entropy Plateau &amp; Loop Flux ⟨<tspan font-style="italic">W</tspan><tspan dy="2.5" font-size="9.5">10</tspan><tspan dy="-2.5">⟩(</tspan><tspan font-style="italic">T</tspan>)',
            '3D loop-proliferation <tspan font-style="italic">T</tspan><tspan dy="2" font-size="7.8">c</tspan><tspan dx="2.8" dy="-2">cliff vs itinerant Majorana</tspan><tspan dx="2.8" font-style="italic">T</tspan><tspan dy="2" font-size="7.8">H</tspan><tspan dx="2.5" dy="-2">≈ 1.5 J</tspan>',
        ),
        (
            840,
            404,
            '(c) 3D Loop Susceptibility χ<tspan dy="2.5" font-size="9.5">W</tspan><tspan dy="-2.5">(</tspan><tspan font-style="italic">T</tspan>) &amp; MC Step / Replica Table',
            f'<tspan font-style="italic">N</tspan><tspan dy="2" font-size="7.8">T</tspan><tspan dx="2" dy="-2">= {n_rep} replicas, {tot_mc_m:.1f}M MC bond-flip steps in {time_lbl} (C++20 + GCD)</tspan>',
        ),
    ]
    for px, pw, title_mk, sub_mk in header_markups:
        svg.append(
            f'<rect x="{px}" y="14" width="{pw}" height="{H - 28}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{px + 15}" y="36" fill="#0f172a" font-size="13.1" font-weight="700">{title_mk}</text>')
        svg.append(f'<text x="{px + 15}" y="53" fill="#475569" font-size="10.3">{sub_mk}</text>')
        svg.append(f'<line x1="{px + 12}" y1="62" x2="{px + pw - 12}" y2="62" stroke="#e2e8f0" stroke-width="1"/>')

    temps = np.asarray(data["temperatures"], dtype=np.float64)
    lt_min, lt_max = math.log10(float(temps[0])), math.log10(float(temps[-1]))
    colors_L = {3: "#94a3b8", 4: "#0ea5e9", 5: "#7c3aed", 6: "#e11d48"}

    # ================= PANEL (a): Specific Heat C_v(T) Scaling (3D L=3..6 vs 2D) =================
    ax0, ay0, aw, ah = 56.0, 78.0, 346.0, 258.0
    cv_max_all = max(max(r["specific_heat_per_spin"]) for r in runs)
    y_top_a = max(0.45, cv_max_all * 1.14)

    def map_a(tv: float, cv_v: float) -> tuple[float, float]:
        xx = ax0 + ((math.log10(tv) - lt_min) / (lt_max - lt_min)) * aw
        yy = ay0 + ah - (cv_v / y_top_a) * ah
        return xx, yy

    n_yticks = 4
    for yi in range(n_yticks + 1):
        yv = round((y_top_a * yi) / n_yticks, 2)
        _, yy = map_a(1.0, yv)
        if yi > 0:
            svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        lbl_y = f"{yv:.1f}" if y_top_a >= 8.0 else f"{yv:.2f}"
        svg.append(f'<text x="{ax0 - 28:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.5">{lbl_y}</text>')

    tc_ref = runs[-1]["tc_cv"]
    xtc, _ = map_a(tc_ref, 0.0)
    svg.append(f'<line x1="{xtc:.1f}" y1="{ay0 + 4}" x2="{xtc:.1f}" y2="{ay0 + ah}" stroke="#e11d48" stroke-width="1.3" stroke-dasharray="4 3"/>')
    svg.append(
        f'<text x="{xtc + 6:.1f}" y="{ay0 + 16:.1f}" fill="#be123c" font-size="9.4" font-weight="700">'
        f'<tspan font-style="italic">T</tspan><tspan dy="2" font-size="7.4">c</tspan><tspan dx="2" dy="-2">≈ {tc_ref:.4f} J</tspan></text>'
    )

    svg.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="#475569" stroke-width="1.3"/>')
    svg.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="#475569" stroke-width="1.3"/>')

    # 2D Honeycomb dashed reference curve
    cv_2d = np.asarray(data["ref_2d_honeycomb_P128"]["specific_heat_per_spin"], dtype=np.float64)
    pts_2d = [f"{map_a(float(t), float(min(v, y_top_a)))[0]:.1f},{map_a(float(t), float(min(v, y_top_a)))[1]:.1f}" for t, v in zip(temps, cv_2d)]
    svg.append(f'<polyline points="{" ".join(pts_2d)}" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="4 3"/>')

    for r in runs:
        L = r["L"]
        col = colors_L.get(L, "#0f172a")
        cvs = r["specific_heat_per_spin"]
        errs = r["specific_heat_err"]
        pts = [f"{map_a(float(t), float(v))[0]:.1f},{map_a(float(t), float(v))[1]:.1f}" for t, v in zip(temps, cvs)]
        if L == runs[-1]["L"]:
            svg.append(
                f'<polygon points="{ax0:.1f},{ay0 + ah:.1f} {" ".join(pts)} {ax0 + aw:.1f},{ay0 + ah:.1f}" '
                f'fill="{col}" fill-opacity="0.11"/>'
            )
        sw_w = "2.4" if L == runs[-1]["L"] else "2.0"
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw_w}" stroke-linejoin="round"/>')
        for t, v, e in zip(temps, cvs, errs):
            if e > 0.002 * y_top_a:
                xx, y_lo = map_a(float(t), max(0.0, float(v - e)))
                _, y_hi = map_a(float(t), min(y_top_a, float(v + e)))
                svg.append(f'<line x1="{xx:.1f}" y1="{y_lo:.1f}" x2="{xx:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="1.1"/>')

    leg_a = [(r["L"], colors_L.get(r["L"], "#0f172a"), "", f'3D L={r["L"]} (P={r["P"]})') for r in runs]
    leg_a.append((0, "#d97706", "4 3", "2D Honeycomb (P=128)"))
    lx_a, ly_a = ax0 + 168.0, ay0 + 4.0
    leg_h_a = 10.0 + len(leg_a) * 14.2
    svg.append(f'<rect x="{lx_a:.1f}" y="{ly_a:.1f}" width="174" height="{leg_h_a:.1f}" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#e2e8f0" stroke-width="1"/>')
    for idx_l, (_, col, dsh, txt) in enumerate(leg_a):
        yy_l = ly_a + 13.0 + idx_l * 14.2
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        svg.append(f'<line x1="{lx_a + 8}" y1="{yy_l - 3.5:.1f}" x2="{lx_a + 24}" y2="{yy_l - 3.5:.1f}" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<text x="{lx_a + 29}" y="{yy_l:.1f}" fill="#1e293b" font-size="9.2" font-weight="500">{html.escape(txt)}</text>')

    # Zoomed inset for y in [0, 0.36] positioned cleanly below the 5-row legend box
    ix0, iy0, iw, ih = ax0 + 148.0, ay0 + 108.0, 194.0, 96.0
    svg.append(f'<rect x="{ix0 - 6:.1f}" y="{iy0 - 15:.1f}" width="{iw + 10:.1f}" height="{ih + 29:.1f}" rx="5" fill="#f8fafc" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(
        f'<text x="{ix0 + 2:.1f}" y="{iy0 - 3.5:.1f}" fill="#334155" font-size="8.6" font-weight="600">'
        'Zoom [0, 0.35]: 2D vs 3D &amp; <tspan font-style="italic">T</tspan><tspan dy="1.8" font-size="6.8">H</tspan><tspan dx="2" dy="-1.8">peak</tspan></text>'
    )
    svg.append(f'<line x1="{ix0}" y1="{iy0 + ih}" x2="{ix0 + iw}" y2="{iy0 + ih}" stroke="#64748b" stroke-width="1"/>')
    svg.append(f'<line x1="{ix0}" y1="{iy0}" x2="{ix0}" y2="{iy0 + ih}" stroke="#64748b" stroke-width="1"/>')

    def map_ins(tv: float, cv_v: float) -> tuple[float, float]:
        xx = ix0 + ((math.log10(tv) - lt_min) / (lt_max - lt_min)) * iw
        yy = iy0 + ih - (min(cv_v, 0.36) / 0.36) * ih
        return xx, yy

    pts_2d_i = [f"{map_ins(float(t), float(v))[0]:.1f},{map_ins(float(t), float(v))[1]:.1f}" for t, v in zip(temps, cv_2d)]
    svg.append(f'<polyline points="{" ".join(pts_2d_i)}" fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="3 2"/>')
    for r in runs:
        col = colors_L.get(r["L"], "#0f172a")
        pts_i = [f"{map_ins(float(t), float(v))[0]:.1f},{map_ins(float(t), float(v))[1]:.1f}" for t, v in zip(temps, r["specific_heat_per_spin"])]
        svg.append(f'<polyline points="{" ".join(pts_i)}" fill="none" stroke="{col}" stroke-width="1.4" stroke-linejoin="round"/>')
    for it_v, it_l in [(0.02, "0.02"), (0.5, "0.5"), (10.0, "10")]:
        ix_t, _ = map_ins(it_v, 0.0)
        svg.append(f'<text x="{ix_t - 7:.1f}" y="{iy0 + ih + 10:.1f}" fill="#64748b" font-size="7.9">{it_l}</text>')

    for tt, tlbl in [(0.005, "0.005"), (0.02, "0.02"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        tx, _ = map_a(tt, 0.0)
        svg.append(f'<line x1="{tx:.1f}" y1="{ay0 + ah}" x2="{tx:.1f}" y2="{ay0 + ah + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{tx - 10:.1f}" y="{ay0 + ah + 16:.1f}" fill="#475569" font-size="9.5">{tlbl}</text>')
    svg.append(f'<text x="{ax0 + 98:.1f}" y="{ay0 + ah + 33:.1f}" fill="#334155" font-size="10.4" font-weight="500">Temperature T / J (log scale)</text>')

    r_top = runs[-1]
    peak_chain = " → ".join(f'{r["cv_max_low"]:.2f}' for r in runs)
    svg.append('<rect x="28" y="388" width="380" height="26" rx="5" fill="#fff1f2" stroke="#fecdd3" stroke-width="1"/>')
    svg.append(
        f'<text x="36" y="405" fill="#9f1239" font-size="9.5" font-weight="600">'
        f'3D Divergence: <tspan font-style="italic">C</tspan><tspan dy="2" font-size="7.4">v</tspan>'
        f'<tspan dy="-2">(</tspan><tspan font-style="italic">T</tspan><tspan dy="2" font-size="7.4">c</tspan>'
        f'<tspan dy="-2">) = {peak_chain} (P={r_top["P"]})</tspan>'
        "</text>"
    )

    # ================= PANEL (b): Entropy S(T)/ln 2 & Decagon Loop Order <W_10>(T) =================
    bx0, by0, bw, bh = 470.0, 78.0, 340.0, 258.0

    def map_b(tv: float, yv: float) -> tuple[float, float]:
        xx = bx0 + ((math.log10(tv) - lt_min) / (lt_max - lt_min)) * bw
        yy = by0 + bh - ((yv + 0.04) / 1.12) * bh
        return xx, yy

    for yv, ylbl in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        _, yy = map_b(1.0, yv)
        st_d = ' stroke-dasharray="4 3"' if yv == 0.5 else ""
        col_g = "#94a3b8" if yv == 0.5 else "#e2e8f0"
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="1"{st_d}/>')
        svg.append(f'<text x="{bx0 - 24:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.6">{ylbl}</text>')

    _, yh = map_b(1.0, 0.5)
    svg.append(f'<text x="{bx0 + 106:.1f}" y="{yh + 14:.1f}" fill="#047857" font-size="9.5" font-weight="600">½ ln 2 loop-gas plateau</text>')

    svg.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="#475569" stroke-width="1.3"/>')
    svg.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="#475569" stroke-width="1.3"/>')

    for r in runs:
        L = r["L"]
        col = colors_L.get(L, "#0284c7")
        w10 = r["mean_flux_10"]
        pts_w = [f"{map_b(float(t), float(v))[0]:.1f},{map_b(float(t), float(v))[1]:.1f}" for t, v in zip(temps, w10)]
        sw_w = "2.4" if L == r_top["L"] else "1.5"
        svg.append(f'<polyline points="{" ".join(pts_w)}" fill="none" stroke="{col}" stroke-width="{sw_w}" stroke-dasharray="5 2.5"/>')

    s_tot = np.asarray(r_top["entropy_per_spin"], dtype=np.float64) / math.log(2.0)
    s_fer = np.asarray(r_top["itinerant_entropy_per_spin"], dtype=np.float64) / math.log(2.0)
    pts_st = [f"{map_b(float(t), float(v))[0]:.1f},{map_b(float(t), float(v))[1]:.1f}" for t, v in zip(temps, s_tot)]
    pts_sf = [f"{map_b(float(t), float(v))[0]:.1f},{map_b(float(t), float(v))[1]:.1f}" for t, v in zip(temps, s_fer)]
    svg.append(f'<polyline points="{" ".join(pts_sf)}" fill="none" stroke="#64748b" stroke-width="1.7" stroke-dasharray="2 2"/>')
    svg.append(f'<polyline points="{" ".join(pts_st)}" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round"/>')

    r_prev = runs[-2] if len(runs) >= 2 else r_top
    lx_b, ly_b = bx0 + 76.0, by0 + 5.0
    svg.append(f'<rect x="{lx_b:.1f}" y="{ly_b:.1f}" width="184" height="68" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0" stroke-width="1"/>')
    leg_b = [
        ("#059669", "", f'<tspan font-style="italic">S</tspan>(<tspan font-style="italic">T</tspan>) / ln 2 (L={r_top["L"]}, P={r_top["P"]})'),
        (colors_L.get(r_top["L"], "#e11d48"), "5 2.5", f'⟨<tspan font-style="italic">W</tspan><tspan dy="2" font-size="7.3">10</tspan><tspan dy="-2">⟩(</tspan><tspan font-style="italic">T</tspan>) cliff (L={r_top["L"]})'),
        (colors_L.get(r_prev["L"], "#7c3aed"), "5 2.5", f'⟨<tspan font-style="italic">W</tspan><tspan dy="2" font-size="7.3">10</tspan><tspan dy="-2">⟩(</tspan><tspan font-style="italic">T</tspan>) (L={r_prev["L"]})'),
        ("#64748b", "2 2", 'Itinerant <tspan font-style="italic">S</tspan><tspan dy="2" font-size="7.3">F</tspan><tspan dy="-2">(</tspan><tspan font-style="italic">T</tspan>) / ln 2'),
    ]
    for idx_l, (col, dsh, mk_txt) in enumerate(leg_b):
        yy_l = ly_b + 14.0 + idx_l * 15.0
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        svg.append(f'<line x1="{lx_b + 8}" y1="{yy_l - 3.5:.1f}" x2="{lx_b + 24}" y2="{yy_l - 3.5:.1f}" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<text x="{lx_b + 29}" y="{yy_l:.1f}" fill="#1e293b" font-size="9.2" font-weight="500">{mk_txt}</text>')

    for tt, tlbl in [(0.005, "0.005"), (0.02, "0.02"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        tx, _ = map_b(tt, 0.0)
        svg.append(f'<line x1="{tx:.1f}" y1="{by0 + bh}" x2="{tx:.1f}" y2="{by0 + bh + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{tx - 10:.1f}" y="{by0 + bh + 16:.1f}" fill="#475569" font-size="9.5">{tlbl}</text>')
    svg.append(f'<text x="{bx0 + 96:.1f}" y="{by0 + bh + 33:.1f}" fill="#334155" font-size="10.4" font-weight="500">Temperature T / J (log scale)</text>')

    svg.append('<rect x="444" y="388" width="372" height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        f'<text x="454" y="405" fill="#1e293b" font-size="9.7" font-weight="600">'
        f'Two-scale separation: <tspan font-style="italic">T</tspan><tspan dy="2" font-size="7.3">c</tspan>'
        f'<tspan dx="2" dy="-2">/ J ≈ {tc_ref:.4f} vs</tspan>'
        f'<tspan dx="3" font-style="italic">T</tspan><tspan dy="2" font-size="7.3">H</tspan>'
        f'<tspan dx="2" dy="-2">/ J ≈ 1.50  (</tspan>'
        f'<tspan font-style="italic">T</tspan><tspan dy="2" font-size="7.3">c</tspan>'
        f'<tspan dx="1.5" dy="-2">/</tspan><tspan dx="1.5" font-style="italic">T</tspan><tspan dy="2" font-size="7.3">H</tspan>'
        f'<tspan dx="2" dy="-2">≈ {tc_ref / 1.50:.3f})</tspan>'
        "</text>"
    )

    # ================= PANEL (c): Top: Flux Susceptibility chi_W(T) | Bottom: MC Schedule Table =================
    cx0, cy0, cw, ch_top = 882.0, 74.0, 344.0, 134.0
    c_mask = temps <= 0.085
    t_crit = temps[c_mask]
    lc_min, lc_max = math.log10(float(t_crit[0])), math.log10(float(t_crit[-1]))
    chi_peak_all = max(max(np.asarray(r["flux_susceptibility"])[c_mask]) for r in runs) * 1.14

    def map_c(tv: float, chiv: float) -> tuple[float, float]:
        xx = cx0 + ((math.log10(tv) - lc_min) / (lc_max - lc_min)) * cw
        yy = cy0 + ch_top - (chiv / max(chi_peak_all, 1.0)) * ch_top
        return xx, yy

    svg.append(f'<line x1="{cx0}" y1="{cy0 + ch_top}" x2="{cx0 + cw}" y2="{cy0 + ch_top}" stroke="#475569" stroke-width="1.2"/>')
    svg.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0 + ch_top}" stroke="#475569" stroke-width="1.2"/>')

    for r in runs:
        L = r["L"]
        col = colors_L.get(L, "#0f172a")
        chi_sub = np.asarray(r["flux_susceptibility"], dtype=np.float64)[c_mask]
        pts_chi = [f"{map_c(float(t), float(v))[0]:.1f},{map_c(float(t), float(v))[1]:.1f}" for t, v in zip(t_crit, chi_sub)]
        if L == r_top["L"]:
            svg.append(
                f'<polygon points="{cx0:.1f},{cy0 + ch_top:.1f} {" ".join(pts_chi)} {cx0 + cw:.1f},{cy0 + ch_top:.1f}" '
                f'fill="{col}" fill-opacity="0.12"/>'
            )
        svg.append(f'<polyline points="{" ".join(pts_chi)}" fill="none" stroke="{col}" stroke-width="2.1" stroke-linejoin="round"/>')

    svg.append(
        f'<text x="{cx0 - 30:.1f}" y="{cy0 + 10:.1f}" fill="#475569" font-size="9.2">{chi_peak_all / 1.14:.0f}</text>'
    )
    svg.append(f'<text x="{cx0 - 16:.1f}" y="{cy0 + ch_top + 3:.1f}" fill="#475569" font-size="9.2">0</text>')
    for tt, tlbl in [(0.006, "0.006"), (0.012, "0.012"), (0.025, "0.025"), (0.06, "0.06")]:
        tx, _ = map_c(tt, 0.0)
        svg.append(f'<text x="{tx - 11:.1f}" y="{cy0 + ch_top + 13:.1f}" fill="#475569" font-size="9.1">{tlbl}</text>')
    svg.append(
        f'<text x="{cx0 + 10:.1f}" y="{cy0 + 15:.1f}" fill="#334155" font-size="9.4" font-weight="600">'
        'χ<tspan dy="2" font-size="7.4">W</tspan><tspan dy="-2">(</tspan><tspan font-style="italic">T</tspan>) = 4L³ Var(W̄'
        '<tspan dy="2" font-size="7.2">10</tspan><tspan dy="-2">) → </tspan>'
        f'{r_top["chi_max"]:.1f} (L={r_top["L"]})</text>'
    )

    svg.append('<line x1="852" y1="228" x2="1232" y2="228" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        f'<text x="856" y="244" fill="#0f172a" font-size="10.3" font-weight="700">'
        f'MC Schedule &amp; C++20 GCD Throughput (N<tspan dy="2" font-size="7.5">T</tspan><tspan dx="2" dy="-2">= {n_rep} Replicas)</tspan></text>'
    )

    y_tbl = 261.0
    svg.append('<text x="856" y="260" fill="#64748b" font-size="8.9" font-weight="600">Lattice (P)</text>')
    svg.append('<text x="936" y="260" fill="#64748b" font-size="8.9" font-weight="600">Sweeps (Th+Ms)</text>')
    svg.append(f'<text x="1040" y="260" fill="#64748b" font-size="8.9" font-weight="600">MC Steps ({n_rep}T)</text>')
    svg.append('<text x="1144" y="260" fill="#64748b" font-size="8.9" font-weight="600">Time (Rate)</text>')

    row_step = 20.5 if len(runs) >= 4 else 23.0
    for idx_r, r in enumerate(runs):
        yy = y_tbl + 17.5 + idx_r * row_step
        col = colors_L.get(r["L"], "#0f172a")
        tot_sw = int(r.get("total_sweeps", r["n_therm"] + r["n_sweeps"]))
        n_flip_sw = int(r.get("flippable_bonds_per_sweep", 2 * r["L"] ** 3 + 2 * r["L"] ** 2))
        mc_tot = int(r.get("mc_steps_total", tot_sw * n_flip_sw * n_rep))
        mc_m = mc_tot / 1e6
        rk = (mc_tot / max(float(r["elapsed_s"]), 1e-9)) / 1e3
        t_cell = f'{r["elapsed_s"] / 60.0:.1f}m' if float(r["elapsed_s"]) >= 1000.0 else f'{r["elapsed_s"]:.0f}s'
        svg.append(f'<text x="856" y="{yy:.1f}" fill="{col}" font-size="9.1" font-weight="700">{r["L"]}×{r["L"]}×{r["L"]} ({r["P"]})</text>')
        svg.append(f'<text x="936" y="{yy:.1f}" fill="#334155" font-size="8.9">{tot_sw:,d} ({r["n_therm"]}+{r["n_sweeps"]})</text>')
        svg.append(f'<text x="1040" y="{yy:.1f}" fill="#334155" font-size="8.9">{mc_m:.2f}M ({n_flip_sw}/sw)</text>')
        svg.append(f'<text x="1144" y="{yy:.1f}" fill="#0f172a" font-size="9.0" font-weight="600">{t_cell} ({rk:.0f}k/s)</text>')

    svg.append('<rect x="852" y="388" width="380" height="26" rx="5" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>')
    svg.append(
        f'<text x="862" y="405" fill="#065f46" font-size="9.5" font-weight="600">'
        f'N<tspan dy="2" font-size="7.3">T</tspan><tspan dx="2" dy="-2">= {n_rep} replicas | Min swap rate: {min(r["min_swap_rate"] for r in runs)*100:.0f}% | 10-bin Jackknife</tspan>'
        "</text>"
    )

    svg.append("</svg>\n")
    svg_xml = "\n".join(svg)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "hyperhoneycomb_3d_qmc.svg"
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
    parser.add_argument("--quick", action="store_true", help="Run fast ~15 s check instead of full L=3..6 precision suite")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from existing JSON results")
    parser.add_argument("--only-l", type=int, default=None, help="Recompute only a single lattice size L and merge into JSON")
    args = parser.parse_args()

    if args.quick:
        tmp_dir = pathlib.Path(tempfile.gettempdir())
        json_path = tmp_dir / "hyperhoneycomb_3d_qmc_quick.json"
        png_path = tmp_dir / "hyperhoneycomb_3d_qmc_quick.png"
    else:
        json_path = ROOT / "docs" / "hyperhoneycomb_3d_qmc_results.json"
        png_path = ROOT / "docs" / "hyperhoneycomb_3d_qmc.png"

    if args.plot_only and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
    elif args.only_l is not None and json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        upd = run_qmc_suite(quick=args.quick, only_l=args.only_l)
        new_run = upd["runs_3d"][0]
        merged_runs = [new_run if r["L"] == args.only_l else r for r in prev["runs_3d"]]
        if not any(r["L"] == args.only_l for r in prev["runs_3d"]):
            merged_runs.append(new_run)
        merged_runs.sort(key=lambda x: x["L"])
        data = {
            "n_replicas": upd["n_replicas"],
            "temperatures": upd["temperatures"],
            "total_wall_s": round(
                sum(float(r["elapsed_s"]) for r in merged_runs) + float(upd["ref_2d_honeycomb_P128"]["elapsed_s"]),
                2,
            ),
            "total_mc_steps": int(sum(int(r.get("mc_steps_total", 0)) for r in merged_runs)),
            "total_eigen_evals": int(sum(int(r["total_eigen_evals"]) for r in merged_runs)),
            "runs_3d": merged_runs,
            "ref_2d_honeycomb_P128": upd["ref_2d_honeycomb_P128"],
        }
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Updated L={args.only_l} in {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)
    else:
        ckpt_target = None if args.quick else json_path
        data = run_qmc_suite(quick=args.quick, checkpoint_json=ckpt_target)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)

    render_png(data, png_path)
    print(f"Wrote {png_path} ({png_path.stat().st_size:,d} bytes)", flush=True)


if __name__ == "__main__":
    main()
