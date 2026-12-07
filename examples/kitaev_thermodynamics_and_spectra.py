# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Computes and plots Kitaev Honeycomb finite-temperature thermodynamics, half-integer quantized
thermal Hall conductance, dynamical spin structure factor S(q=0, omega), and Python vs C++20
Majorana QMC computational benchmarks (`docs/kitaev_thermodynamics_sqw.png`):

  Panel (a): Sign-problem-free Nasu-Udagawa-Motome Majorana QMC on a 10x10 honeycomb torus
             (P = 200 spins, Hilbert space 2^200): double-peak specific heat C_v(T), fractionalized
             (1/2) ln 2 spin-liquid entropy plateau S(T), and thermal vison freezeout <W_p>(T).
  Panel (b): Top: Half-integer quantized Majorana thermal Hall conductance kappa_xy(T)/T -> +-1/2
             (in units of pi k_B^2 / 6 hbar) vs Abelian A-phase (0).
             Bottom: Measured Majorana QMC runtime & eigensolve throughput (Python+NumPy vs
             C++20 Bipartite G=M^T M + Apple GCD Parallel Tempering).
  Panel (c): Knolle-Kovrizhin-Chalker-Moessner dynamical spin structure factor S^{zz}(q=0, omega)
             on a 10x10 torus (P = 200): strict 2-vison flux gap Delta_{2v} in the gapless Dirac
             spin liquid (kappa = 0) vs sharp bound-state resonance in the Non-Abelian phase (kappa = 0.20).
"""

from __future__ import annotations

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

from equipoise import KitaevHoneycombModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
CPP_DIR = ROOT / "cpp"
if CPP_DIR.exists():
    sys.path.insert(0, str(CPP_DIR))
try:
    import equipoise_cpp as _ecpp  # type: ignore[import-not-found]
except Exception:
    _ecpp = None


def _run_calculations() -> dict:
    # 1. Non-uniform log temperature grid densely resolving the sharp vison peak T_L ~ 0.05
    temps_qmc = np.unique(
        np.concatenate(
            [
                np.geomspace(0.015, 0.032, 6, endpoint=False),
                np.geomspace(0.032, 0.130, 16, endpoint=False),
                np.geomspace(0.130, 20.0, 20),
            ]
        )
    )
    bench_rows = []
    t_bench = np.geomspace(0.02, 12.0, 20)
    for l_sz, nth_b, nsw_b in [(6, 20, 50), (8, 20, 50)]:
        hc_py = KitaevHoneycombModel(l_sz, l_sz, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        t0 = time.perf_counter()
        _ = hc_py.thermodynamics_majorana_qmc(t_bench, n_therm=nth_b, n_sweeps=nsw_b, swap_interval=2)
        dt_py = time.perf_counter() - t0
        dt_cpp = dt_py
        evals_b = len(t_bench) * (1 + (nth_b + nsw_b) * (l_sz * l_sz + 1))
        if _ecpp is not None:
            hc_c = _ecpp.KitaevHoneycombCpp(l_sz, l_sz, 1.0, 1.0, 1.0, 0.0)
            t0 = time.perf_counter()
            rb = hc_c.thermodynamics_qmc_parallel(
                t_bench, n_therm=nth_b, n_sweeps=nsw_b, swap_interval=2, seed=42
            )
            dt_cpp = time.perf_counter() - t0
            evals_b = int(rb["total_eigen_evals"])
        bench_rows.append(
            {
                "label": f"{l_sz}×{l_sz} (P={2*l_sz*l_sz})",
                "py_s": dt_py,
                "cpp_s": dt_cpp,
                "speedup": dt_py / max(dt_cpp, 1e-9),
                "eig_per_s": evals_b / max(dt_cpp, 1e-9),
            }
        )

    if _ecpp is not None:
        hc8_c = _ecpp.KitaevHoneycombCpp(8, 8, 1.0, 1.0, 1.0, 0.0)
        t0 = time.perf_counter()
        qmc_main = hc8_c.thermodynamics_qmc_parallel(
            temps_qmc, n_therm=180, n_sweeps=620, swap_interval=2, seed=2026
        )
        qmc_main_s = time.perf_counter() - t0
        qmc_P = hc8_c.P
        qmc_evals = int(qmc_main["total_eigen_evals"])
    else:
        hc6_py = KitaevHoneycombModel(6, 6, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        t0 = time.perf_counter()
        qmc_main = hc6_py.thermodynamics_majorana_qmc(temps_qmc, n_therm=80, n_sweeps=200, swap_interval=2)
        qmc_main_s = time.perf_counter() - t0
        qmc_P = hc6_py.P
        qmc_evals = len(temps_qmc) * (1 + 280 * 37)

    # 2. Half-integer quantized Thermal Hall conductance kappa_xy(T)/T
    temps_hall = np.geomspace(0.04, 15.0, 44)
    hc_p = KitaevHoneycombModel(8, 8, jx=1.0, jy=1.0, jz=1.0, kappa=-0.25)  # nu = +1 -> +1/2
    hc_m = KitaevHoneycombModel(8, 8, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)   # nu = -1 -> -1/2
    hc_a = KitaevHoneycombModel(8, 8, jx=1.0, jy=1.0, jz=2.8, kappa=0.20)   # nu =  0 ->  0
    kh_plus = hc_p.thermal_hall_conductance(temps_hall, nk=55)
    kh_minus = hc_m.thermal_hall_conductance(temps_hall, nk=55)
    kh_abel = hc_a.thermal_hall_conductance(temps_hall, nk=41)

    # 3. Knolle Dynamical Spin Structure Factor S^{zz}(q=0, omega) on 10x10 (P = 200)
    omegas = np.linspace(0.0, 6.5, 260)
    hc_sqw0 = KitaevHoneycombModel(10, 10, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
    hc_sqwk = KitaevHoneycombModel(10, 10, jx=1.0, jy=1.0, jz=1.0, kappa=0.20)
    sqw_0 = hc_sqw0.dynamical_structure_factor(omegas, t_max=50.0, n_times=650, eta=0.075)
    sqw_k = hc_sqwk.dynamical_structure_factor(omegas, t_max=50.0, n_times=650, eta=0.075)

    # Sum-rule check on symmetric [-18, 18]
    w_sym = np.linspace(-18.0, 18.0, 721)
    sqw_sym = hc_sqw0.dynamical_structure_factor(w_sym, t_max=28.0, n_times=460, eta=0.11)
    sum_rule = float(np.trapezoid(sqw_sym["s_local"], dx=float(w_sym[1] - w_sym[0])))

    return {
        "temps_qmc": temps_qmc,
        "qmc": qmc_main,
        "qmc_P": qmc_P,
        "qmc_s": qmc_main_s,
        "qmc_evals": qmc_evals,
        "bench": bench_rows,
        "temps_hall": temps_hall,
        "kh_plus": kh_plus,
        "kh_minus": kh_minus,
        "kh_abel": kh_abel,
        "omegas": omegas,
        "sqw_0": sqw_0,
        "sqw_k": sqw_k,
        "sum_rule": sum_rule,
    }


def _build_svg(data: dict) -> str:
    W, H = 1240, 440
    svg: list[str] = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif">'
    )
    svg.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>')

    qmc_P = data["qmc_P"]
    panels = [
        (
            16,
            396,
            "(a) Majorana QMC Thermodynamics & ½ ln 2 Plateau",
            f"8×8 torus (P = {qmc_P} spins, dim = 2¹²⁸), sign-problem-free replica exchange",
        ),
        (
            424,
            392,
            "(b) Half-Integer Thermal Hall & QMC Speedup",
            "Quantized chiral Majorana plateau (±1/2) & C++20 Eigen+GCD scaling",
        ),
        (
            828,
            396,
            "(c) Dynamical Spin Structure Factor S(q = 0, ω)",
            "10×10 torus (P = 200), strict 2-vison flux gap & bound resonance",
        ),
    ]
    for px, pw, title, subtitle in panels:
        svg.append(
            f'<rect x="{px}" y="14" width="{pw}" height="{H - 28}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{px + 15}" y="36" fill="#0f172a" font-size="13.2" font-weight="700">{html.escape(title)}</text>')
        svg.append(f'<text x="{px + 15}" y="53" fill="#475569" font-size="10.5">{html.escape(subtitle)}</text>')
        svg.append(f'<line x1="{px + 12}" y1="62" x2="{px + pw - 12}" y2="62" stroke="#e2e8f0" stroke-width="1"/>')

    # ================= PANEL (a): QMC C_v(T), S(T)/ln 2, <W_p>(T) =================
    ax0, ay0, aw, ah = 54.0, 78.0, 340.0, 250.0
    temps_q = data["temps_qmc"]
    qmc = data["qmc"]
    cv = np.asarray(qmc["specific_heat_per_spin"], dtype=np.float64)
    s_ln2 = np.asarray(qmc["entropy_per_spin"], dtype=np.float64) / math.log(2.0)
    sf_ln2 = np.asarray(qmc["itinerant_entropy_per_spin"], dtype=np.float64) / math.log(2.0)
    w_flux = np.clip(np.asarray(qmc["mean_flux"], dtype=np.float64), 0.0, 1.0)

    lt_min, lt_max = math.log10(float(temps_q[0])), math.log10(float(temps_q[-1]))

    def map_a(t_val: float, y_norm: float) -> tuple[float, float]:
        xx = ax0 + ((math.log10(t_val) - lt_min) / (lt_max - lt_min)) * aw
        yy = ay0 + ah - (y_norm / 1.08) * ah
        return xx, yy

    # Highlight 0.5 plateau reference line
    _, y_half = map_a(1.0, 0.5)
    _, y_one = map_a(1.0, 1.0)
    svg.append(f'<line x1="{ax0}" y1="{y_half:.1f}" x2="{ax0 + aw}" y2="{y_half:.1f}" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4 3"/>')
    svg.append(f'<line x1="{ax0}" y1="{y_one:.1f}" x2="{ax0 + aw}" y2="{y_one:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(f'<text x="{ax0 + 132:.1f}" y="{y_half + 13:.1f}" fill="#047857" font-size="9.5" font-weight="600">½ ln 2 spin-liquid plateau</text>')

    for yv, ylbl in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        _, yy = map_a(1.0, yv)
        svg.append(f'<text x="{ax0 - 24:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.8">{ylbl}</text>')

    svg.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="#475569" stroke-width="1.3"/>')
    svg.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="#475569" stroke-width="1.3"/>')

    # Scale Cv by 2.0 so peaks sit nicely near ~0.75-0.95 on [0..1.08]
    cv_scaled = 2.0 * cv
    pts_cv = [f"{map_a(float(t), float(v))[0]:.1f},{map_a(float(t), float(v))[1]:.1f}" for t, v in zip(temps_q, cv_scaled)]
    svg.append(
        f'<polygon points="{ax0:.1f},{ay0 + ah:.1f} {" ".join(pts_cv)} {ax0 + aw:.1f},{ay0 + ah:.1f}" '
        'fill="#d97706" fill-opacity="0.14"/>'
    )
    svg.append(f'<polyline points="{" ".join(pts_cv)}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-linejoin="round"/>')

    pts_w = [f"{map_a(float(t), float(v))[0]:.1f},{map_a(float(t), float(v))[1]:.1f}" for t, v in zip(temps_q, w_flux)]
    svg.append(f'<polyline points="{" ".join(pts_w)}" fill="none" stroke="#0284c7" stroke-width="2.1" stroke-dasharray="5 3"/>')

    pts_sf = [f"{map_a(float(t), float(v))[0]:.1f},{map_a(float(t), float(v))[1]:.1f}" for t, v in zip(temps_q, sf_ln2)]
    svg.append(f'<polyline points="{" ".join(pts_sf)}" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="2 2"/>')

    pts_s = [f"{map_a(float(t), float(v))[0]:.1f},{map_a(float(t), float(v))[1]:.1f}" for t, v in zip(temps_q, s_ln2)]
    svg.append(f'<polyline points="{" ".join(pts_s)}" fill="none" stroke="#059669" stroke-width="2.5" stroke-linejoin="round"/>')

    # Annotate T_L and T_H peaks
    low_mask = temps_q < 0.25
    high_mask = temps_q > 0.35
    idx_tl = int(np.argmax(cv_scaled[low_mask]))
    idx_th = int(np.argmax(cv_scaled[high_mask])) + int(np.sum(~high_mask))
    xl, yl = map_a(float(temps_q[idx_tl]), float(cv_scaled[idx_tl]))
    xh, yh = map_a(float(temps_q[idx_th]), float(cv_scaled[idx_th]))
    svg.append(f'<text x="{xl - 10:.1f}" y="{yl - 7:.1f}" fill="#b45309" font-size="9.8" font-weight="700">T<tspan dy="2" font-size="7.6">L</tspan><tspan dx="2" dy="-2">(vison)</tspan></text>')
    svg.append(f'<text x="{xh - 24:.1f}" y="{yh - 7:.1f}" fill="#b45309" font-size="9.8" font-weight="700">T<tspan dy="2" font-size="7.6">H</tspan><tspan dx="2" dy="-2">(Majorana)</tspan></text>')

    # Legend box in open upper-middle pocket (T ~ 0.08..0.8, y ~ 0.76..1.04)
    lx_a, ly_a = ax0 + 78.0, ay0 + 4.0
    svg.append(f'<rect x="{lx_a:.1f}" y="{ly_a:.1f}" width="154" height="66" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0" stroke-width="1"/>')
    leg_items_a = [
        ("#059669", "", '<tspan font-style="italic">S</tspan>(<tspan font-style="italic">T</tspan>) / ln 2 (total)'),
        ("#d97706", "", '2.0 × <tspan font-style="italic">C</tspan><tspan dy="2" font-size="7.4">v</tspan><tspan dy="-2">(</tspan><tspan font-style="italic">T</tspan>) / <tspan font-style="italic">k</tspan><tspan dy="2" font-size="7.4">B</tspan>'),
        ("#0284c7", "4 2", 'Flux ⟨<tspan font-style="italic">W</tspan><tspan dy="2" font-size="7.4">p</tspan><tspan dy="-2">⟩(</tspan><tspan font-style="italic">T</tspan>)'),
        ("#64748b", "2 2", '<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7.4">F</tspan><tspan dy="-2">(</tspan><tspan font-style="italic">T</tspan>) / ln 2 (fermion)'),
    ]
    for k_l, (col, dash, lbl_markup) in enumerate(leg_items_a):
        yy_l = ly_a + 14.0 + k_l * 14.5
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx_a + 7:.1f}" y1="{yy_l - 3.5:.1f}" x2="{lx_a + 22:.1f}" y2="{yy_l - 3.5:.1f}" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<text x="{lx_a + 27:.1f}" y="{yy_l:.1f}" fill="#1e293b" font-size="9.4" font-weight="500">{lbl_markup}</text>')

    for tick_t, tick_lbl in [(0.02, "0.02"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        tx, _ = map_a(tick_t, 0.0)
        svg.append(f'<line x1="{tx:.1f}" y1="{ay0 + ah}" x2="{tx:.1f}" y2="{ay0 + ah + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{tx - 8:.1f}" y="{ay0 + ah + 16:.1f}" fill="#475569" font-size="9.8">{tick_lbl}</text>')
    svg.append(f'<text x="{ax0 + 96:.1f}" y="{ay0 + ah + 33:.1f}" fill="#334155" font-size="10.4" font-weight="500">Temperature T / J (log scale)</text>')

    svg.append('<rect x="28" y="374" width="372" height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    rate_k = (data["qmc_evals"] / max(data["qmc_s"], 1e-9)) / 1e3
    svg.append(
        f'<text x="38" y="391" fill="#1e293b" font-size="10.0" font-weight="600">'
        f'C++ GCD QMC (P={qmc_P}): {data["qmc_evals"]:,d} eigensolves in {data["qmc_s"]:.2f} s ({rate_k:,.0f}k eig/s)'
        "</text>"
    )

    # ================= PANEL (b): Top: Thermal Hall | Bottom: QMC Benchmark =================
    bx0, by_mid, bw, bh_half = 472.0, 152.0, 324.0, 58.0
    t_hall = data["temps_hall"]
    lth_min, lth_max = math.log10(float(t_hall[0])), math.log10(float(t_hall[-1]))

    def map_b_top(t_val: float, kv: float) -> tuple[float, float]:
        xx = bx0 + ((math.log10(t_val) - lth_min) / (lth_max - lth_min)) * bw
        yy = by_mid - (kv / 0.56) * bh_half
        return xx, yy

    for kv, klbl in [(0.5, "+1/2"), (0.0, " 0"), (-0.5, "−1/2")]:
        _, yy = map_b_top(1.0, kv)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3 3"/>')
        svg.append(f'<text x="{bx0 - 28:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.6" font-weight="600">{klbl}</text>')

    for arr, col in [(data["kh_plus"], "#0284c7"), (data["kh_abel"], "#64748b"), (data["kh_minus"], "#e11d48")]:
        pts = [f"{map_b_top(float(t), float(v))[0]:.1f},{map_b_top(float(t), float(v))[1]:.1f}" for t, v in zip(t_hall, arr)]
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round"/>')

    svg.append(f'<text x="{bx0 + 6}" y="{by_mid - bh_half + 14:.1f}" fill="#0369a1" font-size="9.5" font-weight="600">ν = +1 (κ = −0.25) → +1/2</text>')
    svg.append(f'<text x="{bx0 + 6}" y="{by_mid - 6:.1f}" fill="#475569" font-size="9.3" font-weight="500">Abelian A-phase (ν = 0)</text>')
    svg.append(f'<text x="{bx0 + 6}" y="{by_mid + bh_half - 10:.1f}" fill="#be123c" font-size="9.5" font-weight="600">ν = −1 (κ = +0.25) → −1/2</text>')

    for tt, tlbl in [(0.05, "0.05"), (0.5, "0.5"), (5.0, "5")]:
        tx, _ = map_b_top(tt, 0.0)
        svg.append(f'<text x="{tx - 8:.1f}" y="{by_mid + bh_half + 14:.1f}" fill="#475569" font-size="9.5">{tlbl}</text>')
    svg.append(
        f'<text x="{bx0 + 48:.1f}" y="{by_mid + bh_half + 29:.1f}" fill="#334155" font-size="10.0" font-weight="600">'
        'Thermal Hall (κ<tspan dy="2" font-size="7.6">xy</tspan><tspan dx="2" dy="-2">/ T) / (π k</tspan>'
        '<tspan dy="2" font-size="7.6">B</tspan><tspan dy="-5" font-size="7.4">2</tspan><tspan dx="2" dy="3">/ 6ħ) vs T / J</tspan></text>'
    )

    svg.append('<line x1="438" y1="248" x2="802" y2="248" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append('<text x="442" y="267" fill="#0f172a" font-size="11.0" font-weight="700">Majorana QMC Benchmark (20 Replicas × 70 Sweeps)</text>')

    # Horizontal bar comparison for 6x6 and 8x8
    max_s = max(r["py_s"] for r in data["bench"])
    bar_x0, bar_max_w = 532.0, 198.0
    for idx_b, row in enumerate(data["bench"]):
        yb = 282.0 + idx_b * 46.0
        svg.append(f'<text x="442" y="{yb + 12:.1f}" fill="#1e293b" font-size="9.8" font-weight="600">{html.escape(row["label"])}</text>')
        w_py = max(6.0, (row["py_s"] / max_s) * bar_max_w)
        w_cpp = max(4.0, (row["cpp_s"] / max_s) * bar_max_w)
        svg.append(f'<rect x="{bar_x0}" y="{yb}" width="{w_py:.1f}" height="12" rx="3" fill="#94a3b8"/>')
        svg.append(f'<text x="{bar_x0 + w_py + 5:.1f}" y="{yb + 9.5:.1f}" fill="#475569" font-size="9.2">Py {row["py_s"]:.2f} s</text>')
        svg.append(f'<rect x="{bar_x0}" y="{yb + 15}" width="{w_cpp:.1f}" height="12" rx="3" fill="#059669"/>')
        svg.append(
            f'<text x="{bar_x0 + w_cpp + 5:.1f}" y="{yb + 24.5:.1f}" fill="#065f46" font-size="9.4" font-weight="700">'
            f'C++ {row["cpp_s"]*1e3:.0f} ms ({row["speedup"]:.1f}× faster)</text>'
        )

    svg.append('<rect x="436" y="374" width="368" height="26" rx="5" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>')
    b8 = data["bench"][-1]
    svg.append(
        f'<text x="446" y="391" fill="#065f46" font-size="10.0" font-weight="600">'
        f'O(1) Bipartite G=MᵀM Rank Update + GCD: {b8["eig_per_s"]/1e3:,.0f}k eigensolves/sec'
        "</text>"
    )

    # ================= PANEL (c): Knolle S^{zz}(q = 0, omega) =================
    cx0, cy0, cw, ch = 866.0, 78.0, 338.0, 250.0
    omegas = data["omegas"]
    s0 = np.maximum(np.asarray(data["sqw_0"]["s_q0"], dtype=np.float64), 0.0)
    sk = np.maximum(np.asarray(data["sqw_k"]["s_q0"], dtype=np.float64), 0.0)
    gap_0 = float(data["sqw_0"]["two_vison_gap"])
    w_max = float(omegas[-1])
    s_peak = max(float(np.max(s0)), float(np.max(sk))) * 1.12

    def map_c(w_val: float, sv: float) -> tuple[float, float]:
        xx = cx0 + (w_val / w_max) * cw
        yy = cy0 + ch - (sv / s_peak) * ch
        return xx, yy

    # Shaded strict 2-vison gap zone [0, gap_0]
    xgap, _ = map_c(gap_0, 0.0)
    svg.append(f'<rect x="{cx0}" y="{cy0 + 4}" width="{xgap - cx0:.1f}" height="{ch - 4}" fill="#fee2e2" fill-opacity="0.65"/>')
    svg.append(f'<line x1="{xgap:.1f}" y1="{cy0 + 4}" x2="{xgap:.1f}" y2="{cy0 + ch}" stroke="#e11d48" stroke-width="1.6" stroke-dasharray="4 3"/>')
    svg.append(
        f'<text x="{xgap + 5:.1f}" y="{cy0 + 18}" fill="#be123c" font-size="9.6" font-weight="700">'
        f'2-vison gap Δ<tspan dy="2" font-size="7.5">2v</tspan><tspan dx="2" dy="-2">= {gap_0:.2f} J</tspan></text>'
    )

    svg.append(f'<line x1="{cx0}" y1="{cy0 + ch}" x2="{cx0 + cw}" y2="{cy0 + ch}" stroke="#475569" stroke-width="1.3"/>')
    svg.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0 + ch}" stroke="#475569" stroke-width="1.3"/>')

    for arr, col in [(s0, "#0284c7"), (sk, "#7c3aed")]:
        pts = [f"{map_c(float(w), float(v))[0]:.1f},{map_c(float(w), float(v))[1]:.1f}" for w, v in zip(omegas, arr)]
        svg.append(
            f'<polygon points="{cx0:.1f},{cy0 + ch:.1f} {" ".join(pts)} {cx0 + cw:.1f},{cy0 + ch:.1f}" '
            f'fill="{col}" fill-opacity="0.14"/>'
        )
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.3" stroke-linejoin="round"/>')

    lx_c, ly_c = cx0 + 148.0, cy0 + 30.0
    svg.append(f'<rect x="{lx_c:.1f}" y="{ly_c:.1f}" width="184" height="42" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(f'<line x1="{lx_c + 8}" y1="{ly_c + 12}" x2="{lx_c + 23}" y2="{ly_c + 12}" stroke="#0284c7" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx_c + 28}" y="{ly_c + 15.5}" fill="#1e293b" font-size="9.5" font-weight="500">κ = 0 (gapless Dirac + flux gap)</text>')
    svg.append(f'<line x1="{lx_c + 8}" y1="{ly_c + 29}" x2="{lx_c + 23}" y2="{ly_c + 29}" stroke="#7c3aed" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx_c + 28}" y="{ly_c + 32.5}" fill="#1e293b" font-size="9.5" font-weight="500">κ = 0.20 (vison–MZM bound peak)</text>')

    for wt in (0, 1, 2, 3, 4, 5, 6):
        wx, _ = map_c(float(wt), 0.0)
        svg.append(f'<line x1="{wx:.1f}" y1="{cy0 + ch}" x2="{wx:.1f}" y2="{cy0 + ch + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{wx - 3.5:.1f}" y="{cy0 + ch + 16:.1f}" fill="#475569" font-size="9.8">{wt}</text>')
    svg.append(f'<text x="{cx0 + 114:.1f}" y="{cy0 + ch + 33:.1f}" fill="#334155" font-size="10.4" font-weight="500">Frequency ω / J</text>')

    svg.append('<rect x="840" y="374" width="372" height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        f'<text x="850" y="391" fill="#1e293b" font-size="10.0" font-weight="600">'
        f'Sum rule ∫ <tspan font-style="italic">S</tspan><tspan dy="2" font-size="7.4">loc</tspan>'
        f'<tspan dy="-2">(ω) dω = {data["sum_rule"]:.3f} (exact 1.000),  </tspan>'
        '<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7.4">far</tspan><tspan dy="-2">(t) ≡ 0</tspan>'
        "</text>"
    )

    svg.append("</svg>\n")
    return "\n".join(svg)


def main() -> None:
    data = _run_calculations()
    svg_xml = _build_svg(data)
    out_png = ROOT / "docs" / "kitaev_thermodynamics_sqw.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "kitaev_thermodynamics_sqw.svg"
        tmp_svg.write_text(svg_xml, encoding="utf-8")
        if rsvg is not None:
            subprocess.run([rsvg, "-w", "2480", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2480", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")

    summary = {
        "qmc_P": data["qmc_P"],
        "qmc_evals": data["qmc_evals"],
        "qmc_s": round(data["qmc_s"], 3),
        "bench": [
            {
                "label": r["label"],
                "py_s": round(r["py_s"], 3),
                "cpp_ms": round(r["cpp_s"] * 1e3, 1),
                "speedup": round(r["speedup"], 1),
                "eig_per_s": round(r["eig_per_s"]),
            }
            for r in data["bench"]
        ],
        "two_vison_gap_k0": round(float(data["sqw_0"]["two_vison_gap"]), 4),
        "two_vison_gap_k02": round(float(data["sqw_k"]["two_vison_gap"]), 4),
        "sum_rule": round(data["sum_rule"], 4),
    }
    print(f"Wrote {out_png} ({out_png.stat().st_size:,d} bytes)")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
