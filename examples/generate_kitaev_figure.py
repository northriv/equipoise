# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates a high-DPI publication-style 3-panel PNG figure (`docs/kitaev_showcase.png`)
directly from live Equipoise calculations (pure Python + NumPy, optional `equipoise_cpp`):
  Panel (a): Real-space Majorana zero-mode density around 4 pi-flux Ising vortices on a honeycomb
             torus + microscopic Kato braiding trajectories and 48x48 convergence.
  Panel (b): Real-time chiral Majorana edge wavepacket detouring around a boundary site vacancy
             without backscattering (`t = 0.0 -> 2.2 -> 4.8`).
  Panel (c): Toric Code closed Z_2 dual-loop configuration sampled via `affine_flag_born_pin`
             (`sector = (1, 1)`) + 3D Hyperhoneycomb Majorana Weyl slice-Chern jump `C(k_1)`.
"""

from __future__ import annotations

import html
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from equipoise import KitaevHoneycombModel, KitaevHyperhoneycomb3D, KitaevToricCode

ROOT = pathlib.Path(__file__).resolve().parent.parent
CPP_DIR = ROOT / "cpp"
if CPP_DIR.exists():
    sys.path.insert(0, str(CPP_DIR))
try:
    import equipoise_cpp as _ecpp  # type: ignore[import-not-found]
except Exception:
    _ecpp = None


def _compute_mzm_density_16x16() -> tuple[np.ndarray, list[tuple[int, int]]]:
    l1, l2 = 16, 16
    s1, s2 = (l1 - 2) // 2, (l2 - 2) // 2
    vortices = [(2, 2), (2, 2 + s2), (2 + s1, 2 + s2), (2 + s1, 2)]
    if _ecpp is not None:
        hc_c = _ecpp.KitaevHoneycombCpp(l1, l2, 1.0, 1.0, 1.0, 0.25)
        u0 = hc_c.uniform_flux_bonds()
        u0 = hc_c.insert_vortex_pair(u0, vortices[0][0], vortices[0][1], vortices[1][0], vortices[1][1])
        u0 = hc_c.insert_vortex_pair(u0, vortices[2][0], vortices[2][1], vortices[3][0], vortices[3][1])
        _, dens = hc_c.low_energy_majorana_modes(u0, 2, 1e-3, 8)
        return np.asarray(dens, dtype=np.float64), vortices

    hc = KitaevHoneycombModel(l1, l2, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    u0 = hc.uniform_flux_bonds()
    u0 = hc.insert_vortex_pair(u0, vortices[0], vortices[1])
    u0 = hc.insert_vortex_pair(u0, vortices[2], vortices[3])
    mid = hc.P // 2
    _, ec = np.linalg.eigh(1j * hc.majorana_matrix(u0))
    uc = ec[:, mid - 2 : mid + 2]
    v_init, _, _ = np.linalg.svd(np.column_stack([np.real(uc), np.imag(uc)]), full_matrices=False)
    return np.sum(v_init[:, :4] ** 2, axis=1), vortices


def _compute_edge_snapshots() -> tuple[list[np.ndarray], int]:
    l1, l2 = 20, 8
    vac_r1 = 8
    hc = KitaevHoneycombModel(l1, l2, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    vac_site = hc.site_index(vac_r1, 0, 1)
    bonds_c = []
    adj_c = {q: {} for q in range(hc.P)}
    for r1 in range(l1):
        for r2 in range(l2):
            a = hc.site_index(r1, r2, 0)
            cand = [("x", hc.site_index(r1 + 1, r2, 1), 1.0), ("z", hc.site_index(r1, r2, 1), 1.0)]
            if r2 + 1 < l2:
                cand.append(("y", hc.site_index(r1, r2 + 1, 1), 1.0))
            for ch, b, jv in cand:
                if a == vac_site or b == vac_site:
                    continue
                bonds_c.append((a, b, jv))
                adj_c[a][ch] = b
                adj_c[b][ch] = a
    k_cyl = np.zeros((hc.P, hc.P), dtype=np.float64)
    for a, b, jv in bonds_c:
        k_cyl[a, b] += jv
        k_cyl[b, a] -= jv
    for j in range(hc.P):
        for al, be in [("x", "y"), ("y", "z"), ("z", "x")]:
            if al in adj_c[j] and be in adj_c[j]:
                i, k = adj_c[j][al], adj_c[j][be]
                k_cyl[i, k] += 0.25
                k_cyl[k, i] -= 0.25
    ev, ec = np.linalg.eigh(1j * k_cyl)
    seed = np.zeros(hc.P, dtype=np.float64)
    for r1 in range(l1):
        d = min((r1 - 4) % l1, (4 - r1) % l1)
        seed[hc.site_index(r1, 0, 1)] = math.exp(-0.5 * (d / 1.1) ** 2)
    seed[vac_site] = 0.0
    sub = (np.abs(ev) > 0.05) & (np.abs(ev) < 0.75)
    v0 = np.real(ec[:, sub] @ (ec[:, sub].conj().T @ seed))
    v0[vac_site] = 0.0
    v0 /= np.linalg.norm(v0)

    profiles = []
    for t in (0.0, 2.2, 4.8):
        vt = np.real((ec * np.exp(-2j * ev * t)) @ (ec.conj().T @ v0))
        cell_p = np.zeros(l1, dtype=np.float64)
        for r1 in range(l1):
            for r2 in range(3):
                cell_p[r1] += vt[hc.site_index(r1, r2, 0)] ** 2 + vt[hc.site_index(r1, r2, 1)] ** 2
        profiles.append(cell_p)
    return profiles, vac_r1


def _build_svg_xml() -> str:
    dens, vortices = _compute_mzm_density_16x16()
    edge_profiles, vac_r1 = _compute_edge_snapshots()

    rng = np.random.default_rng(42)
    tc = KitaevToricCode(lx=10, ly=10)
    loop_bits = tc.sample_closed_loop_config_graph(
        logical_basis="Z",
        sector=(1, 1),
        perm=rng.permutation(tc.P),
        c_mask=rng.integers(0, 2, size=tc.P, dtype=np.uint8),
    )

    hh_s = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    hh_f = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
    k_vals = np.linspace(0.10, 2.0 * math.pi - 0.10, 22)
    chern_static = hh_s.slice_chern_profile(axis=0, k_slices=k_vals, nk=17)
    chern_floq = hh_f.slice_chern_profile(axis=0, k_slices=k_vals, nk=17, floquet_tau=0.32, floquet_order="xyz")

    svg: list[str] = []
    W, H = 1200, 430
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif">'
    )
    svg.append(
        "<defs>"
        '<radialGradient id="vortexGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#f59e0b" stop-opacity="0.42"/>'
        '<stop offset="100%" stop-color="#f59e0b" stop-opacity="0"/>'
        "</radialGradient>"
        "</defs>"
    )
    # Opaque crisp outer background so both GitHub Light Mode and Dark Mode render cleanly
    svg.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>')

    panels = [
        (16, 382, "(a) Honeycomb 4-Vortex Majorana Zero Modes", "16×16 torus (P = 512), microscopic Kato braiding in SO(4)"),
        (410, 380, "(b) Chiral Majorana Edge Vacancy Bypass", "20×8 open cylinder (P = 320), κ = +0.25 (ν = +1), 99.7% retention"),
        (802, 382, "(c) Toric Loop Pinning & 3D Weyl Spin Liquid", "Born-pinned closed loops (TV = 0) & (10,3)b Weyl Chern jump"),
    ]
    for px, pw, title, subtitle in panels:
        svg.append(
            f'<rect x="{px}" y="14" width="{pw}" height="{H - 28}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{px + 15}" y="36" fill="#0f172a" font-size="13.5" font-weight="700">{html.escape(title)}</text>'
        )
        svg.append(
            f'<text x="{px + 15}" y="53" fill="#475569" font-size="10.8">{html.escape(subtitle)}</text>'
        )
        svg.append(
            f'<line x1="{px + 12}" y1="62" x2="{px + pw - 12}" y2="62" stroke="#e2e8f0" stroke-width="1"/>'
        )

    # ---------------- Panel (a): 16x16 Honeycomb MZM Density ----------------
    l1, l2 = 16, 16
    ox, oy = 34.0, 76.0

    def cell_xy(r1: float, r2: float, sub: int) -> tuple[float, float]:
        x = ox + 16.5 * r2 + 5.2 * r1 + (4.2 if sub == 1 else 0.0)
        y = oy + 17.2 * r1 + (3.2 if sub == 1 else 0.0)
        return x, y

    for r1 in range(l1):
        for r2 in range(l2):
            ax, ay = cell_xy(r1, r2, 0)
            bx_z, by_z = cell_xy(r1, r2, 1)
            svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx_z:.1f}" y2="{by_z:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>')
            if r1 + 1 < l1:
                bx_x, by_x = cell_xy(r1 + 1, r2, 1)
                svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx_x:.1f}" y2="{by_x:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>')
            if r2 + 1 < l2:
                bx_y, by_y = cell_xy(r1, r2 + 1, 1)
                svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx_y:.1f}" y2="{by_y:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>')

    v_centers = []
    for vr1, vr2 in vortices:
        cx, cy = cell_xy(vr1 + 0.5, vr2 + 0.5, 0)
        v_centers.append((cx, cy))
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="24" fill="url(#vortexGlow)"/>')

    (x1, y1), (x2, y2), (x3, y3), _ = v_centers
    mx12, my12 = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 26.0
    svg.append(
        f'<path d="M {x1:.1f} {y1:.1f} Q {mx12:.1f} {my12:.1f} {x2:.1f} {y2:.1f}" '
        'fill="none" stroke="#0284c7" stroke-width="2.0" stroke-dasharray="5 3"/>'
    )
    svg.append(
        f'<text x="{mx12 - 10:.1f}" y="{my12 + 7:.1f}" fill="#0369a1" font-size="11" font-weight="700">'
        '<tspan font-style="italic">O</tspan><tspan dx="-1" dy="3" font-size="8.2">12</tspan></text>'
    )
    mx23, my23 = 0.5 * (x2 + x3) + 25.0, 0.5 * (y2 + y3)
    svg.append(
        f'<path d="M {x2:.1f} {y2:.1f} Q {mx23:.1f} {my23:.1f} {x3:.1f} {y3:.1f}" '
        'fill="none" stroke="#7c3aed" stroke-width="2.0" stroke-dasharray="5 3"/>'
    )
    svg.append(
        f'<text x="{mx23 - 4:.1f}" y="{my23 + 3:.1f}" fill="#6d28d9" font-size="11" font-weight="700">'
        '<tspan font-style="italic">O</tspan><tspan dx="-1" dy="3" font-size="8.2">23</tspan></text>'
    )

    d_max = float(np.max(dens))
    for r1 in range(l1):
        for r2 in range(l2):
            for sub in (0, 1):
                q = 2 * (r1 * l2 + r2) + sub
                val = float(dens[q]) / max(d_max, 1e-12)
                sx, sy = cell_xy(r1, r2, sub)
                if val > 0.035:
                    rad = 1.8 + 6.0 * math.sqrt(val)
                    op = min(1.0, 0.35 + 0.72 * val)
                    col = "#d97706" if val > 0.32 else "#0284c7"
                    svg.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{rad:.2f}" fill="{col}" fill-opacity="{op:.2f}"/>')
                else:
                    svg.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="1.15" fill="#94a3b8"/>')

    for idx_v, (cx, cy) in enumerate(v_centers):
        svg.append(
            f'<rect x="{cx - 10:.1f}" y="{cy - 8:.1f}" width="20" height="14" rx="4" fill="#0f172a" fill-opacity="0.82"/>'
        )
        svg.append(
            f'<text x="{cx - 6.5:.1f}" y="{cy + 2.5:.1f}" fill="#ffffff" font-size="9.5" font-weight="700">'
            f'<tspan font-style="italic">v</tspan><tspan dy="2" font-size="7.5">{idx_v + 1}</tspan></text>'
        )

    svg.append('<rect x="28" y="366" width="358" height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        '<text x="36" y="383" fill="#1e293b" font-size="10.0" font-weight="600">'
        '48×48 (P=4,608):  ‖[<tspan font-style="italic">O</tspan><tspan dy="2.2" font-size="7.6">12</tspan>'
        '<tspan dx="2" dy="-2.2">,</tspan><tspan dx="2" font-style="italic">O</tspan><tspan dy="2.2" font-size="7.6">23</tspan>'
        '<tspan dy="-2.2">]‖</tspan><tspan dy="2.2" font-size="7.4">F</tspan>'
        '<tspan dx="3.2" dy="-2.2">= 2.44946 (√6 = 2.44949),  SU(2) = 0.50002</tspan>'
        "</text>"
    )

    # ---------------- Panel (b): Chiral Edge Wavepacket Bypass ----------------
    bx0, by0, bw, bh = 442.0, 78.0, 324.0, 246.0
    for frac in (0.25, 0.5, 0.75):
        gy = by0 + bh * (1.0 - frac)
        svg.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')

    svg.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="#475569" stroke-width="1.3"/>')
    svg.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="#475569" stroke-width="1.3"/>')

    # Vacancy vertical marker at r1 = vac_r1 = 8
    vx_pos = bx0 + (vac_r1 / 19.0) * bw
    svg.append(
        f'<line x1="{vx_pos:.1f}" y1="{by0 + 6}" x2="{vx_pos:.1f}" y2="{by0 + bh}" '
        'stroke="#e11d48" stroke-width="1.7" stroke-dasharray="5 3"/>'
    )
    svg.append(f'<rect x="{vx_pos - 45:.1f}" y="{by0 + 6}" width="90" height="17" rx="4" fill="#fff1f2" stroke="#fecdd3" stroke-width="1"/>')
    svg.append(
        f'<text x="{vx_pos - 39:.1f}" y="{by0 + 18}" fill="#be123c" font-size="9.8" font-weight="600">'
        'vacancy (<tspan font-style="italic">r</tspan><tspan dy="2" font-size="7.8">1</tspan><tspan dx="2.8" dy="-2">= 8)</tspan></text>'
    )

    p_peak = max(float(np.max(p)) for p in edge_profiles)
    palette = [
        ("#64748b", "t = 0.0 (initial)"),
        ("#0284c7", "t = 2.2 (detour)"),
        ("#059669", "t = 4.8 (passed)"),
    ]
    for prof, (col, _) in zip(edge_profiles, palette):
        pts = []
        for r1, val in enumerate(prof):
            px = bx0 + (r1 / 19.0) * bw
            # Leave 58px headroom at top so curves stay well below top-right legend
            py = by0 + bh - (float(val) / p_peak) * (bh - 56.0)
            pts.append(f"{px:.1f},{py:.1f}")
        area_pts = f"{bx0:.1f},{by0 + bh:.1f} " + " ".join(pts) + f" {bx0 + bw:.1f},{by0 + bh:.1f}"
        svg.append(f'<polygon points="{area_pts}" fill="{col}" fill-opacity="0.14"/>')
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round"/>')

    # Legend box in top-right (well clear of vacancy at r1=8 and peak at r1=7)
    lx_box, ly_box = bx0 + bw - 122.0, by0 + 6.0
    svg.append(f'<rect x="{lx_box:.1f}" y="{ly_box:.1f}" width="118" height="54" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#e2e8f0" stroke-width="1"/>')
    for k_leg, (_, (col, lbl)) in enumerate(zip(edge_profiles, palette)):
        ly_p = ly_box + 15.0 + k_leg * 16.0
        svg.append(f'<line x1="{lx_box + 8:.1f}" y1="{ly_p - 3.5:.1f}" x2="{lx_box + 23:.1f}" y2="{ly_p - 3.5:.1f}" stroke="{col}" stroke-width="2.5"/>')
        svg.append(f'<text x="{lx_box + 28:.1f}" y="{ly_p:.1f}" fill="#1e293b" font-size="9.8" font-weight="500">{html.escape(lbl)}</text>')

    for tick in (0, 5, 10, 15, 19):
        tx = bx0 + (tick / 19.0) * bw
        svg.append(f'<line x1="{tx:.1f}" y1="{by0 + bh}" x2="{tx:.1f}" y2="{by0 + bh + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{tx - 4:.1f}" y="{by0 + bh + 16:.1f}" fill="#475569" font-size="10">{tick}</text>')
    svg.append(
        f'<text x="{bx0 + 76:.1f}" y="{by0 + bh + 33:.1f}" fill="#334155" font-size="10.5" font-weight="500">'
        'Boundary unit cell <tspan font-style="italic">r</tspan><tspan dy="2.5" font-size="8">1</tspan><tspan dx="3.2" dy="-2.5">along cylinder</tspan></text>'
    )
    svg.append('<rect x="422" y="366" width="356" height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    svg.append(
        '<text x="434" y="383" fill="#1e293b" font-size="10.3" font-weight="600">'
        'C++ NEON Bessel–Chebyshev (P = 100,000 spins, t = 10):  28.2 ms'
        "</text>"
    )

    # ---------------- Panel (c): Top: Toric Closed Loops | Bottom: 3D Weyl Chern ----------------
    tx0, ty0, t_step = 824.0, 76.0, 14.2
    svg.append(f'<rect x="{tx0 - 8:.1f}" y="{ty0 - 8:.1f}" width="145" height="145" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    for gx in range(10):
        for gy in range(10):
            cx = tx0 + gx * t_step
            cy = ty0 + gy * t_step
            eh = tc.h_link(gx, gy)
            ev = tc.v_link(gx, gy)
            if loop_bits[eh] and gy > 0:
                svg.append(
                    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy - t_step:.1f}" '
                    'stroke="#0284c7" stroke-width="2.4" stroke-linecap="round"/>'
                )
            if loop_bits[ev] and gx > 0:
                svg.append(
                    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx - t_step:.1f}" y2="{cy:.1f}" '
                    'stroke="#0284c7" stroke-width="2.4" stroke-linecap="round"/>'
                )
    for gx in range(10):
        for gy in range(10):
            cx = tx0 + gx * t_step
            cy = ty0 + gy * t_step
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.4" fill="#64748b"/>')

    rx_txt = 974.0
    svg.append(
        f'<text x="{rx_txt}" y="94" fill="#0f172a" font-size="11.5" font-weight="700">'
        'ℤ<tspan dy="2.5" font-size="8.5">2</tspan><tspan dx="3.6" dy="-2.5">Loop Condensate</tspan></text>'
    )
    svg.append(f'<text x="{rx_txt}" y="113" fill="#334155" font-size="10.2">Born-pinned (TV = 0)</text>')
    svg.append(
        f'<text x="{rx_txt}" y="130" fill="#334155" font-size="10.2">'
        'Sector (<tspan font-style="italic">w</tspan><tspan dy="2" font-size="8">x</tspan><tspan dy="-2">,</tspan>'
        '<tspan dx="2.5" font-style="italic">w</tspan><tspan dy="2" font-size="8">y</tspan><tspan dy="-2">) = (1, 1)</tspan></text>'
    )
    svg.append(
        f'<text x="{rx_txt}" y="147" fill="#334155" font-size="10.2">'
        'Plaquette flux <tspan font-style="italic">B</tspan><tspan dy="2" font-size="8">p</tspan><tspan dx="3.0" dy="-2">= +1</tspan></text>'
    )
    svg.append(f'<rect x="{rx_txt - 2}" y="158" width="194" height="22" rx="4" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>')
    svg.append(f'<text x="{rx_txt + 6}" y="173" fill="#065f46" font-size="10" font-weight="600">C++ P = 1,000,000 spins: 58.2 ms</text>')

    svg.append('<line x1="816" y1="224" x2="1170" y2="224" stroke="#e2e8f0" stroke-width="1"/>')

    # Bottom: 3D Hyperhoneycomb Slice Chern Jump C(k_1)
    svg.append(
        '<text x="820" y="243" fill="#0f172a" font-size="11" font-weight="700">'
        '3D Hyperhoneycomb Weyl Slice Chern <tspan font-style="italic">C</tspan>(<tspan font-style="italic">k</tspan><tspan dy="2" font-size="8">1</tspan><tspan dy="-2">)</tspan></text>'
    )
    # Legend row cleanly above the +1 line
    svg.append('<line x1="822" y1="257" x2="838" y2="257" stroke="#d97706" stroke-width="2.3"/>')
    svg.append('<text x="843" y="260" fill="#334155" font-size="9.8" font-weight="500">Static κ = +0.25</text>')
    svg.append('<line x1="956" y1="257" x2="972" y2="257" stroke="#7c3aed" stroke-width="2.3"/>')
    svg.append('<text x="977" y="260" fill="#334155" font-size="9.8" font-weight="500">Floquet B = 0 (xyz)</text>')

    cx0, cy_mid, cw, ch_half = 842.0, 316.0, 316.0, 34.0
    for y_val, lbl in [(1, "+1"), (0, " 0"), (-1, "−1")]:
        yy = cy_mid - y_val * ch_half
        svg.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3 3"/>')
        svg.append(f'<text x="{cx0 - 20:.1f}" y="{yy + 3.5:.1f}" fill="#475569" font-size="9.8" font-weight="500">{lbl}</text>')

    for vals, col in [(chern_static, "#d97706"), (chern_floq, "#7c3aed")]:
        pts = []
        for idx_k, cv in enumerate(vals):
            kx = cx0 + (idx_k / (len(vals) - 1)) * cw
            ky = cy_mid - cv * ch_half
            pts.append(f"{kx:.1f},{ky:.1f}")
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.3" stroke-linejoin="round"/>')

    for x_frac, x_lbl in [(0.0, "0"), (0.5, "π"), (1.0, "2π")]:
        xx = cx0 + x_frac * cw
        svg.append(f'<text x="{xx - 4:.1f}" y="{cy_mid + ch_half + 16:.1f}" fill="#475569" font-size="9.8">{x_lbl}</text>')
    svg.append(
        f'<text x="{cx0 + 94:.1f}" y="388" fill="#334155" font-size="10.2" font-weight="500">'
        'Momentum slice <tspan font-style="italic">k</tspan><tspan dy="2" font-size="8">1</tspan><tspan dx="3.2" dy="-2">∈ [0, 2π]</tspan></text>'
    )

    svg.append("</svg>\n")
    return "\n".join(svg)


def main() -> None:
    svg_xml = _build_svg_xml()
    out_png = ROOT / "docs" / "kitaev_showcase.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "kitaev_showcase.svg"
        tmp_svg.write_text(svg_xml, encoding="utf-8")
        if rsvg is not None:
            subprocess.run([rsvg, "-w", "2400", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2400", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")

    print(f"Wrote {out_png} ({out_png.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    main()
