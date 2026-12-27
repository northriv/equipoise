# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Regenerates `docs/spin_wave_explorer.html` with Brillouin-zone-averaged LSWT ground-state
energies and ordered moments (`compute_brillouin_zone_ground_state(n_grid=96, shift=0.5)`)
and uniform-sense chiral Kagome DM (`Dz = 0.18 meV`), preserving the existing HTML layout
and Tab 1 order-by-disorder / 1-magnon ED parity payload.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "cpp"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from equipoise.lswt import (
    build_kagome_3sublattice_crystal_lswt,
    build_square_neel_crystal_lswt,
    build_triangular_3sublattice_crystal_lswt,
)
from equipoise.units import MEV_TO_GHZ


def _round_nested(arr: Any, ndigits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return round(float(a), ndigits)
    if a.ndim == 1:
        return [round(float(x), ndigits) for x in a]
    return [_round_nested(sub, ndigits=ndigits) for sub in a]


def _make_path(nodes: List[Tuple[str, np.ndarray]], seg_counts: List[int]) -> Tuple[np.ndarray, List[List[Any]]]:
    qs: List[np.ndarray] = []
    ticks: List[List[Any]] = []
    idx = 0
    for s_i, n_seg in enumerate(seg_counts):
        lbl_a, pa = nodes[s_i]
        _, pb = nodes[s_i + 1]
        if s_i == 0:
            ticks.append([0, lbl_a])
        t_vals = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float64)
        for k in range(0 if s_i == 0 else 1, n_seg + 1):
            qs.append((1.0 - t_vals[k]) * pa + t_vals[k] * pb)
        idx += n_seg
        ticks.append([idx, nodes[s_i + 1][0]])
    return np.asarray(qs, dtype=np.float64), ticks


def _build_model_entry(
    title: str,
    model: Any,
    spin_dirs: np.ndarray,
    nodes: List[Tuple[str, np.ndarray]],
    seg_counts: List[int],
    omega_grid: np.ndarray,
    *,
    is_flat_zero_mode: bool = False,
    eta_meV: float = 0.08,
) -> Dict[str, Any]:
    q_path, ticks = _make_path(nodes, seg_counts)
    spec = model.solve_spectrum(
        q_path,
        spin_dirs,
        omega_grid_meV=omega_grid,
        broadening_fwhm_meV=2.0 * eta_meV,
    )
    bz = model.compute_brillouin_zone_ground_state(
        spin_dirs,
        n_grid=96,
        shift=0.5,
        goldstone_cutoff_meV=1.0e-4,
    )
    e_cl = float(bz["classical_coherent_energy_per_spin_meV"])
    e_lswt = float(bz["lswt_ground_energy_per_spin_meV"])
    if is_flat_zero_mode or bz["ordered_spin_length_t0_mean"] is None:
        m_ord: float | None = None
    else:
        m_val = float(bz["ordered_spin_length_t0_mean"])
        m_ord = round(m_val, 5) if math.isfinite(m_val) else None

    om_q0 = np.asarray(spec["omegas_meV"][0], dtype=np.float64)
    pos_q0 = om_q0[om_q0 > 1.0e-4]
    esr_ghz = round(float(np.max(pos_q0)) * MEV_TO_GHZ, 3) if pos_q0.size > 0 else 0.0

    return {
        "title": title,
        "ticks": ticks,
        "omega_grid": _round_nested(omega_grid, 4),
        "bands": _round_nested(spec["omegas_meV"], 5),
        "ins": _round_nested(spec["ins_intensity_muB2_per_meV"], 4),
        "e_cl": round(e_cl, 6),
        "e_lswt": round(e_lswt, 6),
        "m_ord": m_ord,
        "para_res": float(spec.get("max_paraunitary_residual", spec.get("max_para_unitary_residual", 0.0))),
        "esr_GHz": esr_ghz,
    }


def main() -> None:
    html_path = ROOT / "docs" / "spin_wave_explorer.html"
    html_text = html_path.read_text(encoding="utf-8")

    m_data = re.search(r"const DATA = (\{.*?\});\n", html_text)
    if m_data is None:
        raise RuntimeError("Could not locate `const DATA = {...};` in docs/spin_wave_explorer.html")
    data = json.loads(m_data.group(1))

    omega_grid = np.linspace(0.0, 4.2, 110, dtype=np.float64)
    s3 = math.sqrt(3.0)

    # Hexagonal reciprocal path: Gamma -> K = (4*pi/3, 0) -> M = (0, 2*pi/sqrt(3)) -> Gamma
    hex_g = np.array([0.0, 0.0, 0.0])
    hex_k = np.array([4.0 * math.pi / 3.0, 0.0, 0.0])
    hex_m = np.array([0.0, 2.0 * math.pi / s3, 0.0])
    hex_nodes = [("Γ", hex_g), ("K", hex_k), ("M", hex_m), ("Γ", hex_g)]
    hex_segs = [25, 18, 24]

    # Square reciprocal path: Gamma -> X = (pi, 0) -> M = (pi, pi) -> Gamma
    sq_g = np.array([0.0, 0.0, 0.0])
    sq_x = np.array([math.pi, 0.0, 0.0])
    sq_m = np.array([math.pi, math.pi, 0.0])
    sq_nodes = [("Γ", sq_g), ("X", sq_x), ("M", sq_m), ("Γ", sq_g)]
    sq_segs = [22, 22, 23]

    m_tri120, n_tri120 = build_triangular_3sublattice_crystal_lswt(
        J_meV=1.0, Jz_meV=1.0, field_z_meV=0.0, state="120"
    )
    m_triuud, n_triuud = build_triangular_3sublattice_crystal_lswt(
        J_meV=1.0, Jz_meV=1.15, field_z_meV=1.725, state="uud"
    )
    m_kagflat, n_kagflat = build_kagome_3sublattice_crystal_lswt(
        J_meV=1.0, Jz_meV=1.0, Dm_z_meV=0.0, field_z_meV=0.0, state="q0_120"
    )
    m_kagdm, n_kagdm = build_kagome_3sublattice_crystal_lswt(
        J_meV=1.0, Jz_meV=1.0, Dm_z_meV=0.18, field_z_meV=0.0, state="q0_120"
    )
    m_sqcant, n_sqcant = build_square_neel_crystal_lswt(
        J_meV=1.0, Jz_meV=1.0, field_z_meV=1.60
    )

    data["lswt_models"] = {
        "tri_120": _build_model_entry(
            "Triangular 120° Coplanar AFM (h = 0, J = 1 meV)",
            m_tri120, n_tri120, hex_nodes, hex_segs, omega_grid,
        ),
        "tri_uud": _build_model_entry(
            "Triangular 1/3 Plateau Collinear uud (Jz = 1.15, h = 1.725 meV)",
            m_triuud, n_triuud, hex_nodes, hex_segs, omega_grid,
        ),
        "kag_flat": _build_model_entry(
            "Kagome q=0 120° Coplanar AFM (Dz = 0: Exact Flat Weathervane Band ω₁ ≡ 0)",
            m_kagflat, n_kagflat, hex_nodes, hex_segs, omega_grid, is_flat_zero_mode=True,
        ),
        "kag_dm": _build_model_entry(
            "Kagome q=0 120° Chiral AFM with Out-of-Plane DM (Dz = 0.18 meV)",
            m_kagdm, n_kagdm, hex_nodes, hex_segs, omega_grid,
        ),
        "sq_cant": _build_model_entry(
            "2D Square Canted AFM (h_z = 1.60 meV → Exact Larmor ESR ω = 1.6000 meV)",
            m_sqcant, n_sqcant, sq_nodes, sq_segs, omega_grid,
        ),
    }

    data_json = json.dumps(data, separators=(",", ":"), allow_nan=False)
    new_html = html_text[: m_data.start()] + f"const DATA = {data_json};\n" + html_text[m_data.end() :]
    old_kpi = '<div class="kpi"><div class="k">Ordered Moment ⟨S⟩_{T=0}</div><div class="v">${m.m_ord.toFixed(4)}</div></div>'
    new_kpi = '<div class="kpi"><div class="k">Ordered Moment ⟨S⟩_{T=0}</div><div class="v">${typeof m.m_ord === "number" ? m.m_ord.toFixed(4) : "not defined (flat zero mode)"}</div></div>'
    if old_kpi in new_html:
        new_html = new_html.replace(old_kpi, new_kpi, 1)

    html_path.write_text(new_html, encoding="utf-8")
    for k, v in data["lswt_models"].items():
        print(f"  {k}: e_cl={v['e_cl']:.6f}, e_lswt={v['e_lswt']:.6f}, m_ord={v['m_ord']}")
    print(f"Updated {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
