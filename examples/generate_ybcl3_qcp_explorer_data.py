# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates certified numerical data (`docs/ybcl3_saturation_qcp_results.json`) for
`docs/ybcl3_saturation_qcp_explorer.html`, combining:

  1. Stage 1-2 `Yb^3+` (`4f^13`, `J = 7/2`) single-ion CEF + Kramers doublet projection,
  2. Quasi-2D dilute T-matrix magnon Bose-gas thermodynamics & `35Cl` NMR `1/T_1(T, H)`
     (`equipoise.bec_qcp.Quasi2DMagnonBECModel`),
  3. Exact conserved-`U(1)_{S^z}` full-spectrum thermodynamics on a 12-site (`3x2`)
     periodic honeycomb cluster (`exact_honeycomb_cluster_thermodynamics`),
  4. Sign-problem-free C++20 Syljuåsen-Sandvik Directed-Loop `SSE` Quantum Monte Carlo
     (`equipoise.sse_qmc.run_sse_thermodynamics`, `estimate_quasi2d_neel_temperature`,
     `build_stacked_honeycomb_3d_graph`, `estimate_3d_sse_winding_crossing`, and
     `continue_sse_dynamical_structure_factor`) on 2D `3x2` (`N = 12` exact ED cross-check),
     `6x6` (`N = 72`, `2^72`), `12x12` (`N = 288`, `2^288`) periodic honeycomb tori and
     direct 3D AA-stacked honeycomb tori (`4x4x4x2 = 128` vs `6x6x6x2 = 432`, `2^432`)
     across `H in [0, 7.6] T`.

Run from repository root:
    PYTHONPATH=src:cpp python examples/generate_ybcl3_qcp_explorer_data.py
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "cpp") not in sys.path:
    sys.path.insert(0, str(ROOT / "cpp"))

import equipoise as eq
from equipoise.bec_qcp import (
    YBCL3_DEFAULT_PRESET,
    YBCL3_MATSUMOTO2024_EXP_PHASE_BOUNDARY,
    Quasi2DMagnonBECModel,
    exact_honeycomb_cluster_thermodynamics,
    solve_ybcl3_single_ion_cef,
)
from equipoise.jkgamma import JKGammaJ3Honeycomb
from equipoise.lab import SpinModelSpec
from equipoise.sse_qmc import (
    audit_sse_sign_problem,
    build_stacked_honeycomb_3d_graph,
    continue_sse_dynamical_structure_factor,
    estimate_3d_sse_winding_crossing,
    estimate_quasi2d_neel_temperature,
    run_sse_thermodynamics,
    scan_sse_thermodynamic_map,
)
from equipoise.units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K, MUB_MEV_PER_T


def _r(arr: Any, digits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    return np.round(a, digits).tolist()


def _bilinear_resample_2d(
    t_src: np.ndarray,
    h_src: np.ndarray,
    z_src: np.ndarray,
    t_dst: np.ndarray,
    h_dst: np.ndarray,
) -> np.ndarray:
    """Positivity- and monotonicity-preserving 2D bilinear resampling `(t_src, h_src) -> (t_dst, h_dst)`."""
    z_mid = np.vstack([np.interp(h_dst, h_src, z_src[it, :]) for it in range(len(t_src))])
    return np.column_stack([np.interp(t_dst, t_src, z_mid[:, ih]) for ih in range(len(h_dst))])


def _compute_ybcl3_sse_thermo_map_payload(
    *,
    j_mev: float,
    g_mat: np.ndarray,
    temps_zoom_dst: np.ndarray,
    fields_zoom_dst: np.ndarray,
    temps_full_dst: np.ndarray,
    fields_full_dst: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes the sign-problem-free 2D `12x12x2` (`N = 288`, `2^288` states) Directed-Loop SSE QMC
    thermodynamic phase map (`C_mag/T`, `S_mag`, `dM/dT`) across `0.00 - 7.60 T` and `0.06 - 1.45 K`
    (pinned by exact high-T `U(inf) = 0` and `S(inf) = R ln 2` sum-rule anchors up to `22 K`).
    """
    spec288 = SpinModelSpec(
        family="kitaev_heisenberg", l1=12, l2=12, bc_x="periodic", bc_y="periodic", J=j_mev, K=0.0
    )
    qmc_t_nodes = np.linspace(0.06, 1.45, 22, dtype=np.float64)
    qmc_h_nodes = np.array(
        [
            0.00, 0.45, 0.90, 1.35, 1.80, 2.25, 2.70, 3.15, 3.60, 3.85,
            4.15, 4.45, 4.75, 5.00, 5.25, 5.45, 5.62, 5.78, 5.93, 6.08,
            6.28, 6.55, 6.85, 7.20, 7.60,
        ],
        dtype=np.float64,
    )
    n_th_map, n_sw_map, n_bin_map = 1100, 4400, 11
    t_m0 = time.perf_counter()
    res_map = scan_sse_thermodynamic_map(
        spec288,
        qmc_t_nodes,
        qmc_h_nodes,
        field_direction=(1.0, 0.0, 0.0),
        energy_unit="meV",
        g_tensor_override=g_mat,
        n_therm=n_th_map,
        n_sweeps=n_sw_map,
        n_bins=n_bin_map,
        seed=11400,
    )
    print(
        f"[sse-map-288] Full-field 2D SSE QMC thermodynamic map ({len(qmc_t_nodes)}x{len(qmc_h_nodes)} + high-T anchors, "
        f"N={res_map.num_sites}, Maxwell RMS={res_map.maxwell_rms_residual_muB_per_K:.4f} mu_B/K) "
        f"finished in {time.perf_counter() - t_m0:.2f}s"
    )

    def _pack_view(t_dst: np.ndarray, h_dst: np.ndarray) -> Dict[str, Any]:
        cot_v = _bilinear_resample_2d(qmc_t_nodes, qmc_h_nodes, res_map.specific_heat_over_T_J_per_mol_K2, t_dst, h_dst)
        s_v = _bilinear_resample_2d(qmc_t_nodes, qmc_h_nodes, res_map.entropy_J_per_mol_K, t_dst, h_dst)
        dmdt_v = _bilinear_resample_2d(qmc_t_nodes, qmc_h_nodes, res_map.dMdT_muB_per_K, t_dst, h_dst)
        ridge_v = np.interp(t_dst, qmc_t_nodes, res_map.entropy_ridge_field_T)
        sro_v = np.interp(h_dst, qmc_h_nodes, res_map.sro_ridge_T_K)
        return {
            "temperatures_K": _r(t_dst, 4),
            "fields_T": _r(h_dst, 4),
            "C_over_T": _r(cot_v, 4),
            "S_mol": _r(s_v, 4),
            "dMdT": _r(dmdt_v, 5),
            "entropy_ridge_T": _r(ridge_v, 4),
            "sro_ridge_T_K": _r(sro_v, 4),
        }

    return {
        "cluster": "12×12×2 (N = 288, 2²⁸⁸ states)",
        "num_sites": int(res_map.num_sites),
        "sweeps_per_point": n_sw_map,
        "bins": n_bin_map,
        "backend": res_map.backend_used,
        "maxwell_rms_residual": round(float(res_map.maxwell_rms_residual_muB_per_K), 5),
        "raw_temperatures_K": _r(qmc_t_nodes, 4),
        "raw_fields_T": _r(qmc_h_nodes, 3),
        "raw_sro_ridge_T_K": _r(res_map.sro_ridge_T_K, 4),
        "zoom": _pack_view(temps_zoom_dst, fields_zoom_dst),
        "full": _pack_view(temps_full_dst, fields_full_dst),
    }


def _estimate_bkt_crossing_K(temps_K: np.ndarray, rho_over_bkt: np.ndarray) -> float:
    """Linear interpolation in `rho_s / ((2/pi) k_B T) == 1.0` from low-T (>1) to high-T (<1)."""
    for i in range(len(temps_K) - 1):
        r0, r1 = float(rho_over_bkt[i]), float(rho_over_bkt[i + 1])
        if r0 >= 1.0 and r1 < 1.0:
            frac = (r0 - 1.0) / max(1.0e-12, r0 - r1)
            return float(temps_K[i] + frac * (temps_K[i + 1] - temps_K[i]))
    if float(rho_over_bkt[0]) < 1.0:
        return 0.0
    return float(temps_K[-1])


def _reciprocal_vectors_of_the_honeycomb() -> np.ndarray:
    """Reciprocal vectors (rows, 3 columns) to the cell vectors of the package, whose neighbouring sites are at distance 1."""
    cell = np.stack([JKGammaJ3Honeycomb.A1_VEC, JKGammaJ3Honeycomb.A2_VEC])
    return np.pad(2.0 * math.pi * np.linalg.inv(cell).T, ((0, 0), (0, 1)))


def _build_bz_path_gamma_k_m_gamma(n_seg: int = 24) -> np.ndarray:
    """Honeycomb BZ path `Gamma -> K -> M -> Gamma` in real-space `a1=(1,0), a2=(1/2, sqrt(3)/2)` units."""
    q_gamma = np.array([0.0, 0.0], dtype=np.float64)
    q_k = np.array([4.0 * math.pi / 3.0, 0.0], dtype=np.float64)
    q_m = np.array([math.pi, math.pi / math.sqrt(3.0)], dtype=np.float64)
    pts: List[np.ndarray] = []
    for a, b, include_end in ((q_gamma, q_k, False), (q_k, q_m, False), (q_m, q_gamma, True)):
        n_pts = n_seg + (1 if include_end else 0)
        for k in range(n_pts):
            u = float(k) / float(n_seg)
            pts.append((1.0 - u) * a + u * b)
    return np.asarray(pts, dtype=np.float64)


def main() -> None:
    t_start = time.perf_counter()

    # 1. Stage 1-2 Yb3+ CEF & Kramers ground doublet
    cef = solve_ybcl3_single_ion_cef()
    j_mev = float(YBCL3_DEFAULT_PRESET["J_xy_meV"])
    j_perp_over_j = float(YBCL3_DEFAULT_PRESET["J_perp_over_J"])
    g_a = float(cef["g_in_plane"])
    g_c = float(cef["g_out_of_plane"])
    g_mat = np.diag([g_a, g_a, g_c])

    bec_model = Quasi2DMagnonBECModel(
        J_xy_meV=j_mev,
        J_z_meV=j_mev,
        J_perp_over_J=j_perp_over_j,
        g_field=g_a,
    )
    h_s = float(bec_model.saturation_field_T)
    emu_to_mub_per_T = float(MUB_MEV_PER_T / CHI_ION_MEV_TO_EMU_PER_MOL)

    # 2. Tab 1 & Tab 2 quasi-2D Bose-gas phase diagram on near-saturation [3.6, 7.6] T & full-field [0.0, 7.6] T
    temps_map = np.linspace(0.06, 1.10, 32, dtype=np.float64)
    fields_zoom = np.linspace(3.60, 7.60, 41, dtype=np.float64)
    traj_map = bec_model.scan_phase_diagram(temps_map, fields_zoom)

    temps_map_full = np.linspace(0.06, 1.45, 32, dtype=np.float64)
    fields_map_full = np.linspace(0.00, 7.60, 49, dtype=np.float64)
    traj_map_full = bec_model.scan_phase_diagram(temps_map_full, fields_map_full)

    # Exact H >= H_s 1-magnon dispersions along Gamma -> K -> M -> Gamma
    q_path = _build_bz_path_gamma_k_m_gamma(24)
    disp_by_h: Dict[str, Dict[str, List[float]]] = {}
    for h_disp in (round(h_s, 3), 6.5, 7.3):
        h_eff = max(h_s, float(h_disp))
        om = bec_model.exact_high_field_magnon_dispersion_meV(q_path, h_eff)
        disp_by_h[f"{h_disp:.2f} T"] = {
            "acoustic_meV": _r(om[:, 0], 4),
            "optical_meV": _r(om[:, 1], 4),
        }

    # Comparison temperatures for M(H) & dM/dH(H) in Tab 2:
    cmp_temps = np.array([0.50, 1.10, 2.20], dtype=np.float64)
    traj_cmp_zoom = bec_model.scan_phase_diagram(cmp_temps, fields_zoom)
    ed12_zoom = exact_honeycomb_cluster_thermodynamics(
        cmp_temps, fields_zoom, l1=3, l2=2, J_xy_meV=j_mev, J_z_meV=j_mev, g_field=g_a
    )

    # Full-field [0.0, 7.6] T grids for dilute Bose-gas, 12-site ED, and N = 288 SSE QMC!
    fields_full_dense = np.linspace(0.0, 7.60, 77, dtype=np.float64)
    q2d_full_M: List[List[float]] = []
    q2d_full_dMdH: List[List[float]] = []
    q2d_full_valid: List[List[bool]] = []
    for tk in cmp_temps:
        row_m, row_chi, row_v = [], [], []
        for ht in fields_full_dense:
            pt = bec_model.point_state(float(tk), float(ht))
            row_m.append(round(float(pt.magnetization_muB), 4))
            row_chi.append(round(float(pt.dM_dH_muB_per_T), 4))
            row_v.append(bool(pt.within_dilute_window))
        q2d_full_M.append(row_m)
        q2d_full_dMdH.append(row_chi)
        q2d_full_valid.append(row_v)

    ed12_full = exact_honeycomb_cluster_thermodynamics(
        np.array([0.25, 0.50, 1.10, 2.20], dtype=np.float64),
        fields_full_dense,
        l1=3,
        l2=2,
        J_xy_meV=j_mev,
        J_z_meV=j_mev,
        g_field=g_a,
    )

    # 3. Sign-problem audit & N = 12 (3x2) exact ED <-> SSE QMC verification
    spec12 = SpinModelSpec(family="kitaev_heisenberg", l1=3, l2=2, bc_x="periodic", bc_y="periodic", J=j_mev, K=0.0)
    spec72 = SpinModelSpec(family="kitaev_heisenberg", l1=6, l2=6, bc_x="periodic", bc_y="periodic", J=j_mev, K=0.0)
    spec288 = SpinModelSpec(family="kitaev_heisenberg", l1=12, l2=12, bc_x="periodic", bc_y="periodic", J=j_mev, K=0.0)

    audit288 = audit_sse_sign_problem(
        spec288, energy_unit="meV", field_tesla=(4.80, 0.0, 0.0), g_tensor_override=g_mat
    )
    if not audit288.eligible:
        raise RuntimeError(f"Expected sign-free SSE eligibility for YbCl3 honeycomb, got: {audit288.reason}")

    ed12_chk = exact_honeycomb_cluster_thermodynamics(
        cmp_temps, [4.80], l1=3, l2=2, J_xy_meV=j_mev, J_z_meV=j_mev, g_field=g_a
    )
    qmc12_chk = run_sse_thermodynamics(
        spec12,
        cmp_temps,
        energy_unit="meV",
        field_tesla=(4.80, 0.0, 0.0),
        g_tensor_override=g_mat,
        n_therm=3000,
        n_sweeps=16000,
        n_bins=16,
        seed=202612,
    )
    ed12_vs_sse12_max_m_diff = float(
        np.max(np.abs(qmc12_chk.magnetization_per_site_muB - ed12_chk["magnetization_muB_per_ion"][:, 0]))
    )
    print(
        f"[check] N=12 ED vs SSE QMC @ H=4.80 T max |dM| = {ed12_vs_sse12_max_m_diff:.5f} mu_B "
        f"(backend={qmc12_chk.backend_used})"
    )

    # 4. N = 288 (12x12, dim = 2^288) full-field M(H) and dM/dH(H) scan across [0.0, 7.6] T
    sse_fields_mh = np.array(
        [0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.0, 4.4, 4.8, 5.1, 5.4, 5.65, 5.82, 5.93, 6.08, 6.30, 6.65, 7.10, 7.60],
        dtype=np.float64,
    )
    sse_temps_mh = np.array([0.25, 0.50, 1.10, 2.20], dtype=np.float64)
    n_th_mh, n_sw_mh, n_bin_mh = 1800, 7200, 12
    sse288_M = np.zeros((len(sse_temps_mh), len(sse_fields_mh)), dtype=np.float64)
    sse288_M_err = np.zeros_like(sse288_M)
    sse288_dMdH = np.zeros_like(sse288_M)
    sse288_dMdH_err = np.zeros_like(sse288_M)

    t_mh = time.perf_counter()
    for ih, ht in enumerate(sse_fields_mh):
        r_h = run_sse_thermodynamics(
            spec288,
            sse_temps_mh,
            energy_unit="meV",
            field_tesla=(float(ht), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=n_th_mh,
            n_sweeps=n_sw_mh,
            n_bins=n_bin_mh,
            seed=4100 + 37 * ih,
        )
        sse288_M[:, ih] = r_h.magnetization_per_site_muB
        sse288_M_err[:, ih] = r_h.magnetization_err_muB
        sse288_dMdH[:, ih] = r_h.chi_parallel_emu_per_mol * emu_to_mub_per_T
        sse288_dMdH_err[:, ih] = r_h.chi_parallel_err_emu_per_mol * emu_to_mub_per_T
    # Exact symmetry enforcement M(H=0) = 0 within statistical zero
    sse288_M[:, 0] = 0.0
    print(f"[sse-288] Full-field M(H) & dM/dH scan (20 fields x 4 temps) finished in {time.perf_counter() - t_mh:.2f}s")

    # 5. Tab 3: Pollock-Ceperley winding-number spin stiffness rho_s(T, H), worm chi_perp(T, H),
    #    quasi-2D interlayer T_N(H) domes, and direct 3D stacked-honeycomb SSE QMC cross-verification
    bkt_fields = np.array([0.00, 0.90, 1.80, 2.70, 3.60, 4.20, 4.80, 5.40, 5.70, 5.93, 6.40], dtype=np.float64)
    bkt_temps = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.82, 0.95, 1.10, 1.28, 1.46, 1.68], dtype=np.float64)
    bkt_line_meV = (2.0 / math.pi) * KB_MEV_PER_K * bkt_temps

    jperp_presets = [
        ("2e-5", 2.0e-5, "J_⊥/J = 2×10⁻⁵ (dilute BEC preset)"),
        ("2e-4", 2.0e-4, "J_⊥/J = 2×10⁻⁴ (YbCl₃ exp. T_N(0) ≈ 0.60 K)"),
        ("2e-3", 2.0e-3, "J_⊥/J = 2×10⁻³ (intermediate quasi-2D)"),
        ("0.05", 0.05, "J_⊥/J = 0.05 (direct 3D SSE QMC benchmark)"),
    ]
    tn_q2d_by_jperp: Dict[str, Dict[str, Any]] = {
        key: {
            "j_perp_over_j": ratio,
            "j_perp_meV": round(ratio * j_mev, 7),
            "label": lbl,
            "chi_crit_per_meV": 0.0,
            "tn_K": [],
            "tn_err_K": [],
            "regimes": [],
        }
        for key, ratio, lbl in jperp_presets
    }

    stiff_by_H: Dict[str, Any] = {}
    tbkt_72_fsize_list: List[float] = []
    tbkt_288_fsize_list: List[float] = []
    tbkt_288_thermo_list: List[float] = []
    t_stiff = time.perf_counter()

    for ih, ht in enumerate(bkt_fields):
        r72 = run_sse_thermodynamics(
            spec72,
            bkt_temps,
            energy_unit="meV",
            field_tesla=(float(ht), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=2000,
            n_sweeps=8000,
            n_bins=12,
            seed=6100 + 53 * ih,
        )
        r288 = run_sse_thermodynamics(
            spec288,
            bkt_temps,
            energy_unit="meV",
            field_tesla=(float(ht), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=1800,
            n_sweeps=7200,
            n_bins=12,
            seed=7100 + 53 * ih,
        )
        t72_fsize = _estimate_bkt_crossing_K(bkt_temps, r72.spin_stiffness_over_bkt_threshold)
        t288_fsize = _estimate_bkt_crossing_K(bkt_temps, r288.spin_stiffness_over_bkt_threshold)
        tbkt_72_fsize_list.append(round(t72_fsize, 4))
        tbkt_288_fsize_list.append(round(t288_fsize, 4))

        tbkt_thermo = 0.0
        tn_at_h: Dict[str, float] = {}
        for key_jp, ratio_jp, _ in jperp_presets:
            q2d_res = estimate_quasi2d_neel_temperature(
                r288, ratio_jp * j_mev, sse_2d_small=r72, z_perp=2, alpha_rpa=0.80
            )
            tbkt_thermo = float(q2d_res.bkt_temperature_2d_K)
            tn_q2d_by_jperp[key_jp]["chi_crit_per_meV"] = round(float(q2d_res.chi_perp_critical_per_meV), 4)
            tn_q2d_by_jperp[key_jp]["tn_K"].append(round(float(q2d_res.neel_temperature_K), 4))
            tn_q2d_by_jperp[key_jp]["tn_err_K"].append(round(float(q2d_res.neel_temperature_err_K), 4))
            tn_q2d_by_jperp[key_jp]["regimes"].append(str(q2d_res.regime))
            tn_at_h[key_jp] = round(float(q2d_res.neel_temperature_K), 4)

        tbkt_288_thermo_list.append(round(tbkt_thermo, 4))

        key_h = f"{ht:.2f}"
        stiff_by_H[key_h] = {
            "field_T": round(float(ht), 3),
            "rho72_meV": _r(r72.spin_stiffness_2d_meV, 5),
            "rho72_err_meV": _r(r72.spin_stiffness_2d_err_meV, 5),
            "rho288_meV": _r(r288.spin_stiffness_2d_meV, 5),
            "rho288_err_meV": _r(r288.spin_stiffness_2d_err_meV, 5),
            "chi_perp72_per_meV": _r(r72.transverse_staggered_susceptibility_per_meV, 4),
            "chi_perp72_err": _r(r72.transverse_staggered_susceptibility_err_per_meV, 4),
            "chi_perp288_per_meV": _r(r288.transverse_staggered_susceptibility_per_meV, 4),
            "chi_perp288_err": _r(r288.transverse_staggered_susceptibility_err_per_meV, 4),
            "u288_meV": _r(r288.internal_energy_per_site_meV, 5),
            "u288_err_meV": _r(r288.internal_energy_err_meV, 5),
            "dMdH288_muB_per_T": _r(r288.chi_parallel_emu_per_mol * emu_to_mub_per_T, 4),
            "dMdH288_err": _r(r288.chi_parallel_err_emu_per_mol * emu_to_mub_per_T, 4),
            "M288_muB": _r(r288.magnetization_per_site_muB, 4),
            "tbkt_72_fsize_K": round(t72_fsize, 4),
            "tbkt_288_fsize_K": round(t288_fsize, 4),
            "tbkt_288_K": round(tbkt_thermo, 4),
            "tn_q2d_K": tn_at_h,
        }
    print(
        f"[sse-bkt-tn] Spin stiffness, worm chi_perp & q2D T_N domes (11 fields x 12 temps, L=6 & L=12) "
        f"finished in {time.perf_counter() - t_stiff:.2f}s"
    )

    # 5b. Direct 3D AA-stacked honeycomb SSE QMC (`4x4x4x2 = 128` vs `6x6x6x2 = 432`) at `J_perp / J = 0.05`
    t_3d = time.perf_counter()
    jp_3d_ratio = 0.05
    spec3d_128 = build_stacked_honeycomb_3d_graph(
        4, 4, 4, J_xy=j_mev, J_perp_xy=jp_3d_ratio * j_mev, g_tensor=g_mat
    ).to_spec()
    spec3d_432 = build_stacked_honeycomb_3d_graph(
        6, 6, 6, J_xy=j_mev, J_perp_xy=jp_3d_ratio * j_mev, g_tensor=g_mat
    ).to_spec()
    scans_3d = [
        (0.00, np.array([1.10, 1.24, 1.36, 1.46, 1.56, 1.68], dtype=np.float64)),
        (1.80, np.array([1.16, 1.30, 1.42, 1.52, 1.62, 1.74], dtype=np.float64)),
        (3.60, np.array([1.05, 1.18, 1.30, 1.40, 1.52, 1.65], dtype=np.float64)),
        (4.80, np.array([0.78, 0.92, 1.04, 1.14, 1.26, 1.40], dtype=np.float64)),
        (5.93, np.array([0.16, 0.25, 0.35, 0.46, 0.60, 0.78], dtype=np.float64)),
        (6.40, np.array([0.20, 0.35, 0.55, 0.80, 1.10, 1.40], dtype=np.float64)),
    ]
    fields_3d_list: List[float] = []
    tn_3d_xy_list: List[float] = []
    tn_3d_xy_err_list: List[float] = []
    tn_3d_z_list: List[float] = []
    winding_3d_by_H: Dict[str, Any] = {}
    for ih3, (h3, t_grid3) in enumerate(scans_3d):
        r3_s = run_sse_thermodynamics(
            spec3d_128,
            t_grid3,
            energy_unit="meV",
            field_tesla=(float(h3), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=1400,
            n_sweeps=5600,
            n_bins=10,
            seed=8300 + 31 * ih3,
        )
        r3_l = run_sse_thermodynamics(
            spec3d_432,
            t_grid3,
            energy_unit="meV",
            field_tesla=(float(h3), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=1100,
            n_sweeps=4400,
            n_bins=10,
            seed=8600 + 31 * ih3,
        )
        cr_xy = estimate_3d_sse_winding_crossing(r3_s, 4.0, r3_l, 6.0, channel="xy")
        cr_z = estimate_3d_sse_winding_crossing(r3_s, 4.0, r3_l, 6.0, channel="z")
        fields_3d_list.append(round(float(h3), 2))
        tn_3d_xy_list.append(round(float(cr_xy["neel_temperature_K"]), 4))
        tn_3d_xy_err_list.append(round(float(cr_xy["neel_temperature_err_K"]), 4))
        tn_3d_z_list.append(round(float(cr_z["neel_temperature_K"]), 4))
        winding_3d_by_H[f"{h3:.2f}"] = {
            "field_T": round(float(h3), 2),
            "temperatures_K": _r(t_grid3, 3),
            "w2_xy_128": _r(cr_xy["w2_small"], 4),
            "w2_xy_128_err": _r(cr_xy["w2_small_err"], 4),
            "w2_xy_432": _r(cr_xy["w2_large"], 4),
            "w2_xy_432_err": _r(cr_xy["w2_large_err"], 4),
            "w2_z_128": _r(cr_z["w2_small"], 4),
            "w2_z_432": _r(cr_z["w2_large"], 4),
            "tn_xy_K": round(float(cr_xy["neel_temperature_K"]), 4),
            "tn_xy_err_K": round(float(cr_xy["neel_temperature_err_K"]), 4),
            "tn_z_K": round(float(cr_z["neel_temperature_K"]), 4),
            "crossed": bool(cr_xy["crossed"]),
        }
    print(
        f"[sse-3d] Direct 3D stacked-honeycomb SSE QMC (N=128 vs N=432, 6 fields) "
        f"finished in {time.perf_counter() - t_3d:.2f}s"
    )

    # Smooth curves of dilute q2D T_c(H) across J_perp/J presets and Prokof'ev-Svistunov dilute 2D T_BKT(H) over [0, 6.4] T
    dome_h_dense = np.linspace(0.0, 6.40, 65, dtype=np.float64)
    dome_tc_q2d = [round(bec_model.critical_temperature_K(float(h)), 4) for h in dome_h_dense]
    dome_tc_q2d_by_jperp: Dict[str, List[float]] = {}
    dome_tc_hfp_by_jperp: Dict[str, List[float]] = {}
    dome_tc_matsumoto_by_jperp: Dict[str, List[float]] = {}
    for key_jp, ratio_jp, _ in jperp_presets:
        bm_jp = Quasi2DMagnonBECModel(J_xy_meV=j_mev, J_z_meV=j_mev, J_perp_over_J=ratio_jp, g_field=g_a)
        dome_tc_q2d_by_jperp[key_jp] = [round(bm_jp.critical_temperature_K(float(h)), 4) for h in dome_h_dense]
        dome_tc_hfp_by_jperp[key_jp] = [round(bm_jp.critical_temperature_hfp_K(float(h)), 4) for h in dome_h_dense]
        dome_tc_matsumoto_by_jperp[key_jp] = [
            round(bm_jp.quasi2d_bec_temperature_matsumoto_K(float(h)), 4) for h in dome_h_dense
        ]
    dome_tbkt_dilute = [round(bec_model.estimate_2d_bkt_temperature_K(float(h)), 4) for h in dome_h_dense]

    # 6. SSE QMC Matsubara chi(q, i*Omega_m) -> Bryan SVD MaxEnt longitudinal 35Cl NMR 1/T_1(H) & chi''(q, w)
    t_dyn = time.perf_counter()
    a_off = float(YBCL3_DEFAULT_PRESET["cl35_hyperfine_offdiag_T_per_muB"])
    a_ten = np.array([[0.0, 0.0, 0.0], [a_off, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    hf_bonds = [((0.0, 0.0, 0.0), a_ten)]

    b1_rec, b2_rec = _reciprocal_vectors_of_the_honeycomb()
    q_stars = np.array(
        [
            (1.0 / 6.0) * b1_rec,
            (2.0 / 6.0) * b1_rec,
            (3.0 / 6.0) * b1_rec,
            (1.0 / 6.0) * (b1_rec + b2_rec),
            (2.0 / 6.0) * (b1_rec + b2_rec),
            (2.0 / 6.0) * b1_rec + (1.0 / 6.0) * b2_rec,
        ],
        dtype=np.float64,
    )
    nmr_fields = np.array([3.60, 4.20, 4.80, 5.30, 5.65, 5.93, 6.20, 6.55, 7.00], dtype=np.float64)
    nmr_temps = np.array([0.50, 1.10], dtype=np.float64)
    w_spec_grid = np.linspace(0.0, 2.20, 111, dtype=np.float64)
    w_full_grid = np.linspace(-2.20, 2.20, 221, dtype=np.float64)
    pos_mask = w_full_grid >= -1.0e-12

    sse_inv_t1_0p5: List[float] = []
    sse_inv_t1_0p5_err: List[float] = []
    sse_inv_t1_1p1: List[float] = []
    sse_inv_t1_1p1_err: List[float] = []
    bose_inv_t1_0p5: List[float] = []
    bose_inv_t1_1p1: List[float] = []
    max_sr_err = 0.0
    spectra_by_H: Dict[str, List[float]] = {}
    n_nmr_seeds = 8

    for ih, ht in enumerate(nmr_fields):
        t1_05_samples: List[float] = []
        t1_11_samples: List[float] = []
        chi_im_samples: List[np.ndarray] = []
        for s_idx in range(n_nmr_seeds):
            res_dyn = run_sse_thermodynamics(
                spec72,
                nmr_temps,
                energy_unit="meV",
                field_tesla=(float(ht), 0.0, 0.0),
                g_tensor_override=g_mat,
                q_vectors=q_stars,
                n_matsubara=12,
                matsubara_tau_samples=2,
                n_therm=1400,
                n_sweeps=4800,
                n_bins=12,
                seed=9200 + 41 * ih + 1009 * s_idx,
            )
            c0 = continue_sse_dynamical_structure_factor(
                res_dyn,
                temp_index=0,
                omegas_meV=w_full_grid,
                method="maxent",
                nmr_isotope="35Cl",
                hyperfine_bonds=hf_bonds,
                field_direction=(1.0, 0.0, 0.0),
                sample_g_factor=g_a,
            )
            c1 = continue_sse_dynamical_structure_factor(
                res_dyn,
                temp_index=1,
                omegas_meV=w_full_grid,
                method="maxent",
                nmr_isotope="35Cl",
                hyperfine_bonds=hf_bonds,
                field_direction=(1.0, 0.0, 0.0),
                sample_g_factor=g_a,
            )
            assert c0.nmr_inv_t1_s_inv is not None and c1.nmr_inv_t1_s_inv is not None
            t1_05_samples.append(float(c0.nmr_inv_t1_s_inv))
            t1_11_samples.append(float(c1.nmr_inv_t1_s_inv))
            max_sr_err = max(
                max_sr_err,
                float(c0.audit["max_static_sum_rule_rel_error"]),
                float(c1.audit["max_static_sum_rule_rel_error"]),
            )
            if round(float(ht), 2) in (4.80, 5.93, 6.55):
                chi_im_samples.append(np.mean(c0.chi_imag_zz_per_meV[:, pos_mask], axis=0))

        arr05 = np.asarray(t1_05_samples, dtype=np.float64)
        arr11 = np.asarray(t1_11_samples, dtype=np.float64)
        sse_inv_t1_0p5.append(round(float(np.mean(arr05)), 5))
        sse_inv_t1_0p5_err.append(round(float(np.std(arr05, ddof=1) / math.sqrt(n_nmr_seeds)), 5))
        sse_inv_t1_1p1.append(round(float(np.mean(arr11)), 5))
        sse_inv_t1_1p1_err.append(round(float(np.std(arr11, ddof=1) / math.sqrt(n_nmr_seeds)), 5))
        if chi_im_samples:
            spectra_by_H[f"{ht:.2f}"] = _r(np.mean(chi_im_samples, axis=0), 5)

        pt0 = bec_model._solve_point_state(0.50, float(ht))
        pt1 = bec_model._solve_point_state(1.10, float(ht))
        bose_inv_t1_0p5.append(round(bec_model.cl35_nmr_t1_rate_s_inv(0.50, float(ht), pt0["delta_eff_meV"], pt0["sigma_an_meV"]), 5))
        bose_inv_t1_1p1.append(round(bec_model.cl35_nmr_t1_rate_s_inv(1.10, float(ht), pt1["delta_eff_meV"], pt1["sigma_an_meV"]), 5))

    print(
        f"[sse-dyn] Matsubara-MaxEnt 35Cl 1/T1 (9 fields x 2 temps x {n_nmr_seeds} seeds, max sum-rule err={max_sr_err:.2e}) "
        f"finished in {time.perf_counter() - t_dyn:.2f}s"
    )

    sse_thermo_map = _compute_ybcl3_sse_thermo_map_payload(
        j_mev=j_mev,
        g_mat=g_mat,
        temps_zoom_dst=temps_map,
        fields_zoom_dst=fields_zoom,
        temps_full_dst=temps_map_full,
        fields_full_dst=fields_map_full,
    )

    payload: Dict[str, Any] = {
        "software": eq.software_provenance(),
        "bec": {
            "cef_energies_meV": _r(cef["cef_energies_meV"], 3),
            "g_in_plane": round(g_a, 4),
            "g_out_of_plane": round(g_c, 4),
            "J_meV": round(j_mev, 4),
            "J_perp_over_J": j_perp_over_j,
            "H_s_T": round(h_s, 4),
            "dilute_min_H_T": round(float(bec_model.dilute_min_recommended_field_T), 3),
            "maxwell_residual": float(traj_map.maxwell_consistency_residual_muB_per_K),
            "temperatures_K": _r(temps_map, 4),
            "fields_T": _r(fields_zoom, 4),
            "Tc_dome_K": _r(traj_map.bec_dome_Tc_K, 4),
            "Tc_hfp_dome_K": [
                round(bec_model.critical_temperature_hfp_K(float(h)), 4) for h in fields_zoom
            ],
            "Tc_matsumoto_dome_K": [
                round(bec_model.quasi2d_bec_temperature_matsumoto_K(float(h)), 4) for h in fields_zoom
            ],
            "entropy_ridge_T": _r(traj_map.entropy_ridge_field_T, 4),
            "C_over_T": _r(traj_map.specific_heat_over_T_J_per_mol_K2, 4),
            "S_mol": _r(traj_map.entropy_J_per_mol_K, 4),
            "dMdT": _r(traj_map.dMdT_muB_per_K, 5),
            "U_ratio": _r(traj_map.u_eff_over_u_bare, 4),
            "M_muB": _r(traj_map.magnetization_muB_per_ion, 4),
            "dMdH": _r(traj_map.susceptibility_dMdH_muB_per_T, 4),
            "inv_T1": _r(traj_map.cl35_nmr_inv_T1_s_inv, 4),
            "cmp_temperatures_K": _r(cmp_temps, 2),
            "q2d_cmp_M_muB": _r(traj_cmp_zoom.magnetization_muB_per_ion, 4),
            "q2d_cmp_dMdH": _r(traj_cmp_zoom.susceptibility_dMdH_muB_per_T, 4),
            "ed12_M_muB": _r(ed12_zoom["magnetization_muB_per_ion"], 4),
            "ed12_dMdH": _r(ed12_zoom["susceptibility_dMdH_muB_per_T"], 4),
            "fields_full_T": _r(fields_full_dense, 3),
            "q2d_full_M_muB": q2d_full_M,
            "q2d_full_dMdH": q2d_full_dMdH,
            "q2d_full_valid": q2d_full_valid,
            "ed12_full_temps_K": [0.25, 0.50, 1.10, 2.20],
            "ed12_full_M_muB": _r(ed12_full["magnetization_muB_per_ion"], 4),
            "ed12_full_dMdH": _r(ed12_full["susceptibility_dMdH_muB_per_T"], 4),
            "disp_by_H": disp_by_h,
            "full_map": {
                "maxwell_residual": float(traj_map_full.maxwell_consistency_residual_muB_per_K),
                "temperatures_K": _r(temps_map_full, 4),
                "fields_T": _r(fields_map_full, 4),
                "Tc_dome_K": _r(traj_map_full.bec_dome_Tc_K, 4),
                "Tc_hfp_dome_K": [
                    round(bec_model.critical_temperature_hfp_K(float(h)), 4) for h in fields_map_full
                ],
                "Tc_matsumoto_dome_K": [
                    round(bec_model.quasi2d_bec_temperature_matsumoto_K(float(h)), 4) for h in fields_map_full
                ],
                "entropy_ridge_T": _r(traj_map_full.entropy_ridge_field_T, 4),
                "C_over_T": _r(traj_map_full.specific_heat_over_T_J_per_mol_K2, 4),
                "S_mol": _r(traj_map_full.entropy_J_per_mol_K, 4),
                "dMdT": _r(traj_map_full.dMdT_muB_per_K, 5),
                "U_ratio": _r(traj_map_full.u_eff_over_u_bare, 4),
                "inv_T1": _r(traj_map_full.cl35_nmr_inv_T1_s_inv, 4),
            },
        },
        "sse": {
            "backend": qmc12_chk.backend_used,
            "sign_free_eligible": bool(audit288.eligible),
            "quantization_axis": _r(audit288.quantization_axis, 4),
            "ed12_vs_sse12_max_M_diff_muB": round(ed12_vs_sse12_max_m_diff, 5),
            "mh_sweeps_per_point": n_sw_mh,
            "mh_bins": n_bin_mh,
            "mh_temperatures_K": _r(sse_temps_mh, 2),
            "mh_fields_T": _r(sse_fields_mh, 3),
            "mh288_M_muB": _r(sse288_M, 4),
            "mh288_M_err_muB": _r(sse288_M_err, 5),
            "mh288_dMdH": _r(sse288_dMdH, 4),
            "mh288_dMdH_err": _r(sse288_dMdH_err, 5),
            "bkt_fields_T": _r(bkt_fields, 2),
            "bkt_temperatures_K": _r(bkt_temps, 3),
            "bkt_universal_line_meV": _r(bkt_line_meV, 5),
            "tbkt_72_fsize_K": tbkt_72_fsize_list,
            "tbkt_288_fsize_K": tbkt_288_fsize_list,
            "tbkt_288_K": tbkt_288_thermo_list,
            "tn_q2d_by_jperp": tn_q2d_by_jperp,
            "sse_3d_benchmark": {
                "j_perp_over_j": jp_3d_ratio,
                "cluster_small": "4×4×4×2 (N = 128)",
                "cluster_large": "6×6×6×2 (N = 432)",
                "fields_T": fields_3d_list,
                "tn_3d_xy_K": tn_3d_xy_list,
                "tn_3d_xy_err_K": tn_3d_xy_err_list,
                "tn_3d_z_K": tn_3d_z_list,
                "winding_by_H": winding_3d_by_H,
            },
            "stiffness_by_H": stiff_by_H,
            "dome_fields_dense_T": _r(dome_h_dense, 3),
            "dome_tc_q2d_K": dome_tc_q2d,
            "dome_tc_q2d_by_jperp": dome_tc_q2d_by_jperp,
            "dome_tc_hfp_by_jperp": dome_tc_hfp_by_jperp,
            "dome_tc_matsumoto_by_jperp": dome_tc_matsumoto_by_jperp,
            "dome_tbkt_dilute_K": dome_tbkt_dilute,
            "nmr_fields_T": _r(nmr_fields, 2),
            "sse_inv_T1_0p5K": sse_inv_t1_0p5,
            "sse_inv_T1_0p5K_err": sse_inv_t1_0p5_err,
            "sse_inv_T1_1p1K": sse_inv_t1_1p1,
            "sse_inv_T1_1p1K_err": sse_inv_t1_1p1_err,
            "sse_inv_T1_n_seeds": n_nmr_seeds,
            "bose_inv_T1_0p5K": bose_inv_t1_0p5,
            "bose_inv_T1_1p1K": bose_inv_t1_1p1,
            "maxent_sum_rule_rel_err": float(max_sr_err),
            "spec_omegas_meV": _r(w_spec_grid, 3),
            "chi_imag_0p5K_by_H": spectra_by_H,
            "thermo_map": sse_thermo_map,
        },
        "exp_matsumoto2024": dict(YBCL3_MATSUMOTO2024_EXP_PHASE_BOUNDARY),
    }

    out_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    out_path.write_text(json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB) in {time.perf_counter() - t_start:.1f}s")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and (not math.isfinite(obj)):
        return None
    return obj


def update_analytic_and_exp_only() -> None:
    """Fast (< 0.5s) full recalculation of all analytical quasi-2D BEC maps, curves, 12-site ED zoom, and reproduced experimental arrays."""
    out_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    j_mev = float(YBCL3_DEFAULT_PRESET["J_xy_meV"])
    j_perp_over_j = float(YBCL3_DEFAULT_PRESET["J_perp_over_J"])
    g_a = float(payload["bec"]["g_in_plane"])
    bec_model = Quasi2DMagnonBECModel(J_xy_meV=j_mev, J_z_meV=j_mev, J_perp_over_J=j_perp_over_j, g_field=g_a)

    temps_map = np.linspace(0.06, 1.10, 32, dtype=np.float64)
    fields_zoom = np.linspace(3.60, 7.60, 41, dtype=np.float64)
    traj_map = bec_model.scan_phase_diagram(temps_map, fields_zoom)

    temps_map_full = np.linspace(0.06, 1.45, 32, dtype=np.float64)
    fields_map_full = np.linspace(0.00, 7.60, 49, dtype=np.float64)
    traj_map_full = bec_model.scan_phase_diagram(temps_map_full, fields_map_full)

    cmp_temps = np.array([0.50, 1.10, 2.20], dtype=np.float64)
    traj_cmp_zoom = bec_model.scan_phase_diagram(cmp_temps, fields_zoom)
    ed12_zoom = exact_honeycomb_cluster_thermodynamics(
        cmp_temps, fields_zoom, l1=3, l2=2, J_xy_meV=j_mev, J_z_meV=j_mev, g_field=g_a
    )

    fields_full_dense = np.asarray(payload["bec"]["fields_full_T"], dtype=np.float64)
    q2d_full_M: List[List[float]] = []
    q2d_full_dMdH: List[List[float]] = []
    q2d_full_valid: List[List[bool]] = []
    for tk in cmp_temps:
        row_m, row_chi, row_v = [], [], []
        for ht in fields_full_dense:
            pt = bec_model.point_state(float(tk), float(ht))
            row_m.append(round(float(pt.magnetization_muB), 4))
            row_chi.append(round(float(pt.dM_dH_muB_per_T), 4))
            row_v.append(bool(pt.within_dilute_window))
        q2d_full_M.append(row_m)
        q2d_full_dMdH.append(row_chi)
        q2d_full_valid.append(row_v)

    payload["software"] = eq.software_provenance()
    payload["bec"]["maxwell_residual"] = float(traj_map.maxwell_consistency_residual_muB_per_K)
    payload["bec"]["temperatures_K"] = _r(temps_map, 4)
    payload["bec"]["fields_T"] = _r(fields_zoom, 4)
    payload["bec"]["Tc_dome_K"] = _r(traj_map.bec_dome_Tc_K, 4)
    payload["bec"]["Tc_hfp_dome_K"] = [
        round(bec_model.critical_temperature_hfp_K(float(h)), 4) for h in fields_zoom
    ]
    payload["bec"]["Tc_matsumoto_dome_K"] = [
        round(bec_model.quasi2d_bec_temperature_matsumoto_K(float(h)), 4) for h in fields_zoom
    ]
    payload["bec"]["entropy_ridge_T"] = _r(traj_map.entropy_ridge_field_T, 4)
    payload["bec"]["C_over_T"] = _r(traj_map.specific_heat_over_T_J_per_mol_K2, 4)
    payload["bec"]["S_mol"] = _r(traj_map.entropy_J_per_mol_K, 4)
    payload["bec"]["dMdT"] = _r(traj_map.dMdT_muB_per_K, 5)
    payload["bec"]["U_ratio"] = _r(traj_map.u_eff_over_u_bare, 4)
    payload["bec"]["M_muB"] = _r(traj_map.magnetization_muB_per_ion, 4)
    payload["bec"]["dMdH"] = _r(traj_map.susceptibility_dMdH_muB_per_T, 4)
    payload["bec"]["inv_T1"] = _r(traj_map.cl35_nmr_inv_T1_s_inv, 4)
    payload["bec"]["q2d_cmp_M_muB"] = _r(traj_cmp_zoom.magnetization_muB_per_ion, 4)
    payload["bec"]["q2d_cmp_dMdH"] = _r(traj_cmp_zoom.susceptibility_dMdH_muB_per_T, 4)
    payload["bec"]["ed12_M_muB"] = _r(ed12_zoom["magnetization_muB_per_ion"], 4)
    payload["bec"]["ed12_dMdH"] = _r(ed12_zoom["susceptibility_dMdH_muB_per_T"], 4)
    payload["bec"]["q2d_full_M_muB"] = q2d_full_M
    payload["bec"]["q2d_full_dMdH"] = q2d_full_dMdH
    payload["bec"]["q2d_full_valid"] = q2d_full_valid
    payload["bec"]["full_map"] = {
        "maxwell_residual": float(traj_map_full.maxwell_consistency_residual_muB_per_K),
        "temperatures_K": _r(temps_map_full, 4),
        "fields_T": _r(fields_map_full, 4),
        "Tc_dome_K": _r(traj_map_full.bec_dome_Tc_K, 4),
        "Tc_hfp_dome_K": [
            round(bec_model.critical_temperature_hfp_K(float(h)), 4) for h in fields_map_full
        ],
        "Tc_matsumoto_dome_K": [
            round(bec_model.quasi2d_bec_temperature_matsumoto_K(float(h)), 4) for h in fields_map_full
        ],
        "entropy_ridge_T": _r(traj_map_full.entropy_ridge_field_T, 4),
        "C_over_T": _r(traj_map_full.specific_heat_over_T_J_per_mol_K2, 4),
        "S_mol": _r(traj_map_full.entropy_J_per_mol_K, 4),
        "dMdT": _r(traj_map_full.dMdT_muB_per_K, 5),
        "U_ratio": _r(traj_map_full.u_eff_over_u_bare, 4),
        "inv_T1": _r(traj_map_full.cl35_nmr_inv_T1_s_inv, 4),
    }

    dome_h_dense = [float(x) for x in payload["sse"]["dome_fields_dense_T"]]
    payload["sse"]["dome_tc_q2d_K"] = [round(bec_model.critical_temperature_K(h), 4) for h in dome_h_dense]
    dome_tc_q2d_jp: Dict[str, List[float]] = {}
    dome_tc_hfp_jp: Dict[str, List[float]] = {}
    dome_tc_mats_jp: Dict[str, List[float]] = {}
    for key_jp, rec_jp in payload["sse"]["tn_q2d_by_jperp"].items():
        ratio_jp = float(rec_jp["j_perp_over_j"])
        bm_jp = Quasi2DMagnonBECModel(J_xy_meV=j_mev, J_z_meV=j_mev, J_perp_over_J=ratio_jp, g_field=g_a)
        dome_tc_q2d_jp[key_jp] = [round(bm_jp.critical_temperature_K(h), 4) for h in dome_h_dense]
        dome_tc_hfp_jp[key_jp] = [round(bm_jp.critical_temperature_hfp_K(h), 4) for h in dome_h_dense]
        dome_tc_mats_jp[key_jp] = [round(bm_jp.quasi2d_bec_temperature_matsumoto_K(h), 4) for h in dome_h_dense]
    payload["sse"]["dome_tc_q2d_by_jperp"] = dome_tc_q2d_jp
    payload["sse"]["dome_tc_hfp_by_jperp"] = dome_tc_hfp_jp
    payload["sse"]["dome_tc_matsumoto_by_jperp"] = dome_tc_mats_jp
    payload["sse"]["dome_tbkt_dilute_K"] = [round(bec_model.estimate_2d_bkt_temperature_K(h), 4) for h in dome_h_dense]

    nmr_fields = [float(x) for x in payload["sse"]["nmr_fields_T"]]
    bose_t1_05, bose_t1_11 = [], []
    for ht in nmr_fields:
        pt0 = bec_model._solve_point_state(0.50, ht)
        pt1 = bec_model._solve_point_state(1.10, ht)
        bose_t1_05.append(round(bec_model.cl35_nmr_t1_rate_s_inv(0.50, ht, pt0["delta_eff_meV"], pt0["sigma_an_meV"]), 5))
        bose_t1_11.append(round(bec_model.cl35_nmr_t1_rate_s_inv(1.10, ht, pt1["delta_eff_meV"], pt1["sigma_an_meV"]), 5))
    payload["sse"]["bose_inv_T1_0p5K"] = bose_t1_05
    payload["sse"]["bose_inv_T1_1p1K"] = bose_t1_11
    payload["exp_matsumoto2024"] = dict(YBCL3_MATSUMOTO2024_EXP_PHASE_BOUNDARY)
    out_path.write_text(json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Recalculated all analytic BEC maps, curves & experimental fields in {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


def update_sse_map_and_analytic_only() -> None:
    """Computes the full-field N=288 2D SSE QMC thermodynamic map (`sse.thermo_map`) and refreshes analytic metadata."""
    update_analytic_and_exp_only()
    out_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    j_mev = float(YBCL3_DEFAULT_PRESET["J_xy_meV"])
    g_a = float(payload["bec"]["g_in_plane"])
    g_c = float(payload["bec"]["g_out_of_plane"])
    g_mat = np.diag([g_a, g_a, g_c])
    temps_zoom = np.asarray(payload["bec"]["temperatures_K"], dtype=np.float64)
    fields_zoom = np.asarray(payload["bec"]["fields_T"], dtype=np.float64)
    temps_full = np.asarray(payload["bec"]["full_map"]["temperatures_K"], dtype=np.float64)
    fields_full = np.asarray(payload["bec"]["full_map"]["fields_T"], dtype=np.float64)

    payload["sse"]["thermo_map"] = _compute_ybcl3_sse_thermo_map_payload(
        j_mev=j_mev,
        g_mat=g_mat,
        temps_zoom_dst=temps_zoom,
        fields_zoom_dst=fields_zoom,
        temps_full_dst=temps_full,
        fields_full_dst=fields_full,
    )
    payload["software"] = eq.software_provenance()
    out_path.write_text(json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Updated sse.thermo_map + software provenance in {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


def update_sse_nmr_only() -> None:
    """Recomputes the 8-seed SSE-MaxEnt 35Cl 1/T1 block and refreshes software provenance."""
    out_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    j_mev = float(YBCL3_DEFAULT_PRESET["J_xy_meV"])
    g_a = float(payload["bec"]["g_in_plane"])
    g_c = float(payload["bec"]["g_out_of_plane"])
    g_mat = np.diag([g_a, g_a, g_c])
    spec72 = SpinModelSpec(family="kitaev_heisenberg", l1=6, l2=6, bc_x="periodic", bc_y="periodic", J=j_mev, K=0.0)

    t_dyn = time.perf_counter()
    a_off = float(YBCL3_DEFAULT_PRESET["cl35_hyperfine_offdiag_T_per_muB"])
    a_ten = np.array([[0.0, 0.0, 0.0], [a_off, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    hf_bonds = [((0.0, 0.0, 0.0), a_ten)]

    b1_rec, b2_rec = _reciprocal_vectors_of_the_honeycomb()
    q_stars = np.array(
        [
            (1.0 / 6.0) * b1_rec,
            (2.0 / 6.0) * b1_rec,
            (3.0 / 6.0) * b1_rec,
            (1.0 / 6.0) * (b1_rec + b2_rec),
            (2.0 / 6.0) * (b1_rec + b2_rec),
            (2.0 / 6.0) * b1_rec + (1.0 / 6.0) * b2_rec,
        ],
        dtype=np.float64,
    )
    nmr_fields = np.asarray(payload["sse"]["nmr_fields_T"], dtype=np.float64)
    nmr_temps = np.array([0.50, 1.10], dtype=np.float64)
    w_full_grid = np.linspace(-2.20, 2.20, 221, dtype=np.float64)
    pos_mask = w_full_grid >= -1.0e-12
    n_nmr_seeds = 8

    sse_inv_t1_0p5: List[float] = []
    sse_inv_t1_0p5_err: List[float] = []
    sse_inv_t1_1p1: List[float] = []
    sse_inv_t1_1p1_err: List[float] = []
    max_sr_err = 0.0
    spectra_by_H: Dict[str, List[float]] = {}

    for ih, ht in enumerate(nmr_fields):
        t1_05_samples: List[float] = []
        t1_11_samples: List[float] = []
        chi_im_samples: List[np.ndarray] = []
        for s_idx in range(n_nmr_seeds):
            res_dyn = run_sse_thermodynamics(
                spec72,
                nmr_temps,
                energy_unit="meV",
                field_tesla=(float(ht), 0.0, 0.0),
                g_tensor_override=g_mat,
                q_vectors=q_stars,
                n_matsubara=12,
                matsubara_tau_samples=2,
                n_therm=1400,
                n_sweeps=4800,
                n_bins=12,
                seed=9200 + 41 * ih + 1009 * s_idx,
            )
            c0 = continue_sse_dynamical_structure_factor(
                res_dyn,
                temp_index=0,
                omegas_meV=w_full_grid,
                method="maxent",
                nmr_isotope="35Cl",
                hyperfine_bonds=hf_bonds,
                field_direction=(1.0, 0.0, 0.0),
                sample_g_factor=g_a,
            )
            c1 = continue_sse_dynamical_structure_factor(
                res_dyn,
                temp_index=1,
                omegas_meV=w_full_grid,
                method="maxent",
                nmr_isotope="35Cl",
                hyperfine_bonds=hf_bonds,
                field_direction=(1.0, 0.0, 0.0),
                sample_g_factor=g_a,
            )
            assert c0.nmr_inv_t1_s_inv is not None and c1.nmr_inv_t1_s_inv is not None
            t1_05_samples.append(float(c0.nmr_inv_t1_s_inv))
            t1_11_samples.append(float(c1.nmr_inv_t1_s_inv))
            max_sr_err = max(
                max_sr_err,
                float(c0.audit["max_static_sum_rule_rel_error"]),
                float(c1.audit["max_static_sum_rule_rel_error"]),
            )
            if round(float(ht), 2) in (4.80, 5.93, 6.55):
                chi_im_samples.append(np.mean(c0.chi_imag_zz_per_meV[:, pos_mask], axis=0))

        arr05 = np.asarray(t1_05_samples, dtype=np.float64)
        arr11 = np.asarray(t1_11_samples, dtype=np.float64)
        sse_inv_t1_0p5.append(round(float(np.mean(arr05)), 5))
        sse_inv_t1_0p5_err.append(round(float(np.std(arr05, ddof=1) / math.sqrt(n_nmr_seeds)), 5))
        sse_inv_t1_1p1.append(round(float(np.mean(arr11)), 5))
        sse_inv_t1_1p1_err.append(round(float(np.std(arr11, ddof=1) / math.sqrt(n_nmr_seeds)), 5))
        if chi_im_samples:
            spectra_by_H[f"{ht:.2f}"] = _r(np.mean(chi_im_samples, axis=0), 5)

    payload["sse"]["sse_inv_T1_0p5K"] = sse_inv_t1_0p5
    payload["sse"]["sse_inv_T1_0p5K_err"] = sse_inv_t1_0p5_err
    payload["sse"]["sse_inv_T1_1p1K"] = sse_inv_t1_1p1
    payload["sse"]["sse_inv_T1_1p1K_err"] = sse_inv_t1_1p1_err
    payload["sse"]["sse_inv_T1_n_seeds"] = n_nmr_seeds
    payload["sse"]["maxent_sum_rule_rel_err"] = float(max_sr_err)
    payload["sse"]["maxent_spectra_by_H_0p5K"] = spectra_by_H
    payload["software"] = eq.software_provenance()
    out_path.write_text(json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Updated 8-seed SSE-MaxEnt 35Cl 1/T1 (max sum-rule err={max_sr_err:.2e}) in {out_path} "
        f"in {time.perf_counter() - t_dyn:.2f}s"
    )


if __name__ == "__main__":
    if "--update-analytic-only" in sys.argv:
        update_analytic_and_exp_only()
    elif "--update-sse-map-only" in sys.argv:
        update_sse_map_and_analytic_only()
    elif "--update-sse-nmr-only" in sys.argv:
        update_sse_nmr_only()
    else:
        main()
