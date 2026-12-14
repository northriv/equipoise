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
     (`equipoise.sse_qmc.run_sse_thermodynamics` + `continue_sse_dynamical_structure_factor`)
     on `3x2` (`N = 12` exact ED cross-check), `6x6` (`N = 72`, `2^72` states), and
     `12x12` (`N = 288`, `2^288` states) periodic honeycomb clusters across `H in [0, 7.6] T`.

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
    Quasi2DMagnonBECModel,
    exact_honeycomb_cluster_thermodynamics,
    solve_ybcl3_single_ion_cef,
)
from equipoise.lab import SpinModelSpec
from equipoise.sse_qmc import (
    audit_sse_sign_problem,
    continue_sse_dynamical_structure_factor,
    run_sse_thermodynamics,
)
from equipoise.units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K, MUB_MEV_PER_T


def _r(arr: Any, digits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    return np.round(a, digits).tolist()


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

    # 2. Tab 1 & Tab 2 quasi-2D Bose-gas phase diagram on H in [3.6, 7.6] T, T in [0.06, 1.10] K
    temps_map = np.linspace(0.06, 1.10, 22, dtype=np.float64)
    fields_zoom = np.linspace(3.60, 7.60, 33, dtype=np.float64)
    traj_map = bec_model.scan_phase_diagram(temps_map, fields_zoom)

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

    # 5. Tab 3: Pollock-Ceperley winding-number spin stiffness rho_s(T, H) & 2D BKT dome on N = 72 vs N = 288
    bkt_fields = np.array([0.00, 0.90, 1.80, 2.70, 3.60, 4.20, 4.80, 5.40, 5.70, 5.93, 6.40], dtype=np.float64)
    bkt_temps = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.82, 0.95, 1.10, 1.30], dtype=np.float64)
    bkt_line_meV = (2.0 / math.pi) * KB_MEV_PER_K * bkt_temps

    stiff_by_H: Dict[str, Any] = {}
    tbkt_72_list: List[float] = []
    tbkt_288_list: List[float] = []
    t_stiff = time.perf_counter()

    for ih, ht in enumerate(bkt_fields):
        r72 = run_sse_thermodynamics(
            spec72,
            bkt_temps,
            energy_unit="meV",
            field_tesla=(float(ht), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=1800,
            n_sweeps=7200,
            n_bins=12,
            seed=6100 + 53 * ih,
        )
        r288 = run_sse_thermodynamics(
            spec288,
            bkt_temps,
            energy_unit="meV",
            field_tesla=(float(ht), 0.0, 0.0),
            g_tensor_override=g_mat,
            n_therm=1600,
            n_sweeps=6400,
            n_bins=12,
            seed=7100 + 53 * ih,
        )
        t72_cross = _estimate_bkt_crossing_K(bkt_temps, r72.spin_stiffness_over_bkt_threshold)
        t288_cross = _estimate_bkt_crossing_K(bkt_temps, r288.spin_stiffness_over_bkt_threshold)
        tbkt_72_list.append(round(t72_cross, 4))
        tbkt_288_list.append(round(t288_cross, 4))

        key_h = f"{ht:.2f}"
        stiff_by_H[key_h] = {
            "field_T": round(float(ht), 3),
            "rho72_meV": _r(r72.spin_stiffness_2d_meV, 5),
            "rho72_err_meV": _r(r72.spin_stiffness_2d_err_meV, 5),
            "rho288_meV": _r(r288.spin_stiffness_2d_meV, 5),
            "rho288_err_meV": _r(r288.spin_stiffness_2d_err_meV, 5),
            "u288_meV": _r(r288.internal_energy_per_site_meV, 5),
            "u288_err_meV": _r(r288.internal_energy_err_meV, 5),
            "dMdH288_muB_per_T": _r(r288.chi_parallel_emu_per_mol * emu_to_mub_per_T, 4),
            "dMdH288_err": _r(r288.chi_parallel_err_emu_per_mol * emu_to_mub_per_T, 4),
            "M288_muB": _r(r288.magnetization_per_site_muB, 4),
            "tbkt_72_K": round(t72_cross, 4),
            "tbkt_288_K": round(t288_cross, 4),
        }
    print(f"[sse-bkt] Spin stiffness & BKT dome (11 fields x 10 temps, L=6 & L=12) finished in {time.perf_counter() - t_stiff:.2f}s")

    # Smooth curves of dilute q2D T_c(H) and Prokof'ev-Svistunov dilute 2D T_BKT(H) over [0, 6.4] T for dome comparison
    dome_h_dense = np.linspace(0.0, 6.40, 65, dtype=np.float64)
    dome_tc_q2d = [round(bec_model.critical_temperature_K(float(h)), 4) for h in dome_h_dense]
    dome_tbkt_dilute = [round(bec_model.estimate_2d_bkt_temperature_K(float(h)), 4) for h in dome_h_dense]

    # 6. SSE QMC Matsubara chi(q, i*Omega_m) -> Bryan SVD MaxEnt longitudinal 35Cl NMR 1/T_1(H) & chi''(q, w)
    t_dyn = time.perf_counter()
    a_off = float(YBCL3_DEFAULT_PRESET["cl35_hyperfine_offdiag_T_per_muB"])
    a_ten = np.array([[0.0, 0.0, 0.0], [a_off, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    hf_bonds = [((0.0, 0.0, 0.0), a_ten)]

    b1_rec = np.array([2.0 * math.pi, -2.0 * math.pi / math.sqrt(3.0), 0.0], dtype=np.float64)
    b2_rec = np.array([0.0, 4.0 * math.pi / math.sqrt(3.0), 0.0], dtype=np.float64)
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
    sse_inv_t1_1p1: List[float] = []
    bose_inv_t1_0p5: List[float] = []
    bose_inv_t1_1p1: List[float] = []
    max_sr_err = 0.0
    spectra_by_H: Dict[str, List[float]] = {}

    for ih, ht in enumerate(nmr_fields):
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
            seed=9200 + 41 * ih,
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
        sse_inv_t1_0p5.append(round(float(c0.nmr_inv_t1_s_inv), 5))
        sse_inv_t1_1p1.append(round(float(c1.nmr_inv_t1_s_inv), 5))
        max_sr_err = max(
            max_sr_err,
            float(c0.audit["max_static_sum_rule_rel_error"]),
            float(c1.audit["max_static_sum_rule_rel_error"]),
        )
        if round(float(ht), 2) in (4.80, 5.93, 6.55):
            # Brillouin-zone star-averaged longitudinal dynamic susceptibility chi''(w) for w >= 0
            chi_im_avg = np.mean(c0.chi_imag_zz_per_meV[:, pos_mask], axis=0)
            spectra_by_H[f"{ht:.2f}"] = _r(chi_im_avg, 5)

        pt0 = bec_model._solve_point_state(0.50, float(ht))
        pt1 = bec_model._solve_point_state(1.10, float(ht))
        bose_inv_t1_0p5.append(round(bec_model.cl35_nmr_t1_rate_s_inv(0.50, float(ht), pt0["delta_eff_meV"], pt0["sigma_an_meV"]), 5))
        bose_inv_t1_1p1.append(round(bec_model.cl35_nmr_t1_rate_s_inv(1.10, float(ht), pt1["delta_eff_meV"], pt1["sigma_an_meV"]), 5))

    print(
        f"[sse-dyn] Matsubara-MaxEnt 35Cl 1/T1 (9 fields x 2 temps, max sum-rule err={max_sr_err:.2e}) "
        f"finished in {time.perf_counter() - t_dyn:.2f}s"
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
            "tbkt_72_K": tbkt_72_list,
            "tbkt_288_K": tbkt_288_list,
            "stiffness_by_H": stiff_by_H,
            "dome_fields_dense_T": _r(dome_h_dense, 3),
            "dome_tc_q2d_K": dome_tc_q2d,
            "dome_tbkt_dilute_K": dome_tbkt_dilute,
            "nmr_fields_T": _r(nmr_fields, 2),
            "sse_inv_T1_0p5K": sse_inv_t1_0p5,
            "sse_inv_T1_1p1K": sse_inv_t1_1p1,
            "bose_inv_T1_0p5K": bose_inv_t1_0p5,
            "bose_inv_T1_1p1K": bose_inv_t1_1p1,
            "maxent_sum_rule_rel_err": float(max_sr_err),
            "spec_omegas_meV": _r(w_spec_grid, 3),
            "chi_imag_0p5K_by_H": spectra_by_H,
        },
    }

    out_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB) in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
