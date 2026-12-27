# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Orthogonal 3D (J, K, h_[111]) Phase Diagram of the Spin-1/2 Kitaev-Heisenberg Honeycomb Model
in a [111] Magnetic Field via 18-Core Exact 2^16 / 2^18 Lanczos ED and 32-Spin (2^32) kamestm CAMPS:

  H(J, K, h_[111]) = sum_{<i,j>_gamma} [ J S_i . S_j + K S_i^gamma S_j^gamma ] - h_[111] sum_i c* . S_i
  (S_i^alpha = sigma_i^alpha / 2, c* = (1, 1, 1) / sqrt(3))

Maps the full orthogonal 3D box (J in [-1.0, +1.0], K in [-1.5, +1.5], h_[111] in [0.0, 1.10]) across:
  1. 3x3 honeycomb cylinder (P = 18, dim = 2^18 = 262,144): 18-core lock-free work-stealing exact
     Lanczos ED over a 17 x 17 x 13 = 3,757 3D voxel volume (Lieb's <W_p> = +1 exact at J = h = 0).
  2. 4x2 even x even periodic torus (P = 16, dim = 2^16 = 65,536): 17 x 17 x 13 = 3,757 2-pass
     Rayleigh-Ritz Lanczos ED 3D voxels with exact excitation gap Delta(J, K, h_[111]) and exact
     4-sublattice Klein duality (J, K) <-> (-J, K + 2J) (FM <-> Stripy, Neel <-> Zigzag).
  3. 4x4 even x even unfrustrated cylinder (P = 32, dim = 2^32 = 4.29e9): dual-frame bidirectional
     kamestm CAMPS (chi = 32) cross-sections at K = +1.0 (Zigzag -> AFM QSL -> Gapless U(1) QSL -> Neel)
     and K = -1.0 (FM -> FM QSL -> Stripy -> Neel) with exact H^2 variance and TV = 0 magic M_2 / P.

References:
  - J. Chaloupka, G. Jackeli, and G. Khaliullin, Phys. Rev. Lett. 105, 027204 (2010); 110, 097204 (2013).
  - L. Janssen, E. C. Andrade, and M. Vojta, Phys. Rev. B 94, 174443 (2016) [arXiv:1607.04640].
  - Z. Zhu, I. Kimchi, D. N. Sheng, and L. Fu, Phys. Rev. B 97, 241110(R) (2018).
  - M. Gohlke, R. Moessner, and F. Pollmann, Phys. Rev. B 98, 014418 (2018).
  - C. Hickey and S. Trebst, Nat. Commun. 10, 530 (2019).
  - X. Li, X. Qian, and M. Qin, Phys. Rev. B (2026) [doi:10.1103/7tdt-kx4l].
  - L. Lami and M. Collura, Phys. Rev. Lett. 131, 180401 (2023).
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

from equipoise import JKGammaJ3Honeycomb, run_jkgamma_camps  # noqa: E402

try:
    import equipoise_cpp as cpp  # type: ignore[import-not-found]

    HAS_CPP = hasattr(cpp, "JKGammaJ3CampsCpp") and hasattr(cpp.JKGammaJ3CampsCpp, "scan_jkh_grid_ed")
except ImportError:
    cpp = None
    HAS_CPP = False


# Phase IDs & Visual Palette across the 3D (J, K, h_[111]) Box
PHASE_SPECS = [
    (0, "Neel AFM", "#2563eb", "#93c5fd"),
    (1, "Zigzag AFM", "#059669", "#6ee7b7"),
    (2, "Stripy AFM", "#d97706", "#fcd34d"),
    (3, "Ferromagnet (FM)", "#dc2626", "#fca5a5"),
    (4, "AFM Kitaev QSL", "#0d9488", "#5eead4"),
    (5, "FM Kitaev QSL", "#0284c7", "#7dd3fc"),
    (6, "Gapless U(1) QSL", "#c026d3", "#f0abfc"),
    (7, "[111] Polarized", "#94a3b8", "#e2e8f0"),
]
PHASE_NAMES = {pid: name for pid, name, _, _ in PHASE_SPECS}
PHASE_COLORS = {pid: col for pid, _, col, _ in PHASE_SPECS}
PHASE_PASTELS = {pid: pcol for pid, _, _, pcol in PHASE_SPECS}


def classify_jkh_point(
    jv: float,
    kv: float,
    hv: float,
    *,
    p_spins: int,
    s_neel_conn: float,
    s_zz_conn_max: float,
    s_st_conn_max: float,
    m_neel_bragg: float,
    m_zz_bragg: float,
    m_st_bragg: float,
    m_fm_bragg: float,
    mag_parallel: float,
    mean_flux: float,
    half_cut_entropy: float,
    odd_cylinder_clean: bool = False,
) -> tuple[int, dict[str, float]]:
    """
    Classifies a microscopic state at `(J, K, h_[111])` into one of the 8 regimes using
    size-normalized connected transverse Bragg order parameters (immune to uniform [111]
    field-induced magnetization at arbitrary `h_[111] >= 0`), plaquette flux `<W_p>`,
    longitudinal polarization `2 * mag_parallel`, and half-cut entanglement `S_EE`.
    """
    denom = float(max(1, p_spins - 1))
    # Connected self-diagonal value: Tr(C_conn)/P = 0.75 - mean(|<S_i>|^2) <= 0.75 - mag_parallel^2
    c_diag_conn = max(0.50, 0.75 - mag_parallel * mag_parallel)

    mn_tr = math.sqrt(max(0.0, (s_neel_conn - c_diag_conn) / denom))
    # At h = 0, use full 3-M-star Klein-invariant Bragg amplitudes; as h grows, blend smoothly with
    # connected transverse correlations so uniform [111] polarization never leaks on odd L=3 cylinders.
    pol = min(1.0, max(0.0, 2.0 * mag_parallel))
    mzz_raw = m_zz_bragg
    mst_raw = m_st_bragg
    if odd_cylinder_clean:
        # Subtract 1/9 finite-size odd-L=3 overlap with uniform FM and Neel sectors
        mzz_raw = math.sqrt(max(0.0, mzz_raw * mzz_raw - (m_fm_bragg * m_fm_bragg) / 8.5))
        mst_raw = math.sqrt(max(0.0, mst_raw * mst_raw - (m_neel_bragg * m_neel_bragg) / 8.5))

    # Connected M-star transverse amplitude (up to factor sqrt(3) for 3-domain symmetric states)
    mzz_conn_1 = math.sqrt(max(0.0, (s_zz_conn_max - c_diag_conn) / denom))
    mst_conn_1 = math.sqrt(max(0.0, (s_st_conn_max - c_diag_conn) / denom))
    mzz_tr = max(mzz_conn_1, mzz_raw * math.sqrt(max(0.0, 1.0 - 0.85 * pol * pol)))
    mst_tr = max(mst_conn_1, mst_raw * math.sqrt(max(0.0, 1.0 - 0.85 * pol * pol)))
    mn_eff = max(mn_tr, m_neel_bragg * math.sqrt(max(0.0, 1.0 - 0.92 * pol * pol)))

    m_afm_max = max(mn_eff, mzz_tr, mst_tr)
    scores = {
        "m_neel_eff": round(mn_eff, 5),
        "m_zigzag_eff": round(mzz_tr, 5),
        "m_stripy_eff": round(mst_tr, 5),
        "m_fm_bragg": round(m_fm_bragg, 5),
        "pol_111": round(pol, 5),
    }

    # 1. Chiral Kitaev QSLs (strong conserved/proximate plaquette flux <W_p> >= 0.40, no strong AFM order)
    if mean_flux >= 0.40 and m_afm_max < 0.28 and pol < 0.60:
        if kv >= 0.0:
            return 4, scores  # AFM Kitaev QSL
        return 5, scores  # FM Kitaev QSL

    # 2. Antiferromagnetic ordered domes (Neel, Zigzag, Stripy)
    afm_thresh = 0.225
    if m_afm_max >= afm_thresh:
        if mn_eff >= mzz_tr and mn_eff >= mst_tr:
            return 0, scores  # Neel AFM
        if mzz_tr >= mst_tr:
            return 1, scores  # Zigzag AFM
        return 2, scores  # Stripy AFM

    # 3. Secondary Chiral Kitaev QSL boundary (0.33 <= <W_p> < 0.40)
    if mean_flux >= 0.33 and pol < 0.58:
        if kv >= 0.0:
            return 4, scores
        return 5, scores

    # 4. Spontaneous Ferromagnet (J < 0, FM exchange dominates over AFM Kitaev K < 0.92|J|, low external field)
    e_scale = max(0.20, math.hypot(jv, kv))
    if jv < -0.035 and kv < 0.92 * abs(jv) and (2.0 * m_fm_bragg >= 0.68) and (hv <= 0.32 * e_scale):
        return 3, scores  # Ferromagnet (FM)

    # 4. Field-Induced Intermediate Gapless U(1) QSL (K > 0, collapsed flux <W_p> < 0.34,
    #    no AFM Bragg order, moderate polarization, and high quantum entanglement S_EE)
    s_thresh = 1.48 if p_spins <= 20 else 1.15
    if kv > 0.15 and hv > 0.05 and pol < 0.64 and half_cut_entropy >= s_thresh:
        return 6, scores  # Gapless U(1) QSL

    # 5. High-field [111] Polarized Paramagnet
    if pol >= 0.45 or hv > 0.10:
        return 7, scores  # [111] Polarized

    # Low-field boundary fallback by dominant correlation (or origin J=K=h=0)
    if abs(jv) < 1e-12 and abs(kv) < 1e-12:
        return 7, scores
    if jv < -0.03 and 2.0 * m_fm_bragg >= 0.50:
        return 3, scores
    if kv >= 0.0:
        return (4 if abs(jv) <= 0.12 * max(0.2, kv) else (0 if jv > 0 else 1)), scores
    return (5 if abs(jv) <= 0.12 * max(0.2, abs(kv)) else (2 if jv > 0 else 3)), scores


def _dual_frame_scan_4x4(
    jv: float,
    kv: float,
    h_vals: np.ndarray,
    *,
    chi_max: int,
    n_sweeps: int,
    n_trials: int,
    coop_rounds: int,
    magic_samples: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """
    Scans a vertical `h_[111]` line at fixed `(J, K)` on the 32-spin `4x4` cylinder (`dim = 2^32`)
    using `JKGammaJ3CampsCpp::scan_field_stm`. Runs both `camps_flux` (`mode=2`) and `camps_id`
    (`mode=1`) near the Kitaev QSL canyon (`|J| <= 0.20 * max(0.3, |K|)`) and multi-ansatz
    `camps_id` inside the deep magnetic domes, selecting the pointwise lower-energy state.
    """
    u111 = np.ones(3, dtype=np.float64) / math.sqrt(3.0)
    b_fields = np.outer(h_vals, u111)
    eye3 = np.eye(3, dtype=np.float64)
    t0 = time.perf_counter()

    s_id = cpp.JKGammaJ3CampsCpp.scan_field_stm(
        l1=4, l2=4, J=jv, K=kv, Gamma=0.0, J3=0.0, B_fields=b_fields, g_tensor=eye3, mu_b=1.0,
        periodic_x=False, periodic_y=True, chi_max=chi_max, n_sweeps=n_sweeps, mode=1,
        polish_sweeps=2, n_trials=n_trials, coop_rounds=coop_rounds,
        compute_variance=True, compute_gap=False, compute_magic=True, magic_samples=magic_samples,
        seed=seed,
    )
    commits = int(s_id["stm_commits"])
    coops = int(s_id["coop_improvements"])
    near_qsl = abs(jv) <= 0.22 * max(0.25, abs(kv)) and abs(kv) > 0.1
    s_flx = None
    if near_qsl:
        s_flx = cpp.JKGammaJ3CampsCpp.scan_field_stm(
            l1=4, l2=4, J=jv, K=kv, Gamma=0.0, J3=0.0, B_fields=b_fields, g_tensor=eye3, mu_b=1.0,
            periodic_x=False, periodic_y=True, chi_max=chi_max, n_sweeps=n_sweeps, mode=2,
            polish_sweeps=2, n_trials=max(1, n_trials - 1), coop_rounds=coop_rounds,
            compute_variance=True, compute_gap=False, compute_magic=True, magic_samples=magic_samples,
            seed=seed + 40009,
        )
        commits += int(s_flx["stm_commits"])
        coops += int(s_flx["coop_improvements"])

    rows = []
    for ih, hv in enumerate(h_vals):
        ri = dict(s_id["results"][ih])
        win = "camps_id"
        if s_flx is not None:
            rf = dict(s_flx["results"][ih])
            if float(rf["energy"]) < float(ri["energy"]) - 1e-12:
                ri = rf
                win = "camps_flux"
        pid, sc = classify_jkh_point(
            jv, kv, float(hv),
            p_spins=32,
            s_neel_conn=float(ri["s_neel_conn"]),
            s_zz_conn_max=float(ri["s_zigzag_conn_max"]),
            s_st_conn_max=float(ri["s_stripy_conn_max"]),
            m_neel_bragg=float(ri["m_neel_bragg"]),
            m_zz_bragg=float(ri["m_zigzag_bragg"]),
            m_st_bragg=float(ri["m_stripy_bragg"]),
            m_fm_bragg=float(ri["m_fm_bragg"]),
            mag_parallel=float(ri["mag_parallel"]),
            mean_flux=float(ri["mean_flux"]),
            half_cut_entropy=float(ri["half_cut_entropy"]),
            odd_cylinder_clean=False,
        )
        rows.append(
            {
                "J": round(float(jv), 4),
                "K": round(float(kv), 4),
                "h": round(float(hv), 4),
                "phase_id": pid,
                "phase_name": PHASE_NAMES[pid],
                "winning_frame": win,
                "energy_per_spin": round(float(ri["energy_per_spin"]), 7),
                "variance_per_spin": round(float(ri["energy_variance"]) / 32.0, 7),
                "mean_flux": round(float(ri["mean_flux"]), 5),
                "nn_flux_corr": round(float(ri["nn_flux_corr"]), 5),
                "pol_111": sc["pol_111"],
                "m_neel_eff": sc["m_neel_eff"],
                "m_zigzag_eff": sc["m_zigzag_eff"],
                "m_stripy_eff": sc["m_stripy_eff"],
                "m_fm_bragg": sc["m_fm_bragg"],
                "half_cut_entropy": round(float(ri["half_cut_entropy"]), 5),
                "magic_m2_per_spin": round(float(ri["magic_m2"]) / 32.0, 5),
            }
        )
    return rows, {"wall_s": round(time.perf_counter() - t0, 2), "stm_commits": commits, "coop_improvements": coops}


def _pack_ed_grid(
    j_vals: np.ndarray,
    k_vals: np.ndarray,
    h_vals: np.ndarray,
    raw: dict,
    *,
    p_spins: int,
    odd_cylinder_clean: bool,
    include_gap: bool,
) -> dict:
    nj, nk, nh = len(j_vals), len(k_vals), len(h_vals)
    ntot = nj * nk * nh
    phase_ids = [0] * ntot
    m_neel_eff = [0.0] * ntot
    m_zz_eff = [0.0] * ntot
    m_st_eff = [0.0] * ntot
    pol_111 = [0.0] * ntot
    counts: dict[str, int] = {name: 0 for _, name, _, _ in PHASE_SPECS}

    for ij in range(nj):
        jv = float(j_vals[ij])
        for ik in range(nk):
            kv = float(k_vals[ik])
            for ih in range(nh):
                hv = float(h_vals[ih])
                idx = (ij * nk + ik) * nh + ih
                pid, sc = classify_jkh_point(
                    jv, kv, hv,
                    p_spins=p_spins,
                    s_neel_conn=float(raw["s_neel_conn"][idx]),
                    s_zz_conn_max=float(raw["s_zigzag_conn_max"][idx]),
                    s_st_conn_max=float(raw["s_stripy_conn_max"][idx]),
                    m_neel_bragg=float(raw["m_neel_bragg"][idx]),
                    m_zz_bragg=float(raw["m_zigzag_bragg"][idx]),
                    m_st_bragg=float(raw["m_stripy_bragg"][idx]),
                    m_fm_bragg=float(raw["m_fm_bragg"][idx]),
                    mag_parallel=float(raw["mag_parallel"][idx]),
                    mean_flux=float(raw["mean_flux"][idx]),
                    half_cut_entropy=float(raw["half_cut_entropy"][idx]),
                    odd_cylinder_clean=odd_cylinder_clean,
                )
                phase_ids[idx] = pid
                m_neel_eff[idx] = round(sc["m_neel_eff"], 4)
                m_zz_eff[idx] = round(sc["m_zigzag_eff"], 4)
                m_st_eff[idx] = round(sc["m_stripy_eff"], 4)
                pol_111[idx] = round(sc["pol_111"], 4)
                counts[PHASE_NAMES[pid]] += 1

    out = {
        "P": p_spins,
        "J_values": [round(float(x), 4) for x in j_vals],
        "K_values": [round(float(x), 4) for x in k_vals],
        "h_values": [round(float(x), 4) for x in h_vals],
        "wall_time_s": round(float(raw["wall_time_s"]), 2),
        "phase_counts": counts,
        "phase_id": phase_ids,
        "energy_per_spin": [round(float(x), 6) for x in raw["energy_per_spin"]],
        "mean_flux": [round(float(x), 4) for x in raw["mean_flux"]],
        "nn_flux_corr": [round(float(x), 4) for x in raw["nn_flux_corr"]],
        "pol_111": pol_111,
        "m_neel_eff": m_neel_eff,
        "m_zigzag_eff": m_zz_eff,
        "m_stripy_eff": m_st_eff,
        "m_fm_bragg": [round(float(x), 4) for x in raw["m_fm_bragg"]],
        "half_cut_entropy": [round(float(x), 4) for x in raw["half_cut_entropy"]],
    }
    if include_gap:
        out["gap"] = [round(max(0.0, float(x)), 5) for x in raw["gap"]]
    return out


def _compute_klein_duality_checks_4x2(
    j_vals: Sequence[float] | np.ndarray,
    k_vals: Sequence[float] | np.ndarray,
    nh: int,
    energy_per_spin_16: Sequence[float] | np.ndarray,
) -> list[dict]:
    """Verify exact 4-sublattice Klein duality (J, K) <-> (-J, K + 2J) across all dual pairs on the h = 0 plane."""
    j_map = {round(float(v), 4): i for i, v in enumerate(j_vals)}
    k_map = {round(float(v), 4): i for i, v in enumerate(k_vals)}
    nk = len(k_vals)
    klein_checks: list[dict] = []
    for j0_raw in j_vals:
        j0 = round(float(j0_raw), 4)
        if j0 >= -1.0e-9:
            continue
        jt = round(-j0, 4)
        if jt not in j_map:
            continue
        for k0_raw in k_vals:
            k0 = round(float(k0_raw), 4)
            kt = round(k0 + 2.0 * j0, 4)
            if kt not in k_map:
                continue
            i1 = (j_map[j0] * nk + k_map[k0]) * nh + 0
            i2 = (j_map[jt] * nk + k_map[kt]) * nh + 0
            e1 = float(energy_per_spin_16[i1])
            e2 = float(energy_per_spin_16[i2])
            klein_checks.append(
                {
                    "pair": f"({j0:+.2f},{k0:+.2f})<->({jt:+.2f},{kt:+.2f})",
                    "e1": round(e1, 8),
                    "e2": round(e2, 8),
                    "abs_diff": abs(e1 - e2),
                }
            )
    return klein_checks


def run_suite(quick: bool = False, ckpt_path: pathlib.Path | None = None) -> dict:
    if not HAS_CPP:
        raise RuntimeError("Requires compiled `equipoise_cpp` C++20 module (`python3 cpp/setup.py build_ext --inplace`).")

    t_all = time.perf_counter()
    u111 = np.ones(3, dtype=np.float64) / math.sqrt(3.0)

    if quick:
        j_vals = np.array([-1.0, -0.5, -0.08, 0.0, 0.08, 0.5, 1.0], dtype=np.float64)
        k_vals = np.array([-1.5, -1.0, -0.4, 0.0, 0.4, 1.0, 1.5], dtype=np.float64)
        h_vals = np.array([0.0, 0.05, 0.25, 0.50, 0.90], dtype=np.float64)
        j_32_pos = [-0.5, 0.0, 0.5]
        j_32_neg = [-0.5, 0.0, 0.5]
        h_32 = np.array([0.0, 0.25, 0.50, 0.90], dtype=np.float64)
        chi_32, sw_32, tr_32, cp_32, mag_samp = 14, 6, 1, 1, 512
        ed_iter = 110
    else:
        j_vals = np.array(
            [
                -1.00, -0.80, -0.60, -0.44, -0.30, -0.18, -0.09, -0.04,
                0.00,
                0.04, 0.09, 0.18, 0.30, 0.44, 0.60, 0.80, 1.00,
            ],
            dtype=np.float64,
        )
        k_vals = np.array(
            [
                -1.50, -1.25, -1.00, -0.75, -0.50, -0.30, -0.15, -0.05,
                0.00,
                0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.25, 1.50,
            ],
            dtype=np.float64,
        )
        h_vals = np.array(
            [0.00, 0.03, 0.08, 0.15, 0.24, 0.34, 0.43, 0.52, 0.62, 0.73, 0.85, 0.97, 1.10],
            dtype=np.float64,
        )
        j_32_pos = [-0.80, -0.50, -0.22, 0.00, 0.22, 0.50, 0.80]
        j_32_neg = [-0.75, -0.25, 0.00, 0.35, 0.75]
        h_32 = np.array([0.00, 0.10, 0.25, 0.40, 0.50, 0.70, 0.98], dtype=np.float64)
        chi_32, sw_32, tr_32, cp_32, mag_samp = 32, 12, 3, 2, 3072
        ed_iter = 175

    ntot = len(j_vals) * len(k_vals) * len(h_vals)
    print(
        f"Running Orthogonal 3D (J, K, h_[111]) Phase Diagram Suite (quick={quick}, voxels={len(j_vals)}x{len(k_vals)}x{len(h_vals)}={ntot})...",
        flush=True,
    )

    def _save_ckpt(payload: dict) -> None:
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    # 1. Primary 3x3 Cylinder (P = 18, dim = 2^18) 3D Orthogonal Voxel Scan
    raw_18 = cpp.JKGammaJ3CampsCpp.scan_jkh_grid_ed(
        l1=3, l2=3, J_values=j_vals, K_values=k_vals, h_values=h_vals, field_dir=u111,
        periodic_x=False, periodic_y=True, compute_gap=False, max_iter=ed_iter, tol=1e-11, seed=101,
    )
    grid_18 = _pack_ed_grid(j_vals, k_vals, h_vals, raw_18, p_spins=18, odd_cylinder_clean=True, include_gap=False)
    print(
        f"  [Stage 1] 3x3 (P=18, 2^18 ED) {ntot} 3D voxels completed in {grid_18['wall_time_s']:.1f}s | phases={grid_18['phase_counts']}",
        flush=True,
    )

    # 2. Even x Even 4x2 Periodic Torus (P = 16, dim = 2^16) 3D Voxel + Exact Gap & Klein Duality Scan
    raw_16 = cpp.JKGammaJ3CampsCpp.scan_jkh_grid_ed(
        l1=4, l2=2, J_values=j_vals, K_values=k_vals, h_values=h_vals, field_dir=u111,
        periodic_x=True, periodic_y=True, compute_gap=True, max_iter=ed_iter, tol=1e-11, seed=202,
    )
    grid_16 = _pack_ed_grid(j_vals, k_vals, h_vals, raw_16, p_spins=16, odd_cylinder_clean=False, include_gap=True)

    # Verify exact 4-sublattice Klein duality pairs present on the h = 0 grid
    klein_checks = _compute_klein_duality_checks_4x2(
        j_vals, k_vals, len(h_vals), raw_16["energy_per_spin"]
    )
    print(
        f"  [Stage 2] 4x2 (P=16, 2^16 torus + gap) {ntot} 3D voxels completed in {grid_16['wall_time_s']:.1f}s | klein={len(klein_checks)} pairs",
        flush=True,
    )

    _save_ckpt(
        {
            "chi_32": chi_32,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
            "klein_duality_checks_4x2": klein_checks,
            "grid_18_3x3": grid_18,
            "grid_16_4x2": grid_16,
            "camps_32_k_pos1": [],
            "camps_32_k_neg1": [],
            "stm_32_meta": {},
        }
    )

    # 3. Beyond-ED 32-Spin 4x4 Cylinder (P = 32, dim = 2^32) Dual-Frame kamestm CAMPS Cross-Sections
    camps_pos1: list[dict] = []
    camps_neg1: list[dict] = []
    stm_commits_32 = 0
    stm_coops_32 = 0
    t_st3 = time.perf_counter()

    for idx_j, jv in enumerate(j_32_pos):
        rows_j, meta_j = _dual_frame_scan_4x4(
            jv, 1.0, h_32, chi_max=chi_32, n_sweeps=sw_32, n_trials=tr_32,
            coop_rounds=cp_32, magic_samples=mag_samp, seed=3100 + 97 * idx_j,
        )
        camps_pos1.extend(rows_j)
        stm_commits_32 += meta_j["stm_commits"]
        stm_coops_32 += meta_j["coop_improvements"]
        print(
            f"  [Stage 3a 4x4 P=32 K=+1.0 J={jv:+.2f}] {meta_j['wall_s']:.1f}s | h=0 phase={rows_j[0]['phase_name']} (W={rows_j[0]['mean_flux']:+.3f}, M2/P={rows_j[0]['magic_m2_per_spin']:.3f})",
            flush=True,
        )

    for idx_j, jv in enumerate(j_32_neg):
        rows_j, meta_j = _dual_frame_scan_4x4(
            jv, -1.0, h_32, chi_max=chi_32, n_sweeps=sw_32, n_trials=tr_32,
            coop_rounds=cp_32, magic_samples=mag_samp, seed=5100 + 97 * idx_j,
        )
        camps_neg1.extend(rows_j)
        stm_commits_32 += meta_j["stm_commits"]
        stm_coops_32 += meta_j["coop_improvements"]
        print(
            f"  [Stage 3b 4x4 P=32 K=-1.0 J={jv:+.2f}] {meta_j['wall_s']:.1f}s | h=0 phase={rows_j[0]['phase_name']} (W={rows_j[0]['mean_flux']:+.3f}, M2/P={rows_j[0]['magic_m2_per_spin']:.3f})",
            flush=True,
        )

    cpp.kame_pool_trim()
    stm_meta = {
        "wall_s": round(time.perf_counter() - t_st3, 2),
        "stm_commits": stm_commits_32,
        "coop_improvements": stm_coops_32,
        "num_states_2pow32": len(camps_pos1) + len(camps_neg1),
    }
    total_wall = round(time.perf_counter() - t_all, 2)
    return {
        "chi_32": chi_32,
        "total_wall_s": total_wall,
        "klein_duality_checks_4x2": klein_checks,
        "grid_18_3x3": grid_18,
        "grid_16_4x2": grid_16,
        "camps_32_k_pos1": camps_pos1,
        "camps_32_k_neg1": camps_neg1,
        "stm_32_meta": stm_meta,
    }


def render_png(data: dict, out_png: pathlib.Path) -> None:
    W, H = 1380, 900
    g18 = data["grid_18_3x3"]
    g16 = data["grid_16_4x2"]
    c32_pos = data.get("camps_32_k_pos1", [])
    c32_neg = data.get("camps_32_k_neg1", [])
    chi32 = int(data.get("chi_32", 32))
    tot_min = float(data["total_wall_s"]) / 60.0

    j_vals = g18["J_values"]
    k_vals = g18["K_values"]
    h_vals = g18["h_values"]
    nj, nk, nh = len(j_vals), len(k_vals), len(h_vals)
    pids = g18["phase_id"]

    def idx3(ij: int, ik: int, ih: int) -> int:
        return (ij * nk + ik) * nh + ih

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; '
        'background:#f8fafc;">'
    ]

    # Header banner
    svg.append(
        '<text x="20" y="28" fill="#0f172a" font-size="15.6" font-weight="800">'
        "Orthogonal 3D (J, K, h_[111]) Phase Diagram of the Spin-1/2 Kitaev–Heisenberg Honeycomb Model up to 2³²"
        "</text>"
    )
    svg.append(
        f'<text x="20" y="45" fill="#475569" font-size="10.6">'
        f"H = ∑ [J S_i·S_j + K S_i^γ S_j^γ] − h_[111] ∑ c*·S_i | "
        f"{nj}×{nk}×{nh} = {nj*nk*nh:,d} voxels on 3×3 (2¹⁸ ED) + {nj*nk*nh:,d} on 4×2 torus (2¹⁶ ED + gap) "
        f"+ {len(c32_pos)+len(c32_neg)} states on 4×4 (P = 32, 2³² kamestm CAMPS χ = {chi32}, {tot_min:.1f} min)"
        "</text>"
    )

    panels = [
        (
            16, 56, 668, 424,
            "(a) Orthogonal 3D Box (x = J, y = K, z = h_[111]): Magnetic Domes &amp; Kitaev / U(1) QSL Wedge",
            "Isometric 3D phase-dome rendering ([111]-Polarized exterior transparent to reveal interior 3D domes &amp; QSL canyon)",
        ),
        (
            698, 56, 666, 424,
            "(b) Orthogonal Cross-Sections: Basal h_[111] = 0 (J–K) Plane &amp; Vertical J = 0 (K–h_[111]) Wall",
            "Left: all 6 basal Kitaev–Heisenberg phases + Klein rays K = −2J | Right: FM vs AFM Kitaev &amp; U(1) QSL linear cone",
        ),
        (
            16, 492, 668, 392,
            f"(c) Vertical K = +1.0 Plane (J vs h_[111]): 3×3 (2¹⁸ ED) + 4×4 (P = 32, 2³² CAMPS χ = {chi32}) Overlay",
            "Zigzag AFM dome → Chiral AFM Kitaev QSL → Field-Induced Gapless U(1) QSL → Néel AFM dome (circles: 32-spin CAMPS)",
        ),
        (
            698, 492, 666, 392,
            f"(d) Beyond-ED 4×4 (P = 32, 2³²) Order Parameters &amp; TV = 0 Magic M₂/P Across K = ±1.0 Cuts",
            "Top: K = +1.0 cut (Zigzag → AFM/U(1) QSL → Néel) | Bottom: K = −1.0 cut (FM → FM QSL → Stripy → Néel)",
        ),
    ]
    for px, py, pw, ph, t1, t2 in panels:
        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
        svg.append(f'<text x="{px + 14}" y="{py + 22}" fill="#0f172a" font-size="12.1" font-weight="700">{t1}</text>')
        svg.append(f'<text x="{px + 14}" y="{py + 38}" fill="#475569" font-size="9.5">{t2}</text>')
        svg.append(f'<line x1="{px + 12}" y1="{py + 46}" x2="{px + pw - 12}" y2="{py + 46}" stroke="#e2e8f0" stroke-width="1"/>')

    # =========================================================================
    # PANEL (a): Isometric Orthogonal 3D Voxel Box (J in [-1, 1], K in [-1.5, 1.5], h in [0, 1.1])
    # =========================================================================
    j_min, j_max = j_vals[0], j_vals[-1]
    k_min, k_max = k_vals[0], k_vals[-1]
    h_min, h_max = h_vals[0], h_vals[-1]

    yaw = math.radians(-38.0)
    pitch = math.radians(25.0)
    cy_a, sy_a = math.cos(yaw), math.sin(yaw)
    cp_a, sp_a = math.cos(pitch), math.sin(pitch)
    cx_3d, cy_3d, scl_3d = 282.0, 278.0, 116.0

    def proj3d(jv: float, kv: float, hv: float) -> tuple[float, float, float]:
        # Normalized box coordinates in [-1, +1] (J -> X, K -> Y, h -> Z in [-0.85, +0.85])
        nx = 2.0 * (jv - j_min) / max(1e-9, j_max - j_min) - 1.0
        ny = 2.0 * (kv - k_min) / max(1e-9, k_max - k_min) - 1.0
        nz = 1.55 * ((hv - h_min) / max(1e-9, h_max - h_min) - 0.45)
        xr = nx * cy_a - ny * sy_a
        yr = nx * sy_a + ny * cy_a
        sx = cx_3d + scl_3d * xr
        sy = cy_3d - scl_3d * (nz * cp_a - yr * sp_a)
        depth = yr * cp_a + nz * sp_a
        return sx, sy, depth

    # Back walls & floor grid of the 3D box (J=-1 back-left wall, K=+1.5 back-right wall, h=0 floor)
    floor_corners = [proj3d(j_min, k_min, h_min), proj3d(j_max, k_min, h_min), proj3d(j_max, k_max, h_min), proj3d(j_min, k_max, h_min)]
    svg.append(
        '<polygon points="' + " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in floor_corners) + '" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for jg in (-1.0, -0.5, 0.0, 0.5, 1.0):
        p0, p1 = proj3d(jg, k_min, h_min), proj3d(jg, k_max, h_min)
        p2 = proj3d(jg, k_max, h_max)
        sw_g = "1.2" if abs(jg) < 1e-6 else "0.7"
        col_g = "#94a3b8" if abs(jg) < 1e-6 else "#e2e8f0"
        svg.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="{col_g}" stroke-width="{sw_g}"/>')
        svg.append(f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
    for kg in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        p0, p1 = proj3d(j_min, kg, h_min), proj3d(j_max, kg, h_min)
        p2 = proj3d(j_min, kg, h_max)
        sw_g = "1.2" if abs(kg) < 1e-6 else "0.7"
        col_g = "#94a3b8" if abs(kg) < 1e-6 else "#e2e8f0"
        svg.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="{col_g}" stroke-width="{sw_g}"/>')
        svg.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
    for hg in (0.0, 0.35, 0.70, 1.10):
        p0, p1, p2 = proj3d(j_min, k_min, hg), proj3d(j_min, k_max, hg), proj3d(j_max, k_max, hg)
        svg.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')
        svg.append(f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#e2e8f0" stroke-width="0.7"/>')

    # Klein duality dashed ray K = -2J on the h = 0 floor
    pk0, pk1 = proj3d(-0.75, 1.50, 0.0), proj3d(0.75, -1.50, 0.0)
    svg.append(f'<line x1="{pk0[0]:.1f}" y1="{pk0[1]:.1f}" x2="{pk1[0]:.1f}" y2="{pk1[1]:.1f}" stroke="#475569" stroke-width="1.3" stroke-dasharray="4 3"/>')

    # Painter's algorithm 3D isometric voxel cubes for all non-trivial phases (phase_id != 7)
    voxels_draw = []
    for ij in range(nj):
        j0 = 0.5 * (j_vals[ij] + j_vals[max(0, ij - 1)]) if ij > 0 else j_vals[0]
        j1 = 0.5 * (j_vals[ij] + j_vals[min(nj - 1, ij + 1)]) if ij < nj - 1 else j_vals[-1]
        for ik in range(nk):
            k0 = 0.5 * (k_vals[ik] + k_vals[max(0, ik - 1)]) if ik > 0 else k_vals[0]
            k1 = 0.5 * (k_vals[ik] + k_vals[min(nk - 1, ik + 1)]) if ik < nk - 1 else k_vals[-1]
            for ih in range(nh):
                pid = pids[idx3(ij, ik, ih)]
                if pid == 7:
                    continue  # Keep [111] Polarized exterior transparent
                # Surface-cull completely buried interior voxels of the exact same phase for crisp rendering
                if (
                    0 < ij < nj - 1
                    and 0 < ik < nk - 1
                    and 0 < ih < nh - 1
                    and pids[idx3(ij - 1, ik, ih)] == pid
                    and pids[idx3(ij + 1, ik, ih)] == pid
                    and pids[idx3(ij, ik - 1, ih)] == pid
                    and pids[idx3(ij, ik + 1, ih)] == pid
                    and pids[idx3(ij, ik, ih - 1)] == pid
                    and pids[idx3(ij, ik, ih + 1)] == pid
                ):
                    continue
                h0 = 0.5 * (h_vals[ih] + h_vals[max(0, ih - 1)]) if ih > 0 else h_vals[0]
                h1 = 0.5 * (h_vals[ih] + h_vals[min(nh - 1, ih + 1)]) if ih < nh - 1 else h_vals[-1]
                # Hairline 3% facet inset for crisp 3D volume definition
                jc, kc, hc = 0.5 * (j0 + j1), 0.5 * (k0 + k1), 0.5 * (h0 + h1)
                ja, jb = jc + 0.485 * (j0 - jc), jc + 0.485 * (j1 - jc)
                ka, kb = kc + 0.485 * (k0 - kc), kc + 0.485 * (k1 - kc)
                ha, hb = hc + 0.485 * (h0 - hc), hc + 0.485 * (h1 - hc)
                _, _, dep = proj3d(jc, kc, hc)
                voxels_draw.append((dep, pid, ja, jb, ka, kb, ha, hb))

    # Sort back-to-front (largest depth `yr*cp + nz*sp` is farthest back when sp > 0, wait:
    # in proj3d, sy = cy_3d - scl*(nz*cp - yr*sp), so LARGER yr moves DOWN on screen => closer to viewer!
    # Smaller yr is farther back! Let's verify: at yaw=-38 deg, nx=+1, ny=-1 (front-right corner J=+1, K=-1.5)
    # gives yr = (+1)*sin(-38) + (-1)*cos(-38) = -0.616 - 0.788 = -1.404 (smaller yr => LOWER sy? Wait:
    # -(-1.404)*sp = +1.404*sp => sy = cy_3d - (+1.404*sp) = HIGHER on screen! Wait: let's check!)
    # Check screen Y of floor corners at nz = -0.6975:
    #   (j_min=-1, k_max=+1.5): nx=-1, ny=+1 => yr = (-1)(-0.616) + (+1)(0.788) = +1.404 => sy = cy - scl*(nz*cp - 1.404*sp) -> LARGER sy (FRONT corner!)
    #   (j_max=+1, k_min=-1.5): nx=+1, ny=-1 => yr = -1.404 => SMALLER sy (BACK corner!)
    # Wait: if yr = +1.404 has LARGER sy (bottom of screen = CLOSEST to viewer!), then back-to-front is
    # SMALLEST yr FIRST (ascending `yr`, and ascending `nz` from floor `h_min` to top `h_max`)!
    def _cam_dist(item: tuple) -> float:
        _, _, ja, jb, ka, kb, ha, hb = item
        jc, kc, hc = 0.5 * (ja + jb), 0.5 * (ka + kb), 0.5 * (ha + hb)
        nx = 2.0 * (jc - j_min) / max(1e-9, j_max - j_min) - 1.0
        ny = 2.0 * (kc - k_min) / max(1e-9, k_max - k_min) - 1.0
        nz = 1.55 * ((hc - h_min) / max(1e-9, h_max - h_min) - 0.45)
        yr = nx * sy_a + ny * cy_a
        return yr * cp_a + nz * sp_a  # Larger yr and larger nz = closer to viewer!

    voxels_draw.sort(key=_cam_dist)

    for _, pid, ja, jb, ka, kb, ha, hb in voxels_draw:
        col_top = PHASE_PASTELS[pid]
        col_side = PHASE_COLORS[pid]
        op_v = "0.90" if pid in (4, 5, 6) else "0.72"
        # Visible faces when camera looks from (+yr, +nz):
        # yr increases with (-nx * 0.616 + ny * 0.788), i.e. toward (nx -> -1 [ja], ny -> +1 [kb]) and top (hb)!
        p_t0 = proj3d(ja, ka, hb)
        p_t1 = proj3d(jb, ka, hb)
        p_t2 = proj3d(jb, kb, hb)
        p_t3 = proj3d(ja, kb, hb)
        p_b0 = proj3d(ja, ka, ha)
        p_b2 = proj3d(jb, kb, ha)
        p_b3 = proj3d(ja, kb, ha)
        # Left-front face (x = ja): p_b0 -> p_b3 -> p_t3 -> p_t0
        svg.append(
            f'<polygon points="{p_b0[0]:.1f},{p_b0[1]:.1f} {p_b3[0]:.1f},{p_b3[1]:.1f} {p_t3[0]:.1f},{p_t3[1]:.1f} {p_t0[0]:.1f},{p_t0[1]:.1f}" '
            f'fill="{col_side}" fill-opacity="{op_v}" stroke="#ffffff" stroke-width="0.35" stroke-opacity="0.55"/>'
        )
        # Right-front face (y = kb): p_b3 -> p_b2 -> p_t2 -> p_t3
        svg.append(
            f'<polygon points="{p_b3[0]:.1f},{p_b3[1]:.1f} {p_b2[0]:.1f},{p_b2[1]:.1f} {p_t2[0]:.1f},{p_t2[1]:.1f} {p_t3[0]:.1f},{p_t3[1]:.1f}" '
            f'fill="{col_side}" fill-opacity="{op_v}" stroke="#ffffff" stroke-width="0.35" stroke-opacity="0.55"/>'
        )
        # Top face (z = hb): p_t0 -> p_t1 -> p_t2 -> p_t3
        svg.append(
            f'<polygon points="{p_t0[0]:.1f},{p_t0[1]:.1f} {p_t1[0]:.1f},{p_t1[1]:.1f} {p_t2[0]:.1f},{p_t2[1]:.1f} {p_t3[0]:.1f},{p_t3[1]:.1f}" '
            f'fill="{col_top}" fill-opacity="{op_v}" stroke="{col_side}" stroke-width="0.4" stroke-opacity="0.65"/>'
        )

    # Front wireframe edges of the 3D bounding box + axis labels
    c000 = proj3d(j_min, k_min, h_min)
    c100 = proj3d(j_max, k_min, h_min)
    c110 = proj3d(j_max, k_max, h_min)
    c010 = proj3d(j_min, k_max, h_min)
    c001 = proj3d(j_min, k_min, h_max)
    c101 = proj3d(j_max, k_min, h_max)
    c111 = proj3d(j_max, k_max, h_max)
    c011 = proj3d(j_min, k_max, h_max)
    for pa, pb in [(c001, c101), (c101, c111), (c111, c011), (c011, c001), (c010, c011), (c110, c111), (c000, c010), (c010, c110)]:
        svg.append(f'<line x1="{pa[0]:.1f}" y1="{pa[1]:.1f}" x2="{pb[0]:.1f}" y2="{pb[1]:.1f}" stroke="#475569" stroke-width="1.1" stroke-opacity="0.75"/>')

    # Axis ticks & titles on the 3D box
    for jv_t in (-1.0, 0.0, 1.0):
        pt = proj3d(jv_t, k_max + 0.14, h_min)
        svg.append(f'<text x="{pt[0] - 8:.1f}" y="{pt[1] + 10:.1f}" fill="#1e293b" font-size="8.6" font-weight="600">{jv_t:+.1f}</text>')
    pt_jl = proj3d(0.36, k_max + 0.48, h_min)
    svg.append(f'<text x="{pt_jl[0] - 12:.1f}" y="{pt_jl[1] + 14:.1f}" fill="#0f172a" font-size="9.8" font-weight="700">Heisenberg J</text>')

    for kv_t in (-1.5, 0.0, 1.5):
        pt = proj3d(j_min - 0.14, kv_t, h_min)
        svg.append(f'<text x="{pt[0] - 20:.1f}" y="{pt[1] + 8:.1f}" fill="#1e293b" font-size="8.6" font-weight="600">{kv_t:+.1f}</text>')
    pt_kl = proj3d(j_min - 0.42, 0.1, h_min)
    svg.append(f'<text x="{pt_kl[0] - 32:.1f}" y="{pt_kl[1] + 12:.1f}" fill="#0f172a" font-size="9.8" font-weight="700">Kitaev K</text>')

    for hv_t in (0.0, 0.55, 1.10):
        pt = proj3d(j_max, k_max, hv_t)
        svg.append(f'<text x="{pt[0] + 6:.1f}" y="{pt[1] + 3:.1f}" fill="#1e293b" font-size="8.5" font-weight="600">{hv_t:.2f}</text>')
    pt_hl = proj3d(j_max, k_max, 0.80)
    svg.append(f'<text x="{pt_hl[0] + 34:.1f}" y="{pt_hl[1] + 3:.1f}" fill="#0f172a" font-size="9.4" font-weight="700">h_[111]</text>')

    # Phase legend column on the right side of Panel (a)
    lx_a, ly_a = 548.0, 118.0
    svg.append(f'<rect x="{lx_a - 8}" y="{ly_a - 14}" width="128" height="196" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/>')
    svg.append(f'<text x="{lx_a}" y="{ly_a}" fill="#0f172a" font-size="9.1" font-weight="700">3D Quantum Phases</text>')
    for idx_p, (pid, pname, pcol, _) in enumerate(PHASE_SPECS):
        yy = ly_a + 18 + idx_p * 21.0
        fill_op = "0.22" if pid == 7 else "0.88"
        svg.append(f'<rect x="{lx_a}" y="{yy - 9:.1f}" width="12" height="11" rx="2" fill="{pcol}" fill-opacity="{fill_op}" stroke="{pcol}" stroke-width="1"/>')
        lbl_p = "[111] Pol. (clear)" if pid == 7 else pname
        svg.append(f'<text x="{lx_a + 17}" y="{yy:.1f}" fill="#1e293b" font-size="8.4" font-weight="600">{lbl_p}</text>')

    # =========================================================================
    # PANEL (b): Left = Basal h_[111] = 0 (J vs K) Plane | Right = Vertical J = 0 (K vs h_[111]) Wall
    # =========================================================================
    # Sub-panel b1: h = 0 (J in [-1,1], K in [-1.5, 1.5])
    b1x, b1y, b1w, b1h = 746.0, 124.0, 256.0, 292.0
    svg.append(f'<text x="{b1x + 12}" y="{b1y - 8}" fill="#0f172a" font-size="9.6" font-weight="700">Basal Plane h_[111] = 0 (J vs K)</text>')
    for ij in range(nj):
        ja = j_vals[0] if ij == 0 else 0.5 * (j_vals[ij - 1] + j_vals[ij])
        jb = j_vals[-1] if ij == nj - 1 else 0.5 * (j_vals[ij] + j_vals[ij + 1])
        x0 = b1x + ((ja - j_min) / (j_max - j_min)) * b1w
        x1 = b1x + ((jb - j_min) / (j_max - j_min)) * b1w
        for ik in range(nk):
            ka = k_vals[0] if ik == 0 else 0.5 * (k_vals[ik - 1] + k_vals[ik])
            kb = k_vals[-1] if ik == nk - 1 else 0.5 * (k_vals[ik] + k_vals[ik + 1])
            y1 = b1y + b1h - ((ka - k_min) / (k_max - k_min)) * b1h
            y0 = b1y + b1h - ((kb - k_min) / (k_max - k_min)) * b1h
            pid = pids[idx3(ij, ik, 0)]
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(0.5, x1 - x0 + 0.4):.1f}" height="{max(0.5, y1 - y0 + 0.4):.1f}" '
                f'fill="{PHASE_COLORS[pid]}" fill-opacity="0.80"/>'
            )
    # Klein duality line K = -2J on b1
    kx0 = b1x + ((-0.75 - j_min) / (j_max - j_min)) * b1w
    ky0 = b1y + b1h - ((1.50 - k_min) / (k_max - k_min)) * b1h
    kx1 = b1x + ((0.75 - j_min) / (j_max - j_min)) * b1w
    ky1 = b1y + b1h - ((-1.50 - k_min) / (k_max - k_min)) * b1h
    svg.append(f'<line x1="{kx0:.1f}" y1="{ky0:.1f}" x2="{kx1:.1f}" y2="{ky1:.1f}" stroke="#ffffff" stroke-width="1.8" stroke-dasharray="5 3"/>')
    svg.append(f'<line x1="{b1x + 0.5*b1w:.1f}" y1="{b1y}" x2="{b1x + 0.5*b1w:.1f}" y2="{b1y + b1h}" stroke="#ffffff" stroke-width="0.9" stroke-opacity="0.7"/>')
    svg.append(f'<line x1="{b1x}" y1="{b1y + 0.5*b1h:.1f}" x2="{b1x + b1w}" y2="{b1y + 0.5*b1h:.1f}" stroke="#ffffff" stroke-width="0.9" stroke-opacity="0.7"/>')
    svg.append(f'<rect x="{b1x}" y="{b1y}" width="{b1w}" height="{b1h}" fill="none" stroke="#64748b" stroke-width="1.1"/>')
    for jv_t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        xx = b1x + ((jv_t - j_min) / (j_max - j_min)) * b1w
        svg.append(f'<text x="{xx - 10:.1f}" y="{b1y + b1h + 14:.1f}" fill="#475569" font-size="8.6">{jv_t:+.1f}</text>')
    for kv_t in (-1.5, -0.75, 0.0, 0.75, 1.5):
        yy = b1y + b1h - ((kv_t - k_min) / (k_max - k_min)) * b1h
        svg.append(f'<text x="{b1x - 28:.1f}" y="{yy + 3:.1f}" fill="#475569" font-size="8.5">{kv_t:+.2f}</text>')
    svg.append(f'<text x="{b1x + 96}" y="{b1y + b1h + 30}" fill="#0f172a" font-size="9.5" font-weight="600">Heisenberg J</text>')
    svg.append(f'<text x="{b1x - 36}" y="{b1y + 168}" fill="#0f172a" font-size="9.5" font-weight="600" transform="rotate(-90 {b1x - 36} {b1y + 168})">Kitaev K</text>')
    svg.append(f'<text x="{b1x + 14}" y="{b1y + 36}" fill="#ffffff" font-size="9.0" font-weight="700">Zigzag</text>')
    svg.append(f'<text x="{b1x + 184}" y="{b1y + 92}" fill="#ffffff" font-size="9.0" font-weight="700">Néel</text>')
    svg.append(f'<text x="{b1x + 28}" y="{b1y + 206}" fill="#ffffff" font-size="9.0" font-weight="700">FM</text>')
    svg.append(f'<text x="{b1x + 180}" y="{b1y + 258}" fill="#ffffff" font-size="9.0" font-weight="700">Stripy</text>')
    svg.append(f'<text x="{b1x + 138}" y="{b1y + 216}" fill="#ffffff" font-size="7.9" font-weight="700">K = −2J</text>')

    # Sub-panel b2: Vertical J = 0 Pure Kitaev Wall (K vs h_[111])
    b2x, b2y, b2w, b2h = 1068.0, 124.0, 272.0, 292.0
    ij_zero = int(np.argmin(np.abs(np.asarray(j_vals))))
    svg.append(f'<text x="{b2x + 8}" y="{b2y - 8}" fill="#0f172a" font-size="9.6" font-weight="700">Pure Kitaev Wall J = 0 (K vs h_[111])</text>')
    for ik in range(nk):
        ka = k_vals[0] if ik == 0 else 0.5 * (k_vals[ik - 1] + k_vals[ik])
        kb = k_vals[-1] if ik == nk - 1 else 0.5 * (k_vals[ik] + k_vals[ik + 1])
        x0 = b2x + ((ka - k_min) / (k_max - k_min)) * b2w
        x1 = b2x + ((kb - k_min) / (k_max - k_min)) * b2w
        for ih in range(nh):
            ha = h_vals[0] if ih == 0 else 0.5 * (h_vals[ih - 1] + h_vals[ih])
            hb = h_vals[-1] if ih == nh - 1 else 0.5 * (h_vals[ih] + h_vals[ih + 1])
            y1 = b2y + b2h - ((ha - h_min) / (h_max - h_min)) * b2h
            y0 = b2y + b2h - ((hb - h_min) / (h_max - h_min)) * b2h
            pid = pids[idx3(ij_zero, ik, ih)]
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(0.5, x1 - x0 + 0.4):.1f}" height="{max(0.5, y1 - y0 + 0.4):.1f}" '
                f'fill="{PHASE_COLORS[pid]}" fill-opacity="0.82"/>'
            )
    # Theoretical linear scaling lines h_c1 = 0.36 K and h_c2 = 0.55 K for K > 0
    xk0 = b2x + ((0.0 - k_min) / (k_max - k_min)) * b2w
    yk0 = b2y + b2h
    xk1 = b2x + ((k_max - k_min) / (k_max - k_min)) * b2w
    yk_c1 = b2y + b2h - ((0.36 * k_max - h_min) / (h_max - h_min)) * b2h
    yk_c2 = b2y + b2h - ((0.55 * k_max - h_min) / (h_max - h_min)) * b2h
    svg.append(f'<line x1="{xk0:.1f}" y1="{yk0:.1f}" x2="{xk1:.1f}" y2="{yk_c1:.1f}" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="4 2"/>')
    svg.append(f'<line x1="{xk0:.1f}" y1="{yk0:.1f}" x2="{xk1:.1f}" y2="{yk_c2:.1f}" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="4 2"/>')
    svg.append(f'<rect x="{b2x}" y="{b2y}" width="{b2w}" height="{b2h}" fill="none" stroke="#64748b" stroke-width="1.1"/>')
    for kv_t in (-1.5, -0.75, 0.0, 0.75, 1.5):
        xx = b2x + ((kv_t - k_min) / (k_max - k_min)) * b2w
        svg.append(f'<text x="{xx - 11:.1f}" y="{b2y + b2h + 14:.1f}" fill="#475569" font-size="8.5">{kv_t:+.2f}</text>')
    for hv_t in (0.0, 0.25, 0.50, 0.75, 1.00):
        if hv_t > h_max + 0.02:
            continue
        yy = b2y + b2h - ((hv_t - h_min) / (h_max - h_min)) * b2h
        svg.append(f'<text x="{b2x - 26:.1f}" y="{yy + 3:.1f}" fill="#475569" font-size="8.5">{hv_t:.2f}</text>')
    svg.append(f'<text x="{b2x + 108}" y="{b2y + b2h + 30}" fill="#0f172a" font-size="9.5" font-weight="600">Kitaev K</text>')
    svg.append(f'<text x="{b2x - 36}" y="{b2y + 188}" fill="#0f172a" font-size="9.5" font-weight="600" transform="rotate(-90 {b2x - 36} {b2y + 188})">Field h_[111]</text>')
    svg.append(f'<text x="{b2x + 168}" y="{b2y + 258}" fill="#ffffff" font-size="8.8" font-weight="700">AFM QSL</text>')
    svg.append(f'<text x="{b2x + 168}" y="{b2y + 166}" fill="#ffffff" font-size="8.6" font-weight="700">U(1) QSL</text>')
    svg.append(f'<text x="{b2x + 42}" y="{b2y + 115}" fill="#1e293b" font-size="8.8" font-weight="700">[111] Polarized</text>')
    svg.append(f'<text x="{b2x + 12}" y="{b2y + 281}" fill="#ffffff" font-size="7.8" font-weight="700">FM QSL</text>')

    # =========================================================================
    # PANEL (c): Vertical K = +1.0 Plane (J vs h_[111]) + 4x4 (P=32) CAMPS Overlay
    # =========================================================================
    cx0, cy0, cw, ch = 72.0, 554.0, 584.0, 266.0
    ik_pos1 = int(np.argmin(np.abs(np.asarray(k_vals) - 1.0)))
    for ij in range(nj):
        ja = j_vals[0] if ij == 0 else 0.5 * (j_vals[ij - 1] + j_vals[ij])
        jb = j_vals[-1] if ij == nj - 1 else 0.5 * (j_vals[ij] + j_vals[ij + 1])
        x0 = cx0 + ((ja - j_min) / (j_max - j_min)) * cw
        x1 = cx0 + ((jb - j_min) / (j_max - j_min)) * cw
        for ih in range(nh):
            ha = h_vals[0] if ih == 0 else 0.5 * (h_vals[ih - 1] + h_vals[ih])
            hb = h_vals[-1] if ih == nh - 1 else 0.5 * (h_vals[ih] + h_vals[ih + 1])
            y1 = cy0 + ch - ((ha - h_min) / (h_max - h_min)) * ch
            y0 = cy0 + ch - ((hb - h_min) / (h_max - h_min)) * ch
            pid = pids[idx3(ij, ik_pos1, ih)]
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(0.5, x1 - x0 + 0.4):.1f}" height="{max(0.5, y1 - y0 + 0.4):.1f}" '
                f'fill="{PHASE_COLORS[pid]}" fill-opacity="0.72"/>'
            )

    # Overlay 32-spin 4x4 (2^32) CAMPS phase classification circles
    for r32 in c32_pos:
        jv_c, hv_c = float(r32["J"]), float(r32["h"])
        if hv_c < h_min - 1e-6 or hv_c > h_max + 1e-6:
            continue
        xx = cx0 + ((jv_c - j_min) / (j_max - j_min)) * cw
        yy = cy0 + ch - ((hv_c - h_min) / (h_max - h_min)) * ch
        p32 = int(r32["phase_id"])
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.0" fill="{PHASE_COLORS[p32]}" stroke="#ffffff" stroke-width="1.7"/>')

    svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="none" stroke="#64748b" stroke-width="1.1"/>')
    for jv_t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        xx = cx0 + ((jv_t - j_min) / (j_max - j_min)) * cw
        svg.append(f'<line x1="{xx:.1f}" y1="{cy0 + ch}" x2="{xx:.1f}" y2="{cy0 + ch + 4}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{xx - 10:.1f}" y="{cy0 + ch + 15:.1f}" fill="#475569" font-size="8.8">{jv_t:+.1f}</text>')
    for hv_t in (0.0, 0.25, 0.50, 0.75, 1.00):
        if hv_t > h_max + 0.02:
            continue
        yy = cy0 + ch - ((hv_t - h_min) / (h_max - h_min)) * ch
        svg.append(f'<line x1="{cx0 - 4}" y1="{yy:.1f}" x2="{cx0}" y2="{yy:.1f}" stroke="#475569" stroke-width="1"/>')
        svg.append(f'<text x="{cx0 - 28:.1f}" y="{yy + 3:.1f}" fill="#475569" font-size="8.8">{hv_t:.2f}</text>')

    svg.append(f'<text x="{cx0 + 225}" y="{cy0 + ch + 33}" fill="#0f172a" font-size="9.8" font-weight="600">Heisenberg exchange J (at K = +1.0)</text>')
    svg.append(f'<text x="{cx0 - 42}" y="{cy0 + 185}" fill="#0f172a" font-size="9.6" font-weight="600" transform="rotate(-90 {cx0 - 42} {cy0 + 185})">[111] Field h_[111]</text>')
    svg.append(f'<text x="{cx0 + 44}" y="{cy0 + 229}" fill="#ffffff" font-size="10.0" font-weight="800">Zigzag AFM Dome</text>')
    svg.append(f'<text x="{cx0 + 408}" y="{cy0 + 229}" fill="#ffffff" font-size="10.0" font-weight="800">Néel AFM Dome</text>')
    svg.append(f'<text x="{cx0 + 252}" y="{cy0 + 251}" fill="#ffffff" font-size="8.4" font-weight="800">AFM Kitaev QSL</text>')
    svg.append(f'<text x="{cx0 + 244}" y="{cy0 + 135}" fill="#ffffff" font-size="8.5" font-weight="800">Gapless U(1)</text>')
    svg.append(
        f'<text x="{cx0 + 16}" y="{cy0 + ch + 50}" fill="#334155" font-size="8.5">'
        f"Background: 3×3 (2¹⁸ Lanczos ED) | White-ringed circles: 4×4 cylinder (P = 32, dim = 2³², dual-frame kamestm CAMPS χ = {chi32})</text>"
    )

    # =========================================================================
    # PANEL (d): Top = 4x4 (P=32, K=+1.0) Order & TV=0 Magic M_2/P vs J
    #            Bottom = 4x4 (P=32, K=-1.0) FM/Stripy Order & TV=0 Magic M_2/P vs J
    # =========================================================================
    for sub_i, (rows_32, k_lbl, dy0) in enumerate([(c32_pos, "K = +1.0 (AFM Kitaev Cut)", 552.0), (c32_neg, "K = −1.0 (FM Kitaev Cut)", 708.0)]):
        dx0, dw, dh = 752.0, 566.0, 108.0
        svg.append(f'<rect x="{dx0}" y="{dy0}" width="{dw}" height="{dh}" fill="none" stroke="#94a3b8" stroke-width="1.0"/>')
        svg.append(f'<text x="{dx0 + 8}" y="{dy0 - 5}" fill="#0f172a" font-size="9.1" font-weight="700">4×4 (P = 32, 2³² CAMPS) {k_lbl}: h_[111] = 0 (solid) &amp; h_[111] ≈ 0.40 (dashed)</text>')

        for yv in (0.0, 0.25, 0.50):
            yy = dy0 + dh - (yv / 0.56) * dh
            svg.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(f'<text x="{dx0 - 26:.1f}" y="{yy + 3:.1f}" fill="#475569" font-size="8.3">{yv:.2f}</text>')

        if rows_32:
            h_avail = sorted({float(r["h"]) for r in rows_32})
            h_lo = h_avail[0]
            h_mid = min(h_avail, key=lambda x: abs(x - 0.40))
            r_lo = sorted([r for r in rows_32 if abs(float(r["h"]) - h_lo) < 1e-6], key=lambda r: float(r["J"]))
            r_md = sorted([r for r in rows_32 if abs(float(r["h"]) - h_mid) < 1e-6], key=lambda r: float(r["J"]))

            def map_d(jv_d: float, yv_d: float) -> tuple[float, float]:
                xx = dx0 + ((jv_d - j_min) / (j_max - j_min)) * dw
                yy = dy0 + dh - (min(0.56, max(0.0, yv_d)) / 0.56) * dh
                return xx, yy

            if sub_i == 0:
                curves_sub = [
                    (r_lo, "m_zigzag_eff", "#059669", "", 2.1),
                    (r_lo, "m_neel_eff", "#2563eb", "", 2.1),
                    (r_lo, "magic_m2_per_spin", "#c026d3", "", 2.1),
                    (r_md, "magic_m2_per_spin", "#c026d3", "4 2", 1.9),
                    (r_md, "m_zigzag_eff", "#059669", "3 2", 1.5),
                    (r_md, "m_neel_eff", "#2563eb", "3 2", 1.5),
                ]
            else:
                curves_sub = [
                    (r_lo, "m_fm_bragg", "#dc2626", "", 2.1),
                    (r_lo, "m_stripy_eff", "#d97706", "", 2.1),
                    (r_lo, "m_neel_eff", "#2563eb", "", 2.0),
                    (r_lo, "magic_m2_per_spin", "#c026d3", "", 2.1),
                    (r_md, "m_stripy_eff", "#d97706", "3 2", 1.6),
                ]
            for r_set, key_d, col_d, dash_d, sw_d in curves_sub:
                pts_d = [map_d(float(r["J"]), float(r[key_d])) for r in r_set]
                if len(pts_d) >= 2:
                    d_attr = f' stroke-dasharray="{dash_d}"' if dash_d else ""
                    svg.append(f'<polyline fill="none" stroke="{col_d}" stroke-width="{sw_d}"{d_attr} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_d) + '"/>')
                if not dash_d:
                    for x, y in pts_d:
                        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="{col_d}"/>')

        for jv_t in (-1.0, -0.5, 0.0, 0.5, 1.0):
            xx = dx0 + ((jv_t - j_min) / (j_max - j_min)) * dw
            svg.append(f'<text x="{xx - 9:.1f}" y="{dy0 + dh + 13:.1f}" fill="#475569" font-size="8.2">{jv_t:+.1f}</text>')

    # Legend at bottom of Panel (d)
    leg_d = [
        ("#059669", "m_Zigzag"),
        ("#2563eb", "m_Néel"),
        ("#d97706", "m_Stripy"),
        ("#dc2626", "m_FM"),
        ("#c026d3", "TV=0 Magic M₂/P (solid h=0, dashed h≈0.4)"),
    ]
    lx_cur = 752.0
    for col_l, txt_l in leg_d:
        svg.append(f'<line x1="{lx_cur:.1f}" y1="846" x2="{lx_cur + 15:.1f}" y2="846" stroke="{col_l}" stroke-width="2.2"/>')
        svg.append(f'<text x="{lx_cur + 19:.1f}" y="849" fill="#1e293b" font-size="8.3" font-weight="600">{txt_l}</text>')
        lx_cur += 19.0 + len(txt_l) * 5.1 + 14.0
    svg.append('<text x="985" y="869" fill="#0f172a" font-size="9.4" font-weight="600">Heisenberg exchange J</text>')
    svg.append('<text x="716" y="742" fill="#0f172a" font-size="9.3" font-weight="600" transform="rotate(-90 716 742)">Bragg Order m &amp; Magic M₂/P</text>')

    svg.append("</svg>")
    svg_xml = "\n".join(svg)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    rsvg = shutil.which("rsvg-convert")
    qlmanage = shutil.which("qlmanage")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = pathlib.Path(tmpdir) / "kitaev_jkh_3d_phase_diagram.svg"
        tmp_svg.write_text(svg_xml, encoding="utf-8")
        if rsvg is not None:
            subprocess.run([rsvg, "-w", "2760", str(tmp_svg), "-o", str(out_png)], check=True)
        elif qlmanage is not None:
            subprocess.run([qlmanage, "-t", "-s", "2760", "-o", tmpdir, str(tmp_svg)], check=True)
            shutil.move(str(tmp_svg) + ".png", str(out_png))
        else:
            raise RuntimeError("Requires `rsvg-convert` or macOS `qlmanage` to rasterize PNG.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke test writing to /tmp")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from saved JSON")
    parser.add_argument("--refresh-klein", action="store_true", help="Recompute Klein duality checks from saved 4x2 torus grid and re-render PNG")
    args = parser.parse_args()

    if args.quick:
        tdir = pathlib.Path(tempfile.gettempdir())
        json_path = tdir / "kitaev_jkh_3d_phase_diagram_quick.json"
        png_path = tdir / "kitaev_jkh_3d_phase_diagram_quick.png"
    else:
        json_path = ROOT / "docs" / "kitaev_jkh_3d_phase_diagram_results.json"
        png_path = ROOT / "docs" / "kitaev_jkh_3d_phase_diagram.png"

    if args.refresh_klein and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        g16 = data["grid_16_4x2"]
        data["klein_duality_checks_4x2"] = _compute_klein_duality_checks_4x2(
            g16["J_values"], g16["K_values"], len(g16["h_values"]), g16["energy_per_spin"]
        )
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"Refreshed {len(data['klein_duality_checks_4x2'])} Klein duality pairs in {json_path} "
            f"(max |dE|={max(c['abs_diff'] for c in data['klein_duality_checks_4x2']):.2e})",
            flush=True,
        )
    elif args.plot_only and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        ckpt = None if args.quick else json_path
        data = run_suite(quick=args.quick, ckpt_path=ckpt)
        data["software_provenance"] = __import__("equipoise").software_provenance()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved {json_path} ({json_path.stat().st_size:,d} bytes)", flush=True)

    render_png(data, png_path)
    print(f"Wrote {png_path} ({png_path.stat().st_size:,d} bytes)", flush=True)


if __name__ == "__main__":
    main()
