# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
ODMR Contrast & Sensitivity Evaluation Under Uncertain Optical-Cycle Parameters (`F20`)
=======================================================================================

Propagates uncertain optical-cycle and spin-relaxation rates (e.g. unknown first-principles `ISC`
rates, radiative decay rates, pure dephasing `\gamma_\phi`, spin-lattice relaxation `1 / T_1`)
through `OpticalCycleModel` (`F14`) and `compute_odmr_sensitivity` (`F16`):

1. **Distribution Propagation via `F9` (`average_callable_over_distributions`)**:
   - Supports Gaussian, Uniform, and Lognormal parameter uncertainty distributions evaluated via
     exact Gauss-Hermite quadrature (`method='gauss_hermite'`) or seeded Monte Carlo with
     Leave-One-Out Jackknife 1-sigma error bars and quantiles (`method='monte_carlo'`).
   - Converges identically to a single `F14` + `F16` evaluation in the zero-width limit.

2. **Parameter Sensitivity & Identifiability Ranking via `F6` (`_finite_difference_jacobian`)**:
   - Computes exact central finite-difference partial derivatives `\partial C / \partial \theta_k`,
     `\partial \eta_B / \partial \theta_k` and dimensionless logarithmic elasticities
     `(\theta_k / C) (\partial C / \partial \theta_k)`, `(\theta_k / \eta_B) (\partial \eta_B / \partial \theta_k)`,
     plus SVD singular-value decomposition of the log-sensitivity Jacobian.

3. **Explicit Epistemic Scope Boundary (§4 `F20`)**:
   - All results carry `scope_boundary="candidate_exclusion_and_sensitivity_analysis_only"` and a
     human-readable statement clarifying that this workflow performs candidate exclusion and
     parameter sensitivity ranking rather than claiming parameter-free *ab initio* contrast prediction.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .fitting import _finite_difference_jacobian
from .open_system import ElectronicManifold, OpticalCycleModel, average_callable_over_distributions
from .pulsed_odmr import compute_odmr_sensitivity
from .resonance import ODMRProbe, ZeroFieldSplittingData


# ============================================================================
# 1. Parameterized Optical-Cycle Modifier & Default Nominal Extraction
# ============================================================================


def extract_nominal_optical_cycle_parameters(
    cycle: OpticalCycleModel,
    *,
    laser_rate_per_us: float = 1.5,
    mw_rabi_MHz: float = 2.0,
    count_rate_cps: float = 1.0e5,
) -> Dict[str, float]:
    """Extracts canonical rate/Hamiltonian parameters from an `OpticalCycleModel` into a flat dict."""
    out: Dict[str, float] = {
        "t1_rate_per_us": float(cycle.relaxation_cfg.get("t1_rate_per_us", 2.0e-4)),
        "dephasing_rate_per_us": float(cycle.relaxation_cfg.get("dephasing_rate_per_us", 1.2)),
        "laser_rate_per_us": float(laser_rate_per_us),
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "count_rate_cps": float(count_rate_cps),
    }
    g_man = cycle.ground_manifold
    if g_man.zfs is not None:
        out["zfs_D_GHz"] = float(g_man.zfs.D_MHz) * 1.0e-3
        out["zfs_E_GHz"] = float(g_man.zfs.E_MHz) * 1.0e-3
    out["g_iso"] = float(np.trace(g_man.g_matrix) / 3.0)

    isc_idx = 0
    for tr in cycle.transitions_cfg:
        kind = str(tr.get("kind", "")).strip().lower()
        if kind == "radiative" and "radiative_rate_per_us" not in out:
            out["radiative_rate_per_us"] = float(tr.get("rate_per_us", 65.0))
        elif kind == "isc" and isinstance(tr.get("rates_by_ms"), Mapping):
            rmap = {float(k): float(v) for k, v in tr["rates_by_ms"].items()}
            src_role = cycle.manifold_by_name[str(tr["from"])].role
            if src_role == "excited" or isc_idx == 0:
                if 0.0 in rmap:
                    out["isc_upper_ms0_per_us"] = rmap[0.0]
                non_zero_keys = [k for k in rmap.keys() if abs(k) > 1.0e-9]
                if non_zero_keys:
                    out["isc_upper_ms1_per_us"] = float(np.mean([rmap[k] for k in non_zero_keys]))
            else:
                if 0.0 in rmap:
                    out["isc_lower_ms0_per_us"] = rmap[0.0]
                non_zero_keys = [k for k in rmap.keys() if abs(k) > 1.0e-9]
                if non_zero_keys:
                    out["isc_lower_ms1_per_us"] = float(np.mean([rmap[k] for k in non_zero_keys]))
            isc_idx += 1
    return out


def apply_optical_cycle_parameter_overrides(
    base_cycle: OpticalCycleModel,
    params: Mapping[str, float],
) -> OpticalCycleModel:
    """
    Constructs a modified `OpticalCycleModel` with updated `ISC` rates, radiative decay rate,
    `t1_rate_per_us`, `dephasing_rate_per_us`, or ground-state `zfs_D_GHz` / `zfs_E_GHz`.
    """
    relax = dict(base_cycle.relaxation_cfg)
    if "t1_rate_per_us" in params:
        relax["t1_rate_per_us"] = max(0.0, float(params["t1_rate_per_us"]))
    if "dephasing_rate_per_us" in params:
        relax["dephasing_rate_per_us"] = max(1.0e-6, float(params["dephasing_rate_per_us"]))

    mans: List[ElectronicManifold] = []
    for m in base_cycle.manifolds:
        if m.role == "ground" and ("zfs_D_GHz" in params or "zfs_E_GHz" in params or "g_iso" in params):
            d_old = (float(m.zfs.D_MHz) * 1.0e-3) if m.zfs is not None else 2.870
            e_old = (float(m.zfs.E_MHz) * 1.0e-3) if m.zfs is not None else 0.0
            d_new = float(params.get("zfs_D_GHz", d_old))
            e_new = float(params.get("zfs_E_GHz", e_old))
            g_mat_new = (
                float(params["g_iso"]) * np.eye(3, dtype=np.float64)
                if "g_iso" in params
                else m.g_matrix
            )
            zfs_new = ZeroFieldSplittingData.from_D_E(
                d_new,
                e_new,
                unit="GHz",
                spin=m.spin,
                source=m.source,
                reference=m.reference,
            )
            mans.append(
                ElectronicManifold(
                    name=m.name,
                    spin=m.spin,
                    zfs=zfs_new,
                    g_tensor=g_mat_new,
                    hyperfine_MHz=m.hyperfine_MHz,
                    energy_offset_K=m.energy_offset_K,
                    role=m.role,
                    mw_drive=m.mw_drive,
                    quantization_axis=m.quantization_axis,
                    source=m.source,
                    reference=m.reference,
                )
            )
        elif m.role == "excited" and "g_iso" in params:
            mans.append(
                ElectronicManifold(
                    name=m.name,
                    spin=m.spin,
                    zfs=m.zfs,
                    g_tensor=float(params["g_iso"]) * np.eye(3, dtype=np.float64),
                    hyperfine_MHz=m.hyperfine_MHz,
                    energy_offset_K=m.energy_offset_K,
                    role=m.role,
                    mw_drive=m.mw_drive,
                    quantization_axis=m.quantization_axis,
                    source=m.source,
                    reference=m.reference,
                )
            )
        else:
            mans.append(m)

    new_trans: List[Dict[str, Any]] = []
    isc_idx = 0
    for tr in base_cycle.transitions_cfg:
        t_copy = copy.deepcopy(dict(tr))
        kind = str(t_copy.get("kind", "")).strip().lower()
        if kind == "radiative" and "radiative_rate_per_us" in params:
            t_copy["rate_per_us"] = max(1.0e-6, float(params["radiative_rate_per_us"]))
        elif kind == "isc" and isinstance(t_copy.get("rates_by_ms"), Mapping):
            rmap = {float(k): float(v) for k, v in t_copy["rates_by_ms"].items()}
            src_role = base_cycle.manifold_by_name[str(t_copy["from"])].role
            if src_role == "excited" or isc_idx == 0:
                if "isc_upper_ms0_per_us" in params and 0.0 in rmap:
                    rmap[0.0] = max(0.0, float(params["isc_upper_ms0_per_us"]))
                if "isc_upper_ms1_per_us" in params:
                    for k in list(rmap.keys()):
                        if abs(k) > 1.0e-9:
                            rmap[k] = max(0.0, float(params["isc_upper_ms1_per_us"]))
            else:
                if "isc_lower_ms0_per_us" in params and 0.0 in rmap:
                    rmap[0.0] = max(0.0, float(params["isc_lower_ms0_per_us"]))
                if "isc_lower_ms1_per_us" in params:
                    for k in list(rmap.keys()):
                        if abs(k) > 1.0e-9:
                            rmap[k] = max(0.0, float(params["isc_lower_ms1_per_us"]))
            t_copy["rates_by_ms"] = rmap
            isc_idx += 1
        new_trans.append(t_copy)

    return OpticalCycleModel(
        manifolds=mans,
        nuclei=base_cycle.nuclei,
        transitions=new_trans,
        relaxation=relax,
        temperature_K=base_cycle.temperature_K,
        rate_unit=base_cycle.rate_unit,
        max_liouvillian_dim=base_cycle.max_liouvillian_dim,
        sources=base_cycle.sources,
    )


# ============================================================================
# 2. Single-Point Evaluation & Uncertainty / Sensitivity Driver (`F20`)
# ============================================================================


def _evaluate_single_odmr_point(
    base_cycle: OpticalCycleModel,
    params: Mapping[str, float],
    *,
    freqs_MHz: np.ndarray,
    b_ext_T: Sequence[float],
    sensitivity_profile: str,
    cycle_builder: Callable[[Mapping[str, float]], OpticalCycleModel] | None = None,
) -> Dict[str, float | np.ndarray]:
    if cycle_builder is not None:
        cyc = cycle_builder(params)
    else:
        # Only values that differ from the cycle's own ones are written into it: the flat parameters are averages over
        # channels and |m_s| and defaults for missing keys, so writing all of them back changes a cycle that is no preset
        own = extract_nominal_optical_cycle_parameters(base_cycle)
        changed = {k: v for k, v in params.items() if k not in own or float(v) != own[k]}
        cyc = apply_optical_cycle_parameter_overrides(base_cycle, changed)
    probe = ODMRProbe.from_optical_cycle(cyc)
    las = float(params.get("laser_rate_per_us", 1.5))
    rabi = float(params.get("mw_rabi_MHz", 2.0))
    cps = float(params.get("count_rate_cps", 1.0e5))

    cw = probe.cw_spectrum(freqs_MHz, b_ext_T=b_ext_T, laser_rate_per_us=las, mw_rabi_MHz=rabi)
    c_curve = np.asarray(cw["contrast"], dtype=np.float64)
    c_peak = float(np.max(np.abs(c_curve)))
    fwhm = cw.get("fwhm_MHz")
    if fwhm is None or not np.isfinite(float(fwhm)) or float(fwhm) <= 0.0:
        # Fallback Lorentzian linewidth estimate from pure dephasing + power broadening
        g_phi = float(cyc.relaxation_cfg.get("dephasing_rate_per_us", 1.2))
        fwhm_val = max(0.2, g_phi / (2.0 * math.pi) + 2.0 * rabi)
    else:
        fwhm_val = float(fwhm)

    g_iso = float(np.mean(np.diag(probe.system.g_tensor)))
    c_safe = max(1.0e-12, c_peak)
    sens = compute_odmr_sensitivity(
        linewidth_MHz=fwhm_val,
        contrast=c_safe,
        count_rate_cps=cps,
        g_eff=g_iso,
        profile=sensitivity_profile,
    )
    labels = [str(x) for x in cw["ground_ms_labels"]]
    pops = np.asarray(cw["ground_ms_populations"], dtype=np.float64)
    is_0 = [abs(float(x.split("=")[-1])) < 1.0e-9 for x in labels]
    pol_0 = float(pops[is_0][0]) if any(is_0) else float("nan")  # half-integer spin: no m_s = 0
    return {
        "peak_contrast": c_peak,
        "fwhm_MHz": fwhm_val,
        "eta_B_T_per_sqrtHz": float(sens["eta_T_per_sqrt_Hz"]),
        "eta_B_nT_per_sqrtHz": float(sens["eta_nT_per_sqrt_Hz"]),
        "ms0_population": pol_0,
        "contrast_spectrum": c_curve,
    }


def evaluate_odmr_parameter_uncertainty(
    cycle_or_preset: OpticalCycleModel | str = "nv_minus",
    distributions: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    base_params: Mapping[str, float] | None = None,
    freqs_MHz: Sequence[float] | None = None,
    b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
    laser_rate_per_us: float = 1.5,
    mw_rabi_MHz: float = 2.0,
    count_rate_cps: float = 1.0e5,
    sensitivity_profile: str = "cw_lorentzian",
    method: str = "monte_carlo",
    n_samples: int = 64,
    n_quadrature: int = 5,
    seed: int = 2026,
    min_viable_contrast: float = 0.005,
    sensitivity_parameters: Sequence[str] | None = None,
    finite_diff_rel_step: float = 1.0e-4,
    cycle_builder: Callable[[Mapping[str, float]], OpticalCycleModel] | None = None,
) -> Dict[str, Any]:
    """
    Evaluates CW ODMR contrast `C`, linewidth `Delta_nu`, and shot-noise magnetic-field sensitivity
    `eta_B` across uncertain parameter distributions (via `F9`'s `average_callable_over_distributions`)
    and computes `F6` finite-difference Jacobian parameter sensitivities and rankings (`F20`).
    """
    if isinstance(cycle_or_preset, OpticalCycleModel):
        base_cycle = cycle_or_preset
    else:
        key = str(cycle_or_preset).strip().lower().replace("-", "_")
        if key in ("nv_minus", "diamond_nv_minus", "nv"):
            base_cycle = OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
        elif key in ("hbn_vb_minus", "vb_minus", "hbn"):
            base_cycle = OpticalCycleModel.hbn_vb_minus_preset(n_host_14N=0)
        else:
            raise KeyError(f"Unknown OpticalCycleModel preset {cycle_or_preset!r}; expected 'nv_minus' or 'hbn_vb_minus'.")

    nom_params = extract_nominal_optical_cycle_parameters(
        base_cycle,
        laser_rate_per_us=laser_rate_per_us,
        mw_rabi_MHz=mw_rabi_MHz,
        count_rate_cps=count_rate_cps,
    )
    if base_params:
        for k, v in base_params.items():
            nom_params[str(k)] = float(v)

    dists = dict(distributions or {})
    # Align nominal values to distribution means/midpoints where not explicitly overridden in base_params
    for p_nm, d_cfg in dists.items():
        if base_params and p_nm in base_params:
            continue
        kind = str(d_cfg.get("kind", d_cfg.get("dist", "gaussian"))).strip().lower()
        if kind in ("gaussian", "normal", "lognormal") and "mean" in d_cfg:
            nom_params[p_nm] = float(d_cfg["mean"])
        elif kind == "uniform" and "min" in d_cfg and "max" in d_cfg:
            nom_params[p_nm] = 0.5 * (float(d_cfg["min"]) + float(d_cfg["max"]))

    if freqs_MHz is None:
        d_ghz = float(nom_params.get("zfs_D_GHz", 2.870))
        c_mhz = abs(d_ghz) * 1.0e3
        # the window must hold the lines at b_ext_T, with the same step
        g_man = base_cycle.ground_manifold
        e_g = np.linalg.eigvalsh(base_cycle._manifold_spin_nuclear_hamiltonian_MHz(g_man, np.asarray(b_ext_T, dtype=np.float64)))
        e_0 = np.linalg.eigvalsh(base_cycle._manifold_spin_nuclear_hamiltonian_MHz(g_man, np.zeros(3)))
        reach = 65.0 + float(np.max(np.abs(e_g - e_0))) + float(np.max(np.abs(e_g[::-1] - e_0[::-1])))
        n_side = int(math.ceil(reach / 1.625))
        f_grid = c_mhz + 1.625 * np.arange(-n_side, n_side + 1, dtype=np.float64)
    else:
        f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)

    def _eval_point(prm: Mapping[str, float]) -> Dict[str, float | np.ndarray]:
        return _evaluate_single_odmr_point(
            base_cycle,
            prm,
            freqs_MHz=f_grid,
            b_ext_T=b_ext_T,
            sensitivity_profile=sensitivity_profile,
            cycle_builder=cycle_builder,
        )

    # Nominal single-point evaluation (direct F14 + F16 baseline)
    nominal_ev = _eval_point(nom_params)

    # Propagate parameter distributions via F9 engine
    dist_res = average_callable_over_distributions(
        _eval_point,
        nom_params,
        dists,
        method=method,
        n_quadrature=n_quadrature,
        n_samples=n_samples,
        seed=seed,
    )

    # ---- F6 Finite-Difference Jacobian Sensitivity Analysis ----
    if sensitivity_parameters is not None:
        sens_names = [str(p) for p in sensitivity_parameters]
    elif dists:
        sens_names = list(dists.keys())
    else:
        sens_names = [
            k
            for k in (
                "isc_upper_ms1_per_us",
                "isc_upper_ms0_per_us",
                "isc_lower_ms0_per_us",
                "isc_lower_ms1_per_us",
                "radiative_rate_per_us",
                "dephasing_rate_per_us",
                "t1_rate_per_us",
            )
            if k in nom_params
        ]

    x0_vec = np.array([float(nom_params[k]) for k in sens_names], dtype=np.float64)
    y0_vec = np.array(
        [
            float(nominal_ev["peak_contrast"]),
            float(nominal_ev["eta_B_T_per_sqrtHz"]),
            float(nominal_ev["fwhm_MHz"]),
        ],
        dtype=np.float64,
    )

    def _vec_obs(x_arr: np.ndarray) -> np.ndarray:
        p_try = dict(nom_params)
        for idx_p, nm in enumerate(sens_names):
            p_try[nm] = float(x_arr[idx_p])
        ev_try = _eval_point(p_try)
        return np.array(
            [
                float(ev_try["peak_contrast"]),
                float(ev_try["eta_B_T_per_sqrtHz"]),
                float(ev_try["fwhm_MHz"]),
            ],
            dtype=np.float64,
        )

    lower_b = np.zeros_like(x0_vec)
    upper_b = np.full_like(x0_vec, 1.0e12)
    # Reuse F6's centered finite-difference Jacobian!
    jac_raw = _finite_difference_jacobian(
        _vec_obs,
        x0_vec,
        y0_vec,
        lower_b,
        upper_b,
        centered=True,
        rel_step=float(finite_diff_rel_step),
    )  # shape (3, n_params): row 0 = dC/dp, row 1 = d(eta_B)/dp, row 2 = d(FWHM)/dp

    c0 = max(1.0e-30, float(y0_vec[0]))
    eta0 = max(1.0e-30, float(y0_vec[1]))
    fwhm0 = max(1.0e-30, float(y0_vec[2]))

    param_sensitivities: Dict[str, Dict[str, float]] = {}
    for idx_p, nm in enumerate(sens_names):
        p_val = float(x0_vec[idx_p])
        dc_dp = float(jac_raw[0, idx_p])
        deta_dp = float(jac_raw[1, idx_p])
        dfwhm_dp = float(jac_raw[2, idx_p])
        param_sensitivities[nm] = {
            "nominal_value": p_val,
            "d_contrast_d_param": dc_dp,
            "d_eta_B_T_d_param": deta_dp,
            "d_fwhm_MHz_d_param": dfwhm_dp,
            "contrast_log_elasticity": (p_val / c0) * dc_dp,
            "eta_B_log_elasticity": (p_val / eta0) * deta_dp,
            "fwhm_log_elasticity": (p_val / fwhm0) * dfwhm_dp,
        }

    ranked_by_contrast = sorted(
        sens_names,
        key=lambda k: -abs(param_sensitivities[k]["contrast_log_elasticity"]),
    )
    ranked_by_eta_B = sorted(
        sens_names,
        key=lambda k: -abs(param_sensitivities[k]["eta_B_log_elasticity"]),
    )

    # Dimensionless log-Jacobian SVD for F6 identifiability summary
    j_log = jac_raw * (x0_vec[None, :] / np.array([[c0], [eta0], [fwhm0]], dtype=np.float64))
    _, s_vals, vt_mat = np.linalg.svd(j_log, full_matrices=False)

    c_samples = np.asarray(dist_res["samples"]["peak_contrast"], dtype=np.float64).reshape(-1)
    w_raw = dist_res.get("sample_weights")
    if w_raw is not None:
        w_samples = np.asarray(w_raw, dtype=np.float64).reshape(-1)
        w_sum = float(np.sum(w_samples))
        w_samples = w_samples / w_sum if w_sum > 0.0 else np.full(c_samples.size, 1.0 / max(1, c_samples.size), dtype=np.float64)
    else:
        w_samples = np.full(c_samples.size, 1.0 / max(1, c_samples.size), dtype=np.float64)
    prob_viable = float(np.sum(w_samples * (c_samples >= float(min_viable_contrast))))
    candidate_excluded = bool(float(np.max(c_samples)) < float(min_viable_contrast))

    return {
        "freqs_MHz": f_grid,
        "nominal_parameters": nom_params,
        "nominal_evaluation": {
            "peak_contrast": float(nominal_ev["peak_contrast"]),
            "fwhm_MHz": float(nominal_ev["fwhm_MHz"]),
            "eta_B_T_per_sqrtHz": float(nominal_ev["eta_B_T_per_sqrtHz"]),
            "eta_B_nT_per_sqrtHz": float(nominal_ev["eta_B_nT_per_sqrtHz"]),
            "contrast_spectrum": nominal_ev["contrast_spectrum"],
        },
        "distribution_summary": {
            "method": dist_res["method"],
            "n_evaluations": dist_res["n_evaluations"],
            "peak_contrast_mean": float(dist_res["means"]["peak_contrast"]),
            "peak_contrast_std": float(dist_res["stds"]["peak_contrast"]),
            "peak_contrast_jackknife_se": float(dist_res["jackknife_se"]["peak_contrast"]),
            "eta_B_T_per_sqrtHz_mean": float(dist_res["means"]["eta_B_T_per_sqrtHz"]),
            "eta_B_T_per_sqrtHz_std": float(dist_res["stds"]["eta_B_T_per_sqrtHz"]),
            "eta_B_T_per_sqrtHz_jackknife_se": float(dist_res["jackknife_se"]["eta_B_T_per_sqrtHz"]),
            "eta_B_nT_per_sqrtHz_mean": float(dist_res["means"]["eta_B_nT_per_sqrtHz"]),
            "fwhm_MHz_mean": float(dist_res["means"]["fwhm_MHz"]),
            "quantiles": dist_res["quantiles"],
            "contrast_spectrum_mean": dist_res["means"]["contrast_spectrum"],
            "prob_contrast_above_threshold": prob_viable,
            "min_viable_contrast_threshold": float(min_viable_contrast),
        },
        "sensitivity_analysis": {
            "parameters": param_sensitivities,
            "ranked_by_contrast_elasticity": ranked_by_contrast,
            "ranked_by_eta_B_elasticity": ranked_by_eta_B,
            "log_jacobian_singular_values": [float(s) for s in s_vals],
            "principal_parameter_direction": {
                sens_names[i]: float(vt_mat[0, i]) for i in range(len(sens_names))
            }
            if vt_mat.size > 0
            else {},
        },
        "candidate_excluded_under_range": candidate_excluded,
        "scope_boundary": "candidate_exclusion_and_sensitivity_analysis_only",
        "scope_statement_ja": (
            "候補の除外と感度の提示までを対象とし、未知の ISC レート等に対する第一原理の絶対コントラスト予測は主張しない。"
        ),
    }
