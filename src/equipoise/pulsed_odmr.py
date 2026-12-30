# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Declarative Pulse-Sequence Layer & ODMR Magnetometry Sensitivity (`F16`) (`equipoise.pulsed_odmr`)
==================================================================================================

Builds a purely declarative pulse-protocol execution and magnetometry sensitivity layer directly
on top of `OpticalCycleModel.propagate_pulse_sequence` (`F14`, piecewise-constant cached Liouvillian
propagators `exp(\mathcal{L} \Delta t)` with zero ODE time-stepping and zero protocol-specific
solver code):

1. **Declarative Sequence Grammar (`compile_pulse_elements`, `run_pulsed_protocol`)**:
   - Elements:
     - `{"kind": "laser", "duration_us": ..., "laser_rate_per_us": ...}` (or `"init"`),
     - `{"kind": "mw", "duration_us": ..., "rabi_MHz": ..., "freq_MHz": ..., "axis": "X"|"Y"|"-X"|"-Y", "phase_rad": ...}`,
     - `{"kind": "wait", "duration_us": ..., "freq_MHz": ...}` (shares the LO rotating frame),
     - `{"kind": "readout", "duration_us": ..., "laser_rate_per_us": ..., "tag": "signal"|"reference"}`,
     - `{"kind": "repeat", "count": ..., "elements": [...]}` (composable blocks for CPMG / XY4 / XY8).
   - Any numeric field (`duration_us`, `rabi_MHz`, `freq_MHz`, `phase_rad`, `phase_deg`, `count`)
     may be an algebraic expression in the swept variable and protocol `defaults` (evaluated safely
     via `_eval_expr`).

2. **Declarative Protocol Builders (Data-Only Specifications)**:
   - `build_rabi_protocol`, `build_ramsey_protocol`, `build_hahn_echo_protocol`,
     `build_dynamical_decoupling_protocol` (`CPMG`, `XY4`, `XY8`),
     `build_t1_relaxometry_protocol`, `build_pulsed_odmr_protocol` (zero-field, high-field, and
     GSLAC / ESLAC level-anticrossing regimes).

3. **Shot-Noise-Limited Magnetometry Sensitivity (`compute_odmr_sensitivity`, `compare_odmr_protocols`)**:
   - Evaluates `\eta_B = \mathcal{P}_F \frac{h}{g_{\mathrm{eff}} \mu_B} \frac{\Delta \nu}{C \sqrt{R}}`
     [in `T / \sqrt{\mathrm{Hz}}` and `nT / \sqrt{\mathrm{Hz}}`] with explicit lineshape/protocol
     prefactor convention tags (§3.2).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .open_system import (
    ElectronicManifold,
    OpticalCycleModel,
    _estimate_peak_fwhm_MHz,
    _eval_expr,
)
from .resonance import ODMRProbe, ParameterProvenance, ZeroFieldSplittingData
from .units import MUB_GHZ_PER_T


_AXIS_TO_PHASE_RAD: Dict[str, float] = {
    "x": 0.0,
    "+x": 0.0,
    "y": 0.5 * math.pi,
    "+y": 0.5 * math.pi,
    "-x": math.pi,
    "-y": -0.5 * math.pi,
}

_SENSITIVITY_PREFACTORS: Dict[str, Tuple[float, str]] = {
    "cw_lorentzian": (
        4.0 / (3.0 * math.sqrt(3.0)),
        "P_F = 4 / (3 sqrt(3)) ~ 0.769800 (maximum-slope operating point of Lorentzian CW ODMR dip)",
    ),
    "cw_gaussian": (
        math.sqrt(math.e / (8.0 * math.log(2.0))),
        "P_F = sqrt(e / (8 ln 2)) ~ 0.700141 (maximum-slope operating point of Gaussian CW ODMR dip)",
    ),
    "pulsed_lorentzian": (
        4.0 / (3.0 * math.sqrt(3.0)),
        "P_F = 4 / (3 sqrt(3)) ~ 0.769800 applied to pi-pulse Fourier-limited pulsed ODMR linewidth",
    ),
    "ramsey": (
        math.e,
        "P_F = e: DC Ramsey at tau = T_2^* (fringe decay 1/e), C = peak-to-peak contrast, Delta_nu = 1 / (pi T_2^*)",
    ),
    "hahn_ac": (
        0.5 * math.pi * math.e,
        "Sinusoidal AC Hahn-echo / dynamical-decoupling sensitivity prefactor P_F = (pi / 2) e at tau = T_2 with Delta_nu = 1 / (pi T_2)",
    ),
    "unnormalized": (
        1.0,
        "P_F = 1.0 (bare figure-of-merit prefactor h / (g_eff mu_B) * Delta_nu / (C sqrt(R)))",
    ),
}


def _resolve_optical_cycle(target: OpticalCycleModel | ODMRProbe) -> OpticalCycleModel:
    if isinstance(target, OpticalCycleModel):
        return target
    if isinstance(target, ODMRProbe):
        if target.optical_cycle is None:
            target.optical_cycle = OpticalCycleModel.from_odmr_probe_ground_system(target)
        return target.optical_cycle
    raise TypeError(f"Expected OpticalCycleModel or ODMRProbe, got {type(target).__name__}.")


def _resolve_phase_rad(elem: Mapping[str, Any], ctx: Mapping[str, float]) -> float:
    if "phase_rad" in elem and elem["phase_rad"] is not None:
        return float(_eval_expr(elem["phase_rad"], ctx))
    if "phase_deg" in elem and elem["phase_deg"] is not None:
        return math.radians(float(_eval_expr(elem["phase_deg"], ctx)))
    if "axis" in elem and elem["axis"] is not None:
        ax_key = str(elem["axis"]).strip().lower()
        if ax_key not in _AXIS_TO_PHASE_RAD:
            raise ValueError(f"Unknown MW pulse axis {elem['axis']!r}; expected 'X', 'Y', '-X', or '-Y'.")
        return _AXIS_TO_PHASE_RAD[ax_key]
    return 0.0


def compile_pulse_elements(
    elements: Sequence[Mapping[str, Any]],
    context: Mapping[str, float],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, str]]]:
    """
    Compiles a declarative list of pulse elements (`laser`/`init`, `mw`, `wait`, `readout`,
    `repeat`) under parameter dictionary `context` into flat `OpticalCycleModel.propagate_pulse_sequence`
    segments plus `[(segment_index, readout_tag), ...]`.
    """
    segments: List[Dict[str, Any]] = []
    readout_tags: List[Tuple[int, str]] = []
    default_lo_freq = float(context.get("mw_freq_MHz", 0.0))
    default_rabi = float(context.get("mw_rabi_MHz", 0.0))
    default_laser = float(context.get("laser_rate_per_us", 1.0))

    def _expand(seq: Sequence[Mapping[str, Any]]) -> None:
        for raw_el in seq:
            kind = str(raw_el.get("kind", raw_el.get("type", "wait"))).strip().lower()
            if kind == "repeat":
                n_rep = int(round(float(_eval_expr(raw_el.get("count", 1), context))))
                if n_rep < 0:
                    raise ValueError(f"Repeat count must be non-negative, got {n_rep}.")
                sub_els = raw_el.get("elements", [])
                for _ in range(n_rep):
                    _expand(sub_els)
                continue

            dur = float(_eval_expr(raw_el.get("duration_us", 0.0), context))
            if dur < -1.0e-15:
                raise ValueError(f"Negative pulse duration_us={dur} in element {raw_el!r}.")
            dur = max(0.0, dur)

            if kind in ("laser", "init", "polarize"):
                las = float(_eval_expr(raw_el.get("laser_rate_per_us", default_laser), context))
                fq = float(_eval_expr(raw_el.get("freq_MHz", default_lo_freq), context))
                segments.append(
                    {
                        "duration_us": dur,
                        "laser_rate_per_us": las,
                        "mw_rabi_MHz": 0.0,
                        "mw_freq_MHz": fq,
                        "mw_phase_rad": 0.0,
                        "readout": False,
                    }
                )
            elif kind in ("mw", "pulse", "rf"):
                rabi = float(_eval_expr(raw_el.get("rabi_MHz", raw_el.get("mw_rabi_MHz", default_rabi)), context))
                fq = float(_eval_expr(raw_el.get("freq_MHz", raw_el.get("mw_freq_MHz", default_lo_freq)), context))
                ph = _resolve_phase_rad(raw_el, context)
                las = float(_eval_expr(raw_el.get("laser_rate_per_us", 0.0), context))
                segments.append(
                    {
                        "duration_us": dur,
                        "laser_rate_per_us": las,
                        "mw_rabi_MHz": rabi,
                        "mw_freq_MHz": fq,
                        "mw_phase_rad": ph,
                        "readout": False,
                    }
                )
            elif kind in ("wait", "free", "delay", "dark"):
                fq = float(_eval_expr(raw_el.get("freq_MHz", raw_el.get("mw_freq_MHz", default_lo_freq)), context))
                segments.append(
                    {
                        "duration_us": dur,
                        "laser_rate_per_us": 0.0,
                        "mw_rabi_MHz": 0.0,
                        "mw_freq_MHz": fq,
                        "mw_phase_rad": 0.0,
                        "readout": False,
                    }
                )
            elif kind == "readout":
                las = float(_eval_expr(raw_el.get("laser_rate_per_us", default_laser), context))
                fq = float(_eval_expr(raw_el.get("freq_MHz", default_lo_freq), context))
                seg_idx = len(segments)
                tag = str(raw_el.get("tag", "signal"))
                seg_dict: Dict[str, Any] = {
                    "duration_us": dur,
                    "laser_rate_per_us": las,
                    "mw_rabi_MHz": 0.0,
                    "mw_freq_MHz": fq,
                    "mw_phase_rad": 0.0,
                    "readout": True,
                }
                if "readout_substeps" in raw_el and raw_el["readout_substeps"] is not None:
                    seg_dict["readout_substeps"] = int(raw_el["readout_substeps"])
                segments.append(seg_dict)
                readout_tags.append((seg_idx, tag))
            else:
                raise ValueError(
                    f"Unsupported pulse sequence element kind {kind!r}; expected 'laser', 'mw', 'wait', 'readout', or 'repeat'."
                )

    _expand(elements)
    return segments, readout_tags


def build_isolated_spin_cycle(
    spin: float = 0.5,
    *,
    larmor_MHz: float = 2000.0,
    g_factor: float = 2.0,
    zfs_D_MHz: float = 0.0,
    zfs_E_MHz: float = 0.0,
    t1_us: float | None = None,
    t2_us: float | None = None,
    temperature_K: float = 300.0,
) -> Tuple[OpticalCycleModel, Tuple[float, float, float]]:
    """
    Constructs a minimal single-manifold `OpticalCycleModel` for an isolated spin `S` with static
    splitting `larmor_MHz` (via `B_z = larmor_MHz / (g_factor * mu_B/h)`) and exact `T_1`, `T_2`
    Lindblad relaxation (`gamma_phi = 2 * (1/T_2 - 1/(2 T_1))` for `S <= 1`), returning
    `(cycle, b_ext_T)`.

    Note:
    - For `S >= 1`, `t1_us` sets the `m_s = 0` population relaxation time `1 / t1_rate_per_us`
      rather than the `<S_z>` dipole relaxation time.
    - For `S >= 3/2`, a single scalar `t1_rate_per_us` plus `dephasing_rate_per_us` yields
      transition-dependent coherence decay rates across different `(m, m-1)` pairs; passing
      `t2_us` with `spin > 1` raises `ValueError` rather than silently producing mismatched `T_2`.
    """
    gamma_e_mhz_per_t = float(g_factor) * MUB_GHZ_PER_T * 1.0e3
    bz_t = float(larmor_MHz) / gamma_e_mhz_per_t if abs(larmor_MHz) > 0.0 else 0.0

    t1_rate = (1.0 / float(t1_us)) if (t1_us is not None and float(t1_us) > 0.0) else 0.0
    if t2_us is not None and float(t2_us) > 0.0:
        if float(spin) > 1.0 + 1.0e-9:
            raise ValueError(
                f"build_isolated_spin_cycle does not support a single scalar t2_us for spin={spin} > 1 "
                "because Lindblad T1 + Sz dephasing produces different T2 values for different (m, m-1) "
                "coherences; pass t2_us=None or configure explicit relaxation rates on OpticalCycleModel."
            )
        if t1_rate > 0.0 and float(t2_us) > 2.0 * float(t1_us) * (1.0 + 1.0e-12):
            raise ValueError(
                f"Unphysical relaxation times: t2_us={t2_us} exceeds the Lindblad bound 2 * t1_us={2.0 * float(t1_us)}."
            )
        # Total transverse decay rate Gamma_2 = 1 / T_2 = gamma_1 / 2 + gamma_phi / 2 => gamma_phi = 2/T_2 - gamma_1
        deph_rate = max(0.0, 2.0 / float(t2_us) - t1_rate)
    else:
        deph_rate = 0.0

    zfs = ZeroFieldSplittingData.from_D_E(
        zfs_D_MHz,
        zfs_E_MHz,
        unit="MHz",
        spin=spin,
        source="assumed",
        reference="Isolated spin benchmark model (F16)",
    )
    man = ElectronicManifold(
        name="ground",
        spin=spin,
        role="ground",
        zfs=zfs,
        g_tensor=g_factor,
        mw_drive=True,
    )
    cycle = OpticalCycleModel(
        manifolds=[man],
        transitions=[],
        relaxation={
            "t1_rate_per_us": t1_rate,
            "nuclear_t1_rate_per_us": 0.0,
            "dephasing_rate_per_us": deph_rate,
        },
        temperature_K=temperature_K,
        sources={
            "isolated_spin": ParameterProvenance(
                source="assumed",
                convention="Single-manifold GKSL isolated spin: 1/T_2 = gamma_phi/2 + gamma_1/2",
                reference="Equipoise F16 analytical pulse benchmark",
            )
        },
    )
    return cycle, (0.0, 0.0, bz_t)


def run_pulsed_protocol(
    target: OpticalCycleModel | ODMRProbe,
    protocol_spec: Mapping[str, Any],
    *,
    b_ext_T: Sequence[float] | None = None,
    coil_direction: Sequence[float] | None = None,
    initial_rho: np.ndarray | None = None,
    adiabatic_elimination: bool | None = None,
    temperature_K: float | None = None,
    state_observables: Mapping[str, np.ndarray | Callable[[np.ndarray], float]] | None = None,
) -> Dict[str, Any]:
    """
    Executes any declarative pulse-sequence specification (`protocol_spec`) across its swept
    coordinate via `OpticalCycleModel.propagate_pulse_sequence` (`F14`), returning optical
    readout photon counts, reference-normalized contrast (whenever both `'signal'` and `'reference'`
    readout windows are declared), ground spin populations, and any custom `state_observables`.
    """
    cycle = _resolve_optical_cycle(target)
    proto_name = str(protocol_spec.get("protocol", protocol_spec.get("name", "custom_pulsed_protocol")))
    defaults_raw = dict(protocol_spec.get("defaults", {}) or {})
    for k_top in ("mw_freq_MHz", "mw_rabi_MHz", "laser_rate_per_us", "pi_half_us", "pi_us"):
        if k_top in protocol_spec and k_top not in defaults_raw and protocol_spec[k_top] is not None:
            defaults_raw[k_top] = float(protocol_spec[k_top])

    be = tuple(
        float(x)
        for x in (
            b_ext_T
            if b_ext_T is not None
            else protocol_spec.get("b_ext_T", (0.0, 0.0, 0.0))
        )
    )
    coil = tuple(
        float(x)
        for x in (
            coil_direction
            if coil_direction is not None
            else protocol_spec.get("coil_direction", (1.0, 0.0, 0.0))
        )
    )
    ae = bool(
        adiabatic_elimination
        if adiabatic_elimination is not None
        else protocol_spec.get("adiabatic_elimination", False)
    )
    init_rho = initial_rho if initial_rho is not None else protocol_spec.get("initial_rho")
    init_las = float(protocol_spec.get("init_laser_rate_per_us", defaults_raw.get("laser_rate_per_us", 1.0)))

    sweep_cfg = protocol_spec.get("sweep")
    if sweep_cfg is not None:
        sweep_param = str(sweep_cfg["parameter"])
        sweep_vals = np.asarray(sweep_cfg["values"], dtype=np.float64).reshape(-1)
        sweep_unit = str(sweep_cfg.get("unit", ""))
    else:
        sweep_param = "point"
        sweep_vals = np.array([0.0], dtype=np.float64)
        sweep_unit = ""

    seq_elements = protocol_spec.get("sequence")
    if not isinstance(seq_elements, Sequence) or len(seq_elements) == 0:
        raise ValueError("protocol_spec['sequence'] must be a non-empty list of pulse elements.")

    # Pre-solve initial_rho once if None so we don't repeat steady-state solve at every sweep point!
    if init_rho is None:
        st0 = cycle.solve_cw_steady_state(
            b_ext_T=be,
            laser_rate_per_us=init_las,
            mw_rabi_MHz=0.0,
            coil_direction=coil,
            adiabatic_elimination=ae,
            temperature_K=temperature_K,
        )
        rho0_cached = st0["rho"]
    else:
        rho0_cached = np.asarray(init_rho, dtype=np.complex128)

    g_man = cycle.ground_manifold
    ig = cycle.manifold_index[g_man.name]
    g_e0, g_e1 = cycle.elec_slices[ig]
    g_s0, g_s1 = (0, g_man.dim_spin * cycle.dim_nuc) if ae else (g_e0 * cycle.dim_nuc, g_e1 * cycle.dim_nuc)

    # Precompute ground-manifold eigensystem & drive matrix elements for exact auto pi-pulse calibration (V16-238)
    _auto_tf_enabled = bool(defaults_raw.get("_auto_transition_factor")) and ("mw_rabi_MHz" in defaults_raw)
    _h_g_evals: np.ndarray | None = None
    _o_eig_abs: np.ndarray | None = None
    _rho0_eig_pops: np.ndarray | None = None
    _n_hat_coil = np.asarray(coil, dtype=np.float64).reshape(3)
    _n_norm = float(np.linalg.norm(_n_hat_coil))
    _n_hat_coil = (_n_hat_coil / _n_norm) if _n_norm > 1.0e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if _auto_tf_enabled and g_man.dim_spin > 1:
        _h_g = cycle._manifold_spin_nuclear_hamiltonian_MHz(g_man, be)
        _h_g_evals, _h_g_evecs = np.linalg.eigh(_h_g)
        _op_drive = 2.0 * cycle._manifold_drive_operator(g_man, _n_hat_coil)
        _o_eig_abs = np.abs(_h_g_evecs.conj().T @ _op_drive @ _h_g_evecs)
        _rho0_g = rho0_cached[g_s0:g_s1, g_s0:g_s1]
        _rho0_eig_pops = np.real(np.diag(_h_g_evecs.conj().T @ _rho0_g @ _h_g_evecs))

    def _transition_rabi_factor_for_freq(f_mhz: float, rabi_mhz: float) -> float:
        if _h_g_evals is None or _o_eig_abs is None:
            return 1.0
        d_g = _h_g_evals.size
        f_abs = abs(float(f_mhz))
        cands: List[Tuple[float, int, int, float]] = []
        for a in range(d_g):
            for b in range(a + 1, d_g):
                val = float(_o_eig_abs[a, b])
                if val > 1.0e-6:
                    df = float(_h_g_evals[b] - _h_g_evals[a])
                    cands.append((abs(df - f_abs), a, b, val))
        if not cands:
            return 1.0
        # A forbidden line (nuclear flip, mixed ladder) must not set the pulse length of an allowed one next to it
        strongest = max(c[3] for c in cands if c[0] <= min(x[0] for x in cands) + max(1.0e-3, 4.0 * abs(float(rabi_mhz))))
        cands = [c for c in cands if c[3] >= 0.05 * strongest]
        min_det = min(c[0] for c in cands)
        tol = max(1.0e-3, 0.25 * abs(float(rabi_mhz)))
        res = [c for c in cands if c[0] <= min_det + tol]
        # Check for equally-spaced multi-step SU(2) ladder (a < b < c both resonant, e.g. S=1, D=0 Zeeman)
        res_pairs = {(a, b) for _, a, b, _ in res}
        has_ladder = any((b, c) in res_pairs for a, b in res_pairs for c in range(b + 1, d_g))
        if has_ladder:
            v_vec = 0.5 * (_n_hat_coil @ g_man.g_matrix)
            v_norm2 = float(np.dot(v_vec, v_vec))
            b_vec_arr = np.asarray(be, dtype=np.float64).reshape(3)
            b_eff = b_vec_arr @ g_man.g_matrix
            b_norm = float(np.linalg.norm(b_eff))
            if b_norm > 1.0e-12:
                b_hat = b_eff / b_norm
                return math.sqrt(max(1.0e-12, v_norm2 - float(np.dot(v_vec, b_hat)) ** 2))
            return math.sqrt(max(1.0e-12, v_norm2))
        # Otherwise single transition or degenerate V/Lambda doublet: RSS of couplings at the active node
        nodes = sorted({u for _, a, b, _ in res for u in (a, b)})
        best_tf = 1.0
        best_score = -1.0
        for u in nodes:
            edges_u = [(a, b, val) for _, a, b, val in res if a == u or b == u]
            rss_u = math.sqrt(sum(val * val for _, _, val in edges_u))
            if _rho0_eig_pops is not None:
                p_u = float(_rho0_eig_pops[u])
                p_nbr = float(np.mean([float(_rho0_eig_pops[b if a == u else a]) for a, b, _ in edges_u]))
                score = (abs(p_u - p_nbr) + 1.0e-6 * p_u) * rss_u * rss_u  # population moved per unit time
            else:
                score = rss_u
            if score > best_score:
                best_score = score
                best_tf = rss_u
        return max(1.0e-6, best_tf)

    actual_pi_us: float | None = float(defaults_raw["pi_us"]) if isinstance(defaults_raw.get("pi_us"), (int, float, np.floating, np.integer)) else None
    actual_pi_half_us: float | None = float(defaults_raw["pi_half_us"]) if isinstance(defaults_raw.get("pi_half_us"), (int, float, np.floating, np.integer)) else None

    n_pts = sweep_vals.size
    sig_photons = np.zeros(n_pts, dtype=np.float64)
    ref_photons = np.zeros(n_pts, dtype=np.float64)
    has_ref_window = False
    ground_diag_pops = np.zeros((n_pts, g_man.dim_spin), dtype=np.float64)
    obs_series: Dict[str, np.ndarray] = {
        str(k): np.zeros(n_pts, dtype=np.float64) for k in (state_observables or {}).keys()
    }
    final_rhos: List[np.ndarray] = []

    # One pulse length for the whole frequency sweep: that of the strongest line inside the swept window
    f_ref_sweep: float | None = None
    if _auto_tf_enabled and sweep_param in ("mw_freq_MHz", "f_mw") and _h_g_evals is not None and _o_eig_abs is not None:
        f_abs_sw = np.abs(sweep_vals)
        lines = [
            (float(_o_eig_abs[a, b]) * math.sqrt(abs(float(_rho0_eig_pops[a] - _rho0_eig_pops[b]))), abs(float(_h_g_evals[b] - _h_g_evals[a])))
            for a in range(_h_g_evals.size)
            for b in range(a + 1, _h_g_evals.size)
        ]
        inside = [x for x in lines if float(np.min(f_abs_sw)) <= x[1] <= float(np.max(f_abs_sw))]
        if inside:
            f_ref_sweep = max(inside)[1]
        else:
            f_ref_sweep = min(((abs(x[1] - float(np.mean(f_abs_sw))), x[1]) for x in lines if x[0] > 0.05 * max(lines)[0]))[1]

    for idx_pt, sv in enumerate(sweep_vals):
        ctx: Dict[str, float] = {k: float(v) for k, v in defaults_raw.items() if isinstance(v, (int, float, np.floating, np.integer))}
        ctx[sweep_param] = float(sv)
        if _auto_tf_enabled:
            f_cur = float(ctx.get("mw_freq_MHz", ctx.get("f_mw", 0.0))) if f_ref_sweep is None else f_ref_sweep
            r_cur = abs(float(ctx.get("mw_rabi_MHz", 0.0)))
            auto_tf = _transition_rabi_factor_for_freq(f_cur, r_cur)
            om_eff = r_cur * auto_tf
            if om_eff > 1.0e-15:
                if defaults_raw.get("_auto_pi_half_us"):
                    ctx["pi_half_us"] = 0.25 / om_eff
                    actual_pi_half_us = ctx["pi_half_us"]
                if defaults_raw.get("_auto_pi_us"):
                    ctx["pi_us"] = 0.50 / om_eff
                    actual_pi_us = ctx["pi_us"]
        # Allow derived defaults (strings) evaluated after setting sweep_param
        for k_d, v_d in defaults_raw.items():
            if isinstance(v_d, str):
                ctx[k_d] = float(_eval_expr(v_d, ctx))

        segs, ro_tags = compile_pulse_elements(seq_elements, ctx)
        res_pt = cycle.propagate_pulse_sequence(
            segs,
            b_ext_T=be,
            coil_direction=coil,
            initial_rho=rho0_cached,
            init_laser_rate_per_us=init_las,
            adiabatic_elimination=ae,
            temperature_K=temperature_K,
        )
        rho_f = res_pt["final_rho"]
        final_rhos.append(rho_f)

        # Accumulate tagged readout photon windows
        sig_c = 0.0
        ref_c = 0.0
        for s_idx, tag in ro_tags:
            ph_val = float(res_pt["segments"][s_idx]["photons"])
            if tag in ("reference", "ref", "bright_ref"):
                ref_c += ph_val
                has_ref_window = True
            else:
                sig_c += ph_val
        if not ro_tags:
            sig_c = float(res_pt["readout_photons"])
        sig_photons[idx_pt] = sig_c
        ref_photons[idx_pt] = ref_c

        # Ground-state m_s populations (tracing out nuclear spins)
        rho_g = rho_f[g_s0:g_s1, g_s0:g_s1].reshape(g_man.dim_spin, cycle.dim_nuc, g_man.dim_spin, cycle.dim_nuc)
        rho_g_elec = np.einsum("aibi->ab", rho_g)
        ground_diag_pops[idx_pt, :] = np.real(np.diag(rho_g_elec))

        if state_observables:
            for k_ob, op_or_fn in state_observables.items():
                if callable(op_or_fn):
                    obs_series[str(k_ob)][idx_pt] = float(op_or_fn(rho_f))
                else:
                    op_m = np.asarray(op_or_fn, dtype=np.complex128)
                    obs_series[str(k_ob)][idx_pt] = float(np.real(np.trace(op_m @ rho_f)))

    if has_ref_window and np.all(ref_photons > 1.0e-30):
        norm_pl = sig_photons / ref_photons
        contrast = (ref_photons - sig_photons) / ref_photons
    elif np.max(sig_photons) > 1.0e-30:
        p_base = float(ref_photons[0]) if has_ref_window and ref_photons[0] > 1.0e-30 else float(np.max(sig_photons))
        norm_pl = sig_photons / p_base
        contrast = (p_base - sig_photons) / p_base
    else:
        norm_pl = np.zeros_like(sig_photons)
        contrast = np.zeros_like(sig_photons)

    fwhm_est: float | None = None
    is_freq_sweep = (
        "freq" in sweep_param.lower()
        or sweep_param.lower() in ("f_mw", "f_rf", "nu", "omega")
        or sweep_unit.strip().lower() in ("mhz", "ghz")
    )
    if is_freq_sweep and sweep_vals.size >= 5 and float(np.max(contrast)) > 1.0e-9:
        fwhm_est, _ = _estimate_peak_fwhm_MHz(sweep_vals, contrast)

    return {
        "protocol": proto_name,
        "sweep_parameter": sweep_param,
        "sweep_unit": sweep_unit,
        "sweep_values": sweep_vals,
        "signal_photons": sig_photons,
        "reference_photons": ref_photons if has_ref_window else None,
        "normalized_pl": norm_pl,
        "contrast": contrast,
        "fwhm_MHz": fwhm_est,
        "ground_spin_populations": ground_diag_pops,
        "observables": obs_series,
        "final_rhos": final_rhos,
        "cached_propagators": len(cycle._propagator_cache),
        "pi_us": actual_pi_us,
        "pi_half_us": actual_pi_half_us,
    }


# ============================================================================
# 2. Declarative Protocol Specification Builders (Zero Solver Code Added!)
# ============================================================================


def _default_pulse_times_us(
    mw_rabi_MHz: float,
    pi_half_us: float | None = None,
    pi_us: float | None = None,
    *,
    transition_factor: float = 1.0,
) -> Tuple[float, float]:
    """
    Returns `(t_pi_half_us, t_pi_us)` for effective Rabi frequency `Omega_eff = transition_factor * mw_rabi_MHz`
    (`transition_factor = 1.0` for `S = 1/2`, `sqrt(2)` for `S = 1` `m_s = 0 <-> +-1` under linear drive
    `V = (1/2) g S_x`).
    """
    om_eff = abs(float(mw_rabi_MHz)) * float(transition_factor)
    if om_eff <= 1.0e-15 and (pi_half_us is None or pi_us is None):
        raise ValueError("mw_rabi_MHz must be non-zero when pi_half_us / pi_us are not explicitly given.")
    t_pih = float(pi_half_us) if pi_half_us is not None else (0.25 / om_eff)
    t_pi = float(pi_us) if pi_us is not None else (0.50 / om_eff)
    return t_pih, t_pi


def build_rabi_protocol(
    durations_us: Sequence[float] | np.ndarray,
    *,
    mw_freq_MHz: float,
    mw_rabi_MHz: float,
    axis: str = "X",
    optical_readout: bool = True,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    seq: List[Dict[str, Any]] = []
    if optical_readout and init_duration_us > 0.0:
        seq.append({"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
    seq.append({"kind": "mw", "duration_us": "t_mw", "rabi_MHz": float(mw_rabi_MHz), "freq_MHz": float(mw_freq_MHz), "axis": axis})
    if optical_readout:
        seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"})
        if include_reference_window:
            seq.append({"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
            seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"})
    return {
        "protocol": "rabi",
        "defaults": {
            "mw_freq_MHz": float(mw_freq_MHz),
            "mw_rabi_MHz": float(mw_rabi_MHz),
            "laser_rate_per_us": float(laser_rate_per_us),
        },
        "sweep": {"parameter": "t_mw", "values": np.asarray(durations_us, dtype=np.float64), "unit": "us"},
        "sequence": seq,
    }


def build_ramsey_protocol(
    delays_us: Sequence[float] | np.ndarray,
    *,
    mw_freq_MHz: float,
    mw_rabi_MHz: float,
    pi_half_us: float | None = None,
    transition_factor: float | None = None,
    second_pulse_axis: str = "-X",
    optical_readout: bool = True,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    auto_tf = transition_factor is None
    tf_eff = 1.0 if auto_tf else float(transition_factor)
    t_pih, _ = _default_pulse_times_us(mw_rabi_MHz, pi_half_us, None, transition_factor=tf_eff)
    dur_pih: float | str = "pi_half_us" if (auto_tf and pi_half_us is None) else t_pih
    seq: List[Dict[str, Any]] = []
    if optical_readout and init_duration_us > 0.0:
        seq.append({"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
    seq.extend(
        [
            {"kind": "mw", "duration_us": dur_pih, "axis": "X"},
            {"kind": "wait", "duration_us": "tau"},
            {"kind": "mw", "duration_us": dur_pih, "axis": second_pulse_axis},
        ]
    )
    if optical_readout:
        seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"})
        if include_reference_window:
            seq.append({"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
            seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"})
    defs: Dict[str, Any] = {
        "mw_freq_MHz": float(mw_freq_MHz),
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "laser_rate_per_us": float(laser_rate_per_us),
        "pi_half_us": t_pih,
    }
    if auto_tf and pi_half_us is None:
        defs["_auto_transition_factor"] = True
        defs["_auto_pi_half_us"] = True
    return {
        "protocol": "ramsey",
        "defaults": defs,
        "sweep": {"parameter": "tau", "values": np.asarray(delays_us, dtype=np.float64), "unit": "us"},
        "sequence": seq,
    }


def build_hahn_echo_protocol(
    total_echo_times_us: Sequence[float] | np.ndarray,
    *,
    mw_freq_MHz: float,
    mw_rabi_MHz: float,
    pi_half_us: float | None = None,
    pi_us: float | None = None,
    transition_factor: float | None = None,
    refocus_axis: str = "Y",
    projection_pulse: bool = True,
    projection_axis: str = "-X",
    optical_readout: bool = True,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    """
    Constructs a Hahn spin-echo sequence `pi/2_X - (T/2) - pi_{refocus_axis} - (T/2) [- pi/2_{projection_axis}]`
    swept over total free-evolution time `T = 2 tau` (`total_echo_times_us`).
    With `refocus_axis='Y'` and `projection_axis='-X'` (1-pulse CPMG phase), a state initialized in
    `|0>` refocused at `T` returns to `|0>` with probability `(1 + exp(-T / T_2)) / 2`!
    """
    auto_tf = transition_factor is None
    tf_eff = 1.0 if auto_tf else float(transition_factor)
    t_pih, t_pi = _default_pulse_times_us(mw_rabi_MHz, pi_half_us, pi_us, transition_factor=tf_eff)
    dur_pih: float | str = "pi_half_us" if (auto_tf and pi_half_us is None) else t_pih
    dur_pi: float | str = "pi_us" if (auto_tf and pi_us is None) else t_pi
    seq: List[Dict[str, Any]] = []
    if optical_readout and init_duration_us > 0.0:
        seq.append({"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
    seq.extend(
        [
            {"kind": "mw", "duration_us": dur_pih, "axis": "X"},
            {"kind": "wait", "duration_us": "0.5 * T_echo"},
            {"kind": "mw", "duration_us": dur_pi, "axis": refocus_axis},
            {"kind": "wait", "duration_us": "0.5 * T_echo"},
        ]
    )
    if projection_pulse:
        seq.append({"kind": "mw", "duration_us": dur_pih, "axis": projection_axis})
    if optical_readout:
        seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"})
        if include_reference_window:
            seq.append({"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
            seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"})
    defs: Dict[str, Any] = {
        "mw_freq_MHz": float(mw_freq_MHz),
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "laser_rate_per_us": float(laser_rate_per_us),
        "pi_half_us": t_pih,
        "pi_us": t_pi,
    }
    if auto_tf and (pi_half_us is None or pi_us is None):
        defs["_auto_transition_factor"] = True
        defs["_auto_pi_half_us"] = pi_half_us is None
        defs["_auto_pi_us"] = pi_us is None
    return {
        "protocol": "hahn_echo",
        "defaults": defs,
        "sweep": {"parameter": "T_echo", "values": np.asarray(total_echo_times_us, dtype=np.float64), "unit": "us"},
        "sequence": seq,
    }


def build_dynamical_decoupling_protocol(
    total_times_us: Sequence[float] | np.ndarray,
    *,
    mw_freq_MHz: float,
    mw_rabi_MHz: float,
    scheme: str = "cpmg",
    n_pulses: int = 4,
    pi_half_us: float | None = None,
    pi_us: float | None = None,
    transition_factor: float | None = None,
    projection_pulse: bool = True,
    optical_readout: bool = True,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    """
    Constructs a declarative multi-pulse dynamical decoupling sequence (`CPMG-N`, `XY4-k`, or `XY8-k`)
    using nested `"repeat"` blocks (zero custom solver code!) with total free-evolution time `T_dd`
    (`tau = T_dd / (2 * n_pulses)` so inter-pulse spacing is `2 * tau` and end delays are `tau`).
    """
    sc = str(scheme).strip().lower()
    np_tot = int(n_pulses)
    if np_tot < 1:
        raise ValueError(f"n_pulses must be >= 1, got {np_tot}.")
    auto_tf = transition_factor is None
    tf_eff = 1.0 if auto_tf else float(transition_factor)
    t_pih, t_pi = _default_pulse_times_us(mw_rabi_MHz, pi_half_us, pi_us, transition_factor=tf_eff)
    dur_pih: float | str = "pi_half_us" if (auto_tf and pi_half_us is None) else t_pih
    dur_pi: float | str = "pi_us" if (auto_tf and pi_us is None) else t_pi

    if sc == "cpmg":
        unit_axes = ["Y"]
        n_blocks = np_tot
    elif sc == "xy4":
        if np_tot % 4 != 0:
            raise ValueError(f"XY4 requires n_pulses divisible by 4, got {np_tot}.")
        unit_axes = ["X", "Y", "X", "Y"]
        n_blocks = np_tot // 4
    elif sc == "xy8":
        if np_tot % 8 != 0:
            raise ValueError(f"XY8 requires n_pulses divisible by 8, got {np_tot}.")
        unit_axes = ["X", "Y", "X", "Y", "Y", "X", "Y", "X"]
        n_blocks = np_tot // 8
    else:
        raise ValueError(f"Unsupported dynamical decoupling scheme {scheme!r}; expected 'cpmg', 'xy4', or 'xy8'.")

    tau_expr = f"T_dd / {2.0 * float(np_tot):.12g}"
    block_els: List[Dict[str, Any]] = []
    for ax in unit_axes:
        block_els.extend(
            [
                {"kind": "wait", "duration_us": tau_expr},
                {"kind": "mw", "duration_us": dur_pi, "axis": ax},
                {"kind": "wait", "duration_us": tau_expr},
            ]
        )

    seq: List[Dict[str, Any]] = []
    if optical_readout and init_duration_us > 0.0:
        seq.append({"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
    seq.append({"kind": "mw", "duration_us": dur_pih, "axis": "X"})
    seq.append({"kind": "repeat", "count": n_blocks, "elements": block_els})
    if projection_pulse:
        seq.append({"kind": "mw", "duration_us": dur_pih, "axis": "-X"})
    if optical_readout:
        seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"})
        if include_reference_window:
            seq.append({"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)})
            seq.append({"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"})
    defs: Dict[str, Any] = {
        "mw_freq_MHz": float(mw_freq_MHz),
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "laser_rate_per_us": float(laser_rate_per_us),
        "pi_half_us": t_pih,
        "pi_us": t_pi,
    }
    if auto_tf and (pi_half_us is None or pi_us is None):
        defs["_auto_transition_factor"] = True
        defs["_auto_pi_half_us"] = pi_half_us is None
        defs["_auto_pi_us"] = pi_us is None
    return {
        "protocol": f"dd_{sc}_{np_tot}",
        "defaults": defs,
        "sweep": {"parameter": "T_dd", "values": np.asarray(total_times_us, dtype=np.float64), "unit": "us"},
        "sequence": seq,
    }


def build_t1_relaxometry_protocol(
    wait_times_us: Sequence[float] | np.ndarray,
    *,
    invert_with_pi_pulse: bool = False,
    mw_freq_MHz: float = 0.0,
    mw_rabi_MHz: float = 0.0,
    pi_us: float | None = None,
    transition_factor: float | None = None,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    """
    Constructs a `T_1` spin-lattice relaxometry sequence (`laser init -> [optional MW pi] -> dark wait -> readout`).
    """
    auto_tf = transition_factor is None
    tf_eff = 1.0 if auto_tf else float(transition_factor)
    seq: List[Dict[str, Any]] = [
        {"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)}
    ]
    defs: Dict[str, Any] = {
        "mw_freq_MHz": float(mw_freq_MHz),
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "laser_rate_per_us": float(laser_rate_per_us),
    }
    if invert_with_pi_pulse:
        _, t_pi = _default_pulse_times_us(mw_rabi_MHz, None, pi_us, transition_factor=tf_eff)
        dur_pi: float | str = "pi_us" if (auto_tf and pi_us is None) else t_pi
        defs["pi_us"] = t_pi
        if auto_tf and pi_us is None:
            defs["_auto_transition_factor"] = True
            defs["_auto_pi_us"] = True
        seq.append({"kind": "mw", "duration_us": dur_pi, "rabi_MHz": float(mw_rabi_MHz), "freq_MHz": float(mw_freq_MHz), "axis": "X"})
    seq.extend(
        [
            {"kind": "wait", "duration_us": "t_wait", "freq_MHz": 0.0},
            {"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"},
        ]
    )
    if include_reference_window:
        seq.extend(
            [
                {"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)},
                {"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"},
            ]
        )
    return {
        "protocol": "t1_relaxometry",
        "defaults": defs,
        "sweep": {"parameter": "t_wait", "values": np.asarray(wait_times_us, dtype=np.float64), "unit": "us"},
        "sequence": seq,
    }


def build_pulsed_odmr_protocol(
    freqs_MHz: Sequence[float] | np.ndarray,
    *,
    mw_rabi_MHz: float,
    pi_us: float | None = None,
    transition_factor: float | None = None,
    init_duration_us: float = 3.0,
    readout_duration_us: float = 0.30,
    repolarize_duration_us: float = 3.0,
    laser_rate_per_us: float = 2.0,
    include_reference_window: bool = True,
) -> Dict[str, Any]:
    r"""
    Constructs a power-broadening-free pulsed-`\pi` ODMR frequency sweep (`laser init -> resonant pi(f_mw) -> readout`),
    applicable seamlessly across zero-field, high-field, and GSLAC / ESLAC level-anticrossing regimes.
    """
    auto_tf = transition_factor is None
    tf_eff = math.sqrt(2.0) if auto_tf else float(transition_factor)
    _, t_pi = _default_pulse_times_us(mw_rabi_MHz, None, pi_us, transition_factor=tf_eff)
    dur_pi: float | str = "pi_us" if (auto_tf and pi_us is None) else t_pi
    seq: List[Dict[str, Any]] = [
        {"kind": "laser", "duration_us": float(init_duration_us), "laser_rate_per_us": float(laser_rate_per_us)},
        {"kind": "mw", "duration_us": dur_pi, "rabi_MHz": float(mw_rabi_MHz), "freq_MHz": "f_mw", "axis": "X"},
        {"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "signal"},
    ]
    if include_reference_window:
        seq.extend(
            [
                {"kind": "laser", "duration_us": float(repolarize_duration_us), "laser_rate_per_us": float(laser_rate_per_us)},
                {"kind": "readout", "duration_us": float(readout_duration_us), "laser_rate_per_us": float(laser_rate_per_us), "tag": "reference"},
            ]
        )
    defs: Dict[str, Any] = {
        "mw_rabi_MHz": float(mw_rabi_MHz),
        "laser_rate_per_us": float(laser_rate_per_us),
        "pi_us": t_pi,
    }
    if auto_tf and pi_us is None:
        defs["_auto_transition_factor"] = True
        defs["_auto_pi_us"] = True
    return {
        "protocol": "pulsed_odmr",
        "defaults": defs,
        "sweep": {"parameter": "f_mw", "values": np.asarray(freqs_MHz, dtype=np.float64), "unit": "MHz"},
        "sequence": seq,
    }


# ============================================================================
# 3. Shot-Noise-Limited ODMR Magnetometry Sensitivity (`F16`)
# ============================================================================


def compute_odmr_sensitivity(
    *,
    linewidth_MHz: float | None = None,
    contrast: float | None = None,
    count_rate_cps: float = 1.0e5,
    g_eff: float = 2.0028,
    gyromagnetic_MHz_per_T: float | None = None,
    profile: str = "cw_lorentzian",
    coherence_time_us: float | None = None,
    duty_cycle: float = 1.0,
    from_result: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    r"""
    Evaluates the shot-noise-limited magnetic-field sensitivity
        `\eta_B = \mathcal{P}_F \frac{h}{g_{\mathrm{eff}} \mu_B} \frac{\Delta \nu}{C \sqrt{R_{\mathrm{eff}}}}`
    [in `T / \sqrt{\mathrm{Hz}}` and `nT / \sqrt{\mathrm{Hz}}`, §4 F16], extracting `(linewidth_MHz, contrast)`
    automatically when `from_result` (a `cw_spectrum` or `run_pulsed_protocol` dictionary) is passed.
    """
    prof_key = str(profile).strip().lower()
    if prof_key not in _SENSITIVITY_PREFACTORS:
        raise ValueError(
            f"Unsupported sensitivity profile {profile!r}; available: {sorted(_SENSITIVITY_PREFACTORS.keys())}"
        )
    p_fac, conv_desc = _SENSITIVITY_PREFACTORS[prof_key]

    c_val = contrast
    lw_mhz = linewidth_MHz
    if from_result is not None:
        if c_val is None and "contrast" in from_result and from_result["contrast"] is not None:
            c_arr = np.asarray(from_result["contrast"], dtype=np.float64)
            c_val = float(np.max(np.abs(c_arr))) if c_arr.size > 0 else 0.0
        if lw_mhz is None and from_result.get("fwhm_MHz") is not None:
            lw_mhz = float(from_result["fwhm_MHz"])

    if lw_mhz is None and coherence_time_us is not None and float(coherence_time_us) > 0.0:
        # Fourier / Lorentzian coherence linewidth Delta_nu = 1 / (pi T_2) [MHz when T_2 in us]
        lw_mhz = 1.0 / (math.pi * float(coherence_time_us))

    if lw_mhz is None or float(lw_mhz) <= 0.0:
        raise ValueError("Positive linewidth_MHz (or coherence_time_us / spectrum fwhm_MHz) is required.")
    if c_val is None or float(c_val) <= 0.0:
        raise ValueError(f"Strictly positive ODMR contrast C is required, got {c_val!r}.")
    if float(count_rate_cps) <= 0.0 or float(duty_cycle) <= 0.0:
        raise ValueError("count_rate_cps and duty_cycle must be strictly positive.")

    gamma_hz_per_t = (
        float(gyromagnetic_MHz_per_T) * 1.0e6
        if gyromagnetic_MHz_per_T is not None
        else abs(float(g_eff)) * MUB_GHZ_PER_T * 1.0e9
    )
    if gamma_hz_per_t <= 0.0:
        raise ValueError("Effective gyromagnetic ratio |d nu / d B| must be non-zero.")

    delta_nu_hz = float(lw_mhz) * 1.0e6
    r_eff = float(count_rate_cps) * float(duty_cycle)
    eta_t = p_fac * (delta_nu_hz / (gamma_hz_per_t * float(c_val) * math.sqrt(r_eff)))
    return {
        "eta_T_per_sqrt_Hz": eta_t,
        "eta_nT_per_sqrt_Hz": eta_t * 1.0e9,
        "eta_uT_per_sqrt_Hz": eta_t * 1.0e6,
        "linewidth_MHz": float(lw_mhz),
        "contrast": float(c_val),
        "count_rate_cps": float(count_rate_cps),
        "duty_cycle": float(duty_cycle),
        "effective_count_rate_cps": r_eff,
        "gyromagnetic_MHz_per_T": gamma_hz_per_t * 1.0e-6,
        "prefactor": p_fac,
        "profile": prof_key,
        "convention": conv_desc,
    }


def compare_odmr_protocols(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    default_count_rate_cps: float = 1.0e5,
    default_g_eff: float = 2.0028,
) -> List[Dict[str, Any]]:
    """
    Compares multiple CW and pulsed ODMR protocols on the shared `eta_B` (`T / sqrt(Hz)`) metric,
    returning entries ranked from best (smallest `eta_B`) to worst.
    """
    rows: List[Dict[str, Any]] = []
    for name, cfg in entries.items():
        if "eta_T_per_sqrt_Hz" in cfg:
            sens = dict(cfg)
        else:
            sens = compute_odmr_sensitivity(
                linewidth_MHz=cfg.get("linewidth_MHz"),
                contrast=cfg.get("contrast"),
                count_rate_cps=float(cfg.get("count_rate_cps", default_count_rate_cps)),
                g_eff=float(cfg.get("g_eff", default_g_eff)),
                gyromagnetic_MHz_per_T=cfg.get("gyromagnetic_MHz_per_T"),
                profile=str(cfg.get("profile", "cw_lorentzian")),
                coherence_time_us=cfg.get("coherence_time_us"),
                duty_cycle=float(cfg.get("duty_cycle", 1.0)),
                from_result=cfg.get("from_result"),
            )
        sens["protocol_name"] = str(name)
        rows.append(sens)
    rows.sort(key=lambda d: float(d["eta_T_per_sqrt_Hz"]))
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk
    return rows
