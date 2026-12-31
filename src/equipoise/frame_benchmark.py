# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
frame_benchmark.py — Empirical Evaluation Harness (`FrameBenchmark`) for Unitary Frames.

Evaluates candidate unitary frames (Identity `MPS`, 20-coset Spin `CAMPS`, Stabilizer-Seeded
`C_flux` `CAMPS`, 12-coset Grassmann-Even `Z_2^F` Fermionic `CAMPS`, 4-coset `U(1)_N` `CAMPS`,
Bond-Selective `(12, 4, 4)` Hybrid Fermion-Spin `CAMPS`, and future `UnitaryFrame` extensions)
NOT by entanglement reduction alone, but by:
  1. Accuracy at equal MPS bond dimension `chi` (`|E - E_ED| / N_unit` and physical operator
     variance `sigma_H^2 / P^2 = (<H_phys^2> - <H_phys>^2) / P^2`),
  2. Accuracy against an equal-wall-clock-time `identity_mps(chi_eq)` baseline,
  3. Primary physical observable residuals against exact ED & symmetry-drift checks
     (`|<(-1)^N> - 1|` and Rayleigh-Ritz variational lower-bound violations),
  4. Effective Hamiltonian structure (`M_eff / M_0` Pauli term-count ratio and 1D MPS qubit-span
     stretching `Span_eff / Span_0` across Jordan-Wigner strings).

Explicitly detects and flags `"entanglement_only_trap"` (where a frame lowers Schmidt entropy
while degrading physical energy or variance) so heuristic selectors and LLM agents never choose
a frame based on entanglement reduction when physical accuracy worsens.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .camps import pauli_table_locality_stats
from .frames import (
    _qubits_of_hamiltonian,
    IdentityFrame,
    UnitaryFrame,
    run_framed_experiment,
)
from .lab import (
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    _compact_pauli_table_vacancies,
    build_pauli_hamiltonian,
    run_experiment,
)


_FRAMED_SOLVER_PRESETS: Dict[str, Tuple[str, str]] = {
    "gaussian_rung_mps": ("gaussian_rung", "mps"),
    "gaussian_rung_camps": ("gaussian_rung", "camps"),
    "gaussian_rung_grouped_mps": ("gaussian_rung_grouped", "mps"),
    "gaussian_band_mps": ("gaussian_band", "mps"),
    "gaussian_band_camps": ("gaussian_band", "camps"),
    "gaussian_rhf_mps": ("gaussian_rhf", "mps"),
    "gaussian_rhf_camps": ("gaussian_rhf", "camps"),
}


def _is_identity_frame_spec(frame_spec: Any) -> bool:
    if frame_spec is None:
        return True
    if isinstance(frame_spec, IdentityFrame):
        return True
    if isinstance(frame_spec, str) and frame_spec.strip().lower() in ("identity", "id", "none"):
        return True
    return False


DEFAULT_PRIMARY_OBSERVABLES: Dict[str, Tuple[str, ...]] = {
    "kitaev_honeycomb": ("mean_flux", "mag_111"),
    "kitaev_heisenberg": ("mean_flux", "m_neel_bragg", "m_zigzag_bragg"),
    "jkgamma_j3": ("m_neel_bragg", "m_zigzag_bragg", "mean_flux"),
    "toric_code_2d": ("mean_flux", "mean_star"),
    "heisenberg_xyz_chain": ("half_cut_entropy",),
    "hubbard_1d": ("pair_swave_conn_nonlocal_sum", "double_occupancy"),
    "hubbard_2d": ("pair_rung_singlet_conn_nonlocal_sum", "pair_rung_leg_cross_conn_sum"),
    "tv_chain_1d": ("half_cut_entropy",),
    "spin1_haldane_chain": ("string_order_bulk",),
    "bose_hubbard_1d": ("condensate_fraction", "luttinger_K_est"),
    "anderson_impurity_1d": ("impurity_s2", "impurity_bath_singlet_sum"),
    "kondo_lattice_1d": ("mean_local_kondo_singlet", "mean_nn_f_spin_corr"),
    "periodic_anderson_1d": ("mean_f_local_moment_s2", "mean_local_kondo_singlet"),
    "multilayer_hubbard_2d": ("pair_interlayer_nonlocal_nn_mean", "mean_interlayer_rung_spin_corr"),
}


@dataclass(frozen=True)
class FrameCandidateSpec:
    """Specification of a candidate unitary frame + MPS solver configuration."""

    name: str
    solver: str
    description: str = ""
    chi_max: int | None = None
    n_sweeps: int | None = None
    n_trials: int | None = None
    frame: UnitaryFrame | str | None = None


def _energy_unit_info(spec: SpinModelSpec, obs: Mapping[str, Any]) -> Tuple[str, int, float]:
    """Returns `(unit_label, unit_count, energy_per_unit)` consistently across ED and variational runs."""
    e_tot = float(obs["energy"])
    n_left = max(1, int(spec.resolved_n_sites()) - (0 if spec.is_tj_lattice else len(spec.vacancy_sites)))
    if spec.family in ("kondo_lattice_1d", "periodic_anderson_1d"):
        n_u = n_left
        return "cell", n_u, float(obs.get("energy_per_cell", e_tot / n_u))
    if (
        spec.is_fermionic
        or spec.is_multilayer_hubbard
        or spec.is_impurity
        or spec.is_bosonic
        or spec.is_spin1
    ):
        n_u = n_left
        return "site", n_u, float(obs.get("energy_per_site", e_tot / n_u))
    n_u = max(1, int(spec._remaining_modes()))
    return "spin", n_u, float(obs.get("energy_per_spin", e_tot / n_u))


def _extract_entropies(obs: Mapping[str, Any]) -> Tuple[float, float]:
    half_s = float(obs.get("half_cut_entropy", obs.get("mps_half_cut_entropy", 0.0)) or 0.0)
    if "mps_max_entropy" in obs and obs["mps_max_entropy"] is not None:
        max_s = float(obs["mps_max_entropy"])
    elif "max_entropy" in obs and obs["max_entropy"] is not None:
        max_s = float(obs["max_entropy"])
    elif isinstance(obs.get("bond_entropies"), (list, tuple)) and obs["bond_entropies"]:
        max_s = float(max(obs["bond_entropies"]))
    elif isinstance(obs.get("mps_bond_entropies"), (list, tuple)) and obs["mps_bond_entropies"]:
        max_s = float(max(obs["mps_bond_entropies"]))
    else:
        max_s = half_s
    return half_s, max_s


def _default_candidates_for_spec(
    spec: SpinModelSpec,
    *,
    include_gaussian_frames: bool = False,
) -> List[FrameCandidateSpec]:
    fam = spec.family
    if fam in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        return [
            FrameCandidateSpec("identity_mps", "mps", "Identity frame (C = I) + 2-site DMRG"),
            FrameCandidateSpec("clifford_local_cl2", "camps_id", "C_0 = I + 20-coset local Cl_2 CAMPS"),
            FrameCandidateSpec(
                "clifford_flux_dual",
                "camps",
                "Dual stabilizer frame (C_flux / I) + 20-coset Cl_2 CAMPS",
            ),
        ]
    if fam == "kondo_lattice_1d":
        return [
            FrameCandidateSpec("identity_mps", "mps", "Hybrid Jordan-Wigner 2-site DMRG (C = I)"),
            FrameCandidateSpec(
                "clifford_hybrid_12_4_4",
                "camps",
                "Bond-selective (12, 4, 4) Z_2^F Hybrid Fermion-Spin CAMPS",
            ),
        ]
    if fam in (
        "hubbard_1d",
        "hubbard_2d",
        "tv_chain_1d",
        "anderson_impurity_1d",
        "periodic_anderson_1d",
        "multilayer_hubbard_2d",
    ):
        base = [
            FrameCandidateSpec("identity_mps", "mps", "Jordan-Wigner 2-site DMRG (C = I)"),
            FrameCandidateSpec("clifford_u1_4coset", "camps_u1", "4-coset U(1)_N number-conserving CAMPS"),
            FrameCandidateSpec("clifford_z2f_12coset", "camps", "12-coset Grassmann-even Z_2^F Fermionic CAMPS"),
        ]
        if include_gaussian_frames:
            if fam in ("hubbard_2d", "periodic_anderson_1d", "multilayer_hubbard_2d"):
                base.append(
                    FrameCandidateSpec(
                        "gaussian_rung_mps",
                        "mps",
                        "Local dimer/rung/cell Fermionic Gaussian orbital frame + 2-site DMRG",
                        frame="gaussian_rung",
                    )
                )
            base.append(
                FrameCandidateSpec(
                    "gaussian_rhf_mps",
                    "mps",
                    "Self-consistent RHF Fermionic Gaussian orbital frame + 2-site DMRG",
                    frame="gaussian_rhf",
                )
            )
        return base
    if fam in ("spin1_haldane_chain", "bose_hubbard_1d"):
        return [
            FrameCandidateSpec("identity_mps", "mps", "d >= 3 LocalHilbertSpace sparse FSA-MPO 2-site DMRG"),
        ]
    return [
        FrameCandidateSpec("identity_mps", "mps", "Identity frame (C = I) + 2-site DMRG"),
        FrameCandidateSpec("clifford_camps", "camps", "20-coset Cl_2 Clifford-Augmented MPS"),
    ]


def _classify_candidate_verdict(
    rec: Mapping[str, Any],
    base_mps: Mapping[str, Any] | None,
    eq_time_mps: Mapping[str, Any] | None,
    has_ed: bool,
) -> Tuple[str, str]:
    """
    Assigns an honest, anti-cherry-picking verdict comparing `rec` against equal-chi `identity_mps`
    and (when available) equal-wall-time `equal_time_mps`.
    """
    if rec.get("role") == "baseline":
        return "baseline", "Equal-chi Identity Frame (C = I) MPS reference baseline."
    if rec.get("role") == "equal_time_baseline":
        return (
            "equal_time_baseline",
            f"Equal-wall-time Identity Frame MPS baseline at chi = {rec.get('chi_max')}.",
        )
    if base_mps is None:
        return "unreferenced", "No identity_mps baseline provided."

    # 1. Check symmetry preservation & Rayleigh-Ritz variational lower bound
    p_drift = rec.get("fermion_parity_drift")
    if isinstance(p_drift, (int, float)) and p_drift > 1e-3:
        return (
            "sector_drift_warning",
            f"Fermion parity drifted by |<(-1)^N> - p_target| = {p_drift:.2e} > 1e-3 under penalty optimization.",
        )
    signed_ed_err = rec.get("ed_energy_diff_per_unit")
    if has_ed and isinstance(signed_ed_err, (int, float)) and signed_ed_err < -5e-5:
        return (
            "sector_leakage_warning",
            f"Energy fell below exact sector ED by {signed_ed_err:.2e}/unit (canonical sector leakage).",
        )

    e_cand = float(rec["energy_per_unit"])
    e_base = float(base_mps["energy_per_unit"])
    de_vs_base = e_cand - e_base

    s_cand = float(rec["max_entropy"])
    s_base = float(base_mps["max_entropy"])
    s_half_cand = float(rec["half_cut_entropy"])
    s_half_base = float(base_mps["half_cut_entropy"])
    ent_reduced = (s_cand < s_base - 0.015) or (s_half_cand < s_half_base - 0.015)

    # 2. Neutral / zero-gain detection (e.g., 4-coset U(1) on 1D t-V chain)
    if abs(de_vs_base) <= 1e-7 and abs(s_cand - s_base) <= 1e-4 and abs(s_half_cand - s_half_base) <= 1e-4:
        return (
            "neutral_no_gain",
            "Identical energy and bond entanglement to Identity MPS (zero active disentangling gain).",
        )

    # Primary accuracy scalar: |E - E_ED|/unit when ED is available, else variance sigma_H^2/P^2 (or E/unit)
    if has_ed and rec.get("ed_abs_energy_error_per_unit") is not None and base_mps.get("ed_abs_energy_error_per_unit") is not None:
        err_cand = float(rec["ed_abs_energy_error_per_unit"])
        err_base = float(base_mps["ed_abs_energy_error_per_unit"])
        err_eq = (
            float(eq_time_mps["ed_abs_energy_error_per_unit"])
            if (eq_time_mps is not None and eq_time_mps.get("ed_abs_energy_error_per_unit") is not None)
            else None
        )
    elif rec.get("energy_variance_per_spin2") is not None and base_mps.get("energy_variance_per_spin2") is not None:
        err_cand = float(rec["energy_variance_per_spin2"])
        err_base = float(base_mps["energy_variance_per_spin2"])
        err_eq = (
            float(eq_time_mps["energy_variance_per_spin2"])
            if (eq_time_mps is not None and eq_time_mps.get("energy_variance_per_spin2") is not None)
            else None
        )
    else:
        err_cand = e_cand
        err_base = e_base
        err_eq = float(eq_time_mps["energy_per_unit"]) if eq_time_mps is not None else None

    # 3. Entanglement-only trap: Schmidt entropy decreased, YET variational energy / ED error worsened!
    energy_worsened = (de_vs_base > 2e-5) or (has_ed and err_cand > err_base + 2e-5 and err_cand > 5e-5)
    if ent_reduced and energy_worsened:
        span_r = rec.get("pauli_span_ratio")
        span_note = (
            f"; effective Pauli span stretched by {span_r:.2f}x"
            if isinstance(span_r, (int, float)) and span_r > 1.03
            else ""
        )
        return (
            "entanglement_only_trap",
            f"Bond entropy dropped ({s_base:.4f} -> {s_cand:.4f}), but energy/error worsened by "
            f"{de_vs_base:+.2e}/unit vs equal-chi MPS{span_note}.",
        )

    # 4. Equal-chi improvement or exact-convergence compression win
    both_near_exact = has_ed and (err_cand <= 2e-5) and (err_base <= 2e-5)
    beats_equal_chi = (err_cand < err_base - 1e-6) or (de_vs_base < -1e-6) or (both_near_exact and ent_reduced)
    if beats_equal_chi:
        same_time = eq_time_mps is not None and float(eq_time_mps["wall_time_s"]) >= 0.9 * float(rec["wall_time_s"])
        if err_eq is None or (not same_time and err_eq >= err_cand):
            return (
                "equal_chi_win",
                f"Beats equal-chi MPS ({err_base:.2e} -> {err_cand:.2e}, S_EE^max {s_base:.4f} -> {s_cand:.4f}); an MPS "
                "run of the same wall time was not made, so nothing is said about equal wall time.",
            )
        if err_eq is not None and eq_time_mps is not None:
            # Did equal-wall-time MPS at larger chi meaningfully outperform this frame?
            eq_much_better = err_eq < err_cand - 1e-9
            if eq_much_better:
                return (
                    "equal_chi_win_time_tradeoff",
                    f"Beats equal-chi MPS ({err_base:.2e} -> {err_cand:.2e}, S_EE^max {s_base:.4f} -> {s_cand:.4f}), "
                    f"but equal-wall-time MPS (chi={eq_time_mps['chi_max']}) reached {err_eq:.2e} in "
                    f"{eq_time_mps['wall_time_s']:.3f}s.",
                )
        return (
            "strict_win",
            f"Improves or matches accuracy ({err_base:.2e} -> {err_cand:.2e}) at both equal chi and equal "
            f"wall-time budget while changing S_EE^max {s_base:.4f} -> {s_cand:.4f}.",
        )

    return (
        "degraded",
        f"No accuracy or entanglement improvement over equal-chi Identity MPS (dE/unit = {de_vs_base:+.2e}).",
    )


def benchmark_frames(
    spec: SpinModelSpec | Mapping[str, Any],
    *,
    candidates: Sequence[FrameCandidateSpec | UnitaryFrame | str] | None = None,
    chi_max: int = 20,
    n_sweeps: int = 8,
    n_trials: int = 2,
    include_ed_reference: bool = True,
    include_equal_time_mps: bool = True,
    include_gaussian_frames: bool = False,
    equal_time_chi_cap: int = 96,
    primary_observables: Sequence[str] | None = None,
    use_cpp: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs a controlled equal-`chi` and equal-wall-time benchmark across candidate unitary frames
    on `spec`, evaluating energy variance `sigma_H^2 / P^2`, exact ED residuals, observable errors,
    fermion-parity drift, and Pauli term-count / qubit-span locality ratios.

    Note: `use_cpp` defaults to `False` so gate-level post-Clifford Pauli span & weight statistics
    (`pauli_span_ratio`) are measured directly on `C^dag H_phys C`; pass `use_cpp=True` to benchmark
    the C++20 `Eigen`/`kamestm` kernels under the identical accuracy and wall-time protocol.
    """
    sp = SpinModelSpec.of(spec)
    analysis = analyze_model(sp)
    obs_keys = tuple(primary_observables or DEFAULT_PRIMARY_OBSERVABLES.get(sp.family, ()))

    # 0. Inspect initial bare Pauli Hamiltonian structure (for d = 2 qubit-mapped models)
    init_pauli_stats: Dict[str, Any] | None = None
    try:
        h_init, _, _ = build_pauli_hamiltonian(sp)
        if h_init.num_qubits > _qubits_of_hamiltonian(sp):  # some families leave the removed sites in the table
            h_init, _, _ = _compact_pauli_table_vacancies(h_init, (), sp.vacancy_sites)
        init_pauli_stats = pauli_table_locality_stats(h_init)
    except ValueError:
        init_pauli_stats = None

    # 1. Exact reference (sector ED, or analytical AKLT / free Majorana when ED exceeds limit)
    ed_ref: Dict[str, Any] | None = None
    if include_ed_reference:
        elig = analysis.get("solver_eligibility", {})
        ref_solver: str | None = None
        if elig.get("ed", {}).get("eligible", False):
            ref_solver = "ed"
        elif elig.get("aklt_exact", {}).get("eligible", False):
            ref_solver = "aklt_exact"
        elif elig.get("free_majorana", {}).get("eligible", False):
            ref_solver = "free_majorana"
        if ref_solver is not None:
            r_ed = run_experiment(sp, solver=ref_solver, compute_gap=False, use_cpp=use_cpp, seed=seed)
            ob_ed = r_ed["observables"]
            u_name, u_cnt, ep_u = _energy_unit_info(sp, ob_ed)
            ed_fpar_raw = ob_ed.get("fermion_parity", ob_ed.get("fermion_parity_expectation"))
            ed_ref = {
                "solver": ref_solver,
                "unit_name": u_name,
                "unit_count": u_cnt,
                "energy": float(ob_ed["energy"]),
                "energy_per_unit": ep_u,
                "wall_time_s": float(ob_ed.get("elapsed_s", r_ed.get("wall_time_s", 0.0))),
                "fermion_parity": float(ed_fpar_raw) if isinstance(ed_fpar_raw, (int, float)) else None,
                "observables": {k: float(ob_ed[k]) for k in obs_keys if isinstance(ob_ed.get(k), (int, float))},
            }

    # 2. Resolve candidate frame specifications (guaranteeing an identity_mps baseline first)
    raw_cands = (
        list(candidates)
        if candidates is not None
        else _default_candidates_for_spec(sp, include_gaussian_frames=include_gaussian_frames)
    )
    cand_specs: List[FrameCandidateSpec] = []
    for c in raw_cands:
        if isinstance(c, FrameCandidateSpec):
            cand_specs.append(c)
        elif isinstance(c, UnitaryFrame):
            nm = "identity_mps" if isinstance(c, IdentityFrame) else c.name
            cand_specs.append(
                FrameCandidateSpec(
                    name=nm,
                    solver="mps",
                    description=f"UnitaryFrame ({c.frame_kind}) + 2-site DMRG",
                    frame=c,
                )
            )
        else:
            s_str = str(c).strip()
            if s_str in _FRAMED_SOLVER_PRESETS:
                fr_name, post_slv = _FRAMED_SOLVER_PRESETS[s_str]
                cand_specs.append(
                    FrameCandidateSpec(
                        name=s_str,
                        solver=post_slv,
                        description=f"Exact UnitaryFrame ({fr_name}) + {post_slv.upper()}",
                        frame=fr_name,
                    )
                )
            else:
                nm = "identity_mps" if s_str in ("mps", "dmrg") else f"frame_{s_str}"
                cand_specs.append(FrameCandidateSpec(name=nm, solver=s_str))
    if not any(
        (c.solver in ("mps", "dmrg") and _is_identity_frame_spec(c.frame)) for c in cand_specs
    ):
        cand_specs.insert(
            0, FrameCandidateSpec("identity_mps", "mps", "Identity frame (C = I) + 2-site DMRG")
        )

    def _run_one(cs: FrameCandidateSpec, role: str, chi_override: int | None = None) -> Dict[str, Any]:
        c_chi = int(chi_override if chi_override is not None else (cs.chi_max or chi_max))
        c_sw = int(cs.n_sweeps or n_sweeps)
        c_tr = int(cs.n_trials or n_trials)
        try:
            if cs.frame is not None or cs.solver in _FRAMED_SOLVER_PRESETS:
                if cs.frame is not None:
                    fr_arg: Any = cs.frame
                    post_slv = cs.solver
                else:
                    fr_arg, post_slv = _FRAMED_SOLVER_PRESETS[cs.solver]
                r = run_framed_experiment(
                    sp,
                    frame=fr_arg,
                    post_solver=post_slv,
                    chi_max=c_chi,
                    n_sweeps=c_sw,
                    n_trials=c_tr,
                    seed=seed,
                )
            else:
                r = run_experiment(
                    sp,
                    solver=cs.solver,
                    chi_max=c_chi,
                    n_sweeps=c_sw,
                    n_trials=c_tr,
                    compute_gap=False,
                    compute_magic=False,
                    use_cpp=use_cpp,
                    seed=seed,
                )
        except (SolverRefusalError, ValueError) as exc:
            return {
                "name": cs.name,
                "solver": cs.solver,
                "role": role,
                "eligible": False,
                "refusal_reason": str(exc),
                "verdict": "refused",
                "verdict_reason": str(exc),
            }

        ob = r["observables"]
        cert = r.get("certificate") or {}
        u_name, u_cnt, ep_u = _energy_unit_info(sp, ob)
        half_s, max_s = _extract_entropies(ob)
        var_ps2 = cert.get("energy_variance_per_spin2")
        if var_ps2 is None and isinstance(ob.get("energy_variance"), (int, float)):
            var_ps2 = float(ob["energy_variance"]) / float(max(1, sp._remaining_modes() ** 2))

        f_par = ob.get("fermion_parity", ob.get("fermion_parity_expectation"))
        if isinstance(f_par, (int, float)):
            ed_fpar = ed_ref.get("fermion_parity") if ed_ref is not None else None
            if isinstance(ed_fpar, (int, float)):
                target_par = float(ed_fpar)
            else:
                n_el_hint = analysis.get("hilbert_space", {}).get("n_elec")
                target_par = (
                    (-1.0 if (int(n_el_hint) & 1) else 1.0)
                    if isinstance(n_el_hint, int)
                    else (1.0 if float(f_par) >= 0.0 else -1.0)
                )
            p_drift = abs(float(f_par) - target_par)
        else:
            p_drift = None

        is_plain_mps = (cs.solver in ("mps", "dmrg")) and _is_identity_frame_spec(cs.frame)
        m0 = int(init_pauli_stats["pauli_num_terms"]) if init_pauli_stats else None
        m_eff = int(ob.get("effective_pauli_terms", m0)) if m0 is not None else None
        span0 = float(init_pauli_stats["mean_pauli_span"]) if init_pauli_stats else None
        span_eff = (
            float(ob["effective_mean_pauli_span"])
            if isinstance(ob.get("effective_mean_pauli_span"), (int, float))
            and float(ob.get("effective_mean_pauli_span", 0.0)) >= 0.0
            and "effective_mean_pauli_span" in ob
            else (span0 if is_plain_mps else None)
        )
        w0 = float(init_pauli_stats["mean_pauli_weight"]) if init_pauli_stats else None
        w_eff = (
            float(ob["effective_mean_pauli_weight"])
            if "effective_mean_pauli_weight" in ob
            else (w0 if is_plain_mps else None)
        )

        ed_diff = (ep_u - float(ed_ref["energy_per_unit"])) if ed_ref is not None else None
        ed_abs_err = abs(ed_diff) if ed_diff is not None else None
        obs_vals = {k: float(ob[k]) for k in obs_keys if isinstance(ob.get(k), (int, float))}
        obs_errs: Dict[str, float] = {}
        if ed_ref is not None:
            for k, v_ed in ed_ref["observables"].items():
                if k in obs_vals:
                    obs_errs[k] = abs(obs_vals[k] - float(v_ed))

        return {
            "name": cs.name,
            "solver": cs.solver,
            "description": cs.description,
            "role": role,
            "eligible": True,
            "chi_max": c_chi,
            "max_bond_dim_used": int(ob.get("max_bond_dim_used", c_chi)),
            "n_sweeps": c_sw,
            "n_trials": c_tr,
            "wall_time_s": float(ob.get("elapsed_s", r.get("wall_time_s", 0.0))),
            "unit_name": u_name,
            "unit_count": u_cnt,
            "energy": float(ob["energy"]),
            "energy_per_unit": ep_u,
            "ed_energy_diff_per_unit": ed_diff,
            "ed_abs_energy_error_per_unit": ed_abs_err,
            "energy_variance_per_spin2": float(var_ps2) if isinstance(var_ps2, (int, float)) else None,
            "half_cut_entropy": half_s,
            "max_entropy": max_s,
            "fermion_parity": float(f_par) if isinstance(f_par, (int, float)) else None,
            "fermion_parity_drift": p_drift,
            "num_clifford_gates": int(ob.get("num_clifford_gates", 0)),
            "disentangle_moves": int(ob.get("disentangle_moves", 0)),
            "pauli_terms_initial": m0,
            "pauli_terms_effective": m_eff,
            "pauli_term_ratio": (float(m_eff) / float(m0)) if (m0 and m_eff is not None) else None,
            "mean_pauli_weight_initial": w0,
            "mean_pauli_weight_effective": w_eff,
            "mean_pauli_span_initial": span0,
            "mean_pauli_span_effective": span_eff,
            "pauli_span_ratio": (
                (float(span_eff) / float(span0))
                if (span0 is not None and span0 > 1e-12 and span_eff is not None)
                else (1.0 if (span0 == 0.0 and span_eff == 0.0) else None)
            ),
            "observables": obs_vals,
            "observable_abs_errors": obs_errs,
            "frame_kind": ob.get("frame_kind", "identity" if is_plain_mps else "clifford"),
            "stage_kind": ob.get("stage_kind", "exact_unitary"),
            "backend_used": cert.get("backend_used", ob.get("backend", "python")),
        }

    records: List[Dict[str, Any]] = []
    base_mps_rec: Dict[str, Any] | None = None
    max_nonbase_wall = 0.0

    for cs in cand_specs:
        is_base = (
            (base_mps_rec is None)
            and (cs.solver in ("mps", "dmrg"))
            and _is_identity_frame_spec(cs.frame)
        )
        rec = _run_one(cs, role=("baseline" if is_base else "candidate"))
        records.append(rec)
        if is_base and rec.get("eligible"):
            base_mps_rec = rec
        elif rec.get("eligible"):
            max_nonbase_wall = max(max_nonbase_wall, float(rec["wall_time_s"]))

    # 3. Equal-wall-time Identity MPS calibration (`identity_mps` given >= candidate wall-clock budget)
    eq_time_rec: Dict[str, Any] | None = None
    if (
        include_equal_time_mps
        and base_mps_rec is not None
        and max_nonbase_wall > 1.15 * float(base_mps_rec["wall_time_s"])
        and int(base_mps_rec["chi_max"]) < int(equal_time_chi_cap)
    ):
        base_converged_exact = (
            ed_ref is not None
            and base_mps_rec.get("ed_abs_energy_error_per_unit") is not None
            and float(base_mps_rec["ed_abs_energy_error_per_unit"]) < 1e-9
        )
        if not base_converged_exact:
            chi0 = int(base_mps_rec["chi_max"])
            ladder = sorted(
                {
                    min(int(equal_time_chi_cap), max(chi0 + 4, int(math.ceil(mult * chi0))))
                    for mult in (1.35, 1.75, 2.25, 3.0)
                }
            )
            for chi_try in ladder:
                if chi_try <= chi0:
                    continue
                cs_eq = FrameCandidateSpec(
                    name=f"identity_mps_equal_time_chi{chi_try}",
                    solver="mps",
                    description=f"Equal-wall-time Identity MPS calibration (chi = {chi_try})",
                    chi_max=chi_try,
                    n_sweeps=int(base_mps_rec["n_sweeps"]),
                    n_trials=int(base_mps_rec["n_trials"]),
                )
                cand_eq = _run_one(cs_eq, role="equal_time_baseline", chi_override=chi_try)
                eq_time_rec = cand_eq
                if not cand_eq.get("eligible"):
                    break
                if float(cand_eq["wall_time_s"]) >= 0.90 * max_nonbase_wall:
                    break
                if (
                    ed_ref is not None
                    and cand_eq.get("ed_abs_energy_error_per_unit") is not None
                    and float(cand_eq["ed_abs_energy_error_per_unit"]) < 1e-9
                ):
                    break
            if eq_time_rec is not None and eq_time_rec.get("eligible"):
                records.append(eq_time_rec)

    # 4. Classify verdicts & select recommended frame strictly on accuracy (never entanglement alone)
    has_ed = ed_ref is not None
    best_frame_name = base_mps_rec["name"] if base_mps_rec is not None else "identity_mps"
    best_eq_chi_name = best_frame_name
    base_metric = (
        float(base_mps_rec["ed_abs_energy_error_per_unit"])
        if (has_ed and base_mps_rec and base_mps_rec.get("ed_abs_energy_error_per_unit") is not None)
        else (
            float(base_mps_rec["energy_variance_per_spin2"])
            if (base_mps_rec and base_mps_rec.get("energy_variance_per_spin2") is not None)
            else (float(base_mps_rec["energy_per_unit"]) if base_mps_rec else float("inf"))
        )
    )
    best_metric = base_metric
    best_eq_chi_metric = base_metric

    for rec in records:
        if not rec.get("eligible"):
            continue
        if base_mps_rec is not None and float(base_mps_rec["max_entropy"]) > 1e-12:
            rec["entropy_ratio_vs_mps"] = float(rec["max_entropy"]) / float(base_mps_rec["max_entropy"])
        else:
            rec["entropy_ratio_vs_mps"] = 1.0
        v_code, v_reason = _classify_candidate_verdict(rec, base_mps_rec, eq_time_rec, has_ed)
        rec["verdict"] = v_code
        rec["verdict_reason"] = v_reason

        if v_code in ("strict_win", "equal_chi_win", "equal_chi_win_time_tradeoff"):
            cand_metric = (
                float(rec["ed_abs_energy_error_per_unit"])
                if (has_ed and rec.get("ed_abs_energy_error_per_unit") is not None)
                else (
                    float(rec["energy_variance_per_spin2"])
                    if rec.get("energy_variance_per_spin2") is not None
                    else float(rec["energy_per_unit"])
                )
            )
            if cand_metric <= best_eq_chi_metric + 1e-6:
                best_eq_chi_metric = cand_metric
                best_eq_chi_name = str(rec["name"])
            if v_code == "strict_win" and cand_metric <= best_metric + 1e-6:
                best_metric = cand_metric
                best_frame_name = str(rec["name"])

    return {
        "family": sp.family,
        "num_spins_or_modes": sp._remaining_modes(),
        "hamiltonian_formula": sp.rendered_hamiltonian_formula(),
        "chi_max_equal": int(chi_max),
        "n_sweeps": int(n_sweeps),
        "n_trials": int(n_trials),
        "use_cpp": bool(use_cpp),
        "initial_pauli_locality": init_pauli_stats,
        "ed_reference": ed_ref,
        "candidates": records,
        "recommended_frame": best_frame_name,
        "recommended_equal_chi_frame": best_eq_chi_name,
        "selection_policy": (
            "Selects a non-identity Frame as recommended_frame ONLY on 'strict_win' (better/equal physical "
            "energy error & variance at both equal chi and equal wall-time budget with no sector drift); "
            "reports 'equal_chi_win' (no equal-wall-time MPS run) and 'equal_chi_win_time_tradeoff' separately "
            "in recommended_equal_chi_frame; rejects 'entanglement_only_trap' and 'neutral_no_gain' in favor of 'identity_mps'."
        ),
    }


class FrameBenchmark:
    """Object-oriented runner wrapping `benchmark_frames` and Markdown summary rendering."""

    def __init__(
        self,
        *,
        chi_max: int = 20,
        n_sweeps: int = 8,
        n_trials: int = 2,
        include_ed_reference: bool = True,
        include_equal_time_mps: bool = True,
        use_cpp: bool = False,
        seed: int = 42,
    ) -> None:
        self.chi_max = int(chi_max)
        self.n_sweeps = int(n_sweeps)
        self.n_trials = int(n_trials)
        self.include_ed_reference = bool(include_ed_reference)
        self.include_equal_time_mps = bool(include_equal_time_mps)
        self.use_cpp = bool(use_cpp)
        self.seed = int(seed)

    def run(
        self,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        candidates: Sequence[FrameCandidateSpec | str] | None = None,
        chi_max: int | None = None,
    ) -> Dict[str, Any]:
        return benchmark_frames(
            spec,
            candidates=candidates,
            chi_max=int(chi_max if chi_max is not None else self.chi_max),
            n_sweeps=self.n_sweeps,
            n_trials=self.n_trials,
            include_ed_reference=self.include_ed_reference,
            include_equal_time_mps=self.include_equal_time_mps,
            use_cpp=self.use_cpp,
            seed=self.seed,
        )


def run_representative_frame_suite(
    *,
    use_cpp: bool = False,
    include_equal_time_mps: bool = True,
    include_kitaev_p18_ed: bool = False,
) -> Dict[str, Any]:
    """
    Executes the canonical 4-case `FrameBenchmark` diagnostic suite across frame verdicts:
      1. Width-3 `[111]`-field AFM Kitaev cylinder (`kitaev_honeycomb`, `3x3`, `P = 18`) -> `strict_win`
         when `include_equal_time_mps=True` (otherwise `equal_chi_win`)
      2. 1D Kondo-Heisenberg lattice (`kondo_lattice_1d`, `L = 6`, `P = 18`, Hybrid `(12, 4, 4)`) -> `equal_chi_win` /
         `equal_chi_win_time_tradeoff` (lower equal-`chi` error; C++ equal-time comparison depends on CPU/chi budget)
      3. 1D Spinless `t-V` chain (`tv_chain_1d`, `L = 10`, 4-coset `U(1)` vs 12-coset `Z_2^F`) ->
         `neutral_no_gain` (4-coset) vs `equal_chi_win_time_tradeoff` (12-coset on small 1D chain)
      4. 2D Multilayer Hubbard-Heisenberg (`multilayer_hubbard_2d`, `2x2x2` bilayer) ->
         `entanglement_only_trap` (`S_EE` drops, but 2D JW Pauli span stretches `1.42x` and energy worsens)
    """
    cases = [
        (
            "kitaev_afm_h111_3x3_cyl",
            SpinModelSpec(
                family="kitaev_honeycomb", l1=3, l2=3, boundary="cylinder", K=1.0, h111=0.08
            ),
            16,
            6,
            1,
            bool(include_kitaev_p18_ed or use_cpp),
            [
                FrameCandidateSpec("identity_mps", "mps", "Spin-basis MPS (C = I)"),
                FrameCandidateSpec("clifford_flux_dual", "camps", "Plaquette stabilizer C_flux + Cl_2 CAMPS"),
            ],
        ),
        (
            "kondo_lattice_L6_strong_JK",
            SpinModelSpec(
                family="kondo_lattice_1d", n_sites=6, boundary="open", t=1.0, J_K=3.0, J_H=0.15
            ),
            16,
            6,
            1,
            True,
            [
                FrameCandidateSpec("identity_mps", "mps", "Hybrid JW MPS (C = I)"),
                FrameCandidateSpec("clifford_hybrid_12_4_4", "camps", "Bond-selective (12, 4, 4) Hybrid CAMPS"),
            ],
        ),
        (
            "tv_chain_L10_V2",
            SpinModelSpec(
                family="tv_chain_1d", n_sites=10, boundary="open", t=1.0, V=2.0, n_elec=5
            ),
            8,
            8,
            2,
            True,
            [
                FrameCandidateSpec("identity_mps", "mps", "JW MPS (C = I)"),
                FrameCandidateSpec("clifford_u1_4coset", "camps_u1", "4-coset U(1)_N CAMPS"),
                FrameCandidateSpec("clifford_z2f_12coset", "camps", "12-coset Z_2^F CAMPS"),
            ],
        ),
        (
            "multilayer_2x2x2_bilayer",
            SpinModelSpec(
                family="multilayer_hubbard_2d",
                l1=2,
                l2=2,
                n_layers=2,
                boundary="open",
                t=1.0,
                t_perp=1.4,
                U=6.0,
                J_perp=0.8,
                n_up=3,
                n_down=3,
            ),
            24,
            8,
            1,
            True,
            [
                FrameCandidateSpec("identity_mps", "mps", "Vertical-rung JW MPS (C = I)"),
                FrameCandidateSpec("clifford_z2f_12coset", "camps", "12-coset Z_2^F CAMPS"),
            ],
        ),
    ]
    results: Dict[str, Any] = {}
    for key, sp, chi, sw, tr, use_ed, cands in cases:
        results[key] = benchmark_frames(
            sp,
            candidates=cands,
            chi_max=chi,
            n_sweeps=sw,
            n_trials=tr,
            include_ed_reference=use_ed,
            include_equal_time_mps=include_equal_time_mps,
            use_cpp=use_cpp,
            seed=42,
        )
    return {"cases": results}


def render_frame_benchmark_markdown(report_or_suite: Mapping[str, Any]) -> str:
    """Formats a single `benchmark_frames` report or a `run_representative_frame_suite` dict as Markdown."""
    if "cases" in report_or_suite and isinstance(report_or_suite["cases"], Mapping):
        blocks = [
            f"### `{case_name}`\n\n" + render_frame_benchmark_markdown(rep)
            for case_name, rep in report_or_suite["cases"].items()
        ]
        return "\n\n".join(blocks)

    rep = report_or_suite
    ed = rep.get("ed_reference")
    ed_line = (
        f"Exact Reference (`{ed['solver']}`): `E/{ed['unit_name']} = {ed['energy_per_unit']:+.8f}` "
        f"(`{ed['wall_time_s']:.3f} s`)"
        if ed
        else "Exact Reference: N/A (variance-based evaluation)"
    )
    lines = [
        f"**Model**: `{rep.get('family')}` (`P = {rep.get('num_spins_or_modes')}`, equal `chi = {rep.get('chi_max_equal')}`) — {ed_line}",
        f"**Recommended Frame (equal-time & equal-chi)**: `{rep.get('recommended_frame')}`  |  "
        f"**Best Equal-`chi` Frame**: `{rep.get('recommended_equal_chi_frame', rep.get('recommended_frame'))}`",
        "",
        "| Frame | `chi` | Wall (s) | `E/unit` | `|E - E_ED|/unit` | `sigma_H^2/P^2` | `S_EE^max` | `M_eff/M_0` | `Span_eff/Span_0` | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rep.get("candidates", ()):
        if not r.get("eligible"):
            lines.append(
                f"| `{r.get('name')}` | — | — | — | — | — | — | — | — | `refused` |"
            )
            continue
        e_err = f"{r['ed_abs_energy_error_per_unit']:.2e}" if r.get("ed_abs_energy_error_per_unit") is not None else "—"
        var_s = f"{r['energy_variance_per_spin2']:.2e}" if r.get("energy_variance_per_spin2") is not None else "—"
        m_rat = f"{r['pauli_term_ratio']:.2f}x" if r.get("pauli_term_ratio") is not None else "—"
        sp_rat = f"{r['pauli_span_ratio']:.2f}x" if r.get("pauli_span_ratio") is not None else "—"
        lines.append(
            f"| `{r['name']}` | `{r['chi_max']}` | `{r['wall_time_s']:.3f}` | `{r['energy_per_unit']:+.6f}` | "
            f"`{e_err}` | `{var_s}` | `{r['max_entropy']:.4f}` | `{m_rat}` | `{sp_rat}` | `{r['verdict']}` |"
        )
    return "\n".join(lines)
