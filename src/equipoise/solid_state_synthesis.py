# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Solid-state powder reaction pathway analysis, pairwise interfacial kinetic-trap detection,
precursor ranking, and 3D spherical-particle diffusion calcination kinetics (Jander,
Ginstling-Brounshtein, and Carter models) in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .melt_growth import SolidPhaseSpec
from .phase_stability import (
    KB_EV_PER_K,
    PhaseThermodynamicEntry,
    _solve_nonnegative_lp_simplex,
    compute_convex_hull_stability,
    compute_grand_potential_hull_stability,
)


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _check_positive_finite(val: float, name: str) -> float:
    f = _check_finite(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be strictly positive finite, got {val!r}.")
    return f


@dataclass(frozen=True)
class SynthesisPhaseSpec:
    """Temperature-dependent crystalline or volatile phase for solid-state reaction pathways."""

    name: str
    composition: Dict[str, float]
    energy_eV_per_fu: float = 0.0
    entropy_eV_per_fu_K: float = 0.0
    gibbs_fn: Optional[Callable[[float], float]] = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("SynthesisPhaseSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"SynthesisPhaseSpec {self.name!r} requires positive finite composition counts.")
        _check_finite(self.energy_eV_per_fu, f"energy_eV_per_fu ({self.name})")
        _check_finite(self.entropy_eV_per_fu_K, f"entropy_eV_per_fu_K ({self.name})")

    def gibbs_eV_per_fu(self, temperature_K: float) -> float:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        if self.gibbs_fn is not None:
            return _check_finite(self.gibbs_fn(t_k), f"gibbs_fn({self.name})")
        return float(self.energy_eV_per_fu - t_k * self.entropy_eV_per_fu_K)


PhaseLike = Union[SynthesisPhaseSpec, PhaseThermodynamicEntry, SolidPhaseSpec]


def build_temperature_hull_entries(
    phases: Sequence[PhaseLike],
    temperature_K: float,
) -> List[PhaseThermodynamicEntry]:
    """Convert `SynthesisPhaseSpec` / `SolidPhaseSpec` / `PhaseThermodynamicEntry` into hull entries at `T`."""
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    if not phases:
        raise ValueError("phases must be non-empty.")
    out: List[PhaseThermodynamicEntry] = []
    seen: set[str] = set()
    for p in phases:
        if p.name in seen:
            raise ValueError(f"Duplicate phase name {p.name!r}.")
        seen.add(p.name)
        if isinstance(p, PhaseThermodynamicEntry):
            out.append(p)
        else:
            out.append(
                PhaseThermodynamicEntry(
                    name=p.name,
                    composition={str(k): float(v) for k, v in p.composition.items()},
                    energy_eV_per_fu=p.gibbs_eV_per_fu(t_k),
                )
            )
    return out


def _closed_composition(
    comp: Mapping[str, float],
    open_els: set[str],
) -> Dict[str, float]:
    return {el: float(cnt) for el, cnt in comp.items() if el not in open_els and float(cnt) > 0.0}


def _grand_energy_eV_per_fu(
    entry: PhaseThermodynamicEntry,
    open_mu: Mapping[str, float],
) -> float:
    e_val = float(entry.energy_eV_per_fu)
    for el, mu in open_mu.items():
        e_val -= float(entry.composition.get(el, 0.0)) * float(mu)
    return float(e_val)


@dataclass(frozen=True)
class InterfacialReactionResult:
    """Deepest local thermodynamic driving force at a two-phase powder contact `A | B`."""

    reactant_a: str
    reactant_b: str
    temperature_K: float
    optimal_mixing_fraction_b: float
    max_driving_force_meV_per_atom: float
    product_coefficients: Dict[str, float]
    dominant_products: Tuple[str, ...]
    is_reactive: bool


def evaluate_interfacial_pair_reaction(
    phases: Sequence[PhaseLike],
    reactant_a: str,
    reactant_b: str,
    temperature_K: float,
    *,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    n_mixing_points: int = 41,
) -> InterfacialReactionResult:
    """
    Evaluate the maximum exothermic interfacial reaction driving force (in `meV / conserved atom`)
    along the two-phase powder contact tie-line `(1 - x) * A + x * B` (`x in (0, 1)`) against
    the convex hull (or open-element grand-potential hull) of `phases` at `temperature_K`.
    """
    if reactant_a == reactant_b:
        raise ValueError("reactant_a and reactant_b must be distinct phases.")
    entries = build_temperature_hull_entries(phases, temperature_K)
    by_name = {e.name: e for e in entries}
    if reactant_a not in by_name or reactant_b not in by_name:
        raise ValueError(f"Reactants ({reactant_a!r}, {reactant_b!r}) must be present in phases.")

    open_mu = {str(k): _check_finite(v, f"open_mu[{k}]") for k, v in (open_chemical_potentials_eV or {}).items()}
    open_els = set(open_mu.keys())

    ea = by_name[reactant_a]
    eb = by_name[reactant_b]
    ca_cl = _closed_composition(ea.composition, open_els)
    cb_cl = _closed_composition(eb.composition, open_els)
    na = float(sum(ca_cl.values()))
    nb = float(sum(cb_cl.values()))
    if na <= 0.0 or nb <= 0.0:
        raise ValueError("Both reactants must contain at least one conserved (non-open) element.")

    all_cl_els = sorted({el for e in entries for el in _closed_composition(e.composition, open_els)})
    el_idx = {el: i for i, el in enumerate(all_cl_els)}
    va = np.zeros(len(all_cl_els), dtype=np.float64)
    vb = np.zeros(len(all_cl_els), dtype=np.float64)
    for el, cnt in ca_cl.items():
        va[el_idx[el]] = cnt / na
    for el, cnt in cb_cl.items():
        vb[el_idx[el]] = cnt / nb

    ga_at = _grand_energy_eV_per_fu(ea, open_mu) / na
    gb_at = _grand_energy_eV_per_fu(eb, open_mu) / nb

    # Candidate mixing fractions: uniform grid + exact colinear projections of single phases on segment [A, B]
    x_cands = list(np.linspace(0.02, 0.98, max(5, int(n_mixing_points))))
    diff_ab = vb - va
    norm2_ab = float(np.dot(diff_ab, diff_ab))
    if norm2_ab > 1.0e-15:
        for ent in entries:
            if ent.name in (reactant_a, reactant_b):
                continue
            ce = _closed_composition(ent.composition, open_els)
            ne = float(sum(ce.values()))
            if ne <= 0.0:
                continue
            ve = np.zeros(len(all_cl_els), dtype=np.float64)
            for el, cnt in ce.items():
                ve[el_idx[el]] = cnt / ne
            x_proj = float(np.dot(ve - va, diff_ab) / norm2_ab)
            if 1.0e-6 < x_proj < 1.0 - 1.0e-6:
                perp = float(np.linalg.norm((ve - va) - x_proj * diff_ab))
                if perp <= 1.0e-6:
                    x_cands.append(x_proj)

    # Pre-filter entries that have conserved atoms and drop open elements absent from hull_pool (FH-1)
    hull_pool = [e for e in entries if sum(_closed_composition(e.composition, open_els).values()) > 0.0]
    hull_els = {el for e in hull_pool for el, cnt in e.composition.items() if float(cnt) > 0.0}
    open_mu_eff = {el: mu for el, mu in open_mu.items() if el in hull_els}

    best_dg_mev = 0.0
    best_x = 0.5
    best_prods: Dict[str, float] = {reactant_a: 0.5 / na, reactant_b: 0.5 / nb}

    for x_val in sorted(set(round(float(x), 10) for x in x_cands)):
        # Construct mechanical mixture probe with exact open-element count interpolated linearly
        comp_mix: Dict[str, float] = {}
        for el, cnt in ea.composition.items():
            comp_mix[el] = comp_mix.get(el, 0.0) + (1.0 - x_val) * (float(cnt) / na)
        for el, cnt in eb.composition.items():
            comp_mix[el] = comp_mix.get(el, 0.0) + x_val * (float(cnt) / nb)
        e_mix_raw = (1.0 - x_val) * (float(ea.energy_eV_per_fu) / na) + x_val * (float(eb.energy_eV_per_fu) / nb)
        probe_name = "__interface_probe__"
        probe = PhaseThermodynamicEntry(name=probe_name, composition=comp_mix, energy_eV_per_fu=e_mix_raw)

        if open_mu_eff:
            rep = compute_grand_potential_hull_stability(
                hull_pool + [probe], open_chemical_potentials_eV=open_mu_eff
            )
            pt = rep.point_by_name(probe_name)
            # Energy above grand hull is per conserved atom (in meV/atom); driving force is -e_above_hull
            # Verify via exact grand energies of decomposition coefficients
            g_mix = (1.0 - x_val) * ga_at + x_val * gb_at
            g_hull = sum(
                float(coeff) * _grand_energy_eV_per_fu(by_name[nm], open_mu_eff)
                for nm, coeff in pt.decomposition_formula_coefficients.items()
                if nm in by_name
            )
            dg_mev = 1000.0 * (g_hull - g_mix)
        else:
            rep = compute_convex_hull_stability(hull_pool + [probe])
            pt = rep.point_by_name(probe_name)
            dg_mev = -float(pt.energy_above_hull_meV_per_atom)

        if dg_mev < best_dg_mev - 1.0e-9:
            best_dg_mev = float(dg_mev)
            best_x = float(x_val)
            best_prods = {
                str(nm): float(c)
                for nm, c in pt.decomposition_formula_coefficients.items()
                if nm != probe_name and abs(float(c)) > 1.0e-9
            }

    dom = tuple(sorted(best_prods.keys()))
    return InterfacialReactionResult(
        reactant_a=reactant_a,
        reactant_b=reactant_b,
        temperature_K=float(temperature_K),
        optimal_mixing_fraction_b=best_x,
        max_driving_force_meV_per_atom=best_dg_mev,
        product_coefficients=best_prods,
        dominant_products=dom,
        is_reactive=bool(best_dg_mev < -1.0e-6),
    )


@dataclass(frozen=True)
class PrecursorPathwayAssessment:
    """Ranking assessment of a candidate precursor set for synthesizing `target_phase`."""

    target_phase: str
    precursors: Tuple[str, ...]
    total_driving_force_meV_per_atom: float
    most_reactive_pair: Optional[Tuple[str, str]]
    first_step_products: Tuple[str, ...]
    first_step_driving_force_meV_per_atom: float
    forms_target_at_first_interface: bool
    final_step_driving_force_meV_per_atom: float
    has_kinetic_trap_risk: bool
    target_is_on_hull: bool = True
    target_energy_above_hull_meV_per_atom: float = 0.0
    is_thermodynamically_uphill: bool = False
    warnings: Tuple[str, ...] = ()
    stoichiometric_coefficients: Dict[str, float] = field(default_factory=dict)


def rank_precursor_reaction_pathways(
    phases: Sequence[PhaseLike],
    target_phase: str,
    candidate_precursor_sets: Sequence[Sequence[str]],
    temperature_K: float,
    *,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    trap_threshold_meV_per_atom: float = 15.0,
) -> Tuple[PrecursorPathwayAssessment, ...]:
    """
    Rank candidate solid-state precursor sets for synthesizing `target_phase` at `temperature_K`,
    detecting intermediate kinetic traps where an early pairwise interface reaction consumes most
    of the thermodynamic driving force and leaves a weak final-step bottleneck.
    """
    if not candidate_precursor_sets:
        raise ValueError("candidate_precursor_sets must be non-empty.")
    entries = build_temperature_hull_entries(phases, temperature_K)
    by_name = {e.name: e for e in entries}
    if target_phase not in by_name:
        raise ValueError(f"target_phase {target_phase!r} not found in phases.")

    open_mu = {str(k): _check_finite(v, f"open_mu[{k}]") for k, v in (open_chemical_potentials_eV or {}).items()}
    open_els = set(open_mu.keys())
    tgt_ent = by_name[target_phase]
    tgt_cl = _closed_composition(tgt_ent.composition, open_els)
    n_tgt = float(sum(tgt_cl.values()))
    if n_tgt <= 0.0:
        raise ValueError("target_phase must contain at least one conserved (non-open) element.")
    g_tgt_at = _grand_energy_eV_per_fu(tgt_ent, open_mu) / n_tgt

    # Compute inverse hull depth of target_phase (driving force of the last competing intermediate assemblage)
    hull_entries_full = [e for e in entries if sum(_closed_composition(e.composition, open_els).values()) > 0.0]
    hull_els_full = {el for e in hull_entries_full for el, cnt in e.composition.items() if float(cnt) > 0.0}
    open_mu_full = {el: mu for el, mu in open_mu.items() if el in hull_els_full}
    if open_mu_full:
        rep_full = compute_grand_potential_hull_stability(hull_entries_full, open_chemical_potentials_eV=open_mu_full)
    else:
        rep_full = compute_convex_hull_stability(hull_entries_full)
    tgt_pt = rep_full.point_by_name(target_phase)
    target_on_hull = bool(tgt_pt.is_stable)
    # `compute_grand_potential_hull_stability` normalizes by total `atoms_per_fu`, while
    # `g_tgt_at`/`g_prec_at` here are normalized per conserved (closed) atom `n_tgt`.
    atom_norm_scale = float(tgt_ent.atoms_per_fu) / float(n_tgt)
    e_above_mev = float(tgt_pt.energy_above_hull_meV_per_atom) * atom_norm_scale
    inv_depth_mev = (
        float(tgt_pt.inverse_hull_distance_meV_per_atom) * atom_norm_scale
        if (target_on_hull and tgt_pt.inverse_hull_distance_meV_per_atom is not None)
        else e_above_mev
    )

    cl_els = sorted(tgt_cl.keys())
    assessments: List[PrecursorPathwayAssessment] = []

    for prec_seq in candidate_precursor_sets:
        precs = tuple(str(p) for p in prec_seq)
        if len(precs) < 1 or any(p not in by_name for p in precs):
            raise ValueError(f"Invalid precursor set {precs!r}; all precursors must exist in phases.")
        # Solve exact non-negative stoichiometric balance of precursors -> 1 f.u. target via LP
        # (convex-averaging extreme-vertex balances so redundant sets are permutation-invariant
        # and inert bystander precursors receive exact zero weight).
        prec_els = sorted({el for p in precs for el in _closed_composition(by_name[p].composition, open_els)} | set(cl_els))
        a_mat = np.zeros((len(prec_els), len(precs)), dtype=np.float64)
        b_vec = np.zeros(len(prec_els), dtype=np.float64)
        for i, el in enumerate(prec_els):
            b_vec[i] = float(tgt_cl.get(el, 0.0))
            for j, p in enumerate(precs):
                a_mat[i, j] = float(_closed_composition(by_name[p].composition, open_els).get(el, 0.0))
        lp_feas = _solve_nonnegative_lp_simplex(a_mat, b_vec, np.zeros(len(precs), dtype=np.float64))
        if not lp_feas.get("feasible", False):
            raise ValueError(f"Precursor set {precs!r} cannot balance target {target_phase!r} non-negatively.")
        vertex_sols: List[np.ndarray] = []
        rank_a = int(np.linalg.matrix_rank(a_mat))
        for basis in combinations(range(len(precs)), rank_a):
            sub_a = a_mat[:, basis]
            if int(np.linalg.matrix_rank(sub_a)) < rank_a:
                continue
            x_b = np.linalg.lstsq(sub_a, b_vec, rcond=None)[0]
            if np.min(x_b) < -1.0e-9 or np.max(np.abs(sub_a @ x_b - b_vec)) > 1.0e-9 * max(1.0, float(np.max(b_vec))):
                continue
            v = np.zeros(len(precs), dtype=np.float64)
            v[list(basis)] = np.maximum(0.0, x_b)
            if not any(np.max(np.abs(v - u)) < 1.0e-9 for u in vertex_sols):
                vertex_sols.append(v)
        if vertex_sols:
            vertex_sols.sort(
                key=lambda v_arr: tuple(
                    sorted((precs[j], round(float(v_arr[j]), 11)) for j in range(len(precs)))
                )
            )
        coeffs = (
            np.mean(vertex_sols, axis=0)
            if vertex_sols
            else np.asarray(lp_feas["weights"], dtype=np.float64)
        )
        coeffs = np.where(np.abs(coeffs) <= 1.0e-11, 0.0, coeffs)
        stoich_map = {precs[j]: float(coeffs[j]) for j in range(len(precs))}
        g_prec_at = sum(float(coeffs[j]) * _grand_energy_eV_per_fu(by_name[precs[j]], open_mu) for j in range(len(precs))) / n_tgt
        dg_total_mev = 1000.0 * (g_tgt_at - g_prec_at)

        # Pairwise interfacial reactions among active (positively weighted) precursors only
        active_precs = tuple(precs[j] for j in range(len(precs)) if float(coeffs[j]) > 1.0e-9)
        best_pair: Optional[Tuple[str, str]] = None
        best_iface: Optional[InterfacialReactionResult] = None
        for i in range(len(active_precs)):
            for j in range(i + 1, len(active_precs)):
                ir = evaluate_interfacial_pair_reaction(
                    entries,
                    active_precs[i],
                    active_precs[j],
                    temperature_K,
                    open_chemical_potentials_eV=open_mu if open_mu else None,
                )
                if best_iface is None or ir.max_driving_force_meV_per_atom < best_iface.max_driving_force_meV_per_atom:
                    best_iface = ir
                    best_pair = (active_precs[i], active_precs[j])

        if best_iface is not None:
            first_prods = best_iface.dominant_products
            first_dg = best_iface.max_driving_force_meV_per_atom
            forms_tgt = target_phase in first_prods
        else:
            first_prods = active_precs if active_precs else precs
            first_dg = dg_total_mev
            forms_tgt = target_phase in first_prods

        is_uphill = bool(dg_total_mev >= -1.0e-6 or not target_on_hull)
        final_dg = dg_total_mev if (forms_tgt and target_on_hull) else inv_depth_mev
        # Kinetic trap or thermodynamic block:
        #   - target is metastable/uphill (e_above_hull > 0) or overall reaction is uphill (dg_total >= 0), OR
        #   - intermediate interface does not form target and final-step drive is weaker than -trap_threshold
        trap = bool(is_uphill or ((not forms_tgt) and final_dg > -float(trap_threshold_meV_per_atom)))
        pw_warnings: List[str] = []
        if len(vertex_sols) > 1:
            dgs = [
                1000.0
                * (
                    g_tgt_at
                    - sum(float(v[j]) * _grand_energy_eV_per_fu(by_name[precs[j]], open_mu) for j in range(len(precs)))
                    / n_tgt
                )
                for v in vertex_sols
            ]
            pw_warnings.append(
                f"The stoichiometric balance of {precs} is not unique ({len(vertex_sols)} extreme recipes; "
                f"driving force lies between {min(dgs):.1f} and {max(dgs):.1f} meV/atom); "
                "reporting the vertex-mean recipe."
            )
        if dg_total_mev >= -1.0e-6:
            pw_warnings.append(
                f"Overall synthesis of {target_phase!r} from {precs} is thermodynamically uphill "
                f"(+{dg_total_mev:.1f} meV/atom)."
            )
        if not target_on_hull:
            pw_warnings.append(
                f"Target phase {target_phase!r} is metastable above the convex hull by "
                f"+{e_above_mev:.1f} meV/atom; competing hull intermediates trap equilibrium synthesis."
            )
        elif (not forms_tgt) and final_dg > -float(trap_threshold_meV_per_atom):
            pw_warnings.append(
                f"Intermediate kinetic trap risk: {best_pair} forms {first_prods} ({first_dg:.1f} meV/atom), "
                f"leaving weak final-step drive ({final_dg:.1f} meV/atom)."
            )

        assessments.append(
            PrecursorPathwayAssessment(
                target_phase=target_phase,
                precursors=precs,
                total_driving_force_meV_per_atom=float(dg_total_mev),
                most_reactive_pair=best_pair,
                first_step_products=first_prods,
                first_step_driving_force_meV_per_atom=float(first_dg),
                forms_target_at_first_interface=forms_tgt,
                final_step_driving_force_meV_per_atom=float(final_dg),
                has_kinetic_trap_risk=trap,
                target_is_on_hull=target_on_hull,
                target_energy_above_hull_meV_per_atom=e_above_mev,
                is_thermodynamically_uphill=is_uphill,
                warnings=tuple(pw_warnings),
                stoichiometric_coefficients=stoich_map,
            )
        )

    # Best-first ranking: avoid kinetic trap, prefer direct target interface formation & deeper final-step drive
    assessments.sort(
        key=lambda a: (
            a.has_kinetic_trap_risk,
            not a.forms_target_at_first_interface,
            a.final_step_driving_force_meV_per_atom,
            a.total_driving_force_meV_per_atom,
        )
    )
    return tuple(assessments)


# ============================================================================
# 2. 3D Spherical-Particle Solid-State Diffusion Kinetics (Jander / GB / Carter)
# ============================================================================


def spherical_diffusion_g_of_alpha(
    alpha: float,
    *,
    model: str = "ginstling_brounshtein",
    volume_ratio_z: float = 1.0,
) -> float:
    """
    Dimensionless 3D spherical-particle diffusion conversion function `g(alpha) = k * t`:
      - `"jander"`: `[1 - (1 - alpha)^(1/3)]^2` (`g(1) = 1`)
      - `"ginstling_brounshtein"`: `1 - (2/3) alpha - (1 - alpha)^(2/3)` (`g(1) = 1/3`)
      - `"carter"`: `([1 + (z - 1) alpha]^(2/3) + (z - 1)(1 - alpha)^(2/3) - z) / (1 - z)`
        with exact smooth limit `g_Carter(alpha; z -> 1) == g_GB(alpha)`.
    """
    a = _check_finite(alpha, "alpha")
    if a < 0.0 or a > 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {a}.")
    m = str(model).strip().lower()
    if m == "jander":
        if a == 0.0:
            return 0.0
        if a == 1.0:
            return 1.0
        u = -math.expm1(math.log1p(-a) / 3.0)
        return float(u * u)
    if m == "ginstling_brounshtein":
        if a <= 1.0e-3:
            # Exact cancellation-free Taylor series for 1 - (2/3)a - (1 - a)^(2/3)
            return float(
                (a * a)
                * (
                    (1.0 / 9.0)
                    + a
                    * (
                        (4.0 / 81.0)
                        + a
                        * (
                            (7.0 / 243.0)
                            + a * ((14.0 / 729.0) + a * ((91.0 / 6561.0) + a * (208.0 / 19683.0)))
                        )
                    )
                )
            )
        return float(1.0 - (2.0 / 3.0) * a - (1.0 - a) ** (2.0 / 3.0))
    if m == "carter":
        z = _check_positive_finite(volume_ratio_z, "volume_ratio_z")
        eps = z - 1.0
        g_gb = spherical_diffusion_g_of_alpha(a, model="ginstling_brounshtein")
        ea = eps * a
        if abs(ea) <= 1.0e-3:
            # Exact cancellation-free decomposition:
            # g_Carter(a; z) = g_GB(a) - ([1 + eps*a]^(2/3) - 1 - (2/3)*eps*a) / eps
            corr = (
                eps
                * (a * a)
                * (
                    (1.0 / 9.0)
                    - ea
                    * (
                        (4.0 / 81.0)
                        - ea
                        * (
                            (7.0 / 243.0)
                            - ea * ((14.0 / 729.0) - ea * ((91.0 / 6561.0) - ea * (208.0 / 19683.0)))
                        )
                    )
                )
            )
            return float(g_gb + corr)
        num = ((1.0 + ea) ** (2.0 / 3.0)) + eps * ((1.0 - a) ** (2.0 / 3.0)) - z
        return float(num / (-eps))
    raise ValueError(f"Unknown spherical diffusion model {model!r}; use 'jander', 'ginstling_brounshtein', or 'carter'.")


def invert_spherical_diffusion_alpha(
    kt_dimensionless: float,
    *,
    model: str = "ginstling_brounshtein",
    volume_ratio_z: float = 1.0,
    tol: float = 1.0e-13,
) -> float:
    """Invert `g(alpha) = kt_dimensionless` for conversion fraction `alpha in [0, 1]`."""
    kt = _check_finite(kt_dimensionless, "kt_dimensionless")
    if kt < 0.0:
        raise ValueError(f"kt_dimensionless must be non-negative, got {kt}.")
    if kt == 0.0:
        return 0.0
    m = str(model).strip().lower()
    g_max = spherical_diffusion_g_of_alpha(1.0, model=m, volume_ratio_z=volume_ratio_z)
    if kt >= g_max:
        return 1.0
    if m == "jander":
        # Exact closed-form cancellation-free inverse: 1 - (1 - sqrt(kt))^3 = h*(3 - 3*h + h^2)
        h = math.sqrt(kt)
        return float(min(1.0, h * (3.0 - 3.0 * h + h * h)))

    z_eff = float(volume_ratio_z) if m == "carter" else 1.0
    lo = 0.0
    hi = min(1.0, max(1.0e-15, 6.0 * math.sqrt(kt / max(1.0e-12, z_eff))))
    while hi < 1.0 and spherical_diffusion_g_of_alpha(hi, model=m, volume_ratio_z=volume_ratio_z) < kt:
        hi = min(1.0, hi * 2.0)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        gm = spherical_diffusion_g_of_alpha(mid, model=m, volume_ratio_z=volume_ratio_z)
        if abs(gm - kt) <= float(tol) * max(kt, 1.0e-300) or (hi - lo) <= float(tol) * max(mid, 1.0e-300):
            return float(mid)
        if gm < kt:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


@dataclass(frozen=True)
class SphericalDiffusionStep:
    """One state along a non-isothermal solid-state calcination/sintering schedule."""

    time_hours: float
    temperature_K: float
    particle_radius_um: float
    conversion_fraction: float
    was_reground: bool


@dataclass(frozen=True)
class CalcinationScheduleResult:
    """Complete solid-state diffusion conversion trajectory with optional intermediate re-grinding."""

    model: str
    volume_ratio_z: float
    steps: Tuple[SphericalDiffusionStep, ...]
    final_conversion_fraction: float
    reaches_99pct_conversion: bool


def simulate_calcination_conversion_schedule(
    *,
    initial_particle_radius_um: float,
    diffusivity_prefactor_cm2_per_s: float,
    activation_energy_eV: float,
    times_hours: Sequence[float],
    temperatures_K: Sequence[float],
    model: str = "carter",
    volume_ratio_z: float = 1.0,
    regrind_step_indices: Sequence[int] = (),
    regrind_radius_scale: float = 0.5,
) -> CalcinationScheduleResult:
    """
    Simulate non-isothermal 3D spherical-particle diffusion conversion `alpha(t)` along a
    ramp-and-hold schedule `(times_hours, temperatures_K)`, supporting intermediate re-grinding
    steps where remaining unreacted cores are reset to fresh diffusion shells of scaled radius.
    """
    r_um = _check_positive_finite(initial_particle_radius_um, "initial_particle_radius_um")
    d0 = _check_positive_finite(diffusivity_prefactor_cm2_per_s, "diffusivity_prefactor_cm2_per_s")
    ea = _check_finite(activation_energy_eV, "activation_energy_eV")
    if ea < 0.0:
        raise ValueError("activation_energy_eV must be non-negative.")
    r_scale = _check_positive_finite(regrind_radius_scale, "regrind_radius_scale")

    ts = [_check_finite(t, "times_hours") for t in times_hours]
    temps = [_check_positive_finite(tk, "temperatures_K") for tk in temperatures_K]
    if len(ts) < 2 or len(ts) != len(temps):
        raise ValueError("times_hours and temperatures_K must have matching length >= 2.")
    if any(ts[k + 1] < ts[k] for k in range(len(ts) - 1)):
        raise ValueError("times_hours must be monotonically non-decreasing.")

    regrind_set: set[int] = set()
    for idx in regrind_step_indices:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise ValueError(f"regrind_step_indices must contain integer step indices; got {idx!r}.")
        idx_i = int(idx)
        if idx_i < 1 or idx_i >= len(ts):
            raise ValueError(
                f"regrind_step_indices entry {idx_i} out of valid range [1, {len(ts) - 1}]."
            )
        regrind_set.add(idx_i)
    # 8-point Gauss-Legendre nodes/weights on [0, 1]
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    u_nodes = 0.5 * (gl_x + 1.0)
    u_weights = 0.5 * gl_w

    rem_unreacted = 1.0
    stage_kt = 0.0
    cur_r_um = r_um
    steps: List[SphericalDiffusionStep] = [
        SphericalDiffusionStep(
            time_hours=ts[0],
            temperature_K=temps[0],
            particle_radius_um=cur_r_um,
            conversion_fraction=0.0,
            was_reground=False,
        )
    ]

    for k in range(1, len(ts)):
        dt_s = (ts[k] - ts[k - 1]) * 3600.0
        r_cm = cur_r_um * 1.0e-4
        if dt_s > 0.0:
            t_seg = temps[k - 1] + (temps[k] - temps[k - 1]) * u_nodes
            d_seg = d0 * np.exp(-ea / (KB_EV_PER_K * t_seg))
            d_int = float(np.sum(u_weights * d_seg)) * dt_s
            stage_kt += (2.0 * d_int) / (r_cm * r_cm)

        alpha_stage = invert_spherical_diffusion_alpha(stage_kt, model=model, volume_ratio_z=volume_ratio_z)
        alpha_tot = float(1.0 - rem_unreacted * (1.0 - alpha_stage))
        did_regrind = k in regrind_set
        if did_regrind:
            rem_unreacted = max(0.0, 1.0 - alpha_tot)
            stage_kt = 0.0
            cur_r_um = cur_r_um * r_scale

        steps.append(
            SphericalDiffusionStep(
                time_hours=ts[k],
                temperature_K=temps[k],
                particle_radius_um=cur_r_um,
                conversion_fraction=alpha_tot,
                was_reground=did_regrind,
            )
        )

    final_a = steps[-1].conversion_fraction
    return CalcinationScheduleResult(
        model=str(model),
        volume_ratio_z=float(volume_ratio_z),
        steps=tuple(steps),
        final_conversion_fraction=float(final_a),
        reaches_99pct_conversion=bool(final_a >= 0.99),
    )


__all__ = [
    "CalcinationScheduleResult",
    "InterfacialReactionResult",
    "PrecursorPathwayAssessment",
    "SphericalDiffusionStep",
    "SynthesisPhaseSpec",
    "build_temperature_hull_entries",
    "evaluate_interfacial_pair_reaction",
    "invert_spherical_diffusion_alpha",
    "rank_precursor_reaction_pathways",
    "simulate_calcination_conversion_schedule",
    "spherical_diffusion_g_of_alpha",
]
