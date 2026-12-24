# Copyright (c) 2026 Kentaro KITAGA
# SPDX-License-Identifier: MIT
"""
Multi-element aqueous Pourbaix (pH-Eh) stability diagrams and selective flux-leaching / wet-
washing window discovery (Persson et al., PRB 85, 235438, 2012) in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import KB_EV_PER_K, PhaseThermodynamicEntry, compute_convex_hull_stability
from .vapor_growth import EV_PER_J_MOL

# Standard liquid H2O(l) Gibbs formation energy at 298.15 K: -237.14 kJ/mol (NBS / CODATA)
H2O_LIQUID_GIBBS_298_EV: float = -237140.0 * EV_PER_J_MOL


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
class PourbaixSpeciesSpec:
    """
    Aqueous ion/complex or crystalline solid species for Pourbaix `(pH, E_h)` stability analysis,
    anchored to standard Gibbs free energy of formation `standard_gibbs_formation_eV` at 298.15 K.
    """

    name: str
    phase_type: Literal["solid", "aqueous"]
    composition: Dict[str, float]
    standard_gibbs_formation_eV: float
    charge: int = 0

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("PourbaixSpeciesSpec.name must be non-empty.")
        if self.phase_type not in ("solid", "aqueous"):
            raise ValueError(f"phase_type must be 'solid' or 'aqueous'; got {self.phase_type!r}.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"PourbaixSpeciesSpec {self.name!r} requires positive finite composition counts.")
        _check_finite(self.standard_gibbs_formation_eV, f"standard_gibbs_formation_eV ({self.name})")

    @classmethod
    def from_kJ_per_mol(
        cls,
        name: str,
        phase_type: Literal["solid", "aqueous"],
        composition: Mapping[str, float],
        dgf_kJ_per_mol: float,
        charge: int = 0,
    ) -> "PourbaixSpeciesSpec":
        return cls(
            name=name,
            phase_type=phase_type,
            composition={str(k): float(v) for k, v in composition.items()},
            standard_gibbs_formation_eV=float(dgf_kJ_per_mol) * 1000.0 * EV_PER_J_MOL,
            charge=int(charge),
        )


# Standard NBS (1982) 298.15 K aqueous ion Gibbs formation energies [kJ/mol]
BUILTIN_AQUEOUS_IONS: Dict[str, PourbaixSpeciesSpec] = {
    "K+": PourbaixSpeciesSpec.from_kJ_per_mol("K+", "aqueous", {"K": 1.0}, -283.27, +1),
    "Na+": PourbaixSpeciesSpec.from_kJ_per_mol("Na+", "aqueous", {"Na": 1.0}, -261.905, +1),
    "Li+": PourbaixSpeciesSpec.from_kJ_per_mol("Li+", "aqueous", {"Li": 1.0}, -293.31, +1),
    "Ba2+": PourbaixSpeciesSpec.from_kJ_per_mol("Ba2+", "aqueous", {"Ba": 1.0}, -560.77, +2),
    "Sr2+": PourbaixSpeciesSpec.from_kJ_per_mol("Sr2+", "aqueous", {"Sr": 1.0}, -559.48, +2),
    "Ca2+": PourbaixSpeciesSpec.from_kJ_per_mol("Ca2+", "aqueous", {"Ca": 1.0}, -553.58, +2),
    "Mg2+": PourbaixSpeciesSpec.from_kJ_per_mol("Mg2+", "aqueous", {"Mg": 1.0}, -454.8, +2),
    "La3+": PourbaixSpeciesSpec.from_kJ_per_mol("La3+", "aqueous", {"La": 1.0}, -683.7, +3),
    "Fe2+": PourbaixSpeciesSpec.from_kJ_per_mol("Fe2+", "aqueous", {"Fe": 1.0}, -78.90, +2),
    "Fe3+": PourbaixSpeciesSpec.from_kJ_per_mol("Fe3+", "aqueous", {"Fe": 1.0}, -4.7, +3),
    "Ni2+": PourbaixSpeciesSpec.from_kJ_per_mol("Ni2+", "aqueous", {"Ni": 1.0}, -45.6, +2),
    "Cu2+": PourbaixSpeciesSpec.from_kJ_per_mol("Cu2+", "aqueous", {"Cu": 1.0}, +65.49, +2),
    "Zn2+": PourbaixSpeciesSpec.from_kJ_per_mol("Zn2+", "aqueous", {"Zn": 1.0}, -147.06, +2),
    "Al3+": PourbaixSpeciesSpec.from_kJ_per_mol("Al3+", "aqueous", {"Al": 1.0}, -485.0, +3),
    "AlO2-": PourbaixSpeciesSpec.from_kJ_per_mol("AlO2-", "aqueous", {"Al": 1.0, "O": 2.0}, -830.9, -1),
    "Cl-": PourbaixSpeciesSpec.from_kJ_per_mol("Cl-", "aqueous", {"Cl": 1.0}, -131.228, -1),
    "F-": PourbaixSpeciesSpec.from_kJ_per_mol("F-", "aqueous", {"F": 1.0}, -278.79, -1),
    "H2CO3_aq": PourbaixSpeciesSpec.from_kJ_per_mol("H2CO3_aq", "aqueous", {"C": 1.0, "O": 3.0, "H": 2.0}, -623.11, 0),
    "HCO3-": PourbaixSpeciesSpec.from_kJ_per_mol("HCO3-", "aqueous", {"C": 1.0, "O": 3.0, "H": 1.0}, -586.77, -1),
    "CO3^2-": PourbaixSpeciesSpec.from_kJ_per_mol("CO3^2-", "aqueous", {"C": 1.0, "O": 3.0}, -527.81, -2),
    "NO3-": PourbaixSpeciesSpec.from_kJ_per_mol("NO3-", "aqueous", {"N": 1.0, "O": 3.0}, -111.25, -1),
    "SO4^2-": PourbaixSpeciesSpec.from_kJ_per_mol("SO4^2-", "aqueous", {"S": 1.0, "O": 4.0}, -744.53, -2),
}


def water_electrochemical_window_V(
    pH: float,
    *,
    temperature_K: float = 298.15,
    h2o_gibbs_eV: float = H2O_LIQUID_GIBBS_298_EV,
) -> Tuple[float, float]:
    """
    Return the liquid-water thermodynamic stability window `(E_HER, E_OER)` [V vs SHE] at `pH`:
      - HER (`2 H+ + 2 e- <-> H2`):  `E_HER = -(k_B T ln 10) * pH`
      - OER (`O2 + 4 H+ + 4 e- <-> 2 H2O`): `E_OER = |dG_f^0(H2O)| / 2 - (k_B T ln 10) * pH`.
    """
    ph = _check_finite(pH, "pH")
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    slope = KB_EV_PER_K * t_k * math.log(10.0)
    e_her = -slope * ph
    e_oer = 0.5 * abs(float(h2o_gibbs_eV)) - slope * ph
    return float(e_her), float(e_oer)


def evaluate_pourbaix_species_potential(
    species: PourbaixSpeciesSpec,
    pH: float,
    eh_V: float,
    *,
    temperature_K: float = 298.15,
    aqueous_activity_M: float = 1.0e-6,
    h2o_gibbs_eV: float = H2O_LIQUID_GIBBS_298_EV,
) -> float:
    """
    Exact `(O, H, e-)`-projected Pourbaix grand potential `Psi_S(pH, E_h)` [eV / formula unit]:

        Psi_S = mu_S(T, a_S) - n_O * dG_f^0(H2O)
                - (2 n_O - n_H) * (k_B T ln 10) * pH - (2 n_O - n_H + z_S) * E_h.
    """
    ph = _check_finite(pH, "pH")
    eh = _check_finite(eh_V, "eh_V")
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    act = _check_positive_finite(aqueous_activity_M, "aqueous_activity_M")

    mu_s = float(species.standard_gibbs_formation_eV)
    if species.phase_type == "aqueous":
        mu_s += KB_EV_PER_K * t_k * math.log(act)

    n_o = float(species.composition.get("O", 0.0))
    n_h = float(species.composition.get("H", 0.0))
    z_s = float(species.charge)
    nernst = KB_EV_PER_K * t_k * math.log(10.0)

    psi = mu_s - n_o * float(h2o_gibbs_eV) - (2.0 * n_o - n_h) * nernst * ph - (2.0 * n_o - n_h + z_s) * eh
    return float(psi)


@dataclass(frozen=True)
class PourbaixPointReport:
    """Multi-element Pourbaix stability evaluation for one query phase at `(pH, E_h)`."""

    phase_name: str
    pH: float
    eh_V: float
    energy_above_pourbaix_hull_meV_per_atom: float
    is_thermodynamically_stable: bool
    decomposition_products: Dict[str, float]
    dissolved_aqueous_products: Tuple[str, ...]
    within_water_stability_window: bool


def evaluate_pourbaix_stability_point(
    species_pool: Sequence[PourbaixSpeciesSpec],
    query_phase: str,
    pH: float,
    eh_V: float,
    *,
    temperature_K: float = 298.15,
    aqueous_activity_M: float = 1.0e-6,
    h2o_gibbs_eV: float = H2O_LIQUID_GIBBS_298_EV,
) -> PourbaixPointReport:
    """
    Evaluate the exact multi-element Pourbaix decomposition driving force `Delta G_pbx(pH, E_h)`
    [meV / non-(O,H) atom] of `query_phase` against all competing solids and aqueous ions in
    `species_pool` via convex-hull minimization over the non-(O, H) element simplex.
    """
    if not species_pool:
        raise ValueError("species_pool must be non-empty.")
    by_name = {s.name: s for s in species_pool}
    if query_phase not in by_name:
        raise ValueError(f"query_phase {query_phase!r} not found in species_pool.")

    entries: List[PhaseThermodynamicEntry] = []
    for sp in species_pool:
        non_oh = {el: float(cnt) for el, cnt in sp.composition.items() if el not in ("O", "H") and float(cnt) > 0.0}
        if not non_oh:
            continue
        psi = evaluate_pourbaix_species_potential(
            sp,
            pH,
            eh_V,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
            h2o_gibbs_eV=h2o_gibbs_eV,
        )
        entries.append(PhaseThermodynamicEntry(name=sp.name, composition=non_oh, energy_eV_per_fu=psi))

    rep = compute_convex_hull_stability(entries)
    pt = rep.point_by_name(query_phase)
    decomp = {str(k): float(v) for k, v in pt.decomposition_formula_coefficients.items() if abs(float(v)) > 1.0e-9}
    aq_prods = tuple(sorted(k for k in decomp if k in by_name and by_name[k].phase_type == "aqueous"))

    e_her, e_oer = water_electrochemical_window_V(pH, temperature_K=temperature_K, h2o_gibbs_eV=h2o_gibbs_eV)
    in_water = bool(e_her - 1.0e-6 <= eh_V <= e_oer + 1.0e-6)

    return PourbaixPointReport(
        phase_name=query_phase,
        pH=float(pH),
        eh_V=float(eh_V),
        energy_above_pourbaix_hull_meV_per_atom=float(pt.energy_above_hull_meV_per_atom),
        is_thermodynamically_stable=bool(pt.is_stable),
        decomposition_products=decomp,
        dissolved_aqueous_products=aq_prods,
        within_water_stability_window=in_water,
    )


@dataclass(frozen=True)
class SelectiveLeachingWindowReport:
    """Selective flux-washing / wet-etching pH window keeping target passive while dissolving flux."""

    target_phase: str
    flux_phase: str
    safe_pH_values: Tuple[float, ...]
    optimal_pH: Optional[float]
    optimal_eh_V: Optional[float]
    target_corrosion_at_optimum_meV_per_atom: Optional[float]
    flux_dissolution_at_optimum_meV_per_atom: Optional[float]
    has_selective_window: bool


def find_selective_leaching_window(
    species_pool: Sequence[PourbaixSpeciesSpec],
    target_phase: str,
    flux_phase: str,
    pH_values: Sequence[float],
    *,
    eh_V_for_pH_fn: Optional[object] = None,
    temperature_K: float = 298.15,
    aqueous_activity_M: float = 1.0e-6,
    max_target_corrosion_meV_per_atom: float = 50.0,
    min_flux_dissolution_meV_per_atom: float = 50.0,
) -> SelectiveLeachingWindowReport:
    """
    Scan `pH_values` (defaulting to aerated open-circuit water potential `E_OER(pH) - 0.35 V`)
    to find the selective washing pH window where `flux_phase` dissolves spontaneously while
    `target_phase` remains thermodynamically stable or within passive metastability limits.
    """
    if len(pH_values) == 0:
        raise ValueError("pH_values must be non-empty.")

    safe_phs: List[float] = []
    best_score = -math.inf
    best_ph: Optional[float] = None
    best_eh: Optional[float] = None
    best_tgt_e: Optional[float] = None
    best_flx_e: Optional[float] = None

    for ph in pH_values:
        ph_f = _check_finite(ph, "pH")
        if callable(eh_V_for_pH_fn):
            eh_f = float(eh_V_for_pH_fn(ph_f))
        else:
            _e_her, e_oer = water_electrochemical_window_V(ph_f, temperature_K=temperature_K)
            eh_f = e_oer - 0.35

        r_tgt = evaluate_pourbaix_stability_point(
            species_pool,
            target_phase,
            ph_f,
            eh_f,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
        )
        r_flx = evaluate_pourbaix_stability_point(
            species_pool,
            flux_phase,
            ph_f,
            eh_f,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
        )
        tgt_e = r_tgt.energy_above_pourbaix_hull_meV_per_atom
        flx_e = r_flx.energy_above_pourbaix_hull_meV_per_atom
        if tgt_e <= float(max_target_corrosion_meV_per_atom) and flx_e >= float(min_flux_dissolution_meV_per_atom):
            safe_phs.append(ph_f)
            score = flx_e - 2.0 * tgt_e
            if score > best_score:
                best_score = score
                best_ph = ph_f
                best_eh = eh_f
                best_tgt_e = tgt_e
                best_flx_e = flx_e

    return SelectiveLeachingWindowReport(
        target_phase=target_phase,
        flux_phase=flux_phase,
        safe_pH_values=tuple(safe_phs),
        optimal_pH=best_ph,
        optimal_eh_V=best_eh,
        target_corrosion_at_optimum_meV_per_atom=best_tgt_e,
        flux_dissolution_at_optimum_meV_per_atom=best_flx_e,
        has_selective_window=bool(safe_phs),
    )


__all__ = [
    "BUILTIN_AQUEOUS_IONS",
    "H2O_LIQUID_GIBBS_298_EV",
    "PourbaixPointReport",
    "PourbaixSpeciesSpec",
    "SelectiveLeachingWindowReport",
    "evaluate_pourbaix_species_potential",
    "evaluate_pourbaix_stability_point",
    "find_selective_leaching_window",
    "water_electrochemical_window_V",
]
