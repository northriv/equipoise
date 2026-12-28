# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Multi-element aqueous Pourbaix (pH-Eh) stability diagrams and selective flux-leaching / wet-
washing window discovery (Persson et al., PRB 85, 235438, 2012) in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import (
    KB_EV_PER_K,
    PhaseThermodynamicEntry,
    _solve_nonnegative_lp_simplex,
    compute_convex_hull_stability,
)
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
    entropy_298_eV_per_K: Optional[float] = None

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
        if self.entropy_298_eV_per_K is not None:
            _check_finite(self.entropy_298_eV_per_K, f"entropy_298_eV_per_K ({self.name})")
        if self.phase_type == "aqueous" and int(self.charge) == 0 and str(self.name).strip().endswith(("+", "-")):
            raise ValueError(
                f"Aqueous species {self.name!r} has ionic sign in its name but charge=0; pass explicit charge=."
            )

    @classmethod
    def from_kJ_per_mol(
        cls,
        name: str,
        phase_type: Literal["solid", "aqueous"],
        composition: Mapping[str, float],
        dgf_kJ_per_mol: float,
        charge: int = 0,
        entropy_J_per_mol_K: Optional[float] = None,
    ) -> "PourbaixSpeciesSpec":
        return cls(
            name=name,
            phase_type=phase_type,
            composition={str(k): float(v) for k, v in composition.items()},
            standard_gibbs_formation_eV=float(dgf_kJ_per_mol) * 1000.0 * EV_PER_J_MOL,
            charge=int(charge),
            entropy_298_eV_per_K=(
                float(entropy_J_per_mol_K) * EV_PER_J_MOL if entropy_J_per_mol_K is not None else None
            ),
        )


# Core NBS / Wagman et al. (1982) 298.15 K aqueous ion Gibbs formation energies [kJ/mol]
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
    "HZnO2-": PourbaixSpeciesSpec.from_kJ_per_mol("HZnO2-", "aqueous", {"Zn": 1.0, "O": 2.0, "H": 1.0}, -457.1, -1),
    "ZnO2^2-": PourbaixSpeciesSpec.from_kJ_per_mol("ZnO2^2-", "aqueous", {"Zn": 1.0, "O": 2.0}, -384.2, -2),
    "Al3+": PourbaixSpeciesSpec.from_kJ_per_mol("Al3+", "aqueous", {"Al": 1.0}, -485.0, +3),
    "AlO2-": PourbaixSpeciesSpec.from_kJ_per_mol("AlO2-", "aqueous", {"Al": 1.0, "O": 2.0}, -830.9, -1),
    "Cl-": PourbaixSpeciesSpec.from_kJ_per_mol("Cl-", "aqueous", {"Cl": 1.0}, -131.228, -1),
    "F-": PourbaixSpeciesSpec.from_kJ_per_mol("F-", "aqueous", {"F": 1.0}, -278.79, -1),
    "H2CO3_aq": PourbaixSpeciesSpec.from_kJ_per_mol("H2CO3_aq", "aqueous", {"C": 1.0, "O": 3.0, "H": 2.0}, -623.11, 0),
    "HCO3-": PourbaixSpeciesSpec.from_kJ_per_mol("HCO3-", "aqueous", {"C": 1.0, "O": 3.0, "H": 1.0}, -586.77, -1),
    "CO3^2-": PourbaixSpeciesSpec.from_kJ_per_mol("CO3^2-", "aqueous", {"C": 1.0, "O": 3.0}, -527.81, -2),
    "NO3-": PourbaixSpeciesSpec.from_kJ_per_mol("NO3-", "aqueous", {"N": 1.0, "O": 3.0}, -111.25, -1),
    "HSO4-": PourbaixSpeciesSpec.from_kJ_per_mol("HSO4-", "aqueous", {"S": 1.0, "O": 4.0, "H": 1.0}, -755.91, -1),
    "SO4^2-": PourbaixSpeciesSpec.from_kJ_per_mol("SO4^2-", "aqueous", {"S": 1.0, "O": 4.0}, -744.53, -2),
}

# Extended NBS / Wagman et al. (1982) 298.15 K aqueous ion catalog (lanthanides, 3d/4d/5d metals, fluxes)
EXTENDED_AQUEOUS_IONS: Dict[str, PourbaixSpeciesSpec] = {
    **BUILTIN_AQUEOUS_IONS,
    "Rb+": PourbaixSpeciesSpec.from_kJ_per_mol("Rb+", "aqueous", {"Rb": 1.0}, -283.98, +1),
    "Cs+": PourbaixSpeciesSpec.from_kJ_per_mol("Cs+", "aqueous", {"Cs": 1.0}, -292.02, +1),
    "Be2+": PourbaixSpeciesSpec.from_kJ_per_mol("Be2+", "aqueous", {"Be": 1.0}, -379.73, +2),
    "Sc3+": PourbaixSpeciesSpec.from_kJ_per_mol("Sc3+", "aqueous", {"Sc": 1.0}, -586.6, +3),
    "Y3+": PourbaixSpeciesSpec.from_kJ_per_mol("Y3+", "aqueous", {"Y": 1.0}, -693.8, +3),
    "Ce3+": PourbaixSpeciesSpec.from_kJ_per_mol("Ce3+", "aqueous", {"Ce": 1.0}, -672.0, +3),
    "Ce4+": PourbaixSpeciesSpec.from_kJ_per_mol("Ce4+", "aqueous", {"Ce": 1.0}, -503.8, +4),
    "Pr3+": PourbaixSpeciesSpec.from_kJ_per_mol("Pr3+", "aqueous", {"Pr": 1.0}, -679.1, +3),
    "Nd3+": PourbaixSpeciesSpec.from_kJ_per_mol("Nd3+", "aqueous", {"Nd": 1.0}, -671.6, +3),
    "Sm3+": PourbaixSpeciesSpec.from_kJ_per_mol("Sm3+", "aqueous", {"Sm": 1.0}, -666.5, +3),
    "Eu2+": PourbaixSpeciesSpec.from_kJ_per_mol("Eu2+", "aqueous", {"Eu": 1.0}, -540.2, +2),
    "Eu3+": PourbaixSpeciesSpec.from_kJ_per_mol("Eu3+", "aqueous", {"Eu": 1.0}, -574.0, +3),
    "Gd3+": PourbaixSpeciesSpec.from_kJ_per_mol("Gd3+", "aqueous", {"Gd": 1.0}, -661.1, +3),
    "Tb3+": PourbaixSpeciesSpec.from_kJ_per_mol("Tb3+", "aqueous", {"Tb": 1.0}, -651.9, +3),
    "Dy3+": PourbaixSpeciesSpec.from_kJ_per_mol("Dy3+", "aqueous", {"Dy": 1.0}, -665.3, +3),
    "Ho3+": PourbaixSpeciesSpec.from_kJ_per_mol("Ho3+", "aqueous", {"Ho": 1.0}, -673.6, +3),
    "Er3+": PourbaixSpeciesSpec.from_kJ_per_mol("Er3+", "aqueous", {"Er": 1.0}, -669.0, +3),
    "Tm3+": PourbaixSpeciesSpec.from_kJ_per_mol("Tm3+", "aqueous", {"Tm": 1.0}, -661.9, +3),
    "Yb3+": PourbaixSpeciesSpec.from_kJ_per_mol("Yb3+", "aqueous", {"Yb": 1.0}, -643.9, +3),
    "Lu3+": PourbaixSpeciesSpec.from_kJ_per_mol("Lu3+", "aqueous", {"Lu": 1.0}, -628.0, +3),
    "TiO2+": PourbaixSpeciesSpec.from_kJ_per_mol("TiO2+", "aqueous", {"Ti": 1.0, "O": 1.0}, -577.4, +2),
    "Mn2+": PourbaixSpeciesSpec.from_kJ_per_mol("Mn2+", "aqueous", {"Mn": 1.0}, -228.1, +2),
    "Co2+": PourbaixSpeciesSpec.from_kJ_per_mol("Co2+", "aqueous", {"Co": 1.0}, -54.4, +2),
    "Cu+": PourbaixSpeciesSpec.from_kJ_per_mol("Cu+", "aqueous", {"Cu": 1.0}, +49.98, +1),
    "AlO2-": PourbaixSpeciesSpec.from_kJ_per_mol("AlO2-", "aqueous", {"Al": 1.0, "O": 2.0}, -830.9, -1),
    "Sn2+": PourbaixSpeciesSpec.from_kJ_per_mol("Sn2+", "aqueous", {"Sn": 1.0}, -27.2, +2),
    "Sn(OH)6^2-": PourbaixSpeciesSpec.from_kJ_per_mol("Sn(OH)6^2-", "aqueous", {"Sn": 1.0, "O": 6.0, "H": 6.0}, -1296.2, -2),
    "Pb2+": PourbaixSpeciesSpec.from_kJ_per_mol("Pb2+", "aqueous", {"Pb": 1.0}, -24.43, +2),
    "HPbO2-": PourbaixSpeciesSpec.from_kJ_per_mol("HPbO2-", "aqueous", {"Pb": 1.0, "O": 2.0, "H": 1.0}, -338.42, -1),
    "PbO3^2-": PourbaixSpeciesSpec.from_kJ_per_mol("PbO3^2-", "aqueous", {"Pb": 1.0, "O": 3.0}, -277.6, -2),
    "Bi3+": PourbaixSpeciesSpec.from_kJ_per_mol("Bi3+", "aqueous", {"Bi": 1.0}, +82.8, +3),
    "BiO+": PourbaixSpeciesSpec.from_kJ_per_mol("BiO+", "aqueous", {"Bi": 1.0, "O": 1.0}, -146.0, +1),
    "Br-": PourbaixSpeciesSpec.from_kJ_per_mol("Br-", "aqueous", {"Br": 1.0}, -103.96, -1),
    "I-": PourbaixSpeciesSpec.from_kJ_per_mol("I-", "aqueous", {"I": 1.0}, -51.57, -1),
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
    if abs(t_k - 298.15) > 0.5 and abs(float(h2o_gibbs_eV) - H2O_LIQUID_GIBBS_298_EV) <= 1.0e-9:
        raise ValueError(
            f"water_electrochemical_window_V at temperature_K={t_k} K != 298.15 K requires explicit "
            "temperature-adjusted h2o_gibbs_eV; 298.15 K standard Gibbs energy cannot be reused at elevated T."
        )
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
    n_o = float(species.composition.get("O", 0.0))
    if abs(t_k - 298.15) > 0.5:
        if species.entropy_298_eV_per_K is None:
            raise ValueError(
                f"PourbaixSpeciesSpec {species.name!r} lacks entropy_298_eV_per_K required for "
                f"temperature_K={t_k} K != 298.15 K (298.15 K formation energies cannot be reused at elevated T)."
            )
        if n_o > 0.0 and abs(float(h2o_gibbs_eV) - H2O_LIQUID_GIBBS_298_EV) <= 1.0e-9:
            raise ValueError(
                f"evaluate_pourbaix_species_potential at temperature_K={t_k} K != 298.15 K requires "
                "explicit temperature-adjusted h2o_gibbs_eV for oxygen-bearing species."
            )
        mu_s -= (t_k - 298.15) * float(species.entropy_298_eV_per_K)
    if species.phase_type == "aqueous":
        mu_s += KB_EV_PER_K * t_k * math.log(act)

    n_h = float(species.composition.get("H", 0.0))
    z_s = float(species.charge)
    nernst = KB_EV_PER_K * t_k * math.log(10.0)

    psi = mu_s - n_o * float(h2o_gibbs_eV) - (2.0 * n_o - n_h) * nernst * ph - (2.0 * n_o - n_h + z_s) * eh
    return float(psi)


def _missing_aqueous_elements_for(
    species_pool: Sequence[PourbaixSpeciesSpec],
    phases: Sequence[PourbaixSpeciesSpec],
    available_ligand_elements: Sequence[str] = (),
) -> Tuple[str, ...]:
    """
    Return non-(O, H) elements of `phases` that cannot be dissolved into reachable aqueous species
    from `species_pool` (checking stoichiometric feasibility via non-negative LP so complexed ions
    such as `AX(aq)` with no available source of ligand `X` do not falsely satisfy coverage).

    `available_ligand_elements` lists non-(O, H) ligand elements (e.g. `("Cl",)`) supplied by the
    wash solution that may enter aqueous complexes or competing ligand-bearing solids.
    """
    lig_set = {str(el) for el in available_ligand_elements if str(el) not in ("O", "H")}
    missing: set[str] = set()
    aq_species = [sp for sp in species_pool if sp.phase_type == "aqueous"]

    for ph in phases:
        ph_els = {el: float(cnt) for el, cnt in ph.composition.items() if el not in ("O", "H") and float(cnt) > 0.0}
        if not ph_els:
            continue
        allowed_els = set(ph_els.keys()) | lig_set
        reachable_aq = [
            sp
            for sp in aq_species
            if (
                (sp_els := {el for el, cnt in sp.composition.items() if el not in ("O", "H") and float(cnt) > 0.0})
                and sp_els <= allowed_els
            )
        ]
        covered_els = {
            el
            for sp in reachable_aq
            for el, cnt in sp.composition.items()
            if el not in ("O", "H") and float(cnt) > 0.0
        }
        el_missing = set(ph_els.keys()) - covered_els
        if el_missing:
            missing.update(el_missing)
            continue

        # Verify stoichiometric aqueous dissolution feasibility:
        #   sum_k w_k * comp_non_OH(aq_k) - sum_{l in lig_set} s_l * e_l = comp_non_OH(ph),  w_k, s_l >= 0
        all_els = sorted(allowed_els)
        el_idx = {el: i for i, el in enumerate(all_els)}
        lig_list = sorted(lig_set)
        a_lp = np.zeros((len(all_els), len(reachable_aq) + len(lig_list)), dtype=np.float64)
        for j, sp in enumerate(reachable_aq):
            for el, cnt in sp.composition.items():
                if el in el_idx and float(cnt) > 0.0:
                    a_lp[el_idx[el], j] = float(cnt)
        for j, l_el in enumerate(lig_list):
            a_lp[el_idx[l_el], len(reachable_aq) + j] = -1.0
        b_lp = np.zeros(len(all_els), dtype=np.float64)
        for el, cnt in ph_els.items():
            b_lp[el_idx[el]] = cnt
        lp_res = _solve_nonnegative_lp_simplex(a_lp, b_lp, np.zeros(a_lp.shape[1], dtype=np.float64))
        if not lp_res.get("feasible", False):
            missing.update(ph_els.keys())

    return tuple(sorted(missing))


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
    solid_decomposition_products: Tuple[str, ...] = ()
    missing_aqueous_elements: Tuple[str, ...] = ()
    has_complete_aqueous_coverage: bool = True
    competing_hull_assemblage: Dict[str, float] = field(default_factory=dict)


def evaluate_pourbaix_stability_point(
    species_pool: Sequence[PourbaixSpeciesSpec],
    query_phase: str,
    pH: float,
    eh_V: float,
    *,
    temperature_K: float = 298.15,
    aqueous_activity_M: float = 1.0e-6,
    h2o_gibbs_eV: float = H2O_LIQUID_GIBBS_298_EV,
    available_ligand_elements: Sequence[str] = (),
    ligand_activities_M: Optional[Mapping[str, float]] = None,
) -> PourbaixPointReport:
    """
    Evaluate the exact multi-element Pourbaix decomposition driving force `Delta G_pbx(pH, E_h)`
    [meV / non-(O,H) atom] of `query_phase` against all competing solids and aqueous ions in
    `species_pool` via convex-hull minimization over the non-(O, H) element simplex.

    `available_ligand_elements` (e.g. `("Cl",)`) are drawn from the solution at the chemical potential
    of their most stable dissolved single-element species (e.g. `Cl-`) in `species_pool`, using
    `ligand_activities_M[el]` when provided or `aqueous_activity_M` otherwise. Energies are always
    normalized per non-`(O, H)` atom of `query_phase` (including any ligand atoms in `query_phase`).
    """
    if not species_pool:
        raise ValueError("species_pool must be non-empty.")
    by_name = {s.name: s for s in species_pool}
    if query_phase not in by_name:
        raise ValueError(f"query_phase {query_phase!r} not found in species_pool.")

    lig_set = {str(el) for el in available_ligand_elements if str(el) not in ("O", "H")}
    lig_acts: Dict[str, float] = {}
    if ligand_activities_M is not None:
        for k_l, v_l in ligand_activities_M.items():
            el_l = str(k_l)
            if el_l not in lig_set:
                raise ValueError(
                    f"ligand_activities_M key {el_l!r} must be declared in available_ligand_elements "
                    f"(got {sorted(lig_set)})."
                )
            lig_acts[el_l] = _check_positive_finite(v_l, f"ligand_activities_M[{el_l!r}]")

    entries: List[PhaseThermodynamicEntry] = []
    for sp in species_pool:
        non_oh = {el: float(cnt) for el, cnt in sp.composition.items() if el not in ("O", "H") and float(cnt) > 0.0}
        if not non_oh:
            continue
        act_use = aqueous_activity_M
        if sp.phase_type == "aqueous" and len(non_oh) == 1:
            sole_el = next(iter(non_oh))
            if sole_el in lig_acts:
                act_use = lig_acts[sole_el]
        psi = evaluate_pourbaix_species_potential(
            sp,
            pH,
            eh_V,
            temperature_K=temperature_K,
            aqueous_activity_M=act_use,
            h2o_gibbs_eV=h2o_gibbs_eV,
        )
        entries.append(PhaseThermodynamicEntry(name=sp.name, composition=non_oh, energy_eV_per_fu=psi))

    open_mu: Dict[str, float] = {}
    for el in available_ligand_elements:
        if el in ("O", "H"):
            continue
        src = [
            e.energy_eV_per_fu / e.composition[el]
            for e in entries
            if set(e.composition) == {el} and by_name[e.name].phase_type == "aqueous"
        ]
        if not src:
            raise ValueError(
                f"available_ligand_elements: species_pool holds no dissolved species of {el!r} alone "
                "(e.g. its free ion) that sets its chemical potential."
            )
        open_mu[el] = min(src)
    if open_mu and set(next(e for e in entries if e.name == query_phase).composition) <= set(open_mu):
        raise ValueError(f"{query_phase!r} holds only ligand elements {sorted(open_mu)}.")
    if open_mu:
        entries = [e for e in entries if not set(e.composition) <= set(open_mu)]
        entries = [
            PhaseThermodynamicEntry(
                name=e.name,
                composition={k: v for k, v in e.composition.items() if k not in open_mu},
                energy_eV_per_fu=e.energy_eV_per_fu - sum(open_mu[k] * v for k, v in e.composition.items() if k in open_mu),
            )
            for e in entries
        ]

    rep = compute_convex_hull_stability(entries)
    pt = rep.point_by_name(query_phase)
    # Energies stay per non-(O, H) atom of the query phase, ligand atoms included.
    q_non_oh = sum(float(v) for el, v in by_name[query_phase].composition.items() if el not in ("O", "H"))
    per_atom = float(next(e for e in entries if e.name == query_phase).atoms_per_fu) / q_non_oh
    decomp_raw = {str(k): float(v) for k, v in pt.decomposition_formula_coefficients.items() if abs(float(v)) > 1.0e-9}

    if pt.is_stable:
        competing_assemblage = dict(decomp_raw)
        decomp: Dict[str, float] = {}
        aq_prods: Tuple[str, ...] = ()
        sol_prods: Tuple[str, ...] = ()
    else:
        # Tie-breaking LP preferring maximum solid residue among iso-energetic hull assemblages
        # (prevents reporting 100% aqueous dissolution right on an exact solid/aqueous boundary).
        q_ent = next(e for e in entries if e.name == query_phase)
        all_els = sorted({el for e in entries for el in e.composition})
        el_idx = {el: i for i, el in enumerate(all_els)}
        a_tie = np.zeros((len(all_els), len(entries)), dtype=np.float64)
        c_tie = np.zeros(len(entries), dtype=np.float64)
        for j, ent in enumerate(entries):
            for el, cnt in ent.composition.items():
                a_tie[el_idx[el], j] = float(cnt)
            is_sol = 1.0 if (ent.name in by_name and by_name[ent.name].phase_type == "solid") else 0.0
            c_tie[j] = float(ent.energy_eV_per_fu) - 1.0e-10 * is_sol * float(ent.atoms_per_fu)
        b_tie = np.zeros(len(all_els), dtype=np.float64)
        for el, cnt in q_ent.composition.items():
            b_tie[el_idx[el]] = float(cnt)
        lp_tie = _solve_nonnegative_lp_simplex(a_tie, b_tie, c_tie)
        if lp_tie.get("feasible", False):
            w_tie = np.asarray(lp_tie["weights"], dtype=np.float64)
            e_tie = float(sum(w_tie[j] * float(entries[j].energy_eV_per_fu) for j in range(len(entries))))
            e_hull_fu = float(q_ent.energy_eV_per_fu) - (float(pt.energy_above_pourbaix_hull_meV_per_atom if hasattr(pt, "energy_above_pourbaix_hull_meV_per_atom") else pt.energy_above_hull_meV_per_atom) / 1000.0) * float(q_ent.atoms_per_fu)
            if e_tie <= e_hull_fu + 1.0e-7 * max(1.0, float(q_ent.atoms_per_fu)):
                decomp = {
                    entries[j].name: float(w_tie[j])
                    for j in range(len(entries))
                    if float(w_tie[j]) > 1.0e-9
                }
            else:
                decomp = dict(decomp_raw)
        else:
            decomp = dict(decomp_raw)
        competing_assemblage = dict(decomp)
        aq_prods = tuple(sorted(k for k in decomp if k in by_name and by_name[k].phase_type == "aqueous"))
        sol_prods = tuple(sorted(k for k in decomp if k in by_name and by_name[k].phase_type == "solid"))

    missing_aq = _missing_aqueous_elements_for(
        species_pool,
        [by_name[query_phase]],
        available_ligand_elements=available_ligand_elements,
    )
    # Amphoteric elements require anionic aqueous species at high pH (pH >= 11) for complete coverage (FS-10 / V12-12)
    _amphoteric = {"Al", "Zn", "Sn", "Pb", "Ga", "Be", "Cr"}
    has_full_cov = len(missing_aq) == 0
    if has_full_cov and float(pH) >= 11.0:
        q_els = {el for el, cnt in by_name[query_phase].composition.items() if el in _amphoteric and float(cnt) > 0.0}
        for el in q_els:
            has_anion = any(
                sp.phase_type == "aqueous" and int(sp.charge) < 0 and float(sp.composition.get(el, 0.0)) > 0.0
                for sp in species_pool
            )
            if not has_anion:
                has_full_cov = False
                break

    e_her, e_oer = water_electrochemical_window_V(pH, temperature_K=temperature_K, h2o_gibbs_eV=h2o_gibbs_eV)
    in_water = bool(e_her - 1.0e-6 <= eh_V <= e_oer + 1.0e-6)

    return PourbaixPointReport(
        phase_name=query_phase,
        pH=float(pH),
        eh_V=float(eh_V),
        energy_above_pourbaix_hull_meV_per_atom=float(pt.energy_above_hull_meV_per_atom) * per_atom,
        is_thermodynamically_stable=bool(pt.is_stable),
        decomposition_products=decomp,
        dissolved_aqueous_products=aq_prods,
        within_water_stability_window=in_water,
        solid_decomposition_products=sol_prods,
        missing_aqueous_elements=missing_aq,
        has_complete_aqueous_coverage=has_full_cov,
        competing_hull_assemblage=competing_assemblage,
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
    status: str = "no_selective_window"  # "selective_window_found", "no_selective_window", "unknown"
    missing_aqueous_elements: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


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
    include_builtin_aqueous_ions: bool = False,
    h2o_gibbs_eV: float = H2O_LIQUID_GIBBS_298_EV,
    available_ligand_elements: Sequence[str] = (),
    ligand_activities_M: Optional[Mapping[str, float]] = None,
) -> SelectiveLeachingWindowReport:
    """
    Scan `pH_values` (defaulting to aerated open-circuit water potential `E_OER(pH) - 0.35 V`)
    to find the selective washing pH window where `flux_phase` dissolves completely into aqueous
    species (without precipitating secondary insoluble solids) while `target_phase` remains
    thermodynamically stable or within passive metastability limits.

    `available_ligand_elements` (e.g. `("Cl",)`) declares open aqueous ligand elements supplied by
    the wash solution; their chemical potentials are set by their free dissolved species in
    `species_pool` (at `ligand_activities_M[el]` if provided, else `aqueous_activity_M`), and both
    dissolved complexes and competing ligand-bearing passivating solids (e.g. `AgCl`) are included.
    If any non-`(O, H)` element of `target_phase` or `flux_phase` has no aqueous species in the
    pool, raises `ValueError` rather than falsely treating the missing element as immune to dissolution.
    """
    if len(pH_values) == 0:
        raise ValueError("pH_values must be non-empty.")
    if not species_pool:
        raise ValueError("species_pool must be non-empty.")
    if eh_V_for_pH_fn is not None and not callable(eh_V_for_pH_fn):
        raise TypeError(f"eh_V_for_pH_fn must be callable or None, got {type(eh_V_for_pH_fn).__name__}.")

    pool: List[PourbaixSpeciesSpec] = list(species_pool)
    by_name = {s.name: s for s in pool}
    if target_phase not in by_name:
        raise ValueError(f"target_phase {target_phase!r} not found in species_pool.")
    if flux_phase not in by_name:
        raise ValueError(f"flux_phase {flux_phase!r} not found in species_pool.")

    if include_builtin_aqueous_ions:
        req_els = {
            el
            for sp in (by_name[target_phase], by_name[flux_phase])
            for el, cnt in sp.composition.items()
            if el not in ("O", "H") and float(cnt) > 0.0
        }
        for nm, ion in EXTENDED_AQUEOUS_IONS.items():
            if nm in by_name:
                continue
            ion_els = {el for el, cnt in ion.composition.items() if el not in ("O", "H") and float(cnt) > 0.0}
            if ion_els and ion_els <= (req_els | {str(el) for el in available_ligand_elements}):
                pool.append(ion)
                by_name[nm] = ion

    missing_aq = _missing_aqueous_elements_for(
        pool,
        [by_name[target_phase], by_name[flux_phase]],
        available_ligand_elements=available_ligand_elements,
    )
    if missing_aq:
        raise ValueError(
            f"Missing aqueous ion species in species_pool for element(s) {list(missing_aq)}; "
            "selective leaching stability cannot be evaluated without dissolved ion data "
            "(add aqueous species for those elements or pass include_builtin_aqueous_ions=True)."
        )

    # Competing solids may hold ligand taken from the solution (e.g. AgCl on silver): keep the free ligand species.
    lig_els = {str(el) for el in available_ligand_elements} - {"O", "H"}
    solid_pool = [
        sp
        for sp in pool
        if sp.phase_type == "solid" or (lig_els and {el for el in sp.composition if el not in ("O", "H")} <= lig_els)
    ]
    safe_phs: List[float] = []
    incomplete_cov_phs: List[float] = []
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
            _e_her, e_oer = water_electrochemical_window_V(
                ph_f, temperature_K=temperature_K, h2o_gibbs_eV=h2o_gibbs_eV
            )
            eh_f = e_oer - 0.35

        r_tgt = evaluate_pourbaix_stability_point(
            pool,
            target_phase,
            ph_f,
            eh_f,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
            h2o_gibbs_eV=h2o_gibbs_eV,
            available_ligand_elements=available_ligand_elements,
            ligand_activities_M=ligand_activities_M,
        )
        r_flx = evaluate_pourbaix_stability_point(
            pool,
            flux_phase,
            ph_f,
            eh_f,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
            h2o_gibbs_eV=h2o_gibbs_eV,
            available_ligand_elements=available_ligand_elements,
            ligand_activities_M=ligand_activities_M,
        )
        # Flux is genuinely dissolved ONLY if its equilibrium hull products are 100% aqueous
        # (no secondary insoluble solid precipitate such as Sn -> SnO2(s))
        if r_flx.solid_decomposition_products or not r_flx.dissolved_aqueous_products:
            continue

        # Net solid-to-aqueous dissolution driving force relative to the most stable competing solid
        # assemblage at the flux composition (g_best_solid - g_best_aq)
        r_flx_solids_only = evaluate_pourbaix_stability_point(
            solid_pool,
            flux_phase,
            ph_f,
            eh_f,
            temperature_K=temperature_K,
            aqueous_activity_M=aqueous_activity_M,
            h2o_gibbs_eV=h2o_gibbs_eV,
            available_ligand_elements=available_ligand_elements,
            ligand_activities_M=ligand_activities_M,
        )
        net_flx_aq_e = (
            r_flx.energy_above_pourbaix_hull_meV_per_atom
            - r_flx_solids_only.energy_above_pourbaix_hull_meV_per_atom
        )

        tgt_e = r_tgt.energy_above_pourbaix_hull_meV_per_atom
        if not r_tgt.has_complete_aqueous_coverage:
            incomplete_cov_phs.append(ph_f)
        if tgt_e <= float(max_target_corrosion_meV_per_atom) and net_flx_aq_e >= float(
            min_flux_dissolution_meV_per_atom
        ):
            safe_phs.append(ph_f)
            score = net_flx_aq_e - 2.0 * tgt_e
            if score > best_score:
                best_score = score
                best_ph = ph_f
                best_eh = eh_f
                best_tgt_e = tgt_e
                best_flx_e = float(net_flx_aq_e)

    warnings_list: List[str] = []
    if incomplete_cov_phs:
        warnings_list.append(
            f"Incomplete aqueous species coverage for target {target_phase!r} at pH={incomplete_cov_phs} "
            "(e.g., missing alkaline anionic species for amphoteric elements at pH >= 11); "
            "apparent target stability at those pH values may be overstated."
        )

    return SelectiveLeachingWindowReport(
        target_phase=target_phase,
        flux_phase=flux_phase,
        safe_pH_values=tuple(safe_phs),
        optimal_pH=best_ph,
        optimal_eh_V=best_eh,
        target_corrosion_at_optimum_meV_per_atom=best_tgt_e,
        flux_dissolution_at_optimum_meV_per_atom=best_flx_e,
        has_selective_window=bool(safe_phs),
        status=("selective_window_found" if safe_phs else "no_selective_window"),
        missing_aqueous_elements=(),
        warnings=tuple(warnings_list),
    )


__all__ = [
    "BUILTIN_AQUEOUS_IONS",
    "EXTENDED_AQUEOUS_IONS",
    "H2O_LIQUID_GIBBS_298_EV",
    "PourbaixPointReport",
    "PourbaixSpeciesSpec",
    "SelectiveLeachingWindowReport",
    "evaluate_pourbaix_species_potential",
    "evaluate_pourbaix_stability_point",
    "find_selective_leaching_window",
    "water_electrochemical_window_V",
]
