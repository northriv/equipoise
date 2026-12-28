# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Crucible, sealed-ampoule, and substrate chemical compatibility auditing (thermal margin,
atmosphere oxidation including volatile PtO2(g) loss, open-O2 interfacial corrosion via
convex-hull tie-lines, missing-data coverage guards, and equilibrium impurity leaching) plus
exact thick-wall Lamé hoop-stress burst safety for fused-silica ampoules in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .phase_stability import (
    KB_EV_PER_K,
    PhaseThermodynamicEntry,
    _solve_nonnegative_lp_simplex,
    compute_convex_hull_stability,
    compute_grand_potential_hull_stability,
    ideal_diatomic_gas_delta_mu_eV,
)
from .solid_state_synthesis import (
    PhaseLike,
    SynthesisPhaseSpec,
    build_temperature_hull_entries,
    evaluate_interfacial_pair_reaction,
)
from .units import R_GAS_J_PER_MOL_K
from .vapor_growth import R_BAR_CM3_PER_MOL_K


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
class ContainerMaterialSpec:
    """Thermophysical & service-limit specification of a crucible, ampoule, or substrate material."""

    name: str
    composition: Dict[str, float]
    melting_point_K: float
    max_service_temp_air_K: float
    max_service_temp_inert_K: float
    formation_enthalpy_298_eV_per_fu: float = 0.0
    entropy_298_eV_per_fu_K: float = 0.0
    tensile_strength_MPa: Optional[float] = None
    oxidizes_in_air: bool = False

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("ContainerMaterialSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"ContainerMaterialSpec {self.name!r} requires positive finite composition counts.")
        tm = _check_positive_finite(self.melting_point_K, f"melting_point_K ({self.name})")
        t_air = _check_positive_finite(self.max_service_temp_air_K, f"max_service_temp_air_K ({self.name})")
        t_inert = _check_positive_finite(self.max_service_temp_inert_K, f"max_service_temp_inert_K ({self.name})")
        if t_air > tm + 1.0e-9 or t_inert > tm + 1.0e-9:
            raise ValueError(
                f"ContainerMaterialSpec {self.name!r} service limits (air={t_air} K, inert={t_inert} K) "
                f"cannot exceed melting_point_K ({tm} K)."
            )
        _check_finite(self.formation_enthalpy_298_eV_per_fu, f"formation_enthalpy_298_eV_per_fu ({self.name})")
        _check_finite(self.entropy_298_eV_per_fu_K, f"entropy_298_eV_per_fu_K ({self.name})")
        if self.tensile_strength_MPa is not None:
            _check_positive_finite(self.tensile_strength_MPa, f"tensile_strength_MPa ({self.name})")

    def to_synthesis_phase(self) -> SynthesisPhaseSpec:
        return SynthesisPhaseSpec(
            name=self.name,
            composition=dict(self.composition),
            energy_eV_per_fu=self.formation_enthalpy_298_eV_per_fu,
            entropy_eV_per_fu_K=self.entropy_298_eV_per_fu_K,
        )


# Standard crucible / ampoule / substrate catalog (CRC Handbook / NIST-JANAF)
BUILTIN_CONTAINERS: Dict[str, ContainerMaterialSpec] = {
    "Au": ContainerMaterialSpec("Au", {"Au": 1.0}, 1337.33, 1290.0, 1290.0, 0.0, 4.918e-4),
    "Pt": ContainerMaterialSpec("Pt", {"Pt": 1.0}, 2041.4, 1950.0, 1950.0, 0.0, 4.315e-4),
    "Ag": ContainerMaterialSpec("Ag", {"Ag": 1.0}, 1234.93, 1180.0, 1180.0, 0.0, 42.55 / 96485.33212),
    "Al2O3": ContainerMaterialSpec("Al2O3", {"Al": 2.0, "O": 3.0}, 2345.0, 2073.0, 2173.0, -17.368, 5.278e-4),
    "MgO": ContainerMaterialSpec("MgO", {"Mg": 1.0, "O": 1.0}, 3125.0, 2473.0, 2573.0, -6.235, 2.793e-4),
    "ZrO2": ContainerMaterialSpec("ZrO2", {"Zr": 1.0, "O": 2.0}, 2988.0, 2373.0, 2473.0, -11.407, 5.220e-4),
    "SiO2_quartz": ContainerMaterialSpec(
        "SiO2_quartz", {"Si": 1.0, "O": 2.0}, 1996.0, 1473.0, 1473.0, -9.439, 4.300e-4, tensile_strength_MPa=48.0
    ),
    "BN": ContainerMaterialSpec(
        "BN", {"B": 1.0, "N": 1.0}, 3246.0, 1123.0, 2273.0, -2.637, 1.534e-4, oxidizes_in_air=True
    ),
    "C_graphite": ContainerMaterialSpec(
        "C_graphite", {"C": 1.0}, 3915.0, 723.0, 2800.0, 0.0, 5.95e-5, oxidizes_in_air=True
    ),
    "Ta": ContainerMaterialSpec(
        "Ta", {"Ta": 1.0}, 3290.0, 673.0, 2400.0, 0.0, 4.30e-4, oxidizes_in_air=True
    ),
}

# Built-in reference oxidation products for metallic/non-oxide containers (NIST-JANAF 298 K)
_BUILTIN_CONTAINER_OXIDES: Dict[str, SynthesisPhaseSpec] = {
    "Ta": SynthesisPhaseSpec("Ta2O5", {"Ta": 2.0, "O": 5.0}, -21.206, 1.482e-3),
    "Ag": SynthesisPhaseSpec("Ag2O", {"Ag": 2.0, "O": 1.0}, -31050.0 / 96485.33212, 121.3 / 96485.33212),
    "C_graphite": SynthesisPhaseSpec("CO2_ref", {"C": 1.0, "O": 2.0}, -4.078, 2.216e-3),
}


def evaluate_pt_volatile_oxide_pressure_bar(temperature_K: float, p_o2_bar: float) -> float:
    """
    Equilibrium vapor pressure `p(PtO2(g))` [bar] over metallic Pt in O2 atmosphere:
    `Pt(s) + O2(g) <-> PtO2(g)`, `Delta G^0(T) = 164400 - 3.9 * T` [J/mol]
    (Alcock & Hooper, Proc. R. Soc. London, Ser. A 254, 551, 1960: `p = 1.60 * 10^(-8585/T) * p_O2`).
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    po2 = _check_finite(p_o2_bar, "p_o2_bar")
    if po2 <= 0.0:
        return 0.0
    dg_j = 164400.0 - 3.9 * t_k
    return float(po2 * math.exp(max(-700.0, min(700.0, -dg_j / (R_GAS_J_PER_MOL_K * t_k)))))


@dataclass(frozen=True)
class ContainerAuditResult:
    """Comprehensive thermal, atmospheric, interfacial corrosion, and contamination audit."""

    container_name: str
    sample_phase: str
    temperature_K: float
    p_o2_bar: float
    service_limit_K: float
    thermal_margin_K: float
    interfacial_attack_meV_per_atom: float
    corrosion_products: Tuple[str, ...]
    equilibrium_impurity_ppm: Optional[float]
    status: str  # "safe", "caution", "unknown", "incompatible"
    warnings: Tuple[str, ...]
    has_reaction_product_data: bool = True
    volatile_oxide_pressure_bar: Optional[float] = None


def audit_container_compatibility(
    container: ContainerMaterialSpec | str,
    sample_phase: str,
    phase_pool: Sequence[PhaseLike],
    temperature_K: float,
    *,
    p_o2_bar: float = 0.21,
    open_chemical_potentials_eV: Optional[Mapping[str, float]] = None,
    impurity_substitution_enthalpy_eV: Optional[float] = None,
    impurity_site_multiplicity: float = 1.0,
    corrosion_caution_meV_per_atom: float = 20.0,
    corrosion_fail_meV_per_atom: float = 75.0,
    energy_convention: str = "auto",
) -> ContainerAuditResult:
    """
    Audit a crucible, ampoule, or substrate material against `sample_phase` at `(T, p_O2)`:
      1. Thermal margin vs air/inert service limit.
      2. Atmosphere oxidation risk (graphite, BN, Ta bulk oxidation & volatile PtO2(g) loss).
      3. Open-`p_O2` pairwise interfacial corrosion driving force against all corrosion products
         in `phase_pool` (explicitly flagging `status="unknown"` when no cross-element reaction
         products exist in `phase_pool`).
      4. Optional dilute equilibrium container-cation leaching concentration [ppm].
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    po2 = _check_finite(p_o2_bar, "p_o2_bar")
    if po2 < 0.0:
        raise ValueError("p_o2_bar must be non-negative.")

    if isinstance(container, str):
        if container not in BUILTIN_CONTAINERS:
            raise ValueError(f"Unknown builtin container {container!r}; available: {sorted(BUILTIN_CONTAINERS)}.")
        cont = BUILTIN_CONTAINERS[container]
    else:
        cont = container

    is_oxidizing = po2 > 1.0e-5
    t_limit = min(
        float(cont.melting_point_K),
        float(cont.max_service_temp_air_K if is_oxidizing else cont.max_service_temp_inert_K),
    )
    margin_k = float(t_limit - t_k)

    warnings: List[str] = []
    if margin_k < 0.0:
        warnings.append(f"Temperature {t_k:.1f} K exceeds {cont.name} service limit {t_limit:.1f} K.")
    elif margin_k < 50.0:
        warnings.append(f"Tight thermal margin ({margin_k:.1f} K) below {cont.name} limit {t_limit:.1f} K.")
    if is_oxidizing and cont.oxidizes_in_air and t_k > cont.max_service_temp_air_K:
        warnings.append(f"{cont.name} oxidizes rapidly in oxidizing atmosphere (p_O2={po2:.2e} bar).")

    # Volatile PtO2(g) oxidative loss audit (Alcock & Hooper 1960)
    p_vol_oxide: Optional[float] = None
    if cont.name == "Pt" and po2 > 0.0:
        p_vol_oxide = evaluate_pt_volatile_oxide_pressure_bar(t_k, po2)
        if p_vol_oxide >= 1.0e-4:
            warnings.append(
                f"Severe oxidative PtO2(g) volatilization at T={t_k:.1f} K, p_O2={po2:.2e} bar "
                f"(p_PtO2={p_vol_oxide:.2e} bar)."
            )
        elif p_vol_oxide >= 1.0e-6:
            warnings.append(
                f"Noticeable oxidative PtO2(g) mass loss at T={t_k:.1f} K, p_O2={po2:.2e} bar "
                f"(p_PtO2={p_vol_oxide:.2e} bar)."
            )

    conv = str(energy_convention).strip().lower()
    if conv not in ("auto", "enthalpy_298", "gibbs_formation_t"):
        raise ValueError(
            f"energy_convention must be 'auto', 'enthalpy_298', or 'gibbs_formation_T'; got {energy_convention!r}."
        )
    user_has_entropy = any(abs(float(getattr(p, "entropy_eV_per_fu_K", 0.0))) > 1.0e-12 for p in phase_pool)
    pure_enthalpy_only = (conv == "enthalpy_298") and not user_has_entropy
    use_h_s_conv = ((conv == "enthalpy_298") and user_has_entropy) or (conv == "auto" and user_has_entropy)
    user_zero_entropy_names = {
        str(p.name)
        for p in phase_pool
        if abs(float(getattr(p, "entropy_eV_per_fu_K", 0.0))) <= 1.0e-12
    }
    if user_has_entropy and user_zero_entropy_names:
        missing_s_sorted = sorted(user_zero_entropy_names)
        warnings.append(
            f"Mixed entropy convention in phase_pool: phase(s) {missing_s_sorted} have zero entropy "
            "while other phases carry finite entropy_eV_per_fu_K; omitting -T*S for those phases "
            "biases reaction driving forces at elevated temperature."
        )
    entries = build_temperature_hull_entries(phase_pool, t_k)
    names = {e.name for e in entries}
    if sample_phase not in names:
        raise ValueError(f"sample_phase {sample_phase!r} not found in phase_pool.")

    # Elemental 298 K standard entropies [eV / (atom K)] for Delta G_f^0(T) container conversion
    _el_s298_ev_k = {
        "Al": 28.30 / 96485.33212,
        "Mg": 32.67 / 96485.33212,
        "Zr": 39.00 / 96485.33212,
        "Si": 18.81 / 96485.33212,
        "B": 5.90 / 96485.33212,
        "N": (191.61 * 0.5) / 96485.33212,
        "O": (205.15 * 0.5) / 96485.33212,
        "Au": 47.45 / 96485.33212,
        "Pt": 41.63 / 96485.33212,
        "Ag": 42.55 / 96485.33212,
        "Ta": 41.51 / 96485.33212,
        "C": 5.74 / 96485.33212,
    }

    def _container_gibbs(spec: SynthesisPhaseSpec) -> float:
        if pure_enthalpy_only:
            return float(spec.energy_eV_per_fu)
        if use_h_s_conv:
            return spec.gibbs_eV_per_fu(t_k)
        # Delta G_f^0(T) = dH_f,298 - T * (S_298 - sum_el n_el * S_el,298)
        if len(spec.composition) == 1 and abs(spec.energy_eV_per_fu) <= 1.0e-12:
            return 0.0
        s_el_sum = sum(float(cnt) * _el_s298_ev_k.get(el, 0.0) for el, cnt in spec.composition.items())
        return float(spec.energy_eV_per_fu - t_k * (spec.entropy_eV_per_fu_K - s_el_sum))

    builtin_added_names: set[str] = set()
    if cont.name not in names:
        entries.append(
            PhaseThermodynamicEntry(
                name=cont.name,
                composition=dict(cont.composition),
                energy_eV_per_fu=_container_gibbs(cont.to_synthesis_phase()),
            )
        )
        names.add(cont.name)
        builtin_added_names.add(cont.name)

    # Add built-in container oxidation product when O2 is present and not already provided
    if po2 > 0.0 and cont.name in _BUILTIN_CONTAINER_OXIDES:
        ox_spec = _BUILTIN_CONTAINER_OXIDES[cont.name]
        if ox_spec.name not in names:
            entries.append(
                PhaseThermodynamicEntry(
                    name=ox_spec.name,
                    composition=dict(ox_spec.composition),
                    energy_eV_per_fu=_container_gibbs(ox_spec),
                )
            )
            names.add(ox_spec.name)
            builtin_added_names.add(ox_spec.name)

    if conv == "auto" and not user_has_entropy and builtin_added_names:
        warnings.append(
            f"energy_convention='auto' with zero-entropy phase_pool assumes user energies are "
            f"formation Gibbs energies Delta G_f^0(T) to match built-in {sorted(builtin_added_names)} "
            f"at T={t_k:.1f} K; if phase_pool contains 298 K enthalpies, pass "
            "energy_convention='enthalpy_298' or supply phase entropies (entropy_eV_per_fu_K)."
        )

    by_name = {e.name: e for e in entries}
    sample_entry = by_name[sample_phase]
    cont_entry = by_name[cont.name]

    # Couple p_o2_bar into open oxygen chemical potential only when non-pure-O phases contain O
    eff_open_mu: Dict[str, float] = {
        str(k): _check_finite(v, f"open_mu[{k}]") for k, v in (open_chemical_potentials_eV or {}).items()
    }
    non_pure_o_entries = [e for e in entries if set(e.composition.keys()) != {"O"}]
    any_condensed_has_o = any(float(e.composition.get("O", 0.0)) > 0.0 for e in non_pure_o_entries)
    cont_non_o = {el for el, cnt in cont_entry.composition.items() if el != "O" and float(cnt) > 0.0}
    samp_non_o = {el for el, cnt in sample_entry.composition.items() if el != "O" and float(cnt) > 0.0}
    if po2 > 0.0 and "O" not in eff_open_mu and any_condensed_has_o and cont_non_o and samp_non_o:
        pure_o_entries = [
            e for e in entries if set(e.composition.keys()) == {"O"} and float(e.composition["O"]) > 0.0
        ]
        if pure_o_entries:
            o_mu_candidates: List[float] = []
            for e in pure_o_entries:
                mu_e = float(e.energy_eV_per_fu) / float(e.composition["O"])
                if conv == "enthalpy_298" and e.name in user_zero_entropy_names:
                    # 298.15 K enthalpy-only O2 entry lacks -T*S_298(O2); apply standard O2 gas entropy.
                    mu_e -= 0.5 * t_k * (205.15 / 96485.33212)
                    warnings.append(
                        f"Pure-oxygen phase {e.name!r} in phase_pool has zero entropy under "
                        "energy_convention='enthalpy_298'; applying standard S_298(O2)=205.15 J/(mol K) "
                        "to mu_O."
                    )
                o_mu_candidates.append(mu_e)
            mu_o_1bar = min(o_mu_candidates)
            eff_open_mu["O"] = float(mu_o_1bar + 0.5 * KB_EV_PER_K * t_k * math.log(po2))
        elif conv == "enthalpy_298" or use_h_s_conv:
            # 298.15 K enthalpy-entropy reference: H_298(O2) = 0, S_298(O2) = 205.15 J/(mol K)
            eff_open_mu["O"] = float(0.5 * (-t_k * (205.15 / 96485.33212) + KB_EV_PER_K * t_k * math.log(po2)))
        else:
            eff_open_mu["O"] = float(0.5 * KB_EV_PER_K * t_k * math.log(po2))

    # Drop open elements that do not appear in any conserved-atom phase (FH-1 / V12-11)
    hull_entries = [
        e
        for e in entries
        if sum(float(v) for el, v in e.composition.items() if el not in eff_open_mu and float(v) > 0.0) > 0.0
    ]
    present_els_in_hull = {el for e in hull_entries for el, v in e.composition.items() if float(v) > 0.0}
    eff_open_mu = {el: mu for el, mu in eff_open_mu.items() if el in present_els_in_hull}

    # Check whether phase_pool actually provides formable cross-element reaction products
    # on conserved (non-open) elements via exact non-negative LP stoichiometric balance.
    open_els_set = set(eff_open_mu.keys())
    cont_cons = {el for el, cnt in cont_entry.composition.items() if el not in open_els_set and float(cnt) > 0.0}
    samp_cons = {el for el, cnt in sample_entry.composition.items() if el not in open_els_set and float(cnt) > 0.0}
    if cont_cons and samp_cons and not (cont_cons == samp_cons):
        sym_diff = cont_cons ^ samp_cons
        all_cons_els = sorted(
            {el for e in hull_entries for el, cnt in e.composition.items() if el not in open_els_set and float(cnt) > 0.0}
        )
        el_idx_c = {el: i for i, el in enumerate(all_cons_els)}
        n_el_c = len(all_cons_els)
        v_cont = np.zeros(n_el_c, dtype=np.float64)
        v_samp = np.zeros(n_el_c, dtype=np.float64)
        for el, cnt in cont_entry.composition.items():
            if el in el_idx_c and float(cnt) > 0.0:
                v_cont[el_idx_c[el]] = float(cnt)
        for el, cnt in sample_entry.composition.items():
            if el in el_idx_c and float(cnt) > 0.0:
                v_samp[el_idx_c[el]] = float(cnt)

        has_cross_data = False
        for ent in hull_entries:
            if ent.name in (cont.name, sample_phase):
                continue
            els_p = {el for el, cnt in ent.composition.items() if el not in open_els_set and float(cnt) > 0.0}
            if not ((els_p & cont_cons) and (els_p & samp_cons) and (els_p & sym_diff)):
                continue
            # Test whether `ent` can form with positive coefficient (w_P = 1) from a*cont + b*sample:
            #   a * comp(cont) + b * comp(sample) - sum_{j != cont, sample, ent} w_j * comp(j) = comp(ent)
            others = [e for e in hull_entries if e.name not in (cont.name, sample_phase, ent.name)]
            a_lp = np.zeros((n_el_c, 2 + len(others)), dtype=np.float64)
            a_lp[:, 0] = v_cont
            a_lp[:, 1] = v_samp
            for j, oe in enumerate(others):
                for el, cnt in oe.composition.items():
                    if el in el_idx_c and float(cnt) > 0.0:
                        a_lp[el_idx_c[el], 2 + j] = -float(cnt)
            b_lp = np.zeros(n_el_c, dtype=np.float64)
            for el, cnt in ent.composition.items():
                if el in el_idx_c and float(cnt) > 0.0:
                    b_lp[el_idx_c[el]] = float(cnt)
            # Maximize t <= 1 with container and sample amounts >= t: t > 0 iff some balance consumes both (V19-10).
            a_t = np.zeros((n_el_c + 1, a_lp.shape[1] + 2), dtype=np.float64)
            a_t[:n_el_c, :-2] = a_lp
            a_t[:n_el_c, -2] = v_cont + v_samp
            a_t[n_el_c, -2:] = 1.0
            lp_res = _solve_nonnegative_lp_simplex(
                a_t,
                np.append(b_lp, 1.0),
                np.append(np.zeros(a_lp.shape[1], dtype=np.float64), [-1.0, 0.0]),
            )
            if lp_res.get("feasible", False) and float(lp_res["weights"][-2]) > 1.0e-9:
                has_cross_data = True
                break
    else:
        has_cross_data = True

    if not has_cross_data:
        warnings.append(
            f"No candidate container-sample reaction products in phase_pool combining container "
            f"{sorted(cont_non_o)} and sample {sorted(samp_non_o)} elements; interfacial compatibility is unknown."
        )

    # Evaluate isolated atmospheric stability of container and sample at eff_open_mu
    if eff_open_mu:
        rep_atm = compute_grand_potential_hull_stability(hull_entries, open_chemical_potentials_eV=eff_open_mu)
    else:
        rep_atm = compute_convex_hull_stability(hull_entries)

    pt_cont_atm = rep_atm.point_by_name(cont.name)
    pt_samp_atm = rep_atm.point_by_name(sample_phase)
    cont_atm_attack_mev = -float(pt_cont_atm.energy_above_hull_meV_per_atom)
    cont_atm_prods = tuple(
        sorted(
            str(k)
            for k, v in pt_cont_atm.decomposition_formula_coefficients.items()
            if k != cont.name and abs(float(v)) > 1.0e-9
        )
    )
    if cont_atm_attack_mev < -1.0:
        warnings.append(
            f"{cont.name} is thermodynamically unstable in atmosphere p_O2={po2:.2e} bar "
            f"({cont_atm_attack_mev:.1f} meV/atom -> {cont_atm_prods})."
        )

    # If sample itself is unstable in atmosphere/hull, shift its energy onto the isolated hull so
    # pure sample decomposition (e.g. ABO3 -> AO + BO2) does not falsely blame an inert crucible.
    samp_instab_mev = float(pt_samp_atm.energy_above_hull_meV_per_atom)
    pair_entries = list(hull_entries)
    if samp_instab_mev > 1.0e-6:
        if samp_instab_mev > 1.0:
            warnings.append(
                f"Sample {sample_phase!r} itself is unstable by {samp_instab_mev:.1f} meV/atom at p_O2={po2:.2e} bar."
            )
        shifted_e = float(sample_entry.energy_eV_per_fu) - (samp_instab_mev / 1000.0) * float(sample_entry.atoms_per_fu)
        pair_entries = [
            (
                PhaseThermodynamicEntry(sample_entry.name, dict(sample_entry.composition), shifted_e)
                if e.name == sample_phase
                else e
            )
            for e in pair_entries
        ]

    ir = evaluate_interfacial_pair_reaction(
        pair_entries,
        cont.name,
        sample_phase,
        t_k,
        open_chemical_potentials_eV=(eff_open_mu if eff_open_mu else None),
    )
    # Normalize interfacial attack energy per total condensed reactant atom (independent of p_O2; FS-8 / V12-9)
    iface_attack_mev = float(ir.max_driving_force_meV_per_atom)  # <= 0 when corrosive
    if eff_open_mu:
        na_cons = sum(float(v) for el, v in cont_entry.composition.items() if el not in eff_open_mu and float(v) > 0.0)
        nb_cons = sum(float(v) for el, v in sample_entry.composition.items() if el not in eff_open_mu and float(v) > 0.0)
        if na_cons > 0.0 and nb_cons > 0.0:
            xb_opt = float(ir.optimal_mixing_fraction_b)
            tot_per_cons = (1.0 - xb_opt) * (float(cont_entry.atoms_per_fu) / na_cons) + xb_opt * (
                float(sample_entry.atoms_per_fu) / nb_cons
            )
            if tot_per_cons > 0.0:
                iface_attack_mev = float(iface_attack_mev / tot_per_cons)

    # Guard FS-9 / V12-10: when energy_convention="auto" and user phases carry zero entropy at elevated T,
    # an O2-exchanging reaction involving a user-supplied zero-entropy phase is ambiguous (0/298 K enthalpy vs dG_f(T)).
    if conv == "auto" and not user_has_entropy and abs(t_k - 298.15) > 10.0 and "O" in eff_open_mu:
        # Check container atmospheric oxidation
        cont_o_delta = float(pt_cont_atm.open_reservoir_delta_atoms_per_fu.get("O", 0.0))
        cont_uses_user_zero_s = any(p in user_zero_entropy_names and p not in builtin_added_names for p in cont_atm_prods)
        if abs(cont_o_delta) > 1.0e-6 and cont_uses_user_zero_s and cont_atm_attack_mev < -1.0e-6:
            raise ValueError(
                f"Ambiguous energy convention at T={t_k:.1f} K for oxygen-exchanging container oxidation "
                f"({cont.name} -> {cont_atm_prods}) with zero-entropy user phase(s): supply phase entropies "
                "(entropy_eV_per_fu_K) or pass energy_convention='gibbs_formation_T' explicitly."
            )
        # Check interfacial pair reaction
        if iface_attack_mev < -1.0e-6:
            na_cons = sum(float(v) for el, v in cont_entry.composition.items() if el not in eff_open_mu and float(v) > 0.0)
            nb_cons = sum(float(v) for el, v in sample_entry.composition.items() if el not in eff_open_mu and float(v) > 0.0)
            xb_opt = float(ir.optimal_mixing_fraction_b)
            o_react = (1.0 - xb_opt) * float(cont_entry.composition.get("O", 0.0)) / max(1.0e-300, na_cons) + xb_opt * float(
                sample_entry.composition.get("O", 0.0)
            ) / max(1.0e-300, nb_cons)
            o_prod = sum(
                float(c) * float(by_name[nm].composition.get("O", 0.0))
                for nm, c in ir.product_coefficients.items()
                if nm in by_name
            )
            iface_uses_user_zero_s = any(
                p in user_zero_entropy_names and p not in builtin_added_names and p not in (cont.name, sample_phase)
                for p in ir.dominant_products
            )
            if abs(o_prod - o_react) > 1.0e-6 and iface_uses_user_zero_s:
                raise ValueError(
                    f"Ambiguous energy convention at T={t_k:.1f} K for oxygen-exchanging interfacial reaction "
                    f"({cont.name} + {sample_phase} -> {ir.dominant_products}) with zero-entropy user phase(s): "
                    "supply phase entropies (entropy_eV_per_fu_K) or pass energy_convention='gibbs_formation_T' explicitly."
                )

    attack_mev = float(min(iface_attack_mev, cont_atm_attack_mev))
    corr_prods_set = {p for p in ir.dominant_products if p not in (cont.name, sample_phase)}
    if cont_atm_attack_mev < -1.0:
        corr_prods_set.update(cont_atm_prods)
    corr_prods = tuple(sorted(corr_prods_set))

    if attack_mev < -float(corrosion_fail_meV_per_atom):
        warnings.append(
            f"Severe interfacial/oxidative corrosion ({attack_mev:.1f} meV/atom) forming {corr_prods}."
        )
    elif attack_mev < -float(corrosion_caution_meV_per_atom):
        warnings.append(
            f"Moderate interfacial/oxidative reactivity ({attack_mev:.1f} meV/atom) toward {corr_prods}."
        )

    imp_ppm: Optional[float] = None
    if impurity_substitution_enthalpy_eV is not None:
        dh_imp = _check_finite(impurity_substitution_enthalpy_eV, "impurity_substitution_enthalpy_eV")
        m_s = _check_positive_finite(impurity_site_multiplicity, "impurity_site_multiplicity")
        x_imp = dh_imp / (KB_EV_PER_K * t_k)
        frac = m_s / (1.0 + math.exp(min(700.0, x_imp))) if x_imp > -700.0 else m_s
        imp_ppm = float(frac * 1.0e6)
        if imp_ppm > 1000.0:
            warnings.append(f"High equilibrium container impurity leaching (~{imp_ppm:.0f} ppm).")

    if (
        margin_k < 0.0
        or attack_mev < -float(corrosion_fail_meV_per_atom)
        or (p_vol_oxide is not None and p_vol_oxide >= 1.0e-4)
    ):
        status = "incompatible"
    elif (
        margin_k < 50.0
        or attack_mev < -float(corrosion_caution_meV_per_atom)
        or (imp_ppm is not None and imp_ppm > 1000.0)
        or (p_vol_oxide is not None and p_vol_oxide >= 1.0e-6)
    ):
        status = "caution"
    elif not has_cross_data:
        status = "unknown"
    else:
        status = "safe"

    return ContainerAuditResult(
        container_name=cont.name,
        sample_phase=sample_phase,
        temperature_K=t_k,
        p_o2_bar=po2,
        service_limit_K=float(t_limit),
        thermal_margin_K=margin_k,
        interfacial_attack_meV_per_atom=attack_mev,
        corrosion_products=corr_prods,
        equilibrium_impurity_ppm=imp_ppm,
        status=status,
        warnings=tuple(warnings),
        has_reaction_product_data=has_cross_data,
        volatile_oxide_pressure_bar=p_vol_oxide,
    )


def rank_containers_for_synthesis(
    containers: Sequence[ContainerMaterialSpec | str],
    sample_phase: str,
    phase_pool: Sequence[PhaseLike],
    temperature_K: float,
    **audit_kwargs: object,
) -> Tuple[ContainerAuditResult, ...]:
    """Rank candidate crucibles/ampoules from safest (`status="safe"`, least corrosion) to worst."""
    if not containers:
        raise ValueError("containers must be non-empty.")
    order = {"safe": 0, "caution": 1, "unknown": 2, "incompatible": 3}
    res = [
        audit_container_compatibility(c, sample_phase, phase_pool, temperature_K, **audit_kwargs)  # type: ignore[arg-type]
        for c in containers
    ]
    res.sort(key=lambda r: (order[r.status], -r.interfacial_attack_meV_per_atom, -r.thermal_margin_K))
    return tuple(res)


# ============================================================================
# 2. Sealed Ampoule Thick-Wall Lamé Pressure Burst & Softening Safety Audit
# ============================================================================


@dataclass(frozen=True)
class AmpoulePressureSafetyReport:
    """Exact thick-wall Lamé cylinder stress and burst safety report for sealed ampoules."""

    inner_radius_mm: float
    outer_radius_mm: float
    wall_thickness_mm: float
    temperature_K: float
    internal_pressure_bar: float
    external_pressure_bar: float
    lame_inner_hoop_stress_MPa: float
    lame_outer_hoop_stress_MPa: float
    lame_axial_stress_MPa: float
    barlow_thin_wall_hoop_stress_MPa: float
    max_principal_tensile_stress_MPa: float
    allowable_tensile_strength_MPa: float
    safety_factor: float
    is_below_softening_point: bool
    is_safe: Optional[bool]
    passes_burst_check: bool = True
    buckling_evaluated: bool = False
    warnings: Tuple[str, ...] = ()


def evaluate_lame_cylinder_stresses_MPa(
    radius_mm: float,
    inner_radius_mm: float,
    outer_radius_mm: float,
    internal_pressure_bar: float,
    external_pressure_bar: float = 1.0,
) -> Tuple[float, float]:
    """
    Evaluate exact thick-wall Lamé radial and hoop stresses `(sigma_r, sigma_theta)` [MPa]
    at radius `r in [r_i, r_o]`, satisfying Cauchy radial equilibrium `d(sigma_r)/dr + (sigma_r - sigma_theta)/r == 0`.
    """
    ri = _check_positive_finite(inner_radius_mm, "inner_radius_mm")
    ro = _check_positive_finite(outer_radius_mm, "outer_radius_mm")
    if ro <= ri:
        raise ValueError(f"outer_radius_mm ({ro}) must exceed inner_radius_mm ({ri}).")
    r = _check_positive_finite(radius_mm, "radius_mm")
    if r < ri * (1.0 - 1.0e-12) or r > ro * (1.0 + 1.0e-12):
        raise ValueError(f"radius_mm ({r}) must lie in [r_i={ri}, r_o={ro}].")
    pi_mpa = _check_finite(internal_pressure_bar, "internal_pressure_bar") * 0.1
    po_mpa = _check_finite(external_pressure_bar, "external_pressure_bar") * 0.1
    denom = ro * ro - ri * ri
    a_coef = (pi_mpa * ri * ri - po_mpa * ro * ro) / denom
    b_coef = ((pi_mpa - po_mpa) * ri * ri * ro * ro) / denom
    sig_r = a_coef - b_coef / (r * r)
    sig_t = a_coef + b_coef / (r * r)
    return float(sig_r), float(sig_t)


def audit_sealed_ampoule_pressure_safety(
    *,
    inner_diameter_mm: float,
    outer_diameter_mm: float,
    temperature_K: float,
    internal_pressure_bar: Optional[float] = None,
    gas_moles: Optional[float] = None,
    internal_volume_cm3: Optional[float] = None,
    external_pressure_bar: float = 1.0,
    tensile_strength_MPa: float = 48.0,
    softening_point_K: float = 1473.0,
    min_safety_factor: float = 4.0,
) -> AmpoulePressureSafetyReport:
    """
    Audit a sealed fused-silica (or metal) cylindrical ampoule against bursting and high-temperature
    softening using exact thick-wall Lamé cylinder stress equations.
    """
    ri = 0.5 * _check_positive_finite(inner_diameter_mm, "inner_diameter_mm")
    ro = 0.5 * _check_positive_finite(outer_diameter_mm, "outer_diameter_mm")
    if ro <= ri:
        raise ValueError(f"outer_diameter_mm ({2*ro}) must exceed inner_diameter_mm ({2*ri}).")
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_ext = _check_finite(external_pressure_bar, "external_pressure_bar")
    if p_ext < 0.0:
        raise ValueError("external_pressure_bar must be non-negative.")
    sig_ult = _check_positive_finite(tensile_strength_MPa, "tensile_strength_MPa")
    t_soft = _check_positive_finite(softening_point_K, "softening_point_K")
    sf_min = _check_positive_finite(min_safety_factor, "min_safety_factor")

    if internal_pressure_bar is not None:
        p_in = _check_finite(internal_pressure_bar, "internal_pressure_bar")
        if p_in < 0.0:
            raise ValueError("internal_pressure_bar must be non-negative.")
    elif gas_moles is not None and internal_volume_cm3 is not None:
        n_g = _check_finite(gas_moles, "gas_moles")
        vol = _check_positive_finite(internal_volume_cm3, "internal_volume_cm3")
        if n_g < 0.0:
            raise ValueError("gas_moles must be non-negative.")
        p_in = float(n_g * R_BAR_CM3_PER_MOL_K * t_k / vol)
    else:
        raise ValueError("Provide either `internal_pressure_bar` or (`gas_moles` and `internal_volume_cm3`).")

    _, sig_t_in = evaluate_lame_cylinder_stresses_MPa(ri, ri, ro, p_in, p_ext)
    _, sig_t_out = evaluate_lame_cylinder_stresses_MPa(ro, ri, ro, p_in, p_ext)
    sig_z = 0.1 * (p_in * ri * ri - p_ext * ro * ro) / (ro * ro - ri * ri)
    wall = ro - ri
    barlow = 0.1 * (p_in - p_ext) * ri / wall

    max_tensile = max(0.0, sig_t_in, sig_t_out, sig_z)
    if t_k >= t_soft:
        allow_sig = 0.1 * sig_ult
    elif t_k > t_soft - 150.0:
        allow_sig = sig_ult * (1.0 - 0.5 * (t_k - (t_soft - 150.0)) / 150.0)
    else:
        allow_sig = sig_ult

    sf = math.inf if max_tensile <= 1.0e-12 else float(allow_sig / max_tensile)
    below_soft = bool(t_k < t_soft)
    passes_burst = bool(below_soft and sf >= sf_min)
    amp_warnings: List[str] = []
    if p_ext > p_in:
        is_safe: Optional[bool] = None if below_soft else False
        if not below_soft:
            amp_warnings.append(
                f"Temperature ({t_k:.0f} K) meets or exceeds container softening point ({t_soft:.0f} K); "
                "ampoule is unsafe (is_safe=False)."
            )
            amp_warnings.append(
                f"External pressure ({p_ext:.3g} bar) exceeds internal pressure ({p_in:.3g} bar); "
                "external-pressure buckling/collapse is not evaluated."
            )
        else:
            if t_k > t_soft - 150.0:
                amp_warnings.append(
                    f"Temperature ({t_k:.0f} K) approaches container softening point ({t_soft:.0f} K), "
                    "reducing allowable wall strength."
                )
            amp_warnings.append(
                f"External pressure ({p_ext:.3g} bar) exceeds internal pressure ({p_in:.3g} bar) below softening "
                f"point ({t_k:.0f} K < {t_soft:.0f} K); external-pressure buckling/collapse is not evaluated, "
                "so overall safety is not established (is_safe=None)."
            )
    else:
        is_safe = passes_burst

    return AmpoulePressureSafetyReport(
        inner_radius_mm=float(ri),
        outer_radius_mm=float(ro),
        wall_thickness_mm=float(wall),
        temperature_K=t_k,
        internal_pressure_bar=float(p_in),
        external_pressure_bar=float(p_ext),
        lame_inner_hoop_stress_MPa=float(sig_t_in),
        lame_outer_hoop_stress_MPa=float(sig_t_out),
        lame_axial_stress_MPa=float(sig_z),
        barlow_thin_wall_hoop_stress_MPa=float(barlow),
        max_principal_tensile_stress_MPa=float(max_tensile),
        allowable_tensile_strength_MPa=float(allow_sig),
        safety_factor=sf,
        is_below_softening_point=below_soft,
        is_safe=is_safe,
        passes_burst_check=passes_burst,
        buckling_evaluated=False,
        warnings=tuple(amp_warnings),
    )


__all__ = [
    "AmpoulePressureSafetyReport",
    "BUILTIN_CONTAINERS",
    "ContainerAuditResult",
    "ContainerMaterialSpec",
    "audit_container_compatibility",
    "audit_sealed_ampoule_pressure_safety",
    "evaluate_lame_cylinder_stresses_MPa",
    "evaluate_pt_volatile_oxide_pressure_bar",
    "rank_containers_for_synthesis",
]
