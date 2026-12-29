# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
General vapor-phase crystal growth engine (PVT / sublimation, Schäfer & Stefan-flow CVT,
CVD/MOCVD precursor equilibrium & Grove boundary-layer kinetics, vapor-solid sublattice
partitioning & Rayleigh batch PVT depletion, Burton-Cabrera-Frank step-flow/spiral surface
kinetics, and Bauer / Matthews-Blakeslee heteroepitaxy) in pure Python + NumPy (zero `scipy`,
`cantera`, `pymatgen`, or `pycalphad` runtime dependencies).

Capabilities:
  1. `GasSpeciesSpec`, `IdealGasMixtureModel`, `solve_gas_phase_equilibrium`: evaluates
     Maier-Kelley ideal-gas thermodynamics, JANAF diatomic / solid-sublimation anchors,
     exact extensive Gibbs (constant T, P) and Helmholtz (constant T, V) free energies, and
     globally convergent convex-dual RAND homogeneous gas equilibrium (isobaric & isochoric).
  2. `solve_equilibrium_vapor_pressure`, `solve_condensation_temperature`,
     `evaluate_cvd_deposition_point`, and `map_cvd_deposition_field`: solves congruent and
     dissociative sublimation pressures, exothermic cooling dew-points and endothermic
     pyrolytic CVD onset temperatures, and multi-solid single-phase CVD deposition windows
     (interoperating with `SolidPhaseSpec` and `SolidSolutionPhaseSpec` from `melt_growth`).
  3. `evaluate_fuller_binary_diffusivity`, `evaluate_hertz_knudsen_sublimation_flux`,
     `solve_heterogeneous_zone_saturation`, `simulate_cvt_ampoule_transport`, and
     `scan_cvt_temperature_window`: evaluates Fuller-Schettler-Giddings gas diffusivities,
     ballistic Hertz-Knudsen sublimation fluxes, heterogeneous solid-vapor zone saturation,
     exact 1D Stefan-flow & Schäfer 2-zone CVT/PVT ampoule transport (including sealed-ampoule
     self-consistent pressure and transport-direction reversal).
  4. `evaluate_cvd_grove_growth_rate`, `VaporSublatticePartitionSpec`,
     `solve_vapor_solid_partitioning`, `solve_inverse_vapor_feed_for_target_crystal`,
     `simulate_rayleigh_pvt_source_depletion`, `evaluate_bcf_step_flow_and_spiral_growth`,
     and `evaluate_epitaxial_growth_mode_and_critical_thickness`: evaluates Grove CVD
     Damköhler mass-transport vs surface-reaction kinetics & axial depletion, regular-solution
     vapor-solid alloy/dopant partitioning & inverse precursor feed, adaptive RK4 Rayleigh
     batch PVT drift, BCF (1951) adatom diffusion / step-flow / spiral growth, and Bauer +
     Matthews-Blakeslee (1974) misfit critical thickness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .melt_growth import (
    SolidLike,
    SolidPhaseSpec,
    SolidSolutionPhaseSpec,
    _minimize_sublattice_free_energy,
)
from .phase_stability import KB_EV_PER_K, _DIATOMIC_GAS_THERMO_REF
from .units import EV_TO_J, KB_J_PER_K, NA_PER_MOL, R_GAS_J_PER_MOL_K

# Exact SI / CODATA conversion factors
EV_PER_J_MOL: float = 1.0 / (NA_PER_MOL * EV_TO_J)
BAR_CM3_TO_J: float = 0.1  # 1 bar * 1 cm^3 = 1e5 Pa * 1e-6 m^3 = 0.1 J
R_BAR_CM3_PER_MOL_K: float = R_GAS_J_PER_MOL_K / BAR_CM3_TO_J  # 83.1446261815324 bar cm^3 / (mol K)
ANGSTROM3_PER_FU_TO_CM3_PER_MOL: float = NA_PER_MOL * 1.0e-24  # 0.602214076 cm^3 / mol per A^3/fu

# Standard IUPAC atomic weights [amu = g/mol] for automatic molecular-mass resolution
_STANDARD_ATOMIC_MASS_AMU: Dict[str, float] = {
    "H": 1.00794,
    "He": 4.002602,
    "Li": 6.941,
    "Be": 9.012182,
    "B": 10.811,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "F": 18.9984032,
    "Ne": 20.1797,
    "Na": 22.989769,
    "Mg": 24.3050,
    "Al": 26.9815386,
    "Si": 28.0855,
    "P": 30.973762,
    "S": 32.065,
    "Cl": 35.453,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.955912,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938045,
    "Fe": 55.845,
    "Co": 58.933195,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.64,
    "As": 74.92160,
    "Se": 78.96,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.90585,
    "Zr": 91.224,
    "Nb": 92.90638,
    "Mo": 95.96,
    "Tc": 98.0,
    "Ru": 101.07,
    "Rh": 102.90550,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.411,
    "In": 114.818,
    "Sn": 118.710,
    "Sb": 121.760,
    "Te": 127.60,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.9054519,
    "Ba": 137.327,
    "La": 138.90547,
    "Ce": 140.116,
    "Pr": 140.90765,
    "Nd": 144.242,
    "Pm": 145.0,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.92535,
    "Dy": 162.500,
    "Ho": 164.93032,
    "Er": 167.259,
    "Tm": 168.93421,
    "Yb": 173.054,
    "Lu": 174.9668,
    "Hf": 178.49,
    "Ta": 180.94788,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.59,
    "Tl": 204.3833,
    "Pb": 207.2,
    "Bi": 208.98040,
    "Th": 232.0377,
    "U": 238.02891,
}

# Fuller, Schettler & Giddings (1966) Ind. Eng. Chem. 58, 18 atomic & simple-molecule diffusion volumes
_FULLER_ATOMIC_DIFFUSION_VOLUME: Dict[str, float] = {
    "H": 2.31,
    "He": 2.67,
    "C": 15.9,
    "N": 4.54,
    "O": 6.11,
    "F": 14.7,
    "Ne": 5.98,
    "S": 22.9,
    "Cl": 21.0,
    "Ar": 16.2,
    "Br": 21.9,
    "Kr": 24.5,
    "I": 29.8,
    "Xe": 32.7,
}

_FULLER_MOLECULAR_DIFFUSION_VOLUME: Dict[str, float] = {
    "H2": 6.12,
    "D2": 6.84,
    "N2": 18.5,
    "O2": 16.3,
    "CO": 18.0,
    "CO2": 26.9,
    "H2O": 13.1,
    "NH3": 20.7,
    "Cl2": 38.4,
    "Br2": 69.0,
    "He": 2.67,
    "Ne": 5.98,
    "Ar": 16.2,
    "Kr": 24.5,
    "Xe": 32.7,
}

# Extended NIST-JANAF ideal diatomic gas reference table at T0 = 298.15 K, p0 = 1 bar:
#   species -> (S0 [J/(mol K)], Cp [J/(mol K)], H(298.15 K) - H(0 K) [J/mol])
_VAPOR_DIATOMIC_THERMO_REF: Dict[str, Tuple[float, float, float]] = {
    **_DIATOMIC_GAS_THERMO_REF,
    "Br2": (245.468, 36.057, 9725.0),
    "I2": (260.687, 36.888, 10116.0),
}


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


def _formula_mass_amu(composition: Mapping[str, float]) -> Optional[float]:
    total = 0.0
    for el, cnt in composition.items():
        if el not in _STANDARD_ATOMIC_MASS_AMU:
            return None
        total += float(cnt) * _STANDARD_ATOMIC_MASS_AMU[el]
    return float(total)


# ============================================================================
# 1. Gas Species Thermodynamics & RAND Homogeneous / Heterogeneous Equilibrium
# ============================================================================


@dataclass(frozen=True)
class GasSpeciesSpec:
    """
    Ideal-gas thermodynamic species with Maier-Kelley heat capacity:

        C_p^0(T) = cp_a + cp_b * T + cp_c / T^2   [eV / (molecule K)],
        mu_i^0(T, p_ref) = H^0(T) - T * S^0(T, p_ref),
        mu_i(T, p_i) = mu_i^0(T, p_ref) + k_B T ln(p_i / p_ref).
    """

    name: str
    composition: Dict[str, float]
    enthalpy_ref_eV: float = 0.0
    entropy_ref_eV_per_K: float = 0.0
    cp_a_eV_per_K: float = 0.0
    cp_b_eV_per_K2: float = 0.0
    cp_c_eV_K: float = 0.0
    t_ref_K: float = 298.15
    p_ref_bar: float = 1.0
    molecular_mass_amu: Optional[float] = None
    diffusion_volume_cm3_per_mol: Optional[float] = None
    standard_gibbs_fn: Optional[Callable[[float], float]] = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("GasSpeciesSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"GasSpeciesSpec {self.name!r} requires positive finite composition counts.")
        _check_finite(self.enthalpy_ref_eV, f"enthalpy_ref_eV ({self.name})")
        _check_finite(self.entropy_ref_eV_per_K, f"entropy_ref_eV_per_K ({self.name})")
        _check_finite(self.cp_a_eV_per_K, f"cp_a_eV_per_K ({self.name})")
        _check_finite(self.cp_b_eV_per_K2, f"cp_b_eV_per_K2 ({self.name})")
        _check_finite(self.cp_c_eV_K, f"cp_c_eV_K ({self.name})")
        _check_positive_finite(self.t_ref_K, f"t_ref_K ({self.name})")
        _check_positive_finite(self.p_ref_bar, f"p_ref_bar ({self.name})")
        if self.molecular_mass_amu is not None:
            _check_positive_finite(self.molecular_mass_amu, f"molecular_mass_amu ({self.name})")
        if self.diffusion_volume_cm3_per_mol is not None:
            _check_positive_finite(
                self.diffusion_volume_cm3_per_mol, f"diffusion_volume_cm3_per_mol ({self.name})"
            )

    @classmethod
    def from_janaf(
        cls,
        name: str,
        composition: Mapping[str, float],
        *,
        enthalpy_298_kJ_per_mol: float = 0.0,
        enthalpy_298_eV: Optional[float] = None,
        entropy_298_J_per_mol_K: float = 0.0,
        cp_J_per_mol_K: float = 0.0,
        cp_b_J_per_mol_K2: float = 0.0,
        cp_c_J_K_per_mol: float = 0.0,
        t_ref_K: float = 298.15,
        p_ref_bar: float = 1.0,
        molecular_mass_amu: Optional[float] = None,
        diffusion_volume_cm3_per_mol: Optional[float] = None,
    ) -> "GasSpeciesSpec":
        """Construct a `GasSpeciesSpec` from standard NIST-JANAF `kJ/mol` & `J/(mol K)` tables."""
        h_ev = (
            _check_finite(enthalpy_298_eV, f"enthalpy_298_eV ({name})")
            if enthalpy_298_eV is not None
            else _check_finite(enthalpy_298_kJ_per_mol, f"enthalpy_298_kJ_per_mol ({name})") * 1000.0 * EV_PER_J_MOL
        )
        return cls(
            name=name,
            composition={str(k): float(v) for k, v in composition.items()},
            enthalpy_ref_eV=h_ev,
            entropy_ref_eV_per_K=_check_finite(entropy_298_J_per_mol_K, f"entropy_298_J_per_mol_K ({name})")
            * EV_PER_J_MOL,
            cp_a_eV_per_K=_check_finite(cp_J_per_mol_K, f"cp_J_per_mol_K ({name})") * EV_PER_J_MOL,
            cp_b_eV_per_K2=_check_finite(cp_b_J_per_mol_K2, f"cp_b_J_per_mol_K2 ({name})") * EV_PER_J_MOL,
            cp_c_eV_K=_check_finite(cp_c_J_K_per_mol, f"cp_c_J_K_per_mol ({name})") * EV_PER_J_MOL,
            t_ref_K=t_ref_K,
            p_ref_bar=p_ref_bar,
            molecular_mass_amu=molecular_mass_amu,
            diffusion_volume_cm3_per_mol=diffusion_volume_cm3_per_mol,
        )

    @classmethod
    def from_diatomic_reference(
        cls,
        species: str,
        *,
        reference_eV_per_molecule: float = 0.0,
        name: Optional[str] = None,
    ) -> "GasSpeciesSpec":
        """
        Construct a homonuclear diatomic ideal gas (`O2`, `F2`, `N2`, `Cl2`, `H2`, `Br2`, `I2`)
        anchored to `reference_eV_per_molecule` (e.g. `2 * E_0(X)`) consistent with
        `equipoise.phase_stability.ideal_diatomic_gas_delta_mu_eV`.
        """
        sp_key = str(species).strip()
        if sp_key not in _VAPOR_DIATOMIC_THERMO_REF:
            raise ValueError(
                f"Unknown diatomic gas species {species!r}; choose from {sorted(_VAPOR_DIATOMIC_THERMO_REF)}."
            )
        el = sp_key[:-1]
        s0, cp, dh0 = _VAPOR_DIATOMIC_THERMO_REF[sp_key]
        h_ref = _check_finite(reference_eV_per_molecule, "reference_eV_per_molecule") + dh0 * EV_PER_J_MOL
        return cls(
            name=name or sp_key,
            composition={el: 2.0},
            enthalpy_ref_eV=h_ref,
            entropy_ref_eV_per_K=s0 * EV_PER_J_MOL,
            cp_a_eV_per_K=cp * EV_PER_J_MOL,
            t_ref_K=298.15,
            p_ref_bar=1.0,
        )

    @classmethod
    def from_solid_sublimation(
        cls,
        name: str,
        solid: SolidPhaseSpec,
        *,
        enthalpy_of_sublimation_eV: float,
        sublimation_point_K: Optional[float] = None,
        entropy_of_sublimation_eV_per_K: Optional[float] = None,
        stoichiometric_scale: float = 1.0,
        delta_cp_eV_per_K: float = 0.0,
        p_ref_bar: float = 1.0,
        molecular_mass_amu: Optional[float] = None,
        diffusion_volume_cm3_per_mol: Optional[float] = None,
    ) -> "GasSpeciesSpec":
        """
        Anchor a molecular vapor species directly to a `SolidPhaseSpec` via sublimation
        thermodynamics (analogous to `LiquidEndmemberSpec` in `melt_growth`):

            mu_gas^0(T, p_ref) = s * G_solid(T) + dH_sub - T * dS_sub
                                 + dCp * ((T - T_sub) - T * ln(T / T_sub)).
        """
        dh = _check_positive_finite(enthalpy_of_sublimation_eV, f"enthalpy_of_sublimation_eV ({name})")
        scale = _check_positive_finite(stoichiometric_scale, f"stoichiometric_scale ({name})")
        dcp = _check_finite(delta_cp_eV_per_K, f"delta_cp_eV_per_K ({name})")
        p_ref = _check_positive_finite(p_ref_bar, f"p_ref_bar ({name})")

        if (sublimation_point_K is None) == (entropy_of_sublimation_eV_per_K is None):
            raise ValueError(
                "Specify exactly one of `sublimation_point_K` or `entropy_of_sublimation_eV_per_K`."
            )
        if sublimation_point_K is not None:
            t_sub = _check_positive_finite(sublimation_point_K, f"sublimation_point_K ({name})")
            ds = dh / t_sub
        else:
            assert entropy_of_sublimation_eV_per_K is not None
            ds = _check_positive_finite(
                entropy_of_sublimation_eV_per_K, f"entropy_of_sublimation_eV_per_K ({name})"
            )
            t_sub = dh / ds

        def _gibbs_fn(tk: float) -> float:
            g_sol = scale * solid.gibbs_eV_per_fu(tk)
            g_cp = dcp * ((tk - t_sub) - tk * math.log(tk / t_sub)) if abs(dcp) > 0.0 else 0.0
            return float(g_sol + dh - tk * ds + g_cp)

        comp = {el: float(cnt * scale) for el, cnt in solid.composition.items()}
        return cls(
            name=name,
            composition=comp,
            t_ref_K=t_sub,
            p_ref_bar=p_ref,
            molecular_mass_amu=molecular_mass_amu,
            diffusion_volume_cm3_per_mol=diffusion_volume_cm3_per_mol,
            standard_gibbs_fn=_gibbs_fn,
        )

    @property
    def atoms_per_molecule(self) -> float:
        return float(sum(float(v) for v in self.composition.values()))

    def resolved_mass_amu(self) -> float:
        if self.molecular_mass_amu is not None:
            return float(self.molecular_mass_amu)
        m = _formula_mass_amu(self.composition)
        if m is None:
            raise ValueError(
                f"Cannot infer molecular_mass_amu for {self.name!r} with composition {self.composition}; "
                "specify `molecular_mass_amu` explicitly."
            )
        return m

    def resolved_diffusion_volume(self) -> float:
        if self.diffusion_volume_cm3_per_mol is not None:
            return float(self.diffusion_volume_cm3_per_mol)
        if self.name in _FULLER_MOLECULAR_DIFFUSION_VOLUME:
            return float(_FULLER_MOLECULAR_DIFFUSION_VOLUME[self.name])
        # Canonical molecular stoichiometry match so suffixed names like 'H2_g' or 'N2_g' match 'H2'/'N2'
        comp_key = tuple(sorted((el, round(float(cnt), 6)) for el, cnt in self.composition.items() if float(cnt) > 0.0))
        _canon_mol = {
            (("H", 2.0),): "H2",
            (("N", 2.0),): "N2",
            (("O", 2.0),): "O2",
            (("F", 2.0),): "F2",
            (("Cl", 2.0),): "Cl2",
            (("Br", 2.0),): "Br2",
            (("I", 2.0),): "I2",
            (("C", 1.0), ("O", 1.0)): "CO",
            (("C", 1.0), ("O", 2.0)): "CO2",
            (("H", 2.0), ("O", 1.0)): "H2O",
            (("H", 3.0), ("N", 1.0)): "NH3",
            (("C", 1.0), ("H", 4.0)): "CH4",
            (("Cl", 1.0), ("H", 1.0)): "HCl",
            (("He", 1.0),): "He",
            (("Ne", 1.0),): "Ne",
            (("Ar", 1.0),): "Ar",
            (("Kr", 1.0),): "Kr",
            (("Xe", 1.0),): "Xe",
        }
        mol_name = _canon_mol.get(comp_key)
        if mol_name is not None and mol_name in _FULLER_MOLECULAR_DIFFUSION_VOLUME:
            return float(_FULLER_MOLECULAR_DIFFUSION_VOLUME[mol_name])
        vol = 0.0
        for el, cnt in self.composition.items():
            vol += float(cnt) * _FULLER_ATOMIC_DIFFUSION_VOLUME.get(el, 18.0)
        return float(max(1.0, vol))

    def standard_enthalpy_eV(self, temperature_K: float) -> float:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        if self.standard_gibbs_fn is not None:
            # Gibbs-Helmholtz: H = G - T * dG/dT via central finite difference
            dt = max(1.0e-4, 1.0e-5 * t_k)
            gp = self.standard_gibbs_eV(t_k + dt)
            gm = self.standard_gibbs_eV(t_k - dt)
            dg_dt = (gp - gm) / (2.0 * dt)
            return float(self.standard_gibbs_eV(t_k) - t_k * dg_dt)
        t0 = float(self.t_ref_K)
        a, b, c = float(self.cp_a_eV_per_K), float(self.cp_b_eV_per_K2), float(self.cp_c_eV_K)
        return float(
            self.enthalpy_ref_eV
            + a * (t_k - t0)
            + 0.5 * b * (t_k * t_k - t0 * t0)
            - c * (1.0 / t_k - 1.0 / t0)
        )

    def standard_entropy_eV_per_K(self, temperature_K: float) -> float:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        if self.standard_gibbs_fn is not None:
            dt = max(1.0e-4, 1.0e-5 * t_k)
            gp = self.standard_gibbs_eV(t_k + dt)
            gm = self.standard_gibbs_eV(t_k - dt)
            return float(-(gp - gm) / (2.0 * dt))
        t0 = float(self.t_ref_K)
        a, b, c = float(self.cp_a_eV_per_K), float(self.cp_b_eV_per_K2), float(self.cp_c_eV_K)
        return float(
            self.entropy_ref_eV_per_K
            + a * math.log(t_k / t0)
            + b * (t_k - t0)
            - 0.5 * c * (1.0 / (t_k * t_k) - 1.0 / (t0 * t0))
        )

    def standard_gibbs_eV(self, temperature_K: float) -> float:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        if self.standard_gibbs_fn is not None:
            return _check_finite(self.standard_gibbs_fn(t_k), f"standard_gibbs_fn({self.name})")
        return float(self.standard_enthalpy_eV(t_k) - t_k * self.standard_entropy_eV_per_K(t_k))

    def chemical_potential_eV(self, temperature_K: float, partial_pressure_bar: float) -> float:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        p_bar = _check_positive_finite(partial_pressure_bar, f"partial_pressure_bar ({self.name})")
        return float(self.standard_gibbs_eV(t_k) + KB_EV_PER_K * t_k * math.log(p_bar / float(self.p_ref_bar)))


@dataclass(frozen=True)
class GasEquilibriumResult:
    """Complete homogeneous ideal-gas chemical equilibrium state (isobaric or isochoric)."""

    temperature_K: float
    total_pressure_bar: float
    volume_cm3: float
    total_gas_moles: float
    species_moles: Dict[str, float]
    mole_fractions: Dict[str, float]
    partial_pressures_bar: Dict[str, float]
    element_potentials_eV: Dict[str, float]
    gibbs_free_energy_eV: float
    helmholtz_free_energy_eV: float
    element_conservation_max_error: float
    kkt_max_residual_eV: float


class IdealGasMixtureModel:
    """
    Multi-species ideal-gas mixture model supporting exact extensive Gibbs (T, P) and
    Helmholtz (T, V) free energies, stoichiometric reaction projection, and vapor-to-solid
    deposition driving force evaluation for `SolidPhaseSpec` and `SolidSolutionPhaseSpec`.
    """

    def __init__(self, species: Sequence[GasSpeciesSpec]) -> None:
        if not species:
            raise ValueError("IdealGasMixtureModel requires at least one GasSpeciesSpec.")
        names = [sp.name for sp in species]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate gas species names: {names!r}.")

        self.species: Tuple[GasSpeciesSpec, ...] = tuple(species)
        self.species_names: Tuple[str, ...] = tuple(names)
        self._sp_idx: Dict[str, int] = {nm: i for i, nm in enumerate(self.species_names)}

        all_els = sorted({el for sp in self.species for el in sp.composition})
        self.elements: Tuple[str, ...] = tuple(all_els)
        self._el_idx: Dict[str, int] = {el: i for i, el in enumerate(self.elements)}

        a_mat = np.zeros((len(self.elements), len(self.species)), dtype=np.float64)
        for j, sp in enumerate(self.species):
            for el, cnt in sp.composition.items():
                a_mat[self._el_idx[el], j] = float(cnt)
        self._stoich_matrix: np.ndarray = a_mat
        self._proj_cache: Dict[Tuple[Tuple[str, float], ...], np.ndarray] = {}

    def species_by_name(self, name: str) -> GasSpeciesSpec:
        if name not in self._sp_idx:
            raise ValueError(f"Unknown gas species {name!r}; available: {self.species_names}.")
        return self.species[self._sp_idx[name]]

    def resolve_element_moles(
        self,
        feed_moles: Mapping[str, float],
        *,
        feed_mode: str = "auto",
    ) -> Dict[str, float]:
        if not feed_moles:
            raise ValueError("feed_moles must be non-empty.")
        mode = str(feed_mode).strip().lower()
        if mode not in ("auto", "elements", "species"):
            raise ValueError(f"feed_mode must be 'auto', 'elements', or 'species'; got {feed_mode!r}.")

        keys = set(feed_moles.keys())
        el_set = set(self.elements)
        sp_set = set(self.species_names)
        if mode == "auto":
            if keys <= sp_set and not (keys <= el_set):
                mode = "species"
            elif keys <= el_set:
                mode = "elements"
            else:
                unknown = sorted(keys - el_set - sp_set)
                raise ValueError(
                    f"Unknown feed keys {unknown}; valid elements={self.elements}, species={self.species_names}."
                )

        if mode == "elements":
            unknown = sorted(keys - el_set)
            if unknown:
                raise ValueError(f"Unknown element keys {unknown}; valid elements: {self.elements}.")
            b_out: Dict[str, float] = {el: 0.0 for el in self.elements}
            for el, val in feed_moles.items():
                fv = _check_finite(val, f"feed_moles[{el!r}]")
                if fv < 0.0:
                    raise ValueError(f"Negative element moles for {el!r}: {fv}.")
                b_out[el] = fv
        else:
            unknown = sorted(keys - sp_set)
            if unknown:
                raise ValueError(f"Unknown species keys {unknown}; valid species: {self.species_names}.")
            b_out = {el: 0.0 for el in self.elements}
            for nm, val in feed_moles.items():
                fv = _check_finite(val, f"feed_moles[{nm!r}]")
                if fv < 0.0:
                    raise ValueError(f"Negative species moles for {nm!r}: {fv}.")
                sp = self.species[self._sp_idx[nm]]
                for el, cnt in sp.composition.items():
                    b_out[el] += fv * float(cnt)

        if sum(b_out.values()) <= 0.0:
            raise ValueError("Total feed moles must be strictly positive.")
        return b_out

    def gibbs_free_energy_eV(
        self,
        species_moles: Mapping[str, float],
        temperature_K: float,
        *,
        total_pressure_bar: float,
    ) -> float:
        """
        Extensive Gibbs free energy `G(n, T, P)` [eV] at constant `(T, P)`:
            G = sum_i n_i * [mu_i^0(T, p_ref) + k_B T ln((n_i / N_tot) * (P / p_ref))],
        satisfying `dG / dn_i |_{T,P} = mu_i(T, p_i)` identically.
        """
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        p_tot = _check_positive_finite(total_pressure_bar, "total_pressure_bar")
        unknown = sorted(set(species_moles.keys()) - set(self._sp_idx.keys()))
        if unknown:
            raise ValueError(f"Unknown gas species {unknown}; available: {self.species_names}.")
        n_vec = np.array(
            [_check_finite(species_moles.get(nm, 0.0), f"species_moles[{nm}]") for nm in self.species_names],
            dtype=np.float64,
        )
        if np.any(n_vec < 0.0) or float(np.sum(n_vec)) <= 0.0:
            raise ValueError("species_moles must be non-negative with positive total moles.")
        n_tot = float(np.sum(n_vec))
        kbt = KB_EV_PER_K * t_k
        g_tot = 0.0
        for i, sp in enumerate(self.species):
            ni = float(n_vec[i])
            if ni > 0.0:
                p_i = (ni / n_tot) * p_tot
                g_tot += ni * (sp.standard_gibbs_eV(t_k) + kbt * math.log(p_i / float(sp.p_ref_bar)))
        return float(g_tot)

    def helmholtz_free_energy_eV(
        self,
        species_moles: Mapping[str, float],
        temperature_K: float,
        *,
        volume_cm3: float,
    ) -> float:
        """
        Extensive Helmholtz free energy `F(n, T, V) = G - N_tot k_B T` [eV] at constant `(T, V)`:
            F = sum_i n_i * [mu_i^0(T, p_ref) + k_B T * (ln(n_i R T / (0.1 V p_ref)) - 1)],
        satisfying `dF / dn_i |_{T,V} = mu_i(T, p_i)` identically.
        """
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        vol = _check_positive_finite(volume_cm3, "volume_cm3")
        unknown = sorted(set(species_moles.keys()) - set(self._sp_idx.keys()))
        if unknown:
            raise ValueError(f"Unknown gas species {unknown}; available: {self.species_names}.")
        n_vec = np.array(
            [_check_finite(species_moles.get(nm, 0.0), f"species_moles[{nm}]") for nm in self.species_names],
            dtype=np.float64,
        )
        if np.any(n_vec < 0.0) or float(np.sum(n_vec)) <= 0.0:
            raise ValueError("species_moles must be non-negative with positive total moles.")
        kbt = KB_EV_PER_K * t_k
        rt_over_v = R_BAR_CM3_PER_MOL_K * t_k / vol  # bar / mol
        f_tot = 0.0
        for i, sp in enumerate(self.species):
            ni = float(n_vec[i])
            if ni > 0.0:
                p_i = ni * rt_over_v
                f_tot += ni * (sp.standard_gibbs_eV(t_k) + kbt * (math.log(p_i / float(sp.p_ref_bar)) - 1.0))
        return float(f_tot)

    def chemical_potentials_eV(
        self,
        partial_pressures_bar: Mapping[str, float],
        temperature_K: float,
    ) -> Dict[str, float]:
        t_k = _check_positive_finite(temperature_K, "temperature_K")
        unknown = sorted(set(partial_pressures_bar.keys()) - set(self._sp_idx.keys()))
        if unknown:
            raise ValueError(f"Unknown gas species {unknown}; available: {self.species_names}.")
        out: Dict[str, float] = {}
        for nm, p_val in partial_pressures_bar.items():
            sp = self.species[self._sp_idx[nm]]
            pf = _check_finite(p_val, f"partial_pressures_bar[{nm}]")
            if pf <= 0.0:
                out[nm] = -math.inf
            else:
                out[nm] = sp.chemical_potential_eV(t_k, pf)
        return out

    def project_solid_stoichiometry(
        self,
        composition: Mapping[str, float],
        *,
        tol: float = 1.0e-8,
    ) -> np.ndarray:
        """
        Solve stoichiometric gas-reaction vector `eta` such that `A @ eta == nu_solid`.
        Raises `ValueError` if `composition` cannot be formed from the gas species.
        """
        key = tuple(sorted((str(k), round(float(v), 12)) for k, v in composition.items() if float(v) != 0.0))
        cached = self._proj_cache.get(key)
        if cached is not None:
            return cached

        unknown_els = sorted(set(composition.keys()) - set(self._el_idx.keys()))
        if unknown_els:
            raise ValueError(
                f"Solid composition {dict(composition)} contains elements {unknown_els} absent from gas model {self.elements}."
            )
        target = np.zeros(len(self.elements), dtype=np.float64)
        for el, cnt in composition.items():
            target[self._el_idx[el]] = float(cnt)

        eta, _, _, _ = np.linalg.lstsq(self._stoich_matrix, target, rcond=1.0e-12)
        res = float(np.max(np.abs(self._stoich_matrix @ eta - target)))
        if res > float(tol):
            raise ValueError(
                f"Solid composition {dict(composition)} cannot be balanced from gas species {self.species_names} "
                f"(residual={res:.3e})."
            )
        self._proj_cache[key] = eta
        return eta

    def _gas_potential_for_composition(
        self,
        composition: Mapping[str, float],
        gas_eq: GasEquilibriumResult,
    ) -> float:
        # Check every element in composition is present in equilibrated gas
        for el, cnt in composition.items():
            if float(cnt) > 1.0e-12:
                if el not in gas_eq.element_potentials_eV or not math.isfinite(gas_eq.element_potentials_eV[el]):
                    return -math.inf
        # Verify stoichiometric reachability via active gas species
        active_cols = [i for i, nm in enumerate(self.species_names) if gas_eq.species_moles.get(nm, 0.0) > 0.0]
        if not active_cols:
            return -math.inf
        target = np.zeros(len(self.elements), dtype=np.float64)
        for el, cnt in composition.items():
            if el not in self._el_idx:
                raise ValueError(
                    f"Solid composition {dict(composition)} contains element {el!r} absent from gas model."
                )
            target[self._el_idx[el]] = float(cnt)
        a_act = self._stoich_matrix[:, active_cols]
        eta, _, rank_a, _ = np.linalg.lstsq(a_act, target, rcond=1.0e-12)
        res = float(np.max(np.abs(a_act @ eta - target)))
        if res > 1.0e-7:
            raise ValueError(
                f"Solid composition {dict(composition)} cannot be balanced from active gas species "
                f"{[self.species_names[i] for i in active_cols]} (residual={res:.3e})."
            )
        # When element potentials are uniquely determined, sum_e nu_e * lambda_e avoids clamped trace-species noise
        active_el_rows = [r for r in range(len(self.elements)) if np.any(a_act[r, :] > 0.0)]
        if rank_a == len(active_el_rows):
            return float(sum(float(cnt) * float(gas_eq.element_potentials_eV[el]) for el, cnt in composition.items() if float(cnt) > 0.0))
        # Sum_e nu_e * lambda_e equals sum_i eta_i * mu_i (exact even when A is rank-deficient)
        t_k = gas_eq.temperature_K
        mu_sum = 0.0
        for k_col, sp_idx in enumerate(active_cols):
            coeff = float(eta[k_col])
            if abs(coeff) > 1.0e-15:
                nm = self.species_names[sp_idx]
                p_i = gas_eq.partial_pressures_bar[nm]
                if p_i <= 0.0:
                    return -math.inf
                mu_sum += coeff * self.species[sp_idx].chemical_potential_eV(t_k, p_i)
        return float(mu_sum)

    def solid_driving_force_and_composition(
        self,
        solid: SolidLike,
        gas_eq: GasEquilibriumResult,
    ) -> Tuple[float, Optional[Dict[str, float]]]:
        """
        Evaluate vapor-to-solid deposition driving force `Delta G_dep = G_solid(T) - sum_e nu_e lambda_e`
        [eV / f.u.]. Negative `Delta G_dep` means the vapor is supersaturated and deposits `solid`.
        Supports both fixed-stoichiometry `SolidPhaseSpec` and continuous `SolidSolutionPhaseSpec`.
        """
        t_k = _check_positive_finite(gas_eq.temperature_K, "gas_eq.temperature_K")
        if isinstance(solid, SolidSolutionPhaseSpec):
            sub = solid.sublattice
            m_mult = float(sub.site_multiplicity)
            n_s = len(sub.species)
            eff_drive = np.full(n_s, -math.inf, dtype=np.float64)
            for idx, sp in enumerate(sub.species):
                end_comp = solid.endmember_composition(sp)
                mu_proj = self._gas_potential_for_composition(end_comp, gas_eq)
                if not math.isfinite(mu_proj):
                    continue
                res_off = (
                    _check_finite(sub.reservoir_offset_fn(sp, t_k), f"reservoir_offset_fn({sp})")
                    if sub.reservoir_offset_fn is not None
                    else 0.0
                )
                eff_drive[idx] = (mu_proj / m_mult) + res_off - float(sub.site_energies_eV[sp])
            if not np.any(np.isfinite(eff_drive)):
                return math.inf, {sp: 0.0 for sp in sub.species}
            y_opt, f_min, _res = _minimize_sublattice_free_energy(
                eff_drive, sub.interaction_matrix(), KB_EV_PER_K * t_k
            )
            dg = solid.base_gibbs_eV_per_fu(t_k) + m_mult * f_min
            return float(dg), {sp: float(y_opt[i]) for i, sp in enumerate(sub.species)}

        mu_proj = self._gas_potential_for_composition(solid.composition, gas_eq)
        if not math.isfinite(mu_proj):
            return math.inf, None
        dg = solid.gibbs_eV_per_fu(t_k) - mu_proj
        return float(dg), None

    def deposition_driving_force_eV_per_fu(
        self,
        solid: SolidLike,
        gas_eq: GasEquilibriumResult,
    ) -> float:
        dg, _ = self.solid_driving_force_and_composition(solid, gas_eq)
        return float(dg)


def solve_gas_phase_equilibrium(
    gas_model: IdealGasMixtureModel,
    feed_moles: Mapping[str, float],
    temperature_K: float,
    *,
    total_pressure_bar: Optional[float] = None,
    volume_cm3: Optional[float] = None,
    feed_mode: str = "auto",
    tol: float = 1.0e-12,
    max_iter: int = 500,
    _precomputed_g0: Optional[Sequence[float]] = None,
) -> GasEquilibriumResult:
    """
    Solve exact homogeneous ideal-gas chemical equilibrium minimizing Gibbs free energy at fixed
    `(T, P)` (`total_pressure_bar`) or Helmholtz free energy at fixed `(T, V)` (`volume_cm3`)
    via globally convergent convex-dual RAND Newton-Raphson.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    if (total_pressure_bar is None) == (volume_cm3 is None):
        raise ValueError("Specify exactly one of `total_pressure_bar` or `volume_cm3`.")
    is_isobaric = total_pressure_bar is not None
    p_target = _check_positive_finite(total_pressure_bar, "total_pressure_bar") if total_pressure_bar is not None else 0.0
    v_target = _check_positive_finite(volume_cm3, "volume_cm3") if volume_cm3 is not None else 0.0

    b_full = gas_model.resolve_element_moles(feed_moles, feed_mode=feed_mode)
    active_els = [el for el in gas_model.elements if b_full[el] > 0.0]
    active_el_set = set(active_els)
    active_sp_indices = [
        j for j, sp in enumerate(gas_model.species) if set(sp.composition.keys()) <= active_el_set
    ]
    if not active_sp_indices:
        raise ValueError(f"No gas species can be formed from active elements {active_els}.")

    a_act = np.zeros((len(active_els), len(active_sp_indices)), dtype=np.float64)
    for col, sp_idx in enumerate(active_sp_indices):
        sp = gas_model.species[sp_idx]
        for row, el in enumerate(active_els):
            a_act[row, col] = float(sp.composition.get(el, 0.0))
    b_act_raw = np.array([b_full[el] for el in active_els], dtype=np.float64)

    # Check every active element appears in at least one active species
    if np.any(np.sum(a_act, axis=1) <= 0.0):
        missing = [active_els[i] for i in range(len(active_els)) if float(np.sum(a_act[i])) <= 0.0]
        raise ValueError(f"Active element(s) {missing} cannot be accommodated by any active gas species.")

    # Exact scale invariance: normalize element inventory to sum(b_act) == 1.0 mol inside the solver
    # (and scale volume by 1 / b_total_scale in isochoric mode), then rescale species moles & volume back.
    b_total_scale = float(np.sum(b_act_raw))
    b_act = b_act_raw / b_total_scale
    v_target_scaled = v_target / b_total_scale if not is_isobaric else 0.0

    # SVD rank reduction on active stoichiometry matrix A_act; skip rotation when full row rank
    # so large-inventory elements (e.g. carrier N2) do not inject float64 round-off into trace elements.
    u_svd, s_svd, _vt_svd = np.linalg.svd(a_act, full_matrices=False)
    s_max = float(s_svd[0]) if s_svd.size else 1.0
    rank = int(np.sum(s_svd > 1.0e-11 * max(1.0, s_max)))
    if rank == len(active_els):
        u_r = np.eye(rank, dtype=np.float64)
        a_red = a_act
        b_red = b_act
    else:
        u_r = u_svd[:, :rank]
        a_red = u_r.T @ a_act  # shape (rank, M_act)
        b_red = u_r.T @ b_act  # shape (rank,)

    proj_err = float(np.max(np.abs(b_act - u_r @ b_red)))
    if proj_err > 1.0e-8 * max(1.0e-300, float(np.max(b_act))):
        raise ValueError(
            f"Element feed { {el: b_full[el] for el in active_els} } is stoichiometrically inconsistent "
            f"with gas species {[gas_model.species_names[i] for i in active_sp_indices]} (residual={proj_err:.3e})."
        )

    kbt = KB_EV_PER_K * t_k
    m_act = len(active_sp_indices)
    # Cache standard Gibbs energies at t_k once per active species to avoid redundant callbacks
    if _precomputed_g0 is not None:
        g0_act = np.array([float(_precomputed_g0[j]) for j in active_sp_indices], dtype=np.float64)
    else:
        g0_act = np.array([gas_model.species[j].standard_gibbs_eV(t_k) for j in active_sp_indices], dtype=np.float64)
    p_ref_act = np.array([float(gas_model.species[j].p_ref_bar) for j in active_sp_indices], dtype=np.float64)
    # Dimensionless standard chemical potential c_i = mu_i^0(T) / (k_B T) - ln(p_ref_i)
    # so p_i = exp((A_red^T psi)_i - c_i) [bar] and n_i = exp(u + (A_red^T psi)_i - c_i) [mol] with u = ln(kappa)
    c_vec = g0_act / kbt - np.log(p_ref_act)

    b_scale = max(1.0e-300, float(np.linalg.norm(b_red)))
    b_norm_inf = max(1.0e-300, float(np.max(np.abs(b_red))))

    # Fast exact path when rank == M_act (stoichiometrically unique species moles)
    unique_moles: Optional[np.ndarray] = None
    if rank == m_act:
        n_uniq = np.linalg.solve(a_red, b_red)
        if np.any(n_uniq <= -1.0e-10 * b_norm_inf):
            raise ValueError(
                f"Element feed requires negative species moles {n_uniq.tolist()} for species "
                f"{[gas_model.species_names[i] for i in active_sp_indices]}."
            )
        n_uniq = np.maximum(1.0e-300, n_uniq)
        unique_moles = n_uniq

    def _solve_isochoric_for_u(
        u_val: float, psi_init: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Minimize strictly convex Phi(psi) = sum_i exp(u + (A_red^T psi)_i - c_i) - b_red^T psi."""
        if unique_moles is not None:
            n_u = unique_moles.copy()
            # A_red^T psi = ln(n_u) - u + c_vec
            psi_u = np.linalg.solve(a_red.T, np.log(n_u) - u_val + c_vec)
            h_u = a_red @ (n_u[:, None] * a_red.T)
            return psi_u, n_u, h_u, np.zeros(rank, dtype=np.float64)

        if psi_init is not None:
            psi = psi_init.copy()
        else:
            avg_n = max(1.0e-30, float(np.sum(b_act)) / max(1.0, float(np.sum(a_act))))
            rhs0 = c_vec - u_val + math.log(avg_n)
            psi, _, _, _ = np.linalg.lstsq(a_red.T, rhs0, rcond=1.0e-12)

        def _eval_phi_and_n(psi_v: np.ndarray) -> Tuple[float, np.ndarray]:
            arg = u_val + (a_red.T @ psi_v) - c_vec
            if float(np.max(arg)) > 650.0:
                return math.inf, np.empty(0, dtype=np.float64)
            n_v = np.exp(np.maximum(-700.0, arg))
            phi_v = float(np.sum(n_v) - np.dot(b_red, psi_v))
            return phi_v, n_v

        phi, n_vec = _eval_phi_and_n(psi)
        # If initial guess overflowed, rescale uniformly along atom-count direction
        if not math.isfinite(phi):
            rhs0 = c_vec - u_val
            psi, _, _, _ = np.linalg.lstsq(a_red.T, rhs0, rcond=1.0e-12)
            phi, n_vec = _eval_phi_and_n(psi)
            while not math.isfinite(phi):
                psi *= 0.5
                phi, n_vec = _eval_phi_and_n(psi)

        grad = a_red @ n_vec - b_red
        h_mat = a_red @ (n_vec[:, None] * a_red.T)

        el_scales = np.maximum(b_act, 1.0e-300)
        for _ in range(int(max_iter)):
            grad = a_red @ n_vec - b_red
            h_mat = a_red @ (n_vec[:, None] * a_red.T)
            h_mat = 0.5 * (h_mat + h_mat.T)
            g_inf = float(np.max(np.abs(grad)))
            rel_el_inf = float(np.max(np.abs(a_act @ n_vec - b_act) / el_scales))

            # Symmetrically pre-equilibrate Hessian by diagonal so trace elements (e.g. 1e-15 mol)
            # are never drowned out by major carrier gases during eigendecomposition.
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(h_mat), 1.0e-300))
            h_sc = (d_inv[:, None] * h_mat) * d_inv[None, :]
            h_sc = 0.5 * (h_sc + h_sc.T)
            evals_sc, evecs_sc = np.linalg.eigh(h_sc)
            ev_sc_max = max(1.0e-300, float(np.max(np.abs(evals_sc))))
            if float(evals_sc[0]) <= 1.0e-14 * ev_sc_max:
                evals_sc_reg = np.maximum(evals_sc, max(1.0e-14 * ev_sc_max, 1.0e-300))
            else:
                evals_sc_reg = evals_sc
            g_sc = d_inv * grad
            step = -d_inv * (evecs_sc @ ((evecs_sc.T @ g_sc) / evals_sc_reg))

            if g_inf <= float(tol) * b_norm_inf and rel_el_inf <= float(tol) and float(np.max(np.abs(step))) <= 1.0e-7:
                break

            # Cap maximum log-mole change per step for overflow stability
            d_arg = a_red.T @ step
            max_darg = float(np.max(np.abs(d_arg)))
            if max_darg > 35.0:
                step = step * (35.0 / max_darg)

            slope = float(np.dot(grad, step))
            if slope >= 0.0:
                step = -grad / max(1.0e-300, float(np.linalg.norm(grad)))
                slope = float(np.dot(grad, step))

            # Round-off allowance for large |mu| / kT (e.g. DFT total-energy references)
            phi_slack = 4.0e-15 * (abs(phi) + float(np.dot(np.abs(b_red), np.abs(psi))) + float(np.sum(n_vec)))
            alpha = 1.0
            accepted = False
            for _ls in range(45):
                psi_try = psi + alpha * step
                phi_try, n_try = _eval_phi_and_n(psi_try)
                if math.isfinite(phi_try) and (
                    phi_try <= phi + 1.0e-4 * alpha * slope + phi_slack
                    or (phi_try < phi + phi_slack and alpha < 1.0e-7)
                ):
                    psi, phi, n_vec = psi_try, phi_try, n_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        grad = a_red @ n_vec - b_red
        h_mat = 0.5 * ((a_red @ (n_vec[:, None] * a_red.T)) + (a_red @ (n_vec[:, None] * a_red.T)).T)

        # Log-sum-exp nullspace polish for exact stoichiometric feeds with ultra-trace dissociation
        # (e.g. SiCl4/Ar or AlCl3/Ar at 300-1000 K where n_trace ~ 1e-35 << eps_mach * n_major).
        # Pre-equilibrate h_mat by its diagonal so trace elements (1e-15 mol) keep scaled eigenvalue ~1
        # and are NEVER mistaken for stoichiometric nullspace directions.
        d_inv_p = 1.0 / np.sqrt(np.maximum(np.diag(h_mat), 1.0e-300))
        h_sc_p = (d_inv_p[:, None] * h_mat) * d_inv_p[None, :]
        h_sc_p = 0.5 * (h_sc_p + h_sc_p.T)
        ev_post, evec_post = np.linalg.eigh(h_sc_p)
        ev_post_max = max(1.0e-300, float(np.max(np.abs(ev_post))))
        null_cols = [k for k in range(rank) if ev_post[k] < 1.0e-12 * ev_post_max]
        if null_cols:
            # Keep only nullspace directions orthogonal to b_red (relative to touched elements) and major species
            major_mask = n_vec > 1.0e-12 * b_scale
            keep_q = []
            for k_col in null_cols:
                qv_raw = d_inv_p * evec_post[:, k_col]
                qn = float(np.linalg.norm(qv_raw))
                if qn <= 1.0e-300:
                    continue
                qv = qv_raw / qn
                b_touched = max(1.0e-300, float(np.dot(np.abs(b_red), np.abs(qv))))
                if abs(float(np.dot(b_red, qv))) <= 1.0e-12 * b_touched:
                    if not np.any(major_mask) or float(np.max(np.abs(a_red[:, major_mask].T @ qv))) <= 1.0e-9:
                        keep_q.append(qv)
            if keep_q:
                q_null = np.column_stack(keep_q)  # (rank, d_null)
                a_null = q_null.T @ a_red  # (d_null, m_act)
                trace_mask = np.max(np.abs(a_null), axis=0) > 1.0e-9
                if np.any(trace_mask):
                    a_tr = a_null[:, trace_mask]  # (d_null, m_tr)
                    base_arg = (a_red[:, trace_mask].T @ psi) + u_val - c_vec[trace_mask]
                    d_null = q_null.shape[1]
                    z_vec = np.zeros(d_null, dtype=np.float64)

                    def _lse_eval(zv: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
                        arg_t = base_arg + (a_tr.T @ zv)
                        m_max = float(np.max(arg_t))
                        ex = np.exp(arg_t - m_max)
                        s_ex = float(np.sum(ex))
                        w_t = ex / s_ex
                        lse = m_max + math.log(s_ex)
                        g_z = a_tr @ w_t
                        h_z = a_tr @ (w_t[:, None] * a_tr.T) - np.outer(g_z, g_z)
                        h_z = 0.5 * (h_z + h_z.T)
                        return lse, g_z, h_z

                    lse_cur, g_z, h_z = _lse_eval(z_vec)
                    for _ in range(60):
                        if float(np.max(np.abs(g_z))) <= 1.0e-11:
                            break
                        ev_z, evec_z = np.linalg.eigh(h_z)
                        ev_z_reg = np.maximum(ev_z, max(1.0e-12 * max(1.0e-30, float(np.max(np.abs(ev_z)))), 1.0e-15))
                        dz = -(evec_z @ ((evec_z.T @ g_z) / ev_z_reg))
                        max_da = float(np.max(np.abs(a_tr.T @ dz)))
                        if max_da > 30.0:
                            dz = dz * (30.0 / max_da)
                        slope_z = float(np.dot(g_z, dz))
                        if slope_z >= 0.0:
                            dz = -g_z / max(1.0e-30, float(np.linalg.norm(g_z)))
                            slope_z = float(np.dot(g_z, dz))
                        al_z = 1.0
                        acc_z = False
                        for _lsz in range(30):
                            z_try = z_vec + al_z * dz
                            lse_try, g_try, h_try = _lse_eval(z_try)
                            if math.isfinite(lse_try) and lse_try <= lse_cur + 1.0e-4 * al_z * slope_z + 1.0e-14:
                                z_vec, lse_cur, g_z, h_z = z_try, lse_try, g_try, h_try
                                acc_z = True
                                break
                            al_z *= 0.5
                        if not acc_z:
                            break
                    psi_polished = psi + q_null @ z_vec
                    phi_pol, n_pol = _eval_phi_and_n(psi_polished)
                    if math.isfinite(phi_pol) and float(np.max(np.abs(a_red @ n_pol - b_red))) <= max(
                        1.0e-6, 1.0e3 * float(tol)
                    ) * b_scale:
                        psi, n_vec = psi_polished, n_pol
                        grad = a_red @ n_vec - b_red
                        h_mat = 0.5 * ((a_red @ (n_vec[:, None] * a_red.T)) + (a_red @ (n_vec[:, None] * a_red.T)).T)

        if float(np.max(np.abs(grad))) > max(1.0e-6, 1.0e3 * float(tol)) * b_scale:
            raise ValueError(
                "Gas-phase equilibrium failed to satisfy element conservation "
                f"(residual={float(np.max(np.abs(grad))):.3e}); feed may be stoichiometrically infeasible."
            )
        return psi, n_vec, h_mat, grad

    if not is_isobaric:
        u_sol = math.log(v_target_scaled / (R_BAR_CM3_PER_MOL_K * t_k))
        psi_sol, n_act_unit, _h_sol, _g_sol = _solve_isochoric_for_u(u_sol)
        n_tot_unit = float(np.sum(n_act_unit))
        p_tot_sol = float(n_tot_unit * math.exp(-u_sol))
        v_sol = float(v_target)
    else:
        # Outer 1D strictly decreasing root: f(u) = ln(P_tot(u)) - ln(p_target) = 0
        # Exact analytical derivative: f'(u) = -(b_red^T H^{-1} b_red) / sum(n_act_unit) < 0
        mean_atoms = max(1.0, float(np.mean(np.sum(a_act, axis=0))))
        est_ntot = max(1.0e-30, float(np.sum(b_act)) / mean_atoms)
        u_cur = math.log(est_ntot / p_target)
        psi_warm: Optional[np.ndarray] = None
        u_lo: Optional[float] = None  # f(u_lo) > 0
        u_hi: Optional[float] = None  # f(u_hi) < 0

        psi_sol = np.zeros(rank, dtype=np.float64)
        n_act_unit = np.zeros(m_act, dtype=np.float64)
        p_tot_sol = p_target
        ln_pt = math.log(p_target)

        for _outer in range(60):
            psi_sol, n_act_unit, h_mat, _ = _solve_isochoric_for_u(u_cur, psi_warm)
            psi_warm = psi_sol
            n_tot_unit = float(np.sum(n_act_unit))
            ln_p_cur = math.log(max(1.0e-300, n_tot_unit)) - u_cur
            f_val = ln_p_cur - ln_pt
            if abs(f_val) <= float(tol):
                p_tot_sol = float(math.exp(ln_p_cur))
                break
            if f_val > 0.0:
                u_lo = u_cur if u_lo is None else max(u_lo, u_cur)
            else:
                u_hi = u_cur if u_hi is None else min(u_hi, u_cur)

            # Exact derivative f'(u)
            evals, evecs = np.linalg.eigh(h_mat)
            ev_safe = np.maximum(evals, 1.0e-18 * max(1.0e-300, float(np.max(evals))))
            h_inv_b = evecs @ ((evecs.T @ b_red) / ev_safe)
            df_du = -float(np.dot(b_red, h_inv_b)) / max(1.0e-300, n_tot_unit)
            df_du = min(-1.0e-6, max(-1.5, df_du))

            du = -f_val / df_du
            du = max(-20.0, min(20.0, du))
            u_cand = u_cur + du
            if u_lo is not None and u_hi is not None:
                if not (u_lo < u_cand < u_hi):
                    u_cand = 0.5 * (u_lo + u_hi)
            u_cur = u_cand
        else:
            p_tot_sol = float(np.sum(n_act_unit) * math.exp(-u_cur))
            if abs(math.log(p_tot_sol) - ln_pt) > 1.0e-7:
                raise RuntimeError(
                    f"Isobaric gas equilibrium failed to match P={p_target} bar (got {p_tot_sol:.6e} bar)."
                )
        u_sol = u_cur
        v_sol = float(math.exp(u_sol) * R_BAR_CM3_PER_MOL_K * t_k * b_total_scale)

    # Rescale unit-inventory species moles back to physical feed scale
    n_act = n_act_unit * b_total_scale

    # Assemble full dictionaries and audit raw conservation & KKT stationarity
    n_tot_final = float(np.sum(n_act))
    sp_moles: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}
    sp_fracs: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}
    sp_press: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}

    for col, sp_idx in enumerate(active_sp_indices):
        nm = gas_model.species_names[sp_idx]
        ni = float(n_act[col])
        sp_moles[nm] = ni
        sp_fracs[nm] = ni / n_tot_final
        sp_press[nm] = (ni / n_tot_final) * p_tot_sol

    lam_act = kbt * (u_r @ psi_sol)
    el_pots: Dict[str, float] = {el: -math.inf for el in gas_model.elements}
    for row, el in enumerate(active_els):
        el_pots[el] = float(lam_act[row])

    cons_err = float(np.max(np.abs(a_act @ n_act - b_act_raw)))
    kkt_res = 0.0
    g_ev = 0.0
    f_ev = 0.0
    rt_over_v = (R_BAR_CM3_PER_MOL_K * t_k) / max(1.0e-300, v_sol)
    for col, sp_idx in enumerate(active_sp_indices):
        nm = gas_model.species_names[sp_idx]
        ni = float(n_act[col])
        g0_i = float(g0_act[col])
        pref_i = float(p_ref_act[col])
        pi = sp_press[nm]
        if sp_fracs[nm] > 1.0e-30 and pi > 0.0:
            mu_i = g0_i + kbt * math.log(pi / pref_i)
            lam_dot = float(np.dot(a_act[:, col], lam_act))
            err_i = abs(mu_i - lam_dot)
            if err_i > kkt_res:
                kkt_res = err_i
        if ni > 0.0 and pi > 0.0:
            g_ev += ni * (g0_i + kbt * math.log(pi / pref_i))
            pi_v = ni * rt_over_v
            f_ev += ni * (g0_i + kbt * (math.log(pi_v / pref_i) - 1.0))

    return GasEquilibriumResult(
        temperature_K=t_k,
        total_pressure_bar=float(p_tot_sol),
        volume_cm3=float(v_sol),
        total_gas_moles=float(n_tot_final),
        species_moles=sp_moles,
        mole_fractions=sp_fracs,
        partial_pressures_bar=sp_press,
        element_potentials_eV=el_pots,
        gibbs_free_energy_eV=float(g_ev),
        helmholtz_free_energy_eV=float(f_ev),
        element_conservation_max_error=float(cons_err),
        kkt_max_residual_eV=float(kkt_res),
    )


# ============================================================================
# 2. Sublimation Vapor Pressure, Dew-Point Condensation & CVD Phase Diagrams
# ============================================================================


@dataclass(frozen=True)
class SublimationEquilibriumResult:
    """Congruent or dissociative solid-vapor sublimation equilibrium pressure at `temperature_K`."""

    solid_name: str
    temperature_K: float
    equilibrium_vapor_pressure_bar: float
    partial_pressures_bar: Dict[str, float]
    dominant_vapor_species: str
    clausius_clapeyron_dlnP_dinvT_K: float
    effective_sublimation_enthalpy_eV_per_mol_gas: float


def solve_equilibrium_vapor_pressure(
    gas_model: IdealGasMixtureModel,
    solid: SolidPhaseSpec,
    temperature_K: float,
    *,
    p_min_bar: float = 1.0e-22,
    p_max_bar: float = 1.0e6,
    tol: float = 1.0e-12,
) -> SublimationEquilibriumResult:
    """
    Solve the exact congruent (or dissociative) equilibrium vapor pressure `P_eq(T)` [bar]
    of `solid` in equilibrium with its stoichiometric vapor in `gas_model`, where
    `Delta G_dep(solid; b = solid.composition, T, P_eq) == 0`.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_lo = _check_positive_finite(p_min_bar, "p_min_bar")
    p_hi = _check_positive_finite(p_max_bar, "p_max_bar")
    if p_hi <= p_lo:
        raise ValueError(f"p_max_bar ({p_hi}) must exceed p_min_bar ({p_lo}).")

    def _solve_p_at_t(tk: float) -> Tuple[float, GasEquilibriumResult]:
        def _dg_at_lnp(ln_p: float) -> Tuple[float, GasEquilibriumResult]:
            eq = solve_gas_phase_equilibrium(
                gas_model,
                solid.composition,
                tk,
                total_pressure_bar=math.exp(ln_p),
                feed_mode="elements",
                tol=min(1.0e-12, float(tol)),
            )
            dg = gas_model.deposition_driving_force_eV_per_fu(solid, eq)
            return dg, eq

        a_lp = math.log(p_lo)
        b_lp = math.log(p_hi)
        dg_a, _ = _dg_at_lnp(a_lp)
        for _ in range(12):
            if dg_a > 0.0:
                break
            a_lp -= 15.0
            dg_a, _ = _dg_at_lnp(a_lp)
        dg_b, _ = _dg_at_lnp(b_lp)
        for _ in range(12):
            if dg_b < 0.0:
                break
            b_lp += 15.0
            dg_b, _ = _dg_at_lnp(b_lp)

        if not (dg_a > 0.0 > dg_b):
            raise RuntimeError(
                f"Could not bracket equilibrium vapor pressure for {solid.name!r} at T={tk:.2f} K "
                f"(dg_lo={dg_a:.3e}, dg_hi={dg_b:.3e})."
            )

        # Bisection on ln P (strictly decreasing dg(ln P))
        eq_mid = None
        for _ in range(80):
            mid = 0.5 * (a_lp + b_lp)
            dg_m, eq_mid = _dg_at_lnp(mid)
            if abs(dg_m) <= float(tol) or (b_lp - a_lp) <= 1.0e-13 * max(1.0, abs(mid)):
                return float(math.exp(mid)), eq_mid
            if dg_m > 0.0:
                a_lp = mid
            else:
                b_lp = mid
        mid_f = 0.5 * (a_lp + b_lp)
        _, eq_f = _dg_at_lnp(mid_f)
        return float(math.exp(mid_f)), eq_f

    p_eq, eq_res = _solve_p_at_t(t_k)

    # Central finite-difference Clausius-Clapeyron slope: -d(ln P)/d(1/T) = T^2 * d(ln P)/dT
    dt = max(0.05, 1.0e-4 * t_k)
    p_plus, _ = _solve_p_at_t(t_k + dt)
    p_minus, _ = _solve_p_at_t(t_k - dt)
    dlnp_dinvt = (math.log(p_plus) - math.log(p_minus)) / (1.0 / (t_k - dt) - 1.0 / (t_k + dt))
    dh_eff = float(KB_EV_PER_K * dlnp_dinvt)

    dom_sp = max(eq_res.partial_pressures_bar.items(), key=lambda kv: kv[1])[0]
    return SublimationEquilibriumResult(
        solid_name=solid.name,
        temperature_K=t_k,
        equilibrium_vapor_pressure_bar=float(p_eq),
        partial_pressures_bar=dict(eq_res.partial_pressures_bar),
        dominant_vapor_species=dom_sp,
        clausius_clapeyron_dlnP_dinvT_K=float(dlnp_dinvt),
        effective_sublimation_enthalpy_eV_per_mol_gas=dh_eff,
    )


def solve_condensation_temperature(
    gas_model: IdealGasMixtureModel,
    solid: SolidLike,
    feed_moles: Mapping[str, float],
    *,
    total_pressure_bar: float,
    feed_mode: str = "auto",
    t_min_K: float = 300.0,
    t_max_K: float = 3500.0,
    n_scan: int = 80,
    deposition_regime: str = "cooling",
) -> Optional[float]:
    """
    Find the vapor-solid condensation / deposition onset temperature `T_cond` in `[t_min_K, t_max_K]`
    where `Delta G_dep(solid; feed_moles, T, total_pressure_bar)` crosses zero:

      - `deposition_regime="cooling"`: exothermic condensation / PVT dew point (highest `T` where
        `Delta G_dep` transitions from `> 0` above to `<= 0` below).
      - `deposition_regime="heating"`: endothermic / pyrolytic CVD deposition onset (lowest `T`
        where `Delta G_dep` transitions from `> 0` below to `<= 0` above).
      - `deposition_regime="any"`: returns `"cooling"` root if found, else `"heating"` root.
    """
    t_lo = _check_positive_finite(t_min_K, "t_min_K")
    t_hi = _check_positive_finite(t_max_K, "t_max_K")
    if t_hi <= t_lo:
        raise ValueError(f"Invalid temperature bracket [{t_lo}, {t_hi}] K.")
    p_bar = _check_positive_finite(total_pressure_bar, "total_pressure_bar")
    reg = str(deposition_regime).strip().lower()
    if reg not in ("cooling", "heating", "any"):
        raise ValueError(f"deposition_regime must be 'cooling', 'heating', or 'any'; got {deposition_regime!r}.")

    b_feed = gas_model.resolve_element_moles(feed_moles, feed_mode=feed_mode)

    def _f(tk: float) -> float:
        eq = solve_gas_phase_equilibrium(
            gas_model, b_feed, tk, total_pressure_bar=p_bar, feed_mode="elements"
        )
        return gas_model.deposition_driving_force_eV_per_fu(solid, eq)

    def _bisect_bracket(t_unsat: float, t_sat: float) -> float:
        a_u, b_s = t_unsat, t_sat
        for _ in range(52):
            mid = 0.5 * (a_u + b_s)
            fm = _f(mid)
            if abs(fm) <= 1.0e-12 or abs(b_s - a_u) <= 1.0e-10 * max(1.0, mid):
                return float(mid)
            if fm <= 0.0:
                b_s = mid
            else:
                a_u = mid
        return float(0.5 * (a_u + b_s))

    n_pts = max(12, int(n_scan))
    grid = np.linspace(t_lo, t_hi, n_pts)
    vals = [_f(float(tk)) for tk in grid]

    cooling_root: Optional[float] = None
    if reg in ("cooling", "any"):
        for k in range(n_pts - 1, 0, -1):
            f_hi_k = vals[k]
            f_lo_k = vals[k - 1]
            if math.isfinite(f_hi_k) and math.isfinite(f_lo_k) and f_lo_k <= 0.0 < f_hi_k:
                cooling_root = _bisect_bracket(float(grid[k]), float(grid[k - 1]))
                break
        if reg == "cooling" or cooling_root is not None:
            return cooling_root

    if reg in ("heating", "any"):
        for k in range(n_pts - 1):
            f_lo_k = vals[k]
            f_hi_k = vals[k + 1]
            if math.isfinite(f_lo_k) and math.isfinite(f_hi_k) and f_hi_k <= 0.0 < f_lo_k:
                return _bisect_bracket(float(grid[k]), float(grid[k + 1]))

    return None


@dataclass(frozen=True)
class CVDPhasePointResult:
    """Vapor-solid phase stability and single-phase CVD deposition audit at one `(feed, T, P)` point."""

    temperature_K: float
    total_pressure_bar: float
    gas_equilibrium: GasEquilibriumResult
    primary_depositing_phase: Optional[str]
    supersaturated_phases: Tuple[str, ...]
    driving_forces_eV_per_fu: Dict[str, float]
    driving_forces_eV_per_atom: Dict[str, float]
    solid_solution_site_fractions: Dict[str, Dict[str, float]]
    is_single_phase_deposition: bool
    parasitic_margin_eV_per_atom: float
    equilibrium_condensed_phases: Tuple[str, ...] = ()
    deposited_solid_moles: Dict[str, float] = field(default_factory=dict)
    inlet_supersaturated_phases: Tuple[str, ...] = ()
    immiscible_phase_splits: Dict[str, Tuple[Tuple[float, Dict[str, float]], ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class CVDDepositionMapResult:
    """Grid map of primary depositing phases and single-phase CVD windows."""

    points: Tuple[CVDPhasePointResult, ...]
    target_phase: Optional[str]
    target_single_phase_fraction: float
    max_target_parasitic_margin_eV_per_atom: float
    optimal_target_point: Optional[CVDPhasePointResult]


def _solid_atoms_per_fu(solid: SolidLike, site_fracs: Optional[Mapping[str, float]] = None) -> float:
    if isinstance(solid, SolidSolutionPhaseSpec):
        if site_fracs is not None:
            comp = solid.composition_for_site_fractions(site_fracs)
            return float(sum(comp.values()))
        return float(sum(solid.fixed_composition.values()) + solid.sublattice.site_multiplicity)
    return float(solid.atoms_per_fu)


def _solve_multiphase_cvd_equilibrium(
    gas_model: IdealGasMixtureModel,
    solids: Sequence[SolidLike],
    b_feed_full: Mapping[str, float],
    temperature_K: float,
    total_pressure_bar: float,
    eq_inlet: GasEquilibriumResult,
) -> Tuple[
    GasEquilibriumResult,
    Dict[str, float],
    Dict[str, Dict[str, float]],
    bool,
    Dict[str, Tuple[Tuple[float, Dict[str, float]], ...]],
]:
    """
    Minimize total multiphase Gibbs free energy `G_gas(n_gas, T, P) + sum_k m_k G_{S_k}(T)`
    subject to element conservation `A n_gas + sum_k m_k nu_k = b_feed` and `n_gas >= 0, m_k >= 0`
    using an origin-invariant dual-potential (elemental chemical potentials `lambda`, log total gas
    moles `ln N_g`, and active condensed amounts `m_A`) active-set Newton KKT solver with exact
    continuous solid-solution Hessian and common-tangent miscibility-gap phase splitting.
    """
    active_els = [el for el in gas_model.elements if b_feed_full.get(el, 0.0) > 0.0]
    active_el_set = set(active_els)
    el_idx = {el: i for i, el in enumerate(active_els)}
    b_raw = np.array([float(b_feed_full[el]) for el in active_els], dtype=np.float64)
    b_scale = float(np.sum(b_raw))
    b0 = b_raw / b_scale

    active_sp_indices = [
        j for j, sp in enumerate(gas_model.species) if set(sp.composition.keys()) <= active_el_set
    ]
    a_act = np.zeros((len(active_els), len(active_sp_indices)), dtype=np.float64)
    for col, sp_idx in enumerate(active_sp_indices):
        sp = gas_model.species[sp_idx]
        for row, el in enumerate(active_els):
            a_act[row, col] = float(sp.composition.get(el, 0.0))
    u_svd, s_svd, _ = np.linalg.svd(a_act, full_matrices=False)
    rank = int(np.sum(s_svd > 1.0e-11 * max(1.0, float(s_svd[0]) if s_svd.size else 1.0)))
    u_r = u_svd[:, :rank]
    a_red = u_r.T @ a_act
    b_red = u_r.T @ b0
    kbt = KB_EV_PER_K * float(temperature_K)

    # Origin-invariant elemental reference baseline from inlet gas equilibrium:
    # shifts of arbitrary elemental energy zeros (e.g. pseudopotential total energies) cancel identically.
    mu_ref_act = np.array([float(eq_inlet.element_potentials_eV[el]) for el in active_els], dtype=np.float64)
    g0_all = [float(sp.standard_gibbs_eV(temperature_K)) for sp in gas_model.species]
    p_tot = float(total_pressure_bar)
    g_gas_red_kbt = np.zeros(len(active_sp_indices), dtype=np.float64)
    for col, sp_idx in enumerate(active_sp_indices):
        sp = gas_model.species[sp_idx]
        g_tilde_j = (
            g0_all[sp_idx]
            + kbt * math.log(p_tot / float(sp.p_ref_bar))
            - float(np.dot(a_act[:, col], mu_ref_act))
        )
        g_gas_red_kbt[col] = g_tilde_j / kbt

    def _comp_to_act_vec(comp: Mapping[str, float]) -> Optional[np.ndarray]:
        v = np.zeros(len(active_els), dtype=np.float64)
        for el, cnt in comp.items():
            fc = float(cnt)
            if fc > 0.0:
                if el not in el_idx:
                    return None
                v[el_idx[el]] = fc
        if float(np.sum(v)) <= 0.0:
            return None
        try:
            gas_model._gas_potential_for_composition(comp, eq_inlet)
        except ValueError:
            return None
        return v

    def _ss_gibbs_eV_per_fu(sol_s: SolidSolutionPhaseSpec, y_map: Mapping[str, float]) -> float:
        sub = sol_s.sublattice
        y_v = np.array([max(0.0, float(y_map.get(sp, 0.0))) for sp in sub.species], dtype=np.float64)
        y_v = y_v / max(1.0e-300, float(np.sum(y_v)))
        g_sites = np.array(
            [
                float(sub.site_energies_eV[sp])
                - (
                    float(sub.reservoir_offset_fn(sp, temperature_K))
                    if sub.reservoir_offset_fn is not None
                    else 0.0
                )
                for sp in sub.species
            ],
            dtype=np.float64,
        )
        om_mat = sub.interaction_matrix()
        ent = float(np.sum(np.where(y_v > 0.0, y_v * np.log(np.maximum(1.0e-300, y_v)), 0.0)))
        f_sub = float(np.dot(y_v, g_sites) + kbt * ent + 0.5 * float(y_v @ (om_mat @ y_v)))
        return float(sol_s.base_gibbs_eV_per_fu(temperature_K) + float(sub.site_multiplicity) * f_sub)

    def _pair_binodal(om: float) -> Optional[Tuple[float, float]]:
        """Exact symmetric regular-solution binodal `(y_lo, y_hi)` when `omega > 2 k_B T`."""
        if om <= 2.0 * kbt * (1.0 + 1.0e-7):
            return None
        w_om = om / kbt
        lo, hi = 1.0e-14, 0.5 - 1.0e-12
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if math.log(mid / (1.0 - mid)) + w_om * (1.0 - 2.0 * mid) < 0.0:
                lo = mid
            else:
                hi = mid
        y_lo = 0.5 * (lo + hi)
        return (y_lo, 1.0 - y_lo)

    def _binary_binodal(sol_s: SolidSolutionPhaseSpec) -> Optional[Tuple[float, float]]:
        """Exact symmetric regular-solution binodal `(y_lo, y_hi)` when `omega > 2 k_B T`."""
        sub = sol_s.sublattice
        if len(sub.species) != 2:
            return None
        om_mat = sub.interaction_matrix()
        return _pair_binodal(float(om_mat[0, 1]))

    def _gas_from_lam(lam_red: np.ndarray, eta: float) -> Tuple[np.ndarray, float]:
        log_x = a_red.T @ lam_red - g_gas_red_kbt
        x = np.exp(np.clip(log_x, -700.0, 50.0))
        n_g = math.exp(max(-700.0, min(50.0, float(eta))))
        return x, n_g

    def _build_gas_result(
        lam_red: np.ndarray,
        eta: float,
        *,
        element_conservation_max_error: float = 0.0,
    ) -> GasEquilibriumResult:
        x, n_g = _gas_from_lam(lam_red, eta)
        x_sum = max(1.0e-300, float(np.sum(x)))
        x_norm = x / x_sum
        n_tot_phys = max(1.0e-300, n_g * b_scale)
        lam_act = mu_ref_act + kbt * (u_r @ lam_red)
        el_pots: Dict[str, float] = {el: -math.inf for el in gas_model.elements}
        for row, el in enumerate(active_els):
            el_pots[el] = float(lam_act[row])

        sp_moles: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}
        sp_fracs: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}
        sp_press: Dict[str, float] = {nm: 0.0 for nm in gas_model.species_names}
        v_cm3 = n_tot_phys * R_BAR_CM3_PER_MOL_K * float(temperature_K) / max(1.0e-300, p_tot)
        rt_over_v = (R_BAR_CM3_PER_MOL_K * float(temperature_K)) / max(1.0e-300, v_cm3)
        g_ev = 0.0
        f_ev = 0.0
        kkt_res = 0.0
        for col, sp_idx in enumerate(active_sp_indices):
            nm = gas_model.species_names[sp_idx]
            xi = float(x_norm[col])
            ni = xi * n_tot_phys
            pi = xi * p_tot
            sp_moles[nm] = ni
            sp_fracs[nm] = xi
            sp_press[nm] = pi
            g0_i = g0_all[sp_idx]
            pref_i = float(gas_model.species[sp_idx].p_ref_bar)
            if xi > 1.0e-30 and pi > 0.0:
                mu_i = g0_i + kbt * math.log(pi / pref_i)
                lam_dot = float(np.dot(a_act[:, col], lam_act))
                err_i = abs(mu_i - lam_dot)
                if err_i > kkt_res:
                    kkt_res = err_i
            if ni > 0.0 and pi > 0.0:
                g_ev += ni * (g0_i + kbt * math.log(pi / pref_i))
                pi_v = ni * rt_over_v
                f_ev += ni * (g0_i + kbt * (math.log(pi_v / pref_i) - 1.0))

        return GasEquilibriumResult(
            temperature_K=float(temperature_K),
            total_pressure_bar=p_tot,
            volume_cm3=float(v_cm3),
            total_gas_moles=float(n_tot_phys),
            species_moles=sp_moles,
            mole_fractions=sp_fracs,
            partial_pressures_bar=sp_press,
            element_potentials_eV=el_pots,
            gibbs_free_energy_eV=float(g_ev),
            helmholtz_free_energy_eV=float(f_ev),
            element_conservation_max_error=float(element_conservation_max_error),
            kkt_max_residual_eV=float(kkt_res),
        )

    # Pre-validate reachable candidate solids
    sol_by_name = {s.name: s for s in solids}
    ss_fracs_out: Dict[str, Dict[str, float]] = {}
    reachable_solids: List[SolidLike] = []
    for sol in solids:
        if isinstance(sol, SolidSolutionPhaseSpec):
            try:
                dg_s, y_eq = gas_model.solid_driving_force_and_composition(sol, eq_inlet)
            except ValueError:
                dg_s, y_eq = math.inf, None
            if y_eq is not None and math.isfinite(dg_s):
                ss_fracs_out[sol.name] = dict(y_eq)
                reachable_solids.append(sol)
        else:
            if _comp_to_act_vec(sol.composition) is not None:
                reachable_solids.append(sol)

    if not reachable_solids:
        return eq_inlet, {}, ss_fracs_out, False, {}

    def _make_fixed_item(
        name: str,
        comp: Mapping[str, float],
        g_val: float,
        *,
        site_fracs: Optional[Dict[str, float]] = None,
        binodal_parent: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        nu_act = _comp_to_act_vec(comp)
        if nu_act is None:
            return None
        return {
            "kind": "fixed",
            "name": name,
            "nu_act": nu_act,
            "nu_red": u_r.T @ nu_act,
            "g_tilde": float(g_val - float(np.dot(nu_act, mu_ref_act))),
            "atoms": float(np.sum(nu_act)),
            "site_fracs": (dict(site_fracs) if site_fracs is not None else None),
            "binodal_parent": binodal_parent,
        }

    def _make_ss_item(sol_s: SolidSolutionPhaseSpec) -> Optional[Dict[str, Any]]:
        sub = sol_s.sublattice
        m_mult = float(sub.site_multiplicity)
        g_base = float(sol_s.base_gibbs_eV_per_fu(temperature_K))
        sp_keep: List[str] = []
        idx_keep: List[int] = []
        nu_act_cols: List[np.ndarray] = []
        g_end_tildes: List[float] = []
        atoms_end: List[float] = []
        for idx_sp, sp in enumerate(sub.species):
            end_c = sol_s.endmember_composition(sp)
            nu_a = _comp_to_act_vec(end_c)
            if nu_a is None:
                continue
            res_off = (
                float(sub.reservoir_offset_fn(sp, temperature_K))
                if sub.reservoir_offset_fn is not None
                else 0.0
            )
            g_end = g_base + m_mult * (float(sub.site_energies_eV[sp]) - res_off)
            sp_keep.append(sp)
            idx_keep.append(idx_sp)
            nu_act_cols.append(nu_a)
            g_end_tildes.append(float(g_end - float(np.dot(nu_a, mu_ref_act))))
            atoms_end.append(float(np.sum(nu_a)))
        if not sp_keep:
            return None
        if len(sp_keep) == 1:
            sp0 = sp_keep[0]
            y_only = {s: (1.0 if s == sp0 else 0.0) for s in sub.species}
            return _make_fixed_item(
                sol_s.name,
                sol_s.endmember_composition(sp0),
                g_end_tildes[0] + float(np.dot(nu_act_cols[0], mu_ref_act)),
                site_fracs=y_only,
            )
        om_full = sub.interaction_matrix()
        om_sub = om_full[np.ix_(idx_keep, idx_keep)]
        nu_act_mat = np.column_stack(nu_act_cols)
        return {
            "kind": "ss",
            "name": sol_s.name,
            "sol": sol_s,
            "species": sp_keep,
            "all_species": list(sub.species),
            "nu_act_mat": nu_act_mat,
            "nu_red_mat": u_r.T @ nu_act_mat,
            "g_end_tilde": np.array(g_end_tildes, dtype=np.float64),
            "om_mat": om_sub,
            "m_mult": m_mult,
            "atoms_end": np.array(atoms_end, dtype=np.float64),
        }

    def _item_n_vars(item: Dict[str, Any]) -> int:
        return 1 if item["kind"] == "fixed" else len(item["species"])

    def _solve_active_kkt(
        items: List[Dict[str, Any]],
        lam_in: np.ndarray,
        eta_in: float,
        m_in: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray, Optional[int]]:
        """
        Solve the exact symmetric dual KKT system for the current active condensed set.
        Returns `(lam_red, eta, m, blocked_item_idx_or_None)`.
        """
        lam_c = lam_in.copy()
        eta_c = float(eta_in)
        m_c = m_in.copy()
        n_m = int(m_c.size)
        n_var = rank + 1 + n_m

        # Pre-slice item offsets into m_c
        offsets: List[Tuple[int, int]] = []
        pos = 0
        for it in items:
            nv = _item_n_vars(it)
            offsets.append((pos, pos + nv))
            pos += nv

        def _eval_kkt(
            lam_v: np.ndarray, eta_v: float, m_v: np.ndarray, need_jac: bool = True
        ) -> Tuple[np.ndarray, Optional[np.ndarray], float, float, float]:
            x_v, ng_v = _gas_from_lam(lam_v, eta_v)
            n_sp = ng_v * x_v
            c_v = a_red @ n_sp
            f_el = c_v - b_red
            f_n = ng_v * (float(np.sum(x_v)) - 1.0)
            f_sol = np.zeros(n_m, dtype=np.float64)
            n_red_all = np.zeros((rank, n_m), dtype=np.float64) if n_m > 0 else np.zeros((rank, 0), dtype=np.float64)
            h_ss = np.zeros((n_m, n_m), dtype=np.float64) if (need_jac and n_m > 0) else None

            for idx_it, it in enumerate(items):
                i0, i1 = offsets[idx_it]
                if it["kind"] == "fixed":
                    nu_r = it["nu_red"]
                    n_red_all[:, i0] = nu_r
                    f_el = f_el + nu_r * float(m_v[i0])
                    f_sol[i0] = it["g_tilde"] / kbt - float(np.dot(nu_r, lam_v))
                else:
                    nu_rm = it["nu_red_mat"]
                    n_red_all[:, i0:i1] = nu_rm
                    m_blk = np.maximum(1.0e-30, m_v[i0:i1])
                    f_el = f_el + nu_rm @ m_blk
                    m_tot = float(np.sum(m_blk))
                    y_v = m_blk / m_tot
                    om_m = it["om_mat"]
                    om_y = om_m @ y_v
                    g_ex = 0.5 * float(np.dot(y_v, om_y))
                    mu_ex = om_y - g_ex
                    mm = it["m_mult"]
                    mu_kbt = it["g_end_tilde"] / kbt + mm * (np.log(np.maximum(1.0e-300, y_v)) + mu_ex / kbt)
                    f_sol[i0:i1] = mu_kbt - nu_rm.T @ lam_v
                    if need_jac and h_ss is not None:
                        h_blk = (mm / max(1.0e-30, m_tot)) * (
                            np.diag(1.0 / np.maximum(1.0e-15, y_v))
                            - 1.0
                            + (om_m - om_y[:, None] - om_y[None, :] + 2.0 * g_ex) / kbt
                        )
                        h_blk = 0.5 * (h_blk + h_blk.T)
                        h_ss[i0:i1, i0:i1] = h_blk

            res_v = np.concatenate([f_el, [f_n], -f_sol]) if n_m > 0 else np.concatenate([f_el, [f_n]])
            err_el = float(np.max(np.abs(f_el))) if f_el.size else 0.0
            err_n = abs(float(np.sum(x_v)) - 1.0)
            err_sol = float(np.max(np.abs(f_sol))) * kbt if n_m > 0 else 0.0

            if not need_jac:
                return res_v, None, err_el, err_n, err_sol

            w_mat = (a_red * n_sp[None, :]) @ a_red.T
            w_reg = 1.0e-15
            if rank > 0:
                w_tr = float(np.trace(w_mat)) / float(rank)
                try:
                    w_cond = float(np.linalg.cond(w_mat))
                except np.linalg.LinAlgError:
                    w_cond = math.inf
                if not math.isfinite(w_cond) or w_cond > 1.0e13:
                    w_reg = max(1.0e-12, 1.0e-12 * max(1.0, w_tr))
            j_mat = np.zeros((n_var, n_var), dtype=np.float64)
            j_mat[:rank, :rank] = w_mat + w_reg * np.eye(rank)
            j_mat[:rank, rank] = c_v
            j_mat[rank, :rank] = c_v
            j_mat[rank, rank] = f_n
            if n_m > 0:
                j_mat[:rank, rank + 1 :] = n_red_all
                j_mat[rank + 1 :, :rank] = n_red_all.T
                assert h_ss is not None
                j_mat[rank + 1 :, rank + 1 :] = -h_ss
            return res_v, j_mat, err_el, err_n, err_sol

        blocked_item: Optional[int] = None
        for _it_n in range(90):
            res_c, j_c, err_el, err_n, err_sol = _eval_kkt(lam_c, eta_c, m_c, need_jac=True)
            if err_el <= 1.0e-11 and err_n <= 1.0e-11 and err_sol <= 1.0e-10:
                break
            assert j_c is not None
            try:
                dz = np.linalg.solve(j_c, -res_c)
            except np.linalg.LinAlgError:
                dz, _, _, _ = np.linalg.lstsq(j_c, -res_c, rcond=1.0e-13)
            if not np.all(np.isfinite(dz)):
                break

            d_lam = dz[:rank]
            d_eta = float(dz[rank])
            d_m = dz[rank + 1 :] if n_m > 0 else np.zeros(0, dtype=np.float64)

            scale = 1.0
            max_dl = float(np.max(np.abs(d_lam))) if rank > 0 else 0.0
            if max_dl > 15.0:
                scale = min(scale, 15.0 / max_dl)
            if abs(d_eta) > 4.0:
                scale = min(scale, 4.0 / abs(d_eta))

            hit_item: Optional[int] = None
            for idx_it, it in enumerate(items):
                i0, i1 = offsets[idx_it]
                if it["kind"] == "fixed":
                    if d_m[i0] < -1.0e-30:
                        if m_c[i0] <= 1.0e-14:
                            hit_item = idx_it
                            scale = 0.0
                            break
                        a_lim = 0.995 * m_c[i0] / (-d_m[i0])
                        if a_lim < scale:
                            scale = a_lim
                            hit_item = idx_it
                else:
                    # Keep each endmember strictly positive; drop entire ss only if total moles collapse
                    m_tot_blk = float(np.sum(m_c[i0:i1]))
                    dm_tot_blk = float(np.sum(d_m[i0:i1]))
                    if dm_tot_blk < -1.0e-30 and m_tot_blk <= 1.0e-14:
                        hit_item = idx_it
                        scale = 0.0
                        break
                    for k_s in range(i0, i1):
                        if d_m[k_s] < -1.0e-30:
                            floor_s = 1.0e-16 * max(1.0e-6, m_tot_blk)
                            a_lim = 0.95 * max(0.0, m_c[k_s] - floor_s) / (-d_m[k_s])
                            if a_lim < scale:
                                scale = a_lim
                                if m_tot_blk + a_lim * dm_tot_blk <= 1.0e-13:
                                    hit_item = idx_it

            if scale <= 1.0e-12 and hit_item is not None:
                blocked_item = hit_item
                break

            phi_cur = float(np.linalg.norm(res_c))
            alpha = scale
            accepted = False
            for _ls in range(28):
                lam_t = lam_c + alpha * d_lam
                eta_t = eta_c + alpha * d_eta
                m_t = m_c + alpha * d_m if n_m > 0 else m_c
                res_t, _, _, _, _ = _eval_kkt(lam_t, eta_t, m_t, need_jac=False)
                phi_t = float(np.linalg.norm(res_t))
                if math.isfinite(phi_t) and phi_t < phi_cur * (1.0 - 1.0e-6 * min(1.0, alpha)):
                    lam_c, eta_c, m_c = lam_t, eta_t, m_t
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                # Try a tiny step if we are near a phase boundary
                if hit_item is not None and scale < 0.05:
                    blocked_item = hit_item
                break
            if hit_item is not None and alpha <= 1.01 * scale and scale < 0.999:
                i0, i1 = offsets[hit_item]
                if float(np.sum(m_c[i0:i1])) <= 1.0e-11:
                    blocked_item = hit_item
                    break

        return lam_c, eta_c, m_c, blocked_item

    def _warm_start_gas_potentials(
        items_ws: List[Dict[str, Any]],
        m_parts_ws: List[np.ndarray],
        lam_fb: np.ndarray,
        eta_fb: float,
    ) -> Tuple[np.ndarray, float]:
        used_a = np.zeros(len(active_els), dtype=np.float64)
        for it_w, mp_w in zip(items_ws, m_parts_ws):
            if it_w["kind"] == "fixed":
                used_a += it_w["nu_act"] * float(mp_w[0])
            else:
                used_a += it_w["nu_act_mat"] @ mp_w
        b_gas_rem = b0 - used_a
        if not np.all(b_gas_rem > 1.0e-13 * np.maximum(1.0e-12, b0)):
            return lam_fb, eta_fb
        try:
            b_gas_dict = {el: float(b_gas_rem[i] * b_scale) for i, el in enumerate(active_els)}
            eq_ws = solve_gas_phase_equilibrium(
                gas_model,
                b_gas_dict,
                temperature_K,
                total_pressure_bar=total_pressure_bar,
                feed_mode="elements",
            )
            lam_ws_act = np.array([float(eq_ws.element_potentials_eV[el]) for el in active_els], dtype=np.float64)
            if np.all(np.isfinite(lam_ws_act)):
                lam_ws = u_r.T @ ((lam_ws_act - mu_ref_act) / kbt)
                eta_ws = math.log(max(1.0e-300, float(eq_ws.total_gas_moles) / b_scale))
                return lam_ws, eta_ws
        except Exception:
            pass
        return lam_fb, eta_fb

    # Outer active-set loop over competing condensed phases
    lam_red = np.zeros(rank, dtype=np.float64)
    eta_gas = math.log(max(1.0e-300, float(eq_inlet.total_gas_moles) / b_scale))
    active_items: List[Dict[str, Any]] = []
    m_vec = np.zeros(0, dtype=np.float64)

    def _split_m_by_item(items: List[Dict[str, Any]], mv: np.ndarray) -> List[np.ndarray]:
        out_m: List[np.ndarray] = []
        pos = 0
        for it in items:
            nv = _item_n_vars(it)
            out_m.append(mv[pos : pos + nv].copy())
            pos += nv
        return out_m

    for _outer in range(40):
        if active_items:
            lam_red, eta_gas, m_vec, blocked_idx = _solve_active_kkt(active_items, lam_red, eta_gas, m_vec)
            m_parts = _split_m_by_item(active_items, m_vec)
            # Drop exhausted or boundary-blocked phases
            drop_indices = {
                idx
                for idx, mp in enumerate(m_parts)
                if float(np.sum(mp)) <= 1.0e-12
            }
            if blocked_idx is not None and blocked_idx not in drop_indices:
                if float(np.sum(m_parts[blocked_idx])) <= 1.0e-10:
                    drop_indices.add(blocked_idx)
            if drop_indices:
                active_items = [it for idx, it in enumerate(active_items) if idx not in drop_indices]
                m_parts = [mp for idx, mp in enumerate(m_parts) if idx not in drop_indices]
                m_vec = np.concatenate(m_parts) if m_parts else np.zeros(0, dtype=np.float64)
                continue

            # Check miscibility-gap splitting for any active continuous solid solution
            # (handles both strict binaries and multicomponent solutions with absent/dilute extra species)
            split_happened = False
            new_items: List[Dict[str, Any]] = []
            new_m_parts: List[np.ndarray] = []
            for it, mp in zip(active_items, m_parts):
                if it["kind"] == "ss" and len(it["species"]) >= 2:
                    sol_s = it["sol"]
                    sub_s = sol_s.sublattice
                    sp_act = list(it["species"])
                    all_sp = list(it["all_species"])
                    om_mat_s = sub_s.interaction_matrix()
                    sp_to_sub_idx = {s: idx_sub for idx_sub, s in enumerate(sub_s.species)}
                    m_tot = float(np.sum(mp))
                    y_act = mp / max(1.0e-300, m_tot)
                    # Find dominant pair (a, b) with omega_ab > 2 k_B T whose conditional fraction lies inside the binodal
                    best_split = None
                    best_dg_split = -1.0e-7
                    y_curr_full = {s: 0.0 for s in all_sp}
                    for i_a, s_a in enumerate(sp_act):
                        y_curr_full[s_a] = float(y_act[i_a])
                    g_curr = _ss_gibbs_eV_per_fu(sol_s, y_curr_full)
                    for i_a in range(len(sp_act)):
                        for i_b in range(i_a + 1, len(sp_act)):
                            sa, sb = sp_act[i_a], sp_act[i_b]
                            pair_sum = float(y_act[i_a] + y_act[i_b])
                            if pair_sum < 0.05:
                                continue
                            om_ab = float(om_mat_s[sp_to_sub_idx[sa], sp_to_sub_idx[sb]])
                            # At a frozen fraction of the other species the pair interacts with omega * (y_a + y_b).
                            binodal = _pair_binodal(om_ab * pair_sum)
                            if binodal is None:
                                continue
                            y_lo, y_hi = binodal
                            y_rel_b = float(y_act[i_b]) / max(1.0e-300, pair_sum)
                            if not (y_lo + 1.0e-5 < y_rel_b < y_hi - 1.0e-5):
                                continue
                            s_frac = (y_rel_b - y_lo) / (y_hi - y_lo)
                            y_map_lo = {s: float(y_curr_full[s]) for s in all_sp}
                            y_map_hi = {s: float(y_curr_full[s]) for s in all_sp}
                            y_map_lo[sa] = pair_sum * (1.0 - y_lo)
                            y_map_lo[sb] = pair_sum * y_lo
                            y_map_hi[sa] = pair_sum * (1.0 - y_hi)
                            y_map_hi[sb] = pair_sum * y_hi
                            g_lo = _ss_gibbs_eV_per_fu(sol_s, y_map_lo)
                            g_hi = _ss_gibbs_eV_per_fu(sol_s, y_map_hi)
                            dg_split = ((1.0 - s_frac) * g_lo + s_frac * g_hi) - g_curr
                            if dg_split < best_dg_split:
                                best_dg_split = dg_split
                                best_split = (s_frac, y_map_lo, g_lo, y_map_hi, g_hi)
                    if len(sp_act) >= 3:
                        mc_split = _solve_multicomponent_regular_two_phase_split(
                            sol_s, sp_act, y_act, kbt, all_sp, y_curr_full
                        )
                        if mc_split is not None:
                            s_mc, y_mc_lo, y_mc_hi = mc_split
                            g_mc_lo = _ss_gibbs_eV_per_fu(sol_s, y_mc_lo)
                            g_mc_hi = _ss_gibbs_eV_per_fu(sol_s, y_mc_hi)
                            dg_mc = ((1.0 - s_mc) * g_mc_lo + s_mc * g_mc_hi) - g_curr
                            if dg_mc < best_dg_split:
                                best_dg_split = dg_mc
                                best_split = (s_mc, y_mc_lo, g_mc_lo, y_mc_hi, g_mc_hi)
                    if best_split is not None:
                        s_frac, y_map_lo, g_lo, y_map_hi, g_hi = best_split
                        it_lo = _make_fixed_item(
                            sol_s.name,
                            sol_s.composition_for_site_fractions(y_map_lo),
                            g_lo,
                            site_fracs=y_map_lo,
                            binodal_parent=sol_s.name,
                        )
                        it_hi = _make_fixed_item(
                            sol_s.name,
                            sol_s.composition_for_site_fractions(y_map_hi),
                            g_hi,
                            site_fracs=y_map_hi,
                            binodal_parent=sol_s.name,
                        )
                        if it_lo is not None and it_hi is not None:
                            new_items.extend([it_lo, it_hi])
                            new_m_parts.extend(
                                [
                                    np.array([max(1.0e-10, (1.0 - s_frac) * m_tot)], dtype=np.float64),
                                    np.array([max(1.0e-10, s_frac * m_tot)], dtype=np.float64),
                                ]
                            )
                            split_happened = True
                            continue
                new_items.append(it)
                new_m_parts.append(mp)
            if split_happened:
                active_items = new_items
                m_vec = np.concatenate(new_m_parts) if new_m_parts else np.zeros(0, dtype=np.float64)
                continue

            # If a previously split binodal solid solution lost one of its two branches,
            # convert the surviving branch back to a continuous solid solution so its composition can relax.
            binodal_counts: Dict[str, int] = {}
            for it in active_items:
                bp = it.get("binodal_parent")
                if bp is not None:
                    binodal_counts[bp] = binodal_counts.get(bp, 0) + 1
            remerged = False
            for idx_it, it in enumerate(active_items):
                bp = it.get("binodal_parent")
                if bp is not None and binodal_counts.get(bp, 0) == 1:
                    sol_s = sol_by_name[bp]
                    if isinstance(sol_s, SolidSolutionPhaseSpec):
                        ss_it = _make_ss_item(sol_s)
                        if ss_it is not None and ss_it["kind"] == "ss":
                            m_tot = float(m_parts[idx_it][0])
                            y_sf = it["site_fracs"] or {}
                            y_v = np.array([max(1.0e-6, float(y_sf.get(sp, 0.5))) for sp in ss_it["species"]], dtype=np.float64)
                            y_v /= float(np.sum(y_v))
                            active_items[idx_it] = ss_it
                            m_parts[idx_it] = m_tot * y_v
                            remerged = True
            if remerged:
                m_vec = np.concatenate(m_parts)
                continue

        # Check driving forces of all candidate solids at current equilibrium gas potentials
        eq_tmp = _build_gas_result(lam_red, eta_gas)
        active_names = {it["name"] for it in active_items}
        best_dg_at = 0.0
        best_cand: Optional[Tuple[SolidLike, Optional[Dict[str, float]]]] = None
        for sol in reachable_solids:
            if sol.name in active_names:
                continue
            try:
                dg_s, y_eq = gas_model.solid_driving_force_and_composition(sol, eq_tmp)
            except ValueError:
                continue
            if not math.isfinite(dg_s):
                continue
            dg_at = float(dg_s / _solid_atoms_per_fu(sol, y_eq))
            if dg_at < best_dg_at - 1.0e-7:
                best_dg_at = dg_at
                best_cand = (sol, y_eq)

        if best_cand is None:
            break

        sol_add, y_add = best_cand
        m_parts = _split_m_by_item(active_items, m_vec)

        if isinstance(sol_add, SolidSolutionPhaseSpec):
            new_it = _make_ss_item(sol_add)
            if new_it is None:
                break
            if new_it["kind"] == "ss":
                y_init = np.array(
                    [max(1.0e-4, float((y_add or {}).get(sp, 1.0 / len(new_it["species"])))) for sp in new_it["species"]],
                    dtype=np.float64,
                )
                y_init /= float(np.sum(y_init))
                nu_eff_new = new_it["nu_act_mat"] @ y_init
            else:
                y_init = None
                nu_eff_new = new_it["nu_act"]
        else:
            new_it = _make_fixed_item(sol_add.name, sol_add.composition, sol_add.gibbs_eV_per_fu(temperature_K))
            if new_it is None:
                break
            y_init = None
            nu_eff_new = new_it["nu_act"]

        # Check stoichiometric independence against existing active items (simplex pivot if linearly dependent)
        if active_items and new_it["kind"] == "fixed":
            eff_cols: List[np.ndarray] = []
            eff_cols_act: List[np.ndarray] = []
            eff_m: List[float] = []
            for it, mp in zip(active_items, m_parts):
                if it["kind"] == "fixed":
                    eff_cols.append(it["nu_red"])
                    eff_cols_act.append(it["nu_act"])
                    eff_m.append(float(mp[0]))
                else:
                    mt = max(1.0e-30, float(np.sum(mp)))
                    eff_cols.append(it["nu_red_mat"] @ (mp / mt))
                    eff_cols_act.append(it["nu_act_mat"] @ (mp / mt))
                    eff_m.append(mt)
            n_eff_mat = np.column_stack(eff_cols)
            nu_new_r = new_it["nu_red"]
            c_piv, _, _, _ = np.linalg.lstsq(n_eff_mat, nu_new_r, rcond=1.0e-12)
            resid_piv = float(np.linalg.norm(n_eff_mat @ c_piv - nu_new_r))
            if resid_piv <= 1.0e-8 * max(1.0, float(np.linalg.norm(nu_new_r))):
                # Simplex exchange: replace the first blocking phase with c_piv[i] > 0
                pos_c = [(i, eff_m[i] / float(c_piv[i])) for i in range(len(active_items)) if float(c_piv[i]) > 1.0e-10]
                if pos_c:
                    drop_i, t_piv = min(pos_c, key=lambda kv: kv[1])
                    for i in range(len(active_items)):
                        if i == drop_i:
                            continue
                        new_m_i = max(1.0e-12, eff_m[i] - t_piv * float(c_piv[i]))
                        if active_items[i]["kind"] == "fixed":
                            m_parts[i] = np.array([new_m_i], dtype=np.float64)
                        else:
                            m_parts[i] = m_parts[i] * (new_m_i / max(1.0e-30, eff_m[i]))
                    active_items[drop_i] = new_it
                    m_parts[drop_i] = np.array([max(1.0e-10, t_piv)], dtype=np.float64)
                    lam_red, eta_gas = _warm_start_gas_potentials(active_items, m_parts, lam_red, eta_gas)
                    m_vec = np.concatenate(m_parts)
                    continue
            elif 1 + len(active_items) >= rank:
                # Gibbs-phase-rule gas-assisted simplex pivot (at fixed T, P, gas + active_items span R^rank)
                x_cur, ng_cur = _gas_from_lam(lam_red, eta_gas)
                c_gas_r = a_red @ (ng_cur * x_cur)
                mat_aug = np.column_stack([n_eff_mat, c_gas_r])
                c_aug, _, _, _ = np.linalg.lstsq(mat_aug, nu_new_r, rcond=1.0e-12)
                resid_aug = float(np.linalg.norm(mat_aug @ c_aug - nu_new_r))
                if resid_aug <= 1.0e-8 * max(1.0, float(np.linalg.norm(nu_new_r))):
                    c_piv_g = c_aug[:-1]
                    pos_cg = [
                        (i, eff_m[i] / float(c_piv_g[i]))
                        for i in range(len(active_items))
                        if float(c_piv_g[i]) > 1.0e-10
                    ]
                    if pos_cg:
                        drop_i, t_solid = min(pos_cg, key=lambda kv: kv[1])
                        d_gas_act = nu_eff_new.copy()
                        used_act_cur = np.zeros(len(active_els), dtype=np.float64)
                        for i in range(len(active_items)):
                            d_gas_act = d_gas_act - float(c_piv_g[i]) * eff_cols_act[i]
                            used_act_cur = used_act_cur + eff_m[i] * eff_cols_act[i]
                        b_gas_cur = np.maximum(0.0, b0 - used_act_cur)
                        t_gas_lim = min(
                            (
                                float(b_gas_cur[el_i]) / float(d_gas_act[el_i])
                                for el_i in range(len(active_els))
                                if float(d_gas_act[el_i]) > 1.0e-12
                            ),
                            default=math.inf,
                        )
                        if t_solid <= 0.95 * t_gas_lim:
                            t_piv = min(t_solid, 0.999 * t_solid)
                            for i in range(len(active_items)):
                                if i == drop_i:
                                    continue
                                new_m_i = max(1.0e-12, eff_m[i] - t_piv * float(c_piv_g[i]))
                                if active_items[i]["kind"] == "fixed":
                                    m_parts[i] = np.array([new_m_i], dtype=np.float64)
                                else:
                                    m_parts[i] = m_parts[i] * (new_m_i / max(1.0e-30, eff_m[i]))
                            active_items[drop_i] = new_it
                            m_parts[drop_i] = np.array([max(1.0e-10, t_piv)], dtype=np.float64)
                            lam_red, eta_gas = _warm_start_gas_potentials(active_items, m_parts, lam_red, eta_gas)
                            m_vec = np.concatenate(m_parts)
                            continue

        # Gas-feasible conservative positive seed for the newly added phase
        used_act = np.zeros(len(active_els), dtype=np.float64)
        for it_u, mp_u in zip(active_items, m_parts):
            if it_u["kind"] == "fixed":
                used_act += it_u["nu_act"] * float(mp_u[0])
            else:
                used_act += it_u["nu_act_mat"] @ mp_u
        b_rem = np.maximum(0.0, b0 - used_act)
        depleted_els = [
            i for i in range(len(active_els))
            if float(nu_eff_new[i]) > 1.0e-12 and float(b_rem[i]) <= 1.0e-9 * float(b0[i])
        ]
        if depleted_els and active_items:
            for idx_u, it_u in enumerate(active_items):
                nu_u = it_u["nu_act"] if it_u["kind"] == "fixed" else np.max(it_u["nu_act_mat"], axis=1)
                if any(float(nu_u[i]) > 1.0e-12 for i in depleted_els):
                    m_parts[idx_u] = 0.90 * m_parts[idx_u]
            used_act = np.zeros(len(active_els), dtype=np.float64)
            for it_u, mp_u in zip(active_items, m_parts):
                if it_u["kind"] == "fixed":
                    used_act += it_u["nu_act"] * float(mp_u[0])
                else:
                    used_act += it_u["nu_act_mat"] @ mp_u
            b_rem = np.maximum(0.0, b0 - used_act)

        lim_rem = min(
            (float(b_rem[i]) / float(nu_eff_new[i]) for i in range(len(active_els)) if float(nu_eff_new[i]) > 1.0e-12),
            default=1.0e-4,
        )
        m_seed = min(1.0e-4, 0.25 * lim_rem)
        m_seed = max(1.0e-12, m_seed)
        active_items.append(new_it)
        if new_it["kind"] == "fixed":
            m_parts.append(np.array([m_seed], dtype=np.float64))
        else:
            assert y_init is not None
            m_parts.append(m_seed * y_init)
        lam_red, eta_gas = _warm_start_gas_potentials(active_items, m_parts, lam_red, eta_gas)
        m_vec = np.concatenate(m_parts)

    # Assemble final equilibrium gas state, deposited moles, solid-solution fractions, and immiscible splits
    eq_final_raw = _build_gas_result(lam_red, eta_gas)
    dep_moles: Dict[str, float] = {}
    ss_active_cols: Dict[str, List[Tuple[float, Dict[str, float]]]] = {}
    m_parts_final = _split_m_by_item(active_items, m_vec)
    solid_els_phys = np.zeros(len(active_els), dtype=np.float64)
    for it, mp in zip(active_items, m_parts_final):
        nm = it["name"]
        m_phys = float(np.sum(mp) * b_scale)
        if m_phys <= 1.0e-11 * b_scale:
            continue
        dep_moles[nm] = dep_moles.get(nm, 0.0) + m_phys
        if it["kind"] == "fixed":
            solid_els_phys += it["nu_act"] * (float(mp[0]) * b_scale)
        else:
            solid_els_phys += (it["nu_act_mat"] @ mp) * b_scale
        if it["kind"] == "ss":
            mt = float(np.sum(mp))
            y_map = {s: 0.0 for s in it["all_species"]}
            for idx_s, sp in enumerate(it["species"]):
                y_map[sp] = float(mp[idx_s]) / max(1.0e-300, mt)
            ss_active_cols.setdefault(nm, []).append((m_phys, y_map))
        elif it["site_fracs"] is not None:
            ss_active_cols.setdefault(nm, []).append((m_phys, dict(it["site_fracs"])))

    # Compute actual element conservation error across gas + deposited solids vs feed
    gas_els_phys = np.zeros(len(active_els), dtype=np.float64)
    for col, sp_idx in enumerate(active_sp_indices):
        nm_g = gas_model.species_names[sp_idx]
        n_g_sp = float(eq_final_raw.species_moles.get(nm_g, 0.0))
        if n_g_sp > 0.0:
            gas_els_phys += a_act[:, col] * n_g_sp
    b_target_phys = b0 * b_scale
    el_cons_err = float(
        np.max(np.abs((gas_els_phys + solid_els_phys) - b_target_phys) / np.maximum(1.0e-30, b_target_phys))
    ) if len(active_els) > 0 else 0.0
    eq_final = _build_gas_result(lam_red, eta_gas, element_conservation_max_error=el_cons_err)
    if el_cons_err > 1.0e-3:
        import warnings

        warnings.warn(
            f"Coupled gas-solid equilibrium at T={float(temperature_K):.1f} K, P={p_tot:.3e} bar "
            f"did not achieve element balance (max relative error {el_cons_err:.3e}, "
            f"KKT residual {eq_final.kkt_max_residual_eV:.3e} eV).",
            UserWarning,
            stacklevel=2,
        )

    has_immiscible_split = False
    immiscible_splits: Dict[str, Tuple[Tuple[float, Dict[str, float]], ...]] = {}
    for nm, entries in ss_active_cols.items():
        tot_m = sum(m_k for m_k, _ in entries)
        if tot_m > 0.0:
            sp_keys = list(entries[0][1].keys())
            y_mean = {
                s: float(sum(m_k * y_k[s] for m_k, y_k in entries) / tot_m) for s in sp_keys
            }
            ss_fracs_out[nm] = y_mean
            sig_entries = [(m_k, y_k) for m_k, y_k in entries if m_k > 1.0e-5 * tot_m]
            if len(sig_entries) >= 2:
                spread = max(
                    abs(sig_entries[i_a][1][s] - sig_entries[i_b][1][s])
                    for i_a in range(len(sig_entries))
                    for i_b in range(i_a + 1, len(sig_entries))
                    for s in sp_keys
                )
                sol_obj = sol_by_name.get(nm)
                if spread > 1.0e-3 and isinstance(sol_obj, SolidSolutionPhaseSpec):
                    g_mean = _ss_gibbs_eV_per_fu(sol_obj, y_mean)
                    sig_tot = sum(m_k for m_k, _ in sig_entries)
                    g_split = sum(m_k * _ss_gibbs_eV_per_fu(sol_obj, y_k) for m_k, y_k in sig_entries) / sig_tot
                    if g_split < g_mean - 1.0e-7 * _solid_atoms_per_fu(sol_obj, y_mean):
                        has_immiscible_split = True
                        immiscible_splits[nm] = tuple((float(m_k), dict(y_k)) for m_k, y_k in sig_entries)

    # Tangent-plane test of every deposited solution of three or more species: verify thermodynamic
    # stability and equal chemical potentials across coexisting phases.
    for nm, entries in ss_active_cols.items():
        sol_obj = sol_by_name.get(nm)
        if not isinstance(sol_obj, SolidSolutionPhaseSpec):
            continue
        species = [s for s in sol_obj.sublattice.species if any(y_k.get(s, 0.0) > 1.0e-8 for _m, y_k in entries)]
        if len(species) < 3:
            continue
        depth = min(_tangent_plane_minimum(sol_obj, species, y_k, kbt) for _m, y_k in entries)
        for _m, y_k in entries:
            for _n, y_l in entries:
                depth = min(depth, -_potential_difference(sol_obj, species, y_l, y_k, kbt))
        if depth < -1.0e-3:
            import warnings

            warnings.warn(
                f"The deposited solution {nm!r} lies in a miscibility gap of {len(species)} species: a composition "
                f"{-depth:.3g} k_B T per site below its tangent plane exists. The equilibrium phases of this gap are not "
                "fully equilibrated; the composition, the phase count and the gas depletion may differ from full unmixing.",
                UserWarning,
                stacklevel=2,
            )

    return eq_final, dep_moles, ss_fracs_out, has_immiscible_split, immiscible_splits


def _potential_difference(
    sol: SolidSolutionPhaseSpec, species: Sequence[str], y_map: Mapping[str, float], y0_map: Mapping[str, float], kbt: float
) -> float:
    """Largest difference (`k_B T`) of a chemical potential between two compositions; zero for coexisting phases."""
    order = [list(sol.sublattice.species).index(s) for s in species]
    w = np.asarray(sol.sublattice.interaction_matrix(), dtype=np.float64)[np.ix_(order, order)] / kbt
    y, y0 = (np.array([max(1.0e-12, float(q.get(s, 0.0))) for s in species], dtype=np.float64) for q in (y_map, y0_map))
    y, y0 = y / float(np.sum(y)), y0 / float(np.sum(y0))
    mu = [np.log(q) + w @ q - 0.5 * float(q @ w @ q) for q in (y, y0)]
    return float(np.max(np.abs(mu[0] - mu[1])))


def _tangent_plane_minimum_with_point(
    sol: SolidSolutionPhaseSpec, species: Sequence[str], y0_map: Mapping[str, float], kbt: float
) -> Tuple[float, np.ndarray]:
    """
    Lowest distance, in `k_B T` per site, of the free energy of mixing from its tangent plane at `y0_map`
    (Michelsen's successive substitution from every corner and from the centre), plus the minimizing composition.
    """
    order = [list(sol.sublattice.species).index(s) for s in species]
    w = np.asarray(sol.sublattice.interaction_matrix(), dtype=np.float64)[np.ix_(order, order)] / kbt
    y0 = np.array([max(1.0e-12, float(y0_map.get(s, 0.0))) for s in species], dtype=np.float64)
    y0 /= float(np.sum(y0))
    d = np.log(y0) + w @ y0 - 0.5 * float(y0 @ w @ y0)
    n = y0.size
    starts = [np.full(n, 1.0 / n)] + [np.where(np.arange(n) == i, 0.98, 0.02 / (n - 1)) for i in range(n)]
    best = 0.0
    best_y = y0.copy()
    for y in starts:
        for _ in range(500):
            ln_y = d - w @ y + 0.5 * float(y @ w @ y)
            new = np.exp(ln_y - float(np.max(ln_y)))
            new = 0.5 * y + 0.5 * new / float(np.sum(new))
            step = float(np.max(np.abs(new - y)))
            y = new
            if step < 1.0e-12:
                break
        val = float(y @ (np.log(y) + w @ y - 0.5 * float(y @ w @ y) - d))
        if val < best:
            best = val
            best_y = y.copy()
    return best, best_y


def _tangent_plane_minimum(
    sol: SolidSolutionPhaseSpec, species: Sequence[str], y0_map: Mapping[str, float], kbt: float
) -> float:
    return _tangent_plane_minimum_with_point(sol, species, y0_map, kbt)[0]


def _solve_multicomponent_regular_two_phase_split(
    sol: SolidSolutionPhaseSpec,
    species: Sequence[str],
    y_act: np.ndarray,
    kbt: float,
    all_sp: Sequence[str],
    y_curr_full: Mapping[str, float],
) -> Tuple[float, Dict[str, float], Dict[str, float]] | None:
    """
    Isothermal multicomponent two-phase flash (`Rachford-Rice` K-factor successive substitution)
    for a regular solid solution at overall composition `y_act`. Returns `(phi, y_map_1, y_map_2)`
    such that `(1 - phi) * y_1 + phi * y_2 = y_act` and `mu(y_1) = mu(y_2)` whenever the
    tangent-plane test indicates instability.
    """
    z_map = {s: float(y_act[i]) for i, s in enumerate(species)}
    tpd, y_trial = _tangent_plane_minimum_with_point(sol, species, z_map, kbt)
    if tpd >= -1.0e-5:
        return None
    order = [list(sol.sublattice.species).index(s) for s in species]
    w = np.asarray(sol.sublattice.interaction_matrix(), dtype=np.float64)[np.ix_(order, order)] / kbt
    z = np.maximum(1.0e-12, np.asarray(y_act, dtype=np.float64))
    z /= float(np.sum(z))
    y2 = np.clip(y_trial, 1.0e-12, 1.0)
    y2 /= float(np.sum(y2))
    # Initialize K_i = y2_i / y1_i from the tangent-plane trial composition
    k_vec = np.clip(y2 / np.maximum(1.0e-12, z), 1.0e-6, 1.0e6)
    phi = 0.5

    def _rr_phi(kv: np.ndarray) -> float | None:
        # Solve sum_i z_i (K_i - 1) / (1 + phi (K_i - 1)) = 0 for phi in (0, 1)
        km1 = kv - 1.0
        f0 = float(np.sum(z * km1))
        f1 = float(np.sum(z * km1 / np.maximum(1.0e-15, kv)))
        # The first K-vector is y_trial / z, for which f0 = sum(y_trial) - sum(z) is zero up to rounding: the second phase
        # starts with a vanishing amount. A K-vector outside (f0 > 0, f1 < 0) means an amount at the end of the range.
        if f0 <= 0.0 and f1 >= 0.0:
            return None
        if f0 <= 0.0:
            return 1.0e-9
        if f1 >= 0.0:
            return 1.0 - 1.0e-9
        lo, hi = 1.0e-9, 1.0 - 1.0e-9
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fm = float(np.sum(z * km1 / np.maximum(1.0e-15, 1.0 + mid * km1)))
            if fm > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    y1 = z.copy()
    for _ in range(400):
        p_new = _rr_phi(k_vec)
        if p_new is None:
            return None
        phi = p_new
        y1_new = z / np.maximum(1.0e-15, 1.0 + phi * (k_vec - 1.0))
        y2_new = k_vec * y1_new
        y1_new = np.maximum(1.0e-14, y1_new)
        y2_new = np.maximum(1.0e-14, y2_new)
        y1_new /= float(np.sum(y1_new))
        y2_new /= float(np.sum(y2_new))
        # Regular-solution activity ratio: ln(K_i) = ln(gamma_1_i) - ln(gamma_2_i)
        ln_g1 = w @ y1_new - 0.5 * float(y1_new @ w @ y1_new)
        ln_g2 = w @ y2_new - 0.5 * float(y2_new @ w @ y2_new)
        k_next = np.exp(np.clip(ln_g1 - ln_g2, -40.0, 40.0))
        step = float(np.max(np.abs(y1_new - y1))) + float(np.max(np.abs(y2_new - y2)))
        y1, y2 = y1_new, y2_new
        k_vec = np.exp(0.5 * np.log(np.maximum(1.0e-30, k_vec)) + 0.5 * np.log(np.maximum(1.0e-30, k_next)))
        if step < 1.0e-11:
            break
    if not (1.0e-4 < phi < 1.0 - 1.0e-4) or float(np.max(np.abs(y1 - y2))) < 1.0e-3:
        return None
    y_map_1 = {s: float(y_curr_full[s]) for s in all_sp}
    y_map_2 = {s: float(y_curr_full[s]) for s in all_sp}
    for i, s in enumerate(species):
        y_map_1[s] = float(y1[i])
        y_map_2[s] = float(y2[i])
    return float(phi), y_map_1, y_map_2


def evaluate_cvd_deposition_point(
    gas_model: IdealGasMixtureModel,
    solids: Sequence[SolidLike],
    feed_moles: Mapping[str, float],
    temperature_K: float,
    total_pressure_bar: float,
    *,
    feed_mode: str = "auto",
    equilibrate_gas_depletion: bool = True,
) -> CVDPhasePointResult:
    """
    Evaluate all competing `solids` against a CVD feed at `(feed_moles, T, P)`.

    When `equilibrate_gas_depletion=True` (default), solves coupled multiphase gas + condensed-phase
    Gibbs free energy minimization so precipitation depletes limiting precursors from the vapor phase
    (e.g., V/III > 1 GaAs MOVPE yields single-phase `GaAs` without spurious `Ga` droplets, and
    `SiH4 + C3H8 + H2` yields the true single-phase `SiC` CVD window).
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    b_feed = gas_model.resolve_element_moles(feed_moles, feed_mode=feed_mode)
    eq_inlet = solve_gas_phase_equilibrium(
        gas_model,
        b_feed,
        temperature_K,
        total_pressure_bar=total_pressure_bar,
        feed_mode="elements",
    )

    dg_inlet_fu: Dict[str, float] = {}
    dg_inlet_at: Dict[str, float] = {}
    ss_fracs: Dict[str, Dict[str, float]] = {}
    inlet_supersat: List[Tuple[float, str]] = []

    for sol in solids:
        try:
            dg, y_eq = gas_model.solid_driving_force_and_composition(sol, eq_inlet)
        except ValueError:
            dg, y_eq = math.inf, None
        n_at = _solid_atoms_per_fu(sol, y_eq)
        dg_a = float(dg / n_at) if math.isfinite(dg) else math.inf
        dg_inlet_fu[sol.name] = float(dg)
        dg_inlet_at[sol.name] = dg_a
        if y_eq is not None:
            ss_fracs[sol.name] = dict(y_eq)
        if math.isfinite(dg_a) and dg_a <= 0.0:
            inlet_supersat.append((dg_a, sol.name))

    inlet_supersat.sort(key=lambda item: item[0])
    inlet_ss_names = tuple(nm for _, nm in inlet_supersat)

    if not inlet_supersat:
        return CVDPhasePointResult(
            temperature_K=eq_inlet.temperature_K,
            total_pressure_bar=eq_inlet.total_pressure_bar,
            gas_equilibrium=eq_inlet,
            primary_depositing_phase=None,
            supersaturated_phases=(),
            driving_forces_eV_per_fu=dg_inlet_fu,
            driving_forces_eV_per_atom=dg_inlet_at,
            solid_solution_site_fractions=ss_fracs,
            is_single_phase_deposition=False,
            parasitic_margin_eV_per_atom=0.0,
            equilibrium_condensed_phases=(),
            deposited_solid_moles={},
            inlet_supersaturated_phases=(),
        )

    if not equilibrate_gas_depletion:
        all_ranked = sorted((v, k) for k, v in dg_inlet_at.items() if math.isfinite(v))
        prim_dg, prim_nm = inlet_supersat[0]
        others = [dg_a for dg_a, nm in all_ranked if nm != prim_nm]
        sec_dg = others[0] if others else math.inf
        is_single = len(inlet_supersat) == 1
        margin = float(sec_dg) if is_single and math.isfinite(sec_dg) else float(sec_dg - prim_dg if math.isfinite(sec_dg) else 0.0)
        return CVDPhasePointResult(
            temperature_K=eq_inlet.temperature_K,
            total_pressure_bar=eq_inlet.total_pressure_bar,
            gas_equilibrium=eq_inlet,
            primary_depositing_phase=prim_nm,
            supersaturated_phases=inlet_ss_names,
            driving_forces_eV_per_fu=dg_inlet_fu,
            driving_forces_eV_per_atom=dg_inlet_at,
            solid_solution_site_fractions=ss_fracs,
            is_single_phase_deposition=is_single,
            parasitic_margin_eV_per_atom=margin,
            equilibrium_condensed_phases=inlet_ss_names,
            deposited_solid_moles={},
            inlet_supersaturated_phases=inlet_ss_names,
        )

    eq_final, dep_moles, ss_eq, has_immiscible_split, immiscible_splits = _solve_multiphase_cvd_equilibrium(
        gas_model, solids, b_feed, temperature_K, total_pressure_bar, eq_inlet
    )
    ss_fracs.update(ss_eq)

    # Evaluate equilibrium driving forces of all competing solids against the depleted gas
    dg_eq_fu: Dict[str, float] = {}
    dg_eq_at: Dict[str, float] = {}
    sol_by_name = {s.name: s for s in solids}
    for sol in solids:
        try:
            dg, y_eq = gas_model.solid_driving_force_and_composition(sol, eq_final)
        except ValueError:
            dg, y_eq = math.inf, None
        n_at = _solid_atoms_per_fu(sol, ss_fracs.get(sol.name) if sol.name in dep_moles else y_eq)
        dg_eq_fu[sol.name] = float(dg)
        dg_eq_at[sol.name] = float(dg / n_at) if math.isfinite(dg) else math.inf
        if y_eq is not None and sol.name not in dep_moles:
            ss_fracs[sol.name] = dict(y_eq)

    # Rank equilibrium condensed phases by deposited atomic yield (m_k * atoms_per_fu) descending
    cond_ranked = sorted(
        dep_moles.items(),
        key=lambda kv: kv[1] * _solid_atoms_per_fu(sol_by_name[kv[0]], ss_fracs.get(kv[0])),
        reverse=True,
    )
    cond_names = tuple(nm for nm, _ in cond_ranked)

    if not cond_names:
        return CVDPhasePointResult(
            temperature_K=eq_final.temperature_K,
            total_pressure_bar=eq_final.total_pressure_bar,
            gas_equilibrium=eq_final,
            primary_depositing_phase=None,
            supersaturated_phases=(),
            driving_forces_eV_per_fu=dg_eq_fu,
            driving_forces_eV_per_atom=dg_eq_at,
            solid_solution_site_fractions=ss_fracs,
            is_single_phase_deposition=False,
            parasitic_margin_eV_per_atom=0.0,
            equilibrium_condensed_phases=(),
            deposited_solid_moles={},
            inlet_supersaturated_phases=inlet_ss_names,
        )

    prim_nm = cond_names[0]
    is_single = (len(cond_names) == 1) and (not has_immiscible_split)
    if is_single:
        other_dgs = [dg_eq_at[s.name] for s in solids if s.name != prim_nm and math.isfinite(dg_eq_at[s.name])]
        margin = float(min(other_dgs)) if other_dgs else 0.0
    else:
        margin = 0.0

    return CVDPhasePointResult(
        temperature_K=eq_final.temperature_K,
        total_pressure_bar=eq_final.total_pressure_bar,
        gas_equilibrium=eq_final,
        primary_depositing_phase=prim_nm,
        supersaturated_phases=cond_names,
        driving_forces_eV_per_fu=dg_eq_fu,
        driving_forces_eV_per_atom=dg_eq_at,
        solid_solution_site_fractions=ss_fracs,
        is_single_phase_deposition=is_single,
        parasitic_margin_eV_per_atom=margin,
        equilibrium_condensed_phases=cond_names,
        deposited_solid_moles=dep_moles,
        inlet_supersaturated_phases=inlet_ss_names,
        immiscible_phase_splits=immiscible_splits,
    )


def map_cvd_deposition_field(
    gas_model: IdealGasMixtureModel,
    solids: Sequence[SolidLike],
    conditions: Sequence[Tuple[Mapping[str, float], float, float]],
    *,
    target_phase: Optional[str] = None,
    feed_mode: str = "auto",
    equilibrate_gas_depletion: bool = True,
) -> CVDDepositionMapResult:
    """
    Map primary depositing phases and single-phase CVD windows across a sequence of
    `(feed_moles, temperature_K, total_pressure_bar)` conditions.
    """
    if not conditions:
        raise ValueError("conditions must be non-empty.")
    tgt = target_phase
    if tgt is None:
        for s in solids:
            if s.is_target:
                tgt = s.name
                break

    pts: List[CVDPhasePointResult] = []
    best_pt: Optional[CVDPhasePointResult] = None
    best_margin = -math.inf
    n_single_hit = 0

    for feed, tk, p_bar in conditions:
        pt = evaluate_cvd_deposition_point(
            gas_model,
            solids,
            feed,
            tk,
            p_bar,
            feed_mode=feed_mode,
            equilibrate_gas_depletion=equilibrate_gas_depletion,
        )
        pts.append(pt)
        if tgt is not None and pt.primary_depositing_phase == tgt and pt.is_single_phase_deposition:
            n_single_hit += 1
            if pt.parasitic_margin_eV_per_atom > best_margin or best_pt is None:
                best_margin = pt.parasitic_margin_eV_per_atom
                best_pt = pt

    frac = float(n_single_hit) / float(len(pts)) if tgt is not None else 0.0
    return CVDDepositionMapResult(
        points=tuple(pts),
        target_phase=tgt,
        target_single_phase_fraction=frac,
        max_target_parasitic_margin_eV_per_atom=(float(best_margin) if best_pt is not None else 0.0),
        optimal_target_point=best_pt,
    )


# ============================================================================
# 3. Chemical Vapor Transport (CVT) & Physical Vapor Transport (PVT)
# ============================================================================


def evaluate_fuller_binary_diffusivity(
    species_a: GasSpeciesSpec,
    species_b: GasSpeciesSpec,
    temperature_K: float,
    total_pressure_bar: float = 1.0,
) -> float:
    """
    Fuller-Schettler-Giddings (1966) binary gas-phase diffusion coefficient `D_AB(T, P)` [cm^2/s]:

        D_AB = 1.01325e-3 * T^1.75 * sqrt(1/M_A + 1/M_B) / [P_bar * (Sigma_vA^(1/3) + Sigma_vB^(1/3))^2].
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_bar = _check_positive_finite(total_pressure_bar, "total_pressure_bar")
    ma = species_a.resolved_mass_amu()
    mb = species_b.resolved_mass_amu()
    va = species_a.resolved_diffusion_volume()
    vb = species_b.resolved_diffusion_volume()
    denom = p_bar * ((va ** (1.0 / 3.0) + vb ** (1.0 / 3.0)) ** 2)
    return float(1.01325e-3 * (t_k ** 1.75) * math.sqrt(1.0 / ma + 1.0 / mb) / denom)


@dataclass(frozen=True)
class HertzKnudsenFluxResult:
    """Ballistic vacuum / MBE Hertz-Knudsen-Langmuir sublimation-condensation flux."""

    vapor_species: str
    molar_flux_mol_per_m2_s: float
    molar_flux_mol_per_cm2_s: float
    molecular_flux_per_cm2_s: float
    mass_flux_mg_per_cm2_h: float
    growth_rate_um_per_h: Optional[float]


def evaluate_hertz_knudsen_sublimation_flux(
    vapor_species: GasSpeciesSpec,
    *,
    p_source_bar: float,
    t_source_K: float,
    p_sink_bar: float = 0.0,
    t_sink_K: Optional[float] = None,
    evaporation_coeff: float = 1.0,
    condensation_coeff: float = 1.0,
    solid_volume_angstrom3_per_fu: Optional[float] = None,
    solid_per_vapor_stoich_ratio: Optional[float] = None,
    vapor_to_solid_stoich_ratio: Optional[float] = None,
) -> HertzKnudsenFluxResult:
    """
    Evaluate net Hertz-Knudsen-Langmuir ballistic sublimation-condensation flux:

        J_mol = nu_{s/v} * [alpha_e * p_1 / sqrt(2 pi M R T_1) - alpha_c * p_2 / sqrt(2 pi M R T_2)],

    where `solid_per_vapor_stoich_ratio` (`nu_{s/v}`) is the number of solid formula units formed
    per 1 vapor molecule (e.g., `4.0` for `As4(g) -> 4 GaAs(s)`). `molar_flux_*` and
    `molecular_flux_*` report solid-formula-unit fluxes, whereas `mass_flux_mg_per_cm2_h` reports
    the transported vapor mass flux.
    """
    import warnings as _warnings

    p1 = _check_finite(p_source_bar, "p_source_bar")
    p2 = _check_finite(p_sink_bar, "p_sink_bar")
    if p1 < 0.0 or p2 < 0.0:
        raise ValueError("Pressures p_source_bar and p_sink_bar must be non-negative.")
    t1 = _check_positive_finite(t_source_K, "t_source_K")
    t2 = _check_positive_finite(t_sink_K if t_sink_K is not None else t1, "t_sink_K")
    ae = _check_finite(evaporation_coeff, "evaporation_coeff")
    ac = _check_finite(condensation_coeff, "condensation_coeff")
    if not (0.0 <= ae <= 1.0) or not (0.0 <= ac <= 1.0):
        raise ValueError("evaporation_coeff and condensation_coeff must lie in [0, 1].")
    if vapor_to_solid_stoich_ratio is not None:
        _warnings.warn(
            "vapor_to_solid_stoich_ratio is deprecated; use solid_per_vapor_stoich_ratio "
            "(solid formula units per vapor molecule).",
            DeprecationWarning,
            stacklevel=2,
        )
        if solid_per_vapor_stoich_ratio is not None and abs(float(vapor_to_solid_stoich_ratio) - float(solid_per_vapor_stoich_ratio)) > 1.0e-12:
            raise ValueError(
                "Conflicting solid_per_vapor_stoich_ratio and deprecated vapor_to_solid_stoich_ratio."
            )
        stoich = _check_positive_finite(vapor_to_solid_stoich_ratio, "vapor_to_solid_stoich_ratio")
    else:
        stoich = _check_positive_finite(
            1.0 if solid_per_vapor_stoich_ratio is None else solid_per_vapor_stoich_ratio,
            "solid_per_vapor_stoich_ratio",
        )

    m_amu = vapor_species.resolved_mass_amu()
    m_kg_per_mol = m_amu * 1.0e-3
    j_evap = ae * (p1 * 1.0e5) / math.sqrt(2.0 * math.pi * m_kg_per_mol * R_GAS_J_PER_MOL_K * t1)
    j_cond = (
        ac * (p2 * 1.0e5) / math.sqrt(2.0 * math.pi * m_kg_per_mol * R_GAS_J_PER_MOL_K * t2)
        if p2 > 0.0
        else 0.0
    )
    j_m2_s = stoich * (j_evap - j_cond)
    j_cm2_s = j_m2_s * 1.0e-4
    mol_cm2_s = j_cm2_s * NA_PER_MOL
    # Mass flux of vapor transported [mg / (cm^2 h)]
    mass_mg_cm2_h = (j_evap - j_cond) * 1.0e-4 * m_amu * 1000.0 * 3600.0

    gr_um_h: Optional[float] = None
    if solid_volume_angstrom3_per_fu is not None:
        v_fu = _check_positive_finite(solid_volume_angstrom3_per_fu, "solid_volume_angstrom3_per_fu")
        v_mol_cm3 = v_fu * ANGSTROM3_PER_FU_TO_CM3_PER_MOL
        # cm/s * 1e4 um/cm * 3600 s/h
        gr_um_h = float(j_cm2_s * v_mol_cm3 * 1.0e4 * 3600.0)

    return HertzKnudsenFluxResult(
        vapor_species=vapor_species.name,
        molar_flux_mol_per_m2_s=float(j_m2_s),
        molar_flux_mol_per_cm2_s=float(j_cm2_s),
        molecular_flux_per_cm2_s=float(mol_cm2_s),
        mass_flux_mg_per_cm2_h=float(mass_mg_cm2_h),
        growth_rate_um_per_h=gr_um_h,
    )


@dataclass(frozen=True)
class ZoneSaturationResult:
    """Heterogeneous solid-vapor saturation equilibrium in one reactor zone."""

    solid_name: str
    temperature_K: float
    total_pressure_bar: float
    volatilized_solid_fu_per_agent_feed: float
    gas_equilibrium: GasEquilibriumResult
    element_atomic_pressures_bar: Dict[str, float]
    schaefer_solubilities: Dict[str, float]


def _atomic_pressures_from_gas_eq(
    gas_model: IdealGasMixtureModel, gas_eq: GasEquilibriumResult
) -> Dict[str, float]:
    out: Dict[str, float] = {el: 0.0 for el in gas_model.elements}
    for sp in gas_model.species:
        pi = gas_eq.partial_pressures_bar.get(sp.name, 0.0)
        if pi > 0.0:
            for el, cnt in sp.composition.items():
                out[el] += float(cnt) * pi
    return out


def solve_heterogeneous_zone_saturation(
    gas_model: IdealGasMixtureModel,
    solid: SolidPhaseSpec,
    agent_feed_moles: Mapping[str, float],
    temperature_K: float,
    total_pressure_bar: float,
    *,
    feed_mode: str = "auto",
    tol: float = 1.0e-11,
) -> ZoneSaturationResult:
    """
    Solve exact heterogeneous solid-vapor saturation in one zone at `(T, P_tot)` where excess
    `solid` equilibrates with a transport-agent / carrier-gas feed `agent_feed_moles`:

        b_gas(xi) = b_agent + xi * nu_solid,     Delta G_dep(solid; b_gas(xi^*), T, P_tot) == 0.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_tot = _check_positive_finite(total_pressure_bar, "total_pressure_bar")
    b_agent = gas_model.resolve_element_moles(agent_feed_moles, feed_mode=feed_mode)

    solid_els = set(solid.composition.keys())
    agent_only_els = [el for el in gas_model.elements if el not in solid_els and b_agent.get(el, 0.0) > 0.0]
    if not agent_only_els:
        raise ValueError(
            "solve_heterogeneous_zone_saturation requires at least one non-solid transport-agent or "
            "carrier-gas element in `agent_feed_moles` (for pure sublimation use `solve_equilibrium_vapor_pressure`)."
        )

    b_scale = float(sum(b_agent.values()))

    def _dg_at_ln_xi(ln_xi: float) -> Tuple[float, GasEquilibriumResult]:
        xi = math.exp(ln_xi)
        b_tot = dict(b_agent)
        for el, cnt in solid.composition.items():
            b_tot[el] = b_tot.get(el, 0.0) + xi * float(cnt)
        eq = solve_gas_phase_equilibrium(
            gas_model,
            b_tot,
            t_k,
            total_pressure_bar=p_tot,
            feed_mode="elements",
            tol=min(1.0e-12, float(tol)),
        )
        return gas_model.deposition_driving_force_eV_per_fu(solid, eq), eq

    # At xi -> 0+, gas is pure agent so dg -> +inf; as xi increases, dg decreases monotonically.
    # Note: when solid elements only enter the gas phase bound to transport-agent elements (e.g.
    # M(s) + 2 I2(g) <-> MI4(g)), xi has a finite stoichiometric ceiling xi_max above which no
    # non-negative species vector satisfies A n = b_agent + xi * nu_solid, and dg -> -inf as xi -> xi_max^-.
    lo = math.log(max(1.0e-25, 1.0e-10 * b_scale))
    dg_lo, _ = _dg_at_ln_xi(lo)
    for _ in range(12):
        if dg_lo > 0.0:
            break
        lo -= 12.0
        dg_lo, _ = _dg_at_ln_xi(lo)
    if dg_lo <= 0.0:
        raise ValueError(
            f"Could not bracket undersaturated lower bound for {solid.name!r} at T={t_k:.2f} K, P={p_tot:.4e} bar."
        )

    hi = math.log(max(1.0e-6, 1.0e2 * b_scale))
    dg_hi: Optional[float] = None
    infeasible_hi: Optional[float] = None

    # Step 1: check if initial hi is feasible; if not, narrow between feasible lo and infeasible hi
    try:
        dg_hi, _ = _dg_at_ln_xi(hi)
    except ValueError:
        infeasible_hi = hi

    if infeasible_hi is not None:
        # Bisect toward stoichiometric ceiling xi_max until feasible and dg_hi < 0
        feas_lo = lo
        infeas = infeasible_hi
        for _ in range(60):
            mid = 0.5 * (feas_lo + infeas)
            try:
                dg_m, _ = _dg_at_ln_xi(mid)
            except ValueError:
                infeas = mid
                continue
            if dg_m < 0.0:
                hi = mid
                dg_hi = dg_m
                break
            feas_lo = mid
            lo = mid
            dg_lo = dg_m
    else:
        assert dg_hi is not None
        for _ in range(10):
            if dg_hi < 0.0:
                break
            cand_hi = hi + 10.0
            try:
                dg_c, _ = _dg_at_ln_xi(cand_hi)
            except ValueError:
                # Hit stoichiometric ceiling between hi and cand_hi; bisect toward ceiling
                feas_lo = hi
                infeas = cand_hi
                for _ in range(60):
                    mid = 0.5 * (feas_lo + infeas)
                    try:
                        dg_m, _ = _dg_at_ln_xi(mid)
                    except ValueError:
                        infeas = mid
                        continue
                    if dg_m < 0.0:
                        hi = mid
                        dg_hi = dg_m
                        break
                    feas_lo = mid
                    lo = mid
                    dg_lo = dg_m
                break
            hi = cand_hi
            dg_hi = dg_c

    if dg_hi is None or dg_hi >= 0.0:
        raise ValueError(
            f"Total pressure P={p_tot:.4e} bar is at or below the sublimation pressure of {solid.name!r} "
            f"at T={t_k:.2f} K (solid completely volatilizes; increase total_pressure_bar)."
        )

    eq_sol: Optional[GasEquilibriumResult] = None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        dg_m, eq_sol = _dg_at_ln_xi(mid)
        if abs(dg_m) <= float(tol) or (hi - lo) <= 1.0e-12 * max(1.0, abs(mid)):
            xi_star = math.exp(mid)
            break
        if dg_m > 0.0:
            lo = mid
        else:
            hi = mid
    else:
        xi_star = math.exp(0.5 * (lo + hi))
        _, eq_sol = _dg_at_ln_xi(math.log(xi_star))

    assert eq_sol is not None
    p_at = _atomic_pressures_from_gas_eq(gas_model, eq_sol)
    p_ag_tot = sum(p_at[el] for el in agent_only_els)
    solubilities = {
        el: float(p_at[el] / max(1.0e-300, p_ag_tot)) for el in sorted(solid_els)
    }
    return ZoneSaturationResult(
        solid_name=solid.name,
        temperature_K=t_k,
        total_pressure_bar=p_tot,
        volatilized_solid_fu_per_agent_feed=float(xi_star),
        gas_equilibrium=eq_sol,
        element_atomic_pressures_bar=p_at,
        schaefer_solubilities=solubilities,
    )


def _stefan_log_mean_weight(x1: float, x2: float) -> float:
    """Smooth evaluation of `x1 * x2 * ln(x2 / x1) / (x2 - x1)` with zero cancellation near `x1 == x2`."""
    xm = 0.5 * (x1 + x2)
    dx = x2 - x1
    rel = abs(dx) / max(1.0e-300, xm)
    if rel < 1.0e-6:
        u = dx / (2.0 * xm)
        # x1*x2 = xm^2*(1 - u^2); ln((1+u)/(1-u))/(2u) = 1 + u^2/3 + u^4/5
        return float(xm * (1.0 - u * u) * (1.0 + (u * u) / 3.0 + (u ** 4) / 5.0))
    return float((x1 * x2 * math.log(x2 / x1)) / dx)


@dataclass(frozen=True)
class CVTTransportResult:
    """Two-zone CVT / carrier-gas PVT ampoule transport rate, Stefan Péclet number & phase audit."""

    solid_name: str
    t_source_K: float
    t_sink_K: float
    total_pressure_bar: float
    effective_diffusivity_cm2_per_s: float
    stefan_peclet_number: float
    source_zone: ZoneSaturationResult
    sink_zone: ZoneSaturationResult
    molar_flux_stefan_mol_per_cm2_s: float
    molar_flux_schaefer_mol_per_cm2_s: float
    transport_rate_mol_per_h: float
    mass_transport_rate_mg_per_h: Optional[float]
    transport_direction: str
    sink_parasitic_phases: Tuple[str, ...]


def _estimate_cvt_effective_diffusivity(
    gas_model: IdealGasMixtureModel,
    solid: SolidPhaseSpec,
    z1: ZoneSaturationResult,
    z2: ZoneSaturationResult,
    t_mean_K: float,
    p_tot_bar: float,
) -> float:
    solid_els = set(solid.composition.keys())
    solid_bearing = [sp for sp in gas_model.species if set(sp.composition.keys()) & solid_els]
    agent_only = [sp for sp in gas_model.species if not (set(sp.composition.keys()) & solid_els)]
    if not solid_bearing or not agent_only:
        raise ValueError("Cannot auto-estimate Fuller diffusivity; provide `effective_diffusivity_cm2_per_s`.")

    def _avg_p(sp_name: str) -> float:
        return 0.5 * (
            z1.gas_equilibrium.partial_pressures_bar.get(sp_name, 0.0)
            + z2.gas_equilibrium.partial_pressures_bar.get(sp_name, 0.0)
        )

    dom_sol = max(solid_bearing, key=lambda sp: _avg_p(sp.name))
    dom_ag = max(agent_only, key=lambda sp: _avg_p(sp.name))
    return evaluate_fuller_binary_diffusivity(dom_sol, dom_ag, t_mean_K, p_tot_bar)


def simulate_cvt_ampoule_transport(
    gas_model: IdealGasMixtureModel,
    source_solid: SolidPhaseSpec,
    agent_feed_moles: Mapping[str, float],
    *,
    t_source_K: float,
    t_sink_K: float,
    cross_section_cm2: float = 1.0,
    diffusion_length_cm: float = 10.0,
    total_pressure_bar: Optional[float] = None,
    ampoule_volume_cm3: Optional[float] = None,
    source_zone_volume_cm3: Optional[float] = None,
    sink_zone_volume_cm3: Optional[float] = None,
    effective_diffusivity_cm2_per_s: Optional[float] = None,
    competing_solids: Sequence[SolidLike] = (),
    feed_mode: str = "auto",
) -> CVTTransportResult:
    """
    Simulate steady-state 1D two-zone Chemical Vapor Transport (CVT) or carrier-gas Physical Vapor
    Transport (PVT) between `t_source_K` (Zone 1) and `t_sink_K` (Zone 2).

    Supply EITHER fixed `total_pressure_bar` OR sealed-ampoule volume (`ampoule_volume_cm3`, or
    explicit `source_zone_volume_cm3` & `sink_zone_volume_cm3`), in which case the common
    mechanical ampoule pressure `P_tot` is solved self-consistently from conservation of the
    non-solid transport-agent elements across both zones.

    Evaluates BOTH exact 1D Stefan-flow convective-diffusive transport (recovering Stefan's 1873
    stagnant-film law in inert carrier gas) and Schäfer's 1964 linear diffusive limit.
    """
    t1 = _check_positive_finite(t_source_K, "t_source_K")
    t2 = _check_positive_finite(t_sink_K, "t_sink_K")
    area_cm2 = _check_positive_finite(cross_section_cm2, "cross_section_cm2")
    length_cm = _check_positive_finite(diffusion_length_cm, "diffusion_length_cm")

    has_p = total_pressure_bar is not None
    has_v = (
        ampoule_volume_cm3 is not None
        or source_zone_volume_cm3 is not None
        or sink_zone_volume_cm3 is not None
    )
    if has_p == has_v:
        raise ValueError(
            "Specify EITHER `total_pressure_bar` OR sealed-ampoule volume (`ampoule_volume_cm3` or "
            "`source_zone_volume_cm3` + `sink_zone_volume_cm3`)."
        )

    b_agent = gas_model.resolve_element_moles(agent_feed_moles, feed_mode=feed_mode)
    solid_els = sorted(source_solid.composition.keys())
    agent_only_els = [el for el in gas_model.elements if el not in source_solid.composition and b_agent.get(el, 0.0) > 0.0]
    if not agent_only_els:
        raise ValueError("agent_feed_moles must contain at least one non-solid transport-agent or carrier element.")

    if has_p:
        assert total_pressure_bar is not None
        p_tot = _check_positive_finite(total_pressure_bar, "total_pressure_bar")
        z1 = solve_heterogeneous_zone_saturation(
            gas_model, source_solid, b_agent, t1, p_tot, feed_mode="elements"
        )
        z2 = solve_heterogeneous_zone_saturation(
            gas_model, source_solid, b_agent, t2, p_tot, feed_mode="elements"
        )
    else:
        if source_zone_volume_cm3 is not None and sink_zone_volume_cm3 is not None:
            v1 = _check_positive_finite(source_zone_volume_cm3, "source_zone_volume_cm3")
            v2 = _check_positive_finite(sink_zone_volume_cm3, "sink_zone_volume_cm3")
        elif ampoule_volume_cm3 is not None:
            v_tot = _check_positive_finite(ampoule_volume_cm3, "ampoule_volume_cm3")
            v1 = 0.5 * v_tot
            v2 = 0.5 * v_tot
        else:
            raise ValueError("Provide both `source_zone_volume_cm3` and `sink_zone_volume_cm3`, or `ampoule_volume_cm3`.")

        b_ag_target = float(sum(b_agent[el] for el in agent_only_els))
        # Lower bound: strictly above pure solid sublimation pressure at both zones (if pure vapor exists)
        p_sub_max = 0.0
        try:
            p_sub_1 = solve_equilibrium_vapor_pressure(gas_model, source_solid, t1).equilibrium_vapor_pressure_bar
            p_sub_2 = solve_equilibrium_vapor_pressure(gas_model, source_solid, t2).equilibrium_vapor_pressure_bar
            p_sub_max = max(p_sub_1, p_sub_2)
        except Exception:
            p_sub_max = 0.0

        def _agent_moles_at_p(p_val: float) -> Tuple[float, ZoneSaturationResult, ZoneSaturationResult]:
            zz1 = solve_heterogeneous_zone_saturation(
                gas_model, source_solid, b_agent, t1, p_val, feed_mode="elements"
            )
            zz2 = solve_heterogeneous_zone_saturation(
                gas_model, source_solid, b_agent, t2, p_val, feed_mode="elements"
            )
            pa1 = sum(zz1.element_atomic_pressures_bar[el] for el in agent_only_els)
            pa2 = sum(zz2.element_atomic_pressures_bar[el] for el in agent_only_els)
            n_ag = (v1 / (R_BAR_CM3_PER_MOL_K * t1)) * pa1 + (v2 / (R_BAR_CM3_PER_MOL_K * t2)) * pa2
            return float(n_ag), zz1, zz2

        # Estimate ideal-gas pressure from agent inventory alone
        denom_v = v1 / (R_BAR_CM3_PER_MOL_K * t1) + v2 / (R_BAR_CM3_PER_MOL_K * t2)
        p_est = max(p_sub_max * 1.05 + 1.0e-8, b_ag_target / max(1.0e-300, denom_v))

        p_lo = max(p_sub_max * (1.0 + 1.0e-6), p_est * 0.05)
        n_lo: Optional[float] = None
        for _ in range(30):
            try:
                n_lo, _, _ = _agent_moles_at_p(p_lo)
                if n_lo <= b_ag_target:
                    break
                p_next = max(p_sub_max * (1.0 + 1.0e-9), 0.25 * p_lo)
                if p_next >= p_lo * (1.0 - 1.0e-12):
                    break
                p_lo = p_next
            except ValueError:
                p_lo = p_sub_max + 0.5 * (p_est - p_sub_max)
                n_lo, _, _ = _agent_moles_at_p(p_lo)
                break

        if n_lo is not None and n_lo > b_ag_target * (1.0 + 1.0e-6):
            raise ValueError(
                f"Charged transport-agent/carrier inventory ({b_ag_target:.3e} mol) is below the minimum "
                f"isobaric two-zone diffusive saturation threshold ({n_lo:.3e} mol at P -> {p_sub_max:.3e} bar) "
                f"between T_source={t1:.1f} K and T_sink={t2:.1f} K. Increase carrier gas charge or use "
                "ballistic Hertz-Knudsen vacuum PVT (`evaluate_hertz_knudsen_sublimation_flux`)."
            )

        p_hi = max(p_lo * 2.0, p_est * 4.0)
        for _ in range(25):
            n_hi, _, _ = _agent_moles_at_p(p_hi)
            if n_hi >= b_ag_target:
                break
            p_hi *= 4.0
        else:
            raise RuntimeError("Could not bracket sealed-ampoule pressure for CVT agent mass balance.")

        z1 = None
        z2 = None
        p_tot = p_est
        n_mid = 0.0
        for _ in range(100):
            p_mid = math.sqrt(p_lo * p_hi) if p_lo > 0.0 and p_hi / p_lo > 10.0 else 0.5 * (p_lo + p_hi)
            n_mid, z1, z2 = _agent_moles_at_p(p_mid)
            p_tot = p_mid
            if abs(n_mid - b_ag_target) <= 1.0e-10 * b_ag_target or (p_hi - p_lo) <= 1.0e-11 * max(1.0e-300, p_mid):
                break
            if n_mid < b_ag_target:
                p_lo = p_mid
            else:
                p_hi = p_mid
        assert z1 is not None and z2 is not None
        if abs(n_mid - b_ag_target) > 1.0e-5 * b_ag_target:
            raise ValueError(
                f"Sealed-ampoule CVT mass balance failed to match charged agent moles "
                f"(target={b_ag_target:.3e} mol, solved={n_mid:.3e} mol at P={p_tot:.3e} bar)."
            )

    t_mean = 0.5 * (t1 + t2)
    if effective_diffusivity_cm2_per_s is not None:
        d_eff = _check_positive_finite(effective_diffusivity_cm2_per_s, "effective_diffusivity_cm2_per_s")
    else:
        d_eff = _estimate_cvt_effective_diffusivity(gas_model, source_solid, z1, z2, t_mean, p_tot)

    pa_1 = sum(z1.element_atomic_pressures_bar[el] for el in agent_only_els)
    pa_2 = sum(z2.element_atomic_pressures_bar[el] for el in agent_only_els)
    pe_stefan = math.log(max(1.0e-300, pa_2) / max(1.0e-300, pa_1))

    # Choose reference solid element (first solid element with positive stoichiometry)
    ref_el = solid_els[0]
    nu_ref = float(source_solid.composition[ref_el])
    pm_1 = z1.element_atomic_pressures_bar[ref_el]
    pm_2 = z2.element_atomic_pressures_bar[ref_el]
    d_solubility = (pm_1 / max(1.0e-300, pa_1)) - (pm_2 / max(1.0e-300, pa_2))

    pref = d_eff / (nu_ref * length_cm * R_BAR_CM3_PER_MOL_K * t_mean)
    j_stefan = float(pref * _stefan_log_mean_weight(pa_1, pa_2) * d_solubility)
    j_schaefer = float(pref * (0.5 * (pa_1 + pa_2)) * d_solubility)

    rate_mol_h = float(j_stefan * area_cm2 * 3600.0)
    sol_mass = _formula_mass_amu(source_solid.composition)
    rate_mg_h = float(rate_mol_h * sol_mass * 1000.0) if sol_mass is not None else None

    if abs(j_stefan) <= 1.0e-30:
        direction = "stagnant"
    elif j_stefan > 0.0:
        direction = "source_to_sink"
    else:
        direction = "sink_to_source"

    parasitic: List[str] = []
    for comp in competing_solids:
        if comp.name == source_solid.name:
            continue
        dg_c = gas_model.deposition_driving_force_eV_per_fu(comp, z2.gas_equilibrium)
        if math.isfinite(dg_c) and dg_c <= 0.0:
            parasitic.append(comp.name)

    return CVTTransportResult(
        solid_name=source_solid.name,
        t_source_K=t1,
        t_sink_K=t2,
        total_pressure_bar=float(p_tot),
        effective_diffusivity_cm2_per_s=float(d_eff),
        stefan_peclet_number=float(pe_stefan),
        source_zone=z1,
        sink_zone=z2,
        molar_flux_stefan_mol_per_cm2_s=j_stefan,
        molar_flux_schaefer_mol_per_cm2_s=j_schaefer,
        transport_rate_mol_per_h=rate_mol_h,
        mass_transport_rate_mg_per_h=rate_mg_h,
        transport_direction=direction,
        sink_parasitic_phases=tuple(parasitic),
    )


def scan_cvt_temperature_window(
    gas_model: IdealGasMixtureModel,
    source_solid: SolidPhaseSpec,
    agent_feed_moles: Mapping[str, float],
    mean_temperatures_K: Sequence[float],
    delta_T_K: float,
    **cvt_kwargs: Any,
) -> Tuple[CVTTransportResult, ...]:
    """
    Scan mean ampoule temperatures `T_mean` at fixed gradient `T_source = T_mean + 0.5 * delta_T_K`,
    `T_sink = T_mean - 0.5 * delta_T_K` to map optimal transport rates and direction reversals.
    """
    dt = _check_finite(delta_T_K, "delta_T_K")
    if not mean_temperatures_K:
        raise ValueError("mean_temperatures_K must be non-empty.")
    out: List[CVTTransportResult] = []
    for tm in mean_temperatures_K:
        tm_f = _check_positive_finite(tm, "mean_temperature_K")
        out.append(
            simulate_cvt_ampoule_transport(
                gas_model,
                source_solid,
                agent_feed_moles,
                t_source_K=tm_f + 0.5 * dt,
                t_sink_K=tm_f - 0.5 * dt,
                **cvt_kwargs,
            )
        )
    return tuple(out)


# ============================================================================
# 4. CVD Grove Kinetics, Vapor-Solid Partitioning & Rayleigh PVT Drift
# ============================================================================


@dataclass(frozen=True)
class CVDGroveGrowthResult:
    """1D boundary-layer mass-transport + first-order surface-reaction CVD growth report."""

    temperature_K: float
    damkohler_number: float
    mass_transfer_coeff_cm_per_s: float
    surface_rate_coeff_cm_per_s: float
    effective_rate_coeff_cm_per_s: float
    surface_partial_pressure_bar: float
    molar_flux_mol_per_cm2_s: float
    growth_rate_um_per_h: float
    growth_rate_nm_per_min: float
    axial_depletion_length_cm: Optional[float]
    axial_growth_rate_um_per_h: Optional[float]
    rate_limiting_regime: str


def evaluate_cvd_grove_growth_rate(
    *,
    precursor_partial_pressure_bar: float,
    temperature_K: float,
    boundary_layer_thickness_cm: float,
    gas_diffusivity_cm2_per_s: float,
    surface_rate_prefactor_cm_per_s: float,
    activation_energy_eV: float,
    solid_volume_angstrom3_per_fu: float,
    equilibrium_partial_pressure_bar: float = 0.0,
    solid_per_precursor_stoich_ratio: Optional[float] = None,
    precursor_to_solid_stoich_ratio: Optional[float] = None,
    channel_height_cm: Optional[float] = None,
    mean_flow_velocity_cm_per_s: Optional[float] = None,
    axial_position_cm: float = 0.0,
) -> CVDGroveGrowthResult:
    """
    Evaluate the Grove (1967) coupled gas-phase boundary-layer diffusion and first-order
    reversible surface-reaction CVD growth rate:

        h_g = D_g / delta_BL,     k_s = k_s0 * exp(-E_a / (k_B T)),
        Da  = k_s / h_g,          k_eff = (k_s * h_g) / (k_s + h_g),
        p_s = (h_g * p_b + k_s * p_eq) / (h_g + k_s),
        J   = nu_{s/p} * k_eff * (p_b - p_eq) / (R_bar_cm3 * T),

    where `solid_per_precursor_stoich_ratio` (`nu_{s/p}`) is solid formula units per precursor molecule.
    """
    import warnings as _warnings

    pb = _check_finite(precursor_partial_pressure_bar, "precursor_partial_pressure_bar")
    peq = _check_finite(equilibrium_partial_pressure_bar, "equilibrium_partial_pressure_bar")
    if pb < 0.0 or peq < 0.0:
        raise ValueError("precursor_partial_pressure_bar and equilibrium_partial_pressure_bar must be non-negative.")
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    delta_bl = _check_positive_finite(boundary_layer_thickness_cm, "boundary_layer_thickness_cm")
    d_g = _check_positive_finite(gas_diffusivity_cm2_per_s, "gas_diffusivity_cm2_per_s")
    k_s0 = _check_positive_finite(surface_rate_prefactor_cm_per_s, "surface_rate_prefactor_cm_per_s")
    ea = _check_finite(activation_energy_eV, "activation_energy_eV")
    if ea < 0.0:
        raise ValueError("activation_energy_eV must be non-negative.")
    v_fu = _check_positive_finite(solid_volume_angstrom3_per_fu, "solid_volume_angstrom3_per_fu")
    if precursor_to_solid_stoich_ratio is not None:
        _warnings.warn(
            "precursor_to_solid_stoich_ratio is deprecated; use solid_per_precursor_stoich_ratio "
            "(solid formula units per precursor molecule).",
            DeprecationWarning,
            stacklevel=2,
        )
        if solid_per_precursor_stoich_ratio is not None and abs(float(precursor_to_solid_stoich_ratio) - float(solid_per_precursor_stoich_ratio)) > 1.0e-12:
            raise ValueError(
                "Conflicting solid_per_precursor_stoich_ratio and deprecated precursor_to_solid_stoich_ratio."
            )
        stoich = _check_positive_finite(precursor_to_solid_stoich_ratio, "precursor_to_solid_stoich_ratio")
    else:
        stoich = _check_positive_finite(
            1.0 if solid_per_precursor_stoich_ratio is None else solid_per_precursor_stoich_ratio,
            "solid_per_precursor_stoich_ratio",
        )

    h_g = d_g / delta_bl
    k_s = k_s0 * math.exp(-ea / (KB_EV_PER_K * t_k))
    da = k_s / h_g
    k_eff = (k_s * h_g) / (k_s + h_g)
    p_s = (h_g * pb + k_s * peq) / (h_g + k_s)

    j_mol = stoich * k_eff * (pb - peq) / (R_BAR_CM3_PER_MOL_K * t_k)
    v_mol_cm3 = v_fu * ANGSTROM3_PER_FU_TO_CM3_PER_MOL
    v_cm_s = j_mol * v_mol_cm3
    gr_um_h = float(v_cm_s * 1.0e4 * 3600.0)
    gr_nm_min = float(v_cm_s * 1.0e7 * 60.0)

    l_depl: Optional[float] = None
    ax_gr: Optional[float] = None
    if channel_height_cm is not None and mean_flow_velocity_cm_per_s is not None:
        h_ch = _check_positive_finite(channel_height_cm, "channel_height_cm")
        u_fl = _check_positive_finite(mean_flow_velocity_cm_per_s, "mean_flow_velocity_cm_per_s")
        x_ax = _check_finite(axial_position_cm, "axial_position_cm")
        if x_ax < 0.0:
            raise ValueError("axial_position_cm must be non-negative.")
        l_depl = float((u_fl * h_ch) / max(1.0e-300, k_eff))
        ax_gr = float(gr_um_h * math.exp(-x_ax / l_depl))

    if pb < peq:
        regime = "thermodynamic_etching"
    elif da < 0.1:
        regime = "surface_reaction_limited"
    elif da > 10.0:
        regime = "mass_transport_limited"
    else:
        regime = "mixed_kinetic_transport"

    return CVDGroveGrowthResult(
        temperature_K=t_k,
        damkohler_number=float(da),
        mass_transfer_coeff_cm_per_s=float(h_g),
        surface_rate_coeff_cm_per_s=float(k_s),
        effective_rate_coeff_cm_per_s=float(k_eff),
        surface_partial_pressure_bar=float(p_s),
        molar_flux_mol_per_cm2_s=float(j_mol),
        growth_rate_um_per_h=gr_um_h,
        growth_rate_nm_per_min=gr_nm_min,
        axial_depletion_length_cm=l_depl,
        axial_growth_rate_um_per_h=ax_gr,
        rate_limiting_regime=regime,
    )


@dataclass(frozen=True)
class VaporSublatticePartitionSpec:
    """
    Thermodynamic (and optional sticking-modified) vapor-solid exchange model for a multi-species
    crystal sublattice of capacity `site_multiplicity` per formula unit:

        G_sub(y, T) = M * [sum_i y_i g_i^0 + k_B T sum_i y_i ln y_i + sum_{i<j} omega_{ij} y_i y_j],

    where species `i` exchanges with `vapor_species_map[i]` in `IdealGasMixtureModel` with optional
    kinetic sticking factor `alpha_i` (`+k_B T ln alpha_i` effective drive) and coreactant offset
    `companion_offset_fn(i, T)`.
    """

    name: str
    site_multiplicity: float
    species: Tuple[str, ...]
    vapor_species_map: Dict[str, str]
    site_energies_eV: Dict[str, float]
    regular_interactions_eV: Dict[Tuple[str, str], float] = field(default_factory=dict)
    sticking_factors: Optional[Dict[str, float]] = None
    companion_offset_fn: Optional[Callable[[str, float], float]] = None

    def __post_init__(self) -> None:
        _check_positive_finite(self.site_multiplicity, f"site_multiplicity ({self.name})")
        if len(self.species) < 1 or len(set(self.species)) != len(self.species):
            raise ValueError(f"Invalid species tuple on vapor sublattice {self.name!r}: {self.species!r}.")
        sp_set = set(self.species)
        for sp in self.species:
            if sp not in self.vapor_species_map:
                raise ValueError(f"Missing vapor_species_map entry for {sp!r}.")
            if sp not in self.site_energies_eV:
                raise ValueError(f"Missing site_energies_eV entry for {sp!r}.")
            _check_finite(self.site_energies_eV[sp], f"site_energies_eV[{sp!r}]")
            if self.sticking_factors is not None and sp in self.sticking_factors:
                _check_positive_finite(self.sticking_factors[sp], f"sticking_factors[{sp!r}]")
        for pair, w_val in self.regular_interactions_eV.items():
            if len(pair) != 2 or pair[0] not in sp_set or pair[1] not in sp_set or pair[0] == pair[1]:
                raise ValueError(f"Invalid regular_interactions_eV key {pair!r} for {self.species!r}.")
            _check_finite(w_val, f"regular_interactions_eV[{pair!r}]")

    def interaction_matrix(self) -> np.ndarray:
        n_s = len(self.species)
        om = np.zeros((n_s, n_s), dtype=np.float64)
        for i in range(n_s):
            for j in range(i + 1, n_s):
                si, sj = self.species[i], self.species[j]
                w = float(
                    self.regular_interactions_eV.get(
                        (si, sj), self.regular_interactions_eV.get((sj, si), 0.0)
                    )
                )
                om[i, j] = w
                om[j, i] = w
        return om

    def excess_chemical_potentials_eV(self, y_vec: np.ndarray) -> np.ndarray:
        om = self.interaction_matrix()
        om_y = om @ y_vec
        g_ex = 0.5 * float(np.dot(y_vec, om_y))
        return om_y - g_ex

    def sticking_for(self, sp: str) -> float:
        if self.sticking_factors is None:
            return 1.0
        return float(self.sticking_factors.get(sp, 1.0))


def solve_vapor_solid_partitioning(
    gas_model: IdealGasMixtureModel,
    sublattice: VaporSublatticePartitionSpec,
    precursor_partial_pressures_bar: Mapping[str, float],
    temperature_K: float,
    *,
    max_iter: int = 200,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Solve vapor-solid exchange equilibrium between `sublattice` and `gas_model` at
    `(precursor_partial_pressures_bar, temperature_K)` via global multi-start regularized Newton.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    kbt = KB_EV_PER_K * t_k

    unknown = sorted(set(precursor_partial_pressures_bar.keys()) - set(gas_model.species_names))
    if unknown:
        raise ValueError(f"Unknown vapor species {unknown}; available: {gas_model.species_names}.")

    n_s = len(sublattice.species)
    eff_drive = np.full(n_s, -math.inf, dtype=np.float64)
    p_sub = np.zeros(n_s, dtype=np.float64)

    for idx, sp in enumerate(sublattice.species):
        vc = sublattice.vapor_species_map[sp]
        g_sp = gas_model.species_by_name(vc)
        p_val = _check_finite(precursor_partial_pressures_bar.get(vc, 0.0), f"precursor_partial_pressures_bar[{vc}]")
        if p_val < 0.0:
            raise ValueError(f"Negative partial pressure for {vc!r}: {p_val}.")
        p_sub[idx] = p_val
        if p_val <= 0.0:
            continue
        mu_v = g_sp.chemical_potential_eV(t_k, p_val)
        stick_term = kbt * math.log(sublattice.sticking_for(sp))
        comp_off = (
            _check_finite(sublattice.companion_offset_fn(sp, t_k), f"companion_offset_fn({sp})")
            if sublattice.companion_offset_fn is not None
            else 0.0
        )
        eff_drive[idx] = mu_v + stick_term + comp_off - float(sublattice.site_energies_eV[sp])

    if not np.any(np.isfinite(eff_drive)):
        raise ValueError("All sublattice precursor partial pressures are zero.")

    y, _f_min, eq_res = _minimize_sublattice_free_energy(
        eff_drive, sublattice.interaction_matrix(), kbt, max_iter=int(max_iter), tol=float(tol)
    )
    res_limit = max(100.0 * float(tol), 1.0e-8)
    if not math.isfinite(eq_res) or eq_res > res_limit:
        raise RuntimeError(
            f"Vapor-solid partitioning failed to converge for {sublattice.name!r} at T={t_k:.2f} K "
            f"(residual={eq_res:.3e} eV)."
        )

    p_sum = max(1.0e-300, float(np.sum(p_sub)))
    x_vap = p_sub / p_sum
    m_mult = float(sublattice.site_multiplicity)
    return {
        "site_fractions": {sp: float(y[i]) for i, sp in enumerate(sublattice.species)},
        "formula_amounts": {sp: float(m_mult * y[i]) for i, sp in enumerate(sublattice.species)},
        "distribution_coefficients": {
            sp: float(y[i] / max(1.0e-300, float(x_vap[i]))) for i, sp in enumerate(sublattice.species)
        },
        "equilibrium_residual_eV": float(eq_res),
    }


def solve_inverse_vapor_feed_for_target_crystal(
    gas_model: IdealGasMixtureModel,
    sublattice: VaporSublatticePartitionSpec,
    target_site_fractions: Mapping[str, float],
    temperature_K: float,
    *,
    total_precursor_pressure_bar: float,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Analytically invert ideal-gas vapor-solid partitioning at `temperature_K` to obtain the exact
    precursor partial pressures summing to `total_precursor_pressure_bar` whose equilibrium crystal
    composition equals `target_site_fractions`.
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_tot = _check_positive_finite(total_precursor_pressure_bar, "total_precursor_pressure_bar")

    unknown_sp = sorted(set(target_site_fractions.keys()) - set(sublattice.species))
    if unknown_sp:
        raise ValueError(f"Unknown species {unknown_sp} in target_site_fractions; expected {sublattice.species}.")
    y_tgt = np.array([float(target_site_fractions.get(sp, 0.0)) for sp in sublattice.species], dtype=np.float64)
    if np.any(~np.isfinite(y_tgt)) or np.any(y_tgt <= 0.0) or abs(float(np.sum(y_tgt)) - 1.0) > 1.0e-8:
        raise ValueError(
            f"target_site_fractions must be strictly positive finite on {sublattice.species} and sum to 1."
        )
    y_tgt /= float(np.sum(y_tgt))

    kbt = KB_EV_PER_K * t_k
    mu_ex = sublattice.excess_chemical_potentials_eV(y_tgt)
    log_p_rel = np.zeros(len(sublattice.species), dtype=np.float64)
    vap_names: List[str] = [sublattice.vapor_species_map[sp] for sp in sublattice.species]
    if len(set(vap_names)) != len(vap_names):
        raise ValueError(
            f"solve_inverse_vapor_feed_for_target_crystal requires distinct vapor_species_map entries "
            f"for each sublattice species; got duplicate vapor species in {sublattice.vapor_species_map!r}."
        )

    for idx, sp in enumerate(sublattice.species):
        vc = vap_names[idx]
        g_sp = gas_model.species_by_name(vc)
        comp_off = (
            _check_finite(sublattice.companion_offset_fn(sp, t_k), f"companion_offset_fn({sp})")
            if sublattice.companion_offset_fn is not None
            else 0.0
        )
        mu_cryst = float(sublattice.site_energies_eV[sp]) + kbt * math.log(float(y_tgt[idx])) + float(mu_ex[idx])
        mu_base = g_sp.standard_gibbs_eV(t_k) + kbt * math.log(sublattice.sticking_for(sp)) + comp_off
        log_p_rel[idx] = (mu_cryst - mu_base) / kbt + math.log(float(g_sp.p_ref_bar))

    log_p_rel -= float(np.max(log_p_rel))
    w_raw = np.exp(np.clip(log_p_rel, -600.0, 0.0))
    p_vec = p_tot * (w_raw / float(np.sum(w_raw)))
    p_dict = {vap_names[i]: float(p_vec[i]) for i in range(len(vap_names))}

    part = solve_vapor_solid_partitioning(gas_model, sublattice, p_dict, t_k, tol=tol)
    y_ach = np.array([part["site_fractions"][sp] for sp in sublattice.species], dtype=np.float64)
    max_err = float(np.max(np.abs(y_ach - y_tgt)))
    return {
        "precursor_partial_pressures_bar": p_dict,
        "precursor_mole_fractions": {vap_names[i]: float(p_vec[i] / p_tot) for i in range(len(vap_names))},
        "achieved_site_fractions": part["site_fractions"],
        "distribution_coefficients": part["distribution_coefficients"],
        "max_site_fraction_error": max_err,
    }


@dataclass(frozen=True)
class RayleighPVTStep:
    """One state along a closed-source batch PVT sublimation depletion trajectory."""

    sublimed_fraction: float
    remaining_source_fractions: Dict[str, float]
    instantaneous_vapor_fractions: Dict[str, float]
    cumulative_condensate_fractions: Dict[str, float]
    max_drift_from_initial: float


@dataclass(frozen=True)
class RayleighPVTDepletionResult:
    """Complete closed-source batch PVT Rayleigh distillation trajectory and drift diagnostics."""

    steps: Tuple[RayleighPVTStep, ...]
    initial_vapor_fractions: Dict[str, float]
    final_cumulative_condensate_fractions: Dict[str, float]
    max_instantaneous_drift: float
    max_sublimed_fraction_for_drift_limit: Optional[float]


def simulate_rayleigh_pvt_source_depletion(
    relative_volatilities: Mapping[str, float],
    initial_source_fractions: Mapping[str, float],
    sublimed_fraction_schedule: Sequence[float],
    *,
    source_regular_interactions_eV: Optional[Mapping[Tuple[str, str], float]] = None,
    temperature_K: float = 1200.0,
    drift_tolerance_site_frac: float = 0.02,
    n_substeps: int = 8,
) -> RayleighPVTDepletionResult:
    """
    Integrate closed-charge batch PVT sublimation of a multi-component solid-solution source
    (vapor-phase analogue of Scheil-Gulliver) using adaptive 4th-order Runge-Kutta (RK4):

        dn_i / df = -x_{i,vap}(y_src),     x_{i,vap} proportional to alpha_i * y_i * exp(mu_i^{ex}(y) / k_B T).
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    kbt = KB_EV_PER_K * t_k
    species = tuple(relative_volatilities.keys())
    if len(species) < 2:
        raise ValueError("simulate_rayleigh_pvt_source_depletion requires at least 2 species.")
    alpha = np.array(
        [_check_positive_finite(relative_volatilities[sp], f"relative_volatilities[{sp}]") for sp in species],
        dtype=np.float64,
    )
    unknown_init = sorted(set(initial_source_fractions.keys()) - set(species))
    if unknown_init:
        raise ValueError(f"Unknown species {unknown_init} in initial_source_fractions; expected {species}.")
    n_cur = np.array(
        [_check_finite(initial_source_fractions.get(sp, 0.0), f"initial_source_fractions[{sp}]") for sp in species],
        dtype=np.float64,
    )
    if np.any(n_cur < 0.0) or float(np.sum(n_cur)) <= 0.0:
        raise ValueError("initial_source_fractions must be non-negative with positive sum.")
    n_cur = n_cur / float(np.sum(n_cur))

    f_sched = [_check_finite(v, "sublimed_fraction_schedule") for v in sublimed_fraction_schedule]
    if len(f_sched) < 2 or f_sched[0] < 0.0 or f_sched[-1] >= 1.0:
        raise ValueError("sublimed_fraction_schedule must have length >= 2 and lie in [0, 1).")
    if any(f_sched[k + 1] < f_sched[k] - 1.0e-15 for k in range(len(f_sched) - 1)):
        raise ValueError("sublimed_fraction_schedule must be monotonically non-decreasing.")

    n_s = len(species)
    om = np.zeros((n_s, n_s), dtype=np.float64)
    if source_regular_interactions_eV is not None:
        sp_idx = {sp: i for i, sp in enumerate(species)}
        for pair, w_val in source_regular_interactions_eV.items():
            if len(pair) != 2 or pair[0] not in sp_idx or pair[1] not in sp_idx or pair[0] == pair[1]:
                raise ValueError(f"Invalid source_regular_interactions_eV pair {pair!r}.")
            wf = _check_finite(w_val, f"source_regular_interactions_eV[{pair!r}]")
            i, j = sp_idx[pair[0]], sp_idx[pair[1]]
            om[i, j] = wf
            om[j, i] = wf

    def _vapor_fracs(n_vec: np.ndarray) -> np.ndarray:
        tot = max(1.0e-300, float(np.sum(n_vec)))
        y = np.maximum(0.0, n_vec) / tot
        if float(np.max(np.abs(om))) > 0.0:
            om_y = om @ y
            g_ex = 0.5 * float(np.dot(y, om_y))
            mu_ex = om_y - g_ex
            act = y * np.exp(np.clip(mu_ex / kbt, -500.0, 500.0))
        else:
            act = y
        p_rel = alpha * act
        p_sum = float(np.sum(p_rel))
        return p_rel / max(1.0e-300, p_sum)

    def _advance_rk4(n_state: np.ndarray, df_step: float, depth: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        if df_step <= 0.0:
            return n_state.copy(), np.zeros(n_s, dtype=np.float64)
        k1 = _vapor_fracs(n_state)
        max_drop = 0.0
        for i in range(n_s):
            if n_state[i] > 1.0e-18:
                drop = (k1[i] * df_step) / n_state[i]
                if drop > max_drop:
                    max_drop = drop
        if max_drop > 0.20 and depth < 10:
            n_m, dm1 = _advance_rk4(n_state, 0.5 * df_step, depth + 1)
            n_e, dm2 = _advance_rk4(n_m, 0.5 * df_step, depth + 1)
            return n_e, dm1 + dm2

        k2 = _vapor_fracs(np.maximum(1.0e-30, n_state - 0.5 * df_step * k1))
        k3 = _vapor_fracs(np.maximum(1.0e-30, n_state - 0.5 * df_step * k2))
        k4 = _vapor_fracs(np.maximum(1.0e-30, n_state - df_step * k3))
        x_rk4 = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if float(np.max(np.abs(x_rk4 - k2))) > 1.0e-6 and depth < 8:
            n_m, dm1 = _advance_rk4(n_state, 0.5 * df_step, depth + 1)
            n_e, dm2 = _advance_rk4(n_m, 0.5 * df_step, depth + 1)
            return n_e, dm1 + dm2
        dm = np.minimum(n_state, x_rk4 * df_step)
        return np.maximum(0.0, n_state - dm), dm

    x0 = _vapor_fracs(n_cur)
    cum_cond = np.zeros(n_s, dtype=np.float64)
    sub_n = max(1, int(n_substeps))

    max_drift = 0.0
    max_f_safe: Optional[float] = float(f_sched[-1])
    exceeded = False

    # If the requested schedule starts at f_sched[0] > 0, integrate from true initial state f = 0 first
    if f_sched[0] > 0.0:
        n_pre = max(sub_n, int(math.ceil(f_sched[0] / max(1.0e-4, 0.05 / float(sub_n)))))
        df_pre = f_sched[0] / float(n_pre)
        for j_pre in range(n_pre):
            n_prev_pre = n_cur.copy()
            n_cur, dm_pre = _advance_rk4(n_cur, df_pre)
            cum_cond += dm_pre
            x_tmp = _vapor_fracs(n_cur)
            d_tmp = float(np.max(np.abs(x_tmp - x0)))
            if d_tmp > max_drift:
                max_drift = d_tmp
            if not exceeded and d_tmp > float(drift_tolerance_site_frac):
                exceeded = True
                f_base_pre = j_pre * df_pre
                lo_b, hi_b = 0.0, df_pre
                for _ in range(28):
                    mid_b = 0.5 * (lo_b + hi_b)
                    n_mid, _ = _advance_rk4(n_prev_pre, mid_b)
                    if float(np.max(np.abs(_vapor_fracs(n_mid) - x0))) > float(drift_tolerance_site_frac):
                        hi_b = mid_b
                    else:
                        lo_b = mid_b
                max_f_safe = float(f_base_pre + 0.5 * (lo_b + hi_b))

    y_rem0 = n_cur / max(1.0e-300, float(np.sum(n_cur)))
    x_inst0 = _vapor_fracs(n_cur)
    c_tot0 = float(np.sum(cum_cond))
    x_cum0 = (cum_cond / c_tot0) if c_tot0 > 0.0 else x0
    drift0 = float(np.max(np.abs(x_inst0 - x0)))
    if drift0 > max_drift:
        max_drift = drift0

    steps: List[RayleighPVTStep] = [
        RayleighPVTStep(
            sublimed_fraction=float(f_sched[0]),
            remaining_source_fractions={species[i]: float(y_rem0[i]) for i in range(n_s)},
            instantaneous_vapor_fractions={species[i]: float(x_inst0[i]) for i in range(n_s)},
            cumulative_condensate_fractions={species[i]: float(x_cum0[i]) for i in range(n_s)},
            max_drift_from_initial=drift0,
        )
    ]

    for k in range(1, len(f_sched)):
        df_tot = f_sched[k] - f_sched[k - 1]
        df_sub = df_tot / float(sub_n)
        for s_j in range(sub_n):
            n_prev = n_cur.copy()
            n_cur, dm = _advance_rk4(n_cur, df_sub)
            cum_cond += dm
            if not exceeded:
                d_sub = float(np.max(np.abs(_vapor_fracs(n_cur) - x0)))
                if d_sub > float(drift_tolerance_site_frac):
                    exceeded = True
                    # Bisect exact crossing within this substep [0, df_sub]
                    f_base = f_sched[k - 1] + s_j * df_sub
                    lo_b, hi_b = 0.0, df_sub
                    for _ in range(28):
                        mid_b = 0.5 * (lo_b + hi_b)
                        n_mid, _ = _advance_rk4(n_prev, mid_b)
                        if float(np.max(np.abs(_vapor_fracs(n_mid) - x0))) > float(drift_tolerance_site_frac):
                            hi_b = mid_b
                        else:
                            lo_b = mid_b
                    max_f_safe = float(f_base + 0.5 * (lo_b + hi_b))

        y_rem = n_cur / max(1.0e-300, float(np.sum(n_cur)))
        x_inst = _vapor_fracs(n_cur)
        c_tot = float(np.sum(cum_cond))
        x_cum = (cum_cond / c_tot) if c_tot > 0.0 else x_inst
        drift = float(np.max(np.abs(x_inst - x0)))
        if drift > max_drift:
            max_drift = drift

        steps.append(
            RayleighPVTStep(
                sublimed_fraction=float(f_sched[k]),
                remaining_source_fractions={species[i]: float(y_rem[i]) for i in range(n_s)},
                instantaneous_vapor_fractions={species[i]: float(x_inst[i]) for i in range(n_s)},
                cumulative_condensate_fractions={species[i]: float(x_cum[i]) for i in range(n_s)},
                max_drift_from_initial=drift,
            )
        )

    return RayleighPVTDepletionResult(
        steps=tuple(steps),
        initial_vapor_fractions={species[i]: float(x0[i]) for i in range(n_s)},
        final_cumulative_condensate_fractions=dict(steps[-1].cumulative_condensate_fractions),
        max_instantaneous_drift=float(max_drift),
        max_sublimed_fraction_for_drift_limit=max_f_safe,
    )


# ============================================================================
# 5. BCF Adatom Surface Kinetics & Bauer / Matthews-Blakeslee Heteroepitaxy
# ============================================================================


@dataclass(frozen=True)
class BCFStepFlowReport:
    """Burton-Cabrera-Frank (1951) adatom diffusion, step-flow & spiral vapor-growth diagnostics."""

    temperature_K: float
    supersaturation_sigma: float
    chemical_potential_drive_eV: float
    adatom_residence_time_s: float
    surface_diffusivity_cm2_per_s: float
    adatom_diffusion_length_nm: float
    critical_2d_radius_nm: float
    terrace_width_nm: float
    bcf_characteristic_sigma1: float
    terrace_capture_efficiency: float
    mid_terrace_supersaturation_sigma: float
    mid_terrace_2d_barrier_over_kBT: float
    normal_growth_rate_nm_per_min: float
    step_velocity_nm_per_s: float
    growth_mode: str


def evaluate_bcf_step_flow_and_spiral_growth(
    *,
    temperature_K: float,
    vapor_pressure_bar: float,
    equilibrium_vapor_pressure_bar: float,
    molecular_mass_amu: float,
    lattice_hop_distance_angstrom: float,
    step_height_angstrom: float,
    area_per_fu_angstrom2: float,
    desorption_energy_eV: float,
    surface_diffusion_barrier_eV: float,
    gamma_lateral_eV_per_angstrom2: float,
    attempt_frequency_Hz: float = 1.0e13,
    vicinal_miscut_deg: Optional[float] = None,
    sticking_coeff: float = 1.0,
    step_kinetic_velocity_cm_per_s: Optional[float] = None,
) -> BCFStepFlowReport:
    """
    Evaluate Burton-Cabrera-Frank (1951) surface adatom reaction-diffusion growth on vicinal
    terraces (`vicinal_miscut_deg > 0`) or Cabrera-Vermilyea growth spirals (`L = 19 r_c`),
    including optional finite step-attachment kinetics (`step_kinetic_velocity_cm_per_s`):

        eta_capture = tanh(zeta) / [zeta * (1 + rho_step * tanh(zeta))],
        sigma_mid   = sigma * [1 - 1 / (cosh(zeta) + rho_step * sinh(zeta))],
        zeta = L / (2 * lambda_s),     rho_step = D_s / (k_step * lambda_s).
    """
    t_k = _check_positive_finite(temperature_K, "temperature_K")
    p_bar = _check_positive_finite(vapor_pressure_bar, "vapor_pressure_bar")
    p_eq = _check_positive_finite(equilibrium_vapor_pressure_bar, "equilibrium_vapor_pressure_bar")
    if p_bar <= p_eq:
        raise ValueError(
            f"BCF growth requires supersaturated vapor (vapor_pressure_bar={p_bar} > equilibrium_vapor_pressure_bar={p_eq})."
        )
    m_amu = _check_positive_finite(molecular_mass_amu, "molecular_mass_amu")
    a_hop = _check_positive_finite(lattice_hop_distance_angstrom, "lattice_hop_distance_angstrom")
    h_s = _check_positive_finite(step_height_angstrom, "step_height_angstrom")
    a_fu = _check_positive_finite(area_per_fu_angstrom2, "area_per_fu_angstrom2")
    e_des = _check_positive_finite(desorption_energy_eV, "desorption_energy_eV")
    e_diff = _check_finite(surface_diffusion_barrier_eV, "surface_diffusion_barrier_eV")
    if e_diff < 0.0:
        raise ValueError("surface_diffusion_barrier_eV must be non-negative.")
    gl = _check_positive_finite(gamma_lateral_eV_per_angstrom2, "gamma_lateral_eV_per_angstrom2")
    nu0 = _check_positive_finite(attempt_frequency_Hz, "attempt_frequency_Hz")
    alpha_s = _check_positive_finite(sticking_coeff, "sticking_coeff")
    if alpha_s > 1.0:
        raise ValueError("sticking_coeff must lie in (0, 1].")

    kbt = KB_EV_PER_K * t_k
    sigma = (p_bar - p_eq) / p_eq
    dmu = kbt * math.log(p_bar / p_eq)

    tau_s = math.exp(min(600.0, e_des / kbt)) / nu0
    d_s = ((a_hop * 1.0e-8) ** 2) * nu0 * math.exp(-min(600.0, e_diff / kbt))
    lam_cm = math.sqrt(d_s * tau_s)
    lam_A = lam_cm * 1.0e8
    lam_nm = lam_cm * 1.0e7

    rc_A = (h_s * gl * a_fu) / dmu
    rc_nm = rc_A * 0.1
    sigma1 = (19.0 * h_s * gl * a_fu) / (2.0 * kbt * max(1.0e-300, lam_A))

    if vicinal_miscut_deg is not None:
        theta = _check_positive_finite(vicinal_miscut_deg, "vicinal_miscut_deg")
        if theta >= 45.0:
            raise ValueError("vicinal_miscut_deg must lie in (0, 45).")
        l_A = h_s / math.tan(math.radians(theta))
    else:
        l_A = 19.0 * rc_A
    l_nm = l_A * 0.1

    zeta = l_A / (2.0 * max(1.0e-300, lam_A))
    rho_step = 0.0
    if step_kinetic_velocity_cm_per_s is not None:
        k_step = _check_positive_finite(step_kinetic_velocity_cm_per_s, "step_kinetic_velocity_cm_per_s")
        rho_step = d_s / (k_step * max(1.0e-300, lam_cm))

    if zeta < 1.0e-6:
        t_over_z = 1.0 - (zeta * zeta) / 3.0 + 2.0 * (zeta ** 4) / 15.0
        th_z = zeta * t_over_z
        eta = t_over_z / (1.0 + rho_step * th_z)
        inv_denom = 1.0 / (math.cosh(zeta) + rho_step * math.sinh(zeta))
    elif zeta > 300.0:
        eta = 1.0 / (zeta * (1.0 + rho_step))
        inv_denom = 0.0
    else:
        th_z = math.tanh(zeta)
        eta = th_z / (zeta * (1.0 + rho_step * th_z))
        inv_denom = 1.0 / (math.cosh(zeta) + rho_step * math.sinh(zeta))

    sigma_mid = sigma * (1.0 - inv_denom)
    dmu_mid = kbt * math.log(1.0 + max(0.0, sigma_mid))
    if dmu_mid > 1.0e-30:
        dg_mid_over_kbt = (math.pi * ((h_s * gl) ** 2) * a_fu) / (dmu_mid * kbt)
    else:
        dg_mid_over_kbt = math.inf

    # Hertz-Knudsen net impingement flux [mol / (cm^2 s)]
    m_kg = m_amu * 1.0e-3
    j_max_cm2_s = (
        alpha_s * ((p_bar - p_eq) * 1.0e5) / math.sqrt(2.0 * math.pi * m_kg * R_GAS_J_PER_MOL_K * t_k)
    ) * 1.0e-4
    j_bcf = eta * j_max_cm2_s
    v_mol_cm3 = (a_fu * h_s) * ANGSTROM3_PER_FU_TO_CM3_PER_MOL
    r_cm_s = j_bcf * v_mol_cm3
    r_nm_min = float(r_cm_s * 1.0e7 * 60.0)
    v_step_nm_s = float(r_cm_s * 1.0e7 * (l_A / h_s))

    if dg_mid_over_kbt < 3.0:
        mode = "kinetic_rough"
    elif dg_mid_over_kbt <= 40.0 and zeta > 1.0:
        mode = "2d_island_nucleation"
    elif vicinal_miscut_deg is not None:
        mode = "vicinal_step_flow"
    else:
        mode = "spiral_bcf"

    return BCFStepFlowReport(
        temperature_K=t_k,
        supersaturation_sigma=float(sigma),
        chemical_potential_drive_eV=float(dmu),
        adatom_residence_time_s=float(tau_s),
        surface_diffusivity_cm2_per_s=float(d_s),
        adatom_diffusion_length_nm=float(lam_nm),
        critical_2d_radius_nm=float(rc_nm),
        terrace_width_nm=float(l_nm),
        bcf_characteristic_sigma1=float(sigma1),
        terrace_capture_efficiency=float(eta),
        mid_terrace_supersaturation_sigma=float(sigma_mid),
        mid_terrace_2d_barrier_over_kBT=float(dg_mid_over_kbt),
        normal_growth_rate_nm_per_min=r_nm_min,
        step_velocity_nm_per_s=v_step_nm_s,
        growth_mode=mode,
    )


@dataclass(frozen=True)
class EpitaxialStrainReport:
    """Bauer heteroepitaxial wetting mode and Matthews-Blakeslee (1974) critical thickness."""

    misfit_strain: float
    biaxial_modulus_GPa: float
    elastic_energy_meV_per_angstrom2_per_monolayer: float
    bauer_wetting_parameter_J_per_m2: float
    thermodynamic_growth_mode: str
    geometry: str
    critical_thickness_angstrom: float
    critical_monolayers: float
    is_sub_monolayer_dislocated: bool
    force_balance_residual_dimensionless: float


def evaluate_epitaxial_growth_mode_and_critical_thickness(
    *,
    film_lattice_constant_angstrom: float,
    substrate_lattice_constant_angstrom: float,
    burgers_vector_angstrom: float,
    poisson_ratio: float,
    shear_modulus_GPa: float = 50.0,
    dislocation_angle_alpha_deg: float = 60.0,
    glide_angle_lambda_deg: float = 60.0,
    core_parameter: float = 1.0,
    geometry: str = "uncapped_single_layer",
    monolayer_thickness_angstrom: Optional[float] = None,
    gamma_film_J_per_m2: float = 1.0,
    gamma_substrate_J_per_m2: float = 1.0,
    gamma_interface_J_per_m2: float = 0.0,
) -> EpitaxialStrainReport:
    """
    Evaluate Bauer heteroepitaxial wetting mode (Frank-van der Merwe / Stranski-Krastanov /
    Volmer-Weber) and Matthews-Blakeslee (1974) mechanical equilibrium critical thickness `h_c`:

        h_c = C * [ln(h_c / b) + alpha_core],
        C   = n_int * b * (1 - nu * cos^2(alpha)) / [8 * pi * (1 + nu) * |eps_m| * cos(lambda)],

    with `n_int = 1` for `"uncapped_single_layer"` (1 interface) and `n_int = 2` for
    `"capped_double_interface"` (2 interfaces).
    """
    a_f = _check_positive_finite(film_lattice_constant_angstrom, "film_lattice_constant_angstrom")
    a_s = _check_positive_finite(substrate_lattice_constant_angstrom, "substrate_lattice_constant_angstrom")
    b_vec = _check_positive_finite(burgers_vector_angstrom, "burgers_vector_angstrom")
    nu = _check_finite(poisson_ratio, "poisson_ratio")
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"poisson_ratio must lie in (-1, 0.5), got {nu}.")
    g_gpa = _check_positive_finite(shear_modulus_GPa, "shear_modulus_GPa")
    alpha_rad = math.radians(_check_finite(dislocation_angle_alpha_deg, "dislocation_angle_alpha_deg"))
    lam_rad = math.radians(_check_finite(glide_angle_lambda_deg, "glide_angle_lambda_deg"))
    cos_lam = abs(math.cos(lam_rad))
    if cos_lam <= 1.0e-9:
        raise ValueError("cos(glide_angle_lambda_deg) must be non-zero for misfit glide.")
    c_core = _check_positive_finite(core_parameter, "core_parameter")

    geom = str(geometry).strip().lower()
    if geom == "uncapped_single_layer":
        n_int = 1.0
    elif geom == "capped_double_interface":
        n_int = 2.0
    else:
        raise ValueError(
            f"geometry must be 'uncapped_single_layer' or 'capped_double_interface'; got {geometry!r}."
        )

    gf = _check_finite(gamma_film_J_per_m2, "gamma_film_J_per_m2")
    gs = _check_finite(gamma_substrate_J_per_m2, "gamma_substrate_J_per_m2")
    gi = _check_finite(gamma_interface_J_per_m2, "gamma_interface_J_per_m2")
    d_gamma = gf + gi - gs

    eps_m = (a_s - a_f) / a_f
    abs_eps = abs(eps_m)
    y_biax = 2.0 * g_gpa * (1.0 + nu) / (1.0 - nu)
    h_ml = (
        _check_positive_finite(monolayer_thickness_angstrom, "monolayer_thickness_angstrom")
        if monolayer_thickness_angstrom is not None
        else 0.5 * a_f
    )
    # 1 GPa * 1 A = 1e9 J/m^3 * 1e-10 m = 0.1 J/m^2 = 0.1 / 16.02176634 eV/A^2 = 6.241509074 meV/A^2
    u_ml_mev_a2 = float(y_biax * (eps_m ** 2) * h_ml * (1.0e3 / 160.2176634))

    if d_gamma > 0.0:
        th_mode = "Volmer_Weber"
    elif abs_eps <= 1.0e-12:
        th_mode = "Frank_van_der_Merwe"
    else:
        th_mode = "Stranski_Krastanov"

    if abs_eps <= 1.0e-12:
        return EpitaxialStrainReport(
            misfit_strain=float(eps_m),
            biaxial_modulus_GPa=float(y_biax),
            elastic_energy_meV_per_angstrom2_per_monolayer=0.0,
            bauer_wetting_parameter_J_per_m2=float(d_gamma),
            thermodynamic_growth_mode=th_mode,
            geometry=geom,
            critical_thickness_angstrom=math.inf,
            critical_monolayers=math.inf,
            is_sub_monolayer_dislocated=False,
            force_balance_residual_dimensionless=0.0,
        )

    c_mb = (n_int * b_vec * (1.0 - nu * (math.cos(alpha_rad) ** 2))) / (
        8.0 * math.pi * (1.0 + nu) * abs_eps * cos_lam
    )

    def _g(h: float) -> float:
        return h - c_mb * (math.log(h / b_vec) + c_core)

    h_start = max(b_vec, c_mb)
    if _g(h_start) >= 0.0:
        # Ultra-high misfit: dislocation is favorable even at single Burgers-vector thickness
        h_c = b_vec
        sub_ml = True
        fb_res = 0.0
    else:
        sub_ml = False
        h_lo = h_start
        h_hi = max(2.0 * h_start, 4.0 * b_vec)
        while _g(h_hi) <= 0.0:
            h_hi *= 2.0
        h_c = 0.5 * (h_lo + h_hi)
        for _ in range(80):
            gv = _g(h_c)
            if abs(gv) <= 1.0e-14 * max(1.0, h_c) or (h_hi - h_lo) <= 1.0e-14 * max(1.0, h_c):
                break
            if gv < 0.0:
                h_lo = h_c
            else:
                h_hi = h_c
            dgv = 1.0 - c_mb / h_c
            if dgv > 1.0e-12:
                h_new = h_c - gv / dgv
                if h_lo < h_new < h_hi:
                    h_c = h_new
                    continue
            h_c = 0.5 * (h_lo + h_hi)
        rhs = c_mb * (math.log(h_c / b_vec) + c_core)
        fb_res = abs(h_c - rhs) / max(1.0e-300, abs(rhs))

    return EpitaxialStrainReport(
        misfit_strain=float(eps_m),
        biaxial_modulus_GPa=float(y_biax),
        elastic_energy_meV_per_angstrom2_per_monolayer=u_ml_mev_a2,
        bauer_wetting_parameter_J_per_m2=float(d_gamma),
        thermodynamic_growth_mode=th_mode,
        geometry=geom,
        critical_thickness_angstrom=float(h_c),
        critical_monolayers=float(h_c / h_ml),
        is_sub_monolayer_dislocated=sub_ml,
        force_balance_residual_dimensionless=float(fb_res),
    )


__all__ = [
    "ANGSTROM3_PER_FU_TO_CM3_PER_MOL",
    "BAR_CM3_TO_J",
    "BCFStepFlowReport",
    "CVDGroveGrowthResult",
    "CVDDepositionMapResult",
    "CVDPhasePointResult",
    "CVTTransportResult",
    "EV_PER_J_MOL",
    "EpitaxialStrainReport",
    "GasEquilibriumResult",
    "GasSpeciesSpec",
    "HertzKnudsenFluxResult",
    "IdealGasMixtureModel",
    "R_BAR_CM3_PER_MOL_K",
    "RayleighPVTDepletionResult",
    "RayleighPVTStep",
    "SublimationEquilibriumResult",
    "VaporSublatticePartitionSpec",
    "ZoneSaturationResult",
    "evaluate_bcf_step_flow_and_spiral_growth",
    "evaluate_cvd_deposition_point",
    "evaluate_cvd_grove_growth_rate",
    "evaluate_epitaxial_growth_mode_and_critical_thickness",
    "evaluate_fuller_binary_diffusivity",
    "evaluate_hertz_knudsen_sublimation_flux",
    "map_cvd_deposition_field",
    "scan_cvt_temperature_window",
    "simulate_cvt_ampoule_transport",
    "simulate_rayleigh_pvt_source_depletion",
    "solve_condensation_temperature",
    "solve_equilibrium_vapor_pressure",
    "solve_gas_phase_equilibrium",
    "solve_heterogeneous_zone_saturation",
    "solve_inverse_vapor_feed_for_target_crystal",
    "solve_vapor_solid_partitioning",
]
