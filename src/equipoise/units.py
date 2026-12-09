# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Physical Constants and Experimental Unit Conversions (`equipoise.units`)
========================================================================

Provides CODATA-2018/2022 exact SI physical constants and deterministic energy,
temperature, magnetic-field, frequency, and molar susceptibility conversions
bridging internal lattice/atomic energy scales (`meV`) to experimental bulk and
resonance units (`K`, `T`, `cm^-1`, `GHz`, `MHz`, `emu/mol`, `J/(mol K)`, `mu_B`).
"""

from __future__ import annotations

from typing import Dict

# Exact SI defining constants (CODATA 2018 / 2022)
EV_TO_J: float = 1.602176634e-19
MEV_TO_J: float = 1.602176634e-22
KB_J_PER_K: float = 1.380649e-23
KB_ERG_PER_K: float = 1.380649e-16
PLANCK_H_J_S: float = 6.62607015e-34
PLANCK_HBAR_J_S: float = 1.0545718176461565e-34
SPEED_OF_LIGHT_M_PER_S: float = 299792458.0
NA_PER_MOL: float = 6.02214076e23
R_GAS_J_PER_MOL_K: float = NA_PER_MOL * KB_J_PER_K  # 8.31446261815324 J / (mol K)

# Bohr & nuclear magnetons and electron free-spin g-factor
MUB_J_PER_T: float = 9.2740100783e-24
MUB_ERG_PER_OE: float = 9.2740100783e-21
MUN_J_PER_T: float = 5.0507837461e-27
G_ELECTRON_FREE: float = 2.00231930436256

# Derived atomic / condensed-matter spectroscopy conversions (base energy unit: meV)
KB_MEV_PER_K: float = KB_J_PER_K / MEV_TO_J  # 0.08617333262145179 meV / K
MEV_TO_K: float = 1.0 / KB_MEV_PER_K  # 11.604518121550082 K / meV
MUB_MEV_PER_T: float = MUB_J_PER_T / MEV_TO_J  # 0.05788381806073801 meV / T
MUB_K_PER_T: float = MUB_J_PER_T / KB_J_PER_K  # 0.6717138156693012 K / T
MUB_GHZ_PER_T: float = MUB_J_PER_T / (PLANCK_H_J_S * 1.0e9)  # 13.9962449361 GHz / T
MEV_TO_GHZ: float = MEV_TO_J / (PLANCK_H_J_S * 1.0e9)  # 241.7989242084918 GHz / meV
MEV_TO_MHZ: float = MEV_TO_GHZ * 1.0e3  # 241798.9242084918 MHz / meV
INV_CM_TO_J: float = 100.0 * PLANCK_H_J_S * SPEED_OF_LIGHT_M_PER_S
INV_CM_TO_MEV: float = INV_CM_TO_J / MEV_TO_J  # 0.12398419843320026 meV / cm^-1
MEV_TO_INV_CM: float = 1.0 / INV_CM_TO_MEV  # 8.06554393734921 cm^-1 / meV
INV_CM_TO_K: float = INV_CM_TO_J / KB_J_PER_K  # 1.4387768775039337 K / cm^-1

# Molar susceptibility & magnetization conversions:
#   1 J / T^2 = 10^7 erg / (10^4 Oe)^2 = 0.1 erg / Oe^2 = 0.1 emu (cm^3 in CGS-emu).
#   For single-ion susceptibility chi_ion in [mu_B^2 / meV]:
#     chi_molar [emu / mol] = NA * (0.1 * MUB_J_PER_T^2 / MEV_TO_J) * chi_ion
#   Check: for S = 1/2, g = 2 at T = 1 K, chi_ion = 1 / (k_B * 1 K) = 11.604518 mu_B^2/meV
#     => chi_molar = 0.375148 emu / mol (= N_A * mu_B^2 / k_B).
CHI_ION_MEV_TO_EMU_PER_MOL: float = NA_PER_MOL * (0.1 * (MUB_J_PER_T * MUB_J_PER_T) / MEV_TO_J)
MU_B_PER_ION_TO_EMU_PER_MOL: float = NA_PER_MOL * MUB_ERG_PER_OE  # 5584.939... emu / mol per mu_B
CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL: float = (
    NA_PER_MOL * (MUB_ERG_PER_OE * MUB_ERG_PER_OE) / (3.0 * KB_ERG_PER_K)
)  # C = factor * p_eff^2 (~ 0.125049 * g^2 S(S+1) emu K / mol)

_ENERGY_TO_MEV: Dict[str, float] = {
    "mev": 1.0,
    "ev": 1.0e3,
    "k": KB_MEV_PER_K,
    "kelvin": KB_MEV_PER_K,
    "cm-1": INV_CM_TO_MEV,
    "cm^-1": INV_CM_TO_MEV,
    "kaiser": INV_CM_TO_MEV,
    "ghz": 1.0 / MEV_TO_GHZ,
    "mhz": 1.0 / MEV_TO_MHZ,
    "thz": 1.0e3 / MEV_TO_GHZ,
    "j": 1.0 / MEV_TO_J,
}


def energy_to_mev(value: float, unit: str = "meV") -> float:
    """Converts a scalar energy quantity from `unit` (`meV`, `eV`, `K`, `cm^-1`, `GHz`, `MHz`, `THz`, `J`) to `meV`."""
    key = str(unit).strip().lower()
    if key not in _ENERGY_TO_MEV:
        raise ValueError(
            f"Unsupported energy unit {unit!r}; supported units: {sorted(_ENERGY_TO_MEV.keys())}"
        )
    return float(value) * _ENERGY_TO_MEV[key]


def convert_energy(value: float, src_unit: str, dst_unit: str) -> float:
    """Converts an energy value between any pair of supported spectroscopic/thermal units."""
    val_mev = energy_to_mev(value, src_unit)
    dst_key = str(dst_unit).strip().lower()
    if dst_key not in _ENERGY_TO_MEV:
        raise ValueError(
            f"Unsupported target energy unit {dst_unit!r}; supported units: {sorted(_ENERGY_TO_MEV.keys())}"
        )
    return val_mev / _ENERGY_TO_MEV[dst_key]


def effective_moment_from_curie_constant(curie_emu_k_per_mol: float) -> float:
    """Returns `p_eff` [in `mu_B`] from a molar Curie constant `C` [in `emu K / mol`]."""
    c_val = float(curie_emu_k_per_mol)
    if c_val < 0.0:
        raise ValueError(f"Curie constant must be non-negative, got {c_val}")
    return (c_val / CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL) ** 0.5
