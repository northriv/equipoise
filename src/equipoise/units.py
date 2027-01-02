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

import warnings
from types import MappingProxyType
from typing import Any, Dict, Mapping, Tuple

import numpy as np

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


def positions_of_sites(positions: Any, sites: int, name: str = "site_positions") -> np.ndarray:
    """One row with one to three components for each site, removed ones included. A plain list of numbers is a chain. Any other list is refused."""
    try:
        rows = np.asarray(positions, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be rows of numbers, all with the same number of components.") from None
    rows = rows[:, None] if rows.ndim == 1 else rows
    if rows.ndim != 2 or len(rows) != sites or not 1 <= rows.shape[1] <= 3:
        raise ValueError(f"{name} must have {sites} rows with one to three components, got a list of the shape {np.shape(positions)}.")
    return rows


def shortest_distance(positions: np.ndarray) -> float:
    """The distance of the two nearest sites that are not at one place, infinite if all are. Of a large lattice the first 200 sites are compared with all."""
    lengths = np.linalg.norm(positions[:200, None] - positions[None], axis=2)
    return float(np.min(lengths[lengths > 1.0e-6 * np.max(lengths, initial=0.0)], initial=np.inf))


def noted_g_tensors(metadata: Any) -> np.ndarray | None:
    """
    The g tensor that the metadata of a specification name for the magnetic moments, or None: `moment_g_tensor` (for the moments
    alone), else `g_tensor_override` (for the field term as well), else `g_tensor` or `site_g_tensors` of the operator dictionary.
    Shape (3, 3), or (n_sites, 3, 3) where each site has its own, which `moment_g_tensor` may also give.
    """
    if not isinstance(metadata, Mapping):
        return None
    dictionary = metadata.get("operator_dictionary")
    dictionary = dictionary if isinstance(dictionary, Mapping) else {}
    named = (metadata.get("moment_g_tensor"), metadata.get("g_tensor_override"), dictionary.get("g_tensor"), dictionary.get("site_g_tensors"))
    for given in named:
        if given is not None:
            tensors = np.array(given, dtype=np.float64)
            return tensors.reshape(3, 3) if tensors.size == 9 else tensors.reshape(-1, 3, 3)
    return None


def single_g_tensor(tensors: np.ndarray) -> np.ndarray:
    """The one g tensor of the result of `noted_g_tensors`. Refuses tensors that differ between the sites."""
    if tensors.ndim == 2:
        return tensors
    if not np.allclose(tensors, tensors[0], rtol=0.0, atol=1.0e-12):
        raise ValueError(
            "The g tensor differs between the sites (`site_g_tensors` of the operator dictionary), but one g tensor is needed here. "
            "Give one, e.g. with g_tensor=, or use a function that has one for each site: FTLM, TPQ, purification, METTS and the "
            "finite-temperature dynamics of the magnetic moments of a custom_spin_lattice, classical Monte Carlo, linear spin waves."
        )
    return tensors[0].copy()


def is_bohr_magneton(mu_b_meV: float) -> bool:
    """Whether the `mu_b` of a field term, in meV per unit of the field, is the Bohr magneton in meV/T: the field is then in T."""
    return abs(float(mu_b_meV) / MUB_MEV_PER_T - 1.0) < 1.0e-3


def field_in_tesla(on_spins_meV: np.ndarray, g_tensors: np.ndarray, noted_T: Any = None) -> np.ndarray:
    """
    The field `B` in T that acts on the spins as `-(mu_B B g) . S = -on_spins . S`. `on_spins_meV` and `g_tensors` may be given for each
    site. A noted field is taken where it does the same: it also holds the part along an axis on which the g tensor vanishes.
    """
    tensors = np.asarray(g_tensors, dtype=np.float64).reshape(-1, 3, 3)
    on_spins = np.broadcast_to(np.asarray(on_spins_meV, dtype=np.float64), (len(tensors), 3)).reshape(-1) / MUB_MEV_PER_T
    rows = np.swapaxes(tensors, 1, 2).reshape(-1, 3)
    if noted_T is not None:
        noted = np.asarray(noted_T, dtype=np.float64).reshape(3)
        if np.linalg.norm(rows @ noted - on_spins) <= 1.0e-6 * np.linalg.norm(on_spins):
            return noted
    return np.linalg.lstsq(rows, on_spins, rcond=1.0e-9)[0]


def noted_van_vleck_chi(metadata: Any) -> np.ndarray | None:
    """The Van Vleck susceptibility in emu/mol, shape (3, 3), that the operator dictionary in the metadata gives, or None."""
    dictionary = metadata.get("operator_dictionary") if isinstance(metadata, Mapping) else None
    dictionary = dictionary if isinstance(dictionary, Mapping) else {}
    for name in ("van_vleck_chi_emu_per_mol", "chi_vv_emu_per_mol"):
        if dictionary.get(name) is not None:
            return np.array(dictionary[name], dtype=np.float64).reshape(3, 3)
    return None


def van_vleck_part(
    model: Any,
    *,
    energy_scale_meV: float,
    g_tensors: np.ndarray,
    chi_override: np.ndarray | None = None,
    use_metadata: bool = True,
    applied_T: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Van Vleck susceptibility `chi` in emu/mol (given, or from the operator dictionary in the metadata) and Van Vleck moment `chi B` per
    site in mu_B, in the field that acts on the spins of a specification or a model object, or in the field `applied_T` that replaces it.
    """
    metadata = getattr(model, "spec_metadata", getattr(model, "metadata", None))
    metadata = metadata if isinstance(metadata, Mapping) else {}
    chi = noted_van_vleck_chi(metadata) if chi_override is None and use_metadata else chi_override
    if chi is None or not np.any(np.asarray(chi, dtype=np.float64)):
        return np.zeros((3, 3), dtype=np.float64), np.zeros(3, dtype=np.float64)
    chi = np.array(chi, dtype=np.float64).reshape(3, 3)
    if applied_T is None:
        field_T = model.applied_field_tesla(float(energy_scale_meV), np.asarray(g_tensors, dtype=np.float64))
    else:
        field_T = np.asarray(applied_T, dtype=np.float64).reshape(3)
    noted = metadata.get("B_cubic_T") if applied_T is None else None
    if noted is not None and np.linalg.norm(field_T - noted) > 1.0e-6 * max(np.linalg.norm(field_T), np.linalg.norm(noted)):
        warnings.warn(
            f"metadata['B_cubic_T'] = {[float(x) for x in noted]} is not the field that acts on the spins; the Van Vleck moment is the one in "
            f"the latter, B = {[round(float(x), 6) for x in field_T]} T.",
            stacklevel=3,
        )
    return chi, chi @ field_T * (MUB_MEV_PER_T / CHI_ION_MEV_TO_EMU_PER_MOL)


def read_observable(name: Any) -> str:
    """
    What the name of an observable of the spin dynamics stands for: `magnetic_moment` (moments `g S` in mu_B; also `moment`, `dipole`,
    `mu_b`) or `spin` (also `s`). Any other name is refused.
    """
    key = str(name).strip().lower()
    if key.startswith("mag") or key in ("moment", "dipole", "mu_b"):
        return "magnetic_moment"
    if key in ("spin", "s"):
        return "spin"
    raise ValueError(f"Unknown observable {name!r}; expected 'magnetic_moment' or 'spin'.")


def spin_z_g_factor(g_row: np.ndarray, isotropic: bool) -> float:
    """
    `g_z` in `chi_zz = g_z^2 chi(S^z, S^z)` for the z row of a g tensor. `chi_zz = row chi_S row^T`, so that the length of the row is
    enough where the spins are isotropic. Anywhere else (e.g. in a field) in-plane entries of the row are refused.
    """
    g_z = float(np.linalg.norm(g_row))
    if not isotropic and bool(np.any(np.abs(g_row[:2]) > 1.0e-12 * g_z)):
        raise ValueError(
            f"The z row of the g tensor {[float(x) for x in g_row]} has in-plane entries, and the spin susceptibility of this model in a "
            "field is not isotropic: chi_zz would need its in-plane part as well. Give a g tensor without them, or g_z for the part along z."
        )
    return g_z


class SpecificationNotes:
    """
    Base class of the model objects that a `SpinModelSpec` can be turned into. It keeps what the Hamiltonian of the object
    does not show, so that a solver gives the same answer for the object as for the specification.

    `spec_metadata` holds entries as in `SpinModelSpec.metadata`: `energy_unit` (the unit of the couplings), `moment_g_tensor`
    (the g tensor of the magnetic moments), `operator_dictionary` and `B_cubic_T` (the Van Vleck part). The conversions of a
    specification set it, and `to_spec()` hands it back. It is empty for an object that is built directly.
    """

    spec_metadata: Mapping[str, Any] = MappingProxyType({})

    def moment_g_tensor(self) -> np.ndarray:
        """The g tensor of magnetizations and susceptibilities: the one of the specification, else 2 as for a free electron spin."""
        noted = noted_g_tensors(self.spec_metadata)
        return 2.0 * np.eye(3, dtype=np.float64) if noted is None else single_g_tensor(noted)

    def _with_moments(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """The metadata of `to_spec()`, with `moment_g_tensor` added where they name another g tensor for the moments than this object has."""
        noted = noted_g_tensors(self.spec_metadata)
        if noted is not None and not np.array_equal(noted_g_tensors(metadata), noted):
            metadata["moment_g_tensor"] = noted.tolist()
        return metadata


def coupling_unit(model: Any, energy_unit: str | None = None) -> str:
    """
    The unit of the couplings of a specification or a model object: `energy_unit` if it is given, else the entry `energy_unit`
    of the metadata, else meV.
    """
    if energy_unit is not None:
        return str(energy_unit)
    metadata = getattr(model, "spec_metadata", getattr(model, "metadata", None))
    return str(metadata.get("energy_unit") or "meV") if isinstance(metadata, Mapping) else "meV"
