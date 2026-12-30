# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Self-consistent Fermi level and defect charge-state fractions from global charge neutrality.

Each defect species `X` has a fixed (frozen-in) total concentration `N_X`, distributed over its
charge states `q` with Boltzmann weights at the Fermi level `E_F` (measured from the VBM):

$$
f_q(E_F) = \frac{g_q \exp[-(E^f_q + q E_F)/k_B T]}{\sum_{q'} g_{q'} \exp[-(E^f_{q'} + q' E_F)/k_B T]},
$$

where `E^f_q` is the formation energy of charge state `q` at `E_F = 0` (only differences within a
species matter, so a common constant drops out). `E_F` follows from

$$
\sum_X N_X \sum_q q f_q(E_F) + p(E_F) - n(E_F) + \rho_\mathrm{fixed} = 0,
$$

with nondegenerate free carriers `n = N_c (T/300)^{3/2} e^{-(E_g - E_F)/k_B T}`,
`p = N_v (T/300)^{3/2} e^{-E_F/k_B T}`. The total charge decreases strictly with `E_F`
(`d<q>/dE_F = -Var(q)/k_B T`), so the root is found by bisection.

This is the "frozen defect, equilibrated electrons" picture (as in SC-Fermi): the defects stay where
growth / annealing left them, only electrons redistribute. Optical pumping (e.g. NV^- -> NV^0
photoionization under green light) is a non-equilibrium effect and is not included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .resonance import ParameterProvenance
from .units import KB_MEV_PER_K

__all__ = [
    "ChargeStateDefect",
    "solve_charge_neutrality",
    "DIAMOND_DEFECT_LEVELS",
    "diamond_nitrogen_nv_defects",
    "ppm_to_cm3",
    "cm3_to_ppm",
]

_KB_EV_PER_K: float = KB_MEV_PER_K * 1.0e-3
_DIAMOND_ATOMS_PER_CM3: float = 8.0 / (0.356683e-7) ** 3  # 1.762e23 cm^-3


def ppm_to_cm3(ppm: float, host_atoms_per_cm3: float = _DIAMOND_ATOMS_PER_CM3) -> float:
    """Concentration in ppm of host atoms -> cm^-3 (default host: diamond, 1.762e23 atoms/cm^3)."""
    return float(ppm) * 1.0e-6 * float(host_atoms_per_cm3)


def cm3_to_ppm(n_cm3: float, host_atoms_per_cm3: float = _DIAMOND_ATOMS_PER_CM3) -> float:
    return float(n_cm3) / (1.0e-6 * float(host_atoms_per_cm3))


@dataclass(frozen=True)
class ChargeStateDefect:
    """
    One defect species with a frozen total concentration `concentration_cm3` and charge states `q`
    whose formation energies at `E_F = 0` (VBM) are `formation_energy_at_vbm_eV[q]` (up to a common
    constant). `degeneracy[q]` (default 1) is the internal (spin x orbital) degeneracy.
    """

    name: str
    concentration_cm3: float
    formation_energy_at_vbm_eV: Mapping[int, float]
    degeneracy: Mapping[int, float] = field(default_factory=dict)
    provenance: ParameterProvenance | None = None

    def __post_init__(self):
        if float(self.concentration_cm3) < 0.0:
            raise ValueError(f"{self.name}: concentration_cm3 must be >= 0.")
        if not self.formation_energy_at_vbm_eV:
            raise ValueError(f"{self.name}: at least one charge state is required.")
        for q, g in dict(self.degeneracy).items():
            if int(q) not in {int(k) for k in self.formation_energy_at_vbm_eV} or float(g) <= 0.0:
                raise ValueError(f"{self.name}: degeneracy[{q}] must refer to a charge state and be > 0.")

    @property
    def charge_states(self) -> Tuple[int, ...]:
        return tuple(sorted(int(q) for q in self.formation_energy_at_vbm_eV))

    @classmethod
    def from_transition_levels(
        cls,
        name: str,
        concentration_cm3: float,
        levels_above_vbm_eV: Mapping[Tuple[int, int], float],
        *,
        degeneracy: Mapping[int, float] | None = None,
        provenance: ParameterProvenance | None = None,
    ) -> "ChargeStateDefect":
        """
        Builds the species from consecutive thermodynamic transition levels `eps(q+1/q)` (eV above the
        VBM), keyed `(q + 1, q)`. The chain must be contiguous, e.g. `{(1, 0): 3.77}` for a single donor
        or `{(1, 0): 1.1, (0, -1): 2.7}`.
        """
        if not levels_above_vbm_eV:
            raise ValueError("levels_above_vbm_eV must contain at least one (q+1, q) level.")
        lv = {(int(a), int(b)): float(e) for (a, b), e in levels_above_vbm_eV.items()}
        for a, b in lv:
            if a != b + 1:
                raise ValueError(f"Transition level keys must be (q+1, q); got {(a, b)}.")
        q_hi = max(a for a, _ in lv)
        q_lo = min(b for _, b in lv)
        ef: Dict[int, float] = {q_hi: 0.0}
        for q in range(q_hi - 1, q_lo - 1, -1):
            if (q + 1, q) not in lv:
                raise ValueError(f"Missing transition level ({q + 1}/{q}); the chain must be contiguous.")
            # E_f(q+1) + (q+1) eps = E_f(q) + q eps  =>  E_f(q) = E_f(q+1) + eps
            ef[q] = ef[q + 1] + lv[(q + 1, q)]
        return cls(name, float(concentration_cm3), ef, dict(degeneracy or {}), provenance)

    @classmethod
    def from_formation_energies(
        cls,
        name: str,
        concentration_cm3: float,
        formation_result: Mapping[str, Any],
        *,
        degeneracy: Mapping[int, float] | None = None,
    ) -> "ChargeStateDefect":
        """Builds the species from the output of `compute_defect_formation_energies`."""
        summ = formation_result["charge_state_summary"]
        ef = {int(q): float(d["E_f_at_vbm_eV"]) for q, d in summ.items()}
        prov = formation_result.get("provenance")
        if isinstance(prov, Mapping):
            prov = ParameterProvenance(
                source=str(prov.get("source", "dft")), convention=str(prov.get("convention", "")),
                reference=prov.get("reference"), unit="eV",
            )
        return cls(name, float(concentration_cm3), ef, dict(degeneracy or {}), prov)

    def fractions(self, fermi_level_eV: float, temperature_K: float) -> Dict[int, float]:
        qs = self.charge_states
        kt = _KB_EV_PER_K * float(temperature_K)
        g = np.array([float(dict(self.degeneracy).get(q, 1.0)) for q in qs])
        e = np.array([float(self.formation_energy_at_vbm_eV[q]) + q * float(fermi_level_eV) for q in qs])
        x = np.log(g) - e / kt
        x -= np.max(x)
        w = np.exp(x)
        w /= np.sum(w)
        return {q: float(wi) for q, wi in zip(qs, w)}


def _total_charge_cm3(
    ef: float,
    defects: Sequence[ChargeStateDefect],
    band_gap_eV: float,
    temperature_K: float,
    nc_nv: Tuple[float, float] | None,
    fixed_charge_cm3: float,
) -> Tuple[float, float, float]:
    kt = _KB_EV_PER_K * float(temperature_K)
    rho = float(fixed_charge_cm3)
    for d in defects:
        fr = d.fractions(ef, temperature_K)
        rho += float(d.concentration_cm3) * sum(q * f for q, f in fr.items())
    n = p = 0.0
    if nc_nv is not None:
        scale = (float(temperature_K) / 300.0) ** 1.5
        n = float(nc_nv[0]) * scale * math.exp(min(700.0, -(float(band_gap_eV) - ef) / kt))
        p = float(nc_nv[1]) * scale * math.exp(min(700.0, -ef / kt))
        rho += p - n
    return rho, n, p


def _net_charge(
    ef: float,
    defects: Sequence[ChargeStateDefect],
    band_gap_eV: float,
    temperature_K: float,
    nc_nv: Tuple[float, float] | None,
    fixed_charge_cm3: float,
) -> float:
    """
    Net charge as (dominant charge states) + (small deviations from them), added without rounding error. Near compensation
    the plain sum loses the deviations, which fix the Fermi level, as soon as they are below 1e-16 of the concentration.
    """
    kt = _KB_EV_PER_K * float(temperature_K)
    terms: List[float] = [float(fixed_charge_cm3)]
    for d in defects:
        qs = d.charge_states
        g = np.array([float(dict(d.degeneracy).get(q, 1.0)) for q in qs])
        x = np.log(g) - np.array([float(d.formation_energy_at_vbm_eV[q]) + q * ef for q in qs]) / kt
        w = np.exp(x - np.max(x))
        w = w / np.sum(w)
        q0, c = qs[int(np.argmax(w))], float(d.concentration_cm3)
        terms.append(c * q0)
        terms += [c * (q - q0) * float(f) for q, f in zip(qs, w) if q != q0]
    if nc_nv is not None:
        scale = (float(temperature_K) / 300.0) ** 1.5
        terms.append(-float(nc_nv[0]) * scale * math.exp(min(700.0, -(float(band_gap_eV) - ef) / kt)))
        terms.append(float(nc_nv[1]) * scale * math.exp(min(700.0, -ef / kt)))
    return math.fsum(terms)


def solve_charge_neutrality(
    defects: Sequence[ChargeStateDefect],
    *,
    band_gap_eV: float,
    temperature_K: float = 300.0,
    effective_dos_cm3: Tuple[float, float] | None = None,
    fixed_charge_cm3: float = 0.0,
    tolerance_eV: float = 1.0e-9,
) -> Dict[str, Any]:
    """
    Self-consistent Fermi level (eV above the VBM) and charge-state fractions of frozen defects.

    `effective_dos_cm3 = (N_c, N_v)` at 300 K (scaled as `T^{3/2}`) adds nondegenerate free carriers;
    `None` omits them (fine for deep levels in wide-gap hosts). `fixed_charge_cm3` is a net fixed
    background charge density (in units of `e`).

    Raises `ValueError` if no Fermi level can make the system neutral (possible only without free
    carriers, when every species is already at its extreme charge state).
    """
    if not defects:
        raise ValueError("At least one defect species is required.")
    defect_names = [str(d.name) for d in defects]
    if len(set(defect_names)) != len(defect_names):
        raise ValueError(
            f"Duplicate defect name(s) in solve_charge_neutrality: {defect_names!r}; "
            "each ChargeStateDefect must have a unique name."
        )
    if float(band_gap_eV) <= 0.0 or float(temperature_K) <= 0.0:
        raise ValueError("band_gap_eV and temperature_K must be > 0.")
    args = (list(defects), float(band_gap_eV), float(temperature_K), effective_dos_cm3, float(fixed_charge_cm3))

    lo, hi = -1.0, float(band_gap_eV) + 1.0
    q_lo, q_hi = _net_charge(lo, *args), _net_charge(hi, *args)
    expand = 0
    while (q_lo < 0.0 or q_hi > 0.0) and effective_dos_cm3 is not None and expand < 40:
        lo -= 1.0
        hi += 1.0
        q_lo, q_hi = _net_charge(lo, *args), _net_charge(hi, *args)
        expand += 1
    if q_lo < 0.0 or q_hi > 0.0:
        raise ValueError(
            "No Fermi level makes the system neutral: total charge stays "
            f"{'negative' if q_lo < 0 else 'positive'} (add the compensating species or free carriers)."
        )
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _net_charge(mid, *args) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < float(tolerance_eV):
            break
    ef = 0.5 * (lo + hi)
    rho, n, p = _total_charge_cm3(ef, *args)

    fractions: Dict[str, Dict[int, float]] = {}
    conc: Dict[str, Dict[int, float]] = {}
    mean_q: Dict[str, float] = {}
    for d in defects:
        fr = d.fractions(ef, temperature_K)
        fractions[d.name] = fr
        conc[d.name] = {q: float(d.concentration_cm3) * f for q, f in fr.items()}
        mean_q[d.name] = sum(q * f for q, f in fr.items())
    return {
        "fermi_level_eV": ef,
        "band_gap_eV": float(band_gap_eV),
        "temperature_K": float(temperature_K),
        "charge_fractions": fractions,
        "charge_concentrations_cm3": conc,
        "mean_charge": mean_q,
        "electrons_cm3": n,
        "holes_cm3": p,
        "net_charge_cm3": rho,
        "assumptions": [
            "frozen total defect concentrations; electrons in thermal equilibrium at temperature_K",
            "nondegenerate (Boltzmann) free carriers" if effective_dos_cm3 is not None else "free carriers omitted",
            "no illumination (photoionization / recharging not included)",
            "no defect-defect (Coulomb pair) binding energies in the charge-state free energies",
        ],
    }


# ----------------------------------------------------------------------------------------------
# Diamond: substitutional nitrogen and NV
# ----------------------------------------------------------------------------------------------

_DIAMOND_GAP_EV = 5.47

DIAMOND_DEFECT_LEVELS: Dict[str, Tuple[float, ParameterProvenance]] = {
    "band_gap_eV": (
        _DIAMOND_GAP_EV,
        ParameterProvenance(source="literature", convention="indirect band gap of diamond at 300 K", unit="eV"),
    ),
    "N_s(+/0)_above_vbm_eV": (
        _DIAMOND_GAP_EV - 1.7,
        ParameterProvenance(
            source="literature", convention="substitutional N donor level, E_c - 1.7 eV (thermal ionization)",
            reference="Farrer, Solid State Commun. 7, 685 (1969)", unit="eV",
            notes="optical ionization threshold is ~2.2 eV; 1.7 eV is the thermal level",
        ),
    ),
    "NV(0/-)_above_vbm_eV": (
        2.7,
        ParameterProvenance(
            source="literature", convention="NV acceptor level above the VBM",
            reference="Deak et al., Phys. Rev. B 81, 153203 (2010); Aslam et al., New J. Phys. 15, 013064 (2013)",
            unit="eV", notes="estimates range 2.6-2.9 eV",
        ),
    ),
    "NV(+/0)_above_vbm_eV": (
        1.1,
        ParameterProvenance(
            source="literature", convention="NV donor level above the VBM (hybrid-functional DFT)",
            reference="Deak et al., Phys. Rev. B 81, 153203 (2010)", unit="eV",
        ),
    ),
    "effective_dos_300K_cm3": (
        (5.0e19, 2.0e19),
        ParameterProvenance(
            source="estimate", convention="(N_c, N_v) of diamond at 300 K from density-of-states masses",
            unit="cm^-3", notes="order of magnitude only; free carriers are negligible for these deep levels",
        ),
    ),
}


def diamond_nitrogen_nv_defects(
    nitrogen_ppm: float,
    nv_ppm: float,
    *,
    extra_acceptors: Sequence[ChargeStateDefect] = (),
) -> List[ChargeStateDefect]:
    """
    Substitutional nitrogen (donor, `N_s^+ / N_s^0` = P1) and NV (`NV^+ / NV^0 / NV^-`) in diamond
    with literature levels (`DIAMOND_DEFECT_LEVELS`). Degeneracies: N_s^0 2 (S = 1/2), N_s^+ 1;
    NV^- 3 (^3A_2), NV^0 4 (^2E), NV^+ 1. Concentrations in ppm of carbon atoms.
    """
    lv = {k: v[0] for k, v in DIAMOND_DEFECT_LEVELS.items()}
    n_s = ChargeStateDefect.from_transition_levels(
        "N_s", ppm_to_cm3(nitrogen_ppm), {(1, 0): lv["N_s(+/0)_above_vbm_eV"]},
        degeneracy={0: 2.0, 1: 1.0}, provenance=DIAMOND_DEFECT_LEVELS["N_s(+/0)_above_vbm_eV"][1],
    )
    nv = ChargeStateDefect.from_transition_levels(
        "NV", ppm_to_cm3(nv_ppm), {(1, 0): lv["NV(+/0)_above_vbm_eV"], (0, -1): lv["NV(0/-)_above_vbm_eV"]},
        degeneracy={1: 1.0, 0: 4.0, -1: 3.0}, provenance=DIAMOND_DEFECT_LEVELS["NV(0/-)_above_vbm_eV"][1],
    )
    return [n_s, nv, *extra_acceptors]
