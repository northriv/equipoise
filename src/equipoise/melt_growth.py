# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
General CALPHAD solid-liquid / flux equilibrium, primary crystallization field,
crystallization-path window, peritectic liquidus scan, Scheil-Gulliver and evaporative
flux solidification, 1D Markov layer-stacking intergrowth, and Wulff / 2D step-nucleation
morphology engine in pure Python + NumPy (zero `scipy`, `pymatgen`, or `pycalphad` runtime
dependencies).

Capabilities:
  1. `CalphadLiquidModel` (`LiquidEndmemberSpec`, `RedlichKisterBinaryTerm`,
     `OpenReservoirSpec`): evaluates exact subregular Redlich-Kister liquid free energies
     and analytical Euler partial molar chemical potentials satisfying the Gibbs-Duhem
     identity and exact finite-difference derivatives to machine precision, coupled to
     stoichiometrically independent open gas/redox reservoirs (including composition-dependent
     Lux-Flood molten-salt basicity).
  2. `SolidPhaseSpec`, `SolidSolutionPhaseSpec`, `solve_phase_liquidus_temperature`,
     `solve_solid_solution_liquidus_and_solidus`, `compute_liquidus_and_primary_phase`,
     `compute_crystallization_path_window`, `map_primary_crystallization_field`, and
     `scan_peritectic_liquidus_by_control`: solves line-compound and continuous solid-solution
     liquidus temperatures, initial and crystallization-path single-phase cooling windows,
     pseudo-ternary primary phase fields, and gas-pressure-dependent liquidus boundaries.
  3. `SublatticePartitionSpec`, `solve_equilibrium_crystal_partitioning`,
     `solve_inverse_melt_feed_for_target_crystal`, `simulate_scheil_gulliver_crystallization`,
     and `simulate_flux_evaporation_and_cooling`: solves globally minimized melt-crystal
     partitioning (including strong-attraction and miscibility-gap regimes), inverts flux
     feed ratios for target solid-solution stoichiometries, integrates adaptive RK4
     Scheil-Gulliver composition drift (with optional solvent evaporation), and simulates
     self-consistent evaporative + polythermal flux crystallization.
  4. `LayerStackingMarkovModel`, `evaluate_stacking_intergrowth_markov`, and
     `evaluate_wulff_plate_and_2d_nucleation`: computes exact 1D transfer-matrix layer-stacking
     conditional probabilities, alternating-order fidelity, parasitic intergrowth fractions,
     exact Renewal-Reward fault-free domain lengths, Wulff crystal aspect ratios, and 2D
     terrace nucleation barriers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .phase_stability import KB_EV_PER_K


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


@dataclass(frozen=True)
class LiquidEndmemberSpec:
    """
    Pure liquid endmember anchored to its reference solid free energy at `melting_point_K`:

        G_liq^0(T) = G_solid_ref(T) + dH_fus * (1 - T / T_m)
                     + dCp * ((T - T_m) - T * ln(T / T_m)).
    """

    name: str
    composition: Dict[str, float]
    melting_point_K: float
    enthalpy_of_fusion_eV_per_fu: float
    reference_solid_energy_eV_per_fu: float = 0.0
    reference_solid_entropy_eV_per_fu_K: float = 0.0
    delta_cp_eV_per_fu_K: float = 0.0
    reference_solid_gibbs_fn: Optional[Callable[[float], float]] = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("LiquidEndmemberSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"LiquidEndmemberSpec {self.name!r} requires positive finite composition counts.")
        tm = _check_finite(self.melting_point_K, f"melting_point_K ({self.name})")
        if tm <= 0.0:
            raise ValueError(f"melting_point_K must be positive finite for {self.name!r}.")
        dh = _check_finite(self.enthalpy_of_fusion_eV_per_fu, f"enthalpy_of_fusion_eV_per_fu ({self.name})")
        if dh < 0.0:
            raise ValueError(f"enthalpy_of_fusion_eV_per_fu must be non-negative finite for {self.name!r}.")
        _check_finite(self.reference_solid_energy_eV_per_fu, f"reference_solid_energy_eV_per_fu ({self.name})")
        _check_finite(self.reference_solid_entropy_eV_per_fu_K, f"reference_solid_entropy_eV_per_fu_K ({self.name})")
        _check_finite(self.delta_cp_eV_per_fu_K, f"delta_cp_eV_per_fu_K ({self.name})")

    def reference_solid_gibbs_eV(self, temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        if self.reference_solid_gibbs_fn is not None:
            return _check_finite(self.reference_solid_gibbs_fn(t_k), f"reference_solid_gibbs_fn({self.name})")
        return float(self.reference_solid_energy_eV_per_fu) - t_k * float(self.reference_solid_entropy_eV_per_fu_K)

    def pure_liquid_gibbs_eV(self, temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        tm = float(self.melting_point_K)
        dh = float(self.enthalpy_of_fusion_eV_per_fu)
        dcp = float(self.delta_cp_eV_per_fu_K)
        g_ref = self.reference_solid_gibbs_eV(t_k)
        g_fus = dh * (1.0 - t_k / tm)
        g_cp = dcp * ((t_k - tm) - t_k * math.log(t_k / tm)) if abs(dcp) > 0.0 else 0.0
        return float(g_ref + g_fus + g_cp)


@dataclass(frozen=True)
class RedlichKisterBinaryTerm:
    """
    Subregular Redlich-Kister binary liquid interaction between `component_a` and `component_b`:

        g_ab^ex(X, T) = X_a * X_b * [(l0_eV + dl0_dT_eV_per_K * T) + l1_eV * (X_a - X_b)].
    """

    component_a: str
    component_b: str
    l0_eV: float
    l1_eV: float = 0.0
    dl0_dT_eV_per_K: float = 0.0

    def __post_init__(self) -> None:
        if self.component_a == self.component_b:
            raise ValueError(f"RedlichKisterBinaryTerm requires distinct components, got {self.component_a!r}.")
        _check_finite(self.l0_eV, "RedlichKisterBinaryTerm.l0_eV")
        _check_finite(self.l1_eV, "RedlichKisterBinaryTerm.l1_eV")
        _check_finite(self.dl0_dT_eV_per_K, "RedlichKisterBinaryTerm.dl0_dT_eV_per_K")


@dataclass(frozen=True)
class OpenReservoirSpec:
    """
    Open gas or chemical reservoir species with fixed, temperature-dependent, or
    melt-composition-and-temperature-dependent chemical potential `mu_res(X, T)`
    [eV / reservoir formula unit], e.g. `O` (`{"O": 1.0}`) or `CO2` (`{"C": 1.0, "O": 2.0}`).

    When `composition_chemical_potential_fn` is provided, it receives `(mole_fractions_dict, T_K)`
    so molten-salt Lux-Flood acid-base / internal redox basicity shifts can be represented in a
    single `CalphadLiquidModel`.
    """

    name: str
    composition: Dict[str, float]
    chemical_potential_eV: float = 0.0
    chemical_potential_fn: Optional[Callable[[float], float]] = None
    composition_chemical_potential_fn: Optional[Callable[[Mapping[str, float], float], float]] = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("OpenReservoirSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"OpenReservoirSpec {self.name!r} requires positive finite composition counts.")
        _check_finite(self.chemical_potential_eV, f"OpenReservoirSpec.chemical_potential_eV ({self.name})")

    def mu_eV(self, temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if self.chemical_potential_fn is not None:
            return _check_finite(self.chemical_potential_fn(t_k), f"chemical_potential_fn({self.name})")
        return float(self.chemical_potential_eV)

    def mu_at_composition_eV(self, mole_fractions: Mapping[str, float], temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if self.composition_chemical_potential_fn is not None:
            return _check_finite(
                self.composition_chemical_potential_fn(mole_fractions, t_k),
                f"composition_chemical_potential_fn({self.name})",
            )
        return self.mu_eV(t_k)


@dataclass(frozen=True)
class SolidPhaseSpec:
    """Competing fixed-stoichiometry crystalline solid phase for solid-liquid equilibrium."""

    name: str
    composition: Dict[str, float]
    energy_eV_per_fu: float = 0.0
    entropy_eV_per_fu_K: float = 0.0
    gibbs_fn: Optional[Callable[[float], float]] = None
    is_target: bool = False

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("SolidPhaseSpec.name must be non-empty.")
        if not self.composition or any(
            (not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.composition.values()
        ):
            raise ValueError(f"SolidPhaseSpec {self.name!r} requires positive finite composition counts.")
        _check_finite(self.energy_eV_per_fu, f"SolidPhaseSpec.energy_eV_per_fu ({self.name})")
        _check_finite(self.entropy_eV_per_fu_K, f"SolidPhaseSpec.entropy_eV_per_fu_K ({self.name})")

    @property
    def atoms_per_fu(self) -> float:
        return float(sum(float(v) for v in self.composition.values()))

    def gibbs_eV_per_fu(self, temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        if self.gibbs_fn is not None:
            return _check_finite(self.gibbs_fn(t_k), f"SolidPhaseSpec.gibbs_fn({self.name})")
        return float(self.energy_eV_per_fu) - t_k * float(self.entropy_eV_per_fu_K)


@dataclass(frozen=True)
class SublatticePartitionSpec:
    """
    Thermodynamic exchange model for a multi-species crystal site / sublattice of total
    stoichiometric capacity `site_multiplicity` per crystal formula unit:

        G_sub(y, T) = M * [sum_i y_i g_i^0 + k_B T sum_i y_i ln y_i + sum_{i<j} omega_{ij} y_i y_j],

    where each species `i` exchanges with `liquid_component_map[i]` in the melt (plus optional
    open-reservoir offset `reservoir_offset_fn(i, T)` for decarbonation / redox).
    """

    name: str
    site_multiplicity: float
    species: Tuple[str, ...]
    liquid_component_map: Dict[str, str]
    site_energies_eV: Dict[str, float]
    regular_interactions_eV: Dict[Tuple[str, str], float] = field(default_factory=dict)
    reservoir_offset_fn: Optional[Callable[[str, float], float]] = None

    def __post_init__(self) -> None:
        m_val = _check_finite(self.site_multiplicity, f"site_multiplicity ({self.name})")
        if m_val <= 0.0:
            raise ValueError("site_multiplicity must be positive finite.")
        if len(self.species) < 1 or len(set(self.species)) != len(self.species):
            raise ValueError(f"Invalid species tuple on sublattice {self.name!r}: {self.species!r}.")
        sp_set = set(self.species)
        for sp in self.species:
            if sp not in self.liquid_component_map:
                raise ValueError(f"Missing liquid_component_map entry for species {sp!r}.")
            if sp not in self.site_energies_eV:
                raise ValueError(f"Missing site_energies_eV entry for species {sp!r}.")
            _check_finite(self.site_energies_eV[sp], f"site_energies_eV[{sp!r}]")
        for pair, w_val in self.regular_interactions_eV.items():
            if len(pair) != 2 or pair[0] not in sp_set or pair[1] not in sp_set or pair[0] == pair[1]:
                raise ValueError(f"Invalid regular_interactions_eV key {pair!r} for species {self.species!r}.")
            _check_finite(w_val, f"regular_interactions_eV[{pair!r}]")

    def interaction_omega_eV(self, sp_a: str, sp_b: str) -> float:
        if sp_a == sp_b:
            return 0.0
        if (sp_a, sp_b) in self.regular_interactions_eV:
            return float(self.regular_interactions_eV[(sp_a, sp_b)])
        if (sp_b, sp_a) in self.regular_interactions_eV:
            return float(self.regular_interactions_eV[(sp_b, sp_a)])
        return 0.0

    def interaction_matrix(self) -> np.ndarray:
        n_s = len(self.species)
        om = np.zeros((n_s, n_s), dtype=np.float64)
        for i in range(n_s):
            for j in range(i + 1, n_s):
                w = self.interaction_omega_eV(self.species[i], self.species[j])
                om[i, j] = w
                om[j, i] = w
        return om

    def excess_chemical_potentials_eV(self, y_vec: np.ndarray) -> np.ndarray:
        om = self.interaction_matrix()
        om_y = om @ y_vec
        g_ex = 0.5 * float(np.dot(y_vec, om_y))
        return om_y - g_ex


@dataclass(frozen=True)
class SolidSolutionPhaseSpec:
    """
    Continuous solid-solution crystalline phase with a mixed `SublatticePartitionSpec`
    coupled directly to `CalphadLiquidModel` via exact common-tangent driving force:

        comp(y) = fixed_composition + sum_i (M * y_i) * element(i),
        G_ss(y, T) = G_base(T) + M * [sum_i y_i g_i^0 + k_B T sum_i y_i ln y_i + sum_{i<j} omega_{ij} y_i y_j].

    At any melt state `(X, T)`, minimizing `Delta G_precip(y, X, T)` over the simplex yields both
    the equilibrium crystallizing solidus composition `y*(X, T)` and the exact driving force
    `Delta G_precip*(X, T)` used for liquidus, primary-field, and evaporative-cooling calculations.
    """

    name: str
    sublattice: SublatticePartitionSpec
    fixed_composition: Dict[str, float] = field(default_factory=dict)
    species_element_map: Optional[Dict[str, str]] = None
    base_energy_eV_per_fu: float = 0.0
    excess_vibrational_entropy_eV_per_fu_K: float = 0.0
    base_gibbs_fn: Optional[Callable[[float], float]] = None
    is_target: bool = False

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("SolidSolutionPhaseSpec.name must be non-empty.")
        if any((not math.isfinite(float(v))) or float(v) <= 0.0 for v in self.fixed_composition.values()):
            raise ValueError(f"SolidSolutionPhaseSpec {self.name!r} fixed_composition counts must be positive finite.")
        _check_finite(self.base_energy_eV_per_fu, f"SolidSolutionPhaseSpec.base_energy_eV_per_fu ({self.name})")
        _check_finite(
            self.excess_vibrational_entropy_eV_per_fu_K,
            f"SolidSolutionPhaseSpec.excess_vibrational_entropy_eV_per_fu_K ({self.name})",
        )
        if self.species_element_map is not None:
            for sp in self.sublattice.species:
                if sp not in self.species_element_map:
                    raise ValueError(f"Missing species_element_map entry for {sp!r} in {self.name!r}.")

    def element_for_species(self, species_name: str) -> str:
        if self.species_element_map is not None:
            return str(self.species_element_map[species_name])
        return str(species_name)

    def endmember_composition(self, species_name: str) -> Dict[str, float]:
        comp = {str(k): float(v) for k, v in self.fixed_composition.items()}
        el = self.element_for_species(species_name)
        comp[el] = comp.get(el, 0.0) + float(self.sublattice.site_multiplicity)
        return comp

    def composition_for_site_fractions(self, site_fractions: Mapping[str, float]) -> Dict[str, float]:
        comp = {str(k): float(v) for k, v in self.fixed_composition.items()}
        m_mult = float(self.sublattice.site_multiplicity)
        for sp in self.sublattice.species:
            val = m_mult * float(site_fractions.get(sp, 0.0))
            if val > 0.0:
                el = self.element_for_species(sp)
                comp[el] = comp.get(el, 0.0) + val
        return comp

    def base_gibbs_eV_per_fu(self, temperature_K: float) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        if self.base_gibbs_fn is not None:
            return _check_finite(self.base_gibbs_fn(t_k), f"SolidSolutionPhaseSpec.base_gibbs_fn({self.name})")
        return float(self.base_energy_eV_per_fu) - t_k * float(self.excess_vibrational_entropy_eV_per_fu_K)


SolidLike = Union[SolidPhaseSpec, SolidSolutionPhaseSpec]


def _minimize_sublattice_free_energy(
    eff_drive: np.ndarray,
    omega_mat: np.ndarray,
    kbt: float,
    *,
    max_iter: int = 120,
    tol: float = 1.0e-12,
) -> Tuple[np.ndarray, float, float]:
    """
    Globally minimize the per-site regular-solution free energy on the probability simplex:

        f(y) = -sum_i y_i * eff_drive[i] + kbt * sum_i y_i ln y_i + 0.5 * y^T Omega y

    using multi-start regularized softmax-logit Newton steps with Armijo backtracking line search.
    Returns `(y_best, f_min, equilibrium_residual_eV)`.
    """
    n_s = int(eff_drive.size)
    if n_s == 1:
        y1 = np.array([1.0], dtype=np.float64)
        return y1, float(-eff_drive[0]), 0.0

    # Handle effectively forbidden species (eff_drive == -inf) by restricting to active support
    finite_mask = np.isfinite(eff_drive)
    if not np.any(finite_mask):
        return np.full(n_s, 1.0 / n_s, dtype=np.float64), math.inf, math.inf
    if not np.all(finite_mask):
        idx_act = np.where(finite_mask)[0]
        y_sub, f_sub, res_sub = _minimize_sublattice_free_energy(
            eff_drive[idx_act],
            omega_mat[np.ix_(idx_act, idx_act)],
            kbt,
            max_iter=max_iter,
            tol=tol,
        )
        y_full = np.zeros(n_s, dtype=np.float64)
        y_full[idx_act] = y_sub
        return y_full, f_sub, res_sub

    def _softmax_from_u(u: np.ndarray) -> np.ndarray:
        z = np.empty(n_s, dtype=np.float64)
        z[:-1] = np.clip(u, -350.0, 350.0)
        z[-1] = 0.0
        z -= float(np.max(z))
        e = np.exp(np.clip(z, -650.0, 0.0))
        return e / float(np.sum(e))

    def _free_energy(y: np.ndarray) -> float:
        y_safe = np.maximum(1.0e-300, y)
        return float(
            -np.dot(y, eff_drive)
            + kbt * np.dot(y, np.log(y_safe))
            + 0.5 * float(y @ (omega_mat @ y))
        )

    def _kkt_residual(y: np.ndarray) -> float:
        y_safe = np.maximum(1.0e-300, y)
        om_y = omega_mat @ y
        mu = -eff_drive + kbt * np.log(y_safe) + om_y
        lam = float(np.dot(y, mu))
        interior = y > 1.0e-290
        if int(np.sum(interior)) <= 1:
            # Check boundary optimality: mu_i >= lam for inactive species
            viol = np.maximum(0.0, lam - mu[~interior]) if np.any(~interior) else np.zeros(1)
            return float(np.max(viol))
        span = float(np.max(mu[interior]) - np.min(mu[interior]))
        if np.any(~interior):
            b_viol = float(np.max(np.maximum(0.0, lam - mu[~interior])))
            return max(span, b_viol)
        return span

    def _run_newton_from_y0(y_init: np.ndarray) -> Tuple[np.ndarray, float, float]:
        y_c = np.maximum(1.0e-15, y_init)
        y_c /= float(np.sum(y_c))
        u = np.log(y_c[:-1]) - math.log(float(y_c[-1]))
        y = _softmax_from_u(u)
        f_cur = _free_energy(y)
        coarse_tol = max(float(tol), 1.0e-4 * kbt)

        for _ in range(max_iter):
            y_safe = np.maximum(1.0e-300, y)
            om_y = omega_mat @ y
            g = -eff_drive + kbt * (np.log(y_safe) + 1.0) + om_y
            g_bar = float(np.dot(y, g))
            grad_u = y[:-1] * (g[:-1] - g_bar)
            res_kkt = _kkt_residual(y)
            if res_kkt <= coarse_tol:
                break

            # Exact Jacobian J_{ia} = dy_i / du_a = y_i * (delta_{ia} - y_a), M_{ij} = kbt/y_i delta_{ij} + omega_{ij}
            # Note: (J^T M J)_{ab} = kbt * (y_a delta_{ab} - y_a y_b) + (J^T Omega J)_{ab}
            j_mat = -np.outer(y, y[:-1])
            for a in range(n_s - 1):
                j_mat[a, a] += y[a]
            h_ent = kbt * (np.diag(y[:-1]) - np.outer(y[:-1], y[:-1]))
            h_int = j_mat.T @ omega_mat @ j_mat
            # Exact second-derivative curvature from y_a*(g_a - g_bar)
            h_curv = np.diag(grad_u) - (np.outer(grad_u, y[:-1]) + np.outer(y[:-1], grad_u))
            h_mat = 0.5 * ((h_ent + h_int + h_curv) + (h_ent + h_int + h_curv).T)

            evals, evecs = np.linalg.eigh(h_mat)
            scale = max(1.0, float(np.max(np.abs(evals))))
            min_ev = float(evals[0])
            if min_ev <= 1.0e-10 * scale:
                evals_reg = np.maximum(evals, max(1.0e-9 * scale, 1.0e-12) + max(0.0, -min_ev) * 0.1)
                step = -(evecs @ ((evecs.T @ grad_u) / evals_reg))
            else:
                step = -(evecs @ ((evecs.T @ grad_u) / evals))

            # Cap extreme logit step to preserve numerical stability
            max_step = float(np.max(np.abs(step)))
            if max_step > 25.0:
                step = step * (25.0 / max_step)

            slope = float(np.dot(grad_u, step))
            if slope >= 0.0:
                step = -grad_u
                slope = float(np.dot(grad_u, step))

            # Armijo backtracking line search guaranteeing strict descent
            alpha = 1.0
            accepted = False
            for _ls in range(40):
                u_try = np.clip(u + alpha * step, -350.0, 350.0)
                y_try = _softmax_from_u(u_try)
                f_try = _free_energy(y_try)
                if f_try <= f_cur + 1.0e-4 * alpha * slope or (f_try < f_cur and alpha < 1.0e-6):
                    u, y, f_cur = u_try, y_try, f_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        # Polish in ln(y): every row of the KKT system is O(kT), however dilute the species is
        yp = np.maximum(y, 1.0e-300)
        lam = float(np.dot(yp, -eff_drive + kbt * np.log(yp) + omega_mat @ yp))
        for _ in range(200):
            target_ln = (eff_drive + lam - (omega_mat @ yp)) / kbt
            act = np.where(target_ln > -680.0)[0]
            if act.size == 0:
                break
            n_a = int(act.size)
            yp_a = np.maximum(yp[act], 1.0e-300)
            om_a = omega_mat[np.ix_(act, act)]
            r = -eff_drive[act] + kbt * np.log(yp_a) + (omega_mat[act, :] @ yp) - lam
            k_mat = np.zeros((n_a + 1, n_a + 1), dtype=np.float64)
            k_mat[:n_a, :n_a] = kbt * np.eye(n_a) + om_a * yp_a[None, :]
            k_mat[:n_a, n_a] = -1.0
            k_mat[n_a, :n_a] = yp_a
            rhs = np.append(-r, 1.0 - float(np.sum(yp_a)))
            try:
                dz = np.linalg.solve(k_mat, rhs)
            except np.linalg.LinAlgError:
                break
            max_dz = float(np.max(np.abs(dz[:n_a])))
            fac = min(1.0, 25.0 / max(1.0e-300, max_dz))
            yp_next = np.zeros(n_s, dtype=np.float64)
            yp_next[act] = np.maximum(yp_a * np.exp(np.clip(fac * dz[:n_a], -650.0, 650.0)), 1.0e-300)
            yp = yp_next
            lam += fac * float(dz[n_a])
            if fac == 1.0 and max_dz < 1.0e-13:
                break
        yp_sum = float(np.sum(yp))
        if yp_sum > 0.0 and math.isfinite(yp_sum):
            yp /= yp_sum
            # Cleanly zero out species below exp(-680) (~1e-295) so KKT residual treats them as boundary y=0
            target_ln_f = (eff_drive + lam - (omega_mat @ yp)) / kbt
            yp[target_ln_f <= -680.0] = 0.0
            s_fin = float(np.sum(yp))
            if s_fin > 0.0:
                yp /= s_fin
            res = _kkt_residual(yp)
            f_new = _free_energy(yp)
            if math.isfinite(res) and res <= _kkt_residual(y) + 1.0e-14 and f_new <= f_cur + 1.0e-9:
                return yp, f_new, res
        return y, f_cur, _kkt_residual(y)

    # Seed 0: Boltzmann initial guess
    shift0 = float(np.max(eff_drive))
    y_boltz = np.exp(np.clip((eff_drive - shift0) / kbt, -500.0, 0.0))
    y_boltz /= float(np.sum(y_boltz))
    seeds: List[np.ndarray] = [y_boltz]

    # Multi-start when non-ideal interactions are appreciable (catches miscibility gaps & deep wells)
    max_om = float(np.max(np.abs(omega_mat))) if omega_mat.size else 0.0
    if max_om > 1.0 * kbt:
        seeds.append(np.full(n_s, 1.0 / n_s, dtype=np.float64))
        for k in range(n_s):
            yk = np.full(n_s, 0.08 / max(1, n_s - 1), dtype=np.float64)
            yk[k] = 0.92
            seeds.append(yk)
        if n_s >= 3:
            for a in range(n_s):
                for b in range(a + 1, n_s):
                    yab = np.full(n_s, 0.04 / max(1, n_s - 2), dtype=np.float64)
                    yab[a] = 0.48
                    yab[b] = 0.48
                    seeds.append(yab)

    best_y, best_f, best_res = _run_newton_from_y0(seeds[0])
    for sd in seeds[1:]:
        yc, fc, rc = _run_newton_from_y0(sd)
        if fc < best_f - 1.0e-13 or (abs(fc - best_f) <= 1.0e-13 and rc < best_res):
            best_y, best_f, best_res = yc, fc, rc

    return best_y, float(best_f), float(best_res)


class CalphadLiquidModel:
    """
    Multi-component subregular Redlich-Kister liquid solution model with exact Euler partial
    molar chemical potentials and automated element-balanced reaction projection onto
    stoichiometrically independent liquid endmembers + open gas reservoirs.
    """

    def __init__(
        self,
        endmembers: Sequence[LiquidEndmemberSpec],
        binary_terms: Sequence[RedlichKisterBinaryTerm] = (),
        open_reservoirs: Sequence[OpenReservoirSpec] = (),
    ) -> None:
        if not endmembers:
            raise ValueError("CalphadLiquidModel requires at least one LiquidEndmemberSpec.")
        names = [e.name for e in endmembers]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate liquid endmember names: {names!r}.")
        res_names = [r.name for r in open_reservoirs]
        if len(set(res_names)) != len(res_names):
            raise ValueError(f"Duplicate open reservoir names: {res_names!r}.")

        self.endmembers: Tuple[LiquidEndmemberSpec, ...] = tuple(endmembers)
        self.component_names: Tuple[str, ...] = tuple(names)
        self._comp_idx: Dict[str, int] = {nm: i for i, nm in enumerate(self.component_names)}
        self.open_reservoirs: Tuple[OpenReservoirSpec, ...] = tuple(open_reservoirs)

        for term in binary_terms:
            if term.component_a not in self._comp_idx or term.component_b not in self._comp_idx:
                raise ValueError(
                    f"RedlichKisterBinaryTerm ({term.component_a!r}, {term.component_b!r}) references "
                    f"unknown liquid component; available: {self.component_names}."
                )
        self.binary_terms: Tuple[RedlichKisterBinaryTerm, ...] = tuple(binary_terms)

        all_els = sorted(
            {el for e in self.endmembers for el in e.composition}
            | {el for r in self.open_reservoirs for el in r.composition}
        )
        self.elements: Tuple[str, ...] = tuple(all_els)
        self._el_idx: Dict[str, int] = {el: i for i, el in enumerate(self.elements)}

        n_el = len(self.elements)
        n_m = len(self.endmembers)
        n_r = len(self.open_reservoirs)
        basis = np.zeros((n_el, n_m + n_r), dtype=np.float64)
        for j, em in enumerate(self.endmembers):
            for el, cnt in em.composition.items():
                basis[self._el_idx[el], j] = float(cnt)
        for k, rv in enumerate(self.open_reservoirs):
            for el, cnt in rv.composition.items():
                basis[self._el_idx[el], n_m + k] = float(cnt)
        self._basis_matrix = basis
        self._stoich_cache: Dict[Tuple[Tuple[str, float], ...], Tuple[np.ndarray, np.ndarray]] = {}

    def normalize_fractions(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        *,
        min_clip: float = 1.0e-15,
    ) -> np.ndarray:
        n_m = len(self.endmembers)
        if isinstance(mole_fractions, Mapping):
            unknown = sorted(set(mole_fractions.keys()) - set(self._comp_idx.keys()))
            if unknown:
                raise ValueError(
                    f"Unknown liquid component keys {unknown}; valid components are {self.component_names}."
                )
            x = np.array([float(mole_fractions.get(nm, 0.0)) for nm in self.component_names], dtype=np.float64)
        else:
            x = np.asarray(mole_fractions, dtype=np.float64).reshape(-1)
            if x.size != n_m:
                raise ValueError(f"Expected {n_m} liquid mole fractions, got {x.size}.")
        if np.any(~np.isfinite(x)) or np.any(x < -1.0e-12):
            raise ValueError(f"Liquid mole fractions must be non-negative finite, got {x.tolist()}.")
        x = np.maximum(0.0, x)
        s = float(np.sum(x))
        if s <= 0.0:
            raise ValueError("Sum of liquid mole fractions must be strictly positive.")
        x = x / s
        if min_clip > 0.0:
            x = np.maximum(float(min_clip), x)
            x = x / float(np.sum(x))
        return x

    def excess_gibbs_and_potentials_eV(
        self,
        x_vec: np.ndarray,
        temperature_K: float,
    ) -> Tuple[float, np.ndarray]:
        """
        Evaluate molar excess Gibbs free energy `G^ex(X, T)` and exact partial molar excess
        chemical potentials `mu_m^ex(X, T) = d(N * G^ex)/dN_m` satisfying Gibbs-Duhem identically.
        """
        n_m = len(self.endmembers)
        t_k = _check_finite(temperature_K, "temperature_K")
        g_ex = 0.0
        dg_dx = np.zeros(n_m, dtype=np.float64)
        for term in self.binary_terms:
            ia = self._comp_idx[term.component_a]
            ib = self._comp_idx[term.component_b]
            xa = float(x_vec[ia])
            xb = float(x_vec[ib])
            l0 = float(term.l0_eV) + float(term.dl0_dT_eV_per_K) * t_k
            l1 = float(term.l1_eV)
            g_ex += xa * xb * (l0 + l1 * (xa - xb))
            dg_dx[ia] += xb * l0 + xb * l1 * (2.0 * xa - xb)
            dg_dx[ib] += xa * l0 + xa * l1 * (xa - 2.0 * xb)
        x_dot_dg = float(np.dot(x_vec, dg_dx))
        mu_ex = g_ex + dg_dx - x_dot_dg
        return float(g_ex), mu_ex

    def gibbs_eV_per_mol(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
    ) -> float:
        t_k = _check_finite(temperature_K, "temperature_K")
        x = self.normalize_fractions(mole_fractions, min_clip=0.0)
        g0 = np.array([em.pure_liquid_gibbs_eV(t_k) for em in self.endmembers], dtype=np.float64)
        kbt = KB_EV_PER_K * t_k
        s_id = 0.0
        for xi in x:
            if xi > 0.0:
                s_id += float(xi) * math.log(float(xi))
        g_ex, _ = self.excess_gibbs_and_potentials_eV(x, t_k)
        return float(np.dot(x, g0) + kbt * s_id + g_ex)

    def chemical_potentials_eV(
        self,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
        *,
        min_clip: float = 1.0e-15,
    ) -> Dict[str, float]:
        t_k = _check_finite(temperature_K, "temperature_K")
        x = self.normalize_fractions(mole_fractions, min_clip=min_clip)
        g0 = np.array([em.pure_liquid_gibbs_eV(t_k) for em in self.endmembers], dtype=np.float64)
        kbt = KB_EV_PER_K * t_k
        _, mu_ex = self.excess_gibbs_and_potentials_eV(x, t_k)
        mu = g0 + kbt * np.log(x) + mu_ex
        return {nm: float(mu[i]) for i, nm in enumerate(self.component_names)}

    def project_phase_stoichiometry(
        self,
        composition: Mapping[str, float],
        *,
        tol: float = 1.0e-8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve exact stoichiometric coefficients `(nu_liquid, eta_open)` such that:
            sum_m nu_m * comp(endmember_m) + sum_r eta_r * comp(open_r) == composition.
        """
        key = tuple(sorted((str(k), round(float(v), 12)) for k, v in composition.items() if float(v) != 0.0))
        cached = self._stoich_cache.get(key)
        if cached is not None:
            return cached

        unknown_els = sorted(set(composition.keys()) - set(self._el_idx.keys()))
        if unknown_els:
            raise ValueError(
                f"Solid composition {dict(composition)} contains elements {unknown_els} absent from "
                f"liquid endmembers and open reservoirs ({self.elements})."
            )
        target = np.zeros(len(self.elements), dtype=np.float64)
        for el, cnt in composition.items():
            target[self._el_idx[el]] = float(cnt)

        coeff, _, rank, _svals = np.linalg.lstsq(self._basis_matrix, target, rcond=1.0e-12)
        res = float(np.max(np.abs(self._basis_matrix @ coeff - target)))
        if res > float(tol):
            raise ValueError(
                f"Cannot balance solid composition {dict(composition)} from liquid components "
                f"{self.component_names} + open reservoirs {[r.name for r in self.open_reservoirs]} "
                f"(residual={res:.3e})."
            )
        if rank < self._basis_matrix.shape[1]:
            _u, s_full, _vt = np.linalg.svd(self._basis_matrix, full_matrices=True)
            s_max = float(s_full[0]) if s_full.size else 1.0
            r_svd = int(np.sum(s_full > 1.0e-11 * max(1.0, s_max)))
            if r_svd < self._basis_matrix.shape[1]:
                raise ValueError(
                    "Liquid endmembers + open reservoirs are stoichiometrically redundant "
                    f"(rank={r_svd} < columns={self._basis_matrix.shape[1]}); use a linearly "
                    "independent liquid endmember basis (one oxidation-state endmember per cation "
                    "when coupled to an open redox reservoir)."
                )

        n_m = len(self.endmembers)
        nu_liq = coeff[:n_m].copy()
        eta_open = coeff[n_m:].copy()
        self._stoich_cache[key] = (nu_liq, eta_open)
        return nu_liq, eta_open

    def _evaluate_open_potentials(
        self,
        x_map: Mapping[str, float],
        temperature_K: float,
        open_potential_overrides_eV: Optional[Mapping[str, float]] = None,
    ) -> np.ndarray:
        if open_potential_overrides_eV is not None:
            known_res = {r.name for r in self.open_reservoirs}
            unknown_res = sorted(set(open_potential_overrides_eV.keys()) - known_res)
            if unknown_res:
                raise ValueError(
                    f"Unknown open reservoir override key(s) {unknown_res}; "
                    f"valid reservoirs are {sorted(known_res)}."
                )
        vals = []
        for r in self.open_reservoirs:
            if open_potential_overrides_eV is not None and r.name in open_potential_overrides_eV:
                vals.append(_check_finite(open_potential_overrides_eV[r.name], f"open_potential_override[{r.name}]"))
            else:
                vals.append(r.mu_at_composition_eV(x_map, temperature_K))
        return np.array(vals, dtype=np.float64)

    def solid_solution_driving_force_and_composition(
        self,
        solid_solution: SolidSolutionPhaseSpec,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
        *,
        open_potential_overrides_eV: Optional[Mapping[str, float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Evaluate the exact common-tangent precipitation driving force `Delta G_precip*(X, T)`
        [eV / f.u.] and equilibrium sublattice site fractions `y*(X, T)` for a continuous
        `SolidSolutionPhaseSpec`.
        """
        t_k = _check_finite(temperature_K, "temperature_K")
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
        x_raw = self.normalize_fractions(mole_fractions, min_clip=0.0)
        x_map = {nm: float(x_raw[i]) for i, nm in enumerate(self.component_names)}
        mu_map = self.chemical_potentials_eV(x_raw, t_k, min_clip=1.0e-15)
        mu_vec = np.array([mu_map[nm] for nm in self.component_names], dtype=np.float64)
        mu_open = self._evaluate_open_potentials(x_map, t_k, open_potential_overrides_eV)

        sub = solid_solution.sublattice
        m_mult = float(sub.site_multiplicity)
        n_s = len(sub.species)
        eff_drive = np.full(n_s, -math.inf, dtype=np.float64)

        for idx, sp in enumerate(sub.species):
            end_comp = solid_solution.endmember_composition(sp)
            nu_liq, eta_open = self.project_phase_stoichiometry(end_comp)
            if any(nu_liq[m_i] > 1.0e-12 and x_raw[m_i] <= 1.0e-15 for m_i in range(len(self.endmembers))):
                continue
            mu_proj = float(np.dot(nu_liq, mu_vec)) + (float(np.dot(eta_open, mu_open)) if eta_open.size else 0.0)
            res_off = (
                _check_finite(sub.reservoir_offset_fn(sp, t_k), f"reservoir_offset_fn({sp})")
                if sub.reservoir_offset_fn is not None
                else 0.0
            )
            eff_drive[idx] = (mu_proj / m_mult) + res_off - float(sub.site_energies_eV[sp])

        if not np.any(np.isfinite(eff_drive)):
            return math.inf, {sp: 0.0 for sp in sub.species}

        kbt = KB_EV_PER_K * t_k
        y_opt, f_min, _res = _minimize_sublattice_free_energy(eff_drive, sub.interaction_matrix(), kbt)
        dg = solid_solution.base_gibbs_eV_per_fu(t_k) + m_mult * f_min
        return float(dg), {sp: float(y_opt[i]) for i, sp in enumerate(sub.species)}

    def precipitation_driving_force_eV_per_fu(
        self,
        solid: SolidLike,
        mole_fractions: Mapping[str, float] | Sequence[float],
        temperature_K: float,
        *,
        open_potential_overrides_eV: Optional[Mapping[str, float]] = None,
    ) -> float:
        """
        Evaluate `Delta G_precip(solid) = G_solid(T) - sum_m nu_m mu_m^liq(X, T) - sum_r eta_r mu_r^open(X, T)`.
        Negative `Delta G_precip` means the solid is supersaturated and precipitates from the melt.
        Supports both fixed-stoichiometry `SolidPhaseSpec` and continuous `SolidSolutionPhaseSpec`.
        """
        if isinstance(solid, SolidSolutionPhaseSpec):
            dg, _ = self.solid_solution_driving_force_and_composition(
                solid,
                mole_fractions,
                temperature_K,
                open_potential_overrides_eV=open_potential_overrides_eV,
            )
            return dg

        t_k = _check_finite(temperature_K, "temperature_K")
        nu_liq, eta_open = self.project_phase_stoichiometry(solid.composition)
        x_raw = self.normalize_fractions(mole_fractions, min_clip=0.0)
        for m_idx, nu_m in enumerate(nu_liq):
            if nu_m > 1.0e-12 and x_raw[m_idx] <= 1.0e-15:
                return math.inf

        x_map = {nm: float(x_raw[i]) for i, nm in enumerate(self.component_names)}
        mu_map = self.chemical_potentials_eV(x_raw, t_k, min_clip=1.0e-15)
        mu_vec = np.array([mu_map[nm] for nm in self.component_names], dtype=np.float64)
        mu_open = self._evaluate_open_potentials(x_map, t_k, open_potential_overrides_eV)
        g_sol = solid.gibbs_eV_per_fu(t_k)
        dg = g_sol - float(np.dot(nu_liq, mu_vec)) - (float(np.dot(eta_open, mu_open)) if eta_open.size else 0.0)
        return float(dg)


@dataclass(frozen=True)
class LiquidusPointResult:
    """
    Liquidus and primary crystallization phase result for one fixed melt composition `X_0`.

    Note: `primary_window_K` is the fixed-composition liquidus temperature separation
    `T_liq(primary, X_0) - T_liq(secondary, X_0)` at the starting melt composition `X_0`.
    For the true cooling temperature window along the evolving melt trajectory until secondary
    co-precipitation, use `compute_crystallization_path_window`.
    """

    liquid_mole_fractions: Dict[str, float]
    primary_phase: Optional[str]
    liquidus_temperature_K: Optional[float]
    secondary_phase: Optional[str]
    secondary_temperature_K: Optional[float]
    primary_window_K: float
    phase_liquidus_temperatures_K: Dict[str, Optional[float]]
    co_saturated_phases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SolidSolutionLiquidusResult:
    """Equilibrium liquidus temperature and crystallizing solidus composition of a solid solution."""

    phase_name: str
    liquid_mole_fractions: Dict[str, float]
    liquidus_temperature_K: Optional[float]
    equilibrium_site_fractions: Optional[Dict[str, float]]


@dataclass(frozen=True)
class CrystallizationPathWindowResult:
    """
    Single-phase cooling crystallization window along the actual evolving melt path `X(xi)`
    as the primary phase precipitates from `initial_mole_fractions` until a secondary competitor
    reaches saturation (`Delta G_precip <= 0`).
    """

    primary_phase: Optional[str]
    onset_liquidus_temperature_K: Optional[float]
    coprecipitation_temperature_K: Optional[float]
    path_primary_window_K: float
    coprecipitating_phase: Optional[str]
    crystallized_liquid_fraction_before_coprecipitation: float
    terminal_melt_fractions: Dict[str, float]
    termination_reason: str = "coprecipitation"
    warnings: Tuple[str, ...] = ()


def solve_phase_liquidus_temperature(
    liquid_model: CalphadLiquidModel,
    solid: SolidLike,
    mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    auto_expand_t_max: bool = True,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> Optional[float]:
    """
    Find the highest cooling liquidus temperature `T_liq` in `[t_min_K, t_max_K]` (expanded upward
    if `auto_expand_t_max=True`) where `Delta G_precip(solid)` transitions from undersaturated
    (`> 0`) at higher `T` to supersaturated (`<= 0`) at lower `T`.

    Returns `None` if no cooling saturation root exists (including retrograde endothermic reactions
    that remain supersaturated at arbitrarily high `T` without an undersaturated liquid above).
    """
    t_lo = _check_finite(t_min_K, "t_min_K")
    t_hi = _check_finite(t_max_K, "t_max_K")
    if t_hi <= t_lo or t_lo <= 0.0:
        raise ValueError(f"Invalid temperature bracket [{t_lo}, {t_hi}] K.")

    def _f(tk: float) -> float:
        ov = open_potential_fn(tk) if open_potential_fn is not None else None
        return liquid_model.precipitation_driving_force_eV_per_fu(
            solid, mole_fractions, tk, open_potential_overrides_eV=ov
        )

    f_hi = _f(t_hi)
    if not math.isfinite(f_hi):
        return None
    if f_hi <= 0.0 and auto_expand_t_max:
        t_orig = t_hi
        f_orig = f_hi
        for _ in range(8):
            cand_hi = t_hi * 1.5
            f_cand = _f(cand_hi)
            if not math.isfinite(f_cand):
                break
            t_hi = cand_hi
            f_hi = f_cand
            if f_hi > 0.0:
                break
        if f_hi <= 0.0:
            # Expansion did not reach an undersaturated liquid; still scan [t_max_K, t_min_K] for an interior cooling root
            t_hi = t_orig
            f_hi = f_orig

    grid = np.linspace(t_hi, t_lo, max(8, int(n_scan)))
    f_prev = f_hi
    for k in range(1, grid.size):
        tk = float(grid[k])
        fk = _f(tk)
        if not math.isfinite(fk):
            return None
        if fk <= 0.0 < f_prev:
            a_t, b_t = tk, float(grid[k - 1])  # f(a_t) <= 0 < f(b_t)
            for _ in range(52):
                mid = 0.5 * (a_t + b_t)
                fm = _f(mid)
                if abs(fm) <= 1.0e-12 or (b_t - a_t) <= 1.0e-10 * max(1.0, mid):
                    return float(mid)
                if fm <= 0.0:
                    a_t = mid
                else:
                    b_t = mid
            return float(0.5 * (a_t + b_t))
        f_prev = fk
    return None


def solve_solid_solution_liquidus_and_solidus(
    liquid_model: CalphadLiquidModel,
    solid_solution: SolidSolutionPhaseSpec,
    mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    auto_expand_t_max: bool = True,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> SolidSolutionLiquidusResult:
    """
    Solve the equilibrium liquidus temperature `T_liq` and coexisting equilibrium solidus
    site fractions `y*(X, T_liq)` of a `SolidSolutionPhaseSpec`.
    """
    x_norm = liquid_model.normalize_fractions(mole_fractions, min_clip=0.0)
    x_dict = {nm: float(x_norm[i]) for i, nm in enumerate(liquid_model.component_names)}
    t_liq = solve_phase_liquidus_temperature(
        liquid_model,
        solid_solution,
        x_norm,
        t_min_K=t_min_K,
        t_max_K=t_max_K,
        n_scan=n_scan,
        auto_expand_t_max=auto_expand_t_max,
        open_potential_fn=open_potential_fn,
    )
    if t_liq is None:
        return SolidSolutionLiquidusResult(
            phase_name=solid_solution.name,
            liquid_mole_fractions=x_dict,
            liquidus_temperature_K=None,
            equilibrium_site_fractions=None,
        )
    ov = open_potential_fn(t_liq) if open_potential_fn is not None else None
    _dg, y_eq = liquid_model.solid_solution_driving_force_and_composition(
        solid_solution,
        x_norm,
        t_liq,
        open_potential_overrides_eV=ov,
    )
    return SolidSolutionLiquidusResult(
        phase_name=solid_solution.name,
        liquid_mole_fractions=x_dict,
        liquidus_temperature_K=float(t_liq),
        equilibrium_site_fractions=y_eq,
    )


def compute_liquidus_and_primary_phase(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidLike],
    mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> LiquidusPointResult:
    """
    Evaluate liquidus temperatures across all competing `solids` for a given melt composition,
    identifying the primary crystallizing phase, secondary competitor, and fixed-composition
    initial liquidus separation `primary_window_K = T_liq(primary, X_0) - T_liq(secondary, X_0)`.
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    x_norm = liquid_model.normalize_fractions(mole_fractions, min_clip=0.0)
    x_dict = {nm: float(x_norm[i]) for i, nm in enumerate(liquid_model.component_names)}

    t_map: Dict[str, Optional[float]] = {}
    valid: List[Tuple[float, str]] = []
    for sol in solids:
        tl = solve_phase_liquidus_temperature(
            liquid_model,
            sol,
            x_norm,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=open_potential_fn,
        )
        t_map[sol.name] = tl
        if tl is not None:
            valid.append((tl, sol.name))

    valid.sort(key=lambda item: (-item[0], item[1]))
    if not valid:
        ov_top = open_potential_fn(float(t_max_K)) if open_potential_fn is not None else None
        worst_dg = -1.0e-6
        worst_nm: Optional[str] = None
        for sol in solids:
            dg_top = liquid_model.precipitation_driving_force_eV_per_fu(
                sol, x_norm, float(t_max_K), open_potential_overrides_eV=ov_top
            )
            if math.isfinite(dg_top) and dg_top < worst_dg:
                worst_dg = dg_top
                worst_nm = sol.name
        return LiquidusPointResult(
            liquid_mole_fractions=x_dict,
            primary_phase=worst_nm,
            liquidus_temperature_K=None,
            secondary_phase=None,
            secondary_temperature_K=None,
            primary_window_K=0.0,
            phase_liquidus_temperatures_K=t_map,
            co_saturated_phases=(),
        )

    t_prim, nm_prim = valid[0]
    # Audit ALL candidate solids at t_prim: if any phase (e.g. retrograde/decarbonation oxide) is
    # already supersaturated at t_prim, no homogeneous single-phase liquid exists at t_prim.
    ov_prim = open_potential_fn(float(t_prim)) if open_potential_fn is not None else None
    block_dg = -1.0e-6
    block_nm: Optional[str] = None
    for sol in solids:
        if sol.name == nm_prim:
            continue
        dg_c = liquid_model.precipitation_driving_force_eV_per_fu(
            sol, x_norm, float(t_prim), open_potential_overrides_eV=ov_prim
        )
        if math.isfinite(dg_c) and dg_c < block_dg:
            block_dg = dg_c
            block_nm = sol.name
    if block_nm is not None:
        return LiquidusPointResult(
            liquid_mole_fractions=x_dict,
            primary_phase=block_nm,
            liquidus_temperature_K=None,
            secondary_phase=nm_prim,
            secondary_temperature_K=float(t_prim),
            primary_window_K=0.0,
            phase_liquidus_temperatures_K=t_map,
            co_saturated_phases=(),
        )

    tie_tol_K = 1.0e-5 * max(1.0, abs(float(t_prim)))
    co_sat = tuple(nm for tl, nm in valid if abs(float(tl) - float(t_prim)) <= tie_tol_K)
    if len(co_sat) >= 2:
        t_sec, nm_sec = valid[1]
        win = 0.0
    elif len(valid) >= 2:
        t_sec, nm_sec = valid[1]
        win = float(t_prim - t_sec)
    else:
        t_sec, nm_sec = None, None
        win = float(t_prim - float(t_min_K))

    return LiquidusPointResult(
        liquid_mole_fractions=x_dict,
        primary_phase=nm_prim,
        liquidus_temperature_K=float(t_prim),
        secondary_phase=nm_sec,
        secondary_temperature_K=(float(t_sec) if t_sec is not None else None),
        primary_window_K=win,
        phase_liquidus_temperatures_K=t_map,
        co_saturated_phases=co_sat,
    )


def compute_crystallization_path_window(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidLike],
    initial_mole_fractions: Mapping[str, float] | Sequence[float],
    *,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    max_crystallized_fraction: Optional[float] = None,
    n_path_steps: int = 64,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> CrystallizationPathWindowResult:
    """
    Follow the actual liquid composition evolution as the primary phase crystallizes from
    `initial_mole_fractions` until a secondary competing solid reaches saturation
    (`Delta G_precip <= 0` at the evolving primary liquidus temperature), returning the true
    single-phase crystallization cooling window `T_onset - T_coprecip` and limiting phase.

    When `max_crystallized_fraction` is `None` (default), crystallization proceeds until
    eutectic/coprecipitation, `t_min_K`, or stoichiometric exhaustion. When an explicit
    `max_crystallized_fraction` stops the path before a competitor saturates,
    `coprecipitation_temperature_K` is returned as `None` with `termination_reason`
    set to `"max_crystallized_fraction_reached"`.
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    if max_crystallized_fraction is not None:
        mcf_val = float(max_crystallized_fraction)
        if not math.isfinite(mcf_val) or mcf_val <= 0.0 or mcf_val > 1.0:
            raise ValueError(f"max_crystallized_fraction must be in (0, 1], got {max_crystallized_fraction!r}.")
    else:
        mcf_val = None
    x0 = liquid_model.normalize_fractions(initial_mole_fractions, min_clip=0.0)
    x0_dict = {nm: float(x0[i]) for i, nm in enumerate(liquid_model.component_names)}

    pt0 = compute_liquidus_and_primary_phase(
        liquid_model,
        solids,
        x0,
        t_min_K=t_min_K,
        t_max_K=t_max_K,
        n_scan=n_scan,
        open_potential_fn=open_potential_fn,
    )
    if pt0.primary_phase is None or pt0.liquidus_temperature_K is None:
        return CrystallizationPathWindowResult(
            primary_phase=None,
            onset_liquidus_temperature_K=None,
            coprecipitation_temperature_K=None,
            path_primary_window_K=0.0,
            coprecipitating_phase=None,
            crystallized_liquid_fraction_before_coprecipitation=0.0,
            terminal_melt_fractions=x0_dict,
        )

    sol_by_name = {s.name: s for s in solids}
    prim = sol_by_name[pt0.primary_phase]
    competitors = [s for s in solids if s.name != prim.name]
    t_onset = float(pt0.liquidus_temperature_K)

    def _stoich_vec_at(x_vec: np.ndarray, tk: float) -> np.ndarray:
        if isinstance(prim, SolidSolutionPhaseSpec):
            ov = open_potential_fn(tk) if open_potential_fn is not None else None
            _dg, y_eq = liquid_model.solid_solution_driving_force_and_composition(
                prim, x_vec, tk, open_potential_overrides_eV=ov
            )
            nu_l, _ = liquid_model.project_phase_stoichiometry(prim.composition_for_site_fractions(y_eq))
            return nu_l
        nu_l, _ = liquid_model.project_phase_stoichiometry(prim.composition)
        return nu_l

    def _competitor_min_dg(x_vec: np.ndarray, tk: float) -> Tuple[float, Optional[str]]:
        if not competitors:
            return math.inf, None
        ov = open_potential_fn(tk) if open_potential_fn is not None else None
        best_dg = math.inf
        best_nm: Optional[str] = None
        for c_sol in competitors:
            dg_c = liquid_model.precipitation_driving_force_eV_per_fu(
                c_sol, x_vec, tk, open_potential_overrides_eV=ov
            )
            if math.isfinite(dg_c) and dg_c < best_dg:
                best_dg = dg_c
                best_nm = c_sol.name
        return best_dg, best_nm

    # Fixed-stoichiometry primary phase: exact closed-form linear liquid path n(xi) = x0 - xi * nu_prim
    if isinstance(prim, SolidPhaseSpec):
        nu_p, _ = liquid_model.project_phase_stoichiometry(prim.composition)
        nu_sum = float(np.sum(nu_p))
        xi_stoich_limits = [x0[i] / nu_p[i] for i in range(len(nu_p)) if nu_p[i] > 1.0e-12]
        if not xi_stoich_limits:
            return CrystallizationPathWindowResult(
                primary_phase=prim.name,
                onset_liquidus_temperature_K=t_onset,
                coprecipitation_temperature_K=t_onset,
                path_primary_window_K=0.0,
                coprecipitating_phase=pt0.secondary_phase,
                crystallized_liquid_fraction_before_coprecipitation=0.0,
                terminal_melt_fractions=x0_dict,
            )
        xi_stoich = float(min(xi_stoich_limits))
        if mcf_val is not None:
            xi_cap = mcf_val / max(1.0e-12, nu_sum)
            xi_max = min(xi_stoich, xi_cap)
            capped_by_max_frac = xi_cap < xi_stoich - 1.0e-15
        else:
            xi_max = xi_stoich
            capped_by_max_frac = False

        def _eval_xi(xi_val: float) -> Tuple[Optional[float], float, Optional[str], np.ndarray]:
            n_rem = np.maximum(0.0, x0 - xi_val * nu_p)
            tot_n = float(np.sum(n_rem))
            if tot_n <= 1.0e-14:
                return None, math.inf, None, x0
            x_cur = n_rem / tot_n
            tl_cur = solve_phase_liquidus_temperature(
                liquid_model,
                prim,
                x_cur,
                t_min_K=t_min_K,
                t_max_K=max(t_onset + 20.0, t_max_K),
                n_scan=max(32, n_scan // 2),
                auto_expand_t_max=False,
                open_potential_fn=open_potential_fn,
            )
            if tl_cur is None:
                return None, math.inf, None, x_cur
            dg_min, nm_min = _competitor_min_dg(x_cur, tl_cur)
            return tl_cur, dg_min, nm_min, x_cur

        # Hybrid linear + log-remaining grid approaching stoichiometric exhaustion down to 1e-12
        lin_f = np.linspace(0.0, 0.99, max(32, int(n_path_steps) + 1))
        log_f = 1.0 - np.logspace(-2, -12, 51)
        fracs = np.unique(np.concatenate([lin_f, log_f]))
        xi_grid = xi_max * fracs
        prev_xi = 0.0
        prev_tl = t_onset
        prev_x = x0.copy()
        for xi_k in xi_grid[1:]:
            tl_k, dg_k, nm_k, x_k = _eval_xi(float(xi_k))
            if tl_k is None or dg_k <= 0.0:
                # Bisect [prev_xi, xi_k] so competitor saturation before t_min_K is never missed
                a_xi, b_xi = prev_xi, float(xi_k)
                t_cop: float = prev_tl
                nm_cop: Optional[str] = nm_k if (tl_k is not None and dg_k <= 0.0) else None
                x_cop: np.ndarray = x_k if (tl_k is not None and dg_k <= 0.0) else prev_x
                found_comp = bool(tl_k is not None and dg_k <= 0.0)
                if found_comp and tl_k is not None:
                    t_cop = tl_k
                for _ in range(48):
                    m_xi = 0.5 * (a_xi + b_xi)
                    tl_m, dg_m, nm_m, x_m = _eval_xi(m_xi)
                    if tl_m is None:
                        b_xi = m_xi
                    elif dg_m <= 0.0:
                        b_xi = m_xi
                        found_comp = True
                        t_cop, nm_cop, x_cop = tl_m, nm_m, x_m
                    else:
                        a_xi = m_xi
                        if not found_comp:
                            t_cop, x_cop = tl_m, x_m
                    if (b_xi - a_xi) <= 1.0e-13 * max(1.0e-30, xi_max):
                        break
                xi_end = b_xi if found_comp else a_xi
                t_end = float(t_cop) if found_comp else float(t_min_K)
                f_cryst = float(max(0.0, 1.0 - np.sum(np.maximum(0.0, x0 - xi_end * nu_p))))
                return CrystallizationPathWindowResult(
                    primary_phase=prim.name,
                    onset_liquidus_temperature_K=t_onset,
                    coprecipitation_temperature_K=t_end,
                    path_primary_window_K=max(0.0, t_onset - t_end),
                    coprecipitating_phase=(nm_cop if found_comp else None),
                    crystallized_liquid_fraction_before_coprecipitation=f_cryst,
                    terminal_melt_fractions={nm: float(x_cop[i]) for i, nm in enumerate(liquid_model.component_names)},
                    termination_reason=("coprecipitation" if found_comp else "t_min_reached"),
                )
            prev_xi, prev_tl, prev_x = float(xi_k), tl_k, x_k

        f_cryst_end = float(max(0.0, 1.0 - np.sum(np.maximum(0.0, x0 - prev_xi * nu_p))))
        if capped_by_max_frac:
            warn_msg = (
                f"Stopped at max_crystallized_fraction={mcf_val:.4g} (T={prev_tl:.1f} K) "
                "before secondary phase coprecipitation."
            )
            return CrystallizationPathWindowResult(
                primary_phase=prim.name,
                onset_liquidus_temperature_K=t_onset,
                coprecipitation_temperature_K=None,
                path_primary_window_K=max(0.0, t_onset - float(prev_tl)),
                coprecipitating_phase=None,
                crystallized_liquid_fraction_before_coprecipitation=f_cryst_end,
                terminal_melt_fractions={nm: float(prev_x[i]) for i, nm in enumerate(liquid_model.component_names)},
                termination_reason="max_crystallized_fraction_reached",
                warnings=(warn_msg,),
            )
        return CrystallizationPathWindowResult(
            primary_phase=prim.name,
            onset_liquidus_temperature_K=t_onset,
            coprecipitation_temperature_K=None,
            path_primary_window_K=max(0.0, t_onset - float(prev_tl)),
            coprecipitating_phase=None,
            crystallized_liquid_fraction_before_coprecipitation=f_cryst_end,
            terminal_melt_fractions={nm: float(prev_x[i]) for i, nm in enumerate(liquid_model.component_names)},
            termination_reason="melt_exhausted_without_coprecipitation",
        )

    # SolidSolutionPhaseSpec: adaptive midpoint RK2 stoichiometry updates + exact final-step bisection
    n_cur = x0.copy()
    t_cur = t_onset
    max_iters = max(2000, 20 * int(n_path_steps))
    f_rem_floor = (1.0 - mcf_val) if mcf_val is not None else 0.0
    df_target = min(0.01, (mcf_val if mcf_val is not None else 1.0) / float(max(64, int(n_path_steps))))
    prim_comp_indices = sorted(
        {
            liquid_model._comp_idx[prim.sublattice.liquid_component_map[sp]]
            for sp in prim.sublattice.species
            if prim.sublattice.liquid_component_map[sp] in liquid_model._comp_idx
        }
    )
    stopped_by_max_frac = False
    for _ in range(max_iters):
        # Cleanly clamp ultra-depleted trace solutes so they never stall integration
        n_cur = np.where(n_cur < 1.0e-13, 0.0, n_cur)
        tot_n = float(np.sum(n_cur))
        if mcf_val is not None and tot_n <= f_rem_floor + 1.0e-9:
            stopped_by_max_frac = True
            break
        if tot_n <= 1.0e-12:
            break
        if prim_comp_indices and float(np.sum(n_cur[prim_comp_indices])) <= 1.0e-12:
            break
        x_cur = n_cur / tot_n
        nu_cur = _stoich_vec_at(x_cur, t_cur)
        nu_sum = max(1.0e-12, float(np.sum(nu_cur)))
        dxi = min(df_target, max(0.0, tot_n - f_rem_floor)) / nu_sum
        major_caps = [
            0.25 * n_cur[i] / nu_cur[i]
            for i in range(len(nu_cur))
            if n_cur[i] > 1.0e-10 and nu_cur[i] > 1.0e-12
        ]
        if major_caps:
            dxi = min(dxi, min(major_caps))
        else:
            all_caps = [0.90 * n_cur[i] / nu_cur[i] for i in range(len(nu_cur)) if n_cur[i] > 0.0 and nu_cur[i] > 1.0e-12]
            if not all_caps:
                break
            dxi = min(dxi, min(all_caps))
        if dxi <= 1.0e-15:
            break

        # Midpoint stoichiometry estimate for 2nd-order path accuracy
        n_half = np.maximum(0.0, n_cur - 0.5 * dxi * nu_cur)
        n_half = np.where(n_half < 1.0e-14, 0.0, n_half)
        s_half = float(np.sum(n_half))
        nu_step = nu_cur
        if s_half > 1.0e-12:
            x_half = n_half / s_half
            tl_half = solve_phase_liquidus_temperature(
                liquid_model,
                prim,
                x_half,
                t_min_K=t_min_K,
                t_max_K=max(t_cur + 20.0, t_max_K),
                n_scan=max(24, n_scan // 2),
                auto_expand_t_max=False,
                open_potential_fn=open_potential_fn,
            )
            if tl_half is not None:
                nu_mid = _stoich_vec_at(x_half, tl_half)
                nu_step = nu_mid

        def _eval_alpha(alpha: float) -> Tuple[Optional[float], float, Optional[str], np.ndarray, np.ndarray]:
            n_try = np.maximum(0.0, n_cur - (alpha * dxi) * nu_step)
            n_try = np.where(n_try < 1.0e-14, 0.0, n_try)
            s_try = float(np.sum(n_try))
            if s_try <= 1.0e-12:
                return None, math.inf, None, x_cur, n_try
            x_try = n_try / s_try
            tl_try = solve_phase_liquidus_temperature(
                liquid_model,
                prim,
                x_try,
                t_min_K=t_min_K,
                t_max_K=max(t_cur + 20.0, t_max_K),
                n_scan=max(24, n_scan // 2),
                auto_expand_t_max=False,
                open_potential_fn=open_potential_fn,
            )
            if tl_try is None:
                return None, math.inf, None, x_try, n_try
            dg_try, nm_try = _competitor_min_dg(x_try, tl_try)
            return tl_try, dg_try, nm_try, x_try, n_try

        tl_next, dg_c, nm_c, x_next, n_next = _eval_alpha(1.0)
        if tl_next is None or dg_c <= 0.0:
            # Bisect alpha in [0, 1] for exact co-precipitation or t_min_K crossing
            a_lo, a_hi = 0.0, 1.0
            found_comp = bool(tl_next is not None and dg_c <= 0.0)
            t_cop = float(tl_next) if (found_comp and tl_next is not None) else float(t_cur)
            nm_cop: Optional[str] = nm_c if found_comp else None
            x_cop = x_next if found_comp else x_cur
            n_cop = n_next if found_comp else n_cur
            for _b in range(36):
                a_mid = 0.5 * (a_lo + a_hi)
                tl_m, dg_m, nm_m, x_m, n_m = _eval_alpha(a_mid)
                if tl_m is None:
                    a_hi = a_mid
                elif dg_m <= 0.0:
                    a_hi = a_mid
                    found_comp = True
                    t_cop, nm_cop, x_cop, n_cop = float(tl_m), nm_m, x_m, n_m
                else:
                    a_lo = a_mid
                    if not found_comp:
                        t_cop, x_cop, n_cop = float(tl_m), x_m, n_m
                if (a_hi - a_lo) <= 1.0e-8:
                    break
            t_end = float(t_cop) if found_comp else float(t_min_K)
            return CrystallizationPathWindowResult(
                primary_phase=prim.name,
                onset_liquidus_temperature_K=t_onset,
                coprecipitation_temperature_K=t_end,
                path_primary_window_K=max(0.0, t_onset - t_end),
                coprecipitating_phase=(nm_cop if found_comp else None),
                crystallized_liquid_fraction_before_coprecipitation=float(max(0.0, 1.0 - np.sum(n_cop))),
                terminal_melt_fractions={nm: float(x_cop[i]) for i, nm in enumerate(liquid_model.component_names)},
                termination_reason=("coprecipitation" if found_comp else "t_min_reached"),
            )
        n_cur, t_cur = n_next, tl_next

    x_end = n_cur / max(1.0e-300, float(np.sum(n_cur)))
    if stopped_by_max_frac:
        warn_msg = (
            f"Stopped at max_crystallized_fraction={mcf_val:.4g} (T={t_cur:.1f} K) "
            "before secondary phase coprecipitation."
        )
        return CrystallizationPathWindowResult(
            primary_phase=prim.name,
            onset_liquidus_temperature_K=t_onset,
            coprecipitation_temperature_K=None,
            path_primary_window_K=max(0.0, t_onset - float(t_cur)),
            coprecipitating_phase=None,
            crystallized_liquid_fraction_before_coprecipitation=float(1.0 - np.sum(n_cur)),
            terminal_melt_fractions={nm: float(x_end[i]) for i, nm in enumerate(liquid_model.component_names)},
            termination_reason="max_crystallized_fraction_reached",
            warnings=(warn_msg,),
        )
    return CrystallizationPathWindowResult(
        primary_phase=prim.name,
        onset_liquidus_temperature_K=t_onset,
        coprecipitation_temperature_K=None,
        path_primary_window_K=max(0.0, t_onset - float(t_cur)),
        coprecipitating_phase=None,
        crystallized_liquid_fraction_before_coprecipitation=float(1.0 - np.sum(n_cur)),
        terminal_melt_fractions={nm: float(x_end[i]) for i, nm in enumerate(liquid_model.component_names)},
        termination_reason="melt_exhausted_without_coprecipitation",
    )


@dataclass(frozen=True)
class PrimaryCrystallizationMapResult:
    """Grid evaluation of primary crystallization fields across melt compositions."""

    points: Tuple[LiquidusPointResult, ...]
    target_phase: Optional[str]
    target_primary_fraction: float
    max_target_window_K: float
    optimal_target_point: Optional[LiquidusPointResult]


def map_primary_crystallization_field(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidLike],
    melt_compositions: Sequence[Mapping[str, float] | Sequence[float]],
    *,
    target_phase: Optional[str] = None,
    t_min_K: float = 500.0,
    t_max_K: float = 3000.0,
    n_scan: int = 80,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> PrimaryCrystallizationMapResult:
    """
    Map primary crystallizing phases and liquidus temperatures across `melt_compositions`,
    reporting the primary-field coverage and widest initial liquidus separation for `target_phase`.
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    if not melt_compositions:
        raise ValueError("melt_compositions must be non-empty.")
    solid_names = {s.name for s in solids}
    tgt = target_phase
    if tgt is not None and tgt not in solid_names:
        raise ValueError(f"target_phase {tgt!r} not found in solids {sorted(solid_names)}.")
    if tgt is None:
        for s in solids:
            if s.is_target:
                tgt = s.name
                break

    pts: List[LiquidusPointResult] = []
    best_pt: Optional[LiquidusPointResult] = None
    max_win = 0.0
    n_hit = 0
    for comp in melt_compositions:
        pt = compute_liquidus_and_primary_phase(
            liquid_model,
            solids,
            comp,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=open_potential_fn,
        )
        pts.append(pt)
        if tgt is not None and pt.primary_phase == tgt and pt.liquidus_temperature_K is not None:
            n_hit += 1
            if pt.primary_window_K > max_win or best_pt is None:
                max_win = pt.primary_window_K
                best_pt = pt

    frac = float(n_hit) / float(len(pts)) if tgt is not None else 0.0
    return PrimaryCrystallizationMapResult(
        points=tuple(pts),
        target_phase=tgt,
        target_primary_fraction=frac,
        max_target_window_K=max_win,
        optimal_target_point=best_pt,
    )


@dataclass(frozen=True)
class PeritecticPointResult:
    """
    Primary-field liquidus stability and self-flux window at one external control parameter.

    Note: `peritectic_temperature_K` is the highest primary liquidus temperature attained by
    `target_phase` along `melt_path_compositions` (an upper bound on primary crystallization along
    the scanned path rather than an explicit subsolidus invariant decomposition solve).
    """

    control_value: float
    peritectic_temperature_K: Optional[float]
    has_primary_liquidus_window: bool
    optimal_melt_fractions: Optional[Dict[str, float]]
    liquidus_temperature_K: Optional[float]
    max_primary_window_K: float
    limiting_competitor: Optional[str]


def scan_peritectic_liquidus_by_control(
    liquid_model: CalphadLiquidModel,
    solids: Sequence[SolidLike],
    target_phase: str,
    melt_path_compositions: Sequence[Mapping[str, float] | Sequence[float]],
    control_values: Sequence[float],
    open_potential_for_control_fn: Callable[[float, float], Mapping[str, float]],
    *,
    t_min_K: float = 700.0,
    t_max_K: float = 2600.0,
    n_scan: int = 80,
    follow_crystallization_path: bool = False,
) -> Tuple[PeritecticPointResult, ...]:
    """
    Scan an external control variable (such as `p_O2` [bar]) along a self-flux melt composition
    path to find whether `target_phase` opens a primary crystallization window on the liquidus,
    the maximum primary liquidus temperature along the path, and the optimal solvent composition.

    When `follow_crystallization_path=True`, ranks candidate primary-field points by their true
    path-integrated cooling window (`compute_crystallization_path_window`) rather than the
    fixed-composition initial liquidus separation.
    """
    if not solids:
        raise ValueError("solids must be non-empty.")
    solid_names = {s.name for s in solids}
    if target_phase not in solid_names:
        raise ValueError(f"target_phase {target_phase!r} not found in solids {sorted(solid_names)}.")
    out: List[PeritecticPointResult] = []
    for c_val in control_values:
        cf = _check_finite(c_val, "control_value")
        op_fn = lambda tk, _c=cf: open_potential_for_control_fn(_c, tk)
        map_res = map_primary_crystallization_field(
            liquid_model,
            solids,
            melt_path_compositions,
            target_phase=target_phase,
            t_min_K=t_min_K,
            t_max_K=t_max_K,
            n_scan=n_scan,
            open_potential_fn=op_fn,
        )
        t_peri: Optional[float] = None
        target_pts: List[LiquidusPointResult] = []
        for pt in map_res.points:
            if (
                pt.primary_phase == target_phase
                and pt.liquidus_temperature_K is not None
                and pt.primary_window_K > 1.0e-5
            ):
                target_pts.append(pt)
                if t_peri is None or pt.liquidus_temperature_K > t_peri:
                    t_peri = pt.liquidus_temperature_K

        if target_pts:
            if follow_crystallization_path:
                best_win = -1.0
                best_pt = target_pts[0]
                best_comp: Optional[str] = None
                for pt in target_pts:
                    pw = compute_crystallization_path_window(
                        liquid_model,
                        solids,
                        pt.liquid_mole_fractions,
                        t_min_K=t_min_K,
                        t_max_K=t_max_K,
                        n_scan=n_scan,
                        open_potential_fn=op_fn,
                    )
                    if pw.path_primary_window_K > best_win:
                        best_win = pw.path_primary_window_K
                        best_pt = pt
                        best_comp = pw.coprecipitating_phase
                has_win = bool(best_win > 1.0e-5)
                out.append(
                    PeritecticPointResult(
                        control_value=cf,
                        peritectic_temperature_K=(t_peri if has_win else None),
                        has_primary_liquidus_window=has_win,
                        optimal_melt_fractions=(dict(best_pt.liquid_mole_fractions) if has_win else None),
                        liquidus_temperature_K=(best_pt.liquidus_temperature_K if has_win else None),
                        max_primary_window_K=float(max(0.0, best_win)),
                        limiting_competitor=best_comp,
                    )
                )
            else:
                opt = max(target_pts, key=lambda pt: pt.primary_window_K)
                has_win = bool(opt.primary_window_K > 1.0e-5)
                out.append(
                    PeritecticPointResult(
                        control_value=cf,
                        peritectic_temperature_K=(t_peri if has_win else None),
                        has_primary_liquidus_window=has_win,
                        optimal_melt_fractions=(dict(opt.liquid_mole_fractions) if has_win else None),
                        liquidus_temperature_K=(opt.liquidus_temperature_K if has_win else None),
                        max_primary_window_K=float(max(0.0, opt.primary_window_K)),
                        limiting_competitor=opt.secondary_phase,
                    )
                )
        else:
            comp_counts: Dict[str, int] = {}
            for pt in map_res.points:
                if pt.primary_phase is not None:
                    comp_counts[pt.primary_phase] = comp_counts.get(pt.primary_phase, 0) + 1
            dom = max(comp_counts.items(), key=lambda kv: kv[1])[0] if comp_counts else None
            out.append(
                PeritecticPointResult(
                    control_value=cf,
                    peritectic_temperature_K=None,
                    has_primary_liquidus_window=False,
                    optimal_melt_fractions=None,
                    liquidus_temperature_K=None,
                    max_primary_window_K=0.0,
                    limiting_competitor=dom,
                )
            )
    return tuple(out)


# ============================================================================
# 2. Sublattice Solid-Melt Partitioning, Inverse Feed & Scheil / Flux Growth
# ============================================================================


def solve_equilibrium_crystal_partitioning(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    melt_mole_fractions: Mapping[str, float] | Sequence[float],
    temperature_K: float,
    *,
    max_iter: int = 200,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Solve equal-exchange chemical-potential equilibrium between `sublattice` and `liquid_model`
    at `(melt_mole_fractions, temperature_K)` by globally minimizing the sublattice free energy
    via multi-start regularized Newton + Armijo line search:

        g_i^0 + k_B T ln y_i + mu_i^{ex,crystal}(y) - (mu_{liq(i)}(X, T) + delta_res_i(T)) = lambda (const).

    Raises `RuntimeError` if KKT stationarity cannot be satisfied within `max(100 * tol, 1e-8)` eV.
    """
    t_k = _check_finite(temperature_K, "temperature_K")
    if t_k <= 0.0:
        raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
    kbt = KB_EV_PER_K * t_k
    x_raw0 = liquid_model.normalize_fractions(melt_mole_fractions, min_clip=0.0)
    x_raw0_map = {nm: float(x_raw0[i]) for i, nm in enumerate(liquid_model.component_names)}
    mu_liq = liquid_model.chemical_potentials_eV(melt_mole_fractions, t_k)
    x_norm = liquid_model.normalize_fractions(melt_mole_fractions, min_clip=1.0e-15)
    x_map = {nm: float(x_norm[i]) for i, nm in enumerate(liquid_model.component_names)}

    n_s = len(sublattice.species)
    eff_drive = np.zeros(n_s, dtype=np.float64)
    x_sub_raw = np.zeros(n_s, dtype=np.float64)
    for idx, sp in enumerate(sublattice.species):
        lc = sublattice.liquid_component_map[sp]
        if lc not in mu_liq:
            raise ValueError(f"Sublattice liquid component {lc!r} not in liquid_model {liquid_model.component_names}.")
        if x_raw0_map[lc] <= 0.0:
            eff_drive[idx] = -math.inf
            x_sub_raw[idx] = 0.0
            continue
        res_off = (
            _check_finite(sublattice.reservoir_offset_fn(sp, t_k), f"reservoir_offset_fn({sp})")
            if sublattice.reservoir_offset_fn is not None
            else 0.0
        )
        eff_drive[idx] = float(mu_liq[lc] + res_off - float(sublattice.site_energies_eV[sp]))
        x_sub_raw[idx] = x_map[lc]

    y, _f_min, eq_res = _minimize_sublattice_free_energy(
        eff_drive,
        sublattice.interaction_matrix(),
        kbt,
        max_iter=int(max_iter),
        tol=float(tol),
    )
    res_limit = max(100.0 * float(tol), 1.0e-8)
    if not math.isfinite(eq_res) or eq_res > res_limit:
        raise RuntimeError(
            f"Sublattice partitioning failed to converge for {sublattice.name!r} at T={t_k:.2f} K "
            f"(residual={eq_res:.3e} eV > {res_limit:.3e} eV)."
        )

    x_sub_sum = float(np.sum(x_sub_raw))
    x_sub_norm = x_sub_raw / max(1.0e-300, x_sub_sum)
    m_mult = float(sublattice.site_multiplicity)

    # Exact infinite-dilution limit K_i(x_i -> 0) for species absent from the melt
    om_mat = sublattice.interaction_matrix()
    om_y = om_mat @ y
    act_mask = (y > 0.0) & np.isfinite(eff_drive)
    lam_eq = (
        float(np.sum(y[act_mask] * (-eff_drive[act_mask] + kbt * np.log(np.maximum(1.0e-300, y[act_mask])) + om_y[act_mask])))
        if np.any(act_mask)
        else math.nan
    )
    _, mu_ex_liq = liquid_model.excess_gibbs_and_potentials_eV(x_raw0, t_k)
    part_coeffs: Dict[str, float] = {}
    for i, sp in enumerate(sublattice.species):
        lc = sublattice.liquid_component_map[sp]
        if x_raw0_map[lc] > 0.0 and x_sub_norm[i] > 0.0:
            part_coeffs[sp] = float(y[i] / x_sub_norm[i])
        elif math.isfinite(lam_eq) and x_sub_sum > 0.0:
            lc_idx = liquid_model._comp_idx[lc]
            mu_no_log = float(liquid_model.endmembers[lc_idx].pure_liquid_gibbs_eV(t_k) + mu_ex_liq[lc_idx])
            res_off_i = (
                _check_finite(sublattice.reservoir_offset_fn(sp, t_k), f"reservoir_offset_fn({sp})")
                if sublattice.reservoir_offset_fn is not None
                else 0.0
            )
            expo = (lam_eq + mu_no_log + res_off_i - float(sublattice.site_energies_eV[sp]) - float(om_y[i])) / kbt
            part_coeffs[sp] = float(x_sub_sum * math.exp(max(-700.0, min(700.0, expo))))
        else:
            part_coeffs[sp] = float("nan")

    return {
        "site_fractions": {sp: float(y[i]) for i, sp in enumerate(sublattice.species)},
        "formula_amounts": {sp: float(m_mult * y[i]) for i, sp in enumerate(sublattice.species)},
        "partition_coefficients": part_coeffs,
        "equilibrium_residual_eV": float(eq_res),
    }


def solve_inverse_melt_feed_for_target_crystal(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    target_site_fractions: Mapping[str, float],
    temperature_K: float,
    *,
    total_sublattice_solute_mole_fraction: float,
    fixed_other_melt_fractions: Mapping[str, float],
    max_iter: int = 300,
    tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """
    Invert the solid-liquid partitioning equilibrium at `temperature_K` to determine the exact
    melt mole fractions `X_melt` whose equilibrium crystal composition matches `target_site_fractions`
    while keeping `sum_{i in sublattice} X_{liq(i)} == total_sublattice_solute_mole_fraction`
    and `fixed_other_melt_fractions` fixed.
    """
    t_k = _check_finite(temperature_K, "temperature_K")
    s_tot = _check_finite(total_sublattice_solute_mole_fraction, "total_sublattice_solute_mole_fraction")
    if not (0.0 < s_tot <= 1.0):
        raise ValueError("total_sublattice_solute_mole_fraction must lie in (0, 1].")

    unknown_sp = sorted(set(target_site_fractions.keys()) - set(sublattice.species))
    if unknown_sp:
        raise ValueError(f"Unknown species {unknown_sp} in target_site_fractions; expected {sublattice.species}.")
    y_tgt = np.array([float(target_site_fractions.get(sp, 0.0)) for sp in sublattice.species], dtype=np.float64)
    if np.any(~np.isfinite(y_tgt)) or np.any(y_tgt <= 0.0) or abs(float(np.sum(y_tgt)) - 1.0) > 1.0e-8:
        raise ValueError(
            f"target_site_fractions must be strictly positive finite on {sublattice.species} and sum to 1, got {target_site_fractions}."
        )
    y_tgt /= float(np.sum(y_tgt))

    unknown_other = sorted(set(fixed_other_melt_fractions.keys()) - set(liquid_model.component_names))
    if unknown_other:
        raise ValueError(
            f"Unknown liquid components {unknown_other} in fixed_other_melt_fractions; valid: {liquid_model.component_names}."
        )
    sub_liq_names = [sublattice.liquid_component_map[sp] for sp in sublattice.species]
    other_sum = sum(float(v) for k, v in fixed_other_melt_fractions.items() if k not in sub_liq_names)
    if abs((s_tot + other_sum) - 1.0) > 1.0e-7:
        raise ValueError(
            f"total_sublattice_solute_mole_fraction ({s_tot}) + fixed_other_melt_fractions ({other_sum}) must equal 1.0."
        )

    # Exact chemical-potential inversion: solve mu_liq(X_sub) = g_i^0 + kBT ln y_tgt_i + mu_i^ex(y_tgt) - res_off_i + const
    kbt = KB_EV_PER_K * t_k
    mu_ex_tgt = sublattice.excess_chemical_potentials_eV(y_tgt)
    mu_cryst_tgt = np.zeros(len(sublattice.species), dtype=np.float64)
    for idx, sp in enumerate(sublattice.species):
        res_off = (
            _check_finite(sublattice.reservoir_offset_fn(sp, t_k), f"reservoir_offset_fn({sp})")
            if sublattice.reservoir_offset_fn is not None
            else 0.0
        )
        mu_cryst_tgt[idx] = float(sublattice.site_energies_eV[sp]) + kbt * math.log(float(y_tgt[idx])) + float(mu_ex_tgt[idx]) - res_off

    x_sub = s_tot * y_tgt.copy()
    max_err = math.inf
    for _ in range(max_iter):
        melt_dict: Dict[str, float] = {k: float(v) for k, v in fixed_other_melt_fractions.items() if k not in sub_liq_names}
        for i, lc in enumerate(sub_liq_names):
            melt_dict[lc] = float(x_sub[i])
        mu_liq = liquid_model.chemical_potentials_eV(melt_dict, t_k)
        mu_liq_sub = np.array([mu_liq[lc] for lc in sub_liq_names], dtype=np.float64)
        # Excess non-ideal residual: mu_liq_i - kBT ln(x_i)
        mu_base = mu_liq_sub - kbt * np.log(np.maximum(1.0e-300, x_sub))
        log_x_new = (mu_cryst_tgt - mu_base) / kbt
        log_x_new -= float(np.max(log_x_new))
        x_target = np.exp(np.clip(log_x_new, -500.0, 0.0))
        x_target = s_tot * (x_target / float(np.sum(x_target)))
        step_err = float(np.max(np.abs(x_target - x_sub)))
        x_sub = 0.25 * x_sub + 0.75 * x_target
        x_sub = s_tot * (x_sub / float(np.sum(x_sub)))
        if step_err <= float(tol) * max(1.0e-3, s_tot):
            for i, lc in enumerate(sub_liq_names):
                melt_dict[lc] = float(x_sub[i])
            part = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, melt_dict, t_k, tol=tol)
            y_cur = np.array([part["site_fractions"][sp] for sp in sublattice.species], dtype=np.float64)
            max_err = float(np.max(np.abs(y_cur - y_tgt)))
            if max_err <= max(float(tol) * 10.0, 1.0e-10):
                x_norm = liquid_model.normalize_fractions(melt_dict, min_clip=0.0)
                return {
                    "melt_mole_fractions": x_norm,
                    "melt_mole_fractions_dict": {
                        nm: float(x_norm[idx]) for idx, nm in enumerate(liquid_model.component_names)
                    },
                    "achieved_site_fractions": part["site_fractions"],
                    "partition_coefficients": part["partition_coefficients"],
                    "max_site_fraction_error": max_err,
                }

    raise RuntimeError(f"Inverse melt feed solver did not converge within {max_iter} iterations (err={max_err:.3e}).")


@dataclass(frozen=True)
class ScheilSolidificationStep:
    """One state along a Scheil-Gulliver flux-cooling solidification trajectory."""

    temperature_K: float
    solid_fraction_of_solute: float
    remaining_liquid_moles: float
    instantaneous_site_fractions: Dict[str, float]
    cumulative_site_fractions: Dict[str, float]
    melt_mole_fractions: Dict[str, float]
    max_drift_from_initial: float


@dataclass(frozen=True)
class ScheilSolidificationResult:
    """Complete Scheil-Gulliver flux-cooling trajectory and composition-drift diagnostics."""

    steps: Tuple[ScheilSolidificationStep, ...]
    initial_site_fractions: Dict[str, float]
    final_cumulative_site_fractions: Dict[str, float]
    max_instantaneous_drift: float
    decant_temperature_for_drift_limit_K: Optional[float]


def simulate_scheil_gulliver_crystallization(
    liquid_model: CalphadLiquidModel,
    sublattice: SublatticePartitionSpec,
    initial_melt_moles: Mapping[str, float],
    temperatures_K: Sequence[float],
    crystallized_formula_units_schedule: Sequence[float],
    *,
    companion_liquid_consumption_per_fu: Optional[Mapping[str, float]] = None,
    evaporated_solvent_moles_schedule: Optional[Mapping[str, Sequence[float]]] = None,
    drift_tolerance_site_frac: float = 0.02,
    n_substeps: int = 8,
) -> ScheilSolidificationResult:
    """
    Integrate Scheil-Gulliver solidification (no back-diffusion in already grown crystal layers,
    instantaneous mixing in remaining melt) along `temperatures_K` and cumulative crystallized
    formula units `crystallized_formula_units_schedule` using adaptive 4th-order Runge-Kutta (RK4)
    integration.

    Optional `evaporated_solvent_moles_schedule` specifies cumulative evaporated moles of volatile
    flux components at each schedule grid point.

    `decant_temperature_for_drift_limit_K` linearly interpolates between consecutive schedule points
    where the instantaneous site-fraction drift crosses `drift_tolerance_site_frac` (err on the
    higher-temperature / conservative decanting side on coarse grids; use a finer `temperatures_K`
    schedule when precise decant temperatures are required).
    """
    temps = [_check_finite(t, "temperatures_K") for t in temperatures_K]
    n_sched = [_check_finite(v, "crystallized_formula_units_schedule") for v in crystallized_formula_units_schedule]
    if len(temps) < 2 or len(temps) != len(n_sched):
        raise ValueError("temperatures_K and crystallized_formula_units_schedule must have matching length >= 2.")
    if any(t <= 0.0 for t in temps):
        raise ValueError("temperatures_K must be strictly positive.")
    if any(n_sched[k + 1] < n_sched[k] - 1.0e-15 for k in range(len(n_sched) - 1)) or n_sched[0] < 0.0:
        raise ValueError("crystallized_formula_units_schedule must be non-negative and monotonically non-decreasing.")

    unknown_init = sorted(set(initial_melt_moles.keys()) - set(liquid_model.component_names))
    if unknown_init:
        raise ValueError(f"Unknown liquid components {unknown_init} in initial_melt_moles; valid: {liquid_model.component_names}.")
    n_liq = {nm: _check_finite(initial_melt_moles.get(nm, 0.0), f"initial_melt_moles[{nm}]") for nm in liquid_model.component_names}
    init_tot_moles = float(sum(n_liq.values()))
    if any(v < 0.0 for v in n_liq.values()) or init_tot_moles <= 0.0:
        raise ValueError("initial_melt_moles must be non-negative with positive total moles.")
    mole_tol = 1.0e-12 * init_tot_moles

    sub_liq_names = [sublattice.liquid_component_map[sp] for sp in sublattice.species]
    sub_liq_set = set(sub_liq_names)
    init_sub_moles = sum(n_liq[lc] for lc in sub_liq_set)
    if init_sub_moles <= 0.0:
        raise ValueError("Initial melt contains zero moles of sublattice solute components.")

    comp_cons: Dict[str, float] = {}
    if companion_liquid_consumption_per_fu is not None:
        unknown_comp = sorted(set(companion_liquid_consumption_per_fu.keys()) - set(liquid_model.component_names))
        if unknown_comp:
            raise ValueError(f"Unknown companion components {unknown_comp}; valid: {liquid_model.component_names}.")
        for k, v in companion_liquid_consumption_per_fu.items():
            fv = _check_finite(v, f"companion_liquid_consumption_per_fu[{k}]")
            if fv < 0.0:
                raise ValueError("companion_liquid_consumption_per_fu values must be non-negative.")
            comp_cons[str(k)] = fv

    evap_sched: Dict[str, List[float]] = {}
    if evaporated_solvent_moles_schedule is not None:
        unknown_ev = sorted(set(evaporated_solvent_moles_schedule.keys()) - set(liquid_model.component_names))
        if unknown_ev:
            raise ValueError(f"Unknown components {unknown_ev} in evaporated_solvent_moles_schedule.")
        for k, seq in evaporated_solvent_moles_schedule.items():
            vals = [_check_finite(v, f"evaporated_solvent_moles_schedule[{k}]") for v in seq]
            if len(vals) != len(temps):
                raise ValueError(f"evaporated_solvent_moles_schedule[{k!r}] length must match temperatures_K.")
            if vals[0] < 0.0 or any(vals[i + 1] < vals[i] - 1.0e-15 * max(1.0, abs(vals[i])) for i in range(len(vals) - 1)):
                raise ValueError(f"evaporated_solvent_moles_schedule[{k!r}] must be non-negative non-decreasing.")
            if abs(vals[0]) > 1.0e-12 * max(1.0, init_tot_moles):
                raise ValueError(
                    f"evaporated_solvent_moles_schedule[{k!r}] must start at 0.0 (got {vals[0]}); "
                    "adjust initial_melt_moles directly for pre-evaporated solvent."
                )
            if vals[-1] > n_liq[k] + 1.0e-12 * max(n_liq[k], init_tot_moles * 1.0e-15):
                raise ValueError(f"Evaporation schedule exhausts solvent component {k!r}.")
            evap_sched[str(k)] = vals

    m_mult = float(sublattice.site_multiplicity)
    total_fu_req = n_sched[-1] - n_sched[0]
    evap_tot = {k: vals[-1] - vals[0] for k, vals in evap_sched.items()}
    for lc in liquid_model.component_names:
        sink_lc = comp_cons.get(lc, 0.0) * total_fu_req + evap_tot.get(lc, 0.0)
        if sink_lc > n_liq[lc] + 1.0e-12 * max(n_liq[lc], init_tot_moles * 1.0e-15):
            raise ValueError(
                f"Scheil schedule combined companion consumption + evaporation ({sink_lc:.4e} mol) "
                f"exhausts liquid component {lc!r} ({n_liq[lc]:.4e} mol)."
            )
    sub_combined_sink = m_mult * total_fu_req + sum(
        comp_cons.get(lc, 0.0) * total_fu_req + evap_tot.get(lc, 0.0) for lc in sub_liq_set
    )
    if sub_combined_sink > init_sub_moles + 1.0e-12 * init_sub_moles:
        raise ValueError(
            f"Scheil schedule combined solute crystallization + companion + evaporation ({sub_combined_sink:.4e} mol) "
            f"exceeds available sublattice solute moles ({init_sub_moles:.4e} mol)."
        )

    part0 = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, n_liq, temps[0])
    y0 = dict(part0["site_fractions"])
    cum_sp_moles = {sp: 0.0 for sp in sublattice.species}
    cum_fu = 0.0

    steps: List[ScheilSolidificationStep] = [
        ScheilSolidificationStep(
            temperature_K=temps[0],
            solid_fraction_of_solute=0.0,
            remaining_liquid_moles=float(sum(n_liq.values())),
            instantaneous_site_fractions=dict(y0),
            cumulative_site_fractions=dict(y0),
            melt_mole_fractions={
                nm: float(n_liq[nm] / sum(n_liq.values())) for nm in liquid_model.component_names
            },
            max_drift_from_initial=0.0,
        )
    ]

    max_inst_drift = 0.0
    decant_t: Optional[float] = temps[-1]
    exceeded_drift = False
    sub_n = max(1, int(n_substeps))

    def _y_vec_for_state(state_moles: Dict[str, float], tk: float) -> Dict[str, float]:
        return solve_equilibrium_crystal_partitioning(liquid_model, sublattice, state_moles, tk)["site_fractions"]

    # Composition of the crystal layer grown in the last accepted substep (used once the solutes are exhausted).
    y_last_layer: Dict[str, float] = dict(y0)

    def _advance_rk4(
        state_moles: Dict[str, float],
        t_start: float,
        t_end: float,
        dfu_step: float,
        devap_step: Dict[str, float],
        depth: int = 0,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Adaptive 4th-order Runge-Kutta step for Scheil depletion + solvent evaporation."""
        if dfu_step <= 0.0:
            # Nothing crystallizes: only the scheduled evaporation leaves the melt (also when no solute is left).
            st_ev = dict(state_moles)
            for lc_e, de_v in devap_step.items():
                if de_v > st_ev[lc_e] + mole_tol:
                    raise ValueError(
                        f"Scheil step exhausted liquid component {lc_e!r} by evaporation "
                        f"(requested {de_v:.4e} mol, available {st_ev[lc_e]:.4e} mol at T={t_end:.2f} K)."
                    )
                st_ev[lc_e] = max(0.0, st_ev[lc_e] - de_v)
            return st_ev, {sp: 0.0 for sp in sublattice.species}

        y1 = _y_vec_for_state(state_moles, t_start)
        # Check whether any active liquid component would drop by > 20% in one step; if so, subdivide!
        max_rel_drop = 0.0
        for lc in liquid_model.component_names:
            avail = state_moles[lc]
            depl_lc = (
                sum(
                    m_mult * y1[sp] * dfu_step
                    for sp in sublattice.species
                    if sublattice.liquid_component_map[sp] == lc
                )
                + comp_cons.get(lc, 0.0) * dfu_step
                + devap_step.get(lc, 0.0)
            )
            if depl_lc <= 0.0:
                continue
            if avail > 1.0e-18 * init_tot_moles:
                drop = depl_lc / avail
                if drop > max_rel_drop:
                    max_rel_drop = drop
            elif depl_lc > mole_tol:
                max_rel_drop = math.inf
        rem_sub = sum(state_moles[lc] for lc in sub_liq_set)
        is_terminal_leaf = rem_sub <= m_mult * dfu_step + 10.0 * mole_tol and rem_sub > 1.0e-7 * init_sub_moles
        max_div_depth = 22 if is_terminal_leaf else 10
        if max_rel_drop > 0.20 and depth < max_div_depth:
            t_mid_s = 0.5 * (t_start + t_end)
            half_evap = {k: 0.5 * v for k, v in devap_step.items()}
            st_mid, dm1 = _advance_rk4(state_moles, t_start, t_mid_s, 0.5 * dfu_step, half_evap, depth + 1)
            st_end, dm2 = _advance_rk4(st_mid, t_mid_s, t_end, 0.5 * dfu_step, half_evap, depth + 1)
            return st_end, {sp: dm1[sp] + dm2[sp] for sp in sublattice.species}

        t_mid = 0.5 * (t_start + t_end)

        def _shifted(base: Dict[str, float], y_rate: Dict[str, float], frac: float) -> Dict[str, float]:
            st = dict(base)
            floor_m = 1.0e-30 * min(1.0, init_tot_moles)
            for sp in sublattice.species:
                lc = sublattice.liquid_component_map[sp]
                st[lc] = max(floor_m, st[lc] - frac * m_mult * y_rate[sp] * dfu_step)
            for lc_c, nu_c in comp_cons.items():
                st[lc_c] = max(floor_m, st[lc_c] - frac * nu_c * dfu_step)
            for lc_e, de_v in devap_step.items():
                st[lc_e] = max(floor_m, st[lc_e] - frac * de_v)
            return st

        y2 = _y_vec_for_state(_shifted(state_moles, y1, 0.5), t_mid)
        y3 = _y_vec_for_state(_shifted(state_moles, y2, 0.5), t_mid)
        y4 = _y_vec_for_state(_shifted(state_moles, y3, 1.0), t_end)

        y_rk4 = {sp: (y1[sp] + 2.0 * y2[sp] + 2.0 * y3[sp] + y4[sp]) / 6.0 for sp in sublattice.species}
        y_rk2 = y2
        # Adaptive error control comparing RK4 vs midpoint RK2
        if max(abs(y_rk4[sp] - y_rk2[sp]) for sp in sublattice.species) > 1.0e-6 and depth < 8:
            t_mid_s = 0.5 * (t_start + t_end)
            half_evap = {k: 0.5 * v for k, v in devap_step.items()}
            st_mid, dm1 = _advance_rk4(state_moles, t_start, t_mid_s, 0.5 * dfu_step, half_evap, depth + 1)
            st_end, dm2 = _advance_rk4(st_mid, t_mid_s, t_end, 0.5 * dfu_step, half_evap, depth + 1)
            return st_end, {sp: dm1[sp] + dm2[sp] for sp in sublattice.species}

        st_out = dict(state_moles)
        req_by_lc: Dict[str, float] = {nm: 0.0 for nm in liquid_model.component_names}
        for lc_c, nu_c in comp_cons.items():
            req_by_lc[lc_c] += nu_c * dfu_step
        for lc_e, de_v in devap_step.items():
            req_by_lc[lc_e] += de_v
        for lc, req_v in req_by_lc.items():
            if req_v > st_out[lc] + mole_tol:
                raise ValueError(
                    f"Scheil step exhausted liquid component {lc!r} by companion consumption or evaporation "
                    f"(requested {req_v:.4e} mol, available {st_out[lc]:.4e} mol at T={t_end:.2f} K)."
                )
            st_out[lc] = max(0.0, st_out[lc] - req_v)
        dm_sp: Dict[str, float] = {sp: 0.0 for sp in sublattice.species}
        need = {sp: m_mult * y_rk4[sp] * dfu_step for sp in sublattice.species}
        excess = 0.0
        for _pass in range(len(sublattice.species) + 1):
            excess = 0.0
            for sp in sublattice.species:
                lc = sublattice.liquid_component_map[sp]
                take = min(need[sp], st_out[lc])
                st_out[lc] -= take
                dm_sp[sp] += take
                excess += need[sp] - take
            left = [sp for sp in sublattice.species if st_out[sublattice.liquid_component_map[sp]] > 0.0]
            if excess <= 0.0 or not left:
                break
            tot_left = sum(st_out[sublattice.liquid_component_map[sp]] for sp in left)
            need = {
                sp: (excess * st_out[sublattice.liquid_component_map[sp]] / tot_left if sp in left else 0.0)
                for sp in sublattice.species
            }
        if excess > mole_tol:
            raise ValueError(f"Scheil step exhausted the sublattice solutes at T={t_end:.2f} K.")
        layer = sum(dm_sp.values())
        if layer > 0.0:
            y_last_layer.update({sp: dm_sp[sp] / layer for sp in sublattice.species})
        return st_out, dm_sp

    for k in range(1, len(temps)):
        t_a, t_b = temps[k - 1], temps[k]
        dfu_tot = n_sched[k] - n_sched[k - 1]
        dfu = dfu_tot / float(sub_n)
        devap_sub = {nm: (vals[k] - vals[k - 1]) / float(sub_n) for nm, vals in evap_sched.items()}

        for s_idx in range(sub_n):
            ts_0 = t_a + (t_b - t_a) * s_idx / float(sub_n)
            ts_1 = t_a + (t_b - t_a) * (s_idx + 1) / float(sub_n)
            n_liq, dm_sp = _advance_rk4(n_liq, ts_0, ts_1, dfu, devap_sub)
            for sp in sublattice.species:
                cum_sp_moles[sp] += dm_sp[sp]
            cum_fu += dfu

        if sum(n_liq[lc] for lc in sub_liq_set) <= mole_tol:
            for lc in sub_liq_set:
                n_liq[lc] = 0.0
            y_inst = dict(y_last_layer)
        else:
            part_end = solve_equilibrium_crystal_partitioning(liquid_model, sublattice, n_liq, t_b)
            y_inst = dict(part_end["site_fractions"])
        if cum_fu > 0.0 and sum(cum_sp_moles.values()) > 0.0:
            tot_sp = sum(cum_sp_moles.values())
            y_cum = {sp: float(cum_sp_moles[sp] / tot_sp) for sp in sublattice.species}
        else:
            y_cum = dict(y_inst)

        drift = max(abs(float(y_inst[sp]) - float(y0[sp])) for sp in sublattice.species)
        max_inst_drift = max(max_inst_drift, drift)
        if not exceeded_drift and drift > float(drift_tolerance_site_frac):
            exceeded_drift = True
            prev_d = steps[-1].max_drift_from_initial
            if drift > prev_d + 1.0e-15:
                frac_lin = (float(drift_tolerance_site_frac) - prev_d) / (drift - prev_d)
                decant_t = float(t_a + frac_lin * (t_b - t_a))
            else:
                decant_t = float(t_a)

        f_sol = float(min(1.0, sum(cum_sp_moles.values()) / init_sub_moles))
        tot_rem = max(1.0e-300, sum(n_liq.values()))
        steps.append(
            ScheilSolidificationStep(
                temperature_K=t_b,
                solid_fraction_of_solute=f_sol,
                remaining_liquid_moles=float(tot_rem),
                instantaneous_site_fractions=y_inst,
                cumulative_site_fractions=y_cum,
                melt_mole_fractions={nm: float(n_liq[nm] / tot_rem) for nm in liquid_model.component_names},
                max_drift_from_initial=float(drift),
            )
        )

    return ScheilSolidificationResult(
        steps=tuple(steps),
        initial_site_fractions=y0,
        final_cumulative_site_fractions=dict(steps[-1].cumulative_site_fractions),
        max_instantaneous_drift=float(max_inst_drift),
        decant_temperature_for_drift_limit_K=decant_t,
    )


@dataclass(frozen=True)
class FluxGrowthTrajectoryStep:
    """One state along a self-consistent evaporative + polythermal flux-growth trajectory."""

    temperature_K: float
    cumulative_crystallized_fu: float
    remaining_liquid_moles: float
    melt_mole_fractions: Dict[str, float]
    driving_force_eV_per_fu: float
    is_saturated: bool
    instantaneous_site_fractions: Optional[Dict[str, float]]
    cumulative_site_fractions: Optional[Dict[str, float]]
    coprecipitating_competitor: Optional[str]


@dataclass(frozen=True)
class FluxGrowthTrajectoryResult:
    """Self-consistent liquidus-coupled evaporative + cooling flux-growth trajectory."""

    target_phase: str
    steps: Tuple[FluxGrowthTrajectoryStep, ...]
    total_crystallized_fu: float
    nucleation_onset_step_index: Optional[int]
    nucleation_onset_temperature_K: Optional[float]
    coprecipitation_temperature_K: Optional[float]
    coprecipitating_phase: Optional[str]
    final_cumulative_site_fractions: Optional[Dict[str, float]]
    max_site_fraction_drift: float


def simulate_flux_evaporation_and_cooling(
    liquid_model: CalphadLiquidModel,
    target_solid: SolidLike,
    initial_melt_moles: Mapping[str, float],
    temperatures_K: Sequence[float],
    *,
    competing_solids: Sequence[SolidLike] = (),
    evaporated_solvent_moles_schedule: Optional[Mapping[str, Sequence[float]]] = None,
    sublattice: Optional[SublatticePartitionSpec] = None,
    n_substeps: int = 4,
    open_potential_fn: Optional[Callable[[float], Mapping[str, float]]] = None,
) -> FluxGrowthTrajectoryResult:
    """
    Self-consistent flux crystallization trajectory driven simultaneously by solvent evaporation
    (`evaporated_solvent_moles_schedule`) and temperature cooling (`temperatures_K`).

    At every sub-step, evaporated solvent is removed and `Delta G_precip(target_solid, n_liq, T)`
    is checked. While undersaturated (`>= 0`), no crystal forms (`dn_fu = 0`). Once supersaturated
    (`< 0`), the exact crystallized increment `dn_fu > 0` restoring solid-liquid saturation
    `Delta G_precip == 0` is solved by bisection, and `competing_solids` are checked for
    secondary co-precipitation.
    """
    temps = [_check_finite(t, "temperatures_K") for t in temperatures_K]
    if len(temps) < 2 or any(t <= 0.0 for t in temps):
        raise ValueError("temperatures_K must contain >= 2 positive finite temperatures.")

    unknown_init = sorted(set(initial_melt_moles.keys()) - set(liquid_model.component_names))
    if unknown_init:
        raise ValueError(f"Unknown liquid components {unknown_init} in initial_melt_moles.")
    n_liq = {nm: _check_finite(initial_melt_moles.get(nm, 0.0), f"initial_melt_moles[{nm}]") for nm in liquid_model.component_names}
    init_tot_moles = float(sum(n_liq.values()))
    if any(v < 0.0 for v in n_liq.values()) or init_tot_moles <= 0.0:
        raise ValueError("initial_melt_moles must be non-negative with positive total moles.")

    evap_sched: Dict[str, List[float]] = {}
    if evaporated_solvent_moles_schedule is not None:
        unknown_ev = sorted(set(evaporated_solvent_moles_schedule.keys()) - set(liquid_model.component_names))
        if unknown_ev:
            raise ValueError(f"Unknown components {unknown_ev} in evaporated_solvent_moles_schedule.")
        for k, seq in evaporated_solvent_moles_schedule.items():
            vals = [_check_finite(v, f"evaporated_solvent_moles_schedule[{k}]") for v in seq]
            if len(vals) != len(temps):
                raise ValueError(f"evaporated_solvent_moles_schedule[{k!r}] length must match temperatures_K.")
            if vals[0] < 0.0 or any(vals[i + 1] < vals[i] - 1.0e-15 * max(1.0, abs(vals[i])) for i in range(len(vals) - 1)):
                raise ValueError(f"evaporated_solvent_moles_schedule[{k!r}] must be non-negative non-decreasing.")
            if abs(vals[0]) > 1.0e-12 * max(1.0, init_tot_moles):
                raise ValueError(
                    f"evaporated_solvent_moles_schedule[{k!r}] must start at 0.0 (got {vals[0]}); "
                    "adjust initial_melt_moles directly for pre-evaporated solvent."
                )
            if vals[-1] >= n_liq[k] - 1.0e-12 * max(n_liq[k], init_tot_moles * 1.0e-15):
                raise ValueError(f"Evaporation schedule would completely exhaust solvent {k!r}.")
            evap_sched[str(k)] = vals

    active_sub = target_solid.sublattice if isinstance(target_solid, SolidSolutionPhaseSpec) else sublattice
    cum_sp_moles: Optional[Dict[str, float]] = ({sp: 0.0 for sp in active_sub.species} if active_sub is not None else None)
    y_first: Optional[Dict[str, float]] = None

    # Precompute endmember stoichiometry matrix N_liq (n_m, n_s) for exact mass-conserving sublattice updates
    n_m = len(liquid_model.component_names)
    sub_n_mat: Optional[np.ndarray] = None
    sub_eta_mat: Optional[np.ndarray] = None
    if active_sub is not None:
        n_s_sub = len(active_sub.species)
        sub_n_mat = np.zeros((n_m, n_s_sub), dtype=np.float64)
        sub_eta_mat = np.zeros((len(liquid_model.open_reservoirs), n_s_sub), dtype=np.float64)
        if isinstance(target_solid, SolidSolutionPhaseSpec):
            for s_i, sp in enumerate(active_sub.species):
                nu_s, eta_s = liquid_model.project_phase_stoichiometry(target_solid.endmember_composition(sp))
                sub_n_mat[:, s_i] = nu_s
                if eta_s.size:
                    sub_eta_mat[:, s_i] = eta_s
        else:
            def _canonical_el(sym: str) -> str:
                s = str(sym).strip()
                if len(s) >= 2 and s[0].isupper() and s[1].islower():
                    return s[:2]
                if len(s) >= 1 and s[0].isupper():
                    return s[:1]
                return s

            nu_base, eta_base = liquid_model.project_phase_stoichiometry(target_solid.composition)
            m_mult_sub = float(active_sub.site_multiplicity)

            # Resolve cations_per_lc for every sublattice species (normalizing ionic names like 'Y3+' -> 'Y')
            sp_cations_per_lc: Dict[str, float] = {}
            lc_cations_map: Dict[int, float] = {}
            for sp in active_sub.species:
                lc = active_sub.liquid_component_map[sp]
                lc_idx = liquid_model._comp_idx[lc]
                lc_comp = liquid_model.endmembers[lc_idx].composition
                sp_el = _canonical_el(sp)
                if sp in lc_comp and float(lc_comp[sp]) > 0.0:
                    c_per_lc = float(lc_comp[sp])
                elif sp_el in lc_comp and float(lc_comp[sp_el]) > 0.0:
                    c_per_lc = float(lc_comp[sp_el])
                elif float(nu_base[lc_idx]) > 1.0e-12:
                    c_per_lc = m_mult_sub / float(nu_base[lc_idx])
                else:
                    raise ValueError(
                        f"Cannot map sublattice species {sp!r} (element {sp_el!r}) to liquid endmember {lc!r} "
                        f"with composition {dict(lc_comp)}."
                    )
                sp_cations_per_lc[sp] = c_per_lc
                lc_cations_map[lc_idx] = c_per_lc

            # Subtract ONLY the substituted sublattice's multiplicity from nu_base, preserving
            # non-substituted host crystallographic sites (e.g. 3 tetrahedral Al in Y3Al5O12 when Cr substitutes on 2 octahedral Al).
            sub_base_cations = sum(
                float(nu_base[lc_idx]) * c_per_lc
                for lc_idx, c_per_lc in lc_cations_map.items()
                if float(nu_base[lc_idx]) > 1.0e-12
            )
            if sub_base_cations > 1.0e-12 and m_mult_sub > sub_base_cations + 1.0e-9:
                raise ValueError(
                    f"Sublattice {active_sub.name!r} multiplicity ({m_mult_sub}) exceeds host cation count "
                    f"({sub_base_cations}) in {target_solid.name!r}."
                )
            nu_fixed = nu_base.copy()
            if sub_base_cations > 1.0e-12:
                keep_frac = max(0.0, 1.0 - m_mult_sub / sub_base_cations)
                for lc_idx in lc_cations_map:
                    if float(nu_base[lc_idx]) > 1.0e-12:
                        nu_fixed[lc_idx] = float(nu_base[lc_idx]) * keep_frac

            for s_i, sp in enumerate(active_sub.species):
                col = nu_fixed.copy()
                lc = active_sub.liquid_component_map[sp]
                lc_idx = liquid_model._comp_idx[lc]
                col[lc_idx] += m_mult_sub / sp_cations_per_lc[sp]
                sub_n_mat[:, s_i] = col
                if eta_base.size:
                    sub_eta_mat[:, s_i] = eta_base

    def _eval_dg_and_nu(state: Dict[str, float], tk: float) -> Tuple[float, np.ndarray, Optional[Dict[str, float]]]:
        ov = open_potential_fn(tk) if open_potential_fn is not None else None
        if isinstance(target_solid, SolidSolutionPhaseSpec):
            dg, y_eq = liquid_model.solid_solution_driving_force_and_composition(
                target_solid, state, tk, open_potential_overrides_eV=ov
            )
            nu_l, _ = liquid_model.project_phase_stoichiometry(target_solid.composition_for_site_fractions(y_eq))
            return dg, nu_l, y_eq
        dg = liquid_model.precipitation_driving_force_eV_per_fu(
            target_solid, state, tk, open_potential_overrides_eV=ov
        )
        if active_sub is not None and sub_n_mat is not None:
            sub_lcs_present = any(
                float(state.get(active_sub.liquid_component_map[sp], 0.0)) > 0.0
                for sp in active_sub.species
            )
            if not sub_lcs_present:
                nu_l, _ = liquid_model.project_phase_stoichiometry(target_solid.composition)
                return math.inf, nu_l, None
            y_eq_opt = solve_equilibrium_crystal_partitioning(liquid_model, active_sub, state, tk)["site_fractions"]
            y_vec = np.array([y_eq_opt[sp] for sp in active_sub.species], dtype=np.float64)
            nu_l = sub_n_mat @ y_vec
            return dg, nu_l, y_eq_opt
        nu_l, _ = liquid_model.project_phase_stoichiometry(target_solid.composition)
        return dg, nu_l, None

    def _check_competitor(state: Dict[str, float], tk: float) -> Optional[str]:
        if sum(state.values()) <= 1.0e-12 * init_tot_moles:
            return None
        ov = open_potential_fn(tk) if open_potential_fn is not None else None
        worst_dg = 0.0
        worst_nm: Optional[str] = None
        for comp in competing_solids:
            if comp.name == target_solid.name:
                continue
            dg_c = liquid_model.precipitation_driving_force_eV_per_fu(
                comp, state, tk, open_potential_overrides_eV=ov
            )
            if math.isfinite(dg_c) and dg_c <= worst_dg:
                worst_dg = dg_c
                worst_nm = comp.name
        return worst_nm

    def _equilibrate_step(
        state: Dict[str, float], tk: float
    ) -> Tuple[Dict[str, float], float, float, Optional[Dict[str, float]], Optional[Dict[str, float]]]:
        """
        Return `(new_state, dn_fu, dg_end, y_inst, y_booked)` where `y_booked` is the exact
        composition depleted from `state` so component mass is conserved identically.
        """
        if sum(state.values()) <= 1.0e-14 * init_tot_moles:
            return dict(state), 0.0, 0.0, None, None
        dg0, nu0, y0_cur = _eval_dg_and_nu(state, tk)
        if not math.isfinite(dg0) or dg0 >= 0.0:
            return dict(state), 0.0, dg0, y0_cur, None

        state_vec = np.array([state[nm] for nm in liquid_model.component_names], dtype=np.float64)
        tot_state = float(np.sum(state_vec))

        # --- Branch A: SolidSolutionPhaseSpec (exact mass-conserving lever-rule / 2-phase equilibrium) ---
        if isinstance(target_solid, SolidSolutionPhaseSpec) and active_sub is not None and sub_n_mat is not None:
            kbt = KB_EV_PER_K * tk
            m_mult = float(active_sub.site_multiplicity)
            n_s_sub = len(active_sub.species)
            om_mat = active_sub.interaction_matrix()
            g_sites = np.array([float(active_sub.site_energies_eV[sp]) for sp in active_sub.species], dtype=np.float64)
            g_base = target_solid.base_gibbs_eV_per_fu(tk)
            res_offs = np.array(
                [
                    _check_finite(active_sub.reservoir_offset_fn(sp, tk), f"reservoir_offset_fn({sp})")
                    if active_sub.reservoir_offset_fn is not None
                    else 0.0
                    for sp in active_sub.species
                ],
                dtype=np.float64,
            )
            ov = open_potential_fn(tk) if open_potential_fn is not None else None
            x0_map = {nm: float(state_vec[i] / tot_state) for i, nm in enumerate(liquid_model.component_names)}
            mu_open = liquid_model._evaluate_open_potentials(x0_map, tk, ov)
            eta_mu = (sub_eta_mat.T @ mu_open) if (sub_eta_mat is not None and mu_open.size) else np.zeros(n_s_sub)

            def _solid_chem_pots(y_v: np.ndarray) -> Tuple[float, np.ndarray]:
                y_s = np.maximum(1.0e-300, y_v)
                om_y = om_mat @ y_v
                g_ex = 0.5 * float(np.dot(y_v, om_y))
                f_sub = float(np.dot(y_v, g_sites) + kbt * np.dot(y_v, np.log(y_s)) + g_ex)
                g_fu = g_base + m_mult * f_sub
                mu_ex = om_y - g_ex
                mu_s = g_base + m_mult * (g_sites + kbt * np.log(y_s) + mu_ex) - eta_mu - m_mult * res_offs
                return g_fu, mu_s

            # 1) Check exact below-solidus complete solidification when state lies in cone(sub_n_mat)
            dn_full_vec, _, rank_n, _ = np.linalg.lstsq(sub_n_mat, state_vec, rcond=1.0e-12)
            if (
                rank_n == n_s_sub
                and float(np.max(np.abs(sub_n_mat @ dn_full_vec - state_vec))) <= 1.0e-10 * tot_state
                and bool(np.all(dn_full_vec >= -1.0e-12 * tot_state))
            ):
                dn_full_vec = np.maximum(0.0, dn_full_vec)
                dn_full_tot = float(np.sum(dn_full_vec))
                if dn_full_tot > 1.0e-15 * tot_state:
                    y_full = dn_full_vec / dn_full_tot
                    g_sol_full, mu_sol_full = _solid_chem_pots(y_full)
                    g_liq_init = tot_state * liquid_model.gibbs_eV_per_mol(state_vec / tot_state, tk) - float(
                        np.dot(dn_full_vec, eta_mu + m_mult * res_offs)
                    )
                    # Test solidus: check if any liquid droplet x supported on PRESENT components (state_vec > 0)
                    # can have lower Gibbs energy than mu_sol_full.
                    # Formulation in shift-invariant excess potentials delta_mu = mu_liq - g0_liq so
                    # per-element reference-energy shifts g_i -> g_i + sum_e nu_{i,e} c_e cancel identically:
                    #   min_{delta_mu: A_p @ delta_mu = r_sol} sum_{m in present} exp((delta_mu_m - mu_ex_m) / kBT) <= 1.
                    if dn_full_tot * g_sol_full <= g_liq_init + 1.0e-12:
                        try:
                            pres_idx = [i for i in range(n_m) if state_vec[i] > 0.0]
                            if pres_idx:
                                g0_liq_all = np.array(
                                    [em.pure_liquid_gibbs_eV(tk) for em in liquid_model.endmembers], dtype=np.float64
                                )
                                a_p = sub_n_mat[pres_idx, :].T  # (n_s_sub, n_pres)
                                g0_p = g0_liq_all[pres_idx]
                                r_sol = mu_sol_full - a_p @ g0_p

                                def _min_droplet_activity(rhs_v: np.ndarray) -> Tuple[float, np.ndarray]:
                                    d0, _, _, _ = np.linalg.lstsq(a_p, rhs_v, rcond=1.0e-12)
                                    if float(np.max(np.abs(a_p @ d0 - rhs_v))) > 1.0e-7 * max(1.0, float(np.max(np.abs(rhs_v)))):
                                        return math.inf, np.zeros(len(pres_idx), dtype=np.float64)
                                    _, sv_a, vt_a = np.linalg.svd(a_p, full_matrices=True)
                                    tol_a = 1.0e-12 * max(1.0, float(sv_a[0]) if sv_a.size else 1.0)
                                    rank_a = int(np.sum(sv_a > tol_a))
                                    null_a = vt_a[rank_a:, :].T  # (n_pres, n_null)
                                    d_cur = d0.copy()
                                    if null_a.shape[1] > 0:
                                        z_cur = np.zeros(null_a.shape[1], dtype=np.float64)
                                        for _ in range(30):
                                            u = np.clip((d0 + null_a @ z_cur) / kbt, -500.0, 500.0)
                                            u_max = float(np.max(u))
                                            w = np.exp(u - u_max)
                                            sw = float(np.sum(w))
                                            p = w / max(1.0e-300, sw)
                                            grad = null_a.T @ p
                                            if float(np.linalg.norm(grad)) < 1.0e-12:
                                                break
                                            # Hessian of log(sum exp(u)) w.r.t. z / kbt
                                            p_n = null_a * p[:, None]
                                            hess = null_a.T @ p_n - np.outer(grad, grad)
                                            try:
                                                dz = -kbt * np.linalg.solve(
                                                    hess + 1.0e-12 * np.eye(null_a.shape[1]), grad
                                                )
                                            except np.linalg.LinAlgError:
                                                dz = -kbt * np.linalg.lstsq(hess, grad, rcond=1.0e-12)[0]
                                            phi0 = u_max + math.log(max(1.0e-300, sw))
                                            alpha = 1.0
                                            for _ls in range(15):
                                                z_try = z_cur + alpha * dz
                                                u_t = np.clip((d0 + null_a @ z_try) / kbt, -500.0, 500.0)
                                                um_t = float(np.max(u_t))
                                                phi_t = um_t + math.log(max(1.0e-300, float(np.sum(np.exp(u_t - um_t)))))
                                                if phi_t < phi0 + 1.0e-14:
                                                    z_cur = z_try
                                                    break
                                                alpha *= 0.5
                                            else:
                                                break
                                        d_cur = d0 + null_a @ z_cur
                                    x_p = np.exp(np.clip(d_cur / kbt, -500.0, 500.0))
                                    return float(np.sum(x_p)), x_p

                                s_drop, x_drop_p = _min_droplet_activity(r_sol)
                                if liquid_model.binary_terms and s_drop > 0.0 and math.isfinite(s_drop):
                                    x_full_d = np.zeros(n_m, dtype=np.float64)
                                    x_full_d[pres_idx] = x_drop_p / s_drop
                                    for _ in range(15):
                                        _, mu_ex_d = liquid_model.excess_gibbs_and_potentials_eV(x_full_d, tk)
                                        r_adj = mu_sol_full - a_p @ (g0_p + mu_ex_d[pres_idx])
                                        s_try, x_try_p = _min_droplet_activity(r_adj)
                                        s_drop = s_try
                                        if s_drop <= 0.0 or not math.isfinite(s_drop):
                                            break
                                        x_new_d = np.zeros(n_m, dtype=np.float64)
                                        x_new_d[pres_idx] = x_try_p / s_drop
                                        x_full_d = 0.5 * x_full_d + 0.5 * x_new_d
                                if s_drop <= 1.0 + 1.0e-9:
                                    y_full_dict = {sp: float(y_full[i]) for i, sp in enumerate(active_sub.species)}
                                    st_zero = {nm: 0.0 for nm in liquid_model.component_names}
                                    return st_zero, dn_full_tot, 0.0, y_full_dict, y_full_dict
                        except np.linalg.LinAlgError:
                            pass

            # 2) Two-phase coexistence: direct multi-start minimization of exact total 2-phase Gibbs energy
            #    F_2ph(n_sol) = G_liq(state - N @ n_sol, T) + G_sol(n_sol, T) - n_sol . (eta_mu + m*res_offs)
            #    restricted to melt components actually present (state_vec > 0) and active sublattice species.
            present_m = state_vec > 0.0
            act_s = [
                s_i
                for s_i in range(n_s_sub)
                if all(state_vec[m_i] > 0.0 for m_i in range(n_m) if sub_n_mat[m_i, s_i] > 1.0e-12)
            ]
            if not act_s:
                return dict(state), 0.0, dg0, y0_cur, None

            n_act_s = len(act_s)
            n_sub_act = sub_n_mat[:, act_s]  # (n_m, n_act_s)

            # Upper bound on total dn over active sublattice species
            dn_ub_list = []
            for m_i in range(n_m):
                if not present_m[m_i]:
                    continue
                min_pos = [float(n_sub_act[m_i, a]) for a in range(n_act_s) if n_sub_act[m_i, a] > 1.0e-12]
                if len(min_pos) == n_act_s:
                    dn_ub_list.append(state_vec[m_i] / min(min_pos))
            spanned_m = [m_i for m_i in range(n_m) if present_m[m_i] and np.any(n_sub_act[m_i, :] > 1.0e-12)]
            if spanned_m:
                min_col_sum = min(float(np.sum(n_sub_act[spanned_m, a])) for a in range(n_act_s))
                if min_col_sum > 1.0e-12:
                    dn_ub_list.append(float(np.sum(state_vec[spanned_m])) / min_col_sum)
            if not dn_ub_list:
                return dict(state), 0.0, dg0, y0_cur, None
            dn_max = 0.999999 * min(dn_ub_list)
            if dn_max <= 1.0e-15 * tot_state:
                return dict(state), 0.0, dg0, y0_cur, None

            def _eval_2ph(n_sol_a: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
                """Return (F_2ph, grad_n_sol_a, n_rem, y_full) or (inf, ...) if infeasible."""
                if np.any(n_sol_a <= 0.0):
                    return math.inf, np.zeros(n_act_s), state_vec, np.zeros(n_s_sub)
                dn_v = float(np.sum(n_sol_a))
                n_rem = state_vec - n_sub_act @ n_sol_a
                if float(np.min(n_rem[present_m])) <= 1.0e-15 * tot_state:
                    return math.inf, np.zeros(n_act_s), n_rem, np.zeros(n_s_sub)
                n_rem = np.where(present_m, n_rem, 0.0)
                tot_rem = float(np.sum(n_rem))
                if tot_rem <= 1.0e-15 * tot_state:
                    return math.inf, np.zeros(n_act_s), n_rem, np.zeros(n_s_sub)
                x_rem = n_rem / tot_rem
                y_full = np.zeros(n_s_sub, dtype=np.float64)
                for a_i, s_i in enumerate(act_s):
                    y_full[s_i] = n_sol_a[a_i] / dn_v
                g_sol_v, mu_sol_full = _solid_chem_pots(y_full)
                n_sol_full = dn_v * y_full
                g_liq_v = tot_rem * liquid_model.gibbs_eV_per_mol(x_rem, tk)
                f_val = float(g_liq_v + dn_v * g_sol_v - np.dot(n_sol_full, eta_mu + m_mult * res_offs))

                mu_liq_map = liquid_model.chemical_potentials_eV(x_rem, tk)
                mu_liq_vec = np.array(
                    [mu_liq_map[nm] if present_m[m_i] else 0.0 for m_i, nm in enumerate(liquid_model.component_names)],
                    dtype=np.float64,
                )
                grad_a = np.empty(n_act_s, dtype=np.float64)
                for a_i, s_i in enumerate(act_s):
                    grad_a[a_i] = float(mu_sol_full[s_i] - np.dot(n_sub_act[:, a_i], mu_liq_vec))
                return f_val, grad_a, n_rem, y_full

            # Single active species: exact 1D bisection on grad[0] = dg(n_sol) == 0
            if n_act_s == 1:
                lo_1, hi_1 = 0.0, dn_max
                f_hi, g_hi, rem_hi, y_hi = _eval_2ph(np.array([hi_1]))
                if math.isfinite(f_hi) and g_hi[0] < 0.0:
                    st_f = {nm: float(max(0.0, rem_hi[i])) for i, nm in enumerate(liquid_model.component_names)}
                    y_dict = {sp: float(y_hi[i]) for i, sp in enumerate(active_sub.species)}
                    return st_f, hi_1, float(g_hi[0]), y_dict, y_dict
                for _ in range(56):
                    mid_1 = 0.5 * (lo_1 + hi_1)
                    f_m, g_m, rem_m, y_m = _eval_2ph(np.array([mid_1]))
                    if not math.isfinite(f_m) or g_m[0] >= 0.0:
                        hi_1 = mid_1
                    else:
                        lo_1 = mid_1
                    if (hi_1 - lo_1) <= 1.0e-12 * dn_max:
                        break
                dn_sol = 0.5 * (lo_1 + hi_1)
                _, g_s, rem_s, y_s = _eval_2ph(np.array([dn_sol]))
                st_f = {nm: float(max(0.0, rem_s[i])) for i, nm in enumerate(liquid_model.component_names)}
                y_dict = {sp: float(y_s[i]) for i, sp in enumerate(active_sub.species)}
                return st_f, dn_sol, float(g_s[0]), y_dict, y_dict

            def _newton_2ph_from_seed(n_seed: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
                # Project seed strictly inside feasible domain
                n_cur = np.maximum(1.0e-14 * dn_max, n_seed.copy())
                for _ in range(20):
                    rem_t = state_vec - n_sub_act @ n_cur
                    if float(np.min(rem_t[present_m])) > 1.0e-12 * tot_state:
                        break
                    n_cur *= 0.5
                f_cur, g_cur, rem_cur, y_cur_v = _eval_2ph(n_cur)
                if not math.isfinite(f_cur):
                    return math.inf, n_cur, rem_cur, y_cur_v, math.inf

                for _it in range(80):
                    g_norm = float(np.max(np.abs(g_cur)))
                    if g_norm <= 1.0e-11:
                        break
                    # Central-difference Hessian in log-space u = log(n_cur) (n_act_s <= ~6, tiny!)
                    u_cur = np.log(n_cur)
                    g_u = n_cur * g_cur
                    h_u = np.zeros((n_act_s, n_act_s), dtype=np.float64)
                    eps_u = 1.0e-6
                    fd_ok = True
                    for j in range(n_act_s):
                        u_p = u_cur.copy()
                        u_m = u_cur.copy()
                        u_p[j] += eps_u
                        u_m[j] -= eps_u
                        fp, gp, _, _ = _eval_2ph(np.exp(u_p))
                        fm, gm, _, _ = _eval_2ph(np.exp(u_m))
                        if math.isfinite(fp) and math.isfinite(fm):
                            h_u[:, j] = (np.exp(u_p) * gp - np.exp(u_m) * gm) / (2.0 * eps_u)
                        else:
                            fd_ok = False
                            break
                    if fd_ok:
                        h_u = 0.5 * (h_u + h_u.T)
                        ev, evec = np.linalg.eigh(h_u)
                        ev_scale = max(1.0e-12, float(np.max(np.abs(ev))))
                        ev_reg = np.maximum(ev, max(1.0e-8 * ev_scale, 1.0e-12))
                        du = -(evec @ ((evec.T @ g_u) / ev_reg))
                    else:
                        du = -g_u / max(1.0e-12, float(np.linalg.norm(g_u)))

                    max_du = float(np.max(np.abs(du)))
                    if max_du > 3.0:
                        du = du * (3.0 / max_du)
                    slope = float(np.dot(g_u, du))
                    if slope >= 0.0:
                        du = -g_u / max(1.0e-12, float(np.linalg.norm(g_u)))
                        slope = float(np.dot(g_u, du))

                    alpha = 1.0
                    accepted = False
                    for _ls in range(35):
                        n_try = np.exp(np.clip(u_cur + alpha * du, -650.0, 50.0))
                        f_try, g_try, rem_try, y_try = _eval_2ph(n_try)
                        if math.isfinite(f_try) and (f_try <= f_cur + 1.0e-4 * alpha * slope or (f_try < f_cur and alpha < 1.0e-6)):
                            n_cur, f_cur, g_cur, rem_cur, y_cur_v = n_try, f_try, g_try, rem_try, y_try
                            accepted = True
                            break
                        alpha *= 0.5
                    if not accepted:
                        break
                return f_cur, n_cur, rem_cur, y_cur_v, float(np.max(np.abs(g_cur)))

            # Build multi-start seeds covering interior + miscibility-gap corners
            y0_act = np.array([y0_cur[active_sub.species[s_i]] for s_i in act_s], dtype=np.float64) if y0_cur else np.full(n_act_s, 1.0 / n_act_s)
            y0_act = np.maximum(1.0e-6, y0_act)
            y0_act /= float(np.sum(y0_act))
            y_seeds: List[np.ndarray] = [y0_act, np.full(n_act_s, 1.0 / n_act_s, dtype=np.float64)]
            for a_i in range(n_act_s):
                yc = np.full(n_act_s, 0.02 / max(1, n_act_s - 1), dtype=np.float64)
                yc[a_i] = 0.98
                y_seeds.append(yc)

            best_f = math.inf
            best_dn = 0.0
            best_rem = state_vec.copy()
            best_y = np.zeros(n_s_sub, dtype=np.float64)
            best_dg = dg0

            for ys in y_seeds:
                for frac in (0.15, 0.55, 0.85):
                    f_c, n_c, rem_c, y_c, g_res = _newton_2ph_from_seed((frac * dn_max) * ys)
                    if not math.isfinite(f_c) or f_c >= best_f - 1.0e-12:
                        continue
                    st_c = {nm: float(max(0.0, rem_c[i])) for i, nm in enumerate(liquid_model.component_names)}
                    dg_chk, _ = liquid_model.solid_solution_driving_force_and_composition(
                        target_solid, st_c, tk, open_potential_overrides_eV=ov
                    )
                    # Prefer globally stable 2-phase equilibria (dg_chk >= -1e-4) with lowest F_2ph
                    if math.isfinite(dg_chk) and dg_chk >= -1.0e-4:
                        best_f = f_c
                        best_dn = float(np.sum(n_c))
                        best_rem = rem_c
                        best_y = y_c
                        best_dg = float(dg_chk)
                    elif best_dn == 0.0 and g_res < 1.0e-6:
                        best_f = f_c
                        best_dn = float(np.sum(n_c))
                        best_rem = rem_c
                        best_y = y_c
                        best_dg = float(dg_chk) if math.isfinite(dg_chk) else g_res

            st_f = {nm: float(max(0.0, best_rem[i])) for i, nm in enumerate(liquid_model.component_names)}
            y_dict = {sp: float(best_y[i]) for i, sp in enumerate(active_sub.species)}
            return st_f, best_dn, float(best_dg), y_dict, y_dict

        # --- Branch B: Line-compound SolidPhaseSpec (with or without trace sublattice partitioning) ---
        if active_sub is not None and sub_n_mat is not None:
            # Adaptive RK2 Rayleigh depletion so k > 1 trace dopant exhaustion never halts host crystallization
            st_cur = dict(state)
            dn_tot = 0.0
            booked_sp = {sp: 0.0 for sp in active_sub.species}
            dg_cur, nu_cur, y_cur_b = dg0, nu0, y0_cur
            for _step_b in range(2000):
                if not math.isfinite(dg_cur) or dg_cur >= -1.0e-10:
                    break
                # Cleanly clamp ultra-depleted trace components (< 1e-13 * tot_state)
                for nm in liquid_model.component_names:
                    if 0.0 < st_cur[nm] < 1.0e-13 * tot_state:
                        st_cur[nm] = 0.0
                dg_cur, nu_cur, y_cur_b = _eval_dg_and_nu(st_cur, tk)
                if not math.isfinite(dg_cur) or dg_cur >= -1.0e-10 or y_cur_b is None:
                    break
                nu_sum = max(1.0e-12, float(np.sum(nu_cur)))
                d_dn = 0.05 * tot_state / nu_sum
                # Strict element/component non-negativity cap: NEVER exceed available moles of ANY consumed component
                hard_caps_b = [
                    st_cur[nm] / float(nu_cur[i])
                    for i, nm in enumerate(liquid_model.component_names)
                    if float(nu_cur[i]) > 1.0e-12
                ]
                if not hard_caps_b:
                    break
                max_feasible_cur = min(hard_caps_b)
                if max_feasible_cur <= 1.0e-15 * tot_state:
                    break
                d_dn = min(d_dn, 0.999999 * max_feasible_cur)
                major_caps_b = [
                    0.25 * st_cur[nm] / float(nu_cur[i])
                    for i, nm in enumerate(liquid_model.component_names)
                    if st_cur[nm] > 1.0e-9 * tot_state and float(nu_cur[i]) > 1.0e-12
                ]
                if major_caps_b:
                    d_dn = min(d_dn, min(major_caps_b))
                if d_dn <= 1.0e-15 * tot_state:
                    break

                def _st_sub(base_st: Dict[str, float], step_dn: float, nu_v: np.ndarray) -> Dict[str, float]:
                    out_s = dict(base_st)
                    for i, nm in enumerate(liquid_model.component_names):
                        nv = float(nu_v[i])
                        if nv != 0.0:
                            out_s[nm] = max(0.0, out_s[nm] - step_dn * nv)
                    return out_s

                st_half = _st_sub(st_cur, 0.5 * d_dn, nu_cur)
                _, nu_mid, y_mid = _eval_dg_and_nu(st_half, tk)
                if y_mid is None:
                    nu_mid, y_mid = nu_cur, y_cur_b
                # Re-enforce non-negativity against midpoint stoichiometry nu_mid
                hard_caps_mid = [
                    st_cur[nm] / float(nu_mid[i])
                    for i, nm in enumerate(liquid_model.component_names)
                    if float(nu_mid[i]) > 1.0e-12
                ]
                if not hard_caps_mid:
                    break
                max_feasible_mid = min(hard_caps_mid)
                if max_feasible_mid <= 1.0e-15 * tot_state:
                    break
                d_dn = min(d_dn, 0.999999 * max_feasible_mid)
                st_next = _st_sub(st_cur, d_dn, nu_mid)
                dg_next, _, y_next = _eval_dg_and_nu(st_next, tk)
                if math.isfinite(dg_next) and dg_next >= 0.0:
                    lo_b, hi_b = 0.0, d_dn
                    for _ in range(32):
                        mid_b = 0.5 * (lo_b + hi_b)
                        dg_m, _, _ = _eval_dg_and_nu(_st_sub(st_cur, mid_b, nu_mid), tk)
                        if math.isfinite(dg_m) and dg_m >= 0.0:
                            hi_b = mid_b
                        else:
                            lo_b = mid_b
                    d_final = 0.5 * (lo_b + hi_b)
                    st_cur = _st_sub(st_cur, d_final, nu_mid)
                    dn_tot += d_final
                    for sp in active_sub.species:
                        booked_sp[sp] += d_final * float(y_mid[sp])
                    dg_cur, _, y_cur_b = _eval_dg_and_nu(st_cur, tk)
                    break
                st_cur = st_next
                dn_tot += d_dn
                for sp in active_sub.species:
                    booked_sp[sp] += d_dn * float(y_mid[sp])
                dg_cur, y_cur_b = dg_next, y_next

            if dn_tot > 0.0:
                y_book = {sp: float(booked_sp[sp] / dn_tot) for sp in active_sub.species}
            else:
                y_book = None
            return st_cur, float(dn_tot), float(dg_cur), y_cur_b, y_book

        max_dn_list = [
            state[nm] / float(nu0[i])
            for i, nm in enumerate(liquid_model.component_names)
            if float(nu0[i]) > 1.0e-12
        ]
        if not max_dn_list:
            return dict(state), 0.0, dg0, y0_cur, None
        dn_hi = 0.999999 * min(max_dn_list)
        if dn_hi <= 1.0e-15 * tot_state:
            return dict(state), 0.0, dg0, y0_cur, None

        def _state_after(dn: float, nu_use: np.ndarray) -> Dict[str, float]:
            st = dict(state)
            for i, nm in enumerate(liquid_model.component_names):
                nu_i = float(nu_use[i])
                if nu_i != 0.0:
                    st[nm] = max(0.0, st[nm] - dn * nu_i)
            return st

        # Scan upward to find first root dg == 0
        lo, hi = 0.0, dn_hi
        bracketed = False
        for frac in (0.01, 0.05, 0.15, 0.35, 0.65, 1.0):
            cand = frac * dn_hi
            dg_c, _, _ = _eval_dg_and_nu(_state_after(cand, nu0), tk)
            if math.isfinite(dg_c) and dg_c >= 0.0:
                hi = cand
                bracketed = True
                break
            lo = cand

        if not bracketed:
            st_f = _state_after(dn_hi, nu0)
            dg_f, _, y_f = _eval_dg_and_nu(st_f, tk)
            return st_f, dn_hi, dg_f, y_f, y0_cur

        for _ in range(48):
            mid = 0.5 * (lo + hi)
            dg_m, _, _ = _eval_dg_and_nu(_state_after(mid, nu0), tk)
            if abs(dg_m) <= 1.0e-12 or (hi - lo) <= 1.0e-11 * dn_hi:
                lo = hi = mid
                break
            if dg_m < 0.0:
                lo = mid
            else:
                hi = mid
        dn_sol = 0.5 * (lo + hi)
        st_f = _state_after(dn_sol, nu0)
        dg_f, _, y_f = _eval_dg_and_nu(st_f, tk)
        return st_f, dn_sol, dg_f, y_f, y0_cur

    cum_fu = 0.0
    onset_idx: Optional[int] = None
    onset_t: Optional[float] = None
    cop_t: Optional[float] = None
    cop_phase: Optional[str] = None
    max_drift = 0.0
    steps_out: List[FluxGrowthTrajectoryStep] = []

    # Initial state at k=0 (equilibrate if already supersaturated at t=0)
    n_liq, dn0, dg0, y_cur, y_book0 = _equilibrate_step(n_liq, temps[0])
    if dn0 > 0.0:
        cum_fu += dn0
        onset_idx = 0
        onset_t = temps[0]
        if active_sub is not None and y_book0 is not None and cum_sp_moles is not None:
            y_first = dict(y_book0)
            for sp in active_sub.species:
                cum_sp_moles[sp] += float(active_sub.site_multiplicity) * y_book0[sp] * dn0
    comp0 = _check_competitor(n_liq, temps[0])
    if comp0 is not None:
        cop_t, cop_phase = temps[0], comp0
    tot0 = float(sum(n_liq.values()))
    steps_out.append(
        FluxGrowthTrajectoryStep(
            temperature_K=temps[0],
            cumulative_crystallized_fu=float(cum_fu),
            remaining_liquid_moles=float(tot0),
            melt_mole_fractions={
                nm: float(n_liq[nm] / tot0) if tot0 > 1.0e-300 else 0.0 for nm in liquid_model.component_names
            },
            driving_force_eV_per_fu=float(dg0),
            is_saturated=bool(tot0 > 0.0 and math.isfinite(dg0) and abs(dg0) <= 1.0e-4),
            instantaneous_site_fractions=y_cur,
            cumulative_site_fractions=(dict(y_book0) if (y_book0 is not None and cum_fu > 0.0) else None),
            coprecipitating_competitor=comp0,
        )
    )

    sub_n = max(1, int(n_substeps))
    for k in range(1, len(temps)):
        t_a, t_b = temps[k - 1], temps[k]
        devap_sub = {nm: (vals[k] - vals[k - 1]) / float(sub_n) for nm, vals in evap_sched.items()}
        dg_end = dg0
        comp_k: Optional[str] = None
        for s_idx in range(sub_n):
            tk_s = t_a + (t_b - t_a) * (s_idx + 1) / float(sub_n)
            for nm_e, de_v in devap_sub.items():
                if de_v > n_liq[nm_e] + 1.0e-12 * max(n_liq[nm_e], init_tot_moles):
                    raise ValueError(
                        f"Evaporation schedule + crystallization exhausted liquid component {nm_e!r} "
                        f"(requested {de_v:.4e} mol, only {n_liq[nm_e]:.4e} mol remaining at T={tk_s:.2f} K)."
                    )
                n_liq[nm_e] = max(0.0, n_liq[nm_e] - de_v)
            n_liq, dn_s, dg_end, y_cur_s, y_book_s = _equilibrate_step(n_liq, tk_s)
            if y_cur_s is not None:
                y_cur = y_cur_s
            if dn_s > 0.0:
                cum_fu += dn_s
                if onset_idx is None:
                    onset_idx = k
                    onset_t = tk_s
                if active_sub is not None and y_book_s is not None and cum_sp_moles is not None:
                    if y_first is None:
                        y_first = dict(y_book_s)
                    for sp in active_sub.species:
                        cum_sp_moles[sp] += float(active_sub.site_multiplicity) * y_book_s[sp] * dn_s
                    dr = max(abs(y_book_s[sp] - y_first[sp]) for sp in active_sub.species)
                    if dr > max_drift:
                        max_drift = dr
            comp_s = _check_competitor(n_liq, tk_s)
            if comp_s is not None:
                comp_k = comp_s
                if cop_phase is None:
                    cop_t, cop_phase = tk_s, comp_s

        y_cum_k: Optional[Dict[str, float]] = None
        if active_sub is not None and cum_sp_moles is not None and sum(cum_sp_moles.values()) > 0.0:
            tot_sp = sum(cum_sp_moles.values())
            y_cum_k = {sp: float(cum_sp_moles[sp] / tot_sp) for sp in active_sub.species}

        tot_rem = float(sum(n_liq.values()))
        steps_out.append(
            FluxGrowthTrajectoryStep(
                temperature_K=t_b,
                cumulative_crystallized_fu=float(cum_fu),
                remaining_liquid_moles=float(tot_rem),
                melt_mole_fractions={
                    nm: float(n_liq[nm] / tot_rem) if tot_rem > 1.0e-300 else 0.0 for nm in liquid_model.component_names
                },
                driving_force_eV_per_fu=float(dg_end),
                is_saturated=bool(tot_rem > 0.0 and math.isfinite(dg_end) and abs(dg_end) <= 1.0e-4),
                instantaneous_site_fractions=y_cur,
                cumulative_site_fractions=y_cum_k,
                coprecipitating_competitor=comp_k,
            )
        )

    return FluxGrowthTrajectoryResult(
        target_phase=target_solid.name,
        steps=tuple(steps_out),
        total_crystallized_fu=float(cum_fu),
        nucleation_onset_step_index=onset_idx,
        nucleation_onset_temperature_K=onset_t,
        coprecipitation_temperature_K=cop_t,
        coprecipitating_phase=cop_phase,
        final_cumulative_site_fractions=steps_out[-1].cumulative_site_fractions,
        max_site_fraction_drift=float(max_drift),
    )


# ============================================================================
# 3. 1D Transfer-Matrix Layer-Stacking Intergrowth & Wulff / 2D Step Growth
# ============================================================================


@dataclass(frozen=True)
class LayerStackingMarkovModel:
    """
    1D statistical-mechanical transfer-matrix model for c-axis polytype / intergrowth stacking
    across building blocks `block_names` (e.g. `("SL", "BL", "TL")`):

        E(b_1, ..., b_N) = N_patch * [sum_k g_bulk(b_k) + sum_k J_interface(b_k, b_{k+1})],

    where `block_free_energies_eV` (`g_bulk`) and `interface_energies_eV` (`J_interface`) are
    given per lateral unit cell (`1 x 1` cell area) and `N_patch` is the coherent 2D island /
    step-ledge correlation area in unit cells during layer-by-layer growth.
    """

    block_names: Tuple[str, ...]
    block_thickness_angstrom: Dict[str, float]
    block_free_energies_eV: Dict[str, float]
    interface_energies_eV: Dict[Tuple[str, str], float]

    def __post_init__(self) -> None:
        if len(self.block_names) < 2 or len(set(self.block_names)) != len(self.block_names):
            raise ValueError(f"block_names must contain >= 2 distinct labels, got {self.block_names!r}.")
        b_set = set(self.block_names)
        for b in self.block_names:
            if b not in self.block_thickness_angstrom:
                raise ValueError(f"Missing block_thickness_angstrom for {b!r}.")
            th = _check_finite(self.block_thickness_angstrom[b], f"block_thickness_angstrom[{b!r}]")
            if th <= 0.0:
                raise ValueError(f"Non-positive block_thickness_angstrom for {b!r}.")
            if b not in self.block_free_energies_eV:
                raise ValueError(f"Missing block_free_energies_eV for {b!r}.")
            _check_finite(self.block_free_energies_eV[b], f"block_free_energies_eV[{b!r}]")
        for pair, j_val in self.interface_energies_eV.items():
            if len(pair) != 2 or pair[0] not in b_set or pair[1] not in b_set:
                raise ValueError(f"Invalid interface_energies_eV pair {pair!r} for blocks {self.block_names!r}.")
            _check_finite(j_val, f"interface_energies_eV[{pair!r}]")


@dataclass(frozen=True)
class StackingIntergrowthReport:
    """Exact 1D transfer-matrix stationary block fractions, conditional transitions & coherence."""

    temperature_K: float
    coherent_patch_cells: float
    block_names: Tuple[str, ...]
    stationary_block_fractions: Dict[str, float]
    transition_probabilities: np.ndarray  # P(next=j | current=i), row sums == 1
    pair_frequencies: Dict[Tuple[str, str], float]
    alternating_pair: Tuple[str, str]
    alternating_order_fidelity: float
    parasitic_intergrowth_fraction: float
    mean_coherent_domain_angstrom: float
    raw_row_sum_max_error: float


def evaluate_stacking_intergrowth_markov(
    model: LayerStackingMarkovModel,
    temperature_K: float,
    *,
    coherent_patch_cells: float = 1.0,
    kinetic_undercooling_penalty_eV_per_cell: float = 0.0,
    target_alternating_pair: Optional[Tuple[str, str]] = None,
) -> StackingIntergrowthReport:
    """
    Solve the exact Perron-Frobenius 1D transfer matrix `W_{ij}` for `model` at `temperature_K`.

    `mean_coherent_domain_angstrom` is the exact ergodic Renewal-Reward expected thickness of
    maximal fault-free alternating `(A, B)` domains:
        <L_c> = (pi_A * d_A + pi_B * d_B) / (pi_A * (1 - P(B|A)) + pi_B * (1 - P(A|B))).
    """
    t_k = _check_finite(temperature_K, "temperature_K")
    n_p = _check_finite(coherent_patch_cells, "coherent_patch_cells")
    e_kin = _check_finite(kinetic_undercooling_penalty_eV_per_cell, "kinetic_undercooling_penalty_eV_per_cell")
    if t_k <= 0.0:
        raise ValueError(f"temperature_K must be positive finite, got {temperature_K!r}.")
    if n_p <= 0.0:
        raise ValueError(f"coherent_patch_cells must be positive finite, got {coherent_patch_cells!r}.")
    if e_kin < 0.0:
        raise ValueError("kinetic_undercooling_penalty_eV_per_cell must be non-negative finite.")

    names = model.block_names
    m = len(names)
    beta_eff = 1.0 / (KB_EV_PER_K * t_k + e_kin)

    e_mat = np.zeros((m, m), dtype=np.float64)
    for i, bi in enumerate(names):
        gi = float(model.block_free_energies_eV[bi])
        for j, bj in enumerate(names):
            gj = float(model.block_free_energies_eV[bj])
            j_ij = float(
                model.interface_energies_eV.get(
                    (bi, bj),
                    model.interface_energies_eV.get((bj, bi), 0.0),
                )
            )
            e_mat[i, j] = n_p * (0.5 * gi + j_ij + 0.5 * gj)

    e_shift = float(np.min(e_mat))
    w_mat = np.exp(np.clip(-beta_eff * (e_mat - e_shift), -650.0, 0.0))

    if float(np.max(np.abs(w_mat - w_mat.T))) <= 1.0e-13 * max(1.0, float(np.max(w_mat))):
        evals, evecs = np.linalg.eigh(0.5 * (w_mat + w_mat.T))
        lam0 = float(evals[-1])
        v0 = np.abs(evecs[:, -1])
        l0 = v0.copy()
        r0 = v0.copy()
    else:
        evals_r, evecs_r = np.linalg.eig(w_mat)
        idx_max = int(np.argmax(np.real(evals_r)))
        lam0 = float(np.real(evals_r[idx_max]))
        r0 = np.abs(np.real(evecs_r[:, idx_max]))
        evals_l, evecs_l = np.linalg.eig(w_mat.T)
        idx_l = int(np.argmax(np.real(evals_l)))
        l0 = np.abs(np.real(evecs_l[:, idx_l]))

    norm_lr = float(np.dot(l0, r0))
    stat_vec = (l0 * r0) / norm_lr
    p_trans = (w_mat * r0[None, :]) / np.maximum(1.0e-300, lam0 * r0[:, None])
    raw_row_err = float(np.max(np.abs(np.sum(p_trans, axis=1) - 1.0)))

    pair_freq: Dict[Tuple[str, str], float] = {}
    for i, bi in enumerate(names):
        for j, bj in enumerate(names):
            pair_freq[(bi, bj)] = float(stat_vec[i] * p_trans[i, j])

    alt_pair = target_alternating_pair if target_alternating_pair is not None else (names[0], names[1])
    ia = names.index(alt_pair[0])
    ib = names.index(alt_pair[1])
    fidelity = float(pair_freq[(alt_pair[0], alt_pair[1])] + pair_freq[(alt_pair[1], alt_pair[0])])
    parasitic = float(max(0.0, 1.0 - fidelity))

    # Exact ergodic Renewal-Reward mean thickness of maximal fault-free alternating (A, B) domains
    pi_a = float(stat_vec[ia])
    pi_b = float(stat_vec[ib])
    p_ab = float(p_trans[ia, ib])
    p_ba = float(p_trans[ib, ia])
    da = float(model.block_thickness_angstrom[alt_pair[0]])
    db = float(model.block_thickness_angstrom[alt_pair[1]])
    num_len = pi_a * da + pi_b * db
    den_fault = pi_a * (1.0 - p_ab) + pi_b * (1.0 - p_ba)
    if num_len <= 0.0 or (pi_a + pi_b) <= 0.0:
        mean_domain = 0.0
    elif den_fault <= 1.0e-12 * (pi_a + pi_b):
        mean_domain = 1.0e12
    else:
        mean_domain = num_len / den_fault

    return StackingIntergrowthReport(
        temperature_K=t_k,
        coherent_patch_cells=n_p,
        block_names=names,
        stationary_block_fractions={names[i]: float(stat_vec[i]) for i in range(m)},
        transition_probabilities=p_trans,
        pair_frequencies=pair_freq,
        alternating_pair=alt_pair,
        alternating_order_fidelity=fidelity,
        parasitic_intergrowth_fraction=parasitic,
        mean_coherent_domain_angstrom=float(mean_domain),
        raw_row_sum_max_error=raw_row_err,
    )


@dataclass(frozen=True)
class WulffAnd2DNucleationReport:
    """Equilibrium Wulff plate aspect ratio and 2D pillbox step-nucleation energetics."""

    gamma_basal_eV_per_angstrom2: float
    gamma_lateral_eV_per_angstrom2: float
    equilibrium_plate_aspect_ratio: float
    step_height_angstrom: float
    area_per_fu_angstrom2: float
    supersaturation_eV_per_fu: float
    critical_2d_radius_angstrom: float
    critical_2d_nucleation_barrier_eV: float
    critical_2d_barrier_over_kBT: float
    growth_regime: str


def evaluate_wulff_plate_and_2d_nucleation(
    *,
    gamma_basal_eV_per_angstrom2: float,
    gamma_lateral_eV_per_angstrom2: float,
    step_height_angstrom: float,
    area_per_fu_angstrom2: float,
    supersaturation_eV_per_fu: float,
    temperature_K: float,
) -> WulffAnd2DNucleationReport:
    """
    Evaluate equilibrium Wulff plate aspect ratio `L_inplane / L_c = gamma_lateral / gamma_basal`
    and 2D circular pillbox terrace nucleation radius & barrier on the basal facet:

        Delta G_2D(r) = 2 * pi * r * h * gamma_lateral - (pi * r^2 / A_fu) * Delta mu
        => r_c        = h * gamma_lateral * A_fu / Delta mu,
        => Delta G_2D^* = pi * (h * gamma_lateral)^2 * A_fu / Delta mu.
    """
    gb = _check_finite(gamma_basal_eV_per_angstrom2, "gamma_basal_eV_per_angstrom2")
    gl = _check_finite(gamma_lateral_eV_per_angstrom2, "gamma_lateral_eV_per_angstrom2")
    h_s = _check_finite(step_height_angstrom, "step_height_angstrom")
    a_fu = _check_finite(area_per_fu_angstrom2, "area_per_fu_angstrom2")
    dmu = _check_finite(supersaturation_eV_per_fu, "supersaturation_eV_per_fu")
    t_k = _check_finite(temperature_K, "temperature_K")

    if gb <= 0.0 or gl <= 0.0 or h_s <= 0.0 or a_fu <= 0.0 or dmu <= 0.0 or t_k <= 0.0:
        raise ValueError("All Wulff and 2D nucleation inputs must be strictly positive finite.")

    aspect = gl / gb
    rc = h_s * gl * a_fu / dmu
    dg_star = math.pi * ((h_s * gl) ** 2) * a_fu / dmu
    beta_dg = dg_star / (KB_EV_PER_K * t_k)
    if beta_dg > 40.0:
        regime = "spiral_dislocation_controlled"
    elif beta_dg >= 3.0:
        regime = "birth_and_spread_2d_layer_by_layer"
    else:
        regime = "kinetic_rough_multilayer"

    return WulffAnd2DNucleationReport(
        gamma_basal_eV_per_angstrom2=gb,
        gamma_lateral_eV_per_angstrom2=gl,
        equilibrium_plate_aspect_ratio=float(aspect),
        step_height_angstrom=h_s,
        area_per_fu_angstrom2=a_fu,
        supersaturation_eV_per_fu=dmu,
        critical_2d_radius_angstrom=float(rc),
        critical_2d_nucleation_barrier_eV=float(dg_star),
        critical_2d_barrier_over_kBT=float(beta_dg),
        growth_regime=regime,
    )
