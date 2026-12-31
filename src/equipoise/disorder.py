# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Quenched Bond Disorder, Strong-Disorder RG Random-Singlet State & Inhomogeneous NMR /
Stretched-Exponential `T_1` Diagnostics (`equipoise.disorder`)
=====================================================================================

Implements exact and renormalization-group solvers for quenched bond disorder and
non-magnetic site dilution in quantum magnets, bridging microscopic disorder models
directly to inhomogeneous NMR Knight-shift spectra and stretched-exponential `1 / T_1`
nuclear spin-lattice relaxation:

1. **Dasgupta-Ma-Fisher Strong-Disorder Renormalization Group (`run_dasgupta_ma_sdrg`)**:
   - Log-scale general-XXZ (`0 <= Delta <= 1`) decimation on 1D random-bond spin-`1/2`
     antiferromagnetic chains (`L` up to `4000`, open or even-`L` periodic boundary):
         `\tilde{J}_{eff}^\perp = J_L^\perp J_R^\perp / (\Omega_\perp + \Omega_z)`,
         `\tilde{J}_{eff}^z     = J_L^z J_R^z / (2 \Omega_\perp)`,
     including exact 2nd-order Schrieffer-Wolff ground-state self-energy shifts and
     exact periodic-ring parallel-bond merging (`logaddexp`) without IEEE underflow even
     deep inside Fisher's Infinite-Randomness Fixed Point (`IRFP`, `\Gamma = \ln(\Omega_0/\Omega) >> 100`).
   - Certifies IRFP activated dynamical scaling `\ln(\Omega_0 / \Omega) ~ \sqrt{r}`,
     long-range random-singlet length statistics `P(r) \propto r^{-2}`, and smooth
     4-level XXZ RG-dimer finite-temperature thermodynamics (`\chi(T) ~ [T \ln^2(\Omega_0 / k_B T)]^{-1}`,
     `C(T)`, `S(T)`).
   - Guardrails: deterministically refuses ferromagnetic couplings (`J < 0`, which require
     Westerberg-Furusaki-Sigrist-Lee large-spin cluster RG) and Ising-anisotropic couplings
     (`Delta > 1`) via `SolverRefusalError`, and flags weak-disorder pre-asymptotic regimes.

2. **Exact Quenched-Disorder Many-Body `U(1)_{S^z}` Ensemble (`run_disordered_spin_ensemble`)**:
   - Full-spectrum conserved-`U(1)_{S^z}` exact diagonalization across `N_samples` seeded
     quenched bond-disorder and/or non-magnetic site-dilution vacancy realizations on 1D chains
     and 2D frustrated clusters (`kagome_2d`, `triangular_2d`, `honeycomb_2d`, `P_active <= 12`).
   - Evaluates sample-averaged thermodynamics (`\chi(T), C(T), S(T)`) with Jackknife `1-\sigma`
     uncertainty bars, exact site-resolved uniform linear susceptibilities
     `\chi_{s, i}^{unif}(T) = (g^2 \mu_B^2 / k_B T) \langle S_i^z S_{tot}^z \rangle_{T, 0}`
     satisfying `(1/P) \sum_i \chi_{s, i}^{unif}(T) == \chi_{s, bulk}^{zz}(T)` to `< 10^-13`,
     and exact finite-field local moments `m_{s, i}^z(T, B_0) = g \langle S_i^z \rangle_{T, B_0}`.

3. **Inhomogeneous NMR Line Broadening & Stretched-Exponential `T_1` (`simulate_disordered_nmr_and_stretched_t1`)**:
   - Contrasts peak Knight shift `K_{peak}(T)` against the exact spectral first-moment center of
     gravity `\langle K \rangle(T) == K_{orb} + A_{hf} m_{bulk}(T, B_0) / B_0` (exposing the
     experimental `K_{peak} != \langle K \rangle` trap in random-singlet / valence-bond-glass magnets),
     tracks low-`T` inhomogeneous linewidth broadening `\Delta K_{FWHM}(T)`, computes exact
     inter-sector Lehmann site relaxation rates `{W_{1, s, k}(T, B_0)}`, and fits multi-site
     nuclear recovery `R(t) = N^{-1} \sum_k \exp(-W_{1, k} t) \approx \exp[-(t / T_1^*)^\beta]`
     alongside Johnston's exact first-moment mean relaxation time `\langle T_1 \rangle = (T_1^* / \beta)\Gamma(1/\beta)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .lab import SolverRefusalError
from .plateaus import FrustratedSpin2DModel
from .resonance import get_nuclear_isotope
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MEV_TO_J,
    MEV_TO_MHZ,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    PLANCK_HBAR_J_S,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)

HBAR_MEV_S: float = PLANCK_HBAR_J_S / MEV_TO_J
# Conversion from molar susceptibility [emu / mol] to linear moment per Tesla [mu_B / (ion * T)]
EMU_PER_MOL_TO_MUB_PER_T: float = 1.0e4 / MU_B_PER_ION_TO_EMU_PER_MOL
MAX_EXACT_DISORDER_ENSEMBLE_SITES: int = 12


def _logaddexp_scalar(a: float, b: float) -> float:
    """Overflow/underflow-safe scalar `ln(exp(a) + exp(b))` handling `-inf` cleanly."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi = a if a >= b else b
    lo = b if a >= b else a
    diff = lo - hi
    if diff < -745.0:
        return hi
    return hi + math.log1p(math.exp(diff))


def sample_random_couplings(
    n_bonds: int,
    *,
    j_scale_meV: float = 1.0,
    distribution: str = "uniform_box",
    disorder_delta: float = 0.75,
    power_law_delta: float = 2.0,
    log_width: float | None = None,
    bimodal_prob_high: float = 0.5,
    rng: np.random.Generator | None = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Draws `n_bonds` positive antiferromagnetic bond couplings `J_b > 0` [in `meV`] from one of four
    quenched disorder distributions:
      - `"uniform_box"`: `Uniform(J_0 * (1 - Delta_J), J_0 * (1 + Delta_J))` (`0 <= Delta_J < 1`),
      - `"power_law"`: Fisher singular distribution `P(J) = (1 / (delta * J_0)) * (J / J_0)^{-1 + 1/delta}`
        on `(0, J_0]` (`J = J_0 * U^delta`, `delta > 0`),
      - `"log_uniform"`: `ln(J / J_0) ~ Uniform(-W, +W)` (`W = log_width`, default `2 * Delta_J`),
      - `"bimodal"`: binary bond disorder `J_0 * (1 + Delta_J)` w.p. `p` else `J_0 * (1 - Delta_J)`.
    """
    nb = int(n_bonds)
    if nb < 1:
        raise ValueError(f"n_bonds must be >= 1, got {nb}")
    j0 = float(j_scale_meV)
    if j0 < 0.0:
        msg = f"Refusing negative ferromagnetic coupling scale j_scale_meV={j0:.6g} < 0."
        raise SolverRefusalError(
            msg,
            {"solver": "sample_random_couplings", "eligible": False, "reason": msg, "j_scale_meV": j0},
        )
    if j0 == 0.0:
        return np.zeros(nb, dtype=np.float64)

    gen = np.random.default_rng(int(seed)) if rng is None else rng
    dist = str(distribution).strip().lower()

    if dist in ("clean", "none"):
        return np.full(nb, j0, dtype=np.float64)
    if dist in ("uniform_box", "box", "uniform"):
        dlt = float(disorder_delta)
        if dlt < 0.0 or dlt >= 1.0:
            raise ValueError(
                f"uniform_box disorder_delta must satisfy 0 <= disorder_delta < 1 (got {dlt}); "
                "use distribution='power_law' for gapless singular J -> 0+ tails."
            )
        if dlt == 0.0:
            return np.full(nb, j0, dtype=np.float64)
        return j0 * gen.uniform(1.0 - dlt, 1.0 + dlt, size=nb)
    if dist in ("power_law", "singular", "fisher"):
        p_delta = float(power_law_delta)
        if p_delta <= 0.0:
            raise ValueError(f"power_law_delta must be > 0, got {p_delta}")
        # Sample -ln(U) ~ Exp(1) directly to avoid 1 - U precision loss near 0+
        neg_ln_u = gen.exponential(scale=1.0, size=nb)
        log_ratio = -p_delta * neg_ln_u
        return j0 * np.exp(np.maximum(log_ratio, -690.0))
    if dist in ("log_uniform", "log_box"):
        w = float(2.0 * float(disorder_delta) if log_width is None else log_width)
        if w < 0.0:
            raise ValueError(f"log_width must be >= 0, got {w}")
        if w == 0.0:
            return np.full(nb, j0, dtype=np.float64)
        return j0 * np.exp(gen.uniform(-w, +w, size=nb))
    if dist in ("bimodal", "binary"):
        dlt = float(disorder_delta)
        if dlt < 0.0 or dlt >= 1.0:
            raise ValueError(f"bimodal disorder_delta must satisfy 0 <= disorder_delta < 1, got {dlt}")
        p_hi = float(bimodal_prob_high)
        if not (0.0 <= p_hi <= 1.0):
            raise ValueError(f"bimodal_prob_high must be in [0, 1], got {p_hi}")
        if dlt == 0.0:
            return np.full(nb, j0, dtype=np.float64)
        hi_mask = gen.random(size=nb) < p_hi
        return np.where(hi_mask, j0 * (1.0 + dlt), j0 * (1.0 - dlt))

    raise ValueError(
        f"Unsupported disorder distribution {distribution!r}; expected 'uniform_box', "
        "'power_law', 'log_uniform', 'bimodal', or 'clean'."
    )


# ============================================================================
# 1. Dasgupta-Ma-Fisher 1D Strong-Disorder Renormalization Group (SDRG)
# ============================================================================


@dataclass
class SDRGSingletBond:
    """Metadata for a single random-singlet pair decimated at step `step` of Dasgupta-Ma SDRG."""

    step: int
    site_u: int
    site_v: int
    distance_r: int
    log_omega_perp_meV: float
    log_omega_z_meV: float
    omega_perp_meV: float
    omega_z_meV: float
    singlet_triplet_gap_meV: float
    gamma_log_ratio: float  # Gamma = ln(Omega_0 / Omega_perp) >= 0


@dataclass
class RandomSingletSDRGResult:
    """
    Output of `run_dasgupta_ma_sdrg` on an `L`-site 1D random-bond antiferromagnetic XXZ spin-`1/2` chain.
    """

    n_sites: int
    boundary: str
    distribution: str
    anisotropy_delta: float
    omega0_initial_max_meV: float
    initial_log_j_std: float
    ground_energy_total_meV: float
    ground_energy_per_site_meV: float
    ground_energy_zeroth_order_meV: float
    second_order_self_energy_meV: float
    unscreened_free_spins: int
    singlet_bonds: List[SDRGSingletBond]
    irfp_sqrt_r_slope: float
    irfp_gamma_vs_sqrt_r_corr: float
    mean_singlet_length: float
    max_singlet_length: int
    distance_values: np.ndarray
    distance_probabilities: np.ndarray
    temperatures_K: np.ndarray
    susceptibility_emu_per_mol: np.ndarray
    chi_times_T_emu_K_per_mol: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_over_T_J_per_mol_K2: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    approximation_tier: str = "asymptotic_strong_disorder_rg_irfp"
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "n_sites": self.n_sites,
            "boundary": self.boundary,
            "distribution": self.distribution,
            "anisotropy_delta": self.anisotropy_delta,
            "omega0_initial_max_meV": self.omega0_initial_max_meV,
            "initial_log_j_std": self.initial_log_j_std,
            "ground_energy_total_meV": self.ground_energy_total_meV,
            "ground_energy_per_site_meV": self.ground_energy_per_site_meV,
            "unscreened_free_spins": self.unscreened_free_spins,
            "n_singlets": len(self.singlet_bonds),
            "irfp_sqrt_r_slope": self.irfp_sqrt_r_slope,
            "irfp_gamma_vs_sqrt_r_corr": self.irfp_gamma_vs_sqrt_r_corr,
            "mean_singlet_length": self.mean_singlet_length,
            "max_singlet_length": self.max_singlet_length,
            "distance_values": self.distance_values.tolist(),
            "distance_probabilities": self.distance_probabilities.tolist(),
            "temperatures_K": self.temperatures_K.tolist(),
            "susceptibility_emu_per_mol": self.susceptibility_emu_per_mol.tolist(),
            "chi_times_T_emu_K_per_mol": self.chi_times_T_emu_K_per_mol.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": self.entropy_J_per_mol_K.tolist(),
            "approximation_tier": self.approximation_tier,
            "warnings": list(self.warnings),
        }


def run_dasgupta_ma_sdrg(
    n_sites: int = 120,
    *,
    j_scale: float = 1.0,
    energy_unit: str = "meV",
    anisotropy_delta: float = 1.0,
    distribution: str = "uniform_box",
    disorder_delta: float = 0.75,
    power_law_delta: float = 2.0,
    log_width: float | None = None,
    couplings_perp: Sequence[float] | np.ndarray | None = None,
    couplings_z: Sequence[float] | np.ndarray | None = None,
    boundary: str = "open",
    temperatures_K: Sequence[float] | np.ndarray = (0.08, 0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 20.0, 40.0),
    g_factor: float = 2.0,
    seed: int = 42,
) -> RandomSingletSDRGResult:
    r"""
    Executes the Dasgupta-Ma-Fisher real-space Strong-Disorder Renormalization Group (SDRG)
    on an `L`-site 1D spin-`1/2` antiferromagnetic XXZ chain:

        `H = \sum_b [ J_b^\perp (S_{u_b}^x S_{v_b}^x + S_{u_b}^y S_{v_b}^y) + J_b^z S_{u_b}^z S_{v_b}^z ]`.

    Guardrails:
      - Refuses ferromagnetic couplings (`J_b^\perp <= 0` or `J_b^z < 0`) via `SolverRefusalError`
        (mixed FM/AFM chains form large effective spins under Westerberg-Furusaki-Sigrist-Lee RG).
      - Refuses easy-axis Ising anisotropy (`J_b^z / J_b^\perp > 1`) via `SolverRefusalError`.
      - Refuses odd-length periodic rings (`L` odd with `boundary="periodic"`).
      - Emits `"weak_disorder_pre_asymptotic_sdrg_regime"` warning when `\sigma(\ln J^\perp) < 0.25`.
    """
    bc = "periodic" if str(boundary).strip().lower() in ("periodic", "pbc", "ring", "torus") else "open"
    if couplings_perp is not None:
        j_perp_init = np.asarray(couplings_perp, dtype=np.float64).reshape(-1) * energy_to_mev(1.0, energy_unit)
        if bc == "open":
            l_sites = int(j_perp_init.size) + 1
        else:
            l_sites = int(j_perp_init.size)
        dist_label = "explicit_couplings"
    else:
        l_sites = int(n_sites)
        if l_sites < 2 or l_sites > 4000:
            raise ValueError(f"n_sites must satisfy 2 <= n_sites <= 4000, got {l_sites}")
        n_b0 = l_sites if bc == "periodic" else (l_sites - 1)
        j0_mev = energy_to_mev(float(j_scale), energy_unit)
        j_perp_init = sample_random_couplings(
            n_b0,
            j_scale_meV=j0_mev,
            distribution=distribution,
            disorder_delta=disorder_delta,
            power_law_delta=power_law_delta,
            log_width=log_width,
            seed=seed,
        )
        dist_label = str(distribution).strip().lower()

    if l_sites < 2:
        raise ValueError(f"SDRG requires at least 2 sites, got {l_sites}")
    if bc == "periodic" and (l_sites % 2 != 0 or l_sites < 4):
        msg = (
            f"Refusing Dasgupta-Ma singlet SDRG on periodic ring with n_sites={l_sites}: "
            "periodic random-singlet decimation requires an even ring length L >= 4 (use boundary='open' for odd L)."
        )
        raise SolverRefusalError(
            msg,
            {"solver": "dasgupta_ma_sdrg", "eligible": False, "reason": msg, "n_sites": l_sites, "boundary": bc},
        )

    delta_xxz = float(anisotropy_delta)
    if couplings_z is not None:
        j_z_init = np.asarray(couplings_z, dtype=np.float64).reshape(-1) * energy_to_mev(1.0, energy_unit)
        if j_z_init.size != j_perp_init.size:
            raise ValueError(f"couplings_z size {j_z_init.size} != couplings_perp size {j_perp_init.size}")
    else:
        j_z_init = delta_xxz * j_perp_init

    # Guardrail 1: Refuse ferromagnetic or zero transverse bonds
    if np.any(j_perp_init <= 0.0) or np.any(j_z_init < -1.0e-15):
        min_jp = float(np.min(j_perp_init))
        min_jz = float(np.min(j_z_init))
        msg = (
            f"Refusing Dasgupta-Ma singlet SDRG: detected ferromagnetic / non-positive bond coupling "
            f"(min J_perp = {min_jp:.6g} meV, min J_z = {min_jz:.6g} meV). Ferromagnetic bonds generate "
            "effective S > 1/2 clusters requiring Westerberg-Furusaki-Sigrist-Lee cluster RG."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "dasgupta_ma_sdrg",
                "eligible": False,
                "reason": msg,
                "min_j_perp_meV": min_jp,
                "min_j_z_meV": min_jz,
            },
        )
    j_z_init = np.maximum(0.0, j_z_init)

    # Guardrail 2: Refuse easy-axis Ising anisotropy (J_z / J_perp > 1)
    ratios = j_z_init / j_perp_init
    max_ratio = float(np.max(ratios))
    if max_ratio > 1.0 + 1.0e-9:
        msg = (
            f"Refusing Dasgupta-Ma random-singlet SDRG in easy-axis Ising regime max(J_z / J_perp) = "
            f"{max_ratio:.6f} > 1: planar-to-isotropic 0 <= Delta <= 1 is required for the singlet IRFP."
        )
        raise SolverRefusalError(
            msg,
            {"solver": "dasgupta_ma_sdrg", "eligible": False, "reason": msg, "max_anisotropy_ratio": max_ratio},
        )

    warnings: List[str] = []
    log_jp_init = np.log(j_perp_init)
    init_log_std = float(np.std(log_jp_init))
    if init_log_std < 0.25:
        warnings.append(
            f"weak_disorder_pre_asymptotic_sdrg_regime: initial std(ln J_perp) = {init_log_std:.4f} < 0.25; "
            "greedy singlet decimation has O((J_L/Omega)^2) perturbative error before flowing to the IRFP."
        )

    omega0_mev = float(np.max(j_perp_init))
    log_omega0 = math.log(omega0_mev)

    # Active graph doubly-linked representation in log-coupling variables (never underflows!)
    n_b0 = int(j_perp_init.size)
    site_active = [True] * l_sites
    left_bond = [-1] * l_sites
    right_bond = [-1] * l_sites

    bond_active: List[bool] = []
    bond_u: List[int] = []
    bond_v: List[int] = []
    bond_log_jp: List[float] = []
    bond_log_jz: List[float] = []

    for b in range(n_b0):
        u = b
        v = (b + 1) % l_sites
        bond_active.append(True)
        bond_u.append(u)
        bond_v.append(v)
        bond_log_jp.append(float(log_jp_init[b]))
        bond_log_jz.append(math.log(float(j_z_init[b])) if j_z_init[b] > 0.0 else -math.inf)
        right_bond[u] = b
        left_bond[v] = b

    e0_zeroth_mev = 0.0
    e0_second_mev = 0.0
    singlets: List[SDRGSingletBond] = []
    step_idx = 0

    while True:
        # Locate strongest active bond maximizing log_j_perp (deterministic tie-break by lowest index)
        best_b = -1
        best_log_jp = -math.inf
        for b_idx, is_act in enumerate(bond_active):
            if is_act and bond_log_jp[b_idx] > best_log_jp:
                best_log_jp = bond_log_jp[b_idx]
                best_b = b_idx
        if best_b < 0:
            break

        u = bond_u[best_b]
        v = bond_v[best_b]
        l_om_p = bond_log_jp[best_b]
        l_om_z = bond_log_jz[best_b]
        om_p = math.exp(l_om_p) if l_om_p > -740.0 else 0.0
        om_z = math.exp(l_om_z) if l_om_z > -740.0 else 0.0
        l_om_pz = _logaddexp_scalar(l_om_p, l_om_z)  # ln(Omega_perp + Omega_z)
        gap_st = 0.5 * (om_p + om_z)

        raw_dist = abs(v - u)
        dist_r = min(raw_dist, l_sites - raw_dist) if bc == "periodic" else raw_dist
        gamma_val = max(0.0, log_omega0 - l_om_p)

        singlets.append(
            SDRGSingletBond(
                step=step_idx,
                site_u=int(min(u, v)),
                site_v=int(max(u, v)),
                distance_r=int(dist_r),
                log_omega_perp_meV=l_om_p,
                log_omega_z_meV=l_om_z,
                omega_perp_meV=om_p,
                omega_z_meV=om_z,
                singlet_triplet_gap_meV=gap_st,
                gamma_log_ratio=gamma_val,
            )
        )
        step_idx += 1

        # Bare singlet ground-state energy: -1/2 * Omega_perp - 1/4 * Omega_z
        e0_zeroth_mev += -0.5 * om_p - 0.25 * om_z

        b_left = left_bond[u]
        b_right = right_bond[v]
        bond_active[best_b] = False
        site_active[u] = False
        site_active[v] = False
        left_bond[u] = right_bond[u] = -1
        left_bond[v] = right_bond[v] = -1

        # Guard against 2-site self-loop if b_left == best_b or b_right == best_b
        if b_left == best_b:
            b_left = -1
        if b_right == best_b:
            b_right = -1

        # 2nd-order Schrieffer-Wolff self-energy shifts from flanking bonds:
        #   delta E^{(2)}_side = - (J_side^\perp)^2 / [4 (Omega_\perp + Omega_z)] - (J_side^z)^2 / (16 Omega_\perp)
        for b_side in (b_left, b_right):
            if b_side >= 0 and bond_active[b_side]:
                l_jp_s = bond_log_jp[b_side]
                l_jz_s = bond_log_jz[b_side]
                log_term_p = 2.0 * l_jp_s - math.log(4.0) - l_om_pz
                if log_term_p > -740.0:
                    e0_second_mev -= math.exp(log_term_p)
                if l_jz_s > -math.inf:
                    log_term_z = 2.0 * l_jz_s - math.log(16.0) - l_om_p
                    if log_term_z > -740.0:
                        e0_second_mev -= math.exp(log_term_z)

        has_l = b_left >= 0 and bond_active[b_left]
        has_r = b_right >= 0 and bond_active[b_right]

        if has_l and has_r and b_left != b_right:
            u_far = bond_u[b_left]
            v_far = bond_v[b_right]
            l_jp_l, l_jz_l = bond_log_jp[b_left], bond_log_jz[b_left]
            l_jp_r, l_jz_r = bond_log_jp[b_right], bond_log_jz[b_right]

            bond_active[b_left] = False
            bond_active[b_right] = False

            if u_far != v_far and site_active[u_far] and site_active[v_far]:
                # Mediated effective XXZ bond across decimated singlet:
                #   J_eff^\perp = J_L^\perp J_R^\perp / (Omega_\perp + Omega_z)
                #   J_eff^z     = J_L^z J_R^z / (2 Omega_\perp)
                new_l_jp = l_jp_l + l_jp_r - l_om_pz
                if l_jz_l > -math.inf and l_jz_r > -math.inf:
                    new_l_jz = l_jz_l + l_jz_r - math.log(2.0) - l_om_p
                else:
                    new_l_jz = -math.inf

                # Check if periodic wrap-around already has a direct bond between u_far and v_far!
                existing_wrap = left_bond[u_far]
                if (
                    existing_wrap >= 0
                    and bond_active[existing_wrap]
                    and bond_u[existing_wrap] == v_far
                    and bond_v[existing_wrap] == u_far
                ):
                    # Merge parallel bonds on final 2-site periodic closure: J_tot = J_wrap + J_med
                    bond_log_jp[existing_wrap] = _logaddexp_scalar(bond_log_jp[existing_wrap], new_l_jp)
                    bond_log_jz[existing_wrap] = _logaddexp_scalar(bond_log_jz[existing_wrap], new_l_jz)
                    right_bond[u_far] = -1
                    left_bond[v_far] = -1
                else:
                    new_id = len(bond_active)
                    bond_active.append(True)
                    bond_u.append(u_far)
                    bond_v.append(v_far)
                    bond_log_jp.append(new_l_jp)
                    bond_log_jz.append(new_l_jz)
                    right_bond[u_far] = new_id
                    left_bond[v_far] = new_id
        else:
            # Open-end decimation: simply detach surviving outer site
            if has_l:
                u_far = bond_u[b_left]
                bond_active[b_left] = False
                if site_active[u_far] and right_bond[u_far] == b_left:
                    right_bond[u_far] = -1
            if has_r:
                v_far = bond_v[b_right]
                bond_active[b_right] = False
                if site_active[v_far] and left_bond[v_far] == b_right:
                    left_bond[v_far] = -1

    n_free = sum(1 for a in site_active if a)
    e0_tot = e0_zeroth_mev + e0_second_mev

    # Singlet length statistics & Fisher IRFP tunneling scaling Gamma = ln(Omega_0 / Omega) ~ sqrt(r)
    dists = np.array([sb.distance_r for sb in singlets], dtype=np.float64)
    gammas = np.array([sb.gamma_log_ratio for sb in singlets], dtype=np.float64)
    if dists.size >= 2 and float(np.std(np.sqrt(dists))) > 1.0e-12 and float(np.std(gammas)) > 1.0e-12:
        sq_r = np.sqrt(dists)
        slope_irfp = float(np.cov(sq_r, gammas, ddof=0)[0, 1] / np.var(sq_r))
        corr_irfp = float(np.corrcoef(sq_r, gammas)[0, 1])
    else:
        slope_irfp = 0.0
        corr_irfp = 0.0

    uniq_r, counts_r = np.unique(dists.astype(np.int64), return_counts=True)
    probs_r = counts_r.astype(np.float64) / max(1, counts_r.sum())

    # Smooth 4-level XXZ RG-dimer finite-temperature thermodynamics
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if np.any(t_arr <= 0.0):
        raise ValueError("temperatures_K must be strictly positive.")
    kbt = KB_MEV_PER_K * t_arr  # (n_T,)

    # Each decimated XXZ dimer has 4 levels relative to |s> (Sz = 0):
    #   e_0 = 0 (Sz=0), e_t0 = Omega_perp (Sz=0), e_t+ = (Omega_perp + Omega_z)/2 (Sz=+1), e_t- = (Omega_perp + Omega_z)/2 (Sz=-1).
    log_om_p_arr = np.array([sb.log_omega_perp_meV for sb in singlets], dtype=np.float64)
    log_om_pz_arr = np.array(
        [_logaddexp_scalar(sb.log_omega_perp_meV, sb.log_omega_z_meV) for sb in singlets], dtype=np.float64
    )
    # Convert safely to linear energies (values < exp(-740) == 0 at any physically reachable T >= 1e-300 K!)
    e_t0 = np.where(log_om_p_arr > -740.0, np.exp(np.maximum(log_om_p_arr, -740.0)), 0.0)  # (N_d,)
    e_tpm = np.where(
        log_om_pz_arr - math.log(2.0) > -740.0,
        np.exp(np.maximum(log_om_pz_arr - math.log(2.0), -740.0)),
        0.0,
    )  # (N_d,)

    # Broadcast over (n_T, N_d)
    x_t0 = np.minimum(700.0, e_t0[None, :] / kbt[:, None])
    x_tpm = np.minimum(700.0, e_tpm[None, :] / kbt[:, None])
    w_t0 = np.exp(-x_t0)
    w_tpm = np.exp(-x_tpm)
    z_dim = 1.0 + w_t0 + 2.0 * w_tpm  # (n_T, N_d)

    # <Sz^2>_dimer = ( (+1)^2 w_tpm + (-1)^2 w_tpm ) / Z_dim = 2 w_tpm / Z_dim
    sz2_sum = np.sum(2.0 * w_tpm / z_dim, axis=1) + 0.25 * float(n_free)
    g_val = float(g_factor)
    chi_ion_mev = (g_val * g_val) * (sz2_sum / float(l_sites)) / kbt
    chi_emu = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion_mev

    # Specific heat & entropy per mole of spins
    e_mean_dim = (e_t0[None, :] * w_t0 + 2.0 * e_tpm[None, :] * w_tpm) / z_dim
    e2_mean_dim = ((e_t0[None, :] ** 2) * w_t0 + 2.0 * (e_tpm[None, :] ** 2) * w_tpm) / z_dim
    var_e_per_spin = np.sum(np.maximum(0.0, e2_mean_dim - e_mean_dim * e_mean_dim), axis=1) / float(l_sites)
    c_mol = R_GAS_J_PER_MOL_K * var_e_per_spin / (kbt * kbt)

    s_dim_sum = np.sum(np.log(z_dim) + e_mean_dim / kbt[:, None], axis=1) + float(n_free) * math.log(2.0)
    s_mol = R_GAS_J_PER_MOL_K * (s_dim_sum / float(l_sites))

    return RandomSingletSDRGResult(
        n_sites=l_sites,
        boundary=bc,
        distribution=dist_label,
        anisotropy_delta=delta_xxz,
        omega0_initial_max_meV=omega0_mev,
        initial_log_j_std=init_log_std,
        ground_energy_total_meV=float(e0_tot),
        ground_energy_per_site_meV=float(e0_tot) / float(l_sites),
        ground_energy_zeroth_order_meV=float(e0_zeroth_mev),
        second_order_self_energy_meV=float(e0_second_mev),
        unscreened_free_spins=int(n_free),
        singlet_bonds=singlets,
        irfp_sqrt_r_slope=slope_irfp,
        irfp_gamma_vs_sqrt_r_corr=corr_irfp,
        mean_singlet_length=float(np.mean(dists)) if dists.size > 0 else 0.0,
        max_singlet_length=int(np.max(dists)) if dists.size > 0 else 0,
        distance_values=uniq_r,
        distance_probabilities=probs_r,
        temperatures_K=t_arr,
        susceptibility_emu_per_mol=chi_emu,
        chi_times_T_emu_K_per_mol=chi_emu * t_arr,
        specific_heat_J_per_mol_K=c_mol,
        specific_heat_over_T_J_per_mol_K2=c_mol / t_arr,
        entropy_J_per_mol_K=s_mol,
        warnings=warnings,
    )


# ============================================================================
# 2. Exact Quenched-Disorder Many-Body U(1)_{S^z} Ensemble Solver
# ============================================================================


@dataclass
class _U1SectorTables:
    """Precomputed conserved-`U(1)_{S^z}` bitmask tables for `P_act <= 12` spin-`1/2` clusters."""

    n_active: int
    sector_sz: List[float]
    sector_bases: List[np.ndarray]
    # site_sz_diag[q] has shape (dim_q, n_active) with entries +0.5 / -0.5
    site_sz_diag: List[np.ndarray]
    # raising_maps[q][i] = (dst_indices_in_q_minus_1, src_indices_in_q) for S_i^+: sector q -> q - 1 (q >= 1)
    raising_maps: List[List[Tuple[np.ndarray, np.ndarray]]]


_U1_TABLES_CACHE: Dict[int, _U1SectorTables] = {}


def _get_u1_sector_tables(n_active: int) -> _U1SectorTables:
    p = int(n_active)
    if p in _U1_TABLES_CACHE:
        return _U1_TABLES_CACHE[p]

    dim_full = 1 << p
    states = np.arange(dim_full, dtype=np.int32)
    # Down-spin count q = popcount(state) (bit i == 1 => down spin Sz = -1/2; bit i == 0 => up spin Sz = +1/2)
    pop = np.zeros(dim_full, dtype=np.int32)
    for bit in range(p):
        pop += (states >> bit) & 1

    sector_sz: List[float] = []
    sector_bases: List[np.ndarray] = []
    inv_map = np.full(dim_full, -1, dtype=np.int32)
    site_sz_diag: List[np.ndarray] = []

    for q in range(p + 1):
        b_q = states[pop == q]
        sector_sz.append(0.5 * float(p) - float(q))
        sector_bases.append(b_q)
        inv_map[b_q] = np.arange(b_q.size, dtype=np.int32)
        sz_mat = np.empty((b_q.size, p), dtype=np.float64)
        for i in range(p):
            sz_mat[:, i] = np.where(((b_q >> i) & 1) == 0, +0.5, -0.5)
        site_sz_diag.append(sz_mat)

    raising_maps: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(p + 1)]
    for q in range(1, p + 1):
        b_q = sector_bases[q]
        maps_q: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(p):
            # S_i^+ acts non-trivially when site i is down (bit i == 1), flipping bit i -> 0 (sector q - 1)
            mask_dn = ((b_q >> i) & 1) == 1
            src_idx = np.nonzero(mask_dn)[0].astype(np.int32)
            flipped_states = b_q[src_idx] ^ (1 << i)
            dst_idx = inv_map[flipped_states]
            maps_q.append((dst_idx, src_idx))
        raising_maps[q] = maps_q

    tab = _U1SectorTables(
        n_active=p,
        sector_sz=sector_sz,
        sector_bases=sector_bases,
        site_sz_diag=site_sz_diag,
        raising_maps=raising_maps,
    )
    _U1_TABLES_CACHE[p] = tab
    return tab


def _build_disorder_reference_lattice(
    lattice: str, *, n_sites: int | None = None, **kwargs: Any
) -> Tuple[int, List[Tuple[int, int]], str]:
    """Reference lattice; refuses an `n_sites` that the 2D cluster (`l1`, `l2`, `cluster_preset`) does not have."""
    p_tot, edges, label = _build_disorder_reference_cluster(lattice, n_sites=n_sites, **kwargs)
    if n_sites is not None and int(n_sites) != p_tot:
        raise ValueError(f"n_sites = {n_sites} does not match the {label} cluster of {p_tot} sites; set l1, l2 instead.")
    return p_tot, edges, label


def _build_disorder_reference_cluster(
    lattice: str,
    *,
    n_sites: int | None = None,
    l1: int | None = None,
    l2: int | None = None,
    boundary: str = "periodic",
    cluster_preset: str | None = None,
    custom_bonds: Sequence[Tuple[int, int]] | None = None,
) -> Tuple[int, List[Tuple[int, int]], str]:
    """Builds `(n_total_sites, undirected_edges, canonical_family_label)` for 1D and 2D frustrated clusters."""
    lat = str(lattice).strip().lower()
    bc = "periodic" if str(boundary).strip().lower() in ("periodic", "pbc", "torus", "ring") else "open"

    if custom_bonds is not None:
        edges = [(int(u), int(v)) for u, v in custom_bonds if int(u) != int(v)]
        if not edges:
            raise ValueError("custom_bonds must contain at least one bond (u, v).")
        p_tot = int(n_sites) if n_sites is not None else (max(max(u, v) for u, v in edges) + 1)
        return p_tot, edges, "custom_cluster"

    if lat in ("1d_chain", "chain", "xxz_chain", "heisenberg_chain"):
        p_tot = int(8 if n_sites is None else n_sites)
        if p_tot < 2:
            raise ValueError(f"1d_chain requires n_sites >= 2, got {p_tot}")
        nb = p_tot if (bc == "periodic" and p_tot >= 3) else (p_tot - 1)
        edges = [(i, (i + 1) % p_tot) for i in range(nb)]
        return p_tot, edges, "1d_chain"

    if lat in ("kagome_2d", "kagome"):
        nx = int(2 if l1 is None else l1)
        ny = int(2 if l2 is None else l2)
        mod = FrustratedSpin2DModel("kagome_2d", l1=nx, l2=ny, bc_x=bc, bc_y=bc, cluster_preset=cluster_preset)
        return mod.n_sites, [(int(b.u), int(b.v)) for b in mod.bonds], "kagome_2d"

    if lat in ("triangular_2d", "triangular"):
        preset = cluster_preset
        if preset is None and l1 is None and l2 is None and (n_sites is None or int(n_sites) == 12) and bc == "periodic":
            preset = "bernu_12"
        nx = int(3 if l1 is None else l1)
        ny = int(4 if l2 is None else l2)
        mod = FrustratedSpin2DModel("triangular_2d", l1=nx, l2=ny, bc_x=bc, bc_y=bc, cluster_preset=preset)
        return mod.n_sites, [(int(b.u), int(b.v)) for b in mod.bonds], "triangular_2d"

    if lat in ("honeycomb_2d", "honeycomb"):
        nx = int(3 if (l1 is None and (n_sites is None or int(n_sites) == 12)) else (2 if l1 is None else l1))
        ny = int(2 if l2 is None else l2)
        p_tot = 2 * nx * ny
        edge_set: set[Tuple[int, int]] = set()
        for ix in range(nx):
            for iy in range(ny):
                u_a = 2 * (ix * ny + iy)
                v_b0 = u_a + 1
                edge_set.add((min(u_a, v_b0), max(u_a, v_b0)))
                if ix - 1 >= 0 or bc == "periodic":
                    ix_m = (ix - 1) % nx
                    v_bx = 2 * (ix_m * ny + iy) + 1
                    edge_set.add((min(u_a, v_bx), max(u_a, v_bx)))
                if iy - 1 >= 0 or bc == "periodic":
                    iy_m = (iy - 1) % ny
                    v_by = 2 * (ix * ny + iy_m) + 1
                    edge_set.add((min(u_a, v_by), max(u_a, v_by)))
        return p_tot, sorted(edge_set), "honeycomb_2d"

    raise ValueError(
        f"Unsupported lattice {lattice!r}; expected '1d_chain', 'kagome_2d', 'triangular_2d', "
        "'honeycomb_2d', or pass custom_bonds."
    )


def _jackknife_mean_and_se(samples_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Jackknife mean and `1-sigma` standard error across axis 0 (`n_samples`)."""
    n_s = int(samples_arr.shape[0])
    mean_v = np.mean(samples_arr, axis=0)
    if n_s <= 1:
        return mean_v, np.zeros_like(mean_v)
    se_v = np.std(samples_arr, axis=0, ddof=1) / math.sqrt(float(n_s))
    return mean_v, se_v


@dataclass
class _DisorderedSampleSpectrum:
    """Internal cached full-spectrum `U(1)_{S^z}` representation of one disorder realization."""

    active_sites: np.ndarray  # indices in [0, n_sites)
    active_inv: np.ndarray  # map site -> active_idx (-1 if vacant)
    sector_evals_meV: List[np.ndarray]  # zero-field eigenvalues E_{n, q}^{(0)}
    sector_evecs: List[np.ndarray]  # eigenvectors V_q (real float64, dim_q x dim_q)
    sector_site_sz_exp: List[np.ndarray]  # <n, q | S_a^z | n, q> shape (dim_q, n_active)


@dataclass
class DisorderedSpinEnsembleResult:
    """
    Exact conserved-`U(1)_{S^z}` quenched-disorder ensemble thermodynamics, site-resolved
    susceptibility distributions, and finite-field local moments across `n_samples` realizations.
    """

    lattice: str
    boundary: str
    n_sites: int
    n_bonds_reference: int
    n_samples: int
    vacancy_count: int
    distribution: str
    disorder_delta: float
    anisotropy_delta: float
    j_scale_meV: float
    g_factor: float
    b_ext_T: float
    temperatures_K: np.ndarray
    ground_energy_per_site_mean_meV: float
    ground_energy_per_site_se_meV: float
    singlet_triplet_gap_mean_meV: float
    singlet_triplet_gap_min_meV: float
    susceptibility_mean_emu_per_mol: np.ndarray
    susceptibility_se_emu_per_mol: np.ndarray
    specific_heat_mean_J_per_mol_K: np.ndarray
    specific_heat_se_J_per_mol_K: np.ndarray
    entropy_mean_J_per_mol_K: np.ndarray
    entropy_se_J_per_mol_K: np.ndarray
    bulk_moment_mean_muB: np.ndarray
    # Per-sample, per-site distributions: shape (n_samples, n_T, n_sites)
    site_uniform_chi_samples_emu_per_mol: np.ndarray
    site_moment_samples_muB: np.ndarray
    # Exact identity audit: max |(1/P) sum_i chi_{s,i}^{unif}(T) - chi_{s,bulk}^{zz}(T)|
    site_vs_bulk_chi_sum_rule_residual: float
    site_vs_bulk_moment_sum_rule_residual: float
    is_exact_each_realization: bool = True
    warnings: List[str] = field(default_factory=list)
    _reference_edges: List[Tuple[int, int]] = field(default_factory=list, repr=False)
    _sample_spectra: List[_DisorderedSampleSpectrum] = field(default_factory=list, repr=False)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "lattice": self.lattice,
            "boundary": self.boundary,
            "n_sites": self.n_sites,
            "n_bonds_reference": self.n_bonds_reference,
            "n_samples": self.n_samples,
            "vacancy_count": self.vacancy_count,
            "distribution": self.distribution,
            "disorder_delta": self.disorder_delta,
            "anisotropy_delta": self.anisotropy_delta,
            "g_factor": self.g_factor,
            "b_ext_T": self.b_ext_T,
            "temperatures_K": self.temperatures_K.tolist(),
            "ground_energy_per_site_mean_meV": self.ground_energy_per_site_mean_meV,
            "ground_energy_per_site_se_meV": self.ground_energy_per_site_se_meV,
            "singlet_triplet_gap_mean_meV": self.singlet_triplet_gap_mean_meV,
            "singlet_triplet_gap_min_meV": self.singlet_triplet_gap_min_meV,
            "susceptibility_mean_emu_per_mol": self.susceptibility_mean_emu_per_mol.tolist(),
            "susceptibility_se_emu_per_mol": self.susceptibility_se_emu_per_mol.tolist(),
            "specific_heat_mean_J_per_mol_K": self.specific_heat_mean_J_per_mol_K.tolist(),
            "specific_heat_se_J_per_mol_K": self.specific_heat_se_J_per_mol_K.tolist(),
            "entropy_mean_J_per_mol_K": self.entropy_mean_J_per_mol_K.tolist(),
            "bulk_moment_mean_muB": self.bulk_moment_mean_muB.tolist(),
            "site_vs_bulk_chi_sum_rule_residual": self.site_vs_bulk_chi_sum_rule_residual,
            "site_vs_bulk_moment_sum_rule_residual": self.site_vs_bulk_moment_sum_rule_residual,
            "is_exact_each_realization": self.is_exact_each_realization,
            "warnings": list(self.warnings),
        }


def run_disordered_spin_ensemble(
    lattice: str = "kagome_2d",
    *,
    n_sites: int | None = None,
    l1: int | None = None,
    l2: int | None = None,
    boundary: str = "periodic",
    cluster_preset: str | None = None,
    custom_bonds: Sequence[Tuple[int, int]] | None = None,
    j_scale: float = 1.0,
    energy_unit: str = "meV",
    anisotropy_delta: float = 1.0,
    distribution: str = "uniform_box",
    disorder_delta: float = 0.75,
    power_law_delta: float = 1.8,
    log_width: float | None = None,
    vacancy_count: int = 0,
    fixed_vacancy_sites: Sequence[int] | None = None,
    explicit_couplings_perp: Sequence[float] | np.ndarray | None = None,
    n_samples: int = 16,
    temperatures_K: Sequence[float] | np.ndarray = (0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 20.0, 40.0),
    b_ext_T: float = 8.0,
    g_factor: float = 2.0,
    seed: int = 42,
    retain_spectra_for_nmr: bool = True,
) -> DisorderedSpinEnsembleResult:
    """
    Solves `n_samples` seeded quenched bond-disorder and/or non-magnetic site-dilution realizations
    by exact full-spectrum `U(1)_{S^z}` diagonalization (`P_active <= 12`, max sector dim `<= 924`).

    Energies per site and quantities per mol count all lattice sites, vacancies included: one mol of a diluted
    compound. The solvers of a `SpinModelSpec` with `vacancy_sites` count only the spins that are left.
    """
    p_tot, ref_edges, fam_label = _build_disorder_reference_lattice(
        lattice,
        n_sites=n_sites,
        l1=l1,
        l2=l2,
        boundary=boundary,
        cluster_preset=cluster_preset,
        custom_bonds=custom_bonds,
    )
    bc = "periodic" if str(boundary).strip().lower() in ("periodic", "pbc", "torus", "ring") else "open"

    if fixed_vacancy_sites is not None:
        vac_fixed = sorted({int(s) for s in fixed_vacancy_sites})
        if any(s < 0 or s >= p_tot for s in vac_fixed):
            raise ValueError(f"fixed_vacancy_sites out of range [0, {p_tot}): {vac_fixed}")
        n_vac = len(vac_fixed)
    else:
        vac_fixed = None
        n_vac = int(vacancy_count)
        if n_vac < 0 or n_vac >= p_tot:
            raise ValueError(f"vacancy_count must satisfy 0 <= vacancy_count < n_sites ({p_tot}), got {n_vac}")

    p_act = p_tot - n_vac
    if p_act > MAX_EXACT_DISORDER_ENSEMBLE_SITES:
        msg = (
            f"Refusing full-spectrum exact U(1)_Sz quenched-disorder ensemble for P_active={p_act} > "
            f"{MAX_EXACT_DISORDER_ENSEMBLE_SITES}: full-spectrum Lehmann ensemble across N_samples={n_samples} "
            f"requires P_active <= {MAX_EXACT_DISORDER_ENSEMBLE_SITES} (use run_dasgupta_ma_sdrg for large 1D chains)."
        )
        raise SolverRefusalError(
            msg,
            {
                "solver": "disordered_u1_ed_ensemble",
                "eligible": False,
                "reason": msg,
                "n_active_sites": p_act,
                "max_allowed_sites": MAX_EXACT_DISORDER_ENSEMBLE_SITES,
            },
        )

    n_samp = int(n_samples)
    if n_samp < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samp}")

    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if np.any(t_arr <= 0.0):
        raise ValueError("temperatures_K must be strictly positive.")
    n_t = int(t_arr.size)
    kbt = KB_MEV_PER_K * t_arr
    j0_mev = energy_to_mev(float(j_scale), energy_unit)
    delta_xxz = float(anisotropy_delta)
    g_val = float(g_factor)
    b0_t = float(b_ext_T)
    zeeman_mev = g_val * MUB_MEV_PER_T * b0_t

    tab = _get_u1_sector_tables(p_act)
    rng = np.random.default_rng(int(seed))

    # Precompute bit-flip sparse transitions for every possible active pair (a < b) in each sector q
    # H_bond(a, b) = J_perp * 0.5 * (S_a^+ S_b^- + S_a^- S_b^+) + J_z * S_a^z S_b^z
    pair_flip_indices: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    inv_maps_per_q: List[Dict[int, int]] = []
    # Fast array inverse map over 2^{p_act}
    full_inv = np.full(1 << p_act, -1, dtype=np.int32)
    for q in range(p_act + 1):
        full_inv[tab.sector_bases[q]] = np.arange(tab.sector_bases[q].size, dtype=np.int32)
    _ = inv_maps_per_q

    for a in range(p_act):
        for b in range(a + 1, p_act):
            mask_ab = (1 << a) | (1 << b)
            flips_q: List[Tuple[np.ndarray, np.ndarray]] = []
            for q in range(p_act + 1):
                bq = tab.sector_bases[q]
                # Antiparallel spins on (a, b): (((bq >> a) ^ (bq >> b)) & 1) == 1
                anti = (((bq >> a) ^ (bq >> b)) & 1) == 1
                rows = np.nonzero(anti)[0].astype(np.int32)
                cols = full_inv[bq[rows] ^ mask_ab]
                flips_q.append((rows, cols))
            pair_flip_indices[(a, b)] = flips_q

    e0_per_site_s = np.zeros(n_samp, dtype=np.float64)
    st_gaps_s = np.zeros(n_samp, dtype=np.float64)
    chi_bulk_st = np.zeros((n_samp, n_t), dtype=np.float64)
    c_mol_st = np.zeros((n_samp, n_t), dtype=np.float64)
    s_mol_st = np.zeros((n_samp, n_t), dtype=np.float64)
    m_bulk_st = np.zeros((n_samp, n_t), dtype=np.float64)
    site_chi_sti = np.zeros((n_samp, n_t, p_tot), dtype=np.float64)
    site_m_sti = np.zeros((n_samp, n_t, p_tot), dtype=np.float64)

    max_chi_sum_res = 0.0
    max_m_sum_res = 0.0
    spectra_cache: List[_DisorderedSampleSpectrum] = []

    for s_idx in range(n_samp):
        if vac_fixed is not None:
            vac_set = set(vac_fixed)
        elif n_vac > 0:
            vac_set = set(int(x) for x in rng.choice(p_tot, size=n_vac, replace=False))
        else:
            vac_set = set()

        act_sites = np.array([i for i in range(p_tot) if i not in vac_set], dtype=np.int32)
        act_inv = np.full(p_tot, -1, dtype=np.int32)
        act_inv[act_sites] = np.arange(p_act, dtype=np.int32)

        if explicit_couplings_perp is not None:
            j_draws = np.asarray(explicit_couplings_perp, dtype=np.float64).reshape(-1) * energy_to_mev(1.0, energy_unit)
            if j_draws.size != len(ref_edges):
                raise ValueError(
                    f"explicit_couplings_perp length {j_draws.size} != reference bond count {len(ref_edges)}"
                )
            if np.any(j_draws < 0.0):
                msg = f"Refusing negative coupling in explicit_couplings_perp (min={float(np.min(j_draws)):.6g} meV)."
                raise SolverRefusalError(
                    msg, {"solver": "disordered_u1_ed_ensemble", "eligible": False, "reason": msg}
                )
        else:
            j_draws = sample_random_couplings(
                len(ref_edges),
                j_scale_meV=j0_mev,
                distribution=distribution,
                disorder_delta=disorder_delta,
                power_law_delta=power_law_delta,
                log_width=log_width,
                rng=rng,
            )

        active_bonds: List[Tuple[int, int, float, float]] = []
        for b_idx, (u_raw, v_raw) in enumerate(ref_edges):
            au = int(act_inv[u_raw])
            av = int(act_inv[v_raw])
            if au >= 0 and av >= 0 and au != av:
                a_lo, a_hi = (au, av) if au < av else (av, au)
                jp = float(j_draws[b_idx])
                active_bonds.append((a_lo, a_hi, jp, delta_xxz * jp))

        evals_q: List[np.ndarray] = []
        evecs_q: List[np.ndarray] = []
        site_sz_exp_q: List[np.ndarray] = []

        # Exploit spin-inversion symmetry E(q) == E(p_act - q) only when needed? No, p_act <= 12 (dim <= 924)
        # is fast enough (< 40 ms) to diagonalize every sector directly without sign ambiguity!
        for q in range(p_act + 1):
            dim_q = int(tab.sector_bases[q].size)
            hq = np.zeros((dim_q, dim_q), dtype=np.float64)
            sz_mat = tab.site_sz_diag[q]
            diag_acc = np.zeros(dim_q, dtype=np.float64)
            for a_lo, a_hi, jp, jz in active_bonds:
                if jz != 0.0:
                    diag_acc += jz * (sz_mat[:, a_lo] * sz_mat[:, a_hi])
                if jp != 0.0:
                    rows, cols = pair_flip_indices[(a_lo, a_hi)][q]
                    hq[rows, cols] += 0.5 * jp
            hq[np.diag_indices(dim_q)] += diag_acc
            ew, ev = np.linalg.eigh(hq)
            evals_q.append(ew)
            if retain_spectra_for_nmr:
                evecs_q.append(ev)
            # Diagonal expectation <n, q | S_a^z | n, q> = sum_alpha |V_{alpha, n}|^2 S_{alpha, a}^z
            v2 = ev * ev
            site_sz_exp_q.append(v2.T @ sz_mat)  # (dim_q, p_act)

        all_e0 = np.concatenate(evals_q)
        all_sz = np.concatenate([np.full(evals_q[q].size, tab.sector_sz[q], dtype=np.float64) for q in range(p_act + 1)])
        all_site_sz = np.vstack(site_sz_exp_q)  # (2^{p_act}, p_act)

        gs_e0 = float(np.min(all_e0))
        e0_per_site_s[s_idx] = gs_e0 / float(p_tot)

        # Lowest magnetic excitation gap between ground sector and Delta |Sz| = 1 neighbor sector
        q_mid = p_act // 2
        e_mid = float(evals_q[q_mid][0])
        # Odd number of spins: q_mid is Sz = -1/2 and q_mid + 1 its Kramers partner Sz = +1/2; the next multiplet has |Sz| = 3/2
        e_adj = min(
            float(evals_q[q_mid - 1][0]) if q_mid - 1 >= 0 else math.inf,
            float(evals_q[q_mid + 1][0]) if p_act % 2 == 0 and q_mid + 1 <= p_act else math.inf,
        )
        st_gaps_s[s_idx] = abs(e_adj - e_mid)

        # 1. Zero-field exact thermodynamics & site-resolved uniform susceptibility
        e_rel0 = all_e0 - gs_e0
        boltz0 = np.exp(-np.minimum(700.0, e_rel0[None, :] / kbt[:, None]))  # (n_T, 2^p_act)
        z0 = np.sum(boltz0, axis=1)
        p0 = boltz0 / z0[:, None]

        e_mean = p0 @ e_rel0
        e2_mean = p0 @ (e_rel0 * e_rel0)
        var_e = np.maximum(0.0, e2_mean - e_mean * e_mean) / float(p_tot)
        c_mol_st[s_idx] = R_GAS_J_PER_MOL_K * var_e / (kbt * kbt)
        s_mol_st[s_idx] = R_GAS_J_PER_MOL_K * (np.log(z0) + e_mean / kbt) / float(p_tot)

        sz_mean0 = p0 @ all_sz
        sz2_mean0 = p0 @ (all_sz * all_sz)
        chi_bulk = (
            CHI_ION_MEV_TO_EMU_PER_MOL
            * (g_val * g_val)
            * np.maximum(0.0, sz2_mean0 - sz_mean0 * sz_mean0)
            / (float(p_tot) * kbt)
        )
        chi_bulk_st[s_idx] = chi_bulk

        # Site-resolved uniform susceptibility: chi_i^{unif}(T) = CHI_CONV * (g^2 / k_B T) (<S_i^z S_tot^z>_0 - <S_i^z>_0 <S_tot^z>_0)
        si_mean0 = p0 @ all_site_sz  # (n_T, p_act)
        si_sztot0 = p0 @ (all_site_sz * all_sz[:, None])  # (n_T, p_act)
        chi_act = (
            CHI_ION_MEV_TO_EMU_PER_MOL
            * (g_val * g_val)
            * (si_sztot0 - si_mean0 * sz_mean0[:, None])
            / kbt[:, None]
        )
        site_chi_sti[s_idx, :, :][:, act_sites] = chi_act

        chi_sum_check = np.sum(site_chi_sti[s_idx], axis=1) / float(p_tot)
        max_chi_sum_res = max(max_chi_sum_res, float(np.max(np.abs(chi_sum_check - chi_bulk))))

        # 2. Finite-field (B_0) local moments m_i^z(T, B_0) [mu_B]
        e_b = all_e0 - zeeman_mev * all_sz
        e_b_rel = e_b - float(np.min(e_b))
        boltz_b = np.exp(-np.minimum(700.0, e_b_rel[None, :] / kbt[:, None]))
        p_b = boltz_b / np.sum(boltz_b, axis=1, keepdims=True)
        m_act = g_val * (p_b @ all_site_sz)  # (n_T, p_act)
        site_m_sti[s_idx, :, :][:, act_sites] = m_act
        m_bulk = g_val * (p_b @ all_sz) / float(p_tot)
        m_bulk_st[s_idx] = m_bulk
        max_m_sum_res = max(max_m_sum_res, float(np.max(np.abs(np.sum(site_m_sti[s_idx], axis=1) / float(p_tot) - m_bulk))))

        if retain_spectra_for_nmr:
            spectra_cache.append(
                _DisorderedSampleSpectrum(
                    active_sites=act_sites,
                    active_inv=act_inv,
                    sector_evals_meV=evals_q,
                    sector_evecs=evecs_q,
                    sector_site_sz_exp=site_sz_exp_q,
                )
            )

    e0_mean, e0_se = _jackknife_mean_and_se(e0_per_site_s)
    chi_mean, chi_se = _jackknife_mean_and_se(chi_bulk_st)
    c_mean, c_se = _jackknife_mean_and_se(c_mol_st)
    s_mean, s_se = _jackknife_mean_and_se(s_mol_st)

    warnings: List[str] = []
    if p_tot <= 12 and fam_label in ("kagome_2d", "triangular_2d", "honeycomb_2d"):
        warnings.append(
            f"finite_cluster_size_notice: exact full-spectrum ensemble evaluated on P={p_tot} cluster; "
            "lowest-temperature T << J / P behavior retains discrete cluster finite-size gaps."
        )

    return DisorderedSpinEnsembleResult(
        lattice=fam_label,
        boundary=bc,
        n_sites=p_tot,
        n_bonds_reference=len(ref_edges),
        n_samples=n_samp,
        vacancy_count=n_vac,
        distribution=str(distribution).strip().lower(),
        disorder_delta=float(disorder_delta),
        anisotropy_delta=delta_xxz,
        j_scale_meV=j0_mev,
        g_factor=g_val,
        b_ext_T=b0_t,
        temperatures_K=t_arr,
        ground_energy_per_site_mean_meV=float(e0_mean),
        ground_energy_per_site_se_meV=float(e0_se),
        singlet_triplet_gap_mean_meV=float(np.mean(st_gaps_s)),
        singlet_triplet_gap_min_meV=float(np.min(st_gaps_s)),
        susceptibility_mean_emu_per_mol=chi_mean,
        susceptibility_se_emu_per_mol=chi_se,
        specific_heat_mean_J_per_mol_K=c_mean,
        specific_heat_se_J_per_mol_K=c_se,
        entropy_mean_J_per_mol_K=s_mean,
        entropy_se_J_per_mol_K=s_se,
        bulk_moment_mean_muB=np.mean(m_bulk_st, axis=0),
        site_uniform_chi_samples_emu_per_mol=site_chi_sti,
        site_moment_samples_muB=site_m_sti,
        site_vs_bulk_chi_sum_rule_residual=max_chi_sum_res,
        site_vs_bulk_moment_sum_rule_residual=max_m_sum_res,
        warnings=warnings,
        _reference_edges=ref_edges,
        _sample_spectra=spectra_cache,
    )


# ============================================================================
# 3. Inhomogeneous NMR Knight-Shift Broadening & Stretched-Exponential T_1
# ============================================================================


@dataclass
class StretchedExponentialFitResult:
    """
    Pure-NumPy nonlinear least-squares fit of multi-site nuclear magnetization recovery
    `R(t) = N^{-1} sum_k exp(-W_{1, k} t)` to `exp[-(t / T_1^*)^beta]`, paired with Johnston's
    exact first-moment mean relaxation time `<T_1>_Johnston = (T_1^* / beta) * Gamma(1 / beta)`.
    """

    t1_star_s: float
    inv_t1_star_s_inv: float
    stretched_exponent_beta: float
    johnston_mean_t1_s: float
    johnston_effective_rate_s_inv: float
    times_s: np.ndarray
    measured_recovery: np.ndarray
    fitted_recovery: np.ndarray
    weibull_ln_t: np.ndarray
    weibull_ln_neg_ln_R: np.ndarray
    rms_residual: float
    max_abs_residual: float
    r_squared: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "t1_star_s": self.t1_star_s,
            "inv_t1_star_s_inv": self.inv_t1_star_s_inv,
            "stretched_exponent_beta": self.stretched_exponent_beta,
            "johnston_mean_t1_s": self.johnston_mean_t1_s,
            "johnston_effective_rate_s_inv": self.johnston_effective_rate_s_inv,
            "rms_residual": self.rms_residual,
            "max_abs_residual": self.max_abs_residual,
            "r_squared": self.r_squared,
        }


def fit_stretched_exponential_recovery(
    times_s: Sequence[float] | np.ndarray,
    recovery: Sequence[float] | np.ndarray,
    *,
    beta_bounds: Tuple[float, float] = (0.08, 1.50),
) -> StretchedExponentialFitResult:
    r"""
    Fits normalized nuclear spin-lattice relaxation recovery `R(t) \in [0, 1]` (`R(0) = 1`)
    to the stretched-exponential law `R_{fit}(t) = \exp[-(W^* t)^\beta]` (`W^* = 1 / T_1^*`)
    via global 2D coarse search + pure-NumPy damped Levenberg-Marquardt refinement, and reports
    Johnston's exact first-moment relaxation time `\langle T_1 \rangle = (T_1^* / \beta) \Gamma(1 / \beta)`
    [D. C. Johnston, Phys. Rev. B 74, 184430 (2006)].
    """
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    r = np.asarray(recovery, dtype=np.float64).reshape(-1)
    if t.size != r.size or t.size < 4:
        raise ValueError(f"times_s and recovery must have matching length >= 4 (got {t.size}, {r.size})")
    if np.any(t < 0.0):
        raise ValueError("times_s must be non-negative.")

    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    if not (0.02 <= b_lo < b_hi <= 3.0):
        raise ValueError(f"Invalid beta_bounds={beta_bounds}")

    pos_mask = t > 0.0
    t_pos = t[pos_mask]
    r_pos = np.clip(r[pos_mask], 0.0, 1.0)
    if t_pos.size < 3:
        raise ValueError("At least 3 strictly positive time points are required.")

    # Estimate characteristic 1/e time t_{1/e}
    target_1e = math.exp(-1.0)
    idx_1e = int(np.argmin(np.abs(r_pos - target_1e)))
    t_1e = max(1.0e-30, float(t_pos[idx_1e]))
    w0_est = 1.0 / t_1e

    # Global 2D coarse grid search over (ln W^*, beta)
    w_grid = w0_est * np.exp(np.linspace(-2.2, 2.2, 33))
    b_grid = np.linspace(max(b_lo, 0.12), min(b_hi, 1.30), 36)
    wt = w_grid[:, None, None] * t_pos[None, None, :]  # (Nw, 1, Nt)
    u_grid = np.power(np.maximum(1.0e-300, wt), b_grid[None, :, None])  # (Nw, Nb, Nt)
    f_grid = np.exp(-np.minimum(700.0, u_grid))
    sse_grid = np.sum((f_grid - r_pos[None, None, :]) ** 2, axis=2)
    best_flat = int(np.argmin(sse_grid))
    iw0, ib0 = divmod(best_flat, b_grid.size)
    ln_w = math.log(float(w_grid[iw0]))
    ln_b = math.log(float(b_grid[ib0]))

    def _eval_model_and_sse(lw: float, lb: float) -> Tuple[np.ndarray, np.ndarray, float]:
        wv = math.exp(lw)
        bv = min(b_hi, max(b_lo, math.exp(lb)))
        wt_v = np.maximum(1.0e-300, wv * t_pos)
        u_v = np.power(wt_v, bv)
        f_v = np.exp(-np.minimum(700.0, u_v))
        res_v = r_pos - f_v
        return u_v, f_v, float(np.dot(res_v, res_v))

    u_cur, f_cur, sse_cur = _eval_model_and_sse(ln_w, ln_b)
    lam = 1.0e-3
    for _ in range(80):
        wv = math.exp(ln_w)
        bv = min(b_hi, max(b_lo, math.exp(ln_b)))
        ln_wt = np.log(np.maximum(1.0e-300, wv * t_pos))
        # f = exp(-u), u = (W* t)^beta => df / d(ln W*) = -beta * u * f, df / d(ln beta) = -beta * u * ln(W* t) * f
        buf = bv * u_cur * f_cur
        j1 = -buf
        j2 = -buf * ln_wt
        j_mat = np.column_stack([j1, j2])
        res_vec = r_pos - f_cur
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ res_vec
        reg = lam * (np.diag(np.diag(jtj)) + 1.0e-12 * np.eye(2))
        try:
            step = np.linalg.solve(jtj + reg, jtr)
        except np.linalg.LinAlgError:
            break
        cand_lw = ln_w + float(step[0])
        cand_lb = math.log(min(b_hi, max(b_lo, math.exp(ln_b + float(step[1])))))
        u_new, f_new, sse_new = _eval_model_and_sse(cand_lw, cand_lb)
        if sse_new <= sse_cur:
            improv = abs(sse_cur - sse_new)
            ln_w, ln_b = cand_lw, cand_lb
            u_cur, f_cur, sse_cur = u_new, f_new, sse_new
            lam = max(1.0e-9, 0.35 * lam)
            if float(np.linalg.norm(step)) < 1.0e-12 and improv < 1.0e-18:
                break
        else:
            lam = min(1.0e8, 4.0 * lam)

    w_star = math.exp(ln_w)
    beta_val = min(b_hi, max(b_lo, math.exp(ln_b)))
    t1_star = 1.0 / max(1.0e-300, w_star)
    johnston_mean_t1 = (t1_star / beta_val) * math.gamma(1.0 / beta_val)

    fitted_full = np.where(
        t > 0.0,
        np.exp(-np.minimum(700.0, np.power(np.maximum(1.0e-300, w_star * np.maximum(t, 1.0e-300)), beta_val))),
        1.0,
    )
    diff = r - fitted_full
    rms_res = float(math.sqrt(float(np.mean(diff * diff))))
    max_res = float(np.max(np.abs(diff)))
    ss_tot = float(np.sum((r - float(np.mean(r))) ** 2))
    ss_res = float(np.sum(diff * diff))
    if ss_tot > 1.0e-20:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = 1.0 if ss_res <= 1.0e-20 else float("nan")

    # Weibull diagnostic coordinates (ln t, ln(-ln R)) on informative window R in [1e-3, 0.96]
    wb_mask = (t > 0.0) & (r > 1.0e-3) & (r < 0.96)
    wb_lnt = np.log(t[wb_mask])
    wb_y = np.log(-np.log(r[wb_mask]))

    return StretchedExponentialFitResult(
        t1_star_s=t1_star,
        inv_t1_star_s_inv=w_star,
        stretched_exponent_beta=beta_val,
        johnston_mean_t1_s=johnston_mean_t1,
        johnston_effective_rate_s_inv=1.0 / max(1.0e-300, johnston_mean_t1),
        times_s=t,
        measured_recovery=r,
        fitted_recovery=fitted_full,
        weibull_ln_t=wb_lnt,
        weibull_ln_neg_ln_R=wb_y,
        rms_residual=rms_res,
        max_abs_residual=max_res,
        r_squared=r2,
    )


@dataclass
class DisorderedNMRStretchedT1Result:
    """
    Inhomogeneous NMR Knight-shift spectra `I(K; T)`, peak-vs-first-moment shift diagnostics,
    and stretched-exponential nuclear spin-lattice relaxation `1 / T_1^*(T), beta(T)` across `temperatures_K`.
    """

    isotope: str
    nuclear_spin: float
    gamma_MHz_per_T: float
    b_ext_T: float
    nu_ref_MHz: float
    probe_geometry: str
    shift_mode: str
    hyperfine_T_per_muB: float
    K_orbital_percent: float
    intrinsic_fwhm_percent: float
    broadening_eta_meV: float
    temperatures_K: np.ndarray
    shifts_percent: np.ndarray
    freqs_MHz: np.ndarray
    spectra_per_T: np.ndarray  # shape (n_T, n_shift_points), unit area in shifts_percent
    peak_shift_percent: np.ndarray
    exact_first_moment_shift_percent: np.ndarray
    grid_first_moment_shift_percent: np.ndarray
    bulk_predicted_shift_percent: np.ndarray
    first_moment_vs_bulk_sum_rule_residual_percent: float
    peak_minus_first_moment_bias_percent: np.ndarray
    fwhm_shift_percent: np.ndarray
    interquartile_width_percent: np.ndarray
    effective_rms_linewidth_percent: np.ndarray
    inhomogeneous_std_shift_percent: np.ndarray
    inv_t1_star_s_inv: np.ndarray
    t1_star_s: np.ndarray
    stretched_exponent_beta: np.ndarray
    johnston_mean_t1_s: np.ndarray
    johnston_effective_rate_s_inv: np.ndarray
    mean_initial_lehmann_rate_s_inv: np.ndarray
    recovery_fits_per_T: List[StretchedExponentialFitResult]
    probe_rates_per_T_s_inv: List[np.ndarray]
    probe_shifts_per_T_percent: List[np.ndarray]
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "isotope": self.isotope,
            "nuclear_spin": self.nuclear_spin,
            "gamma_MHz_per_T": self.gamma_MHz_per_T,
            "b_ext_T": self.b_ext_T,
            "nu_ref_MHz": self.nu_ref_MHz,
            "probe_geometry": self.probe_geometry,
            "shift_mode": self.shift_mode,
            "hyperfine_T_per_muB": self.hyperfine_T_per_muB,
            "K_orbital_percent": self.K_orbital_percent,
            "broadening_eta_meV": self.broadening_eta_meV,
            "temperatures_K": self.temperatures_K.tolist(),
            "peak_shift_percent": self.peak_shift_percent.tolist(),
            "exact_first_moment_shift_percent": self.exact_first_moment_shift_percent.tolist(),
            "bulk_predicted_shift_percent": self.bulk_predicted_shift_percent.tolist(),
            "first_moment_vs_bulk_sum_rule_residual_percent": self.first_moment_vs_bulk_sum_rule_residual_percent,
            "peak_minus_first_moment_bias_percent": self.peak_minus_first_moment_bias_percent.tolist(),
            "fwhm_shift_percent": self.fwhm_shift_percent.tolist(),
            "interquartile_width_percent": self.interquartile_width_percent.tolist(),
            "effective_rms_linewidth_percent": self.effective_rms_linewidth_percent.tolist(),
            "inhomogeneous_std_shift_percent": self.inhomogeneous_std_shift_percent.tolist(),
            "inv_t1_star_s_inv": self.inv_t1_star_s_inv.tolist(),
            "t1_star_s": self.t1_star_s.tolist(),
            "stretched_exponent_beta": self.stretched_exponent_beta.tolist(),
            "johnston_mean_t1_s": self.johnston_mean_t1_s.tolist(),
            "mean_initial_lehmann_rate_s_inv": self.mean_initial_lehmann_rate_s_inv.tolist(),
            "warnings": list(self.warnings),
        }


def _subgrid_peak_and_fwhm(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Parabolic sub-grid peak position and linear-interpolated FWHM of a 1D spectrum `(x, y)`."""
    i_max = int(np.argmax(y))
    y_max = float(y[i_max])
    if 0 < i_max < y.size - 1:
        y_l, y_c, y_r = float(y[i_max - 1]), y_max, float(y[i_max + 1])
        denom = y_l - 2.0 * y_c + y_r
        if abs(denom) > 1.0e-18:
            delta = 0.5 * (y_l - y_r) / denom
            delta = max(-0.5, min(0.5, delta))
            dx = float(x[i_max + 1] - x[i_max - 1]) * 0.5
            x_peak = float(x[i_max]) + delta * dx
            y_max = y_c - 0.25 * (y_l - y_r) * delta
        else:
            x_peak = float(x[i_max])
    else:
        x_peak = float(x[i_max])

    half = 0.5 * y_max
    # Left crossing
    x_left = float(x[0])
    for i in range(i_max, 0, -1):
        if y[i - 1] <= half <= y[i]:
            dy = float(y[i] - y[i - 1])
            frac = (half - float(y[i - 1])) / dy if abs(dy) > 1.0e-18 else 0.5
            x_left = float(x[i - 1]) + frac * float(x[i] - x[i - 1])
            break
    # Right crossing
    x_right = float(x[-1])
    for i in range(i_max, y.size - 1):
        if y[i + 1] <= half <= y[i]:
            dy = float(y[i] - y[i + 1])
            frac = (float(y[i]) - half) / dy if abs(dy) > 1.0e-18 else 0.5
            x_right = float(x[i]) + frac * float(x[i + 1] - x[i])
            break
    return x_peak, max(0.0, x_right - x_left)


def simulate_disordered_nmr_and_stretched_t1(
    ensemble: DisorderedSpinEnsembleResult,
    *,
    isotope: str = "1H",
    hyperfine_T_per_muB: float = -0.35,
    probe_geometry: str = "onsite",
    probe_couplings: Sequence[Sequence[Tuple[int, float]]] | None = None,
    K_orbital_percent: float = 0.05,
    shift_mode: str = "finite_field",
    intrinsic_fwhm_percent: float = 0.04,
    broadening_eta_meV: float | None = None,
    n_shift_points: int = 401,
    n_time_points: int = 80,
) -> DisorderedNMRStretchedT1Result:
    """
    Synthesizes temperature-dependent inhomogeneous NMR Knight-shift spectra `I(K; T)` and
    multi-site nuclear `1 / T_1` stretched-exponential recovery curves directly from an exact
    `DisorderedSpinEnsembleResult`.
    """
    if not ensemble._sample_spectra:
        raise ValueError(
            "ensemble does not contain retained sector eigenstates; rerun "
            "run_disordered_spin_ensemble(..., retain_spectra_for_nmr=True)."
        )

    iso = get_nuclear_isotope(isotope)
    b0_t = float(ensemble.b_ext_T)
    mode_s = str(shift_mode).strip().lower()
    if mode_s not in ("finite_field", "linear_response"):
        raise ValueError(f"shift_mode must be 'finite_field' or 'linear_response', got {shift_mode!r}")
    if mode_s == "finite_field" and abs(b0_t) < 1.0e-12:
        raise ValueError("shift_mode='finite_field' requires b_ext_T != 0 on ensemble (or use 'linear_response').")

    nu_ref_mhz = abs(float(iso.gamma_MHz_per_T) * b0_t)
    omega0_mev = nu_ref_mhz / MEV_TO_MHZ
    gamma_rad_s_t = 2.0 * math.pi * 1.0e6 * abs(float(iso.gamma_MHz_per_T))
    pref_si_t1 = 0.5 * (gamma_rad_s_t * gamma_rad_s_t) * HBAR_MEV_S

    eta_mev = (
        float(0.15 * max(0.05, ensemble.j_scale_meV))
        if broadening_eta_meV is None
        else float(broadening_eta_meV)
    )
    if eta_mev <= 0.0:
        raise ValueError(f"broadening_eta_meV must be > 0, got {eta_mev}")

    fwhm_intr = float(intrinsic_fwhm_percent)
    if fwhm_intr <= 0.0:
        raise ValueError(f"intrinsic_fwhm_percent must be > 0, got {fwhm_intr}")
    sigma_intr = fwhm_intr / (2.0 * math.sqrt(2.0 * math.log(2.0)))

    a_hf = float(hyperfine_T_per_muB)
    k_orb = float(K_orbital_percent)
    geom = str(probe_geometry).strip().lower()
    if probe_couplings is None and geom not in ("onsite", "bond_midpoint"):
        raise ValueError(
            f"probe_geometry must be 'onsite' or 'bond_midpoint' when probe_couplings is None (got {probe_geometry!r})."
        )

    t_arr = ensemble.temperatures_K
    n_t = int(t_arr.size)
    kbt = KB_MEV_PER_K * t_arr
    g_val = float(ensemble.g_factor)
    zeeman_mev = g_val * MUB_MEV_PER_T * b0_t
    p_act = ensemble.n_sites - ensemble.vacancy_count
    tab = _get_u1_sector_tables(p_act)

    # Collect per-temperature probe Knight shifts [%] and exact Lehmann relaxation rates [s^-1]
    shifts_per_t: List[List[float]] = [[] for _ in range(n_t)]
    rates_per_t: List[List[float]] = [[] for _ in range(n_t)]

    inv_sqrt2pi_eta = math.sqrt(2.0 * math.pi) / eta_mev

    for s_idx, spec in enumerate(ensemble._sample_spectra):
        # Build probe list for sample s_idx as [(raw_site_j, A_kj_T_per_muB), ...]
        if probe_couplings is not None:
            raw_probes = [list(pc) for pc in probe_couplings]
        elif geom == "onsite":
            # Include all formula sites (or active sites when vacancy_count == 0; when diluted, include all formula sites
            # if probing non-magnetic host nuclei, or active sites if probing the magnetic ion nucleus itself!)
            raw_probes = [[(int(site_i), a_hf)] for site_i in spec.active_sites]
        else:  # "bond_midpoint" bridging ligand nuclear probe
            raw_probes = []
            for u_e, v_e in ensemble._reference_edges:
                if spec.active_inv[u_e] >= 0 or spec.active_inv[v_e] >= 0:
                    raw_probes.append([(u_e, 0.5 * a_hf), (v_e, 0.5 * a_hf)])

        # 1. Static Knight shifts K_{s, k}(T_m) [%]
        for p_terms in raw_probes:
            if mode_s == "finite_field":
                bhf_t = np.zeros(n_t, dtype=np.float64)
                for site_j, a_kj in p_terms:
                    bhf_t += float(a_kj) * ensemble.site_moment_samples_muB[s_idx, :, int(site_j)]
                k_pct_t = k_orb + 100.0 * (bhf_t / b0_t)
            else:
                m_per_t = np.zeros(n_t, dtype=np.float64)
                for site_j, a_kj in p_terms:
                    m_per_t += (
                        float(a_kj)
                        * ensemble.site_uniform_chi_samples_emu_per_mol[s_idx, :, int(site_j)]
                        * EMU_PER_MOL_TO_MUB_PER_T
                    )
                k_pct_t = k_orb + 100.0 * m_per_t
            for m_i in range(n_t):
                shifts_per_t[m_i].append(float(k_pct_t[m_i]))

        # 2. Exact inter-sector Lehmann nuclear relaxation rates W_{1, s, k}(T_m) [s^-1]
        # Precompute Boltzmann weights p_{n, q}(T_m, B_0) across all sectors q = 0..p_act
        eb_sectors: List[np.ndarray] = []
        min_eb = math.inf
        for q in range(p_act + 1):
            eb_q = spec.sector_evals_meV[q] - zeeman_mev * tab.sector_sz[q]
            eb_sectors.append(eb_q)
            if eb_q.size > 0:
                min_eb = min(min_eb, float(np.min(eb_q)))

        boltz_q: List[np.ndarray] = []
        z_tot = np.zeros(n_t, dtype=np.float64)
        for q in range(p_act + 1):
            w_q = np.exp(-np.minimum(700.0, (eb_sectors[q] - min_eb)[None, :] / kbt[:, None]))  # (n_T, dim_q)
            boltz_q.append(w_q)
            z_tot += np.sum(w_q, axis=1)
        prob_q = [w_q / z_tot[:, None] for w_q in boltz_q]

        # Accumulate S_{B_perp, k}(omega_0; T_m) sector-by-sector (q -> q - 1)
        sb_perp_kt = np.zeros((len(raw_probes), n_t), dtype=np.float64)
        for q in range(1, p_act + 1):
            vq = spec.sector_evecs[q]
            vqm1 = spec.sector_evecs[q - 1]
            # Compute active-site raising blocks M_a = V_{q-1}[dst, :].T @ V_q[src, :] only for referenced sites
            m_raise_act: List[np.ndarray] = []
            for a_idx in range(p_act):
                dst_idx, src_idx = tab.raising_maps[q][a_idx]
                m_raise_act.append(vqm1[dst_idx, :].T @ vq[src_idx, :])  # (dim_{q-1}, dim_q)

            de_mat = eb_sectors[q - 1][:, None] - eb_sectors[q][None, :]  # (dim_{q-1}, dim_q)
            d_plus = inv_sqrt2pi_eta * np.exp(-0.5 * (((omega0_mev - de_mat) / eta_mev) ** 2))
            d_minus = inv_sqrt2pi_eta * np.exp(-0.5 * (((omega0_mev + de_mat) / eta_mev) ** 2))

            # Thermal weight matrices per temperature: W_therm[m, n', n] = 0.5 * (p_{n, q}(m) * d_plus + p_{n', q-1}(m) * d_minus)
            # Contract cleanly via matrix-vector products without allocating (n_T, dim_{q-1}, dim_q)!
            p_q_t = prob_q[q]  # (n_T, dim_q)
            p_qm1_t = prob_q[q - 1]  # (n_T, dim_{q-1})

            for k_idx, p_terms in enumerate(raw_probes):
                bk_mat = np.zeros_like(de_mat)
                has_active = False
                for site_j, a_kj in p_terms:
                    a_pos = int(spec.active_inv[int(site_j)])
                    if a_pos >= 0:
                        bk_mat += (g_val * float(a_kj)) * m_raise_act[a_pos]
                        has_active = True
                if not has_active:
                    continue
                b2 = bk_mat * bk_mat  # real symmetric eigenstates => exact |B_{n', n}|^2
                # sum_{n', n} b2[n', n] * d_plus[n', n] * p_q_t[m, n] = p_q_t @ sum_{n'} (b2 * d_plus)
                col_sum_plus = np.sum(b2 * d_plus, axis=0)  # (dim_q,)
                row_sum_minus = np.sum(b2 * d_minus, axis=1)  # (dim_{q-1},)
                sb_perp_kt[k_idx] += 0.5 * (p_q_t @ col_sum_plus + p_qm1_t @ row_sum_minus)

        w1_kt = np.maximum(0.0, pref_si_t1 * sb_perp_kt)
        for m_i in range(n_t):
            rates_per_t[m_i].extend(float(x) for x in w1_kt[:, m_i])

    probe_shifts_arr = [np.asarray(v, dtype=np.float64) for v in shifts_per_t]
    probe_rates_arr = [np.asarray(v, dtype=np.float64) for v in rates_per_t]

    all_k_min = min(float(np.min(arr)) for arr in probe_shifts_arr)
    all_k_max = max(float(np.max(arr)) for arr in probe_shifts_arr)
    pad_k = max(4.8 * fwhm_intr, 0.20 * (all_k_max - all_k_min) + 3.5 * fwhm_intr)
    grid_lo = all_k_min - pad_k
    grid_hi = all_k_max + pad_k
    min_resolved_pts = min(4001, int(math.ceil((grid_hi - grid_lo) / max(1.0e-6, 0.20 * fwhm_intr))) + 1)
    n_pts = max(101, int(n_shift_points), min_resolved_pts)
    shifts_grid = np.linspace(grid_lo, grid_hi, n_pts)
    dk_grid = float(shifts_grid[1] - shifts_grid[0]) if n_pts > 1 else sigma_intr
    sigma_eff_grid = max(sigma_intr, 0.85 * dk_grid)
    freqs_grid = nu_ref_mhz * (1.0 + 0.01 * shifts_grid)

    spectra_mat = np.zeros((n_t, n_pts), dtype=np.float64)
    peak_k = np.zeros(n_t, dtype=np.float64)
    exact_m1_k = np.zeros(n_t, dtype=np.float64)
    grid_m1_k = np.zeros(n_t, dtype=np.float64)
    fwhm_k = np.zeros(n_t, dtype=np.float64)
    iqr_k = np.zeros(n_t, dtype=np.float64)
    inhom_std_k = np.zeros(n_t, dtype=np.float64)

    inv_norm_g = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_eff_grid)
    for m_i in range(n_t):
        ks = probe_shifts_arr[m_i]
        exact_m1_k[m_i] = float(np.mean(ks))
        inhom_std_k[m_i] = float(np.std(ks))
        q75, q25 = np.percentile(ks, [75.0, 25.0])
        iqr_k[m_i] = float(q75 - q25)
        diff_g = (shifts_grid[None, :] - ks[:, None]) / sigma_eff_grid
        spec_m = inv_norm_g * np.mean(np.exp(-0.5 * (diff_g * diff_g)), axis=0)
        area = float(np.trapezoid(spec_m, shifts_grid))
        if area > 1.0e-18:
            spec_m = spec_m / area
        spectra_mat[m_i] = spec_m
        grid_m1_k[m_i] = float(np.trapezoid(shifts_grid * spec_m, shifts_grid))
        pk, fw = _subgrid_peak_and_fwhm(shifts_grid, spec_m)
        peak_k[m_i] = pk
        fwhm_k[m_i] = fw

    eff_rms_lw_k = 2.0 * math.sqrt(2.0 * math.log(2.0)) * np.sqrt(inhom_std_k * inhom_std_k + sigma_intr * sigma_intr)

    # Bulk-predicted Clogston-Jaccarino shift K_bulk(T)
    active_frac = float(p_act) / float(ensemble.n_sites)
    if mode_s == "finite_field":
        scale_probe = (1.0 / active_frac) if (geom == "onsite" and probe_couplings is None) else 1.0
        bulk_pred_k = k_orb + 100.0 * a_hf * (scale_probe * ensemble.bulk_moment_mean_muB / b0_t)
    else:
        scale_probe = (1.0 / active_frac) if (geom == "onsite" and probe_couplings is None) else 1.0
        bulk_pred_k = (
            k_orb
            + 100.0
            * a_hf
            * (scale_probe * ensemble.susceptibility_mean_emu_per_mol * EMU_PER_MOL_TO_MUB_PER_T)
        )

    if geom == "onsite" and probe_couplings is None:
        m1_vs_bulk_res = float(np.max(np.abs(exact_m1_k - bulk_pred_k)))
    elif geom == "bond_midpoint" and probe_couplings is None:
        # Equal to the bulk only where every site has the same number of bonds (not on open or diluted clusters)
        m1_vs_bulk_res = float(np.max(np.abs(exact_m1_k - bulk_pred_k)))
    else:
        m1_vs_bulk_res = float(np.max(np.abs(grid_m1_k - exact_m1_k)))

    # Fit multi-site nuclear magnetization recovery R(t; T_m) = N^{-1} sum_{s,k} exp(-W_{1, s, k} t)
    inv_t1_star = np.zeros(n_t, dtype=np.float64)
    t1_star_arr = np.zeros(n_t, dtype=np.float64)
    beta_arr = np.zeros(n_t, dtype=np.float64)
    johnston_t1_arr = np.zeros(n_t, dtype=np.float64)
    johnston_rate_arr = np.zeros(n_t, dtype=np.float64)
    mean_lehmann_arr = np.zeros(n_t, dtype=np.float64)
    fits_list: List[StretchedExponentialFitResult] = []
    nt_pts = max(24, int(n_time_points))

    for m_i in range(n_t):
        ws = probe_rates_arr[m_i]
        mean_lehmann_arr[m_i] = float(np.mean(ws))
        pos_ws = ws[ws > 1.0e-20]
        w_typ = float(np.median(pos_ws)) if pos_ws.size > 0 else max(1.0e-12, float(np.mean(ws)))
        w_typ = max(1.0e-12, w_typ)
        t_grid = np.geomspace(2.5e-3 / w_typ, 1.2e2 / w_typ, nt_pts)
        rec_m = np.mean(np.exp(-np.minimum(700.0, ws[:, None] * t_grid[None, :])), axis=0)
        fit_m = fit_stretched_exponential_recovery(t_grid, rec_m)
        fits_list.append(fit_m)
        inv_t1_star[m_i] = fit_m.inv_t1_star_s_inv
        t1_star_arr[m_i] = fit_m.t1_star_s
        beta_arr[m_i] = fit_m.stretched_exponent_beta
        johnston_t1_arr[m_i] = fit_m.johnston_mean_t1_s
        johnston_rate_arr[m_i] = fit_m.johnston_effective_rate_s_inv

    warnings = list(ensemble.warnings)
    warnings.append(
        f"finite_cluster_broadening_notice: inter-sector Lehmann 1/T_1 evaluated on P={ensemble.n_sites} "
        f"with Gaussian broadening eta={eta_mev:.4f} meV; stretched exponent beta(T) and relative site-rate "
        "dispersion reflect quenched disorder at fixed eta."
    )

    return DisorderedNMRStretchedT1Result(
        isotope=iso.symbol,
        nuclear_spin=iso.spin,
        gamma_MHz_per_T=iso.gamma_MHz_per_T,
        b_ext_T=b0_t,
        nu_ref_MHz=nu_ref_mhz,
        probe_geometry=geom if probe_couplings is None else "custom_couplings",
        shift_mode=mode_s,
        hyperfine_T_per_muB=a_hf,
        K_orbital_percent=k_orb,
        intrinsic_fwhm_percent=fwhm_intr,
        broadening_eta_meV=eta_mev,
        temperatures_K=t_arr,
        shifts_percent=shifts_grid,
        freqs_MHz=freqs_grid,
        spectra_per_T=spectra_mat,
        peak_shift_percent=peak_k,
        exact_first_moment_shift_percent=exact_m1_k,
        grid_first_moment_shift_percent=grid_m1_k,
        bulk_predicted_shift_percent=bulk_pred_k,
        first_moment_vs_bulk_sum_rule_residual_percent=m1_vs_bulk_res,
        peak_minus_first_moment_bias_percent=peak_k - exact_m1_k,
        fwhm_shift_percent=fwhm_k,
        interquartile_width_percent=iqr_k,
        effective_rms_linewidth_percent=eff_rms_lw_k,
        inhomogeneous_std_shift_percent=inhom_std_k,
        inv_t1_star_s_inv=inv_t1_star,
        t1_star_s=t1_star_arr,
        stretched_exponent_beta=beta_arr,
        johnston_mean_t1_s=johnston_t1_arr,
        johnston_effective_rate_s_inv=johnston_rate_arr,
        mean_initial_lehmann_rate_s_inv=mean_lehmann_arr,
        recovery_fits_per_T=fits_list,
        probe_rates_per_T_s_inv=probe_rates_arr,
        probe_shifts_per_T_percent=probe_shifts_arr,
        warnings=warnings,
    )
