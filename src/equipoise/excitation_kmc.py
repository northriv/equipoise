# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Disordered-Lattice Excitation Migration Kinetic Monte Carlo & Master Equation (`F10`)
=====================================================================================

Simulates single-excitation migration, strain-induced energy-landscape freeze-out (§1 candidate (a)),
acceptor thermal-sublevel gating via `F7` (§1 candidate (b)), pair trapping, and `R` / `N_1` / `N_2`
luminescence ratios on periodic `Cr`-substituted corundum (`alpha-Al_2O_3:Cr^3+`) lattices generated
by `F11` (`equipoise.substitutional_lattice`):

1. **Microscopic Network Construction (`DisorderedExcitationNetwork`, `build_excitation_network`)**:
   - Single `Cr^3+` ions carry Gaussian random `^2E` strain shifts `\delta\varepsilon_i` (standard
     deviation `\sigma_K`, with optional Gaussian spatial correlation length `\xi_A` preserving exact
     per-site variance `\sigma_K^2`) and internal thermal weight `Z_S(T)` (`1 + exp(-Delta_2E / T)`
     when `include_2Abar_sublevel=True`, else `1.0`).
   - Isolated `1nn..4nn` `Cr-Cr` pairs and `>= 3`-ion clusters form coarse-grained trap centers
     mapped to emission channels (`'N1'`, `'N2'`, `'cluster'`) with trap depths `-D_channel` [`K`],
     radiative decay rates `A_rad` [`s^-1`], and optional `F7` `RubyPairModel` acceptor ground-spin
     thermal factors `f_acc(T)`.
   - Pairwise hopping rates `W_{u -> v}(T) = W_{\mathrm{dist}}(r_{uv}) \times F(\varepsilon_u - \varepsilon_v, T)`
     support `'exchange'` (`W_0 exp(-2 r / a)`), `'multipole_6'` (`C_6 / r^6`), `'multipole_8'`
     (`C_8 / r^8`), `'multipole'` (`C_6 / r^6 + C_8 / r^8`), or user callables, combined with the
     exact Bose-Einstein phonon factor `(n(\Delta) + 1) |\Delta|^p` (downhill) / `n(|\Delta|) |\Delta|^p`
     (uphill) guaranteeing machine-precision detailed balance
     `W_{u -> v} / W_{v -> u} = (g_v(T) / g_u(T)) exp(-(\varepsilon_v - \varepsilon_u) / T)`.

2. **Rejection-Free BKL / Gillespie Kinetic Monte Carlo & Direct Master Equation**:
   - `run_excitation_migration_kmc`: Vectorized single-excitation BKL continuous-time Markov jump
     solver with unwrapped 3D periodic displacement tracking (`MSD`), first-passage trapping-time
     statistics, exact grid-time pulsed luminescence `I_c(t)` (`N`-line rise), microscopic coarse-grained
     flux rates `f_{1j}^{\mathrm{flux}}(T)`, and Jackknife uncertainties across disorder realizations.
   - `solve_excitation_network_master_equation`: Exact linear-algebra steady-state, transient
     eigenmode / matrix-exponential, and closed-system nullspace solver on the identical network for
     small-system verification (`N <= 4,000` nodes).
   - `extract_effective_ji_rates_from_kmc`: Fits KMC temperature curves to `F9` 4-level Jamison-Imbusch
     rate equations via `F6` (`run_declarative_fit`) alongside microscopic flux rates.
   - `scan_concentration_universality`: Evaluates normalized `(N1/R)(T)` / `(N2/R)(T)` across `Cr`
     concentrations `x` to test universal curve collapse.
   - `estimate_excitation_kmc_resources`: Upfront runtime and memory estimator (also integrated into
     `equipoise.lab.estimate_resources`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass, replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .abinitio import CrystalStructure
from .fitting import run_declarative_fit
from .open_system import RateEquationEngine, build_jamison_imbusch_ruby_spec, matrix_expm
from .ruby_pair import RubyPairModel
from .substitutional_lattice import generate_substitutional_lattice


# ============================================================================
# 1. Declarative KMC Specification & Upfront Resource Estimation
# ============================================================================


@dataclass(frozen=True)
class ExcitationKMCSpec:
    """Declarative specification for disordered-lattice excitation migration KMC (`F10`)."""

    structure_or_cif: CrystalStructure | str | Path = "corundum"
    supercell: Tuple[int, int, int] = (14, 14, 5)
    target_element: str = "Al"
    anion_element: str | None = "O"
    dopant: str = "Cr"
    concentration: float = 0.01
    sro_alpha_1nn: float = 0.0
    max_cluster_shell: int = 4
    max_shell_distance_A: float = 3.70

    # Strain disorder on single-ion ^2E energies [K]
    strain_sigma_K: float = 15.0
    strain_corr_length_A: float = 0.0
    include_2Abar_sublevel: bool = True
    delta_2E_K: float = 41.7

    # Radiative rates [s^-1] and trap depths D_alpha [K] (trap energy = -D_alpha < 0 below Ebar=0)
    A_rad_R_per_s: float = 300.0
    A_rad_N1_per_s: float = 770.0
    A_rad_N2_per_s: float = 900.0
    A_rad_cluster_per_s: float = 2.0e4
    trap_depth_N1_K: float = 140.0
    trap_depth_N2_K: float = 100.0
    trap_depth_cluster_K: float = 250.0

    # Mapping from isolated pair shell index (1..4) to trap channel ('N1', 'N2', 'cluster')
    pair_shell_channels: Mapping[int, str] = field(
        default_factory=lambda: {1: "cluster", 2: "cluster", 3: "N1", 4: "N2"}
    )
    trap_degeneracies: Mapping[str, float] = field(
        default_factory=lambda: {"N1": 1.0, "N2": 1.0, "cluster": 1.0}
    )

    # Distance-dependent transfer law W_dist(r) [s^-1]
    distance_law: str = "multipole_6"  # "exchange", "multipole_6", "multipole_8", "multipole", or "custom"
    cutoff_radius_A: float = 14.0
    W0_exchange_per_s: float = 2.0e8
    bohr_radius_A: float = 1.20
    C6_A6_per_s: float = 2.0e8
    C8_A8_per_s: float = 0.0
    single_to_trap_prefactor: float = 1.0
    trap_min_distance_A: float | None = None  # optional soft-core short-range saturation on trap couplings
    max_trap_base_rate_per_s: float | None = None  # optional per-edge bare W_base cap on trap edges [s^-1]
    allow_trap_to_trap_hopping: bool = False
    custom_distance_fn: Callable[[np.ndarray], np.ndarray] | None = None

    # Phonon energy-mismatch factor F(Delta_K, T_K)
    phonon_exponent_p: float = 1.0
    donor_phonon_exponent_p: float | None = None  # falls back to phonon_exponent_p when None
    trap_phonon_exponent_p: float | None = None  # falls back to phonon_exponent_p when None
    phonon_ref_energy_K: float = 40.0
    homogeneous_width_K: float = 0.5  # regularizes p=0 at Delta -> 0 while preserving exact detailed balance

    # Optional F7 RubyPairModel acceptor ground-spin & excited-manifold hooks {channel_name: RubyPairSpec | str | dict}
    f7_acceptor_models: Mapping[str, Any] | None = None
    # (1, 2): ground spins with lines that keep the total spin; use (0, 1, 2, 3) for a pair with single_ion_strength > 0
    f7_allowed_spins: Tuple[int, ...] = (1, 2)
    f7_spin_floor: float = 0.05
    f7_excited_models: Mapping[str, Any] | None = None
    f7_zpl_window_cm_inv: float | None = None

    # Pumping & KMC controls
    pump_mode: str = "single_only"  # "single_only" or "all_ions"
    closed_system: bool = False  # True -> A_rad = 0 everywhere (Boltzmann equilibration test)
    n_walkers_per_realization: int = 2000
    n_realizations: int = 8
    max_steps_per_walker: int = 25000
    max_time_s: float = 0.05
    normalize_at_K: float | None = 20.0
    seed: int = 2026

    def __post_init__(self) -> None:
        # Normalize JSON-deserialized collections (stringified int keys, list -> tuple)
        if self.pair_shell_channels is not None:
            norm_psc = {int(k): str(v) for k, v in self.pair_shell_channels.items()}
            object.__setattr__(self, "pair_shell_channels", norm_psc)
        object.__setattr__(self, "supercell", tuple(int(x) for x in self.supercell))
        object.__setattr__(self, "f7_allowed_spins", tuple(int(x) for x in self.f7_allowed_spins))

        law = str(self.distance_law).strip().lower()
        valid_laws = {
            "exchange",
            "multipole_6",
            "dipole_dipole",
            "c6",
            "multipole_8",
            "dipole_quadrupole",
            "c8",
            "multipole",
            "custom",
        }
        if law not in valid_laws:
            raise ValueError(
                f"Unknown distance_law {self.distance_law!r}; expected one of {sorted(valid_laws)}."
            )
        if law in ("multipole_8", "dipole_quadrupole", "c8") and float(self.C8_A8_per_s) <= 0.0:
            raise ValueError(
                f"distance_law={self.distance_law!r} requires C8_A8_per_s > 0 (got {self.C8_A8_per_s})."
            )
        pm = str(self.pump_mode).strip().lower()
        if pm not in ("single_only", "all_ions"):
            raise ValueError(
                f"Unknown pump_mode {self.pump_mode!r}; expected 'single_only' or 'all_ions'."
            )
        if self.normalize_at_K is not None and float(self.normalize_at_K) <= 0.0:
            raise ValueError(f"normalize_at_K must be strictly positive or None, got {self.normalize_at_K}.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not isinstance(self.structure_or_cif, str):
            d["structure_or_cif"] = str(self.structure_or_cif)
        d["custom_distance_fn"] = self.custom_distance_fn.__name__ if self.custom_distance_fn is not None else None

        def _ser_pair_entry(val: Any) -> Any:
            if isinstance(val, str):
                return val
            if isinstance(val, Mapping):
                return dict(val)
            if hasattr(val, "to_dict") and callable(val.to_dict):
                return val.to_dict()
            if hasattr(val, "spec") and is_dataclass(val.spec):
                return asdict(val.spec)
            if is_dataclass(val):
                return asdict(val)
            return str(val)

        if self.f7_acceptor_models is not None:
            d["f7_acceptor_models"] = {str(k): _ser_pair_entry(v) for k, v in self.f7_acceptor_models.items()}
        if self.f7_excited_models is not None:
            d["f7_excited_models"] = {str(k): _ser_pair_entry(v) for k, v in self.f7_excited_models.items()}
        return d


def estimate_excitation_kmc_resources(
    spec: ExcitationKMCSpec | Mapping[str, Any],
    *,
    solver: str = "kmc",
    n_temperatures: int = 12,
) -> Dict[str, Any]:
    """
    Estimates memory footprint [`MiB`] and 1-CPU wall-clock runtime [`s`] before launching a
    disordered-lattice excitation migration calculation (`F10` acceptance criterion 5).
    """
    sp = spec if isinstance(spec, ExcitationKMCSpec) else ExcitationKMCSpec(**{
        k: v for k, v in spec.items() if k in ExcitationKMCSpec.__dataclass_fields__
    })
    l1, l2, l3 = (int(sp.supercell[0]), int(sp.supercell[1]), int(sp.supercell[2]))
    # Corundum conventional hexagonal cell has 12 Al sites; estimate generically from structure if fast
    sites_per_cell = 12
    if isinstance(sp.structure_or_cif, CrystalStructure):
        sites_per_cell = max(1, sum(1 for s in sp.structure_or_cif.sites if s.element.lower() == sp.target_element.lower()))
    n_sublattice = l1 * l2 * l3 * sites_per_cell
    n_dop_est = max(1, int(round(float(sp.concentration) * float(n_sublattice))))
    # Expected neighbors within cutoff sphere in corundum (~0.047 Al/A^3 * x)
    vol_sphere = (4.0 / 3.0) * math.pi * (float(sp.cutoff_radius_A) ** 3)
    avg_degree = max(4.0, min(float(n_dop_est), 0.047 * float(sp.concentration) * vol_sphere))
    k_pad = int(math.ceil(avg_degree * 2.2 + 8.0))

    s_low = str(solver).strip().lower()
    if s_low in ("auto", "bkl", "gillespie", "kmc"):
        s_key = "kmc"
    elif s_low in ("master_equation", "me", "direct"):
        s_key = "master_equation"
    else:
        s_key = s_low

    n_real = max(1, int(sp.n_realizations))
    n_temp = max(1, int(n_temperatures))
    n_walk = max(1, int(sp.n_walkers_per_realization))

    if s_key == "master_equation":
        eligible = bool(n_dop_est <= 4000)
        reason = (
            f"Direct dense linear-system Master Equation applies (estimated nodes N ~ {n_dop_est:,d} <= 4,000)."
            if eligible
            else f"Refused for dense Master Equation: N ~ {n_dop_est:,d} exceeds 4,000-node dense limit; use rejection-free BKL 'kmc'."
        )
        mem_mib = max(0.5, (float(n_dop_est) ** 2 * 8.0 * 3.0) / (1024.0 * 1024.0))
        time_s = n_real * (0.004 + n_temp * 1.2e-10 * (float(n_dop_est) ** 3))
    else:
        eligible = bool(n_dop_est <= 100000)
        reason = (
            f"Vectorized rejection-free BKL/Gillespie KMC applies (sublattice sites = {n_sublattice:,d}, "
            f"estimated Cr nodes N ~ {n_dop_est:,d}, avg degree ~ {avg_degree:.1f}, {n_walk:,d} walkers x {n_real} realizations)."
        )
        table_bytes = float(n_dop_est) * float(k_pad) * (8.0 + 4.0 + 24.0)
        walker_bytes = float(n_walk) * 128.0
        mem_mib = max(0.5, (table_bytes + walker_bytes) / (1024.0 * 1024.0) + 1.0)
        # Empirical vectorized NumPy BKL throughput ~2.5e7 walker-jumps/s + O(N * deg) graph build
        est_jumps_per_walker = min(float(sp.max_steps_per_walker), 120.0)
        time_s = n_real * (
            0.005 + 2.0e-6 * float(n_dop_est) * avg_degree
            + n_temp * (float(n_walk) * est_jumps_per_walker / 2.0e7 + 0.0015)
        )

    return {
        "family": "excitation_kmc",
        "solver": s_key,
        "eligible": eligible,
        "reason": reason,
        "n_sublattice_sites_estimated": int(n_sublattice),
        "n_dopant_nodes_estimated": int(n_dop_est),
        "estimated_average_degree": round(avg_degree, 2),
        "n_realizations": n_real,
        "n_temperatures": n_temp,
        "n_walkers_per_realization": n_walk,
        "estimated_memory_mib": round(mem_mib, 3),
        "estimated_wall_time_s": round(time_s, 4),
    }


# ============================================================================
# 2. Disordered Excitation Network Construction & Detailed-Balance Rates
# ============================================================================


@dataclass
class DisorderedExcitationNetwork:
    """
    One static disorder realization of the coarse-grained single-ion + pair/cluster trap network
    with periodic minimum-image geometry (`F10`).
    """

    spec: ExcitationKMCSpec
    realization_seed: int
    lattice_summary: Dict[str, Any]
    n_nodes: int
    node_positions_A: np.ndarray  # (N, 3)
    node_channels: List[str]  # "R", "N1", "N2", or "cluster"
    node_channel_ids: np.ndarray  # (N,) int32: 0="R", 1="N1", 2="N2", 3="cluster"
    node_is_trap: np.ndarray  # (N,) bool
    node_member_counts: np.ndarray  # (N,) int32 (1 for single, 2 for pair, >=3 for cluster)
    node_energies_K: np.ndarray  # (N,) site/trap energies relative to bare single Ebar = 0 [K]
    node_A_rad_per_s: np.ndarray  # (N,) radiative emission rates [s^-1]
    node_base_degeneracy: np.ndarray  # (N,) static degeneracy g_u
    pump_probabilities: np.ndarray  # (N,) normalized initial pump distribution sum = 1

    # Sparse directed graph (both u->v and v->u included explicitly)
    edge_src: np.ndarray  # (E,) int32
    edge_dst: np.ndarray  # (E,) int32
    edge_rev_idx: np.ndarray  # (E,) int32 index of reverse directed edge v->u
    edge_dist_A: np.ndarray  # (E,) float64
    edge_dr_A: np.ndarray  # (E, 3) minimum-image displacement vector r_dst - r_src [A]
    edge_base_rate_per_s: np.ndarray  # (E,) symmetric bare distance coupling W_dist(r) [s^-1]


_CHANNEL_TO_ID: Dict[str, int] = {"R": 0, "N1": 1, "N2": 2, "cluster": 3}
_ID_TO_CHANNEL: Tuple[str, ...] = ("R", "N1", "N2", "cluster")


def _minimum_image_displacements(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    supercell_lat: np.ndarray,
    inv_supercell_lat: np.ndarray,
) -> np.ndarray:
    """
    Computes periodic minimum-image displacement vectors `r_b - r_a` [`Angstrom`] for arbitrary
    triclinic/hexagonal/orthorhombic supercells by checking the `27` nearest Bravais images around
    the rounded fractional difference.
    """
    raw = coords_b - coords_a  # (..., 3)
    df = raw @ inv_supercell_lat
    df_wrapped = df - np.round(df)
    base_cart = df_wrapped @ supercell_lat
    # For hexagonal 120-deg cells, fractional rounding can differ by +-1 image near Voronoi corners
    best_cart = base_cart.copy()
    best_d2 = np.sum(best_cart * best_cart, axis=-1)
    for s1 in (-1, 0, 1):
        for s2 in (-1, 0, 1):
            for s3 in (-1, 0, 1):
                if s1 == 0 and s2 == 0 and s3 == 0:
                    continue
                sh = s1 * supercell_lat[0] + s2 * supercell_lat[1] + s3 * supercell_lat[2]
                cand = base_cart + sh
                d2 = np.sum(cand * cand, axis=-1)
                imp = d2 < best_d2 - 1.0e-12
                if np.any(imp):
                    best_d2 = np.where(imp, d2, best_d2)
                    best_cart[imp] = cand[imp]
    return best_cart


def _evaluate_distance_coupling(dist_A: np.ndarray, spec: ExcitationKMCSpec) -> np.ndarray:
    law = str(spec.distance_law).strip().lower()
    r = np.maximum(1.0e-6, np.asarray(dist_A, dtype=np.float64))
    if spec.custom_distance_fn is not None or law == "custom":
        if spec.custom_distance_fn is None:
            raise ValueError("distance_law='custom' requires custom_distance_fn to be provided.")
        out = np.asarray(spec.custom_distance_fn(r), dtype=np.float64)
    elif law == "exchange":
        out = float(spec.W0_exchange_per_s) * np.exp(-2.0 * r / max(1.0e-6, float(spec.bohr_radius_A)))
    elif law in ("multipole_6", "dipole_dipole", "c6"):
        out = float(spec.C6_A6_per_s) / (r ** 6)
    elif law in ("multipole_8", "dipole_quadrupole", "c8"):
        if float(spec.C8_A8_per_s) <= 0.0:
            raise ValueError(
                f"distance_law={spec.distance_law!r} requires C8_A8_per_s > 0 (got {spec.C8_A8_per_s})."
            )
        out = float(spec.C8_A8_per_s) / (r ** 8)
    elif law == "multipole":
        out = float(spec.C6_A6_per_s) / (r ** 6) + float(spec.C8_A8_per_s) / (r ** 8)
    else:
        raise ValueError(
            f"Unknown distance_law {spec.distance_law!r}; expected 'exchange', 'multipole_6', 'multipole_8', 'multipole', or 'custom'."
        )
    if np.any(out < 0.0):
        raise ValueError("Distance transfer coupling W(r) must be non-negative everywhere.")
    return out


def build_excitation_network(
    spec: ExcitationKMCSpec,
    *,
    realization_seed: int | None = None,
) -> DisorderedExcitationNetwork:
    """
    Builds one disordered periodic `Cr` excitation network from `F11` (`generate_substitutional_lattice`),
    merging each connected pair/cluster into a trap center while retaining exact ion-to-ion minimum-image
    couplings between single ions and all member ions of every trap (`F10`).
    """
    r_seed = int(spec.seed if realization_seed is None else realization_seed)
    ss = np.random.SeedSequence(r_seed)
    child_lat, child_strain = ss.spawn(2)
    lat_seed = int(child_lat.generate_state(1, dtype=np.uint32)[0])
    rng_strain = np.random.default_rng(child_strain)

    lat_data = generate_substitutional_lattice(
        spec.structure_or_cif,
        supercell=spec.supercell,
        target_element=spec.target_element,
        anion_element=spec.anion_element,
        dopant=spec.dopant,
        concentration=spec.concentration,
        max_shell_distance_A=spec.max_shell_distance_A,
        max_cluster_shell=spec.max_cluster_shell,
        sro_alpha_1nn=spec.sro_alpha_1nn,
        seed=lat_seed,
    )
    super_lat = lat_data["supercell_lattice_vectors_A"]
    inv_super_lat = np.linalg.inv(super_lat)
    m_dop = int(lat_data["n_dopants"])
    if m_dop == 0:
        raise ValueError("Substitutional lattice realization contains 0 dopant ions; increase supercell or concentration.")

    dop_coords = lat_data["dopant_coords_A"]  # (M, 3)
    dop_roles: List[str] = lat_data["dopant_roles"]
    dop_pair_shell = lat_data["dopant_pair_shell"]

    # Group connected pair / cluster ions into coarse-grained trap nodes using minimum-image proximity
    # Single ions become 1-ion nodes; pair/cluster components become multi-ion trap nodes.
    # Reconstruct connected components among non-single ions within max_shell_distance_A:
    non_single_idx = [i for i, r in enumerate(dop_roles) if r != "single"]
    ion_to_node = np.full(m_dop, -1, dtype=np.int32)
    node_members: List[List[int]] = []
    node_channels: List[str] = []

    for i, role in enumerate(dop_roles):
        if role == "single":
            ion_to_node[i] = len(node_members)
            node_members.append([i])
            node_channels.append("R")

    if non_single_idx:
        ns_arr = np.array(non_single_idx, dtype=np.int32)
        ns_coords = dop_coords[ns_arr]
        dr_ns = _minimum_image_displacements(
            ns_coords[:, None, :], ns_coords[None, :, :], super_lat, inv_super_lat
        )
        d_ns = np.linalg.norm(dr_ns, axis=-1)
        r_bond_cut = float(spec.max_shell_distance_A) + 0.05
        visited = np.zeros(len(non_single_idx), dtype=bool)
        for loc_start in range(len(non_single_idx)):
            if visited[loc_start]:
                continue
            comp_locs = [loc_start]
            visited[loc_start] = True
            stack = [loc_start]
            while stack:
                u_l = stack.pop()
                nbs = np.where((~visited) & (d_ns[u_l] > 1.0e-6) & (d_ns[u_l] <= r_bond_cut))[0]
                for v_l in nbs:
                    visited[int(v_l)] = True
                    stack.append(int(v_l))
                    comp_locs.append(int(v_l))
            members_ion = [int(ns_arr[idx_l]) for idx_l in comp_locs]
            nid = len(node_members)
            for m_i in members_ion:
                ion_to_node[m_i] = nid
            node_members.append(members_ion)
            if len(members_ion) == 2:
                sh_idx = int(dop_pair_shell[members_ion[0]])
                ch = str(spec.pair_shell_channels.get(sh_idx, "cluster"))
            else:
                ch = "cluster"
            node_channels.append(ch)

    n_nodes = len(node_members)
    node_pos = np.zeros((n_nodes, 3), dtype=np.float64)
    node_mem_counts = np.zeros(n_nodes, dtype=np.int32)
    node_ch_ids = np.zeros(n_nodes, dtype=np.int32)
    node_is_trap = np.zeros(n_nodes, dtype=bool)
    node_A_rad = np.zeros(n_nodes, dtype=np.float64)
    node_deg = np.ones(n_nodes, dtype=np.float64)
    node_energies = np.zeros(n_nodes, dtype=np.float64)

    for nid, mems in enumerate(node_members):
        node_mem_counts[nid] = len(mems)
        ch = node_channels[nid]
        cid = _CHANNEL_TO_ID[ch]
        node_ch_ids[nid] = cid
        if len(mems) == 1:
            node_pos[nid] = dop_coords[mems[0]]
        else:
            ref_p = dop_coords[mems[0]]
            rels = _minimum_image_displacements(
                np.broadcast_to(ref_p, (len(mems), 3)),
                dop_coords[mems],
                super_lat,
                inv_super_lat,
            )
            node_pos[nid] = ref_p + np.mean(rels, axis=0)
        if ch == "R":
            node_is_trap[nid] = False
            node_A_rad[nid] = 0.0 if spec.closed_system else float(spec.A_rad_R_per_s)
            node_deg[nid] = 1.0
        elif ch == "N1":
            node_is_trap[nid] = True
            node_A_rad[nid] = 0.0 if spec.closed_system else float(spec.A_rad_N1_per_s)
            node_energies[nid] = -float(spec.trap_depth_N1_K)
            node_deg[nid] = float(spec.trap_degeneracies.get("N1", 1.0))
        elif ch == "N2":
            node_is_trap[nid] = True
            node_A_rad[nid] = 0.0 if spec.closed_system else float(spec.A_rad_N2_per_s)
            node_energies[nid] = -float(spec.trap_depth_N2_K)
            node_deg[nid] = float(spec.trap_degeneracies.get("N2", 1.0))
        else:
            node_is_trap[nid] = True
            node_A_rad[nid] = 0.0 if spec.closed_system else float(spec.A_rad_cluster_per_s)
            node_energies[nid] = -float(spec.trap_depth_cluster_K)
            node_deg[nid] = float(spec.trap_degeneracies.get("cluster", 1.0))

    # Assign Gaussian strain shifts delta_eps_i [K] to single-ion nodes (with optional spatial correlation)
    single_nids = np.where(~node_is_trap)[0]
    sigma_k = float(spec.strain_sigma_K)
    if sigma_k > 0.0 and single_nids.size > 0:
        z_raw = rng_strain.normal(0.0, 1.0, size=single_nids.size)
        xi_A = float(spec.strain_corr_length_A)
        if xi_A > 1.0e-6 and single_nids.size > 1:
            s_pos = node_pos[single_nids]
            dr_ss = _minimum_image_displacements(
                s_pos[:, None, :], s_pos[None, :, :], super_lat, inv_super_lat
            )
            d2_ss = np.sum(dr_ss * dr_ss, axis=-1)
            w_ker = np.exp(-0.5 * d2_ss / (xi_A * xi_A))
            # Normalize each row by L2 norm so Var(sum_j K_ij z_j) = sum_j K_ij^2 = 1 identically!
            row_l2 = np.maximum(1.0e-15, np.linalg.norm(w_ker, axis=1, keepdims=True))
            z_corr = (w_ker / row_l2) @ z_raw
            node_energies[single_nids] = sigma_k * z_corr
        else:
            node_energies[single_nids] = sigma_k * z_raw

    # Initial optical pump distribution
    if str(spec.pump_mode).strip().lower() == "single_only":
        if single_nids.size > 0:
            pump = np.where(~node_is_trap, 1.0, 0.0)
        else:
            pump = node_mem_counts.astype(np.float64)
    else:
        pump = node_mem_counts.astype(np.float64)
    pump = pump / max(1.0e-30, float(np.sum(pump)))

    # Build periodic spatial cell list over all M dopant ions within `cutoff_radius_A`
    # For M <= 3,500, vectorized block pairwise minimum-image distance is sub-10ms; for larger M,
    # 3D fractional bin grid keeps memory & time strictly O(M * avg_degree)!
    r_cut = float(spec.cutoff_radius_A)
    frac_all = (dop_coords @ inv_super_lat) % 1.0
    perp_lengths = 1.0 / np.linalg.norm(inv_super_lat, axis=0)
    nb1 = max(1, int(math.floor(perp_lengths[0] / max(r_cut, 1.0e-3))))
    nb2 = max(1, int(math.floor(perp_lengths[1] / max(r_cut, 1.0e-3))))
    nb3 = max(1, int(math.floor(perp_lengths[2] / max(r_cut, 1.0e-3))))

    pair_couplings: Dict[Tuple[int, int], Tuple[float, np.ndarray, float]] = {}
    # Maps undirected `(u_node, v_node)` (`u < v`) -> `(sum_W_base, weighted_dr_uv, min_dist)`
    trap_r_min = float(spec.trap_min_distance_A) if spec.trap_min_distance_A is not None else None
    w_at_trap_r_min = (
        float(_evaluate_distance_coupling(np.array([trap_r_min], dtype=np.float64), spec)[0])
        if trap_r_min is not None
        else None
    )

    need_multi_image = r_cut > 0.5 * float(np.min(perp_lengths)) - 1.0e-9
    if need_multi_image:
        k1 = int(math.ceil(r_cut / max(1.0e-6, float(perp_lengths[0])) + 0.5))
        k2 = int(math.ceil(r_cut / max(1.0e-6, float(perp_lengths[1])) + 0.5))
        k3 = int(math.ceil(r_cut / max(1.0e-6, float(perp_lengths[2])) + 0.5))
        n_shifts = (2 * k1 + 1) * (2 * k2 + 1) * (2 * k3 + 1)
        if n_shifts <= 1029 and m_dop <= 1800:
            shift_vecs = [
                n1 * super_lat[0] + n2 * super_lat[1] + n3 * super_lat[2]
                for n1 in range(-k1, k1 + 1)
                for n2 in range(-k2, k2 + 1)
                for n3 in range(-k3, k3 + 1)
            ]
        else:
            warnings.warn(
                f"cutoff_radius_A={r_cut:.3g} A exceeds half the minimum periodic cell thickness "
                f"({0.5 * float(np.min(perp_lengths)):.3g} A) for a large system (M={m_dop}); "
                "using minimum-image convention only, which underestimates transfer rates across periodic boundaries.",
                UserWarning,
                stacklevel=2,
            )
            shift_vecs = [np.zeros(3, dtype=np.float64)]
            need_multi_image = False
    else:
        shift_vecs = [np.zeros(3, dtype=np.float64)]

    if need_multi_image or nb1 * nb2 * nb3 <= 27 or m_dop <= 1800:
        # Block vectorized all-pairs search (summing all periodic images within r_cut when r_cut > half cell)
        blk = 600
        for i0 in range(0, m_dop, blk):
            i1 = min(m_dop, i0 + blk)
            dr_blk_base = _minimum_image_displacements(
                dop_coords[i0:i1, None, :], dop_coords[None, :, :], super_lat, inv_super_lat
            )
            for s_vec in shift_vecs:
                dr_blk = dr_blk_base if not need_multi_image else (dr_blk_base + s_vec[None, None, :])
                d_blk = np.linalg.norm(dr_blk, axis=-1)
                li_arr, j_arr = np.where((d_blk > 1.0e-6) & (d_blk <= r_cut))
                i_arr = li_arr + i0
                keep = i_arr < j_arr
                i_arr = i_arr[keep]
                j_arr = j_arr[keep]
                li_arr = li_arr[keep]
                if i_arr.size == 0:
                    continue
                d_keep = d_blk[li_arr, j_arr]
                w_keep = _evaluate_distance_coupling(d_keep, spec)
                for k_idx in range(i_arr.size):
                    ia = int(i_arr[k_idx])
                    ib = int(j_arr[k_idx])
                    nu = int(ion_to_node[ia])
                    nv = int(ion_to_node[ib])
                    if nu == nv:
                        continue
                    if node_is_trap[nu] and node_is_trap[nv] and not spec.allow_trap_to_trap_hopping:
                        continue
                    d_val = float(d_keep[k_idx])
                    w_val = float(w_keep[k_idx])
                    if (node_is_trap[nu] or node_is_trap[nv]) and trap_r_min is not None and d_val < trap_r_min:
                        w_val = float(w_at_trap_r_min)
                    if node_is_trap[nu] != node_is_trap[nv]:
                        w_val *= float(spec.single_to_trap_prefactor)
                    if w_val <= 0.0:
                        continue
                    dr_vec = dr_blk[int(li_arr[k_idx]), ib]
                    if nu > nv:
                        nu, nv = nv, nu
                        dr_vec = -dr_vec
                    key = (nu, nv)
                    if key not in pair_couplings:
                        pair_couplings[key] = (w_val, w_val * dr_vec, d_val)
                    else:
                        w_old, wdr_old, d_old = pair_couplings[key]
                        pair_couplings[key] = (w_old + w_val, wdr_old + w_val * dr_vec, min(d_old, d_val))
    else:
        bins: Dict[Tuple[int, int, int], List[int]] = {}
        b_idx = np.floor(frac_all * np.array([nb1, nb2, nb3], dtype=np.float64)).astype(np.int32)
        b_idx[:, 0] = np.clip(b_idx[:, 0], 0, nb1 - 1)
        b_idx[:, 1] = np.clip(b_idx[:, 1], 0, nb2 - 1)
        b_idx[:, 2] = np.clip(b_idx[:, 2], 0, nb3 - 1)
        for idx_m in range(m_dop):
            key_b = (int(b_idx[idx_m, 0]), int(b_idx[idx_m, 1]), int(b_idx[idx_m, 2]))
            bins.setdefault(key_b, []).append(idx_m)

        neighbor_offsets = [
            (d1, d2, d3) for d1 in (-1, 0, 1) for d2 in (-1, 0, 1) for d3 in (-1, 0, 1)
        ]
        for key_a, list_a in bins.items():
            arr_a = np.array(list_a, dtype=np.int32)
            cand_b: set[int] = set()
            for d1, d2, d3 in neighbor_offsets:
                kb = ((key_a[0] + d1) % nb1, (key_a[1] + d2) % nb2, (key_a[2] + d3) % nb3)
                for jb in bins.get(kb, ()):
                    cand_b.add(jb)
            if not cand_b:
                continue
            arr_b = np.array(sorted(cand_b), dtype=np.int32)
            dr_ab = _minimum_image_displacements(
                dop_coords[arr_a, None, :], dop_coords[None, arr_b, :], super_lat, inv_super_lat
            )
            d_ab = np.linalg.norm(dr_ab, axis=-1)
            la, lb = np.where((d_ab > 1.0e-6) & (d_ab <= r_cut))
            ia_full = arr_a[la]
            ib_full = arr_b[lb]
            keep = ia_full < ib_full
            la, lb = la[keep], lb[keep]
            ia_full, ib_full = ia_full[keep], ib_full[keep]
            if ia_full.size == 0:
                continue
            d_keep = d_ab[la, lb]
            w_keep = _evaluate_distance_coupling(d_keep, spec)
            for k_idx in range(ia_full.size):
                nu = int(ion_to_node[int(ia_full[k_idx])])
                nv = int(ion_to_node[int(ib_full[k_idx])])
                if nu == nv:
                    continue
                if node_is_trap[nu] and node_is_trap[nv] and not spec.allow_trap_to_trap_hopping:
                    continue
                d_val = float(d_keep[k_idx])
                w_val = float(w_keep[k_idx])
                if (node_is_trap[nu] or node_is_trap[nv]) and trap_r_min is not None and d_val < trap_r_min:
                    w_val = float(w_at_trap_r_min)
                if node_is_trap[nu] != node_is_trap[nv]:
                    w_val *= float(spec.single_to_trap_prefactor)
                if w_val <= 0.0:
                    continue
                dr_vec = dr_ab[int(la[k_idx]), int(lb[k_idx])]
                if nu > nv:
                    nu, nv = nv, nu
                    dr_vec = -dr_vec
                key = (nu, nv)
                if key not in pair_couplings:
                    pair_couplings[key] = (w_val, w_val * dr_vec, d_val)
                else:
                    w_old, wdr_old, d_old = pair_couplings[key]
                    pair_couplings[key] = (w_old + w_val, wdr_old + w_val * dr_vec, min(d_old, d_val))

    # Flatten undirected pairs into directed edges (2*E_undir) sorted by edge_src
    n_undir = len(pair_couplings)
    raw_src = np.zeros(2 * n_undir, dtype=np.int32)
    raw_dst = np.zeros(2 * n_undir, dtype=np.int32)
    raw_partner_id = np.zeros(2 * n_undir, dtype=np.int32)
    raw_dist = np.zeros(2 * n_undir, dtype=np.float64)
    raw_dr = np.zeros((2 * n_undir, 3), dtype=np.float64)
    raw_w = np.zeros(2 * n_undir, dtype=np.float64)
    max_trap_w = float(spec.max_trap_base_rate_per_s) if spec.max_trap_base_rate_per_s is not None else None

    for p_idx, ((nu, nv), (w_sum, wdr_sum, d_min)) in enumerate(sorted(pair_couplings.items())):
        dr_eff = wdr_sum / max(1.0e-30, w_sum)
        w_use = min(w_sum, max_trap_w) if (max_trap_w is not None and (node_is_trap[nu] or node_is_trap[nv])) else w_sum
        e_fwd = 2 * p_idx
        e_bwd = 2 * p_idx + 1
        raw_src[e_fwd], raw_dst[e_fwd] = nu, nv
        raw_src[e_bwd], raw_dst[e_bwd] = nv, nu
        raw_partner_id[e_fwd] = e_bwd
        raw_partner_id[e_bwd] = e_fwd
        raw_dist[e_fwd] = raw_dist[e_bwd] = d_min
        raw_dr[e_fwd] = dr_eff
        raw_dr[e_bwd] = -dr_eff
        raw_w[e_fwd] = raw_w[e_bwd] = w_use

    order = np.argsort(raw_src, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size, dtype=np.int32)

    return DisorderedExcitationNetwork(
        spec=spec,
        realization_seed=r_seed,
        lattice_summary={
            "n_sublattice_sites": lat_data["n_sublattice_sites"],
            "n_dopants": lat_data["n_dopants"],
            "concentration_realized": lat_data["concentration_realized"],
            "counts": lat_data["counts"],
            "fractions": lat_data["fractions"],
        },
        n_nodes=n_nodes,
        node_positions_A=node_pos,
        node_channels=node_channels,
        node_channel_ids=node_ch_ids,
        node_is_trap=node_is_trap,
        node_member_counts=node_mem_counts,
        node_energies_K=node_energies,
        node_A_rad_per_s=node_A_rad,
        node_base_degeneracy=node_deg,
        pump_probabilities=pump,
        edge_src=raw_src[order],
        edge_dst=raw_dst[order],
        edge_rev_idx=inv_order[raw_partner_id[order]],
        edge_dist_A=raw_dist[order],
        edge_dr_A=raw_dr[order],
        edge_base_rate_per_s=raw_w[order],
    )


def compute_network_transition_rates(
    net: DisorderedExcitationNetwork,
    temperature_K: float,
    *,
    f7_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_excited_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
) -> Dict[str, Any]:
    r"""
    Evaluates all directed hopping rates `W_{u -> v}(T)` [`s^-1`] and effective node degeneracies
    `g_u(T)` at temperature `T` [`K`], strictly enforcing exact detailed balance:
        `W_{u -> v}(T) / W_{v -> u}(T) = (g_v(T) / g_u(T)) * exp(-(eps_v - eps_u) / T)`.
    """
    t_k = float(temperature_K)
    if t_k <= 0.0:
        raise ValueError(f"Temperature must be strictly positive, got {t_k} K.")
    sp = net.spec

    if f7_callables is None and sp.f7_acceptor_models:
        f7_callables = _resolve_f7_callables(sp)
    if f7_excited_callables is None and sp.f7_excited_models:
        f7_excited_callables, _ = _resolve_f7_excited_callables(sp)

    # Effective thermal multiplicity g_u(T) of each node:
    # Single ions carry Z_S(T) = 1 + exp(-Delta_2E / T) when include_2Abar_sublevel=True;
    # Traps carry g_base * z_pair(T) where z_pair(T) = Z_exc(T) / Z_gnd(T) when f7_excited_models
    # are enabled. Acceptor spin-selection gating f_acc(T) is a symmetric kinetic gate multiplying
    # BOTH forward and reverse ion <-> pair rates so thermal equilibrium is strictly preserved.
    z_s = (1.0 + math.exp(-float(sp.delta_2E_K) / t_k)) if sp.include_2Abar_sublevel else 1.0
    g_base = net.node_base_degeneracy.copy()
    f_acc_node = np.ones(net.n_nodes, dtype=np.float64)
    z_exc_node = np.ones(net.n_nodes, dtype=np.float64)

    acc_factors: Dict[str, float] = {"N1": 1.0, "N2": 1.0, "cluster": 1.0}
    if f7_callables:
        for ch_name, fn_acc in f7_callables.items():
            val_acc = max(1.0e-12, float(fn_acc(t_k, {})))
            acc_factors[ch_name] = val_acc
            cid = _CHANNEL_TO_ID.get(ch_name)
            if cid is not None:
                f_acc_node[net.node_channel_ids == cid] *= val_acc

    exc_factors: Dict[str, float] = {"N1": 1.0, "N2": 1.0, "cluster": 1.0}
    if f7_excited_callables:
        for ch_name, fn_exc in f7_excited_callables.items():
            val_exc = max(1.0e-12, float(fn_exc(t_k, {})))
            exc_factors[ch_name] = val_exc
            cid = _CHANNEL_TO_ID.get(ch_name)
            if cid is not None:
                z_exc_node[net.node_channel_ids == cid] *= val_exc

    g_eff = g_base * z_exc_node
    g_eff[~net.node_is_trap] *= z_s

    if net.edge_src.size == 0:
        return {
            "edge_rates_per_s": np.zeros(0, dtype=np.float64),
            "node_g_eff": g_eff,
            "z_single": z_s,
            "acceptor_factors": acc_factors,
            "excited_partition_factors": exc_factors,
            "max_detailed_balance_rel_error": 0.0,
        }

    u = net.edge_src
    v = net.edge_dst
    # Energy drop Delta_{u->v} = eps_u - eps_v (> 0 is downhill phonon emission)
    delta_uv = net.node_energies_K[u] - net.node_energies_K[v]
    abs_delta = np.abs(delta_uv)
    p_donor = float(sp.phonon_exponent_p if sp.donor_phonon_exponent_p is None else sp.donor_phonon_exponent_p)
    p_trap = float(sp.phonon_exponent_p if sp.trap_phonon_exponent_p is None else sp.trap_phonon_exponent_p)
    e_ref = max(1.0e-6, float(sp.phonon_ref_energy_K))
    eta_k = max(1.0e-6, float(sp.homogeneous_width_K))

    u_trap = net.node_is_trap[u]
    v_trap = net.node_is_trap[v]
    is_trap_edge = u_trap | v_trap
    p_edge = np.where(is_trap_edge, p_trap, p_donor)

    delta_reg = np.where(np.abs(p_edge - 1.0) > 1.0e-9, np.hypot(abs_delta, eta_k), np.maximum(abs_delta, 1.0e-7))
    x_ph = np.clip(delta_reg / t_k, 1.0e-11, 500.0)
    denom_bose = -np.expm1(-x_ph)
    rho_ph = (delta_reg / e_ref) ** p_edge
    f_emit = rho_ph / denom_bose

    boltz_uphill = np.where(delta_uv >= 0.0, 1.0, np.exp(np.clip(delta_uv / t_k, -500.0, 0.0)))

    w_mult = np.ones(u.size, dtype=np.float64)
    st_mask = (~u_trap) & v_trap
    ts_mask = u_trap & (~v_trap)
    tt_mask = u_trap & v_trap
    if np.any(st_mask):
        w_mult[st_mask] = g_base[v[st_mask]] * f_acc_node[v[st_mask]]
    if np.any(ts_mask):
        w_mult[ts_mask] = (
            g_eff[v[ts_mask]] / np.maximum(1.0e-30, z_exc_node[u[ts_mask]])
        ) * f_acc_node[u[ts_mask]]
    if np.any(tt_mask):
        w_mult[tt_mask] = np.sqrt(g_eff[v[tt_mask]] / np.maximum(1.0e-30, g_eff[u[tt_mask]])) * np.sqrt(
            f_acc_node[u[tt_mask]] * f_acc_node[v[tt_mask]]
        )

    rates = net.edge_base_rate_per_s * w_mult * f_emit * boltz_uphill

    # Audit machine-precision detailed balance on all directed edge pairs
    rev = net.edge_rev_idx
    lhs = rates * g_eff[u] * np.exp(-np.clip((net.node_energies_K[u] - np.min(net.node_energies_K)) / t_k, 0.0, 500.0))
    rhs = rates[rev] * g_eff[v] * np.exp(-np.clip((net.node_energies_K[v] - np.min(net.node_energies_K)) / t_k, 0.0, 500.0))
    denom_db = np.maximum(1.0e-30, np.maximum(lhs, rhs))
    max_db_err = float(np.max(np.abs(lhs - rhs) / denom_db))

    return {
        "edge_rates_per_s": rates,
        "node_g_eff": g_eff,
        "z_single": z_s,
        "acceptor_factors": acc_factors,
        "excited_partition_factors": exc_factors,
        "max_detailed_balance_rel_error": max_db_err,
    }


# ============================================================================
# 3. Direct Master Equation Solver (Small-System Reference & Boltzmann Check)
# ============================================================================


def solve_excitation_network_master_equation(
    net: DisorderedExcitationNetwork,
    temperature_K: float,
    *,
    time_grid_s: Sequence[float] | None = None,
    f7_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_excited_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_zpl_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
) -> Dict[str, Any]:
    r"""
    Directly solves the continuous-time Master Equation `dP/dt = M P + pump` on `net` (`F10`
    acceptance criterion 2 & 3), returning steady-state populations, emission fractions & ratios,
    coarse-grained microscopic transfer rates `f_{1j}^{\mathrm{flux}}(T)`, and optional pulsed
    luminescence curves `I_c(t)`.
    """
    n = net.n_nodes
    if n > 4500:
        raise ValueError(f"Direct dense Master Equation is capped at 4,500 nodes (got {n}); use KMC.")

    t_k = float(temperature_K)
    if f7_zpl_callables is None and net.spec.f7_excited_models and net.spec.f7_zpl_window_cm_inv is not None:
        exc_c, zpl_c = _resolve_f7_excited_callables(net.spec)
        if f7_excited_callables is None:
            f7_excited_callables = exc_c
        f7_zpl_callables = zpl_c
    rt = compute_network_transition_rates(
        net, t_k, f7_callables=f7_callables, f7_excited_callables=f7_excited_callables
    )
    rates = rt["edge_rates_per_s"]
    g_eff = rt["node_g_eff"]
    zpl_factors: Dict[str, float] = {
        ch: (float(f7_zpl_callables[ch](t_k, {})) if (f7_zpl_callables and ch in f7_zpl_callables) else 1.0)
        for ch in ("R", "N1", "N2", "cluster")
    }

    m_mat = np.zeros((n, n), dtype=np.float64)
    if net.edge_src.size > 0:
        np.add.at(m_mat, (net.edge_dst, net.edge_src), rates)
    hop_out = np.sum(m_mat, axis=0)
    total_out = hop_out + net.node_A_rad_per_s
    m_mat[np.arange(n), np.arange(n)] = -total_out

    # Exact Boltzmann distribution on the network
    e_shift = net.node_energies_K - float(np.min(net.node_energies_K))
    w_boltz = g_eff * np.exp(-np.clip(e_shift / t_k, 0.0, 500.0))
    pi_boltz = w_boltz / max(1.0e-30, float(np.sum(w_boltz)))

    if net.spec.closed_system or float(np.max(net.node_A_rad_per_s)) <= 0.0:
        # Closed system: solve nullspace M P = 0 with sum(P) = 1 by replacing row 0 with ones
        a_sys = m_mat.copy()
        a_sys[0, :] = 1.0
        b_sys = np.zeros(n, dtype=np.float64)
        b_sys[0] = 1.0
        p_ss = np.linalg.solve(a_sys, b_sys)
        p_ss = np.maximum(0.0, p_ss)
        p_ss /= max(1.0e-30, float(np.sum(p_ss)))
        em_fracs = {"R": 0.0, "N1": 0.0, "N2": 0.0, "cluster": 0.0}
        ratios = {"N1/R": 0.0, "N2/R": 0.0, "N2/N1": 0.0}
    else:
        # Open steady state: (-M) tau_dwell = pump_probabilities
        # Notice tau_dwell[u] is the exact expected residence time [s] spent on node u per injected photon,
        # so sum_u A_rad[u] * tau_dwell[u] == 1.0 identically!
        tau_dwell = np.linalg.solve(-m_mat, net.pump_probabilities)
        tau_dwell = np.maximum(0.0, tau_dwell)
        em_by_node = net.node_A_rad_per_s * tau_dwell
        tot_em = max(1.0e-30, float(np.sum(em_by_node)))
        em_fracs = {
            ch: float(np.sum(em_by_node[net.node_channel_ids == cid])) / tot_em
            for ch, cid in _CHANNEL_TO_ID.items()
        }
        r_val = max(1.0e-30, em_fracs["R"] * zpl_factors["R"])
        n1_eff = em_fracs["N1"] * zpl_factors["N1"]
        n2_eff = em_fracs["N2"] * zpl_factors["N2"]
        n1_val = max(1.0e-30, n1_eff)
        ratios = {
            "N1/R": n1_eff / r_val,
            "N2/R": n2_eff / r_val,
            "N2/N1": n2_eff / n1_val if n1_eff > 1.0e-15 else 0.0,
        }
        p_ss = tau_dwell / max(1.0e-30, float(np.sum(tau_dwell)))

    # Coarse-grained single -> channel microscopic flux rate f_{1j}^{flux}(T) [s^-1]
    p_single_tot = float(np.sum(p_ss[~net.node_is_trap]))
    flux_rates: Dict[str, float] = {"N1": 0.0, "N2": 0.0, "cluster": 0.0}
    if net.edge_src.size > 0 and p_single_tot > 1.0e-30:
        u = net.edge_src
        v = net.edge_dst
        s_to_t = (~net.node_is_trap[u]) & net.node_is_trap[v]
        for ch_t in ("N1", "N2", "cluster"):
            cid_t = _CHANNEL_TO_ID[ch_t]
            mask_c = s_to_t & (net.node_channel_ids[v] == cid_t)
            if np.any(mask_c):
                flux_rates[ch_t] = float(np.sum(p_ss[u[mask_c]] * rates[mask_c])) / p_single_tot

    pulsed_out: Dict[str, Any] | None = None
    if time_grid_s is not None:
        t_arr = np.asarray(time_grid_s, dtype=np.float64).reshape(-1)
        pi_min = float(np.min(pi_boltz))
        pi_max = float(np.max(pi_boltz))
        use_sym_eigh = (pi_min > 1.0e-12 * max(1.0e-300, pi_max)) and (rt["max_detailed_balance_rel_error"] < 1.0e-8)
        if use_sym_eigh:
            # Symmetrize M via detailed-balance similarity transform S = diag(1 / sqrt(pi_boltz))
            # when well-conditioned (avoids catastrophic cancellation at ultra-low T).
            s_half = np.sqrt(np.maximum(1.0e-300, pi_boltz))
            s_inv_half = 1.0 / s_half
            m_sym = (s_inv_half[:, None] * m_mat) * s_half[None, :]
            m_sym = 0.5 * (m_sym + m_sym.T)
            evals, evecs = np.linalg.eigh(m_sym)
            evals = np.minimum(0.0, evals)
            c0 = evecs.T @ (s_inv_half * net.pump_probabilities)
            exp_lt = np.exp(evals[:, None] * t_arr[None, :])  # (N, T_grid)
            p_t = s_half[:, None] * (evecs @ (c0[:, None] * exp_lt))
            p_t = np.maximum(0.0, p_t)
        else:
            # Stiff / large Boltzmann dynamic range (e.g. T <= 4 K): use exact scaling-and-squaring
            # Padé matrix exponential sequentially along sorted time steps (probability-conserving).
            order_t = np.argsort(t_arr, kind="mergesort")
            p_t = np.zeros((n, t_arr.size), dtype=np.float64)
            p_cur = np.asarray(net.pump_probabilities, dtype=np.float64).copy()
            t_prev = 0.0
            for idx_t in order_t:
                t_val = float(t_arr[int(idx_t)])
                dt = t_val - t_prev
                if dt > 0.0:
                    p_cur = matrix_expm(m_mat * dt) @ p_cur
                    p_cur = np.maximum(0.0, p_cur)
                    t_prev = t_val
                p_t[:, int(idx_t)] = p_cur
        intensities: Dict[str, np.ndarray] = {}
        for ch, cid in _CHANNEL_TO_ID.items():
            mask_ch = net.node_channel_ids == cid
            intensities[ch] = (net.node_A_rad_per_s[mask_ch] @ p_t[mask_ch, :]).astype(np.float64)
        pulsed_out = {"time_s": t_arr, "intensities": intensities, "populations_t": p_t}

    return {
        "temperature_K": t_k,
        "steady_state_occupancy": p_ss,
        "boltzmann_occupancy": pi_boltz,
        "boltzmann_tv_distance": 0.5 * float(np.sum(np.abs(p_ss - pi_boltz))),
        "emission_fractions": em_fracs,
        "ratios": ratios,
        "zpl_branching_factors": zpl_factors,
        "flux_transfer_rates_per_s": flux_rates,
        "max_detailed_balance_rel_error": rt["max_detailed_balance_rel_error"],
        "pulsed": pulsed_out,
    }


# ============================================================================
# 4. Vectorized Rejection-Free BKL / Gillespie Single-Excitation KMC Solver
# ============================================================================


def _build_padded_bkl_tables(
    net: DisorderedExcitationNetwork,
    edge_rates: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Packs directed transition rates into padded `(N_nodes, K_max)` arrays for vectorized multi-walker
    BKL stepping on 1 CPU:
      - `total_exit_rate[u]` = `A_rad[u] + sum_v W_{u->v}` [`s^-1`]
      - `rad_prob[u]` = `A_rad[u] / total_exit_rate[u]`
      - `cum_prob[u, k]` = cumulative probability up to neighbor slot `k` (including `rad_prob[u]`)
      - `nbr_dst[u, k]` = destination node index (`int32`)
      - `nbr_dr[u, k, 3]` = minimum-image displacement vector [`Angstrom`]
    """
    n = net.n_nodes
    counts = np.bincount(net.edge_src, minlength=n) if net.edge_src.size > 0 else np.zeros(n, dtype=np.int64)
    k_max = max(1, int(np.max(counts)))

    nbr_dst = np.zeros((n, k_max), dtype=np.int32)
    nbr_rate = np.zeros((n, k_max), dtype=np.float64)
    nbr_dr = np.zeros((n, k_max, 3), dtype=np.float64)

    # edge_src is already sorted by build_excitation_network
    if net.edge_src.size > 0:
        starts = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        for u in range(n):
            s0, s1 = int(starts[u]), int(starts[u + 1])
            deg = s1 - s0
            if deg > 0:
                nbr_dst[u, :deg] = net.edge_dst[s0:s1]
                nbr_rate[u, :deg] = edge_rates[s0:s1]
                nbr_dr[u, :deg, :] = net.edge_dr_A[s0:s1, :]
            if deg < k_max:
                nbr_dst[u, deg:] = u

    hop_sum = np.sum(nbr_rate, axis=1)
    total_exit = net.node_A_rad_per_s + hop_sum
    safe_tot = np.where(total_exit > 0.0, total_exit, 1.0)
    rad_prob = np.where(total_exit > 0.0, net.node_A_rad_per_s / safe_tot, 0.0)
    cum_hop = np.cumsum(nbr_rate, axis=1) / safe_tot[:, None]
    cum_prob = rad_prob[:, None] + cum_hop
    # Guarantee final valid column >= 1.0 so search never overflows
    cum_prob[:, -1] = np.where(hop_sum > 0.0, np.maximum(cum_prob[:, -1], 1.0 + 1.0e-15), rad_prob)
    return total_exit, rad_prob, cum_prob, nbr_dst, nbr_dr


def _run_bkl_single_realization_one_temp(
    net: DisorderedExcitationNetwork,
    temperature_K: float,
    *,
    rng: np.random.Generator,
    time_grid_s: np.ndarray | None = None,
    f7_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_excited_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_zpl_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
) -> Dict[str, Any]:
    """Runs vectorized rejection-free BKL trajectories on `net` at one temperature `T`."""
    sp = net.spec
    rt = compute_network_transition_rates(
        net, temperature_K, f7_callables=f7_callables, f7_excited_callables=f7_excited_callables
    )
    zpl_factors: Dict[str, float] = {
        ch: (float(f7_zpl_callables[ch](float(temperature_K), {})) if (f7_zpl_callables and ch in f7_zpl_callables) else 1.0)
        for ch in ("R", "N1", "N2", "cluster")
    }
    edge_rates = rt["edge_rates_per_s"]
    g_eff = rt["node_g_eff"]
    total_exit, rad_prob, cum_prob, nbr_dst, nbr_dr = _build_padded_bkl_tables(net, edge_rates)

    n_walk = max(1, int(sp.n_walkers_per_realization))
    max_steps = max(1, int(sp.max_steps_per_walker))
    t_max = float(sp.max_time_s)
    closed = bool(sp.closed_system or float(np.max(net.node_A_rad_per_s)) <= 0.0)

    # Sample initial walker positions from `net.pump_probabilities`
    cum_pump = np.cumsum(net.pump_probabilities)
    cum_pump[-1] = 1.0
    u0 = rng.random(n_walk)
    pos = np.searchsorted(cum_pump, u0, side="right").astype(np.int32)
    pos = np.clip(pos, 0, net.n_nodes - 1)

    t_cur = np.zeros(n_walk, dtype=np.float64)
    disp = np.zeros((n_walk, 3), dtype=np.float64)
    active = np.ones(n_walk, dtype=bool)
    trapped_ever = net.node_is_trap[pos].copy()
    first_trap_time = np.where(trapped_ever, 0.0, np.nan)
    emit_channel = np.full(n_walk, -1, dtype=np.int32)
    emit_time = np.full(n_walk, np.nan, dtype=np.float64)

    # Dwell-time accumulator per node (gives exact Rao-Blackwellized AND raw count diagnostics;
    # we keep BOTH discrete photon emission counts AND continuous dwell times!)
    dwell_by_node = np.zeros(net.n_nodes, dtype=np.float64)
    ergodic_dwell_second_half = np.zeros(net.n_nodes, dtype=np.float64)
    t_half = 0.5 * t_max

    pulsed_acc: np.ndarray | None = None
    next_grid_idx: np.ndarray | None = None
    n_grid = 0
    if time_grid_s is not None and time_grid_s.size > 0:
        n_grid = int(time_grid_s.size)
        pulsed_acc = np.zeros((4, n_grid), dtype=np.float64)
        next_grid_idx = np.zeros(n_walk, dtype=np.int32)
        # Handle t_grid == 0.0 before any jump if t_grid[0] == 0
        while True:
            at_zero = (next_grid_idx < n_grid) & (time_grid_s[np.minimum(next_grid_idx, n_grid - 1)] <= 0.0)
            if not np.any(at_zero):
                break
            idxs_w = np.where(at_zero)[0]
            g_slots = next_grid_idx[idxs_w]
            ch_w = net.node_channel_ids[pos[idxs_w]]
            ar_w = net.node_A_rad_per_s[pos[idxs_w]]
            np.add.at(pulsed_acc, (ch_w, g_slots), ar_w)
            next_grid_idx[idxs_w] += 1

    total_jumps = 0
    for _step in range(max_steps):
        act_idx = np.where(active)[0]
        if act_idx.size == 0:
            break
        p_act = pos[act_idx]
        r_tot = total_exit[p_act]

        # Isolated zero-rate nodes (no neighbors and A_rad == 0) stay put until t_max
        stuck = r_tot <= 0.0
        if np.any(stuck):
            st_w = act_idx[stuck]
            dt_st = np.maximum(0.0, t_max - t_cur[st_w])
            np.add.at(dwell_by_node, pos[st_w], dt_st)
            dt_erg = np.maximum(0.0, t_max - np.maximum(t_cur[st_w], t_half))
            np.add.at(ergodic_dwell_second_half, pos[st_w], dt_erg)
            t_cur[st_w] = t_max
            active[st_w] = False
            act_idx = act_idx[~stuck]
            if act_idx.size == 0:
                break
            p_act = pos[act_idx]
            r_tot = total_exit[p_act]

        u_time = np.maximum(1.0e-300, rng.random(act_idx.size))
        dt = -np.log(u_time) / r_tot
        t_old = t_cur[act_idx]
        t_new = t_old + dt

        if closed:
            over_t = t_new >= t_max
            dt_eff = np.where(over_t, np.maximum(0.0, t_max - t_old), dt)
        else:
            over_t = np.zeros(act_idx.size, dtype=bool)
            dt_eff = dt

        np.add.at(dwell_by_node, p_act, dt_eff)
        if closed:
            t_cap = np.minimum(t_new, t_max)
            dt_erg = np.maximum(0.0, t_cap - np.maximum(t_old, t_half))
            np.add.at(ergodic_dwell_second_half, p_act, dt_erg)

        # Accumulate exact grid-time pulsed luminescence for any t_m in (t_old, t_new_eff]
        if pulsed_acc is not None and next_grid_idx is not None:
            t_end_grid = np.where(over_t, t_max, t_new)
            ng_sub = next_grid_idx[act_idx]
            has_g = (ng_sub < n_grid) & (time_grid_s[np.minimum(ng_sub, n_grid - 1)] <= t_end_grid)
            while np.any(has_g):
                sub_sel = np.where(has_g)[0]
                w_sel = act_idx[sub_sel]
                g_slots = next_grid_idx[w_sel]
                ch_w = net.node_channel_ids[pos[w_sel]]
                ar_w = net.node_A_rad_per_s[pos[w_sel]]
                np.add.at(pulsed_acc, (ch_w, g_slots), ar_w)
                next_grid_idx[w_sel] += 1
                ng_sub = next_grid_idx[act_idx]
                has_g = (ng_sub < n_grid) & (time_grid_s[np.minimum(ng_sub, n_grid - 1)] <= t_end_grid)

        if np.any(over_t):
            done_w = act_idx[over_t]
            t_cur[done_w] = t_max
            active[done_w] = False
            keep_m = ~over_t
            act_idx = act_idx[keep_m]
            p_act = p_act[keep_m]
            t_new = t_new[keep_m]
            if act_idx.size == 0:
                break

        t_cur[act_idx] = t_new
        u_ev = rng.random(act_idx.size)
        if closed:
            is_rad = np.zeros(act_idx.size, dtype=bool)
        else:
            is_rad = np.asarray(u_ev < rad_prob[p_act], dtype=bool)

        if np.any(is_rad):
            rad_w = act_idx[is_rad]
            p_rad = p_act[is_rad]
            emit_channel[rad_w] = net.node_channel_ids[p_rad]
            emit_time[rad_w] = t_cur[rad_w]
            active[rad_w] = False

        hop_mask = np.logical_not(is_rad)
        if np.any(hop_mask):
            hop_w = act_idx[hop_mask]
            p_hop = p_act[hop_mask]
            u_hop = u_ev[hop_mask]
            # Vectorized neighbor slot selection across all hopping walkers
            slots = np.sum(u_hop[:, None] > cum_prob[p_hop], axis=1)
            slots = np.clip(slots, 0, nbr_dst.shape[1] - 1)
            new_p = nbr_dst[p_hop, slots]
            disp[hop_w] += nbr_dr[p_hop, slots]
            pos[hop_w] = new_p
            total_jumps += int(hop_w.size)

            newly_trapped = (~trapped_ever[hop_w]) & net.node_is_trap[new_p]
            if np.any(newly_trapped):
                tr_w = hop_w[newly_trapped]
                trapped_ever[tr_w] = True
                first_trap_time[tr_w] = t_cur[tr_w]

    # For any walker that hit max_steps before radiating (open mode) or before t_max (closed mode),
    # record n_truncated_walkers explicitly.
    n_truncated = int(np.sum(active))
    if not closed and n_truncated > 0:
        rem_w = np.where(active)[0]
        emit_channel[rem_w] = net.node_channel_ids[pos[rem_w]]
        emit_time[rem_w] = t_cur[rem_w]

    # Emission counts from discrete stochastic BKL termination events
    if closed:
        e_shift = net.node_energies_K - float(np.min(net.node_energies_K))
        w_b = g_eff * np.exp(-np.clip(e_shift / float(temperature_K), 0.0, 500.0))
        pi_boltz = w_b / max(1.0e-30, float(np.sum(w_b)))
        tot_erg = float(np.sum(ergodic_dwell_second_half))
        if tot_erg > 1.0e-30:
            p_emp = ergodic_dwell_second_half / tot_erg
        else:
            p_emp = np.bincount(pos, minlength=net.n_nodes).astype(np.float64) / float(n_walk)
        tv_boltz = 0.5 * float(np.sum(np.abs(p_emp - pi_boltz)))
        em_fracs = {"R": 0.0, "N1": 0.0, "N2": 0.0, "cluster": 0.0}
        ratios = {"N1/R": 0.0, "N2/R": 0.0, "N2/N1": 0.0}
    else:
        pi_boltz = np.zeros(net.n_nodes, dtype=np.float64)
        p_emp = dwell_by_node / max(1.0e-30, float(np.sum(dwell_by_node)))
        tv_boltz = float("nan")
        counts_ch = np.bincount(np.clip(emit_channel, 0, 3), minlength=4).astype(np.float64)
        em_fracs = {ch: float(counts_ch[cid]) / float(n_walk) for ch, cid in _CHANNEL_TO_ID.items()}
        r_f = em_fracs["R"] * zpl_factors["R"]
        n1_f = em_fracs["N1"] * zpl_factors["N1"]
        n2_f = em_fracs["N2"] * zpl_factors["N2"]
        ratios = {
            "N1/R": (n1_f / r_f) if r_f > 0.0 else (float("inf") if n1_f > 0.0 else float("nan")),
            "N2/R": (n2_f / r_f) if r_f > 0.0 else (float("inf") if n2_f > 0.0 else float("nan")),
            "N2/N1": (n2_f / n1_f) if n1_f > 0.0 else (float("inf") if n2_f > 0.0 else float("nan")),
        }

    # Coarse-grained microscopic flux transfer rate from empirical KMC dwell times
    tau_single = float(np.sum(dwell_by_node[~net.node_is_trap]))
    flux_rates: Dict[str, float] = {"N1": 0.0, "N2": 0.0, "cluster": 0.0}
    if net.edge_src.size > 0 and tau_single > 1.0e-30:
        u = net.edge_src
        v = net.edge_dst
        s_to_t = (~net.node_is_trap[u]) & net.node_is_trap[v]
        for ch_t in ("N1", "N2", "cluster"):
            cid_t = _CHANNEL_TO_ID[ch_t]
            m_c = s_to_t & (net.node_channel_ids[v] == cid_t)
            if np.any(m_c):
                flux_rates[ch_t] = float(np.sum(dwell_by_node[u[m_c]] * edge_rates[m_c])) / tau_single

    msd_A2 = float(np.mean(np.sum(disp * disp, axis=1)))
    valid_trap_t = first_trap_time[np.isfinite(first_trap_time)]
    trap_stats = {
        "trapped_fraction": float(valid_trap_t.size) / float(n_walk),
        "mean_trapping_time_s": float(np.mean(valid_trap_t)) if valid_trap_t.size > 0 else float("nan"),
        "median_trapping_time_s": float(np.median(valid_trap_t)) if valid_trap_t.size > 0 else float("nan"),
        "q10_trapping_time_s": float(np.quantile(valid_trap_t, 0.10)) if valid_trap_t.size > 0 else float("nan"),
        "q90_trapping_time_s": float(np.quantile(valid_trap_t, 0.90)) if valid_trap_t.size > 0 else float("nan"),
    }

    pulsed_dict: Dict[str, np.ndarray] | None = None
    if pulsed_acc is not None:
        pulsed_dict = {
            ch: pulsed_acc[cid] / float(n_walk) for ch, cid in _CHANNEL_TO_ID.items()
        }

    return {
        "emission_fractions": em_fracs,
        "ratios": ratios,
        "msd_A2": msd_A2,
        "trapping_stats": trap_stats,
        "flux_transfer_rates_per_s": flux_rates,
        "empirical_occupancy": p_emp,
        "boltzmann_occupancy": pi_boltz,
        "boltzmann_tv_distance": tv_boltz,
        "total_jumps": total_jumps,
        "n_truncated_walkers": n_truncated,
        "max_detailed_balance_rel_error": rt["max_detailed_balance_rel_error"],
        "pulsed_intensities": pulsed_dict,
    }


def _jackknife_mean_and_se(samples: np.ndarray) -> Tuple[float, float]:
    """Leave-one-out Jackknife estimate and 1-sigma standard error along axis 0."""
    arr = np.asarray(samples, dtype=np.float64)
    m = arr.shape[0]
    mean_val = float(np.mean(arr))
    if m <= 1:
        return mean_val, float("nan")
    tot = float(np.sum(arr))
    jk_leaves = (tot - arr) / float(m - 1)
    jk_mean = float(np.mean(jk_leaves))
    var_jk = float((m - 1) / float(m) * np.sum((jk_leaves - jk_mean) ** 2))
    return mean_val, math.sqrt(max(0.0, var_jk))


def _jackknife_ratio_of_means(
    num_samples: np.ndarray,
    den_samples: np.ndarray,
    *,
    zero_den_as_zero: bool = False,
) -> Tuple[float, float]:
    """Jackknife ratio of disorder-averaged emission fractions `<I_a> / <I_b>`."""
    num = np.asarray(num_samples, dtype=np.float64)
    den = np.asarray(den_samples, dtype=np.float64)
    m = num.shape[0]
    mean_n = float(np.mean(num))
    mean_d = float(np.mean(den))
    if mean_d <= 1.0e-30:
        if zero_den_as_zero:
            return 0.0, (float("nan") if m <= 1 else 0.0)
        return (float("inf") if mean_n > 1.0e-30 else float("nan")), float("nan")
    r_full = mean_n / mean_d
    if m <= 1:
        return r_full, float("nan")
    jk_n = (float(np.sum(num)) - num) / float(m - 1)
    jk_d = (float(np.sum(den)) - den) / float(m - 1)
    if np.any(jk_d <= 1.0e-30):
        return r_full, float("nan")
    jk_r = jk_n / jk_d
    jk_bar = float(np.mean(jk_r))
    var_jk = float((m - 1) / float(m) * np.sum((jk_r - jk_bar) ** 2))
    return r_full, math.sqrt(max(0.0, var_jk))


def _resolve_f7_callables(
    spec: ExcitationKMCSpec,
) -> Dict[str, Callable[[float, Mapping[str, float]], float]]:
    if not spec.f7_acceptor_models:
        return {}
    out: Dict[str, Callable[[float, Mapping[str, float]], float]] = {}
    for ch_key, m_val in spec.f7_acceptor_models.items():
        pair_mod = m_val if isinstance(m_val, RubyPairModel) else RubyPairModel(m_val)
        out[str(ch_key)] = pair_mod.acceptor_thermal_factor_callable(
            allowed_spins=spec.f7_allowed_spins,
            floor=spec.f7_spin_floor,
        )
    return out


def _resolve_f7_excited_callables(
    spec: ExcitationKMCSpec,
) -> Tuple[
    Dict[str, Callable[[float, Mapping[str, float]], float]],
    Dict[str, Callable[[float, Mapping[str, float]], float]],
]:
    if not spec.f7_excited_models:
        return {}, {}
    exc_out: Dict[str, Callable[[float, Mapping[str, float]], float]] = {}
    zpl_out: Dict[str, Callable[[float, Mapping[str, float]], float]] = {}
    for ch_key, m_val in spec.f7_excited_models.items():
        pair_mod = m_val if isinstance(m_val, RubyPairModel) else RubyPairModel(m_val)
        z_exc_fn = pair_mod.excited_partition_function_callable(normalize_at_zero_T=True)

        def _make_pair_partition_ratio(
            mod: RubyPairModel,
            fn_exc: Callable[[float, Mapping[str, float]], float],
        ) -> Callable[[float, Mapping[str, float]], float]:
            gnd_evals = mod.solve()["ground_evals_cm_inv"]
            gnd_g0 = max(1.0, float(np.sum((gnd_evals - float(gnd_evals[0])) <= 1.0e-3)))

            def _ratio(t_k: float, prm: Mapping[str, float]) -> float:
                z_exc = float(fn_exc(t_k, prm))
                z_gnd = float(mod.thermal_populations(float(t_k), side="ground")["partition_function"]) / gnd_g0
                return z_exc / max(1.0e-30, z_gnd)

            return _ratio

        exc_out[str(ch_key)] = _make_pair_partition_ratio(pair_mod, z_exc_fn)
        if spec.f7_zpl_window_cm_inv is not None:
            zpl_out[str(ch_key)] = pair_mod.excited_zpl_branching_callable(
                window_cm_inv=float(spec.f7_zpl_window_cm_inv)
            )
    return exc_out, zpl_out


def run_excitation_migration_kmc(
    spec: ExcitationKMCSpec | Mapping[str, Any],
    temperatures_K: Sequence[float],
    *,
    pulsed_time_grid_s: Sequence[float] | None = None,
    include_master_equation_check: bool = False,
) -> Dict[str, Any]:
    """
    Runs rejection-free BKL/Gillespie excitation migration KMC across `temperatures_K` and
    `spec.n_realizations` independent disorder realizations with deterministic child seeding
    and Jackknife statistical uncertainties (`F10`).
    """
    sp = spec if isinstance(spec, ExcitationKMCSpec) else ExcitationKMCSpec(**dict(spec))
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if t_arr.size == 0:
        raise ValueError("temperatures_K must contain at least one temperature.")
    n_t = int(t_arr.size)
    n_r = max(1, int(sp.n_realizations))
    t_grid = np.asarray(pulsed_time_grid_s, dtype=np.float64).reshape(-1) if pulsed_time_grid_s is not None else None

    f7_calls = _resolve_f7_callables(sp)
    f7_exc_calls, f7_zpl_calls = _resolve_f7_excited_callables(sp)
    zpl_arr_by_ch: Dict[str, np.ndarray] = {
        ch: np.array(
            [float(f7_zpl_calls[ch](float(tv), {})) if ch in f7_zpl_calls else 1.0 for tv in t_arr],
            dtype=np.float64,
        )
        for ch in _ID_TO_CHANNEL
    }

    # Deterministic hierarchical SeedSequence independent of thread count (acceptance criterion 4)
    root_ss = np.random.SeedSequence(int(sp.seed))
    real_streams = root_ss.spawn(n_r)
    realization_seeds: List[int] = []
    networks: List[DisorderedExcitationNetwork] = []

    em_samples = {ch: np.zeros((n_r, n_t), dtype=np.float64) for ch in _ID_TO_CHANNEL}
    msd_samples = np.zeros((n_r, n_t), dtype=np.float64)
    trap_frac_samples = np.zeros((n_r, n_t), dtype=np.float64)
    trap_time_samples = np.zeros((n_r, n_t), dtype=np.float64)
    flux_samples = {ch: np.zeros((n_r, n_t), dtype=np.float64) for ch in ("N1", "N2", "cluster")}
    boltz_tv_samples = np.zeros((n_r, n_t), dtype=np.float64)
    pulsed_samples = (
        {ch: np.zeros((n_r, n_t, t_grid.size), dtype=np.float64) for ch in _ID_TO_CHANNEL}
        if t_grid is not None
        else None
    )

    max_db_err_all = 0.0
    total_jumps_all = 0
    total_truncated_all = 0

    for r_idx, r_ss in enumerate(real_streams):
        sub_net_ss, sub_walk_ss = r_ss.spawn(2)
        net_seed = int(sub_net_ss.generate_state(1, dtype=np.uint32)[0])
        realization_seeds.append(net_seed)
        net = build_excitation_network(sp, realization_seed=net_seed)
        networks.append(net)

        temp_streams = sub_walk_ss.spawn(n_t)
        for t_idx in range(n_t):
            rng_rt = np.random.default_rng(temp_streams[t_idx])
            res_rt = _run_bkl_single_realization_one_temp(
                net,
                float(t_arr[t_idx]),
                rng=rng_rt,
                time_grid_s=t_grid,
                f7_callables=f7_calls,
                f7_excited_callables=f7_exc_calls,
                f7_zpl_callables=f7_zpl_calls,
            )
            for ch in _ID_TO_CHANNEL:
                em_samples[ch][r_idx, t_idx] = res_rt["emission_fractions"][ch]
            msd_samples[r_idx, t_idx] = res_rt["msd_A2"]
            trap_frac_samples[r_idx, t_idx] = res_rt["trapping_stats"]["trapped_fraction"]
            trap_time_samples[r_idx, t_idx] = res_rt["trapping_stats"]["mean_trapping_time_s"]
            for ch_t in ("N1", "N2", "cluster"):
                flux_samples[ch_t][r_idx, t_idx] = res_rt["flux_transfer_rates_per_s"][ch_t]
            boltz_tv_samples[r_idx, t_idx] = res_rt["boltzmann_tv_distance"]
            max_db_err_all = max(max_db_err_all, float(res_rt["max_detailed_balance_rel_error"]))
            total_jumps_all += int(res_rt["total_jumps"])
            total_truncated_all += int(res_rt["n_truncated_walkers"])
            if pulsed_samples is not None and res_rt["pulsed_intensities"] is not None:
                for ch in _ID_TO_CHANNEL:
                    pulsed_samples[ch][r_idx, t_idx, :] = res_rt["pulsed_intensities"][ch]

    # Jackknife means and 1-sigma uncertainties across disorder realizations
    em_mean: Dict[str, np.ndarray] = {}
    em_se: Dict[str, np.ndarray] = {}
    for ch in _ID_TO_CHANNEL:
        m_v = np.zeros(n_t, dtype=np.float64)
        s_v = np.zeros(n_t, dtype=np.float64)
        for t_idx in range(n_t):
            m_v[t_idx], s_v[t_idx] = _jackknife_mean_and_se(em_samples[ch][:, t_idx])
        em_mean[ch] = m_v
        em_se[ch] = s_v

    ratios_mean: Dict[str, np.ndarray] = {}
    ratios_se: Dict[str, np.ndarray] = {}
    for r_key, (c_num, c_den) in (("N1/R", ("N1", "R")), ("N2/R", ("N2", "R")), ("N2/N1", ("N2", "N1"))):
        rm = np.zeros(n_t, dtype=np.float64)
        rs = np.zeros(n_t, dtype=np.float64)
        for t_idx in range(n_t):
            z_scale = float(zpl_arr_by_ch[c_num][t_idx]) / max(1.0e-30, float(zpl_arr_by_ch[c_den][t_idx]))
            rm_raw, rs_raw = _jackknife_ratio_of_means(
                em_samples[c_num][:, t_idx],
                em_samples[c_den][:, t_idx],
                zero_den_as_zero=bool(sp.closed_system),
            )
            rm[t_idx] = rm_raw * z_scale
            rs[t_idx] = rs_raw * z_scale
        ratios_mean[r_key] = rm
        ratios_se[r_key] = rs

    # Normalized ratios at `normalize_at_K` if requested
    normalized_ratios: Dict[str, np.ndarray] = {}
    if sp.normalize_at_K is not None and not sp.closed_system:
        t_norm = float(sp.normalize_at_K)
        idx_norm = int(np.argmin(np.abs(t_arr - t_norm)))
        if abs(float(t_arr[idx_norm]) - t_norm) <= 1.0e-6 * max(1.0, abs(t_norm)):
            ref_by_key = {r_key: float(arr_v[idx_norm]) for r_key, arr_v in ratios_mean.items()}
        else:
            # Evaluate reference ratios explicitly at `normalize_at_K` across the same networks
            norm_ss = np.random.SeedSequence([int(sp.seed), 918273645]).spawn(n_r)
            em_norm = {ch: np.zeros(n_r, dtype=np.float64) for ch in _ID_TO_CHANNEL}
            for r_idx, net in enumerate(networks):
                res_n = _run_bkl_single_realization_one_temp(
                    net,
                    t_norm,
                    rng=np.random.default_rng(norm_ss[r_idx]),
                    time_grid_s=None,
                    f7_callables=f7_calls,
                    f7_excited_callables=f7_exc_calls,
                    f7_zpl_callables=f7_zpl_calls,
                )
                for ch in _ID_TO_CHANNEL:
                    em_norm[ch][r_idx] = res_n["emission_fractions"][ch]
            zpl_norm = {
                ch: (float(f7_zpl_calls[ch](t_norm, {})) if ch in f7_zpl_calls else 1.0)
                for ch in _ID_TO_CHANNEL
            }
            ref_by_key = {}
            for r_key, (c_num, c_den) in (("N1/R", ("N1", "R")), ("N2/R", ("N2", "R")), ("N2/N1", ("N2", "N1"))):
                z_sc = zpl_norm[c_num] / max(1.0e-30, zpl_norm[c_den])
                ref_raw, _ = _jackknife_ratio_of_means(em_norm[c_num], em_norm[c_den])
                ref_by_key[r_key] = ref_raw * z_sc
        for r_key, arr_v in ratios_mean.items():
            ref_v = ref_by_key[r_key]
            normalized_ratios[r_key] = (
                arr_v / ref_v if (math.isfinite(ref_v) and ref_v > 1.0e-30) else np.full_like(arr_v, np.nan)
            )

    msd_mean = np.zeros(n_t, dtype=np.float64)
    msd_se = np.zeros(n_t, dtype=np.float64)
    trap_frac_mean = np.zeros(n_t, dtype=np.float64)
    trap_time_mean = np.zeros(n_t, dtype=np.float64)
    flux_mean = {ch: np.zeros(n_t, dtype=np.float64) for ch in ("N1", "N2", "cluster")}
    flux_se = {ch: np.zeros(n_t, dtype=np.float64) for ch in ("N1", "N2", "cluster")}

    for t_idx in range(n_t):
        msd_mean[t_idx], msd_se[t_idx] = _jackknife_mean_and_se(msd_samples[:, t_idx])
        trap_frac_mean[t_idx] = float(np.mean(trap_frac_samples[:, t_idx]))
        finite_tt = trap_time_samples[np.isfinite(trap_time_samples[:, t_idx]), t_idx]
        trap_time_mean[t_idx] = float(np.mean(finite_tt)) if finite_tt.size > 0 else float("nan")
        for ch_t in ("N1", "N2", "cluster"):
            flux_mean[ch_t][t_idx], flux_se[ch_t][t_idx] = _jackknife_mean_and_se(flux_samples[ch_t][:, t_idx])

    pulsed_summary: Dict[str, Any] | None = None
    if pulsed_samples is not None and t_grid is not None:
        p_mean = {ch: np.mean(pulsed_samples[ch], axis=0) for ch in _ID_TO_CHANNEL}
        # Estimate N1 & N2 rise times (time to reach 1 - 1/e of peak intensity at each T)
        rise_times_s: Dict[str, np.ndarray] = {}
        for ch_n in ("N1", "N2"):
            rt_arr = np.zeros(n_t, dtype=np.float64)
            for t_idx in range(n_t):
                curve = p_mean[ch_n][t_idx]
                pk_idx = int(np.argmax(curve))
                pk_val = float(curve[pk_idx])
                if pk_val > 1.0e-30 and pk_idx > 0:
                    thresh = (1.0 - math.exp(-1.0)) * pk_val
                    hit = np.where(curve[: pk_idx + 1] >= thresh)[0]
                    rt_arr[t_idx] = float(t_grid[int(hit[0])]) if hit.size > 0 else float(t_grid[pk_idx])
                else:
                    rt_arr[t_idx] = 0.0
            rise_times_s[ch_n] = rt_arr
        pulsed_summary = {
            "time_s": t_grid,
            "intensities_mean": p_mean,
            "rise_time_1_minus_1_over_e_s": rise_times_s,
        }

    me_check: Dict[str, Any] | None = None
    if include_master_equation_check:
        me_em = {ch: np.zeros((n_r, n_t), dtype=np.float64) for ch in _ID_TO_CHANNEL}
        for r_idx, net in enumerate(networks):
            for t_idx in range(n_t):
                me_rt = solve_excitation_network_master_equation(
                    net,
                    float(t_arr[t_idx]),
                    f7_callables=f7_calls,
                    f7_excited_callables=f7_exc_calls,
                    f7_zpl_callables=f7_zpl_calls,
                )
                for ch in _ID_TO_CHANNEL:
                    me_em[ch][r_idx, t_idx] = me_rt["emission_fractions"][ch]
        me_ratios: Dict[str, np.ndarray] = {}
        for r_key, (c_num, c_den) in (("N1/R", ("N1", "R")), ("N2/R", ("N2", "R")), ("N2/N1", ("N2", "N1"))):
            z_ratio = zpl_arr_by_ch[c_num] / np.maximum(1.0e-30, zpl_arr_by_ch[c_den])
            me_ratios[r_key] = (
                np.mean(me_em[c_num], axis=0) / np.maximum(1.0e-30, np.mean(me_em[c_den], axis=0))
            ) * z_ratio
        me_check = {
            "emission_fractions_mean": {ch: np.mean(me_em[ch], axis=0) for ch in _ID_TO_CHANNEL},
            "ratios_mean": me_ratios,
        }

    return {
        "spec": sp.to_dict(),
        "temperatures_K": t_arr,
        "emission_fractions_mean": em_mean,
        "emission_fractions_se": em_se,
        "ratios_mean": ratios_mean,
        "ratios_se": ratios_se,
        "normalized_ratios": normalized_ratios,
        "zpl_branching_factors": zpl_arr_by_ch,
        "msd_A2_mean": msd_mean,
        "msd_A2_se": msd_se,
        "trapped_fraction_mean": trap_frac_mean,
        "mean_trapping_time_s": trap_time_mean,
        "flux_transfer_rates_per_s_mean": flux_mean,
        "flux_transfer_rates_per_s_se": flux_se,
        "closed_system_boltzmann_tv_mean": np.mean(boltz_tv_samples, axis=0),
        "pulsed": pulsed_summary,
        "master_equation_comparison": me_check,
        "networks": networks,
        "certificate": {
            "seed": int(sp.seed),
            "realization_seeds": realization_seeds,
            "n_realizations": n_r,
            "n_walkers_per_realization": int(sp.n_walkers_per_realization),
            "uncertainty_method": "leave_one_realization_out_jackknife",
            "max_detailed_balance_rel_error": max_db_err_all,
            "total_bkl_jumps": total_jumps_all,
            "n_truncated_walkers": total_truncated_all,
            "mean_nodes_per_realization": float(np.mean([net.n_nodes for net in networks])),
        },
    }


# ============================================================================
# 5. Mean-Field F9 Reference Builder, Effective JI Rate Extraction & x-Scan
# ============================================================================


def build_matched_mean_field_f9_engine(
    networks: Sequence[DisorderedExcitationNetwork],
) -> Tuple[RateEquationEngine, Dict[str, float]]:
    """
    Constructs the exact corresponding `F9` mean-field `RateEquationEngine` from the microscopic
    network ensemble's average zero-strain capture rates and single-to-trap node density ratios
    `gamma_alpha = <N_S> / (<N_alpha> * g_alpha)` (`F10` acceptance criterion 1).

    In the fast-migration / zero-strain (`sigma_K -> 0`) limit where single-ion populations
    equilibrate rapidly across the lattice, KMC and Master Equation emission ratios converge to
    this `F9` engine!
    """
    if not networks:
        raise ValueError("networks must be non-empty.")
    sp = networks[0].spec
    # Compute ensemble-averaged zero-temperature capture rate f_{S->alpha}(T -> 0+) and density ratios
    n_s_list: List[float] = []
    n_trap_by_ch: Dict[str, List[float]] = {"N1": [], "N2": [], "cluster": []}
    f0_by_ch: Dict[str, List[float]] = {"N1": [], "N2": [], "cluster": []}

    p_exp = float(sp.phonon_exponent_p if sp.trap_phonon_exponent_p is None else sp.trap_phonon_exponent_p)
    e_ref = max(1.0e-6, float(sp.phonon_ref_energy_K))
    eta_k = max(1.0e-6, float(sp.homogeneous_width_K))
    depths = {"N1": float(sp.trap_depth_N1_K), "N2": float(sp.trap_depth_N2_K), "cluster": float(sp.trap_depth_cluster_K)}

    for net in networks:
        n_s = float(np.sum(~net.node_is_trap))
        n_s_list.append(n_s)
        u = net.edge_src
        v = net.edge_dst
        s_to_t = (~net.node_is_trap[u]) & net.node_is_trap[v] if u.size > 0 else np.zeros(0, dtype=bool)
        for ch_t in ("N1", "N2", "cluster"):
            cid = _CHANNEL_TO_ID[ch_t]
            n_tr = float(np.sum(net.node_channel_ids == cid))
            n_trap_by_ch[ch_t].append(n_tr)
            d_k = depths[ch_t]
            d_reg = math.hypot(d_k, eta_k) if abs(p_exp - 1.0) > 1.0e-9 else max(d_k, 1.0e-7)
            rho0 = (d_reg / e_ref) ** p_exp
            g_base_t = float(sp.trap_degeneracies.get(ch_t, 1.0))
            if u.size > 0 and n_s > 0.0:
                m_c = s_to_t & (net.node_channel_ids[v] == cid)
                w_sum = float(np.sum(net.edge_base_rate_per_s[m_c]))
                f0_by_ch[ch_t].append((w_sum / n_s) * g_base_t * rho0)
            else:
                f0_by_ch[ch_t].append(0.0)

    mean_ns = max(1.0, float(np.mean(n_s_list)))
    params_mf: Dict[str, float] = {
        "f12": float(np.mean(f0_by_ch["N1"])),
        "D2": depths["N1"],
        "g2": mean_ns / max(1.0e-9, float(np.mean(n_trap_by_ch["N1"])) * float(sp.trap_degeneracies.get("N1", 1.0))),
        "f13": float(np.mean(f0_by_ch["N2"])),
        "D3": depths["N2"],
        "g3": mean_ns / max(1.0e-9, float(np.mean(n_trap_by_ch["N2"])) * float(sp.trap_degeneracies.get("N2", 1.0))),
        "f14": max(1.0e-6, float(np.mean(f0_by_ch["cluster"]))),
        "D4": depths["cluster"],
        "g4": mean_ns / max(1.0e-9, max(1.0, float(np.mean(n_trap_by_ch["cluster"]))) * float(sp.trap_degeneracies.get("cluster", 1.0))),
    }
    ji_spec = build_jamison_imbusch_ruby_spec(
        include_2Abar_channel=False,
        normalize_at_K=sp.normalize_at_K,
        detailed_balance_convention="strict_manifold",
        f7_excited_models=sp.f7_excited_models,
        zpl_window_cm_inv=sp.f7_zpl_window_cm_inv,
        A_rad_R_per_s=float(sp.A_rad_R_per_s),
        A_rad_N1_per_s=float(sp.A_rad_N1_per_s),
        A_rad_N2_per_s=float(sp.A_rad_N2_per_s),
        A_rad_cluster_per_s=float(sp.A_rad_cluster_per_s),
    )
    if sp.include_2Abar_sublevel:
        ji_spec["levels"]["S"]["manifold"] = {"Ebar": 0.0, "2Abar": float(sp.delta_2E_K)}
        ji_spec["levels"]["S"]["A_rad"] = float(sp.A_rad_R_per_s)
    else:
        ji_spec["levels"]["S"] = {"E": 0.0, "A_rad": float(sp.A_rad_R_per_s), "emits": "R"}
        for tr in ji_spec["transfers"]:
            if str(tr.get("from", "")) == "S" and "channel_weight" in tr:
                tr.pop("channel_weight", None)
    if "manifold" not in ji_spec["levels"]["pair2nn"]:
        ji_spec["levels"]["pair2nn"]["A_rad"] = float(sp.A_rad_N1_per_s)
    if "manifold" not in ji_spec["levels"]["pair4nn"]:
        ji_spec["levels"]["pair4nn"]["A_rad"] = float(sp.A_rad_N2_per_s)
    ji_spec["levels"]["cluster"]["A_rad"] = float(sp.A_rad_cluster_per_s)
    if sp.f7_acceptor_models:
        f7_calls = _resolve_f7_callables(sp)
        dst_to_ch = {"pair2nn": "N1", "pair4nn": "N2", "cluster": "cluster"}
        for tr in ji_spec["transfers"]:
            ch_t = dst_to_ch.get(str(tr.get("to", "")))
            if ch_t and ch_t in f7_calls:
                tr["acceptor_thermal_factor"] = f7_calls[ch_t]
    return RateEquationEngine(ji_spec), params_mf


def extract_effective_ji_rates_from_kmc(
    kmc_result: Mapping[str, Any],
    *,
    strict_s_partition_function: bool = True,
    holdout_kmc_result: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    r"""
    Coarse-grains KMC luminescence ratios `(N1/R)(T)` and `(N2/R)(T)` onto `F9`'s 4-level
    Jamison-Imbusch rate model via `F6` (`run_declarative_fit`), extracting effective zero-T
    transfer rates `f_{1j, \mathrm{eff}}(0)`, effective activation energies `\Delta_{j, \mathrm{eff}}`
    [`K`], and microscopic flux-divided transfer curves `f_{1j}^{\mathrm{flux}}(T)` (§4 F10).

    The fit has six free parameters; with three temperatures (six ratios) it has no residual degrees of
    freedom and interpolates the KMC data exactly, so the effective rates are then a reparameterisation
    of the data, not a validated model (`residual_dof`, `validation_note`). Pass `holdout_kmc_result`
    (a KMC run of the same spec at other temperatures) to test the fitted model on data not used in the
    fit: `holdout_validation` reports the predicted vs KMC ratios and their z-scores.
    """
    t_arr = np.asarray(kmc_result["temperatures_K"], dtype=np.float64)
    sp_dict = kmc_result["spec"]
    ji_spec = build_jamison_imbusch_ruby_spec(
        include_2Abar_channel=False,
        normalize_at_K=None,
        detailed_balance_convention="strict_manifold" if strict_s_partition_function else "ji_single_level",
    )
    ji_spec["levels"]["S"]["manifold"] = {"Ebar": 0.0, "2Abar": float(sp_dict.get("delta_2E_K", 41.7))}
    ji_spec["levels"]["S"]["A_rad"] = float(sp_dict.get("A_rad_R_per_s", 300.0))
    ji_spec["levels"]["pair2nn"]["A_rad"] = float(sp_dict.get("A_rad_N1_per_s", 770.0))
    ji_spec["levels"]["pair4nn"]["A_rad"] = float(sp_dict.get("A_rad_N2_per_s", 900.0))
    ji_spec["levels"]["cluster"]["A_rad"] = float(sp_dict.get("A_rad_cluster_per_s", 2.0e4))
    eng = RateEquationEngine(ji_spec)

    r_n1 = np.asarray(kmc_result["ratios_mean"]["N1/R"], dtype=np.float64)
    r_n2 = np.asarray(kmc_result["ratios_mean"]["N2/R"], dtype=np.float64)
    raw_se_n1 = np.asarray(kmc_result["ratios_se"]["N1/R"], dtype=np.float64)
    raw_se_n2 = np.asarray(kmc_result["ratios_se"]["N2/R"], dtype=np.float64)

    valid_mask = np.isfinite(r_n1) & np.isfinite(r_n2) & np.isfinite(raw_se_n1) & np.isfinite(raw_se_n2)
    if not np.all(valid_mask):
        bad_temps = t_arr[~valid_mask].tolist()
        # Check if values are finite and only SE is NaN (e.g., n_realizations == 1)
        finite_val_mask = np.isfinite(r_n1) & np.isfinite(r_n2)
        if np.any(valid_mask):
            warnings.warn(
                f"Dropping temperature(s) {bad_temps} K with non-finite KMC ratios or standard errors "
                "(likely zero R-line photons in one or more realizations).",
                UserWarning,
                stacklevel=2,
            )
            t_arr = t_arr[valid_mask]
            r_n1 = r_n1[valid_mask]
            r_n2 = r_n2[valid_mask]
            raw_se_n1 = raw_se_n1[valid_mask]
            raw_se_n2 = raw_se_n2[valid_mask]
        elif np.any(finite_val_mask):
            warnings.warn(
                f"KMC standard errors are non-finite at temperature(s) {bad_temps} K "
                "(e.g. n_realizations=1 or zero R-line photons in one realization); "
                "using nominal 5% fallback weights for the effective-rate fit.",
                UserWarning,
                stacklevel=2,
            )
            t_arr = t_arr[finite_val_mask]
            r_n1 = r_n1[finite_val_mask]
            r_n2 = r_n2[finite_val_mask]
            raw_se_n1 = np.where(np.isfinite(raw_se_n1[finite_val_mask]), raw_se_n1[finite_val_mask], 0.05 * np.maximum(1.0, np.abs(r_n1)))
            raw_se_n2 = np.where(np.isfinite(raw_se_n2[finite_val_mask]), raw_se_n2[finite_val_mask], 0.05 * np.maximum(1.0, np.abs(r_n2)))
        else:
            raise ValueError(
                f"All KMC temperatures {bad_temps} K have non-finite N1/R or N2/R ratios "
                "(zero R-line photons emitted); increase n_walkers_per_realization or temperature."
            )

    se_n1 = np.maximum(1.0e-4 * np.maximum(1.0, r_n1), raw_se_n1)
    se_n2 = np.maximum(1.0e-4 * np.maximum(1.0, r_n2), raw_se_n2)

    f12_init = max(1.0, float(sp_dict.get("A_rad_R_per_s", 300.0)) * float(r_n1[0]))
    f13_init = max(1.0, float(sp_dict.get("A_rad_R_per_s", 300.0)) * float(r_n2[0]))
    d2_init = max(15.0, float(sp_dict.get("trap_depth_N1_K", 140.0)))
    d3_init = max(15.0, float(sp_dict.get("trap_depth_N2_K", 100.0)))

    fit_spec = {
        "parameters": {
            "f12": {"init": f12_init, "min": 1.0e-2, "max": 1.0e8},
            "D2": {"init": d2_init, "min": 5.0, "max": 800.0},
            "g2": {"init": 20.0, "min": 0.1, "max": 5000.0},
            "f13": {"init": f13_init, "min": 1.0e-2, "max": 1.0e8},
            "D3": {"init": d3_init, "min": 5.0, "max": 800.0},
            "g3": {"init": 15.0, "min": 0.1, "max": 5000.0},
            "f14": {"init": 100.0, "fixed": True},
            "D4": {"init": 250.0, "fixed": True},
            "g4": {"init": 50.0, "fixed": True},
        },
        "datasets": [
            {"name": "kmc_N1_R", "x": t_arr, "y": r_n1, "sigma": se_n1, "model": eng, "observable": "N1/R"},
            {"name": "kmc_N2_R", "x": t_arr, "y": r_n2, "sigma": se_n2, "model": eng, "observable": "N2/R"},
        ],
    }
    cert = run_declarative_fit(fit_spec)
    residual_dof = int(cert.n_data) - int(cert.n_free)
    unidentified = sorted(
        k for k, v in cert.relative_standard_errors.items() if not (math.isfinite(float(v)) and float(v) <= 1.0)
    )
    if residual_dof <= 0:
        note = (
            f"n_data = {cert.n_data} <= n_free = {cert.n_free}: the fit interpolates the KMC ratios exactly, so "
            "the effective rates are not validated by this fit; supply holdout_kmc_result."
        )
    else:
        note = f"{residual_dof} residual degree(s) of freedom; chi2_red = {cert.chi2_red:.3g}."
    out: Dict[str, Any] = {
        "fit_certificate": cert,
        "effective_parameters": dict(cert.parameters),
        "effective_parameter_uncertainties": dict(cert.standard_errors),
        "unidentified_parameters": unidentified,
        "residual_dof": residual_dof,
        "validation_note": note,
        "microscopic_flux_rates_per_s": dict(kmc_result["flux_transfer_rates_per_s_mean"]),
        "temperatures_K": t_arr,
    }
    if holdout_kmc_result is not None:
        t_ho = np.asarray(holdout_kmc_result["temperatures_K"], dtype=np.float64)
        pred = eng.solve_steady_state(t_ho, dict(cert.parameters), audit_sensitivity=False, audit_conventions=False)[
            "observables"
        ]
        ho: Dict[str, Any] = {"temperatures_K": t_ho}
        z_all: List[float] = []
        for obs in ("N1/R", "N2/R"):
            y = np.asarray(holdout_kmc_result["ratios_mean"][obs], dtype=np.float64)
            se = np.asarray(holdout_kmc_result["ratios_se"][obs], dtype=np.float64)
            yp = np.asarray(pred[obs], dtype=np.float64)
            z = np.abs(yp - y) / np.maximum(se, 1.0e-12 * np.maximum(1.0, np.abs(y)))
            ho[obs] = {"kmc": y, "kmc_se": se, "predicted": yp, "rel_err": np.abs(yp - y) / np.maximum(np.abs(y), 1.0e-300), "z": z}
            z_all.extend(float(v) for v in z)
        ho["max_z"] = float(max(z_all)) if z_all else math.nan
        out["holdout_validation"] = ho
    return out


def scan_concentration_universality(
    base_spec: ExcitationKMCSpec | Mapping[str, Any],
    concentrations: Sequence[float],
    temperatures_K: Sequence[float],
    *,
    normalize_at_K: float = 20.0,
) -> Dict[str, Any]:
    """
    Scans `Cr` concentration `x` across `concentrations` and evaluates how closely the normalized
    intensity ratios `(N1/R)(T) / (N1/R)(T_norm)` and `(N2/R)(T) / (N2/R)(T_norm)` collapse onto
    a concentration-independent universal curve (§4 F10).
    """
    sp0 = base_spec if isinstance(base_spec, ExcitationKMCSpec) else ExcitationKMCSpec(**dict(base_spec))
    x_list = [float(x) for x in concentrations]
    if len(x_list) < 2:
        raise ValueError("concentrations must contain at least 2 values to test universality.")
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)

    runs_by_x: List[Dict[str, Any]] = []
    norm_curves: Dict[str, List[np.ndarray]] = {"N1/R": [], "N2/R": [], "N2/N1": []}
    raw_curves: Dict[str, List[np.ndarray]] = {"N1/R": [], "N2/R": [], "N2/N1": []}

    for idx_x, x_val in enumerate(x_list):
        sp_x = replace(sp0, concentration=x_val, normalize_at_K=float(normalize_at_K), seed=int(sp0.seed) + 1009 * idx_x)
        res_x = run_excitation_migration_kmc(sp_x, t_arr)
        runs_by_x.append(res_x)
        for rk in ("N1/R", "N2/R", "N2/N1"):
            raw_curves[rk].append(res_x["ratios_mean"][rk])
            norm_curves[rk].append(res_x["normalized_ratios"][rk])

    collapse_spread: Dict[str, float] = {}
    for rk in ("N1/R", "N2/R", "N2/N1"):
        mat = np.stack(norm_curves[rk], axis=0)  # (N_x, N_T)
        mean_curve = np.mean(mat, axis=0)
        denom = np.maximum(0.05, np.abs(mean_curve))
        collapse_spread[rk] = float(np.max(np.std(mat, axis=0) / denom))

    return {
        "concentrations": x_list,
        "temperatures_K": t_arr,
        "normalize_at_K": float(normalize_at_K),
        "raw_ratios_by_x": {rk: np.stack(v, axis=0) for rk, v in raw_curves.items()},
        "normalized_ratios_by_x": {rk: np.stack(v, axis=0) for rk, v in norm_curves.items()},
        "max_relative_collapse_std": collapse_spread,
        "runs": runs_by_x,
    }


# ============================================================================
# 6. F13: Interacting Multi-Excitation BKL KMC with Pair/Exciton Auger Quenching
# ============================================================================


def _build_remote_auger_pair_map(
    net: DisorderedExcitationNetwork,
    *,
    auger_radius_A: float,
    remote_auger_rate_per_s: float,
    auger_r0_A: float = 6.0,
    distance_exponent: float = 6.0,
    pair_only_remote_auger: bool = True,
) -> Dict[Tuple[int, int], float]:
    """
    Precomputes pairwise Förster/exchange Auger annihilation rates `k_aug(u, v)` (`u < v`)
    for nodes within `0 < d(u, v) <= auger_radius_A` under periodic minimum image
    (defaulting to pair-pair trap Auger `node_is_trap[u] and node_is_trap[v]`, §4 `F13`).
    """
    from .substitutional_lattice import resolve_crystal_structure

    if float(auger_radius_A) <= 0.0 or float(remote_auger_rate_per_s) <= 0.0 or net.n_nodes <= 1:
        return {}
    unit_cell = resolve_crystal_structure(net.spec.structure_or_cif)
    sc_mul = np.asarray(net.spec.supercell, dtype=np.float64).reshape(3)
    super_lat = unit_cell.lattice_vectors_angstrom * sc_mul[:, None]
    inv_super_lat = np.linalg.inv(super_lat)

    pos = net.node_positions_A
    is_tr = net.node_is_trap
    m = net.n_nodes
    out: Dict[Tuple[int, int], float] = {}
    r_cut = float(auger_radius_A)
    k0 = float(remote_auger_rate_per_s)
    r0 = max(0.5, float(auger_r0_A))
    p_exp = float(distance_exponent)

    blk = 512
    for i0 in range(0, m, blk):
        i1 = min(m, i0 + blk)
        dr_blk = _minimum_image_displacements(pos[i0:i1, None, :], pos[None, :, :], super_lat, inv_super_lat)
        d_blk = np.linalg.norm(dr_blk, axis=-1)
        li_a, j_a = np.where((d_blk > 1.0e-6) & (d_blk <= r_cut))
        i_a = li_a + i0
        keep = i_a < j_a
        if pair_only_remote_auger:
            keep = keep & is_tr[i_a] & is_tr[j_a]
        li_a, i_a, j_a = li_a[keep], i_a[keep], j_a[keep]
        for idx_k in range(i_a.size):
            d_v = max(1.5, float(d_blk[int(li_a[idx_k]), int(j_a[idx_k])]))
            rate_uv = k0 * ((r0 / d_v) ** p_exp) if p_exp > 0.0 else k0
            out[(int(i_a[idx_k]), int(j_a[idx_k]))] = rate_uv
    return out


def _run_interacting_bkl_one_realization_one_temp(
    net: DisorderedExcitationNetwork,
    temperature_K: float,
    *,
    pump_rate_per_s: float,
    on_site_auger_rate_per_s: float,
    remote_auger_map: Mapping[Tuple[int, int], float],
    saturable_ground: bool,
    n_events: int,
    burn_in_events: int,
    max_simultaneous_excitations: int,
    rng: np.random.Generator,
    f7_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
    f7_excited_callables: Mapping[str, Callable[[float, Mapping[str, float]], float]] | None = None,
) -> Dict[str, Any]:
    """
    Simulates continuous-time steady-state multi-excitation Gillespie/BKL dynamics on `net` with:
      - Poisson photon-arrival optical pumping at supercell rate `pump_rate_per_s`,
      - Detailed-balance thermal migration + radiative emission,
      - On-site double-occupancy (`occ[u] >= 2`) and finite-range (`remote_auger_map`) Auger
        annihilation (`E_a^* + E_b^* -> E_survivor^* + heat`, keeping the lower-energy trap state).
    """
    rt = compute_network_transition_rates(
        net, temperature_K, f7_callables=f7_callables, f7_excited_callables=f7_excited_callables
    )
    edge_rates = rt["edge_rates_per_s"]
    total_exit, rad_prob, cum_prob, nbr_dst, _ = _build_padded_bkl_tables(net, edge_rates)

    cum_pump = np.cumsum(net.pump_probabilities)
    cum_pump[-1] = 1.0

    exc_nodes: List[int] = []
    meas_time_s = 0.0
    time_at_cap_s = 0.0
    weighted_exc_sum = 0.0
    rb_emitted = np.zeros(4, dtype=np.float64)  # Rao-Blackwellized int dt * sum_m A_rad[u_m]
    rad_counts = np.zeros(4, dtype=np.int64)
    auger_counts = 0
    injected_after_burn = 0

    tot_steps = int(burn_in_events) + int(n_events)
    n_nodes_f = float(max(1, net.n_nodes))

    for step_idx in range(tot_steps):
        m_live = len(exc_nodes)
        if m_live >= int(max_simultaneous_excitations):
            r_pump = 0.0
        elif saturable_ground:
            r_pump = float(pump_rate_per_s) * max(0.0, 1.0 - float(m_live) / n_nodes_f)
        else:
            r_pump = float(pump_rate_per_s)

        if m_live == 0:
            if r_pump <= 0.0:
                break
            dt = -math.log(max(1.0e-300, float(rng.random()))) / r_pump
            if step_idx >= burn_in_events:
                meas_time_s += dt
                injected_after_burn += 1
            u_new = int(np.clip(np.searchsorted(cum_pump, float(rng.random()), side="right"), 0, net.n_nodes - 1))
            exc_nodes.append(u_new)
            continue

        # Single-excitation exit rates (radiative + hop)
        single_rates = [float(total_exit[u]) for u in exc_nodes]
        sum_single = sum(single_rates)

        # Pairwise Auger channels among the m_live simultaneous excitations
        aug_pairs: List[Tuple[int, int, float]] = []
        sum_aug = 0.0
        if m_live >= 2 and (on_site_auger_rate_per_s > 0.0 or remote_auger_map):
            for ia in range(m_live - 1):
                ua = exc_nodes[ia]
                for ib in range(ia + 1, m_live):
                    ub = exc_nodes[ib]
                    if ua == ub:
                        ka = float(on_site_auger_rate_per_s)
                    else:
                        key_uv = (ua, ub) if ua < ub else (ub, ua)
                        ka = float(remote_auger_map.get(key_uv, 0.0))
                    if ka > 0.0:
                        aug_pairs.append((ia, ib, ka))
                        sum_aug += ka

        r_tot = r_pump + sum_single + sum_aug
        if r_tot <= 0.0:
            break

        dt = -math.log(max(1.0e-300, float(rng.random()))) / r_tot
        if step_idx >= burn_in_events:
            meas_time_s += dt
            if m_live >= int(max_simultaneous_excitations):
                time_at_cap_s += dt
            weighted_exc_sum += dt * float(m_live)
            for u_cur in exc_nodes:
                rb_emitted[int(net.node_channel_ids[u_cur])] += dt * float(net.node_A_rad_per_s[u_cur])

        pick = float(rng.random()) * r_tot
        if pick < r_pump:
            # 1. Optical absorption injects a new excitation
            u_new = int(np.clip(np.searchsorted(cum_pump, float(rng.random()), side="right"), 0, net.n_nodes - 1))
            exc_nodes.append(u_new)
            if step_idx >= burn_in_events:
                injected_after_burn += 1
        elif pick < r_pump + sum_single:
            # 2. Single-excitation event (radiative decay or thermal hop)
            rem = pick - r_pump
            chosen_m = m_live - 1
            acc = 0.0
            for idx_m, sr in enumerate(single_rates):
                acc += sr
                if rem <= acc:
                    chosen_m = idx_m
                    break
            u_m = exc_nodes[chosen_m]
            u_ev = float(rng.random())
            if u_ev < float(rad_prob[u_m]):
                if step_idx >= burn_in_events:
                    rad_counts[int(net.node_channel_ids[u_m])] += 1
                exc_nodes.pop(chosen_m)
            else:
                row_cp = cum_prob[u_m]
                slot = int(np.clip(np.searchsorted(row_cp, u_ev, side="right"), 0, row_cp.size - 1))
                exc_nodes[chosen_m] = int(nbr_dst[u_m, slot])
        else:
            # 3. Bimolecular Auger annihilation: quench higher-energy excitation, keep lower-energy trap survivor
            rem = pick - r_pump - sum_single
            chosen_pair = aug_pairs[-1]
            acc = 0.0
            for ap in aug_pairs:
                acc += ap[2]
                if rem <= acc:
                    chosen_pair = ap
                    break
            ia, ib, _ = chosen_pair
            ua, ub = exc_nodes[ia], exc_nodes[ib]
            # Keep whichever node sits deeper in energy (lower node_energies_K)
            drop_idx = ia if float(net.node_energies_K[ua]) >= float(net.node_energies_K[ub]) else ib
            exc_nodes.pop(drop_idx)
            if step_idx >= burn_in_events:
                auger_counts += 1

    tot_rb_rad = float(np.sum(rb_emitted))
    if tot_rb_rad > 1.0e-30:
        em_fracs = {ch: float(rb_emitted[cid]) / tot_rb_rad for ch, cid in _CHANNEL_TO_ID.items()}
    else:
        tot_c = max(1, int(np.sum(rad_counts)))
        em_fracs = {ch: float(rad_counts[cid]) / float(tot_c) for ch, cid in _CHANNEL_TO_ID.items()}

    r_f = em_fracs["R"]
    n1_f = em_fracs["N1"]
    ratios = {
        "N1/R": (em_fracs["N1"] / r_f) if r_f > 0.0 else 0.0,
        "N2/R": (em_fracs["N2"] / r_f) if r_f > 0.0 else 0.0,
        "N2/N1": (em_fracs["N2"] / n1_f) if n1_f > 0.0 else 0.0,
    }
    tot_sinks = int(np.sum(rad_counts)) + int(auger_counts)
    auger_frac = float(auger_counts) / float(tot_sinks) if tot_sinks > 0 else 0.0
    mean_exc = (weighted_exc_sum / meas_time_s) if meas_time_s > 0.0 else 0.0
    cap_frac = (time_at_cap_s / meas_time_s) if meas_time_s > 0.0 else 0.0

    return {
        "emission_fractions": em_fracs,
        "ratios": ratios,
        "mean_simultaneous_excitations": mean_exc,
        "auger_quenched_fraction": auger_frac,
        "cap_hit_fraction": cap_frac,
        "auger_events": int(auger_counts),
        "radiative_events": int(np.sum(rad_counts)),
    }


def run_interacting_excitation_kmc(
    spec: ExcitationKMCSpec | Mapping[str, Any],
    temperatures_K: Sequence[float],
    *,
    pump_rates_per_s: Sequence[float] = (10.0, 2.0e4),
    on_site_auger_rate_per_s: float = 5.0e5,
    auger_radius_A: float = 12.0,
    remote_auger_rate_per_s: float = 5.0e4,
    auger_r0_A: float = 6.0,
    pair_only_remote_auger: bool = True,
    saturable_ground: bool = True,
    n_events: int = 3000,
    burn_in_events: int = 600,
    max_simultaneous_excitations: int = 64,
) -> Dict[str, Any]:
    """
    Simulates excitation-power-dependent luminescence ratios `(N1/R, N2/R, N2/N1)` via
    continuous-time multi-excitation interacting BKL Kinetic Monte Carlo (`F13` + `F10`).

    In the low-excitation-density limit (`pump_rate_per_s << A_rad`), `<M> << 1` and Auger
    collisions vanish, converging smoothly to the linear single-excitation `F10` KMC result;
    at high optical pump rates, funneled pair excitations undergo preferential pair-pair /
    exciton-pair Auger quenching, suppressing `N1/R` and `N2/R` with increasing pump intensity.
    """
    sp = spec if isinstance(spec, ExcitationKMCSpec) else ExcitationKMCSpec(**dict(spec))
    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(pump_rates_per_s, dtype=np.float64).reshape(-1)
    if t_arr.size == 0 or p_arr.size == 0:
        raise ValueError("temperatures_K and pump_rates_per_s must both be non-empty.")
    if np.any(p_arr <= 0.0):
        raise ValueError("All pump_rates_per_s in run_interacting_excitation_kmc must be > 0.")

    n_r = max(1, int(sp.n_realizations))
    n_p = int(p_arr.size)
    n_t = int(t_arr.size)
    f7_calls = _resolve_f7_callables(sp)
    f7_exc_calls, f7_zpl_calls = _resolve_f7_excited_callables(sp)
    zpl_arr_by_ch: Dict[str, np.ndarray] = {
        ch: np.array(
            [float(f7_zpl_calls[ch](float(tv), {})) if ch in f7_zpl_calls else 1.0 for tv in t_arr],
            dtype=np.float64,
        )
        for ch in _ID_TO_CHANNEL
    }

    root_ss = np.random.SeedSequence(int(sp.seed))
    real_streams = root_ss.spawn(n_r)

    em_samples = {ch: np.zeros((n_r, n_p, n_t), dtype=np.float64) for ch in _ID_TO_CHANNEL}
    mean_exc_samples = np.zeros((n_r, n_p, n_t), dtype=np.float64)
    auger_frac_samples = np.zeros((n_r, n_p, n_t), dtype=np.float64)
    cap_frac_samples = np.zeros((n_r, n_p, n_t), dtype=np.float64)

    for r_idx, r_ss in enumerate(real_streams):
        sub_net_ss, sub_sim_ss = r_ss.spawn(2)
        net_seed = int(sub_net_ss.generate_state(1, dtype=np.uint32)[0])
        net = build_excitation_network(sp, realization_seed=net_seed)
        rem_map = _build_remote_auger_pair_map(
            net,
            auger_radius_A=auger_radius_A,
            remote_auger_rate_per_s=remote_auger_rate_per_s,
            auger_r0_A=auger_r0_A,
            pair_only_remote_auger=pair_only_remote_auger,
        )
        pt_streams = sub_sim_ss.spawn(n_p * n_t)
        for ip in range(n_p):
            for it in range(n_t):
                rng_pt = np.random.default_rng(pt_streams[ip * n_t + it])
                res_pt = _run_interacting_bkl_one_realization_one_temp(
                    net,
                    float(t_arr[it]),
                    pump_rate_per_s=float(p_arr[ip]),
                    on_site_auger_rate_per_s=float(on_site_auger_rate_per_s),
                    remote_auger_map=rem_map,
                    saturable_ground=bool(saturable_ground),
                    n_events=int(n_events),
                    burn_in_events=int(burn_in_events),
                    max_simultaneous_excitations=int(max_simultaneous_excitations),
                    rng=rng_pt,
                    f7_callables=f7_calls,
                    f7_excited_callables=f7_exc_calls,
                )
                for ch in _ID_TO_CHANNEL:
                    em_samples[ch][r_idx, ip, it] = res_pt["emission_fractions"][ch]
                mean_exc_samples[r_idx, ip, it] = res_pt["mean_simultaneous_excitations"]
                auger_frac_samples[r_idx, ip, it] = res_pt["auger_quenched_fraction"]
                cap_frac_samples[r_idx, ip, it] = res_pt["cap_hit_fraction"]

    ratios_mean: Dict[str, np.ndarray] = {k: np.zeros((n_p, n_t), dtype=np.float64) for k in ("N1/R", "N2/R", "N2/N1")}
    ratios_se: Dict[str, np.ndarray] = {k: np.zeros((n_p, n_t), dtype=np.float64) for k in ("N1/R", "N2/R", "N2/N1")}
    mean_exc_out = np.zeros((n_p, n_t), dtype=np.float64)
    auger_frac_out = np.zeros((n_p, n_t), dtype=np.float64)
    cap_frac_out = np.zeros((n_p, n_t), dtype=np.float64)

    for ip in range(n_p):
        for it in range(n_t):
            for r_key, (c_num, c_den) in (("N1/R", ("N1", "R")), ("N2/R", ("N2", "R")), ("N2/N1", ("N2", "N1"))):
                z_scale = float(zpl_arr_by_ch[c_num][it]) / max(1.0e-30, float(zpl_arr_by_ch[c_den][it]))
                rm_raw, rs_raw = _jackknife_ratio_of_means(
                    em_samples[c_num][:, ip, it], em_samples[c_den][:, ip, it]
                )
                ratios_mean[r_key][ip, it] = rm_raw * z_scale
                ratios_se[r_key][ip, it] = rs_raw * z_scale
            mean_exc_out[ip, it], _ = _jackknife_mean_and_se(mean_exc_samples[:, ip, it])
            auger_frac_out[ip, it], _ = _jackknife_mean_and_se(auger_frac_samples[:, ip, it])
            cap_frac_out[ip, it], _ = _jackknife_mean_and_se(cap_frac_samples[:, ip, it])

    max_cap_frac = float(np.max(cap_frac_out)) if cap_frac_out.size > 0 else 0.0
    if max_cap_frac > 1.0e-3:
        warnings.warn(
            f"run_interacting_excitation_kmc reached max_simultaneous_excitations="
            f"{int(max_simultaneous_excitations)} for up to {100.0 * max_cap_frac:.1f}% of the measurement time; "
            "increase max_simultaneous_excitations for an uncapped steady-state population.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "temperatures_K": t_arr,
        "pump_rates_per_s": p_arr,
        "ratios_vs_power_and_T": ratios_mean,
        "ratios_se_vs_power_and_T": ratios_se,
        "mean_simultaneous_excitations": mean_exc_out,
        "auger_quenched_fraction": auger_frac_out,
        "cap_hit_fraction": cap_frac_out,
    }
