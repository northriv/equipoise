# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Classical `O(3)` Vector-Spin Parallel-Tempering Monte Carlo, Microcanonical Overrelaxation,
Luttinger-Tisza Ground-State Bounds, Fisher 1D Analytical Reference, and Quantum-vs-Classical
Thermal Order-by-Disorder Plateau Diagnostics (`equipoise.classical_mc`)
=============================================================================================

Provides a color-sublattice-vectorized classical `O(3)` spin (`|S_i| = S`) Monte Carlo engine
operating directly on the identical `SpinModelSpec` geometries as Equipoise's quantum solvers:

1. **Arbitrary `3 x 3` Bond Exchange Tensor + Single-Ion Anisotropy + Zeeman (`ClassicalSpinLattice`)**:
   - Compiles Heisenberg, XXZ, Kitaev `(Kx, Ky, Kz)`, symmetric off-diagonal `Gamma`, `J3`,
     orthogonal-dimer `J_prime`, and antisymmetric Dzyaloshinskii-Moriya `D_{uv} . (S_u x S_v)`
     couplings into general `3 x 3` bond matrices `S_u^T J_{uv} S_v`, plus optional single-ion
     anisotropy `S_i^T K_i S_i` (e.g. `D (S_i^z)^2`) and `g`-tensor Zeeman `-mu_B B . (g S_i)`.
   - Deterministically refuses non-bilinear multi-spin stabilizer / chiral Hamiltonians
     (`toric_code_2d`, `kappa != 0`, biquadratic `beta_bq != 0`, fermionic / bosonic models) via
     `SolverRefusalError`.
   - Partitions sites via greedy graph vertex coloring (`2–4` independent color classes across
     chain, honeycomb, hyperhoneycomb, triangular, kagome, and Shastry-Sutherland graphs) so
     conditional Gibbs Heatbath and microcanonical Overrelaxation updates execute in vectorized
     NumPy tensor operations simultaneously across **all same-color sites and all `R` temperature
     replicas** while preserving exact sequential Markov-chain detailed balance.

2. **Exact Spherical Heatbath + Microcanonical Overrelaxation + Parallel Tempering**:
   - Rejection-free overflow- and cancellation-safe spherical Heatbath proposal (`expm1`/`log1p`
     inverse CDF from `T = 10^-4 K` to `10^6 K`), paired with exact Metropolis correction when
     `K_i != 0`.
   - Energy-conserving microcanonical Overrelaxation reflections `S_i -> 2[(S_i . f_i)/|f_i|^2] f_i - S_i`
     (`Delta E == 0`, involution on `S^2`) to traverse continuously degenerate frustrated manifolds
     (triangular coplanar `Y / uud / V` states, kagome weathervane loops).
   - Replica-exchange Parallel Tempering across `R` temperatures with live STM `Snapshot` progress
     publishing (`stm_publish_qmc_sweep`), Madras-Sokal integrated autocorrelation time `tau_int`,
     10-bin Jackknife 1-sigma error bars, and deterministic low-`T` classical-equipartition /
     Curie-factor (`S^2` vs `S(S+1)`) scientific guardrails.

3. **Exact Analytical Benchmarks & Quantum-vs-Classical Plateau Comparison**:
   - `exact_fisher_1d_classical_chain`: Exact closed-form internal energy, specific heat, spin
     correlations, and molar susceptibility for an open 1D classical Heisenberg chain
     [M. E. Fisher, Am. J. Phys. 32, 343 (1964)].
   - `luttinger_tisza_lower_bound`: Exact spectral lower bound `E_cl / N >= lambda_min(M) S^2`
     [J. M. Luttinger and L. Tisza, Phys. Rev. 70, 954 (1946)] with strong-constraint norm-uniformity
     audit and dominant Fourier wavevector `Q_LT` extraction.
   - `compare_quantum_and_classical_plateaus`: Contrasts `T = 0` quantum zero-point stabilization of
     the triangular `m / m_sat = 1/3` (`uud`) plateau against `T = 0` classical coplanar degeneracy
     and finite-`T` entropic order-by-disorder collinearity selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .jkgamma import JKGammaJ3Honeycomb
from .kitaev3d import KitaevHyperhoneycomb3D
from .lab import SolverRefusalError, SpinModelSpec, _spec_active_local_fields
from .plateaus import FrustratedSpin2DModel
from .stm import note_temperatures, scoped_solver_run, stm_check_stopped, stm_publish_qmc_sweep
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    coupling_unit,
    energy_to_mev,
    positions_of_sites,
)

_CLASSICAL_MC_CPP_MOD: Any = None
_CLASSICAL_MC_CPP_CHECKED: bool = False


def _try_load_classical_mc_cpp() -> Any:
    global _CLASSICAL_MC_CPP_MOD, _CLASSICAL_MC_CPP_CHECKED
    if not _CLASSICAL_MC_CPP_CHECKED:
        _CLASSICAL_MC_CPP_CHECKED = True
        try:
            import equipoise_cpp as _m  # type: ignore[import-not-found]

            if hasattr(_m, "run_classical_spin_mc_cpp"):
                _CLASSICAL_MC_CPP_MOD = _m
        except Exception:
            _CLASSICAL_MC_CPP_MOD = None
    return _CLASSICAL_MC_CPP_MOD


def _dm_antisymmetric_matrix(dm_vec: Sequence[float]) -> np.ndarray:
    """Returns `A` such that `S_u^T A S_v == D . (S_u x S_v)`."""
    dx, dy, dz = float(dm_vec[0]), float(dm_vec[1]), float(dm_vec[2])
    return np.array(
        [
            [0.0, +dz, -dy],
            [-dz, 0.0, +dx],
            [+dy, -dx, 0.0],
        ],
        dtype=np.float64,
    )


def sums_over_pairs(bonds: Iterable[Sequence[Any]]) -> Dict[Tuple[int, int], np.ndarray]:
    """
    The sum of the couplings `S_u^T J S_v` between each two sites, as the matrix for `u < v`. Each bond is `(u, v, J, ...)`; those from a site
    to its own copy are no part of a cluster.
    """
    sums: Dict[Tuple[int, int], np.ndarray] = {}
    for bond in bonds:
        u, v, j_mat = int(bond[0]), int(bond[1]), np.asarray(bond[2], dtype=np.float64).reshape(3, 3)
        if u == v:
            continue
        pair, j_mat = ((u, v), j_mat) if u < v else ((v, u), j_mat.T)
        sums[pair] = sums[pair] + j_mat if pair in sums else j_mat.copy()
    return sums


def add_up_to(single_bonds: Iterable[Sequence[Any]], bonds: Iterable[Sequence[Any]]) -> bool:
    """Whether single bonds `(u, v, J, step)` are those of a lattice whose `bonds` have one sum for each two sites."""
    one, other = sums_over_pairs(single_bonds), sums_over_pairs(bonds)
    largest = float(np.max([np.max(np.abs(j)) for j in (*one.values(), *other.values())], initial=0.0))
    nothing = np.zeros((3, 3))
    return all(float(np.max(np.abs(one.get(pair, nothing) - other.get(pair, nothing)))) <= 1.0e-9 * largest for pair in {*one, *other})


def _greedy_vertex_coloring(n_sites: int, edges: Sequence[Tuple[int, int]]) -> List[np.ndarray]:
    """Partitions `0 .. n_sites - 1` into independent color classes (zero intra-color edges)."""
    adj: List[set[int]] = [set() for _ in range(n_sites)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    colors = [-1] * n_sites
    # Order high-degree vertices first (Welsh-Powell heuristic)
    order = sorted(range(n_sites), key=lambda i: (-len(adj[i]), i))
    max_c = -1
    for u in order:
        used = {colors[w] for w in adj[u] if colors[w] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[u] = c
        if c > max_c:
            max_c = c
    return [
        np.array([i for i in range(n_sites) if colors[i] == c], dtype=np.int64)
        for c in range(max_c + 1)
    ]


# ============================================================================
# 1. Classical `O(3)` Spin Lattice Compiler (`ClassicalSpinLattice`)
# ============================================================================


class ClassicalSpinLattice:
    r"""
    Compiled classical vector-spin Hamiltonian (`|S_i| = spin_length`) in `meV`:

        H = \sum_{(u,v)} S_u^T J_{uv} S_v + \sum_i S_i^T K_i S_i - \sum_i h_{eff, i} \cdot S_i.

    Field arguments:
        - ``eff_field_meV``: total per-site effective Zeeman field ``h_eff,i`` in meV (shape ``(3,)`` or ``(N, 3)``).
        - ``pinned_field_meV``: fixed site-dependent/pinning/staggered field component preserved when
          ``run_classical_spin_mc(..., field_tesla=...)`` overrides the external field.
        - ``uniform_field_meV``: external/uniform field component replaced when ``field_tesla`` is passed.
          If both ``pinned_field_meV`` and ``uniform_field_meV`` are omitted and ``eff_field_meV`` varies
          across sites, its spatial mean is stored as ``uniform_field_meV`` and the zero-mean site-dependent
          deviation as ``pinned_field_meV``.

    ``single_bonds`` are the bonds ``(u, v, J_meV, step)`` of the crystal with the displacement from ``u`` to ``v``, for spin waves. On a small
    cluster several of them can join the same two sites, which ``bonds`` has as one sum, or lead from a site to its own copy. None: not known.
    """

    single_bonds: List[Tuple[int, int, np.ndarray, np.ndarray]] | None = None  # also for objects that an older version has saved

    def __init__(
        self,
        num_sites: int,
        bonds: Sequence[Tuple[int, int, np.ndarray]],
        *,
        spin_length: float = 0.5,
        onsite_anisotropy_meV: np.ndarray | None = None,
        eff_field_meV: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        pinned_field_meV: np.ndarray | Sequence[float] | None = None,
        uniform_field_meV: np.ndarray | Sequence[float] | None = None,
        g_tensor: np.ndarray | None = None,
        g_tensors: np.ndarray | None = None,
        site_positions: np.ndarray | None = None,
        sublattice_labels: np.ndarray | None = None,
        family: str = "custom_classical_spin",
        energy_unit: str = "meV",
        energy_scale_meV: float = 1.0,
        single_bonds: Sequence[Tuple[int, int, np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if int(num_sites) < 1:
            raise ValueError(f"num_sites must be >= 1, got {num_sites}")
        if float(spin_length) <= 0.0:
            raise ValueError(f"spin_length S must be > 0, got {spin_length}")
        self.num_sites = int(num_sites)
        self.spin_length = float(spin_length)
        self.family = str(family)
        self.energy_unit = str(energy_unit)
        self.energy_scale_meV = float(energy_scale_meV)

        self.bonds: List[Tuple[int, int, np.ndarray]] = [
            (u, v, mat) for (u, v), mat in sorted(sums_over_pairs(bonds).items()) if float(np.max(np.abs(mat))) > 1.0e-15
        ]
        self.single_bonds = None if single_bonds is None else list(single_bonds)

        if onsite_anisotropy_meV is None:
            self.onsite_K_meV = np.zeros((self.num_sites, 3, 3), dtype=np.float64)
        else:
            ka = np.asarray(onsite_anisotropy_meV, dtype=np.float64)
            if ka.shape == (3, 3):
                ka = np.broadcast_to(ka[None, :, :], (self.num_sites, 3, 3)).copy()
            self.onsite_K_meV = 0.5 * (
                ka.reshape(self.num_sites, 3, 3) + np.swapaxes(ka.reshape(self.num_sites, 3, 3), 1, 2)
            )
        self.has_onsite_anisotropy = bool(float(np.max(np.abs(self.onsite_K_meV))) > 1.0e-15)

        hf = np.asarray(eff_field_meV, dtype=np.float64)
        if hf.shape == (3,):
            self.eff_field_meV = np.broadcast_to(hf[None, :], (self.num_sites, 3)).copy()
        else:
            self.eff_field_meV = hf.reshape(self.num_sites, 3).copy()

        if pinned_field_meV is None and uniform_field_meV is None:
            if self.num_sites > 1 and not np.allclose(
                self.eff_field_meV, self.eff_field_meV[0:1], atol=1.0e-12, rtol=0.0
            ):
                mean_h = np.mean(self.eff_field_meV, axis=0, keepdims=True)
                self.uniform_field_meV = np.broadcast_to(mean_h, (self.num_sites, 3)).copy()
                self.pinned_field_meV = self.eff_field_meV - self.uniform_field_meV
            else:
                self.pinned_field_meV = np.zeros((self.num_sites, 3), dtype=np.float64)
                self.uniform_field_meV = self.eff_field_meV.copy()
        else:
            if pinned_field_meV is None:
                self.pinned_field_meV = np.zeros((self.num_sites, 3), dtype=np.float64)
            else:
                pf = np.asarray(pinned_field_meV, dtype=np.float64)
                if pf.shape == (3,):
                    self.pinned_field_meV = np.broadcast_to(pf[None, :], (self.num_sites, 3)).copy()
                else:
                    self.pinned_field_meV = pf.reshape(self.num_sites, 3).copy()

            if uniform_field_meV is None:
                self.uniform_field_meV = self.eff_field_meV - self.pinned_field_meV
            else:
                uf = np.asarray(uniform_field_meV, dtype=np.float64)
                if uf.shape == (3,):
                    self.uniform_field_meV = np.broadcast_to(uf[None, :], (self.num_sites, 3)).copy()
                else:
                    self.uniform_field_meV = uf.reshape(self.num_sites, 3).copy()

        self.g_tensor = (
            2.0 * np.eye(3, dtype=np.float64)
            if g_tensor is None
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        )
        if g_tensors is not None:
            gt_arr = np.asarray(g_tensors, dtype=np.float64).reshape(self.num_sites, 3, 3).copy()
            self.g_tensors = gt_arr
            self.has_site_g_tensors = bool(
                self.num_sites > 1
                and any(not np.allclose(gt_arr[i], gt_arr[0], atol=1.0e-12) for i in range(1, self.num_sites))
            )
        else:
            self.g_tensors = np.broadcast_to(self.g_tensor[None, :, :], (self.num_sites, 3, 3)).copy()
            self.has_site_g_tensors = False
        self.site_positions = (
            np.arange(self.num_sites, dtype=np.float64).reshape(self.num_sites, 1)
            if site_positions is None
            else positions_of_sites(site_positions, self.num_sites)
        )
        self.sublattice_labels = (
            np.zeros(self.num_sites, dtype=np.int64)
            if sublattice_labels is None
            else np.asarray(sublattice_labels, dtype=np.int64).reshape(self.num_sites)
        )

        # Precompile padded neighbor tables per color class for O(1) vectorized field evaluation!
        directed_adj: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(self.num_sites)]
        edge_pairs: List[Tuple[int, int]] = []
        for u, v, j_uv in self.bonds:
            directed_adj[u].append((v, j_uv))
            directed_adj[v].append((u, j_uv.T))
            edge_pairs.append((u, v))

        self.max_degree = max((len(nb) for nb in directed_adj), default=0)
        deg_pad = max(1, self.max_degree)
        self.nbr_idx = np.zeros((self.num_sites, deg_pad), dtype=np.int64)
        self.nbr_J_meV = np.zeros((self.num_sites, deg_pad, 3, 3), dtype=np.float64)
        for i in range(self.num_sites):
            for slot, (nbr_j, mat_ij) in enumerate(directed_adj[i]):
                self.nbr_idx[i, slot] = nbr_j
                self.nbr_J_meV[i, slot] = mat_ij

        self.color_classes = _greedy_vertex_coloring(self.num_sites, edge_pairs)

    @classmethod
    def from_spec(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        spin_length: float | None = None,
        energy_unit: str | None = None,
        field_tesla: Sequence[float] | None = None,
        g_tensor_override: np.ndarray | None = None,
    ) -> "ClassicalSpinLattice":
        """
        Compiles a declarative `SpinModelSpec` into a `ClassicalSpinLattice` (see `_from_spec_uniform_field`) and adds
        the per-site fields of `metadata["local_fields"]` (`-sum_i h_i . S_i`, energy unit of the spec, original sites).
        """
        sp = SpinModelSpec.of(spec)
        lat = cls._from_spec_uniform_field(
            sp,
            spin_length=spin_length,
            energy_unit=energy_unit,
            field_tesla=field_tesla,
            g_tensor_override=g_tensor_override,
        )
        lf = _spec_active_local_fields(sp)
        if lf is None or sp.family == "custom_spin_lattice":  # the graph of a custom lattice already carries its fields
            return lat
        vac = {int(v) for v in (sp.vacancy_sites or ())}
        act = [i for i in range(lf.shape[0]) if i not in vac]
        if len(act) != lat.num_sites:
            raise ValueError(f"metadata['local_fields'] has {len(act)} active sites, the lattice has {lat.num_sites}.")
        extra = lat.energy_scale_meV * lf[act]
        lat.eff_field_meV = lat.eff_field_meV + extra
        lat.pinned_field_meV = lat.pinned_field_meV + extra
        return lat

    @classmethod
    def _from_spec_uniform_field(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        spin_length: float | None = None,
        energy_unit: str | None = None,
        field_tesla: Sequence[float] | None = None,
        g_tensor_override: np.ndarray | None = None,
    ) -> "ClassicalSpinLattice":
        """
        Compiles a declarative `SpinModelSpec` into a `ClassicalSpinLattice`, deterministically
        refusing non-bilinear multi-spin / fermionic / bosonic families via `SolverRefusalError`.
        """
        sp = SpinModelSpec.of(spec)

        _supported_classical_families = {
            "custom_spin_lattice",
            "triangular_2d",
            "kagome_2d",
            "shastry_sutherland_2d",
            "jkgamma_j3",
            "kitaev_heisenberg",
            "kitaev_honeycomb",
            "hyperhoneycomb_3d",
            "spin1_haldane_chain",
            "heisenberg_xyz_chain",
        }
        if (
            sp.is_fermionic
            or sp.is_multilayer_hubbard
            or sp.is_tj_lattice
            or sp.is_custom_fermion_lattice
            or sp.is_impurity
            or sp.is_kondo_lattice
            or sp.is_periodic_anderson
            or sp.is_bosonic
            or sp.family == "toric_code_2d"
            or sp.family not in _supported_classical_families
        ):
            msg = (
                f"Refusing classical O(3) spin simulation for family={sp.family!r}: "
                "classical vector-spin MC applies strictly to bilinear/quadratic spin Hamiltonians, "
                "not itinerant fermion, boson, or 4-spin Toric Code stabilizer models."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "classical_spin_mc",
                    "eligible": False,
                    "family": sp.family,
                    "reason": msg,
                    "recommended_alternatives": ["ed", "camps", "mps", "stabilizer"],
                },
            )

        if sp.family in ("kitaev_honeycomb", "hyperhoneycomb_3d") and abs(sp.kappa) > 1.0e-15:
            msg = (
                f"Refusing classical O(3) spin simulation on {sp.family} with 3-spin chiral kappa={sp.kappa}: "
                "ClassicalSpinLattice requires 2-spin bilinear exchange."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "classical_spin_mc",
                    "eligible": False,
                    "family": sp.family,
                    "reason": msg,
                    "recommended_alternatives": ["free_majorana", "ed", "camps"],
                },
            )

        if sp.is_spin1 and abs(sp.beta_bq) > 1.0e-15:
            msg = (
                f"Refusing classical O(3) bilinear engine on spin1_haldane_chain with biquadratic beta_bq={sp.beta_bq}: "
                "set beta_bq=0 for bilinear classical Spin-1 MC or use quantum Spin-1 DMRG / ED."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "classical_spin_mc",
                    "eligible": False,
                    "family": sp.family,
                    "reason": msg,
                    "recommended_alternatives": ["ed", "mps", "aklt_exact"],
                },
            )

        u_str = coupling_unit(sp, energy_unit)
        e_scale = float(energy_to_mev(1.0, u_str))
        s_len = float(spin_length) if spin_length is not None else (1.0 if sp.is_spin1 else 0.5)

        if sp.family == "custom_spin_lattice":
            g_custom = sp.to_spin_graph()  # with the g tensors of the sites, if the specification has them
            cl_custom = g_custom.to_classical_spin_lattice(
                spin_length=s_len,
                energy_unit=u_str,
                energy_scale_meV=e_scale,
                field_tesla=field_tesla,
                g_tensor_override=g_tensor_override,
            )
            vac_set_c = set(g_custom.vacancy_sites)
            act_c = [i for i in range(g_custom.num_sites) if i not in vac_set_c]
            pinned_c = np.zeros((len(act_c), 3), dtype=np.float64)
            for idx_a, orig_i in enumerate(act_c):
                pinned_c[idx_a] += e_scale * g_custom.local_fields[orig_i]
                if abs(g_custom.pinning_field) > 1.0e-15 and int(g_custom.three_color_labels[orig_i]) == g_custom.pinning_sublattice:
                    pinned_c[idx_a, 2] += e_scale * g_custom.pinning_field
            cl_custom.pinned_field_meV = pinned_c
            cl_custom.uniform_field_meV = cl_custom.eff_field_meV - pinned_c
            return cl_custom

        if g_tensor_override is not None:
            g_phys = np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
        else:
            g_phys = sp.moment_g_tensor()

        # Effective Zeeman vector h_eff [meV] in `-h_eff . S_i`:
        #   - If physical `field_tesla` is supplied: h_eff = MUB_MEV_PER_T * (B_T @ g_phys)
        #   - Otherwise follow SpinModelSpec's internal dimensionless field scaled by `e_scale`:
        #     `e_scale * sp.mu_b * (B_cubic @ sp.resolved_g_tensor())`
        if field_tesla is not None:
            b_t = np.asarray(field_tesla, dtype=np.float64).reshape(3)
            h_eff_base = MUB_MEV_PER_T * (b_t @ g_phys)
        else:
            b_cub = np.asarray(sp.resolved_b_cubic(), dtype=np.float64)
            h_eff_base = e_scale * float(sp.mu_b) * (b_cub @ sp.resolved_g_tensor())

        bonds_mev: List[Tuple[int, int, np.ndarray]] = []
        onsite_k: np.ndarray | None = None
        sub_lbl: np.ndarray | None = None

        if sp.is_frustrated_2d_spin:
            has_xy_aniso = (sp.Jx is not None or sp.Jy is not None) and (
                abs(float(sp.J if sp.Jx is None else sp.Jx) - float(sp.J if sp.Jy is None else sp.Jy)) > 1.0e-14
            )
            if has_xy_aniso:
                sp_iso = SpinModelSpec.from_dict({**sp.to_dict(), "Jx": None, "Jy": None})
                fm2: FrustratedSpin2DModel = sp_iso.to_frustrated_2d_model()
                jx_ov = float(sp.J if sp.Jx is None else sp.Jx)
                jy_ov = float(sp.J if sp.Jy is None else sp.Jy)
            else:
                fm2 = sp.to_frustrated_2d_model()
                jx_ov, jy_ov = None, None
            vac_set = set(fm2.vacancy_sites)
            act = [i for i in range(fm2.n_sites) if i not in vac_set]
            s_map = {orig: idx for idx, orig in enumerate(act)}
            n_sites = len(act)
            pos = fm2.site_positions[act]
            sub_lbl = fm2.three_color_labels[act]
            h_uniform = np.broadcast_to(h_eff_base[None, :], (n_sites, 3)).copy()
            h_pinned = np.zeros((n_sites, 3), dtype=np.float64)
            if abs(fm2.pinning_field) > 1.0e-15:
                for idx_a, s_orig in enumerate(act):
                    if int(fm2.three_color_labels[s_orig]) == int(fm2.pinning_sublattice):
                        h_pinned[idx_a, 2] += e_scale * fm2.pinning_field
            h_eff = h_uniform + h_pinned
            single: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
            for b, step in fm2.single_bonds:
                if b.u in s_map and b.v in s_map:
                    xy = (jx_ov, jy_ov) if jx_ov is not None and jy_ov is not None and b.kind in ("nn", "dimer") else (b.j_xy, b.j_xy)
                    j_mat = np.diag([*xy, b.j_z]) + _dm_antisymmetric_matrix(b.dm_vec)
                    single.append((s_map[b.u], s_map[b.v], e_scale * j_mat, np.append(step, 0.0)))
            return cls(
                n_sites,
                [bond[:3] for bond in single],
                single_bonds=single,
                spin_length=s_len,
                eff_field_meV=h_eff,
                pinned_field_meV=h_pinned,
                uniform_field_meV=h_uniform,
                g_tensor=g_phys,
                site_positions=pos,
                sublattice_labels=sub_lbl,
                family=sp.family,
                energy_unit=u_str,
                energy_scale_meV=e_scale,
            )

        if sp.family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
            kx, ky, kz = sp.resolved_kitaev_couplings()
            j_iso = 0.0 if sp.family == "kitaev_honeycomb" else float(sp.J)
            gam = float(sp.Gamma) if sp.family == "jkgamma_j3" else 0.0
            j3 = float(sp.J3) if sp.family == "jkgamma_j3" else 0.0
            hc = JKGammaJ3Honeycomb(
                sp.l1,
                sp.l2,
                J=j_iso,
                K=kx,
                Gamma=gam,
                J3=j3,
                bc_x=sp.bc_x,
                bc_y=sp.bc_y,
            )
            vac_set = set(int(v) for v in (sp.vacancy_sites or ()))
            for v in vac_set:
                if not (0 <= v < hc.P):
                    raise ValueError(f"vacancy site {v} out of range [0, {hc.P})")
            act = [i for i in range(hc.P) if i not in vac_set]
            s_map = {orig: idx for idx, orig in enumerate(act)}
            n_sites = len(act)
            k_map = {"x": kx, "y": ky, "z": kz}
            off_map = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}
            ax_idx = {"x": 0, "y": 1, "z": 2}
            for u, v, ch in hc.nn_bonds:
                if int(u) not in s_map or int(v) not in s_map:
                    continue
                jm = j_iso * np.eye(3, dtype=np.float64)
                jm[ax_idx[ch], ax_idx[ch]] += k_map[ch]
                a_i, b_i = off_map[ch]
                jm[a_i, b_i] += gam
                jm[b_i, a_i] += gam
                bonds_mev.append((s_map[int(u)], s_map[int(v)], e_scale * jm))
            if abs(j3) > 1.0e-15:
                for u, v in hc.j3_bonds:
                    if int(u) in s_map and int(v) in s_map:
                        bonds_mev.append((s_map[int(u)], s_map[int(v)], (e_scale * j3) * np.eye(3, dtype=np.float64)))

            pos = hc.positions[act].copy()
            sub_lbl = np.array([q & 1 for q in act], dtype=np.int64)
            return cls(
                n_sites,
                bonds_mev,
                spin_length=s_len,
                eff_field_meV=h_eff_base,
                g_tensor=g_phys,
                site_positions=pos,
                sublattice_labels=sub_lbl,
                family=sp.family,
                energy_unit=u_str,
                energy_scale_meV=e_scale,
            )

        if sp.family == "hyperhoneycomb_3d":
            kx, ky, kz = sp.resolved_kitaev_couplings()
            hh = KitaevHyperhoneycomb3D(sp.l1, sp.l2, sp.l3, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz)
            vac_set = set(int(v) for v in (sp.vacancy_sites or ()))
            for v in vac_set:
                if not (0 <= v < hh.P):
                    raise ValueError(f"vacancy site {v} out of range [0, {hh.P})")
            act = [i for i in range(hh.P) if i not in vac_set]
            s_map = {orig: idx for idx, orig in enumerate(act)}
            ax_idx = {"x": 0, "y": 1, "z": 2}
            k_map = {"x": kx, "y": ky, "z": kz}
            for u, v, ch, _ in hh.bonds:
                if int(u) not in s_map or int(v) not in s_map:
                    continue
                jm = np.zeros((3, 3), dtype=np.float64)
                jm[ax_idx[str(ch)], ax_idx[str(ch)]] = e_scale * k_map[str(ch)]
                bonds_mev.append((s_map[int(u)], s_map[int(v)], jm))
            return cls(
                len(act),
                bonds_mev,
                spin_length=s_len,
                eff_field_meV=h_eff_base,
                g_tensor=g_phys,
                site_positions=hh.positions[act].copy(),
                sublattice_labels=np.array([q & 3 for q in act], dtype=np.int64),
                family=sp.family,
                energy_unit=u_str,
                energy_scale_meV=e_scale,
            )

        if sp.is_spin1:
            s1 = sp.to_spin1_model()
            vac_set = set(sp.vacancy_sites or ())
            act = [i for i in range(s1.n_sites) if i not in vac_set]
            s_map = {orig: idx for idx, orig in enumerate(act)}
            n_sites = len(act)
            n_raw = s1.n_sites if (s1.periodic and s1.n_sites > 2) else (s1.n_sites - 1)
            j_m = (e_scale * float(s1.J)) * np.eye(3, dtype=np.float64)
            for i in range(n_raw):
                j = (i + 1) % s1.n_sites
                if i in s_map and j in s_map and s_map[i] != s_map[j]:
                    bonds_mev.append((s_map[i], s_map[j], j_m))
            if abs(s1.D) > 1.0e-15:
                onsite_k = np.diag([0.0, 0.0, e_scale * float(s1.D)])
            pos = np.asarray(act, dtype=np.float64).reshape(n_sites, 1)
            return cls(
                n_sites,
                bonds_mev,
                spin_length=s_len,
                onsite_anisotropy_meV=onsite_k,
                eff_field_meV=h_eff_base,
                g_tensor=g_phys,
                site_positions=pos,
                family=sp.family,
                energy_unit=u_str,
                energy_scale_meV=e_scale,
            )

        # Default 1D heisenberg_xyz_chain (with optional vacancies & DM)
        vac_set = set(sp.vacancy_sites or ())
        p_full = sp.P
        act = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act)}
        n_sites = len(act)
        jx = float(sp.J if sp.Jx is None else sp.Jx)
        jy = float(sp.J if sp.Jy is None else sp.Jy)
        jz = float(sp.J if sp.Jz is None else sp.Jz)
        j_mat = e_scale * (np.diag([jx, jy, jz]) + _dm_antisymmetric_matrix(sp.Dm))
        n_raw = p_full if (sp.bc_x == "periodic" and p_full > 2) else (p_full - 1)
        for i in range(n_raw):
            j = (i + 1) % p_full
            if i in s_map and j in s_map and s_map[i] != s_map[j]:
                bonds_mev.append((s_map[i], s_map[j], j_mat))
        pos = np.asarray(act, dtype=np.float64).reshape(n_sites, 1)
        return cls(
            n_sites,
            bonds_mev,
            spin_length=s_len,
            eff_field_meV=h_eff_base,
            g_tensor=g_phys,
            site_positions=pos,
            family=sp.family,
            energy_unit=u_str,
            energy_scale_meV=e_scale,
        )

    def evaluate_energies_meV(self, spins: np.ndarray) -> np.ndarray:
        """
        Evaluates exact total energy `H_cl` [`meV`] for a batch of `(R, N, 3)` (or single `(N, 3)`)
        spin configurations.
        """
        single = spins.ndim == 2
        s_arr = np.asarray(spins, dtype=np.float64)
        if single:
            s_arr = s_arr[None, :, :]
        # Exchange term: 0.5 * sum_i S_i . sum_{slot} J_{i,slot} S_{nbr[i,slot]}
        s_nbr = s_arr[:, self.nbr_idx, :]  # (R, N, deg, 3)
        ex_field = np.einsum("ndab,rndb->rna", self.nbr_J_meV, s_nbr)
        e_ex = 0.5 * np.einsum("rna,rna->r", s_arr, ex_field)
        e_zeeman = -np.einsum("rna,na->r", s_arr, self.eff_field_meV)
        e_tot = e_ex + e_zeeman
        if self.has_onsite_anisotropy:
            e_tot = e_tot + np.einsum("rna,nab,rnb->r", s_arr, self.onsite_K_meV, s_arr)
        return float(e_tot[0]) if single else e_tot  # type: ignore[return-value]


# ============================================================================
# 2. Exact Analytical Classical References (Fisher 1D Chain & Luttinger-Tisza)
# ============================================================================


def exact_fisher_1d_classical_chain(
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    num_sites: int = 16,
    J_meV: float = 1.0,
    spin_length: float = 0.5,
    g_iso: float = 2.0,
) -> Dict[str, Any]:
    """
    Exact analytical thermodynamics of an **open** `N`-site 1D classical isotropic Heisenberg chain
    `H = J sum_{i=0}^{N-2} S_i . S_{i+1}` (`|S_i| = S`, `B = 0`) [M. E. Fisher, Am. J. Phys. 32, 343 (1964)]:

      - `u(K) = coth(K) - 1 / K` with `K = beta * J * S^2`
      - `<S_i . S_j>_T = S^2 * (-u(K))^{|i - j|}`
      - `E(T) / N = -[(N - 1) / N] * J * S^2 * u(K)` [`meV`]
      - `C(T) / k_B = [(N - 1) / N] * (1 - K^2 / sinh^2(K))`
      - `chi_iso(T)` [`emu / mol`] from the exact finite-`N` geometrical sum of `(-u)^r`.
    """
    n = int(num_sites)
    if n < 2:
        raise ValueError("Fisher 1D chain requires num_sites >= 2")
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    s_len = float(spin_length)
    s2 = s_len * s_len
    j_val = float(J_meV)
    bond_frac = float(n - 1) / float(n)

    u_arr = np.zeros_like(temps)
    e_per_site = np.zeros_like(temps)
    c_over_kb = np.zeros_like(temps)
    chi_emu = np.zeros_like(temps)

    for idx, tk in enumerate(temps):
        kbt = KB_MEV_PER_K * float(tk)
        k_arg = (j_val * s2) / kbt
        ak = abs(k_arg)
        if ak < 1.0e-5:
            # Taylor expansion: coth(x) - 1/x = x/3 - x^3/45 + 2*x^5/945
            u_val = (k_arg / 3.0) - (k_arg ** 3) / 45.0
            c_bond = (k_arg * k_arg) / 3.0 - (k_arg ** 4) / 15.0
        elif ak > 40.0:
            sgn = 1.0 if k_arg >= 0.0 else -1.0
            u_val = sgn - (1.0 / k_arg)
            c_bond = 1.0
        else:
            u_val = (1.0 / math.tanh(k_arg)) - (1.0 / k_arg)
            sh = math.sinh(k_arg)
            c_bond = 1.0 - (k_arg * k_arg) / (sh * sh)

        u_arr[idx] = u_val
        e_per_site[idx] = -bond_frac * j_val * s2 * u_val
        c_over_kb[idx] = bond_frac * c_bond

        # Finite-N geometric sum: 1 + (2/N) sum_{r=1}^{N-1} (N - r) (-u)^r
        r_vec = np.arange(1, n, dtype=np.float64)
        corr_factor = 1.0 + (2.0 / float(n)) * float(np.sum((float(n) - r_vec) * ((-u_val) ** r_vec)))
        chi_ion_mev_inv = ((float(g_iso) ** 2) * s2 / (3.0 * kbt)) * corr_factor
        chi_emu[idx] = CHI_ION_MEV_TO_EMU_PER_MOL * chi_ion_mev_inv

    return {
        "temperatures_K": temps,
        "langevin_u": u_arr,
        "nn_spin_dot_corr": -s2 * u_arr,
        "internal_energy_per_site_meV": e_per_site,
        "specific_heat_over_kB": c_over_kb,
        "specific_heat_J_per_mol_K": R_GAS_J_PER_MOL_K * c_over_kb,
        "chi_iso_emu_per_mol": chi_emu,
    }


def luttinger_tisza_lower_bound(
    spec_or_lattice: SpinModelSpec | Mapping[str, Any] | ClassicalSpinLattice,
    *,
    spin_length: float | None = None,
    energy_unit: str | None = None,
) -> Dict[str, Any]:
    """
    Computes the rigorous zero-field Luttinger-Tisza variational ground-state energy lower bound
    `E_cl / N >= lambda_min(M) * S^2` on the symmetric `(3N) x (3N)` bilinear interaction matrix
    `H_0(S) = S_flat^T M S_flat` under the weak spherical constraint `sum_i |S_i|^2 = N S^2`,
    and checks whether the lowest eigenspace satisfies uniform local norm `|S_i| == S`.
    Applies to the bilinear exchange interaction `H_0(S)` only (uniform Zeeman fields and
    site-dependent `metadata["local_fields"]` linear terms are excluded).
    """
    if isinstance(spec_or_lattice, ClassicalSpinLattice):
        lat = spec_or_lattice
        if spin_length is not None or energy_unit is not None:
            new_s = float(spin_length) if spin_length is not None else lat.spin_length
            new_u = str(energy_unit) if energy_unit is not None else lat.energy_unit
            new_scale = float(energy_to_mev(1.0, new_u))
            ratio = new_scale / max(1.0e-15, lat.energy_scale_meV)
            lat = ClassicalSpinLattice(
                lat.num_sites,
                [(u, v, ratio * jm) for u, v, jm in lat.bonds],
                spin_length=new_s,
                onsite_anisotropy_meV=(ratio * lat.onsite_K_meV if lat.has_onsite_anisotropy else None),
                eff_field_meV=ratio * lat.eff_field_meV,
                g_tensor=lat.g_tensor,
                g_tensors=(lat.g_tensors if lat.has_site_g_tensors else None),
                site_positions=lat.site_positions,
                sublattice_labels=lat.sublattice_labels,
                family=lat.family,
                energy_unit=new_u,
                energy_scale_meV=new_scale,
            )
    else:
        lat = ClassicalSpinLattice.from_spec(spec_or_lattice, spin_length=spin_length, energy_unit=energy_unit)
    n = lat.num_sites
    if n > 1024:
        raise ValueError(f"Dense (3N x 3N) Luttinger-Tisza check supports N <= 1024 (got N={n}).")

    m_mat = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for u, v, j_uv in lat.bonds:
        # S_u^T J_uv S_v = 0.5 * (S_u^T J_uv S_v + S_v^T J_uv^T S_u)
        m_mat[3 * u : 3 * u + 3, 3 * v : 3 * v + 3] += 0.5 * j_uv
        m_mat[3 * v : 3 * v + 3, 3 * u : 3 * u + 3] += 0.5 * j_uv.T
    if lat.has_onsite_anisotropy:
        for i in range(n):
            m_mat[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += lat.onsite_K_meV[i]

    m_mat = 0.5 * (m_mat + m_mat.T)
    evals, evecs = np.linalg.eigh(m_mat)
    lam_min = float(evals[0])
    s2 = lat.spin_length * lat.spin_length
    e_lb_per_site_mev = lam_min * s2

    # Check degenerate ground-manifold local spin-length uniformity:
    # Average |v_i|^2 across the degenerate lowest eigenspace (within 1e-10 meV):
    # For coplanar/spiral/collinear states on equivalent-site lattices, the projector trace per site
    # equals (d_deg / N), giving a clean necessary check for the strong spherical constraint!
    deg_mask = evals <= (lam_min + 1.0e-9 * max(1.0, abs(lam_min)))
    v_deg = evecs[:, deg_mask]  # (3N, d_deg)
    d_deg = int(v_deg.shape[1])
    site_weights = np.sum(v_deg.reshape(n, 3, d_deg) ** 2, axis=(1, 2)) / float(max(1, d_deg))
    target_w = 1.0 / float(n)
    rel_norm_spread = float(np.max(np.abs(site_weights - target_w)) / target_w)
    # Also check single-eigenvector norm spread for collinear states
    v0_norms = np.linalg.norm(evecs[:, 0].reshape(n, 3), axis=1)
    single_vec_rel_spread = float(np.max(np.abs(v0_norms - np.mean(v0_norms))) / max(1.0e-15, float(np.mean(v0_norms))))

    return {
        "num_sites": n,
        "spin_length": lat.spin_length,
        "lambda_min_meV": lam_min,
        "lower_bound_energy_per_site_meV": e_lb_per_site_mev,
        "lower_bound_energy_per_site_model_unit": e_lb_per_site_mev / max(1.0e-15, lat.energy_scale_meV),
        "ground_manifold_degeneracy": d_deg,
        "manifold_site_weight_rel_spread": rel_norm_spread,
        "single_mode_norm_rel_spread": single_vec_rel_spread,
        "weak_subspace_uniform_site_weight": bool(rel_norm_spread <= 1.0e-6),
    }


# ============================================================================
# 3. Parallel-Tempering Heatbath + Overrelaxation Monte Carlo Engine
# ============================================================================


def _integrated_autocorrelation_time(series: np.ndarray) -> float:
    """Madras-Sokal self-consistent windowed integrated autocorrelation time `tau_int >= 0.5`."""
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 8:
        return 0.5
    xc = x - float(np.mean(x))
    var = float(np.dot(xc, xc) / float(n))
    if var <= 1.0e-20:
        return 0.5
    # FFT autocorrelation
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    f_x = np.fft.rfft(xc, n=n_fft)
    acf = np.fft.irfft(f_x * np.conj(f_x), n=n_fft)[: n // 2]
    acf /= float(n) * var
    tau = 0.5
    for lag in range(1, acf.size):
        if acf[lag] <= 0.0:
            break
        tau += float(acf[lag])
        if float(lag) >= 6.0 * tau:
            break
    return max(0.5, tau)


def _jackknife_mean_and_err(values: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Leave-one-bin-out Jackknife mean & 1-sigma standard error."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    b = min(int(n_bins), x.size)
    if b < 2:
        return (float(np.mean(x)) if x.size > 0 else 0.0), 0.0
    trimmed = x[: (x.size // b) * b].reshape(b, -1)
    bin_means = np.mean(trimmed, axis=1)
    full_mean = float(np.mean(bin_means))
    jk_leaves = (float(b) * full_mean - bin_means) / float(b - 1)
    err = math.sqrt(float(b - 1) / float(b) * float(np.sum((jk_leaves - full_mean) ** 2)))
    return full_mean, err


@dataclass
class ClassicalMCResult:
    """Output of `run_classical_spin_mc` with statistical & classical-limit guardrails."""

    family: str
    num_sites: int
    spin_length: float
    energy_unit: str
    temperatures_K: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_per_site_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    specific_heat_over_kB: np.ndarray
    magnetization_m_over_msat: np.ndarray  # signed projection along B (or <M_z>/(N*S) when B=0)
    magnetization_rms_over_msat: np.ndarray  # sqrt(<|M|^2>) / (N*S)
    chi_spin_tensor_emu_per_mol: np.ndarray  # (n_T, 3, 3)
    chi_iso_emu_per_mol: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    swap_acceptance_rates: np.ndarray
    energy_tau_int_sweeps: np.ndarray
    collinearity_parameter: np.ndarray  # <(S_i . z_hat)^2> / (S^2 / 3) - 1 (0 isotropic -> +2 Ising collinear)
    triangular_uud_order: np.ndarray | None
    q_grid: np.ndarray | None
    static_structure_factor_sq: np.ndarray | None  # (n_T, n_q)
    luttinger_tisza_audit: Dict[str, Any] | None
    guardrail_warnings: List[str] = field(default_factory=list)
    n_therm_sweeps: int = 0
    n_meas_sweeps: int = 0
    n_overrelaxation: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "num_sites": self.num_sites,
            "spin_length": self.spin_length,
            "energy_unit": self.energy_unit,
            "temperatures_K": self.temperatures_K.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "internal_energy_per_site_err_meV": self.internal_energy_per_site_err_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "specific_heat_over_kB": self.specific_heat_over_kB.tolist(),
            "magnetization_m_over_msat": self.magnetization_m_over_msat.tolist(),
            "magnetization_rms_over_msat": self.magnetization_rms_over_msat.tolist(),
            "chi_spin_tensor_emu_per_mol": self.chi_spin_tensor_emu_per_mol.tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "swap_acceptance_rates": self.swap_acceptance_rates.tolist(),
            "energy_tau_int_sweeps": self.energy_tau_int_sweeps.tolist(),
            "collinearity_parameter": self.collinearity_parameter.tolist(),
            "triangular_uud_order": (
                None if self.triangular_uud_order is None else self.triangular_uud_order.tolist()
            ),
            "q_grid": None if self.q_grid is None else self.q_grid.tolist(),
            "static_structure_factor_sq": (
                None if self.static_structure_factor_sq is None else self.static_structure_factor_sq.tolist()
            ),
            "luttinger_tisza_audit": self.luttinger_tisza_audit,
            "guardrail_warnings": list(self.guardrail_warnings),
            "n_therm_sweeps": self.n_therm_sweeps,
            "n_meas_sweeps": self.n_meas_sweeps,
            "n_overrelaxation": self.n_overrelaxation,
            "elapsed_s": round(self.elapsed_s, 6),
        }


def run_classical_spin_mc(
    spec_or_lattice: SpinModelSpec | Mapping[str, Any] | ClassicalSpinLattice,
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    spin_length: float | None = None,
    energy_unit: str | None = None,
    field_tesla: Sequence[float] | None = None,
    g_tensor_override: np.ndarray | None = None,
    n_therm: int = 300,
    n_sweeps: int = 600,
    n_overrelaxation: int = 3,
    swap_interval: int = 1,
    n_jackknife_bins: int = 10,
    q_grid: np.ndarray | Sequence[Sequence[float]] | None = None,
    check_luttinger_tisza: bool = True,
    seed: int = 42,
    use_cpp: bool = True,
    use_stm_wavefront: bool = True,
    n_threads: int = 0,
) -> ClassicalMCResult:
    """
    Executes color-sublattice-vectorized classical `O(3)` spin Parallel-Tempering Monte Carlo
    (exact spherical Heatbath + `n_overrelaxation` microcanonical Overrelaxation sweeps per MC step)
    across `temperatures_K`.
    """
    t0 = time.perf_counter()
    if isinstance(spec_or_lattice, ClassicalSpinLattice):
        lat = spec_or_lattice
        if any(x is not None for x in (spin_length, energy_unit, field_tesla, g_tensor_override)):
            new_s = float(spin_length) if spin_length is not None else lat.spin_length
            new_u = str(energy_unit) if energy_unit is not None else lat.energy_unit
            new_scale = float(energy_to_mev(1.0, new_u))
            ratio = new_scale / max(1.0e-15, lat.energy_scale_meV)
            new_g = (
                np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
                if g_tensor_override is not None
                else lat.g_tensor
            )
            new_gt = None if g_tensor_override is not None else (lat.g_tensors if lat.has_site_g_tensors else None)
            new_pinned = ratio * lat.pinned_field_meV
            if field_tesla is not None:
                b_t = np.asarray(field_tesla, dtype=np.float64).reshape(3)
                if new_gt is not None:
                    h_zeeman = MUB_MEV_PER_T * np.einsum("a,nab->nb", b_t, new_gt)
                else:
                    h_zeeman = np.broadcast_to((MUB_MEV_PER_T * (b_t @ new_g))[None, :], (lat.num_sites, 3)).copy()
                new_uniform = h_zeeman
                new_h = new_pinned + new_uniform
            else:
                new_uniform = ratio * lat.uniform_field_meV
                new_h = ratio * lat.eff_field_meV
            lat = ClassicalSpinLattice(
                lat.num_sites,
                [(u, v, ratio * jm) for u, v, jm in lat.bonds],
                spin_length=new_s,
                onsite_anisotropy_meV=(ratio * lat.onsite_K_meV if lat.has_onsite_anisotropy else None),
                eff_field_meV=new_h,
                pinned_field_meV=new_pinned,
                uniform_field_meV=new_uniform,
                g_tensor=new_g,
                g_tensors=new_gt,
                site_positions=lat.site_positions,
                sublattice_labels=lat.sublattice_labels,
                family=lat.family,
                energy_unit=new_u,
                energy_scale_meV=new_scale,
            )
    else:
        lat = ClassicalSpinLattice.from_spec(
            spec_or_lattice,
            spin_length=spin_length,
            energy_unit=energy_unit,
            field_tesla=field_tesla,
            g_tensor_override=g_tensor_override,
        )

    temps_raw = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps_raw.size == 0 or not np.all(np.isfinite(temps_raw)) or np.any(temps_raw <= 0.0):
        raise ValueError("temperatures_K must be non-empty, finite, and strictly positive.")
    # Sort ascending in T for adjacent parallel-tempering ladder, then restore caller order at end!
    sort_ord = np.argsort(temps_raw, kind="stable")
    inv_ord = np.argsort(sort_ord)
    temps = temps_raw[sort_ord]
    n_rep = int(temps.size)
    betas_mev = 1.0 / (KB_MEV_PER_K * temps)  # (R,)

    n = lat.num_sites
    s_len = lat.spin_length
    n_th = max(10, int(n_therm))
    n_ms = max(20, int(n_sweeps))
    n_or = max(0, int(n_overrelaxation))
    sw_int = max(1, int(swap_interval))

    # Field projection unit vector (default +z when zero external field)
    mean_h = np.mean(lat.eff_field_meV, axis=0)
    h_nrm = float(np.linalg.norm(mean_h))
    b_hat = (mean_h / h_nrm) if h_nrm > 1.0e-14 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    is_tri_3sub = (lat.family == "triangular_2d") and (int(np.max(lat.sublattice_labels)) == 2) and (n % 3 == 0)

    if q_grid is not None:
        qs = np.asarray(q_grid, dtype=np.float64)
        if qs.ndim == 1:
            qs = qs[:, None]
        pos_dim = int(lat.site_positions.shape[1]) if lat.site_positions.ndim == 2 else 1
        if int(qs.shape[1]) != pos_dim:
            raise ValueError(
                f"q_grid vector dimension ({qs.shape[1]}) does not match lattice site_positions dimension ({pos_dim})."
            )
    else:
        qs = None

    def _finalize_mc_result(
        u_mean_v: np.ndarray,
        u_err_v: np.ndarray,
        cv_mol_v: np.ndarray,
        cv_mol_err_v: np.ndarray,
        cv_over_kb_v: np.ndarray,
        m_par_v: np.ndarray,
        m_rms_v: np.ndarray,
        chi_ten_v: np.ndarray,
        chi_iso_v: np.ndarray,
        chi_iso_err_v: np.ndarray,
        sw_rates_v: np.ndarray,
        tau_e_v: np.ndarray,
        collin_v: np.ndarray,
        uud_v: np.ndarray | None,
        sq_v: np.ndarray | None,
    ) -> ClassicalMCResult:
        lt_audit_loc: Dict[str, Any] | None = None
        warnings_loc: List[str] = [
            f"Classical O(3) spins use fixed length |S_i|^2 = S^2 = {s_len * s_len:.4g} (whereas quantum Spin-S has "
            f"<S_i^2> = S(S+1) = {s_len * (s_len + 1.0):.4g}, ratio (S+1)/S = {(s_len + 1.0) / s_len:.4g}): "
            "do not fit bare classical S = 1/2 high-T Curie susceptibility directly to experimental emu/mol data without accounting for S(S+1)/S^2."
        ]
        if check_luttinger_tisza and n <= 1024 and float(np.max(np.abs(lat.eff_field_meV))) <= 1.0e-14:
            lt_audit_loc = luttinger_tisza_lower_bound(lat)
            e_lb = float(lt_audit_loc["lower_bound_energy_per_site_meV"])
            min_excess = float(np.min(u_mean_v) - e_lb)
            lt_audit_loc["lowest_mc_energy_excess_above_lt_meV"] = min_excess
            if min_excess < -1.0e-9:
                warnings_loc.append(
                    f"Unexpected Luttinger-Tisza lower-bound violation ({min_excess:.3e} meV < 0); inspect bond matrix symmetry."
                )
        if float(cv_over_kb_v[0]) > 0.70:
            warnings_loc.append(
                f"Low-temperature classical equipartition regime detected at T_min = {float(temps[0]):.3g} K "
                f"(C / k_B = {float(cv_over_kb_v[0]):.3f} -> 1 as T -> 0, violating the quantum 3rd law C(T -> 0) -> 0); "
                "use quantum FTLM / Purification / METTS for low-T specific heat."
            )
        max_tau = float(np.max(tau_e_v))
        if float(n_ms) < 20.0 * max_tau:
            warnings_loc.append(
                f"Autocorrelation warning: max energy tau_int = {max_tau:.2f} sweeps with n_sweeps = {n_ms} "
                f"(< 20 * tau_int); increase n_sweeps or n_overrelaxation for glassy / frustrated low-T regimes."
            )
        if sw_rates_v.size > 0 and float(np.min(sw_rates_v)) < 0.05:
            warnings_loc.append(
                f"Minimum parallel-tempering swap acceptance {float(np.min(sw_rates_v)):.3f} < 5%; "
                "use a denser geometric temperature grid across phase transitions."
            )
        return ClassicalMCResult(
            family=lat.family,
            num_sites=n,
            spin_length=s_len,
            energy_unit=lat.energy_unit,
            temperatures_K=temps[inv_ord],
            internal_energy_per_site_meV=u_mean_v[inv_ord],
            internal_energy_per_site_err_meV=u_err_v[inv_ord],
            specific_heat_J_per_mol_K=cv_mol_v[inv_ord],
            specific_heat_err_J_per_mol_K=cv_mol_err_v[inv_ord],
            specific_heat_over_kB=cv_over_kb_v[inv_ord],
            magnetization_m_over_msat=m_par_v[inv_ord],
            magnetization_rms_over_msat=m_rms_v[inv_ord],
            chi_spin_tensor_emu_per_mol=chi_ten_v[inv_ord],
            chi_iso_emu_per_mol=chi_iso_v[inv_ord],
            chi_iso_err_emu_per_mol=chi_iso_err_v[inv_ord],
            swap_acceptance_rates=sw_rates_v,
            energy_tau_int_sweeps=tau_e_v[inv_ord],
            collinearity_parameter=collin_v[inv_ord],
            triangular_uud_order=None if uud_v is None else uud_v[inv_ord],
            q_grid=qs,
            static_structure_factor_sq=None if sq_v is None else sq_v[inv_ord],
            luttinger_tisza_audit=lt_audit_loc,
            guardrail_warnings=warnings_loc,
            n_therm_sweeps=n_th,
            n_meas_sweeps=n_ms,
            n_overrelaxation=n_or,
            elapsed_s=time.perf_counter() - t0,
        )

    cpp_mod = _try_load_classical_mc_cpp() if (bool(use_cpp) and not lat.has_site_g_tensors) else None
    if cpp_mod is not None:
        cpp_tabs = getattr(lat, "_cpp_tables_cache", None)
        if cpp_tabs is None:
            m_bonds = len(lat.bonds)
            bond_u = np.array([u for u, _, _ in lat.bonds], dtype=np.int32)
            bond_v = np.array([v for _, v, _ in lat.bonds], dtype=np.int32)
            bond_j_flat = (
                np.stack([j_uv.reshape(9) for _, _, j_uv in lat.bonds], axis=0).astype(np.float64)
                if m_bonds > 0
                else np.zeros((0, 9), dtype=np.float64)
            )
            dir_adj: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n)]
            for u, v, j_uv in lat.bonds:
                dir_adj[u].append((v, j_uv))
                dir_adj[v].append((u, j_uv.T))
            adj_offsets = np.zeros(n + 1, dtype=np.int32)
            adj_nbr_l: List[int] = []
            adj_j_l: List[np.ndarray] = []
            for i in range(n):
                adj_offsets[i] = len(adj_nbr_l)
                for nb_j, mat_ij in dir_adj[i]:
                    adj_nbr_l.append(nb_j)
                    adj_j_l.append(mat_ij.reshape(9))
            adj_offsets[n] = len(adj_nbr_l)
            adj_nbr = np.asarray(adj_nbr_l, dtype=np.int32)
            adj_j_flat = (
                np.stack(adj_j_l, axis=0).astype(np.float64)
                if adj_j_l
                else np.zeros((0, 9), dtype=np.float64)
            )
            c_offs = [0]
            c_sites_l: List[np.ndarray] = []
            for c_arr in lat.color_classes:
                if c_arr.size > 0:
                    c_sites_l.append(c_arr.astype(np.int32))
                    c_offs.append(c_offs[-1] + int(c_arr.size))
            color_offsets = np.asarray(c_offs, dtype=np.int32)
            color_sites = (
                np.concatenate(c_sites_l) if c_sites_l else np.arange(n, dtype=np.int32)
            )
            if color_offsets.size <= 1:
                color_offsets = np.array([0, n], dtype=np.int32)
            onsite_k_flat = np.ascontiguousarray(lat.onsite_K_meV.reshape(n, 9), dtype=np.float64)
            sub_lbl_i32 = np.ascontiguousarray(lat.sublattice_labels, dtype=np.int32)
            cpp_tabs = (
                bond_u,
                bond_v,
                bond_j_flat,
                adj_offsets,
                adj_nbr,
                adj_j_flat,
                color_offsets,
                color_sites,
                onsite_k_flat,
                sub_lbl_i32,
            )
            lat._cpp_tables_cache = cpp_tabs  # type: ignore[attr-defined]

        (
            bond_u,
            bond_v,
            bond_j_flat,
            adj_offsets,
            adj_nbr,
            adj_j_flat,
            color_offsets,
            color_sites,
            onsite_k_flat,
            sub_lbl_i32,
        ) = cpp_tabs
        if qs is not None:
            qr = qs @ lat.site_positions.T
            q_cos = np.ascontiguousarray(np.cos(qr), dtype=np.float64)
            q_sin = np.ascontiguousarray(-np.sin(qr), dtype=np.float64)
            has_q = True
        else:
            q_cos = np.zeros((0, n), dtype=np.float64)
            q_sin = np.zeros((0, n), dtype=np.float64)
            has_q = False

        with scoped_solver_run(action="run_classical_spin_mc", family=lat.family, solver="classical_pt_mc_cpp20"):
            note_temperatures(temps)
            rc = cpp_mod.run_classical_spin_mc_cpp(
                num_sites=n,
                spin_length=float(s_len),
                bond_u=bond_u,
                bond_v=bond_v,
                bond_J_flat=bond_j_flat,
                adj_offsets=adj_offsets,
                adj_nbr=adj_nbr,
                adj_J_flat=adj_j_flat,
                color_offsets=color_offsets,
                color_sites=color_sites,
                eff_field_meV=np.ascontiguousarray(lat.eff_field_meV, dtype=np.float64),
                has_onsite_anisotropy=bool(lat.has_onsite_anisotropy),
                onsite_K_flat=onsite_k_flat,
                g_tensor=np.ascontiguousarray(lat.g_tensor, dtype=np.float64),
                b_hat=np.ascontiguousarray(b_hat, dtype=np.float64),
                is_tri_3sub=bool(is_tri_3sub),
                sublattice_labels=sub_lbl_i32,
                has_q_grid=has_q,
                q_cos=q_cos,
                q_sin=q_sin,
                temperatures_sorted_K=np.ascontiguousarray(temps, dtype=np.float64),
                n_therm=n_th,
                n_sweeps=n_ms,
                n_overrelaxation=n_or,
                swap_interval=sw_int,
                n_jackknife_bins=int(n_jackknife_bins),
                master_seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
                use_stm_wavefront=bool(use_stm_wavefront),
                n_threads=int(n_threads),
            )

        u_mean = np.asarray(rc["internal_energy_per_site_meV"], dtype=np.float64)
        u_err = np.asarray(rc["internal_energy_per_site_err_meV"], dtype=np.float64)
        cv_mol = np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64)
        cv_mol_err = np.asarray(rc["specific_heat_err_J_per_mol_K"], dtype=np.float64)
        cv_over_kb = np.asarray(rc["specific_heat_over_kB"], dtype=np.float64)
        m_par_mean = np.asarray(rc["magnetization_m_over_msat"], dtype=np.float64)
        m_rms_mean = np.asarray(rc["magnetization_rms_over_msat"], dtype=np.float64)
        chi_ten = np.asarray(rc["chi_spin_tensor_emu_per_mol"], dtype=np.float64)
        chi_iso = np.asarray(rc["chi_iso_emu_per_mol"], dtype=np.float64)
        chi_iso_err = np.asarray(rc["chi_iso_err_emu_per_mol"], dtype=np.float64)
        sw_rates_arr = np.asarray(rc["swap_acceptance_rates"], dtype=np.float64)
        tau_e = np.asarray(rc["energy_tau_int_sweeps"], dtype=np.float64)
        collin_mean = np.asarray(rc["collinearity_parameter"], dtype=np.float64)
        uud_mean = (
            None
            if rc["triangular_uud_order"] is None
            else np.asarray(rc["triangular_uud_order"], dtype=np.float64)
        )
        sq_mean = (
            None
            if rc["static_structure_factor_sq"] is None
            else np.asarray(rc["static_structure_factor_sq"], dtype=np.float64)
        )
        return _finalize_mc_result(
            u_mean,
            u_err,
            cv_mol,
            cv_mol_err,
            cv_over_kb,
            m_par_mean,
            m_rms_mean,
            chi_ten,
            chi_iso,
            chi_iso_err,
            sw_rates_arr,
            tau_e,
            collin_mean,
            uud_mean,
            sq_mean,
        )

    rng = np.random.default_rng(int(seed))
    # Initialize R replicas uniformly on the sphere of radius S
    raw_g = rng.normal(size=(n_rep, n, 3))
    raw_g /= np.maximum(1.0e-15, np.linalg.norm(raw_g, axis=2, keepdims=True))
    spins = s_len * raw_g  # (R, N, 3)

    def _heatbath_step() -> None:
        for c_sites in lat.color_classes:
            if c_sites.size == 0:
                continue
            # Effective field f_c (R, |C|, 3) = h_eff[C] - sum_{slot} J[C, slot] S[nbr[C, slot]]
            s_nb = spins[:, lat.nbr_idx[c_sites], :]  # (R, |C|, deg, 3)
            f_c = lat.eff_field_meV[None, c_sites, :] - np.einsum(
                "cdab,rcdb->rca", lat.nbr_J_meV[c_sites], s_nb
            )
            f_mag = np.linalg.norm(f_c, axis=2)  # (R, |C|)
            alpha = (betas_mev[:, None] * s_len) * f_mag  # (R, |C|)

            # Overflow- and cancellation-safe exact spherical inverse CDF:
            # z' = 1 + log1p(-(1 - u1) * (-expm1(-2*alpha))) / alpha, reducing smoothly to 2*u1 - 1 as alpha -> 0!
            v_unif = np.maximum(1.0e-16, rng.random(size=(n_rep, c_sites.size)))
            u2 = rng.random(size=(n_rep, c_sites.size))
            w = -np.expm1(-2.0 * alpha)
            vw = np.minimum(1.0 - 1.0e-16, v_unif * w)
            z_cos = np.where(
                alpha > 1.0e-9,
                1.0 + np.log1p(-vw) / np.where(alpha > 1.0e-9, alpha, 1.0),
                1.0 - 2.0 * v_unif,
            )
            z_cos = np.clip(z_cos, -1.0, 1.0)
            sin_th = np.sqrt(np.maximum(0.0, 1.0 - z_cos * z_cos))
            phi = (2.0 * math.pi) * u2

            # Local orthonormal basis (e1, e2, e3 = f_c / |f_c|; fallback e3 = +z when |f_c| == 0)
            safe_mag = np.where(f_mag > 1.0e-14, f_mag, 1.0)
            e3 = np.where(
                (f_mag > 1.0e-14)[:, :, None],
                f_c / safe_mag[:, :, None],
                np.array([0.0, 0.0, 1.0], dtype=np.float64)[None, None, :],
            )
            # Pick reference vector perpendicular-friendly to e3
            use_y = (np.abs(e3[:, :, 0]) >= 0.8)[:, :, None]
            ref = np.where(
                use_y,
                np.array([0.0, 1.0, 0.0], dtype=np.float64)[None, None, :],
                np.array([1.0, 0.0, 0.0], dtype=np.float64)[None, None, :],
            )
            e1 = np.cross(e3, ref)
            e1 /= np.maximum(1.0e-15, np.linalg.norm(e1, axis=2, keepdims=True))
            e2 = np.cross(e3, e1)

            s_prop = s_len * (
                (sin_th * np.cos(phi))[:, :, None] * e1
                + (sin_th * np.sin(phi))[:, :, None] * e2
                + z_cos[:, :, None] * e3
            )

            if not lat.has_onsite_anisotropy:
                spins[:, c_sites, :] = s_prop
            else:
                k_c = lat.onsite_K_meV[c_sites]  # (|C|, 3, 3)
                s_old = spins[:, c_sites, :]
                de_quad = np.einsum("rca,cab,rcb->rc", s_prop, k_c, s_prop) - np.einsum(
                    "rca,cab,rcb->rc", s_old, k_c, s_old
                )
                acc = rng.random(size=(n_rep, c_sites.size)) < np.exp(
                    np.clip(-betas_mev[:, None] * de_quad, -700.0, 0.0)
                )
                spins[:, c_sites, :] = np.where(acc[:, :, None], s_prop, s_old)

    def _overrelaxation_step() -> None:
        for c_sites in lat.color_classes:
            if c_sites.size == 0:
                continue
            s_nb = spins[:, lat.nbr_idx[c_sites], :]
            f_c = lat.eff_field_meV[None, c_sites, :] - np.einsum(
                "cdab,rcdb->rca", lat.nbr_J_meV[c_sites], s_nb
            )
            f_norm_sq = np.sum(f_c * f_c, axis=2)  # (R, |C|)
            s_old = spins[:, c_sites, :]
            dot_sf = np.sum(s_old * f_c, axis=2)
            scale = np.where(f_norm_sq > 1.0e-26, 2.0 * dot_sf / np.where(f_norm_sq > 1.0e-26, f_norm_sq, 1.0), 0.0)
            s_ref = np.where((f_norm_sq > 1.0e-26)[:, :, None], scale[:, :, None] * f_c - s_old, s_old)
            if not lat.has_onsite_anisotropy:
                spins[:, c_sites, :] = s_ref
            else:
                k_c = lat.onsite_K_meV[c_sites]
                de_quad = np.einsum("rca,cab,rcb->rc", s_ref, k_c, s_ref) - np.einsum(
                    "rca,cab,rcb->rc", s_old, k_c, s_old
                )
                acc = rng.random(size=(n_rep, c_sites.size)) < np.exp(
                    np.clip(-betas_mev[:, None] * de_quad, -700.0, 0.0)
                )
                spins[:, c_sites, :] = np.where(acc[:, :, None], s_ref, s_old)

    swap_attempts = np.zeros(max(1, n_rep - 1), dtype=np.int64)
    swap_accepts = np.zeros(max(1, n_rep - 1), dtype=np.int64)

    def _parallel_tempering_swap(step_idx: int) -> np.ndarray:
        e_cur = lat.evaluate_energies_meV(spins)
        if n_rep < 2:
            return e_cur
        parity = step_idx & 1
        for r in range(parity, n_rep - 1, 2):
            swap_attempts[r] += 1
            # Exact log acceptance: (beta_r - beta_{r+1}) * (E_r - E_{r+1})
            log_a = (betas_mev[r] - betas_mev[r + 1]) * (e_cur[r] - e_cur[r + 1])
            if log_a >= 0.0 or float(rng.random()) < math.exp(max(-700.0, float(log_a))):
                swap_accepts[r] += 1
                tmp_s = spins[r].copy()
                spins[r] = spins[r + 1]
                spins[r + 1] = tmp_s
                e_cur[r], e_cur[r + 1] = e_cur[r + 1], e_cur[r]
        return e_cur

    e_samples = np.zeros((n_rep, n_ms), dtype=np.float64)
    m_par_samples = np.zeros((n_rep, n_ms), dtype=np.float64)
    m_sq_samples = np.zeros((n_rep, n_ms), dtype=np.float64)
    mag_vec_samples = np.zeros((n_rep, n_ms, 3), dtype=np.float64)  # M_alpha = sum_i (g S_i)_alpha [in mu_B]
    collin_samples = np.zeros((n_rep, n_ms), dtype=np.float64)
    is_tri_3sub = (lat.family == "triangular_2d") and (int(np.max(lat.sublattice_labels)) == 2) and (n % 3 == 0)
    uud_samples = np.zeros((n_rep, n_ms), dtype=np.float64) if is_tri_3sub else None

    if q_grid is not None:
        qs = np.asarray(q_grid, dtype=np.float64)
        if qs.ndim == 1:
            qs = qs[:, None]
        # exp(-i q . r_j) phase table of shape (n_q, N)
        q_phases = np.exp(-1j * (qs @ lat.site_positions.T))
        sq_acc = np.zeros((n_rep, qs.shape[0]), dtype=np.float64)
    else:
        qs = None
        q_phases = None
        sq_acc = None

    total_steps = n_th + n_ms
    with scoped_solver_run(action="run_classical_spin_mc", family=lat.family, solver="classical_pt_mc"):
        for step in range(total_steps):
            if (step & 7) == 0:
                stm_check_stopped()
            _heatbath_step()
            for _ in range(n_or):
                _overrelaxation_step()
            if ((step + 1) & 31) == 0:
                # Eliminate floating-point norm drift on S^2
                spins *= s_len / np.maximum(1.0e-15, np.linalg.norm(spins, axis=2, keepdims=True))

            if ((step + 1) % sw_int) == 0:
                e_vec = _parallel_tempering_swap(step // sw_int)
            else:
                e_vec = lat.evaluate_energies_meV(spins) if step >= n_th else np.zeros(n_rep)

            if step >= n_th:
                m_idx = step - n_th
                e_samples[:, m_idx] = e_vec / float(n)
                tot_s = np.sum(spins, axis=1)  # (R, 3)
                m_par_samples[:, m_idx] = (tot_s @ b_hat) / (float(n) * s_len)
                m_sq_samples[:, m_idx] = np.sum(tot_s * tot_s, axis=1) / ((float(n) * s_len) ** 2)
                # Physical magnetic moment vector M = sum_i g_i @ S_i [in mu_B]
                if lat.has_site_g_tensors:
                    mag_vec_samples[:, m_idx, :] = np.einsum("nab,rnb->ra", lat.g_tensors, spins)
                else:
                    mag_vec_samples[:, m_idx, :] = tot_s @ lat.g_tensor.T
                # Collinearity along field axis: 3 * <(S_i . b_hat)^2> / S^2 - 1 (0 for isotropic -> +2 for collinear)
                proj_b = np.einsum("rna,a->rn", spins, b_hat)
                collin_samples[:, m_idx] = (3.0 / (s_len * s_len)) * np.mean(proj_b * proj_b, axis=1) - 1.0

                if uud_samples is not None:
                    # 3-sublattice collinear uud order parameter:
                    # For sublattices c in {0, 1, 2} with mean z-projections (m_0, m_1, m_2),
                    # |m_0 exp(0) + m_1 exp(i 2pi/3) + m_2 exp(i 4pi/3)| normalized to 1 on ideal (+S, +S, -S)!
                    # On ideal (+S, +S, -S): |S + S*(-1/2 + i*sqrt(3)/2) - S*(-1/2 - i*sqrt(3)/2)|
                    #   = S * |1 - 1/2 + 1/2 + i*sqrt(3)|? Wait:
                    #   (+1)*1 + (+1)*(-1/2 + i*sqrt(3)/2) + (-1)*(-1/2 - i*sqrt(3)/2) = 1 + i*sqrt(3), modulus = 2!
                    #   Divide by (2 * S / 3 * 3) -> if m_c = mean_{i in sub c}(S_i . b_hat), |sum_c m_c omega^c| = 2*S on ideal uud!
                    m0 = np.mean(proj_b[:, lat.sublattice_labels == 0], axis=1)
                    m1 = np.mean(proj_b[:, lat.sublattice_labels == 1], axis=1)
                    m2 = np.mean(proj_b[:, lat.sublattice_labels == 2], axis=1)
                    re_k = m0 - 0.5 * (m1 + m2)
                    im_k = (0.5 * math.sqrt(3.0)) * (m1 - m2)
                    uud_samples[:, m_idx] = np.sqrt(re_k * re_k + im_k * im_k) / (2.0 * s_len)

                if sq_acc is not None and q_phases is not None:
                    # S(q) = (1/N) |sum_j S_j exp(-i q . r_j)|^2 = (1/N) sum_{a=x,y,z} |q_phases @ S_{r,:,a}|^2
                    # q_phases: (n_q, N), spins: (R, N, 3) -> s_q: (R, n_q, 3)
                    s_q = np.einsum("qn,rna->rqa", q_phases, spins)
                    sq_acc += np.real(np.sum(s_q * np.conj(s_q), axis=2)) / float(n)

            if ((step + 1) % 25) == 0 or (step + 1) == total_steps:
                sw_rates = (
                    (swap_accepts / np.maximum(1, swap_attempts)).tolist()
                    if n_rep >= 2
                    else []
                )
                done_m = max(0, step + 1 - n_th)
                run_e = (
                    np.mean(e_samples[:, :done_m], axis=1).tolist()
                    if done_m > 0
                    else (lat.evaluate_energies_meV(spins) / float(n)).tolist()
                )
                stm_publish_qmc_sweep(
                    temperatures=temps.tolist(),
                    completed_sweeps=step + 1,
                    thermalization_sweeps=n_th,
                    total_sweeps=total_steps,
                    swap_accept_rates=sw_rates,
                    log_zf=[0.0] * n_rep,
                    running_energy_per_spin=run_e,
                )

    # Aggregate observables & Jackknife uncertainties
    u_mean = np.zeros(n_rep, dtype=np.float64)
    u_err = np.zeros(n_rep, dtype=np.float64)
    cv_over_kb = np.zeros(n_rep, dtype=np.float64)
    cv_mol = np.zeros(n_rep, dtype=np.float64)
    cv_mol_err = np.zeros(n_rep, dtype=np.float64)
    chi_ten = np.zeros((n_rep, 3, 3), dtype=np.float64)
    chi_iso = np.zeros(n_rep, dtype=np.float64)
    chi_iso_err = np.zeros(n_rep, dtype=np.float64)
    tau_e = np.zeros(n_rep, dtype=np.float64)

    b_jk = max(2, min(int(n_jackknife_bins), n_ms // 2))
    trim_len = (n_ms // b_jk) * b_jk

    for r in range(n_rep):
        es = e_samples[r]
        u_mean[r], u_err[r] = _jackknife_mean_and_err(es, n_bins=b_jk)
        tau_e[r] = _integrated_autocorrelation_time(es)
        beta_r = float(betas_mev[r])

        # Specific heat C / k_B = beta^2 * N * Var(E / N) via Leave-One-Bin-Out Jackknife
        es_b = es[:trim_len].reshape(b_jk, -1)
        e1_bins = np.mean(es_b, axis=1)
        e2_bins = np.mean(es_b * es_b, axis=1)
        e1_all = float(np.mean(e1_bins))
        e2_all = float(np.mean(e2_bins))
        c_kb_full = (beta_r * beta_r) * float(n) * max(0.0, e2_all - e1_all * e1_all)
        e1_jk = (float(b_jk) * e1_all - e1_bins) / float(b_jk - 1)
        e2_jk = (float(b_jk) * e2_all - e2_bins) / float(b_jk - 1)
        c_kb_jk = (beta_r * beta_r) * float(n) * np.maximum(0.0, e2_jk - e1_jk * e1_jk)
        c_kb_err = math.sqrt(
            (float(b_jk - 1) / float(b_jk)) * float(np.sum((c_kb_jk - c_kb_full) ** 2))
        )
        cv_over_kb[r] = c_kb_full
        cv_mol[r] = R_GAS_J_PER_MOL_K * c_kb_full
        cv_mol_err[r] = R_GAS_J_PER_MOL_K * c_kb_err

        # Classical molar magnetic susceptibility tensor (in classical stat-mech all observables commute,
        # so Kubo linear response equals thermal covariance: chi_{ab}^{ion} = (beta / N) Cov(M_a, M_b))!
        mv = mag_vec_samples[r]  # (n_ms, 3) in [mu_B]
        mv_c = mv - np.mean(mv, axis=0, keepdims=True)
        cov_m = (mv_c.T @ mv_c) / float(n_ms)  # (3, 3)
        chi_r = CHI_ION_MEV_TO_EMU_PER_MOL * (beta_r / float(n)) * cov_m
        chi_ten[r] = 0.5 * (chi_r + chi_r.T)
        chi_iso[r] = float(np.trace(chi_ten[r]) / 3.0)

        mv_b = mv[:trim_len].reshape(b_jk, -1, 3)
        m1_b = np.mean(mv_b, axis=1)  # (B, 3)
        m2_b = np.mean(np.sum(mv_b * mv_b, axis=2), axis=1)  # (B,)
        m1_all = np.mean(m1_b, axis=0)
        m2_all = float(np.mean(m2_b))
        m1_jk = (float(b_jk) * m1_all[None, :] - m1_b) / float(b_jk - 1)
        m2_jk = (float(b_jk) * m2_all - m2_b) / float(b_jk - 1)
        tr_cov_full = max(0.0, m2_all - float(np.dot(m1_all, m1_all)))
        tr_cov_jk = np.maximum(0.0, m2_jk - np.sum(m1_jk * m1_jk, axis=1))
        iso_scale = CHI_ION_MEV_TO_EMU_PER_MOL * (beta_r / (3.0 * float(n)))
        chi_iso_jk = iso_scale * tr_cov_jk
        chi_iso_full = iso_scale * tr_cov_full
        chi_iso_err[r] = math.sqrt(
            (float(b_jk - 1) / float(b_jk)) * float(np.sum((chi_iso_jk - chi_iso_full) ** 2))
        )

    m_par_mean = np.mean(m_par_samples, axis=1)
    m_rms_mean = np.sqrt(np.maximum(0.0, np.mean(m_sq_samples, axis=1)))
    collin_mean = np.mean(collin_samples, axis=1)
    uud_mean = np.mean(uud_samples, axis=1) if uud_samples is not None else None
    sq_mean = (sq_acc / float(n_ms)) if sq_acc is not None else None
    sw_rates_arr = (
        (swap_accepts / np.maximum(1, swap_attempts)).astype(np.float64)
        if n_rep >= 2
        else np.zeros(0, dtype=np.float64)
    )
    return _finalize_mc_result(
        u_mean,
        u_err,
        cv_mol,
        cv_mol_err,
        cv_over_kb,
        m_par_mean,
        m_rms_mean,
        chi_ten,
        chi_iso,
        chi_iso_err,
        sw_rates_arr,
        tau_e,
        collin_mean,
        uud_mean,
        sq_mean,
    )


# ============================================================================
# 4. Quantum Zero-Point vs. Classical Thermal Order-by-Disorder Comparison
# ============================================================================


def compare_quantum_and_classical_plateaus(
    *,
    J_meV: float = 1.0,
    fields_h: Sequence[float] | None = None,
    classical_l: int = 6,
    classical_temperatures_K: Sequence[float] = (0.18, 2.0),
    n_therm: int = 300,
    n_sweeps: int = 500,
    seed: int = 42,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Head-to-head demonstration of **quantum zero-point plateau stabilization vs. classical `T = 0`
    degeneracy & finite-`T` thermal order-by-disorder** on the isotropic triangular Heisenberg
    antiferromagnet (`J_z == J_xy == J`):

      1. **Exact `T = 0` classical ground-state curve**: for isotropic triangular Heisenberg (`|S_i| = 1/2`,
         `h_sat = 9 J S = 4.5 J`), every 3-sublattice coplanar configuration satisfying
         `S_A + S_B + S_C = (h / (3 J)) z_hat` achieves the exact global minimum energy, yielding a
         **strictly linear `m / m_sat = h / (4.5 J)` curve with zero `T = 0` plateau width** and a
         continuous `Y / uud / V` degeneracy manifold!
      2. **Quantum `S = 1/2` (`bernu_12` tilted `C_6` torus)**: quantum zero-point fluctuations lift
         the continuous degeneracy at `T = 0`, opening a wide `m / m_sat = 1/3` (`uud`) plateau.
      3. **Classical finite-`T` PT-MC (`L x L` torus, `L` divisible by 3)**: around `h = 1.5 J`
         (`h / h_sat = 1/3`), soft thermal harmonic fluctuations entropically select the collinear
         `uud` state (`collinearity_parameter > 0` and `triangular_uud_order` peak at intermediate
         `T << J`, melting at higher `T`) [Kawamura & Miyashita (1985); Chubukov & Golosov (1991)].
    """
    from .plateaus import solve_magnetization_plateaus

    j_val = float(J_meV)
    h_sat = 4.5 * j_val  # = 9 * J * S at S = 1/2
    h_arr = (
        np.linspace(0.0, 1.1 * h_sat, 19, dtype=np.float64)
        if fields_h is None
        else np.asarray(fields_h, dtype=np.float64).reshape(-1)
    )

    # 1. Exact T = 0 quantum S = 1/2 curve on C_6-symmetric Bernu-12 torus
    sp_qm = SpinModelSpec(
        family="triangular_2d",
        cluster_preset="bernu_12",
        J=j_val,
        Jz=j_val,
        metadata={"energy_unit": "meV"},
    )
    qm_plat = solve_magnetization_plateaus(sp_qm, field_grid_h=h_arr)
    qm_uud = next((c for c in qm_plat.candidate_plateaus if c["m_fraction"] == "1/3"), None)

    # 2. Exact analytical T = 0 classical isotropic triangular magnetization m / m_sat = min(1, h / (4.5 J))
    m_classical_t0 = np.clip(h_arr / max(1.0e-15, h_sat), 0.0, 1.0)

    # 3. Finite-T classical PT-MC field scan on L x L (3-sublattice commensurate) torus
    l_cl = max(3, 3 * (int(classical_l) // 3))
    t_list = list(classical_temperatures_K)
    m_cl_ft = np.zeros((len(t_list), h_arr.size), dtype=np.float64)
    collin_ft = np.zeros((len(t_list), h_arr.size), dtype=np.float64)
    uud_ft = np.zeros((len(t_list), h_arr.size), dtype=np.float64)

    for hi, hv in enumerate(h_arr):
        sp_cl = SpinModelSpec(
            family="triangular_2d",
            l1=l_cl,
            l2=l_cl,
            boundary="torus",
            J=j_val,
            Jz=j_val,
            B_cubic=(0.0, 0.0, float(hv)),
            mu_b=1.0,
            metadata={"energy_unit": "meV"},
        )
        mc_h = run_classical_spin_mc(
            sp_cl,
            t_list,
            spin_length=0.5,
            n_therm=n_therm,
            n_sweeps=n_sweeps,
            n_overrelaxation=3,
            check_luttinger_tisza=False,
            seed=int(seed) + 19 * hi,
            use_cpp=bool(use_cpp),
        )
        m_cl_ft[:, hi] = mc_h.magnetization_m_over_msat
        collin_ft[:, hi] = mc_h.collinearity_parameter
        if mc_h.triangular_uud_order is not None:
            uud_ft[:, hi] = mc_h.triangular_uud_order

    return {
        "J_meV": j_val,
        "saturation_field_h": h_sat,
        "fields_h": h_arr.tolist(),
        "classical_t0_m_over_msat_exact": m_classical_t0.tolist(),
        "classical_t0_plateau_width_h": 0.0,
        "quantum_bernu12_t0_m_over_msat": qm_plat.magnetization_zero_t.tolist(),
        "quantum_bernu12_one_third_plateau": qm_uud,
        "classical_cluster_l": l_cl,
        "classical_temperatures_K": [float(t) for t in t_list],
        "classical_finite_t_m_over_msat": m_cl_ft.tolist(),
        "classical_collinearity_parameter": collin_ft.tolist(),
        "classical_uud_order_parameter": uud_ft.tolist(),
    }
