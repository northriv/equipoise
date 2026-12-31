# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Frustrated 2D Magnetization Plateaus, Exact `U(1)_{S^z}` Convex-Hull `M(H, T)`,
Oshikawa-Yamanaka-Affleck (OYA) Commensurability Audits, and Superlattice NMR Splitting
(`equipoise.plateaus`)
========================================================================================

Implements three canonical frustrated 2D Spin-1/2 lattice families and their exact /
variational magnetization-plateau diagnostics:

1. **Three Frustrated 2D Spin-1/2 Lattice Families (`FrustratedSpin2DModel`)**:
   - `triangular_2d` (aliases `triangular`, `triangular_heisenberg`, `triangular_xxz`):
     1-site Bravais mesh `l1 x l2` (`torus`, `cylinder`, `open`) plus `C_6`-symmetric
     3-sublattice `K = (4 pi / 3, 0)`-commensurate tilted Bernu tori (`cluster_preset="bernu_12"`
     [`N = 12`] and `"bernu_21"` [`N = 21`]), capturing the quantum order-by-disorder
     `m / m_sat = 1/3` (`uud`) plateau.
   - `kagome_2d` (aliases `kagome`, `kagome_heisenberg`, `kagome_xxz`):
     Corner-sharing triangles (`3` sites and `1` hexagon per unit cell, `N = 3 * l1 * l2`),
     capturing `m / m_sat = 1/3, 5/9, 7/9` plateaus and the **exact Schulenburg-Richter-Honecker
     localized-magnon hexagon crystal** at `m / m_sat = 7/9` with macroscopic saturation jump
     `Delta(m / m_sat) = 2/9` at `h_sat = (2 * Delta_xxz + 1) J` (`= 3 J` at `Delta_xxz = 1`).
   - `shastry_sutherland_2d` (aliases `shastry_sutherland`, `ss_2d`, `orthogonal_dimer`, `srcu2bo32`):
     Standard `SrCu_2(BO_3)_2` literature convention [Shastry & Sutherland (1981); Miyahara & Ueda (1999)]:
     orthogonal checkerboard diagonal dimers with **intradimer coupling `J` (`Jz`, alias `J_dimer`)**
     (`2` dimers = `4` spins per `2 x 2` cell, `N = 4 * l1 * l2`) coupled by square-lattice **interdimer
     coupling `J_prime` (`Jz_prime`, alias `J_inter`)** (`SrCu_2(BO_3)_2` has `J' / J ~ 0.63`),
     ordered dimer-by-dimer `(2d, 2d+1)` so the **exact dimer-singlet product ground state**
     (`E_0 = -(3/8) J N`, `sigma_H^2 == 0` for `J' / J < (J' / J)_c ~ 0.675`) is disentangled to
     bond dimension `chi = 1` by 2-qubit Clifford gates in `CAMPS`.

2. **Matrix-Free Bipartite `U(1)_{S^z}` Kronecker Lanczos & Legendre Convex Hull**:
   - Splits `N <= 36` spins into `(N_A, N_B)` sub-blocks grouped by down-spin count `k_A + k_B = N_dn`
     (never allocating `2^N` statevectors or hash tables; sub-basis tables stay `<= 2^18`), handling
     both real XXZ couplings and `U(1)_{S^z}`-preserving out-of-plane Dzyaloshinskii-Moriya `D_z`.
   - Evaluates `E_0(S^z)` once per magnetization sector (`dim_sector <= 750,000`) and constructs the
     exact zero-temperature `M(H)` staircase, critical fields `(h_c1, h_c2)`, plateau widths `Delta h`,
     and **1st-order metamagnetic / localized-magnon jumps** (`Delta S^z > 1`) via the strict lower
     convex hull (Maxwell construction), alongside finite-temperature `M(H, T)` and `dM/dH(H, T)`.
   - Deterministically refuses `[H_0, S_tot^z] != 0` (`Bx, By, Dx, Dy != 0`) for the `U(1)` hull solver
     via `SectorConservationError(SolverRefusalError)` and provides direct field-grid Lanczos / DMRG
     fallback (`method="field_scan_ed"` / `"field_scan_mps"`).

3. **OYA & Cluster-Tiling Commensurability Guardrail + Site-Resolved NMR Line Splitting**:
   - Audits `V_mag * (S - <S^z>) in Z` [Oshikawa, Yamanaka, Affleck, PRL 78, 1984 (1997)] and checks
     whether the finite cluster geometry accommodates the required spontaneous symmetry-breaking
     supercell (`sqrt(3) x sqrt(3)` `K`-point on triangular/kagome, supercells on Shastry-Sutherland).
   - Converts plateau local spin profiles `{<S_i^z>}` (from cylinder pinning or controlled infinitesimal
     sublattice symmetry-breaking `pinning_field`) into on-site or transferred-ligand internal hyperfine
     field distributions `B_int [T]` and forwards them directly to `equipoise.resonance.NMRProbe`
     (`2:1` bimodal `uud` splitting on triangular `1/3`, Cu / `11B` superlattice splitting on SS).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .camps import PauliSumTable
from .jkgamma import deduplicate_pauli_terms
from .resonance import NMRProbe
from .stm import scoped_solver_run, stm_check_stopped
from .units import (
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    SpecificationNotes,
    coupling_unit,
    energy_to_mev,
    noted_g_tensors,
    single_g_tensor,
)

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]

    HAS_PLATEAU_CPP = hasattr(_cpp, "u1_sz_sector_lanczos")
except Exception:  # pragma: no cover
    _cpp = None
    HAS_PLATEAU_CPP = False


MAX_PLATEAU_SECTOR_ED_DIM_PYTHON = 750_000
MAX_PLATEAU_SECTOR_ED_DIM_CPP = 35_000_000
MAX_PLATEAU_SECTOR_ED_DIM = MAX_PLATEAU_SECTOR_ED_DIM_PYTHON

KAGOME_36_PRESETS = ("kagome_36", "tilted_36", "leung_36", "pw_36")


def _can_use_plateau_cpp() -> bool:
    return bool(HAS_PLATEAU_CPP and os.environ.get("EQUIPOISE_PURE_PYTHON") != "1")


def _resolve_max_sector_dim(max_sector_dim: int | None, *, use_cpp: bool = True) -> int:
    if max_sector_dim is not None:
        return int(max_sector_dim)
    if use_cpp and _can_use_plateau_cpp():
        return MAX_PLATEAU_SECTOR_ED_DIM_CPP
    return MAX_PLATEAU_SECTOR_ED_DIM_PYTHON


# ============================================================================
# 1. Frustrated 2D Lattice Geometry & Hamiltonian Builder
# ============================================================================


@dataclass(frozen=True)
class SpinBond2D:
    """Undirected exchange bond between sites `u < v` (oriented `u -> v` for DM vector `Dm`)."""

    u: int
    v: int
    j_xy: float
    j_z: float
    dm_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    kind: str = "nn"  # "nn", "dimer", "interdimer", "nnn"


def moment_g_tensor(g_tensor: np.ndarray, given: bool) -> np.ndarray:
    """The g tensor of magnetic moments: `g_tensor` if it is given (the unit matrix as well), else 2 as for a free electron spin."""
    if given or float(np.max(np.abs(g_tensor - np.eye(3)))) > 1.0e-15:
        return np.array(g_tensor, dtype=np.float64)
    return 2.0 * np.eye(3, dtype=np.float64)


class FrustratedSpin2DModel(SpecificationNotes):
    r"""
    Frustrated 2D Spin-1/2 lattice model covering `triangular_2d`, `kagome_2d`, and
    `shastry_sutherland_2d` with `S^\alpha = \sigma^\alpha / 2`:

        H = \sum_{(u,v)} [ J_{uv}^{xy} (S_u^x S_v^x + S_u^y S_v^y)
                           + J_{uv}^z S_u^z S_v^z
                           + D_{uv} \cdot (S_u \times S_v) ]
            - \sum_i h_{\mathrm{eff}} \cdot S_i
            - \sum_i h_{\mathrm{pin}, i} S_i^z
    """

    def __init__(
        self,
        family: str = "triangular_2d",
        *,
        l1: int = 3,
        l2: int = 3,
        bc_x: str = "periodic",
        bc_y: str = "periodic",
        cluster_preset: str | None = None,
        J: float = 1.0,
        Jz: float | None = None,
        J_prime: float | None = None,
        Jz_prime: float | None = None,
        J_dimer: float | None = None,
        Jz_dimer: float | None = None,
        J_inter: float | None = None,
        Jz_inter: float | None = None,
        Dm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        B_field: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        g_tensor: np.ndarray | None = None,
        mu_b: float = 1.0,
        vacancy_sites: Sequence[int] = (),
        pinning_field: float = 0.0,
        pinning_sublattice: int = 0,
    ) -> None:
        fam = str(family).strip().lower()
        if fam not in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d"):
            raise ValueError(
                f"Unsupported FrustratedSpin2DModel family {family!r}; expected "
                "'triangular_2d', 'kagome_2d', or 'shastry_sutherland_2d'."
            )
        self.family = fam
        self.l1 = int(l1)
        self.l2 = int(l2)
        if self.l1 < 1 or self.l2 < 1:
            raise ValueError(f"l1 and l2 must be >= 1 (got l1={self.l1}, l2={self.l2})")
        self.bc_x = "periodic" if str(bc_x).strip().lower() in ("periodic", "torus", "pbc", "ring") else "open"
        self.bc_y = "periodic" if str(bc_y).strip().lower() in ("periodic", "torus", "pbc", "ring") else "open"
        self.cluster_preset = None if cluster_preset is None else str(cluster_preset).strip().lower()

        if self.family == "shastry_sutherland_2d":
            # Literature SrCu2(BO3)2 convention: J (J_dimer) = intradimer diagonal coupling,
            # J_prime (J_inter) = interdimer square-lattice coupling (J'/J ~ 0.63 < 0.675 in SrCu2(BO3)2).
            self.J = float(J if J_dimer is None else J_dimer)
            jz_d_raw = Jz_dimer if Jz_dimer is not None else Jz
            self.Jz = float(self.J if jz_d_raw is None else jz_d_raw)
            jp_raw = J_inter if J_inter is not None else J_prime
            self.J_prime = float(0.5 if jp_raw is None else jp_raw)
            jzp_raw = Jz_inter if Jz_inter is not None else Jz_prime
            self.Jz_prime = float(self.J_prime if jzp_raw is None else jzp_raw)
        else:
            self.J = float(J)
            self.Jz = float(self.J if Jz is None else Jz)
            self.J_prime = float(0.0 if J_prime is None else J_prime)
            self.Jz_prime = float(self.J_prime if Jz_prime is None else Jz_prime)

        self.Dm = (float(Dm[0]), float(Dm[1]), float(Dm[2]))
        self.B_field = (float(B_field[0]), float(B_field[1]), float(B_field[2]))
        self.g_tensor = (
            np.eye(3, dtype=np.float64)
            if g_tensor is None
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        )
        self.g_tensor_given = g_tensor is not None
        self.mu_b = float(mu_b)
        self.eff_field = self.mu_b * (np.asarray(self.B_field, dtype=np.float64) @ self.g_tensor)
        self.pinning_field = float(pinning_field)
        self.pinning_sublattice = int(pinning_sublattice)

        (
            self.n_sites,
            self.site_positions,
            self.sublattice_labels,
            self.three_color_labels,
            self.bonds,
            self.dimer_pairs,
            self.hexagon_loops,
            self.hexagon_loop_colors,
            self.has_periodic_wrap_multiedges,
            self.geometry_tag,
        ) = self._build_geometry()

        self.vacancy_sites = tuple(sorted({int(v) for v in vacancy_sites}))
        for v in self.vacancy_sites:
            if v < 0 or v >= self.n_sites:
                raise ValueError(f"vacancy site {v} out of range [0, {self.n_sites})")
        if self.vacancy_sites:
            vac_set = set(self.vacancy_sites)
            self.bonds = tuple(b for b in self.bonds if (b.u not in vac_set and b.v not in vac_set))

        self.P = self.n_sites
        self.local_hz = np.zeros(self.n_sites, dtype=np.float64)
        self.local_hxy = np.zeros((self.n_sites, 2), dtype=np.float64)  # breaks the conservation of S_tot^z
        self.plaquettes: Tuple[List[Tuple[int, str]], ...] = ()

    @classmethod
    def from_bonds(
        cls,
        n_sites: int,
        bonds: Sequence[SpinBond2D | Tuple[int, int, float, float] | Tuple[int, int, float, float, Sequence[float]]],
        *,
        site_positions: np.ndarray | Sequence[Sequence[float]] | None = None,
        sublattice_labels: Sequence[int] | np.ndarray | None = None,
        three_color_labels: Sequence[int] | np.ndarray | None = None,
        B_field: Tuple[float, float, float] | Sequence[float] = (0.0, 0.0, 0.0),
        g_tensor: np.ndarray | None = None,
        mu_b: float = 1.0,
        local_hz: Sequence[float] | np.ndarray | None = None,
        vacancy_sites: Sequence[int] = (),
        pinning_field: float = 0.0,
        pinning_sublattice: int = 0,
        dimer_pairs: Sequence[Tuple[int, int]] = (),
        has_periodic_wrap_multiedges: bool = False,
        geometry_tag: str = "custom_spin_graph",
    ) -> "FrustratedSpin2DModel":
        """
        Constructs a `FrustratedSpin2DModel` directly from an arbitrary weighted `XXZ + Dz` bond graph
        (zero lattice hard-coding), routing straight into C++20 `u1_sz_sector_lanczos` (`N <= 36`),
        `solve_magnetization_plateaus`, and `simulate_plateau_nmr_spectrum`.
        """
        n = int(n_sites)
        if n < 2:
            raise ValueError(f"n_sites must be >= 2, got {n}")
        obj = cls.__new__(cls)
        obj.family = "custom_spin_lattice"
        obj.l1 = n
        obj.l2 = 1
        obj.bc_x = "open"
        obj.bc_y = "open"
        obj.cluster_preset = str(geometry_tag)
        obj.B_field = (float(B_field[0]), float(B_field[1]), float(B_field[2]))
        obj.g_tensor = (
            np.eye(3, dtype=np.float64)
            if g_tensor is None
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3).copy()
        )
        obj.g_tensor_given = g_tensor is not None
        obj.mu_b = float(mu_b)
        obj.eff_field = obj.mu_b * (np.asarray(obj.B_field, dtype=np.float64) @ obj.g_tensor)
        obj.pinning_field = float(pinning_field)
        obj.pinning_sublattice = int(pinning_sublattice)
        obj.n_sites = n
        obj.P = n
        obj.plaquettes = ()

        if site_positions is None:
            pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        else:
            pos_raw = np.asarray(site_positions, dtype=np.float64)
            if pos_raw.ndim == 1:
                pos = np.column_stack([pos_raw.reshape(n), np.zeros(n, dtype=np.float64)])
            elif pos_raw.shape[1] >= 2:
                pos = pos_raw[:, :2].copy()
            else:
                pos = np.column_stack([pos_raw[:, 0], np.zeros(n, dtype=np.float64)])
        obj.site_positions = pos
        obj.sublattice_labels = (
            np.zeros(n, dtype=np.int64)
            if sublattice_labels is None
            else np.asarray(sublattice_labels, dtype=np.int64).reshape(n).copy()
        )
        obj.three_color_labels = (
            obj.sublattice_labels.copy()
            if three_color_labels is None
            else np.asarray(three_color_labels, dtype=np.int64).reshape(n).copy()
        )
        obj.local_hz = (
            np.zeros(n, dtype=np.float64)
            if local_hz is None
            else np.asarray(local_hz, dtype=np.float64).reshape(n).copy()
        )
        obj.local_hxy = np.zeros((n, 2), dtype=np.float64)

        vac_tup = tuple(sorted({int(v) for v in vacancy_sites}))
        vac_set = set(vac_tup)
        for v in vac_tup:
            if not (0 <= v < n):
                raise ValueError(f"vacancy site {v} out of range [0, {n})")
        obj.vacancy_sites = vac_tup

        merged: Dict[Tuple[int, int], Tuple[float, float, Tuple[float, float, float], str]] = {}
        multiedge = bool(has_periodic_wrap_multiedges)
        for raw_b in bonds:
            if isinstance(raw_b, SpinBond2D):
                u0, v0, jxy, jz, dmv, kd = raw_b.u, raw_b.v, raw_b.j_xy, raw_b.j_z, raw_b.dm_vec, raw_b.kind
            elif len(raw_b) == 4:
                u0, v0, jxy, jz = int(raw_b[0]), int(raw_b[1]), float(raw_b[2]), float(raw_b[3])
                dmv, kd = (0.0, 0.0, 0.0), "nn"
            else:
                u0, v0, jxy, jz = int(raw_b[0]), int(raw_b[1]), float(raw_b[2]), float(raw_b[3])
                d_s = raw_b[4]
                dmv, kd = (float(d_s[0]), float(d_s[1]), float(d_s[2])), "nn"
            if u0 == v0 or u0 in vac_set or v0 in vac_set:
                continue
            if u0 < v0:
                key, dm_o = (u0, v0), dmv
            else:
                key, dm_o = (v0, u0), (-dmv[0], -dmv[1], -dmv[2])
            if key in merged:
                multiedge = True
                ox, oz, od, ok = merged[key]
                merged[key] = (ox + jxy, oz + jz, (od[0] + dm_o[0], od[1] + dm_o[1], od[2] + dm_o[2]), ok)
            else:
                merged[key] = (jxy, jz, dm_o, kd)

        obj.bonds = tuple(
            SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kd)
            for (u, v), (jx, jz, dmv, kd) in sorted(merged.items())
            if (abs(jx) > 1.0e-15 or abs(jz) > 1.0e-15 or any(abs(d) > 1.0e-15 for d in dmv))
        )
        obj.J = float(obj.bonds[0].j_xy) if obj.bonds else 1.0
        obj.Jz = float(obj.bonds[0].j_z) if obj.bonds else 1.0
        obj.J_prime = 0.0
        obj.Jz_prime = 0.0
        obj.Dm = obj.bonds[0].dm_vec if obj.bonds else (0.0, 0.0, 0.0)
        obj.dimer_pairs = tuple((int(a), int(b)) for a, b in dimer_pairs)
        obj.hexagon_loops = ()
        obj.hexagon_loop_colors = ()
        obj.has_periodic_wrap_multiedges = multiedge
        obj.geometry_tag = str(geometry_tag)
        return obj

    @property
    def crystallographic_sites_per_cell(self) -> int:
        if self.family == "triangular_2d":
            return 1
        if self.family == "kagome_2d":
            return 3
        if self.family == "custom_spin_lattice":
            return max(1, int(len(set(int(x) for x in self.sublattice_labels))))
        return 4

    @property
    def u1_sz_conserved_zero_field(self) -> bool:
        """Checks whether the Hamiltonian without the uniform field (exchange, DM, site fields) conserves `S_tot^z`."""
        return (
            not np.any(np.abs(self.local_hxy) > 1.0e-13)
            and abs(self.Dm[0]) <= 1.0e-14
            and abs(self.Dm[1]) <= 1.0e-14
            and all(abs(b.dm_vec[0]) <= 1.0e-14 and abs(b.dm_vec[1]) <= 1.0e-14 for b in self.bonds)
        )

    @property
    def u1_sz_conserved(self) -> bool:
        """Checks whether the full Hamiltonian (including `B_field` and `g_tensor`) conserves `S_tot^z`."""
        return (
            self.u1_sz_conserved_zero_field
            and abs(float(self.eff_field[0])) <= 1.0e-14
            and abs(float(self.eff_field[1])) <= 1.0e-14
        )

    def moment_g_tensor(self) -> np.ndarray:
        """
        The g tensor of magnetizations and susceptibilities: the one that the specification of this model names for the moments,
        else the given one, else 2 as for a free electron spin.
        """
        noted = noted_g_tensors(self.spec_metadata)
        return moment_g_tensor(self.g_tensor, self.g_tensor_given) if noted is None else single_g_tensor(noted)

    def to_spec(self) -> Any:
        """This model as a `SpinModelSpec`, with its site-dependent fields and its labels."""
        from .lab import SpinModelSpec
        from .lattice_graph import CrystalSpinGraph

        site_fields = np.column_stack([self.local_hxy, self.local_hz])
        g_given = self.g_tensor.tolist() if self.g_tensor_given else None
        if self.family not in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d"):
            graph = CrystalSpinGraph(
                self.n_sites,
                [{"u": b.u, "v": b.v, "J_xy": b.j_xy, "Jz": b.j_z, "Dm": b.dm_vec, "kind": b.kind} for b in self.bonds],
                site_positions=self.site_positions,
                sublattice_labels=self.sublattice_labels,
                three_color_labels=self.three_color_labels,
                B_field=self.B_field,
                g_tensor=g_given,
                mu_b=self.mu_b,
                local_fields=site_fields,
                vacancy_sites=self.vacancy_sites,
                pinning_field=self.pinning_field,
                pinning_sublattice=self.pinning_sublattice,
                has_periodic_wrap_multiedges=self.has_periodic_wrap_multiedges,
                label=self.geometry_tag,
            )
            graph.spec_metadata = self.spec_metadata
            return graph.to_spec()
        meta: Dict[str, Any] = dict(self.spec_metadata)
        if g_given is not None:
            meta["g_tensor_override"] = g_given
        if np.any(site_fields):
            meta["local_fields"] = site_fields.tolist()
        tilted = self.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21") + KAGOME_36_PRESETS
        return SpinModelSpec(
            family=self.family,
            bc_x=self.bc_x,
            bc_y=self.bc_y,
            cluster_preset=self.cluster_preset,
            J=self.J,
            Jz=self.Jz,
            J_prime=self.J_prime,
            Jz_prime=self.Jz_prime,
            Dm=self.Dm,
            B_cubic=self.B_field,
            mu_b=self.mu_b,
            vacancy_sites=self.vacancy_sites,
            pinning_field=self.pinning_field,
            pinning_sublattice=self.pinning_sublattice,
            metadata=self._with_moments(meta),
            **({} if tilted else {"l1": self.l1, "l2": self.l2}),
        )

    @property
    def has_short_periodic_wrap(self) -> bool:
        """
        True when periodic wrap length is `< 3` Bravais cells on triangular/kagome (or produces
        multi-edges). On `3x2` Kagome (`l2 = 2`), 6-site hexagons wrap around the short periodic
        axis and touch themselves, shifting the localized-magnon crystal from `7/9` to `2/3`.
        """
        if self.has_periodic_wrap_multiedges:
            return True
        if self.family in ("triangular_2d", "kagome_2d") and self.cluster_preset is None:
            if (self.bc_x == "periodic" and self.l1 < 3) or (self.bc_y == "periodic" and self.l2 < 3):
                return True
        return False

    def is_k_point_three_sublattice_commensurate(self) -> bool:
        """
        Checks whether periodic boundary wraps preserve the 3-sublattice `sqrt(3) x sqrt(3)`
        wavevector `K = (4 pi / 3, 0)` (`c(r_1, r_2) = (r_1 - r_2) mod 3`).
        """
        if self.family == "shastry_sutherland_2d":
            return False
        if self.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21") + KAGOME_36_PRESETS:
            return True
        ok_x = (self.bc_x != "periodic") or (self.l1 % 3 == 0)
        ok_y = (self.bc_y != "periodic") or (self.l2 % 3 == 0)
        n_act = self.n_sites - len(self.vacancy_sites)
        return bool(ok_x and ok_y and (n_act % 3 == 0))

    # ------------------------------------------------------------------
    # Lattice Construction
    # ------------------------------------------------------------------
    def _build_geometry(
        self,
    ) -> Tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Tuple[SpinBond2D, ...],
        Tuple[Tuple[int, int], ...],
        Tuple[Tuple[int, ...], ...],
        Tuple[int, ...],
        bool,
        str,
    ]:
        a1 = np.array([1.0, 0.0], dtype=np.float64)
        a2 = np.array([0.5, 0.5 * math.sqrt(3.0)], dtype=np.float64)

        if self.family == "triangular_2d":
            if self.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21"):
                if self.cluster_preset in ("bernu_12", "tilted_12"):
                    # T_1 = 2 a_1 + 2 a_2, T_2 = -2 a_1 + 4 a_2 => det = 12, C_6 symmetric, Delta(r1-r2) = 0 mod 3
                    t_mat = np.array([[2, -2], [2, 4]], dtype=np.int64)
                    tag = "triangular_bernu_12_tilted_torus"
                else:
                    # T_1 = 4 a_1 + 1 a_2, T_2 = -1 a_1 + 5 a_2 => det = 21, C_6 symmetric, Delta(r1-r2) = 0 mod 3
                    t_mat = np.array([[4, -1], [1, 5]], dtype=np.int64)
                    tag = "triangular_bernu_21_tilted_torus"
                n_det = int(round(float(np.linalg.det(t_mat))))
                adj_mat = np.array([[t_mat[1, 1], -t_mat[0, 1]], [-t_mat[1, 0], t_mat[0, 0]]], dtype=np.int64)

                def key_fn(r1: int, r2: int) -> Tuple[int, int]:
                    u0 = int((adj_mat[0, 0] * r1 + adj_mat[0, 1] * r2) % n_det)
                    u1 = int((adj_mat[1, 0] * r1 + adj_mat[1, 1] * r2) % n_det)
                    return (u0, u1)

                center = 0.5 * ((t_mat[0, 0] + t_mat[0, 1]) * a1 + (t_mat[1, 0] + t_mat[1, 1]) * a2)
                best_rep: Dict[Tuple[int, int], Tuple[float, int, int]] = {}
                for r1 in range(-8, 12):
                    for r2 in range(-8, 12):
                        k = key_fn(r1, r2)
                        pos_c = r1 * a1 + r2 * a2
                        dist2 = float(np.sum((pos_c - center) ** 2))
                        if k not in best_rep or dist2 < best_rep[k][0] - 1.0e-12:
                            best_rep[k] = (dist2, r1, r2)
                assert len(best_rep) == n_det
                sorted_keys = sorted(best_rep.keys(), key=lambda kk: (best_rep[kk][2], best_rep[kk][1]))
                key_to_idx = {kk: idx for idx, kk in enumerate(sorted_keys)}
                pos = np.zeros((n_det, 2), dtype=np.float64)
                sub_lbl = np.zeros(n_det, dtype=np.int64)
                col_lbl = np.zeros(n_det, dtype=np.int64)
                for idx, kk in enumerate(sorted_keys):
                    _, r1, r2 = best_rep[kk]
                    pos[idx] = r1 * a1 + r2 * a2
                    c3 = (r1 - r2) % 3
                    sub_lbl[idx] = c3
                    col_lbl[idx] = c3

                bond_acc: Dict[Tuple[int, int], Tuple[float, float, Tuple[float, float, float], str]] = {}
                multiedge = False
                for idx, kk in enumerate(sorted_keys):
                    _, r1, r2 = best_rep[kk]
                    for dr1, dr2 in ((1, 0), (-1, 1), (0, -1)):
                        jdx = key_to_idx[key_fn(r1 + dr1, r2 + dr2)]
                        if jdx == idx:
                            continue
                        dm_s = 1.0 if idx < jdx else -1.0
                        dm_v = (dm_s * self.Dm[0], dm_s * self.Dm[1], dm_s * self.Dm[2])
                        pair = (min(idx, jdx), max(idx, jdx))
                        if pair in bond_acc:
                            multiedge = True
                            ojx, ojz, odm, okind = bond_acc[pair]
                            bond_acc[pair] = (
                                ojx + self.J,
                                ojz + self.Jz,
                                (odm[0] + dm_v[0], odm[1] + dm_v[1], odm[2] + dm_v[2]),
                                okind,
                            )
                        else:
                            bond_acc[pair] = (self.J, self.Jz, dm_v, "nn")
                    if abs(self.J_prime) > 1.0e-15 or abs(self.Jz_prime) > 1.0e-15:
                        for dr1, dr2 in ((1, 1), (2, -1), (-1, 2)):
                            jdx = key_to_idx[key_fn(r1 + dr1, r2 + dr2)]
                            if jdx == idx:
                                continue
                            pair = (min(idx, jdx), max(idx, jdx))
                            ojx, ojz, odm, okind = bond_acc.get(pair, (0.0, 0.0, (0.0, 0.0, 0.0), "nnn"))
                            bond_acc[pair] = (ojx + self.J_prime, ojz + self.Jz_prime, odm, okind)

                bonds_l = [
                    SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kind)
                    for (u, v), (jx, jz, dmv, kind) in sorted(bond_acc.items())
                ]
                return n_det, pos, sub_lbl, col_lbl, tuple(bonds_l), (), (), (), multiedge, tag

            if self.cluster_preset is not None:
                raise ValueError(
                    f"Unknown triangular_2d cluster_preset {self.cluster_preset!r}; "
                    "supported: None, 'bernu_12', 'bernu_21'."
                )

            # Standard l1 x l2 Bravais mesh (snake ordering along r2 within each column r1 for MPS locality)
            n = self.l1 * self.l2
            pos = np.zeros((n, 2), dtype=np.float64)
            col_lbl = np.zeros(n, dtype=np.int64)
            grid_to_idx: Dict[Tuple[int, int], int] = {}
            idx = 0
            for r1 in range(self.l1):
                r2_iter = range(self.l2) if (r1 % 2 == 0) else range(self.l2 - 1, -1, -1)
                for r2 in r2_iter:
                    grid_to_idx[(r1, r2)] = idx
                    pos[idx] = r1 * a1 + r2 * a2
                    col_lbl[idx] = (r1 - r2) % 3
                    idx += 1

            bond_acc: Dict[Tuple[int, int], Tuple[float, float, Tuple[float, float, float], str]] = {}
            multiedge = False
            for r1 in range(self.l1):
                for r2 in range(self.l2):
                    u0 = grid_to_idx[(r1, r2)]
                    for dr1, dr2 in ((1, 0), (-1, 1), (0, -1)):
                        nr1, nr2 = r1 + dr1, r2 + dr2
                        if nr1 < 0 or nr1 >= self.l1:
                            if self.bc_x != "periodic" or self.l1 < 2:
                                continue
                            nr1 %= self.l1
                        if nr2 < 0 or nr2 >= self.l2:
                            if self.bc_y != "periodic" or self.l2 < 2:
                                continue
                            nr2 %= self.l2
                        v0 = grid_to_idx[(nr1, nr2)]
                        if u0 == v0:
                            continue
                        dm_s = 1.0 if u0 < v0 else -1.0
                        dm_v = (dm_s * self.Dm[0], dm_s * self.Dm[1], dm_s * self.Dm[2])
                        pair = (min(u0, v0), max(u0, v0))
                        if pair in bond_acc:
                            multiedge = True
                            ojx, ojz, odm, okind = bond_acc[pair]
                            bond_acc[pair] = (
                                ojx + self.J,
                                ojz + self.Jz,
                                (odm[0] + dm_v[0], odm[1] + dm_v[1], odm[2] + dm_v[2]),
                                okind,
                            )
                        else:
                            bond_acc[pair] = (self.J, self.Jz, dm_v, "nn")
                    if abs(self.J_prime) > 1.0e-15 or abs(self.Jz_prime) > 1.0e-15:
                        for dr1, dr2 in ((1, 1), (-2, 1), (1, -2)):
                            nr1, nr2 = r1 + dr1, r2 + dr2
                            if nr1 < 0 or nr1 >= self.l1:
                                if self.bc_x != "periodic" or self.l1 < 2:
                                    continue
                                nr1 %= self.l1
                            if nr2 < 0 or nr2 >= self.l2:
                                if self.bc_y != "periodic" or self.l2 < 2:
                                    continue
                                nr2 %= self.l2
                            v0 = grid_to_idx[(nr1, nr2)]
                            if u0 == v0:
                                continue
                            pair = (min(u0, v0), max(u0, v0))
                            ojx, ojz, odm, okind = bond_acc.get(pair, (0.0, 0.0, (0.0, 0.0, 0.0), "nnn"))
                            bond_acc[pair] = (ojx + self.J_prime, ojz + self.Jz_prime, odm, okind)
            bonds_l = [
                SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kind)
                for (u, v), (jx, jz, dmv, kind) in sorted(bond_acc.items())
            ]
            return n, pos, col_lbl.copy(), col_lbl, tuple(bonds_l), (), (), (), multiedge, f"triangular_{self.l1}x{self.l2}"

        if self.family == "kagome_2d":
            if abs(self.J_prime) > 1.0e-15 or abs(self.Jz_prime) > 1.0e-15:
                raise ValueError(
                    f"kagome_2d does not support next-nearest-neighbor J_prime/Jz_prime "
                    f"(got J_prime={self.J_prime}, Jz_prime={self.Jz_prime}); use CrystalSpinGraph for custom NNN kagome bonds."
                )
            taus = (
                np.array([0.0, 0.0], dtype=np.float64),
                0.5 * a1,
                0.5 * a2,
            )
            if self.cluster_preset in KAGOME_36_PRESETS:
                # D_6-symmetric 12-cell tilted Kagome torus (T_1 = 2 a_1 + 2 a_2, T_2 = -2 a_1 + 4 a_2,
                # det = 12 cells x 3 sublattices = 36 spins, 72 NN bonds, shortest periodic wrap 2*sqrt(3) = 3.464,
                # preserving 3-sublattice sqrt(3)xsqrt(3) coloring with 4 disjoint localized-magnon hexagons).
                t_mat = np.array([[2, -2], [2, 4]], dtype=np.int64)
                n_det = 12
                n = 3 * n_det
                adj_mat = np.array([[t_mat[1, 1], -t_mat[0, 1]], [-t_mat[1, 0], t_mat[0, 0]]], dtype=np.int64)

                def key_k36(r1: int, r2: int) -> Tuple[int, int]:
                    u0 = int((adj_mat[0, 0] * r1 + adj_mat[0, 1] * r2) % n_det)
                    u1 = int((adj_mat[1, 0] * r1 + adj_mat[1, 1] * r2) % n_det)
                    return (u0, u1)

                center = 0.5 * ((t_mat[0, 0] + t_mat[0, 1]) * a1 + (t_mat[1, 0] + t_mat[1, 1]) * a2)
                best_rep_k36: Dict[Tuple[int, int], Tuple[float, int, int]] = {}
                for r1 in range(-8, 12):
                    for r2 in range(-8, 12):
                        k = key_k36(r1, r2)
                        pos_c = r1 * a1 + r2 * a2
                        dist2 = float(np.sum((pos_c - center) ** 2))
                        if k not in best_rep_k36 or dist2 < best_rep_k36[k][0] - 1.0e-12:
                            best_rep_k36[k] = (dist2, r1, r2)
                assert len(best_rep_k36) == n_det
                sorted_cells = sorted(best_rep_k36.keys(), key=lambda kk: (best_rep_k36[kk][2], best_rep_k36[kk][1]))
                cell_to_idx = {kk: c_i for c_i, kk in enumerate(sorted_cells)}

                pos = np.zeros((n, 2), dtype=np.float64)
                sub_lbl = np.zeros(n, dtype=np.int64)
                col_lbl = np.zeros(n, dtype=np.int64)
                for c_i, kk in enumerate(sorted_cells):
                    _, r1, r2 = best_rep_k36[kk]
                    cell_c = (r1 - r2) % 3
                    for s in (0, 1, 2):
                        s_idx = 3 * c_i + s
                        pos[s_idx] = r1 * a1 + r2 * a2 + taus[s]
                        sub_lbl[s_idx] = s
                        col_lbl[s_idx] = 3 * cell_c + s

                def resolve_k36(rr1: int, rr2: int, ss: int) -> int:
                    return 3 * cell_to_idx[key_k36(rr1, rr2)] + ss

                bond_acc = {}
                multiedge = False
                for kk in sorted_cells:
                    _, r1, r2 = best_rep_k36[kk]
                    s0 = resolve_k36(r1, r2, 0)
                    s1 = resolve_k36(r1, r2, 1)
                    s2 = resolve_k36(r1, r2, 2)
                    # Counter-clockwise orientation 0 -> 1 -> 2 -> 0 on both up- and down-triangles:
                    cand_edges = [
                        (s0, s1),
                        (s1, s2),
                        (s2, s0),
                        (resolve_k36(r1 + 1, r2, 0), s1),
                        (s2, resolve_k36(r1, r2 + 1, 0)),
                        (resolve_k36(r1 - 1, r2 + 1, 1), s2),
                    ]
                    for u_raw, v_raw in cand_edges:
                        if u_raw == v_raw:
                            continue
                        dm_s = 1.0 if u_raw < v_raw else -1.0
                        dm_v = (dm_s * self.Dm[0], dm_s * self.Dm[1], dm_s * self.Dm[2])
                        pair = (min(u_raw, v_raw), max(u_raw, v_raw))
                        if pair in bond_acc:
                            multiedge = True
                            ojx, ojz, odm, okind = bond_acc[pair]
                            bond_acc[pair] = (
                                ojx + self.J,
                                ojz + self.Jz,
                                (odm[0] + dm_v[0], odm[1] + dm_v[1], odm[2] + dm_v[2]),
                                okind,
                            )
                        else:
                            bond_acc[pair] = (self.J, self.Jz, dm_v, "nn")

                hex_loops_36: List[Tuple[int, ...]] = []
                hex_cols_36: List[int] = []
                for kk in sorted_cells:
                    _, r1, r2 = best_rep_k36[kk]
                    v_ints = (
                        resolve_k36(r1, r2, 1),
                        resolve_k36(r1 + 1, r2, 0),
                        resolve_k36(r1 + 1, r2, 2),
                        resolve_k36(r1, r2 + 1, 1),
                        resolve_k36(r1, r2 + 1, 0),
                        resolve_k36(r1, r2, 2),
                    )
                    if len(set(v_ints)) == 6 and all(
                        (min(v_ints[k], v_ints[(k + 1) % 6]), max(v_ints[k], v_ints[(k + 1) % 6])) in bond_acc
                        for k in range(6)
                    ):
                        hex_loops_36.append(v_ints)
                        hex_cols_36.append(int((r1 - r2) % 3))

                bonds_l = [
                    SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kind)
                    for (u, v), (jx, jz, dmv, kind) in sorted(bond_acc.items())
                ]
                return (
                    n,
                    pos,
                    sub_lbl,
                    col_lbl,
                    tuple(bonds_l),
                    (),
                    tuple(hex_loops_36),
                    tuple(hex_cols_36),
                    multiedge,
                    "kagome_36_tilted_d6_torus",
                )

            if self.cluster_preset is not None:
                raise ValueError(
                    f"Unknown kagome_2d cluster_preset {self.cluster_preset!r}; "
                    f"supported: None, 'kagome_36' (aliases: 'tilted_36', 'leung_36', 'pw_36')."
                )

            n = 3 * self.l1 * self.l2
            pos = np.zeros((n, 2), dtype=np.float64)
            sub_lbl = np.zeros(n, dtype=np.int64)
            col_lbl = np.zeros(n, dtype=np.int64)
            kag_idx: Dict[Tuple[int, int, int], int] = {}
            idx = 0
            for r1 in range(self.l1):
                r2_iter = range(self.l2) if (r1 % 2 == 0) else range(self.l2 - 1, -1, -1)
                for r2 in r2_iter:
                    cell_c = (r1 - r2) % 3
                    for s in (0, 1, 2):
                        kag_idx[(r1, r2, s)] = idx
                        pos[idx] = r1 * a1 + r2 * a2 + taus[s]
                        sub_lbl[idx] = s
                        # 9-sublattice sqrt(3) x sqrt(3) index 3 * ((r1 - r2) mod 3) + s
                        col_lbl[idx] = 3 * cell_c + s
                        idx += 1

            def resolve_kag(rr1: int, rr2: int, ss: int) -> int | None:
                xr1, xr2 = rr1, rr2
                if xr1 < 0 or xr1 >= self.l1:
                    if self.bc_x != "periodic":
                        return None
                    xr1 %= self.l1
                if xr2 < 0 or xr2 >= self.l2:
                    if self.bc_y != "periodic":
                        return None
                    xr2 %= self.l2
                return kag_idx[(xr1, xr2, ss)]

            bond_acc = {}
            multiedge = False
            for r1 in range(self.l1):
                for r2 in range(self.l2):
                    s0 = kag_idx[(r1, r2, 0)]
                    s1 = kag_idx[(r1, r2, 1)]
                    s2 = kag_idx[(r1, r2, 2)]
                    # Counter-clockwise orientation 0 -> 1 -> 2 -> 0 on both up- and down-triangles:
                    cand_edges = [
                        (s0, s1),
                        (s1, s2),
                        (s2, s0),
                    ]
                    t_b0 = resolve_kag(r1 + 1, r2, 0)
                    if t_b0 is not None:
                        cand_edges.append((t_b0, s1))
                    t_c0 = resolve_kag(r1, r2 + 1, 0)
                    if t_c0 is not None:
                        cand_edges.append((s2, t_c0))
                    t_cb = resolve_kag(r1 - 1, r2 + 1, 1)
                    if t_cb is not None:
                        cand_edges.append((t_cb, s2))

                    for u_raw, v_raw in cand_edges:
                        if u_raw == v_raw:
                            continue
                        dm_s = 1.0 if u_raw < v_raw else -1.0
                        dm_v = (dm_s * self.Dm[0], dm_s * self.Dm[1], dm_s * self.Dm[2])
                        pair = (min(u_raw, v_raw), max(u_raw, v_raw))
                        if pair in bond_acc:
                            multiedge = True
                            ojx, ojz, odm, okind = bond_acc[pair]
                            bond_acc[pair] = (
                                ojx + self.J,
                                ojz + self.Jz,
                                (odm[0] + dm_v[0], odm[1] + dm_v[1], odm[2] + dm_v[2]),
                                okind,
                            )
                        else:
                            bond_acc[pair] = (self.J, self.Jz, dm_v, "nn")

            # Complete 6-site hexagon loops for exact localized-magnon verification
            hex_loops: List[Tuple[int, ...]] = []
            hex_cols: List[int] = []
            for r1 in range(self.l1):
                for r2 in range(self.l2):
                    verts = [
                        resolve_kag(r1, r2, 1),
                        resolve_kag(r1 + 1, r2, 0),
                        resolve_kag(r1 + 1, r2, 2),
                        resolve_kag(r1, r2 + 1, 1),
                        resolve_kag(r1, r2 + 1, 0),
                        resolve_kag(r1, r2, 2),
                    ]
                    if all(v is not None for v in verts) and len(set(verts)) == 6:
                        v_ints = tuple(int(v) for v in verts)  # type: ignore[arg-type]
                        # Verify all 6 perimeter bonds exist in bond_acc
                        if all(
                            (min(v_ints[k], v_ints[(k + 1) % 6]), max(v_ints[k], v_ints[(k + 1) % 6])) in bond_acc
                            for k in range(6)
                        ):
                            hex_loops.append(v_ints)
                            hex_cols.append(int((r1 - r2) % 3))

            bonds_l = [
                SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kind)
                for (u, v), (jx, jz, dmv, kind) in sorted(bond_acc.items())
            ]
            return (
                n,
                pos,
                sub_lbl,
                col_lbl,
                tuple(bonds_l),
                (),
                tuple(hex_loops),
                tuple(hex_cols),
                multiedge,
                f"kagome_{self.l1}x{self.l2}",
            )

        # Shastry-Sutherland orthogonal-dimer lattice (Miyahara-Ueda / SrCu2(BO3)2 convention):
        # Underlying (2*l1) x (2*l2) square lattice (N = 4 * l1 * l2 spins, 2 * l1 * l2 orthogonal dimers).
        # Sites are ordered dimer-by-dimer `(2*d, 2*d + 1)` so every intradimer J bond is an adjacent
        # 1D MPS / CAMPS bond, allowing exact chi = 1 Clifford disentangling of the dimer-singlet phase!
        lx = 2 * self.l1
        ly = 2 * self.l2
        n = lx * ly
        pos = np.zeros((n, 2), dtype=np.float64)
        sub_lbl = np.zeros(n, dtype=np.int64)  # 0,1 = A-dimer ('/'), 2,3 = B-dimer ('\')
        col_lbl = np.zeros(n, dtype=np.int64)  # dimer orientation 0 (A) vs 1 (B)
        xy_to_idx: Dict[Tuple[int, int], int] = {}
        dimers_l: List[Tuple[int, int]] = []
        bond_acc = {}
        multiedge = False

        idx = 0
        for u in range(self.l1):
            v_iter = range(self.l2) if (u % 2 == 0) else range(self.l2 - 1, -1, -1)
            for v in v_iter:
                # Dimer A(u, v): (2u, 2v) <-> (2u + 1, 2v + 1) ('/' diagonal inside cell)
                xa0, ya0 = 2 * u, 2 * v
                xa1, ya1 = 2 * u + 1, 2 * v + 1
                s_a0, s_a1 = idx, idx + 1
                idx += 2
                xy_to_idx[(xa0, ya0)] = s_a0
                xy_to_idx[(xa1, ya1)] = s_a1
                pos[s_a0] = [float(xa0), float(ya0)]
                pos[s_a1] = [float(xa1), float(ya1)]
                sub_lbl[s_a0], sub_lbl[s_a1] = 0, 1
                col_lbl[s_a0], col_lbl[s_a1] = 0, 0
                dimers_l.append((s_a0, s_a1))
                bond_acc[(s_a0, s_a1)] = (self.J, self.Jz, self.Dm, "dimer")

                # Dimer B(u, v): (2u + 1, 2v) <-> ((2u + 2) mod Lx, (2v - 1) mod Ly) ('\' orthogonal diagonal)
                xb0, yb0 = 2 * u + 1, 2 * v
                xb1_raw, yb1_raw = 2 * u + 2, 2 * v - 1
                xb1, yb1 = xb1_raw % lx, yb1_raw % ly
                s_b0, s_b1 = idx, idx + 1
                idx += 2
                xy_to_idx[(xb0, yb0)] = s_b0
                xy_to_idx[(xb1, yb1)] = s_b1
                pos[s_b0] = [float(xb0), float(yb0)]
                pos[s_b1] = [float(xb1), float(yb1)]
                sub_lbl[s_b0], sub_lbl[s_b1] = 2, 3
                col_lbl[s_b0], col_lbl[s_b1] = 1, 1
                in_bounds_b = (self.bc_x == "periodic" or xb1_raw < lx) and (
                    self.bc_y == "periodic" or yb1_raw >= 0
                )
                if in_bounds_b:
                    dimers_l.append((s_b0, s_b1))
                    bond_acc[(s_b0, s_b1)] = (self.J, self.Jz, self.Dm, "dimer")

        assert len(xy_to_idx) == n
        # Interdimer square-lattice J' (J_prime) bonds
        for x in range(lx):
            for y in range(ly):
                u_s = xy_to_idx[(x, y)]
                for dx_s, dy_s in ((1, 0), (0, 1)):
                    nx_s, ny_s = x + dx_s, y + dy_s
                    if nx_s >= lx:
                        if self.bc_x != "periodic" or lx < 2:
                            continue
                        nx_s %= lx
                    if ny_s >= ly:
                        if self.bc_y != "periodic" or ly < 2:
                            continue
                        ny_s %= ly
                    v_s = xy_to_idx[(nx_s, ny_s)]
                    if u_s == v_s:
                        continue
                    dm_s = 1.0 if u_s < v_s else -1.0
                    dm_v = (dm_s * self.Dm[0], dm_s * self.Dm[1], dm_s * self.Dm[2])
                    pair = (min(u_s, v_s), max(u_s, v_s))
                    if pair in bond_acc:
                        multiedge = True
                        ojx, ojz, odm, okind = bond_acc[pair]
                        bond_acc[pair] = (
                            ojx + self.J_prime,
                            ojz + self.Jz_prime,
                            (odm[0] + dm_v[0], odm[1] + dm_v[1], odm[2] + dm_v[2]),
                            okind,
                        )
                    else:
                        bond_acc[pair] = (self.J_prime, self.Jz_prime, dm_v, "interdimer")

        bonds_l = [
            SpinBond2D(u=u, v=v, j_xy=jx, j_z=jz, dm_vec=dmv, kind=kind)
            for (u, v), (jx, jz, dmv, kind) in sorted(bond_acc.items())
        ]
        return (
            n,
            pos,
            sub_lbl,
            col_lbl,
            tuple(bonds_l),
            tuple(dimers_l),
            (),
            (),
            multiedge,
            f"shastry_sutherland_{self.l1}x{self.l2}_cells_{lx}x{ly}_sites",
        )

    # ------------------------------------------------------------------
    # Pauli-String Hamiltonian (for analyze_model, CAMPS, DMRG, FTLM, sectors)
    # ------------------------------------------------------------------
    def hamiltonian_pauli_table(self) -> PauliSumTable:
        """Compiles `H` into a canonical `PauliSumTable` with `S^alpha = sigma^alpha / 2`."""
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for b in self.bonds:
            if abs(b.j_xy) > 1.0e-15:
                terms.append((0.25 * b.j_xy, [(b.u, "x"), (b.v, "x")]))
                terms.append((0.25 * b.j_xy, [(b.u, "y"), (b.v, "y")]))
            if abs(b.j_z) > 1.0e-15:
                terms.append((0.25 * b.j_z, [(b.u, "z"), (b.v, "z")]))
            dx, dy, dz = b.dm_vec
            if abs(dx) > 1.0e-15:
                terms.append((0.25 * dx, [(b.u, "y"), (b.v, "z")]))
                terms.append((-0.25 * dx, [(b.u, "z"), (b.v, "y")]))
            if abs(dy) > 1.0e-15:
                terms.append((0.25 * dy, [(b.u, "z"), (b.v, "x")]))
                terms.append((-0.25 * dy, [(b.u, "x"), (b.v, "z")]))
            if abs(dz) > 1.0e-15:
                terms.append((0.25 * dz, [(b.u, "x"), (b.v, "y")]))
                terms.append((-0.25 * dz, [(b.u, "y"), (b.v, "x")]))

        vac_set = set(self.vacancy_sites)
        for q in range(self.n_sites):
            if q in vac_set:
                continue
            for ax_i, ch in enumerate(("x", "y", "z")):
                hv = float(self.eff_field[ax_i])
                if ax_i < 2:
                    hv += float(self.local_hxy[q, ax_i])
                else:
                    hv += float(self.local_hz[q])
                    if abs(self.pinning_field) > 1.0e-15 and int(self.three_color_labels[q]) == int(self.pinning_sublattice):
                        hv += self.pinning_field
                if abs(hv) > 1.0e-15:
                    terms.append((-0.5 * hv, [(q, ch)]))
        return deduplicate_pauli_terms(self.n_sites, terms)

    def plaquette_pauli_table(self) -> PauliSumTable:
        return PauliSumTable.from_terms(self.n_sites, [])

    # ------------------------------------------------------------------
    # Exact Analytical Benchmark States (SS Dimer Singlet & Kagome Magnon Crystal)
    # ------------------------------------------------------------------
    def _complete_dimers(self) -> List[Tuple[int, int]]:
        """The dimers of which no site was removed."""
        removed = set(self.vacancy_sites)
        return [pair for pair in self.dimer_pairs if not removed & {*pair}]

    def verify_shastry_sutherland_dimer_singlet_eigenstate(self) -> Dict[str, Any]:
        """
        Analytically and numerically verifies that the orthogonal-dimer singlet product state
        `|Psi_SS> = bigotimes_{d=1}^{N_dimer} (|up, dn> - |dn, up>) / sqrt(2)` is an **exact
        zero-variance eigenstate** of `H_0` (`E_dimer = -(2*J_xy + J_z)/4 * N_dimer = -(3/4) J * N_dimer`)
        at zero DM and zero external field for arbitrary interdimer `J' / J` (ground state for `J' / J < 0.675`).

        With removed sites, `N_dimer` counts the complete dimers. A spin that lost its partner is coupled to only one end of neighbouring
        dimers: the state is then no eigenstate in general, and its energy an upper bound of the ground-state energy.
        """
        if self.family != "shastry_sutherland_2d":
            raise ValueError("verify_shastry_sutherland_dimer_singlet_eigenstate applies only to shastry_sutherland_2d.")
        dimers = self._complete_dimers()
        n_left = self.n_sites - len(set(self.vacancy_sites))
        single = set(range(self.n_sites)) - set(self.vacancy_sites) - {x for pair in dimers for x in pair}
        e_single_dimer = -0.5 * self.J - 0.25 * self.Jz  # = -(3/4) J when Jz == J
        e_analytic = float(len(dimers)) * e_single_dimer

        # Exact dimer-pair singlet-annihilation audit:
        # Writing S_{u} = (S_+ + S_-)/2 and S_{v} = (S_+ - S_-)/2 on each dimer (where S_+ |s> == 0),
        # sum_{a in d1, b in d2} J_{ab} S_a . S_b annihilates |s>_{d1} (x) |s>_{d2} iff the S_-^{(1)} . S_-^{(2)}
        # coefficient (J_{u1,u2} - J_{u1,v2} - J_{v1,u2} + J_{v1,v2}) vanishes identically for every dimer pair!
        # A spin w without a partner leaves a singlet alone iff J_{u,w} = J_{v,w}.
        adj_j: Dict[Tuple[int, int], np.ndarray] = {}
        for b in self.bonds:
            if b.kind != "dimer":
                adj_j[(b.u, b.v)] = adj_j[(b.v, b.u)] = np.array([b.j_xy, b.j_z])
        units = [((u, 1.0), (v, -1.0)) for u, v in dimers] + [((w, 1.0),) for w in sorted(single)]
        max_triangle_imb = 0.0
        for i_d, first in enumerate(units):
            for second in units[i_d + 1 :]:
                left_over = sum(sa * sb * adj_j.get((a, b), np.zeros(2)) for a, sa in first for b, sb in second)
                max_triangle_imb = max(max_triangle_imb, float(np.max(np.abs(left_over))))
        dm_norm = float(np.linalg.norm(self.Dm))
        site_fields = np.max(np.abs(self.local_hz)) + abs(self.pinning_field)  # a uniform field leaves singlets alone
        exact_eigenstate = bool(dimers and max_triangle_imb <= 1.0e-13 and dm_norm <= 1.0e-14 and site_fields <= 1.0e-14)

        # When N <= 20, explicitly construct |Psi_SS> (spins without a partner up) and measure ||H_0 |Psi_SS> - E |Psi_SS>||!
        residual_norm: float | None = None
        if exact_eigenstate and n_left <= 20:
            res_ed = self.exact_u1_sector_ed(n_down=len(dimers), evaluate_dimer_product_residual=True)
            residual_norm = res_ed.get("dimer_singlet_eigenstate_residual_norm")

        return {
            "num_dimers": len(dimers),
            "complete_dimer_tiling": not single,
            "analytic_dimer_energy": e_analytic,
            "analytic_dimer_energy_per_spin": e_analytic / float(max(1, n_left)),
            "max_interdimer_triangle_imbalance": max_triangle_imb,
            "is_exact_zero_variance_eigenstate": exact_eigenstate,
            "numerical_eigenstate_residual_norm": residual_norm,
        }

    def verify_kagome_localized_magnon_crystal(self, *, hexagon_color: int = 0) -> Dict[str, Any]:
        """
        Constructs the exact Schulenburg-Richter-Honecker localized-magnon hexagon crystal state
        `|Psi_mag(k)> = prod_{h in C} (1 / sqrt(6)) sum_{m=0}^5 (-1)^m S_{h_m}^- |up...up>` on
        non-touching `sqrt(3) x sqrt(3)` hexagons (`m / m_sat = 7/9` at maximal packing `k = N / 9`),
        and measures exact `<Psi | H_0 | Psi>` and eigenstate residual `||H_0 |Psi> - E |Psi>||_2`!
        """
        if self.family != "kagome_2d":
            raise ValueError("verify_kagome_localized_magnon_crystal applies only to kagome_2d.")
        if self.vacancy_sites:
            raise ValueError("verify_kagome_localized_magnon_crystal requires a vacancy-free kagome lattice.")
        if not ((self.bc_x == "periodic" and self.bc_y == "periodic") or (self.cluster_preset in KAGOME_36_PRESETS)):
            raise ValueError("Localized-magnon hexagon crystal audit requires periodic torus boundaries.")

        # Select non-touching sqrt(3) x sqrt(3) hexagons `(r1 - r2) mod 3 == hexagon_color`
        chosen_hexes: List[Tuple[int, ...]] = []
        used_vertices: set[int] = set()
        adj_set = {(b.u, b.v) for b in self.bonds} | {(b.v, b.u) for b in self.bonds}
        target_col = int(hexagon_color) % 3
        for h_verts, h_col in zip(self.hexagon_loops, self.hexagon_loop_colors):
            if int(h_col) != target_col:
                continue
            if any(v in used_vertices for v in h_verts):
                continue
            if any((v, u_prev) in adj_set for v in h_verts for u_prev in used_vertices):
                continue
            chosen_hexes.append(h_verts)
            used_vertices.update(h_verts)

        k_mag = len(chosen_hexes)
        n_bonds = len(self.bonds)
        # Ferromagnetic reference energy E_FM = 0.25 * Jz * N_bonds (= +0.5 * Jz * N on periodic kagome).
        # Each isolated alternating hexagon flip drops 4 * (0.5 * Jz) = 2 * Jz on diagonal bonds
        # and gains 6 * (0.5 * J_xy) * (-1) = -J_xy? Wait: for 6 vertices with amplitude (-1)^m / sqrt(6),
        # each of the 6 perimeter bonds (m, m+1) contributes 2 * (0.5 * J_xy) * (-1/6) = -J_xy / 6,
        # times 6 perimeter bonds = -J_xy! Total energy shift per localized magnon = -(2 * Jz + J_xy)
        # (= -3 * J at the isotropic point Jz == J_xy == J)!
        e_fm = 0.25 * self.Jz * float(n_bonds)
        delta_e_per_magnon = -(2.0 * self.Jz + self.J)
        e_analytic = e_fm + float(k_mag) * delta_e_per_magnon
        m_norm = 1.0 - (2.0 * float(k_mag)) / float(self.n_sites)

        dim_sec = int(math.comb(self.n_sites, k_mag))
        e_expect: float | None = None
        res_norm: float | None = None
        var_h: float | None = None
        if k_mag >= 1 and dim_sec <= MAX_PLATEAU_SECTOR_ED_DIM and abs(self.Dm[2]) <= 1.0e-14:
            apply_h0, block_meta = self._build_bipartite_u1_operator(
                n_down=k_mag, include_zeeman=False, include_site_fields=False
            )
            psi_vec = np.zeros(block_meta["dim"], dtype=np.float64)
            na = block_meta["n_a"]
            mask_a_low = (1 << na) - 1
            inv_a_list = block_meta["inv_a"]
            inv_b_list = block_meta["inv_b"]
            blk_map = block_meta["ka_to_slice"]

            # Enumerate all 6^k_mag product terms across the k_mag disjoint hexagons
            amp_factor = (1.0 / math.sqrt(6.0)) ** k_mag
            terms_cur: List[Tuple[int, float]] = [(0, amp_factor)]
            for h_verts in chosen_hexes:
                nxt_terms: List[Tuple[int, float]] = []
                for mask_prev, c_prev in terms_cur:
                    for m_i, site_v in enumerate(h_verts):
                        sgn = -c_prev if (m_i & 1) else c_prev
                        nxt_terms.append((mask_prev | (1 << site_v), sgn))
                terms_cur = nxt_terms

            for full_mask, coeff in terms_cur:
                ma = full_mask & mask_a_low
                mb = full_mask >> na
                ka = int(ma.bit_count())
                sl_start, _, d_b = blk_map[ka]
                ra = int(inv_a_list[ka][ma])
                rb = int(inv_b_list[k_mag - ka][mb])
                psi_vec[sl_start + ra * d_b + rb] += coeff

            nrm_psi = float(np.linalg.norm(psi_vec))
            psi_vec /= nrm_psi
            h_psi = np.asarray(apply_h0(psi_vec), dtype=np.float64)
            e_expect = float(np.dot(psi_vec, h_psi))
            diff = h_psi - e_expect * psi_vec
            res_norm = float(np.linalg.norm(diff))
            var_h = float(np.dot(diff, diff))

        return {
            "num_localized_magnons": k_mag,
            "chosen_hexagons": [list(h) for h in chosen_hexes],
            "magnetization_m_over_msat": m_norm,
            "is_full_sqrt3_crystal_7_over_9": bool(9 * k_mag == self.n_sites),
            "analytic_energy_zero_field": e_analytic,
            "analytic_saturation_field_h": -delta_e_per_magnon,
            "numerical_energy_zero_field": e_expect,
            "eigenstate_residual_norm": res_norm,
            "energy_variance": var_h,
        }

    # ------------------------------------------------------------------
    # Matrix-Free Bipartite U(1)_{S^z} Kronecker Sector Operator & Lanczos ED
    # ------------------------------------------------------------------
    def _build_bipartite_u1_operator(
        self,
        n_down: int,
        *,
        include_zeeman: bool = True,
        include_site_fields: bool = True,
        max_sector_dim: int = MAX_PLATEAU_SECTOR_ED_DIM,
    ) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict[str, Any]]:
        """
        Constructs a zero-hash-table bipartite `(N_A, N_B)` matrix-free `H |Psi>` closure on the
        canonical `N_down`-magnon (`2 S_tot^z = N_active - 2 * N_down`) sector for `N <= 36`.
        """
        if not (self.u1_sz_conserved if include_zeeman else self.u1_sz_conserved_zero_field):
            from .sectors import SectorConservationError

            raise SectorConservationError(
                f"Refusing U(1)_{{S^z}} sector operator on {self.family}: transverse field or in-plane DM breaks [H, S_tot^z] = 0."
            )

        vac_set = set(self.vacancy_sites)
        active_sites = [s for s in range(self.n_sites) if s not in vac_set]
        n_act = len(active_sites)
        site_to_act = {s: idx for idx, s in enumerate(active_sites)}
        if n_down < 0 or n_down > n_act:
            raise ValueError(f"n_down = {n_down} out of range [0, {n_act}]")
        dim_tot = int(math.comb(n_act, n_down))
        if dim_tot > int(max_sector_dim):
            raise ValueError(
                f"U(1)_Sz sector dim comb({n_act}, {n_down}) = {dim_tot:,} exceeds {int(max_sector_dim):,}"
            )

        na = n_act // 2
        nb = n_act - na
        has_dz = any(abs(b.dm_vec[2]) > 1.0e-15 for b in self.bonds)
        dtype = np.complex128 if has_dz else np.float64

        # Local longitudinal field hz_act[a] (-hz_act[a] * S_a^z)
        hz_act = np.zeros(n_act, dtype=np.float64)
        bz_eff = float(self.eff_field[2]) if include_zeeman else 0.0
        use_site_hz = bool(include_zeeman or include_site_fields)
        for s_orig, a_idx in site_to_act.items():
            hv = bz_eff + (float(self.local_hz[s_orig]) if use_site_hz else 0.0)
            if use_site_hz and abs(self.pinning_field) > 1.0e-15:
                if int(self.three_color_labels[s_orig]) == int(self.pinning_sublattice):
                    hv += self.pinning_field
            hz_act[a_idx] = hv

        # Partition bonds into A-only, B-only, and cut A<->B
        bonds_a: List[Tuple[int, int, float, float, float]] = []
        bonds_b: List[Tuple[int, int, float, float, float]] = []
        bonds_cut: List[Tuple[int, int, float, float, float]] = []  # (ia in [0,na), ib in [0,nb), j_xy, j_z, dz_ab)
        for b in self.bonds:
            au = site_to_act[b.u]
            av = site_to_act[b.v]
            dz = float(b.dm_vec[2])
            if au < na and av < na:
                bonds_a.append((au, av, b.j_xy, b.j_z, dz))
            elif au >= na and av >= na:
                bonds_b.append((au - na, av - na, b.j_xy, b.j_z, dz))
            elif au < na and av >= na:
                bonds_cut.append((au, av - na, b.j_xy, b.j_z, +dz))
            else:
                # b.u in B, b.v in A => flip orientation u <-> v flips sign of D_z (S_u x S_v)_z!
                bonds_cut.append((av, au - na, b.j_xy, b.j_z, -dz))

        ka_min = max(0, n_down - nb)
        ka_max = min(na, n_down)

        masks_a: Dict[int, np.ndarray] = {}
        inv_a: Dict[int, np.ndarray] = {}
        sz_a_mat: Dict[int, np.ndarray] = {}  # (d_a, na) float64 values in {+0.5, -0.5}
        for ka in range(max(0, ka_min - 1), min(na, ka_max + 1) + 1):
            arr = np.array([sum(1 << i for i in c) for c in combinations(range(na), ka)], dtype=np.int32)
            masks_a[ka] = arr
            lut = np.full(1 << na, -1, dtype=np.int32)
            if arr.size > 0:
                lut[arr] = np.arange(arr.size, dtype=np.int32)
            inv_a[ka] = lut
            if na > 0 and arr.size > 0:
                bits = ((arr[:, None] >> np.arange(na, dtype=np.int32)[None, :]) & 1).astype(np.float64)
                sz_a_mat[ka] = 0.5 - bits  # bit 0 -> +1/2, bit 1 -> -1/2
            else:
                sz_a_mat[ka] = np.zeros((arr.size, na), dtype=np.float64)

        masks_b: Dict[int, np.ndarray] = {}
        inv_b: Dict[int, np.ndarray] = {}
        sz_b_mat: Dict[int, np.ndarray] = {}
        kb_lo = max(0, n_down - ka_max - 1)
        kb_hi = min(nb, n_down - ka_min + 1)
        for kb in range(kb_lo, kb_hi + 1):
            arr = np.array([sum(1 << i for i in c) for c in combinations(range(nb), kb)], dtype=np.int32)
            masks_b[kb] = arr
            lut = np.full(1 << nb, -1, dtype=np.int32)
            if arr.size > 0:
                lut[arr] = np.arange(arr.size, dtype=np.int32)
            inv_b[kb] = lut
            if nb > 0 and arr.size > 0:
                bits = ((arr[:, None] >> np.arange(nb, dtype=np.int32)[None, :]) & 1).astype(np.float64)
                sz_b_mat[kb] = 0.5 - bits
            else:
                sz_b_mat[kb] = np.zeros((arr.size, nb), dtype=np.float64)

        def build_half_ops(
            n_half: int,
            k_val: int,
            masks_dict: Mapping[int, np.ndarray],
            inv_dict: Mapping[int, np.ndarray],
            sz_dict: Mapping[int, np.ndarray],
            half_bonds: Sequence[Tuple[int, int, float, float, float]],
            hz_half: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            st = masks_dict[k_val]
            sz_m = sz_dict[k_val]
            d_h = int(st.size)
            diag_h = -(sz_m @ hz_half) if (d_h > 0 and n_half > 0) else np.zeros(d_h, dtype=np.float64)
            rows_l: List[np.ndarray] = []
            cols_l: List[np.ndarray] = []
            vals_l: List[np.ndarray] = []
            lut_same = inv_dict[k_val]
            # Coupling for S_u^+ S_v^-:
            # 0.5 * J_xy * (S_u^+ S_v^- + S_u^- S_v^+) + D_z * (S_u^x S_v^y - S_u^y S_v^x)
            # Since S_u^x S_v^y - S_u^y S_v^x = (i / 2) * (S_u^+ S_v^- - S_u^- S_v^+)... WAIT:
            # Check: S^+ = S^x + i S^y, S^- = S^x - i S^y =>
            # S_u^+ S_v^- - S_u^- S_v^+ = (S_u^x + i S_u^y)(S_v^x - i S_v^y) - (S_u^x - i S_u^y)(S_v^x + i S_v^y)
            #                           = -2 i (S_u^x S_v^y - S_u^y S_v^x)
            # => S_u^x S_v^y - S_u^y S_v^x = +(i / 2) (S_u^- S_v^+ - S_u^+ S_v^-)
            #                              = -(i / 2) S_u^+ S_v^- + (i / 2) S_u^- S_v^+!
            # Let's double check on |up, dn> = |0, 1>:
            # S_u^- S_v^+ |up, dn> = |dn, up> = |1, 0>, while (S_u^x S_v^y - S_u^y S_v^x)|0, 1>:
            # S^x|0> = (1/2)|1>, S^y|1> = (-i/2)|0> => S_u^x S_v^y |0, 1> = (-i/4)|1, 0>;
            # S^y|0> = (+i/2)|1>, S^x|1> = (1/2)|0> => -S_u^y S_v^x |0, 1> = (-i/4)|1, 0>;
            # Sum = (-i/2)|1, 0>! Wait: let's re-check S^y|0> in Pauli basis (|0>=up, |1>=dn):
            # sigma^y = [[0, -i], [i, 0]] => sigma^y |0> = +i |1>, sigma^y |1> = -i |0>!
            # So S^y |0> = (+i/2)|1>, S^y |1> = (-i/2)|0>!
            # Then S_u^x S_v^y |0, 1> = ((1/2)|1>) ((-i/2)|0>) = (-i/4)|1, 0>,
            # and -S_u^y S_v^x |0, 1> = -((+i/2)|1>) ((1/2)|0>) = (-i/4)|1, 0>,
            # TOTAL = (-i/2)|1, 0>!!
            # Wait: why did +(i/2)(S_u^- S_v^+ - S_u^+ S_v^-) give (+i/2)|1, 0> above?!
            # Because S^+ = S^x + i S^y maps |1> -> |0> (raising Sz from -1/2 to +1/2), whereas
            # (S^x + i S^y)|0> = (1/2 + i*(+i/2))|1> = 0, and (S^x - i S^y)|0> = (1/2 - i*(+i/2))|1> = |1> = S^-|0>!
            # Now expand (S_u^x + i S_u^y)(S_v^x - i S_v^y):
            # = S_u^x S_v^x + S_u^y S_v^y - i (S_u^x S_v^y - S_u^y S_v^x)!!
            # YES!! S_u^+ S_v^- - S_u^- S_v^+ = -2 i (S_u^x S_v^y - S_u^y S_v^x) =>
            # divide by (-2 i) = multiply by (+i / 2):
            # (+i / 2) * (S_u^+ S_v^- - S_u^- S_v^+) = S_u^x S_v^y - S_u^y S_v^x!!
            # Check on |0, 1>: (+i/2) * (0 - |1, 0>) = (-i/2) |1, 0> — EXACT MATCH!!
            for u_h, v_h, jxy, jz, dz_h in half_bonds:
                if d_h == 0:
                    continue
                if abs(jz) > 1.0e-15:
                    diag_h = diag_h + jz * (sz_m[:, u_h] * sz_m[:, v_h])
                if abs(jxy) > 1.0e-15 or abs(dz_h) > 1.0e-15:
                    bit_u = 1 << u_h
                    bit_v = 1 << v_h
                    # ket has u=up(0), v=dn(1) -> S_u^- S_v^+ flips to u=dn(1), v=up(0) with amp (0.5*jxy - 0.5j*dz_h)
                    hit_01 = np.flatnonzero(((st & bit_u) == 0) & ((st & bit_v) != 0))
                    if hit_01.size > 0:
                        dst_01 = lut_same[st[hit_01] ^ (bit_u | bit_v)]
                        amp_01 = (0.5 * jxy - 0.5j * dz_h) if has_dz else (0.5 * jxy)
                        rows_l.append(dst_01)
                        cols_l.append(hit_01.astype(np.int32))
                        vals_l.append(np.full(hit_01.size, amp_01, dtype=dtype))
                        # Hermitian conjugate: ket has u=dn(1), v=up(0) -> flips to u=up(0), v=dn(1)
                        amp_10 = (0.5 * jxy + 0.5j * dz_h) if has_dz else (0.5 * jxy)
                        rows_l.append(hit_01.astype(np.int32))
                        cols_l.append(dst_01)
                        vals_l.append(np.full(hit_01.size, amp_10, dtype=dtype))

            if rows_l:
                return (
                    diag_h,
                    np.concatenate(rows_l),
                    np.concatenate(cols_l),
                    np.concatenate(vals_l),
                )
            return (
                diag_h,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=dtype),
            )

        ops_a = {
            ka: build_half_ops(na, ka, masks_a, inv_a, sz_a_mat, bonds_a, hz_act[:na])
            for ka in range(ka_min, ka_max + 1)
        }
        ops_b = {
            (n_down - ka): build_half_ops(
                nb, n_down - ka, masks_b, inv_b, sz_b_mat, bonds_b, hz_act[na:]
            )
            for ka in range(ka_min, ka_max + 1)
        }

        # Precompute injective single-spin lowering `S_i^- : k -> k + 1` maps on A and B for cut bonds!
        active_cut_a = sorted({ia for ia, _, jxy, _, dz in bonds_cut if abs(jxy) > 1e-15 or abs(dz) > 1e-15})
        active_cut_b = sorted({ib for _, ib, jxy, _, dz in bonds_cut if abs(jxy) > 1e-15 or abs(dz) > 1e-15})

        lower_a: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        for ka in range(ka_min, ka_max):
            st_a = masks_a[ka]
            lut_ap1 = inv_a[ka + 1]
            for ia in active_cut_a:
                bit_a = 1 << ia
                src = np.flatnonzero((st_a & bit_a) == 0).astype(np.int32)
                dst = lut_ap1[st_a[src] | bit_a]
                lower_a[(ka, ia)] = (src, dst)

        lower_b: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        for ka in range(ka_min + 1, ka_max + 1):
            kb_low = n_down - ka  # S_j^+ maps kb_low + 1 -> kb_low, equivalently adjoint of S_j^- : kb_low -> kb_low + 1!
            st_b = masks_b[kb_low]
            lut_bp1 = inv_b[kb_low + 1]
            for ib in active_cut_b:
                bit_b = 1 << ib
                src_up = np.flatnonzero((st_b & bit_b) == 0).astype(np.int32)  # bit=0 (up) in kb_low
                dst_dn = lut_bp1[st_b[src_up] | bit_b]  # bit=1 (down) in kb_low + 1
                lower_b[(kb_low, ib)] = (src_up, dst_dn)

        # Group off-diagonal cut bonds by `ia` for fast 2-stage gather/scatter
        cut_by_ia: Dict[int, List[Tuple[int, Any, Any]]] = {}
        cut_zz: List[Tuple[int, int, float]] = []
        for ia, ib, jxy, jz, dz_c in bonds_cut:
            if abs(jz) > 1.0e-15:
                cut_zz.append((ia, ib, jz))
            if abs(jxy) > 1.0e-15 or abs(dz_c) > 1.0e-15:
                # S_ia^- S_ib^+ (ka -> ka+1, kb -> kb-1): amp = 0.5*jxy - 0.5j*dz_c
                # S_ia^+ S_ib^- (ka+1 -> ka, kb-1 -> kb): amp = 0.5*jxy + 0.5j*dz_c
                amp_m_p = (0.5 * jxy - 0.5j * dz_c) if has_dz else (0.5 * jxy)
                amp_p_m = (0.5 * jxy + 0.5j * dz_c) if has_dz else (0.5 * jxy)
                cut_by_ia.setdefault(ia, []).append((ib, amp_m_p, amp_p_m))

        # Sector slice layout
        ka_to_slice: Dict[int, Tuple[int, int, int]] = {}
        offset = 0
        ka_valid: List[int] = []
        for ka in range(ka_min, ka_max + 1):
            kb = n_down - ka
            da = int(masks_a[ka].size)
            db = int(masks_b[kb].size)
            if da > 0 and db > 0:
                ka_to_slice[ka] = (offset, da, db)
                offset += da * db
                ka_valid.append(ka)
        assert offset == dim_tot

        def apply_h(vec: np.ndarray) -> np.ndarray:
            v_in = np.asarray(vec, dtype=dtype).reshape(dim_tot)
            out = np.zeros(dim_tot, dtype=dtype)

            for ka in ka_valid:
                kb = n_down - ka
                sl, da, db = ka_to_slice[ka]
                psi_blk = v_in[sl : sl + da * db].reshape(da, db)
                out_blk = out[sl : sl + da * db].reshape(da, db)

                diag_a, ra, ca, va = ops_a[ka]
                diag_b, rb, cb, vb = ops_b[kb]
                out_blk += (diag_a[:, None] + diag_b[None, :]) * psi_blk

                if ra.size > 0:
                    np.add.at(out_blk, ra, va[:, None] * psi_blk[ca, :])
                if rb.size > 0:
                    # Transpose view so np.add.at scatters along axis 0 (= columns of out_blk)!
                    np.add.at(out_blk.T, rb, vb[:, None] * psi_blk.T[cb, :])

                if cut_zz:
                    sza = sz_a_mat[ka]
                    szb = sz_b_mat[kb]
                    for ia, ib, jz in cut_zz:
                        out_blk += (jz * sza[:, ia])[:, None] * szb[None, :, ib] * psi_blk

            # Off-diagonal cut transitions between ka <-> ka + 1
            for ka in ka_valid:
                if (ka + 1) not in ka_to_slice:
                    continue
                kb = n_down - ka  # >= 1, and kb_next = kb - 1
                kb_next = kb - 1
                sl0, da0, db0 = ka_to_slice[ka]
                sl1, da1, db1 = ka_to_slice[ka + 1]
                psi0 = v_in[sl0 : sl0 + da0 * db0].reshape(da0, db0)
                psi1 = v_in[sl1 : sl1 + da1 * db1].reshape(da1, db1)
                out0 = out[sl0 : sl0 + da0 * db0].reshape(da0, db0)
                out1 = out[sl1 : sl1 + da1 * db1].reshape(da1, db1)

                for ia, nbr_list in cut_by_ia.items():
                    src_a, dst_a = lower_a[(ka, ia)]
                    if src_a.size == 0:
                        continue
                    # 1) ka -> ka + 1 (S_ia^- S_ib^+)
                    sub0 = psi0[src_a, :]  # (r_a, db0)
                    acc_fwd = np.zeros((src_a.size, db1), dtype=dtype)
                    # 2) ka + 1 -> ka (S_ia^+ S_ib^-)
                    sub1 = psi1[dst_a, :]  # (r_a, db1)
                    acc_bwd = np.zeros((src_a.size, db0), dtype=dtype)

                    for ib, amp_mp, amp_pm in nbr_list:
                        col_up_next, col_dn_cur = lower_b[(kb_next, ib)]
                        if col_up_next.size == 0:
                            continue
                        acc_fwd[:, col_up_next] += amp_mp * sub0[:, col_dn_cur]
                        acc_bwd[:, col_dn_cur] += amp_pm * sub1[:, col_up_next]

                    out1[dst_a, :] += acc_fwd
                    out0[src_a, :] += acc_bwd

            return out

        meta = {
            "dim": dim_tot,
            "n_active": n_act,
            "active_sites": active_sites,
            "site_to_act": site_to_act,
            "n_a": na,
            "n_b": nb,
            "n_down": n_down,
            "two_sz": n_act - 2 * n_down,
            "dtype": dtype,
            "ka_valid": ka_valid,
            "ka_to_slice": ka_to_slice,
            "masks_a": masks_a,
            "masks_b": masks_b,
            "inv_a": inv_a,
            "inv_b": inv_b,
            "sz_a_mat": sz_a_mat,
            "sz_b_mat": sz_b_mat,
        }
        return apply_h, meta

    def _evaluate_szz_structure_factors(
        self,
        szz_full: np.ndarray,
        local_sz: np.ndarray,
    ) -> Tuple[float | None, float | None]:
        conn_zz = szz_full - np.outer(local_sz, local_sz)
        n_spins = float(max(1, self.n_sites - len(set(self.vacancy_sites))))  # per spin that is left
        if self.family in ("triangular_2d", "kagome_2d"):
            q_k = np.array([4.0 * math.pi / 3.0, 0.0], dtype=np.float64)
            ph_k = np.exp(-1j * (self.site_positions @ q_k))
            szz_k_point = float(np.real(np.vdot(ph_k, szz_full @ ph_k)) / n_spins)
            return szz_k_point, None
        s_ab = np.where(self.three_color_labels == 0, 1.0, -1.0)
        szz_k_point = float((s_ab @ szz_full @ s_ab) / n_spins)
        q_candidates = [
            np.array([0.5 * math.pi, 0.0]),
            np.array([0.0, 0.5 * math.pi]),
            np.array([math.pi / 3.0, 0.0]),
            np.array([0.5 * math.pi, 0.5 * math.pi]),
        ]
        szz_stripe_max = max(
            float(
                np.real(
                    np.vdot(
                        np.exp(-1j * (self.site_positions @ qc)),
                        conn_zz @ np.exp(-1j * (self.site_positions @ qc)),
                    )
                )
                / n_spins
            )
            for qc in q_candidates
        )
        return szz_k_point, szz_stripe_max

    def exact_u1_sector_ed(
        self,
        n_down: int | None = None,
        *,
        include_zeeman: bool = True,
        include_site_fields: bool = True,
        compute_gap: bool = False,
        compute_correlations: bool = True,
        compute_local_sz: bool = True,
        compute_variance: bool = True,
        k_lowest: int = 1,
        max_iter: int = 180,
        tol: float = 1.0e-12,
        seed: int = 42,
        evaluate_dimer_product_residual: bool = False,
        max_sector_dim: int | None = None,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves a single canonical `U(1)_{S^z}` sector (`n_down` flipped spins,
        `S_tot^z = N_active / 2 - n_down`) via multi-threaded C++20 bipartite Kronecker
        Lanczos when `equipoise_cpp` is available (3-term two-pass mode for large sectors
        up to `3.5e7+`), or pure-Python reorthogonalized Lanczos / `eigh` fallback.
        """
        t0 = time.perf_counter()
        eff_max_dim = _resolve_max_sector_dim(max_sector_dim, use_cpp=use_cpp)
        vac_set = set(self.vacancy_sites)
        act_sites = [s for s in range(self.n_sites) if s not in vac_set]
        n_act = len(act_sites)
        nd = (n_act // 2) if n_down is None else int(n_down)
        n_want = max(int(k_lowest), 2 if compute_gap else 1)

        if use_cpp and _can_use_plateau_cpp() and not evaluate_dimer_product_residual:
            if not (self.u1_sz_conserved if include_zeeman else self.u1_sz_conserved_zero_field):
                from .sectors import SectorConservationError

                raise SectorConservationError(
                    f"Refusing U(1)_{{S^z}} sector operator on {self.family}: transverse field or in-plane DM breaks [H, S_tot^z] = 0."
                )
            if nd < 0 or nd > n_act:
                raise ValueError(f"n_down = {nd} out of range [0, {n_act}]")
            dim_tot = int(math.comb(n_act, nd))
            if dim_tot > eff_max_dim:
                raise ValueError(
                    f"U(1)_Sz sector dim comb({n_act}, {nd}) = {dim_tot:,} exceeds {eff_max_dim:,}"
                )

            site_to_act = {s: idx for idx, s in enumerate(act_sites)}
            bz_eff = float(self.eff_field[2]) if include_zeeman else 0.0
            use_site_hz = bool(include_zeeman or include_site_fields)
            hz_act: List[float] = []
            for s_orig in act_sites:
                hv = bz_eff + (float(self.local_hz[s_orig]) if use_site_hz else 0.0)
                if use_site_hz and abs(self.pinning_field) > 1.0e-15:
                    if int(self.three_color_labels[s_orig]) == int(self.pinning_sublattice):
                        hv += self.pinning_field
                hz_act.append(hv)

            bond_tuples: List[Tuple[int, int, float, float, float]] = []
            for b in self.bonds:
                au = site_to_act[b.u]
                av = site_to_act[b.v]
                if au < av:
                    bond_tuples.append((au, av, float(b.j_xy), float(b.j_z), float(b.dm_vec[2])))
                else:
                    bond_tuples.append((av, au, float(b.j_xy), float(b.j_z), -float(b.dm_vec[2])))

            want_szz = bool(compute_correlations and dim_tot <= 5_000_000)
            want_sz = bool(compute_local_sz or want_szz)
            eff_max_iter = max(int(max_iter), 320) if dim_tot > 500_000 else int(max_iter)
            assert _cpp is not None
            rcpp = _cpp.u1_sz_sector_lanczos(
                n_active=n_act,
                n_down=nd,
                hz_act=hz_act,
                bonds=bond_tuples,
                k_lowest=n_want,
                max_iter=eff_max_iter,
                tol=float(tol),
                seed=int(seed + 37 * nd),
                compute_local_sz=want_sz,
                compute_szz=want_szz,
                compute_variance=bool(compute_variance),
                full_reorth_max_dim=65536,
            )
            e0 = float(rcpp["energy"])
            evals = np.asarray(rcpp["lowest_eigenvalues"], dtype=np.float64)
            intra_gap = (
                float(max(0.0, evals[1] - evals[0]))
                if (compute_gap and evals.size >= 2)
                else None
            )
            two_sz = n_act - 2 * nd
            local_sz = np.zeros(self.n_sites, dtype=np.float64)
            if rcpp["local_sz_active"] is not None:
                sz_act_arr = np.asarray(rcpp["local_sz_active"], dtype=np.float64)
                for ai, si in enumerate(act_sites):
                    local_sz[si] = sz_act_arr[ai]
                sz_sum_err = abs(float(np.sum(local_sz)) - 0.5 * float(two_sz))
            else:
                if n_act > 0:
                    avg_sz = (0.5 * float(two_sz)) / float(n_act)
                    for si in act_sites:
                        local_sz[si] = avg_sz
                sz_sum_err = 0.0

            szz_k_point: float | None = None
            szz_stripe_max: float | None = None
            szz_mat_out: np.ndarray | None = None
            if want_szz and rcpp["szz_matrix_active"] is not None:
                szz_act_arr = np.asarray(rcpp["szz_matrix_active"], dtype=np.float64)
                szz_full = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
                ix = np.asarray(act_sites, dtype=np.int64)
                szz_full[np.ix_(ix, ix)] = szz_act_arr
                szz_mat_out = szz_full
                szz_k_point, szz_stripe_max = self._evaluate_szz_structure_factors(szz_full, local_sz)

            e_var_raw = float(rcpp["energy_variance"])
            out_cpp: Dict[str, Any] = {
                "energy": e0,
                "energy_per_spin": e0 / float(max(1, n_act)),
                "energy_variance": 0.0 if math.isnan(e_var_raw) else max(0.0, e_var_raw),
                "gap": intra_gap,
                "intra_sector_gap": intra_gap,
                "n_down": nd,
                "two_sz": two_sz,
                "sz_total": 0.5 * float(two_sz),
                "magnetization_m_over_msat": float(two_sz) / float(max(1, n_act)),
                "sector_dimension": dim_tot,
                "lowest_eigenvalues": evals.tolist(),
                "local_sz": local_sz.tolist(),
                "local_sz_sum_error": sz_sum_err,
                "szz_ordering_peak": szz_k_point,
                "szz_secondary_peak": szz_stripe_max,
                "backend": str(rcpp["backend"]),
                "lanczos_iterations": int(rcpp["lanczos_iterations"]),
                "elapsed_s": time.perf_counter() - t0,
            }
            if szz_mat_out is not None:
                out_cpp["szz_corr_matrix"] = szz_mat_out
            return out_cpp

        apply_h, meta = self._build_bipartite_u1_operator(
            nd,
            include_zeeman=include_zeeman,
            include_site_fields=include_site_fields,
            max_sector_dim=eff_max_dim,
        )
        dim = int(meta["dim"])
        dtype = meta["dtype"]

        if dim == 1:
            v1 = np.ones(1, dtype=dtype)
            e0 = float(np.real(apply_h(v1)[0]))
            evals = np.array([e0], dtype=np.float64)
            gs_vec = v1
        elif dim <= 128:
            h_dense = np.zeros((dim, dim), dtype=dtype)
            e_col = np.zeros(dim, dtype=dtype)
            for c in range(dim):
                e_col[c] = 1.0
                h_dense[:, c] = apply_h(e_col)
                e_col[c] = 0.0
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            ev, ec = np.linalg.eigh(h_dense)
            evals = np.asarray(ev[: min(dim, max(n_want, 8))], dtype=np.float64)
            gs_vec = ec[:, 0]
        else:
            evals, gs_vec = _lanczos_lowest_eigenpairs(
                apply_h,
                dim,
                dtype=dtype,
                k_eigs=n_want,
                max_iter=max_iter,
                tol=tol,
                seed=seed + 37 * nd,
            )

        e0 = float(evals[0])
        intra_gap = float(max(0.0, evals[1] - evals[0])) if (compute_gap and evals.size >= 2) else None

        # Site-resolved <S_i^z>
        local_sz = np.zeros(self.n_sites, dtype=np.float64)
        na = int(meta["n_a"])
        nb = int(meta["n_b"])
        act_sites: List[int] = meta["active_sites"]
        sz_act = np.zeros(n_act, dtype=np.float64)
        for ka in meta["ka_valid"]:
            kb = nd - ka
            sl, da, db = meta["ka_to_slice"][ka]
            p_prob = np.abs(gs_vec[sl : sl + da * db].reshape(da, db)) ** 2
            if na > 0:
                w_a = np.sum(p_prob, axis=1)
                sz_act[:na] += w_a @ meta["sz_a_mat"][ka]
            if nb > 0:
                w_b = np.sum(p_prob, axis=0)
                sz_act[na:] += w_b @ meta["sz_b_mat"][kb]
        for a_i, s_orig in enumerate(act_sites):
            local_sz[s_orig] = sz_act[a_i]

        # Longitudinal <S_i^z S_j^z> matrix & structure factors S^{zz}(q) when requested and tractable
        szz_k_point: float | None = None
        szz_stripe_max: float | None = None
        szz_mat_out: np.ndarray | None = None
        if compute_correlations and dim <= 300_000:
            szz_act = np.zeros((n_act, n_act), dtype=np.float64)
            for ka in meta["ka_valid"]:
                kb = nd - ka
                sl, da, db = meta["ka_to_slice"][ka]
                p_prob = np.abs(gs_vec[sl : sl + da * db].reshape(da, db)) ** 2
                sza = meta["sz_a_mat"][ka]
                szb = meta["sz_b_mat"][kb]
                if na > 0:
                    w_a = np.sum(p_prob, axis=1)
                    szz_act[:na, :na] += (sza * w_a[:, None]).T @ sza
                if nb > 0:
                    w_b = np.sum(p_prob, axis=0)
                    szz_act[na:, na:] += (szb * w_b[:, None]).T @ szb
                if na > 0 and nb > 0:
                    cross_ab = sza.T @ p_prob @ szb
                    szz_act[:na, na:] += cross_ab
                    szz_act[na:, :na] += cross_ab.T
            szz_full = np.zeros((self.n_sites, self.n_sites), dtype=np.float64)
            for ai, si in enumerate(act_sites):
                for aj, sj in enumerate(act_sites):
                    szz_full[si, sj] = szz_act[ai, aj]
            szz_mat_out = szz_full
            szz_k_point, szz_stripe_max = self._evaluate_szz_structure_factors(szz_full, local_sz)

        dimer_res_norm: float | None = None
        if evaluate_dimer_product_residual and self.family == "shastry_sutherland_2d" and nd == len(self._complete_dimers()):
            # Construct exact dimer singlet product |Psi_SS> inside this bipartite sector
            psi_ss = np.zeros(dim, dtype=dtype)
            mask_a_low = (1 << na) - 1
            amp_ss = (1.0 / math.sqrt(2.0)) ** nd
            terms_ss: List[Tuple[int, float]] = [(0, amp_ss)]
            s2a = meta["site_to_act"]
            for u_d, v_d in self._complete_dimers():
                au_d, av_d = s2a[u_d], s2a[v_d]
                nxt_ss: List[Tuple[int, float]] = []
                for m_prev, c_prev in terms_ss:
                    # (|up_u dn_v> - |dn_u up_v>) = (|0_u 1_v> - |1_u 0_v>)
                    nxt_ss.append((m_prev | (1 << av_d), +c_prev))
                    nxt_ss.append((m_prev | (1 << au_d), -c_prev))
                terms_ss = nxt_ss
            for f_mask, c_val in terms_ss:
                ma = f_mask & mask_a_low
                mb = f_mask >> na
                ka = int(ma.bit_count())
                sl, _, db = meta["ka_to_slice"][ka]
                ra = int(meta["inv_a"][ka][ma])
                rb = int(meta["inv_b"][nd - ka][mb])
                psi_ss[sl + ra * db + rb] += c_val
            h_ss = apply_h(psi_ss)
            e_ss = float(np.real(np.vdot(psi_ss, h_ss)))
            dimer_res_norm = float(np.linalg.norm(h_ss - e_ss * psi_ss))

        h_psi0 = apply_h(gs_vec)
        e_var = float(np.real(np.vdot(h_psi0 - e0 * gs_vec, h_psi0 - e0 * gs_vec)))
        two_sz = int(meta["two_sz"])

        out: Dict[str, Any] = {
            "energy": e0,
            "energy_per_spin": e0 / float(max(1, n_act)),
            "energy_variance": max(0.0, e_var),
            "gap": intra_gap,
            "intra_sector_gap": intra_gap,
            "n_down": nd,
            "two_sz": two_sz,
            "sz_total": 0.5 * float(two_sz),
            "magnetization_m_over_msat": float(two_sz) / float(max(1, n_act)),
            "sector_dimension": dim,
            "lowest_eigenvalues": evals.tolist(),
            "local_sz": local_sz.tolist(),
            "local_sz_sum_error": abs(float(np.sum(local_sz)) - 0.5 * float(two_sz)),
            "szz_ordering_peak": szz_k_point,
            "szz_secondary_peak": szz_stripe_max,
            "elapsed_s": time.perf_counter() - t0,
        }
        if szz_mat_out is not None:
            out["szz_corr_matrix"] = szz_mat_out
        if dimer_res_norm is not None:
            out["dimer_singlet_eigenstate_residual_norm"] = dimer_res_norm
        return out

    def exact_ground_ed_across_sectors(
        self,
        *,
        compute_gap: bool = True,
        seed: int = 42,
        use_cpp: bool = True,
    ) -> Dict[str, Any]:
        """
        Finds the global ground state across all `U(1)_{S^z}` sectors at the current axial field
        `B_z` (when `self.u1_sz_conserved` holds and `max_sector_dim <= MAX_PLATEAU_SECTOR_ED_DIM`).
        """
        t0 = time.perf_counter()
        vac_set = set(self.vacancy_sites)
        act_sites = [s for s in range(self.n_sites) if s not in vac_set]
        n_act = len(act_sites)
        bz_eff = float(self.eff_field[2])
        # At B_z == 0, pinning_field == 0, and local_hz == 0, E_0(-S^z) == E_0(+S^z) (including with D_z),
        # so scanning n_down = 0 .. n_act // 2 covers every distinct E_0(|S^z|). Any site-dependent z field
        # breaks S^z -> -S^z and requires scanning all n_down = 0 .. n_act without doubling levels.
        has_local_hz = any(abs(float(self.local_hz[s])) > 1.0e-15 for s in act_sites)
        symmetric_sz = (
            abs(bz_eff) <= 1.0e-15
            and abs(self.pinning_field) <= 1.0e-15
            and not has_local_hz
        )
        nd_range = range(0, n_act // 2 + 1) if symmetric_sz else range(0, n_act + 1)

        best_res: Dict[str, Any] | None = None
        all_e: List[float] = []
        for nd in nd_range:
            stm_check_stopped()
            r_nd = self.exact_u1_sector_ed(
                n_down=nd,
                include_zeeman=True,
                compute_gap=compute_gap,
                compute_correlations=False,
                seed=seed,
                use_cpp=use_cpp,
            )
            e_nd = float(r_nd["energy"])
            dim_nd = int(r_nd.get("sector_dimension", 0))
            intra_g_nd = r_nd.get("intra_sector_gap")
            all_e.append(e_nd)
            if compute_gap and dim_nd > 1 and intra_g_nd is not None:
                all_e.append(e_nd + float(intra_g_nd))
            if symmetric_sz and (2 * nd != n_act):
                # Spin-flipped partner sector `-S^z` has identical spectrum!
                all_e.append(e_nd)
                if compute_gap and dim_nd > 1 and intra_g_nd is not None:
                    all_e.append(e_nd + float(intra_g_nd))
            if best_res is None:
                best_res = r_nd
            else:
                best_e_cur = float(best_res["energy"])
                cmp_scale = max(1.0e-15, abs(e_nd), abs(best_e_cur))
                if e_nd < best_e_cur - 1.0e-12 * cmp_scale:
                    best_res = r_nd

        assert best_res is not None
        # Re-evaluate correlations only on the winning ground-state sector!
        win = self.exact_u1_sector_ed(
            n_down=int(best_res["n_down"]),
            include_zeeman=True,
            compute_gap=compute_gap,
            compute_correlations=True,
            seed=seed,
            use_cpp=use_cpp,
        )
        all_e_sorted = sorted(all_e)
        global_gap = float(max(0.0, all_e_sorted[1] - all_e_sorted[0])) if (compute_gap and len(all_e_sorted) >= 2) else None
        e_scale_est = max(1.0e-15, max((abs(v) for v in all_e_sorted), default=1.0))
        win["gap"] = global_gap
        win["ground_state_degenerate"] = bool(global_gap is not None and global_gap < 1.0e-8 * e_scale_est)
        win["szz_corr_matrix"] = None  # keep run_experiment JSON payload compact
        win["elapsed_s"] = time.perf_counter() - t0
        return win


def _lanczos_lowest_eigenpairs(
    apply_h: Callable[[np.ndarray], np.ndarray],
    dim: int,
    *,
    dtype: Any = np.float64,
    k_eigs: int = 1,
    max_iter: int = 180,
    tol: float = 1.0e-12,
    seed: int = 42,
    orthogonal_to: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Full-reorthogonalized Lanczos solver returning `(lowest_evals, ground_eigenvector)`.

    One start vector finds one state of a degenerate level, so for `k_eigs >= 2` a second run in the space orthogonal to the
    ground state supplies the second level (the same energy when the ground state is degenerate).
    """
    rng = np.random.default_rng(seed)
    if dtype == np.complex128:
        v0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    else:
        v0 = rng.normal(size=dim)
    v0 = np.asarray(v0, dtype=dtype)
    fixed: List[np.ndarray] = [] if orthogonal_to is None else [np.asarray(orthogonal_to, dtype=dtype)]
    for fv in fixed + fixed:
        v0 = v0 - np.vdot(fv, v0) * fv
    v0 /= float(np.linalg.norm(v0))

    n_steps = min(int(max_iter), dim - len(fixed))
    basis: List[np.ndarray] = [v0]
    alphas: List[float] = []
    betas: List[float] = []

    w = apply_h(v0)
    a0 = float(np.real(np.vdot(v0, w)))
    alphas.append(a0)
    w = w - a0 * v0

    prev_e0: float | None = None
    for step in range(1, n_steps):
        b_val = float(np.linalg.norm(w))
        if b_val < 1.0e-14:
            break
        v_nxt = w / b_val
        # Two-pass classical Gram-Schmidt against Krylov basis
        for _ in range(2):
            for bv in fixed + basis:
                v_nxt = v_nxt - np.vdot(bv, v_nxt) * bv
        nrm = float(np.linalg.norm(v_nxt))
        if nrm < 1.0e-13:
            break
        v_nxt /= nrm
        betas.append(b_val)
        basis.append(v_nxt)
        w = apply_h(v_nxt) - b_val * basis[-2]
        ak = float(np.real(np.vdot(v_nxt, w)))
        alphas.append(ak)
        w = w - ak * v_nxt

        if step >= max(16, 2 * k_eigs) and step % 8 == 0:
            t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
            if betas:
                b_arr = np.asarray(betas, dtype=np.float64)
                t_mat += np.diag(b_arr, 1) + np.diag(b_arr, -1)
            ev_chk = np.linalg.eigvalsh(t_mat)
            if prev_e0 is not None and abs(float(ev_chk[0]) - prev_e0) < tol:
                if k_eigs <= 1 or (ev_chk.size >= 2 and step >= 36):
                    break
            prev_e0 = float(ev_chk[0])

    m_k = len(alphas)
    if m_k == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(dim, dtype=dtype)
    t_tri = np.diag(np.asarray(alphas, dtype=np.float64))
    if betas:
        b_arr = np.asarray(betas, dtype=np.float64)
        t_tri += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    ev, ec = np.linalg.eigh(t_tri)
    c0 = ec[:, 0]
    gs = np.zeros(dim, dtype=dtype)
    for idx_b, coeff in enumerate(c0):
        if abs(float(coeff)) > 1.0e-16:
            gs += coeff * basis[idx_b]
    gs /= max(1.0e-15, float(np.linalg.norm(gs)))
    lowest = np.asarray(ev[: min(m_k, max(k_eigs, 4))], dtype=np.float64)
    if k_eigs >= 2 and orthogonal_to is None and dim >= 2:
        second, _ = _lanczos_lowest_eigenpairs(
            apply_h, dim, dtype=dtype, k_eigs=1, max_iter=max_iter, tol=tol, seed=seed + 1009, orthogonal_to=gs
        )
        lowest = np.concatenate((lowest[:1], second[: max(k_eigs, 4) - 1]))
        lowest[1:] = np.maximum(lowest[1:], lowest[0])
    return lowest, gs


# ============================================================================
# 2. Oshikawa-Yamanaka-Affleck (OYA) & Cluster Commensurability Audit
# ============================================================================


def audit_plateau_commensurability(
    model_or_spec: Any,
    magnetization_fraction: Tuple[int, int] | Fraction | str | float = (1, 3),
) -> Dict[str, Any]:
    """
    Audits the Oshikawa-Yamanaka-Affleck (OYA) commensurability condition
    `V_mag * (S - <S^z>) in Z` (`S = 1/2`) and finite-cluster supercell tiling compatibility
    for a target rational magnetization `m / m_sat = p / q` (`0 <= p / q <= 1`).
    """
    mod = (
        model_or_spec
        if isinstance(model_or_spec, FrustratedSpin2DModel)
        else model_or_spec.to_frustrated_2d_model()
    )
    if isinstance(magnetization_fraction, tuple):
        frac = Fraction(int(magnetization_fraction[0]), int(magnetization_fraction[1]))
    elif isinstance(magnetization_fraction, Fraction):
        frac = magnetization_fraction
    elif isinstance(magnetization_fraction, str):
        frac = Fraction(magnetization_fraction)
    else:
        frac = Fraction(float(magnetization_fraction)).limit_denominator(72)

    if frac < 0 or frac > 1:
        raise ValueError(f"Normalized magnetization fraction m / m_sat = {frac} must lie in [0, 1].")

    # S - <S^z> = (1/2) * (1 - p/q)
    magnon_density_per_site = Fraction(1, 2) * (1 - frac)
    p_geo = mod.crystallographic_sites_per_cell
    cell_filling = p_geo * magnon_density_per_site  # = V_cryst * (S - <S^z>)
    min_k_ssb = int(cell_filling.denominator)  # minimal translational supercell factor k_SSB >= 1
    min_magnetic_unit_cell_spins = p_geo * min_k_ssb

    n_act = mod.n_sites - len(mod.vacancy_sites)
    # Exact sector realizations require N_down = N_active * magnon_density_per_site to be an integer!
    n_down_exact_frac = n_act * magnon_density_per_site
    sector_exists_on_cluster = (n_down_exact_frac.denominator == 1)
    n_down_target = int(n_down_exact_frac.numerator) if sector_exists_on_cluster else None

    warnings: List[str] = []
    geometry_commensurate = bool(sector_exists_on_cluster)

    if not sector_exists_on_cluster:
        warnings.append(
            f"Target plateau m/m_sat = {frac} requires N_down = {n_act} * {magnon_density_per_site} = {float(n_down_exact_frac):.3f}, "
            f"which is not an integer on this N_active = {n_act} cluster."
        )

    if mod.family in ("triangular_2d", "kagome_2d") and (min_k_ssb % 3 == 0 or frac == Fraction(1, 3)):
        k_comm = mod.is_k_point_three_sublattice_commensurate()
        if not k_comm:
            if mod.family == "triangular_2d" or min_k_ssb % 3 == 0:
                geometry_commensurate = False
            warnings.append(
                f"3-sublattice sqrt(3) x sqrt(3) order (K = (4*pi/3, 0)) is frustrated by periodic lengths "
                f"(l1={mod.l1}, bc_x={mod.bc_x}; l2={mod.l2}, bc_y={mod.bc_y}): periodic axes must be multiples of 3 "
                "(or use cluster_preset='bernu_12' / 'bernu_21' on triangular_2d, or 3x3 on kagome_2d)."
            )

    if mod.family == "shastry_sutherland_2d" and min_k_ssb > 1:
        n_cryst_cells = mod.l1 * mod.l2
        if n_cryst_cells % min_k_ssb != 0:
            geometry_commensurate = False
            warnings.append(
                f"Shastry-Sutherland m/m_sat = {frac} requires a k_SSB = {min_k_ssb} crystallographic supercell "
                f"({min_magnetic_unit_cell_spins} spins = {min_magnetic_unit_cell_spins // 2} dimers), which does not "
                f"tile l1 * l2 = {mod.l1} * {mod.l2} = {n_cryst_cells} cells."
            )

    if min_k_ssb > 1 and n_act >= 9 and min_magnetic_unit_cell_spins >= n_act:
        geometry_commensurate = False
        warnings.append(
            f"OYA minimal magnetic unit cell ({min_magnetic_unit_cell_spins} spins, k_SSB = {min_k_ssb}) "
            f"equals or exceeds the entire N_active = {n_act} cluster (<= 1 supercell copy; 1/N finite-size step)."
        )

    if mod.has_periodic_wrap_multiedges:
        warnings.append(
            f"Short periodic axis on {mod.geometry_tag} produces wrap-around multi-edges; use periodic lengths >= 3 "
            "(or >= 2 dimer cells on shastry_sutherland_2d) for quantitative plateau widths."
        )
    elif mod.has_short_periodic_wrap:
        warnings.append(
            f"Short periodic axis (< 3 cells) on {mod.geometry_tag} wraps 6-site hexagons across the periodic seam "
            "(e.g. shifting localized-magnon packing from 7/9 to 2/3 on 3x2 Kagome); use 3x3 (N=27) or cluster_preset='kagome_36' (N=36)."
        )

    return {
        "family": mod.family,
        "geometry_tag": mod.geometry_tag,
        "n_active_spins": n_act,
        "target_m_over_msat": str(frac),
        "target_m_over_msat_float": float(frac),
        "magnon_density_per_site": str(magnon_density_per_site),
        "crystallographic_sites_per_cell": p_geo,
        "oya_filling_per_cryst_cell": str(cell_filling),
        "oya_requires_translational_ssb_or_topo_degeneracy": bool(min_k_ssb > 1),
        "oya_min_supercell_factor_k_ssb": min_k_ssb,
        "oya_min_magnetic_unit_cell_spins": min_magnetic_unit_cell_spins,
        "sector_exists_on_cluster": sector_exists_on_cluster,
        "target_n_down": n_down_target,
        "commensurate_on_cluster": geometry_commensurate,
        "warnings": warnings,
    }


# ============================================================================
# 3. Exact U(1)_{S^z} Convex-Hull Magnetization Plateau & Finite-T Solver
# ============================================================================


@dataclass
class MagnetizationPlateauResult:
    """Result of an exact `U(1)_{S^z}` convex-hull (or field-scan) magnetization plateau calculation."""

    family: str
    geometry_tag: str
    n_sites: int
    n_active: int
    method: str
    is_exact_zero_t: bool
    energy_unit: str
    g_zz: float
    saturation_field_h: float
    saturation_field_tesla: float | None
    sectors: List[Dict[str, Any]]
    convex_hull_steps: List[Dict[str, Any]]
    candidate_plateaus: List[Dict[str, Any]]
    metamagnetic_jumps: List[Dict[str, Any]]
    field_grid_h: np.ndarray
    magnetization_zero_t: np.ndarray
    temperatures_K: np.ndarray | None
    magnetization_finite_t: np.ndarray | None  # shape (n_T, n_H), normalized m / m_sat
    differential_susceptibility_finite_t: np.ndarray | None  # d(m / m_sat) / dh
    guardrail_warnings: List[str] = field(default_factory=list)
    analytical_benchmarks: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    field_unit: str = "J"
    field_grid_tesla: np.ndarray | None = None
    field_grid: np.ndarray | None = None
    j_scale_meV: float | None = None
    j_scale_K: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        fg_primary = self.field_grid if self.field_grid is not None else self.field_grid_h
        return {
            "family": self.family,
            "geometry_tag": self.geometry_tag,
            "n_sites": self.n_sites,
            "n_active": self.n_active,
            "method": self.method,
            "is_exact_zero_t": self.is_exact_zero_t,
            "energy_unit": self.energy_unit,
            "field_unit": self.field_unit,
            "j_scale_meV": self.j_scale_meV,
            "j_scale_K": self.j_scale_K,
            "g_zz": self.g_zz,
            "saturation_field_h": self.saturation_field_h,
            "saturation_field_tesla": self.saturation_field_tesla,
            "sectors": self.sectors,
            "convex_hull_steps": self.convex_hull_steps,
            "candidate_plateaus": self.candidate_plateaus,
            "metamagnetic_jumps": self.metamagnetic_jumps,
            "field_grid": fg_primary.tolist(),
            "field_grid_h": self.field_grid_h.tolist(),
            "field_grid_tesla": (
                None if self.field_grid_tesla is None else self.field_grid_tesla.tolist()
            ),
            "magnetization_zero_t": self.magnetization_zero_t.tolist(),
            "temperatures_K": None if self.temperatures_K is None else self.temperatures_K.tolist(),
            "magnetization_finite_t": (
                None if self.magnetization_finite_t is None else self.magnetization_finite_t.tolist()
            ),
            "differential_susceptibility_finite_t": (
                None
                if self.differential_susceptibility_finite_t is None
                else self.differential_susceptibility_finite_t.tolist()
            ),
            "guardrail_warnings": list(self.guardrail_warnings),
            "analytical_benchmarks": dict(self.analytical_benchmarks),
            "elapsed_s": round(self.elapsed_s, 6),
        }


def _spins_in_a_field_along_z(model: FrustratedSpin2DModel, g_tensor: np.ndarray, pinning_field: float | None = None) -> Tuple[float, np.ndarray]:
    """
    g factor and direction of the spins that a field along +z polarizes: it acts on `sum_b g_zb S_b`, the z row of the g tensor.
    The sectors of S^z are solved for spins along +z. They hold for -z if the model without the field is invariant under time
    reversal (no field of its own), and for any other direction if its exchange is isotropic as well.
    """
    row = np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)[2]
    size = float(np.linalg.norm(row))
    if size == 0.0:
        return 0.0, np.array([0.0, 0.0, 1.0])
    left = np.setdiff1d(np.arange(model.n_sites), np.asarray(model.vacancy_sites, dtype=np.int64))
    pin = float(model.pinning_field if pinning_field is None else pinning_field)
    own_field = abs(pin) > 1.0e-14 or bool(np.any(np.abs(np.column_stack([model.local_hxy, model.local_hz])[left]) > 1.0e-14))
    along_z = not np.any(np.abs(row[:2]) > 1.0e-12 * size)
    bonds = [b for b in model.bonds if b.u in left and b.v in left]
    isotropic = all(abs(b.j_xy - b.j_z) <= 1.0e-12 * abs(b.j_xy) and not np.any(np.abs(b.dm_vec) > 1.0e-14) for b in bonds) and not np.any(np.abs(model.Dm) > 1.0e-14)
    if (row[2] < 0.0 or not along_z) and (own_field or not (along_z or isotropic)):
        from .sectors import SectorConservationError

        raise SectorConservationError(
            f"The z row of the g tensor is {[float(x) for x in row]}: a field along z acts on the spins along this direction, not along +z. The "
            "sectors of S^z give this only without local or pinning fields and, for a direction other than -z, with isotropic exchange. "
            "Use scan_field_magnetization(spec, fields_h=..., solver='ed' or 'mps')."
        )
    return (float(row[2]) if along_z else size), row / size


def solve_magnetization_plateaus(
    spec_or_model: Any,
    *,
    min_m_over_msat: float = 0.0,
    max_n_down: int | None = None,
    field_grid_h: Sequence[float] | np.ndarray | None = None,
    field_grid_tesla: Sequence[float] | np.ndarray | None = None,
    temperatures_K: Sequence[float] | None = None,
    energy_unit: str | None = None,
    field_unit: str = "J",
    j_coupling_value: float | None = None,
    j_coupling_unit: str = "meV",
    g_zz: float | None = None,
    plateau_enhancement_threshold: float = 1.55,
    min_ordering_peak: float = 0.45,
    collinear_tol: float = 1.0e-9,
    max_sector_dim: int | None = None,
    compute_correlations_on_hull: bool = True,
    use_cpp: bool = True,
    seed: int = 42,
) -> MagnetizationPlateauResult:
    """
    Computes the zero-temperature magnetization curve `M(H)`, critical fields `(h_c1, h_c2)`,
    OYA-audited candidate plateaus, 1st-order metamagnetic / localized-magnon jumps, and optional
    finite-temperature `M(H, T)` & `dM/dH(H, T)` via a single `U(1)_{S^z}` multi-sector pass
    plus exact lower convex-hull Legendre transformation:

        E_GS(h) = min_{S^z} [ E_0(S^z) - h * S^z ],   h == g_zz * mu_B * B_z.

    `h` replaces a uniform field along z in the specification (`hz`, `B_cubic`); a field that differs from site
    to site (`local_fields`, vacancies, pinning) belongs to `E_0`. If the z row of the g tensor has in-plane entries,
    a field along z acts along another axis of the spins: `g_zz` is then the length of this row for an isotropic
    model, and an anisotropic one is refused.

    Supports both full `[0, 1]` magnetization curves (`N <= 20..22`) and high-field partial windows
    (`min_m_over_msat > 0` or `max_n_down` on `N = 24..36` clusters, e.g. `N = 27` or `N = 36`
    Kagome `m >= 5/9` / `7/9` plateaus!).

    `candidate_plateaus` is a finite-cluster heuristic: a step is kept if its width exceeds the mean
    finite-size step by `plateau_enhancement_threshold` (and `>= 1.60` once OYA-commensurate) and it shows
    Bragg order `>= min_ordering_peak`. These thresholds are empirical, set on the `bernu_12` triangular
    cluster (where they keep the 1/3 uud step, enhancement > 1.5, and drop the m = 2/3 step at 1.37); they
    are not derived, so a candidate is not a thermodynamic proof of a plateau.
    """
    t0 = time.perf_counter()
    sp_resolved: Any = None
    if isinstance(spec_or_model, FrustratedSpin2DModel):
        base_mod = spec_or_model
    else:
        from .lab import SpinModelSpec

        sp = SpinModelSpec.of(spec_or_model)
        sp_resolved = sp
        if sp.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d", "custom_spin_lattice"):
            base_mod = sp.to_frustrated_2d_model()
        elif sp.family == "heisenberg_xyz_chain":
            # Allow 1D XXZ chain cross-checks through the same U(1) Legendre engine
            jx = float(sp.J if sp.Jx is None else sp.Jx)
            jy = float(sp.J if sp.Jy is None else sp.Jy)
            jz = float(sp.J if sp.Jz is None else sp.Jz)
            if abs(jx - jy) > 1.0e-14:
                from .sectors import SectorConservationError

                raise SectorConservationError(
                    f"Refusing U(1)_Sz plateau solver on XYZ chain: Jx={jx} != Jy={jy} breaks [H, S_tot^z] = 0."
                )
            p_full = int(sp.resolved_n_sites())
            vac_tup = tuple(int(v) for v in (sp.vacancy_sites or ()))
            if p_full - len(set(vac_tup)) < 2:
                raise ValueError("heisenberg_xyz_chain requires P >= 2 active spins")
            base_mod = _build_1d_chain_as_2d_graph(
                p_full,
                periodic=(sp.bc_x == "periodic" and p_full > 2),
                j_xy=jx,
                j_z=jz,
                dm=sp.Dm,
                B_field=sp.resolved_b_cubic(),
                g_tensor=sp.resolved_g_tensor(),
                mu_b=sp.mu_b,
                vacancy_sites=vac_tup,
                pinning_field=sp.pinning_field,
                pinning_sublattice=sp.pinning_sublattice,
            )
        else:
            raise ValueError(
                f"solve_magnetization_plateaus expects 'triangular_2d', 'kagome_2d', 'shastry_sutherland_2d', "
                f"'custom_spin_lattice', or U(1) 'heisenberg_xyz_chain' (got {sp.family!r})."
            )

        # Honor metadata local_fields on any SpinModelSpec (refusing non-z components that break U(1)_Sz)
        if isinstance(sp.metadata, Mapping) and sp.metadata.get("local_fields") is not None:
            lf_arr = np.asarray(sp.metadata["local_fields"], dtype=np.float64).reshape(base_mod.n_sites, 3)
            vac_chk = set(base_mod.vacancy_sites)
            act_chk = [s for s in range(base_mod.n_sites) if s not in vac_chk]
            if not (sp.is_custom_spin_lattice or sp.is_frustrated_2d_spin):
                base_mod.local_hz = base_mod.local_hz.copy() + lf_arr[:, 2]
                base_mod.local_hxy[act_chk] += lf_arr[act_chk, :2]

    energy_unit = coupling_unit(base_mod if sp_resolved is None else sp_resolved, energy_unit)

    if not base_mod.u1_sz_conserved_zero_field:
        from .sectors import SectorConservationError

        cause = "transverse local_fields (x or y) break" if np.any(base_mod.local_hxy) else f"in-plane Dzyaloshinskii-Moriya Dm = {base_mod.Dm} breaks"
        raise SectorConservationError(
            f"Refusing U(1)_{{S^z}} convex-hull plateau solver on {base_mod.family}: {cause} [H_0, S_tot^z] = 0. "
            "Use scan_field_magnetization(spec, fields_h=..., solver='ed' or 'mps')."
        )
    if abs(float(base_mod.eff_field[0])) > 1.0e-14 or abs(float(base_mod.eff_field[1])) > 1.0e-14:
        from .sectors import SectorConservationError

        raise SectorConservationError(
            f"Refusing U(1)_{{S^z}} convex-hull plateau solver on {base_mod.family}: "
            f"transverse field eff_B_xy = ({base_mod.eff_field[0]:.3e}, {base_mod.eff_field[1]:.3e}) breaks [H, S_tot^z] = 0. "
            "Use scan_field_magnetization(spec, fields_h=..., solver='ed' or 'mps')."
        )
    if g_zz is None:
        g_zz = _spins_in_a_field_along_z(base_mod, (base_mod if sp_resolved is None else sp_resolved).moment_g_tensor())[0]

    with scoped_solver_run(action="solve_magnetization_plateaus", family=base_mod.family, solver="u1_convex_hull"):
        eff_max_dim = _resolve_max_sector_dim(max_sector_dim, use_cpp=use_cpp)
        n_act = base_mod.n_sites - len(base_mod.vacancy_sites)
        if max_n_down is not None:
            nd_cap = min(n_act // 2, int(max_n_down))
        else:
            m_floor = max(0.0, min(1.0, float(min_m_over_msat)))
            nd_cap = min(n_act // 2, int(math.floor(0.5 * float(n_act) * (1.0 - m_floor) + 1.0e-12)))

        # Verify sector dimension wall upfront
        worst_dim = max(int(math.comb(n_act, nd)) for nd in range(0, nd_cap + 1))
        if worst_dim > eff_max_dim:
            from .lab import SolverRefusalError

            msg = (
                f"Requested U(1)_Sz sector range n_down = 0..{nd_cap} on N_active = {n_act} reaches "
                f"dim = {worst_dim:,} > max_sector_dim = {eff_max_dim:,}; set min_m_over_msat > 0 "
                "(or max_n_down) to focus on high-field plateaus, or use scan_field_magnetization(..., solver='mps')."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "u1_convex_hull_exact_ed",
                    "eligible": False,
                    "n_active": n_act,
                    "max_requested_sector_dim": worst_dim,
                    "max_sector_dim_limit": eff_max_dim,
                    "reason": msg,
                    "recommended_alternatives": [
                        "solve_magnetization_plateaus(..., min_m_over_msat=0.5)",
                        "scan_field_magnetization(..., solver='mps')",
                    ],
                },
            )

        warnings_list: List[str] = [
            f"Finite-cluster staircase (N_active = {n_act}): distinguish genuine thermodynamic plateaus from 1/N finite-size steps by checking OYA commensurability, width enhancement ratio, S^zz(Q) Bragg peaks, and multi-size scaling."
        ]
        if abs(float(base_mod.eff_field[2])) > 1.0e-14:
            warnings_list.append(
                f"The uniform field of the model (g mu_B B_z = {float(base_mod.eff_field[2]):.6g}) is not used: "
                "the scanned field h replaces it."
            )
        if base_mod.has_periodic_wrap_multiedges:
            warnings_list.append(
                f"Cluster {base_mod.geometry_tag} has short periodic wrap-around multi-edges; use periodic lengths >= 3 for quantitative critical fields."
            )
        elif base_mod.has_short_periodic_wrap:
            warnings_list.append(
                f"Cluster {base_mod.geometry_tag} has a short periodic axis (< 3 cells), wrapping 6-site hexagons across the boundary (e.g. producing a finite-size 2/3 step on 3x2 Kagome instead of the 2D thermodynamic 1/9, 1/3, 5/9, 7/9 series; prefer 3x3 [N=27] or cluster_preset='kagome_36' [N=36])."
            )
        if nd_cap < n_act // 2:
            m_min_cov = float(n_act - 2 * nd_cap) / float(n_act)
            win_msg = (
                f"Partial high-field sector window evaluated (n_down = 0..{nd_cap}, covering m/m_sat in [{m_min_cov:.4f}, 1.0000]); "
                "the lowest included sector's lower critical field h_c1 is bounded only within the scanned window."
            )
            warnings_list.append(win_msg)
            warnings.warn(win_msg, UserWarning, stacklevel=2)

        vac_set_mod = set(base_mod.vacancy_sites)
        act_sites_mod = [s for s in range(base_mod.n_sites) if s not in vac_set_mod]
        has_static_site_hz = (
            abs(float(base_mod.pinning_field)) > 1.0e-15
            or any(abs(float(base_mod.local_hz[s])) > 1.0e-15 for s in act_sites_mod)
        )

        # Evaluate E_0(S^z) across n_down = nd_cap, nd_cap - 1, ..., 0 (so S^z increases strictly!)
        # For finite-T M(H, T), never average over a truncated sector subset: evaluate all S^z sectors
        # when tractable (<= 4,096 under a partial window, <= 65,536 on a full [0, 1] scan), else skip with warning.
        ft_dim_cap = 4_096 if (nd_cap < n_act // 2) else 65_536
        need_full_spectrum = (
            temperatures_K is not None
            and len(temperatures_K) > 0
            and (1 << n_act) <= ft_dim_cap
        )
        sector_records: List[Dict[str, Any]] = []
        neg_sector_records: List[Dict[str, Any]] = []
        full_eigs_by_two_sz: Dict[int, np.ndarray] = {}

        def _eval_full_sector_eigs(nd_val: int) -> None:
            apply_h0, meta0 = base_mod._build_bipartite_u1_operator(
                nd_val,
                include_zeeman=False,
                include_site_fields=True,
                max_sector_dim=eff_max_dim,
            )
            d0 = int(meta0["dim"])
            dt0 = meta0["dtype"]
            hd = np.zeros((d0, d0), dtype=dt0)
            ecol = np.zeros(d0, dtype=dt0)
            for c_i in range(d0):
                ecol[c_i] = 1.0
                hd[:, c_i] = apply_h0(ecol)
                ecol[c_i] = 0.0
            hd = 0.5 * (hd + hd.conj().T)
            ev_all = np.linalg.eigvalsh(hd)
            full_eigs_by_two_sz[int(meta0["two_sz"])] = np.asarray(ev_all, dtype=np.float64)

        for nd in range(nd_cap, -1, -1):
            stm_check_stopped()
            if need_full_spectrum:
                _eval_full_sector_eigs(nd)

            dim_nd = int(math.comb(n_act, nd))
            r_sec = base_mod.exact_u1_sector_ed(
                n_down=nd,
                include_zeeman=False,
                include_site_fields=True,
                compute_gap=False,
                compute_correlations=False,
                compute_local_sz=False,
                compute_variance=False,
                k_lowest=2 if dim_nd <= 65_536 else 1,
                seed=seed,
                max_sector_dim=eff_max_dim,
                use_cpp=use_cpp,
            )
            ev_low = r_sec["lowest_eigenvalues"]
            intra_g = float(ev_low[1] - ev_low[0]) if len(ev_low) >= 2 else 0.0
            sector_records.append(
                {
                    "n_down": int(nd),
                    "two_sz": int(r_sec["two_sz"]),
                    "sz": float(r_sec["sz_total"]),
                    "m_over_msat": float(r_sec["magnetization_m_over_msat"]),
                    "dim": int(r_sec["sector_dimension"]),
                    "energy_zero_field": float(r_sec["energy"]),
                    "energy_per_spin_zero_field": float(r_sec["energy_per_spin"]),
                    "intra_sector_gap": intra_g,
                }
            )

        # Complete un-scanned sectors needed for exact finite-T partition sums and/or exact global saturation_field_h!
        if need_full_spectrum:
            extra_ft_hi = n_act if has_static_site_hz else (n_act // 2)
            for nd_extra in range(nd_cap + 1, extra_ft_hi + 1):
                stm_check_stopped()
                _eval_full_sector_eigs(nd_extra)

        # When a partial sector window (nd_cap < n_act // 2) is requested on a tractable cluster
        # (comb(n_act, n_act // 2) <= min(eff_max_dim, 65_536)), also evaluate the remaining sector ground-state
        # energies so saturation_field_h and M(h) reflect the exact global lower convex hull rather than an
        # artificial chord to the partial-window boundary nd_cap.
        global_extra_pos: List[Dict[str, Any]] = []
        can_complete_global_hull = (
            nd_cap < n_act // 2
            and int(math.comb(n_act, n_act // 2)) <= min(int(eff_max_dim), 65_536)
        )
        if can_complete_global_hull:
            for nd_g in range(n_act // 2, nd_cap, -1):
                stm_check_stopped()
                tsz_g = n_act - 2 * nd_g
                if tsz_g in full_eigs_by_two_sz:
                    ev_g = full_eigs_by_two_sz[tsz_g]
                    e0_g = float(ev_g[0])
                    ig_g = float(ev_g[1] - ev_g[0]) if ev_g.size >= 2 else 0.0
                    dim_g = int(ev_g.size)
                else:
                    dim_g = int(math.comb(n_act, nd_g))
                    r_g = base_mod.exact_u1_sector_ed(
                        n_down=nd_g,
                        include_zeeman=False,
                        include_site_fields=True,
                        compute_gap=False,
                        compute_correlations=False,
                        compute_local_sz=False,
                        compute_variance=False,
                        k_lowest=1,
                        seed=seed,
                        max_sector_dim=eff_max_dim,
                        use_cpp=use_cpp,
                    )
                    e0_g = float(r_g["energy"])
                    ig_g = 0.0
                global_extra_pos.append(
                    {
                        "n_down": int(nd_g),
                        "two_sz": int(tsz_g),
                        "sz": 0.5 * float(tsz_g),
                        "m_over_msat": float(tsz_g) / float(max(1, n_act)),
                        "dim": int(dim_g),
                        "energy_zero_field": e0_g,
                        "energy_per_spin_zero_field": e0_g / float(max(1, n_act)),
                        "intra_sector_gap": ig_g,
                    }
                )

        if nd_cap == n_act // 2 or can_complete_global_hull:
            pos_all_records = global_extra_pos + sector_records
            if has_static_site_hz:
                # Static pinning_field / local_hz breaks E_0(-S^z) == E_0(+S^z); evaluate S^z < 0 sectors explicitly!
                for nd_neg in range(n_act, n_act // 2, -1):
                    stm_check_stopped()
                    tsz_neg = n_act - 2 * nd_neg
                    if tsz_neg in full_eigs_by_two_sz:
                        ev_neg = full_eigs_by_two_sz[tsz_neg]
                        e0_neg = float(ev_neg[0])
                        ig_neg = float(ev_neg[1] - ev_neg[0]) if ev_neg.size >= 2 else 0.0
                        dim_neg = int(ev_neg.size)
                    else:
                        dim_neg = int(math.comb(n_act, nd_neg))
                        r_neg = base_mod.exact_u1_sector_ed(
                            n_down=nd_neg,
                            include_zeeman=False,
                            include_site_fields=True,
                            compute_gap=False,
                            compute_correlations=False,
                            compute_local_sz=False,
                            compute_variance=False,
                            k_lowest=2 if (nd_cap == n_act // 2 and dim_neg <= 65_536) else 1,
                            seed=seed,
                            max_sector_dim=eff_max_dim,
                            use_cpp=use_cpp,
                        )
                        ev_low_n = r_neg["lowest_eigenvalues"]
                        e0_neg = float(r_neg["energy"])
                        ig_neg = float(ev_low_n[1] - ev_low_n[0]) if len(ev_low_n) >= 2 else 0.0
                    neg_sector_records.append(
                        {
                            "n_down": int(nd_neg),
                            "two_sz": int(tsz_neg),
                            "sz": 0.5 * float(tsz_neg),
                            "m_over_msat": float(tsz_neg) / float(max(1, n_act)),
                            "dim": int(dim_neg),
                            "energy_zero_field": e0_neg,
                            "energy_per_spin_zero_field": e0_neg / float(max(1, n_act)),
                            "intra_sector_gap": ig_neg,
                        }
                    )
            else:
                for rec in reversed(pos_all_records):
                    if int(rec["two_sz"]) > 0:
                        tsz_neg = -int(rec["two_sz"])
                        neg_sector_records.append(
                            {
                                "n_down": int(n_act - int(rec["n_down"])),
                                "two_sz": tsz_neg,
                                "sz": -float(rec["sz"]),
                                "m_over_msat": -float(rec["m_over_msat"]),
                                "dim": int(rec["dim"]),
                                "energy_zero_field": float(rec["energy_zero_field"]),
                                "energy_per_spin_zero_field": float(rec["energy_per_spin_zero_field"]),
                                "intra_sector_gap": float(rec["intra_sector_gap"]),
                            }
                        )

        has_global_hull = bool(nd_cap == n_act // 2 or can_complete_global_hull)
        hull_pool: List[Dict[str, Any]] = neg_sector_records + global_extra_pos + sector_records
        max_abs_e0 = max((abs(float(r["energy_zero_field"])) for r in hull_pool), default=1.0)
        e_scale_rel = max_abs_e0 if max_abs_e0 > 0.0 else 1.0
        eff_collinear_tol = float(collinear_tol) * e_scale_rel

        # Lower convex hull over points (sz_k, E0_k) in ascending sz_k!
        hull_indices: List[int] = []
        for idx_pt in range(len(hull_pool)):
            sz_i = hull_pool[idx_pt]["sz"]
            e_i = hull_pool[idx_pt]["energy_zero_field"]
            while len(hull_indices) >= 2:
                i1 = hull_indices[-2]
                i2 = hull_indices[-1]
                sz1, e1 = hull_pool[i1]["sz"], hull_pool[i1]["energy_zero_field"]
                sz2, e2 = hull_pool[i2]["sz"], hull_pool[i2]["energy_zero_field"]
                e2_chord = e1 + ((e_i - e1) / (sz_i - sz1)) * (sz2 - sz1)
                # Drop i2 if it sits on or above the chord (concave instability or collinear multiplet jump!)
                if e2 >= e2_chord - eff_collinear_tol:
                    hull_indices.pop()
                else:
                    break
            hull_indices.append(idx_pt)

        # For h = 0+ (h -> 0+), drop strictly decreasing segments AND tie-break degenerate ground multiplets
        # toward the maximum S^z (matching M(h=0+) and h > 0)!
        while len(hull_indices) >= 2:
            i_first = hull_indices[0]
            i_next = hull_indices[1]
            de_01 = hull_pool[i_next]["energy_zero_field"] - hull_pool[i_first]["energy_zero_field"]
            dsz_01 = hull_pool[i_next]["sz"] - hull_pool[i_first]["sz"]
            if has_global_hull:
                if de_01 <= eff_collinear_tol:
                    hull_indices.pop(0)
                else:
                    break
            else:
                if (de_01 / dsz_01) < -eff_collinear_tol:
                    hull_indices.pop(0)
                else:
                    break

        # Evaluate structure factors S^{zz}(Q) on hull vertices within the requested sector window
        corr_dim_cap = 5_000_000 if (use_cpp and _can_use_plateau_cpp()) else 250_000
        hull_two_sz_set = {int(hull_pool[idx_h]["two_sz"]) for idx_h in hull_indices}
        min_window_two_sz = int(n_act - 2 * nd_cap)
        if compute_correlations_on_hull:
            for idx_h in hull_indices:
                if int(hull_pool[idx_h]["two_sz"]) < min_window_two_sz:
                    continue
                nd_h = int(hull_pool[idx_h]["n_down"])
                if int(hull_pool[idx_h]["dim"]) <= corr_dim_cap:
                    rc = base_mod.exact_u1_sector_ed(
                        n_down=nd_h,
                        include_zeeman=False,
                        include_site_fields=True,
                        compute_gap=False,
                        compute_correlations=True,
                        compute_variance=False,
                        seed=seed,
                        max_sector_dim=eff_max_dim,
                        use_cpp=use_cpp,
                    )
                    hull_pool[idx_h]["szz_ordering_peak"] = rc.get("szz_ordering_peak")
                    hull_pool[idx_h]["szz_secondary_peak"] = rc.get("szz_secondary_peak")
                    for rec in sector_records:
                        if int(rec["n_down"]) == nd_h:
                            rec["szz_ordering_peak"] = rc.get("szz_ordering_peak")
                            rec["szz_secondary_peak"] = rc.get("szz_secondary_peak")

        for rec in sector_records:
            rec["on_lower_convex_hull"] = bool(int(rec["two_sz"]) in hull_two_sz_set)

        # Build critical-field intervals [h_c1, h_c2] and jump records
        hull_steps: List[Dict[str, Any]] = []
        jumps: List[Dict[str, Any]] = []
        for pos_h, idx_cur in enumerate(hull_indices):
            cur = hull_pool[idx_cur]
            if pos_h == 0:
                if has_global_hull:
                    h_c1 = 0.0
                    lower_bounded = True
                else:
                    h_c1 = 0.0
                    lower_bounded = False
            else:
                prev = hull_pool[hull_indices[pos_h - 1]]
                h_c1 = max(
                    0.0,
                    (cur["energy_zero_field"] - prev["energy_zero_field"]) / (cur["sz"] - prev["sz"]),
                )
                d_two_sz = int(cur["two_sz"]) - int(prev["two_sz"])
                lower_bounded = bool(
                    has_global_hull or not (hull_indices[pos_h - 1] == 0 and d_two_sz > 2)
                )
                if d_two_sz > 2:
                    skipped = [
                        hull_pool[k]["two_sz"]
                        for k in range(hull_indices[pos_h - 1] + 1, idx_cur)
                    ]
                    # Check whether skipped points were collinear (localized non-interacting magnons) or strictly concave
                    max_concavity = 0.0
                    for k in range(hull_indices[pos_h - 1] + 1, idx_cur):
                        sk = hull_pool[k]
                        e_interp = prev["energy_zero_field"] + h_c1 * (sk["sz"] - prev["sz"])
                        max_concavity = max(max_concavity, float(sk["energy_zero_field"] - e_interp))
                    jumps.append(
                        {
                            "critical_field_h": float(h_c1),
                            "from_two_sz": int(prev["two_sz"]),
                            "to_two_sz": int(cur["two_sz"]),
                            "from_m_over_msat": float(prev["m_over_msat"]),
                            "to_m_over_msat": float(cur["m_over_msat"]),
                            "delta_m_over_msat": float(cur["m_over_msat"] - prev["m_over_msat"]),
                            "delta_sz": 0.5 * float(d_two_sz),
                            "skipped_two_sz_sectors": skipped,
                            "max_excess_energy_above_hull": max_concavity,
                            "mechanism": (
                                "collinear_independent_localized_magnons"
                                if max_concavity <= 10.0 * eff_collinear_tol
                                else "first_order_metamagnetic_or_bound_multimagnon_jump"
                            ),
                        }
                    )

            if pos_h + 1 < len(hull_indices):
                nxt = hull_pool[hull_indices[pos_h + 1]]
                h_c2: float | None = max(
                    h_c1,
                    (nxt["energy_zero_field"] - cur["energy_zero_field"]) / (nxt["sz"] - cur["sz"]),
                )
                width_h: float | None = float(h_c2 - h_c1)
            else:
                h_c2 = None
                width_h = None

            is_odd_floor = bool((n_act % 2 == 1) and abs(int(cur["two_sz"])) == 1)
            frac_m = Fraction(int(cur["two_sz"]), int(max(1, n_act)))
            oya = audit_plateau_commensurability(base_mod, abs(frac_m))

            if not has_global_hull and int(cur["two_sz"]) < min_window_two_sz:
                continue
            if nd_cap < n_act // 2 and int(cur["two_sz"]) < min_window_two_sz:
                continue
            hull_steps.append(
                {
                    "two_sz": int(cur["two_sz"]),
                    "sz": float(cur["sz"]),
                    "n_down": int(cur["n_down"]),
                    "m_over_msat": float(cur["m_over_msat"]),
                    "m_fraction": str(frac_m),
                    "h_c1": float(h_c1),
                    "h_c2": None if h_c2 is None else float(h_c2),
                    "width_h": width_h,
                    "hc1_within_scanned_window": lower_bounded,
                    "is_odd_cluster_kramers_floor": is_odd_floor,
                    "szz_ordering_peak": cur.get("szz_ordering_peak"),
                    "szz_secondary_peak": cur.get("szz_secondary_peak"),
                    "oya_min_supercell_factor_k_ssb": oya["oya_min_supercell_factor_k_ssb"],
                    "oya_commensurate_on_cluster": oya["commensurate_on_cluster"],
                }
            )

        if hull_steps and not hull_steps[-1]["hc1_within_scanned_window"]:
            h_sat = float("nan")
            unb_msg = (
                f"Saturation jump reaches the partial-window boundary n_down={nd_cap} on N_active={n_act} "
                "(comb(N_active, N_active//2) exceeds exact completion cap); saturation_field_h cannot be certified "
                "from the truncated window and is reported as NaN."
            )
            warnings_list.append(unb_msg)
            warnings.warn(unb_msg, UserWarning, stacklevel=2)
        else:
            h_sat = float(hull_steps[-1]["h_c1"]) if hull_steps else 0.0
            if hull_steps and not has_global_hull:
                lb_msg = (
                    f"saturation_field_h = {h_sat:.6g} comes from the sectors n_down = 0..{nd_cap} only: it is a lower bound of "
                    "the saturation field, and it is exact only if no state with more magnons is lower (magnons may attract)."
                )
                warnings_list.append(lb_msg)
                warnings.warn(lb_msg, UserWarning, stacklevel=2)
        mean_fs_step = (2.0 * h_sat / float(max(1, n_act))) if (math.isfinite(h_sat) and h_sat > 1.0e-12) else 1.0

        # Identify prominent OYA-commensurate candidate plateaus while rejecting 1/N finite-size steps
        # (gapless m=0 finite-size gaps with enh ~ 1.0 and weakly correlated high-m steps with low S^zz(Q)).
        # Single-cluster widths are NEVER certified as thermodynamic plateau-width lower bounds.
        candidates: List[Dict[str, Any]] = []
        for idx_st, st in enumerate(hull_steps):
            w_h = st["width_h"]
            if w_h is None or not st["hc1_within_scanned_window"]:
                continue
            enh = float(w_h / mean_fs_step) if mean_fs_step > 1.0e-12 else 0.0
            st["width_over_mean_fs_step"] = enh
            st["width_over_hsat"] = float(w_h / h_sat) if h_sat > 1.0e-12 else 0.0
            if st["is_odd_cluster_kramers_floor"]:
                continue
            # Local neighbor width contrast
            nbr_widths = [
                float(hull_steps[j]["width_h"])
                for j in (idx_st - 1, idx_st + 1)
                if 0 <= j < len(hull_steps)
                and hull_steps[j]["width_h"] is not None
                and hull_steps[j]["hc1_within_scanned_window"]
            ]
            local_ratio = float(w_h / max(1.0e-12, float(np.mean(nbr_widths)))) if nbr_widths else enh
            st["local_neighbor_width_ratio"] = local_ratio
            is_spin_gap_zero = (int(st["two_sz"]) == 0 and float(w_h) > 1.0e-9)
            is_localized_magnon_jump_base = any(
                jmp.get("mechanism") == "collinear_independent_localized_magnons"
                and int(jmp["from_two_sz"]) == int(st["two_sz"])
                for jmp in jumps
            )
            szz_pk = st.get("szz_ordering_peak")
            oya_ok = bool(st.get("oya_commensurate_on_cluster", False))
            has_bragg_order = (szz_pk is None) or (float(szz_pk) >= float(min_ordering_peak))

            keep_cand = False
            if is_spin_gap_zero:
                # Gapless 2D magnets on N ~ 12..21 clusters have m=0 finite-size step enh ~ 1.0..1.2;
                # require clear spin-gap enhancement >= max(1.60, plateau_enhancement_threshold).
                keep_cand = oya_ok and (enh >= max(1.60, float(plateau_enhancement_threshold)))
            else:
                if is_localized_magnon_jump_base and oya_ok and float(w_h) > 1.0e-6:
                    keep_cand = True
                elif oya_ok and has_bragg_order and (
                    enh >= float(plateau_enhancement_threshold)
                    or (local_ratio >= 1.80 and enh >= 1.35)
                ):
                    keep_cand = True

            if keep_cand:
                cand_rec = dict(st)
                cand_rec["thermodynamic_certification"] = (
                    "short_periodic_axis_finite_size_artifact_candidate"
                    if base_mod.has_short_periodic_wrap
                    else "unscaled_finite_cluster_candidate"
                )
                candidates.append(cand_rec)

        # Resolve energy scale (`meV`, `K`, or dimensionless `J`) and magnetic-field unit (`J` vs `T` Tesla).
        # Note: in spin-model notation, `energy_unit="J"` means dimensionless exchange-coupling units (NOT SI Joules!).
        eu_norm = str(energy_unit).strip().lower()
        fu_norm = str(field_unit).strip().lower()
        if fu_norm in ("t", "tesla"):
            resolved_field_unit = "T"
        elif fu_norm in ("j", "h", "h/j", "model", "exchange"):
            resolved_field_unit = "J"
        else:
            raise ValueError(f"Unsupported field_unit {field_unit!r}; expected 'J' (or 'model') or 'T' ('Tesla').")

        h_sat_tesla: float | None = None
        e_scale_mev: float | None = None
        j_scale_mev: float | None = None
        j_scale_k: float | None = None

        if j_coupling_value is not None:
            ju_norm = str(j_coupling_unit).strip().lower()
            if ju_norm in ("j", "exchange", "dimensionless"):
                raise ValueError("j_coupling_unit must be a physical energy/temperature unit such as 'meV' or 'K'.")
            # 1 model unit of J corresponds to `j_coupling_value` in `j_coupling_unit` (`meV` or `K`)
            # An energy scale is positive: `J = -1` with `j_coupling_value = -1 K` and with `+1 K` name the same ferromagnet
            j_ref_model = abs(float(base_mod.J)) if abs(float(base_mod.J)) > 1.0e-12 else 1.0
            j_phys_mev = abs(float(energy_to_mev(float(j_coupling_value), j_coupling_unit)))
            if float(j_coupling_value) < 0.0 and float(base_mod.J) > 1.0e-12:
                raise ValueError("j_coupling_value is negative but the model has J > 0; give the sign of the exchange in the model.")
            e_scale_mev = j_phys_mev / j_ref_model
        elif eu_norm not in ("j", "exchange", "dimensionless", "model"):
            eu_lookup = "j" if eu_norm in ("joule", "joules") else energy_unit
            try:
                e_scale_mev = float(energy_to_mev(1.0, eu_lookup))
            except Exception:
                e_scale_mev = None

        if resolved_field_unit == "T" and (e_scale_mev is None or abs(float(g_zz)) <= 1.0e-12):
            raise ValueError(
                "field_unit='T' requires a physical exchange energy unit (energy_unit='meV' or 'K', or j_coupling_value "
                "with j_coupling_unit='meV' or 'K') and non-zero g_zz."
            )

        if e_scale_mev is not None:
            j_mod_abs = abs(float(base_mod.J)) if abs(float(base_mod.J)) > 1.0e-12 else 1.0
            j_scale_mev = j_mod_abs * e_scale_mev
            j_scale_k = j_scale_mev / KB_MEV_PER_K
            for rec in sector_records:
                rec["energy_zero_field_meV"] = float(rec["energy_zero_field"]) * e_scale_mev
                rec["energy_zero_field_K"] = (float(rec["energy_zero_field"]) * e_scale_mev) / KB_MEV_PER_K
            if abs(float(g_zz)) > 1.0e-12:
                t_per_model_h = e_scale_mev / (abs(float(g_zz)) * MUB_MEV_PER_T)
                h_sat_tesla = (h_sat * t_per_model_h) if math.isfinite(h_sat) else None
                for st in hull_steps:
                    st["B_c1_T"] = float(st["h_c1"]) * t_per_model_h
                    st["B_c2_T"] = None if st["h_c2"] is None else float(st["h_c2"]) * t_per_model_h
                    st["width_T"] = None if st["width_h"] is None else float(st["width_h"]) * t_per_model_h
                for cand in candidates:
                    cand["B_c1_T"] = float(cand["h_c1"]) * t_per_model_h
                    cand["B_c2_T"] = None if cand["h_c2"] is None else float(cand["h_c2"]) * t_per_model_h
                    cand["width_T"] = None if cand["width_h"] is None else float(cand["width_h"]) * t_per_model_h
                for jmp in jumps:
                    jmp["critical_field_tesla"] = float(jmp["critical_field_h"]) * t_per_model_h

        # Zero-T M(h) curve on requested (`field_grid_tesla` or `field_grid_h`) or automatic field grid
        if field_grid_tesla is not None:
            if e_scale_mev is None or abs(float(g_zz)) <= 1.0e-12:
                raise ValueError("field_grid_tesla requires physical energy_unit ('meV' or 'K') or j_coupling_value.")
            b_grid_arr = np.asarray(field_grid_tesla, dtype=np.float64).reshape(-1)
            h_grid = (b_grid_arr * abs(float(g_zz)) * MUB_MEV_PER_T) / e_scale_mev
        elif field_grid_h is None:
            h_top = max(1.0, 1.15 * h_sat) if math.isfinite(h_sat) else 1.0
            h_low = float(hull_steps[0]["h_c1"]) if hull_steps else 0.0
            h_grid = np.linspace(h_low, h_top, 241, dtype=np.float64)
        else:
            h_grid = np.asarray(field_grid_h, dtype=np.float64).reshape(-1)

        field_grid_t_out: np.ndarray | None = (
            (h_grid * e_scale_mev) / (abs(float(g_zz)) * MUB_MEV_PER_T)
            if (e_scale_mev is not None and abs(float(g_zz)) > 1.0e-12)
            else None
        )
        primary_field_grid = field_grid_t_out if (resolved_field_unit == "T" and field_grid_t_out is not None) else h_grid

        sz_full = np.array([rec["sz"] for rec in hull_pool], dtype=np.float64)
        e0_full = np.array([rec["energy_zero_field"] for rec in hull_pool], dtype=np.float64)
        m_zero_t = np.empty(h_grid.size, dtype=np.float64)
        for hi, h_val in enumerate(h_grid):
            hv = float(h_val)
            e_sh = e0_full - hv * sz_full
            emin_h = float(np.min(e_sh))
            tie_tol = eff_collinear_tol if abs(hv) <= 1.0e-15 else (1.0e-12 * max(e_scale_rel, abs(emin_h)))
            near = np.flatnonzero(e_sh <= emin_h + tie_tol)
            best_idx = int(near[-1]) if hv >= 0.0 else int(near[0])
            m_zero_t[hi] = (2.0 * float(sz_full[best_idx])) / float(max(1, n_act))

        # Finite-temperature M(H, T) and dM/dH(H, T) from exact sector spectra (when N_active <= 16)
        t_arr_out: np.ndarray | None = None
        m_ft_out: np.ndarray | None = None
        chi_diff_out: np.ndarray | None = None
        if temperatures_K is not None and len(temperatures_K) > 0:
            if not need_full_spectrum:
                ft_skip_msg = (
                    f"Exact full-spectrum finite-T M(H, T) skipped because 2^N_active = 2^{n_act} > {ft_dim_cap:,} "
                    "(never averaging over a truncated partial sector window); "
                    "use SectorResolvedThermalSolver(..., method='sector_ftlm') or Purification/METTS for larger N."
                )
                warnings_list.append(ft_skip_msg)
                if nd_cap < n_act // 2:
                    warnings.warn(ft_skip_msg, UserWarning, stacklevel=2)
            elif e_scale_mev is not None:
                t_arr_out = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
                m_ft_out = np.zeros((t_arr_out.size, h_grid.size), dtype=np.float64)
                chi_diff_out = np.zeros((t_arr_out.size, h_grid.size), dtype=np.float64)

                # Build complete +/- two_sz blocks (mirroring -two_sz only when E(-S^z) == E(+S^z)!)
                all_blocks: List[Tuple[float, np.ndarray]] = []
                for tsz, evs in sorted(full_eigs_by_two_sz.items()):
                    sz_v = 0.5 * float(tsz)
                    all_blocks.append((sz_v, evs * e_scale_mev))
                    if (not has_static_site_hz) and tsz > 0 and (-tsz not in full_eigs_by_two_sz):
                        all_blocks.append((-sz_v, evs * e_scale_mev))

                for ti, temp_k in enumerate(t_arr_out):
                    beta_mev = 1.0 / (KB_MEV_PER_K * max(1.0e-5, float(temp_k)))
                    for hi, h_val in enumerate(h_grid):
                        h_mev = float(h_val) * e_scale_mev
                        log_z_sec = np.empty(len(all_blocks), dtype=np.float64)
                        sz_sec = np.empty(len(all_blocks), dtype=np.float64)
                        for bi, (sz_v, ev_mev) in enumerate(all_blocks):
                            e_sh = ev_mev - h_mev * sz_v
                            emin = float(np.min(e_sh))
                            log_z_sec[bi] = -beta_mev * emin + math.log(
                                float(np.sum(np.exp(-beta_mev * (e_sh - emin))))
                            )
                            sz_sec[bi] = sz_v
                        lmax = float(np.max(log_z_sec))
                        w_sec = np.exp(log_z_sec - lmax)
                        w_sec /= float(np.sum(w_sec))
                        mean_sz = float(np.dot(w_sec, sz_sec))
                        var_sz = float(np.dot(w_sec, (sz_sec - mean_sz) ** 2))
                        m_ft_out[ti, hi] = (2.0 * mean_sz) / float(max(1, n_act))
                        # d(m / m_sat) / dh (in units of 1 / [energy_unit]) = (2 / N) * beta_unit * Var(S^z)
                        beta_unit = beta_mev * e_scale_mev
                        chi_diff_out[ti, hi] = (2.0 / float(max(1, n_act))) * beta_unit * var_sz
            else:
                unit_skip_msg = (
                    f"Finite-temperature M(H, T) skipped because energy_unit={energy_unit!r} is dimensionless "
                    "(pass energy_unit='meV' or 'K', or provide j_coupling_value with j_coupling_unit)."
                )
                warnings_list.append(unit_skip_msg)
                warnings.warn(unit_skip_msg, UserWarning, stacklevel=2)

        # Attach exact analytical certificates where applicable
        benchmarks: Dict[str, Any] = {}
        if base_mod.family == "shastry_sutherland_2d":
            benchmarks["shastry_sutherland_dimer_singlet"] = (
                base_mod.verify_shastry_sutherland_dimer_singlet_eigenstate()
            )
        elif base_mod.family == "kagome_2d" and not base_mod.vacancy_sites and (
            (base_mod.bc_x == "periodic" and base_mod.bc_y == "periodic")
            or (base_mod.cluster_preset in KAGOME_36_PRESETS)
        ):
            benchmarks["kagome_localized_magnon_crystal"] = (
                base_mod.verify_kagome_localized_magnon_crystal()
            )

        return MagnetizationPlateauResult(
            family=base_mod.family,
            geometry_tag=base_mod.geometry_tag,
            n_sites=base_mod.n_sites,
            n_active=n_act,
            method="u1_convex_hull_exact_ed",
            is_exact_zero_t=True,
            energy_unit=energy_unit,
            g_zz=float(g_zz),
            saturation_field_h=h_sat,
            saturation_field_tesla=h_sat_tesla,
            sectors=sector_records,
            convex_hull_steps=hull_steps,
            candidate_plateaus=candidates,
            metamagnetic_jumps=jumps,
            field_grid_h=h_grid,
            magnetization_zero_t=m_zero_t,
            temperatures_K=t_arr_out,
            magnetization_finite_t=m_ft_out,
            differential_susceptibility_finite_t=chi_diff_out,
            guardrail_warnings=warnings_list,
            analytical_benchmarks=benchmarks,
            elapsed_s=time.perf_counter() - t0,
            field_unit=resolved_field_unit,
            field_grid_tesla=field_grid_t_out,
            field_grid=primary_field_grid,
            j_scale_meV=j_scale_mev,
            j_scale_K=j_scale_k,
        )


class SolverRefusalLikeError(ValueError):
    """Internal helper converted or raised as `SolverRefusalError`."""


def _build_1d_chain_as_2d_graph(
    n_sites: int,
    *,
    periodic: bool,
    j_xy: float,
    j_z: float,
    dm: Tuple[float, float, float],
    B_field: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    g_tensor: np.ndarray | None = None,
    mu_b: float = 1.0,
    vacancy_sites: Sequence[int] = (),
    pinning_field: float = 0.0,
    pinning_sublattice: int = 0,
) -> FrustratedSpin2DModel:
    """Wraps a 1D XXZ+Dz chain into `FrustratedSpin2DModel` (`l2=1`) for cross-checking."""
    mod = FrustratedSpin2DModel(
        "triangular_2d",
        l1=n_sites,
        l2=1,
        bc_x="periodic" if (periodic and n_sites > 2) else "open",
        bc_y="open",
        J=j_xy,
        Jz=j_z,
        Dm=dm,
        B_field=B_field,
        g_tensor=g_tensor,
        mu_b=mu_b,
        vacancy_sites=vacancy_sites,
        pinning_field=pinning_field,
        pinning_sublattice=pinning_sublattice,
    )
    return mod


def _electron_spin_sectors(spec: Any) -> Tuple[int, List[int]] | None:
    """Electron number of a model of electrons with spin, and all `2 S_tot^z` that it allows; None for any other model."""
    if spec.is_tj_lattice:
        n_elec = int(spec.to_tj_model().n_elec)
        top = n_elec
    elif spec.is_kondo_lattice:
        kondo = spec.to_kondo_lattice_model()
        n_elec = int(kondo.n_elec)
        top = min(n_elec, 2 * int(kondo.n_sites) - n_elec) + int(kondo.n_sites)
    else:
        model: Any
        if spec.is_periodic_anderson:
            model = spec.to_periodic_anderson_model()
            orbitals = int(model.n_orbitals)
        elif spec.is_multilayer_hubbard or spec.is_impurity:
            model = spec.to_multilayer_hubbard_model() if spec.is_multilayer_hubbard else spec.to_impurity_model()
            orbitals = int(model.n_sites)
        elif spec.is_fermionic or spec.is_custom_fermion_lattice:
            model = spec.to_fermion_graph() if spec.is_custom_fermion_lattice else spec.to_fermionic_model()
            orbitals = int(model.n_sites) - len(spec.vacancy_sites or ())
            if not model.spinful:
                return None
        else:
            return None
        n_elec = int(model.n_up) + int(model.n_down)
        top = min(n_elec, 2 * orbitals - n_elec)
    return n_elec, list(range(-top, top + 1, 2))


def scan_field_magnetization(
    spec: Any,
    fields_h: Sequence[float],
    *,
    field_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    solver: str = "auto",
    chi_max: int = 32,
    n_sweeps: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    General `[H, S_tot^z] != 0`-compatible field scan (e.g. in-plane DM, tilted magnetic fields,
    or large cylinder `mps`/`camps` beyond exact sector ED limits), evaluating ground-state energy
    and longitudinal magnetization `M_parallel(h)` along `field_axis` at each field value.

    `fields_h` are values of `B_cubic` along `field_axis`: the g factors and `mu_b` of the specification multiply
    them, and they replace a uniform field in the specification (`hz`, `B_cubic`, `h111`, ...).

    `magnetization_m_over_msat` is the moment along the field over the one of polarized spins. The moment along the unit vector u
    of the field is `u·g·S`, so this is the projection of the mean spin on the direction of `u·g`, relative to the spin length.

    Models of electrons keep the electron number of the specification. In a field along z the lowest of all `S_tot^z` is
    taken, whatever `n_up`, `n_down` or `two_sz` say, and `S_tot^z` is given relative to its largest value. The solvers of
    the t-J model and of the spin-1 chain give only the z component of the spin: in a field that acts on another component,
    the magnetization is NaN.

    Where the ground state is degenerate, e.g. a total spin in zero field, the magnetization of electrons is the mean over
    the degenerate sectors (the limit T -> 0) and that of spin-1 chains the smallest one. Other spin models, and a t-J model
    in which `S_tot^z` is not conserved (in-plane `Dm`), give the value of the state that the solver finds.
    """
    from .lab import SpinModelSpec, build_pauli_hamiltonian, run_experiment

    base_sp = SpinModelSpec.of(spec)
    ax = np.asarray(field_axis, dtype=np.float64).reshape(3)
    ax_nrm = float(np.linalg.norm(ax))
    if ax_nrm <= 1.0e-15:
        raise ValueError("field_axis must be non-zero.")
    u_ax = ax / ax_nrm

    f_arr = np.asarray(fields_h, dtype=np.float64).reshape(-1)
    energies: List[float] = []
    m_over_msat: List[float] = []
    variances: List[float] = []
    chosen_solver = ""
    s_z_to_m = 1.0 if base_sp.is_spin1 else 2.0  # <S^z> per site over the spin length
    b_spec = tuple(float(b) for b in base_sp.resolved_b_cubic())
    if any(abs(b) > 1.0e-14 for b in b_spec):
        warnings.warn(
            f"The uniform field of the specification (B_cubic = {b_spec}) is not used: the scanned field replaces it.",
            UserWarning,
            stacklevel=2,
        )

    sectors = _electron_spin_sectors(base_sp)
    in_plane_d = base_sp.is_tj_lattice and base_sp._dm_acts() and any(abs(float(x)) > 1.0e-15 for x in base_sp.Dm[:2])
    acts_on = u_ax @ base_sp.resolved_g_tensor()  # the field couples to this component of the spins
    b_eff = float(base_sp.mu_b) * np.outer(f_arr, acts_on)
    s_ax = acts_on / (float(np.linalg.norm(acts_on)) or 1.0)
    s_along_z = float(np.hypot(s_ax[0], s_ax[1])) <= 1.0e-12
    solved: List[Tuple[float, float, str]] = []  # energy, variance and solver of every S^z of a model of electrons

    other_fields: Dict[str, Any] = dict.fromkeys(("h111", "B_cryst", "B_spherical_cryst"))
    for idx_f, h_val in enumerate(f_arr):
        transverse = not s_along_z and h_val != 0.0
        if sectors is not None and not transverse and not in_plane_d:
            # A field along z only shifts the energies of the sectors, so one solution of each is enough.
            n_elec, all_two_sz = sectors
            for two_sz in all_two_sz[len(solved) :]:
                changes = {**other_fields, "B_cubic": (0.0, 0.0, 0.0), "n_up": None, "n_down": None, "sz_target": None}
                sector_sp = replace(base_sp, **changes, n_elec=n_elec, two_sz=two_sz)
                one = run_experiment(sector_sp, solver=solver, chi_max=chi_max, n_sweeps=n_sweeps, compute_gap=False, seed=seed)
                obs = one["observables"]
                solved.append((float(obs["energy"]), float(obs.get("energy_variance", 0.0) or 0.0), str(one["solver"])))
            s_z = 0.5 * np.asarray(all_two_sz, dtype=np.float64)
            shifted = np.asarray([sector[0] for sector in solved]) - float(b_eff[idx_f, 2]) * s_z
            lowest = np.flatnonzero(shifted - np.min(shifted) <= 1.0e-10 * float(np.max(np.abs(shifted))))
            energies.append(float(shifted[lowest[0]]))
            variances.append(float(max(solved[k][1] for k in lowest)))
            m_over_msat.append(float(s_ax[2] * np.mean(s_z[lowest]) / s_z[-1]) if s_z[-1] > 0.0 else float("nan"))
            chosen_solver = solved[lowest[0]][2]
            continue
        changes = {**other_fields, "B_cubic": (float(h_val * u_ax[0]), float(h_val * u_ax[1]), float(h_val * u_ax[2]))}
        if sectors is not None:  # S_tot^z is not conserved: only the electron number is kept
            changes.update(n_up=None, n_down=None, two_sz=None, sz_target=None, n_elec=sectors[0])
        # Spin-1 chains solve one S^z sector at a time: compare all of them for a field along z, none otherwise
        if base_sp.is_spin1:
            n_s1 = int(base_sp.resolved_n_sites()) - len(base_sp.vacancy_sites or ())
            changes["two_sz"] = None
            sector_list: List[Any] = [None] if transverse else sorted(range(-n_s1, n_s1 + 1), key=abs)
        else:
            sector_list = ["as given"]
        res = None
        for sec in sector_list:
            if sec != "as given":
                changes["sz_target"] = sec
            cand = run_experiment(
                replace(base_sp, **changes),
                solver=solver,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                compute_gap=False,
                seed=seed + 13 * idx_f,
            )
            if res is None or float(cand["observables"]["energy"]) < float(res["observables"]["energy"]) - 1.0e-10:
                res = cand
        assert res is not None
        chosen_solver = str(res["solver"])
        obs = res["observables"]
        energies.append(float(obs["energy"]))
        variances.append(float(obs.get("energy_variance", 0.0) or 0.0))

        # Extract the projection of the spins along s_ax. A state of one S^z has no other component (zero field along another axis).
        only_z = s_along_z or (not transverse and (base_sp.is_spin1 or "two_sz" in obs))
        if "magnetization_m_over_msat" in obs and only_z:
            m_over_msat.append(float(s_ax[2] * obs["magnetization_m_over_msat"]))
        elif all(k in obs for k in ("mx", "my", "mz")):
            m_vec = np.array([float(obs["mx"]), float(obs["my"]), float(obs["mz"])], dtype=np.float64)
            m_over_msat.append(s_z_to_m * float(np.dot(s_ax, m_vec)))
        elif any(np.size(obs.get(k)) == 3 for k in ("mag_xyz", "magnetization")):
            m_vec = np.asarray(next(obs[k] for k in ("mag_xyz", "magnetization") if np.size(obs.get(k)) == 3), dtype=np.float64)
            m_over_msat.append(s_z_to_m * float(np.dot(s_ax, m_vec)))
        elif "local_sz" in obs and only_z:
            m_over_msat.append(float(s_ax[2]) * s_z_to_m * float(np.sum(obs["local_sz"])) / (base_sp.P - len(base_sp.vacancy_sites or ())))
        elif sectors is not None and sectors[0] > 0 and "site_sz" in obs and s_along_z:
            m_over_msat.append(float(s_ax[2]) * 2.0 * float(np.sum(obs["site_sz"])) / sectors[0])
        else:
            # Finite-difference fallback if solver didn't return vector magnetization
            m_over_msat.append(float("nan"))

    return {
        "family": base_sp.family,
        "P": base_sp.P,
        "solver": chosen_solver,
        "field_axis": u_ax.tolist(),
        "fields_h": f_arr.tolist(),
        "energies": energies,
        "magnetization_m_over_msat": m_over_msat,
        "energy_variances": variances,
    }


# ============================================================================
# 4. Superlattice Plateau -> Site-Resolved NMR Internal-Field Spectrum Bridge
# ============================================================================


def simulate_plateau_nmr_spectrum(
    spec_or_model: Any,
    *,
    target_m_over_msat: Tuple[int, int] | Fraction | float = (1, 3),
    isotope: str = "63Cu",
    b_ext_T: float = 12.0,
    hyperfine_T_per_muB: float | Sequence[float] | np.ndarray = -10.0,
    probe_geometry: str = "onsite",  # "onsite", "dimer_bridging", "bond_midpoint", or custom `ligand_couplings`
    ligand_couplings: Sequence[Sequence[Tuple[int, float | np.ndarray]]] | None = None,
    g_tensor: float | Sequence[float] | np.ndarray | None = None,
    pinning_field: float | None = None,
    pinning_sublattice: int | None = None,
    interior_margin: float = 0.0,
    nu_Q_MHz: float = 0.0,
    eta: float = 0.0,
    K_orbital: float = 0.0,
    freqs_MHz: Sequence[float] | np.ndarray | None = None,
    fwhm_MHz: float = 0.25,
    field_grouping_tol_T: float = 1.0e-3,
    seed: int = 42,
    nmr_probe: Any = None,
) -> Dict[str, Any]:
    r"""
    Connects a frustrated-magnet plateau state directly to a site-resolved experimental `NMR`
    frequency spectrum via `equipoise.resonance.NMRProbe`:

    1. Solves the canonical `U(1)_{S^z}` sector matching `target_m_over_msat` (`N_down = N * (1 - m)/2`).
    2. **Symmetry-breaking transparency**:
       - On a translationally invariant periodic torus with `pinning_field == 0`, exact `[H, T_a] = 0`
         forces uniform `<S_i^z> == S_tot^z / N` if the sector has one ground state (single unsplit NMR line!). When `pinning_field is None`,
         periodic tori default to a small symmetry-breaking sublattice pin `pinning_field = 0.01 * |J|`
         (selecting one of the quasi-degenerate crystal ground states, e.g. `uud` 2:1 on triangular `1/3`),
         while open/cylinder clusters default to `0.0` (natural boundary pinning) and explicitly record
         `pinning_field_used` and `translational_symmetry_note` in the output!
    3. Evaluates local magnetic moments `\mu_j = g \cdot <S_j>` [`\mu_B`] and internal hyperfine fields
       `B_{int, \alpha} = \sum_j A_{\alpha j} \mu_j` [`Tesla`] across either:
       - `probe_geometry="onsite"` (one nuclear spin per active magnetic ion, e.g. `59Co`, `63Cu`),
       - `probe_geometry="dimer_bridging"` (one ligand nucleus per orthogonal dimer coupling asymmetrically
         or symmetrically to adjacent dimers, e.g. `11B` in `SrCu_2(BO_3)_2`),
       - `probe_geometry="bond_midpoint"` (bridging halide/oxygen nuclei on every NN bond, e.g. `35Cl`, `17O`),
       - or explicit `ligand_couplings = [[(spin_idx, A_tensor_T_per_muB), ...], ...]`.
    4. Groups distinct internal fields into `(weight, B_int_T, site_indices)` superlattice peaks and calls
       `NMRProbe(isotope, nu_Q_MHz=nu_Q_MHz, eta=eta, K_iso=K_orbital).system.frequency_spectrum(...)`.
    """
    if isinstance(spec_or_model, FrustratedSpin2DModel):
        base_mod = spec_or_model
    else:
        from .lab import SpinModelSpec

        sp = SpinModelSpec.of(spec_or_model)
        base_mod = sp.to_frustrated_2d_model()

    oya = audit_plateau_commensurability(base_mod, target_m_over_msat)
    if not oya["sector_exists_on_cluster"] or oya["target_n_down"] is None:
        raise ValueError(
            f"Target magnetization m/m_sat = {oya['target_m_over_msat']} does not map to an integer S^z sector "
            f"on {base_mod.geometry_tag} (N_active = {oya['n_active_spins']})."
        )
    nd_target = int(oya["target_n_down"])

    is_full_torus = (base_mod.bc_x == "periodic" and base_mod.bc_y == "periodic") or (
        base_mod.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21") + KAGOME_36_PRESETS
    )
    if g_tensor is None:  # the rule of solve_magnetization_plateaus
        g_tensor = (base_mod if isinstance(spec_or_model, FrustratedSpin2DModel) else sp).moment_g_tensor()
    if isinstance(g_tensor, (int, float)):
        g_mat = float(g_tensor) * np.eye(3, dtype=np.float64)
    else:
        ga = np.asarray(g_tensor, dtype=np.float64)
        g_mat = np.diag(ga) if ga.shape == (3,) else ga.reshape(3, 3)
    if pinning_sublattice is None:
        pinning_sublattice = int(base_mod.pinning_sublattice)
    if pinning_field is None and abs(float(base_mod.pinning_field)) > 1.0e-15:
        pinning_field = float(base_mod.pinning_field)
    spin_axis = _spins_in_a_field_along_z(base_mod, g_mat, pinning_field)[1]
    if float(np.hypot(base_mod.B_field[0], base_mod.B_field[1])) > 1.0e-12:
        raise ValueError("simulate_plateau_nmr_spectrum needs a field along z: a transverse field breaks the S^z sector of the plateau.")
    if pinning_field is None:
        j_scale = max(abs(base_mod.J), abs(base_mod.J_prime), 1.0e-3)
        pin_used = (0.01 * j_scale) if (is_full_torus and oya["oya_min_supercell_factor_k_ssb"] > 1 or (is_full_torus and base_mod.family == "shastry_sutherland_2d" and float(oya["target_m_over_msat_float"]) > 0.0)) else 0.0
        auto_pinned = abs(pin_used) > 0.0
        if auto_pinned and base_mod.family != "shastry_sutherland_2d":
            # The minority sublattice of the up-up-down plateau points down. The pin has to beat the splitting of the finite
            # torus (0.08 J on 12 sites), or the ground state stays a mixture of the three patterns.
            pin_used = -0.3 * j_scale
    else:
        pin_used = float(pinning_field)
        auto_pinned = False

    if base_mod.family == "custom_spin_lattice":
        mod_calc = FrustratedSpin2DModel.from_bonds(
            base_mod.n_sites,
            base_mod.bonds,
            site_positions=base_mod.site_positions,
            sublattice_labels=base_mod.sublattice_labels,
            three_color_labels=base_mod.three_color_labels,
            B_field=base_mod.B_field,
            g_tensor=base_mod.g_tensor,
            mu_b=base_mod.mu_b,
            local_hz=base_mod.local_hz,
            vacancy_sites=base_mod.vacancy_sites,
            pinning_field=pin_used,
            pinning_sublattice=pinning_sublattice,
            dimer_pairs=base_mod.dimer_pairs,
            has_periodic_wrap_multiedges=base_mod.has_periodic_wrap_multiedges,
            geometry_tag=base_mod.geometry_tag,
        )
    else:
        mod_calc = FrustratedSpin2DModel(
            base_mod.family,
            l1=base_mod.l1,
            l2=base_mod.l2,
            bc_x=base_mod.bc_x,
            bc_y=base_mod.bc_y,
            cluster_preset=base_mod.cluster_preset,
            J=base_mod.J,
            Jz=base_mod.Jz,
            J_prime=base_mod.J_prime,
            Jz_prime=base_mod.Jz_prime,
            Dm=base_mod.Dm,
            vacancy_sites=base_mod.vacancy_sites,
            pinning_field=pin_used,
            pinning_sublattice=pinning_sublattice,
        )
        mod_calc.local_hz = np.asarray(base_mod.local_hz, dtype=np.float64).copy()
        mod_calc.local_hxy = base_mod.local_hxy.copy()
    sec_res = mod_calc.exact_u1_sector_ed(
        n_down=nd_target,
        include_zeeman=True,
        compute_gap=False,
        compute_correlations=True,
        seed=seed,
    )
    sz_sites = np.asarray(sec_res["local_sz"], dtype=np.float64)

    # Hyperfine tensor A_hf [T / mu_B]
    if isinstance(hyperfine_T_per_muB, (int, float)):
        a_base = float(hyperfine_T_per_muB) * np.eye(3, dtype=np.float64)
    else:
        aa = np.asarray(hyperfine_T_per_muB, dtype=np.float64)
        a_base = np.diag(aa) if aa.shape == (3,) else aa.reshape(3, 3)

    # Electronic magnetic polarization mu_j = g . <S_j> [in mu_B], with <S_j> along the direction in which a field along z turns the spins
    moments_muB = np.outer(sz_sites, spin_axis) @ g_mat.T

    vac_set = set(mod_calc.vacancy_sites)
    pg = str(probe_geometry).strip().lower()
    nuclear_sites_b_int: List[np.ndarray] = []
    nuclear_labels: List[str] = []

    # Optional interior filtering on open/cylinder geometries to discard open-edge boundary sites
    keep_spin_mask = np.ones(mod_calc.n_sites, dtype=bool)
    for v_s in vac_set:
        keep_spin_mask[v_s] = False
    if interior_margin > 0.0 and mod_calc.bc_x == "open":
        xs = mod_calc.site_positions[:, 0]
        xmin, xmax = float(np.min(xs)), float(np.max(xs))
        keep_spin_mask &= (xs >= xmin + float(interior_margin) - 1e-9) & (
            xs <= xmax - float(interior_margin) + 1e-9
        )

    if ligand_couplings is not None:
        for idx_lig, bonds_lig in enumerate(ligand_couplings):
            b_sum = np.zeros(3, dtype=np.float64)
            for s_idx, a_ten in bonds_lig:
                a_m = (
                    float(a_ten) * np.eye(3, dtype=np.float64)
                    if isinstance(a_ten, (int, float))
                    else (
                        np.diag(np.asarray(a_ten, dtype=np.float64))
                        if np.asarray(a_ten).shape == (3,)
                        else np.asarray(a_ten, dtype=np.float64).reshape(3, 3)
                    )
                )
                b_sum += a_m @ moments_muB[int(s_idx)]
            nuclear_sites_b_int.append(b_sum)
            nuclear_labels.append(f"ligand_{idx_lig}")
    elif pg == "onsite":
        for s_i in range(mod_calc.n_sites):
            if keep_spin_mask[s_i]:
                nuclear_sites_b_int.append(a_base @ moments_muB[s_i])
                nuclear_labels.append(f"site_{s_i}")
    elif pg == "bond_midpoint":
        for idx_b, b in enumerate(mod_calc.bonds):
            if keep_spin_mask[b.u] and keep_spin_mask[b.v]:
                nuclear_sites_b_int.append(0.5 * a_base @ (moments_muB[b.u] + moments_muB[b.v]))
                nuclear_labels.append(f"bond_{b.u}_{b.v}")
    elif pg == "dimer_bridging":
        if mod_calc.family != "shastry_sutherland_2d":
            raise ValueError("probe_geometry='dimer_bridging' is specific to shastry_sutherland_2d.")
        # Each 11B-like site sits above an intradimer bond (primary weight 0.70 on own dimer + 0.15 on nearest orthogonal neighbors)
        inter_adj: Dict[int, List[int]] = {s: [] for s in range(mod_calc.n_sites)}
        for b in mod_calc.bonds:
            if b.kind != "dimer":
                inter_adj[b.u].append(b.v)
                inter_adj[b.v].append(b.u)
        for d_i, (u_d, v_d) in enumerate(mod_calc.dimer_pairs):
            if not (keep_spin_mask[u_d] and keep_spin_mask[v_d]):
                continue
            b_loc = 0.5 * a_base @ (moments_muB[u_d] + moments_muB[v_d])
            ext_nbrs = [w for w in (inter_adj[u_d] + inter_adj[v_d]) if w not in (u_d, v_d)]
            if ext_nbrs:
                b_loc = b_loc + (0.25 / float(len(ext_nbrs))) * a_base @ np.sum(moments_muB[ext_nbrs], axis=0)
            nuclear_sites_b_int.append(b_loc)
            nuclear_labels.append(f"dimer_{d_i}")
    else:
        raise ValueError(
            f"Unknown probe_geometry {probe_geometry!r}; expected 'onsite', 'bond_midpoint', 'dimer_bridging', or explicit ligand_couplings."
        )

    if not nuclear_sites_b_int:
        raise ValueError("No active nuclear probe sites remained after vacancy / interior_margin filtering.")

    # Cluster internal fields into distinct superlattice sublattice components
    grouped: List[Dict[str, Any]] = []
    n_nuc = len(nuclear_sites_b_int)
    for b_vec, lbl in zip(nuclear_sites_b_int, nuclear_labels):
        placed = False
        for g_entry in grouped:
            if float(np.linalg.norm(b_vec - g_entry["b_sum"] / float(g_entry["count"]))) <= float(field_grouping_tol_T):
                g_entry["b_sum"] = g_entry["b_sum"] + b_vec
                g_entry["count"] += 1
                g_entry["sites"].append(lbl)
                placed = True
                break
        if not placed:
            grouped.append({"b_sum": b_vec.copy(), "count": 1, "sites": [lbl]})

    grouped.sort(key=lambda g: float(g["b_sum"][2] / float(g["count"])))
    dist_tuples: List[Tuple[float, List[float]]] = []
    sublattice_lines: List[Dict[str, Any]] = []
    probe = nmr_probe if nmr_probe is not None else NMRProbe(isotope, nu_Q_MHz=nu_Q_MHz, eta=eta, K_iso=K_orbital)
    gamma_abs = abs(float(probe.system.gamma_MHz_per_T))
    b_ext_vec = (0.0, 0.0, float(b_ext_T))
    k_mat = np.asarray(probe.system.knight_tensor, dtype=np.float64)

    for g_entry in grouped:
        cnt = int(g_entry["count"])
        wt = float(cnt) / float(n_nuc)
        b_mean = g_entry["b_sum"] / float(cnt)
        dist_tuples.append((wt, b_mean.tolist()))
        b_eff_vec = (np.eye(3, dtype=np.float64) + k_mat) @ np.asarray(b_ext_vec, dtype=np.float64) + b_mean
        sublattice_lines.append(
            {
                "multiplicity": cnt,
                "weight": wt,
                "b_int_T": b_mean.tolist(),
                "b_int_z_T": float(b_mean[2]),
                "approx_larmor_freq_MHz": gamma_abs * float(np.linalg.norm(b_eff_vec)),
                "sites": g_entry["sites"],
            }
        )

    if freqs_MHz is None:
        larmors = [ln["approx_larmor_freq_MHz"] for ln in sublattice_lines]
        nu_q_eff = abs(float(nu_Q_MHz))
        if getattr(probe.system, "nu_Q_tensor_MHz", None) is not None:
            q_eigs = np.linalg.eigvalsh(np.asarray(probe.system.nu_Q_tensor_MHz, dtype=np.float64))
            nu_q_eff = max(nu_q_eff, float(np.max(np.abs(q_eigs))))
        elif hasattr(probe.system, "nu_Q_MHz"):
            nu_q_eff = max(nu_q_eff, abs(float(probe.system.nu_Q_MHz)))
        q_pad = max(1.5, 1.5 * nu_q_eff * max(0.0, float(probe.isotope.spin) - 0.5))
        span_pad = max(6.0 * float(fwhm_MHz), q_pad, 0.25 * (max(larmors) - min(larmors) + 1.0))
        f_lo = max(0.05, min(larmors) - span_pad)
        f_hi = max(larmors) + span_pad
        f_grid = np.linspace(f_lo, f_hi, 601, dtype=np.float64)
    else:
        f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)

    spec_out = probe.system.frequency_spectrum(
        f_grid,
        b_ext_T=b_ext_vec,
        internal_field_distribution=dist_tuples,
        fwhm_MHz=fwhm_MHz,
    )

    uniform = is_full_torus and not mod_calc.vacancy_sites and not np.any(mod_calc.local_hz)
    if abs(pin_used) > 0.0 and auto_pinned:
        sym_note = (
            f"Applied infinitesimal sublattice symmetry-breaking pinning_field = {pin_used:.4g} on periodic torus "
            "to select a single broken-symmetry plateau crystal state out of the quasi-degenerate translational manifold "
            + ("(pass pinning_field=0.0 to inspect the unsplit translationally symmetric torus average)." if uniform else "(pass pinning_field=0.0 for the state without it).")
        )
    elif abs(pin_used) > 1.0e-15 or not is_full_torus:
        sym_note = f"Explicit pinning_field = {pin_used:.4g} used."
    elif uniform and float(np.ptp(sz_sites)) <= 1.0e-6:
        sym_note = (
            "Unpinned periodic torus: exact translational symmetry [H, T_a] = 0 enforces uniform <S_i^z> = m in a ground state without "
            "degeneracy; pass pinning_field > 0 (or open/cylinder boundaries) to resolve spontaneous superlattice NMR splitting."
        )
    elif uniform:
        sym_note = (
            "Unpinned periodic torus with several ground states in this sector: <S_i^z> is that of one of them, and translations "
            "give others; only the mean over the sites is m. Pass pinning_field > 0 to select a state."
        )
    else:
        cause = "Removed sites break" if mod_calc.vacancy_sites else "The fields of the single sites break"
        sym_note = f"Unpinned periodic torus. {cause} its translational symmetry: <S_i^z> differs from site to site."

    return {
        "family": mod_calc.family,
        "geometry_tag": mod_calc.geometry_tag,
        "target_m_over_msat": oya["target_m_over_msat"],
        "actual_m_over_msat": float(sec_res["magnetization_m_over_msat"]),
        "oya_audit": oya,
        "pinning_field_used": pin_used,
        "translational_symmetry_note": sym_note,
        "isotope": probe.isotope.symbol,
        "nuclear_spin_I": probe.isotope.spin,
        "gamma_MHz_per_T": probe.isotope.gamma_MHz_per_T,
        "b_ext_T": float(b_ext_T),
        "probe_geometry": pg if ligand_couplings is None else "custom_ligand_couplings",
        "num_distinct_nmr_sites": len(sublattice_lines),
        "sublattice_internal_fields": sublattice_lines,
        "local_sz": sz_sites.tolist(),
        "szz_ordering_peak": sec_res.get("szz_ordering_peak"),
        "freqs_MHz": spec_out["freqs_MHz"].tolist() if "freqs_MHz" in spec_out else f_grid.tolist(),
        "intensity": spec_out["intensity"].tolist(),
        "transitions": spec_out.get("transitions", []),
    }


def render_frustrated_plateaus_nmr_html(output_path: str | Path | None = None) -> str:
    """
    Loads (and optionally writes to `output_path`) the zero-CDN standalone interactive HTML/Canvas
    explorer `docs/frustrated_plateaus_nmr_explorer.html` covering Triangular `1/3` (`uud`) quantum
    vs. classical thermal order-by-disorder plateaus, Kagome `7/9` localized-magnon hexagon crystal
    & `Delta m = 2/9` jump, Shastry-Sutherland orthogonal-dimer (`J`, `J'`) `chi = 1` CAMPS, and
    high-field superlattice NMR line splitting (`59Co`, `11B`, `63Cu`).
    """
    repo_html = Path(__file__).resolve().parents[2] / "docs" / "frustrated_plateaus_nmr_explorer.html"
    if not repo_html.is_file():
        raise FileNotFoundError(f"Interactive HTML explorer not found at {repo_html}")
    html_text = repo_html.read_text(encoding="utf-8")
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text
