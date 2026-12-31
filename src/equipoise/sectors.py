# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Exact Conserved-Symmetry Sector Decomposition & Inter-Sector Dynamical / Thermal Solvers
(`equipoise.sectors`)
========================================================================================

Provides a unified algebraic layer strictly restricted to **exact conserved quantum-number
sectors** `H = (+) _q H_q` satisfying `||[H, P_q]|| == 0`:

1. **`SectorDecomposition`**:
   - Verifies exact symmetry conservation (`||[H, Q]|| == 0` / block leakage `|| (I - P_q) H P_q || <= tol`)
     at construction and deterministically refuses broken-symmetry Hamiltonians via
     `SectorConservationError(SolverRefusalError)`.
   - Never conflates non-conserved Crystal-Electric-Field (CEF) excited multiplets (`[H, P_n] != 0`
     under exchange) with conserved sectors; multi-level CEF + exchange systems belong to
     `LocalMultipletExpansion` in `equipoise.multiplet_lattice`.
   - Built-in decompositions:
     * `SectorDecomposition.from_u1_sz(spec)` — exact `U(1)_{S^z}` magnetization sectors
       `2 S_tot^z = m` across `d = 2` spin-1/2 (`heisenberg_xyz_chain`, axial `kitaev_heisenberg`
       at `K = 0`) and `d = 3` Spin-1 (`spin1_haldane_chain` with `D (S_i^z)^2`, `beta_bq`, `hz`,
       and optional vacancies).
     * `SectorDecomposition.from_kitaev_flux(spec)` — exact `Z_2` plaquette-flux sectors `{W_p}`
       on `kitaev_honeycomb` clusters, paired with a head-to-head cross-check adapter against the
       exact free-Majorana 2-vison Bogoliubov flux-quench determinant (`KitaevHoneycombModel`).

2. **`InterSectorOperator` (`O = sum_{q -> q'} O_{q' <- q}`)**:
   - Stores and evaluates **only non-zero selection-rule blocks** `P_{q'} O P_q : H_q -> H_{q'}`
     (e.g. `Delta(2 S^z) = +2` for `S_q^+`, `-2` for `S_q^-`, `{0, +2, -2}` for tilted-`g`
     magnetic moments `M_{q,alpha}`, and the unique 2-vison-flipped flux sector `q' = tau_{j,gamma}(q)`
     for Kitaev spin operators `sigma_j^gamma`).

3. **`SectorResolvedThermalSolver`**:
   - Combines sector partition functions `Z(beta) = sum_q Z_q(beta)` via overflow-safe `log-sum-exp`.
   - Clearly separates:
     * `method="exact_sector_lehmann"` (`is_exact=True`): full diagonalization of every sector `H_q`,
       yielding exact Kubo susceptibilities `chi_{ab}(T)` and exact Lehmann dynamical spectra
       `S_{AB}(omega; T)`,
     * `method="sector_ftlm"` (`is_exact=False`): two-sector Finite-Temperature Lanczos estimator
       combining deterministic low-eigenstate deflation with unit-modulus random trace vectors on the
       orthogonal complement, explicitly reporting Leave-One-Out Jackknife 1-sigma statistical error
       bars and a Krylov-dimension convergence audit (never claiming finite-Krylov results are exact).
   - Explicitly separates bare lattice spin susceptibility (`chi_spin_emu_per_mol`) from any external
     residual Van Vleck tensor (`chi_vv_emu_per_mol`) to prevent `chi_VV` double-counting.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import PauliSumTable
from .kitaev import KitaevHoneycombModel
from .lab import SolverRefusalError, SpinModelSpec, build_pauli_hamiltonian
from .single_ion import _expm1c, spin_matrices
from .stm import scoped_solver_run, stm_check_stopped
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)


class SectorConservationError(SolverRefusalError):
    """Raised when an independent sector decomposition is requested for a broken symmetry (`||[H, P_q]|| != 0`)."""

    def __init__(self, message: str, structured: Mapping[str, Any] | None = None) -> None:
        payload = dict(structured) if structured is not None else {
            "error": "sector_conservation_violated",
            "reason": str(message),
            "recommended_alternatives": ["ftlm", "purification", "metts", "local_multiplet_expansion"],
        }
        super().__init__(str(message), payload)


def _resolve_energy_scale_mev(spec: SpinModelSpec, energy_unit: str | None) -> Tuple[str, float]:
    if energy_unit is not None:
        u = str(energy_unit)
    elif isinstance(spec.metadata, Mapping) and "energy_unit" in spec.metadata:
        u = str(spec.metadata["energy_unit"])
    else:
        u = "meV"
    return u, float(energy_to_mev(1.0, u))


def _resolve_g_And_vv(
    spec: SpinModelSpec,
    *,
    g_tensor_override: np.ndarray | None = None,
    van_vleck_override_emu_per_mol: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if g_tensor_override is not None:
        g_mat = np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
    elif isinstance(spec.metadata, Mapping) and spec.metadata.get("g_tensor_override") is not None:
        g_mat = np.asarray(spec.metadata["g_tensor_override"], dtype=np.float64).reshape(3, 3)
    elif (
        isinstance(spec.metadata, Mapping)
        and isinstance(spec.metadata.get("operator_dictionary"), Mapping)
        and "g_tensor" in spec.metadata["operator_dictionary"]
    ):
        g_mat = np.asarray(spec.metadata["operator_dictionary"]["g_tensor"], dtype=np.float64).reshape(3, 3)
    else:
        exp_keys = (
            set(spec.metadata.get("explicit_keys", []))
            if isinstance(spec.metadata, Mapping)
            else set()
        )
        if (
            abs(spec.g_ab - 1.0) > 1.0e-15
            or abs(spec.g_c - 1.0) > 1.0e-15
            or "g_ab" in exp_keys
            or "g_c" in exp_keys
        ):
            g_raw = spec.resolved_g_tensor()
            g_mat = np.asarray(g_raw if g_raw.shape == (3, 3) else g_raw[0], dtype=np.float64)
        else:
            g_mat = 2.0 * np.eye(3, dtype=np.float64)

    if van_vleck_override_emu_per_mol is not None:
        vv_mat = np.asarray(van_vleck_override_emu_per_mol, dtype=np.float64).reshape(3, 3)
    elif (
        isinstance(spec.metadata, Mapping)
        and isinstance(spec.metadata.get("operator_dictionary"), Mapping)
        and "van_vleck_chi_emu_per_mol" in spec.metadata["operator_dictionary"]
    ):
        vv_mat = np.asarray(
            spec.metadata["operator_dictionary"]["van_vleck_chi_emu_per_mol"],
            dtype=np.float64,
        ).reshape(3, 3)
    else:
        vv_mat = np.zeros((3, 3), dtype=np.float64)
    return g_mat, vv_mat


# ============================================================================
# 1. Conserved Sector Blocks & `SectorDecomposition`
# ============================================================================


def _honeycomb_positions(l1: int, l2: int) -> np.ndarray:
    """Positions of all sites of the honeycomb cluster, in units of the cell vector."""
    hc = KitaevHoneycombModel(l1, l2)
    a1 = np.array([1.0, 0.0], dtype=np.float64)
    a2 = np.array([0.5, 0.5 * math.sqrt(3.0)], dtype=np.float64)
    tau = -(a1 + a2) / 3.0  # the B site of the cell: z bond (r, r), x bond to r + a1, y bond to r + a2
    pos = np.zeros((2 * l1 * l2, 2), dtype=np.float64)
    for r1 in range(l1):
        for r2 in range(l2):
            pos[hc.site_index(r1, r2, 0)] = r1 * a1 + r2 * a2
            pos[hc.site_index(r1, r2, 1)] = r1 * a1 + r2 * a2 + tau
    return pos


def _positions_of_kept_sites(pos: np.ndarray, sp: SpinModelSpec, n_kept: int) -> np.ndarray:
    """Rows of `pos` without the vacancies. A site next to a vacancy keeps its own position."""
    if pos.shape[0] != n_kept:
        gone = set(int(v) for v in (sp.vacancy_sites or ()))
        pos = pos[[i for i in range(pos.shape[0]) if i not in gone]]
    if pos.shape[0] != n_kept:
        raise ValueError(f"The model has {n_kept} spins, but positions of {pos.shape[0]} sites.")
    return np.array(pos, dtype=np.float64)


def _spec_in_user_site_order(sp: SpinModelSpec) -> SpinModelSpec:
    """
    A copy of `sp` without `optimize_1d_ordering`. The internal order only helps matrix-product states; a full
    diagonalization needs no such order, and sites, positions and orbitals then keep the numbers of the user.
    """
    if not (sp.optimize_1d_ordering and sp.family in ("custom_spin_lattice", "custom_fermion_lattice")):
        return sp
    out = copy.copy(sp)
    out.optimize_1d_ordering = False
    return out


@dataclass
class ConservedSectorBlock:
    """Single conserved symmetry sector `H_q` of dimension `dim`."""

    index: int
    label: Tuple[int, ...]
    label_str: str
    dim: int
    apply_h_meV: Callable[[np.ndarray], np.ndarray]
    build_dense_h_meV: Callable[[], np.ndarray]
    basis_states: np.ndarray | None = None  # integer computational basis indices (for U(1) sectors)
    isometry_full: np.ndarray | None = None  # (D_full x dim) orthonormal projector columns (for stabilizer sectors)


@dataclass
class SectorDecomposition:
    """
    Verified block-diagonal decomposition `H = (+)_q H_q` for an exact conserved symmetry
    satisfying `||[H, P_q]|| == 0`.
    """

    symmetry_kind: str
    num_sites: int
    local_dim: int
    total_hilbert_dim: int
    energy_unit: str
    commutator_leakage_norm: float
    sectors: Tuple[ConservedSectorBlock, ...]
    site_positions: np.ndarray  # (num_sites, spatial_dim)
    g_tensor: np.ndarray  # (3, 3)
    van_vleck_chi_emu_per_mol: np.ndarray  # (3, 3) external unkept-level VV only (NOT yet added to bare spin chi!)
    metadata: Dict[str, Any]

    @property
    def num_sectors(self) -> int:
        return len(self.sectors)

    @property
    def sector_dims(self) -> Tuple[int, ...]:
        return tuple(int(s.dim) for s in self.sectors)

    @property
    def dimension_sum_verified(self) -> bool:
        return sum(int(s.dim) for s in self.sectors) == int(self.total_hilbert_dim)

    def sector_by_label(self, label: Tuple[int, ...]) -> ConservedSectorBlock | None:
        key = tuple(int(x) for x in label)
        for s in self.sectors:
            if s.label == key:
                return s
        return None

    @classmethod
    def from_u1_sz(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        energy_unit: str | None = None,
        g_tensor: np.ndarray | None = None,
        van_vleck_chi_emu_per_mol: np.ndarray | None = None,
        tol: float = 1.0e-12,
    ) -> "SectorDecomposition":
        """
        Builds an exact `U(1)_{S^z}` magnetization sector decomposition (`2 S_tot^z = m`)
        for `d = 2` spin-1/2 or `d = 3` Spin-1 lattice models, deterministically refusing
        via `SectorConservationError` whenever `[H, S_tot^z] != 0`.
        """
        sp = _spec_in_user_site_order(spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec)))
        e_unit, e_scale = _resolve_energy_scale_mev(sp, energy_unit)
        g_mat, vv_mat = _resolve_g_And_vv(
            sp,
            g_tensor_override=g_tensor,
            van_vleck_override_emu_per_mol=van_vleck_chi_emu_per_mol,
        )

        if sp.is_spin1:
            return cls._build_spin1_u1_sz(
                sp,
                e_unit=e_unit,
                e_scale=e_scale,
                g_mat=g_mat,
                vv_mat=vv_mat,
                tol=tol,
            )
        return cls._build_spin_half_u1_sz(
            sp,
            e_unit=e_unit,
            e_scale=e_scale,
            g_mat=g_mat,
            vv_mat=vv_mat,
            tol=tol,
        )

    @classmethod
    def _build_spin_half_u1_sz(
        cls,
        sp: SpinModelSpec,
        *,
        e_unit: str,
        e_scale: float,
        g_mat: np.ndarray,
        vv_mat: np.ndarray,
        tol: float,
    ) -> "SectorDecomposition":
        if not sp.is_frustrated_2d_spin and sp.family not in (
            "heisenberg_xyz_chain",
            "kitaev_honeycomb",
            "kitaev_heisenberg",
            "jkgamma_j3",
            "toric_code_2d",
            "hyperhoneycomb_3d",
            "custom_spin_lattice",
        ):
            raise SectorConservationError(
                f"Spin-1/2 U(1)_Sz decomposition does not apply to model family {sp.family!r}."
            )
        from .ftlm import _compact_vacancy_pauli_table

        h_tab, _, _ = build_pauli_hamiltonian(sp)
        h_tab = _compact_vacancy_pauli_table(h_tab, sp)  # a removed site leaves no free spin behind
        n_sites = int(h_tab.num_qubits)
        if n_sites > 20:
            raise ValueError(
                f"Full U(1)_Sz enumeration across all magnetization sectors requires P <= 20 (got P = {n_sites})."
            )

        # Condition A: Exact polynomial-time algebraic verification of ||[H, S_tot^z]||_HS == 0!
        # In the Pauli representation, [P_m, sum_j Z_j] == 0 for every independent Pauli string iff wait:
        # distinct Pauli strings in H could cancel, so construct exact S_tot^z PauliSumTable and deduplicated
        # commutator norm! Each term P_m = X^{x_m} Z^{z_m} has [P_m, sum_j (1/2) Z_j]:
        # Wait: Z_j anticommutes with P_m iff x_m[j] == 1, yielding [P_m, (1/2) Z_j] = -x_m[j] * P_m * Z_j!
        # Better yet: compute exact commutator Pauli terms and combine duplicate Pauli strings before taking HS norm!
        comm_map: Dict[Tuple[bytes, bytes], complex] = {}
        pauli_mult = {
            # (x, z) * (0, 1) [i.e. * Z]:
            # I * Z = Z (+1), X * Z = -i Y -> x=1,z=1, phase=-1j; Z * Z = I (+1); Y(=iXZ? In camps: (1,1) is Y)
            # Check `[P, Z]`: [I, Z]=0, [Z, Z]=0, [X, Z] = -2i Y, [Y, Z] = +2i X!
        }
        _ = pauli_mult
        sw = e_scale * h_tab.signed_weights()
        for m_idx in range(h_tab.num_terms):
            w_m = float(sw[m_idx])
            if abs(w_m) <= 1.0e-15:
                continue
            xb = h_tab.x_bits[m_idx]
            zb = h_tab.z_bits[m_idx]
            nz_x = np.flatnonzero(xb)
            for q in nz_x:
                # At site q, xb[q] == 1:
                # if zb[q] == 0 (Pauli X): [X, 0.5 Z] = -i Y -> new (x=1, z=1), coeff = -1j * w_m
                # if zb[q] == 1 (Pauli Y): [Y, 0.5 Z] = +i X -> new (x=1, z=0), coeff = +1j * w_m
                zb_new = zb.copy()
                if int(zb[q]) == 0:
                    zb_new[q] = 1
                    c_add = -1j * w_m
                else:
                    zb_new[q] = 0
                    c_add = +1j * w_m
                key = (xb.tobytes(), zb_new.tobytes())
                comm_map[key] = comm_map.get(key, 0.0j) + c_add

        comm_hs_sq = sum(float((v.real ** 2) + (v.imag ** 2)) for v in comm_map.values())
        comm_norm = math.sqrt(comm_hs_sq)
        if comm_norm > float(tol):
            raise SectorConservationError(
                f"Refusing U(1)_Sz sector decomposition for {sp.family!r}: "
                f"||[H, S_tot^z]||_HS = {comm_norm:.4e} meV > tol ({tol:.1e} meV)."
            )

        # Partition computational basis states `0 .. 2^N - 1` (big-endian: bit `N-1-j` is site `j`,
        # where bit 0 -> |up> (+1/2) and bit 1 -> |down> (-1/2), matching Pauli Z = diag(+1, -1))!
        total_dim = 1 << n_sites
        all_states = np.arange(total_dim, dtype=np.uint32)
        n_down_arr = np.bitwise_count(all_states)  # number of '1' bits (|down>)
        # 2 * S_tot^z = N_up - N_down = (N - N_down) - N_down = N - 2 * N_down
        order = np.argsort(n_down_arr, kind="stable")

        # Pre-extract non-zero Pauli strings in big-endian bitmask form
        x_masks_list: List[int] = []
        z_masks_list: List[int] = []
        phases_list: List[complex] = []
        for m_idx in range(h_tab.num_terms):
            w_m = float(sw[m_idx])
            if abs(w_m) <= 1.0e-15:
                continue
            xm = 0
            zm = 0
            ph = complex(w_m, 0.0)
            for q in range(n_sites):
                bit = 1 << (n_sites - 1 - q)
                xq = int(h_tab.x_bits[m_idx, q])
                zq = int(h_tab.z_bits[m_idx, q])
                if xq == 1 and zq == 0:
                    xm |= bit
                elif xq == 0 and zq == 1:
                    zm |= bit
                elif xq == 1 and zq == 1:
                    xm |= bit
                    zm |= bit
                    ph *= 1j  # Y |0> = +i |1>, Y |1> = -i |0>; wait: Z first then X: X(Z|0>)=|1> (*i = +i|1>), X(Z|1>)=-|0> (*i = -i|0>)!
            x_masks_list.append(xm)
            z_masks_list.append(zm)
            phases_list.append(ph)

        x_masks = np.asarray(x_masks_list, dtype=np.uint32)
        z_masks = np.asarray(z_masks_list, dtype=np.uint32)
        term_phases = np.asarray(phases_list, dtype=np.complex128)

        # Locate sector slices for n_down = N, N-1, ..., 0 (so two_sz = -N, -N+2, ..., +N ascending!)
        counts = np.bincount(n_down_arr, minlength=n_sites + 1)
        offsets = np.zeros(n_sites + 2, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])

        inv_pos = np.empty(total_dim, dtype=np.int32)
        sectors_out: List[ConservedSectorBlock] = []
        sec_idx = 0
        for n_dn in range(n_sites, -1, -1):
            two_sz = n_sites - 2 * n_dn
            st_slice = np.sort(order[offsets[n_dn] : offsets[n_dn + 1]]).astype(np.uint32)
            d_sec = int(st_slice.size)
            if d_sec == 0:
                continue
            inv_pos[st_slice] = np.arange(d_sec, dtype=np.int32)

            def _make_spin_half_closures(
                basis_u32: np.ndarray,
            ) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[], np.ndarray]]:
                d_loc = int(basis_u32.size)
                # Build CSR/COO-like term action or fast vectorized lookup inside sector
                diag_vec = np.zeros(d_loc, dtype=np.complex128)
                off_rows_l: List[np.ndarray] = []
                off_cols_l: List[np.ndarray] = []
                off_vals_l: List[np.ndarray] = []
                cols_idx = np.arange(d_loc, dtype=np.int32)
                for xm, zm, ph in zip(x_masks, z_masks, term_phases):
                    z_par = np.bitwise_count(basis_u32 & zm) & 1
                    sgn = np.where(z_par == 1, -1.0, 1.0)
                    vals = ph * sgn
                    if int(xm) == 0:
                        diag_vec += vals
                    else:
                        tgt = basis_u32 ^ xm
                        # Note: individual Pauli terms like X_i X_j = 0.5*(S^+ S^- + S^- S^+ + S^+ S^+ + S^- S^-)
                        # only keep states whose popcount stays equal to n_dn (S^+ S^+ cancels against -Y_i Y_j)!
                        keep = np.bitwise_count(tgt) == np.bitwise_count(basis_u32)
                        if np.any(keep):
                            r_idx = inv_pos[tgt[keep]]
                            off_rows_l.append(r_idx)
                            off_cols_l.append(cols_idx[keep])
                            off_vals_l.append(vals[keep])

                if off_rows_l:
                    off_r = np.concatenate(off_rows_l)
                    off_c = np.concatenate(off_cols_l)
                    off_v = np.concatenate(off_vals_l)
                else:
                    off_r = np.empty(0, dtype=np.int32)
                    off_c = np.empty(0, dtype=np.int32)
                    off_v = np.empty(0, dtype=np.complex128)

                def apply_h(v: np.ndarray) -> np.ndarray:
                    vc = np.asarray(v, dtype=np.complex128)
                    out = diag_vec * vc
                    if off_r.size > 0:
                        np.add.at(out, off_r, off_v * vc[off_c])
                    return out

                def build_dense() -> np.ndarray:
                    hd = np.diag(diag_vec.astype(np.complex128))
                    if off_r.size > 0:
                        np.add.at(hd, (off_r, off_c), off_v)
                    return 0.5 * (hd + hd.conj().T)

                return apply_h, build_dense

            ap_h, bd_h = _make_spin_half_closures(st_slice)
            sectors_out.append(
                ConservedSectorBlock(
                    index=sec_idx,
                    label=(int(two_sz),),
                    label_str=f"2Sz={two_sz:+d}",
                    dim=d_sec,
                    apply_h_meV=ap_h,
                    build_dense_h_meV=bd_h,
                    basis_states=st_slice.astype(np.int64),
                )
            )
            sec_idx += 1

        # Lattice coordinates
        has_explicit_positions = True
        if sp.site_positions is not None:
            pos = np.asarray(sp.site_positions, dtype=np.float64)
            if pos.ndim == 1:
                pos = pos.reshape(-1, 1)
        elif sp.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
            pos = _honeycomb_positions(sp.l1, sp.l2)
        elif sp.is_frustrated_2d_spin:
            pos = sp.to_frustrated_2d_model().site_positions.copy()
        elif sp.family == "hyperhoneycomb_3d":
            from .kitaev3d import KitaevHyperhoneycomb3D

            pos = np.asarray(KitaevHyperhoneycomb3D(int(sp.l1), int(sp.l2), int(sp.l3)).positions, dtype=np.float64)
        elif sp.family in ("custom_spin_lattice", "custom_graph"):
            has_explicit_positions = False
            n_full = int(sp.P)
            pos = np.arange(n_full, dtype=np.float64).reshape(n_full, 1)
        else:
            n_full = int(sp.P)
            pos = np.arange(n_full, dtype=np.float64).reshape(n_full, 1)
        pos = _positions_of_kept_sites(pos, sp, n_sites)

        return cls(
            symmetry_kind="u1_sz",
            num_sites=n_sites,
            local_dim=2,
            total_hilbert_dim=total_dim,
            energy_unit=e_unit,
            commutator_leakage_norm=comm_norm,
            sectors=tuple(sectors_out),
            site_positions=pos,
            g_tensor=g_mat,
            van_vleck_chi_emu_per_mol=vv_mat,
            metadata={"family": sp.family, "inv_pos": inv_pos, "has_explicit_positions": has_explicit_positions},
        )

    @classmethod
    def _build_spin1_u1_sz(
        cls,
        sp: SpinModelSpec,
        *,
        e_unit: str,
        e_scale: float,
        g_mat: np.ndarray,
        vv_mat: np.ndarray,
        tol: float,
    ) -> "SectorDecomposition":
        s1_mod = sp.to_spin1_model()
        # Condition A: Verify exact U(1)_Sz conservation on Spin-1 chain
        hx_mev = e_scale * math.hypot(float(s1_mod.hx), float(s1_mod.hy))
        if abs(hx_mev) > float(tol):
            raise SectorConservationError(
                f"Refusing U(1)_Sz sector decomposition for spin1_haldane_chain: transverse field "
                f"|(hx, hy)| = {hx_mev:.4e} meV breaks [H, S_tot^z] = 0."
            )

        n_full = int(s1_mod.n_sites)
        vac = set(int(v) for v in (sp.vacancy_sites or ()))
        active_coords = [i for i in range(n_full) if i not in vac]
        n_sites = len(active_coords)
        if n_sites == 0 or n_sites > 11:
            raise ValueError(
                f"Full Spin-1 U(1)_Sz multi-sector enumeration requires 1 <= L_active <= 11 (got {n_sites})."
            )
        coord_to_act = {c: idx for idx, c in enumerate(active_coords)}
        bonds: List[Tuple[int, int]] = []
        n_raw_bonds = n_full if s1_mod.periodic and n_full > 2 else n_full - 1
        for i in range(n_raw_bonds):
            j = (i + 1) % n_full
            if i in coord_to_act and j in coord_to_act and coord_to_act[i] != coord_to_act[j]:
                bonds.append((coord_to_act[i], coord_to_act[j]))

        j_mev = e_scale * float(s1_mod.J)
        beta_bq = float(s1_mod.beta_bq)
        d_mev = e_scale * float(s1_mod.D)
        hz_mev = e_scale * float(s1_mod.hz)

        # Verify local & bond operator commutator norm ||[h_bond, Sz_1 + Sz_2]||_F == 0!
        s1 = spin_matrices(1.0)
        sx, sy, sz = s1["Sx"], s1["Sy"], s1["Sz"]
        i3 = np.eye(3, dtype=np.complex128)
        s_dot = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
        h_bond = j_mev * (s_dot + beta_bq * (s_dot @ s_dot))
        sz_12 = np.kron(sz, i3) + np.kron(i3, sz)
        h_site = d_mev * (sz @ sz) - hz_mev * sz
        comm_norm = float(
            np.linalg.norm(h_bond @ sz_12 - sz_12 @ h_bond)
            + np.linalg.norm(h_site @ sz - sz @ h_site)
        )
        if comm_norm > float(tol):
            raise SectorConservationError(
                f"Refusing Spin-1 U(1)_Sz decomposition: operator commutator norm = {comm_norm:.4e} > {tol:.1e}."
            )

        # Base-3 encoding: state s in 0 .. 3^N - 1, digit_j in {0 -> m=+1, 1 -> m=0, 2 -> m=-1} (big-endian: 3^(N-1-j))
        total_dim = 3 ** n_sites
        pow3 = np.array([3 ** (n_sites - 1 - j) for j in range(n_sites)], dtype=np.int64)
        all_states = np.arange(total_dim, dtype=np.int64)
        digits = np.zeros((total_dim, n_sites), dtype=np.int8)
        tmp = all_states.copy()
        for j in range(n_sites - 1, -1, -1):
            digits[:, j] = (tmp % 3).astype(np.int8)
            tmp //= 3
        m_vals = 1 - digits  # +1, 0, -1
        sz_tot_arr = np.sum(m_vals, axis=1)  # integer S_tot^z in [-N, +N]
        sz_sq_sum = np.sum(m_vals * m_vals, axis=1)

        inv_pos = np.empty(total_dim, dtype=np.int32)
        sectors_out: List[ConservedSectorBlock] = []
        sec_idx = 0

        # Precompute 2-site bond matrix elements `(d1, d2) -> (d1', d2')` with `d1 + d2 == d1' + d2'`
        bond_diag = np.real(np.diag(h_bond)).reshape(3, 3)
        bond_off: List[Tuple[int, int, int, int, float]] = []
        for a in range(3):
            for b in range(3):
                col9 = 3 * a + b
                for ap in range(3):
                    for bp in range(3):
                        if (a, b) == (ap, bp):
                            continue
                        val = float(np.real(h_bond[3 * ap + bp, col9]))
                        if abs(val) > 1.0e-15:
                            bond_off.append((a, b, ap, bp, val))

        for sz_int in range(-n_sites, n_sites + 1):
            mask = sz_tot_arr == sz_int
            st_sec = all_states[mask]
            d_sec = int(st_sec.size)
            if d_sec == 0:
                continue
            inv_pos[st_sec] = np.arange(d_sec, dtype=np.int32)
            dig_sec = digits[st_sec]  # (d_sec, n_sites)
            diag_site = d_mev * sz_sq_sum[st_sec].astype(np.float64) - hz_mev * float(sz_int)
            diag_tot = diag_site.copy()
            for u, v in bonds:
                diag_tot += bond_diag[dig_sec[:, u], dig_sec[:, v]]

            off_r_l: List[np.ndarray] = []
            off_c_l: List[np.ndarray] = []
            off_v_l: List[np.ndarray] = []
            cols_idx = np.arange(d_sec, dtype=np.int32)
            for u, v in bonds:
                du = dig_sec[:, u]
                dv = dig_sec[:, v]
                p_u = int(pow3[u])
                p_v = int(pow3[v])
                for a, b, ap, bp, val in bond_off:
                    hit = (du == a) & (dv == b)
                    if np.any(hit):
                        tgt_st = st_sec[hit] + (ap - a) * p_u + (bp - b) * p_v
                        off_r_l.append(inv_pos[tgt_st])
                        off_c_l.append(cols_idx[hit])
                        off_v_l.append(np.full(int(np.sum(hit)), val, dtype=np.float64))

            if off_r_l:
                off_r = np.concatenate(off_r_l)
                off_c = np.concatenate(off_c_l)
                off_v = np.concatenate(off_v_l)
            else:
                off_r = np.empty(0, dtype=np.int32)
                off_c = np.empty(0, dtype=np.int32)
                off_v = np.empty(0, dtype=np.float64)

            def _make_s1_closures(
                dv_arr: np.ndarray,
                r_arr: np.ndarray,
                c_arr: np.ndarray,
                val_arr: np.ndarray,
            ) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[], np.ndarray]]:
                def apply_h(vec: np.ndarray) -> np.ndarray:
                    vc = np.asarray(vec, dtype=np.complex128)
                    out = dv_arr * vc
                    if r_arr.size > 0:
                        np.add.at(out, r_arr, val_arr * vc[c_arr])
                    return out

                def build_dense() -> np.ndarray:
                    hd = np.diag(dv_arr.astype(np.complex128))
                    if r_arr.size > 0:
                        np.add.at(hd, (r_arr, c_arr), val_arr)
                    return 0.5 * (hd + hd.conj().T)

                return apply_h, build_dense

            ap_h, bd_h = _make_s1_closures(diag_tot, off_r, off_c, off_v)
            two_sz = 2 * sz_int
            sectors_out.append(
                ConservedSectorBlock(
                    index=sec_idx,
                    label=(int(two_sz),),
                    label_str=f"Sz={sz_int:+d}",
                    dim=d_sec,
                    apply_h_meV=ap_h,
                    build_dense_h_meV=bd_h,
                    basis_states=st_sec,
                )
            )
            sec_idx += 1

        pos = np.asarray(active_coords, dtype=np.float64).reshape(n_sites, 1)
        return cls(
            symmetry_kind="u1_sz",
            num_sites=n_sites,
            local_dim=3,
            total_hilbert_dim=total_dim,
            energy_unit=e_unit,
            commutator_leakage_norm=comm_norm,
            sectors=tuple(sectors_out),
            site_positions=pos,
            g_tensor=g_mat,
            van_vleck_chi_emu_per_mol=vv_mat,
            metadata={"family": sp.family, "inv_pos": inv_pos, "pow3": pow3, "digits": digits},
        )

    @classmethod
    def from_kitaev_flux(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        energy_unit: str | None = None,
        g_tensor: np.ndarray | None = None,
        van_vleck_chi_emu_per_mol: np.ndarray | None = None,
        tol: float = 1.0e-12,
    ) -> "SectorDecomposition":
        """
        Builds an exact `Z_2` plaquette-flux sector decomposition `q = (W_0, ..., W_{K-1}) in {+1, -1}^K`
        on 2D honeycomb Kitaev models (`kitaev_honeycomb`, or `kitaev_heisenberg` / `jkgamma_j3` at the
        pure-Kitaev zero-field point), deterministically raising `SectorConservationError` whenever
        `max_p ||[H, W_p]||_HS > tol`.
        """
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        if sp.family not in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
            raise SectorConservationError(
                f"Kitaev Z_2 plaquette-flux decomposition requires honeycomb family, got {sp.family!r}."
            )
        e_unit, e_scale = _resolve_energy_scale_mev(sp, energy_unit)
        g_mat, vv_mat = _resolve_g_And_vv(
            sp,
            g_tensor_override=g_tensor,
            van_vleck_override_emu_per_mol=van_vleck_chi_emu_per_mol,
        )

        h_tab, w_tab, _ = build_pauli_hamiltonian(sp)
        p_qubits = int(h_tab.num_qubits)
        if w_tab is None or w_tab.num_terms == 0:
            raise SectorConservationError("No complete hexagonal plaquettes found on cluster.")

        # Condition A: Verify exact polynomial-time symplectic commutator ||[H, W_p]||_HS == 0 BEFORE building matrices!
        max_flux_comm = 0.0
        sw = e_scale * h_tab.signed_weights()
        w_signs = w_tab.signed_weights()
        for p_idx in range(w_tab.num_terms):
            wp_x = w_tab.x_bits[p_idx]
            wp_z = w_tab.z_bits[p_idx]
            # Symplectic inner product mod 2 between each H term and W_p:
            anti = ((h_tab.x_bits @ wp_z) + (h_tab.z_bits @ wp_x)) & 1
            c_norm = 2.0 * float(np.linalg.norm(sw[anti == 1]))
            max_flux_comm = max(max_flux_comm, c_norm)

        if max_flux_comm > float(tol):
            raise SectorConservationError(
                f"Refusing Kitaev Z_2 flux-sector decomposition for {sp.family!r}: "
                f"max_p ||[H, W_p]||_HS = {max_flux_comm:.4e} meV > tol ({tol:.1e} meV)."
            )
        if p_qubits > 12:
            raise ValueError(
                f"Explicit spin-space Z_2 flux-sector basis projection requires P <= 12 (got P = {p_qubits}); "
                f"use KitaevHoneycombModel Majorana sector reduction for larger clusters."
            )

        # Select maximal F_2-independent set of plaquette Pauli generators (on a torus prod_p W_p == +I, so K = N_p - 1)
        indep_plaq_indices: List[int] = []
        f2_rows: List[int] = []
        for p_idx in range(w_tab.num_terms):
            vec_bits = 0
            for q in range(p_qubits):
                if int(w_tab.x_bits[p_idx, q]):
                    vec_bits |= 1 << (2 * q)
                if int(w_tab.z_bits[p_idx, q]):
                    vec_bits |= 1 << (2 * q + 1)
            cur = vec_bits
            for r_piv in f2_rows:
                lsb = r_piv & -r_piv
                if cur & lsb:
                    cur ^= r_piv
            if cur != 0:
                f2_rows.append(cur)
                indep_plaq_indices.append(p_idx)

        total_dim = 1 << p_qubits
        idx_all = np.arange(total_dim, dtype=np.uint32)

        def _apply_pauli_on_cols(
            cols_mat: np.ndarray,
            wx: np.ndarray,
            wz: np.ndarray,
            weight: float = 1.0,
        ) -> np.ndarray:
            xm = 0
            zm = 0
            ph = complex(float(weight), 0.0)
            for q in range(p_qubits):
                bit = 1 << (p_qubits - 1 - q)
                xq = int(wx[q])
                zq = int(wz[q])
                if xq == 1 and zq == 0:
                    xm |= bit
                elif xq == 0 and zq == 1:
                    zm |= bit
                elif xq == 1 and zq == 1:
                    xm |= bit
                    zm |= bit
                    ph *= 1j
            z_par = np.bitwise_count(idx_all & np.uint32(zm)) & 1
            sgn = np.where(z_par == 1, -1.0, 1.0)
            perm = idx_all ^ np.uint32(xm)
            return (ph * sgn[perm])[:, None] * cols_mat[perm, :]

        def _apply_h_full_on_cols(cols_mat: np.ndarray) -> np.ndarray:
            out = np.zeros_like(cols_mat, dtype=np.complex128)
            for m_idx in range(h_tab.num_terms):
                w_m = float(sw[m_idx])
                if abs(w_m) <= 1.0e-15:
                    continue
                out += _apply_pauli_on_cols(cols_mat, h_tab.x_bits[m_idx], h_tab.z_bits[m_idx], w_m)
            return out

        wp_x_vecs: List[np.ndarray] = [w_tab.x_bits[p_idx].copy() for p_idx in indep_plaq_indices]
        wp_z_vecs: List[np.ndarray] = [w_tab.z_bits[p_idx].copy() for p_idx in indep_plaq_indices]
        wp_weights: List[float] = [float(w_signs[p_idx]) for p_idx in indep_plaq_indices]

        # Analytical O(2^P) split on the first plaquette generator W_0 (avoids 4096x4096 Accelerate ZHEEVD lwork bug!)
        wx0, wz0, wt0 = wp_x_vecs[0], wp_z_vecs[0], wp_weights[0]
        xm0 = 0
        zm0 = 0
        ph0 = complex(wt0, 0.0)
        for q in range(p_qubits):
            bit = 1 << (p_qubits - 1 - q)
            xq, zq = int(wx0[q]), int(wz0[q])
            if xq == 1 and zq == 0:
                xm0 |= bit
            elif xq == 0 and zq == 1:
                zm0 |= bit
            elif xq == 1 and zq == 1:
                xm0 |= bit
                zm0 |= bit
                ph0 *= 1j
        z_sgn0 = np.where((np.bitwise_count(idx_all & np.uint32(zm0)) & 1) == 1, -1.0, 1.0)
        if xm0 == 0:
            eig0 = np.real(ph0 * z_sgn0)
            pos_idx = np.flatnonzero(eig0 > 0.0)
            neg_idx = np.flatnonzero(eig0 < 0.0)
            v_pos0 = np.zeros((total_dim, pos_idx.size), dtype=np.complex128)
            v_pos0[pos_idx, np.arange(pos_idx.size)] = 1.0
            v_neg0 = np.zeros((total_dim, neg_idx.size), dtype=np.complex128)
            v_neg0[neg_idx, np.arange(neg_idx.size)] = 1.0
        else:
            partners = idx_all ^ np.uint32(xm0)
            reps = idx_all[idx_all < partners]
            reps_p = partners[idx_all < partners]
            amps = ph0 * z_sgn0[reps]  # W_0 |rep> = amps * |rep_p>
            inv_rt2 = 1.0 / math.sqrt(2.0)
            cols_r = np.arange(reps.size)
            v_pos0 = np.zeros((total_dim, reps.size), dtype=np.complex128)
            v_pos0[reps, cols_r] = inv_rt2
            v_pos0[reps_p, cols_r] = inv_rt2 * amps
            v_neg0 = np.zeros((total_dim, reps.size), dtype=np.complex128)
            v_neg0[reps, cols_r] = inv_rt2
            v_neg0[reps_p, cols_r] = -inv_rt2 * amps

        subspaces: List[Tuple[Tuple[int, ...], np.ndarray]] = []
        if v_pos0.shape[1] > 0:
            subspaces.append(((+1,), v_pos0))
        if v_neg0.shape[1] > 0:
            subspaces.append(((-1,), v_neg0))

        for wx_k, wz_k, wt_k in zip(wp_x_vecs[1:], wp_z_vecs[1:], wp_weights[1:]):
            next_subs: List[Tuple[Tuple[int, ...], np.ndarray]] = []
            for lbl, v_sub in subspaces:
                wv_sub = _apply_pauli_on_cols(v_sub, wx_k, wz_k, wt_k)
                w_sub = 0.5 * (v_sub.conj().T @ wv_sub)
                w_sub = w_sub + w_sub.conj().T
                ev_w, u_w = np.linalg.eigh(w_sub)
                pos_mask = ev_w > 0.0
                neg_mask = ~pos_mask
                if np.any(pos_mask):
                    next_subs.append((lbl + (+1,), v_sub @ u_w[:, pos_mask]))
                if np.any(neg_mask):
                    next_subs.append((lbl + (-1,), v_sub @ u_w[:, neg_mask]))
            subspaces = next_subs

        # Verify actual matrix block-leakage ||(I - V_q V_q^dag) H V_q||_F <= tol across all sectors!
        max_leak = 0.0
        sectors_out: List[ConservedSectorBlock] = []
        for s_idx, (lbl, v_q) in enumerate(subspaces):
            hv_q = _apply_h_full_on_cols(v_q)
            raw_qq = v_q.conj().T @ hv_q
            h_qq = 0.5 * (raw_qq + raw_qq.conj().T)
            resid = hv_q - v_q @ h_qq
            max_leak = max(max_leak, float(np.linalg.norm(resid)))

            def _make_flux_closures(h_block: np.ndarray) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[], np.ndarray]]:
                hb = h_block.copy()
                return (lambda vec, m=hb: m @ np.asarray(vec, dtype=np.complex128)), (lambda m=hb: m.copy())

            ap_h, bd_h = _make_flux_closures(h_qq)
            lbl_s = "W=(" + ",".join("+" if x > 0 else "-" for x in lbl) + ")"
            sectors_out.append(
                ConservedSectorBlock(
                    index=s_idx,
                    label=lbl,
                    label_str=lbl_s,
                    dim=int(v_q.shape[1]),
                    apply_h_meV=ap_h,
                    build_dense_h_meV=bd_h,
                    isometry_full=v_q,
                )
            )

        leak_metric = max(max_flux_comm, max_leak)
        if leak_metric > max(float(tol), 1.0e-10):
            raise SectorConservationError(
                f"Kitaev flux sector block leakage {leak_metric:.4e} meV exceeded tolerance."
            )

        pos = _positions_of_kept_sites(_honeycomb_positions(sp.l1, sp.l2), sp, p_qubits)

        return cls(
            symmetry_kind="kitaev_z2_flux",
            num_sites=p_qubits,
            local_dim=2,
            total_hilbert_dim=total_dim,
            energy_unit=e_unit,
            commutator_leakage_norm=leak_metric,
            sectors=tuple(sectors_out),
            site_positions=pos,
            g_tensor=g_mat,
            van_vleck_chi_emu_per_mol=vv_mat,
            metadata={
                "family": sp.family,
                "indep_plaq_x": wp_x_vecs,
                "indep_plaq_z": wp_z_vecs,
                "l1": sp.l1,
                "l2": sp.l2,
            },
        )

    @staticmethod
    def _pauli_z_charge_commutator_norm(
        h_tab: PauliSumTable,
        signed_weights_meV: np.ndarray,
        z_coeffs: np.ndarray,
    ) -> float:
        """
        Exact polynomial-time Hilbert-Schmidt norm `||[H, sum_q z_coeffs[q] Z_q]||_HS`
        evaluated symbolically on `PauliSumTable` without allocating `2^P` matrices.
        """
        comm_map: Dict[Tuple[bytes, bytes], complex] = {}
        zc = np.asarray(z_coeffs, dtype=np.float64)
        for m_idx in range(h_tab.num_terms):
            w_m = float(signed_weights_meV[m_idx])
            if abs(w_m) <= 1.0e-15:
                continue
            xb = h_tab.x_bits[m_idx]
            zb = h_tab.z_bits[m_idx]
            for q in np.flatnonzero(xb):
                cq = float(zc[int(q)])
                if abs(cq) <= 1.0e-16:
                    continue
                zb_new = zb.copy()
                if int(zb[int(q)]) == 0:
                    # [X, c_q Z] = -2i c_q Y
                    zb_new[int(q)] = 1
                    c_add = -2.0j * w_m * cq
                else:
                    # [Y, c_q Z] = +2i c_q X
                    zb_new[int(q)] = 0
                    c_add = +2.0j * w_m * cq
                key = (xb.tobytes(), zb_new.tobytes())
                comm_map[key] = comm_map.get(key, 0.0j) + c_add
        return math.sqrt(sum(float((v.real ** 2) + (v.imag ** 2)) for v in comm_map.values()))

    @classmethod
    def from_pauli_fermion_hamiltonian(
        cls,
        h_tab: PauliSumTable,
        *,
        const_shift_meV: float = 0.0,
        up_qubits: Sequence[int] = (),
        down_qubits: Sequence[int] = (),
        spin_qubits: Sequence[int] = (),
        spinless_qubits: Sequence[int] = (),
        mu_meV: float = 0.0,
        num_sites: int | None = None,
        energy_unit: str = "meV",
        family: str = "custom_fermion",
        site_positions: np.ndarray | None = None,
        g_tensor: np.ndarray | None = None,
        van_vleck_chi_emu_per_mol: np.ndarray | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        tol: float = 1.0e-12,
    ) -> "SectorDecomposition":
        """
        Builds a verified conserved-sector decomposition `H - mu N = (+)_q H_q` for Jordan-Wigner
        fermion and hybrid fermion-spin `PauliSumTable` Hamiltonians (`|0> <-> n_q = 0, Z_q = +1`;
        `|1> <-> n_q = 1, Z_q = -1`; for localized spin qubits `q in spin_qubits`, `2 S_q^z = +Z_q`).

        Supported exact symmetry classifications:
          - `"fermion_n_up_n_dn"`: canonical spinful `(N_up, N_dn)` conservation (`up_qubits`, `down_qubits`),
          - `"fermion_u1_n"`: spinless fermion number `(N_elec,)` conservation (`spinless_qubits`),
          - `"kondo_nc_sz"`: hybrid Kondo `(N_c, 2 S_tot^z)` conservation (`up_qubits`, `down_qubits`, `spin_qubits`).
        """
        p_qubits = int(h_tab.num_qubits)
        if p_qubits > 20:
            raise ValueError(
                f"Full multi-sector thermal enumeration requires P <= 20 qubits (got P = {p_qubits})."
            )
        up_q = tuple(int(q) for q in up_qubits)
        dn_q = tuple(int(q) for q in down_qubits)
        sp_q = tuple(int(q) for q in spin_qubits)
        sl_q = tuple(int(q) for q in spinless_qubits)

        sw = np.asarray(h_tab.signed_weights(), dtype=np.float64)
        if sl_q:
            if up_q or dn_q or sp_q:
                raise ValueError("spinless_qubits cannot be combined with up_qubits/down_qubits/spin_qubits.")
            sym_kind = "fermion_u1_n"
            n_orb = len(sl_q)
            ferm_q = tuple(sorted(sl_q))
            zc_n = np.zeros(p_qubits, dtype=np.float64)
            for q in sl_q:
                zc_n[q] = -0.5
            comm_norm = cls._pauli_z_charge_commutator_norm(h_tab, sw, zc_n)
            if comm_norm > float(tol):
                raise SectorConservationError(
                    f"Refusing spinless fermion U(1)_N sector decomposition for {family!r}: "
                    f"||[H, N_elec]||_HS = {comm_norm:.4e} meV > tol ({tol:.1e} meV)."
                )
        elif sp_q:
            if len(up_q) != len(dn_q) or len(up_q) == 0:
                raise ValueError("kondo_nc_sz requires equal non-empty up_qubits and down_qubits.")
            sym_kind = "kondo_nc_sz"
            n_orb = len(up_q)
            ferm_q = tuple(sorted(set(up_q) | set(dn_q)))
            zc_nc = np.zeros(p_qubits, dtype=np.float64)
            zc_sz = np.zeros(p_qubits, dtype=np.float64)
            for q in up_q:
                zc_nc[q] = -0.5
                zc_sz[q] = -0.25
            for q in dn_q:
                zc_nc[q] = -0.5
                zc_sz[q] = +0.25
            for q in sp_q:
                zc_sz[q] = +0.5
            c_nc = cls._pauli_z_charge_commutator_norm(h_tab, sw, zc_nc)
            c_sz = cls._pauli_z_charge_commutator_norm(h_tab, sw, zc_sz)
            comm_norm = max(c_nc, c_sz)
            if comm_norm > float(tol):
                raise SectorConservationError(
                    f"Refusing Kondo (N_c, 2Sz) sector decomposition for {family!r}: "
                    f"max(||[H, N_c]||_HS, ||[H, Sz]||_HS) = {comm_norm:.4e} meV > tol ({tol:.1e} meV)."
                )
        else:
            if len(up_q) != len(dn_q) or len(up_q) == 0:
                raise ValueError("fermion_n_up_n_dn requires equal non-empty up_qubits and down_qubits.")
            sym_kind = "fermion_n_up_n_dn"
            n_orb = len(up_q)
            ferm_q = tuple(sorted(set(up_q) | set(dn_q)))
            zc_up = np.zeros(p_qubits, dtype=np.float64)
            zc_dn = np.zeros(p_qubits, dtype=np.float64)
            for q in up_q:
                zc_up[q] = -0.5
            for q in dn_q:
                zc_dn[q] = -0.5
            c_up = cls._pauli_z_charge_commutator_norm(h_tab, sw, zc_up)
            c_dn = cls._pauli_z_charge_commutator_norm(h_tab, sw, zc_dn)
            comm_norm = max(c_up, c_dn)
            if comm_norm > float(tol):
                raise SectorConservationError(
                    f"Refusing (N_up, N_dn) sector decomposition for {family!r}: "
                    f"max(||[H, N_up]||_HS, ||[H, N_dn]||_HS) = {comm_norm:.4e} meV > tol ({tol:.1e} meV)."
                )

        total_dim = 1 << p_qubits
        all_states = np.arange(total_dim, dtype=np.uint32)

        def _mask_for_qubits(qs: Sequence[int]) -> np.uint32:
            m_val = 0
            for q in qs:
                m_val |= 1 << (p_qubits - 1 - int(q))
            return np.uint32(m_val)

        if sym_kind == "fermion_u1_n":
            m_sl = _mask_for_qubits(sl_q)
            n_sl_arr = np.bitwise_count(all_states & m_sl).astype(np.int32)
            labels_per_state = [(int(v),) for v in range(n_orb + 1)]
            _ = labels_per_state
            key_arr = n_sl_arr
            unique_keys: List[Tuple[int, Tuple[int, ...], str, int]] = [
                (n_e, (n_e,), f"N={n_e}", n_e) for n_e in range(n_orb + 1)
            ]
        elif sym_kind == "fermion_n_up_n_dn":
            m_up = _mask_for_qubits(up_q)
            m_dn = _mask_for_qubits(dn_q)
            n_up_arr = np.bitwise_count(all_states & m_up).astype(np.int32)
            n_dn_arr = np.bitwise_count(all_states & m_dn).astype(np.int32)
            stride = n_orb + 1
            key_arr = n_up_arr * stride + n_dn_arr
            unique_keys = [
                (nu * stride + nd, (nu, nd), f"(N_up={nu},N_dn={nd})", nu + nd)
                for nu in range(n_orb + 1)
                for nd in range(n_orb + 1)
            ]
        else:
            m_up = _mask_for_qubits(up_q)
            m_dn = _mask_for_qubits(dn_q)
            m_sp = _mask_for_qubits(sp_q)
            n_up_arr = np.bitwise_count(all_states & m_up).astype(np.int32)
            n_dn_arr = np.bitwise_count(all_states & m_dn).astype(np.int32)
            n_sp1_arr = np.bitwise_count(all_states & m_sp).astype(np.int32)
            nc_arr = n_up_arr + n_dn_arr
            two_sz_arr = (n_up_arr - n_dn_arr) + (len(sp_q) - 2 * n_sp1_arr)
            max_2sz = n_orb + len(sp_q)
            stride = 2 * max_2sz + 3
            key_arr = nc_arr * stride + (two_sz_arr + max_2sz)
            seen_pairs = sorted(
                set(zip(nc_arr.tolist(), two_sz_arr.tolist()))
            )
            unique_keys = [
                (nc * stride + (tsz + max_2sz), (int(nc), int(tsz)), f"(Nc={nc},2Sz={tsz:+d})", int(nc))
                for nc, tsz in seen_pairs
            ]

        # Pre-extract non-zero Pauli strings in big-endian bitmask form
        x_masks_list: List[int] = []
        z_masks_list: List[int] = []
        phases_list: List[complex] = []
        for m_idx in range(h_tab.num_terms):
            w_m = float(sw[m_idx])
            if abs(w_m) <= 1.0e-15:
                continue
            xm = 0
            zm = 0
            ph = complex(w_m, 0.0)
            for q in range(p_qubits):
                bit = 1 << (p_qubits - 1 - q)
                xq = int(h_tab.x_bits[m_idx, q])
                zq = int(h_tab.z_bits[m_idx, q])
                if xq == 1 and zq == 0:
                    xm |= bit
                elif xq == 0 and zq == 1:
                    zm |= bit
                elif xq == 1 and zq == 1:
                    xm |= bit
                    zm |= bit
                    ph *= 1j
            x_masks_list.append(xm)
            z_masks_list.append(zm)
            phases_list.append(ph)

        x_masks = np.asarray(x_masks_list, dtype=np.uint32)
        z_masks = np.asarray(z_masks_list, dtype=np.uint32)
        term_phases = np.asarray(phases_list, dtype=np.complex128)

        order = np.argsort(key_arr, kind="stable")
        sorted_keys = key_arr[order]
        inv_pos = np.empty(total_dim, dtype=np.int32)
        inv_sec = np.full(total_dim, -1, dtype=np.int32)

        sectors_out: List[ConservedSectorBlock] = []
        sec_idx = 0
        mu_f = float(mu_meV)
        c0_f = float(const_shift_meV)

        for k_code, lbl_tup, lbl_str, n_ferm_tot in unique_keys:
            lo = int(np.searchsorted(sorted_keys, k_code, side="left"))
            hi = int(np.searchsorted(sorted_keys, k_code, side="right"))
            if hi <= lo:
                continue
            st_slice = np.sort(order[lo:hi]).astype(np.uint32)
            d_sec = int(st_slice.size)
            inv_pos[st_slice] = np.arange(d_sec, dtype=np.int32)
            inv_sec[st_slice] = sec_idx

            base_shift = c0_f - mu_f * float(n_ferm_tot)

            def _make_ferm_closures(
                basis_u32: np.ndarray,
                s_id: int,
                shift_val: float,
            ) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[], np.ndarray]]:
                d_loc = int(basis_u32.size)
                diag_vec = np.full(d_loc, complex(shift_val, 0.0), dtype=np.complex128)
                off_rows_l: List[np.ndarray] = []
                off_cols_l: List[np.ndarray] = []
                off_vals_l: List[np.ndarray] = []
                cols_idx = np.arange(d_loc, dtype=np.int32)
                for xm, zm, ph in zip(x_masks, z_masks, term_phases):
                    z_par = np.bitwise_count(basis_u32 & zm) & 1
                    sgn = np.where(z_par == 1, -1.0, 1.0)
                    vals = ph * sgn
                    if int(xm) == 0:
                        diag_vec += vals
                    else:
                        tgt = basis_u32 ^ xm
                        keep = inv_sec[tgt] == s_id
                        if np.any(keep):
                            off_rows_l.append(inv_pos[tgt[keep]])
                            off_cols_l.append(cols_idx[keep])
                            off_vals_l.append(vals[keep])

                if off_rows_l:
                    off_r = np.concatenate(off_rows_l)
                    off_c = np.concatenate(off_cols_l)
                    off_v = np.concatenate(off_vals_l)
                else:
                    off_r = np.empty(0, dtype=np.int32)
                    off_c = np.empty(0, dtype=np.int32)
                    off_v = np.empty(0, dtype=np.complex128)

                def apply_h(v: np.ndarray) -> np.ndarray:
                    vc = np.asarray(v, dtype=np.complex128)
                    out = diag_vec * vc
                    if off_r.size > 0:
                        np.add.at(out, off_r, off_v * vc[off_c])
                    return out

                def build_dense() -> np.ndarray:
                    hd = np.diag(diag_vec.astype(np.complex128))
                    if off_r.size > 0:
                        np.add.at(hd, (off_r, off_c), off_v)
                    return 0.5 * (hd + hd.conj().T)

                return apply_h, build_dense

            ap_h, bd_h = _make_ferm_closures(st_slice, sec_idx, base_shift)
            sectors_out.append(
                ConservedSectorBlock(
                    index=sec_idx,
                    label=lbl_tup,
                    label_str=lbl_str,
                    dim=d_sec,
                    apply_h_meV=ap_h,
                    build_dense_h_meV=bd_h,
                    basis_states=st_slice.astype(np.int64),
                )
            )
            sec_idx += 1

        n_sites_eff = int(num_sites) if num_sites is not None else int(n_orb)
        pos_arr = (
            np.asarray(site_positions, dtype=np.float64)
            if site_positions is not None
            else np.arange(n_sites_eff, dtype=np.float64).reshape(n_sites_eff, 1)
        )
        g_mat = (
            2.0 * np.eye(3, dtype=np.float64)
            if g_tensor is None
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        )
        vv_mat = (
            np.zeros((3, 3), dtype=np.float64)
            if van_vleck_chi_emu_per_mol is None
            else np.asarray(van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3)
        )
        meta: Dict[str, Any] = {
            "family": str(family),
            "num_qubits": p_qubits,
            "n_orbitals": n_orb,
            "up_qubits": up_q,
            "down_qubits": dn_q,
            "spin_qubits": sp_q,
            "spinless_qubits": sl_q,
            "fermion_mode_qubits": ferm_q,
            "mu_meV": mu_f,
            "const_shift_meV": c0_f,
            "inv_pos": inv_pos,
            "inv_sec": inv_sec,
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))

        return cls(
            symmetry_kind=sym_kind,
            num_sites=n_sites_eff,
            local_dim=4 if sym_kind == "fermion_n_up_n_dn" else (8 if sym_kind == "kondo_nc_sz" else 2),
            total_hilbert_dim=total_dim,
            energy_unit=str(energy_unit),
            commutator_leakage_norm=comm_norm,
            sectors=tuple(sectors_out),
            site_positions=pos_arr,
            g_tensor=g_mat,
            van_vleck_chi_emu_per_mol=vv_mat,
            metadata=meta,
        )

    @classmethod
    def from_fermion_number(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        mu_meV: float = 0.0,
        energy_unit: str | None = None,
        g_tensor: np.ndarray | None = None,
        van_vleck_chi_emu_per_mol: np.ndarray | None = None,
        tol: float = 1.0e-12,
    ) -> "SectorDecomposition":
        """
        Builds an exact conserved particle-number / magnetization sector decomposition across all 7
        fermionic, impurity, Kondo, heavy-fermion, and multilayer Hubbard model families:
          - `(N_up, N_dn)` for `anderson_impurity_1d`, `hubbard_1d`, `hubbard_2d`,
            `periodic_anderson_1d`, and `multilayer_hubbard_2d`,
          - `U(1)_N` for spinless `tv_chain_1d`,
          - `(N_c, 2 S_tot^z)` for `kondo_lattice_1d`.
        """
        from .jkgamma import deduplicate_pauli_terms

        sp = _spec_in_user_site_order(spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec)))
        e_unit, e_scale = _resolve_energy_scale_mev(sp, energy_unit)
        g_mat, vv_mat = _resolve_g_And_vv(
            sp,
            g_tensor_override=g_tensor,
            van_vleck_override_emu_per_mol=van_vleck_chi_emu_per_mol,
        )

        fam = sp.family
        if sp.vacancy_sites:
            raise ValueError(f"The fermion sector decomposition of {fam!r} keeps a removed site as a free atom; vacancy_sites is not supported.")
        up_q: List[int] = []
        dn_q: List[int] = []
        sp_q: List[int] = []
        sl_q: List[int] = []

        if fam == "anderson_impurity_1d":
            im = sp.to_impurity_model()
            c0_raw, h_raw = im.build_pauli_hamiltonian(penalty_weight=0.0)
            n_sites = int(im.n_sites)
            up_q = [2 * i for i in range(n_sites)]
            dn_q = [2 * i + 1 for i in range(n_sites)]
            pos = np.arange(n_sites, dtype=np.float64).reshape(n_sites, 1)
        elif fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
            b_cub_chk = sp.resolved_b_cubic()
            if abs(float(b_cub_chk[0])) > 1.0e-14 or abs(float(b_cub_chk[1])) > 1.0e-14:
                raise SectorConservationError(
                    f"Transverse magnetic field (Bx={b_cub_chk[0]}, By={b_cub_chk[1]}) breaks spin-resolved "
                    f"(N_up, N_down) conservation on {fam!r}."
                )
            fm = sp.to_fermionic_model()
            c0_raw, h_raw = fm.physical_hamiltonian_pauli_table()
            n_sites = int(fm.n_sites)
            if fm.spinful:
                up_q = [2 * i for i in range(n_sites)]
                dn_q = [2 * i + 1 for i in range(n_sites)]
            else:
                sl_q = list(range(n_sites))
            if fm.is_2d:
                pos = np.array(
                    [[float(s // fm.ly), float(s % fm.ly)] for s in range(n_sites)],
                    dtype=np.float64,
                )
            else:
                pos = np.arange(n_sites, dtype=np.float64).reshape(n_sites, 1)
        elif fam == "periodic_anderson_1d":
            pm = sp.to_periodic_anderson_model()
            h_raw, c0_raw = pm.build_pauli_hamiltonian(penalty_weight=0.0)
            n_sites = int(pm.n_sites)
            # Orbital 2*i = c_i, orbital 2*i + 1 = f_i
            up_q = [2 * orb for orb in range(2 * n_sites)]
            dn_q = [2 * orb + 1 for orb in range(2 * n_sites)]
            pos = np.arange(n_sites, dtype=np.float64).reshape(n_sites, 1)
        elif fam == "multilayer_hubbard_2d":
            mm = sp.to_multilayer_hubbard_model()
            c0_raw, h_raw = mm.physical_hamiltonian_pauli_table()
            n_sites = int(mm.n_sites)
            up_q = [int(mm.mode_index(s, 0)) for s in range(n_sites)]
            dn_q = [int(mm.mode_index(s, 1)) for s in range(n_sites)]
            pos = np.array([list(mm.site_coords(s)) for s in range(n_sites)], dtype=np.float64)
        elif fam == "custom_fermion_lattice":
            fg = sp.to_fermion_graph()
            c0_raw, h_raw = fg.physical_hamiltonian_pauli_table()
            n_sites = int(fg.n_orbitals)
            if fg.spinful:
                up_q = [2 * i for i in range(n_sites)]
                dn_q = [2 * i + 1 for i in range(n_sites)]
            else:
                sl_q = list(range(n_sites))
            pos = fg.site_positions.copy()
        elif fam == "kondo_lattice_1d":
            km = sp.to_kondo_lattice_model()
            h_raw, c0_raw = km.build_pauli_hamiltonian(penalty_weight=0.0)
            n_sites = int(km.n_sites)
            up_q = [3 * i for i in range(n_sites)]
            dn_q = [3 * i + 1 for i in range(n_sites)]
            sp_q = [3 * i + 2 for i in range(n_sites)]
            pos = np.arange(n_sites, dtype=np.float64).reshape(n_sites, 1)
        else:
            raise SectorConservationError(
                f"Fermion particle-number sector decomposition does not apply to family {fam!r}."
            )

        # If caller explicitly passed transverse hx / hy fields on a spinful fermion / Kondo spec,
        # inject those spin-flip Zeeman terms so Condition A's commutator audit deterministically refuses!
        p_qubits = int(h_raw.num_qubits)
        terms_scaled: List[Tuple[float, List[Tuple[int, str]]]] = []
        sw_raw = h_raw.signed_weights()
        for m_i in range(h_raw.num_terms):
            w_m = float(e_scale * sw_raw[m_i])
            if abs(w_m) <= 1.0e-15:
                continue
            ops_m: List[Tuple[int, str]] = []
            for q in range(p_qubits):
                xq = int(h_raw.x_bits[m_i, q])
                zq = int(h_raw.z_bits[m_i, q])
                if xq == 1 and zq == 0:
                    ops_m.append((q, "x"))
                elif xq == 0 and zq == 1:
                    ops_m.append((q, "z"))
                elif xq == 1 and zq == 1:
                    ops_m.append((q, "y"))
            terms_scaled.append((w_m, ops_m))

        raw_hx = getattr(sp, "hx", 0.0)
        raw_hy = getattr(sp, "hy", 0.0)
        hx_v = float(e_scale * float(0.0 if raw_hx is None else raw_hx))
        hy_v = float(e_scale * float(0.0 if raw_hy is None else raw_hy))
        if (abs(hx_v) > 1.0e-15 or abs(hy_v) > 1.0e-15) and up_q:
            from .fermion import fermion_monomial_hermitian_pauli_terms

            for orb_i in range(len(up_q)):
                qu, qd = up_q[orb_i], dn_q[orb_i]
                if abs(hx_v) > 1.0e-15:
                    # -hx * S_x = -0.5 * hx * (c_up^dag c_dn + c_dn^dag c_up)
                    _, t_hx = fermion_monomial_hermitian_pauli_terms(
                        p_qubits, [(qu, True), (qd, False)], coeff=-hx_v
                    )
                    terms_scaled.extend(t_hx)
                if abs(hy_v) > 1.0e-15:
                    terms_scaled.append((-0.5 * hy_v, [(qu, "x"), (qd, "y")]))
                    terms_scaled.append((+0.5 * hy_v, [(qu, "y"), (qd, "x")]))
            for qf in sp_q:
                if abs(hx_v) > 1.0e-15:
                    terms_scaled.append((-0.5 * hx_v, [(qf, "x")]))
                if abs(hy_v) > 1.0e-15:
                    terms_scaled.append((-0.5 * hy_v, [(qf, "y")]))

        h_scaled = deduplicate_pauli_terms(p_qubits, terms_scaled)
        return cls.from_pauli_fermion_hamiltonian(
            h_scaled,
            const_shift_meV=float(e_scale * c0_raw),
            up_qubits=up_q,
            down_qubits=dn_q,
            spin_qubits=sp_q,
            spinless_qubits=sl_q,
            mu_meV=float(mu_meV),
            num_sites=n_sites,
            energy_unit=e_unit,
            family=fam,
            site_positions=pos,
            g_tensor=g_mat,
            van_vleck_chi_emu_per_mol=vv_mat,
            tol=tol,
        )

    @classmethod
    def from_spec(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        mu_meV: float = 0.0,
        energy_unit: str | None = None,
        tol: float = 1.0e-12,
    ) -> "SectorDecomposition":
        """Dispatches automatically to `from_fermion_number`, `from_kitaev_flux`, or `from_u1_sz`."""
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        if sp.family in (
            "anderson_impurity_1d",
            "hubbard_1d",
            "hubbard_2d",
            "tv_chain_1d",
            "periodic_anderson_1d",
            "multilayer_hubbard_2d",
            "kondo_lattice_1d",
            "custom_fermion_lattice",
        ):
            return cls.from_fermion_number(sp, mu_meV=mu_meV, energy_unit=energy_unit, tol=tol)
        if sp.family == "kitaev_honeycomb":
            return cls.from_kitaev_flux(sp, energy_unit=energy_unit, tol=tol)
        return cls.from_u1_sz(sp, energy_unit=energy_unit, tol=tol)


# ============================================================================
# 2. `InterSectorBlock` & `InterSectorOperator` (Selection-Rule-Driven)
# ============================================================================


@dataclass
class InterSectorBlock:
    """Non-zero selection-rule transition block `O_{dst <- src} = P_{dst} O P_{src} : H_{src} -> H_{dst}`."""

    src_index: int
    dst_index: int
    src_label: Tuple[int, ...]
    dst_label: Tuple[int, ...]
    src_dim: int
    dst_dim: int
    apply_vec: Callable[[np.ndarray], np.ndarray]  # (src_dim,) -> (dst_dim,)
    apply_adjoint_vec: Callable[[np.ndarray], np.ndarray]  # (dst_dim,) -> (src_dim,)
    build_dense_block: Callable[[], np.ndarray]  # (dst_dim, src_dim)


@dataclass
class InterSectorOperator:
    """
    Physical operator decomposed strictly over its non-zero conserved-sector transition blocks
    `O = sum_{(q -> q') in blocks} O_{q' <- q}` (Condition C).

    `statistics`:
      - `"bosonic"`: spin / density / pair operators obeying bosonic KMS detailed balance
        `S_{BA}(-w) = exp(-beta w) S_{AB}(+w)` and Kubo response `(e^{-beta E_m} - e^{-beta E_n}) / (E_n - E_m)`.
      - `"fermionic"`: single-fermion creation/annihilation operators obeying anticommutation
        relations and fermionic Lehmann response `(e^{-beta E_m} + e^{-beta E_n}) / (z - (E_n - E_m))`.
    """

    name: str
    blocks: Tuple[InterSectorBlock, ...]
    is_hermitian: bool = False
    statistics: str = "bosonic"

    def blocks_from_sector(self, src_index: int) -> List[InterSectorBlock]:
        return [b for b in self.blocks if b.src_index == int(src_index)]

    def blocks_to_sector(self, dst_index: int) -> List[InterSectorBlock]:
        return [b for b in self.blocks if b.dst_index == int(dst_index)]

    def block_between(self, src_index: int, dst_index: int) -> InterSectorBlock | None:
        for b in self.blocks:
            if b.src_index == int(src_index) and b.dst_index == int(dst_index):
                return b
        return None

    def adjoint(self, name: str | None = None) -> "InterSectorOperator":
        adj_blocks: List[InterSectorBlock] = []
        for b in self.blocks:
            adj_blocks.append(
                InterSectorBlock(
                    src_index=b.dst_index,
                    dst_index=b.src_index,
                    src_label=b.dst_label,
                    dst_label=b.src_label,
                    src_dim=b.dst_dim,
                    dst_dim=b.src_dim,
                    apply_vec=b.apply_adjoint_vec,
                    apply_adjoint_vec=b.apply_vec,
                    build_dense_block=(lambda blk=b: blk.build_dense_block().conj().T),
                )
            )
        return InterSectorOperator(
            name=name or f"({self.name})^dag",
            blocks=tuple(adj_blocks),
            is_hermitian=self.is_hermitian,
            statistics=self.statistics,
        )

    def compose(
        self,
        right: "InterSectorOperator",
        *,
        name: str | None = None,
        is_hermitian: bool = False,
        statistics: str | None = None,
    ) -> "InterSectorOperator":
        """Returns the exact block composition `self @ right` (`P_{q''} self P_{q'} right P_q`)."""
        by_pair: Dict[Tuple[int, int], np.ndarray] = {}
        meta_pair: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[int, ...], int, int]] = {}
        left_by_src: Dict[int, List[InterSectorBlock]] = {}
        for lb in self.blocks:
            left_by_src.setdefault(lb.src_index, []).append(lb)
        for rb in right.blocks:
            for lb in left_by_src.get(rb.dst_index, ()):
                prod = lb.build_dense_block() @ rb.build_dense_block()
                if float(np.linalg.norm(prod)) <= 1.0e-15:
                    continue
                key = (rb.src_index, lb.dst_index)
                if key in by_pair:
                    by_pair[key] = by_pair[key] + prod
                else:
                    by_pair[key] = prod
                    meta_pair[key] = (rb.src_label, lb.dst_label, rb.src_dim, lb.dst_dim)

        out_blocks: List[InterSectorBlock] = []
        for (sq, dq), mat in sorted(by_pair.items()):
            if float(np.linalg.norm(mat)) <= 1.0e-15:
                continue
            s_lbl, d_lbl, d_src, d_dst = meta_pair[(sq, dq)]

            def _mk_comp_blk(m_c: np.ndarray) -> Tuple[Callable, Callable, Callable]:
                mc = m_c.copy()
                mch = mc.conj().T.copy()
                return (
                    lambda v, m=mc: m @ np.asarray(v, dtype=np.complex128),
                    lambda v, mh=mch: mh @ np.asarray(v, dtype=np.complex128),
                    lambda m=mc: m.copy(),
                )

            ap, ap_adj, bd = _mk_comp_blk(mat)
            out_blocks.append(
                InterSectorBlock(
                    src_index=sq,
                    dst_index=dq,
                    src_label=s_lbl,
                    dst_label=d_lbl,
                    src_dim=d_src,
                    dst_dim=d_dst,
                    apply_vec=ap,
                    apply_adjoint_vec=ap_adj,
                    build_dense_block=bd,
                )
            )
        if statistics is None:
            f_cnt = int(self.statistics == "fermionic") + int(right.statistics == "fermionic")
            stat_out = "fermionic" if (f_cnt % 2 == 1) else "bosonic"
        else:
            stat_out = str(statistics)
        return InterSectorOperator(
            name=name or f"({self.name})({right.name})",
            blocks=tuple(out_blocks),
            is_hermitian=bool(is_hermitian),
            statistics=stat_out,
        )

    @classmethod
    def _u1_ladder_or_z_weights(
        cls,
        decomp: SectorDecomposition,
        *,
        site_weights: np.ndarray,  # (N,) complex128
        delta_two_sz: int,  # +2 for S^+, -2 for S^-, 0 for S^z
        op_name: str,
    ) -> "InterSectorOperator":
        if decomp.symmetry_kind != "u1_sz":
            raise ValueError(f"Expected u1_sz SectorDecomposition, got {decomp.symmetry_kind!r}")
        n = decomp.num_sites
        w_sites = np.asarray(site_weights, dtype=np.complex128).reshape(n)
        inv_pos: np.ndarray = decomp.metadata["inv_pos"]
        label_to_idx = {s.label[0]: s.index for s in decomp.sectors}
        blocks: List[InterSectorBlock] = []

        if decomp.local_dim == 2:
            for src in decomp.sectors:
                tgt_lbl = src.label[0] + int(delta_two_sz)
                if tgt_lbl not in label_to_idx:
                    continue
                dst = decomp.sectors[label_to_idx[tgt_lbl]]
                src_st = src.basis_states
                assert src_st is not None
                d_src = src.dim
                d_dst = dst.dim

                if delta_two_sz == 0:
                    # S_j^z = +1/2 if bit (N-1-j) == 0, -1/2 if bit == 1
                    diag_w = np.zeros(d_src, dtype=np.complex128)
                    for j in range(n):
                        if abs(w_sites[j]) <= 1.0e-15:
                            continue
                        bit = np.int64(1 << (n - 1 - j))
                        is_dn = (src_st & bit) != 0
                        diag_w += w_sites[j] * np.where(is_dn, -0.5, +0.5)
                    if float(np.linalg.norm(diag_w)) <= 1.0e-15:
                        continue

                    def _mk_diag(dw: np.ndarray) -> Tuple[Callable, Callable, Callable]:
                        return (
                            lambda v, d=dw: d * np.asarray(v, dtype=np.complex128),
                            lambda v, d=dw.conj(): d * np.asarray(v, dtype=np.complex128),
                            lambda d=dw: np.diag(d),
                        )

                    ap, ap_adj, bd = _mk_diag(diag_w)
                else:
                    rows_l: List[np.ndarray] = []
                    cols_l: List[np.ndarray] = []
                    vals_l: List[np.ndarray] = []
                    c_all = np.arange(d_src, dtype=np.int32)
                    for j in range(n):
                        if abs(w_sites[j]) <= 1.0e-15:
                            continue
                        bit = np.int64(1 << (n - 1 - j))
                        if delta_two_sz == +2:
                            # S_j^+ flips |down> (bit=1) -> |up> (bit=0) with amplitude 1.0
                            hit = (src_st & bit) != 0
                        else:
                            # S_j^- flips |up> (bit=0) -> |down> (bit=1) with amplitude 1.0
                            hit = (src_st & bit) == 0
                        if np.any(hit):
                            tgt_st = src_st[hit] ^ bit
                            rows_l.append(inv_pos[tgt_st])
                            cols_l.append(c_all[hit])
                            vals_l.append(np.full(int(np.sum(hit)), w_sites[j], dtype=np.complex128))
                    if not rows_l:
                        continue
                    r_arr = np.concatenate(rows_l)
                    c_arr = np.concatenate(cols_l)
                    v_arr = np.concatenate(vals_l)

                    def _mk_sparse(
                        ra: np.ndarray, ca: np.ndarray, va: np.ndarray, ds: int, dd: int
                    ) -> Tuple[Callable, Callable, Callable]:
                        def fwd(vec: np.ndarray) -> np.ndarray:
                            vc = np.asarray(vec, dtype=np.complex128)
                            out = np.zeros(dd, dtype=np.complex128)
                            np.add.at(out, ra, va * vc[ca])
                            return out

                        def adj(vec: np.ndarray) -> np.ndarray:
                            vc = np.asarray(vec, dtype=np.complex128)
                            out = np.zeros(ds, dtype=np.complex128)
                            np.add.at(out, ca, np.conj(va) * vc[ra])
                            return out

                        def dense() -> np.ndarray:
                            mat = np.zeros((dd, ds), dtype=np.complex128)
                            np.add.at(mat, (ra, ca), va)
                            return mat

                        return fwd, adj, dense

                    ap, ap_adj, bd = _mk_sparse(r_arr, c_arr, v_arr, d_src, d_dst)

                blocks.append(
                    InterSectorBlock(
                        src_index=src.index,
                        dst_index=dst.index,
                        src_label=src.label,
                        dst_label=dst.label,
                        src_dim=d_src,
                        dst_dim=d_dst,
                        apply_vec=ap,
                        apply_adjoint_vec=ap_adj,
                        build_dense_block=bd,
                    )
                )
        else:
            # Spin-1 (d = 3): digit in {0 -> +1, 1 -> 0, 2 -> -1}; S^+ |0> = sqrt(2)|+1>, S^+ |-1> = sqrt(2)|0>
            pow3: np.ndarray = decomp.metadata["pow3"]
            digits: np.ndarray = decomp.metadata["digits"]
            rt2 = math.sqrt(2.0)
            for src in decomp.sectors:
                tgt_lbl = src.label[0] + int(delta_two_sz)
                if tgt_lbl not in label_to_idx:
                    continue
                dst = decomp.sectors[label_to_idx[tgt_lbl]]
                src_st = src.basis_states
                assert src_st is not None
                dig_src = digits[src_st]
                d_src = src.dim
                d_dst = dst.dim

                if delta_two_sz == 0:
                    m_mat = (1 - dig_src).astype(np.float64)
                    diag_w = m_mat @ w_sites
                    if float(np.linalg.norm(diag_w)) <= 1.0e-15:
                        continue

                    def _mk_s1_diag(dw: np.ndarray) -> Tuple[Callable, Callable, Callable]:
                        return (
                            lambda v, d=dw: d * np.asarray(v, dtype=np.complex128),
                            lambda v, d=dw.conj(): d * np.asarray(v, dtype=np.complex128),
                            lambda d=dw: np.diag(d),
                        )

                    ap, ap_adj, bd = _mk_s1_diag(diag_w)
                else:
                    rows_l = []
                    cols_l = []
                    vals_l = []
                    c_all = np.arange(d_src, dtype=np.int32)
                    for j in range(n):
                        if abs(w_sites[j]) <= 1.0e-15:
                            continue
                        dj = dig_src[:, j]
                        pj = int(pow3[j])
                        if delta_two_sz == +2:
                            # digit 1 -> 0 or 2 -> 1 (digit decreases by 1, amplitude sqrt(2))
                            hit = dj > 0
                            step = -pj
                        else:
                            # digit 0 -> 1 or 1 -> 2 (digit increases by 1, amplitude sqrt(2))
                            hit = dj < 2
                            step = +pj
                        if np.any(hit):
                            tgt_st = src_st[hit] + step
                            rows_l.append(inv_pos[tgt_st])
                            cols_l.append(c_all[hit])
                            vals_l.append(np.full(int(np.sum(hit)), rt2 * w_sites[j], dtype=np.complex128))
                    if not rows_l:
                        continue
                    r_arr = np.concatenate(rows_l)
                    c_arr = np.concatenate(cols_l)
                    v_arr = np.concatenate(vals_l)

                    def _mk_s1_sparse(
                        ra: np.ndarray, ca: np.ndarray, va: np.ndarray, ds: int, dd: int
                    ) -> Tuple[Callable, Callable, Callable]:
                        def fwd(vec: np.ndarray) -> np.ndarray:
                            vc = np.asarray(vec, dtype=np.complex128)
                            out = np.zeros(dd, dtype=np.complex128)
                            np.add.at(out, ra, va * vc[ca])
                            return out

                        def adj(vec: np.ndarray) -> np.ndarray:
                            vc = np.asarray(vec, dtype=np.complex128)
                            out = np.zeros(ds, dtype=np.complex128)
                            np.add.at(out, ca, np.conj(va) * vc[ra])
                            return out

                        def dense() -> np.ndarray:
                            mat = np.zeros((dd, ds), dtype=np.complex128)
                            np.add.at(mat, (ra, ca), va)
                            return mat

                        return fwd, adj, dense

                    ap, ap_adj, bd = _mk_s1_sparse(r_arr, c_arr, v_arr, d_src, d_dst)

                blocks.append(
                    InterSectorBlock(
                        src_index=src.index,
                        dst_index=dst.index,
                        src_label=src.label,
                        dst_label=dst.label,
                        src_dim=d_src,
                        dst_dim=d_dst,
                        apply_vec=ap,
                        apply_adjoint_vec=ap_adj,
                        build_dense_block=bd,
                    )
                )

        is_herm = delta_two_sz == 0 and np.allclose(w_sites.imag, 0.0, atol=1e-15)
        return cls(name=op_name, blocks=tuple(blocks), is_hermitian=is_herm)

    @classmethod
    def u1_spin_raising_q(
        cls,
        decomp: SectorDecomposition,
        q_vector: Sequence[float] | float = 0.0,
    ) -> "InterSectorOperator":
        """Momentum-space spin raising operator `S_q^+ = N^{-1/2} sum_j exp(-i q . r_j) S_j^+` (`Delta S^z = +1`)."""
        qv = np.atleast_1d(np.asarray(q_vector, dtype=np.float64))
        if not decomp.metadata.get("has_explicit_positions", True) and float(np.linalg.norm(qv)) > 1.0e-12:
            raise ValueError(
                "Cannot evaluate momentum-space spin operator at q != 0 for a custom spin graph without explicit site_positions."
            )
        phases = np.exp(-1j * (decomp.site_positions @ qv)) / math.sqrt(float(decomp.num_sites))
        return cls._u1_ladder_or_z_weights(
            decomp, site_weights=phases, delta_two_sz=+2, op_name=f"S^+(q={qv.tolist()})"
        )

    @classmethod
    def u1_spin_lowering_q(
        cls,
        decomp: SectorDecomposition,
        q_vector: Sequence[float] | float = 0.0,
    ) -> "InterSectorOperator":
        """Momentum-space spin lowering operator `S_q^- = N^{-1/2} sum_j exp(-i q . r_j) S_j^-` (`Delta S^z = -1`)."""
        qv = np.atleast_1d(np.asarray(q_vector, dtype=np.float64))
        if not decomp.metadata.get("has_explicit_positions", True) and float(np.linalg.norm(qv)) > 1.0e-12:
            raise ValueError(
                "Cannot evaluate momentum-space spin operator at q != 0 for a custom spin graph without explicit site_positions."
            )
        phases = np.exp(-1j * (decomp.site_positions @ qv)) / math.sqrt(float(decomp.num_sites))
        return cls._u1_ladder_or_z_weights(
            decomp, site_weights=phases, delta_two_sz=-2, op_name=f"S^-(q={qv.tolist()})"
        )

    @classmethod
    def u1_spin_z_q(
        cls,
        decomp: SectorDecomposition,
        q_vector: Sequence[float] | float = 0.0,
    ) -> "InterSectorOperator":
        """Momentum-space longitudinal spin `S_q^z = N^{-1/2} sum_j exp(-i q . r_j) S_j^z` (`Delta S^z = 0`)."""
        qv = np.atleast_1d(np.asarray(q_vector, dtype=np.float64))
        if not decomp.metadata.get("has_explicit_positions", True) and float(np.linalg.norm(qv)) > 1.0e-12:
            raise ValueError(
                "Cannot evaluate momentum-space spin operator at q != 0 for a custom spin graph without explicit site_positions."
            )
        phases = np.exp(-1j * (decomp.site_positions @ qv)) / math.sqrt(float(decomp.num_sites))
        return cls._u1_ladder_or_z_weights(
            decomp, site_weights=phases, delta_two_sz=0, op_name=f"S^z(q={qv.tolist()})"
        )

    @classmethod
    def u1_magnetic_moment(
        cls,
        decomp: SectorDecomposition,
        axis: int | str,
        *,
        q_vector: Sequence[float] | float | None = None,
        total_sum: bool = True,
        g_tensor: np.ndarray | None = None,
    ) -> "InterSectorOperator":
        """
        Builds magnetic-moment component `M_alpha = sum_j (g S_j)_alpha` (`total_sum=True`, for Kubo `chi_{ab}`)
        or `M_{q,alpha} = N^{-1/2} sum_j exp(-i q . r_j) (g S_j)_alpha` (`total_sum=False`, for `S(q, omega; T)`).

        Automatically handles off-diagonal / tilted CEF `g`-tensors by combining only the active
        `Delta S^z in {0, +1, -1}` selection-rule blocks:
            `(g S)_a = g_{az} S^z + 0.5 * (g_{ax} - i g_{ay}) S^+ + 0.5 * (g_{ax} + i g_{ay}) S^-`.
        """
        ax_idx = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}[str(axis).strip().lower()]
        g_mat = decomp.g_tensor if g_tensor is None else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        n = decomp.num_sites
        if q_vector is None and total_sum:
            base_w = np.ones(n, dtype=np.complex128)
            q_Zero = True
        else:
            qv = np.zeros(decomp.site_positions.shape[1]) if q_vector is None else np.atleast_1d(np.asarray(q_vector, dtype=np.float64))
            if not decomp.metadata.get("has_explicit_positions", True) and float(np.linalg.norm(qv)) > 1.0e-12:
                raise ValueError(
                    "Cannot evaluate momentum-space magnetic moment at q != 0 for a custom spin graph without explicit site_positions."
                )
            norm_f = 1.0 if total_sum else (1.0 / math.sqrt(float(n)))
            base_w = np.exp(-1j * (decomp.site_positions @ qv)) * norm_f
            q_Zero = bool(np.linalg.norm(qv) <= 1.0e-12)

        c_z = complex(float(g_mat[ax_idx, 2]), 0.0)
        c_plus = 0.5 * complex(float(g_mat[ax_idx, 0]), -float(g_mat[ax_idx, 1]))
        c_minus = 0.5 * complex(float(g_mat[ax_idx, 0]), +float(g_mat[ax_idx, 1]))

        blocks_all: List[InterSectorBlock] = []
        if abs(c_z) > 1.0e-15:
            blocks_all.extend(
                cls._u1_ladder_or_z_weights(decomp, site_weights=c_z * base_w, delta_two_sz=0, op_name="Mz").blocks
            )
        if abs(c_plus) > 1.0e-15:
            blocks_all.extend(
                cls._u1_ladder_or_z_weights(decomp, site_weights=c_plus * base_w, delta_two_sz=+2, op_name="M+").blocks
            )
        if abs(c_minus) > 1.0e-15:
            blocks_all.extend(
                cls._u1_ladder_or_z_weights(decomp, site_weights=c_minus * base_w, delta_two_sz=-2, op_name="M-").blocks
            )
        ax_name = ("x", "y", "z")[ax_idx]
        return cls(name=f"M_{ax_name}", blocks=tuple(blocks_all), is_hermitian=q_Zero)

    @classmethod
    def kitaev_site_pauli(
        cls,
        decomp: SectorDecomposition,
        site: int,
        axis: str,
        *,
        scale: float = 1.0,
    ) -> "InterSectorOperator":
        """
        Builds `scale * sigma_{site}^{axis}` across Kitaev `Z_2` plaquette-flux sectors.
        Uses algebraic symplectic commutation `sigma_j^gamma W_p = (-1)^{eta_p} W_p sigma_j^gamma`
        so ONLY the single unique 2-vison-flipped target sector `q' = tau_{j,gamma}(q)` is evaluated
        for each source sector `q` (`N_sectors` blocks instead of `N_sectors^2`, Condition C)!
        """
        if decomp.symmetry_kind != "kitaev_z2_flux":
            raise ValueError(f"Expected kitaev_z2_flux SectorDecomposition, got {decomp.symmetry_kind!r}")
        p = decomp.num_sites
        q_site = int(site)
        ch = str(axis).strip().lower()
        if ch not in ("x", "y", "z") or not (0 <= q_site < p):
            raise ValueError(f"Invalid Kitaev site/axis ({site}, {axis!r}) for P = {p}")

        sx_bit = 1 if ch in ("x", "y") else 0
        sz_bit = 1 if ch in ("z", "y") else 0
        wp_x_vecs: List[np.ndarray] = decomp.metadata["indep_plaq_x"]
        wp_z_vecs: List[np.ndarray] = decomp.metadata["indep_plaq_z"]
        flip_signs = tuple(
            -1 if ((sx_bit * int(wz[q_site]) + sz_bit * int(wx[q_site])) & 1) else +1
            for wx, wz in zip(wp_x_vecs, wp_z_vecs)
        )

        # Full-space fast Pauli action `sigma_{q_site}^{ch}` on columns of `V_src`
        total_dim = decomp.total_hilbert_dim
        idx_all = np.arange(total_dim, dtype=np.uint32)
        bit = np.uint32(1 << (p - 1 - q_site))
        xm = bit if sx_bit else np.uint32(0)
        zm = bit if sz_bit else np.uint32(0)
        ph = (1j if (sx_bit and sz_bit) else 1.0) * float(scale)
        z_sgn = np.where((np.bitwise_count(idx_all & zm) & 1) == 1, -1.0, 1.0)
        perm_rows = idx_all ^ xm

        label_to_sec = {s.label: s for s in decomp.sectors}
        blocks: List[InterSectorBlock] = []
        for src in decomp.sectors:
            dst_lbl = tuple(int(s_k * f_k) for s_k, f_k in zip(src.label, flip_signs))
            dst = label_to_sec[dst_lbl]
            assert src.isometry_full is not None and dst.isometry_full is not None
            # Apply sigma on V_src: row `r` of (sigma V_src) is ph * z_sgn[r^xm]? Careful!
            # Wait: sigma |c> = ph * z_sgn[c] |c ^ xm>! So row `r = c ^ xm` gets `ph * z_sgn[r ^ xm] * V_src[r ^ xm, :]`!
            sv_src = (ph * z_sgn[perm_rows])[:, None] * src.isometry_full[perm_rows, :]
            blk_mat = dst.isometry_full.conj().T @ sv_src

            def _mk_dense_blk(m_blk: np.ndarray) -> Tuple[Callable, Callable, Callable]:
                mb = m_blk.copy()
                mb_h = mb.conj().T.copy()
                return (
                    lambda v, m=mb: m @ np.asarray(v, dtype=np.complex128),
                    lambda v, mh=mb_h: mh @ np.asarray(v, dtype=np.complex128),
                    lambda m=mb: m.copy(),
                )

            ap, ap_adj, bd = _mk_dense_blk(blk_mat)
            blocks.append(
                InterSectorBlock(
                    src_index=src.index,
                    dst_index=dst.index,
                    src_label=src.label,
                    dst_label=dst.label,
                    src_dim=src.dim,
                    dst_dim=dst.dim,
                    apply_vec=ap,
                    apply_adjoint_vec=ap_adj,
                    build_dense_block=bd,
                )
            )
        return cls(
            name=f"{scale:g}*sigma_{q_site}^{ch}",
            blocks=tuple(blocks),
            is_hermitian=abs(float(scale).imag) == 0.0,
        )

    @classmethod
    def _resolve_fermion_mode_qubit_and_delta(
        cls,
        decomp: SectorDecomposition,
        orbital: int,
        spin: str,
        is_creation: bool,
    ) -> Tuple[int, Tuple[int, ...]]:
        orb = int(orbital)
        sp_s = str(spin).strip().lower()
        sgn = +1 if is_creation else -1
        if decomp.symmetry_kind == "fermion_u1_n":
            sl_q: Tuple[int, ...] = decomp.metadata["spinless_qubits"]
            if not (0 <= orb < len(sl_q)):
                raise ValueError(f"Orbital index {orb} out of range for {len(sl_q)} spinless orbitals.")
            return int(sl_q[orb]), (sgn,)
        if decomp.symmetry_kind == "fermion_n_up_n_dn":
            up_q: Tuple[int, ...] = decomp.metadata["up_qubits"]
            dn_q: Tuple[int, ...] = decomp.metadata["down_qubits"]
            if not (0 <= orb < len(up_q)):
                raise ValueError(f"Orbital index {orb} out of range for {len(up_q)} orbitals.")
            if sp_s in ("up", "u", "+", "0"):
                return int(up_q[orb]), (sgn, 0)
            if sp_s in ("down", "dn", "d", "-", "1"):
                return int(dn_q[orb]), (0, sgn)
            raise ValueError(f"Unknown spin {spin!r}; expected 'up' or 'down'.")
        if decomp.symmetry_kind == "kondo_nc_sz":
            up_q = decomp.metadata["up_qubits"]
            dn_q = decomp.metadata["down_qubits"]
            if not (0 <= orb < len(up_q)):
                raise ValueError(f"Conduction orbital index {orb} out of range for {len(up_q)} cells.")
            if sp_s in ("up", "u", "+", "0"):
                return int(up_q[orb]), (sgn, sgn)
            if sp_s in ("down", "dn", "d", "-", "1"):
                return int(dn_q[orb]), (sgn, -sgn)
            raise ValueError(f"Unknown spin {spin!r}; expected 'up' or 'down'.")
        raise ValueError(
            f"Fermion creation/annihilation operators require a fermionic SectorDecomposition, got {decomp.symmetry_kind!r}."
        )

    @classmethod
    def fermion_annihilation(
        cls,
        decomp: SectorDecomposition,
        orbital: int,
        spin: str = "up",
        *,
        scale: complex = 1.0,
    ) -> "InterSectorOperator":
        """
        Builds exact Jordan-Wigner fermion annihilation operator `scale * c_{orbital, spin}`
        (`statistics="fermionic"`) storing only non-zero `q -> q - e_sigma` transition blocks.
        """
        q_mode, delta_lbl = cls._resolve_fermion_mode_qubit_and_delta(
            decomp, orbital, spin, is_creation=False
        )
        p_qubits = int(decomp.metadata["num_qubits"])
        ferm_q: Tuple[int, ...] = decomp.metadata["fermion_mode_qubits"]
        inv_pos: np.ndarray = decomp.metadata["inv_pos"]
        label_to_sec = {s.label: s for s in decomp.sectors}

        mode_bit = np.int64(1 << (p_qubits - 1 - q_mode))
        jw_prefix = 0
        for q_prev in ferm_q:
            if int(q_prev) < q_mode:
                jw_prefix |= 1 << (p_qubits - 1 - int(q_prev))
        jw_mask = np.int64(jw_prefix)
        sc = complex(scale)

        blocks: List[InterSectorBlock] = []
        for src in decomp.sectors:
            dst_lbl = tuple(int(a + b) for a, b in zip(src.label, delta_lbl))
            dst = label_to_sec.get(dst_lbl)
            if dst is None:
                continue
            src_st = src.basis_states
            assert src_st is not None
            hit = (src_st & mode_bit) != 0
            if not np.any(hit):
                continue
            st_hit = src_st[hit]
            tgt_st = st_hit ^ mode_bit
            jw_par = np.bitwise_count((st_hit & jw_mask).astype(np.uint64)) & 1
            vals = sc * np.where(jw_par == 1, -1.0, 1.0).astype(np.complex128)
            r_arr = inv_pos[tgt_st].astype(np.int32)
            c_arr = np.flatnonzero(hit).astype(np.int32)
            d_src = src.dim
            d_dst = dst.dim

            def _mk_ferm_blk(
                ra: np.ndarray, ca: np.ndarray, va: np.ndarray, ds: int, dd: int
            ) -> Tuple[Callable, Callable, Callable]:
                def fwd(vec: np.ndarray) -> np.ndarray:
                    vc = np.asarray(vec, dtype=np.complex128)
                    out = np.zeros(dd, dtype=np.complex128)
                    np.add.at(out, ra, va * vc[ca])
                    return out

                def adj(vec: np.ndarray) -> np.ndarray:
                    vc = np.asarray(vec, dtype=np.complex128)
                    out = np.zeros(ds, dtype=np.complex128)
                    np.add.at(out, ca, np.conj(va) * vc[ra])
                    return out

                def dense() -> np.ndarray:
                    mat = np.zeros((dd, ds), dtype=np.complex128)
                    np.add.at(mat, (ra, ca), va)
                    return mat

                return fwd, adj, dense

            ap, ap_adj, bd = _mk_ferm_blk(r_arr, c_arr, vals, d_src, d_dst)
            blocks.append(
                InterSectorBlock(
                    src_index=src.index,
                    dst_index=dst.index,
                    src_label=src.label,
                    dst_label=dst.label,
                    src_dim=d_src,
                    dst_dim=d_dst,
                    apply_vec=ap,
                    apply_adjoint_vec=ap_adj,
                    build_dense_block=bd,
                )
            )
        sp_tag = "" if decomp.symmetry_kind == "fermion_u1_n" else f",{spin}"
        return cls(
            name=f"c_({orbital}{sp_tag})",
            blocks=tuple(blocks),
            is_hermitian=False,
            statistics="fermionic",
        )

    @classmethod
    def fermion_creation(
        cls,
        decomp: SectorDecomposition,
        orbital: int,
        spin: str = "up",
        *,
        scale: complex = 1.0,
    ) -> "InterSectorOperator":
        """Builds exact Jordan-Wigner fermion creation operator `scale * c_{orbital, spin}^dag` (`statistics="fermionic"`)."""
        sp_tag = "" if decomp.symmetry_kind == "fermion_u1_n" else f",{spin}"
        ann = cls.fermion_annihilation(decomp, orbital, spin=spin, scale=np.conj(complex(scale)))
        return ann.adjoint(name=f"c^dag_({orbital}{sp_tag})")

    @classmethod
    def fermion_number_orbital(
        cls,
        decomp: SectorDecomposition,
        orbital: int,
        spin: str = "up",
    ) -> "InterSectorOperator":
        """Builds intra-sector number operator `n_{orbital, spin} = c^dag c` (`statistics="bosonic"`)."""
        cdag = cls.fermion_creation(decomp, orbital, spin=spin)
        c = cls.fermion_annihilation(decomp, orbital, spin=spin)
        return cdag.compose(c, name=f"n_({orbital},{spin})", is_hermitian=True, statistics="bosonic")

    @classmethod
    def fermion_magnetic_moment(
        cls,
        decomp: SectorDecomposition,
        axis: int | str,
        *,
        orbitals: Sequence[int] | None = None,
        include_kondo_local_spins: bool = True,
        g_tensor: np.ndarray | None = None,
    ) -> "InterSectorOperator":
        """
        Builds total (or orbital-subset) magnetic moment `M_alpha = sum_i (g S_i)_alpha` across
        spinful `(N_up, N_dn)` or hybrid Kondo `(N_c, 2 S_tot^z)` conserved sectors (`statistics="bosonic"`).
        """
        if decomp.symmetry_kind not in ("fermion_n_up_n_dn", "kondo_nc_sz"):
            raise ValueError(
                f"fermion_magnetic_moment requires spinful fermion_n_up_n_dn or kondo_nc_sz, got {decomp.symmetry_kind!r}."
            )
        ax_idx = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}[str(axis).strip().lower()]
        g_mat = decomp.g_tensor if g_tensor is None else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        n_orb = int(decomp.metadata["n_orbitals"])
        orb_sel = tuple(range(n_orb)) if orbitals is None else tuple(int(o) for o in orbitals)

        c_z = complex(float(g_mat[ax_idx, 2]), 0.0)
        c_plus = 0.5 * complex(float(g_mat[ax_idx, 0]), -float(g_mat[ax_idx, 1]))
        c_minus = 0.5 * complex(float(g_mat[ax_idx, 0]), +float(g_mat[ax_idx, 1]))

        blocks_all: List[InterSectorBlock] = []
        for orb in orb_sel:
            c_up_dag = cls.fermion_creation(decomp, orb, "up")
            c_up = cls.fermion_annihilation(decomp, orb, "up")
            c_dn_dag = cls.fermion_creation(decomp, orb, "down")
            c_dn = cls.fermion_annihilation(decomp, orb, "down")
            if abs(c_plus) > 1.0e-15:
                s_plus = c_up_dag.compose(c_dn, statistics="bosonic")
                for b in s_plus.blocks:
                    mb = c_plus * b.build_dense_block()
                    m_cp = mb.copy()
                    m_cph = m_cp.conj().T.copy()
                    blocks_all.append(
                        InterSectorBlock(
                            src_index=b.src_index,
                            dst_index=b.dst_index,
                            src_label=b.src_label,
                            dst_label=b.dst_label,
                            src_dim=b.src_dim,
                            dst_dim=b.dst_dim,
                            apply_vec=(lambda v, m=m_cp: m @ np.asarray(v, dtype=np.complex128)),
                            apply_adjoint_vec=(lambda v, mh=m_cph: mh @ np.asarray(v, dtype=np.complex128)),
                            build_dense_block=(lambda m=m_cp: m.copy()),
                        )
                    )
            if abs(c_minus) > 1.0e-15:
                s_minus = c_dn_dag.compose(c_up, statistics="bosonic")
                for b in s_minus.blocks:
                    mb = c_minus * b.build_dense_block()
                    m_cm = mb.copy()
                    m_cmh = m_cm.conj().T.copy()
                    blocks_all.append(
                        InterSectorBlock(
                            src_index=b.src_index,
                            dst_index=b.dst_index,
                            src_label=b.src_label,
                            dst_label=b.dst_label,
                            src_dim=b.src_dim,
                            dst_dim=b.dst_dim,
                            apply_vec=(lambda v, m=m_cm: m @ np.asarray(v, dtype=np.complex128)),
                            apply_adjoint_vec=(lambda v, mh=m_cmh: mh @ np.asarray(v, dtype=np.complex128)),
                            build_dense_block=(lambda m=m_cm: m.copy()),
                        )
                    )
            if abs(c_z) > 1.0e-15:
                n_up_op = c_up_dag.compose(c_up, statistics="bosonic")
                n_dn_op = c_dn_dag.compose(c_dn, statistics="bosonic")
                for sgn_z, n_op in ((+0.5 * c_z, n_up_op), (-0.5 * c_z, n_dn_op)):
                    for b in n_op.blocks:
                        mb = sgn_z * b.build_dense_block()
                        m_cz = mb.copy()
                        m_czh = m_cz.conj().T.copy()
                        blocks_all.append(
                            InterSectorBlock(
                                src_index=b.src_index,
                                dst_index=b.dst_index,
                                src_label=b.src_label,
                                dst_label=b.dst_label,
                                src_dim=b.src_dim,
                                dst_dim=b.dst_dim,
                                apply_vec=(lambda v, m=m_cz: m @ np.asarray(v, dtype=np.complex128)),
                                apply_adjoint_vec=(lambda v, mh=m_czh: mh @ np.asarray(v, dtype=np.complex128)),
                                build_dense_block=(lambda m=m_cz: m.copy()),
                            )
                        )

        if decomp.symmetry_kind == "kondo_nc_sz" and include_kondo_local_spins:
            p_qubits = int(decomp.metadata["num_qubits"])
            sp_q: Tuple[int, ...] = decomp.metadata["spin_qubits"]
            inv_pos: np.ndarray = decomp.metadata["inv_pos"]
            label_to_sec = {s.label: s for s in decomp.sectors}
            sp_sel = tuple(orb for orb in orb_sel if 0 <= orb < len(sp_q))
            for src in decomp.sectors:
                src_st = src.basis_states
                assert src_st is not None
                if abs(c_z) > 1.0e-15:
                    diag_w = np.zeros(src.dim, dtype=np.complex128)
                    for orb in sp_sel:
                        qf = int(sp_q[orb])
                        bit = np.int64(1 << (p_qubits - 1 - qf))
                        diag_w += c_z * np.where((src_st & bit) != 0, -0.5, +0.5)
                    if float(np.linalg.norm(diag_w)) > 1.0e-15:
                        dw_c = diag_w.copy()
                        blocks_all.append(
                            InterSectorBlock(
                                src_index=src.index,
                                dst_index=src.index,
                                src_label=src.label,
                                dst_label=src.label,
                                src_dim=src.dim,
                                dst_dim=src.dim,
                                apply_vec=(lambda v, d=dw_c: d * np.asarray(v, dtype=np.complex128)),
                                apply_adjoint_vec=(lambda v, d=dw_c.conj(): d * np.asarray(v, dtype=np.complex128)),
                                build_dense_block=(lambda d=dw_c: np.diag(d)),
                            )
                        )
                for delta_2sz, c_pm in ((+2, c_plus), (-2, c_minus)):
                    if abs(c_pm) <= 1.0e-15:
                        continue
                    dst = label_to_sec.get((src.label[0], src.label[1] + delta_2sz))
                    if dst is None:
                        continue
                    mat_pm = np.zeros((dst.dim, src.dim), dtype=np.complex128)
                    c_idx = np.arange(src.dim, dtype=np.int32)
                    for orb in sp_sel:
                        qf = int(sp_q[orb])
                        bit = np.int64(1 << (p_qubits - 1 - qf))
                        hit = ((src_st & bit) != 0) if delta_2sz == +2 else ((src_st & bit) == 0)
                        if np.any(hit):
                            r_idx = inv_pos[src_st[hit] ^ bit]
                            np.add.at(mat_pm, (r_idx, c_idx[hit]), c_pm)
                    if float(np.linalg.norm(mat_pm)) > 1.0e-15:
                        mp = mat_pm.copy()
                        mph = mp.conj().T.copy()
                        blocks_all.append(
                            InterSectorBlock(
                                src_index=src.index,
                                dst_index=dst.index,
                                src_label=src.label,
                                dst_label=dst.label,
                                src_dim=src.dim,
                                dst_dim=dst.dim,
                                apply_vec=(lambda v, m=mp: m @ np.asarray(v, dtype=np.complex128)),
                                apply_adjoint_vec=(lambda v, mh=mph: mh @ np.asarray(v, dtype=np.complex128)),
                                build_dense_block=(lambda m=mp: m.copy()),
                            )
                        )

        ax_name = ("x", "y", "z")[ax_idx]
        return cls(name=f"M_ferm_{ax_name}", blocks=tuple(blocks_all), is_hermitian=True, statistics="bosonic")


# ============================================================================
# 3. Lanczos Primitives & `SectorResolvedThermalSolver`
# ============================================================================


def _reorth_lanczos_basis_and_ritz(
    apply_h: Callable[[np.ndarray], np.ndarray],
    v_start: np.ndarray,
    max_steps: int,
    *,
    ortho_projector_cols: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Full-reorthogonalization Lanczos from `v_start` (projected orthogonal to `ortho_projector_cols`
    if given). Returns `(ritz_evals, ritz_vecs_in_full_sector, weights_vstart_overlap, start_norm)`:
      - `ritz_evals`: `(m_eff,)` ascending float64 Ritz eigenvalues,
      - `ritz_vecs`: `(dim, m_eff)` complex128 orthonormal Ritz vectors `Q @ U_tri`,
      - `overlaps`: `(m_eff,)` `<v_hat | ritz_vec_j> = U_tri[0, j]` where `v_hat = v_proj / ||v_proj||`,
      - `start_norm`: `||v_proj||_2`.
    """
    v0 = np.asarray(v_start, dtype=np.complex128).copy()
    if ortho_projector_cols is not None and ortho_projector_cols.size > 0:
        v0 -= ortho_projector_cols @ (ortho_projector_cols.conj().T @ v0)
    beta0 = float(np.linalg.norm(v0))
    if beta0 <= 1.0e-14 or max_steps <= 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((v0.size, 0), dtype=np.complex128),
            np.empty(0, dtype=np.complex128),
            0.0,
        )

    dim = int(v0.size)
    m_lim = min(int(max_steps), dim)
    q_cols: List[np.ndarray] = [v0 / beta0]
    alphas: List[float] = []
    betas: List[float] = []

    for step in range(m_lim):
        q_cur = q_cols[step]
        w = np.asarray(apply_h(q_cur), dtype=np.complex128)
        if step > 0:
            w = w - betas[step - 1] * q_cols[step - 1]
        alpha = float(np.real(np.vdot(q_cur, w)))
        w = w - alpha * q_cur
        # Double classical Gram-Schmidt against Krylov basis + deflated subspace
        if ortho_projector_cols is not None and ortho_projector_cols.size > 0:
            w -= ortho_projector_cols @ (ortho_projector_cols.conj().T @ w)
        q_mat_cur = np.column_stack(q_cols)
        w -= q_mat_cur @ (q_mat_cur.conj().T @ w)
        if ortho_projector_cols is not None and ortho_projector_cols.size > 0:
            w -= ortho_projector_cols @ (ortho_projector_cols.conj().T @ w)
        w -= q_mat_cur @ (q_mat_cur.conj().T @ w)

        alphas.append(alpha)
        b_next = float(np.linalg.norm(w))
        if b_next <= 1.0e-12 or step == m_lim - 1:
            break
        betas.append(b_next)
        q_cols.append(w / b_next)

    m_eff = len(alphas)
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if betas:
        b_arr = np.asarray(betas, dtype=np.float64)
        t_mat += np.diag(b_arr, k=1) + np.diag(b_arr, k=-1)
    ew, ut = np.linalg.eigh(t_mat)
    q_mat = np.column_stack(q_cols)
    ritz_vecs = q_mat @ ut.astype(np.complex128)
    overlaps = ut[0, :].astype(np.complex128)
    return ew, ritz_vecs, overlaps, beta0


def _deflate_lowest_sector_eigenpairs(
    sec: ConservedSectorBlock,
    n_deflate: int,
    krylov_dim: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically extracts up to `n_deflate` lowest converged eigenpairs of `H_q`."""
    k_want = min(int(n_deflate), sec.dim)
    if k_want <= 0:
        return np.empty(0, dtype=np.float64), np.empty((sec.dim, 0), dtype=np.complex128)
    if sec.dim <= max(64, 2 * k_want):
        ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
        return np.asarray(ew[:k_want], dtype=np.float64), ev[:, :k_want]

    evals_found: List[float] = []
    vecs_found = np.empty((sec.dim, 0), dtype=np.complex128)
    m_lan = min(sec.dim, max(int(krylov_dim), 3 * k_want + 16))
    for _ in range(k_want):
        v_init = rng.standard_normal(sec.dim) + 1j * rng.standard_normal(sec.dim)
        ew, rv, _, nrm = _reorth_lanczos_basis_and_ritz(
            sec.apply_h_meV, v_init, m_lan, ortho_projector_cols=vecs_found
        )
        if nrm <= 1.0e-13 or ew.size == 0:
            break
        v_cand = rv[:, 0]
        res = float(np.linalg.norm(sec.apply_h_meV(v_cand) - ew[0] * v_cand))
        if res > 1.0e-5:
            break
        evals_found.append(float(ew[0]))
        vecs_found = np.column_stack([vecs_found, v_cand])
    if not evals_found:
        return np.empty(0, dtype=np.float64), np.empty((sec.dim, 0), dtype=np.complex128)
    ord_i = np.argsort(evals_found)
    return np.asarray(evals_found, dtype=np.float64)[ord_i], vecs_found[:, ord_i]


@dataclass
class SectorThermalResult:
    """
    Result of `SectorResolvedThermalSolver`, explicitly distinguishing exact full-sector Lehmann
    calculations (`is_exact=True`) from finite-Krylov / stochastic sector FTLM (`is_exact=False`),
    and separating bare lattice spin susceptibility (`chi_spin_emu_per_mol`) from external residual
    Van Vleck (`chi_vv_emu_per_mol`) so `chi_VV` is never double-counted.
    """

    method_used: str  # "exact_sector_lehmann" or "sector_ftlm"
    is_exact: bool
    symmetry_kind: str
    num_sites: int
    num_sectors: int
    total_hilbert_dim: int
    dimension_sum_verified: bool
    commutator_leakage_norm: float
    temperatures_K: np.ndarray
    sector_labels: Tuple[str, ...]
    sector_dims: Tuple[int, ...]
    sector_ground_energies_meV: np.ndarray  # (n_sectors,)
    sector_thermal_weights: np.ndarray  # (n_T, n_sectors) normalized Z_q(T) / Z(T) via log-sum-exp
    log_partition_function: np.ndarray  # (n_T,) log Z(T) with energy zero at global E_min
    global_ground_energy_meV: float
    free_energy_per_site_meV: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    chi_spin_tensor_emu_per_mol: np.ndarray  # (n_T, 3, 3) bare retained-space Kubo susceptibility (NO external chi_VV!)
    chi_vv_tensor_emu_per_mol: np.ndarray  # (n_T, 3, 3) external unkept-CEF Van Vleck tensor
    chi_kubo_tensor_emu_per_mol: np.ndarray  # (n_T, 3, 3) chi_spin + chi_vv
    chi_iso_emu_per_mol: np.ndarray  # (n_T,)
    van_vleck_included: bool
    # Uncertainty & error audits (populated for sector_ftlm; zero for exact_sector_lehmann)
    internal_energy_err_meV: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    krylov_truncation_rel_audit: float
    # Optional inter-sector dynamical response S_{AB}(omega; T)
    omegas_meV: np.ndarray | None = None
    sqw_forward: np.ndarray | None = None  # (n_T, n_omega) for S_{A B}(+omega; T) where A = B^dag
    sqw_backward: np.ndarray | None = None  # (n_T, n_omega) for S_{B A}(+omega; T)
    chi_imag_spectrum: np.ndarray | None = None  # (n_T, n_omega) 0.5 * [S_{A B}(+w) - S_{B A}(-w)]
    sqw_jackknife_err: np.ndarray | None = None
    zeroth_moment_sum_rule_rel_error: float = 0.0
    kms_detailed_balance_rel_error: float = 0.0
    chi_kubo_from_spectrum_ion_meV_inv: np.ndarray | None = None
    active_transition_blocks: int = 0
    elapsed_s: float = 0.0
    g_tensor: np.ndarray | None = None
    site_positions: np.ndarray | None = None
    site_resolved_chi_tensor_ion_meV_inv: np.ndarray | None = None  # (n_T, n_sites, n_sites, 3, 3) in mu_B^2 / meV

    def to_summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method_used": self.method_used,
            "is_exact": self.is_exact,
            "symmetry_kind": self.symmetry_kind,
            "num_sites": self.num_sites,
            "num_sectors": self.num_sectors,
            "total_hilbert_dim": self.total_hilbert_dim,
            "dimension_sum_verified": self.dimension_sum_verified,
            "commutator_leakage_norm": self.commutator_leakage_norm,
            "global_ground_energy_meV": self.global_ground_energy_meV,
            "temperatures_K": self.temperatures_K.tolist(),
            "free_energy_per_site_meV": self.free_energy_per_site_meV.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": self.entropy_J_per_mol_K.tolist(),
            "chi_spin_iso_emu_per_mol": (np.trace(self.chi_spin_tensor_emu_per_mol, axis1=1, axis2=2) / 3.0).tolist(),
            "chi_vv_iso_emu_per_mol": (np.trace(self.chi_vv_tensor_emu_per_mol, axis1=1, axis2=2) / 3.0).tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_xx_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 0, 0].tolist(),
            "chi_yy_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 1, 1].tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "van_vleck_included": self.van_vleck_included,
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "krylov_truncation_rel_audit": self.krylov_truncation_rel_audit,
            "active_transition_blocks": self.active_transition_blocks,
            "zeroth_moment_sum_rule_rel_error": self.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": self.kms_detailed_balance_rel_error,
            "elapsed_s": round(self.elapsed_s, 4),
        }
        return out


class SectorResolvedThermalSolver:
    """
    Unified conserved-sector thermal & dynamical solver (`Z = sum_q Z_q` via `log-sum-exp` +
    inter-sector `O_{q' <- q}` Lehmann / two-sector FTLM).
    """

    def __init__(self, decomposition: SectorDecomposition) -> None:
        if not decomposition.dimension_sum_verified:
            raise SectorConservationError(
                f"Sector dimensions sum to {sum(decomposition.sector_dims)} != total Hilbert dim {decomposition.total_hilbert_dim}."
            )
        self.decomp = decomposition

    def solve(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        method: str = "auto",
        probe_operator_b: InterSectorOperator | None = None,
        omegas_meV: Sequence[float] | np.ndarray | None = None,
        eta_broadening_meV: float = 0.15,
        compute_susceptibility: bool = True,
        include_van_vleck: bool = True,
        exact_sector_dim_cutoff: int = 128,
        krylov_dim: int = 40,
        n_samples_per_sector: int = 12,
        n_deflate: int = 4,
        seed: int = 42,
    ) -> SectorThermalResult:
        """
        Evaluates conserved-sector thermodynamics `Z = sum_q Z_q`, inter-sector Kubo susceptibility
        `chi_{ab}(T)` (including off-diagonal CEF `g`-tensors mixing `Delta S^z = 0, +-1`), and optional
        inter-sector dynamical correlation function `S_{B^dag B}(omega; T)` & `S_{B B^dag}(omega; T)` for
        any `InterSectorOperator` `B` (such as `S_q^-`, `S_q^+`, `M_{q,a}`, or Kitaev `sigma_j^gamma`).
        """
        t0 = time.perf_counter()
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if temps.size == 0 or np.any(temps <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of positive temperatures [K].")

        max_sec_dim = max(self.decomp.sector_dims)
        m_req = str(method).strip().lower()
        if m_req == "auto":
            use_exact = max_sec_dim <= max(int(exact_sector_dim_cutoff), 256) and self.decomp.total_hilbert_dim <= 4096
        elif m_req in ("exact", "exact_lehmann", "exact_sector_lehmann"):
            use_exact = True
        elif m_req in ("ftlm", "sector_ftlm"):
            use_exact = False
        else:
            raise ValueError(f"Unknown method {method!r}; expected 'auto', 'exact_sector_lehmann', or 'sector_ftlm'.")

        if use_exact:
            return self._solve_exact_lehmann(
                temps,
                probe_operator_b=probe_operator_b,
                omegas_meV=omegas_meV,
                eta_broadening_meV=eta_broadening_meV,
                compute_susceptibility=compute_susceptibility,
                include_van_vleck=include_van_vleck,
                t0=t0,
            )
        return self._solve_sector_ftlm(
            temps,
            probe_operator_b=probe_operator_b,
            omegas_meV=omegas_meV,
            eta_broadening_meV=eta_broadening_meV,
            compute_susceptibility=compute_susceptibility,
            include_van_vleck=include_van_vleck,
            exact_sector_dim_cutoff=exact_sector_dim_cutoff,
            krylov_dim=krylov_dim,
            n_samples_per_sector=n_samples_per_sector,
            n_deflate=n_deflate,
            seed=seed,
            t0=t0,
        )

    def _build_moment_operators(self) -> Tuple[InterSectorOperator, InterSectorOperator, InterSectorOperator] | None:
        if self.decomp.symmetry_kind == "u1_sz":
            return (
                InterSectorOperator.u1_magnetic_moment(self.decomp, "x", total_sum=True),
                InterSectorOperator.u1_magnetic_moment(self.decomp, "y", total_sum=True),
                InterSectorOperator.u1_magnetic_moment(self.decomp, "z", total_sum=True),
            )
        if self.decomp.symmetry_kind == "kitaev_z2_flux":
            # Total magnetic moment M_alpha = sum_j 0.5 * sum_b g_{a,b} sigma_j^b
            ops3: List[InterSectorOperator] = []
            for a_idx, a_nm in enumerate(("x", "y", "z")):
                blks_a: List[InterSectorBlock] = []
                for j in range(self.decomp.num_sites):
                    for b_idx, b_ch in enumerate(("x", "y", "z")):
                        c_val = 0.5 * float(self.decomp.g_tensor[a_idx, b_idx])
                        if abs(c_val) > 1.0e-15:
                            blks_a.extend(
                                InterSectorOperator.kitaev_site_pauli(self.decomp, j, b_ch, scale=c_val).blocks
                            )
                ops3.append(InterSectorOperator(name=f"M_{a_nm}", blocks=tuple(blks_a), is_hermitian=True))
            return (ops3[0], ops3[1], ops3[2])
        if self.decomp.symmetry_kind in ("fermion_n_up_n_dn", "kondo_nc_sz"):
            return (
                InterSectorOperator.fermion_magnetic_moment(self.decomp, "x"),
                InterSectorOperator.fermion_magnetic_moment(self.decomp, "y"),
                InterSectorOperator.fermion_magnetic_moment(self.decomp, "z"),
            )
        return None

    def _solve_exact_lehmann(
        self,
        temps: np.ndarray,
        *,
        probe_operator_b: InterSectorOperator | None,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta_broadening_meV: float,
        compute_susceptibility: bool,
        include_van_vleck: bool,
        t0: float,
    ) -> SectorThermalResult:
        n_sec = self.decomp.num_sectors
        n_sites = self.decomp.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)

        with scoped_solver_run(
            action="sector_thermodynamics",
            family=str(self.decomp.metadata.get("family", self.decomp.symmetry_kind)),
            solver="exact_sector_lehmann",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver="exact_sector_lehmann",
                    total_units=max(1, n_sec),
                    total_samples=n_sec,
                    phase="sector_diag",
                    backend="python",
                )
            evals_by_sec: List[np.ndarray] = []
            evecs_by_sec: List[np.ndarray] = []
            e0_sec = np.zeros(n_sec, dtype=np.float64)
            e_max_global = -float("inf")
            for q_idx, sec in enumerate(self.decomp.sectors):
                stm_check_stopped()
                ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
                ew_f = np.asarray(ew, dtype=np.float64)
                evals_by_sec.append(ew_f)
                evecs_by_sec.append(ev)
                e0_sec[q_idx] = float(ew_f[0])
                e_max_global = max(e_max_global, float(ew_f[-1]))

            e_min = float(np.min(e0_sec))
            bandwidth = max(1.0, e_max_global - e_min)

            # Condition B: Overflow-free log-sum-exp partition-function assembly across sectors!
            log_z_sec = np.zeros((n_t, n_sec), dtype=np.float64)
            u1_sec = np.zeros((n_t, n_sec), dtype=np.float64)
            u2_sec = np.zeros((n_t, n_sec), dtype=np.float64)
            for q_idx in range(n_sec):
                de_q = evals_by_sec[q_idx] - e_min  # >= 0 everywhere!
                for ti, beta in enumerate(betas):
                    bw = -beta * de_q
                    sh = float(np.max(bw))
                    exp_s = np.exp(bw - sh)
                    z_s = float(np.sum(exp_s))
                    log_z_sec[ti, q_idx] = sh + math.log(z_s)
                    p_q_states = exp_s / z_s
                    e_q = evals_by_sec[q_idx]
                    u1_sec[ti, q_idx] = float(np.sum(p_q_states * e_q))
                    u2_sec[ti, q_idx] = float(np.sum(p_q_states * (e_q ** 2)))

            # Combine Z(beta) = sum_q exp(log_z_sec[ti, q]) via log-sum-exp
            max_lz = np.max(log_z_sec, axis=1, keepdims=True)
            w_rel = np.exp(log_z_sec - max_lz)
            sum_w = np.sum(w_rel, axis=1)
            log_z_tot = max_lz[:, 0] + np.log(sum_w)  # log(sum_{q,m} exp(-beta * (E_{m,q} - E_min)))
            sec_weights = w_rel / sum_w[:, None]  # P_T(q) = Z_q(T) / Z(T)

            u_tot = np.sum(sec_weights * u1_sec, axis=1)  # <H>_T [meV]
            u2_tot = np.sum(sec_weights * u2_sec, axis=1)  # <H^2>_T [meV^2]
            var_e = np.maximum(0.0, u2_tot - u_tot ** 2)

            # True free energy F(T) = E_min - k_B T * log_z_tot
            kbt = KB_MEV_PER_K * temps
            f_per_site = (e_min - kbt * log_z_tot) / float(n_sites)
            u_per_site = u_tot / float(n_sites)
            # C_mag [J/(mol K)] = R_gas * beta^2 * Var(H) / N_sites
            c_mol = R_GAS_J_PER_MOL_K * (betas ** 2) * var_e / float(n_sites)
            # S_mag [J/(mol K)] = R_gas * (log_z_tot + beta * (U_tot - E_min)) / N_sites
            s_mol = R_GAS_J_PER_MOL_K * (log_z_tot + betas * (u_tot - e_min)) / float(n_sites)

            chi_spin = np.zeros((n_t, 3, 3), dtype=np.float64)
            m_ops = self._build_moment_operators() if compute_susceptibility else None
            if compute_susceptibility and m_ops is not None:
                # Consolidate multiple operator terms linking the same `(src_q, dst_q)` pair BEFORE eigenbasis rotation!
                pair_dense_3: List[Dict[Tuple[int, int], np.ndarray]] = [{}, {}, {}]
                for a_i in range(3):
                    for blk in m_ops[a_i].blocks:
                        key = (blk.src_index, blk.dst_index)
                        mb = blk.build_dense_block()
                        if key in pair_dense_3[a_i]:
                            pair_dense_3[a_i][key] = pair_dense_3[a_i][key] + mb
                        else:
                            pair_dense_3[a_i][key] = mb

                # Thermal expectation <M_a>_T (only diagonal intra-sector `q == q'` blocks contribute!)
                m_avg = np.zeros((n_t, 3), dtype=np.float64)
                eig_blocks_3: List[Dict[Tuple[int, int], np.ndarray]] = [{}, {}, {}]
                all_pairs = set()
                for a_i in range(3):
                    for (sq, dq), mat_sd in pair_dense_3[a_i].items():
                        m_eig = evecs_by_sec[dq].conj().T @ mat_sd @ evecs_by_sec[sq]
                        eig_blocks_3[a_i][(sq, dq)] = m_eig
                        all_pairs.add((sq, dq))
                        if sq == dq:
                            diag_m = np.real(np.diag(m_eig))
                            de_q = evals_by_sec[sq] - e_min
                            for ti, beta in enumerate(betas):
                                p_abs = np.exp(-beta * de_q - log_z_tot[ti])
                                m_avg[ti, a_i] += float(np.sum(p_abs * diag_m))

                # Exact inter-sector Kubo integral across all non-zero `(sq -> dq)` blocks!
                for sq, dq in sorted(all_pairs):
                    de_s = evals_by_sec[sq] - e_min  # (d_s,)
                    de_d = evals_by_sec[dq] - e_min  # (d_d,)
                    e_min_mat = np.minimum(de_d[:, None], de_s[None, :])
                    abs_diff = np.abs(de_d[:, None] - de_s[None, :])
                    for ti, beta in enumerate(betas):
                        kern = np.exp(-beta * e_min_mat - log_z_tot[ti]) * beta * _expm1c(-beta * abs_diff)
                        for a_i in range(3):
                            ma = eig_blocks_3[a_i].get((sq, dq))
                            if ma is None:
                                continue
                            for b_i in range(a_i, 3):
                                mb = eig_blocks_3[b_i].get((sq, dq))
                                if mb is None:
                                    continue
                                # Tr[e^{-beta H} M_a(tau) M_b(0)]: <m,sq | M_a | n,dq><n,dq | M_b | m,sq>
                                # Since M_a is Hermitian, <m,sq|M_a|n,dq> = conj(<n,dq|M_a|m,sq>) = conj(ma[n, m])!
                                prod = np.real(np.conj(ma) * mb)
                                val_ion = float(np.sum(prod * kern)) / float(n_sites)
                                chi_spin[ti, a_i, b_i] += val_ion
                                if b_i != a_i:
                                    chi_spin[ti, b_i, a_i] += val_ion

                # Subtract disconnected `beta * <M_a>_T <M_b>_T / N_sites` and convert to emu/mol
                for ti, beta in enumerate(betas):
                    disc = (beta / float(n_sites)) * np.outer(m_avg[ti], m_avg[ti])
                    chi_spin[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (chi_spin[ti] - disc)

            # Site-resolved static Kubo susceptibility chi_{i,a; j,b}(T) [mu_B^2 / meV] for small spin-1/2 clusters
            site_chi_out: np.ndarray | None = None
            if (
                compute_susceptibility
                and self.decomp.local_dim == 2
                and 2 <= n_sites
                and int(self.decomp.total_hilbert_dim) <= 64
                and all(s.basis_states is not None for s in self.decomp.sectors)
            ):
                dim_f = int(self.decomp.total_hilbert_dim)
                e_full = np.empty(dim_f, dtype=np.float64)
                v_full = np.zeros((dim_f, dim_f), dtype=np.complex128)
                col_off = 0
                for sq, sec in enumerate(self.decomp.sectors):
                    d_s = sec.dim
                    e_full[col_off : col_off + d_s] = evals_by_sec[sq]
                    assert sec.basis_states is not None
                    v_full[sec.basis_states, col_off : col_off + d_s] = evecs_by_sec[sq]
                    col_off += d_s
                s_mats = [
                    np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.complex128),
                    np.array([[0.0, -0.5j], [0.5j, 0.0]], dtype=np.complex128),
                    np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128),
                ]
                g_m = np.asarray(self.decomp.g_tensor, dtype=np.float64).reshape(3, 3)
                o_eig: List[List[np.ndarray]] = []
                for i_s in range(n_sites):
                    s_site = [
                        np.kron(np.kron(np.eye(1 << i_s), sm), np.eye(1 << (n_sites - 1 - i_s)))
                        for sm in s_mats
                    ]
                    mu_site = [
                        g_m[a_i, 0] * s_site[0] + g_m[a_i, 1] * s_site[1] + g_m[a_i, 2] * s_site[2]
                        for a_i in range(3)
                    ]
                    o_eig.append([v_full.conj().T @ m_op @ v_full for m_op in mu_site])
                de_f = e_full - e_min
                e_min_f = np.minimum(de_f[:, None], de_f[None, :])
                abs_diff_f = np.abs(de_f[:, None] - de_f[None, :])
                site_chi_out = np.zeros((n_t, n_sites, n_sites, 3, 3), dtype=np.float64)
                for ti, beta in enumerate(betas):
                    w_f = np.exp(-beta * de_f - log_z_tot[ti])
                    kern_f = np.exp(-beta * e_min_f - log_z_tot[ti]) * beta * _expm1c(-beta * abs_diff_f)
                    m_site = np.zeros((n_sites, 3), dtype=np.float64)
                    for i_s in range(n_sites):
                        for a_i in range(3):
                            m_site[i_s, a_i] = float(np.real(np.sum(np.diag(o_eig[i_s][a_i]) * w_f)))
                    for i_s in range(n_sites):
                        for j_s in range(n_sites):
                            for a_i in range(3):
                                oa = o_eig[i_s][a_i]
                                for b_i in range(3):
                                    ob = o_eig[j_s][b_i]
                                    val = float(np.real(np.sum(np.conj(oa) * ob * kern_f)))
                                    site_chi_out[ti, i_s, j_s, a_i, b_i] = val - beta * m_site[i_s, a_i] * m_site[j_s, b_i]

            vv_ten = (
                np.broadcast_to(self.decomp.van_vleck_chi_emu_per_mol, (n_t, 3, 3)).copy()
                if include_van_vleck
                else np.zeros((n_t, 3, 3), dtype=np.float64)
            )
            chi_tot = chi_spin + vv_ten
            chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0

            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=max(1, n_sec),
                    total_units=max(1, n_sec),
                    state_label="done",
                    u_per_site_meV=u_per_site,
                    c_J_mol_K=c_mol,
                    s_J_mol_K=s_mol,
                    chi_iso_emu_mol=(chi_iso if compute_susceptibility else None),
                    backend="python",
                )

            # Optional inter-sector dynamical response S_{B^dag B}(omega; T) and S_{B B^dag}(omega; T)
            omegas_out: np.ndarray | None = None
            sqw_fwd: np.ndarray | None = None
            sqw_bwd: np.ndarray | None = None
            chi_im_out: np.ndarray | None = None
            chi_spec_kubo: np.ndarray | None = None
            sum_rule_err = 0.0
            kms_err = 0.0
            n_active_blks = 0

            if probe_operator_b is not None:
                eta = max(1.0e-4, float(eta_broadening_meV))
                if omegas_meV is None:
                    w_lim = max(6.0, 1.35 * bandwidth + 5.0 * eta)
                    omegas_out = np.linspace(-w_lim, +w_lim, 301, dtype=np.float64)
                else:
                    omegas_out = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
                n_w = int(omegas_out.size)
                sqw_fwd = np.zeros((n_t, n_w), dtype=np.float64)
                sqw_bwd = np.zeros((n_t, n_w), dtype=np.float64)
                sqw_bwd_neg_w = np.zeros((n_t, n_w), dtype=np.float64)
                chi_spec_kubo = np.zeros(n_t, dtype=np.float64)

                # Consolidate blocks of B by `(src_q, dst_q)`
                b_pairs: Dict[Tuple[int, int], np.ndarray] = {}
                for blk in probe_operator_b.blocks:
                    key = (blk.src_index, blk.dst_index)
                    mb = blk.build_dense_block()
                    b_pairs[key] = (b_pairs[key] + mb) if key in b_pairs else mb
                n_active_blks = len(b_pairs)

                # Disconnected thermal expectation <B>_T (non-zero only on sq == dq)
                b_mean = np.zeros(n_t, dtype=np.complex128)
                b_eig_map: Dict[Tuple[int, int], np.ndarray] = {}
                for (sq, dq), mb in b_pairs.items():
                    be = evecs_by_sec[dq].conj().T @ mb @ evecs_by_sec[sq]
                    b_eig_map[(sq, dq)] = be
                    if sq == dq:
                        diag_b = np.diag(be)
                        de_q = evals_by_sec[sq] - e_min
                        for ti, beta in enumerate(betas):
                            p_abs = np.exp(-beta * de_q - log_z_tot[ti])
                            b_mean[ti] += np.sum(p_abs * diag_b)

                pref_gauss = math.sqrt(2.0 * math.pi) / eta
                exact_m0_fwd = np.zeros(n_t, dtype=np.float64)
                kms_pole_num = 0.0
                kms_pole_den = 0.0

                for (sq, dq), be in b_eig_map.items():
                    de_s = evals_by_sec[sq] - e_min  # (d_s,)
                    de_d = evals_by_sec[dq] - e_min  # (d_d,)
                    # Excitation frequency for B: |m, sq> -> |n, dq> is omega = E_{n, dq} - E_{m, sq}
                    d_omega = de_d[:, None] - de_s[None, :]  # (d_d, d_s)
                    for ti, beta in enumerate(betas):
                        be_conn = be.copy()
                        if sq == dq:
                            np.fill_diagonal(be_conn, np.diag(be_conn) - b_mean[ti])
                        mod_sq = (be_conn.real ** 2) + (be_conn.imag ** 2)  # |<n, dq | dB | m, sq>|^2
                        p_s = np.exp(-beta * de_s - log_z_tot[ti])  # (d_s,)
                        p_d = np.exp(-beta * de_d - log_z_tot[ti])  # (d_d,)

                        # Forward S_{B^dag B}(+w; T): initial m in sq, final n in dq, pole at +d_omega[n, m]
                        w_fwd = mod_sq * p_s[None, :]  # (d_d, d_s)
                        exact_m0_fwd[ti] += float(np.sum(w_fwd))
                        # Backward S_{B B^dag}(+w; T): B^dag maps |n, dq> -> |m, sq>, pole at -d_omega[n, m]!
                        w_bwd_at_neg = mod_sq * p_d[:, None]  # pole at omega = -(E_{n,dq} - E_{m,sq})

                        # Pole-level KMS detailed balance check: w_bwd_at_neg == exp(-beta * d_omega) * w_fwd.
                        # NOTE: both sides share mod_sq, so this is p_d / p_s == exp(-beta d_omega), an identity of
                        # the Boltzmann weights (kind: self_consistency); it does not validate the spectrum.
                        mask_safe = np.abs(beta * d_omega) <= 40.0
                        if np.any(mask_safe):
                            kms_lhs = w_bwd_at_neg[mask_safe]
                            kms_rhs = np.exp(-beta * d_omega[mask_safe]) * w_fwd[mask_safe]
                            kms_pole_num = max(kms_pole_num, float(np.max(np.abs(kms_lhs - kms_rhs))))
                            kms_pole_den = max(kms_pole_den, float(np.max(np.abs(kms_rhs))))

                        # Kubo integral sum_{m,n} |<n|dB|m>|^2 (p_s[m] - p_d[n]) / (E_n - E_m)
                        e_min_pair = np.minimum(de_d[:, None], de_s[None, :])
                        kern_kubo = np.exp(-beta * e_min_pair - log_z_tot[ti]) * beta * _expm1c(-beta * np.abs(d_omega))
                        chi_spec_kubo[ti] += float(np.sum(mod_sq * kern_kubo))

                        # Accumulate Gaussian-broadened spectra onto omegas_out
                        # Flatten non-negligible poles for fast vectorized evaluation
                        nz = (w_fwd + w_bwd_at_neg) > 1.0e-18
                        if np.any(nz):
                            poles_f = d_omega[nz]
                            wf_nz = w_fwd[nz]
                            wb_nz = w_bwd_at_neg[nz]
                            g_fwd = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] - poles_f[:, None]) / eta) ** 2))
                            g_bwd = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] + poles_f[:, None]) / eta) ** 2))
                            sqw_fwd[ti] += wf_nz @ g_fwd
                            sqw_bwd[ti] += wb_nz @ g_bwd
                            # Evaluate S_{BA}(-w) directly at -omegas_out (poles of S_{BA}(w) are at -poles_f,
                            # so -w - (-poles_f) = -(w - poles_f), using exact g_fwd kernel!).
                            sqw_bwd_neg_w[ti] += wb_nz @ g_fwd

                # Sectors q where P_q B P_q == 0 (absent from b_eig_map) still carry the connected
                # zero-frequency shift P_q (B - <B>_T I) P_q = -<B>_T P_q when <B>_T != 0:
                g0_zero = pref_gauss * np.exp(-0.5 * ((omegas_out / eta) ** 2))
                for q_zero in range(n_sec):
                    if (q_zero, q_zero) in b_eig_map:
                        continue
                    for ti, beta in enumerate(betas):
                        mod_mean_sq = float((b_mean[ti].real ** 2) + (b_mean[ti].imag ** 2))
                        if mod_mean_sq <= 1.0e-30:
                            continue
                        w_z = mod_mean_sq * float(sec_weights[ti, q_zero])
                        exact_m0_fwd[ti] += w_z
                        chi_spec_kubo[ti] += w_z * beta
                        if w_z > 1.0e-18:
                            sqw_fwd[ti] += w_z * g0_zero
                            sqw_bwd[ti] += w_z * g0_zero
                            sqw_bwd_neg_w[ti] += w_z * g0_zero

                kms_err = kms_pole_num / max(1.0e-15, kms_pole_den)
                chi_im_out = 0.5 * (sqw_fwd - sqw_bwd_neg_w)

                # Audit 0th-moment sum rule: int (dw / 2pi) S_{B^dag B}(w; T) == <dB^dag dB>_T
                dw = np.gradient(omegas_out)
                num_m0 = np.sum(sqw_fwd * dw[None, :], axis=1) / (2.0 * math.pi)
                denom_m0 = np.maximum(1.0e-12, exact_m0_fwd)
                sum_rule_err = float(np.max(np.abs(num_m0 - exact_m0_fwd) / denom_m0))

        zeros_t = np.zeros(n_t, dtype=np.float64)
        return SectorThermalResult(
            method_used="exact_sector_lehmann",
            is_exact=True,
            symmetry_kind=self.decomp.symmetry_kind,
            num_sites=n_sites,
            num_sectors=n_sec,
            total_hilbert_dim=self.decomp.total_hilbert_dim,
            dimension_sum_verified=self.decomp.dimension_sum_verified,
            commutator_leakage_norm=self.decomp.commutator_leakage_norm,
            temperatures_K=temps,
            sector_labels=tuple(s.label_str for s in self.decomp.sectors),
            sector_dims=self.decomp.sector_dims,
            sector_ground_energies_meV=e0_sec,
            sector_thermal_weights=sec_weights,
            log_partition_function=log_z_tot,
            global_ground_energy_meV=e_min,
            free_energy_per_site_meV=f_per_site,
            internal_energy_per_site_meV=u_per_site,
            specific_heat_J_per_mol_K=c_mol,
            entropy_J_per_mol_K=s_mol,
            chi_spin_tensor_emu_per_mol=chi_spin,
            chi_vv_tensor_emu_per_mol=vv_ten,
            chi_kubo_tensor_emu_per_mol=chi_tot,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_included=bool(include_van_vleck),
            internal_energy_err_meV=zeros_t,
            specific_heat_err_J_per_mol_K=zeros_t,
            chi_iso_err_emu_per_mol=zeros_t,
            krylov_truncation_rel_audit=0.0,
            omegas_meV=omegas_out,
            sqw_forward=sqw_fwd,
            sqw_backward=sqw_bwd,
            chi_imag_spectrum=chi_im_out,
            sqw_jackknife_err=np.zeros_like(sqw_fwd) if sqw_fwd is not None else None,
            zeroth_moment_sum_rule_rel_error=sum_rule_err,
            kms_detailed_balance_rel_error=kms_err,
            chi_kubo_from_spectrum_ion_meV_inv=chi_spec_kubo,
            active_transition_blocks=n_active_blks,
            elapsed_s=time.perf_counter() - t0,
            g_tensor=np.asarray(self.decomp.g_tensor, dtype=np.float64).copy(),
            site_positions=(
                np.asarray(self.decomp.site_positions, dtype=np.float64).copy()
                if self.decomp.metadata.get("has_explicit_positions", True)
                else None
            ),
            site_resolved_chi_tensor_ion_meV_inv=site_chi_out,
        )

    def _solve_sector_ftlm(
        self,
        temps: np.ndarray,
        *,
        probe_operator_b: InterSectorOperator | None,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta_broadening_meV: float,
        compute_susceptibility: bool,
        include_van_vleck: bool,
        exact_sector_dim_cutoff: int,
        krylov_dim: int,
        n_samples_per_sector: int,
        n_deflate: int,
        seed: int,
        t0: float,
    ) -> SectorThermalResult:
        """
        Two-sector Finite-Temperature Lanczos estimator (`is_exact=False`):
          - Solves small boundary sectors (`dim <= exact_sector_dim_cutoff`) deterministically.
          - On larger sectors, deflates the lowest `n_deflate` eigenstates deterministically and
            samples `R = n_samples_per_sector` orthogonalized trace vectors on the high-energy
            complement, building primary Krylov spaces in `H_q` and secondary Krylov spaces in `H_{q'}`
            for non-zero `O_{q' <- q}` blocks.
          - Reports Leave-One-Out Jackknife 1-sigma statistical uncertainties AND a Krylov-dimension
            convergence audit comparing `M = krylov_dim` against `M_sub = max(4, int(0.75 * krylov_dim))`.
        """
        rng = np.random.default_rng(int(seed))
        n_sec = self.decomp.num_sectors
        n_sites = self.decomp.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        r_samp = max(2, int(n_samples_per_sector))
        m_kry = max(6, int(krylov_dim))
        m_sub = max(4, int(round(0.75 * m_kry)))

        m_ops = self._build_moment_operators() if compute_susceptibility else None

        with scoped_solver_run(
            action="sector_thermodynamics",
            family=str(self.decomp.metadata.get("family", self.decomp.symmetry_kind)),
            solver="sector_ftlm",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver="sector_ftlm",
                    total_units=max(1, n_sec),
                    total_samples=r_samp,
                    phase="sector_ftlm",
                    backend="python",
                )

            # First pass: collect deflated/exact eigenpairs and random Krylov Ritz decompositions per sector
            # Store per-sample (s = 0 .. R-1) unnormalized Boltzmann accumulators so Leave-One-Out Jackknife
            # works cleanly across all sectors simultaneously!
            sec_e0 = np.zeros(n_sec, dtype=np.float64)
            e_max_est = -float("inf")

            # Per sector q:
            # - exact/deflated deterministic states: (evals_det, vecs_det)
            # - stochastic samples s=0..R-1: list of (evals_r, vecs_r, weights_sq_scaled, vec_r_raw, evals_sub, weights_sub_sq)
            det_evals: List[np.ndarray] = []
            det_vecs: List[np.ndarray] = []
            stoch_samples: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []

            for q_idx, sec in enumerate(self.decomp.sectors):
                stm_check_stopped()
                if sec.dim <= int(exact_sector_dim_cutoff):
                    ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
                    ew_f = np.asarray(ew, dtype=np.float64)
                    det_evals.append(ew_f)
                    det_vecs.append(ev)
                    stoch_samples.append([])
                    sec_e0[q_idx] = float(ew_f[0])
                    e_max_est = max(e_max_est, float(ew_f[-1]))
                else:
                    ew_d, ev_d = _deflate_lowest_sector_eigenpairs(sec, n_deflate, m_kry, rng)
                    det_evals.append(ew_d)
                    det_vecs.append(ev_d)
                    k_def = int(ew_d.size)
                    rem_dim = sec.dim - k_def
                    s_list = []
                    min_e_q = float(ew_d[0]) if k_def > 0 else float("inf")
                    max_e_q = float(ew_d[-1]) if k_def > 0 else -float("inf")
                    for _ in range(r_samp):
                        stm_check_stopped()
                        rv_raw = rng.standard_normal(sec.dim) + 1j * rng.standard_normal(sec.dim)
                        if k_def > 0:
                            rv_raw -= ev_d @ (ev_d.conj().T @ rv_raw)
                        nrm_rv = float(np.linalg.norm(rv_raw))
                        if nrm_rv <= 1.0e-14 or rem_dim <= 0:
                            continue
                        # Scale so ||r_s||^2 == rem_dim (exact trace of I - P_low with zero norm variance!)
                        r_scaled = rv_raw * (math.sqrt(float(rem_dim)) / nrm_rv)
                        ew_k, rvecs_k, ov_k, _ = _reorth_lanczos_basis_and_ritz(
                            sec.apply_h_meV, r_scaled, m_kry, ortho_projector_cols=ev_d
                        )
                        # Also sub-Krylov M_sub audit from the identical starting vector
                        ew_sub, _, ov_sub, _ = _reorth_lanczos_basis_and_ritz(
                            sec.apply_h_meV, r_scaled, m_sub, ortho_projector_cols=ev_d
                        )
                        w_amp = ov_k * math.sqrt(float(rem_dim))  # <r_scaled | psi_j>
                        w_sub_sq = (np.abs(ov_sub) ** 2) * float(rem_dim)
                        s_list.append((ew_k, rvecs_k, w_amp, r_scaled, ew_sub, w_sub_sq))
                        if ew_k.size > 0:
                            min_e_q = min(min_e_q, float(ew_k[0]))
                            max_e_q = max(max_e_q, float(ew_k[-1]))
                    stoch_samples.append(s_list)
                    sec_e0[q_idx] = min_e_q
                    e_max_est = max(e_max_est, max_e_q)

            e_min = float(np.min(sec_e0))
            bandwidth = max(1.0, e_max_est - e_min)

            # Build per-replicate (s = 0 .. R-1) shifted partition & moment accumulators across all sectors:
            # At temperature ti, shift all exponentials by `-beta * e_min` so every weight is in (0, 1]!
            z_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            e1_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            e2_rep = np.zeros((r_samp, n_t), dtype=np.float64)
            z_sec_mean = np.zeros((n_t, n_sec), dtype=np.float64)

            z_sub_tot = np.zeros(n_t, dtype=np.float64)
            e1_sub_tot = np.zeros(n_t, dtype=np.float64)

            for q_idx in range(n_sec):
                ew_d = det_evals[q_idx]
                s_list = stoch_samples[q_idx]
                for ti, beta in enumerate(betas):
                    z_det = float(np.sum(np.exp(-beta * (ew_d - e_min)))) if ew_d.size > 0 else 0.0
                    e1_det = float(np.sum(np.exp(-beta * (ew_d - e_min)) * ew_d)) if ew_d.size > 0 else 0.0
                    e2_det = float(np.sum(np.exp(-beta * (ew_d - e_min)) * (ew_d ** 2))) if ew_d.size > 0 else 0.0
                    if not s_list:
                        z_rep[:, ti] += z_det
                        e1_rep[:, ti] += e1_det
                        e2_rep[:, ti] += e2_det
                        z_sec_mean[ti, q_idx] = z_det
                        z_sub_tot[ti] += z_det
                        e1_sub_tot[ti] += e1_det
                    else:
                        n_s = len(s_list)
                        z_sub_tot[ti] += z_det
                        e1_sub_tot[ti] += e1_det
                        for s_i, (ew_k, _, w_amp, _, ew_sub, w_sub_sq) in enumerate(s_list):
                            w_sq = (w_amp.real ** 2) + (w_amp.imag ** 2)
                            bol = np.exp(-beta * (ew_k - e_min)) * w_sq
                            zs = z_det + float(np.sum(bol))
                            e1s = e1_det + float(np.sum(bol * ew_k))
                            e2s = e2_det + float(np.sum(bol * (ew_k ** 2)))
                            z_rep[s_i, ti] += zs
                            e1_rep[s_i, ti] += e1s
                            e2_rep[s_i, ti] += e2s
                            z_sec_mean[ti, q_idx] += zs / float(n_s)

                            bol_sub = np.exp(-beta * (ew_sub - e_min)) * w_sub_sq
                            z_sub_tot[ti] += float(np.sum(bol_sub)) / float(n_s)
                            e1_sub_tot[ti] += float(np.sum(bol_sub * ew_sub)) / float(n_s)

            z_mean = np.mean(z_rep, axis=0)
            e1_mean = np.mean(e1_rep, axis=0)
            e2_mean = np.mean(e2_rep, axis=0)
            log_z_tot = np.log(np.maximum(1.0e-300, z_mean))
            sec_weights = z_sec_mean / np.maximum(1.0e-300, np.sum(z_sec_mean, axis=1, keepdims=True))

            u_tot = e1_mean / z_mean
            u2_tot = e2_mean / z_mean
            var_e = np.maximum(0.0, u2_tot - u_tot ** 2)
            kbt = KB_MEV_PER_K * temps
            f_per_site = (e_min - kbt * log_z_tot) / float(n_sites)
            u_per_site = u_tot / float(n_sites)
            c_mol = R_GAS_J_PER_MOL_K * (betas ** 2) * var_e / float(n_sites)
            s_mol = R_GAS_J_PER_MOL_K * (log_z_tot + betas * (u_tot - e_min)) / float(n_sites)

            # Krylov truncation audit: max relative energy drift between M_kry and M_sub
            u_sub_per_site = (e1_sub_tot / np.maximum(1.0e-300, z_sub_tot)) / float(n_sites)
            krylov_audit = float(
                np.max(np.abs(u_per_site - u_sub_per_site) / np.maximum(1.0e-3, np.abs(u_per_site)))
            )

            # Leave-One-Out Jackknife uncertainties for U(T) and C_mag(T)
            u_jk = np.zeros((r_samp, n_t), dtype=np.float64)
            c_jk = np.zeros((r_samp, n_t), dtype=np.float64)
            for s_i in range(r_samp):
                z_loo = (np.sum(z_rep, axis=0) - z_rep[s_i]) / float(r_samp - 1)
                e1_loo = (np.sum(e1_rep, axis=0) - e1_rep[s_i]) / float(r_samp - 1)
                e2_loo = (np.sum(e2_rep, axis=0) - e2_rep[s_i]) / float(r_samp - 1)
                u_l = e1_loo / np.maximum(1.0e-300, z_loo)
                v_l = np.maximum(0.0, e2_loo / np.maximum(1.0e-300, z_loo) - u_l ** 2)
                u_jk[s_i] = u_l / float(n_sites)
                c_jk[s_i] = R_GAS_J_PER_MOL_K * (betas ** 2) * v_l / float(n_sites)
            jk_pref = math.sqrt(float(r_samp - 1))
            u_err = jk_pref * np.std(u_jk, axis=0, ddof=0)
            c_err = jk_pref * np.std(c_jk, axis=0, ddof=0)

            # Two-sector Kubo susceptibility estimator across non-zero (sq -> dq) blocks!
            chi_num_rep = np.zeros((r_samp, n_t, 3, 3), dtype=np.float64)
            m_first_rep = np.zeros((r_samp, n_t, 3), dtype=np.float64)

            if compute_susceptibility and m_ops is not None:
                # Group blocks of M_0, M_1, M_2 by `(sq, dq)`
                pair_blks_3: List[Dict[Tuple[int, int], List[InterSectorBlock]]] = [{}, {}, {}]
                all_pairs = set()
                for a_i in range(3):
                    for blk in m_ops[a_i].blocks:
                        key = (blk.src_index, blk.dst_index)
                        pair_blks_3[a_i].setdefault(key, []).append(blk)
                        all_pairs.add(key)

                def _apply_sum_blks(blks: Sequence[InterSectorBlock], vec: np.ndarray, d_out: int) -> np.ndarray:
                    out = np.zeros(d_out, dtype=np.complex128)
                    for b_item in blks:
                        out += b_item.apply_vec(vec)
                    return out

                for sq, dq in sorted(all_pairs):
                    stm_check_stopped()
                    sec_dst = self.decomp.sectors[dq]
                    ew_d = det_evals[sq]
                    ev_d = det_vecs[sq]
                    s_list = stoch_samples[sq]

                    # 1) Deterministic deflated states |v_a> in H_sq -> secondary Lanczos in H_dq!
                    det_num = np.zeros((n_t, 3, 3), dtype=np.float64)
                    det_m1 = np.zeros((n_t, 3), dtype=np.float64)
                    for a_st in range(ew_d.size):
                        va = ev_d[:, a_st]
                        ea = float(ew_d[a_st]) - e_min
                        if sq == dq:
                            for a_i in range(3):
                                blks_a = pair_blks_3[a_i].get((sq, dq))
                                if blks_a:
                                    m_diag = float(np.real(np.vdot(va, _apply_sum_blks(blks_a, va, sec_dst.dim))))
                                    det_m1[:, a_i] += np.exp(-betas * ea) * m_diag
                        # Build secondary Krylov subspace in H_dq for each active M_b |v_a>
                        sec_states_3: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float] | None] = [None, None, None]
                        mv_3: List[np.ndarray | None] = [None, None, None]
                        for b_i in range(3):
                            blks_b = pair_blks_3[b_i].get((sq, dq))
                            if not blks_b:
                                continue
                            mv = _apply_sum_blks(blks_b, va, sec_dst.dim)
                            mv_3[b_i] = mv
                            ew2, rv2, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_dst.apply_h_meV, mv, m_kry)
                            if nrm2 > 1.0e-14:
                                sec_states_3[b_i] = (ew2 - e_min, rv2, ov2 * nrm2, nrm2)
                        for b_i in range(3):
                            if sec_states_3[b_i] is None:
                                continue
                            de2, rv2, amp_b, _ = sec_states_3[b_i]  # amp_b[k] = <phi_k | M_b | v_a>
                            e_min_k = np.minimum(de2, ea)
                            abs_dk = np.abs(de2 - ea)
                            for a_i in range(3):
                                if mv_3[a_i] is None:
                                    continue
                                # Since M_a is Hermitian on the full space, (M_a)_{sq <- dq} = ((M_a)_{dq <- sq})^dag,
                                # so <v_a | M_a | phi_k> == conj(<phi_k | (M_a)_{dq <- sq} | v_a>) = (mv_3[a_i]^dag @ rv2)[k]!
                                amp_a = mv_3[a_i].conj() @ rv2  # (m2,)
                                prod_k = np.real(amp_a * amp_b)
                                for ti, beta in enumerate(betas):
                                    kern = np.exp(-beta * e_min_k) * beta * _expm1c(-beta * abs_dk)
                                    det_num[ti, a_i, b_i] += float(np.sum(prod_k * kern))

                    chi_num_rep += det_num[None, :, :, :]
                    m_first_rep += det_m1[None, :, :]

                    # 2) Stochastic high-energy complement samples s = 0 .. R-1
                    for s_i, (ew1, rv1, w_amp1, r_scaled, _, _) in enumerate(s_list):
                        if ew1.size == 0:
                            continue
                        de1 = ew1 - e_min  # (m1,)
                        if sq == dq:
                            for a_i in range(3):
                                blks_a = pair_blks_3[a_i].get((sq, dq))
                                if blks_a:
                                    mr = _apply_sum_blks(blks_a, r_scaled, sec_dst.dim)
                                    # <r_s | psi_j><psi_j | M_a | r_s>
                                    ov_mr = rv1.conj().T @ mr
                                    wt_j = np.real(w_amp1 * ov_mr)
                                    for ti, beta in enumerate(betas):
                                        m_first_rep[s_i, ti, a_i] += float(np.sum(np.exp(-beta * de1) * wt_j))

                        # Precompute M_a(dq <- sq) @ rv1 (shape d_dq x m1) for active axes a
                        m_rv1: List[np.ndarray | None] = [None, None, None]
                        for a_i in range(3):
                            blks_a = pair_blks_3[a_i].get((sq, dq))
                            if blks_a:
                                mat_a = np.column_stack(
                                    [_apply_sum_blks(blks_a, rv1[:, j], sec_dst.dim) for j in range(ew1.size)]
                                )
                                m_rv1[a_i] = mat_a

                        for b_i in range(3):
                            blks_b = pair_blks_3[b_i].get((sq, dq))
                            if not blks_b:
                                continue
                            mr_b = _apply_sum_blks(blks_b, r_scaled, sec_dst.dim)
                            ew2, rv2, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_dst.apply_h_meV, mr_b, m_kry)
                            if nrm2 <= 1.0e-14 or ew2.size == 0:
                                continue
                            de2 = ew2 - e_min  # (m2,)
                            amp2 = ov2 * nrm2  # <phi_k | M_b | r_scaled> (m2,)
                            e_min_jk = np.minimum(de2[:, None], de1[None, :])  # (m2, m1)
                            abs_djk = np.abs(de2[:, None] - de1[None, :])
                            for a_i in range(3):
                                if m_rv1[a_i] is None:
                                    continue
                                # O_{k, j} = <psi_j | M_a^dag | phi_k> = ((M_a @ psi_j)^dag @ phi_k) = (m_rv1[a_i]^dag @ rv2).T[k, j]
                                o_kj = (rv2.conj().T @ m_rv1[a_i]).conj()  # (m2, m1): conj(<phi_k | M_a | psi_j>) = <psi_j | M_a | phi_k>
                                weight_kj = np.real(amp2[:, None] * o_kj * w_amp1[None, :])
                                for ti, beta in enumerate(betas):
                                    kern = np.exp(-beta * e_min_jk) * beta * _expm1c(-beta * abs_djk)
                                    chi_num_rep[s_i, ti, a_i, b_i] += float(np.sum(weight_kj * kern))

            chi_spin = np.zeros((n_t, 3, 3), dtype=np.float64)
            chi_iso_err = np.zeros(n_t, dtype=np.float64)
            if compute_susceptibility and m_ops is not None:
                num_mean = np.mean(chi_num_rep, axis=0)
                m1_mean = np.mean(m_first_rep, axis=0) / z_mean[:, None]
                for ti, beta in enumerate(betas):
                    sym_num = 0.5 * (num_mean[ti] + num_mean[ti].T) / (z_mean[ti] * float(n_sites))
                    disc = (beta / float(n_sites)) * np.outer(m1_mean[ti], m1_mean[ti])
                    chi_spin[ti] = CHI_ION_MEV_TO_EMU_PER_MOL * (sym_num - disc)

                chi_iso_jk = np.zeros((r_samp, n_t), dtype=np.float64)
                for s_i in range(r_samp):
                    z_loo = (np.sum(z_rep, axis=0) - z_rep[s_i]) / float(r_samp - 1)
                    num_loo = (np.sum(chi_num_rep, axis=0) - chi_num_rep[s_i]) / float(r_samp - 1)
                    m1_loo = ((np.sum(m_first_rep, axis=0) - m_first_rep[s_i]) / float(r_samp - 1)) / z_loo[:, None]
                    for ti, beta in enumerate(betas):
                        sym_l = 0.5 * (num_loo[ti] + num_loo[ti].T) / (z_loo[ti] * float(n_sites))
                        disc_l = (beta / float(n_sites)) * np.outer(m1_loo[ti], m1_loo[ti])
                        c_l = CHI_ION_MEV_TO_EMU_PER_MOL * (sym_l - disc_l)
                        chi_iso_jk[s_i, ti] = float(np.trace(c_l)) / 3.0
                chi_iso_err = jk_pref * np.std(chi_iso_jk, axis=0, ddof=0)

            vv_ten = (
                np.broadcast_to(self.decomp.van_vleck_chi_emu_per_mol, (n_t, 3, 3)).copy()
                if include_van_vleck
                else np.zeros((n_t, 3, 3), dtype=np.float64)
            )
            chi_tot = chi_spin + vv_ten
            chi_iso = np.trace(chi_tot, axis1=1, axis2=2) / 3.0

            # Optional two-sector FTLM dynamical response S_{B^dag B}(omega; T) & S_{B B^dag}(omega; T)
            omegas_out = None
            sqw_fwd = None
            sqw_bwd = None
            chi_im_out = None
            sqw_err = None
            chi_spec_kubo = None
            sum_rule_err = 0.0
            kms_err = 0.0
            n_active_blks = 0

            if probe_operator_b is not None:
                eta = max(1.0e-4, float(eta_broadening_meV))
                if omegas_meV is None:
                    w_lim = max(6.0, 1.35 * bandwidth + 5.0 * eta)
                    omegas_out = np.linspace(-w_lim, +w_lim, 301, dtype=np.float64)
                else:
                    omegas_out = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
                n_w = int(omegas_out.size)
                pref_gauss = math.sqrt(2.0 * math.pi) / eta

                b_pair_blks: Dict[Tuple[int, int], List[InterSectorBlock]] = {}
                for blk in probe_operator_b.blocks:
                    b_pair_blks.setdefault((blk.src_index, blk.dst_index), []).append(blk)
                n_active_blks = len(b_pair_blks)

                sqw_fwd_rep = np.zeros((r_samp, n_t, n_w), dtype=np.float64)
                sqw_bwd_rep = np.zeros((r_samp, n_t, n_w), dtype=np.float64)
                m0_fwd_rep = np.zeros((r_samp, n_t), dtype=np.float64)
                kubo_b_rep = np.zeros((r_samp, n_t), dtype=np.float64)

                def _apply_b_pair(blks: Sequence[InterSectorBlock], vec: np.ndarray, d_out: int) -> np.ndarray:
                    out = np.zeros(d_out, dtype=np.complex128)
                    for b_item in blks:
                        out += b_item.apply_vec(vec)
                    return out

                def _apply_bdag_pair(blks: Sequence[InterSectorBlock], vec: np.ndarray, d_out: int) -> np.ndarray:
                    out = np.zeros(d_out, dtype=np.complex128)
                    for b_item in blks:
                        out += b_item.apply_adjoint_vec(vec)
                    return out

                # Estimate <B>_T first if diagonal intra-sector blocks exist
                b_first_rep = np.zeros((r_samp, n_t), dtype=np.complex128)
                for (sq, dq), blks in b_pair_blks.items():
                    if sq != dq:
                        continue
                    sec_s = self.decomp.sectors[sq]
                    ew_d = det_evals[sq]
                    ev_d = det_vecs[sq]
                    det_b1 = np.zeros(n_t, dtype=np.complex128)
                    for a_st in range(ew_d.size):
                        va = ev_d[:, a_st]
                        ea = float(ew_d[a_st]) - e_min
                        b_diag = complex(np.vdot(va, _apply_b_pair(blks, va, sec_s.dim)))
                        det_b1 += np.exp(-betas * ea) * b_diag
                    b_first_rep += det_b1[None, :]
                    for s_i, (ew1, rv1, w_amp1, r_scaled, _, _) in enumerate(stoch_samples[sq]):
                        if ew1.size == 0:
                            continue
                        de1 = ew1 - e_min
                        br = _apply_b_pair(blks, r_scaled, sec_s.dim)
                        wt_j = w_amp1 * (rv1.conj().T @ br)
                        for ti, beta in enumerate(betas):
                            b_first_rep[s_i, ti] += np.sum(np.exp(-beta * de1) * wt_j)
                b_mean_t = np.mean(b_first_rep, axis=0) / z_mean

                # 1) Forward channel S_{dB^dag dB}(+w; T) from (sq -> dq)
                for (sq, dq), blks in b_pair_blks.items():
                    sec_dst = self.decomp.sectors[dq]
                    ew_d = det_evals[sq]
                    ev_d = det_vecs[sq]
                    det_sqw = np.zeros((n_t, n_w), dtype=np.float64)
                    det_m0 = np.zeros(n_t, dtype=np.float64)
                    det_kb = np.zeros(n_t, dtype=np.float64)
                    for a_st in range(ew_d.size):
                        va = ev_d[:, a_st]
                        ea = float(ew_d[a_st]) - e_min
                        bv_raw = _apply_b_pair(blks, va, sec_dst.dim)
                        for ti, beta in enumerate(betas):
                            bv = bv_raw - (b_mean_t[ti] * va if sq == dq else 0.0)
                            ew2, _, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_dst.apply_h_meV, bv, m_kry)
                            if nrm2 <= 1.0e-14 or ew2.size == 0:
                                continue
                            de2 = ew2 - e_min
                            poles = de2 - ea
                            wts = np.exp(-beta * ea) * ((np.abs(ov2) ** 2) * (nrm2 ** 2))
                            det_m0[ti] += float(np.sum(wts))
                            e_min_k = np.minimum(de2, ea)
                            det_kb[ti] += float(
                                np.sum(
                                    ((np.abs(ov2) ** 2) * (nrm2 ** 2))
                                    * np.exp(-beta * e_min_k)
                                    * beta
                                    * _expm1c(-beta * np.abs(poles))
                                )
                            )
                            g_mat_w = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] - poles[:, None]) / eta) ** 2))
                            det_sqw[ti] += wts @ g_mat_w
                    sqw_fwd_rep += det_sqw[None, :, :]
                    m0_fwd_rep += det_m0[None, :]
                    kubo_b_rep += det_kb[None, :]

                    for s_i, (ew1, rv1, w_amp1, r_scaled, _, _) in enumerate(stoch_samples[sq]):
                        if ew1.size == 0:
                            continue
                        de1 = ew1 - e_min
                        b_rv1 = np.column_stack(
                            [_apply_b_pair(blks, rv1[:, j], sec_dst.dim) for j in range(ew1.size)]
                        )
                        br_raw = _apply_b_pair(blks, r_scaled, sec_dst.dim)
                        for ti, beta in enumerate(betas):
                            br = br_raw - (b_mean_t[ti] * r_scaled if sq == dq else 0.0)
                            b_rv1_c = b_rv1 - (b_mean_t[ti] * rv1 if sq == dq else 0.0)
                            ew2, rv2, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_dst.apply_h_meV, br, m_kry)
                            if nrm2 <= 1.0e-14 or ew2.size == 0:
                                continue
                            de2 = ew2 - e_min
                            amp2 = ov2 * nrm2
                            o_kj = (rv2.conj().T @ b_rv1_c).conj()  # <psi_j | dB^dag | phi_k>
                            w_kj = np.real(amp2[:, None] * o_kj * w_amp1[None, :])
                            poles = de2[:, None] - de1[None, :]  # (m2, m1)
                            bol_kj = np.exp(-beta * de1)[None, :] * w_kj
                            m0_fwd_rep[s_i, ti] += float(np.sum(bol_kj))
                            e_min_jk = np.minimum(de2[:, None], de1[None, :])
                            kubo_b_rep[s_i, ti] += float(
                                np.sum(w_kj * np.exp(-beta * e_min_jk) * beta * _expm1c(-beta * np.abs(poles)))
                            )
                            p_flat = poles.reshape(-1)
                            b_flat = bol_kj.reshape(-1)
                            g_mat_w = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] - p_flat[:, None]) / eta) ** 2))
                            sqw_fwd_rep[s_i, ti] += b_flat @ g_mat_w

                # 2) Backward channel S_{dB dB^dag}(+w; T) and S_{dB dB^dag}(-w; T) from (dq -> sq) via B^dag!
                sqw_bwd_neg_rep = np.zeros_like(sqw_bwd_rep)
                for (sq, dq), blks in b_pair_blks.items():
                    sec_src = self.decomp.sectors[sq]
                    ew_d = det_evals[dq]
                    ev_d = det_vecs[dq]
                    det_bwd = np.zeros((n_t, n_w), dtype=np.float64)
                    det_bwd_neg = np.zeros((n_t, n_w), dtype=np.float64)
                    for a_st in range(ew_d.size):
                        va = ev_d[:, a_st]
                        ea = float(ew_d[a_st]) - e_min
                        bdv_raw = _apply_bdag_pair(blks, va, sec_src.dim)
                        for ti, beta in enumerate(betas):
                            bdv = bdv_raw - (np.conj(b_mean_t[ti]) * va if sq == dq else 0.0)
                            ew2, _, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_src.apply_h_meV, bdv, m_kry)
                            if nrm2 <= 1.0e-14 or ew2.size == 0:
                                continue
                            de2 = ew2 - e_min
                            poles = de2 - ea
                            wts = np.exp(-beta * ea) * ((np.abs(ov2) ** 2) * (nrm2 ** 2))
                            g_mat_w = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] - poles[:, None]) / eta) ** 2))
                            g_mat_neg_w = pref_gauss * np.exp(-0.5 * (((-omegas_out[None, :] - poles[:, None]) / eta) ** 2))
                            det_bwd[ti] += wts @ g_mat_w
                            det_bwd_neg[ti] += wts @ g_mat_neg_w
                    sqw_bwd_rep += det_bwd[None, :, :]
                    sqw_bwd_neg_rep += det_bwd_neg[None, :, :]

                    for s_i, (ew1, rv1, w_amp1, r_scaled, _, _) in enumerate(stoch_samples[dq]):
                        if ew1.size == 0:
                            continue
                        de1 = ew1 - e_min
                        bd_rv1 = np.column_stack(
                            [_apply_bdag_pair(blks, rv1[:, j], sec_src.dim) for j in range(ew1.size)]
                        )
                        bdr_raw = _apply_bdag_pair(blks, r_scaled, sec_src.dim)
                        for ti, beta in enumerate(betas):
                            bdr = bdr_raw - (np.conj(b_mean_t[ti]) * r_scaled if sq == dq else 0.0)
                            bd_rv1_c = bd_rv1 - (np.conj(b_mean_t[ti]) * rv1 if sq == dq else 0.0)
                            ew2, rv2, ov2, nrm2 = _reorth_lanczos_basis_and_ritz(sec_src.apply_h_meV, bdr, m_kry)
                            if nrm2 <= 1.0e-14 or ew2.size == 0:
                                continue
                            de2 = ew2 - e_min
                            amp2 = ov2 * nrm2
                            o_kj = (rv2.conj().T @ bd_rv1_c).conj()
                            w_kj = np.real(amp2[:, None] * o_kj * w_amp1[None, :])
                            poles = de2[:, None] - de1[None, :]
                            bol_kj = np.exp(-beta * de1)[None, :] * w_kj
                            p_flat = poles.reshape(-1)
                            b_flat = bol_kj.reshape(-1)
                            g_mat_w = pref_gauss * np.exp(-0.5 * (((omegas_out[None, :] - p_flat[:, None]) / eta) ** 2))
                            g_mat_neg_w = pref_gauss * np.exp(-0.5 * (((-omegas_out[None, :] - p_flat[:, None]) / eta) ** 2))
                            sqw_bwd_rep[s_i, ti] += b_flat @ g_mat_w
                            sqw_bwd_neg_rep[s_i, ti] += b_flat @ g_mat_neg_w

                # Sectors q where P_q B P_q == 0 (absent from b_pair_blks) still carry P_q (-<B>_T) P_q:
                g0_zero = pref_gauss * np.exp(-0.5 * ((omegas_out / eta) ** 2))
                for q_zero in range(n_sec):
                    if (q_zero, q_zero) in b_pair_blks:
                        continue
                    ew_dz = det_evals[q_zero]
                    s_list_z = stoch_samples[q_zero]
                    for ti, beta in enumerate(betas):
                        mod_mean_sq = float((b_mean_t[ti].real ** 2) + (b_mean_t[ti].imag ** 2))
                        if mod_mean_sq <= 1.0e-30:
                            continue
                        z_det_z = float(np.sum(np.exp(-beta * (ew_dz - e_min)))) if ew_dz.size > 0 else 0.0
                        if not s_list_z:
                            w_z = mod_mean_sq * z_det_z
                            m0_fwd_rep[:, ti] += w_z
                            kubo_b_rep[:, ti] += w_z * beta
                            sqw_fwd_rep[:, ti] += w_z * g0_zero
                            sqw_bwd_rep[:, ti] += w_z * g0_zero
                            sqw_bwd_neg_rep[:, ti] += w_z * g0_zero
                        else:
                            for s_i, (ew_kz, _, w_ampz, _, _, _) in enumerate(s_list_z):
                                w_sqz = (w_ampz.real ** 2) + (w_ampz.imag ** 2)
                                z_sz = z_det_z + float(np.sum(np.exp(-beta * (ew_kz - e_min)) * w_sqz))
                                w_z = mod_mean_sq * z_sz
                                m0_fwd_rep[s_i, ti] += w_z
                                kubo_b_rep[s_i, ti] += w_z * beta
                                sqw_fwd_rep[s_i, ti] += w_z * g0_zero
                                sqw_bwd_rep[s_i, ti] += w_z * g0_zero
                                sqw_bwd_neg_rep[s_i, ti] += w_z * g0_zero

                sqw_fwd = np.maximum(0.0, np.mean(sqw_fwd_rep, axis=0) / z_mean[:, None])
                sqw_bwd = np.maximum(0.0, np.mean(sqw_bwd_rep, axis=0) / z_mean[:, None])
                sqw_bwd_neg = np.maximum(0.0, np.mean(sqw_bwd_neg_rep, axis=0) / z_mean[:, None])
                chi_spec_kubo = np.mean(kubo_b_rep, axis=0) / z_mean
                m0_expect = np.mean(m0_fwd_rep, axis=0) / z_mean

                chi_im_out = 0.5 * (sqw_fwd - sqw_bwd_neg)

                # Jackknife error bar on S_{B^dag B}(omega; T)
                sqw_jk = np.zeros((r_samp, n_t, n_w), dtype=np.float64)
                for s_i in range(r_samp):
                    z_loo = (np.sum(z_rep, axis=0) - z_rep[s_i]) / float(r_samp - 1)
                    sf_loo = (np.sum(sqw_fwd_rep, axis=0) - sqw_fwd_rep[s_i]) / float(r_samp - 1)
                    sqw_jk[s_i] = sf_loo / np.maximum(1.0e-300, z_loo[:, None])
                sqw_err = jk_pref * np.std(sqw_jk, axis=0, ddof=0)

                dw = np.gradient(omegas_out)
                num_m0 = np.sum(sqw_fwd * dw[None, :], axis=1) / (2.0 * math.pi)
                sum_rule_err = float(np.max(np.abs(num_m0 - m0_expect) / np.maximum(1.0e-12, np.abs(m0_expect))))

                # KMS audit in safe core |beta * w| <= 4 where Gaussian convolution bias is bounded
                kms_errs_t: List[float] = []
                for ti, beta in enumerate(betas):
                    core = (omegas_out >= 0.0) & (beta * omegas_out <= 3.0)
                    if np.any(core):
                        lhs = sqw_bwd_neg[ti, core]
                        rhs = np.exp(-beta * omegas_out[core]) * sqw_fwd[ti, core]
                        den = max(1.0e-12, float(np.max(sqw_fwd[ti])))
                        kms_errs_t.append(float(np.max(np.abs(lhs - rhs))) / den)
                kms_err = max(kms_errs_t) if kms_errs_t else 0.0

            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=max(1, n_sec),
                    total_units=max(1, n_sec),
                    state_label="done",
                    u_per_site_meV=u_per_site,
                    c_J_mol_K=c_mol,
                    s_J_mol_K=s_mol,
                    chi_iso_emu_mol=(chi_iso if compute_susceptibility else None),
                    backend="python",
                )

        return SectorThermalResult(
            method_used="sector_ftlm",
            is_exact=False,
            symmetry_kind=self.decomp.symmetry_kind,
            num_sites=n_sites,
            num_sectors=n_sec,
            total_hilbert_dim=self.decomp.total_hilbert_dim,
            dimension_sum_verified=self.decomp.dimension_sum_verified,
            commutator_leakage_norm=self.decomp.commutator_leakage_norm,
            temperatures_K=temps,
            sector_labels=tuple(s.label_str for s in self.decomp.sectors),
            sector_dims=self.decomp.sector_dims,
            sector_ground_energies_meV=sec_e0,
            sector_thermal_weights=sec_weights,
            log_partition_function=log_z_tot,
            global_ground_energy_meV=e_min,
            free_energy_per_site_meV=f_per_site,
            internal_energy_per_site_meV=u_per_site,
            specific_heat_J_per_mol_K=c_mol,
            entropy_J_per_mol_K=s_mol,
            chi_spin_tensor_emu_per_mol=chi_spin,
            chi_vv_tensor_emu_per_mol=vv_ten,
            chi_kubo_tensor_emu_per_mol=chi_tot,
            chi_iso_emu_per_mol=chi_iso,
            van_vleck_included=bool(include_van_vleck),
            internal_energy_err_meV=u_err,
            specific_heat_err_J_per_mol_K=c_err,
            chi_iso_err_emu_per_mol=chi_iso_err,
            krylov_truncation_rel_audit=krylov_audit,
            omegas_meV=omegas_out,
            sqw_forward=sqw_fwd,
            sqw_backward=sqw_bwd,
            chi_imag_spectrum=chi_im_out,
            sqw_jackknife_err=sqw_err,
            zeroth_moment_sum_rule_rel_error=sum_rule_err,
            kms_detailed_balance_rel_error=kms_err,
            chi_kubo_from_spectrum_ion_meV_inv=chi_spec_kubo,
            active_transition_blocks=n_active_blks,
            elapsed_s=time.perf_counter() - t0,
            g_tensor=np.asarray(self.decomp.g_tensor, dtype=np.float64).copy(),
            site_positions=(
                np.asarray(self.decomp.site_positions, dtype=np.float64).copy()
                if self.decomp.metadata.get("has_explicit_positions", True)
                else None
            ),
        )

    def solve_fermionic_greens(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        orbitals: Sequence[int] | None = None,
        spin: str = "up",
        n_matsubara: int = 64,
        omegas_meV: Sequence[float] | np.ndarray | None = None,
        eta_broadening_meV: float = 0.12,
        tau_rel_grid: Sequence[float] | np.ndarray | None = None,
        method: str = "auto",
        compute_thermodynamics: bool = True,
        exact_sector_dim_cutoff: int = 128,
        krylov_dim: int = 40,
        n_samples_per_sector: int = 12,
        n_deflate: int = 4,
        seed: int = 42,
    ) -> "SectorFermionGreensResult":
        """
        Evaluates finite-temperature fermionic single-particle Green's functions across conserved
        particle-number sectors `H = (+)_q H_q` using the exact fermionic anticommutation Lehmann weight
        `(exp(-beta E_{m,q}) + exp(-beta E_{n,q'})) / (z - (E_{n,q'} - E_{m,q}))`:
          - Matsubara Green's function `G_{ab}(i omega_n; T)` on `omega_n = (2n + 1) pi k_B T`,
          - Retarded Green's function `G_{ab}^R(omega + i eta; T)` and spectral density
            `A_{ab}(omega; T) = -(1 / (2 pi i)) [G^R(w + i eta) - G^R(w + i eta)^dag]`,
          - Imaginary-time Green's function `G_{ab}(tau; T) = -<c_a(tau) c_b^dag(0)>_T` on `0 <= tau <= beta`,
          - Thermal orbital occupancies `<n_{a, spin}>_T` and double occupancies `<n_{a,up} n_{a,dn}>_T`.

        Explicitly distinguishes exact full-sector Lehmann (`method="exact_sector_lehmann"`, `is_exact=True`)
        from finite-Krylov two-sector stochastic FTLM (`method="sector_ftlm"`, `is_exact=False` with
        Leave-One-Out Jackknife 1-sigma error bars and Krylov-dimension truncation audit).
        """
        t0 = time.perf_counter()
        if self.decomp.symmetry_kind not in ("fermion_n_up_n_dn", "fermion_u1_n", "kondo_nc_sz"):
            raise SectorConservationError(
                f"solve_fermionic_greens requires a fermionic SectorDecomposition, got {self.decomp.symmetry_kind!r}."
            )
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if temps.size == 0 or np.any(temps <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of positive temperatures [K].")

        n_orb_tot = int(self.decomp.metadata["n_orbitals"])
        orb_sel = (0,) if orbitals is None else tuple(int(o) for o in orbitals)
        for o in orb_sel:
            if not (0 <= o < n_orb_tot):
                raise ValueError(f"Orbital index {o} out of range [0, {n_orb_tot}).")
        n_sel = len(orb_sel)
        n_iw = max(4, int(n_matsubara))
        eta = max(1.0e-5, float(eta_broadening_meV))
        u_tau = (
            np.linspace(0.0, 1.0, 41, dtype=np.float64)
            if tau_rel_grid is None
            else np.asarray(tau_rel_grid, dtype=np.float64).reshape(-1)
        )
        if np.any((u_tau < -1.0e-12) | (u_tau > 1.0 + 1.0e-12)):
            raise ValueError("tau_rel_grid entries must lie in [0, 1] (tau / beta).")
        u_tau = np.clip(u_tau, 0.0, 1.0)

        max_sec_dim = max(self.decomp.sector_dims)
        m_req = str(method).strip().lower()
        if m_req == "auto":
            use_exact = max_sec_dim <= max(int(exact_sector_dim_cutoff), 256) and self.decomp.total_hilbert_dim <= 4096
        elif m_req in ("exact", "exact_lehmann", "exact_sector_lehmann"):
            use_exact = True
        elif m_req in ("ftlm", "sector_ftlm"):
            use_exact = False
        else:
            raise ValueError(f"Unknown method {method!r}; expected 'auto', 'exact_sector_lehmann', or 'sector_ftlm'.")

        c_ops = [InterSectorOperator.fermion_annihilation(self.decomp, o, spin=spin) for o in orb_sel]
        cdag_ops = [op.adjoint(name=f"({op.name})^dag") for op in c_ops]

        thermo_res = (
            self.solve(
                temps,
                method=("exact_sector_lehmann" if use_exact else "sector_ftlm"),
                compute_susceptibility=(self.decomp.symmetry_kind != "fermion_u1_n"),
                exact_sector_dim_cutoff=exact_sector_dim_cutoff,
                krylov_dim=krylov_dim,
                n_samples_per_sector=n_samples_per_sector,
                n_deflate=n_deflate,
                seed=seed,
            )
            if compute_thermodynamics
            else None
        )

        if use_exact:
            return self._solve_fermionic_greens_exact(
                temps=temps,
                orb_sel=orb_sel,
                spin=spin,
                c_ops=c_ops,
                cdag_ops=cdag_ops,
                n_iw=n_iw,
                omegas_meV=omegas_meV,
                eta=eta,
                u_tau=u_tau,
                thermo_res=thermo_res,
                t0=t0,
            )
        return self._solve_fermionic_greens_ftlm(
            temps=temps,
            orb_sel=orb_sel,
            spin=spin,
            c_ops=c_ops,
            cdag_ops=cdag_ops,
            n_iw=n_iw,
            omegas_meV=omegas_meV,
            eta=eta,
            u_tau=u_tau,
            thermo_res=thermo_res,
            exact_sector_dim_cutoff=exact_sector_dim_cutoff,
            krylov_dim=krylov_dim,
            n_samples_per_sector=n_samples_per_sector,
            n_deflate=n_deflate,
            seed=seed,
            t0=t0,
        )

    def _solve_fermionic_greens_exact(
        self,
        *,
        temps: np.ndarray,
        orb_sel: Tuple[int, ...],
        spin: str,
        c_ops: List[InterSectorOperator],
        cdag_ops: List[InterSectorOperator],
        n_iw: int,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta: float,
        u_tau: np.ndarray,
        thermo_res: SectorThermalResult | None,
        t0: float,
    ) -> "SectorFermionGreensResult":
        n_sec = self.decomp.num_sectors
        n_t = int(temps.size)
        n_sel = len(orb_sel)
        kbt = KB_MEV_PER_K * temps
        betas = 1.0 / kbt

        evals_by_sec: List[np.ndarray] = []
        evecs_by_sec: List[np.ndarray] = []
        e_min = float("inf")
        e_max = -float("inf")
        for sec in self.decomp.sectors:
            stm_check_stopped()
            ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
            ew_f = np.asarray(ew, dtype=np.float64)
            evals_by_sec.append(ew_f)
            evecs_by_sec.append(ev)
            e_min = min(e_min, float(ew_f[0]))
            e_max = max(e_max, float(ew_f[-1]))

        bw_est = max(2.0, e_max - e_min)
        w_grid = (
            np.linspace(-1.2 * bw_est - 6.0 * eta, +1.2 * bw_est + 6.0 * eta, 401, dtype=np.float64)
            if omegas_meV is None
            else np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        )
        n_w = int(w_grid.size)
        n_tau = int(u_tau.size)

        # Partition function log_z_tot with global E_min shift
        log_z_sec = np.zeros((n_t, n_sec), dtype=np.float64)
        for q_idx in range(n_sec):
            de_q = evals_by_sec[q_idx] - e_min
            for ti, beta in enumerate(betas):
                bw = -beta * de_q
                sh = float(np.max(bw))
                log_z_sec[ti, q_idx] = sh + math.log(float(np.sum(np.exp(bw - sh))))
        max_lz = np.max(log_z_sec, axis=1, keepdims=True)
        log_z_tot = max_lz[:, 0] + np.log(np.sum(np.exp(log_z_sec - max_lz), axis=1))

        #Matsubara frequencies: shape (n_T, n_iw)
        n_idx = np.arange(n_iw, dtype=np.float64)
        matsubara_w = (2.0 * n_idx[None, :] + 1.0) * math.pi * kbt[:, None]

        g_iw = np.zeros((n_t, n_iw, n_sel, n_sel), dtype=np.complex128)
        g_ret = np.zeros((n_t, n_w, n_sel, n_sel), dtype=np.complex128)
        g_tau = np.zeros((n_t, n_tau, n_sel, n_sel), dtype=np.complex128)
        pole_weight_sums = np.zeros((n_t, n_sel, n_sel), dtype=np.complex128)

        # Transform creation blocks cdag_ops[b]: H_q -> H_{q'} into sector eigenbases
        cdag_eig: List[Dict[Tuple[int, int], np.ndarray]] = [{} for _ in range(n_sel)]
        active_pairs = set()
        for b_i in range(n_sel):
            for blk in cdag_ops[b_i].blocks:
                key = (blk.src_index, blk.dst_index)
                m_eig = evecs_by_sec[blk.dst_index].conj().T @ blk.build_dense_block() @ evecs_by_sec[blk.src_index]
                cdag_eig[b_i][key] = (cdag_eig[b_i][key] + m_eig) if key in cdag_eig[b_i] else m_eig
                active_pairs.add(key)

        z_ret_grid = w_grid + 1j * eta  # (n_w,)

        for sq, dq in sorted(active_pairs):
            de_s = evals_by_sec[sq] - e_min  # (d_s,)
            de_d = evals_by_sec[dq] - e_min  # (d_d,)
            poles = (de_d[:, None] - de_s[None, :]).reshape(-1)  # E_{n,dq} - E_{m,sq}, shape (d_d * d_s,)

            for ti, beta in enumerate(betas):
                p_s = np.exp(-beta * de_s - log_z_tot[ti])  # (d_s,)
                p_d = np.exp(-beta * de_d - log_z_tot[ti])  # (d_d,)
                therm_sum = (p_d[:, None] + p_s[None, :]).reshape(-1)  # e^{-beta E_m}/Z + e^{-beta E_n}/Z
                nz_mask = therm_sum > 1.0e-18
                if not np.any(nz_mask):
                    continue
                poles_nz = poles[nz_mask]
                th_nz = therm_sum[nz_mask]

                # Precompute Matsubara, Retarded, and Tau kernels for active poles
                iw_vec = 1j * matsubara_w[ti]  # (n_iw,)
                kern_iw = 1.0 / (iw_vec[:, None] - poles_nz[None, :])  # (n_iw, n_poles)
                kern_ret = 1.0 / (z_ret_grid[:, None] - poles_nz[None, :])  # (n_w, n_poles)

                # Imaginary-time kernel: -exp(-((beta - tau) de_s + tau de_d) - log_z_tot)
                # Using u = tau / beta in [0, 1]: -exp(-beta * ((1 - u) de_s + u de_d) - log_z_tot)
                de_s_flat = np.broadcast_to(de_s[None, :], (de_d.size, de_s.size)).reshape(-1)[nz_mask]
                de_d_flat = np.broadcast_to(de_d[:, None], (de_d.size, de_s.size)).reshape(-1)[nz_mask]
                tau_exp_arg = -beta * ((1.0 - u_tau[:, None]) * de_s_flat[None, :] + u_tau[:, None] * de_d_flat[None, :]) - log_z_tot[ti]
                kern_tau = -np.exp(np.maximum(-700.0, tau_exp_arg))  # (n_tau, n_poles)

                for a_i in range(n_sel):
                    ma = cdag_eig[a_i].get((sq, dq))
                    if ma is None:
                        continue
                    # <m, sq | c_a | n, dq> = conj(<n, dq | c_a^dag | m, sq>) = conj(ma[n, m])
                    ma_conj_flat = np.conj(ma).reshape(-1)[nz_mask]
                    for b_i in range(n_sel):
                        mb = cdag_eig[b_i].get((sq, dq))
                        if mb is None:
                            continue
                        mb_flat = mb.reshape(-1)[nz_mask]
                        mat_elem = ma_conj_flat * mb_flat
                        weights = th_nz * mat_elem  # (n_poles,)
                        pole_weight_sums[ti, a_i, b_i] += np.sum(weights)
                        g_iw[ti, :, a_i, b_i] += kern_iw @ weights
                        g_ret[ti, :, a_i, b_i] += kern_ret @ weights
                        g_tau[ti, :, a_i, b_i] += kern_tau @ mat_elem

        # Spectral density matrix A(w) = -(1 / (2 pi i)) [G^R(w) - G^R(w)^dag]
        spec_mat = (-1.0 / (2.0 * math.pi * 1j)) * (g_ret - np.swapaxes(np.conj(g_ret), -1, -2))
        spec_diag = np.real(np.diagonal(spec_mat, axis1=-2, axis2=-1))  # (n_T, n_w, n_sel)

        # Thermal occupancies <n_{orb, spin}>_T and double occupancies <n_{orb, up} n_{orb, dn}>_T
        occ = np.zeros((n_t, n_sel), dtype=np.float64)
        double_occ = np.zeros((n_t, n_sel), dtype=np.float64)
        p_qubits = int(self.decomp.metadata["num_qubits"])
        has_both_spins = self.decomp.symmetry_kind in ("fermion_n_up_n_dn", "kondo_nc_sz")
        for idx_o, orb in enumerate(orb_sel):
            q_mode, _ = InterSectorOperator._resolve_fermion_mode_qubit_and_delta(self.decomp, orb, spin, False)
            bit_m = np.int64(1 << (p_qubits - 1 - q_mode))
            if has_both_spins:
                qu = int(self.decomp.metadata["up_qubits"][orb])
                qd = int(self.decomp.metadata["down_qubits"][orb])
                bu = np.int64(1 << (p_qubits - 1 - qu))
                bd = np.int64(1 << (p_qubits - 1 - qd))
            for q_idx, sec in enumerate(self.decomp.sectors):
                st = sec.basis_states
                assert st is not None
                ev = evecs_by_sec[q_idx]
                prob_basis = (ev.real ** 2) + (ev.imag ** 2)  # (dim, dim_eig)
                n_vec = ((st & bit_m) != 0).astype(np.float64)
                n_eig = n_vec @ prob_basis
                if has_both_spins:
                    d_vec = (((st & bu) != 0) & ((st & bd) != 0)).astype(np.float64)
                    d_eig = d_vec @ prob_basis
                de_q = evals_by_sec[q_idx] - e_min
                for ti, beta in enumerate(betas):
                    p_abs = np.exp(-beta * de_q - log_z_tot[ti])
                    occ[ti, idx_o] += float(np.sum(p_abs * n_eig))
                    if has_both_spins:
                        double_occ[ti, idx_o] += float(np.sum(p_abs * d_eig))

        eye_sel = np.eye(n_sel, dtype=np.complex128)
        pole_sr_err = float(np.max(np.abs(pole_weight_sums - eye_sel[None, :, :])))
        if w_grid.size >= 2:
            dw = np.gradient(w_grid)
            quad_sr = np.sum(spec_diag * dw[None, :, None], axis=1)
            quad_sr_err = float(np.max(np.abs(quad_sr - 1.0)))
        else:
            quad_sr_err = 0.0

        # KMS imaginary-time boundary check: -G(0^+) - G(beta^-) == I, and -G_{aa}(beta^-) == <n_a>_T
        kms_tau_err = 0.0
        if u_tau.size >= 2 and abs(float(u_tau[0])) <= 1.0e-12 and abs(float(u_tau[-1]) - 1.0) <= 1.0e-12:
            anticomm_tau = -(g_tau[:, 0, :, :] + g_tau[:, -1, :, :])
            occ_tau = -np.real(np.diagonal(g_tau[:, -1, :, :], axis1=-2, axis2=-1))
            kms_tau_err = max(
                float(np.max(np.abs(anticomm_tau - eye_sel[None, :, :]))),
                float(np.max(np.abs(occ_tau - occ))),
            )

        # High-frequency Matsubara tail check: |i * omega_{N-1} * G(i omega_{N-1}) - I|
        iw_top = 1j * matsubara_w[:, -1]
        tail_err = float(np.max(np.abs(iw_top[:, None, None] * g_iw[:, -1, :, :] - eye_sel[None, :, :])))

        return SectorFermionGreensResult(
            method_used="exact_sector_lehmann",
            is_exact=True,
            symmetry_kind=self.decomp.symmetry_kind,
            orbitals=orb_sel,
            spin=str(spin),
            temperatures_K=temps,
            matsubara_omegas_meV=matsubara_w,
            greens_matsubara=g_iw,
            omegas_meV=w_grid,
            eta_broadening_meV=eta,
            greens_retarded=g_ret,
            spectral_matrix=spec_mat,
            spectral_density_diag=spec_diag,
            tau_rel_grid=u_tau,
            greens_tau=g_tau,
            occupancies=occ,
            double_occupancies=double_occ,
            pole_sum_rule_max_abs_error=pole_sr_err,
            quadrature_sum_rule_max_abs_error=quad_sr_err,
            kms_tau_boundary_max_abs_error=kms_tau_err,
            matsubara_high_freq_tail_error=tail_err,
            greens_matsubara_err=np.zeros_like(np.real(g_iw)),
            spectral_diag_err=np.zeros_like(spec_diag),
            krylov_truncation_rel_audit=0.0,
            active_transition_blocks=len(active_pairs),
            thermodynamics=thermo_res,
            elapsed_s=time.perf_counter() - t0,
        )

    def _solve_fermionic_greens_ftlm(
        self,
        *,
        temps: np.ndarray,
        orb_sel: Tuple[int, ...],
        spin: str,
        c_ops: List[InterSectorOperator],
        cdag_ops: List[InterSectorOperator],
        n_iw: int,
        omegas_meV: Sequence[float] | np.ndarray | None,
        eta: float,
        u_tau: np.ndarray,
        thermo_res: SectorThermalResult | None,
        exact_sector_dim_cutoff: int,
        krylov_dim: int,
        n_samples_per_sector: int,
        n_deflate: int,
        seed: int,
        t0: float,
    ) -> "SectorFermionGreensResult":
        """
        Two-sector Finite-Temperature Lanczos fermionic Green's function estimator (`is_exact=False`),
        evaluating both particle-addition (`c_b^dag |v_q>`) and hole-removal (`c_a |v_q>`) Krylov spaces
        with Leave-One-Out Jackknife 1-sigma uncertainties and Krylov convergence auditing.
        """
        rng = np.random.default_rng(int(seed) + 137)
        n_sec = self.decomp.num_sectors
        n_t = int(temps.size)
        n_sel = len(orb_sel)
        kbt = KB_MEV_PER_K * temps
        betas = 1.0 / kbt
        r_samp = max(2, int(n_samples_per_sector))
        m_kry = max(6, int(krylov_dim))
        m_sub = max(4, int(round(0.75 * m_kry)))

        n_idx = np.arange(n_iw, dtype=np.float64)
        matsubara_w = (2.0 * n_idx[None, :] + 1.0) * math.pi * kbt[:, None]

        # Build primary sector deflated states and stochastic Ritz vectors
        det_evals: List[np.ndarray] = []
        det_vecs: List[np.ndarray] = []
        stoch_samples: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
        e_min = float("inf")
        e_max = -float("inf")
        for sec in self.decomp.sectors:
            stm_check_stopped()
            if sec.dim <= int(exact_sector_dim_cutoff):
                ew, ev = np.linalg.eigh(sec.build_dense_h_meV())
                ew_f = np.asarray(ew, dtype=np.float64)
                det_evals.append(ew_f)
                det_vecs.append(ev)
                stoch_samples.append([])
                e_min = min(e_min, float(ew_f[0]))
                e_max = max(e_max, float(ew_f[-1]))
            else:
                ew_d, ev_d = _deflate_lowest_sector_eigenpairs(sec, n_deflate, m_kry, rng)
                det_evals.append(ew_d)
                det_vecs.append(ev_d)
                k_def = int(ew_d.size)
                rem_dim = sec.dim - k_def
                s_list = []
                if k_def > 0:
                    e_min = min(e_min, float(ew_d[0]))
                    e_max = max(e_max, float(ew_d[-1]))
                for _ in range(r_samp):
                    stm_check_stopped()
                    rv_raw = rng.standard_normal(sec.dim) + 1j * rng.standard_normal(sec.dim)
                    if k_def > 0:
                        rv_raw -= ev_d @ (ev_d.conj().T @ rv_raw)
                    nrm_rv = float(np.linalg.norm(rv_raw))
                    if nrm_rv <= 1.0e-14 or rem_dim <= 0:
                        continue
                    r_sc = rv_raw * (math.sqrt(float(rem_dim)) / nrm_rv)
                    ew_k, rvecs_k, ov_k, _ = _reorth_lanczos_basis_and_ritz(
                        sec.apply_h_meV, r_sc, m_kry, ortho_projector_cols=ev_d
                    )
                    w_amp = ov_k * math.sqrt(float(rem_dim))
                    s_list.append((ew_k, rvecs_k, w_amp, r_sc))
                    if ew_k.size > 0:
                        e_min = min(e_min, float(ew_k[0]))
                        e_max = max(e_max, float(ew_k[-1]))
                stoch_samples.append(s_list)

        bw_est = max(2.0, e_max - e_min)
        w_grid = (
            np.linspace(-1.2 * bw_est - 6.0 * eta, +1.2 * bw_est + 6.0 * eta, 401, dtype=np.float64)
            if omegas_meV is None
            else np.asarray(omegas_meV, dtype=np.float64).reshape(-1)
        )
        n_w = int(w_grid.size)
        n_tau = int(u_tau.size)
        z_ret_grid = w_grid + 1j * eta

        z_rep = np.zeros((r_samp, n_t), dtype=np.float64)
        giw_rep = np.zeros((r_samp, n_t, n_iw, n_sel, n_sel), dtype=np.complex128)
        gret_rep = np.zeros((r_samp, n_t, n_w, n_sel, n_sel), dtype=np.complex128)
        gtau_rep = np.zeros((r_samp, n_t, n_tau, n_sel, n_sel), dtype=np.complex128)
        pole_w_rep = np.zeros((r_samp, n_t, n_sel, n_sel), dtype=np.complex128)
        giw_sub_acc = np.zeros((n_t, n_iw, n_sel, n_sel), dtype=np.complex128)
        occ_rep = np.zeros((r_samp, n_t, n_sel), dtype=np.float64)
        docc_rep = np.zeros((r_samp, n_t, n_sel), dtype=np.float64)

        p_qubits = int(self.decomp.metadata["num_qubits"])
        has_both_spins = self.decomp.symmetry_kind in ("fermion_n_up_n_dn", "kondo_nc_sz")
        mode_bits = [
            np.int64(1 << (p_qubits - 1 - InterSectorOperator._resolve_fermion_mode_qubit_and_delta(self.decomp, o, spin, False)[0]))
            for o in orb_sel
        ]

        active_pairs = set()
        for b_i in range(n_sel):
            for blk in cdag_ops[b_i].blocks:
                active_pairs.add((blk.src_index, blk.dst_index))

        def _accum_state_pair(
            e_init: float,
            psi_ket: np.ndarray,
            bra_vec: np.ndarray,
            q_idx: int,
            rep_indices: Sequence[int],
            rep_scale: float,
            audit_sub: bool = False,
        ) -> None:
            # Particle-addition: cdag_ops[b]: H_q -> H_{q_plus}; <bra_vec | c_a | nu><nu | c_b^dag | psi_ket> / (z - (E_nu - e_init))
            # Hole-removal:     c_ops[a]:    H_q -> H_{q_minus}; <bra_vec | c_b^dag | mu><mu | c_a | psi_ket> / (z - (e_init - E_mu))
            bw_factors = np.exp(-betas * (e_init - e_min)) * float(rep_scale)  # (n_T,)
            if float(np.max(bw_factors)) <= 1.0e-20:
                return

            # 1) Particle addition from sector q_idx
            for b_i in range(n_sel):
                for blk_b in cdag_ops[b_i].blocks_from_sector(q_idx):
                    dq = blk_b.dst_index
                    sec_d = self.decomp.sectors[dq]
                    phi_ket = blk_b.apply_vec(psi_ket)
                    if float(np.linalg.norm(phi_ket)) <= 1.0e-15:
                        continue
                    ew2, rv2, _, _ = _reorth_lanczos_basis_and_ritz(sec_d.apply_h_meV, phi_ket, m_kry)
                    if ew2.size == 0:
                        continue
                    ov_ket = rv2.conj().T @ phi_ket  # <nu | c_b^dag | psi_ket>
                    poles = ew2 - e_init  # E_nu - E_m
                    for a_i in range(n_sel):
                        blk_a_dag = cdag_ops[a_i].block_between(q_idx, dq)
                        if blk_a_dag is None:
                            continue
                        phi_bra = blk_a_dag.apply_vec(bra_vec)  # c_a^dag |bra_vec>
                        ov_bra = phi_bra.conj() @ rv2  # <bra_vec | c_a | nu>
                        mel = ov_bra * ov_ket
                        for ti, beta in enumerate(betas):
                            wt = bw_factors[ti] * mel
                            iw_v = 1j * matsubara_w[ti]
                            val_iw = (1.0 / (iw_v[:, None] - poles[None, :])) @ wt
                            val_ret = (1.0 / (z_ret_grid[:, None] - poles[None, :])) @ wt
                            tau_arg = -beta * ((1.0 - u_tau[:, None]) * (e_init - e_min) + u_tau[:, None] * (ew2[None, :] - e_min))
                            val_tau = (-np.exp(np.maximum(-700.0, tau_arg)) * float(rep_scale)) @ mel
                            pw = np.sum(wt)
                            for r_i in rep_indices:
                                giw_rep[r_i, ti, :, a_i, b_i] += val_iw
                                gret_rep[r_i, ti, :, a_i, b_i] += val_ret
                                gtau_rep[r_i, ti, :, a_i, b_i] += val_tau
                                pole_w_rep[r_i, ti, a_i, b_i] += pw
                    if audit_sub and b_i == 0:
                        ew2_s, rv2_s, _, _ = _reorth_lanczos_basis_and_ritz(sec_d.apply_h_meV, phi_ket, m_sub)
                        if ew2_s.size > 0:
                            ov_k_s = rv2_s.conj().T @ phi_ket
                            ov_b_s = (blk_b.apply_vec(bra_vec)).conj() @ rv2_s
                            mel_s = ov_b_s * ov_k_s
                            poles_s = ew2_s - e_init
                            for ti in range(n_t):
                                giw_sub_acc[ti, :, 0, 0] += (1.0 / (1j * matsubara_w[ti][:, None] - poles_s[None, :])) @ (
                                    bw_factors[ti] * mel_s * float(len(rep_indices)) / float(r_samp)
                                )

            # 2) Hole removal from sector q_idx (here q_idx plays the role of q', and c_a maps q_idx -> q_minus!)
            for a_i in range(n_sel):
                for blk_a in c_ops[a_i].blocks_from_sector(q_idx):
                    mq = blk_a.dst_index
                    sec_m = self.decomp.sectors[mq]
                    chi_ket = blk_a.apply_vec(psi_ket)  # c_a |psi_ket> in H_{q_minus}
                    if float(np.linalg.norm(chi_ket)) <= 1.0e-15:
                        continue
                    ew2, rv2, _, _ = _reorth_lanczos_basis_and_ritz(sec_m.apply_h_meV, chi_ket, m_kry)
                    if ew2.size == 0:
                        continue
                    ov_ket = rv2.conj().T @ chi_ket  # <mu | c_a | psi_ket>
                    poles = e_init - ew2  # E_{n, q'} - E_{mu, q_minus}
                    for b_i in range(n_sel):
                        blk_b = c_ops[b_i].block_between(q_idx, mq)
                        if blk_b is None:
                            continue
                        chi_bra = blk_b.apply_vec(bra_vec)  # c_b |bra_vec>
                        ov_bra = chi_bra.conj() @ rv2  # <bra_vec | c_b^dag | mu>
                        mel = ov_bra * ov_ket
                        for ti, beta in enumerate(betas):
                            wt = bw_factors[ti] * mel
                            iw_v = 1j * matsubara_w[ti]
                            val_iw = (1.0 / (iw_v[:, None] - poles[None, :])) @ wt
                            val_ret = (1.0 / (z_ret_grid[:, None] - poles[None, :])) @ wt
                            tau_arg = -beta * ((1.0 - u_tau[:, None]) * (ew2[None, :] - e_min) + u_tau[:, None] * (e_init - e_min))
                            val_tau = (-np.exp(np.maximum(-700.0, tau_arg)) * float(rep_scale)) @ mel
                            pw = np.sum(wt)
                            for r_i in rep_indices:
                                giw_rep[r_i, ti, :, a_i, b_i] += val_iw
                                gret_rep[r_i, ti, :, a_i, b_i] += val_ret
                                gtau_rep[r_i, ti, :, a_i, b_i] += val_tau
                                pole_w_rep[r_i, ti, a_i, b_i] += pw
                    if audit_sub and a_i == 0:
                        ew2_s, rv2_s, _, _ = _reorth_lanczos_basis_and_ritz(sec_m.apply_h_meV, chi_ket, m_sub)
                        if ew2_s.size > 0:
                            ov_k_s = rv2_s.conj().T @ chi_ket
                            ov_b_s = (blk_a.apply_vec(bra_vec)).conj() @ rv2_s
                            mel_s = ov_b_s * ov_k_s
                            poles_s = e_init - ew2_s
                            for ti in range(n_t):
                                giw_sub_acc[ti, :, 0, 0] += (1.0 / (1j * matsubara_w[ti][:, None] - poles_s[None, :])) @ (
                                    bw_factors[ti] * mel_s * float(len(rep_indices)) / float(r_samp)
                                )

        all_reps = tuple(range(r_samp))
        for q_idx, sec in enumerate(self.decomp.sectors):
            stm_check_stopped()
            st = sec.basis_states
            assert st is not None
            ew_d = det_evals[q_idx]
            ev_d = det_vecs[q_idx]
            for j in range(ew_d.size):
                vj = ev_d[:, j]
                bw_j = np.exp(-betas * (float(ew_d[j]) - e_min))
                z_rep += bw_j[None, :]
                pj = (vj.real ** 2) + (vj.imag ** 2)
                for idx_o, orb in enumerate(orb_sel):
                    n_val = float(np.sum(pj[((st & mode_bits[idx_o]) != 0)]))
                    occ_rep[:, :, idx_o] += (bw_j * n_val)[None, :]
                    if has_both_spins:
                        qu = int(self.decomp.metadata["up_qubits"][orb])
                        qd = int(self.decomp.metadata["down_qubits"][orb])
                        bu = np.int64(1 << (p_qubits - 1 - qu))
                        bd = np.int64(1 << (p_qubits - 1 - qd))
                        d_val = float(np.sum(pj[(((st & bu) != 0) & ((st & bd) != 0))]))
                        docc_rep[:, :, idx_o] += (bw_j * d_val)[None, :]
                _accum_state_pair(float(ew_d[j]), vj, vj, q_idx, all_reps, 1.0, audit_sub=True)

            s_list = stoch_samples[q_idx]
            n_s_act = max(1, len(s_list))
            # Notice each stochastic sample estimates the full complement trace (already scaled by rem_dim);
            # inside replicate s_i we store that single replicate's estimate, so averaging across replicates gives 1/R!
            _ = n_s_act
            for s_i, (ew_k, rvecs_k, w_amp, r_sc) in enumerate(s_list):
                for j in range(ew_k.size):
                    psi_j = rvecs_k[:, j]
                    amp_j = complex(w_amp[j])  # <r_sc | psi_j>
                    w_sq = float((amp_j.real ** 2) + (amp_j.imag ** 2))
                    bw_j = np.exp(-betas * (float(ew_k[j]) - e_min))
                    z_rep[s_i] += bw_j * w_sq
                    # Symmetric trace estimator Re(<r_sc | psi_j><psi_j | n | r_sc>)
                    for idx_o, orb in enumerate(orb_sel):
                        mask_n = (st & mode_bits[idx_o]) != 0
                        n_est = float(np.real(np.conj(amp_j) * np.vdot(psi_j[mask_n], r_sc[mask_n])))
                        occ_rep[s_i, :, idx_o] += bw_j * n_est
                        if has_both_spins:
                            qu = int(self.decomp.metadata["up_qubits"][orb])
                            qd = int(self.decomp.metadata["down_qubits"][orb])
                            bu = np.int64(1 << (p_qubits - 1 - qu))
                            bd = np.int64(1 << (p_qubits - 1 - qd))
                            mask_d = ((st & bu) != 0) & ((st & bd) != 0)
                            d_est = float(np.real(np.conj(amp_j) * np.vdot(psi_j[mask_d], r_sc[mask_d])))
                            docc_rep[s_i, :, idx_o] += bw_j * d_est
                    # In <r_sc | O | psi_j> <psi_j | r_sc>: pass ket = amp_j * psi_j (Wait: <nu|c^dag|ket> scales linearly with ket, so ket = np.conj(amp_j) * psi_j since <psi_j | r_sc> = conj(<r_sc | psi_j>) = conj(amp_j)!)
                    _accum_state_pair(float(ew_k[j]), np.conj(amp_j) * psi_j, r_sc, q_idx, (s_i,), 1.0, audit_sub=True)

        z_mean = np.maximum(1.0e-300, np.mean(z_rep, axis=0))
        g_iw = np.mean(giw_rep, axis=0) / z_mean[:, None, None, None]
        g_ret = np.mean(gret_rep, axis=0) / z_mean[:, None, None, None]
        g_tau = np.mean(gtau_rep, axis=0) / z_mean[:, None, None, None]
        pole_w = np.mean(pole_w_rep, axis=0) / z_mean[:, None, None]
        occ = np.clip(np.mean(occ_rep, axis=0) / z_mean[:, None], 0.0, 1.0)
        double_occ = np.clip(np.mean(docc_rep, axis=0) / z_mean[:, None], 0.0, 1.0)

        spec_mat = (-1.0 / (2.0 * math.pi * 1j)) * (g_ret - np.swapaxes(np.conj(g_ret), -1, -2))
        spec_diag = np.real(np.diagonal(spec_mat, axis1=-2, axis2=-1))

        # Leave-One-Out Jackknife 1-sigma uncertainties
        jk_pref = math.sqrt(float(r_samp - 1))
        giw_jk = np.zeros((r_samp, n_t, n_iw, n_sel, n_sel), dtype=np.float64)
        sp_jk = np.zeros((r_samp, n_t, n_w, n_sel), dtype=np.float64)
        for s_i in range(r_samp):
            z_loo = np.maximum(1.0e-300, (np.sum(z_rep, axis=0) - z_rep[s_i]) / float(r_samp - 1))
            giw_loo = ((np.sum(giw_rep, axis=0) - giw_rep[s_i]) / float(r_samp - 1)) / z_loo[:, None, None, None]
            gr_loo = ((np.sum(gret_rep, axis=0) - gret_rep[s_i]) / float(r_samp - 1)) / z_loo[:, None, None, None]
            sm_loo = (-1.0 / (2.0 * math.pi * 1j)) * (gr_loo - np.swapaxes(np.conj(gr_loo), -1, -2))
            giw_jk[s_i] = np.abs(giw_loo - g_iw)
            sp_jk[s_i] = np.real(np.diagonal(sm_loo, axis1=-2, axis2=-1))
        giw_err = jk_pref * np.sqrt(np.mean(giw_jk ** 2, axis=0))
        sp_err = jk_pref * np.std(sp_jk, axis=0, ddof=0)

        giw_00_sub = giw_sub_acc[:, :, 0, 0] / z_mean[:, None]
        krylov_audit = float(
            np.max(np.abs(g_iw[:, :, 0, 0] - giw_00_sub)) / max(1.0e-12, float(np.max(np.abs(g_iw[:, :, 0, 0]))))
        )

        eye_sel = np.eye(n_sel, dtype=np.complex128)
        pole_sr_err = float(np.max(np.abs(pole_w - eye_sel[None, :, :])))
        if w_grid.size >= 2:
            dw = np.gradient(w_grid)
            quad_sr_err = float(np.max(np.abs(np.sum(spec_diag * dw[None, :, None], axis=1) - 1.0)))
        else:
            quad_sr_err = 0.0
        kms_tau_err = 0.0
        if u_tau.size >= 2 and abs(float(u_tau[0])) <= 1.0e-12 and abs(float(u_tau[-1]) - 1.0) <= 1.0e-12:
            kms_tau_err = float(np.max(np.abs(-(g_tau[:, 0, :, :] + g_tau[:, -1, :, :]) - eye_sel[None, :, :])))
        iw_top = 1j * matsubara_w[:, -1]
        tail_err = float(np.max(np.abs(iw_top[:, None, None] * g_iw[:, -1, :, :] - eye_sel[None, :, :])))

        return SectorFermionGreensResult(
            method_used="sector_ftlm",
            is_exact=False,
            symmetry_kind=self.decomp.symmetry_kind,
            orbitals=orb_sel,
            spin=str(spin),
            temperatures_K=temps,
            matsubara_omegas_meV=matsubara_w,
            greens_matsubara=g_iw,
            omegas_meV=w_grid,
            eta_broadening_meV=eta,
            greens_retarded=g_ret,
            spectral_matrix=spec_mat,
            spectral_density_diag=spec_diag,
            tau_rel_grid=u_tau,
            greens_tau=g_tau,
            occupancies=occ,
            double_occupancies=double_occ,
            pole_sum_rule_max_abs_error=pole_sr_err,
            quadrature_sum_rule_max_abs_error=quad_sr_err,
            kms_tau_boundary_max_abs_error=kms_tau_err,
            matsubara_high_freq_tail_error=tail_err,
            greens_matsubara_err=giw_err,
            spectral_diag_err=sp_err,
            krylov_truncation_rel_audit=krylov_audit,
            active_transition_blocks=len(active_pairs),
            thermodynamics=thermo_res,
            elapsed_s=time.perf_counter() - t0,
        )


@dataclass
class SectorFermionGreensResult:
    """
    Finite-temperature conserved-sector single-particle fermionic Green's function result across
    Matsubara (`i omega_n`), real-frequency (`omega + i eta`), and imaginary-time (`tau in [0, beta]`)
    representations.
    """

    method_used: str  # "exact_sector_lehmann" or "sector_ftlm"
    is_exact: bool
    symmetry_kind: str
    orbitals: Tuple[int, ...]
    spin: str
    temperatures_K: np.ndarray  # (n_T,)
    matsubara_omegas_meV: np.ndarray  # (n_T, n_iw)
    greens_matsubara: np.ndarray  # (n_T, n_iw, n_orb, n_orb) complex128
    omegas_meV: np.ndarray  # (n_w,)
    eta_broadening_meV: float
    greens_retarded: np.ndarray  # (n_T, n_w, n_orb, n_orb) complex128
    spectral_matrix: np.ndarray  # (n_T, n_w, n_orb, n_orb) complex128
    spectral_density_diag: np.ndarray  # (n_T, n_w, n_orb) float64
    tau_rel_grid: np.ndarray  # (n_tau,) u = tau / beta in [0, 1]
    greens_tau: np.ndarray  # (n_T, n_tau, n_orb, n_orb) complex128
    occupancies: np.ndarray  # (n_T, n_orb)
    double_occupancies: np.ndarray  # (n_T, n_orb)
    pole_sum_rule_max_abs_error: float
    quadrature_sum_rule_max_abs_error: float
    kms_tau_boundary_max_abs_error: float
    matsubara_high_freq_tail_error: float
    greens_matsubara_err: np.ndarray  # (n_T, n_iw, n_orb, n_orb) float64 (0 for exact)
    spectral_diag_err: np.ndarray  # (n_T, n_w, n_orb) float64 (0 for exact)
    krylov_truncation_rel_audit: float
    active_transition_blocks: int
    thermodynamics: SectorThermalResult | None
    elapsed_s: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "is_exact": self.is_exact,
            "symmetry_kind": self.symmetry_kind,
            "orbitals": list(self.orbitals),
            "spin": self.spin,
            "temperatures_K": self.temperatures_K.tolist(),
            "n_matsubara": int(self.matsubara_omegas_meV.shape[1]),
            "eta_broadening_meV": self.eta_broadening_meV,
            "occupancies": self.occupancies.tolist(),
            "double_occupancies": self.double_occupancies.tolist(),
            "pole_sum_rule_max_abs_error": self.pole_sum_rule_max_abs_error,
            "quadrature_sum_rule_max_abs_error": self.quadrature_sum_rule_max_abs_error,
            "kms_tau_boundary_max_abs_error": self.kms_tau_boundary_max_abs_error,
            "matsubara_high_freq_tail_error": self.matsubara_high_freq_tail_error,
            "krylov_truncation_rel_audit": self.krylov_truncation_rel_audit,
            "active_transition_blocks": self.active_transition_blocks,
            "real_axis_eta_caveat": (
                "On finite discrete baths/clusters, real-frequency spectral peaks A(omega; T) depend on "
                "Lorentzian broadening eta_broadening_meV; Matsubara G(i*omega_n; T) is broadening-free."
            ),
            "elapsed_s": round(self.elapsed_s, 4),
        }


# ============================================================================
# 4. Reference Cross-Check Adapter: Kitaev Z_2 Flux Sectors vs Free Majorana
# ============================================================================


def compare_kitaev_flux_sectors_with_majorana_reference(
    l1: int = 2,
    l2: int = 2,
    *,
    Kx: float = 1.0,
    Ky: float = 1.0,
    Kz: float = 1.0,
    bond_type: str = "z",
    temperatures_T: Sequence[float] = (0.25, 0.8, 2.5),
    times: Sequence[float] | np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Cross-validates spin-space `SectorDecomposition.from_kitaev_flux` + `InterSectorOperator`
    against `KitaevHoneycombModel`'s exact free-Majorana Bogoliubov 2-vison flux-quench determinant
    and exact co-tree sector partition-function sum (`thermodynamics_exact_sectors`).

    Note on Hamiltonian sign convention:
      - `KitaevHoneycombModel(l1, l2, jx, jy, jz)` defines `H_maj = -sum_{<ab>_g} J_g sigma_a^g sigma_b^g`.
      - `SpinModelSpec(family="kitaev_honeycomb", Kx, Ky, Kz)` uses `S = sigma/2` (`H_spec = +sum K_g S_a^g S_b^g = (K_g/4) sigma_a^g sigma_b^g`),
        so setting `SpinModelSpec(..., Kx=-4*Kx, Ky=-4*Ky, Kz=-4*Kz)` with `energy_unit="meV"` makes
        `H_spec == H_maj` identically!
    """
    t_grid = np.linspace(0.0, 6.0, 49) if times is None else np.asarray(times, dtype=np.float64)
    temps_dimless = np.asarray(temperatures_T, dtype=np.float64).reshape(-1)
    temps_K = temps_dimless / KB_MEV_PER_K  # k_B T [meV] == temps_dimless!

    maj = KitaevHoneycombModel(int(l1), int(l2), jx=float(Kx), jy=float(Ky), jz=float(Kz), kappa=0.0)
    sp = SpinModelSpec(
        family="kitaev_honeycomb",
        l1=int(l1),
        l2=int(l2),
        boundary="torus",
        Kx=-4.0 * float(Kx),
        Ky=-4.0 * float(Ky),
        Kz=-4.0 * float(Kz),
        metadata={"energy_unit": "meV"},
    )
    decomp = SectorDecomposition.from_kitaev_flux(sp, energy_unit="meV")
    solver = SectorResolvedThermalSolver(decomp)

    a0, b0, _ = maj.bonds_by_type[bond_type][0]
    op_sa = InterSectorOperator.kitaev_site_pauli(decomp, a0, bond_type)
    op_sb = InterSectorOperator.kitaev_site_pauli(decomp, b0, bond_type)

    # 1) Finite-T thermodynamics parity: SectorResolvedThermalSolver vs Majorana `thermodynamics_exact_sectors(parity_projection=True)`
    res_sec = solver.solve(temps_K, method="exact_sector_lehmann", probe_operator_b=op_sa, compute_susceptibility=False)
    th_maj = maj.thermodynamics_exact_sectors(temps_dimless, parity_projection=True)

    thermo_energy_err = float(np.max(np.abs(res_sec.internal_energy_per_site_meV - th_maj["energy_per_spin"])))
    thermo_cv_err = float(
        np.max(np.abs((res_sec.specific_heat_J_per_mol_K / R_GAS_J_PER_MOL_K) - th_maj["specific_heat_per_spin"]))
    )
    thermo_entropy_err = float(
        np.max(np.abs((res_sec.entropy_J_per_mol_K / R_GAS_J_PER_MOL_K) - th_maj["entropy_per_spin"]))
    )

    # 2) T = 0 real-time inter-sector transition `<Psi_0(W=+1) | e^{i H_{q_0} t} sigma_a e^{-i H_{q_1} t} sigma_b | Psi_0(W=+1)>`
    # `KitaevHoneycombModel.dynamical_spin_correlations` starts in the vortex-free `W_p = +1` sector (`label == (+1, ..., +1)`).
    vf_label = (+1,) * len(decomp.sectors[0].label)
    sec0 = decomp.sector_by_label(vf_label)
    assert sec0 is not None
    q0_idx = sec0.index
    ew0, ev0 = np.linalg.eigh(sec0.build_dense_h_meV())
    e0_val = float(ew0[0])

    blk_a = op_sa.blocks_from_sector(q0_idx)
    blk_b = op_sb.blocks_from_sector(q0_idx)
    assert len(blk_a) == 1 and len(blk_b) == 1 and blk_a[0].dst_index == blk_b[0].dst_index
    q1_idx = blk_a[0].dst_index
    sec1 = decomp.sectors[q1_idx]
    ew1, ev1 = np.linalg.eigh(sec1.build_dense_h_meV())

    # Pick the homology twist `(wx, wy)` from the Majorana side alone: the lowest BCS energy among the
    # vortex-free twists whose BCS vacuum has the physical fermion parity. The spin-space sector ground
    # energy `e0_val` is NOT used for the choice; it is compared afterwards (`twist_energy_abs_err`).
    best_tw: Tuple[int, int] | None = None
    best_e_tw = float("inf")
    for wx in (1, -1):
        for wy in (1, -1):
            u_tw = maj.uniform_flux_bonds(twist=(wx, wy))
            if maj._sector_parity_sign(u_tw) < 0.0:
                continue  # the BCS vacuum of this twist is projected out
            ev_m = maj.majorana_spectrum(u_tw)
            e_tw = -float(np.sum(ev_m[maj.P // 2 :]))
            if e_tw < best_e_tw - 1e-12:
                best_e_tw = e_tw
                best_tw = (wx, wy)
    if best_tw is None:
        raise ValueError("no vortex-free homology twist has a physical BCS vacuum on this torus")
    twist_energy_abs_err = abs(best_e_tw - e0_val)
    s_aa_maj, s_ab_maj, _ = maj.dynamical_spin_correlations(t_grid, bond_type=bond_type, twist=best_tw)

    # Average over any exact degenerate ground states inside `sec0` (or single non-degenerate twist eigenstate)
    deg_mask = np.abs(ew0 - e0_val) <= 1.0e-10
    deg_indices = np.flatnonzero(deg_mask)
    s_aa_sec = np.zeros_like(s_aa_maj)
    s_ab_sec = np.zeros_like(s_ab_maj)
    for g_i in deg_indices:
        psi_g = ev0[:, int(g_i)]
        phi_a = ev1.conj().T @ blk_a[0].apply_vec(psi_g)  # in target 2-vison sector q_1 eigenbasis!
        phi_b = ev1.conj().T @ blk_b[0].apply_vec(psi_g)
        for it, tm in enumerate(t_grid):
            prop1 = np.exp(-1j * (ew1 - e0_val) * float(tm))
            s_aa_sec[it] += np.vdot(phi_a, prop1 * phi_a) / float(deg_indices.size)
            s_ab_sec[it] += np.vdot(phi_a, prop1 * phi_b) / float(deg_indices.size)

    return {
        "num_spins": decomp.num_sites,
        "num_flux_sectors": decomp.num_sectors,
        "dimension_sum_verified": decomp.dimension_sum_verified,
        "commutator_leakage_norm": decomp.commutator_leakage_norm,
        "ground_sector_index": q0_idx,
        "excited_2vison_sector_index": q1_idx,
        "active_blocks_from_ground_sector": len(blk_a),
        "thermo_energy_max_abs_err": thermo_energy_err,
        "thermo_cv_max_abs_err": thermo_cv_err,
        "thermo_entropy_max_abs_err": thermo_entropy_err,
        "realtime_s_aa_max_abs_err": float(np.max(np.abs(s_aa_sec - s_aa_maj))),
        "realtime_s_ab_max_abs_err": float(np.max(np.abs(s_ab_sec - s_ab_maj))),
        "majorana_twist": best_tw,
        "twist_energy_abs_err": float(twist_energy_abs_err),
        "two_vison_gap_sector_meV": float(ew1[0] - e0_val),
    }
