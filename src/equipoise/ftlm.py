# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Finite-Temperature Lanczos Method & Kubo Linear-Response Thermodynamics (`equipoise.ftlm`)
==========================================================================================

Implements Stage 5 bulk finite-temperature thermodynamics (`chi_{ab}(T)`, `C_mag(T)`,
`S_mag(T)`, `U(T)`, `M(B, T)`) for Equipoise lattice models (`SpinModelSpec`) in pure
Python + NumPy:

1. **True Kubo Canonical Susceptibility (`[H, M_a] != 0` Safe)**:
   - Unlike naive equal-time variance `beta (<M_a^2> - <M_a>^2)` — which diverges falsely
     as `1 / T` whenever `[H, M_a] != 0` (e.g., gapped Kitaev spin liquids, `J-K-Gamma`,
     XYZ + DM chains, or Spin-1 chains with `D (S_i^z)^2` anisotropy) — `equipoise.ftlm`
     evaluates the **exact Kubo imaginary-time integral**:

         chi_{ab}^Kubo(T) = (1 / N_sites) int_0^beta d(tau) <Delta M_a(tau) Delta M_b(0)>_T

     via Prelovšek-Bonča two-Krylov Lanczos expansion (building a primary Krylov space
     `Q_r` from unit-modulus Hutchinson phase vectors `|r_i| == 1` and secondary Krylov
     spaces `Q_{r,b}` from `M_b |r>`) integrated analytically through the overflow-free
     symmetric divided-difference kernel `exp(-beta min(E_j, E_k)) * beta * expm1c(-beta |E_j - E_k|)`.

2. **Leave-One-Out Jackknife Statistical Uncertainties**:
   - Eliminates `O(1 / R)` nonlinear ratio bias in `U = <E Z> / <Z>`, `C_mag`, and
     `chi_{ab}` across `R` independent random trace samples and reports 1-sigma Jackknife
     statistical error bars (`chi_iso_err_emu_per_mol`, `specific_heat_err_J_per_mol_K`,
     `entropy_err_J_per_mol_K`, `internal_energy_err_meV`).

3. **Exact Full-Spectrum Mode (`method="exact_full"`) & Van Vleck Pullback**:
   - Automatically uses exact dense spectral Kubo-Van Vleck diagonalization (zero stochastic
     error) when `dim <= exact_dim_threshold` (default `1,024`, e.g. `P <= 10` spin-1/2 or
     `L <= 6` Spin-1 `3^6 = 729`), and switches to two-Krylov Kubo FTLM above it.
   - Automatically incorporates anisotropic `g`-tensors and adds back any discarded-multiplet
     single-ion Van Vleck susceptibility tensor `chi_VV` stored in `spec.metadata` by
     `run_downfolding_pipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import PauliSumTable
from .jkgamma import CRYST_TO_CUBIC_MATRIX
from .lab import SpinModelSpec, build_pauli_hamiltonian
from .single_ion import _expm1c, spin_matrices
from .stm import _cpp, scoped_solver_run, stm_check_stopped
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)


# ============================================================================
# 1. Matrix-Free Hamiltonian & Total Magnetic-Moment Operators (d=2 & d=3)
# ============================================================================


def _compact_vacancy_pauli_table(h_tab: PauliSumTable, spec: SpinModelSpec) -> PauliSumTable:
    """Compacts `spec.vacancy_sites` out of `h_tab` so no disconnected free spin-1/2 remains."""
    vac_raw = tuple(int(v) for v in (spec.vacancy_sites or ()))
    if not vac_raw:
        return h_tab
    p_orig = int(h_tab.num_qubits)
    if p_orig != int(spec.P):
        return h_tab
    vac_set = {v for v in vac_raw if 0 <= v < p_orig}
    if not vac_set:
        return h_tab
    act = [q for q in range(p_orig) if q not in vac_set]
    if len(act) < 1:
        raise ValueError("Cannot run FTLM/TPQ with zero active spins after removing vacancy_sites.")
    vac_idx = sorted(vac_set)
    # Drop any term acting nontrivially on a vacancy site (e.g. Zeeman term on empty site)
    keep_mask = np.all(h_tab.x_bits[:, vac_idx] == 0, axis=1) & np.all(h_tab.z_bits[:, vac_idx] == 0, axis=1)
    return PauliSumTable(
        num_qubits=len(act),
        x_bits=np.ascontiguousarray(h_tab.x_bits[keep_mask][:, act], dtype=np.uint8),
        z_bits=np.ascontiguousarray(h_tab.z_bits[keep_mask][:, act], dtype=np.uint8),
        signs=np.ascontiguousarray(h_tab.signs[keep_mask], dtype=np.uint8),
        weights=np.ascontiguousarray(h_tab.weights[keep_mask], dtype=np.float64),
    )


def _build_spin_half_operators(
    spec: SpinModelSpec,
    *,
    energy_scale_meV: float,
    g_tensor_override: np.ndarray | None = None,
) -> Tuple[
    int,
    int,
    Callable[[np.ndarray], np.ndarray],
    Tuple[Callable[[np.ndarray], np.ndarray], ...],
    Callable[[], np.ndarray] | None,
]:
    """
    Returns `(hilbert_dim, n_sites, h_matvec_meV, (mx_matvec, my_matvec, mz_matvec), dense_h_builder)`
    for a `d = 2` spin-1/2 `SpinModelSpec`, where `M_alpha = sum_i (g_i S_i)_alpha` (dimensionless
    magnetic dipole in units of `mu_B`, with `S_i = sigma_i / 2`).
    """
    h_tab, _, _ = build_pauli_hamiltonian(spec)
    h_tab = _compact_vacancy_pauli_table(h_tab, spec)
    p = int(h_tab.num_qubits)
    if p > 18:
        raise ValueError(
            f"Full-space FTLM statevector requires P <= 18 qubits (got P = {p}, dim = 2^{p})."
        )
    dim = 1 << p

    g_mat = _resolve_spin_g_tensor(spec, g_tensor_override, is_spin1=False)

    # Build 3 weight-1 PauliSumTables for M_alpha / mu_B = sum_{i=0}^{P-1} sum_{b in {x,y,z}} 0.5 * g[alpha, b] * sigma_i^b
    axes_ch = ("x", "y", "z")
    m_tabs: List[PauliSumTable] = []
    for alpha in range(3):
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for q in range(p):
            for b_idx, ch in enumerate(axes_ch):
                c_val = 0.5 * float(g_mat[alpha, b_idx])
                if abs(c_val) > 1.0e-15:
                    terms.append((c_val, [(q, ch)]))
        m_tabs.append(PauliSumTable.from_terms(p, terms))

    scale = float(energy_scale_meV)

    def h_matvec(psi: np.ndarray) -> np.ndarray:
        return scale * h_tab.apply_to_statevector(psi)

    m_matvecs = tuple(
        (lambda tab=mt: (lambda psi: tab.apply_to_statevector(psi)))() for mt in m_tabs
    )

    def build_dense() -> np.ndarray:
        # Construct exact dense matrix column-by-column or via Pauli Kronecker products (only called for dim <= 2048)
        paulis = {
            (0, 0): np.eye(2, dtype=np.complex128),
            (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
            (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        }
        h_d = np.zeros((dim, dim), dtype=np.complex128)
        sw = scale * h_tab.signed_weights()
        for m_idx in range(h_tab.num_terms):
            w_m = float(sw[m_idx])
            if abs(w_m) <= 1.0e-15:
                continue
            cur = np.array([[w_m]], dtype=np.complex128)
            for q in range(p):
                cur = np.kron(cur, paulis[(int(h_tab.x_bits[m_idx, q]), int(h_tab.z_bits[m_idx, q]))])
            h_d += cur
        return 0.5 * (h_d + h_d.conj().T)

    return dim, p, h_matvec, m_matvecs, build_dense


def _build_spin1_operators(
    spec: SpinModelSpec,
    *,
    energy_scale_meV: float,
    g_tensor_override: np.ndarray | None = None,
) -> Tuple[
    int,
    int,
    Callable[[np.ndarray], np.ndarray],
    Tuple[Callable[[np.ndarray], np.ndarray], ...],
    Callable[[], np.ndarray] | None,
]:
    """
    Returns `(hilbert_dim, n_active_sites, h_matvec_meV, (mx_matvec, my_matvec, mz_matvec), dense_h_builder)`
    on the full `(3)^{L_active}` Hilbert space of `spin1_haldane_chain` (`L_active <= 9`).
    """
    s1_mod = spec.to_spin1_model()
    # Active (non-vacancy) sites
    vac = set(int(v) for v in spec.vacancy_sites)
    L_tot = int(s1_mod.n_sites)
    active_sites = [i for i in range(L_tot) if i not in vac]
    n_act = len(active_sites)
    if n_act > 9:
        raise ValueError(
            f"Full-space Spin-1 FTLM requires L <= 9 active qutrits (got L = {n_act}, dim = 3^{n_act})."
        )
    dim = 3 ** n_act
    site_to_pos = {s: idx for idx, s in enumerate(active_sites)}

    g_mat = _resolve_spin_g_tensor(spec, g_tensor_override, is_spin1=True)

    sm = spin_matrices(1.0)
    sx, sy, sz = sm["Sx"], sm["Sy"], sm["Sz"]
    s_vec = (sx, sy, sz)
    eye3 = np.eye(3, dtype=np.complex128)

    scale = float(energy_scale_meV)
    j_val = scale * float(s1_mod.J)
    beta_bq = float(s1_mod.beta_bq)
    d_aniso = scale * float(s1_mod.D)
    hz_val = scale * float(s1_mod.hz)
    hx_val = scale * float(s1_mod.hx)
    hy_val = scale * float(getattr(s1_mod, "hy", 0.0))

    # Local 1-site term: D (S^z)^2 - hz S^z - hx S^x - hy S^y
    h1_loc = d_aniso * (sz @ sz) - hz_val * sz - hx_val * sx - hy_val * sy
    # 2-site bond term: J [ S_1.S_2 + beta_bq (S_1.S_2)^2 ] (9 x 9 reshaped as 3x3x3x3)
    s1_dot_s2 = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    h2_bond = j_val * (s1_dot_s2 + beta_bq * (s1_dot_s2 @ s1_dot_s2))
    h2_tens = h2_bond.reshape(3, 3, 3, 3)

    bonds: List[Tuple[int, int]] = []
    max_b = L_tot if s1_mod.periodic and L_tot > 2 else (L_tot - 1)
    for i in range(max_b):
        j = (i + 1) % L_tot
        if i in site_to_pos and j in site_to_pos and site_to_pos[i] != site_to_pos[j]:
            bonds.append((site_to_pos[i], site_to_pos[j]))

    def _apply_1site(psi: np.ndarray, op_3x3: np.ndarray) -> np.ndarray:
        out = np.zeros_like(psi, dtype=np.complex128)
        for pos in range(n_act):
            dl = 3 ** pos
            dr = 3 ** (n_act - 1 - pos)
            v3 = psi.reshape(dl, 3, dr)
            out += np.einsum("ab,lbr->lar", op_3x3, v3).reshape(dim)
        return out

    def h_matvec(psi: np.ndarray) -> np.ndarray:
        psi_c = np.asarray(psi, dtype=np.complex128)
        out = _apply_1site(psi_c, h1_loc) if float(np.linalg.norm(h1_loc)) > 1e-15 else np.zeros(dim, dtype=np.complex128)
        for p1, p2 in bonds:
            if p1 < p2:
                d_left = 3 ** p1
                d_mid = 3 ** (p2 - p1 - 1)
                d_right = 3 ** (n_act - 1 - p2)
                v5 = psi_c.reshape(d_left, 3, d_mid, 3, d_right)
                out += np.einsum("abcd,lcmde->lambe", h2_tens, v5).reshape(dim)
            else:
                # Wrap-around bond p2 < p1 (transpose site indices on symmetric h2_tens)
                d_left = 3 ** p2
                d_mid = 3 ** (p1 - p2 - 1)
                d_right = 3 ** (n_act - 1 - p1)
                v5 = psi_c.reshape(d_left, 3, d_mid, 3, d_right)
                out += np.einsum("badc,lcmde->lambe", h2_tens, v5).reshape(dim)
        return out

    m_ops_3x3 = [
        g_mat[alpha, 0] * sx + g_mat[alpha, 1] * sy + g_mat[alpha, 2] * sz
        for alpha in range(3)
    ]
    m_matvecs = tuple(
        (lambda op=mop: (lambda psi: _apply_1site(np.asarray(psi, dtype=np.complex128), op)))()
        for mop in m_ops_3x3
    )

    def build_dense() -> np.ndarray:
        cols = [h_matvec(e_col) for e_col in np.eye(dim, dtype=np.complex128)]
        h_d = np.column_stack(cols)
        return 0.5 * (h_d + h_d.conj().T)

    return dim, n_act, h_matvec, m_matvecs, build_dense


def _resolve_spin_g_tensor(
    spec: SpinModelSpec,
    g_tensor_override: np.ndarray | None = None,
    *,
    is_spin1: bool = False,
) -> np.ndarray:
    if g_tensor_override is not None:
        return np.asarray(g_tensor_override, dtype=np.float64).reshape(3, 3)
    if isinstance(spec.metadata, Mapping) and spec.metadata.get("g_tensor_override") is not None:
        return np.asarray(spec.metadata["g_tensor_override"], dtype=np.float64).reshape(3, 3)
    if (
        isinstance(spec.metadata, Mapping)
        and isinstance(spec.metadata.get("operator_dictionary"), Mapping)
        and "g_tensor" in spec.metadata["operator_dictionary"]
    ):
        return np.asarray(spec.metadata["operator_dictionary"]["g_tensor"], dtype=np.float64).reshape(3, 3)
    exp_keys = set(spec.metadata.get("explicit_keys", [])) if isinstance(spec.metadata, Mapping) else set()
    if (
        abs(spec.g_ab - 1.0) > 1.0e-15
        or abs(spec.g_c - 1.0) > 1.0e-15
        or "g_ab" in exp_keys
        or "g_c" in exp_keys
    ):
        g_raw = spec.resolved_g_tensor()
        return np.asarray(g_raw if g_raw.shape == (3, 3) else g_raw[0], dtype=np.float64)
    return 2.0 * np.eye(3, dtype=np.float64)


def _build_cpp_spin_spec_dict(
    spec: SpinModelSpec,
    *,
    energy_scale_meV: float,
    g_tensor_override: np.ndarray | None = None,
    max_qubits: int = 20,
    max_qutrits: int = 11,
) -> Tuple[int, int, Dict[str, Any]]:
    """
    Packs a Spin-1/2 or Spin-1 `SpinModelSpec` into the dictionary schema consumed by
    `equipoise_cpp.run_ftlm_spin_cpp`, `run_tpq_spin_cpp`, and `run_tpq_realtime_dynamics_cpp`.
    Returns `(hilbert_dim, num_sites, cpp_spec_dict)`.
    """
    scale = float(energy_scale_meV)
    if spec.is_spin1:
        s1_mod = spec.to_spin1_model()
        vac = set(int(v) for v in spec.vacancy_sites)
        l_tot = int(s1_mod.n_sites)
        active_sites = [i for i in range(l_tot) if i not in vac]
        n_act = len(active_sites)
        if n_act > int(max_qutrits):
            raise ValueError(
                f"Full-space Spin-1 solver requires L <= {max_qutrits} active qutrits "
                f"(got L = {n_act}, dim = 3^{n_act})."
            )
        dim = 3 ** n_act
        site_to_pos = {s: idx for idx, s in enumerate(active_sites)}
        g_mat = _resolve_spin_g_tensor(spec, g_tensor_override, is_spin1=True)
        sm = spin_matrices(1.0)
        sx, sy, sz = sm["Sx"], sm["Sy"], sm["Sz"]
        j_val = scale * float(s1_mod.J)
        beta_bq = float(s1_mod.beta_bq)
        d_aniso = scale * float(s1_mod.D)
        hz_val = scale * float(s1_mod.hz)
        hx_val = scale * float(s1_mod.hx)
        hy_val = scale * float(getattr(s1_mod, "hy", 0.0))
        h1_loc = np.asarray(d_aniso * (sz @ sz) - hz_val * sz - hx_val * sx - hy_val * sy, dtype=np.complex128)
        s1_dot_s2 = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
        h2_bond = np.asarray(j_val * (s1_dot_s2 + beta_bq * (s1_dot_s2 @ s1_dot_s2)), dtype=np.complex128)
        bonds: List[Tuple[int, int]] = []
        max_b = l_tot if s1_mod.periodic and l_tot > 2 else (l_tot - 1)
        for i in range(max_b):
            j = (i + 1) % l_tot
            if i in site_to_pos and j in site_to_pos and site_to_pos[i] != site_to_pos[j]:
                bonds.append((int(site_to_pos[i]), int(site_to_pos[j])))
        m_ops = [
            np.asarray(g_mat[alpha, 0] * sx + g_mat[alpha, 1] * sy + g_mat[alpha, 2] * sz, dtype=np.complex128)
            for alpha in range(3)
        ]
        return dim, n_act, {
            "is_spin1": True,
            "num_sites": int(n_act),
            "n_active": int(n_act),
            "h1_loc": h1_loc,
            "h2_bond": h2_bond,
            "bonds": bonds,
            "m_ops_3x3": m_ops,
        }

    h_tab, _, _ = build_pauli_hamiltonian(spec)
    h_tab = _compact_vacancy_pauli_table(h_tab, spec)
    p = int(h_tab.num_qubits)
    if p > int(max_qubits):
        raise ValueError(
            f"Full-space spin-1/2 solver requires P <= {max_qubits} qubits (got P = {p}, dim = 2^{p})."
        )
    dim = 1 << p
    g_mat = _resolve_spin_g_tensor(spec, g_tensor_override, is_spin1=False)
    axes_ch = ("x", "y", "z")
    m_tables_py: List[Dict[str, Any]] = []
    for alpha in range(3):
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for q in range(p):
            for b_idx, ch in enumerate(axes_ch):
                c_val = 0.5 * float(g_mat[alpha, b_idx])
                if abs(c_val) > 1.0e-15:
                    terms.append((c_val, [(q, ch)]))
        mt = PauliSumTable.from_terms(p, terms)
        m_tables_py.append(
            {
                "x": np.ascontiguousarray(mt.x_bits, dtype=np.uint8),
                "z": np.ascontiguousarray(mt.z_bits, dtype=np.uint8),
                "s": np.ascontiguousarray(mt.signs, dtype=np.uint8),
                "w": np.ascontiguousarray(mt.weights, dtype=np.float64),
            }
        )
    return dim, p, {
        "is_spin1": False,
        "num_sites": p,
        "num_qubits": p,
        "h_x": np.ascontiguousarray(h_tab.x_bits, dtype=np.uint8),
        "h_z": np.ascontiguousarray(h_tab.z_bits, dtype=np.uint8),
        "h_s": np.ascontiguousarray(h_tab.signs, dtype=np.uint8),
        "h_w": np.ascontiguousarray(scale * h_tab.weights, dtype=np.float64),
        "m_tables": m_tables_py,
    }


# ============================================================================
# 2. Full-Reorthogonalized Lanczos & Jackknife Resampling
# ============================================================================


def _lanczos_ritz_decomposition(
    matvec: Callable[[np.ndarray], np.ndarray],
    v_start: np.ndarray,
    n_krylov: int,
    *,
    v_deflate: np.ndarray | None = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs up to `n_krylov` full-reorthogonalized Lanczos steps from `v_start` (unnormalized),
    optionally maintaining strict orthogonality to a deflated low-energy eigenbasis `v_deflate` (`D x K`).
    Returns `(norm_v_start, ritz_energies, Q_basis [D x m], U_tri [m x m])` such that:
      - `Phi = Q_basis @ U_tri` are the orthonormal Ritz states (`D x m`),
      - `<v_start | phi_j> = norm_v_start * U_tri[0, j]`.
    """
    v0 = np.asarray(v_start, dtype=np.complex128)
    if v_deflate is not None and v_deflate.shape[1] > 0:
        v0 = v0 - v_deflate @ (v_deflate.conj().T @ v0)
        v0 = v0 - v_deflate @ (v_deflate.conj().T @ v0)
    beta0 = float(np.linalg.norm(v0))
    dim = v0.size
    if beta0 <= 1.0e-14:
        return 0.0, np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.complex128), np.zeros((0, 0), dtype=np.float64)

    m_max = min(int(n_krylov), dim - (v_deflate.shape[1] if v_deflate is not None else 0))
    if m_max <= 0:
        return 0.0, np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.complex128), np.zeros((0, 0), dtype=np.float64)

    q_cols: List[np.ndarray] = [v0 / beta0]
    alphas: List[float] = []
    betas: List[float] = []

    for step in range(m_max):
        q_cur = q_cols[-1]
        w = np.asarray(matvec(q_cur), dtype=np.complex128)
        if v_deflate is not None and v_deflate.shape[1] > 0:
            w = w - v_deflate @ (v_deflate.conj().T @ w)
        alpha = float(np.real(np.vdot(q_cur, w)))
        alphas.append(alpha)
        if step == m_max - 1:
            break

        # Two-pass Classical Gram-Schmidt full reorthogonalization against v_deflate and Q_0 .. Q_step
        q_mat = np.column_stack(q_cols)
        w = w - q_mat @ (q_mat.conj().T @ w)
        if v_deflate is not None and v_deflate.shape[1] > 0:
            w = w - v_deflate @ (v_deflate.conj().T @ w)
        w = w - q_mat @ (q_mat.conj().T @ w)
        beta_nxt = float(np.linalg.norm(w))
        if beta_nxt <= 1.0e-13:
            break
        betas.append(beta_nxt)
        q_cols.append(w / beta_nxt)

    m_act = len(alphas)
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if betas:
        b_arr = np.asarray(betas[: m_act - 1], dtype=np.float64)
        t_mat += np.diag(b_arr, k=1) + np.diag(b_arr, k=-1)

    ew, u_tri = np.linalg.eigh(t_mat)
    q_basis = np.column_stack(q_cols[:m_act])
    return beta0, np.asarray(ew, dtype=np.float64), q_basis, np.asarray(u_tri, dtype=np.float64)


def _deflate_low_eigenstates(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_deflate: int,
    rng: np.random.Generator,
    *,
    residual_tol: float = 1.0e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Finds up to `n_deflate` converged lowest eigenstates `(ew_low [K], V_low [D x K])` via
    2-round restarted Block Krylov Lanczos so low-temperature (`k_B T <= E_K - E_0`) thermodynamics
    and Kubo Van Vleck susceptibilities are deterministic and variance-free.
    """
    k_req = min(int(n_deflate), dim // 2)
    if k_req <= 0 or dim <= 16:
        return np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.complex128)

    b_blk = min(max(4, k_req + 2), dim // 2)
    n_steps = min(14, max(10, (dim + b_blk - 1) // b_blk))
    g0 = rng.standard_normal((dim, b_blk)) + 1j * rng.standard_normal((dim, b_blk))
    v_seed, _ = np.linalg.qr(g0)

    ew_cand = np.zeros(0, dtype=np.float64)
    psi_cand = np.zeros((dim, 0), dtype=np.complex128)
    hq_cand = np.zeros((dim, 0), dtype=np.complex128)

    for _round in range(2):
        q_blocks: List[np.ndarray] = [v_seed]
        hq_blocks: List[np.ndarray] = []
        for step in range(n_steps):
            q_cur = q_blocks[-1]
            hq_cur = np.column_stack([np.asarray(matvec(q_cur[:, c]), dtype=np.complex128) for c in range(q_cur.shape[1])])
            hq_blocks.append(hq_cur)
            if step == n_steps - 1:
                break
            q_all = np.hstack(q_blocks)
            w = hq_cur - q_all @ (q_all.conj().T @ hq_cur)
            w = w - q_all @ (q_all.conj().T @ w)
            # Rank-revealing orthonormalization via SVD of small block w
            u_w, s_w, _ = np.linalg.svd(w, full_matrices=False)
            keep_cols = [c for c in range(s_w.size) if float(s_w[c]) > 1.0e-12]
            if not keep_cols or q_all.shape[1] >= dim:
                break
            q_nxt = u_w[:, keep_cols]
            # Final reorthogonalization pass
            q_nxt = q_nxt - q_all @ (q_all.conj().T @ q_nxt)
            q_nxt, _ = np.linalg.qr(q_nxt)
            q_blocks.append(q_nxt)

        q_tot = np.hstack(q_blocks)
        hq_tot = np.hstack(hq_blocks)
        h_sub = q_tot.conj().T @ hq_tot
        h_sub = 0.5 * (h_sub + h_sub.conj().T)
        ew_sub, u_sub = np.linalg.eigh(h_sub)
        m_keep = min(b_blk, ew_sub.size)
        ew_cand = np.asarray(ew_sub[:m_keep], dtype=np.float64)
        psi_cand = q_tot @ u_sub[:, :m_keep]
        hq_cand = hq_tot @ u_sub[:, :m_keep]
        v_seed = psi_cand

    # Retain contiguous converged eigenstates up to k_req without splitting degenerate multiplets
    k_conv = 0
    for idx in range(min(k_req, ew_cand.size)):
        res_vec = hq_cand[:, idx] - ew_cand[idx] * psi_cand[:, idx]
        scale_e = max(1.0, abs(float(ew_cand[idx])))
        if float(np.linalg.norm(res_vec)) <= float(residual_tol) * scale_e:
            k_conv = idx + 1
        else:
            break

    # If k_conv cuts inside a degenerate multiplet, either extend with converged partners or trim back
    while (
        k_conv < ew_cand.size
        and k_conv > 0
        and abs(float(ew_cand[k_conv] - ew_cand[k_conv - 1])) <= 1.0e-5
    ):
        res_vec = hq_cand[:, k_conv] - ew_cand[k_conv] * psi_cand[:, k_conv]
        if float(np.linalg.norm(res_vec)) <= float(residual_tol) * max(1.0, abs(float(ew_cand[k_conv]))):
            k_conv += 1
        else:
            # Trim back to start of incomplete degenerate multiplet
            e_deg = float(ew_cand[k_conv - 1])
            while k_conv > 0 and abs(float(ew_cand[k_conv - 1]) - e_deg) <= 1.0e-5:
                k_conv -= 1
            break

    if k_conv == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.complex128)
    v_out, _ = np.linalg.qr(psi_cand[:, :k_conv])
    # Re-diagonalize inside v_out so columns are exact eigenvectors of v_out^dag H v_out
    hv_out = np.column_stack([np.asarray(matvec(v_out[:, c]), dtype=np.complex128) for c in range(k_conv)])
    h_p = 0.5 * (v_out.conj().T @ hv_out + (v_out.conj().T @ hv_out).conj().T)
    ew_p, u_p = np.linalg.eigh(h_p)
    return np.asarray(ew_p, dtype=np.float64), v_out @ u_p


def _jackknife_mean_and_se(
    samples: Sequence[Any],
    estimator_fn: Callable[[Any], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes bias-checked full-sample estimate and Leave-One-Out Jackknife 1-sigma
    standard error over `R` additive sample accumulators (each a numpy array or tuple of arrays).
    """
    r_cnt = len(samples)
    if r_cnt == 0:
        raise ValueError("Cannot run Jackknife on empty sample list.")
    tot = sum(samples)
    full_est = estimator_fn(tot / float(r_cnt))
    if r_cnt == 1:
        return full_est, np.zeros_like(full_est)

    loo_ests = np.stack(
        [estimator_fn((tot - samples[i]) / float(r_cnt - 1)) for i in range(r_cnt)],
        axis=0,
    )
    loo_mean = np.mean(loo_ests, axis=0)
    var_jk = ((r_cnt - 1.0) / float(r_cnt)) * np.sum((loo_ests - loo_mean[None, ...]) ** 2, axis=0)
    return full_est, np.sqrt(np.maximum(0.0, var_jk))


# ============================================================================
# 3. Public `FTLMResult` & `run_ftlm_thermodynamics` Engine
# ============================================================================


@dataclass
class FTLMResult:
    """
    Certified finite-temperature bulk thermodynamic and Kubo susceptibility profiles
    in experimental units (`K`, `meV / site`, `J / (mol K)`, `mu_B / site`, `emu / mol`).
    """

    method_used: str  # "exact_full" or "ftlm"
    hilbert_dim: int
    num_sites: int
    n_samples: int
    n_krylov: int
    temperatures_K: np.ndarray
    internal_energy_per_site_meV: np.ndarray
    internal_energy_err_meV: np.ndarray
    specific_heat_J_per_mol_K: np.ndarray
    specific_heat_err_J_per_mol_K: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    entropy_err_J_per_mol_K: np.ndarray
    magnetization_per_site_muB: np.ndarray  # shape (n_T, 3), spin + Van Vleck
    magnetization_err_muB: np.ndarray  # shape (n_T, 3)
    chi_kubo_tensor_emu_per_mol: np.ndarray  # shape (n_T, 3, 3), includes chi_VV
    chi_kubo_tensor_err_emu_per_mol: np.ndarray  # shape (n_T, 3, 3)
    chi_iso_emu_per_mol: np.ndarray
    chi_iso_err_emu_per_mol: np.ndarray
    van_vleck_chi_added_emu_per_mol: np.ndarray  # shape (3, 3)
    backend_used: str = "python"

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "backend_used": self.backend_used,
            "hilbert_dim": int(self.hilbert_dim),
            "num_sites": int(self.num_sites),
            "n_samples": int(self.n_samples),
            "n_krylov": int(self.n_krylov),
            "temperatures_K": self.temperatures_K.tolist(),
            "internal_energy_per_site_meV": self.internal_energy_per_site_meV.tolist(),
            "internal_energy_err_meV": self.internal_energy_err_meV.tolist(),
            "specific_heat_J_per_mol_K": self.specific_heat_J_per_mol_K.tolist(),
            "specific_heat_err_J_per_mol_K": self.specific_heat_err_J_per_mol_K.tolist(),
            "entropy_J_per_mol_K": self.entropy_J_per_mol_K.tolist(),
            "entropy_err_J_per_mol_K": self.entropy_err_J_per_mol_K.tolist(),
            "chi_iso_emu_per_mol": self.chi_iso_emu_per_mol.tolist(),
            "chi_iso_err_emu_per_mol": self.chi_iso_err_emu_per_mol.tolist(),
            "chi_xx_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 0, 0].tolist(),
            "chi_yy_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 1, 1].tolist(),
            "chi_zz_emu_per_mol": self.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist(),
            "magnetization_per_site_muB": self.magnetization_per_site_muB.tolist(),
            "van_vleck_chi_iso_added_emu_per_mol": float(
                np.trace(self.van_vleck_chi_added_emu_per_mol) / 3.0
            ),
        }


def run_ftlm_thermodynamics(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] | np.ndarray,
    *,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    van_vleck_chi_emu_per_mol: np.ndarray | None = None,
    include_metadata_van_vleck: bool = True,
    compute_susceptibility: bool = True,
    method: str = "auto",
    exact_dim_threshold: int = 1024,
    n_samples: int = 24,
    n_krylov: int = 45,
    n_deflate: int = 8,
    seed: int = 42,
    use_cpp: bool = True,
) -> FTLMResult:
    """
    Evaluates finite-temperature thermodynamics (`U(T)`, `C_mag(T)`, `S_mag(T)`, `<M(T)>`)
    and true Kubo magnetic susceptibility `chi_{ab}(T)` [in `emu / mol` per magnetic site]
    across `temperatures_K` on a `SpinModelSpec`.

    - `energy_unit`: energy unit of the couplings in `spec` (defaults to `spec.metadata["energy_unit"]`
      when generated by `run_downfolding_pipeline`, else `"meV"`).
    - `method`: `"auto"` (`"exact_full"` for `dim <= exact_dim_threshold`, else `"ftlm"`),
      `"exact_full"`, or `"ftlm"`.
    """
    if isinstance(spec, SpinModelSpec):
        sp = spec
    elif hasattr(spec, "to_spec") and callable(getattr(spec, "to_spec")):
        sp = spec.to_spec()
    else:
        sp = SpinModelSpec.from_dict(dict(spec))
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be a non-empty array of finite strictly positive temperatures [K].")

    if energy_unit is not None:
        e_unit = str(energy_unit)
    elif isinstance(sp.metadata, Mapping) and "energy_unit" in sp.metadata:
        e_unit = str(sp.metadata["energy_unit"])
    else:
        e_unit = "meV"
    e_scale = energy_to_mev(1.0, e_unit)

    if (
        sp.is_bosonic
        or sp.is_fermionic
        or sp.is_multilayer_hubbard
        or sp.is_kondo_lattice
        or sp.is_periodic_anderson
        or sp.is_impurity
        or getattr(sp, "is_custom_fermion_lattice", False)
        or getattr(sp, "is_tj_lattice", False)
    ):
        raise ValueError(
            f"FTLM magnetic susceptibility probe currently targets pure spin-1/2 and spin-1 lattice "
            f"models (got family={sp.family!r})."
        )

    can_use_cpp = bool(use_cpp and _cpp is not None and hasattr(_cpp, "run_ftlm_spin_cpp"))
    cpp_spec_d: Dict[str, Any] | None = None
    if can_use_cpp:
        dim, n_sites, cpp_spec_d = _build_cpp_spin_spec_dict(
            sp,
            energy_scale_meV=e_scale,
            g_tensor_override=g_tensor,
            max_qubits=20,
            max_qutrits=11,
        )
        h_mv = None
        m_mvs = ()
        build_dense = None
    elif sp.is_spin1:
        dim, n_sites, h_mv, m_mvs, build_dense = _build_spin1_operators(
            sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor
        )
    else:
        dim, n_sites, h_mv, m_mvs, build_dense = _build_spin_half_operators(
            sp, energy_scale_meV=e_scale, g_tensor_override=g_tensor
        )

    # Resolve discarded-multiplet Van Vleck susceptibility tensor [emu / mol] and applied B_cubic [T]
    vv_molar = np.zeros((3, 3), dtype=np.float64)
    b_vec_T = np.zeros(3, dtype=np.float64)
    if van_vleck_chi_emu_per_mol is not None:
        vv_molar = np.asarray(van_vleck_chi_emu_per_mol, dtype=np.float64).reshape(3, 3)
    elif include_metadata_van_vleck and isinstance(sp.metadata, Mapping):
        od_meta = sp.metadata.get("operator_dictionary")
        if isinstance(od_meta, Mapping) and "van_vleck_chi_emu_per_mol" in od_meta:
            vv_molar = np.asarray(od_meta["van_vleck_chi_emu_per_mol"], dtype=np.float64).reshape(3, 3)
        if "B_cubic_T" in sp.metadata:
            b_vec_T = np.asarray(sp.metadata["B_cubic_T"], dtype=np.float64).reshape(3)
    vv_ion = vv_molar / CHI_ION_MEV_TO_EMU_PER_MOL
    mu_vv_per_site = vv_ion @ (MUB_MEV_PER_T * b_vec_T)

    meth = str(method).strip().lower()
    if meth == "auto":
        use_exact = dim <= int(exact_dim_threshold)
    elif meth in ("exact", "exact_full", "ed"):
        if dim > 4096:
            raise ValueError(f"exact_full FTLM limited to dim <= 4096 (got dim = {dim}); use method='ftlm'.")
        use_exact = True
    elif meth == "ftlm":
        use_exact = False
    else:
        raise ValueError(f"Unknown FTLM method {method!r}; expected 'auto', 'exact_full', or 'ftlm'.")

    n_t = temps.size
    zero_1d = np.zeros(n_t, dtype=np.float64)
    zero_vec = np.zeros((n_t, 3), dtype=np.float64)
    zero_ten = np.zeros((n_t, 3, 3), dtype=np.float64)

    if can_use_cpp and cpp_spec_d is not None:
        r_samples_cpp = 0 if use_exact else max(2, int(n_samples))
        m_kry_cpp = dim if use_exact else max(8, int(n_krylov))
        solver_tag = "exact_full" if use_exact else "ftlm"
        with scoped_solver_run(
            action="run_ftlm_thermodynamics",
            family=sp.family,
            solver=solver_tag,
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver=solver_tag,
                    total_units=(max(1, n_t) if use_exact else r_samples_cpp),
                    total_samples=r_samples_cpp,
                    phase=("exact_full_diagonalization" if use_exact else "ftlm_sampling"),
                    backend="cpp20_kamestm",
                )
            rc = _cpp.run_ftlm_spin_cpp(
                cpp_spec_d,
                temps,
                vv_molar,
                mu_vv_per_site,
                bool(compute_susceptibility),
                bool(use_exact),
                int(max(2, int(n_samples))),
                int(max(8, int(n_krylov))),
                int(n_deflate),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
            )
            chi_ten_cpp = (
                np.asarray(rc["chi_kubo_tensor_emu_per_mol"], dtype=np.float64)
                if compute_susceptibility
                else np.full((n_t, 3, 3), np.nan, dtype=np.float64)
            )
            chi_ten_err_cpp = (
                np.asarray(rc["chi_kubo_tensor_err_emu_per_mol"], dtype=np.float64)
                if compute_susceptibility
                else np.full((n_t, 3, 3), np.nan, dtype=np.float64)
            )
            chi_iso_cpp = (
                np.asarray(rc["chi_iso_emu_per_mol"], dtype=np.float64)
                if compute_susceptibility
                else np.full(n_t, np.nan, dtype=np.float64)
            )
            chi_iso_err_cpp = (
                np.asarray(rc["chi_iso_err_emu_per_mol"], dtype=np.float64)
                if compute_susceptibility
                else np.full(n_t, np.nan, dtype=np.float64)
            )
            res_cpp = FTLMResult(
                method_used=str(rc["method_used"]),
                hilbert_dim=int(rc["hilbert_dim"]),
                num_sites=int(rc["num_sites"]),
                n_samples=int(rc["n_samples"]),
                n_krylov=int(rc["n_krylov"]),
                temperatures_K=temps,
                internal_energy_per_site_meV=np.asarray(rc["internal_energy_per_site_meV"], dtype=np.float64),
                internal_energy_err_meV=np.asarray(rc["internal_energy_err_meV"], dtype=np.float64),
                specific_heat_J_per_mol_K=np.asarray(rc["specific_heat_J_per_mol_K"], dtype=np.float64),
                specific_heat_err_J_per_mol_K=np.asarray(rc["specific_heat_err_J_per_mol_K"], dtype=np.float64),
                entropy_J_per_mol_K=np.asarray(rc["entropy_J_per_mol_K"], dtype=np.float64),
                entropy_err_J_per_mol_K=np.asarray(rc["entropy_err_J_per_mol_K"], dtype=np.float64),
                magnetization_per_site_muB=np.asarray(rc["magnetization_per_site_muB"], dtype=np.float64),
                magnetization_err_muB=np.asarray(rc["magnetization_err_muB"], dtype=np.float64),
                chi_kubo_tensor_emu_per_mol=chi_ten_cpp,
                chi_kubo_tensor_err_emu_per_mol=chi_ten_err_cpp,
                chi_iso_emu_per_mol=chi_iso_cpp,
                chi_iso_err_emu_per_mol=chi_iso_err_cpp,
                van_vleck_chi_added_emu_per_mol=vv_molar,
                backend_used="cpp20_kamestm",
            )
            if is_top:
                tot_u = max(1, n_t) if use_exact else r_samples_cpp
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=tot_u,
                    total_units=tot_u,
                    state_label="done",
                    u_per_site_meV=res_cpp.internal_energy_per_site_meV,
                    c_J_mol_K=res_cpp.specific_heat_J_per_mol_K,
                    s_J_mol_K=res_cpp.entropy_J_per_mol_K,
                    chi_iso_emu_mol=(res_cpp.chi_iso_emu_per_mol if compute_susceptibility else None),
                    sample_count=(None if use_exact else np.full(n_t, r_samples_cpp, dtype=np.int32)),
                    backend="cpp20_kamestm",
                )
                run_node.mark_completed(certificate_issued=use_exact)
            _ = m_kry_cpp
            return res_cpp

    assert h_mv is not None

    if use_exact:
        with scoped_solver_run(
            action="run_ftlm_thermodynamics",
            family=sp.family,
            solver="exact_full",
        ) as (run_node, is_top):
            if is_top:
                run_node.init_finite_temperature(
                    temps,
                    solver="exact_full",
                    total_units=max(1, n_t),
                    total_samples=0,
                    phase="exact_full_diagonalization",
                    backend="python",
                )
            assert build_dense is not None
            h_dense = build_dense()
            stm_check_stopped()
            mean_d = float(np.real(np.trace(h_dense))) / float(dim)
            h_sh = h_dense - mean_d * np.eye(dim, dtype=h_dense.dtype)
            if float(np.max(np.abs(np.imag(h_sh)))) <= 1.0e-15:
                w_c, v_r = np.linalg.eigh(np.real(h_sh))
                v_eig = v_r.astype(np.complex128)
            else:
                try:
                    w_c, v_eig = np.linalg.eigh(h_sh)
                except np.linalg.LinAlgError:
                    a_r, b_i = np.real(h_sh), np.imag(h_sh)
                    w2, u2 = np.linalg.eigh(np.block([[a_r, -b_i], [b_i, a_r]]))
                    w_c = w2[0::2]
                    v_eig = u2[:dim, 0::2] + 1.0j * u2[dim:, 0::2]
            e_raw = np.asarray(w_c + mean_d, dtype=np.float64)
            e0 = float(e_raw[0])
            e_rel = e_raw - e0

            # Build total magnetic dipole matrices M_alpha (in mu_B) in eigenbasis
            m_eig_list: List[np.ndarray] = []
            for alpha in range(3):
                cols_m = [m_mvs[alpha](v_eig[:, j]) for j in range(dim)]
                m_v = np.column_stack(cols_m)
                m_eig_list.append(v_eig.conj().T @ m_v)

            u_site = np.zeros(n_t, dtype=np.float64)
            c_mol = np.zeros(n_t, dtype=np.float64)
            s_mol = np.zeros(n_t, dtype=np.float64)
            mag_site = np.zeros((n_t, 3), dtype=np.float64)
            chi_ten = np.zeros((n_t, 3, 3), dtype=np.float64)

            if compute_susceptibility:
                e_min_mat = np.minimum(e_rel[:, None], e_rel[None, :])
                abs_de_mat = np.abs(e_rel[None, :] - e_rel[:, None])
                s_ab = np.empty((3, 3, dim, dim), dtype=np.float64)
                for a in range(3):
                    for b in range(a, 3):
                        prod = np.real(m_eig_list[a] * m_eig_list[b].T)
                        s_ab[a, b] = prod
                        s_ab[b, a] = prod

            m_diags = [np.real(np.diag(m_eig_list[a])) for a in range(3)]
            for idx, t_k in enumerate(temps):
                stm_check_stopped()
                beta = 1.0 / (KB_MEV_PER_K * float(t_k))
                boltz = np.exp(-beta * e_rel)
                z_p = float(np.sum(boltz))
                p = boltz / z_p
                e_mean_rel = float(np.sum(p * e_rel))
                de = e_rel - e_mean_rel
                var_e = float(np.sum(p * (de * de)))
                u_site[idx] = (e0 + e_mean_rel) / float(n_sites)
                # Molar specific heat & entropy per mole of magnetic sites!
                c_mol[idx] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (beta * beta * var_e)
                s_mol[idx] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (math.log(z_p) + beta * e_mean_rel)

                m_exp = np.array([float(np.sum(p * m_diags[a])) for a in range(3)], dtype=np.float64)
                mag_site[idx] = (m_exp / float(n_sites)) + mu_vv_per_site

                if compute_susceptibility:
                    p_min = np.exp(-beta * e_min_mat) / z_p
                    kern = p_min * beta * _expm1c(-beta * abs_de_mat)
                    chi_tot_ion = (
                        np.einsum("nm,abnm->ab", kern, s_ab) - beta * np.outer(m_exp, m_exp)
                    ) / float(n_sites)
                    chi_ten[idx] = (
                        CHI_ION_MEV_TO_EMU_PER_MOL * 0.5 * (chi_tot_ion + chi_tot_ion.T) + vv_molar
                    )

            if not compute_susceptibility:
                chi_ten = np.full((n_t, 3, 3), np.nan, dtype=np.float64)
                chi_iso_exact = np.full(n_t, np.nan, dtype=np.float64)
            else:
                chi_iso_exact = np.trace(chi_ten, axis1=1, axis2=2) / 3.0
            res_exact = FTLMResult(
                method_used="exact_full",
                hilbert_dim=dim,
                num_sites=n_sites,
                n_samples=0,
                n_krylov=dim,
                temperatures_K=temps,
                internal_energy_per_site_meV=u_site,
                internal_energy_err_meV=zero_1d.copy(),
                specific_heat_J_per_mol_K=c_mol,
                specific_heat_err_J_per_mol_K=zero_1d.copy(),
                entropy_J_per_mol_K=s_mol,
                entropy_err_J_per_mol_K=zero_1d.copy(),
                magnetization_per_site_muB=mag_site,
                magnetization_err_muB=zero_vec.copy(),
                chi_kubo_tensor_emu_per_mol=chi_ten,
                chi_kubo_tensor_err_emu_per_mol=zero_ten.copy(),
                chi_iso_emu_per_mol=chi_iso_exact,
                chi_iso_err_emu_per_mol=zero_1d.copy(),
                van_vleck_chi_added_emu_per_mol=vv_molar,
            )
            if is_top:
                run_node.publish_python_finite_temperature(
                    phase="completed",
                    completed_units=max(1, n_t),
                    total_units=max(1, n_t),
                    state_label="done",
                    u_per_site_meV=u_site,
                    c_J_mol_K=c_mol,
                    s_J_mol_K=s_mol,
                    chi_iso_emu_mol=(chi_iso_exact if compute_susceptibility else None),
                    backend="python",
                )
                run_node.mark_completed(certificate_issued=True)
            return res_exact

    # Deflated Exact-Low-Subspace (`P`) + Haar-Uniform Two-Krylov Kubo FTLM (`Q = I - P`)
    r_samples = max(2, int(n_samples))
    m_kry = max(8, int(n_krylov))
    rng = np.random.default_rng(seed)
    betas = 1.0 / (KB_MEV_PER_K * temps)

    with scoped_solver_run(
        action="run_ftlm_thermodynamics",
        family=sp.family,
        solver="ftlm",
    ) as (run_node, is_top):
        if is_top:
            run_node.init_finite_temperature(
                temps,
                solver="ftlm",
                total_units=r_samples,
                total_samples=r_samples,
                phase="deflating_low_subspace",
                backend="python",
            )

        # Step 0: Deterministically deflate up to `n_deflate` exact lowest eigenstates `V_low` (`dim x K`)
        ew_low, v_low = _deflate_low_eigenstates(h_mv, dim, int(n_deflate), rng)
        stm_check_stopped()
        k_def = int(v_low.shape[1])
        dim_q = dim - k_def
        v_def_opt = v_low if k_def > 0 else None

        def _proj_q(vec: np.ndarray) -> np.ndarray:
            v_c = np.asarray(vec, dtype=np.complex128)
            if k_def == 0:
                return v_c
            v_c = v_c - v_low @ (v_low.conj().T @ v_c)
            return v_c - v_low @ (v_low.conj().T @ v_c)

        # Pass 1: Stochastic Two-Krylov Lanczos on `Q` (`dim_Q = dim - K`) with zero-norm-variance Haar vectors
        sample_records: List[Dict[str, Any]] = []
        e_min_global = float(ew_low[0]) if k_def > 0 else float("inf")

        for s_idx in range(r_samples):
            stm_check_stopped()
            if dim_q <= 0:
                sample_records.append({"empty": True})
                continue
            g_raw = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            g_q = _proj_q(g_raw)
            g_norm = float(np.linalg.norm(g_q))
            # Exact Haar-uniform vector in Im(Q) of deterministic norm sqrt(dim_Q): E[|r><r|] == Q, ||r||^2 == dim_Q!
            r_vec = (math.sqrt(float(dim_q)) / max(g_norm, 1.0e-15)) * g_q
            norm_r, ew_r, q_r, u_r = _lanczos_ritz_decomposition(
                h_mv, r_vec, m_kry, v_deflate=v_def_opt
            )
            if ew_r.size > 0:
                e_min_global = min(e_min_global, float(ew_r[0]))

            u0_r = u_r[0, :] if ew_r.size > 0 else np.zeros(0, dtype=np.float64)
            # Un-divided trace weights |<r_Q | phi_j>|^2 = norm_r^2 * |U_r[0, j]|^2 (sums to dim_Q!)
            w_r_trace = (norm_r * norm_r) * (u0_r * u0_r)

            mr_q_vecs = [_proj_q(m_mvs[a](r_vec)) for a in range(3)]
            m_diag_trace = np.zeros((3, ew_r.size), dtype=np.float64)
            if ew_r.size > 0:
                for a in range(3):
                    phi_mr = u_r.T @ (q_r.conj().T @ mr_q_vecs[a])
                    # Re(<r_Q | phi_j><phi_j | M_a | r_Q>) = norm_r * u0_r[j] * Re(phi_mr[j])
                    m_diag_trace[a] = norm_r * u0_r * np.real(phi_mr)

            sec_krylov: List[Tuple[float, np.ndarray, np.ndarray]] = []
            cross_overlaps: Dict[Tuple[int, int], np.ndarray] = {}
            if compute_susceptibility and ew_r.size > 0:
                q_sec_list: List[np.ndarray] = []
                u_sec_list: List[np.ndarray] = []
                for b_idx in range(3):
                    stm_check_stopped()
                    norm_rb, ew_rb, q_rb, u_rb = _lanczos_ritz_decomposition(
                        h_mv, mr_q_vecs[b_idx], m_kry, v_deflate=v_def_opt
                    )
                    if ew_rb.size > 0:
                        e_min_global = min(e_min_global, float(ew_rb[0]))
                    sec_krylov.append((norm_rb, ew_rb, u_rb[0, :] if ew_rb.size > 0 else np.zeros(0)))
                    q_sec_list.append(q_rb)
                    u_sec_list.append(u_rb)

                mq_primary = [
                    np.column_stack([m_mvs[a](q_r[:, col]) for col in range(q_r.shape[1])])
                    for a in range(3)
                ]
                for a_idx in range(3):
                    mq_a_dag = mq_primary[a_idx].conj().T
                    for b_idx in range(3):
                        q_rb = q_sec_list[b_idx]
                        if q_rb.shape[1] == 0:
                            cross_overlaps[(a_idx, b_idx)] = np.zeros((ew_r.size, 0), dtype=np.complex128)
                        else:
                            ov_q = mq_a_dag @ q_rb
                            cross_overlaps[(a_idx, b_idx)] = u_r.T @ ov_q @ u_sec_list[b_idx]

            sample_records.append(
                {
                    "empty": ew_r.size == 0,
                    "norm_r": norm_r,
                    "ew_r": ew_r,
                    "u0_r": u0_r,
                    "w_r_trace": w_r_trace,
                    "m_diag_trace": m_diag_trace,
                    "sec_krylov": sec_krylov,
                    "cross_overlaps": cross_overlaps,
                }
            )

            if is_top and math.isfinite(e_min_global):
                # Publish lightweight provisional running U/C/S estimate after each stochastic sample
                z_run = np.zeros(n_t, dtype=np.float64)
                e1_run = np.zeros(n_t, dtype=np.float64)
                e2_run = np.zeros(n_t, dtype=np.float64)
                if k_def > 0:
                    ew_p_tmp = np.maximum(0.0, ew_low - e_min_global)
                    bp_tmp = np.exp(-betas[:, None] * ew_p_tmp[None, :])
                    z_run += np.sum(bp_tmp, axis=1)
                    e1_run += np.sum(bp_tmp * ew_p_tmp[None, :], axis=1)
                    e2_run += np.sum(bp_tmp * (ew_p_tmp * ew_p_tmp)[None, :], axis=1)
                n_rec = len(sample_records)
                for rec_p in sample_records:
                    if not rec_p["empty"]:
                        ew_tmp = np.maximum(0.0, rec_p["ew_r"] - e_min_global)
                        wb_tmp = np.exp(-betas[:, None] * ew_tmp[None, :]) * rec_p["w_r_trace"][None, :]
                        z_run += np.sum(wb_tmp, axis=1) / float(n_rec)
                        e1_run += np.sum(wb_tmp * ew_tmp[None, :], axis=1) / float(n_rec)
                        e2_run += np.sum(wb_tmp * (ew_tmp * ew_tmp)[None, :], axis=1) / float(n_rec)
                z_safe = np.maximum(z_run, 1.0e-300)
                er_m = e1_run / z_safe
                vr_m = np.maximum(0.0, (e2_run / z_safe) - er_m * er_m)
                u_prov = (e_min_global + er_m) / float(n_sites)
                c_prov = (R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * vr_m)
                s_prov = (R_GAS_J_PER_MOL_K / float(n_sites)) * (np.log(z_safe) + betas * er_m)
                run_node.publish_python_finite_temperature(
                    phase=f"ftlm_sample_{s_idx + 1}_of_{r_samples}",
                    completed_units=s_idx + 1,
                    total_units=r_samples,
                    state_label="sampling",
                    u_per_site_meV=u_prov,
                    c_J_mol_K=c_prov,
                    s_J_mol_K=s_prov,
                    sample_count=np.full(n_t, s_idx + 1, dtype=np.int32),
                    backend="python",
                )

        # Pass 1b: Deterministic `P` (`P-P` + `P-Q` + `Q-P`) contribution shifted by `e_min_global`
        # Layout per T: [Z, E1_rel_Z, E2_rel_Z, Mx_Z, My_Z, Mz_Z, K_00..K_22 (9)] (un-divided full traces!)
        det_arr = np.zeros((n_t, 15), dtype=np.float64)
        if k_def > 0:
            ew_p_rel = np.maximum(0.0, ew_low - e_min_global)
            boltz_p = np.exp(-betas[:, None] * ew_p_rel[None, :])
            det_arr[:, 0] = np.sum(boltz_p, axis=1)
            det_arr[:, 1] = np.sum(boltz_p * ew_p_rel[None, :], axis=1)
            det_arr[:, 2] = np.sum(boltz_p * (ew_p_rel * ew_p_rel)[None, :], axis=1)

            mp_vecs = [
                np.column_stack([m_mvs[a](v_low[:, n]) for n in range(k_def)])
                for a in range(3)
            ]  # each (dim x K)
            m_pp = [v_low.conj().T @ mp_vecs[a] for a in range(3)]  # each (K x K)
            for a in range(3):
                m_pp_diag = np.real(np.diag(m_pp[a]))
                det_arr[:, 3 + a] = np.sum(boltz_p * m_pp_diag[None, :], axis=1)

            if compute_susceptibility:
                # 1) Exact P-P Kubo block
                e_min_pp = np.minimum(ew_p_rel[:, None], ew_p_rel[None, :])
                abs_de_pp = np.abs(ew_p_rel[None, :] - ew_p_rel[:, None])
                s_pp = np.empty((3, 3, k_def, k_def), dtype=np.float64)
                for a in range(3):
                    for b in range(a, 3):
                        prod = np.real(m_pp[a] * m_pp[b].T)
                        s_pp[a, b] = prod
                        s_pp[b, a] = prod
                k_det_ten = np.zeros((n_t, 3, 3), dtype=np.float64)
                for t_i, beta_val in enumerate(betas):
                    kern_pp = np.exp(-beta_val * e_min_pp) * beta_val * _expm1c(-beta_val * abs_de_pp)
                    k_det_ten[t_i] += np.einsum("nm,abnm->ab", kern_pp, s_pp)

                # 2) Deterministic P-Q + Q-P Kubo cross-block (exact T -> 0 Van Vleck susceptibility!)
                i_pq = np.zeros((n_t, 3, 3), dtype=np.float64)
                for n_idx in range(k_def):
                    stm_check_stopped()
                    en_rel = float(ew_p_rel[n_idx])
                    for b_idx in range(3):
                        v_nb_q = _proj_q(mp_vecs[b_idx][:, n_idx])
                        norm_nb, ew_nb_raw, q_nb, u_nb = _lanczos_ritz_decomposition(
                            h_mv, v_nb_q, m_kry, v_deflate=v_def_opt
                        )
                        if ew_nb_raw.size == 0 or norm_nb <= 1.0e-14:
                            continue
                        ew_nb_rel = np.maximum(0.0, ew_nb_raw - e_min_global)
                        u0_nb = u_nb[0, :]
                        e_min_pq = np.minimum(en_rel, ew_nb_rel)
                        abs_de_pq = np.abs(ew_nb_rel - en_rel)

                        # <Psi_n | M_a | tilde_phi_k> * <tilde_phi_k | Q M_b | Psi_n>
                        # = ((M_a |Psi_n>)^dag @ Q_nb @ U_nb)[k] * (norm_nb * u0_nb[k])
                        w_pq_a = []
                        for a_idx in range(3):
                            ov_a = (mp_vecs[a_idx][:, n_idx].conj().T @ q_nb) @ u_nb
                            w_pq_a.append(norm_nb * u0_nb * np.real(ov_a))
                        for t_i, beta_val in enumerate(betas):
                            kern_pq = (
                                np.exp(-beta_val * e_min_pq)
                                * beta_val
                                * _expm1c(-beta_val * abs_de_pq)
                            )
                            for a_idx in range(3):
                                i_pq[t_i, a_idx, b_idx] += float(np.sum(kern_pq * w_pq_a[a_idx]))

                k_det_ten += i_pq + np.swapaxes(i_pq, 1, 2)
                det_arr[:, 6:15] = k_det_ten.reshape(n_t, 9)

        # Pass 2: combine deterministic `P` trace with per-sample stochastic `Q-Q` trace at every T
        packed_samples: List[np.ndarray] = []

        for rec in sample_records:
            stm_check_stopped()
            arr = det_arr.copy()
            if not rec["empty"]:
                ew_rel = np.maximum(0.0, rec["ew_r"] - e_min_global)
                w_rt = rec["w_r_trace"]
                m_dt = rec["m_diag_trace"]

                boltz = np.exp(-betas[:, None] * ew_rel[None, :])
                wb = boltz * w_rt[None, :]
                arr[:, 0] += np.sum(wb, axis=1)
                arr[:, 1] += np.sum(wb * ew_rel[None, :], axis=1)
                arr[:, 2] += np.sum(wb * (ew_rel * ew_rel)[None, :], axis=1)
                for a in range(3):
                    arr[:, 3 + a] += np.sum(boltz * m_dt[a][None, :], axis=1)

                if compute_susceptibility:
                    norm_r = rec["norm_r"]
                    u0_r = rec["u0_r"]
                    sec_k = rec["sec_krylov"]
                    cross_ov = rec["cross_overlaps"]

                    for b_idx in range(3):
                        norm_rb, ew_rb_raw, u0_rb = sec_k[b_idx]
                        if ew_rb_raw.size == 0 or norm_rb <= 1.0e-14:
                            continue
                        ew_rb_rel = np.maximum(0.0, ew_rb_raw - e_min_global)
                        # Un-divided trace amplitude <r_Q | phi_j> * <tilde_phi_{k,b} | r_{Q,b}> = norm_r * norm_rb * outer(u0_r, u0_rb)
                        amp_jk = (norm_r * norm_rb) * np.outer(u0_r, u0_rb)
                        e_min_jk = np.minimum(ew_rel[:, None], ew_rb_rel[None, :])
                        abs_de_jk = np.abs(ew_rel[:, None] - ew_rb_rel[None, :])

                        w_ab_mats = [
                            amp_jk * np.real(cross_ov[(a_idx, b_idx)]) for a_idx in range(3)
                        ]
                        for t_i, beta_val in enumerate(betas):
                            kern_jk = (
                                np.exp(-beta_val * e_min_jk)
                                * beta_val
                                * _expm1c(-beta_val * abs_de_jk)
                            )
                            for a_idx in range(3):
                                arr[t_i, 6 + 3 * a_idx + b_idx] += float(
                                    np.sum(kern_jk * w_ab_mats[a_idx])
                                )

            packed_samples.append(arr)

        # Pass 3: Nonlinear physical observable estimator + Leave-One-Out Jackknife 1-sigma error bars
        def _estimate_obs(mean_arr: np.ndarray) -> np.ndarray:
            out_o = np.zeros((n_t, 16), dtype=np.float64)
            z_tot = np.maximum(mean_arr[:, 0], 1.0e-300)
            e_rel_mean = mean_arr[:, 1] / z_tot
            e2_rel_mean = mean_arr[:, 2] / z_tot
            var_e = np.maximum(0.0, e2_rel_mean - e_rel_mean * e_rel_mean)

            out_o[:, 0] = (e_min_global + e_rel_mean) / float(n_sites)
            out_o[:, 1] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (betas * betas * var_e)
            # Total partition function Z = z_tot * exp(-beta * e_min_global) => ln Z + beta <E> = ln(z_tot) + beta * e_rel_mean
            out_o[:, 2] = (R_GAS_J_PER_MOL_K / float(n_sites)) * (
                np.log(z_tot) + betas * e_rel_mean
            )

            m_tot_exp = mean_arr[:, 3:6] / z_tot[:, None]
            out_o[:, 3:6] = (m_tot_exp / float(n_sites)) + mu_vv_per_site[None, :]

            if compute_susceptibility:
                k_raw = (mean_arr[:, 6:15] / z_tot[:, None]).reshape(n_t, 3, 3)
                disc = betas[:, None, None] * (m_tot_exp[:, :, None] * m_tot_exp[:, None, :])
                chi_ion_s = (k_raw - disc) / float(n_sites)
                chi_sym = 0.5 * (chi_ion_s + np.swapaxes(chi_ion_s, 1, 2))
                chi_m = CHI_ION_MEV_TO_EMU_PER_MOL * chi_sym + vv_molar[None, :, :]
                out_o[:, 6:15] = chi_m.reshape(n_t, 9)
                out_o[:, 15] = (chi_m[:, 0, 0] + chi_m[:, 1, 1] + chi_m[:, 2, 2]) / 3.0
            else:
                out_o[:, 6:16] = np.nan
            return out_o

        obs_est, obs_err = _jackknife_mean_and_se(packed_samples, _estimate_obs)
        if not compute_susceptibility:
            obs_est[:, 6:16] = np.nan
            obs_err[:, 6:16] = np.nan

        res_ftlm = FTLMResult(
            method_used="ftlm",
            hilbert_dim=dim,
            num_sites=n_sites,
            n_samples=r_samples,
            n_krylov=min(m_kry, dim),
            temperatures_K=temps,
            internal_energy_per_site_meV=obs_est[:, 0],
            internal_energy_err_meV=obs_err[:, 0],
            specific_heat_J_per_mol_K=obs_est[:, 1],
            specific_heat_err_J_per_mol_K=obs_err[:, 1],
            entropy_J_per_mol_K=obs_est[:, 2],
            entropy_err_J_per_mol_K=obs_err[:, 2],
            magnetization_per_site_muB=obs_est[:, 3:6],
            magnetization_err_muB=obs_err[:, 3:6],
            chi_kubo_tensor_emu_per_mol=obs_est[:, 6:15].reshape(n_t, 3, 3),
            chi_kubo_tensor_err_emu_per_mol=obs_err[:, 6:15].reshape(n_t, 3, 3),
            chi_iso_emu_per_mol=obs_est[:, 15],
            chi_iso_err_emu_per_mol=obs_err[:, 15],
            van_vleck_chi_added_emu_per_mol=vv_molar,
        )
        if is_top:
            run_node.publish_python_finite_temperature(
                phase="completed",
                completed_units=r_samples,
                total_units=r_samples,
                state_label="done",
                u_per_site_meV=obs_est[:, 0],
                c_J_mol_K=obs_est[:, 1],
                s_J_mol_K=obs_est[:, 2],
                chi_iso_emu_mol=(obs_est[:, 15] if compute_susceptibility else None),
                sample_count=np.full(n_t, r_samples, dtype=np.int32),
                backend="python",
            )
            run_node.mark_completed(certificate_issued=False)
        return res_ftlm
