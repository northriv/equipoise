# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Automatic Symmetry Discovery, Irrep Block Reduction & Selection-Rule Finite-T / Dynamical Solvers
(`equipoise.symmetry`)
=================================================================================================

Implements a zero-external-dependency (`stdlib + numpy`) three-layer symmetry pipeline connecting
arbitrary lattice and first-principles (`QE` / `Wannier90` / `TB2J` / `GIPAW`) Hamiltonians directly
to block-reduced ground-state, finite-temperature, and selection-rule-accelerated dynamical response
(`S_{\alpha\beta}(q, \omega; T)`, Kubo `\chi_{\alpha\beta}(T)`, Moriya NMR `1/T_1(T)`, and INS):

1. **Layer 1 — `SymmetryDiscovery` (`discover_symmetries`)**:
   - **Never guesses symmetries from crystal geometry alone**: every candidate internal, spatial, or
     spin-orbit-coupled generator is deterministically verified against the full Hamiltonian (`||[H, G]|| <= tol`
     or `||U_g H U_g^\dagger - H|| <= tol`).
   - **Continuous spin-rotation Lie algebra**: evaluates exact deduplicated Pauli commutators
     `C_\alpha = i [H, S_{tot}^\alpha]` (`\alpha \in \{x, y, z\}`) to detect full `SU(2)` or tilted-axis
     `U(1)_{\hat{n}}` (`\hat{n} \in S^2` at arbitrary crystal orientation) and constructs the exact
     right-handed alignment frame `R_{align} \in SO(3)` (`R_{align} e_z = \hat{n}`).
   - **Term-wise GF(2) Pauli centralizer search (`termwise_pauli_z2_generators`)**: extracts candidate
     Pauli strings commuting with every term of `H` (`[P_a, Q] = 0 \forall a`, a sufficient condition
     for `[H, Q] = 0`), prioritizes low Hamming weight / geometric locality (e.g. Kitaev `W_p` or
     Toric `A_v, B_p` before global parities), selects a mutually commuting GF(2)-independent subset,
     and verifies `||[H, Q]||_{HS} <= tol` explicitly.
   - **Spatial translations, point groups & coupled spin-space groups**: tests axial-vector spin
     rotations `R_g = (\det O_g) O_g \in SO(3)` (`R_{\mathcal{I}} = +I_3`, enforcing Moriya's rules on
     `\mathbf{D}_{ij}`) alongside general spin-orbit-coupled `(pi_g, R_g)` pairs (`J_{g(i)g(j)} = R_g J_{ij} R_g^T`),
     and explicitly audits commutativity with any active `U(1)_{\hat{n}}` axis (`R_g \hat{n} = +\hat{n}`
     stabilizer subgroup vs `R_g \hat{n} = -\hat{n}` sector-reversing operations).
   - **Antiunitary time-reversal (`\Theta H \Theta^{-1} = H`)**: audited for Kramers degeneracy
     (`\Theta^2 = (-1)^N` for `S = 1/2`) and verified `\pm k` isospectral pairing without mixing
     antiunitary operators into unitary character projectors.

2. **Layer 2 — `IrrepDecomposition` (`build_irrep_decomposition`)**:
   - Staged, runtime-verified unitary block reduction `H = \bigoplus_\lambda d_\lambda H_\lambda`:
     (a) aligned `U(1)_{\hat{n}}` / canonical fermion `(N_\uparrow, N_\downarrow)` / `Z_2` parities,
     (b) Abelian lattice translation Bloch orbits (`k`),
     (c) little-group irreps `G_k \subseteq G_{stab}(\hat{n})` audited at runtime for non-projective
         linear closure (`\max_{g_1, g_2} ||\rho_k(g_1)\rho_k(g_2) - \rho_k(g_1 g_2)|| < 10^{-9}`),
         character orthogonality, projector idempotency, and zero Hamiltonian leakage — falling back
         deterministically to a verified commuting cyclic generator whenever projective/non-symmorphic
         factor systems (`\omega_k(g_1, g_2) \neq 1`) or numerical degeneracies appear,
     (d) adaptive `SU(2)` highest-weight (`M = S`, `\ker S_{tot}^+`) multiplet blocks (`d_S = 2S + 1`)
         governed by actual sector dimension (`max_su2_sector_dim`).
   - Emits a complete **`SymmetryReductionCertificate`** distinguishing Hilbert-space block compression
     `R_{dim} = \dim H_{orig} / \max_\lambda \dim H_\lambda` from measured wall-clock speedup
     `R_{time} = t_{unreduced} / t_{reduced}`.

3. **Layer 3 — `SymmetryReducedSolver`**:
   - Ground-state spectroscopy (`solve_ground_state`), overflow-safe `log-sum-exp` thermodynamics &
     `[H, \mathcal{M}_\alpha] \neq 0`-safe Kubo `\chi_{\alpha\beta}(T)` (`solve_thermodynamics`), and
     selection-rule-filtered `3 \times 3` `S_{\alpha\beta}(q, \omega; T)` / Moriya NMR `1/T_1(T)` /
     unpolarized INS cross-sections (`solve_dynamical_correlations`) leveraging momentum conservation
     `k' = (k + q) \bmod G` and Wigner-Eckart spin selection rules (`\Delta S \in \{0, \pm 1\}, 0 \not\to 0`
     under `SU(2)`, `\Delta(2 S^{z'}) \in \{0, \pm 2\}` under `U(1)_{\hat{n}}`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import PauliSumTable
from .jkgamma import CRYST_TO_CUBIC_MATRIX, JKGammaJ3Honeycomb, deduplicate_pauli_terms
from .lab import (
    SolverRefusalError,
    SpinModelSpec,
    _electron_spin_pauli_terms,
    build_pauli_hamiltonian,
    check_fermion_time_reversal,
    pauli_commutator_table,
)
from .lattice_graph import CrystalSpinGraph, FermionGraphModel
from .resonance import nv_stray_field_t1_rate
from .sectors import _resolve_energy_scale_mev, _resolve_g_And_vv, _spec_in_user_site_order
from .single_ion import spin_matrices
from .stm import scoped_solver_run, stm_check_stopped
from .thermo_dynamics import (
    FiniteTDynamicsResult,
    _compute_si_moriya_nmr_t1,
    _extract_lattice_geometry,
    _resolve_component_indices,
    _wightman_tensor_time_to_frequency_spectra,
    _wightman_time_to_frequency_spectra,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    KB_MEV_PER_K,
    R_GAS_J_PER_MOL_K,
    energy_to_mev,
)

_SYMMETRY_CPP_MOD: Any = None
_SYMMETRY_CPP_CHECKED: bool = False


def _try_load_symmetry_cpp() -> Any:
    global _SYMMETRY_CPP_MOD, _SYMMETRY_CPP_CHECKED
    if not _SYMMETRY_CPP_CHECKED:
        _SYMMETRY_CPP_CHECKED = True
        try:
            import equipoise_cpp as _m  # type: ignore[import-not-found]

            if hasattr(_m, "compute_symmetry_dynamical_gt_cpp"):
                _SYMMETRY_CPP_MOD = _m
        except Exception:
            _SYMMETRY_CPP_MOD = None
    return _SYMMETRY_CPP_MOD


# ============================================================================
# 0. Fundamental SO(3) / SU(2) & Pauli Algebraic Primitives
# ============================================================================

_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI_VEC = (_PAULI_X, _PAULI_Y, _PAULI_Z)


def _align_axis_to_z_so3(axis: Sequence[float]) -> np.ndarray:
    """
    Constructs a deterministic right-handed `R_align in SO(3)` such that `R_align @ [0, 0, 1] == n_hat`.
    In the aligned spin basis `S_orig = R_align @ S_new`, `n_hat . S_orig == S_new^z`!
    """
    n = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm <= 1.0e-15:
        return np.eye(3, dtype=np.float64)
    n = n / norm
    if float(np.linalg.norm(n - np.array([0.0, 0.0, 1.0]))) <= 1.0e-13:
        return np.eye(3, dtype=np.float64)
    if float(np.linalg.norm(n - np.array([0.0, 0.0, -1.0]))) <= 1.0e-13:
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(n[0])) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, n)) * n
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(n, e1)
    e2 /= float(np.linalg.norm(e2))
    r_mat = np.column_stack([e1, e2, n])
    if float(np.linalg.det(r_mat)) < 0.0:
        r_mat[:, 0] *= -1.0
    return r_mat


def _so3_to_su2_spin_half(r_so3: np.ndarray) -> np.ndarray:
    """
    Maps `R in SO(3)` to `u(R) in SU(2)` satisfying `u(R)^dag sigma^a u(R) = sum_b R_{ab} sigma^b`
    (equivalently `u(R) sigma^a u(R)^dag = sum_b (R^T)_{ab} sigma^b`).
    """
    r = np.asarray(r_so3, dtype=np.float64).reshape(3, 3)
    if float(np.max(np.abs(r - np.eye(3)))) <= 1.0e-13:
        return np.eye(2, dtype=np.complex128)
    cos_t = max(-1.0, min(1.0, 0.5 * (float(np.trace(r)) - 1.0)))
    theta = math.acos(cos_t)
    if theta <= 1.0e-12:
        return np.eye(2, dtype=np.complex128)
    if math.pi - theta > 1.0e-5:
        s2 = 2.0 * math.sin(theta)
        axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64) / s2
        n_norm = float(np.linalg.norm(axis))
        axis = axis / max(n_norm, 1.0e-15)
    else:
        # Stable 180-degree rotation axis extraction from symmetric (R + I) / 2 ~ k k^T
        sym = 0.5 * (r + r.T)
        vals, vecs = np.linalg.eigh(sym)
        axis = np.real(vecs[:, int(np.argmax(vals))]).astype(np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1.0e-15)
        # Disambiguate sign when theta < pi slightly
        skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)
        if float(np.dot(axis, skew)) < 0.0:
            axis = -axis

    half = 0.5 * theta
    n_dot_sigma = axis[0] * _PAULI_X + axis[1] * _PAULI_Y + axis[2] * _PAULI_Z
    u = math.cos(half) * np.eye(2, dtype=np.complex128) - 1.0j * math.sin(half) * n_dot_sigma
    # Deterministic runtime verification of defining identity u^dag sigma^a u == sum_b R_{ab} sigma^b
    r_check = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        op = u.conj().T @ _PAULI_VEC[a] @ u
        for b in range(3):
            r_check[a, b] = 0.5 * float(np.real(np.trace(_PAULI_VEC[b] @ op)))
    if float(np.max(np.abs(r_check - r))) > 1.0e-7:
        # Opposite sign of pi-axis if needed (though at theta=pi both +axis and -axis give identical R)
        u_alt = math.cos(half) * np.eye(2, dtype=np.complex128) + 1.0j * math.sin(half) * n_dot_sigma
        for a in range(3):
            op = u_alt.conj().T @ _PAULI_VEC[a] @ u_alt
            for b in range(3):
                r_check[a, b] = 0.5 * float(np.real(np.trace(_PAULI_VEC[b] @ op)))
        if float(np.max(np.abs(r_check - r))) < 1.0e-7:
            u = u_alt
    return u


def _transform_pauli_table_by_perm_and_so3(
    h_tab: PauliSumTable,
    *,
    site_perm: Sequence[int] | None = None,
    r_so3: np.ndarray | None = None,
    mode: str = "active_conjugation",
    weight_scale: float = 1.0,
) -> Dict[Tuple[bytes, bytes], float]:
    """
    Applies a site permutation and uniform spin rotation `R in SO(3)` to a real `PauliSumTable`
    and returns a deduplicated dictionary `{(x_bytes, z_bytes): real_coeff}`:

    - `mode == "active_conjugation"` evaluates `U_g H U_g^dag` where `U_g = u(R)^{otimes N} U_pi`,
      replacing `sigma_j^a -> sum_b (R^T)_{ab} sigma_{pi(j)}^b` (`= sum_b R_{ba} sigma_{pi(j)}^b`).
    - `mode == "frame_alignment"` evaluates `W(R)^dag H W(R)` (`S_orig = R S_new`),
      replacing `sigma_j^a -> sum_b R_{ab} sigma_j^b`.
    """
    n_q = int(h_tab.num_qubits)
    perm = list(range(n_q)) if site_perm is None else [int(p) for p in site_perm]
    if r_so3 is None:
        mat = np.eye(3, dtype=np.float64)
    else:
        r_m = np.asarray(r_so3, dtype=np.float64).reshape(3, 3)
        mat = r_m.T if mode == "active_conjugation" else r_m

    is_ident_r = float(np.max(np.abs(mat - np.eye(3)))) <= 1.0e-14
    sw = float(weight_scale) * h_tab.signed_weights()
    out: Dict[Tuple[bytes, bytes], float] = {}

    # Map (x_bit, z_bit) <-> axis index 0=X(1,0), 1=Y(1,1), 2=Z(0,1)
    xz_to_ax = {(1, 0): 0, (1, 1): 1, (0, 1): 2}
    ax_to_xz = ((1, 0), (1, 1), (0, 1))

    for m_i in range(h_tab.num_terms):
        w0 = float(sw[m_i])
        if abs(w0) <= 1.0e-15:
            continue
        xb = h_tab.x_bits[m_i]
        zb = h_tab.z_bits[m_i]
        supp = [q for q in range(n_q) if (int(xb[q]) != 0 or int(zb[q]) != 0)]
        if not supp:
            key0 = (bytes(n_q), bytes(n_q))
            out[key0] = out.get(key0, 0.0) + w0
            continue
        if is_ident_r:
            xn = bytearray(n_q)
            zn = bytearray(n_q)
            for q in supp:
                qp = perm[q]
                xn[qp] = int(xb[q])
                zn[qp] = int(zb[q])
            k_b = (bytes(xn), bytes(zn))
            out[k_b] = out.get(k_b, 0.0) + w0
            continue

        # Expand product over active sites (weight is typically 1..4)
        branches: List[Tuple[float, List[Tuple[int, int, int]]]] = [(w0, [])]
        for q in supp:
            ax_old = xz_to_ax[(int(xb[q]), int(zb[q]))]
            qp = perm[q]
            next_b: List[Tuple[float, List[Tuple[int, int, int]]]] = []
            for coeff_cur, ops_cur in branches:
                for ax_new in range(3):
                    f_val = float(mat[ax_old, ax_new])
                    if abs(f_val) > 1.0e-15:
                        x_bit, z_bit = ax_to_xz[ax_new]
                        next_b.append((coeff_cur * f_val, ops_cur + [(qp, x_bit, z_bit)]))
            branches = next_b
        for coeff_f, ops_f in branches:
            if abs(coeff_f) <= 1.0e-15:
                continue
            xn = bytearray(n_q)
            zn = bytearray(n_q)
            for qp, xb_i, zb_i in ops_f:
                xn[qp] = xb_i
                zn[qp] = zb_i
            k_b = (bytes(xn), bytes(zn))
            out[k_b] = out.get(k_b, 0.0) + coeff_f
    return out


def _pauli_dict_to_table(num_qubits: int, terms_dict: Mapping[Tuple[bytes, bytes], float]) -> PauliSumTable:
    axes_map = {(1, 0): "x", (1, 1): "y", (0, 1): "z"}
    terms: List[Tuple[float, List[Tuple[int, str]]]] = []
    for (xb_bytes, zb_bytes), coeff in terms_dict.items():
        if abs(float(coeff)) <= 1.0e-15:
            continue
        ops: List[Tuple[int, str]] = []
        for q in range(num_qubits):
            xb_q, zb_q = xb_bytes[q], zb_bytes[q]
            if xb_q or zb_q:
                ops.append((q, axes_map[(xb_q, zb_q)]))
        terms.append((float(coeff), ops))
    if not terms:
        return PauliSumTable.from_terms(num_qubits, [])
    return deduplicate_pauli_terms(num_qubits, terms)


def _pauli_conjugation_diff_norm(
    base_dict: Mapping[Tuple[bytes, bytes], float],
    conj_dict: Mapping[Tuple[bytes, bytes], float],
) -> float:
    """Computes `||U_g H U_g^dag - H||_HS / sqrt(2^N)` (exact L2 norm over orthonormal Pauli coefficients)."""
    keys = set(base_dict.keys()) | set(conj_dict.keys())
    sq = 0.0
    for k in keys:
        d = float(conj_dict.get(k, 0.0) - base_dict.get(k, 0.0))
        sq += d * d
    return math.sqrt(sq)


def _permutation_order(perm: Sequence[int], max_order: int = 256) -> int:
    n = len(perm)
    cur = list(perm)
    ident = list(range(n))
    for k in range(1, max_order + 1):
        if cur == ident:
            return k
        cur = [perm[c] for c in cur]
    return max_order


def _matrix_order(mat: np.ndarray, tol: float = 1.0e-7, max_order: int = 96) -> int:
    ident = np.eye(mat.shape[0], dtype=mat.dtype)
    cur = mat.copy()
    for k in range(1, max_order + 1):
        if float(np.max(np.abs(cur - ident))) <= tol:
            return k
        cur = cur @ mat
    return max_order


# ============================================================================
# 1. Data Classes: Discovery Report, Reduction Certificate & Irrep Blocks
# ============================================================================


@dataclass
class SymmetryGenerator:
    """Verified symmetry generator commuting with the Hamiltonian (`||U_g H U_g^dag - H|| <= tol`)."""

    name: str
    kind: str  # "translation", "point_group", "spin_space_group", "pauli_z2", "internal_discrete"
    site_permutation: Tuple[int, ...] | None
    spatial_orthogonal_O3: np.ndarray | None
    spin_rotation_SO3: np.ndarray | None
    is_improper_spatial: bool
    preserves_u1_axis: bool
    reverses_u1_axis: bool
    order: int
    commutator_residual_meV: float
    pauli_string: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "site_permutation": None if self.site_permutation is None else list(self.site_permutation),
            "is_improper_spatial": self.is_improper_spatial,
            "preserves_u1_axis": self.preserves_u1_axis,
            "reverses_u1_axis": self.reverses_u1_axis,
            "order": self.order,
            "commutator_residual_meV": self.commutator_residual_meV,
            "pauli_string": self.pauli_string,
            "spin_rotation_SO3": None if self.spin_rotation_SO3 is None else self.spin_rotation_SO3.tolist(),
        }


@dataclass
class SymmetryDiscoveryReport:
    """Complete algebraic & geometric symmetry audit of a many-body Hamiltonian."""

    model_family: str
    hilbert_kind: str  # "spin_half", "spin1", "fermion", "boson"
    num_sites: int
    local_dim: int
    total_hilbert_dim: int
    energy_unit: str
    continuous_spin_symmetry: str  # "SU(2)", "U(1)", "none"
    conserved_u1_axis: Tuple[float, float, float] | None
    u1_alignment_rotation_SO3: np.ndarray
    continuous_spin_commutator_singular_values_meV: Tuple[float, float, float]
    particle_number_symmetry: str  # "U(1)_up_x_U(1)_dn", "U(1)_N", "Z2_parity", "none"
    time_reversal_conserved: bool
    time_reversal_breaking_norm_meV: float
    kramers_sign: int  # +1 or -1 (-1 certifies exact >= 2-fold Kramers degeneracy)
    translation_periods: Tuple[int, ...]
    translation_group_order: int
    point_or_spin_space_group_order: int
    u1_stabilizer_spatial_group_order: int
    has_u1_axis_reversing_symmetry: bool
    termwise_pauli_z2_generators: List[Dict[str, Any]]
    moriya_centrosymmetric_dm_audit: List[Dict[str, Any]]
    generators: List[SymmetryGenerator]
    notes: List[str] = field(default_factory=list)
    # Fermion graph models: groups of orbitals (indices in the order the model was defined in) that no
    # hopping or pair hopping connects. With more than one group the electron number of each is conserved.
    charge_components: List[List[int]] = field(default_factory=list)

    @property
    def summary_tags(self) -> List[str]:
        tags: List[str] = []
        if self.continuous_spin_symmetry == "SU(2)":
            tags.append("SU(2)_spin")
        elif self.continuous_spin_symmetry == "U(1)" and self.conserved_u1_axis is not None:
            ax = self.conserved_u1_axis
            if abs(abs(ax[2]) - 1.0) < 1.0e-8:
                tags.append("U(1)_Sz")
            else:
                tags.append(f"U(1)_tilted({ax[0]:+.3f},{ax[1]:+.3f},{ax[2]:+.3f})")
        if self.particle_number_symmetry != "none":
            tags.append(self.particle_number_symmetry)
        if self.translation_group_order > 1:
            tags.append(f"Translation({'x'.join(str(x) for x in self.translation_periods)},|T|={self.translation_group_order})")
        pt_factor = max(1, self.point_or_spin_space_group_order // max(1, self.translation_group_order))
        if pt_factor > 1:
            has_soc_rot = any(
                g.kind == "spin_space_group"
                and g.spin_rotation_SO3 is not None
                and float(np.max(np.abs(g.spin_rotation_SO3 - np.eye(3)))) > 1.0e-8
                for g in self.generators
            )
            tags.append(f"{'SpinSpacePointGroup' if has_soc_rot else 'PointGroup'}(order={pt_factor})")
        if self.termwise_pauli_z2_generators:
            tags.append(f"TermwisePauliZ2(rank={len(self.termwise_pauli_z2_generators)})")
        if len(self.charge_components) > 1:
            tags.append(f"ComponentCharges(U(1)^{len(self.charge_components)})")
        if self.time_reversal_conserved:
            tags.append("TimeReversal(Kramers=-1)" if self.kramers_sign < 0 else "TimeReversal(+1)")
        return tags

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_family": self.model_family,
            "hilbert_kind": self.hilbert_kind,
            "num_sites": self.num_sites,
            "local_dim": self.local_dim,
            "total_hilbert_dim": self.total_hilbert_dim,
            "energy_unit": self.energy_unit,
            "summary_tags": self.summary_tags,
            "continuous_spin_symmetry": self.continuous_spin_symmetry,
            "conserved_u1_axis": None if self.conserved_u1_axis is None else list(self.conserved_u1_axis),
            "u1_alignment_rotation_SO3": self.u1_alignment_rotation_SO3.tolist(),
            "continuous_spin_commutator_singular_values_meV": list(self.continuous_spin_commutator_singular_values_meV),
            "particle_number_symmetry": self.particle_number_symmetry,
            "time_reversal_conserved": self.time_reversal_conserved,
            "time_reversal_breaking_norm_meV": self.time_reversal_breaking_norm_meV,
            "kramers_sign": self.kramers_sign,
            "translation_periods": list(self.translation_periods),
            "translation_group_order": self.translation_group_order,
            "point_or_spin_space_group_order": self.point_or_spin_space_group_order,
            "u1_stabilizer_spatial_group_order": self.u1_stabilizer_spatial_group_order,
            "has_u1_axis_reversing_symmetry": self.has_u1_axis_reversing_symmetry,
            "termwise_pauli_z2_generators": self.termwise_pauli_z2_generators,
            "moriya_centrosymmetric_dm_audit": self.moriya_centrosymmetric_dm_audit,
            "generators": [g.to_dict() for g in self.generators],
            "notes": list(self.notes),
            "charge_components": [list(c) for c in self.charge_components],
        }


@dataclass
class SymmetryReductionCertificate:
    """
    Machine-checked audit record distinguishing algebraic block exactness (`spectral_residual`,
    `max_block_leakage_meV`), Hilbert-space compression (`R_dim`), and empirical runtime speedup (`R_time`).
    """

    detected_symmetries: List[str]
    verified_generators: List[Dict[str, Any]]
    irrep_dimensions: Dict[str, int]
    block_dimensions: List[int]
    num_blocks: int
    original_hilbert_dim: int
    largest_block: int
    weighted_dimension_sum: int
    dimension_sum_verified: bool
    dimension_reduction_ratio: float  # R_dim = dim(H_orig) / max_lambda dim(H_lambda)
    wall_time_speedup_ratio: float | None  # R_time = t_unreduced / t_reduced (measured when benchmarked)
    basis_build_seconds: float
    solver_seconds: float
    peak_memory_bytes: int
    max_generator_commutator_meV: float
    max_block_leakage_meV: float
    spectral_residual: float | None = None
    observable_residual: float | None = None
    representation_scope: str = "exact_unitary_irrep_blocks"
    fallback_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected_symmetries": list(self.detected_symmetries),
            "verified_generators": list(self.verified_generators),
            "irrep_dimensions": dict(self.irrep_dimensions),
            "block_dimensions": list(self.block_dimensions),
            "num_blocks": self.num_blocks,
            "original_hilbert_dim": self.original_hilbert_dim,
            "largest_block": self.largest_block,
            "weighted_dimension_sum": self.weighted_dimension_sum,
            "dimension_sum_verified": self.dimension_sum_verified,
            "dimension_reduction_ratio": self.dimension_reduction_ratio,
            "wall_time_speedup_ratio": self.wall_time_speedup_ratio,
            "basis_build_seconds": round(self.basis_build_seconds, 6),
            "solver_seconds": round(self.solver_seconds, 6),
            "peak_memory_bytes": int(self.peak_memory_bytes),
            "max_generator_commutator_meV": self.max_generator_commutator_meV,
            "max_block_leakage_meV": self.max_block_leakage_meV,
            "spectral_residual": self.spectral_residual,
            "observable_residual": self.observable_residual,
            "representation_scope": self.representation_scope,
            "fallback_notes": list(self.fallback_notes),
        }


@dataclass
class IrrepBlock:
    """Single symmetry-reduced block `H_lambda` with exact degeneracy multiplicity `degeneracy >= 1`."""

    index: int
    label: str
    dim: int
    degeneracy: int  # Total exact multiplicity (e.g. (2S+1) * d_irrep * d_paired_k * d_paired_sz)
    irrep_dim: int  # Spatial / spin-space irrep dimension d_irrep
    quantum_numbers: Dict[str, Any]
    h_dense_meV: np.ndarray  # (dim, dim) Hermitian float64 or complex128
    ambient_key: Any  # e.g. n_down integer for spin-1/2 U(1), or "full"
    isometry_in_ambient: np.ndarray  # (D_ambient, dim) orthonormal basis columns


@dataclass
class IrrepDecomposition:
    """Verified unitary block-diagonal decomposition `H = (+)_b degeneracy_b * H_b`."""

    discovery: SymmetryDiscoveryReport
    blocks: Tuple[IrrepBlock, ...]
    certificate: SymmetryReductionCertificate
    mode: str  # "thermodynamics" (with +/-k, +/-Sz, partner folding) or "dynamics" (all k, Sz, partner rows active)
    uses_su2_highest_weight: bool
    ambient_bases: Dict[Any, np.ndarray]  # ambient_key -> integer computational basis array
    aligned_g_per_site: np.ndarray  # (N, 3, 3) g_i_global @ R_align
    van_vleck_chi_emu_per_mol: np.ndarray  # (3, 3) external VV (kept strictly separate from spin chi!)
    site_positions: np.ndarray  # (N, spatial_dim)
    bravais_vectors: np.ndarray | None  # (D_lat, spatial_dim) when translation group active
    translation_periods: Tuple[int, ...]
    translation_perms: Tuple[Tuple[int, ...], ...]  # elementary shift permutations (tau_0, ...)
    energy_unit: str
    energy_scale_meV: float
    original_spec: SpinModelSpec


# ============================================================================
# 2. Layer 1: Automatic Symmetry Discovery Engine
# ============================================================================


def _extract_spin_half_bonds_and_fields(
    h_tab: PauliSumTable,
    energy_scale_meV: float = 1.0,
) -> Tuple[Dict[Tuple[int, int], np.ndarray], np.ndarray, bool]:
    """
    Reconstructs exact `3 x 3` bilinear exchange matrices `J_{uv}` (`S_u^T J_{uv} S_v` in `meV`, `u < v`),
    on-site Zeeman fields `h_i` (`-h_i . S_i` in `meV`), and `has_multispin_terms` from a `PauliSumTable`.
    """
    n = int(h_tab.num_qubits)
    sw = float(energy_scale_meV) * h_tab.signed_weights()
    xz_to_ax = {(1, 0): 0, (1, 1): 1, (0, 1): 2}
    bonds: Dict[Tuple[int, int], np.ndarray] = {}
    fields = np.zeros((n, 3), dtype=np.float64)
    has_multi = False

    for m_i in range(h_tab.num_terms):
        w = float(sw[m_i])
        if abs(w) <= 1.0e-15:
            continue
        xb = h_tab.x_bits[m_i]
        zb = h_tab.z_bits[m_i]
        supp = [q for q in range(n) if (int(xb[q]) != 0 or int(zb[q]) != 0)]
        if len(supp) == 0:
            continue
        if len(supp) == 1:
            q = supp[0]
            ax = xz_to_ax[(int(xb[q]), int(zb[q]))]
            # w * sigma_q^ax == 2 * w * S_q^ax == -h_q^ax * S_q^ax -> h_q^ax = -2 * w
            fields[q, ax] += -2.0 * w
        elif len(supp) == 2:
            u, v = supp[0], supp[1]
            au = xz_to_ax[(int(xb[u]), int(zb[u]))]
            av = xz_to_ax[(int(xb[v]), int(zb[v]))]
            key = (u, v) if u < v else (v, u)
            jm = bonds.get(key)
            if jm is None:
                jm = np.zeros((3, 3), dtype=np.float64)
                bonds[key] = jm
            # w * sigma_u^au sigma_v^av == 4 * w * S_u^au S_v^av
            if u < v:
                jm[au, av] += 4.0 * w
            else:
                jm[av, au] += 4.0 * w
        else:
            has_multi = True
    return bonds, fields, has_multi


def _discover_continuous_spin_symmetry_pauli(
    h_tab: PauliSumTable,
    energy_scale_meV: float,
    tol: float,
) -> Tuple[str, Tuple[float, float, float] | None, np.ndarray, Tuple[float, float, float]]:
    """
    Evaluates the exact deduplicated Pauli commutators `C_a = i [H, S_{tot}^a]` (`a in {x, y, z}`)
    and diagonalizes the `3 x 3` Gram matrix `G_{ab} = 2^{-N} Tr(C_a C_b)` to detect `SU(2)` or
    tilted-axis `U(1)_{n_hat}` conservation in polynomial time `O(num_terms * N)`.
    """
    sw = float(energy_scale_meV) * h_tab.signed_weights()
    # Commutator table: i [sigma_q^p, (1/2) sigma_q^a]:
    # [X, Y] = 2i Z -> i [X, 0.5 Y] = -Z; [Y, Z] = 2i X -> i [Y, 0.5 Z] = -X; [Z, X] = 2i Y -> i [Z, 0.5 X] = -Y
    xz_to_ax = {(1, 0): 0, (1, 1): 1, (0, 1): 2}
    ax_to_xz = ((1, 0), (1, 1), (0, 1))
    # Levi-Civita: i [sigma^p, 0.5 sigma^a] = -sum_c eps_{p,a,c} sigma^c
    levi = {
        (0, 1): (2, -1.0),
        (1, 0): (2, +1.0),
        (1, 2): (0, -1.0),
        (2, 1): (0, +1.0),
        (2, 0): (1, -1.0),
        (0, 2): (1, +1.0),
    }

    comm_maps: List[Dict[Tuple[bytes, bytes], float]] = [{}, {}, {}]
    n_q = int(h_tab.num_qubits)
    for m_i in range(h_tab.num_terms):
        w = float(sw[m_i])
        if abs(w) <= 1.0e-15:
            continue
        xb = h_tab.x_bits[m_i]
        zb = h_tab.z_bits[m_i]
        supp = [q for q in range(n_q) if (int(xb[q]) != 0 or int(zb[q]) != 0)]
        for q in supp:
            p_ax = xz_to_ax[(int(xb[q]), int(zb[q]))]
            for a_ax in range(3):
                if p_ax == a_ax:
                    continue
                c_ax, sgn = levi[(p_ax, a_ax)]
                xn = bytearray(xb.tobytes())
                zn = bytearray(zb.tobytes())
                xn[q], zn[q] = ax_to_xz[c_ax]
                key = (bytes(xn), bytes(zn))
                comm_maps[a_ax][key] = comm_maps[a_ax].get(key, 0.0) + (sgn * w)

    all_keys = list(set(comm_maps[0].keys()) | set(comm_maps[1].keys()) | set(comm_maps[2].keys()))
    if not all_keys:
        return "SU(2)", (0.0, 0.0, 1.0), np.eye(3, dtype=np.float64), (0.0, 0.0, 0.0)

    c_mat = np.zeros((len(all_keys), 3), dtype=np.float64)
    for a_ax in range(3):
        cmap = comm_maps[a_ax]
        for r_i, k in enumerate(all_keys):
            v = cmap.get(k, 0.0)
            if v != 0.0:
                c_mat[r_i, a_ax] = v

    # Singular values of C itself, not eigenvalues of the Gram matrix C^T C: squaring halves the
    # precision (a conserved axis then shows up as ~1e-8 * |H| of rounding noise, whose size depends
    # on the row order of `all_keys`, i.e. on the hash seed) and made U(1) detection flaky.
    if c_mat.shape[0] < 3:
        c_mat = np.vstack([c_mat, np.zeros((3 - c_mat.shape[0], 3), dtype=np.float64)])
    _, sing, vt = np.linalg.svd(c_mat, full_matrices=False)
    evecs = vt[::-1].T  # columns ordered by ascending singular value
    svals = tuple(float(x) for x in sing[::-1])

    if svals[2] <= float(tol):
        return "SU(2)", (0.0, 0.0, 1.0), np.eye(3, dtype=np.float64), svals
    if svals[0] <= float(tol) < svals[1]:
        n_vec = np.real(evecs[:, 0]).astype(np.float64)
        n_vec /= float(np.linalg.norm(n_vec))
        # Canonical sign: prefer n_z > 0, else n_x > 0, else n_y > 0
        if abs(float(n_vec[2])) > 1.0e-8:
            if n_vec[2] < 0.0:
                n_vec = -n_vec
        elif abs(float(n_vec[0])) > 1.0e-8:
            if n_vec[0] < 0.0:
                n_vec = -n_vec
        elif n_vec[1] < 0.0:
            n_vec = -n_vec
        if float(np.linalg.norm(n_vec - np.array([0.0, 0.0, 1.0]))) <= 1.0e-12:
            n_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r_align = _align_axis_to_z_so3(n_vec)
        return "U(1)", (float(n_vec[0]), float(n_vec[1]), float(n_vec[2])), r_align, svals
    return "none", None, np.eye(3, dtype=np.float64), svals


def _pauli_hamiltonian_commutator_norm(
    h_tab: PauliSumTable,
    x_q: np.ndarray,
    z_q: np.ndarray,
    energy_scale_meV: float,
) -> float:
    """
    Computes exact `||[H, Q]||_HS / sqrt(2^N)` [in `meV`] for a Hermitian Pauli string `Q = i^{x.z} X^x Z^z`,
    accounting for any cancellations across distinct terms of `H`!
    """
    n_q = int(h_tab.num_qubits)
    sw = float(energy_scale_meV) * h_tab.signed_weights()
    # Two Pauli strings P_m = (xm, zm) and Q = (xq, zq) anticommute iff (xm . zq + zm . xq) mod 2 == 1.
    # When they anticommute, [P_m, Q] = 2 P_m Q, and the mapping P_m -> P_m Q is a bijection on Pauli strings!
    # Therefore distinct Pauli strings in H map to DISTINCT Pauli strings P_m Q, so
    # ||[H, Q]||_HS / sqrt(2^N) == 2 * sqrt(sum_{m : <P_m, Q>_symp == 1} w_m^2) identically!
    if h_tab.num_terms == 0:
        return 0.0
    symp = ((h_tab.x_bits.astype(np.int32) @ z_q.astype(np.int32)) + (h_tab.z_bits.astype(np.int32) @ x_q.astype(np.int32))) & 1
    anticomm_weights = sw[symp == 1]
    if anticomm_weights.size == 0:
        return 0.0
    return 2.0 * float(np.linalg.norm(anticomm_weights))


def _discover_termwise_pauli_z2_symmetries(
    h_tab: PauliSumTable,
    site_positions: np.ndarray | None,
    energy_scale_meV: float,
    tol: float,
    max_generators: int = 16,
) -> List[Dict[str, Any]]:
    """
    Discovers a mutually commuting, GF(2)-independent set of Pauli `Z_2` symmetries from the
    term-wise symplectic kernel `ker_{GF(2)}([Z_terms | X_terms])`:
      1. Prioritizes low Hamming weight and compact geometric support diameter (exposing local
         plaquette fluxes `W_p` or star/plaquette stabilizers before global parity strings),
      2. Enforces pairwise commutativity `<Q_a, Q_b>_{symp} == 0` and GF(2) independence,
      3. Explicitly verifies `||[H, Q_a]||_HS / sqrt(2^N) <= tol` on the full Hamiltonian `H`.
    """
    n_q = int(h_tab.num_qubits)
    if n_q > 64 or h_tab.num_terms == 0:
        return []
    sw = float(energy_scale_meV) * h_tab.signed_weights()
    active_rows = [m for m in range(h_tab.num_terms) if abs(float(sw[m])) > 1.0e-15]
    if not active_rows:
        return []

    # Symplectic condition [P_m, Q(x, z)] == 0: xm . z + zm . x == 0 (mod 2)
    # Column ordering for vector v = [x_0..x_{N-1}, z_0..z_{N-1}]: row = [zm | xm]
    xb_act = (h_tab.x_bits[active_rows] & 1).astype(np.uint8)
    zb_act = (h_tab.z_bits[active_rows] & 1).astype(np.uint8)
    non_id = np.any(xb_act | zb_act, axis=1)
    xb_act = xb_act[non_id]
    zb_act = zb_act[non_id]
    if xb_act.shape[0] == 0:
        return []

    mat_gf2 = np.hstack([zb_act, xb_act]).astype(np.uint8)
    m_rows, n_cols = mat_gf2.shape  # n_cols = 2 * n_q

    # GF(2) Reduced Row Echelon Form
    rref = mat_gf2.copy()
    pivot_cols: List[int] = []
    r_ptr = 0
    for col in range(n_cols):
        if r_ptr >= m_rows:
            break
        piv = -1
        for r_i in range(r_ptr, m_rows):
            if rref[r_i, col]:
                piv = r_i
                break
        if piv < 0:
            continue
        if piv != r_ptr:
            rref[[r_ptr, piv]] = rref[[piv, r_ptr]]
        for r_i in range(m_rows):
            if r_i != r_ptr and rref[r_i, col]:
                rref[r_i] ^= rref[r_ptr]
        pivot_cols.append(col)
        r_ptr += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    if not free_cols:
        return []

    null_basis: List[np.ndarray] = []
    for fc in free_cols:
        vec = np.zeros(n_cols, dtype=np.uint8)
        vec[fc] = 1
        for r_i, pc in enumerate(pivot_cols):
            if rref[r_i, fc]:
                vec[pc] = 1
        null_basis.append(vec)

    # Localize basis vectors via pairwise XOR weight reduction
    candidates_map: Dict[bytes, np.ndarray] = {v.tobytes(): v for v in null_basis}
    if len(null_basis) <= 40:
        for i in range(len(null_basis)):
            for j in range(i + 1, len(null_basis)):
                vx = null_basis[i] ^ null_basis[j]
                if np.any(vx):
                    candidates_map.setdefault(vx.tobytes(), vx)

    pos = None if site_positions is None else np.asarray(site_positions, dtype=np.float64)

    def _cand_sort_key(v: np.ndarray) -> Tuple[int, int, float, bytes]:
        xv, zv = v[:n_q], v[n_q:]
        supp = np.flatnonzero(xv | zv)
        wt = int(supp.size)
        has_x = int(np.any(xv))  # 0 if diagonal pure-Z string, 1 otherwise
        diam = 0.0
        if pos is not None and supp.size >= 2 and pos.shape[0] == n_q:
            pts = pos[supp]
            diffs = pts[:, None, :] - pts[None, :, :]
            diam = round(float(np.max(np.linalg.norm(diffs, axis=-1))), 5)
        return (wt, has_x, diam, v.tobytes())

    sorted_cands = sorted(candidates_map.values(), key=_cand_sort_key)

    selected_vecs: List[np.ndarray] = []
    selected_rref: List[Tuple[int, np.ndarray]] = []  # (pivot_col, row_vec) for GF(2) independence
    selected_records: List[Dict[str, Any]] = []

    for v in sorted_cands:
        if len(selected_vecs) >= int(max_generators):
            break
        xv = v[:n_q]
        zv = v[n_q:]
        # 1. Mutual commutativity with already selected generators
        comm_ok = True
        for prev in selected_vecs:
            xp, zp = prev[:n_q], prev[n_q:]
            symp_ip = int(np.dot(xv.astype(np.int32), zp.astype(np.int32)) + np.dot(zv.astype(np.int32), xp.astype(np.int32))) & 1
            if symp_ip != 0:
                comm_ok = False
                break
        if not comm_ok:
            continue

        # 2. GF(2) linear independence against already selected generators
        rem = v.copy()
        for p_col, p_row in selected_rref:
            if rem[p_col]:
                rem ^= p_row
        nz = np.flatnonzero(rem)
        if nz.size == 0:
            continue

        # 3. Explicit full-Hamiltonian commutator verification ||[H, Q]|| <= tol
        comm_norm = _pauli_hamiltonian_commutator_norm(h_tab, xv, zv, energy_scale_meV)
        if comm_norm > float(tol):
            continue

        piv_c = int(nz[0])
        # Maintain reduced basis
        new_rref: List[Tuple[int, np.ndarray]] = []
        for p_col, p_row in selected_rref:
            pr = p_row ^ rem if p_row[piv_c] else p_row
            new_rref.append((p_col, pr))
        new_rref.append((piv_c, rem))
        new_rref.sort(key=lambda item: item[0])
        selected_rref = new_rref
        selected_vecs.append(v)

        chars = []
        supp_sites: List[int] = []
        for q in range(n_q):
            xq, zq = int(xv[q]), int(zv[q])
            if xq == 0 and zq == 0:
                chars.append("I")
            elif xq == 1 and zq == 0:
                chars.append("X")
                supp_sites.append(q)
            elif xq == 1 and zq == 1:
                chars.append("Y")
                supp_sites.append(q)
            else:
                chars.append("Z")
                supp_sites.append(q)
        selected_records.append(
            {
                "pauli_string": "".join(chars),
                "weight": len(supp_sites),
                "support_sites": supp_sites,
                "is_diagonal_z": bool(not np.any(xv)),
                "commutator_residual_meV": comm_norm,
                "x_bits": xv.tolist(),
                "z_bits": zv.tolist(),
            }
        )
    return selected_records


def _solve_coupled_spin_so3_for_permutation(
    perm: Sequence[int],
    bonds: Mapping[Tuple[int, int], np.ndarray],
    fields: np.ndarray,
    candidate_rotations: Sequence[np.ndarray],
    base_pauli_dict: Mapping[Tuple[bytes, bytes], float],
    h_tab: PauliSumTable,
    energy_scale_meV: float,
    tol: float,
) -> Tuple[np.ndarray, float] | None:
    """
    Given a spatial site permutation `perm`, tests candidate `R in SO(3)` rotations (including `I_3`,
    axial-vector locked `R = (det O) O`, cubic honeycomb frame rotations, and algebraic linear-system
    nullspace solutions of `J_{pi(u), pi(v)} R - R J_{u, v} = 0`) and returns `(R_g, commutator_err_meV)`
    iff `||U_{(perm, R_g)} H U_{(perm, R_g)}^dag - H|| <= tol` on the full `PauliSumTable`!
    """
    tested: List[np.ndarray] = []

    def _try_r(r_cand: np.ndarray) -> Tuple[np.ndarray, float] | None:
        r_m = np.asarray(r_cand, dtype=np.float64).reshape(3, 3)
        if float(np.max(np.abs(r_m.T @ r_m - np.eye(3)))) > 1.0e-6 or abs(float(np.linalg.det(r_m)) - 1.0) > 1.0e-6:
            return None
        for prev in tested:
            if float(np.max(np.abs(prev - r_m))) < 1.0e-6:
                return None
        tested.append(r_m)

        # Quick O(|bonds|) pre-filter on 2-body bonds & 1-body fields before full Pauli table conjugation
        for (u, v), j_uv in bonds.items():
            pu, pv = int(perm[u]), int(perm[v])
            key_p = (pu, pv) if pu < pv else (pv, pu)
            j_target = bonds.get(key_p)
            if j_target is None:
                return None
            j_img = j_target if pu < pv else j_target.T
            if float(np.linalg.norm(j_img - (r_m @ j_uv @ r_m.T), ord="fro")) > max(1.0e-6, 10.0 * tol):
                return None
        for i in range(fields.shape[0]):
            if float(np.linalg.norm(fields[int(perm[i])] - (r_m @ fields[i]))) > max(1.0e-6, 10.0 * tol):
                return None

        conj_d = _transform_pauli_table_by_perm_and_so3(
            h_tab,
            site_perm=perm,
            r_so3=r_m,
            mode="active_conjugation",
            weight_scale=energy_scale_meV,
        )
        err = _pauli_conjugation_diff_norm(base_pauli_dict, conj_d)
        if err <= float(tol):
            return r_m, err
        return None

    for rc in candidate_rotations:
        hit = _try_r(rc)
        if hit is not None:
            return hit

    # Algebraic solver for J_{pi(u), pi(v)} R - R J_{u, v} = 0 and h_{pi(i)} - R h_i = 0
    if bonds:
        rows_9: List[np.ndarray] = []
        for (u, v), j_uv in list(bonds.items())[:24]:
            pu, pv = int(perm[u]), int(perm[v])
            key_p = (pu, pv) if pu < pv else (pv, pu)
            j_t = bonds.get(key_p)
            if j_t is None:
                return None
            j_img = j_t if pu < pv else j_t.T
            # vec(J_img R - R J_uv) in row-major order: (J_img (x) I_3 - I_3 (x) J_uv^T) vec_row(R) = 0
            op9 = np.kron(j_img, np.eye(3)) - np.kron(np.eye(3), j_uv.T)
            rows_9.append(op9)
        if rows_9:
            m_sys = np.vstack(rows_9)
            _, s_vals, vt = np.linalg.svd(m_sys, full_matrices=True)
            null_dim = int(np.sum(s_vals <= 1.0e-7 * max(1.0, float(s_vals[0]))))
            if null_dim == 1:
                r_raw = vt[-1].reshape(3, 3)
                u_p, _, vt_p = np.linalg.svd(r_raw)
                r_proj = u_p @ vt_p
                if float(np.linalg.det(r_proj)) < 0.0:
                    r_proj = -r_proj
                if float(np.linalg.det(r_proj)) > 0.0:
                    hit = _try_r(r_proj)
                    if hit is not None:
                        return hit
            elif 1 < null_dim <= 4:
                # Test signed axis permutations (covers cubic Kitaev / XYZ spin-orbit groups!)
                from itertools import permutations, product

                for p_ax in permutations(range(3)):
                    p_mat = np.zeros((3, 3), dtype=np.float64)
                    for r_i, c_i in enumerate(p_ax):
                        p_mat[r_i, c_i] = 1.0
                    p_det = float(np.linalg.det(p_mat))
                    for sgns in product((1.0, -1.0), repeat=3):
                        if p_det * sgns[0] * sgns[1] * sgns[2] > 0.0:
                            r_oct = np.diag(sgns) @ p_mat
                            hit = _try_r(r_oct)
                            if hit is not None:
                                return hit
    return None


def _estimate_spatial_orthogonal_matrix(
    pos: np.ndarray,
    perm: Sequence[int],
    bravais_vectors: np.ndarray | None,
    periods: Sequence[int],
) -> Tuple[np.ndarray | None, bool]:
    """
    Estimates `O_g in O(3)` (`det O_g = +-1`) relating local bond vectors `dr_{pi(u), pi(v)} = O_g dr_{u, v}`
    (modulo supercell periodic wrapping when `bravais_vectors` are present).
    """
    n = pos.shape[0]
    if n < 2:
        return np.eye(3, dtype=np.float64), False
    d_sp = min(3, pos.shape[1])
    pos3 = np.zeros((n, 3), dtype=np.float64)
    pos3[:, :d_sp] = pos[:, :d_sp]

    super_lat: np.ndarray | None = None
    super_inv: np.ndarray | None = None
    if bravais_vectors is not None and len(periods) == bravais_vectors.shape[0]:
        bv = np.asarray(bravais_vectors, dtype=np.float64)
        bv3 = np.zeros((bv.shape[0], 3), dtype=np.float64)
        bv3[:, : min(3, bv.shape[1])] = bv[:, : min(3, bv.shape[1])]
        scaled = np.array([float(max(1, periods[k])) * bv3[k] for k in range(bv3.shape[0])], dtype=np.float64)
        if scaled.shape[0] == 3 and abs(float(np.linalg.det(scaled))) > 1.0e-8:
            super_lat = scaled
            super_inv = np.linalg.inv(super_lat)
        elif scaled.shape[0] == 2:
            n_perp = np.cross(scaled[0], scaled[1])
            nn = float(np.linalg.norm(n_perp))
            if nn > 1.0e-8:
                super_lat = np.vstack([scaled, (n_perp / nn) * 1000.0])
                super_inv = np.linalg.inv(super_lat)

    def _min_img(dr: np.ndarray) -> np.ndarray:
        if super_lat is not None and super_inv is not None:
            fc = dr @ super_inv
            for ax in range(len(periods)):
                if periods[ax] > 1:
                    fc[ax] -= round(float(fc[ax]))
            return fc @ super_lat
        return dr

    src_vecs: List[np.ndarray] = []
    dst_vecs: List[np.ndarray] = []
    for u in range(min(n, 16)):
        for v in range(u + 1, n):
            du = _min_img(pos3[v] - pos3[u])
            ln = float(np.linalg.norm(du))
            if 1.0e-5 < ln < 6.5:
                dv = _min_img(pos3[int(perm[v])] - pos3[int(perm[u])])
                if abs(float(np.linalg.norm(dv)) - ln) <= 1.0e-3:
                    src_vecs.append(du)
                    dst_vecs.append(dv)
        if len(src_vecs) >= 18:
            break

    if len(src_vecs) < 2:
        return None, False

    x_m = np.asarray(src_vecs, dtype=np.float64)  # (K, 3)
    y_m = np.asarray(dst_vecs, dtype=np.float64)  # (K, 3)
    # Solve Y^T ~ O X^T in active spatial subspace
    rank_sp = int(np.linalg.matrix_rank(x_m, tol=1.0e-5))
    if rank_sp == 3:
        u_s, _, vt_s = np.linalg.svd(y_m.T @ x_m)
        o3 = u_s @ vt_s
        if float(np.max(np.abs((x_m @ o3.T) - y_m))) <= 2.0e-3:
            return o3, bool(float(np.linalg.det(o3)) < 0.0)
    elif rank_sp == 2 and float(np.max(np.abs(x_m[:, 2]))) <= 1.0e-6 and float(np.max(np.abs(y_m[:, 2]))) <= 1.0e-6:
        u2, _, vt2 = np.linalg.svd(y_m[:, :2].T @ x_m[:, :2])
        o2 = u2 @ vt2
        if float(np.max(np.abs((x_m[:, :2] @ o2.T) - y_m[:, :2]))) <= 2.0e-3:
            # Embed 2D O(2) in 3D: a 2D improper reflection (det O2 = -1) is a mirror plane perpendicular
            # to the 2D plane (det O3 = -1 with O3[2,2] = +1)!
            o3 = np.eye(3, dtype=np.float64)
            o3[:2, :2] = o2
            return o3, bool(float(np.linalg.det(o3)) < 0.0)
    elif rank_sp == 1:
        # 1D chain: check +1 translation vs -1 reflection
        ratios = [float(np.dot(y_m[k], x_m[k]) / np.dot(x_m[k], x_m[k])) for k in range(len(src_vecs))]
        if all(abs(r - 1.0) <= 1.0e-3 for r in ratios):
            return np.eye(3, dtype=np.float64), False
        if all(abs(r + 1.0) <= 1.0e-3 for r in ratios):
            return np.diag([-1.0, 1.0, 1.0]), True
    return None, False


def _find_graph_automorphisms_bounded(
    num_sites: int,
    vertex_colors: Sequence[Any],
    edge_invariants: Mapping[Tuple[int, int], Any],
    *,
    max_automorphisms: int = 192,
) -> List[Tuple[int, ...]]:
    """
    Deterministic pruned backtracking search for automorphisms of an edge-colored graph (`N <= 36`),
    branching on rarest-color / highest-degree anchor vertices so rigid 1D/2D/3D crystal clusters
    terminate in `< 2 ms`.
    """
    n = int(num_sites)
    if n <= 1:
        return [(0,)]
    if n > 36:
        return [tuple(range(n))]

    adj: List[Dict[int, Any]] = [{} for _ in range(n)]
    for (u, v), col in edge_invariants.items():
        adj[u][v] = col
        adj[v][u] = col

    # Refine vertex signatures with incident edge-color multisets (1-step Weisfeiler-Leman)
    v_sigs: List[Any] = []
    for i in range(n):
        inc = tuple(sorted(adj[i].values()))
        v_sigs.append((vertex_colors[i], len(adj[i]), inc))

    sig_buckets: Dict[Any, List[int]] = {}
    for i, sg in enumerate(v_sigs):
        sig_buckets.setdefault(sg, []).append(i)

    # Order search variables so every step after the anchor has >= 1 already-mapped neighbor!
    placed_order: List[int] = []
    in_order: set[int] = set()
    while len(placed_order) < n:
        best_v = -1
        best_score = (-1, 10**9, -1)
        for v in range(n):
            if v in in_order:
                continue
            mapped_nbs = sum(1 for nb in adj[v] if nb in in_order)
            b_size = len(sig_buckets[v_sigs[v]])
            score = (mapped_nbs, -b_size, len(adj[v]))
            if score > best_score:
                best_score = score
                best_v = v
        placed_order.append(best_v)
        in_order.add(best_v)

    prior_neighbors: List[List[Tuple[int, Any]]] = []
    for step_idx, u in enumerate(placed_order):
        prev_set = set(placed_order[:step_idx])
        prior_neighbors.append([(nb, adj[u][nb]) for nb in adj[u] if nb in prev_set])

    results: List[Tuple[int, ...]] = []
    mapping = [-1] * n
    used = [False] * n

    def _backtrack(step: int) -> None:
        if len(results) >= max_automorphisms:
            return
        if step == n:
            results.append(tuple(mapping))
            return
        u = placed_order[step]
        p_nbs = prior_neighbors[step]
        if p_nbs:
            # Intersect candidate neighbors of mapping[nb0] with matching edge color!
            nb0, col0 = p_nbs[0]
            m_nb0 = mapping[nb0]
            cands = [w for w, c_w in adj[m_nb0].items() if (not used[w] and c_w == col0 and v_sigs[w] == v_sigs[u])]
        else:
            cands = [w for w in sig_buckets[v_sigs[u]] if not used[w]]

        for w in cands:
            ok = True
            for nb, col_e in p_nbs[1:]:
                if adj[w].get(mapping[nb]) != col_e:
                    ok = False
                    break
            if not ok:
                continue
            # Also ensure non-edges to already-mapped vertices remain non-edges
            for prev_u in placed_order[:step]:
                if (prev_u not in adj[u]) and (mapping[prev_u] in adj[w]):
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = w
            used[w] = True
            _backtrack(step + 1)
            used[w] = False
            mapping[u] = -1

    _backtrack(0)
    ident = tuple(range(n))
    if ident not in results:
        results.insert(0, ident)
    return results


def _extract_known_translations(
    sp: SpinModelSpec,
    num_sites: int,
    base_pauli_dict: Mapping[Tuple[bytes, bytes], float] | None,
    h_tab: PauliSumTable | None,
    energy_scale_meV: float,
    tol: float,
) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...], np.ndarray | None]:
    """
    Extracts verified elementary lattice translation permutations `(periods, perms, bravais_vectors)`
    for periodic 1D/2D/3D `SpinModelSpec` and `CrystalSpinGraph.from_unit_cell` supercells.
    """
    cand_perms: List[Tuple[int, Tuple[int, ...]]] = []
    b_vecs: np.ndarray | None = None

    meta = sp.metadata if isinstance(sp.metadata, Mapping) else {}
    uc_info = meta.get("unit_cell_info") if isinstance(meta, Mapping) else None
    if isinstance(uc_info, Mapping) and not sp.vacancy_sites:
        shp = [int(x) for x in uc_info.get("shape", [])]
        bc_l = [str(x) for x in uc_info.get("bc", [])]
        c_coords = [tuple(int(v) for v in c) for c in uc_info.get("cell_coords", [])]
        sub_l = [int(x) for x in (sp.sublattice_labels or [0] * num_sites)]
        if len(c_coords) == num_sites and len(sub_l) == num_sites:
            lookup = {(c_coords[i], sub_l[i]): i for i in range(num_sites)}
            if len(lookup) == num_sites:
                bv_raw = np.asarray(uc_info.get("bravais_vectors", []), dtype=np.float64)
                active_bv: List[np.ndarray] = []
                for ax, (L_ax, bc_ax) in enumerate(zip(shp, bc_l)):
                    if bc_ax == "periodic" and L_ax > 1:
                        perm = []
                        ok = True
                        for i in range(num_sites):
                            cc = list(c_coords[i])
                            cc[ax] = (cc[ax] + 1) % L_ax
                            tgt = lookup.get((tuple(cc), sub_l[i]))
                            if tgt is None:
                                ok = False
                                break
                            perm.append(tgt)
                        if ok:
                            cand_perms.append((L_ax, tuple(perm)))
                            if bv_raw.ndim == 2 and ax < bv_raw.shape[0]:
                                active_bv.append(bv_raw[ax])
                if active_bv and len(active_bv) == len(cand_perms):
                    b_vecs = np.asarray(active_bv, dtype=np.float64)

    elif sp.family in ("heisenberg_xyz_chain", "spin1_haldane_chain", "bose_hubbard_1d", "tv_chain_1d") and not sp.vacancy_sites:
        if str(sp.bc_x) == "periodic" and num_sites > 1:
            cand_perms.append((num_sites, tuple((i + 1) % num_sites for i in range(num_sites))))
            b_vecs = np.array([[1.0]], dtype=np.float64)

    elif sp.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3") and not sp.vacancy_sites:
        l1, l2 = int(sp.l1), int(sp.l2)
        if 2 * l1 * l2 == num_sites:
            hc = JKGammaJ3Honeycomb(l1=l1, l2=l2, K=1.0, bc_x=str(sp.bc_x), bc_y=str(sp.bc_y))
            active_bv2: List[np.ndarray] = []
            if str(sp.bc_x) == "periodic" and l1 > 1:
                p1 = [0] * num_sites
                for r1 in range(l1):
                    for r2 in range(l2):
                        for s in (0, 1):
                            p1[hc.site_index(r1, r2, s)] = hc.site_index((r1 + 1) % l1, r2, s)
                cand_perms.append((l1, tuple(p1)))
                active_bv2.append(hc.positions[hc.site_index(1, 0, 0)] - hc.positions[hc.site_index(0, 0, 0)])
            if str(sp.bc_y) == "periodic" and l2 > 1:
                p2 = [0] * num_sites
                for r1 in range(l1):
                    for r2 in range(l2):
                        for s in (0, 1):
                            p2[hc.site_index(r1, r2, s)] = hc.site_index(r1, (r2 + 1) % l2, s)
                cand_perms.append((l2, tuple(p2)))
                active_bv2.append(hc.positions[hc.site_index(0, 1, 0)] - hc.positions[hc.site_index(0, 0, 0)])
            if active_bv2:
                b_vecs = np.asarray(active_bv2, dtype=np.float64)

    elif sp.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d") and not sp.vacancy_sites and not sp.cluster_preset:
        m_sub = {"triangular_2d": 1, "kagome_2d": 3, "shastry_sutherland_2d": 4}[sp.family]
        l1, l2 = int(sp.l1), int(sp.l2)
        if m_sub * l1 * l2 == num_sites:
            fm = sp.to_frustrated_2d_model()
            # Infer (r1, r2, sub) index layout (c_idx * m_sub + sub, where c_idx = r1 * l2 + r2)
            if str(sp.bc_x) == "periodic" and l1 > 1:
                p1 = [0] * num_sites
                for r1 in range(l1):
                    for r2 in range(l2):
                        for s in range(m_sub):
                            p1[(r1 * l2 + r2) * m_sub + s] = (((r1 + 1) % l1) * l2 + r2) * m_sub + s
                cand_perms.append((l1, tuple(p1)))
            if str(sp.bc_y) == "periodic" and l2 > 1:
                p2 = [0] * num_sites
                for r1 in range(l1):
                    for r2 in range(l2):
                        for s in range(m_sub):
                            p2[(r1 * l2 + r2) * m_sub + s] = (r1 * l2 + ((r2 + 1) % l2)) * m_sub + s
                cand_perms.append((l2, tuple(p2)))
            _ = fm

    # Deterministic Hamiltonian verification of every candidate translation!
    verified_periods: List[int] = []
    verified_perms: List[Tuple[int, ...]] = []
    verified_bvecs: List[np.ndarray] = []
    for idx_c, (per, perm) in enumerate(cand_perms):
        if base_pauli_dict is not None and h_tab is not None:
            conj_d = _transform_pauli_table_by_perm_and_so3(
                h_tab, site_perm=perm, r_so3=None, mode="active_conjugation", weight_scale=energy_scale_meV
            )
            if _pauli_conjugation_diff_norm(base_pauli_dict, conj_d) > float(tol):
                continue
        verified_periods.append(int(per))
        verified_perms.append(perm)
        if b_vecs is not None and idx_c < b_vecs.shape[0]:
            verified_bvecs.append(b_vecs[idx_c])

    bv_out = np.asarray(verified_bvecs, dtype=np.float64) if (verified_bvecs and len(verified_bvecs) == len(verified_perms)) else None
    return tuple(verified_periods), tuple(verified_perms), bv_out


def _extract_abelian_translation_subgroup_from_automorphisms(
    num_sites: int,
    pure_spatial_perms: Sequence[Tuple[int, ...]],
) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    """
    Fallback translation extractor for tilted periodic clusters (e.g. `bernu_12` 12-site Wigner-Seitz
    torus) where explicit `(L_1, L_2)` grid indexing is absent: finds a maximal commuting subgroup of
    fixed-point-free pure-spatial automorphisms and decomposes it into independent cyclic generators!
    """
    ident = tuple(range(num_sites))
    fpf = [p for p in pure_spatial_perms if p == ident or all(p[i] != i for i in range(num_sites))]
    if len(fpf) <= 1:
        return (), ()

    def _compose(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(a[b[i]] for i in range(num_sites))

    # Greedily close a maximal commuting regular/semi-regular subgroup generated by highest-order elements
    non_id = sorted([p for p in fpf if p != ident], key=lambda p: (-_permutation_order(p), p))
    best_group: set[Tuple[int, ...]] = {ident}
    for seed_p in non_id[:8]:
        grp: set[Tuple[int, ...]] = {ident}
        cur = seed_p
        while cur not in grp:
            grp.add(cur)
            cur = _compose(seed_p, cur)
        if not all(g == ident or all(g[i] != i for i in range(num_sites)) for g in grp):
            continue
        for cand in non_id:
            if cand in grp:
                continue
            if not all(_compose(cand, g) == _compose(g, cand) for g in grp):
                continue
            # Generate closure <grp, cand> and ensure every non-identity element remains fixed-point-free
            closed = set(grp)
            frontier = [cand]
            while frontier:
                x = frontier.pop()
                for g in list(closed):
                    for prod in (_compose(x, g), _compose(g, x)):
                        if prod not in closed:
                            closed.add(prod)
                            frontier.append(prod)
            if all(g == ident or all(g[i] != i for i in range(num_sites)) for g in closed):
                grp = closed
        if len(grp) > len(best_group):
            best_group = grp
            if len(best_group) == num_sites:
                break

    if len(best_group) <= 1:
        return (), ()

    # Express finite Abelian subgroup best_group as a direct product of independent cyclic generators
    elems = sorted(best_group, key=lambda p: (-_permutation_order(p), p))
    gen_perms: List[Tuple[int, ...]] = []
    gen_periods: List[int] = []
    span: set[Tuple[int, ...]] = {ident}

    for g in elems:
        if g in span:
            continue
        # Find smallest positive k >= 1 such that g^k in span
        cur = g
        rel_ord = 1
        while cur not in span and rel_ord <= len(best_group):
            cur = _compose(g, cur)
            rel_ord += 1
        # Only accept direct-product factor if g^{rel_ord} == ident (splits cleanly without overlap!)
        if cur == ident and rel_ord > 1:
            new_span: set[Tuple[int, ...]] = set()
            g_pow = ident
            for _ in range(rel_ord):
                for s_el in span:
                    new_span.add(_compose(s_el, g_pow))
                g_pow = _compose(g, g_pow)
            if len(new_span) == len(span) * rel_ord:
                gen_perms.append(g)
                gen_periods.append(rel_ord)
                span = new_span
                if len(span) == len(best_group):
                    break

    return tuple(gen_periods), tuple(gen_perms)


def discover_symmetries(
    model_or_spec: Any,
    *,
    energy_unit: str | None = None,
    tol: float = 1.0e-10,
    max_spatial_group_order: int = 192,
) -> SymmetryDiscoveryReport:
    """
    Automatically discovers and algebraically verifies continuous spin (`SU(2)`, tilted `U(1)_{n_hat}`),
    particle-number, term-wise GF(2) Pauli `Z_2`, spatial translation, point-group, SOC-coupled
    spin-space-group (`J_{g(i)g(j)} = R_g J_{ij} R_g^T` with axial-vector `R_g = (det O_g) O_g`),
    and antiunitary time-reversal symmetries of `model_or_spec`.

    For a `FermionGraphModel` whose orbitals fall into groups that no hopping connects, the report also
    lists these groups (`charge_components`): the electron number of each is conserved separately. The
    term-wise `Z_2` generators see only the parities of these numbers.
    """
    report = _discover_symmetries_impl(model_or_spec, energy_unit=energy_unit, tol=tol, max_spatial_group_order=max_spatial_group_order)
    if isinstance(model_or_spec, FermionGraphModel):
        from .lattice_graph_components import charge_components, components_are_decoupled

        comps = charge_components(model_or_spec)
        if len(comps) > 1:
            report.charge_components = comps
            report.notes.append(
                f"The orbitals form {len(comps)} groups that no hopping or pair hopping connects ({comps}); the electron number "
                "of each group is conserved (one U(1) per group; the term-wise Z_2 generators are parities of these numbers). "
                "Sector exact diagonalization minimizes over all distributions of the electrons; a matrix-product-state solver "
                "keeps the distribution of its starting state. "
                + ("No interaction couples the groups: `FermionGraphModel.solve_charge_components` solves them separately and selects the lowest distribution."
                   if components_are_decoupled(model_or_spec)
                   else "An interaction couples the groups, so they cannot be solved separately: compare the distributions explicitly.")
            )
    return report


def _discover_symmetries_impl(
    model_or_spec: Any,
    *,
    energy_unit: str | None = None,
    tol: float = 1.0e-10,
    max_spatial_group_order: int = 192,
) -> SymmetryDiscoveryReport:
    # Normalize input into SpinModelSpec
    if hasattr(model_or_spec, "to_spin_spec"):
        sp = model_or_spec.to_spin_spec(optimize_1d_ordering=False)
    elif isinstance(model_or_spec, (CrystalSpinGraph, FermionGraphModel)):
        sp = model_or_spec.to_spec()
    elif isinstance(model_or_spec, SpinModelSpec):
        sp = model_or_spec
    elif isinstance(model_or_spec, Mapping):
        sp = SpinModelSpec.from_dict(dict(model_or_spec))
    else:
        raise TypeError(f"Unsupported model_or_spec type {type(model_or_spec)!r} for discover_symmetries.")
    sp = _spec_in_user_site_order(sp)

    e_unit, e_scale = _resolve_energy_scale_mev(sp, energy_unit)
    notes: List[str] = []

    # Branch 1: d = 3 Spin-1 Haldane / AKLT chains
    if sp.is_spin1:
        s1 = sp.to_spin1_model()
        n_s = int(s1.n_sites)
        h_perp = math.hypot(float(s1.hx), float(s1.hy))
        d_loc = 3
        d_tot = 3 ** n_s
        # [H, n.S_tot] for H = (isotropic exchange) - h.S_tot + D sum_i (S_i^z)^2: the field gives (h x n).S_tot, the
        # anisotropy D {S^y, S^z}, -D {S^x, S^z}; the two are orthogonal and tr(S_a^2) / 3 = tr({S_a, S_b}^2) / 3 = 2 / 3.
        h_s1 = np.array([float(s1.hx), float(s1.hy), float(s1.hz)], dtype=np.float64)
        n_act = n_s - len(set(s1.vacancy_sites))
        gram_s1 = float(h_s1 @ h_s1) * np.eye(3) - np.outer(h_s1, h_s1) + float(s1.D) ** 2 * np.diag([1.0, 1.0, 0.0])
        gram_w = np.linalg.eigvalsh(gram_s1)
        svals_s1 = tuple(float(e_scale) * math.sqrt(2.0 * n_act / 3.0 * max(0.0, float(w))) for w in gram_w)
        h_abs = float(np.linalg.norm(h_s1))
        ax_u1: Tuple[float, float, float] | None = None
        if abs(s1.D) <= tol and h_abs <= tol:
            cont, ax_u1, svals_s1 = "SU(2)", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
        elif h_perp <= tol:
            cont, ax_u1 = "U(1)", (0.0, 0.0, 1.0)
        elif abs(s1.D) <= tol:
            # Without single-ion anisotropy the total spin along the field is conserved for every field direction
            n_h = h_s1 / h_abs * (1.0 if next(v for v in h_s1[[2, 0, 1]] if abs(v) > 1.0e-8 * h_abs) > 0.0 else -1.0)
            cont, ax_u1 = "U(1)", (float(n_h[0]), float(n_h[1]), float(n_h[2]))
            notes.append(
                "Spin-1 chain in a tilted field: the spin component along the field is conserved, but the sector solver "
                "uses S^z sectors only and works in the full Hilbert space."
            )
        else:
            cont = "none"
        tr_ok = h_perp <= tol and abs(s1.hz) <= tol
        tr_norm = float(e_scale * math.hypot(h_perp, s1.hz) * math.sqrt(float(n_s)))
        gens: List[SymmetryGenerator] = []
        t_periods: Tuple[int, ...] = ()
        pt_ord = 1
        if s1.bc == "periodic" and not s1.vacancy_sites and n_s > 1:
            t_perm = tuple((i + 1) % n_s for i in range(n_s))
            t_periods = (n_s,)
            gens.append(
                SymmetryGenerator(
                    name="T_0",
                    kind="translation",
                    site_permutation=t_perm,
                    spatial_orthogonal_O3=np.eye(3, dtype=np.float64),
                    spin_rotation_SO3=np.eye(3, dtype=np.float64),
                    is_improper_spatial=False,
                    preserves_u1_axis=True,
                    reverses_u1_axis=False,
                    order=n_s,
                    commutator_residual_meV=0.0,
                )
            )
            pt_ord *= n_s
        # Check reflection i -> L - 1 - i
        vac_set = set(s1.vacancy_sites)
        if all((n_s - 1 - v) in vac_set for v in vac_set) and n_s > 1:
            act = [i for i in range(sp.resolved_n_sites()) if i not in vac_set]
            if act == [sp.resolved_n_sites() - 1 - i for i in reversed(act)]:
                r_perm = tuple(n_s - 1 - i for i in range(n_s))
                gens.append(
                    SymmetryGenerator(
                        name="reflection_1d",
                        kind="point_group",
                        site_permutation=r_perm,
                        spatial_orthogonal_O3=np.diag([-1.0, 1.0, 1.0]),
                        spin_rotation_SO3=np.eye(3, dtype=np.float64),
                        is_improper_spatial=True,
                        preserves_u1_axis=True,
                        reverses_u1_axis=False,
                        order=2,
                        commutator_residual_meV=0.0,
                    )
                )
                pt_ord *= 2
        spin_flip_ok = h_perp <= tol and abs(s1.hz) <= tol
        if spin_flip_ok:
            gens.append(
                SymmetryGenerator(
                    name="spin_flip_C2y",
                    kind="internal_discrete",
                    site_permutation=tuple(range(n_s)),
                    spatial_orthogonal_O3=np.eye(3, dtype=np.float64),
                    spin_rotation_SO3=np.diag([-1.0, 1.0, -1.0]),
                    is_improper_spatial=False,
                    preserves_u1_axis=False,
                    reverses_u1_axis=True,
                    order=2,
                    commutator_residual_meV=0.0,
                )
            )
        return SymmetryDiscoveryReport(
            model_family=sp.family,
            hilbert_kind="spin1",
            num_sites=n_s,
            local_dim=d_loc,
            total_hilbert_dim=d_tot,
            energy_unit=e_unit,
            continuous_spin_symmetry=cont,
            conserved_u1_axis=ax_u1,
            u1_alignment_rotation_SO3=np.eye(3, dtype=np.float64),
            continuous_spin_commutator_singular_values_meV=svals_s1,
            particle_number_symmetry="none",
            time_reversal_conserved=tr_ok,
            time_reversal_breaking_norm_meV=tr_norm,
            kramers_sign=+1,  # integer spin S=1 always has Theta^2 = (+1)^N = +1
            translation_periods=t_periods,
            translation_group_order=(n_s if t_periods else 1),
            point_or_spin_space_group_order=pt_ord,
            u1_stabilizer_spatial_group_order=pt_ord,
            has_u1_axis_reversing_symmetry=spin_flip_ok,
            termwise_pauli_z2_generators=[],
            moriya_centrosymmetric_dm_audit=[],
            generators=gens,
            notes=notes,
        )

    # Branch 2: Lattice Bosons (`bose_hubbard_1d`)
    if sp.is_bosonic:
        bm = sp.to_boson_model()
        n_s = int(bm.n_sites)
        d_loc = int(bm.local_dim)
        t_per = (n_s,) if (bm.bc == "periodic" and n_s > 1) else ()
        gens_b: List[SymmetryGenerator] = []
        pt_b = 1
        if t_per:
            gens_b.append(
                SymmetryGenerator(
                    name="T_0",
                    kind="translation",
                    site_permutation=tuple((i + 1) % n_s for i in range(n_s)),
                    spatial_orthogonal_O3=np.eye(3, dtype=np.float64),
                    spin_rotation_SO3=None,
                    is_improper_spatial=False,
                    preserves_u1_axis=True,
                    reverses_u1_axis=False,
                    order=n_s,
                    commutator_residual_meV=0.0,
                )
            )
            pt_b *= n_s
        if n_s > 1:
            gens_b.append(
                SymmetryGenerator(
                    name="reflection_1d",
                    kind="point_group",
                    site_permutation=tuple(n_s - 1 - i for i in range(n_s)),
                    spatial_orthogonal_O3=np.diag([-1.0, 1.0, 1.0]),
                    spin_rotation_SO3=None,
                    is_improper_spatial=True,
                    preserves_u1_axis=True,
                    reverses_u1_axis=False,
                    order=2,
                    commutator_residual_meV=0.0,
                )
            )
            pt_b *= 2
        return SymmetryDiscoveryReport(
            model_family=sp.family,
            hilbert_kind="boson",
            num_sites=n_s,
            local_dim=d_loc,
            total_hilbert_dim=d_loc ** n_s,
            energy_unit=e_unit,
            continuous_spin_symmetry="none",
            conserved_u1_axis=None,
            u1_alignment_rotation_SO3=np.eye(3, dtype=np.float64),
            continuous_spin_commutator_singular_values_meV=(0.0, 0.0, 0.0),
            particle_number_symmetry="U(1)_N",
            time_reversal_conserved=True,
            time_reversal_breaking_norm_meV=0.0,
            kramers_sign=+1,
            translation_periods=t_per,
            translation_group_order=(n_s if t_per else 1),
            point_or_spin_space_group_order=pt_b,
            u1_stabilizer_spatial_group_order=pt_b,
            has_u1_axis_reversing_symmetry=False,
            termwise_pauli_z2_generators=[],
            moriya_centrosymmetric_dm_audit=[],
            generators=gens_b,
            notes=notes,
        )

    # Branch 3: Fermionic & Kondo / Impurity models
    if (
        sp.is_fermionic
        or sp.is_impurity
        or sp.is_kondo_lattice
        or sp.is_periodic_anderson
        or sp.is_multilayer_hubbard
        or sp.family == "custom_fermion_lattice"
    ):
        h_tab_f, _, _ = build_pauli_hamiltonian(sp)
        n_q = int(h_tab_f.num_qubits)
        pauli_z2_f = _discover_termwise_pauli_z2_symmetries(h_tab_f, None, e_scale, tol, max_generators=8)
        # Modes (up, down) of the orbitals, qubits of the localized spins, and the number of spins 1/2 in the chosen sector
        orbitals: List[Tuple[int, int]] = []
        local_spins: List[int] = []
        n_half = 0
        p_sym = "U(1)_up_x_U(1)_dn"
        if sp.is_kondo_lattice:
            kl = sp.to_kondo_lattice_model()
            p_sym = "U(1)_N_c"
            orbitals = [(3 * i, 3 * i + 1) for i in range(kl.n_sites)]
            local_spins = [3 * i + 2 for i in range(kl.n_sites)]
            n_half = int(kl.n_sites) + int(kl.n_elec)
        elif sp.is_multilayer_hubbard:  # the layers lie between the two modes of a site
            mm = sp.to_multilayer_hubbard_model()
            orbitals = [(mm.mode_index(i, 0), mm.mode_index(i, 1)) for i in range(mm.n_sites)]
            n_half = int(mm.n_elec)
        else:
            if sp.is_impurity:
                electrons: Any = sp.to_impurity_model()
            elif sp.is_periodic_anderson:
                electrons = sp.to_periodic_anderson_model()
            elif sp.family == "custom_fermion_lattice":
                electrons = sp.to_fermion_graph()
            else:
                electrons = sp.to_fermionic_model()
            if getattr(electrons, "spinful", True):
                orbitals = [(q, q + 1) for q in range(0, n_q, 2)]
                n_half = int(electrons.n_elec)
            else:
                p_sym = "U(1)_N"
        # S^z is conserved in all these models, so |[H, S^x]| = |[H, S^y]| decides between SU(2) and U(1)
        tol_f = max(tol, 1.0e-12)
        sx_terms = [term for up, dn in orbitals for term in _electron_spin_pauli_terms(up, dn)["x"]]
        sx_terms += [(0.5, [(q, "x")]) for q in local_spins]
        sx_norm = pauli_commutator_table(h_tab_f, PauliSumTable.from_terms(n_q, sx_terms))[1] if orbitals else 0.0
        c_spin = "none" if not orbitals else ("SU(2)" if sx_norm <= tol_f else "U(1)")
        if local_spins or sp.is_multilayer_hubbard:
            # Real hopping: only a field along z breaks time reversal, and |[S^x, sum h_i S_i^z]| = |sum h_i S_i^z|
            tr_ok_f, tr_norm_f = sx_norm <= tol_f, sx_norm
        else:
            tr_ok_f, tr_norm_f = check_fermion_time_reversal(h_tab_f, bool(orbitals), tol=tol_f)
        t_per_f = (int(sp.resolved_n_sites()),) if (str(sp.bc_x) == "periodic" and sp.family in ("hubbard_1d", "tv_chain_1d", "kondo_lattice_1d", "periodic_anderson_1d") and int(sp.resolved_n_sites()) > 1
                   and not sp.vacancy_sites and not (sp.impurity_site is not None and abs(float(sp.V_imp)) > tol)) else ()
        return SymmetryDiscoveryReport(
            model_family=sp.family,
            hilbert_kind="fermion",
            num_sites=n_q,
            local_dim=2,
            total_hilbert_dim=1 << n_q,
            energy_unit=e_unit,
            continuous_spin_symmetry=c_spin,
            conserved_u1_axis=(0.0, 0.0, 1.0) if c_spin in ("SU(2)", "U(1)") else None,
            u1_alignment_rotation_SO3=np.eye(3, dtype=np.float64),
            continuous_spin_commutator_singular_values_meV=(0.0, sx_norm * e_scale, sx_norm * e_scale),
            particle_number_symmetry=p_sym,
            time_reversal_conserved=bool(tr_ok_f),
            time_reversal_breaking_norm_meV=0.0 if tr_ok_f else tr_norm_f * e_scale,
            kramers_sign=-1 if (tr_ok_f and n_half % 2 == 1) else +1,
            translation_periods=t_per_f,
            translation_group_order=(t_per_f[0] if t_per_f else 1),
            point_or_spin_space_group_order=(t_per_f[0] if t_per_f else 1),
            u1_stabilizer_spatial_group_order=(t_per_f[0] if t_per_f else 1),
            has_u1_axis_reversing_symmetry=(c_spin == "SU(2)"),
            termwise_pauli_z2_generators=pauli_z2_f,
            moriya_centrosymmetric_dm_audit=[],
            generators=[],
            notes=notes,
        )

    # Branch 4: General Spin-1/2 Pauli / CrystalSpinGraph / AbInitio models!
    from .ftlm import _compact_vacancy_pauli_table

    h_tab, _, _ = build_pauli_hamiltonian(sp)
    h_tab = _compact_vacancy_pauli_table(h_tab, sp)
    n_sites = int(h_tab.num_qubits)
    base_pauli_dict = _transform_pauli_table_by_perm_and_so3(
        h_tab, site_perm=None, r_so3=None, mode="active_conjugation", weight_scale=e_scale
    )

    # 4a. Continuous spin-rotation symmetry (SU(2) vs tilted/axial U(1)_{n_hat} vs none)
    cont_spin, u1_axis, r_align, svals_rot = _discover_continuous_spin_symmetry_pauli(h_tab, e_scale, tol)

    # 4b. Antiunitary time-reversal Theta = (-i sigma^y)^{otimes N} K:
    # Under Theta, every single-qubit Pauli X, Y, Z is odd (-sigma^a) and I is even (+I),
    # so weight-w Pauli terms acquire (-1)^w!
    sw_mev = e_scale * h_tab.signed_weights()
    odd_wt_sq = 0.0
    for m_i in range(h_tab.num_terms):
        w = float(sw_mev[m_i])
        if abs(w) <= 1.0e-15:
            continue
        wt = int(np.count_nonzero(h_tab.x_bits[m_i] | h_tab.z_bits[m_i]))
        if (wt & 1) == 1:
            odd_wt_sq += w * w
    tr_break_norm = math.sqrt(odd_wt_sq)
    tr_conserved = tr_break_norm <= float(tol)
    n_active_spins = n_sites
    kramers_sgn = (-1 if (n_active_spins % 2 == 1) else +1) if tr_conserved else +1

    # 4c. Site positions & term-wise Pauli GF(2) Z_2 symmetries
    pos, _, _ = _extract_lattice_geometry(sp, n_sites)
    vac_set_pos = set(int(v) for v in (sp.vacancy_sites or ()))
    if sp.is_frustrated_2d_spin:
        pos_full = sp.to_frustrated_2d_model().site_positions.copy()
        if vac_set_pos and pos_full.shape[0] > n_sites:
            pos_full = np.asarray([pos_full[i] for i in range(pos_full.shape[0]) if i not in vac_set_pos], dtype=np.float64)
        pos = pos_full
    elif sp.family == "custom_spin_lattice" and sp.site_positions:
        pos_full = np.asarray(sp.site_positions, dtype=np.float64)
        if vac_set_pos and pos_full.shape[0] > n_sites:
            pos_full = np.asarray([pos_full[i] for i in range(pos_full.shape[0]) if i not in vac_set_pos], dtype=np.float64)
        pos = pos_full.reshape(n_sites, -1)
    elif vac_set_pos and pos.shape[0] > n_sites:
        pos = np.asarray([pos[i] for i in range(pos.shape[0]) if i not in vac_set_pos], dtype=np.float64)

    pauli_z2_gens = _discover_termwise_pauli_z2_symmetries(h_tab, pos, e_scale, tol, max_generators=16)

    # 4d. Extract bilinear bonds & fields + discover translations and coupled spin-space group
    bonds, fields, has_multispin = _extract_spin_half_bonds_and_fields(h_tab, e_scale)
    t_periods, t_perms, b_vecs = _extract_known_translations(sp, n_sites, base_pauli_dict, h_tab, e_scale, tol)

    verified_group_elems: List[Tuple[Tuple[int, ...], np.ndarray, np.ndarray | None, bool, float]] = []
    pure_spatial_perms: List[Tuple[int, ...]] = []

    if n_sites <= 36:
        v_colors = [(round(float(np.linalg.norm(fields[i])), 5),) for i in range(n_sites)]
        e_invs: Dict[Tuple[int, int], Any] = {}
        for (u, v), jm in bonds.items():
            js = 0.5 * (jm + jm.T)
            ja = 0.5 * (jm - jm.T)
            e_invs[(u, v)] = (
                round(float(np.trace(jm)), 5),
                round(float(np.linalg.norm(js, ord="fro")), 5),
                round(float(np.linalg.norm(ja, ord="fro")), 5),
            )
        if has_multispin and not e_invs:
            # Hypergraph incidence adjacency for pure stabilizer / 4-spin models (e.g. Toric Code)
            for m_i in range(h_tab.num_terms):
                if abs(float(sw_mev[m_i])) <= 1.0e-15:
                    continue
                supp = [q for q in range(n_sites) if (int(h_tab.x_bits[m_i, q]) or int(h_tab.z_bits[m_i, q]))]
                for ia in range(len(supp)):
                    for ib in range(ia + 1, len(supp)):
                        key = (min(supp[ia], supp[ib]), max(supp[ia], supp[ib]))
                        e_invs[key] = e_invs.get(key, 0) + 1

        cand_automs = _find_graph_automorphisms_bounded(
            n_sites, v_colors, e_invs, max_automorphisms=max_spatial_group_order
        )
        # Ensure known translations are always included in candidate permutations
        seen_perms = set(cand_automs)
        for tp in t_perms:
            if tp not in seen_perms:
                cand_automs.append(tp)
                seen_perms.add(tp)

        is_honeycomb_cubic = sp.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3")
        for perm in cand_automs:
            o3_est, is_imp = _estimate_spatial_orthogonal_matrix(pos, perm, b_vecs, t_periods)
            r_cands: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
            if o3_est is not None:
                # Axial-vector rule: R_g = (det O_g) * O_g in SO(3)!
                det_o = 1.0 if float(np.linalg.det(o3_est)) >= 0.0 else -1.0
                r_axial = det_o * o3_est
                r_cands.append(r_axial)
                if is_honeycomb_cubic:
                    # Convert in-plane crystal O_g -> cubic Kitaev spin axes via CRYST_TO_CUBIC_MATRIX
                    r_cub = CRYST_TO_CUBIC_MATRIX.T @ r_axial @ CRYST_TO_CUBIC_MATRIX
                    r_cands.append(r_cub)

            solved = _solve_coupled_spin_so3_for_permutation(
                perm=perm,
                bonds=bonds,
                fields=fields,
                candidate_rotations=r_cands,
                base_pauli_dict=base_pauli_dict,
                h_tab=h_tab,
                energy_scale_meV=e_scale,
                tol=tol,
            )
            if solved is not None:
                r_g, err_mev = solved
                verified_group_elems.append((perm, r_g, o3_est, is_imp, err_mev))
                if float(np.max(np.abs(r_g - np.eye(3)))) <= 1.0e-8:
                    pure_spatial_perms.append(perm)

    # Fallback translation subgroup discovery for tilted clusters (e.g. bernu_12!)
    if not t_periods and len(pure_spatial_perms) > 1 and not sp.vacancy_sites:
        t_periods, t_perms = _extract_abelian_translation_subgroup_from_automorphisms(n_sites, pure_spatial_perms)

    t_order = 1
    for p_len in t_periods:
        t_order *= int(p_len)

    # Moriya centrosymmetric bond DM audit: check any discovered spatial inversion (O_g ~ -I or order-2 bond swap with R_g = +I)
    moriya_audit: List[Dict[str, Any]] = []
    for perm, r_g, o3_est, is_imp, _ in verified_group_elems:
        if is_imp and o3_est is not None and float(np.max(np.abs(r_g - np.eye(3)))) <= 1.0e-7:
            for (u, v), jm in bonds.items():
                if int(perm[u]) == v and int(perm[v]) == u:
                    ja = 0.5 * (jm - jm.T)
                    dm_norm = float(np.linalg.norm([ja[1, 2], ja[2, 0], ja[0, 1]]))
                    moriya_audit.append(
                        {
                            "bond": [int(u), int(v)],
                            "inversion_swapped": True,
                            "dm_norm_meV": dm_norm,
                            "moriya_zero_dm_satisfied": bool(dm_norm <= 1.0e-9),
                        }
                    )
            break

    # Audit U(1)_{n_hat} commutativity for every discovered spatial / spin-space operation (Reviewer P1-4!)
    n_hat_arr = None if u1_axis is None else np.asarray(u1_axis, dtype=np.float64)
    stab_count = 0
    has_u1_rev = (cont_spin == "SU(2)")

    generators_out: List[SymmetryGenerator] = []
    t_perm_set = set(t_perms)
    for ax_i, tp in enumerate(t_perms):
        generators_out.append(
            SymmetryGenerator(
                name=f"T_{ax_i}",
                kind="translation",
                site_permutation=tp,
                spatial_orthogonal_O3=np.eye(3, dtype=np.float64),
                spin_rotation_SO3=np.eye(3, dtype=np.float64),
                is_improper_spatial=False,
                preserves_u1_axis=True,
                reverses_u1_axis=False,
                order=t_periods[ax_i],
                commutator_residual_meV=0.0,
            )
        )

    # Select concise non-translation point-group / spin-space generators & count U(1) stabilizer subgroup
    ident_perm = tuple(range(n_sites))
    pt_added = 0
    for perm, r_g, o3_est, is_imp, err_mev in verified_group_elems:
        if n_hat_arr is None or cont_spin == "SU(2)":
            pres_u1 = True
            rev_u1 = False
        else:
            rn = r_g @ n_hat_arr
            pres_u1 = float(np.linalg.norm(rn - n_hat_arr)) <= 1.0e-7
            rev_u1 = float(np.linalg.norm(rn + n_hat_arr)) <= 1.0e-7
            if rev_u1:
                has_u1_rev = True
        if pres_u1:
            stab_count += 1

        if perm == ident_perm or perm in t_perm_set:
            continue
        if pt_added < 8:
            is_soc = float(np.max(np.abs(r_g - np.eye(3)))) > 1.0e-7
            ord_p = _permutation_order(perm)
            ord_r = _matrix_order(r_g) if is_soc else 1
            lcm_ord = (ord_p * ord_r) // math.gcd(ord_p, ord_r)
            g_kind = "spin_space_group" if is_soc else "point_group"
            g_name = (
                f"improper_{g_kind}_{pt_added}"
                if is_imp
                else f"proper_{g_kind}_{pt_added}"
            )
            generators_out.append(
                SymmetryGenerator(
                    name=g_name,
                    kind=g_kind,
                    site_permutation=perm,
                    spatial_orthogonal_O3=o3_est,
                    spin_rotation_SO3=r_g,
                    is_improper_spatial=is_imp,
                    preserves_u1_axis=pres_u1,
                    reverses_u1_axis=rev_u1,
                    order=lcm_ord,
                    commutator_residual_meV=err_mev,
                )
            )
            pt_added += 1

    # Also check pure internal pi-rotation reversing U(1) axis when cont_spin == "U(1)" and not yet found
    if cont_spin == "U(1)" and n_hat_arr is not None and not has_u1_rev:
        # Test C2 around e1 axis of R_align (perpendicular to n_hat!)
        e1_perp = r_align[:, 0]
        r_flip = 2.0 * np.outer(e1_perp, e1_perp) - np.eye(3, dtype=np.float64)
        conj_flip = _transform_pauli_table_by_perm_and_so3(
            h_tab, site_perm=None, r_so3=r_flip, mode="active_conjugation", weight_scale=e_scale
        )
        err_flip = _pauli_conjugation_diff_norm(base_pauli_dict, conj_flip)
        if err_flip <= float(tol):
            has_u1_rev = True
            generators_out.append(
                SymmetryGenerator(
                    name="spin_flip_perp_C2",
                    kind="internal_discrete",
                    site_permutation=ident_perm,
                    spatial_orthogonal_O3=np.eye(3, dtype=np.float64),
                    spin_rotation_SO3=r_flip,
                    is_improper_spatial=False,
                    preserves_u1_axis=False,
                    reverses_u1_axis=True,
                    order=2,
                    commutator_residual_meV=err_flip,
                )
            )

    for idx_z, p_rec in enumerate(pauli_z2_gens[:6]):
        generators_out.append(
            SymmetryGenerator(
                name=f"pauli_Z2_{idx_z}_w{p_rec['weight']}",
                kind="pauli_z2",
                site_permutation=None,
                spatial_orthogonal_O3=None,
                spin_rotation_SO3=None,
                is_improper_spatial=False,
                preserves_u1_axis=bool(p_rec["is_diagonal_z"]),
                reverses_u1_axis=False,
                order=2,
                commutator_residual_meV=float(p_rec["commutator_residual_meV"]),
                pauli_string=str(p_rec["pauli_string"]),
            )
        )

    total_sp_ord = max(1, len(verified_group_elems), t_order)
    stab_ord = max(1, stab_count, t_order)
    return SymmetryDiscoveryReport(
        model_family=sp.family,
        hilbert_kind="spin_half",
        num_sites=n_sites,
        local_dim=2,
        total_hilbert_dim=1 << n_sites,
        energy_unit=e_unit,
        continuous_spin_symmetry=cont_spin,
        conserved_u1_axis=u1_axis,
        u1_alignment_rotation_SO3=r_align,
        continuous_spin_commutator_singular_values_meV=svals_rot,
        particle_number_symmetry="none",
        time_reversal_conserved=tr_conserved,
        time_reversal_breaking_norm_meV=tr_break_norm,
        kramers_sign=kramers_sgn,
        translation_periods=t_periods,
        translation_group_order=t_order,
        point_or_spin_space_group_order=total_sp_ord,
        u1_stabilizer_spatial_group_order=stab_ord,
        has_u1_axis_reversing_symmetry=has_u1_rev,
        termwise_pauli_z2_generators=pauli_z2_gens,
        moriya_centrosymmetric_dm_audit=moriya_audit,
        generators=generators_out,
        notes=notes,
    )


# ============================================================================
# 3. Layer 2: Vectorized Bloch + Runtime-Audited Little-Group + SU(2) Irreps
# ============================================================================


def _permute_bitstates_spin_half(
    states: np.ndarray,
    num_sites: int,
    perm: Sequence[int],
    *,
    use_cpp: bool = True,
) -> np.ndarray:
    """
    Vectorized action of site permutation `U_perm |s>` on big-endian computational basis integers
    `states` (`bit (N - 1 - j)` is site `j`): bit at site `j` moves to site `perm[j]`.
    """
    cpp_mod = _try_load_symmetry_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and num_sites <= 31:
        st_u32 = np.ascontiguousarray(states, dtype=np.uint32)
        return cpp_mod.permute_bitstates_u32_cpp(st_u32, int(num_sites), [int(x) for x in perm])
    out = np.zeros_like(states)
    for j in range(num_sites):
        j_new = int(perm[j])
        shift_old = num_sites - 1 - j
        shift_new = num_sites - 1 - j_new
        bits = (states >> shift_old) & np.uint32(1)
        out |= bits << shift_new
    return out


def _build_spin_half_ambient_sparse_coo(
    h_tab: PauliSumTable,
    states: np.ndarray,
    energy_scale_meV: float,
    *,
    use_cpp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds a fast vectorized sparse action `(diag_real, row_idx, col_idx, off_vals)` of a `PauliSumTable`
    restricted to a sorted computational basis subset `states` (`dim = len(states)`).
    Works identically for both `U(1)_{S^z}` sectors (`states = B_{n_down}`) and full `2^N` spaces!
    """
    n_q = int(h_tab.num_qubits)
    dim = int(states.size)
    is_full = dim == (1 << n_q)
    sw = np.ascontiguousarray(float(energy_scale_meV) * h_tab.signed_weights(), dtype=np.float64)

    cpp_mod = _try_load_symmetry_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and n_q <= 30:
        if h_tab.num_terms == 0 or dim == 0:
            return (
                np.zeros(dim, dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.complex128),
            )
        shifts = np.uint32(1) << np.arange(n_q - 1, -1, -1, dtype=np.uint32)
        xb_u32 = h_tab.x_bits.astype(np.uint32, copy=False)
        zb_u32 = h_tab.z_bits.astype(np.uint32, copy=False)
        x_masks = np.ascontiguousarray(np.sum(xb_u32 * shifts[None, :], axis=1, dtype=np.uint32))
        z_masks = np.ascontiguousarray(np.sum(zb_u32 * shifts[None, :], axis=1, dtype=np.uint32))
        y_counts = np.ascontiguousarray(np.sum((xb_u32 & zb_u32), axis=1, dtype=np.int32))
        st_u32 = np.ascontiguousarray(states, dtype=np.uint32)
        return cpp_mod.build_spin_half_ambient_coo_cpp(n_q, x_masks, z_masks, y_counts, sw, st_u32)

    diag = np.zeros(dim, dtype=np.float64)
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []

    for m_i in range(h_tab.num_terms):
        w = float(sw[m_i])
        if abs(w) <= 1.0e-15:
            continue
        xb = h_tab.x_bits[m_i]
        zb = h_tab.z_bits[m_i]
        x_mask = np.uint32(0)
        z_mask = np.uint32(0)
        n_y = 0
        for q in range(n_q):
            sh = n_q - 1 - q
            xq, zq = int(xb[q]), int(zb[q])
            if xq:
                x_mask |= np.uint32(1 << sh)
            if zq:
                z_mask |= np.uint32(1 << sh)
            if xq and zq:
                n_y += 1

        if x_mask == 0:
            if z_mask == 0:
                diag += w
            else:
                par = np.bitwise_count(states & z_mask) & np.uint32(1)
                diag += np.where(par == 0, w, -w)
            continue

        # Off-diagonal Pauli string P = X^{x_mask} Z^{z_mask} with Y = i X Z convention:
        # On |s>, Z^z |s> = (-1)^{popcount(s & z_mask)} |s>, then X^x flips to |s ^ x_mask>,
        # with factor (+i)^{n_y}? Check single Y on |0> (up) and |1> (down):
        # Y |0> = +i |1>; with Y = (x=1,z=1): z_mask on |0> gives +1, then X gives |1>, so factor is +i!
        # Y |1> = -i |0>; z_mask on |1> gives -1, times +i = -i |0>! Exact (+i)^{n_y}!
        phase_y = (1.0j ** (n_y % 4)) * w
        z_par = np.bitwise_count(states & z_mask) & np.uint32(1)
        amps = np.where(z_par == 0, phase_y, -phase_y)
        targets = states ^ x_mask
        if is_full:
            rows_l.append(targets.astype(np.int64))
            cols_l.append(np.arange(dim, dtype=np.int64))
            vals_l.append(amps.astype(np.complex128))
        else:
            pos = np.searchsorted(states, targets)
            valid = (pos < dim) & (states[np.minimum(pos, dim - 1)] == targets)
            if np.any(valid):
                rows_l.append(pos[valid].astype(np.int64))
                cols_l.append(np.flatnonzero(valid).astype(np.int64))
                vals_l.append(amps[valid].astype(np.complex128))

    if rows_l:
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        v_all = np.concatenate(vals_l)
    else:
        r_all = np.empty(0, dtype=np.int64)
        c_all = np.empty(0, dtype=np.int64)
        v_all = np.empty(0, dtype=np.complex128)
    return diag, r_all, c_all, v_all


_SPARSE_APPLY_BUFFER_BYTES: int = 128 * 1024 * 1024


def _apply_sparse_coo_to_isometry(
    diag: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    off_vals: np.ndarray,
    v_iso: np.ndarray,
    *,
    use_cpp: bool = True,
) -> np.ndarray:
    """Evaluates `H @ V` for `V` of shape `(D_ambient, r)` in `O((D_ambient + nnz) * r)`."""
    cpp_mod = _try_load_symmetry_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        return cpp_mod.apply_sparse_coo_to_isometry_cpp(diag, row_idx, col_idx, off_vals, v_iso)
    hv = diag[:, None].astype(np.complex128) * v_iso.astype(np.complex128)
    n_nz = int(row_idx.size)
    if n_nz > 0:
        # Bound the `(nnz_chunk, r)` gather buffer (~128 MiB) instead of materializing all `nnz * r` entries at once
        r_cols = max(1, int(v_iso.shape[1]))
        chunk = max(1, _SPARSE_APPLY_BUFFER_BYTES // (16 * r_cols))
        for lo in range(0, n_nz, chunk):
            hi = min(n_nz, lo + chunk)
            np.add.at(hv, row_idx[lo:hi], off_vals[lo:hi, None] * v_iso[col_idx[lo:hi], :])
    return hv


def _dense_from_sparse_coo(
    diag: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    off_vals: np.ndarray,
) -> np.ndarray:
    """Scatters `(diag, COO off-diagonals)` into a dense `(D, D)` complex matrix in `O(D^2 + nnz)` memory."""
    dim = int(diag.size)
    h_dense = np.zeros((dim, dim), dtype=np.complex128)
    h_dense[np.arange(dim), np.arange(dim)] = diag
    if row_idx.size > 0:
        np.add.at(h_dense, (row_idx, col_idx), off_vals)
    return h_dense


def _build_translation_bloch_isometries(
    states: np.ndarray,
    num_sites: int,
    periods: Tuple[int, ...],
    elem_perms: Tuple[Tuple[int, ...], ...],
    *,
    fold_neg_k: bool,
    use_cpp: bool = True,
) -> List[Tuple[Tuple[int, ...], int, np.ndarray]]:
    """
    Constructs exact orthonormal Bloch basis matrices `V_k` (`shape (D_ambient, dim_k)`) across all
    discrete momenta `m_tuple in prod_mu {0 .. L_mu - 1}` via orbit representatives!
    Convention: `U_R |psi_k> = exp(+i k . R) |psi_k>`, i.e.,
        `|rep, k> = (1 / sqrt(|O| * |Stab|)) sum_{R in T} exp(-i k . R) |R(rep)>`.
    Returns list of `(m_tuple, paired_k_degeneracy, V_k)`.
    """
    dim = int(states.size)
    if not periods or dim == 0:
        return [((), 1, np.eye(dim, dtype=np.complex128))]

    cpp_mod = _try_load_symmetry_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and num_sites <= 31:
        st_u32 = np.ascontiguousarray(states, dtype=np.uint32)
        return list(
            cpp_mod.build_translation_bloch_isometries_cpp(
                st_u32,
                int(num_sites),
                [int(L) for L in periods],
                [[int(x) for x in p] for p in elem_perms],
                bool(fold_neg_k),
            )
        )

    # Enumerate all group elements r_tuple in prod_mu range(L_mu) and their state index maps `img[g, idx]`
    from itertools import product

    r_tuples = list(product(*(range(L) for L in periods)))
    n_g = len(r_tuples)

    # Precompute elementary permutation index maps on `states`: elem_idx_map[ax][idx] -> target_idx
    elem_maps: List[np.ndarray] = []
    for p_ax in elem_perms:
        t_states = _permute_bitstates_spin_half(states, num_sites, p_ax)
        idx_map = np.searchsorted(states, t_states).astype(np.int32)
        elem_maps.append(idx_map)

    # Build full translation table `trans_table` of shape (n_g, dim): row g is T^r(idx)
    trans_table = np.zeros((n_g, dim), dtype=np.int32)
    for g_i, r_tup in enumerate(r_tuples):
        cur = np.arange(dim, dtype=np.int32)
        for ax, power in enumerate(r_tup):
            em = elem_maps[ax]
            for _ in range(power):
                cur = em[cur]
        trans_table[g_i] = cur

    # Partition basis indices `0 .. dim-1` into disjoint translation orbits (canonical representative = min index)
    rep_of_state = np.min(trans_table, axis=0)  # (dim,)
    unique_reps = np.unique(rep_of_state)

    # Group orbits by stabilizer pattern for instant vectorized character norm checks
    # For each orbit representative `rep`: orbit_images = trans_table[:, rep] (length n_g)
    rep_images = trans_table[:, unique_reps]  # (n_g, n_orbits)
    n_orbits = int(unique_reps.size)

    m_tuples = list(product(*(range(L) for L in periods)))
    r_arr = np.asarray(r_tuples, dtype=np.float64)  # (n_g, d_lat)
    l_arr = np.asarray(periods, dtype=np.float64)

    visited_m: set[Tuple[int, ...]] = set()
    out_list: List[Tuple[Tuple[int, ...], int, np.ndarray]] = []

    for m_tup in m_tuples:
        if m_tup in visited_m:
            continue
        neg_m = tuple((-m_tup[ax]) % periods[ax] for ax in range(len(periods)))
        if fold_neg_k and neg_m != m_tup:
            visited_m.add(m_tup)
            visited_m.add(neg_m)
            k_deg = 2
        else:
            visited_m.add(m_tup)
            k_deg = 1

        # Phase chi_k(R)^* = exp(-2 pi i sum_ax (m_ax * r_ax / L_ax))
        m_frac = np.asarray(m_tup, dtype=np.float64) / l_arr
        phases = np.exp(-2.0j * math.pi * (r_arr @ m_frac))  # (n_g,)

        # Check stabilizer cancellation: on rep_j, stabilizer elements have rep_images[g, j] == unique_reps[j]
        is_stab = rep_images == unique_reps[None, :]  # (n_g, n_orbits)
        stab_sums = phases @ is_stab.astype(np.complex128)  # (n_orbits,)
        stab_sizes = np.sum(is_stab, axis=0).astype(np.float64)  # |Stab(rep)|

        # Compatible orbits have |stab_sum| == stab_size (incompatible ones have |stab_sum| ~ 0)
        compat_mask = np.abs(stab_sums) > 0.5 * stab_sizes
        compat_js = np.flatnonzero(compat_mask)
        if compat_js.size == 0:
            continue

        dim_k = int(compat_js.size)
        v_k = np.zeros((dim, dim_k), dtype=np.complex128)
        # Normalization: sum_{g in T} phases[g] |g(rep)> visits each distinct orbit element |Stab| times,
        # and there are |Orbit| = n_g / |Stab| distinct elements, so ||sum_g phases[g] |g(rep)>||^2 = |Orbit| * |Stab|^2 = n_g * |Stab|!
        norms = np.sqrt(float(n_g) * stab_sizes[compat_js])
        imgs_c = rep_images[:, compat_js]  # (n_g, dim_k)
        cols_grid = np.broadcast_to(np.arange(dim_k, dtype=np.int64)[None, :], (n_g, dim_k))
        weights_grid = (phases[:, None] / norms[None, :])
        np.add.at(v_k, (imgs_c.ravel(), cols_grid.ravel()), weights_grid.ravel())
        out_list.append((m_tup, k_deg, v_k))

    return out_list


def _compute_finite_group_character_table(
    mult_table: np.ndarray,
    inv_table: np.ndarray,
) -> Tuple[List[int], np.ndarray, bool]:
    """
    Computes the irreducible representation dimensions `[d_0, ..., d_{K-1}]` and character matrix
    `chi[lambda, g]` (`shape (K, |G|)`) of a finite group `G` from its multiplication table via
    simultaneous Hermitian diagonalization of the Burnside class-sum algebra.

    Returns `(irrep_dims, chi_matrix, verified_ok)` with explicit runtime orthogonality verification!
    """
    order_g = int(mult_table.shape[0])
    if order_g == 1:
        return [1], np.ones((1, 1), dtype=np.complex128), True

    # 1. Partition G into conjugacy classes C_0, ..., C_{K-1}
    class_of = [-1] * order_g
    classes: List[List[int]] = []
    for h in range(order_g):
        if class_of[h] >= 0:
            continue
        cls_set: set[int] = set()
        for g in range(order_g):
            gh = int(mult_table[g, h])
            ghg = int(mult_table[gh, inv_table[g]])
            cls_set.add(ghg)
        c_list = sorted(cls_set)
        c_idx = len(classes)
        for el in c_list:
            class_of[el] = c_idx
        classes.append(c_list)

    k_cls = len(classes)
    c_sizes = np.array([float(len(c)) for c in classes], dtype=np.float64)

    # 2. Class multiplication constants N_{r, s}^t: |C_t| N_{r, s}^t = #{(g in C_r, h in C_s) : gh in C_t}
    # Build orthonormal-class-basis matrices M_tilde[r][t, s] = sqrt(|C_t| / |C_s|) N_{r, s}^t
    comm_herms: List[np.ndarray] = []
    for r in range(k_cls):
        counts = np.zeros((k_cls, k_cls), dtype=np.float64)  # counts[t, s] = #{(g in C_r, h in C_s): gh in C_t}
        for g in classes[r]:
            for s in range(k_cls):
                for h in classes[s]:
                    t = class_of[int(mult_table[g, h])]
                    counts[t, s] += 1.0
        # N_{r, s}^t = counts[t, s] / |C_t| -> M_tilde[t, s] = counts[t, s] / sqrt(|C_t| * |C_s|)
        denom = np.sqrt(np.outer(c_sizes, c_sizes))
        m_tilde = counts / denom
        h_plus = 0.5 * (m_tilde + m_tilde.T)
        h_minus = -0.5j * (m_tilde - m_tilde.T)  # Hermitian: (M - M^T) / (2i)
        comm_herms.append(h_plus.astype(np.complex128))
        if float(np.max(np.abs(m_tilde - m_tilde.T))) > 1.0e-12:
            comm_herms.append(h_minus)

    # 3. Iterative simultaneous diagonalization of commuting K x K Hermitian matrices (zero random collision risk!)
    subspaces: List[np.ndarray] = [np.eye(k_cls, dtype=np.complex128)]
    for h_op in comm_herms:
        next_subs: List[np.ndarray] = []
        for basis in subspaces:
            if basis.shape[1] == 1:
                next_subs.append(basis)
                continue
            h_sub = basis.conj().T @ h_op @ basis
            h_sub = 0.5 * (h_sub + h_sub.conj().T)
            vals, vecs = np.linalg.eigh(h_sub)
            # Group eigenvalues differing by <= 1e-8
            start = 0
            for idx in range(1, vals.size + 1):
                if idx == vals.size or abs(float(vals[idx] - vals[start])) > 1.0e-7:
                    next_subs.append(basis @ vecs[:, start:idx])
                    start = idx
        subspaces = next_subs
        if all(b.shape[1] == 1 for b in subspaces):
            break

    if len(subspaces) != k_cls or any(b.shape[1] != 1 for b in subspaces):
        return [], np.zeros((0, order_g), dtype=np.complex128), False

    # 4. Extract omega_r^{(lambda)} = |C_r| chi_lambda(C_r) / d_lambda from M_tilde_r v = omega_r v
    m_raw_list: List[np.ndarray] = []
    for r in range(k_cls):
        counts = np.zeros((k_cls, k_cls), dtype=np.float64)
        for g in classes[r]:
            for s in range(k_cls):
                for h in classes[s]:
                    counts[class_of[int(mult_table[g, h])], s] += 1.0
        m_raw_list.append(counts / np.sqrt(np.outer(c_sizes, c_sizes)))

    dims_out: List[int] = []
    chi_cls = np.zeros((k_cls, k_cls), dtype=np.complex128)
    for lam, b_vec in enumerate(subspaces):
        v = b_vec[:, 0]
        v = v / float(np.linalg.norm(v))
        omegas = np.array([complex(np.vdot(v, m_raw_list[r] @ v)) for r in range(k_cls)], dtype=np.complex128)
        inv_d2 = float(np.sum((np.abs(omegas) ** 2) / c_sizes)) / float(order_g)
        if inv_d2 <= 1.0e-12:
            return [], np.zeros((0, order_g), dtype=np.complex128), False
        d_est = 1.0 / math.sqrt(inv_d2)
        d_int = int(round(d_est))
        if d_int < 1 or abs(d_est - float(d_int)) > 1.0e-4:
            return [], np.zeros((0, order_g), dtype=np.complex128), False
        dims_out.append(d_int)
        chi_cls[lam, :] = (float(d_int) / c_sizes) * omegas

    # Put trivial irrep (chi == 1 everywhere) first for deterministic labeling G0, G1, ...
    order_irreps = sorted(
        range(k_cls),
        key=lambda l_i: (0 if float(np.max(np.abs(chi_cls[l_i] - 1.0))) < 1.0e-6 else 1, dims_out[l_i], -float(np.real(np.sum(chi_cls[l_i])))),
    )
    dims_out = [dims_out[i] for i in order_irreps]
    chi_cls = chi_cls[order_irreps, :]

    # 5. Strict runtime verification: sum d_lambda^2 == |G| and character row orthogonality!
    if sum(d * d for d in dims_out) != order_g:
        return [], np.zeros((0, order_g), dtype=np.complex128), False

    gram_chi = (chi_cls * c_sizes[None, :]) @ chi_cls.conj().T / float(order_g)
    if float(np.max(np.abs(gram_chi - np.eye(k_cls)))) > 1.0e-7:
        return [], np.zeros((0, order_g), dtype=np.complex128), False

    chi_full = np.zeros((k_cls, order_g), dtype=np.complex128)
    for g in range(order_g):
        chi_full[:, g] = chi_cls[:, class_of[g]]
    return dims_out, chi_full, True


def _split_block_by_little_group(
    v_k: np.ndarray,
    h_k: np.ndarray,
    states: np.ndarray,
    num_sites: int,
    little_group_ops: Sequence[Tuple[Tuple[int, ...], float]],  # (perm, global_z_rot_angle_rad)
    n_down: int | None,
    *,
    fold_multidim_partners: bool,
    tol: float,
    fallback_notes: List[str],
) -> List[Tuple[str, int, int, np.ndarray, np.ndarray]]:
    """
    Splits a translation-projected subspace `(V_k, H_k)` using a candidate little group `G_k` of
    `U(1)`-preserving monomial operations `(perm, phi_z)`:
      1. Builds the actual projected unitary matrices `rho_k(g) = V_k^dag U_g V_k` (`dim_k x dim_k`),
      2. Audits unitarity, `[rho_k(g), H_k] == 0`, AND non-projective linear group closure
         `max_{g1, g2} ||rho_k(g1) rho_k(g2) - rho_k(g1 g2)|| <= 10^{-8}` (Reviewer P0-2!),
      3. When linear closure & character orthogonality hold, projects onto exact irreducible
         subspaces `P_lambda = (d_lambda / |G_k|) sum_g chi_lambda(g)^* rho_k(g)` (further splitting
         `d_lambda >= 2` partner rows via a commuting cyclic element so `fold_multidim_partners=True`
         keeps 1 partner with `degeneracy *= d_lambda` while `fold_multidim_partners=False` keeps
         all `d_lambda` partner rows of smaller size `m_lambda`!),
      4. Whenever a projective factor system (`omega_k != 1`) or numerical collision occurs,
         falls back deterministically to a single verified commuting cyclic operator `rho_k(g_0)`!

    Returns list of `(irrep_tag, irrep_dim, partner_fold_deg, V_sub_in_ambient, H_sub)`.
    """
    dim_k = int(v_k.shape[1])
    if dim_k <= 1 or len(little_group_ops) <= 1:
        return [("G0", 1, 1, v_k, h_k)]

    # Build projected matrices rho_k(g) and filter strictly to operations leaving V_k invariant & commuting with H_k
    valid_ops: List[Tuple[Tuple[int, ...], np.ndarray]] = []
    seen_mats: List[np.ndarray] = []
    two_sz = 0 if n_down is None else (num_sites - 2 * int(n_down))

    for perm, phi_z in little_group_ops:
        t_states = _permute_bitstates_spin_half(states, num_sites, perm)
        idx_map = np.searchsorted(states, t_states)
        if np.any(idx_map >= states.size) or np.any(states[np.minimum(idx_map, states.size - 1)] != t_states):
            continue
        # u(R_z(phi)) = exp(-i (phi/2) sigma^z) -> phase on sector `2 S_tot^z` is exp(-i * 0.5 * phi * two_sz)
        phase_g = complex(np.exp(-0.5j * float(phi_z) * float(two_sz)))
        # (U_g V_k)[target_idx, col] = phase_g * V_k[src_idx, col] -> V_k^dag (U_g V_k) = phase_g * V_k[idx_map, :]^dag @ V_k?
        # Check: (U_g |s_j>) = phase_g |s_{idx_map[j]}>, so <v_a | U_g | v_b> = sum_j conj(V[idx_map[j], a]) * phase_g * V[j, b]!
        rho = phase_g * (v_k[idx_map, :].conj().T @ v_k)
        if float(np.max(np.abs(rho.conj().T @ rho - np.eye(dim_k)))) > 1.0e-7:
            continue
        if float(np.linalg.norm(rho @ h_k - h_k @ rho, ord="fro")) > max(1.0e-7, 10.0 * tol):
            continue
        # Deduplicate operations acting identically on V_k (e.g. translations already absorbed into V_k!)
        if any(float(np.max(np.abs(rho - prev))) <= 1.0e-7 for prev in seen_mats):
            continue
        seen_mats.append(rho)
        valid_ops.append((perm, rho))

    n_gk = len(valid_ops)
    if n_gk <= 1:
        return [("G0", 1, 1, v_k, h_k)]

    # Audit exact non-projective linear group closure on the actual matrices rho_k(g)!
    mult_tab = np.full((n_gk, n_gk), -1, dtype=np.int32)
    inv_tab = np.full(n_gk, -1, dtype=np.int32)
    closure_ok = True
    ident_idx = -1
    for i in range(n_gk):
        if float(np.max(np.abs(valid_ops[i][1] - np.eye(dim_k)))) <= 1.0e-7:
            ident_idx = i
            break
    if ident_idx < 0:
        closure_ok = False

    if closure_ok:
        for i in range(n_gk):
            for j in range(n_gk):
                prod = valid_ops[i][1] @ valid_ops[j][1]
                found = -1
                for m in range(n_gk):
                    if float(np.max(np.abs(prod - valid_ops[m][1]))) <= 1.0e-6:
                        found = m
                        break
                if found < 0:
                    closure_ok = False
                    break
                mult_tab[i, j] = found
                if found == ident_idx:
                    inv_tab[i] = j
            if not closure_ok or inv_tab[i] < 0:
                closure_ok = False
                break

    if closure_ok:
        irrep_dims, chi_mat, char_ok = _compute_finite_group_character_table(mult_tab, inv_tab)
        if char_ok:
            blocks_cand: List[Tuple[str, int, int, np.ndarray, np.ndarray]] = []
            dim_acc = 0
            leak_ok = True
            for lam, d_lam in enumerate(irrep_dims):
                p_lam = np.zeros((dim_k, dim_k), dtype=np.complex128)
                for g_i in range(n_gk):
                    p_lam += (float(d_lam) / float(n_gk)) * np.conj(chi_mat[lam, g_i]) * valid_ops[g_i][1]
                p_lam = 0.5 * (p_lam + p_lam.conj().T)
                evals_p, evecs_p = np.linalg.eigh(p_lam)
                # Projectors have eigenvalues in {0, 1}
                if np.any((evals_p > 1.0e-4) & (evals_p < 1.0 - 1.0e-4)):
                    leak_ok = False
                    break
                keep_cols = np.flatnonzero(evals_p > 0.5)
                if keep_cols.size == 0:
                    continue
                if d_lam > 1 and (int(keep_cols.size) % d_lam != 0):
                    leak_ok = False
                    break
                q_iso = evecs_p[:, keep_cols]  # (dim_k, d_lam * m_lam)

                if d_lam == 1:
                    v_sub = v_k @ q_iso
                    h_sub = q_iso.conj().T @ h_k @ q_iso
                    h_sub = 0.5 * (h_sub + h_sub.conj().T)
                    blocks_cand.append((f"G{lam}", 1, 1, v_sub, h_sub))
                    dim_acc += int(keep_cols.size)
                else:
                    # Try splitting d_lam partner rows using a single non-scalar element rho_k(g_split)
                    m_lam = int(keep_cols.size) // d_lam
                    partner_bases: List[np.ndarray] | None = None
                    for g_i in range(n_gk):
                        rho_sub = q_iso.conj().T @ valid_ops[g_i][1] @ q_iso
                        # Normal unitary matrix: split via Hermitian combinations Re(e^{-i alpha} rho_sub)
                        h_test = 0.5 * ((1.0 - 0.37j) * rho_sub + (1.0 + 0.37j) * rho_sub.conj().T)
                        w_t, u_t = np.linalg.eigh(h_test)
                        clusters: List[np.ndarray] = []
                        st = 0
                        for idx_w in range(1, w_t.size + 1):
                            if idx_w == w_t.size or abs(float(w_t[idx_w] - w_t[st])) > 1.0e-5:
                                clusters.append(q_iso @ u_t[:, st:idx_w])
                                st = idx_w
                        if len(clusters) == d_lam and all(c.shape[1] == m_lam for c in clusters):
                            # Verify H_k has zero off-diagonal leakage out of every partner row!
                            if all(
                                float(np.linalg.norm((h_k @ c) - c @ (c.conj().T @ h_k @ c), ord="fro")) <= max(1.0e-7, 10.0 * tol)
                                for c in clusters
                            ):
                                partner_bases = clusters
                                break

                    if partner_bases is not None:
                        if fold_multidim_partners:
                            c0 = partner_bases[0]
                            h_sub = c0.conj().T @ h_k @ c0
                            h_sub = 0.5 * (h_sub + h_sub.conj().T)
                            blocks_cand.append((f"G{lam}(d={d_lam})", d_lam, d_lam, v_k @ c0, h_sub))
                            dim_acc += d_lam * m_lam
                        else:
                            for r_idx, cr in enumerate(partner_bases):
                                h_sub = cr.conj().T @ h_k @ cr
                                h_sub = 0.5 * (h_sub + h_sub.conj().T)
                                blocks_cand.append((f"G{lam}_r{r_idx}", d_lam, 1, v_k @ cr, h_sub))
                                dim_acc += m_lam
                    else:
                        v_sub = v_k @ q_iso
                        h_sub = q_iso.conj().T @ h_k @ q_iso
                        h_sub = 0.5 * (h_sub + h_sub.conj().T)
                        blocks_cand.append((f"G{lam}_iso", d_lam, 1, v_sub, h_sub))
                        dim_acc += int(keep_cols.size)

            if leak_ok and dim_acc == dim_k:
                return blocks_cand

    # Deterministic safe fallback (Reviewer P0-2): split by the single highest-order verified cyclic unitary!
    fallback_notes.append(
        "Projective factor system or degenerate class-sum encountered in little group; "
        "fell back to verified single-generator cyclic eigenspace decomposition."
    )
    best_rho = max(
        (op[1] for op in valid_ops if float(np.max(np.abs(op[1] - np.eye(dim_k)))) > 1.0e-6),
        key=lambda m: _matrix_order(m),
        default=None,
    )
    if best_rho is None:
        return [("G0", 1, 1, v_k, h_k)]

    h_cyc = 0.5 * ((1.0 - 0.41j) * best_rho + (1.0 + 0.41j) * best_rho.conj().T)
    w_c, u_c = np.linalg.eigh(h_cyc)
    cyc_blocks: List[Tuple[str, int, int, np.ndarray, np.ndarray]] = []
    st = 0
    c_id = 0
    for idx_w in range(1, w_c.size + 1):
        if idx_w == w_c.size or abs(float(w_c[idx_w] - w_c[st])) > 1.0e-5:
            q_c = u_c[:, st:idx_w]
            if float(np.linalg.norm((h_k @ q_c) - q_c @ (q_c.conj().T @ h_k @ q_c), ord="fro")) > max(1.0e-7, 10.0 * tol):
                return [("G0", 1, 1, v_k, h_k)]
            h_sub = q_c.conj().T @ h_k @ q_c
            h_sub = 0.5 * (h_sub + h_sub.conj().T)
            cyc_blocks.append((f"C{c_id}", 1, 1, v_k @ q_c, h_sub))
            c_id += 1
            st = idx_w
    return cyc_blocks


def _apply_s_plus_between_sz_sectors(
    states_src: np.ndarray,  # n_down = k (lower M = N - 2k)
    states_dst: np.ndarray,  # n_down = k - 1 (higher M + 2 = N - 2k + 2)
    num_sites: int,
    v_src: np.ndarray,  # (dim_src, r)
    *,
    site_weights: np.ndarray | None = None,
    use_cpp: bool = True,
) -> np.ndarray:
    """
    Applies `S_q^+ = sum_j site_weights[j] S_j^+` (`|down>=1 -> |up>=0`) to `v_src` (`n_down = k`),
    returning `(dim_dst, r)` in `states_dst` (`n_down = k - 1`) in `O(N * dim_src * r)`!
    """
    dim_dst = int(states_dst.size)
    r_cols = int(v_src.shape[1])
    if states_src.size == 0 or dim_dst == 0 or r_cols == 0:
        return np.zeros((dim_dst, r_cols), dtype=np.complex128)
    cpp_mod = _try_load_symmetry_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and num_sites <= 31:
        sw_opt = None if site_weights is None else np.ascontiguousarray(site_weights, dtype=np.complex128)
        return cpp_mod.apply_s_plus_between_sz_sectors_cpp(
            np.ascontiguousarray(states_src, dtype=np.uint32),
            np.ascontiguousarray(states_dst, dtype=np.uint32),
            int(num_sites),
            v_src,
            sw_opt,
        )
    out = np.zeros((dim_dst, r_cols), dtype=np.complex128)
    for j in range(num_sites):
        w_j = 1.0 + 0.0j if site_weights is None else complex(site_weights[j])
        if abs(w_j) <= 1.0e-15:
            continue
        bit_mask = np.uint32(1 << (num_sites - 1 - j))
        has_down = (states_src & bit_mask) != 0
        src_rows = np.flatnonzero(has_down)
        if src_rows.size == 0:
            continue
        flipped = states_src[src_rows] ^ bit_mask
        dst_rows = np.searchsorted(states_dst, flipped)
        out[dst_rows, :] += w_j * v_src[src_rows, :]
    return out


def build_irrep_decomposition(
    model_or_spec: Any,
    *,
    mode: str = "thermodynamics",
    use_su2: bool = True,
    use_translations: bool = True,
    use_point_group: bool = True,
    max_su2_sector_dim: int = 2500,
    max_hilbert_dim: int = 262144,
    energy_unit: str | None = None,
    g_tensor: np.ndarray | None = None,
    van_vleck_chi_emu_per_mol: np.ndarray | None = None,
    tol: float = 1.0e-10,
    use_cpp: bool = True,
) -> IrrepDecomposition:
    """
    Constructs a runtime-verified unitary block decomposition `H = (+)_b degeneracy_b * H_b`
    and emits a `SymmetryReductionCertificate`.

    - `mode="thermodynamics"`: folds verified `+/-k`, `+/-Sz`, `2S+1` `SU(2)` multiplets, and `d_lambda`
      multi-dimensional partner rows into `block.degeneracy` for maximum ground-state & thermal speed.
    - `mode="dynamics"`: unfolds `+/-k`, `+/-Sz`, and `d_lambda` partner rows so all momentum-transfer
      and spin-flip selection-rule targets exist directly as blocks (while retaining `SU(2)` Wigner-Eckart
      highest-weight reduction when `use_su2=True`).
    """
    t0 = time.perf_counter()
    if hasattr(model_or_spec, "to_spin_spec"):
        sp = model_or_spec.to_spin_spec(optimize_1d_ordering=False)
    elif isinstance(model_or_spec, (CrystalSpinGraph, FermionGraphModel)):
        sp = model_or_spec.to_spec()
    elif isinstance(model_or_spec, SpinModelSpec):
        sp = model_or_spec
    elif isinstance(model_or_spec, Mapping):
        sp = SpinModelSpec.from_dict(dict(model_or_spec))
    else:
        raise TypeError(f"Unsupported model_or_spec type {type(model_or_spec)!r}.")
    sp = _spec_in_user_site_order(sp)

    disc = discover_symmetries(sp, energy_unit=energy_unit, tol=tol)
    if disc.total_hilbert_dim > int(max_hilbert_dim):
        raise SolverRefusalError(
            f"Refusing full-spectrum IrrepDecomposition for total Hilbert dim = {disc.total_hilbert_dim} > "
            f"max_hilbert_dim ({max_hilbert_dim}); use CAMPS, Purification, METTS, or single-sector Lanczos.",
            {
                "solver": "IrrepDecomposition",
                "eligible": False,
                "total_hilbert_dim": disc.total_hilbert_dim,
                "recommended_alternatives": ["camps", "purification", "metts", "plateaus"],
            },
        )

    e_unit, e_scale = _resolve_energy_scale_mev(sp, energy_unit)
    g_base, vv_mat = _resolve_g_And_vv(
        sp, g_tensor_override=g_tensor, van_vleck_override_emu_per_mol=van_vleck_chi_emu_per_mol
    )
    mode_norm = str(mode).strip().lower()
    fold_sym = mode_norm != "dynamics"
    fallback_notes: List[str] = []

    # Safe fallback for non-spin-1/2 models (Spin-1, Fermion, Boson): delegate to exact U(1)/dense ambient blocks
    if disc.hilbert_kind != "spin_half":
        from .ftlm import _build_spin1_operators
        from .sectors import SectorDecomposition

        blocks_other: List[IrrepBlock] = []
        amb_other: Dict[Any, np.ndarray] = {}
        max_leak = 0.0
        if sp.is_spin1 and disc.conserved_u1_axis == (0.0, 0.0, 1.0):
            s_dec = SectorDecomposition.from_u1_sz(sp, energy_unit=e_unit, g_tensor=g_base, van_vleck_chi_emu_per_mol=vv_mat, tol=max(tol, 1e-11))
            max_leak = float(s_dec.commutator_leakage_norm)
            for sec in s_dec.sectors:
                two_sz = int(sec.label[0])
                if fold_sym and disc.has_u1_axis_reversing_symmetry and two_sz < 0:
                    continue
                deg_s = 2 if (fold_sym and disc.has_u1_axis_reversing_symmetry and two_sz > 0) else 1
                hm = sec.build_dense_h_meV()
                iso = np.eye(sec.dim, dtype=np.complex128)
                amb_other[two_sz] = sec.basis_states if sec.basis_states is not None else np.arange(sec.dim)
                blocks_other.append(
                    IrrepBlock(
                        index=len(blocks_other),
                        label=f"Spin1(2Sz={two_sz})",
                        dim=sec.dim,
                        degeneracy=deg_s,
                        irrep_dim=1,
                        quantum_numbers={"two_sz": two_sz},
                        h_dense_meV=hm,
                        ambient_key=two_sz,
                        isometry_in_ambient=iso,
                    )
                )
        elif sp.is_spin1:
            _, _, _, _, build_d = _build_spin1_operators(sp, energy_scale_meV=e_scale, g_tensor_override=g_base)
            assert build_d is not None
            hm = build_d()
            d_f = hm.shape[0]
            amb_other["full"] = np.arange(d_f)
            blocks_other.append(
                IrrepBlock(0, "Full", d_f, 1, 1, {}, hm, "full", np.eye(d_f, dtype=np.complex128))
            )
            fallback_notes.append("S^z is not conserved on this Spin-1 model; using unreduced Hilbert space.")
        else:
            # Fermion / Boson Pauli representation fallback
            h_tf, _, nat_f = build_pauli_hamiltonian(sp)
            const_f = 0.0
            if hasattr(nat_f, "physical_hamiltonian_pauli_table"):
                raw_f = nat_f.physical_hamiltonian_pauli_table()
                const_f = float(next((x for x in raw_f if isinstance(x, (int, float, np.floating))), 0.0))
            elif hasattr(nat_f, "build_pauli_hamiltonian"):
                raw_f = nat_f.build_pauli_hamiltonian(penalty_weight=0.0)
                const_f = float(next((x for x in raw_f if isinstance(x, (int, float, np.floating))), 0.0))
            d_f = 1 << int(h_tf.num_qubits)
            diag_f, r_f, c_f, v_f = _build_spin_half_ambient_sparse_coo(h_tf, np.arange(d_f, dtype=np.uint32), e_scale)
            iso_f = np.eye(d_f, dtype=np.complex128)
            hm = _apply_sparse_coo_to_isometry(diag_f, r_f, c_f, v_f, iso_f)
            hm = 0.5 * (hm + hm.conj().T) + e_scale * const_f * iso_f
            amb_other["full"] = np.arange(d_f, dtype=np.uint32)
            blocks_other.append(IrrepBlock(0, "Full", d_f, 1, 1, {}, hm, "full", iso_f))
            fallback_notes.append(f"Using ambient representation for {disc.hilbert_kind}; use SectorDecomposition for canonical fermion Green's functions.")

        pos_o, _, _ = _extract_lattice_geometry(sp, disc.num_sites)
        vac_set_o = set(int(v) for v in (sp.vacancy_sites or ()))
        if vac_set_o and pos_o.shape[0] > disc.num_sites:
            pos_o = np.asarray([pos_o[i] for i in range(pos_o.shape[0]) if i not in vac_set_o], dtype=np.float64)
        b_dims = [b.dim for b in blocks_other]
        max_b = max(b_dims) if b_dims else disc.total_hilbert_dim
        w_sum = sum(b.degeneracy * b.dim for b in blocks_other)
        mem_bytes = sum(int(b.h_dense_meV.nbytes + b.isometry_in_ambient.nbytes) for b in blocks_other)
        cert_o = SymmetryReductionCertificate(
            detected_symmetries=disc.summary_tags,
            verified_generators=[g.to_dict() for g in disc.generators],
            irrep_dimensions={b.label: b.irrep_dim for b in blocks_other},
            block_dimensions=b_dims,
            num_blocks=len(blocks_other),
            original_hilbert_dim=disc.total_hilbert_dim,
            largest_block=max_b,
            weighted_dimension_sum=w_sum,
            dimension_sum_verified=(w_sum == disc.total_hilbert_dim),
            dimension_reduction_ratio=float(disc.total_hilbert_dim) / float(max(1, max_b)),
            wall_time_speedup_ratio=None,
            basis_build_seconds=time.perf_counter() - t0,
            solver_seconds=0.0,
            peak_memory_bytes=mem_bytes,
            max_generator_commutator_meV=max((g.commutator_residual_meV for g in disc.generators), default=0.0),
            max_block_leakage_meV=max_leak,
            representation_scope="fallback_unreduced" if len(blocks_other) == 1 else "exact_unitary_irrep_blocks",
            fallback_notes=fallback_notes,
        )
        g_arr_o = np.broadcast_to(g_base[None, :, :], (disc.num_sites, 3, 3)).copy()
        return IrrepDecomposition(
            discovery=disc,
            blocks=tuple(blocks_other),
            certificate=cert_o,
            mode=mode_norm,
            uses_su2_highest_weight=False,
            ambient_bases=amb_other,
            aligned_g_per_site=g_arr_o,
            van_vleck_chi_emu_per_mol=vv_mat,
            site_positions=pos_o,
            bravais_vectors=None,
            translation_periods=(),
            translation_perms=(),
            energy_unit=e_unit,
            energy_scale_meV=e_scale,
            original_spec=sp,
        )

    # ---- Spin-1/2 Full Automatic Symmetry Reduction ----
    from .ftlm import _compact_vacancy_pauli_table

    h_tab_raw, _, _ = build_pauli_hamiltonian(sp)
    h_tab_raw = _compact_vacancy_pauli_table(h_tab_raw, sp)
    n_sites = int(h_tab_raw.num_qubits)
    r_align = disc.u1_alignment_rotation_SO3

    # Align Hamiltonian to conserved U(1)_{n_hat} axis if tilted
    if float(np.max(np.abs(r_align - np.eye(3)))) > 1.0e-13:
        aligned_dict = _transform_pauli_table_by_perm_and_so3(
            h_tab_raw, site_perm=None, r_so3=r_align, mode="frame_alignment", weight_scale=1.0
        )
        h_tab = _pauli_dict_to_table(n_sites, aligned_dict)
    else:
        h_tab = h_tab_raw

    g_aligned = g_base @ r_align
    g_per_site = np.broadcast_to(g_aligned[None, :, :], (n_sites, 3, 3)).copy()

    pos, _, _ = _extract_lattice_geometry(sp, n_sites)
    vac_set_pos = set(int(v) for v in (sp.vacancy_sites or ()))
    if sp.is_frustrated_2d_spin:
        pos_full = sp.to_frustrated_2d_model().site_positions.copy()
        if vac_set_pos and pos_full.shape[0] > n_sites:
            pos_full = np.asarray([pos_full[i] for i in range(pos_full.shape[0]) if i not in vac_set_pos], dtype=np.float64)
        pos = pos_full
    elif sp.family == "custom_spin_lattice" and sp.site_positions:
        pos_full = np.asarray(sp.site_positions, dtype=np.float64)
        if vac_set_pos and pos_full.shape[0] > n_sites:
            pos_full = np.asarray([pos_full[i] for i in range(pos_full.shape[0]) if i not in vac_set_pos], dtype=np.float64)
        pos = pos_full.reshape(n_sites, -1)
    elif vac_set_pos and pos.shape[0] > n_sites:
        pos = np.asarray([pos[i] for i in range(pos.shape[0]) if i not in vac_set_pos], dtype=np.float64)

    base_aligned_dict = _transform_pauli_table_by_perm_and_so3(
        h_tab, site_perm=None, r_so3=None, mode="active_conjugation", weight_scale=e_scale
    )
    t_periods, t_perms, b_vecs = (
        _extract_known_translations(sp, n_sites, base_aligned_dict, h_tab, e_scale, tol)
        if use_translations
        else ((), (), None)
    )
    if use_translations and not t_periods and disc.translation_periods:
        # Re-use discovered tilted-cluster translations (e.g. bernu_12)
        t_gens = [g for g in disc.generators if g.kind == "translation" and g.site_permutation is not None]
        if len(t_gens) == len(disc.translation_periods):
            t_periods = disc.translation_periods
            t_perms = tuple(g.site_permutation for g in t_gens if g.site_permutation is not None)

    # Collect U(1)-stabilizer monomial point-group / spin-space-group operations `(perm, phi_z)`!
    # In the aligned frame, `R'_g = R_align^T R_g R_align` preserves S^z iff R'_g = R_z(phi_z) (Reviewer P1-4!)
    u1_preserving_ops: List[Tuple[Tuple[int, ...], float]] = [(tuple(range(n_sites)), 0.0)]
    pure_spatial_ops_for_su2: List[Tuple[Tuple[int, ...], float]] = [(tuple(range(n_sites)), 0.0)]
    if use_point_group:
        # Reconstruct closure of discovered spatial/spin-space generators up to order 96
        seed_ops: List[Tuple[Tuple[int, ...], np.ndarray]] = []
        for g in disc.generators:
            if g.site_permutation is not None and g.spin_rotation_SO3 is not None and g.kind in ("translation", "point_group", "spin_space_group"):
                rp = r_align.T @ g.spin_rotation_SO3 @ r_align
                seed_ops.append((g.site_permutation, rp))
        # Close group (bounded by 96 elements)
        closed_ops: Dict[Tuple[int, ...], np.ndarray] = {tuple(range(n_sites)): np.eye(3, dtype=np.float64)}
        frontier = list(seed_ops)
        while frontier and len(closed_ops) < 96:
            p_cur, r_cur = frontier.pop()
            if p_cur not in closed_ops:
                closed_ops[p_cur] = r_cur
                for p_ex, r_ex in list(closed_ops.items()):
                    p1 = tuple(p_cur[p_ex[i]] for i in range(n_sites))
                    if p1 not in closed_ops:
                        frontier.append((p1, r_cur @ r_ex))
                    p2 = tuple(p_ex[p_cur[i]] for i in range(n_sites))
                    if p2 not in closed_ops:
                        frontier.append((p2, r_ex @ r_cur))

        for perm_g, rp in closed_ops.items():
            if perm_g == tuple(range(n_sites)):
                continue
            if float(np.max(np.abs(rp - np.eye(3)))) <= 1.0e-8:
                u1_preserving_ops.append((perm_g, 0.0))
                pure_spatial_ops_for_su2.append((perm_g, 0.0))
            elif disc.continuous_spin_symmetry in ("U(1)", "SU(2)"):
                # Check if rp is a pure rotation around +z: rp[2,2] == +1 and off-diagonal z entries == 0
                if abs(float(rp[2, 2]) - 1.0) <= 1.0e-7 and float(np.linalg.norm(rp[:2, 2])) <= 1.0e-7:
                    phi = math.atan2(float(rp[1, 0]), float(rp[0, 0]))
                    u1_preserving_ops.append((perm_g, phi))

    # Partition computational basis
    total_dim = 1 << n_sites
    all_states = np.arange(total_dim, dtype=np.uint32)
    has_u1 = disc.continuous_spin_symmetry in ("SU(2)", "U(1)")

    max_central_dim = math.comb(n_sites, n_sites // 2) if has_u1 else total_dim
    can_use_su2 = (
        bool(use_su2)
        and disc.continuous_spin_symmetry == "SU(2)"
        and max_central_dim <= int(max_su2_sector_dim)
    )
    if bool(use_su2) and disc.continuous_spin_symmetry == "SU(2)" and not can_use_su2:
        fallback_notes.append(
            f"Central magnetization sector dim {max_central_dim} exceeds max_su2_sector_dim={max_su2_sector_dim}; "
            "using fast U(1)_Sz x Translation x PointGroup decomposition."
        )

    # +k <-> -k folding must be justified by a symmetry acting INSIDE the block family being folded:
    #   - a unitary generator conjugating every translation into its inverse (g T g^-1 = T^-1) maps k -> -k;
    #     at fixed U(1) magnetization M it must also preserve the U(1) axis (otherwise it maps M -> -M too),
    #   - antiunitary time reversal maps (M, k) -> (-M, -k): it justifies the fold only where M -> -M is
    #     immaterial (no U(1) splitting, SU(2) multiplets, or the M = 0 sector). With e.g. a uniform DM
    #     vector E(M, k) != E(M, -k), so folding both +-k and +-M would double-count.
    def _inverts_all_translations(g_perm: Sequence[int] | None) -> bool:
        if g_perm is None or not t_perms:
            return False
        gp = np.asarray(g_perm, dtype=np.int64)
        if gp.size != n_sites:
            return False
        for t_p in t_perms:
            tp = np.asarray(t_p, dtype=np.int64)
            t_inv = np.empty_like(tp)
            t_inv[tp] = np.arange(tp.size, dtype=np.int64)
            if not np.array_equal(gp[tp], t_inv[gp]):
                return False
        return True

    _k_inverting_gens = [
        g
        for g in disc.generators
        if g.kind in ("point_group", "spin_space_group") and _inverts_all_translations(g.site_permutation)
    ]
    fold_neg_k_any = bool(fold_sym and (disc.time_reversal_conserved or len(_k_inverting_gens) > 0))
    fold_neg_k_fixed_m = bool(fold_sym and any(g.preserves_u1_axis for g in _k_inverting_gens))
    fold_neg_k_m0 = bool(fold_sym and (fold_neg_k_fixed_m or disc.time_reversal_conserved))
    fold_neg_k = fold_neg_k_any
    blocks_out: List[IrrepBlock] = []
    ambient_bases: Dict[Any, np.ndarray] = {}
    max_leak_mev = 0.0

    if has_u1:
        pop = np.bitwise_count(all_states)
        order_pop = np.argsort(pop, kind="stable")
        sorted_states = all_states[order_pop]
        sorted_pop = pop[order_pop]
        splits = np.flatnonzero(np.diff(sorted_pop)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [total_dim]))
        sector_states: Dict[int, np.ndarray] = {}
        for s_idx, e_idx in zip(starts, ends):
            nd = int(sorted_pop[s_idx])
            st_arr = np.sort(sorted_states[s_idx:e_idx])
            sector_states[nd] = st_arr
            ambient_bases[nd] = st_arr

        if can_use_su2:
            # Simultaneous SU(2) highest-weight (M = S >= 0, n_down = k <= N // 2) x Translation k x Spatial PointGroup!
            # Step 1: Build translation Bloch subspaces V_{nd, k} across n_down = 0 .. N // 2
            max_nd = n_sites // 2
            bloch_by_nd: Dict[int, Dict[Tuple[int, ...], Tuple[int, np.ndarray]]] = {}
            coo_by_nd: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for nd in range(max_nd + 1):
                st_nd = sector_states[nd]
                coo_by_nd[nd] = _build_spin_half_ambient_sparse_coo(h_tab, st_nd, e_scale, use_cpp=use_cpp)
                b_list = _build_translation_bloch_isometries(
                    st_nd, n_sites, t_periods, t_perms, fold_neg_k=fold_neg_k, use_cpp=use_cpp
                )
                bloch_by_nd[nd] = {m_tup: (k_deg, v_k) for m_tup, k_deg, v_k in b_list}

            # Step 2: Extract SU(2) highest-weight kernel ker(S_tot^+ : V_{nd, k} -> V_{nd - 1, k}) at each canonical k,
            #         THEN split each highest-weight (S, k) subspace by the spatial little group G_k!
            for nd in range(max_nd + 1):
                two_s = n_sites - 2 * nd  # 2 * S >= 0
                su2_mult = two_s + 1
                st_nd = sector_states[nd]
                diag_nd, r_nd, c_nd, v_nd = coo_by_nd[nd]
                cur_k_map = bloch_by_nd[nd]
                up_k_map = bloch_by_nd.get(nd - 1, {})

                for m_tup, (k_deg, v_k) in cur_k_map.items():
                    if nd == 0 or m_tup not in up_k_map:
                        v_hw_k = v_k
                    else:
                        v_up_k = up_k_map[m_tup][1]
                        dim_cur = int(v_k.shape[1])
                        dim_up = int(v_up_k.shape[1])
                        if dim_cur <= dim_up:
                            continue
                        splus_vk = _apply_s_plus_between_sz_sectors(
                            st_nd, sector_states[nd - 1], n_sites, v_k, use_cpp=use_cpp
                        )
                        b_plus = v_up_k.conj().T @ splus_vk  # (dim_up, dim_cur), surjective of rank == dim_up!
                        _, sv_b, vt_b = np.linalg.svd(b_plus, full_matrices=True)
                        rank_b = int(np.sum(sv_b > 1.0e-7))
                        k0 = vt_b[rank_b:, :].conj().T
                        if k0.shape[1] == 0:
                            continue
                        v_hw_k = v_k @ k0

                    hv_hw_k = _apply_sparse_coo_to_isometry(diag_nd, r_nd, c_nd, v_nd, v_hw_k, use_cpp=use_cpp)
                    h_hw_k = v_hw_k.conj().T @ hv_hw_k
                    h_hw_k = 0.5 * (h_hw_k + h_hw_k.conj().T)
                    max_leak_mev = max(max_leak_mev, float(np.linalg.norm(hv_hw_k - (v_hw_k @ h_hw_k), ord="fro")))

                    sub_list = (
                        _split_block_by_little_group(
                            v_hw_k,
                            h_hw_k,
                            st_nd,
                            n_sites,
                            pure_spatial_ops_for_su2,
                            nd,
                            fold_multidim_partners=fold_sym,
                            tol=tol,
                            fallback_notes=fallback_notes,
                        )
                        if use_point_group
                        else [("G0", 1, 1, v_hw_k, h_hw_k)]
                    )
                    for ir_tag, ir_dim, p_deg, v_sub, h_sub in sub_list:
                        k_str = f",k={m_tup}" if m_tup else ""
                        s_lbl = f"{two_s // 2}" if (two_s % 2 == 0) else f"{two_s}/2"
                        lbl = f"S={s_lbl}{k_str},{ir_tag}"
                        blocks_out.append(
                            IrrepBlock(
                                index=len(blocks_out),
                                label=lbl,
                                dim=int(v_sub.shape[1]),
                                degeneracy=int(su2_mult * k_deg * p_deg),
                                irrep_dim=int(ir_dim),
                                quantum_numbers={
                                    "total_spin_two_s": two_s,
                                    "two_sz": two_s,
                                    "n_down": nd,
                                    "k_indices": m_tup,
                                    "little_group_irrep": ir_tag,
                                    "k_pair_degeneracy": k_deg,
                                    "su2_multiplicity": su2_mult,
                                },
                                h_dense_meV=h_sub,
                                ambient_key=nd,
                                isometry_in_ambient=v_sub,
                            )
                        )
        else:
            # U(1)_{n_hat} x Translation k x U(1)-Stabilizer Little-Group Irreps!
            for nd in sorted(sector_states.keys()):
                two_sz = n_sites - 2 * nd
                if fold_sym and disc.has_u1_axis_reversing_symmetry and two_sz < 0:
                    continue
                sz_deg = 2 if (fold_sym and disc.has_u1_axis_reversing_symmetry and two_sz > 0) else 1
                st_nd = sector_states[nd]
                diag_nd, r_nd, c_nd, v_nd = _build_spin_half_ambient_sparse_coo(h_tab, st_nd, e_scale, use_cpp=use_cpp)
                bloch_list = _build_translation_bloch_isometries(
                    st_nd,
                    n_sites,
                    t_periods,
                    t_perms,
                    fold_neg_k=(fold_neg_k_m0 if two_sz == 0 else fold_neg_k_fixed_m),
                    use_cpp=use_cpp,
                )
                for m_tup, k_deg, v_k in bloch_list:
                    hv_k = _apply_sparse_coo_to_isometry(diag_nd, r_nd, c_nd, v_nd, v_k, use_cpp=use_cpp)
                    h_k = v_k.conj().T @ hv_k
                    h_k = 0.5 * (h_k + h_k.conj().T)
                    max_leak_mev = max(max_leak_mev, float(np.linalg.norm(hv_k - (v_k @ h_k), ord="fro")))

                    sub_list = (
                        _split_block_by_little_group(
                            v_k,
                            h_k,
                            st_nd,
                            n_sites,
                            u1_preserving_ops,
                            nd,
                            fold_multidim_partners=fold_sym,
                            tol=tol,
                            fallback_notes=fallback_notes,
                        )
                        if use_point_group
                        else [("G0", 1, 1, v_k, h_k)]
                    )
                    for ir_tag, ir_dim, p_deg, v_sub, h_sub in sub_list:
                        k_str = f",k={m_tup}" if m_tup else ""
                        blocks_out.append(
                            IrrepBlock(
                                index=len(blocks_out),
                                label=f"2Sz={two_sz}{k_str},{ir_tag}",
                                dim=int(v_sub.shape[1]),
                                degeneracy=int(sz_deg * k_deg * p_deg),
                                irrep_dim=int(ir_dim),
                                quantum_numbers={
                                    "two_sz": two_sz,
                                    "n_down": nd,
                                    "k_indices": m_tup,
                                    "little_group_irrep": ir_tag,
                                    "k_pair_degeneracy": k_deg,
                                    "sz_pair_degeneracy": sz_deg,
                                },
                                h_dense_meV=h_sub,
                                ambient_key=nd,
                                isometry_in_ambient=v_sub,
                            )
                        )
    else:
        # Non-U(1) anisotropic / SOC Hamiltonian (e.g. Kitaev-Gamma-DM, XYZ, tilted-field QE/TB2J!):
        # Partition first by any diagonal pure-Z Pauli Z_2 generators (commuting with computational basis
        # AND translation-invariant if global parity Pi_z = prod_j Z_j!), then by Translation Bloch k!
        diag_z_masks: List[np.uint32] = []
        for p_rec in disc.termwise_pauli_z2_generators:
            if p_rec["is_diagonal_z"]:
                # Check if translation-invariant under t_perms (so it commutes with Bloch projection!)
                zb_arr = p_rec["z_bits"]
                if all([zb_arr[tp[i]] for i in range(n_sites)] == zb_arr for tp in t_perms):
                    mask_z = np.uint32(0)
                    for q, bit_z in enumerate(zb_arr):
                        if bit_z:
                            mask_z |= np.uint32(1 << (n_sites - 1 - q))
                    diag_z_masks.append(mask_z)
                    if len(diag_z_masks) >= 4:
                        break

        if diag_z_masks:
            par_codes = np.zeros(total_dim, dtype=np.uint32)
            for b_i, m_z in enumerate(diag_z_masks):
                par_b = np.bitwise_count(all_states & m_z) & np.uint32(1)
                par_codes |= par_b << np.uint32(b_i)
            uniq_codes = np.unique(par_codes)
            ambient_groups = [(f"Z2par={int(c)}", np.sort(all_states[par_codes == c])) for c in uniq_codes]
        else:
            ambient_groups = [("full", all_states)]

        for amb_key, st_amb in ambient_groups:
            ambient_bases[amb_key] = st_amb
            diag_a, r_a, c_a, v_a = _build_spin_half_ambient_sparse_coo(h_tab, st_amb, e_scale, use_cpp=use_cpp)
            bloch_list = _build_translation_bloch_isometries(
                st_amb, n_sites, t_periods, t_perms, fold_neg_k=fold_neg_k, use_cpp=use_cpp
            )
            for m_tup, k_deg, v_k in bloch_list:
                hv_k = _apply_sparse_coo_to_isometry(diag_a, r_a, c_a, v_a, v_k, use_cpp=use_cpp)
                h_k = v_k.conj().T @ hv_k
                h_k = 0.5 * (h_k + h_k.conj().T)
                max_leak_mev = max(max_leak_mev, float(np.linalg.norm(hv_k - (v_k @ h_k), ord="fro")))

                # Apply pure-spatial little-group symmetries (`R_g == I_3`) if any preserve `st_amb`
                sub_list = (
                    _split_block_by_little_group(
                        v_k,
                        h_k,
                        st_amb,
                        n_sites,
                        pure_spatial_ops_for_su2,
                        None,
                        fold_multidim_partners=fold_sym,
                        tol=tol,
                        fallback_notes=fallback_notes,
                    )
                    if (use_point_group and len(pure_spatial_ops_for_su2) > 1)
                    else [("G0", 1, 1, v_k, h_k)]
                )
                for ir_tag, ir_dim, p_deg, v_sub, h_sub in sub_list:
                    k_str = f",k={m_tup}" if m_tup else ""
                    blocks_out.append(
                        IrrepBlock(
                            index=len(blocks_out),
                            label=f"{amb_key}{k_str},{ir_tag}",
                            dim=int(v_sub.shape[1]),
                            degeneracy=int(k_deg * p_deg),
                            irrep_dim=int(ir_dim),
                            quantum_numbers={
                                "ambient": amb_key,
                                "k_indices": m_tup,
                                "little_group_irrep": ir_tag,
                                "k_pair_degeneracy": k_deg,
                            },
                            h_dense_meV=h_sub,
                            ambient_key=amb_key,
                            isometry_in_ambient=v_sub,
                        )
                    )

    # Mandatory Hilbert-space dimension sum audit: sum_b degeneracy_b * dim_b == 2^N!
    w_sum = sum(b.degeneracy * b.dim for b in blocks_out)
    if w_sum != total_dim:
        # Unconditional deterministic safety net: never return an incomplete Hilbert space!
        fallback_notes.append(
            f"Weighted block sum {w_sum} != {total_dim}; reverted to verified unreduced ambient representation."
        )
        diag_f, r_f, c_f, v_f = _build_spin_half_ambient_sparse_coo(h_tab, all_states, e_scale)
        iso_f = np.eye(total_dim, dtype=np.complex128)
        hm_f = _apply_sparse_coo_to_isometry(diag_f, r_f, c_f, v_f, iso_f)
        hm_f = 0.5 * (hm_f + hm_f.conj().T)
        ambient_bases = {"full": all_states}
        blocks_out = [IrrepBlock(0, "Full", total_dim, 1, 1, {}, hm_f, "full", iso_f)]
        can_use_su2 = False
        w_sum = total_dim

    b_dims = [b.dim for b in blocks_out]
    max_blk = max(b_dims) if b_dims else total_dim
    mem_bytes = sum(int(b.h_dense_meV.nbytes + b.isometry_in_ambient.nbytes) for b in blocks_out)
    cert = SymmetryReductionCertificate(
        detected_symmetries=disc.summary_tags,
        verified_generators=[g.to_dict() for g in disc.generators],
        irrep_dimensions={b.label: b.irrep_dim for b in blocks_out},
        block_dimensions=b_dims,
        num_blocks=len(blocks_out),
        original_hilbert_dim=total_dim,
        largest_block=max_blk,
        weighted_dimension_sum=w_sum,
        dimension_sum_verified=(w_sum == total_dim),
        dimension_reduction_ratio=float(total_dim) / float(max(1, max_blk)),
        wall_time_speedup_ratio=None,
        basis_build_seconds=time.perf_counter() - t0,
        solver_seconds=0.0,
        peak_memory_bytes=mem_bytes,
        max_generator_commutator_meV=max((g.commutator_residual_meV for g in disc.generators), default=0.0),
        max_block_leakage_meV=max_leak_mev,
        representation_scope="fallback_unreduced" if len(blocks_out) == 1 else "exact_unitary_irrep_blocks",
        fallback_notes=fallback_notes,
    )
    return IrrepDecomposition(
        discovery=disc,
        blocks=tuple(blocks_out),
        certificate=cert,
        mode=mode_norm,
        uses_su2_highest_weight=can_use_su2,
        ambient_bases=ambient_bases,
        aligned_g_per_site=g_per_site,
        van_vleck_chi_emu_per_mol=vv_mat,
        site_positions=pos,
        bravais_vectors=b_vecs,
        translation_periods=t_periods,
        translation_perms=t_perms,
        energy_unit=e_unit,
        energy_scale_meV=e_scale,
        original_spec=sp,
    )


# ============================================================================
# 4. Layer 3: SymmetryReducedSolver (Ground State, Finite-T, Selection-Rule S(q,w;T) & NMR/INS)
# ============================================================================


def compute_ins_unpolarized_cross_section(dyn_result: FiniteTDynamicsResult) -> np.ndarray:
    r"""
    Computes the unpolarized magnetic inelastic neutron scattering (INS) polarization-projected
    intensity `I_{INS}(T, q, \omega) = \sum_{\alpha,\beta} (\delta_{\alpha\beta} - \hat{q}_\alpha \hat{q}_\beta) S_{\alpha\beta}(q, \omega; T)`
    [`\mu_B^2 / meV`] from a `FiniteTDynamicsResult` carrying `sqw_tensor` (`shape (n_T, 3, 3, n_q, n_w)`).
    At `q = 0`, uses the isotropic directional sphere average `(2/3) Tr S(0, \omega; T)`.
    """
    qs = np.asarray(dyn_result.q_vectors, dtype=np.float64)
    n_q = qs.shape[0]
    q3 = np.zeros((n_q, 3), dtype=np.float64)
    q3[:, : min(3, qs.shape[1])] = qs[:, : min(3, qs.shape[1])]

    proj = np.zeros((n_q, 3, 3), dtype=np.float64)
    for iq in range(n_q):
        qn = float(np.linalg.norm(q3[iq]))
        if qn <= 1.0e-10:
            proj[iq] = (2.0 / 3.0) * np.eye(3, dtype=np.float64)
        else:
            qh = q3[iq] / qn
            if dyn_result._lattice_to_spin_rotation is not None:
                qh = dyn_result._lattice_to_spin_rotation @ qh
            proj[iq] = np.eye(3, dtype=np.float64) - np.outer(qh, qh)

    if dyn_result.sqw_tensor is None:
        comp_map = {str(c).strip().lower(): i for i, c in enumerate(dyn_result.components)}
        axis_idx: List[int] = []
        for ax_short, ax_long in (("x", "xx"), ("y", "yy"), ("z", "zz")):
            if ax_short in comp_map:
                axis_idx.append(comp_map[ax_short])
            elif ax_long in comp_map:
                axis_idx.append(comp_map[ax_long])
            else:
                raise ValueError(
                    "compute_ins_unpolarized_cross_section without sqw_tensor requires diagonal "
                    "components ('x', 'y', 'z') or ('xx', 'yy', 'zz') in dyn_result.components."
                )
        off_mask = ~np.eye(3, dtype=bool)
        if np.any(np.abs(proj[:, off_mask]) > 1.0e-12):
            import warnings as _warnings

            _warnings.warn(
                "compute_ins_unpolarized_cross_section: sqw_tensor is None; omitting off-diagonal "
                "S_{ab}(q, w) terms for off-axis q vectors (diagonal approximation).",
                UserWarning,
                stacklevel=2,
            )
        s_diag = np.stack(
            [np.real(dyn_result.sqw_components[:, idx_a, :, :]) for idx_a in axis_idx],
            axis=1,
        )
        return np.maximum(0.0, np.einsum("qa,taqw->tqw", np.diagonal(proj, axis1=1, axis2=2), s_diag))

    sqw = np.real(dyn_result.sqw_tensor)  # (n_T, 3, 3, n_q, n_w)
    return np.maximum(0.0, np.einsum("qab,tabqw->tqw", proj, sqw))


class SymmetryReducedSolver:
    """
    End-to-end solver executing ground-state spectroscopy, finite-temperature thermodynamics + Kubo
    susceptibility `chi_{ab}(T)`, and selection-rule-accelerated dynamical correlations `S_{ab}(q, w; T)`
    (feeding Moriya NMR `1/T_1(T)` and INS `I_{INS}(q, w; T)`) directly on symmetry-reduced irrep blocks.
    """

    def __init__(
        self,
        model_or_spec: Any,
        *,
        use_su2: bool = True,
        use_translations: bool = True,
        use_point_group: bool = True,
        max_su2_sector_dim: int = 2500,
        max_hilbert_dim: int = 262144,
        energy_unit: str | None = None,
        g_tensor: np.ndarray | None = None,
        van_vleck_chi_emu_per_mol: np.ndarray | None = None,
        tol: float = 1.0e-10,
        use_cpp: bool = True,
    ) -> None:
        self._model_input = model_or_spec
        self._use_cpp = bool(use_cpp)
        self._kwargs = {
            "use_su2": use_su2,
            "use_translations": use_translations,
            "use_point_group": use_point_group,
            "max_su2_sector_dim": max_su2_sector_dim,
            "max_hilbert_dim": max_hilbert_dim,
            "energy_unit": energy_unit,
            "g_tensor": g_tensor,
            "van_vleck_chi_emu_per_mol": van_vleck_chi_emu_per_mol,
            "tol": tol,
            "use_cpp": bool(use_cpp),
        }
        self.thermo_decomposition: IrrepDecomposition = build_irrep_decomposition(
            model_or_spec, mode="thermodynamics", **self._kwargs
        )
        self._dynamics_decomposition: IrrepDecomposition | None = None
        self._thermo_eig_cache: List[Tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def discovery(self) -> SymmetryDiscoveryReport:
        return self.thermo_decomposition.discovery

    @property
    def certificate(self) -> SymmetryReductionCertificate:
        return self.thermo_decomposition.certificate

    def _ensure_thermo_eigenstates(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        if self._thermo_eig_cache is None:
            t0 = time.perf_counter()
            cpp_mod = _try_load_symmetry_cpp() if self._use_cpp else None
            if cpp_mod is not None and len(self.thermo_decomposition.blocks) > 0:
                stm_check_stopped()
                raw_eigs = cpp_mod.eigh_hermitian_blocks_parallel_cpp(
                    [blk.h_dense_meV for blk in self.thermo_decomposition.blocks]
                )
                cache = [(np.asarray(w, dtype=np.float64), np.asarray(v, dtype=np.complex128)) for w, v in raw_eigs]
            else:
                cache = []
                for blk in self.thermo_decomposition.blocks:
                    stm_check_stopped()
                    w, v = np.linalg.eigh(blk.h_dense_meV)
                    cache.append((np.asarray(w, dtype=np.float64), v))
            self.thermo_decomposition.certificate.solver_seconds += time.perf_counter() - t0
            self._thermo_eig_cache = cache
        return self._thermo_eig_cache

    def full_spectrum_meV(self) -> np.ndarray:
        """Reconstructs the complete sorted `D_Hilbert`-dimensional spectrum including all `degeneracy_b` multiplicities."""
        eigs = self._ensure_thermo_eigenstates()
        pieces: List[np.ndarray] = []
        for blk, (w, _) in zip(self.thermo_decomposition.blocks, eigs):
            if blk.degeneracy == 1:
                pieces.append(w)
            else:
                pieces.append(np.repeat(w, blk.degeneracy))
        return np.sort(np.concatenate(pieces))

    def solve_ground_state(self, *, deg_tol_meV: float = 1.0e-9) -> Dict[str, Any]:
        """Evaluates exact ground-state energy, ground-state irrep quantum numbers, degeneracy, and excitation gap."""
        eigs = self._ensure_thermo_eigenstates()
        dec = self.thermo_decomposition
        is_fermion = dec.discovery.hilbert_kind == "fermion"
        if is_fermion:
            if dec.original_spec.family == "custom_fermion_lattice":
                n_s = max(1, int(dec.original_spec.to_fermion_graph().n_sites))
            else:
                n_s = max(1, int(dec.original_spec.resolved_n_sites()))
        else:
            n_s = dec.discovery.num_sites
        e_scale = dec.energy_scale_meV

        level_rows: List[Tuple[float, int, str, Dict[str, Any]]] = []
        lowest_by_irrep: List[Dict[str, Any]] = []
        best_blk_idx = 0
        best_ev = float("inf")
        for blk_i, (blk, (w, _)) in enumerate(zip(dec.blocks, eigs)):
            if w.size == 0:
                continue
            if float(w[0]) < best_ev:
                best_ev = float(w[0])
                best_blk_idx = blk_i
            lowest_by_irrep.append(
                {
                    "block_index": blk.index,
                    "label": blk.label,
                    "dim": blk.dim,
                    "degeneracy": blk.degeneracy,
                    "lowest_energy_meV": float(w[0]),
                    "quantum_numbers": dict(blk.quantum_numbers),
                }
            )
            for ev in w:
                level_rows.append((float(ev), blk.degeneracy, blk.label, blk.quantum_numbers))

        level_rows.sort(key=lambda item: item[0])
        e0_mev = level_rows[0][0]
        gs_deg = sum(d for ev, d, _, _ in level_rows if abs(ev - e0_mev) <= deg_tol_meV)
        gs_irreps = sorted({lbl for ev, _, lbl, _ in level_rows if abs(ev - e0_mev) <= deg_tol_meV})
        excited = [ev for ev, _, _, _ in level_rows if ev - e0_mev > deg_tol_meV]
        gap_mev = float(excited[0] - e0_mev) if excited else 0.0

        out_gs: Dict[str, Any] = {
            "ground_energy_meV": e0_mev,
            "ground_energy_per_site_meV": e0_mev / float(n_s),
            "ground_energy": e0_mev / e_scale,
            "ground_energy_per_site": (e0_mev / e_scale) / float(n_s),
            "energy_unit": dec.energy_unit,
            "ground_state_degeneracy": int(gs_deg),
            "ground_irrep_labels": gs_irreps,
            "first_excited_gap_meV": gap_mev,
            "first_excited_gap": gap_mev / e_scale,
            "lowest_levels_by_irrep": sorted(lowest_by_irrep, key=lambda d: d["lowest_energy_meV"])[:12],
            "certificate": dec.certificate.to_dict(),
        }
        if is_fermion and len(eigs) > best_blk_idx:
            _, v_gs_blk = eigs[best_blk_idx]
            if v_gs_blk.size > 0:
                probs = np.abs(v_gs_blk[:, 0]) ** 2
                sp_o = dec.original_spec
                if sp_o.family == "kondo_lattice_1d":
                    n_q_tot = int(dec.discovery.num_sites)
                    cond_mask = 0
                    for i_cell in range(int(n_s)):
                        q_up = 3 * i_cell
                        q_dn = 3 * i_cell + 1
                        if q_up < n_q_tot:
                            cond_mask |= 1 << (n_q_tot - 1 - q_up)
                        if q_dn < n_q_tot:
                            cond_mask |= 1 << (n_q_tot - 1 - q_dn)
                    pop = np.array([bin(int(idx) & cond_mask).count("1") for idx in range(probs.size)], dtype=np.float64)
                else:
                    pop = np.array([bin(int(idx)).count("1") for idx in range(probs.size)], dtype=np.float64)
                found_n_elec = float(np.dot(probs, pop))
                out_gs["ground_electron_count"] = found_n_elec
                req_n = (
                    int(sp_o.n_elec)
                    if getattr(sp_o, "n_elec", None) is not None
                    else (
                        int(sp_o.n_up) + int(sp_o.n_down)
                        if (getattr(sp_o, "n_up", None) is not None and getattr(sp_o, "n_down", None) is not None)
                        else None
                    )
                )
                if req_n is not None and abs(found_n_elec - float(req_n)) > 1.0e-4:
                    import warnings as _warnings

                    _warnings.warn(
                        f"SymmetryReducedSolver.solve_ground_state() searches the full Fock space and found "
                        f"N_elec={found_n_elec:.2f}, whereas the model spec requested N_elec={req_n}.",
                        UserWarning,
                        stacklevel=2,
                    )
        return out_gs

    def solve_thermodynamics(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        method: str = "exact_irrep_lehmann",
        n_samples: int = 24,
        krylov_dim: int = 24,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Evaluates multiplicity-weighted partition-function thermodynamics `Z(T) = sum_b d_b Z_b(T)`
        (`u(T)`, `f(T)`, `S(T)`, `C(T)`) and `[H, M_alpha] != 0`-safe `3 x 3` Kubo molar susceptibility
        `chi_{ab}(T)` (`chi_spin_emu_per_mol` strictly separated from `chi_vv_emu_per_mol`).

        Distinguishes `method="exact_irrep_lehmann"` (`is_exact=True`) from stochastic Krylov
        `method="irrep_ftlm"` (`is_exact=False` with Leave-One-Out Jackknife 1-sigma error bars).
        """
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if temps.size == 0 or np.any(temps <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of positive temperatures [K].")
        meth = str(method).strip().lower()
        dec = self.thermo_decomposition
        if dec.discovery.hilbert_kind == "fermion":
            raise ValueError(
                f"SymmetryReducedSolver.solve_thermodynamics() is only supported for spin models "
                f"(got fermionic family={dec.discovery.model_family!r}); use run_fermion_ftlm_thermodynamics() "
                f"or run_fermion_tpq_thermodynamics() instead."
            )
        n_s = dec.discovery.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)

        with scoped_solver_run(
            action="thermodynamics",
            family=dec.discovery.model_family,
            solver="symmetry_reduced",
        ):
            if meth in ("irrep_ftlm", "ftlm"):
                return self._solve_thermodynamics_irrep_ftlm(temps, n_samples=n_samples, krylov_dim=krylov_dim, seed=seed)
            if meth not in ("exact_irrep_lehmann", "exact", "auto"):
                raise ValueError(f"Unsupported symmetry thermodynamics method {method!r}.")

            eigs = self._ensure_thermo_eigenstates()
            e0_mev = min(float(w[0]) for w, _ in eigs if w.size > 0)

            u_mev = np.zeros(n_t, dtype=np.float64)
            f_mev = np.zeros(n_t, dtype=np.float64)
            s_j_mol_k = np.zeros(n_t, dtype=np.float64)
            c_j_mol_k = np.zeros(n_t, dtype=np.float64)
            log_z = np.zeros(n_t, dtype=np.float64)

            for ti, beta in enumerate(betas):
                z_rel = 0.0
                e1_acc = 0.0
                e2_acc = 0.0
                for blk, (w, _) in zip(dec.blocks, eigs):
                    de = w - e0_mev
                    bw = float(blk.degeneracy) * np.exp(-beta * de)
                    z_rel += float(np.sum(bw))
                    e1_acc += float(np.sum(bw * de))
                    e2_acc += float(np.sum(bw * (de ** 2)))
                mean_de = e1_acc / z_rel
                var_e = max(0.0, (e2_acc / z_rel) - (mean_de ** 2))
                u_tot = e0_mev + mean_de
                f_tot = e0_mev - math.log(z_rel) / beta
                u_mev[ti] = u_tot / float(n_s)
                f_mev[ti] = f_tot / float(n_s)
                log_z[ti] = math.log(z_rel) - beta * e0_mev
                s_j_mol_k[ti] = R_GAS_J_PER_MOL_K * (beta * mean_de + math.log(z_rel)) / float(n_s)
                c_j_mol_k[ti] = R_GAS_J_PER_MOL_K * ((beta ** 2) * var_e) / float(n_s)

            # Evaluate 3x3 isothermal Kubo spin susceptibility tensor using symmetry selection rules!
            t_kubo0 = time.perf_counter()
            chi_spin = self._compute_exact_kubo_susceptibility_emu_per_mol(temps, e0_mev, eigs)
            dec.certificate.solver_seconds += time.perf_counter() - t_kubo0
            chi_vv = np.broadcast_to(dec.van_vleck_chi_emu_per_mol[None, :, :], (n_t, 3, 3)).copy()
            chi_tot = chi_spin + chi_vv

            return {
                "method_used": "exact_irrep_lehmann",
                "is_exact": True,
                "temperatures_K": temps,
                "log_partition_function": log_z,
                "free_energy_per_site_meV": f_mev,
                "internal_energy_per_site_meV": u_mev,
                "entropy_J_per_mol_K": s_j_mol_k,
                "specific_heat_J_per_mol_K": c_j_mol_k,
                "chi_spin_emu_per_mol": chi_spin,
                "chi_vv_emu_per_mol": chi_vv,
                "chi_total_emu_per_mol": chi_tot,
                "certificate": dec.certificate.to_dict(),
            }

    def _compute_exact_kubo_susceptibility_emu_per_mol(
        self,
        temps: np.ndarray,
        e0_mev: float,
        eigs: List[Tuple[np.ndarray, np.ndarray]],
        *,
        g_al_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Computes exact `3 x 3` isothermal Kubo molar spin susceptibility `chi_spin(T)` [`emu / mol-ion`]:
          - Under `SU(2)` with `uses_su2_highest_weight=True`: `O(1)` analytic multiplet sum
            `sum_{M=-S}^S M^2 = S(S+1)(2S+1)/3` -> `chi_spin = g_aligned (chi_zz^(S) I_3) g_aligned^T`
            with zero operator matrix products!
          - General / `U(1)` / anisotropic models: unfolds into `"dynamics"` blocks (all `k`, `Sz`, partner rows)
            and restricts `M_alpha` (`q = 0`) strictly to momentum-diagonal `k' == k` blocks!
        """
        dec = self.thermo_decomposition
        n_s = dec.discovery.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        g_al = dec.aligned_g_per_site[0] if g_al_override is None else np.asarray(g_al_override, dtype=np.float64)

        if dec.discovery.continuous_spin_symmetry == "SU(2)" and dec.uses_su2_highest_weight:
            chi_out = np.zeros((n_t, 3, 3), dtype=np.float64)
            ggt = g_al @ g_al.T
            for ti, beta in enumerate(betas):
                z_rel = 0.0
                sz2_acc = 0.0
                for blk, (w, _) in zip(dec.blocks, eigs):
                    two_s = int(blk.quantum_numbers["total_spin_two_s"])
                    s_val = 0.5 * float(two_s)
                    su2_m = int(blk.quantum_numbers["su2_multiplicity"])
                    sp_deg = blk.degeneracy // su2_m
                    # Average M^2 across the (2S+1) magnetic substates is S(S+1)/3
                    m2_per_substate = s_val * (s_val + 1.0) / 3.0
                    bw = float(blk.degeneracy) * np.exp(-beta * (w - e0_mev))
                    z_rel += float(np.sum(bw))
                    sz2_acc += m2_per_substate * float(np.sum(bw))
                    _ = sp_deg
                chi_s_scalar = CHI_ION_MEV_TO_EMU_PER_MOL * (beta * (sz2_acc / z_rel) / float(n_s))
                chi_out[ti] = chi_s_scalar * ggt
            return chi_out

        # For U(1) or general non-U(1) spin-1/2 models: evaluate q=0 Kubo in momentum-diagonal blocks!
        if dec.discovery.hilbert_kind != "spin_half":
            from .ftlm import run_ftlm_thermodynamics

            r_ref = run_ftlm_thermodynamics(
                dec.original_spec,
                temps,
                method="exact_full",
                g_tensor=g_al,
                include_metadata_van_vleck=False,
            )
            return r_ref.chi_kubo_tensor_emu_per_mol.copy()

        dyn_dec, dyn_eigs = self._ensure_dynamics_decomposition_and_eigs()
        if dyn_dec.discovery.continuous_spin_symmetry == "U(1)":
            # Aligned U(1)_z': chi^(S') is diagonal diag(chi_xx, chi_xx, chi_zz)!
            # 1) Longitudinal chi_zz' comes purely from quantum number two_sz = 2 S_tot^{z'}!
            # 2) Transverse chi_xx' = 0.5 * <S_tot^+ ; S_tot^->_Kubo connects (nd, k) -> (nd - 1, k) (same k!)
            blocks_by_ndk: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
            for b_i, blk in enumerate(dyn_dec.blocks):
                key = (int(blk.quantum_numbers["n_down"]), tuple(blk.quantum_numbers.get("k_indices", ())))
                blocks_by_ndk.setdefault(key, []).append(b_i)

            # Precompute |<m, nd-1, k | S_tot^+ | n, nd, k>|^2 across same-k blocks
            trans_elements: List[Tuple[int, int, np.ndarray]] = []
            for (nd, k_tup), src_idxs in blocks_by_ndk.items():
                dst_idxs = blocks_by_ndk.get((nd - 1, k_tup), [])
                if not dst_idxs:
                    continue
                st_src = dyn_dec.ambient_bases[nd]
                st_dst = dyn_dec.ambient_bases[nd - 1]
                for b_src in src_idxs:
                    v_src_eig = dyn_dec.blocks[b_src].isometry_in_ambient @ dyn_eigs[b_src][1]
                    sp_v = _apply_s_plus_between_sz_sectors(st_src, st_dst, n_s, v_src_eig, use_cpp=self._use_cpp)
                    for b_dst in dst_idxs:
                        v_dst_eig = dyn_dec.blocks[b_dst].isometry_in_ambient @ dyn_eigs[b_dst][1]
                        mat = v_dst_eig.conj().T @ sp_v  # (dim_dst, dim_src)
                        mod2 = (mat.real ** 2) + (mat.imag ** 2)
                        if float(np.max(mod2)) > 1.0e-15:
                            trans_elements.append((b_dst, b_src, mod2))

            chi_out = np.zeros((n_t, 3, 3), dtype=np.float64)
            for ti, beta in enumerate(betas):
                z_rel = 0.0
                p_blocks: List[np.ndarray] = []
                sz1_acc = 0.0
                sz2_acc = 0.0
                for b_i, blk in enumerate(dyn_dec.blocks):
                    w = dyn_eigs[b_i][0]
                    bw = np.exp(-beta * (w - e0_mev))
                    p_blocks.append(bw)
                    z_sum = float(np.sum(bw))
                    z_rel += z_sum
                    sz_val = 0.5 * float(blk.quantum_numbers["two_sz"])
                    sz1_acc += sz_val * z_sum
                    sz2_acc += (sz_val ** 2) * z_sum
                p_blocks = [bw / z_rel for bw in p_blocks]
                var_sz = max(0.0, (sz2_acc / z_rel) - ((sz1_acc / z_rel) ** 2))
                kubo_zz = beta * var_sz

                # <S_x'; S_x'>_Kubo = 0.5 * sum_{m in nd-1, n in nd} [(p_n - p_m)/(E_m - E_n)] |<m|S^+|n>|^2
                # Wait: S_x = (S^+ + S^-)/2, and both S^+ (nd -> nd-1) and S^- (nd-1 -> nd) contribute equally,
                # so (1/4) * 2 = 1/2! Check 1 free spin (E_up = E_dn = 0, p_up = p_dn = 1/2):
                # deg kernel = beta * p_dn = beta / 2; 0.5 * (beta / 2) * |<up|S^+|dn>|^2 = beta / 4 = beta * <S_x^2>! Exact!
                kubo_xx = 0.0
                for b_dst, b_src, mod2 in trans_elements:
                    e_dst = dyn_eigs[b_dst][0][:, None]
                    e_src = dyn_eigs[b_src][0][None, :]
                    p_dst = p_blocks[b_dst][:, None]
                    p_src = p_blocks[b_src][None, :]
                    de = e_dst - e_src
                    deg = np.abs(de) <= 1.0e-11
                    with np.errstate(divide="ignore", invalid="ignore"):
                        kern = np.where(deg, beta * p_src, (p_src - p_dst) / de)
                    kubo_xx += 0.5 * float(np.sum(kern * mod2))

                chi_s_diag = (CHI_ION_MEV_TO_EMU_PER_MOL / float(n_s)) * np.diag([kubo_xx, kubo_xx, kubo_zz])
                chi_out[ti] = g_al @ chi_s_diag @ g_al.T
            return chi_out

        # General non-U(1) Spin-1/2 case: evaluate M_alpha (q = 0) strictly between same-k blocks!
        blocks_by_k: Dict[Tuple[int, ...], List[int]] = {}
        for b_i, blk in enumerate(dyn_dec.blocks):
            blocks_by_k.setdefault(tuple(blk.quantum_numbers.get("k_indices", ())), []).append(b_i)

        # Build total aligned spin operators S_tot^a as PauliSumTables and project within each k-sector!
        s_tabs = [
            PauliSumTable.from_terms(n_s, [(0.5, [(q, ax)]) for q in range(n_s)])
            for ax in ("x", "y", "z")
        ]
        # Store projected matrix elements S_a[(b_dst, b_src)] of shape (dim_dst, dim_src)
        s_mats: List[Dict[Tuple[int, int], np.ndarray]] = [{}, {}, {}]
        for k_tup, b_idxs in blocks_by_k.items():
            for a_ax in range(3):
                for b_src in b_idxs:
                    amb_src = dyn_dec.blocks[b_src].ambient_key
                    st_src = dyn_dec.ambient_bases[amb_src]
                    v_src_eig = dyn_dec.blocks[b_src].isometry_in_ambient @ dyn_eigs[b_src][1]
                    # Apply S_tot^{a_ax} on computational basis states of st_src into full 2^N or target ambient
                    sv_full = np.zeros((1 << n_s, v_src_eig.shape[1]), dtype=np.complex128)
                    sv_full[st_src, :] = v_src_eig
                    cpp_mod = _try_load_symmetry_cpp() if self._use_cpp else None
                    if cpp_mod is not None and n_s <= 24:
                        out_full = cpp_mod.apply_sq_axis_full_cpp(
                            n_s, a_ax, np.ones(n_s, dtype=np.complex128), sv_full
                        )
                    else:
                        out_full = np.column_stack(
                            [s_tabs[a_ax].apply_to_statevector(sv_full[:, col]) for col in range(sv_full.shape[1])]
                        )
                    for b_dst in b_idxs:
                        amb_dst = dyn_dec.blocks[b_dst].ambient_key
                        st_dst = dyn_dec.ambient_bases[amb_dst]
                        v_dst_eig = dyn_dec.blocks[b_dst].isometry_in_ambient @ dyn_eigs[b_dst][1]
                        mat = v_dst_eig.conj().T @ out_full[st_dst, :]
                        if float(np.max(np.abs(mat))) > 1.0e-14:
                            s_mats[a_ax][(b_dst, b_src)] = mat

        chi_out = np.zeros((n_t, 3, 3), dtype=np.float64)
        for ti, beta in enumerate(betas):
            z_rel = 0.0
            p_blocks = []
            for b_i in range(len(dyn_dec.blocks)):
                bw = np.exp(-beta * (dyn_eigs[b_i][0] - e0_mev))
                p_blocks.append(bw)
                z_rel += float(np.sum(bw))
            p_blocks = [bw / z_rel for bw in p_blocks]

            s_means = [
                sum(
                    float(np.real(np.sum(p_blocks[b_i] * np.diag(s_mats[a_ax][(b_i, b_i)]))))
                    for b_i in range(len(dyn_dec.blocks))
                    if (b_i, b_i) in s_mats[a_ax]
                )
                for a_ax in range(3)
            ]
            kubo_s = np.zeros((3, 3), dtype=np.float64)
            for a_ax in range(3):
                for b_ax in range(a_ax, 3):
                    pair_keys = set(s_mats[a_ax].keys()) & set(s_mats[b_ax].keys())
                    acc = 0.0
                    for b_dst, b_src in pair_keys:
                        m_a = s_mats[a_ax][(b_dst, b_src)]
                        m_b = s_mats[b_ax][(b_dst, b_src)]
                        e_dst = dyn_eigs[b_dst][0][:, None]
                        e_src = dyn_eigs[b_src][0][None, :]
                        p_dst = p_blocks[b_dst][:, None]
                        p_src = p_blocks[b_src][None, :]
                        de = e_dst - e_src
                        deg = np.abs(de) <= 1.0e-11
                        with np.errstate(divide="ignore", invalid="ignore"):
                            kern = np.where(deg, beta * p_src, (p_src - p_dst) / de)
                        acc += float(np.real(np.sum(kern * m_a * np.conj(m_b))))
                    val = acc - beta * s_means[a_ax] * s_means[b_ax]
                    kubo_s[a_ax, b_ax] = val
                    kubo_s[b_ax, a_ax] = val
            chi_out[ti] = (CHI_ION_MEV_TO_EMU_PER_MOL / float(n_s)) * (g_al @ kubo_s @ g_al.T)
        return chi_out

    def _solve_thermodynamics_irrep_ftlm(
        self,
        temps: np.ndarray,
        *,
        n_samples: int,
        krylov_dim: int,
        seed: int,
    ) -> Dict[str, Any]:
        """Stochastic Finite-Temperature Lanczos estimator across irrep blocks (`is_exact=False` + Jackknife errors)."""
        rng = np.random.default_rng(int(seed))
        dec = self.thermo_decomposition
        n_s = dec.discovery.num_sites
        n_t = int(temps.size)
        betas = 1.0 / (KB_MEV_PER_K * temps)
        r_samp = max(2, int(n_samples))

        # Per-sample unnormalized partition contributions for Leave-One-Out Jackknife
        sample_e0: List[float] = []
        sample_terms: List[List[Tuple[float, np.ndarray]]] = [[] for _ in range(r_samp)]

        for blk in dec.blocks:
            dim_b = blk.dim
            if dim_b <= max(8, int(krylov_dim)):
                w_ex, _ = np.linalg.eigh(blk.h_dense_meV)
                w_arr = np.asarray(w_ex, dtype=np.float64)
                sample_e0.append(float(w_arr[0]))
                for r_i in range(r_samp):
                    sample_terms[r_i].append((float(blk.degeneracy), w_arr))
                continue

            m_k = min(dim_b, int(krylov_dim))
            for r_i in range(r_samp):
                v0 = rng.normal(size=dim_b) + 1j * rng.normal(size=dim_b)
                v0 /= float(np.linalg.norm(v0))
                # Hermitian Lanczos with full reorthogonalization on reduced block
                q_vecs = np.zeros((dim_b, m_k), dtype=np.complex128)
                alphas = np.zeros(m_k, dtype=np.float64)
                betas_l = np.zeros(max(0, m_k - 1), dtype=np.float64)
                q_vecs[:, 0] = v0
                m_eff = m_k
                for j in range(m_k):
                    w_v = blk.h_dense_meV @ q_vecs[:, j]
                    if j > 0:
                        w_v = w_v - betas_l[j - 1] * q_vecs[:, j - 1]
                    a_j = float(np.real(np.vdot(q_vecs[:, j], w_v)))
                    alphas[j] = a_j
                    w_v = w_v - a_j * q_vecs[:, j]
                    # Reorthogonalize
                    ov = q_vecs[:, : j + 1].conj().T @ w_v
                    w_v = w_v - q_vecs[:, : j + 1] @ ov
                    b_j = float(np.linalg.norm(w_v))
                    if j + 1 < m_k:
                        if b_j <= 1.0e-13:
                            m_eff = j + 1
                            break
                        betas_l[j] = b_j
                        q_vecs[:, j + 1] = w_v / b_j
                tri = np.diag(alphas[:m_eff])
                if m_eff > 1:
                    tri += np.diag(betas_l[: m_eff - 1], 1) + np.diag(betas_l[: m_eff - 1], -1)
                evals_t, evecs_t = np.linalg.eigh(tri)
                weights_t = float(blk.degeneracy * dim_b) * (np.abs(evecs_t[0, :]) ** 2)
                sample_e0.append(float(evals_t[0]))
                for idx_e in range(evals_t.size):
                    if weights_t[idx_e] > 1.0e-15:
                        sample_terms[r_i].append((float(weights_t[idx_e]), evals_t[idx_e : idx_e + 1]))

        e0_ref = min(sample_e0)

        def _eval_from_subset(indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
            u_arr = np.zeros(n_t, dtype=np.float64)
            c_arr = np.zeros(n_t, dtype=np.float64)
            scale_r = 1.0 / float(len(indices))
            for ti, beta in enumerate(betas):
                z_acc = 0.0
                e1_acc = 0.0
                e2_acc = 0.0
                for r_i in indices:
                    for wt, ev_vec in sample_terms[r_i]:
                        de = ev_vec - e0_ref
                        bw = scale_r * wt * np.exp(-beta * de)
                        z_acc += float(np.sum(bw))
                        e1_acc += float(np.sum(bw * de))
                        e2_acc += float(np.sum(bw * (de ** 2)))
                m_de = e1_acc / z_acc
                var_e = max(0.0, (e2_acc / z_acc) - (m_de ** 2))
                u_arr[ti] = (e0_ref + m_de) / float(n_s)
                c_arr[ti] = R_GAS_J_PER_MOL_K * ((beta ** 2) * var_e) / float(n_s)
            return u_arr, c_arr

        all_idx = list(range(r_samp))
        u_mean, c_mean = _eval_from_subset(all_idx)
        jk_u = np.zeros((r_samp, n_t), dtype=np.float64)
        jk_c = np.zeros((r_samp, n_t), dtype=np.float64)
        for omit in range(r_samp):
            sub_idx = [i for i in all_idx if i != omit]
            jk_u[omit], jk_c[omit] = _eval_from_subset(sub_idx)
        u_err = np.sqrt(float(r_samp - 1) * np.mean((jk_u - np.mean(jk_u, axis=0, keepdims=True)) ** 2, axis=0))
        c_err = np.sqrt(float(r_samp - 1) * np.mean((jk_c - np.mean(jk_c, axis=0, keepdims=True)) ** 2, axis=0))

        return {
            "method_used": "irrep_ftlm",
            "is_exact": False,
            "n_samples": r_samp,
            "krylov_dim": int(krylov_dim),
            "temperatures_K": temps,
            "internal_energy_per_site_meV": u_mean,
            "internal_energy_stderr_meV": u_err,
            "specific_heat_J_per_mol_K": c_mean,
            "specific_heat_stderr_J_per_mol_K": c_err,
            "certificate": dec.certificate.to_dict(),
        }

    def _ensure_dynamics_decomposition_and_eigs(
        self,
    ) -> Tuple[IrrepDecomposition, List[Tuple[np.ndarray, np.ndarray]]]:
        if self._dynamics_decomposition is None:
            self._dynamics_decomposition = build_irrep_decomposition(
                self._model_input, mode="dynamics", **self._kwargs
            )
            t0 = time.perf_counter()
            cpp_mod = _try_load_symmetry_cpp() if self._use_cpp else None
            if cpp_mod is not None and len(self._dynamics_decomposition.blocks) > 0:
                stm_check_stopped()
                raw_eigs = cpp_mod.eigh_hermitian_blocks_parallel_cpp(
                    [blk.h_dense_meV for blk in self._dynamics_decomposition.blocks]
                )
                self._dyn_eigs = [
                    (np.asarray(w, dtype=np.float64), np.asarray(v, dtype=np.complex128)) for w, v in raw_eigs
                ]
            else:
                self._dyn_eigs = []
                for blk in self._dynamics_decomposition.blocks:
                    stm_check_stopped()
                    w, v = np.linalg.eigh(blk.h_dense_meV)
                    self._dyn_eigs.append((np.asarray(w, dtype=np.float64), v))
            self._dynamics_decomposition.certificate.solver_seconds += time.perf_counter() - t0
        return self._dynamics_decomposition, self._dyn_eigs

    def solve_dynamical_correlations(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        *,
        omegas_meV: Sequence[float] | np.ndarray | None = None,
        t_max_meV_inv: float = 8.0,
        dt_meV_inv: float = 0.08,
        eta_broadening_meV: float | None = None,
        q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
        components: Sequence[str | int] = ("x", "y", "z"),
        observable: str = "magnetic_moment",
        nmr_isotope: str | None = None,
        hyperfine_bonds: Sequence[Tuple[Sequence[float], Any]] | None = None,
        hyperfine_T_per_muB: Any = None,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
        larmor_freq_MHz: float = 0.0,
        use_off_diagonal_correlations: bool = True,
        nv_standoff_angstrom: float | None = None,
        use_cpp: bool | None = None,
    ) -> FiniteTDynamicsResult:
        r"""
        Evaluates exact finite-temperature dynamical spin/magnetic-moment structure factors
        `S_{ab}(q, omega; T)`, dissipative susceptibilities `chi''_{ab}(q, omega; T)`, and SI-calibrated
        Moriya NMR `1/T_1(T)` [`s^-1`] strictly across selection-rule-permitted irrep block pairs:

        - **Momentum conservation**: when `q` is commensurate with the Bravais translation group `T`,
          only block pairs satisfying `k_n == (k_m + q) mod G` are evaluated!
        - **Wigner-Eckart `SU(2)` tensor & multiplet reduction** (`uses_su2_highest_weight=True`):
          evaluates **1 independent longitudinal scalar channel** `S_{zz}^{(S)}(q, omega; T)` solely on
          highest-weight `(S, M=S)` eigenstates via exact Clebsch-Gordan sums (`Delta S in {0, +-1}`,
          `0 -/> 0`), recovering the full `3 x 3` tensor `S_{ab} = (g g^T)_{ab} S_{zz}^{(S)}`.
        - **`U(1)_{n_hat}` selection rules**: evaluates only longitudinal `Delta(2 S^{z'}) = 0` and
          single-channel transverse `Delta(2 S^{z'}) = +2` (`S_{\pm q}^+`) transitions, rotating back
          covariantly into global crystal coordinates!
        """
        t_start = time.perf_counter()
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        if temps.size == 0 or np.any(temps <= 0.0):
            raise ValueError("temperatures_K must be a non-empty array of strictly positive temperatures [K].")

        dyn_dec, dyn_eigs = self._ensure_dynamics_decomposition_and_eigs()
        if dyn_dec.discovery.hilbert_kind != "spin_half":
            from .thermo_dynamics import exact_lehmann_dynamical_spin_correlations

            return exact_lehmann_dynamical_spin_correlations(
                dyn_dec.original_spec,
                temps,
                omegas_meV=omegas_meV,
                t_max_meV_inv=t_max_meV_inv,
                dt_meV_inv=dt_meV_inv,
                eta_broadening_meV=eta_broadening_meV,
                q_vectors=q_vectors,
                components=components,
                observable=observable,
                energy_unit=dyn_dec.energy_unit,
                g_tensor=dyn_dec.aligned_g_per_site[0],
                nmr_isotope=nmr_isotope,
                hyperfine_bonds=hyperfine_bonds,
                hyperfine_T_per_muB=hyperfine_T_per_muB,
                field_direction=field_direction,
                larmor_freq_MHz=larmor_freq_MHz,
                use_off_diagonal_correlations=use_off_diagonal_correlations,
                nv_standoff_angstrom=nv_standoff_angstrom,
            )

        n_s = dyn_dec.discovery.num_sites
        pos, q_def, auto_srcs = _extract_lattice_geometry(dyn_dec.original_spec, n_s)
        from .thermo_dynamics import _is_translation_invariant_cluster as _is_ti_cluster

        if not _is_ti_cluster(dyn_dec.original_spec, n_s):
            # Vacancies, site fields or open ends: the unit cell does not represent the cluster, average over every site.
            auto_srcs = tuple(range(n_s))
        if dyn_dec.site_positions.shape[0] == n_s:
            pos = dyn_dec.site_positions
        qs = q_def if q_vectors is None else np.asarray(q_vectors, dtype=np.float64)
        if qs.ndim == 1:
            qs = qs[:, None]
        if qs.shape[1] != pos.shape[1]:
            # Pad/slice matching active spatial coordinates (e.g. 2D lattice with 3D q = (qx, qy, 0))
            d_min = min(qs.shape[1], pos.shape[1])
            pos_use = pos[:, :d_min]
            qs_use = qs[:, :d_min]
        else:
            pos_use = pos
            qs_use = qs

        comp_names, comp_idxs = _resolve_component_indices(components)
        is_mag_obs = str(observable).strip().lower().startswith("mag")
        g_base_unaligned = dyn_dec.aligned_g_per_site[0] @ dyn_dec.discovery.u1_alignment_rotation_SO3.T
        g_al = dyn_dec.aligned_g_per_site[0] if is_mag_obs else dyn_dec.discovery.u1_alignment_rotation_SO3
        vv_full33 = dyn_dec.van_vleck_chi_emu_per_mol if is_mag_obs else np.zeros((3, 3), dtype=np.float64)

        all_evals_min = min(float(w[0]) for w, _ in dyn_eigs if w.size > 0)
        all_evals_max = max(float(w[-1]) for w, _ in dyn_eigs if w.size > 0)
        spectral_span = max(0.0, float(all_evals_max - all_evals_min))
        bandwidth = max(1.0, spectral_span)

        n_steps = max(1, int(round(float(t_max_meV_inv) / float(dt_meV_inv))))
        times = np.arange(n_steps + 1, dtype=np.float64) * float(dt_meV_inv)
        t_tot = float(times[-1])
        eta_val = float(eta_broadening_meV) if eta_broadening_meV is not None else (2.6 / max(t_tot, 0.5))
        if omegas_meV is None:
            w_lim = min(max(6.0, 1.35 * bandwidth), math.pi / max(float(dt_meV_inv), 1.0e-3))
            omegas = np.linspace(-w_lim, +w_lim, 241, dtype=np.float64)
        else:
            omegas = np.asarray(omegas_meV, dtype=np.float64).reshape(-1)

        n_t = int(temps.size)
        n_q = int(qs.shape[0])
        betas = 1.0 / (KB_MEV_PER_K * temps)

        # Precompute partition weights p_{b, n}(T) = exp(-beta (E_{b,n} - E_0)) / Z
        p_by_temp: List[List[np.ndarray]] = []
        for beta in betas:
            z_rel = 0.0
            bws: List[np.ndarray] = []
            for blk, (w, _) in zip(dyn_dec.blocks, dyn_eigs):
                bw = np.exp(-beta * (w - all_evals_min))
                bws.append(bw)
                z_rel += float(blk.degeneracy) * float(np.sum(bw))
            p_by_temp.append([bw / z_rel for bw in bws])

        # Helper: check if wavevector q_vec maps translation Bloch momentum k_m -> k_n = (k_m + delta_m) mod L!
        def _commensurate_q_shift(q_vec: np.ndarray) -> Tuple[int, ...] | None:
            if not dyn_dec.translation_periods:
                return None
            # Direct phase test on elementary translation permutations tau_ax:
            # U_{tau_ax} O_q U_{tau_ax}^dag = sum_j e^{-i q . r_j} O_{tau_ax(j)}
            # Requires e^{-i q . (r_{tau_ax(j)} - r_j)} == exp(-2 pi i delta_ax / L_ax) independent of site j!
            shifts: List[int] = []
            for ax, (L_ax, perm_ax) in enumerate(zip(dyn_dec.translation_periods, dyn_dec.translation_perms)):
                # Test phase ratio across all sites via translation of phase vector ph[j] = exp(-i q . r_j)
                ph = np.exp(-1.0j * (pos_use @ q_vec))
                # Under U_tau O_q U_tau^dag = sum_j ph[j] O_{tau(j)}: coefficient of O_{tau(j)} is ph[j],
                # while in O_q coefficient of O_{tau(j)} is ph[tau(j)] -> ratio = ph[j] / ph[tau(j)] = exp(+i q . a_ax)!
                ratios = ph / ph[list(perm_ax)]
                mean_r = complex(np.mean(ratios))
                if float(np.max(np.abs(ratios - mean_r))) > 1.0e-6:
                    return None
                # Match mean_r == exp(+2 pi i delta_m / L_ax) -> k_n = (k_m + delta_m) mod L_ax!
                ang = math.atan2(mean_r.imag, mean_r.real)  # in (-pi, pi]
                m_est = (ang * float(L_ax)) / (2.0 * math.pi)
                m_int = int(round(m_est))
                if abs(m_est - float(m_int)) > 1.0e-5:
                    return None
                shifts.append(m_int % int(L_ax))
            return tuple(shifts)

        # Eigenbasis columns in ambient basis for every block
        v_eig_in_amb = [
            dyn_dec.blocks[b_i].isometry_in_ambient @ dyn_eigs[b_i][1]
            for b_i in range(len(dyn_dec.blocks))
        ]

        has_nmr_req = nmr_isotope is not None or hyperfine_bonds is not None or hyperfine_T_per_muB is not None
        need_local_t1 = bool(has_nmr_req and hyperfine_bonds is None)

        # Build deduplicated evaluation wavevector batch `qs_eval`:
        #   - indices `0 .. n_q - 1`: user/default `qs_use`
        #   - `neg_q_eval_idx[iq]`: exact `-qs_use[iq]` for FDT `chi''(q, w) = 0.5 [S(q, w) - S^T(-q, -w)]`
        #   - `bravais_eval_idx[m]`: complete `n_s`-point commensurate Bravais mesh when transitive 1-site torus
        qs_eval_list: List[np.ndarray] = [qs_use[iq] for iq in range(n_q)]
        neg_q_eval_idx = np.empty(n_q, dtype=np.int64)
        for iq in range(n_q):
            q_neg = -qs_use[iq]
            found_j = -1
            for jq, q_cand in enumerate(qs_eval_list):
                if float(np.linalg.norm(q_cand - q_neg)) <= 1.0e-7:
                    found_j = jq
                    break
            if found_j >= 0:
                neg_q_eval_idx[iq] = found_j
            else:
                neg_q_eval_idx[iq] = len(qs_eval_list)
                qs_eval_list.append(q_neg)

        q_def_2d = q_def[:, None] if q_def.ndim == 1 else q_def
        q_def_use = q_def_2d[:, : pos_use.shape[1]]
        has_bravais_mesh = False
        bravais_eval_idx = np.empty(0, dtype=np.int64)
        if dyn_dec.discovery.translation_group_order == n_s and q_def_use.shape[0] == n_s:
            def_shifts = [_commensurate_q_shift(q_def_use[m]) for m in range(n_s)]
            if all(s is not None for s in def_shifts) and len(set(def_shifts)) == n_s:
                has_bravais_mesh = True
                bravais_eval_idx = np.empty(n_s, dtype=np.int64)
                for m in range(n_s):
                    ph_target = np.exp(-1.0j * (pos_use @ q_def_use[m]))
                    found_m = -1
                    for jq, q_cand in enumerate(qs_eval_list):
                        ph_cand = np.exp(-1.0j * (pos_use @ q_cand))
                        if float(np.max(np.abs(ph_cand - ph_target))) <= 1.0e-7:
                            found_m = jq
                            break
                    if found_m >= 0:
                        bravais_eval_idx[m] = found_m
                    else:
                        bravais_eval_idx[m] = len(qs_eval_list)
                        qs_eval_list.append(q_def_use[m])

        qs_eval = np.asarray(qs_eval_list, dtype=np.float64).reshape(len(qs_eval_list), pos_use.shape[1])
        n_q_eval = int(qs_eval.shape[0])
        n_loc_eff = len(auto_srcs) if (need_local_t1 and len(auto_srcs) > 0) else 0
        eye_loc_srcs = (
            np.eye(n_s, dtype=np.complex128)[list(auto_srcs)]
            if n_loc_eff > 0
            else np.empty((0, n_s), dtype=np.complex128)
        )
        n_q_eff = n_q_eval + n_loc_eff
        gw_ten_all = np.zeros((n_t, 3, 3, n_q_eff, n_steps + 1), dtype=np.complex128)
        evaluated_block_pairs = 0
        total_possible_pairs = n_q * len(dyn_dec.blocks) * len(dyn_dec.blocks)

        use_cpp_dyn = self._use_cpp if use_cpp is None else bool(use_cpp)
        cpp_mod = _try_load_symmetry_cpp() if use_cpp_dyn else None
        used_cpp_dyn = False

        if cpp_mod is not None and n_s <= 24:
            if dyn_dec.discovery.continuous_spin_symmetry == "SU(2)" and dyn_dec.uses_su2_highest_weight:
                mode_id = 0
            elif dyn_dec.discovery.continuous_spin_symmetry in ("U(1)", "SU(2)") and all(
                "n_down" in b.quantum_numbers for b in dyn_dec.blocks
            ):
                mode_id = 1
            else:
                mode_id = 2

            all_ks_cpp = sorted({tuple(b.quantum_numbers.get("k_indices", ())) for b in dyn_dec.blocks})
            if not all_ks_cpp:
                all_ks_cpp = [()]
            k_to_id = {kt: idx for idx, kt in enumerate(all_ks_cpp)}
            n_k_sec = len(all_ks_cpp)

            amb_keys = list(dyn_dec.ambient_bases.keys())
            amb_key_to_id = {ak: idx for idx, ak in enumerate(amb_keys)}
            amb_states_list = [np.ascontiguousarray(dyn_dec.ambient_bases[ak], dtype=np.uint32) for ak in amb_keys]
            nd_to_amb = [amb_key_to_id.get(nd, -1) for nd in range(n_s + 1)]

            n_b = len(dyn_dec.blocks)
            b_evals = [np.ascontiguousarray(dyn_eigs[b_i][0], dtype=np.float64) for b_i in range(n_b)]
            b_pt = [
                np.ascontiguousarray(np.stack([p_by_temp[ti][b_i] for ti in range(n_t)], axis=0), dtype=np.float64)
                for b_i in range(n_b)
            ]
            b_amb_id = [amb_key_to_id[blk.ambient_key] for blk in dyn_dec.blocks]
            b_two_s = [int(blk.quantum_numbers.get("total_spin_two_s", 0)) for blk in dyn_dec.blocks]
            b_nd = [int(blk.quantum_numbers.get("n_down", 0)) for blk in dyn_dec.blocks]
            b_k_id = [k_to_id[tuple(blk.quantum_numbers.get("k_indices", ()))] for blk in dyn_dec.blocks]

            ph_pos_mat = np.zeros((n_q_eval, n_s), dtype=np.complex128)
            km_partner = np.full((n_q_eval, n_k_sec), -1, dtype=np.int32)
            for iq in range(n_q_eval):
                qv = qs_eval[iq]
                ph_pos_mat[iq] = np.exp(-1.0j * (pos_use @ qv)) / math.sqrt(float(n_s))
                dq_shift = _commensurate_q_shift(qv)
                if dq_shift is not None:
                    for kid, k_n in enumerate(all_ks_cpp):
                        k_m_tup = tuple(
                            (k_n[ax] - dq_shift[ax]) % dyn_dec.translation_periods[ax] for ax in range(len(k_n))
                        )
                        km_partner[iq, kid] = k_to_id.get(k_m_tup, -2)

            stm_check_stopped()
            gw_ten_qt_cpp, eval_pairs_i64 = cpp_mod.compute_symmetry_dynamical_gt_cpp(
                mode_id=mode_id,
                num_sites=n_s,
                n_t=n_t,
                n_q=n_q_eval,
                n_steps=n_steps,
                dt_meV_inv=float(dt_meV_inv),
                n_k_sectors=n_k_sec,
                ambient_states=amb_states_list,
                nd_to_amb=nd_to_amb,
                block_evals=b_evals,
                block_veig=v_eig_in_amb,
                block_p_by_temp=b_pt,
                block_amb_id=b_amb_id,
                block_two_s=b_two_s,
                block_nd=b_nd,
                block_k_id=b_k_id,
                km_partner=km_partner,
                ph_pos=ph_pos_mat,
                g_al=np.ascontiguousarray(g_al, dtype=np.float64),
            )
            gw_ten_all[:, :, :, :n_q_eval, :] = gw_ten_qt_cpp
            eval_pairs_loc_i64 = 0
            if need_local_t1 and n_loc_eff > 0:
                ph_loc = eye_loc_srcs
                km_loc = np.full((n_loc_eff, n_k_sec), -1, dtype=np.int32)
                gw_loc_cpp, eval_pairs_loc_i64 = cpp_mod.compute_symmetry_dynamical_gt_cpp(
                    mode_id=mode_id,
                    num_sites=n_s,
                    n_t=n_t,
                    n_q=n_loc_eff,
                    n_steps=n_steps,
                    dt_meV_inv=float(dt_meV_inv),
                    n_k_sectors=n_k_sec,
                    ambient_states=amb_states_list,
                    nd_to_amb=nd_to_amb,
                    block_evals=b_evals,
                    block_veig=v_eig_in_amb,
                    block_p_by_temp=b_pt,
                    block_amb_id=b_amb_id,
                    block_two_s=b_two_s,
                    block_nd=b_nd,
                    block_k_id=b_k_id,
                    km_partner=km_loc,
                    ph_pos=ph_loc,
                    g_al=np.ascontiguousarray(g_al, dtype=np.float64),
                )
                gw_ten_all[:, :, :, n_q_eval:, :] = gw_loc_cpp
            evaluated_block_pairs = int(eval_pairs_i64) + int(eval_pairs_loc_i64)
            used_cpp_dyn = True

        if not used_cpp_dyn and dyn_dec.discovery.continuous_spin_symmetry == "SU(2)" and dyn_dec.uses_su2_highest_weight:
            # ---- Exact Wigner-Eckart SU(2) Highest-Weight Path (1 scalar channel -> full 3x3 tensor!) ----
            # Index blocks by (two_s, k_indices)
            by_sk: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
            all_two_s = sorted({int(b.quantum_numbers["total_spin_two_s"]) for b in dyn_dec.blocks})
            all_ks = sorted({tuple(b.quantum_numbers.get("k_indices", ())) for b in dyn_dec.blocks})
            for b_i, blk in enumerate(dyn_dec.blocks):
                by_sk.setdefault(
                    (int(blk.quantum_numbers["total_spin_two_s"]), tuple(blk.quantum_numbers.get("k_indices", ()))),
                    [],
                ).append(b_i)

            ggt = (g_al @ g_al.T).astype(np.complex128)

            # Precompute site S_j^z diagonal arrays on each ambient n_down basis
            sz_diag_by_nd: Dict[int, np.ndarray] = {}
            for nd, st_nd in dyn_dec.ambient_bases.items():
                sz_mat = np.zeros((n_s, st_nd.size), dtype=np.float64)
                for j in range(n_s):
                    bit_j = (st_nd >> np.uint32(n_s - 1 - j)) & np.uint32(1)
                    sz_mat[j] = np.where(bit_j == 0, 0.5, -0.5)
                sz_diag_by_nd[int(nd)] = sz_mat

            for iq in range(n_q_eff):
                stm_check_stopped()
                if iq < n_q_eval:
                    q_vec = qs_eval[iq]
                    ph_pos = np.exp(-1.0j * (pos_use @ q_vec)) / math.sqrt(float(n_s))
                    dq_shift = _commensurate_q_shift(q_vec)
                else:
                    ph_pos = eye_loc_srcs[iq - n_q_eval]
                    dq_shift = None
                ph_neg = np.conj(ph_pos)  # phases for -q!

                # Accumulate bare longitudinal C_{zz}^{(S)}(q, t; T) across allowed (Delta S = 0, +1, -1; 0 -/> 0)!
                czz_t = np.zeros((n_t, n_steps + 1), dtype=np.complex128)

                for two_s in all_two_s:
                    s_val = 0.5 * float(two_s)
                    nd_s = (n_s - two_s) // 2

                    for k_n in all_ks:
                        n_blocks = by_sk.get((two_s, k_n), [])
                        if not n_blocks:
                            continue
                        if dq_shift is not None:
                            # <n, k_n | O_q | m, k_m> != 0 iff k_n == (k_m + dq_shift) mod L -> k_m = (k_n - dq_shift) mod L!
                            k_m_cands = [tuple((k_n[ax] - dq_shift[ax]) % dyn_dec.translation_periods[ax] for ax in range(len(k_n)))]
                        else:
                            k_m_cands = all_ks

                        # (1) Delta S = 0 (S' = S > 0; 0 -> 0 is strictly forbidden by Wigner-Eckart!):
                        # Sum_{M, M'} |<S, M', m | S_q^z | S, M, n>|^2 = [(2S+1)(S+1)/(3S)] |<S, S, n | S_q^z | S, S, m>|^2
                        if two_s > 0:
                            we_0 = float((two_s + 1) * (s_val + 1.0)) / (3.0 * s_val)
                            oq_diag = ph_pos @ sz_diag_by_nd[nd_s]  # (dim_ambient,)
                            for b_n in n_blocks:
                                vn = v_eig_in_amb[b_n]
                                e_n = dyn_eigs[b_n][0][:, None]
                                for k_m in k_m_cands:
                                    for b_m in by_sk.get((two_s, k_m), []):
                                        vm = v_eig_in_amb[b_m]
                                        mat = vn.conj().T @ (oq_diag[:, None] * vm)  # <n | S_q^z | m>
                                        mod2 = (mat.real ** 2) + (mat.imag ** 2)
                                        if float(np.max(mod2)) <= 1.0e-15:
                                            continue
                                        evaluated_block_pairs += 1
                                        de = e_n - dyn_eigs[b_m][0][None, :]
                                        osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                        for ti in range(n_t):
                                            w_nm = we_0 * (p_by_temp[ti][b_n][:, None] * mod2)
                                            czz_t[ti] += np.einsum("nm,tnm->t", w_nm, osc)

                        # (2) Delta S = -1 on ket (n has spin S >= 1, final m has spin S - 1):
                        # <n, S, S | S_q^+ | m, S-1, S-1> maps m (n_down = nd_s + 1) -> n (n_down = nd_s)!
                        # Sum_{M, M'} |<S, M, n | S_q^z | S-1, M', m>|^2 = [(2S + 1) / 6] |<S, S, n | S_q^+ | S-1, S-1, m>|^2!
                        if two_s >= 2 and (two_s - 2) in all_two_s:
                            we_minus = float(two_s + 1) / 6.0
                            st_m = dyn_dec.ambient_bases[nd_s + 1]
                            st_n = dyn_dec.ambient_bases[nd_s]
                            for k_m in k_m_cands:
                                for b_m in by_sk.get((two_s - 2, k_m), []):
                                    sp_vm = _apply_s_plus_between_sz_sectors(
                                        st_m, st_n, n_s, v_eig_in_amb[b_m], site_weights=ph_pos, use_cpp=use_cpp_dyn
                                    )
                                    e_m = dyn_eigs[b_m][0][None, :]
                                    for b_n in n_blocks:
                                        mat = v_eig_in_amb[b_n].conj().T @ sp_vm  # <n, S, S | S_q^+ | m, S-1, S-1>
                                        mod2 = (mat.real ** 2) + (mat.imag ** 2)
                                        if float(np.max(mod2)) <= 1.0e-15:
                                            continue
                                        evaluated_block_pairs += 1
                                        de = dyn_eigs[b_n][0][:, None] - e_m
                                        osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                        for ti in range(n_t):
                                            w_nm = we_minus * (p_by_temp[ti][b_n][:, None] * mod2)
                                            czz_t[ti] += np.einsum("nm,tnm->t", w_nm, osc)

                        # (3) Delta S = +1 on ket (initial n has spin S >= 0, final m has spin S + 1):
                        # Sum_{M, M'} |<S, M, n | S_q^z | S+1, M', m>|^2 = [(2S + 3) / 6] |<S+1, S+1, m | S_{-q}^+ | S, S, n>|^2!
                        if (two_s + 2) in all_two_s:
                            we_plus = float(two_s + 3) / 6.0
                            st_n = dyn_dec.ambient_bases[nd_s]
                            st_m = dyn_dec.ambient_bases[nd_s - 1]
                            for b_n in n_blocks:
                                sp_vn = _apply_s_plus_between_sz_sectors(
                                    st_n, st_m, n_s, v_eig_in_amb[b_n], site_weights=ph_neg, use_cpp=use_cpp_dyn
                                )
                                e_n = dyn_eigs[b_n][0][:, None]
                                for k_m in k_m_cands:
                                    for b_m in by_sk.get((two_s + 2, k_m), []):
                                        # mat_mn = <m, S+1 | S_{-q}^+ | n, S> -> transpose mod2 to (n, m)!
                                        mat_mn = v_eig_in_amb[b_m].conj().T @ sp_vn
                                        mod2_nm = ((mat_mn.real ** 2) + (mat_mn.imag ** 2)).T
                                        if float(np.max(mod2_nm)) <= 1.0e-15:
                                            continue
                                        evaluated_block_pairs += 1
                                        de = e_n - dyn_eigs[b_m][0][None, :]
                                        osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                        for ti in range(n_t):
                                            w_nm = we_plus * (p_by_temp[ti][b_n][:, None] * mod2_nm)
                                            czz_t[ti] += np.einsum("nm,tnm->t", w_nm, osc)

                # Under SU(2), C^{(mu)}_{ab}(q, t; T) = (g_al @ g_al^T)_{ab} * C_{zz}^{(S)}(q, t; T)!
                gw_ten_all[:, :, :, iq, :] = ggt[None, :, :, None] * czz_t[:, None, None, :]

        elif (
            not used_cpp_dyn
            and dyn_dec.discovery.continuous_spin_symmetry in ("U(1)", "SU(2)")
            and all("n_down" in b.quantum_numbers for b in dyn_dec.blocks)
        ):
            # ---- Aligned U(1)_{n_hat} Selection-Rule Path (Delta m_z in {0, +-2}, k' = k + q) ----
            by_ndk: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
            all_nds = sorted({int(b.quantum_numbers["n_down"]) for b in dyn_dec.blocks})
            all_ks = sorted({tuple(b.quantum_numbers.get("k_indices", ())) for b in dyn_dec.blocks})
            for b_i, blk in enumerate(dyn_dec.blocks):
                by_ndk.setdefault(
                    (int(blk.quantum_numbers["n_down"]), tuple(blk.quantum_numbers.get("k_indices", ()))),
                    [],
                ).append(b_i)

            sz_diag_by_nd = {}
            for nd, st_nd in dyn_dec.ambient_bases.items():
                sz_mat = np.zeros((n_s, st_nd.size), dtype=np.float64)
                for j in range(n_s):
                    bit_j = (st_nd >> np.uint32(n_s - 1 - j)) & np.uint32(1)
                    sz_mat[j] = np.where(bit_j == 0, 0.5, -0.5)
                sz_diag_by_nd[int(nd)] = sz_mat

            g_al_c = g_al.astype(np.complex128)

            for iq in range(n_q_eff):
                stm_check_stopped()
                if iq < n_q_eval:
                    q_vec = qs_eval[iq]
                    ph_pos = np.exp(-1.0j * (pos_use @ q_vec)) / math.sqrt(float(n_s))
                    dq_shift = _commensurate_q_shift(q_vec)
                else:
                    ph_pos = eye_loc_srcs[iq - n_q_eval]
                    dq_shift = None
                ph_neg = np.conj(ph_pos)

                # Connected thermal mean <S_q^{z'}>_T subtraction for longitudinal channel
                mean_sq_z = np.zeros(n_t, dtype=np.complex128)
                diag_sqz_by_b: Dict[int, np.ndarray] = {}
                for b_i, blk in enumerate(dyn_dec.blocks):
                    nd_b = int(blk.quantum_numbers["n_down"])
                    oq_d = ph_pos @ sz_diag_by_nd[nd_b]
                    vb = v_eig_in_amb[b_i]
                    diag_vals = np.sum(np.conj(vb) * (oq_d[:, None] * vb), axis=0)
                    diag_sqz_by_b[b_i] = diag_vals
                    for ti in range(n_t):
                        mean_sq_z[ti] += complex(np.sum(p_by_temp[ti][b_i] * diag_vals))

                czz_t = np.zeros((n_t, n_steps + 1), dtype=np.complex128)
                g_plus_t = np.zeros((n_t, n_steps + 1), dtype=np.complex128)   # <S_q^+(t) (S_q^+(0))^dag>
                g_minus_t = np.zeros((n_t, n_steps + 1), dtype=np.complex128)  # <S_q^-(t) (S_q^-(0))^dag>

                for nd in all_nds:
                    oq_d = ph_pos @ sz_diag_by_nd[nd]
                    for k_n in all_ks:
                        n_blocks = by_ndk.get((nd, k_n), [])
                        if not n_blocks:
                            continue
                        if dq_shift is not None:
                            k_m_cands = [tuple((k_n[ax] - dq_shift[ax]) % dyn_dec.translation_periods[ax] for ax in range(len(k_n)))]
                        else:
                            k_m_cands = all_ks

                        # 1) Longitudinal Delta(n_down) = 0:
                        for b_n in n_blocks:
                            vn = v_eig_in_amb[b_n]
                            e_n = dyn_eigs[b_n][0][:, None]
                            for k_m in k_m_cands:
                                for b_m in by_ndk.get((nd, k_m), []):
                                    mat = vn.conj().T @ (oq_d[:, None] * v_eig_in_amb[b_m])
                                    if float(np.max(np.abs(mat))) <= 1.0e-14 and b_n != b_m:
                                        continue
                                    evaluated_block_pairs += 1
                                    de = e_n - dyn_eigs[b_m][0][None, :]
                                    osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                    for ti in range(n_t):
                                        if b_n == b_m:
                                            mat_c = mat - np.diag(np.full(mat.shape[0], mean_sq_z[ti], dtype=np.complex128))
                                        else:
                                            mat_c = mat
                                        mod2 = (mat_c.real ** 2) + (mat_c.imag ** 2)
                                        czz_t[ti] += np.einsum("nm,tnm->t", p_by_temp[ti][b_n][:, None] * mod2, osc)

                        # 2) G_+(q, t): <n, nd | S_q^+ | m, nd + 1>
                        if (nd + 1) in dyn_dec.ambient_bases:
                            st_m = dyn_dec.ambient_bases[nd + 1]
                            st_n = dyn_dec.ambient_bases[nd]
                            for k_m in k_m_cands:
                                for b_m in by_ndk.get((nd + 1, k_m), []):
                                    sp_vm = _apply_s_plus_between_sz_sectors(
                                        st_m, st_n, n_s, v_eig_in_amb[b_m], site_weights=ph_pos, use_cpp=use_cpp_dyn
                                    )
                                    e_m = dyn_eigs[b_m][0][None, :]
                                    for b_n in n_blocks:
                                        mat = v_eig_in_amb[b_n].conj().T @ sp_vm
                                        mod2 = (mat.real ** 2) + (mat.imag ** 2)
                                        if float(np.max(mod2)) <= 1.0e-15:
                                            continue
                                        evaluated_block_pairs += 1
                                        de = dyn_eigs[b_n][0][:, None] - e_m
                                        osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                        for ti in range(n_t):
                                            g_plus_t[ti] += np.einsum("nm,tnm->t", p_by_temp[ti][b_n][:, None] * mod2, osc)

                        # 3) G_-(q, t): <n, nd | S_q^- | m, nd - 1> == (<m, nd - 1 | S_{-q}^+ | n, nd>)^*
                        if (nd - 1) in dyn_dec.ambient_bases:
                            st_n = dyn_dec.ambient_bases[nd]
                            st_m = dyn_dec.ambient_bases[nd - 1]
                            for b_n in n_blocks:
                                sp_vn = _apply_s_plus_between_sz_sectors(
                                    st_n, st_m, n_s, v_eig_in_amb[b_n], site_weights=ph_neg, use_cpp=use_cpp_dyn
                                )
                                e_n = dyn_eigs[b_n][0][:, None]
                                for k_m in k_m_cands:
                                    for b_m in by_ndk.get((nd - 1, k_m), []):
                                        mat_mn = v_eig_in_amb[b_m].conj().T @ sp_vn
                                        mod2_nm = ((mat_mn.real ** 2) + (mat_mn.imag ** 2)).T
                                        if float(np.max(mod2_nm)) <= 1.0e-15:
                                            continue
                                        evaluated_block_pairs += 1
                                        de = e_n - dyn_eigs[b_m][0][None, :]
                                        osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                        for ti in range(n_t):
                                            g_minus_t[ti] += np.einsum("nm,tnm->t", p_by_temp[ti][b_n][:, None] * mod2_nm, osc)

                # Assemble aligned 3x3 spin correlator C^{(S')}(q, t; T) and rotate by g_al!
                c_sp = np.zeros((n_t, 3, 3, n_steps + 1), dtype=np.complex128)
                c_xx = 0.25 * (g_plus_t + g_minus_t)
                c_xy = 0.25j * (g_plus_t - g_minus_t)
                c_sp[:, 0, 0, :] = c_xx
                c_sp[:, 1, 1, :] = c_xx
                c_sp[:, 2, 2, :] = czz_t
                c_sp[:, 0, 1, :] = c_xy
                c_sp[:, 1, 0, :] = -c_xy
                gw_ten_all[:, :, :, iq, :] = np.einsum("ai,tijs,bj->tabs", g_al_c, c_sp, g_al_c)

        elif not used_cpp_dyn:
            # ---- General Anisotropic / SOC Spin-1/2 Path with Momentum + Z2 Parity Selection Rules ----
            by_k: Dict[Tuple[int, ...], List[int]] = {}
            all_ks = sorted({tuple(b.quantum_numbers.get("k_indices", ())) for b in dyn_dec.blocks})
            for b_i, blk in enumerate(dyn_dec.blocks):
                by_k.setdefault(tuple(blk.quantum_numbers.get("k_indices", ())), []).append(b_i)

            full_dim = 1 << n_s
            # Map each block's eigenbasis into full 2^N index space (only used for non-U(1) clusters N <= 12)
            v_full_list: List[np.ndarray] = []
            for b_i, blk in enumerate(dyn_dec.blocks):
                st_b = dyn_dec.ambient_bases[blk.ambient_key]
                vf = np.zeros((full_dim, blk.dim), dtype=np.complex128)
                vf[st_b, :] = v_eig_in_amb[b_i]
                v_full_list.append(vf)

            g_al_c = g_al.astype(np.complex128)
            all_idx_full = np.arange(full_dim, dtype=np.uint32)

            def _apply_sq_axis_full(axis: int, phases_j: np.ndarray, vecs: np.ndarray) -> np.ndarray:
                out = np.zeros_like(vecs)
                for j in range(n_s):
                    ph_j = 0.5 * complex(phases_j[j])
                    if abs(ph_j) <= 1.0e-15:
                        continue
                    bit = np.uint32(1 << (n_s - 1 - j))
                    is_dn = (all_idx_full & bit) != 0
                    if axis == 2:  # S^z
                        sgn = np.where(is_dn, -ph_j, +ph_j)
                        out += sgn[:, None] * vecs
                    elif axis == 0:  # S^x
                        tgt = all_idx_full ^ bit
                        out += ph_j * vecs[tgt, :]
                    else:  # S^y: |0> -> +i/2 |1>, |1> -> -i/2 |0> -> on target row `r = s ^ bit`, if r has bit=1 (came from 0): +i; if r has bit=0 (came from 1): -i!
                        tgt = all_idx_full ^ bit
                        sgn_y = np.where(is_dn, +1.0j * ph_j, -1.0j * ph_j)
                        out += sgn_y[:, None] * vecs[tgt, :]
                return out

            for iq in range(n_q_eff):
                stm_check_stopped()
                if iq < n_q_eval:
                    q_vec = qs_eval[iq]
                    ph_pos = np.exp(-1.0j * (pos_use @ q_vec)) / math.sqrt(float(n_s))
                    dq_shift = _commensurate_q_shift(q_vec)
                else:
                    ph_pos = eye_loc_srcs[iq - n_q_eval]
                    dq_shift = None

                # Connected thermal expectations <S_q^a>_T
                means_a = np.zeros((3, n_t), dtype=np.complex128)
                for a_ax in range(3):
                    for b_i in range(len(dyn_dec.blocks)):
                        vf = v_full_list[b_i]
                        op_vf = _apply_sq_axis_full(a_ax, ph_pos, vf)
                        d_vals = np.sum(np.conj(vf) * op_vf, axis=0)
                        for ti in range(n_t):
                            means_a[a_ax, ti] += complex(np.sum(p_by_temp[ti][b_i] * d_vals))

                c_sp = np.zeros((n_t, 3, 3, n_steps + 1), dtype=np.complex128)
                for k_n in all_ks:
                    n_blocks = by_k.get(k_n, [])
                    if dq_shift is not None:
                        k_m_cands = [tuple((k_n[ax] - dq_shift[ax]) % dyn_dec.translation_periods[ax] for ax in range(len(k_n)))]
                    else:
                        k_m_cands = all_ks
                    for k_m in k_m_cands:
                        for b_m in by_k.get(k_m, []):
                            op_vm_3 = [_apply_sq_axis_full(ax, ph_pos, v_full_list[b_m]) for ax in range(3)]
                            e_m = dyn_eigs[b_m][0][None, :]
                            for b_n in n_blocks:
                                mats_3 = [v_full_list[b_n].conj().T @ op_vm_3[ax] for ax in range(3)]
                                if b_n != b_m and max(float(np.max(np.abs(m))) for m in mats_3) <= 1.0e-14:
                                    continue
                                evaluated_block_pairs += 1
                                de = dyn_eigs[b_n][0][:, None] - e_m
                                osc = np.exp(1.0j * times[:, None, None] * de[None, :, :])
                                for ti in range(n_t):
                                    mc_3 = [
                                        (
                                            mats_3[ax]
                                            - np.diag(np.full(mats_3[ax].shape[0], means_a[ax, ti], dtype=np.complex128))
                                            if b_n == b_m
                                            else mats_3[ax]
                                        )
                                        for ax in range(3)
                                    ]
                                    st_3 = np.stack(mc_3, axis=0)  # (3, dim_n, dim_m)
                                    cross = p_by_temp[ti][b_n][None, None, :, None] * (st_3[:, None, :, :] * np.conj(st_3[None, :, :, :]))
                                    c_sp[ti] += np.einsum("abnm,tnm->abt", cross, osc)

                gw_ten_all[:, :, :, iq, :] = np.einsum("ai,tijs,bj->tabs", g_al_c, c_sp, g_al_c)

        gw_ten_qt = gw_ten_all[:, :, :, :n_q, :]
        gw_ten_neg_qt = gw_ten_all[:, :, :, neg_q_eval_idx, :]
        gw_loc_ten = np.mean(gw_ten_all[:, :, :, n_q_eval:, :], axis=3) if (need_local_t1 and n_loc_eff > 0) else None

        from .thermo_dynamics import (
            _get_cluster_period_vectors,
            _is_complete_reciprocal_mesh,
            _is_translation_invariant_cluster,
            _resolve_hyperfine_site_clusters,
            _scale_q_vectors_to_inv_angstrom,
        )
        period_vecs_sym = tuple(_get_cluster_period_vectors(dyn_dec.original_spec, n_s, pos_use.shape[1]))
        is_ti_sym = _is_translation_invariant_cluster(dyn_dec.original_spec, n_s)

        # Exact real-space spacetime correlator C_{ab}(r_j, t; r_0, T) for `source_sites=auto_srcs` (`RE-19`):
        # When transferred hyperfine_bonds are requested, also include any coupled sites needed for real-space 1/T1.
        st_srcs: List[int] = [int(s) for s in auto_srcs]
        clusters_sym_pre: List[List[Tuple[int, np.ndarray]]] | None = None
        if has_nmr_req and hyperfine_bonds is not None:
            g_spin_s_pre = None if is_mag_obs else g_base_unaligned
            clusters_sym_pre = _resolve_hyperfine_site_clusters(
                pos_use, auto_srcs, n_s, hyperfine_bonds, period_vecs_sym, g_spin_mat=g_spin_s_pre
            )
            if clusters_sym_pre is not None:
                seen_st = set(st_srcs)
                for matched_s in clusters_sym_pre:
                    for j_c, _ in matched_s:
                        if int(j_c) not in seen_st:
                            seen_st.add(int(j_c))
                            st_srcs.append(int(j_c))
        n_src_sym = len(st_srcs)
        n_auto_srcs = len(auto_srcs)
        src_idx_arr = np.asarray(st_srcs, dtype=np.int64)
        gw_ten_st: np.ndarray | None = None
        if has_bravais_mesh and n_src_sym > 0:
            gw_bravais_qt = gw_ten_all[:, :, :, bravais_eval_idx, :]
            inv_ph = np.exp(+1.0j * ((pos_use[None, :, :] - pos_use[src_idx_arr, None, :]) @ q_def_use.T))
            gw_ten_st = np.einsum("sjm,TabmS->TabsSj", inv_ph, gw_bravais_qt) / float(n_s)
        elif n_s <= 10 and n_src_sym > 0:
            if dyn_dec.discovery.continuous_spin_symmetry == "SU(2)" and dyn_dec.uses_su2_highest_weight:
                by_two_s_st: Dict[int, List[int]] = {}
                for b_i, blk in enumerate(dyn_dec.blocks):
                    by_two_s_st.setdefault(int(blk.quantum_numbers["total_spin_two_s"]), []).append(b_i)
                sz_d_st: Dict[int, np.ndarray] = {}
                for nd_k, st_nd in dyn_dec.ambient_bases.items():
                    sz_m = np.zeros((n_s, st_nd.size), dtype=np.float64)
                    for j in range(n_s):
                        bj = (st_nd >> np.uint32(n_s - 1 - j)) & np.uint32(1)
                        sz_m[j] = np.where(bj == 0, 0.5, -0.5)
                    sz_d_st[int(nd_k)] = sz_m
                eye_sites = np.eye(n_s, dtype=np.complex128)
                czz_st = np.zeros((n_t, n_src_sym, n_steps + 1, n_s), dtype=np.complex128)
                for two_s_v, n_blks in by_two_s_st.items():
                    sv = 0.5 * float(two_s_v)
                    nd_v = (n_s - two_s_v) // 2
                    if two_s_v > 0:
                        we0 = float((two_s_v + 1) * (sv + 1.0)) / (3.0 * sv)
                        sz_amb = sz_d_st[nd_v]
                        for b_n in n_blks:
                            vn = v_eig_in_amb[b_n]
                            e_n = dyn_eigs[b_n][0][:, None]
                            for b_m in n_blks:
                                mat_j = np.einsum("an,ja,am->jnm", np.conj(vn), sz_amb, v_eig_in_amb[b_m])
                                if float(np.max(np.abs(mat_j))) <= 1.0e-15:
                                    continue
                                cross_sj = mat_j[None, :, :, :] * np.conj(mat_j[src_idx_arr, None, :, :])
                                osc = np.exp(1.0j * times[:, None, None] * (e_n - dyn_eigs[b_m][0][None, :])[None, :, :])
                                for ti in range(n_t):
                                    w_sj = we0 * (p_by_temp[ti][b_n][None, None, :, None] * cross_sj)
                                    czz_st[ti] += np.einsum("sjnm,tnm->stj", w_sj, osc)
                    if two_s_v >= 2 and (two_s_v - 2) in by_two_s_st:
                        wem = float(two_s_v + 1) / 6.0
                        st_m_a = dyn_dec.ambient_bases[nd_v + 1]
                        st_n_a = dyn_dec.ambient_bases[nd_v]
                        for b_m in by_two_s_st[two_s_v - 2]:
                            sp_j_vm = [
                                _apply_s_plus_between_sz_sectors(
                                    st_m_a, st_n_a, n_s, v_eig_in_amb[b_m], site_weights=eye_sites[j], use_cpp=use_cpp_dyn
                                )
                                for j in range(n_s)
                            ]
                            e_m = dyn_eigs[b_m][0][None, :]
                            for b_n in n_blks:
                                vn_c = v_eig_in_amb[b_n].conj().T
                                mat_j = np.stack([vn_c @ sp_j_vm[j] for j in range(n_s)], axis=0)
                                if float(np.max(np.abs(mat_j))) <= 1.0e-15:
                                    continue
                                cross_sj = mat_j[None, :, :, :] * np.conj(mat_j[src_idx_arr, None, :, :])
                                osc = np.exp(1.0j * times[:, None, None] * (dyn_eigs[b_n][0][:, None] - e_m)[None, :, :])
                                for ti in range(n_t):
                                    w_sj = wem * (p_by_temp[ti][b_n][None, None, :, None] * cross_sj)
                                    czz_st[ti] += np.einsum("sjnm,tnm->stj", w_sj, osc)
                    if (two_s_v + 2) in by_two_s_st:
                        wep = float(two_s_v + 3) / 6.0
                        st_n_a = dyn_dec.ambient_bases[nd_v]
                        st_m_a = dyn_dec.ambient_bases[nd_v - 1]
                        for b_n in n_blks:
                            sp_j_vn = [
                                _apply_s_plus_between_sz_sectors(
                                    st_n_a, st_m_a, n_s, v_eig_in_amb[b_n], site_weights=eye_sites[j], use_cpp=use_cpp_dyn
                                )
                                for j in range(n_s)
                            ]
                            e_n = dyn_eigs[b_n][0][:, None]
                            for b_m in by_two_s_st[two_s_v + 2]:
                                vm_c = v_eig_in_amb[b_m].conj().T
                                # <n, S | S_j^- | m, S+1> == conj(<m, S+1 | S_j^+ | n, S>)
                                mat_j = np.stack([np.conj(vm_c @ sp_j_vn[j]).T for j in range(n_s)], axis=0)
                                if float(np.max(np.abs(mat_j))) <= 1.0e-15:
                                    continue
                                cross_sj = mat_j[None, :, :, :] * np.conj(mat_j[src_idx_arr, None, :, :])
                                osc = np.exp(1.0j * times[:, None, None] * (e_n - dyn_eigs[b_m][0][None, :])[None, :, :])
                                for ti in range(n_t):
                                    w_sj = wep * (p_by_temp[ti][b_n][None, None, :, None] * cross_sj)
                                    czz_st[ti] += np.einsum("sjnm,tnm->stj", w_sj, osc)
                ggt_st = (g_al @ g_al.T).astype(np.complex128)
                gw_ten_st = ggt_st[None, :, :, None, None, None] * czz_st[:, None, None, :, :, :]
            else:
                full_dim_st = 1 << n_s
                vf_cols: List[np.ndarray] = []
                ev_cols: List[np.ndarray] = []
                pt_cols: List[List[np.ndarray]] = [[] for _ in range(n_t)]
                for b_i, blk in enumerate(dyn_dec.blocks):
                    st_b = dyn_dec.ambient_bases[blk.ambient_key]
                    vf = np.zeros((full_dim_st, blk.dim), dtype=np.complex128)
                    vf[st_b, :] = v_eig_in_amb[b_i]
                    vf_cols.append(vf)
                    ev_cols.append(dyn_eigs[b_i][0])
                    for ti in range(n_t):
                        pt_cols[ti].append(p_by_temp[ti][b_i])
                v_all_st = np.concatenate(vf_cols, axis=1)
                e_all_st = np.concatenate(ev_cols, axis=0)
                p_all_st = [np.concatenate(pt_cols[ti], axis=0) for ti in range(n_t)]
                idx_st = np.arange(full_dim_st, dtype=np.uint32)

                s_eig_st: Dict[Tuple[int, int], np.ndarray] = {}
                for j in range(n_s):
                    bit_j = np.uint32(1 << (n_s - 1 - j))
                    is_dn_j = (idx_st & bit_j) != 0
                    tgt_j = idx_st ^ bit_j
                    s_eig_st[(0, j)] = 0.5 * (v_all_st.conj().T @ v_all_st[tgt_j, :])
                    sgn_y = np.where(is_dn_j, +0.5j, -0.5j)[:, None]
                    s_eig_st[(1, j)] = v_all_st.conj().T @ (sgn_y * v_all_st[tgt_j, :])
                    sgn_z = np.where(is_dn_j, -0.5, +0.5)[:, None]
                    s_eig_st[(2, j)] = v_all_st.conj().T @ (sgn_z * v_all_st)

                o_stacks_st: List[np.ndarray] = []
                for a_ax in range(3):
                    o_stacks_st.append(
                        np.stack(
                            [
                                float(g_al[a_ax, 0]) * s_eig_st[(0, j)]
                                + float(g_al[a_ax, 1]) * s_eig_st[(1, j)]
                                + float(g_al[a_ax, 2]) * s_eig_st[(2, j)]
                                for j in range(n_s)
                            ],
                            axis=0,
                        )
                    )
                osc_st = np.exp(1.0j * times[:, None, None] * (e_all_st[:, None] - e_all_st[None, :])[None, :, :])
                gw_ten_st = np.zeros((n_t, 3, 3, n_src_sym, n_steps + 1, n_s), dtype=np.complex128)
                for ti in range(n_t):
                    pn_t = p_all_st[ti]
                    pm_t = pn_t[:, None]
                    means_st = np.array(
                        [
                            [float(np.sum(pn_t * np.real(np.diag(o_stacks_st[a_ax][j])))) for j in range(n_s)]
                            for a_ax in range(3)
                        ],
                        dtype=np.float64,
                    )
                    for b_ax in range(3):
                        for s_i, r0 in enumerate(st_srcs):
                            c_nm = pm_t * o_stacks_st[b_ax][r0].T
                            for a_ax in range(3):
                                ac_p = o_stacks_st[a_ax] * c_nm[None, :, :]
                                disc_v = means_st[a_ax] * means_st[b_ax, r0]
                                gw_ten_st[ti, a_ax, b_ax, s_i] = (
                                    np.einsum("jnm,tnm->tj", ac_p, osc_st) - disc_v[None, :]
                                )

        # Convert real-time greater correlation tensor C_{ab}(q, t; T) into S_{ab}(q, w; T), chi''_{ab}, and Moriya 1/T1!
        gw_qt_sel = np.stack([gw_ten_qt[:, ax, ax, :, :] for ax in comp_idxs], axis=1)
        gw_qt_neg_sel = np.stack([gw_ten_neg_qt[:, ax, ax, :, :] for ax in comp_idxs], axis=1)
        if gw_ten_st is not None and n_auto_srcs > 0:
            gw_st_sel: np.ndarray | None = np.stack([gw_ten_st[:, ax, ax, :n_auto_srcs] for ax in comp_idxs], axis=1)
            gw_loc_ten_from_st = np.mean(
                np.stack([gw_ten_st[:, :, :, si, :, auto_srcs[si]] for si in range(n_auto_srcs)], axis=0),
                axis=0,
            )
            if gw_loc_ten is None:
                gw_loc_ten = gw_loc_ten_from_st
            gw_loc_sel = np.stack([gw_loc_ten[:, ax, ax] for ax in comp_idxs], axis=1)
        elif gw_loc_ten is not None:
            gw_st_sel = None
            gw_loc_sel = np.stack([gw_loc_ten[:, ax, ax] for ax in comp_idxs], axis=1)
        else:
            gw_st_sel = None
            gw_loc_sel = np.mean(gw_qt_sel, axis=2)

        vv_diag = np.array([float(vv_full33[ax, ax]) for ax in comp_idxs], dtype=np.float64)
        gw_qw, sqw_c, chi_im, chi_sum, db_err = _wightman_time_to_frequency_spectra(
            wightman_qt=gw_qt_sel,
            temperatures_K=temps,
            times_meV_inv=times,
            omegas_meV=omegas,
            q_vectors=qs,
            eta_meV=eta_val,
            spectral_bandwidth_meV=spectral_span,
            vv_diag_emu_per_mol=vv_diag,
            wightman_neg_qt=gw_qt_neg_sel,
        )
        sqw_tot = np.sum(sqw_c, axis=1)
        sqw_ten_out, chi_im_ten_out, chi_sum_ten_out, ten_kms_err = _wightman_tensor_time_to_frequency_spectra(
            wightman_tensor_qt=gw_ten_qt,
            temperatures_K=temps,
            times_meV_inv=times,
            omegas_meV=omegas,
            q_vectors=qs,
            eta_meV=eta_val,
            vv_tensor_emu_per_mol=vv_full33,
            spectral_bandwidth_meV=spectral_span,
            wightman_tensor_neg_qt=gw_ten_neg_qt,
        )

        # Replace broadened Kubo susceptibility at q = 0 with exact eigenstate Kubo susceptibility (V16-83)
        q_norms_sym = np.linalg.norm(qs, axis=1)
        if float(np.min(q_norms_sym)) <= 1.0e-7:
            th_eigs = self._ensure_thermo_eigenstates()
            e0_th = min(float(w[0]) for w, _ in th_eigs if w.size > 0)
            g_al_kubo = None if is_mag_obs else dyn_dec.discovery.u1_alignment_rotation_SO3
            chi_ex_ten = (
                self._compute_exact_kubo_susceptibility_emu_per_mol(temps, e0_th, th_eigs, g_al_override=g_al_kubo)
                + vv_full33[None, :, :]
            )
            chi_sum_ten_out = chi_ex_ten
            for ci, ax in enumerate(comp_idxs):
                chi_sum[:, ci] = chi_ex_ten[:, ax, ax]

        w3_full = np.stack([gw_ten_qt[:, a, a, :, :] for a in (0, 1, 2)], axis=1)
        nmr_iso_out: str | None = None
        nmr_ff: np.ndarray | None = None
        nmr_t1: np.ndarray | None = None
        nmr_t1t: np.ndarray | None = None
        nmr_t1_diag: np.ndarray | None = None
        nmr_t1_off: np.ndarray | None = None
        if has_nmr_req:
            hf_field_sym: np.ndarray | None = None
            if hyperfine_bonds is not None:
                if gw_ten_st is not None:
                    src_to_idx_s = {int(s): i for i, s in enumerate(st_srcs)}
                    clusters_sym = clusters_sym_pre
                    if clusters_sym is not None:
                        hf_acc_s = np.zeros((n_t, 3, 3, times.size), dtype=np.complex128)
                        n_valid_s = 0
                        for matched_s in clusters_sym:
                            cl_ok = True
                            cl_acc = np.zeros((n_t, 3, 3, times.size), dtype=np.complex128)
                            for j_a, a_mat in matched_s:
                                for j_b, b_mat in matched_s:
                                    if j_b in src_to_idx_s:
                                        c_jb_ja = gw_ten_st[:, :, :, src_to_idx_s[j_b], :, j_a]
                                    elif is_ti_sym and 0 in src_to_idx_s and pos_use.shape[1] == 1:
                                        c_jb_ja = gw_ten_st[:, :, :, src_to_idx_s[0], :, (j_a - j_b) % n_s]
                                    else:
                                        cl_ok = False
                                        break
                                    cl_acc += np.einsum("pa,tabs,qb->tpqs", a_mat, c_jb_ja, b_mat)
                                if not cl_ok:
                                    break
                            if cl_ok:
                                hf_acc_s += cl_acc
                                n_valid_s += 1
                        if n_valid_s > 0:
                            hf_field_sym = hf_acc_s / float(n_valid_s)
                if hf_field_sym is None and (not _is_complete_reciprocal_mesh(qs, pos_use, n_s) or not is_ti_sym):
                    raise ValueError(
                        "Transferred-hyperfine NMR 1/T_1 (hyperfine_bonds) cannot be evaluated from an "
                        "incomplete q-vector list or multi-sublattice cluster without real-space correlators covering all coupled sites."
                    )
            t1_d = _compute_si_moriya_nmr_t1(
                temperatures_K=temps,
                omegas_meV=omegas,
                q_vectors=qs,
                components=("x", "y", "z"),
                wightman_qt_3=w3_full,
                wightman_tensor_qt_33=gw_ten_qt,
                wightman_loc_tensor_33=gw_loc_ten,
                wightman_hyperfine_field_33=hf_field_sym,
                use_off_diagonal_correlations=use_off_diagonal_correlations,
                times_meV_inv=times,
                eta_meV=eta_val,
                isotope=str(nmr_isotope or "63Cu"),
                hyperfine_bonds=hyperfine_bonds,
                hyperfine_T_per_muB=hyperfine_T_per_muB,
                field_direction=field_direction,
                larmor_freq_MHz=larmor_freq_MHz,
                g_tensor_for_spin_obs=(None if is_mag_obs else g_base_unaligned),
            )
            nmr_iso_out = t1_d["isotope"]
            nmr_ff = t1_d["form_factor_perp"]
            nmr_t1 = t1_d["inv_t1_s_inv"]
            nmr_t1t = t1_d["inv_t1_T_s_inv_K_inv"]
            nmr_t1_diag = t1_d["inv_t1_diagonal_only_s_inv"]
            nmr_t1_off = t1_d["off_diagonal_contribution_s_inv"]

        nv_rates: np.ndarray | None = None
        if nv_standoff_angstrom is not None:
            qs_inv_a = _scale_q_vectors_to_inv_angstrom(dyn_dec.original_spec, qs)
            w0_idx = int(np.argmin(np.abs(omegas)))
            nv_rates = np.array(
                [
                    float(nv_stray_field_t1_rate(qs_inv_a, sqw_tot[ti, :, w0_idx], float(nv_standoff_angstrom))["nv_relaxation_rate_index"])
                    for ti in range(n_t)
                ],
                dtype=np.float64,
            )

        rot_ls = None
        if getattr(dyn_dec.original_spec, "family", "") in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
            from .jkgamma import CRYST_TO_CUBIC_MATRIX

            rot_ls = CRYST_TO_CUBIC_MATRIX.copy()  # q in the (a, b, c*) axes of the layer, spins in the cubic axes
        from .thermo_dynamics import _resolve_source_sites

        # Like the other dynamics functions: the result counts the sites of the full lattice, vacancies included.
        site_numbers = _resolve_source_sites(dyn_dec.original_spec, n_s, "all", ())[1]
        res = FiniteTDynamicsResult(
            _lattice_to_spin_rotation=rot_ls,
            method_used="symmetry_irrep_lehmann",
            backend_used="cpp20_irrep_selection_rules" if used_cpp_dyn else "python_irrep_selection_rules",
            observable=observable,
            num_sites=n_s,
            local_dim=2,
            chi_cool=dyn_dec.certificate.largest_block,
            chi_dyn=dyn_dec.certificate.largest_block,
            evolver_used="exact_irrep_spectral",
            temperatures_K=temps,
            times_meV_inv=times,
            omegas_meV=omegas,
            q_vectors=qs,
            source_sites=tuple(site_numbers[c] for c in auto_srcs),
            components=comp_names,
            eta_broadening_meV=eta_val,
            wightman_qt=gw_qt_sel,
            wightman_local_t=gw_loc_sel,
            wightman_spacetime=gw_st_sel,
            wightman_qw=gw_qw,
            sqw_components=sqw_c,
            sqw_total=sqw_tot,
            chi_imag_components=chi_im,
            chi_kubo_sum_rule_emu_per_mol=chi_sum,
            detailed_balance_max_rel_error=db_err,
            half_cut_entropy_max=np.zeros(n_t, dtype=np.float64),
            max_bond_dim_used=np.full(n_t, dyn_dec.certificate.largest_block, dtype=np.int64),
            wightman_tensor_qt=gw_ten_qt,
            wightman_tensor_spacetime=gw_ten_st,
            sqw_tensor=sqw_ten_out,
            chi_imag_tensor=chi_im_ten_out,
            chi_kubo_sum_rule_tensor_emu_per_mol=chi_sum_ten_out,
            tensor_kms_antisym_error=ten_kms_err,
            nmr_isotope=nmr_iso_out,
            nmr_larmor_freq_MHz=float(larmor_freq_MHz),
            nmr_form_factor_perp=nmr_ff,
            nmr_inv_t1_s_inv=nmr_t1,
            nmr_inv_t1_T_s_inv_K_inv=nmr_t1t,
            nmr_inv_t1_diagonal_only_s_inv=nmr_t1_diag,
            nmr_off_diagonal_t1_contribution_s_inv=nmr_t1_off,
            nv_relaxation_rate_index=nv_rates,
            elapsed_s=time.perf_counter() - t_start,
            _wightman_qt_full3=w3_full,
            _wightman_tensor_qt_full33=gw_ten_qt,
            _wightman_loc_tensor33=gw_loc_ten,
            _resolved_g_tensor=g_base_unaligned,
            _site_positions=pos_use.copy(),
            _period_vecs=period_vecs_sym,
            _is_ti_cluster=is_ti_sym,
            _compact_source_sites=tuple(auto_srcs),
            site_numbers=site_numbers,
        )
        res.symmetry_certificate = dyn_dec.certificate.to_dict()  # type: ignore[attr-defined]
        res.selection_rule_stats = {  # type: ignore[attr-defined]
            "evaluated_block_pairs": evaluated_block_pairs,
            "total_possible_block_pairs": total_possible_pairs,
            "pruned_fraction": 1.0 - (float(evaluated_block_pairs) / float(max(1, total_possible_pairs))),
            "uses_wigner_eckart_su2": bool(dyn_dec.uses_su2_highest_weight),
        }
        return res


# ============================================================================
# 5. Head-to-Head Verification Against Unreduced Solvers (`R_dim` & `R_time`)
# ============================================================================


def _unreduced_dynamics_reference_bytes(dim: int, n_sites: int, n_times: int) -> int:
    """
    Peak complex128 storage of `exact_lehmann_dynamical_spin_correlations` on the full 3x3 tensor path:
    site operators in the eigenbasis held twice (dict + stacked, `2 * 3 * n_sites` matrices), the
    `(n_times, dim, dim)` phase tensor, one `(n_sites, dim, dim)` product buffer, the `(3, 3, dim, dim)`
    cross term and the Hamiltonian / eigenvector workspace (about 4 matrices).
    """
    n_mats = 2 * 3 * int(n_sites) + int(n_times) + int(n_sites) + 9 + 4
    return 16 * int(dim) * int(dim) * n_mats


def verify_symmetry_reduction_against_unreduced(
    model_or_spec: Any,
    *,
    temperatures_K: Sequence[float] = (8.0, 25.0),
    check_dynamics: bool = True,
    q_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
    nmr_isotope: str = "63Cu",
    hyperfine_T_per_muB: float = 1.2,
    t_max_meV_inv: float = 6.0,
    dt_meV_inv: float = 0.1,
    eta_broadening_meV: float = 0.45,
    max_dynamics_reference_GiB: float = 4.0,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Cross-validates `SymmetryReducedSolver` directly against unreduced full-Hilbert-space solvers
    (`run_ftlm_thermodynamics(method="exact_full")` and `exact_lehmann_dynamical_spin_correlations`),
    separating rounding-precision algebraic residuals (`< 10^{-10}`) from measured wall-clock speedup
    `R_time = t_unreduced / t_reduced`!

    The unreduced dynamics reference keeps every site operator and the full `(n_times, dim, dim)`
    phase tensor in memory (about 2.3 GiB for 10 spin-1/2 sites, 9.4 GiB for 11, 40 GiB for 12 with the
    default time grid). When that estimate exceeds `max_dynamics_reference_GiB` the dynamics comparison
    is skipped (`dynamics_comparison is None`, reason in `dynamics_skipped_reason`) and the spectral
    and thermodynamic comparisons are still returned.
    """
    from .ftlm import run_ftlm_thermodynamics
    from .thermo_dynamics import exact_lehmann_dynamical_spin_correlations

    temps = np.asarray(temperatures_K, dtype=np.float64)

    # 1. Symmetry-reduced run (timing includes basis build + block diagonalization + Kubo!)
    t_red0 = time.perf_counter()
    solver = SymmetryReducedSolver(model_or_spec, use_cpp=use_cpp)
    spec_red = solver.full_spectrum_meV()
    th_red = solver.solve_thermodynamics(temps, method="exact_irrep_lehmann")
    t_red_thermo = time.perf_counter() - t_red0

    # 2. Unreduced full-2^N dense reference
    sp = solver.thermo_decomposition.original_spec
    t_un0 = time.perf_counter()
    th_un = run_ftlm_thermodynamics(sp, temps, method="exact_full")
    t_un_thermo = time.perf_counter() - t_un0

    # Reconstruct exact unreduced spectrum for spectral residual check
    from .ftlm import _compact_vacancy_pauli_table

    h_tab, _, _ = build_pauli_hamiltonian(sp)
    h_tab = _compact_vacancy_pauli_table(h_tab, sp)
    dim_f = 1 << int(h_tab.num_qubits)
    diag_f, r_f, c_f, v_f = _build_spin_half_ambient_sparse_coo(
        h_tab, np.arange(dim_f, dtype=np.uint32), solver.thermo_decomposition.energy_scale_meV
    )
    hm_full = _dense_from_sparse_coo(diag_f, r_f, c_f, v_f)
    hm_full = 0.5 * (hm_full + hm_full.conj().T)
    if float(np.max(np.abs(np.imag(hm_full)))) <= 1.0e-15:
        spec_un = np.linalg.eigvalsh(np.real(hm_full))
    else:
        try:
            spec_un = np.linalg.eigvalsh(hm_full)
        except np.linalg.LinAlgError:
            a_r, b_i = np.real(hm_full), np.imag(hm_full)
            spec_un = np.linalg.eigvalsh(np.block([[a_r, -b_i], [b_i, a_r]]))[0::2]

    # Exact unreduced log(Z) and free energy from spec_un
    e0_un = float(spec_un[0])
    f_un_mev = np.array(
        [
            (e0_un - KB_MEV_PER_K * float(tk) * math.log(float(np.sum(np.exp(-(spec_un - e0_un) / (KB_MEV_PER_K * float(tk)))))))
            / float(solver.discovery.num_sites)
            for tk in temps
        ],
        dtype=np.float64,
    )
    spec_res = float(np.max(np.abs(spec_red - spec_un)))
    u_res = float(np.max(np.abs(th_red["internal_energy_per_site_meV"] - th_un.internal_energy_per_site_meV)))
    f_res = float(np.max(np.abs(th_red["free_energy_per_site_meV"] - f_un_mev)))
    s_res = float(np.max(np.abs(th_red["entropy_J_per_mol_K"] - th_un.entropy_J_per_mol_K)))
    c_res = float(np.max(np.abs(th_red["specific_heat_J_per_mol_K"] - th_un.specific_heat_J_per_mol_K)))
    chi_res = float(np.max(np.abs(th_red["chi_total_emu_per_mol"] - th_un.chi_kubo_tensor_emu_per_mol)))

    dyn_report: Dict[str, Any] | None = None
    obs_res = max(u_res, f_res, s_res, c_res, chi_res)
    dyn_skipped_reason: str | None = None
    if not check_dynamics:
        dyn_skipped_reason = "check_dynamics=False"
    elif dim_f > 4096:
        dyn_skipped_reason = f"unreduced dynamics reference limited to dim <= 4096 (got dim = {dim_f})"
    else:
        n_times_ref = max(1, int(round(float(t_max_meV_inv) / float(dt_meV_inv)))) + 1
        ref_gib = _unreduced_dynamics_reference_bytes(dim_f, int(solver.discovery.num_sites), n_times_ref) / float(1 << 30)
        if ref_gib > float(max_dynamics_reference_GiB):
            dyn_skipped_reason = (
                f"unreduced dynamics reference needs about {ref_gib:.1f} GiB "
                f"(> max_dynamics_reference_GiB = {float(max_dynamics_reference_GiB):g})"
            )
    if dyn_skipped_reason is None:
        t_d_red0 = time.perf_counter()
        dyn_red = solver.solve_dynamical_correlations(
            temps,
            q_vectors=q_vectors,
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            eta_broadening_meV=eta_broadening_meV,
            nmr_isotope=nmr_isotope,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
        )
        t_d_red = time.perf_counter() - t_d_red0

        t_d_un0 = time.perf_counter()
        dyn_un = exact_lehmann_dynamical_spin_correlations(
            sp,
            temps,
            q_vectors=q_vectors,
            t_max_meV_inv=t_max_meV_inv,
            dt_meV_inv=dt_meV_inv,
            eta_broadening_meV=eta_broadening_meV,
            nmr_isotope=nmr_isotope,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
        )
        t_d_un = time.perf_counter() - t_d_un0

        assert dyn_red.sqw_tensor is not None and dyn_un.sqw_tensor is not None
        sqw_res = float(np.max(np.abs(dyn_red.sqw_tensor - dyn_un.sqw_tensor)))
        t1_rel = float(
            np.max(
                np.abs(np.asarray(dyn_red.nmr_inv_t1_s_inv) - np.asarray(dyn_un.nmr_inv_t1_s_inv))
                / np.maximum(1.0e-12, np.abs(np.asarray(dyn_un.nmr_inv_t1_s_inv)))
            )
        )
        obs_res = max(obs_res, sqw_res, t1_rel)
        dyn_report = {
            "sqw_tensor_max_abs_diff": sqw_res,
            "nmr_inv_t1_max_rel_diff_same_broadening": t1_rel,
            "reduced_dynamics_seconds": round(t_d_red, 5),
            "unreduced_dynamics_seconds": round(t_d_un, 5),
            "dynamics_wall_time_speedup_R_time": float(t_d_un / max(1.0e-9, t_d_red)),
            "selection_rule_stats": getattr(dyn_red, "selection_rule_stats", {}),
        }

    r_time_thermo = float(t_un_thermo / max(1.0e-9, t_red_thermo))
    solver.certificate.wall_time_speedup_ratio = r_time_thermo
    solver.certificate.spectral_residual = spec_res
    solver.certificate.observable_residual = obs_res

    return {
        "discovery": solver.discovery.to_dict(),
        "certificate": solver.certificate.to_dict(),
        "dimension_reduction_R_dim": solver.certificate.dimension_reduction_ratio,
        "thermo_wall_time_speedup_R_time": r_time_thermo,
        "reduced_thermo_seconds": round(t_red_thermo, 5),
        "unreduced_thermo_seconds": round(t_un_thermo, 5),
        "spectral_residual_meV": spec_res,
        "internal_energy_residual_meV": u_res,
        "free_energy_residual_meV": f_res,
        "specific_heat_residual_J_mol_K": c_res,
        "kubo_chi_tensor_residual_emu_mol": chi_res,
        "dynamics_comparison": dyn_report,
        "dynamics_skipped_reason": dyn_skipped_reason,
        "all_exact_within_rounding": bool(
            solver.certificate.dimension_sum_verified
            and spec_res < 1.0e-9
            and obs_res < 1.0e-8
        ),
    }
