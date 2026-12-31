# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Exact Unitary Representation Frames (`equipoise.frames`)
========================================================

Implements `UnitaryFrame` (`StageKind.EXACT_UNITARY`), separating **exact, invertible unitary
representation changes** `H_eff = U^dag H U` (`|Psi_phys> = U |Phi_eff>`, `O_eff = U^dag O U`)
from approximate low-energy subspace projections (`StageKind.SUBSPACE_PROJECTION` in
`equipoise.single_ion` / `equipoise.downfolding`):

1. **`UnitaryFrame` Base & `SpectrumInvarianceCertificate`**:
   - Composable (`F_1 @ F_2 = F_1.compose(F_2)`), invertible (`F.inverse()`), and observable-complete
     (`F.pullback_observable_table(obs_table)`).
   - Automatic small-cluster certification (`F.verify_spectrum_invariance(...)`) verifying:
     * Full `2^P` eigenvalue spectrum invariance `max_n |E_n(H_eff) - E_n(H_0)| <= tol`,
     * Matrix-level unitary conjugation `||U^dag H_0 U - H_eff||_F <= tol` (`P <= 8`),
     * Exact algebraic inverse round-trip `||(F @ F^-1)(H_0) - H_0||_F <= tol`,
     * Degeneracy-safe canonical thermal observable pullback
       `|Tr(e^{-beta H_eff} O_eff)/Z - Tr(e^{-beta H_0} O_0)/Z| <= tol`.

2. **Concrete Exact Unitary Frames**:
   - **`IdentityFrame`**: Reference `U = I` baseline.
   - **`CliffordFrame`**: Exact symplectic stabilizer circuit `C in Cl_P` (`M_eff == M_0`,
     supporting `from_kitaev_flux_disentangler` and `from_camps_solver`).
   - **`GaussianOrbitalFrame`**: Exact `SO(2P)` Majorana / `U(P)` Fermionic Gaussian orbital
     transformation (`c_p^dag -> sum_q u_{pq}^* d_q^dag`, embedding `U(P) -> SO(2P)` with
     `det(O) == |det(u)|^2 == +1` so global fermion parity `(-1)^N = prod_q Z_q` is strictly
     preserved even under odd orbital permutations). Transforms arbitrary `PauliSumTable`
     operators via the exact Pauli <-> Majorana Clifford-algebra isomorphism (`M_eff >= M_0`,
     zero approximation). Includes physics-driven constructors for correlated fermions:
       * `rung_bonding_frame(spec)`: Spatially local bonding/antibonding (or RHF-hybridized cell)
         dimer/trimer basis for `hubbard_2d` ladders, `multilayer_hubbard_2d` bilayers/trilayers,
         and `periodic_anderson_1d` heavy-fermion chains (`Span_eff ~ Span_0`, `O(P)` terms),
       * `kinetic_band_frame(spec)`: Exact `U = 0` 1-body eigenmode basis (`chi = 1` exact at `U = 0`),
       * `hartree_fock_natural_orbital_frame(spec)`: Self-consistent Restricted Hartree-Fock
         mean-field eigen-orbital basis ordered by ascending RHF orbital energy,
       * `permutation_frame(num_qubits, perm)`: Exact fermionic mode-reordering frame.
   - **`CompositeFrame`**: Heterogeneous composition `(F_1, F_2, ...)` such as
     `GaussianOrbitalFrame @ CliffordFrame` (rotating orbitals into a bonding or Hartree-Fock
     basis first, then applying 12-coset `Z_2^F` Clifford disentanglers on top).

3. **Variational Solver Bridge (`run_framed_experiment`)**:
   - Solves any `d = 2` qubit/fermion `SpinModelSpec` inside an arbitrary `UnitaryFrame` using
     either 2-site DMRG (`post_solver="mps"`) or symmetry-matched CAMPS (`post_solver="camps"`),
     returning unpenalized `<H_phys>`, `<H_phys^2> - <H_phys>^2`, `<(-1)^N>`, effective Pauli
     term/span ratios, the total composed frame `frame @ C_learned`, and all pulled-back
     model observables (`pair_rung_singlet_conn_nonlocal_sum`, `pair_interlayer_nonlocal_nn_mean`,
     `double_occupancy`, `mean_local_kondo_singlet`, etc.).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import combinations
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .camps import (
    CL2_ENTANGLING_COSETS,
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    CliffordAugmentedMPS,
    CliffordGate,
    PauliSumTable,
    apply_clifford_gates_statevector,
    pauli_table_locality_stats,
)
from .fermion import FermionicLatticeModel, _PenalizedFermionPauliAdapter
from .jkgamma import (
    _PAULI_MUL_G,
    build_pauli_table_squared,
    deduplicate_pauli_terms,
)
from .kondo import build_kondo_hybrid_bond_cosets
from .lab import SpinModelSpec, _compact_pauli_table_vacancies, build_pauli_hamiltonian
from .multilayer_hubbard import (
    MultilayerHubbardModel,
    _build_multilayer_multi_slater_tensors,
    _measure_multilayer_observables_on_camps,
)
from .single_ion import StageKind


# ============================================================================
# 1. Exact Pauli <-> Majorana Clifford-Algebra Bijection & SO(2P) Transformer
# ============================================================================


def _mul_majorana_monomial(
    c1: complex, m1: int, c2: complex, m2: int
) -> Tuple[complex, int]:
    """
    Multiplies `(c1 * gamma^{m1}) * (c2 * gamma^{m2})` in `Cl(R^{2P})` (`{gamma_a, gamma_b} = 2 delta_{ab}`),
    where integer bitmask `m` encodes sorted ascending product `prod_{j in m} gamma_j`.
    """
    inv = 0
    tmp = m2
    while tmp:
        lsb = tmp & -tmp
        b = lsb.bit_length() - 1
        inv += (m1 >> (b + 1)).bit_count()
        tmp ^= lsb
    sign = -1.0 if (inv & 1) else 1.0
    return c1 * c2 * sign, m1 ^ m2


def _pauli_row_to_majorana(
    num_qubits: int,
    x_row: np.ndarray,
    z_row: np.ndarray,
    sign_bit: int = 0,
) -> Tuple[complex, int]:
    """
    Maps `(-1)^{sign_bit} * bigotimes_{q=0}^{P-1} sigma_q^{(x_q, z_q)}` to its unique Majorana
    monomial `(coeff, bitmask)` under `gamma_{2q} = Z_{<q} X_q`, `gamma_{2q+1} = Z_{<q} Y_q`,
    `Z_q = -i gamma_{2q} gamma_{2q+1}`.

    Fast O(P) left-to-right pass tracking cumulative prefix parity of `X/Y` operators!
    """
    c: complex = -1.0 + 0.0j if (int(sign_bit) & 1) else 1.0 + 0.0j
    mask = 0
    # Instead of O(P^2) prefix loops, note:
    # Write X_q = Z_{<q} gamma_{2q}, Y_q = Z_{<q} gamma_{2q+1}.
    # Count how many X/Y operators appear STRICTLY AFTER site q (`suffix_xy`): each brings one Z_q!
    # So total Z_q power at site q (before local gamma_{2q / 2q+1} at site q) is:
    #   Wait: carry exact sequential multiplication using cached Z_{<q} prefix `(c_pref, m_pref)` in O(P)!
    c_pref: complex = 1.0 + 0.0j
    m_pref: int = 0
    for q in range(int(num_qubits)):
        xb = int(x_row[q])
        zb = int(z_row[q])
        z_pair = (1 << (2 * q)) | (1 << (2 * q + 1))
        if xb == 0 and zb == 1:
            c, mask = _mul_majorana_monomial(c, mask, -1.0j, z_pair)
        elif xb == 1:
            c, mask = _mul_majorana_monomial(c, mask, c_pref, m_pref)
            bit = (2 * q + 1) if zb == 1 else (2 * q)
            c, mask = _mul_majorana_monomial(c, mask, 1.0 + 0.0j, 1 << bit)
        # Advance prefix Z_{0..q} = Z_{0..q-1} * (-i gamma_{2q} gamma_{2q+1}) (disjoint higher bits -> inv == 0!)
        c_pref *= -1.0j
        m_pref |= z_pair
    return c, mask


def _majorana_to_pauli_row(
    num_qubits: int,
    coeff: complex,
    mask: int,
) -> Tuple[complex, np.ndarray, np.ndarray]:
    """
    Maps Majorana monomial `coeff * prod_{j in mask} gamma_j` (ascending `j`) back to
    `(phase * weight, x_row, z_row)` on `num_qubits` qubits.
    """
    p = int(num_qubits)
    x = np.zeros(p, dtype=np.uint8)
    z = np.zeros(p, dtype=np.uint8)
    phase: complex = complex(coeff)
    tmp = int(mask)
    while tmp:
        lsb = tmp & -tmp
        j = lsb.bit_length() - 1
        tmp ^= lsb
        q = j >> 1
        is_y = j & 1
        # Multiply current `(x, z)` on the right by `gamma_j = Z_0 .. Z_{q-1} (X_q or Y_q)`:
        # Sites r < q: multiplying (x[r], z[r]) on right by Z_r (code 2):
        #   I*Z = Z (g=0), X*Z = -i Y (g=3), Z*Z = I (g=0), Y*Z = +i X (g=1)
        if q > 0:
            xr_pre = x[:q]
            zr_pre = z[:q]
            # Only xr_pre == 1 contributes phase: zr_pre == 0 (X) -> g=3 (-i), zr_pre == 1 (Y) -> g=1 (+i)
            n_x = int(np.sum((xr_pre == 1) & (zr_pre == 0)))
            n_y = int(np.sum((xr_pre == 1) & (zr_pre == 1)))
            g_tot = (3 * n_x + n_y) & 3
            z[:q] ^= 1
        else:
            g_tot = 0
        # Site q: multiply (x[q], z[q]) on right by X_q (code 1) or Y_q (code 3)
        code_a = int(x[q]) | (int(z[q]) << 1)
        code_b = 3 if is_y else 1
        g_tot = (g_tot + int(_PAULI_MUL_G[code_a, code_b])) & 3
        phase *= (1.0, 1.0j, -1.0, -1.0j)[g_tot]
        x[q] ^= 1
        if is_y:
            z[q] ^= 1
    return phase, x, z


def _deduplicate_pauli_sum_table(
    table: PauliSumTable,
    *,
    tol: float = 1.0e-14,
) -> PauliSumTable:
    """Combines duplicate Pauli rows `(x_row, z_row)` in `table` and drops weights `<= tol`."""
    p = table.num_qubits
    if table.num_terms == 0:
        return PauliSumTable.from_terms(p, [])
    acc: Dict[Tuple[bytes, bytes], float] = {}
    sw = table.signed_weights()
    for idx in range(table.num_terms):
        w = float(sw[idx])
        if abs(w) <= tol:
            continue
        key = (table.x_bits[idx].tobytes(), table.z_bits[idx].tobytes())
        acc[key] = acc.get(key, 0.0) + w

    kept = [(k, v) for k, v in acc.items() if abs(v) > tol]
    if not kept:
        return PauliSumTable.from_terms(p, [])
    m = len(kept)
    x_out = np.empty((m, p), dtype=np.uint8)
    z_out = np.empty((m, p), dtype=np.uint8)
    s_out = np.zeros(m, dtype=np.uint8)
    w_out = np.empty(m, dtype=np.float64)
    for idx, ((xb, zb), val) in enumerate(kept):
        x_out[idx] = np.frombuffer(xb, dtype=np.uint8)
        z_out[idx] = np.frombuffer(zb, dtype=np.uint8)
        if val < 0.0:
            s_out[idx] = 1
            w_out[idx] = -val
        else:
            w_out[idx] = val
    return PauliSumTable(p, x_out, z_out, s_out, w_out)


def _dense_matrix_from_pauli_table(
    table: PauliSumTable, const_shift: float = 0.0
) -> np.ndarray:
    """Builds exact `2^P x 2^P` Hermitian matrix of `const_shift * I + table` (`P <= 10`)."""
    p = table.num_qubits
    if p > 10:
        raise ValueError(f"Dense matrix materialization limited to P <= 10 (got P = {p}).")
    dim = 1 << p
    eye = np.eye(dim, dtype=np.complex128)
    if table.num_terms == 0:
        return float(const_shift) * eye
    cols = [table.apply_to_statevector(eye[:, c]) for c in range(dim)]
    mat = np.column_stack(cols) + float(const_shift) * eye
    return 0.5 * (mat + mat.conj().T)


# ============================================================================
# 2. `SpectrumInvarianceCertificate` & `UnitaryFrame` Abstract Base Class
# ============================================================================


@dataclass(frozen=True)
class SpectrumInvarianceCertificate:
    """
    Quantitative verification certificate proving that a `UnitaryFrame` preserves the exact
    many-body spectrum, unitary operator algebra, round-trip invertibility, and observable traces.
    """

    frame_name: str
    frame_kind: str
    stage_kind: StageKind
    num_qubits: int
    passed: bool
    max_eigenvalue_diff: float
    unitary_conjugation_frobenius_err: float | None
    inverse_roundtrip_frobenius_err: float
    max_observable_trace_diff: float
    initial_pauli_terms: int
    effective_pauli_terms: int
    pauli_term_ratio: float
    tolerance: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_name": self.frame_name,
            "frame_kind": self.frame_kind,
            "stage_kind": self.stage_kind.value,
            "is_exact_unitary": self.stage_kind == StageKind.EXACT_UNITARY,
            "num_qubits": int(self.num_qubits),
            "passed": bool(self.passed),
            "max_eigenvalue_diff": float(self.max_eigenvalue_diff),
            "unitary_conjugation_frobenius_err": (
                None
                if self.unitary_conjugation_frobenius_err is None
                else float(self.unitary_conjugation_frobenius_err)
            ),
            "inverse_roundtrip_frobenius_err": float(self.inverse_roundtrip_frobenius_err),
            "max_observable_trace_diff": float(self.max_observable_trace_diff),
            "initial_pauli_terms": int(self.initial_pauli_terms),
            "effective_pauli_terms": int(self.effective_pauli_terms),
            "pauli_term_ratio": float(self.pauli_term_ratio),
            "tolerance": float(self.tolerance),
        }


class UnitaryFrame(ABC):
    """
    Abstract base class for an exact, invertible unitary representation change `U` on `P` qubits:
        `|Psi_phys> = U |Phi_eff>`,   `H_eff = U^dag H_phys U`,   `O_eff = U^dag O_phys U`.

    Always tagged with `stage_kind = StageKind.EXACT_UNITARY` to distinguish exact basis rotations
    from low-energy subspace projections (`StageKind.SUBSPACE_PROJECTION`).
    """

    stage_kind: StageKind = StageKind.EXACT_UNITARY

    @property
    @abstractmethod
    def num_qubits(self) -> int:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def frame_kind(self) -> str:
        ...

    @property
    def preserves_fermion_parity(self) -> bool:
        return True

    @property
    def preserves_particle_number(self) -> bool:
        return False

    @abstractmethod
    def transform_pauli_table(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        """Computes `(c_eff, T_eff)` such that `c_eff * I + T_eff == U^dag (const_shift * I + table) U`."""
        ...

    def pullback_observable_table(
        self,
        obs_table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        """Transforms a physical observable `O_phys` into the frame representation `O_eff = U^dag O_phys U`."""
        return self.transform_pauli_table(obs_table, const_shift=const_shift, tol=tol)

    @abstractmethod
    def inverse(self) -> "UnitaryFrame":
        """Returns the exact inverse unitary frame `U^{-1} = U^dag`."""
        ...

    @abstractmethod
    def dense_unitary(self) -> np.ndarray:
        """Constructs the exact `2^P x 2^P` unitary matrix `U` (`num_qubits <= 10`)."""
        ...

    def can_apply_statevector(self) -> bool:
        """Returns `True` if `apply_statevector` supports fast exact `2^P` statevector transformation."""
        return self.num_qubits <= 10

    def apply_statevector(self, psi: np.ndarray) -> np.ndarray:
        """Maps an effective statevector `|Phi_eff>` to the physical statevector `|Psi_phys> = U |Phi_eff>`."""
        return self.dense_unitary() @ np.asarray(psi, dtype=np.complex128)

    def compose(self, inner: "UnitaryFrame") -> "UnitaryFrame":
        """
        Composes `self` (`U_1`, outer) with `inner` (`U_2`, inner) to represent `U = U_1 U_2`:
            `|Psi_phys> = U_1 (U_2 |Phi>)`,   `H_eff = U_2^dag (U_1^dag H_phys U_1) U_2`.
        """
        if self.num_qubits != inner.num_qubits:
            raise ValueError(
                f"Cannot compose frames with mismatched num_qubits ({self.num_qubits} vs {inner.num_qubits})."
            )
        if isinstance(self, IdentityFrame):
            return inner
        if isinstance(inner, IdentityFrame):
            return self
        if isinstance(self, CliffordFrame) and isinstance(inner, CliffordFrame):
            return CliffordFrame(
                self.num_qubits,
                self.gates + inner.gates,
                name=f"{self.name}_then_{inner.name}",
            )
        if isinstance(self, GaussianOrbitalFrame) and isinstance(inner, GaussianOrbitalFrame):
            u_comb = (
                (self.orbital_unitary @ inner.orbital_unitary)
                if (self.orbital_unitary is not None and inner.orbital_unitary is not None)
                else None
            )
            return GaussianOrbitalFrame(
                self.num_qubits,
                self.majorana_ortho @ inner.majorana_ortho,
                orbital_unitary=u_comb,
                name=f"{self.name}_then_{inner.name}",
            )
        left_parts = self.frames if isinstance(self, CompositeFrame) else (self,)
        right_parts = inner.frames if isinstance(inner, CompositeFrame) else (inner,)
        return CompositeFrame(left_parts + right_parts)

    def __matmul__(self, inner: "UnitaryFrame") -> "UnitaryFrame":
        return self.compose(inner)

    def verify_spectrum_invariance(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        extra_observables: Sequence[PauliSumTable] = (),
        tol: float = 1.0e-10,
    ) -> SpectrumInvarianceCertificate:
        """
        Certifies exact full-spectrum invariance, matrix-level unitary conjugation (`P <= 8`),
        inverse round-trip recovery, and canonical thermal observable pullback (`P <= 10`).
        """
        p = self.num_qubits
        if table.num_qubits != p:
            raise ValueError(f"Table num_qubits ({table.num_qubits}) != frame num_qubits ({p}).")
        if p > 10:
            raise ValueError(f"Exact dense spectrum certification requires num_qubits <= 10 (got P = {p}).")

        c_eff, h_eff = self.transform_pauli_table(table, const_shift=const_shift)
        c_rt, h_rt = self.inverse().transform_pauli_table(h_eff, const_shift=c_eff)

        h0_mat = _dense_matrix_from_pauli_table(table, const_shift)
        heff_mat = _dense_matrix_from_pauli_table(h_eff, c_eff)
        hrt_mat = _dense_matrix_from_pauli_table(h_rt, c_rt)

        ew0, v0 = np.linalg.eigh(h0_mat)
        ew_eff, v_eff = np.linalg.eigh(heff_mat)
        max_ew_diff = float(np.max(np.abs(ew0 - ew_eff)))
        rt_err = float(np.linalg.norm(hrt_mat - h0_mat, ord="fro")) / max(1.0, float(np.linalg.norm(h0_mat, ord="fro")))

        u_conj_err: float | None = None
        if p <= 8:
            u_mat = self.dense_unitary()
            u_unitarity = float(np.linalg.norm(u_mat.conj().T @ u_mat - np.eye(1 << p), ord="fro"))
            conj_mat = u_mat.conj().T @ h0_mat @ u_mat
            u_conj_err = max(
                u_unitarity,
                float(np.linalg.norm(conj_mat - heff_mat, ord="fro"))
                / max(1.0, float(np.linalg.norm(h0_mat, ord="fro"))),
            )

        # Degeneracy-invariant thermal expectation check across beta = 0.6 and beta = 2.5
        max_obs_diff = 0.0
        if extra_observables:
            e0_shift = ew0 - float(ew0[0])
            ee_shift = ew_eff - float(ew_eff[0])
            for obs_tab in extra_observables:
                co_eff, obs_eff = self.pullback_observable_table(obs_tab)
                o0_mat = _dense_matrix_from_pauli_table(obs_tab, 0.0)
                oe_mat = _dense_matrix_from_pauli_table(obs_eff, co_eff)
                o0_diag = np.real(np.einsum("in,ij,jn->n", v0.conj(), o0_mat, v0))
                oe_diag = np.real(np.einsum("in,ij,jn->n", v_eff.conj(), oe_mat, v_eff))
                for beta in (0.6, 2.5):
                    w0 = np.exp(-beta * e0_shift)
                    we = np.exp(-beta * ee_shift)
                    exp0 = float(np.dot(w0, o0_diag) / np.sum(w0))
                    expe = float(np.dot(we, oe_diag) / np.sum(we))
                    max_obs_diff = max(max_obs_diff, abs(exp0 - expe))

        m0 = max(1, table.num_terms)
        me = h_eff.num_terms
        ok = (
            max_ew_diff <= float(tol)
            and rt_err <= float(tol)
            and max_obs_diff <= float(tol)
            and (u_conj_err is None or u_conj_err <= float(tol))
        )
        return SpectrumInvarianceCertificate(
            frame_name=self.name,
            frame_kind=self.frame_kind,
            stage_kind=self.stage_kind,
            num_qubits=p,
            passed=ok,
            max_eigenvalue_diff=max_ew_diff,
            unitary_conjugation_frobenius_err=u_conj_err,
            inverse_roundtrip_frobenius_err=rt_err,
            max_observable_trace_diff=max_obs_diff,
            initial_pauli_terms=table.num_terms,
            effective_pauli_terms=me,
            pauli_term_ratio=float(me) / float(m0),
            tolerance=float(tol),
        )


# ============================================================================
# 3. Concrete Frames: `IdentityFrame`, `CliffordFrame`, `GaussianOrbitalFrame`, `CompositeFrame`
# ============================================================================


class IdentityFrame(UnitaryFrame):
    """Identity unitary frame `U = I`."""

    def __init__(self, num_qubits: int, *, name: str = "identity") -> None:
        self._p = int(num_qubits)
        self._name = str(name)

    @property
    def num_qubits(self) -> int:
        return self._p

    @property
    def name(self) -> str:
        return self._name

    @property
    def frame_kind(self) -> str:
        return "identity"

    @property
    def preserves_particle_number(self) -> bool:
        return True

    def transform_pauli_table(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        return float(const_shift), _deduplicate_pauli_sum_table(table, tol=tol)

    def inverse(self) -> "IdentityFrame":
        return IdentityFrame(self._p, name=self._name)

    def dense_unitary(self) -> np.ndarray:
        if self._p > 10:
            raise ValueError("dense_unitary requires num_qubits <= 10.")
        return np.eye(1 << self._p, dtype=np.complex128)

    def can_apply_statevector(self) -> bool:
        return self._p <= 18

    def apply_statevector(self, psi: np.ndarray) -> np.ndarray:
        return np.asarray(psi, dtype=np.complex128).copy()


def _invert_clifford_gate(gate: CliffordGate) -> CliffordGate:
    op, q0, q1 = gate
    op_u = op.upper()
    if op_u == "S":
        return ("SDG", int(q0), int(q1))
    if op_u == "SDG":
        return ("S", int(q0), int(q1))
    if op_u in ("H", "CX", "CZ", "SWAP", "X", "Y", "Z"):
        return (op_u, int(q0), int(q1))
    raise ValueError(f"Unsupported Clifford gate for inversion: {gate!r}")


def _expand_supported_clifford_gates(gates: Sequence[CliffordGate]) -> Tuple[CliffordGate, ...]:
    """Normalizes convenience gates (`CZ`, `SWAP`, `X`, `Y`, `Z`) into `{H, S, SDG, CX}` supported by `PauliSumTable`."""
    out: List[CliffordGate] = []
    for op_raw, q0_raw, q1_raw in gates:
        op = str(op_raw).upper()
        q0, q1 = int(q0_raw), int(q1_raw)
        if op in ("H", "S", "SDG", "CX"):
            out.append((op, q0, q1))
        elif op == "CZ":
            out.extend([("H", q1, -1), ("CX", q0, q1), ("H", q1, -1)])
        elif op == "SWAP":
            out.extend([("CX", q0, q1), ("CX", q1, q0), ("CX", q0, q1)])
        elif op == "Z":
            out.extend([("S", q0, -1), ("S", q0, -1)])
        elif op == "X":
            out.extend([("H", q0, -1), ("S", q0, -1), ("S", q0, -1), ("H", q0, -1)])
        elif op == "Y":
            out.extend([("SDG", q0, -1), ("H", q0, -1), ("S", q0, -1), ("S", q0, -1), ("H", q0, -1), ("S", q0, -1)])
        else:
            raise ValueError(f"Unsupported Clifford gate {op_raw!r}")
    return tuple(out)


class CliffordFrame(UnitaryFrame):
    """
    Exact symplectic Clifford circuit frame `C = g_1 g_2 ... g_L in Cl_P`, mapping every single
    Pauli string to a single Pauli string (`M_eff == M_0`).
    """

    def __init__(
        self,
        num_qubits: int,
        gates: Sequence[CliffordGate] = (),
        *,
        name: str = "clifford",
    ) -> None:
        self._p = int(num_qubits)
        self.gates: Tuple[CliffordGate, ...] = _expand_supported_clifford_gates(gates)
        self._name = str(name)

        # Check algebraically whether C commutes with global parity Z_0 ... Z_{P-1}
        par_tab = PauliSumTable.from_terms(self._p, [(1.0, [(q, "z") for q in range(self._p)])])
        par_tab.conjugate_gates_in_place(self.gates, adjoint=True)
        self._preserves_parity = bool(
            int(par_tab.signs[0]) == 0
            and not np.any(par_tab.x_bits[0])
            and np.all(par_tab.z_bits[0] == 1)
        )

    @property
    def num_qubits(self) -> int:
        return self._p

    @property
    def name(self) -> str:
        return self._name

    @property
    def frame_kind(self) -> str:
        return "clifford"

    @property
    def preserves_fermion_parity(self) -> bool:
        return self._preserves_parity

    @classmethod
    def from_kitaev_flux_disentangler(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        name: str = "clifford_kitaev_flux",
    ) -> "CliffordFrame":
        """Builds the analytical hexagonal-plaquette stabilizer disentangler `C_flux` (`W_p -> +Z_{q_p}`)."""
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        _, _, model_obj = build_pauli_hamiltonian(sp)
        if not hasattr(model_obj, "build_flux_disentangler"):
            raise ValueError(f"Model family {sp.family!r} does not define a Kitaev flux disentangler.")
        gates, _, _ = model_obj.build_flux_disentangler()
        return cls(_qubits_of_hamiltonian(sp), gates, name=name)

    @classmethod
    def from_camps_solver(
        cls,
        solver: CliffordAugmentedMPS,
        *,
        name: str = "clifford_learned_camps",
    ) -> "CliffordFrame":
        """Extracts the adaptive Clifford circuit learned by `CliffordAugmentedMPS` as a `CliffordFrame`."""
        return cls(solver.P, solver.clifford_gates, name=name)

    def transform_pauli_table(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        if table.num_qubits != self._p:
            raise ValueError(f"Table num_qubits ({table.num_qubits}) != CliffordFrame ({self._p}).")
        out = table.copy()
        if self.gates:
            out.conjugate_gates_in_place(self.gates, adjoint=True)
        return float(const_shift), _deduplicate_pauli_sum_table(out, tol=tol)

    def inverse(self) -> "CliffordFrame":
        inv_gates = tuple(_invert_clifford_gate(g) for g in reversed(self.gates))
        return CliffordFrame(self._p, inv_gates, name=f"{self._name}_inv")

    def dense_unitary(self) -> np.ndarray:
        if self._p > 10:
            raise ValueError("dense_unitary requires num_qubits <= 10.")
        dim = 1 << self._p
        eye = np.eye(dim, dtype=np.complex128)
        cols = [
            apply_clifford_gates_statevector(eye[:, c], self._p, self.gates, inverse=False)
            for c in range(dim)
        ]
        return np.column_stack(cols)

    def can_apply_statevector(self) -> bool:
        return self._p <= 18

    def apply_statevector(self, psi: np.ndarray) -> np.ndarray:
        vec = np.asarray(psi, dtype=np.complex128)
        return apply_clifford_gates_statevector(vec, self._p, self.gates, inverse=False)


def _eigh_canonical(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    `np.linalg.eigh` with deterministic eigenvector column sign fixing (first entry with
    `|v_r| >= 0.5 * max(|v|)` set `> 0`) so OpenBLAS and Apple Accelerate yield identical frames.
    """
    ew, vecs = np.linalg.eigh(mat)
    vecs = vecs.copy()
    for c in range(vecs.shape[1]):
        col = vecs[:, c]
        thresh = 0.5 * float(np.max(np.abs(col)))
        piv_rows = np.flatnonzero(np.abs(col) >= max(1.0e-15, thresh))
        r0 = int(piv_rows[0]) if piv_rows.size > 0 else int(np.argmax(np.abs(col)))
        if float(np.real(col[r0])) < 0.0:
            vecs[:, c] = -col
    return ew, vecs


def _orbital_unitary_to_majorana_so2p(u_orb: np.ndarray) -> np.ndarray:
    """
    Embeds `u in U(P)` (`U_G^dag c_p^dag U_G = sum_q u_{pq}^* d_q^dag`, `U_G^dag c_p U_G = sum_q u_{pq} d_q`)
    into `O in SO(2P)` (`U_G^dag gamma_j U_G = sum_l O_{jl} gamma_l`), guaranteeing `det(O) == |det(u)|^2 == +1`.
    """
    u = np.asarray(u_orb, dtype=np.complex128)
    p = u.shape[0]
    if u.shape != (p, p):
        raise ValueError(f"orbital_unitary must be square (P, P), got {u.shape}")
    err = float(np.linalg.norm(u.conj().T @ u - np.eye(p), ord="fro"))
    if (not np.all(np.isfinite(u))) or (not math.isfinite(err)) or err > 1.0e-9:
        raise ValueError(f"orbital_unitary is not unitary: ||u^dag u - I||_F = {err:.2e}")

    re = np.real(u)
    im = np.imag(u)
    o_mat = np.zeros((2 * p, 2 * p), dtype=np.float64)
    o_mat[0::2, 0::2] = re
    o_mat[0::2, 1::2] = -im
    o_mat[1::2, 0::2] = im
    o_mat[1::2, 1::2] = re
    return o_mat


class GaussianOrbitalFrame(UnitaryFrame):
    """
    Exact Fermionic Gaussian unitary frame `U_G(O)` (`O in SO(2P)`), rotating Majorana modes
    `U_G^dag gamma_j U_G = sum_{l=0}^{2P-1} O_{jl} gamma_l` (and for `U(1)` number-conserving
    orbital rotations `u in U(P)`, `U_G^dag c_p^dag U_G = sum_q u_{pq}^* d_q^dag` so that
    `H^(1) = sum_{p,r} h_{pr} c_p^dag c_r` maps to `sum_{q,q'} (u^dag h u)_{qq'} d_q^dag d_{q'}`).
    """

    def __init__(
        self,
        num_qubits: int,
        majorana_ortho: np.ndarray,
        *,
        orbital_unitary: np.ndarray | None = None,
        name: str = "gaussian_orbital",
    ) -> None:
        self._p = int(num_qubits)
        o_mat = np.asarray(majorana_ortho, dtype=np.float64)
        if o_mat.shape != (2 * self._p, 2 * self._p):
            raise ValueError(
                f"majorana_ortho must have shape ({2 * self._p}, {2 * self._p}), got {o_mat.shape}"
            )
        orth_err = float(np.linalg.norm(o_mat.T @ o_mat - np.eye(2 * self._p), ord="fro"))
        if orth_err > 1.0e-8:
            raise ValueError(f"majorana_ortho is not orthogonal: ||O^T O - I||_F = {orth_err:.2e}")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sign_o, logabs_o = np.linalg.slogdet(o_mat)
        det_o = float(sign_o * math.exp(logabs_o)) if abs(logabs_o) < 50.0 else 0.0
        if abs(abs(det_o) - 1.0) > 1.0e-7:
            raise ValueError(f"majorana_ortho determinant invalid: det(O) = {det_o}")
        self.majorana_ortho = o_mat.copy()
        self._det_sign = 1.0 if det_o >= 0.0 else -1.0

        if orbital_unitary is not None:
            u_c = np.asarray(orbital_unitary, dtype=np.complex128)
            if u_c.shape != (self._p, self._p):
                raise ValueError(f"orbital_unitary shape {u_c.shape} != ({self._p}, {self._p})")
            o_from_u = _orbital_unitary_to_majorana_so2p(u_c)
            consist_err = float(np.linalg.norm(o_from_u - self.majorana_ortho, ord="fro"))
            if (not math.isfinite(consist_err)) or consist_err > 1.0e-8:
                raise ValueError(
                    f"orbital_unitary is inconsistent with majorana_ortho: ||O(u) - O||_F = {consist_err:.2e}"
                )
            self.orbital_unitary: np.ndarray | None = u_c.copy()
        else:
            self.orbital_unitary = None
        self._name = str(name)
        self._givens_cache: Tuple[List[Tuple[int, np.ndarray]], np.ndarray] | None = None

        # Precompute sparse row supports of O for fast sequential Clifford expansion
        self._row_supports: List[List[Tuple[int, float]]] = []
        for j in range(2 * self._p):
            nz = np.flatnonzero(np.abs(self.majorana_ortho[j]) > 1.0e-14)
            self._row_supports.append([(int(l), float(self.majorana_ortho[j, l])) for l in nz])

    @property
    def num_qubits(self) -> int:
        return self._p

    @property
    def name(self) -> str:
        return self._name

    @property
    def frame_kind(self) -> str:
        return "fermionic_gaussian"

    @property
    def preserves_fermion_parity(self) -> bool:
        return self._det_sign > 0.0

    @property
    def preserves_particle_number(self) -> bool:
        return self.orbital_unitary is not None

    @classmethod
    def from_orbital_unitary(
        cls,
        u_orb: np.ndarray,
        *,
        name: str = "gaussian_orbital",
    ) -> "GaussianOrbitalFrame":
        """Constructs a `U(1)_N` particle-number-conserving `GaussianOrbitalFrame` from `u in U(P)`."""
        u = np.asarray(u_orb, dtype=np.complex128)
        o_mat = _orbital_unitary_to_majorana_so2p(u)
        return cls(u.shape[0], o_mat, orbital_unitary=u, name=name)

    @classmethod
    def permutation_frame(
        cls,
        num_qubits: int,
        perm: Sequence[int],
        *,
        name: str = "gaussian_permutation",
    ) -> "GaussianOrbitalFrame":
        """
        Reorders fermionic modes so new mode `q` corresponds to old mode `perm[q]`
        (`d_q^dag = c_{perm[q]}^dag`, exact Jordan-Wigner anticommutation signs included!).
        """
        p = int(num_qubits)
        p_list = [int(x) for x in perm]
        if len(p_list) != p or sorted(p_list) != list(range(p)):
            raise ValueError(f"Invalid permutation of {p} modes: {perm!r}")
        u = np.zeros((p, p), dtype=np.complex128)
        for q_new, p_old in enumerate(p_list):
            u[p_old, q_new] = 1.0
        return cls.from_orbital_unitary(u, name=name)

    @classmethod
    def rung_bonding_frame(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        group_by_band: bool = False,
        name: str | None = None,
    ) -> "GaussianOrbitalFrame":
        """
        Constructs a spatially local dimer / rung / unit-cell Gaussian orbital frame eliminating
        intra-rung or intra-cell kinetic hybridization while keeping interactions strictly local:
          - `multilayer_hubbard_2d`: diagonalizes vertical `t_perp` (+ RHF-shifted layer potentials)
            within every `(x, y)` column (`n_layers = 2` bonding/antibonding `(c_0 +- c_1)/sqrt(2)`,
            `n_layers = 3` mirror-adapted `(OP_+, IP, OP_-)` eigenmodes).
          - `hubbard_2d`: diagonalizes vertical `L_y`-leg rung `t_perp` within every `x` rung.
          - `periodic_anderson_1d`: diagonalizes local `2 x 2` `c_i`-`f_i` hybridization with
            Hartree-shifted `eps_f + U * n_{f,s}^{RHF}` in every unit cell.
          - `hubbard_1d` / `tv_chain_1d` / `anderson_impurity_1d`: dimerizes disjoint pairs
            `(0, 1), (2, 3), ...` (for `anderson_impurity_1d`, hybridizes `(impurity 0, bath 1)`!).
        If `group_by_band=True`, permutes bonding modes before antibonding modes so low-energy
        band orbitals are contiguous on the MPS chain.
        """
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        fam = sp.family
        lbl = name or ("gaussian_rung_band_grouped" if group_by_band else "gaussian_rung_bonding")

        if fam == "multilayer_hubbard_2d":
            mm = sp.to_multilayer_hubbard_model()
            lz = mm.n_layers
            # Build RHF-shifted vertical 1-column matrix (lz x lz)
            _, _, d_up_rhf, d_dn_rhf = _solve_fermionic_rhf(sp)
            u_full = np.eye(mm.P, dtype=np.complex128)
            band_slots: List[Tuple[int, int, int]] = []  # (band_idx, col, mode_q)
            for col in range(mm.n_plane_sites):
                for spin_s, d_rhf in ((0, d_up_rhf), (1, d_dn_rhf)):
                    h_rung = np.zeros((lz, lz), dtype=np.float64)
                    d_other = d_dn_rhf if spin_s == 0 else d_up_rhf
                    for ell in range(lz):
                        s_idx = col * lz + ell
                        h_rung[ell, ell] = mm.layer_potentials[ell] + mm.U * float(d_other[s_idx, s_idx])
                        if ell + 1 < lz:
                            s_nxt = col * lz + ell + 1
                            t_eff = mm.t_perp + 0.75 * mm.J_perp * float(d_rhf[s_idx, s_nxt])
                            h_rung[ell, ell + 1] = -t_eff
                            h_rung[ell + 1, ell] = -t_eff
                    _, v_loc = _eigh_canonical(h_rung)
                    modes = [mm.mode_index(col * lz + ell, spin_s) for ell in range(lz)]
                    u_full[np.ix_(modes, modes)] = v_loc
                    for b_i, mq in enumerate(modes):
                        band_slots.append((b_i, 2 * col + spin_s, mq))
            if group_by_band:
                band_slots.sort(key=lambda t: (t[0], t[1]))
                perm = [mq for _, _, mq in band_slots]
                u_full = u_full[:, perm]
            return cls.from_orbital_unitary(u_full, name=lbl)

        if fam == "hubbard_2d":
            fm = sp.to_fermionic_model()
            lx, ly = fm.lx, fm.ly
            u_full = np.eye(fm.P, dtype=np.complex128)
            h_rung = np.zeros((ly, ly), dtype=np.float64)
            for y in range(ly - 1):
                h_rung[y, y + 1] = -fm.t_perp
                h_rung[y + 1, y] = -fm.t_perp
            if fm.periodic_y and ly > 2:
                h_rung[0, ly - 1] -= fm.t_perp
                h_rung[ly - 1, 0] -= fm.t_perp
            _, v_loc = _eigh_canonical(h_rung)
            band_slots_2d: List[Tuple[int, int, int]] = []
            for x in range(lx):
                for spin_s in (0, 1):
                    modes = [2 * (x * ly + y) + spin_s for y in range(ly)]
                    u_full[np.ix_(modes, modes)] = v_loc
                    for b_i, mq in enumerate(modes):
                        band_slots_2d.append((b_i, 2 * x + spin_s, mq))
            if group_by_band:
                band_slots_2d.sort(key=lambda t: (t[0], t[1]))
                u_full = u_full[:, [mq for _, _, mq in band_slots_2d]]
            return cls.from_orbital_unitary(u_full, name=lbl)

        if fam == "periodic_anderson_1d":
            pm = sp.to_periodic_anderson_model()
            _, _, d_up_rhf, d_dn_rhf = _solve_fermionic_rhf(sp)
            u_full = np.eye(pm.P, dtype=np.complex128)
            band_slots_pam: List[Tuple[int, int, int]] = []
            for i in range(pm.n_sites):
                for spin_s, d_other in ((0, d_dn_rhf), (1, d_up_rhf)):
                    sz_sgn = 0.5 if spin_s == 0 else -0.5
                    ec = -pm.hz * sz_sgn
                    ef = pm.eps_f - pm.hz * sz_sgn + pm.U * float(d_other[2 * i + 1, 2 * i + 1])
                    h_cell = np.array([[ec, -pm.V_hyb], [-pm.V_hyb, ef]], dtype=np.float64)
                    _, v_loc = _eigh_canonical(h_cell)
                    modes = [4 * i + spin_s, 4 * i + 2 + spin_s]
                    u_full[np.ix_(modes, modes)] = v_loc
                    for b_i, mq in enumerate(modes):
                        band_slots_pam.append((b_i, 2 * i + spin_s, mq))
            if group_by_band:
                band_slots_pam.sort(key=lambda t: (t[0], t[1]))
                u_full = u_full[:, [mq for _, _, mq in band_slots_pam]]
            return cls.from_orbital_unitary(u_full, name=lbl)

        if fam in ("hubbard_1d", "tv_chain_1d", "anderson_impurity_1d"):
            h1_u, h1_d, d_u, d_d = _solve_fermionic_rhf(sp)
            if fam == "tv_chain_1d":
                fm = sp.to_fermionic_model()
                u_full = np.eye(fm.P, dtype=np.complex128)
                for i in range(0, fm.n_sites - 1, 2):
                    sub = h1_u[i : i + 2, i : i + 2]
                    _, v_loc = _eigh_canonical(sub)
                    u_full[i : i + 2, i : i + 2] = v_loc
                return cls.from_orbital_unitary(u_full, name=lbl)
            n_orb = h1_u.shape[0]
            u_full = np.eye(2 * n_orb, dtype=np.complex128)
            for i in range(0, n_orb - 1, 2):
                for spin_s, h1_s, d_other in ((0, h1_u, d_d), (1, h1_d, d_u)):
                    sub = h1_s[i : i + 2, i : i + 2].copy()
                    if fam == "anderson_impurity_1d" and i == 0:
                        im = sp.to_impurity_model()
                        sub[0, 0] += im.U * float(d_other[0, 0])
                    _, v_loc = _eigh_canonical(sub)
                    modes = [2 * i + spin_s, 2 * (i + 1) + spin_s]
                    u_full[np.ix_(modes, modes)] = v_loc
            return cls.from_orbital_unitary(u_full, name=lbl)

        raise ValueError(f"rung_bonding_frame targets fermionic lattice/impurity models (got {fam!r}).")

    @classmethod
    def kinetic_band_frame(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        name: str = "gaussian_kinetic_band",
    ) -> "GaussianOrbitalFrame":
        """
        Diagonalizes the exact non-interacting (`U = V = 0`) 1-body Hamiltonian `h^(1)` of `spec`,
        ordering orbitals by ascending 1-body energy (`(orb 0 up, orb 0 dn, orb 1 up, ...)` for
        spinful models so singlet pairs occupy adjacent MPS qubits `2k, 2k + 1`).
        """
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        u_orb = _build_global_orbital_unitary(sp, use_rhf=False)
        return cls.from_orbital_unitary(u_orb, name=name)

    @classmethod
    def hartree_fock_natural_orbital_frame(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        max_iter: int = 80,
        mixing: float = 0.45,
        name: str = "gaussian_rhf_natural_orbitals",
    ) -> "GaussianOrbitalFrame":
        """
        Solves self-consistent Restricted / Spin-Resolved Mean-Field Hartree-Fock on `spec` and
        constructs the exact `U(P)` Gaussian frame of ascending-energy mean-field eigen-orbitals.
        """
        sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
        u_orb = _build_global_orbital_unitary(sp, use_rhf=True, max_iter=max_iter, mixing=mixing)
        return cls.from_orbital_unitary(u_orb, name=name)

    def transform_pauli_table(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        if table.num_qubits != self._p:
            raise ValueError(f"Table num_qubits ({table.num_qubits}) != GaussianOrbitalFrame ({self._p}).")
        p = self._p
        full_mask = (1 << (2 * p)) - 1
        c_out = float(const_shift)
        maj_acc: Dict[int, complex] = {}

        sw = table.signed_weights()
        for idx in range(table.num_terms):
            w = float(sw[idx])
            if abs(w) <= tol:
                continue
            c_m, mask = _pauli_row_to_majorana(p, table.x_bits[idx], table.z_bits[idx], 0)
            amp0 = w * c_m
            if mask == 0:
                c_out += float(np.real(amp0))
                continue
            if mask == full_mask:
                # Exterior top power Lambda^{2P}(O) = det(O) in {+1, -1}: O(1) exact shortcut!
                maj_acc[full_mask] = maj_acc.get(full_mask, 0.0j) + amp0 * self._det_sign
                continue

            # Sequential sparse Clifford product (O gamma_{j_1}) * (O gamma_{j_2}) * ... * (O gamma_{j_d})
            cur_poly: Dict[int, complex] = {0: amp0}
            tmp_m = mask
            while tmp_m:
                lsb = tmp_m & -tmp_m
                j = lsb.bit_length() - 1
                tmp_m ^= lsb
                row_supp = self._row_supports[j]
                nxt_poly: Dict[int, complex] = {}
                for m_prev, c_prev in cur_poly.items():
                    if abs(c_prev) <= 1.0e-16:
                        continue
                    for l_col, o_jl in row_supp:
                        bit_l = 1 << l_col
                        # Inversions between m_prev and single bit l_col: count bits in m_prev > l_col!
                        inv = (m_prev >> (l_col + 1)).bit_count()
                        c_step = c_prev * o_jl * (-1.0 if (inv & 1) else 1.0)
                        m_nxt = m_prev ^ bit_l
                        v_acc = nxt_poly.get(m_nxt, 0.0j) + c_step
                        if abs(v_acc) <= 1.0e-16:
                            nxt_poly.pop(m_nxt, None)
                        else:
                            nxt_poly[m_nxt] = v_acc
                cur_poly = nxt_poly
                if not cur_poly:
                    break

            for m_f, c_f in cur_poly.items():
                if m_f == 0:
                    c_out += float(np.real(c_f))
                else:
                    v_tot = maj_acc.get(m_f, 0.0j) + c_f
                    if abs(v_tot) <= 1.0e-16:
                        maj_acc.pop(m_f, None)
                    else:
                        maj_acc[m_f] = v_tot

        if not maj_acc:
            return c_out, PauliSumTable.from_terms(p, [])

        kept_items = [(m_f, c_f) for m_f, c_f in maj_acc.items() if abs(c_f) > tol]
        if not kept_items:
            return c_out, PauliSumTable.from_terms(p, [])

        m_cnt = len(kept_items)
        x_out = np.empty((m_cnt, p), dtype=np.uint8)
        z_out = np.empty((m_cnt, p), dtype=np.uint8)
        s_out = np.zeros(m_cnt, dtype=np.uint8)
        w_out = np.empty(m_cnt, dtype=np.float64)
        valid_rows = 0
        for m_f, c_f in kept_items:
            ph, xr, zr = _majorana_to_pauli_row(p, c_f, m_f)
            val = float(np.real(ph))
            if abs(val) <= tol:
                continue
            x_out[valid_rows] = xr
            z_out[valid_rows] = zr
            if val < 0.0:
                s_out[valid_rows] = 1
                w_out[valid_rows] = -val
            else:
                s_out[valid_rows] = 0
                w_out[valid_rows] = val
            valid_rows += 1

        if valid_rows == 0:
            return c_out, PauliSumTable.from_terms(p, [])
        raw_tab = PauliSumTable(
            p,
            x_out[:valid_rows],
            z_out[:valid_rows],
            s_out[:valid_rows],
            w_out[:valid_rows],
        )
        return c_out, _deduplicate_pauli_sum_table(raw_tab, tol=tol)

    def inverse(self) -> "GaussianOrbitalFrame":
        u_inv = self.orbital_unitary.conj().T if self.orbital_unitary is not None else None
        return GaussianOrbitalFrame(
            self._p,
            self.majorana_ortho.T,
            orbital_unitary=u_inv,
            name=f"{self._name}_inv",
        )

    def dense_unitary(self) -> np.ndarray:
        """
        Constructs the exact `2^P x 2^P` Fock-space unitary `U_G`:
          - When `orbital_unitary u in U(P)` is present: builds `bigoplus_{k=0}^P Lambda^k(u)` directly
            in Kronecker qubit basis (`|0> <-> n_q = 0`, `|1> <-> n_q = 1`, bit `1 << (P - 1 - q)`),
            satisfying `U_G^dag H_0 U_G == H_eff` to machine precision (`~1e-15`)!
          - For general BdG `O in SO(2P)`: exponentiates `(1/4) sum_{j<k} log(O)_{jk} gamma_j gamma_k`.
        """
        p = self._p
        if p > 10:
            raise ValueError("dense_unitary requires num_qubits <= 10.")
        dim = 1 << p
        if self.orbital_unitary is not None:
            u = self.orbital_unitary
            u_many = np.zeros((dim, dim), dtype=np.complex128)
            bit_weights = [1 << (p - 1 - q) for q in range(p)]
            for k in range(p + 1):
                if k == 0:
                    u_many[0, 0] = 1.0 + 0.0j
                    continue
                if k == 1:
                    for q_col in range(p):
                        c_idx = bit_weights[q_col]
                        for p_row in range(p):
                            u_many[bit_weights[p_row], c_idx] = u[p_row, q_col]
                    continue
                combs = list(combinations(range(p), k))
                b_indices = [sum(bit_weights[q] for q in tup) for tup in combs]
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    for col_i, q_tup in enumerate(combs):
                        u_cols = u[:, q_tup]
                        c_bidx = b_indices[col_i]
                        for row_i, p_tup in enumerate(combs):
                            u_many[b_indices[row_i], c_bidx] = np.linalg.det(u_cols[p_tup, :])
            return u_many

        # General SO(2P) via real skew-symmetric generator log(O) using eigendecomposition of O
        # Eigenvalue -1 (even-dimensional eigenspace since det O = 1): rotate its real basis pairwise by pi. `np.angle` gives +pi for
        # both partners there, and the real part of the logarithm would drop them.
        _, sv_m, vh_m = np.linalg.svd(self.majorana_ortho + np.eye(2 * p))
        q_neg = vh_m[sv_m < 1.0e-9].T
        o_reg = self.majorana_ortho @ (np.eye(2 * p) - 2.0 * q_neg @ q_neg.T)
        k_pi = np.zeros((2 * p, 2 * p), dtype=np.float64)
        for c in range(0, q_neg.shape[1] - 1, 2):
            k_pi += math.pi * (np.outer(q_neg[:, c + 1], q_neg[:, c]) - np.outer(q_neg[:, c], q_neg[:, c + 1]))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            ew, vecs = np.linalg.eig(o_reg.astype(np.complex128))
            angles = np.angle(ew)
            k_gen = np.real(vecs @ np.diag(1j * angles) @ np.linalg.inv(vecs))
        k_gen = 0.5 * (k_gen - k_gen.T) + k_pi
        # U_G^dag gamma_a U_G = (e^K gamma)_a with U_G = exp(+(1/4) sum_{a,b} K_{ab} gamma_a gamma_b)
        # Check: [(1/4) sum K_{cd} gamma_c gamma_d, gamma_a] = -sum_c K_{ac} gamma_c => e^{-ad} gamma_a = (e^K gamma)_a!
        gen_mat = np.zeros((dim, dim), dtype=np.complex128)
        for a in range(2 * p):
            for b in range(a + 1, 2 * p):
                if abs(k_gen[a, b]) <= 1.0e-14:
                    continue
                ph, xr, zr = _majorana_to_pauli_row(p, 0.5 * k_gen[a, b], (1 << a) | (1 << b))
                ops = [
                    (q, "y" if (xr[q] and zr[q]) else ("x" if xr[q] else "z"))
                    for q in range(p)
                    if (xr[q] or zr[q])
                ]
                # Note K_{ab} gamma_a gamma_b is anti-Hermitian: ph is purely imaginary (i * real)!
                im_w = float(np.imag(ph))
                t_ab = PauliSumTable.from_terms(p, [(im_w, ops)])
                gen_mat += 1j * _dense_matrix_from_pauli_table(t_ab, 0.0)
        # Since gen_mat is anti-Hermitian (i * Hermitian), diagonalize -i * gen_mat via eigh!
        h_herm = -1j * gen_mat
        h_herm = 0.5 * (h_herm + h_herm.conj().T)
        w_h, v_h = np.linalg.eigh(h_herm)
        return v_h @ np.diag(np.exp(1j * w_h)) @ v_h.conj().T

    def can_apply_statevector(self) -> bool:
        return (self._p <= 18 and self.orbital_unitary is not None) or (self._p <= 10)

    def _adjacent_givens_factorization(self) -> Tuple[List[Tuple[int, np.ndarray]], np.ndarray]:
        """
        Factors `u in U(P)` as `u = G_1 G_2 ... G_M diag(d_0, ..., d_{P-1})` where each `G_m` is an
        adjacent 2-mode `SU(2)` Givens rotation on `(q, q + 1)` (zero Jordan-Wigner string!).
        """
        if self._givens_cache is not None:
            return self._givens_cache
        assert self.orbital_unitary is not None
        p = self._p
        w = self.orbital_unitary.astype(np.complex128).copy()
        gates_4x4: List[Tuple[int, np.ndarray]] = []
        for col in range(p - 1):
            for row in range(p - 1, col, -1):
                b = w[row, col]
                if abs(b) <= 1.0e-15:
                    continue
                a = w[row - 1, col]
                r = math.hypot(abs(a), abs(b))
                g2 = np.array(
                    [[a / r, -np.conj(b) / r], [b / r, np.conj(a) / r]],
                    dtype=np.complex128,
                )
                w[[row - 1, row], :] = g2.conj().T @ w[[row - 1, row], :]
                # 4x4 Fock action on big-endian adjacent qubits (row-1, row):
                # |00> -> |00>, |01> (mode row) -> g2[0,1]|10> + g2[1,1]|01>,
                # |10> (mode row-1) -> g2[0,0]|10> + g2[1,0]|01>, |11> -> det(g2)|11> = |11>
                m4 = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, g2[1, 1], g2[1, 0], 0.0],
                        [0.0, g2[0, 1], g2[0, 0], 0.0],
                        [0.0, 0.0, 0.0, g2[0, 0] * g2[1, 1] - g2[0, 1] * g2[1, 0]],
                    ],
                    dtype=np.complex128,
                )
                gates_4x4.append((row - 1, m4))
        diag_d = np.diag(w).copy()
        self._givens_cache = (gates_4x4, diag_d)
        return self._givens_cache

    def apply_statevector(self, psi: np.ndarray) -> np.ndarray:
        vec = np.asarray(psi, dtype=np.complex128)
        p = self._p
        if self.orbital_unitary is None:
            if p > 10:
                raise ValueError("BdG SO(2P) apply_statevector requires num_qubits <= 10.")
            return self.dense_unitary() @ vec
        if p > 18:
            raise ValueError("apply_statevector requires num_qubits <= 18.")
        gates_4x4, diag_d = self._adjacent_givens_factorization()
        cur = vec.copy()
        for q in range(p):
            dq = diag_d[q]
            if abs(dq - 1.0) > 1.0e-15:
                v3 = cur.reshape(1 << q, 2, 1 << (p - 1 - q))
                v3[:, 1, :] *= dq
        for q, m4 in reversed(gates_4x4):
            left = 1 << q
            right = 1 << (p - 2 - q)
            v3 = cur.reshape(left, 4, right)
            cur = np.einsum("ab,lbr->lar", m4, v3).reshape(1 << p)
        return cur


class CompositeFrame(UnitaryFrame):
    """
    Exact heterogeneous composition `U = U_1 U_2 ... U_k` of multiple `UnitaryFrame`s
    (e.g. `GaussianOrbitalFrame @ CliffordFrame`).
    """

    def __init__(
        self,
        frames: Sequence[UnitaryFrame],
        *,
        name: str | None = None,
    ) -> None:
        if not frames:
            raise ValueError("CompositeFrame requires at least one UnitaryFrame.")
        p = frames[0].num_qubits
        flat: List[UnitaryFrame] = []
        for f in frames:
            if f.num_qubits != p:
                raise ValueError("All frames in CompositeFrame must share num_qubits.")
            if isinstance(f, IdentityFrame):
                continue
            if isinstance(f, CompositeFrame):
                flat.extend(f.frames)
            else:
                flat.append(f)
        self._p = p
        self.frames: Tuple[UnitaryFrame, ...] = tuple(flat) if flat else (IdentityFrame(p),)
        self._name = name or "_then_".join(f.name for f in self.frames)

    @property
    def num_qubits(self) -> int:
        return self._p

    @property
    def name(self) -> str:
        return self._name

    @property
    def frame_kind(self) -> str:
        if len(self.frames) == 1:
            return self.frames[0].frame_kind
        return "+".join(f.frame_kind for f in self.frames)

    @property
    def preserves_fermion_parity(self) -> bool:
        return all(f.preserves_fermion_parity for f in self.frames)

    @property
    def preserves_particle_number(self) -> bool:
        return all(f.preserves_particle_number for f in self.frames)

    def transform_pauli_table(
        self,
        table: PauliSumTable,
        const_shift: float = 0.0,
        *,
        tol: float = 1.0e-13,
    ) -> Tuple[float, PauliSumTable]:
        c_cur = float(const_shift)
        t_cur = table
        for f in self.frames:
            c_cur, t_cur = f.transform_pauli_table(t_cur, const_shift=c_cur, tol=tol)
        return c_cur, t_cur

    def inverse(self) -> UnitaryFrame:
        inv_parts = tuple(f.inverse() for f in reversed(self.frames))
        if len(inv_parts) == 1:
            return inv_parts[0]
        return CompositeFrame(inv_parts, name=f"{self._name}_inv")

    def dense_unitary(self) -> np.ndarray:
        if self._p > 10:
            raise ValueError("dense_unitary requires num_qubits <= 10.")
        u_tot = np.eye(1 << self._p, dtype=np.complex128)
        for f in self.frames:
            u_tot = u_tot @ f.dense_unitary()
        return u_tot

    def can_apply_statevector(self) -> bool:
        return all(f.can_apply_statevector() for f in self.frames)

    def apply_statevector(self, psi: np.ndarray) -> np.ndarray:
        cur = np.asarray(psi, dtype=np.complex128)
        for f in reversed(self.frames):
            cur = f.apply_statevector(cur)
        return cur


# ============================================================================
# 4. Restricted Hartree-Fock & 1-Body Orbital Solvers for Correlated Fermions
# ============================================================================


def _solve_fermionic_rhf(
    spec: SpinModelSpec,
    *,
    max_iter: int = 80,
    mixing: float = 0.45,
    use_interactions: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds exact 1-body matrices `(h1_up, h1_dn)` and self-consistent mean-field Fock matrices
    + 1-RDMs `(F_up, F_dn, D_up, D_dn)` across `hubbard_1d`, `hubbard_2d`, `tv_chain_1d`,
    `multilayer_hubbard_2d`, `anderson_impurity_1d`, and `periodic_anderson_1d`.
    """
    fam = spec.family

    if fam == "tv_chain_1d":
        fm = spec.to_fermionic_model()
        L = fm.n_sites
        h1 = np.zeros((L, L), dtype=np.float64)
        for i, j in fm.leg_bonds():
            h1[i, j] -= fm.t
            h1[j, i] -= fm.t
        for i, j in fm.nnn_bonds():
            h1[i, j] -= fm.t_prime
            h1[j, i] -= fm.t_prime
        if fm.impurity_site is not None and abs(fm.V_imp) > 1e-15:
            h1[int(fm.impurity_site), int(fm.impurity_site)] += fm.V_imp
        v_mat = np.zeros((L, L), dtype=np.float64)
        if use_interactions:
            for i, j in fm.nn_bonds():
                v_mat[i, j] += fm.V
                v_mat[j, i] += fm.V
            for i, j in fm.nnn_bonds():
                v_mat[i, j] += fm.V_prime
                v_mat[j, i] += fm.V_prime

        _, c0 = np.linalg.eigh(h1)
        d_mat = c0[:, : fm.n_elec] @ c0[:, : fm.n_elec].T
        f_mat = h1.copy()
        if use_interactions and float(np.linalg.norm(v_mat)) > 1e-15:
            for _ in range(max_iter):
                # H_int = sum_{<ij>} V (n_i - 1/2)(n_j - 1/2)
                diag_h = v_mat @ (np.diag(d_mat) - 0.5)
                f_mat = h1 + np.diag(diag_h) - v_mat * d_mat
                _, ck = np.linalg.eigh(0.5 * (f_mat + f_mat.T))
                d_new = ck[:, : fm.n_elec] @ ck[:, : fm.n_elec].T
                if float(np.linalg.norm(d_new - d_mat)) < 1.0e-11:
                    d_mat = d_new
                    break
                d_mat = (1.0 - mixing) * d_mat + mixing * d_new
        return f_mat, f_mat, d_mat, d_mat

    if fam in ("hubbard_1d", "hubbard_2d"):
        fm = spec.to_fermionic_model()
        L = fm.n_sites
        h_kin = np.zeros((L, L), dtype=np.float64)
        for i, j in fm.leg_bonds():
            h_kin[i, j] -= fm.t
            h_kin[j, i] -= fm.t
        for i, j in fm.rung_bonds():
            h_kin[i, j] -= fm.t_perp
            h_kin[j, i] -= fm.t_perp
        if abs(fm.t_prime) > 1e-15:
            for i, j in fm.nnn_bonds():
                h_kin[i, j] -= fm.t_prime
                h_kin[j, i] -= fm.t_prime
        if fm.impurity_site is not None and abs(fm.V_imp) > 1e-15:
            h_kin[int(fm.impurity_site), int(fm.impurity_site)] += fm.V_imp
        h1_u = h_kin - 0.5 * fm.hz * np.eye(L)
        h1_d = h_kin + 0.5 * fm.hz * np.eye(L)
        u_vec = np.full(L, fm.U if use_interactions else 0.0, dtype=np.float64)
        v_mat = np.zeros((L, L), dtype=np.float64)
        if use_interactions and abs(fm.V) > 1e-15:
            for i, j in fm.nn_bonds():
                v_mat[i, j] += fm.V
                v_mat[j, i] += fm.V
        j_mat = np.zeros((L, L), dtype=np.float64)
        n_u, n_d = fm.n_up, fm.n_down

    elif fam == "multilayer_hubbard_2d":
        mm = spec.to_multilayer_hubbard_model()
        L = mm.n_sites
        h_kin = np.zeros((L, L), dtype=np.float64)
        for s in range(L):
            _, _, ell = mm.site_coords(s)
            h_kin[s, s] = mm.layer_potentials[ell]
        for sa, sb, _, _ in mm.intralayer_nn_bonds():
            h_kin[sa, sb] -= mm.t
            h_kin[sb, sa] -= mm.t
        if abs(mm.t_prime) > 1e-15:
            for sa, sb, _ in mm.intralayer_nnn_bonds():
                h_kin[sa, sb] -= mm.t_prime
                h_kin[sb, sa] -= mm.t_prime
        for sa, sb, _, _, _ in mm.interlayer_vertical_rungs():
            h_kin[sa, sb] -= mm.t_perp
            h_kin[sb, sa] -= mm.t_perp
        hz_layer = np.array([mm.hz + mm.layer_fields[mm.site_coords(s)[2]] for s in range(L)], dtype=np.float64)
        h1_u = h_kin - 0.5 * np.diag(hz_layer)
        h1_d = h_kin + 0.5 * np.diag(hz_layer)
        u_vec = np.full(L, mm.U if use_interactions else 0.0, dtype=np.float64)
        v_mat = np.zeros((L, L), dtype=np.float64)
        j_mat = np.zeros((L, L), dtype=np.float64)
        if use_interactions:
            for sa, sb, _, _, _ in mm.interlayer_vertical_rungs():
                v_mat[sa, sb] += mm.V_perp
                v_mat[sb, sa] += mm.V_perp
                j_mat[sa, sb] += mm.J_perp
                j_mat[sb, sa] += mm.J_perp
            if abs(mm.V_intra) > 1e-15:
                for sa, sb, _, _ in mm.intralayer_nn_bonds():
                    v_mat[sa, sb] += mm.V_intra
                    v_mat[sb, sa] += mm.V_intra
        n_u, n_d = mm.n_up, mm.n_down

    elif fam == "periodic_anderson_1d":
        pm = spec.to_periodic_anderson_model()
        L = pm.n_orbitals
        h1_u = pm.single_particle_matrix(0)
        h1_d = pm.single_particle_matrix(1)
        u_vec = np.zeros(L, dtype=np.float64)
        if use_interactions:
            u_vec[1::2] = pm.U
        v_mat = np.zeros((L, L), dtype=np.float64)
        j_mat = np.zeros((L, L), dtype=np.float64)
        n_u, n_d = pm.n_up, pm.n_down

    elif fam == "anderson_impurity_1d":
        im = spec.to_impurity_model()
        L = im.n_sites
        h1_u = im.single_particle_hamiltonian("up")
        h1_d = im.single_particle_hamiltonian("down")
        u_vec = np.zeros(L, dtype=np.float64)
        if use_interactions:
            u_vec[0] = im.U
            if L > 1:
                u_vec[1:] = im.U_bath
        v_mat = np.zeros((L, L), dtype=np.float64)
        j_mat = np.zeros((L, L), dtype=np.float64)
        n_u, n_d = im.n_up, im.n_down

    else:
        raise ValueError(f"Mean-field fermionic orbital solver unsupported for family {fam!r}.")

    _, cu0 = np.linalg.eigh(h1_u)
    _, cd0 = np.linalg.eigh(h1_d)
    d_u = cu0[:, :n_u] @ cu0[:, :n_u].T
    d_d = cd0[:, :n_d] @ cd0[:, :n_d].T
    f_u, f_d = h1_u.copy(), h1_d.copy()

    if use_interactions and (
        float(np.linalg.norm(u_vec)) > 1e-15
        or float(np.linalg.norm(v_mat)) > 1e-15
        or float(np.linalg.norm(j_mat)) > 1e-15
    ):
        symmetric_spin = (n_u == n_d) and float(np.linalg.norm(h1_u - h1_d)) < 1e-14
        for _ in range(max_iter):
            n_tot_diag = np.diag(d_u) + np.diag(d_d)
            f_u = (
                h1_u
                + np.diag(u_vec * np.diag(d_d) + (v_mat @ n_tot_diag))
                - (v_mat + 0.75 * j_mat) * d_u
            )
            f_d = (
                h1_d
                + np.diag(u_vec * np.diag(d_u) + (v_mat @ n_tot_diag))
                - (v_mat + 0.75 * j_mat) * d_d
            )
            f_u = 0.5 * (f_u + f_u.T)
            f_d = 0.5 * (f_d + f_d.T)
            if symmetric_spin:
                f_avg = 0.5 * (f_u + f_d)
                _, c_avg = np.linalg.eigh(f_avg)
                du_new = c_avg[:, :n_u] @ c_avg[:, :n_u].T
                dd_new = du_new.copy()
                f_u = f_d = f_avg
            else:
                _, cu_k = np.linalg.eigh(f_u)
                _, cd_k = np.linalg.eigh(f_d)
                du_new = cu_k[:, :n_u] @ cu_k[:, :n_u].T
                dd_new = cd_k[:, :n_d] @ cd_k[:, :n_d].T
            diff = max(float(np.linalg.norm(du_new - d_u)), float(np.linalg.norm(dd_new - d_d)))
            d_u = (1.0 - mixing) * d_u + mixing * du_new
            d_d = (1.0 - mixing) * d_d + mixing * dd_new
            if diff < 1.0e-11:
                break

    return f_u, f_d, d_u, d_d


def _build_global_orbital_unitary(
    spec: SpinModelSpec,
    *,
    use_rhf: bool = True,
    max_iter: int = 80,
    mixing: float = 0.45,
) -> np.ndarray:
    """
    Constructs the `P x P` unitary `u_orb` mapping physical spin-orbital qubits to ascending-energy
    1-body (`use_rhf=False`) or self-consistent RHF (`use_rhf=True`) eigen-orbitals.
    Spinful orbitals are paired `(2*k = orb_k_up, 2*k + 1 = orb_k_dn)` so opposite-spin Cooper /
    Fermi-sea pairs sit on adjacent MPS qubits!
    """
    f_u, f_d, _, _ = _solve_fermionic_rhf(
        spec, max_iter=max_iter, mixing=mixing, use_interactions=use_rhf
    )
    fam = spec.family
    if fam == "tv_chain_1d":
        _, c_orb = _eigh_canonical(0.5 * (f_u + f_u.T))
        return c_orb.astype(np.complex128)

    _, cu = _eigh_canonical(0.5 * (f_u + f_u.T))
    _, cd = _eigh_canonical(0.5 * (f_d + f_d.T))
    n_orb = cu.shape[0]
    p = 2 * n_orb
    u_full = np.zeros((p, p), dtype=np.complex128)

    if fam == "multilayer_hubbard_2d":
        mm = spec.to_multilayer_hubbard_model()
        up_rows = [mm.mode_index(s, 0) for s in range(n_orb)]
        dn_rows = [mm.mode_index(s, 1) for s in range(n_orb)]
    else:
        up_rows = [2 * s for s in range(n_orb)]
        dn_rows = [2 * s + 1 for s in range(n_orb)]

    for k in range(n_orb):
        u_full[up_rows, 2 * k] = cu[:, k]
        u_full[dn_rows, 2 * k + 1] = cd[:, k]
    return u_full


def _qubits_of_hamiltonian(sp: SpinModelSpec) -> int:
    """The number of qubits on which a frame acts. A removed spin has none; a removed site of an electron model stays as an empty one."""
    return int(sp.P) - (0 if sp.is_fermionic else len({int(v) for v in sp.vacancy_sites or ()}))


def resolve_named_frame(
    spec: SpinModelSpec | Mapping[str, Any],
    frame_spec: UnitaryFrame | str | None,
) -> UnitaryFrame:
    """
    Resolves a declarative frame preset name or `UnitaryFrame` instance for `spec`. The frame has `spec.P` qubits, for a
    spin model with `vacancy_sites` one for each remaining spin:
      - `None` / `"identity"`: `IdentityFrame`
      - `"clifford_flux"` / `"kitaev_flux"`: `CliffordFrame.from_kitaev_flux_disentangler(spec)`
      - `"gaussian_rung"` / `"rung_bonding"`: `GaussianOrbitalFrame.rung_bonding_frame(spec)`
      - `"gaussian_rung_grouped"`: `GaussianOrbitalFrame.rung_bonding_frame(spec, group_by_band=True)`
      - `"gaussian_band"` / `"kinetic_band"`: `GaussianOrbitalFrame.kinetic_band_frame(spec)`
      - `"gaussian_rhf"` / `"rhf_natural_orbitals"`: `GaussianOrbitalFrame.hartree_fock_natural_orbital_frame(spec)`
    """
    sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
    num_qubits = _qubits_of_hamiltonian(sp)
    if frame_spec is None:
        return IdentityFrame(num_qubits)
    if isinstance(frame_spec, UnitaryFrame):
        if frame_spec.num_qubits != num_qubits:
            raise ValueError(
                f"UnitaryFrame num_qubits ({frame_spec.num_qubits}) != qubits of the Hamiltonian ({num_qubits})."
            )
        return frame_spec
    key = str(frame_spec).strip().lower()
    if key in ("identity", "id", "none"):
        return IdentityFrame(num_qubits)
    if key in ("clifford_flux", "kitaev_flux", "c_flux"):
        return CliffordFrame.from_kitaev_flux_disentangler(sp)
    if key in ("gaussian_rung", "rung_bonding", "rung", "dimer_bonding"):
        return GaussianOrbitalFrame.rung_bonding_frame(sp, group_by_band=False)
    if key in ("gaussian_rung_grouped", "rung_band_grouped"):
        return GaussianOrbitalFrame.rung_bonding_frame(sp, group_by_band=True)
    if key in ("gaussian_band", "kinetic_band", "band"):
        return GaussianOrbitalFrame.kinetic_band_frame(sp)
    if key in ("gaussian_rhf", "rhf", "rhf_natural_orbitals", "hartree_fock"):
        return GaussianOrbitalFrame.hartree_fock_natural_orbital_frame(sp)
    raise ValueError(
        f"Unknown frame specification {frame_spec!r}; supported presets: "
        f"'identity', 'clifford_flux', 'gaussian_rung', 'gaussian_rung_grouped', 'gaussian_band', 'gaussian_rhf'."
    )


# ============================================================================
# 5. Batched Observable Pullback Proxy & `run_framed_experiment` Solver Bridge
# ============================================================================


def _statevector_pauli_table_expectations(psi: np.ndarray, obs_table: PauliSumTable) -> np.ndarray:
    """Evaluates `<psi | w_r P_r | psi>` for every row of `obs_table` on a `2^P` statevector."""
    n_rows = obs_table.num_terms
    if n_rows == 0:
        return np.zeros(0, dtype=np.float64)
    p = obs_table.num_qubits
    dim = 1 << p
    idx_grid = np.arange(dim, dtype=np.uint32)
    prob = np.abs(psi) ** 2
    psi_conj = psi.conj()
    bit_weights = np.array([1 << (p - 1 - q) for q in range(p)], dtype=np.uint32)
    x_masks = obs_table.x_bits.astype(np.uint32) @ bit_weights
    z_masks = obs_table.z_bits.astype(np.uint32) @ bit_weights
    n_ys = np.sum(obs_table.x_bits & obs_table.z_bits, axis=1)
    sw = obs_table.signed_weights()
    out = np.empty(n_rows, dtype=np.float64)
    y_phases = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)

    for r in range(n_rows):
        xm = int(x_masks[r])
        zm = int(z_masks[r])
        if xm == 0 and zm == 0:
            val = float(np.sum(prob))
        elif xm == 0:
            par = np.bitwise_count(idx_grid & np.uint32(zm)) & 1
            val = float(np.sum(prob) - 2.0 * np.sum(prob[par == 1]))
        else:
            lhs = psi_conj[idx_grid ^ np.uint32(xm)]
            if zm == 0:
                ip = np.dot(lhs, psi)
            else:
                par = np.bitwise_count(idx_grid & np.uint32(zm)) & 1
                z_sgn = np.where(par == 1, -1.0, 1.0)
                ip = np.dot(lhs, z_sgn * psi)
            val = float(np.real(y_phases[int(n_ys[r]) & 3] * ip))
        out[r] = float(sw[r]) * val
    return out


def _add_invariant_number_penalty_pauli(
    h_phys_eff: PauliSumTable,
    c_phys_eff: float,
    groups: Sequence[Tuple[Sequence[int], int]],
    lam: float,
) -> Tuple[float, PauliSumTable]:
    """
    Appends `lam * sum_{(G, n_G)} (sum_{q in G} (1 - Z_q)/2 - n_G)^2` directly in the effective
    frame whenever `U_G` preserves total particle number on each spin/orbital sector `G`.
    """
    p = h_phys_eff.num_qubits
    c_tot = float(c_phys_eff)
    pen_x: List[np.ndarray] = []
    pen_z: List[np.ndarray] = []
    pen_s: List[int] = []
    pen_w: List[float] = []

    for qubits, n_target in groups:
        q_list = [int(q) for q in qubits]
        lg = len(q_list)
        delta = 0.5 * lg - float(n_target)
        c_tot += lam * (delta * delta + 0.25 * lg)
        for idx_a, qa in enumerate(q_list):
            if abs(delta) > 1.0e-15:
                v1 = -lam * delta
                zr = np.zeros(p, dtype=np.uint8)
                zr[qa] = 1
                pen_x.append(np.zeros(p, dtype=np.uint8))
                pen_z.append(zr)
                pen_s.append(1 if v1 < 0.0 else 0)
                pen_w.append(abs(v1))
            for qb in q_list[idx_a + 1 :]:
                v2 = 0.5 * lam
                zr2 = np.zeros(p, dtype=np.uint8)
                zr2[qa] = 1
                zr2[qb] = 1
                pen_x.append(np.zeros(p, dtype=np.uint8))
                pen_z.append(zr2)
                pen_s.append(0)
                pen_w.append(v2)

    if not pen_x:
        return c_tot, h_phys_eff
    all_x = np.vstack([h_phys_eff.x_bits, np.asarray(pen_x, dtype=np.uint8)])
    all_z = np.vstack([h_phys_eff.z_bits, np.asarray(pen_z, dtype=np.uint8)])
    all_s = np.concatenate([h_phys_eff.signs, np.asarray(pen_s, dtype=np.uint8)])
    all_w = np.concatenate([h_phys_eff.weights, np.asarray(pen_w, dtype=np.float64)])
    return c_tot, _deduplicate_pauli_sum_table(PauliSumTable(p, all_x, all_z, all_s, all_w))


class _FramedSolverMeasurementProxy:
    """
    Drop-in `CliffordAugmentedMPS`-compatible measurement proxy evaluating physical `PauliSumTable`
    rows `<Psi_phys | w_r P_r | Psi_phys> = <Phi_eff | U^dag (w_r P_r) U | Phi_eff>` in ONE
    deduplicated batched MPS pass (or fast exact Givens-rotated statevector pass for `P <= 16`).
    """

    def __init__(self, solver: CliffordAugmentedMPS, frame: UnitaryFrame) -> None:
        self.solver = solver
        self.frame = frame
        self.P = solver.P
        self._cached_phys_psi: np.ndarray | None = None

    def measure_pauli_table(self, obs_table: PauliSumTable) -> np.ndarray:
        n_rows = obs_table.num_terms
        if n_rows == 0:
            return np.zeros(0, dtype=np.float64)
        if isinstance(self.frame, IdentityFrame):
            return self.solver.measure_pauli_table(obs_table)
        if self.P <= 16 and n_rows > 8 and self.frame.can_apply_statevector():
            if self._cached_phys_psi is None:
                self._cached_phys_psi = self.frame.apply_statevector(self.solver.to_statevector())
            return _statevector_pauli_table_expectations(self._cached_phys_psi, obs_table)

        p = self.P
        unique_map: Dict[Tuple[bytes, bytes], int] = {}
        u_x: List[np.ndarray] = []
        u_z: List[np.ndarray] = []
        row_c0 = np.zeros(n_rows, dtype=np.float64)
        row_links: List[List[Tuple[int, float]]] = []

        for r in range(n_rows):
            sub_in = PauliSumTable(
                p,
                obs_table.x_bits[r : r + 1],
                obs_table.z_bits[r : r + 1],
                obs_table.signs[r : r + 1],
                obs_table.weights[r : r + 1],
            )
            c_r, sub_eff = self.frame.pullback_observable_table(sub_in)
            row_c0[r] = c_r
            sw_e = sub_eff.signed_weights()
            links_r: List[Tuple[int, float]] = []
            for m in range(sub_eff.num_terms):
                wm = float(sw_e[m])
                if abs(wm) <= 1.0e-14:
                    continue
                key = (sub_eff.x_bits[m].tobytes(), sub_eff.z_bits[m].tobytes())
                uid = unique_map.get(key)
                if uid is None:
                    uid = len(u_x)
                    unique_map[key] = uid
                    u_x.append(sub_eff.x_bits[m])
                    u_z.append(sub_eff.z_bits[m])
                links_r.append((uid, wm))
            row_links.append(links_r)

        if not u_x:
            return row_c0

        u_cnt = len(u_x)
        q_tab = PauliSumTable(
            p,
            np.asarray(u_x, dtype=np.uint8),
            np.asarray(u_z, dtype=np.uint8),
            np.zeros(u_cnt, dtype=np.uint8),
            np.ones(u_cnt, dtype=np.float64),
        )
        q_vals = self.solver.measure_pauli_table(q_tab)
        out = row_c0.copy()
        for r, links_r in enumerate(row_links):
            acc = out[r]
            for uid, wm in links_r:
                acc += wm * float(q_vals[uid])
            out[r] = acc
        return out


def _build_framed_fermion_seed_tensors(
    h_phys_eff: PauliSumTable,
    *,
    up_qubits: Sequence[int] | None,
    dn_qubits: Sequence[int] | None,
    n_up: int,
    n_down: int,
    n_elec: int,
    chi_max: int,
    seed: int,
) -> List[np.ndarray]:
    """
    Constructs parity-graded canonical multi-Slater seed MPS tensors adapted to the effective
    diagonal 1-body orbital energies `eps_q` of `h_phys_eff` (`n_q = (1 - Z_q) / 2`, so single-Z
    term `+w Z_q` corresponds to orbital energy `eps_q = -2 w`!).
    Ensures the lowest-energy Fermi-sea / RHF Slater determinant in `GaussianOrbitalFrame` is
    always seed #0 (`chi = 1` exact at `U = 0`!).
    """
    p = h_phys_eff.num_qubits
    # Extract single-Z coefficients to rank effective orbitals from lowest to highest energy
    eps = np.zeros(p, dtype=np.float64)
    sw = h_phys_eff.signed_weights()
    for m in range(h_phys_eff.num_terms):
        if not np.any(h_phys_eff.x_bits[m]) and int(np.sum(h_phys_eff.z_bits[m])) == 1:
            q = int(np.flatnonzero(h_phys_eff.z_bits[m])[0])
            eps[q] -= 2.0 * float(sw[m])

    k_states = min(max(4, int(chi_max)), 8)
    rng = np.random.default_rng(seed + 313)
    basis_states: List[List[int]] = []

    if up_qubits is not None and dn_qubits is not None:
        up_sorted = [up_qubits[i] for i in np.argsort(eps[list(up_qubits)], kind="stable")]
        dn_sorted = [dn_qubits[i] for i in np.argsort(eps[list(dn_qubits)], kind="stable")]

        def _make_bits(u_sel: Sequence[int], d_sel: Sequence[int]) -> List[int]:
            b = [0] * p
            for q in u_sel:
                b[int(q)] = 1
            for q in d_sel:
                b[int(q)] = 1
            return b

        # Seed 0: lowest-energy Fermi sea / RHF determinant!
        basis_states.append(_make_bits(up_sorted[:n_up], dn_sorted[:n_down]))
        # Seed 1 & 2: HOMO -> LUMO pair / single excitations near Fermi level
        if 0 < n_up < len(up_sorted) and 0 < n_down < len(dn_sorted):
            u_exc = up_sorted[: n_up - 1] + [up_sorted[n_up]]
            d_exc = dn_sorted[: n_down - 1] + [dn_sorted[n_down]]
            basis_states.append(_make_bits(u_exc, d_exc))
            basis_states.append(_make_bits(u_exc, dn_sorted[:n_down]))
        if n_up >= 2 and n_up + 1 < len(up_sorted) and n_down >= 2 and n_down + 1 < len(dn_sorted):
            u_exc2 = up_sorted[: n_up - 2] + [up_sorted[n_up], up_sorted[n_up + 1]]
            d_exc2 = dn_sorted[: n_down - 2] + [dn_sorted[n_down], dn_sorted[n_down + 1]]
            basis_states.append(_make_bits(u_exc2, d_exc2))
        while len(basis_states) < k_states:
            u_r = rng.choice(up_qubits, size=n_up, replace=False).tolist() if n_up > 0 else []
            d_r = rng.choice(dn_qubits, size=n_down, replace=False).tolist() if n_down > 0 else []
            basis_states.append(_make_bits(u_r, d_r))
    else:
        all_sorted = [int(i) for i in np.argsort(eps, kind="stable")]

        def _make_sl(sel: Sequence[int]) -> List[int]:
            b = [0] * p
            for q in sel:
                b[int(q)] = 1
            return b

        basis_states.append(_make_sl(all_sorted[:n_elec]))
        if 0 < n_elec < p:
            basis_states.append(_make_sl(all_sorted[: n_elec - 1] + [all_sorted[n_elec]]))
        while len(basis_states) < k_states:
            r_sel = rng.choice(p, size=n_elec, replace=False).tolist() if n_elec > 0 else []
            basis_states.append(_make_sl(r_sel))

    return _build_multilayer_multi_slater_tensors(p, basis_states[:k_states], int(chi_max), seed)


def run_framed_experiment(
    spec: SpinModelSpec | Mapping[str, Any],
    frame: UnitaryFrame | str | None = None,
    *,
    post_solver: str = "mps",
    chi_max: int = 20,
    n_sweeps: int = 8,
    n_trials: int = 2,
    compute_variance: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes 2-site DMRG (`post_solver="mps"`) or symmetry-matched Clifford-Augmented MPS
    (`post_solver="camps"` / `"camps_u1"`, forming the composite frame `frame @ C_learned`)
    inside an exact `UnitaryFrame`, pulling back physical energies, variances, parities, and
    model-specific observables without approximation to the Hamiltonian.
    """
    t0 = time.perf_counter()
    sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
    if sp.family == "custom_fermion_lattice":
        raise ValueError("run_framed_experiment does not fix the particle numbers of custom_fermion_lattice; use run_experiment.")
    if sp.vacancy_sites and (isinstance(frame, GaussianOrbitalFrame) or (isinstance(frame, str) and "gaussian" in frame.lower())):
        raise ValueError("Gaussian orbital frames do not support vacancy_sites: the orbitals would mix in the empty sites.")
    if sp.is_spin1 or sp.is_bosonic:
        raise ValueError(
            f"Qubit/fermion UnitaryFrame solver targets d = 2 models (got {sp.family!r} with d = {sp.local_hilbert_dim})."
        )

    num_qubits = _qubits_of_hamiltonian(sp)
    u_frame = resolve_named_frame(sp, frame)
    ps_low = str(post_solver).strip().lower()
    if ps_low in ("mps", "dmrg", "fermionic_mps"):
        camps_mode = "mps"
    elif ps_low in ("camps", "fermionic_camps", "camps_z2f", "camps_u1", "fermionic_camps_u1"):
        camps_mode = "camps"
    else:
        raise ValueError(f"Unknown post_solver {post_solver!r}; expected 'mps', 'camps', or 'camps_u1'.")

    fam = sp.family
    up_qubits: List[int] | None = None
    dn_qubits: List[int] | None = None
    orig_up_qubits: List[int] | None = None
    orig_dn_qubits: List[int] | None = None
    sector_penalty_lam: float | None = None
    is_fermion_sector = False
    n_up = n_down = n_elec = 0
    bond_cosets = None
    cosets = CL2_ENTANGLING_COSETS
    model_obj: Any = None
    c_pen0 = 0.0
    h_pen0: PauliSumTable | None = None
    flux_table: PauliSumTable | None = None

    if fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
        fm = sp.to_fermionic_model()
        model_obj = fm
        c_phys0, h_phys0 = fm.physical_hamiltonian_pauli_table()
        sector_penalty_lam = max(
            10.0,
            6.0
            * (
                abs(fm.t)
                + abs(fm.t_perp)
                + abs(fm.t_prime)
                + abs(fm.U)
                + abs(fm.V)
                + abs(fm.V_prime)
                + abs(fm.hz)
                + abs(fm.V_imp)
                + 1.0
            ),
        )
        is_fermion_sector = True
        n_elec = fm.n_elec
        if fm.spinful:
            n_up, n_down = fm.n_up, fm.n_down
            up_qubits = [2 * i for i in range(fm.n_sites)]
            dn_qubits = [2 * i + 1 for i in range(fm.n_sites)]
            orig_up_qubits = up_qubits
            orig_dn_qubits = dn_qubits
        cosets = (
            CL2_U1_NUMBER_CONSERVING_COSETS
            if ps_low in ("camps_u1", "fermionic_camps_u1")
            else CL2_PARITY_EVEN_FERMION_COSETS
        )

    elif fam == "multilayer_hubbard_2d":
        mm = sp.to_multilayer_hubbard_model()
        model_obj = mm
        max_abs_lp = max((abs(float(v)) for v in mm.layer_potentials), default=0.0)
        max_abs_lf = max((abs(float(v)) for v in mm.layer_fields), default=0.0)
        scale = max(
            1.0,
            abs(mm.t)
            + abs(mm.t_prime)
            + abs(mm.t_perp)
            + abs(mm.U)
            + abs(mm.J_perp)
            + abs(mm.V_perp)
            + abs(mm.V_intra)
            + abs(mm.hz)
            + max_abs_lp
            + max_abs_lf,
        )
        sector_penalty_lam = max(10.0, 6.0 * scale)
        c_phys0, h_phys0 = mm.physical_hamiltonian_pauli_table()
        is_fermion_sector = True
        n_up, n_down, n_elec = mm.n_up, mm.n_down, mm.n_elec
        cosets = (
            CL2_U1_NUMBER_CONSERVING_COSETS
            if ps_low in ("camps_u1", "fermionic_camps_u1")
            else CL2_PARITY_EVEN_FERMION_COSETS
        )
        orig_up_qubits = [mm.mode_index(s, 0) for s in range(mm.n_sites)]
        orig_dn_qubits = [mm.mode_index(s, 1) for s in range(mm.n_sites)]
        # Note: if u_frame is global RHF/band, up/dn qubits are paired (2*k, 2*k+1); if local rung/identity, mm.mode_index!
        if isinstance(u_frame, GaussianOrbitalFrame) and u_frame.name in (
            "gaussian_kinetic_band",
            "gaussian_rhf_natural_orbitals",
        ):
            up_qubits = [2 * k for k in range(mm.n_sites)]
            dn_qubits = [2 * k + 1 for k in range(mm.n_sites)]
        else:
            up_qubits = orig_up_qubits
            dn_qubits = orig_dn_qubits

    elif fam == "periodic_anderson_1d":
        pm = sp.to_periodic_anderson_model()
        model_obj = pm
        scale = max(
            1.0,
            abs(pm.t) + abs(pm.t_f) + abs(pm.V_hyb) + abs(pm.U) + abs(pm.eps_f) + abs(pm.hz),
        )
        sector_penalty_lam = max(10.0, 6.0 * scale)
        h_phys0, c_phys0 = pm.build_pauli_hamiltonian(penalty_weight=0.0)
        is_fermion_sector = True
        n_up, n_down, n_elec = pm.n_up, pm.n_down, pm.n_elec
        up_qubits = [2 * k for k in range(pm.n_orbitals)]
        dn_qubits = [2 * k + 1 for k in range(pm.n_orbitals)]
        orig_up_qubits = up_qubits
        orig_dn_qubits = dn_qubits
        cosets = (
            CL2_U1_NUMBER_CONSERVING_COSETS
            if ps_low in ("camps_u1", "fermionic_camps_u1")
            else CL2_PARITY_EVEN_FERMION_COSETS
        )

    elif fam == "anderson_impurity_1d":
        im = sp.to_impurity_model()
        model_obj = im
        scale = max(
            1.0,
            abs(im.t)
            + abs(im.V_hyb)
            + abs(im.U)
            + abs(im.eps_f)
            + abs(im.mu_bath)
            + abs(im.U_bath)
            + abs(im.hz_imp)
            + abs(im.hz),
        )
        sector_penalty_lam = max(10.0, 6.0 * scale)
        c_phys0, h_phys0 = im.build_pauli_hamiltonian(penalty_weight=0.0)
        is_fermion_sector = True
        n_up, n_down, n_elec = im.n_up, im.n_down, im.n_up + im.n_down
        up_qubits = [2 * k for k in range(im.n_sites)]
        dn_qubits = [2 * k + 1 for k in range(im.n_sites)]
        orig_up_qubits = up_qubits
        orig_dn_qubits = dn_qubits
        cosets = (
            CL2_U1_NUMBER_CONSERVING_COSETS
            if ps_low in ("camps_u1", "fermionic_camps_u1")
            else CL2_PARITY_EVEN_FERMION_COSETS
        )

    elif fam == "kondo_lattice_1d":
        km = sp.to_kondo_lattice_model()
        model_obj = km
        scale = max(
            1.0,
            abs(km.t) + abs(km.J_K) + abs(km.J_H) + abs(km.U_c) + abs(km.hz),
        )
        h_phys0, c_phys0 = km.build_pauli_hamiltonian(penalty_weight=0.0)
        h_pen0, c_pen0 = km.build_pauli_hamiltonian(penalty_weight=max(10.0, 6.0 * scale))
        bond_cosets = build_kondo_hybrid_bond_cosets(km.n_sites)
        cosets = CL2_PARITY_EVEN_FERMION_COSETS
        n_elec = km.n_elec

    else:
        h_phys0, flux_table, model_obj = build_pauli_hamiltonian(sp)
        if h_phys0.num_qubits > num_qubits:  # some families leave the removed sites in the table
            flux_table, _, _ = _compact_pauli_table_vacancies(flux_table, (), sp.vacancy_sites)
            h_phys0, _, _ = _compact_pauli_table_vacancies(h_phys0, (), sp.vacancy_sites)
        c_phys0 = 0.0
        h_pen0, c_pen0 = h_phys0, 0.0
        cosets = CL2_ENTANGLING_COSETS

    # Transform physical Hamiltonian into `u_frame`
    c_phys_eff, h_phys_eff = u_frame.transform_pauli_table(h_phys0, const_shift=c_phys0)

    # Exploit U(1) spin-sector particle-number invariance for orbital-unitary Gaussian frames!
    used_direct_penalty = False
    if (
        is_fermion_sector
        and sector_penalty_lam is not None
        and isinstance(u_frame, GaussianOrbitalFrame)
        and u_frame.orbital_unitary is not None
    ):
        u_orb = u_frame.orbital_unitary
        if up_qubits is None:
            c_pen_eff, h_pen_eff = _add_invariant_number_penalty_pauli(
                h_phys_eff, c_phys_eff, [(list(range(num_qubits)), n_elec)], sector_penalty_lam
            )
            used_direct_penalty = True
        elif orig_up_qubits is not None and orig_dn_qubits is not None and dn_qubits is not None:
            cross_err = max(
                float(np.max(np.abs(u_orb[np.ix_(orig_up_qubits, dn_qubits)]))),
                float(np.max(np.abs(u_orb[np.ix_(orig_dn_qubits, up_qubits)]))),
            )
            if cross_err < 1.0e-12:
                c_pen_eff, h_pen_eff = _add_invariant_number_penalty_pauli(
                    h_phys_eff,
                    c_phys_eff,
                    [(up_qubits, n_up), (dn_qubits, n_down)],
                    sector_penalty_lam,
                )
                used_direct_penalty = True

    if not used_direct_penalty:
        if h_pen0 is None:
            if fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
                c_pen0, h_pen0 = model_obj.sector_penalized_pauli_table()
            elif fam == "multilayer_hubbard_2d":
                c_pen0, h_pen0 = model_obj.build_pauli_hamiltonian(penalty_weight=sector_penalty_lam)
            elif fam == "periodic_anderson_1d":
                h_pen0, c_pen0 = model_obj.build_pauli_hamiltonian(penalty_weight=sector_penalty_lam)
            elif fam == "anderson_impurity_1d":
                c_pen0, h_pen0 = model_obj.build_pauli_hamiltonian(penalty_weight=sector_penalty_lam)
            else:
                h_pen0, c_pen0 = h_phys0, c_phys0
        c_pen_eff, h_pen_eff = u_frame.transform_pauli_table(h_pen0, const_shift=c_pen0)

    adapter = _PenalizedFermionPauliAdapter(
        num_qubits, h_pen_eff, phys_table=h_phys_eff, phys_const=c_phys_eff
    )
    tot_trials = max(1, int(n_trials))
    adapter.n_trials = tot_trials

    best_solver: CliffordAugmentedMPS | None = None
    best_out: Dict[str, Any] | None = None
    for tr in range(tot_trials):
        adapter.trial_idx = tr
        tr_seed = int(seed) + 1009 * tr
        init_ten = (
            _build_framed_fermion_seed_tensors(
                h_phys_eff,
                up_qubits=up_qubits,
                dn_qubits=dn_qubits,
                n_up=n_up,
                n_down=n_down,
                n_elec=n_elec,
                chi_max=int(chi_max),
                seed=tr_seed,
            )
            if is_fermion_sector
            else None
        )
        slv = CliffordAugmentedMPS(
            adapter,  # type: ignore[arg-type]
            chi_max=int(chi_max),
            mode=camps_mode,
            use_flux_init=False,
            init_tensors=init_ten,
            cosets=cosets,
            bond_cosets=bond_cosets,
            seed=tr_seed,
        )
        rr = slv.run(
            n_sweeps=int(n_sweeps), polish_sweeps=(2 if int(n_sweeps) >= 4 else 0)
        )
        if best_out is None or float(rr["energy"]) < float(best_out["energy"]):
            best_out = rr
            best_solver = slv

    assert best_solver is not None and best_out is not None
    learned_clifford = CliffordFrame.from_camps_solver(best_solver)
    total_frame = u_frame @ learned_clifford

    # Measure unpenalized physical energy & variance in the effective frame (unitarily invariant!)
    e_no_shift = float(np.sum(best_solver.measure_pauli_table(h_phys_eff)))
    e_phys = float(c_phys_eff + e_no_shift)

    var_phys: float | None = None
    if compute_variance and num_qubits <= 28 and h_phys_eff.num_terms <= 900:
        c2, h2_tab = build_pauli_table_squared(h_phys_eff)
        h2_val = c2 + float(np.sum(best_solver.measure_pauli_table(h2_tab)))
        var_phys = max(0.0, float(h2_val - e_no_shift * e_no_shift))

    proxy = _FramedSolverMeasurementProxy(best_solver, u_frame)
    obs: Dict[str, Any] = {
        "energy": e_phys,
        "energy_per_spin": e_phys / float(max(1, sp._remaining_modes())),
        "energy_variance": var_phys,
        "half_cut_entropy": float(best_out["mps_half_cut_entropy"]),
        "mps_max_entropy": max(0.0, float(best_out["mps_max_entropy"])),
        "bond_entropies": [float(x) for x in best_solver.bond_entropies],
        "max_bond_dim_used": int(best_out["max_bond_dim_used"]),
        "num_clifford_gates": int(best_out["num_clifford_gates"])
        + (len(u_frame.gates) if isinstance(u_frame, CliffordFrame) else 0),
        "disentangle_moves": int(best_out["disentangle_moves"]),
        "effective_pauli_terms": int(best_out["effective_pauli_terms"]),
        "effective_mean_pauli_weight": float(best_out["effective_mean_pauli_weight"]),
        "effective_max_pauli_weight": int(best_out["effective_max_pauli_weight"]),
        "effective_mean_pauli_span": float(best_out["effective_mean_pauli_span"]),
        "effective_max_pauli_span": int(best_out["effective_max_pauli_span"]),
        "frame_name": total_frame.name,
        "frame_kind": total_frame.frame_kind,
        "stage_kind": StageKind.EXACT_UNITARY.value,
    }

    if is_fermion_sector:
        n_sites_u = max(1, int(sp.resolved_n_sites()) - len(sp.vacancy_sites))
        if fam in ("kondo_lattice_1d", "periodic_anderson_1d"):
            obs["energy_per_cell"] = e_phys / float(n_sites_u)
        else:
            obs["energy_per_site"] = e_phys / float(n_sites_u)
        par_tab = PauliSumTable.from_terms(num_qubits, [(1.0, [(q, "z") for q in range(num_qubits)])])
        obs["fermion_parity"] = float(np.sum(proxy.measure_pauli_table(par_tab)))

    # Pull back model-specific primary physical observables via `proxy`!
    if isinstance(model_obj, FermionicLatticeModel):
        cat = model_obj._build_correlation_pauli_catalog()
        b_tab = cat["batched_pauli_table"]
        u_exp = proxy.measure_pauli_table(b_tab) if b_tab.num_terms > 0 else np.zeros(0, dtype=np.float64)
        row_vals = cat["rows_c0"].copy()
        for r_i, decomp in enumerate(cat["row_decompositions"]):
            for uid, w in decomp:
                row_vals[r_i] += w * float(u_exp[uid])
        obs.update(model_obj._assemble_correlations_from_row_expectations(row_vals))
    elif isinstance(model_obj, MultilayerHubbardModel):
        raw_ml = dict(obs)
        raw_ml["mps_bond_entropies"] = obs["bond_entropies"]
        raw_ml["fermion_parity_expectation"] = obs["fermion_parity"]
        raw_ml.update(_measure_multilayer_observables_on_camps(model_obj, proxy))  # type: ignore[arg-type]
        obs.update(model_obj._augment_derived_diagnostics(raw_ml))
    elif fam == "periodic_anderson_1d":
        # Measure local f-moment <S_{f,i}^2> and local Kondo singlet <s_{c,i} . S_{f,i}>
        L_c = model_obj.n_sites
        s2_f_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        k_cf_terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        from .fermion import fermion_monomial_hermitian_pauli_terms

        c0_s2 = 0.0
        c0_k = 0.0
        for i in range(L_c):
            fu, fd = 4 * i + 2, 4 * i + 3
            cu, cd = 4 * i, 4 * i + 1
            # S_f^2 = 3/4 (n_{f,u} + n_{f,d} - 2 n_{f,u} n_{f,d}) = 3/8 (1 - Z_{fu} Z_{fd})
            c0_s2 += 0.375 / L_c
            s2_f_terms.append((-0.375 / L_c, [(fu, "z"), (fd, "z")]))
            # s_c . S_f = s_c^z S_f^z + 0.5 (s_c^+ S_f^- + s_c^- S_f^+)
            # s_c^z = 0.5 (n_{cu} - n_{cd}) = 0.25 (Z_{cd} - Z_{cu})
            for sc_q, sgn_c in ((cd, 0.25), (cu, -0.25)):
                for sf_q, sgn_f in ((fd, 0.25), (fu, -0.25)):
                    k_cf_terms.append(((sgn_c * sgn_f) / L_c, [(sc_q, "z"), (sf_q, "z")]))
            sh_pm, t_pm = fermion_monomial_hermitian_pauli_terms(
                num_qubits, [(cu, True), (cd, False), (fd, True), (fu, False)], coeff=1.0 / L_c
            )
            c0_k += sh_pm
            k_cf_terms.extend(t_pm)
        obs["mean_f_local_moment_s2"] = c0_s2 + float(
            np.sum(proxy.measure_pauli_table(PauliSumTable.from_terms(num_qubits, s2_f_terms)))
        )
        obs["mean_local_kondo_singlet"] = c0_k + float(
            np.sum(proxy.measure_pauli_table(PauliSumTable.from_terms(num_qubits, k_cf_terms)))
        )
    elif hasattr(model_obj, "plaquette_pauli_table"):
        if flux_table is not None and flux_table.num_terms > 0:
            flx = proxy.measure_pauli_table(flux_table)
            obs["mean_flux"] = float(np.mean(flx))
        mag_xyz = [
            float(
                np.mean(
                    proxy.measure_pauli_table(
                        PauliSumTable.from_terms(num_qubits, [(1.0, [(q, ax)]) for q in range(num_qubits)])
                    )
                )
            )
            for ax in ("x", "y", "z")
        ]
        obs["mag_111"] = 0.5 * float(sum(mag_xyz)) / math.sqrt(3.0)  # <S> = <sigma> / 2, as in run_experiment

    sector_preserved: bool | None = None
    if is_fermion_sector or fam == "kondo_lattice_1d":
        if fam == "kondo_lattice_1d":
            c_qs = [q for i in range(model_obj.n_sites) for q in (3 * i, 3 * i + 1)]
            z_vals = proxy.measure_pauli_table(PauliSumTable.from_terms(num_qubits, [(1.0, [(q, "z")]) for q in range(num_qubits)]))
            n_meas = float(sum(0.5 * (1.0 - float(z_vals[q])) for q in c_qs))
            two_sz_meas = float(
                sum(
                    0.5 * (float(z_vals[3 * i + 1]) - float(z_vals[3 * i])) + float(z_vals[3 * i + 2])
                    for i in range(model_obj.n_sites)
                )
            )
            obs["n_elec_expectation"] = n_meas
            obs["two_sz_expectation"] = two_sz_meas
            sector_preserved = (
                abs(n_meas - float(model_obj.n_elec)) < 1e-2
                and abs(two_sz_meas - float(model_obj.two_sz)) < 1e-2
            )
            if not sector_preserved:
                import warnings
                warnings.warn(
                    f"run_framed_experiment(kondo_lattice_1d): measured (N_elec={n_meas:.3f}, 2*Sz={two_sz_meas:.3f}) "
                    f"deviates from requested ({model_obj.n_elec}, {model_obj.two_sz}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
        elif orig_up_qubits is not None and orig_dn_qubits is not None:
            z_vals = proxy.measure_pauli_table(PauliSumTable.from_terms(num_qubits, [(1.0, [(q, "z")]) for q in range(num_qubits)]))
            nu_meas = float(sum(0.5 * (1.0 - float(z_vals[q])) for q in orig_up_qubits))
            nd_meas = float(sum(0.5 * (1.0 - float(z_vals[q])) for q in orig_dn_qubits))
            obs.setdefault("n_up_expectation", nu_meas)
            obs.setdefault("n_down_expectation", nd_meas)
            obs.setdefault("n_elec_expectation", nu_meas + nd_meas)
            sector_preserved = (
                abs(nu_meas - float(n_up)) < 1e-2 and abs(nd_meas - float(n_down)) < 1e-2
            )
            if not sector_preserved:
                import warnings
                warnings.warn(
                    f"run_framed_experiment({fam}): measured (N_up={nu_meas:.3f}, N_down={nd_meas:.3f}) "
                    f"deviates from requested ({n_up}, {n_down}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            z_vals = proxy.measure_pauli_table(PauliSumTable.from_terms(num_qubits, [(1.0, [(q, "z")]) for q in range(num_qubits)]))
            n_meas = float(sum(0.5 * (1.0 - float(z_vals[q])) for q in range(num_qubits)))
            obs.setdefault("n_elec_expectation", n_meas)
            sector_preserved = abs(n_meas - float(n_elec)) < 1e-2
            if not sector_preserved:
                import warnings
                warnings.warn(
                    f"run_framed_experiment({fam}): measured N_elec={n_meas:.3f} deviates from requested {n_elec}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    elapsed = time.perf_counter() - t0
    obs["elapsed_s"] = elapsed
    return {
        "solver": f"framed_{ps_low}",
        "frame": total_frame,
        "base_frame": u_frame,
        "learned_clifford_frame": learned_clifford,
        "observables": obs,
        "wall_time_s": elapsed,
        "certificate": {
            "energy_variance_per_spin2": (
                float(var_phys) / float(max(1, sp._remaining_modes() ** 2))
                if isinstance(var_phys, (int, float))
                else None
            ),
            "sector_preserved": sector_preserved,
            "stage_kind": StageKind.EXACT_UNITARY.value,
        },
    }
