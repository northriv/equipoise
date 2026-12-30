# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Spin-Orbit-Coupled & Quantum-Geometric 2D Superconductivity + 2D-cRPA Downfolding
=================================================================================

Extends Equipoise's correlated-electron superconductivity stack to SU(2)-broken 2D van der Waals
materials (Ising/Rashba superconductors, centrosymmetric atomic SOC, magnetic/altermagnetic
exchange splitting, and topological flat-band systems) in pure Python + NumPy:

1. **Spinor Bloch/Wannier Tight-Binding (`SpinorTightBinding`)**:
   - Lifts any spinless `M`-orbital `WannierTightBinding` into a `2M`-spinor model with
     TRS-preserving Ising SOC `beta_SO sin(2 pi k_axis) sigma_z`, Rashba SOC
     `alpha_R (sin(2 pi k_y) sigma_x - sin(2 pi k_x) sigma_y)`, atomic SOC `L . S`, Zeeman or
     sublattice exchange fields, or constructs a flattened 2-band topological TRS flat-band model.

2. **`4 x 4` Pauli-Channel Spin-Orbital RPA & Mixed Singlet–Triplet Pairing
   (`compute_spinful_pauli_rpa`, `solve_spin_orbit_pairing_gap`)**:
   - Evaluates the `4P x 4P` particle-hole susceptibility in the orthonormal Pauli basis
     `tau^mu = sigma^mu / sqrt(2)` (`mu = 0: rho, 1: S_x, 2: S_y, 3: S_z`), solving coupled
     spin–charge RPA and auditing generalized Stoner instabilities (`alpha_max < 1`).
   - Solves the gauge-invariant, strictly Hermitian antisymmetrized spin-orbital linearized gap
     equation via 2D FFT convolution + Lanczos/dense diagonalization, decomposing every eigenmode
     into spin-singlet `psi(k)` and spin-triplet `d(k)` weights (exact parity with
     `equipoise.fluctuation_pairing` in the zero-SOC SU(2) limit).

3. **Ising/Rashba In-Plane Pauli Critical Field (`compute_ising_pauli_critical_field`)**:
   - Evaluates spin-orbit-enhanced in-plane Pauli paramagnetic critical field `B_{c2,||}(T) / B_P`
     and in-plane spin-susceptibility suppression `chi_xx / chi_Pauli`.

4. **Spinful `4M x 4M` Nambu-BdG & Quantum-Geometric Superfluid Stiffness
   (`run_spinful_nambu_bdg`, `compute_quantum_geometric_superfluid_weight`)**:
   - Computes the exact `2 x 2` Peierls phase-stiffness tensor `J_s^{ab}(T)` and algebraically
     splits it (100% gauge-invariantly) into conventional intraband `J_{s,conv}^{ab}` and
     interband quantum-metric `J_{s,geom}^{ab}` contributions, plus BZ-averaged Fubini–Study
     quantum metric `g_{ab}` and 2D Nelson–Kosterlitz `T_BKT` bound.

5. **2D Coulomb-Truncated cRPA Interaction Downfolding (`compute_2d_crpa_screened_interactions`)**:
   - Uses Sasioglu–Friedrich–Blügel projector-weighted cRPA (`X0_rest = X0_full - X0_target >= 0`)
     with 2D Rytova–Keldysh screening and audits the exact two-stage cRPA identity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings as _warnings
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding
from .fluctuation_pairing import (
    FluctuationPairingRefusal,
    InteractionKernel,
    _fermi,
    _lindhard,
    _mesh_k,
    _q_grid,
    _sqrt_psd,
)
from .units import KB_MEV_PER_K, MUB_MEV_PER_T

__all__ = [
    "SpinorTightBinding",
    "SpinfulPauliRPAResult",
    "SpinOrbitGapResult",
    "SpinfulBdGResult",
    "QuantumGeometricStiffnessResult",
    "TwoDimCRPAResult",
    "compute_spinful_pauli_rpa",
    "solve_spin_orbit_pairing_gap",
    "compute_ising_pauli_critical_field",
    "run_spinful_nambu_bdg",
    "compute_quantum_geometric_superfluid_weight",
    "compute_2d_crpa_screened_interactions",
]

_SIGMA_0 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI_TAU = np.stack([_SIGMA_0, _SIGMA_X, _SIGMA_Y, _SIGMA_Z], axis=0) / math.sqrt(2.0)  # (4, 2, 2)
_I_SIGMA_Y = 1.0j * _SIGMA_Y  # [[0, 1], [-1, 0]]


def _finite(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _normalize_nk2(nk: int | Sequence[int]) -> Tuple[int, int]:
    if isinstance(nk, (int, np.integer)):
        n = int(nk)
        if n < 2:
            raise ValueError(f"nk must be >= 2, got {n}.")
        return (n, n)
    tup = tuple(int(x) for x in nk)
    if len(tup) != 2 or tup[0] < 2 or tup[1] < 2:
        raise ValueError(f"nk must be int >= 2 or 2-tuple of ints >= 2, got {nk!r}.")
    return (tup[0], tup[1])


def _minus_k_2d(arr: np.ndarray) -> np.ndarray:
    n1, n2 = int(arr.shape[0]), int(arr.shape[1])
    i1 = (-np.arange(n1)) % n1
    i2 = (-np.arange(n2)) % n2
    return arr[i1][:, i2]


def _pp_cooper_kernel(xi_a: np.ndarray, xi_b: np.ndarray, kT: float) -> np.ndarray:
    """Particle-particle Cooper kernel `(1 - f(xi_a) - f(xi_b)) / (xi_a + xi_b) > 0`."""
    s = xi_a + xi_b
    xm = 0.5 * (xi_a - xi_b) / kT
    fm = _fermi(xm)
    # Continuous limit as xi_a + xi_b -> 0: f(xi_a) (1 - f(xi_a)) / kT.
    lim = fm * (1.0 - fm) / kT
    small = np.abs(s) < 1.0e-5 * kT
    safe = np.where(small, 1.0, s)
    quot = (1.0 - _fermi(xi_a / kT) - _fermi(xi_b / kT)) / safe
    return np.where(small, lim, quot)


@dataclass(frozen=True)
class SpinorTightBinding:
    """Spinful `2M`-orbital tight-binding Hamiltonian (`alpha = 2 * a + sigma`, `sigma in {up, dn}`)."""

    wtb: WannierTightBinding
    num_spatial_orbitals: int
    spatial_site_indices: Tuple[int, ...]
    spatial_orbital_labels: Tuple[str, ...]

    def __post_init__(self) -> None:
        m = int(self.num_spatial_orbitals)
        if m < 1 or self.wtb.num_wann != 2 * m:
            raise ValueError(f"SpinorTightBinding requires wtb.num_wann == 2*M ({2*m}), got {self.wtb.num_wann}.")
        if len(self.spatial_site_indices) != m or len(self.spatial_orbital_labels) != m:
            raise ValueError("spatial_site_indices and spatial_orbital_labels must have length M.")

    @classmethod
    def from_spinless_wannier(
        cls,
        wtb: WannierTightBinding,
        *,
        ising_soc: float = 0.0,
        ising_bond_axis: str = "x",
        rashba_soc: float = 0.0,
        atomic_soc_matrices: Mapping[int, np.ndarray] | None = None,
        zeeman_field_meV: Sequence[float] = (0.0, 0.0, 0.0),
        sublattice_exchange_meV: Mapping[int, Sequence[float]] | None = None,
    ) -> "SpinorTightBinding":
        """Lifts a spinless `M`-orbital `WannierTightBinding` into a `2M`-spinor model with SOC and fields."""
        if wtb.spinor:
            raise ValueError("Input WannierTightBinding is already spinor=True.")
        m = int(wtb.num_wann)
        _finite(ising_soc, "ising_soc")
        _finite(rashba_soc, "rashba_soc")
        hz_seq = tuple(zeeman_field_meV)
        if len(hz_seq) != 3:
            raise ValueError(f"zeeman_field_meV must have length 3, got {len(hz_seq)}.")
        for h_i in hz_seq:
            _finite(h_i, "zeeman_field_meV")
        ax = str(ising_bond_axis).strip().lower()
        if ax not in ("x", "y"):
            raise ValueError(f"ising_bond_axis must be 'x' or 'y', got {ising_bond_axis!r}.")
        blocks: Dict[Tuple[int, int, int], np.ndarray] = {}

        def _blk(r: Tuple[int, int, int]) -> np.ndarray:
            if r not in blocks:
                blocks[r] = np.zeros((2 * m, 2 * m), dtype=np.complex128)
            return blocks[r]

        for idx in range(wtb.r_vectors.shape[0]):
            rv = (int(wtb.r_vectors[idx, 0]), int(wtb.r_vectors[idx, 1]), int(wtb.r_vectors[idx, 2]))
            hr = wtb.h_r_meV[idx] / float(wtb.ndegen[idx])
            _blk(rv)[...] += np.kron(hr, _SIGMA_0)

        eye_m = np.eye(m, dtype=np.complex128)
        if abs(float(ising_soc)) > 0.0:
            r_p = (1, 0, 0) if ax == "x" else (0, 1, 0)
            r_m = (-r_p[0], -r_p[1], -r_p[2])
            # H_ising(k) = +ising_soc * sin(2 pi k_axis) * sigma_z
            _blk(r_p)[...] += (-0.5j * float(ising_soc)) * np.kron(eye_m, _SIGMA_Z)
            _blk(r_m)[...] += (+0.5j * float(ising_soc)) * np.kron(eye_m, _SIGMA_Z)

        if abs(float(rashba_soc)) > 0.0:
            ar = float(rashba_soc)
            # H_rashba(k) = ar * (sin(2 pi k_y) * sigma_x - sin(2 pi k_x) * sigma_y)
            _blk((0, 1, 0))[...] += (-0.5j * ar) * np.kron(eye_m, _SIGMA_X)
            _blk((0, -1, 0))[...] += (+0.5j * ar) * np.kron(eye_m, _SIGMA_X)
            _blk((1, 0, 0))[...] += (+0.5j * ar) * np.kron(eye_m, _SIGMA_Y)
            _blk((-1, 0, 0))[...] += (-0.5j * ar) * np.kron(eye_m, _SIGMA_Y)

        h0 = _blk((0, 0, 0))
        hz = np.asarray(zeeman_field_meV, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(hz)) > 0.0:
            z_mat = -(hz[0] * _SIGMA_X + hz[1] * _SIGMA_Y + hz[2] * _SIGMA_Z)
            h0[...] += np.kron(eye_m, z_mat)

        if sublattice_exchange_meV is not None:
            for orb_a, hv in sublattice_exchange_meV.items():
                a = int(orb_a)
                hva = np.asarray(hv, dtype=np.float64).reshape(3)
                z_a = -(hva[0] * _SIGMA_X + hva[1] * _SIGMA_Y + hva[2] * _SIGMA_Z)
                h0[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] += z_a

        if atomic_soc_matrices is not None:
            for site_id, soc_mat in atomic_soc_matrices.items():
                orbs = wtb.orbitals_on_site(int(site_id))
                sp_idx = [2 * a + s for a in orbs for s in (0, 1)]
                sm = np.asarray(soc_mat, dtype=np.complex128).reshape(len(sp_idx), len(sp_idx))
                h0[np.ix_(sp_idx, sp_idx)] += 0.5 * (sm + sm.conj().T)

        r_list = sorted(blocks.keys())
        sp_sites = [int(wtb.orbital_site_indices[a]) for a in range(m) for _ in (0, 1)]
        sp_labels = [f"{wtb.orbital_labels[a]}_{sp}" for a in range(m) for sp in ("up", "dn")]
        wtb_sp = WannierTightBinding(
            num_wann=2 * m,
            r_vectors=np.array(r_list, dtype=np.int64),
            ndegen=np.ones(len(r_list), dtype=np.int64),
            h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
            orbital_site_indices=sp_sites,
            orbital_labels=sp_labels,
            spinor=True,
            fermi_energy_meV=float(wtb.fermi_energy_meV),
        )
        return cls(
            wtb=wtb_sp,
            num_spatial_orbitals=m,
            spatial_site_indices=tuple(int(x) for x in wtb.orbital_site_indices),
            spatial_orbital_labels=tuple(str(s) for s in wtb.orbital_labels),
        )

    @classmethod
    def two_band_topological_flat_band(
        cls,
        *,
        gap_meV: float = 200.0,
        flatness_ratio: float = 0.0,
        m_mass: float = 1.3,
        mu_offset_from_lower_meV: float = 0.0,
        nk_flatten: int = 25,
    ) -> "SpinorTightBinding":
        """
        Builds a 2-spatial-orbital (`4`-spinor) TRS-invariant flattened QSH/BHZ topological
        flat-band model (`C_up = +1, C_dn = -1`) whose lower band sits at `-mu_offset_from_lower_meV`
        with exact flat dispersion when `flatness_ratio == 0.0` and non-zero Fubini–Study quantum metric.
        """
        for nm, val in (
            ("gap_meV", gap_meV),
            ("flatness_ratio", flatness_ratio),
            ("m_mass", m_mass),
            ("mu_offset_from_lower_meV", mu_offset_from_lower_meV),
        ):
            _finite(val, nm)
        n = int(nk_flatten)
        if n < 3:
            raise ValueError(f"nk_flatten must be >= 3, got {n}.")
        if n % 2 == 0:
            n += 1
        k1 = np.arange(n, dtype=np.float64) / float(n)
        kx, ky = np.meshgrid(2.0 * math.pi * k1, 2.0 * math.pi * k1, indexing="ij")
        dx = np.sin(kx)
        dy = np.sin(ky)
        dz = float(m_mass) - np.cos(kx) - np.cos(ky)
        dnorm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / dnorm, dy / dnorm, dz / dnorm

        half_g = 0.5 * float(gap_meV)
        disp = float(flatness_ratio) * float(gap_meV) * 0.25 * (np.cos(kx) + np.cos(ky))
        # Shift so lower flat band sits at -mu_offset_from_lower_meV (i.e. +0 when offset=0)
        shift = half_g - float(mu_offset_from_lower_meV)

        h_up = np.zeros((n, n, 2, 2), dtype=np.complex128)
        h_up[:, :, 0, 0] = shift + disp + half_g * nz
        h_up[:, :, 1, 1] = shift + disp - half_g * nz
        h_up[:, :, 0, 1] = half_g * (nx - 1.0j * ny)
        h_up[:, :, 1, 0] = half_g * (nx + 1.0j * ny)
        # Time-reversal partner H_dn(k) = H_up(-k)^*
        h_dn = np.conj(_minus_k_2d(h_up))

        # Interleave into spin-orbital basis alpha = 2*a + sigma: (0: a=0 up, 1: a=0 dn, 2: a=1 up, 3: a=1 dn)
        h_k = np.zeros((n, n, 4, 4), dtype=np.complex128)
        for a in (0, 1):
            for b in (0, 1):
                h_k[:, :, 2 * a, 2 * b] = h_up[:, :, a, b]
                h_k[:, :, 2 * a + 1, 2 * b + 1] = h_dn[:, :, a, b]

        # Inverse 2D FFT to real-space H(R) (H(k) = sum_R H(R) exp(+2 pi i k . R) => H(R) = ifft2(H(k))?)
        # Check: numpy ifft2 computes (1/N^2) sum_k H(k) exp(+2 pi i k . R), whereas fft2 computes sum_k H(k) exp(-2 pi i k . R).
        # Since H(k) = sum_R H(R) exp(+2 pi i k . R), H(R) = (1/N^2) sum_k H(k) exp(-2 pi i k . R) = fft2(H(k)) / N^2!
        h_r_grid = np.fft.fft2(h_k, axes=(0, 1)) / float(n * n)
        r_vecs = []
        h_blocks = []
        for ix in range(n):
            rx = ix if ix <= n // 2 else ix - n
            for iy in range(n):
                ry = iy if iy <= n // 2 else iy - n
                blk = h_r_grid[ix, iy]
                if float(np.max(np.abs(blk))) > 1.0e-12:
                    r_vecs.append((rx, ry, 0))
                    h_blocks.append(blk)
        wtb_sp = WannierTightBinding(
            num_wann=4,
            r_vectors=np.array(r_vecs, dtype=np.int64),
            ndegen=np.ones(len(r_vecs), dtype=np.int64),
            h_r_meV=np.array(h_blocks, dtype=np.complex128),
            orbital_site_indices=[0, 0, 0, 0],
            orbital_labels=["orb0_up", "orb0_dn", "orb1_up", "orb1_dn"],
            spinor=True,
            fermi_energy_meV=0.0,
        )
        return cls(
            wtb=wtb_sp,
            num_spatial_orbitals=2,
            spatial_site_indices=(0, 0),
            spatial_orbital_labels=("orb0", "orb1"),
        )

    def hamiltonian_and_derivatives_2d(
        self,
        nk: int | Sequence[int],
        *,
        mu: float = 0.0,
        shift_fermi: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluates `H_0(k) - mu I`, first derivatives `v_x, v_y = dH/dk_x, dH/dk_y`, and second
        derivatives `t_xx, t_yy, t_xy` on the `(n1, n2)` fractional BZ mesh (derivatives wrt
        radian momenta `k_a in [0, 2*pi)`, matching `superconducting_nambu`).
        """
        n1, n2 = _normalize_nk2(nk)
        _finite(mu, "mu")
        k_frac = _mesh_k(n1, n2).reshape(n1, n2, 2)  # (n1, n2, 2)
        r_xy = self.wtb.r_vectors[:, :2].astype(np.float64)  # (n_R, 2)
        inv_nd = 1.0 / self.wtb.ndegen.astype(np.float64)
        hr_eff = self.wtb.h_r_meV * inv_nd[:, None, None]  # (n_R, 2M, 2M)

        phase = np.exp(2.0j * math.pi * np.einsum("ijc,rc->ijr", k_frac, r_xy))  # (n1, n2, n_R)
        h_k = np.einsum("ijr,rab->ijab", phase, hr_eff)
        h_k = 0.5 * (h_k + np.conj(np.swapaxes(h_k, -2, -1)))
        shift = float(mu) + (float(self.wtb.fermi_energy_meV) if shift_fermi else 0.0)
        if abs(shift) > 0.0:
            h_k = h_k - shift * np.eye(2 * self.num_spatial_orbitals, dtype=np.complex128)[None, None, :, :]

        rx = r_xy[:, 0]
        ry = r_xy[:, 1]
        vx = np.einsum("ijr,r,rab->ijab", phase, 1.0j * rx, hr_eff)
        vy = np.einsum("ijr,r,rab->ijab", phase, 1.0j * ry, hr_eff)
        txx = np.einsum("ijr,r,rab->ijab", phase, -(rx * rx), hr_eff)
        tyy = np.einsum("ijr,r,rab->ijab", phase, -(ry * ry), hr_eff)
        txy = np.einsum("ijr,r,rab->ijab", phase, -(rx * ry), hr_eff)
        for arr in (vx, vy, txx, tyy, txy):
            arr[...] = 0.5 * (arr + np.conj(np.swapaxes(arr, -2, -1)))
        return h_k, vx, vy, txx, tyy, txy


def _solve_spinful_mu(evals: np.ndarray, target_filling: float, kT: float) -> float:
    """Finds `mu` such that `(1 / N_k) sum_{k, n} f((E_n(k) - mu) / kT) == target_filling`."""
    n_bands = int(evals.shape[-1])
    if not (0.0 < float(target_filling) < float(n_bands)):
        raise ValueError(f"target_filling must lie in (0, {n_bands}), got {target_filling}.")
    lo = float(np.min(evals)) - 20.0 * kT - 1.0
    hi = float(np.max(evals)) + 20.0 * kT + 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        fill = float(np.mean(np.sum(_fermi((evals - mid) / kT), axis=-1)))
        if fill < target_filling:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


# ============================================================================
# 4 x 4 Pauli-Channel Spin-Orbital RPA & Mixed Singlet-Triplet Gap Solver
# ============================================================================


@dataclass(frozen=True)
class SpinfulPauliRPAResult:
    nk: Tuple[int, int]
    kT: float
    mu: float
    filling: float
    xi: np.ndarray  # (n1, n2, 2M)
    evecs: np.ndarray  # (n1, n2, 2M, 2M)
    x0_pauli: np.ndarray  # (n1, n2, 4P, 4P)
    chi_pauli: np.ndarray | None  # (n1, n2, 4P, 4P) or None if unstable
    stable: bool
    alpha_max: float
    alpha_spin: float
    alpha_charge: float
    leading_q_frac: Tuple[float, float]
    warnings: List[str]


def _build_pauli_interaction_grid(kernel: InteractionKernel, n1: int, n2: int) -> np.ndarray:
    """Constructs `(n1, n2, 4P, 4P)` signed Pauli-channel interaction matrix `U_pauli(q)`."""
    u_s, u_c = kernel.matrices_at(_q_grid(n1, n2))  # (n1, n2, P, P)
    p = kernel.pairs.size
    u_p = np.zeros((n1, n2, 4 * p, 4 * p), dtype=np.complex128)
    u_p[:, :, 0::4, 0::4] = -u_c
    for mu in (1, 2, 3):
        u_p[:, :, mu::4, mu::4] = u_s
    return u_p


def compute_spinful_pauli_rpa(
    stb: SpinorTightBinding,
    kernel: InteractionKernel,
    *,
    nk: int | Sequence[int] = 16,
    kT: float = 10.0,
    mu: float | None = None,
    target_filling: float | None = None,
    warn_threshold: float = 0.98,
) -> SpinfulPauliRPAResult:
    """
    Computes the `4P x 4P` spin-orbital bare susceptibility `X0_pauli(q)` and coupled spin–charge
    RPA susceptibility `chi_pauli(q) = (I - X0_pauli(q) U_pauli(q))^{-1} X0_pauli(q)`.
    """
    n1, n2 = _normalize_nk2(nk)
    kt = float(kT)
    if not (0.0 < kt < math.inf):
        raise ValueError(f"kT must be positive and finite, got {kt}.")
    h_k_raw, _, _, _, _, _ = stb.hamiltonian_and_derivatives_2d((n1, n2), mu=0.0, shift_fermi=True)
    evals_raw, evecs = np.linalg.eigh(h_k_raw)
    if target_filling is not None:
        mu_use = _solve_spinful_mu(evals_raw, _finite(target_filling, "target_filling"), kt)
    else:
        mu_use = 0.0 if mu is None else _finite(mu, "mu")
    xi = evals_raw - mu_use
    filling = float(np.mean(np.sum(_fermi(xi / kt), axis=-1)))

    pb = kernel.pairs
    p = pb.size
    m = stb.num_spatial_orbitals
    n_k = n1 * n2

    # Reshape evecs: (n1, n2, M, 2, 2M)
    u_sp = evecs.reshape(n1, n2, m, 2, 2 * m)
    # Pre-contract u_out^* with tau^mu: conj(u[a_p, s1, alpha]) * tau^mu[s1, s2] -> (n1, n2, P, 4, 2, 2M)
    u_a_conj = np.conj(u_sp[:, :, pb.first, :, :])  # (n1, n2, P, 2, 2M)
    left_m = np.einsum("ijpsa,mst->ijpmta", u_a_conj, _PAULI_TAU)  # (n1, n2, P, 4, 2, 2M)

    x0_pauli = np.zeros((n1, n2, 4 * p, 4 * p), dtype=np.complex128)
    for s1 in range(n1):
        for s2 in range(n2):
            xi_q = np.roll(xi, shift=(-s1, -s2), axis=(0, 1))
            u_b_q = np.roll(u_sp, shift=(-s1, -s2), axis=(0, 1))[:, :, pb.second, :, :]  # (n1, n2, P, 2, 2M)
            lind = _lindhard(xi[:, :, :, None], xi_q[:, :, None, :], kt)  # (n1, n2, 2M, 2M)
            # M_{I; alpha, beta} = sum_t left_m[i,j,p,mu,t,alpha] * u_b_q[i,j,p,t,beta]
            m_mat = np.einsum("ijpmta,ijptb->ijpmab", left_m, u_b_q)  # (n1, n2, P, 4, 2M, 2M)
            m_w = m_mat * np.sqrt(np.maximum(lind, 0.0))[:, :, None, None, :, :]
            flat = np.transpose(m_w, (2, 3, 0, 1, 4, 5)).reshape(4 * p, -1)
            x0_pauli[s1, s2] = (flat @ flat.conj().T) / float(n_k)

    u_pauli = _build_pauli_interaction_grid(kernel, n1, n2)
    root = _sqrt_psd(x0_pauli)
    h_st = root @ u_pauli @ root
    h_st = 0.5 * (h_st + np.conj(np.swapaxes(h_st, -2, -1)))
    eigs_st, vecs_st = np.linalg.eigh(h_st)

    max_per_q = np.real(eigs_st[:, :, -1])
    flat_idx = int(np.argmax(max_per_q))
    q1_max, q2_max = divmod(flat_idx, n2)
    alpha_max = float(max_per_q[q1_max, q2_max])

    # Project Stoner modes onto charge (0::4) vs spin (1::4, 2::4, 3::4) channels
    alpha_spin = -float("inf")
    alpha_charge = -float("inf")
    for iq1 in range(n1):
        for iq2 in range(n2):
            ev = np.real(eigs_st[iq1, iq2])
            vc = vecs_st[iq1, iq2]
            w_chg = np.sum(np.abs(vc[0::4, :]) ** 2, axis=0)
            w_spn = 1.0 - w_chg
            for k in range(4 * p):
                if w_spn[k] >= 0.5 and ev[k] > alpha_spin:
                    alpha_spin = float(ev[k])
                if w_chg[k] >= 0.5 and ev[k] > alpha_charge:
                    alpha_charge = float(ev[k])
    if not math.isfinite(alpha_spin):
        alpha_spin = 0.0
    if not math.isfinite(alpha_charge):
        alpha_charge = 0.0

    warnings: List[str] = []
    stable = alpha_max < 1.0
    if stable and alpha_max > float(warn_threshold):
        warnings.append(f"alpha_max = {alpha_max:.4f} > {warn_threshold}: close to Stoner instability.")

    chi_pauli: np.ndarray | None = None
    if stable:
        eye = np.eye(4 * p, dtype=np.complex128)
        chi_pauli = root @ np.linalg.solve(eye - h_st, root)
        chi_pauli = 0.5 * (chi_pauli + np.conj(np.swapaxes(chi_pauli, -2, -1)))

    return SpinfulPauliRPAResult(
        nk=(n1, n2),
        kT=kt,
        mu=mu_use,
        filling=filling,
        xi=xi,
        evecs=evecs,
        x0_pauli=x0_pauli,
        chi_pauli=chi_pauli,
        stable=stable,
        alpha_max=alpha_max,
        alpha_spin=alpha_spin,
        alpha_charge=alpha_charge,
        leading_q_frac=(float(q1_max) / float(n1), float(q2_max) / float(n2)),
        warnings=warnings,
    )


@dataclass(frozen=True)
class SpinOrbitGapResult:
    eigenvalues: np.ndarray  # descending, shape (n_eig,)
    gaps_k: np.ndarray  # shape (n_eig, n1, n2, 2M, 2M)
    singlet_weights: np.ndarray  # shape (n_eig,)
    triplet_weights: np.ndarray  # shape (n_eig,)
    d_vector_weights: np.ndarray  # shape (n_eig, 3) for (dx, dy, dz)
    antisymmetry_residuals: np.ndarray
    hermiticity_residual: float


def _decompose_singlet_triplet_weights(gap_k: np.ndarray, m: int) -> Tuple[float, float, Tuple[float, float, float]]:
    """
    Decomposes `Delta_{a s1, b s2}(k) = [psi_{ab}(k) sigma_0 + d_{ab}(k) . sigma] (i sigma_y)_{s1, s2}`
    into normalized singlet weight, triplet weight, and `(dx, dy, dz)` component weights.
    """
    # Multiply on right by (-i sigma_y) = (i sigma_y)^dag so M = Delta @ (i sigma_y)^dag = psi sigma_0 + d . sigma
    g = gap_k.reshape(gap_k.shape[0], gap_k.shape[1], m, 2, m, 2)
    # Transposed to (n1, n2, m, m, 2, 2)
    g_ab = np.transpose(g, (0, 1, 2, 4, 3, 5))
    mat = np.einsum("ijabrs,ts->ijabrt", g_ab, np.conj(_I_SIGMA_Y))  # g_ab @ (i sigma_y)^dag
    psi = 0.5 * (mat[..., 0, 0] + mat[..., 1, 1])
    dx = 0.5 * (mat[..., 0, 1] + mat[..., 1, 0])
    dy = 0.5j * (mat[..., 0, 1] - mat[..., 1, 0])
    dz = 0.5 * (mat[..., 0, 0] - mat[..., 1, 1])
    ws = float(np.sum(np.abs(psi) ** 2))
    wx = float(np.sum(np.abs(dx) ** 2))
    wy = float(np.sum(np.abs(dy) ** 2))
    wz = float(np.sum(np.abs(dz) ** 2))
    wt = wx + wy + wz
    tot = max(ws + wt, 1.0e-300)
    return ws / tot, wt / tot, (wx / tot, wy / tot, wz / tot)


def _hermitian_lanczos_top_k(
    matvec,
    dim: int,
    n_eig: int,
    *,
    max_steps: int = 80,
    seed: int = 42,
    tol: float = 1.0e-9,
    zero_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Block Lanczos with full reorthogonalization returning top `n_eig` algebraic eigenvalues
    with `|vals| > zero_tol` and their eigenvectors.

    Starting from a block of `n_eig + 2` orthonormal vectors recovers degenerate eigenspaces
    with their full multiplicity.
    """
    k_want = min(int(n_eig), int(dim))
    n_blk = min(int(dim), k_want + 2)
    rng = np.random.default_rng(int(seed))
    blk = np.linalg.qr(rng.normal(size=(dim, n_blk)) + 1.0j * rng.normal(size=(dim, n_blk)))[0]
    basis = np.zeros((dim, 0), dtype=np.complex128)
    image = np.zeros((dim, 0), dtype=np.complex128)
    top_vals, top_vecs = np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.complex128)
    for _ in range(int(max_steps)):
        w = np.stack([matvec(blk[:, j]) for j in range(blk.shape[1])], axis=1)
        basis = np.concatenate([basis, blk], axis=1)
        image = np.concatenate([image, w], axis=1)
        h = basis.conj().T @ image
        vals, ritz = np.linalg.eigh(0.5 * (h + h.conj().T))
        order = np.argsort(vals)[::-1]
        order = order[np.abs(vals[order]) > float(zero_tol)][:k_want]
        top_vals, top_vecs = np.asarray(vals[order], dtype=np.float64), basis @ ritz[:, order]
        if order.size > 0:
            resid = np.linalg.norm(image @ ritz[:, order] - top_vecs * top_vals[None, :], axis=0)
            max_res = float(np.max(resid))
        else:
            max_res = 0.0
        converged = order.size == k_want and max_res <= float(tol) * float(np.max(np.abs(vals)))
        if converged or basis.shape[1] >= dim:
            break
        for _ in range(2):
            w = w - basis @ (basis.conj().T @ w)
        u_w, s_w, _ = np.linalg.svd(w, full_matrices=False)
        keep = s_w > 1.0e-12 * max(float(np.max(np.abs(vals))), 1.0e-300)
        if not np.any(keep):
            break
        blk = u_w[:, keep][:, : dim - basis.shape[1]]
        blk = np.linalg.qr(blk - basis @ (basis.conj().T @ blk))[0]
    return top_vals, top_vecs


def solve_spin_orbit_pairing_gap(
    stb: SpinorTightBinding,
    rpa: SpinfulPauliRPAResult,
    kernel: InteractionKernel,
    *,
    n_eig: int = 6,
    include_bare: bool = True,
    include_rpa_fluctuation: bool = True,
) -> SpinOrbitGapResult:
    """
    Solves the gauge-invariant, antisymmetrized spin-orbital linearized Cooper pairing equation
    `-P_asym K_pp^{1/2} (V_dir * (K_pp^{1/2} P_asym v)) = lambda v` on the 2D BZ mesh.
    Returns at most `n_eig` numerically nonzero modes sorted by decreasing eigenvalue.
    """
    if not rpa.stable or rpa.chi_pauli is None:
        raise FluctuationPairingRefusal(
            f"Cannot solve pairing gap at unstable Stoner state (alpha_max={rpa.alpha_max:.4f} >= 1)."
        )
    n1, n2 = rpa.nk
    n_k = n1 * n2
    m = stb.num_spatial_orbitals
    ns = 2 * m
    d_pair = ns * ns
    kt = rpa.kT

    # 1. Build gauge-invariant particle-particle Cooper susceptibility K_pp(k) and K_pp^{1/2}(k)
    xi_k = rpa.xi  # (n1, n2, 2M)
    u_k = rpa.evecs  # (n1, n2, 2M, 2M)
    xi_mk = _minus_k_2d(xi_k)
    u_mk = _minus_k_2d(u_k)
    pi_pp = _pp_cooper_kernel(xi_k[:, :, :, None], xi_mk[:, :, None, :], kt)  # (n1, n2, 2M, 2M)
    # Build K_pp^{1/2}(k) directly from spectral decomposition:
    #   K_pp = U_pp diag(pi_pp) U_pp^dag => K_pp^{1/2} = U_pp diag(sqrt(pi_pp)) U_pp^dag
    # where U_pp[(alpha, beta), (n, m)] = u_k[alpha, n] * u_mk[beta, m] is unitary!
    k_pp_half = np.zeros((n1, n2, d_pair, d_pair), dtype=np.complex128)
    sq_pi = np.sqrt(np.maximum(pi_pp, 0.0))
    for i1 in range(n1):
        for i2 in range(n2):
            u_pp = np.einsum("an,bm->abnm", u_k[i1, i2], u_mk[i1, i2]).reshape(d_pair, d_pair)
            w_flat = sq_pi[i1, i2].reshape(d_pair)
            k_pp_half[i1, i2] = (u_pp * w_flat[None, :]) @ u_pp.conj().T

    # 2. Build direct Cooper interaction tensor V_dir(q) in spin-orbital pair basis (a s1, b s2; c s3, d s4)
    pb = kernel.pairs
    p = pb.size
    v_dir = np.zeros((n1, n2, d_pair, d_pair), dtype=np.complex128)

    # Map pair basis entries ip = (p_in, m_out), iq = (n_out, q_in)
    p_in_arr = pb.first
    m_out_arr = pb.second
    n_out_arr = pb.first
    q_in_arr = pb.second

    if include_bare:
        u_b = kernel.u_bare  # (P, P)
        for ip in range(p):
            pin, mout = int(p_in_arr[ip]), int(m_out_arr[ip])
            for iq in range(p):
                val = u_b[ip, iq]
                if abs(val) == 0.0:
                    continue
                nout, qin = int(n_out_arr[iq]), int(q_in_arr[iq])
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        row = (2 * mout + s1) * ns + (2 * nout + s2)
                        col = (2 * pin + s1) * ns + (2 * qin + s2)
                        v_dir[:, :, row, col] += val

    if include_rpa_fluctuation:
        u_pauli = _build_pauli_interaction_grid(kernel, n1, n2)
        phi_q = u_pauli @ rpa.chi_pauli @ u_pauli  # (n1, n2, 4P, 4P)
        phi_q_4 = phi_q.reshape(n1, n2, p, 4, p, 4)
        # Precompute spin tensor T[mu, nu, s1, s2, s3, s4] = tau^mu[s1, s3] * tau^nu[s2, s4]
        spin_t = np.einsum("mac,nbd->mnabcd", _PAULI_TAU, _PAULI_TAU)  # (4, 4, 2, 2, 2, 2)
        for ip in range(p):
            pin, mout = int(p_in_arr[ip]), int(m_out_arr[ip])
            for iq in range(p):
                block = phi_q_4[:, :, ip, :, iq, :]  # (n1, n2, 4, 4)
                if float(np.max(np.abs(block))) == 0.0:
                    continue
                nout, qin = int(n_out_arr[iq]), int(q_in_arr[iq])
                # Contract over (mu, nu) -> (n1, n2, 2, 2, 2, 2)
                c_spin = -np.einsum("ijmn,mnabcd->ijabcd", block, spin_t)
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        row = (2 * mout + s1) * ns + (2 * nout + s2)
                        for s3 in (0, 1):
                            for s4 in (0, 1):
                                col = (2 * pin + s3) * ns + (2 * qin + s4)
                                v_dir[:, :, row, col] += c_spin[:, :, s1, s2, s3, s4]

    # Audit Hermiticity: V_dir(-q)^dag == V_dir(q)
    v_mq_dag = np.conj(np.swapaxes(_minus_k_2d(v_dir), -2, -1))
    v_scale = max(float(np.max(np.abs(v_dir))), 1.0e-300)
    herm_res = float(np.max(np.abs(v_dir - v_mq_dag))) / v_scale
    v_dir = 0.5 * (v_dir + v_mq_dag)

    v_fft = np.fft.fft2(v_dir, axes=(0, 1))
    dim = n_k * d_pair

    def _p_asym(vec_grid: np.ndarray) -> np.ndarray:
        g4 = vec_grid.reshape(n1, n2, ns, ns)
        g_swap = np.swapaxes(_minus_k_2d(g4), -2, -1)
        return (0.5 * (g4 - g_swap)).reshape(n1, n2, d_pair)

    def _matvec(v_flat: np.ndarray) -> np.ndarray:
        vg = _p_asym(v_flat.reshape(n1, n2, d_pair))
        kv = np.einsum("ijab,ijb->ija", k_pp_half, vg)
        kv_fft = np.fft.fft2(kv, axes=(0, 1))
        conv = np.fft.ifft2(np.einsum("ijab,ijb->ija", v_fft, kv_fft), axes=(0, 1)) / float(n_k)
        out = -np.einsum("ijab,ijb->ija", k_pp_half, conv)
        return _p_asym(out).reshape(dim)

    if int(n_eig) < 1:
        raise ValueError(f"n_eig must be >= 1, got {n_eig}.")
    k_want = min(int(n_eig), dim)
    v_norm = float(np.max(np.abs(v_dir)))
    eig_tol = 64.0 * float(np.finfo(np.float64).eps) * d_pair * v_norm * float(np.max(pi_pp))
    if dim <= 512:
        mat = np.zeros((dim, dim), dtype=np.complex128)
        e_vec = np.zeros(dim, dtype=np.complex128)
        for col in range(dim):
            e_vec[col] = 1.0
            mat[:, col] = _matvec(e_vec)
            e_vec[col] = 0.0
        mat = 0.5 * (mat + mat.conj().T)
        all_vals, all_vecs = np.linalg.eigh(mat)
        order = np.argsort(all_vals)[::-1]
        order = order[np.abs(all_vals[order]) > eig_tol][:k_want]
        vals = np.asarray(all_vals[order], dtype=np.float64)
        vecs = all_vecs[:, order]
    else:
        vals, vecs = _hermitian_lanczos_top_k(_matvec, dim, k_want, zero_tol=eig_tol)
    k_want = int(vals.size)

    gaps_out = np.zeros((k_want, n1, n2, ns, ns), dtype=np.complex128)
    s_weights = np.zeros(k_want, dtype=np.float64)
    t_weights = np.zeros(k_want, dtype=np.float64)
    d_weights = np.zeros((k_want, 3), dtype=np.float64)
    asym_res = np.zeros(k_want, dtype=np.float64)

    for ie in range(k_want):
        v_g = _p_asym(vecs[:, ie].reshape(n1, n2, d_pair))
        # Recover physical gap Delta(k) proportional to K_pp^{-1/2} v_g, or simply apply -V_dir * (K_pp^{1/2} v_g)
        kv = np.einsum("ijab,ijb->ija", k_pp_half, v_g)
        kv_fft = np.fft.fft2(kv, axes=(0, 1))
        delta_raw = -np.fft.ifft2(np.einsum("ijab,ijb->ija", v_fft, kv_fft), axes=(0, 1)) / float(n_k)
        delta_raw = _p_asym(delta_raw)
        nrm = float(np.linalg.norm(delta_raw))
        if nrm > 1.0e-30:
            delta_raw = delta_raw / nrm
        else:
            delta_raw = v_g / max(float(np.linalg.norm(v_g)), 1.0e-30)
        d_mat = delta_raw.reshape(n1, n2, ns, ns)
        gaps_out[ie] = d_mat
        sw, tw, dw = _decompose_singlet_triplet_weights(d_mat, m)
        s_weights[ie] = sw
        t_weights[ie] = tw
        d_weights[ie] = dw
        d_swap = np.swapaxes(_minus_k_2d(d_mat), -2, -1)
        asym_res[ie] = float(np.max(np.abs(d_mat + d_swap))) / max(float(np.max(np.abs(d_mat))), 1.0e-300)

    return SpinOrbitGapResult(
        eigenvalues=vals,
        gaps_k=gaps_out,
        singlet_weights=s_weights,
        triplet_weights=t_weights,
        d_vector_weights=d_weights,
        antisymmetry_residuals=asym_res,
        hermiticity_residual=herm_res,
    )


# ============================================================================
# Ising / Rashba In-Plane Pauli Critical Field H_{c2, ||} / H_P
# ============================================================================


def _local_singlet_cooper_matrix(
    stb: SpinorTightBinding,
    nk: Tuple[int, int],
    kT: float,
    mu: float,
) -> np.ndarray:
    """
    Static uniform on-site spin-singlet Cooper susceptibility `chi_ab(T, B)` (`M x M`, Hermitian).
    With the same attraction `U` on every orbital (as in `run_spinful_nambu_bdg`), the linearized gap equation is
    `Delta_a = U sum_b chi_ab Delta_b`, so the instability occurs at `U * lambda_max(chi) = 1`.
    """
    n1, n2 = nk
    m = stb.num_spatial_orbitals
    h_k, _, _, _, _, _ = stb.hamiltonian_and_derivatives_2d((n1, n2), mu=mu, shift_fermi=True)
    xi_k, u_k = np.linalg.eigh(h_k)
    xi_mk = _minus_k_2d(xi_k)
    u_mk = _minus_k_2d(u_k)
    chi = np.zeros((m, m), dtype=np.complex128)
    for i1 in range(n1):
        pi_pp = _pp_cooper_kernel(xi_k[i1, :, :, None], xi_mk[i1, :, None, :], kT)  # (n2, 2M, 2M)
        # <n(k), m(-k) | P_a> with P_a = (c_{a,up} c_{a,dn} - c_{a,dn} c_{a,up}) / sqrt(2)
        uc = np.conj(u_k[i1]).reshape(n2, m, 2, 2 * m)
        vc = np.conj(u_mk[i1]).reshape(n2, m, 2, 2 * m)
        amp = np.einsum("kasn,st,katm->kanm", uc, _I_SIGMA_Y, vc) / math.sqrt(2.0)
        chi += np.einsum("kanm,kbnm,knm->ab", np.conj(amp), amp, pi_pp)
    chi /= float(n1 * n2)
    return 0.5 * (chi + chi.conj().T)


def _local_singlet_cooper_susceptibility(
    stb: SpinorTightBinding,
    nk: Tuple[int, int],
    kT: float,
    mu: float,
) -> float:
    """Largest eigenvalue of `_local_singlet_cooper_matrix`: the pairing instability is at `U * lambda_max = 1`."""
    return float(np.linalg.eigvalsh(_local_singlet_cooper_matrix(stb, nk, kT, mu))[-1])


def _spin_susceptibility_q0_dir(
    stb: SpinorTightBinding,
    nk: Tuple[int, int],
    kT: float,
    mu: float,
    direction: np.ndarray,
) -> float:
    """Computes uniform `q = 0` bare spin susceptibility along unit vector `direction`."""
    n1, n2 = nk
    m = stb.num_spatial_orbitals
    h_k, _, _, _, _, _ = stb.hamiltonian_and_derivatives_2d((n1, n2), mu=mu, shift_fermi=True)
    xi_k, u_k = np.linalg.eigh(h_k)
    s_op = np.kron(
        np.eye(m, dtype=np.complex128),
        direction[0] * _SIGMA_X + direction[1] * _SIGMA_Y + direction[2] * _SIGMA_Z,
    )
    s_band = np.einsum("ijna,ab,ijbm->ijnm", np.conj(np.swapaxes(u_k, -2, -1)), s_op, u_k)
    lind = _lindhard(xi_k[:, :, :, None], xi_k[:, :, None, :], kT)
    return float(0.5 * np.mean(np.sum((np.abs(s_band) ** 2) * lind, axis=(-2, -1))))


def _add_zeeman_to_stb(stb: SpinorTightBinding, zeeman_meV: np.ndarray) -> SpinorTightBinding:
    m = stb.num_spatial_orbitals
    z_mat = -(zeeman_meV[0] * _SIGMA_X + zeeman_meV[1] * _SIGMA_Y + zeeman_meV[2] * _SIGMA_Z)
    add_h0 = np.kron(np.eye(m, dtype=np.complex128), z_mat)
    r_vecs = stb.wtb.r_vectors.copy()
    ndegen = stb.wtb.ndegen.copy()
    hr = stb.wtb.h_r_meV.copy()
    idx0 = stb.wtb._find_r_index((0, 0, 0))
    if idx0 is None:
        r_vecs = np.vstack([r_vecs, np.array([[0, 0, 0]], dtype=np.int64)])
        ndegen = np.append(ndegen, 1)
        hr = np.concatenate([hr, add_h0[None, :, :]], axis=0)
    else:
        hr[idx0] = hr[idx0] + float(ndegen[idx0]) * add_h0
    wtb_new = WannierTightBinding(
        num_wann=stb.wtb.num_wann,
        r_vectors=r_vecs,
        ndegen=ndegen,
        h_r_meV=hr,
        orbital_site_indices=list(stb.wtb.orbital_site_indices),
        orbital_labels=list(stb.wtb.orbital_labels),
        spinor=True,
        fermi_energy_meV=float(stb.wtb.fermi_energy_meV),
    )
    return SpinorTightBinding(
        wtb=wtb_new,
        num_spatial_orbitals=m,
        spatial_site_indices=stb.spatial_site_indices,
        spatial_orbital_labels=stb.spatial_orbital_labels,
    )


def compute_ising_pauli_critical_field(
    stb_zero_field: SpinorTightBinding,
    *,
    kT_c0: float,
    field_direction: Sequence[float] = (1.0, 0.0, 0.0),
    kT_eval: float | None = None,
    g_factor: float = 2.0,
    mu: float = 0.0,
    nk: int | Sequence[int] | None = None,
    nk_max: int = 384,
    mesh_tol: float = 0.01,
) -> Dict[str, Any]:
    """
    Calibrates the on-site singlet attraction `U_attr` (the same on every orbital, as in `run_spinful_nambu_bdg`)
    to `kT_c0` at `B = 0`, then solves the exact linearized Cooper instability
    `U_attr * lambda_max(chi_ab(kT_eval, B)) == 1` in orbital space for the
    paramagnetic critical field `B_c2` along `field_direction` and compares against the
    spin-degenerate BCS Pauli reference `h_P = 1.25 * kT_c0` (`B_P = 1.25 * kT_c0 / (0.5 * g * mu_B)`).

    When `nk is None`, the mesh starts at 24 x 24 and doubles until `B_c2` changes by less than
    `mesh_tol` (relative, after at least two doublings), up to `nk_max`; `nk_used` and
    `mesh_converged` report the outcome. When `nk` is explicitly provided, that fixed mesh is used
    and `mesh_converged` is `None`. `B_c2 = inf` indicates no field up to `1e5 * kT_c0` destroys pairing.
    """
    nk_t = _normalize_nk2(24 if nk is None else nk)
    x_tol = 1.0e-7 if nk is None else 1.0e-12
    _finite(mu, "mu")
    if _finite(g_factor, "g_factor") == 0.0:
        raise ValueError("g_factor must be non-zero.")
    if _finite(mesh_tol, "mesh_tol") <= 0.0:
        raise ValueError(f"mesh_tol must be > 0, got {mesh_tol}.")
    if int(nk_max) < 2:
        raise ValueError(f"nk_max must be >= 2, got {nk_max}.")
    kt_c0 = _finite(kT_c0, "kT_c0")
    if kt_c0 <= 0.0:
        raise ValueError(f"kT_c0 must be > 0, got {kt_c0}.")
    kt_ev = 0.25 * kt_c0 if kT_eval is None else _finite(kT_eval, "kT_eval")
    if not (0.0 < kt_ev < kt_c0):
        raise ValueError(f"kT_eval must satisfy 0 < kT_eval < kT_c0, got {kt_ev} vs {kt_c0}.")
    u_dir = np.asarray(field_direction, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(u_dir)):
        raise ValueError("field_direction must be finite.")
    unorm = float(np.linalg.norm(u_dir))
    if unorm <= 1.0e-12:
        raise ValueError("field_direction must be non-zero.")
    u_dir = u_dir / unorm

    def _h_c2(mesh: Tuple[int, int], guess: float | None = None) -> Tuple[float, float]:
        chi_c0 = _local_singlet_cooper_susceptibility(stb_zero_field, mesh, kt_c0, mu)
        if chi_c0 <= 0.0:
            raise ValueError("Zero-field Cooper susceptibility is non-positive; check filling/mu.")

        def _lam(h_zeeman_mev: float) -> float:
            stb_b = _add_zeeman_to_stb(stb_zero_field, h_zeeman_mev * u_dir)
            return _local_singlet_cooper_susceptibility(stb_b, mesh, kt_ev, mu) / chi_c0

        lo, f_lo = 0.0, _lam(0.0) - 1.0
        if f_lo <= 0.0:
            return 0.0, 1.0 / chi_c0
        hi = 1.1 * guess if guess is not None and 0.0 < guess < math.inf else max(2.0 * kt_c0, 1.0)
        f_hi = _lam(hi) - 1.0
        while f_hi > 0.0:
            lo, f_lo, hi = hi, f_hi, 2.0 * hi
            if hi > 1.0e5 * kt_c0:
                return math.inf, 1.0 / chi_c0
            f_hi = _lam(hi) - 1.0
        # Bracketed secant steps (Illinois variant)
        x = 0.5 * (lo + hi)
        for _ in range(100):
            x_old, x = x, (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
            f_x = _lam(x) - 1.0
            if f_x > 0.0:
                lo, f_lo, f_hi = x, f_x, 0.5 * f_hi if x > x_old else f_hi
            else:
                hi, f_hi, f_lo = x, f_x, 0.5 * f_lo if x < x_old else f_lo
            if f_x == 0.0 or min(abs(x - x_old), hi - lo) <= x_tol * x:
                break
        return x, 1.0 / chi_c0

    h_c2, u_attr = _h_c2(nk_t)
    mesh_converged: bool | None = None if nk is not None else False
    n_double = 0
    while mesh_converged is False and 2 * max(nk_t) <= int(nk_max):
        nk_t, n_double = (2 * nk_t[0], 2 * nk_t[1]), n_double + 1
        h_new, u_attr = _h_c2(nk_t, h_c2)
        same = h_new == h_c2 or abs(h_new - h_c2) <= float(mesh_tol) * abs(h_new)
        mesh_converged = bool(same and n_double >= 2)
        h_c2 = h_new
    if mesh_converged is False:
        _warnings.warn(
            f"compute_ising_pauli_critical_field: B_c2 still changes by more than {mesh_tol:g} at nk = {nk_t}; "
            "increase nk_max.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Zeeman energy is h = (1/2) * |g| * mu_B * B
    zeeman_per_T = 0.5 * abs(float(g_factor)) * MUB_MEV_PER_T
    b_c2_T = h_c2 / zeeman_per_T
    # Clogston-Chandrasekhar BCS Pauli limit: Delta_0 = 1.764 kT_c0, h_P = Delta_0 / sqrt(2) = 1.247 kT_c0
    h_pauli_bcs = (1.763877 / math.sqrt(2.0)) * kt_c0
    b_pauli_bcs_T = h_pauli_bcs / zeeman_per_T

    chi_s_dir = _spin_susceptibility_q0_dir(stb_zero_field, nk_t, kt_c0, mu, u_dir)
    chi_s_z = _spin_susceptibility_q0_dir(stb_zero_field, nk_t, kt_c0, mu, np.array([0.0, 0.0, 1.0]))
    chi_ratio = float(chi_s_dir / chi_s_z) if chi_s_z > 1.0e-30 else float("nan")

    return {
        "kT_c0_meV": kt_c0,
        "kT_eval_meV": kt_ev,
        "u_attr_calibrated_meV": float(u_attr),
        "zeeman_hc2_meV": float(h_c2),
        "b_c2_T": float(b_c2_T),
        "b_pauli_bcs_T": float(b_pauli_bcs_T),
        "pauli_enhancement_ratio": float(b_c2_T / b_pauli_bcs_T) if b_pauli_bcs_T > 0.0 else float("nan"),
        "chi_spin_dir_at_Tc0": float(chi_s_dir),
        "chi_spin_dir_over_z": chi_ratio,
        "nk_used": nk_t,
        "mesh_converged": mesh_converged,
    }


# ============================================================================
# Spinful 4M x 4M Nambu-BdG & Quantum-Geometric Superfluid Stiffness
# ============================================================================


@dataclass(frozen=True)
class SpinfulBdGResult:
    stb: SpinorTightBinding
    nk: Tuple[int, int]
    kT: float
    mu: float
    h_k: np.ndarray  # (n1, n2, 2M, 2M)
    delta_k: np.ndarray  # (n1, n2, 2M, 2M)
    evals: np.ndarray  # (n1, n2, 4M)
    evecs: np.ndarray  # (n1, n2, 4M, 4M)
    max_gap_meV: float
    converged: bool
    # Free energy per unit cell relative to the normal state (self-consistent runs only, else NaN)
    condensation_energy_meV: float = float("nan")


def run_spinful_nambu_bdg(
    stb: SpinorTightBinding,
    *,
    delta_k_meV: np.ndarray | None = None,
    uniform_singlet_gap_meV: float | None = None,
    pairing_u_attr_meV: float | None = None,
    nk: int | Sequence[int] = 24,
    kT: float = 1.0,
    mu: float = 0.0,
    max_iter: int = 120,
    tol: float = 1.0e-8,
) -> SpinfulBdGResult:
    """
    Constructs and diagonalizes the `4M x 4M` spinful Nambu-BdG Hamiltonian
    `H_BdG(k) = [[H_0(k) - mu, Delta(k)], [Delta(k)^dag, -(H_0(-k) - mu)^T]]`
    (either for a prescribed `delta_k_meV` / `uniform_singlet_gap_meV` or self-consistently for
    on-site attractive singlet interaction `pairing_u_attr_meV > 0`).

    The self-consistent gap equation can have several solutions: gaps of opposite sign on different orbitals or layers
    (never reached from a start with equal gaps, by symmetry), orbital-selective states, and metastable solutions beyond
    a first-order transition. It is therefore iterated from the uniform gap and from non-uniform eigenvectors of the
    Cooper susceptibility (`max_iter` steps each), and the state of lowest free energy is returned, the normal state
    included. Its free-energy difference per unit cell relative to the normal state is stored in
    `condensation_energy_meV`.
    """
    n1, n2 = _normalize_nk2(nk)
    kt = float(kT)
    if not (0.0 < kt < math.inf):
        raise ValueError(f"kT must be positive and finite, got {kt}.")
    _finite(mu, "mu")
    if _finite(tol, "tol") <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol}.")
    if sum(x is not None for x in (delta_k_meV, uniform_singlet_gap_meV, pairing_u_attr_meV)) > 1:
        raise ValueError("Give only one of delta_k_meV, uniform_singlet_gap_meV and pairing_u_attr_meV.")
    m = stb.num_spatial_orbitals
    ns = 2 * m
    h_k, _, _, _, _, _ = stb.hamiltonian_and_derivatives_2d((n1, n2), mu=mu, shift_fermi=True)
    h_mk_t = np.swapaxes(_minus_k_2d(h_k), -2, -1)

    if delta_k_meV is not None:
        del_k = np.asarray(delta_k_meV, dtype=np.complex128).reshape(n1, n2, ns, ns).copy()
        del_anti = 0.5 * (del_k - np.swapaxes(_minus_k_2d(del_k), -2, -1))
        if not np.all(np.isfinite(del_k)) or float(np.max(np.abs(del_k - del_anti))) > 1.0e-8 * float(np.max(np.abs(del_k))):
            raise ValueError("delta_k_meV must be finite and obey Delta(-k)^T = -Delta(k).")
        del_k = del_anti
        self_consistent = False
    elif uniform_singlet_gap_meV is not None:
        d0 = _finite(uniform_singlet_gap_meV, "uniform_singlet_gap_meV") * np.kron(np.eye(m, dtype=np.complex128), _I_SIGMA_Y)
        del_k = np.broadcast_to(d0[None, None, :, :], (n1, n2, ns, ns)).copy()
        self_consistent = False
    elif pairing_u_attr_meV is not None:
        u_a = _finite(pairing_u_attr_meV, "pairing_u_attr_meV")
        if u_a <= 0.0:
            raise ValueError("pairing_u_attr_meV must be > 0.")
        # |<c_up c_dn>| <= 1/2 bounds every gap by U / 2. Starting there finds the large-gap state, which a small start
        # misses wherever the normal state is a local minimum as well (first-order transition in a field)
        amp = 0.5 * u_a
        starts = [np.full(m, amp, dtype=np.complex128), np.full(m, 0.2 * amp, dtype=np.complex128)]
        chi_mat: np.ndarray | None = None
        if m > 1:
            chi_mat = _local_singlet_cooper_matrix(stb, (n1, n2), kt, mu)
            lam, vec = np.linalg.eigh(chi_mat)
            for lam_i, v_i in zip(lam[::-1], vec.T[::-1]):
                if u_a * lam_i > 0.5 and abs(np.sum(v_i)) < (1.0 - 1.0e-4) * math.sqrt(float(m)):
                    starts.append(amp * v_i / v_i[int(np.argmax(np.abs(v_i)))])
        del_k = np.zeros((n1, n2, ns, ns), dtype=np.complex128)
        self_consistent = True
    else:
        del_k = np.zeros((n1, n2, ns, ns), dtype=np.complex128)
        self_consistent = False

    def _diag(dk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h_bdg = np.zeros((n1, n2, 2 * ns, 2 * ns), dtype=np.complex128)
        h_bdg[:, :, :ns, :ns] = h_k
        h_bdg[:, :, :ns, ns:] = dk
        h_bdg[:, :, ns:, :ns] = np.conj(np.swapaxes(dk, -2, -1))
        h_bdg[:, :, ns:, ns:] = -h_mk_t
        h_bdg = 0.5 * (h_bdg + np.conj(np.swapaxes(h_bdg, -2, -1)))
        return np.linalg.eigh(h_bdg)

    converged = True
    e_cond = float("nan")
    evals, evecs = _diag(del_k)
    if self_consistent:
        assert pairing_u_attr_meV is not None
        u_a = float(pairing_u_attr_meV)

        def _iterate(gap: np.ndarray, tol_it: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
            """Damped fixed-point iteration from the orbital gaps `gap`: `(gaps, evals, evecs, converged)`."""
            e_i, v_i = _diag(np.kron(np.diag(gap), _I_SIGMA_Y)[None, None])
            for _ in range(int(max_iter)):
                f_occ = _fermi(e_i / kt)  # (n1, n2, 4M)
                # Anomalous average F_{alpha, beta} = (1 / N_k) sum_k <c_{k, alpha} c_{-k, beta}>
                #   = (1 / N_k) sum_{k, A} f(E_A) u_{alpha, A} v^*_{beta, A}
                f_anom = np.mean(
                    np.einsum("ija,ijra,ijta->ijrt", f_occ, v_i[:, :, :ns, :], np.conj(v_i[:, :, ns:, :])), axis=(0, 1)
                )
                # Local orbital-a singlet amplitude: Delta_a = -u_a * 0.5 * (F_{a up, a dn} - F_{a dn, a up})
                up, dn = np.arange(0, ns, 2), np.arange(1, ns, 2)
                new = -u_a * 0.5 * (f_anom[up, dn] - f_anom[dn, up])
                diff = float(np.max(np.abs(new - gap)))
                gap = 0.5 * gap + 0.5 * new
                e_i, v_i = _diag(np.kron(np.diag(gap), _I_SIGMA_Y)[None, None])
                if diff <= tol_it * max(1.0, float(np.max(np.abs(gap)))):
                    return gap, e_i, v_i, True
            return gap, e_i, v_i, False

        def _omega(e_all: np.ndarray, gap: np.ndarray) -> float:
            """Free energy per cell up to a constant that does not depend on the gap."""
            pair = float(np.sum(np.abs(gap) ** 2)) / u_a
            return -0.5 * kt * float(np.sum(np.mean(np.logaddexp(0.0, -e_all / kt), axis=(0, 1)))) + pair

        e_normal = _omega(evals, np.zeros(m))
        e_tol = 1.0e-10 * max(1.0, kt)
        best: Tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None = None
        # The free energy is stationary at a solution: a loose convergence is enough to rank them
        tol_rank = max(float(tol), 1.0e-4)
        for start in starts:
            sol = _iterate(start, tol_rank)
            e_sol = _omega(sol[1], sol[0]) - e_normal
            if best is None or e_sol < e_cond - e_tol:
                best, e_cond = sol, e_sol
        assert best is not None
        # Several orbitals: also try to flip the sign of one gap, to remove it, or to open it, until nothing is gained
        improved = m > 1
        while improved:
            improved = False
            for a in range(m):
                gap_b = best[0]
                ref = gap_b[int(np.argmax(np.abs(gap_b)))]
                phase = ref / abs(ref) if abs(ref) > 0.0 else 1.0
                small = abs(gap_b[a]) <= 0.05 * abs(ref)
                for new_a in (amp * phase, -amp * phase) if small else (-gap_b[a], 0.0):
                    trial = gap_b.copy()
                    trial[a] = new_a
                    sol = _iterate(trial, tol_rank)
                    e_sol = _omega(sol[1], sol[0]) - e_normal
                    if e_sol < e_cond - max(e_tol, 1.0e-9 * abs(e_cond)):
                        best, e_cond, improved = sol, e_sol, True
        best = _iterate(best[0], float(tol))
        e_cond = _omega(best[1], best[0]) - e_normal
        if e_cond > e_tol:
            lam_max = (
                float(np.linalg.eigvalsh(chi_mat)[-1])
                if chi_mat is not None
                else _local_singlet_cooper_susceptibility(stb, (n1, n2), kt, mu)
            )
            if u_a * lam_max <= 1.0 + 1.0e-10:
                e_cond = 0.0  # the superconducting solutions are metastable: normal state (del_k = 0)
                converged = True
            else:
                gap_sc, evals, evecs, converged = best
                del_k = np.broadcast_to(np.kron(np.diag(gap_sc), _I_SIGMA_Y)[None, None], (n1, n2, ns, ns)).copy()
        else:
            gap_sc, evals, evecs, converged = best
            del_k = np.broadcast_to(np.kron(np.diag(gap_sc), _I_SIGMA_Y)[None, None], (n1, n2, ns, ns)).copy()

    return SpinfulBdGResult(
        stb=stb,
        nk=(n1, n2),
        kT=kt,
        mu=float(mu),
        h_k=h_k,
        delta_k=del_k,
        evals=evals,
        evecs=evecs,
        max_gap_meV=float(np.max(np.abs(del_k))),
        converged=converged,
        condensation_energy_meV=e_cond,
    )


@dataclass(frozen=True)
class QuantumGeometricStiffnessResult:
    phase_stiffness_total_meV: np.ndarray  # (2, 2)
    phase_stiffness_conventional_meV: np.ndarray  # (2, 2)
    phase_stiffness_geometric_meV: np.ndarray  # (2, 2)
    phase_stiffness_isotropic_meV: float
    geometric_fraction: float
    fubini_study_metric_avg: np.ndarray  # (2, 2) for lowest band cluster
    bkt_kT_meV: float
    bkt_temperature_K: float


def _band_cluster_projectors(
    evals: np.ndarray,
    evecs: np.ndarray,
    *,
    deg_tol: float = 1.0e-8,
) -> List[Tuple[float, np.ndarray]]:
    """Groups degenerate eigenvalues into `(energy, projector P_c)` pairs (gauge-invariant)."""
    clusters: List[Tuple[float, np.ndarray]] = []
    n = int(evals.size)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(evals[j] - evals[i])) <= deg_tol:
            j += 1
        sub = evecs[:, i:j]
        p_c = sub @ sub.conj().T
        e_c = float(np.mean(evals[i:j]))
        clusters.append((e_c, p_c))
        i = j
    return clusters


def _spinful_stiffness_from_derivatives(
    evals_bdg: np.ndarray,
    evecs_bdg: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    txx: np.ndarray,
    tyy: np.ndarray,
    txy: np.ndarray,
    kT: float,
) -> np.ndarray:
    """
    Evaluates the `2 x 2` spinful BdG Peierls phase-stiffness tensor `J_s^{ab} = d^2 Omega(Q/2) / dQ_a dQ_b |_{Q=0}`
    using Daleckii–Krein perturbation theory (including Nambu doubling factor `1 / (2 N_k)`).
    """
    n1, n2, two_ns = evals_bdg.shape
    ns = two_ns // 2
    v_list = (vx, vy)
    t_mat = ((txx, txy), (txy, tyy))
    js = np.zeros((2, 2), dtype=np.float64)

    # Precompute -v(-k)^T and -t(-k)^T for hole block
    v_h = [(-np.swapaxes(_minus_k_2d(v_list[a]), -2, -1)) for a in (0, 1)]
    t_h = [[(-np.swapaxes(_minus_k_2d(t_mat[a][b]), -2, -1)) for b in (0, 1)] for a in (0, 1)]

    f_occ = _fermi(evals_bdg / kT)  # (n1, n2, 4M)
    lind = _lindhard(evals_bdg[:, :, :, None], evals_bdg[:, :, None, :], kT)  # (n1, n2, 4M, 4M)
    u_dag = np.conj(np.swapaxes(evecs_bdg, -2, -1))

    j_eig = []
    for a in (0, 1):
        j_op = np.zeros((n1, n2, two_ns, two_ns), dtype=np.complex128)
        j_op[:, :, :ns, :ns] = 0.5 * v_list[a]
        j_op[:, :, ns:, ns:] = 0.5 * v_h[a]
        j_eig.append(u_dag @ j_op @ evecs_bdg)

    for a in (0, 1):
        for b in range(a, 2):
            m_op = np.zeros((n1, n2, two_ns, two_ns), dtype=np.complex128)
            m_op[:, :, :ns, :ns] = 0.25 * t_mat[a][b]
            m_op[:, :, ns:, ns:] = 0.25 * t_h[a][b]
            m_diag = np.real(np.einsum("ijar,ijrs,ijsa->ija", u_dag, m_op, evecs_bdg))
            dia = float(0.5 * np.mean(np.sum(f_occ * m_diag, axis=-1)))
            prod = np.real(j_eig[a] * np.swapaxes(j_eig[b], -2, -1))
            para = float(0.5 * np.mean(np.sum(lind * prod, axis=(-2, -1))))
            val = dia - para
            js[a, b] = val
            js[b, a] = val
    return js


def _orbital_phase_relaxation(bdg: SpinfulBdGResult, h_k: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """
    Schur complement `C K^+ C^T` of the pairing phases of the `M` orbitals in `d^2 Omega / dQ_a dQ_b`.

    The gauge transformation `c_p -> exp(i theta_p / 2) c_p` moves the phase of orbital `p` into
    `H_ab -> exp[-i (theta_a - theta_b) / 2] H_ab` at a fixed gap; only relative phases contribute.
    """
    m = bdg.stb.num_spatial_orbitals
    if m < 2:
        return np.zeros((2, 2), dtype=np.float64)
    n1, n2 = bdg.nk
    ns = 2 * m
    f_occ = _fermi(bdg.evals / bdg.kT)
    lind = _lindhard(bdg.evals[:, :, :, None], bdg.evals[:, :, None, :], bdg.kT)
    w_dag = np.conj(np.swapaxes(bdg.evecs, -2, -1))

    def _in_eigenbasis(op: np.ndarray) -> np.ndarray:
        full = np.zeros((n1, n2, 2 * ns, 2 * ns), dtype=np.complex128)
        full[:, :, :ns, :ns] = op
        full[:, :, ns:, ns:] = -np.swapaxes(_minus_k_2d(op), -2, -1)
        return w_dag @ full @ bdg.evecs

    def _second(a_op: np.ndarray, b_op: np.ndarray, ab_op: np.ndarray) -> float:
        dia = np.sum(f_occ * np.real(np.einsum("ijaa->ija", _in_eigenbasis(ab_op))), axis=-1)
        para = np.sum(lind * np.real(a_op * np.swapaxes(b_op, -2, -1)), axis=(-2, -1))
        return float(0.5 * np.mean(dia - para))

    orb = np.arange(ns) // 2
    diffs = [((orb == p)[:, None] * 1.0 - (orb == p)[None, :] * 1.0) for p in range(m)]
    g_op = [_in_eigenbasis(-0.5j * d * h_k) for d in diffs]
    v_op = [_in_eigenbasis(0.5 * v) for v in (vx, vy)]
    c_mat = np.array([[_second(v_op[a], g_op[p], -0.25j * diffs[p] * (vx, vy)[a]) for p in range(m)] for a in (0, 1)])
    k_mat = np.array([[_second(g_op[p], g_op[q], -0.25 * diffs[p] * diffs[q] * h_k) for q in range(m)] for p in range(m)])
    ev, u = np.linalg.eigh(0.5 * (k_mat + k_mat.T))
    keep = ev > 1.0e-9 * max(float(np.max(np.abs(ev))), 1.0e-300)
    c_u = (c_mat @ u)[:, keep]
    return (c_u / ev[keep][None, :]) @ c_u.T


def compute_quantum_geometric_superfluid_weight(
    bdg: SpinfulBdGResult,
) -> QuantumGeometricStiffnessResult:
    """
    Computes the exact `2 x 2` spinful 2D superfluid phase-stiffness tensor `J_s^{ab}(T)` and
    its gauge-invariant decomposition `J_s = J_{s,conv} + J_{s,geom}` into conventional intraband
    and interband quantum-metric contributions, together with the BZ-averaged Fubini–Study metric
    `g_{ab}` of the lowest band cluster and 2D Nelson–Kosterlitz `T_BKT` scale.
    """
    n1, n2 = bdg.nk
    ns = 2 * bdg.stb.num_spatial_orbitals
    h_k, vx, vy, txx, tyy, txy = bdg.stb.hamiltonian_and_derivatives_2d((n1, n2), mu=bdg.mu, shift_fermi=True)

    js_tot = _spinful_stiffness_from_derivatives(bdg.evals, bdg.evecs, vx, vy, txx, tyy, txy, bdg.kT)
    # In a phase twist the relative pairing phases of the orbitals relax (minimal quantum metric)
    js_tot = js_tot - _orbital_phase_relaxation(bdg, h_k, vx, vy)

    # Gauge-invariant intraband vs interband derivative split via normal-state band-cluster projectors
    ev0, u0 = np.linalg.eigh(h_k)
    vx_in = np.zeros_like(vx)
    vy_in = np.zeros_like(vy)
    txx_in = np.zeros_like(txx)
    tyy_in = np.zeros_like(tyy)
    txy_in = np.zeros_like(txy)
    g_metric_sum = np.zeros((2, 2), dtype=np.float64)

    for i1 in range(n1):
        for i2 in range(n2):
            clusters = _band_cluster_projectors(ev0[i1, i2], u0[i1, i2])
            vx_k, vy_k = vx[i1, i2], vy[i1, i2]
            txx_k, tyy_k, txy_k = txx[i1, i2], tyy[i1, i2], txy[i1, i2]
            v_loc = (vx_k, vy_k)

            # Intraband velocities: sum_c P_c v_a P_c
            for _, pc in clusters:
                vx_in[i1, i2] += pc @ vx_k @ pc
                vy_in[i1, i2] += pc @ vy_k @ pc

            # Intraband curvatures: sum_c P_c t_{ab} P_c + sum_{c != c'} (P_c v_a P_{c'} v_b P_c + (a<->b)) / (e_c - e_{c'})
            for ic, (ec, pc) in enumerate(clusters):
                txx_c = pc @ txx_k @ pc
                tyy_c = pc @ tyy_k @ pc
                txy_c = pc @ txy_k @ pc
                for jc, (ec2, pc2) in enumerate(clusters):
                    if jc == ic:
                        continue
                    inv_de = 1.0 / (ec - ec2)
                    txx_c += inv_de * (2.0 * (pc @ vx_k @ pc2 @ vx_k @ pc))
                    tyy_c += inv_de * (2.0 * (pc @ vy_k @ pc2 @ vy_k @ pc))
                    txy_c += inv_de * (pc @ vx_k @ pc2 @ vy_k @ pc + pc @ vy_k @ pc2 @ vx_k @ pc)
                txx_in[i1, i2] += txx_c
                tyy_in[i1, i2] += tyy_c
                txy_in[i1, i2] += txy_c

            # Fubini-Study quantum metric of the lowest band cluster (per band in cluster):
            #   g_{ab} = (1 / d_0) Re sum_{c' != 0} Tr[P_0 v_a P_{c'} v_b] / (e_0 - e_{c'})^2
            e0, p0 = clusters[0]
            d0 = max(1.0, float(np.real(np.trace(p0))))
            for jc in range(1, len(clusters)):
                ec2, pc2 = clusters[jc]
                inv_de2 = 1.0 / ((e0 - ec2) ** 2)
                for a in (0, 1):
                    for b in range(a, 2):
                        tr_val = float(np.real(np.trace(p0 @ v_loc[a] @ pc2 @ v_loc[b]))) * inv_de2 / d0
                        g_metric_sum[a, b] += tr_val
                        if a != b:
                            g_metric_sum[b, a] += tr_val

    js_conv = _spinful_stiffness_from_derivatives(bdg.evals, bdg.evecs, vx_in, vy_in, txx_in, tyy_in, txy_in, bdg.kT)
    js_geom = js_tot - js_conv
    g_metric_avg = g_metric_sum / float(n1 * n2)

    eigs_js = np.linalg.eigvalsh(0.5 * (js_tot + js_tot.T))
    js_iso = float(math.sqrt(max(0.0, float(eigs_js[0] * eigs_js[1])))) if eigs_js[0] > 0.0 else 0.0
    tr_tot = float(np.trace(js_tot))
    tr_geom = float(np.trace(js_geom))
    geom_frac = float(tr_geom / tr_tot) if abs(tr_tot) > 1.0e-15 else 0.0
    # Keep finite-mesh grand-potential curvature available in phase_stiffness_*,
    # report 0 in the converged normal state (gap == 0), and NaN if BdG did not converge.
    bkt_kt = math.nan if not bdg.converged else (0.0 if bdg.max_gap_meV == 0.0 else 0.5 * math.pi * js_iso)
    return QuantumGeometricStiffnessResult(
        phase_stiffness_total_meV=js_tot,
        phase_stiffness_conventional_meV=js_conv,
        phase_stiffness_geometric_meV=js_geom,
        phase_stiffness_isotropic_meV=js_iso,
        geometric_fraction=geom_frac,
        fubini_study_metric_avg=g_metric_avg,
        bkt_kT_meV=bkt_kt,
        bkt_temperature_K=float(bkt_kt / KB_MEV_PER_K),
    )


# ============================================================================
# 2D Coulomb-Truncated cRPA Screened Interaction Downfolding
# ============================================================================


@dataclass(frozen=True)
class TwoDimCRPAResult:
    nk: Tuple[int, int]
    target_orbitals: Tuple[int, ...]
    v_bare_q_meV: np.ndarray  # (n1, n2, M_tot, M_tot)
    w_r_q_meV: np.ndarray  # (n1, n2, M_tot, M_tot)
    w_full_q_meV: np.ndarray  # (n1, n2, M_tot, M_tot)
    u_eff_target_onsite_meV: np.ndarray  # (M_target,)
    v_eff_target_intersite_meV: np.ndarray  # (M_target, M_target)
    screening_ratio_u_eff_over_bare: np.ndarray  # (M_target,)
    two_stage_identity_residual: float


def compute_2d_crpa_screened_interactions(
    wtb: WannierTightBinding,
    *,
    target_orbitals: Sequence[int],
    u_bare_onsite_meV: float | Sequence[float],
    v_2d_long_range_meV: float = 0.0,
    screening_length_r_star_cell: float = 0.0,
    nk: int | Sequence[int] = 12,
    kT: float = 25.0,
    mu: float = 0.0,
) -> TwoDimCRPAResult:
    """
    Computes 2D Coulomb-truncated constrained RPA (`cRPA`) screened interactions `W_r(q)` using
    Sasioglu–Friedrich–Blügel projector weighting (`X0_rest = X0_full - X0_target >= 0`) and
    verifies the exact two-stage cRPA identity:
        `(I + W_r(q) X0_target(q))^{-1} W_r(q) == (I + V_bare(q) X0_full(q))^{-1} V_bare(q)`.
    """
    n1, n2 = _normalize_nk2(nk)
    kt = float(kT)
    if not (0.0 < kt < math.inf):
        raise ValueError(f"kT must be positive and finite, got {kt}.")
    _finite(mu, "mu")
    if _finite(v_2d_long_range_meV, "v_2d_long_range_meV") < 0.0:
        raise ValueError(f"v_2d_long_range_meV must be >= 0, got {v_2d_long_range_meV}.")
    if _finite(screening_length_r_star_cell, "screening_length_r_star_cell") < 0.0:
        raise ValueError(f"screening_length_r_star_cell must be >= 0, got {screening_length_r_star_cell}.")
    m_tot = int(wtb.num_wann)
    tgt = tuple(int(x) for x in target_orbitals)
    if not tgt or len(set(tgt)) != len(tgt) or any(not (0 <= x < m_tot) for x in tgt):
        raise ValueError(f"target_orbitals must be distinct indices in 0..{m_tot - 1}, got {tgt}.")

    if isinstance(u_bare_onsite_meV, (int, float, np.integer, np.floating)):
        u_bare_vec = np.full(m_tot, _finite(u_bare_onsite_meV, "u_bare_onsite_meV"), dtype=np.float64)
    else:
        u_bare_vec = np.asarray(u_bare_onsite_meV, dtype=np.float64).reshape(m_tot)
        if not np.all(np.isfinite(u_bare_vec)):
            raise ValueError("u_bare_onsite_meV must be finite.")

    # Diagonalize H_0(k) on (n1, n2)
    k_frac = _mesh_k(n1, n2).reshape(n1, n2, 2)
    r_xy = wtb.r_vectors[:, :2].astype(np.float64)
    inv_nd = 1.0 / wtb.ndegen.astype(np.float64)
    hr_eff = wtb.h_r_meV * inv_nd[:, None, None]
    phase = np.exp(2.0j * math.pi * np.einsum("ijc,rc->ijr", k_frac, r_xy))
    h_k = np.einsum("ijr,rab->ijab", phase, hr_eff)
    h_k = 0.5 * (h_k + np.conj(np.swapaxes(h_k, -2, -1)))
    shift = float(mu) + float(wtb.fermi_energy_meV)
    if abs(shift) > 0.0:
        h_k = h_k - shift * np.eye(m_tot, dtype=np.complex128)[None, None, :, :]
    xi, u_k = np.linalg.eigh(h_k)  # (n1, n2, M_tot), (n1, n2, M_tot, M_tot)

    # Spin degeneracy factor: 2 for spinless WTB, 1 for spinor WTB
    spin_deg = 1.0 if wtb.spinor else 2.0
    # Projector weight w_target(k, n) = sum_{a in target} |u_{a, n}(k)|^2 in [0, 1]
    if len(tgt) == m_tot:
        w_tgt = np.ones((n1, n2, m_tot), dtype=np.float64)
    else:
        w_tgt = np.clip(np.sum(np.abs(u_k[:, :, list(tgt), :]) ** 2, axis=2), 0.0, 1.0)  # (n1, n2, M_tot)
    n_k = n1 * n2

    # Density-density polarization X0_{a, b}(q) >= 0 (X0 = -Pi)
    x0_full = np.zeros((n1, n2, m_tot, m_tot), dtype=np.complex128)
    x0_tgt = np.zeros((n1, n2, m_tot, m_tot), dtype=np.complex128)
    u_conj = np.conj(u_k)
    for s1 in range(n1):
        for s2 in range(n2):
            xi_q = np.roll(xi, shift=(-s1, -s2), axis=(0, 1))
            u_q = np.roll(u_k, shift=(-s1, -s2), axis=(0, 1))
            wt_q = np.roll(w_tgt, shift=(-s1, -s2), axis=(0, 1))
            lind = _lindhard(xi[:, :, :, None], xi_q[:, :, None, :], kt)  # (n1, n2, M, M)
            p_tgt = w_tgt[:, :, :, None] * wt_q[:, :, None, :]  # in [0, 1]
            # Orbital density matrix elements rho_{a; n, m}(k, q) = u^*_{a, n}(k) * u_{a, m}(k+q)
            rho = u_conj[:, :, :, :, None] * u_q[:, :, :, None, :]  # (n1, n2, M_orb, M_n, M_m)
            sq_full = np.sqrt(np.maximum(spin_deg * lind, 0.0))
            sq_tgt = np.sqrt(np.maximum(spin_deg * lind * p_tgt, 0.0))
            xf = np.transpose(rho * sq_full[:, :, None, :, :], (2, 0, 1, 3, 4)).reshape(m_tot, -1)
            xt = np.transpose(rho * sq_tgt[:, :, None, :, :], (2, 0, 1, 3, 4)).reshape(m_tot, -1)
            x0_full[s1, s2] = (xf @ xf.conj().T) / float(n_k)
            x0_tgt[s1, s2] = (xt @ xt.conj().T) / float(n_k)

    x0_rest = x0_full - x0_tgt

    # Build 2D Rytova-Keldysh + onsite bare Coulomb matrix V_bare(q)
    v_bare = np.zeros((n1, n2, m_tot, m_tot), dtype=np.complex128)
    ones_m = np.ones((m_tot, m_tot), dtype=np.complex128)
    diag_u = np.diag(u_bare_vec.astype(np.complex128))
    q_grid = _q_grid(n1, n2)
    r_star = float(screening_length_r_star_cell)
    v_lr = float(v_2d_long_range_meV)
    # Average v(q) over the Gamma mesh cell [-pi/n1, pi/n1] x [-pi/n2, pi/n2] in polar coordinates
    ph = 2.0 * math.pi * (np.arange(4096, dtype=np.float64) + 0.5) / 4096.0
    q_edge = math.pi * np.minimum(1.0 / (n1 * np.abs(np.cos(ph))), 1.0 / (n2 * np.abs(np.sin(ph))))
    radial = np.log1p(r_star * q_edge) / r_star if r_star > 0.0 else q_edge
    v_head = v_lr * 2.0 * math.pi * float(np.mean(radial)) * float(n1 * n2) / ((2.0 * math.pi) ** 2)
    for iq1 in range(n1):
        for iq2 in range(n2):
            qf = q_grid[iq1, iq2]
            # Minimum-image periodic |q| in [-0.5, 0.5)
            qw = np.where(qf >= 0.5, qf - 1.0, qf)
            q_mag = 2.0 * math.pi * float(np.linalg.norm(qw))
            v_q_lr = (v_lr / (q_mag * (1.0 + r_star * q_mag))) if q_mag > 1.0e-12 else v_head
            v_bare[iq1, iq2] = diag_u + v_q_lr * ones_m

    eye = np.eye(m_tot, dtype=np.complex128)
    w_r = np.zeros_like(v_bare)
    w_full = np.zeros_like(v_bare)
    w_two_stage = np.zeros_like(v_bare)
    for iq1 in range(n1):
        for iq2 in range(n2):
            vb = v_bare[iq1, iq2]
            wr = np.linalg.solve(eye + vb @ x0_rest[iq1, iq2], vb)
            wf = np.linalg.solve(eye + vb @ x0_full[iq1, iq2], vb)
            w2 = np.linalg.solve(eye + wr @ x0_tgt[iq1, iq2], wr)
            w_r[iq1, iq2] = wr
            w_full[iq1, iq2] = wf
            w_two_stage[iq1, iq2] = w2

    scale_w = max(float(np.max(np.abs(w_full))), 1.0e-300)
    two_stage_res = float(np.max(np.abs(w_two_stage - w_full))) / scale_w

    w_r_avg = np.real(np.mean(w_r, axis=(0, 1)))
    t_idx = list(tgt)
    w_tgt_avg = w_r_avg[np.ix_(t_idx, t_idx)]
    u_eff = np.diag(w_tgt_avg).copy()
    # Bare local interaction including the same long-range term (ratio == 1 without screening)
    u_bare_t = np.real(np.mean(v_bare, axis=(0, 1))).diagonal()[t_idx]
    ratio = np.where(np.abs(u_bare_t) > 1.0e-15, u_eff / u_bare_t, np.nan)

    return TwoDimCRPAResult(
        nk=(n1, n2),
        target_orbitals=tgt,
        v_bare_q_meV=v_bare,
        w_r_q_meV=w_r,
        w_full_q_meV=w_full,
        u_eff_target_onsite_meV=u_eff,
        v_eff_target_intersite_meV=w_tgt_avg,
        screening_ratio_u_eff_over_bare=ratio,
        two_stage_identity_residual=two_stage_res,
    )
