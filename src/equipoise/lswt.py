# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
General Multi-Sublattice Non-Collinear Linear Spin-Wave Theory, Colpa Para-Unitary Bogoliubov
Diagonalization, Quantum Zero-Point Energy, INS `S^{\alpha\beta}(q, \omega)`, and `q = 0` ESR/AFMR
Engine (`equipoise.lswt`)
=============================================================================================

Implements general non-collinear multi-sublattice Holstein-Primakoff Linear Spin-Wave Theory (LSWT)
on arbitrary `3 x 3` bilinear bond exchange tensors (`J`, `K`, `\Gamma`, `\Gamma'`, `J_3`, `J'`,
antisymmetric Dzyaloshinskii-Moriya `D_{uv}`), single-ion quadratic anisotropy `S_i^T K_i S_i`
(with exact `SU(2)` coherent-state Lindgard-Danielsen quantum renormalization `1 - 1/(2S)`), and
anisotropic `g`-tensor Zeeman fields `-\mu_B B \cdot (g S_i)`:

1. **Exact Coherent-State Torque Guardrail (`SolverRefusalError` on Non-Stationary States)**:
   - Evaluates the classical / coherent-state variational energy per spin
         `E_coh({n_i}) = sum_{(u,v)} S_u S_v n_u^T J_{uv} n_v
                         + sum_i [S_i (S_i - 1/2) n_i^T K_i n_i + (S_i / 2) Tr(K_i)]
                         - sum_i S_i (h_{eff, i} . n_i)`
     and local molecular fields `h_i^{mol} = -dE_coh / d(S_i n_i)`.
   - Deterministically refuses (`SolverRefusalError`) linear spin-wave expansion around any
     non-stationary spin configuration (`max_i ||S_i n_i x h_i^{mol}|| > torque_tol`), preventing
     unphysical linear-boson terms `H^{(1)} != 0`, spurious complex frequencies, and broken
     Goldstone modes.
   - Provides multi-start spherical Riemannian gradient + microcanonical overrelaxation + L-BFGS-B
     polishing (`find_classical_ground_state`) to converge stationary magnetic structures to
     `||S_i n_i x h_i^{mol}|| < 10^-12`.

2. **Colpa `J`-Orthogonal Para-Unitary Bogoliubov Diagonalization & Dynamical Stability Audit**:
   - Constructs the `2M x 2M` Hermitian Nambu dynamical matrix `D(q) = [[A(q), B(q)], [B(q)^dag, A(-q)^T]]`
     in the site-phase Fourier convention `a_{R, mu} = N_cell^{-1/2} sum_q exp(+i q . (R + tau_mu)) a_{q, mu}`,
     ensuring gauge-covariant dynamical structure factors across extended Brillouin zones.
   - Solves `T(q)^dag D(q) T(q) = diag(omega(q), omega(-q))` with para-unitary metric preservation
     `T(q) Sigma_z T(q)^dag = Sigma_z` (`Sigma_z = diag(I_M, -I_M)`) via J. H. P. Colpa's Cholesky
     algorithm [Physica A 93, 327 (1978)], auditing positive-definiteness of `D(q)` and separating
     true Goldstone / flat-band zero modes (`Im eig(Sigma_z D) == 0`) from dynamical instabilities
     (`Im eig(Sigma_z D) != 0` or `lambda_min(D) < -instability_tol`).

3. **Quantum Zero-Point Energy, `1/S` Spin Contraction Guardrail & Order-by-Disorder**:
   - Evaluates the `O(S)` quantum ground-state energy
         `E_GS^{LSWT} = E_coh^{(0)} + (1 / 2) sum_q [sum_{nu=1}^M omega_nu(q) - Tr A(q)]`
     and sublattice quantum spin contraction `Delta S_mu = N_cell^{-1} sum_{q, nu} |V_{mu, nu}(q)|^2`,
     resolving Chubukov-Golosov quantum selection of the collinear `1/3` (`uud`) plateau over
     classically degenerate coplanar `Y` / `V` states on the triangular lattice and automatically
     flagging `1/S` Mermin-Wagner breakdown whenever `Delta S_mu >= S_mu`.

4. **Transverse INS Cross-Section `I_{INS}(q, \omega)` & `q = 0` ESR / AFMR Resonance Spectrum**:
   - Evaluates the full `3 x 3` one-magnon spin `S^{\alpha\beta}(q, \omega; T)` and magnetic-moment
     `S_m^{\alpha\beta}(q, \omega; T) = (g S(q, \omega; T) g^T)^{\alpha\beta}` [`\mu_B^2 / meV`]
     tensors, unpolarized neutron scattering intensity with dipole polarization projector
     `(\delta_{\alpha\beta} - \hat{q}_\alpha \hat{q}_\beta)`, and `q = 0` transverse oscillating-field
     ESR / AFMR resonance frequencies (`GHz` / `meV`) and absorption weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple

import numpy as np

from .classical_mc import ClassicalSpinLattice, _dm_antisymmetric_matrix
from .lab import SolverRefusalError, SpinModelSpec
from .units import KB_MEV_PER_K, MEV_TO_GHZ, MUB_MEV_PER_T, energy_to_mev


SingleIonRenormMode = Literal["coherent_state", "classical_large_s"]


def _orthonormal_local_triads(spin_dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given unit vectors `e3` of shape `(M, 3)`, builds right-handed orthonormal frames
    `(e1, e2, e3)` with `e1 x e2 == e3` and complex transverse vectors `u = e1 - i e2`.
    """
    n_arr = np.asarray(spin_dirs, dtype=np.float64)
    if n_arr.ndim != 2 or n_arr.shape[1] != 3:
        raise ValueError(f"spin_dirs must have shape (M, 3), got {n_arr.shape}")
    norms = np.linalg.norm(n_arr, axis=1, keepdims=True)
    if np.any(norms < 1.0e-12):
        raise ValueError("spin_dirs contains a near-zero vector; unit directions required.")
    e3 = n_arr / norms
    m_sub = e3.shape[0]
    e1 = np.zeros((m_sub, 3), dtype=np.float64)
    e2 = np.zeros((m_sub, 3), dtype=np.float64)
    for mu in range(m_sub):
        v = e3[mu]
        # For v = (0, 0, +1), choose e1 = (1, 0, 0), e2 = (0, 1, 0).
        # For v = (0, 0, -1), choose e1 = (-1, 0, 0), e2 = (0, 1, 0) so e1 x e2 = (0, 0, -1).
        if abs(v[2]) > 1.0 - 1.0e-11:
            sgn = 1.0 if v[2] >= 0.0 else -1.0
            e1[mu] = np.array([sgn, 0.0, 0.0], dtype=np.float64)
            e2[mu] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            # Construct right-handed orthonormal triad (e1, e2, v) with e1 x e2 == v
            e1_vec = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), v)
            if np.linalg.norm(e1_vec) < 1.0e-8:
                e1_vec = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), v)
            e1[mu] = e1_vec / np.linalg.norm(e1_vec)
            e2[mu] = np.cross(v, e1[mu])
            e2[mu] /= np.linalg.norm(e2[mu])
    u_complex = e1.astype(np.complex128) - 1.0j * e2.astype(np.complex128)
    return e1, e2, e3, u_complex


def _minimum_image_displacements(
    dp: np.ndarray,
    periodic_vectors: Sequence[np.ndarray],
    tol: float = 1.0e-9,
) -> List[np.ndarray]:
    """
    Returns all tied minimum-image periodic displacement vectors `dp - sum_k n_k L_k`
    (with integer `n_k`) minimizing Euclidean norm `||dp - sum_k n_k L_k||`.
    When multiple periodic images have identical minimal length (e.g. `L <= 2`), all
    tied images are returned so bond exchange can be split evenly across them.
    """
    dp3 = np.asarray(dp, dtype=np.float64).reshape(3)
    pvecs = [np.asarray(v, dtype=np.float64).reshape(3) for v in periodic_vectors]
    pvecs = [v for v in pvecs if float(np.linalg.norm(v)) > 1.0e-12]
    k = len(pvecs)
    if k == 0:
        return [dp3.copy()]
    v_mat = np.stack(pvecs, axis=0)  # (k, 3)
    # Approximate fractional coordinates along periodic vectors via least squares
    coeffs, _, _, _ = np.linalg.lstsq(v_mat.T, dp3, rcond=None)
    n0 = np.rint(coeffs).astype(np.int64)
    # Search integer neighborhood around n0 to guarantee exact shortest image even for skewed cells
    span = (-2, -1, 0, 1, 2) if k <= 2 else (-1, 0, 1)
    cands: List[np.ndarray] = []
    norms2: List[float] = []
    if k == 1:
        for d0 in span:
            c = dp3 - float(n0[0] + d0) * v_mat[0]
            cands.append(c)
            norms2.append(float(np.dot(c, c)))
    elif k == 2:
        for d0 in span:
            for d1 in span:
                c = dp3 - float(n0[0] + d0) * v_mat[0] - float(n0[1] + d1) * v_mat[1]
                cands.append(c)
                norms2.append(float(np.dot(c, c)))
    else:
        for d0 in span:
            for d1 in span:
                for d2 in span:
                    c = (
                        dp3
                        - float(n0[0] + d0) * v_mat[0]
                        - float(n0[1] + d1) * v_mat[1]
                        - float(n0[2] + d2) * v_mat[2]
                    )
                    cands.append(c)
                    norms2.append(float(np.dot(c, c)))
    min_n2 = min(norms2)
    thresh = min_n2 + tol * max(1.0, min_n2)
    tied: List[np.ndarray] = []
    for c, n2 in zip(cands, norms2):
        if n2 <= thresh:
            if not any(float(np.linalg.norm(c - prev)) <= 1.0e-9 for prev in tied):
                tied.append(c)
    return tied if tied else [dp3.copy()]


@dataclass(frozen=True)
class CrystalBond:
    """
    Directed bilinear bond `S_{R0, u}^T J_meV S_{R0 + delta_R, v}` counted once per physical bond.
    `delta_pos` is the real-space displacement `(R0 + delta_R + tau_v) - (R0 + tau_u)` used in
    the gauge-covariant Fourier phase `exp(+i q . delta_pos)`.
    """

    u: int
    v: int
    delta_pos: np.ndarray
    j_meV: np.ndarray


class LinearSpinWaveModel:
    r"""
    General Multi-Sublattice Non-Collinear Linear Spin-Wave Model (`M` magnetic sublattices per
    magnetic unit cell):

        H = \sum_{R_0} \left[ \sum_{b=(u, v, \delta_b)} S_{R_0, u}^T J_b S_{R_0 + \Delta R_b, v}
                              + \sum_{u=0}^{M-1} S_{R_0, u}^T K_u S_{R_0, u}
                              - \sum_{u=0}^{M-1} h_{eff, u} \cdot S_{R_0, u} \right].
    """

    def __init__(
        self,
        num_sublattices: int,
        bonds: Sequence[CrystalBond | Tuple[int, int, Sequence[float], np.ndarray]],
        *,
        spin_lengths: float | Sequence[float] = 0.5,
        sublattice_positions: np.ndarray | None = None,
        lattice_vectors: np.ndarray | None = None,
        onsite_anisotropy_meV: np.ndarray | None = None,
        eff_field_meV: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        g_tensors: np.ndarray | None = None,
        single_ion_renormalization: SingleIonRenormMode = "coherent_state",
        label: str = "custom_lswt",
        energy_scale_meV: float = 1.0,
        lattice_to_spin_rotation: np.ndarray | None = None,
    ) -> None:
        m_sub = int(num_sublattices)
        if m_sub < 1:
            raise ValueError(f"num_sublattices must be >= 1, got {m_sub}")
        self.num_sublattices = m_sub
        self.label = str(label)
        self.energy_scale_meV = float(energy_scale_meV)
        if single_ion_renormalization not in ("coherent_state", "classical_large_s"):
            raise ValueError(
                f"Unknown single_ion_renormalization={single_ion_renormalization!r}; "
                "expected 'coherent_state' or 'classical_large_s'."
            )
        self.single_ion_renormalization: SingleIonRenormMode = single_ion_renormalization

        if np.ndim(spin_lengths) == 0:
            s_arr = np.full(m_sub, float(spin_lengths), dtype=np.float64)
        else:
            s_arr = np.asarray(spin_lengths, dtype=np.float64).reshape(m_sub).copy()
        if np.any(s_arr <= 0.0):
            raise ValueError(f"All spin_lengths must be > 0, got {s_arr}")
        self.spin_lengths = s_arr

        if sublattice_positions is None:
            pos = np.zeros((m_sub, 3), dtype=np.float64)
            pos[:, 0] = np.arange(m_sub, dtype=np.float64)
        else:
            raw_pos = np.asarray(sublattice_positions, dtype=np.float64)
            if raw_pos.ndim == 1:
                raw_pos = raw_pos.reshape(m_sub, 1)
            pos = np.zeros((m_sub, 3), dtype=np.float64)
            d_pos = min(3, raw_pos.shape[1])
            pos[:, :d_pos] = raw_pos[:, :d_pos]
        self.sublattice_positions = pos

        if lattice_vectors is None:
            self.lattice_vectors: np.ndarray | None = None
        else:
            lv = np.asarray(lattice_vectors, dtype=np.float64)
            lv3 = np.zeros((lv.shape[0], 3), dtype=np.float64)
            lv3[:, : min(3, lv.shape[1])] = lv[:, : min(3, lv.shape[1])]
            self.lattice_vectors = lv3

        parsed_bonds: List[CrystalBond] = []
        for b in bonds:
            if isinstance(b, CrystalBond):
                dp = np.zeros(3, dtype=np.float64)
                raw_dp = np.asarray(b.delta_pos, dtype=np.float64).reshape(-1)
                dp[: min(3, raw_dp.size)] = raw_dp[: min(3, raw_dp.size)]
                j_m = np.asarray(b.j_meV, dtype=np.float64).reshape(3, 3).copy()
                if float(np.max(np.abs(j_m))) > 1.0e-15:
                    parsed_bonds.append(CrystalBond(int(b.u), int(b.v), dp, j_m))
            else:
                u_i, v_i, d_raw, j_raw = b
                dp = np.zeros(3, dtype=np.float64)
                raw_dp = np.asarray(d_raw, dtype=np.float64).reshape(-1)
                dp[: min(3, raw_dp.size)] = raw_dp[: min(3, raw_dp.size)]
                j_m = np.asarray(j_raw, dtype=np.float64).reshape(3, 3).copy()
                if float(np.max(np.abs(j_m))) > 1.0e-15:
                    parsed_bonds.append(CrystalBond(int(u_i), int(v_i), dp, j_m))
        self.bonds: List[CrystalBond] = parsed_bonds

        if onsite_anisotropy_meV is None:
            self.onsite_K_meV = np.zeros((m_sub, 3, 3), dtype=np.float64)
        else:
            ka = np.asarray(onsite_anisotropy_meV, dtype=np.float64)
            if ka.shape == (3, 3):
                ka = np.broadcast_to(ka[None, :, :], (m_sub, 3, 3)).copy()
            ka = ka.reshape(m_sub, 3, 3)
            self.onsite_K_meV = 0.5 * (ka + np.swapaxes(ka, 1, 2))

        # Lindgard-Danielsen / Weyl SU(2) coherent-state renormalization factor kappa_u = 1 - 1/(2 S_u)
        if self.single_ion_renormalization == "coherent_state":
            self.kappa_renorm = np.maximum(0.0, 1.0 - 0.5 / self.spin_lengths)
        else:
            self.kappa_renorm = np.ones(m_sub, dtype=np.float64)
        self.onsite_K_eff_meV = self.onsite_K_meV * self.kappa_renorm[:, None, None]

        hf = np.asarray(eff_field_meV, dtype=np.float64)
        if hf.shape == (3,):
            self.eff_field_meV = np.broadcast_to(hf[None, :], (m_sub, 3)).copy()
        else:
            self.eff_field_meV = hf.reshape(m_sub, 3).copy()

        if g_tensors is None:
            self.g_tensors = np.broadcast_to((2.0 * np.eye(3, dtype=np.float64))[None, :, :], (m_sub, 3, 3)).copy()
        else:
            gt = np.asarray(g_tensors, dtype=np.float64)
            if gt.shape == (3, 3):
                self.g_tensors = np.broadcast_to(gt[None, :, :], (m_sub, 3, 3)).copy()
            else:
                self.g_tensors = gt.reshape(m_sub, 3, 3).copy()
        self._periodic_vectors_unknown: bool = False
        self._odd_exchange_on_tied_images: bool = False
        # Rotation from the axes of positions / q to the axes of the spins (the INS dipole projector needs both)
        self.lattice_to_spin_rotation = (
            np.eye(3, dtype=np.float64)
            if lattice_to_spin_rotation is None
            else np.asarray(lattice_to_spin_rotation, dtype=np.float64).reshape(3, 3).copy()
        )

    @classmethod
    def from_classical_lattice(
        cls,
        lattice: ClassicalSpinLattice,
        *,
        single_ion_renormalization: SingleIonRenormMode = "coherent_state",
        minimum_image_lengths: Sequence[float] | None = None,
        periodic_vectors: Sequence[Sequence[float]] | None = None,
        periodic_vectors_unknown: bool = False,
    ) -> "LinearSpinWaveModel":
        """
        Wraps an `N`-site `ClassicalSpinLattice` as an `N`-sublattice supercell `LinearSpinWaveModel`
        (`N_cell = 1`, exact real-space normal modes with gauge-covariant `q`-projected `S^{ab}(q, w)`).
        """
        m_sub = lattice.num_sites
        pos = np.zeros((m_sub, 3), dtype=np.float64)
        raw_p = np.asarray(lattice.site_positions, dtype=np.float64)
        if raw_p.ndim == 1:
            raw_p = raw_p.reshape(m_sub, 1)
        d_p = min(3, raw_p.shape[1])
        pos[:, :d_p] = raw_p[:, :d_p]

        pvecs_3d: List[np.ndarray] = []
        if periodic_vectors is not None:
            for pv in periodic_vectors:
                v3 = np.zeros(3, dtype=np.float64)
                rv = np.asarray(pv, dtype=np.float64).reshape(-1)
                v3[: min(3, rv.size)] = rv[: min(3, rv.size)]
                if float(np.linalg.norm(v3)) > 1.0e-12:
                    pvecs_3d.append(v3)
        elif minimum_image_lengths is not None:
            box = np.asarray(minimum_image_lengths, dtype=np.float64).reshape(-1)
            for ax in range(min(3, box.size)):
                if box[ax] > 0.0:
                    v3 = np.zeros(3, dtype=np.float64)
                    v3[ax] = float(box[ax])
                    pvecs_3d.append(v3)

        c_bonds: List[CrystalBond] = []
        odd_tied = False  # a Dzyaloshinskii-Moriya bond split over two equally near images loses its sign off the cluster mesh
        for u, v, j_mat in lattice.bonds:
            dp = pos[v] - pos[u]
            if pvecs_3d:
                imgs = _minimum_image_displacements(dp, pvecs_3d)
                if len(imgs) > 1 and float(np.max(np.abs(j_mat - np.asarray(j_mat).T))) > 1.0e-12:
                    odd_tied = True
                scale_img = 1.0 / float(len(imgs))
                for dp_img in imgs:
                    c_bonds.append(CrystalBond(u=u, v=v, delta_pos=dp_img, j_meV=j_mat * scale_img))
            else:
                c_bonds.append(CrystalBond(u=u, v=v, delta_pos=dp, j_meV=j_mat))

        inst = cls(
            num_sublattices=m_sub,
            bonds=c_bonds,
            spin_lengths=lattice.spin_length,
            sublattice_positions=pos,
            lattice_vectors=(np.stack(pvecs_3d, axis=0) if pvecs_3d else None),
            onsite_anisotropy_meV=lattice.onsite_K_meV,
            eff_field_meV=lattice.eff_field_meV,
            g_tensors=(lattice.g_tensors if getattr(lattice, "has_site_g_tensors", False) else lattice.g_tensor),
            single_ion_renormalization=single_ion_renormalization,
            label=lattice.family,
            energy_scale_meV=lattice.energy_scale_meV,
        )
        inst._periodic_vectors_unknown = bool(periodic_vectors_unknown)
        inst._odd_exchange_on_tied_images = odd_tied
        return inst

    @classmethod
    def from_spec(
        cls,
        spec: SpinModelSpec | Mapping[str, Any],
        *,
        spin_length: float | None = None,
        energy_unit: str | None = None,
        field_tesla: Sequence[float] | None = None,
        g_tensor_override: np.ndarray | None = None,
        single_ion_renormalization: SingleIonRenormMode = "coherent_state",
    ) -> "LinearSpinWaveModel":
        """
        Compiles a declarative `SpinModelSpec` into a `LinearSpinWaveModel`, inheriting all
        non-bilinear / fermionic / bosonic / chiral `SolverRefusalError` guardrails.
        """
        sp = SpinModelSpec.of(spec)
        try:
            cl = ClassicalSpinLattice.from_spec(
                sp,
                spin_length=spin_length,
                energy_unit=energy_unit,
                field_tesla=field_tesla,
                g_tensor_override=g_tensor_override,
            )
        except SolverRefusalError as exc:
            det = dict(exc.structured)
            det["solver"] = "lswt"
            msg = str(exc).replace("classical O(3) spin simulation", "Linear Spin-Wave Theory (LSWT)").replace(
                "classical O(3) bilinear engine", "Linear Spin-Wave Theory (LSWT)"
            )
            det["reason"] = msg
            raise SolverRefusalError(msg, det) from exc

        pvecs: List[np.ndarray] = []
        pvecs_unknown = False
        if sp.family in ("heisenberg_xyz_chain", "spin1_haldane_chain"):
            if str(sp.bc_x).strip().lower() == "periodic" or str(sp.boundary).strip().lower() in ("ring", "periodic"):
                pvecs.append(np.array([float(sp.resolved_n_sites()), 0.0, 0.0], dtype=np.float64))
        elif sp.is_frustrated_2d_spin:
            fm2 = sp.to_frustrated_2d_model()
            if fm2.family in ("triangular_2d", "kagome_2d"):
                a1_f = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                a2_f = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0], dtype=np.float64)
            else:
                a1_f = np.array([2.0, 0.0, 0.0], dtype=np.float64)
                a2_f = np.array([0.0, 2.0, 0.0], dtype=np.float64)
            cp_f = fm2.cluster_preset
            if cp_f in ("bernu_12", "tilted_12", "kagome_36", "tilted_36", "leung_36", "pw_36"):
                pvecs = [2.0 * a1_f + 2.0 * a2_f, -2.0 * a1_f + 4.0 * a2_f]
            elif cp_f in ("bernu_21", "tilted_21"):
                pvecs = [4.0 * a1_f + 1.0 * a2_f, -1.0 * a1_f + 5.0 * a2_f]
            else:
                if fm2.bc_x == "periodic":
                    pvecs.append(float(fm2.l1) * a1_f)
                if fm2.bc_y == "periodic":
                    pvecs.append(float(fm2.l2) * a2_f)
        elif sp.family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
            from .jkgamma import JKGammaJ3Honeycomb
            a1_h = np.zeros(3, dtype=np.float64)
            a2_h = np.zeros(3, dtype=np.float64)
            a1_h[:2] = JKGammaJ3Honeycomb.A1_VEC
            a2_h[:2] = JKGammaJ3Honeycomb.A2_VEC
            if str(sp.bc_x).strip().lower() == "periodic":
                pvecs.append(float(sp.l1) * a1_h)
            if str(sp.bc_y).strip().lower() == "periodic":
                pvecs.append(float(sp.l2) * a2_h)
        elif sp.family == "hyperhoneycomb_3d":
            s3 = math.sqrt(3.0)
            pvecs = [
                float(sp.l1) * np.array([s3, 0.0, 0.0], dtype=np.float64),
                float(sp.l2) * np.array([0.0, s3, 0.0], dtype=np.float64),
                float(sp.l3) * np.array([-0.5 * s3, -0.5 * s3, 3.0], dtype=np.float64),
            ]
        elif sp.family == "custom_spin_lattice":
            meta = sp.metadata if isinstance(sp.metadata, Mapping) else {}
            uc = meta.get("unit_cell_info") if isinstance(meta, Mapping) else None
            if isinstance(uc, Mapping) and "bravais_vectors" in uc and "shape" in uc and "bc" in uc:
                a_vecs_raw = np.asarray(uc["bravais_vectors"], dtype=np.float64)
                shp = [int(x) for x in uc["shape"]]
                bc_list = [str(x).strip().lower() for x in uc["bc"]]
                for d_ax in range(min(a_vecs_raw.shape[0], len(shp), len(bc_list))):
                    if bc_list[d_ax] == "periodic" and shp[d_ax] > 0:
                        v3 = np.zeros(3, dtype=np.float64)
                        rv = a_vecs_raw[d_ax].reshape(-1)
                        v3[: min(3, rv.size)] = float(shp[d_ax]) * rv[: min(3, rv.size)]
                        pvecs.append(v3)
            elif isinstance(meta, Mapping) and ("periodic_vectors" in meta or "lattice_vectors" in meta):
                raw_pvs = meta.get("periodic_vectors", meta.get("lattice_vectors"))
                if raw_pvs is not None:
                    for rv_i in raw_pvs:
                        v3 = np.zeros(3, dtype=np.float64)
                        rv = np.asarray(rv_i, dtype=np.float64).reshape(-1)
                        v3[: min(3, rv.size)] = rv[: min(3, rv.size)]
                        if float(np.linalg.norm(v3)) > 1.0e-12:
                            pvecs.append(v3)
            else:
                if bool(meta.get("has_periodic_wrap_multiedges", False)) or str(sp.boundary).strip().lower() in (
                    "torus",
                    "periodic",
                    "ring",
                ):
                    pvecs_unknown = True
                elif cl.num_sites >= 3 and len(cl.bonds) >= 3:
                    pos_c = np.asarray(cl.site_positions, dtype=np.float64)
                    if pos_c.ndim == 1:
                        pos_c = pos_c[:, None]
                    pos_c3 = np.zeros((cl.num_sites, 3), dtype=np.float64)
                    pos_c3[:, : min(3, pos_c.shape[1])] = pos_c[:, : min(3, pos_c.shape[1])]
                    bond_info: List[Tuple[float, float, np.ndarray]] = []
                    for u_b, v_b, j_b in cl.bonds:
                        j_norm = float(np.linalg.norm(j_b))
                        if j_norm <= 1.0e-12:
                            continue
                        dv = pos_c3[v_b] - pos_c3[u_b]
                        dist = float(np.linalg.norm(dv))
                        if dist > 1.0e-12:
                            bond_info.append((dist, j_norm, dv / dist))
                    if len(bond_info) >= 3:
                        dists = np.array([x[0] for x in bond_info], dtype=np.float64)
                        min_d = float(np.min(dists))
                        short_j = [x[1] for x in bond_info if x[0] <= 1.25 * min_d]
                        ref_j = float(np.median(short_j)) if short_j else 0.0
                        for dist, j_norm, u_hat in bond_info:
                            if dist >= 1.8 * min_d and j_norm >= 0.5 * ref_j:
                                proj = pos_c3 @ u_hat
                                span = float(np.max(proj) - np.min(proj))
                                if span > 1.0e-12 and dist >= 0.9 * span:
                                    pvecs_unknown = True
                                    break

        inst = cls.from_classical_lattice(
            cl,
            single_ion_renormalization=single_ion_renormalization,
            periodic_vectors=(pvecs if pvecs else None),
            periodic_vectors_unknown=pvecs_unknown,
        )
        if sp.family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
            from .jkgamma import CRYST_TO_CUBIC_MATRIX

            inst.lattice_to_spin_rotation = CRYST_TO_CUBIC_MATRIX.copy()
        if any(abs(float(d)) > 1.0e-15 for d in sp.Dm) and any(
            int(n) == 2 and str(b).strip().lower() == "periodic" for n, b in ((sp.l1, sp.bc_x), (sp.l2, sp.bc_y))
        ) and sp.is_frustrated_2d_spin and sp.family == "triangular_2d":
            # The two bonds between a pair of sites (+a and -a) are merged and their Dzyaloshinskii-Moriya parts cancel
            inst._odd_exchange_on_tied_images = True
        return inst

    # ------------------------------------------------------------------
    # Coherent-State Reference Energy, Molecular Field & Ground-State Relaxation
    # ------------------------------------------------------------------

    def coherent_state_energy_and_molecular_field(
        self,
        spin_dirs: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluates:
          - `e_cell_meV`: Total coherent-state energy per magnetic unit cell [`meV`].
          - `h_mol_meV`: Local molecular field `h_u^{mol} = -dE_coh / d(S_u n_u)` [`meV`], shape `(M, 3)`.
          - `torques_meV`: Torque vectors `(S_u n_u) x h_u^{mol}` [`meV`], shape `(M, 3)`.
        """
        n_arr = np.asarray(spin_dirs, dtype=np.float64).reshape(self.num_sublattices, 3)
        norms = np.linalg.norm(n_arr, axis=1, keepdims=True)
        if np.any(norms < 1.0e-12):
            raise ValueError("spin_dirs contains zero-norm vector.")
        e3 = n_arr / norms
        s_vec = self.spin_lengths[:, None] * e3  # S_u n_u

        e_total = 0.0
        grad_sn = -self.eff_field_meV.copy()  # dE / d(S_u n_u)
        e_total -= float(np.sum(self.eff_field_meV * s_vec))

        for b in self.bonds:
            su = s_vec[b.u]
            sv = s_vec[b.v]
            jsv = b.j_meV @ sv
            e_total += float(np.dot(su, jsv))
            grad_sn[b.u] += jsv
            grad_sn[b.v] += b.j_meV.T @ su

        # Coherent-state single-ion energy:
        #   <Omega(n_u)| S_u^T K_u S_u |Omega(n_u)>
        #     = S_u^2 kappa_u (n_u^T K_u n_u) + (S_u / 2) Tr(K_u)  in coherent_state mode,
        #     = S_u^2 (n_u^T K_u n_u)                               in classical_large_s mode.
        for u in range(self.num_sublattices):
            k_eff = self.onsite_K_eff_meV[u]
            su = s_vec[u]
            ksu = k_eff @ su
            e_total += float(np.dot(su, ksu))
            if self.single_ion_renormalization == "coherent_state":
                e_total += 0.5 * float(self.spin_lengths[u]) * float(np.trace(self.onsite_K_meV[u]))
            grad_sn[u] += 2.0 * ksu

        h_mol = -grad_sn
        torques = np.cross(s_vec, h_mol)
        return e_total, h_mol, torques

    def audit_stationarity(
        self,
        spin_dirs: np.ndarray,
        *,
        torque_tol_meV: float = 1.0e-7,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Verifies that `spin_dirs` is an exact classical / coherent-state equilibrium
        (`max_u ||(S_u n_u) x h_u^{mol}|| <= torque_tol_meV`). Raises `SolverRefusalError` when
        `strict=True` and non-stationary.
        """
        e_cell, h_mol, torques = self.coherent_state_energy_and_molecular_field(spin_dirs)
        t_norms = np.linalg.norm(torques, axis=1)
        max_torque = float(np.max(t_norms))
        worst_sub = int(np.argmax(t_norms))
        # Also verify spin alignment sign along molecular field (local minimum vs inverted maximum)
        n_unit = np.asarray(spin_dirs, dtype=np.float64).reshape(self.num_sublattices, 3)
        n_unit = n_unit / np.linalg.norm(n_unit, axis=1, keepdims=True)
        longitudinal = np.sum(n_unit * h_mol, axis=1)
        is_stationary = bool(max_torque <= float(torque_tol_meV))

        info = {
            "is_stationary": is_stationary,
            "max_torque_norm_meV": max_torque,
            "torque_tol_meV": float(torque_tol_meV),
            "worst_sublattice": worst_sub,
            "min_longitudinal_field_meV": float(np.min(longitudinal)),
            "coherent_energy_per_cell_meV": e_cell,
            "coherent_energy_per_spin_meV": e_cell / float(self.num_sublattices),
        }
        if strict and not is_stationary:
            msg = (
                f"Refusing LSWT expansion around non-stationary magnetic configuration on {self.label!r}: "
                f"max classical torque ||S_u x h_u^mol|| = {max_torque:.3e} meV at sublattice {worst_sub} "
                f"exceeds tolerance {torque_tol_meV:.1e} meV (linear boson term H^(1) != 0). "
                "Relax the classical reference state with find_classical_ground_state() first."
            )
            raise SolverRefusalError(
                msg,
                {
                    "solver": "lswt",
                    "eligible": False,
                    "reason": msg,
                    "stationarity_audit": info,
                    "recommended_alternatives": ["find_classical_ground_state", "classical_spin_mc", "ed"],
                },
            )
        return info

    def find_classical_ground_state(
        self,
        *,
        n_restarts: int = 16,
        seed: int = 42,
        initial_guesses: Sequence[np.ndarray] | None = None,
        torque_tol_meV: float = 1.0e-11,
    ) -> Dict[str, Any]:
        """
        Deterministically locates the global classical / coherent-state ground-state spin configuration
        `{n_u}` via multi-start microcanonical alignment + spherical `(theta_u, phi_u)` L-BFGS-B
        polishing down to `||S_u x h_u^mol|| < 10^-12 meV`.
        """
        rng = np.random.default_rng(int(seed))
        m_sub = self.num_sublattices
        candidates: List[np.ndarray] = []

        if initial_guesses is not None:
            for g in initial_guesses:
                ga = np.asarray(g, dtype=np.float64).reshape(m_sub, 3)
                gn = np.linalg.norm(ga, axis=1, keepdims=True)
                if np.all(gn > 1.0e-12):
                    candidates.append(ga / gn)

        # Deterministic structured seeds: +z, -z, field-aligned, alternating Neel, 120-deg coplanar
        ez = np.zeros((m_sub, 3), dtype=np.float64)
        ez[:, 2] = 1.0
        candidates.append(ez)
        neel = np.zeros((m_sub, 3), dtype=np.float64)
        neel[:, 2] = np.where(np.arange(m_sub) % 2 == 0, 1.0, -1.0)
        candidates.append(neel)
        if m_sub % 3 == 0:
            c120 = np.zeros((m_sub, 3), dtype=np.float64)
            for u in range(m_sub):
                ang = (2.0 * math.pi / 3.0) * float(u % 3)
                c120[u] = [math.cos(ang), 0.0, math.sin(ang)]
            candidates.append(c120)
            uud = np.zeros((m_sub, 3), dtype=np.float64)
            for u in range(m_sub):
                uud[u, 2] = 1.0 if (u % 3) < 2 else -1.0
            candidates.append(uud)

        for _ in range(max(1, int(n_restarts))):
            v = rng.normal(size=(m_sub, 3))
            v /= np.maximum(1.0e-12, np.linalg.norm(v, axis=1, keepdims=True))
            candidates.append(v)

        # dE/dn = quad @ n - lin for unit vectors n (3M components): exact Hessian for the Newton steps
        lin = (self.spin_lengths[:, None] * self.eff_field_meV).reshape(-1)
        quad = np.zeros((3 * m_sub, 3 * m_sub), dtype=np.float64)
        for b in self.bonds:
            block = float(self.spin_lengths[b.u] * self.spin_lengths[b.v]) * np.asarray(b.j_meV, dtype=np.float64)
            su, sv = slice(3 * b.u, 3 * b.u + 3), slice(3 * b.v, 3 * b.v + 3)
            quad[su, sv] += block
            quad[sv, su] += block.T
        for u in range(m_sub):
            k_u = np.asarray(self.onsite_K_eff_meV[u], dtype=np.float64)
            quad[3 * u : 3 * u + 3, 3 * u : 3 * u + 3] += float(self.spin_lengths[u]) ** 2 * (k_u + k_u.T)

        grad_scale = max(1.0e-300, float(np.max(np.abs(quad))), float(np.max(np.abs(lin))))

        def _newton(n_u: np.ndarray) -> np.ndarray:
            """
            Newton steps on the sphere. Soft directions (weak anisotropy, canting of an antiferromagnet in a field)
            have a curvature many orders below the exchange, where gradient steps stall long before the torque vanishes.
            """
            n_c = n_u.copy()
            for _ in range(60):
                grad = (quad @ n_c.reshape(-1) - lin).reshape(m_sub, 3)
                e1, e2, _, _ = _orthonormal_local_triads(n_c)
                tang = np.zeros((3 * m_sub, 2 * m_sub), dtype=np.float64)
                for u in range(m_sub):
                    tang[3 * u : 3 * u + 3, 2 * u] = e1[u]
                    tang[3 * u : 3 * u + 3, 2 * u + 1] = e2[u]
                g_t = tang.T @ grad.reshape(-1)
                if float(np.max(np.abs(g_t))) <= 1.0e-15 * grad_scale:
                    break
                hess = tang.T @ quad @ tang - np.diag(np.repeat(np.sum(n_c * grad, axis=1), 2))
                w, v = np.linalg.eigh(0.5 * (hess + hess.T))
                coef = (v.T @ g_t) / np.maximum(np.abs(w), 1.0e-12 * grad_scale)
                coef[(np.abs(w) <= 1.0e-12 * grad_scale)] = 0.0  # exact zero modes (global rotations)
                step = (tang @ (v @ coef)).reshape(m_sub, 3)
                size = float(np.max(np.linalg.norm(step, axis=1)))
                step *= min(1.0, 0.3 / max(size, 1.0e-300))
                # Energy change without cancellation of two large numbers: g.d + d.Q.d / 2 with d = new - old
                for _ls in range(12):
                    trial = n_c - step
                    trial /= np.linalg.norm(trial, axis=1, keepdims=True)
                    d = (trial - n_c).reshape(-1)
                    if float(d @ grad.reshape(-1) + 0.5 * d @ quad @ d) <= 1.0e-14 * grad_scale:
                        n_c = trial
                        break
                    step *= 0.5
                else:
                    break
                if size <= 1.0e-15:
                    break
            return n_c

        def _polish_candidate(n_init: np.ndarray) -> Tuple[float, np.ndarray, float]:
            n_cur = n_init.copy()
            # Stage 1: Sequential Gauss-Seidel local-field alignment + overrelaxation
            for it in range(180):
                _, h_mol, tq = self.coherent_state_energy_and_molecular_field(n_cur)
                if float(np.max(np.linalg.norm(tq, axis=1))) < torque_tol_meV * 0.1:
                    break
                # Update one site at a time sequentially to ensure monotone energy descent!
                for u in range(m_sub):
                    # Recompute exact local field on site u
                    h_u = self.eff_field_meV[u].copy()
                    for b in self.bonds:
                        if b.u == u:
                            h_u -= b.j_meV @ (self.spin_lengths[b.v] * n_cur[b.v])
                        elif b.v == u:
                            h_u -= b.j_meV.T @ (self.spin_lengths[b.u] * n_cur[b.u])
                    k_eff_u = self.onsite_K_eff_meV[u]
                    if float(np.max(np.abs(k_eff_u))) > 1.0e-15:
                        # Minimize S_u^2 n^T K_eff n - S_u h_u . n via projected gradient steps
                        for _ in range(6):
                            g_u = 2.0 * self.spin_lengths[u] * (k_eff_u @ n_cur[u]) - h_u
                            step_v = n_cur[u] - 0.25 * g_u / max(1.0, float(np.linalg.norm(g_u)))
                            nv = float(np.linalg.norm(step_v))
                            if nv > 1.0e-14:
                                n_cur[u] = step_v / nv
                    else:
                        hn = float(np.linalg.norm(h_u))
                        if hn > 1.0e-14:
                            n_cur[u] = h_u / hn

            # Stage 2: Pure-NumPy Riemannian Barzilai-Borwein + Armijo tangent-space optimizer on (S^2)^M
            def _e_and_rgrad(n_u: np.ndarray) -> Tuple[float, np.ndarray]:
                e_val, h_mol_v, _ = self.coherent_state_energy_and_molecular_field(n_u)
                de_dn = -self.spin_lengths[:, None] * h_mol_v
                # Project onto tangent space of S^2 at each site: g_R = (I - n n^T) (dE / dn)
                rgrad = de_dn - np.sum(de_dn * n_u, axis=1, keepdims=True) * n_u
                return e_val, rgrad

            n_opt = _newton(n_cur)
            e_cur, g_cur = _e_and_rgrad(n_opt)
            alpha_bb = 0.25 / max(1.0, float(np.max(np.linalg.norm(g_cur, axis=1))))
            for _ in range(450):
                gnorm_max = float(np.max(np.linalg.norm(g_cur, axis=1)))
                if gnorm_max < max(1.0e-13, 1.0e-14 * grad_scale):
                    break
                g_sq = float(np.sum(g_cur * g_cur))
                step = min(max(alpha_bb, 1.0e-8), 2.0)
                accepted = False
                n_next = n_opt
                e_next = e_cur
                for _ls in range(24):
                    trial = n_opt - step * g_cur
                    trial /= np.maximum(1.0e-14, np.linalg.norm(trial, axis=1, keepdims=True))
                    e_tr, _ = _e_and_rgrad(trial)
                    if e_tr <= e_cur - 1.0e-4 * step * g_sq + 1.0e-15:
                        n_next = trial
                        e_next = e_tr
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    break
                _, g_next = _e_and_rgrad(n_next)
                dn = (n_next - n_opt).reshape(-1)
                dg = (g_next - g_cur).reshape(-1)
                denom_bb = float(np.dot(dn, dg))
                if abs(denom_bb) > 1.0e-22:
                    alpha_bb = abs(float(np.dot(dn, dn)) / denom_bb)
                n_opt = n_next
                e_cur = e_next
                g_cur = g_next
            # Final sequential local polish if zero-onsite-K
            if float(np.max(np.abs(self.onsite_K_eff_meV))) <= 1.0e-15:
                for _ in range(25):
                    _, _, tq2 = self.coherent_state_energy_and_molecular_field(n_opt)
                    if float(np.max(np.linalg.norm(tq2, axis=1))) < max(1.0e-13, 1.0e-14 * grad_scale):
                        break
                    for u in range(m_sub):
                        h_u = self.eff_field_meV[u].copy()
                        for b in self.bonds:
                            if b.u == u:
                                h_u -= b.j_meV @ (self.spin_lengths[b.v] * n_opt[b.v])
                            elif b.v == u:
                                h_u -= b.j_meV.T @ (self.spin_lengths[b.u] * n_opt[b.u])
                        hn = float(np.linalg.norm(h_u))
                        if hn > 1.0e-14:
                            n_opt[u] = h_u / hn
            e_f, _, tq_f = self.coherent_state_energy_and_molecular_field(n_opt)
            max_tq = float(np.max(np.linalg.norm(tq_f, axis=1)))
            return e_f, n_opt, max_tq

        best_e = float("inf")
        best_n: np.ndarray | None = None
        best_tq = float("inf")
        for cand in candidates:
            e_c, n_c, tq_c = _polish_candidate(cand)
            if tq_c <= max(1.0e-8, torque_tol_meV * 100.0):
                if e_c < best_e - 1.0e-11 or (abs(e_c - best_e) <= 1.0e-11 and tq_c < best_tq):
                    best_e = e_c
                    best_n = n_c
                    best_tq = tq_c
            elif best_n is None or e_c < best_e:
                best_e = e_c
                best_n = n_c
                best_tq = tq_c

        assert best_n is not None
        audit = self.audit_stationarity(best_n, torque_tol_meV=max(torque_tol_meV, 1.0e-7), strict=False)
        return {
            "spin_dirs": best_n,
            "spin_vectors": self.spin_lengths[:, None] * best_n,
            "energy_per_cell_meV": best_e,
            "energy_per_spin_meV": best_e / float(m_sub),
            "max_torque_norm_meV": best_tq,
            "stationarity_audit": audit,
        }

    # ------------------------------------------------------------------
    # Nambu BdG Matrix D(q) & Colpa Para-Unitary Diagonalization
    # ------------------------------------------------------------------

    def _compile_local_bond_coefficients(
        self,
        spin_dirs: np.ndarray,
    ) -> Dict[str, Any]:
        """Precomputes local triads `(e1, e2, e3, u)` and complex bond scalars for fast `q`-grid sweeps."""
        e1, e2, e3, u_c = _orthonormal_local_triads(spin_dirs)
        u_conj = np.conj(u_c)
        m_sub = self.num_sublattices

        # Diagonal a_u^dag a_u constant part Lambda_u (q-independent!)
        diag_a = np.sum(self.eff_field_meV * e3, axis=1).astype(np.complex128)
        diag_b = np.zeros(m_sub, dtype=np.complex128)
        for u in range(m_sub):
            k_eff = self.onsite_K_eff_meV[u]
            s_u = float(self.spin_lengths[u])
            diag_a[u] += -2.0 * s_u * float(e3[u] @ k_eff @ e3[u]) + s_u * complex(u_conj[u] @ (k_eff @ u_c[u]))
            diag_b[u] += s_u * complex(u_conj[u] @ (k_eff @ u_conj[u]))

        n_b = len(self.bonds)
        b_u = np.empty(n_b, dtype=np.int64)
        b_v = np.empty(n_b, dtype=np.int64)
        b_delta = np.empty((n_b, 3), dtype=np.float64)
        hop_uv = np.empty(n_b, dtype=np.complex128)
        pair_uv = np.empty(n_b, dtype=np.complex128)
        pair_vu = np.empty(n_b, dtype=np.complex128)

        for idx, b in enumerate(self.bonds):
            u, v = b.u, b.v
            s_u, s_v = float(self.spin_lengths[u]), float(self.spin_lengths[v])
            e3_j_e3 = float(e3[u] @ b.j_meV @ e3[v])
            diag_a[u] -= s_v * e3_j_e3
            diag_a[v] -= s_u * e3_j_e3

            pref = 0.5 * math.sqrt(s_u * s_v)
            b_u[idx] = u
            b_v[idx] = v
            b_delta[idx] = b.delta_pos
            hop_uv[idx] = pref * complex(u_conj[u] @ (b.j_meV @ u_c[v]))
            pair_uv[idx] = pref * complex(u_conj[u] @ (b.j_meV @ u_conj[v]))
            pair_vu[idx] = pref * complex(u_conj[v] @ (b.j_meV.T @ u_conj[u]))

        return {
            "e1": e1,
            "e2": e2,
            "e3": e3,
            "u_c": u_c,
            "u_conj": u_conj,
            "diag_a": diag_a,
            "diag_b": diag_b,
            "b_u": b_u,
            "b_v": b_v,
            "b_delta": b_delta,
            "hop_uv": hop_uv,
            "pair_uv": pair_uv,
            "pair_vu": pair_vu,
        }

    def build_dynamical_matrix(
        self,
        q_vec: Sequence[float],
        spin_dirs: np.ndarray,
        *,
        compiled: Mapping[str, Any] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Builds the `2M x 2M` Hermitian Nambu dynamical matrix
            `D(q) = [[A(q), B(q)], [B(q)^dag, A(-q)^T]]`
        along with `A(q)` and `B(q)`.
        """
        comp = self._compile_local_bond_coefficients(spin_dirs) if compiled is None else compiled
        q3 = np.zeros(3, dtype=np.float64)
        qr = np.asarray(q_vec, dtype=np.float64).reshape(-1)
        q3[: min(3, qr.size)] = qr[: min(3, qr.size)]

        m_sub = self.num_sublattices
        a_q = np.diag(comp["diag_a"]).astype(np.complex128)
        a_mq = np.diag(comp["diag_a"]).astype(np.complex128)
        b_q = np.diag(comp["diag_b"]).astype(np.complex128)

        if comp["b_u"].size > 0:
            phases = np.exp(1.0j * (comp["b_delta"] @ q3))
            phases_conj = np.conj(phases)
            b_u = comp["b_u"]
            b_v = comp["b_v"]
            hop = comp["hop_uv"]
            hop_c = np.conj(hop)
            p_uv = comp["pair_uv"]
            p_vu = comp["pair_vu"]

            np.add.at(a_q, (b_u, b_v), hop * phases)
            np.add.at(a_q, (b_v, b_u), hop_c * phases_conj)

            # At -q, exp(+i (-q) . delta) = phases_conj
            np.add.at(a_mq, (b_u, b_v), hop * phases_conj)
            np.add.at(a_mq, (b_v, b_u), hop_c * phases)

            np.add.at(b_q, (b_u, b_v), p_uv * phases)
            np.add.at(b_q, (b_v, b_u), p_vu * phases_conj)

        # Enforce exact numerical Hermiticity of D(q)
        a_q = 0.5 * (a_q + a_q.conj().T)
        a_mq = 0.5 * (a_mq + a_mq.conj().T)
        d_mat = np.block(
            [
                [a_q, b_q],
                [b_q.conj().T, a_mq.T],
            ]
        )
        d_mat = 0.5 * (d_mat + d_mat.conj().T)
        return d_mat, a_q, b_q

    @staticmethod
    def colpa_diagonalize(
        d_mat: np.ndarray,
        *,
        goldstone_reg_meV: float = 1.0e-11,
        instability_tol_meV: float = 1.0e-7,
    ) -> Dict[str, Any]:
        """
        Colpa `J`-orthogonal para-unitary Bogoliubov diagonalization of `2M x 2M` Hermitian `D(q)`:
            `T^dag D T = diag(omega_+(q), omega_-(q))`,   `T Sigma_z T^dag = Sigma_z`.
        Audits positive-semi-definiteness of `D(q)` and non-Hermitian eigenvalues of `Sigma_z D(q)`.
        """
        two_m = d_mat.shape[0]
        if two_m % 2 != 0 or d_mat.shape != (two_m, two_m):
            raise ValueError(f"D(q) must be 2M x 2M square, got {d_mat.shape}")
        m_sub = two_m // 2
        sigma_z = np.diag(np.concatenate([np.ones(m_sub), -np.ones(m_sub)]))

        d_herm = 0.5 * (d_mat + d_mat.conj().T)
        d_eigs = np.linalg.eigvalsh(d_herm)
        min_d_eig = float(d_eigs[0])
        scale = max(1.0, float(np.max(np.abs(d_eigs))))

        # Direct spectrum of Sigma_z D(q) for exact Goldstone zero-mode & instability detection
        dyn_eigs = np.linalg.eigvals(sigma_z @ d_herm)
        max_imag = float(np.max(np.abs(np.imag(dyn_eigs))))

        dynamically_stable = bool(min_d_eig >= -instability_tol_meV * scale and max_imag <= 1.0e-5 * math.sqrt(scale))

        # Apply minimal positive shift ONLY when needed at Goldstone / flat zero modes
        shift = 0.0
        reg_floor = float(goldstone_reg_meV) * scale
        if min_d_eig <= reg_floor:
            if min_d_eig >= -instability_tol_meV * scale:
                shift = reg_floor - min_d_eig
            else:
                # Unstable configuration: return unstable diagnostic without fabricating valid T(q)
                pos_real = np.sort(np.maximum(0.0, np.real(dyn_eigs)))[-m_sub:]
                return {
                    "dynamically_stable": False,
                    "omega_plus_meV": pos_real,
                    "omega_minus_meV": pos_real,
                    "T_paraunitary": None,
                    "min_D_eigenvalue_meV": min_d_eig,
                    "max_imag_frequency_meV": max_imag,
                    "paraunitary_residual": float("nan"),
                    "diagonalization_residual": float("nan"),
                    "goldstone_shift_applied_meV": 0.0,
                }

        d_work = d_herm + shift * np.eye(two_m, dtype=np.complex128) if shift > 0.0 else d_herm
        try:
            l_chol = np.linalg.cholesky(d_work)
        except np.linalg.LinAlgError:
            shift = max(shift, 10.0 * reg_floor - min_d_eig)
            d_work = d_herm + shift * np.eye(two_m, dtype=np.complex128)
            l_chol = np.linalg.cholesky(d_work)

        # D_work = L L^dag = K^dag K  with  K = L^dag
        k_up = l_chol.conj().T
        w_herm = k_up @ sigma_z @ k_up.conj().T
        w_herm = 0.5 * (w_herm + w_herm.conj().T)
        w_vals, q_unit = np.linalg.eigh(w_herm)

        # First M must be negative, last M must be positive; reorder: [positive ascending, negative descending]
        pos_idx = np.argsort(w_vals)[m_sub:]  # M positive eigenvalues in ascending order
        neg_idx = np.argsort(w_vals)[:m_sub][::-1]  # M negative eigenvalues ordered -w_1 >= -w_2 ... -> |w| ascending
        perm = np.concatenate([pos_idx, neg_idx])

        lam_ord = w_vals[perm]
        q_ord = q_unit[:, perm]
        abs_lam = np.maximum(1.0e-18, np.abs(lam_ord))

        # Solve K T = Q |Lambda|^{1/2}
        rhs = q_ord * np.sqrt(abs_lam)[None, :]
        t_mat = np.linalg.solve(k_up, rhs)

        omega_plus = abs_lam[:m_sub].copy()
        omega_minus = abs_lam[m_sub:].copy()
        if shift > 0.0:
            # Recover exact unshifted physical frequencies from Sigma_z D(q) (eliminating O(shift) bias on gapped branches!)
            dyn_sorted = np.sort(np.real(dyn_eigs))
            zero_cut = 1.0e-7 * math.sqrt(scale)
            omega_plus = np.where(dyn_sorted[m_sub:] <= zero_cut, 0.0, dyn_sorted[m_sub:])
            omega_minus_raw = -dyn_sorted[:m_sub][::-1]
            omega_minus = np.where(omega_minus_raw <= zero_cut, 0.0, omega_minus_raw)

        para_res = float(np.max(np.abs(t_mat @ sigma_z @ t_mat.conj().T - sigma_z)))
        diag_target = np.diag(abs_lam)
        diag_res = float(np.max(np.abs(t_mat.conj().T @ d_work @ t_mat - diag_target)))

        return {
            "dynamically_stable": dynamically_stable,
            "omega_plus_meV": omega_plus,
            "omega_minus_meV": omega_minus,
            "T_paraunitary": t_mat,
            "min_D_eigenvalue_meV": min_d_eig,
            "max_imag_frequency_meV": max_imag,
            "paraunitary_residual": para_res,
            "diagonalization_residual": diag_res,
            "goldstone_shift_applied_meV": shift,
        }

    # ------------------------------------------------------------------
    # Full Band Dispersion, Zero-Point Energy, INS S(q, w) & ESR / AFMR
    # ------------------------------------------------------------------

    def solve_spectrum(
        self,
        q_points: np.ndarray | Sequence[Sequence[float]],
        spin_dirs: np.ndarray | None = None,
        *,
        temperature_K: float = 0.0,
        broadening_fwhm_meV: float = 0.15,
        omega_grid_meV: np.ndarray | None = None,
        torque_tol_meV: float = 1.0e-7,
        strict_stationarity: bool = True,
        goldstone_cutoff_meV: float = 1.0e-5,
    ) -> Dict[str, Any]:
        """
        Evaluates LSWT magnon dispersions `omega_nu(q)`, one-magnon `3 x 3` spin and magnetic-moment
        structure factor weights, unpolarized INS intensity `I_{INS}(q, omega)`, quantum zero-point
        energy, and `1/S` spin contraction across `q_points`.

        Note: `zero_point_energy_shift_*`, `lswt_ground_energy_*`, and `ordered_spin_length_*` are
        computed as arithmetic averages over the supplied `q_points`. Passing a 1D high-symmetry
        dispersion path (especially one containing gapless Goldstone points) will bias those
        Brillouin-zone integrals; use `compute_brillouin_zone_ground_state` on a uniform shifted
        BZ mesh for accurate ground-state energy and ordered-moment estimates.
        """
        t0 = time.perf_counter()
        if spin_dirs is None:
            gs_cl = self.find_classical_ground_state()
            n_dirs = gs_cl["spin_dirs"]
        else:
            n_dirs = np.asarray(spin_dirs, dtype=np.float64).reshape(self.num_sublattices, 3)

        stat = self.audit_stationarity(n_dirs, torque_tol_meV=torque_tol_meV, strict=strict_stationarity)
        comp = self._compile_local_bond_coefficients(n_dirs)

        q_arr = np.asarray(q_points, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)
        n_q = q_arr.shape[0]
        q3_arr = np.zeros((n_q, 3), dtype=np.float64)
        q3_arr[:, : min(3, q_arr.shape[1])] = q_arr[:, : min(3, q_arr.shape[1])]

        m_sub = self.num_sublattices
        omegas = np.zeros((n_q, m_sub), dtype=np.float64)
        omegas_minus = np.zeros((n_q, m_sub), dtype=np.float64)
        trace_a_arr = np.zeros(n_q, dtype=np.float64)
        # Mode tensor weights W^{(+)}_{q, nu, alpha, beta} (creation) & W^{(-)}_{q, nu, alpha, beta} (annihilation)
        spin_weights_plus = np.zeros((n_q, m_sub, 3, 3), dtype=np.complex128)
        spin_weights_minus = np.zeros((n_q, m_sub, 3, 3), dtype=np.complex128)
        moment_weights_plus = np.zeros((n_q, m_sub, 3, 3), dtype=np.complex128)
        moment_weights_minus = np.zeros((n_q, m_sub, 3, 3), dtype=np.complex128)
        ins_mode_weights = np.zeros((n_q, m_sub), dtype=np.float64)
        ins_mode_weights_minus = np.zeros((n_q, m_sub), dtype=np.float64)

        delta_s_t0 = np.zeros(m_sub, dtype=np.float64)
        delta_s_thermal = np.zeros(m_sub, dtype=np.float64)
        max_para_res = 0.0
        max_diag_res = 0.0
        min_d_eig_all = float("inf")
        max_imag_all = 0.0
        unstable_q_indices: List[int] = []
        n_goldstone_q = 0

        sqrt_s = np.sqrt(self.spin_lengths)
        u_c = comp["u_c"]  # (M, 3)
        u_conj = comp["u_conj"]  # (M, 3)
        pref_w = 1.0 / math.sqrt(2.0 * float(m_sub))
        beta = float("inf") if float(temperature_K) <= 0.0 else 1.0 / (KB_MEV_PER_K * float(temperature_K))

        for iq in range(n_q):
            qv = q3_arr[iq]
            d_mat, a_q, _ = self.build_dynamical_matrix(qv, n_dirs, compiled=comp)
            trace_a_arr[iq] = float(np.real(np.trace(a_q)))
            col = self.colpa_diagonalize(d_mat)
            omegas[iq] = col["omega_plus_meV"]
            omegas_minus[iq] = col["omega_minus_meV"]
            min_d_eig_all = min(min_d_eig_all, col["min_D_eigenvalue_meV"])
            max_imag_all = max(max_imag_all, col["max_imag_frequency_meV"])

            if not col["dynamically_stable"]:
                unstable_q_indices.append(iq)
                continue

            max_para_res = max(max_para_res, col["paraunitary_residual"])
            max_diag_res = max(max_diag_res, col["diagonalization_residual"])
            if np.any(col["omega_plus_meV"] <= goldstone_cutoff_meV):
                n_goldstone_q += 1

            t_mat = col["T_paraunitary"]
            u_blk = t_mat[:m_sub, :m_sub]
            v_blk = t_mat[:m_sub, m_sub:]
            vt_blk = t_mat[m_sub:, :m_sub]
            ut_blk = t_mat[m_sub:, m_sub:]

            # Quantum T=0 and finite-T sublattice spin contraction <a_{q,u}^dag a_{q,u}>
            v_abs2 = np.abs(v_blk) ** 2
            u_abs2 = np.abs(u_blk) ** 2
            delta_s_t0 += np.sum(v_abs2, axis=1)

            nb_plus = np.zeros(m_sub, dtype=np.float64)
            nb_minus = np.zeros(m_sub, dtype=np.float64)
            if math.isfinite(beta):
                for nu in range(m_sub):
                    wp = col["omega_plus_meV"][nu]
                    wm = col["omega_minus_meV"][nu]
                    if wp > goldstone_cutoff_meV:
                        nb_plus[nu] = 1.0 / math.expm1(min(700.0, beta * wp))
                    if wm > goldstone_cutoff_meV:
                        nb_minus[nu] = 1.0 / math.expm1(min(700.0, beta * wm))
            delta_s_thermal += u_abs2 @ nb_plus + v_abs2 @ (1.0 + nb_minus)

            # Transverse dipole projector P_perp(q) = I - q_hat q_hat^T
            qn = float(np.linalg.norm(qv))
            if qn > 1.0e-12:
                qh = self.lattice_to_spin_rotation @ (qv / qn)
                p_perp = np.eye(3, dtype=np.float64) - np.outer(qh, qh)
            else:
                p_perp = np.eye(3, dtype=np.float64)

            for nu in range(m_sub):
                # Spin amplitude W^{(+/-)}_{nu}(q) & magnetic-moment amplitude M^{(+/-)}_{nu}(q) [mu_B]
                amp_s_plus = np.zeros(3, dtype=np.complex128)
                amp_s_minus = np.zeros(3, dtype=np.complex128)
                amp_m_plus = np.zeros(3, dtype=np.complex128)
                amp_m_minus = np.zeros(3, dtype=np.complex128)
                for mu in range(m_sub):
                    c_plus_vec = sqrt_s[mu] * (u_c[mu] * u_blk[mu, nu] + u_conj[mu] * vt_blk[mu, nu])
                    c_minus_vec = sqrt_s[mu] * (u_c[mu] * v_blk[mu, nu] + u_conj[mu] * ut_blk[mu, nu])
                    amp_s_plus += c_plus_vec
                    amp_s_minus += c_minus_vec
                    amp_m_plus += self.g_tensors[mu] @ c_plus_vec
                    amp_m_minus += self.g_tensors[mu] @ c_minus_vec
                amp_s_plus *= pref_w
                amp_s_minus *= pref_w
                amp_m_plus *= pref_w
                amp_m_minus *= pref_w

                w_sp_p = np.outer(amp_s_plus, np.conj(amp_s_plus))
                w_sp_m = np.outer(amp_s_minus, np.conj(amp_s_minus))
                w_mm_p = np.outer(amp_m_plus, np.conj(amp_m_plus))
                w_mm_m = np.outer(amp_m_minus, np.conj(amp_m_minus))

                bose_create = 1.0 + nb_plus[nu]
                spin_weights_plus[iq, nu] = bose_create * w_sp_p
                spin_weights_minus[iq, nu] = nb_minus[nu] * w_sp_m
                moment_weights_plus[iq, nu] = bose_create * w_mm_p
                moment_weights_minus[iq, nu] = nb_minus[nu] * w_mm_m
                ins_mode_weights[iq, nu] = float(np.real(np.sum(p_perp * (bose_create * w_mm_p))))
                ins_mode_weights_minus[iq, nu] = float(np.real(np.sum(p_perp * (nb_minus[nu] * w_mm_m))))

        delta_s_t0 /= float(n_q)
        delta_s_thermal /= float(n_q)

        # Quantum zero-point energy shift per magnetic cell & per spin (averaged over q_points)
        e_coh_cell = float(stat["coherent_energy_per_cell_meV"])
        if len(unstable_q_indices) == 0:
            zpe_cell = 0.5 * float(np.mean(np.sum(omegas, axis=1) - trace_a_arr))
            if self.single_ion_renormalization == "classical_large_s":
                # (S / 2) (Tr K - n.K.n): same order in 1/S as the magnon zero-point energy. In coherent_state mode the
                # reference energy already contains it.
                for u in range(m_sub):
                    k_u = self.onsite_K_meV[u]
                    zpe_cell += 0.5 * float(self.spin_lengths[u]) * float(np.trace(k_u) - n_dirs[u] @ k_u @ n_dirs[u])
        else:
            zpe_cell = float("nan")
        e_lswt_cell = e_coh_cell + zpe_cell

        ordered_moment_t0 = self.spin_lengths - delta_s_t0
        ordered_moment_T = self.spin_lengths - delta_s_thermal
        spin_contraction_ratio = delta_s_t0 / self.spin_lengths
        one_over_s_valid = bool(np.all(delta_s_t0 < self.spin_lengths))

        warnings: List[str] = []
        if getattr(self, "_periodic_vectors_unknown", False) and n_q > 0:
            if float(np.max(np.abs(q3_arr))) > 1.0e-12:
                warnings.append(
                    "Periodic supercell vectors are unknown for this custom lattice; "
                    "off-mesh momenta may suffer from periodic-wrap bond displacement aliasing. "
                    "Construct via CrystalSpinGraph.from_unit_cell or supply metadata['periodic_vectors']."
                )
        if self._odd_exchange_on_tied_images and float(np.max(np.abs(q3_arr))) > 1.0e-12:
            warnings.append(
                "This torus is so small (L = 2) that a bond and its periodic image have the same length: the "
                "Dzyaloshinskii-Moriya part of the exchange cancels at momenta off the cluster mesh. Use L >= 3."
            )
        if len(unstable_q_indices) > 0:
            warnings.append(
                f"Dynamical magnon instability detected at {len(unstable_q_indices)}/{n_q} q-points "
                f"(min eig(D) = {min_d_eig_all:.3e} meV, max Im(omega) = {max_imag_all:.3e} meV): "
                "reference magnetic state is a saddle point or outside its stability phase."
            )
        if not one_over_s_valid:
            warnings.append(
                f"1/S quantum spin contraction Delta S >= S detected (max Delta S / S = "
                f"{float(np.max(spin_contraction_ratio)):.3f}): long-range magnetic order is melted "
                "by quantum fluctuations (1D Luttinger / Haldane or quantum spin liquid regime)."
            )
        if float(temperature_K) > 0.0 and n_goldstone_q > 0:
            warnings.append(
                f"Finite-T Bose occupation evaluated with Goldstone infrared cutoff "
                f"{goldstone_cutoff_meV:.1e} meV across {n_goldstone_q} gapless q-points "
                "(recall Mermin-Wagner theorem in 1D/2D continuous-symmetry magnets at T > 0)."
            )

        # Optional broadened S(q, omega) & I_INS(q, omega) map on omega_grid_meV
        sqw_trace_map: np.ndarray | None = None
        ins_map: np.ndarray | None = None
        if omega_grid_meV is None:
            w_max = max(1.0, float(np.max(omegas)) * 1.2)
            w_grid = np.linspace(0.0, w_max, 160, dtype=np.float64)
        else:
            w_grid = np.asarray(omega_grid_meV, dtype=np.float64).reshape(-1)

        sigma_g = max(1.0e-5, float(broadening_fwhm_meV) / (2.0 * math.sqrt(2.0 * math.log(2.0))))
        norm_g = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_g)
        sqw_trace_map = np.zeros((n_q, w_grid.size), dtype=np.float64)
        ins_map = np.zeros((n_q, w_grid.size), dtype=np.float64)
        if len(unstable_q_indices) == 0:
            tr_plus = np.real(np.trace(spin_weights_plus, axis1=2, axis2=3))  # (n_q, M)
            tr_minus = np.real(np.trace(spin_weights_minus, axis1=2, axis2=3))
            for nu in range(m_sub):
                diff_p = w_grid[None, :] - omegas[:, nu : nu + 1]
                gauss_p = norm_g * np.exp(-0.5 * (diff_p / sigma_g) ** 2)
                sqw_trace_map += tr_plus[:, nu : nu + 1] * gauss_p
                ins_map += ins_mode_weights[:, nu : nu + 1] * gauss_p
                if float(temperature_K) > 0.0:
                    diff_m = w_grid[None, :] + omegas_minus[:, nu : nu + 1]
                    gauss_m = norm_g * np.exp(-0.5 * (diff_m / sigma_g) ** 2)
                    sqw_trace_map += tr_minus[:, nu : nu + 1] * gauss_m
                    ins_map += ins_mode_weights_minus[:, nu : nu + 1] * gauss_m

        return {
            "label": self.label,
            "num_sublattices": m_sub,
            "spin_lengths": self.spin_lengths.tolist(),
            "spin_dirs": n_dirs.tolist(),
            "single_ion_renormalization": self.single_ion_renormalization,
            "stationarity_audit": stat,
            "dynamically_stable": len(unstable_q_indices) == 0,
            "unstable_q_indices": unstable_q_indices,
            "min_D_eigenvalue_meV": min_d_eig_all,
            "max_imag_frequency_meV": max_imag_all,
            "max_paraunitary_residual": max_para_res,
            "max_diagonalization_residual": max_diag_res,
            "q_points": q3_arr.tolist(),
            "omegas_meV": omegas.tolist(),
            "omegas_minus_meV": omegas_minus.tolist(),
            "omegas_GHz": (omegas * MEV_TO_GHZ).tolist(),
            "classical_coherent_energy_per_cell_meV": e_coh_cell,
            "classical_coherent_energy_per_spin_meV": e_coh_cell / float(m_sub),
            "zero_point_energy_shift_per_cell_meV": zpe_cell,
            "zero_point_energy_shift_per_spin_meV": zpe_cell / float(m_sub),
            "lswt_ground_energy_per_cell_meV": e_lswt_cell,
            "lswt_ground_energy_per_spin_meV": e_lswt_cell / float(m_sub),
            "spin_contraction_delta_S_t0": delta_s_t0.tolist(),
            "spin_contraction_delta_S_T": delta_s_thermal.tolist(),
            "ordered_spin_length_t0": ordered_moment_t0.tolist(),
            "ordered_spin_length_T": ordered_moment_T.tolist(),
            "one_over_s_order_valid": one_over_s_valid,
            "spin_structure_weights_plus": spin_weights_plus,
            "spin_structure_weights_minus": spin_weights_minus,
            "moment_structure_weights_plus_muB2": moment_weights_plus,
            "moment_structure_weights_minus_muB2": moment_weights_minus,
            "ins_unpolarized_mode_weights_muB2": ins_mode_weights.tolist(),
            "omega_grid_meV": w_grid.tolist(),
            "sqw_spin_trace_meV_inv": sqw_trace_map.tolist(),
            "ins_intensity_muB2_per_meV": ins_map.tolist(),
            "warnings": warnings,
            "elapsed_s": time.perf_counter() - t0,
        }

    def compute_brillouin_zone_ground_state(
        self,
        spin_dirs: np.ndarray | None = None,
        *,
        n_grid: int = 36,
        shift: float = 0.5,
        temperature_K: float = 0.0,
        torque_tol_meV: float = 1.0e-7,
        strict_stationarity: bool = True,
        goldstone_cutoff_meV: float = 1.0e-5,
    ) -> Dict[str, Any]:
        """
        Computes accurate Brillouin-zone-averaged LSWT ground-state energy, zero-point energy shift,
        and `1/S` ordered magnetic moment on a uniform shifted Monkhorst-Pack mesh (default `shift=0.5`,
        avoiding gapless Goldstone singularities at high-symmetry points).
        """
        if self.lattice_vectors is None or self.lattice_vectors.shape[0] == 0:
            raise ValueError(
                "compute_brillouin_zone_ground_state requires lattice_vectors to define the Brillouin zone."
            )
        ng = max(2, int(n_grid))
        a_mat = np.asarray(self.lattice_vectors, dtype=np.float64)  # (D, 3)
        dim = int(a_mat.shape[0])
        # Reciprocal basis B (D, 3) satisfying A @ B.T = 2*pi * I_D
        gram = a_mat @ a_mat.T
        b_mat = 2.0 * math.pi * np.linalg.solve(gram, a_mat)
        frac_1d = (np.arange(ng, dtype=np.float64) + float(shift)) / float(ng)
        grids = np.meshgrid(*([frac_1d] * dim), indexing="ij")
        frac_pts = np.stack([g.reshape(-1) for g in grids], axis=1)  # (ng**dim, D)
        q_mesh = frac_pts @ b_mat  # (ng**dim, 3)

        spec = self.solve_spectrum(
            q_mesh,
            spin_dirs=spin_dirs,
            temperature_K=temperature_K,
            torque_tol_meV=torque_tol_meV,
            strict_stationarity=strict_stationarity,
            goldstone_cutoff_meV=goldstone_cutoff_meV,
        )
        omegas = np.asarray(spec["omegas_meV"], dtype=np.float64)
        bw = float(np.max(omegas)) if omegas.size > 0 else 0.0
        branch_max = np.max(omegas, axis=0) if omegas.size > 0 else np.zeros(self.num_sublattices)
        has_flat_zero_band = bool(bw > 1.0e-9 and np.any(branch_max <= 1.0e-5 * bw))
        ord_t0 = np.asarray(spec["ordered_spin_length_t0"], dtype=np.float64)
        ord_mean: float | None = None if has_flat_zero_band else float(np.mean(ord_t0))
        return {
            "n_grid": ng,
            "shift": float(shift),
            "num_q_points": int(q_mesh.shape[0]),
            "classical_coherent_energy_per_spin_meV": spec["classical_coherent_energy_per_spin_meV"],
            "zero_point_energy_shift_per_spin_meV": spec["zero_point_energy_shift_per_spin_meV"],
            "lswt_ground_energy_per_spin_meV": spec["lswt_ground_energy_per_spin_meV"],
            "ordered_spin_length_t0": None if has_flat_zero_band else spec["ordered_spin_length_t0"],
            "ordered_spin_length_t0_mean": ord_mean,
            "has_flat_zero_band": has_flat_zero_band,
            "one_over_s_order_valid": (False if has_flat_zero_band else spec["one_over_s_order_valid"]),
            "dynamically_stable": spec["dynamically_stable"],
            "warnings": spec["warnings"],
        }

    def solve_esr_afmr_modes(
        self,
        spin_dirs: np.ndarray | None = None,
        *,
        rf_polarization: Sequence[float] = (1.0, 0.0, 0.0),
        torque_tol_meV: float = 1.0e-7,
    ) -> Dict[str, Any]:
        """
        Computes `q = 0` uniform magnetic resonance (ESR / FMR / AFMR) frequencies (`meV` & `GHz`)
        and microwave magnetic-dipole absorption weights `|<nu, q=0| B_rf . M(q=0) |0>|^2` [`mu_B^2`].
        """
        rf = np.asarray(rf_polarization, dtype=np.complex128).reshape(3)
        rf_norm = float(np.linalg.norm(rf))
        if rf_norm < 1.0e-14:
            raise ValueError("rf_polarization must be non-zero.")
        rf_hat = rf / rf_norm

        spec = self.solve_spectrum(
            [[0.0, 0.0, 0.0]],
            spin_dirs=spin_dirs,
            temperature_K=0.0,
            torque_tol_meV=torque_tol_meV,
        )
        m_w = spec["moment_structure_weights_plus_muB2"][0]  # (M, 3, 3)
        w_mev = spec["omegas_meV"][0]
        w_ghz = spec["omegas_GHz"][0]
        modes: List[Dict[str, Any]] = []
        for nu in range(self.num_sublattices):
            intensity = max(0.0, float(np.real(np.conj(rf_hat) @ m_w[nu] @ rf_hat)))
            tr_mm = max(0.0, float(np.real(np.trace(m_w[nu]))))
            f_mev = float(w_mev[nu])
            power_wt = f_mev * intensity
            modes.append(
                {
                    "branch": nu,
                    "frequency_meV": f_mev,
                    "frequency_GHz": float(w_ghz[nu]),
                    "rf_polarized_intensity_muB2": intensity,
                    "microwave_absorption_weight_meV_muB2": power_wt,
                    "total_magnetic_dipole_weight_muB2": tr_mm,
                    "is_esr_active": bool(f_mev > 1.0e-5 and power_wt > 1.0e-6),
                }
            )
        return {
            "label": self.label,
            "dynamically_stable": spec["dynamically_stable"],
            "modes": modes,
            "active_modes": [m for m in modes if m["is_esr_active"]],
            "stationarity_audit": spec["stationarity_audit"],
            "warnings": spec["warnings"],
        }


# ============================================================================
# Periodic Thermodynamic-Limit Magnetic Crystal Builders & Order-by-Disorder
# ============================================================================


def build_square_neel_crystal_lswt(
    *,
    J_meV: float = 1.0,
    Jz_meV: float | None = None,
    field_z_meV: float = 0.0,
    spin_s: float = 0.5,
) -> Tuple[LinearSpinWaveModel, np.ndarray]:
    """
    2-sublattice (`A = (0,0)`, `B = (1,0)`) thermodynamic-limit 2D Square Lattice Heisenberg / XXZ
    Antiferromagnet (or Canted Antiferromagnet in axial field `field_z_meV = g mu_B B_z >= 0`).
    """
    j_xy = float(J_meV)
    j_z = float(J_meV if Jz_meV is None else Jz_meV)
    j_mat = np.diag([j_xy, j_xy, j_z]).astype(np.float64)
    # Magnetic unit cell vectors: a1 = (1, 1, 0), a2 = (1, -1, 0); 4 NN bonds from A=(0,0) to B at (+-1, 0), (0, +-1)
    bonds = [
        CrystalBond(0, 1, np.array([1.0, 0.0, 0.0]), j_mat),
        CrystalBond(0, 1, np.array([-1.0, 0.0, 0.0]), j_mat),
        CrystalBond(0, 1, np.array([0.0, 1.0, 0.0]), j_mat),
        CrystalBond(0, 1, np.array([0.0, -1.0, 0.0]), j_mat),
    ]
    mod = LinearSpinWaveModel(
        num_sublattices=2,
        bonds=bonds,
        spin_lengths=spin_s,
        sublattice_positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        lattice_vectors=np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]),
        eff_field_meV=(0.0, 0.0, float(field_z_meV)),
        label="square_2d_afm_crystal",
    )
    # Exact classical ground-state selection across canted/spin-flop, axial Neel, polarized, and in-plane Neel candidates
    h_sat = 4.0 * float(spin_s) * (j_xy + j_z)
    h_val = float(field_z_meV)
    sgn = 1.0 if h_val >= 0.0 else -1.0
    cands: List[np.ndarray] = []
    if h_sat > 0.0 and abs(h_val) < h_sat:
        cos_t = h_val / h_sat
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        cands.append(np.array([[+sin_t, 0.0, cos_t], [-sin_t, 0.0, cos_t]], dtype=np.float64))
    cands.append(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64))
    cands.append(np.array([[0.0, 0.0, sgn], [0.0, 0.0, sgn]], dtype=np.float64))
    cands.append(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64))
    n_dirs = cands[0]
    best_e = float(mod.coherent_state_energy_and_molecular_field(n_dirs)[0])
    for cand in cands[1:]:
        e_c = float(mod.coherent_state_energy_and_molecular_field(cand)[0])
        if e_c < best_e - 1.0e-13:
            best_e = e_c
            n_dirs = cand
    return mod, n_dirs


def build_triangular_3sublattice_crystal_lswt(
    *,
    J_meV: float = 1.0,
    Jz_meV: float | None = None,
    field_z_meV: float = 0.0,
    spin_s: float = 0.5,
    state: Literal["uud", "Y", "V", "120", "polarized", "auto"] = "auto",
) -> Tuple[LinearSpinWaveModel, np.ndarray]:
    r"""
    3-sublattice (`\sqrt{3} \times \sqrt{3}` magnetic unit cell `A, B, C`) thermodynamic-limit 2D
    Triangular Lattice XXZ Antiferromagnet (`H = \sum_{<ij>} [J (S_i^x S_j^x + S_i^y S_j^y) + J_z S_i^z S_j^z] - h \sum_i S_i^z`).

    Supports exact classical stationary states across the coplanar manifold:
      - `"120"`: Zero-field 120-degree coplanar order (`h = 0`, `J_z <= J`).
      - `"Y"`: Low-field `0 <= h <= 3 J_z S` coplanar `Y` state (one spin along `-z`, two canted
        symmetrically with `\cos\theta = (3 J_z S + h) / [3 (J + J_z) S]`, verified via
        `audit_stationarity` to `< 10^-14`).
      - `"uud"`: Exact collinear `1/3` plateau state `(0, 0, +1), (0, 0, +1), (0, 0, -1)` (classically
        degenerate with `"Y"` and `"V"` at `h = 3 J S` when `J_z = J`, and stabilized over finite
        `[h_c1, h_c2]` by quantum zero-point energy `Delta E_ZPE`!).
      - `"V"`: High-field `3 J S <= h <= (3 J + 6 J_z) S` coplanar `V` state (two parallel spins + one canted).
    """
    j_xy = float(J_meV)
    j_z = float(J_meV if Jz_meV is None else Jz_meV)
    s_val = float(spin_s)
    h_val = float(field_z_meV)
    j_mat = np.diag([j_xy, j_xy, j_z]).astype(np.float64)

    # Primitive triangular vectors e1 = (1, 0), e2 = (1/2, sqrt(3)/2), e3 = (-1/2, sqrt(3)/2)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0])
    e3 = np.array([-0.5, 0.5 * math.sqrt(3.0), 0.0])
    # 3-sublattice sqrt(3) x sqrt(3) coloring c(m * e1 + n * e2) = (m - n) mod 3:
    # From sublattice u to sublattice (u + 1) mod 3 along {+e1, -e2, +e3} (3 bonds/spin).
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            e1,
            2.0 * e1,
        ],
        dtype=np.float64,
    )
    bonds: List[CrystalBond] = []
    nn_plus1 = [e1, -e2, e3]
    for u in range(3):
        v = (u + 1) % 3
        for d_vec in nn_plus1:
            bonds.append(CrystalBond(u, v, d_vec.copy(), j_mat))

    # sqrt(3) x sqrt(3) Bravais vectors: A1 = e1 + e2 = (3/2, sqrt(3)/2), A2 = -e1 + 2 e2 = (0, sqrt(3))
    lat_vecs = np.array(
        [
            [1.5, 0.5 * math.sqrt(3.0), 0.0],
            [0.0, math.sqrt(3.0), 0.0],
        ],
        dtype=np.float64,
    )
    mod = LinearSpinWaveModel(
        num_sublattices=3,
        bonds=bonds,
        spin_lengths=s_val,
        sublattice_positions=pos,
        lattice_vectors=lat_vecs,
        eff_field_meV=(0.0, 0.0, h_val),
        label="triangular_3sublattice_crystal",
    )

    h_uud_center = 3.0 * j_z * s_val
    h_sat = 3.0 * (j_xy + 2.0 * j_z) * s_val
    st = state
    if st == "auto":
        if h_val >= h_sat - 1.0e-12:
            st = "polarized"
        elif abs(h_val) <= 1.0e-12 and j_z <= j_xy + 1.0e-12:
            st = "120"
        elif j_z < j_xy - 1.0e-12:
            st = "umbrella"  # easy plane: lower than Y and V in any field
        elif h_val < h_uud_center:
            st = "Y"
        elif abs(h_val - h_uud_center) <= 1.0e-12 or j_z > j_xy:
            res_gs = mod.find_classical_ground_state(seed=42, n_restarts=12)
            return mod, res_gs["spin_dirs"]
        else:
            st = "V"

    if st == "polarized":
        n_dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    elif st == "uud":
        n_dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    elif st == "umbrella":
        # E / (3 S^2) = -(3/2) J sin^2 t + 3 J_z cos^2 t - h cos t / S
        cos_u = min(1.0, h_val / (3.0 * s_val * (j_xy + 2.0 * j_z)))
        sin_u = math.sqrt(max(0.0, 1.0 - cos_u * cos_u))
        n_dirs = np.array(
            [[sin_u * math.cos(x), sin_u * math.sin(x), cos_u] for x in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)]
        )
    elif st == "120":
        n_dirs = np.array(
            [
                [0.0, 0.0, -1.0],
                [+0.5 * math.sqrt(3.0), 0.0, 0.5],
                [-0.5 * math.sqrt(3.0), 0.0, 0.5],
            ],
            dtype=np.float64,
        )
    elif st == "Y":
        # Sublattice C = (0, 0, -1), A = (+sin th, 0, cos th), B = (-sin th, 0, cos th)
        # Energy per spin: E/3 = S^2 [-J sin^2 th + J_z (cos^2 th - 2 cos th)] - (h S / 3)(2 cos th - 1)
        # d(E/3)/d(cos th) = 0 => 2 S^2 (J + J_z) cos th - 2 S^2 J_z - (2/3) h S = 0
        # => cos th = (3 J_z S + h) / [3 (J + J_z) S]!
        denom = 3.0 * (j_xy + j_z) * s_val
        cos_t = np.clip((3.0 * j_z * s_val + h_val) / max(1.0e-15, denom), -1.0, 1.0)
        sin_t = math.sqrt(max(0.0, 1.0 - float(cos_t) ** 2))
        n_dirs = np.array(
            [
                [+sin_t, 0.0, float(cos_t)],
                [-sin_t, 0.0, float(cos_t)],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
    elif st == "V":
        # Coplanar V state: A = B = (sin a, 0, cos a), C = (-sin b, 0, cos b). It belongs to a continuous family of
        # classically degenerate states when J_z = J, so it is solved within the V family (two angles), not searched.
        def _v_dirs(a: float, b: float) -> np.ndarray:
            return np.array(
                [[math.sin(a), 0.0, math.cos(a)], [math.sin(a), 0.0, math.cos(a)], [-math.sin(b), 0.0, math.cos(b)]]
            )

        h_red = h_val / (3.0 * s_val)

        def _v_grad_hess(a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
            # E / (3 S^2) = cos^2 a + 2 cos a cos b (times J_z) + sin^2 a - 2 sin a sin b (times J) - h_red (2 cos a + cos b)
            sa, ca, sb, cb = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
            grad = np.array(
                [
                    2.0 * (j_xy - j_z) * sa * ca - 2.0 * j_z * sa * cb - 2.0 * j_xy * ca * sb + 2.0 * h_red * sa,
                    -2.0 * j_z * ca * sb - 2.0 * j_xy * sa * cb + h_red * sb,
                ]
            )
            off = 2.0 * j_z * sa * sb - 2.0 * j_xy * ca * cb
            hess = np.array(
                [
                    [
                        2.0 * (j_xy - j_z) * (ca * ca - sa * sa) - 2.0 * j_z * ca * cb + 2.0 * j_xy * sa * sb + 2.0 * h_red * ca,
                        off,
                    ],
                    [off, -2.0 * j_z * ca * cb + 2.0 * j_xy * sa * sb + h_red * cb],
                ]
            )
            return grad, hess

        def _v_energy(a: float, b: float) -> float:
            return (
                j_z * (math.cos(a) ** 2 + 2.0 * math.cos(a) * math.cos(b))
                + j_xy * (math.sin(a) ** 2 - 2.0 * math.sin(a) * math.sin(b))
                - h_red * (2.0 * math.cos(a) + math.cos(b))
            )

        grid = np.linspace(0.0, math.pi, 61)
        _, a_v, b_v = min((_v_energy(a, b), a, b) for a in grid[:31] for b in grid)
        for _ in range(60):
            grad_v, hess_v = _v_grad_hess(a_v, b_v)
            step_v = np.linalg.lstsq(hess_v, grad_v, rcond=1.0e-12)[0]
            a_v, b_v = a_v - float(step_v[0]), b_v - float(step_v[1])
            if float(np.max(np.abs(step_v))) < 1.0e-15:
                break
        n_dirs = _v_dirs(a_v, b_v)
    else:
        raise ValueError(f"Unknown triangular state={state!r}")
    return mod, n_dirs


def compare_triangular_uud_coplanar_zpe(
    *,
    J_meV: float = 1.0,
    spin_s: float = 0.5,
    n_q_grid: int = 24,
) -> Dict[str, Any]:
    """
    Chubukov-Golosov [J. Phys.: Condens. Matter 3, 2663 (1991)] quantum order-by-disorder diagnostic
    at the isotropic triangular `m / m_sat = 1/3` field `h = 3 J S`:

    At `h = 3 J S`, an entire continuous 1-parameter family of coplanar states with total cell spin
    `S_A + S_B + S_C = (0, 0, S)` shares the **exact same classical energy** `E_cl / N = -J S^2`:
      - Collinear `uud` (`psi = 0`): `n_A = (0, 0, -1), n_B = (0, 0, +1), n_C = (0, 0, +1)`.
      - Continuous coplanar tilt family (`0 < psi <= 90 deg`): given `n_A = (sin a, 0, cos a)`
        (`a = pi - psi`), `n_B` and `n_C` are uniquely determined up to reflection by
        `n_B + n_C = (-sin a, 0, 1 - cos a)` with `|n_B| = |n_C| = 1`.
    Evaluates both classical and quantum `E_GS^{LSWT}` across this continuously degenerate classical
    manifold on an `n_q_grid x n_q_grid` Brillouin-zone mesh, proving `E_cl` is flat to `< 10^-14`
    while quantum zero-point fluctuations uniquely select collinear `uud` (`psi = 0`).
    """
    j_val = float(J_meV)
    s_val = float(spin_s)
    h_13 = 3.0 * j_val * s_val
    mod, _ = build_triangular_3sublattice_crystal_lswt(
        J_meV=j_val,
        Jz_meV=j_val,
        field_z_meV=h_13,
        spin_s=s_val,
        state="uud",
    )

    # Reciprocal lattice vectors of A1 = (3/2, sqrt(3)/2), A2 = (0, sqrt(3)):
    # B1 = (4 pi / 3, 0), B2 = (-2 pi / 3, 2 pi / sqrt(3))
    b1 = np.array([4.0 * math.pi / 3.0, 0.0, 0.0])
    b2 = np.array([-2.0 * math.pi / 3.0, 2.0 * math.pi / math.sqrt(3.0), 0.0])
    u_frac = (np.arange(int(n_q_grid), dtype=np.float64) + 0.5) / float(n_q_grid)
    q_mesh = np.array([f1 * b1 + f2 * b2 for f1 in u_frac for f2 in u_frac], dtype=np.float64)

    manifold_points: List[Dict[str, Any]] = []
    # Parametrize by tilt_psi_deg = 180 - a_deg from psi = 0 (collinear uud: n_A = -z, n_B = n_C = +z)
    # continuously across the exact S_A + S_B + S_C = (0, 0, S) coplanar manifold to psi = 90 (90-deg Y state)!
    for psi_deg in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        a_deg = 180.0 - psi_deg
        a_rad = math.radians(a_deg)
        if abs(psi_deg) < 1.0e-12:
            n_cfg = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            tag = "collinear_uud"
        elif abs(psi_deg - 90.0) < 1.0e-12:
            n_cfg = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
            tag = "coplanar_Y_90deg"
        else:
            r_vec = np.array([-math.sin(a_rad), 0.0, 1.0 - math.cos(a_rad)], dtype=np.float64)
            r_len = float(np.linalg.norm(r_vec))
            r_hat = r_vec / r_len
            r_perp = np.array([r_hat[2], 0.0, -r_hat[0]], dtype=np.float64)
            cos_al = 0.5 * r_len
            sin_al = math.sqrt(max(0.0, 1.0 - cos_al * cos_al))
            n_b = cos_al * r_hat + sin_al * r_perp
            n_c = cos_al * r_hat - sin_al * r_perp
            n_cfg = np.stack([np.array([math.sin(a_rad), 0.0, math.cos(a_rad)]), n_b, n_c], axis=0)
            tag = f"coplanar_tilt_{int(round(psi_deg))}deg"

        sp_out = mod.solve_spectrum(q_mesh, spin_dirs=n_cfg, torque_tol_meV=1.0e-11)
        manifold_points.append(
            {
                "state": tag,
                "tilt_psi_deg": psi_deg,
                "classical_energy_per_spin_meV": sp_out["classical_coherent_energy_per_spin_meV"],
                "zpe_shift_per_spin_meV": sp_out["zero_point_energy_shift_per_spin_meV"],
                "lswt_energy_per_spin_meV": sp_out["lswt_ground_energy_per_spin_meV"],
                "max_torque_meV": sp_out["stationarity_audit"]["max_torque_norm_meV"],
                "dynamically_stable": sp_out["dynamically_stable"],
            }
        )

    e_cl_vals = [p["classical_energy_per_spin_meV"] for p in manifold_points]
    e_q_vals = [p["lswt_energy_per_spin_meV"] for p in manifold_points]
    uud_e = manifold_points[0]["lswt_energy_per_spin_meV"]
    min_noncollinear_e = min(p["lswt_energy_per_spin_meV"] for p in manifold_points[1:])

    return {
        "field_h_meV": h_13,
        "classical_energy_spread_meV": float(max(e_cl_vals) - min(e_cl_vals)),
        "uud_lswt_energy_per_spin_meV": uud_e,
        "zpe_stabilization_gain_meV": float(min_noncollinear_e - uud_e),
        "collinear_uud_selected_by_quantum_zpe": bool(uud_e < min_noncollinear_e - 1.0e-5),
        "manifold_scan": manifold_points,
    }


def build_kagome_3sublattice_crystal_lswt(
    *,
    J_meV: float = 1.0,
    Jz_meV: float | None = None,
    Dm_z_meV: float = 0.0,
    field_z_meV: float = 0.0,
    spin_s: float = 0.5,
    state: Literal["q0_120", "polarized", "auto"] = "auto",
) -> Tuple[LinearSpinWaveModel, np.ndarray]:
    """
    3-sublattice thermodynamic-limit 2D Kagome Lattice XXZ + out-of-plane `D_z` Antiferromagnet
    (`a_1 = (1, 0)`, `a_2 = (1/2, sqrt(3)/2)`, sublattices `tau_0 = (0,0)`, `tau_1 = a_1/2`, `tau_2 = a_2/2`).
    Resolves both the zero-field `q = 0` 120-degree flat weathervane zero-energy mode (`D_z >= 0`)
    and the high-field (`h >= h_sat = (2 J + 4 J_z) S`, i.e., `h_sat = 3 J` for isotropic `S = 1/2`)
    exact flat lowest magnon band responsible for the Kagome `7/9` localized-magnon crystal & `Delta m = 2/9` jump.
    """
    j_xy = float(J_meV)
    j_z = float(J_meV if Jz_meV is None else Jz_meV)
    dz = float(Dm_z_meV)
    s_val = float(spin_s)
    h_val = float(field_z_meV)

    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0])
    tau0 = np.array([0.0, 0.0, 0.0])
    tau1 = 0.5 * a1
    tau2 = 0.5 * a2
    pos = np.stack([tau0, tau1, tau2], axis=0)

    # Inversion-symmetric Elhajal-Canals-Lacroix / Katsura-Nagaosa-Lee uniform out-of-plane DM:
    # counterclockwise orientation (0 -> 1 -> 2 -> 0) around BOTH up-triangles and down-triangles!
    j_ccw = np.diag([j_xy, j_xy, j_z]) + _dm_antisymmetric_matrix((0.0, 0.0, dz))
    bonds = [
        # Up-triangle inside R0: 0(R0) -> 1(R0) (+a1/2), 1(R0) -> 2(R0) ((a2 - a1)/2), 2(R0) -> 0(R0) (-a2/2)
        CrystalBond(0, 1, +(tau1 - tau0), j_ccw),
        CrystalBond(1, 2, +(tau2 - tau1), j_ccw),
        CrystalBond(2, 0, +(tau0 - tau2), j_ccw),
        # Down-triangle: 0(R0 + a1) -> 1(R0) (-a1/2), 1(R0) -> 2(R0 + a1 - a2) (-(a2 - a1)/2), 2(R0 + a1 - a2) -> 0(R0 + a1) (+a2/2)
        CrystalBond(0, 1, -(tau1 - tau0), j_ccw),
        CrystalBond(1, 2, -(tau2 - tau1), j_ccw),
        CrystalBond(2, 0, -(tau0 - tau2), j_ccw),
    ]
    mod = LinearSpinWaveModel(
        num_sublattices=3,
        bonds=bonds,
        spin_lengths=s_val,
        sublattice_positions=pos,
        lattice_vectors=np.stack([a1, a2], axis=0),
        eff_field_meV=(0.0, 0.0, h_val),
        label="kagome_3sublattice_crystal",
    )

    h_sat = max(0.0, (2.0 * j_xy + 4.0 * j_z + 2.0 * math.sqrt(3.0) * abs(dz)) * s_val)
    st = state
    if st == "auto":
        if j_xy < 0.0 and j_z < 0.0 and h_val >= 0.0:
            st = "polarized"
        else:
            st = "polarized" if h_val >= h_sat - 1.0e-12 else "q0_120"

    if st == "polarized":
        n_dirs = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float64)
    elif st == "q0_120":
        # Choose positive-chirality 120-deg coplanar order in xy-plane stabilized by D_z >= 0,
        # canting out of plane under axial field h_z: cos(theta) = h_z / [(2 J_xy + 4 J_z + 2 sqrt(3) D_z) S]
        denom = (2.0 * j_xy + 4.0 * j_z + 2.0 * math.sqrt(3.0) * abs(dz)) * s_val
        cos_t = float(np.clip(h_val / max(1.0e-15, denom), -1.0, 1.0)) if abs(h_val) > 0.0 else 0.0
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        # Check chirality of D_z (S_0 x S_1)_z < 0 when dz > 0:
        # With angles (0, -2pi/3, +2pi/3), (S_0 x S_1)_z = sin(-2pi/3) = -sqrt(3)/2 < 0!
        angs = [0.0, -2.0 * math.pi / 3.0, +2.0 * math.pi / 3.0] if dz >= 0.0 else [0.0, +2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0]
        n_dirs = np.array([[sin_t * math.cos(a), sin_t * math.sin(a), cos_t] for a in angs], dtype=np.float64)
    else:
        raise ValueError(f"Unknown kagome state={state!r}")
    return mod, n_dirs


def build_kagome_ferromagnet_dm_lswt(
    *,
    J_fm_meV: float = 1.0,
    Dm_z_meV: float = 0.25,
    field_z_meV: float = 0.40,
    spin_s: float = 0.5,
) -> Tuple[LinearSpinWaveModel, np.ndarray]:
    """
    3-sublattice thermodynamic-limit 2D Kagome Ferromagnet with inversion-symmetric out-of-plane
    Dzyaloshinskii-Moriya interaction `D_z` in an axial polarizing field `field_z_meV = g mu_B B_z`:
        `H = sum_{<ij>} [-J_fm S_i . S_j + D_z z . (S_i x S_j)] - field_z_meV sum_i S_i^z`
    (Katsura-Nagaosa-Lee [Phys. Rev. Lett. 104, 066403 (2010)] / Onose et al. `Lu_2V_2O_7` topological
    magnon benchmark with isolated Chern bands `C = (+1, 0, -1)` for `D_z > 0, B_z > 0`).
    """
    j_fm = float(J_fm_meV)
    if j_fm <= 0.0:
        raise ValueError(f"J_fm_meV must be > 0 for ferromagnetic Kagome exchange, got {j_fm}")
    mod, n_dirs = build_kagome_3sublattice_crystal_lswt(
        J_meV=-j_fm,
        Jz_meV=-j_fm,
        Dm_z_meV=float(Dm_z_meV),
        field_z_meV=float(field_z_meV),
        spin_s=float(spin_s),
        state="polarized",
    )
    mod.label = "kagome_ferromagnet_dm_crystal"
    if float(field_z_meV) < 0.0:
        n_dirs = -n_dirs
    return mod, n_dirs


def build_honeycomb_jkgamma_crystal_lswt(
    *,
    J_meV: float = -0.5,
    K_meV: float = -5.0,
    Gamma_meV: float = 2.5,
    Gamma_prime_meV: float = 0.0,
    J3_meV: float = 0.5,
    field_tesla: float = 14.0,
    theta_deg: float = 60.0,
    phi_deg: float = 0.0,
    b_cubic_tesla: Sequence[float] | None = None,
    g_ab: float = 2.3,
    g_c: float = 1.3,
    spin_s: float = 0.5,
    seed: int = 42,
) -> Tuple[LinearSpinWaveModel, np.ndarray]:
    """
    2-sublattice thermodynamic-limit 2D Honeycomb `J-K-Gamma-Gamma'-J3` crystal LSWT builder in an
    arbitrary crystallographic `(B [T], theta_deg, phi_deg)` or cubic `(Bx, By, Bz)` magnetic field
    (McClarty et al., Phys. Rev. B 98, 060404 [2018] high-field polarized `alpha-RuCl3` topological
    magnon benchmark):
      - `theta_deg = 0`: field along `c* || [111]`,
      - `theta_deg = 90, phi_deg = 0`: in-plane field along `a || [11-2]` (planar thermal Hall active),
      - `theta_deg = 90, phi_deg = 90`: in-plane field along `b || [-110]` (`C_{2b}` Dirac transition line).
    """
    from .jkgamma import CRYST_TO_CUBIC_MATRIX, field_cryst_to_cubic, uniaxial_g_tensor_cubic

    a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0], dtype=np.float64)
    tau_a = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    tau_b = np.array([0.0, 1.0 / math.sqrt(3.0), 0.0], dtype=np.float64)

    # Nearest-neighbor bond vectors in (a, b) honeycomb plane matching CRYST_TO_CUBIC_MATRIX
    d_x = np.array([-0.5, -0.5 / math.sqrt(3.0), 0.0], dtype=np.float64)
    d_y = np.array([+0.5, -0.5 / math.sqrt(3.0), 0.0], dtype=np.float64)
    d_z = np.array([0.0, +1.0 / math.sqrt(3.0), 0.0], dtype=np.float64)

    jv, kv, gv, gpv, j3v = float(J_meV), float(K_meV), float(Gamma_meV), float(Gamma_prime_meV), float(J3_meV)
    jx_mat = np.array([[jv + kv, gpv, gpv], [gpv, jv, gv], [gpv, gv, jv]], dtype=np.float64)
    jy_mat = np.array([[jv, gpv, gv], [gpv, jv + kv, gpv], [gv, gpv, jv]], dtype=np.float64)
    jz_mat = np.array([[jv, gv, gpv], [gv, jv, gpv], [gpv, gpv, jv + kv]], dtype=np.float64)

    bonds: List[CrystalBond] = [
        CrystalBond(0, 1, d_x, jx_mat),
        CrystalBond(0, 1, d_y, jy_mat),
        CrystalBond(0, 1, d_z, jz_mat),
    ]
    if abs(j3v) > 1.0e-15:
        j3_mat = j3v * np.eye(3, dtype=np.float64)
        bonds.extend(
            [
                CrystalBond(0, 1, -2.0 * d_x, j3_mat),
                CrystalBond(0, 1, -2.0 * d_y, j3_mat),
                CrystalBond(0, 1, -2.0 * d_z, j3_mat),
            ]
        )

    g_cub = uniaxial_g_tensor_cubic(g_ab=float(g_ab), g_c=float(g_c))
    if b_cubic_tesla is None:
        b_cub = np.asarray(
            field_cryst_to_cubic(float(field_tesla), theta_deg=float(theta_deg), phi_deg=float(phi_deg)),
            dtype=np.float64,
        )
    else:
        b_cub = np.asarray(b_cubic_tesla, dtype=np.float64).reshape(3)
    h_eff = MUB_MEV_PER_T * (g_cub.T @ b_cub)

    mod = LinearSpinWaveModel(
        num_sublattices=2,
        bonds=bonds,
        spin_lengths=float(spin_s),
        sublattice_positions=np.stack([tau_a, tau_b], axis=0),
        lattice_vectors=np.stack([a1, a2], axis=0),
        eff_field_meV=h_eff,
        g_tensors=g_cub,
        label="honeycomb_jkgamma_crystal",
        lattice_to_spin_rotation=CRYST_TO_CUBIC_MATRIX,
    )
    init_guesses: List[np.ndarray] = []
    hn = float(np.linalg.norm(h_eff))
    if hn > 1.0e-12:
        h_hat = h_eff / hn
        init_guesses.append(np.stack([h_hat, h_hat], axis=0))
    gs = mod.find_classical_ground_state(seed=int(seed), n_restarts=14, initial_guesses=init_guesses)
    return mod, gs["spin_dirs"]


def run_lswt_experiment(
    spec: SpinModelSpec | Mapping[str, Any],
    *,
    q_points: np.ndarray | Sequence[Sequence[float]] | None = None,
    n_q_path: int = 41,
    temperature_K: float = 0.0,
    broadening_fwhm_meV: float = 0.15,
    single_ion_renormalization: SingleIonRenormMode = "coherent_state",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    High-level LSWT solver entry point for `run_experiment(..., solver='lswt')`:
    relaxes the classical/coherent-state reference configuration `{n_i}`, verifies torque
    stationarity (`SolverRefusalError` if non-stationary), diagonalizes `D(q)` via Colpa's
    para-unitary algorithm across a reciprocal-space path, and returns ground-state ZPE,
    spin contraction `Delta S`, magnon gap, INS intensities, and `q = 0` ESR/AFMR modes.

    `energy`, `energy_per_spin`, `classical_energy_per_spin`, `zero_point_energy_per_spin` and `gap` are in the unit of the
    couplings of `spec`, as for the other solvers of `run_experiment`; an energy with a unit in its name is in that unit.
    """
    sp = SpinModelSpec.of(spec)
    model = LinearSpinWaveModel.from_spec(
        sp,
        single_ion_renormalization=single_ion_renormalization,
    )
    gs_cl = model.find_classical_ground_state(seed=seed, n_restarts=14)
    n_dirs = gs_cl["spin_dirs"]

    if q_points is None:
        nq = max(5, int(n_q_path))
        if sp.family in ("heisenberg_xyz_chain", "spin1_haldane_chain"):
            qs = np.zeros((nq, 3), dtype=np.float64)
            qs[:, 0] = np.linspace(0.0, 2.0 * math.pi, nq)
        else:
            # 2D high-symmetry path Gamma -> K -> M -> Gamma scaled to family real-space lattice constant
            n1 = max(2, nq // 3)
            n2 = max(2, nq // 3)
            n3 = max(2, nq - n1 - n2 + 2)
            g_pt = np.array([0.0, 0.0, 0.0])
            if sp.family in ("jkgamma_j3", "kitaev_heisenberg", "kitaev_honeycomb"):
                # Honeycomb with d_NN = 1, |a1| = |a2| = sqrt(3), A1/A2 = (+-sqrt(3)/2, -3/2)
                s3 = math.sqrt(3.0)
                k_pt = np.array([4.0 * math.pi / (3.0 * s3), 0.0, 0.0])
                m_pt = np.array([math.pi / s3, math.pi / 3.0, 0.0])
            elif sp.family == "kagome_2d":
                # Kagome with d_NN = 1, |a1| = |a2| = 2
                k_pt = np.array([2.0 * math.pi / 3.0, 0.0, 0.0])
                m_pt = np.array([0.5 * math.pi, 0.5 * math.pi / math.sqrt(3.0), 0.0])
            else:
                k_pt = np.array([4.0 * math.pi / 3.0, 0.0, 0.0])
                m_pt = np.array([math.pi, math.pi / math.sqrt(3.0), 0.0])
            seg1 = np.linspace(g_pt, k_pt, n1, endpoint=False)
            seg2 = np.linspace(k_pt, m_pt, n2, endpoint=False)
            seg3 = np.linspace(m_pt, g_pt, n3, endpoint=True)
            qs = np.concatenate([seg1, seg2, seg3], axis=0)
    else:
        qs = np.asarray(q_points, dtype=np.float64)

    spec_res = model.solve_spectrum(
        qs,
        spin_dirs=n_dirs,
        temperature_K=temperature_K,
        broadening_fwhm_meV=broadening_fwhm_meV,
    )
    # Energy, ordered moment and 1/S validity are Brillouin-zone averages: the path is for the dispersion only. A finite
    # supercell without known periods has no Brillouin zone; its own normal modes (q = 0) are then the whole spectrum.
    warnings = list(spec_res["warnings"])
    if model.lattice_vectors is not None and model.lattice_vectors.shape[0] > 0:
        # about 1200 (1D: 400) momenta of the chemical cell, whatever the supercell
        dim_bz = int(model.lattice_vectors.shape[0])
        n_mesh = 2 * max(3, math.ceil(0.5 * ((400.0 if dim_bz == 1 else 1200.0) / model.num_sublattices) ** (1.0 / dim_bz)))
        coarse, avg = (
            model.compute_brillouin_zone_ground_state(spin_dirs=n_dirs, n_grid=n_g) for n_g in (n_mesh // 2, n_mesh)
        )
    else:
        avg = coarse = model.solve_spectrum(np.zeros((1, 3)), spin_dirs=n_dirs)
    warnings = [w for w in warnings if not w.startswith("1/S quantum spin contraction")]
    warnings += [w for w in avg["warnings"] if w not in warnings]
    delta_s = None if avg["ordered_spin_length_t0"] is None else model.spin_lengths - np.asarray(avg["ordered_spin_length_t0"])
    delta_c = None if coarse["ordered_spin_length_t0"] is None else model.spin_lengths - np.asarray(coarse["ordered_spin_length_t0"])
    order_valid = bool(avg["one_over_s_order_valid"])
    if delta_s is not None and delta_c is not None and avg["dynamically_stable"]:
        # A contraction that keeps growing with the mesh diverges logarithmically (1D antiferromagnet)
        growth = float(np.max(np.abs(delta_s - delta_c) / model.spin_lengths))
        if growth > 0.05:
            order_valid = False
            warnings.append(
                f"The 1/S spin contraction is not converged with the Brillouin-zone mesh (change {growth:.3f} S from "
                f"{n_mesh // 2} to {n_mesh} points per direction): no long-range order in LSWT."
            )
    n_sub = float(model.num_sublattices)
    esr_res = model.solve_esr_afmr_modes(spin_dirs=n_dirs)
    omegas_arr = np.asarray(spec_res["omegas_meV"], dtype=np.float64)
    min_gap = float(np.min(omegas_arr)) if omegas_arr.size > 0 else 0.0
    max_bw = float(np.max(omegas_arr)) if omegas_arr.size > 0 else 0.0
    unit = model.energy_scale_meV

    return {
        "energy": avg["lswt_ground_energy_per_spin_meV"] * n_sub / unit,
        "energy_per_spin": avg["lswt_ground_energy_per_spin_meV"] / unit,
        "classical_energy_per_spin": spec_res["classical_coherent_energy_per_spin_meV"] / unit,
        "zero_point_energy_per_spin": avg["zero_point_energy_shift_per_spin_meV"] / unit,
        "gap": min_gap / unit,
        "magnon_bandwidth_meV": max_bw,
        "dynamically_stable": spec_res["dynamically_stable"],
        "one_over_s_order_valid": order_valid,
        "mean_ordered_spin_length_t0": None if delta_s is None else float(np.mean(model.spin_lengths - delta_s)),
        "max_spin_contraction_ratio": None if delta_s is None else float(np.max(delta_s / model.spin_lengths)),
        "max_torque_norm_meV": spec_res["stationarity_audit"]["max_torque_norm_meV"],
        "max_paraunitary_residual": spec_res["max_paraunitary_residual"],
        "esr_active_modes_GHz": [m["frequency_GHz"] for m in esr_res["active_modes"]],
        "esr_afmr": esr_res,
        "lswt_spectrum": spec_res,
        "warnings": warnings,
    }
