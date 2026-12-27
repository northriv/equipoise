# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
fluctuation_pairing.py — Weak-coupling spin/charge-fluctuation pairing for layered lattices
(static multi-orbital RPA + Fermi-surface-projected linearized gap equation, NumPy only).

Pipeline (stage P0 of the multilayer superconductivity request, items S1-S6):

    H_0(k), U_{mnpq}  ->  X_0(q)  ->  chi_s, chi_c  ->  Gamma^{pp}  ->  lambda_alpha, g_alpha(k)

Conventions (fixed here, checked by `tests/test_fluctuation_pairing.py`)
------------------------------------------------------------------------
* One-body basis index `a = (site in the unit cell, orbital)`; every layer is its own site.
  `H_0(k)_{ab} = sum_R H_{ab}(R) exp(2 pi i k_frac . R)` (lattice gauge, as in
  `WannierTightBinding.bloch_hamiltonian_meV`), `H_0(k) u_nu(k) = eps_nu(k) u_nu(k)`.
  Only 2D meshes (`k_z` ignored) and spin-degenerate, SOC-free models are accepted.
* Interaction (same as `build_kanamori_four_index_tensor`):
    `H_int = (1/2) sum_{mnpq} sum_{s s'} U_{mnpq} c^dag_{m s} c^dag_{n s'} c_{q s'} c_{p s}`.
* Particle-hole operators (per spin) `rho_{ab}(q) = sum_k c^dag_{a,k} c_{b,k+q}`. A *pair index*
  `P = (a, b)` labels `c^dag_a c_b`; by default only same-site pairs are kept (the RPA with local
  interactions and inter-site density-density direct terms closes in that subspace).
* Static bare bubble per spin (Hermitian, positive semidefinite in the pair index):
    `X0_{(cd),(ab)}(q) = (1/N) sum_{k,mu,nu} L_{mu nu}(k,q) M^{mu nu}_{cd} conj(M^{mu nu}_{ab})`,
    `M^{mu nu}_{ab}(k,q) = conj(u_{a mu}(k)) u_{b nu}(k+q)`,
    `L_{mu nu} = -[f(xi_mu(k)) - f(xi_nu(k+q))] / [xi_mu(k) - xi_nu(k+q)] >= 0`.
  Non-interacting physical susceptibilities: charge `2 X0`, longitudinal spin (`S^z S^z`) `X0 / 2`.
* Time-dependent Hartree-Fock (RPA with direct + exchange of the local interaction):
    `(U^s)_{(ab),(cd)} = U_{cbad}`,  `(U^c)_{(ab),(cd)} = 2 U_{cbda} - U_{cbad}`,
    `chi_s = (1 - X0 U^s)^{-1} X0`,  `chi_c = (1 + X0 U^c)^{-1} X0`.
  For Kanamori this reproduces the matrices of Graser, Maier, Hirschfeld & Scalapino,
  New J. Phys. 11, 025016 (2009): `U^s = {U, U', J, J'}`, `U^c = {U, -U'+2J, 2U'-J, J'}`.
  Stoner factors: `alpha_S = max_q eig(X0 U^s)`, `alpha_C = max_q eig(-X0 U^c)`.
* Opposite-spin Cooper vertex
    `H_pair = (1/N) sum V_{ab;cd}(k,k') c^dag_{a,k' up} c^dag_{b,-k' dn} c_{d,-k dn} c_{c,k up}`,
    `V_{ab;cd}(k,k') = U_{abcd} + (1/2)(Phi^s - Phi^c)_{(ca),(bd)}(k'-k) + Phi^s_{(da),(bc)}(k'+k)`,
    `Phi^s = U^s chi_s U^s`, `Phi^c = U^c chi_c U^c`.
  Projected on time-reversed intraband pairs `(k nu up; -k nu dn)` with the gauge
  `u_nu(-k) = conj(u_nu(k))` this gives, with `G_singlet = (3/2) Phi^s - (1/2) Phi^c` and
  `G_triplet = -(1/2) Phi^s - (1/2) Phi^c`,
    `Gamma1_{nu' nu}(k',k) = sum conj(u_{a nu'}(k')) u_{b nu'}(k') [U_{abcd} + G_{(ca),(bd)}(k'-k)] u_{c nu}(k) conj(u_{d nu}(k))`,
    `Gamma_singlet/triplet(k',k) = (1/2)[Gamma1(k',k) +/- Gamma1(k',-k)]`.
  Single orbital: `Gamma_singlet = U + (3/2) U^2 chi_s - (1/2) U^2 chi_c` (symmetrized).
* Fermi-surface-projected linearized gap equation (fractional `k`, Brillouin-zone area 1):
    `- sum_j w_j Gamma(k_i, k_j) g(k_j) = lambda g(k_i)`,  `w_j = dl_j / |grad_k xi|`,
  so `sum_j w_j` is the density of states per spin and unit cell. `lambda > 0` is attractive and
  the largest `lambda` is the leading channel.

Scope guardrails
----------------
`lambda` only ranks channels inside one calculation (static vertex, bare `G_0`, Fermi-surface
projection). No `T_c` in kelvin is produced (`tc_claim_refused = True`). At or beyond a Stoner
instability (`alpha >= 1`) the paramagnetic susceptibilities and the pairing calculation are
refused and an `InstabilityReport` is returned instead.
"""

from __future__ import annotations

import itertools
import math
import pathlib
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding


def _try_load_rpa_cpp() -> Any:
    if "equipoise_cpp" in sys.modules:
        mod = sys.modules["equipoise_cpp"]
        if mod is not None and hasattr(mod, "compute_particle_hole_mesh_cpp"):
            return mod
        return None
    try:
        import equipoise_cpp  # type: ignore

        if hasattr(equipoise_cpp, "compute_particle_hole_mesh_cpp"):
            return equipoise_cpp
    except ModuleNotFoundError:
        cpp_dir = pathlib.Path(__file__).resolve().parents[2] / "cpp"
        if cpp_dir.is_dir() and (any(cpp_dir.glob("equipoise_cpp*.so")) or any(cpp_dir.glob("equipoise_cpp*.pyd"))):
            cpp_str = str(cpp_dir)
            if cpp_str not in sys.path:
                sys.path.append(cpp_str)
            try:
                import equipoise_cpp  # type: ignore

                if hasattr(equipoise_cpp, "compute_particle_hole_mesh_cpp"):
                    return equipoise_cpp
            except Exception:
                pass
    except Exception:
        pass
    return None


def _build_q_orbit_tables(
    ns: "NormalState",
    reduce_symmetry: bool,
) -> Tuple[List[int], List[int], List[int], List[int], int]:
    n1, n2 = ns.nk
    nq = n1 * n2
    done = np.zeros(nq, dtype=bool)
    perms: List[Tuple[np.ndarray, bool]] = []
    n_ops = 0
    if reduce_symmetry:
        ops = detect_point_group(ns, elementwise=True)
        n_ops = len(ops)
        minus = _mesh_permutation(-np.eye(2, dtype=np.int64), n1, n2)
        assert minus is not None
        real_gauge = ns.real_gauge_violation() <= 1.0e-10
        for g in ops:
            perm = _mesh_permutation(g, n1, n2)
            if perm is None:
                continue
            perms.append((perm, False))
            if real_gauge:
                perms.append((minus[perm], True))
    rep_q: List[int] = []
    orbit_offsets: List[int] = [0]
    orbit_targets: List[int] = []
    orbit_conj: List[int] = []
    for iq in range(nq):
        if done[iq]:
            continue
        rep_q.append(iq)
        done[iq] = True
        orbit_targets.append(iq)
        orbit_conj.append(0)
        for perm, conj in perms:
            jq = int(perm[iq])
            if not done[jq]:
                done[jq] = True
                orbit_targets.append(jq)
                orbit_conj.append(1 if conj else 0)
        orbit_offsets.append(len(orbit_targets))
    return rep_q, orbit_offsets, orbit_targets, orbit_conj, n_ops

CONVENTION_REFERENCE = (
    "S. Graser, T. A. Maier, P. J. Hirschfeld, D. J. Scalapino, New J. Phys. 11, 025016 (2009); "
    "index convention as documented in equipoise.fluctuation_pairing"
)
APPROXIMATIONS = (
    "static_rpa_vertex",
    "bare_G0_no_self_energy",
    "fermi_surface_projection_intraband_time_reversed_pairs",
    "two_dimensional_k_mesh_no_kz",
    "layer_and_orbital_occupations_from_H0_only_no_hartree_redistribution",
    "inter_site_interactions_as_direct_terms_only_no_exchange_ladder",
    "no_spin_orbit_coupling",
)


class FluctuationPairingRefusal(ValueError):
    """Raised when the paramagnetic RPA / pairing calculation is outside its domain of validity."""

    def __init__(self, message: str, structured: Dict[str, Any] | None = None):
        super().__init__(message)
        self.structured = dict(structured or {})


# =============================================================================
# 1. Periodic H_0(k): entry point and convention adapters (S1)
# =============================================================================


def layered_stack_wannier(
    *,
    n_layers: int = 2,
    t: float = 1.0,
    t_prime: float = 0.0,
    t_perp: float = 1.0,
    layer_potentials: Sequence[float] | None = None,
    layer_labels: Sequence[str] | None = None,
) -> WannierTightBinding:
    r"""
    Builds a periodic single-orbital-per-layer square-lattice multilayer in the Hubbard sign
    convention of `MultilayerHubbardModel`

        H_0 = -t sum_<rr'> (c^dag c + h.c.) - t' sum_<<rr'>> (...) - t_perp sum_l (c^dag_{l} c_{l+1} + h.c.)
              + sum_l eps_l n_l

    as a `WannierTightBinding` (direct matrix elements, so `H(R = x) = -t`). `n_layers = 1` is a
    single layer. Energies are stored unchanged in the `h_r_meV` field; the caller records the
    actual unit (see `normal_state(energy_unit=...)`). The engine itself accepts any
    `WannierTightBinding`, so other unit cells can be supplied directly.
    """
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1.")
    pots = [0.0] * n_layers if layer_potentials is None else [float(v) for v in layer_potentials]
    if len(pots) != n_layers:
        raise ValueError(f"layer_potentials length {len(pots)} != n_layers {n_layers}.")
    labels = [f"L{ell}" for ell in range(n_layers)] if layer_labels is None else [str(s) for s in layer_labels]
    if len(labels) != n_layers:
        raise ValueError(f"layer_labels length {len(labels)} != n_layers {n_layers}.")

    blocks: Dict[Tuple[int, int, int], np.ndarray] = {}

    def blk(r: Tuple[int, int, int]) -> np.ndarray:
        if r not in blocks:
            blocks[r] = np.zeros((n_layers, n_layers), dtype=np.complex128)
        return blocks[r]

    h0 = blk((0, 0, 0))
    for ell in range(n_layers):
        h0[ell, ell] = pots[ell]
    for ell in range(n_layers - 1):
        h0[ell, ell + 1] += -float(t_perp)
        h0[ell + 1, ell] += -float(t_perp)
    eye = np.eye(n_layers, dtype=np.complex128)
    if t != 0.0:
        for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
            blk(r)[...] += -float(t) * eye
    if t_prime != 0.0:
        for r in ((1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0)):
            blk(r)[...] += -float(t_prime) * eye
    r_list = sorted(blocks.keys())
    return WannierTightBinding(
        num_wann=n_layers,
        r_vectors=np.array(r_list, dtype=np.int64),
        ndegen=np.ones(len(r_list), dtype=np.int64),
        h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
        orbital_site_indices=list(range(n_layers)),
        orbital_labels=labels,
    )


def multilayer_hubbard_wannier(model: Any) -> WannierTightBinding:
    """Periodic `H_0(k)` of a `MultilayerHubbardModel` (same `t`, `t'`, `t_perp`, layer potentials)."""
    return layered_stack_wannier(
        t=float(model.t),
        t_prime=float(model.t_prime),
        n_layers=int(model.n_layers),
        t_perp=float(model.t_perp),
        layer_potentials=list(model.layer_potentials),
    )


def multilayer_hubbard_one_body_matrix(model: Any) -> np.ndarray:
    """Real-space one-body matrix `h1[s, s']` of a finite `MultilayerHubbardModel` cluster (its own bonds)."""
    n = int(model.n_sites)
    h1 = np.zeros((n, n), dtype=np.float64)
    for a, b, _ell, _d in model.intralayer_nn_bonds():
        h1[a, b] -= model.t
        h1[b, a] -= model.t
    if model.t_prime != 0.0:
        for a, b, _ell in model.intralayer_nnn_bonds():
            h1[a, b] -= model.t_prime
            h1[b, a] -= model.t_prime
    for a, b, _x, _y, _ell in model.interlayer_vertical_rungs():
        h1[a, b] -= model.t_perp
        h1[b, a] -= model.t_perp
    for s in range(n):
        h1[s, s] += model.layer_potentials[model.site_coords(s)[2]]
    return h1


@dataclass
class _TightBindingData:
    """2D real-space hopping data extracted from a `WannierTightBinding` (degeneracy weights applied)."""

    r2: np.ndarray  # (n_R, 2) integers
    h_r: np.ndarray  # (n_R, M, M) complex, already divided by ndegen
    energy_shift: float
    num_orb: int

    @staticmethod
    def from_wannier(wtb: WannierTightBinding, *, shift_fermi: bool = True) -> "_TightBindingData":
        if bool(getattr(wtb, "spinor", False)):
            raise FluctuationPairingRefusal(
                "Spinor (spin-orbit coupled) Wannier Hamiltonians are outside the scope of fluctuation_pairing.",
                {"reason": "spinor_not_supported"},
            )
        r_vec = np.asarray(wtb.r_vectors, dtype=np.int64)
        h_r = np.asarray(wtb.h_r_meV, dtype=np.complex128) / np.asarray(wtb.ndegen, dtype=np.float64)[:, None, None]
        scale = max(float(np.max(np.abs(h_r))), 1.0e-300)
        out_of_plane = (r_vec[:, 2] != 0) & (np.max(np.abs(h_r), axis=(1, 2)) > 1.0e-12 * scale)
        if bool(np.any(out_of_plane)):
            raise FluctuationPairingRefusal(
                "Hoppings with R_z != 0 (k_z dispersion) are outside the scope of fluctuation_pairing; "
                "put all layers of the stack in one unit cell.",
                {"reason": "kz_dispersion_not_supported", "n_out_of_plane_blocks": int(np.sum(out_of_plane))},
            )
        keep = r_vec[:, 2] == 0
        shift = float(wtb.fermi_energy_meV) if shift_fermi else 0.0
        return _TightBindingData(
            r2=r_vec[keep][:, :2].copy(), h_r=h_r[keep].copy(), energy_shift=shift, num_orb=int(wtb.num_wann)
        )

    def bloch(self, k_frac: np.ndarray) -> np.ndarray:
        """Vectorized `H_0(k)` for `k_frac` of shape `(n, 2)`; returns `(n, M, M)` Hermitian matrices."""
        kf = np.asarray(k_frac, dtype=np.float64).reshape(-1, 2)
        phases = np.exp(2.0j * math.pi * (kf @ self.r2.T.astype(np.float64)))
        hk = np.einsum("nr,rab->nab", phases, self.h_r)
        hk = 0.5 * (hk + np.conj(np.swapaxes(hk, 1, 2)))
        if self.energy_shift != 0.0:
            hk = hk - self.energy_shift * np.eye(self.num_orb, dtype=np.complex128)
        return hk


def _fermi(x: np.ndarray) -> np.ndarray:
    """Fermi function of `x = xi / kT` (overflow-free)."""
    return 0.5 * (1.0 - np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def _mesh_k(n1: int, n2: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    return np.stack([i.reshape(-1) / float(n1), j.reshape(-1) / float(n2)], axis=1)


@dataclass
class NormalState:
    """Non-interacting normal state on a uniform `n1 x n2` mesh (`k = (i/n1, j/n2)`)."""

    tb: _TightBindingData
    nk: Tuple[int, int]
    kT: float
    mu: float
    density: float  # electrons per unit cell, both spins
    xi: np.ndarray  # (n1, n2, n_band) = eps - mu
    evecs: np.ndarray  # (n1, n2, M, n_band)
    orbital_site_indices: List[int]
    orbital_labels: List[str]
    energy_unit: str

    @property
    def num_orb(self) -> int:
        return self.tb.num_orb

    def orbital_occupations(self) -> np.ndarray:
        """Electrons per orbital (both spins); for single-orbital layers these are the layer fillings."""
        f = _fermi(self.xi / self.kT)
        return 2.0 * np.einsum("ijan,ijn->a", np.abs(self.evecs) ** 2, f) / float(self.nk[0] * self.nk[1])

    def hamiltonian_on_mesh(self) -> np.ndarray:
        n1, n2 = self.nk
        return self.tb.bloch(_mesh_k(n1, n2)).reshape(n1, n2, self.num_orb, self.num_orb)

    def real_gauge_violation(self) -> float:
        """
        Relative size of `H_0(-k) - conj(H_0(k))` on the mesh. Zero for real hoppings in real orbitals
        (spinless time reversal = complex conjugation), which the pairing projection and the
        `X0(-q) = conj(X0(q))` reduction assume; a complex orbital gauge makes it nonzero.
        """
        n1, n2 = self.nk
        hk = self.hamiltonian_on_mesh()
        i = (-np.arange(n1)) % n1
        j = (-np.arange(n2)) % n2
        scale = max(float(np.max(np.abs(hk))), 1.0e-300)
        return float(np.max(np.abs(hk[i][:, j] - np.conj(hk)))) / scale


def _density_for_mu(eps: np.ndarray, mu: float, kT: float) -> float:
    return 2.0 * float(np.sum(_fermi((eps - mu) / kT))) / float(eps.shape[0] * eps.shape[1])


def normal_state(
    wtb: WannierTightBinding,
    *,
    nk: int | Tuple[int, int] = 48,
    kT: float,
    mu: float | None = None,
    density: float | None = None,
    shift_fermi: bool = True,
    energy_unit: str = "meV",
) -> NormalState:
    """
    Diagonalizes `H_0(k)` on the mesh. Give either `mu` or `density` (electrons per unit cell, both
    spins; bisection on `mu`). `kT` and `mu` are in the energy unit of the Hamiltonian.
    """
    if (mu is None) == (density is None):
        raise ValueError("Give exactly one of mu or density.")
    if not (float(kT) > 0.0):
        raise ValueError("kT must be positive.")
    n1, n2 = (int(nk), int(nk)) if isinstance(nk, (int, np.integer)) else (int(nk[0]), int(nk[1]))
    tb = _TightBindingData.from_wannier(wtb, shift_fermi=shift_fermi)
    eps, vec = np.linalg.eigh(tb.bloch(_mesh_k(n1, n2)))
    m = tb.num_orb
    eps = eps.reshape(n1, n2, m)
    vec = vec.reshape(n1, n2, m, m)
    if mu is None:
        target = float(density)
        if not (0.0 < target < 2.0 * m):
            raise ValueError(f"density must lie in (0, {2 * m}) electrons per unit cell.")
        lo, hi = float(eps.min()) - 40.0 * kT, float(eps.max()) + 40.0 * kT
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if _density_for_mu(eps, mid, kT) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1.0e-15 * max(1.0, abs(mid)):
                break
        mu_val = 0.5 * (lo + hi)
    else:
        mu_val = float(mu)
    return NormalState(
        tb=tb,
        nk=(n1, n2),
        kT=float(kT),
        mu=mu_val,
        density=_density_for_mu(eps, mu_val, kT),
        xi=eps - mu_val,
        evecs=vec,
        orbital_site_indices=[int(s) for s in wtb.orbital_site_indices],
        orbital_labels=[str(s) for s in wtb.orbital_labels],
        energy_unit=str(energy_unit),
    )


def audit_layer_mirror(occupations: Sequence[float], mirror_permutation: Sequence[int], *, tol: float = 1.0e-10) -> Dict[str, Any]:
    """Checks that per-layer occupations are invariant under a layer permutation (e.g. `(2, 1, 0)` for a trilayer)."""
    occ = np.asarray(occupations, dtype=np.float64)
    perm = np.asarray(mirror_permutation, dtype=np.int64)
    dev = float(np.max(np.abs(occ - occ[perm])))
    return {"max_mirror_violation": dev, "tolerance": float(tol), "passed": bool(dev <= tol)}


# =============================================================================
# 2. Pair basis and interaction kernels
# =============================================================================


@dataclass
class PairBasis:
    """Particle-hole pair indices `P = (first, second)` standing for `c^dag_first c_second`."""

    first: np.ndarray
    second: np.ndarray
    transpose: np.ndarray  # index of (second, first)
    num_orb: int

    @property
    def size(self) -> int:
        return int(self.first.shape[0])

    def index(self, a: int, b: int) -> int:
        hit = np.nonzero((self.first == int(a)) & (self.second == int(b)))[0]
        if hit.size != 1:
            raise KeyError(f"pair ({a}, {b}) is not in the pair basis.")
        return int(hit[0])

    def density_indices(self) -> np.ndarray:
        """Pair index of `(a, a)` for every orbital `a`."""
        return np.array([self.index(a, a) for a in range(self.num_orb)], dtype=np.int64)


def _make_pair_basis(pairs: Sequence[Tuple[int, int]], num_orb: int) -> PairBasis:
    first = np.array([p[0] for p in pairs], dtype=np.int64)
    second = np.array([p[1] for p in pairs], dtype=np.int64)
    lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(pairs)}
    transpose = np.array([lookup[(int(b), int(a))] for a, b in pairs], dtype=np.int64)
    return PairBasis(first=first, second=second, transpose=transpose, num_orb=int(num_orb))


def same_site_pairs(orbital_site_indices: Sequence[int]) -> PairBasis:
    """Pairs of orbitals on the same site: dimension `sum_site m_site^2` instead of `M^2`."""
    sites = [int(s) for s in orbital_site_indices]
    m = len(sites)
    return _make_pair_basis([(a, b) for a in range(m) for b in range(m) if sites[a] == sites[b]], m)


def all_pairs(num_orb: int) -> PairBasis:
    """All `M^2` orbital pairs (used to verify the same-site reduction)."""
    m = int(num_orb)
    return _make_pair_basis([(a, b) for a in range(m) for b in range(m)], m)


@dataclass
class InteractionKernel:
    """
    Spin / charge interaction matrices in the pair basis. `u_bare[(ca),(bd)] = U_{abcd}` is the bare
    opposite-spin Cooper vertex (equal to `(u_spin + u_charge) / 2` for a symmetric Coulomb tensor).
    `q_dependent(q_frac[(n, 2)]) -> (d_u_spin[(n, P, P)], d_u_charge[(n, P, P)])` adds inter-site
    direct terms (reserved for `J_perp` and inter-site `V`; pairing with it is not implemented yet).
    """

    pairs: PairBasis
    u_spin: np.ndarray
    u_charge: np.ndarray
    u_bare: np.ndarray
    description: str = ""
    q_dependent: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]] | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def scaled(self, factor: float) -> "InteractionKernel":
        """Scales every term (local and inter-site) by the same factor."""
        s = float(factor)
        qd = self.q_dependent
        meta = dict(self.metadata)
        if "intersite_density_bonds" in meta:
            meta["intersite_density_bonds"] = [
                (a, b, r, s * float(v)) for a, b, r, v in meta["intersite_density_bonds"]
            ]
        if "intersite_exchange_bonds" in meta:
            meta["intersite_exchange_bonds"] = [
                (a, b, r, s * float(j)) for a, b, r, j in meta["intersite_exchange_bonds"]
            ]
        return InteractionKernel(
            pairs=self.pairs,
            u_spin=self.u_spin * s,
            u_charge=self.u_charge * s,
            u_bare=self.u_bare * s,
            description=f"{self.description} (scaled by {s:.12g})",
            q_dependent=None if qd is None else (lambda q, _f=qd, _s=s: tuple(_s * x for x in _f(q))),
            metadata=meta,
        )

    def matrices_at(self, q_frac: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """`(u_spin(q), u_charge(q))` broadcast to `q_frac.shape[:-1] + (P, P)`."""
        q = np.asarray(q_frac, dtype=np.float64)
        shape = q.shape[:-1]
        us = np.broadcast_to(self.u_spin, shape + self.u_spin.shape)
        uc = np.broadcast_to(self.u_charge, shape + self.u_charge.shape)
        if self.q_dependent is None:
            return us, uc
        ds, dc = self.q_dependent(q.reshape(-1, 2))
        return us + np.asarray(ds).reshape(us.shape), uc + np.asarray(dc).reshape(uc.shape)


def local_interaction_kernel(
    orbital_site_indices: Sequence[int],
    site_tensors: Mapping[int, np.ndarray],
    *,
    pairs: PairBasis | None = None,
    description: str = "local four-index interaction",
) -> InteractionKernel:
    r"""
    Builds `U^s`, `U^c` and the bare Cooper vertex from local 4-index tensors `U_{mnpq}` (one per
    site, indices = that site's orbitals in increasing global order):

        (U^s)_{(ab),(cd)} = U_{cbad},   (U^c)_{(ab),(cd)} = 2 U_{cbda} - U_{cbad},   B_{(ca),(bd)} = U_{abcd}.
    """
    sites = [int(s) for s in orbital_site_indices]
    pb = same_site_pairs(sites) if pairs is None else pairs
    p = pb.size
    u_s = np.zeros((p, p), dtype=np.complex128)
    u_c = np.zeros((p, p), dtype=np.complex128)
    u_b = np.zeros((p, p), dtype=np.complex128)
    local_of: Dict[int, int] = {}
    counts: Dict[int, int] = {}
    for a, s in enumerate(sites):
        local_of[a] = counts.get(s, 0)
        counts[s] = local_of[a] + 1
    tensors = {int(k): np.asarray(v, dtype=np.complex128) for k, v in site_tensors.items()}
    for s, u4 in tensors.items():
        if u4.shape != (counts.get(s, 0),) * 4:
            raise ValueError(f"site {s}: tensor shape {u4.shape} does not match its {counts.get(s, 0)} orbitals.")
    for ip in range(p):
        a, b = int(pb.first[ip]), int(pb.second[ip])
        if sites[a] != sites[b] or sites[a] not in tensors:
            continue
        for iq in range(p):
            c, d = int(pb.first[iq]), int(pb.second[iq])
            if sites[c] != sites[a] or sites[d] != sites[a]:
                continue
            u4 = tensors[sites[a]]
            la, lb, lc, ld = local_of[a], local_of[b], local_of[c], local_of[d]
            u_s[ip, iq] = u4[lc, lb, la, ld]
            u_c[ip, iq] = 2.0 * u4[lc, lb, ld, la] - u4[lc, lb, la, ld]
            # bare vertex B_{(ca),(bd)} = U_{abcd}: here P = (c', a') = (a, b), Q = (b', d') = (c, d)
            u_b[ip, iq] = u4[lb, lc, la, ld]
    return InteractionKernel(pairs=pb, u_spin=u_s, u_charge=u_c, u_bare=u_b, description=description)


def hubbard_kernel(
    orbital_site_indices: Sequence[int],
    U: float | Sequence[float],
    *,
    pairs: PairBasis | None = None,
) -> InteractionKernel:
    """On-site Hubbard `U n_up n_dn` on every single-orbital site (`U` scalar or one value per orbital)."""
    sites = [int(s) for s in orbital_site_indices]
    if len(set(sites)) != len(sites):
        raise ValueError("hubbard_kernel needs one orbital per site; use local_interaction_kernel otherwise.")
    if isinstance(U, (int, float, np.integer, np.floating)):
        u_vals = [float(U)] * len(sites)
    else:
        u_vals = [float(v) for v in U]
        if len(u_vals) != len(sites):
            raise ValueError(
                f"hubbard_kernel received {len(u_vals)} U values for {len(sites)} orbital(s); "
                "pass a scalar or one U value per orbital."
            )
    tensors = {s: np.full((1, 1, 1, 1), u_vals[a], dtype=np.complex128) for a, s in enumerate(sites)}
    return local_interaction_kernel(sites, tensors, pairs=pairs, description="on-site Hubbard U")


def kanamori_kernel(
    orbital_site_indices: Sequence[int],
    U: float,
    J_hund: float,
    *,
    U_prime: float | None = None,
    pairs: PairBasis | None = None,
) -> InteractionKernel:
    """Rotationally invariant Kanamori interaction (`U' = U - 2 J` by default) on every site."""
    from .abinitio import build_kanamori_four_index_tensor

    sites = [int(s) for s in orbital_site_indices]
    counts: Dict[int, int] = {}
    for s in sites:
        counts[s] = counts.get(s, 0) + 1
    tensors = {s: build_kanamori_four_index_tensor(m, float(U), float(J_hund), U_prime_meV=U_prime) for s, m in counts.items()}
    return local_interaction_kernel(sites, tensors, pairs=pairs, description=f"Kanamori U={U:g}, J={J_hund:g}")


J_PERP_ORIGINS = ("independent_exchange", "downfolded_from_excluded_orbitals", "derived_from_included_hopping")


def with_intersite_terms(
    kernel: InteractionKernel,
    *,
    density_bonds: Sequence[Tuple[int, int, Tuple[int, int], float]] = (),
    exchange_bonds: Sequence[Tuple[int, int, Tuple[int, int], float]] = (),
    exchange_origin: str | None = None,
    excluded_orbitals: Sequence[str] = (),
    orbital_labels: Sequence[str] | None = None,
    allow_double_counting_diagnostic: bool = False,
) -> InteractionKernel:
    r"""
    Adds inter-site interactions as *direct* terms (exchange / ladder terms are neglected):

      * `density_bonds = [(a, b, (R1, R2), V), ...]`: `V n_a(r) n_b(r + R)`, each bond once;
        `U^c_{(aa),(bb)}(q) += 2 V exp(2 pi i q.R)` (+ Hermitian conjugate), so for a square lattice
        `U^c(q) = U + 2 V(q)`, `V(q) = 2 V (cos q_x + cos q_y)`.
      * `exchange_bonds = [(a, b, (R1, R2), J), ...]`: `J S_a(r) . S_b(r + R)`;
        `U^s_{(aa),(bb)}(q) += -(J / 2) exp(2 pi i q.R)` (+ h.c.): for a vertical rung `J_perp` the
        layer-even / odd spin kernels are `U -/+ J_perp / 2`.

    In the Cooper channel these terms enter with their own bare vertex,
    `(1/2) dU^c + (3/2) dU^s` (singlet) or `(1/2) dU^c - (1/2) dU^s` (triplet) at `q = k' - k`,
    i.e. `-(3/4) J` / `+(1/4) J` for an interlayer singlet / triplet and `+V` for both.

    `exchange_origin` is mandatory with exchange bonds and decides double counting by where the
    exchange comes from, not by which orbitals exist:
      `"independent_exchange"` — allowed;
      `"downfolded_from_excluded_orbitals"` — allowed if `excluded_orbitals` are named and absent from the model;
      `"derived_from_included_hopping"` — refused (the same microscopic process would enter twice),
        unless `allow_double_counting_diagnostic=True`, which marks every result diagnostic-only.
    """
    pb = kernel.pairs
    meta = dict(kernel.metadata)
    if exchange_bonds:
        if exchange_origin not in J_PERP_ORIGINS:
            raise ValueError(f"exchange_origin must be one of {J_PERP_ORIGINS} when exchange bonds are given.")
        if exchange_origin == "downfolded_from_excluded_orbitals":
            names = [str(x) for x in excluded_orbitals]
            if not names:
                raise ValueError("Name the excluded_orbitals the exchange was downfolded from.")
            present = sorted(set(names) & set(str(x) for x in (orbital_labels or ())))
            if present:
                raise FluctuationPairingRefusal(
                    f"Orbitals {present} are declared as downfolded but are explicit in the model: the exchange would be double counted.",
                    {"reason": "exchange_double_counting", "orbitals": present},
                )
            meta["exchange_excluded_orbitals"] = names
        if exchange_origin == "derived_from_included_hopping":
            if not allow_double_counting_diagnostic:
                raise FluctuationPairingRefusal(
                    "An exchange derived from hoppings and interactions that are already in the model would put the same "
                    "microscopic process into the Hamiltonian twice. (This is an inconsistency of the input, not a statement "
                    "that RPA reproduces superexchange.) Pass allow_double_counting_diagnostic=True for a diagnostic-only run.",
                    {"reason": "exchange_double_counting", "origin": exchange_origin},
                )
            meta["diagnostic_only"] = True
        meta["exchange_origin"] = exchange_origin
        meta["exchange_treatment"] = "direct term in U^s plus bare Cooper vertex; exchange (ladder) terms neglected"
    if density_bonds:
        meta["intersite_density_treatment"] = "direct (Hartree) term in U^c plus bare Cooper vertex; exchange (Fock/ladder) terms neglected"
        prev_db = list(meta.get("intersite_density_bonds", ()))
        for a, b, r, v in density_bonds:
            rv = tuple(int(x) for x in np.asarray(r, dtype=np.int64).reshape(-1))
            prev_db.append((int(a), int(b), rv, float(v)))
        meta["intersite_density_bonds"] = prev_db
    if exchange_bonds:
        prev_eb = list(meta.get("intersite_exchange_bonds", ()))
        for a, b, r, j in exchange_bonds:
            rv = tuple(int(x) for x in np.asarray(r, dtype=np.int64).reshape(-1))
            prev_eb.append((int(a), int(b), rv, float(j)))
        meta["intersite_exchange_bonds"] = prev_eb
    terms: List[Tuple[int, int, np.ndarray, float, int]] = []
    for a, b, r, v in density_bonds:
        terms.append((pb.index(int(a), int(a)), pb.index(int(b), int(b)), np.asarray(r, dtype=np.float64).reshape(2), 2.0 * float(v), 1))
    for a, b, r, j in exchange_bonds:
        terms.append((pb.index(int(a), int(a)), pb.index(int(b), int(b)), np.asarray(r, dtype=np.float64).reshape(2), -0.5 * float(j), 0))
    previous = kernel.q_dependent
    p = pb.size

    def q_dependent(q_frac: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(q_frac, dtype=np.float64).reshape(-1, 2)
        d_s = np.zeros((q.shape[0], p, p), dtype=np.complex128)
        d_c = np.zeros((q.shape[0], p, p), dtype=np.complex128)
        if previous is not None:
            ps, pc = previous(q)
            d_s += np.asarray(ps)
            d_c += np.asarray(pc)
        for ia, ib, r, coeff, is_charge in terms:
            ph = coeff * np.exp(2.0j * math.pi * (q @ r))
            target = d_c if is_charge else d_s
            target[:, ia, ib] += ph
            target[:, ib, ia] += np.conj(ph)
        return d_s, d_c

    return InteractionKernel(
        pairs=pb,
        u_spin=kernel.u_spin,
        u_charge=kernel.u_charge,
        u_bare=kernel.u_bare,
        description=f"{kernel.description} + {len(density_bonds)} density bond(s) + {len(exchange_bonds)} exchange bond(s)",
        q_dependent=q_dependent,
        metadata=meta,
    )


def with_site_density_terms(
    kernel: InteractionKernel,
    orbital_site_indices: Sequence[int],
    site_density_bonds: Sequence[Tuple[int, int, Tuple[int, int], float]],
) -> InteractionKernel:
    """
    Expands site-level inter-site density-density repulsion `V_ij n_site_i(r) n_site_j(r + R)`
    (with `n_site_i = sum_{a in site i} n_a`) into orbital-pair density bonds and delegates to
    `with_intersite_terms(...)`, keeping RPA/FLEX `U^c(q)` and real-space `FermionGraphModel`
    cluster bonds identically synchronized.
    """
    site_ids = [int(s) for s in orbital_site_indices]
    site_to_orbs: Dict[int, List[int]] = {}
    for orb_idx, s_id in enumerate(site_ids):
        site_to_orbs.setdefault(s_id, []).append(orb_idx)

    orb_density_bonds: List[Tuple[int, int, Tuple[int, int], float]] = []
    for su, sv, r_vec, v_val in site_density_bonds:
        su_i, sv_i = int(su), int(sv)
        r_tup = (int(r_vec[0]), int(r_vec[1]))
        if su_i not in site_to_orbs:
            raise ValueError(f"site_u={su_i} not present in orbital_site_indices={site_ids!r}.")
        if sv_i not in site_to_orbs:
            raise ValueError(f"site_v={sv_i} not present in orbital_site_indices={site_ids!r}.")
        if su_i == sv_i and r_tup == (0, 0):
            raise ValueError(
                "site_density_bonds with site_u == site_v requires nonzero displacement R != (0, 0)."
            )
        vv = float(v_val)
        if abs(vv) <= 1.0e-15:
            continue
        for oa in site_to_orbs[su_i]:
            for ob in site_to_orbs[sv_i]:
                orb_density_bonds.append((oa, ob, r_tup, vv))

    return with_intersite_terms(kernel, density_bonds=orb_density_bonds)


# =============================================================================
# 3. Static bare susceptibility X0(q) (S2)
# =============================================================================


def _lindhard(xi_a: np.ndarray, xi_b: np.ndarray, kT: float) -> np.ndarray:
    """`L = -[f(xi_a) - f(xi_b)] / (xi_a - xi_b) >= 0`, with the degenerate limit `-f'(xi)`."""
    d = xi_a - xi_b
    xm = 0.5 * (xi_a + xi_b) / kT
    fm = _fermi(xm)
    deriv = fm * (1.0 - fm) / kT
    small = np.abs(d) < 1.0e-5 * kT
    safe = np.where(small, 1.0, d)
    quot = -(_fermi(xi_a / kT) - _fermi(xi_b / kT)) / safe
    return np.where(small, deriv, quot)


def _candidate_point_ops() -> List[np.ndarray]:
    """Integer 2x2 matrices of finite order acting on fractional `k` (covers square and hexagonal lattices)."""
    ops: List[np.ndarray] = []
    for a, b, c, d in itertools.product((-1, 0, 1), repeat=4):
        if a * d - b * c not in (1, -1):
            continue
        g = np.array([[a, b], [c, d]], dtype=np.int64)
        if np.array_equal(np.linalg.matrix_power(g, 12), np.eye(2, dtype=np.int64)):
            ops.append(g)
    return ops


def _mesh_permutation(g: np.ndarray, n1: int, n2: int) -> np.ndarray | None:
    """Flat index map `k_index -> index of g k` on the mesh, or None if the mesh is not invariant."""
    if n1 != n2 and (g[0, 1] != 0 or g[1, 0] != 0):
        return None
    i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    gi = (g[0, 0] * i + g[0, 1] * j) % n1
    gj = (g[1, 0] * i + g[1, 1] * j) % n2
    return (gi * n2 + gj).reshape(-1)


def detect_point_group(ns: NormalState, *, elementwise: bool = False, tol: float = 1.0e-6) -> List[np.ndarray]:
    """
    Point operations `g` (integer matrices on fractional `k`) detected numerically on the mesh.
    `elementwise=False`: band energies invariant, `eps_nu(g k) = eps_nu(k)` (used to classify gaps).
    `elementwise=True`: `H_0(g k) = H_0(k)` as matrices (then `X0(g q) = X0(q)` element by element).
    """
    n1, n2 = ns.nk
    scale = max(float(np.max(np.abs(ns.xi))), 1.0e-300)
    ref = ns.hamiltonian_on_mesh().reshape(n1 * n2, -1) if elementwise else ns.xi.reshape(n1 * n2, -1)
    out: List[np.ndarray] = []
    for g in _candidate_point_ops():
        perm = _mesh_permutation(g, n1, n2)
        if perm is None:
            continue
        if float(np.max(np.abs(ref[perm] - ref))) <= tol * scale:
            out.append(g)
    return out


@dataclass
class BareSusceptibility:
    """`X0[i, j]` is the pair-space matrix at `q = (i/n1, j/n2)`."""

    x0: np.ndarray  # (n1, n2, P, P)
    pairs: PairBasis
    kT: float
    n_q_total: int
    n_q_computed: int
    point_ops_used: int

    @property
    def reduction_ratio(self) -> float:
        return float(self.n_q_computed) / float(self.n_q_total)


def _x0_at_shift(a_conj: np.ndarray, ns: NormalState, pairs: PairBasis, s1: int, s2: int) -> np.ndarray:
    n1, n2 = ns.nk
    xi_q = np.roll(ns.xi, shift=(-s1, -s2), axis=(0, 1))
    b_q = np.roll(ns.evecs, shift=(-s1, -s2), axis=(0, 1))[:, :, pairs.second, :]
    lind = _lindhard(ns.xi[:, :, :, None], xi_q[:, :, None, :], ns.kT)
    x = a_conj[:, :, :, :, None] * b_q[:, :, :, None, :] * np.sqrt(np.maximum(lind, 0.0))[:, :, None, :, :]
    x = np.transpose(x, (2, 0, 1, 3, 4)).reshape(pairs.size, -1)
    return (x @ np.conj(x).T) / float(n1 * n2)


def bare_susceptibility(
    ns: NormalState,
    pairs: PairBasis | None = None,
    *,
    reduce_symmetry: bool = True,
    use_cpp: bool = True,
) -> BareSusceptibility:
    """
    Static `X0(q)` on the full `q` mesh. With `reduce_symmetry` only one `q` per orbit of the
    element-wise point group and of `q -> -q` (`X0(-q) = conj(X0(q))`) is computed.
    """
    pb = same_site_pairs(ns.orbital_site_indices) if pairs is None else pairs
    n1, n2 = ns.nk
    nq = n1 * n2
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        rep_q, orb_off, orb_tgt, orb_cj, n_ops = _build_q_orbit_tables(ns, reduce_symmetry)
        d_cpp = cpp_mod.compute_particle_hole_mesh_cpp(
            xi=np.ascontiguousarray(ns.xi, dtype=np.float64),
            evecs=np.ascontiguousarray(ns.evecs, dtype=np.complex128),
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            kT=float(ns.kT),
            eta=1.0,
            compute_x0=True,
            compute_y0=False,
            compute_y0_wide=False,
            rep_q_indices=rep_q,
            orbit_offsets=orb_off,
            orbit_targets=orb_tgt,
            orbit_conj=orb_cj,
        )
        return BareSusceptibility(
            x0=np.asarray(d_cpp["x0"], dtype=np.complex128),
            pairs=pb,
            kT=ns.kT,
            n_q_total=nq,
            n_q_computed=len(rep_q),
            point_ops_used=n_ops,
        )

    a_conj = np.conj(ns.evecs[:, :, pb.first, :])
    out = np.zeros((nq, pb.size, pb.size), dtype=np.complex128)
    done = np.zeros(nq, dtype=bool)
    perms: List[Tuple[np.ndarray, bool]] = []
    n_ops = 0
    if reduce_symmetry:
        ops = detect_point_group(ns, elementwise=True)
        n_ops = len(ops)
        minus = _mesh_permutation(-np.eye(2, dtype=np.int64), n1, n2)
        real_gauge = ns.real_gauge_violation() <= 1.0e-10
        for g in ops:
            perm = _mesh_permutation(g, n1, n2)
            if perm is None:
                continue
            perms.append((perm, False))
            if real_gauge:
                perms.append((minus[perm], True))
    n_computed = 0
    for iq in range(nq):
        if done[iq]:
            continue
        x0q = _x0_at_shift(a_conj, ns, pb, iq // n2, iq % n2)
        n_computed += 1
        out[iq] = x0q
        done[iq] = True
        for perm, conj in perms:
            jq = int(perm[iq])
            if not done[jq]:
                out[jq] = np.conj(x0q) if conj else x0q
                done[jq] = True
    return BareSusceptibility(
        x0=out.reshape(n1, n2, pb.size, pb.size),
        pairs=pb,
        kT=ns.kT,
        n_q_total=nq,
        n_q_computed=n_computed,
        point_ops_used=n_ops,
    )


def bare_susceptibility_at(ns: NormalState, pairs: PairBasis, q_frac: Sequence[float]) -> np.ndarray:
    """Exact `X0(q)` at an arbitrary `q` (diagonalizes `H_0(k + q)` on the mesh); used to audit interpolation."""
    n1, n2 = ns.nk
    q = np.asarray(q_frac, dtype=np.float64).reshape(2)
    eps_q, vec_q = np.linalg.eigh(ns.tb.bloch(_mesh_k(n1, n2) + q[None, :]))
    m = ns.num_orb
    xi_q = (eps_q - ns.mu).reshape(n1, n2, m)
    b_q = vec_q.reshape(n1, n2, m, m)[:, :, pairs.second, :]
    a_conj = np.conj(ns.evecs[:, :, pairs.first, :])
    lind = _lindhard(ns.xi[:, :, :, None], xi_q[:, :, None, :], ns.kT)
    x = a_conj[:, :, :, :, None] * b_q[:, :, :, None, :] * np.sqrt(np.maximum(lind, 0.0))[:, :, None, :, :]
    x = np.transpose(x, (2, 0, 1, 3, 4)).reshape(pairs.size, -1)
    return (x @ np.conj(x).T) / float(n1 * n2)


def audit_bare_susceptibility(x0: np.ndarray, pairs: PairBasis, *, tol: float = 1.0e-9) -> Dict[str, Any]:
    """Hermiticity, positivity, `X0(-q) = conj(X0(q))` and the pair-transposition identity of `X0`."""
    n1, n2 = x0.shape[:2]
    scale = max(float(np.max(np.abs(x0))), 1.0e-300)
    herm = float(np.max(np.abs(x0 - np.conj(np.swapaxes(x0, -1, -2))))) / scale
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (x0 + np.conj(np.swapaxes(x0, -1, -2)))))) / scale
    i = (-np.arange(n1)) % n1
    j = (-np.arange(n2)) % n2
    x0_minus = x0[i][:, j]
    inv = float(np.max(np.abs(x0_minus - np.conj(x0)))) / scale
    tr = pairs.transpose
    transposed = np.swapaxes(x0_minus[:, :, tr][:, :, :, tr], -1, -2)  # X0_{tau Q, tau P}(-q)
    pair_t = float(np.max(np.abs(transposed - x0))) / scale
    checks = {
        "hermiticity_rel": herm,
        "min_eigenvalue_rel": min_eig,
        "minus_q_conjugation_rel": inv,
        "pair_transposition_rel": pair_t,
    }
    passed = herm <= tol and min_eig >= -tol and inv <= tol and pair_t <= tol
    return {"checks": checks, "tolerance": float(tol), "passed": bool(passed)}


# =============================================================================
# 4. RPA, Stoner factors and instability reports (S2)
# =============================================================================


@dataclass
class InstabilityReport:
    """Leading particle-hole eigenmode of one channel at the wave vector where its Stoner factor peaks."""

    channel: str  # "spin" | "charge"
    alpha: float
    q_frac: Tuple[float, float]
    mode: np.ndarray  # pair-space eigenvector (density-matrix response pattern), unit norm
    density_weights: Dict[str, float]  # |mode|^2 on the (a, a) pairs, by orbital label
    density_amplitudes: Dict[str, complex]
    unstable: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "alpha": self.alpha,
            "q_frac": list(self.q_frac),
            "density_weights": dict(self.density_weights),
            "density_amplitudes": {k: [float(np.real(v)), float(np.imag(v))] for k, v in self.density_amplitudes.items()},
            "unstable": self.unstable,
            "note": self.note,
        }


@dataclass
class RPAResult:
    stable: bool
    alpha_spin: float
    alpha_charge: float
    spin_mode: InstabilityReport
    charge_mode: InstabilityReport
    chi_spin: np.ndarray | None  # (n1, n2, P, P); None when refused
    chi_charge: np.ndarray | None
    pairs: PairBasis
    warnings: List[str] = field(default_factory=list)

    @property
    def instabilities(self) -> List[InstabilityReport]:
        return [m for m in (self.spin_mode, self.charge_mode) if m.unstable]


def _sqrt_psd(x0: np.ndarray) -> np.ndarray:
    d, v = np.linalg.eigh(0.5 * (x0 + np.conj(np.swapaxes(x0, -1, -2))))
    return (v * np.sqrt(np.maximum(d, 0.0))[..., None, :]) @ np.conj(np.swapaxes(v, -1, -2))


def _q_grid(n1: int, n2: int) -> np.ndarray:
    return _mesh_k(n1, n2).reshape(n1, n2, 2)


def _stoner_spectra(x0: np.ndarray, kernel: InteractionKernel) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n1, n2 = x0.shape[:2]
    u_s, u_c = kernel.matrices_at(_q_grid(n1, n2))
    root = _sqrt_psd(x0)
    h_s = root @ u_s @ root
    h_c = -(root @ u_c @ root)
    h_s = 0.5 * (h_s + np.conj(np.swapaxes(h_s, -1, -2)))
    h_c = 0.5 * (h_c + np.conj(np.swapaxes(h_c, -1, -2)))
    return root, h_s, h_c, u_s, u_c


def stoner_factors(x0: np.ndarray, kernel: InteractionKernel) -> Tuple[float, float]:
    """`(alpha_S, alpha_C)`: largest eigenvalues of `X0 U^s` and `-X0 U^c` over the `q` mesh."""
    _root, h_s, h_c, _us, _uc = _stoner_spectra(x0, kernel)
    return float(np.max(np.linalg.eigvalsh(h_s))), float(np.max(np.linalg.eigvalsh(h_c)))


def scale_kernel_to_stoner(x0: np.ndarray, kernel: InteractionKernel, alpha_target: float) -> Tuple[InteractionKernel, float]:
    """
    Rescales the whole interaction so that `alpha_S = alpha_target`. With the bare `X0` the Stoner
    factor is linear in the overall interaction scale, so no iteration is needed.
    """
    a_s, _a_c = stoner_factors(x0, kernel)
    if not (a_s > 0.0):
        raise FluctuationPairingRefusal(
            "alpha_S <= 0: the spin channel is not enhanced, so it cannot be scaled to a target Stoner factor.",
            {"reason": "non_positive_alpha_spin", "alpha_spin": a_s},
        )
    s = float(alpha_target) / a_s
    return kernel.scaled(s), s


def _mode_report(
    channel: str,
    alphas: np.ndarray,
    vecs: np.ndarray,
    root: np.ndarray,
    pairs: PairBasis,
    labels: Sequence[str],
    unstable_at: float,
) -> InstabilityReport:
    n1, n2 = alphas.shape[:2]
    flat = int(np.argmax(alphas[:, :, -1]))
    i, j = flat // n2, flat % n2
    alpha = float(alphas[i, j, -1])
    mode = root[i, j] @ vecs[i, j, :, -1]
    nrm = float(np.linalg.norm(mode))
    mode = mode / nrm if nrm > 0.0 else mode
    dens = pairs.density_indices()
    pivot = mode[dens][int(np.argmax(np.abs(mode[dens])))] if dens.size else 1.0
    if abs(pivot) > 0.0:
        mode = mode * (abs(pivot) / pivot)
    weights = {str(labels[a]): float(abs(mode[dens[a]]) ** 2) for a in range(len(dens))}
    amps = {str(labels[a]): complex(mode[dens[a]]) for a in range(len(dens))}
    unstable = bool(alpha >= unstable_at)
    note = (
        f"{channel} instability of the paramagnetic state within RPA (mean-field estimate)"
        if unstable
        else f"leading {channel} particle-hole mode (stable)"
    )
    return InstabilityReport(
        channel=channel,
        alpha=alpha,
        q_frac=(i / float(n1), j / float(n2)),
        mode=mode,
        density_weights=weights,
        density_amplitudes=amps,
        unstable=unstable,
        note=note,
    )


def rpa_susceptibility(
    x0: np.ndarray | BareSusceptibility,
    kernel: InteractionKernel,
    *,
    orbital_labels: Sequence[str] | None = None,
    warn_threshold: float = 0.98,
) -> RPAResult:
    """
    Solves `chi_s = (1 - X0 U^s)^{-1} X0` and `chi_c = (1 + X0 U^c)^{-1} X0` on the mesh. If
    `alpha_S >= 1` or `alpha_C >= 1`, `chi_spin` / `chi_charge` are `None` (refused) and the unstable
    channel(s) are returned as `InstabilityReport`s in `result.instabilities`.
    """
    arr = x0.x0 if isinstance(x0, BareSusceptibility) else np.asarray(x0)
    pairs = kernel.pairs
    labels = [f"orb{a}" for a in range(pairs.num_orb)] if orbital_labels is None else list(orbital_labels)
    root, h_s, h_c, _us, _uc = _stoner_spectra(arr, kernel)
    al_s, v_s = np.linalg.eigh(h_s)
    al_c, v_c = np.linalg.eigh(h_c)
    spin_mode = _mode_report("spin", al_s, v_s, root, pairs, labels, 1.0)
    charge_mode = _mode_report("charge", al_c, v_c, root, pairs, labels, 1.0)
    warnings: List[str] = []
    for m in (spin_mode, charge_mode):
        if (not m.unstable) and m.alpha > warn_threshold:
            warnings.append(
                f"alpha_{m.channel} = {m.alpha:.4f} > {warn_threshold}: close to a Stoner instability; "
                "eigenvalues are dominated by the proximity to the instability."
            )
    stable = not (spin_mode.unstable or charge_mode.unstable)
    chi_s = chi_c = None
    if stable:
        eye = np.eye(pairs.size, dtype=np.complex128)
        chi_s = root @ np.linalg.solve(eye - h_s, root)
        chi_c = root @ np.linalg.solve(eye - h_c, root)
    return RPAResult(
        stable=stable,
        alpha_spin=spin_mode.alpha,
        alpha_charge=charge_mode.alpha,
        spin_mode=spin_mode,
        charge_mode=charge_mode,
        chi_spin=chi_s,
        chi_charge=chi_c,
        pairs=pairs,
        warnings=warnings,
    )


def audit_rpa_equations(x0: np.ndarray, kernel: InteractionKernel, chi_spin: np.ndarray, chi_charge: np.ndarray, *, tol: float = 1.0e-9) -> Dict[str, Any]:
    """Residuals of `(1 - X0 U^s) chi_s = X0` and `(1 + X0 U^c) chi_c = X0` (detects swapped channels / signs)."""
    n1, n2 = x0.shape[:2]
    u_s, u_c = kernel.matrices_at(_q_grid(n1, n2))
    scale = max(float(np.max(np.abs(x0))), 1.0e-300)
    r_s = float(np.max(np.abs(chi_spin - x0 @ u_s @ chi_spin - x0))) / scale
    r_c = float(np.max(np.abs(chi_charge + x0 @ u_c @ chi_charge - x0))) / scale
    return {"spin_residual_rel": r_s, "charge_residual_rel": r_c, "tolerance": float(tol), "passed": bool(r_s <= tol and r_c <= tol)}


def physical_susceptibilities(chi_spin: np.ndarray, chi_charge: np.ndarray, pairs: PairBasis) -> Dict[str, np.ndarray]:
    """
    Density-density blocks (orbital x orbital) on the mesh:
    `spin_zz = chi_s[(aa),(bb)] / 2` (response of `S^z`), `charge = 2 chi_c[(aa),(bb)]` (response of `n`).
    """
    d = pairs.density_indices()
    cs = chi_spin[..., d, :][..., :, d]
    cc = chi_charge[..., d, :][..., :, d]
    return {"spin_zz": 0.5 * cs, "charge": 2.0 * cc}


def permutation_parity_blocks(mat: np.ndarray, permutation: Sequence[int]) -> Dict[str, Any]:
    """
    Splits orbital-space matrices `mat[..., a, b]` into even / odd blocks of an involutive orbital
    permutation (e.g. layer exchange `(1, 0)`), returning the blocks and the residual mixing.
    """
    perm = np.asarray(permutation, dtype=np.int64)
    m = perm.shape[0]
    p_mat = np.zeros((m, m), dtype=np.float64)
    p_mat[np.arange(m), perm] = 1.0
    if not np.allclose(p_mat @ p_mat, np.eye(m)):
        raise ValueError("permutation must be an involution.")
    w, v = np.linalg.eigh(p_mat)
    even, odd = v[:, w > 0.0], v[:, w < 0.0]
    ee = np.conj(even.T) @ mat @ even
    oo = np.conj(odd.T) @ mat @ odd
    eo = np.conj(even.T) @ mat @ odd
    scale = max(float(np.max(np.abs(mat))), 1.0e-300)
    mixing = float(np.max(np.abs(eo))) / scale if eo.size else 0.0
    return {"even": ee, "odd": oo, "mixing_rel": mixing}


def stoner_temperature_scan(
    wtb: WannierTightBinding,
    kernel_for_state: Callable[[NormalState], InteractionKernel],
    kT_values: Sequence[float],
    *,
    nk: int | Tuple[int, int] = 32,
    density: float | None = None,
    mu: float | None = None,
) -> Dict[str, Any]:
    """`alpha_S(T)` and `alpha_C(T)` and, if crossed, the linearly interpolated `kT` where `alpha = 1` (RPA mean field)."""
    kts = [float(v) for v in kT_values]
    a_s: List[float] = []
    a_c: List[float] = []
    for kt in kts:
        ns = normal_state(wtb, nk=nk, kT=kt, density=density, mu=mu)
        kern = kernel_for_state(ns)
        s, c = stoner_factors(bare_susceptibility(ns, kern.pairs).x0, kern)
        a_s.append(s)
        a_c.append(c)

    def crossing(vals: List[float]) -> float | None:
        order = np.argsort(kts)
        best = None
        for lo, hi in zip(order[:-1], order[1:]):
            if (vals[lo] - 1.0) * (vals[hi] - 1.0) <= 0.0 and vals[lo] != vals[hi]:
                x = kts[lo] + (1.0 - vals[lo]) * (kts[hi] - kts[lo]) / (vals[hi] - vals[lo])
                best = x if best is None else max(best, x)
        return best

    return {
        "kT": kts,
        "alpha_spin": a_s,
        "alpha_charge": a_c,
        "kT_alpha_spin_equals_1": crossing(a_s),
        "kT_alpha_charge_equals_1": crossing(a_c),
        "note": "RPA mean-field instability estimate; not a transition temperature of the real material.",
    }


# =============================================================================
# 5. Real-space RPA on finite clusters (public; used for ED checks and disordered clusters)
# =============================================================================


def real_space_bare_susceptibility(
    h1: np.ndarray,
    *,
    n_occ: int | None = None,
    kT: float | None = None,
    mu: float | None = None,
) -> np.ndarray:
    """
    Site-diagonal static bubble per spin `X0[i, j]` of a finite cluster with one-body matrix `h1`:
    canonical `T = 0` with `n_occ` filled levels per spin (closed shell required), or grand
    canonical at `kT`, `mu`.
    """
    h = np.asarray(h1)
    eps, phi = np.linalg.eigh(0.5 * (h + np.conj(h.T)))
    if n_occ is not None:
        n = int(n_occ)
        if not (0 < n < eps.shape[0]):
            raise ValueError("n_occ must leave at least one occupied and one empty level.")
        gap = float(eps[n] - eps[n - 1])
        if gap <= 1.0e-9 * max(1.0, float(np.max(np.abs(eps)))):
            raise FluctuationPairingRefusal(
                "Open shell: the T = 0 canonical bubble needs a non-degenerate closed-shell ground state.",
                {"reason": "open_shell", "gap": gap},
            )
        occ = np.arange(eps.shape[0]) < n
        de = eps[None, :] - eps[:, None]  # eps_nu - eps_mu
        lind = np.where(occ[:, None] & (~occ)[None, :], 1.0 / np.where(de == 0.0, 1.0, de), 0.0)
        lind = lind + lind.T
    else:
        if kT is None or mu is None:
            raise ValueError("Give n_occ (T = 0) or both kT and mu.")
        xi = eps - float(mu)
        lind = _lindhard(xi[:, None], xi[None, :], float(kT))
    m = np.conj(phi)[:, :, None] * phi[:, None, :]  # (site, mu, nu) = conj(phi_{i mu}) phi_{i nu}
    return np.einsum("mn,imn,jmn->ij", lind, m, np.conj(m))


def real_space_rpa(
    h1: np.ndarray,
    u_spin: np.ndarray,
    u_charge: np.ndarray,
    *,
    n_occ: int | None = None,
    kT: float | None = None,
    mu: float | None = None,
) -> Dict[str, Any]:
    """
    RPA on a finite cluster in the site-density basis (`u_spin`, `u_charge` are site x site matrices,
    e.g. `diag(U)` for Hubbard). Linear response to a site potential `v` (`H' = sum_i v_i n_i`):
    `delta n = -2 chi_charge v`; to a Zeeman-like `+/- v` on up/down: `delta (n_up - n_dn) = -2 chi_spin v`.
    """
    x0 = real_space_bare_susceptibility(h1, n_occ=n_occ, kT=kT, mu=mu)
    us = np.asarray(u_spin, dtype=np.complex128)
    uc = np.asarray(u_charge, dtype=np.complex128)
    root = _sqrt_psd(x0)
    h_s = root @ us @ root
    h_c = -(root @ uc @ root)
    a_s = float(np.max(np.linalg.eigvalsh(0.5 * (h_s + np.conj(h_s.T)))))
    a_c = float(np.max(np.linalg.eigvalsh(0.5 * (h_c + np.conj(h_c.T)))))
    out: Dict[str, Any] = {"x0": x0, "alpha_spin": a_s, "alpha_charge": a_c, "stable": bool(a_s < 1.0 and a_c < 1.0)}
    if out["stable"]:
        eye = np.eye(x0.shape[0], dtype=np.complex128)
        out["chi_spin"] = np.linalg.solve(eye - x0 @ us, x0)
        out["chi_charge"] = np.linalg.solve(eye + x0 @ uc, x0)
    else:
        out["chi_spin"] = None
        out["chi_charge"] = None
    return out


# =============================================================================
# 6. Fermi surface (S4)
# =============================================================================


@dataclass
class FermiSurface:
    k: np.ndarray  # (n, 2) fractional, in [0, 1)
    band: np.ndarray  # (n,)
    weight: np.ndarray  # (n,) dl / |grad xi|; sum = DOS per spin and unit cell
    length: np.ndarray  # (n,) segment length dl (fractional units); velocity = length / weight
    evec: np.ndarray  # (n, M) eigenvector of the band at k
    xi: np.ndarray  # (n,) residual xi at the point (should be ~ 0)
    partner: np.ndarray  # (n,) index of the point at -k (same band)
    sheet: np.ndarray  # (n,) connected-sheet label
    nk_fs: Tuple[int, int]
    min_band_splitting: float

    @property
    def size(self) -> int:
        return int(self.k.shape[0])

    @property
    def dos(self) -> float:
        return float(np.sum(self.weight))


def _wrap_diff(d: np.ndarray) -> np.ndarray:
    return d - np.round(d)


def fermi_surface(ns: NormalState, *, nk_fs: int | Tuple[int, int] = 24, real_gauge_tol: float = 1.0e-6) -> FermiSurface:
    """
    Fermi-surface points and weights by the linear-triangle method. Every mesh square is cut into
    four triangles around its centre, so the point set keeps the point-group symmetry of the mesh
    and is closed under `k -> -k`.

    `real_gauge_tol` bounds `NormalState.real_gauge_violation()`, the size of
    `H_0(-k) - conj(H_0(k))` relative to the largest element of `H_0`. A Hamiltonian from a band
    calculation carries a residue of order `1e-9`; a complex orbital gauge gives a value of order one.
    """
    f1, f2 = (int(nk_fs), int(nk_fs)) if isinstance(nk_fs, (int, np.integer)) else (int(nk_fs[0]), int(nk_fs[1]))
    tb = ns.tb
    m = tb.num_orb
    violation = ns.real_gauge_violation()
    if violation > float(real_gauge_tol):
        raise FluctuationPairingRefusal(
            f"H_0(-k) != conj(H_0(k)) (relative violation {violation:.2e} > real_gauge_tol = {float(real_gauge_tol):.1e}): "
            "complex orbital gauges (or broken time reversal) are not supported by the "
            "time-reversed-pair projection; rotate the orbitals to a real gauge.",
            {"reason": "complex_orbital_gauge", "violation": violation, "real_gauge_tol": float(real_gauge_tol)},
        )
    corners = np.linalg.eigvalsh(tb.bloch(_mesh_k(f1, f2))).reshape(f1, f2, m) - ns.mu
    centres_k = _mesh_k(f1, f2) + np.array([0.5 / f1, 0.5 / f2])[None, :]
    centres = np.linalg.eigvalsh(tb.bloch(centres_k)).reshape(f1, f2, m) - ns.mu
    # eps(-k) = eps(k) holds only to rounding; enforce it exactly so the point set is closed under k -> -k
    ci, cj = (-np.arange(f1)) % f1, (-np.arange(f2)) % f2
    corners = 0.5 * (corners + corners[ci][:, cj])
    centres = 0.5 * (centres + centres[::-1, ::-1])
    c00 = corners
    c10 = np.roll(corners, -1, axis=0)
    c01 = np.roll(corners, -1, axis=1)
    c11 = np.roll(c10, -1, axis=1)
    ii, jj = np.meshgrid(np.arange(f1), np.arange(f2), indexing="ij")
    p00 = np.stack([ii / f1, jj / f2], axis=-1)
    p10 = np.stack([(ii + 1) / f1, jj / f2], axis=-1)
    p01 = np.stack([ii / f1, (jj + 1) / f2], axis=-1)
    p11 = np.stack([(ii + 1) / f1, (jj + 1) / f2], axis=-1)
    pc = np.stack([(ii + 0.5) / f1, (jj + 0.5) / f2], axis=-1)
    tri_pos = np.stack(
        [
            np.stack([p00, p10, pc], axis=-2),
            np.stack([p10, p11, pc], axis=-2),
            np.stack([p11, p01, pc], axis=-2),
            np.stack([p01, p00, pc], axis=-2),
        ],
        axis=2,
    ).reshape(-1, 3, 2)

    k_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []
    l_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []
    for nu in range(m):
        tri_val = np.stack(
            [
                np.stack([c00[..., nu], c10[..., nu], centres[..., nu]], axis=-1),
                np.stack([c10[..., nu], c11[..., nu], centres[..., nu]], axis=-1),
                np.stack([c11[..., nu], c01[..., nu], centres[..., nu]], axis=-1),
                np.stack([c01[..., nu], c00[..., nu], centres[..., nu]], axis=-1),
            ],
            axis=2,
        ).reshape(-1, 3)
        pos = tri_val > 0.0
        n_pos = pos.sum(axis=1)
        cross = (n_pos == 1) | (n_pos == 2)
        if not bool(np.any(cross)):
            continue
        v = tri_val[cross]
        p = tri_pos[cross]
        sgn = pos[cross]
        odd_is_pos = n_pos[cross] == 1
        odd = np.argmax(np.where(odd_is_pos[:, None], sgn, ~sgn), axis=1)
        rows = np.arange(v.shape[0])
        a1 = (odd + 1) % 3
        a2 = (odd + 2) % 3
        v0, v1, v2 = v[rows, odd], v[rows, a1], v[rows, a2]
        q0, q1, q2 = p[rows, odd], p[rows, a1], p[rows, a2]
        x1 = q0 + (v0 / (v0 - v1))[:, None] * (q1 - q0)
        x2 = q0 + (v0 / (v0 - v2))[:, None] * (q2 - q0)
        length = np.linalg.norm(x2 - x1, axis=1)
        e1, e2 = q1 - q0, q2 - q0
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        gx = ((v1 - v0) * e2[:, 1] - (v2 - v0) * e1[:, 1]) / det
        gy = (-(v1 - v0) * e2[:, 0] + (v2 - v0) * e1[:, 0]) / det
        grad = np.hypot(gx, gy)
        ok = (length > 1.0e-13) & (grad > 0.0)
        k_list.append(np.mod(0.5 * (x1 + x2)[ok], 1.0))
        w_list.append((length / np.where(grad > 0.0, grad, 1.0))[ok])
        l_list.append(length[ok])
        b_list.append(np.full(int(np.sum(ok)), nu, dtype=np.int64))
    if not k_list:
        raise FluctuationPairingRefusal("No Fermi surface: the chemical potential lies outside all bands.", {"reason": "no_fermi_surface"})
    k = np.concatenate(k_list)
    w = np.concatenate(w_list)
    seg = np.concatenate(l_list)
    band = np.concatenate(b_list)
    n = k.shape[0]
    eps, vec = np.linalg.eigh(tb.bloch(k))
    evec = vec[np.arange(n), :, band]
    xi = eps[np.arange(n), band] - ns.mu
    # Degenerate bands: the eigenbasis returned by the diagonalization is arbitrary inside a degenerate
    # group. Fix it canonically by diagonalizing the (real, diagonal) orbital-index operator inside the
    # group, which selects site/block-localized states whenever the degenerate states live on different
    # sites. The r-th band of the group (by band index) takes the r-th state (by orbital-index value).
    deg_tol = 1.0e-8 * max(float(np.max(np.abs(eps))), 1.0e-300)
    close = np.abs(eps - eps[np.arange(n), band][:, None]) <= deg_tol
    orbital_index = np.arange(m, dtype=np.float64)
    for i in np.nonzero(close.sum(axis=1) > 1)[0]:
        group = np.nonzero(close[i])[0]
        sub = vec[i][:, group]
        _val, rot = np.linalg.eigh(np.conj(sub.T) @ (orbital_index[:, None] * sub))
        evec[i] = (sub @ rot)[:, int(np.nonzero(group == band[i])[0][0])]
    splitting = np.abs(eps - eps[np.arange(n), band][:, None])
    splitting[np.arange(n), band] = np.inf
    min_split = float(np.min(splitting)) if m > 1 else float("inf")

    partner = np.full(n, -1, dtype=np.int64)
    sheet = np.full(n, -1, dtype=np.int64)
    next_sheet = 0
    link = 1.05 * max(1.0 / f1, 1.0 / f2)
    for nu in np.unique(band):
        idx = np.nonzero(band == nu)[0]
        kk = k[idx]
        d_sum = np.max(np.abs(_wrap_diff(kk[:, None, :] + kk[None, :, :])), axis=2)
        j_best = np.argmin(d_sum, axis=1)
        if float(np.max(d_sum[np.arange(idx.size), j_best])) > 1.0e-7:
            raise FluctuationPairingRefusal(
                "The Fermi-surface point set is not closed under k -> -k (time-reversal symmetry required).",
                {"reason": "fermi_surface_not_inversion_symmetric"},
            )
        partner[idx] = idx[j_best]
        adj = np.linalg.norm(_wrap_diff(kk[:, None, :] - kk[None, :, :]), axis=2) < link
        label = np.full(idx.size, -1, dtype=np.int64)
        for start in range(idx.size):
            if label[start] >= 0:
                continue
            label[start] = next_sheet
            frontier = [start]
            while frontier:
                cur = frontier.pop()
                for nb in np.nonzero(adj[cur] & (label < 0))[0]:
                    label[nb] = next_sheet
                    frontier.append(int(nb))
            next_sheet += 1
        sheet[idx] = label
    w = 0.5 * (w + w[partner])
    seg = 0.5 * (seg + seg[partner])
    # time-reversed partners are defined, not diagonalized independently: u(-k) = conj(u(k))
    first = np.nonzero(np.arange(n) < partner)[0]
    evec[partner[first]] = np.conj(evec[first])
    return FermiSurface(
        k=k, band=band, weight=w, length=seg, evec=evec, xi=xi, partner=partner, sheet=sheet, nk_fs=(f1, f2), min_band_splitting=min_split
    )


def fermi_surface_topology(ns: NormalState, fs: FermiSurface, *, slow_velocity_ratio: float = 0.15) -> Dict[str, Any]:
    """
    Topology and velocity audit of the Fermi surface: sheets per band, bands without a Fermi surface,
    band fillings (Luttinger areas), and the smallest Fermi velocity. The projection weight is
    `1 / v_F`, so a small `v_F` (van Hove point on or near the Fermi surface) makes the projected
    eigenvalues ill-conditioned; a change of the sheet count along a parameter scan is a Lifshitz
    transition and must not be read as a mere change of the pairing interaction.
    """
    n_band = ns.xi.shape[-1]
    velocity = fs.length / fs.weight
    f = _fermi(ns.xi / ns.kT)
    fillings = [2.0 * float(np.mean(f[:, :, nu])) for nu in range(n_band)]
    sheets_per_band = [int(np.unique(fs.sheet[fs.band == nu]).size) for nu in range(n_band)]
    sheet_dos = {int(sh): float(np.sum(fs.weight[fs.sheet == sh])) for sh in np.unique(fs.sheet)}
    v_min = float(np.min(velocity))
    v_med = float(np.median(velocity))
    edge_distance = [float(min(abs(ns.xi[:, :, nu].min()), abs(ns.xi[:, :, nu].max()))) for nu in range(n_band)]
    near_vh = bool(v_min < slow_velocity_ratio * v_med)
    return {
        "n_sheets": int(np.unique(fs.sheet).size),
        "sheets_per_band": sheets_per_band,
        "bands_without_fermi_surface": [nu for nu in range(n_band) if sheets_per_band[nu] == 0],
        "band_fillings": fillings,
        "dos_per_sheet": sheet_dos,
        "min_fermi_velocity": v_min,
        "median_fermi_velocity": v_med,
        "min_over_median_velocity": v_min / v_med if v_med > 0.0 else 0.0,
        "band_edge_distance_from_mu": edge_distance,
        "near_van_hove": near_vh,
    }


# =============================================================================
# 7. Pairing vertex (S3)
# =============================================================================


def _bilinear(grid: np.ndarray, q_frac: np.ndarray) -> np.ndarray:
    """Periodic bilinear interpolation of `grid[(n1, n2, ...)]` at fractional `q_frac[(..., 2)]`."""
    n1, n2 = grid.shape[:2]
    x = np.mod(q_frac[..., 0], 1.0) * n1
    y = np.mod(q_frac[..., 1], 1.0) * n2
    i0 = np.floor(x).astype(np.int64)
    j0 = np.floor(y).astype(np.int64)
    fx = (x - i0)[..., None, None]
    fy = (y - j0)[..., None, None]
    i0 %= n1
    j0 %= n2
    i1 = (i0 + 1) % n1
    j1 = (j0 + 1) % n2
    return (
        (1.0 - fx) * (1.0 - fy) * grid[i0, j0]
        + fx * (1.0 - fy) * grid[i1, j0]
        + (1.0 - fx) * fy * grid[i0, j1]
        + fx * fy * grid[i1, j1]
    )


@dataclass
class PairingVertex:
    """Fermi-surface vertex `Gamma[i, j] = Gamma(k' = k_i, k = k_j)` and its three contributions."""

    channel: str
    total: np.ndarray
    bare: np.ndarray  # local interaction
    spin: np.ndarray  # fluctuation exchange, spin channel
    charge: np.ndarray  # fluctuation exchange, charge channel
    intersite: np.ndarray  # bare vertex of the inter-site direct terms (V, J_perp)
    hermiticity_error: float
    imaginary_part_max: float


def _symmetrize_channel(g1: np.ndarray, partner: np.ndarray, channel: str) -> np.ndarray:
    sign = 1.0 if channel == "singlet" else -1.0
    return 0.5 * (g1 + sign * g1[:, partner])


def pairing_vertex(
    fs: FermiSurface,
    x0: np.ndarray | BareSusceptibility,
    kernel: InteractionKernel,
    *,
    channel: str = "singlet",
    max_chunk_bytes: int = 256 * 1024 * 1024,
    use_cpp: bool = True,
) -> PairingVertex:
    """
    Builds the singlet or triplet Fermi-surface vertex. `X0` is interpolated bilinearly to
    `q = k' - k` and the RPA is solved at each `q` (the bare bubble is smoother than `chi`).
    """
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    grid = x0.x0 if isinstance(x0, BareSusceptibility) else np.asarray(x0)
    pairs = kernel.pairs
    p = pairs.size
    n = fs.size
    u_s, u_c, u_b = kernel.u_spin, kernel.u_charge, kernel.u_bare

    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and n > 0:
        can_qdep = True
        du_s_fs = None
        du_c_fs = None
        if kernel.q_dependent is not None:
            if 16 * 2 * n * n * p * p <= int(max_chunk_bytes):
                q_all = (fs.k[:, None, :] - fs.k[None, :, :]).reshape(-1, 2)
                ds_raw, dc_raw = kernel.q_dependent(q_all)
                du_s_fs = np.ascontiguousarray(ds_raw, dtype=np.complex128).reshape(n, n, p, p)
                du_c_fs = np.ascontiguousarray(dc_raw, dtype=np.complex128).reshape(n, n, p, p)
            else:
                can_qdep = False
        if can_qdep:
            rc = cpp_mod.fermi_surface_vertices_cpp(
                x0_dyn=np.ascontiguousarray(grid[None, ...], dtype=np.complex128),
                k_fs=np.ascontiguousarray(fs.k, dtype=np.float64),
                evec_fs=np.ascontiguousarray(fs.evec, dtype=np.complex128),
                partner_fs=[int(x) for x in fs.partner],
                pair_first=[int(x) for x in pairs.first],
                pair_second=[int(x) for x in pairs.second],
                pair_transpose=[int(x) for x in pairs.transpose],
                u_spin=np.ascontiguousarray(u_s, dtype=np.complex128),
                u_charge=np.ascontiguousarray(u_c, dtype=np.complex128),
                u_bare=np.ascontiguousarray(u_b, dtype=np.complex128),
                du_spin_fs=du_s_fs,
                du_charge_fs=du_c_fs,
                channel_is_singlet=(ch == "singlet"),
                compute_pairing=True,
                compute_normal=False,
                return_complex_static=True,
            )
            return PairingVertex(
                channel=ch,
                total=np.asarray(rc["static_total"], dtype=np.complex128),
                bare=np.asarray(rc["static_bare"], dtype=np.complex128),
                spin=np.asarray(rc["static_spin"], dtype=np.complex128),
                charge=np.asarray(rc["static_charge"], dtype=np.complex128),
                intersite=np.asarray(rc["static_intersite"], dtype=np.complex128),
                hermiticity_error=float(rc["max_hermiticity_error"]),
                imaginary_part_max=float(rc["max_imaginary_part"]),
            )

    c_spin, c_charge = (1.5, -0.5) if ch == "singlet" else (-0.5, -0.5)
    c_inter_spin = 1.5 if ch == "singlet" else -0.5
    eye = np.eye(p, dtype=np.complex128)
    g_inter = np.zeros((n, n), dtype=np.complex128)
    g_bare = np.zeros((n, n), dtype=np.complex128)
    g_spin = np.zeros((n, n), dtype=np.complex128)
    g_charge = np.zeros((n, n), dtype=np.complex128)
    rows_per_chunk = max(1, int(max_chunk_bytes // max(1, 16 * 6 * n * p * p)))
    u_out = np.conj(fs.evec[:, pairs.second])  # conj(u_{p2}(k_i))  (outgoing k')
    u_in = fs.evec[:, pairs.first]  # u_{p1}(k_j)        (incoming k)
    for start in range(0, n, rows_per_chunk):
        stop = min(n, start + rows_per_chunk)
        q = fs.k[start:stop, None, :] - fs.k[None, :, :]
        x0q = _bilinear(grid, q)
        w = u_out[start:stop, None, :] * u_in[None, :, :]  # (rows, n, P)
        w_t = np.conj(w[:, :, pairs.transpose])
        us_q, uc_q = u_s, u_c
        if kernel.q_dependent is not None:
            d_s, d_c = kernel.q_dependent(q.reshape(-1, 2))
            d_s = np.asarray(d_s).reshape(q.shape[:2] + (p, p))
            d_c = np.asarray(d_c).reshape(q.shape[:2] + (p, p))
            us_q, uc_q = u_s + d_s, u_c + d_c
            g_inter[start:stop] = np.einsum("ijp,ijpq,ijq->ij", w, c_inter_spin * d_s + 0.5 * d_c, w_t)
        chi_s = np.linalg.solve(eye - x0q @ us_q, x0q)
        chi_c = np.linalg.solve(eye + x0q @ uc_q, x0q)
        phi_s = us_q @ chi_s @ us_q
        phi_c = uc_q @ chi_c @ uc_q
        g_bare[start:stop] = np.einsum("ijp,pq,ijq->ij", w, u_b, w_t)
        g_spin[start:stop] = c_spin * np.einsum("ijp,ijpq,ijq->ij", w, phi_s, w_t)
        g_charge[start:stop] = c_charge * np.einsum("ijp,ijpq,ijq->ij", w, phi_c, w_t)
    bare = _symmetrize_channel(g_bare, fs.partner, ch)
    spin = _symmetrize_channel(g_spin, fs.partner, ch)
    charge = _symmetrize_channel(g_charge, fs.partner, ch)
    inter = _symmetrize_channel(g_inter, fs.partner, ch)
    total = bare + spin + charge + inter
    scale = max(float(np.max(np.abs(total))), 1.0e-300)
    herm = float(np.max(np.abs(total - np.conj(total.T)))) / scale
    imag = float(np.max(np.abs(np.imag(total)))) / scale
    return PairingVertex(
        channel=ch, total=total, bare=bare, spin=spin, charge=charge, intersite=inter, hermiticity_error=herm, imaginary_part_max=imag
    )


# =============================================================================
# 8. Linearized gap equation on the Fermi surface (S4)
# =============================================================================


@dataclass
class GapSolution:
    channel: str
    eigenvalues: np.ndarray  # descending; lambda > 0 attractive
    gaps: np.ndarray  # (n_fs, n_eig), normalized sum_i w_i |g_i|^2 = 1
    residuals: np.ndarray
    parity_errors: np.ndarray  # max |g(-k) -/+ g(k)| relative


def _fix_sign(g: np.ndarray, order: np.ndarray) -> np.ndarray:
    big = np.abs(g[order]) > 0.5 * float(np.max(np.abs(g)))
    pivot = g[order][int(np.argmax(big))]
    return g * (abs(pivot) / pivot) if abs(pivot) > 0.0 else g


def solve_linearized_gap(fs: FermiSurface, gamma: np.ndarray, *, channel: str = "singlet", n_eig: int = 8) -> GapSolution:
    """
    Solves `-sum_j w_j Gamma_ij g_j = lambda g_i` as a Hermitian problem `M = -sqrt(w) Gamma sqrt(w)`.
    Sign convention of the eigenvectors: the first point (ordered by band, k1, k2) whose `|g|`
    exceeds half the maximum is real and positive.
    """
    ch = str(channel).strip().lower()
    sw = np.sqrt(fs.weight)
    mat = -(sw[:, None] * np.asarray(gamma) * sw[None, :])
    mat = 0.5 * (mat + np.conj(mat.T))
    if float(np.max(np.abs(np.imag(mat)))) <= 1.0e-12 * max(float(np.max(np.abs(mat))), 1.0e-300):
        mat = np.real(mat)
    vals, vecs = np.linalg.eigh(mat)
    order_desc = np.argsort(vals)[::-1][: int(n_eig)]
    vals = vals[order_desc]
    vecs = vecs[:, order_desc]
    res = np.linalg.norm(mat @ vecs - vecs * vals[None, :], axis=0)
    gaps = vecs / sw[:, None]
    canon = np.lexsort((fs.k[:, 1], fs.k[:, 0], fs.band))
    sign = 1.0 if ch == "singlet" else -1.0
    par = np.zeros(gaps.shape[1], dtype=np.float64)
    for a in range(gaps.shape[1]):
        gaps[:, a] = _fix_sign(gaps[:, a], canon)
        nrm = math.sqrt(float(np.sum(fs.weight * np.abs(gaps[:, a]) ** 2)))
        gaps[:, a] /= nrm
        par[a] = float(np.max(np.abs(gaps[fs.partner, a] - sign * gaps[:, a]))) / max(float(np.max(np.abs(gaps[:, a]))), 1.0e-300)
    return GapSolution(channel=ch, eigenvalues=np.asarray(vals, dtype=np.float64), gaps=gaps, residuals=res, parity_errors=par)


# =============================================================================
# 9. Pairing-symmetry classification (S5)
# =============================================================================

_IRREP_HINTS = {
    "A1g": "s / extended s / s+-",
    "A2g": "g (xy(x^2-y^2))",
    "B1g": "d_{x^2-y^2}",
    "B2g": "d_{xy}",
    "Eu": "p (two-fold degenerate)",
    "Ag": "s / d_{x^2-y^2} (mixed by orthorhombicity)",
    "B1g(D2)": "d_{xy}",
    "Bu(x)": "p_x",
    "Bu(y)": "p_y",
    "A": "even",
    "B": "odd under the listed operation",
}


def _op_type(g: np.ndarray, *, hexagonal: bool = False) -> str:
    det = int(round(g[0, 0] * g[1, 1] - g[0, 1] * g[1, 0]))
    tr = int(g[0, 0] + g[1, 1])
    if det == 1:
        if np.array_equal(g, np.eye(2, dtype=np.int64)):
            return "E"
        if np.array_equal(g, -np.eye(2, dtype=np.int64)):
            return "C2"
        if tr == 0:
            return "C4"
        if tr == 1:
            return "C6"
        if tr == -1:
            return "C3"
        return "Cn"
    if hexagonal:
        for v in ((1, 0), (0, 1), (1, 1)):
            gv = (int(g[0, 0] * v[0] + g[0, 1] * v[1]), int(g[1, 0] * v[0] + g[1, 1] * v[1]))
            if gv == v:
                return "sv"
            if gv == (-v[0], -v[1]):
                return "sh"
    if g[0, 1] == 0 and g[1, 0] == 0:
        return "sx" if g[0, 0] == -1 else "sy"
    if g[0, 0] == 0 and g[1, 1] == 0:
        return "sd"
    return "s?"


def _character_table(types: Sequence[str]) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Group name and character table keyed by irrep -> op type, for square and hexagonal subgroups."""
    ts = sorted(types)
    if ts == sorted(["E", "C2", "C4", "C4", "sx", "sy", "sd", "sd"]):
        return "C4v", {
            "A1g": {"E": 1, "C2": 1, "C4": 1, "sx": 1, "sy": 1, "sd": 1},
            "A2g": {"E": 1, "C2": 1, "C4": 1, "sx": -1, "sy": -1, "sd": -1},
            "B1g": {"E": 1, "C2": 1, "C4": -1, "sx": 1, "sy": 1, "sd": -1},
            "B2g": {"E": 1, "C2": 1, "C4": -1, "sx": -1, "sy": -1, "sd": 1},
            "Eu": {"E": 2, "C2": -2, "C4": 0, "sx": 0, "sy": 0, "sd": 0},
        }
    if len(ts) == 12 and ts.count("E") == 1 and ts.count("C2") == 1 and ts.count("C3") == 2 and ts.count("C6") == 2:
        ref_types = sorted({t for t in ts if t not in ("E", "C2", "C3", "C6")})
        if len(ref_types) == 2 and all(ts.count(rt) == 3 for rt in ref_types):
            r1, r2 = ref_types[0], ref_types[1]
            return "C6v", {
                "A1g": {"E": 1, "C2": 1, "C3": 1, "C6": 1, r1: 1, r2: 1},
                "A2g": {"E": 1, "C2": 1, "C3": 1, "C6": 1, r1: -1, r2: -1},
                "B1u": {"E": 1, "C2": -1, "C3": 1, "C6": -1, r1: 1, r2: -1},
                "B2u": {"E": 1, "C2": -1, "C3": 1, "C6": -1, r1: -1, r2: 1},
                "E2g": {"E": 2, "C2": 2, "C3": -1, "C6": -1, r1: 0, r2: 0},
                "E1u": {"E": 2, "C2": -2, "C3": -1, "C6": 1, r1: 0, r2: 0},
            }
    if ts == sorted(["E", "C2", "C3", "C3", "C6", "C6"]):
        return "C6", {
            "Ag": {"E": 1, "C2": 1, "C3": 1, "C6": 1},
            "Bu": {"E": 1, "C2": -1, "C3": 1, "C6": -1},
            "E2g": {"E": 2, "C2": 2, "C3": -1, "C6": -1},
            "E1u": {"E": 2, "C2": -2, "C3": -1, "C6": 1},
        }
    if ts == sorted(["E", "C2", "sx", "sy"]):
        return "C2v", {
            "Ag": {"E": 1, "C2": 1, "sx": 1, "sy": 1},
            "B1g(D2)": {"E": 1, "C2": 1, "sx": -1, "sy": -1},
            "Bu(x)": {"E": 1, "C2": -1, "sx": -1, "sy": 1},
            "Bu(y)": {"E": 1, "C2": -1, "sx": 1, "sy": -1},
        }
    if ts == sorted(["E", "C2"]):
        return "C2", {"A": {"E": 1, "C2": 1}, "B": {"E": 1, "C2": -1}}
    if ts == ["E"]:
        return "C1", {"A": {"E": 1}}
    return "unlabelled", {}


def _fs_permutation(fs: FermiSurface, g: np.ndarray) -> Tuple[np.ndarray, float]:
    """Index map `i -> j` with `k_j = g k_i` (same band) and the largest matching distance."""
    target = np.mod(fs.k @ g.T.astype(np.float64), 1.0)
    perm = np.zeros(fs.size, dtype=np.int64)
    worst = 0.0
    for nu in np.unique(fs.band):
        idx = np.nonzero(fs.band == nu)[0]
        d = np.max(np.abs(_wrap_diff(target[idx][:, None, :] - fs.k[idx][None, :, :])), axis=2)
        j = np.argmin(d, axis=1)
        worst = max(worst, float(np.max(d[np.arange(idx.size), j])))
        perm[idx] = idx[j]
    return perm, worst


def real_space_pair_amplitudes(
    fs: FermiSurface, gap: np.ndarray, *, r_list: Sequence[Tuple[int, int]] = ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1))
) -> Dict[Tuple[int, int], np.ndarray]:
    """`A_ab(R) = sum_i w_i g_i u_a(k_i) conj(u_b(k_i)) exp(2 pi i k_i . R)`: orbital-space pair wavefunction."""
    out: Dict[Tuple[int, int], np.ndarray] = {}
    base = (fs.weight * gap)[:, None, None] * fs.evec[:, :, None] * np.conj(fs.evec)[:, None, :]
    for r in r_list:
        ph = np.exp(2.0j * math.pi * (fs.k @ np.asarray(r, dtype=np.float64)))
        out[(int(r[0]), int(r[1]))] = np.einsum("i,iab->ab", ph, base)
    return out


def decompose_gap_sublattice_weights(
    fs: FermiSurface,
    gaps: np.ndarray,
    sublattice_groups: Mapping[str, Sequence[int]],
) -> List[Dict[str, float]]:
    """
    Projects Fermi-surface gap eigenmodes onto named orbital sublattices/blocks
    (e.g. `{"spacer": [0, 1], "bulk": [2, 3, 4, 5]}`).

    For each eigenmode `a`, returns `{group_name: W_g(a)}` where
        `W_g(a) = (sum_i w_i |g_i(a)|^2 sum_{m in g} |u_m(k_i)|^2) / (sum_i w_i |g_i(a)|^2)`.
    When `sublattice_groups` partitions all orbitals `0 .. n_orb - 1`, `sum_g W_g(a) == 1`.
    """
    g_arr = np.asarray(gaps, dtype=np.complex128)
    if g_arr.ndim == 1:
        g_arr = g_arr[:, None]
    if g_arr.shape[0] != fs.size:
        raise ValueError(f"gaps first dimension {g_arr.shape[0]} must match fs.size={fs.size}.")
    n_orb = int(fs.evec.shape[1])
    group_proj: Dict[str, np.ndarray] = {}
    for name, orbs in sublattice_groups.items():
        idx = [int(o) for o in orbs]
        if any(o < 0 or o >= n_orb for o in idx):
            raise ValueError(f"sublattice group {name!r} has orbital index out of range [0, {n_orb}).")
        group_proj[str(name)] = np.sum(np.abs(fs.evec[:, idx]) ** 2, axis=1) if idx else np.zeros(fs.size, dtype=np.float64)

    out: List[Dict[str, float]] = []
    for a in range(g_arr.shape[1]):
        wg2 = fs.weight * (np.abs(g_arr[:, a]) ** 2)
        denom = float(np.sum(wg2))
        if denom <= 1.0e-300:
            out.append({name: 0.0 for name in group_proj})
        else:
            out.append({name: float(np.sum(wg2 * proj) / denom) for name, proj in group_proj.items()})
    return out


def classify_pairing_symmetry(
    ns: NormalState,
    fs: FermiSurface,
    solution: GapSolution,
    *,
    degeneracy_tol: float = 1.0e-6,
    sheet_sign_threshold: float = 0.15,
) -> List[Dict[str, Any]]:
    """
    Groups nearly degenerate eigenvalues into subspaces and assigns irreducible representations of
    the numerically detected point group by character projection. `s+-` is not decided from a fixed
    form factor: it means `A1g`/`Ag` with opposite signs of the sheet-averaged gap on different
    Fermi-surface sheets.
    """
    ops_strict = detect_point_group(ns, elementwise=False)
    ops_wide = detect_point_group(ns, tol=1.0e-3, elementwise=False)
    symmetry_weakly_broken = len(ops_wide) > len(ops_strict)
    ops = ops_wide if symmetry_weakly_broken else ops_strict
    deg_tol_eff = max(float(degeneracy_tol), 5.0e-3) if symmetry_weakly_broken else float(degeneracy_tol)
    is_hex = len(ops) == 12
    types = [_op_type(g, hexagonal=is_hex) for g in ops]
    group, table = _character_table(types)
    perms = [_fs_permutation(fs, g) for g in ops]
    map_err = max((e for _p, e in perms), default=0.0)
    sw = np.sqrt(fs.weight)
    vals = solution.eigenvalues
    scale = max(float(np.max(np.abs(vals))), 1.0e-300)
    levels: List[List[int]] = []
    for a in range(vals.shape[0]):
        if levels and abs(vals[a] - vals[levels[-1][-1]]) <= deg_tol_eff * scale:
            levels[-1].append(a)
        else:
            levels.append([a])
    def _project_subspace(members: List[int]) -> Tuple[List[float], Dict[str, float], Dict[str, float], str, float]:
        y = solution.gaps[:, members] * sw[:, None]
        chars_loc: List[float] = []
        for perm, _e in perms:
            moved = y[perm]
            if len(members) == 1:
                denom_c = float(np.linalg.norm(y) * np.linalg.norm(moved))
                chars_loc.append(float(np.real(np.sum(np.conj(y) * moved))) / max(denom_c, 1.0e-300))
            else:
                chars_loc.append(float(np.real(np.sum(np.conj(y) * moved))))
        mult_loc: Dict[str, float] = {}
        sub_dim_loc: Dict[str, float] = {}
        for irrep, row in table.items():
            mult_loc[irrep] = float(sum(row[t] * c for t, c in zip(types, chars_loc))) / float(len(ops))
            sub_dim_loc[irrep] = float(row["E"]) * mult_loc[irrep]
        lbl_loc = "+".join(f"{k}" for k, v in sub_dim_loc.items() if v > 0.5) if sub_dim_loc else "unlabelled"
        pur_loc = (
            max(sub_dim_loc.values()) / max(sum(abs(v) for v in sub_dim_loc.values()), 1.0e-300)
            if sub_dim_loc
            else 0.0
        )
        return chars_loc, mult_loc, sub_dim_loc, (lbl_loc or "unlabelled"), float(pur_loc)

    # Merge adjacent singleton levels that both project onto the same 2D irrep (e.g. E2g on hexagonal
    # lattices where rectangular k-mesh discretization splits the degenerate doublet by ~0.5-3%).
    merged_levels: List[List[int]] = []
    idx_l = 0
    while idx_l < len(levels):
        cur = levels[idx_l]
        if len(cur) == 1 and idx_l + 1 < len(levels) and len(levels[idx_l + 1]) == 1:
            nxt = levels[idx_l + 1]
            _, _, _, lbl_cur, pur_cur = _project_subspace(cur)
            _, _, _, lbl_nxt, pur_nxt = _project_subspace(nxt)
            if (
                lbl_cur == lbl_nxt
                and lbl_cur in table
                and int(table[lbl_cur]["E"]) == 2
                and pur_cur > 0.75
                and pur_nxt > 0.75
                and abs(vals[cur[0]] - vals[nxt[0]]) <= 0.15 * max(abs(vals[cur[0]]), abs(vals[nxt[0]]), scale)
            ):
                merged_levels.append([cur[0], nxt[0]])
                idx_l += 2
                continue
        merged_levels.append(cur)
        idx_l += 1

    sheets = np.unique(fs.sheet)
    out: List[Dict[str, Any]] = []
    for members in merged_levels:
        chars, mult, sub_dim, label, purity = _project_subspace(members)
        ev_list = [float(vals[a]) for a in members]
        split_abs = float(max(ev_list) - min(ev_list)) if len(ev_list) > 1 else 0.0
        split_rel = split_abs / max(abs(ev_list[0]), scale, 1.0e-300) if len(ev_list) > 1 else 0.0
        entry: Dict[str, Any] = {
            "indices": list(members),
            "eigenvalues": ev_list,
            "degeneracy": len(members),
            "point_group": group,
            "irrep": label,
            "irrep_multiplicities": mult,
            "irrep_purity": float(purity),
            "characters": dict(zip([f"{t}#{i}" for i, t in enumerate(types)], chars)),
            "hint": _IRREP_HINTS.get(label, ""),
            "mesh_splitting": split_abs,
            "mesh_splitting_rel": float(split_rel),
        }
        if len(members) > 1 and split_abs > deg_tol_eff * scale:
            entry["mesh_splitting_note"] = (
                f"Degenerate irrep {label} split by {split_abs:.4g} ({split_rel:.2%}) due to finite k-mesh discretization."
            )
        if len(members) == 1:
            g = solution.gaps[:, members[0]]
            gmax = max(float(np.max(np.abs(g))), 1.0e-300)
            sheet_info = []
            for s in sheets:
                sel = fs.sheet == s
                mean = complex(np.sum(fs.weight[sel] * g[sel]) / np.sum(fs.weight[sel]))
                sheet_info.append(
                    {
                        "sheet": int(s),
                        "band": int(fs.band[sel][0]),
                        "n_points": int(np.sum(sel)),
                        "dos": float(np.sum(fs.weight[sel])),
                        "mean_gap": float(np.real(mean)),
                        "max_abs_gap": float(np.max(np.abs(g[sel]))),
                        "has_sign_change": bool(np.min(np.real(g[sel])) < -1.0e-6 * gmax and np.max(np.real(g[sel])) > 1.0e-6 * gmax),
                    }
                )
            means = [si["mean_gap"] / gmax for si in sheet_info]
            strong = [mv for mv in means if abs(mv) > sheet_sign_threshold]
            sign_reversal = bool(strong and min(strong) < 0.0 < max(strong))
            entry["sheets"] = sheet_info
            entry["sheet_sign_reversal"] = sign_reversal
            totally_symmetric = bool(chars) and all(c > 0.9 for c in chars)
            entry["is_s_plus_minus"] = bool(sign_reversal and totally_symmetric)
            amps = real_space_pair_amplitudes(fs, g)
            # Unit-cell-gauge invariant inter/intra-site pair weights: for each orbital pair (a, b),
            # center the 5-vector real-space window on the strongest-hopping lattice offset R0(a, b).
            m = ns.num_orb
            r2_tb = ns.tb.r2
            hr_tb = ns.tb.h_r
            base_offsets = ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1))
            r0_pair: Dict[Tuple[int, int], Tuple[int, int]] = {}
            extra_rs: set[Tuple[int, int]] = set(base_offsets)
            for a in range(m):
                for b in range(m):
                    if a == b:
                        r0_pair[(a, b)] = (0, 0)
                    else:
                        mags = np.abs(hr_tb[:, a, b])
                        mx = float(np.max(mags)) if mags.size > 0 else 0.0
                        if mx > 1.0e-12:
                            cand_idx = np.nonzero(mags >= (1.0 - 1.0e-6) * mx)[0]
                            best_i = min(
                                cand_idx,
                                key=lambda idx: (
                                    int(r2_tb[idx, 0]) ** 2 + int(r2_tb[idx, 1]) ** 2,
                                    int(r2_tb[idx, 0]),
                                    int(r2_tb[idx, 1]),
                                ),
                            )
                            r0 = (int(r2_tb[best_i, 0]), int(r2_tb[best_i, 1]))
                        else:
                            r0 = (0, 0)
                        r0_pair[(a, b)] = r0
                        for dr in base_offsets:
                            extra_rs.add((-r0[0] + dr[0], -r0[1] + dr[1]))
            missing_rs = [r for r in extra_rs if r not in amps]
            if missing_rs:
                amps_all = dict(amps)
                amps_all.update(real_space_pair_amplitudes(fs, g, r_list=missing_rs))
            else:
                amps_all = amps
            sites = ns.orbital_site_indices
            w_same = w_diff = 0.0
            for a in range(m):
                for b in range(m):
                    r0 = r0_pair[(a, b)]
                    val_ab = sum(abs(amps_all[(-r0[0] + dr[0], -r0[1] + dr[1])][a, b]) ** 2 for dr in base_offsets)
                    if sites[a] == sites[b]:
                        w_same += val_ab
                    else:
                        w_diff += val_ab
            tot = max(w_same + w_diff, 1.0e-300)
            labels = ns.orbital_labels
            by_pair: Dict[str, float] = {}
            for a in range(m):
                for b in range(a, m):
                    r0_ab = r0_pair[(a, b)]
                    val = sum(abs(amps_all[(-r0_ab[0] + dr[0], -r0_ab[1] + dr[1])][a, b]) ** 2 for dr in base_offsets)
                    if a != b:
                        r0_ba = r0_pair[(b, a)]
                        val += sum(abs(amps_all[(-r0_ba[0] + dr[0], -r0_ba[1] + dr[1])][b, a]) ** 2 for dr in base_offsets)
                    by_pair[f"{labels[a]}|{labels[b]}"] = float(val / tot)
            entry["pair_weight_by_orbitals"] = by_pair
            entry["intra_site_pair_weight"] = float(w_same / tot)
            entry["inter_site_pair_weight"] = float(w_diff / tot)
            entry["onsite_pair_amplitude"] = [[[float(np.real(z)), float(np.imag(z))] for z in row] for row in amps[(0, 0)]]
            if entry["is_s_plus_minus"]:
                entry["hint"] = "s+- (sign reversal between Fermi-surface sheets)"
        out.append(entry)
    for e in out:
        e["fs_symmetry_mapping_error"] = float(map_err)
        e["symmetry_weakly_broken"] = bool(symmetry_weakly_broken)
        e["strict_point_group_order"] = len(ops_strict)
    return out


# =============================================================================
# 10. Certificate and one-call driver (S6)
# =============================================================================


@dataclass
class PairingCertificate:
    """Machine-readable record of conventions, approximations, audits and domain-of-validity warnings."""

    convention_reference: str
    energy_unit: str
    approximations: Tuple[str, ...]
    nk: Tuple[int, int]
    nk_fs: Tuple[int, int]
    kT: float
    mu: float
    density: float
    alpha_spin: float
    alpha_charge: float
    q_alpha_spin: Tuple[float, float]
    q_alpha_charge: Tuple[float, float]
    interaction_scale: float
    stable: bool
    n_fs_points: int
    dos_per_spin: float
    q_mesh_reduction_ratio: float
    max_eigen_residual: float
    vertex_hermiticity_error: float
    vertex_imaginary_part: float
    max_parity_error: float
    min_band_splitting_on_fs: float
    fs_topology: Dict[str, Any] | None
    degenerate_levels: List[List[int]]
    mesh_convergence: Dict[str, Any] | None
    j_perp_treatment: str
    warnings: List[str]
    interaction_metadata: Dict[str, Any] = field(default_factory=dict)
    diagnostic_only: bool = False
    tc_claim_refused: bool = True
    # Fermi-surface DOS (sum of dl / |grad xi|) against the thermal DOS (mean of -f') on the k mesh.
    # They differ slightly by thermal smearing; a gross mismatch means the Fermi-surface mesh does not
    # resolve the bands (e.g. kinks of energy-sorted bands at crossings) and the eigenvalues are wrong.
    dos_thermal_per_spin: float | None = None
    dos_relative_mismatch: float | None = None
    dos_warn_tolerance: float = 0.15
    dos_failure_tolerance: float = 0.5
    # The static vertex keeps only Omega = 0. Near a magnetic instability the critical spin mode has a
    # diverging static weight and a vanishing frequency width, so channels mediated by it are
    # overweighted relative to a frequency-dependent treatment (`fluctuation_eliashberg`).
    static_ranking_caveat: str = (
        "static vertex: channels mediated by the near-critical spin mode are overweighted, most strongly at alpha_S close to 1; "
        "check close rankings with run_linearized_eliashberg"
    )

    @property
    def dos_consistent(self) -> bool:
        return self.dos_relative_mismatch is None or self.dos_relative_mismatch <= self.dos_warn_tolerance

    @property
    def passed(self) -> bool:
        conv_ok = True if self.mesh_convergence is None else bool(self.mesh_convergence.get("converged", False))
        dos_ok = self.dos_relative_mismatch is None or self.dos_relative_mismatch <= self.dos_failure_tolerance
        return bool(
            self.stable
            and dos_ok
            and not self.diagnostic_only
            and self.max_eigen_residual <= 1.0e-9
            and self.vertex_hermiticity_error <= 1.0e-8
            and self.max_parity_error <= 1.0e-8
            and conv_ok
        )

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["approximations"] = list(self.approximations)
        for key in ("nk", "nk_fs", "q_alpha_spin", "q_alpha_charge"):
            d[key] = list(d[key])
        d["passed"] = self.passed
        d["dos_consistent"] = self.dos_consistent
        return d


@dataclass
class FluctuationPairingResult:
    stable: bool
    channel: str
    normal_state: NormalState
    rpa: RPAResult
    kernel: InteractionKernel
    interaction_scale: float
    fermi_surface: FermiSurface | None
    solution: GapSolution | None
    vertex: PairingVertex | None
    classification: List[Dict[str, Any]]
    contribution_eigenvalues: Dict[str, List[float]]
    certificate: PairingCertificate
    elapsed_s: float

    @property
    def leading(self) -> Dict[str, Any] | None:
        return self.classification[0] if self.classification else None

    def summary(self) -> Dict[str, Any]:
        """JSON-ready summary (no large arrays)."""
        occ = self.normal_state.orbital_occupations()
        return {
            "stable": self.stable,
            "channel": self.channel,
            "energy_unit": self.normal_state.energy_unit,
            "mu": self.normal_state.mu,
            "density": self.normal_state.density,
            "orbital_occupations": dict(zip(self.normal_state.orbital_labels, [float(v) for v in occ])),
            "alpha_spin": self.rpa.alpha_spin,
            "alpha_charge": self.rpa.alpha_charge,
            "spin_mode": self.rpa.spin_mode.to_dict(),
            "charge_mode": self.rpa.charge_mode.to_dict(),
            "instabilities": [m.to_dict() for m in self.rpa.instabilities],
            "interaction_scale": self.interaction_scale,
            "eigenvalues": [] if self.solution is None else [float(v) for v in self.solution.eigenvalues],
            "levels": [
                {k: v for k, v in lev.items() if k not in ("characters", "onsite_pair_amplitude")}
                for lev in self.classification
            ],
            "contribution_eigenvalues": self.contribution_eigenvalues,
            "certificate": self.certificate.to_dict(),
            "tc_claim_refused": True,
            "elapsed_s": self.elapsed_s,
        }


def run_fluctuation_pairing(
    wtb: WannierTightBinding,
    *,
    kT: float,
    density: float | None = None,
    mu: float | None = None,
    hubbard_u: float | Sequence[float] | None = None,
    kernel: InteractionKernel | None = None,
    alpha_stoner_target: float | None = None,
    channel: str = "singlet",
    nk: int | Tuple[int, int] = 48,
    nk_fs: int | Tuple[int, int] = 24,
    n_eig: int = 8,
    energy_unit: str = "meV",
    shift_fermi: bool = True,
    degeneracy_tol: float = 1.0e-6,
    warn_threshold: float = 0.98,
    check_convergence: bool = False,
    convergence_tol: float = 0.02,
    dos_tolerance: float = 0.15,
    dos_failure_tolerance: float = 0.5,
) -> FluctuationPairingResult:
    """
    One-call driver: normal state -> `X0` -> RPA -> Fermi surface -> vertex -> gap equation ->
    symmetry classification -> certificate.

    Comparisons at fixed interaction (omit `alpha_stoner_target`) and at fixed Stoner factor answer
    different questions; equal `alpha_S` removes differences in interaction strength between
    parameter sets, so report both when comparing materials.

    Give the interaction as `hubbard_u` (single-orbital sites) or as an `InteractionKernel`. With
    `alpha_stoner_target` the whole interaction is rescaled so that `alpha_S` equals the target;
    comparing parameter sets at equal `alpha_S` is the recommended way to rank channels. If the
    paramagnetic state is unstable (`alpha >= 1`) no pairing is computed: `result.stable` is False
    and `result.rpa.instabilities` describes the unstable channel(s).
    """
    t0 = time.perf_counter()
    if (hubbard_u is None) == (kernel is None):
        raise ValueError("Give exactly one of hubbard_u or kernel.")
    ns = normal_state(wtb, nk=nk, kT=kT, density=density, mu=mu, shift_fermi=shift_fermi, energy_unit=energy_unit)
    kern = hubbard_kernel(ns.orbital_site_indices, hubbard_u) if kernel is None else kernel
    if int(kern.pairs.num_orb) != int(ns.num_orb):
        raise ValueError(
            f"InteractionKernel orbital dimension ({kern.pairs.num_orb}) does not match "
            f"WannierTightBinding num_wann ({ns.num_orb})."
        )
    bare = bare_susceptibility(ns, kern.pairs)
    scale = 1.0
    if alpha_stoner_target is not None:
        if not (0.0 < float(alpha_stoner_target) < 1.0):
            raise ValueError("alpha_stoner_target must lie in (0, 1).")
        kern, scale = scale_kernel_to_stoner(bare.x0, kern, float(alpha_stoner_target))
    rpa = rpa_susceptibility(bare, kern, orbital_labels=ns.orbital_labels, warn_threshold=warn_threshold)
    warnings = list(rpa.warnings)
    nkfs = (int(nk_fs), int(nk_fs)) if isinstance(nk_fs, (int, np.integer)) else (int(nk_fs[0]), int(nk_fs[1]))

    fs = sol = vert = None
    topology: Dict[str, Any] | None = None
    classification: List[Dict[str, Any]] = []
    contrib: Dict[str, List[float]] = {}
    convergence: Dict[str, Any] | None = None
    occ = _fermi(ns.xi / ns.kT)
    dos_thermal = float(np.sum(occ * (1.0 - occ))) / (ns.kT * ns.nk[0] * ns.nk[1])
    dos_mismatch: float | None = None
    if rpa.stable:
        fs = fermi_surface(ns, nk_fs=nkfs)
        if dos_thermal > 0.0:
            dos_mismatch = abs(fs.dos - dos_thermal) / dos_thermal
            if dos_mismatch > float(dos_tolerance):
                gross = dos_mismatch > float(dos_failure_tolerance)
                warnings.append(
                    f"Fermi-surface DOS {fs.dos:.4g} differs from the thermal DOS {dos_thermal:.4g} by {dos_mismatch:.0%}: "
                    + (
                        "the Fermi-surface mesh does not resolve the bands (typically crossings of energy-sorted bands); "
                        "the pairing eigenvalues are not reliable and the certificate fails. Increase nk_fs."
                        if gross
                        else "check nk_fs and nk (a van Hove point near the Fermi level or kT below the level spacing of the k mesh can also cause this)."
                    )
                )
        vert = pairing_vertex(fs, bare, kern, channel=channel)
        sol = solve_linearized_gap(fs, vert.total, channel=channel, n_eig=n_eig)
        classification = classify_pairing_symmetry(ns, fs, sol, degeneracy_tol=degeneracy_tol)
        if classification and classification[0].get("symmetry_weakly_broken"):
            warnings.append(
                f"Point-group symmetry is weakly broken at 1e-6 tolerance "
                f"(strict order {classification[0].get('strict_point_group_order')} vs "
                f"approximate group {classification[0].get('point_group')}); irrep labels use widened tolerance."
            )
        if classification and float(classification[0].get("fs_symmetry_mapping_error", 0.0)) > 0.25 / float(max(min(nkfs), 1)):
            warnings.append(
                f"Fermi-surface symmetry mapping error {classification[0]['fs_symmetry_mapping_error']:.3g} "
                f"is large for nk_fs={nkfs} (e.g. anisotropic mesh); irrep purity may be degraded."
            )
        parts = [("spin_plus_bare", vert.spin + vert.bare), ("charge_plus_bare", vert.charge + vert.bare), ("spin_only", vert.spin)]
        if kern.q_dependent is not None:
            parts += [
                ("fluctuation_mediated_without_intersite_bare", vert.spin + vert.charge + vert.bare),
                ("intersite_bare_plus_local_bare", vert.intersite + vert.bare),
            ]
        for name, part in parts:
            contrib[name] = [float(v) for v in solve_linearized_gap(fs, part, channel=channel, n_eig=min(3, n_eig)).eigenvalues]
        if kern.metadata.get("diagnostic_only"):
            warnings.append("Diagnostic only: an exchange derived from hoppings already in the model was added (double counting).")
        if fs.min_band_splitting < 1.0e-6 * max(float(np.max(np.abs(ns.xi))), 1.0e-300):
            warnings.append(
                "Degenerate bands on the Fermi surface: the intraband time-reversed-pair projection uses a "
                "canonically fixed degenerate eigenbasis (site/block-localized states) and misses inter-band pairs inside the degenerate space."
            )
        topology = fermi_surface_topology(ns, fs)
        if topology["near_van_hove"]:
            warnings.append(
                f"Small Fermi velocity (min / median = {topology['min_over_median_velocity']:.3f}): a van Hove point is on or near "
                "the Fermi surface; the 1 / v_F projection weight makes the eigenvalues sensitive to the mesh."
            )
        if topology["bands_without_fermi_surface"]:
            warnings.append(
                f"Bands {topology['bands_without_fermi_surface']} have no Fermi surface: pairing on them is not represented "
                "by the Fermi-surface projection (incipient-band effects are outside this approximation)."
            )
        if check_convergence:
            n1, n2 = ns.nk
            coarse = run_fluctuation_pairing(
                wtb,
                kT=kT,
                density=density,
                mu=mu,
                kernel=kern,
                channel=channel,
                nk=(max(8, (3 * n1) // 4), max(8, (3 * n2) // 4)),
                nk_fs=(max(6, (3 * nkfs[0]) // 4), max(6, (3 * nkfs[1]) // 4)),
                n_eig=n_eig,
                energy_unit=energy_unit,
                shift_fermi=shift_fermi,
            )
            if coarse.solution is None:
                convergence = {"converged": False, "reason": "coarser mesh is Stoner-unstable"}
            else:
                l_f, l_c = float(sol.eigenvalues[0]), float(coarse.solution.eigenvalues[0])
                rel = abs(l_f - l_c) / max(abs(l_f), 1.0e-300)
                same = bool(coarse.leading is not None and classification and coarse.leading["irrep"] == classification[0]["irrep"])
                convergence = {
                    "lambda_fine": l_f,
                    "lambda_coarse": l_c,
                    "relative_change": rel,
                    "tolerance": float(convergence_tol),
                    "same_leading_irrep": same,
                    "coarse_nk": list(coarse.normal_state.nk),
                    "converged": bool(rel <= convergence_tol and same),
                }
                if not convergence["converged"]:
                    warnings.append("Mesh convergence not reached (numerical non-convergence, distinct from a Stoner instability).")
        else:
            # Lightweight Fermi-surface mesh resolution audit against 2x finer nk_fs reusing already-computed X0(q)
            nkfs_fine = (2 * nkfs[0], 2 * nkfs[1])
            try:
                fs_f = fermi_surface(ns, nk_fs=nkfs_fine)
                vert_f = pairing_vertex(fs_f, bare, kern, channel=channel)
                sol_f = solve_linearized_gap(fs_f, vert_f.total, channel=channel, n_eig=1)
                l_cur, l_fine = float(sol.eigenvalues[0]), float(sol_f.eigenvalues[0])
                rel_fs = abs(l_fine - l_cur) / max(abs(l_fine), 1.0e-300)
                if rel_fs > max(float(convergence_tol), 0.05):
                    warnings.append(
                        f"Fermi-surface mesh nk_fs={nkfs} is under-resolved: leading eigenvalue changed by "
                        f"{rel_fs:.1%} vs 2x finer nk_fs={nkfs_fine} ({l_cur:.4g} vs {l_fine:.4g}); increase nk_fs."
                    )
            except Exception:
                pass
    else:
        warnings.append("Paramagnetic RPA refused: Stoner instability (see instabilities). No pairing computed.")

    cert = PairingCertificate(
        convention_reference=CONVENTION_REFERENCE,
        energy_unit=ns.energy_unit,
        approximations=APPROXIMATIONS,
        nk=ns.nk,
        nk_fs=nkfs,
        kT=ns.kT,
        mu=ns.mu,
        density=ns.density,
        alpha_spin=rpa.alpha_spin,
        alpha_charge=rpa.alpha_charge,
        q_alpha_spin=rpa.spin_mode.q_frac,
        q_alpha_charge=rpa.charge_mode.q_frac,
        interaction_scale=scale,
        stable=rpa.stable,
        n_fs_points=0 if fs is None else fs.size,
        dos_per_spin=0.0 if fs is None else fs.dos,
        q_mesh_reduction_ratio=bare.reduction_ratio,
        max_eigen_residual=float("inf") if sol is None else float(np.max(sol.residuals)),
        vertex_hermiticity_error=float("inf") if vert is None else vert.hermiticity_error,
        vertex_imaginary_part=float("inf") if vert is None else vert.imaginary_part_max,
        max_parity_error=float("inf") if sol is None else float(np.max(sol.parity_errors[np.abs(sol.eigenvalues) > 1.0e-10 * max(float(np.max(np.abs(sol.eigenvalues))), 1.0e-300)], initial=0.0)),
        min_band_splitting_on_fs=float("nan") if fs is None else fs.min_band_splitting,
        fs_topology=topology,
        degenerate_levels=[lev["indices"] for lev in classification if lev["degeneracy"] > 1],
        mesh_convergence=convergence,
        j_perp_treatment=str(kern.metadata.get("exchange_treatment", "not_included")),
        warnings=warnings,
        interaction_metadata=dict(kern.metadata),
        diagnostic_only=bool(kern.metadata.get("diagnostic_only", False)),
        dos_thermal_per_spin=dos_thermal,
        dos_relative_mismatch=dos_mismatch,
        dos_warn_tolerance=float(dos_tolerance),
        dos_failure_tolerance=float(dos_failure_tolerance),
    )
    return FluctuationPairingResult(
        stable=rpa.stable,
        channel=str(channel).strip().lower(),
        normal_state=ns,
        rpa=rpa,
        kernel=kern,
        interaction_scale=scale,
        fermi_surface=fs,
        solution=sol,
        vertex=vert,
        classification=classification,
        contribution_eigenvalues=contrib,
        certificate=cert,
        elapsed_s=time.perf_counter() - t0,
    )


def scan_fluctuation_pairing(
    builder: Callable[[float], WannierTightBinding],
    values: Sequence[float],
    **run_kwargs: Any,
) -> List[Dict[str, Any]]:
    """
    Runs `run_fluctuation_pairing(builder(v), **run_kwargs)` for each value and tabulates the leading
    levels (eigenvalue, irrep, `s+-` flag). Unstable points are reported as such, not skipped.
    """
    rows: List[Dict[str, Any]] = []
    for v in values:
        res = run_fluctuation_pairing(builder(float(v)), **run_kwargs)
        row: Dict[str, Any] = {
            "value": float(v),
            "stable": res.stable,
            "alpha_spin": res.rpa.alpha_spin,
            "alpha_charge": res.rpa.alpha_charge,
            "q_alpha_spin": list(res.rpa.spin_mode.q_frac),
            "interaction_scale": res.interaction_scale,
            "fs_sheets_per_band": None if res.certificate.fs_topology is None else res.certificate.fs_topology["sheets_per_band"],
            "near_van_hove": None if res.certificate.fs_topology is None else res.certificate.fs_topology["near_van_hove"],
            "fs_topology_changed": False,
            "levels": [],
        }
        if rows and rows[-1]["fs_sheets_per_band"] is not None and row["fs_sheets_per_band"] is not None:
            row["fs_topology_changed"] = bool(rows[-1]["fs_sheets_per_band"] != row["fs_sheets_per_band"])
        for lev in res.classification[:4]:
            row["levels"].append(
                {
                    "lambda": lev["eigenvalues"][0],
                    "degeneracy": lev["degeneracy"],
                    "irrep": lev["irrep"],
                    "is_s_plus_minus": bool(lev.get("is_s_plus_minus", False)),
                    "inter_site_pair_weight": lev.get("inter_site_pair_weight"),
                }
            )
        rows.append(row)
    return rows


# =============================================================================
# 11. Further audits (S6)
# =============================================================================


def audit_pairing_vertex(fs: FermiSurface, vertex: PairingVertex, solution: GapSolution, *, tol: float = 1.0e-8) -> Dict[str, Any]:
    """Hermiticity of the vertex, sum of its contributions, parity of the gap functions and eigen-residuals."""
    scale = max(float(np.max(np.abs(vertex.total))), 1.0e-300)
    parts = float(np.max(np.abs(vertex.total - vertex.bare - vertex.spin - vertex.charge - vertex.intersite))) / scale
    live = np.abs(solution.eigenvalues) > 1.0e-10 * max(float(np.max(np.abs(solution.eigenvalues))), 1.0e-300)
    parity = float(np.max(solution.parity_errors[live], initial=0.0))
    resid = float(np.max(solution.residuals))
    checks = {
        "hermiticity_rel": vertex.hermiticity_error,
        "contribution_sum_rel": parts,
        "parity_error": parity,
        "max_eigen_residual": resid,
    }
    passed = vertex.hermiticity_error <= tol and parts <= 1.0e-12 and parity <= tol and resid <= 1.0e-9
    return {"checks": checks, "tolerance": float(tol), "passed": bool(passed)}


def audit_orbital_rotation_invariance(
    wtb: WannierTightBinding,
    site_tensors: Mapping[int, np.ndarray],
    site_unitaries: Mapping[int, np.ndarray],
    *,
    kT: float,
    density: float,
    nk: int = 12,
    tol: float = 1.0e-9,
    kernel_builder: Callable[[Sequence[int], Mapping[int, np.ndarray]], InteractionKernel] | None = None,
) -> Dict[str, Any]:
    """
    Rotates `H_0` (`apply_local_orbital_gauge`) and the local tensors (`rotate_four_index_coulomb_tensor`)
    together and compares the Stoner factors. With a complex unitary rotation, a contraction in
    `U^s` / `U^c` that mixes a creation index with an annihilation index breaks the invariance.
    `kernel_builder` (default `local_interaction_kernel`) is the function under test.
    """
    from .abinitio import rotate_four_index_coulomb_tensor

    build = local_interaction_kernel if kernel_builder is None else kernel_builder

    def alphas(w: WannierTightBinding, tensors: Mapping[int, np.ndarray]) -> Tuple[float, float]:
        ns = normal_state(w, nk=nk, kT=kT, density=density)
        kern = build(ns.orbital_site_indices, tensors)
        return stoner_factors(bare_susceptibility(ns, kern.pairs).x0, kern)

    a0 = alphas(wtb, site_tensors)
    rotated_wtb = wtb.apply_local_orbital_gauge(site_unitaries)
    rotated_tensors = {
        s: (rotate_four_index_coulomb_tensor(u4, site_unitaries[s]) if s in site_unitaries else u4)
        for s, u4 in site_tensors.items()
    }
    a1 = alphas(rotated_wtb, rotated_tensors)
    dev = max(abs(a0[0] - a1[0]), abs(a0[1] - a1[1]))
    return {
        "alpha_before": list(a0),
        "alpha_after": list(a1),
        "max_deviation": float(dev),
        "tolerance": float(tol),
        "passed": bool(dev <= tol),
    }


# =============================================================================
# 12. Parameter-sensitivity maps (S9)
# =============================================================================


def _leading_label(level: Mapping[str, Any]) -> str:
    base = "s+-" if level.get("is_s_plus_minus") else str(level["irrep"])
    return base + (f" x{level['degeneracy']}" if int(level["degeneracy"]) > 1 else "")


def pairing_sensitivity_map(
    build: Callable[..., Mapping[str, Any]],
    axes: Mapping[str, Sequence[float]],
    *,
    alpha_stoner_target: float = 0.9,
    modes: Sequence[str] = ("fixed_stoner", "fixed_interaction"),
    check_convergence: bool = False,
    **run_kwargs: Any,
) -> Dict[str, Any]:
    """
    Leading pairing channel on a parameter grid, in two comparison modes:

      * `"fixed_stoner"`: the interaction is rescaled at every point to the same `alpha_S`
        (equal distance from the magnetic instability; removes differences in interaction strength);
      * `"fixed_interaction"`: the interaction is used as given (points with `alpha >= 1` are
        reported as `stoner_unstable`, not skipped).

    `build(**params)` returns the per-point inputs of `run_fluctuation_pairing`: `wtb`, one of
    `kernel` / `hubbard_u`, one of `density` / `mu`, and optionally `kT`. Every point carries its
    status (`ok`, `stoner_unstable`, `not_converged`, `refused`), so numerical non-convergence and
    instability stay distinguishable. The result is deterministic and JSON-ready.
    """
    names = list(axes.keys())
    grids = [[float(v) for v in axes[k]] for k in names]
    points: List[Dict[str, Any]] = []
    for combo in itertools.product(*grids):
        params = dict(zip(names, combo))
        inputs = dict(build(**params))
        for mode in modes:
            if mode not in ("fixed_stoner", "fixed_interaction"):
                raise ValueError(f"unknown mode {mode!r}")
            kw = dict(run_kwargs)
            kw.update(inputs)
            if mode == "fixed_stoner":
                kw["alpha_stoner_target"] = float(alpha_stoner_target)
            row: Dict[str, Any] = {"params": params, "mode": mode}
            try:
                res = run_fluctuation_pairing(check_convergence=check_convergence, **kw)
            except FluctuationPairingRefusal as exc:
                row.update({"status": "refused", "reason": str(exc)})
                points.append(row)
                continue
            cert = res.certificate
            row.update(
                {
                    "alpha_spin": res.rpa.alpha_spin,
                    "alpha_charge": res.rpa.alpha_charge,
                    "q_alpha_spin": list(res.rpa.spin_mode.q_frac),
                    "interaction_scale": res.interaction_scale,
                    "certificate_passed": cert.passed,
                    "warnings": list(cert.warnings),
                }
            )
            if not res.stable:
                row["status"] = "stoner_unstable"
                row["unstable_channels"] = [m.channel for m in res.rpa.instabilities]
            else:
                lev = res.classification
                conv = cert.mesh_convergence
                lam1 = float(lev[0]["eigenvalues"][0])
                if not cert.passed:
                    row["status"] = "certificate_failed"
                elif conv is not None and not conv.get("converged", False):
                    row["status"] = "not_converged"
                elif lam1 <= 1.0e-10:
                    row["status"] = "no_pairing_signal"
                else:
                    row["status"] = "ok"
                row["leading"] = _leading_label(lev[0])
                row["lambda_1"] = lam1
                row["second"] = _leading_label(lev[1]) if len(lev) > 1 else None
                row["lambda_2"] = float(lev[1]["eigenvalues"][0]) if len(lev) > 1 else None
                row["lambda_gap"] = None if row["lambda_2"] is None else row["lambda_1"] - row["lambda_2"]
                row["fs_sheets_per_band"] = cert.fs_topology["sheets_per_band"]
                row["near_van_hove"] = cert.fs_topology["near_van_hove"]
                row["inter_site_pair_weight"] = lev[0].get("inter_site_pair_weight")
                row["mesh_convergence"] = conv
            points.append(row)
    return {
        "axes": {k: g for k, g in zip(names, grids)},
        "modes": list(modes),
        "alpha_stoner_target": float(alpha_stoner_target),
        "points": points,
        "robustness": {mode: leading_channel_robustness(points, mode) for mode in modes},
        "tc_claim_refused": True,
    }


def leading_channel_robustness(points: Sequence[Mapping[str, Any]], mode: str) -> Dict[str, Any]:
    """
    Fraction of grid points (taken as the parameter-uncertainty range) on which each channel leads.
    Unstable, non-converged and refused points are counted separately and excluded from the fractions.
    """
    sel = [p for p in points if p["mode"] == mode]
    ok = [p for p in sel if p["status"] == "ok"]
    counts: Dict[str, int] = {}
    for p in ok:
        counts[p["leading"]] = counts.get(p["leading"], 0) + 1
    gaps = [p["lambda_gap"] for p in ok if p.get("lambda_gap") is not None]
    majority = max(counts.items(), key=lambda kv: kv[1])[0] if counts else None
    return {
        "n_points": len(sel),
        "n_ok": len(ok),
        "n_stoner_unstable": sum(p["status"] == "stoner_unstable" for p in sel),
        "n_not_converged": sum(p["status"] == "not_converged" for p in sel),
        "n_refused": sum(p["status"] == "refused" for p in sel),
        "n_near_van_hove": sum(bool(p.get("near_van_hove")) for p in ok),
        "leading_counts": counts,
        "leading_fractions": {k: v / float(len(ok)) for k, v in counts.items()} if ok else {},
        "majority_channel": majority,
        "leading_channel_changes": bool(len(counts) > 1),
        "min_lambda_gap": min(gaps) if gaps else None,
    }


def render_pairing_sensitivity_html(result: Mapping[str, Any], x_axis: str, y_axis: str, *, mode: str = "fixed_stoner", fixed: Mapping[str, float] | None = None) -> str:
    """Self-contained HTML table (one cell per grid point) of the leading channel on a 2D slice of the map."""
    fixed = dict(fixed or {})
    palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#9d755d", "#bab0ac"]
    colors: Dict[str, str] = {}
    cells: Dict[Tuple[float, float], Mapping[str, Any]] = {}
    for p in result["points"]:
        if p["mode"] != mode or any(abs(p["params"].get(k, v) - v) > 1e-12 for k, v in fixed.items()):
            continue
        cells[(p["params"][x_axis], p["params"][y_axis])] = p
    xs, ys = result["axes"][x_axis], result["axes"][y_axis]
    rows = [f"<tr><th>{y_axis} \\ {x_axis}</th>" + "".join(f"<th>{x:g}</th>" for x in xs) + "</tr>"]
    for y in ys:
        tds = []
        for x in xs:
            p = cells.get((x, y))
            if p is None:
                tds.append("<td></td>")
            elif p["status"] in ("ok", "not_converged"):
                col = colors.setdefault(p["leading"], palette[len(colors) % len(palette)])
                mark = " *" if p["status"] == "not_converged" else ""
                tds.append(f'<td style="background:{col};color:#fff">{p["leading"]}{mark}<br><small>λ₁−λ₂ = {p["lambda_gap"]:.3f}</small></td>')
            else:
                tds.append(f'<td style="background:#ddd">{p["status"]}</td>')
        rows.append(f"<tr><th>{y:g}</th>" + "".join(tds) + "</tr>")
    title = f"Leading pairing channel ({mode}" + (f", alpha_S = {result['alpha_stoner_target']:g}" if mode == "fixed_stoner" else "") + ")"
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + title + "</title>"
        "<style>body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #999;padding:6px 10px;text-align:center}</style>"
        "</head><body><h3>" + title + "</h3><p>" + ", ".join(f"{k} = {v:g}" for k, v in fixed.items()) + "</p><table>" + "".join(rows)
        + "</table><p><small>* mesh convergence not reached. λ ranks channels only; no T<sub>c</sub> is implied.</small></p></body></html>"
    )


# =============================================================================
# 13. Comparison with strong-coupling cluster solvers (S10)
# =============================================================================

_ED_CANDIDATE_TO_CHANNEL = {
    "interlayer_singlet_spm_wave_dominant": "s+-",
    "intralayer_dwave_bond_singlet_dominant": "B1g",
}


def compare_rpa_with_cluster_ed(
    model: Any,
    *,
    kT: float,
    alpha_stoner_target: float = 0.9,
    nk: int | Tuple[int, int] = 32,
    nk_fs: int | Tuple[int, int] = 16,
    exchange_origin: str | None = None,
    excluded_orbitals: Sequence[str] = (),
    ed_result: Mapping[str, Any] | None = None,
    cdmft_kwargs: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Solves the same multilayer Hubbard(-Heisenberg-V) parameters with the weak-coupling RPA on the
    periodic lattice and with exact diagonalization on the finite cluster of `model`
    (`MultilayerHubbardModel`), and tabulates what can legitimately be compared: the pairing
    symmetry, the sign of the interlayer and in-plane spin correlations, and whether the RPA
    paramagnet is stable at the model's own interaction strength.

    The RPA `lambda` and the cluster pair correlations are different quantities, so no numerical
    agreement between them is asserted. `ed_result` may pass a precomputed `exact_sector_ed()` (or
    CAMPS) result with the same keys. `cdmft_kwargs` additionally runs `run_bilayer_rung_cdmft`.
    """
    n_layers = int(model.n_layers)
    wtb = multilayer_hubbard_wannier(model)
    density = float(model.n_elec) / float(model.lx * model.ly)
    kern = hubbard_kernel(list(range(n_layers)), float(model.U))
    density_bonds: List[Tuple[int, int, Tuple[int, int], float]] = []
    exchange_bonds: List[Tuple[int, int, Tuple[int, int], float]] = []
    for ell in range(n_layers - 1):
        if abs(model.V_perp) > 0.0:
            density_bonds.append((ell, ell + 1, (0, 0), float(model.V_perp)))
        if abs(model.J_perp) > 0.0:
            exchange_bonds.append((ell, ell + 1, (0, 0), float(model.J_perp)))
    if abs(model.V_intra) > 0.0:
        for ell in range(n_layers):
            density_bonds += [(ell, ell, (1, 0), float(model.V_intra)), (ell, ell, (0, 1), float(model.V_intra))]
    if density_bonds or exchange_bonds:
        kern = with_intersite_terms(
            kern,
            density_bonds=density_bonds,
            exchange_bonds=exchange_bonds,
            exchange_origin=exchange_origin,
            excluded_orbitals=excluded_orbitals,
            orbital_labels=wtb.orbital_labels,
        )
    common = dict(kT=kT, density=density, nk=nk, nk_fs=nk_fs, energy_unit="t")
    fixed = run_fluctuation_pairing(wtb, kernel=kern, **common)
    scaled = run_fluctuation_pairing(wtb, kernel=kern, alpha_stoner_target=alpha_stoner_target, **common)

    def rpa_block(res: FluctuationPairingResult) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "stable": res.stable,
            "alpha_spin": res.rpa.alpha_spin,
            "alpha_charge": res.rpa.alpha_charge,
            "interaction_scale": res.interaction_scale,
            "unstable_channels": [m.channel for m in res.rpa.instabilities],
        }
        if res.stable:
            lev = res.classification[0]
            dens = res.rpa.pairs.density_indices()
            chi = np.real(res.rpa.chi_spin[:, :, dens][:, :, :, dens])
            n1, n2 = chi.shape[:2]
            cos_x = np.cos(2.0 * math.pi * np.arange(n1) / n1)[:, None]
            out.update(
                {
                    "leading": _leading_label(lev),
                    "lambda_1": float(lev["eigenvalues"][0]),
                    "inter_site_pair_weight": lev.get("inter_site_pair_weight"),
                    "interlayer_rung_spin_response": float(np.mean(chi[:, :, 0, 1])) if n_layers > 1 else None,
                    "intralayer_nn_spin_response": float(np.mean(chi[:, :, 0, 0] * cos_x)),
                    "certificate_passed": res.certificate.passed,
                }
            )
        return out

    ed = dict(model.exact_sector_ed(compute_gap=False)) if ed_result is None else dict(ed_result)
    ed_channel = _ED_CANDIDATE_TO_CHANNEL.get(str(ed.get("dominant_pairing_candidate")), "other")
    rpa_fixed, rpa_scaled = rpa_block(fixed), rpa_block(scaled)

    def sign(x: Any) -> int | None:
        return None if x is None else int(np.sign(float(x)))

    rows = [
        {
            "quantity": "pairing symmetry",
            "rpa": rpa_scaled.get("leading"),
            "cluster": ed_channel,
            "agree": bool(str(rpa_scaled.get("leading", "")).split(" ")[0] == ed_channel),
            "note": "leading RPA eigenvector at fixed alpha_S vs dominant connected pair correlation of the cluster",
        },
        {
            "quantity": "sign of interlayer (rung) spin correlation",
            "rpa": sign(rpa_scaled.get("interlayer_rung_spin_response")),
            "cluster": sign(ed.get("mean_interlayer_rung_spin_corr")),
            "agree": sign(rpa_scaled.get("interlayer_rung_spin_response")) == sign(ed.get("mean_interlayer_rung_spin_corr")),
            "note": "static local response (RPA) vs equal-time <S.S> (cluster)",
        },
        {
            "quantity": "sign of in-plane nearest-neighbour spin correlation",
            "rpa": sign(rpa_scaled.get("intralayer_nn_spin_response")),
            "cluster": sign(ed.get("mean_intralayer_nn_spin_corr")),
            "agree": sign(rpa_scaled.get("intralayer_nn_spin_response")) == sign(ed.get("mean_intralayer_nn_spin_corr")),
            "note": "static response (RPA) vs equal-time <S.S> (cluster)",
        },
    ]
    out: Dict[str, Any] = {
        "parameters": {
            "t": model.t, "t_prime": model.t_prime, "t_perp": model.t_perp, "U": model.U, "J_perp": model.J_perp,
            "V_perp": model.V_perp, "V_intra": model.V_intra, "filling_per_site": density / n_layers,
            "cluster": [model.lx, model.ly, n_layers],
        },
        "rpa_fixed_interaction": rpa_fixed,
        "rpa_fixed_stoner": rpa_scaled,
        "cluster": {
            k: ed.get(k)
            for k in (
                "method", "dominant_pairing_candidate", "s_pm_sign_reversal_verified", "intralayer_d_wave_sign_reversal_verified",
                "pair_spm_band_contrast_nonlocal_sum", "pair_plaquette_dwave_conn_mean", "pair_plaquette_ext_s_conn_mean",
                "mean_interlayer_rung_spin_corr", "mean_intralayer_nn_spin_corr", "layer_densities", "energy",
            )
        },
        "comparison": rows,
        "all_agree": bool(all(r["agree"] for r in rows)),
        "rpa_paramagnet_stable_at_model_interaction": rpa_fixed["stable"],
        "caveats": [
            "The RPA eigenvalue and cluster pair correlations are different physical quantities; only symmetry, signs and trends are compared.",
            "The cluster has a handful of k points and, unless Lx = Ly, no C4 symmetry, so its d-wave / s+- discrimination is weak.",
            "If the RPA paramagnet is unstable at the model's U, the weak-coupling ranking exists only at a reduced interaction (fixed alpha_S).",
        ]
        + (
            [
                "Magnetic fields (hz / layer_fields) present on the MultilayerHubbardModel are omitted in the paramagnetic RPA calculation."
            ]
            if (
                abs(float(getattr(model, "hz", 0.0))) > 1.0e-12
                or (
                    getattr(model, "layer_fields", None) is not None
                    and any(abs(float(v)) > 1.0e-12 for v in getattr(model, "layer_fields"))
                )
            )
            else []
        ),
    }
    if cdmft_kwargs is not None:
        from .dmft import run_bilayer_rung_cdmft

        if n_layers != 2:
            raise ValueError("run_bilayer_rung_cdmft handles bilayers only.")
        c = run_bilayer_rung_cdmft(
            U_meV=float(model.U), t_meV=float(model.t), t_prime_meV=float(model.t_prime), t_perp_meV=float(model.t_perp),
            J_perp_meV=float(model.J_perp), **dict(cdmft_kwargs),
        )
        band_fill = fermi_surface_topology(scaled.normal_state, scaled.fermi_surface)["band_fillings"] if scaled.stable else None
        out["cdmft"] = {
            "converged": c.converged,
            "layer_occupancy": c.layer_occupancy,
            "bonding_occupancy": c.bonding_occupancy,
            "antibonding_occupancy": c.antibonding_occupancy,
            "z_bonding": c.z_bonding,
            "z_antibonding": c.z_antibonding,
            "local_interlayer_pair_weight": c.local_interlayer_pair_weight,
            "regime_diagnosis": c.regime_diagnosis,
            "rpa_noninteracting_band_fillings": band_fill,
            "note": "CDMFT filling is set by its own mu; compare only if layer_occupancy matches filling_per_site.",
        }
    return out


def _scale_interaction_kernel(kernel: InteractionKernel, factor: float) -> InteractionKernel:
    """Returns a copy of `kernel` with all local and q-dependent vertices multiplied by `factor`."""
    return kernel.scaled(float(factor))


def _channel_from_classification(lev: Mapping[str, Any] | None) -> str:
    if lev is None:
        return "none"
    irrep = str(lev.get("irrep", "none"))
    if irrep in ("A1g", "Ag") and bool(lev.get("is_s_plus_minus")):
        return "s+-"
    return irrep


def compare_weak_and_strong_pairing(
    wtb_or_model: Any,
    kernel: InteractionKernel | None = None,
    *,
    density: float | None = None,
    kT_rpa: float = 8.0,
    alpha_stoner_target: float = 0.90,
    nk_rpa: int | Tuple[int, int] = 16,
    nk_fs: int | Tuple[int, int] = 12,
    include_eliashberg: bool = True,
    kT_eliashberg: float | None = None,
    nk_eliashberg: int | Tuple[int, int] = 12,
    n_matsubara: int = 12,
    include_flex: bool = True,
    flex_kernel: InteractionKernel | None = None,
    kT_flex: float | None = None,
    nk_flex: int | Tuple[int, int] = (12, 12),
    n_freq_flex: int = 24,
    max_iter_flex: int = 25,
    sublattice_groups: Mapping[str, Sequence[int]] | None = None,
    bulk_group: str | None = None,
    cluster_shape: Sequence[int] = (2, 2),
    cluster_bc: Sequence[str] | str = "open",
    strong_kernel: InteractionKernel | None = None,
    cluster_temperature_K: float | None = None,
    include_tj: bool = False,
    strong_hubbard_u_over_t: float = 8.0,
    exact_dim_threshold: int = 512,
    n_samples_ftlm: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compares weak-coupling momentum-space pairing (`RPA`, linearized `Eliashberg`, self-consistent `FLEX`)
    against strong-coupling real-space cluster pairing (`FermionGraphModel` FTLM/ED, plus `MultilayerHubbardModel`
    and Schrieffer-Wolff `TJLatticeModel` ED for single-orbital multilayer models) on the identical
    Hamiltonian convention.

    Accepts either a `(WannierTightBinding, InteractionKernel)` pair (arbitrary multi-orbital / multilayer
    models in `meV`) or a `MultilayerHubbardModel`. Reports only physically comparable quantities:
    dominant pairing symmetry (`B1g` d-wave vs `s+-`), spin/pair correlation signs, and parameter-response
    regimes, never asserting numerical equality between weak-coupling `lambda` and finite-cluster `P^{conn}`.
    """
    from .fluctuation_eliashberg import run_linearized_eliashberg
    from .fluctuation_flex import run_flex
    from .fluctuation_flex_gap import run_flex_gap
    from .lattice_graph import FermionGraphModel
    from .tpq import run_fermion_ftlm_thermodynamics
    from .units import KB_MEV_PER_K

    is_mh_model = hasattr(wtb_or_model, "n_layers") and hasattr(wtb_or_model, "t_perp") and hasattr(wtb_or_model, "exact_sector_ed")
    mh_ref_model: Any = None
    extra_caveats: List[str] = []
    if is_mh_model:
        mh_ref_model = wtb_or_model
        e_scale = 100.0
        n_layers = int(mh_ref_model.n_layers)
        wtb = layered_stack_wannier(
            t=e_scale * float(mh_ref_model.t),
            t_prime=e_scale * float(mh_ref_model.t_prime),
            n_layers=n_layers,
            t_perp=e_scale * float(mh_ref_model.t_perp),
        )
        lp = getattr(mh_ref_model, "layer_potentials", None)
        if lp is not None and len(lp) == n_layers and any(abs(float(v)) > 0.0 for v in lp):
            r0_idx = wtb._find_r_index((0, 0, 0))
            if r0_idx is not None:
                h_r_mod = wtb.h_r_meV.copy()
                for l_i, v_l in enumerate(lp):
                    h_r_mod[r0_idx, l_i, l_i] += e_scale * float(v_l) * float(wtb.ndegen[r0_idx])
                wtb = WannierTightBinding(
                    num_wann=wtb.num_wann,
                    r_vectors=wtb.r_vectors.copy(),
                    ndegen=wtb.ndegen.copy(),
                    h_r_meV=h_r_mod,
                    orbital_site_indices=list(wtb.orbital_site_indices),
                    orbital_labels=list(wtb.orbital_labels),
                    spinor=wtb.spinor,
                    fermi_energy_meV=wtb.fermi_energy_meV,
                    spread_angstrom2=wtb.spread_angstrom2,
                )
        hz_m = float(getattr(mh_ref_model, "hz", 0.0))
        lf_m = getattr(mh_ref_model, "layer_fields", None)
        if abs(hz_m) > 1.0e-12 or (lf_m is not None and any(abs(float(v)) > 1.0e-12 for v in lf_m)):
            extra_caveats.append(
                "Magnetic fields (hz / layer_fields) on MultilayerHubbardModel are omitted in paramagnetic "
                "RPA/Eliashberg/FLEX and cluster_ftlm (only hubbard_ed retains them)."
            )
        dens = float(mh_ref_model.n_elec) / float(mh_ref_model.lx * mh_ref_model.ly) if density is None else float(density)
        if kernel is None:
            kern = hubbard_kernel(list(range(n_layers)), e_scale * float(mh_ref_model.U))
            jp_val = float(getattr(mh_ref_model, "J_perp", 0.0))
            v_in = float(getattr(mh_ref_model, "V_intra", 0.0))
            v_perp = float(getattr(mh_ref_model, "V_perp", 0.0))
            ex_bonds: List[Tuple[int, int, Tuple[int, int], float]] = []
            den_bonds: List[Tuple[int, int, Tuple[int, int], float]] = []
            if abs(jp_val) > 0.0 and n_layers >= 2:
                for l_i in range(n_layers - 1):
                    ex_bonds.append((l_i, l_i + 1, (0, 0), e_scale * jp_val))
            if abs(v_perp) > 0.0 and n_layers >= 2:
                for l_i in range(n_layers - 1):
                    den_bonds.append((l_i, l_i + 1, (0, 0), e_scale * v_perp))
            if abs(v_in) > 0.0:
                for l_i in range(n_layers):
                    den_bonds.append((l_i, l_i, (1, 0), e_scale * v_in))
                    den_bonds.append((l_i, l_i, (0, 1), e_scale * v_in))
            if ex_bonds or den_bonds:
                kern = with_intersite_terms(
                    kern,
                    density_bonds=den_bonds,
                    exchange_bonds=ex_bonds,
                    exchange_origin="independent_exchange",
                )
        else:
            kern = kernel
        cluster_shape = (int(mh_ref_model.lx), int(mh_ref_model.ly))
        cluster_bc = (str(mh_ref_model.bc_x), str(mh_ref_model.bc_y))
    else:
        wtb = wtb_or_model
        if kernel is None:
            raise ValueError("kernel is required when passing a WannierTightBinding model.")
        kern = kernel
        dens = float(wtb.num_wann) if density is None else float(density)

    # 1. Weak-coupling pairing solvers (RPA -> Eliashberg -> FLEX)
    rpa_fixed = run_fluctuation_pairing(wtb, kernel=kern, kT=float(kT_rpa), density=dens, nk=nk_rpa, nk_fs=nk_fs)
    rpa_scaled = run_fluctuation_pairing(
        wtb, kernel=kern, kT=float(kT_rpa), density=dens, nk=nk_rpa, nk_fs=nk_fs, alpha_stoner_target=float(alpha_stoner_target)
    )
    rpa_ch = _channel_from_classification(rpa_scaled.leading)
    weak_out: Dict[str, Any] = {
        "rpa": {
            "stable_at_input_kernel": bool(rpa_fixed.stable),
            "alpha_spin_input": float(rpa_fixed.rpa.alpha_spin),
            "alpha_spin_scaled": float(rpa_scaled.rpa.alpha_spin),
            "interaction_scale": float(rpa_scaled.interaction_scale),
            "leading_channel": rpa_ch,
            "irrep": None if rpa_scaled.leading is None else rpa_scaled.leading["irrep"],
            "is_s_plus_minus": None if rpa_scaled.leading is None else rpa_scaled.leading.get("is_s_plus_minus"),
            "eigenvalue": None if rpa_scaled.leading is None else float(rpa_scaled.leading["eigenvalues"][0]),
        }
    }
    weak_channels: List[str] = [rpa_ch]

    if include_eliashberg:
        kt_el = float(kT_rpa * 1.25 if kT_eliashberg is None else kT_eliashberg)
        el_int_scale = 0.95 * float(rpa_scaled.interaction_scale)
        ns_el = normal_state(wtb, nk=nk_eliashberg, kT=kt_el, density=dens)
        kern_el = _scale_interaction_kernel(kern, el_int_scale)
        el_res = run_linearized_eliashberg(
            ns_el,
            kern_el,
            n_matsubara=int(n_matsubara),
            nk_fs=nk_fs,
            solve_comparison_variants=False,
        )
        el_lead = el_res["classification"][0] if el_res.get("classification") else None
        el_ch = _channel_from_classification(el_lead)
        weak_out["eliashberg"] = {
            "kT": kt_el,
            "interaction_scale": el_int_scale,
            "leading_channel": el_ch,
            "irrep": None if el_lead is None else el_lead.get("irrep"),
            "is_s_plus_minus": None if el_lead is None else el_lead.get("is_s_plus_minus"),
            "eigenvalue": None if el_lead is None else float(el_lead.get("eigenvalue", el_lead.get("eigenvalues", [0.0])[0])),
        }
        weak_channels.append(el_ch)

    if include_flex:
        kt_fl = float(kT_rpa * 1.5 if kT_flex is None else kT_flex)
        fl_int_scale = 1.0 if (flex_kernel is not None or rpa_fixed.stable) else float(rpa_scaled.interaction_scale)
        kern_fl = (
            flex_kernel
            if flex_kernel is not None
            else (kern if rpa_fixed.stable else _scale_interaction_kernel(kern, float(rpa_scaled.interaction_scale)))
        )
        nk_fl_tup = (int(nk_flex), int(nk_flex)) if isinstance(nk_flex, int) else (int(nk_flex[0]), int(nk_flex[1]))
        fl_res = run_flex(
            wtb,
            kern_fl,
            nk=nk_fl_tup,
            kT=kt_fl,
            density=dens,
            n_freq=int(n_freq_flex),
            max_iter=int(max_iter_flex),
            tol=1.0e-4,
        )
        ns_fl = normal_state(wtb, nk=nk_fl_tup, kT=kt_fl, density=dens)
        fg_res = run_flex_gap(
            fl_res,
            ns=ns_fl,
            n_eig=4,
            nk_fs=nk_fs,
            sublattice_groups=sublattice_groups,
            bulk_group=bulk_group,
        )
        dyn_ent = fg_res["solutions"]["dynamic"]
        fg_lead = dyn_ent.get("leading_fermi_surface_even")
        fg_ch = _channel_from_classification(fg_lead)
        weak_out["flex"] = {
            "kT": kt_fl,
            "interaction_scale": fl_int_scale,
            "converged": bool(fl_res.converged),
            "alpha_spin": float(fl_res.alpha_spin),
            "alpha_charge": float(fl_res.alpha_charge),
            "leading_channel": fg_ch,
            "irrep": None if fg_lead is None else fg_lead.get("irrep"),
            "is_s_plus_minus": None if fg_lead is None else fg_lead.get("is_s_plus_minus"),
            "eigenvalue": None if fg_lead is None else float(fg_lead.get("eigenvalue", 0.0)),
            "irrep_purity": None if fg_lead is None else float(fg_lead.get("irrep_purity", 0.0)),
            "leading_bulk_even": dyn_ent.get("leading_bulk_even"),
        }
        weak_channels.append(fg_ch)

    weak_agree = len(set(weak_channels)) == 1 and weak_channels[0] not in ("none", "unlabelled", "A")
    if not weak_agree and len(set(weak_channels)) == 1 and weak_channels[0] in ("unlabelled", "A"):
        if (
            rpa_scaled.fermi_surface is not None
            and rpa_scaled.solution is not None
            and include_eliashberg
            and "eliashberg" in weak_out
            and not include_flex
        ):
            el_sol = el_res["solution"]
            g_rpa = rpa_scaled.solution.gaps[:, 0]
            g_el_raw = el_sol.phi[0, 0] / el_sol.z[0]
            if g_rpa.shape == g_el_raw.shape:
                w_fs = rpa_scaled.fermi_surface.weight
                g_r = g_rpa / max(math.sqrt(float(np.sum(w_fs * np.abs(g_rpa) ** 2))), 1.0e-300)
                g_e = g_el_raw / max(math.sqrt(float(np.sum(w_fs * np.abs(g_el_raw) ** 2))), 1.0e-300)
                overlap = abs(float(np.real(np.sum(w_fs * np.conj(g_r) * g_e))))
                weak_agree = overlap >= 0.70

    # 2. Strong-coupling real-space cluster pairing (FermionGraphModel FTLM + optional MultilayerHubbard / t-J ED)
    shp = tuple(int(x) for x in cluster_shape)
    n_cells = int(math.prod(shp))
    n_elec_tgt = dens * float(n_cells)
    is_int_ne = abs(n_elec_tgt - round(n_elec_tgt)) <= 1.0e-6
    n_elec_int = int(round(n_elec_tgt))
    kern_str = kern if strong_kernel is None else strong_kernel
    c_model = FermionGraphModel.from_wannier_cluster(
        wtb,
        kern_str,
        shape=shp,
        bc=cluster_bc,
        n_elec=n_elec_int if is_int_ne else None,
        optimize_1d_ordering=False,
    )

    m_orb = int(wtb.num_wann)
    cell_of: Dict[Tuple[int, int], int] = {}
    for c_idx in range(n_cells):
        tag = c_model.orbital_labels[c_idx * m_orb].split("_", 1)[0][1:]
        parts = [int(p) for p in tag.split("x")]
        cx = parts[0]
        cy = parts[1] if len(parts) > 1 else 0
        cell_of[(cx, cy)] = c_idx

    def _orb(cx: int, cy: int, a: int) -> int:
        return cell_of[(cx, cy)] * m_orb + a

    site_to_orbs: Dict[int, List[int]] = {}
    for a_i, s_id in enumerate(wtb.orbital_site_indices):
        site_to_orbs.setdefault(int(s_id), []).append(a_i)
    site_keys = sorted(site_to_orbs.keys())

    inplane_quads: List[Tuple[int, int, int, int]] = []
    inplane_perp_quads: List[Tuple[int, int, int, int]] = []
    rung_quads: List[Tuple[int, int, int, int]] = []
    spin_bonds: List[Tuple[int, int]] = []
    if (0, 0) in cell_of and (1, 0) in cell_of:
        for a_i in range(m_orb):
            spin_bonds.append((_orb(0, 0, a_i), _orb(1, 0, a_i)))
    if (0, 0) in cell_of and (1, 0) in cell_of and (0, 1) in cell_of and (1, 1) in cell_of:
        for a_i in range(m_orb):
            inplane_quads.append((_orb(0, 0, a_i), _orb(1, 0, a_i), _orb(0, 1, a_i), _orb(1, 1, a_i)))
            inplane_quads.append((_orb(0, 0, a_i), _orb(0, 1, a_i), _orb(1, 0, a_i), _orb(1, 1, a_i)))
            inplane_perp_quads.append((_orb(0, 0, a_i), _orb(1, 0, a_i), _orb(0, 0, a_i), _orb(0, 1, a_i)))
            inplane_perp_quads.append((_orb(0, 0, a_i), _orb(1, 0, a_i), _orb(1, 0, a_i), _orb(1, 1, a_i)))
            inplane_perp_quads.append((_orb(0, 1, a_i), _orb(1, 1, a_i), _orb(0, 0, a_i), _orb(0, 1, a_i)))
            inplane_perp_quads.append((_orb(0, 1, a_i), _orb(1, 1, a_i), _orb(1, 0, a_i), _orb(1, 1, a_i)))
    n_inplane_spin = len(spin_bonds)
    if len(site_keys) >= 2:
        s0, s1 = site_keys[0], site_keys[1]
        n_loc = min(len(site_to_orbs[s0]), len(site_to_orbs[s1]))
        coords_list = sorted(cell_of.keys())
        for loc_k in range(n_loc):
            a0, a1 = site_to_orbs[s0][loc_k], site_to_orbs[s1][loc_k]
            if (0, 0) in cell_of:
                spin_bonds.append((_orb(0, 0, a0), _orb(0, 0, a1)))
            for i_c in range(len(coords_list)):
                for j_c in range(i_c + 1, len(coords_list)):
                    c1, c2 = coords_list[i_c], coords_list[j_c]
                    rung_quads.append((_orb(c1[0], c1[1], a0), _orb(c1[0], c1[1], a1), _orb(c2[0], c2[1], a0), _orb(c2[0], c2[1], a1)))

    all_quads = inplane_quads + inplane_perp_quads + rung_quads
    t_cl_k = float(cluster_temperature_K if cluster_temperature_K is not None else max(10.0, float(kT_rpa) / KB_MEV_PER_K))
    ftlm_res = run_fermion_ftlm_thermodynamics(
        c_model,
        [t_cl_k],
        ensemble=("canonical_n" if is_int_ne else "grand_canonical"),
        target_n_elec=n_elec_tgt,
        exact_dim_threshold=int(exact_dim_threshold),
        n_samples=int(n_samples_ftlm),
        spin_probe_bonds=spin_bonds,
        pair_probe_quads=all_quads,
        seed=int(seed),
    )
    p_conn_0 = ftlm_res.pair_singlet_conn[0] if all_quads else np.zeros(0, dtype=np.float64)
    sp_0 = ftlm_res.spin_bond_corr[0] if spin_bonds else np.zeros(0, dtype=np.float64)
    n_in_q = len(inplane_quads)
    n_perp_q = len(inplane_perp_quads)
    mean_in_p = float(np.mean(p_conn_0[:n_in_q])) if n_in_q > 0 else None
    mean_in_perp_p = float(np.mean(p_conn_0[n_in_q : n_in_q + n_perp_q])) if n_perp_q > 0 else None
    mean_dwave_ftlm = (0.5 * (mean_in_p - mean_in_perp_p)) if (mean_in_p is not None and mean_in_perp_p is not None) else None
    mean_exts_ftlm = (0.5 * (mean_in_p + mean_in_perp_p)) if (mean_in_p is not None and mean_in_perp_p is not None) else None
    mean_rung_p = float(np.mean(p_conn_0[n_in_q + n_perp_q :])) if len(rung_quads) > 0 else None
    mean_in_sp = float(np.mean(sp_0[:n_inplane_spin])) if n_inplane_spin > 0 else None
    mean_rung_sp = float(np.mean(sp_0[n_inplane_spin:])) if len(spin_bonds) > n_inplane_spin else None

    strong_out: Dict[str, Any] = {
        "cluster_ftlm": {
            "method_used": ftlm_res.method_used,
            "ensemble": ftlm_res.ensemble,
            "temperature_K": t_cl_k,
            "n_orbitals": int(c_model.n_orbitals),
            "n_physical_sites": int(c_model.n_physical_sites),
            "mean_intralayer_parallel_pair_conn": mean_in_p,
            "mean_intralayer_dwave_pair_conn": mean_dwave_ftlm,
            "mean_intralayer_ext_s_pair_conn": mean_exts_ftlm,
            "mean_interlayer_rung_pair_conn": mean_rung_p,
            "mean_inplane_spin_corr": mean_in_sp,
            "mean_interlayer_rung_spin_corr": mean_rung_sp,
        }
    }

    if mh_ref_model is not None or include_tj:
        from .multilayer_hubbard import MultilayerHubbardModel
        from .tj_model import TJLatticeModel

        can_build_mh = True
        if mh_ref_model is not None:
            mh_ed = dict(mh_ref_model.exact_sector_ed(compute_gap=False, use_cpp=True))
            t_v = float(mh_ref_model.t)
            tp_v = float(mh_ref_model.t_prime)
            tperp_v = float(mh_ref_model.t_perp)
            u_v = float(mh_ref_model.U)
            jp_bare = float(mh_ref_model.J_perp)
            v_in_m = float(getattr(mh_ref_model, "V_intra", 0.0))
            v_perp_m = float(getattr(mh_ref_model, "V_perp", 0.0))
            lp_m = getattr(mh_ref_model, "layer_potentials", None)
            lx_m, ly_m, nl_m = int(mh_ref_model.lx), int(mh_ref_model.ly), int(mh_ref_model.n_layers)
            bcx_m, bcy_m = str(mh_ref_model.bc_x), str(mh_ref_model.bc_y)
            nu_m, nd_m = int(mh_ref_model.n_up), int(mh_ref_model.n_down)
        else:
            nl_m = len(site_keys)
            lx_m, ly_m = int(shp[0]), int(shp[1] if len(shp) > 1 else 1)
            bcx_m = str(cluster_bc if isinstance(cluster_bc, str) else cluster_bc[0])
            bcy_m = str(cluster_bc if isinstance(cluster_bc, str) else cluster_bc[1])
            unrep_reasons: List[str] = []
            if int(wtb.num_wann) != nl_m:
                unrep_reasons.append(f"multi-orbital model (num_wann={wtb.num_wann} != n_layers={nl_m})")
            r_10 = wtb._find_r_index((1, 0, 0))
            r_01 = wtb._find_r_index((0, 1, 0))
            h10_00 = float(np.real(wtb.h_r_meV[r_10, 0, 0] / wtb.ndegen[r_10])) if r_10 is not None else -1.0
            t_v = abs(h10_00) if r_10 is not None else 1.0
            t_y = abs(float(np.real(wtb.h_r_meV[r_01, 0, 0] / wtb.ndegen[r_01]))) if r_01 is not None else t_v
            if t_v <= 1.0e-12:
                t_v = 1.0
            tol_h = 1.0e-6 * max(t_v, t_y, 1.0)
            if abs(t_y - t_v) > tol_h:
                unrep_reasons.append(f"anisotropic in-plane hopping (t_x={t_v:.4g}, t_y={t_y:.4g})")
            r_11 = wtb._find_r_index((1, 1, 0))
            h11_00 = float(np.real(wtb.h_r_meV[r_11, 0, 0] / wtb.ndegen[r_11])) if r_11 is not None else 0.0
            tp_v = -h11_00
            r_00 = wtb._find_r_index((0, 0, 0))
            lp_m = None
            if r_00 is not None and wtb.num_wann >= nl_m:
                diag_00 = [float(np.real(wtb.h_r_meV[r_00, l_i, l_i] / wtb.ndegen[r_00])) for l_i in range(nl_m)]
                if any(abs(v - diag_00[0]) > 1.0e-12 for v in diag_00):
                    lp_m = tuple(v - diag_00[0] for v in diag_00)
            if nl_m >= 2 and r_00 is not None and wtb.num_wann >= 2:
                h00_01 = float(np.real(wtb.h_r_meV[r_00, 0, 1] / wtb.ndegen[r_00]))
                tperp_v = abs(h00_01)
            else:
                h00_01 = 0.0
                tperp_v = 0.0

            # Audit every hopping term in wtb.h_r_meV for exact representability by MultilayerHubbardModel
            nn_vecs = {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)}
            nnn_vecs = {(1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)}
            has_layer_diff_t = False
            has_diag_interlayer = False
            has_other_hop = False
            has_complex_hop = False
            nn_seen: Dict[Tuple[int, Tuple[int, int, int]], float] = {}
            nnn_seen: Dict[Tuple[int, Tuple[int, int, int]], float] = {}
            for r_idx in range(len(wtb.r_vectors)):
                rv = (int(wtb.r_vectors[r_idx, 0]), int(wtb.r_vectors[r_idx, 1]), int(wtb.r_vectors[r_idx, 2]))
                h_mat = wtb.h_r_meV[r_idx] / float(wtb.ndegen[r_idx])
                if float(np.max(np.abs(np.imag(h_mat)))) > tol_h:
                    has_complex_hop = True
                h_re = np.real(h_mat)
                for i_o in range(int(wtb.num_wann)):
                    for j_o in range(int(wtb.num_wann)):
                        v_ij = float(h_re[i_o, j_o])
                        if rv == (0, 0, 0):
                            if i_o == j_o:
                                continue
                            if abs(i_o - j_o) == 1:
                                if abs(v_ij - h00_01) > tol_h:
                                    has_layer_diff_t = True
                            elif abs(v_ij) > tol_h:
                                has_other_hop = True
                        elif rv in nn_vecs:
                            if i_o == j_o:
                                nn_seen[(i_o, rv)] = v_ij
                            elif abs(v_ij) > tol_h:
                                has_diag_interlayer = True
                        elif rv in nnn_vecs:
                            if i_o == j_o:
                                nnn_seen[(i_o, rv)] = v_ij
                            elif abs(v_ij) > tol_h:
                                has_diag_interlayer = True
                        else:
                            if abs(v_ij) > tol_h:
                                has_other_hop = True
            for l_i in range(nl_m):
                for rv in nn_vecs:
                    if abs(nn_seen.get((l_i, rv), 0.0) - h10_00) > tol_h:
                        has_layer_diff_t = True
                for rv in nnn_vecs:
                    if abs(nnn_seen.get((l_i, rv), 0.0) - h11_00) > tol_h:
                        has_layer_diff_t = True
            if has_complex_hop:
                unrep_reasons.append("complex hopping matrix elements")
            if has_diag_interlayer:
                unrep_reasons.append("off-vertical/diagonal interlayer hopping")
            if has_layer_diff_t:
                unrep_reasons.append("layer-dependent or anisotropic intralayer/interlayer hopping")
            if has_other_hop:
                unrep_reasons.append("longer-range or non-adjacent-layer hopping")

            dens_idx_k = kern_str.pairs.density_indices()
            u_diag = np.real(np.diag(kern_str.u_spin)[dens_idx_k])
            u_v = float(np.mean(u_diag)) if (u_diag.size > 0 and float(np.mean(u_diag)) > 1.0e-12) else float(strong_hubbard_u_over_t) * t_v
            if u_diag.size > 1 and float(np.ptp(u_diag)) > 1.0e-6 * max(u_v, 1.0):
                unrep_reasons.append(f"layer-dependent Hubbard U ({u_diag.tolist()})")

            jp_by_rung: Dict[int, float] = {l_i: 0.0 for l_i in range(max(0, nl_m - 1))}
            has_unrep_ex = False
            for _a, _b, _r, _jv in kern_str.metadata.get("intersite_exchange_bonds", ()):
                jv_f = float(_jv)
                if abs(jv_f) <= 1.0e-12:
                    continue
                if tuple(_r) == (0, 0) and abs(int(_a) - int(_b)) == 1:
                    rk = min(int(_a), int(_b))
                    jp_by_rung[rk] = jp_by_rung.get(rk, 0.0) + jv_f
                else:
                    has_unrep_ex = True
            jp_vals = list(jp_by_rung.values())
            jp_bare = float(jp_vals[0]) if jp_vals else 0.0
            if jp_vals and any(abs(v - jp_bare) > 1.0e-6 * max(abs(jp_bare), 1.0) for v in jp_vals):
                has_unrep_ex = True
            if has_unrep_ex:
                unrep_reasons.append("in-plane or non-uniform intersite exchange bonds")

            vx_by_l: List[float] = [0.0] * nl_m
            vy_by_l: List[float] = [0.0] * nl_m
            vp_by_rung: Dict[int, float] = {l_i: 0.0 for l_i in range(max(0, nl_m - 1))}
            has_unrep_v = False
            for _a, _b, _r, _vv in kern_str.metadata.get("intersite_density_bonds", ()):
                vv_f = float(_vv)
                if abs(vv_f) <= 1.0e-12:
                    continue
                ia, ib, rt = int(_a), int(_b), tuple(_r)
                if ia == ib and 0 <= ia < nl_m and rt in ((1, 0), (-1, 0)):
                    vx_by_l[ia] += vv_f
                elif ia == ib and 0 <= ia < nl_m and rt in ((0, 1), (0, -1)):
                    vy_by_l[ia] += vv_f
                elif abs(ia - ib) == 1 and rt == (0, 0):
                    rk = min(ia, ib)
                    vp_by_rung[rk] = vp_by_rung.get(rk, 0.0) + vv_f
                else:
                    has_unrep_v = True
            v_in_all = vx_by_l + vy_by_l
            v_in_m = float(v_in_all[0]) if v_in_all else 0.0
            if v_in_all and any(abs(v - v_in_m) > 1.0e-6 * max(abs(v_in_m), 1.0) for v in v_in_all):
                has_unrep_v = True
            vp_vals = list(vp_by_rung.values())
            v_perp_m = float(vp_vals[0]) if vp_vals else 0.0
            if vp_vals and any(abs(v - v_perp_m) > 1.0e-6 * max(abs(v_perp_m), 1.0) for v in vp_vals):
                has_unrep_v = True
            if has_unrep_v:
                unrep_reasons.append("anisotropic, layer-dependent, or non-standard intersite density interaction V")

            if unrep_reasons:
                can_build_mh = False
                extra_caveats.append(
                    "Omitted isotropic MultilayerHubbardModel / TJLatticeModel hubbard_ed and tj_ed entries "
                    "because the Wannier/kernel model contains terms they cannot faithfully represent: "
                    + "; ".join(unrep_reasons)
                    + ". Full cluster_ftlm results retain all model terms."
                )
            else:
                nu_m = (n_elec_int + (n_elec_int & 1)) // 2
                nd_m = n_elec_int - nu_m
                mh_tmp = MultilayerHubbardModel(
                    lx_m,
                    ly_m,
                    nl_m,
                    bc_x=bcx_m,
                    bc_y=bcy_m,
                    t=t_v,
                    t_prime=tp_v,
                    t_perp=tperp_v,
                    U=u_v,
                    J_perp=jp_bare,
                    V_intra=v_in_m,
                    V_perp=v_perp_m,
                    layer_potentials=lp_m,
                    n_up=nu_m,
                    n_down=nd_m,
                )
                mh_ed = dict(mh_tmp.exact_sector_ed(compute_gap=False, use_cpp=True))

        def _opt_float(d: Mapping[str, Any], key: str) -> float | None:
            v = d.get(key)
            return None if v is None else float(v)

        if can_build_mh:
            strong_out["hubbard_ed"] = {
                "pair_plaquette_dwave_conn_mean": _opt_float(mh_ed, "pair_plaquette_dwave_conn_mean"),
                "pair_plaquette_ext_s_conn_mean": _opt_float(mh_ed, "pair_plaquette_ext_s_conn_mean"),
                "pair_interlayer_nonlocal_nn_mean": _opt_float(mh_ed, "pair_interlayer_nonlocal_nn_mean"),
                "pair_interband_BA_conn": _opt_float(mh_ed, "pair_interband_BA_conn"),
                "mean_interlayer_rung_spin_corr": _opt_float(mh_ed, "mean_interlayer_rung_spin_corr"),
                "mean_intralayer_nn_spin_corr": _opt_float(mh_ed, "mean_intralayer_nn_spin_corr"),
            }
            if include_tj and (nu_m + nd_m) <= lx_m * ly_m * nl_m:
                tj_m = TJLatticeModel(
                    lx=lx_m,
                    ly=ly_m,
                    n_layers=nl_m,
                    bc_x=bcx_m,
                    bc_y=bcy_m,
                    t=t_v,
                    t_prime=tp_v,
                    t_perp=tperp_v,
                    J=4.0 * (t_v ** 2) / u_v,
                    J_prime=4.0 * (tp_v ** 2) / u_v,
                    J_perp=jp_bare + (4.0 * (tperp_v ** 2) / u_v if nl_m >= 2 else 0.0),
                    V_intra=v_in_m,
                    V_perp=(v_perp_m + 0.25 * jp_bare if nl_m >= 2 else 0.0),
                    layer_potentials=lp_m,
                    include_three_site=True,
                    U_parent=u_v,
                    n_up=nu_m,
                    n_down=nd_m,
                )
                tj_ed = dict(tj_m.exact_sector_ed(compute_gap=False, compute_pairing=True, use_cpp=True))
                strong_out["tj_ed"] = {
                    "pair_intralayer_parallel_disjoint_mean": _opt_float(tj_ed, "pair_intralayer_parallel_disjoint_mean"),
                    "pair_interlayer_nonlocal_nn_mean": _opt_float(tj_ed, "pair_interlayer_nonlocal_nn_mean"),
                    "pair_interband_BA_conn": _opt_float(tj_ed, "pair_interband_BA_conn"),
                    "mean_interlayer_rung_spin_corr": _opt_float(tj_ed, "mean_interlayer_rung_spin_corr"),
                    "mean_intralayer_nn_spin_corr": _opt_float(tj_ed, "mean_intralayer_nn_spin_corr"),
                }

    weak_regime = (
        "s_pm_interlayer"
        if rpa_ch == "s+-"
        else (
            "d_wave_intralayer"
            if rpa_ch == "B1g"
            else ("extended_s_intralayer" if rpa_ch in ("A1g", "Ag", "A") else rpa_ch)
        )
    )
    strong_candidates: Dict[str, float] = {}
    if "hubbard_ed" in strong_out:
        hd = strong_out["hubbard_ed"]
        d_val = hd.get("pair_plaquette_dwave_conn_mean")
        s_val = hd.get("pair_plaquette_ext_s_conn_mean")
        r_val = hd.get("pair_interlayer_nonlocal_nn_mean")
        if lx_m >= 2 and ly_m >= 2:
            if d_val is not None and d_val > 0.0:
                strong_candidates["d_wave_intralayer"] = float(d_val)
            if s_val is not None and s_val > 0.0:
                strong_candidates["extended_s_intralayer"] = float(s_val)
        if nl_m >= 2 and r_val is not None and r_val > 0.0:
            strong_candidates["s_pm_interlayer"] = float(r_val)
    else:
        if mean_dwave_ftlm is not None and mean_dwave_ftlm > 0.0:
            strong_candidates["d_wave_intralayer"] = float(mean_dwave_ftlm)
        if mean_exts_ftlm is not None and mean_exts_ftlm > 0.0:
            strong_candidates["extended_s_intralayer"] = float(mean_exts_ftlm)
        if mean_rung_p is not None and mean_rung_p > 0.0:
            strong_candidates["s_pm_interlayer"] = float(mean_rung_p)
    strong_regime = (
        max(strong_candidates.items(), key=lambda kv: kv[1])[0] if strong_candidates else "indeterminate"
    )

    return {
        "density_per_cell": dens,
        "weak_coupling": weak_out,
        "strong_coupling": strong_out,
        "weak_methods_agree": bool(weak_agree),
        "weak_dominant_regime": weak_regime,
        "strong_dominant_regime": strong_regime,
        "regimes_consistent": bool(strong_regime != "indeterminate" and weak_regime == strong_regime),
        "caveats": [
            "Weak-coupling pairing eigenvalues lambda(T) and finite-cluster pair correlations P^{conn}(r) are distinct observables; only dominant symmetry, correlation signs, and parameter-response trends are compared.",
            "Finite clusters have discrete momentum grids; compare trends across interlayer coupling or interaction strength rather than single-point magnitudes.",
        ] + extra_caveats,
    }
