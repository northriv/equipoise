# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized test of dynamics, response and magnetization curves of spin-1/2 models against an independent exact
diagonalization (`tests/random_ed_harness.py` explains seeds, replay and known defects).

Finite temperature, for random clusters of 4 to 6 spins (general exchange, DM, field, g tensor, vacancies, unequal
bonds, energy units, couplings from 0.1 to 20 meV):

- `lehmann` and `barthel` of `run_finite_t_spin_dynamics`, `tpq` (`run_tpq_dynamical_correlations`) and `symmetry`
  (`SymmetryReducedSolver`): `C_ab(q, t)`, `S_ab(q, w)`, `chi''_ab(q, w)`, static susceptibility and NMR `1/T1`.

Zero temperature: `chebyshev`, `tdvp2` and `lanczos` of `run_zero_t_mps_dynamical_structure_factor`: energy, static
structure factor, Chebyshev moments, space-time correlator and broadened spectra.

Magnetization: `plateau` (`solve_magnetization_plateaus`), `sector` (`exact_u1_sector_ed`), `across`
(`exact_ground_ed_across_sectors`), `xxz` (`SpinHalfXXZChain`) and `scan` (`scan_field_magnetization`).

The exact side is `Exact` below. It sums over all pairs of eigenstates and is itself tested against closed forms.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
import warnings
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_reference as ref  # noqa: E402
import random_ed_harness as h  # noqa: E402
import test_random_ed_spin_ground_state as models  # noqa: E402  (only its exact Hamiltonians, not its tests)

import equipoise as eq  # noqa: E402
from equipoise import verification  # noqa: E402
from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver  # noqa: E402
from equipoise.thermo_dynamics import run_finite_t_spin_dynamics  # noqa: E402
from equipoise.tpq import run_tpq_dynamical_correlations  # noqa: E402

Array = np.ndarray

#: One model energy unit in meV. ref: CODATA 2018 (h = 4.135667696e-15 eV s, h c = 1.239841984e-4 eV cm)
UNIT_MEV = {"meV": 1.0, "K": ref.KB_MEV_PER_K, "GHz": 4.135667696e-3, "cm-1": 1.239841984e-1}
#: hbar in meV s, for the relaxation rate. ref: CODATA 2018
HBAR_MEV_S = 6.582119569e-13
#: Nuclear gyromagnetic ratios gamma / 2 pi in MHz/T. ref: IUPAC 2001 recommendations (Harris et al.)
GAMMA_MHZ_T = {"1H": 42.577, "19F": 40.078, "31P": 17.251, "13C": 10.708}
#: The tabulated ratios differ by the diamagnetic shielding of the reference compound (below 0.1 %).
GAMMA_RTOL = 2e-3


# ----------------------------------------------------------------------------------------------------------
# Exact dynamics
# ----------------------------------------------------------------------------------------------------------
class Exact:
    """
    Dynamics of one cluster from its full spectrum. `g` maps spin to the observable, `O_a = sum_b g[a, b] S_b`.

    With `M_a(q) = sum_j exp(-i q r_j) O_ja` and `R_b(q) = (1/|S|) sum_(r0 in S) exp(+i q r0) O_(r0)b` the connected
    correlator averaged over the source sites `S` is
    `C_ab(q, t) = <M_a(q, t) R_b(q)> - <M_a><R_b> = (1/|S|) sum_(r0) sum_j exp(-i q (r_j - r0)) C_(ja, r0 b)(t)`.
    For `S` = all sites this is the usual `<O_q O_q^dag>` with one factor `1/N`.
    """

    def __init__(self, cluster: ref.SpinCluster, unit: float, positions: Array, g: Array) -> None:
        e, self.v = cluster.eigh()
        self.e = e * unit
        self.n = cluster.n
        self.pos = np.asarray(positions, dtype=float).reshape(self.n, -1)
        self.g = np.asarray(g, dtype=float)
        spins = np.array([[self.v.conj().T @ cluster.spin(j, a) @ self.v for j in range(self.n)] for a in range(3)])
        self.ops = np.einsum("ab,bjnm->ajnm", self.g, spins)  # O_ja in the eigenbasis
        self.de = self.e[None, :] - self.e[:, None]  # [n, m]: E_m - E_n

    def weights(self, beta: float | None) -> Array:
        if beta is None:
            gs = self.e - self.e[0] < 1e-9 * max(1.0, float(np.abs(self.e).max()))
            return gs / gs.sum()
        return ref.boltzmann(self.e, beta)

    def target(self, q: Array) -> Array:
        return np.einsum("j,ajnm->anm", np.exp(-1j * self.pos @ q), self.ops)

    def source(self, q: Array, srcs: Sequence[int]) -> Array:
        s = list(srcs)
        return np.einsum("j,ajnm->anm", np.exp(1j * self.pos[s] @ q) / len(s), self.ops[:, s])

    def lines(self, q: Array, srcs: Sequence[int], beta: float | None) -> Tuple[Array, Array]:
        """`(energy, weight[a, b, line])` of the connected `S_ab(q, w)`; the last line is `-<M><R>` at zero energy."""
        p, m, r = self.weights(beta), self.target(q), self.source(q, srcs)
        w = np.einsum("n,anm,bmn->abnm", p, m, r).reshape(3, 3, -1)
        mean = np.outer(np.einsum("n,ann->a", p, m), np.einsum("n,ann->a", p, r))
        return np.append(self.de.ravel(), 0.0), np.concatenate([w, -mean[:, :, None]], axis=2)

    def correlator(self, qs: Array, srcs: Sequence[int], beta: float | None, times: Array) -> Array:
        """`C_ab(q, t)`, shape `(3, 3, n_q, n_t)`."""
        out = np.empty((3, 3, len(qs), len(times)), dtype=complex)
        phase = np.exp(-1j * np.outer(np.append(self.de.ravel(), 0.0), times))
        for iq, q in enumerate(qs):
            out[:, :, iq] = self.lines(q, srcs, beta)[1] @ phase
        return out

    def spacetime(self, srcs: Sequence[int], beta: float | None, times: Array) -> Array:
        """`<O_ja(t) O_(r0)b> - <O_ja><O_(r0)b>`, shape `(3, 3, n_src, n_t, n_sites)`."""
        p = self.weights(beta)
        mean = np.einsum("n,ajnn->aj", p, self.ops).real
        phase = np.exp(-1j * self.de[None] * times[:, None, None])
        out = np.empty((3, 3, len(srcs), len(times), self.n), dtype=complex)
        for k, r0 in enumerate(srcs):
            for b in range(3):
                pb = p[:, None] * self.ops[b, r0].T
                full = np.einsum("ajnm,nm,tnm->atj", self.ops, pb, phase, optimize=True)
                out[:, b, k] = full - mean[:, None, :] * mean[b, r0]
        return out

    def noise(self, j: int, r0: int, beta: float, w0: float, kernel: "Kernel") -> Array:
        """`S_(ja, r0 b)(w0) = int dt W(t) exp(i w0 t) [<O_ja(t) O_(r0)b> - <O_ja><O_(r0)b>]`, shape `(3, 3)`."""
        p = self.weights(beta)
        k = 2.0 * kernel(w0 - self.de)
        full = np.einsum("n,nm,anm,bmn->ab", p, k, self.ops[:, j], self.ops[:, r0], optimize=True)
        mean = np.einsum("n,ajnn->aj", p, self.ops)
        return full - np.outer(mean[:, j], mean[:, r0]) * 2.0 * kernel(np.array(w0))

    def spectrum(self, qs: Array, srcs: Sequence[int], beta: float | None, w: Array, kernel: "Kernel") -> Array:
        """`S_ab(q, w) = int dt W(t) exp(i w t) C_ab(q, t)`, shape `(3, 3, n_q, n_w)`."""
        out = np.empty((3, 3, len(qs), len(w)), dtype=complex)
        for iq, q in enumerate(qs):
            e, amp = self.lines(q, srcs, beta)
            half = amp @ kernel(w[None, :] - e[:, None])
            out[:, :, iq] = half + np.swapaxes(half, 0, 1).conj()
        return out

    def chi_imag(self, qs: Array, srcs: Sequence[int], beta: float, w: Array, kernel: "Kernel") -> Array:
        """`chi''_ab(q, w) = [S_ab(q, w) - S_ba(-q, -w)] / 2`."""
        minus = self.spectrum(-qs, srcs, beta, -w, kernel)
        return 0.5 * (self.spectrum(qs, srcs, beta, w, kernel) - np.swapaxes(minus, 0, 1))

    def static_chi(self, srcs: Sequence[int], beta: float) -> Array:
        """`d<O_(r0)a>/dh_b` for a uniform field on all sites, mean over the sources, symmetric part, per meV."""
        p, zero = self.weights(beta), np.zeros(self.pos.shape[1])
        m, r = self.target(zero), self.source(zero, srcs)
        near = np.abs(self.de) * beta < 1e-7
        dp = p[:, None] - p[None, :]
        kern = np.where(near, 0.5 * beta * (p[:, None] + p[None, :]), dp / np.where(near, 1.0, self.de))
        chi = np.einsum("nm,anm,bmn->ab", kern, m, r).real
        chi -= beta * np.outer(np.einsum("n,ann->a", p, m).real, np.einsum("n,ann->a", p, r).real)
        return 0.5 * (chi + chi.T)


class Kernel:
    """
    One-sided transform `K(x) = int_0^inf W(t) exp(i x t) dt` of the time window. `gauss` is the closed form of the
    real part for `W = exp(-(eta t)^2 / 2)`. It is enough when the line weights are Hermitian, that is when the
    sources are all sites. `grid` is the trapezoid sum on the time grid that the package documents.
    """

    def __init__(self, fn: Callable[[Array], Array]) -> None:
        self._fn = fn

    def __call__(self, x: Array) -> Array:
        return self._fn(x)

    @classmethod
    def gauss(cls, eta: float) -> "Kernel":
        return cls(lambda x: math.sqrt(math.pi / 2) / eta * np.exp(-0.5 * (x / eta) ** 2))

    @classmethod
    def grid(cls, times: Array, eta: float, window: str = "gaussian") -> "Kernel":
        dt = float(times[1] - times[0])
        wt = np.full(len(times), dt)
        wt[0] = wt[-1] = 0.5 * dt
        wt = wt * (np.exp(-eta * times) if window == "lorentzian" else np.exp(-0.5 * (eta * times) ** 2))

        def apply(x: Array) -> Array:
            out = np.zeros(x.shape, dtype=complex)
            for t, u in zip(times, wt):
                out += u * np.exp(1j * t * x)
            return out

        return cls(apply)


def relaxation_rate(
    noise: Callable[[Array, Array], Array], bonds: Sequence[Tuple[Array, Array]], axis: Array, gamma_mhz: float
) -> float:
    """
    `1/T1 = (gamma^2 / 2) int dt sum_perp <B(t) B(0)>` in 1/s for the hyperfine field `B = sum_d A_d m(r + d)` in T.
    `noise(d, d')` is the `3 x 3` moment noise `S_ab(w0)` in mu_B^2/meV between the sites `r + d` and `r + d'`.
    """
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    perp = np.eye(3) - np.outer(n, n)
    total = sum(
        np.trace(perp @ a @ noise(d, d2) @ a2.T).real for d, a in bonds for d2, a2 in bonds
    )
    return 0.5 * (2e6 * math.pi * gamma_mhz) ** 2 * HBAR_MEV_S * float(total)


def complete_mesh(pos: Array) -> Array:
    """
    A list of q whose mean over `exp(-i q (r_i - r_j))` is zero for all `i != j`, so the mean of `C(q, t)` is the
    on-site correlator. If every q is joined by `q + k`, the mean gets the factor `(1 + exp(-i k d)) / 2`, which
    vanishes for `k d = pi`. Each step solves this for as many distances `d` as space has dimensions.
    """
    n, dim = pos.shape
    qs = np.zeros((1, dim))
    while True:
        left = [d for i in range(n) for d in pos[i] - pos[:i] if abs(np.mean(np.exp(-1j * qs @ d))) > 1e-9]
        if not left:
            return qs
        k = np.linalg.lstsq(np.array(left[:dim]), np.full(len(left[:dim]), math.pi), rcond=None)[0]
        if not np.allclose(np.array(left[:dim]) @ k, math.pi):  # parallel distances: one at a time
            k = math.pi * left[0] / (left[0] @ left[0])
        qs = np.concatenate([qs, qs + k])


# ----------------------------------------------------------------------------------------------------------
# Random models
# ----------------------------------------------------------------------------------------------------------
#: Parameters with the unit of the exchange. `rescale` multiplies them, so one draw serves every energy scale.
ENERGIES = ("Jx", "Jy", "Jz", "J", "J_prime", "Jz_prime", "K", "Gamma", "J3", "Dm", "bonds", "B_cubic", "local_fields")
ENERGIES += ("pinning_field",)

HONEYCOMB = ("kitaev_heisenberg", "jkgamma_j3")


def rescale(p: Mapping[str, Any], factor: float) -> Dict[str, Any]:
    def times(key: str, v: Any) -> Any:
        if key == "bonds":
            return tuple((i, j, factor * np.asarray(m)) for i, j, m in v)
        return tuple(factor * np.asarray(v)) if key == "Dm" or key == "B_cubic" else factor * np.asarray(v)

    out = {k: times(k, v) if k in ENERGIES else v for k, v in p.items()}
    return {k: float(v) if isinstance(v, np.ndarray) and v.ndim == 0 else v for k, v in out.items()}


def draw_model(
    rng: np.random.Generator, family: str, exchange: str, field: str, extra: str, max_sites: int = 6
) -> Tuple[Dict[str, Any], List[str]]:
    """
    A cluster with couplings of order one. `exchange`: `xyz` (all different, general D), `xxz` (D along z), `iso` or
    `ferro` (isotropic, every bond ferromagnetic). `field`: `none`, `z` or `general`. `extra`: any of `vacancy`,
    `pinning`, `local`.
    """
    ferro = exchange == "ferro"
    c = (lambda *a: -abs(models.coupling(*a))) if ferro else models.coupling
    p: Dict[str, Any] = dict(family=family)
    tags = [family, exchange, f"field_{field}"] + extra.split()
    exchange = "iso" if ferro else exchange
    if family == "heisenberg_xyz_chain":
        n = int(rng.integers(4, max_sites + 1))
        p.update(n_sites=n, bc_x=str(rng.choice(["open", "periodic"])), bc_y="open", Dm=(0.0, 0.0, 0.0))
        jx = c(rng)
        p.update(Jx=jx, Jy=c(rng) if exchange == "xyz" else jx, Jz=jx if exchange == "iso" else c(rng))
    elif family == "custom_spin_lattice":
        n = int(rng.integers(4, max_sites + 1))
        pairs = {(i, int(rng.integers(i))) for i in range(1, n)}  # a random tree keeps the graph connected
        pairs |= {tuple(sorted(rng.choice(n, 2, replace=False).tolist(), reverse=True)) for _ in range(2)}
        bonds = []
        for i, j in sorted(pairs):
            if exchange == "xyz":
                m = rng.uniform(-1.0, 1.0, (3, 3))
            elif exchange == "xxz":
                jxy = c(rng)
                m = np.diag([jxy, jxy, c(rng)]) + ref.dm_matrix((0.0, 0.0, float(rng.uniform(-0.4, 0.4))))
            else:
                m = c(rng) * np.eye(3)
            bonds.append((i, j, m))
        p.update(n=n, bonds=tuple(bonds), site_positions=rng.uniform(0.0, 3.0, (n, 2)))
        p["sublattice_labels"] = tuple(int(v) for v in rng.integers(0, 3, n))
        if "local" in extra:
            p["local_fields"] = rng.uniform(-0.6, 0.6, (n, 3)) * (1.0 if exchange == "xyz" else (0.0, 0.0, 1.0))
    elif family in HONEYCOMB:
        n = 8
        p.update(l1=2, l2=2, bc_x=str(rng.choice(["open", "periodic"])), bc_y=str(rng.choice(["open", "periodic"])))
        p.update(K=c(rng), J=c(rng))
        if family == "jkgamma_j3":
            p.update(Gamma=c(rng, 0.1, 0.6), J3=c(rng, 0.1, 0.6))
    else:
        cells = {"triangular_2d": [(2, 2), (3, 2), (2, 3)], "kagome_2d": [(1, 1), (2, 1)]}.get(family, [(1, 1)])
        basis = {"triangular_2d": 1, "kagome_2d": 3, "shastry_sutherland_2d": 4}[family]
        cells = [c for c in cells if basis * c[0] * c[1] <= max_sites]
        p["l1"], p["l2"] = cells[int(rng.integers(len(cells)))]
        n = basis * p["l1"] * p["l2"]
        for key, cells_along in (("bc_x", p["l1"]), ("bc_y", p["l2"])):
            p[key] = str(rng.choice(["open", "periodic"])) if cells_along > 1 else "open"
        p["J"] = c(rng)
        if exchange != "iso":
            p["Jz"] = c(rng)
        if family == "shastry_sutherland_2d":
            p["J_prime"] = c(rng)
            p["Jz_prime"] = p["J_prime"] if exchange == "iso" else c(rng)
    if exchange != "iso" and "Dm" not in p and family in ("triangular_2d", "kagome_2d"):
        p["Dm"] = (0.0, 0.0, 0.0)
    if exchange != "iso" and "Dm" in p:
        d = rng.uniform(-0.5, 0.5, 3)
        p["Dm"] = (0.0, 0.0, float(d[2])) if exchange == "xxz" else tuple(float(v) for v in d)
        tags.append("dm")
    if field != "none":
        b = rng.uniform(-0.8, 0.8, 3)
        p["B_cubic"] = (0.0, 0.0, float(b[2])) if field == "z" else tuple(float(v) for v in b)
    if "vacancy" in extra:
        # A chain loses an inner site: behind a vacancy at the end the positions are only shifted, which shows nothing.
        inner = family == "heisenberg_xyz_chain"
        p["vacancy_sites"] = (int(rng.integers(1, n - 1)) if inner else int(rng.integers(n)),)
    if "pinning" in extra:
        p["pinning_field"] = models.coupling(rng)
        p["pinning_sublattice"] = int(rng.integers(0, 2))
    if p.get("bc_x") == "periodic":
        tags.append("periodic")
    return p, tags


def draw_g(rng: np.random.Generator, p: Dict[str, Any], tags: List[str], field: str) -> None:
    """A g tensor different from the default (uniaxial in a spec, a full matrix for a graph) and a Bohr magneton."""
    if p["family"] == "custom_spin_lattice":
        g = np.diag(rng.uniform(1.0, 3.0, 3)) + rng.uniform(-0.4, 0.4, (3, 3))
        if field == "z" or "xyz" not in tags:  # keep the field along z where S^z is meant to be conserved
            g[2, :2] = 0.0
        p["g_tensor"] = g
    else:
        p["g_ab"], p["g_c"] = (float(v) for v in rng.uniform(1.0, 3.0, 2))
    p["mu_b"] = float(rng.uniform(0.5, 1.5))
    tags.append("g")


def site_labels(p: Mapping[str, Any]) -> Sequence[int]:
    """Sublattice labels that `pinning_sublattice` refers to, for the original site numbers."""
    if p["family"] == "custom_spin_lattice":
        return p["sublattice_labels"]
    # `FrustratedSpin2DModel` colours the triangular lattice by (r1 - r2) mod 3 and gives the two dimers of a
    # Shastry-Sutherland cell the labels 0 and 1. No document states this; both are read from the model.
    if p["family"] == "triangular_2d":
        pos = models.planar_lattice(p)[0]
        r2 = np.rint(pos[:, 1] / (math.sqrt(3) / 2)).astype(int)
        r1 = np.rint(pos[:, 0] - 0.5 * r2).astype(int)
        return [int(v) for v in (r1 - r2) % 3]
    return [0, 0, 1, 1] * (p["l1"] * p["l2"])


def g_matrix(p: Mapping[str, Any]) -> Array:
    """g in the Zeeman term `-mu_b B . (g S)`."""
    return np.asarray(p["g_tensor"]) if "g_tensor" in p else models.spin_axis_g(p)


def cluster(p: Mapping[str, Any]) -> ref.SpinCluster:
    q = dict(p)
    if p["family"] == "custom_spin_lattice":
        b = np.asarray(p.get("B_cubic", (0.0, 0.0, 0.0)))
        fields = np.tile(p.get("mu_b", 1.0) * (g_matrix(p).T @ b), (p["n"], 1))
        fields = fields + np.asarray(p.get("local_fields", np.zeros((p["n"], 3))))
        out = ref.SpinCluster(p["n"], p["bonds"], fields, vacancies=p.get("vacancy_sites", ()))
    else:
        out = models.exact_cluster(q)
    if p.get("pinning_field", 0.0):
        labels = site_labels(p)
        for k, site in enumerate(out.active):
            if labels[site] == p["pinning_sublattice"]:
                out.fields[k, 2] += p["pinning_field"]
    return out


def positions(p: Mapping[str, Any]) -> Array:
    """Site coordinates that enter `exp(-i q r)`, for all sites including vacancies."""
    if p["family"] == "heisenberg_xyz_chain":
        return np.arange(p["n_sites"], dtype=float)[:, None]
    if p["family"] == "custom_spin_lattice":
        return np.asarray(p["site_positions"])
    if p["family"] in HONEYCOMB:
        return ref.honeycomb(p["l1"], p["l2"], False, False)[0]
    return models.planar_lattice(p)[0]


def spec_of(p: Mapping[str, Any]) -> Any:
    if p["family"] != "custom_spin_lattice":
        # `from_dict` keeps J = 0; the constructor does not (RE-17, compared on its own in `check_sz_sectors`).
        return eq.SpinModelSpec.from_dict(p) if p.get("J") == 0.0 else eq.SpinModelSpec(**p)
    keys = ("site_positions", "sublattice_labels", "mu_b", "local_fields", "vacancy_sites", "g_tensor")
    keys += ("pinning_field", "pinning_sublattice")
    graph = eq.CrystalSpinGraph(
        p["n"], p["bonds"], B_field=p.get("B_cubic", (0.0, 0.0, 0.0)), **{k: p[k] for k in keys if k in p}
    )
    return graph.to_spec()


def exact_of(p: Mapping[str, Any], unit: float, g: Array) -> Exact:
    c = cluster(p)
    return Exact(c, unit, positions(p)[c.active], g)


# ----------------------------------------------------------------------------------------------------------
# Finite temperature
# ----------------------------------------------------------------------------------------------------------
#: (family, exchange, field, extra) in turn. Zero field, a field along z and a general field reach the SU(2), U(1)
#: and unsymmetric branches of the symmetry solver.
THERMAL_MIX = (
    ("heisenberg_xyz_chain", "xyz", "general", ""),
    ("custom_spin_lattice", "xyz", "general", "local pinning"),
    ("triangular_2d", "xxz", "z", ""),
    ("heisenberg_xyz_chain", "iso", "none", ""),
    ("kagome_2d", "xyz", "general", ""),
    ("heisenberg_xyz_chain", "xxz", "z", "vacancy"),
    ("triangular_2d", "iso", "general", "vacancy"),
    ("custom_spin_lattice", "xxz", "z", "vacancy"),
    ("shastry_sutherland_2d", "xxz", "none", "pinning"),
    ("heisenberg_xyz_chain", "iso", "general", ""),
    ("triangular_2d", "iso", "general", "pinning"),
    ("custom_spin_lattice", "iso", "none", "vacancy"),
    ("kagome_2d", "iso", "none", ""),
    ("custom_spin_lattice", "iso", "general", ""),
)


def draw_thermal(rng: np.random.Generator, index: int, max_sites: int = 6) -> Tuple[Dict[str, Any], List[str]]:
    family, exchange, field, extra = THERMAL_MIX[index % len(THERMAL_MIX)]
    p, tags = draw_model(rng, family, exchange, field, extra, max_sites)
    if family == "heisenberg_xyz_chain" and extra == "vacancy" and index % 28 < 14:
        # A ring, because an open chain falls into two pieces and nothing depends on the distance between them.
        p["bc_x"] = "periodic"
        tags.append("periodic")
    if rng.random() < 0.6:
        draw_g(rng, p, tags, field)
    unit = str(rng.choice(list(UNIT_MEV)))
    # 0.1 to 20 meV on a logarithmic scale: every 14 cases visit each of its 14 parts once, in a mixed order.
    scale = 0.1 * 200.0 ** ((3 * index % 14 + float(rng.random())) / 14.0)
    d: Dict[str, Any] = dict(model=rescale(p, scale / UNIT_MEV[unit]), unit=unit, scale=scale)
    if rng.random() < 0.4:  # a g factor for the observable alone; the Zeeman term keeps that of the model
        d["g_kwarg"] = np.diag(rng.uniform(1.0, 3.0, 3)) + rng.uniform(-0.4, 0.4, (3, 3))
        tags.append("g_kwarg")
    d["observable"] = str(rng.choice(["magnetic_moment", "spin"]))
    # The 3 x 3 tensors are only returned when all three components are asked for.
    d["components"] = tuple(str(c) for c in rng.permutation(["x", "y", "z"])[: 2 if index % 3 == 2 else 3])
    d["unit_in_metadata"] = bool(rng.random() < 0.5)
    dim = 1 if family == "heisenberg_xyz_chain" else 2
    d["q"] = rng.uniform(-3.0, 3.0, (2, dim))
    # In units of `scale`. Both signs, but not a symmetric grid; every fourth grid ends far below the bandwidth.
    w_max = 0.8 if index % 4 == 0 else 4.0
    d["omega"] = np.sort(w_max * np.concatenate([rng.uniform(-1.0, 0.0, 4), rng.uniform(0.0, 1.0, 4)]))
    return d, tags + [unit, d["observable"]]


def observable_g(d: Mapping[str, Any]) -> Array:
    """
    g in the magnetic moment: the `g_tensor` argument, else the g tensor of the model, else g = 2. The last step is
    stated in no document (the Zeeman term of the same model uses g = 1); it is read from the code.
    """
    if d.get("g_kwarg") is not None:
        return d["g_kwarg"]
    return g_matrix(d["model"]) if {"g_tensor", "g_ab"} & set(d["model"]) else 2.0 * np.eye(3)


def dynamics_spec(d: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """The spec and the keyword arguments that every dynamics route understands."""
    spec, kw = spec_of(d["model"]), {}
    if d["unit_in_metadata"]:
        spec.metadata["energy_unit"] = d["unit"]
    else:
        kw["energy_unit"] = d["unit"]
    if d.get("g_kwarg") is not None:
        kw["g_tensor"] = d["g_kwarg"]
    return spec, kw


#: Agreement of a converged spectrum: the window is cut at `exp(-18)` of its height and the time grid folds the
#: spectrum beyond every line, so only rounding remains.
SPECTRUM_RTOL = 1e-6
BACKEND = {True: "cpp", False: "py"}


def slow_backends(case: h.Case) -> Sequence[bool]:
    """
    Backends for tensor networks, where pure Python takes seconds per model: next to the C++ extension it runs on every
    third model. Without the extension (the pure-Python CI job) it runs on all.
    """
    return h.BACKENDS if not h.HAS_CPP or case.index % 3 == 0 else (True,)


def size(a: Array) -> float:
    return float(np.max(np.abs(a)))


def check_uniform_sources(led: h.Ledger, case: h.Case) -> None:
    """`S_ab(q, w)`, `chi''_ab(q, w)` and the static susceptibility with all sites as sources."""
    d, s = case.params, case.params["scale"]
    g = observable_g(d) if d["observable"] == "magnetic_moment" else np.eye(3)
    x = exact_of(d["model"], UNIT_MEV[d["unit"]], g)
    qs = np.concatenate([d["q"], -d["q"], np.zeros((1, d["q"].shape[1]))])
    temps = np.array([0.3, 1.5, 20.0]) * s / ref.KB_MEV_PER_K
    betas = 1.0 / (ref.KB_MEV_PER_K * temps)
    eta, w = 0.25 * s, d["omega"] * s
    grid = dict(omegas_meV=w, t_max_meV_inv=24.0 / s, dt_meV_inv=0.3 / s, eta_broadening_meV=eta, q_vectors=qs)
    kern, srcs = Kernel.gauss(eta), range(x.n)
    want_s = np.array([x.spectrum(qs, srcs, b, w, kern) for b in betas])
    want_chi = np.array([x.chi_imag(qs, srcs, b, w, kern) for b in betas])
    axes = ["xyz".index(c) for c in d["components"]]
    static = x.static_chi(srcs, betas[-1])
    # The sum rule integrates the broadened spectrum with the kernel (1 - exp(-beta w)) / w, which changes by
    # beta eta over one line width: that is the size of its documented window bias, so only the highest T is compared.
    static_tol = betas[-1] * eta * size(static)
    reach = float(x.e[-1] - x.e[0])
    # The sum rules integrate over a range of their own. `folds`: it reaches the copy of the spectrum that the time
    # step puts at 2 pi / dt. `cut`: it ends below the highest excitation.
    copy = 2.0 * math.pi / grid["dt_meV_inv"] - reach - 3.0 * eta
    tensor_range = max(4.0 + 5.0 * eta, size(w))
    flags = dict(
        folds=max(4.0, reach + 5.0 * eta, size(w)) > copy, folds_ab=tensor_range > copy, cut=tensor_range < reach
    )
    case = case.tagged(*(k for k, v in flags.items() if v))
    spec, kw = dynamics_spec(d)
    kw.update(grid, components=d["components"], observable=d["observable"])

    tol_s = tol_chi = SPECTRUM_RTOL * size(want_s)  # chi'' is a difference of two spectra
    c_active = set(cluster(d["model"]).active)
    routes: Dict[str, Callable[[], Any]] = {
        "lehmann": lambda: run_finite_t_spin_dynamics(spec, temps, method="exact_lehmann", source_sites="all", **kw)
    }
    for cpp in h.BACKENDS:
        def symmetry(cpp: bool = cpp, sp_arg: Any = spec) -> Any:
            solver_kw = {k: v for k, v in kw.items() if k in ("energy_unit", "g_tensor")}
            run_kw = {k: v for k, v in kw.items() if k not in solver_kw}
            return SymmetryReducedSolver(sp_arg, use_cpp=cpp, **solver_kw).solve_dynamical_correlations(
                temps, use_cpp=cpp, **run_kw
            )

        routes[f"symmetry/{BACKEND[cpp]}"] = symmetry
    if d["model"]["family"] == "custom_spin_lattice" and "vacancy" not in case.features:
        import copy as _copy

        spec_reord = _copy.copy(spec)
        spec_reord.optimize_1d_ordering = True
        routes["symmetry/reordered"] = lambda sp_r=spec_reord: symmetry(h.HAS_CPP, sp_r)
    for route, call in routes.items():
        res = led.run(case, route, call)
        if res is None:
            continue
        led.compare(case, route, "source_sites in active", float(set(res.source_sites) <= c_active), 1.0, 0.0)
        diag = np.stack([want_s[:, a, a].real for a in axes], axis=1)
        led.compare(case, route, "S_aa(q,w)", res.sqw_components, diag, tol_s)
        led.compare(case, route, "S_total(q,w)", res.sqw_total, diag.sum(axis=1), 3 * tol_s)
        diag_chi = np.stack([want_chi[:, a, a].real for a in axes], axis=1)
        led.compare(case, route, "chi''_aa(q,w)", res.chi_imag_components, diag_chi, tol_chi)
        # `wightman_qw` is `sqrt(S(q, w) S(-q, -w))`. No document says so; it is read from the code.
        both = diag * (diag - 2 * diag_chi)
        led.compare(case, route, "G_aa(q,w)^2", res.wightman_qw**2, both, 4 * tol_s * size(diag))
        got = res.chi_kubo_sum_rule_emu_per_mol[-1] / ref.CHI_EMU
        led.compare(case, route, "chi_aa", got, np.diag(static)[axes], static_tol)
        if len(axes) == 3:
            led.compare(case, route, "S_ab(q,w)", res.sqw_tensor, want_s, tol_s)
            led.compare(case, route, "chi''_ab(q,w)", res.chi_imag_tensor, want_chi, tol_chi)
            got = res.chi_kubo_sum_rule_tensor_emu_per_mol[-1] / ref.CHI_EMU
            led.compare(case, route, "chi_ab", got, static, static_tol)

    if case.index % 4 == 0:
        # `chi''(q, w)` needs `S(-q, -w)` whether or not the user lists -q.
        res = led.run(case, "lehmann", lambda: run_finite_t_spin_dynamics(
            spec, temps, method="exact_lehmann", source_sites="all", **dict(kw, q_vectors=d["q"])))
        if res is not None:
            diag_chi = np.stack([want_chi[:, a, a, : len(d["q"])].real for a in axes], axis=1)
            led.compare(case, "lehmann", "chi''_aa(q,w) without -q", res.chi_imag_components, diag_chi, tol_chi)
    elif case.index % 4 == 1:
        # A frequency grid on the energy-gain side only.
        gain = case.tagged("energy_gain_only")
        res = led.run(gain, "lehmann", lambda: run_finite_t_spin_dynamics(
            spec, temps, method="exact_lehmann", source_sites="all", **dict(kw, omegas_meV=np.sort(-np.abs(w)))))
        if res is not None:
            want = np.array([x.spectrum(qs, srcs, b, np.sort(-np.abs(w)), kern) for b in betas])
            diag = np.stack([want[:, a, a].real for a in axes], axis=1)
            led.compare(gain, "lehmann", "S_aa(q,w) at w < 0", res.sqw_components, diag, tol_s)


def draw_site_sources(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    vacancy = "vacancy" in THERMAL_MIX[index % len(THERMAL_MIX)][3]
    d, tags = draw_thermal(rng, index, max_sites=5 if vacancy else 4)
    n = cluster(d["model"]).n
    d["sources"] = tuple(int(v) for v in rng.permutation(n)[: 1 + index % 2])
    d["isotope"] = str(rng.choice(sorted(GAMMA_MHZ_T)))
    d["hyperfine"] = rng.uniform(-1.0, 1.0, (3, 3))  # T per Bohr magneton
    d["field_axis"] = rng.normal(size=3)
    d["larmor"] = float(rng.uniform(0.2, 1.0))  # in units of `scale`; far above real NMR so that its sign matters
    d["components"] = tuple(str(c) for c in rng.permutation(["x", "y", "z"]))
    # A second nucleus, for `compute_nmr_t1` of the finished result.
    d["probe"] = (str(rng.choice(sorted(GAMMA_MHZ_T))), rng.uniform(-1.0, 1.0, (3, 3)), rng.normal(size=3), 0.4)
    return d, tags


#: Barthel route: second-order Trotter error of TEBD, `t dt^2 J^3 / 12` with `J t < 2.3`, `J dt = 0.1`, `J < 1.5` and a
#: few bonds, stays below 1e-2. TDVP2 has no Trotter error; its cooling step leaves about `(J dbeta)^2 < 1e-3`.
TEBD_RTOL, TDVP_RTOL = 1e-2, 1e-3

#: TPQ: samples per run and number of independent runs, for C++ and for Python (about 200 times slower per sample).
#: Together with the limits below a 10 % error is found (`test_tpq_limit_rejects_a_ten_percent_error`).
TPQ_SAMPLES, TPQ_RUNS = {True: 256, False: 6}, {True: 24, False: 10}
#: Limit on |mean - exact| in standard errors of the mean of the runs. Student's t with 23 degrees of freedom exceeds
#: 7 with probability 4e-7, and with 9 degrees of freedom 13 with probability 4e-7. The suite makes about 50 such
#: comparisons with the C++ extension and 6 without, so a false alarm has a probability below 1e-4.
TPQ_Z = {True: 7.0, False: 13.0}


def tpq_bias(levels: Array, beta: float, n_samples: int) -> float:
    """
    Relative bias of a connected correlator from `n_samples` random states. Numerator, norm and `<A><B>` come from the
    same states, whose relative fluctuations are `1 / D` in the square with `D = Z(beta)^2 / Z(2 beta)`, the number of
    states that take part. The bias is of order `1 / (n_samples D)`; the factor 2 allows for both sources.
    """
    p = ref.boltzmann(levels, beta)
    return 2.0 * float(np.sum(p**2)) / n_samples


def excess_z(batches: Array, want: Array, systematic: float) -> float:
    """
    Deviation of the mean of independent runs in standard errors, after the known relative uncertainty `systematic` (the
    bias of the estimator, the tabulated gamma of the nucleus) is taken off. NaN stays NaN and fails.
    """
    q = verification.batch_zscore(batches, want)
    return float(np.maximum(q["rel_l2_err"] - systematic, 0.0) / q["rel_l2_sem"])


def check_site_sources(led: h.Ledger, case: h.Case) -> None:
    """Space-time correlators from chosen source sites and the on-site `1/T1` of these sites."""
    d, s = case.params, case.params["scale"]
    unit = UNIT_MEV[d["unit"]]
    x = exact_of(d["model"], unit, observable_g(d) if d["observable"] == "magnetic_moment" else np.eye(3))
    moment = exact_of(d["model"], unit, observable_g(d))  # the hyperfine field couples to the moment in any case
    srcs = d["sources"]
    c_mod = cluster(d["model"])
    orig_srcs = tuple(int(c_mod.active[v]) for v in srcs)
    chain = d["model"]["family"] == "heisenberg_xyz_chain"
    # Coldest first, against the order of cooling, so a result that ends up at the wrong temperature is seen.
    all_temps = np.array([0.5, 2.0]) * s / ref.KB_MEV_PER_K
    spec, kw = dynamics_spec(d)
    axes = ["xyz".index(a) for a in d["components"]]
    kw.update(
        source_sites=orig_srcs, observable=d["observable"], nmr_isotope=d["isotope"], hyperfine_T_per_muB=d["hyperfine"],
        field_direction=d["field_axis"], larmor_freq_MHz=d["larmor"] * s / (1e-3 * UNIT_MEV["GHz"]),
        components=d["components"],
        omegas_meV=np.array([0.0, s]),  # the spectra are compared in `check_uniform_sources`; a short list saves time
    )
    default_mesh = dict(kw)
    if _incomplete_q_mesh(case):  # the package averages the rate over q, so the caller has to pass a complete mesh
        kw["q_vectors"] = complete_mesh(x.pos)

    def window(j_t: float) -> Dict[str, float]:
        """A window that has decayed to `exp(-18)` at `t_max = j_t / scale`."""
        return dict(t_max_meV_inv=j_t / s, eta_broadening_meV=6.0 * s / j_t)

    nucleus = (d["isotope"], d["hyperfine"], d["field_axis"], d["larmor"])

    def rates(
        temps: Array, times: Array, eta: float, part: Callable[[Array], Array] = np.asarray, probe: Any = nucleus
    ) -> Array:
        isotope, hyperfine, axis, larmor = probe
        kern, w0 = Kernel.grid(times, eta), larmor * s  # the TPQ time steps are too coarse for the closed form
        out = []
        for beta in 1.0 / (ref.KB_MEV_PER_K * temps):
            local = np.mean([moment.noise(r, r, beta, w0, kern) for r in srcs], axis=0)
            local = part(0.5 * (local + local.conj().T))  # adds the integral over negative times
            out.append(relaxation_rate(lambda a, b: local, [(np.zeros(1), hyperfine)], axis, GAMMA_MHZ_T[isotope]))
        return np.array(out)

    def without_cross_terms(temps: Array, times: Array, eta: float) -> Dict[str, Array]:
        """`1/T1` without `S_ab`, `a != b`. The split depends on the axes, so it is defined for the moment only."""
        if d["observable"] == "spin":
            return {}
        return {"1/T1 (diagonal)": rates(temps, times, eta, lambda m: np.diag(np.diag(m)))}

    def exact(temps: Array, res: Any) -> Dict[str, Array]:
        betas, times = 1.0 / (ref.KB_MEV_PER_K * temps), res.times_meV_inv
        rt = np.array([x.spacetime(srcs, b, times) for b in betas])
        qt = np.array([x.correlator(np.asarray(res.q_vectors), srcs, b, times) for b in betas])
        rate = rates(temps, times, res.eta_broadening_meV)
        return {
            "C_ab(r,t)": rt,
            "C_ab(q,t)": qt,
            "C_aa(r,t)": np.stack([rt[:, a, a] for a in axes], axis=1),
            "C_aa(q,t)": np.stack([qt[:, a, a] for a in axes], axis=1),
            "C_aa(t)": np.stack([np.mean([rt[:, a, a, k, :, r] for k, r in enumerate(srcs)], 0) for a in axes], axis=1),
            "1/T1": rate,
            "1/(T1 T)": rate / temps,
            **without_cross_terms(temps, times, res.eta_broadening_meV),
        }

    def values(res: Any) -> Dict[str, Array]:
        return {
            "C_ab(r,t)": res.wightman_tensor_spacetime,
            "C_ab(q,t)": res.wightman_tensor_qt,
            "C_aa(r,t)": res.wightman_spacetime,
            "C_aa(q,t)": res.wightman_qt,
            "C_aa(t)": res.wightman_local_t,
            "1/T1": res.nmr_inv_t1_s_inv,
            "1/(T1 T)": res.nmr_inv_t1_T_s_inv_K_inv,
            "1/T1 (diagonal)": res.nmr_inv_t1_diagonal_only_s_inv,
        }

    def judge(route: str, temps: Array, res: Any, rtol: float) -> None:
        got = values(res)
        for name, want in exact(temps, res).items():
            # A Fourier sum adds the errors of up to n sites; the tabulated gamma enters the rate squared.
            extra = x.n * rtol if "(q,t)" in name else rtol + (2.0 * GAMMA_RTOL if "T1" in name else 0.0)
            led.compare(case, route, name, got[name], want, extra * size(want))
        isotope, hyperfine, axis, larmor = d["probe"]
        again = led.run(case, route, lambda: res.compute_nmr_t1(
            isotope, hyperfine_T_per_muB=hyperfine, field_direction=axis,
            larmor_freq_MHz=larmor * s / (1e-3 * UNIT_MEV["GHz"])))
        if again is not None:
            want = rates(temps, res.times_meV_inv, res.eta_broadening_meV, probe=d["probe"])
            led.compare(case, route, "1/T1 of a second nucleus", again["inv_t1_s_inv"], want,
                        (rtol + 2.0 * GAMMA_RTOL) * size(want))

    res = led.run(case, "lehmann", lambda: run_finite_t_spin_dynamics(
        spec, all_temps, method="exact_lehmann", dt_meV_inv=0.15 / s, **window(3.0), **kw))
    if res is not None:
        judge("lehmann", all_temps, res, SPECTRUM_RTOL)
    if _incomplete_q_mesh(case):
        res = led.run(case, "lehmann", lambda: run_finite_t_spin_dynamics(
            spec, all_temps, method="exact_lehmann", dt_meV_inv=0.15 / s, **window(3.0), **default_mesh))
        if res is not None:
            want = rates(all_temps, res.times_meV_inv, res.eta_broadening_meV)
            led.compare(case, "lehmann", "1/T1 on the default q mesh", res.nmr_inv_t1_s_inv, want,
                        2.0 * GAMMA_RTOL * size(want))
    # A named source: the result must belong to the sites that it reports.
    res = led.run(case, "lehmann", lambda: run_finite_t_spin_dynamics(
        spec, all_temps, method="exact_lehmann", dt_meV_inv=0.3 / s, **window(3.0),
        **dict(default_mesh, source_sites="center")))
    if res is not None:
        betas = 1.0 / (ref.KB_MEV_PER_K * all_temps)
        q_mesh, times = np.asarray(res.q_vectors), res.times_meV_inv
        named = [list(c_mod.active).index(v) for v in res.source_sites]  # reported in the numbering of the specification
        want = np.array([x.correlator(q_mesh, named, b, times) for b in betas])
        led.compare(case, "lehmann", "C_ab(q,t) of the centre", res.wightman_tensor_qt, want,
                    x.n * SPECTRUM_RTOL * size(want))

    # Both temperatures in one call for every fourth model, one of them for the others to save time.
    some_temps = all_temps if case.index % 4 == 3 else all_temps[1:] if case.index % 2 else all_temps[:1]
    for cpp in slow_backends(case):
        if not cpp and h.HAS_CPP and chain and "periodic" in case.features:
            continue  # the bond around the ring makes this the slowest model (8 s); the pure-Python run covers it
        route = f"barthel/{BACKEND[cpp]}"
        res = led.run(case, route, lambda: run_finite_t_spin_dynamics(
            spec, some_temps, method="barthel_tfd", dt_meV_inv=(0.1 if chain else 0.3) / s, use_cpp=cpp,
            chi_cool=16, chi_dyn=16, **window(1.5), **kw))
        if res is not None:
            judge(route, some_temps, res, TEBD_RTOL if res.evolver_used == "tebd" else TDVP_RTOL)

    for cpp in h.BACKENDS if not h.HAS_CPP else (True,):
        if not cpp and (x.n > 3 or case.index % 2):
            continue  # up to 10 s per model; three spins still see every term
        route = f"tpq/{BACKEND[cpp]}"
        temps = some_temps if cpp else all_temps[1:]

        def tpq(at: Array, n_samples: int, seed: int) -> Any:
            return run_tpq_dynamical_correlations(
                spec, at, dt_meV_inv=0.75 / s, use_cpp=cpp, n_samples=n_samples, seed=seed, **window(1.5), **kw)

        if not cpp:
            # Two temperatures are too slow for the statistics below. One random state tells whether they are mixed up:
            # it reaches the higher one first, so the result there does not depend on the other.
            pair = led.run(
                case, route, lambda: [tpq(at, 1, 0).wightman_tensor_qt[-1] for at in (all_temps, all_temps[1:])]
            )
            if pair is not None:
                led.compare(case, route, "order of the temperatures", pair[0], pair[1], 1e-8 * size(pair[1]))
        runs = led.run(case, route, lambda: [
            tpq(temps, TPQ_SAMPLES[cpp], 1000 * case.index + k) for k in range(TPQ_RUNS[cpp])
        ])
        if runs is None:
            continue
        want = exact(temps, runs[0])
        for name in want:
            if not cpp and "T1" not in name:
                continue  # the error bar of the few Python samples is 20 % for C(t), but below 1 % for the rate
            if name in ("C_aa(r,t)", "C_aa(q,t)", "1/(T1 T)"):
                continue  # the same numbers as in the tensors
            for it, temp in enumerate(temps):
                bias = tpq_bias(x.e, 1.0 / (ref.KB_MEV_PER_K * temp), TPQ_SAMPLES[cpp])
                batches = np.array([values(r)[name][it] for r in runs])
                z = excess_z(batches, want[name][it], bias + (2.0 * GAMMA_RTOL if "T1" in name else 0.0))
                led.compare(case, route, name, z, 0.0, TPQ_Z[cpp])


def draw_ring_nmr(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    exchange, field = (("xyz", "general"), ("xxz", "z"), ("iso", "none"))[index % 3]
    p, tags = draw_model(rng, "heisenberg_xyz_chain", exchange, field, "", 6)
    p["bc_x"] = "periodic"
    draw_g(rng, p, tags, field)
    scale = float(10.0 ** rng.uniform(-1.0, 1.0))
    d: Dict[str, Any] = dict(model=rescale(p, scale), scale=scale, isotope=str(rng.choice(sorted(GAMMA_MHZ_T))))
    # A nucleus that sees its own spin and two neighbours through different tensors.
    steps = [0, *(int(v) for v in rng.choice([-2, -1, 1, 2], 2, replace=False))]
    d["hyperfine"] = [((float(k),), rng.uniform(-1.0, 1.0, (3, 3))) for k in steps]
    d["field_axis"], d["larmor"] = rng.normal(size=3), float(rng.uniform(0.2, 1.0))
    # With `spin` the solver has to apply the g tensor to the hyperfine coupling itself.
    d["observable"] = ("magnetic_moment", "spin")[index % 2]
    # Another axis, isotope and frequency for `compute_nmr_t1` of the finished result.
    d["probe"] = (str(rng.choice(sorted(GAMMA_MHZ_T))), rng.normal(size=3), float(rng.uniform(0.2, 1.0)))
    return d, tags + [d["observable"]]


def check_ring_nmr(led: h.Ledger, case: h.Case) -> None:
    """`1/T1` of a nucleus with transferred hyperfine fields on a clean ring, where the default q mesh is complete."""
    d, s = case.params, case.params["scale"]
    x = exact_of(d["model"], 1.0, g_matrix(d["model"]))
    observed = exact_of(d["model"], 1.0, np.eye(3)) if d["observable"] == "spin" else x
    temps, eta = np.array([0.5, 2.0]) * s / ref.KB_MEV_PER_K, 0.5 * s
    in_mhz = s / (1e-3 * UNIT_MEV["GHz"])
    kw = dict(
        t_max_meV_inv=12.0 / s, dt_meV_inv=0.2 / s, eta_broadening_meV=eta, nmr_isotope=d["isotope"],
        hyperfine_bonds=d["hyperfine"], field_direction=d["field_axis"], observable=d["observable"],
        larmor_freq_MHz=d["larmor"] * in_mhz,
    )

    def rate(beta: float, isotope: str, axis: Array, larmor: float) -> float:
        def noise(a: Array, b: Array) -> Array:
            i, j = (int(v[0]) % x.n for v in (a, b))
            forward, back = (x.noise(m, k, beta, larmor * s, Kernel.gauss(eta)) for m, k in ((i, j), (j, i)))
            return 0.5 * (forward + back.conj().T)

        return relaxation_rate(noise, d["hyperfine"], axis, GAMMA_MHZ_T[isotope])

    nuclei = ((d["isotope"], d["field_axis"], d["larmor"]), d["probe"])
    rates, probe_rates = ([rate(b, *nucleus) for b in 1.0 / (ref.KB_MEV_PER_K * temps)] for nucleus in nuclei)
    spec = spec_of(d["model"])
    routes: Dict[str, Callable[[], Any]] = {
        "lehmann": lambda: run_finite_t_spin_dynamics(spec, temps, method="exact_lehmann", source_sites="all", **kw)
    }
    for cpp in h.BACKENDS:
        routes[f"symmetry/{BACKEND[cpp]}"] = lambda cpp=cpp: SymmetryReducedSolver(
            spec, use_cpp=cpp).solve_dynamical_correlations(temps, use_cpp=cpp, **kw)
    for route, call in routes.items():
        res = led.run(case, route, call)
        if res is not None:
            led.compare(case, route, "1/T1 of the ring", res.nmr_inv_t1_s_inv, rates, 2.0 * GAMMA_RTOL * size(rates))
            again = led.run(case, route, lambda: res.compute_nmr_t1(
                d["probe"][0], hyperfine_bonds=d["hyperfine"], field_direction=d["probe"][1],
                larmor_freq_MHz=d["probe"][2] * in_mhz))
            if again is not None:
                led.compare(case, route, "1/T1 of a second nucleus", again["inv_t1_s_inv"], probe_rates,
                            2.0 * GAMMA_RTOL * size(probe_rates))
            # On the complete mesh the local correlator is the mean over all sites.
            betas, every = 1.0 / (ref.KB_MEV_PER_K * temps), range(x.n)
            qt = np.array([observed.correlator(np.asarray(res.q_vectors), every, b, res.times_meV_inv) for b in betas])
            local = np.array([observed.spacetime(every, b, res.times_meV_inv) for b in betas])
            local = np.mean([local[:, :, :, r, :, r] for r in every], axis=0)
            pairs = np.array([observed.spacetime(res.source_sites, b, res.times_meV_inv) for b in betas])
            for name, got, want in (
                ("C_aa(q,t)", res.wightman_qt, qt),
                ("C_aa(t)", res.wightman_local_t, local),
                ("C_aa(r,t)", res.wightman_spacetime, pairs),
            ):
                want = np.stack([want[:, a, a] for a in range(3)], axis=1)
                led.compare(case, route, name, got, want, x.n * SPECTRUM_RTOL * size(want))


# ----------------------------------------------------------------------------------------------------------
# Zero temperature
# ----------------------------------------------------------------------------------------------------------
def draw_zero_t(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    gap, tries = 0.0, 0
    while gap < 0.05:  # a degenerate ground state has no unique S(q, w) (audit MD-12), so another model is drawn
        d, tags = draw_thermal(rng, index, max_sites=5)
        if tries >= 10:  # an odd number of spins in zero field has a Kramers doublet whatever the couplings are
            field = rng.uniform(-1.0, 1.0, 3) * d["scale"] / UNIT_MEV[d["unit"]]
            d["model"]["B_cubic"] = tuple(float(v) for v in field)
            tags.append("field_general")
        e = cluster(d["model"]).eigh()[0] * UNIT_MEV[d["unit"]] / d["scale"]
        gap, tries = e[1] - e[0], tries + 1
    n = cluster(d["model"]).n
    d["sources"] = tuple(int(v) for v in rng.permutation(n)[: 1 + index % 2])
    d["window"] = str(rng.choice(["gaussian", "lorentzian"]))
    d["gs_mode"] = str(rng.choice(["mps", "camps", "camps_flux", "flux_mps"]))
    return d, tags + [d["window"], d["gs_mode"]]


def jackson_spectrum(moments: Array, w: Array, a: float, b: float) -> Array:
    """
    `S(w) = sum_n g_n (2 - delta_n0) mu_n T_n(x) / (pi a sqrt(1 - x^2))`, `x = (w - b) / a`, with the Jackson factors
    `g_n`. ref: Weisse et al., Rev. Mod. Phys. 78, 275 (2006), Eqs. (16) and (71)
    """
    n_max = moments.shape[-1]
    n = np.arange(n_max)
    f = math.pi / (n_max + 1)
    jackson = ((n_max - n + 1) * np.cos(f * n) + np.sin(f * n) / math.tan(f)) / (n_max + 1)
    inside = np.abs((w - b) / a) < 1.0  # the Chebyshev window; it holds the whole spectrum
    y = np.arccos(np.where(inside, (w - b) / a, 0.0))
    cheb = np.cos(n[:, None] * y[None, :]) * np.where(n == 0, 1.0, 2.0)[:, None]
    return np.where(inside, (moments * jackson) @ cheb / (math.pi * a * np.sin(y)), 0.0)


N_CHEB = 16


def check_zero_t(led: h.Ledger, case: h.Case) -> None:
    d, s = case.params, case.params["scale"]
    g = observable_g(d) if d["observable"] == "magnetic_moment" else np.eye(3)
    x = exact_of(d["model"], UNIT_MEV[d["unit"]], g)
    qs = np.concatenate([d["q"], np.zeros((1, d["q"].shape[1]))])
    spec, kw = dynamics_spec(d)
    w = np.linspace(0.05, 5.0, 12) * s
    kw.update(q_vectors=qs, omegas_meV=w, observable=d["observable"])
    # `x` numbers the spins that are left, as the package does since v0.15.0 (vacant sites leave the register).
    c = cluster(d["model"])
    y = c.eigh()[1]
    every = range(x.n)
    lines = [x.lines(q, every, None) for q in qs]
    static = np.array([amp.sum(axis=2) for _, amp in lines])
    # A product state: every spin has its full length 1/2.
    lengths = np.linalg.norm([[y[:, 0].conj() @ c.spin(k, a) @ y[:, 0] for a in range(3)] for k in every], axis=1)
    if bool(np.all(lengths > 0.5 - 1e-6)):
        case = case.tagged("polarized")
    # S^2 = 3/4 per site sets the scale of S(q); a spectrum with a line width has S(q) / width as its scale.
    scale_s = 0.25 * size(g) ** 2

    def common(route: str, res: Any, rtol: float) -> None:
        led.compare(case, route, "E0", res.ground_energy_meV, x.e[0], 1e-7 * size(x.e))
        led.compare(case, route, "S_ab(q)", res.static_sq_tensor, static, rtol * scale_s)
        led.compare(case, route, "S(q)", res.static_sq_total, np.einsum("qaa->q", static).real, 3 * rtol * scale_s)

    def spectrum(route: str, res: Any, want: Array, tol: float, note: str = "") -> None:
        led.compare(case, route, "S_ab(q,w)" + note, res.sqw_tensor, want, tol)
        diag = np.einsum("qaaw->qaw", want).real
        led.compare(case, route, "S_aa(q,w)" + note, res.sqw_components, diag, tol)
        led.compare(case, route, "S(q,w)" + note, res.sqw_total, diag.sum(axis=1), 3 * tol)

    eta = 0.3 * s
    res = led.run(case, "lanczos", lambda: run_zero_t_mps_dynamical_structure_factor(
        spec, method="exact_lanczos_ed", eta_broadening_meV=eta, **kw))
    if res is not None:
        common("lanczos", res, SPECTRUM_RTOL)
        want = np.array([amp @ (eta / math.pi / ((w[None, :] - e[:, None]) ** 2 + eta**2)) for e, amp in lines])
        spectrum("lanczos", res, want, SPECTRUM_RTOL * scale_s / eta)

    for cpp in slow_backends(case):
        mps = dict(kw, gs_mode=d["gs_mode"], chi_gs=16, chi_dyn=16, use_cpp=cpp)
        route = f"chebyshev/{BACKEND[cpp]}"
        res = led.run(case, route, lambda: run_zero_t_mps_dynamical_structure_factor(
            spec, method="chebyshev_mps", n_cheb=N_CHEB, **mps))
        if res is not None:
            common(route, res, ZERO_T_RTOL)
            a, b = res.audit["chebyshev_a_scale_meV"], res.audit["chebyshev_b_shift_meV"]
            n = np.arange(N_CHEB)
            moments = np.array([
                amp @ np.cos(n[None, :] * np.arccos(np.clip((e[:, None] - b) / a, -1, 1))) for e, amp in lines
            ])
            led.compare(case, route, "moments", res.chebyshev_moments, moments, ZERO_T_RTOL * scale_s)
            spectrum(route, res, jackson_spectrum(moments, w, a, b), ZERO_T_RTOL * scale_s / (math.pi * a / N_CHEB))
        route = f"tdvp2/{BACKEND[cpp]}"
        # The exact Schmidt rank, at which nothing is truncated, and a larger bond dimension, which must not do harm.
        rank = 2 ** (spec.P // 2)
        for chi, note in ((rank, ""), (4 * rank, " with a larger chi")) if cpp else ((rank, ""),):
            res = led.run(case, route, lambda: run_zero_t_mps_dynamical_structure_factor(
                spec, method="tdvp2", t_max_meV_inv=1.5 / s, dt_meV_inv=0.075 / s, eta_broadening_meV=2.0 * s,
                source_sites=[int(cluster(d["model"]).active[v]) for v in d["sources"]],  # numbers of the specification
                tdvp_window=d["window"], **dict(mps, chi_dyn=chi)))
            if res is None:
                continue
            led.compare(case, route, "E0", res.ground_energy_meV, x.e[0], 1e-7 * size(x.e))
            times = res.times_meV_inv
            want = x.spacetime(d["sources"], None, times)
            led.compare(case, route, "C_ab(r,t)" + note, res.spacetime_correlator, want,
                        ZERO_T_RTOL * scale_s)
            want = np.moveaxis(x.spectrum(qs, d["sources"], None, w, Kernel.grid(times, 2.0 * s, d["window"])), 2, 0)
            spectrum(route, res, want / (2 * math.pi), ZERO_T_RTOL * scale_s * x.n / s, note)


#: The bond dimensions reach the exact Schmidt rank (4 for five spins), so nothing is truncated. The ground state of
#: DMRG has an error of about sqrt(1e-10). TDVP2 adds its step error, which falls as `dt^2` (checked down to a step 8
#: times shorter); the step above is chosen so that it stays below half of this limit for every kind of model.
ZERO_T_RTOL = 1e-3

# ----------------------------------------------------------------------------------------------------------
# Magnetization curves and S^z sectors
# ----------------------------------------------------------------------------------------------------------
#: (family, exchange, field, extra). `ferro` is ferromagnetic: its ground state is not at S^z = 0. `ising`: Jxy = 0.
SECTOR_MIX = (
    ("heisenberg_xyz_chain", "xxz", "z", ""),
    ("triangular_2d", "ferro", "z", ""),
    ("custom_spin_lattice", "xxz", "none", "local"),
    ("kagome_2d", "xxz", "z", ""),
    ("custom_spin_lattice", "ising", "none", ""),
    ("shastry_sutherland_2d", "xxz", "z", "pinning"),
    ("heisenberg_xyz_chain", "ferro", "none", "vacancy"),
    ("triangular_2d", "xxz", "none", "pinning"),
    ("custom_spin_lattice", "ferro", "z", "vacancy pinning"),
    ("heisenberg_xyz_chain", "ising", "z", ""),
    ("kagome_2d", "xxz", "none", "vacancy"),
    ("triangular_2d", "ising", "z", ""),
    ("heisenberg_xyz_chain", "xxz", "none", "vacancy"),
    ("custom_spin_lattice", "xxz", "z", "local pinning"),
)


def draw_sectors(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    family, exchange, field, extra = SECTOR_MIX[index % len(SECTOR_MIX)]
    p, tags = draw_model(rng, family, "xxz" if exchange == "ising" else exchange, field, extra, 7)
    if exchange == "ising":
        if family == "custom_spin_lattice":
            p["bonds"] = tuple((i, j, np.diag([0.0, 0.0, m[2, 2]])) for i, j, m in p["bonds"])
        else:
            p.update({k: 0.0 for k in ("Jx", "Jy", "J", "J_prime") if k in p}, Dm=(0.0, 0.0, 0.0))
        tags.append("ising")
    if field == "z" and rng.random() < 0.7:
        draw_g(rng, p, tags, field)
    unit = str(rng.choice(list(UNIT_MEV)))
    scale = 0.1 * 200.0 ** float(rng.random())
    d = dict(model=rescale(p, scale / UNIT_MEV[unit]), unit=unit, scale=scale, g_zz=float(rng.uniform(0.5, 3.0)))
    d["fields"] = np.sort(rng.uniform(-6.0, 6.0, 9))  # in units of the coupling scale
    return d, tags + [unit]


def magnetization_curve(levels: Mapping[int, Array], h_grid: Array) -> Array:
    """`2 S^z / N` of the ground state of `H0 - h S^z` for every h."""
    two_sz = np.array(sorted(levels))
    e = np.array([levels[m][0] for m in two_sz])
    return np.array([two_sz[np.argmin(e - 0.5 * h_val * two_sz)] for h_val in h_grid]) / max(two_sz)


def steps_of(levels: Mapping[int, Array], tol: float) -> List[Tuple[int, float]]:
    """`(2 S^z, lower critical field)` of the plateaus for h >= 0, from the crossings of all pairs of sectors."""
    top = max(levels)
    e = {m: float(v[0]) for m, v in levels.items()}
    # At h = 0+ the largest S^z among the lowest sectors wins.
    now = max(m for m in e if e[m] <= min(e.values()) + tol)
    out = [(now, 0.0)]
    while now < top:
        cross = {m: 2.0 * (e[m] - e[now]) / (m - now) for m in e if m > now}
        h_c = min(cross.values())
        now = max(m for m, v in cross.items() if v <= h_c + tol)
        out.append((now, h_c))
    return out


def ignored_by_plateaus(p: Mapping[str, Any]) -> List[str]:
    """Terms of the model that `solve_magnetization_plateaus` drops without a message (RE-12 and -2)."""
    keys = ["pinning_field", "pinning_sublattice", "local_fields"]
    return [k for k in keys + ["vacancy_sites"] * (p["family"] == "heisenberg_xyz_chain") if k in p]


def check_sector_decomposition(led: h.Ledger, case: h.Case, p: Mapping[str, Any]) -> None:
    """`SectorDecomposition` thermodynamics, Kubo susceptibility, and `S^z(q)` (including `optimize_1d_ordering`)."""
    import copy as _copy
    from equipoise.sectors import InterSectorOperator, SectorDecomposition, SectorResolvedThermalSolver

    d = case.params
    unit = UNIT_MEV[d["unit"]]
    c = cluster(p)
    e_mev, u_mat = c.eigh()
    e_mev = e_mev * unit
    g_mat = observable_g(d)
    pos_act = positions(p)[c.active]
    temps = np.array([0.5, 2.5]) * d["scale"] / ref.KB_MEV_PER_K
    q_vec = np.linspace(0.7, 1.3, pos_act.shape[1])
    op_q = sum(np.exp(-1j * float(q_vec @ pos_act[k])) * c.spin(k, 2) for k in range(c.n)) / math.sqrt(c.n)
    op_q_sq = op_q.conj().T @ op_q
    m_ops = [sum(g_mat[a, b] * c.moment(b) for b in range(3)) for a in range(3)]
    ent_want, chi_zz_want, sq_want = [], [], []
    for t_k in temps:
        beta = 1.0 / (ref.KB_MEV_PER_K * t_k)
        w = ref.boltzmann(e_mev, beta)
        ent_want.append(-float(w @ np.log(np.maximum(w, 1e-300))) / c.n)
        chi_zz_want.append(ref.CHI_EMU * ref.kubo_susceptibility((e_mev, u_mat), m_ops[2], m_ops[2], beta) / c.n)
        sq_want.append(float(np.einsum("n,an,ab,bn->", w, u_mat.conj(), op_q_sq, u_mat).real))

    base_spec = spec_of(p)
    variants = [("sector_decomp", base_spec)]
    if p["family"] == "custom_spin_lattice" and "vacancy" not in case.features:
        sp_ord = _copy.copy(base_spec)
        sp_ord.optimize_1d_ordering = True
        variants.append(("sector_decomp", sp_ord))
    for route, sp_v in variants:
        dec = led.run(case, route, lambda sp_arg=sp_v: SectorDecomposition.from_u1_sz(
            sp_arg, energy_unit=d["unit"], g_tensor=(g_mat if "g_tensor" in p else None)
        ))
        if dec is None:
            continue
        th = led.run(case, route, lambda dec_arg=dec: SectorResolvedThermalSolver(dec_arg).solve(temps))
        if th is None:
            continue
        led.compare(case, route, "entropy/R", th.entropy_J_per_mol_K / ref.R_GAS, np.array(ent_want), 1e-7)
        led.compare(case, route, "chi_zz", th.chi_kubo_tensor_emu_per_mol[:, 2, 2], np.array(chi_zz_want),
                    1e-7 * max(1.0, size(np.array(chi_zz_want))))
        op_sec = InterSectorOperator.u1_spin_z_q(dec, float(q_vec[0]) if q_vec.size == 1 else q_vec)
        eig_sec = [np.linalg.eigh(s.build_dense_h_meV()) for s in dec.sectors]
        e0_s = min(float(ev[0]) for ev, _ in eig_sec)
        sq_got = []
        for t_k in temps:
            beta = 1.0 / (ref.KB_MEV_PER_K * t_k)
            w_s = [np.exp(-beta * (ev - e0_s)) for ev, _ in eig_sec]
            z_s = sum(float(ws.sum()) for ws in w_s)
            val = sum(
                float((np.abs(blk.build_dense_block() @ eig_sec[blk.src_index][1]) ** 2).sum(0) @ w_s[blk.src_index])
                for blk in op_sec.blocks
            ) / z_s
            sq_got.append(val)
        led.compare(case, route, "S^z(q)", np.array(sq_got), np.array(sq_want), 1e-7)


def check_sectors(led: h.Ledger, case: h.Case) -> None:
    p = case.params["model"]
    check_plateaus(led, case, p)
    dropped = ignored_by_plateaus(p)
    if dropped:  # the same model without these terms, so that the known defects do not hide other errors
        rest = h.Case(case.generator, case.index, case.params, case.features - {"pinning", "local", "vacancy"})
        check_plateaus(led, rest, {k: v for k, v in p.items() if k not in dropped})
    check_sz_sectors(led, case, p)
    check_sector_decomposition(led, case, p)


def check_plateaus(led: h.Ledger, case: h.Case, p: Mapping[str, Any]) -> None:
    """Magnetization curves of the model `p` against all levels of its S^z sectors."""
    d = case.params
    unit, u = UNIT_MEV[d["unit"]], d["scale"] / UNIT_MEV[d["unit"]]  # u: coupling scale in model units
    c = cluster({k: v for k, v in p.items() if k != "B_cubic"})
    zero = c.sz_sector_energies()
    tol = 1e-8 * max(size(v) for v in zero.values())
    spec = spec_of(p)

    # M(H): the field h is added to H0, which holds every other term of the model.
    h_grid = d["fields"] * u
    temps = np.array([0.4, 3.0]) * d["scale"] / ref.KB_MEV_PER_K
    all_two_sz = np.concatenate([np.full(len(v), m) for m, v in zero.items()])
    all_e = np.concatenate(list(zero.values()))
    n_down = max(1, c.n // 4)  # for a scan of the sectors with a large |S^z| only
    left_out = np.abs(all_two_sz) < c.n - 2 * n_down
    m_t, chi_t, omitted = (np.empty((2, len(h_grid))) for _ in range(3))
    for it, t in enumerate(temps):
        beta = unit / (ref.KB_MEV_PER_K * t)
        for ih, h_val in enumerate(h_grid):
            w = ref.boltzmann(all_e - 0.5 * h_val * all_two_sz, beta)
            mean = w @ all_two_sz
            m_t[it, ih] = mean / c.n
            chi_t[it, ih] = beta * (w @ all_two_sz**2 - mean**2) / (2 * c.n)  # dm/dh with S^z = 2 S^z / 2
            omitted[it, ih] = w[left_out].sum()
    steps = steps_of(zero, tol)
    if steps[0][0] > 0:
        case = case.tagged("magnetized")
    tesla = unit / (d["g_zz"] * ref.MU_B_MEV_PER_T)  # B = h / (g mu_B)
    kw: Dict[str, Any] = dict(temperatures_K=temps, energy_unit=d["unit"], g_zz=d["g_zz"])
    if case.index % 2:
        kw.update(field_grid_tesla=h_grid * tesla, field_unit="T")
    else:
        kw.update(field_grid_h=h_grid)
    if case.index % 4 < 2 and p.get("J"):  # the other way to give the unit: the size of the coupling J
        del kw["energy_unit"]
        kw.update(j_coupling_value=abs(p["J"]), j_coupling_unit=d["unit"])
    for cpp in h.BACKENDS:
        route = f"plateau/{BACKEND[cpp]}"
        res = led.run(case, route, lambda: eq.solve_magnetization_plateaus(spec, use_cpp=cpp, **kw))
        if res is None:
            continue
        got = {r["two_sz"]: r["energy_zero_field"] for r in res.sectors}
        want = {m: v[0] for m, v in zero.items() if m >= 0}
        led.compare(case, route, "S^z list", sorted(got), sorted(want), 0.0)
        led.compare(case, route, "E0(S^z)", [got.get(m, math.nan) for m in want], list(want.values()), tol)
        led.compare(case, route, "field grid", res.field_grid_h, h_grid, 1e-9 * size(h_grid))
        led.compare(case, route, "field grid in T", res.field_grid_tesla, h_grid * tesla, 1e-9 * size(h_grid) * tesla)
        led.compare(case, route, "M(h)", res.magnetization_zero_t, magnetization_curve(zero, h_grid), 1e-9)
        # The smaller |S^z| of a ground multiplet at h = 0 may be listed with zero width, but no excited sector may.
        lowest = min(want.values()) + tol
        hull = [
            r for r in res.convex_hull_steps
            if r["width_h"] is None or r["width_h"] > 10 * tol or want.get(r["two_sz"], math.inf) > lowest
        ]
        got_steps = [(r["two_sz"], r["h_c1"]) for r in hull]
        led.compare(case, route, "steps", [m for m, _ in got_steps], [m for m, _ in steps], 0.0)
        if len(got_steps) == len(steps):
            led.compare(case, route, "h_c", [v for _, v in got_steps], [v for _, v in steps], 10 * tol)
            b_c = [r["B_c1_T"] for r in hull]
            led.compare(case, route, "B_c", b_c, [v * tesla for _, v in steps], 10 * tol * tesla)
        led.compare(case, route, "B_sat", res.saturation_field_tesla, steps[-1][1] * tesla, 10 * tol * tesla)
        # The curve and the list of plateaus must start with the same state.
        start = led.run(case, route, lambda: eq.solve_magnetization_plateaus(spec, use_cpp=cpp))
        if start is not None:
            led.compare(case, route, "M(h=0+)", abs(start.field_grid_h[0]), 0.0, 0.0)
            led.compare(case, route, "M(h=0+)", start.magnetization_zero_t[0], steps[0][0] / c.n, 1e-9)
        led.compare(case, route, "M(h,T)", res.magnetization_finite_t, m_t, 1e-7)
        led.compare(case, route, "dM/dh(h,T)", res.differential_susceptibility_finite_t, chi_t, 1e-7 * size(chi_t))

    # Without `energy_unit` and `g_zz` the unit and the g factor of the spec should count, as in the dynamics solvers.
    spec.metadata["energy_unit"] = d["unit"]
    res = led.run(case, "plateau/defaults", lambda: eq.solve_magnetization_plateaus(
        spec, field_grid_h=h_grid, temperatures_K=temps))
    if res is not None:
        led.compare(case, "plateau/defaults", "M(h,T)", res.magnetization_finite_t, m_t, 1e-7)
        if "g" in case.features:
            own = unit / (abs(g_matrix(p)[2, 2]) * ref.MU_B_MEV_PER_T)
            led.compare(case, "plateau/defaults", "B_sat", res.saturation_field_tesla, steps[-1][1] * own,
                        10 * tol * own)
    # Only the upper half of the sectors, as documented for large clusters. There are two ways to ask for it.
    lowest_m = (c.n - 2 * n_down) / c.n
    window = {"min_m_over_msat": lowest_m} if case.index % 2 else {"max_n_down": n_down}
    res = led.run(case, "plateau/window", lambda: eq.solve_magnetization_plateaus(
        spec, field_grid_h=h_grid, temperatures_K=temps, energy_unit=d["unit"], **window))
    if res is not None:
        led.compare(case, "plateau/window", "S^z list", sorted(r["two_sz"] for r in res.sectors),
                    [m for m in sorted(zero) if m >= c.n - 2 * n_down], 0.0)
        curve = magnetization_curve(zero, h_grid)
        seen = curve >= lowest_m - 1e-9
        led.compare(case, "plateau/window", "M(h)", res.magnetization_zero_t[seen], curve[seen], 1e-9)
        if res.magnetization_finite_t is not None:
            led.compare(case, "plateau/window", "M(h,T)", res.magnetization_finite_t, m_t, 1e-7)
            # |m| <= 1, so leaving out states with the weight w changes the mean by at most 2 w. More is another error.
            excess = np.maximum(np.abs(res.magnetization_finite_t - m_t) - 2 * omitted, 0.0)
            led.compare(case, "plateau/window", "M(h,T) beyond the omitted weight", excess, 0.0 * excess, 1e-7)


def check_sz_sectors(led: h.Ledger, case: h.Case, p: Mapping[str, Any]) -> None:
    """Energies, gaps and correlations of every S^z sector in the field of the model, and the lowest of them all."""
    if p["family"] == "heisenberg_xyz_chain":
        return
    u = case.params["scale"] / UNIT_MEV[case.params["unit"]]
    c = cluster(p)
    full = c.sz_sector_energies()
    tol = 1e-8 * max(size(v) for v in full.values())
    model = spec_of(p).to_frustrated_2d_model()
    if p.get("J") == 0.0:
        res = led.run(case, "constructor", lambda: eq.SpinModelSpec(**p).to_frustrated_2d_model().exact_u1_sector_ed(
            n_down=c.n // 2, use_cpp=False))
        if res is not None:
            led.compare(case, "constructor", "energy at J = 0", res["energy"], full[c.n % 2][0], tol)
    levels = np.sort(np.concatenate(list(full.values())))
    two_sz_0 = min(full, key=lambda m: full[m][0])
    gap = levels[1] - levels[0]
    sz_ops = [c.spin(k, 2) for k in range(c.n)]
    two_m = np.rint(2 * np.real(np.diag(c.moment(2)))).astype(int)

    def local_sz(m: int) -> Tuple[Array, Array]:
        """`<S_i^z>` and `<S_i^z S_j^z>` in the lowest state with `2 S^z = m`, vacancies filled with zeros."""
        inside = np.flatnonzero(two_m == m)
        v = np.linalg.eigh(c.hamiltonian()[np.ix_(inside, inside)])[1][:, 0]
        diag = np.array([np.real(np.diag(o))[inside] for o in sz_ops])
        prob = np.abs(v) ** 2
        n_all = model.n_sites
        one, two = np.zeros(n_all), np.zeros((n_all, n_all))
        one[c.active] = diag @ prob
        two[np.ix_(c.active, c.active)] = (diag * prob) @ diag.T
        return one, two

    for cpp in h.BACKENDS:
        route = f"sector/{BACKEND[cpp]}"
        for m, e in full.items():
            res = led.run(case, route, lambda: model.exact_u1_sector_ed(
                n_down=(c.n - m) // 2, compute_gap=True, k_lowest=2, use_cpp=cpp))
            if res is None:
                continue
            led.compare(case, route, "energy", res["energy"], e[0], tol)
            if len(e) == 1:
                continue
            led.compare(case, route, "gap", res["gap"], e[1] - e[0], 10 * tol)
            if e[1] - e[0] > 1e-3 * u:
                one, two = local_sz(m)
                led.compare(case, route, "local S^z", res["local_sz"], one, 1e-5)
                led.compare(case, route, "S^z S^z", res["szz_corr_matrix"], two, 1e-5)
    res = led.run(case, "across", lambda: model.exact_ground_ed_across_sectors())
    if res is not None:
        # The solver looks at S^z >= 0 only and counts every S^z > 0 twice when it takes E(-S^z) = E(S^z) for granted.
        # Without that symmetry the result is still right if the ground state has S^z = 0 and the next level S^z >= 0.
        two_sz_1 = min((v, m) for m, e in full.items() for k, v in enumerate(e[:2]) if (m, k) != (two_sz_0, 0))[1]
        flags = {"saturated": abs(two_sz_0) == c.n, "one_sided": two_sz_0 != 0 or two_sz_1 < 0}
        case = case.tagged(*(k for k, v in flags.items() if v))
        led.compare(case, "across", "energy", res["energy"], levels[0], tol)
        led.compare(case, "across", "gap", res["gap"], gap, 10 * tol)
        led.compare(case, "across", "degenerate", float(res["ground_state_degenerate"]), float(gap < 1e-6 * u), 0.0)
        if gap > 1e-3 * u:
            led.compare(case, "across", "2 S^z", res["two_sz"], two_sz_0, 0.0)
            led.compare(case, "across", "local S^z", res["local_sz"], local_sz(two_sz_0)[0], 1e-5)


def draw_xxz_chain(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    n = int(rng.integers(3, 9))
    d: Dict[str, Any] = dict(n_sites=n, bc=str(rng.choice(["open", "periodic"])), J=models.coupling(rng))
    d.update(delta=float(rng.uniform(-2.0, 2.0)), hz=float(rng.uniform(-1.0, 1.0)))
    tags = [d["bc"]]
    if index % 3 == 1:
        d["vacancy_sites"] = (int(rng.integers(n)),)
        tags.append("vacancy")
    if index % 3 == 2:
        d["impurity_bond"] = int(rng.integers(n if d["bc"] == "periodic" else n - 1))
        d["J_imp"] = models.coupling(rng)
        tags.append("impurity_bond")
    active = n - len(d.get("vacancy_sites", ()))
    d["sz_twice_target"] = active - 2 * int(rng.integers(active + 1))
    return d, tags


def check_xxz_chain(led: h.Ledger, case: h.Case) -> None:
    """`SpinHalfXXZChain.exact_sector_ed` in a chosen sector: energy, gap, correlations and block fluctuations."""
    d = case.params
    n, ring = d["n_sites"], d["bc"] == "periodic"
    bonds = []
    for k, (i, j) in enumerate(ref.chain_bonds(n, ring)):
        jb = d["J_imp"] if k == d.get("impurity_bond") else d["J"]
        bonds.append((i, j, jb * np.diag([1.0, 1.0, d["delta"]])))
    c = ref.SpinCluster(n, bonds, (0.0, 0.0, d["hz"]), vacancies=d.get("vacancy_sites", ()))
    m = d["sz_twice_target"]
    two_m = np.rint(2 * np.real(np.diag(c.moment(2)))).astype(int)
    inside = np.flatnonzero(two_m == m)
    e, v = np.linalg.eigh(c.hamiltonian()[np.ix_(inside, inside)])
    res = led.run(case, "xxz", lambda: eq.SpinHalfXXZChain(**d).exact_sector_ed(compute_gap=True))
    if res is None:
        return
    tol = 1e-8 * n
    led.compare(case, "xxz", "energy", res["energy"], e[0], tol)
    if len(e) > 1:
        led.compare(case, "xxz", "gap", res["gap"], e[1] - e[0], 10 * tol)
    if len(e) > 1 and e[1] - e[0] < 1e-3:
        return  # degenerate in the sector: correlations depend on the state
    psi = np.zeros(c.dim, dtype=complex)
    psi[inside] = v[:, 0]
    s_psi = np.array([[c.spin(k, a) @ psi for k in range(c.n)] for a in range(3)])
    zz, dot = (s_psi[2].conj() @ s_psi[2].T).real, np.einsum("aik,ajk->ij", s_psi.conj(), s_psi).real
    want = np.zeros(n)
    want[c.active] = [np.vdot(psi, s_psi[2, k]).real for k in range(c.n)]
    led.compare(case, "xxz", "local S^z", res["local_sz"], want, 1e-5)
    # Blocks start behind the vacancy. On a clean ring they are averaged over the start.
    first = d["vacancy_sites"][0] + 1 if "vacancy_sites" in d else 0
    order = [c.active.index((first + k) % n) for k in range(n) if (first + k) % n in c.active]
    clean = ring and set(case.features) == {"periodic"}
    starts = [order[k:] + order[:k] for k in range(n)] if clean else [order]
    for name, mat in (("block_sz2_profile", zz), ("block_s2_profile", dot)):
        profile = [np.mean([mat[np.ix_(o[:r], o[:r])].sum() for o in starts]) for r in range(1, c.n + 1)]
        led.compare(case, "xxz", name, res[name], profile, 1e-5)
    # From the first site of the chain that is left (on a ring the one behind the vacancy) to the others.
    a = c.active[order[0]] if ring else c.active[0]
    row = {(b - a) % n: dot[c.active.index(a), c.active.index(b)] for b in c.active if b != a}
    if clean:
        row = {r: np.mean([dot[o[0], o[r]] for o in starts]) for r in range(1, n // 2 + 1)}
    led.compare(case, "xxz", "distances", res["distances"], sorted(row), 0.0)
    led.compare(case, "xxz", "S.S", res["spin_dot_corr"], [row[r] for r in sorted(row)], 1e-5)


SCAN_MIX = (
    ("heisenberg_xyz_chain", "xyz"), ("custom_spin_lattice", "xyz"), ("triangular_2d", "xyz"), ("kagome_2d", "iso")
)


def draw_scan(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    p, tags = draw_model(rng, *SCAN_MIX[index % len(SCAN_MIX)], "none", "", 6)
    if rng.random() < 0.7:
        draw_g(rng, p, tags, "general")
    return dict(model=p, axis=tuple(rng.normal(size=3)), fields=rng.uniform(-2.0, 2.0, 3)), tags


def check_scan(led: h.Ledger, case: h.Case) -> None:
    """
    `scan_field_magnetization` for models without conserved S^z: energy, and the moment along a tilted field `B = h u`.

    `u . g <S>` is the largest for spins along `u . g`, so `M / M_sat` is the projection of the mean spin on that direction.
    """
    d = case.params
    axis = np.asarray(d["axis"]) / np.linalg.norm(d["axis"])
    res = led.run(case, "scan", lambda: eq.scan_field_magnetization(
        spec_of(d["model"]), d["fields"], field_axis=d["axis"], solver="ed"))
    if res is None:
        return
    along = axis @ g_matrix(d["model"])
    along = along / np.linalg.norm(along)
    for k, h_val in enumerate(d["fields"]):
        c = cluster(dict(d["model"], B_cubic=tuple(h_val * axis)))
        e, v = c.eigh()
        led.compare(case, "scan", "energy", res["energies"][k], e[0], 1e-7 * size(e))
        if e[1] - e[0] > 1e-3:
            spin = sum(along[a] * np.vdot(v[:, 0], c.moment(a) @ v[:, 0]).real for a in range(3))
            led.compare(case, "scan", "m", res["magnetization_m_over_msat"][k], 2 * spin / c.n, 1e-5)


# ----------------------------------------------------------------------------------------------------------
# Known defects
# ----------------------------------------------------------------------------------------------------------
PLANAR = ("triangular_2d", "kagome_2d", "shastry_sutherland_2d")


def _has(*tags: str) -> Callable[[h.Case], bool]:
    return lambda c: set(tags) <= c.features


def _family(c: h.Case) -> str:
    return c.params["model"]["family"]


def _incomplete_q_mesh(c: h.Case) -> bool:
    return _family(c) == "custom_spin_lattice" or _chain_vacancy(c)


def _chain_vacancy(c: h.Case) -> bool:
    return _family(c) == "heisenberg_xyz_chain" and "vacancy" in c.features


def _site_terms(c: h.Case) -> bool:
    return bool({"pinning", "local"} & c.features)


def _half_of_the_sectors(c: h.Case) -> bool:
    return {"local", "one_sided"} <= c.features and not {"field_z", "pinning"} & c.features


KNOWN: Sequence[h.KnownDefect] = ()


#: name -> (generator, draw, check, number of cases)
GROUPS: Dict[str, Tuple[str, Callable[..., Any], Callable[..., None], int]] = {
    "uniform": ("thermal", draw_thermal, check_uniform_sources, 14),
    "site": ("sources", draw_site_sources, check_site_sources, 8),
    "ring": ("ring", draw_ring_nmr, check_ring_nmr, 4),
    "zero": ("zero_t", draw_zero_t, check_zero_t, 9),
    "sector": ("sectors", draw_sectors, check_sectors, 28),
    "xxz": ("xxz", draw_xxz_chain, check_xxz_chain, 30),
    "scan": ("scan", draw_scan, check_scan, 8),
}


class TestRandomSpinDynamics(h.Suite):
    #: Reached at every seed, with some room for refusals.
    minimum = {"lehmann": 180, "lanczos": 40, "across": 75, "xxz": 130, "scan": 40, "constructor": 2}
    minimum |= {"plateau/window": 110, "plateau/defaults": 45, "sector_decomp": 75}
    for _name in map(BACKEND.get, h.BACKENDS):
        minimum |= {f"symmetry/{_name}": 105, f"plateau/{_name}": 470, f"sector/{_name}": 270}
    #: Tensor networks and TPQ: every model with the C++ extension, or in pure Python when there is no extension.
    minimum |= {f"barthel/{BACKEND[h.HAS_CPP]}": 58, f"chebyshev/{BACKEND[h.HAS_CPP]}": 48}
    minimum |= {"tpq/cpp": 38, "tdvp2/cpp": 70} if h.HAS_CPP else {"tpq/py": 4, "tdvp2/py": 34}

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger("test_random_ed_spin_dynamics", KNOWN)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # hints about convergence settings, which the comparison judges itself
            for generator, draw, check, count in GROUPS.values():
                for case in h.draw_cases(generator, count, draw):
                    check(cls.ledger, case)


class TestTolerances(unittest.TestCase):
    """Negative controls: the tolerances above must reject the exact answer of a wrong model."""

    def setUp(self) -> None:
        if h.ONLY:
            self.skipTest("replay of one case")

    def test_deterministic_routes_reject_wrong_models(self) -> None:
        spoil: Dict[str, Callable[[Any], Any]] = {
            "B_cubic": lambda v: (v[0], v[1], 0.0),
            "g_ab": lambda v: 1.0,
            "g_c": lambda v: 1.0,
            # A drawn tensor can be nearly symmetric, so the wrong model has its axes in the wrong order instead of the transpose.
            "g_tensor": lambda v: np.asarray(v)[::-1],
            "mu_b": lambda v: 1.0,
            "Dm": lambda v: (v[0], v[1], -v[2]),
            "Jz": lambda v: 1.05 * v,
            # Four spins depend weakly on J' (5 % is not seen for one seed in seven), so the wrong model forgets the bonds.
            "J_prime": lambda v: 0.0 * v,
            "bonds": lambda v: ((v[0][0], v[0][1], 1.05 * v[0][2]), *v[1:]),
            "vacancy_sites": lambda v: ((v[0] + 1) % 3,),
            "pinning_field": lambda v: 0.0,
            "local_fields": lambda v: 0.0 * v,
        }
        tried = {k: 0 for k in spoil}
        fine, coarse = dict(tried), dict(tried)
        for case in h.draw_cases("thermal", 14, draw_thermal):
            d, unit = case.params, UNIT_MEV[case.params["unit"]]

            def signal(model: Mapping[str, Any]) -> Array:
                x = exact_of(model, unit, observable_g(dict(d, model=model)))
                times = np.linspace(0.0, 1.5, 4) / d["scale"]
                return x.spacetime(range(x.n), 1.0 / d["scale"], times)  # k T equal to the coupling scale

            right = signal(d["model"])
            in_field = any(d["model"].get("B_cubic", ()))
            for key, change in spoil.items():
                if key not in d["model"]:
                    continue
                if not in_field and (key == "mu_b" or key[:2] == "g_" and d.get("g_kwarg") is not None):
                    continue  # nothing depends on this input
                tried[key] += 1
                diff = signal({**d["model"], key: change(d["model"][key])})
                fine[key] += h.rejects(TDVP_RTOL * size(right), right, diff)
                coarse[key] += size(right - diff) > TEBD_RTOL * size(right)
        for key in spoil:
            if h.BASE_SEED != h.DEFAULT_SEED and tried[key] == 0:
                # 14 draws are calibrated to sample all keys at DEFAULT_SEED; non-default seeds still check every drawn key.
                continue
            with self.subTest(changed=key):
                # Symmetry protects single cases (the sign of D on an open chain, a field on a singlet).
                self.assertGreater(tried[key], 0)
                self.assertGreater(fine[key], 0)
                self.assertGreater(coarse[key], 0)

    def test_transposed_g_tensor_is_rejected(self) -> None:
        g = np.array([[2.0, 0.5, -0.4], [0.0, 1.5, 0.6], [0.3, -0.2, 2.5]])
        model = dict(family="custom_spin_lattice", n=4, bonds=tuple((i + 1, i, np.eye(3)) for i in range(3)))
        model.update(site_positions=np.zeros((4, 2)), B_cubic=(0.5, -0.3, 0.4), g_tensor=g)
        right, wrong = (
            exact_of(m, 1.0, g_matrix(m)).spacetime(range(4), 1.0, np.linspace(0.0, 1.5, 4)) for m in (model, {**model, "g_tensor": g.T})
        )
        self.assertGreater(size(right - wrong), 4.0 * TEBD_RTOL * size(right))

    def test_conventions_matter(self) -> None:
        """Transposed components, the sign of q, the unit and a 5 % wrong temperature change the spectrum."""
        case = next(iter(h.draw_cases("thermal", 1, draw_thermal)))
        d, s = case.params, case.params["scale"]
        x = exact_of(d["model"], UNIT_MEV[d["unit"]], observable_g(d))
        args = (range(x.n), 1.0 / s, d["omega"] * s, Kernel.gauss(0.25 * s))
        right = x.spectrum(d["q"], *args)
        wrong = {
            "S_ba": np.swapaxes(right, 0, 1),
            "-q": x.spectrum(-d["q"], *args),
            "-w": x.spectrum(d["q"], args[0], args[1], -args[2], args[3]),
            "T": x.spectrum(d["q"], args[0], 1.05 / s, *args[2:]),
            "eta": x.spectrum(d["q"], *args[:3], Kernel.gauss(0.2625 * s)),
        }
        for name, value in wrong.items():
            with self.subTest(name):
                self.assertTrue(h.rejects(SPECTRUM_RTOL * size(right), right, value))

    def test_magnetization_rejects_wrong_models(self) -> None:
        caught = {"pinning_field": 0, "local_fields": 0, "vacancy_sites": 0, "g": 0}
        for case in h.draw_cases("sectors", 28, draw_sectors):
            p = case.params["model"]
            right = cluster(p).sz_sector_energies()
            for key in caught:
                drop = ("g_ab", "g_c", "g_tensor", "mu_b") if key == "g" else (key,)
                if not set(drop) & set(p):
                    continue
                wrong = cluster({k: v for k, v in p.items() if k not in drop}).sz_sector_energies()
                same = sorted(right) == sorted(wrong)
                tol = 1e-8 * max(map(size, right.values()))
                caught[key] += not same or any(h.rejects(tol, right[m][0], wrong[m][0]) for m in right)
        for key, n in caught.items():
            with self.subTest(dropped=key):
                self.assertGreater(n, 0)

    def test_tpq_limit_rejects_a_ten_percent_error(self) -> None:
        """The error bars of the TPQ runs are small enough: the same runs reject a value that is 10 % too large."""
        ring = dict(family="heisenberg_xyz_chain", n_sites=3, bc_x="periodic", bc_y="open", Jx=1.0, Jy=0.6, Jz=-0.8)
        ring.update(Dm=(0.0, 0.0, 0.0), B_cubic=(0.3, 0.0, 0.5))
        x = exact_of(ring, 1.0, 2.0 * np.eye(3))
        cpp, beta, eta = h.HAS_CPP, 0.5, 4.0
        srcs = (0, 1) if cpp else (0,)
        temp = np.array([1.0 / (beta * ref.KB_MEV_PER_K)])
        runs = [
            run_tpq_dynamical_correlations(
                spec_of(ring), temp, dt_meV_inv=0.5, t_max_meV_inv=1.5, eta_broadening_meV=eta, use_cpp=cpp, seed=k,
                n_samples=TPQ_SAMPLES[cpp], source_sites=srcs, observable="magnetic_moment", nmr_isotope="1H",
                hyperfine_T_per_muB=np.eye(3))
            for k in range(TPQ_RUNS[cpp])
        ]
        times, bias = runs[0].times_meV_inv, tpq_bias(x.e, beta, TPQ_SAMPLES[cpp])
        local = np.mean([x.noise(r, r, beta, 0.0, Kernel.grid(times, eta)) for r in srcs], axis=0)
        local = 0.5 * (local + local.conj().T)
        rate = relaxation_rate(lambda a, b: local, [(np.zeros(1), np.eye(3))], np.array([0, 0, 1.0]), GAMMA_MHZ_T["1H"])
        checks = [("1/T1", np.array([r.nmr_inv_t1_s_inv[0] for r in runs]), np.array(rate), bias + 2.0 * GAMMA_RTOL)]
        if cpp:
            got = np.array([r.wightman_tensor_spacetime[0] for r in runs])
            checks.append(("C_ab(r,t)", got, x.spacetime(srcs, beta, times), bias))
        for name, got, want, systematic in checks:
            with self.subTest(name):
                verification.assert_falsifiable(
                    lambda exact: excess_z(got, exact, systematic) <= TPQ_Z[cpp], want, 1.1 * want, what=f"TPQ {name}"
                )


class TestReference(unittest.TestCase):
    """The exact side against closed forms, so that a mismatch above can be blamed on the solver."""

    def random_cluster(self, seed: int = 5) -> Tuple[ref.SpinCluster, Array]:
        rng = np.random.default_rng(seed)
        bonds = [(i, i + 1, rng.uniform(-1.0, 1.0, (3, 3))) for i in range(3)]
        return ref.SpinCluster(4, bonds, rng.uniform(-0.5, 0.5, 3)), rng.uniform(0.0, 2.0, (4, 2))

    def test_dimer_structure_factor(self) -> None:
        j, dist, q = 1.3, 0.8, 1.7
        x = Exact(ref.SpinCluster(2, [(0, 1, j * np.eye(3))]), 1.0, np.array([[0.0], [dist]]), np.eye(3))
        # analytic: from the singlet each component has one line at J with weight (1 - cos q d) / 4 per spin
        e, w = x.lines(np.array([q]), (0, 1), None)
        total = w.sum(axis=2)
        np.testing.assert_allclose(total, (1 - math.cos(q * dist)) / 4 * np.eye(3), atol=1e-14)
        np.testing.assert_allclose((w * e).sum(axis=2), j * total, atol=1e-14)
        # analytic: at temperature T the lines sit at 0 and +-J, and the static response is that of Bleaney and Bowers
        beta = 0.9
        chi = x.static_chi((0, 1), beta)
        np.testing.assert_allclose(chi, beta / (3.0 + math.exp(beta * j)) * np.eye(3), atol=1e-14)

    def test_curie_law_and_free_spin(self) -> None:
        b, beta, g = 0.7, 1.1, np.diag([1.5, 1.5, 2.5])
        free = Exact(ref.SpinCluster(1, [], (0.0, 0.0, b)), 1.0, np.zeros((1, 1)), g)
        # analytic: H = -b S^z gives <S^z> = tanh(beta b / 2) / 2 and S^x(t) = S^x cos(b t) + S^y sin(b t)
        mz = math.tanh(beta * b / 2) / 2
        chi = np.diag([1.5 * 1.5 * mz / b] * 2 + [2.5 * 2.5 * beta * (0.25 - mz * mz)])
        np.testing.assert_allclose(free.static_chi((0,), beta), chi, atol=1e-13)
        t = np.array([0.0, 0.4, 2.0])
        c = free.spacetime((0,), beta, t)[:, :, 0, :, 0]
        np.testing.assert_allclose(c[0, 0], 1.5**2 * (np.cos(b * t) / 4 - 0.5j * mz * np.sin(b * t)), atol=1e-13)
        np.testing.assert_allclose(c[2, 2], np.full(3, 2.5**2 * (0.25 - mz * mz)), atol=1e-13)

    def test_open_xx_chain_is_free_fermions(self) -> None:
        n, beta = 5, 1.4
        chain = ref.SpinCluster(n, [(i, i + 1, np.diag([1.0, 1.0, 0.0])) for i in range(n - 1)])
        x = Exact(chain, 1.0, np.arange(n)[:, None], np.eye(3))
        # analytic: Jordan-Wigner, S^z = n - 1/2, hopping 1/2, and Wick's theorem for the density correlator
        eps, phi = np.linalg.eigh(0.5 * (np.eye(n, k=1) + np.eye(n, k=-1)))
        f = 1.0 / (np.exp(beta * eps) + 1.0)
        times = np.array([0.0, 0.7, 1.9])
        for it, t in enumerate(times):
            occupied = (phi * (f * np.exp(1j * eps * t))) @ phi.T
            empty = (phi * ((1 - f) * np.exp(-1j * eps * t))) @ phi.T
            got = x.spacetime(range(n), beta, times)[2, 2, :, it]
            np.testing.assert_allclose(got.T, occupied * empty, atol=1e-12)

    def test_sum_rules_and_detailed_balance(self) -> None:
        c, pos = self.random_cluster()
        x, beta, q = Exact(c, 1.0, pos, np.eye(3)), 0.8, np.array([0.9, -1.4])
        # analytic: sum_a (S_j^a)^2 = 3/4, less the static moments that the connected correlator leaves out
        at_zero = x.spacetime(range(4), beta, np.zeros(1))
        p = x.weights(beta)
        mean = np.einsum("n,ajnn->aj", p, x.ops).real
        local = sum(at_zero[a, a, j, 0, j] for a in range(3) for j in range(4))
        self.assertAlmostEqual(local, 4 * 0.75 - (mean**2).sum(), places=12)
        # analytic: weight(E) = exp(beta E) weight(-E) with a and b exchanged and q reversed
        e, plus = x.lines(q, range(4), beta)
        minus = x.lines(-q, range(4), beta)[1]
        for power in (1.0, 2.0):
            left = plus @ e**power
            right = np.swapaxes(minus @ ((-e) ** power * np.exp(-beta * e)), 0, 1)
            np.testing.assert_allclose(left, right, atol=1e-12)
        # The four descriptions of the same correlator agree.
        times = np.array([0.0, 0.6])
        phase = np.exp(-1j * (pos[None] - pos[:, None]) @ q)
        total = np.einsum("abkti,ki->abt", x.spacetime(range(4), beta, times), phase) / 4
        np.testing.assert_allclose(x.correlator(q[None], range(4), beta, times)[:, :, 0], total, atol=1e-12)

    def test_static_response_is_a_derivative(self) -> None:
        c, pos = self.random_cluster()
        g = np.random.default_rng(3).uniform(-1.0, 2.0, (3, 3))
        beta, step = 1.2, 1e-4
        chi = Exact(c, 1.0, pos, g).static_chi(range(4), beta)
        moments = []
        for sign in (1, -1):
            for b in range(3):
                # a field h_b on the moment O = g S adds g[b] h_b to the field on every spin
                y = ref.SpinCluster(4, c.bonds, c.fields + sign * step * g[b])
                e, v = y.eigh()
                w = ref.boltzmann(e, beta)
                moments.append([w @ np.einsum("mn,mk,kn->n", v.conj(), y.moment(a), v).real for a in range(3)])
        slope = (np.array(moments[:3]) - np.array(moments[3:])).T / (2 * step) / 4
        np.testing.assert_allclose(chi, 0.5 * (g @ slope + (g @ slope).T), atol=1e-6)

    def test_complete_mesh_keeps_the_local_part(self) -> None:
        chain, line = np.array([[0.0], [1.0], [3.0], [4.0]]), np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
        for pos in (chain, line, self.random_cluster()[1]):
            qs = complete_mesh(pos)
            phase = np.exp(-1j * (pos[:, None] - pos[None]) @ qs.T)
            np.testing.assert_allclose(phase.mean(axis=2), np.eye(4), atol=1e-9)
            self.assertGreater(size(phase[:, :, :-1].mean(axis=2) - np.eye(4)), 1e-3)  # one q less is not enough

    def test_kernels(self) -> None:
        x = np.linspace(-3.0, 3.0, 7)
        fine = Kernel.grid(np.linspace(0.0, 12.0, 1201), 0.5)(x)
        np.testing.assert_allclose(fine.real, Kernel.gauss(0.5)(x), atol=1e-7)
        lorentz = Kernel.grid(np.linspace(0.0, 40.0, 4 * 10**4 + 1), 0.5, "lorentzian")(x)
        np.testing.assert_allclose(lorentz, 1.0 / (0.5 - 1j * x), atol=1e-6)  # analytic: int exp(i x t - eta t)
        # Jackson: a single line at x0 keeps its weight mu_0 and its first moment up to the factor g_1.
        n, w = 16, np.cos(np.linspace(0.0, math.pi, 4001)[1:-1])
        line = jackson_spectrum(np.cos(np.arange(n) * math.acos(0.3)), w, 1.0, 0.0)
        theta = np.arccos(w)
        area = np.sum(line * np.sin(theta)) * (theta[1] - theta[0])
        self.assertAlmostEqual(area, 1.0, places=3)

    def test_relaxation_rate_of_a_free_moment(self) -> None:
        eta, a, g = 0.5, 0.3, 2.0
        free = Exact(ref.SpinCluster(1, []), 1.0, np.zeros((1, 1)), g * np.eye(3))
        local = free.noise(0, 0, 1.0, 0.0, Kernel.gauss(eta))
        rate = relaxation_rate(lambda i, j: local, [(np.zeros(1), a * np.eye(3))], np.array([0, 0, 1.0]), 10.0)
        # analytic: two transverse components of g^2 / 4 with the correlation time sqrt(2 pi) / eta
        omega_n = 2.0 * math.pi * 1e7
        self.assertAlmostEqual(
            rate / (0.5 * omega_n**2 * HBAR_MEV_S * 2 * a**2 * g**2 / 4 * math.sqrt(2 * math.pi) / eta), 1.0, places=12
        )

    def test_magnetization_of_a_dimer_and_a_ferromagnet(self) -> None:
        for j, steps, curve in ((1.3, [(0, 0.0), (2, 1.3)], [-1, 0, 0, 1]), (-1.3, [(2, 0.0)], [-1, -1, 1, 1])):
            levels = ref.SpinCluster(2, [(0, 1, j * np.eye(3))]).sz_sector_energies()
            # analytic: the triplet m = 1 crosses the singlet at h = J; a ferromagnet is polarized at once
            got = steps_of(levels, 1e-10)
            self.assertEqual([m for m, _ in got], [m for m, _ in steps])
            np.testing.assert_allclose([v for _, v in got], [v for _, v in steps], atol=1e-12)
            np.testing.assert_array_equal(magnetization_curve(levels, np.array([-2.0, -0.5, 0.5, 2.0])), curve)


if __name__ == "__main__":
    unittest.main()
