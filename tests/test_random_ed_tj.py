# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized test of the t-J model (`tj_lattice`, `TJLatticeModel`) against an independent exact diagonalization.

For each random model (`tests/random_ed_harness.py` explains seeds, replay and known defects):

- `mpo`, `mpo/purification`: the full 3^N spectrum of the matrix product operators that DMRG and purification use, also
  with couplings between all pairs of sites, a reordered chain of sites and an added field;
- `sector_ed`, `dmrg`: the model's own solvers, in C++ and pure Python: energy, gaps, densities, spin, hole and singlet
  pair correlations and the entanglement entropy when the ground state is not degenerate. The package diagonalizes
  sectors of at most 64 states densely; only the cases `large` reach its Lanczos solvers;
- `run_experiment/ed`, `/mps`, `/auto` from a `SpinModelSpec`;
- `to_spec`, `round_trip/*`, `with_param/*`: a copied model must keep its energy, a changed parameter must change alone;
- `exact_gibbs`, `ctpq`, `purification`: thermodynamics in the three ensembles;
- `pair_binding` and `dynamics/*` (spin, charge, electron removal and addition at T = 0).

A defect that is already reported may only excuse the value that its cause predicts: `blame`, `Ground.connected`
and `extremes` calculate that value (or its bounds), and any other wrong result still fails.

The exact side is `ref.FockModel` without double occupancy. Every term is written below from the formula in the
documentation of `tj_model.py`, and `TestTJReference` checks it against closed forms and against second-order
perturbation theory of the Hubbard model.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import sys
import types
import unittest
import warnings
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_reference as ref  # noqa: E402
import random_ed_harness as h  # noqa: E402

import equipoise as eq  # noqa: E402

Pair = Tuple[int, int]
Terms = List[Tuple[complex, List[Tuple[int, bool]]]]


# ----------------------------------------------------------------------------------------------------------
# Exact side: Hamiltonian
# ----------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Model:
    """
    `H = -sum t (c+_i c_j + h.c.) + sum J (S_i.S_j - alpha/4 n_i n_j) + sum V n_i n_j + sum D.(S_i x S_j)
    + sum_i (eps_i n_i - h_i.S_i) + H_3` without double occupancy. Spin up and down of site `i` are the modes `2 i` and
    `2 i + 1`. `three = lambda_3 / U_eff`; the chemical potential is part of `eps`. `vacant` sites hold no electron.
    """

    n: int
    hops: Dict[Pair, float]
    exchange: Dict[Pair, float]
    density: Dict[Pair, float]
    eps: np.ndarray
    field: np.ndarray
    alpha: float = 1.0
    three: float = 0.0
    dm: Dict[Pair, np.ndarray] = dataclasses.field(default_factory=dict)
    vacant: Tuple[int, ...] = ()

    @property
    def conserves_sz(self) -> bool:
        return not np.any(self.field[:, :2]) and not any(np.any(d[:2]) for d in self.dm.values())

    def terms(self) -> Terms:
        out: Terms = []
        for (i, j), t in self.hops.items():
            for s in (0, 1):
                out += ref.hop(2 * i + s, 2 * j + s, -t)
        for (i, j), jex in self.exchange.items():
            out += ref.exchange((2 * i, 2 * i + 1), (2 * j, 2 * j + 1), jex)
            out += ref.density_density((2 * i, 2 * i + 1), (2 * j, 2 * j + 1), -0.25 * self.alpha * jex)
        for (i, j), v in self.density.items():
            out += ref.density_density((2 * i, 2 * i + 1), (2 * j, 2 * j + 1), v)
        for (i, j), d in self.dm.items():
            for c, a, b in ((d[0], 1, 2), (d[1], 2, 0), (d[2], 0, 1)):
                for sign, p, q in ((1.0, a, b), (-1.0, b, a)):
                    for cp, op in ref.fermion_spin(2 * i, 2 * i + 1, p):
                        for cq, oq in ref.fermion_spin(2 * j, 2 * j + 1, q):
                            out.append((sign * c * cp * cq, list(op) + list(oq)))
        for i in range(self.n):
            out += [(self.eps[i], ref.number(2 * i)), (self.eps[i], ref.number(2 * i + 1))]
            for axis in range(3):
                out += [(-self.field[i, axis] * c, ops) for c, ops in ref.fermion_spin(2 * i, 2 * i + 1, axis)]
        return [(c, ops) for c, ops in out + three_site_terms(self.hops, self.three) if c != 0]


def three_site_terms(hops: Mapping[Pair, float], scale: float) -> Terms:
    """
    `-scale sum_j sum_(i != k) t_ij t_jk sum_s (c+_(i,s) n_(j,-s) c_(k,s) - c+_(i,-s) S_j^(s,-s) c_(k,s))` over the
    ordered pairs of neighbours `i`, `k` of `j`, with `S^(up,dn) = S+` and `S^(dn,up) = S-`.
    """
    out: Terms = []
    if scale == 0.0:
        return out
    near: Dict[int, List[Tuple[int, float]]] = {}
    for (a, b), t in hops.items():
        near.setdefault(a, []).append((b, t))
        near.setdefault(b, []).append((a, t))
    for j, around in near.items():
        for i, t_ij in around:
            for k, t_jk in around:
                if i == k:
                    continue
                g = scale * t_ij * t_jk
                for s in (0, 1):
                    o = 1 - s
                    keep = [(2 * i + s, True), *ref.number(2 * j + o), (2 * k + s, False)]
                    flip = [(2 * i + o, True), (2 * j + s, True), (2 * j + o, False), (2 * k + s, False)]
                    out += [(-g, keep), (g, flip)]
    return out


class Space:
    """Exact levels of a `Model` in the particle-number sectors `(n_up, n_down)` of `sectors`."""

    def __init__(self, model: Model, sectors: Sequence[Tuple[int, int]]) -> None:
        self.model = model
        wanted = {(int(u), int(d)) for u, d in sectors}

        def keep(occ: Tuple[int, ...]) -> bool:
            up, dn = occ[0::2], occ[1::2]
            return (
                (sum(up), sum(dn)) in wanted
                and all(u + d <= 1 for u, d in zip(up, dn))
                and not any(up[i] + dn[i] for i in model.vacant)
            )

        self.fock = ref.FockModel(2 * model.n, model.terms(), keep)
        bits = (np.array(self.fock.basis, dtype=np.int64)[:, None] >> np.arange(2 * model.n)) & 1
        self.occ_up, self.occ_dn = bits[:, 0::2].astype(float), bits[:, 1::2].astype(float)
        self.nu, self.nd = self.occ_up.sum(axis=1).astype(int), self.occ_dn.sum(axis=1).astype(int)
        # Diagonalize block by block, so that every eigenvector has definite particle numbers.
        label = self.nu + self.nd if not model.conserves_sz else 100 * self.nu + self.nd
        mat = self.fock.hamiltonian()
        assert np.abs(mat - mat.conj().T).max(initial=0.0) < 1e-12, "the reference Hamiltonian is not Hermitian"
        self.e = np.zeros(self.fock.dim)
        self.v = np.zeros((self.fock.dim, self.fock.dim), dtype=complex)
        self.level_block = np.zeros(self.fock.dim, dtype=int)
        for lab in np.unique(label):
            idx = np.flatnonzero(label == lab)
            self.e[idx], self.v[np.ix_(idx, idx)] = np.linalg.eigh(mat[np.ix_(idx, idx)])
            self.level_block[idx] = lab

    def levels(self, nu: int, nd: int) -> np.ndarray:
        """Indices of the levels with these particle numbers, lowest energy first (`S^z` summed if not conserved)."""
        return np.flatnonzero(self.level_block == (100 * nu + nd if self.model.conserves_sz else nu + nd))

    def operator(self, terms: Terms) -> np.ndarray:
        return self.fock.operator(terms)


def all_sectors(n: int, n_elec: int | None = None) -> List[Tuple[int, int]]:
    fill = range(n + 1) if n_elec is None else (n_elec,)
    return [(u, ne - u) for ne in fill for u in range(ne + 1)]


# ----------------------------------------------------------------------------------------------------------
# Exact side: lattices
# ----------------------------------------------------------------------------------------------------------
def lattice_bonds(p: Mapping[str, Any]) -> Tuple[np.ndarray, Dict[Pair, str], List[Pair]]:
    """
    Site positions `(x, y, layer)` in the documented order `(x ly + y) n_layers + layer`, the nearest-neighbour pairs
    with their direction, and the pairs of `t'` and `J'`: range 2 along a chain, plaquette diagonals if `ly >= 2`.

    A pair is listed once even if two periodic images connect it (two sites on a ring, `t'` on a 4-site ring). This
    convention is only stated in code comments ("deduplicated undirected" bonds); audit finding TJ-15 discusses it.
    A direction with a single site has no ring: its periodic flag means nothing.
    """
    lx, ly, nl = p["lx"], p["ly"], p["n_layers"]
    pos = np.array([(x, y, k) for x in range(lx) for y in range(ly) for k in range(nl)], dtype=float)
    rings = (((lx, 0, 0), p["bc_x"]), ((0, ly, 0), p["bc_y"]))
    periods = [v for v, bc in rings if bc == "periodic" and max(v) > 1]
    near = {(i, j): "xyz"[int(np.argmax(np.abs(d)))] for i, j, d in ref.bonds_by_distance(pos, periods, 1.0)}
    reach = 2.0 if ly == 1 else math.sqrt(2.0)
    diagonal = {(i, j) for i, j, d in ref.bonds_by_distance(pos, periods, reach) if abs(d[2]) < 1e-9}
    return pos, near, sorted(diagonal)


def model_of(p: Mapping[str, Any]) -> Model:
    """The Hamiltonian that the constructor arguments `p` of `TJLatticeModel` (or its graph constructor) describe."""
    hops: Dict[Pair, float] = {}
    exchange: Dict[Pair, float] = {}
    density: Dict[Pair, float] = {}

    def add(table: Dict[Pair, float], pair: Sequence[int], value: float) -> None:
        key = (min(pair), max(pair))
        table[key] = table.get(key, 0.0) + value

    mu, u_parent = p.get("mu", 0.0), p.get("U_parent")
    if "n" in p:
        n = p["n"]
        eps = np.full(n, -mu)
        for i, j, t in p["hop_bonds"]:
            add(hops, (i, j), t)
        for i, j, v in p.get("density_bonds", ()):
            add(density, (i, j), v)
        if p.get("exchange_bonds") is None:  # documented: J_ij = 4 t_ij^2 / U_parent
            exchange = {pair: 4.0 * t * t / u_parent for pair, t in hops.items()}
        else:
            for i, j, jex in p["exchange_bonds"]:
                add(exchange, (i, j), jex)
        u_eff = u_parent or next((4.0 * t * t / exchange[pair] for pair, t in hops.items() if pair in exchange), None)
        field_z = np.zeros(n)
    else:
        pos, near, diagonal = lattice_bonds(p)
        n = len(pos)
        t, jex, v = p.get("t", 1.0), p.get("J", 0.4), p.get("V_intra", 0.0)
        rung = {key: p.get(key) for key in ("t_perp", "J_perp", "V_perp")}
        # A single-layer 2-leg ladder takes the rung values for its y bonds if any is given; the others inherit.
        ladder = p["n_layers"] == 1 and p["ly"] == 2 and any(value is not None for value in rung.values())
        for pair, axis in near.items():
            if axis == "z" or (ladder and axis == "y"):
                inherit = (0.0, 0.0, 0.0) if axis == "z" else (t, jex, v)
                values = [d if r is None else r for r, d in zip(rung.values(), inherit)]
            else:
                values = [t, jex, v]
            for table, value in zip((hops, exchange, density), values):
                add(table, pair, value)
        for pair in diagonal:
            add(hops, pair, p.get("t_prime", 0.0))
            add(exchange, pair, p.get("J_prime", 0.0))
        layer = pos[:, 2].astype(int)
        inner = (0.0, p.get("delta_eps_inner", 0.0), 0.0) if p["n_layers"] == 3 else (0.0,) * p["n_layers"]
        eps = np.asarray(p.get("layer_potentials") or inner)[layer] - mu
        field_z = np.asarray(p.get("layer_fields") or (0.0,) * p["n_layers"])[layer]
        u_eff = u_parent
        if u_eff is None and jex > 0.0:
            u_eff = 4.0 * t * t / jex
        elif u_eff is None and (p.get("J_perp") or 0.0) > 0.0:
            u_eff = 4.0 * (p.get("t_perp") or 0.0) ** 2 / p["J_perp"]
    eps = eps + np.asarray(p.get("site_potentials") or np.zeros(n))
    field = np.zeros((n, 3))
    field[:] = (p.get("hx", 0.0), p.get("hy", 0.0), p.get("hz", 0.0))
    field[:, 2] += field_z
    three = p.get("three_site_scale", 1.0) / u_eff if p.get("include_three_site") and u_eff else 0.0

    def nonzero(table: Dict[Pair, float]) -> Dict[Pair, float]:
        return {pair: value for pair, value in table.items() if value != 0.0}

    return Model(n, nonzero(hops), nonzero(exchange), nonzero(density), eps, field, p.get("alpha_nn", 1.0), three)


# ----------------------------------------------------------------------------------------------------------
# Exact side: correlations
# ----------------------------------------------------------------------------------------------------------
def singlet_pair(i: int, j: int, k: int, m: int) -> Terms:
    """`<D+_ij D_km>` with `D_ij = (c_(i,up) c_(j,dn) - c_(i,dn) c_(j,up)) / sqrt 2`."""
    out: Terms = []
    for s, sign in ((0, 1.0), (1, -1.0)):
        for q, sign2 in ((0, 1.0), (1, -1.0)):
            ops = [(2 * j + 1 - s, True), (2 * i + s, True), (2 * k + q, False), (2 * m + 1 - q, False)]
            out.append((0.5 * sign * sign2, ops))
    return out


def wick(green: np.ndarray, terms: Terms) -> float:
    """Free-fermion contraction of `c+_1 c+_2 c_3 c_4` terms from `green[x, y] = <c+_x c_y>`, spin mixing included."""
    out = 0.0
    for c, ((a, _), (b, _), (x, _), (y, _)) in terms:
        out += np.real(c * (green[a, y] * green[b, x] - green[a, x] * green[b, y]))
    return float(out)


def green_function(n: int, mean: Callable[[Terms], complex], spin_mixing: bool) -> np.ndarray:
    g = np.zeros((2 * n, 2 * n), dtype=complex)
    for a in range(2 * n):
        for b in range(a, 2 * n):
            if spin_mixing or a % 2 == b % 2:
                g[a, b] = mean([(1.0, [(a, True), (b, False)])])
                g[b, a] = np.conj(g[a, b])
    return g


class Ground:
    """Lowest level of one sector and its correlation functions."""

    def __init__(self, space: Space, nu: int, nd: int) -> None:
        self.space, self.model = space, space.model
        self.levels = space.levels(nu, nd)
        self.e = space.e[self.levels]
        self.energy = float(self.e[0])
        self.vec = space.v[:, self.levels[0]]
        self.prob = np.abs(self.vec) ** 2
        self.gap = float(self.e[1] - self.e[0]) if len(self.e) > 1 else math.inf
        self._pairs: Dict[Tuple[Pair, ...], np.ndarray] = {}

    def mean(self, terms: Terms) -> complex:
        return complex(np.vdot(self.vec, self.space.operator(terms) @ self.vec))

    def correlations(self) -> Dict[str, np.ndarray]:
        n, up, dn = self.model.n, self.space.occ_up, self.space.occ_dn
        hole = 1.0 - up - dn
        sz = 0.5 * (up - dn)
        dens = self.prob @ (up + dn)
        spin_zz = (sz * self.prob[:, None]).T @ sz
        spin = np.diag(0.75 * dens)
        for i in range(n):
            for j in range(i + 1, n):
                spin[i, j] = spin[j, i] = self.mean(ref.exchange((2 * i, 2 * i + 1), (2 * j, 2 * j + 1), 1.0)).real
        holes = (hole * self.prob[:, None]).T @ hole
        self.green = green_function(n, self.mean, not self.model.conserves_sz)
        half = (1 << (2 * (n // 2))) - 1
        states = np.array(self.space.fock.basis)
        amplitude = np.zeros((half + 1, (1 << (2 * n)) // (half + 1)), dtype=complex)
        amplitude[states & half, states >> (2 * (n // 2))] = self.vec
        schmidt = np.linalg.svd(amplitude[:, np.abs(amplitude).any(axis=0)], compute_uv=False) ** 2
        schmidt = schmidt[schmidt > 1e-15]
        return {
            "site_density": dens,
            "site_sz": self.prob @ sz,
            "spin_zz_matrix": spin_zz,
            "spin_corr_matrix": spin,
            "hole_corr_matrix": holes,
            "hole_corr_connected_matrix": holes - np.outer(1.0 - dens, 1.0 - dens),
            "one_rdm_up": self.green[0::2, 0::2].real,
            "one_rdm_dn": self.green[1::2, 1::2].real,
            "half_cut_entropy": -float(schmidt @ np.log(schmidt)),
        }

    def connected(self, terms: Terms) -> np.ndarray:
        """
        A pair correlation: raw, minus its free-fermion (Wick) value, and minus the Wick value without the spin-flip
        elements of the density matrix, which is wrong in a field `h_x` (finding TT-3). Needs `correlations()` first.
        """
        raw = self.mean(terms).real
        n = np.arange(2 * self.model.n)
        same_spin = self.green * (n[:, None] % 2 == n[None, :] % 2)
        return np.array([raw, raw - wick(self.green, terms), raw - wick(same_spin, terms)])

    def pairs(self, bonds: Sequence[Pair]) -> np.ndarray:
        """The three values of `connected` for `<D+_b D_b'>`: an array `[3, b, b']`."""
        key = tuple((int(i), int(j)) for i, j in bonds)
        if key not in self._pairs:
            out = np.zeros((3, len(key), len(key)))
            for x, b in enumerate(key):
                for y in range(x, len(key)):
                    out[:, x, y] = out[:, y, x] = self.connected(singlet_pair(*b, *key[y]))
            self._pairs[key] = out
        return self._pairs[key]

    def band_pairs(self, rungs: Sequence[Pair]) -> Dict[str, np.ndarray]:
        """
        Pairs in the bonding and antibonding bands of a bilayer, `c_(B/A, r) = (c_(r,0) +- c_(r,1)) / sqrt 2`:
        `sum_(r != r') <P+_(X,r) P_(Y,r')> / N_rungs` with `P_X = c_(X,up) c_(X,dn)`, as in `connected`. That the sum
        leaves out `r = r'` and is divided by the number of rungs is known from the package only.
        """
        out = {}
        for name, left, right in (("BB", 1.0, 1.0), ("AA", -1.0, -1.0), ("BA", 1.0, -1.0)):
            terms: Terms = []
            for r, q in itertools.permutations(rungs, 2):
                for a, b, c, d in itertools.product((0, 1), repeat=4):
                    ops = [(2 * r[b] + 1, True), (2 * r[a], True), (2 * q[c], False), (2 * q[d] + 1, False)]
                    terms.append((0.25 * left ** (a + b) * right ** (c + d) / len(rungs), ops))
            out[name] = self.connected(terms)
        return out


def disjoint(bonds: Sequence[Pair], accept: Callable[[int, int], bool]) -> List[Tuple[int, int]]:
    """Index pairs `x < y` of bonds without a common site that `accept` admits."""
    return [
        (x, y)
        for x in range(len(bonds))
        for y in range(x + 1, len(bonds))
        if len({*bonds[x], *bonds[y]}) == 4 and accept(x, y)
    ]


@dataclasses.dataclass
class PairChannels:
    """Bond lists of the documented pair averages: parallel and perpendicular bonds in one layer, and rungs."""

    bonds: List[Pair]
    rungs: List[Pair]
    parallel: List[Tuple[int, int]]
    perpendicular: List[Tuple[int, int]]
    rung_pairs: List[Tuple[int, int]]
    near_rungs: List[Tuple[int, int]]  # those of `rung_pairs` whose sites are nearest neighbours in the plane

    @staticmethod
    def of(p: Mapping[str, Any]) -> "PairChannels":
        pos, near, _ = lattice_bonds(p)
        bonds = [b for b, axis in near.items() if axis != "z"]
        rungs = [b for b, axis in near.items() if axis == "z"]
        layer = [int(pos[b[0], 2]) for b in bonds]
        low = [int(pos[b[0], 2]) for b in rungs]
        same = disjoint(bonds, lambda x, y: layer[x] == layer[y])
        rung_pairs = disjoint(rungs, lambda x, y: low[x] == low[y])
        return PairChannels(
            bonds,
            rungs,
            [(x, y) for x, y in same if near[bonds[x]] == near[bonds[y]]],
            [(x, y) for x, y in same if near[bonds[x]] != near[bonds[y]]],
            rung_pairs,
            [(x, y) for x, y in rung_pairs if tuple(sorted((rungs[x][0], rungs[y][0]))) in near],
        )


# ----------------------------------------------------------------------------------------------------------
# Exact side: temperature and frequency
# ----------------------------------------------------------------------------------------------------------
THERMO_FIELDS = {
    "u": "internal_energy_per_site_meV",
    "c": "specific_heat_J_per_mol_K",
    "s": "entropy_J_per_mol_K",
    "f": "free_energy_per_site_meV",
    "chi": "chi_spin_zz_emu_per_mol",
    "density": "electron_density_per_site",
    "parallel": "pair_intralayer_parallel_conn",
    "perpendicular": "pair_intralayer_perp_conn",
    "rung": "pair_interlayer_rung_conn",
}


class Thermal:
    """
    Gibbs state `exp(-beta H) / Z` over all levels of `space`. Units: `H` times `scale` meV, `T` in K, extensive
    quantities per site. The chemical potential is part of `H`, so `u` is `<H - mu N> / n`.
    """

    def __init__(self, space: Space, temperature: float, scale: float, g_z: float) -> None:
        self.space, self.n, self.g_z = space, space.model.n, g_z
        self.beta = 1.0 / (ref.KB_MEV_PER_K * temperature)
        self.e = scale * space.e
        self.p = ref.boltzmann(self.e, self.beta)
        self.scalars = ref.thermal_scalars(self.e, self.beta)
        self.sz = np.diag(0.5 * (space.nu - space.nd)).astype(complex)

    def mean(self, terms: Terms) -> complex:
        op = self.space.operator(terms)
        v = self.space.v
        return complex(self.p @ np.einsum("ij,ij->j", v.conj(), op @ v))

    def values(self, channels: PairChannels | None = None) -> Dict[str, float]:
        x, n = self.scalars, self.n
        kubo = ref.kubo_susceptibility((self.e, self.space.v), self.sz, self.sz, self.beta)
        weight = self.p @ (np.abs(self.space.v) ** 2).T
        out = {
            "u": x["U"] / n,
            "c": ref.R_GAS * x["C"] / n,
            "s": ref.R_GAS * x["S"] / n,
            "f": x["F"] / n,
            "chi": ref.CHI_EMU * self.g_z**2 * kubo / n,
            "density": float(weight @ (self.space.nu + self.space.nd)) / n,
        }
        if channels is not None:
            green = green_function(n, self.mean, not self.space.model.conserves_sz)
            for name, bonds, chosen in (
                ("parallel", channels.bonds, channels.parallel),
                ("perpendicular", channels.bonds, channels.perpendicular),
                ("rung", channels.rungs, channels.rung_pairs),
            ):
                terms = [t for x_, y in chosen for t in singlet_pair(*bonds[x_], *bonds[y])]
                total = self.mean(terms).real - wick(green, terms) if terms else 0.0
                out[name] = total / max(1, len(chosen))
        return out

    def random_state_error(self, samples: int, deflated: int = 0) -> Dict[str, Tuple[float, float]]:
        """
        Standard error of `u`, `c` and `chi` from `samples` random real vectors per sector (canonical TPQ), and the
        relative scatter of an estimate of that error from the same samples. To first order in the fluctuation, an
        average moves by `sum_sectors D <r|X|r>` with `X = exp(-beta H) (A - <A>) / Z`, and a uniformly distributed real
        unit vector of dimension `D` gives `var D <r|X|r> = 2 (D Tr X^2 - (Tr X)^2) / (D + 2)`. With `x` the eigenvalues
        of `X` minus their mean, the excess kurtosis of this sum of squared Gaussians is `12 sum x^4 / (sum x^2)^2`, and
        a variance estimated from `n` samples scatters by `sqrt((2 + kurtosis) / n)`, its root by half of that.

        `deflated`: that many of the lowest levels per sector, none of them degenerate, are treated exactly, and the
        random vectors are orthogonal to them.
        """
        u, m = self.scalars["U"], float(self.p @ self.level_sz())
        spread = float(self.p @ (self.level_sz() - m) ** 2)
        shift = {
            "u": self.e - u,
            "c": self.beta**2 * ((self.e - u) ** 2 - self.scalars["C"] / self.beta**2),
            "chi": self.beta * ((self.level_sz() - m) ** 2 - spread),
        }
        unit = {"u": 1.0, "c": ref.R_GAS, "chi": ref.CHI_EMU * self.g_z**2}
        out = {}
        for name, a in shift.items():
            var = square = fourth = 0.0
            for block in np.unique(self.space.level_block):
                idx = np.flatnonzero(self.space.level_block == block)[deflated:]  # lowest energy first
                if not len(idx):
                    continue
                x = (self.p * a)[idx]
                var += 2.0 * (len(x) * float(x @ x) - float(x.sum()) ** 2) / (len(x) + 2)
                square += float(np.sum((x - x.mean()) ** 2))
                fourth += float(np.sum((x - x.mean()) ** 4))
            scatter = 0.5 * math.sqrt((2.0 + 12.0 * fourth / square**2) / samples) if square > 0.0 else 0.0
            out[name] = unit[name] * math.sqrt(max(0.0, var) / samples) / self.n, scatter
        return out

    def level_sz(self) -> np.ndarray:
        return np.real(np.einsum("ij,ij->j", self.space.v.conj(), self.sz @ self.space.v))


class Response:
    """
    Zero-temperature spectra `sum_m |<m|O|0>|^2 2 eta / ((w - w_m)^2 + eta^2)` averaged over the degenerate ground
    states of `(n_up, n_down)`, with `O` from the documentation of `compute_tj_dynamical_response`.
    """

    def __init__(self, model: Model, nu: int, nd: int) -> None:
        near = [(nu, nd), (nu - 1, nd), (nu + 1, nd), (nu, nd - 1), (nu, nd + 1)]
        self.space = Space(model, [s for s in near if min(s) >= 0 and sum(s) <= model.n])
        self.nu, self.nd = nu, nd
        own = self.space.levels(nu, nd)
        self.e0 = float(self.space.e[own[0]])
        self.scale = max(1.0, float(np.abs(self.space.e).max()))
        self.ground = own[self.space.e[own] < self.e0 + 1e-6 * max(1.0, abs(self.e0))]
        others = self.space.e[own[len(self.ground):]]
        self.gap = float(others[0] - self.e0) if len(others) else math.inf
        self._known: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}  # both backends ask for the same

    def _amplitudes(self, op: np.ndarray, removal: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        omega = self.space.e - self.e0
        return (-omega if removal else omega), self.space.v.conj().T @ op @ self.space.v[:, self.ground]

    def amplitudes(
        self, channel: str, q: np.ndarray, pos: np.ndarray, connected: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        key = (channel, connected, q.tobytes(), pos.tobytes())
        if key not in self._known:
            self._known[key] = self._new_amplitudes(channel, q, pos, connected)
        return self._known[key]

    def _new_amplitudes(
        self, channel: str, q: np.ndarray, pos: np.ndarray, connected: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Poles and matrix elements `[final state, ground state]`. `connected` subtracts the ground-state average of the
        local operator. The documentation states that for the charge only; the package does it for `S^z` too, which only
        removes elastic weight in a magnetized ground state.
        """
        n, sp = self.space.model.n, self.space
        phase = np.exp(-1j * pos @ q) / math.sqrt(n)
        if channel in ("spin_z", "charge"):
            local = 0.5 * (sp.occ_up - sp.occ_dn) if channel == "spin_z" else sp.occ_up + sp.occ_dn
            if connected:
                mean = np.mean(np.abs(sp.v[:, self.ground]) ** 2, axis=1) @ local
                local = local - mean
            return self._amplitudes(np.diag(local @ phase))
        poles, rows = [], []
        create = channel.startswith("addition")
        for s in {"up": (0,), "both": (0, 1)}[channel.split("_")[1]]:
            # c_k = n^(-1/2) sum_r exp(-i k r) c_r and its Hermitian conjugate.
            terms: Terms = [
                (np.conj(phase[r]) if create else phase[r], [(2 * r + s, create)]) for r in range(n)
            ]
            w, amp = self._amplitudes(sp.operator(terms), removal=not create)
            poles.append(w)
            rows.append(amp)
        return np.concatenate(poles), np.concatenate(rows)

    def lines(self, channel: str, q: np.ndarray, pos: np.ndarray, connected: bool) -> Tuple[np.ndarray, np.ndarray]:
        """Poles and weights."""
        poles, amp = self.amplitudes(channel, q, pos, connected)
        return poles, np.sum(np.abs(amp) ** 2, axis=1) / len(self.ground)


def broadening(pole: np.ndarray, omega: np.ndarray, eta: float) -> np.ndarray:
    """Matrix `[omega, pole]` of the documented line shape, whose integral over `d omega / (2 pi)` is 1."""
    return 2.0 * eta / ((omega[:, None] - pole[None, :]) ** 2 + eta**2)


def lorentzian(lines: Tuple[np.ndarray, np.ndarray], omega: np.ndarray, eta: float) -> np.ndarray:
    pole, weight = lines
    return broadening(pole, omega, eta) @ weight


def extremes(kernel: np.ndarray, amp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smallest and largest value of `sum_f kernel[:, f] |<f|O|psi>|^2` for a normalized state `psi` of the ground level:
    the range of a spectrum that uses one state of a degenerate level instead of the average.
    """
    values = np.array([np.linalg.eigvalsh(amp.conj().T @ (row[:, None] * amp)) for row in kernel])
    return values[:, 0], values[:, -1]


# ----------------------------------------------------------------------------------------------------------
# Random models
# ----------------------------------------------------------------------------------------------------------
Draw = Tuple[Dict[str, Any], List[str]]


def signed(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi))


def pick(rng: np.random.Generator, index: int, options: Sequence[str], extra: int = 2) -> List[str]:
    """One feature by turns, so that few cases reach all of them, and `extra` others at random."""
    first = options[index % len(options)]
    rest = [o for o in options if o != first]
    return [first, *(str(o) for o in rng.choice(rest, size=min(extra, len(rest)), replace=False))]


def draw_filling(rng: np.random.Generator, n: int) -> Tuple[int, int]:
    """Any `(n_up, n_down)` with at least one electron; half-filled and fully polarized sectors are rare."""
    while True:
        nu, nd = int(rng.integers(0, n + 1)), int(rng.integers(0, n + 1))
        if 1 <= nu + nd <= n and (min(nu, nd) > 0 or rng.random() < 0.3) and (nu + nd < n or rng.random() < 0.5):
            return nu, nd


def add_options(p: Dict[str, Any], tags: Sequence[str], rng: np.random.Generator, n: int) -> None:
    """Values of the optional terms. Every size is at least 0.1, so that a lost term is visible."""
    for name in ("t_prime", "J_prime", "V_intra", "mu", "hz", "hx"):
        if name in tags:
            p[name] = signed(rng, 0.15, 0.7)
    if "alpha_nn" in tags:
        p["alpha_nn"] = float(rng.uniform(0.0, 0.8))
    if "site_potentials" in tags:
        p["site_potentials"] = [float(x) for x in rng.uniform(-0.6, 0.6, n)]
    if "three_site" in tags:
        p["include_three_site"] = True
        if "three_site_scale" in tags:
            p["three_site_scale"] = float(rng.uniform(0.3, 0.8))
        if p.get("J", 1.0) < 0.0 or rng.random() < 0.5:
            p["U_parent"] = float(rng.uniform(3.0, 9.0))


def couplings(rng: np.random.Generator) -> Dict[str, float]:
    return {"t": signed(rng, 0.6, 1.3), "J": float(rng.uniform(0.2, 0.9)) * (1.0 if rng.random() < 0.7 else -1.0)}


CHAIN_OPTIONS = ("t_prime", "three_site", "J_prime", "V_intra", "alpha_nn", "mu", "hz", "site_potentials")


def draw_chain(rng: np.random.Generator, index: int) -> Draw:
    n = (4, 3, 5, 6, 2)[index % 5]
    tags = pick(rng, index, CHAIN_OPTIONS, 3)
    p: Dict[str, Any] = {"lx": n, "ly": 1, "n_layers": 1, "bc_x": ("periodic", "open")[index // 2 % 2], "bc_y": "open"}
    p.update(couplings(rng))
    if index % 4 == 2:
        del p["J"]  # the documented default of the constructor
        tags.append("default_J")
    if "three_site" in tags and rng.random() < 0.5:
        tags.append("three_site_scale")
    add_options(p, tags, rng, n)
    p["n_up"], p["n_down"] = draw_filling(rng, n)
    return p, [*tags, p["bc_x"], "odd" if n % 2 else "even"]


def draw_planar(rng: np.random.Generator, index: int) -> Draw:
    lx, ly = ((2, 2), (3, 2), (2, 3), (1, 4))[index % 4]
    tags = pick(rng, index, CHAIN_OPTIONS, 2)
    p: Dict[str, Any] = {"lx": lx, "ly": ly, "n_layers": 1}
    p["bc_x"], p["bc_y"] = str(rng.choice(["open", "periodic"])), str(rng.choice(["open", "periodic"]))
    p.update(couplings(rng))
    add_options(p, tags, rng, lx * ly)
    if ly == 2:
        tags.append("ladder")
        given = [k for k in ("t_perp", "J_perp", "V_perp") if rng.random() < 0.4]
        for key in given:
            p[key] = 0.0 if rng.random() < 0.25 else signed(rng, 0.2, 1.0)
        tags.append("rungs_given" if given else "rungs_inherited")
        if any(p[key] == 0.0 for key in given):
            tags.append("zero_rung")
    p["n_up"], p["n_down"] = draw_filling(rng, lx * ly)
    return p, [*tags, p["bc_x"], p["bc_y"] + "_y"]


def draw_layered(rng: np.random.Generator, index: int) -> Draw:
    lx, ly, nl = ((2, 1, 2), (2, 1, 3), (3, 1, 2), (1, 2, 3))[index % 4]
    options = ["layer_potentials", "layer_fields", "t_prime", "three_site", "alpha_nn", "hz", "V_intra", "mu"]
    if nl == 3:
        options.insert(index // 4 % 2, "delta_eps_inner")
    tags = pick(rng, index, options, 2)
    p: Dict[str, Any] = {"lx": lx, "ly": ly, "n_layers": nl, "bc_y": "open"}
    p["bc_x"] = str(rng.choice(["open", "periodic"]))
    p.update(couplings(rng))
    for key in ("t_perp", "J_perp", "V_perp"):
        p[key] = signed(rng, 0.2, 1.0)
    add_options(p, tags, rng, lx * ly * nl)
    if "delta_eps_inner" in tags:
        p["delta_eps_inner"] = signed(rng, 0.3, 0.9)
        tags = [t for t in tags if t != "layer_potentials"]
    for key in ("layer_potentials", "layer_fields"):
        if key in tags:
            p[key] = tuple(float(x) for x in rng.uniform(-0.6, 0.6, nl))
    p["n_up"], p["n_down"] = draw_filling(rng, lx * ly * nl)
    return p, [*tags, "bilayer" if nl == 2 else "trilayer", p["bc_x"]]


def draw_graph(rng: np.random.Generator, index: int) -> Draw:
    """Random connected graph with a different coupling on every bond."""
    n = (4, 5, 3)[index % 3]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    path = [(i, i + 1) for i in range(n - 1)]
    more = [pair for pair in pairs if pair not in path]
    tags = pick(rng, index, ("three_site", "mu", "alpha_nn", "derived_exchange", "site_potentials", "hz"), 2)
    hop_pairs = path + [more[k] for k in rng.permutation(len(more))[: 1 + index % 2]]
    p: Dict[str, Any] = {"n": n, "hop_bonds": [(i, j, signed(rng, 0.4, 1.2)) for i, j in hop_pairs]}
    add_options(p, tags, rng, n)
    if "derived_exchange" in tags or "three_site" in tags:
        p["U_parent"] = float(rng.uniform(3.0, 9.0))
    if "derived_exchange" not in tags:
        some = rng.permutation(len(pairs))[: n]
        p["exchange_bonds"] = [(*pairs[k], signed(rng, 0.2, 0.9)) for k in some]
    if rng.random() < 0.6:
        p["density_bonds"] = [(*pairs[k], signed(rng, 0.2, 0.7)) for k in rng.permutation(len(pairs))[:2]]
        tags.append("density_bonds")
    if rng.random() < 0.5:
        p["site_positions"] = [tuple(float(x) for x in rng.uniform(0.0, 3.0, 3)) for _ in range(n)]
        tags.append("site_positions")
    p["n_up"], p["n_down"] = draw_filling(rng, n)
    return p, [*tags, "graph"]


def draw_transverse(rng: np.random.Generator, index: int) -> Draw:
    """Models with `h_x`: only the electron number is conserved."""
    base = (draw_chain, draw_layered, draw_graph)[index % 3]
    p, tags = base(rng, 0)
    n = p.get("n") or p["lx"] * p["ly"] * p["n_layers"]
    p["hx"] = signed(rng, 0.2, 0.8)
    if index % 2 == 0:
        p["hz"] = signed(rng, 0.2, 0.6)
    ne = n if index % 4 == 3 else int(rng.integers(2, n))  # half filling is a pure spin model; pairs need holes
    p["n_up"], p["n_down"] = (ne + 1) // 2, ne // 2
    return p, [*tags, "hx"]


def draw_large(rng: np.random.Generator, index: int) -> Draw:
    """
    Sectors of 210, 252 and 168 states. The package diagonalizes sectors of at most 64 states densely, so without these
    cases its Lanczos solvers and the C++ matrix-vector product would never run. The site potentials make the ground
    state unique. The chain has a spin gap, the torus all wrapped diagonals, the bilayer rungs at several distances.
    """
    lx, ly, nl = ((7, 1, 1), (3, 3, 1), (4, 1, 2))[index % 3]
    options = ["t_prime", "V_intra", "J_prime", "alpha_nn"] + (["hz", "mu"] if index % 3 else [])
    if ly == 1:  # on the torus the many three-site terms cost minutes in pure Python
        options.insert(1, "three_site")
    tags = pick(rng, index // 3, options, 2)
    p: Dict[str, Any] = {"lx": lx, "ly": ly, "n_layers": nl, "bc_x": ("periodic", "open")[index // 3 % 2]}
    p["bc_y"] = "periodic" if ly > 1 else "open"
    p.update(couplings(rng))
    if nl == 2:
        p.update({key: signed(rng, 0.2, 1.0) for key in ("t_perp", "J_perp", "V_perp")})
    add_options(p, [*tags, "site_potentials"], rng, lx * ly * nl)
    p["n_up"], p["n_down"] = (2, 2) if index % 3 == 0 else (2, 1)
    return p, [*tags, "large", p["bc_x"]]


def draw_complete(rng: np.random.Generator, index: int) -> Draw:
    """Every pair of sites has a hopping, an exchange and a density coupling, and every other term is switched on."""
    n = (4, 5)[index % 2]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    p: Dict[str, Any] = {"n": n, "n_up": 1, "n_down": 1}
    for name, lo, hi in (("hop_bonds", 0.4, 1.2), ("exchange_bonds", 0.2, 0.9), ("density_bonds", 0.2, 0.7)):
        p[name] = [(i, j, signed(rng, lo, hi)) for i, j in pairs]
    add_options(p, ["three_site", "three_site_scale", "alpha_nn", "mu", "hz", "hx", "site_potentials"], rng, n)
    p["U_parent"] = float(rng.uniform(3.0, 9.0))
    return p, ["complete"]


def draw_column(rng: np.random.Generator, index: int) -> Draw:
    """Small multilayers with a different potential and a different field on each layer."""
    lx, nl = ((2, 2), (1, 3))[index % 2]
    tags = pick(rng, index, ("three_site", "alpha_nn", "mu", "hz"), 1)
    p: Dict[str, Any] = {"lx": lx, "ly": 1, "n_layers": nl, "bc_x": "open", "bc_y": "open", **couplings(rng)}
    p.update({key: signed(rng, 0.2, 1.0) for key in ("t_perp", "J_perp", "V_perp")})
    add_options(p, tags, rng, lx * nl)
    p["layer_fields"] = tuple(signed(rng, 0.2, 0.7) for _ in range(nl))
    if index % 4 == 1:
        p["delta_eps_inner"] = signed(rng, 0.3, 0.9)
    else:
        p["layer_potentials"] = tuple(signed(rng, 0.2, 0.7) for _ in range(nl))
    p["n_up"], p["n_down"] = 1, 1
    return p, [*tags, "layer_fields", "column"]


def tj_model(p: Mapping[str, Any]) -> eq.TJLatticeModel:
    """The package model. A graph with `mu` needs the constructor; the graph helper has no `mu`."""
    q = dict(p)
    if "n" not in q:
        return eq.TJLatticeModel(**q)
    if "mu" in q:
        exchange = q.pop("exchange_bonds", None)
        if exchange is None:
            exchange = [(i, j, 4.0 * t * t / q["U_parent"]) for i, j, t in q["hop_bonds"]]
        return eq.TJLatticeModel(
            custom_hop_bonds=q.pop("hop_bonds"),
            custom_exchange_bonds=exchange,
            custom_density_bonds=q.pop("density_bonds", None),
            n_sites_override=q.pop("n"),
            **q,
        )
    return eq.TJLatticeModel.from_custom_graph(q.pop("n"), q.pop("hop_bonds"), q.pop("exchange_bonds", None), **q)


def spec_arguments(p: Mapping[str, Any]) -> Dict[str, Any]:
    """`SpinModelSpec` arguments of the same model. On-site potentials go to the documented metadata entry."""
    q = {k: v for k, v in p.items() if k not in ("lx", "ly", "site_potentials", "n", "hop_bonds")}
    if "n" in p:
        q["n_sites"] = p["n"]
        q["custom_hoppings"] = p["hop_bonds"]
        bonds = [tuple(b) for b in q.pop("exchange_bonds", None) or ()]
        q["custom_bonds"] = bonds + [
            {"kind": "density", "u": i, "v": j, "V": v} for i, j, v in q.pop("density_bonds", ())
        ]
    else:
        q["l1"], q["l2"] = p["lx"], p["ly"]
    if "site_potentials" in p:
        q["metadata"] = {"onsite_potentials": list(p["site_potentials"])}
    return {"family": "tj_lattice", **q}


# ----------------------------------------------------------------------------------------------------------
# Comparisons: ground state
# ----------------------------------------------------------------------------------------------------------
#: Sector ED: Lanczos stops at a residual of 1e-11, so energies are exact to rounding.
ED_RTOL = 1e-9
#: Two-site DMRG with the exact bond dimension: the energy error is the square of the state error.
DMRG_RTOL = 1e-8
#: Correlations are not compared if the ground state is degenerate or the gap is below this (in units of the couplings).
MIN_GAP = 0.02
#: Correlations from sector ED: the residual over the smallest gap is 5e-10. `run_experiment` rounds densities to eight
#: decimals (an error of 5e-9).
ED_STATE_TOL = 1e-8
#: Correlations from DMRG: density-matrix weights below 1e-15 are dropped, an amplitude of 3e-8 on each of a few bonds.
DMRG_STATE_TOL = 1e-6
#: `run_experiment` rounds energies to ten decimals.
ROUNDING = 1e-9


def close(got: Any, want: Any, tol: float) -> bool:
    """True if `got` has the shape of `want` and agrees with it. Only used to recognize the value of a known defect."""
    try:
        g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.all(np.abs(g - w) <= tol))


class Reference:
    """Exact ground state of the case and what the documentation of `exact_sector_ed` defines on it."""

    def __init__(self, p: Mapping[str, Any]) -> None:
        self.p, self.model = p, model_of(p)
        nu, nd = p["n_up"], p["n_down"]
        n = self.model.n
        sectors = [(nu, nd), (nu + 1, nd - 1)] if nd else [(nu, nd)]
        self.space = Space(self.model, sectors if self.model.conserves_sz else all_sectors(n, nu + nd))
        self.ground = Ground(self.space, nu, nd)
        self.scale = max(1.0, float(np.abs(self.space.e).max()))
        self.unique = self.ground.gap > MIN_GAP
        self.spin_gap: float | None = None  # E_0(n_up + 1, n_down - 1) - E_0, documented for S^z = 0 without a field
        if self.model.conserves_sz and nu == nd and not np.any(self.model.field):
            self.spin_gap = float(self.space.e[self.space.levels(nu + 1, nd - 1)[0]]) - self.ground.energy
        self.corr = self.ground.correlations() if self.unique else {}
        self._bands: Dict[str, np.ndarray] = {}

    def bands(self, rungs: Sequence[Pair]) -> Dict[str, np.ndarray]:
        self._bands = self._bands or self.ground.band_pairs(rungs)
        return self._bands


GROUND: Dict[Tuple[str, int], Reference] = {}


def reference(case: h.Case) -> Reference:
    key = (case.generator, case.index)
    if key not in GROUND:
        GROUND[key] = Reference(case.params)
    return GROUND[key]


def compare_scalars(
    led: h.Ledger, case: h.Case, route: str, res: Mapping[str, Any], tol: float, with_gaps: bool
) -> None:
    """Energy and, for `with_gaps` (all exact solvers), the gaps, which must be there whenever they are defined."""
    r, p = reference(case), case.params
    n = r.model.n
    without_mu = r.ground.energy + p.get("mu", 0.0) * (p["n_up"] + p["n_down"])
    graph_mu = "n" in p and "mu" in p
    lost = case.tagged("lost_mu") if graph_mu and close(res["energy"], without_mu, tol * r.scale) else case
    led.compare(lost, route, "energy", res["energy"], r.ground.energy, tol * r.scale)
    led.compare(lost, route, "energy_per_site", res["energy_per_site"], r.ground.energy / n, tol * r.scale)
    if not with_gaps:
        return
    intra = r.ground.gap if math.isfinite(r.ground.gap) else None  # `None`: the sector has a single state
    # Documented: `gap` is the spin gap where that is defined and the gap inside the sector otherwise.
    wanted = {"intra_sector_gap": intra, "spin_gap": r.spin_gap, "gap": intra if r.spin_gap is None else r.spin_gap}
    for name, want in wanted.items():
        if want is not None:
            led.compare(case, route, name, res.get(name), want, 2 * tol * r.scale)
        else:
            led.compare(case, route, f"no {name}", float(res.get(name) is not None), 0.0, 0.0)


def compare_pair(
    led: h.Ledger, case: h.Case, route: str, name: str, got: Any, values: Sequence[np.ndarray], tol: float
) -> None:
    """`values` from `Ground.connected`. The tag marks exactly the wrong Wick value of finding TT-3."""
    _, want, without_spin_flip = values
    if not close(got, want, tol) and close(got, without_spin_flip, tol):
        case = case.tagged("no_spin_flip")
    led.compare(case, route, name, got, want, tol)


def compare_state(
    led: h.Ledger, case: h.Case, route: str, res: Mapping[str, Any], tol: float, matrices: bool
) -> None:
    """
    Densities, correlation matrices, entropy and pair averages of a unique ground state: numbers of order 1. The solvers
    themselves must return all of them; `run_experiment` leaves the matrices out (`matrices=False`).
    """
    r = reference(case)
    if not r.unique:
        return
    for name, want in r.corr.items():
        if matrices or name in ("site_density", "site_sz", "half_cut_entropy"):
            led.compare(case, route, name, res.get(name), want, tol)
    if "n" in case.params:
        return  # bond directions and layers are not defined on a graph
    channels = PairChannels.of(case.params)
    pos, near, _ = lattice_bonds(case.params)
    parity = (-1.0) ** pos.sum(axis=1)
    spin = r.corr["spin_corr_matrix"]
    led.compare(
        case, route, "staggered_afm", res["staggered_afm_structure_factor"], parity @ spin @ parity / len(pos), 9 * tol
    )
    for name, matrix in (("spin_corr", spin), ("hole_corr_conn", r.corr["hole_corr_connected_matrix"])):
        for label, bonds in (("intralayer_nn", channels.bonds), ("interlayer_rung", channels.rungs)):
            if bonds:
                mean = float(np.mean([matrix[b] for b in bonds]))
                led.compare(case, route, f"mean_{name}", res[f"mean_{label}_{name}"], mean, tol)
    layers = np.array([r.corr["site_density"][pos[:, 2] == k].mean() for k in range(case.params["n_layers"])])
    led.compare(case, route, "layer_densities", res["layer_densities"], layers, tol)
    if len(layers) == 3:
        outer = 0.5 * (layers[0] + layers[2])
        led.compare(case, route, "self_doping", res["self_doping_op_minus_ip"], outer - layers[1], 2 * tol)
        led.compare(case, route, "mirror_asymmetry", res["mirror_asymmetry_abs"], abs(layers[0] - layers[2]), 2 * tol)
        # The package computes these two apart from `layer_densities`.
        for name, want in (("outer_layer_density", outer), ("inner_layer_density", layers[1])):
            led.compare(case, route, name, res[name], want, tol)

    def mean_pair(values: np.ndarray, chosen: Sequence[Tuple[int, int]]) -> np.ndarray:
        return np.array([np.mean([v[x, y] for x, y in chosen]) if chosen else 0.0 for v in values])

    bonds, rungs = r.ground.pairs(channels.bonds), r.ground.pairs(channels.rungs)
    for name, values, chosen in (
        ("pair_intralayer_parallel_disjoint_mean", bonds, channels.parallel),
        ("pair_intralayer_perp_disjoint_mean", bonds, channels.perpendicular),
        ("pair_intralayer_disjoint_mean", bonds, channels.parallel + channels.perpendicular),
        ("pair_interlayer_nonlocal_all_mean", rungs, channels.rung_pairs),
        ("pair_interlayer_nonlocal_nn_mean", rungs, channels.near_rungs or channels.rung_pairs),
    ):
        compare_pair(led, case, route, name, res.get(name), mean_pair(values, chosen), tol)
    if case.params["n_layers"] == 2 and len(channels.rungs) > 1:
        for name, pair in r.bands(channels.rungs).items():
            compare_pair(led, case, route, f"pair_{name}", res.get(f"pair_interband_{name}_conn"), pair, 9 * tol)
    if matrices and channels.rungs:
        led.compare(case, route, "raw_pair_rung", res.get("pair_interlayer_rung_matrix_raw"), rungs[0], tol)
        compare_pair(led, case, route, "pair_rung_conn", res.get("pair_interlayer_rung_matrix_conn"), rungs, tol)


def compare_bond_pairs(
    led: h.Ledger, case: h.Case, route: str, res: Mapping[str, Any], bonds: Sequence[Pair], tol: float
) -> None:
    """Every element of the pair matrices, in the package's own order of the in-plane bonds."""
    r = reference(case)
    if r.unique and len(bonds):
        values = r.ground.pairs(bonds)
        led.compare(case, route, "raw_pair_bond", res.get("pair_intralayer_bond_matrix_raw"), values[0], tol)
        compare_pair(led, case, route, "pair_bond_conn", res.get("pair_intralayer_bond_matrix_conn"), values, tol)


def check_mpo(led: h.Ledger, case: h.Case) -> None:
    """
    The full 3^N spectrum, all sectors and all field directions, of the operators that DMRG and purification use. For
    purification the package multiplies by the energy unit, renumbers the sites and adds a field `-mu_B B.(g S)`.
    """
    exact = model_of(case.params)
    model = led.run(case, "build", lambda: tj_model(case.params))
    if model is None:
        return
    rng = np.random.default_rng([h.BASE_SEED, case.index, 313])
    unit, g, field = float(rng.uniform(2.0, 30.0)), float(rng.uniform(1.5, 2.5)), rng.uniform(3.0, 9.0, 3)
    tilted = dataclasses.replace(exact, field=exact.field + g * ref.MU_B_MEV_PER_T * field * (1.0 / unit))
    makers = {
        "mpo/dmrg": (1.0, exact, lambda: model.build_mpo(penalty_weight=0.0)),
        "mpo/purification": (
            unit,
            tilted,
            lambda: model.to_extracted_purification_hamiltonian(
                energy_scale_meV=unit,
                g_tensor_override=g * np.eye(3),
                extra_field_cubic_T=tuple(field),
                optimize_1d_ordering="rcm",
            ).mpo_meV,
        ),
    }
    for route, (scale, hamiltonian, make) in makers.items():
        want = scale * np.sort(Space(hamiltonian, all_sectors(exact.n)).e)
        dense = led.run(case, route, lambda: make().to_dense_matrix())
        if dense is not None:
            tol = ED_RTOL * max(scale, float(np.abs(want).max()))
            led.compare(case, route, "hermitian", dense, np.conj(np.transpose(dense)), tol)
            led.compare(case, route, "spectrum", np.linalg.eigvalsh(dense), want, tol)


def check_ground_state(led: h.Ledger, case: h.Case) -> None:
    p = case.params
    r = reference(case)
    model = led.run(case, "build", lambda: tj_model(p))
    if model is None:
        return
    if r.model.n <= 4:
        check_mpo(led, case)
    for use_cpp in h.BACKENDS:
        if h.HAS_CPP and not use_cpp and "large" in case.features and case.index > 0:
            continue  # seconds per model; the run without the C++ extension has them all
        backend = h.backend_name(use_cpp)
        route = f"sector_ed/{backend}"
        res = led.run(case, route, lambda: model.exact_sector_ed(use_cpp=use_cpp))
        if res is not None:
            compare_scalars(led, case, route, res, ED_RTOL, True)
            compare_state(led, case, route, res, ED_STATE_TOL, True)
            compare_bond_pairs(led, case, route, res, [b[:2] for b in model.intralayer_nn_bonds()], ED_STATE_TOL)


def tensor_backends(case: h.Case, cheap: bool) -> Tuple[bool, ...]:
    """
    Backends for the tensor-network routes. Pure Python needs seconds per model where C++ needs a tenth: next to the C++
    extension it runs on one model in four, and larger models (not `cheap`) never.
    """
    python = cheap and (case.index % 4 == 0 if h.HAS_CPP else case.index % 2 == 0)
    return tuple(b for b in h.BACKENDS if b or python)


def check_dmrg(led: h.Ledger, case: h.Case) -> None:
    n = reference(case).model.n
    chi = 3 ** (n // 2)  # exact Schmidt rank of the half cut
    cheap = n <= 4 and (case.generator in ("chain", "transverse") or (not h.HAS_CPP and case.generator == "graph"))
    for use_cpp in tensor_backends(case, cheap):
        backend = h.backend_name(use_cpp)
        route = f"dmrg/{backend}"
        model = tj_model(case.params)
        sweeps = 12 if use_cpp else 6  # with the exact bond dimension four sweeps reach rounding errors
        res = led.run(
            case,
            route,
            lambda: model.run_dmrg(chi_max=chi, n_sweeps=sweeps, n_trials=2, seed=case.index, use_cpp=use_cpp),
        )
        if res is not None:
            compare_scalars(led, case, route, res, DMRG_RTOL, False)
            compare_state(led, case, route, res, DMRG_STATE_TOL, True)
            compare_bond_pairs(led, case, route, res, [b[:2] for b in model.intralayer_nn_bonds()], DMRG_STATE_TOL)


def check_run_experiment(led: h.Ledger, case: h.Case) -> None:
    """The same models through `SpinModelSpec` and `run_experiment`."""
    r = reference(case)
    spec = led.run(case, "spec", lambda: eq.SpinModelSpec(**spec_arguments(case.params)))
    if spec is None:
        return
    large = "large" in case.features  # the pure-Python Lanczos solver is slow, and `sector_ed` has tested it
    for use_cpp in h.BACKENDS if r.model.conserves_sz and not large else (h.HAS_CPP,):
        solvers = ["ed"] if large else ["ed", "auto"]  # `auto` must choose DMRG for a field along x
        if r.model.conserves_sz and case.index % 2 == 0 and r.model.n <= (5 if use_cpp else 3):
            solvers.append("mps")
        for solver in solvers:
            route = f"run_experiment/{solver}/{h.backend_name(use_cpp)}"
            chi = 3 ** (r.model.n // 2)
            res = led.run(
                case,
                route,
                lambda: eq.run_experiment(
                    spec, solver=solver, chi_max=chi, n_sweeps=12 if use_cpp else 6, use_cpp=use_cpp, seed=case.index
                ),
            )
            if res is not None:
                exact = solver != "mps" and r.model.conserves_sz
                obs = res["observables"]
                compare_scalars(led, case, route, obs, ROUNDING if exact else DMRG_RTOL, exact)
                compare_state(led, case, route, obs, ED_STATE_TOL if exact else DMRG_STATE_TOL, False)


# ----------------------------------------------------------------------------------------------------------
# Comparisons: copies of a model, inputs of a spec, pair binding
# ----------------------------------------------------------------------------------------------------------
def solved(model: Any) -> np.ndarray:
    """
    What identifies a copied model: its ground energy from the sector ED, or, with a field along x, all 3^N levels of
    its MPO. `check_ground_state` and `check_mpo` test both by themselves.
    """
    m = model.to_tj_model() if hasattr(model, "to_tj_model") else model
    if m.u1_conserved:
        return np.array([m.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=False)["energy"]])
    return np.linalg.eigvalsh(m.build_mpo(penalty_weight=0.0).to_dense_matrix())


LEVELS: Dict[str, np.ndarray] = {}


def exact_levels(p: Mapping[str, Any]) -> np.ndarray:
    """The exact value of `solved` for the model `p`. Remembered: many copies are the same model."""
    key = json.dumps(p, sort_keys=True)
    if key not in LEVELS:
        model = model_of(p)
        if model.conserves_sz:
            space = Space(model, [(p["n_up"], p["n_down"])])
            LEVELS[key] = np.array([space.e.min()])
        else:
            LEVELS[key] = np.sort(Space(model, all_sectors(model.n)).e)
    return LEVELS[key]


Losses = Dict[str, Dict[str, Any]]


def losses(p: Mapping[str, Any], origin: str) -> Losses:
    """
    What the declared defects do to a copy of the model `p` that starts from `to_spec()` or from a `spec` of the
    constructor: a tag and the parameters that the copy has instead.
    """
    out: Losses = {}
    if origin == "to_spec" and np.any(p.get("layer_fields") or 0.0):
        out["lost_layer_fields"] = {"layer_fields": None}
    if "n" in p:
        if p.get("mu"):
            out["lost_mu"] = {"mu": 0.0}
        return out
    if origin != "to_spec" and "J" not in p:
        out["lost_J"] = {"J": 0.0}
    # A rebuilt spec still knows that `t_perp` is unset, `to_spec()` does not.
    rungs = ("t_perp", "J_perp", "V_perp") if origin == "to_spec" else ("J_perp", "V_perp")
    if p["n_layers"] == 1 and p["ly"] == 2 and any(p.get(name) is None for name in rungs):
        out["lost_rungs"] = {name: p.get(name) or 0.0 for name in rungs}
    return out


def blame(case: h.Case, got: Any, p: Mapping[str, Any], lost: Losses, tol: float) -> h.Case:
    """
    Tags a wrong copy of the model `p` with the smallest set of `lost` items that explains `got`: the exact value of the
    model without them. A result that no combination explains gets no tag, and no known defect excuses it.
    """
    if got is None or close(got, exact_levels(p), tol):
        return case
    for size in range(1, len(lost) + 1):
        for names in itertools.combinations(lost, size):
            wrong = dict(p)
            for name in names:
                wrong.update(lost[name])
            if close(got, exact_levels(wrong), tol):
                return case.tagged(*names)
    return case


def check_round_trips(led: h.Ledger, case: h.Case) -> None:
    """
    A copy must have the energy of the original, and `with_param(name, value)` that of the model in which only `name`
    has the new value. Both are tried on a spec from `to_spec()` and on a spec from the constructor.
    """
    p = case.params
    want = exact_levels(p)
    model = tj_model(p)
    specs = {"to_spec": led.run(case, "to_spec", model.to_spec)}
    if "layer_fields" not in p:  # a spec has no such field
        specs["spec"] = eq.SpinModelSpec(**spec_arguments(p))
    changes = {}
    for name, value in new_values(case).items():
        q = {**p, name: value}
        if name == "n_holes":
            ne = model_of(p).n - int(value)
            q.pop("n_holes")
            q["n_up"], q["n_down"] = (ne + 1) // 2, ne // 2
        if name == "delta_eps_inner":
            q.pop("layer_potentials", None)
        changes[name] = value, q
    for origin, spec in specs.items():
        if spec is None:
            continue
        copies: Dict[str, Callable[[], Any]] = {
            "same": lambda: spec,
            "dict": lambda: eq.SpinModelSpec.from_dict(spec.to_dict()),
            "json": lambda: eq.SpinModelSpec.from_dict(json.loads(json.dumps(spec.to_dict()))),
            "replace": lambda: dataclasses.replace(spec),
        }
        tol = ED_RTOL * max(1.0, float(np.abs(want).max()))
        for name, make in copies.items():
            route = f"round_trip/{origin}/{name}"
            got = led.run(case, route, lambda: solved(make()))
            if got is not None:
                led.compare(blame(case, got, p, losses(p, origin), tol), route, "energy", got, want, tol)
            if "site_positions" in p:  # no energy depends on them, but the momentum-dependent spectra do
                led.compare(case, route, "positions", make().to_tj_model().positions, p["site_positions"], 1e-12)
        for name, (value, q) in changes.items():
            route = f"with_param/{origin}/{name}"
            changed = exact_levels(q)
            tol = ED_RTOL * max(1.0, float(np.abs(want).max()), float(np.abs(changed).max()))
            got = led.run(case, route, lambda: solved(spec.with_param(name, value)))
            if got is None:
                continue
            lost = losses(q, origin)
            if origin == "to_spec" and name in ("alpha_nn", "three_site_scale", "U_parent"):
                lost["old_value"] = {name: p.get(name, 1.0)}
            if origin == "to_spec" and name == "n_holes":
                lost["old_value"] = {"n_up": p["n_up"], "n_down": p["n_down"]}
            led.compare(blame(case, got, q, lost, tol), route, "energy", got, changed, tol)


def new_values(case: h.Case) -> Dict[str, float]:
    """New values, far from the old ones, for the parameters that exist in the model of this case."""
    p = case.params
    rng = np.random.default_rng([h.BASE_SEED, case.index, len(case.generator)])
    names = ["mu", "hz", "alpha_nn", *(["hx"] if "hx" in p else ["n_holes"])]
    if p.get("include_three_site"):
        names += ["three_site_scale"] + (["U_parent"] if "U_parent" in p else [])
    if "n" not in p:
        names += ["t", "J", "t_prime", "J_prime", "V_intra"]
        if any(p.get(k) is not None for k in ("t_perp", "J_perp", "V_perp")):
            names += ["t_perp", "J_perp", "V_perp"]
        if p["n_layers"] == 3:
            names.append("delta_eps_inner")
    out = {}
    for name in names:
        lo, hi = {"U_parent": (12.0, 15.0), "three_site_scale": (1.3, 1.7), "J": (1.0, 1.4)}.get(name, (0.75, 1.4))
        out[name] = float(rng.uniform(lo, hi))
    if "n_holes" in out:
        n = p.get("n") or p["lx"] * p["ly"] * p["n_layers"]
        holes = n - p["n_up"] - p["n_down"]
        out["n_holes"] = float(holes + 1 if holes + 1 < n else holes - 1)
    return out


def draw_spec_input(rng: np.random.Generator, index: int) -> Draw:
    """One documented input of `SpinModelSpec` that a t-J chain or ladder may forget."""
    tags = ("g_factor", "mu_b", "vacancy", "dm", "hy", "V", "U_only", "n_elec", "n_holes", "dm_chain", "boundary")
    tags += ("impurity",)
    tag = tags[index % len(tags)]
    n = 4
    p: Dict[str, Any] = {"lx": n, "ly": 1, "n_layers": 1, "bc_x": "periodic", "bc_y": "open", **couplings(rng)}
    p["n_up"], p["n_down"] = 2, 1
    if tag in ("g_factor", "mu_b"):
        p["hz"] = signed(rng, 0.3, 0.7)
    if tag == "g_factor":
        p["g"] = float(rng.uniform(1.5, 2.5))
    if tag == "mu_b":
        p["mu_b"] = float(rng.uniform(0.4, 0.8))
    if tag == "vacancy":
        p["vacancy"] = int(rng.integers(0, n))
        p["n_up"], p["n_down"] = 1, 1
    if tag == "dm":
        p["dm"] = (0.0, 0.0, signed(rng, 0.4, 0.9))
    if tag == "dm_chain":
        p["dm"] = tuple(signed(rng, 0.3, 0.7) for _ in range(3))
    if tag == "hy":
        p["hy"] = signed(rng, 0.3, 0.7)
    if tag == "impurity":
        p["impurity"] = (int(rng.integers(0, n)), signed(rng, 0.4, 0.9))
    if tag == "V":
        p["V_intra"] = signed(rng, 0.3, 0.7)
    if tag == "U_only":
        p["U"] = float(rng.uniform(5.0, 9.0))
    if tag == "boundary":  # the preset is documented as periodic in both directions
        p.update({"lx": 2, "ly": 3, "bc_y": "periodic"})
    return p, [tag]


def check_spec_input(led: h.Ledger, case: h.Case) -> None:
    """
    The spec documents the field as `-mu_B B.(g S)`, vacancies as removed sites, `Dm` as `D.(S_i x S_j)` on the bonds of
    the exchange (here from site `x` to `x + 1`; the opposite sign has the same spectrum on this mirror-symmetric ring),
    `V_imp` as a potential on `impurity_site`, `V` as a name of the density coupling, and `U` alone as `J = 4 t^2 / U`.
    """
    p = dict(case.params)
    extra = ("g", "mu_b", "vacancy", "dm", "hy", "U", "impurity")
    q = {k: v for k, v in p.items() if k not in extra}
    sector = (p["n_up"], p["n_down"])

    def lowest(q: Mapping[str, Any], p: Mapping[str, Any]) -> float:
        """Ground energy of the model `q` with the inputs `extra` that `p` has."""
        exact = model_of(q)
        exact.field[:, 1] = p.get("hy", 0.0)
        exact.field *= p.get("g", 1.0) * p.get("mu_b", 1.0)
        if "vacancy" in p:
            exact.vacant = (p["vacancy"],)
        if "impurity" in p:
            exact.eps[p["impurity"][0]] += p["impurity"][1]
        if "dm" in p:
            exact.dm = {(x, (x + 1) % exact.n): np.array(p["dm"]) for x in range(exact.n)}
        return float(Space(exact, [sector] if exact.conserves_sz else all_sectors(exact.n, sum(sector))).e.min())

    want = lowest({**q, "J": 4.0 * p["t"] ** 2 / p["U"]} if "U" in p else q, p)
    # The values that the declared defects predict: the input has no effect, or `bc_y` is open, or J is 0.4.
    defects = {
        "ignored": lowest({**q, "J": 0.4} if "U" in p else q, {}),
        "cylinder": lowest({**q, "bc_y": "open"}, p),
    }
    args = spec_arguments({k: v for k, v in q.items() if k != "V_intra"})
    if "g" in p:
        args["g_ab"] = args["g_c"] = p["g"]
    if "mu_b" in p:
        args["mu_b"] = p["mu_b"]
    if "vacancy" in p:
        args["vacancy_sites"] = (p["vacancy"],)
    if "impurity" in p:
        args["impurity_site"], args["V_imp"] = p["impurity"]
    if "dm" in p:
        args["Dm"] = p["dm"]
    if "hy" in p:
        args["B_cubic"] = (0.0, p["hy"], 0.0)
    if "V_intra" in p:
        args["V"] = p["V_intra"]
    if "U" in p:
        del args["J"]
        args["U"] = p["U"]
    if "n_elec" in case.features or "n_holes" in case.features:  # the lowest |S^z| is documented for both
        del args["n_up"], args["n_down"]
        args.update({"n_elec": 3} if "n_elec" in case.features else {"n_holes": 1})
    if "boundary" in case.features:
        del args["bc_x"], args["bc_y"]
        args["boundary"] = "periodic"
    tol = DMRG_RTOL * max(1.0, abs(want))
    makers = {"constructor": lambda: eq.SpinModelSpec(**args), "dict": lambda: eq.SpinModelSpec.from_dict(args)}
    for name, make in makers.items():
        small = p["lx"] * p["ly"] == 4
        for solver in ("ed", "mps") if small and (h.HAS_CPP or case.index % 5 == 0) else ("ed",):
            route = f"spec_input/{name}/{solver}"
            options = {"solver": solver, "chi_max": 9, "n_sweeps": 12 if h.HAS_CPP else 6, "use_cpp": h.HAS_CPP}
            res = led.run(case, route, lambda: eq.run_experiment(make(), **options))
            if res is not None:
                got = res["observables"]["energy"]
                tags = [tag for tag, value in defects.items() if not close(got, want, tol) and close(got, value, tol)]
                led.compare(case.tagged(*tags), route, "energy", got, want, tol)


def check_pair_binding(led: h.Ledger, case: h.Case) -> None:
    """`E_0(N - h)` for h = 0, 1, 2 holes: the lowest energy with that many electrons, whatever its `S^z`."""
    model = model_of(case.params)
    n = model.n
    exact = {ne: float(Space(model, all_sectors(n, ne)).e.min()) for ne in (n, n - 1, n - 2)}
    e0, e1, e2 = exact[n], exact[n - 1], exact[n - 2]
    scale = max(1.0, *(abs(e) for e in exact.values()))
    # The values that the declared defects predict: the lowest level with minimal |S^z|, and an energy without -mu N.
    lowest = np.array(list(exact.values()))
    if model.conserves_sz:
        lowest = np.array([float(Space(model, [((ne + 1) // 2, ne // 2)]).e.min()) for ne in exact])
    number = case.params.get("mu", 0.0) * np.array(list(exact))
    defects = {("minimal_sz",): (lowest, 0.0), ("lost_mu",): (np.array([e0, e1, e2]), number)}
    defects["minimal_sz", "lost_mu"] = lowest, number
    package = tj_model(case.params)
    for use_cpp in h.BACKENDS if model.conserves_sz else (h.HAS_CPP,):
        solvers = ["mps"] if not model.conserves_sz else ["ed", "auto"] + (["mps"] if use_cpp and n <= 4 else [])
        for solver in solvers:
            route = f"pair_binding/{solver}/{h.backend_name(use_cpp)}"
            res = led.run(
                case,
                route,
                lambda: eq.compute_tj_pair_binding(
                    package, solver=solver, chi_max=3 ** (n // 2), n_sweeps=12 if use_cpp else 6, use_cpp=use_cpp
                ),
            )
            if res is None:
                continue
            tol = (DMRG_RTOL if solver == "mps" else ED_RTOL) * scale
            got = [res["energy_0_holes"], res["energy_1_hole"], res["energy_2_holes"]]
            wrong = case
            if not close(got, [e0, e1, e2], tol):
                wrong = case.tagged(*next((t for t, (e, mu_n) in defects.items() if close(got, e + mu_n, tol)), ()))
            led.compare(wrong, route, "hole_energies", got, [e0, e1, e2], tol)
            binding = res["pair_binding_energy"]
            # Whatever the three energies are, the result must be their documented combination.
            led.compare(case, route, "combination", binding, got[2] + got[0] - 2.0 * got[1], 1e-12 * scale)
            led.compare(wrong, route, "pair_binding_energy", binding, e2 + e0 - 2.0 * e1, 4 * tol)


# ----------------------------------------------------------------------------------------------------------
# Comparisons: spectra at zero temperature
# ----------------------------------------------------------------------------------------------------------
def compare_spectra(
    led: h.Ledger,
    case: h.Case,
    route: str,
    res: Mapping[str, Any],
    r: Response,
    channel: str,
    keys: Tuple[str, str],
    momenta: np.ndarray,
    pos: np.ndarray,
    omega: np.ndarray,
    eta: float,
) -> None:
    """
    The spectrum `keys[0]` and its integrated weight `keys[1]`. If the ground level is degenerate, two defects are
    declared. Electron spectra of a single state must lie in the range that `extremes` gives. Spin and charge spectra
    may only lose elastic weight, between nothing and all of it, and `dynamic_part` checks everything else.
    """
    local = channel in ("spin_z", "charge")
    states = len(r.ground)
    spectrum, weight, low, high, elastic = [], [], [], [], []
    for q in momenta:
        poles, amp = r.amplitudes(channel, q, pos, connected=local)
        kernel = np.vstack([broadening(poles, omega, eta), np.ones(len(poles))])  # last row: the integrated weight
        value = kernel @ np.sum(np.abs(amp) ** 2, axis=1) / states
        spectrum.append(value[:-1])
        weight.append(value[-1])
        bounds = extremes(kernel, amp)
        low.append(bounds[0])
        high.append(bounds[1])
        elastic.append(float(np.sum(np.abs(amp[r.ground]) ** 2)) / states)
    # Tolerance 1e-7 of the height 2 / eta of a line of weight 1, and 1e-7 for the weight.
    tol = 1e-7 * np.append(np.full(len(omega), 2.0 / eta), 1.0)
    got = [np.asarray(res[key], dtype=float) for key in keys]
    shapes = got[0].shape == np.shape(spectrum) and got[1].shape == np.shape(weight)
    if states > 1 and shapes:
        every = np.column_stack(got)
        if local:
            lost = np.array(weight) - got[1]
            if states > 2 and len(r.space.levels(r.nu, r.nd)) > 64 and np.any(np.abs(lost) > 1e-7):
                case = case.tagged("states_missed")
            elif np.all(lost >= -1e-7) and np.all(lost <= np.array(elastic) + 1e-7):
                case = case.tagged("own_mean")
        elif np.all(every >= np.array(low) - tol) and np.all(every <= np.array(high) + tol):
            case = case.tagged("one_state")
    led.compare(case, route, keys[0], got[0], spectrum, tol[0])
    led.compare(case, route, keys[1], got[1], weight, tol[-1])
    if local and shapes:
        rest = got[0] + np.outer(np.array(weight) - got[1], broadening(np.zeros(1), omega, eta)[:, 0])
        led.compare(case, route, "dynamic_part", rest, spectrum, 2.0 * tol[0])


#: More than the default of 100, which leaves errors up to 1e-3 of a peak in sectors of 250 to 500 states. The error
#: falls exponentially, and 200 vectors reach rounding errors.
KRYLOV = 400


def check_dynamics(led: h.Ledger, case: h.Case) -> None:
    p = case.params
    r = Response(model_of(p), p["n_up"], p["n_down"])
    if MIN_GAP > r.gap:
        return  # neither degenerate nor well separated
    model = tj_model(p)
    n = r.space.model.n
    if "n" not in p:
        pos = lattice_bonds(p)[0]
    else:  # a graph without positions is a line of sites; this is a choice of the package
        pos = np.array(p.get("site_positions") or [(i, 0.0, 0.0) for i in range(n)], dtype=float)
    rng = np.random.default_rng([h.BASE_SEED, case.index, 77])
    momenta = np.vstack([rng.uniform(-math.pi, math.pi, (2, 3)), np.zeros(3)])[: 1 if n > 5 else 3]
    eta = 0.15 * r.scale / n
    omega = np.linspace(-1.5, 1.5, 9) * r.scale
    spectra = {
        "spin_z": [("spin_z", ("intensity", "static_structure_factor"))],
        "charge": [("charge", ("intensity", "static_structure_factor"))],
        "electron_removal": [("removal_up", ("spectral_function", "integrated_weight_per_k"))],
        "electron_addition": [("addition_up", ("spectral_function", "integrated_weight_per_k"))],
        "single_particle": [
            ("removal_both", ("spectral_removal", "removal_weight_per_k")),
            ("addition_both", ("spectral_addition", "addition_weight_per_k")),
        ],
    }
    large = "large" in case.features  # there for the C++ matrix-vector product, which needs 64 states; slow in Python
    for use_cpp in h.BACKENDS if not large else (True,) * h.HAS_CPP:
        for channel, outputs in spectra.items():
            if large and channel.startswith("electron"):
                continue  # `single_particle` contains both
            route = f"dynamics/{channel}/{h.backend_name(use_cpp)}"
            res = led.run(
                case,
                route,
                lambda: eq.compute_tj_dynamical_response(
                    model, momenta, omega, channel=channel, eta_meV=eta, max_krylov=KRYLOV, use_cpp=use_cpp
                ),
            )
            if res is None:
                continue
            for name, keys in outputs:
                compare_spectra(led, case, route, res, r, name, keys, momenta, pos, omega, eta)
            led.compare(case, route, "ground_energy", res["ground_energy"], r.e0, ED_RTOL * r.scale)


# ----------------------------------------------------------------------------------------------------------
# Comparisons: finite temperature
# ----------------------------------------------------------------------------------------------------------
ENSEMBLES = ("canonical_n", "grand_canonical", "fixed_sector")
#: cTPQ results may differ by this many standard errors. The default run compares fewer than 100 of them. The averages
#: are weighted means of 32 or 96 squared Gaussians: with a gamma distribution of the same skewness, one of them exceeds
#: the limit with a probability of at most 4e-6, and any of them in one run with less than 1e-5 (13 seeds). For the
#: error bars see `log_ratio`.
Z_LIMIT = 6.0
TPQ_SAMPLES = 96


def draw_thermo(rng: np.random.Generator, index: int) -> Draw:
    """Three or four sites, all ensembles, `k_B T` from a tenth to three times the coupling, any energy unit."""
    kind = ("chain", "layered", "planar", "graph")[index % 4]
    if kind == "graph":
        p, tags = draw_graph(rng, 2 * index % 3)
    else:
        lx, ly, nl = {"chain": (3 + index // 4 % 2, 1, 1), "layered": (2, 1, 2), "planar": (2, 2, 1)}[kind]
        tags = pick(rng, index // 4 + index % 4, CHAIN_OPTIONS, 2)
        p = {"lx": lx, "ly": ly, "n_layers": nl, "bc_x": str(rng.choice(["open", "periodic"])), "bc_y": "open"}
        p.update(couplings(rng))
        if nl == 2:
            p.update({k: signed(rng, 0.2, 1.0) for k in ("t_perp", "J_perp", "V_perp")})
        add_options(p, tags, rng, lx * ly * nl)
    n = p.get("n") or p["lx"] * p["ly"] * p["n_layers"]
    p["n_up"], p["n_down"] = (n + 1) // 2 - 1, n // 2
    return p, [*tags, kind, ENSEMBLES[index % 3]]


def draw_tpq(rng: np.random.Generator, index: int) -> Draw:
    """The sector with 90 states is large enough for the C++ matrix-vector product; smaller ones use Python always."""
    ensemble = ENSEMBLES[index % 3]
    n, (nu, nd) = {"canonical_n": (4, (2, 1)), "grand_canonical": (3, (1, 1)), "fixed_sector": (6, (2, 2))}[ensemble]
    tags = pick(rng, index, CHAIN_OPTIONS, 2)
    p: Dict[str, Any] = {"lx": n, "ly": 1, "n_layers": 1, "bc_x": ("open", "periodic")[index % 2], "bc_y": "open"}
    p.update(couplings(rng))
    if ensemble == "fixed_sector" and "site_potentials" not in tags:
        # Without a symmetry all levels of the sector differ. Of a degenerate level, a Krylov space has one state in
        # exact arithmetic and some or all of them after rounding, so that nobody could say which states are deflated.
        tags = [*tags, "site_potentials"]
    add_options(p, tags, rng, n)
    p["n_up"], p["n_down"] = nu, nd
    return p, [*tags, ensemble]


def draw_cooling(rng: np.random.Generator, index: int) -> Draw:
    """
    Purification is slow: three sites, except for one model in four, which has the four sites that a pair needs. Every
    second one of those has a field along x, so that the spin-flip part of the Wick value counts.
    """
    if index % 4 == 3:
        p, tags = draw_thermo(rng, 1 + index // 4 % 2)
        tags = [t for t in tags if t not in ENSEMBLES] + ["hot", ("canonical_n", "fixed_sector")[index // 4 % 2]]
        if "canonical_n" in tags:
            tags.append("hx")
            add_options(p, ["hz", "site_potentials"], rng, 4)
            p["hx"] = signed(rng, 4.0, 6.0)  # weaker fields leave no visible spin-flip part at this temperature
        return p, tags
    ensemble = ENSEMBLES[index % 3]
    tags = pick(rng, index, ("hx", *CHAIN_OPTIONS), 3)
    if ensemble == "fixed_sector":
        tags = [t for t in tags if t != "hx"]  # S^z must be conserved
    p = {"lx": 3, "ly": 1, "n_layers": 1, "bc_x": str(rng.choice(["open", "periodic"])), "bc_y": "open"}
    p.update(couplings(rng))
    if "hx" in tags and index % 3 == 0 and "hz" not in tags:
        tags.append("hz")  # chi is then a centred difference in the field, otherwise a one-sided one
    add_options(p, tags, rng, 3)
    p["n_up"], p["n_down"] = 1, 1
    return p, [*tags, ensemble]


def thermal_inputs(case: h.Case) -> Tuple[float, float, np.ndarray]:
    """Energy unit in meV, g factor and temperatures in K."""
    rng = np.random.default_rng([h.BASE_SEED, case.index, 991])
    unit = float(rng.choice([0.2, 1.0, 5.0, 40.0]))
    x = np.array([0.12, 0.5, 3.0]) * rng.uniform(0.8, 1.25, 3)
    return unit, float(rng.uniform(1.5, 2.5)), x[[1, 0, 2]] * unit / ref.KB_MEV_PER_K  # not sorted


def thermal_reference(case: h.Case, unit: float, g_z: float, temps: Sequence[float]) -> List[Thermal]:
    p = case.params
    model = model_of(p)
    ne = p["n_up"] + p["n_down"]
    ensemble = next(e for e in ENSEMBLES if e in case.features)
    sectors = {
        "canonical_n": all_sectors(model.n, ne),
        "fixed_sector": [(p["n_up"], p["n_down"])],
        "grand_canonical": all_sectors(model.n),
    }[ensemble]
    space = Space(model, sectors)
    return [Thermal(space, float(t), unit, g_z) for t in temps]


def natural_units(case: h.Case, unit: float, g_z: float, temps: np.ndarray) -> Dict[str, np.ndarray]:
    """Size of each quantity: the energy unit, the gas constant and the Curie value of a free spin."""
    curie = ref.CHI_EMU * g_z**2 / (4.0 * ref.KB_MEV_PER_K * temps)
    one = np.ones(len(temps))
    out = {"u": unit * one, "f": unit * one, "c": ref.R_GAS * one, "s": ref.R_GAS * one, "chi": curie, "density": one}
    out.update({"parallel": one, "perpendicular": one, "rung": one})
    return out


def check_exact_gibbs(led: h.Ledger, case: h.Case) -> None:
    unit, g_z, temps = thermal_inputs(case)
    ensemble = next(e for e in ENSEMBLES if e in case.features)
    channels = PairChannels.of(case.params) if "lx" in case.params else None
    exact = [t.values(channels) for t in thermal_reference(case, unit, g_z, temps)]
    size = natural_units(case, unit, g_z, temps)
    model = tj_model(case.params)
    for use_cpp in h.BACKENDS:
        # cTPQ treats sectors of at most 32 states exactly when it deflates (default), so it has no sampling error here.
        for method in ("exact_gibbs", "ctpq", "auto"):
            route = f"thermo/{method}/{ensemble}/{h.backend_name(use_cpp)}"
            res = led.run(
                case,
                route,
                lambda: eq.run_tj_thermodynamics(
                    model, temps, method=method, ensemble=ensemble, energy_scale_meV=unit, g_z=g_z, use_cpp=use_cpp
                ),
            )
            if res is None:
                continue
            for name, field in THERMO_FIELDS.items():
                got = getattr(res, field)
                if name not in exact[0] or (got is None and method == "ctpq"):
                    continue
                for k in range(len(temps)):
                    value = None if got is None else got[k]
                    led.compare(case, route, name, value, exact[k][name], 1e-7 * size[name][k])


Ratios = List[Tuple[float, float]]  # value / expected value and its standard error


@dataclasses.dataclass
class Pool:
    """`got / exact` of the sampled averages and of their error bars, one list per case."""

    ratios: Dict[str, List[Ratios]] = dataclasses.field(default_factory=dict)

    def add(self, name: str, rows: Ratios) -> None:
        if rows:
            self.ratios.setdefault(name, []).append(rows)


def pooled_ratio(cases: Sequence[Ratios]) -> Tuple[float, float]:
    """
    Weighted mean of `got / exact` over all cases and its standard error. The temperatures of one case share their
    random vectors, so their errors add up linearly; different cases are independent.
    """
    total = sum(1.0 / s**2 for rows in cases for _, s in rows)
    mean = sum(ratio / s**2 for rows in cases for ratio, s in rows) / total
    return mean, math.sqrt(sum(sum(1.0 / s for _, s in rows) ** 2 for rows in cases)) / total


def log_ratio(error: float, sigma: float) -> float:
    """
    `1 + ln(error / sigma)`: equal to the ratio near 1, but without its long upper tail. In a simulation of the worst
    case of 16 seeds, 4e-5 of the ratios were more than six times their scatter off, and none of 1.5e6 logarithms.
    """
    return 1.0 + math.log(error / sigma) if error > 0.0 else -math.inf


def check_pooled_tpq(led: h.Ledger, pool: Pool) -> None:
    """
    One limit of six standard errors on the mean of all cases: a common error of a few per cent of the averages becomes
    visible, and so does an error bar that is wrong by a factor of two.
    """
    case = h.Case("tpq", 0, {}, frozenset(["pooled"]))
    for name, cases in pool.ratios.items():
        ratio, error = pooled_ratio(cases)
        led.compare(case, "thermo/tpq_pooled", f"{name}_ratio", ratio, 1.0, Z_LIMIT * error)


def check_tpq(led: h.Ledger, case: h.Case, pool: Pool) -> None:
    """
    `tpq_sampled`: all sectors sampled (`n_deflate=0`). `tpq_hybrid`: the default method for larger sectors, some levels
    exact and random vectors for the rest; a third of the levels makes the weight of the rest visible. The standard
    error comes from the exact levels, not from the package.
    """
    unit, g_z, temps = thermal_inputs(case)
    ensemble = next(e for e in ENSEMBLES if e in case.features)
    model = tj_model(case.params)
    large = model.sector_dimension >= 64
    runs = [("tpq_sampled", use_cpp, 0) for use_cpp in (h.BACKENDS if large else (h.HAS_CPP,))]
    if large:
        runs.append(("tpq_hybrid", h.HAS_CPP, model.sector_dimension // 3))
    for method, use_cpp, deflated in runs:
        route = f"thermo/{method}/{ensemble}/{h.backend_name(use_cpp)}"
        # A large sector is slow in pure Python. Only the results that enter the pool without C++ need all samples: with
        # fewer, the pooled specific heat could not exclude an error of 10 %.
        few = large and not use_cpp and (h.HAS_CPP or deflated > 0)
        samples = TPQ_SAMPLES // 3 if few else TPQ_SAMPLES
        # Without exact levels the fluctuation of Z itself is not small at the lowest temperature.
        kept = temps if deflated else temps[[0, 2]]
        exact = thermal_reference(case, unit, g_z, kept)
        res = led.run(
            case,
            route,
            lambda: eq.run_tj_thermodynamics(
                model,
                kept,
                method="ctpq",
                ensemble=ensemble,
                energy_scale_meV=unit,
                g_z=g_z,
                n_samples=samples,
                n_deflate=deflated,
                seed=h.BASE_SEED % 100000 + case.index,
                compute_pairing=False,
                use_cpp=use_cpp,
            ),
        )
        if res is None:
            continue
        size = natural_units(case, unit, g_z, kept)
        spread = [state.random_state_error(samples, deflated) for state in exact]
        values = [state.values() for state in exact]
        for name in ("u", "c", "chi"):
            averages: Ratios = []
            errors: Ratios = []
            for k in range(len(kept)):
                got, want = getattr(res, THERMO_FIELDS[name])[k], values[k][name]
                sigma, scatter = spread[k][name]
                led.compare(case, route, name, got, want, Z_LIMIT * sigma + 1e-7 * size[name][k])
                if sigma > 1e-6 * size[name][k]:
                    error = log_ratio(getattr(res, _error_field(THERMO_FIELDS[name]))[k], sigma)
                    led.compare(case, route, f"{name}_error_bar", error, 1.0, Z_LIMIT * scatter)
                    averages.append((got / want, sigma / abs(want)))
                    errors.append((error, scatter))
            if use_cpp == h.HAS_CPP:  # the other backend uses the same random vectors
                pool.add(f"{method}_{name}", averages)
                pool.add(f"{name}_error_bar", errors)


def _error_field(name: str) -> str:
    for unit in ("_meV", "_J_per_mol_K", "_emu_per_mol"):
        if name.endswith(unit):
            return f"{name[: -len(unit)]}_err{unit}"
    raise KeyError(name)


#: Purification: the error of a step is of second or higher order in its size. Halving the step then removes at least
#: 3/4 of the error, and the rest is at most a third of the change. Half of the change is accepted, all of it (a method
#: of first order) is not.
STEP_FRACTION = 0.5


def check_purification(led: h.Ledger, case: h.Case) -> None:
    """The bond dimension exceeds the exact rank, so only the finite step in beta is left: see `STEP_FRACTION`."""
    unit, g_z, temps = thermal_inputs(case)
    # A unit other than 1 meV gives wrong results (see KNOWN), which would hide anything else: one model in five has it.
    chosen = 1.0 if case.index % 5 != 4 else unit if unit != 1.0 else 5.0
    temps, unit = temps * chosen / unit, chosen
    case = case.tagged("unit_1" if unit == 1.0 else "other_unit")
    # The low temperatures would take most of the run time; four sites are cooled to about k_B T = 6 only.
    hot = "hot" in case.features
    temps = np.sort(temps)[2 if hot else 1 :]
    temps[0] *= 2.0
    ensemble = next(e for e in ENSEMBLES if e in case.features)
    p = case.params
    n = model_of(p).n
    channels = PairChannels.of(p) if "lx" in p else None
    exact = [t.values(channels) for t in thermal_reference(case, unit, g_z, temps)]
    size = natural_units(case, unit, g_z, temps)
    model = tj_model(p)
    # The largest rank of a cut is 9 (three sites) or 81. The first steps keep only 2 chi_max states of an unsorted
    # intermediate bond, whose rank reaches 81 for three sites; a smaller chi_max leaves an error that no step removes.
    chi = 45 if n == 3 else 82
    # Above this step size the package divides its first steps by itself, and halving the step would change nothing.
    step = (0.035 if n == 3 else 0.2) / unit  # canonical runs have a single such step
    # A transverse field needs a finite difference in the field: g mu_B dB / (k_B T) = 0.02 has an error of 1e-4.
    db = 0.02 * ref.KB_MEV_PER_K * float(temps[0]) / (g_z * ref.MU_B_MEV_PER_T)
    if unit != 1.0:
        temps, exact, size = temps[1:], exact[1:], {name: values[1:] for name, values in size.items()}
    options: Dict[str, Any] = {
        "ensemble": ensemble,
        "energy_scale_meV": unit,
        "g_z": g_z,
        "chi_max": chi,
        "finite_field_delta_T": db,
        # Documented: `auto` takes purification for a field along x.
        "method": "auto" if "hx" in case.features else "purification",
        # Site numbers matter most in a chain of sites that is not in the order of the lattice.
        "optimize_1d_ordering": "rcm" if hot else "auto",
    }
    # `tdvp2` leaves out the W^I steps, the only part that is known to be wrong in other units: everything else that
    # depends on the unit is checked without an excuse.
    for evolver in ("auto",) if unit == 1.0 else ("auto", "tdvp2"):
        for use_cpp in h.BACKENDS:
            if not use_cpp and (n > 3 or h.HAS_CPP):
                continue  # slow; the run without the C++ extension has three sites in pure Python
            route = f"thermo/purification{'' if evolver == 'auto' else '_tdvp2'}/{ensemble}/{h.backend_name(use_cpp)}"
            runs = [
                led.run(
                    case,
                    route,
                    lambda: eq.run_tj_thermodynamics(
                        model, temps, dbeta_max=dbeta, evolver=evolver, use_cpp=use_cpp, **options
                    ),
                )
                for dbeta in (step, 0.5 * step)
            ]
            if None not in runs:
                compare_steps(led, case, route, runs, exact, size, step)


def compare_steps(
    led: h.Ledger,
    case: h.Case,
    route: str,
    runs: Sequence[Any],
    exact: Sequence[Mapping[str, float]],
    size: Mapping[str, np.ndarray],
    step: float,
) -> None:
    """The run with half the `step`, `runs[1]`, against the exact values."""
    results = [{name: getattr(res, field) for name, field in THERMO_FIELDS.items() if name in exact[0]} for res in runs]
    count = len(exact)
    n = runs[1].num_sites
    kt = ref.KB_MEV_PER_K * np.asarray(runs[1].temperatures_K)
    want = {name: np.array([e[name] for e in exact]) for name in results[0]}
    tol = {
        name: STEP_FRACTION * np.abs(np.asarray(results[1][name]) - np.asarray(results[0][name]))
        + (2e-4 if name == "chi" and "hx" in case.features else 1e-6) * size[name]
        for name in want
    }
    # RE-31 starts ln Z from an energy that is 1 meV too high, which matters for half of the first step
    # at most. It lowers ln Z by one constant for all temperatures, in S and in F alike: `low_ln_z` marks exactly that.
    ln_z = [n * (want["f"] - results[1]["f"]) / kt, n * (results[1]["s"] - want["s"]) / ref.R_GAS]
    slack = [n * tol["f"] / kt, n * tol["s"] / ref.R_GAS]
    # One constant fits if the intervals of all temperatures overlap. Their widths differ by an order of magnitude.
    low = max(float(np.max(x - 2.0 * y)) for x, y in zip(ln_z, slack))
    high = min(float(np.min(x + 2.0 * y)) for x, y in zip(ln_z, slack))
    marked = case
    if low <= high and -0.25 * step < 0.5 * (low + high) < 0.0:
        marked = case.tagged("low_ln_z")
    for name in want:
        for k in range(count):
            chosen = marked if name in ("s", "f") else case
            led.compare(chosen, route, name, results[1][name][k], want[name][k], tol[name][k])


# ----------------------------------------------------------------------------------------------------------
# Known defects (docs/audits/audit_findings_appendix.md; V13-* in docs/audits/AUDIT_HANDOFF.md)
# ----------------------------------------------------------------------------------------------------------
def tagged(*tags: str) -> Callable[[h.Case], bool]:
    """Condition on the tags that `blame`, `compare_pair` etc. give to a value which the defect explains exactly."""
    return lambda case: set(tags) <= case.features


WICK = "DMRG pair correlations in a field h_x: the Wick term lacks the spin-flip density matrix (item 4 of TJ's check)"
METADATA_WINS = "with_param has no effect on a to_spec() spec: to_tj_model() prefers the old value in the metadata"
REBUILT = "a rebuilt t-J spec turns unset J, J_perp and V_perp into zeros (V13-77)"

#: Ids with a comment in parentheses are the same finding, seen on another route.
GROUND_KNOWN = (
    h.KnownDefect("TT-3 (DMRG)", "dmrg/*", "pair_*", tagged("no_spin_flip"), WICK),
    h.KnownDefect("TT-3 (run_experiment)", "run_experiment/auto/*", "pair_*", tagged("no_spin_flip"), WICK),
)

COPY_KNOWN = (
    # "[!s]*": every rebuilt copy and `with_param`, but not `round_trip/spec/same`.
    h.KnownDefect("HT-1", "*/spec/[!s]*", "energy", tagged("lost_rungs"), REBUILT),
    h.KnownDefect("HT-1 (J)", "*/spec/[!s]*", "energy", tagged("lost_J"), REBUILT),
    h.KnownDefect("RE-26", "with_param/to_spec/[aU]*", "energy", tagged("old_value"), METADATA_WINS),
    h.KnownDefect(
        "RE-26 (three-site)", "with_param/to_spec/three*", "energy", tagged("old_value"), METADATA_WINS
    ),
    h.KnownDefect(
        "TJ-8",
        "spec_input/constructor/*",
        "energy",
        tagged("U_only", "ignored"),
        "the spec constructor ignores U when J is not given and takes J = 0.4",
    ),
    h.KnownDefect(
        "RE-28",
        "spec_input/*",
        "energy",
        lambda c: "ignored" in c.features and bool(c.features & {"g_factor", "mu_b"}),
        "t-J specs ignore g_ab, g_c and mu_b without a message (other fermion families refuse them)",
    ),
    h.KnownDefect(
        "RE-29",
        "spec_input/*",
        "energy",
        lambda c: "ignored" in c.features and bool(c.features & {"vacancy", "dm", "dm_chain", "impurity"}),
        "t-J specs ignore vacancy_sites, impurity_site with V_imp, and Dm without a message",
    ),
    h.KnownDefect(
        "RE-27",
        "pair_binding/*",
        "[hp]*",  # both quantities, but neither a crash nor their combination
        tagged("minimal_sz"),
        "with a field along z, compute_tj_pair_binding takes the lowest |S^z| sector, not the ground state",
    ),
    h.KnownDefect(
        "TM-4",
        "pair_binding/*",
        "hole_energies",
        tagged("lost_mu"),
        "hole energies of a custom graph leave out -mu N (pair-binding energy not affected)",
    ),
)

SPECTRA_KNOWN = (
    # The patterns leave out `ground_energy`, `dynamic_part` and a crash.
    h.KnownDefect(
        "HT-11 (Lanczos)",
        "dynamics/*",
        "[!gn]*",
        tagged("states_missed"),
        "of a ground level with three or more states in a sector above 64 states, Lanczos finds two (V13-88)",
        always=False,
    ),
)

THERMAL_KNOWN = (
    h.KnownDefect(
        "RE-30",
        "thermo/purification/*",
        "[!npr]*",  # u, c, s, f, chi and density; not a crash and not the pair correlations
        lambda c: "other_unit" in c.features,
        "the W^I steps of the t-J purification are wrong when energy_scale_meV differs from 1",
    ),
    h.KnownDefect(
        "RE-31",
        "thermo/purification*/grand_canonical/*",
        "[sf]",
        tagged("low_ln_z"),
        "ln Z starts from an infinite-temperature energy that is 1 meV too high (placeholder identity term)",
    ),
)


# ----------------------------------------------------------------------------------------------------------
# Tests of the exact side
# ----------------------------------------------------------------------------------------------------------
class TestTJReference(unittest.TestCase):
    """The exact side against closed forms, so that a mismatch below can be blamed on the package."""

    def test_polarized_electrons_are_free(self) -> None:
        # Electrons of one spin never meet a second one: the Slater determinant of -2 t cos k - 2 t' cos 2k is exact.
        n, t, t2 = 7, 0.9, -0.35
        p = {"lx": n, "ly": 1, "n_layers": 1, "bc_x": "periodic", "bc_y": "open", "t": t, "t_prime": t2, "J": 0.0}
        k = 2.0 * math.pi * np.arange(n) / n
        band = np.sort(-2.0 * t * np.cos(k) - 2.0 * t2 * np.cos(2.0 * k))
        for ne in (1, 3, 5):  # odd numbers keep periodic boundary conditions
            self.assertAlmostEqual(Ground(Space(model_of(p), [(ne, 0)]), ne, 0).energy, band[:ne].sum(), delta=1e-10)

    def test_two_sites(self) -> None:
        t, j, alpha, v, d = 0.8, 0.7, 0.3, 0.45, 0.5
        dimer = Model(2, {(0, 1): t}, {(0, 1): j}, {(0, 1): v}, np.zeros(2), np.zeros((2, 3)), alpha)
        space = Space(dimer, [(1, 1), (2, 0), (1, 0)])
        shift = v - alpha * j / 4.0
        np.testing.assert_allclose(space.e[space.levels(1, 1)], [shift - 0.75 * j, shift + 0.25 * j], atol=1e-12)
        self.assertAlmostEqual(space.e[space.levels(2, 0)[0]], shift + 0.25 * j, delta=1e-12)
        np.testing.assert_allclose(space.e[space.levels(1, 0)], [-t, t], atol=1e-12)
        dimer.dm[(0, 1)] = np.array([0.0, 0.0, d])  # D turns the two states with S^z = 0 into -J/4 -+ sqrt(J^2+D^2)/2
        got = Space(dimer, [(1, 1)]).e
        root = 0.5 * math.hypot(j, d)
        np.testing.assert_allclose(got, [shift - 0.25 * j - root, shift - 0.25 * j + root], atol=1e-12)

    def test_field_direction_does_not_matter_without_dm(self) -> None:
        p: Dict[str, Any] = {"n": 4, "hop_bonds": [(0, 1, 0.7), (1, 2, -0.5), (1, 3, 0.9)]}
        p["exchange_bonds"] = [(0, 1, 0.4), (2, 3, 0.6)]
        for ne in (2, 3):
            levels = []
            for name in ("hx", "hy", "hz"):
                levels.append(np.sort(Space(model_of({**p, name: 0.37}), all_sectors(4, ne)).e))
            np.testing.assert_allclose(levels[0], levels[2], atol=1e-12)
            np.testing.assert_allclose(levels[1], levels[2], atol=1e-12)

    def test_three_site_term_is_second_order_perturbation_theory(self) -> None:
        """
        `-P T (1 - P) T P / U` of the Hubbard model must equal the exchange `J_ij = 4 t_ij^2 / U` with `alpha = 1` plus
        the three-site term, as matrices, for any hopping amplitudes and any number of electrons.
        """
        rng = np.random.default_rng(5)
        n, u = 4, 7.0
        hops = {(i, j): float(rng.uniform(-1.0, 1.0)) for i in range(n) for j in range(i + 1, n)}
        kinetic: Terms = []
        for (i, j), t in hops.items():
            kinetic += ref.hop(2 * i, 2 * j, -t) + ref.hop(2 * i + 1, 2 * j + 1, -t)
        fock = ref.FockModel(2 * n, [])
        t_full = fock.operator(kinetic)
        double = np.array([sum((s >> 2 * i) & (s >> 2 * i + 1) & 1 for i in range(n)) for s in fock.basis])
        single = double == 0
        up_block = t_full[np.ix_(~single, single)]  # one hop from the projected space reaches exactly one doublon
        self.assertTrue(np.all(double[~single][np.any(up_block != 0.0, axis=1)] == 1))
        want = -up_block.conj().T @ up_block / u
        exchange = {pair: 4.0 * t * t / u for pair, t in hops.items()}

        def second_order(scale: float) -> np.ndarray:
            model = Model(n, hops, exchange, {}, np.zeros(n), np.zeros((n, 3)), 1.0, scale)
            space = Space(model, all_sectors(n))
            basis = [s for s, keep in zip(fock.basis, single) if keep]
            self.assertEqual(list(space.fock.basis), basis)
            kin = t_full[np.ix_(single, single)]
            return space.fock.hamiltonian() - kin

        np.testing.assert_allclose(second_order(1.0 / u), want, atol=1e-12)
        self.assertTrue(h.rejects(1e-12, want, second_order(0.0)))
        self.assertTrue(h.rejects(1e-12, want, second_order(-1.0 / u)))

    def test_large_u_limit_of_the_hubbard_ground_state(self) -> None:
        # The neglected terms are of third order in t, so that E_Hubbard - E_tJ falls by 4 when U doubles.
        t = 1.0
        hops = {(0, 1): t, (1, 2): t, (2, 3): t, (0, 2): 0.4 * t}
        error = []
        for u in (40.0, 80.0):
            terms: Terms = [(u, ref.number(2 * i) + ref.number(2 * i + 1)) for i in range(4)]
            for (i, j), amp in hops.items():
                terms += ref.hop(2 * i, 2 * j, -amp) + ref.hop(2 * i + 1, 2 * j + 1, -amp)
            fock = ref.FockModel(8, terms, lambda occ: sum(occ[0::2]) == 2 and sum(occ[1::2]) == 1)
            exchange = {pair: 4.0 * amp**2 / u for pair, amp in hops.items()}
            model = Model(4, hops, exchange, {}, np.zeros(4), np.zeros((4, 3)), 1.0, 1.0 / u)
            error.append(fock.eigh()[0][0] - Ground(Space(model, [(2, 1)]), 2, 1).energy)
        self.assertLess(abs(error[0] / error[1] - 4.0), 0.5)

    def test_free_moments_and_infinite_temperature(self) -> None:
        g_z, temperature, unit = 1.7, 3.0, 2.0
        free = Model(3, {}, {}, {}, np.zeros(3), np.zeros((3, 3)))
        full = Thermal(Space(free, all_sectors(3, 3)), temperature, unit, g_z).values()
        curie = ref.CHI_EMU * g_z**2 / (4.0 * ref.KB_MEV_PER_K * temperature)
        self.assertAlmostEqual(full["chi"] / curie, 1.0, delta=1e-12)
        self.assertAlmostEqual(full["s"], ref.R_GAS * math.log(2.0), delta=1e-10)
        # All three states of a site are equally likely without a Hamiltonian: n = 2/3 and a Curie constant of 2/3.
        empty = Thermal(Space(free, all_sectors(3)), temperature, unit, g_z).values()
        self.assertAlmostEqual(empty["density"], 2.0 / 3.0, delta=1e-12)
        self.assertAlmostEqual(empty["chi"] / curie, 2.0 / 3.0, delta=1e-12)
        self.assertAlmostEqual(empty["s"], ref.R_GAS * math.log(3.0), delta=1e-10)

    def test_spectral_weights_of_the_projected_electron(self) -> None:
        # Without double occupancy sum_k A^- = 1 - x and sum_k A^+ = 2 x per site, both spins together (x: holes).
        p = {"lx": 5, "ly": 1, "n_layers": 1, "bc_x": "periodic", "bc_y": "open", "t": 1.1, "J": 0.5, "t_prime": 0.3}
        pos = lattice_bonds(p)[0]
        response = Response(model_of(p), 2, 1)
        q = [np.array([2.0 * math.pi * m / 5.0, 0.0, 0.0]) for m in range(5)]
        x = 2.0 / 5.0
        for name, want in (("removal_both", 1.0 - x), ("addition_both", 2.0 * x)):
            total = np.mean([response.lines(name, k, pos, False)[1].sum() for k in q])
            self.assertAlmostEqual(total, want, delta=1e-10)

    def test_wick_value_is_exact_for_a_slater_determinant(self) -> None:
        rng = np.random.default_rng(11)
        terms: Terms = []
        for a in range(8):
            for b in range(a, 8):  # random hopping that also flips the spin
                terms += ref.hop(a, b, float(rng.normal())) if a != b else [(float(rng.normal()), ref.number(a))]
        fock = ref.FockModel(8, terms, lambda occ: sum(occ) == 3)
        vec = fock.eigh()[1][:, 0]

        def mean(ops: Terms) -> complex:
            return complex(np.vdot(vec, fock.operator(ops) @ vec))

        green = green_function(4, mean, True)
        pair = singlet_pair(0, 1, 2, 3)
        self.assertGreater(abs(mean(pair)), 1e-3)
        self.assertAlmostEqual(mean(pair).real, wick(green, pair), delta=1e-12)

    def test_random_state_error_formula(self) -> None:
        # The error of sum_sectors D <r|X|r> against the scatter of 20000 samples, and the error of that error against
        # the scatter of 2500 estimates from eight samples each. The limits are six standard errors of a normal
        # distribution (0.5 % and 1.4 %), doubled for the longer tail of squared Gaussians.
        p = {"lx": 4, "ly": 1, "n_layers": 1, "bc_x": "open", "bc_y": "open", "t": 1.0, "J": 0.5}
        state = Thermal(Space(model_of(p), all_sectors(4, 3)), 0.8 / ref.KB_MEV_PER_K, 1.0, 2.0)
        rng = np.random.default_rng(3)
        shift = state.p * (state.e - state.scalars["U"])
        for deflated in (0, 3):
            samples = np.zeros(20000)
            for block in np.unique(state.space.level_block):
                x = shift[state.space.level_block == block][deflated:]  # an open chain has no degenerate levels here
                if len(x):
                    r = rng.normal(size=(len(samples), len(x)))
                    samples += len(x) * (r**2 @ x) / np.sum(r**2, axis=1)
            sigma, _ = state.random_state_error(1, deflated)["u"]
            self.assertLess(abs(np.std(samples) / 4.0 / sigma - 1.0), 0.06)
            _, scatter = state.random_state_error(8, deflated)["u"]
            variances = np.var(samples.reshape(-1, 8), axis=1, ddof=1) / 16.0 / sigma**2
            self.assertLess(abs(np.std(variances) / (2.0 * scatter) - 1.0), 0.2)


# ----------------------------------------------------------------------------------------------------------
# Suites
# ----------------------------------------------------------------------------------------------------------
def run_generators(check: Callable[[h.Case], None], *generators: Tuple[str, int, Any]) -> None:
    """Calls `check(case)` for the cases of each `(name, count, draw)`."""
    for name, count, draw in generators:
        for case in h.draw_cases(name, count, draw):
            check(case)


class TestTJGroundState(h.Suite):
    #: About nine tenths of what the default run reaches with and without the C++ extension.
    minimum = {
        "mpo/dmrg": 41,
        "mpo/purification": 41,
        "sector_ed/py": 725,
        "sector_ed/*": 725,
        "dmrg/py": 41,
        "dmrg/*": 96,
        "run_experiment/ed/py": 376,
        "run_experiment/auto/py": 376,
        "run_experiment/mps/*": 29,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_tj", GROUND_KNOWN)

        def check(case: h.Case) -> None:
            check_ground_state(led, case)
            if reference(case).model.n <= 5:
                check_dmrg(led, case)
            fast = h.HAS_CPP or case.index % 3 == 0 or not case.features & {"hx", "large"}
            if "layer_fields" not in case.params and fast:  # a spec has no such field
                check_run_experiment(led, case)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_generators(
                check,
                ("chain", 10, draw_chain),
                ("planar", 8, draw_planar),
                ("layered", 8, draw_layered),
                ("graph", 6, draw_graph),
                ("column", 2, draw_column),
                ("transverse", 3, draw_transverse),
                ("large", 3, draw_large),
            )
            run_generators(lambda case: check_mpo(led, case), ("complete", 2, draw_complete))


class TestTJCopiesAndInputs(h.Suite):
    #: About nine tenths of what the default run reaches with and without the C++ extension.
    minimum = {
        "round_trip/to_spec/*": 115,
        "round_trip/spec/*": 100,
        "with_param/to_spec/*": 266,
        "with_param/spec/*": 199,
        "with_param/*/hx": 5,
        "spec_input/*/ed": 21,
        "spec_input/*/mps": 3,
        "pair_binding/ed/py": 48,
        "pair_binding/auto/py": 48,
        "pair_binding/mps/*": 2,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_tj", COPY_KNOWN)

        def check(case: h.Case) -> None:
            check_round_trips(led, case)
            fast = h.HAS_CPP or "hx" not in case.params or case.index % 3 == 0  # with h_x all energies come from DMRG
            if model_of(case.params).n <= 5 and fast:
                check_pair_binding(led, case)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_generators(
                check,
                ("chain", 8, draw_chain),
                ("planar", 8, draw_planar),
                ("layered", 4, draw_layered),
                ("graph", 4, draw_graph),
                ("column", 2, draw_column),
                ("transverse", 3, draw_transverse),
            )
            run_generators(lambda case: check_spec_input(led, case), ("spec_input", 12, draw_spec_input))


class TestTJSpectra(h.Suite):
    #: About nine tenths of what the default run reaches with and without the C++ extension.
    minimum = {
        "dynamics/spin_z/py": 43,
        "dynamics/charge/py": 43,
        "dynamics/electron_removal/py": 32,
        "dynamics/electron_addition/py": 32,
        "dynamics/single_particle/py": 54,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_tj", SPECTRA_KNOWN)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_generators(
                lambda case: check_dynamics(led, case),
                ("chain", 5, draw_chain),
                ("planar", 2, draw_planar),
                ("layered", 2, draw_layered),
                ("graph", 4, draw_graph),
                ("large", 1, draw_large),
            )


class TestTJThermodynamics(h.Suite):
    #: About nine tenths of what the default run reaches with and without the C++ extension.
    minimum = {
        "thermo/exact_gibbs/canonical_n/py": 89,
        "thermo/exact_gibbs/grand_canonical/py": 89,
        "thermo/exact_gibbs/fixed_sector/py": 89,
        "thermo/ctpq/canonical_n/py": 56,
        "thermo/ctpq/grand_canonical/py": 56,
        "thermo/ctpq/fixed_sector/py": 56,
        "thermo/auto/canonical_n/py": 89,
        "thermo/auto/grand_canonical/py": 89,
        "thermo/auto/fixed_sector/py": 89,
        "thermo/tpq_sampled/canonical_n/*": 10,
        "thermo/tpq_sampled/grand_canonical/*": 10,
        "thermo/tpq_sampled/fixed_sector/*": 9,
        "thermo/tpq_hybrid/fixed_sector/*": 11,
        "thermo/tpq_pooled": 6,
        "thermo/purification/canonical_n/*": 16,
        "thermo/purification/grand_canonical/*": 24,
        "thermo/purification/fixed_sector/*": 16,
        "thermo/purification_tdvp2/*": 8,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_tj", THERMAL_KNOWN)
        cls.pool = pool = Pool()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_generators(lambda case: check_exact_gibbs(led, case), ("thermo", 12, draw_thermo))
            run_generators(lambda case: check_tpq(led, case, pool), ("tpq", 3, draw_tpq))
            check_pooled_tpq(led, pool)
            run_generators(lambda case: check_purification(led, case), ("cooling", 5, draw_cooling))


class TestTJTolerances(unittest.TestCase):
    """Negative controls: exact answers of deliberately wrong models must fall outside the tolerances used above."""

    CHAIN: Dict[str, Any] = {
        "lx": 5,
        "ly": 1,
        "n_layers": 1,
        "bc_x": "periodic",
        "bc_y": "open",
        "t": 1.0,
        "J": 0.4,
        "t_prime": 0.2,
        "J_prime": 0.15,
        "V_intra": 0.2,
        "alpha_nn": 0.6,
        "mu": 0.3,
        "hz": 0.2,
        "include_three_site": True,
        "site_potentials": [0.1, -0.2, 0.3, 0.0, -0.1],
        "n_up": 2,
        "n_down": 1,
    }

    def test_ground_state_tolerances_reject_wrong_models(self) -> None:
        right = Reference(self.CHAIN)
        tol = DMRG_RTOL * right.scale  # the loosest energy tolerance of the file
        wrong: Dict[str, Dict[str, Any]] = {
            "J 5 % off": {"J": 0.42},
            "t' dropped": {"t_prime": 0.0},
            "J' dropped": {"J_prime": 0.0},
            "V dropped": {"V_intra": 0.0},
            "alpha ignored": {"alpha_nn": 1.0},
            "mu dropped": {"mu": 0.0},
            "field dropped": {"hz": 0.0},
            "field doubled (g ignored)": {"hz": 0.4},
            "three-site term dropped": {"include_three_site": False},
            "three-site sign": {"three_site_scale": -1.0},
            "three-site U ignored": {"U_parent": 9.0},
            "site potentials dropped": {"site_potentials": None},
            "site order reversed": {"site_potentials": self.CHAIN["site_potentials"][::-1], "bc_x": "open"},
            "boundary": {"bc_x": "open"},
        }
        for name, change in wrong.items():
            with self.subTest(name):
                other = Reference({**self.CHAIN, **change})
                self.assertTrue(h.rejects(tol, right.ground.energy, other.ground.energy))
        # The correlation tolerance rejects the same models.
        for name in ("three-site sign", "site order reversed", "J 5 % off", "alpha ignored"):
            with self.subTest(name, quantity="correlations"):
                other = Reference({**self.CHAIN, **wrong[name]})
                for key in ("site_density", "spin_corr_matrix", "hole_corr_matrix", "one_rdm_up"):
                    self.assertTrue(h.rejects(DMRG_STATE_TOL, right.corr[key], other.corr[key]), key)

    def test_layers_rungs_and_vacancies_matter(self) -> None:
        bilayer: Dict[str, Any] = {"lx": 2, "ly": 1, "n_layers": 3, "bc_x": "open", "bc_y": "open", "t": 1.0, "J": 0.4}
        bilayer.update({"t_perp": 0.5, "J_perp": 0.6, "V_perp": 0.2, "delta_eps_inner": 0.4, "n_up": 2, "n_down": 2})
        bilayer["layer_fields"] = (0.1, -0.2, 0.3)
        right = Reference(bilayer)
        for name in ("t_perp", "J_perp", "V_perp", "delta_eps_inner", "layer_fields"):
            with self.subTest(name):
                other = Reference({**bilayer, name: None if name == "layer_fields" else 0.0})
                self.assertTrue(h.rejects(DMRG_RTOL * right.scale, right.ground.energy, other.ground.energy))
        ladder = {k: v for k, v in self.CHAIN.items() if k != "site_potentials"}
        ladder.update({"lx": 2, "ly": 2, "J_perp": 0.7})
        lost = Reference({**ladder, "t_perp": 0.0, "V_perp": 0.0})  # inherited rung values replaced by zeros
        self.assertTrue(h.rejects(1e-8, Reference(ladder).ground.energy, lost.ground.energy))
        chain = model_of(self.CHAIN)
        full = Space(chain, [(2, 1)]).e[0]
        chain.vacant = (2,)
        self.assertTrue(h.rejects(1e-7, full, Space(chain, [(2, 1)]).e[0]))

    def test_dm_vector_is_seen_on_a_ring(self) -> None:
        def ring(d: Sequence[float]) -> float:
            model = model_of({**self.CHAIN, "lx": 4, "site_potentials": None})
            model.dm = {(x, (x + 1) % 4): np.array(d) for x in range(4)}
            return float(Space(model, all_sectors(4, 3)).e.min())

        self.assertTrue(h.rejects(1e-7, ring((0.3, 0.0, 0.4)), ring((0.0, 0.0, 0.0))))
        self.assertTrue(h.rejects(1e-7, ring((0.3, 0.0, 0.4)), ring((0.0, 0.0, 0.5))))  # relative to the field along z

    def test_spectrum_tolerance_rejects_wrong_operators(self) -> None:
        p = {**self.CHAIN, "n_up": 2, "n_down": 2}
        pos = lattice_bonds(p)[0]
        response = Response(model_of(p), 2, 2)
        q = np.array([0.7, 0.0, 0.0])
        omega, eta = np.linspace(-3.0, 3.0, 9), 0.2
        up = lorentzian(response.lines("removal_up", q, pos, False), omega, eta)
        for name, k in (("removal_up", 2.0 * q), ("removal_both", q)):  # wrong momentum, wrong spin sum
            self.assertTrue(h.rejects(2e-7 / eta, up, lorentzian(response.lines(name, k, pos, False), omega, eta)))
        charge = [lorentzian(response.lines("charge", 0.0 * q, pos, c), omega, eta) for c in (True, False)]
        self.assertTrue(h.rejects(2e-7 / eta, *charge))

    def test_thermal_tolerances_reject_wrong_models(self) -> None:
        temperature = 1.0 / ref.KB_MEV_PER_K
        p = {**self.CHAIN, "lx": 4, "site_potentials": None}

        def values(factor: float = 1.0, **change: Any) -> Dict[str, float]:
            space = Space(model_of({**p, **change}), all_sectors(4, 3))
            return Thermal(space, factor * temperature, 1.0, change.get("g", 2.0)).values(PairChannels.of(p))

        def rises(**change: Any) -> Tuple[float, float]:
            cold, hot = values(**change), values(3.0, **change)
            return hot["s"] - cold["s"], hot["f"] / 3.0 - cold["f"]

        right = values()
        for change in ({"J": 0.42}, {"hz": 0.0}, {"three_site_scale": 0.0}, {"t_prime": 0.0}):
            with self.subTest(change):
                wrong = values(**change)
                for name in ("u", "c", "f", "chi", "parallel"):
                    # 1e-5 of the signal is looser than the purification tolerance, the loosest deterministic one.
                    self.assertTrue(h.rejects(1e-5 * abs(right[name]), right[name], wrong[name]), name)
                for want, got in zip(rises(), rises(**change)):  # the changes of S and F / T with temperature
                    self.assertTrue(h.rejects(1e-5 * abs(want), want, got))
        self.assertTrue(h.rejects(1e-5 * right["chi"], right["chi"], values(g=2.1)["chi"]))

    def test_steps_of_first_order_are_rejected(self) -> None:
        # Halving the step leaves 1/2 of an error of first order and 1/4 of one of second order.
        temps = np.array([1.0, 2.0]) / ref.KB_MEV_PER_K
        exact = [{"u": -0.7, "f": -1.1, "s": 2.0}] * 2
        size = {name: np.ones(2) for name in exact[0]}

        def run(errors: Mapping[str, float]) -> Any:
            values = {THERMO_FIELDS[k]: np.full(2, v + errors.get(k, 0.0)) for k, v in exact[0].items()}
            return types.SimpleNamespace(num_sites=3, temperatures_K=temps, **values)

        def failures(kept: float, *names: str) -> int:
            led = h.Ledger("steps", THERMAL_KNOWN)
            case = h.Case("cooling", 0, {}, frozenset(["grand_canonical", "unit_1"]))
            runs = [run({name: err for name in names}) for err in (0.01, 0.01 * kept)]
            compare_steps(led, case, "thermo/purification/grand_canonical/py", runs, exact, size, 0.035)
            return len(led.failures)

        for name in exact[0]:
            self.assertEqual(failures(0.25, name), 0)
            self.assertGreater(failures(0.5, name), 0, name)
            self.assertGreater(failures(1.0, name), 0, name)  # an error that does not depend on the step

    def test_known_defects_excuse_only_the_predicted_value(self) -> None:
        # The right route and quantity of a declared defect, but a wrong value that its cause does not explain.
        chain = {k: v for k, v in self.CHAIN.items() if k != "site_potentials"}
        ladder = {**chain, "lx": 2, "ly": 2, "J_perp": 0.7}
        case = h.Case("planar", 0, ladder)
        want = exact_levels(ladder)
        lost = losses(ladder, "spec")
        predicted = exact_levels({**ladder, **lost["lost_rungs"]})
        self.assertTrue(h.rejects(1e-8, want, predicted))
        for got, excused in ((predicted, True), (0.5 * (predicted + want), False), (predicted + 1e-3, False)):
            led = h.Ledger("copies", COPY_KNOWN)
            led.compare(blame(case, got, ladder, lost, 1e-8), "round_trip/spec/dict", "energy", got, want, 1e-8)
            self.assertEqual(not led.failures, excused)
        values = [np.array([v]) for v in (0.4, 0.3, 0.2)]  # raw, exact Wick value, value of TT-3
        for got, excused in ((0.2, True), (0.21, False)):
            led = h.Ledger("pairs", GROUND_KNOWN)
            compare_pair(led, case, "dmrg/py", "pair_rung_conn", [got], values, 1e-6)
            self.assertEqual(not led.failures, excused)

    def test_sampled_tpq_sees_an_error_of_ten_percent(self) -> None:
        # The pooled means of the suite above must exclude a common factor of 1.1 in each quantity, and error bars that
        # are zero or wrong by a factor of two.
        pool = getattr(TestTJThermodynamics, "pool", None)
        if h.ONLY or pool is None:
            self.skipTest("needs the results of TestTJThermodynamics")
        for name, cases in pool.ratios.items():
            of_error = name.endswith("error_bar")
            for factor in (0.0, 0.5, 2.0) if of_error else (1.1,):
                with self.subTest(name, factor=factor):
                    wrong = log_ratio(factor, 1.0) if of_error else factor
                    ratio, error = pooled_ratio([[(wrong, s) for _, s in rows] for rows in cases])
                    self.assertGreater(abs(ratio - 1.0), Z_LIMIT * error)


if __name__ == "__main__":
    unittest.main()
