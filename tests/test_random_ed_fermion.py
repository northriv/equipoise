# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized test of the correlated-fermion solvers against an independent exact diagonalization.

For each random model (`tests/random_ed_harness.py` explains seeds, replay and known defects):

- `pauli`: the full Fock-space spectrum of the Hamiltonian that the tensor-network routes start from;
- `ed`, `mps`, `camps`, `camps_u1`, `auto` through `run_experiment`, in C++ and pure Python: energy in the requested
  particle sector, gaps, and spin, density and pair correlations when the ground state is not degenerate;
- the impurity and Anderson spectral functions against the exact Lehmann sum;
- finite temperature: FTLM (three ensembles), TPQ and the twist average.

A known defect is accepted only if the wrong result equals the prediction for that defect (`AS_REPORTED`), so another
error in the same place still fails.

The exact side is `ref.FockModel`: every matrix element comes from the fermion signs of an occupation-number basis,
and every Hamiltonian is written below from the documented formula. The bond dimension is at least the exact Schmidt
rank, so MPS and CAMPS have no truncation error to excuse.
"""

from __future__ import annotations

import fnmatch
import itertools
import math
import os
import sys
import unittest
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_reference as ref  # noqa: E402
import random_ed_harness as h  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise import tpq  # noqa: E402
from equipoise.abinitio import WannierTightBinding  # noqa: E402
from equipoise.lab import SpinModelSpec, build_pauli_hamiltonian  # noqa: E402
from equipoise.multilayer_hubbard import MultilayerHubbardModel  # noqa: E402
from equipoise.verification import assert_falsifiable, batch_zscore  # noqa: E402

#: Relative energy tolerance: Lanczos and DMRG stop at about 1e-10 |E|; every model term is above 1e-2 |E|.
ENERGY_RTOL = 1e-7
#: Dense diagonalization (sector dimension up to 256 or 512) and converged Lanczos states: correlations to 1e-6.
STATE_TOL = 1e-6


# ----------------------------------------------------------------------------------------------------------
# Exact side
# ----------------------------------------------------------------------------------------------------------
class SectorModel(ref.FockModel):
    """`FockModel` on an explicit basis: filtering all 2^16 states for each sector of an 8-orbital model is slow."""

    def __init__(self, n_modes: int, terms: Sequence[Tuple[complex, Sequence[ref.Op]]], basis: Sequence[int]) -> None:
        super().__init__(0, terms)
        self.n_modes = n_modes
        self.basis = sorted(basis)
        self.index = {b: k for k, b in enumerate(self.basis)}
        self.dim = len(self.basis)

    def act(self, ops: Sequence[ref.Op], psi: np.ndarray, target: "SectorModel") -> np.ndarray:
        """Operator product applied to a state of this sector, expressed in the basis of `target`."""
        out = np.zeros(target.dim, dtype=complex)
        for k, b in enumerate(self.basis):
            new, sign = self._act(b, ops)
            if sign and new in target.index:
                out[target.index[new]] += sign * psi[k]
        return out


class Orbitals:
    """
    Hamiltonian of electrons on `n` orbitals, written term by term. Mode numbering: `(2 i, 2 i + 1)` for spin up and
    down of orbital `i`, or `i` for spinless fermions. Orbitals in `frozen` always hold one electron: they are the
    localized spins of the Kondo lattice. Orbitals in `empty` never hold one: vacancies.
    """

    def __init__(self, n: int, spinful: bool = True, frozen: Sequence[int] = (), empty: Sequence[int] = ()) -> None:
        self.n = n
        self.spinful = spinful
        self.frozen = tuple(frozen)
        self.empty = tuple(empty)
        self.terms: List[Tuple[complex, List[Tuple[int, bool]]]] = []
        self._sectors: Dict[Tuple[int, int], SectorModel] = {}
        self._diagonals: Dict[Any, np.ndarray] = {}

    def modes(self, i: int) -> Tuple[int, ...]:
        return (2 * i, 2 * i + 1) if self.spinful else (i,)

    def hop(self, i: int, j: int, t: complex, t_dn: complex | None = None) -> None:
        """`-t c_i^dag c_j + h.c.` for each spin."""
        for a, b, amp in zip(self.modes(i), self.modes(j), (t, t if t_dn is None else t_dn)):
            self.terms += ref.hop(a, b, -amp)

    def onsite(self, i: int, e_up: float, e_dn: float | None = None) -> None:
        for m, e in zip(self.modes(i), (e_up, e_up if e_dn is None else e_dn)):
            self.terms.append((e, ref.number(m)))

    def hubbard(self, i: int, u: float) -> None:
        up, dn = self.modes(i)
        self.terms.append((u, ref.number(up) + ref.number(dn)))

    def density(self, i: int, j: int, v: float) -> None:
        self.terms += ref.density_density(self.modes(i), self.modes(j), v)

    def exchange(self, i: int, j: int, jex: float) -> None:
        self.terms += ref.exchange(self.modes(i), self.modes(j), jex)

    def pair_hop(self, i: int, j: int, jp: float) -> None:
        """`J (c_iu^dag c_id^dag c_jd c_ju + h.c.)`."""
        self.terms += self.pair_transfer(i, j, jp) + self.pair_transfer(j, i, jp)

    def pair_transfer(self, i: int, j: int, amp: float = 1.0) -> List[Tuple[complex, List[Tuple[int, bool]]]]:
        (iu, id_), (ju, jd) = self.modes(i), self.modes(j)
        return [(amp, [(iu, True), (id_, True), (jd, False), (ju, False)])]

    def field(self, i: int, hz: float) -> None:
        """`-hz S_i^z`."""
        self.terms += [(-hz * c, ops) for c, ops in ref.fermion_spin(*self.modes(i), 2)]

    def _basis(self, n_up: int | None, n_dn: int | None) -> List[int]:
        """Occupation numbers with the given electrons per spin (`None`: any number)."""

        def subsets(k: int | None) -> List[Tuple[int, ...]]:
            sizes = range(self.n + 1) if k is None else [k]
            free = [i for i in range(self.n) if i not in self.empty]
            return [c for size in sizes for c in itertools.combinations(free, size)]

        if not self.spinful:
            return [sum(1 << i for i in occ) for occ in subsets(n_up)]
        out = []
        for up in subsets(n_up):
            for dn in subsets(n_dn):
                if all((i in up) != (i in dn) for i in self.frozen):
                    out.append(sum(1 << (2 * i) for i in up) + sum(2 << (2 * i) for i in dn))
        return out

    def sector(self, n_up: int, n_dn: int = 0) -> SectorModel:
        """Fixed particle numbers; the frozen orbitals count too. Spinless models use `n_up` alone."""
        key = (n_up, n_dn)
        if key not in self._sectors:
            self._sectors[key] = SectorModel(self.n * len(self.modes(0)), self.terms, self._basis(n_up, n_dn))
        return self._sectors[key]

    def level_averages(self, n_up: int, n_dn: int, terms: Sequence[Any]) -> np.ndarray:
        """`<m|A|m>` for all levels `m` of a sector, with the operator `A` given by `terms`."""
        key = (n_up, n_dn, repr(terms))
        if key not in self._diagonals:
            sector = self.sector(n_up, n_dn)
            v = sector.eigh()[1]
            self._diagonals[key] = np.einsum("ij,ij->j", v.conj(), sector.operator(terms) @ v)
        return self._diagonals[key]

    def total(self, electrons: int) -> SectorModel:
        """All states with this number of electrons, for fields that do not conserve S^z."""
        basis = [b for k in range(self.n + 1) if 0 <= electrons - k <= self.n for b in self._basis(k, electrons - k)]
        return SectorModel(2 * self.n, self.terms, basis)

    def full(self) -> SectorModel:
        """The whole Fock space."""
        return SectorModel(self.n * len(self.modes(0)), self.terms, self._basis(None, None))

    def e0(self, n_up: int, n_dn: int = 0) -> float:
        return float(self.sector(n_up, n_dn).eigh()[0][0])


class Ground:
    """Ground state of one sector and its correlations."""

    def __init__(self, orb: Orbitals, n_up: int, n_dn: int = 0) -> None:
        self.orb = orb
        self.n_up, self.n_dn = n_up, n_dn
        self.model = orb.sector(n_up, n_dn)
        self.levels, vecs = self.model.eigh()
        self.energy = float(self.levels[0])
        self.psi = vecs[:, 0]
        self.scale = max(1.0, float(np.abs(self.levels).max()))
        #: A nearly degenerate ground state has no unique correlations.
        self.unique = len(self.levels) == 1 or float(self.levels[1] - self.levels[0]) > 1e-3 * self.scale
        self._cache: Dict[Any, complex] = {}

    @property
    def gap(self) -> float:
        return float(self.levels[1] - self.levels[0])

    def mean(self, terms: Sequence[Tuple[complex, Sequence[Tuple[int, bool]]]]) -> complex:
        key = repr(terms)
        if key not in self._cache:
            self._cache[key] = sum(
                complex(c) * complex(np.vdot(self.psi, self.model.act(ops, self.psi, self.model))) for c, ops in terms
            )
        return self._cache[key]

    # Correlations of orbitals -----------------------------------------------------------------------------
    def green(self, i: int, j: int, spin: int = 0) -> complex:
        """`<c_i^dag c_j>`."""
        return self.mean([(1.0, [(self.orb.modes(i)[spin], True), (self.orb.modes(j)[spin], False)])])

    def n(self, i: int) -> float:
        return sum(self.green(i, i, s).real for s in range(len(self.orb.modes(i))))

    def sz(self, i: int) -> float:
        return 0.5 * (self.green(i, i, 0).real - self.green(i, i, 1).real)

    def docc(self, i: int) -> float:
        up, dn = self.orb.modes(i)
        return self.mean([(1.0, ref.number(up) + ref.number(dn))]).real

    def nn(self, i: int, j: int) -> float:
        return self.mean(ref.density_density(self.orb.modes(i), self.orb.modes(j), 1.0)).real

    def ss(self, i: int, j: int) -> float:
        """`<S_i . S_j>`."""
        if i == j:
            return 0.75 * (self.n(i) - 2.0 * self.docc(i))
        return self.mean(ref.exchange(self.orb.modes(i), self.orb.modes(j), 1.0)).real

    def szsz(self, i: int, j: int) -> float:
        (iu, idn), (ju, jdn) = self.orb.modes(i), self.orb.modes(j)
        if i == j:
            return 0.25 * (self.n(i) - 2.0 * self.docc(i))
        terms = [
            (0.25 * a * b, ref.number(m) + ref.number(k))
            for m, a in ((iu, 1), (idn, -1))
            for k, b in ((ju, 1), (jdn, -1))
        ]
        return self.mean(terms).real

    def pair(self, i: int, j: int) -> complex:
        """`<c_iu^dag c_id^dag c_jd c_ju>`."""
        return self.mean(self.orb.pair_transfer(i, j))

    def pair_connected(self, i: int, j: int) -> complex:
        return self.pair(i, j) - self.green(i, j, 0) * self.green(i, j, 1)

    def singlet_pair(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float]:
        """
        `Re <D_a^dag D_b>` with `D_(ij) = (c_id c_ju - c_iu c_jd) / sqrt(2) = (c_id c_ju + c_jd c_iu) / sqrt(2)`,
        raw and minus its Wick contractions `<c^dag c><c^dag c>`.
        """
        raw, wick = 0.0, 0.0
        for k, l in (a, a[::-1]):  # D_a^dag has the terms l_u^dag k_d^dag
            for m, n in (b, b[::-1]):  # D_b has the terms m_d n_u
                lu, kd, md, nu = self.orb.modes(l)[0], self.orb.modes(k)[1], self.orb.modes(m)[1], self.orb.modes(n)[0]
                raw += 0.5 * self.mean([(1.0, [(lu, True), (kd, True), (md, False), (nu, False)])]).real
                wick += 0.5 * (self.green(l, n, 0) * self.green(k, m, 1)).real
        return raw, raw - wick

    def triplet_pair(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float]:
        """`Re <c_i^dag c_j^dag c_l c_k>` for `a = (i, j)`, `b = (k, l)`, spin up: raw and minus Wick contractions."""
        (i, j), (k, l) = a, b
        ops = [(self.orb.modes(q)[0], d) for q, d in ((i, True), (j, True), (l, False), (k, False))]
        raw = self.mean([(1.0, ops)]).real
        wick = self.green(i, k) * self.green(j, l) - self.green(i, l) * self.green(j, k)
        return raw, raw - wick.real

    def addition_removal(self, mode: int) -> Tuple[np.ndarray, np.ndarray]:
        """Poles and weights of `<<c_mode; c_mode^dag>>` at T = 0: addition at `E_m - E_0`, removal at `E_0 - E_m`."""
        omega, weight = [], []
        spin = mode % 2 if self.orb.spinful else 0
        for dagger, dn in ((True, 1), (False, -1)):
            numbers = (self.n_up + dn, self.n_dn) if spin == 0 else (self.n_up, self.n_dn + dn)
            if not 0 <= numbers[spin] <= self.orb.n:
                continue
            target = self.orb.sector(*numbers)
            e, v = target.eigh()
            omega.append(dn * (e - self.energy))
            weight.append(np.abs(v.conj().T @ self.model.act([(mode, dagger)], self.psi, target)) ** 2)
        return np.concatenate(omega), np.concatenate(weight)

    def total_spin_squared(self) -> float:
        n = self.orb.n
        return sum(self.ss(i, j) for i in range(n) for j in range(n))

    def entropy(self, left: Sequence[int]) -> float:
        """Von Neumann entropy (natural logarithm) between the modes `left` and all others."""
        mask = sum(1 << m for m in left)
        rows: Dict[int, int] = {}
        cols: Dict[int, int] = {}
        entries = []
        for amplitude, b in zip(self.psi, self.model.basis):
            # Moving an occupied mode of `left` in front of the others exchanges it with the occupied ones before it.
            swaps = sum((b & ~mask & ((1 << m) - 1)).bit_count() for m in left if b >> m & 1)
            row, col = rows.setdefault(b & mask, len(rows)), cols.setdefault(b & ~mask, len(cols))
            entries.append((row, col, (-1) ** swaps * amplitude))
        table = np.zeros((len(rows), len(cols)), dtype=complex)
        for row, col, amplitude in entries:
            table[row, col] = amplitude
        weight = np.linalg.svd(table, compute_uv=False) ** 2
        weight = weight[weight > 1e-15]
        return float(-(weight * np.log(weight)).sum())

    def profile(self, f: Callable[[int], float], orbitals: Sequence[int] | None = None) -> np.ndarray:
        return np.array([f(i) for i in (range(self.orb.n) if orbitals is None else orbitals)])

    def matrix(self, f: Callable[[int, int], Any], rows: Sequence[int], cols: Sequence[int]) -> np.ndarray:
        return np.array([[f(i, j) for j in cols] for i in rows])


# ----------------------------------------------------------------------------------------------------------
# Hamiltonians, written from the documented formulas. `p` holds the keyword arguments of `SpinModelSpec`.
# ----------------------------------------------------------------------------------------------------------
def zeeman(p: Mapping[str, Any]) -> float:
    """`hz` of `-hz S^z` from `-mu_B B . (g S)` with the g tensor `diag(g_ab, g_ab, g_c)`."""
    return p.get("mu_b", 1.0) * p.get("g_c", 1.0) * p.get("B_cubic", (0.0, 0.0, 0.0))[2]


def square_bonds(lx: int, ly: int, per_x: bool, per_y: bool) -> Tuple[List, List, List]:
    """
    Bonds along x, along y and across both plaquette diagonals. Sites are numbered `x ly + y` ("rung-major" in the
    registry). A periodic direction of length 1 or 2 has no wrap bond: it would double an existing one.
    """

    def step(x: int, y: int, dx: int, dy: int) -> Tuple[int, int] | None:
        x2, y2 = x + dx, y + dy
        if not 0 <= x2 < lx:
            if not (per_x and lx > 2):
                return None
            x2 %= lx
        if not 0 <= y2 < ly:
            if not (per_y and ly > 2):
                return None
            y2 %= ly
        return x * ly + y, x2 * ly + y2

    def collect(moves: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        found = [step(x, y, dx, dy) for x in range(lx) for y in range(ly) for dx, dy in moves]
        return [b for b in found if b is not None]

    return collect([(1, 0)]), collect([(0, 1)]), collect([(1, 1), (1, -1)])


#: Range-2 bonds of a 3-site ring. Every site has two second neighbours, which are its first neighbours the other way
#: round, so there are three bonds. The single bond is the known defect TJ-15.
THREE_BONDS, ONE_BOND = ((0, 2), (1, 0), (2, 1)), ((0, 2),)


def exact_orbitals(p: Mapping[str, Any], three_ring: Sequence[Tuple[int, int]] = THREE_BONDS) -> Orbitals:
    fam = p["family"]
    per_x, per_y = p.get("bc_x") == "periodic", p.get("bc_y") == "periodic"
    hz = zeeman(p)
    vacant = p.get("vacancy_sites", ())

    if fam in ("hubbard_1d", "tv_chain_1d", "hubbard_2d"):
        if fam == "hubbard_2d":
            n = p["l1"] * p["l2"]
            legs, rungs, nnn = square_bonds(p["l1"], p["l2"], per_x, per_y)
        else:
            n = p["n_sites"]
            legs, rungs = ref.chain_bonds(n, per_x), []
            # Range-2 bonds: one per pair of sites, except that a 3-ring has them on top of its nearest-neighbour bonds.
            nnn = list(three_ring) if (per_x and n == 3) else ref.chain_bonds(n, per_x, 2)
        o = Orbitals(n, spinful=fam != "tv_chain_1d", empty=vacant)
        shift = 0.5 if fam == "tv_chain_1d" else 0.0
        t_perp = p["t"] if p.get("t_perp") is None else p["t_perp"]
        for bonds, t, v in (
            (legs, p["t"], p.get("V", 0.0)),
            (rungs, t_perp, p.get("V", 0.0)),
            (nnn, p.get("t_prime", 0.0), p.get("V_prime", 0.0)),
        ):
            for i, j in bonds:
                if i in vacant or j in vacant:
                    continue  # a site is removed together with its bonds: V (n_i - 1/2)(n_j - 1/2) as a whole
                o.hop(i, j, t)
                o.density(i, j, v)
                if shift:  # V (n_i - 1/2)(n_j - 1/2)
                    o.onsite(i, -shift * v)
                    o.onsite(j, -shift * v)
                    o.terms.append((shift**2 * v, []))
        for i in range(n):
            if o.spinful:
                o.hubbard(i, p["U"])
                o.field(i, hz)
        if p.get("impurity_site") is not None:
            o.onsite(p["impurity_site"], p["V_imp"])
        return o

    if fam == "multilayer_hubbard_2d":
        lx, ly, lz = p["l1"], p["l2"], p["n_layers"]
        o = Orbitals(lx * ly * lz)  # orbital (x ly + y) lz + layer, from the class docstring
        along_x, along_y, diagonal = square_bonds(lx, ly, per_x, per_y)
        potential = p.get("layer_potentials") or [
            p.get("delta_eps_inner", 0.0) if 0 < layer < lz - 1 else 0.0 for layer in range(lz)
        ]
        for layer in range(lz):
            for a, b in along_x + along_y:
                o.hop(a * lz + layer, b * lz + layer, p["t"])
                o.density(a * lz + layer, b * lz + layer, p.get("V_intra", 0.0))
            for a, b in diagonal:
                o.hop(a * lz + layer, b * lz + layer, p.get("t_prime", 0.0))
            for a in range(lx * ly):
                s = a * lz + layer
                o.hubbard(s, p["U"])
                o.onsite(s, potential[layer])
                o.field(s, hz)
                if layer + 1 < lz:
                    o.hop(s, s + 1, p["t_perp"])
                    o.exchange(s, s + 1, p.get("J_perp", 0.0))
                    o.density(s, s + 1, p.get("V_perp", 0.0))
        return o

    if fam == "anderson_impurity_1d":
        n = p["n_sites"]
        o = Orbitals(n)
        o.onsite(0, -0.5 * p["U"] if p.get("eps_f") is None else p["eps_f"])
        o.hubbard(0, p["U"])
        o.field(0, p.get("hz_imp", 0.0))
        o.hop(0, 1, p["V_hyb"])
        for i, j in ref.chain_bonds(n - 1, per_x):
            o.hop(i + 1, j + 1, p["t"])
        for i in range(1, n):
            o.hubbard(i, p.get("U_bath", 0.0))
            o.onsite(i, -p.get("mu", 0.0))  # class docstring: -mu_bath on the bath sites
        for i in range(n):
            o.field(i, hz)
        return o

    if fam == "kondo_lattice_1d":
        n = p["n_sites"]
        o = Orbitals(2 * n, frozen=range(n, 2 * n))  # conduction orbitals 0..n-1, localized spins n..2n-1
        for i, j in ref.chain_bonds(n, per_x):
            o.hop(i, j, p["t"])
            o.exchange(n + i, n + j, p.get("J_H", 0.0))
        for i in range(n):
            o.exchange(i, n + i, p["J_K"])
            o.hubbard(i, p.get("U_c", 0.0))
            o.field(i, hz)
            o.field(n + i, hz)
        return o

    if fam == "periodic_anderson_1d":
        n = p["n_sites"]
        o = Orbitals(2 * n)  # conduction orbitals 0..n-1, f orbitals n..2n-1
        for i, j in ref.chain_bonds(n, per_x):
            o.hop(i, j, p["t"])
            o.hop(n + i, n + j, p.get("t_f", 0.0))
        for i in range(n):
            o.hop(i, n + i, p["V_hyb"])
            o.onsite(n + i, -0.5 * p["U"] if p.get("eps_f") is None else p["eps_f"])
            o.hubbard(n + i, p["U"])
            o.field(i, hz)
            o.field(n + i, hz)
        return o

    if fam == "custom_fermion_lattice":
        meta = p["metadata"]
        n = p["n_sites"]
        o = Orbitals(n, spinful=meta["spinful"])
        for u, v, t_up, t_dn in p["custom_hoppings"]:
            o.hop(u, v, t_up, t_dn)
        for b in p["custom_bonds"]:
            if b["kind"] == "density":
                o.density(b["u"], b["v"], b["V"])
            elif b["kind"] == "exchange":
                o.exchange(b["u"], b["v"], b["J"])
            else:
                o.pair_hop(b["u"], b["v"], b["J_pair"])
        for i in range(n):
            o.onsite(i, meta["onsite_potentials"][i])
            if o.spinful:
                o.hubbard(i, meta["U_onsite"][i])
                o.field(i, hz)
        return o

    raise AssertionError(fam)


def exact_sector(p: Mapping[str, Any]) -> Tuple[int, int]:
    """
    Electrons per spin of the requested sector. Documented rules: `n_elec` alone means the lowest |S^z|, with the odd
    electron up. In the Kondo lattice the localized spins count as electrons here.
    """
    if p["family"] == "kondo_lattice_1d":
        electrons = p["n_elec"] + p["n_sites"]
        two_sz = p["two_sz"] if p.get("two_sz") is not None else electrons % 2
        return (electrons + two_sz) // 2, (electrons - two_sz) // 2
    if p.get("n_up") is None:
        if p["family"] == "tv_chain_1d" or not p.get("metadata", {}).get("spinful", True):
            return p["n_elec"], 0
        return (p["n_elec"] + 1) // 2, p["n_elec"] // 2
    return p["n_up"], p["n_down"]


# ----------------------------------------------------------------------------------------------------------
# Random models
# ----------------------------------------------------------------------------------------------------------
Draw = Tuple[Dict[str, Any], List[str]]


def signed(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi))


def boundary(rng: np.random.Generator, index: int) -> str:
    return "periodic" if index % 2 else "open"


def draw_filling(rng: np.random.Generator, n: int, max_dim: int = 400) -> Tuple[int, int]:
    """Any sector, polarized and odd ones included, with at least 2 and at most `max_dim` states."""
    options = [
        (a, b)
        for a in range(n + 1)
        for b in range(n + 1)
        if 2 <= math.comb(n, a) * math.comb(n, b) <= max_dim and a + b >= 1
    ]
    return options[int(rng.integers(len(options)))]


def pick(rng: np.random.Generator, index: int, options: Sequence[str], extra: int = 2) -> List[str]:
    """One option by turns, so that every one occurs, and up to `extra` random ones."""
    chosen = {options[index % len(options)]}
    chosen.update(str(o) for o in rng.choice(options, size=int(rng.integers(0, extra + 1)), replace=False))
    return sorted(chosen)


def draw_hubbard_1d(rng: np.random.Generator, index: int) -> Draw:
    n = (4, 3, 5, 4, 3, 5, 2)[index % 7]
    n_up, n_down = draw_filling(rng, n)
    p: Dict[str, Any] = {
        "family": "hubbard_1d",
        "n_sites": n,
        "bc_x": "periodic" if n == 2 else boundary(rng, index),  # two sites have one bond, periodic or not
        "t": signed(rng, 0.5, 1.2),
        "U": signed(rng, 0.5, 6.0),
        "n_up": n_up,
        "n_down": n_down,
    }
    tags = pick(rng, index, ("t_prime", "V", "V_prime", "field", "impurity"))
    add_hubbard_options(p, tags, rng, n)
    if n == 3 and p["bc_x"] == "periodic" and (p.get("t_prime") or p.get("V_prime")):
        tags.append("three-ring range 2")
    return p, tags


def add_hubbard_options(p: Dict[str, Any], tags: Sequence[str], rng: np.random.Generator, n: int) -> None:
    if "t_prime" in tags:
        p["t_prime"] = signed(rng, 0.2, 0.6)
    if "t_perp" in tags:
        p["t_perp"] = signed(rng, 0.2, 1.5)
    if "V" in tags:
        p["V"] = signed(rng, 0.2, 1.2)
    if "V_prime" in tags:
        p["V_prime"] = signed(rng, 0.2, 1.0)
    if "field" in tags:
        p["B_cubic"] = (0.0, 0.0, signed(rng, 0.1, 1.5))
    if "impurity" in tags:
        p["impurity_site"], p["V_imp"] = int(rng.integers(n)), signed(rng, 0.3, 3.0)


def draw_hubbard_2d(rng: np.random.Generator, index: int) -> Draw:
    l1, l2 = ((2, 2), (3, 2), (2, 3), (2, 2))[index % 4]
    n_up, n_down = draw_filling(rng, l1 * l2, 300)
    if index % 3 == 2:  # the only case with a spin gap
        n_down = n_up = int(rng.integers(1, 3)) if l1 * l2 < 6 else 1
    p: Dict[str, Any] = {
        "family": "hubbard_2d",
        "l1": l1,
        "l2": l2,
        "bc_x": str(rng.choice(["open", "periodic"])),
        "bc_y": str(rng.choice(["open", "periodic"])),
        "t": signed(rng, 0.5, 1.2),
        "U": signed(rng, 0.5, 6.0),
        "n_up": n_up,
        "n_down": n_down,
    }
    tags = pick(rng, index, ("t_perp", "t_prime", "V", "V_prime", "impurity", "field"))
    if index % 3 == 2 and "field" in tags:
        tags.remove("field")
    add_hubbard_options(p, tags, rng, l1 * l2)
    return p, tags


def draw_tv_chain(rng: np.random.Generator, index: int) -> Draw:
    n = (6, 3, 5, 4, 7, 8)[index % 6]
    p: Dict[str, Any] = {
        "family": "tv_chain_1d",
        "n_sites": n,
        "bc_x": boundary(rng, index),
        "t": signed(rng, 0.5, 1.2),
        "V": signed(rng, 0.3, 3.0),
        "n_elec": int(rng.integers(1, n)),
    }
    tags = pick(rng, index, ("t_prime", "V_prime", "impurity"))
    add_hubbard_options(p, tags, rng, n)
    if n == 3 and p["bc_x"] == "periodic" and (p.get("t_prime") or p.get("V_prime")):
        tags.append("three-ring range 2")
    return p, tags


def draw_removed_sites(rng: np.random.Generator, index: int) -> Draw:
    """Chains and ladders without one or two sites, at the ends and inside."""
    while True:
        p, tags = (draw_hubbard_1d, draw_tv_chain, draw_hubbard_2d)[index % 3](rng, int(rng.integers(420)))
        n = p["n_sites"] if "n_sites" in p else p["l1"] * p["l2"]
        gone = tuple(sorted(int(i) for i in rng.choice(n, size=1 + index // 3 % 2, replace=False)))
        electrons = [k for k in (p.get("n_up"), p.get("n_down"), p.get("n_elec")) if k is not None]
        states = math.prod(math.comb(n - len(gone), k) for k in electrons)
        if n > 3 and states > 1 and p.get("impurity_site") not in gone:
            return {**p, "vacancy_sites": gone}, [*tags, "removed"]


def draw_multilayer(rng: np.random.Generator, index: int) -> Draw:
    tags = pick(rng, index, ("J_perp", "V_perp", "V_intra", "t_prime", "layer_potentials", "delta_eps_inner", "field"))
    if "layer_potentials" in tags and "delta_eps_inner" in tags:
        tags.remove("layer_potentials")  # two ways to give the same quantity
    l1, l2, lz = ((2, 1, 2), (3, 1, 2), (2, 1, 3), (2, 2, 2), (2, 1, 2))[index % 5]
    if index % 10 == 9:
        l1, l2, lz = 2, 3, 2  # the smallest planes with a wrap bond along y; the fillings below stay small
    if "delta_eps_inner" in tags:
        l1, l2, lz = 2, 1, 3  # two layers have no inner one
    n = l1 * l2 * lz
    n_up, n_down = draw_filling(rng, n, 230)
    if index % 3 == 1:
        n_up = n_down = 1 if n > 6 else int(rng.integers(1, n // 2 + 1))
    p: Dict[str, Any] = {
        "family": "multilayer_hubbard_2d",
        "l1": l1,
        "l2": l2,
        "n_layers": lz,
        "bc_x": str(rng.choice(["open", "periodic"])),
        "bc_y": str(rng.choice(["open", "periodic"])),
        "t": signed(rng, 0.5, 1.2),
        "t_perp": signed(rng, 0.3, 1.5),
        "U": signed(rng, 0.5, 6.0),
        "n_up": n_up,
        "n_down": n_down,
    }
    if l2 == 3:
        p["bc_y"] = "periodic"
    if index % 3 == 1 and "field" in tags:
        tags.remove("field")
    for name in ("J_perp", "V_perp", "V_intra", "delta_eps_inner", "t_prime"):
        if name in tags:
            p[name] = signed(rng, 0.2, 1.5)
    if "layer_potentials" in tags:
        p["layer_potentials"] = tuple(signed(rng, 0.1, 1.5) for _ in range(lz))
    if "field" in tags:
        p["B_cubic"] = (0.0, 0.0, signed(rng, 0.1, 1.5))
    return p, tags


def draw_impurity(rng: np.random.Generator, index: int) -> Draw:
    n = (4, 4, 3, 5, 2, 5)[index % 6]
    n_up, n_down = draw_filling(rng, n, 100)
    if index % 3 == 0:
        n_up = n_down = max(1, n // 2)
    p: Dict[str, Any] = {
        "family": "anderson_impurity_1d",
        "n_sites": n,
        "bc_x": boundary(rng, index),
        "t": signed(rng, 0.5, 1.2),
        "V_hyb": signed(rng, 0.2, 1.0),
        "U": signed(rng, 0.5, 6.0),
        "n_up": n_up,
        "n_down": n_down,
    }
    tags = pick(rng, index, ("eps_f", "U_bath", "mu", "hz_imp"))
    if index % 3 == 0 and "hz_imp" in tags:
        tags.remove("hz_imp")
    for name, lo, hi in (("eps_f", 0.2, 3.0), ("U_bath", 0.3, 2.0), ("mu", 0.2, 1.0), ("hz_imp", 0.2, 1.5)):
        if name in tags:
            p[name] = signed(rng, lo, hi)
    return p, tags


def draw_kondo(rng: np.random.Generator, index: int) -> Draw:
    n = (3, 3, 2, 4)[index % 4]
    n_elec = int(rng.integers(1, 2 * n)) if n < 4 else int(rng.choice([1, 2, 6, 7]))
    largest = n + min(n_elec, 2 * n - n_elec)
    p: Dict[str, Any] = {
        "family": "kondo_lattice_1d",
        "n_sites": n,
        "bc_x": boundary(rng, index),
        "t": signed(rng, 0.5, 1.2),
        "J_K": signed(rng, 0.3, 3.0),
        "n_elec": n_elec,
    }
    tags = pick(rng, index, ("J_H", "U_c", "field", "two_sz"))
    if "J_H" in tags:
        p["J_H"] = signed(rng, 0.2, 1.0)
    if "U_c" in tags:
        p["U_c"] = signed(rng, 0.5, 4.0)
    if "field" in tags:
        p["B_cubic"] = (0.0, 0.0, signed(rng, 0.1, 1.5))
    if "two_sz" in tags:
        p["two_sz"] = int(rng.choice(np.arange(-largest + 2, largest, 2)))
        if abs(p["two_sz"]) > 1:
            tags.append("polarized")
    return p, tags


def draw_periodic_anderson(rng: np.random.Generator, index: int) -> Draw:
    n = (2, 3, 2)[index % 3]
    n_up, n_down = draw_filling(rng, 2 * n, 230)
    if index % 4 == 0:
        n_up = n_down = int(rng.integers(1, n + 1))
    p: Dict[str, Any] = {
        "family": "periodic_anderson_1d",
        "n_sites": n,
        "bc_x": boundary(rng, index),
        "t": signed(rng, 0.5, 1.2),
        "V_hyb": signed(rng, 0.2, 1.2),
        "U": signed(rng, 0.5, 6.0),
        "n_up": n_up,
        "n_down": n_down,
    }
    tags = pick(rng, index, ("t_f", "eps_f", "field"))
    if index % 4 == 0 and "field" in tags:
        tags.remove("field")
    if "t_f" in tags:
        p["t_f"] = signed(rng, 0.1, 0.6)
    if "eps_f" in tags:
        p["eps_f"] = signed(rng, 0.2, 3.0)
    if "field" in tags:
        p["B_cubic"] = (0.0, 0.0, signed(rng, 0.1, 1.5))
    return p, tags


def draw_graph(rng: np.random.Generator, index: int) -> Draw:
    """Random graph: every bond has its own amplitudes and every orbital its own U and level."""
    n = (4, 3, 5, 4)[index % 4]
    tags = pick(rng, index, ("spinless", "spin_dependent_t", "exchange", "pair_hopping", "field", "ordering"))
    if index % 5 == 4:
        tags.append("complex_t")
    spinful = "spinless" not in tags
    if not spinful:
        n += 2
        tags = [t for t in tags if t not in ("spin_dependent_t", "exchange", "pair_hopping", "field")]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = [pairs[k] for k in rng.permutation(len(pairs))[: n - 1 + int(rng.integers(0, 4))]]
    flip = [bool(rng.integers(2)) for _ in chosen]
    chosen = [(j, i) if f else (i, j) for (i, j), f in zip(chosen, flip)]

    def amplitude() -> complex | float:
        return signed(rng, 0.2, 1.2) + (1j * signed(rng, 0.2, 1.0) if "complex_t" in tags else 0.0)

    hops = []
    for i, j in chosen:
        t_up = amplitude()
        hops.append((i, j, t_up, amplitude() if "spin_dependent_t" in tags else t_up))
    if index % 3 == 2:  # the same pair of orbitals once more, in the other direction: amplitudes add up
        tags.append("repeated_bond")
        i, j, *_ = hops[0]
        t_up = amplitude()
        hops.append((j, i, t_up, amplitude() if "spin_dependent_t" in tags else t_up))
    kinds = ["density"] + [k for k in ("exchange", "pair_hopping") if k in tags]
    value = {"density": "V", "exchange": "J", "pair_hopping": "J_pair"}
    bonds = []
    for kind in kinds:
        for i, j in chosen[:: int(rng.integers(1, 3))]:
            bonds.append({"kind": kind, "u": i, "v": j, value[kind]: signed(rng, 0.2, 1.5)})
        if "repeated_bond" in tags:
            bonds.append({"kind": kind, "u": j, "v": i, value[kind]: signed(rng, 0.2, 1.5)})
    p: Dict[str, Any] = {
        "family": "custom_fermion_lattice",
        "n_sites": n,
        "custom_hoppings": hops,
        "custom_bonds": bonds,
        "optimize_1d_ordering": "ordering" in tags,
        "metadata": {
            "spinful": spinful,
            "U_onsite": [signed(rng, 0.5, 5.0) for _ in range(n)],
            "onsite_potentials": [signed(rng, 0.1, 1.5) for _ in range(n)],
        },
    }
    if spinful:
        p["n_up"], p["n_down"] = draw_filling(rng, n, 230)
    else:
        p["n_elec"] = int(rng.integers(1, n))
    if "field" in tags:
        p["B_cubic"] = (0.0, 0.0, signed(rng, 0.1, 1.5))
    return p, tags


#: generator name -> (draw function, number of cases)
GENERATORS: Dict[str, Tuple[Callable[[np.random.Generator, int], Draw], int]] = {
    "hubbard_1d": (draw_hubbard_1d, 12),
    "hubbard_2d": (draw_hubbard_2d, 8),
    "tv_chain": (draw_tv_chain, 9),
    "multilayer": (draw_multilayer, 10),
    "impurity": (draw_impurity, 9),
    "kondo": (draw_kondo, 8),
    "periodic_anderson": (draw_periodic_anderson, 8),
    "graph": (draw_graph, 12),
    "removed": (draw_removed_sites, 18),
}


# ----------------------------------------------------------------------------------------------------------
# Exact values under the names of the observables of `run_experiment`
# ----------------------------------------------------------------------------------------------------------
Values = Dict[str, Callable[[], Any]]


def on_line(items: Sequence[Any], periodic: bool, f: Callable[[Any, Any], float | None]) -> List[List[float | None]]:
    """
    `f(a, b)` for the sites or bonds `a`, `b` at the distances r = 0, 1, ... on a line: every start on a ring
    (r <= n / 2), all pairs on an open chain.
    """
    n = len(items)
    ring = periodic and n > 2
    reach = n // 2 + 1 if ring else n
    return [[f(items[i], items[(i + r) % n]) for i in range(n if ring else n - r)] for r in range(reach)]


def by_distance(lines: Sequence[Sequence[Sequence[float | None]]], first: int = 0) -> Dict[int, float]:
    """
    Mean over all pairs with the distance `first`, `first + 1`, ... on these lines. A pair with a removed site is None
    and does not count. A distance without any other pair does not appear.
    """
    found = {
        first + k: [v for line in lines for v in line[k] if v is not None] for k in range(len(lines[0]) if lines else 0)
    }
    return {r: float(np.mean(v)) for r, v in found.items() if v}


def sum_from(r_min: int, averages: Mapping[int, float]) -> float:
    return float(sum(v for r, v in averages.items() if r >= r_min))


def energy_gaps(p: Mapping[str, Any], o: Orbitals, g: Ground) -> Values:
    """Gaps with their documented definitions; a name is absent when the definition does not apply."""
    fam, hz = p["family"], zeeman(p)
    out: Values = {}
    if len(g.levels) > 1 and fam not in ("multilayer_hubbard_2d", "kondo_lattice_1d", "periodic_anderson_1d"):
        out["gap"] = lambda: g.gap
    if fam in ("multilayer_hubbard_2d", "kondo_lattice_1d", "periodic_anderson_1d") and len(g.levels) > 1:
        out["intra_sector_gap"] = lambda: g.gap
    # Spin gap: E0 with one spin more flipped up, at the same number of electrons and zero field.
    if fam == "kondo_lattice_1d":
        top = p["n_sites"] + min(p["n_elec"], 2 * p["n_sites"] - p["n_elec"])
        up, dn = max(g.n_up, g.n_dn), min(g.n_up, g.n_dn)
        if hz == 0.0 and up - dn + 2 <= top:
            out["spin_gap"] = lambda: o.e0(up + 1, dn - 1) - g.energy
        if hz == 0.0 and 1 <= p["n_elec"] <= 2 * p["n_sites"] - 1:
            # E0(N + 1) + E0(N - 1) - 2 E0(N), each at its lowest |S^z|. Convention from the code: the docstring of
            # `exact_sector_ed` still has an additional factor 1/2 (KM-4).
            total = g.n_up + g.n_dn

            def lowest(electrons: int) -> float:
                return o.e0((electrons + 1) // 2, electrons // 2)

            out["charge_gap"] = lambda: lowest(total + 1) + lowest(total - 1) - 2.0 * lowest(total)
            out["quasiparticle_gap"] = lambda: 0.5 * out["charge_gap"]()  # per added particle
    elif fam not in ("hubbard_1d", "tv_chain_1d") and o.spinful:
        zero_field = hz == 0.0 and p.get("hz_imp", 0.0) == 0.0
        if zero_field and g.n_up == g.n_dn and 0 < g.n_dn and g.n_up < o.n - len(o.empty):
            out["spin_gap"] = lambda: o.e0(g.n_up + 1, g.n_dn - 1) - g.energy
    return out


def local_values(p: Mapping[str, Any], o: Orbitals, g: Ground) -> Values:
    """Densities and local moments, which every solver reports."""
    fam, n = p["family"], o.n
    if fam in ("hubbard_1d", "hubbard_2d"):
        return {
            "local_density": lambda: g.profile(g.n),
            "double_occupancy": lambda: float(np.sum(g.profile(g.docc))) / (n - len(o.empty)),
            "local_s2_profile": lambda: g.profile(lambda i: g.ss(i, i)),
            "n_up_expectation": lambda: float(g.n_up),
            "n_down_expectation": lambda: float(g.n_dn),
        }
    if fam == "tv_chain_1d":
        return {"n_elec_expectation": lambda: float(g.n_up)}
    if fam == "multilayer_hubbard_2d":
        return {
            "site_density": lambda: g.profile(g.n),
            "site_sz": lambda: g.profile(g.sz),
            "site_double_occupancy": lambda: g.profile(g.docc),
            "layer_densities": lambda: g.profile(g.n).reshape(-1, p["n_layers"]).mean(axis=0),
            "layer_double_occupancies": lambda: g.profile(g.docc).reshape(-1, p["n_layers"]).mean(axis=0),
        }
    if fam == "anderson_impurity_1d":
        return {
            "local_density": lambda: g.profile(g.n),
            "local_sz": lambda: g.profile(g.sz),
            "local_double_occupancy": lambda: g.profile(g.docc),
        }
    if fam in ("kondo_lattice_1d", "periodic_anderson_1d"):
        c, f = range(n // 2), range(n // 2, n)
        out: Values = {
            "conduction_density_profile": lambda: g.profile(g.n, c),
            "conduction_double_occupancy_profile": lambda: g.profile(g.docc, c),
        }
        if fam == "kondo_lattice_1d":
            out["conduction_sz_profile"] = lambda: g.profile(g.sz, c)
            out["f_spin_sz_profile"] = lambda: g.profile(g.sz, f)
        else:
            out["f_density_profile"] = lambda: g.profile(g.n, f)
            out["f_double_occupancy_profile"] = lambda: g.profile(g.docc, f)
            out["f_local_moment_s2_profile"] = lambda: g.profile(lambda i: g.ss(i, i), f)
        return out
    out = {"orbital_occupancies": lambda: g.profile(g.n)}
    if o.spinful:
        out["orbital_spin_z"] = lambda: g.profile(g.sz)
        out["orbital_double_occupancies"] = lambda: g.profile(g.docc)
    return out


def correlation_values(p: Mapping[str, Any], o: Orbitals, g: Ground) -> Values:
    fam, n = p["family"], o.n
    per_x = p.get("bc_x") == "periodic"
    gone = set(o.empty)
    out: Values = {}

    def there(f: Callable[[Any, Any], float]) -> Callable[[Any, Any], float | None]:
        """`f` of two sites or of two bonds; None if one of these sites is removed."""
        return lambda a, b: None if gone & {int(i) for i in np.ravel([a, b])} else f(a, b)

    def dens_conn(i: int, j: int) -> float:
        return g.nn(i, j) - g.n(i) * g.n(j) if i != j else on_site_nn(i) - g.n(i) ** 2

    def on_site_nn(i: int) -> float:
        return g.n(i) + 2.0 * g.docc(i) if o.spinful else g.n(i)  # n^2 = n + 2 n_up n_dn

    def spin_square(orbitals: Sequence[int], component: Callable[[int, int], float] = g.ss) -> float:
        """`<S^2>` of a block of orbitals, or `<(S^z)^2>` with `component = g.szsz`."""
        return sum(component(i, j) for i in orbitals for j in orbitals)

    # The cut is in the middle of the qubits, which are the modes in order; in a chain with an odd number of spinful
    # sites it goes through the middle site. The other families cut between sites or cells.
    if fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
        out["half_cut_entropy"] = lambda: g.entropy(range(o.n * len(o.modes(0)) // 2))
    elif fam in ("multilayer_hubbard_2d", "anderson_impurity_1d"):
        out["half_cut_entropy"] = lambda: g.entropy(range(2 * (n // 2)))
    elif fam in ("kondo_lattice_1d", "periodic_anderson_1d"):
        left = [c + part for c in range(n // 4) for part in (0, n // 2)]
        out["half_cut_entropy"] = lambda: g.entropy([m for i in left for m in o.modes(i)])

    if fam in ("hubbard_1d", "tv_chain_1d"):
        links = ref.chain_bonds(n, per_x)
        links = links if len(links) == 1 else [(i, (i + 1) % n) for i in range(len(links))]

        def sites(f: Callable[[int, int], float]) -> Dict[int, float]:
            return by_distance([on_line(range(n), per_x, there(f))])

        def bonds(f: Callable[[Any, Any], float]) -> Dict[int, float]:
            return by_distance([on_line(links, per_x, there(f))])

        out["density_distances"] = lambda: list(sites(dens_conn))
        out["density_corr_conn"] = lambda: list(sites(dens_conn).values())
        for k, name in enumerate(("raw", "conn")):
            out[f"pair_triplet_pwave_{name}"] = lambda k=k: list(bonds(lambda a, b: g.triplet_pair(a, b)[k]).values())
            if fam == "hubbard_1d":
                out[f"pair_bond_singlet_{name}"] = lambda k=k: list(
                    bonds(lambda a, b: g.singlet_pair(a, b)[k]).values()
                )
        # Sums over the pairs of bonds without a common site.
        triplet, singlet = (lambda a, b: g.triplet_pair(a, b)[1]), (lambda a, b: g.singlet_pair(a, b)[1])
        out["pair_triplet_pwave_conn_nonlocal_sum"] = lambda: sum_from(2, bonds(triplet))
        if fam == "hubbard_1d":
            out["spin_zz_corr"] = lambda: list(sites(g.szsz).values())
            out["spin_dot_corr"] = lambda: list(sites(g.ss).values())
            out["pair_swave_raw"] = lambda: list(sites(lambda i, j: g.pair(i, j).real).values())
            out["pair_swave_conn"] = lambda: list(sites(lambda i, j: g.pair_connected(i, j).real).values())
            out["pair_swave_conn_nonlocal_sum"] = lambda: sum_from(1, sites(lambda i, j: g.pair_connected(i, j).real))
            out["pair_bond_singlet_conn_nonlocal_sum"] = lambda: sum_from(2, bonds(singlet))
            # Convention from the code: a block starts behind the impurity and wraps around the chain, open or not.
            # In an open chain without an impurity it starts at site 0; on a clean ring it is averaged over all starts,
            # which matters only for the defect model TJ-15, whose single bond breaks the translation symmetry.
            # A block behind a removed site (the first one) goes over the sites that are left.
            starts = [(p["impurity_site"] + 1) % n] if "impurity_site" in p else range(n) if per_x else [0]
            starts = [(min(gone) + 1) % n] if gone else starts
            orders = [[(s + k) % n for k in range(n) if (s + k) % n not in gone] for s in starts]
            for name, component in (("block_s2_profile", g.ss), ("block_sz2_profile", g.szsz)):
                out[name] = lambda component=component: [
                    float(np.mean([spin_square(order[:r], component) for order in orders]))
                    for r in range(1, n - len(gone) + 1)
                ]
    elif fam == "hubbard_2d":
        lx, ly = p["l1"], p["l2"]

        def columns(f: Callable[[int, int], float]) -> Dict[int, float]:
            """Same y, averaged over all pairs of columns at distance r."""
            return by_distance([on_line([x * ly + y for x in range(lx)], per_x, there(f)) for y in range(ly)])

        per_y = p.get("bc_y") == "periodic"
        rungs = square_bonds(lx, ly, per_x, per_y)[1]
        ring = per_x and lx > 2
        #: Rows that carry a rung `(x, y)-(x, y + 1)`, and columns that carry a leg `(x, y)-(x + 1, y)`.
        rung_rows, leg_columns = range(ly if per_y and ly > 2 else ly - 1), range(lx if ring else lx - 1)

        def rung(x: int, y: int) -> Tuple[int, int]:
            return (x % lx) * ly + y, (x % lx) * ly + (y + 1) % ly

        def leg(x: int, y: int) -> Tuple[int, int]:
            return (x % lx) * ly + y, (x + 1) % lx * ly + y

        def rung_pairs(f: Callable[[Any, Any], float]) -> Dict[int, float]:
            """Rungs in the same row, averaged over all pairs of columns at distance r."""
            return by_distance([on_line([rung(x, y) for x in range(lx)], per_x, there(f)) for y in rung_rows])

        def leg_pairs(f: Callable[[Any, Any], float]) -> Dict[int, float]:
            return by_distance([on_line([leg(x, y) for x in leg_columns], per_x, there(f)) for y in range(ly)])

        def cross_pairs(f: Callable[[Any, Any], float]) -> Dict[int, float]:
            """
            Rung and leg without a common site: the leg starts r columns behind the rung, or ends r columns before it,
            in either row of the rung.
            """
            out_r = []
            f = there(f)
            for r in range(1, (min(lx - 2, lx // 2) if ring else lx - 2) + 1):
                values = []
                for x in range(lx if ring else lx - 1 - r):
                    for y in rung_rows:
                        for row in {y, (y + 1) % ly}:
                            values.append(f(rung(x, y), leg(x + r, row)))
                            values.append(f(leg(x, row), rung(x + 1 + r, y)))
                out_r.append(values)
            return by_distance([out_r], first=1)

        def singlets(k: int) -> Callable[[Any, Any], float]:
            return lambda a, b: g.singlet_pair(a, b)[k]

        def triplets(k: int) -> Callable[[Any, Any], float]:
            return lambda a, b: g.triplet_pair(a, b)[k]

        for k, kind in enumerate(("raw", "conn")):
            out[f"pair_rung_singlet_{kind}"] = lambda k=k: list(rung_pairs(singlets(k)).values())
            out[f"pair_triplet_pwave_{kind}"] = lambda k=k: list(rung_pairs(triplets(k)).values())
            out[f"pair_leg_singlet_{kind}"] = lambda k=k: list(leg_pairs(singlets(k)).values())
            out[f"pair_rung_leg_cross_{kind}"] = lambda k=k: list(cross_pairs(singlets(k)).values())
        out["density_distances"] = lambda: list(columns(dens_conn))
        out["density_corr_conn"] = lambda: list(columns(dens_conn).values())
        out["spin_zz_corr"] = lambda: list(columns(g.szsz).values())
        out["pair_swave_raw"] = lambda: list(columns(lambda i, j: g.pair(i, j).real).values())
        out["pair_swave_conn"] = lambda: list(columns(lambda i, j: g.pair_connected(i, j).real).values())
        left = [(i, j) for i, j in rungs if not {i, j} & gone]
        out["mean_rung_sz_corr"] = lambda: float(np.mean([g.szsz(i, j) for i, j in left])) if left else 0.0
        # Sums over the pairs of sites or bonds without a common site.
        out["pair_swave_conn_nonlocal_sum"] = lambda: sum_from(1, columns(lambda i, j: g.pair_connected(i, j).real))
        out["pair_rung_singlet_conn_nonlocal_sum"] = lambda: sum_from(1, rung_pairs(singlets(1)))
        out["pair_triplet_pwave_conn_nonlocal_sum"] = lambda: sum_from(1, rung_pairs(triplets(1)))
        out["pair_leg_singlet_conn_nonlocal_sum"] = lambda: sum_from(2, leg_pairs(singlets(1)))
        out["pair_rung_leg_cross_conn_sum"] = lambda: sum_from(1, cross_pairs(singlets(1)))
    elif fam == "multilayer_hubbard_2d":
        lz = p["n_layers"]
        out["total_spin_s2"] = lambda: g.total_spin_squared()
        out["pair_onsite_swave_nonlocal_sum"] = lambda: (
            sum(g.pair_connected(i, j).real for i in range(n) for j in range(n) if i != j) / n
        )
        posts = [(i, i + 1) for i in range(n) if i % lz < lz - 1]
        in_plane = [
            b for bonds in square_bonds(p["l1"], p["l2"], per_x, p.get("bc_y") == "periodic")[:2] for b in bonds
        ]
        out["mean_interlayer_rung_spin_corr"] = lambda: float(np.mean([g.ss(a, b) for a, b in posts]))
        out["layer_nn_spin_corr"] = lambda: [
            float(np.mean([g.ss(a * lz + layer, b * lz + layer) for a, b in in_plane])) for layer in range(lz)
        ]
        out["pair_interlayer_local_rung_mean"] = lambda: float(np.mean([g.singlet_pair(a, a)[1] for a in posts]))
        # Per rung, over pairs of rungs without a common site.
        out["pair_interlayer_nonlocal_sum"] = lambda: (
            sum(g.singlet_pair(a, b)[1] for a in posts for b in posts if not set(a) & set(b)) / len(posts)
        )
    elif fam == "anderson_impurity_1d":
        out["impurity_spin_corr"] = lambda: [g.ss(0, r) for r in range(n)]
        out["cumulative_screening_s2"] = lambda: [spin_square(range(r)) for r in range(1, n + 1)]
        out["block_sz2_profile"] = lambda: [spin_square(range(r), g.szsz) for r in range(1, n + 1)]
        up, dn, both = g.green(0, 0, 0).real, g.green(0, 0, 1).real, g.docc(0)
        out["impurity_state_probabilities"] = lambda: {
            "empty": 1.0 - up - dn + both,
            "up": up - both,
            "down": dn - both,
            "double": both,
        }
        out["total_spin_s2"] = lambda: g.total_spin_squared()
    elif fam in ("kondo_lattice_1d", "periodic_anderson_1d"):
        cells = n // 2
        spins = range(cells, n)
        phase = np.arange(cells)[:, None] - np.arange(cells)[None, :]
        momenta = [2.0 * math.pi * m / cells for m in range(cells // 2 + 1)]
        links = ref.chain_bonds(cells, per_x)
        out["total_spin_s2"] = lambda: g.total_spin_squared()
        out["mean_local_kondo_singlet"] = lambda: float(np.mean([g.ss(i, cells + i) for i in range(cells)]))
        out["local_kondo_singlet_profile"] = lambda: [g.ss(i, cells + i) for i in range(cells)]
        out["mean_nn_f_spin_corr"] = lambda: float(np.mean([g.ss(cells + i, cells + j) for i, j in links]))

        def cell_ss(i: int, j: int) -> float:
            """`<(s_c + S_f)_i . (s_c + S_f)_j>` of two cells."""
            return sum(g.ss(a, b) for a in (i, cells + i) for b in (j, cells + j))

        def structure(f: Callable[[int, int], float], orbitals: Sequence[int]) -> List[float]:
            return [float(np.sum(g.matrix(f, orbitals, orbitals) * np.cos(q * phase))) / cells for q in momenta]

        out["s_ff_structure_factor"] = lambda: structure(g.ss, spins)
        out["s_tot_structure_factor"] = lambda: structure(cell_ss, range(cells))
        out["block_f_s2_profile"] = lambda: [spin_square(spins[:r]) for r in range(1, cells + 1)]
        out["block_total_s2_profile"] = lambda: [spin_square(range(r), cell_ss) for r in range(1, cells + 1)]
        if fam == "kondo_lattice_1d":
            out["s_cc_structure_factor"] = lambda: structure(g.ss, range(cells))
        if fam == "kondo_lattice_1d":  # per spin; the momentum grid is that of a ring, also for an open chain
            rdm = lambda: g.matrix(lambda i, j: 0.5 * (g.green(i, j, 0) + g.green(i, j, 1)), range(cells), range(cells))
            out["conduction_momentum_nk"] = lambda: [
                float(np.sum(rdm() * np.exp(1j * q * phase)).real) / cells for q in momenta
            ]
        else:
            out["cf_hybridization_profile"] = lambda: [
                (g.green(i, cells + i, 0) + g.green(i, cells + i, 1)).real for i in range(cells)
            ]
    elif o.spinful:
        out["total_spin_s2"] = lambda: g.total_spin_squared()
        out["double_occupancy_mean"] = lambda: float(np.mean(g.profile(g.docc)))
        rdm2 = lambda: sum(g.matrix(lambda i, j: g.green(i, j, s), range(n), range(n)) for s in (0, 1))
        out["natural_orbital_occupancies"] = lambda: np.linalg.eigvalsh(rdm2())[::-1]
    return out


def spectral_values(p: Mapping[str, Any], o: Orbitals, g: Ground, omega: np.ndarray, eta: float) -> Values:
    """The retarded `G(omega + i eta)` from the exact addition and removal poles, and `A = -Im G / pi`."""

    def green(orbital: int, spins: Sequence[int]) -> np.ndarray:
        total = np.zeros(len(omega), dtype=complex)
        for s in spins:
            pole, weight = g.addition_removal(o.modes(orbital)[s])
            total += (weight / (omega[:, None] + 1j * eta - pole)).sum(axis=1) / len(spins)
        return total

    def broadened(orbital: int, spins: Sequence[int]) -> np.ndarray:
        return -green(orbital, spins).imag / math.pi

    def first_moment() -> np.ndarray:
        poles = [g.addition_removal(m) for m in o.modes(0)]
        return np.array(sum(float(pole @ weight) for pole, weight in poles) / len(poles))

    if p["family"] == "anderson_impurity_1d":
        return {
            "greens_re_imp": lambda: green(0, (0, 1)).real,
            "greens_im_imp": lambda: green(0, (0, 1)).imag,
            "spectral_weight_sum": lambda: np.array(1.0),  # analytic: the anticommutator {c, c^dag}
            "spectral_first_moment": first_moment,
            "spectral_A_imp": lambda: broadened(0, (0, 1)),
            "spectral_A_up": lambda: broadened(0, (0,)),
            "spectral_A_down": lambda: broadened(0, (1,)),
        }
    cells = p["n_sites"]
    probe = 0 if p["bc_x"] == "periodic" and cells > 2 else cells // 2  # reported by the package as `probe_cell`
    return {
        "spectral_A_c": lambda: broadened(probe, (0, 1)),
        "spectral_A_f": lambda: broadened(cells + probe, (0, 1)),
    }


# ----------------------------------------------------------------------------------------------------------
# Exact finite temperature
# ----------------------------------------------------------------------------------------------------------
class Ensemble:
    """
    Statistical mixture of particle sectors `(n_up, n_dn)`. `unit` converts the energies of the model to meV and `mu`
    fixes the mean electron number of a grand-canonical ensemble. Several models with weights stand for a twist average:
    each has its own partition function, and all share `mu`.
    """

    def __init__(
        self, models: Sequence[Tuple[float, Orbitals]], sectors: Sequence[Tuple[int, int]], unit: float
    ) -> None:
        self.n = models[0][1].n
        self.parts = [
            (weight, [(orb, nu, nd, unit * orb.sector(nu, nd).eigh()[0]) for nu, nd in sectors])
            for weight, orb in models
        ]
        #: Energies and electron numbers of all levels of each model.
        self._levels = [
            (np.concatenate([b[3] for b in blocks]), np.concatenate([np.full(len(b[3]), b[1] + b[2]) for b in blocks]))
            for _, blocks in self.parts
        ]
        self._cache: Dict[Any, Any] = {}

    def _weights(self, k: int, beta: float, mu: float) -> Tuple[np.ndarray, float]:
        """Boltzmann weights of all levels of model `k`, and ln Z."""
        e, n = self._levels[k]
        x = -beta * (e - mu * n)
        top = float(x.max())
        w = np.exp(x - top)
        z = float(w.sum())
        return w / z, top + math.log(z)

    def _by_block(self, k: int, beta: float, mu: float) -> List[np.ndarray]:
        """The weights sector by sector, kept for the next operator at the same temperature."""
        if (k, beta, mu) not in self._cache:
            sizes = [len(b[3]) for b in self.parts[k][1]]
            self._cache[k, beta, mu] = np.split(self._weights(k, beta, mu)[0], np.cumsum(sizes)[:-1])
        return self._cache[k, beta, mu]

    def mean_n(self, beta: float, mu: float) -> float:
        return sum(
            weight * float(self._weights(k, beta, mu)[0] @ self._levels[k][1])
            for k, (weight, _) in enumerate(self.parts)
        )

    def solve_mu(self, beta: float, target: float) -> float:
        """Bisection: `<N>(mu)` increases monotonically."""
        largest = max(float(np.abs(e).max()) for _, blocks in self.parts for _, _, _, e in blocks)
        lo, hi = -2.0 * largest - 60.0 / beta, 2.0 * largest + 60.0 / beta
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.mean_n(beta, mid) < target else (lo, mid)
        return 0.5 * (lo + hi)

    def scalars(self, beta: float, mu: float = 0.0, fixed_mean_n: bool = False) -> Dict[str, float]:
        """
        Totals of the cluster: `N`, `U` (meV), entropy and heat capacity in k_B, and the variance of S^z. With
        `fixed_mean_n` the heat capacity is `dU/dT` at constant `<N>`, where `mu` follows the temperature.
        """
        out = {k: 0.0 for k in ("N", "U", "S", "ee", "en", "nn", "sz_var")}
        for k, (weight, blocks) in enumerate(self.parts):
            p, log_z = self._weights(k, beta, mu)
            e, n = self._levels[k]
            sz = np.concatenate([np.full(len(b[3]), 0.5 * (b[1] - b[2])) for b in blocks])
            u, nbar = float(p @ e), float(p @ n)
            out["N"] += weight * nbar
            out["U"] += weight * u
            out["S"] += weight * (log_z + beta * (u - mu * nbar))
            out["ee"] += weight * float(p @ (e - u) ** 2)
            out["en"] += weight * float(p @ ((e - u) * (n - nbar)))
            out["nn"] += weight * float(p @ (n - nbar) ** 2)
            out["sz_var"] += weight * float(p @ (sz - p @ sz) ** 2)
        # dU/dT at fixed <N>: eliminate d(beta mu)/dT between dU and dN = 0.
        reduced = out["ee"] - (out["en"] ** 2 / out["nn"] if fixed_mean_n and out["nn"] > 1e-14 else 0.0)
        out["C"] = beta**2 * reduced
        return out

    def by_sector(self, beta: float, mu: float, terms: Sequence[Any]) -> List[Tuple[float, complex]]:
        """`(probability, conditional average)` of every sector of every model for the operator given by `terms`."""
        out = []
        for k, (weight, blocks) in enumerate(self.parts):
            for p, (orb, nu, nd, _) in zip(self._by_block(k, beta, mu), blocks):
                prob = float(p.sum())
                mean = complex(p @ orb.level_averages(nu, nd, terms)) / prob if prob > 0.0 else 0.0
                out.append((weight * prob, mean))
        return out

    def mean(self, beta: float, mu: float, terms: Sequence[Any]) -> complex:
        return sum(p * x for p, x in self.by_sector(beta, mu, terms))


def singlet_terms(orb: Orbitals, a: Tuple[int, int], b: Tuple[int, int]) -> List[Tuple[complex, List[ref.Op]]]:
    """`D_a^dag D_b` with `D_(ij) = (c_id c_ju + c_jd c_iu) / sqrt(2)`."""
    m = orb.modes
    return [
        (0.5, [(m(l)[0], True), (m(k)[1], True), (m(q)[1], False), (m(r)[0], False)])
        for k, l in (a, a[::-1])
        for q, r in (b, b[::-1])
    ]


def singlet_wick(green: Callable[[int, int, int], complex], a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Wick contractions of `singlet_terms`; `green(i, j, s)` is `<c_is^dag c_js>`."""
    return sum(0.5 * (green(l, r, 0) * green(k, q, 1)).real for k, l in (a, a[::-1]) for q, r in (b, b[::-1]))


def all_sectors(n: int, electrons: int | None = None) -> List[Tuple[int, int]]:
    return [(a, b) for a in range(n + 1) for b in range(n + 1) if electrons is None or a + b == electrons]


#: Energy units of `energy_unit` in meV. definition: exact SI values of h, c, e and k_B.
H_SI, C_SI, E_SI = 6.62607015e-34, 299792458.0, 1.602176634e-19
UNIT_MEV = {"meV": 1.0, "K": ref.KB_MEV_PER_K, "eV": 1000.0, "cm^-1": 1000.0 * H_SI * C_SI * 100.0 / E_SI}


def exact_thermodynamics(
    ens: Ensemble,
    orb: Orbitals,
    temperatures: Sequence[float],
    ensemble: str,
    target: float,
    g_z: float,
    p: Mapping[str, Any],
    sectorwise: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Exact values with the documented normalisation: per orbital, J/(mol K) and emu/mol. `sectorwise` gives the
    connected pairing of the former defect HC-5 (fixed in v0.15.0); its tag then says what went wrong.
    """
    n = orb.n
    bonds, quads = p["bonds"], p["quads"]
    out: Dict[str, List[Any]] = {}
    for t in temperatures:
        beta = 1.0 / (ref.KB_MEV_PER_K * t)
        grand = ensemble == "grand_canonical"
        mu = ens.solve_mu(beta, target) if grand else 0.0
        s = ens.scalars(beta, mu, fixed_mean_n=grand)
        row: Dict[str, Any] = {
            "mean_electron_count": s["N"],
            "internal_energy_per_orbital_meV": s["U"] / n,
            "specific_heat_J_per_mol_K": ref.R_GAS * s["C"] / n,
            "canonical_entropy_J_per_mol_K": ref.R_GAS * s["S"] / n,
            "chi_spin_zz_emu_per_mol_orb": ref.CHI_EMU * beta * g_z**2 * s["sz_var"] / n,
        }

        def mean(*terms: Any) -> float:
            return ens.mean(beta, mu, terms).real

        def green_terms(i: int, j: int, spin: int) -> List[Any]:
            return [(1.0, [(orb.modes(i)[spin], True), (orb.modes(j)[spin], False)])]

        row["double_occupancy"] = np.mean([mean((1.0, ref.number(2 * i) + ref.number(2 * i + 1))) for i in range(n)])
        density = np.array([mean((1.0, ref.number(2 * i)), (1.0, ref.number(2 * i + 1))) for i in range(n)])
        row["orbital_density"] = density
        nn = np.array(
            [[mean(*ref.density_density(orb.modes(i), orb.modes(j), 1.0)) for j in range(n)] for i in range(n)]
        )
        for i in range(n):  # n_i^2 = n_i + 2 n_iu n_id
            nn[i, i] = density[i] + 2.0 * mean((1.0, ref.number(2 * i) + ref.number(2 * i + 1)))
        row["density_corr_raw"] = nn
        row["density_corr_conn"] = nn - np.outer(density, density)
        row["spin_bond_corr"] = [mean(*ref.exchange(orb.modes(i), orb.modes(j), 1.0)) for i, j in bonds]
        raw, conn, by_sector = [], [], []
        for q in quads:
            a, b = (q[0], q[1]), (q[2], q[3])
            pair = ens.by_sector(beta, mu, singlet_terms(orb, a, b))
            greens = {
                (i, j, s): ens.by_sector(beta, mu, green_terms(i, j, s)) for i in set(a) for j in set(b) for s in (0, 1)
            }
            raw.append(sum(w * x.real for w, x in pair))
            # Each (N_up, N_dn) sector as an ensemble of its own, with its contractions subtracted sector by sector:
            # the definition of the package for `canonical_n`.
            wicks = [singlet_wick(lambda i, j, s: greens[i, j, s][k][1], a, b) for k in range(len(pair))]
            by_sector.append(sum(w * (x.real - wick) for (w, x), wick in zip(pair, wicks)))
            # Module docstring: subtracted with the ensemble-averaged thermal one-particle density matrices.
            total = {key: sum(w * x for w, x in val) for key, val in greens.items()}
            conn.append(raw[-1] - singlet_wick(lambda i, j, s: total[i, j, s], a, b))
        row["pair_singlet_raw"] = raw
        row["pair_singlet_conn"] = by_sector if ensemble == "canonical_n" or sectorwise else conn
        for key, value in row.items():
            out.setdefault(key, []).append(value)
    return {key: np.array(value) for key, value in out.items()}


# ----------------------------------------------------------------------------------------------------------
# Ground state: every solver of `run_experiment`, the Pauli table and the model objects
# ----------------------------------------------------------------------------------------------------------
NAME = "test_random_ed_fermion"
#: Broadening of the spectral functions. It only has to resolve single poles on the reported grid.
ETA = 0.3
NOT_FROM_CPP_1D = ("local_density", "local_s2_profile", "spin_dot_corr", "block_s2_profile", "block_sz2_profile")
NOT_FROM_PYTHON_GRAPH = (
    "orbital_occupancies",
    "orbital_spin_z",
    "orbital_double_occupancies",
    "double_occupancy_mean",
    "total_spin_s2",
    "natural_orbital_occupancies",
)
#: Observables that some results do not contain at all: `(route pattern, names)`.
NOT_REPORTED = (
    ("hubbard_1d/mps/cpp", NOT_FROM_CPP_1D),
    ("hubbard_1d/camps*/cpp", NOT_FROM_CPP_1D),
    ("hubbard_2d/*/cpp", ("local_density", "local_s2_profile")),
    ("*/camps*/*", ("half_cut_entropy",)),  # taken out in `check_ground_state`
    ("periodic_anderson/mps/*", ("cf_hybridization_profile",)),
    ("periodic_anderson/camps*/*", ("cf_hybridization_profile",)),
    ("graph/mps/cpp", ("total_spin_s2", "natural_orbital_occupancies")),
    ("graph/camps*/cpp", ("total_spin_s2", "natural_orbital_occupancies")),
    ("graph/mps/py", NOT_FROM_PYTHON_GRAPH),
    ("graph/camps*/py", NOT_FROM_PYTHON_GRAPH),
)


#: Tag of a comparison whose result equals the exact answer of the model that a known defect solves instead. Any other
#: wrong value in the same place is a new error.
AS_REPORTED = "as reported"


def close(got: Any, value: Any, tol: float) -> bool:
    """Does a result equal the prediction of a known defect?"""
    try:
        a, b = np.asarray(got, dtype=complex), np.asarray(value, dtype=complex)
    except (TypeError, ValueError):
        return False
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol))


class Answers:
    """All that is compared for one model. A degenerate ground state has no unique correlations: only energies."""

    def __init__(self, p: Mapping[str, Any], o: Orbitals) -> None:
        self.p, self.o = p, o
        self.g = Ground(o, *exact_sector(p))
        self.gaps = {k: f() for k, f in energy_gaps(p, o, self.g).items()}
        self.local = {k: f() for k, f in local_values(p, o, self.g).items()} if self.g.unique else {}
        self.other = {k: f() for k, f in correlation_values(p, o, self.g).items()} if self.g.unique else {}


def fock_spectrum(table: Any) -> np.ndarray:
    """Spectrum of a package Pauli table from its published terms `(coefficient, ((qubit, letter), ...))`."""
    n = int(table.num_qubits)
    index = np.arange(1 << n)
    ham = np.zeros((1 << n, 1 << n), dtype=complex)
    for coefficient, ops in table.to_terms(tol=0.0):
        target, amplitude = index.copy(), np.full(1 << n, complex(coefficient))
        for qubit, letter in ops:
            bit = (index >> qubit) & 1
            if letter != "Z":
                target = target ^ (1 << qubit)
            amplitude = amplitude * {"X": np.ones(1 << n), "Y": 1j * (1 - 2 * bit), "Z": 1 - 2 * bit}[letter]
        ham[target, index] += amplitude
    return np.linalg.eigvalsh(ham)


def check_pauli(led: h.Ledger, case: h.Case, o: Orbitals, spec: SpinModelSpec, reported: Orbitals | None) -> None:
    """
    The Hamiltonian from which the tensor-network routes start, on the whole Fock space. `reported` is the model of a
    known defect.
    """
    route = f"{case.generator}/pauli"
    built = led.run(case, route, lambda: build_pauli_hamiltonian(spec))
    if built is None:
        return
    table, _, native = built
    if case.generator in ("impurity", "kondo", "periodic_anderson"):
        constant = [x for x in native.build_pauli_hamiltonian(penalty_weight=0.0) if isinstance(x, float)][0]
    else:
        constant = native.physical_hamiltonian_pauli_table()[0]
    # The table keeps the modes of removed sites, without any term: they double every level.
    got, want = fock_spectrum(table), np.repeat(o.full().eigh()[0], 1 << len(o.empty) * len(o.modes(0)))
    tol = 1e-10 * max(1.0, float(np.abs(want).max()))
    if reported is not None:
        wrong = reported.full().eigh()[0]
        if close(got - got.mean(), wrong - wrong.mean(), tol) and close(constant, wrong.mean(), tol):
            case = case.tagged(AS_REPORTED)
    if not led.compare(case, route, "dimension", len(got), len(want), 0):
        return
    led.compare(case, route, "spectrum without its mean", got - got.mean(), want - want.mean(), tol)
    # The table comes without the identity term, which the docstring of `build_pauli_hamiltonian` does not say.
    led.compare(case, route, "constant", constant if abs(got.mean()) < tol else got.mean(), want.mean(), tol)


def is_connected(n: int, bonds: Sequence[Tuple[int, int]]) -> bool:
    reached = {0}
    while True:
        new = {b for a, b in bonds if a in reached} | {a for a, b in bonds if b in reached}
        if new <= reached:
            return len(reached) == n
        reached |= new


def tensor_network_solvers(case: h.Case, o: Orbitals) -> List[Tuple[str, bool]]:
    """
    `(solver, use_cpp)` pairs of this case. Up to 9 qubits the exact Schmidt rank is at most 16. The solvers take turns,
    because each run costs up to a second in pure Python.
    """
    qubits = o.n * len(o.modes(0)) - len(o.frozen)
    if qubits > 9:
        return []
    if case.generator == "graph":
        movers = [b[:2] for b in case.params["custom_hoppings"]]
        movers += [(b["u"], b["v"]) for b in case.params["custom_bonds"] if b["kind"] == "pair_hopping"]
        if not is_connected(o.n, movers):
            return []  # documented: the electrons of each part stay where the start state puts them (a warning says so)
    names = ("mps", "camps", "camps_u1")
    turn = [names[(case.index + k) % 3] for k in range(3)]
    if not h.HAS_CPP:
        return [(turn[0], False)] if case.index % 2 == 0 or qubits < 8 else []
    # Pure Python beside the extension: a different solver for each family.
    k = list(GENERATORS).index(case.generator) + case.index // 4
    python = [(names[k % 3], False)] * (case.index % 4 == 1)
    return [(turn[0], True)] + [(turn[1], True)] * (case.index % 4 == 3) + python


#: Largest amplitude outside the ground state for which correlations are compared: they are then good to 2 %.
LEAK = 1e-3


def solve_tensor_network(
    spec: SpinModelSpec, solver: str, use_cpp: bool, chi: int, close_enough: float
) -> Mapping[str, Any]:
    """
    One run, and a longer one if its energy is above `close_enough` or if the certificate asks for one. Slow convergence
    is no error, and more sweeps do not repair a wrong Hamiltonian.
    """
    res: Mapping[str, Any] = {}
    for n_sweeps, n_trials in ((10, 2), (30, 5)):
        res = eq.run_experiment(
            spec,
            solver=solver,
            use_cpp=use_cpp,
            seed=3,
            chi_max=chi,
            n_sweeps=n_sweeps,
            n_trials=n_trials,
            compute_gap=False,
        )
        good = str(res["certificate"].get("eigenstate_quality")).startswith(("high", "exact"))
        if good and float(res["observables"]["energy"]) <= close_enough:
            break
    return res


def check_ground_state(led: h.Ledger, case: h.Case) -> None:
    p, gen = case.params, case.generator
    o = exact_orbitals(p)
    exact = Answers(p, o)
    # TJ-15: what the package solves instead on a 3-site ring.
    reported = Answers(p, exact_orbitals(p, ONE_BOND)) if "three-ring range 2" in case.features else None
    g = exact.g
    spec = led.run(case, f"{gen}/spec", lambda: SpinModelSpec(**p, spectral_eta=ETA))
    if spec is None:
        return
    e_tol = ENERGY_RTOL * g.scale
    if o.n * len(o.modes(0)) - len(o.frozen) <= 9:
        check_pauli(led, case, o, spec, reported.o if reported else None)

    def compare(route: str, name: str, got: Any, value: Callable[[Answers], Any], tol: float) -> bool:
        """`value` picks the quantity from the exact answers, and from those of the defect model if there is one."""
        marked, want = case, value(exact)
        if isinstance(want, Mapping):  # compare the values in a fixed order
            keys = sorted(want)
            pick, value = value, lambda answers: [pick(answers)[k] for k in keys]
            got, want = [got.get(k) for k in keys] if isinstance(got, Mapping) else got, value(exact)
        if reported is not None and close(got, value(reported), tol):
            marked = case.tagged(AS_REPORTED)
        elif name == "conduction_momentum_nk" and close(got, np.zeros(np.shape(want)), 0.0):
            marked = case.tagged(AS_REPORTED)
        return led.compare(marked, route, name, got, want, tol)

    def compare_values(route: str, obs: Mapping[str, Any], group: str, tol: float) -> None:
        for name in getattr(exact, group):
            if name not in obs and any(fnmatch.fnmatchcase(route, r) and name in names for r, names in NOT_REPORTED):
                continue
            compare(route, name, obs.get(name), lambda answers: getattr(answers, group).get(name), tol)

    def energy(answers: Answers) -> float:
        return answers.g.energy

    for cpp in h.BACKENDS:
        route = f"{gen}/ed/{h.backend_name(cpp)}"
        res = led.run(case, route, lambda: eq.run_experiment(spec, solver="ed", use_cpp=cpp, seed=3))
        if res is None:
            continue
        obs = res["observables"]
        compare(route, "energy", obs.get("energy"), energy, e_tol)
        compare_values(route, obs, "gaps", 10.0 * e_tol)  # a difference of up to four energies
        compare_values(route, obs, "local", STATE_TOL)
        compare_values(route, obs, "other", STATE_TOL)
        if gen in ("impurity", "periodic_anderson") and g.unique:
            omega = np.asarray(obs.get("omega_grid", ()), dtype=float)
            for name, f in spectral_values(p, o, g, omega, ETA).items():
                want = f()
                signal = float(np.abs(want).max(initial=0.0))
                led.compare(case, route, name, obs.get(name), want, STATE_TOL * max(1.0, signal))
        check_object(led, case, spec, o, g, cpp)

    if gen == "multilayer":
        check_layer_fields(led, case)

    res = led.run(case, f"{gen}/auto", lambda: eq.run_experiment(spec, solver="auto", seed=3))
    if res is not None:
        compare(f"{gen}/auto", "energy", res["observables"].get("energy"), energy, e_tol)

    chi = 2 ** ((o.n * len(o.modes(0)) - len(o.frozen)) // 2)
    solved = reported.g if reported is not None else g  # the model that the package solves
    single = solved.unique and len(solved.levels) > 1
    # Sweeps hardly separate levels that are closer than 1e-4 of the energy scale: any mixture of them is accepted.
    above = np.asarray(solved.levels) - solved.energy
    mixture = float(above[above < 1e-4 * g.scale].max())
    close_enough = solved.energy + (min(e_tol, LEAK**2 * solved.gap) if single else e_tol)
    for solver, cpp in tensor_network_solvers(case, o):
        route = f"{gen}/{solver}/{h.backend_name(cpp)}"
        res = led.run(case, route, lambda: solve_tensor_network(spec, solver, cpp, chi, close_enough))
        if res is None:
            continue
        obs = dict(res["observables"])
        if solver != "mps":
            # The Clifford gates of CAMPS take entanglement out of the matrix-product state; its entropy is not that of
            # the electrons.
            obs.pop("half_cut_entropy", None)
        if compare(route, "energy", obs.get("energy"), energy, e_tol + mixture) and single:
            # An energy error dE leaves at most the weight dE / gap outside the ground state. It moves an operator of
            # norm M by at most 2 M sqrt(dE / gap): M = 2 for the local values, and M = 12 for S^2 of six orbitals, the
            # largest operator among the others. Energies are reported to 1e-10.
            leak = math.sqrt(max(float(obs["energy"]) - solved.energy, 1e-10) / solved.gap)
            if leak > LEAK:
                continue
            compare_values(route, obs, "local", STATE_TOL + 4.0 * leak)
            compare_values(route, obs, "other", STATE_TOL + 24.0 * leak)


def check_layer_fields(led: h.Ledger, case: h.Case) -> None:
    """`layer_fields` of `MultilayerHubbardModel`, a Zeeman field per layer that no specification reaches."""
    p = case.params
    fields = [0.3 * (-1) ** layer * (layer + 1 + 0.1 * case.index) for layer in range(p["n_layers"])]
    o = exact_orbitals(p)
    for i in range(o.n):
        o.field(i, fields[i % p["n_layers"]])
    g = Ground(o, *exact_sector(p))
    renamed = {"l1": "lx", "l2": "ly"}
    options = {renamed.get(k, k): v for k, v in p.items() if k not in ("family", "B_cubic")}
    model = MultilayerHubbardModel(**options, hz=zeeman(p), layer_fields=fields)
    temperature = g.scale / 10.0 / ref.KB_MEV_PER_K
    exact = Ensemble([(1.0, o)], [(g.n_up, g.n_dn)], 1.0).scalars(1.0 / (ref.KB_MEV_PER_K * temperature))
    for cpp in h.BACKENDS:
        route = f"multilayer/layer_fields/{h.backend_name(cpp)}"
        res = led.run(case, route, lambda: model.exact_sector_ed(use_cpp=cpp))
        if res is not None:
            led.compare(case, route, "energy", res["energy"], g.energy, ENERGY_RTOL * g.scale)
            if g.unique:
                led.compare(case, route, "site_sz", res["site_sz"], g.profile(g.sz), STATE_TOL)
        hot = led.run(
            case,
            route,
            lambda: tpq.run_fermion_tpq_thermodynamics(model, [temperature], method="exact_sector", use_cpp=cpp),
        )
        if hot is not None:
            u = hot.internal_energy_per_orbital_meV[0] * o.n
            led.compare(case, route, "thermal energy", u, exact["U"], ENERGY_RTOL * g.scale)


def check_object(led: h.Ledger, case: h.Case, spec: SpinModelSpec, o: Orbitals, g: Ground, cpp: bool) -> None:
    """Matrices and gaps that the model objects return but `run_experiment` does not report."""
    gen, p = case.generator, case.params
    route = f"{gen}/object/{h.backend_name(cpp)}"
    want: Dict[str, Any] = {}
    options: Dict[str, Any] = {}
    n = o.n
    if gen == "multilayer":
        model = spec.to_multilayer_hubbard_model()
        rungs = [(i, i + 1) for i in range(n) if i % p["n_layers"] < p["n_layers"] - 1]
        if g.unique:
            want["spin_corr_matrix"] = g.matrix(g.ss, range(n), range(n))
            for k, name in enumerate(("raw", "conn")):
                want[f"pair_interlayer_rung_matrix_{name}"] = [[g.singlet_pair(a, b)[k] for b in rungs] for a in rungs]
            # Rows and columns follow the bond list of the model, which must hold the bonds of the exact side.
            in_plane = [tuple(b[:2]) for b in model.intralayer_nn_bonds()]
            sides = square_bonds(p["l1"], p["l2"], p["bc_x"] == "periodic", p["bc_y"] == "periodic")
            lz = p["n_layers"]
            expected = {frozenset((a * lz + z, b * lz + z)) for a, b in sides[0] + sides[1] for z in range(lz)}
            found = [sorted(b) for b in {frozenset(b) for b in in_plane}]
            led.compare(case, route, "bond list", sorted(found), sorted(sorted(b) for b in expected), 0)
            want["pair_intralayer_bond_matrix_conn"] = [[g.singlet_pair(a, b)[1] for b in in_plane] for a in in_plane]
        total = g.n_up + g.n_dn
        needed = [((m + 1) // 2, m // 2) for m in (total + 1, total - 1, total)]  # each at its lowest |S^z|
        largest = max(math.comb(n, a) * math.comb(n, b) for a, b in needed)
        options["compute_charge_gap"] = zeeman(p) == 0.0 and total + 1 <= 2 * n and largest <= 400
        if options["compute_charge_gap"]:
            plus, minus, same = (o.e0(a, b) for a, b in needed)
            want["charge_gap"] = plus + minus - 2.0 * same
    elif gen in ("kondo", "periodic_anderson"):
        model = spec.to_kondo_lattice_model() if gen == "kondo" else spec.to_periodic_anderson_model()
        c, f = range(n // 2), range(n // 2, n)
        if g.unique:
            want["c_ff_matrix"] = g.matrix(g.ss, f, f)
            want["c_cc_matrix"] = g.matrix(g.ss, c, c)
            want["c_cf_matrix"] = g.matrix(g.ss, c, f)
    elif gen == "graph" and o.spinful:
        model = spec.to_fermion_graph()
        options["compute_charge_gap"] = True
        if 1 <= g.n_up < n:  # definition from the code: an up electron is added and removed
            want["mott_charge_gap"] = o.e0(g.n_up + 1, g.n_dn) + o.e0(g.n_up - 1, g.n_dn) - 2.0 * g.energy
        if g.unique:
            want["orbital_occupancies"] = g.profile(g.n)
            if cpp:
                options["compute_pair_corr"] = True
                want["spin_corr_matrix"] = g.matrix(g.ss, range(n), range(n))
                want["pair_onsite_swave_conn_matrix"] = g.matrix(
                    lambda i, j: g.pair_connected(i, j).real, range(n), range(n)
                )
    if not want:
        return
    res = led.run(case, route, lambda: model.exact_sector_ed(use_cpp=cpp, **options))
    if res is None:
        return
    for name, value in want.items():
        tol = 10.0 * ENERGY_RTOL * g.scale if name.endswith("gap") else STATE_TOL
        led.compare(case, route, name, res.get(name), value, tol)


# ----------------------------------------------------------------------------------------------------------
# Finite temperature
# ----------------------------------------------------------------------------------------------------------
#: Exact-sector thermodynamics is dense linear algebra: relative to the largest level, R, or the value itself.
THERMAL_RTOL = 1e-6
G_Z = 2.3
#: Results that refer to orbital numbers, or to the orbitals of a probe.
BY_ORBITAL = (
    "orbital_density",
    "density_corr_raw",
    "density_corr_conn",
    "spin_bond_corr",
    "pair_singlet_raw",
    "pair_singlet_conn",
)
#: Fields of the FTLM result that the TPQ result does not have.
NOT_FROM_TPQ = ("mean_electron_count", "chi_spin_zz_emu_per_mol_orb", "density_corr_raw", "density_corr_conn")
#: Families with a finite-temperature route. The graph is drawn more often: it has the most parameters.
THERMAL_DRAWS = (draw_hubbard_1d, draw_graph, draw_multilayer, draw_graph, draw_hubbard_2d)


def draw_small_spinful(rng: np.random.Generator, index: int, least: int, most: int, smallest_sector: int) -> Draw:
    """A model of the ground-state generators with `least` to `most` spinful orbitals and a sector that is not tiny."""
    draw = THERMAL_DRAWS[index % len(THERMAL_DRAWS)]
    while True:
        p, tags = draw(rng, int(rng.integers(420)))
        o = exact_orbitals(p)
        if not o.spinful or not least <= o.n <= most or "three-ring range 2" in tags:
            continue
        if index % 10 == 3:  # a tree whose sites are not in order along it, so that the internal order differs
            bonds = [b[:2] for b in p["custom_hoppings"]]
            if "ordering" not in tags or len(bonds) != o.n - 1 or max(abs(i - j) for i, j in bonds) < 2:
                continue
        if o.sector(*exact_sector(p)).dim >= smallest_sector:
            return p, tags


def draw_thermal(rng: np.random.Generator, index: int) -> Draw:
    p, tags = draw_small_spinful(rng, index, 2, 4, 2)
    n = exact_orbitals(p).n
    unit = ("meV", "K", "eV", "cm^-1")[index % 4]
    sites = [int(i) for i in rng.permutation(n)]
    probes = {
        "model": p,
        "energy_unit": unit,
        # From far below to above the couplings, which are of order 1.
        "temperatures": [float(x) * UNIT_MEV[unit] / ref.KB_MEV_PER_K for x in (0.08, 0.4, 1.5, 8.0)],
        "bonds": [(sites[0], sites[1]), (sites[-1], sites[0])],
        # Overlapping pairs and a pair with itself; four different orbitals when there are four.
        "quads": [(sites[0], sites[1], sites[1 % n], sites[-1]), (sites[0], sites[1], sites[0], sites[1])]
        + ([tuple(sites)] if n == 4 else []),
        "electrons": int(rng.integers(1, 2 * n)),
        "mean_electrons": float(rng.uniform(0.3, 2 * n - 0.3)),
    }
    return probes, tags + [p["family"]]


#: A prediction for a known defect: the tags that its results get, and the values.
Prediction = Tuple[Tuple[str, ...], Mapping[str, Any]]


def in_internal_order(
    values: Callable[[Mapping[str, Any]], Dict[str, np.ndarray]], q: Mapping[str, Any], order: Sequence[int]
) -> Dict[str, np.ndarray]:
    """
    RE-20: probe `i` reads orbital `order[i]`, and result `i` belongs to it. `values` gives the exact
    results for a set of probes.
    """
    moved = {**q, **{k: [tuple(order[i] for i in probe) for probe in q[k]] for k in ("bonds", "quads")}}
    out = values(moved)
    out["orbital_density"] = out["orbital_density"][:, order]
    for name in ("density_corr_raw", "density_corr_conn"):
        out[name] = out[name][:, order][:, :, order]
    return {k: v for k, v in out.items() if k in BY_ORBITAL}


def compare_thermal(
    led: h.Ledger,
    case: h.Case,
    route: str,
    res: Any,
    want: Mapping[str, Any],
    e_scale: float,
    predictions: Sequence[Prediction] = (),
) -> None:
    tol = {
        "internal_energy_per_orbital_meV": THERMAL_RTOL * e_scale,
        # beta^2 Var(E) takes the difference of squares, so a relative energy error counts (beta E)^2 times.
        "specific_heat_J_per_mol_K": THERMAL_RTOL * ref.R_GAS,
        "canonical_entropy_J_per_mol_K": THERMAL_RTOL * ref.R_GAS,
    }
    for name, value in want.items():
        got = getattr(res, name, None)
        if got is None and route.startswith("tpq") and name in NOT_FROM_TPQ:
            continue
        signal = THERMAL_RTOL * float(np.abs(value).max()) if name.startswith("chi") else THERMAL_RTOL
        label = name + " (by orbital)" * (name in BY_ORBITAL)
        limit = tol.get(name, max(signal, 1e-14))
        marked = case
        for tags, wrong in predictions:
            if name in wrong and close(got, wrong[name], limit):
                marked = case.tagged(*tags)
                break
        led.compare(marked, route, label, got, value, limit)


def internal_order(spec: SpinModelSpec, n: int) -> List[int] | None:
    """
    `order[i]` is the orbital at place `i` of the internal order that a graph model has chosen, or None if the model
    keeps the order. It is read from the package only to predict a known defect; the exact side does not use it.
    """
    if spec.family != "custom_fermion_lattice":
        return None
    order = [int(i) for i in np.argsort(spec.to_fermion_graph().orig_to_mps)]
    return order if order != list(range(n)) else None


def check_thermal(led: h.Ledger, case: h.Case) -> None:
    """FTLM in its three ensembles and TPQ, both with sectors small enough for their exact branch."""
    q = case.params
    p = q["model"]
    o = exact_orbitals(p)
    unit = UNIT_MEV[q["energy_unit"]]
    temperatures = q["temperatures"]
    spec = SpinModelSpec(**p)
    order = internal_order(spec, o.n)
    levels = np.concatenate([o.sector(a, b).eigh()[0] for a, b in all_sectors(o.n)])
    e_scale = unit * float(np.abs(levels).max())
    common = dict(energy_unit=q["energy_unit"], spin_probe_bonds=q["bonds"], pair_probe_quads=q["quads"])

    def expected(ensemble: str, target: float | None) -> Tuple[Dict[str, np.ndarray], List[Prediction]]:
        """The exact values, and what the known defects make of them."""
        sectors = {
            "fixed_sector": [exact_sector(p)],
            "canonical_n": all_sectors(o.n, target),
            "grand_canonical": all_sectors(o.n),
        }[ensemble]
        mixture = Ensemble([(1.0, o)], sectors, unit)

        def values(probes: Mapping[str, Any], sectorwise: bool = False) -> Dict[str, np.ndarray]:
            return exact_thermodynamics(mixture, o, temperatures, ensemble, target or 0, G_Z, probes, sectorwise)

        name, predictions = "pair_singlet_conn", []
        if ensemble == "grand_canonical":
            predictions.append((("sector by sector",), {name: values(q, True)[name]}))
            if order:
                both = in_internal_order(lambda probes: values(probes, True), q, order)
                predictions.append((("sector by sector", "internal order"), {name: both[name]}))
        if order:
            predictions.append((("internal order",), in_internal_order(values, q, order)))
        return values(q), predictions

    fixed = expected("fixed_sector", None)
    for cpp in h.BACKENDS:
        route = f"tpq_exact/{h.backend_name(cpp)}"
        res = led.run(
            case,
            route,
            lambda: tpq.run_fermion_tpq_thermodynamics(
                spec, temperatures, method="exact_sector", use_cpp=cpp, **common
            ),
        )
        if res is not None:
            compare_thermal(led, case, route, res, fixed[0], e_scale, fixed[1])
    for ensemble, target in (
        ("fixed_sector", None),
        ("canonical_n", q["electrons"]),
        ("grand_canonical", q["mean_electrons"]),
    ):
        route = f"ftlm/{ensemble}"
        res = led.run(
            case,
            route,
            lambda: tpq.run_fermion_ftlm_thermodynamics(
                spec, temperatures, ensemble=ensemble, target_n_elec=target, g_z=G_Z, **common
            ),
        )
        if res is not None:
            want, predictions = fixed if ensemble == "fixed_sector" else expected(ensemble, target)
            compare_thermal(led, case, route, res, want, e_scale, predictions)


# Sampled routes -------------------------------------------------------------------------------------------
N_BATCHES = 16
#: Upper bound of the number of stochastic comparisons at the default number of cases, which a test below checks:
#: 4 models with 7 quantities from C++ TPQ, 6 from FTLM and 4 from FTLM in all spin sectors, and 7 from Python TPQ once.
N_STOCHASTIC = 80


def student_t_limit(probability: float, dof: int) -> float:
    """`t` with `P(|T| > t) = probability` for Student's distribution, by integrating its density."""
    # t = sqrt(dof) tan(a) turns the density into cos(a)^(dof - 1).
    a = np.linspace(0.0, math.pi / 2, 400001)
    density = np.cos(a) ** (dof - 1)
    tail = np.cumsum((density / density.sum())[::-1])[::-1]
    return math.sqrt(dof) * math.tan(a[int(np.argmax(tail < probability))])


#: False alarms below 1e-4 for all stochastic comparisons together (Bonferroni). A pooled z over correlated temperatures
#: has at most the tail of a single one. The factor 2 pays for the stopping rule in `check_sampled`: it prefers runs
#: with a small error bar, which raises the rate of false alarms by a fifth in a simulation with normal noise.
Z_LIMIT = student_t_limit(0.5e-4 / (N_STOCHASTIC * h.CASE_FACTOR), N_BATCHES - 1)
#: A 10 % error of the pooled signal has to be visible, with at most this number of random vectors per run.
POWER = 0.10
MAX_SAMPLES = 1024
#: Natural size of a correlation, (S^z)^2 of one electron. For one that happens to be smaller, the visible error is 10 %
#: of this value; a relative limit would cost any number of samples.
NATURAL_SIGNAL = 0.25
#: Rounding error of a result, relative to its size: some thousand operations in double precision.
ROUNDING = 1e-12
SAMPLED_SCALARS = (
    "internal_energy_per_orbital_meV",
    "specific_heat_J_per_mol_K",
    "canonical_entropy_J_per_mol_K",
)
SAMPLED_CORRELATIONS = ("double_occupancy", "orbital_density", "spin_bond_corr", "pair_singlet_raw")
#: Reported error bars. The variance of 16 runs is below 1/16 of the true one with a probability below 1e-6
#: (chi-squared with 15 degrees of freedom), so a factor 4 between error bar and scatter is no accident.
ERROR_FIELDS = (
    ("internal_energy_per_orbital_meV", "internal_energy_err_meV"),
    ("specific_heat_J_per_mol_K", "specific_heat_err_J_per_mol_K"),
)


def draw_sampled(rng: np.random.Generator, index: int) -> Draw:
    p, tags = draw_small_spinful(rng, index, 4, 4, 16)
    sites = tuple(int(i) for i in rng.permutation(4))
    probes = {
        "model": p,
        "temperatures": [x / ref.KB_MEV_PER_K for x in (0.7, 1.4, 2.8)],
        "bonds": [sites[:2], sites[2:]],
        "quads": [sites, sites[:2] * 2],
    }
    return probes, tags + [p["family"]]


def z_score(batch: Sequence[np.ndarray], want: np.ndarray) -> Tuple[float, float]:
    """
    Deviation of the mean from `want` in units of its standard error, pooled over all values, and that error.

    A symmetry can fix a value for every random vector (one electron per orbital in a particle-hole symmetric model).
    Then scatter and deviation are both rounding errors, and their ratio means nothing: the error has a lower limit.
    """
    spread = float(np.linalg.norm(np.std(batch, axis=0, ddof=1))) / math.sqrt(len(batch))
    rounding = ROUNDING * max(float(np.linalg.norm(want)), NATURAL_SIGNAL)
    if spread > rounding:
        return batch_zscore(batch, want)["z"], spread
    return float(np.linalg.norm(np.mean(batch, axis=0) - want)) / rounding, rounding


def check_sampled(led: h.Ledger, case: h.Case) -> None:
    """The random-vector branches, in units of the standard error of 16 independent seeds."""
    q = case.params
    p, temperatures = q["model"], q["temperatures"]
    o = exact_orbitals(p)
    spec = SpinModelSpec(**p)
    electrons = sum(exact_sector(p))
    probes = dict(spin_probe_bonds=q["bonds"], pair_probe_quads=q["quads"])
    order = internal_order(spec, o.n)

    def values(ensemble: str, picked: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        sectors = [exact_sector(p)] if ensemble == "fixed_sector" else all_sectors(o.n, electrons)
        mixture = Ensemble([(1.0, o)], sectors, 1.0)
        return exact_thermodynamics(mixture, o, temperatures, ensemble, electrons, G_Z, picked)

    fixed = values("fixed_sector", q)
    reported = in_internal_order(lambda picked: values("fixed_sector", picked), q, order) if order else {}

    def tpq_run(cpp: bool, seed: int, samples: int) -> Any:
        return tpq.run_fermion_tpq_thermodynamics(
            spec, temperatures, method="tpq", ensemble="ctpq", n_samples=samples, seed=seed, use_cpp=cpp, **probes
        )

    def ftlm_run(ensemble: str, seed: int, samples: int) -> Any:
        one = ensemble == "fixed_sector"
        return tpq.run_fermion_ftlm_thermodynamics(
            spec,
            temperatures,
            ensemble=ensemble,
            target_n_elec=None if one else electrons,
            g_z=G_Z,
            exact_dim_threshold=1,
            n_samples=samples,
            seed=seed,
            compute_observables=one,  # they cost five times the rest
            **probes,
        )

    # The heat capacity needs the most samples. FTLM takes it from the cheap run over all spin sectors, which has the
    # weights of the sectors and the susceptibility as well.
    summed = {k: v for k, v in values("canonical_n", q).items() if k in SAMPLED_SCALARS or k.startswith("chi")}
    correlations = {k: fixed[k] for k in SAMPLED_CORRELATIONS + SAMPLED_SCALARS if not k.startswith("specific_heat")}
    routes: Dict[str, Tuple[Callable[[int, int], Any], Dict[str, np.ndarray]]] = {
        "ftlm_sampled/fixed_sector": (lambda *a: ftlm_run("fixed_sector", *a), correlations),
        "ftlm_sampled/canonical_n": (lambda *a: ftlm_run("canonical_n", *a), summed),
    }
    for cpp in h.BACKENDS:
        if cpp or case.index % 5 == 0:  # pure Python only for the chains: other models take many seconds
            routes[f"tpq_sampled/{h.backend_name(cpp)}"] = (
                lambda seed, samples, cpp=cpp: tpq_run(cpp, seed, samples),
                {k: fixed[k] for k in SAMPLED_SCALARS + SAMPLED_CORRELATIONS},
            )
    for route, (call, want) in routes.items():

        def allowed_noise(name: str) -> float:
            natural = NATURAL_SIGNAL * math.sqrt(want[name].size) if name in SAMPLED_CORRELATIONS else 0.0
            return POWER * max(float(np.linalg.norm(want[name])), natural)

        # The number of samples follows from the error bar alone, never from the deviation.
        # FTLM treats the lowest levels exactly, and the random vectors add only a few 0.01 to S_i.S_j. With 16 of them
        # the limit for the deviation is about 0.01, so that a wrong share of theirs shows as well.
        samples = 16 if route == "ftlm_sampled/fixed_sector" and case.index % 4 == 0 else 4
        while True:
            batch = led.run(case, route, lambda: [call(1000 * k + 17, samples) for k in range(N_BATCHES)])
            if batch is None:
                break
            runs = {name: [np.asarray(getattr(r, name)) for r in batch] for name in want}
            scores = {name: z_score(runs[name], want[name]) for name in want}
            excess = float(np.max([Z_LIMIT * scores[name][1] / allowed_noise(name) for name in want]))
            if not excess > 1.0:  # NaN as well: it fails as a z score
                break
            # The error falls as 1 / sqrt(samples); 30 % more because it is known only roughly.
            samples = math.ceil(samples * max(2.0, 1.3 * excess**2))
            if samples > MAX_SAMPLES:
                led.compare(case, route, "power of the test (error bar / limit)", excess, 0.0, 1.0)
                batch = None
                break
        for name in want if batch else ():
            marked = case
            if name in reported and z_score(runs[name], reported[name])[0] <= Z_LIMIT:
                marked = case.tagged("internal order")
            label = f"{name} z score" + " (by orbital)" * (name in BY_ORBITAL)
            led.compare(marked, route, label, scores[name][0], 0.0, Z_LIMIT)
        for name, field in [e for e in ERROR_FIELDS if e[0] in want] if batch else ():
            # The reported error bar of one run against the scatter of the 16 runs, both pooled over the temperatures.
            scatter = float(np.linalg.norm(np.std(runs[name], axis=0, ddof=1)))
            reported_bar = math.sqrt(float(np.mean([np.sum(np.square(getattr(r, field))) for r in batch])))
            led.compare(case, route, f"{field} (log of ratio)", math.log(reported_bar / scatter), 0.0, math.log(4.0))


# Twist average --------------------------------------------------------------------------------------------
def draw_twisted(rng: np.random.Generator, index: int) -> Draw:
    """Random tight-binding model `H(R)` on a small cluster, with every option of the twist average."""
    shape, orbitals = (((3,), 1), ((2,), 2), ((2, 2), 1), ((1, 3), 1), ((4,), 1), ((1,), 2))[index % 6]
    dim = len(shape)
    tags = pick(rng, index, ("complex_hr", "field", "ndegen", "open_axis", "fermi_level", "long_range"))
    hop_scale = 1.0

    def matrix() -> np.ndarray:
        m = rng.normal(size=(orbitals, orbitals)) * hop_scale
        return m + 1j * rng.normal(size=(orbitals, orbitals)) * 0.6 if "complex_hr" in tags else m + 0j

    onsite = matrix()
    blocks = {(0, 0, 0): 0.5 * (onsite + onsite.conj().T)}
    vectors = [(1, 0, 0)] + ([(0, 1, 0), (1, -1, 0)] if dim == 2 else [])
    if "long_range" in tags:
        vectors.append((2, 0, 0))
    for v in vectors:
        blocks[v] = matrix()
        blocks[tuple(-x for x in v)] = blocks[v].conj().T
    order = [list(blocks)[k] for k in rng.permutation(len(blocks))]
    degeneracy = {v: int(rng.integers(1, 4)) if "ndegen" in tags else 1 for v in blocks}
    for v in blocks:
        degeneracy[tuple(-x for x in v)] = degeneracy[v]
    bc = [str(rng.choice(["open", "periodic"])) if "open_axis" in tags else "periodic" for _ in shape]
    n = math.prod(shape) * orbitals
    p = {
        "shape": shape,
        "bc": bc,
        "n_twist_grid": [int(rng.integers(1, 4)) if b == "periodic" else 1 for b in bc],
        "r_vectors": order,
        "ndegen": [degeneracy[v] for v in order],
        "h_r": [blocks[v] for v in order],
        "fermi": signed(rng, 0.2, 1.0) if "fermi_level" in tags else 0.0,
        "hubbard_u": [signed(rng, 0.5, 5.0) for _ in range(orbitals)],
        "hz": signed(rng, 0.2, 1.2) if "field" in tags else 0.0,
        "target_density": float(rng.uniform(0.3, 2 * n - 0.3)) / math.prod(shape),
        "temperatures": [x / ref.KB_MEV_PER_K for x in (0.15, 0.6, 2.0, 7.0)],
    }
    return p, tags


def twisted_orbitals(p: Mapping[str, Any], twist: Sequence[float]) -> Orbitals:
    """
    Docstring of `WannierTightBinding`: `H = sum H_mn(R) / ndegen(R) c_(m,r)^dag c_(n,r+R)`. A step across the boundary
    of the cluster takes the factor `exp(i twist)` per crossing. Cells are numbered in C order here: the comparison uses
    totals, for which the order does not matter.
    """
    shape, m = tuple(p["shape"]), len(p["hubbard_u"])
    cells = list(itertools.product(*(range(s) for s in shape)))
    o = Orbitals(len(cells) * m)
    for a, cell in enumerate(cells):
        for r, deg, block in zip(p["r_vectors"], p["ndegen"], p["h_r"]):
            target = [c + int(d) for c, d in zip(cell, r)]
            crossings = [t // s for t, s in zip(target, shape)]
            if any(w and b == "open" for w, b in zip(crossings, p["bc"])):
                continue
            phase = np.exp(1j * sum(w * phi for w, phi in zip(crossings, twist)))
            b = cells.index(tuple(t % s for t, s in zip(target, shape)))
            for x in range(m):
                for y in range(m):
                    for spin in (0, 1):  # -R is in the list too, so no Hermitian conjugate is added
                        ops = [(o.modes(a * m + x)[spin], True), (o.modes(b * m + y)[spin], False)]
                        o.terms.append((complex(block[x][y]) / deg * phase, ops))
        for x in range(m):
            o.hubbard(a * m + x, p["hubbard_u"][x])
            o.onsite(a * m + x, -p["fermi"])  # energies count from the Fermi level (`shift_fermi=True`)
            o.field(a * m + x, p["hz"])
    return o


def check_twisted(led: h.Ledger, case: h.Case) -> None:
    p, route = case.params, "twist_average"
    m, cells = len(p["hubbard_u"]), math.prod(p["shape"])
    axes = [
        [2.0 * math.pi * (k + 0.5) / grid for k in range(grid)] if b == "periodic" else [0.0]
        for grid, b in zip(p["n_twist_grid"], p["bc"])
    ]
    twists = list(itertools.product(*axes))
    models = [(1.0 / len(twists), twisted_orbitals(p, t)) for t in twists]
    exact = Ensemble(models, all_sectors(cells * m), 1.0)
    separate = [Ensemble([(1.0, orb)], all_sectors(cells * m), 1.0) for _, orb in models]
    momenta = [
        [2.0 * math.pi * int(k) / size for k, size in zip(ks, p["shape"])]
        for ks in itertools.product((0, 1), repeat=len(p["shape"]))
    ]
    wtb = WannierTightBinding(
        num_wann=m,
        r_vectors=np.array(p["r_vectors"]),
        ndegen=np.array(p["ndegen"]),
        h_r_meV=np.array(p["h_r"]),
        orbital_site_indices=list(range(m)),
        orbital_labels=[f"w{k}" for k in range(m)],
        fermi_energy_meV=p["fermi"],
    )
    res = led.run(
        case,
        route,
        lambda: tpq.run_twist_averaged_fermion_thermodynamics(
            wtb,
            temperatures_K=p["temperatures"],
            shape=p["shape"],
            n_twist_grid=p["n_twist_grid"],
            target_density=p["target_density"],
            bc=p["bc"],
            hubbard_u=p["hubbard_u"],
            hz=p["hz"],
            g_z=G_Z,
            structure_factor_q_points=momenta,
        ),
    )
    if res is None:
        return
    n = exact.n
    cell = np.array(list(itertools.product(*(range(size) for size in p["shape"]))), dtype=float)

    def docc(i: int) -> List[ref.Op]:
        return ref.number(2 * i) + ref.number(2 * i + 1)

    n_modes = 2 * m * cells
    #: Weight of each mode in the density and in S^z of its cell.
    of_cell = np.repeat(np.eye(cells), 2 * m, axis=1)
    charge, spin = of_cell, of_cell * np.tile([0.5, -0.5], m * cells)

    def structures(beta: float, mu: float) -> List[List[float]]:
        """
        `sum_rr' cos(q (r - r')) (<A_r A_r'> - <A_r><A_r'>) / cells`, connected for each twist and then averaged, with
        `A_r` the density or S^z of cell `r`. The prefactor per cell is a convention from the code: the docstring gives
        none.
        """
        total = [np.zeros((cells, cells)) for _ in range(2)]
        for one in separate:
            n1 = np.array([one.mean(beta, mu, [(1.0, ref.number(x))]).real for x in range(n_modes)])
            n2 = np.diag(n1)  # n^2 = n
            for x, y in itertools.combinations(range(n_modes), 2):
                n2[x, y] = n2[y, x] = one.mean(beta, mu, [(1.0, ref.number(x) + ref.number(y))]).real
            for k, a in enumerate((charge, spin)):
                total[k] += (a @ n2 @ a.T - np.outer(a @ n1, a @ n1)) / len(separate)
        phase = [(cell[:, None, :] - cell[None, :, :]) @ np.array(q) for q in momenta]
        return [[float(np.sum(x * np.cos(angle))) / cells for angle in phase] for x in total]

    want: Dict[str, List[Any]] = {}
    for t in p["temperatures"]:
        beta = 1.0 / (ref.KB_MEV_PER_K * t)
        mu = exact.solve_mu(beta, p["target_density"] * cells)
        of_charge, of_spin = structures(beta, mu)
        s = exact.scalars(beta, mu, fixed_mean_n=True)
        for name, value in (
            ("mean_density_per_cell", s["N"] / cells),
            ("chemical_potential_meV", mu),
            ("internal_energy_per_orbital_meV", s["U"] / n),
            ("specific_heat_J_per_mol_K", ref.R_GAS * s["C"] / n),
            ("canonical_entropy_J_per_mol_K", ref.R_GAS * s["S"] / n),
            ("chi_spin_zz_emu_per_mol_orb", ref.CHI_EMU * beta * G_Z**2 * s["sz_var"] / n),
            ("double_occupancy", exact.mean(beta, mu, [(1.0 / n, docc(i)) for i in range(n)]).real),
            ("charge_structure_factor", of_charge),
            ("spin_structure_factor", of_spin),
        ):
            want.setdefault(name, []).append(value)
    scale = max(1.0, max(float(np.abs(e).max()) for _, blocks in exact.parts for _, _, _, e in blocks))
    for name, value in want.items():
        tol = THERMAL_RTOL * {"int": scale, "che": scale, "spe": ref.R_GAS, "can": ref.R_GAS}.get(
            name[:3], float(np.abs(value).max())
        )
        led.compare(case, route, name, getattr(res, name), value, tol)


# ----------------------------------------------------------------------------------------------------------
# Inputs that a specification accepts: each must change the result as documented, or be refused
# ----------------------------------------------------------------------------------------------------------
INPUT_DRAWS = {
    "hubbard_1d": draw_hubbard_1d,
    "hubbard_2d": draw_hubbard_2d,
    "impurity": draw_impurity,
    "kondo": draw_kondo,
    "periodic_anderson": draw_periodic_anderson,
    "multilayer": draw_multilayer,
    "graph": draw_graph,
}
INPUTS = (
    [(name, fam) for name in ("g_c", "mu_b", "transverse field", "other field form") for fam in INPUT_DRAWS]
    + [(name, fam) for name in ("n_up and n_elec", "n_elec alone") for fam in INPUT_DRAWS if fam != "kondo"]
    + [("vacancy", "hubbard_1d"), ("vacancy", "hubbard_2d"), ("sz_target", "kondo"), ("other bond form", "graph")]
)


def draw_input(rng: np.random.Generator, index: int) -> Draw:
    """
    `spec`: what the package gets. `exact`: the same model in the form that the exact side reads. `ignored`: what is
    left of the model if the package ignores the input in the way that a known defect does.
    """
    name, fam = INPUTS[index % len(INPUTS)]
    while True:
        drawn, tags = INPUT_DRAWS[fam](rng, int(rng.integers(420)))
        p = {k: v for k, v in drawn.items() if k not in ("B_cubic", "hz_imp")}  # the field is an input of its own here
        o = exact_orbitals(p)
        n_up, n_dn = exact_sector(p)
        lowest = (n_up + n_dn + 1) // 2
        if not o.spinful or o.n > 6 or n_up == n_dn or {"three-ring range 2", "complex_t"} & set(tags):
            continue  # the field energy -h S^z must not vanish; pure-Python ED refuses complex hoppings
        if (
            name in ("n_up and n_elec", "sz_target")
            and abs(o.e0(n_up, n_dn) - o.e0(lowest, n_up + n_dn - lowest)) < 0.01
        ):
            continue  # the energy must tell the requested sector from the default one, also within a spin multiplet
        if name == "vacancy" and (o.n < 3 or not 1 <= n_up + n_dn or max(n_up, n_dn) > o.n - 1):
            continue
        if name == "n_elec alone" and (n_up + n_dn) % 2 == 0:
            continue  # the field below has to tell on which spin the odd electron goes
        break
    exact, spec = dict(p), dict(p)
    b_z = signed(rng, 0.3, 1.5)
    ignored = dict(p)
    if name in ("g_c", "mu_b", "transverse field", "other field form"):
        # What remains is a field along z with g = mu_B = 1, on the impurity site alone in the impurity model.
        b_left = b_z if name != "transverse field" or index % 2 else b_z / math.sqrt(3.0)
        ignored.update({"hz_imp": b_left} if fam == "impurity" else {"B_cubic": (0.0, 0.0, b_left)})
    if name in ("g_c", "mu_b"):
        exact.update({"B_cubic": (0.0, 0.0, b_z), name: float(rng.uniform(1.5, 2.5))})
        spec = dict(exact)
    elif name == "transverse field":
        if index % 2:
            exact["B_cubic"] = (signed(rng, 0.3, 1.0), signed(rng, 0.3, 1.0), b_z)
            spec["B_cubic"] = exact["B_cubic"]
        else:
            exact["B_cubic"] = (b_z / math.sqrt(3.0),) * 3
            spec["h111"] = b_z
    elif name == "other field form":
        exact["B_cubic"] = (0.0, 0.0, b_z)
        form = ("hz", "B_cryst", "B_spherical_cryst")[int(rng.integers(3))]
        spec[form] = {
            "hz": b_z,
            "B_cryst": (0.0, 0.0, b_z),
            "B_spherical_cryst": (abs(b_z), 0.0 if b_z > 0 else 180.0, 0.0),
        }[form]
    elif name == "n_up and n_elec":
        spec["n_elec"] = p["n_up"] + spec.pop("n_down")
        ignored.update(n_up=lowest, n_down=n_up + n_dn - lowest)
    elif name == "n_elec alone":
        spec["n_elec"] = spec.pop("n_up") + spec.pop("n_down")
        exact.update(n_up=lowest, n_down=n_up + n_dn - lowest)  # documented: lowest |S^z|, the odd electron up
        # On the impurity model a field along z has its own known defect, so the field is `hz_imp` there.
        field = {"hz_imp": b_z} if fam == "impurity" else {"B_cubic": (0.0, 0.0, b_z)}
        exact.update(field)
        spec.update(field)
    elif name == "other bond form":
        spec.update(other_bond_form(p, rng))
    elif name == "vacancy":
        exact["vacancy_sites"] = spec["vacancy_sites"] = (int(rng.integers(o.n)),)
    else:
        exact["two_sz"] = n_up - n_dn
        spec.pop("two_sz", None)
        spec["sz_target"] = 0.5 * exact["two_sz"]
        ignored["two_sz"] = None
    return {"spec": spec, "exact": exact, "ignored": ignored}, [name, fam]


def other_bond_form(p: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    """The hoppings and density bonds of a graph in the other forms that `FermionGraphModel` reads."""
    hops: List[Any] = []
    for k, (u, v, t_up, t_dn) in enumerate(p["custom_hoppings"]):
        if t_up != t_dn:
            hops.append({"u": u, "v": v, "t_up": t_up, "t_down": t_dn} if k % 2 else (u, v, [t_up, 0.0], [t_dn, 0.0]))
        else:
            hops.append(({"u": u, "v": v, "t": t_up}, (u, v, t_up), {"u": u, "v": v, "t": [t_up, 0.0]})[k % 3])
    bonds = [(b["u"], b["v"], b["V"]) if b["kind"] == "density" else b for b in p["custom_bonds"]]
    return {"custom_hoppings": hops, "custom_bonds": bonds}


def exact_request(p: Mapping[str, Any]) -> float:
    """
    Lowest energy of the request. A transverse field mixes the sectors, so the total number of electrons is all that is
    left of it.
    """
    o = exact_orbitals(p)
    n_up, n_dn = exact_sector(p)
    h_xy = [p.get("mu_b", 1.0) * p.get("g_ab", 1.0) * b for b in p.get("B_cubic", (0.0, 0.0))[:2]]
    if not any(h_xy):
        return o.e0(n_up, n_dn)
    for i in range(o.n):
        for axis, strength in enumerate(h_xy):
            o.terms += [(-strength * c, ops) for c, ops in ref.fermion_spin(*o.modes(i), axis)]
    return float(o.total(n_up + n_dn).eigh()[0][0])


def check_input(led: h.Ledger, case: h.Case) -> None:
    want, ignored = exact_request(case.params["exact"]), exact_request(case.params["ignored"])
    tol = ENERGY_RTOL * max(1.0, 10.0 * abs(want))
    for path, make in (("constructor", lambda q: SpinModelSpec(**q)), ("from_dict", SpinModelSpec.from_dict)):
        for cpp in h.BACKENDS:
            route = f"input/{path}/{h.backend_name(cpp)}"
            res = led.run(
                case,
                route,
                lambda: eq.run_experiment(make(dict(case.params["spec"])), solver="ed", use_cpp=cpp, seed=3),
            )
            if res is not None:
                got = res["observables"].get("energy")
                marked = case.tagged(AS_REPORTED) if close(got, ignored, tol) else case
                led.compare(marked, route, "energy", got, want, tol)


# ----------------------------------------------------------------------------------------------------------
# Suites
# ----------------------------------------------------------------------------------------------------------
KNOWN_GROUND: List[h.KnownDefect] = []
KNOWN_THERMAL: List[h.KnownDefect] = []


def ignored_input(defect: str, route: str, names: Sequence[str], families: Any, note: str) -> h.KnownDefect:
    """An input without effect: the energy must be that of the model without it."""
    return h.KnownDefect(
        defect,
        route,
        "energy",
        lambda c: AS_REPORTED in c.features and bool(c.features & set(names)) and bool(c.features & set(families)),
        note,
    )


KNOWN_INPUTS: List[h.KnownDefect] = []


def per_backend(cpp: Mapping[str, int], py: Mapping[str, int]) -> Dict[str, int]:
    """Smallest numbers of comparisons. The tensor-network routes run less often in Python when the extension exists."""
    return {f"{r}/cpp": n for r, n in cpp.items() if h.HAS_CPP} | {f"{r}/py": n for r, n in py.items()}


#: Comparisons that the ED route needs at least, about two thirds of the default run: a degenerate ground state has no
#: unique correlations, and how many models have one depends on the seed.
LEAST_ED = {
    "hubbard_1d": 140,
    "hubbard_2d": 105,
    "tv_chain": 38,
    "multilayer": 85,
    "impurity": 110,
    "kondo": 80,
    "periodic_anderson": 90,
    "graph": 42,
    "removed": 230,
}


class TestRandomGroundStates(h.Suite):
    minimum = {
        "*/pauli": 125,
        "*/auto": 68,
        **{f"{gen}/auto": 7 for gen in GENERATORS},
        **per_backend(
            {
                **{f"{gen}/ed": least for gen, least in LEAST_ED.items()},
                "*/ed": 800,
                "*/object": 85,
                "*/layer_fields": 22,
                "*/mps": 150,
                "*/camps": 150,
                "*/camps_u1": 85,
            },
            {
                **{f"{gen}/ed": least for gen, least in LEAST_ED.items()},
                "*/ed": 800,
                "*/object": 75,
                "*/layer_fields": 22,
                "*/mps": 3 if h.HAS_CPP else 110,
                "*/camps": 3 if h.HAS_CPP else 60,
                "*/camps_u1": 2 if h.HAS_CPP else 35,
            },
        ),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger(NAME, KNOWN_GROUND)
        for generator, (draw, count) in GENERATORS.items():
            for case in h.draw_cases(generator, count, draw):
                check_ground_state(cls.ledger, case)


class TestRandomThermodynamics(h.Suite):
    minimum = {
        "ftlm/fixed_sector": 120,
        "ftlm/canonical_n": 120,
        "ftlm/grand_canonical": 120,
        "ftlm_sampled/fixed_sector": 14,
        "ftlm_sampled/canonical_n": 12,
        "twist_average": 75,
        **per_backend({"tpq_exact": 110, "tpq_sampled": 27}, {"tpq_exact": 110, "tpq_sampled": 9}),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger(NAME, KNOWN_THERMAL)
        for generator, count, draw, check in (
            ("thermal", 15, draw_thermal, check_thermal),
            ("sampled", 4, draw_sampled, check_sampled),
            ("twisted", 9, draw_twisted, check_twisted),
        ):
            for case in h.draw_cases(generator, count, draw):
                check(cls.ledger, case)

    def test_number_of_stochastic_comparisons(self) -> None:
        """`Z_LIMIT` bounds the false alarms of the whole run only if it counts all comparisons."""
        count = sum(n for (_, quantity), n in self.ledger.compared.items() if "z score" in quantity)
        self.assertLessEqual(count, N_STOCHASTIC * h.CASE_FACTOR)


class TestRandomInputs(h.Suite):
    minimum = per_backend(
        {"input/constructor": 37, "input/from_dict": 27}, {"input/constructor": 37, "input/from_dict": 27}
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger(NAME, KNOWN_INPUTS)
        for case in h.draw_cases("input", len(INPUTS), draw_input):
            check_input(cls.ledger, case)


# ----------------------------------------------------------------------------------------------------------
# Is the exact side right, and are the tolerances tight enough?
# ----------------------------------------------------------------------------------------------------------
def fermi(e: np.ndarray, beta: float, mu: float) -> np.ndarray:
    return 0.5 * (1.0 - np.tanh(0.5 * beta * (e - mu)))


class TestReference(unittest.TestCase):
    """The exact side against closed forms, so that a mismatch above can be blamed on the package."""

    def test_sector_basis_equals_filtered_fock_space(self) -> None:
        p, _ = draw_small_spinful(np.random.default_rng(h.BASE_SEED), 1, 3, 3, 4)
        o = exact_orbitals(p)
        n_up, n_dn = exact_sector(p)
        filtered = ref.FockModel(2 * o.n, o.terms, lambda occ: sum(occ[::2]) == n_up and sum(occ[1::2]) == n_dn)
        np.testing.assert_allclose(o.sector(n_up, n_dn).hamiltonian(), filtered.hamiltonian(), atol=1e-14)
        ham = o.full().hamiltonian()
        np.testing.assert_allclose(ham, ham.conj().T, atol=1e-13)

    def test_free_electrons_on_a_ring(self) -> None:
        n, t, t2, field = 5, 0.8, -0.3, 0.6
        p = dict(family="hubbard_1d", n_sites=n, bc_x="periodic", t=t, t_prime=t2, U=0.0, B_cubic=(0, 0, field))
        o = exact_orbitals(p)
        k = 2.0 * math.pi * np.arange(n) / n
        # analytic: E = -2 t cos k - 2 t' cos 2k, filled from below for each spin, minus the field energy h S^z
        band = np.sort(-2.0 * t * np.cos(k) - 2.0 * t2 * np.cos(2.0 * k))
        for n_up, n_dn in ((1, 0), (3, 1), (2, 4)):
            want = band[:n_up].sum() + band[:n_dn].sum() - 0.5 * field * (n_up - n_dn)
            self.assertAlmostEqual(o.e0(n_up, n_dn), want, places=11)
        ground = Ground(o, 3, 1)  # closed shells: one electron at k = 0 and one pair at +-k
        self.assertLess(abs(ground.singlet_pair((0, 1), (2, 4))[1]), 1e-12)  # Wick's theorem
        self.assertLess(abs(ground.triplet_pair((0, 1), (2, 4))[1]), 1e-12)
        self.assertGreater(abs(ground.singlet_pair((0, 1), (2, 4))[0]), 1e-3)

    def test_two_site_models(self) -> None:
        t, u, v = 0.7, 3.1, 0.4
        dimer = Ground(exact_orbitals(dict(family="hubbard_1d", n_sites=2, bc_x="open", t=t, U=u)), 1, 1)
        # analytic: singlet of the Hubbard dimer, and its double occupancy dE/dU per site
        root = math.sqrt(u * u + 16.0 * t * t)
        self.assertAlmostEqual(dimer.energy, 0.5 * (u - root), places=12)
        self.assertAlmostEqual(dimer.docc(0), 0.25 * (1.0 - u / root), places=12)
        self.assertAlmostEqual(dimer.total_spin_squared(), 0.0, places=12)
        # analytic: impurity with one bath site and eps_f = -U/2, singlet of energy -U/4 - sqrt((U/4)^2 + 4 V^2)
        siam = exact_orbitals(dict(family="anderson_impurity_1d", n_sites=2, bc_x="open", t=1.0, U=u, V_hyb=v))
        self.assertAlmostEqual(siam.e0(1, 1), -u / 4 - math.sqrt((u / 4) ** 2 + 4.0 * v * v), places=12)
        # analytic: one Kondo cell is a singlet at -3 J / 4 or a triplet at J / 4
        cell = exact_orbitals(dict(family="kondo_lattice_1d", n_sites=1, bc_x="open", t=1.0, J_K=1.3, n_elec=1))
        np.testing.assert_allclose(cell.sector(1, 1).eigh()[0], [-0.75 * 1.3, 0.25 * 1.3], atol=1e-13)

    def test_spectral_function(self) -> None:
        p = dict(family="anderson_impurity_1d", n_sites=3, bc_x="open", t=0.9, U=0.0, eps_f=0.3, V_hyb=0.5)
        o = exact_orbitals(p)
        pole, weight = Ground(o, 1, 1).addition_removal(o.modes(0)[0])
        self.assertAlmostEqual(weight.sum(), 1.0, places=12)
        # analytic: without U the weights are |<0|n>|^2 at the one-particle levels, so the mean pole is eps_f
        self.assertAlmostEqual(float(weight @ pole), 0.3, places=12)
        level = np.linalg.eigvalsh(np.array([[0.3, -0.5, 0.0], [-0.5, 0.0, -0.9], [0.0, -0.9, 0.0]]))
        self.assertLess(max(np.abs(level - x).min() for x in pole[weight > 1e-10]), 1e-12)

    def test_green_function(self) -> None:
        p = dict(family="anderson_impurity_1d", n_sites=3, bc_x="open", t=0.9, U=0.0, eps_f=0.3, V_hyb=0.5)
        o = exact_orbitals(p)
        omega, eta = np.linspace(-3.0, 3.0, 7), 0.2
        one = np.array([[0.3, -0.5, 0.0], [-0.5, 0.0, -0.9], [0.0, -0.9, 0.0]])
        # analytic: without U, G(z) = <0| (z - h)^-1 |0> with the one-particle Hamiltonian h, for any filling
        want = np.array([np.linalg.inv((w + 1j * eta) * np.eye(3) - one)[0, 0] for w in omega])
        got = spectral_values(p, o, Ground(o, 2, 1), omega, eta)
        np.testing.assert_allclose(got["greens_re_imp"](), want.real, atol=1e-12)
        np.testing.assert_allclose(got["greens_im_imp"](), want.imag, atol=1e-12)
        np.testing.assert_allclose(got["spectral_A_imp"](), -want.imag / math.pi, atol=1e-12)
        self.assertAlmostEqual(float(got["spectral_first_moment"]()), 0.3, places=12)

    def test_entanglement_entropy(self) -> None:
        """Free electrons on a random graph, cut into orbitals that are not neighbours, so that signs matter."""
        rng = np.random.default_rng(3)
        n, n_up, n_dn = 4, 2, 1
        o, one = Orbitals(n), np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            t = float(rng.normal())
            o.hop(i, j, t)
            one[i, j] = one[j, i] = -t
        v = np.linalg.eigh(one)[1]
        for part in ((0,), (0, 2), (1, 3), (0, 1, 3)):
            want = 0.0
            for electrons in (n_up, n_dn):
                rho = v[:, :electrons] @ v[:, :electrons].T
                nu = np.linalg.eigvalsh(rho[np.ix_(part, part)])
                nu = nu[(nu > 1e-14) & (nu < 1.0 - 1e-14)]
                # analytic: S = -sum nu ln nu + (1 - nu) ln (1 - nu) over the eigenvalues of <c_i^dag c_j> in the part
                want -= float((nu * np.log(nu) + (1.0 - nu) * np.log(1.0 - nu)).sum())
            got = Ground(o, n_up, n_dn).entropy([m for i in part for m in o.modes(i)])
            self.assertAlmostEqual(got, want, places=10)

    def test_free_electron_thermodynamics(self) -> None:
        n, t, field, target, beta = 3, 0.8, 0.5, 2.3, 1.7
        o = exact_orbitals(dict(family="hubbard_1d", n_sites=n, bc_x="open", t=t, U=0.0, B_cubic=(0, 0, field)))
        exact = Ensemble([(1.0, o)], all_sectors(n), 1.0)
        mu = exact.solve_mu(beta, target)
        got = exact.scalars(beta, mu, fixed_mean_n=True)
        k = math.pi * np.arange(1, n + 1) / (n + 1)
        band = -2.0 * t * np.cos(k)
        e = np.concatenate([band - field / 2, band + field / 2])
        f = fermi(e, beta, mu)
        g = f * (1.0 - f)
        # analytic: Fermi-Dirac sums over the one-particle levels
        self.assertAlmostEqual(f.sum(), target, places=10)
        self.assertAlmostEqual(got["U"], float(f @ e), places=10)
        self.assertAlmostEqual(got["S"], float(-(f * np.log(f) + (1 - f) * np.log(1 - f)).sum()), places=10)
        self.assertAlmostEqual(got["C"], beta**2 * float(g @ e**2 - (g @ e) ** 2 / g.sum()), places=10)
        self.assertAlmostEqual(got["sz_var"], 0.25 * float(g.sum()), places=10)

    def test_curie_constant_and_energy_units(self) -> None:
        o = exact_orbitals(dict(family="hubbard_1d", n_sites=1, bc_x="open", t=1.0, U=2.0))
        var = Ensemble([(1.0, o)], all_sectors(1, 1), 1.0).scalars(1.0)["sz_var"]
        curie = ref.CHI_EMU * 2.0**2 * var / ref.KB_MEV_PER_K
        # ref: N_A g^2 mu_B^2 S (S + 1) / (3 k_B) = 0.375 emu K / mol for S = 1/2 and g = 2 (any magnetism textbook)
        self.assertAlmostEqual(curie, 0.375, delta=2e-4)
        # ref: CODATA, 1 cm^-1 corresponds to 1.4388 K
        self.assertAlmostEqual(UNIT_MEV["cm^-1"] / UNIT_MEV["K"], 1.4388, places=4)

    def test_heat_capacity_is_a_derivative(self) -> None:
        """Interacting model: `C = dU/dT` at constant mean particle number, and `S` is the integral of `C / T`."""
        o = exact_orbitals(dict(family="hubbard_1d", n_sites=3, bc_x="open", t=0.8, U=3.0, V=0.4, B_cubic=(0, 0, 0.3)))
        exact = Ensemble([(1.0, o)], all_sectors(3), 1.0)

        def at(temperature: float) -> Dict[str, float]:
            return exact.scalars(1.0 / temperature, exact.solve_mu(1.0 / temperature, 2.6), fixed_mean_n=True)

        temperature, step = 0.7, 1e-3
        low, mid, high = at(temperature - step), at(temperature), at(temperature + step)
        self.assertAlmostEqual((high["U"] - low["U"]) / (2 * step), mid["C"], delta=1e-5)
        self.assertAlmostEqual((high["S"] - low["S"]) / (2 * step) * temperature, mid["C"], delta=1e-5)

    def test_twist_average_is_a_finer_momentum_mesh(self) -> None:
        size, grid, beta = 3, 2, 1.3
        t = -0.5 + 0.2j  # H(R = 1)
        p = dict(shape=(size,), bc=["periodic"], r_vectors=[(1, 0, 0), (-1, 0, 0)], ndegen=[1, 1])
        p.update(h_r=[np.array([[t]]), np.array([[t.conjugate()]])], hubbard_u=[0.0], fermi=0.0, hz=0.0)
        twists = [2.0 * math.pi * (k + 0.5) / grid for k in range(grid)]
        exact = Ensemble([(1.0 / grid, twisted_orbitals(p, (phi,))) for phi in twists], all_sectors(size), 1.0)
        mu = exact.solve_mu(beta, 2.2)
        k = np.array([(2.0 * math.pi * j + phi) / size for phi in twists for j in range(size)])
        band = 2.0 * (t * np.exp(1j * k)).real  # analytic: H(k) = sum_R H(R) exp(i k R)
        f = fermi(band, beta, mu)
        self.assertAlmostEqual(2.0 * float(f.sum()) / grid, 2.2, places=10)
        self.assertAlmostEqual(exact.scalars(beta, mu)["U"], 2.0 * float(f @ band) / grid, places=10)

    def test_student_t_limit(self) -> None:
        # ref: table of Student's t distribution, two-sided 5 %, 15 degrees of freedom
        self.assertAlmostEqual(student_t_limit(0.05, 15), 2.131, delta=1e-3)


class TestTolerancesRejectWrongModels(unittest.TestCase):
    """Negative controls: the exact answers of slightly wrong models must fail the comparisons used above."""

    def test_ground_state_energies(self) -> None:
        caught: Dict[str, int] = {}
        tried: Dict[str, int] = {}
        if h.ONLY:
            self.skipTest("replay of one case")
        for generator, (draw, count) in GENERATORS.items():
            # The multilayer has the most parameters, so each one is drawn less often.
            for case in h.draw_cases(generator, 4 * count if generator == "multilayer" else count, draw):
                p = dict(case.params)
                o = exact_orbitals(p)
                if o.sector(*exact_sector(p)).dim > 150:
                    continue
                right = Ground(o, *exact_sector(p))
                changed: Dict[str, Dict[str, Any]] = {}
                for key in (
                    "t",
                    "t_perp",
                    "t_prime",
                    "t_f",
                    "U",
                    "U_c",
                    "U_bath",
                    "V",
                    "V_prime",
                    "V_imp",
                    "V_perp",
                    "V_intra",
                ):
                    if p.get(key):
                        changed[f"{key} 5 % off"] = {key: 1.05 * p[key]}
                for key in ("V_hyb", "J_K", "J_H", "J_perp", "eps_f", "mu", "hz_imp", "delta_eps_inner"):
                    if p.get(key):
                        changed[f"{key} 5 % off"] = {key: 1.05 * p[key]}
                if "B_cubic" in p:
                    changed["field dropped"] = {"B_cubic": (0.0, 0.0, 0.0)}
                    changed["g ignored"] = {"g_c": 2.0}
                if p.get("vacancy_sites") is None and p["family"] == "hubbard_1d" and max(exact_sector(p)) < o.n:
                    changed["vacancy ignored"] = {"vacancy_sites": (0,)}
                if "bc_x" in p:
                    changed["boundary"] = {"bc_x": "open" if p["bc_x"] == "periodic" else "periodic"}
                if "custom_hoppings" in p:
                    hops = [tuple(b) for b in p["custom_hoppings"]]
                    changed["one hopping 5 % off"] = {
                        "custom_hoppings": [(*hops[0][:2], *(1.05 * x for x in hops[0][2:]))] + hops[1:]
                    }
                    changed["one hopping dropped"] = {"custom_hoppings": hops[1:]}
                    swapped = [(i, j, b, a) for i, j, a, b in hops]
                    if "spin_dependent_t" in case.features:
                        changed["spins swapped"] = {"custom_hoppings": swapped}
                    if "complex_t" in case.features:
                        flipped = [(*b[:2], *(np.conj(x) for x in b[2:])) for b in hops[:1]] + hops[1:]
                        changed["one phase conjugated"] = {"custom_hoppings": flipped}
                for name, change in changed.items():
                    wrong = Ground(exact_orbitals({**p, **change}), *exact_sector(p))
                    tried[name] = tried.get(name, 0) + 1
                    caught[name] = caught.get(name, 0) + h.rejects(
                        ENERGY_RTOL * right.scale, right.energy, wrong.energy
                    )
        self.assertGreaterEqual(len(tried), 20)
        for name in tried:
            with self.subTest(changed=name):
                # Single cases can be protected: a bond that wraps nowhere, a potential on an empty site.
                self.assertGreater(caught[name], 0, f"{name} never changed the energy ({tried[name]} tried)")

    def test_correlations_and_thermodynamics(self) -> None:
        p = dict(
            family="hubbard_1d", n_sites=3, bc_x="open", t=0.8, U=3.0, impurity_site=0, V_imp=0.5, B_cubic=(0, 0, 0.4)
        )
        wrong = {"U": {"U": 3.15}, "field": {"B_cubic": (0, 0, 0)}, "impurity": {"impurity_site": 2}}
        probes = dict(bonds=[(0, 1)], quads=[(0, 1, 1, 2)])

        def state(q: Mapping[str, Any]) -> np.ndarray:
            return Ground(exact_orbitals(q), 2, 1).profile(Ground(exact_orbitals(q), 2, 1).n)

        def thermal(q: Mapping[str, Any], ensemble: str = "grand_canonical", g_z: float = G_Z) -> Dict[str, np.ndarray]:
            o = exact_orbitals(q)
            sectors = all_sectors(3, None if ensemble == "grand_canonical" else 2)
            return exact_thermodynamics(Ensemble([(1.0, o)], sectors, 1.0), o, [8.0, 40.0], ensemble, 2.0, g_z, probes)

        self.assertTrue(h.rejects(STATE_TOL, state(p), state({**p, **wrong["U"]})))
        self.assertTrue(h.rejects(STATE_TOL, state(p), state({**p, **wrong["impurity"]})))
        right = thermal(p)
        for name, change in wrong.items():
            other = thermal({**p, **change})
            for key in (
                "internal_energy_per_orbital_meV",
                "specific_heat_J_per_mol_K",
                "canonical_entropy_J_per_mol_K",
            ):
                if name != "impurity":  # moving the impurity to the other end is a reflection
                    self.assertTrue(h.rejects(THERMAL_RTOL * 10.0, right[key], other[key]), (name, key))
            if name == "impurity":
                self.assertTrue(h.rejects(THERMAL_RTOL, right["orbital_density"], other["orbital_density"]))
        canonical, chi = thermal(p, "canonical_n"), "chi_spin_zz_emu_per_mol_orb"
        for key in ("specific_heat_J_per_mol_K", "pair_singlet_conn", "density_corr_conn", chi):
            tol = THERMAL_RTOL * float(np.abs(right[key]).max())
            self.assertTrue(h.rejects(tol, right[key], canonical[key]), key)  # the wrong ensemble
        self.assertTrue(h.rejects(THERMAL_RTOL * float(right[chi].max()), right[chi], thermal(p, g_z=2.0)[chi]))

    def test_averages_with_removed_sites(self) -> None:
        """Averages in which the pairs with a removed site count as zeros are rejected."""
        p = dict(family="hubbard_1d", n_sites=5, bc_x="open", t=1.0, U=4.0, vacancy_sites=(1,))
        g = Ground(exact_orbitals(p), 2, 1)
        for name, f in (("spin_dot_corr", g.ss), ("spin_zz_corr", g.szsz)):
            right = np.array(correlation_values(p, g.orb, g)[name]())
            zeros = np.array([np.mean([f(i, i + r) for i in range(5 - r)]) for r in range(5)])  # f is 0 on the empty site
            self.assertEqual(len(right), len(zeros))
            assert_falsifiable(lambda got: not h.rejects(STATE_TOL, right, got), right, zeros, what=name)

    def test_sampled_results(self) -> None:
        """At the largest error bar that `check_sampled` accepts, a shift of 10 % beyond the noise is rejected."""
        rng = np.random.default_rng(5)
        exact = np.array([-1.3, -0.9, -0.4])
        noise = rng.normal(size=(N_BATCHES, 3))
        noise -= noise.mean(axis=0)
        # Scale the noise so that Z_LIMIT times the pooled standard error is 9 % of the signal.
        noise *= (
            0.09 * np.linalg.norm(exact) / Z_LIMIT / (np.linalg.norm(noise.std(axis=0, ddof=1)) / math.sqrt(N_BATCHES))
        )
        assert_falsifiable(
            lambda batch: z_score(batch, exact)[0] <= Z_LIMIT,
            exact + noise,
            1.10 * exact + noise,
            what="z score",
        )
        # Values that a symmetry fixes: the runs differ by rounding errors only, or not at all.
        for scatter in (1e-16, 0.0):
            assert_falsifiable(
                lambda batch: z_score(batch, exact)[0] <= Z_LIMIT,
                exact * (1.0 - 1e-15) + scatter * noise,
                exact * (1.0 + 1e-9) + scatter * noise,
                what="z score without noise",
            )


if __name__ == "__main__":
    unittest.main()
