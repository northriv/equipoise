# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Exact reference solutions for the randomized solver tests (`tests/test_random_ed_*.py`).

This module deliberately imports nothing from `equipoise`: it rebuilds every Hamiltonian from the documented
formula and lattice definition with NumPy only, so a mistake in the package (a dropped term, a wrong sign, a
model input that one route ignores) cannot cancel out of the comparison. Do not "simplify" it by calling the
package, and do not copy package code into it.

- `SpinCluster`: spins of any length with 3x3 exchange, DM, fields, g tensor, biquadratic and multi-spin terms.
- `FockModel`: spinful / spinless fermions on a filtered occupation basis. A filter gives fixed particle numbers,
  no double occupancy (t-J) or singly occupied f orbitals (Kondo lattice).
- `BosonModel`: truncated-Fock lattice bosons.
- `bonds_by_distance`: lattice bonds from site positions and periodic images, not from index arithmetic.
- `thermal_scalars`, `kubo_susceptibility`, `lehmann_lines`: thermodynamics and dynamics from the spectrum.

Models are diagonalized densely, so keep the dimension at or below about 1000 (`lanczos_ground_energy` goes further).
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

# ref: CODATA 2018 / SI 2019 exact values
KB_MEV_PER_K = 8.617333262e-2
MU_B_MEV_PER_T = 5.7883818060e-2
N_A = 6.02214076e23
MU_B_ERG_PER_G = 9.2740100783e-21
MEV_IN_ERG = 1.602176634e-15
#: N_A mu_B^2 / meV in emu/mol: chi[emu/mol] = CHI_EMU * (g-weighted Kubo susceptibility in 1/meV).
CHI_EMU = N_A * MU_B_ERG_PER_G**2 / MEV_IN_ERG
#: Gas constant in J/(mol K).
R_GAS = 8.314462618

AXES = "xyz"


# ----------------------------------------------------------------------------------------------------------
# Lattice geometry
# ----------------------------------------------------------------------------------------------------------
def bonds_by_distance(
    positions: np.ndarray, periods: Sequence[Sequence[float]], distance: float, tol: float = 1e-6
) -> List[Tuple[int, int, np.ndarray]]:
    """
    Every bond `(i, j, r_j + R - r_i)` of the given length, once per unordered pair of end points. `periods` lists
    the supercell translations of the periodic directions. Two images of one neighbour give two bonds.
    """
    pos = np.asarray(positions, dtype=float)
    dim = pos.shape[1]
    shifts = [np.zeros(dim)]
    for period in periods:
        p = np.asarray(period, dtype=float)
        shifts = [s + k * p for s in shifts for k in (-2, -1, 0, 1, 2)]
    out: List[Tuple[int, int, np.ndarray]] = []
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):  # a bond of a site with its own image is a constant and is skipped
            for s in shifts:
                d = pos[j] + s - pos[i]
                if abs(float(np.linalg.norm(d)) - distance) < tol:
                    out.append((i, j, d))
    return out


def chain_bonds(n: int, periodic: bool, step: int = 1) -> List[Tuple[int, int]]:
    """`(i, i + step)` bonds. A ring needs more than `2 * step` sites, otherwise the wrap repeats a bond."""
    out = [(i, i + step) for i in range(n - step)]
    if periodic and n > 2 * step:
        out += [(i, (i + step) % n) for i in range(n - step, n)]
    return out


def honeycomb(l1: int, l2: int, per1: bool, per2: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Positions (site `2 (r1 l2 + r2) + s`) and periods of the honeycomb lattice with bond length 1."""
    a1 = np.array([-math.sqrt(3) / 2, -1.5])
    a2 = np.array([math.sqrt(3) / 2, -1.5])
    pos = np.array([r1 * a1 + r2 * a2 + (0.0, float(s)) for r1 in range(l1) for r2 in range(l2) for s in (0, 1)])
    return pos, ([l1 * a1] if per1 else []) + ([l2 * a2] if per2 else [])


def honeycomb_bond_flavor(d: np.ndarray, from_a: bool) -> int:
    """0, 1, 2 for the x, y, z bond: from A the bonds point along (-sqrt3/2, -1/2), (sqrt3/2, -1/2), (0, 1)."""
    dirs = np.array([[-math.sqrt(3) / 2, -0.5], [math.sqrt(3) / 2, -0.5], [0.0, 1.0]])
    return int(np.argmax(dirs @ (d if from_a else -np.asarray(d))))


# ----------------------------------------------------------------------------------------------------------
# Spins
# ----------------------------------------------------------------------------------------------------------
def spin_matrices(two_s: int = 1) -> np.ndarray:
    """`(Sx, Sy, Sz)` for spin `two_s / 2`, basis ordered from `m = +S` down."""
    s = two_s / 2.0
    m = s - np.arange(two_s + 1)
    sp = np.diag(np.sqrt(s * (s + 1) - m[1:] * (m[1:] + 1)), 1).astype(complex)
    return np.array([(sp + sp.conj().T) / 2, (sp - sp.conj().T) / 2j, np.diag(m).astype(complex)])


def dm_matrix(d: Sequence[float]) -> np.ndarray:
    """3x3 matrix `A` with `S_i^T A S_j = D . (S_i x S_j)`."""
    dx, dy, dz = (float(v) for v in d)
    return np.array([[0.0, dz, -dy], [-dz, 0.0, dx], [dy, -dx, 0.0]])


def uniaxial_g(g_perp: float, g_par: float, axis: Sequence[float]) -> np.ndarray:
    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    return g_perp * np.eye(3) + (g_par - g_perp) * np.outer(n, n)


class SpinCluster:
    """
    `H = sum_(i,j,A) S_i^T A S_j + sum biquadratic b (S_i . S_j)^2 - sum_i h_i . S_i + sum onsite + sum products`.

    `fields[i]` is the vector `h_i = mu_B g^T B` that multiplies the spin. Sites in `vacancies` are removed: every
    term that touches them is dropped and the remaining sites keep their order (`self.active`).
    """

    def __init__(
        self,
        n: int,
        bonds: Iterable[Tuple[int, int, np.ndarray]],
        fields: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        *,
        two_s: int = 1,
        biquadratic: Iterable[Tuple[int, int, float]] = (),
        onsite: Iterable[Tuple[int, np.ndarray]] = (),
        products: Iterable[Tuple[float, Sequence[Tuple[int, int]]]] = (),
        vacancies: Sequence[int] = (),
    ) -> None:
        gone = {int(v) for v in vacancies}
        self.active = [i for i in range(n) if i not in gone]
        new = {old: k for k, old in enumerate(self.active)}
        self.n = len(self.active)
        self.two_s = int(two_s)
        self.d = self.two_s + 1
        self.dim = self.d**self.n
        self.s = spin_matrices(self.two_s)
        fld = np.asarray(fields, dtype=float)
        fld = np.broadcast_to(fld, (n, 3)) if fld.ndim == 1 else fld
        self.fields = fld[self.active]
        self.bonds = [(new[i], new[j], np.asarray(a, float)) for i, j, a in bonds if i in new and j in new]
        self.biquadratic = [(new[i], new[j], float(b)) for i, j, b in biquadratic if i in new and j in new]
        self.onsite = [(new[i], np.asarray(m, complex)) for i, m in onsite if i in new]
        self.products = [
            (float(c), [(new[i], int(a)) for i, a in ops]) for c, ops in products if all(i in new for i, _ in ops)
        ]
        self._h: np.ndarray | None = None
        self._eig: Tuple[np.ndarray, np.ndarray] | None = None

    def embed(self, ops: Dict[int, np.ndarray]) -> np.ndarray:
        """Kronecker product with `ops[i]` on site `i` and the identity elsewhere (site 0 is the leftmost factor)."""
        out = np.ones((1, 1), dtype=complex)
        run = 0
        for i in range(self.n + 1):
            if i in ops or i == self.n:
                out = np.kron(out, np.eye(self.d**run)) if run else out
                run = 0
                if i < self.n:
                    out = np.kron(out, ops[i])
            else:
                run += 1
        return out

    def spin(self, i: int, axis: int) -> np.ndarray:
        return self.embed({i: self.s[axis]})

    def hamiltonian(self) -> np.ndarray:
        if self._h is None:
            h = np.zeros((self.dim, self.dim), dtype=complex)
            for i, j, a in self.bonds:
                for p, q in itertools.product(range(3), repeat=2):
                    if a[p, q] != 0.0:
                        h += a[p, q] * self.embed({i: self.s[p], j: self.s[q]})
            for i, j, b in self.biquadratic:
                dot = sum(self.embed({i: self.s[p], j: self.s[p]}) for p in range(3))
                h += b * (dot @ dot)
            for i in range(self.n):
                loc = -np.einsum("a,abc->bc", self.fields[i], self.s)
                h += self.embed({i: loc})
            for i, m in self.onsite:
                h += self.embed({i: m})
            for c, ops in self.products:
                loc_ops: Dict[int, np.ndarray] = {}
                for i, a in ops:
                    loc_ops[i] = loc_ops[i] @ self.s[a] if i in loc_ops else self.s[a]
                h += c * self.embed(loc_ops)
            self._h = h
        return self._h

    def eigh(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._eig is None:
            self._eig = np.linalg.eigh(self.hamiltonian())
        return self._eig

    def apply(self, vec: np.ndarray) -> np.ndarray:
        """`H |vec>` without building the matrix (spin-1/2 or larger, no biquadratic or product terms)."""
        if self.biquadratic or self.products:
            raise ValueError("apply() covers bilinear, field and onsite terms only")
        psi = np.asarray(vec, dtype=complex).reshape((self.d,) * self.n)
        out = np.zeros_like(psi)
        for i, j, a in self.bonds:
            op = np.einsum("pq,pab,qcd->acbd", a, self.s, self.s)
            out += np.moveaxis(np.tensordot(op, psi, axes=([2, 3], [i, j])), (0, 1), (i, j))
        local = [(i, -np.einsum("a,abc->bc", self.fields[i], self.s)) for i in range(self.n)] + self.onsite
        for i, m in local:
            out += np.moveaxis(np.tensordot(m, psi, axes=([1], [i])), 0, i)
        return out.ravel()

    def lanczos_ground_energy(self, steps: int = 150, seed: int = 0) -> float:
        """Lowest eigenvalue for clusters too large for `eigh` (full reorthogonalization, residual checked)."""
        rng = np.random.default_rng(seed)
        v = rng.normal(size=self.dim) + 1j * rng.normal(size=self.dim)
        basis = np.zeros((min(steps, self.dim), self.dim), dtype=complex)
        basis[0] = v / np.linalg.norm(v)
        alpha: List[float] = []
        beta: List[float] = []
        for k in range(len(basis)):
            w = self.apply(basis[k])
            alpha.append(float(np.vdot(basis[k], w).real))
            for _ in range(2):
                w -= basis[: k + 1].T @ (basis[: k + 1].conj() @ w)
            beta.append(float(np.linalg.norm(w)))
            e, y = np.linalg.eigh(np.diag(alpha) + np.diag(beta[:-1], 1) + np.diag(beta[:-1], -1))
            if beta[-1] * abs(y[-1, 0]) < 1e-10:
                return float(e[0])
            if k + 1 < len(basis):
                basis[k + 1] = w / beta[-1]
        raise RuntimeError("Lanczos did not converge")

    def moment(self, axis: int, g: np.ndarray | None = None) -> np.ndarray:
        """`sum_i sum_b g[axis, b] S_i^b`: total moment along `axis` in Bohr magnetons (g = 1 gives total spin)."""
        g3 = np.eye(3) if g is None else np.asarray(g, dtype=float)
        out = np.zeros((self.dim, self.dim), dtype=complex)
        loc = np.einsum("b,bcd->cd", g3[axis], self.s)
        for i in range(self.n):
            out += self.embed({i: loc})
        return out

    def sz_sector_energies(self) -> Dict[int, np.ndarray]:
        """Sorted energies per `2 S^z_tot`. Raises if `H` does not conserve `S^z_tot`."""
        two_m = np.rint(2 * np.real(np.diag(self.moment(2)))).astype(int)
        h = self.hamiltonian()
        if np.abs(h[two_m[:, None] != two_m[None, :]]).max(initial=0.0) > 1e-12:
            raise ValueError("H does not conserve S^z")
        return {int(m): np.linalg.eigvalsh(h[np.ix_(two_m == m, two_m == m)]) for m in np.unique(two_m)}


# ----------------------------------------------------------------------------------------------------------
# Fermions
# ----------------------------------------------------------------------------------------------------------
Op = Tuple[int, bool]  # (mode, is_creation); a product acts from right to left


class FockModel:
    """
    Fermions on `n_modes` modes. `terms` is a list of `(coefficient, [(mode, dagger), ...])`; the Hamiltonian is their
    sum and the caller supplies Hermitian conjugates (`hop` does). `keep(occupation tuple)` filters the basis, and
    matrix elements that leave the filtered space are dropped: that is the projection used for t-J and Kondo models.
    """

    def __init__(
        self,
        n_modes: int,
        terms: Iterable[Tuple[complex, Sequence[Op]]],
        keep: Callable[[Tuple[int, ...]], bool] | None = None,
    ) -> None:
        self.n_modes = int(n_modes)
        self.terms = [(complex(c), [(int(m), bool(d)) for m, d in ops]) for c, ops in terms if c != 0]
        self.basis = [
            b
            for b in range(1 << self.n_modes)
            if keep is None or keep(tuple((b >> m) & 1 for m in range(self.n_modes)))
        ]
        self.index = {b: k for k, b in enumerate(self.basis)}
        self.dim = len(self.basis)
        self._h: np.ndarray | None = None
        self._eig: Tuple[np.ndarray, np.ndarray] | None = None

    @staticmethod
    def _act(state: int, ops: Sequence[Op]) -> Tuple[int, int]:
        sign = 1
        for mode, dagger in reversed(ops):
            occ = (state >> mode) & 1
            if occ == int(dagger):
                return 0, 0
            if bin(state & ((1 << mode) - 1)).count("1") & 1:
                sign = -sign
            state ^= 1 << mode
        return state, sign

    def operator(self, terms: Iterable[Tuple[complex, Sequence[Op]]]) -> np.ndarray:
        mat = np.zeros((self.dim, self.dim), dtype=complex)
        for c, ops in terms:
            for k, b in enumerate(self.basis):
                new, sign = self._act(b, ops)
                if sign and new in self.index:
                    mat[self.index[new], k] += c * sign
        return mat

    def hamiltonian(self) -> np.ndarray:
        if self._h is None:
            self._h = self.operator(self.terms)
        return self._h

    def eigh(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._eig is None:
            self._eig = np.linalg.eigh(self.hamiltonian())
        return self._eig


def hop(i: int, j: int, amplitude: complex) -> List[Tuple[complex, List[Op]]]:
    """`amplitude c_i^dag c_j + h.c.`"""
    a = complex(amplitude)
    return [(a, [(i, True), (j, False)]), (a.conjugate(), [(j, True), (i, False)])]


def number(i: int) -> List[Op]:
    return [(i, True), (i, False)]


def density_density(modes_i: Sequence[int], modes_j: Sequence[int], v: complex) -> List[Tuple[complex, List[Op]]]:
    return [(v, number(a) + number(b)) for a in modes_i for b in modes_j]


def fermion_spin(up: int, dn: int, axis: int) -> List[Tuple[complex, List[Op]]]:
    """`S^axis` of the orbital with spin modes `(up, dn)`."""
    flip_up: List[Op] = [(up, True), (dn, False)]
    flip_dn: List[Op] = [(dn, True), (up, False)]
    if axis == 0:
        return [(0.5, flip_up), (0.5, flip_dn)]
    if axis == 1:
        return [(-0.5j, flip_up), (0.5j, flip_dn)]
    return [(0.5, number(up)), (-0.5, number(dn))]


def exchange(a: Tuple[int, int], b: Tuple[int, int], j: float) -> List[Tuple[complex, List[Op]]]:
    """`j S_a . S_b` for two orbitals given by their `(up, dn)` modes."""
    return [
        (j * ca * cb, list(oa) + list(ob))
        for axis in range(3)
        for ca, oa in fermion_spin(*a, axis)
        for cb, ob in fermion_spin(*b, axis)
    ]


# ----------------------------------------------------------------------------------------------------------
# Bosons
# ----------------------------------------------------------------------------------------------------------
class BosonModel:
    """`-sum t (b_i^dag b_j + h.c.) + sum onsite(i, n_i) + sum v n_i n_j` with at most `n_max` bosons per site."""

    def __init__(
        self,
        n: int,
        n_max: int,
        hops: Iterable[Tuple[int, int, float]],
        onsite: Callable[[int, int], float],
        nn_v: Iterable[Tuple[int, int, float]] = (),
        n_total: int | None = None,
    ) -> None:
        self.n = int(n)
        self.basis = [
            occ
            for occ in itertools.product(range(n_max + 1), repeat=self.n)
            if n_total is None or sum(occ) == int(n_total)
        ]
        self.index = {b: k for k, b in enumerate(self.basis)}
        self.dim = len(self.basis)
        h = np.zeros((self.dim, self.dim))
        hops, nn_v = list(hops), list(nn_v)
        for k, occ in enumerate(self.basis):
            h[k, k] = sum(onsite(i, m) for i, m in enumerate(occ)) + sum(v * occ[i] * occ[j] for i, j, v in nn_v)
            for i, j, t in hops:
                for a, b in ((i, j), (j, i)):  # b_a^dag b_b
                    if occ[b] > 0 and occ[a] < n_max:
                        new = list(occ)
                        new[a] += 1
                        new[b] -= 1
                        h[self.index[tuple(new)], k] -= t * math.sqrt((occ[a] + 1) * occ[b])
        self._h = h
        self._eig: Tuple[np.ndarray, np.ndarray] | None = None

    def hamiltonian(self) -> np.ndarray:
        return self._h

    def eigh(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._eig is None:
            self._eig = np.linalg.eigh(self._h)
        return self._eig


# ----------------------------------------------------------------------------------------------------------
# Thermodynamics and response from a spectrum
# ----------------------------------------------------------------------------------------------------------
def boltzmann(energies: np.ndarray, beta: float) -> np.ndarray:
    e = np.asarray(energies, dtype=float)
    w = np.exp(-beta * (e - e.min()))
    return w / w.sum()


def thermal_scalars(energies: np.ndarray, beta: float) -> Dict[str, float]:
    """`U`, `F`, entropy in k_B and heat capacity in k_B of the whole cluster (energies and 1/beta in one unit)."""
    e = np.asarray(energies, dtype=float)
    p = boltzmann(e, beta)
    u = float(p @ e)
    f = float(e.min() - math.log(np.exp(-beta * (e - e.min())).sum()) / beta)
    return {"U": u, "F": f, "S": beta * (u - f), "C": beta**2 * float(p @ (e - u) ** 2)}


def thermal_average(eig: Tuple[np.ndarray, np.ndarray], op: np.ndarray, beta: float) -> float:
    e, v = eig
    diag = np.real(np.einsum("ij,ij->j", v.conj(), op @ v))
    return float(boltzmann(e, beta) @ diag)


def kubo_susceptibility(eig: Tuple[np.ndarray, np.ndarray], a: np.ndarray, b: np.ndarray, beta: float) -> float:
    """
    Isothermal static susceptibility `d<A>/dh` for `H - h B`:
    `integral_0^beta <A(tau) B> dtau - beta <A><B>` (real part), degenerate levels included exactly.
    """
    e, v = eig
    p = boltzmann(e, beta)
    am = v.conj().T @ a @ v
    bm = v.conj().T @ b @ v
    de = e[:, None] - e[None, :]
    dp = p[None, :] - p[:, None]
    near = np.abs(de) * beta < 1e-7
    # Close levels: the limit (p_n - p_m) / (E_m - E_n) -> beta (p_m + p_n) / 2.
    kernel = np.where(near, 0.5 * beta * (p[:, None] + p[None, :]), dp / np.where(near, 1.0, de))
    corr = np.sum(kernel * am * bm.T)
    return float(np.real(corr)) - beta * float(np.real(p @ np.diag(am))) * float(np.real(p @ np.diag(bm)))


def lehmann_lines(
    eig: Tuple[np.ndarray, np.ndarray], a: np.ndarray, b: np.ndarray, beta: float | None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    `(omega, weight)` of `S_AB(omega) = sum_mn p_n <n|A|m><m|B|n> delta(omega - (E_m - E_n))`. `beta = None` is `T = 0`
    with equal weight on the degenerate ground states.
    """
    e, v = eig
    if beta is None:
        gs = e - e[0] < 1e-9 * max(1.0, float(np.abs(e).max()))
        p = gs / gs.sum()
    else:
        p = boltzmann(e, beta)
    am = v.conj().T @ a @ v
    bm = v.conj().T @ b @ v
    omega = e[None, :] - e[:, None]  # [n, m]
    return omega.ravel(), (p[:, None] * am * bm.T).ravel()
