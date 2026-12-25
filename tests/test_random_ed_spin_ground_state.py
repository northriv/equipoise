# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized ground-state test of every spin-1/2 family against an independent exact diagonalization.

For each random model (`tests/random_ed_harness.py` explains seeds, replay and known defects):

- `pauli`: the full spectrum of the Hamiltonian that the package builds (every other route starts from it);
- `ed`, `mps`, `camps`, `auto` through `run_experiment`, in C++ and pure Python: energy, gap where reported, and the
  magnetization when the ground state is not degenerate;
- `free_majorana` and `stabilizer` where the model is exactly solvable.

The bond dimension is at least the exact Schmidt rank, so MPS and CAMPS have no truncation error to excuse.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_reference as ref  # noqa: E402
import random_ed_harness as h  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise.lab import build_pauli_hamiltonian  # noqa: E402

#: Relative energy tolerance: Lanczos and DMRG stop at about 1e-10 |E|; every model term is above 1e-2 |E|.
ENERGY_RTOL = 1e-7
#: Spin components follow from the state, whose error is the square root of the energy error over the gap.
SPIN_TOL = 2e-3

HONEYCOMB = ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3")
PLANAR = ("triangular_2d", "kagome_2d", "shastry_sutherland_2d")


# ----------------------------------------------------------------------------------------------------------
# Exact Hamiltonians, written from the documented formulas
# ----------------------------------------------------------------------------------------------------------
def spin_axis_g(p: Mapping[str, Any]) -> np.ndarray:
    """Uniaxial g tensor: the symmetry axis is [111] in the Kitaev cubic frame and z otherwise."""
    axis = (1.0, 1.0, 1.0) if p["family"] in HONEYCOMB + ("hyperhoneycomb_3d",) else (0.0, 0.0, 1.0)
    return ref.uniaxial_g(p.get("g_ab", 1.0), p.get("g_c", 1.0), axis)


def zeeman(p: Mapping[str, Any]) -> np.ndarray:
    """`h` in `-h . S` from `-mu_B B . (g S)`."""
    return p.get("mu_b", 1.0) * (spin_axis_g(p).T @ np.asarray(p.get("B_cubic", (0.0, 0.0, 0.0)), dtype=float))


def exact_cluster(p: Mapping[str, Any]) -> ref.SpinCluster:
    fam = p["family"]
    per1, per2 = p.get("bc_x") == "periodic", p.get("bc_y") == "periodic"
    bonds: List[Tuple[int, int, np.ndarray]] = []
    products: List[Tuple[float, List[Tuple[int, int]]]] = []
    field: Any = zeeman(p)

    if fam == "heisenberg_xyz_chain":
        n = p["n_sites"]
        a = np.diag([p["Jx"], p["Jy"], p["Jz"]]) + ref.dm_matrix(p["Dm"])
        bonds = [(i, j, a) for i, j in ref.chain_bonds(n, per1)]

    elif fam in HONEYCOMB:
        n = 2 * p["l1"] * p["l2"]
        pos, periods = ref.honeycomb(p["l1"], p["l2"], per1, per2)
        k = [p.get(name, p["K"]) for name in ("Kx", "Ky", "Kz")]
        neighbour: Dict[Tuple[int, int], List[int]] = {}
        for i, j, d in ref.bonds_by_distance(pos, periods, 1.0):
            g = ref.honeycomb_bond_flavor(d, from_a=i % 2 == 0)
            m = p.get("J", 0.0) * np.eye(3)
            m[g, g] += k[g]
            al, be = (g + 1) % 3, (g + 2) % 3
            m[al, be] += p.get("Gamma", 0.0)
            m[be, al] += p.get("Gamma", 0.0)
            bonds.append((i, j, m))
            neighbour.setdefault((i, g), []).append(j)
            neighbour.setdefault((j, g), []).append(i)
        if p.get("J3", 0.0):
            for i, j, _ in ref.bonds_by_distance(pos, periods, 2.0):
                bonds.append((i, j, p["J3"] * np.eye(3)))
        if p.get("kappa", 0.0):
            # -kappa sigma_i^a sigma_j^c sigma_k^b on every path i -a- j -b- k, sigma = 2 S.
            for j in range(n):
                for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    for i in neighbour.get((j, a), []):
                        for k2 in neighbour.get((j, b), []):
                            products.append((-8.0 * p["kappa"], [(i, a), (j, c), (k2, b)]))

    elif fam in PLANAR:
        pos, periods, terms = planar_lattice(p)
        n = len(pos)
        dm = np.asarray(p.get("Dm", (0.0, 0.0, 0.0)), dtype=float)
        for distance, jxy, jz, orient in terms:
            for i, j, d in ref.bonds_by_distance(pos, periods, distance):
                s = orient(i, j, d)
                if s is not None:
                    bonds.append((i, j, np.diag([jxy, jxy, jz]) + ref.dm_matrix(s * dm)))

    elif fam == "toric_code_2d":
        n = 2 * p["l1"] * p["l2"]
        lx, ly = p["l1"], p["l2"]
        index = {}  # link midpoints: numbering is irrelevant because only uniform fields are applied
        for x in range(lx):
            for y in range(ly):
                index[(x, y, 0)] = len(index)
                index[(x, y, 1)] = len(index)
        for x in range(lx):
            for y in range(ly):
                star = [(x, y, 0), ((x - 1) % lx, y, 0), (x, y, 1), (x, (y - 1) % ly, 1)]
                plaq = [(x, y, 0), (x, (y + 1) % ly, 0), (x, y, 1), ((x + 1) % lx, y, 1)]
                products.append((-16.0 * p["Je"], [(index[q], 0) for q in star]))
                products.append((-16.0 * p["Jm"], [(index[q], 2) for q in plaq]))
        field = np.asarray(field, float) + 2.0 * np.array([p["hx_toric"], 0.0, p["hz_toric"]])

    elif fam == "custom_spin_lattice":
        n = p["n"]
        bonds = [(i, j, np.asarray(m)) for i, j, m in p["bonds"]]
        if "local_fields" in p:  # energies as in `CrystalSpinGraph`: - sum_i h_i . S_i, not scaled by g or mu_b
            field = np.asarray(field, float) + np.asarray(p["local_fields"])

    else:
        raise AssertionError(fam)
    return ref.SpinCluster(n, bonds, field, products=products, vacancies=p.get("vacancy_sites", ()))


def planar_lattice(p: Mapping[str, Any]) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[float, float, float, Any]]]:
    """
    Positions in the package's site order, periods, and `(bond length, Jxy, Jz, orientation)` shells. The orientation
    function gives the sign of D for the bond `i -> j` (`None`: no such bond).
    """
    fam, l1, l2 = p["family"], p["l1"], p["l2"]
    snake = [(r1, r2) for r1 in range(l1) for r2 in (range(l2) if r1 % 2 == 0 else range(l2 - 1, -1, -1))]
    if fam == "shastry_sutherland_2d":
        lx, ly = 2 * l1, 2 * l2
        pos = []
        for u, v in snake:
            pos += [(2 * u, 2 * v), (2 * u + 1, 2 * v + 1), (2 * u + 1, 2 * v), ((2 * u + 2) % lx, (2 * v - 1) % ly)]
        xy = np.array(pos, dtype=float)
        periods = ([np.array([lx, 0.0])] if p["bc_x"] == "periodic" else []) + (
            [np.array([0.0, ly])] if p["bc_y"] == "periodic" else []
        )

        def dimer(i: int, j: int, d: np.ndarray) -> float | None:
            # '/' from (even, even) and '\\' from (odd, even) going down-right: one dimer per site.
            x, y = xy[i]
            dx, dy = np.rint(d).astype(int)
            if y % 2 == 1:  # describe the dimer from its site with even y
                x, y, dx, dy = xy[j][0], xy[j][1], -dx, -dy
            want = (1, 1) if x % 2 == 0 else (1, -1)
            return 1.0 if (dx, dy) == want else None

        return xy, periods, [
            (math.sqrt(2.0), p["J"], p.get("Jz", p["J"]), dimer),
            (1.0, p["J_prime"], p.get("Jz_prime", p["J_prime"]), lambda i, j, d: 1.0),
        ]

    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, math.sqrt(3) / 2])
    basis = [np.zeros(2)] if fam == "triangular_2d" else [np.zeros(2), a1 / 2, a2 / 2]
    xy = np.array([r1 * a1 + r2 * a2 + b for r1, r2 in snake for b in basis])
    periods = ([l1 * a1] if p["bc_x"] == "periodic" else []) + ([l2 * a2] if p["bc_y"] == "periodic" else [])
    if fam == "triangular_2d":
        # D points out of the bond directions 0, 120 and 240 degrees (counter-clockwise around "up" triangles).
        def sign(i: int, j: int, d: np.ndarray) -> float:
            angle = round(math.degrees(math.atan2(d[1], d[0]))) % 360
            return 1.0 if angle in (0, 120, 240) else -1.0

        return xy, periods, [(1.0, p["J"], p.get("Jz", p["J"]), sign)]

    def sign_kagome(i: int, j: int, d: np.ndarray) -> float:
        return 1.0 if (j - i) % 3 == 1 else -1.0  # sublattices 0 -> 1 -> 2 -> 0

    return xy, periods, [(0.5, p["J"], p.get("Jz", p["J"]), sign_kagome)]


# ----------------------------------------------------------------------------------------------------------
# Random models
# ----------------------------------------------------------------------------------------------------------
def coupling(rng: np.random.Generator, lo: float = 0.2, hi: float = 1.5) -> float:
    return float(rng.uniform(lo, hi) * rng.choice([-1.0, 1.0]))


FIELDS = ("general", "z", "none")


def random_field(rng: np.random.Generator, p: Dict[str, Any], tags: List[str], kind: str, full: bool = False) -> None:
    """`full`: g and mu_b always differ from their defaults (for families with few cases)."""
    if kind != "none":
        b = rng.uniform(-0.8, 0.8, 3)
        p["B_cubic"] = (0.0, 0.0, float(b[2])) if kind == "z" else tuple(float(v) for v in b)
        tags.append(f"field_{kind}")
        if rng.random() < 0.6 or full:
            p["g_ab"], p["g_c"] = float(rng.uniform(0.5, 2.5)), float(rng.uniform(0.5, 2.5))
            tags.append("g")
        if rng.random() < 0.3 or full:
            p["mu_b"] = float(rng.uniform(0.5, 1.5))
            tags.append("mu_b")


def random_vacancy(rng: np.random.Generator, n: int, p: Dict[str, Any], tags: List[str], wanted: bool) -> None:
    if wanted:
        p["vacancy_sites"] = (int(rng.integers(n)),)
        tags.append("vacancy")


#: (XXZ, DM, field, vacancy) of the chain cases in turn, so that every input meets every other one.
CHAIN_MIX = (
    (False, True, "general", False),
    (True, False, "z", False),
    (False, False, "none", False),
    (True, False, "z", True),
    (False, True, "z", True),
    (True, True, "none", False),
    (True, False, "none", True),
    (True, False, "z", False),
    (False, True, "general", True),
    (True, False, "general", False),
)


def draw_chain(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    n = int(rng.integers(3, 8))
    bc = str(rng.choice(["open", "periodic"]))
    p: Dict[str, Any] = dict(family="heisenberg_xyz_chain", n_sites=n, bc_x=bc, bc_y="open", Dm=(0.0, 0.0, 0.0))
    tags = [bc]
    p.update(Jx=coupling(rng), Jy=coupling(rng), Jz=coupling(rng))
    xxz, dm, field, vacancy = CHAIN_MIX[index % len(CHAIN_MIX)]
    if xxz:
        p["Jy"] = p["Jx"]
        tags.append("xxz")
    if dm:
        p["Dm"] = tuple(float(v) for v in rng.uniform(-0.5, 0.5, 3))
        tags.append("dm")
    random_field(rng, p, tags, field)
    random_vacancy(rng, n, p, tags, vacancy)
    return p, tags


def draw_honeycomb(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    fam = HONEYCOMB[index % 3]
    p: Dict[str, Any] = dict(family=fam, l1=2, l2=2)
    p["bc_x"], p["bc_y"] = str(rng.choice(["open", "periodic"])), str(rng.choice(["open", "periodic"]))
    tags = [fam]
    p["K"] = coupling(rng)
    if index % 2:
        p.update(Kx=coupling(rng), Ky=coupling(rng), Kz=coupling(rng))
        tags.append("anisotropic_k")
    if fam != "kitaev_honeycomb":
        p["J"] = coupling(rng)
    if fam == "jkgamma_j3":
        p["Gamma"], p["J3"] = coupling(rng, 0.1, 0.6), coupling(rng, 0.1, 0.6)
    if fam == "kitaev_honeycomb" and index % 6 < 3:
        p["kappa"] = coupling(rng, 0.05, 0.2)
        tags.append("kappa")
    random_field(rng, p, tags, FIELDS[(index // 3) % 3], full=True)
    random_vacancy(rng, 8, p, tags, index % 7 == 4)
    return p, tags


def draw_planar(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    fam = PLANAR[index % 3]
    p: Dict[str, Any] = dict(family=fam)
    if fam == "triangular_2d":
        p["l1"], p["l2"] = [(2, 2), (3, 2), (2, 3), (4, 2)][int(rng.integers(4))]
    else:
        p["l1"], p["l2"] = [(2, 1), (1, 2)][int(rng.integers(2))]
    # A single cell has no periodic direction: its neighbour is itself.
    p["bc_x"] = str(rng.choice(["open", "periodic"])) if (p["l1"] > 1 or fam == PLANAR[2]) else "open"
    p["bc_y"] = str(rng.choice(["open", "periodic"])) if (p["l2"] > 1 or fam == PLANAR[2]) else "open"
    tags = [fam]
    p["J"] = coupling(rng)
    if rng.random() < 0.6:
        p["Jz"] = coupling(rng)
        tags.append("jz")
    if fam == "shastry_sutherland_2d":
        p["J_prime"] = coupling(rng)
        if rng.random() < 0.5:
            p["Jz_prime"] = coupling(rng)
            tags.append("jz_prime")
    elif index % 4 != 3:
        d = rng.uniform(-0.5, 0.5, 3)
        general = index % 2 == 0
        p["Dm"] = tuple(float(v) for v in d) if general else (0.0, 0.0, float(d[2]))
        tags += ["dm"] + (["dm_general"] if general else [])
    random_field(rng, p, tags, FIELDS[(index // 3 + index) % 3])
    n = {"triangular_2d": 1, "kagome_2d": 3, "shastry_sutherland_2d": 4}[fam] * p["l1"] * p["l2"]
    random_vacancy(rng, n, p, tags, index % 5 >= 3)
    return p, tags


def draw_toric(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    p: Dict[str, Any] = dict(family="toric_code_2d", l1=2, l2=2, bc_x="periodic", bc_y="periodic")
    p.update(Je=float(rng.uniform(0.3, 1.5)), Jm=float(rng.uniform(0.3, 1.5)), hx_toric=0.0, hz_toric=0.0)
    tags = []
    if index % 3:
        p.update(hx_toric=coupling(rng, 0.05, 0.4), hz_toric=coupling(rng, 0.05, 0.4))
        tags.append("field_toric")
    if index % 3 == 2:
        random_field(rng, p, tags, "general", full=True)
    return p, tags


def draw_graph(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    n = int(rng.integers(4, 8))
    pairs = {(i, int(rng.integers(i))) for i in range(1, n)}  # a random tree keeps the graph connected
    pairs |= {tuple(sorted(rng.choice(n, 2, replace=False).tolist(), reverse=True)) for _ in range(3)}
    general = index % 2 == 0
    bonds = []
    for i, j in sorted(pairs):
        if general:
            m = rng.uniform(-1.0, 1.0, (3, 3))
        else:
            jxy, jz, dz = coupling(rng), coupling(rng), float(rng.uniform(-0.4, 0.4))
            m = np.diag([jxy, jxy, jz]) + ref.dm_matrix((0.0, 0.0, dz))
        bonds.append((i, j, tuple(tuple(float(v) for v in row) for row in m)))
    p: Dict[str, Any] = dict(family="custom_spin_lattice", n=n, bonds=tuple(bonds))
    tags = ["general_exchange" if general else "xxz"]
    random_field(rng, p, tags, FIELDS[index % 3])
    random_vacancy(rng, n, p, tags, index % 5 >= 3)
    return p, tags


def draw_site_fields(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    """A graph with a field on every site, along z for index 0, 1 (XXZ bonds, S^z conserved), else in any direction."""
    p, _ = draw_graph(rng, 1 if index % 3 < 2 else 0)
    for key in ("B_cubic", "g_ab", "g_c", "mu_b", "vacancy_sites"):
        p.pop(key, None)
    fields = rng.uniform(-1.0, 1.0, (p["n"], 3))
    if index % 3 < 2:
        fields[:, :2] = 0.0
        fields[:, 2] -= (2 * (index % 3) - 1) * 0.6  # mostly up for index 0, mostly down for index 1
    p["local_fields"] = tuple(tuple(float(x) for x in row) for row in fields)
    return p, ["site_fields"] + ([] if index % 3 == 2 else ["axial"])


def draw_kitaev_torus(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    l1, l2 = [(2, 2), (3, 2), (2, 3)][index % 3]
    p: Dict[str, Any] = dict(family="kitaev_honeycomb", l1=l1, l2=l2, bc_x="periodic", bc_y="periodic", K=1.0)
    p.update(Kx=coupling(rng), Ky=coupling(rng), Kz=coupling(rng))
    return p, []


def draw_kappa_torus(rng: np.random.Generator, index: int) -> Tuple[Dict[str, Any], List[str]]:
    p: Dict[str, Any] = dict(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic")
    p.update(K=coupling(rng), kappa=coupling(rng, 0.05, 0.2))
    return p, ["kappa"]


GENERATORS = {
    "chain": (draw_chain, 10),
    "honeycomb": (draw_honeycomb, 9),
    "planar": (draw_planar, 9),
    "toric": (draw_toric, 3),
    "graph": (draw_graph, 6),
    "site_fields": (draw_site_fields, 3),
    "kappa_torus": (draw_kappa_torus, 2),
}


def make_spec(p: Mapping[str, Any]) -> Any:
    kw = dict(p)
    if p["family"] == "custom_spin_lattice":
        kw["num_spins"] = kw["n_sites"] = kw.pop("n")
        kw["custom_bonds"] = [(i, j, np.asarray(m)) for i, j, m in kw.pop("bonds")]
        if "local_fields" in kw:
            kw["metadata"] = {"local_fields": np.asarray(kw.pop("local_fields"))}  # as `CrystalSpinGraph.to_spec` does
    return eq.SpinModelSpec(**kw)


# ----------------------------------------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------------------------------------
def _has(*tags: str) -> Any:
    return lambda case: all(t in case.features for t in tags)


def _kx_replaces_ky_kz(case: h.Case) -> bool:
    return "anisotropic_k" in case.features and case.params["family"] != "kitaev_honeycomb"


def _conserves_sz(case: h.Case) -> bool:
    b = case.params.get("B_cubic", (0.0, 0.0, 0.0))
    return case.generator == "chain" and "xxz" in case.features and "dm" not in case.features and b[0] == b[1] == 0.0


#: IDs: `docs/audits/audit_findings_appendix.md`; `RE-n` were found by these random tests.
KNOWN: Sequence[h.KnownDefect] = (
    h.KnownDefect(
        "HT-8", "*", "*", lambda c: c.generator == "honeycomb" and "vacancy" in c.features,
        "vacancies are ignored in the Kitaev-type families",
    ),
    h.KnownDefect(
        "HF-6", "*/cpp", "*", _kx_replaces_ky_kz,
        "the C++ ED and CAMPS of jkgamma_j3 and kitaev_heisenberg use Kx for all three bonds",
    ),
    h.KnownDefect(
        "HT-9", "*mps/cpp", "no crash", lambda c: c.generator == "chain" and "vacancy" in c.features,
        "MPS and CAMPS of a chain with a vacancy crash in C++ (register size)",
    ),
    h.KnownDefect(
        "CA-4", "*mps/*", "*S^z*", _has("vacancy"),
        "MPS and CAMPS keep a vacancy as a free spin and count its moment",
    ),
    h.KnownDefect(
        "RE-1a", "[ea][du]*", "*", lambda c: _conserves_sz(c) and "vacancy" in c.features,
        "ED of an XXZ chain with a vacancy searches only the sector nearest S^z = 0 and drops Jz when Jx = 0 "
        "(lab.py, branch python_xxz_u1_sector_lanczos; the same branch serves chains above 18 sites)",
    ),
    h.KnownDefect(
        "RE-1b", "[ea][du]*", "local S^z", lambda c: _conserves_sz(c) and "magnetized" in c.features,
        "lab ED of an XXZ chain without a vacancy takes local_sz from the sector nearest S^z = 0 although the ground "
        "state (whose energy it reports) is in another sector",
    ),
    h.KnownDefect(
        "RE-4", "*mps/*", "energy (excited state)", lambda c: True,
        "MPS and CAMPS can stop in an excited eigenstate, and the certificate still says 'high' because it looks at "
        "the variance only; pure-Python CAMPS on the Kitaev torus with kappa does so for most seeds",
        always=False,
    ),
    h.KnownDefect(
        "HF-9", "*mps/*", "gap (missed level)", lambda c: True,
        "the excited state of MPS and CAMPS can converge on a higher level, so the gap is too large without a warning",
        always=False,
    ),
    h.KnownDefect(
        "RE-5", "*mps/cpp", "energy is finite", lambda c: True,
        "C++ MPS and CAMPS return NaN (None) for some seeds, certified 'high': Eigen 3.4.0 BDCSVD takes the root of a "
        "rounding error when singular values nearly coincide (lattice_graph_camps_eigen.hpp:731, camps_eigen.hpp:1994)",
        always=False,
    ),
    h.KnownDefect(
        "RE-5", "*mps/cpp", "no crash", lambda c: c.params["family"] == "kitaev_honeycomb" and "B_cubic" not in c.params,
        "the same NaN raises TypeError in the free-Majorana cross-check of lab.py",
        always=False,
    ),
    h.KnownDefect(
        "RE-2", "[ea][du]*", "[gm]*", lambda c: "vacancy" in c.features and c.generator in ("planar", "graph"),
        "full-space ED keeps a vacancy as a free spin: the gap is 0 and the mean spin counts it",
    ),
    h.KnownDefect(
        "RE-9", "[ea][du]*", "*", lambda c: {"site_fields", "axial"} <= c.features,
        "with fields on single sites the ED assumes E(-S^z) = E(S^z): S^z < 0 is not searched and every level counts "
        "twice, so the energy can be too high and the gap 0 (plateaus.py, exact_ground_ed_across_sectors, symmetric_sz)",
    ),
    h.KnownDefect(
        "RE-3", "[ea][du]*", "gap", lambda c: "saturated" in c.features and c.generator in ("planar", "graph"),
        "sector ED reports gap 0 when the fully polarized state is the ground state: a sector with one state gets "
        "intra_sector_gap = 0, which enters the list of levels (plateaus.py, exact_ground_ed_across_sectors)",
    ),
)


class TestRandomSpinGroundStates(h.Suite):
    #: Reached with either backend; most of the slack is for refusals.
    minimum = {"pauli": 25, "ed/*": 50, "mps/*": 35, "camps/*": 35, "auto/*": 50, "free_majorana/*": 3, "stabilizer/*": 1}

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger("test_random_ed_spin_ground_state", KNOWN)
        for name, (draw, count) in GENERATORS.items():
            for case in h.draw_cases(name, count, draw):
                check_case(cls.ledger, case)
        for case in h.draw_cases("kitaev_torus", 3, draw_kitaev_torus):
            exact = exact_cluster(case.params).lanczos_ground_energy()
            check_energy_only(cls.ledger, case, "free_majorana", exact)

    def test_tolerances_reject_wrong_models(self) -> None:
        """Negative control: dropping or changing any one input must move the exact answer beyond the tolerance."""
        spoil = {
            "B_cubic": lambda v: (v[0], v[1], 0.0),
            "g_ab": lambda v: 1.0,
            "g_c": lambda v: 1.0,
            "mu_b": lambda v: 1.0,
            "Dm": lambda v: (v[0], v[1], -v[2]),
            "Gamma": lambda v: 0.95 * v,
            "J3": lambda v: 0.95 * v,
            "kappa": lambda v: -v,
            "Kz": lambda v: 1.05 * v,
            "Jz": lambda v: 1.05 * v,
            "Jz_prime": lambda v: 1.05 * v,
            "vacancy_sites": lambda v: ((v[0] + 1) % 2,),
        }
        tried: Dict[str, int] = {}
        caught: Dict[str, int] = {}
        for name, (draw, count) in GENERATORS.items():
            for case in h.draw_cases(name, count, draw):
                e = exact_cluster(case.params).eigh()[0]
                for key, change in spoil.items():
                    if key not in case.params or change(case.params[key]) == case.params[key]:
                        continue
                    wrong = exact_cluster({**case.params, key: change(case.params[key])}).eigh()[0]
                    tol = ENERGY_RTOL * max(1.0, float(np.abs(e).max()))
                    tried[key] = tried.get(key, 0) + 1
                    caught[key] = caught.get(key, 0) + int(h.rejects(tol, e[0], wrong[0]))
        for key in spoil:
            if h.ONLY and key not in tried:
                continue
            with self.subTest(changed=key):
                # Symmetry protects single cases (a D sign on a bipartite cluster, a field on a singlet).
                self.assertGreater(caught.get(key, 0), 0, f"changing {key} never changed E0 ({tried.get(key, 0)} tried)")


class TestReference(unittest.TestCase):
    """The exact side against closed forms, so that a mismatch above can be blamed on the solver."""

    def test_spin_algebra_and_dimer(self) -> None:
        for two_s in (1, 2, 3):
            s = ref.spin_matrices(two_s)
            np.testing.assert_allclose(s[0] @ s[1] - s[1] @ s[0], 1j * s[2], atol=1e-14)
        d, j = 0.7, 1.3
        dimer = ref.SpinCluster(2, [(0, 1, j * np.eye(3) + ref.dm_matrix((0.0, 0.0, d)))])
        # analytic: S^z = 0 block of J S.S + D z.(S x S) has -J/4 +- sqrt(J^2 + D^2)/2, the triplet m = +-1 has J/4
        root = math.sqrt(j * j + d * d) / 2
        np.testing.assert_allclose(dimer.eigh()[0], sorted([-j / 4 - root, j / 4, j / 4, -j / 4 + root]), atol=1e-13)

    def test_xy_ring_is_free_fermions(self) -> None:
        n = 6
        ring = ref.SpinCluster(n, [(i, j, np.diag([-1.0, -1.0, 0.0])) for i, j in ref.chain_bonds(n, True)])
        # analytic: Jordan-Wigner with 3 (odd) fermions gives periodic hopping 1/2, E = -sum cos k
        filled = sorted(-math.cos(2 * math.pi * k / n) for k in range(n))[: n // 2]
        self.assertAlmostEqual(ring.eigh()[0][0], sum(filled), places=12)

    def test_shastry_sutherland_dimer_state(self) -> None:
        p = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="periodic", bc_y="periodic", J=1.0, J_prime=0.4)
        # analytic: the product of singlets on the orthogonal dimers is exact, E = -3 J / 4 per dimer
        self.assertAlmostEqual(exact_cluster(p).eigh()[0][0], -0.75 * 4, places=12)

    def test_kitaev_plaquettes_commute(self) -> None:
        p = dict(family="kitaev_honeycomb", l1=2, l2=2, bc_x="open", bc_y="open", K=1.0, Kx=0.7, Ky=-0.4, kappa=0.1)
        c = exact_cluster(p)
        # The hexagon of cell (0, 0), sites 2 (r1 l2 + r2) + s. W is the product of 2 S^(outward bond flavour).
        hexagon = [(0, 2), (5, 1), (4, 0), (7, 2), (2, 1), (3, 0)]
        w = c.embed({i: 2 * c.s[a] for i, a in hexagon})
        ham = c.hamiltonian()
        self.assertLess(np.abs(ham @ w - w @ ham).max(), 1e-13)

    def test_lanczos_agrees_with_dense(self) -> None:
        for case in h.draw_cases("planar", 3, draw_planar):
            c = exact_cluster(case.params)
            self.assertAlmostEqual(c.lanczos_ground_energy(), c.eigh()[0][0], places=9)


def check_case(led: h.Ledger, case: h.Case) -> None:
    exact = exact_cluster(case.params)
    e, v = exact.eigh()
    scale = max(1.0, float(np.abs(e).max()))
    gap = float(e[1] - e[0])
    gs = v[:, 0]
    sz = np.array([np.vdot(gs, exact.spin(i, 2) @ gs).real for i in range(exact.n)])
    if gap > 1e-6 and abs(abs(sz.sum()) - exact.n / 2) < 1e-9:
        case = case.tagged("saturated")
    if gap > 1e-6 and min(abs(sz.sum()), abs(sz.sum() - 0.5)) > 1e-6:
        case = case.tagged("magnetized")  # the ground state is not in the sector S^z = 0 or +1/2

    spec = led.run(case, "spec", lambda: make_spec(case.params))
    if spec is None:
        return
    table = led.run(case, "pauli", lambda: build_pauli_hamiltonian(spec)[0])
    if table is not None:
        led.compare(case, "pauli", "spectrum", table_spectrum(table, exact.n), e, 1e-10 * scale)

    chi = 2 ** (exact.n // 2)
    for solver in ("ed", "mps", "camps", "auto"):
        for cpp in h.BACKENDS:
            if solver in ("mps", "camps") and not cpp and h.HAS_CPP and case.index % 3 and case.generator != "kappa_torus":
                continue  # pure Python tensor networks take seconds; the pure-Python CI job runs all of them
            route = f"{solver}/{h.backend_name(cpp)}"
            seed = 2 if case.generator == "kappa_torus" else 7  # RE-4 shows up for seed 2
            res = led.run(
                case, route, lambda: eq.run_experiment(spec, solver=solver, use_cpp=cpp, chi_max=max(chi, 8), seed=seed)
            )
            if res is None:
                continue
            obs = res["observables"]
            energy, tol = obs.get("energy"), ENERGY_RTOL * scale
            finite = energy is not None and math.isfinite(energy)
            if not led.compare(case, route, "energy is finite", float(finite), 1.0, 0.0):
                continue
            if solver in ("mps", "camps"):
                variance = obs.get("energy_variance")
                led.compare(case, route, "variational bound", max(0.0, e[0] - energy), 0.0, tol)
                if not str(res["certificate"].get("eigenstate_quality")).startswith("high"):
                    # The route says itself that it is not converged. Its variance must then reach the nearest level
                    # (Weinstein: some eigenvalue lies within the standard deviation of H).
                    miss = float(np.abs(e - energy).min()) - math.sqrt(max(0.0, float(variance)))
                    led.compare(case, route, "variance covers a level", max(0.0, miss), 0.0, tol)
                    led.refused[route].append(f"{case.generator}:{case.index} reported as not converged")
                    continue
                if excited_eigenstate(energy, variance, e, tol):
                    led.compare(case, route, "energy (excited state)", energy, e[0], tol)
                    continue
                tol += temple_slack(energy, variance, e, scale)
            if not led.compare(case, route, "energy", energy, e[0], tol):
                continue  # the state is wrong, so its other observables say nothing new
            if obs.get("gap") is not None:
                g_tol = 1e-5 * scale + tol
                if solver in ("mps", "camps") and float(obs["gap"]) > gap + g_tol:
                    led.compare(case, route, "gap (missed level)", obs["gap"], gap, g_tol)
                else:
                    led.compare(case, route, "gap", obs["gap"], gap, g_tol)
            if gap < 0.02 * scale:
                continue  # the magnetization of a (nearly) degenerate ground state is not defined
            # Weight outside the ground state is at most (E - E0) / gap, which moves a spin component by its root.
            spin_tol = SPIN_TOL + math.sqrt(max(0.0, min(float(energy) - e[0], tol)) / gap)
            m = reported_mz(obs, exact)
            if m is not None:
                led.compare(case, route, "mean S^z", m, float(sz.mean()), spin_tol)
            local = obs.get("local_sz")
            if local is not None:
                local = np.asarray(local, dtype=float)
                local = local[exact.active] if len(local) > exact.n else local
                led.compare(case, route, "local S^z", local, sz, spin_tol)
    if case.generator == "toric" and "field_toric" not in case.features:
        check_energy_only(led, case, "stabilizer", float(e[0]))


def excited_eigenstate(energy: float, variance: float | None, levels: np.ndarray, tol: float) -> bool:
    """A sweep converged (zero variance) on an exact excited level: a missed ground state, not a wrong Hamiltonian."""
    if energy - levels[0] <= tol or variance is None or not 0.0 <= variance <= tol:
        return False
    return bool(np.abs(levels - energy).min() <= tol)


def temple_slack(energy: float, variance: float | None, levels: np.ndarray, scale: float) -> float:
    """
    Energy error that the reported variance admits: Temple's inequality `E - E0 <= var / (E1 - E)` for `E < E1`. It is
    capped at 1e-3 of the spectrum, so a large reported variance cannot excuse a wrong energy.
    """
    if variance is None or not variance > 0.0 or energy >= levels[1]:
        return 0.0
    return min(variance / (levels[1] - energy), 1e-3 * scale)


def reported_mz(obs: Mapping[str, Any], exact: ref.SpinCluster) -> float | None:
    """Mean `S^z` per active spin from whichever key the route reports."""
    if obs.get("magnetization_m_over_msat") is not None:
        return 0.5 * float(obs["magnetization_m_over_msat"])
    for key in ("mag_xyz", "magnetization"):
        if obs.get(key) is not None:
            return float(np.asarray(obs[key], dtype=float).ravel()[2])
    return None


def check_energy_only(led: h.Ledger, case: h.Case, solver: str, exact: float) -> None:
    for cpp in h.BACKENDS:
        route = f"{solver}/{h.backend_name(cpp)}"
        res = led.run(case, route, lambda: eq.run_experiment(make_spec(case.params), solver=solver, use_cpp=cpp))
        if res is not None:
            led.compare(case, route, "energy", res["observables"].get("energy"), exact, ENERGY_RTOL * max(1.0, abs(exact)))


def table_spectrum(table: Any, n_active: int) -> np.ndarray:
    """
    Spectrum of a package Pauli table, from its terms only. A register that keeps vacant sites as idle qubits is
    accepted: each idle qubit doubles every level, and one copy is returned.
    """
    terms = table.to_terms(tol=0.0)
    constant = sum(c for c, ops in terms if not ops)
    products = [(c * 2.0 ** len(ops), [(q, "XYZ".index(a)) for q, a in ops]) for c, ops in terms if ops]
    e = ref.SpinCluster(int(table.num_qubits), [], products=products).eigh()[0] + constant
    copies = 2 ** (int(table.num_qubits) - n_active)
    levels = e.reshape(-1, copies)
    return levels[:, 0] if copies > 1 and np.ptp(levels, axis=1).max() < 1e-9 else e


if __name__ == "__main__":
    unittest.main()
