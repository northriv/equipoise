# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized thermodynamics test of every finite-temperature spin-1/2 solver against an independent exact
diagonalization (`tests/random_ed_harness.py` explains seeds, replay and known defects).

Per random model and temperature: energy, free energy, entropy, heat capacity, magnetization vector and the full 3x3
isothermal (Kubo) susceptibility tensor. Three suites, by the kind of error a route is allowed to have:

- exact routes (full spectrum, U(1) sectors, irreducible blocks): agreement to rounding;
- purification: imaginary-time step and field step only, because the bond dimension exceeds the exact Schmidt rank (the
  clusters of 7 and 8 spins are truncated; they run at high temperature, where this error can be estimated);
- sampling routes (FTLM, TPQ, METTS, SSE): the difference in units of the reported error bar, and per route the common
  relative error of all its results (`CommonError`), which sees a wrong factor that is smaller than one error bar.

A declared defect does not switch the comparison off. Where its cause tells which wrong value it gives, that value is
computed here as well (`known` in `judge`), and only a result that agrees with it counts as the declared defect.

Conventions of the reference (documented in `SpinModelSpec`, `FrustratedSpin2DModel` and `CrystalSpinGraph`):
`H = sum S^T A S - mu_b B . (g S) - h_pin S^z (pinned sublattice) - local field`, energies per remaining site, molar
quantities per mole of remaining sites, `M_a = sum_b g_ab <S^b>`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
import sys
import unittest
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_reference as ref  # noqa: E402
import random_ed_harness as h  # noqa: E402

import test_random_ed_spin_ground_state as gs  # noqa: E402  (the module, so that its tests do not run twice)

import equipoise as eq  # noqa: E402
from equipoise.ftlm import run_ftlm_thermodynamics  # noqa: E402
from equipoise.lattice_graph import CrystalSpinGraph  # noqa: E402
from equipoise.metts import run_metts_thermodynamics  # noqa: E402
from equipoise.plateaus import FrustratedSpin2DModel  # noqa: E402
from equipoise.purification import run_purification_thermodynamics  # noqa: E402
from equipoise.sse_qmc import run_sse_thermodynamics  # noqa: E402
from equipoise.symmetry import SymmetryReducedSolver  # noqa: E402
from equipoise.tpq import run_tpq_thermodynamics  # noqa: E402

# ref: SI Brochure, 9th ed. (2019), exact defining constants h, e and c
H_PLANCK, E_CHARGE, C_LIGHT = 6.62607015e-34, 1.602176634e-19, 299792458.0
#: meV per energy unit of the couplings.
UNITS: Dict[str, float] = {
    "meV": 1.0,
    "K": ref.KB_MEV_PER_K,
    "cm-1": 1e3 * H_PLANCK * C_LIGHT * 100.0 / E_CHARGE,
    "GHz": 1e3 * H_PLANCK * 1e9 / E_CHARGE,
}
ZERO3 = (0.0, 0.0, 0.0)
UPPER = ((0, 1), (0, 2), (1, 2))


# ----------------------------------------------------------------------------------------------------------
# Exact thermodynamics
# ----------------------------------------------------------------------------------------------------------
def crystal_frame(axes_of: str) -> np.ndarray:
    """Columns: crystal axes `a, b, c` in the frame of the exchange matrices (cubic for the Kitaev families)."""
    if axes_of in gs.HONEYCOMB:
        return np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]]).T / np.sqrt([6.0, 2.0, 3.0])
    return np.eye(3)


def pinned_sites(p: Mapping[str, Any]) -> List[int]:
    """
    Sites that feel `pinning_field`. The colours are documented only as "sublattice"; the numbering used here was read
    from the code (`plateaus.py`): triangular `(r1 - r2) mod 3`; kagome `3 ((r1 - r2) mod 3) + basis site`;
    Shastry-Sutherland 0 for both sites of the first dimer of a cell and 1 for the second; graphs: their own labels.
    """
    fam, colour = p["family"], int(p.get("pinning_sublattice", 0))
    if fam == "custom_spin_lattice":
        labels = list(p.get("three_color_labels", [0] * p["n"]))
    else:
        l1, l2 = p["l1"], p["l2"]
        cells = [(r1, r2) for r1 in range(l1) for r2 in (range(l2) if r1 % 2 == 0 else range(l2 - 1, -1, -1))]
        if fam == "triangular_2d":
            labels = [(r1 - r2) % 3 for r1, r2 in cells]
        elif fam == "kagome_2d":
            labels = [3 * ((r1 - r2) % 3) + s for r1, r2 in cells for s in range(3)]
        elif fam == "shastry_sutherland_2d":
            labels = [d for _ in cells for d in (0, 0, 1, 1)]
        else:
            raise AssertionError(fam)
    return [i for i, c in enumerate(labels) if c == colour]


#: Parameters that this file adds to those of `gs.exact_cluster`.
OWN_KEYS = ("pinning_field", "pinning_sublattice", "three_color_labels", "local_fields", "g_tensor", "energy_unit")
OWN_KEYS += ("field_input", "field_tesla", "field_direction", "g_argument", "as_object")


def exact_cluster(p: Mapping[str, Any]) -> ref.SpinCluster:
    """`gs.exact_cluster` plus a general g tensor, site-dependent fields and the pinning field."""
    c = gs.exact_cluster({k: v for k, v in p.items() if k not in OWN_KEYS})
    n = max(c.active[-1], *p.get("vacancy_sites", (0,))) + 1
    extra = np.zeros((n, 3))
    if "local_fields" in p:
        extra += np.asarray(p["local_fields"], dtype=float)
    if p.get("pinning_field", 0.0):
        extra[pinned_sites(p), 2] += p["pinning_field"]
    c.fields = np.array(c.fields) + extra[c.active]
    if "g_tensor" in p:  # the parameters then hold g_ab = g_c = 1, so the uniform part of `c.fields` is mu_b B
        b = p.get("mu_b", 1.0) * np.asarray(p.get("B_cubic", ZERO3))
        c.fields = c.fields - b + np.asarray(p["g_tensor"]).T @ b
    if "field_tesla" in p:
        c.fields = c.fields + ref.MU_B_MEV_PER_T / unit_of(p) * (moment_g(p).T @ np.asarray(p["field_tesla"]))
    return c


def unit_of(p: Mapping[str, Any]) -> float:
    return UNITS[p.get("energy_unit", "meV")]


@dataclass(frozen=True)
class Exact:
    """Exact answers on the temperature grid, in the units of the package's result objects."""

    u: np.ndarray  # meV per site
    f: np.ndarray  # meV per site
    s: np.ndarray  # J/(mol K)
    c: np.ndarray  # J/(mol K)
    m: np.ndarray  # (T, 3) Bohr magnetons per site
    chi: np.ndarray  # (T, 3, 3) emu/mol


def exact_thermodynamics(cluster: ref.SpinCluster, unit: float, g: np.ndarray, temps: np.ndarray) -> Exact:
    """`unit`: meV per energy unit of the cluster Hamiltonian; `g`: tensor of the measured moment."""
    e, v = cluster.eigh()
    eig, n = (e * unit, v), cluster.n
    moments = [cluster.moment(a, g) for a in range(3)]
    rows: List[Tuple[Any, ...]] = []
    for t in temps:
        beta = 1.0 / (ref.KB_MEV_PER_K * t)
        x = ref.thermal_scalars(eig[0], beta)
        m = [ref.thermal_average(eig, a, beta) / n for a in moments]
        chi = np.zeros((3, 3))
        for a, b in ((0, 0), (1, 1), (2, 2)) + UPPER:  # symmetric for Hermitian operators
            chi[a, b] = chi[b, a] = ref.CHI_EMU * ref.kubo_susceptibility(eig, moments[a], moments[b], beta) / n
        rows.append((x["U"] / n, x["F"] / n, ref.R_GAS * x["S"] / n, ref.R_GAS * x["C"] / n, m, chi))
    return Exact(*(np.array([r[k] for r in rows]) for k in range(6)))


def backends(index: int) -> List[bool]:
    """Values of `use_cpp` for a model. Next to the extension, pure Python runs the odd ones; alone it runs all."""
    return [use_cpp for use_cpp in h.BACKENDS if use_cpp or not h.HAS_CPP or index % 2 == 1]


def width_per_site(cluster: ref.SpinCluster) -> float:
    """Bandwidth per site, about the coupling scale (1 for free spins without a field, whose spectrum is flat)."""
    e = cluster.eigh()[0]
    width = float(e[-1] - e[0])
    return width / cluster.n if width > 1e-9 else 1.0


def temperature_grid(cluster: ref.SpinCluster, unit: float, fractions: Sequence[float]) -> np.ndarray:
    """`k_B T` in multiples of the bandwidth per site."""
    return np.array(fractions) * unit * width_per_site(cluster) / ref.KB_MEV_PER_K


#: Other seeds need not draw every feature.
DEFAULT_RUN = h.BASE_SEED == h.DEFAULT_SEED and not h.ONLY

#: Far below, at and far above the coupling scale.
FRACTIONS = (0.12, 0.8, 5.0)


# ----------------------------------------------------------------------------------------------------------
# Random models
# ----------------------------------------------------------------------------------------------------------
Draw = Tuple[Dict[str, Any], List[str]]


def random_g(rng: np.random.Generator) -> List[List[float]]:
    """
    A general, not symmetric g tensor. Every other one leaves `M_z = g_zz S^z`: the longitudinal moment is then
    conserved by axial exchange while the transverse ones contain a part of it.
    """
    g = np.diag(rng.uniform(1.0, 2.5, 3)) + rng.uniform(-0.5, 0.5, (3, 3))
    if rng.random() < 0.5:
        g[2, :2] = 0.0
    return [[float(x) for x in row] for row in g]


def random_unit(rng: np.random.Generator, p: Dict[str, Any], tags: List[str]) -> None:
    p.pop("energy_unit", None)
    unit = str(rng.choice(list(UNITS)))
    if unit != "meV":
        p["energy_unit"] = unit
        tags.append("unit")


def draw_chain(rng: np.random.Generator, index: int) -> Draw:
    p, tags = gs.draw_chain(rng, index)
    random_unit(rng, p, tags)
    if "B_cubic" not in p:
        # The solver argument `g_tensor` sets the measured moment only, so it is unambiguous without a field.
        p["g_argument"] = random_g(rng)
        tags.append("g_argument")
    if index % 6 == 1 and "xxz" in tags and "field_general" not in tags:  # D along z keeps S^z conserved
        p["Dm"] = (0.0, 0.0, float(rng.uniform(0.2, 0.6)))
        tags.append("dm_z")
    return p, tags


def draw_symmetric(rng: np.random.Generator, index: int) -> Draw:
    """
    Models of high symmetry, which the other generators hardly draw and for which two of the exact routes have code of
    their own: no field, exchange isotropic (total spin conserved) or in the next three models XXZ (degenerate sectors
    +-S^z), in turn on a chain, a random graph and a planar lattice. g is a multiple of 1 in two models of four, so that
    each kind of lattice gets isotropic exchange together with an isotropic g (chi_xx = chi_zz) and without it.
    """
    kind, isotropic = ("chain", "graph", "planar")[index % 3], index // 3 % 2 == 0

    def exchange() -> Tuple[float, float]:
        jxy = gs.coupling(rng)
        return jxy, jxy if isotropic else gs.coupling(rng)

    if kind == "chain":
        p: Dict[str, Any] = dict(family="heisenberg_xyz_chain", n_sites=int(rng.integers(4, 8)), bc_y="open")
        p.update(bc_x=str(rng.choice(["open", "periodic", "periodic"])), Dm=ZERO3)
        jxy, p["Jz"] = exchange()
        p.update(Jx=jxy, Jy=jxy)
    elif kind == "graph":
        p = gs.draw_graph(rng, 2)[0]
        p["bonds"] = tuple((i, j, np.diag([a, a, b]).tolist()) for (i, j, _), (a, b) in
                           zip(p["bonds"], [exchange() for _ in p["bonds"]]))  # fmt: skip
    else:
        p = gs.draw_planar(rng, index // 3)[0]
        for name in ("Jz", "Jz_prime", "Dm"):
            p.pop(name, None)
        p["J"], p["Jz"] = exchange()
    for name in ("B_cubic", "g_ab", "g_c", "mu_b", "vacancy_sites"):
        p.pop(name, None)
    tags = ["isotropic" if isotropic else "xxz", kind]
    random_unit(rng, p, tags)
    p["g_argument"] = (float(rng.uniform(1.0, 2.5)) * np.eye(3)).tolist() if index % 4 >= 2 else random_g(rng)
    return p, tags


def draw_honeycomb(rng: np.random.Generator, index: int) -> Draw:
    """2x2 cells (8 spins), the field given in the cubic frame, the crystal frame, spherically or along [111]."""
    p, tags = gs.draw_honeycomb(rng, index)
    random_unit(rng, p, tags)
    if "B_cubic" in p:
        way = ("B_cubic", "B_cryst", "B_spherical_cryst", "h111")[index % 4]
        if way == "h111":
            p["B_cubic"] = (p["B_cubic"][2],) * 3
        if way != "B_cubic":
            p["field_input"] = way
            tags.append(way)
    return p, tags


def draw_planar(rng: np.random.Generator, index: int) -> Draw:
    p, tags = gs.draw_planar(rng, index)
    random_unit(rng, p, tags)
    if index % 3 != 1 or index % 2:
        p["pinning_field"] = gs.coupling(rng)
        p["pinning_sublattice"] = int(rng.integers(3 if p["family"] != "shastry_sutherland_2d" else 2))
        tags.append("pinning")
    return p, tags


def draw_graph(rng: np.random.Generator, index: int) -> Draw:
    """A random graph as `custom_spin_lattice`: any 3x3 exchange per bond, any g tensor, a field on every site."""
    p, tags = gs.draw_graph(rng, index)
    random_unit(rng, p, tags)
    if index % 3 != 1:
        p.pop("g_ab", None), p.pop("g_c", None)
        p["g_tensor"] = random_g(rng)
        tags = [t for t in tags if t != "g"] + ["g_tensor"]
    axial = "xxz" in tags and "field_general" not in tags
    if index % 2:
        f = rng.uniform(-0.6, 0.6, (p["n"], 3))
        if axial:
            f[:, :2] = 0.0
        p["local_fields"] = [[float(x) for x in row] for row in f]
        tags.append("local_fields")
    if index % 3 == 0:
        p["pinning_field"], p["pinning_sublattice"] = gs.coupling(rng), 1
        p["three_color_labels"] = [int(x) for x in rng.integers(0, 2, p["n"])]
        tags.append("pinning")
    return p, tags


def draw_small(max_sites: int, pick: Sequence[str]) -> Callable[[np.random.Generator, int], Draw]:
    """
    Models of 2 to `max_sites` remaining spins for the routes whose cost grows fast. The kinds in `pick` ("chain",
    "graph", "triangular") take turns; models of another size are drawn again.
    """

    def draw(rng: np.random.Generator, index: int) -> Draw:
        kind, turn = pick[index % len(pick)], index // len(pick) + index
        while True:
            if kind == "chain":
                p, tags = draw_chain(rng, turn)
            elif kind == "graph":
                p, tags = draw_graph(rng, turn)
            else:
                p, tags = draw_planar(rng, 3 * turn)
            if 2 <= exact_cluster(p).n <= max_sites:
                return p, tags + ["chain" if kind == "chain" else "general"]
            turn += 1  # the size can depend on the turn (a vacancy in some of them)

    return draw


def draw_purification(rng: np.random.Generator, index: int) -> Draw:
    """
    Two to four spins. Three chains of four are open, so that their bonds join neighbours only (brick-wall gates). The
    first of them does not conserve S^z (`use_u1_symmetry=True` must be refused), the last one does.
    """
    p, tags = draw_small(4, ("chain", "graph", "chain", "triangular"))(rng, index)
    if index % 8 in (0, 4, 6):
        p["bc_x"] = "open"
        tags = [t for t in tags if t not in ("periodic", "xxz")]
    if index % 8 == 0:
        p["Jy"] = gs.coupling(rng)
    if index % 8 == 6:
        p.update(Jy=p["Jx"], Dm=(0.0, 0.0, p["Dm"][2]))
        if "B_cubic" in p:
            p["B_cubic"] = (0.0, 0.0, p["B_cubic"][2])
    return p, tags


def draw_in_mev(rng: np.random.Generator, index: int) -> Draw:
    """Short chains in meV: the cost of TPQ grows as 1 / coupling below about 0.5 meV (absolute spectral margin)."""
    p, tags = draw_small(3, ("chain",))(rng, index)
    p.pop("energy_unit", None)
    return p, [t for t in tags if t != "unit"]


def draw_sampled(rng: np.random.Generator, index: int) -> Draw:
    """Up to six spins; more than four not in GHz, where TPQ needs ten times as long for the same reason."""
    p, tags = draw_small(6, ("chain", "graph", "triangular"))(rng, index)
    if p.get("energy_unit") == "GHz" and exact_cluster(p).n > 4:
        p["energy_unit"] = "cm-1"
    return p, tags


def draw_hot_honeycomb(rng: np.random.Generator, index: int) -> Draw:
    """Kitaev-type lattices of 7 or 8 spins in meV (the purification needs time ~ 1 / coupling below 0.5 meV)."""
    p, tags = draw_honeycomb(rng, 3 * index + 1)
    p.pop("energy_unit", None)
    return p, [t for t in tags if t != "unit"]


def draw_only_field(rng: np.random.Generator, index: int) -> Draw:
    """In turn: an open chain in a field given in spherical coordinates; a triangle whose only field is the pinning."""
    if index % 2:
        while True:
            p, tags = draw_small(3, ("triangular",))(rng, index)
            p.pop("B_cubic", None)
            if p.get("pinning_field") and set(pinned_sites(p)) - set(p.get("vacancy_sites", ())):
                return p, [t for t in tags if not t.startswith("field")]
    p = dict(family="heisenberg_xyz_chain", n_sites=3, bc_x="open", bc_y="open", field_input="B_spherical_cryst")
    p.update({k: gs.coupling(rng) for k in ("Jx", "Jy", "Jz")}, Dm=tuple(rng.uniform(-0.3, 0.3, 3).tolist()))
    p["B_cubic"] = tuple(rng.uniform(-0.6, 0.6, 3).tolist())
    return p, ["chain", "dm", "B_spherical_cryst"]


def draw_metts(rng: np.random.Generator, index: int) -> Draw:
    """
    In turn: an open chain (gates on neighbours); an axial chain whose transverse moment has a part of the conserved
    S^z; three spins of a graph (matrix-product operators).
    """
    if index % 3 == 2:
        p, tags = draw_small(3, ("graph",))(rng, index)
        if p.pop("energy_unit", "meV") != "meV":  # the operator route has the cost problem of `draw_in_mev`, too
            p["energy_unit"] = "cm-1"
        return p, tags
    p, tags = draw_small(4, ("chain",))(rng, index)
    p["bc_x"] = "open"
    tags = [t for t in tags if t != "periodic"]
    if index % 3 == 1:
        p.update(n_sites=3, Jy=p["Jx"], Dm=(0.0, 0.0, p["Dm"][2]), g_argument=random_g(rng))
        p["g_argument"][2][:2] = [0.0, 0.0]
        p["g_argument"][0][2] = gs.coupling(rng, 0.6, 1.2)
        for name in ("B_cubic", "g_ab", "g_c", "mu_b", "vacancy_sites"):
            p.pop(name, None)
        tags = [t for t in tags if t in ("chain", "unit")] + ["g_argument", "xxz"]
    return p, tags


def draw_metts_dimer(rng: np.random.Generator, index: int) -> Draw:
    """
    Two spins in a field along no axis, for the pure-Python METTS: the small chains of `draw_metts` have no moment along
    y, and the larger ones leave no time for enough samples. No unit of GHz, for the reason given in `draw_in_mev`.
    """
    p: Dict[str, Any] = dict(family="heisenberg_xyz_chain", n_sites=2, bc_x="open", bc_y="open")
    p.update({name: gs.coupling(rng) for name in ("Jx", "Jy", "Jz")}, Dm=tuple(rng.uniform(-0.5, 0.5, 3).tolist()))
    p.update(B_cubic=tuple(gs.coupling(rng, 0.3, 0.8) for _ in range(3)))
    p.update(g_ab=float(rng.uniform(1.5, 2.5)), g_c=float(rng.uniform(1.5, 2.5)))
    tags = ["chain", "field_general", "g", "dm", "dimer"]
    if index % 3 < 2:
        p["energy_unit"] = ("K", "cm-1")[index % 3]
        tags.append("unit")
    return p, tags


def draw_object(rng: np.random.Generator, index: int) -> Draw:
    """`FrustratedSpin2DModel` objects: the lattice constructor and `from_bonds` in turn, with any g tensor."""
    if index % 2 == 0:
        p, tags = gs.draw_planar(rng, 3 * index + (index // 2) % 2)  # triangular or kagome
        if p["family"] == "triangular_2d":
            p["l1"], p["l2"], p["bc_x"], p["bc_y"] = 2, 2, "open", str(rng.choice(["open", "periodic"]))
        p["pinning_field"], p["pinning_sublattice"] = gs.coupling(rng), int(rng.integers(2))
        tags = ["constructor", "pinning"] + [t for t in tags if t != "g"]
        p.pop("vacancy_sites", None)
    else:
        n = int(rng.integers(4, 7))
        bonds = []
        for i, j in [(i, int(rng.integers(i))) for i in range(1, n)] + [(n - 1, 0)]:
            m = np.diag([gs.coupling(rng)] * 2 + [gs.coupling(rng)]) + ref.dm_matrix(rng.uniform(-0.4, 0.4, 3))
            bonds.append((i, j, m.tolist()))
        p, tags = dict(family="custom_spin_lattice", n=n, bonds=tuple(bonds)), ["from_bonds", "dm"]
    p["as_object"] = True
    p["B_cubic"] = tuple(float(x) for x in rng.uniform(-0.8, 0.8, 3))
    p.pop("g_ab", None), p.pop("g_c", None)
    if index % 4 < 2:
        p["g_ab"], p["g_c"] = float(rng.uniform(1.0, 2.5)), float(rng.uniform(1.0, 2.5))
        tags.append("g")
    else:
        p["g_tensor"] = random_g(rng)
        tags.append("g_tensor")
    n = exact_cluster(p).n
    if index % 3 == 0:
        p["local_fields"] = [[0.0, 0.0, float(x)] for x in rng.uniform(-0.6, 0.6, n)]
        tags.append("local_fields")
    gs.random_vacancy(rng, n, p, tags, index % 4 == 1)
    random_unit(rng, p, tags)
    if p.get("energy_unit") in ("K", "GHz"):  # see `draw_in_mev`
        p["energy_unit"] = "cm-1"
    p["mu_b"] = float(rng.uniform(0.5, 1.5))
    return p, tags


def draw_axial_object(rng: np.random.Generator, index: int) -> Draw:
    """Objects that conserve S^z: D and the effective field `g^T B` along z, for the U(1)-sector route."""
    p, tags = draw_object(rng, index)
    if "Dm" in p:
        p["Dm"] = (0.0, 0.0, p["Dm"][2])
    if "bonds" in p:
        keep = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        p["bonds"] = tuple((i, j, (np.asarray(m) * keep).tolist()) for i, j, m in p["bonds"])
    p["B_cubic"] = (0.0, 0.0, p["B_cubic"][2])
    if "g_tensor" in p:
        p["g_tensor"][2][0] = p["g_tensor"][2][1] = 0.0
    return p, tags


def draw_sign_free(rng: np.random.Generator, index: int) -> Draw:
    """
    Models without a sign problem: exchange with one common U(1) axis and an XY part that no loop frustrates. The field
    comes from the spec or in tesla; for isotropic exchange it may point anywhere.
    """
    kind = ("chain", "graph", "honeycomb", "ferro_xy", "su2_chain", "graph", "su2_graph")[index % 7]
    tags = [kind]
    isotropic = kind in ("su2_chain", "su2_graph", "honeycomb")
    if kind in ("chain", "su2_chain"):
        n = int(rng.integers(3, 8))
        periodic = n % 2 == 0 and rng.random() < 0.6
        p: Dict[str, Any] = dict(family="heisenberg_xyz_chain", n_sites=n, bc_x="periodic" if periodic else "open")
        jxy = gs.coupling(rng)
        p.update(bc_y="open", Dm=ZERO3, Jx=jxy, Jy=jxy, Jz=jxy if isotropic else gs.coupling(rng))
    elif kind in ("graph", "su2_graph"):
        n = int(rng.integers(4, 8))  # a random tree: no loop, so any sign of any bond is allowed
        bonds = []
        for i in range(1, n):
            jxy = gs.coupling(rng)
            j, jz = int(rng.integers(i)), jxy if isotropic else gs.coupling(rng)
            bonds.append((i, j, np.diag([jxy, jxy, jz]).tolist()))
        p = dict(family="custom_spin_lattice", n=n, bonds=tuple(bonds))
    elif kind == "honeycomb":
        n, sign = 8, float(rng.choice([-1.0, 1.0]))
        p = dict(family=("jkgamma_j3", "kitaev_heisenberg")[(index // 7) % 2], l1=2, l2=2, K=0.0)
        p.update(bc_x=str(rng.choice(["open", "periodic"])), bc_y=str(rng.choice(["open", "periodic"])))
        p["J"] = sign * float(rng.uniform(0.3, 1.5))
        if p["family"] == "jkgamma_j3":
            p["J3"] = sign * float(rng.uniform(0.2, 0.8))
    else:
        p = dict(family="triangular_2d", l1=3, l2=2, bc_x="periodic", bc_y="open", J=-float(rng.uniform(0.3, 1.5)))
        p["Jz"], n = gs.coupling(rng), 6
    random_unit(rng, p, tags)
    along = rng.normal(size=3) if isotropic else np.array([0.0, 0.0, 1.0])
    along = tuple(float(x) for x in along / np.linalg.norm(along))
    if index % 3 != 2:
        if p["family"] == "custom_spin_lattice" and isotropic:
            p["g_tensor"] = random_g(rng)
            tags.append("g_tensor")
        else:
            p["g_ab"], p["g_c"] = float(rng.uniform(0.8, 3.0)), float(rng.uniform(0.8, 3.0))
            tags.append("g")
    size = float(rng.uniform(0.3, 1.2))
    way = ("field_tesla", "B_cubic", "none", "field_direction", "field_tesla")[index % 5]
    if kind == "su2_graph":
        way = ("none", "field_direction", "B_cubic", "field_tesla")[(index // 7) % 4]
    if way == "field_tesla":  # g mu_B B of the order of the couplings
        p[way] = tuple(size * unit_of(p) / ref.MU_B_MEV_PER_T / 2.0 * x for x in along)
    elif way == "B_cubic":
        p[way] = tuple(size * x for x in along)
    elif way == "field_direction":
        v = rng.normal(size=3)
        p[way] = tuple(float(x) for x in v / np.linalg.norm(v))
    tags.append("free_axis" if way == "none" else way)
    if kind == "graph" and index % 2:
        p["local_fields"] = [[0.0, 0.0, float(x)] for x in rng.uniform(-0.6, 0.6, n)]
        tags.append("local_fields")
    if kind == "su2_graph" and way in ("none", "field_direction"):  # isotropic exchange: any common axis is allowed
        axis = rng.normal(size=3)
        p["local_fields"] = [[float(x) for x in u * axis] for u in rng.uniform(-0.6, 0.6, n)]
        tags.append("local_fields")
    if kind == "graph" and index % 4 < 2 or kind == "ferro_xy" and (index // 7) % 2 == 0:
        p["pinning_field"], p["pinning_sublattice"] = gs.coupling(rng), 0
        tags.append("pinning")
    gs.random_vacancy(rng, n, p, tags, index % 4 == 1)
    if way == "B_cubic":
        p["mu_b"] = float(rng.uniform(0.5, 1.5))
        tags.append("mu_b")
    elif "g_ab" in p and rng.random() < 0.5:  # the same tensor as an argument of the solver
        p["g_argument"] = np.diag([p["g_ab"], p.pop("g_ab"), p.pop("g_c")]).tolist()
        tags.append("g_argument")
    return p, tags


def draw_small_sign_free(rng: np.random.Generator, index: int) -> Draw:
    """
    For the pure-Python SSE: up to four spins, and no unit of GHz, where it needs 30 times as long (the shift of the
    diagonal operators is 0.01 meV at least). Every second model has no `field_direction`.
    """
    turn = index
    while True:
        p, tags = draw_sign_free(rng, turn)
        plain = index % 2 == 1 or "field_direction" not in p
        if plain and p.get("energy_unit") != "GHz" and 3 <= exact_cluster(p).n <= 4 and exact_cluster(p).bonds:
            return p, tags
        turn += 1


#: For the flux-sector Monte Carlo: T0 lies near the low-temperature peak of C.
TORUS_FRACTIONS = (0.2, 0.8, 5.0)


def draw_torus(rng: np.random.Generator, index: int) -> Draw:
    """
    The Kitaev model on the smallest torus; couplings of either sign, similar (flux gap large) or very unequal. Every
    third model has the three-spin term `kappa` as well.
    """
    p: Dict[str, Any] = dict(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", K=1.0)
    lo, hi = (0.8, 1.2) if index % 2 == 0 else (0.2, 1.5)
    p.update(Kx=gs.coupling(rng, lo, hi), Ky=gs.coupling(rng, lo, hi), Kz=gs.coupling(rng, lo, hi))
    if index % 3 == 2:
        p["kappa"] = gs.coupling(rng, 0.1, 0.3)
    return p, (["similar_k"] if index % 2 == 0 else []) + (["kappa"] if index % 3 == 2 else [])


def make_object(p: Mapping[str, Any]) -> FrustratedSpin2DModel:
    kw: Dict[str, Any] = dict(B_field=p["B_cubic"], g_tensor=moment_g(p), mu_b=p.get("mu_b", 1.0))
    kw["vacancy_sites"] = p.get("vacancy_sites", ())
    local_hz = np.array(p["local_fields"])[:, 2] if "local_fields" in p else None
    if p["family"] == "custom_spin_lattice":
        # `(u, v, Jxy, Jz, D)`; for u > v the documented orientation u -> v is that of the reference bond as well.
        bonds = []
        for i, j, m in p["bonds"]:
            a = np.asarray(m)
            bonds.append((i, j, a[0, 0], a[2, 2], (a[1, 2], a[2, 0], a[0, 1])))
        return FrustratedSpin2DModel.from_bonds(p["n"], bonds, local_hz=local_hz, **kw)
    names = ("family", "l1", "l2", "bc_x", "bc_y", "J", "Jz", "Dm", "pinning_field", "pinning_sublattice")
    model = FrustratedSpin2DModel(**{k: p[k] for k in names if k in p}, **kw)
    if local_hz is not None:
        model.local_hz = local_hz
    return model


def make_input(p: Mapping[str, Any], unit_in_spec: bool = True) -> Any:
    """The object handed to the solvers. A `SpinModelSpec` can hold the energy unit, the other inputs cannot."""
    if "as_object" in p:
        return make_object(p)
    kw = dict(p)
    unit = kw.pop("energy_unit", None)
    way = kw.pop("field_input", "B_cubic")
    for name in ("field_tesla", "field_direction", "g_argument"):  # arguments of the solver, not of the model
        kw.pop(name, None)
    if way != "B_cubic":
        b = np.array(kw.pop("B_cubic"))
        a = crystal_frame(p["family"]).T @ b
        if way == "B_cryst":
            kw[way] = tuple(float(x) for x in a)
        elif way == "B_spherical_cryst":
            size = float(np.linalg.norm(a))
            kw[way] = (size, math.degrees(math.acos(a[2] / size)), math.degrees(math.atan2(a[1], a[0])))
        elif way == "h111":
            kw[way] = float(np.sum(b) / math.sqrt(3.0))
    if p["family"] == "custom_spin_lattice" and set(OWN_KEYS) & set(kw):
        graph = CrystalSpinGraph(
            kw["n"],
            [(i, j, np.asarray(m)) for i, j, m in kw["bonds"]],
            three_color_labels=kw.get("three_color_labels"),
            B_field=kw.get("B_cubic", ZERO3),
            g_tensor=moment_g(p) if ("g_tensor" in kw or "g_ab" in kw) else None,
            mu_b=kw.get("mu_b", 1.0),
            local_fields=kw.get("local_fields"),
            vacancy_sites=kw.get("vacancy_sites", ()),
            pinning_field=kw.get("pinning_field", 0.0),
            pinning_sublattice=kw.get("pinning_sublattice", 0),
        )
        return graph
    if unit is not None and unit_in_spec:
        kw["metadata"] = {"energy_unit": unit}
    return gs.make_spec(kw)


def moment_g(p: Mapping[str, Any]) -> np.ndarray:
    """
    g tensor of the measured moment. Learned from the code (`ftlm.py`, `_resolve_spin_g_tensor`): if a model leaves
    g at its default 1, the moment and the susceptibility use g = 2.
    """
    for name in ("g_argument", "g_tensor"):
        if name in p:
            return np.asarray(p[name], dtype=float)
    if p.get("g_ab", 1.0) == 1.0 and p.get("g_c", 1.0) == 1.0:
        return 2.0 * np.eye(3)
    return gs.spin_axis_g(p)


# ----------------------------------------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Problem:
    """A random case with its exact solution."""

    case: h.Case
    model: Any  # what the solvers get
    cluster: ref.SpinCluster
    temps: np.ndarray
    exact: Exact
    width: float  # meV per site, the scale of all energies

    @property
    def order(self) -> np.ndarray:
        """The solvers get the temperatures ascending or (two models of three) in one of the two cyclic orders."""
        return np.roll(np.arange(len(self.temps)), self.case.index % 3)

    @property
    def grid(self) -> np.ndarray:
        return self.temps[self.order]

    def ascending(self, answer: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """The columns of a solver, whose rows belong to `grid`, in the order of `temps`."""
        back = np.argsort(self.order)
        return {name: value[back] for name, value in answer.items()}

    @property
    def options(self) -> Dict[str, Any]:
        """Arguments that every solver takes. The energy unit is one of them unless the model itself holds it."""
        p = self.case.params
        held = isinstance(self.model, eq.SpinModelSpec) and "energy_unit" in (self.model.metadata or {})
        kw: Dict[str, Any] = {"energy_unit": p["energy_unit"]} if "energy_unit" in p and not held else {}
        if "g_argument" in p:
            kw["g_tensor"] = np.asarray(p["g_argument"])
        return kw

    @property
    def spec(self) -> eq.SpinModelSpec:
        """For the solvers that take no graph object."""
        return self.model.to_spec() if isinstance(self.model, CrystalSpinGraph) else self.model


def solve_exactly(case: h.Case, fractions: Sequence[float] = FRACTIONS) -> Problem:
    p = case.params
    cluster, unit = exact_cluster(p), unit_of(p)
    temps = temperature_grid(cluster, unit, fractions)
    exact = exact_thermodynamics(cluster, unit, moment_g(p), temps)
    # The unit comes from the model and from the argument in turn (0, 1, 1, 0, 0, ...: not in step with other choices).
    model = make_input(p, unit_in_spec=(case.index + case.index // 2) % 2 == 0)
    return Problem(case, model, cluster, temps, exact, unit * width_per_site(cluster))


run = h.Ledger.run


def scales(problem: Problem) -> Dict[str, np.ndarray]:
    """Size of a physical signal per quantity: bandwidth, gas constant, saturation moment, largest chi element."""
    x, g = problem.exact, moment_g(problem.case.params)
    chi = np.abs(x.chi).max(axis=(1, 2))
    return dict(
        U=np.full(len(x.u), problem.width),
        F=np.full(len(x.u), problem.width),
        S=np.full(len(x.u), ref.R_GAS),
        C=np.full(len(x.u), ref.R_GAS),
        M=np.full(len(x.u), 0.5 * np.abs(g).max()),
        chi_aa=chi,
        chi_ab=chi,
    )


def columns(u: Any, f: Any, s: Any, c: Any, m: Any, chi: Any) -> Dict[str, np.ndarray]:
    """Quantities as `(T, components)` arrays; `None` marks what a route does not give. chi must be symmetric."""
    out = {}
    for name, value in (("U", u), ("F", f), ("S", s), ("C", c), ("M", m)):
        if value is not None:
            a = np.asarray(value, dtype=float)
            out[name] = a.reshape(len(a), -1)
    if chi is not None:
        a = np.asarray(chi, dtype=float)
        out["chi_aa"] = np.stack([a[:, k, k] for k in range(3)], axis=1)
        out["chi_ab"] = np.stack([a[:, i, j] for i, j in UPPER], axis=1)
    return out


def exact_columns(x: Exact) -> Dict[str, np.ndarray]:
    return columns(x.u, x.f, x.s, x.c, x.m, x.chi)


def result_columns(q: Problem, r: Any, errors: bool = False) -> Dict[str, np.ndarray]:
    """The common fields of the FTLM, TPQ, purification and METTS results, or their error bars, by temperature."""
    if errors:
        out = columns(
            r.internal_energy_err_meV, None, r.entropy_err_J_per_mol_K, r.specific_heat_err_J_per_mol_K,
            r.magnetization_err_muB, r.chi_kubo_tensor_err_emu_per_mol,
        )  # fmt: skip
    else:
        out = columns(
            r.internal_energy_per_site_meV, getattr(r, "free_energy_per_site_meV", None), r.entropy_J_per_mol_K,
            r.specific_heat_J_per_mol_K, r.magnetization_per_site_muB, r.chi_kubo_tensor_emu_per_mol,
        )  # fmt: skip
    return q.ascending(out)


#: Name of a declared defect -> the values that it gives instead of the exact ones, for the quantities that it affects.
KnownValues = Mapping[str, Mapping[str, np.ndarray]]


def judge(
    led: h.Ledger, case: h.Case, route: str, name: str, got: np.ndarray, want: np.ndarray, tol: float,
    known: Mapping[str, np.ndarray],
) -> None:  # fmt: skip
    """
    Enters `got`. If it is wrong but equal to the value of a declared defect, it is entered as `name as <defect>`, and
    the `KnownDefect` entries cover only such names. Any other wrong value stays a failure.
    """
    if not np.max(np.abs(got - want)) <= tol:
        name += next((f" as {k}" for k, value in known.items() if np.max(np.abs(got - value)) <= tol), "")
    led.compare(case, route, name, got, want, tol)


def compare_values(
    led: h.Ledger,
    problem: Problem,
    route: str,
    got: Mapping[str, np.ndarray],
    tol: Mapping[str, Any],
    known: KnownValues | None = None,
) -> None:
    """Deterministic route: `|got - exact| <= tol[name][T]` times the scale of the quantity."""
    want, scale = exact_columns(problem.exact), scales(problem)
    for name, value in got.items():
        for t in range(len(problem.temps)):
            limit = float(np.broadcast_to(tol[name], len(problem.temps))[t] * scale[name][t])
            wrong = {k: v[name][t] for k, v in (known or {}).items() if name in v}
            judge(led, problem.case, route, f"{name} (T{t})", value[t], want[name][t], limit, wrong)


class CommonError:
    """
    The relative error `a` that all results of a route have in common: `got = (1 + a) exact`, fitted over all models
    with the weights `1 / sigma^2`.

    A single comparison allows for 5 to 7 error bars, because there are thousands of them; for C and chi that is often
    more than the 10 % that a wrong factor would make. The fit averages the noise and sees it. The results for one model
    share their random numbers. Their errors are therefore added as if they were fully correlated, which is the largest
    value that the variance of the sum can have; different models are independent.
    """

    def __init__(self) -> None:
        self.sums: Dict[Tuple[str, str], Dict[str, np.ndarray]] = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
        self.limit: Dict[str, float] = {}

    def add(self, route: str, name: str, model: str, got: np.ndarray, want: np.ndarray, sigma: np.ndarray) -> None:
        x = want / sigma
        if np.max(np.abs(x)) > 1e-3:  # not a component that is zero by symmetry
            self.sums[route, name][model] += [x @ ((got - want) / sigma), np.abs(x).sum(), x @ x]

    def fit(self, key: Tuple[str, str]) -> Tuple[float, float]:
        """`a` and its error bar."""
        x, s, w = np.array(list(self.sums[key].values())).T
        return float(x.sum() / w.sum()), float(np.linalg.norm(s) / w.sum())


def compare_in_errors(
    led: h.Ledger,
    problem: Problem,
    route: str,
    got: Mapping[str, np.ndarray],
    err: Mapping[str, np.ndarray],
    *,
    samples: int,
    floor: float,
    want: Mapping[str, np.ndarray] | None = None,
    known: KnownValues | None = None,
    common: CommonError | None = None,
) -> None:
    """
    Sampling route: the ledger holds `(value - exact) / error bar` against 0, the limit is in error bars, which come
    from `samples` independent values. `floor` (relative to the scale of the quantity) is the deterministic error, which
    the error bar does not contain.
    """
    limit = student_limit(samples)
    want, scale = want or exact_columns(problem.exact), scales(problem)
    for name, value in got.items():
        for t in range(len(problem.temps)):
            sigma = np.hypot(err[name][t], floor * scale.get(name, scale["chi_aa"])[t])
            wrong = {k: (v[name][t] - want[name][t]) / sigma for k, v in (known or {}).items() if name in v}
            z = (value[t] - want[name][t]) / sigma
            judge(led, problem.case, route, f"{name} (T{t}) in error bars", z, np.zeros_like(z), limit, wrong)
            if common is not None and all(np.max(np.abs(w)) < 0.1 for w in wrong.values()):  # not a declared defect
                common.limit[route] = student_limit(samples, tests=100)  # 14 routes with 2 to 6 quantities
                model = f"{problem.case.generator}:{problem.case.index}"
                common.add(route, name, model, value[t], want[name][t], sigma)


@functools.lru_cache(maxsize=None)
def student_limit(samples: int, tests: int = 3000, false_alarm: float = 1e-4) -> float:
    """
    Two-sided limit of Student's t with `samples - 1` degrees of freedom such that `tests` independent comparisons
    raise a false alarm with probability `false_alarm` in total. `t = sqrt(nu) tan(theta)` makes the tail
    `integral cos^(nu - 1)`, and `tests` is an upper bound of the comparisons of this file per run.
    """
    nu, p = samples - 1, false_alarm / (tests * h.CASE_FACTOR)

    def cos_integral(lo: float) -> float:
        theta = np.linspace(lo, 0.5 * math.pi, 20001)
        y = np.cos(theta) ** (nu - 1)
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(theta)))

    norm, lo, hi = 2.0 * cos_integral(0.0), 1.0, 1e5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 2.0 * cos_integral(math.atan(mid / math.sqrt(nu))) / norm > p else (lo, mid)
    return hi


# ----------------------------------------------------------------------------------------------------------
# Suite 1: routes that use the whole spectrum
# ----------------------------------------------------------------------------------------------------------
#: Rounding only. `C` and chi are differences of large numbers, hence not 1e-12.
EXACT_TOL = dict(U=1e-9, F=1e-9, S=1e-8, C=1e-8, M=1e-9, chi_aa=1e-8, chi_ab=1e-8)


def conserves_sz(cluster: ref.SpinCluster) -> bool:
    try:
        cluster.sz_sector_energies()
    except ValueError:
        return False
    return True


def has(*tags: str) -> Callable[[h.Case], bool]:
    return lambda case: set(tags) <= case.features


def by_value(case: h.Case) -> bool:
    """For entries whose quantity ends in `as <defect>`: `judge` has compared the wrong value with the expected one."""
    return True


class TestExactThermodynamics(h.Suite):
    minimum: Mapping[str, int] = {
        **({"ftlm exact_full/cpp": 500, "symmetry/cpp": 480, "tpq u1_sectors/cpp": 180} if h.HAS_CPP else {}),
        "ftlm exact_full/py": 230 if h.HAS_CPP else 500,
        "symmetry/py": 230 if h.HAS_CPP else 480,
    }
    KNOWN: Sequence[h.KnownDefect] = (
        h.KnownDefect(
            "RE-36",
            "tpq u1_sectors/cpp",
            "M (T?) as RE-36",
            by_value,
            "the U(1)-sector route returns M_x = M_y = 0 although g_xz or g_yz turns <S^z> into a transverse moment",
        ),
        h.KnownDefect(
            "RE-37",
            "tpq u1_sectors/cpp",
            "chi_22 (T?) as RE-37",
            by_value,
            "the U(1)-sector route returns chi_zz from g_zz alone: the parts of g_zx and g_zy are missing",
        ),
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_spin_thermal", cls.KNOWN)
        generators = (("chain", draw_chain, 8), ("honeycomb", draw_honeycomb, 5), ("planar", draw_planar, 6))
        generators += (("graph", draw_graph, 6), ("axial_object", draw_axial_object, 4))
        generators += (("symmetric", draw_symmetric, 8),)
        for name, draw, count in generators:
            for case in h.draw_cases(name, count, draw):
                cls.check(led, solve_exactly(case))

    @staticmethod
    def check(led: h.Ledger, q: Problem) -> None:
        for use_cpp in backends(q.case.index):
            if isinstance(q.model, FrustratedSpin2DModel):  # accepted by TPQ only
                continue
            back = h.backend_name(use_cpp)
            route = f"ftlm exact_full/{back}"
            r = run(
                led,
                q.case,
                route,
                lambda: run_ftlm_thermodynamics(q.model, q.grid, method="exact_full", use_cpp=use_cpp, **q.options),
            )
            if r is not None:
                compare_values(led, q, route, result_columns(q, r), EXACT_TOL)
            route = f"symmetry/{back}"
            d = run(
                led,
                q.case,
                route,
                lambda: SymmetryReducedSolver(q.model, use_cpp=use_cpp, **q.options).solve_thermodynamics(q.grid),
            )
            if d is not None:
                u, f = d["internal_energy_per_site_meV"], d["free_energy_per_site_meV"]
                s, c = d["entropy_J_per_mol_K"], d["specific_heat_J_per_mol_K"]
                got = q.ascending(columns(u, f, s, c, None, d["chi_spin_emu_per_mol"]))
                compare_values(led, q, route, got, EXACT_TOL)
        if h.HAS_CPP and conserves_sz(q.cluster):
            # The sectors are diagonalized fully below `exact_sector_cutoff` states. Without the extension, and for
            # graphs and Kitaev-type lattices, the option is ignored (FQ-12) and the result is a full-space sample.
            route = "tpq u1_sectors/cpp"
            r = run(
                led,
                q.case,
                route,
                lambda: run_tpq_thermodynamics(q.model, q.grid, use_u1_sectors=True, n_samples=2, **q.options),
            )
            if r is not None and r.method_used == "u1_sector_exact":
                got = result_columns(q, r)
                chi = dict(zip(((0, 0), (1, 1), (2, 2)) + UPPER, (*got.pop("chi_aa").T, *got.pop("chi_ab").T)))
                # What the route gives if only g_zz of the tensor reaches it.
                axial = np.diag([0.0, 0.0, moment_g(q.case.params)[2, 2]])
                only_zz = exact_thermodynamics(q.cluster, unit_of(q.case.params), axial, q.temps)
                compare_values(led, q, route, got, EXACT_TOL, {"RE-36": {"M": q.exact.m * [0.0, 0.0, 1.0]}})
                # Only chi_zz is computed; the other elements must say so (NaN) or be right.
                for (a, b), value in chi.items():
                    for t in range(len(q.temps)):
                        if (a, b) == (2, 2) or not np.isnan(value[t]):
                            tol = EXACT_TOL["chi_aa"] * float(np.abs(q.exact.chi[t]).max())
                            known = {"RE-37": only_zz.chi[t, 2, 2]} if (a, b) == (2, 2) else {}
                            name = f"chi_{a}{b} (T{t})"
                            judge(led, q.case, route, name, value[t], q.exact.chi[t, a, b], tol, known)


# ----------------------------------------------------------------------------------------------------------
# Suite 2: matrix-product purification
# ----------------------------------------------------------------------------------------------------------
#: Imaginary-time step in units of the inverse bandwidth per site.
STEP = 0.1
#: A second-order splitting solves a Hamiltonian that is wrong by about `(step * W)^2 / 12` in units of `W`.
STEP_ERROR = STEP**2 / 12.0
#: Options for models whose bonds join neighbours only: brick-wall gates (TEBD) apply.
NEIGHBOUR_VARIANTS: Sequence[Dict[str, Any]] = (
    dict(ancilla_gauge="hauschild_u1", use_u1_symmetry=True),
    dict(ancilla_gauge="ancilla_clifford"),
    dict(evolver="tebd4", ancilla_gauge="none"),
    dict(evolver="tdvp2"),
    dict(ancilla_gauge="ancilla_u1_clifford"),
    dict(kubo_mode="finite_field", use_u1_symmetry=False, ancilla_gauge="none"),
)
#: Options for the others.
GENERAL_VARIANTS: Sequence[Dict[str, Any]] = (
    dict(evolver="tdvp1"),
    dict(kubo_mode="finite_field"),
    dict(ancilla_gauge="hauschild_u1"),
    dict(evolver="hybrid_w1_tdvp2_tdvp1", ancilla_gauge="none"),
)


#: Eight spins would need the bond dimension 256. At this temperature (in units of the bandwidth per site) 16 states
#: suffice: they hold the identity and the operators of first order in `beta` that cross a cut.
HOT, HOT_RANK = 8.0, 16


def with_fields(cluster: ref.SpinCluster, extra: np.ndarray) -> ref.SpinCluster:
    """The same exchange with `extra` added to every site field."""
    return ref.SpinCluster(cluster.n, cluster.bonds, cluster.fields + extra, products=cluster_products(cluster))


def cluster_products(cluster: ref.SpinCluster) -> List[Tuple[float, List[Tuple[int, int]]]]:
    return [(c, list(ops)) for c, ops in cluster.products]


def difference_chi(q: Problem, step_tesla: np.ndarray, signs: Tuple[float, float] = (1.0, -1.0)) -> np.ndarray:
    """
    `(T, a, b)`: chi_ab from the difference of `M_a` in the fields `signs[0] * step_tesla[b]` and
    `signs[1] * step_tesla[b]` along b, on top of the field of the model (exact, no solver involved).
    """
    unit, g, chi = unit_of(q.case.params), moment_g(q.case.params), np.zeros((len(q.temps), 3, 3))
    ops, betas = [q.cluster.moment(a, g) for a in range(3)], unit / (ref.KB_MEV_PER_K * q.temps)
    for b in range(3):
        m = []
        for sign in signs:
            eig = with_fields(q.cluster, sign * g[b] * ref.MU_B_MEV_PER_T * step_tesla[b] / unit).eigh()
            m.append(np.array([[ref.thermal_average(eig, op, beta) / q.cluster.n for op in ops] for beta in betas]))
        chi[:, :, b] = ref.CHI_EMU * (m[0] - m[1]) / ((signs[0] - signs[1]) * ref.MU_B_MEV_PER_T * step_tesla[b])
    return chi


def conserved_moments(q: Problem) -> np.ndarray:
    """Which of `M_x, M_y, M_z` commute with the Hamiltonian: for these the solvers need no field difference."""
    ham, g = q.cluster.hamiltonian(), moment_g(q.case.params)
    ops = [q.cluster.moment(a, g) for a in range(3)]
    return np.array([bool(np.abs(ham @ m - m @ ham).max() < 1e-10) for m in ops])


def symmetrized(chi: np.ndarray) -> Dict[str, np.ndarray]:
    return columns(None, None, None, None, None, 0.5 * (chi + chi.transpose(0, 2, 1)))


#: The variants that the default run reaches, named by the values of their options.
VARIANT_NAMES = (
    "hauschild_u1 u1=True", "ancilla_u1_clifford", "tebd4 none", "tdvp2", "tdvp1", "finite_field u1=False none",
    "hauschild_u1", "hybrid_w1_tdvp2_tdvp1 none",
)  # fmt: skip


class TestPurification(h.Suite):
    minimum: Mapping[str, int] = {
        **({"purification default/cpp": 200, "purification */cpp": 400} if h.HAS_CPP else {}),
        **({} if h.HAS_CPP else {"purification default/py": 140, "purification */py": 280}),
        # The rest depends on the seed: the size of the odd models and which variant meets them. (21: one model.)
        **({"purification default/py": 21} if h.HAS_CPP and DEFAULT_RUN else {}),
        **({f"purification {name}/{h.backend_name(h.HAS_CPP)}": 21 for name in VARIANT_NAMES} if DEFAULT_RUN else {}),
    }
    KNOWN: Sequence[h.KnownDefect] = (
        h.KnownDefect(
            "PU-6",
            "purification*",
            "chi_?? (T?) as PU-6",
            by_value,
            "one-sided field difference: pinning_field and B_spherical_cryst are not seen as breaking time reversal",
        ),
        # The middle bond of four spins needs 16 states. The first step makes 7 to 16, depending on the couplings that
        # cross the middle. Fewer spins need 4 states at most, which the first step makes. The size of the error does
        # not follow from the model alone, so that this entry covers all quantities of a run whose bond is too small.
        h.KnownDefect(
            "RE-38",
            "purification tdvp1/*",
            "*",
            has("bond_too_small"),
            "evolver='tdvp1' never uses chi_max: the bond dimension of the first step stays, without a warning",
            always=h.HAS_CPP,
        ),
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_spin_thermal", cls.KNOWN)
        for case in h.draw_cases("purification", 8, draw_purification):
            cls.check_case(led, solve_exactly(case))
        for case in h.draw_cases("only_field", 3, draw_only_field):
            cls.check(led, solve_exactly(case), {}, h.HAS_CPP)
        for case in h.draw_cases("hot", 2 if h.HAS_CPP else 1, draw_hot_honeycomb):
            cls.check(led, solve_exactly(case, (HOT,)), {}, h.HAS_CPP)

    @classmethod
    def check_case(cls, led: h.Ledger, q: Problem) -> None:
        k = q.case.index
        variants: List[Dict[str, Any]] = [{}] + [GENERAL_VARIANTS[(k // 2 + s) % len(GENERAL_VARIANTS)] for s in (0, 1)]
        if all(abs(i - j) == 1 for i, j, _ in q.cluster.bonds):
            more = range(k, k + (2 if h.HAS_CPP else 3))  # pure Python runs fewer models (below)
            variants = [{}] + [NEIGHBOUR_VARIANTS[i % len(NEIGHBOUR_VARIANTS)] for i in more]
        for use_cpp in backends(k):
            if use_cpp or q.cluster.n <= 3:  # pure Python needs several seconds for four sites
                for variant in variants if use_cpp or not h.HAS_CPP else variants[:1]:
                    cls.check(led, q, variant, use_cpp)

    @staticmethod
    def one_sided_chi(q: Problem, variant: Mapping[str, Any]) -> KnownValues:
        """PU-6: if the only field is one that the package does not see, it takes chi from `M(step) - M(0)`."""
        p = q.case.params
        uniform = any(p.get("B_cubic", ZERO3)) and p.get("field_input") != "B_spherical_cryst"
        hidden = p.get("pinning_field", 0.0) != 0.0 or p.get("field_input") == "B_spherical_cryst"
        if uniform or not hidden or "local_fields" in p:
            return {}
        chi = difference_chi(q, purification_field_step(q), (1.0, 0.0))
        if variant.get("kubo_mode") != "finite_field":
            chi = np.where(conserved_moments(q), q.exact.chi, chi)  # by the axis b of the field
        return {"PU-6": symmetrized(chi)}

    @staticmethod
    def check(led: h.Ledger, q: Problem, variant: Mapping[str, Any], use_cpp: bool) -> None:
        name = " ".join(str(v) if not isinstance(v, bool) else f"u1={v}" for v in variant.values()) or "default"
        route = f"purification {name}/{h.backend_name(use_cpp)}"
        hot = q.case.generator == "hot"
        # Twice the exact rank: the states between the sweeps of one step are larger, and they are cut at a multiple of
        # `chi_max`. (At the exact rank itself the package reports a discarded weight of 1e-5.)
        rank = 2 * 4 ** (q.cluster.n // 2)
        options = dict(chi_max=HOT_RANK if hot else rank, dbeta_max=STEP / q.width, verify_kubo_linearity=False)
        options["use_cpp"] = use_cpp
        options.update(variant)
        r = run(led, q.case, route, lambda: run_purification_thermodynamics(q.spec, q.grid, **options, **q.options))
        if r is None:
            return
        known = TestPurification.one_sided_chi(q, variant)
        if int(np.max(r.max_bond_dims_used)) < 4 ** (q.cluster.n // 2):
            q = dataclasses.replace(q, case=q.case.tagged("bond_too_small"))
        tol = hot_tolerance(q) if hot else purification_tolerance(q)
        compare_values(led, q, route, result_columns(q, r), tol, known)


def purification_field_step(q: Problem) -> np.ndarray:
    """
    Field step in tesla per axis, learned from the code: moment of a site times field = 0.04 k_B T of the lowest
    temperature, 0.055 T at most.
    """
    moment = 0.5 * np.linalg.norm(moment_g(q.case.params), axis=1)
    return np.minimum(0.055, 0.04 * ref.KB_MEV_PER_K * q.temps.min() / (moment * ref.MU_B_MEV_PER_T))


def purification_tolerance(q: Problem) -> Dict[str, np.ndarray]:
    """
    Relative tolerances per temperature. A Hamiltonian wrong by `STEP_ERROR * W` changes the free energy by as much and
    the Boltzmann weights, hence all other quantities, by `STEP_ERROR * W / k_B T`.

    chi has the second-order bias of its finite field difference in addition.
    """
    weights = STEP_ERROR * np.maximum(1.0, q.width / (ref.KB_MEV_PER_K * q.temps))
    bias = np.abs(difference_chi(q, purification_field_step(q)) - q.exact.chi).max(axis=(1, 2))
    chi = weights + bias / scales(q)["chi_aa"]
    return dict(U=weights, F=np.full(len(q.temps), STEP_ERROR), S=weights, C=weights, M=weights, chi_aa=chi, chi_ab=chi)


def hot_tolerance(q: Problem) -> Dict[str, np.ndarray]:
    """
    Truncated states are of second order, `(W / k_B T)^2 / 2` = 0.8 %, of which U and F keep the part that crosses the
    cut; one tenth of it is allowed relative to `W` and `R`, and one half relative to chi, whose signal is of order one.
    """
    second = 0.5 / HOT**2 * np.ones(len(q.temps))
    return dict(U=0.1 * second, F=0.1 * second, S=0.1 * second, C=0.1 * second, M=0.1 * second,
                chi_aa=0.5 * second, chi_ab=0.5 * second)  # fmt: skip


# ----------------------------------------------------------------------------------------------------------
# Suite 3: sampling routes, in units of the reported error bar
# ----------------------------------------------------------------------------------------------------------
#: Rounding, Krylov and Chebyshev truncation: for components that symmetry fixes, whose error bar is zero.
SERIES_FLOOR = 1e-6
#: `k_B T` in units of the bandwidth per site for SSE.
SSE_FRACTIONS = (0.25, 0.8, 5.0)
#: Routes whose few samples say little about the off-diagonal elements of chi.
COARSE_CHI_AB = ("metts/cpp", "metts/py", "ftlm sampled/py", "tpq/py")
#: METTS uses the same splitting as the purification with this step.
METTS_STEP = 0.2


def metts_scatter(q: Problem) -> Dict[str, np.ndarray]:
    """
    Exact standard deviation of a single METTS sample, for product states of spins along x, y or z drawn with
    `p = <i|rho|i>`. At low temperature few samples carry the excited states. A run without them reports a much too
    small error bar, so that this value is used if it is larger. (Correlated samples are not contained here.)
    ref: Stoudenmire and White, New J. Phys. 12, 055026 (2010).
    """
    unit, g, n = unit_of(q.case.params), moment_g(q.case.params), q.cluster.n
    ham, moments = unit * q.cluster.hamiltonian(), [q.cluster.moment(a, g) for a in range(3)]
    spin = ref.spin_matrices()
    single = np.concatenate([np.linalg.eigh(spin[a])[1] for a in range(3)], axis=1)
    states = single
    for _ in range(n - 1):
        states = np.kron(states, single)
    ground, one = float(np.linalg.eigvalsh(ham)[0]), np.eye(len(ham))
    out: Dict[str, List[np.ndarray]] = {name: [] for name in ("U", "C", "M", "chi_aa", "chi_ab")}
    for kt in ref.KB_MEV_PER_K * q.temps:

        def cooled(h: np.ndarray, op: np.ndarray) -> np.ndarray:
            """`exp(-H / 2 k_B T) op exp(-H / 2 k_B T)`."""
            e, v = np.linalg.eigh(h)
            half = (v * np.exp(-0.5 * (e - ground) / kt)) @ v.conj().T
            return half @ op @ half

        rho = cooled(ham, one)

        def mean(op: np.ndarray, weight: np.ndarray = rho) -> float:
            return float((np.trace(weight @ op) / np.trace(weight)).real)

        p = np.einsum("ai,ab,bi->i", states.conj(), rho, states).real

        def scatter(op: np.ndarray) -> float:
            x = np.einsum("ai,ab,bi->i", states.conj(), op, states).real / p  # deviation of sample i from the mean
            return math.sqrt(float(p @ (x - p @ x / p.sum()) ** 2) / p.sum())

        d = ham - mean(ham) * one
        out["U"].append(np.array([scatter(cooled(ham, d)) / n]))
        out["C"].append(np.array([scatter(cooled(ham, d @ d)) * ref.R_GAS / kt**2 / n]))
        out["M"].append(np.array([scatter(cooled(ham, m - mean(m) * one)) / n for m in moments]))
        step = 1e-3 * kt  # of a field that couples to M_b
        slope = np.zeros((3, 3) + rho.shape, dtype=complex)
        for b in range(3):
            for sign in (1.0, -1.0):
                h = ham - sign * step * moments[b]
                weight = cooled(h, one)
                for a in range(3):
                    slope[a, b] += sign * cooled(h, moments[a] - mean(moments[a], weight) * one) / (2.0 * step)
        chi = np.array([[scatter(0.5 * (slope[a, b] + slope[b, a])) for b in range(3)] for a in range(3)])
        out["chi_aa"].append(ref.CHI_EMU / n * np.diag(chi))
        out["chi_ab"].append(ref.CHI_EMU / n * np.array([chi[i, j] for i, j in UPPER]))
    return {name: np.array(rows) for name, rows in out.items()}


def metts_known(q: Problem) -> KnownValues:
    """
    RE-34: the column b of chi with a conserved `M_b` holds only the rows of the other conserved moments, and the
    symmetrization halves the rest. RE-35: the field step of the other columns is at least 0.015 T. (Learned from
    the code: 0.035 k_B T / (2 mu_B) between 0.015 T and 0.04 T; without the floor its error is below the step error.)
    """
    fixed, exact, kt = conserved_moments(q), q.exact.chi, ref.KB_MEV_PER_K * q.temps
    coarse = np.where(fixed, exact, difference_chi(q, np.full(3, 0.015)))
    coarse[0.035 * kt / (2.0 * ref.MU_B_MEV_PER_T) >= 0.015] = exact[0.035 * kt / (2.0 * ref.MU_B_MEV_PER_T) >= 0.015]
    lost = fixed[None, :] & ~fixed[:, None]
    known = {"RE-34": np.where(lost, 0.0, exact), "RE-35": coarse}
    known["RE-34 and RE-35"] = np.where(lost, 0.0, coarse)
    return {name: symmetrized(chi) for name, chi in known.items()}


def free_majorana_sums(q: Problem) -> Dict[str, np.ndarray]:
    """
    U and C of a Kitaev model by the sum over all signs `u = +-1` of the bonds, with every occupation of the Majorana
    modes allowed (RE-39). The physical states are the half of them with the right fermion parity; the two sums
    agree at high temperature.
    """
    levels, n = majorana_modes(q.cluster) * unit_of(q.case.params), q.cluster.n
    u, c = [], []
    for kt in ref.KB_MEV_PER_K * q.temps:
        x = 0.5 * levels / kt  # the energy of a configuration is `sum_m level_m (n_m - 1/2)`
        log_z = np.logaddexp(x, -x).sum(axis=1)
        p = np.exp(log_z - log_z.max())
        p /= p.sum()
        e, own = -(x * np.tanh(x)).sum(axis=1), (x**2 / np.cosh(np.minimum(x, 300.0)) ** 2).sum(axis=1)
        u.append(kt * (p @ e) / n)
        c.append(ref.R_GAS * (p @ (own + e**2) - (p @ e) ** 2) / n)
    return columns(u, None, None, c, None, None)


def majorana_modes(cluster: ref.SpinCluster) -> np.ndarray:
    """
    `(sign configurations, modes)`: the positive eigenvalues of `i A` in `H = (i/4) sum A_jk c_j c_k`.
    A bond gives `K S_j^a S_k^a = (K/4) sigma sigma = -i (K/4) u_jk c_j c_k` with `u_jk = -u_kj`. For the three-spin
    term on a path i -a- k -b- j, `sigma_k^c = -i eps_abc sigma_k^a sigma_k^b` leaves two bonds, and thus
    `sigma_i^a sigma_k^c sigma_j^b = i eps_abc u_ik u_kj c_i c_j`.
    ref: Kitaev, Ann. Phys. 321, 2 (2006), secs. 3, 4 and 8.
    """
    count = len(cluster.bonds)
    signs = 1.0 - 2.0 * ((np.arange(2**count)[:, None] >> np.arange(count)) & 1)
    a = np.zeros((len(signs), cluster.n, cluster.n))
    link: Dict[Tuple[int, int], Tuple[int, np.ndarray]] = {}
    for u, (i, j, k) in zip(signs.T, cluster.bonds):
        axis = int(np.argmax(np.abs(np.diag(k))))
        link[i, j], link[j, i] = (axis, u), (axis, -u)
        a[:, i, j] -= 0.5 * k[axis, axis] * u
        a[:, j, i] += 0.5 * k[axis, axis] * u
    for c, ops in cluster.products:
        ((k, axis),) = [op for op in ops if all((op[0], other) in link for other, _ in ops if other != op[0])]
        (i, along_i), (j, along_j) = [op for op in ops if op[0] != k]
        assert (link[i, k][0], link[k, j][0]) == (along_i, along_j)
        eps = ref.dm_matrix(np.eye(3)[along_i])[along_j, axis]  # the Levi-Civita symbol
        term = 2.0 * c / 8.0 * eps * link[i, k][1] * link[k, j][1]
        a[:, i, j] += term
        a[:, j, i] -= term
    return np.linalg.eigvalsh(1j * a)[:, cluster.n // 2 :]


def field_axis(q: Problem, r: Any) -> np.ndarray:
    """
    Direction along which SSE reports M and chi: the field, else the requested direction, else (documented) the returned
    `quantization_axis`.
    """
    p = q.case.params
    for name in ("field_tesla", "B_cubic", "field_direction"):
        if np.any(p.get(name, ZERO3)):
            return np.asarray(p[name]) / np.linalg.norm(p[name])
    return np.asarray(r.quantization_axis)


class TestSamplingRoutes(h.Suite):
    common: CommonError
    minimum: Mapping[str, int] = {
        **(
            {
                "ftlm sampled/cpp": 120, "tpq/cpp": 160, "tpq microcanonical/cpp": 80, "metts/cpp": 75, "sse/cpp": 140,
                "majorana_qmc/cpp": 10, "ftlm sampled/py": 15, "tpq/py": 15, "tpq microcanonical/py": 8,
            }
            if h.HAS_CPP
            else {"ftlm sampled/py": 30, "tpq/py": 45, "tpq microcanonical/py": 22}
        ),
        "symmetry irrep_ftlm": 25,
        "metts/py": 25 if h.HAS_CPP else 80,
        "majorana_qmc/py": 5,
        "run_experiment temperatures/*": 8,
        **({"sse/py": 12 if h.HAS_CPP else 90} if DEFAULT_RUN else {}),  # needs small models without a sign problem
    }  # fmt: skip
    # `always=h.HAS_CPP`: the few pure-Python cases need not contain the condition.
    KNOWN: Sequence[h.KnownDefect] = (
        h.KnownDefect(
            "RE-32",
            "sse/*",
            "M * as RE-32",
            by_value,
            "SSE reports M with the wrong sign if the strongest site field points against the measuring direction",
            always=h.HAS_CPP,
        ),
        h.KnownDefect(
            "RE-33",
            "sse/*",
            "* as RE-33",
            by_value,
            "without a direction SSE reports |g n| <S_n> and |g n|^2, not the components along the quantization axis n",
            always=False,  # it needs a graph without field and direction, whose g is not symmetric
        ),
        h.KnownDefect(
            "RE-34",
            "metts/*",
            "chi_ab * as RE-34*",
            by_value,
            "METTS halves chi_ab if M_b commutes with H but M_a does not (PU-4 was repaired in the purification only)",
        ),
        h.KnownDefect(
            "RE-35",
            "metts/*",
            "chi_?? * as *RE-35",
            by_value,
            "METTS field step has a floor of 0.015 T, far above k_B T / mu_B for couplings of a few GHz",
            always=h.HAS_CPP,
        ),
        h.KnownDefect(
            "RE-39",
            "majorana_qmc/*",
            "* as RE-39",
            by_value,
            "Majorana QMC sums over unphysical states too: no fermion-parity projection, visible at low temperature",
        ),
        h.KnownDefect(
            "RE-40",
            "run_experiment temperatures/*",
            "grid from 0",
            lambda c: True,
            "run_experiment looks at temperatures[0] only: a grid that starts at 0 gives the ground state only",
        ),
        h.KnownDefect(
            "RE-41",
            "run_experiment temperatures/majorana_qmc",
            "one value",
            lambda c: True,
            "run_experiment(solver='majorana_qmc') replaces a single temperature by a grid that does not contain it",
        ),
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = led = h.Ledger("test_random_ed_spin_thermal", cls.KNOWN)
        cls.common, cpp = CommonError(), h.HAS_CPP
        if cpp:
            for case in h.draw_cases("sampled", 8, draw_sampled):
                cls.check_ftlm_tpq(led, solve_exactly(case), 200, True)
        few = 1 if cpp else 2  # the pure-Python versions are slow; without the extension they get more cases
        for case in h.draw_cases("sampled_py", few, draw_in_mev):
            cls.check_ftlm_tpq(led, solve_exactly(case), 40, False, ftlm_samples=100 if cpp else 200)
        for case in h.draw_cases("object", 5 if cpp else 2, draw_object):
            cls.check_ftlm_tpq(led, solve_exactly(case), 200 if cpp else 24, cpp)
        for case in h.draw_cases("irrep", 5, draw_small(7, ("chain", "graph"))):
            cls.check_irrep(led, solve_exactly(case, (0.8, 2.0, 5.0)))
        for case in h.draw_cases("metts", 6, draw_metts):
            q = solve_exactly(case, (0.4, 1.0, 5.0))  # below, single rare samples dominate C and chi
            cls.check_metts(led, q, True) if cpp else None
            cls.check_metts(led, q, False) if q.cluster.n <= 3 and "chain" in q.case.features else None
        for case in () if cpp else h.draw_cases("metts_dimer", 3, draw_metts_dimer):
            cls.check_metts(led, solve_exactly(case, (0.4, 1.0, 5.0)), False)
        for case in h.draw_cases("sse_py", 1 if cpp else 8, draw_small_sign_free):
            cls.check_sse(led, solve_exactly(case, SSE_FRACTIONS), False)
        for case in h.draw_cases("sse", 14, draw_sign_free) if cpp else ():
            q = solve_exactly(case, SSE_FRACTIONS)
            cls.check_sse(led, q, True)
        for case in h.draw_cases("torus", 3, draw_torus):
            q, kappa = solve_exactly(case, TORUS_FRACTIONS), "kappa" in case.features
            if cpp and not kappa:
                cls.check_majorana(led, q, True)
            if kappa or not cpp and case.index % 3 == 0:  # the C++ version has no `kappa`, and hands it to this one
                cls.check_majorana(led, q, False)
            if not kappa:
                cls.check_temperatures(led, q)

    def test_no_common_relative_error(self) -> None:
        """
        A wrong factor of 1.1 in C or chi hides behind the error bars of one model, but not behind those of all. In the
        default run the fit must also be sharp enough to say so: 20 % with the extension. Pure Python has time for few
        samples; it must see a factor of two. chi_ab is small and of either sign: no such claim for the slowest routes.
        """
        for (route, name), sums in self.common.sums.items():
            a, sigma = self.common.fit((route, name))
            limit = self.common.limit[route] * sigma
            with self.subTest(route=route, quantity=name, models=len(sums)):
                self.assertLessEqual(abs(a), limit)
                slow = route.endswith("/py")
                if not DEFAULT_RUN or slow and h.HAS_CPP or name == "chi_ab" and route in COARSE_CHI_AB:
                    continue
                self.assertLessEqual(limit, 1.0 if slow else 0.2)

    @classmethod
    def check_ftlm_tpq(cls, led: h.Ledger, q: Problem, samples: int, use_cpp: bool, ftlm_samples: int = 0) -> None:
        back, more = h.backend_name(use_cpp), dict(floor=SERIES_FLOOR, common=cls.common)
        options = dict(n_samples=ftlm_samples or samples, use_cpp=use_cpp, seed=q.case.index + 1, **q.options)
        if not isinstance(q.model, FrustratedSpin2DModel):
            route = f"ftlm sampled/{back}"
            r = run(led, q.case, route, lambda: run_ftlm_thermodynamics(q.model, q.grid, method="ftlm", **options))
            if r is not None:
                got, err = result_columns(q, r), result_columns(q, r, errors=True)
                got.pop("F", None)
                compare_in_errors(led, q, route, got, err, samples=options["n_samples"], **more)
        samples = samples // 2  # one TPQ sample costs several times one of FTLM
        options["n_samples"] = samples
        r = run(led, q.case, f"tpq/{back}", lambda: run_tpq_thermodynamics(q.model, q.grid, **options))
        if r is not None:
            got, err = result_columns(q, r), result_columns(q, r, errors=True)
            got.pop("F", None)
            compare_in_errors(led, q, f"tpq/{back}", got, err, samples=samples, **more)
            u, s, c = r.mtpq_canonical_u_per_site_meV, r.mtpq_canonical_s_J_mol_K, r.mtpq_canonical_cv_J_mol_K
            got = q.ascending(columns(u, None, s, c, None, None))
            u, s, c = r.mtpq_canonical_u_err_meV, r.mtpq_canonical_s_err_J_mol_K, r.mtpq_canonical_cv_err_J_mol_K
            err = q.ascending(columns(u, None, s, c, None, None))
            compare_in_errors(led, q, f"tpq microcanonical/{back}", got, err, samples=samples, **more)

    @classmethod
    def check_irrep(cls, led: h.Ledger, q: Problem) -> None:
        # Eight Krylov states instead of 24, so that the small blocks of five to seven spins are sampled, too. The error
        # of the Lanczos sums is of the order (bandwidth / 4 k_B T)^16 / 16!, below 1e-6 for k_B T above 0.8 bandwidths
        # per site.
        samples, route = 24, "symmetry irrep_ftlm"
        d = run(
            led,
            q.case,
            route,
            lambda: SymmetryReducedSolver(q.model, **q.options).solve_thermodynamics(
                q.grid, method="irrep_ftlm", n_samples=samples, krylov_dim=8
            ),
        )
        if d is not None:
            got = columns(d["internal_energy_per_site_meV"], None, None, d["specific_heat_J_per_mol_K"], None, None)
            u, c = d["internal_energy_stderr_meV"], d["specific_heat_stderr_J_per_mol_K"]
            got, err = q.ascending(got), q.ascending(columns(u, None, None, c, None, None))
            compare_in_errors(led, q, route, got, err, samples=samples, floor=SERIES_FLOOR, common=cls.common)

    @classmethod
    def check_metts(cls, led: h.Ledger, q: Problem, use_cpp: bool) -> None:
        samples, blocks, route = (800, 40, "metts/cpp") if use_cpp else (24, 24, "metts/py")
        if "general" in q.case.features or q.case.params.get("energy_unit") == "GHz":
            samples = min(samples, 120)  # the operators of a graph, or many small steps, take 5 to 8 times as long
        if "dimer" in q.case.features:
            samples, blocks = 144, 36
        r = run(
            led,
            q.case,
            route,
            lambda: run_metts_thermodynamics(
                q.spec, q.grid, chi_max=2 ** (q.cluster.n // 2), n_samples=samples, n_jackknife_blocks=blocks,
                n_warmup=6, dbeta_max=METTS_STEP / q.width, use_cpp=use_cpp, seed=q.case.index + 1, **q.options,
            ),
        )  # fmt: skip
        if r is None:
            return
        got, err = result_columns(q, r), result_columns(q, r, errors=True)
        got.pop("F", None)
        if not np.all(np.isfinite(got["S"])):  # documented: S needs a grid that reaches high temperature
            got.pop("S")
        # The step error, and the second-order bias of the documented field step, are below this fraction of the scale.
        floor = METTS_STEP**2 / 12.0
        for name, scatter in metts_scatter(q).items():
            err[name] = np.maximum(err[name], scatter / math.sqrt(samples))
        known = metts_known(q)
        compare_in_errors(led, q, route, got, err, samples=blocks, floor=floor, known=known, common=cls.common)

    @classmethod
    def check_sse(cls, led: h.Ledger, q: Problem, use_cpp: bool) -> None:
        p, g = q.case.params, moment_g(q.case.params)
        # With a unit of GHz the C++ version needs ten times as long, too (see `draw_small_sign_free`).
        sweeps, bins = ((10000 if p.get("energy_unit") == "GHz" else 40000) if use_cpp else 1500), 50
        options = {k: v for k, v in q.options.items() if k == "energy_unit"}
        options.update({k: p[k] for k in ("field_tesla", "field_direction") if k in p})
        if "g_argument" in p:
            options["g_tensor_override"] = np.asarray(p["g_argument"])
        route = f"sse/{h.backend_name(use_cpp)}"
        r = run(
            led,
            q.case,
            route,
            lambda: run_sse_thermodynamics(
                q.spec, q.grid, n_therm=sweeps // 10, n_sweeps=sweeps, n_bins=bins, use_cpp=use_cpp,
                seed=q.case.index + 1, **options,
            ),
        )  # fmt: skip
        if r is None:
            return
        axis, n = field_axis(q, r), np.asarray(r.quantization_axis)

        def along(x: Exact, g: np.ndarray, axis: np.ndarray) -> Dict[str, np.ndarray]:
            """What a measurement along `axis` gives. (`x` holds the moments of the tensor `g`.)"""
            out = columns(x.u, None, None, x.c, x.m @ axis, None)
            return {**out, "chi": np.einsum("a,tab,b->t", axis, x.chi, axis)[:, None]}

        # SSE samples the spin along the quantization axis n alone. It takes `|b g n|` as the moment of this spin along
        # the direction b, or `|g n|` without a direction.
        spin = along(exact_thermodynamics(q.cluster, unit_of(p), np.eye(3), q.temps), np.eye(3), n)
        size = float(np.linalg.norm(g @ n)) if "free_axis" in q.case.features else abs(float(axis @ g @ n))
        moment = {"M": size * spin["M"], "chi": size**2 * spin["chi"]}
        known: Dict[str, Dict[str, np.ndarray]] = {}
        if "free_axis" in q.case.features:
            known["RE-33"] = moment
        else:
            known["RE-32"] = {"M": moment["M"]}
        got = columns(
            r.internal_energy_per_site_meV, None, None, r.specific_heat_J_per_mol_K, r.magnetization_per_site_muB, None
        )
        err = columns(
            r.internal_energy_err_meV, None, None, r.specific_heat_err_J_per_mol_K, r.magnetization_err_muB, None
        )
        got["chi"] = np.reshape(r.chi_parallel_emu_per_mol, (-1, 1))
        err["chi"] = np.reshape(r.chi_parallel_err_emu_per_mol, (-1, 1))
        got, err = q.ascending(got), q.ascending(err)
        # A configuration of probability p is met `p * sweeps` times: below ten times, the scatter of the bins does not
        # show its share (for example chi of an isolated doublet, where only the rare excited states fluctuate).
        want, floor = along(q.exact, g, axis), 10.0 / sweeps
        compare_in_errors(led, q, route, got, err, samples=bins, floor=floor, want=want, known=known, common=cls.common)

    @classmethod
    def check_majorana(cls, led: h.Ledger, q: Problem, use_cpp: bool) -> None:
        """Independent seeds give the error bar: the reported one has only ten bins."""
        route = f"majorana_qmc/{h.backend_name(use_cpp)}"
        seeds, sweeps = (24, 1000) if use_cpp else (12, 150) if "kappa" in q.case.features else (20, 300)
        runs = []
        for seed in range(seeds):
            r = run(
                led,
                q.case,
                route,
                lambda: eq.run_experiment(
                    q.spec,
                    solver="majorana_qmc",
                    temperatures=list(q.temps * ref.KB_MEV_PER_K),  # in units of the couplings; documented: sorted
                    n_sweeps=sweeps,
                    seed=100 * q.case.index + seed + 1,
                    use_cpp=use_cpp,
                ),
            )
            if r is None:
                return
            obs = r["observables"]
            runs.append([obs["energy_per_spin"], ref.R_GAS * np.array(obs["specific_heat_per_spin"])])
        data = np.array(runs)
        # C contains the variance of the energy during one run, which misses the variance of the means of the runs.
        beta = 1.0 / (ref.KB_MEV_PER_K * q.temps)
        spread = ref.R_GAS * beta**2 * q.cluster.n * (data[:, 0] - data[:, 0].mean(axis=0)) ** 2
        data[:, 1] += spread * seeds / (seeds - 1)
        mean, sem = data.mean(axis=0), data.std(axis=0, ddof=1) / math.sqrt(seeds)
        got, err = columns(mean[0], None, None, mean[1], None, None), columns(sem[0], None, None, sem[1], None, None)
        known = {"RE-39": free_majorana_sums(q)}
        compare_in_errors(led, q, route, got, err, samples=seeds, floor=SERIES_FLOOR, known=known, common=cls.common)

    @staticmethod
    def check_temperatures(led: h.Ledger, q: Problem) -> None:
        """`run_experiment` must refuse a temperature or answer at it: share of the requested ones in the result."""
        t = float(q.temps[1] * ref.KB_MEV_PER_K)  # in units of the couplings
        requests: Dict[str, Tuple[List[float], Dict[str, Any]]] = {
            "scalar": ([t], dict(temperature=t)),
            "one value": ([t], dict(temperatures=[t])),
            "grid": ([t, 2.0 * t], dict(temperatures=[t, 2.0 * t])),
            "grid from 0": ([0.0, t], dict(temperatures=[0.0, t])),
        }
        for solver in ("ed", "mps", "camps", "majorana_qmc"):
            route = f"run_experiment temperatures/{solver}"
            for name, (asked, given) in requests.items():
                if solver == "majorana_qmc" and name in ("scalar", "grid from 0"):
                    continue  # a scalar centers the default grid, and T = 0 has no Boltzmann weight
                options = dict(solver=solver, n_sweeps=4, chi_max=4, use_cpp=h.HAS_CPP, **given)
                r = led.run(q.case, route, lambda: eq.run_experiment(q.spec, **options))
                if r is not None:
                    answered = np.array(r["observables"].get("temperatures", [0.0]))
                    found = [bool(np.any(np.abs(answered - x) <= 1e-6 * t)) for x in asked]
                    led.compare(q.case, route, name, float(np.mean(found)), 1.0, 0.0)


# ----------------------------------------------------------------------------------------------------------
# The reference and the tolerances themselves
# ----------------------------------------------------------------------------------------------------------
class TestReference(unittest.TestCase):
    """The exact side against closed forms and thermodynamic identities; no solver is involved."""

    TEMPS = np.array([1.5, 6.0, 40.0])

    def solve(self, cluster: ref.SpinCluster, g: np.ndarray, temps: np.ndarray | None = None) -> Exact:
        return exact_thermodynamics(cluster, 1.0, g, self.TEMPS if temps is None else temps)

    def test_heisenberg_dimer(self) -> None:
        j, g = 0.9, 2.1
        x = self.solve(ref.SpinCluster(2, [(0, 1, j * np.eye(3))]), g * np.eye(3))
        beta = 1.0 / (ref.KB_MEV_PER_K * self.TEMPS)
        p = 3.0 / (3.0 + np.exp(beta * j))  # analytic: weight of the triplet, J above the singlet at -3J/4
        np.testing.assert_allclose(x.u, 0.5 * (-0.75 * j + j * p), rtol=1e-12)
        np.testing.assert_allclose(x.c, 0.5 * ref.R_GAS * (beta * j) ** 2 * p * (1.0 - p), rtol=1e-10)
        chi = ref.CHI_EMU * g**2 * beta / (3.0 + np.exp(beta * j))  # analytic: Bleaney-Bowers, per spin
        for k, t in enumerate(chi):
            np.testing.assert_allclose(x.chi[k], t * np.eye(3), atol=1e-12 * t)

    def test_free_spins_with_a_general_g_tensor(self) -> None:
        g = np.array([[2.0, 0.3, -0.4], [0.1, 1.5, 0.2], [0.6, -0.2, 2.4]])
        b = np.array([3.0, -2.0, 5.0])
        beta = 1.0 / (ref.KB_MEV_PER_K * self.TEMPS)
        h_eff = ref.MU_B_MEV_PER_T * g.T @ b
        size = float(np.linalg.norm(h_eff))
        x = self.solve(ref.SpinCluster(2, [], h_eff), g)
        want = 0.5 * np.tanh(0.5 * beta * size)[:, None] * (g @ h_eff / size)  # analytic: Brillouin function
        np.testing.assert_allclose(x.m, want, atol=1e-12)
        x = self.solve(ref.SpinCluster(2, []), g)
        np.testing.assert_allclose(x.chi, ref.CHI_EMU * 0.25 * beta[:, None, None] * (g @ g.T), rtol=1e-12)  # Curie
        np.testing.assert_allclose(x.s, ref.R_GAS * math.log(2.0), rtol=1e-12)

    def test_xx_chain_is_free_fermions(self) -> None:
        n, j, field = 6, 0.8, 0.35
        bonds = [(a, b, np.diag([j, j, 0.0])) for a, b in ref.chain_bonds(n, False)]
        x = self.solve(ref.SpinCluster(n, bonds, (0.0, 0.0, field)), 2.0 * np.eye(3))
        level = j * np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) - field  # analytic: Jordan-Wigner, open chain
        for k, t in enumerate(self.TEMPS):
            beta = 1.0 / (ref.KB_MEV_PER_K * t)
            occ = 1.0 / (1.0 + np.exp(beta * level))
            self.assertAlmostEqual(x.u[k], (level @ occ) / n + 0.5 * field, delta=1e-12)
            self.assertAlmostEqual(x.m[k, 2], 2.0 * (occ.sum() / n - 0.5), delta=1e-12)
            chi = ref.CHI_EMU * 4.0 * beta * (occ @ (1.0 - occ)) / n
            self.assertAlmostEqual(x.chi[k, 2, 2], chi, delta=1e-12 * chi)

    def test_random_models_obey_the_thermodynamic_identities(self) -> None:
        """M = -dF/dB, chi = dM/dB, S = -dF/dT, C = T dS/dT, S -> R ln 2, with fields and a general g tensor."""
        for case in h.draw_cases("identities", 3, draw_small(4, ("graph",))):
            q = solve_exactly(case)
            g, unit = moment_g(case.params), unit_of(case.params)
            step = 1e-3 * ref.KB_MEV_PER_K * q.temps.min() / ref.MU_B_MEV_PER_T
            for b in range(3):
                kick = ref.MU_B_MEV_PER_T * step * g[b] / unit
                up, dn = (exact_thermodynamics(with_fields(q.cluster, s * kick), unit, g, q.temps) for s in (1, -1))
                m = -(up.f - dn.f) / (2.0 * step * ref.MU_B_MEV_PER_T)
                np.testing.assert_allclose(m, q.exact.m[:, b], atol=1e-5)
                chi = ref.CHI_EMU * (up.m - dn.m) / (2.0 * step * ref.MU_B_MEV_PER_T)
                np.testing.assert_allclose(chi, q.exact.chi[:, :, b], atol=1e-5 * np.abs(q.exact.chi).max())
            d = 1e-4
            up, dn = (exact_thermodynamics(q.cluster, unit, g, q.temps * (1.0 + s * d)) for s in (1, -1))
            meV_to_j = ref.R_GAS / ref.KB_MEV_PER_K
            np.testing.assert_allclose(-(up.f - dn.f) / (2 * d * q.temps) * meV_to_j, q.exact.s, atol=1e-5 * ref.R_GAS)
            np.testing.assert_allclose((up.s - dn.s) / (2 * d), q.exact.c, atol=1e-5 * ref.R_GAS)
            hot = exact_thermodynamics(q.cluster, unit, g, q.temps.max() * np.array([1e4]))
            self.assertAlmostEqual(hot.s[0] / ref.R_GAS, math.log(2.0), delta=1e-6)

    def test_majorana_levels_contain_the_spin_spectrum(self) -> None:
        """Every level of the spins is one of the free-Majorana levels, and at high temperature both sums agree."""
        for case in h.draw_cases("torus", 3, draw_torus):
            q = solve_exactly(case, TORUS_FRACTIONS)
            modes = majorana_modes(q.cluster)
            occupied = np.array(np.meshgrid(*[(-0.5, 0.5)] * modes.shape[1])).reshape(modes.shape[1], -1)
            levels, spectrum = np.sort((modes @ occupied).ravel()), q.cluster.eigh()[0]
            k = np.clip(np.searchsorted(levels, spectrum), 1, len(levels) - 1)
            distance = np.minimum(np.abs(levels[k] - spectrum), np.abs(levels[k - 1] - spectrum))
            self.assertLess(distance.max(), 1e-10)
            for name, value in free_majorana_sums(q).items():
                want = exact_columns(q.exact)[name]
                # The parity appears first with the product of all twelve bonds, `(K / 4 k_B T)^12`, or with a product
                # of several three-spin terms: far below 1e-3 at T2.
                np.testing.assert_allclose(value[2], want[2], rtol=1e-3)
                if DEFAULT_RUN:  # the projection matters at T0, less for very unequal couplings
                    self.assertFalse(np.allclose(value[0], want[0], rtol=1e-4))

    def test_units(self) -> None:
        # ref: CODATA 2018, 1 eV = 8065.543937 cm-1 = 241.7989242 THz = 11604.51812 K
        for name, per_ev in (("cm-1", 8065.543937), ("GHz", 241798.9242), ("K", 11604.51812)):  # ref: CODATA 2018
            self.assertAlmostEqual(UNITS[name] * per_ev / 1e3, 1.0, delta=1e-8)

    def test_student_limit(self) -> None:
        p = 1e-4 / h.CASE_FACTOR
        one = student_limit(2, tests=1)
        self.assertAlmostEqual(one * math.tan(0.5 * math.pi * p), 1.0, delta=1e-2)  # analytic: Cauchy distribution
        two = student_limit(3, tests=1)  # analytic: P(|t| > x) = 1 - x / sqrt(2 + x^2) for two degrees of freedom
        self.assertAlmostEqual((1.0 - two / math.sqrt(2.0 + two**2)) / p, 1.0, delta=1e-2)


def wrong_models(p: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The same model with one input ignored or changed: what a defective solver would solve."""

    def without(*names: str) -> Dict[str, Any]:
        return {k: v for k, v in p.items() if k not in names}

    out: Dict[str, Dict[str, Any]] = {}
    cluster = exact_cluster(p)
    if any(p.get("B_cubic", ZERO3)):
        out["field dropped"] = without("B_cubic")
    if {"g_ab", "g_c", "g_tensor", "g_argument"} & set(p):
        out["g ignored"] = without("g_ab", "g_c", "g_tensor", "g_argument")
    if "vacancy_sites" in p:
        out["vacancy ignored"] = without("vacancy_sites")
    gone = p.get("vacancy_sites", ())
    if p.get("pinning_field") and set(pinned_sites(p)) - set(gone):
        out["pinning dropped"] = without("pinning_field")
    if "local_fields" in p:
        out["local fields dropped"] = without("local_fields")
    if "energy_unit" in p and (cluster.bonds or np.any(cluster.fields)):  # a vacancy can leave free spins
        out["unit ignored"] = without("energy_unit")
    if "bonds" in p:
        live = [k for k, (i, j, _) in enumerate(p["bonds"]) if i not in gone and j not in gone]
        changes = [("coupling 5 % off", k, 1.05 * np.asarray(p["bonds"][k][2])) for k in live[:1]]
        # A rotation of the spins behind a bond that closes no loop can undo a flipped D.
        loops = [k for k in live if in_loop(p, live, k)]
        changes += [("D of one bond flipped", k, np.asarray(p["bonds"][k][2]).T) for k in loops[:1]]
        for name, k, new in changes:
            out[name] = dict(p, bonds=p["bonds"][:k] + ((*p["bonds"][k][:2], new.tolist()),) + p["bonds"][k + 1 :])
    elif cluster.bonds:
        name = "Jz" if p.get("Jz") else "J"
        out["coupling 5 % off"] = dict(p, **{name: 1.05 * p[name]})
    return out


def in_loop(p: Mapping[str, Any], live: Sequence[int], k: int) -> bool:
    """Are the ends of bond `k` still connected without it?"""
    seen, end = {p["bonds"][k][0]}, p["bonds"][k][1]
    for _ in live:
        for m in live:
            i, j = p["bonds"][m][:2]
            if m != k and (i in seen or j in seen):
                seen |= {i, j}
    return end in seen


def deviation(q: Problem, wrong: Mapping[str, Any], tol: Mapping[str, Any]) -> float:
    """Largest deviation of the exact answer of a wrong model from the right one, in units of the tolerance."""
    x = exact_columns(exact_thermodynamics(exact_cluster(wrong), unit_of(wrong), moment_g(wrong), q.temps))
    want, scale = exact_columns(q.exact), scales(q)
    limits = {k: (np.broadcast_to(tol[k], len(q.temps)) * scale[k])[:, None] for k in want}
    return max(float(np.max(np.abs(x[k] - want[k]) / limits[k])) for k in want)


class TestTolerancesRejectWrongModels(unittest.TestCase):
    """Negative controls: the exact answer of a wrong model must fail with the tolerances of each suite."""

    EVERY = {
        "field dropped", "g ignored", "vacancy ignored", "pinning dropped", "local fields dropped", "unit ignored",
        "coupling 5 % off", "D of one bond flipped",
    }  # fmt: skip

    def control(self, tol: Callable[[Problem], Mapping[str, Any]], draws: Any, typical: Any, least: float) -> None:
        """Every kind of error must occur, and deviate by `least` tolerances in the `typical` (min, median) model."""
        found: Dict[str, List[float]] = {}
        for case in h.draw_cases("wrong", 18, draws):
            q = solve_exactly(case)
            for name, wrong in wrong_models(case.params).items():
                found.setdefault(name, []).append(deviation(q, wrong, tol(q)))
        if DEFAULT_RUN:
            self.assertEqual(set(found), self.EVERY)
        for name, factors in found.items():
            with self.subTest(error=name):
                self.assertGreater(typical(factors), least)

    def test_exact_routes(self) -> None:
        self.control(lambda q: EXACT_TOL, draw_small(5, ("graph", "chain", "triangular")), min, 10.0)

    def test_purification(self) -> None:
        # The median: a random field, D or coupling can be so small that 5 % of it hides in the step error.
        self.control(purification_tolerance, draw_small(4, ("graph", "chain", "triangular")), np.median, 1.0)

    def test_common_relative_error(self) -> None:
        """Eight models of three results with a common random number each, 3 % noise: 10 % is seen, 0 % is not."""
        rng = np.random.default_rng(1)
        want, noise = rng.uniform(0.5, 2.0, (8, 3)), 0.018 * rng.normal(size=(8, 1)) + 0.024 * rng.normal(size=(8, 3))
        for factor, seen in ((1.0, False), (1.1, True), (0.9, True)):
            fit = CommonError()
            for k, (x, e) in enumerate(zip(want, noise)):
                fit.add("route", "C", str(k), factor * x * (1.0 + e), x, 0.03 * x)
            a, sigma = fit.fit(("route", "C"))
            self.assertEqual(abs(a) > 5.0 * sigma, seen)

    def test_sampling_routes(self) -> None:
        """With the error bars of a real FTLM run: the right model passes, the wrong ones fail."""
        missed, kinds, tried = [], set(), 0
        for case in h.draw_cases("wrong_sampled", 4, draw_small(4, ("graph",))):
            q = solve_exactly(case)
            samples = 200 if h.HAS_CPP else 40
            r = run_ftlm_thermodynamics(q.model, q.grid, method="ftlm", n_samples=samples, **q.options)
            got, err = result_columns(q, r), result_columns(q, r, errors=True)
            got.pop("F", None)

            def passes(x: Exact) -> bool:
                led = h.Ledger("control")
                want = exact_columns(x)
                compare_in_errors(led, q, "x", got, err, samples=samples, floor=SERIES_FLOOR, want=want)
                return not led.failures

            self.assertTrue(passes(q.exact))
            for name, p in wrong_models(case.params).items():
                if name in ("coupling 5 % off", "D of one bond flipped"):
                    continue  # smaller than the error bar of a few hundred samples; the other suites see them
                kinds.add(name)
                tried += 1
                wrong = exact_thermodynamics(exact_cluster(p), unit_of(p), moment_g(p), q.temps)
                if passes(wrong):
                    missed.append(f"{case.index}: {name}")
        if DEFAULT_RUN:
            self.assertGreaterEqual(len(kinds), 5)
        # A random field can be weaker than the error bars resolve.
        self.assertLessEqual(len(missed), tried // 5, missed)


if __name__ == "__main__":
    unittest.main()
