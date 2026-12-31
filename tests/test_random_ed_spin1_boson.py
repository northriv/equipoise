# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized test of the spin-1 (Haldane) chain and the extended Bose-Hubbard chain against an independent exact
diagonalization (`tests/random_ed_harness.py` explains seeds, replay and known defects).

Spin-1 chain
- ground state in the requested `S^z` sector, or in the full space if a transverse field breaks `S^z`: energy, gap,
  site-resolved spin, `S^z S^z`, `S . S` and string correlations, half-chain entropy (solvers ed, mps, aklt_exact);
- thermodynamics by the exact route of FTLM, TPQ and purification: U, S, C, magnetization and susceptibility.

Bose-Hubbard chain
- canonical ground state: energy, Mott gap, neutral gap, density, one-body and density correlations, momentum
  distribution, condensate fraction, half-chain entropy (solvers ed and mps).

Conventions are those of the class docstrings: `Spin1HaldaneChain` (`H = sum J [S.S + beta_bq (S.S)^2] + D (S^z)^2
- mu_b B . (g S)`, `haldane_gap`) and `BoseHubbardChain`. An input that a family cannot represent must be refused.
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

from test_random_ed_spin_ground_state import excited_eigenstate, temple_slack  # noqa: E402

import equipoise as eq  # noqa: E402
from equipoise.ftlm import run_ftlm_thermodynamics  # noqa: E402
from equipoise.purification import run_purification_thermodynamics  # noqa: E402
from equipoise.tpq import run_tpq_thermodynamics  # noqa: E402

#: Relative to the largest |E|. Lanczos stops at a residual of about 1e-10 and the energy error is quadratic in it.
ENERGY_RTOL = 1e-7
#: Absolute, for numbers of order one that depend linearly on the state.
STATE_TOL = 2e-4
Draw = Tuple[Dict[str, Any], List[str]]


# ----------------------------------------------------------------------------------------------------------
# Spin-1 chain
# ----------------------------------------------------------------------------------------------------------
#: (sites, periodic, field, sector, extra). Listed instead of drawn, so that every combination occurs in a default run.
SPIN1_MIX: Sequence[Tuple[int, bool, str, int, str]] = (
    (4, True, "none", 0, ""),
    (5, False, "none", 0, ""),
    (4, False, "z", 1, ""),
    (4, True, "tilted", 0, "g"),
    (5, True, "z", -1, ""),
    (6, True, "none", 0, ""),
    (4, False, "tilted", 0, "g"),
    (5, True, "none", 0, "vacancy"),
    (6, False, "none", 0, ""),
    (4, False, "x", 0, "vacancy"),
    (4, True, "y", 0, ""),
    (5, False, "z", 1, "vacancy"),
    (3, True, "none", 0, "ferro"),
    (4, False, "none", 0, "Dm"),
    (4, True, "none", 0, "easy axis"),
)


def draw_spin1(rng: np.random.Generator, index: int) -> Draw:
    n, periodic, field, sector, extra = SPIN1_MIX[index % len(SPIN1_MIX)]
    p, tags = random_spin1(rng, n, periodic, field, extra)
    if sector:
        p["sz_target"] = sector
    return p, tags


def random_spin1(rng: np.random.Generator, n: int, periodic: bool, field: str, extra: str) -> Draw:
    p: Dict[str, Any] = dict(n_sites=n, periodic=periodic, J=float(rng.uniform(0.4, 1.5)))
    tags = [field, extra] if extra else [field]
    if extra == "ferro":
        p["J"] = -p["J"]
    p["beta_bq"] = float(rng.uniform(-0.6, 0.6))
    p["D_aniso"] = float(rng.uniform(-1.0, 1.0)) * abs(p["J"])
    if extra == "easy axis":
        p["D_aniso"] = -float(rng.uniform(0.6, 1.0)) * p["J"]
    if field != "none":
        mask = {"z": (0, 0, 1), "x": (1, 0, 0), "y": (0, 1, 0), "tilted": (1, 1, 1)}[field]
        p["B_cubic"] = tuple(float(x) for x in rng.uniform(0.3, 1.0, 3) * rng.choice((-1, 1), 3) * mask)
    if extra == "g":
        p["g_ab"], p["g_c"], p["mu_b"] = (float(x) for x in rng.uniform(0.5, 2.3, 3))
    if extra == "vacancy":
        p["vacancy_sites"] = (int(rng.integers(n)),)
    if extra == "Dm":
        p["Dm"] = tuple(float(x) for x in rng.uniform(0.2, 0.6, 3))
    return p, tags


def spin1_cluster(p: Mapping[str, Any]) -> ref.SpinCluster:
    n, j = p["n_sites"], p["J"]
    bonds = ref.chain_bonds(n, p["periodic"])
    sz = ref.spin_matrices(2)[2]
    exchange = j * np.eye(3) + ref.dm_matrix(p.get("Dm", (0.0, 0.0, 0.0)))
    return ref.SpinCluster(
        n,
        [(a, b, exchange) for a, b in bonds],
        p.get("mu_b", 1.0) * spin1_g(p).T @ np.asarray(p.get("B_cubic", (0.0, 0.0, 0.0))),
        two_s=2,
        biquadratic=[(a, b, j * p["beta_bq"]) for a, b in bonds],
        onsite=[(i, p["D_aniso"] * sz @ sz) for i in range(n)],
        vacancies=p.get("vacancy_sites", ()),
    )


def spin1_g(p: Mapping[str, Any]) -> np.ndarray:
    """The chain axis z is the axis of the g tensor (docstring of `SpinModelSpec`; default 1)."""
    return ref.uniaxial_g(p.get("g_ab", 1.0), p.get("g_c", 1.0), (0.0, 0.0, 1.0))


def spin1_spec(p: Mapping[str, Any]) -> Any:
    kw = {k: v for k, v in p.items() if k != "periodic"}
    return eq.SpinModelSpec(family="spin1_haldane_chain", bc_x="periodic" if p["periodic"] else "open", **kw)


def conserves_sz(p: Mapping[str, Any]) -> bool:
    b = p.get("B_cubic", (0.0, 0.0, 0.0))
    return b[0] == 0.0 and b[1] == 0.0 and "Dm" not in p


def total_two_m(c: ref.SpinCluster) -> np.ndarray:
    return np.rint(np.real(np.diag(c.moment(2)))).astype(int)


def sector_state(c: ref.SpinCluster, sector: int | None) -> Tuple[np.ndarray, np.ndarray]:
    """Levels and ground state (in the full basis) of the block with total `S^z = sector`, or of the full space."""
    if sector is None:
        e, v = c.eigh()
        return e, v[:, 0]
    keep = np.flatnonzero(total_two_m(c) == sector)
    e, v = np.linalg.eigh(c.hamiltonian()[np.ix_(keep, keep)])
    psi = np.zeros(c.dim, dtype=complex)
    psi[keep] = v[:, 0]
    return e, psi


def spin1_correlations(c: ref.SpinCluster, psi: np.ndarray, p: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """
    Site-resolved spin and the distance-resolved averages that the solvers report: pairs `(i, i + r)`, `i < n - r`
    (also on a ring), without the two end sites on an open chain of six or more. With vacant sites only pairs of
    occupied sites count, on the chain that is left: a ring is cut at its vacancy, a vacant end is not part of the chain.
    The string between two sites runs along that chain.
    """
    n, new = p["n_sites"], {old: k for k, old in enumerate(c.active)}
    diag = {i: np.real(np.diag(c.spin(k, 2))) for i, k in new.items()}
    weight = np.abs(psi) ** 2
    sz = np.array([weight @ diag[i] if i in new else 0.0 for i in range(n)])
    ring = p["periodic"] and len(new) == n
    first = next(i for i in range(n) if i in new and (not p["periodic"] or ring or (i - 1) % n not in new))
    place = {i: (i - first) % n for i in new}  # along the chain that is left
    length = max(place.values()) + 1
    pairs: Dict[int, List[Tuple[int, int]]] = {}
    for i in new:
        for j in new:
            if place[j] > place[i]:
                pairs.setdefault(place[j] - place[i], []).append((i, j))
    rows: Dict[str, List[float]] = {"distances": [], "spin_zz_corr": [], "spin_dot_corr": [], "string_order_corr": []}
    for r in sorted(pairs):
        if ring and r > n // 2:
            continue
        inside = [(i, j) for i, j in pairs[r] if place[i] > 0 and place[j] < length - 1]
        values = []
        for i, j in inside if inside and not ring and length >= 6 else pairs[r]:
            parity = np.prod([1.0 - 2.0 * diag[k] ** 2 for k in new if place[i] < place[k] < place[j]], axis=0)
            values.append((
                weight @ (diag[i] * diag[j]),
                sum(np.vdot(c.spin(new[i], a) @ psi, c.spin(new[j], a) @ psi).real for a in range(3)),
                -(weight @ (diag[i] * parity * diag[j])),
            ))
        for key, value in zip(rows, (r, *np.mean(values, axis=0))):
            rows[key].append(float(value))
    out = {k: np.array(v) for k, v in rows.items()}
    out["local_sz"] = sz
    left = sum(1 for i in c.active if i < n // 2)
    out["half_cut_entropy"] = np.array(schmidt_entropy(psi.reshape(3**left, -1)))
    return out


def schmidt_entropy(m: np.ndarray) -> float:
    w = np.linalg.svd(m, compute_uv=False) ** 2
    w = w[w > 1e-15]
    return float(-(w @ np.log(w)))


def documented_gap(c: ref.SpinCluster, p: Mapping[str, Any], levels: np.ndarray) -> float:
    """
    `exact_sector_ed`: without field and in the sector 0, the lowest excitation of a ring, and on open chains the
    distance of `S^z = 2` from the edge manifold `S^z = 0, 1`. Otherwise the lowest excitation.
    """
    if not conserves_sz(p) or p.get("sz_target", 0) != 0 or "B_cubic" in p:
        return lowest_gap(c, p, levels)
    first = c.sz_sector_energies()  # keyed by 2 S^z
    if p["periodic"] and "vacancy_sites" not in p:
        return float(min(levels[1], first[2][0]) - levels[0])
    return float(first[4][0] - min(first[0][0], first[2][0]))


def lowest_gap(c: ref.SpinCluster, p: Mapping[str, Any], levels: np.ndarray) -> float:
    """
    First level above the ground state in any `S^z` sector. (No gap is reported when the ground state lies outside the
    requested sector.) Without conserved `S^z` the distance of the two lowest states.
    """
    if not conserves_sz(p):
        return float(levels[1] - levels[0])
    everything = np.array([float(x) for v in c.sz_sector_energies().values() for x in v[:3]])
    lowest = everything.min()
    # Convention from the code: the states of a degenerate ground state count as one level.
    return float(everything[everything > lowest + 1e-6 * max(1.0, abs(lowest))].min() - lowest)


def check_spin1(led: h.Ledger, case: h.Case) -> None:
    p = case.params
    c = spin1_cluster(p)
    sector = p.get("sz_target", 0) if conserves_sz(p) else None
    e, psi = sector_state(c, sector)
    scale = max(1.0, float(np.abs(c.eigh()[0]).max()))
    spec = led.run(case, "s1/spec", lambda: spin1_spec(p))
    if spec is None:
        return
    exact = spin1_correlations(c, psi, p)
    gap, bulk = lowest_gap(c, p, e), documented_gap(c, p, e)
    if sector == 0 and p["periodic"] and "vacancy_sites" not in p and e[1] < c.sz_sector_energies()[2][0] - 1e-5 * scale:
        case = case.tagged("neutral")  # the lowest excitation of the ring has S^z = 0
    if gap < 0.0:
        case = case.tagged("not lowest")
    unique = e[1] - e[0] > 0.02 * scale
    for solver in ("ed", "mps", "auto"):
        for cpp in h.BACKENDS:
            check_ground_state(led, case, "s1/" + solver, cpp, spec, 3 ** (p["n_sites"] // 2), e, scale, gap, exact, unique, bulk)


def check_ground_state(
    led: h.Ledger,
    case: h.Case,
    solver: str,
    cpp: bool,
    spec: Any,
    chi: int,
    levels: np.ndarray,
    scale: float,
    gap: float | None,
    exact: Mapping[str, np.ndarray],
    unique: bool,
    bulk: float | None = None,
) -> None:
    route = f"{solver}/{h.backend_name(cpp)}"
    name = solver.split("/")[1]
    if name == "mps" and not cpp and h.HAS_CPP and case.index % 3:
        return  # takes seconds in pure Python; the pure-Python CI job runs all of them
    res = led.run(case, route, lambda: eq.run_experiment(spec, solver=name, use_cpp=cpp, chi_max=max(chi, 8), seed=5))
    if res is None:
        return
    obs, tol = res["observables"], ENERGY_RTOL * scale
    if name == "mps" and obs.get("energy") is not None:
        variance = obs.get("energy_variance")
        if excited_eigenstate(obs["energy"], variance, levels, tol):
            led.compare(case, route, "energy (excited state)", obs["energy"], levels[0], tol)
            return
        if len(levels) > 1 and obs["energy"] > levels[0]:  # no slack below the ground state
            tol += temple_slack(obs["energy"], variance, levels, scale)
    if not led.compare(case, route, "energy", obs.get("energy"), levels[0], tol):
        return  # the state is wrong, so its other observables say nothing new
    if gap is not None and obs.get("gap") is not None:
        # The sweeps in the other sectors report no variance, so MPS gets a wider fixed tolerance.
        g_tol = (1e-4 if name == "mps" else 1e-5) * scale + 2 * (tol - ENERGY_RTOL * scale)
        led.compare(case, route, "gap", obs["gap"], gap, g_tol)
        if bulk is not None and obs.get("haldane_gap") is not None:
            # Convention from the code: in the large-D phase, without edge spins, it is the lowest excitation.
            large_d = obs.get("phase_diagnosis") == "trivial_large_d_or_polarized"
            led.compare(case, route, "haldane_gap", obs["haldane_gap"], gap if large_d else bulk, g_tol)
    if not unique:
        return  # observables of a (nearly) degenerate ground state are not defined
    for key, want in exact.items():
        if obs.get(key) is not None:
            led.compare(case, route, key, obs[key], want, STATE_TOL)


# ----------------------------------------------------------------------------------------------------------
# AKLT point
# ----------------------------------------------------------------------------------------------------------
def draw_aklt(rng: np.random.Generator, index: int) -> Draw:
    p = dict(n_sites=3 + index % 4, periodic=index % 2 == 0, J=float(rng.uniform(0.3, 2.0)), beta_bq=1.0 / 3.0, D_aniso=0.0)
    return p, ["aklt"]


def check_aklt(led: h.Ledger, case: h.Case) -> None:
    p = case.params
    c = spin1_cluster(p)
    e, psi = sector_state(c, 0)
    scale = max(1.0, float(np.abs(c.eigh()[0]).max()))
    exact = spin1_correlations(c, psi, p)
    spec = spin1_spec(p)
    for cpp in h.BACKENDS:
        # Open chains have a fourfold degenerate ground state: energy only.
        check_ground_state(led, case, "s1/aklt_exact", cpp, spec, 2, e, scale, None, exact, p["periodic"])


# ----------------------------------------------------------------------------------------------------------
# Spin-1 thermodynamics
# ----------------------------------------------------------------------------------------------------------
#: (sites, periodic, field, extra). At most three active sites where the bond dimension must hold the full rank 9.
SPIN1_THERMAL_MIX: Sequence[Tuple[int, bool, str, str]] = (
    (3, True, "none", ""),
    (3, False, "tilted", "g"),
    (4, True, "x", "vacancy"),
    (3, True, "tilted", "g"),
    (4, True, "y", ""),
    (3, False, "z", ""),
)


def draw_spin1_thermal(rng: np.random.Generator, index: int) -> Draw:
    n, periodic, field, extra = SPIN1_THERMAL_MIX[index % len(SPIN1_THERMAL_MIX)]
    return random_spin1(rng, n, periodic, field, extra)


#: route -> (call, tolerance relative to the largest exact value of the quantity on the grid)
def thermal_routes(cpp: bool, with_chi: bool) -> Dict[str, Tuple[Any, float]]:
    def purification(s: Any, t: np.ndarray) -> Any:
        return run_purification_thermodynamics(s, t, chi_max=9, use_cpp=cpp, compute_susceptibility=with_chi)

    return {
        "s1T/ftlm_exact": (lambda s, t: run_ftlm_thermodynamics(s, t, method="exact_full", use_cpp=cpp), 1e-8),
        # Imaginary-time step and finite-field step; no truncation at the full rank 9.
        "s1T/purification": (purification, 5e-4),
        "s1T/tpq": (lambda s, t: run_tpq_thermodynamics(s, t, n_samples=24, seed=11, use_cpp=cpp), math.nan),
    }


def check_spin1_thermal(led: h.Ledger, case: h.Case) -> None:
    p = case.params
    c = spin1_cluster(p)
    e, v = c.eigh()
    # Below, at and far above the coupling scale (bandwidth per site).
    temps = np.array((0.15, 0.8, 5.0)) * (e[-1] - e[0]) / c.n / ref.KB_MEV_PER_K
    # A spec that leaves g at its default 1 is measured with g = 2 (`ftlm.py`, `_resolve_spin_g_tensor`).
    g = spin1_g(p) if "g_ab" in p else 2.0 * np.eye(3)
    want: Dict[str, List[Any]] = {"U": [], "S": [], "C": [], "M": [], "chi": []}
    moments = [c.moment(a, g) for a in range(3)]
    for t in temps:
        beta = 1.0 / (ref.KB_MEV_PER_K * t)
        x = ref.thermal_scalars(e, beta)
        want["U"].append(x["U"] / c.n)
        want["S"].append(ref.R_GAS * x["S"] / c.n)
        want["C"].append(ref.R_GAS * x["C"] / c.n)
        want["M"].append([ref.thermal_average((e, v), m, beta) / c.n for m in moments])
        want["chi"].append(
            [[ref.CHI_EMU * ref.kubo_susceptibility((e, v), a, b, beta) / c.n for b in moments] for a in moments]
        )
    spec = led.run(case, "s1T/spec", lambda: spin1_spec(p))
    if spec is None:
        return
    for cpp in h.BACKENDS:
        ring = p["periodic"] and "vacancy_sites" not in p
        with_chi = not ring or case.index % 6 == 0  # finite-field runs on a ring take 15 to 30 s each
        for name, (call, rtol) in thermal_routes(cpp, with_chi).items():
            if "purification" in name and (c.n > 3 or (ring and not cpp and h.HAS_CPP)):
                continue  # full rank 81, or the slow pure-Python ring (run by the pure-Python CI job)
            route = f"{name}/{h.backend_name(cpp)}"
            res = led.run(case, route, lambda: call(spec, temps))
            if res is None:
                continue
            for key, (attr, attr_err) in THERMAL_FIELDS.items():
                if key == "chi" and "purification" in name and not with_chi:
                    continue
                got, exact = getattr(res, attr), np.array(want[key])
                floor = {"U": 1.0, "S": ref.R_GAS, "C": ref.R_GAS, "M": 1.0, "chi": float(np.abs(exact).max())}[key]
                if math.isnan(rtol):
                    led.compare(case, route, key, *pulls(got, exact, getattr(res, attr_err), 1e-6 * floor))
                else:
                    if key == "S" and "purification" in name:
                        rtol = 2e-3  # tuned: ln Z is integrated over beta, so its error is multiplied by beta J (about 7)
                    led.compare(case, route, key, got, exact, rtol * max(floor, float(np.abs(exact).max())))


#: quantity -> (attribute, attribute of the standard error)
THERMAL_FIELDS = {
    "U": ("internal_energy_per_site_meV", "internal_energy_err_meV"),
    "S": ("entropy_J_per_mol_K", "entropy_err_J_per_mol_K"),
    "C": ("specific_heat_J_per_mol_K", "specific_heat_err_J_per_mol_K"),
    "M": ("magnetization_per_site_muB", "magnetization_err_muB"),
    "chi": ("chi_kubo_tensor_emu_per_mol", "chi_kubo_tensor_err_emu_per_mol"),
}


def pulls(got: Any, exact: np.ndarray, err: Any, floor: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deviation in units of the reported standard error, to be compared with 0 (24 samples; 6 sigma)."""
    z = (np.asarray(got, dtype=float) - exact) / np.maximum(np.asarray(err, dtype=float), floor)
    return z, np.zeros_like(z), 6.0


# ----------------------------------------------------------------------------------------------------------
# Bose-Hubbard chain
# ----------------------------------------------------------------------------------------------------------
#: (sites, periodic, n_max, bosons, extra)
BOSON_MIX: Sequence[Tuple[int, bool, int, int, str]] = (
    (4, True, 2, 4, ""),
    (5, False, 2, 3, ""),
    (6, True, 1, 3, ""),
    (4, False, 3, 4, "attractive"),
    (3, True, 4, 5, ""),
    (6, False, 1, 2, "U=0"),
    (5, True, 2, 7, "U=0"),
    (2, False, 3, 2, ""),
    (4, True, 3, 1, "t<0"),
    (4, False, 2, 8, ""),
    (5, True, 2, 4, "t<0"),
    (4, False, 2, 3, "vacancy"),
    (4, True, 2, 3, "V_imp"),
)


def draw_boson(rng: np.random.Generator, index: int) -> Draw:
    n, periodic, n_max, bosons, extra = BOSON_MIX[index % len(BOSON_MIX)]
    p: Dict[str, Any] = dict(n_sites=n, periodic=periodic, n_max=n_max, n_bosons=bosons)
    p["t"] = float(rng.uniform(0.3, 1.2)) * (-1.0 if extra == "t<0" else 1.0)
    p["U"] = 0.0 if extra == "U=0" else float(rng.uniform(0.5, 4.0)) * (-1.0 if extra == "attractive" else 1.0)
    p["V"], p["mu"] = float(rng.uniform(-0.8, 1.2)), float(rng.uniform(-1.0, 1.5))
    if extra == "vacancy":
        p["vacancy_sites"] = (int(rng.integers(1, n - 1)),)
    if extra == "V_imp":
        p["impurity_site"], p["V_imp"] = int(rng.integers(n)), float(rng.uniform(0.5, 1.5))
    return p, [extra] if extra else []


def boson_model(p: Mapping[str, Any], bosons: int, mu: bool = True) -> ref.BosonModel:
    gone = p.get("vacancy_sites", ())
    active = [i for i in range(p["n_sites"]) if i not in gone]
    bonds = [
        (active.index(i), active.index(j)) for i, j in ref.chain_bonds(p["n_sites"], p["periodic"]) if i in active and j in active
    ]
    impurity = active.index(p["impurity_site"]) if "impurity_site" in p else -1

    def onsite(i: int, m: int) -> float:
        site = p.get("V_imp", 0.0) if i == impurity else 0.0
        return 0.5 * p["U"] * m * (m - 1) + (site - (p["mu"] if mu else 0.0)) * m

    return ref.BosonModel(
        len(active), p["n_max"], [(i, j, p["t"]) for i, j in bonds], onsite, [(i, j, p["V"]) for i, j in bonds], bosons
    )


def boson_correlations(m: ref.BosonModel, psi: np.ndarray, p: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    n, occ = m.n, np.array(m.basis, dtype=float)
    weight = np.abs(psi) ** 2
    density = weight @ occ
    rho = np.diag(density).astype(complex)
    for k, state in enumerate(m.basis):
        for i in range(n):
            for j in range(n):
                if i != j and state[j] > 0 and state[i] < p["n_max"]:
                    new = list(state)
                    new[i] += 1
                    new[j] -= 1
                    amp = math.sqrt((state[i] + 1) * state[j])
                    rho[i, j] += np.conj(psi[m.index[tuple(new)]]) * amp * psi[k]  # <b_i^dag b_j>
    nn = occ.T @ (weight[:, None] * occ) - np.outer(density, density)
    r_max = n // 2 if p["periodic"] else n - 1
    pairs = [[(i, (i + r) % n) for i in range(n if p["periodic"] else n - r)] for r in range(r_max + 1)]
    diff = np.arange(n)[:, None] - np.arange(n)[None, :]
    waves = [np.exp(-2j * math.pi * k / n * diff) for k in range(n // 2 + 1)]
    return {
        "local_density": density,
        "one_body_corr": np.array([np.mean([rho[a].real for a in row]) for row in pairs]),
        "density_corr_conn": np.array([np.mean([nn[a] for a in row]) for row in pairs]),
        "momentum_distribution": np.array([np.sum(w * rho).real / n for w in waves]),
        "density_structure_factor": np.array([np.sum(w * nn).real / n for w in waves]),
        "condensate_fraction": np.array(np.linalg.eigvalsh(rho)[-1] / density.sum()),
        "onsite_number_variance": np.array(np.mean(np.diag(nn))),
        "cutoff_occupancy_profile": weight @ (occ == p["n_max"]),
        "half_cut_entropy": np.array(boson_entropy(m, psi)),
    }


def boson_entropy(m: ref.BosonModel, psi: np.ndarray) -> float:
    half = m.n // 2
    left = {s: k for k, s in enumerate(sorted({b[:half] for b in m.basis}))}
    right = {s: k for k, s in enumerate(sorted({b[half:] for b in m.basis}))}
    mat = np.zeros((len(left), len(right)), dtype=complex)
    for b, amp in zip(m.basis, psi):
        mat[left[b[:half]], right[b[half:]]] = amp
    return schmidt_entropy(mat)


def check_boson(led: h.Ledger, case: h.Case) -> None:
    p, nb = case.params, case.params["n_bosons"]
    m = boson_model(p, nb)
    e, v = m.eigh()
    scale = max(1.0, float(np.abs(e).max()))
    kw = {k: x for k, x in p.items() if k != "periodic"}
    spec = led.run(
        case, "bh/spec", lambda: eq.SpinModelSpec(family="bose_hubbard_1d", bc_x="periodic" if p["periodic"] else "open", **kw)
    )
    if spec is None:
        return
    gap: float | None = None
    if 1 <= nb < m.n * p["n_max"]:
        lowest = [boson_model(p, k, mu=False).eigh()[0][0] for k in (nb - 1, nb, nb + 1)]
        gap = max(0.0, float(lowest[0] + lowest[2] - 2 * lowest[1]))
    exact = boson_correlations(m, v[:, 0], p)
    unique = len(e) == 1 or e[1] - e[0] > 0.02 * scale
    chi = min((p["n_max"] + 1) ** (p["n_sites"] // 2), 32)
    for solver in ("ed", "mps", "auto"):
        for cpp in h.BACKENDS:
            check_ground_state(led, case, "bh/" + solver, cpp, spec, chi, e, scale, gap, exact, unique)


# ----------------------------------------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------------------------------------
#: IDs: `docs/audits/audit_findings_appendix.md`; `RE-n` were found by these random tests.
KNOWN: Sequence[h.KnownDefect] = ()

GENERATORS = {
    "spin1": (draw_spin1, check_spin1, len(SPIN1_MIX)),
    "aklt": (draw_aklt, check_aklt, 4),
    "spin1_thermal": (draw_spin1_thermal, check_spin1_thermal, 6),
    "boson": (draw_boson, check_boson, len(BOSON_MIX)),
}


class TestRandomSpin1AndBosons(h.Suite):
    minimum: Mapping[str, int] = {
        "s1/ed/*": 80, "s1/mps/*": 80, "s1/auto/*": 80, "s1/aklt_exact/*": 12, "bh/ed/*": 90, "bh/mps/*": 90, "bh/auto/*": 90,
        "s1T/ftlm_exact/*": 25, "s1T/purification/*": 20, "s1T/tpq/*": 25,
    }  # fmt: skip

    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = h.Ledger("test_random_ed_spin1_boson", KNOWN)
        for name, (draw, check, count) in GENERATORS.items():
            for case in h.draw_cases(name, count, draw):
                check(cls.ledger, case)

    def test_tolerances_reject_wrong_models(self) -> None:
        """Negative control: changing any one input must move the exact energy beyond the tolerance."""
        spoil = {
            "beta_bq": lambda v: 0.98 * v, "D_aniso": lambda v: 0.98 * v, "B_cubic": lambda v: (v[0], 0.0, v[2]),
            "g_ab": lambda v: 1.0, "g_c": lambda v: 1.0, "mu_b": lambda v: 1.0, "Dm": lambda v: (0.0, 0.0, 0.0),
            "U": lambda v: 0.98 * v, "V": lambda v: 0.98 * v, "mu": lambda v: 0.98 * v, "V_imp": lambda v: 0.0,
            "n_max": lambda v: v + 1,
        }  # fmt: skip
        seen: Dict[str, List[bool]] = {key: [] for key in spoil}
        for name, draw, count in (("spin1", draw_spin1, len(SPIN1_MIX)), ("boson", draw_boson, len(BOSON_MIX))):
            for case in h.draw_cases(name, count, draw):
                for key in spoil.keys() & case.params.keys():
                    levels = []
                    for p in (case.params, {**case.params, key: spoil[key](case.params[key])}):
                        if name == "boson":
                            levels.append(boson_model(p, p["n_bosons"]).eigh()[0][0])
                        elif p["n_sites"] < 6:
                            levels.append(sector_state(spin1_cluster(p), p.get("sz_target", 0) if conserves_sz(p) else None)[0][0])
                    if len(levels) == 2:
                        seen[key].append(h.rejects(ENERGY_RTOL * max(1.0, abs(levels[0])), levels[0], levels[1]))
        for key, caught in seen.items():
            if h.ONLY and not caught:
                continue
            with self.subTest(changed=key):
                self.assertTrue(any(caught), f"changing {key} never changed E0 ({len(caught)} tried)")


class TestReference(unittest.TestCase):
    """The exact side against closed forms."""

    def test_aklt_chain(self) -> None:
        p = dict(n_sites=5, periodic=True, J=1.3, beta_bq=1.0 / 3.0, D_aniso=0.0)
        c = spin1_cluster(p)
        e, psi = sector_state(c, 0)
        # ref: Affleck, Kennedy, Lieb, Tasaki, Phys. Rev. Lett. 59, 799 (1987): each bond has the energy -2/3 J
        self.assertAlmostEqual(e[0], -2.0 / 3.0 * 1.3 * 5, places=12)
        # analytic: P2 of every bond vanishes, so S.S + (S.S)^2 / 3 = -2/3 on every bond
        dot = sum(c.spin(0, a) @ c.spin(1, a) for a in range(3))
        self.assertAlmostEqual(np.vdot(psi, (dot + dot @ dot / 3.0) @ psi).real, -2.0 / 3.0, places=12)

    def test_two_spin1_multiplets(self) -> None:
        c = ref.SpinCluster(2, [(0, 1, np.eye(3))], two_s=2, biquadratic=[(0, 1, 0.4)])
        # analytic: S.S = -2, -1, +1 for total spin 0, 1, 2
        want = sorted([-2 + 0.4 * 4] + [-1 + 0.4] * 3 + [1 + 0.4] * 5)
        np.testing.assert_allclose(c.eigh()[0], want, atol=1e-12)

    def test_free_and_hard_core_bosons(self) -> None:
        n, hops = 6, [(i, j, 0.7) for i, j in ref.chain_bonds(6, False)]
        k = [-1.4 * math.cos(math.pi * (m + 1) / (n + 1)) for m in range(n)]
        free = ref.BosonModel(n, 3, hops, lambda i, m: 0.0, n_total=3)
        # analytic: three free bosons in the lowest standing wave, three hard-core bosons fill the lowest three
        self.assertAlmostEqual(free.eigh()[0][0], 3 * k[0], places=12)
        hard = ref.BosonModel(n, 1, hops, lambda i, m: 0.0, n_total=3)
        self.assertAlmostEqual(hard.eigh()[0][0], sum(k[:3]), places=12)


if __name__ == "__main__":
    unittest.main()
