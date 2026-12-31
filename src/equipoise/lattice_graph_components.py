"""
Charge-conserving components of a `FermionGraphModel`.

Hoppings and pair hoppings move electrons between orbitals; density (`V n_i n_j`) and exchange
(`J S_i . S_j`) terms do not. If the orbitals fall into groups that no hopping or pair hopping
connects, the electron number of each group is conserved separately. A solver that starts from one
distribution of the electrons over the groups then stays in it:

  * sector exact diagonalization fixes only the total `(N_up, N_down)` and finds the minimum over all
    distributions;
  * a matrix-product-state solver (`run_camps`) keeps the distribution of its starting state and
    converges, with a small energy variance, to the lowest state of that distribution only.

`charge_components` finds the groups. If no interaction couples them either, the Hamiltonian is a sum
of independent terms: `solve_charge_components` solves each group in the particle-number sectors
near its share of the electrons and returns the distribution of the lowest total energy. This is
exact for such a model and replaces one large problem by several small ones.

The other lattice models (Hubbard, t-V, t-J, multilayer, periodic Anderson, ...) name their groups with a
method `charge_components()` of their own, from `connected_groups`. Their matrix-product-state solvers add
a start state that finds its distribution itself: short runs with a weak extra hopping between neighbouring
groups (`links_between_groups`), which is taken down in the steps `EXTRA_HOPPING`. These runs leave out the
removed sites (`with_sites` puts them back), which an electron could not cross in a sweep over two sites.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .lattice_graph import FermionGraphModel

__all__ = [
    "ChargeComponentWarning",
    "EXTRA_HOPPING",
    "connected_groups",
    "links_between_groups",
    "with_sites",
    "charge_components",
    "components_are_decoupled",
    "split_charge_components",
    "solve_charge_components",
]


class ChargeComponentWarning(UserWarning):
    """The model has several charge-conserving components and the solver keeps one distribution of the electrons."""


EXTRA_HOPPING = (0.5, 0.2, 0.08, 0.03, 0.01, 0.003)
"""The extra hopping between groups in the runs that prepare a start state, in units of the largest coupling."""


def connected_groups(n: int, bonds: Iterable[Tuple[int, int]], removed: Iterable[int] = ()) -> List[List[int]]:
    """The groups of `0 ... n - 1` without `removed` that `bonds` connect, each sorted, in the order of their first member."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    gone = {int(i) for i in removed}
    for u, v in bonds:
        if int(u) not in gone and int(v) not in gone:
            parent[find(int(u))] = find(int(v))
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        if i not in gone:
            groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def links_between_groups(groups: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
    """Neighbours in the numbering of the sites that belong to different groups. Together these links connect all groups."""
    where = {i: g for g, members in enumerate(groups) for i in members}
    sites = sorted(where)
    return [(i, j) for i, j in zip(sites, sites[1:]) if where[i] != where[j]]


def with_sites(tensors: Sequence[np.ndarray], removed: Iterable[int], state: int = 0) -> List[np.ndarray]:
    """The matrix product state `tensors` of the other sites together with the sites `removed`, all of them in the basis state `state`."""
    gone, rest = {int(i) for i in removed}, iter(tensors)
    out: List[np.ndarray] = []
    for i in range(len(tensors) + len(gone)):
        if i in gone:
            bond = out[-1].shape[2] if out else 1
            out.append(np.zeros((bond, tensors[0].shape[1], bond), dtype=tensors[0].dtype))
            out[-1][:, state, :] = np.eye(bond)
        else:
            out.append(next(rest))
    return out


def charge_components(model: "FermionGraphModel") -> List[List[int]]:
    """
    Groups of orbitals connected by hoppings or pair hoppings (one group if connected), as indices in
    the order the model was defined in, which is the order of `orbital_occupancies` in solver results.
    """
    to_orig = np.asarray(model.mps_to_orig, dtype=np.int64)
    return sorted((sorted(int(to_orig[i]) for i in g) for g in _components_internal(model)), key=lambda g: g[0])


def _components_internal(model: "FermionGraphModel") -> List[List[int]]:
    """As `charge_components`, in the internal (possibly bandwidth-reordered) orbital order of the bond lists."""
    return connected_groups(int(model.n_orbitals), [b[:2] for b in (*model.hop_bonds, *model.pair_hopping_bonds)])


def _coupling_bonds(model: "FermionGraphModel", comps: Sequence[Sequence[int]]) -> List[Tuple[str, int, int, float]]:
    where = {o: c for c, orbs in enumerate(comps) for o in orbs}
    out: List[Tuple[str, int, int, float]] = []
    for kind, bonds in (("density", model.density_bonds), ("exchange", model.exchange_bonds)):
        for u, v, val in bonds:
            if where[int(u)] != where[int(v)]:
                out.append((kind, int(u), int(v), float(val)))
    return out


def components_are_decoupled(model: "FermionGraphModel") -> bool:
    """True if no density or exchange term couples different charge components."""
    return not _coupling_bonds(model, _components_internal(model))


def split_charge_components(model: "FermionGraphModel") -> List[Tuple[List[int], Dict[str, Any]]]:
    """
    One entry `(orbitals, constructor keyword arguments)` per charge component (`orbitals`: indices in
    the order the model was defined in, listed in the orbital order of the sub-model), for building the
    sub-model of that component with `FermionGraphModel(**kwargs, n_up=..., n_down=...)`
    (`n_elec=...` if spinless). Refuses if an interaction couples the components.
    """
    comps = _components_internal(model)
    coupling = _coupling_bonds(model, comps)
    if coupling:
        kind, u, v, val = coupling[0]
        raise ValueError(
            f"The charge components are coupled by {len(coupling)} interaction term(s) (e.g. {kind} bond "
            f"({u}, {v}) = {val:g}), so the Hamiltonian is not a sum over components. Their electron numbers are "
            "still conserved separately: solve the whole model in each distribution of interest."
        )
    out: List[Tuple[List[int], Dict[str, Any]]] = []
    to_orig = np.asarray(model.mps_to_orig, dtype=np.int64)
    for orbs in comps:
        loc = {o: i for i, o in enumerate(orbs)}
        kw: Dict[str, Any] = {
            "n_orbitals": len(orbs),
            "hoppings": [(loc[int(u)], loc[int(v)], tu, td) for u, v, tu, td in model.hop_bonds if int(u) in loc],
            "spinful": bool(model.spinful),
            "U": [float(model.U_onsite[o]) for o in orbs],
            "onsite_potentials": [float(model.onsite_potentials[o]) for o in orbs],
            "density_bonds": [(loc[int(u)], loc[int(v)], vv) for u, v, vv in model.density_bonds if int(u) in loc],
            "exchange_bonds": [(loc[int(u)], loc[int(v)], jv) for u, v, jv in model.exchange_bonds if int(u) in loc],
            "pair_hopping_bonds": [(loc[int(u)], loc[int(v)], pv) for u, v, pv in model.pair_hopping_bonds if int(u) in loc],
            "hz": float(model.hz),
            "site_positions": np.asarray(model.site_positions)[list(orbs)],
            "orbital_labels": [str(model.orbital_labels[o]) for o in orbs],
            "optimize_1d_ordering": False,
            "label": f"{model.label}:component",
        }
        out.append(([int(to_orig[o]) for o in orbs], kw))  # in the orbital order of the sub-model
    return out


def _single_orbital(kw: Dict[str, Any], n_up: int, n_down: int) -> Dict[str, Any]:
    """A component of one orbital (the constructor needs two): its four states are known."""
    eps, u, hz = float(kw["onsite_potentials"][0]), float(kw["U"][0]), float(kw["hz"])
    n = n_up + n_down
    e = eps * n + (u if (n_up == 1 and n_down == 1) else 0.0) - hz * 0.5 * (n_up - n_down)
    return {
        "energy": e,
        "orbital_occupancies": [float(n)],
        "orbital_spin_z": [0.5 * (n_up - n_down)],
        "orbital_double_occupancies": [1.0 if (n_up == 1 and n_down == 1) else 0.0],
        "energy_variance": 0.0,
        "backend": "single_orbital_exact",
    }


def _sector_list(m: int, share_up: float, share_dn: float, window: int | None) -> List[Tuple[int, int]]:
    if window is None:
        return [(a, b) for a in range(m + 1) for b in range(m + 1)]
    lo_u, hi_u = max(0, math.floor(share_up) - window), min(m, math.ceil(share_up) + window)
    lo_d, hi_d = max(0, math.floor(share_dn) - window), min(m, math.ceil(share_dn) + window)
    return [(a, b) for a in range(lo_u, hi_u + 1) for b in range(lo_d, hi_d + 1)]


def solve_charge_components(
    model: "FermionGraphModel",
    *,
    solver: str = "ed",
    window: int | None = 2,
    solver_kwargs: Dict[str, Any] | None = None,
    sector_solver: Callable[["FermionGraphModel"], Dict[str, Any]] | None = None,
    use_spin_symmetry: bool = True,
) -> Dict[str, Any]:
    """
    Ground state of a spinful model whose charge components are decoupled, at its total
    `(n_up, n_down)`: each component is solved in the sectors within `window` electrons (per spin) of
    its proportional share (`window=None`: all sectors), and the distribution of the lowest total
    energy is selected.

    `solver`: `"ed"` (`exact_sector_ed`) or any `run_camps` method name (`"camps"`, `"camps_u1"`,
    `"mps"`); `solver_kwargs` go to that call. `sector_solver(sub_model) -> result dict with "energy"`
    replaces both. Returns the total energy, the electron numbers per component, the orbital
    occupations in the order of `model`, the per-component results, and `second_best_gap`, the energy
    distance to the next distribution (a small value means the selection is fragile). If the selected
    distribution lies on the edge of the window, `at_window_edge` is true: widen the window.
    A connected model is solved as it is.

    `use_spin_symmetry`: without a field and with spin-independent hoppings, the two spin directions are
    equivalent and the lowest state of a component with `N` electrons has a member with
    `|N_up - N_down| <= 1`. For a total `|n_up - n_down| <= 1` only those sectors are then solved (one
    per `N`, its mirror image taken over), about half as many; the result is the same. `sectors_solved`
    counts the solver calls.
    """
    from .lattice_graph import FermionGraphModel

    if not model.spinful:
        raise ValueError("solve_charge_components handles spinful models (fixed n_up, n_down).")
    kw_s = dict(solver_kwargs or {})
    name = str(solver).strip().lower()

    def run(sub: "FermionGraphModel") -> Dict[str, Any]:
        if sector_solver is not None:
            return dict(sector_solver(sub))
        if name in ("ed", "exact", "exact_sector_ed"):
            return dict(sub.exact_sector_ed(**{"compute_gap": False, **kw_s}))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ChargeComponentWarning)
            return dict(sub.run_camps(**{"method": name, **kw_s}))

    parts = split_charge_components(model)
    n_tot = int(model.n_orbitals)
    spin_symmetric = (
        bool(use_spin_symmetry)
        and abs(float(model.hz)) <= 1.0e-15
        and all(abs(complex(tu) - complex(td)) <= 1.0e-15 for _u, _v, tu, td in model.hop_bonds)
        and abs(int(model.n_up) - int(model.n_down)) <= 1
    )
    n_solved = 0

    def mirrored(res: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(res)
        if out.get("orbital_spin_z") is not None:
            out["orbital_spin_z"] = (-np.asarray(out["orbital_spin_z"], dtype=np.float64)).tolist()
        out["mirrored_from_spin_reversed_sector"] = True
        return out

    tables: List[Dict[Tuple[int, int], Dict[str, Any]]] = []
    for orbs, kw in parts:
        m = len(orbs)
        share_u = model.n_up * m / n_tot
        share_d = model.n_down * m / n_tot
        secs = _sector_list(m, share_u, share_d, window)
        if len(parts) == 1:
            secs = [(int(model.n_up), int(model.n_down))]
        if spin_symmetric and len(parts) > 1:
            totals = sorted({a + b for a, b in secs})
            secs = [((n + 1) // 2, n // 2) for n in totals if (n + 1) // 2 <= m]
        tab: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for nu, nd in secs:
            if m == 1:
                tab[(nu, nd)] = _single_orbital(kw, nu, nd)
            else:
                tab[(nu, nd)] = run(FermionGraphModel(**kw, n_up=nu, n_down=nd))
                n_solved += 1
            if spin_symmetric and len(parts) > 1 and nu != nd:
                tab[(nd, nu)] = mirrored(tab[(nu, nd)])
        tables.append(tab)

    # dynamic programme over the components: the two lowest energies (distinct distributions) per partial (N_up, N_down)
    Entry = Tuple[float, Tuple[Tuple[int, int], ...]]
    best2: Dict[Tuple[int, int], List[Entry]] = {(0, 0): [(0.0, ())]}
    for tab in tables:
        nxt: Dict[Tuple[int, int], List[Entry]] = {}
        for (au, ad), entries in best2.items():
            for (nu, nd), res in tab.items():
                key = (au + nu, ad + nd)
                if key[0] > model.n_up or key[1] > model.n_down:
                    continue
                for e0, path in entries:
                    nxt.setdefault(key, []).append((e0 + float(res["energy"]), path + ((nu, nd),)))
        best2 = {key: sorted(lst, key=lambda t: t[0])[:2] for key, lst in nxt.items()}
    target = (int(model.n_up), int(model.n_down))
    if target not in best2:
        raise ValueError("No distribution of the electrons within the window reaches the total (n_up, n_down); widen `window`.")
    e_tot, path = best2[target][0]
    occ = np.zeros(n_tot)
    dbl = np.zeros(n_tot)
    comp_out: List[Dict[str, Any]] = []
    at_edge = False
    for (orbs, _kw), tab, (nu, nd) in zip(parts, tables, path):
        res = tab[(nu, nd)]
        occ[list(orbs)] = np.asarray(res.get("orbital_occupancies", np.full(len(orbs), np.nan)), dtype=np.float64)
        dbl[list(orbs)] = np.asarray(res.get("orbital_double_occupancies", np.full(len(orbs), np.nan)), dtype=np.float64)
        us = sorted({k[0] for k in tab})
        ds = sorted({k[1] for k in tab})
        m = len(orbs)
        if len(parts) > 1 and ((nu == us[0] and nu > 0) or (nu == us[-1] and nu < m) or (nd == ds[0] and nd > 0) or (nd == ds[-1] and nd < m)):
            at_edge = True
        comp_out.append({"orbitals": list(orbs), "n_up": int(nu), "n_down": int(nd), "energy": float(res["energy"]), "result": res,
                         "sector_energies": {f"{a},{b}": float(r["energy"]) for (a, b), r in sorted(tab.items())}})
    gap = (best2[target][1][0] - e_tot) if len(best2[target]) > 1 else math.inf
    return {
        "energy": float(e_tot),
        "n_components": len(parts),
        "components": comp_out,
        "component_electron_numbers": [c["n_up"] + c["n_down"] for c in comp_out],
        "orbital_occupancies": occ.tolist(),
        "orbital_double_occupancies": dbl.tolist(),
        "second_best_gap": float(gap),
        "at_window_edge": bool(at_edge),
        "sectors_solved": int(n_solved),
        "spin_symmetry_used": bool(spin_symmetric and len(parts) > 1),
        "solver": "custom" if sector_solver is not None else name,
    }


def annotate_result(model: "FermionGraphModel", result: Dict[str, Any], *, fixed_distribution: bool) -> Dict[str, Any]:
    """
    Adds the charge components and their electron numbers to a solver result. For a solver that keeps
    the distribution of its starting state (`fixed_distribution=True`) and a model with several
    components, it also warns and names the remedy.
    """
    comps = charge_components(model)
    if len(comps) < 2:
        return result
    internal = _components_internal(model)
    occ = result.get("orbital_occupancies")
    nums = None if occ is None else [float(np.sum(np.asarray(occ, dtype=np.float64)[list(c)])) for c in comps]
    result["charge_components"] = [list(c) for c in comps]
    result["component_electron_numbers"] = nums
    if fixed_distribution:
        decoupled = not _coupling_bonds(model, internal)
        msg = (
            f"The model has {len(comps)} groups of orbitals that no hopping connects, so the electron number of each group is "
            "conserved. This solver keeps the distribution of its starting state"
            + (f" ({[round(x, 3) for x in nums]})" if nums is not None else "")
            + " and returns the lowest state of that distribution only, which need not be the ground state. "
            + ("Use `solve_charge_components` (each group solved separately, lowest distribution selected)."
               if decoupled else "Compare the distributions of interest explicitly; an interaction couples the groups, so they cannot be solved separately.")
        )
        result["charge_component_warning"] = msg
        warnings.warn(msg, ChargeComponentWarning, stacklevel=3)
    return result
