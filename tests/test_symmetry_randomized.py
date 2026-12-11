# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Randomized cross-validation of `equipoise.symmetry` against the unreduced full-Hilbert-space solvers.

Each case draws a small spin-1/2 cluster (lattice, shape, boundary conditions, exchange anisotropy,
DM vector, field, g tensor, vacancy, pinning field) and requires
`verify_symmetry_reduction_against_unreduced` to agree within rounding on the spectrum, thermodynamics,
Kubo susceptibility tensor, `S(q, omega)` and `1/T_1`.

By default only a short smoke run on clusters of at most 6 sites is executed. The full run is opt-in:

    EQUIPOISE_FUZZ_SYMMETRY=200 python -m unittest tests.test_symmetry_randomized -v

- `EQUIPOISE_FUZZ_SYMMETRY`: number of random cases (clusters of up to 10 sites; roughly 1-20 s each).
  Use 200 or more: the +-k folding bugs fixed in `build_irrep_decomposition` were exposed by only
  about 1.5 % of the generated cases (periodic clusters with an odd-length axis plus DM or a field).
- `EQUIPOISE_FUZZ_SEED`: base seed (default 1). A failing case prints its seed and index for replay.
"""

from __future__ import annotations

import os
import unittest
from typing import Any, Dict, List, Tuple

import numpy as np

import equipoise as eq

_SQRT3 = 3.0 ** 0.5

# name -> (bravais vectors, sublattice positions, nearest-neighbour bonds, further bonds, shapes)
_LATTICES: Dict[str, Dict[str, Any]] = {
    "chain": dict(
        a=[[1.0, 0.0, 0.0]],
        sub=[[0.0, 0.0, 0.0]],
        nn=[(0, 0, (1,))],
        nnn=[(0, 0, (2,))],
        shapes=[(5,), (6,), (7,), (8,), (9,), (10,)],
    ),
    "chain_2sub": dict(
        a=[[2.0, 0.0, 0.0]],
        sub=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        nn=[(0, 1, (0,)), (1, 0, (1,))],
        nnn=[(0, 0, (1,)), (1, 1, (1,))],
        shapes=[(3,), (4,), (5,)],
    ),
    "ladder": dict(
        a=[[1.0, 0.0, 0.0]],
        sub=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        nn=[(0, 0, (1,)), (1, 1, (1,)), (0, 1, (0,))],
        nnn=[(0, 1, (1,))],
        shapes=[(3,), (4,)],
    ),
    "square": dict(
        a=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        sub=[[0.0, 0.0, 0.0]],
        nn=[(0, 0, (1, 0)), (0, 0, (0, 1))],
        nnn=[(0, 0, (1, 1)), (0, 0, (1, -1))],
        shapes=[(2, 3), (3, 2), (2, 4), (3, 3)],
    ),
    "triangular": dict(
        a=[[1.0, 0.0, 0.0], [0.5, _SQRT3 / 2.0, 0.0]],
        sub=[[0.0, 0.0, 0.0]],
        nn=[(0, 0, (1, 0)), (0, 0, (0, 1)), (0, 0, (1, -1))],
        nnn=[],
        shapes=[(2, 3), (2, 4), (3, 3)],
    ),
    "honeycomb": dict(
        a=[[_SQRT3, 0.0, 0.0], [_SQRT3 / 2.0, 1.5, 0.0]],
        sub=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        nn=[(0, 1, (0, 0)), (0, 1, (-1, 0)), (0, 1, (0, -1))],
        nnn=[],
        shapes=[(2, 1), (3, 1), (2, 2)],
    ),
    "kagome": dict(
        a=[[2.0, 0.0, 0.0], [1.0, _SQRT3, 0.0]],
        sub=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, _SQRT3 / 2.0, 0.0]],
        nn=[(0, 1, (0, 0)), (1, 2, (0, 0)), (2, 0, (0, 0)), (1, 0, (1, 0)), (2, 1, (-1, 1)), (0, 2, (0, -1))],
        nnn=[],
        shapes=[(1, 2), (2, 1), (1, 3)],
    ),
}

# Symmetric models are over-weighted: that is where +-k / +-M folding, little groups and the
# Wigner-Eckart path are exercised. "symmetric" / "generic" are random 3x3 tensors.
_KINDS = ("su2", "xxz", "xxz", "xxz_dm", "xxz_dm", "xxz_dm", "xyz", "xyz_dm", "symmetric", "generic")


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _dm_matrix(d: Tuple[float, float, float]) -> np.ndarray:
    """Antisymmetric exchange `D . (S_i x S_j)` as a 3x3 tensor."""
    return np.array([[0.0, d[2], -d[1]], [-d[2], 0.0, d[0]], [d[1], -d[0], 0.0]])


def _random_exchange(kind: str, rng: np.random.Generator, frame: np.ndarray) -> np.ndarray:
    """3x3 exchange tensor; the third column of `frame` is the would-be U(1) axis."""
    if kind == "su2":
        return float(rng.uniform(0.3, 1.5) * rng.choice([-1.0, 1.0])) * np.eye(3)
    if kind == "symmetric":
        a = rng.normal(size=(3, 3))
        return 0.5 * (a + a.T)
    if kind == "generic":
        return rng.normal(size=(3, 3))
    if kind in ("xxz", "xxz_dm"):
        m = float(rng.uniform(0.5, 1.5)) * np.diag([1.0, 1.0, float(rng.uniform(-2.0, 2.0))])
    else:
        m = np.diag(rng.uniform(-1.5, 1.5, size=3))
    if kind.endswith("_dm"):
        m = m + _dm_matrix((0.0, 0.0, float(rng.uniform(0.1, 0.6))))
    return frame @ m @ frame.T


def _draw_case(rng: np.random.Generator, max_sites: int) -> Tuple[str, Dict[str, Any]]:
    while True:
        lat_name = str(rng.choice(list(_LATTICES)))
        lat = _LATTICES[lat_name]
        shapes = [s for s in lat["shapes"] if len(lat["sub"]) * int(np.prod(s)) <= max_sites]
        if shapes:
            break
    shape = tuple(int(x) for x in shapes[int(rng.integers(len(shapes)))])
    n_sites = len(lat["sub"]) * int(np.prod(shape))

    kind = str(rng.choice(_KINDS))
    tilted = bool(rng.integers(2))
    frame = _random_rotation(rng) if tilted else np.eye(3)
    bond_mode = str(rng.choice(["uniform", "uniform", "scaled", "permuted"]))
    staggered = bool(rng.integers(3) == 0)

    base = _random_exchange(kind, rng, frame)
    bonds: List[Tuple[int, int, Tuple[int, ...], np.ndarray]] = []
    for ib, (u, v, dr) in enumerate(lat["nn"]):
        j = base
        if bond_mode == "scaled":
            j = base * float(rng.uniform(0.5, 1.5))
        elif bond_mode == "permuted" and kind in ("xyz", "xyz_dm", "symmetric", "generic"):
            p = np.eye(3)[:, np.roll(np.arange(3), ib % 3)]  # Kitaev-like bond-dependent axes
            j = p @ base @ p.T
        if staggered and ib % 2 == 1:
            j = j.T  # flips the DM vector on alternate bonds
        bonds.append((int(u), int(v), tuple(int(x) for x in dr), j))
    if lat["nnn"] and rng.integers(3) == 0:
        j2 = 0.4 * _random_exchange("symmetric" if kind == "generic" else kind, rng, frame)
        for u, v, dr in lat["nnn"]:
            bonds.append((int(u), int(v), tuple(int(x) for x in dr), j2))

    field_mode = str(rng.choice(["none", "none", "axis", "axis", "perp", "generic"]))
    if field_mode == "axis":
        b_field = frame[:, 2] * float(rng.uniform(0.2, 1.5))
    elif field_mode == "perp":
        b_field = frame[:, 0] * float(rng.uniform(0.2, 1.5))
    elif field_mode == "generic":
        b_field = 0.6 * rng.normal(size=3)
    else:
        b_field = np.zeros(3)

    bc = tuple(str(rng.choice(["periodic", "periodic", "periodic", "open"])) for _ in shape)

    g_mode = str(rng.choice(["default", "default", "uniaxial", "uniaxial_tilted", "generic"]))
    g_tensor = None
    if g_mode != "default":
        g0 = np.diag([float(rng.uniform(1.5, 2.5))] * 2 + [float(rng.uniform(1.0, 4.0))])
        if g_mode == "uniaxial":
            g_tensor = g0
        elif g_mode == "uniaxial_tilted":
            g_tensor = frame @ g0 @ frame.T
        else:
            g_tensor = g0 + 0.3 * rng.normal(size=(3, 3))
    vacancy = (int(rng.integers(n_sites)),) if rng.integers(5) == 0 else ()
    pinning = float(rng.uniform(0.2, 0.8)) if rng.integers(6) == 0 else 0.0
    optimize = bool(rng.integers(2))

    desc = (
        f"{lat_name}{shape} bc={bc} kind={kind} tilted={int(tilted)} bonds={bond_mode} "
        f"staggered={int(staggered)} n_bonds={len(bonds)} field={field_mode} g={g_mode} "
        f"vacancy={vacancy} pinning={pinning:.2f} optimize_1d={int(optimize)}"
    )
    kwargs: Dict[str, Any] = dict(
        bravais_vectors=lat["a"],
        sublattice_positions=lat["sub"],
        unit_cell_bonds=bonds,
        shape=shape,
        bc=bc,
        B_field=tuple(float(x) for x in b_field),
        g_tensor=g_tensor,
        vacancy_sites=vacancy,
        pinning_field=pinning,
        optimize_1d_ordering=optimize,
        label="randomized_symmetry_check",
    )
    return desc, kwargs


class TestRandomizedSymmetryReduction(unittest.TestCase):
    def _run_cases(self, seed: int, n_cases: int, max_sites: int) -> None:
        rng = np.random.default_rng(seed)
        for idx in range(n_cases):
            desc, kwargs = _draw_case(rng, max_sites)
            with self.subTest(seed=seed, case=idx, model=desc):
                graph = eq.CrystalSpinGraph.from_unit_cell(**kwargs)
                ver = eq.verify_symmetry_reduction_against_unreduced(
                    graph.to_spec(),
                    temperatures_K=(3.0, 15.0),
                    t_max_meV_inv=2.0,
                    dt_meV_inv=0.2,
                    eta_broadening_meV=0.45,
                )
                dyn = ver["dynamics_comparison"]
                self.assertIsNotNone(dyn, ver.get("dynamics_skipped_reason"))
                residuals = {
                    "symmetry": ver["discovery"].get("continuous_spin_symmetry"),
                    "num_blocks": ver["certificate"].get("num_blocks"),
                    "spectral_meV": ver["spectral_residual_meV"],
                    "internal_energy_meV": ver["internal_energy_residual_meV"],
                    "specific_heat": ver["specific_heat_residual_J_mol_K"],
                    "chi_tensor": ver["kubo_chi_tensor_residual_emu_mol"],
                    "sqw": dyn["sqw_tensor_max_abs_diff"],
                    "inv_t1_rel": dyn["nmr_inv_t1_max_rel_diff_same_broadening"],
                }
                self.assertTrue(ver["certificate"]["dimension_sum_verified"], residuals)
                self.assertTrue(ver["all_exact_within_rounding"], residuals)

    def test_smoke_small_clusters(self) -> None:
        self._run_cases(seed=20260101, n_cases=12, max_sites=6)

    @unittest.skipUnless(
        os.environ.get("EQUIPOISE_FUZZ_SYMMETRY"),
        "opt-in: set EQUIPOISE_FUZZ_SYMMETRY=<number of cases> to run the full randomized check",
    )
    def test_full_randomized_check(self) -> None:
        n_cases = int(os.environ["EQUIPOISE_FUZZ_SYMMETRY"])
        seed = int(os.environ.get("EQUIPOISE_FUZZ_SEED", "1"))
        self._run_cases(seed=seed, n_cases=n_cases, max_sites=10)


if __name__ == "__main__":
    unittest.main()
