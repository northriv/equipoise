# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP47 Regression Tests
=====================
Covers WP47 remediations (`V26-1` and `V26-2`) in `SpinModelSpec`:
  - `V26-1`: Setting any optional parameter to `None` via constructor, `dataclasses.replace`,
    `with_param`, or emptying a saved `t-J` ladder dict entry restores the exact model that
    was never given that parameter (including copied fields `D -> D_aniso`, `beta -> beta_bq`,
    `boundary -> bc_x/bc_y`, `hx/hz -> B_cubic`, `two_sz -> sz_target`, and `explicit_*` markers)
  - `V26-2`: Non-sector spin-1/2 / bosonic / spinless-fermion models reject nonzero `sz_target`
    or `two_sz` with `ValueError` and warn on explicit zero-sector requests in a field or `two_sz=0`
    while remaining silent on legacy / round-tripped default dicts
"""

from __future__ import annotations

import dataclasses
import json
import unittest
import warnings

import equipoise as eq


class TestWP47AuditRegressions(unittest.TestCase):
    def test_v26_1_none_restores_never_given_across_routes(self) -> None:
        # definition (V26-1): emptying a parameter via replace(m, name=None) or m.with_param(name, None)
        # gives the exact ground-state energy of a model that was never given that parameter.
        op = dict(bc_x="open", bc_y="open")
        ladder = dict(family="tj_lattice", l1=2, l2=2, bc_y="open", n_holes=1)
        cases = (
            (dict(family="spin1_haldane_chain", n_sites=4), "two_sz", 2),
            (dict(family="hubbard_1d", n_sites=4), "two_sz", 2),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "hz", 2.4),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "hx", 1.8),
            (dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0), "Jz", 1.4),
            (dict(family="spin1_haldane_chain", n_sites=4), "D", 0.4),
            (dict(family="spin1_haldane_chain", n_sites=4), "beta", 0.3),
            (dict(family="spin1_haldane_chain", n_sites=4), "D_aniso", 0.4),
            (dict(family="kitaev_heisenberg", l1=2, l2=2, J=0.4), "boundary", "torus"),
            (dict(family="kitaev_heisenberg", l1=2, l2=2, J=0.4), "K", 0.6),
            (dict(family="kitaev_heisenberg", l1=2, l2=2, J=0.4), "Kx", 0.3),
            (dict(family="shastry_sutherland_2d", l1=1, l2=2, **op), "J_prime", 1.3),
            (dict(family="shastry_sutherland_2d", l1=1, l2=2, **op), "Jz_inter", 1.3),
            (dict(family="hubbard_1d", n_sites=4), "U", 2.0),
            (dict(family="hubbard_1d", n_sites=4), "n_elec", 2),
            (ladder, "J", 0.9),
            (ladder, "U", 6.0),
            (ladder, "t_perp", 0.3),
            (dict(ladder, t_perp=0.6), "J_perp", 0.9),
            (dict(ladder, t_perp=0.6), "V_perp", 0.9),
        )

        def _energy(m: eq.SpinModelSpec) -> float:
            return float(eq.run_experiment(m, solver="ed", compute_gap=False)["observables"]["energy"])

        for given, name, value in cases:
            never, with_value = eq.SpinModelSpec(**given), eq.SpinModelSpec(**given, **{name: value})
            e_never, e_value = _energy(never), _energy(with_value)
            self.assertGreater(abs(e_never - e_value), 1.0e-3, msg=name)  # definition: parameter changes energy
            starts = {
                "built": with_value,
                "loaded": eq.SpinModelSpec.from_dict(json.loads(json.dumps(with_value.to_dict()))),
                "replace": dataclasses.replace(never, **{name: value}),
            }
            if not isinstance(value, str):
                starts["with_param"] = never.with_param(name, value)
            self.assertLess(abs(_energy(eq.SpinModelSpec(**given, **{name: None})) - e_never), 1.0e-9, msg=name)
            for how, m in starts.items():
                with self.subTest(name=name, start=how):
                    if getattr(m, name) is not None:  # otherwise value lives under its canonical alias
                        self.assertLess(abs(_energy(dataclasses.replace(m, **{name: None})) - e_never), 1.0e-9)
                    if name not in ("hz", "hx", "boundary"):  # refused by with_param
                        self.assertLess(abs(_energy(m.with_param(name, None)) - e_never), 1.0e-9)

    def test_v26_1_emptied_entry_of_saved_tj_ladder(self) -> None:
        # definition (V26-1): None entry in a saved t-J ladder dict means "not given"
        base = dict(family="tj_lattice", l1=2, l2=2, bc_y="open", n_holes=1)
        for name, given, value in (
            ("U", {}, 6.0),
            ("t_perp", {}, 0.3),
            ("J_perp", {"t_perp": 0.6}, 0.9),
            ("V_perp", {"t_perp": 0.6}, 0.9),
        ):
            with self.subTest(name=name):
                saved = json.loads(json.dumps(eq.SpinModelSpec(**base, **given, **{name: value}).to_dict()))
                e_none, e_never, e_value = (
                    float(eq.run_experiment(m, solver="ed", compute_gap=False)["observables"]["energy"])
                    for m in (
                        eq.SpinModelSpec.from_dict({**saved, name: None}),
                        eq.SpinModelSpec(**base, **given),
                        eq.SpinModelSpec.from_dict(saved),
                    )
                )
                self.assertLess(abs(e_none - e_never), 1.0e-9)
                self.assertGreater(abs(e_value - e_never), 1.0e-3)  # definition: entry changes energy

    def test_v26_2_sector_request_on_spin_half_and_non_sector_models(self) -> None:
        # definition (V26-2): solvers of spin-1/2 lattices return the lowest state across all S^z sectors;
        # nonzero sz_target/two_sz must raise ValueError, explicit zero in a field or two_sz=0 must warn,
        # and round-tripped default dicts must not warn.
        base = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0)
        for extra in ({"sz_target": 1}, {"two_sz": 2}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "sz_target"):
                eq.SpinModelSpec(**base, **extra)
        with self.assertWarnsRegex(UserWarning, "sz_target"):
            eq.SpinModelSpec(**base, sz_target=0, hz=3.0)
        with self.assertWarnsRegex(UserWarning, "sz_target"):
            eq.SpinModelSpec(**base, two_sz=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # definition: saved default is not a sector request
            eq.SpinModelSpec.from_dict(json.loads(json.dumps(eq.SpinModelSpec(**base, hz=3.0).to_dict())))


if __name__ == "__main__":
    unittest.main()
