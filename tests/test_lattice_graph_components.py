"""Charge-conserving components of a fermion graph model."""

import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise import lattice_graph_components as lc


def _two_blocks(n_up=2, n_down=2, v_between=0.0):
    """A Hubbard dimer (orbitals 0, 1) and a three-site chain (2, 3, 4) with different levels; no hopping between them."""
    return eq.FermionGraphModel(
        5,
        [(0, 1, 1.0), (2, 3, 0.7), (3, 4, 0.7)],
        U=[4.0, 4.0, 2.0, 2.0, 2.0],
        onsite_potentials=[-0.8, -0.8, 0.3, 0.1, 0.3],
        density_bonds=[(1, 2, v_between)] if v_between else [],
        n_up=n_up,
        n_down=n_down,
    )


class TestChargeComponents(unittest.TestCase):
    def test_components_follow_hoppings_and_pair_hoppings_only(self):
        self.assertEqual(_two_blocks().charge_components(), [[0, 1], [2, 3, 4]])
        connected = eq.FermionGraphModel(4, [(0, 1, 1.0), (1, 2, 0.2), (2, 3, 1.0)], U=2.0, n_up=2, n_down=2)
        self.assertEqual(connected.charge_components(), [[0, 1, 2, 3]])
        # an interaction does not move electrons; a pair hopping does
        self.assertEqual(_two_blocks(v_between=0.5).charge_components(), [[0, 1], [2, 3, 4]])
        paired = eq.FermionGraphModel(4, [(0, 1, 1.0), (2, 3, 1.0)], U=2.0, pair_hopping_bonds=[(1, 2, 0.3)], n_up=2, n_down=2)
        self.assertEqual(paired.charge_components(), [[0, 1, 2, 3]])
        self.assertTrue(lc.components_are_decoupled(_two_blocks()))
        self.assertFalse(lc.components_are_decoupled(_two_blocks(v_between=0.5)))

    def test_separate_solution_equals_the_exact_ground_state(self):
        for n_up, n_down in ((2, 2), (3, 2), (1, 1), (4, 3)):
            model = _two_blocks(n_up, n_down)
            ed = model.exact_sector_ed(compute_gap=False)
            split = model.solve_charge_components(window=None)
            self.assertAlmostEqual(split["energy"], ed["energy"], places=9, msg=(n_up, n_down))
            self.assertEqual(split["n_components"], 2)
            self.assertEqual(sum(split["component_electron_numbers"]), n_up + n_down)
            if split["second_best_gap"] > 1e-6:  # a unique distribution: the same state
                self.assertLess(float(np.max(np.abs(np.array(split["orbital_occupancies"]) - np.array(ed["orbital_occupancies"])))), 1e-7)
                self.assertLess(float(np.max(np.abs(np.array(split["component_electron_numbers"]) - np.array(ed["component_electron_numbers"])))), 1e-7)
            self.assertGreaterEqual(split["second_best_gap"], -1e-12)

    def test_window_and_its_edge_flag(self):
        model = _two_blocks(2, 2)
        full = model.solve_charge_components(window=None)
        near = model.solve_charge_components(window=2)
        self.assertAlmostEqual(near["energy"], full["energy"], places=9)
        # the dimer level is much lower: its share (0.8 per spin) is exceeded, a window of 0 cannot contain the answer
        tight = model.solve_charge_components(window=0)
        self.assertTrue(tight["at_window_edge"] or abs(tight["energy"] - full["energy"]) < 1e-9)
        self.assertGreaterEqual(tight["energy"], full["energy"] - 1e-9)

    def test_fixed_distribution_solver_warns_and_reports_the_distribution(self):
        model = _two_blocks(2, 2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = model.run_camps(method="mps", chi_max=16, n_sweeps=4, n_trials=1)
        self.assertTrue(any(issubclass(w.category, lc.ChargeComponentWarning) for w in caught))
        self.assertIn("solve_charge_components", res["charge_component_warning"])
        self.assertEqual(res["charge_components"], [[0, 1], [2, 3, 4]])
        nums = res["component_electron_numbers"]  # None if the backend does not return orbital occupations
        if nums is not None:
            self.assertAlmostEqual(sum(nums), 4.0, places=5)
            # the solver stays in one distribution: integer electron numbers per component
            self.assertLess(max(abs(x - round(x)) for x in nums), 1e-4)
        # ... and its energy is not below the minimum over the distributions
        self.assertGreaterEqual(res["energy"], model.solve_charge_components(window=None)["energy"] - 1e-6)
        # a connected model is not annotated and does not warn
        connected = eq.FermionGraphModel(4, [(0, 1, 1.0), (1, 2, 0.2), (2, 3, 1.0)], U=2.0, n_up=2, n_down=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_c = connected.run_camps(method="mps", chi_max=16, n_sweeps=2, n_trials=1)
        self.assertFalse(any(issubclass(w.category, lc.ChargeComponentWarning) for w in caught))
        self.assertNotIn("charge_components", res_c)

    def test_reordered_models_report_components_in_the_order_of_the_results(self):
        # interleaved definition: the dimer is (0, 3), the chain (1, 2, 4); bandwidth reordering changes the internal order
        kw = dict(U=[4.0, 2.0, 2.0, 4.0, 2.0], onsite_potentials=[-0.8, 0.3, 0.1, -0.8, 0.3], n_up=2, n_down=2)
        hops = [(0, 3, 1.0), (1, 2, 0.7), (2, 4, 0.7)]
        ref = eq.FermionGraphModel(5, hops, optimize_1d_ordering=False, **kw)
        for reorder in (False, True):
            model = eq.FermionGraphModel(5, hops, optimize_1d_ordering=reorder, **kw)
            self.assertEqual(model.charge_components(), [[0, 3], [1, 2, 4]])
            ed = model.exact_sector_ed(compute_gap=False)
            split = model.solve_charge_components(window=None)
            self.assertAlmostEqual(split["energy"], ed["energy"], places=9)
            self.assertAlmostEqual(ed["energy"], ref.exact_sector_ed(compute_gap=False)["energy"], places=9)
            self.assertLess(float(np.max(np.abs(np.array(split["orbital_occupancies"]) - np.array(ed["orbital_occupancies"])))), 1e-7)
            nums = ed["component_electron_numbers"]
            self.assertLess(max(abs(x - round(x)) for x in nums), 1e-7)
            self.assertEqual([int(round(x)) for x in nums], split["component_electron_numbers"])

    def test_spin_symmetry_halves_the_sectors_without_changing_the_result(self):
        for n_up, n_down in ((2, 2), (3, 2), (2, 3), (1, 1)):
            model = _two_blocks(n_up, n_down)
            full = model.solve_charge_components(window=None, use_spin_symmetry=False)
            fast = model.solve_charge_components(window=None)
            self.assertTrue(fast["spin_symmetry_used"])
            self.assertFalse(full["spin_symmetry_used"])
            self.assertAlmostEqual(fast["energy"], full["energy"], places=10, msg=(n_up, n_down))
            self.assertAlmostEqual(fast["energy"], model.exact_sector_ed(compute_gap=False)["energy"], places=9)
            self.assertEqual(sum(fast["component_electron_numbers"]), n_up + n_down)
            self.assertLess(fast["sectors_solved"], 0.6 * full["sectors_solved"])
        # not used where it does not hold: a field, spin-dependent hopping, or a larger total S_z
        with_field = eq.FermionGraphModel(5, [(0, 1, 1.0), (2, 3, 0.7), (3, 4, 0.7)], U=3.0, onsite_potentials=[-0.8, -0.8, 0.3, 0.1, 0.3], hz=0.4, n_up=2, n_down=2)
        res = with_field.solve_charge_components(window=None)
        self.assertFalse(res["spin_symmetry_used"])
        self.assertAlmostEqual(res["energy"], with_field.exact_sector_ed(compute_gap=False)["energy"], places=9)
        spin_dep = eq.FermionGraphModel(5, [(0, 1, 1.0, 0.6), (2, 3, 0.7), (3, 4, 0.7)], U=3.0, onsite_potentials=[-0.8, -0.8, 0.3, 0.1, 0.3], n_up=2, n_down=2)
        res = spin_dep.solve_charge_components(window=None)
        self.assertFalse(res["spin_symmetry_used"])
        self.assertAlmostEqual(res["energy"], spin_dep.exact_sector_ed(compute_gap=False)["energy"], places=9)
        polarized = _two_blocks(4, 1)
        res = polarized.solve_charge_components(window=None)
        self.assertFalse(res["spin_symmetry_used"])
        self.assertAlmostEqual(res["energy"], polarized.exact_sector_ed(compute_gap=False)["energy"], places=9)

    def test_symmetry_discovery_reports_the_components(self):
        from equipoise import symmetry as sy

        rep = sy.discover_symmetries(_two_blocks(2, 2))
        self.assertEqual(rep.charge_components, [[0, 1], [2, 3, 4]])
        self.assertIn("ComponentCharges(U(1)^2)", rep.summary_tags)
        self.assertEqual(rep.to_dict()["charge_components"], [[0, 1], [2, 3, 4]])
        self.assertTrue(any("solve_charge_components" in n for n in rep.notes))
        coupled = sy.discover_symmetries(_two_blocks(2, 2, v_between=0.5))
        self.assertEqual(coupled.charge_components, [[0, 1], [2, 3, 4]])
        self.assertTrue(any("cannot be solved separately" in n for n in coupled.notes))
        connected = eq.FermionGraphModel(4, [(0, 1, 1.0), (1, 2, 0.2), (2, 3, 1.0)], U=2.0, n_up=2, n_down=2)
        rep_c = sy.discover_symmetries(connected)
        self.assertEqual(rep_c.charge_components, [])
        self.assertFalse(any("ComponentCharges" in t for t in rep_c.summary_tags))

    def test_coupled_components_are_refused_and_single_orbitals_are_handled(self):
        with self.assertRaises(ValueError) as ctx:
            _two_blocks(v_between=0.5).solve_charge_components()
        self.assertIn("conserved separately", str(ctx.exception))
        # an isolated orbital next to a dimer
        model = eq.FermionGraphModel(3, [(0, 1, 1.0)], U=[3.0, 3.0, 1.5], onsite_potentials=[0.0, 0.0, -0.4], n_up=2, n_down=1)
        self.assertEqual(model.charge_components(), [[0, 1], [2]])
        self.assertAlmostEqual(model.solve_charge_components(window=None)["energy"], model.exact_sector_ed(compute_gap=False)["energy"], places=9)


if __name__ == "__main__":
    unittest.main()
