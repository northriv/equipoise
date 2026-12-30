# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests of WP59 (docs/audits/AUDIT_HANDOFF_WP59.md): inputs, displayed Hamiltonian and sector warnings say what the solvers do."""

import contextlib
import dataclasses
import io
import json
import pathlib
import re
import tempfile
import unittest
import warnings
from functools import reduce

import numpy as np

from equipoise.cli import main as cli_main
from equipoise.lab import SpinModelSpec, compare_solvers, run_experiment, scan_parameter
from equipoise.mcp_server import EquipoiseMcpDispatcher
from equipoise.verification import assert_falsifiable, within

SMALL = {
    "hubbard_1d": dict(n_sites=4),
    "hubbard_2d": dict(l1=2, l2=2),
    "multilayer_hubbard_2d": dict(l1=2, l2=2, n_layers=2, n_elec=2, two_sz=0),
    "tj_lattice": dict(l1=2, l2=2),
    "tv_chain_1d": dict(n_sites=5),
    "bose_hubbard_1d": dict(n_sites=3),
    "anderson_impurity_1d": dict(n_sites=3),
    "kondo_lattice_1d": dict(n_sites=2),
    "periodic_anderson_1d": dict(n_sites=2),
    "heisenberg_xyz_chain": dict(n_sites=5, J=1.0),
    "spin1_haldane_chain": dict(n_sites=3, J=1.0),
    "triangular_2d": dict(l1=3, l2=2, J=1.0),
    "kagome_2d": dict(l1=2, l2=1, J=1.0),
    "shastry_sutherland_2d": dict(l1=2, l2=1, J=1.0),
    "kitaev_honeycomb": dict(l1=2, l2=2, K=1.0),
    "kitaev_heisenberg": dict(l1=2, l2=2, K=-1.0, J=0.3),
    "jkgamma_j3": dict(l1=2, l2=2, K=-1.0, J=0.3),
    "toric_code_2d": dict(l1=2, l2=2),
}
# Inputs that are no couplings of a Hamiltonian by themselves: aliases (named in a warning by their main name), g factors
# (they act with a field), broadenings, the chemical potential at fixed particle number, factors of terms that are off.
NO_COUPLING = {
    "g_ab", "g_c", "mu_b", "beta", "D", "spectral_eta", "eta", "mu", "J_dimer", "Jz_dimer", "J_inter", "Jz_inter",
    "alpha_nn", "three_site_scale", "U_parent", "delta_eps_inner",
}  # fmt: skip
FERMIONS = {
    "hubbard_1d": dict(n_sites=4),
    "hubbard_2d": dict(l1=2, l2=2),
    "multilayer_hubbard_2d": dict(l1=2, l2=1, n_layers=2),
    "anderson_impurity_1d": dict(n_sites=4),
    "kondo_lattice_1d": dict(n_sites=2),
    "periodic_anderson_1d": dict(n_sites=2),
    "tj_lattice": dict(l1=2, l2=2),
}


def _spec(**kwargs):
    """The spec and the text of its unused-input warnings."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        spec = SpinModelSpec(**kwargs)
    return spec, " ".join(str(r.message) for r in rec if "not used" in str(r.message))


def _energy(spec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(run_experiment(spec, solver="ed", compute_gap=False)["observables"]["energy"])


def _number(formula, term):
    """Coefficient of `term` (a regular expression) in the displayed Hamiltonian; 0 if the term is not displayed."""
    m = re.search(r"([+-]\d+\.\d+) " + term, formula)
    return float(m.group(1)) if m else 0.0


class _Fermions:
    """Independent dense operators of `n` spinful sites (Jordan-Wigner); `projected` removes double occupancy."""

    def __init__(self, n, projected=False):
        z, a, one = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.eye(2)
        c = [reduce(np.kron, [z] * k + [a] + [one] * (2 * n - k - 1)) for k in range(2 * n)]
        self.proj = np.eye(4**n)
        if projected:
            for i in range(n):
                self.proj = self.proj @ (np.eye(4**n) - c[2 * i].T @ c[2 * i] @ c[2 * i + 1].T @ c[2 * i + 1])
        self.c = [[self.proj @ c[2 * i + s] @ self.proj for s in (0, 1)] for i in range(n)]
        self.ns = [[x.T @ x for x in y] for y in self.c]
        self.n = [y[0] + y[1] for y in self.ns]
        self.sz = [0.5 * (y[0] - y[1]) for y in self.ns]
        self.sp = [y[0].T @ y[1] for y in self.c]

    def hop(self, bonds):
        return sum(self.c[i][s].T @ self.c[j][s] + self.c[j][s].T @ self.c[i][s] for i, j in bonds for s in (0, 1))

    def nn(self, bonds):
        return sum(self.n[i] @ self.n[j] for i, j in bonds)

    def exchange(self, bonds):
        """sum (S_i . S_j - n_i n_j / 4)"""
        ss = sum(
            self.sz[i] @ self.sz[j] + 0.5 * (self.sp[i] @ self.sp[j].T + self.sp[i].T @ self.sp[j]) for i, j in bonds
        )
        return ss - 0.25 * self.nn(bonds)

    def ground_energy(self, h, n_up, n_down):
        up, dn = (np.diag(sum(y[s] for y in self.ns)).round() for s in (0, 1))
        keep = np.where((up == n_up) & (dn == n_down) & (np.diag(self.proj) > 0.5))[0]
        return float(np.linalg.eigvalsh(h[np.ix_(keep, keep)])[0])


class TestWP59AuditRegressions(unittest.TestCase):
    def test_every_input_acts_is_refused_or_is_named_as_unused(self):
        names = [
            f.name
            for f in dataclasses.fields(SpinModelSpec)
            if "float" in str(f.type) and not any(q in str(f.type) for q in ("Tuple", "Sequence", "Dict"))
        ]
        self.assertIn("J_prime", names)
        for family, base in SMALL.items():
            spec0, _ = _spec(family=family, **base)
            e0, formula0 = _energy(spec0), spec0.rendered_hamiltonian_formula()
            for name in names:
                if name in base:
                    continue
                kwargs = {**base, name: 0.77}
                if name == "V_imp":
                    kwargs["impurity_site"] = 1
                with self.subTest(family=family, input=name):
                    try:
                        spec, unused = _spec(family=family, **kwargs)
                        energy = _energy(spec)
                    except ValueError:
                        continue  # refused: the user is told
                    acts = not within(abs(energy - e0), 1.0e-9 * max(1.0, abs(e0)))
                    named = f"{name}=" in unused
                    displayed = spec.rendered_hamiltonian_formula() != formula0
                    self.assertFalse(acts and named, "acts, but is reported as ignored")
                    self.assertFalse(acts and not displayed, "acts, but the displayed Hamiltonian does not change")
                    if name not in NO_COUPLING:
                        self.assertTrue(acts or named or displayed, "is ignored without a warning")

    def test_displayed_hubbard_hamiltonian_has_the_energy_of_the_solver(self):
        spec, _ = _spec(
            family="hubbard_1d", n_sites=4, boundary="open", t=1.1, t_prime=0.3, U=3.0, V=0.4, V_prime=0.7, hz=0.6,
            two_sz=2, V_imp=0.5, impurity_site=1,
        )  # fmt: skip
        f, op = spec.rendered_hamiltonian_formula(), _Fermions(4)
        nn, nnn = [(0, 1), (1, 2), (2, 3)], [(0, 2), (1, 3)]

        def rebuilt(text):
            h = _number(text, r"sum_<ij>,s") * op.hop(nn) + _number(text, r"sum_<<ij>>,s") * op.hop(nnn)
            h = h + _number(text, r"sum_i n_\{i,up\}") * sum(y[0] @ y[1] for y in op.ns)
            h = h + _number(text, r"sum_<ij> n_i n_j") * op.nn(nn) + _number(text, r"sum_<<ij>> n_i n_j") * op.nn(nnn)
            h = h + _number(text, r"sum_i S_i\^z") * sum(op.sz) + _number(text, r"n_1") * op.n[1]
            return op.ground_energy(h, 3, 1)

        without = re.sub(r" [+-]\d+\.\d+ sum_<<ij>> n_i n_j", "", f)  # the V' term is not displayed (state at 23223fa)
        e = _energy(spec)
        assert_falsifiable(
            lambda v: within(abs(v - e), 1.0e-9 * abs(e)), rebuilt(f), rebuilt(without), what="displayed V' term"
        )

    def test_displayed_tj_hamiltonian_has_the_energy_of_the_solver(self):
        op = _Fermions(4, projected=True)
        plaquette, _ = _spec(
            family="tj_lattice", l1=2, l2=2, boundary="open", t=1.1, J=0.5, t_prime=0.3, J_prime=0.7, V_intra=0.35, mu=0.25,
            hz=0.4, n_holes=1, two_sz=1, V_imp=0.6, impurity_site=0,
        )  # fmt: skip
        nn, nnn = [(0, 1), (2, 3), (0, 2), (1, 3)], [(0, 3), (1, 2)]

        def rebuilt(text):
            h = _number(text, r"sum_<ij>,s") * op.hop(nn) + _number(text, r"sum_<<ij>>,s") * op.hop(nnn)
            h = h + _number(text, r"sum_<ij> \(S_i") * op.exchange(nn) + _number(text, r"sum_<<ij>> \(S_i") * op.exchange(nnn)
            h = h + _number(text, r"sum_<ij> n_i n_j") * op.nn(nn) + _number(text, r"sum_i n_i") * sum(op.n)
            h = h + _number(text, r"sum_i S_i\^z") * sum(op.sz) + _number(text, r"n_0") * op.n[0]
            return op.ground_energy(h, 2, 1)

        f, e = plaquette.rendered_hamiltonian_formula(), _energy(plaquette)
        for term in (r"sum_<<ij>>,s \([^)]*\)", r"sum_<<ij>> \([^)]*\)", r"sum_<ij> n_i n_j", r"sum_i n_i", r"n_0"):
            with self.subTest(left_out=term):
                without = re.sub(r" [+-]\d+\.\d+ " + term, "", f)
                self.assertNotEqual(without, f)
                assert_falsifiable(
                    lambda v: within(abs(v - e), 1.0e-9 * abs(e)), rebuilt(f), rebuilt(without), what="displayed t-J term"
                )

        bilayer, _ = _spec(
            family="tj_lattice", l1=2, l2=1, n_layers=2, boundary="open", t=1.0, J=0.5, t_perp=0.3, J_perp=0.9, V_perp=0.2,
            V_intra=0.1, layer_potentials=(0.4, -0.1), n_holes=1, two_sz=1, metadata={"layer_fields": [0.6, -0.2]},
        )  # fmt: skip
        f, e, model = bilayer.rendered_hamiltonian_formula(), _energy(bilayer), bilayer.to_tj_model()
        layer = [model.site_coords(i)[2] for i in range(4)]
        plane = [(i, j) for i in range(4) for j in range(i) if layer[i] == layer[j]]
        rung = [(i, j) for i in range(4) for j in range(i) if model.site_coords(i)[:2] == model.site_coords(j)[:2]]
        eps, hl = ([float(x) for x in re.search(k + r" = \(([^)]*)\)", f).group(1).split(",")] for k in ("eps", "h"))
        h = _number(f, r"sum_<ij>,s") * op.hop(plane) + _number(f, r"sum_<ij> \(S_i") * op.exchange(plane)
        h = h + _number(f, r"sum_\{l,r,s\}") * op.hop(rung) + _number(f, r"sum_\{l,r\} \(S") * op.exchange(rung)
        h = h + _number(f, r"sum_<ij> n_i") * op.nn(plane) + _number(f, r"sum_\{l,r\} n_") * op.nn(rung)
        h = h + sum(eps[layer[i]] * op.n[i] - hl[layer[i]] * op.sz[i] for i in range(4))
        self.assertTrue(within(abs(op.ground_energy(h, 2, 1) - e), 1.0e-9 * abs(e)))

        # bonds of the user: the uniform t and J are not couplings of this model and must not be displayed
        chain, _ = _spec(family="tj_lattice", n_sites=4, custom_hoppings=[(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)], n_holes=1)
        self.assertEqual(_number(chain.rendered_hamiltonian_formula(), r"sum_<ij>"), 0.0)
        self.assertIn("t_ij", chain.rendered_hamiltonian_formula())

    def test_uniform_couplings_on_bond_lists_are_named_as_unused(self):
        hops = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
        cases = (
            (dict(family="tj_lattice", n_sites=4, custom_hoppings=hops, n_holes=1), ("t", "J", "t_prime", "V_intra")),
            (dict(family="custom_fermion_lattice", n_sites=4, custom_hoppings=hops), ("t", "J", "V_imp")),
            (dict(family="custom_spin_lattice", num_spins=4, custom_bonds=hops), ("J", "Gamma", "J3", "Dm")),
        )
        for base, names in cases:
            spec0, unused0 = _spec(**base)
            self.assertEqual(unused0, "")
            for name in names:
                with self.subTest(family=base["family"], input=name):
                    more = {"impurity_site": 1} if name == "V_imp" else {}
                    spec, unused = _spec(**base, **more, **{name: (0.0, 0.0, 0.5) if name == "Dm" else 0.9})
                    self.assertTrue(within(abs(_energy(spec) - _energy(spec0)), 1.0e-9))
                    self.assertIn(f"{name}=", unused)
        for name in ("Gamma", "J3"):
            with self.assertRaises(ValueError):
                SpinModelSpec(family="tj_lattice", l1=2, l2=2, **{name: 0.5})

    def test_sector_warning_in_scans_equals_that_of_single_runs(self):
        for family, base in FERMIONS.items():
            solvers = ("ed", "mps") if family == "tj_lattice" else ("ed", "mps", "camps")
            scan = scan_parameter(SpinModelSpec(family=family, **base), "hz", [0.0, 3.0], solvers=solvers)
            for solver in solvers:
                for point, expected in zip(scan["points"], (False, True)):
                    with self.subTest(family=family, solver=solver, field=expected):
                        run = point["runs"][solver]
                        self.assertEqual(bool(run["observables"].get("ground_state_warning")), expected)
                        self.assertEqual(bool(run["certificate"].get("ground_state_warning")), expected)
        runs = compare_solvers(SpinModelSpec(family="hubbard_1d", n_sites=4, hz=3.0), solvers=("ed", "mps"))["runs"]
        self.assertTrue(all(r["certificate"].get("ground_state_warning") for r in runs.values()))

    def test_sector_warning_for_impurity_and_layer_fields(self):
        cases = (
            (dict(family="anderson_impurity_1d", n_sites=3), dict(hz_imp=-5.0), -1),
            (dict(family="tj_lattice", l1=2, l2=1, n_layers=2), dict(metadata={"layer_fields": [4.0, 4.0]}), 3),
            (dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2), dict(metadata={"layer_fields": [6.0, 6.0]}), 4),
        )
        for base, field, lower_sector in cases:
            with self.subTest(family=base["family"]):
                result = run_experiment(SpinModelSpec(**base, **field), solver="ed")
                lower = _energy(SpinModelSpec(**base, **field, two_sz=lower_sector))
                self.assertLess(lower, float(result["observables"]["energy"]) - 0.1)  # the default sector misses the ground state
                self.assertTrue(result["certificate"].get("ground_state_warning"))
                # no field, or a sector chosen by the user: no warning
                self.assertFalse(run_experiment(SpinModelSpec(**base), solver="ed")["certificate"].get("ground_state_warning"))
                chosen = run_experiment(SpinModelSpec(**base, **field, two_sz=lower_sector), solver="ed")
                self.assertFalse(chosen["certificate"].get("ground_state_warning"))

    def test_command_line_and_saved_page_tell_the_sector_warning(self):
        def printed(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual(cli_main(list(argv)), 0)
            return out.getvalue()

        chain = ("--model", "hubbard_1d", "--sites", "4")
        spin1 = ("--model", "spin1_haldane_chain", "--sites", "4", "--J", "1", "--param", "hz")
        with tempfile.TemporaryDirectory() as tmp:
            page = pathlib.Path(tmp) / "scan.html"
            text = printed("scan", *chain, "--param", "hz", "--values", "0,3", "--solvers", "mps", "--html-out", str(page))
            self.assertRegex(text, r"WARNING \[hz = \+3\.0000\]: Only the default S\^z sector")
            script = re.sub(r"const PAYLOAD\s*=.*?;\n", "", page.read_text(encoding="utf-8"), flags=re.S)
            self.assertIn("ground_state_warning", script)  # the page itself reads the warning, not only its data
        self.assertRegex(printed("scan", *spin1, "--values", "0,5", "--solvers", "ed"), r"WARNING \[hz = \+5\.0000\]: The energy")
        self.assertRegex(printed("compare", *chain, "--hz", "3", "--solvers", "ed,mps"), r"WARNING \[ed, mps\]")
        self.assertNotIn("WARNING", printed("compare", *chain, "--solvers", "ed,mps"))
        refused = printed("scan", *spin1, "--values", "0,5", "--solvers", "camps")  # Clifford circuits need spin 1/2
        self.assertIn("REFUSED", refused)
        self.assertNotIn("O_str^z", refused)

    def test_results_and_mcp_answers_name_unused_inputs(self):
        # Python shows a warning of one text only once per process and the MCP server does not send it: the result has to say it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            server = EquipoiseMcpDispatcher()
            for family, base in {**FERMIONS, "bose_hubbard_1d": dict(n_sites=3), "spin1_haldane_chain": dict(n_sites=3, J=1.0)}.items():
                with self.subTest(family=family):
                    model = {"family": family, **base}
                    for extra, expected in (({}, False), ({"J_K" if family != "kondo_lattice_1d" else "U_bath": 0.7}, True)):
                        for tool, more in (("analyze_model", {}), ("run_experiment", {"solver": "ed"})):
                            answer = json.dumps(server.call_tool(tool, {"model_spec": {**model, **extra}, **more}), default=str)
                            self.assertEqual("are not used by family" in answer, expected)

    def test_hyperhoneycomb_3d_kappa_fields_formula_and_unused_couplings(self):
        from equipoise.kitaev3d import KitaevHyperhoneycomb3D
        from equipoise.lab import SolverRefusalError, analyze_model

        base = dict(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, K=1.2)
        sp0, w0 = _spec(**base)
        self.assertEqual(w0, "")
        e0 = float(run_experiment(sp0, solver="free_majorana")["observables"]["energy"])
        sp_kap, w_kap = _spec(**base, kappa=0.18)
        self.assertEqual(w_kap, "")
        e_kap = float(run_experiment(sp_kap, solver="free_majorana")["observables"]["energy"])
        hh_exact = KitaevHyperhoneycomb3D(2, 2, 2, jx=-0.3, jy=-0.3, jz=-0.3, kappa=0.18)
        ev = np.linalg.eigvalsh(1j * hh_exact.majorana_matrix())
        e_kap_exact = -float(np.sum(ev[hh_exact.P // 2 :]))
        assert_falsifiable(
            lambda v: within(abs(v - e_kap_exact), 1.0e-11),
            e_kap,
            e0,
            what="3D hyperhoneycomb free_majorana three-spin kappa coupling",
        )
        self.assertIn("-0.1800 sum_<<ijk>>", sp_kap.rendered_hamiltonian_formula())
        self.assertFalse(analyze_model(sp_kap)["solver_eligibility"]["majorana_qmc"]["eligible"])
        self.assertFalse(analyze_model(sp_kap)["solver_eligibility"]["lswt"]["eligible"])
        with self.assertRaises(SolverRefusalError):
            run_experiment(sp_kap, solver="lswt")
        sp_j, w_j = _spec(**base, J=0.55)
        self.assertIn("J=0.55", w_j)
        self.assertNotIn("0.5500", sp_j.rendered_hamiltonian_formula())
        for bad_k in ("Gamma", "J3"):
            with self.assertRaises(ValueError) as ctx:
                SpinModelSpec(**base, **{bad_k: 0.4})
            self.assertIn("custom_bonds", str(ctx.exception))
        sp_b, _ = _spec(**base, B_cubic=(0.3, -0.4, 0.7))
        self.assertIn("(+0.3000,-0.4000,+0.7000).S_i", sp_b.rendered_hamiltonian_formula())

    def test_notebook_kernel_surfaces_repeated_and_truncated_warnings(self):
        from equipoise.notebook_kernel import EmbeddedLabKernel

        with tempfile.TemporaryDirectory() as tmp:
            kernel = EmbeddedLabKernel(workspace_dir=tmp)
            code_unused = "sp = SpinModelSpec(family='hubbard_1d', n_sites=4, J=0.73)\neq.run_experiment(sp, solver='ed')"
            c1 = kernel.execute_code(code_unused)
            c2 = kernel.execute_code(code_unused)
            self.assertTrue(c1["ok"] and c2["ok"])
            self.assertIn("J=0.73", c1["stderr"])
            self.assertIn("J=0.73", c2["stderr"])
            self.assertTrue(str(c2["result"]).startswith("[WARNING] Parameter(s) J=0.73"))
            code_trunc = (
                "res_pad = eq.run_experiment(SpinModelSpec(family='hubbard_1d', n_sites=4, hz=5.0), solver='ed')\n"
                "res_pad['padding'] = 'x' * 20000\n"
                "res_pad"
            )
            c3 = kernel.execute_code(code_trunc)
            self.assertTrue(c3["ok"])
            self.assertTrue(str(c3["result"]).startswith("[WARNING] Only the default S^z sector was solved."))


if __name__ == "__main__":
    unittest.main()
