# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests of WP58 (docs/audits/AUDIT_HANDOFF_WP58.md): clusters without translation symmetry in references, dynamics, 1/T1 and RIXS."""

import unittest
import warnings

import numpy as np

from equipoise.cross_check import compare_finite_t_solvers
from equipoise.lab import SpinModelSpec, run_experiment
from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor
from equipoise.purification import benchmark_purification_gauges
from equipoise.rixs_raman import compute_rixs_spectrum
from equipoise.symmetry import SymmetryReducedSolver
from equipoise.thermo_dynamics import run_finite_t_spin_dynamics
from equipoise.units import KB_MEV_PER_K
from equipoise.verification import assert_falsifiable, within

S_OPS = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5])]
FIELD_Z = [0.9, -1.1, 0.3, 1.2, -0.7, 0.5]


def _site_ops(n):
    return [[np.kron(np.kron(np.eye(2**i), S_OPS[a]), np.eye(2 ** (n - 1 - i))) for a in range(3)] for i in range(n)]


def _hamiltonian(s, bonds, exchange, fields):
    """Independent dense matrix: sum_b sum_a exchange[a] S_i^a S_j^a - sum_i h_i . S_i."""
    h = np.zeros(s[0][0].shape, complex)
    for i, j in bonds:
        for a in range(3):
            h += exchange[a] * s[i][a] @ s[j][a]
    for i in range(len(s)):
        for a in range(3):
            h -= fields[i][a] * s[i][a]
    return h


def _chain(n, periodic):
    return [(i, (i + 1) % n) for i in range(n if periodic else n - 1)]


def _along_z(hz):
    return [[0.0, 0.0, float(h)] for h in hz]


def _relaxation(h, t_k, sites, eta):
    """Golden rule: mean over `sites` of the x and y noise at zero frequency, Gaussian broadening eta."""
    w, v = np.linalg.eigh(h)
    p = np.exp(-(w - w[0]) / (KB_MEV_PER_K * t_k))
    p /= p.sum()
    g = np.exp(-((w[:, None] - w[None, :]) ** 2) / (2 * eta**2))
    return sum(float(np.sum(p[:, None] * abs(v.conj().T @ op @ v) ** 2 * g)) for s in sites for op in s[:2]) / len(sites)


class TestWP58AuditRegressions(unittest.TestCase):
    def test_free_fermion_reference_only_for_the_uniform_open_chain(self):
        n, t_k = 5, 8.0
        cases = {
            "uniform": ({}, _along_z([0.0] * n), True),
            "site fields": ({"metadata": {"local_fields": _along_z(FIELD_Z[:n])}}, _along_z(FIELD_Z[:n]), False),
            "field along 111": ({"h111": 0.6}, [[0.6 / np.sqrt(3.0)] * 3] * n, False),
        }
        for name, (extra, fields, closed_form) in cases.items():
            with self.subTest(case=name):
                sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="open", J=0.0, Jx=1.0, Jy=1.0, Jz=0.0, **extra)
                w = np.linalg.eigvalsh(_hamiltonian(_site_ops(n), _chain(n, False), (1.0, 1.0, 0.0), fields))
                p = np.exp(-(w - w[0]) / (KB_MEV_PER_K * t_k))
                u = float(p @ w / p.sum() / n)
                runs = compare_finite_t_solvers(sp, [t_k], solvers=None).runs
                self.assertEqual("free_xx_exact" in runs, closed_form)
                bench = benchmark_purification_gauges(sp, [t_k])
                row = bench["candidates"][0]
                result = row["result"] if isinstance(row, dict) else row.result
                err = row["max_abs_energy_err_meV"] if isinstance(row, dict) else row.max_abs_energy_err_meV
                self.assertTrue(within(abs(float(np.ravel(result.internal_energy_per_site_meV)[0]) - u), 1.0e-3 * abs(u)))
                self.assertTrue(within(abs(float(err)), 1.0e-3 * abs(u)), msg=bench["reference_kind"])

    def test_vacancy_does_not_use_the_uniform_free_fermion_reference(self):
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, boundary="open", J=0.0, Jx=1.0, Jy=1.0, Jz=0.0, vacancy_sites=(2,))
        self.assertNotEqual(benchmark_purification_gauges(sp, [8.0])["reference_kind"], "exact_xx_analytical")

    def test_zero_temperature_dynamics_averages_over_all_sites(self):
        n = 6
        s = _site_ops(n)
        fields = _along_z(FIELD_Z)
        g = np.linalg.eigh(_hamiltonian(s, _chain(n, True), (1.0, 1.0, 1.0), fields))[1][:, 0]
        q = 2 * np.pi / n * np.array([0.0, 1.0, 3.0])
        mean = np.array([[np.vdot(g, s[i][a] @ g).real for a in range(3)] for i in range(n)])
        c = np.array([[sum(np.vdot(g, s[i][a] @ s[j][a] @ g) for a in range(3)) - mean[i] @ mean[j] for j in range(n)] for i in range(n)])
        ph = np.exp(1j * q[:, None] * np.arange(n))
        exact = np.einsum("qi,ij,qj->q", ph.conj(), c, ph).real / n
        site_0 = np.einsum("qi,i->q", ph.conj(), c[:, 0]).real
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=1.0, metadata={"local_fields": fields})
        r = run_zero_t_mps_dynamical_structure_factor(
            sp, q_vectors=q[:, None], omegas_meV=np.linspace(-3.0, 9.0, 61), method="tdvp2", eta_broadening_meV=0.8, t_max_meV_inv=2.0, dt_meV_inv=0.1
        )

        def ok(x):
            return within(float(np.max(np.abs(x - exact)) / np.max(exact)), 0.02)

        assert_falsifiable(ok, np.asarray(r.static_sq_total, float), site_0, what="average over all sites, not site 0 alone")

    def test_relaxation_rate_averages_over_all_sites(self):
        n, t_k, eta = 5, 8.0, 0.8
        s = _site_ops(n)
        fields = _along_z([3.06, -3.83, 0.63, -0.85, -0.68])
        kept = [0, 1, 3, 4, 5]
        cut = [(kept.index(i), kept.index(j)) for i, j in _chain(n + 1, True) if 2 not in (i, j)]
        zero = _along_z([0.0] * n)
        iso = (1.0, 1.0, 1.0)
        base = _relaxation(_hamiltonian(s, _chain(n, True), iso, zero), t_k, s, eta)
        h_f = _hamiltonian(s, _chain(n, True), iso, fields)
        own = {"site fields": _relaxation(h_f, t_k, s, eta) / base, "vacancy": _relaxation(_hamiltonian(s, cut, iso, zero), t_k, s, eta) / base}
        specs = {
            "uniform": SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=1.0),
            "site fields": SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=1.0, metadata={"local_fields": fields}),
            "vacancy": SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n + 1, boundary="periodic", J=1.0, vacancy_sites=(2,)),
        }
        kw = dict(t_max_meV_inv=5.0, dt_meV_inv=0.1, eta_broadening_meV=eta, nmr_isotope="63Cu", hyperfine_T_per_muB=1.0)
        routes = {
            "barthel_tfd": lambda sp: run_finite_t_spin_dynamics(sp, [t_k], method="barthel_tfd", **kw),
            "symmetry": lambda sp: SymmetryReducedSolver(sp).solve_dynamical_correlations([t_k], **kw),
        }
        measured = {}
        for route, run in routes.items():
            rate = {k: float(np.ravel(run(sp).nmr_inv_t1_s_inv)[0]) for k, sp in specs.items()}
            measured[route] = rate["site fields"] / rate["uniform"]
            for case, want in own.items():
                with self.subTest(route=route, case=case):
                    self.assertTrue(within(abs(rate[case] / rate["uniform"] / want - 1.0), 0.02))
        site_0 = _relaxation(h_f, t_k, s[:1], eta) / base
        for x in measured.values():
            assert_falsifiable(lambda v: within(abs(v / own["site fields"] - 1.0), 0.02), x, site_0, what="average over all sites, not site 0 alone")

    def test_rixs_chebyshev_names_the_missing_part_odd_in_q(self):
        fields = np.random.default_rng(58).normal(size=(6, 3)) * 0.7
        kw = dict(q_vectors=[[0.9], [-0.9]], omega_loss_meV=np.linspace(-20.0, 40.0, 1501), gamma_core_meV=60.0, eps_in=(1.0, 0.0, 0.0), eps_out=(1.0, 0.0, 0.0), eta_broadening_meV=0.3, n_cheb=40)
        for metadata, odd_part in (({}, False), ({"local_fields": fields.tolist()}, True)):
            sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", J=1.0, metadata=metadata)
            exact = np.asarray(compute_rixs_spectrum(sp, method="ucl_ed", **kw).rixs_spin_conserving_per_meV)[:, 0].sum(axis=1)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                r = compute_rixs_spectrum(sp, method="ucl_camps_chebyshev", **kw)
            x = np.asarray(r.rixs_spin_conserving_per_meV)[:, 0].sum(axis=1)
            self.assertEqual(any("odd in q" in str(w.message) for w in rec), odd_part)
            self.assertEqual(abs(exact[0] / exact[1] - 1.0) > 0.05, odd_part)
            self.assertTrue(within(float(np.max(np.abs(x / np.mean(exact) - 1.0))), 0.03))

    def test_inputs_without_effect_are_named(self):
        table = {
            "tv_chain_1d": ({"n_sites": 6}, ("J", "J_dimer", "U", "eps_f", "V_hyb"), ("t", "V")),
            "hubbard_1d": ({"n_sites": 4}, ("J", "J_dimer", "eps_f", "V_hyb"), ("t", "U", "V")),
            "bose_hubbard_1d": ({"n_sites": 4}, ("J", "J_dimer", "eps_f", "V_hyb", "hx", "hz", "h111", "B_cubic"), ("t", "U", "V")),
            "anderson_impurity_1d": ({"n_sites": 4}, ("J", "J_dimer", "V"), ("eps_f", "V_hyb")),
            "toric_code_2d": ({"l1": 2, "l2": 2}, ("J", "J_dimer", "Dm"), ("Je", "hx")),
        }

        def run(family, kw):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                sp = SpinModelSpec(family=family, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                energy = float(run_experiment(sp, solver="ed")["observables"]["energy"])
            return energy, " ".join(str(w.message) for w in rec if "not used" in str(w.message))

        for family, (base, idle, used) in table.items():
            e0, _ = run(family, base)
            for p in idle + used:
                with self.subTest(family=family, parameter=p):
                    e, text = run(family, {**base, p: (0.0, 0.0, 2.3) if p in ("B_cubic", "Dm") else 2.3})
                    self.assertEqual(f"{p}=" in text, p in idle)
                    self.assertEqual(within(abs(e - e0), 1.0e-9), p in idle)

    def test_spinful_fermions_in_a_field_name_the_unsolved_sectors(self):
        families = {"hubbard_1d": 4, "hubbard_2d": 0, "multilayer_hubbard_2d": 0, "anderson_impurity_1d": 4, "kondo_lattice_1d": 4, "periodic_anderson_1d": 4}
        shape = {"hubbard_2d": {"l1": 2, "l2": 2}, "multilayer_hubbard_2d": {"l1": 2, "l2": 1, "n_layers": 2}}
        for family, n in families.items():
            kw = shape.get(family, {"n_sites": n})

            def solve(**extra):
                r = run_experiment(SpinModelSpec(family=family, **kw, **extra), solver="ed")
                return float(r["observables"]["energy"]), r["certificate"].get("ground_state_warning")

            with self.subTest(family=family):
                e, text = solve(hz=5.0)
                self.assertIsNotNone(text)
                self.assertLess(solve(hz=5.0, two_sz=4)[0], e - 1.0)
                self.assertIsNone(solve()[1])
                self.assertIsNone(solve(hz=5.0, two_sz=4)[1])
        self.assertIn("S_i^z", SpinModelSpec(family="hubbard_1d", n_sites=4, hz=5.0).rendered_hamiltonian_formula())
        self.assertIn("S_i^z", SpinModelSpec(family="hubbard_2d", l1=2, l2=2, hz=5.0).rendered_hamiltonian_formula())
        tj_res = run_experiment(SpinModelSpec(family="tj_lattice", l1=2, l2=2, hz=5.0), solver="ed")
        self.assertIsNotNone(tj_res["certificate"].get("ground_state_warning"))

    def test_abinitio_site_dependent_g_tensors_local_fields_match_dense_ed(self):
        from equipoise.abinitio import AbInitioMaterialModel, ExchangeBond3D, parse_qe_pw_structure
        from equipoise.purification import run_purification_thermodynamics
        from equipoise.units import MUB_MEV_PER_T

        qe_txt = """
CELL_PARAMETERS (angstrom)
  5.980000  0.000000  0.000000
 -2.990000  5.178832  0.000000
  0.000000  0.000000 15.000000
ATOMIC_POSITIONS (crystal)
  Ru  0.33333333  0.66666667  0.00000000
  Ru  0.66666667  0.33333333  0.00000000
  Cl  0.50000000  0.50000000  0.11000000
the Fermi energy is     6.4250 ev
"""
        struct = parse_qe_pw_structure(qe_txt, magnetic_elements=["Ru"])["structure"]
        # Non-symmetric site-dependent g-tensors (distinct SO(3) local pseudospin rotations on sublattices 0 and 1).
        th0, th1 = 0.41, -0.63
        r0 = np.array([[np.cos(th0), -np.sin(th0), 0.0], [np.sin(th0), np.cos(th0), 0.0], [0.0, 0.0, 1.0]])
        r1 = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(th1), -np.sin(th1)], [0.0, np.sin(th1), np.cos(th1)]])
        g0 = r0 @ np.diag([2.4, 1.7, 1.1])
        g1 = r1 @ np.diag([1.2, 2.6, 1.9])
        # Non-symmetric J_z (nonzero Dzyaloshinskii-Moriya vector on 0 -> 1) breaks 0 <-> 1 sublattice inversion.
        j_z = np.array([[0.9, 0.65, -0.3], [-0.25, 1.1, 0.4], [0.3, -0.4, -1.8]], dtype=np.float64)
        j_x = np.array([[-1.6, 0.0, 0.0], [0.0, 0.8, -0.15], [0.0, -0.15, 1.0]], dtype=np.float64)
        j_y = np.array([[0.85, 0.0, 0.12], [0.0, -1.5, 0.0], [0.12, 0.0, 0.95]], dtype=np.float64)
        bonds_3d = [
            ExchangeBond3D(0, 1, (0, 0, 0), j_z, "z"),
            ExchangeBond3D(0, 1, (-1, 0, 0), j_x, "x"),
            ExchangeBond3D(0, 1, (0, -1, 0), j_y, "y"),
        ]
        mat = AbInitioMaterialModel(
            name="Ru2Cl_aniso_g",
            structure=struct,
            exchange_bonds=bonds_3d,
            g_tensors={0: g0, 1: g1},
        )
        b_t = np.array([6.5, -4.1, 5.2], dtype=np.float64)

        def dense_energies(g_pair, nx, ny, t_k=6.0):
            # Independent nx x ny x 1 Bravais supercell (periodic along an axis with more than one cell, else open):
            # site index = 2*(rx*ny + ry) + sub.
            n_mag = 2 * nx * ny
            s_ops = _site_ops(n_mag)
            h_mat = np.zeros((2**n_mag, 2**n_mag), dtype=np.complex128)
            for rx in range(nx):
                for ry in range(ny):
                    u = 2 * (ny * rx + ry) + 0
                    for (dx, dy, _dz), jm in (((0, 0, 0), j_z), ((-1, 0, 0), j_x), ((0, -1, 0), j_y)):
                        if (dx and nx == 1) or (dy and ny == 1):
                            continue
                        v = 2 * (ny * ((rx + dx) % nx) + ((ry + dy) % ny)) + 1
                        for a in range(3):
                            for b in range(3):
                                h_mat += jm[a, b] * (s_ops[u][a] @ s_ops[v][b])
                    for sub, site_i in ((0, u), (1, u + 1)):
                        h_loc = MUB_MEV_PER_T * (b_t @ g_pair[sub])
                        for a in range(3):
                            h_mat -= h_loc[a] * s_ops[site_i][a]
            w = np.linalg.eigvalsh(h_mat)
            p = np.exp(-(w - w[0]) / (KB_MEV_PER_K * t_k))
            return float(w[0]), float((p @ w) / p.sum() / n_mag)

        def spin_spec(nx, ny, opt_order):
            bc = tuple("periodic" if n > 1 else "open" for n in (nx, ny)) + ("open",)
            return mat.to_spin_spec(supercell=(nx, ny, 1), bc=bc, B_field_T=b_t, optimize_1d_ordering=opt_order)

        wrong = (("sublattice g_i assignment", (g1, g0)), ("B^T g_i S_i vs B^T g_i^T S_i", (g0.T, g1.T)))
        e0_exact, _ = dense_energies((g0, g1), 2, 2)
        e0_wrong = [(what, dense_energies(g, 2, 2)[0]) for what, g in wrong]
        for opt_order in (False, True):
            with self.subTest(optimize_1d_ordering=opt_order):
                e0_ed = float(run_experiment(spin_spec(2, 2, opt_order), solver="ed")["observables"]["energy"])
                for what, bad in e0_wrong:
                    assert_falsifiable(lambda v: within(abs(v - e0_exact), 1.0e-10), e0_ed, bad, what=what)
                # Finite temperature on four sites, where chi = 16 = 4^2 holds the exact purification: the error left is the
                # imaginary-time step. On eight sites chi = 64 needs more than two minutes per run and truncates.
                for nx, ny in ((2, 1), (1, 2)):
                    u_exact = dense_energies((g0, g1), nx, ny)[1]
                    u_pur = float(
                        np.ravel(
                            run_purification_thermodynamics(
                                spin_spec(nx, ny, opt_order), [6.0], chi_max=16, compute_susceptibility=False
                            ).internal_energy_per_site_meV
                        )[0]
                    )
                    for what, g in wrong:
                        bad = dense_energies(g, nx, ny)[1]
                        assert_falsifiable(lambda v: within(abs(v - u_exact), 1.0e-4 * abs(u_exact)), u_pur, bad, what=what)


if __name__ == "__main__":
    unittest.main()
