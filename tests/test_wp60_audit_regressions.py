"""Regression tests for the WP60 audit findings (V38-1 to V38-9)."""

import contextlib
import io
import itertools
import tempfile
import time
import unittest
import warnings

import numpy as np

from equipoise import SpinModelSpec, run_experiment
from equipoise.cli import main as cli_main
from equipoise.kitaev3d import KitaevHyperhoneycomb3D
from equipoise.lab import SolverRefusalError, analyze_model, build_pauli_hamiltonian
from equipoise.verification import assert_falsifiable, within

HH = dict(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2)


def _spec(**kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sp = SpinModelSpec(**kw)
    return sp, " ".join(str(w.message) for w in rec)


def _term_set(spec):
    tab = build_pauli_hamiltonian(spec)[0]
    return {
        (
            tuple((q, int(x[q]), int(z[q])) for q in range(tab.num_qubits) if x[q] or z[q]),
            round(float(w) * (1 - 2 * int(s)), 12),
        )
        for w, x, z, s in zip(tab.weights, tab.x_bits, tab.z_bits, tab.signs)
    }


def _kitaev_ground_energy(bonds, n):
    """Lanczos ground energy of H = -sum J sigma^g sigma^g on 2^n states, straight from the Pauli matrices."""
    idx = np.arange(1 << n)
    terms = []
    for a, b, j, axis in bonds:
        flip = 0 if axis == "z" else (1 << a) | (1 << b)
        same = 1.0 - 2.0 * (((idx >> a) ^ (idx >> b)) & 1)
        terms.append((flip, -j * (same if axis == "z" else np.ones(idx.size) if axis == "x" else -same)))
    diag = sum(c for f, c in terms if f == 0)
    hops = [(idx ^ f, c) for f, c in terms if f]
    v = np.random.default_rng(1).normal(size=idx.size)
    v /= np.linalg.norm(v)
    prev, beta, al, be, basis = np.zeros_like(v), 0.0, [], [], [v]
    for _ in range(120):
        w = diag * v - beta * prev
        for perm, c in hops:
            w += c * v[perm]
        al.append(float(v @ w))
        w -= al[-1] * v
        for u in basis:
            w -= (u @ w) * u
        beta = float(np.linalg.norm(w))
        if beta < 1.0e-9:
            break
        be.append(beta)
        prev, v = v, w / beta
        basis.append(v)
    off = np.array(be[: len(al) - 1])
    return float(np.linalg.eigvalsh(np.diag(al) + np.diag(off, 1) + np.diag(off, -1))[0])


class TestWP60AuditRegressions(unittest.TestCase):
    def test_hyperhoneycomb_free_majorana_returns_the_ground_state_of_the_spins(self):
        # ref: exact diagonalisation of the 32 spins in their flux sectors, docs/audits/audit_repro_wp60.py (V38-1)
        for kappa, e_ed in ((0.0, -7.766563146), (0.18, -10.7895922885)):
            obs = run_experiment(_spec(**HH, K=1.2, kappa=kappa)[0], solver="free_majorana")["observables"]
            hh = KitaevHyperhoneycomb3D(2, 2, 2, jx=-0.3, jy=-0.3, jz=-0.3, kappa=kappa)
            one_gauge = -float(np.sum(np.linalg.eigvalsh(1j * hh.majorana_matrix())[hh.P // 2 :]))
            assert_falsifiable(
                lambda e, e_ref=e_ed: within(abs(e - e_ref), 1.0e-8 * abs(e_ref)),
                float(obs["energy"]),
                one_gauge,
                what=f"ground energy of the 2x2x2 hyperhoneycomb torus at kappa = {kappa}",
            )
            self.assertTrue(obs["parity_projected"])
        # Isolated dimers: every sector has the energy -|Kz|/4 per z bond
        e_dimer = float(run_experiment(_spec(**HH, Kx=0.0, Ky=0.0, Kz=1.3)[0], solver="free_majorana")["observables"]["energy"])
        self.assertTrue(within(abs(e_dimer + 16 * 1.3 / 4.0), 1.0e-10))  # analytic: 16 dimers

    def test_hyperhoneycomb_flux_free_energy_is_the_lowest_allowed_boundary_twist(self):
        hh = KitaevHyperhoneycomb3D(3, 3, 3, jx=-0.3, jy=-0.3, jz=-0.3, kappa=0.18)
        e = float(run_experiment(_spec(**{**HH, "l1": 3, "l2": 3, "l3": 3}, K=1.2, kappa=0.18)[0], solver="free_majorana")["observables"]["energy"])
        vacua = {}
        for tw in itertools.product((1, -1), repeat=3):
            vacua[tw] = -float(np.sum(np.linalg.eigvalsh(1j * hh.majorana_matrix(hh.uniform_flux_bonds(tw)))[hh.P // 2 :]))
        self.assertTrue(within(abs(e - vacua[hh.lowest_physical_twist()]), 1.0e-9))
        # The vacuum of the untwisted torus is lower, but its fermion parity is not that of a spin state.
        self.assertLess(vacua[(1, 1, 1)], e - 0.05)

    def test_hyperhoneycomb_vacancies_are_removed_from_the_hamiltonian_and_its_geometry(self):
        from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor
        from equipoise.rixs_raman import _extract_spin_half_bonds_and_positions
        from equipoise.thermo_dynamics import _extract_lattice_geometry

        vac = (3, 17)
        base = dict(**HH, Kx=0.7, Ky=1.1, Kz=-0.9, B_cubic=(0.1, 0.2, 0.3))
        full, sp = _spec(**base)[0], _spec(**base, vacancy_sites=vac)[0]
        new = {old: i for i, old in enumerate(q for q in range(32) if q not in vac)}
        want = {(tuple((new[q], x, z) for q, x, z in ops), w) for ops, w in _term_set(full) if all(q in new for q, _, _ in ops)}
        assert_falsifiable(lambda t: t == want, _term_set(sp), _term_set(full), what="Hamiltonian with two vacancies")
        pos = KitaevHyperhoneycomb3D(2, 2, 2).positions[list(new)]
        np.testing.assert_allclose(_extract_lattice_geometry(sp, 30)[0], pos, atol=1.0e-12)
        no_field = _spec(**{**base, "B_cubic": (0.0, 0.0, 0.0)}, vacancy_sites=vac)[0]
        _, p, _, pos_r, bonds = _extract_spin_half_bonds_and_positions(no_field)
        self.assertEqual((p, len(bonds)), (30, 42))  # definition: 48 bonds, three at each vacant site
        np.testing.assert_allclose(pos_r, pos, atol=1.0e-12)
        dim = _spec(**HH, Kx=0.0, Ky=0.0, Kz=-1.2, vacancy_sites=vac)[0]
        r = run_zero_t_mps_dynamical_structure_factor(
            dim, q_vectors=[[0.0, 0.0, 0.0]], omegas_meV=[0.0, 1.0], method="tdvp2", t_max_meV_inv=0.2, dt_meV_inv=0.1,
            eta_broadening_meV=20.0, source_sites=[0], chi_gs=4, chi_dyn=4, gs_sweeps=2, gs_trials=1,
        )  # fmt: skip
        self.assertTrue(within(abs(float(r.ground_energy_meV) + 14 * 0.3), 1.0e-6))  # analytic: 14 dimers are left

    def test_notebook_keeps_the_warning_filters_of_the_user(self):
        from equipoise.notebook_kernel import EmbeddedLabKernel

        make = "SpinModelSpec(family='hubbard_1d', n_sites=4, J={})"
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("default")
            kernel = EmbeddedLabKernel(workspace_dir=tmp)
            for _ in range(2):
                out = kernel.execute_code("for i in range(20): " + make.format(0.41))
                self.assertEqual(out["stderr"].count("J=0.41"), 1)
            before = list(warnings.filters)
            kernel.execute_code_async("import time\ntime.sleep(0.2)\n1")
            kernel.execute_code("import time; time.sleep(0.6)")
            time.sleep(0.2)
            self.assertEqual(list(warnings.filters), before)
            kernel.execute_code("import warnings; warnings.simplefilter('error', RuntimeWarning)")
            self.assertFalse(kernel.execute_code("import numpy as np; np.float64(1.0) / np.float64(0.0)")["ok"])
            kernel.execute_code("import warnings; warnings.filterwarnings('ignore')")
            self.assertNotIn("J=0.43", kernel.execute_code(make.format(0.43))["stderr"])

    def test_two_spin_scattering_is_refused_with_the_three_spin_term(self):
        from equipoise.rixs_raman import compute_magnetic_raman, compute_rixs_spectrum

        for fam in ({"family": "kitaev_honeycomb", "l1": 2, "l2": 2}, HH):
            sp = _spec(**fam, K=1.2, kappa=0.1)[0]
            with self.assertRaises(SolverRefusalError):
                compute_magnetic_raman(sp)
            with self.assertRaises(SolverRefusalError):
                compute_rixs_spectrum(sp, q_vectors=[[0.3] * (3 if fam is HH else 2)])

    def test_majorana_qmc_refuses_the_three_spin_term_on_the_hyperhoneycomb_lattice(self):
        for bc in ({}, {"boundary": "periodic"}):
            for kappa, eligible in ((0.0, True), (0.18, False)):
                sp = _spec(**HH, K=1.2, kappa=kappa, **bc)[0]
                self.assertEqual(analyze_model(sp)["solver_eligibility"]["majorana_qmc"]["eligible"], eligible)
            with self.assertRaises(SolverRefusalError):
                run_experiment(sp, solver="majorana_qmc", temperature=0.5)

    def test_heisenberg_exchange_is_refused_and_open_boundaries_are_named(self):
        for fam in ({"family": "kitaev_honeycomb", "l1": 2, "l2": 2}, HH):
            for name in ("J", "J_dimer"):
                with self.assertRaisesRegex(ValueError, "Heisenberg coupling J is not supported"):
                    SpinModelSpec(**fam, K=1.2, **{name: 0.5})
            self.assertEqual(_spec(**fam, K=1.2, J=0.0)[1], "")
        for bc in ({"boundary": "open"}, {"boundary": "cylinder"}, {"bc_x": "open"}):
            sp, said = _spec(**HH, K=1.2, **bc)
            self.assertIn("open boundary is not used", said)
            self.assertEqual((sp.bc_x, sp.bc_y), ("periodic", "periodic"))
        self.assertEqual(_spec(**HH, K=1.2)[1], "")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back = SpinModelSpec.from_dict(_spec(**HH, K=1.2)[0].to_dict())
        self.assertEqual(back.bc_x, "periodic")

    def test_scan_command_prints_every_solver(self):
        for model, extra, solvers in (
            ("hubbard_1d", (), ("ed", "mps")),
            ("spin1_haldane_chain", (), ("camps", "ed")),
            ("heisenberg_xyz_chain", ("--J", "1"), ("ed", "mps")),
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli_main(["scan", "--model", model, "--sites", "4", *extra, "--param", "hz", "--values", "0,3", "--solvers", ",".join(solvers)])
            rows = [ln for ln in out.getvalue().splitlines() if ln.startswith("  hz = ")]
            self.assertEqual([sum(f"| {s}" in ln for ln in rows) for s in solvers], [2, 2])
            self.assertEqual(len(rows), 4)
        out_run = io.StringIO()
        with contextlib.redirect_stdout(out_run):
            cli_main(["run", "--model", "hyperhoneycomb_3d", "--l1", "2", "--l2", "2", "--l3", "2", "--K", "1.2", "--solver", "free_majorana"])
        self.assertIn("Caveat", out_run.getvalue())

    def test_number_of_decagons(self):
        hh = KitaevHyperhoneycomb3D(3, 2, 2)
        n = analyze_model(_spec(**{**HH, "l1": 3}, K=1.0)[0])["hamiltonian_summary"]["num_elementary_plaquettes"]
        self.assertEqual(n, hh.plaquette_10_fluxes().size)

    def test_hyperhoneycomb_qmc_intermediate_and_high_temperatures(self):
        try:
            import equipoise_cpp
        except ImportError:
            self.skipTest("C++20 Majorana QMC extension not built")
        if equipoise_cpp is None or not hasattr(equipoise_cpp, "KitaevHyperhoneycomb3DCpp"):
            self.skipTest("KitaevHyperhoneycomb3DCpp not available")

        from equipoise.verification import batch_zscore

        # 1. Exact 512-sector partition-function sum on 2x2x1 (16 spins, 24 bonds -> 9 independent cycles)
        #    across intermediate and high temperatures; T = 0.15 is where the fermion-parity projection matters most.
        jx, jy, jz = 0.85, 1.15, 0.95
        unit_bonds = [(0, 1, (0, 0, 0), jz), (2, 3, (0, 0, 0), jz), (0, 3, (0, 0, 0), jx), (0, 3, (1, 0, 0), jy), (2, 1, (0, 0, 1), jx), (2, 1, (0, 1, 1), jy)]
        bonds = []
        for n1 in range(2):
            for n2 in range(2):
                a_base = 4 * (2 * n1 + n2)
                for sa, sb, (d1, d2, _d3), jv in unit_bonds:
                    b_site = 4 * (2 * ((n1 + d1) % 2) + ((n2 + d2) % 2)) + sb
                    bonds.append((a_base + sa, b_site, jv))
        n_spins, n_bonds = 16, len(bonds)
        par = {0: None}
        bfs = [0]
        tree_idx = set()
        for v in bfs:
            for idx, (a, b, _) in enumerate(bonds):
                w = b if a == v else (a if b == v else None)
                if w is not None and w not in par:
                    par[w] = v
                    bfs.append(w)
                    tree_idx.add(idx)
        chords = [i for i in range(n_bonds) if i not in tree_idx]
        # Parity base sign: on the u = +1 sector of 2x2x1, check against Majorana projector identity.
        # Build all 2^9 = 512 gauge sectors by fixing spanning-tree bonds to +1.
        bits = ((np.arange(1 << len(chords))[:, None] >> np.arange(len(chords))) & 1)
        u_all = np.ones((1 << len(chords), n_bonds), dtype=np.float64)
        u_all[:, chords] = 1.0 - 2.0 * bits
        eps_sec = np.empty((len(u_all), n_spins // 2), dtype=np.float64)
        par_sec = np.empty(len(u_all), dtype=np.float64)
        for s_i, u in enumerate(u_all):
            m_blk = np.zeros((8, 8), dtype=np.float64)
            for (a, b, jv), uv in zip(bonds, u):
                m_blk[a // 2, b // 2] += jv * uv
            eps_sec[s_i] = np.sort(np.linalg.svd(m_blk, compute_uv=False))
            par_sec[s_i] = float(np.prod(u)) * float(np.linalg.slogdet(m_blk)[0])
        # The global sign of the parity: only one choice gives the ground energy of the spin Hamiltonian itself.
        e0_spin = _kitaev_ground_energy([(a, b, jv, "zzxyxy"[k % 6]) for k, (a, b, jv) in enumerate(bonds)], n_spins)

        def lowest(par):
            return float(np.min(-np.sum(eps_sec, axis=1) + np.where(par > 0.0, 0.0, 2.0 * eps_sec[:, 0])))

        signs = [sg for sg in (1.0, -1.0) if within(abs(lowest(sg * par_sec) - e0_spin), 1.0e-8)]
        self.assertEqual(len(signs), 1)
        par_sec *= signs[0]

        def energies(par, t_val):
            beta = 1.0 / t_val
            th = np.tanh(beta * eps_sec)
            log_ch = np.sum(np.logaddexp(beta * eps_sec, -beta * eps_sec), axis=1)
            q = par * np.prod(th, axis=1)
            w = np.exp(log_ch - np.max(log_ch))
            # -d ln Z / d beta with Z = sum_sectors (prod 2 cosh + par * prod 2 sinh) / 2
            d_w = w * (np.sum(eps_sec * th, axis=1) + q * np.sum(eps_sec / th, axis=1))
            return float(-np.sum(d_w) / np.sum(w * (1.0 + q)) / n_spins)

        temps = [0.15, 0.55, 1.10, 2.40]
        cpp_hh = equipoise_cpp.KitaevHyperhoneycomb3DCpp(2, 2, 1, jx, jy, jz)
        batches = [
            np.asarray(cpp_hh.thermodynamics_qmc_parallel(temps, n_therm=100, n_sweeps=1000, swap_interval=1, seed=100 + b)["energy_per_spin"], float)
            for b in range(10)
        ]
        for idx_t, t_val in enumerate(temps):
            vals = [float(b[idx_t]) for b in batches]
            u_ref = energies(par_sec, t_val)
            # The negative controls at T = 0.15 are the errors to look for: no parity projection, and the wrong sign.
            wrong = [energies(0.0 * par_sec, t_val), energies(-par_sec, t_val)] if idx_t == 0 else [u_ref * 0.85]
            for bad in wrong:
                assert_falsifiable(
                    lambda ref_v, v_s=vals: within(batch_zscore(v_s, ref_v)["z_normal_equiv"], 3.5),
                    u_ref,
                    bad,
                    what=f"3D hyperhoneycomb QMC energy at T={t_val}",
                )

        # 2. High-temperature 2x2x2 (32-spin) run_experiment(..., solver='majorana_qmc') vs exact 4th-order cumulant & entropy:
        sp_hi = SpinModelSpec(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, Kx=1.2, Ky=0.8, Kz=1.6)
        t_hi = 4.0
        # analytic: exact trivalent spin-1/2 Kitaev cumulants kappa_2/N and kappa_4/N (no 4-bond identity loops exist)
        k2_n = (1.2**2 + 0.8**2 + 1.6**2) / 32.0
        k4_n = -(1.2**4 + 0.8**4 + 1.6**4) / 256.0 - (1.2**2 * 0.8**2 + 0.8**2 * 1.6**2 + 1.6**2 * 1.2**2) / 64.0
        u_hi_2nd = -k2_n / t_hi
        u_hi_4th = u_hi_2nd - k4_n / (6.0 * t_hi**3)
        s_hi_4th = float(np.log(2.0)) - k2_n / (2.0 * t_hi**2) - k4_n / (8.0 * t_hi**4)
        hi_runs = [
            run_experiment(sp_hi, solver="majorana_qmc", temperatures=[2.0, t_hi], n_sweeps=400, seed=200 + b)["observables"]
            for b in range(6)
        ]
        u_hi_mean = float(np.mean([float(r["energy_per_spin"][1]) for r in hi_runs]))
        s_hi_mean = float(np.mean([float(r["entropy_per_spin"][1]) for r in hi_runs]))
        assert_falsifiable(
            lambda ref_u: within(abs(u_hi_mean - ref_u), 5.0e-5),  # analytic: O(T^-5) 6th-cumulant remainder bound at T = 4
            u_hi_4th,
            u_hi_2nd,
            what="3D hyperhoneycomb high-T 4th-cumulant energy",
        )
        assert_falsifiable(
            lambda ref_s: within(abs(s_hi_mean - ref_s), 2.0e-4),  # analytic: high-T ladder Hermite quadrature bound at T = 4
            s_hi_4th,
            float(np.log(2.0)),
            what="3D hyperhoneycomb high-T cumulant entropy",
        )


if __name__ == "__main__":
    unittest.main()
