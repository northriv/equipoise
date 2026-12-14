"""Frequency-dependent linearized Eliashberg equation on the Fermi surface."""

import math
import types
import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_dynamic as fd
from equipoise import fluctuation_eliashberg as fe
from equipoise import fluctuation_pairing as fp
from equipoise.abinitio import rotate_four_index_coulomb_tensor


def _einstein(lam0, kT, n):
    om = 2.0 * math.pi * kT * np.arange(2 * n)
    lam = lam0 / (1.0 + om * om)  # Omega_E = 1
    return fe.solve_linearized_eliashberg([1.0], -lam[:, None, None], normal_kernel=lam[:, None, None], kT=kT, n_matsubara=n, n_eig=1, method="dense")[0]


class TestSolverOnKnownKernels(unittest.TestCase):
    def test_einstein_phonon_strong_coupling_limit(self):
        # Allen-Dynes: T_c = 0.1827 Omega_E sqrt(lambda) for lambda -> infinity
        for lam0, tol in ((50.0, 1e-3), (800.0, 1e-4)):
            sol = _einstein(lam0, 0.1827 * math.sqrt(lam0), 64)
            self.assertAlmostEqual(sol.eigenvalues[0], 1.0, delta=tol)
            # the sum telescopes: Z(omega_0) = 1 + lambda(0) - lambda(Omega_N)
            lam_cut = lam0 / (1.0 + (2.0 * math.pi * 0.1827 * math.sqrt(lam0) * 64) ** 2)
            self.assertAlmostEqual(sol.z[0, 0], 1.0 + lam0 - lam_cut, places=9)
        self.assertAlmostEqual(_einstein(800.0, 0.1827 * math.sqrt(800.0), 256).eigenvalues[0], _einstein(800.0, 0.1827 * math.sqrt(800.0), 64).eigenvalues[0], places=6)

    def test_einstein_phonon_weak_coupling_tc(self):
        # lambda = 1, mu* = 0: the eigenvalue crosses 1 at T_c / Omega_E = 0.1147 (McMillan's fit gives 0.104).
        # snapshot: 0.1147 is this solver's own crossing, not an independent reference; the bracket [0.110, 0.120]
        # is a regression check. The independent checks are the strong-coupling limit and telescoping Z above.
        self.assertGreater(_einstein(1.0, 0.110, 128).eigenvalues[0], 1.0)
        self.assertLess(_einstein(1.0, 0.120, 128).eigenvalues[0], 1.0)

    def test_static_kernel_factorizes_and_lanczos_matches_dense(self):
        rng = np.random.default_rng(1)
        n, big_n = 12, 16
        w = rng.uniform(0.5, 1.5, n)
        g = rng.standard_normal((n, n))
        g = 0.5 * (g + g.T)
        ref = np.sort(np.linalg.eigvalsh(-np.sqrt(w)[:, None] * g * np.sqrt(w)[None, :]))[::-1][:4]
        static = np.broadcast_to(g, (2 * big_n, n, n))
        dense, info = fe.solve_linearized_eliashberg(w, static, kT=0.05, n_matsubara=big_n, method="dense")
        self.assertTrue(np.allclose(dense.eigenvalues, fe.static_log_factor(big_n) * ref, atol=1e-11))
        self.assertTrue(np.allclose(dense.phi[0], dense.phi[0, :1], atol=1e-9))  # frequency independent
        self.assertEqual(info["pairing_tail_fraction"], 0.0)
        om = np.arange(2 * big_n)
        dyn_k = g[None] / (1.0 + 0.3 * om**2)[:, None, None]
        dyn_v = np.abs(g)[None] / (1.0 + 0.3 * om**2)[:, None, None]
        d, _ = fe.solve_linearized_eliashberg(w, dyn_k, normal_kernel=dyn_v, kT=0.05, n_matsubara=big_n, method="dense")
        l, _ = fe.solve_linearized_eliashberg(w, dyn_k, normal_kernel=dyn_v, kT=0.05, n_matsubara=big_n, method="lanczos")
        self.assertTrue(np.allclose(l.eigenvalues, d.eigenvalues, atol=1e-10))
        self.assertTrue(np.allclose(np.abs(l.phi[0]), np.abs(d.phi[0]), atol=1e-8))
        self.assertGreater(float(np.min(d.z)), 1.0)
        self.assertLess(float(np.max(l.residuals)), 1e-8)

    def test_tail_extrapolation_of_missing_bosonic_frequencies(self):
        big_n = 32
        om = np.arange(2 * big_n, dtype=float)
        full = (-1.0 / (1.0 + 0.05 * om**2))[:, None, None]
        exact, _ = fe.solve_linearized_eliashberg([1.0], full, kT=0.1, n_matsubara=big_n, n_eig=1, method="dense")
        cut, info = fe.solve_linearized_eliashberg([1.0], full[:24], kT=0.1, n_matsubara=big_n, n_eig=1, method="dense")
        self.assertGreater(info["pairing_tail_fraction"], 0.0)
        self.assertAlmostEqual(cut.eigenvalues[0] / exact.eigenvalues[0], 1.0, delta=2e-3)


class TestVerticesFromRPA(unittest.TestCase):
    def test_single_band_normal_vertex_formula(self):
        ns = fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0), nk=16, kT=0.08, density=0.88)
        u = 1.5
        kern = fp.hubbard_kernel(ns.orbital_site_indices, u)
        dyn = fd.matsubara_bare_susceptibility(ns, n_matsubara=3, method="direct")
        fs = fp.fermi_surface(ns, nk_fs=8)
        for m in range(3):
            vz = fe.projected_normal_vertex(fs, dyn.x0[m], kern)
            x0 = fp._bilinear(dyn.x0[m], fs.k[:, None, :] - fs.k[None, :, :])[..., 0, 0]
            expect = u * u * (1.5 * x0 / (1 - u * x0) + 0.5 * x0 / (1 + u * x0) - x0)
            self.assertLess(float(np.max(np.abs(vz - expect))), 1e-12)
        self.assertGreater(float(np.min(np.real(fe.projected_normal_vertex(fs, dyn.x0[0], kern)))), 0.0)

    def test_normal_vertex_is_invariant_under_complex_orbital_rotation(self):
        blocks = {(0, 0, 0): [[0.3, 0.15], [0.15, -0.4]], (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]], (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
                  (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]], (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]]}
        keys = sorted(blocks)
        wtb = eq.WannierTightBinding(num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
                                     h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"])
        th = 0.4
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, np.exp(0.7j)])
        tensor = eq.build_kanamori_four_index_tensor(2, 1.2, 0.2)
        out = []
        for w, t4 in ((wtb, tensor), (wtb.apply_local_orbital_gauge({0: rot}), rotate_four_index_coulomb_tensor(tensor, rot))):
            ns = fp.normal_state(w, nk=6, kT=0.2, density=1.6)
            kern = fp.local_interaction_kernel(ns.orbital_site_indices, {0: t4})
            dyn = fd.matsubara_bare_susceptibility(ns, kern.pairs, n_matsubara=2, method="direct")
            pts = [(0, 1), (2, 3), (4, 1), (5, 5)]
            fake = types.SimpleNamespace(size=len(pts), k=np.array([[i / 6, j / 6] for i, j in pts]), evec=np.array([ns.evecs[i, j, :, 0] for i, j in pts]))
            out.append([fe.projected_normal_vertex(fake, dyn.x0[m], kern) for m in range(2)])
        for m in range(2):
            self.assertLess(float(np.max(np.abs(out[0][m] - out[1][m]))), 1e-10)
            self.assertGreater(float(np.max(np.abs(out[0][m]))), 1e-3)

    def test_multi_orbital_interorbital_normal_vertex_matches_conserving_subtraction(self):
        blocks = {
            (0, 0, 0): [[0.2, 0.0], [0.0, -0.3]],
            (1, 0, 0): [[-1.0, 0.0], [0.0, -0.6]],
            (-1, 0, 0): [[-1.0, 0.0], [0.0, -0.6]],
            (0, 1, 0): [[-0.8, 0.0], [0.0, -0.5]],
            (0, -1, 0): [[-0.8, 0.0], [0.0, -0.5]],
        }
        keys = sorted(blocks)
        wtb = eq.WannierTightBinding(
            num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"],
        )
        ns = fp.normal_state(wtb, nk=6, kT=0.25, density=1.7)
        u_p = 0.25
        kern = fp.kanamori_kernel([0, 0], 0.0, 0.0, U_prime=u_p)
        dyn = fd.matsubara_bare_susceptibility(ns, kern.pairs, n_matsubara=2, method="direct")
        fake = types.SimpleNamespace(
            size=2,
            k=np.array([[1 / 6, 2 / 6], [4 / 6, 1 / 6]]),
            evec=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        )
        p_10 = next(idx for idx in range(kern.pairs.size) if int(kern.pairs.first[idx]) == 1 and int(kern.pairs.second[idx]) == 0)
        us_10 = kern.u_spin[p_10, p_10]
        uc_10 = kern.u_charge[p_10, p_10]
        self.assertAlmostEqual(complex(us_10), complex(u_p), places=12)
        self.assertAlmostEqual(complex(uc_10), complex(-u_p), places=12)
        for m in range(2):
            vz = fe.projected_normal_vertex(fake, dyn.x0[m], kern)
            x10 = fp._bilinear(dyn.x0[m], fake.k[:1, None, :] - fake.k[None, 1:, :])[0, 0, p_10, p_10]
            expect = (
                1.5 * (us_10 ** 2) * (x10 / (1.0 - us_10 * x10) - 0.5 * x10)
                + 0.5 * (uc_10 ** 2) * (x10 / (1.0 + uc_10 * x10) - 0.5 * x10)
            )
            self.assertAlmostEqual(complex(vz[0, 1]), complex(expect), places=12)


class TestDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0), nk=16, kT=0.08, density=0.88)
        k0 = fp.hubbard_kernel(cls.ns.orbital_site_indices, 1.0)
        cls.kern, _ = fp.scale_kernel_to_stoner(fp.bare_susceptibility(cls.ns).x0, k0, 0.9)
        cls.res = fe.run_linearized_eliashberg(cls.ns, cls.kern, n_matsubara=8, nk_fs=12)

    def test_static_vertex_reproduces_the_static_gap_equation(self):
        r = self.res
        self.assertLess(r["static_limit_error_rel"], 1e-10)
        self.assertEqual(r["classification_static"][0]["irrep"], "B1g")
        self.assertAlmostEqual(r["eigenvalues_static_without_z"][0], r["static_log_factor"] * r["static_gap_equation_eigenvalues"][0], places=10)

    def test_retardation_and_mass_renormalization_reduce_the_eigenvalue(self):
        r = self.res
        self.assertEqual(r["classification"][0]["irrep"], "B1g")
        self.assertLess(r["eigenvalues"][0], r["eigenvalues_dynamic_without_z"][0])
        self.assertLess(r["eigenvalues_dynamic_without_z"][0], r["eigenvalues_static_without_z"][0])
        self.assertGreater(r["z_lowest_frequency"]["min"], 1.0)
        self.assertLess(r["max_vertex_imaginary_part"], 1e-10)
        self.assertTrue(r["dynamic_audit"]["passed"])
        self.assertTrue(r["tc_claim_refused"])
        self.assertEqual(r["warnings"], [])

    def test_matsubara_cutoff_dependence_is_small_for_d_wave(self):
        fine = fe.run_linearized_eliashberg(self.ns, self.kern, n_matsubara=16, nk_fs=12, classify=False)
        self.assertAlmostEqual(fine["eigenvalues"][0] / self.res["eigenvalues"][0], 1.0, delta=0.03)
        # the static-vertex eigenvalue grows with the cutoff like the logarithm L
        self.assertAlmostEqual(fine["eigenvalues_static_without_z"][0] / self.res["eigenvalues_static_without_z"][0], fe.static_log_factor(16) / fe.static_log_factor(8), places=9)

    def test_channel_profiles_and_critical_mode(self):
        r = self.res
        prof = r["channel_profiles"]
        lead = prof[0]
        self.assertEqual(lead["irrep"], "B1g")
        # lambda_m[0] is the static eigenvalue; the frequency-dependent part decays monotonically
        self.assertAlmostEqual(lead["lambda_m"][0], lead["lambda_static"], places=10)
        self.assertAlmostEqual(lead["lambda_static"], r["static_gap_equation_eigenvalues"][0], places=10)
        self.assertTrue(np.all(np.diff(lead["lambda_m"]) < 0))
        self.assertGreater(lead["retention_at_first_boson"], 0.0)
        self.assertLess(lead["retention_at_first_boson"], 1.0)
        self.assertAlmostEqual(lead["lambda_bare_part"], 0.0, places=10)  # on-site U has no d-wave projection
        self.assertGreater(lead["z_seen"], 1.0)
        self.assertEqual(len({(p["irrep"], bool(p["is_s_plus_minus"])) for p in prof}), len(prof))
        mode = r["critical_spin_mode"]
        self.assertAlmostEqual(mode["alpha_spin"], 0.9, places=3)  # from the FFT bubble (tau-grid error ~3e-4)
        self.assertGreater(mode["gamma"], 0.0)
        self.assertIn("overweighted", r["static_ranking_caveat"])
        self.assertEqual(len(r["eigenvalues_static_with_z"]), len(r["eigenvalues_static_without_z"]))
        self.assertLess(r["eigenvalues_static_with_z"][0], r["eigenvalues_static_without_z"][0])

    def test_static_weight_of_the_critical_mode_grows_while_its_width_shrinks(self):
        k0 = fp.hubbard_kernel(self.ns.orbital_site_indices, 1.0)
        x0 = fp.bare_susceptibility(self.ns).x0
        dyn = fd.matsubara_bare_susceptibility(self.ns, n_matsubara=2, method="direct")
        rows = [fd.leading_spin_mode_width(dyn, fp.scale_kernel_to_stoner(x0, k0, a)[0]) for a in (0.6, 0.8, 0.95)]
        chi = [m["chi_static"] for m in rows]
        gam = [m["gamma"] for m in rows]
        self.assertTrue(chi[0] < chi[1] < chi[2])
        self.assertTrue(gam[0] > gam[1] > gam[2])
        # chi ~ 1 / (1 - alpha), Gamma ~ (1 - alpha): the product varies far less than either factor
        self.assertLess(max(c * g for c, g in zip(chi, gam)) / min(c * g for c, g in zip(chi, gam)), 0.5 * chi[2] / chi[0])
        self.assertEqual(rows[0]["q_frac"], rows[2]["q_frac"])
        res = fp.run_fluctuation_pairing(fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0), kT=0.08, density=0.88, hubbard_u=1.0, nk=16, nk_fs=12, energy_unit="t")
        self.assertIn("run_linearized_eliashberg", res.certificate.to_dict()["static_ranking_caveat"])

    def test_unstable_paramagnet_is_refused(self):
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx:
            fe.run_linearized_eliashberg(self.ns, fp.hubbard_kernel(self.ns.orbital_site_indices, 6.0), n_matsubara=4, nk_fs=8)
        self.assertEqual(ctx.exception.structured["reason"], "stoner_unstable")


if __name__ == "__main__":
    unittest.main()
