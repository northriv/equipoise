"""Matsubara-frequency bare / RPA susceptibilities and equal-time correlators."""

import math
import unittest

import numpy as np

from equipoise import fluctuation_dynamic as fd
from equipoise import fluctuation_pairing as fp
from equipoise import verification
from equipoise.multilayer_hubbard import MultilayerHubbardModel


def _bilayer_state(nk=8, kT=0.1, density=1.8):
    return fp.normal_state(fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.0), nk=nk, kT=kT, density=density)


class TestBareMatsubaraSusceptibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _bilayer_state()
        cls.ref = fd.matsubara_bare_susceptibility(cls.ns, n_matsubara=8, method="direct")

    def test_static_limit_and_frequency_symmetry(self):
        static = fp.bare_susceptibility(self.ns).x0
        self.assertLess(float(np.max(np.abs(self.ref.x0[0] - static))), 1e-12)
        # X0(-q, i Omega) = X0(q, i Omega)^T for a real gauge; diagonal elements decrease with Omega.
        n = self.ns.nk[0]
        i = (-np.arange(n)) % n
        flipped = self.ref.x0[:, i][:, :, i]
        self.assertLess(float(np.max(np.abs(flipped - np.swapaxes(self.ref.x0, -1, -2)))), 1e-12)
        diag = np.real(self.ref.x0[:, 3, 2, 0, 0])
        self.assertTrue(np.all(np.diff(diag) < 0))

    def test_fft_converges_to_the_direct_sum_at_second_order(self):
        errs = []
        for nt in (64, 128, 256):
            d = fd.matsubara_bare_susceptibility(self.ns, n_matsubara=8, n_tau=nt)
            errs.append(max(float(np.max(np.abs(d.x0[j] - self.ref.x0[j])) / np.max(np.abs(self.ref.x0[j]))) for j in range(8)))
        self.assertLess(errs[2], 5e-3)
        for a, b in zip(errs[:-1], errs[1:]):
            self.assertAlmostEqual(a / b, 4.0, delta=0.6)
        default = fd.matsubara_bare_susceptibility(self.ns, n_matsubara=8)
        audit = fd.audit_dynamic_susceptibility(default, self.ns)
        self.assertTrue(audit["passed"])
        self.assertLess(audit["static_rel"], 2e-3)
        self.assertLessEqual(default.dtau_times_bandwidth, 0.25)
        with self.assertRaises(ValueError):
            fd.matsubara_bare_susceptibility(self.ns, n_matsubara=8, n_tau=16)

    def test_tail_coefficient_and_sum_rules(self):
        tail = fd.high_frequency_tail_coefficient(self.ns)
        self.assertLess(float(np.max(np.abs(tail - np.conj(np.swapaxes(tail, -1, -2))))), 1e-12)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(tail))), -1e-12)
        big = fd.matsubara_bare_susceptibility(self.ns, n_matsubara=64, method="direct")
        audit = fd.audit_dynamic_susceptibility(big, self.ns)
        self.assertLess(audit["static_rel"], 1e-12)
        self.assertLess(audit["tail_rel"], 0.05)  # Omega^2 X0 -> C2
        self.assertLess(audit["sum_rule_rel"], 2e-3)  # kT sum_j X0(i Omega_j) = chi0(tau = 0)
        self.assertLess(audit["local_sum_rule_abs"], 1e-12)  # n (1 - n) per spin
        self.assertGreater(fd.audit_dynamic_susceptibility(self.ref, self.ns)["tail_rel"], audit["tail_rel"])


class TestMultiOrbitalSite(unittest.TestCase):
    """Pairs of different orbitals on one site: chi0(tau) is not periodic (jump = a commutator)."""

    def test_fft_route_is_second_order_for_orbital_off_diagonal_pairs(self):
        import equipoise as eq

        blocks = {(0, 0, 0): [[0.3, 0.15], [0.15, -0.4]], (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]], (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
                  (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]], (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]]}
        keys = sorted(blocks)
        wtb = eq.WannierTightBinding(num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
                                     h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"])
        ns = fp.normal_state(wtb, nk=6, kT=0.25, density=1.6)
        pairs = fp.same_site_pairs(ns.orbital_site_indices)
        ref = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=4, method="direct")
        self.assertGreater(float(np.max(np.abs(ref.chi_tau0 - ref.chi_tau_beta))), 1e-2)  # the jump exists
        dens = pairs.density_indices()
        self.assertLess(float(np.max(np.abs((ref.chi_tau0 - ref.chi_tau_beta)[:, :, dens, dens]))), 1e-12)  # not for densities
        errs = []
        for nt in (64, 128):
            d = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=4, n_tau=nt)
            errs.append(max(float(np.max(np.abs(d.x0[m] - ref.x0[m])) / np.max(np.abs(ref.x0[m]))) for m in range(4)))
        self.assertLess(errs[1], 3e-3)
        self.assertAlmostEqual(errs[0] / errs[1], 4.0, delta=0.6)  # a periodic transform would give 2 (first order)
        big = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=64, method="direct")
        mid = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=16, method="direct")
        audit_big = fd.audit_dynamic_susceptibility(big, ns)
        audit_mid = fd.audit_dynamic_susceptibility(mid, ns)
        self.assertLess(audit_big["sum_rule_rel"], 1e-3)
        self.assertLess(audit_big["tail_rel"], 0.05)
        self.assertLess(audit_big["tail_rel"], 0.35 * audit_mid["tail_rel"])
        kern = fp.kanamori_kernel([0, 0], 0.8, 0.15)
        e_mid = fd.equal_time_correlations(mid, kern)
        e_big = fd.equal_time_correlations(big, kern)
        self.assertLess(float(np.max(np.abs(e_mid["spin_zz"] - e_big["spin_zz"]))), 5e-4)


def _two_orbital_site_state(kT, nk=6):
    import equipoise as eq

    blocks = {(0, 0, 0): [[0.3, 0.15], [0.15, -0.4]], (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]], (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
              (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]], (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]]}
    keys = sorted(blocks)
    wtb = eq.WannierTightBinding(num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
                                 h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"])
    ns = fp.normal_state(wtb, nk=nk, kT=kT, density=1.6)
    return ns, fp.same_site_pairs(ns.orbital_site_indices)


def _filon_backends():
    mod = fp._try_load_rpa_cpp()
    has = mod is not None and "filon" in getattr(mod, "MATSUBARA_BARE_METHODS", ())
    return (False, True) if has else (False,)


def _max_rel_err(d, ref):
    return max(float(np.max(np.abs(d.x0[m] - ref.x0[m])) / np.max(np.abs(ref.x0[m]))) for m in range(ref.x0.shape[0]))


class TestFilonRoute(unittest.TestCase):
    """`method="filon"`: graded-panel `tau` nodes, exact transform of the interpolant, against the band sum."""

    def test_bilayer_matches_the_direct_sum(self):
        # independent implementation: the band sum (`direct`); the bound 1e-10 is the default `filon_tol`
        ns = _bilayer_state()
        for nb in (8, 64):
            ref = fd.matsubara_bare_susceptibility(ns, n_matsubara=nb, method="direct")
            for use_cpp in _filon_backends():
                d = fd.matsubara_bare_susceptibility(ns, n_matsubara=nb, method="filon", use_cpp=use_cpp)
                self.assertEqual(d.method, "filon")
                self.assertEqual(d.tau_quadrature["backend"], "cpp" if use_cpp else "numpy")
                self.assertLess(_max_rel_err(d, ref), 1e-10, msg=f"nb={nb}, use_cpp={use_cpp}")
        # negative control: the uniform-grid `fft` route (second-order tau error ~1e-3) must fail the bound
        verification.assert_falsifiable(
            lambda d: _max_rel_err(d, ref) < 1e-10,
            fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="filon"),
            fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="fft"),
            what="filon X0 against the band sum at 1e-10",
        )

    def test_orbital_off_diagonal_pairs_without_periodicity(self):
        # same reference and bound as above, for pairs whose chi0(tau) is not beta-periodic
        for kT, nbs in ((0.25, (4, 64)), (0.02, (64,))):
            ns, pairs = _two_orbital_site_state(kT)
            for nb in nbs:
                ref = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=nb, method="direct")
                for use_cpp in _filon_backends():
                    d = fd.matsubara_bare_susceptibility(ns, pairs, n_matsubara=nb, method="filon", use_cpp=use_cpp)
                    self.assertLess(_max_rel_err(d, ref), 1e-10, msg=f"kT={kT}, nb={nb}, use_cpp={use_cpp}")

    def test_node_count_is_global_and_arguments_are_checked(self):
        ns = _bilayer_state()
        d8 = fd.matsubara_bare_susceptibility(ns, n_matsubara=8, method="filon")
        d64 = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="filon")
        self.assertEqual(d8.n_tau, d64.n_tau)  # independent of the frequency window
        self.assertEqual(d8.n_tau, d8.tau_quadrature["n_nodes"])
        cold = fd.matsubara_bare_susceptibility(_bilayer_state(kT=0.02), n_matsubara=8, method="filon")
        self.assertGreater(cold.n_tau, d8.n_tau)
        tight = fd.matsubara_bare_susceptibility(ns, n_matsubara=8, method="filon", filon_tol=1e-12)
        self.assertGreater(tight.n_tau, d8.n_tau)
        self.assertIsInstance(d8.dtau_times_bandwidth, float)
        self.assertGreater(d8.dtau_times_bandwidth, 0.0)
        for use_cpp in _filon_backends():
            win = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="filon", m_start=10, m_count=7, use_cpp=use_cpp)
            np.testing.assert_allclose(win.x0, d64.x0[10:17], rtol=0.0, atol=1e-12 * float(np.max(np.abs(d64.x0))))
            self.assertEqual(win.n_tau, d64.n_tau)
            self.assertEqual(win.dtau_times_bandwidth, d64.dtau_times_bandwidth)
        with self.assertRaises(ValueError):
            fd.matsubara_bare_susceptibility(ns, n_matsubara=8, method="filon", n_tau=64)
        with self.assertRaises(ValueError):
            fd.matsubara_bare_susceptibility(ns, n_matsubara=8, method="filon", filon_tol=0.0)

    def test_static_limit_audits_and_comparison_with_fft(self):
        ns = _bilayer_state()
        ref = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="direct")
        fft = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="fft")
        a_ref = fd.audit_dynamic_susceptibility(ref, ns)
        for use_cpp in _filon_backends():
            d = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="filon", use_cpp=use_cpp)
            a = fd.audit_dynamic_susceptibility(d, ns)
            self.assertTrue(a["passed"])
            self.assertLess(a["static_rel"], 1e-12)
            self.assertAlmostEqual(a["tail_rel"], a_ref["tail_rel"], delta=1e-9)
            self.assertAlmostEqual(a["sum_rule_rel"], a_ref["sum_rule_rel"], delta=1e-9)
            err_filon = _max_rel_err(d, ref)
            err_fft = _max_rel_err(fft, ref)
            # fft's own second-order tau error, ~(dtau W)^2 / 12 = 3.2e-3 with dtau W = 0.195 at the
            # default n_tau (measured 1.1e-3)
            self.assertLess(_max_rel_err(fft, d), 5e-3)
            self.assertGreater(err_fft, 1e3 * err_filon)


class TestEqualTimeCorrelations(unittest.TestCase):
    def test_noninteracting_limit_and_pauli_violation_at_second_order(self):
        ns = _bilayer_state()
        dyn = fd.matsubara_bare_susceptibility(ns, n_matsubara=64, method="direct")
        free = fd.equal_time_correlations(dyn, fp.hubbard_kernel(ns.orbital_site_indices, 0.0))
        n_sigma = dyn.orbital_occupations_per_spin
        self.assertTrue(np.allclose(free["local_moment_sz2"], 0.5 * n_sigma * (1 - n_sigma), atol=1e-12))
        self.assertTrue(np.allclose(free["double_occupancy_from_spin"], n_sigma**2, atol=1e-12))
        self.assertLess(free["pauli_violation"], 1e-12)
        viol = []
        for u in (0.5, 1.0):
            e = fd.equal_time_correlations(dyn, fp.hubbard_kernel(ns.orbital_site_indices, u))
            self.assertGreater(e["local_moment_sz2"][0], free["local_moment_sz2"][0])
            self.assertLess(e["double_occupancy_from_spin"][0], free["double_occupancy_from_spin"][0])
            self.assertLess(e["spin_tail_fraction"], 1e-2)
            viol.append(e["pauli_violation"])
        self.assertAlmostEqual(viol[1] / viol[0], 4.0, delta=0.5)

    def test_unstable_paramagnet_is_refused(self):
        ns = _bilayer_state()
        dyn = fd.matsubara_bare_susceptibility(ns, n_matsubara=4, method="direct")
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fd.matsubara_rpa(dyn, fp.hubbard_kernel(ns.orbital_site_indices, 8.0))

    def test_equal_time_spin_correlations_agree_with_ed_to_first_order_in_u(self):
        """2x2x2 torus: the k mesh with nk = 2 counts each bond twice, so t = 1/2 there equals t = 1 in the cluster."""
        ns = fp.normal_state(fp.layered_stack_wannier(n_layers=2, t=0.5, t_perp=1.2), nk=2, kT=0.02, density=1.5)
        dyn = fd.matsubara_bare_susceptibility(ns, n_matsubara=400, method="direct")
        diffs_rung, diffs_d = [], []
        for u in (0.0, 0.2, 0.4):
            ed = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=u, n_up=3, n_down=3).exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)
            e = fd.equal_time_correlations(dyn, fp.hubbard_kernel(ns.orbital_site_indices, u))
            diffs_rung.append(abs(ed["mean_interlayer_rung_spin_corr"] - 3.0 * e["spin_zz_r"][0, 0, 0, 1]))
            diffs_d.append(abs(float(np.mean(ed["site_double_occupancy"])) - float(e["double_occupancy_from_spin"][0])))
            if u == 0.0:
                self.assertAlmostEqual(ed["mean_intralayer_nn_spin_corr"], 3.0 * e["spin_zz_r"][1, 0, 0, 0], places=4)
        self.assertLess(diffs_rung[0], 1e-4)  # U = 0: only the frequency cutoff and kT
        self.assertGreater(diffs_rung[2], 20 * diffs_rung[0])
        self.assertAlmostEqual(diffs_rung[2] / diffs_rung[1], 4.0, delta=1.0)
        self.assertLess(diffs_d[0], 1e-4)
        self.assertAlmostEqual(diffs_d[2] / max(diffs_d[1], 1e-300), 4.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
