"""Matsubara-frequency bare / RPA susceptibilities and equal-time correlators."""

import math
import unittest

import numpy as np

from equipoise import fluctuation_dynamic as fd
from equipoise import fluctuation_pairing as fp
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
