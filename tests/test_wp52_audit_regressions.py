# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP52 (V30-1 to V30-4): critical field with several orbitals, spin-crossover lattice in a field, spin-flop.

Every expected value is a closed formula, a definition or an independent calculation written in this file.
"""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from equipoise import spin_crossover as sco
from equipoise import spin_orbit_pairing as sop
from equipoise import vdw_magnetism as vdw
from equipoise.abinitio import WannierTightBinding
from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T
from equipoise.verification import batch_zscore

SX, SZ = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])


def _two_orbitals(t: tuple, ising: tuple) -> sop.SpinorTightBinding:
    """Two uncoupled orbitals on a square lattice with their own hopping and Ising spin-orbit coupling."""
    hop, soc = np.kron(np.diag([-t[0], -t[1]]), np.eye(2)), 0.5j * np.kron(np.diag(ising), SZ)
    r_h = {(1, 0, 0): hop - soc, (-1, 0, 0): hop + soc, (0, 1, 0): hop, (0, -1, 0): hop}
    wtb = WannierTightBinding(
        num_wann=4,
        r_vectors=np.array(list(r_h)),
        ndegen=np.ones(4, dtype=int),
        h_r_meV=np.array(list(r_h.values()), dtype=complex),
        orbital_site_indices=[0, 0, 1, 1],
        orbital_labels=["a+", "a-", "b+", "b-"],
        spinor=True,
    )
    return sop.SpinorTightBinding(wtb=wtb, num_spatial_orbitals=2, spatial_site_indices=(0, 1), spatial_orbital_labels=("a", "b"))


class TestWP52CriticalField(unittest.TestCase):
    def test_orbital_with_the_highest_transition_temperature_decides(self) -> None:
        kc, ke, mu, n = 20.0, 9.0, -50.0, 16
        both = _two_orbitals((100.0, 55.0), (0.0, 70.0))
        r = sop.compute_ising_pauli_critical_field(both, kT_c0=kc, kT_eval=ke, mu=mu, nk=n)
        k = 2.0 * np.pi * np.arange(n) / n
        e = -110.0 * (np.cos(k)[:, None] + np.cos(k)[None]) - mu

        def chi(h: float, kt: float) -> float:
            g = np.broadcast_to(70.0 * np.sin(k)[:, None], (n, n))
            big = np.sqrt(g * g + h * h)
            th = lambda x: np.tanh(x / 2 / kt)  # noqa: E731
            # analytic: pair (k, -k) with spin quantization axes (-h, 0, g) and (-h, 0, -g): singlet weights g^2/E^2 for equal
            # energies e + s E and h^2/E^2 for e + E with e - E
            eq = sum(th(e + s * big) / (e + s * big) for s in (1, -1)) / 4
            op = (th(e + big) + th(e - big)) / (2 * e) / 2
            return float(np.mean(((g / big) ** 2 * eq + (h / big) ** 2 * op) if h > 0 else sum(th(e + s * g) / (e + s * g) for s in (1, -1)) / 4))

        # analytic: decoupled orbitals have separate gap equations; the narrow band has the larger pair susceptibility
        self.assertLess(abs(r["u_attr_calibrated_meV"] * chi(0.0, kc) - 1.0), 1.0e-9)
        self.assertLess(abs(chi(r["zeeman_hc2_meV"], ke) / chi(0.0, kc) - 1.0), 1.0e-6)

    def test_calibrated_attraction_opens_the_gap_at_the_given_temperature(self) -> None:
        stb = _two_orbitals((100.0, 55.0), (30.0, 0.0))
        u = sop.compute_ising_pauli_critical_field(stb, kT_c0=20.0, mu=-50.0, nk=12)["u_attr_calibrated_meV"]
        gap = [sop.run_spinful_nambu_bdg(stb, pairing_u_attr_meV=u, nk=12, kT=x, mu=-50.0, max_iter=1500).max_gap_meV for x in (18.5, 21.5)]
        # definition: kT_c0 is the transition temperature of the same model
        self.assertGreater(gap[0], 5.0)
        self.assertLess(gap[1], 1.0e-3)


class TestWP52SpinFlop(unittest.TestCase):
    def test_spin_flop_early_in_a_wide_field_interval(self) -> None:
        s, j, k = 1.5, 0.3, 0.01
        b_flop = s * math.sqrt(k * (j - k)) / MUB_MEV_PER_T  # analytic: spin-flop of a bilayer, g mu_B B = 2 S sqrt(K (J - K))
        lay = vdw.VdWLayerSpec(lattice="square", spin_s=s, j1_iso_meV=-0.05, sia_D_meV=-k / (1.0 - 0.5 / s))
        r = vdw.scan_vdw_metamagnetic_field(
            lay, n_layers=2, interlayer_spec=vdw.VdWInterlayerSpec(j_perp_iso_meV=j), fields_T=[0.0, 6.0, 12.0]
        )["transition_fields_T"]
        self.assertEqual(len(r), 1)
        self.assertLess(abs(r[0] - b_flop), 6.0 / 64.0)


class TestWP52SpinCrossoverLattice(unittest.TestCase):
    def _spec(self, s_ls: float, s_hs: float, e0: float, **kw: float) -> sco.LatticeSCOSpec:
        m = sco.SpinCrossoverModel(sco.SpinStateSpec("LS", s_ls, 1, 0.0, 46.0), sco.SpinStateSpec("HS", s_hs, 1, e0, 46.0))
        return sco.LatticeSCOSpec(model=m, l1=2, l2=2, **kw)

    def test_field_with_exchange_against_the_sum_over_the_multiplets(self) -> None:
        t, kt = 10.0, KB_MEV_PER_K * 10.0
        for s_ls, s_hs, b, jm in ((0.0, 2.0, 9.0, 0.5), (0.5, 1.5, -7.0, -0.4), (0.0, 1.0, 5.0, 0.6)):
            ex = sco.exact_enumerate_2d_sco_cluster(self._spec(s_ls, s_hs, 1.0, j_elastic_meV=0.4, j_magnetic_meV=jm), t, field_T=b)
            st = [(0, m) for m in np.arange(-s_ls, s_ls + 1)] + [(1, m) for m in np.arange(-s_hs, s_hs + 1)]
            z = g = a = 0.0
            for cfg in itertools.product(st, repeat=4):
                e = sum(h - 2.0 * MUB_MEV_PER_T * b * m for h, m in cfg)
                for (h1, m1), (h2, m2) in zip(cfg, cfg[1:] + cfg[:1]):
                    e += -0.4 * (2 * h1 - 1) * (2 * h2 - 1) + jm * h1 * h2 * m1 * m2 / s_hs**2
                w = math.exp(-e / kt)
                z, g, a = z + w, g + w * sum(h for h, _ in cfg) / 4, a + w * abs(sum(h * m for h, m in cfg)) / 4 / s_hs
            # analytic: sum over all states of four ions, written here
            self.assertAlmostEqual(ex["gamma_hs"], g / z, places=12)
            self.assertAlmostEqual(ex["abs_m_uniform"], a / z, places=12)

    def test_nine_free_ions_in_several_blocks(self) -> None:
        m = sco.SpinCrossoverModel(sco.SpinStateSpec("LS", 0.0, 1, 0.0, 46.0), sco.SpinStateSpec("HS", 2.0, 1, 1.0, 46.0))
        t, b = 6.0, 8.0
        ex = sco.exact_enumerate_2d_sco_cluster(sco.LatticeSCOSpec(model=m, l1=3, l2=3), t, field_T=b)
        ms = np.arange(-2.0, 3.0)
        w = np.exp(-(1.0 - 2.0 * MUB_MEV_PER_T * b * ms) / KB_MEV_PER_K / t)
        g, m1, m2 = (float(np.sum(x * w) / (1.0 + np.sum(w))) for x in (1.0, ms / 2, ms**2 / 4))
        # definition: independent sites are free ions
        self.assertAlmostEqual(ex["gamma_hs"], g, places=12)
        self.assertAlmostEqual(ex["m_uniform_sq"], (m2 + 8 * m1**2) / 9, places=12)

    def test_monte_carlo_with_field_and_exchange(self) -> None:
        sp, temps = self._spec(0.0, 2.0, 3.0, j_elastic_meV=0.5, j_magnetic_meV=0.8), [15.0, 25.0, 40.0]
        mc = sco.run_2d_spin_crossover_mc(sp, temps, field_T=10.0, n_therm=500, n_sweeps=4800, n_bins=12, seed=3)
        ex = [sco.exact_enumerate_2d_sco_cluster(sp, x, field_T=10.0) for x in temps]
        for i in range(3):
            self.assertLessEqual(batch_zscore(mc.gamma_hs_bins[:, i], ex[i]["gamma_hs"])["z"], 4.0)
            self.assertLessEqual(batch_zscore(mc.m_uniform_sq_bins[:, i], ex[i]["m_uniform_sq"])["z"], 4.0)
            self.assertLessEqual(batch_zscore(mc.m_staggered_sq_bins[:, i], ex[i]["m_staggered_sq"])["z"], 4.0)


if __name__ == "__main__":
    unittest.main()
