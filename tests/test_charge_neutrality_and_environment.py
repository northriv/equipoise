# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Defect charge states and the charged environment of NV^- (`equipoise.charge_neutrality`,
`equipoise.charge_environment`, and their use in `simulate_nv_p1_static_spectrum`):
  - self-consistent Fermi level: single compensated donor (analytic), diamond N/NV presets,
    DFT formation-energy input equivalent to transition levels, and refusal when neutrality is impossible,
  - NV^- Stark coupling: 2 d_perp |E_perp| splitting at B = 0, axial shift, C3v invariance,
  - point-charge field, nearest-donor pairing (nearest-neighbour statistics), Coulomb freeze-out limits,
  - the P1-bath spectrum: B = 0 Stark splitting from N_s^+ partners, depletion of the nearest P1 shell,
    first-order vs. mean-field far bath at B = 0, and the enumerate-method guard.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.single_ion import spin_matrices

_KT_300_EV = 8.617333262e-5 * 300.0
_N_PER_NM3_PER_PPM = 1.0e-6 * 8.0 / 0.356683**3


def _weighted_percentile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    i = np.argsort(x)
    cw = np.cumsum(w[i]) / np.sum(w)
    return float(x[i][np.searchsorted(cw, q / 100.0)])


class TestChargeNeutrality(unittest.TestCase):
    def test_single_compensated_donor_matches_analytic_fermi_level(self):
        nd, na, e_d = eq.ppm_to_cm3(100.0), eq.ppm_to_cm3(1.0), 3.77
        donor = eq.ChargeStateDefect.from_transition_levels("D", nd, {(1, 0): e_d}, degeneracy={0: 2.0, 1: 1.0})
        acceptor = eq.ChargeStateDefect("A", na, {-1: 0.0})
        sol = eq.solve_charge_neutrality([donor, acceptor], band_gap_eV=5.47)
        # N_D^+ = N_A  =>  E_F = E_d + kT ln[(g+/g0) (N_D - N_A) / N_A]
        expect = e_d + _KT_300_EV * math.log(0.5 * (nd - na) / na)
        self.assertAlmostEqual(sol["fermi_level_eV"], expect, delta=1.0e-6)
        self.assertAlmostEqual(sol["charge_concentrations_cm3"]["D"][1] / na, 1.0, delta=1.0e-6)
        self.assertLess(abs(sol["net_charge_cm3"]), 1.0e-6 * na)

    def test_diamond_nitrogen_and_nv_presets(self):
        sol = eq.solve_charge_neutrality(eq.diamond_nitrogen_nv_defects(100.0, 1.0), band_gap_eV=5.47,
                                         effective_dos_cm3=(5.0e19, 2.0e19))
        self.assertGreater(sol["charge_fractions"]["NV"][-1], 0.999)
        self.assertAlmostEqual(sol["charge_fractions"]["N_s"][1], 0.01, delta=1.0e-4)
        # Fewer donors than NV: half of the NV stay neutral; E_F pinned at NV(0/-) + kT ln(g-/g0).
        sol2 = eq.solve_charge_neutrality(eq.diamond_nitrogen_nv_defects(1.0, 2.0), band_gap_eV=5.47)
        self.assertAlmostEqual(sol2["charge_fractions"]["NV"][-1], 0.5, delta=1.0e-3)
        # f-/f0 = (g-/g0) exp[(E_F - eps)/kT] = 1  =>  E_F = eps + kT ln(g0/g-)
        self.assertAlmostEqual(sol2["fermi_level_eV"], 2.7 + _KT_300_EV * math.log(4.0 / 3.0), delta=1.0e-3)

    def test_formation_energy_input_equals_transition_levels(self):
        form = eq.compute_defect_formation_energies(
            bulk_energy_eV=0.0, vbm_eV=0.0, band_gap_eV=5.0,
            charge_state_runs={1: {"total_energy_eV": 0.0}, 0: {"total_energy_eV": 3.0},
                               -1: {"total_energy_eV": 7.5}},
        )
        a = eq.ChargeStateDefect.from_formation_energies("X", 1.0e17, form)
        b = eq.ChargeStateDefect.from_transition_levels("X", 1.0e17, {(1, 0): 3.0, (0, -1): 4.5})
        for ef in (2.0, 3.0, 3.8, 4.5, 4.9):
            fa, fb = a.fractions(ef, 300.0), b.fractions(ef, 300.0)
            for q in (1, 0, -1):
                self.assertAlmostEqual(fa[q], fb[q], places=12)

    def test_refuses_when_neutrality_is_impossible(self):
        only_acceptor = eq.ChargeStateDefect("A", 1.0e17, {-1: 0.0})
        with self.assertRaises(ValueError):
            eq.solve_charge_neutrality([only_acceptor], band_gap_eV=5.47)


class TestStarkAndPlacement(unittest.TestCase):
    def setUp(self):
        sd = spin_matrices(1.0)
        self.s = [sd[k] for k in ("Sx", "Sy", "Sz")]
        self.h0 = 2870.0 * (self.s[2] @ self.s[2] - (2.0 / 3.0) * np.eye(3))

    def _levels(self, e, b_T=(0.0, 0.0, 0.0)):
        hz = 2.0028 * 13.99624493 * sum(b_T[a] * self.s[a] for a in range(3))
        return np.linalg.eigvalsh(self.h0 + hz + eq.nv_stark_hamiltonian_MHz(e, self.s))

    def test_stark_splitting_shift_and_c3v_invariance(self):
        for e in ((1.0e5, 0.0, 0.0), (0.0, 1.0e5, 0.0)):
            w = self._levels(e)
            self.assertAlmostEqual(w[2] - w[1], 2.0 * 17.0e-6 * 1.0e5, delta=1.0e-6)
        w = self._levels((0.0, 0.0, 1.0e5))
        self.assertAlmostEqual(w[1] - w[0], 2870.0 + 0.35e-6 * 1.0e5, delta=1.0e-6)
        # Rotating E and B together by 120 deg about the NV axis leaves the spectrum unchanged.
        c, s = math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        e, b = np.array([3.0e5, 1.0e5, 2.0e4]), np.array([0.004, 0.0015, 0.002])
        np.testing.assert_allclose(self._levels(rot @ e, rot @ b), self._levels(e, b), atol=1.0e-8)
        c1, s1 = math.cos(1.0), math.sin(1.0)
        rot1 = np.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]])
        self.assertGreater(np.max(np.abs(self._levels(rot1 @ e, rot1 @ b) - self._levels(e, b))), 1.0e-6)

    def test_point_charge_field(self):
        f = eq.electric_field_V_per_cm(np.array([[10.0, 0.0, 0.0]]), np.array([1.0]))
        np.testing.assert_allclose(f, [-1.439964547 / (5.7 * 100.0) * 1.0e7, 0.0, 0.0], rtol=1.0e-9)

    def test_nearest_donor_pairs_follow_nearest_neighbour_statistics(self):
        rng = np.random.default_rng(11)
        n_nm3 = 101.0 * _N_PER_NM3_PER_PPM
        envs = {m: eq.ChargeEnvironment(acceptor_ppm=1.0, model=m) for m in ("nearest_donor", "uncorrelated")}
        d, field = {m: [] for m in envs}, {m: [] for m in envs}
        for _ in range(400):
            for m, env in envs.items():
                cfg = eq.sample_charge_configuration(100.0, env, rng, radius_nm=26.0)
                d[m].append(cfg["nearest_ionized_donor_nm"])
                field[m].append(np.linalg.norm(cfg["electric_field_V_per_cm"]))
        mean_nn = math.gamma(4.0 / 3.0) * (4.0 * math.pi * n_nm3 / 3.0) ** (-1.0 / 3.0)
        self.assertAlmostEqual(np.mean(d["nearest_donor"]) / mean_nn, 1.0, delta=0.05)
        r_med = (3.0 * math.log(2.0) / (4.0 * math.pi * n_nm3)) ** (1.0 / 3.0)
        e_partner = 1.439964547 / (5.7 * r_med**2) * 1.0e7
        self.assertAlmostEqual(np.median(field["nearest_donor"]) / e_partner, 1.0, delta=0.15)
        self.assertGreater(np.median(field["nearest_donor"]) / np.median(field["uncorrelated"]), 5.0)

    def test_coulomb_freeze_out_limits(self):
        rng = np.random.default_rng(5)
        out = {}
        for t_f in (5.0, 1.0e6):
            env = eq.ChargeEnvironment(acceptor_ppm=1.0, model="coulomb_equilibrium", freeze_out_temperature_K=t_f)
            cfgs = [eq.sample_charge_configuration(100.0, env, rng, radius_nm=26.0) for _ in range(200)]
            out[t_f] = (np.mean([c["nearest_ionized_donor_nm"] for c in cfgs]),
                        np.mean([c["anneal_energy_change_eV"] for c in cfgs]))
        n_nm3 = 101.0 * _N_PER_NM3_PER_PPM
        mean_nn = math.gamma(4.0 / 3.0) * (4.0 * math.pi * n_nm3 / 3.0) ** (-1.0 / 3.0)
        self.assertLessEqual(out[5.0][1], 1.0e-12)  # cold anneal only lowers the Coulomb energy
        self.assertAlmostEqual(out[5.0][0] / mean_nn, 1.0, delta=0.06)
        self.assertGreater(out[1.0e6][0], 2.0 * mean_nn)  # hot: donors ionized at random
        with self.assertRaises(ValueError):
            eq.ChargeEnvironment(acceptor_ppm=1.0, model="coulomb_equilibrium")

    def test_environment_from_neutrality(self):
        sol = eq.solve_charge_neutrality(eq.diamond_nitrogen_nv_defects(100.0, 30.0), band_gap_eV=5.47)
        p1, env = eq.charge_environment_from_neutrality(sol, model="uncorrelated")
        self.assertAlmostEqual(p1, 70.0, delta=1.0e-3)
        self.assertAlmostEqual(env.acceptor_ppm, 30.0, delta=1.0e-3)
        self.assertEqual(env.model, "uncorrelated")

    def test_uncorrelated_compensating_donor_respects_min_distance_and_lattice(self):
        from equipoise.p1_bath import _nearest_diamond_site_nm

        rng = np.random.default_rng(19)
        env = eq.ChargeEnvironment(acceptor_ppm=0.0, model="uncorrelated")
        for _ in range(80):
            cfg = eq.sample_charge_configuration(0.0, env, rng, radius_nm=1.5, min_distance_nm=0.8)
            self.assertEqual(cfg["ionized_donor_sites_nm"].shape, (1, 3))
            d = cfg["nearest_ionized_donor_nm"]
            self.assertGreaterEqual(d, 0.8 - 1.0e-9)
            self.assertLessEqual(d, 1.5 + 1.0e-9)
            site = cfg["ionized_donor_sites_nm"][0]
            np.testing.assert_allclose(_nearest_diamond_site_nm(site[None, :])[0], site, atol=1.0e-12)
        # Verify caller RNG stream consumption matches the 2-draw (normal(3), random()) contract
        rng_a = np.random.default_rng(77)
        _ = eq.sample_charge_configuration(0.0, env, rng_a, radius_nm=5.0, min_distance_nm=0.4)
        tail_a = rng_a.random(4)
        rng_b = np.random.default_rng(77)
        from equipoise.p1_bath import sample_p1_sites_nm

        _, _ = sample_p1_sites_nm(0.0, rng_b, radius_nm=5.0, min_distance_nm=0.4)
        _ = rng_b.normal(size=3)
        _ = rng_b.random()
        tail_b = rng_b.random(4)
        np.testing.assert_allclose(tail_a, tail_b, atol=0.0)


class TestP1BathWithCharges(unittest.TestCase):
    def test_zero_field_spectrum_is_split_by_partner_fields(self):
        env = eq.ChargeEnvironment(acceptor_ppm=50.0)
        r = eq.simulate_nv_p1_static_spectrum(
            50.0, (0.0, 0.0, 0.0), method="monte_carlo", n_configurations=300, host_nitrogen=None,
            charge_environment=env, seed=3,
        )
        self.assertEqual(r["far_field"], "mean_field")
        e_perp = np.linalg.norm(r["electric_field_V_per_cm"][:, :2], axis=1)
        half_split = 17.0e-6 * np.median(e_perp)
        med = _weighted_percentile(np.abs(r["stick_freqs_MHz"] - 2870.0), r["stick_weights"], 50.0)
        self.assertGreater(half_split, 5.0)  # Stark splitting dominates the ~1 MHz P1 width here
        self.assertAlmostEqual(med / half_split, 1.0, delta=0.08)

    def test_partner_donor_depletes_nearest_p1_shell(self):
        env = eq.ChargeEnvironment(acceptor_ppm=1.0)
        r = eq.simulate_nv_p1_static_spectrum(
            100.0, (0.0, 0.0, 0.3), method="monte_carlo", n_configurations=1500, host_nitrogen=None,
            charge_environment=env, seed=4, exact_pair_radius_nm=1.5, min_distance_nm=0.5,
        )
        lam = 101.0 * _N_PER_NM3_PER_PPM * (4.0 / 3.0) * math.pi * (1.5**3 - 0.5**3)
        # The nearest nitrogen is the NV's own N_s^+: a P1 is inside the shell only if >= 2 nitrogens are.
        expect = 1.0 - math.exp(-lam) * (1.0 + lam)
        self.assertAlmostEqual(r["exact_pair_fraction"], expect, delta=0.012)
        self.assertLess(r["exact_pair_fraction"], 0.3 * (1.0 - math.exp(-lam * 100.0 / 101.0)))

    def test_zero_field_first_order_agrees_with_mean_field_or_refuses(self):
        # Without 14N the m_S = +-1 doublet is exactly degenerate and S_z-diagonal: first order is exact.
        kw = dict(method="monte_carlo", n_configurations=300, host_nitrogen=None, seed=8, intrinsic_fwhm_MHz=0.5)
        a = eq.simulate_nv_p1_static_spectrum(20.0, (0.0, 0.0, 0.0), **kw)
        b = eq.simulate_nv_p1_static_spectrum(20.0, (0.0, 0.0, 0.0), far_field="mean_field", **kw)
        self.assertEqual(a["far_field"], "first_order")
        self.assertIsNone(b["shift_samples_MHz"])
        area = float(np.sum(a["line_strength"]))
        self.assertLess(float(np.sum(np.abs(a["line_strength"] - b["line_strength"]))) / area, 0.02)
        # With 14N, A_perp mixes |+1, 0> and |-1, 0> at second order (~kHz): first order is refused.
        kw["host_nitrogen"] = "14N"
        with self.assertRaises(eq.SolverRefusalError) as ctx:
            eq.simulate_nv_p1_static_spectrum(20.0, (0.0, 0.0, 0.0), **kw)
        self.assertLess(ctx.exception.structured["sz_coupled_gap_MHz"], 0.01)
        with self.assertRaises(eq.SolverRefusalError):
            eq.simulate_nv_p1_static_spectrum(20.0, (0.0, 0.0, 0.0), intrinsic_fwhm_MHz=0.5)
        eq.simulate_nv_p1_static_spectrum(20.0, (0.0, 0.0, 0.0), far_field="mean_field", **kw)

    def test_enumerate_refuses_charge_environment(self):
        with self.assertRaises(ValueError):
            eq.simulate_nv_p1_static_spectrum(10.0, (0.0, 0.0, 0.3), charge_environment=eq.ChargeEnvironment(1.0))
        with self.assertRaises(ValueError):
            eq.simulate_nv_p1_static_spectrum(10.0, (0.0, 0.0, 0.3), far_field="mean_field")


if __name__ == "__main__":
    unittest.main()
