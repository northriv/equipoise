# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
NV^- ground-state spin-stress coupling (`equipoise.nv_stress`) and its use in the NV models:
  - hydrostatic dD/dP = 14.58 MHz/GPa with no splitting; [001] and [111] uniaxial symmetry patterns,
  - hybrid (crystal-frame) form == NV-frame form of Udvarhelyi et al. for all four orientations;
    the Hsieh et al. set reproduces their NV-frame alpha2, beta2; C3 and mirror invariance,
  - diamond Hooke's law (bulk modulus) and the coupling fit from ZFS tensors,
  - no double counting: a supplied (e.g. DFT) ZFS needs its reference stress; only the increment is
    added; DFT-fitted couplings used with the experimental D (Delta method),
  - p1_bath: stressed bare lines, lattice compression broadens the bath as 1/volume, orientation
    equivalence under [001] stress; optical-cycle CW dips at the stressed lines.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq

_DDP = 14.58  # MHz/GPa, hydrostatic (Doherty et al. 2014)


def _g_params(p):
    """Udvarhelyi NV-frame stress couplings from the hybrid set (inverse of their Table II relations)."""
    return {
        "g41": p["a1"] - p["a2"], "g43": p["a1"] + 2.0 * p["a2"],
        "g15": -4.0 * (p["b"] + p["c"]), "g16": (8.0 * p["b"] - 4.0 * p["c"]) / math.sqrt(2.0),
        "g25": -4.0 * (p["d"] + p["e"]), "g26": (8.0 * p["d"] - 4.0 * p["e"]) / math.sqrt(2.0),
    }


def _set(name):
    return {k: v[0] for k, v in eq.NV_STRESS_PARAMETER_SETS[name].items()}


class TestSpinStressCoupling(unittest.TestCase):
    def test_hydrostatic_shift_without_splitting(self):
        for k in range(4):
            m = eq.nv_stress_couplings_MHz(eq.hydrostatic_stress_GPa(10.0), k)
            self.assertAlmostEqual(m["M_z"], 10.0 * _DDP, delta=1.0e-9)
            self.assertAlmostEqual(m["M_perp"], 0.0, delta=1.0e-12)
            self.assertAlmostEqual(math.hypot(m["N_x"], m["N_y"]), 0.0, delta=1.0e-12)

    def test_uniaxial_symmetry_patterns(self):
        p = _set("experiment")
        lines = eq.nv_orientation_lines_MHz(eq.uniaxial_stress_GPa(5.0, (0, 0, 1)))
        for L in lines:  # all four NVs make the same angle with [001]
            np.testing.assert_allclose(L["lines_MHz"], lines[0]["lines_MHz"], atol=1.0e-9)
        self.assertAlmostEqual(lines[0]["M_perp"], 2.0 * abs(p["b"]) * 5.0, delta=1.0e-9)  # M_x = 2 b sigma_ZZ
        self.assertAlmostEqual(lines[0]["splitting_MHz"], 4.0 * abs(p["b"]) * 5.0, delta=0.05)
        lines = eq.nv_orientation_lines_MHz(eq.uniaxial_stress_GPa(5.0, (1, 1, 1)))
        self.assertAlmostEqual(lines[0]["splitting_MHz"], 0.0, delta=1.0e-6)
        self.assertAlmostEqual(lines[0]["M_z"], -5.0 * (p["a1"] + 2.0 * p["a2"]), delta=1.0e-9)
        for L in lines[2:]:
            np.testing.assert_allclose(L["lines_MHz"], lines[1]["lines_MHz"], atol=1.0e-9)

    def test_hybrid_form_equals_nv_frame_form(self):
        rng = np.random.default_rng(0)
        for name in ("experiment", "hsieh2019", "dft_udvarhelyi2018"):
            g = _g_params(_set(name))
            for k in range(4):
                e = eq.nv_frame_axes(k)
                self.assertGreater(float(e[2] @ eq.NV_ORIENTATIONS_CRYSTAL[k]), 0.999999)
                for _ in range(4):
                    s = rng.normal(size=(3, 3))
                    s = s + s.T
                    n = e @ s @ e.T
                    xx, yy, zz, xy, yz, zx = n[0, 0], n[1, 1], n[2, 2], n[0, 1], n[1, 2], n[2, 0]
                    m = eq.nv_stress_couplings_MHz(s, k, name)
                    self.assertAlmostEqual(m["M_z"], g["g41"] * (xx + yy) + g["g43"] * zz, delta=1.0e-9)
                    self.assertAlmostEqual(m["M_x"], 0.5 * g["g16"] * zx - 0.25 * g["g15"] * (xx - yy), delta=1.0e-9)
                    self.assertAlmostEqual(m["M_y"], 0.5 * (g["g16"] * yz + g["g15"] * xy), delta=1.0e-9)
                    self.assertAlmostEqual(m["N_x"], 0.5 * g["g26"] * zx - 0.25 * g["g25"] * (xx - yy), delta=1.0e-9)
                    self.assertAlmostEqual(m["N_y"], 0.5 * (g["g26"] * yz + g["g25"] * xy), delta=1.0e-9)
        # Hsieh et al. (compression positive): alpha1, beta1, alpha2, beta2 = 8.6, -2.5, -1.95, -4.50 MHz/GPa
        g = _g_params(_set("hsieh2019"))
        self.assertAlmostEqual(-g["g41"], 8.6, delta=0.15)
        self.assertAlmostEqual(-g["g43"], -2.5, delta=0.15)
        self.assertAlmostEqual(-g["g15"] / 4.0, -1.95, delta=0.01)
        self.assertAlmostEqual(-g["g16"] / 4.0, -4.50, delta=0.01)

    def test_c3_and_mirror_invariance(self):
        rng = np.random.default_rng(1)
        s = rng.normal(size=(3, 3))
        s = s + s.T
        b = np.array([0.002, -0.001, 0.003])
        ref = eq.nv_orientation_lines_MHz(s, b)[0]["lines_MHz"]
        c3 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # 3-fold about [111]
        np.testing.assert_allclose(eq.nv_orientation_lines_MHz(c3 @ s @ c3.T, c3 @ b)[0]["lines_MHz"], ref, atol=1e-8)
        mir = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # (1-10) mirror; B is axial
        np.testing.assert_allclose(eq.nv_orientation_lines_MHz(mir @ s @ mir.T, -(mir @ b))[0]["lines_MHz"], ref, atol=1e-8)

    def test_diamond_hooke_law(self):
        c = {k: v[0] for k, v in eq.DIAMOND_ELASTIC_CONSTANTS_GPA.items()}
        bulk = (c["C11"] + 2.0 * c["C12"]) / 3.0
        eps = eq.diamond_strain_from_stress(eq.hydrostatic_stress_GPa(10.0))
        np.testing.assert_allclose(eps, -10.0 / (3.0 * bulk) * np.eye(3), atol=1.0e-12)
        rng = np.random.default_rng(2)
        e = rng.normal(size=(3, 3)) * 1e-3
        e = e + e.T
        np.testing.assert_allclose(eq.diamond_strain_from_stress(eq.diamond_stress_from_strain(e)), e, atol=1e-15)
        self.assertAlmostEqual(np.linalg.det(eq.nv_lattice_deformation(eq.hydrostatic_stress_GPa(10.0))),
                               (1.0 - 10.0 / (3.0 * bulk)) ** 3, delta=1.0e-12)

    def test_fit_recovers_couplings(self):
        rng = np.random.default_rng(3)
        stresses = [eq.hydrostatic_stress_GPa(0.0)] + [(lambda x: x + x.T)(rng.normal(size=(3, 3))) for _ in range(6)]
        tensors = [eq.nv_stressed_zfs_tensor_MHz(s, 0, "dft_udvarhelyi2018", D_MHz=2950.0) for s in stresses]
        fit = eq.fit_nv_stress_parameters(stresses, tensors)
        for k, v in _set("dft_udvarhelyi2018").items():
            self.assertAlmostEqual(fit["parameters"][k], v, delta=1.0e-9)
        self.assertAlmostEqual(fit["zero_stress_D_MHz"], 2950.0, delta=1.0e-9)
        self.assertEqual(fit["rank"], fit["n_unknowns"])


class TestNoDoubleCounting(unittest.TestCase):
    def _d_eff(self, probe):
        w = np.linalg.eigvalsh(probe.system.hamiltonian_MHz())
        return float(w[-1] - w[0])

    def test_supplied_zfs_needs_reference_stress_and_adds_only_the_increment(self):
        sig = eq.hydrostatic_stress_GPa(10.0)
        dft = eq.ZeroFieldSplittingData.from_D_E(2.95, 0.0, unit="GHz", spin=1.0, source="ab_initio")
        with self.assertRaises(eq.SolverRefusalError):
            eq.ODMRProbe.diamond_nv_minus(zfs=dft, stress_GPa=sig, host_nitrogen=None)
        # DFT cell already at the target stress: nothing is added.
        same = eq.ODMRProbe.diamond_nv_minus(zfs=dft, stress_GPa=sig, zfs_reference_stress_GPa=sig, host_nitrogen=None)
        self.assertAlmostEqual(self._d_eff(same), 2950.0, delta=1.0e-6)
        # DFT cell at 4 GPa, target 10 GPa: only the 6 GPa increment.
        part = eq.ODMRProbe.diamond_nv_minus(zfs=dft, stress_GPa=sig, zfs_reference_stress_GPa=eq.hydrostatic_stress_GPa(4.0),
                                             host_nitrogen=None)
        self.assertAlmostEqual(self._d_eff(part), 2950.0 + 6.0 * _DDP, delta=1.0e-6)
        # Without stress the supplied ZFS is used as is.
        self.assertAlmostEqual(self._d_eff(eq.ODMRProbe.diamond_nv_minus(zfs=dft, host_nitrogen=None)), 2950.0, delta=1e-6)
        with self.assertRaises(eq.SolverRefusalError):
            eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None, stress_GPa=sig, ground_zfs=dft)

    def test_delta_method_with_dft_fitted_couplings(self):
        # "DFT" ZFS with a systematic D offset (2950 MHz) at several hydrostatic pressures.
        stresses = [eq.hydrostatic_stress_GPa(p) for p in (0.0, 10.0, 20.0)]
        stresses += [eq.uniaxial_stress_GPa(5.0, d) for d in ((0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 0, 1))]
        tensors = [eq.nv_stressed_zfs_tensor_MHz(s, 0, "dft_udvarhelyi2018", D_MHz=2950.0) for s in stresses]
        fit = eq.fit_nv_stress_parameters(stresses, tensors)
        probe = eq.ODMRProbe.diamond_nv_minus(stress_GPa=eq.hydrostatic_stress_GPa(30.0),
                                              stress_parameters=fit["parameters"], host_nitrogen=None)
        # experimental D at ambient + DFT stress response, no DFT offset and nothing counted twice
        self.assertAlmostEqual(self._d_eff(probe), 2870.0 + 30.0 * 3.0 * 2.66, delta=1.0e-6)


class TestStressInModels(unittest.TestCase):
    def test_bath_lines_shift_and_bath_compresses(self):
        kw = dict(host_nitrogen=None, exact_pair_radius_nm=0.0, min_distance_nm=0.0, intrinsic_fwhm_MHz=0.01)
        r0 = eq.simulate_nv_p1_static_spectrum(50.0, (0.0, 0.0, 0.3), **kw)
        r1 = eq.simulate_nv_p1_static_spectrum(50.0, (0.0, 0.0, 0.3), stress_GPa=eq.hydrostatic_stress_GPa(40.0), **kw)
        np.testing.assert_allclose(np.sort(r1["bare_transitions"]["freq_MHz"]),
                                   np.sort(r0["bare_transitions"]["freq_MHz"]) + np.array([-1.0, 1.0]) * 40.0 * _DDP,
                                   atol=1.0e-6)

        def q_hwhm(r):
            i = int(np.argmax(r["bare_transitions"]["weight"]))
            x, k = r["shift_kernels"][i]
            cdf = np.cumsum(k) / np.sum(k)
            return 0.5 * (np.interp(0.75, cdf, x) - np.interp(0.25, cdf, x))

        # P1 density per volume rises as 1 / (V/V0): the dipolar width follows.
        self.assertAlmostEqual(q_hwhm(r1) / q_hwhm(r0) * r1["lattice_volume_ratio"], 1.0, delta=0.02)
        f = 0.95 * np.eye(3)
        r2 = eq.simulate_nv_p1_static_spectrum(50.0, (0.0, 0.0, 0.3), lattice_deformation=f, **kw)
        self.assertAlmostEqual(r2["lattice_volume_ratio"], 0.95**3, delta=1e-12)
        self.assertAlmostEqual(q_hwhm(r2) / q_hwhm(r0) * 0.95**3, 1.0, delta=0.02)

    def test_orientations_equivalent_under_001_stress(self):
        sig = eq.uniaxial_stress_GPa(8.0, (0, 0, 1))
        lines = [np.sort(eq.nv_bare_transitions((0.0, 0.0, 0.01), stress_GPa=sig, nv_orientation=k,
                                                host_nitrogen=None)["freq_MHz"]) for k in range(4)]
        for L in lines[1:]:
            np.testing.assert_allclose(L, lines[0], atol=1.0e-6)
        r = eq.simulate_nv_p1_static_spectrum(
            20.0, (0.0, 0.0, 0.01), method="monte_carlo", n_configurations=200, host_nitrogen=None,
            stress_GPa=sig, nv_orientation=2, charge_environment=eq.ChargeEnvironment(acceptor_ppm=1.0), seed=1,
        )
        self.assertAlmostEqual(r["stress_couplings_MHz"]["M_perp"], 2.0 * 2.3 * 8.0, delta=1e-9)
        self.assertLess(r["lattice_volume_ratio"], 1.0)

    def test_optical_cycle_cw_dips_follow_stress(self):
        sig = eq.uniaxial_stress_GPa(5.0, (0, 0, 1))
        cyc = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None, stress_GPa=sig)
        fr = np.linspace(2850.0, 2940.0, 721)
        cw = cyc.cw_spectrum(fr, b_ext_T=(0.0, 0.0, 0.0), coil_direction=None, laser_rate_per_us=1.0, mw_rabi_MHz=0.25)
        y = np.asarray(cw["pl_on"]) / float(cw["pl_off"])
        dips = [fr[i] for i in range(1, fr.size - 1) if y[i] < y[i - 1] and y[i] < y[i + 1] and y[i] < 0.99]
        expect = eq.nv_orientation_lines_MHz(sig)[0]["lines_MHz"]
        self.assertEqual(len(dips), 2)
        np.testing.assert_allclose(dips, expect, atol=0.2)
        self.assertIn("nv_ground_zfs_with_stress", cyc.sources)


if __name__ == "__main__":
    unittest.main()
