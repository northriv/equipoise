"""NMR observables (Knight shift, 1/T1T) from the static RPA of fluctuation_pairing."""

import math
import unittest

import numpy as np

from equipoise.abinitio import HyperfineCouplingEntry
from equipoise.fluctuation_nmr import (
    NuclearSite,
    korringa_constant_s_K,
    nmr_observables,
    nuclear_sites_from_hyperfine_entries,
    rpa_spin_spectral_slope,
)
from equipoise.fluctuation_pairing import (
    FluctuationPairingRefusal,
    bare_susceptibility,
    hubbard_kernel,
    layered_stack_wannier,
    normal_state,
)
from equipoise.resonance import moriya_t1_form_factor_rate

UNIT_EV = 0.4  # t = 0.4 eV


def _single_band(nk=64, kT=0.05, density=0.6):
    return normal_state(layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0), nk=nk, kT=kT, density=density, energy_unit="t")


def _bilayer(nk=32, kT=0.1, density=1.7, t_perp=1.0):
    return normal_state(layered_stack_wannier(n_layers=2, t=1.0, t_perp=t_perp), nk=nk, kT=kT, density=density, energy_unit="t")


class TestKorringaLimit(unittest.TestCase):
    def test_free_electron_contact_coupling_reproduces_korringa(self):
        ns = _single_band()
        out = nmr_observables(ns, hubbard_kernel(ns.orbital_site_indices, 0.0), [NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])], energy_unit_eV=UNIT_EV)
        d = out["nuclei"][0]
        self.assertAlmostEqual(d["korringa_ratio"], 1.0, delta=0.03)
        self.assertAlmostEqual(d["enhancement_T1T"], 1.0, places=12)
        self.assertLess(d["broadening_sensitivity_rel"], 0.05)
        # T1 T K^2 is independent of the coupling strength and scales as 1 / gamma_n^2.
        out2 = nmr_observables(ns, hubbard_kernel(ns.orbital_site_indices, 0.0), [NuclearSite("Y", 20.0, [(0, (0, 0), -1.3)])], energy_unit_eV=UNIT_EV)
        self.assertAlmostEqual(out2["nuclei"][0]["korringa_ratio"], d["korringa_ratio"], places=10)
        self.assertAlmostEqual(korringa_constant_s_K(20.0) * 4.0, korringa_constant_s_K(10.0), places=18)

    def test_pauli_knight_shift_magnitude(self):
        # K = A * 2 mu_B N(0) with N(0) = X0(q = 0) per spin.
        ns = _single_band()
        x0 = bare_susceptibility(ns).x0[0, 0, 0, 0].real
        out = nmr_observables(ns, hubbard_kernel(ns.orbital_site_indices, 0.0), [NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])], energy_unit_eV=UNIT_EV, check_broadening=False)
        expected = 5.0 * 2.0 * 5.7883818060e-5 * x0 / UNIT_EV
        self.assertAlmostEqual(out["nuclei"][0]["K_spin"] / expected, 1.0, places=6)
        self.assertAlmostEqual(out["temperature_K"], 0.05 * UNIT_EV / 8.617333262e-5, places=6)


class TestRPAEnhancement(unittest.TestCase):
    def test_knight_shift_stoner_enhancement_is_exact(self):
        ns = _single_band()
        u = 1.5
        x0 = bare_susceptibility(ns).x0[0, 0, 0, 0].real
        out = nmr_observables(ns, hubbard_kernel(ns.orbital_site_indices, u), [NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])], energy_unit_eV=UNIT_EV, check_broadening=False)
        d = out["nuclei"][0]
        self.assertAlmostEqual(d["enhancement_K"], 1.0 / (1.0 - u * x0), places=9)
        self.assertGreater(d["enhancement_T1T"], d["enhancement_K"])
        self.assertGreater(d["korringa_ratio"], 1.0)

    def test_slope_is_hermitian_positive(self):
        ns = _bilayer()
        s = rpa_spin_spectral_slope(ns, hubbard_kernel(ns.orbital_site_indices, 1.0))
        for key in ("y0", "y_spin"):
            y = s[key]
            self.assertLess(float(np.max(np.abs(y - np.conj(np.swapaxes(y, -1, -2))))), 1.0e-12)
            self.assertGreater(float(np.min(np.linalg.eigvalsh(y))), -1.0e-12)

    def test_unstable_paramagnet_is_refused(self):
        ns = _single_band(nk=32, kT=0.05, density=1.0)
        with self.assertRaises(FluctuationPairingRefusal) as ctx:
            nmr_observables(ns, hubbard_kernel(ns.orbital_site_indices, 6.0), [NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])], energy_unit_eV=UNIT_EV)
        self.assertEqual(ctx.exception.structured["reason"], "stoner_unstable")


class TestAgainstMoriyaFormFactorRate(unittest.TestCase):
    def test_matches_existing_moriya_sum(self):
        # moriya_t1_form_factor_rate uses 1/T1 = (gamma^2 / 2) hbar sum_perp |A(q)|^2 S(q), i.e.
        # S(E) = (1/hbar) int dt exp(iEt/hbar) <m m>; classically S_total = 3 g^2 kT Y(q) in mu_B^2 / meV.
        ns = _single_band(nk=32, kT=0.08, density=0.8)
        kernel = hubbard_kernel(ns.orbital_site_indices, 1.2)
        unit_meV = UNIT_EV * 1.0e3
        eta_match = 1.0e-3
        y = rpa_spin_spectral_slope(ns, kernel, eta=eta_match)["y_spin"][:, :, 0, 0].real.reshape(-1) / unit_meV**2
        n = ns.nk[0]
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        q_cart = 2.0 * math.pi * np.stack([i.reshape(-1), j.reshape(-1)], axis=1) / float(n)
        s_total = 3.0 * 4.0 * (ns.kT * unit_meV) * y
        for bonds in ([((0.0, 0.0), 5.0)], [((0.0, 0.0), 2.0), ((1.0, 0.0), 2.0)], [((0.0, 1.0), 1.0), ((2.0, 0.0), -0.7)]):
            ref = moriya_t1_form_factor_rate(q_cart, s_total, bonds, gamma_MHz_per_T=10.0)["nmr_inv_t1_s_inv"]
            site = NuclearSite("X", 10.0, [(0, (int(r[0]), int(r[1])), a) for r, a in bonds])
            out = nmr_observables(ns, kernel, [site], energy_unit_eV=UNIT_EV, eta=eta_match, check_broadening=False)
            self.assertAlmostEqual(out["nuclei"][0]["inv_T1_s_inv"] / ref, 1.0, places=6)


class TestLayerParityFilter(unittest.TestCase):
    def test_symmetric_interlayer_nucleus_is_blind_to_odd_fluctuations(self):
        ns = _bilayer()
        kernel = hubbard_kernel(ns.orbital_site_indices, 2.0)
        between = NuclearSite("between", 5.77, [(0, (0, 0), 3.0), (1, (0, 0), 3.0)])
        in_layer = NuclearSite("layer0", 3.8, [(0, (0, 0), 3.0)])
        out = nmr_observables(ns, kernel, [between, in_layer], energy_unit_eV=UNIT_EV, mirror_permutation=[1, 0], check_broadening=False)
        b, s = out["nuclei"]
        self.assertAlmostEqual(b["form_factor_parity_weights"]["odd"], 0.0, places=12)
        self.assertAlmostEqual(b["parity_contributions"]["odd_fraction"], 0.0, places=12)
        self.assertAlmostEqual(s["form_factor_parity_weights"]["odd"], 0.5, places=12)
        p = s["parity_contributions"]
        self.assertAlmostEqual((p["even"] + p["odd"]) / s["inv_T1T_s_inv_K_inv"], 1.0, places=9)
        self.assertGreater(p["odd"], 0.0)
        self.assertGreater(p["even"], 0.0)
        # Field direction does not matter for isotropic couplings.
        out_x = nmr_observables(ns, kernel, [in_layer], energy_unit_eV=UNIT_EV, field_direction=(1.0, 0.0, 0.0), check_broadening=False)
        self.assertAlmostEqual(out_x["nuclei"][0]["inv_T1T_s_inv_K_inv"] / s["inv_T1T_s_inv_K_inv"], 1.0, places=12)

    def test_anisotropic_tensor_depends_on_field_direction(self):
        ns = _bilayer()
        kernel = hubbard_kernel(ns.orbital_site_indices, 1.0)
        site = NuclearSite("aniso", 5.0, [(0, (0, 0), (1.0, 1.0, 3.0))])
        rz = nmr_observables(ns, kernel, [site], energy_unit_eV=UNIT_EV, check_broadening=False)["nuclei"][0]
        rx = nmr_observables(ns, kernel, [site], energy_unit_eV=UNIT_EV, field_direction=(1, 0, 0), check_broadening=False)["nuclei"][0]
        # 1/T1 for H || z sees A_x^2 + A_y^2 = 2; for H || x it sees A_y^2 + A_z^2 = 10.
        self.assertAlmostEqual(rx["inv_T1T_s_inv_K_inv"] / rz["inv_T1T_s_inv_K_inv"], 5.0, places=9)
        self.assertAlmostEqual(rz["K_spin"] / rx["K_spin"], 3.0, places=9)


class TestHyperfineEntryConversion(unittest.TestCase):
    def test_bond_resolved_entries_and_site_summed_refusal(self):
        entries = [
            HyperfineCouplingEntry(nucleus_index=7, A_total_T_per_muB=2.0 * np.eye(3), spin_site_index=0),
            HyperfineCouplingEntry(nucleus_index=7, A_total_T_per_muB=2.0 * np.eye(3), spin_site_index=0, cell_shift=(1, 0, 0)),
        ]
        sites = nuclear_sites_from_hyperfine_entries(entries, spin_site_to_orbitals={0: [0]}, nucleus_labels={7: "O"}, gamma_MHz_per_T={7: 5.772})
        self.assertEqual(len(sites), 1)
        self.assertEqual([c[1] for c in sites[0].couplings], [(0, 0), (1, 0)])
        summed = [HyperfineCouplingEntry(nucleus_index=7, A_total_T_per_muB=np.eye(3), resolution="site_summed")]
        with self.assertRaises(FluctuationPairingRefusal):
            nuclear_sites_from_hyperfine_entries(summed, spin_site_to_orbitals={0: [0]}, nucleus_labels={7: "O"}, gamma_MHz_per_T={7: 5.772})


if __name__ == "__main__":
    unittest.main()
