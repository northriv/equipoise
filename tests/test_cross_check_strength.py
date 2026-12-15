"""
Negative controls for the strengthened cross-checks: each check must reject an input that is known to be wrong.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import SpinModelSpec
from equipoise.cross_check import _dense_sw_tj_ring_spectra, _richardson_order, _z_check
from equipoise.ftlm import run_ftlm_thermodynamics
from equipoise.kitaev3d import KitaevHyperhoneycomb3D
from equipoise.tj_model import TJLatticeModel, compute_tj_dynamical_response
from equipoise.verification import CheckRecord, assert_falsifiable


class _Pt:
    def __init__(self, u: float, err: float) -> None:
        self.control_value = u
        self.energy_abs_error = err


class TestZScoreChecks(unittest.TestCase):
    def test_large_error_bar_is_weak(self):
        # definition: a z bound of 5 with an error bar of 4 % of the signal resolves only a 20 % error.
        loose = CheckRecord("z", 1.0, 5.0, "independent_implementation", 1.0, error_bar=0.04)
        tight = CheckRecord("z", 1.0, 5.0, "independent_implementation", 1.0, error_bar=0.01)
        self.assertTrue(loose.is_weak)
        self.assertFalse(tight.is_weak)

    def test_z_check_rejects_a_biased_estimate_and_a_zero_error_bar(self):
        ref = np.array([1.0, 2.0, 3.0])
        err = np.array([0.01, 0.01, 0.01])

        def passes(est):
            return _z_check("c", est, err, ref, subject=("tpq",), against=("ftlm",), reference_label="").passed

        assert_falsifiable(passes, ref + 0.01, ref + 0.1, what="z-check against a 10-sigma bias")
        zero = _z_check("c", ref + 1.0e-3, np.zeros(3), ref, subject=("tpq",), against=("ftlm",), reference_label="")
        self.assertFalse(zero.passed)
        nan = _z_check("c", ref + np.nan, err, ref, subject=("tpq",), against=("ftlm",), reference_label="")
        self.assertFalse(nan.passed)


class TestPurificationTolerance(unittest.TestCase):
    def test_one_percent_coupling_error_exceeds_the_tolerance(self):
        # The finite-T suite holds purification to 1e-3 of max |u|; a 1 % error in J must exceed that.
        temps = (6.0, 20.0, 60.0)
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.0, Jy=2.0, Jz=0.0)
        sp_bad = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.02, Jy=2.02, Jz=0.0)
        u = run_ftlm_thermodynamics(sp, temps, method="exact_full").internal_energy_per_site_meV
        u_bad = run_ftlm_thermodynamics(sp_bad, temps, method="exact_full").internal_energy_per_site_meV
        self.assertGreater(float(np.max(np.abs(u_bad - u))), 1.0e-3 * float(np.max(np.abs(u))))


class TestRichardsonOrder(unittest.TestCase):
    def test_order_two_with_first_order_correction(self):
        pts = [_Pt(u, 3.0 / u**2 * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        p, perr, _ = _richardson_order(pts)
        self.assertLessEqual(abs(p - 2.0), perr)

    def test_first_order_law_is_rejected(self):
        # Negative control: an O(1/U) error (no 3-site terms) must not pass as order 2.
        def passes(points):
            p, perr, _ = _richardson_order(points)
            return abs(p - 2.0) <= perr

        good = [_Pt(u, 3.0 / u**2 * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        bad = [_Pt(u, 0.4 / u * (1.0 + 4.0 / u)) for u in (16.0, 32.0, 64.0, 128.0)]
        assert_falsifiable(passes, good, bad, what="Schrieffer-Wolff order")


class TestTJSpectraAgainstDenseSchriefferWolff(unittest.TestCase):
    def test_three_site_coefficient_error_is_detected(self):
        u_par = 10.0
        ks = [0.5 * math.pi * k for k in range(4)]
        w = np.linspace(-6.0, 6.0, 121)
        ref_add, ref_rem, _ = _dense_sw_tj_ring_spectra(4, 1.0, u_par, 1, 1, ks, w, 0.15)
        scale = float(max(np.max(np.abs(ref_add)), np.max(np.abs(ref_rem))))

        def err(three_site_scale):
            m = TJLatticeModel(lx=4, ly=1, n_layers=1, bc_x="periodic", t=1.0, J=4.0 / u_par, include_three_site=True,
                               U_parent=u_par, three_site_scale=three_site_scale, n_up=1, n_down=1)
            d = compute_tj_dynamical_response(m, [[k] for k in ks], w, channel="single_particle", eta_broadening_meV=0.15)
            return float(max(np.max(np.abs(np.asarray(d["spectral_addition"]) - ref_add)),
                             np.max(np.abs(np.asarray(d["spectral_removal"]) - ref_rem))))

        assert_falsifiable(lambda s: err(s) <= 1.0e-9 * scale, 1.0, 0.9, what="t-J spectra vs dense SW Hubbard")


class TestHyperhoneycombBands(unittest.TestCase):
    def test_flipped_bond_breaks_real_space_vs_bloch(self):
        hh = KitaevHyperhoneycomb3D(2, 3, 4, jx=1.0, jy=0.8, jz=1.3)
        ev_bloch = np.sort(np.concatenate([
            np.linalg.eigvalsh(hh.bloch_matrix(2.0 * math.pi * a / 2, 2.0 * math.pi * b / 3, 2.0 * math.pi * c / 4))
            for a in range(2) for b in range(3) for c in range(4)
        ]))

        def passes(u_vec):
            ev = np.sort(np.linalg.eigvalsh(1j * hh.majorana_matrix(u_vec)))
            return float(np.max(np.abs(ev - ev_bloch))) <= 1.0e-10 * float(np.max(np.abs(ev)))

        flipped = np.ones(len(hh.bonds))
        flipped[0] = -1.0
        assert_falsifiable(passes, np.ones(len(hh.bonds)), flipped, what="hyperhoneycomb real-space vs Bloch")


class TestNevanlinnaVerdictUnderInputRounding(unittest.TestCase):
    """The noise-free Nevanlinna continuation is set by the rounding of its float64 input (the Pick matrix is
    numerically singular), so the verdict of the continuation check must not change under 1e-16 input noise,
    while the continued data of a wrong model (U x 1.2) must still be rejected."""

    def test_verdict_is_stable_and_a_wrong_model_is_rejected(self):
        from equipoise.analytic_continuation import _trapezoid_weights, continue_nevanlinna
        from equipoise.dmft import solve_finite_t_anderson_impurity

        w = np.linspace(-6.0, 6.0, 201)
        dw = _trapezoid_weights(w)
        kw = dict(bath_geometry="chain", n_bath=3, t_bath_meV=1.0, V_hyb_meV=0.55, n_matsubara=48, omegas_meV=w,
                  eta_broadening_meV=0.25, method="exact_sector_lehmann", compute_susceptibility=False)

        def solve(u_f, eps_f):
            return solve_finite_t_anderson_impurity([15.0], U_f_meV=u_f, eps_f_meV=eps_f, **kw)

        imp = solve(3.2, -1.6)
        a_exact = imp.spectral_A_f_per_meV[0]
        a_norm = float(np.sum(dw * np.abs(a_exact)))
        min_control = min(
            float(np.sum(dw * np.abs(solve(u, e).spectral_A_f_per_meV[0] - a_exact))) / a_norm
            for u, e in ((0.8 * 3.2, -1.6), (1.2 * 3.2, -1.6), (3.2, -1.3))
        )
        wn = imp.matsubara_omegas_meV[0]
        rng = np.random.default_rng(11)

        def passes(g_iw):
            ratios = []
            for _ in range(6):
                noise = 1.0e-16 * (rng.standard_normal(g_iw.shape) + 1j * rng.standard_normal(g_iw.shape))
                res = continue_nevanlinna(wn, g_iw * (1.0 + noise), w, eta_meV=0.25, norm_m0=1.0)
                ratios.append(float(np.sum(dw * np.abs(res.spectral_density - a_exact))) / a_norm / min_control)
            # definition: the cross-check tolerance, "resolves a 20 % change of U" (ratio < 1), must hold for
            # every rounding of the input, not only for the one this platform happens to produce.
            return all(r < 1.0 for r in ratios)

        assert_falsifiable(passes, imp.greens_f_matsubara[0], solve(1.2 * 3.2, -1.6).greens_f_matsubara[0],
                           what="Nevanlinna L1 ratio under 1e-16 input rounding")


class TestLiteratureValues(unittest.TestCase):
    """Each published-value check must reject a model that differs slightly from the published one."""

    def test_kitaev_vortex_free_energy_rejects_a_one_percent_jz(self):
        from equipoise.cross_check import KITAEV2006_VORTEX_FREE_E0_PER_CELL, _kitaev_vortex_free_e0_per_cell

        def passes(jz):
            # definition: half a unit in the last digit of the published -1.5746; a 24 x 24 torus is within 3e-5.
            return abs(_kitaev_vortex_free_e0_per_cell(24, jz=jz) - KITAEV2006_VORTEX_FREE_E0_PER_CELL) <= 5.0e-5

        assert_falsifiable(passes, 1.0, 1.01, what="Kitaev (2006) vortex-free energy")

    def test_spin1_ring_table_rejects_a_coupling_off_by_1e_8(self):
        from equipoise.cross_check import GOLINELLI1994_SPIN1_RING_E0_GAP, _spin1_ring_e0_and_gap

        e_lit, gap_lit = GOLINELLI1994_SPIN1_RING_E0_GAP[8]

        def passes(j):
            e0, gap = _spin1_ring_e0_and_gap(8, J=j)
            # definition: 10 x the precision stated with the published exact-diagonalization table.
            return abs(e0 - e_lit) <= 1.0e-10 and abs(gap - gap_lit) <= 1.0e-10

        assert_falsifiable(passes, 1.0, 1.0 + 1.0e-8, what="Golinelli et al. (1994) spin-1 ring")

    def test_square_4x4_rejects_a_small_next_nearest_neighbour_coupling(self):
        from equipoise.cross_check import SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI, _square_heisenberg_4x4_e_and_s_pipi

        e_lit, s_lit = SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI

        def passes(j2):
            e, s_pipi = _square_heisenberg_4x4_e_and_s_pipi(j2=j2)
            # definition: printed precision of the published -0.701780 and 1.47481.
            return abs(e - e_lit) <= 5.0e-7 and abs(s_pipi - s_lit) <= 5.0e-6

        assert_falsifiable(passes, 0.0, 0.01, what="Sandvik (1997) exact 4x4 values")

    def test_makov_payne_1995_fnv_rejects_a_one_percent_dielectric_constant(self):
        from equipoise.defect_candidates import compute_fnv_charge_correction

        l_sc = 10.0
        # ref: Makov & Payne, PRB 51, 4014 (1995): simple-cubic Madelung constant alpha_SC = 2.837297479; e^2/(4 pi eps_0) = 14.39964547842567 eV A.
        e_mad = 2.837297479 * 14.39964547842567 / (2.0 * 5.7 * l_sc)

        def passes(eps):
            res = compute_fnv_charge_correction(np.diag([l_sc, l_sc, l_sc]), -1, eps, gaussian_width_A=0.8)
            # definition: 1e-5 relative tolerance on the isolated-charge Makov-Payne Madelung energy.
            return abs(float(res["total_correction_eV"]) - e_mad) <= 1.0e-5 * e_mad

        assert_falsifiable(passes, 5.7, 5.7 * 1.01, what="Makov & Payne (1995) FNV Madelung energy")

    def test_edlen_birch_downs_air_index_rejects_shifted_wavelength(self):
        from equipoise.fitting import edlen_air_refractive_index

        # ref: Birch & Downs, Metrologia 30, 155 (1993) / Edlen (1966): dry air (n - 1) = 2.76531e-4 at He-Ne 632.991 nm.
        lit_n_m1 = 2.76531e-4

        def passes(lam_nm):
            # definition: 5e-9 tolerance in (n - 1) (~1.8e-5 relative).
            return abs(float(edlen_air_refractive_index(lam_nm)) - 1.0 - lit_n_m1) <= 5.0e-9

        # ref: He-Ne vacuum wavelength 632.991 nm vs 2 nm shifted wavelength 635.0 nm.
        assert_falsifiable(passes, 632.991, 635.0, what="Birch & Downs (1993) / Edlen (1966) standard dry air index")

    def test_tanabe_sugano_1954_ruby_2e_rejects_shifted_racah_b(self):
        from equipoise.single_ion import solve_single_ion

        def passes(b_cm1):
            # ref: Tanabe & Sugano, J. Phys. Soc. Jpn. 9, 766 (1954) Table III: Cr3+ ruby 10Dq=18000, B=650, C=3210 cm^-1 -> 2E ~ 14418 cm^-1.
            ion = solve_single_ion(
                {
                    "shell": "d3",
                    "energy_unit": "cm-1",
                    "crystal_field": {"ten_Dq": 18000.0, "racah_B": b_cm1, "racah_C": 3210.0},
                    "soc": 0.0,
                }
            )
            # ref: CODATA 2018 1 meV = 8.06554393734921 cm^-1.
            e_cm1 = np.asarray(ion.energies_meV, dtype=np.float64) * 8.06554393734921
            e_cm1 = e_cm1 - e_cm1[0]
            de_2e = float(e_cm1[e_cm1 > 100.0][0])
            # definition: within 250 cm^-1 of the ruby R-line 2E energy 14418 cm^-1.
            return abs(de_2e - 14418.0) <= 250.0

        assert_falsifiable(passes, 650.0, 800.0, what="Tanabe & Sugano (1954) ruby 2E doublet")


class TestNewSuiteNegativeControls(unittest.TestCase):
    """Negative controls for the new defect, materials, and dynamical cross-check suites."""

    def test_cce2_coupled_echo_rejects_cce1_approximation(self):
        from equipoise import abinitio as ab
        from equipoise import cce as cce_mod
        from equipoise import resonance as res_mod

        lat = np.diag([40.0, 40.0, 40.0])
        pts = [(0.0, 0.0, 2.0), (0.0, 0.0, 3.35)]
        sites = [ab.CrystalSite(i, f"C{i}", "C", tuple(np.array(p) / 40.0), p) for i, p in enumerate(pts)]
        b_z = 0.50
        t_grid = np.linspace(0.0, 3.0, 9)
        gam_13c = res_mod.NUCLEAR_ISOTOPES["13C"].gamma_MHz_per_T
        sx2 = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy2 = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sz2 = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        id2 = np.eye(2, dtype=np.complex128)
        ms_full = np.kron(np.kron(np.diag([0.0, -1.0]).astype(np.complex128), id2), id2)
        i_ops = [[np.kron(np.kron(id2, s if k == 0 else id2), s if k == 1 else id2) for s in (sx2, sy2, sz2)] for k in range(2)]
        # ref: CODATA 2018 exact SI constants mu_0/(4 pi), mu_B, h, and NV g_e = 2.0028.
        mu0_4pi, mu_b_si, h_si = 1.0e-7, 9.2740100783e-24, 6.62607015e-34
        h_8d = np.zeros((8, 8), dtype=np.complex128)
        for n_c in range(2):
            r_m = pts[n_c][2] * 1.0e-10
            a_zz = (mu0_4pi * 2.0028 * mu_b_si * (gam_13c * 1.0e6) / (r_m ** 3)) * 2.0
            h_8d += a_zz * (ms_full @ i_ops[n_c][2]) - (gam_13c * 1.0e6 * b_z) * i_ops[n_c][2]
        r12_m = abs(pts[1][2] - pts[0][2]) * 1.0e-10
        d12_hz = mu0_4pi * h_si * ((gam_13c * 1.0e6) ** 2) / (r12_m ** 3)
        h_8d += d12_hz * (i_ops[0][0] @ i_ops[1][0] + i_ops[0][1] @ i_ops[1][1] - 2.0 * (i_ops[0][2] @ i_ops[1][2]))
        rho_coh = np.kron(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), np.eye(4, dtype=np.complex128) / 4.0)
        pi_x = np.kron(np.kron(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), id2), id2)
        sig_rd = np.kron(np.kron(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), id2), id2)
        ev, vec = np.linalg.eigh(h_8d)
        l_ref = np.empty(t_grid.size, dtype=np.complex128)
        for it, tm in enumerate(t_grid):
            u_h = (vec * np.exp(-1.0j * np.pi * ev * (tm * 1.0e-3))) @ vec.conj().T
            u_e = pi_x @ u_h @ pi_x @ u_h
            l_ref[it] = np.conj(np.trace(sig_rd @ (u_e @ rho_coh @ u_e.conj().T)))

        def passes(order):
            sp = cce_mod.CCESpec(
                structure_or_cif=ab.CrystalStructure(lat, sites),
                center_cart_A=(0.0, 0.0, 0.0),
                bath_radius_A=8.0,
                pair_cutoff_A=8.0,
                order=order,
                qubit_ms=(0.0, -1.0),
                g_electron=2.0028,
                quantization_axis=(0.0, 0.0, 1.0),
                b_ext_T=(0.0, 0.0, b_z),
                abundance_overrides={"13C": 1.0, "C": 1.0},
            )
            res = cce_mod.evaluate_cce_realization(sp, t_grid, realization_seed=1, use_cpp=True)
            coh = np.asarray(res["coherence_cce2"] if order == 2 else res["coherence_cce1"])
            # definition: exact 2-spin CCE-2 matches 8D coupled echo within 1e-9; CCE-1 omits pair flip-flop.
            return float(np.max(np.abs(np.abs(coh) - np.abs(l_ref)))) <= 1.0e-9

        assert_falsifiable(passes, 2, 1, what="CCE-2 vs 8D coupled Hahn echo")

    def test_palindromic_floquet_time_reversal_rejects_chiral_schedule(self):
        from equipoise.statevector import ExchangeSpinSimulator

        def passes(palindromic):
            sim = ExchangeSpinSimulator(num_data=2, num_ancillas=2, depth=3, interaction="heisenberg", palindromic=palindromic)
            circ = sim.sample_circuit(np.random.default_rng(61))
            # definition: exact time-reversal invariance Theta U_F Theta^-1 = U_F^-1 for palindromic cycles.
            return float(sim.floquet_time_reversal_error(circ)) <= 1.0e-12

        assert_falsifiable(passes, True, False, what="palindromic Floquet time-reversal invariance")

    def test_jkgamma_klein_duality_rejects_untransformed_kitaev_coupling(self):
        from equipoise.jkgamma import JKGammaJ3Honeycomb

        e_ref = float(JKGammaJ3Honeycomb(2, 2, J=0.5, K=-1.0, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()["energy"])

        def passes(k_dual):
            e_d = float(JKGammaJ3Honeycomb(2, 2, J=-0.5, K=k_dual, bc_x="periodic", bc_y="periodic").exact_lanczos_ed()["energy"])
            # definition: exact 4-sublattice Klein duality (J, K) <-> (-J, K + 2J).
            return abs(e_d - e_ref) <= 1.0e-11 * abs(e_ref)

        assert_falsifiable(passes, 0.0, -1.0, what="4-sublattice J-K-Gamma Klein duality")


class TestExactReferenceField(unittest.TestCase):
    def test_unknown_method_and_wrong_kind_are_refused(self):
        CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="ED")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="DMRG")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "self_consistency", 1.0, exact_reference="ED")


if __name__ == "__main__":
    unittest.main()
