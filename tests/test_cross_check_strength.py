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
from equipoise.kitaev import KitaevHoneycombModel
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


class TestKitaevThermalHall(unittest.TestCase):
    @staticmethod
    def _model(jz: float = 1.3, kappa: float = 0.15) -> KitaevHoneycombModel:
        return KitaevHoneycombModel(12, 12, jx=1.0, jy=0.8, jz=jz, kappa=kappa)

    def test_half_quantum_rejects_the_abelian_phase_and_a_warmer_temperature(self):
        def passes(model_and_t):
            m, t = model_and_t
            # definition: the suite's tolerance 5e-9 on | |kappa_xy / kappa_0| - 1/2 |.
            return abs(abs(float(m.thermal_hall_conductance([t], nk=61)[0])) - 0.5) <= 5.0e-9

        good = (self._model(), 0.02)
        assert_falsifiable(passes, good, (self._model(jz=2.8), 0.02), what="half-quantized plateau in the Abelian phase")
        # T = 0.1 is a fifth of the gap: the plateau is off by ~1.6e-4, which the tolerance must resolve.
        assert_falsifiable(passes, good, (good[0], 0.1), what="half-quantized plateau before it is reached")

    def test_bott_index_rejects_the_opposite_chirality(self):
        from equipoise.cross_check import _kitaev_bott_index

        kxy = float(self._model().thermal_hall_conductance([0.02], nk=61)[0])

        def passes(kappa_real_space):
            m = self._model(kappa=kappa_real_space)
            # definition: the suite's round-off tolerance 1e-8 on an integer index.
            return abs(_kitaev_bott_index(m, m.uniform_flux_bonds()) - 2.0 * kxy) <= 1.0e-8

        assert_falsifiable(passes, 0.15, -0.15, what="Bott index vs k-space Chern number, sign included")
        assert_falsifiable(passes, 0.15, 0.0, what="Bott index vs k-space Chern number without the chiral term")



class TestCliffordSamplerEnumeration(unittest.TestCase):
    """The exhaustive uniformity checks must reject a sampler whose draws are slightly off."""

    @staticmethod
    def _passes(distort):
        from equipoise.cross_check import _clifford_sampler_exhaustive

        r = _clifford_sampler_exhaustive(2, distort=distort)
        # definition: the suite's tolerances, one missing symplectic element and an exact-count distance of 1e-12.
        return (abs(r["num_symplectic_distinct"] - r["sp_order"]) + r["num_not_symplectic"] <= 0.5
                and r["state_tv_distance"] <= 1.0e-12)

    def test_one_skewed_transvection_draw_is_rejected(self):
        # The last of the 15 nonzero 4-bit vectors is never drawn; its slot goes to the 14th.
        def clamp(low, high, vals):
            return np.minimum(vals, 14) if high - low == 15 else vals

        assert_falsifiable(self._passes, None, clamp, what="Clifford sampler with one skewed transvection draw")

    def test_a_dropped_pauli_layer_is_rejected(self):
        # The symplectic part stays a bijection, so only the state distribution can catch this one.
        def no_pauli(low, high, vals):
            return np.zeros_like(vals) if (high - low == 2 and vals.size == 4) else vals

        assert_falsifiable(self._passes, None, no_pauli, what="Clifford sampler without its Pauli layer")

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

    def test_miyahara_ueda_1999_ss_triplon_gap_rejects_shifted_interdimer_jprime(self):
        from equipoise.lab import SpinModelSpec
        from equipoise.plateaus import solve_magnetization_plateaus

        # ref: Miyahara & Ueda, PRL 82, 3701 (1999), Eq. (4): Delta_1/J = 1 - (J'/J)^2 - 1/2 (J'/J)^3 - 1/8 (J'/J)^4 = 0.9558 at J'/J = 0.20.
        gap_lit = 0.9558

        def passes(j_prime):
            sp = SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1.0, J_prime=j_prime)
            pl = solve_magnetization_plateaus(sp)
            by_sz = {int(s["two_sz"]): s for s in pl.sectors}
            gap = float(by_sz[2]["energy_zero_field"] - by_sz[0]["energy_zero_field"])
            # definition: 2e-4 J tolerance around Miyahara & Ueda Eq. (4) at J'/J = 0.20.
            return abs(gap - gap_lit) <= 2.0e-4

        assert_falsifiable(passes, 0.20, 0.21, what="Miyahara & Ueda (1999) Shastry-Sutherland 1-triplon gap")

    def test_eggert_affleck_takahashi_1994_chain_chi_max_rejects_one_percent_j(self):
        from equipoise.cross_check import compare_finite_t_solvers
        from equipoise.ftlm import run_ftlm_thermodynamics
        from equipoise.lab import SpinModelSpec

        # ref: CODATA 2018 k_B = 0.08617333262145 meV/K; Eggert, Affleck & Takahashi, PRL 73, 332 (1994) / Johnston et al., PRB 61, 9558 (2000): chi_max = 0.1469263 at T/J = 0.6408510.
        kb_mev = 0.08617333262145
        t_chi = 0.6408510 / kb_mev
        curie_1mev = float(
            run_ftlm_thermodynamics(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=2, boundary="open", J=0.0), [1.0 / kb_mev], method="exact_full").chi_iso_emu_per_mol[0]
        )

        def passes(j_val):
            sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=12, boundary="periodic", J=j_val)
            rep = compare_finite_t_solvers(sp, temperatures_K=(t_chi,), solvers=("sector_exact",), seed=42)
            chi_dim = float(rep.runs["sector_exact"]["chi_zz_emu_per_mol"][0]) / (4.0 * curie_1mev)
            # definition: 5e-5 tolerance on dimensionless chi_max J/(N g^2 mu_B^2) = 0.1469263.
            return abs(chi_dim - 0.1469263) <= 5.0e-5

        assert_falsifiable(passes, 1.0, 1.01, what="Eggert-Affleck-Takahashi (1994) 1D Heisenberg chi_max")

    def test_jackeli_khaliullin_2009_kitaev_rejects_zero_hund_coupling(self):
        from equipoise.downfolding import downfold_two_site_exchange
        from equipoise.single_ion import project_low_energy_multiplet, solve_single_ion

        # ref: Jackeli & Khaliullin, PRL 102, 017205 (2009): K_JK = -(4 t_2^2 / 3) (1/(U - 3 J_H) - 1/(U - J_H)) at U=8000, J_H=400, t_2=4.
        k_jk_lit = -(4.0 * 16.0 / 3.0) * (1.0 / (8000.0 - 1200.0) - 1.0 / (8000.0 - 400.0))

        def passes(hund_val):
            proj = project_low_energy_multiplet(
                solve_single_ion({"shell": "t2g5", "U": 8000.0, "hund": hund_val, "soc": 15.0}),
                keep="lowest_kramers_doublet",
            )
            bz = downfold_two_site_exchange(proj, {"angle": 90, "axis": "z", "t2": 4.0}, bond_label="z")
            # definition: 2.5 % tolerance around Jackeli-Khaliullin K_JK at U=8000, J_H=400.
            return abs(float(bz.K_meV) - k_jk_lit) <= 2.5e-2 * abs(k_jk_lit)

        assert_falsifiable(passes, 400.0, 0.0, what="Jackeli & Khaliullin (2009) 90-deg ferromagnetic Kitaev exchange")


    def test_white_huse_1993_bulk_energy_rejects_a_1e_3_exchange_anisotropy(self):
        from equipoise.cross_check import WHITE_HUSE1993_SPIN1_E0_PER_SITE, _spin1_bulk_e0_from_kennedy_chains

        def passes(jz):
            e0, err = _spin1_bulk_e0_from_kennedy_chains(jz=jz)
            # definition: the suite's bound, one finite-size error bar.
            return abs(e0 - WHITE_HUSE1993_SPIN1_E0_PER_SITE) <= err

        # definition: isotropic J_z = 1 against a 1e-3 exchange anisotropy, which shifts E0/L by ~5e-4.
        assert_falsifiable(passes, 1.0, 1.001, what="White & Huse (1993) S = 1 bulk energy")

    def test_stevens_factor_tables_reject_a_6j_sign_error(self):
        from unittest import mock

        import equipoise.single_ion as si
        from equipoise.cross_check import _stevens_factor_literature_errors

        orig = si.wigner_6j

        def passes(six_j):
            with mock.patch.object(si, "wigner_6j", six_j):
                alpha_err, abc_err = _stevens_factor_literature_errors()
            # definition: the suite's 1e-12 relative tolerance on exact rationals.
            return alpha_err <= 1.0e-12 and abc_err <= 1.0e-12

        assert_falsifiable(passes, orig, lambda *a: -orig(*a), what="Stevens factors with a 6j sign error")
        # A sign error in the rank-6 term alone leaves alpha_J intact; only the gamma_J column can catch it.
        assert_falsifiable(passes, orig, lambda j1, k, *a: -orig(j1, k, *a) if k == 6 else orig(j1, k, *a),
                           what="Stevens gamma_J with a rank-6 sign error")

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

    def test_3pole_nevanlinna_and_pade_reject_shifted_pole(self):
        import math
        from equipoise.analytic_continuation import continue_nevanlinna, continue_pade

        weights = np.array([0.28, 0.42, 0.30], dtype=np.float64)
        wn = (2.0 * np.arange(24, dtype=np.float64) + 1.0) * math.pi * 0.08
        w = np.linspace(-4.0, 4.0, 321, dtype=np.float64)
        eta = 0.20
        dw = float(w[1] - w[0])
        ref_poles = np.array([-1.8, -0.35, 1.45], dtype=np.float64)
        a_ref = np.sum(weights[:, None] * (eta / math.pi) / ((w[None, :] - ref_poles[:, None]) ** 2 + eta ** 2), axis=0)

        def passes(mid_pole):
            poles = np.array([-1.8, mid_pole, 1.45], dtype=np.float64)
            g_iw = np.sum(weights[:, None] / (1.0j * wn[None, :] - poles[:, None]), axis=0)
            nev = continue_nevanlinna(wn, g_iw, w, eta_meV=eta, norm_m0=1.0, project_noisy=False)
            pad = continue_pade(wn, g_iw, w, eta_meV=eta, norm_m0=1.0)
            # definition: 1e-8 L1 tolerance for exact 3-pole rational continuation.
            return (
                float(np.sum(np.abs(nev.spectral_density - a_ref)) * dw) <= 1.0e-8
                and float(np.sum(np.abs(pad.spectral_density - a_ref)) * dw) <= 1.0e-8
            )

        assert_falsifiable(passes, -0.35, -0.34, what="80-digit Nevanlinna & Pade 3-pole Lehmann reconstruction")

    def test_flex_weak_coupling_sigma_rejects_wrong_u_prefactor(self):
        from equipoise import fluctuation_dynamic as fd_mod
        from equipoise import fluctuation_flex as ff_mod
        from equipoise import fluctuation_pairing as fp_mod

        wtb = fp_mod.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0)
        u_s, kt_s, den_s, n_f = 0.06, 0.25, 0.70, 48
        flx = ff_mod.run_flex(wtb, fp_mod.hubbard_kernel([0], u_s), kT=kt_s, density=den_s, nk=6, n_freq=n_f, tol=1.0e-11, max_iter=80)
        ns = fp_mod.normal_state(wtb, nk=6, kT=kt_s, mu=float(flx.mu))
        x0_d = fd_mod.matsubara_bare_susceptibility(ns, n_matsubara=n_f, method="direct").x0[..., 0, 0]
        g_full = flx.green[:, :, :, 0, 0]
        sig_flex = flx.sigma[:, :, :, 0, 0]
        sig2 = np.zeros_like(sig_flex)
        for m_i in range(-(n_f - 1), n_f):
            x0_m = x0_d[m_i] if m_i >= 0 else np.conj(x0_d[-m_i])
            for n_idx in range(2 * n_f):
                src_idx = n_idx - m_i
                if 0 <= src_idx < 2 * n_f:
                    g_sl = g_full[src_idx]
                    acc = np.zeros((6, 6), dtype=np.complex128)
                    for qx in range(6):
                        for qy in range(6):
                            acc += x0_m[qx, qy] * np.roll(g_sl, shift=(qx, qy), axis=(0, 1))
                    sig2[n_idx] += (kt_s / 36.0) * (u_s ** 2) * acc
        mid = slice(n_f - 8, n_f + 8)
        scale = float(np.max(np.abs(sig2[mid])))

        def passes(prefactor):
            # definition: 2.5 % tolerance for O(U^3) remainder at U = 0.06 t.
            return float(np.max(np.abs(sig_flex[mid] - prefactor * sig2[mid]))) <= 2.5e-2 * scale

        assert_falsifiable(passes, 1.0, 1.05, what="FLEX weak-coupling 2nd-order self-energy prefactor")


class TestExactReferenceField(unittest.TestCase):
    def test_unknown_method_and_wrong_kind_are_refused(self):
        CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="ED")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "independent_implementation", 1.0, subject=("camps",), against=("lab",), exact_reference="DMRG")
        with self.assertRaises(ValueError):
            CheckRecord("c", 0.0, 1.0, "self_consistency", 1.0, exact_reference="ED")


class TestVdWSCOMagnetismAndSpinOrbitPairingStrength(unittest.TestCase):
    """Negative controls ensuring the 30th suite's checks reject wrong physical inputs."""

    def test_sco_spinodal_width_rejects_shifted_cooperativity(self):
        from equipoise.spin_crossover import (
            GPA_A3_TO_MEV,
            SpinCrossoverModel,
            SpinStateSpec,
            compute_sco_coexistence_and_hysteresis,
        )
        from equipoise.units import KB_MEV_PER_K

        ls = SpinStateSpec(label="LS", spin_s=0.0, e0_meV=0.0, volume_A3=46.0)
        hs = SpinStateSpec(label="HS", spin_s=2.0, orbital_degeneracy=3, e0_meV=110.0, volume_A3=52.0)
        kt = KB_MEV_PER_K * 200.0
        gam_ref = 3.0 * kt
        s_sp = math.sqrt(1.0 - 2.0 * kt / gam_ref)
        dp_exact = 2.0 * (gam_ref * s_sp - kt * math.log((1.0 + s_sp) / (1.0 - s_sp))) / (6.0 * GPA_A3_TO_MEV)

        def passes(gam_val: float) -> bool:
            c = compute_sco_coexistence_and_hysteresis(
                SpinCrossoverModel(low_spin=ls, high_spin=hs, cooperativity_gamma_meV=gam_val),
                temperature_K=200.0,
            )
            # definition: suite tolerance 1e-8 relative on exact Slichter-Drickamer spinodal width.
            return abs(c.hysteresis_width - dp_exact) <= 1.0e-8 * dp_exact

        assert_falsifiable(passes, gam_ref, gam_ref * 1.05, what="Slichter-Drickamer spinodal hysteresis width")

    def test_vdw_tyablikov_tc_rejects_shifted_xxz_anisotropy(self):
        from equipoise.units import KB_MEV_PER_K
        from equipoise.vdw_magnetism import VdWLayerSpec, build_vdw_multilayer_lswt, solve_tyablikov_callen_tc

        nk = 24
        qx = 2.0 * math.pi * np.arange(nk) / float(nk)
        g1, g2 = np.meshgrid(qx, qx, indexing="ij")
        w_ref = 1.5 * (4.0 * 0.4 + 4.0 * (2.0 - np.cos(g1) - np.cos(g2)))
        tc_ref = ((1.5 + 1.0) / (3.0 * float(np.mean(1.0 / w_ref)))) / KB_MEV_PER_K

        def passes(dj_val: float) -> bool:
            sp = VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-2.0, j1_xxz_delta_meV=-dj_val)
            r = solve_tyablikov_callen_tc(build_vdw_multilayer_lswt(sp, n_layers=1), nk=nk)
            # definition: suite tolerance 1e-6 relative on Callen-Watson lattice sum.
            return abs(r.tc_K - tc_ref) <= 1.0e-6 * tc_ref

        assert_falsifiable(passes, 0.4, 0.45, what="2D anisotropic Tyablikov Callen-Watson T_C")

    def test_spin_orbit_su2_parity_rejects_finite_rashba_soc(self):
        from equipoise.fluctuation_pairing import (
            bare_susceptibility,
            hubbard_kernel,
            layered_stack_wannier,
            normal_state,
            rpa_susceptibility,
        )
        from equipoise.spin_orbit_pairing import SpinorTightBinding, compute_spinful_pauli_rpa

        wtb = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        kern = hubbard_kernel(wtb.orbital_site_indices, U=220.0)
        ns = normal_state(wtb, nk=(8, 8), kT=20.0, mu=-30.0)
        rpa_ref = rpa_susceptibility(bare_susceptibility(ns, kern.pairs, use_cpp=False), kern)
        assert rpa_ref.chi_spin is not None
        scale = float(np.max(np.abs(rpa_ref.chi_spin)))

        def passes(rashba_val: float) -> bool:
            stb = SpinorTightBinding.from_spinless_wannier(wtb, rashba_soc=rashba_val)
            rpa_sp = compute_spinful_pauli_rpa(stb, kern, nk=(8, 8), kT=20.0, mu=-30.0)
            assert rpa_sp.chi_pauli is not None
            # definition: suite tolerance 1e-10 relative on SU(2) spin-RPA parity.
            return float(np.max(np.abs(rpa_sp.chi_pauli[:, :, 1::4, 1::4] - rpa_ref.chi_spin))) <= 1.0e-10 * scale

        assert_falsifiable(passes, 0.0, 20.0, what="SU(2) zero-SOC spinful Pauli RPA parity")

    def test_spin_orbit_ising_hc2_and_bdg_tc_reject_shifted_soc_and_interaction(self):
        from equipoise.fluctuation_pairing import hubbard_kernel, layered_stack_wannier
        from equipoise.spin_orbit_pairing import (
            SpinorTightBinding,
            compute_ising_pauli_critical_field,
            compute_spinful_pauli_rpa,
            solve_spin_orbit_pairing_gap,
        )

        wtb_is = layered_stack_wannier(t=100.0, t_prime=0.0, n_layers=1)
        # ref: exact 16x16 4-branch spin-projector root h_c2 = 12.595688727126355 meV at beta = 50 meV
        hc2_ref = 12.595688727126355

        def passes_hc2(beta_soc: float) -> bool:
            stb = SpinorTightBinding.from_spinless_wannier(wtb_is, ising_soc=beta_soc, ising_bond_axis="x")
            res = compute_ising_pauli_critical_field(stb, kT_c0=6.0, kT_eval=1.5, nk=16)
            # definition: suite tolerance 1e-8 relative on Ising H_{c2} root.
            return abs(res["zeeman_hc2_meV"] - hc2_ref) <= 1.0e-8 * hc2_ref

        assert_falsifiable(passes_hc2, 50.0, 48.0, what="Ising-SOC in-plane Pauli critical field root")

        wtb_sq = layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
        stb_su2 = SpinorTightBinding.from_spinless_wannier(wtb_sq)
        u_cal = float(
            compute_ising_pauli_critical_field(stb_su2, kT_c0=10.0, kT_eval=5.0, nk=8, mu=-30.0)["u_attr_calibrated_meV"]
        )

        def passes_tc(scale_u: float) -> bool:
            kern = hubbard_kernel(wtb_sq.orbital_site_indices, U=-scale_u * u_cal)
            rpa = compute_spinful_pauli_rpa(stb_su2, kern, nk=(8, 8), kT=10.0, mu=-30.0)
            gap = solve_spin_orbit_pairing_gap(stb_su2, rpa, kern, n_eig=1, include_rpa_fluctuation=False)
            # definition: suite tolerance 1e-8 on linearized Cooper eigenvalue lambda(T_c) == 1.
            return abs(float(gap.eigenvalues[0]) - 1.0) <= 1.0e-8

        assert_falsifiable(passes_tc, 1.0, 0.5, what="linearized Cooper gap eigenvalue normalization at T_c")

    def test_tpsc_weak_coupling_self_energy_rejects_wrong_prefactor(self):
        from equipoise.fluctuation_flex import run_flex
        from equipoise.fluctuation_pairing import hubbard_kernel, layered_stack_wannier
        from equipoise.tpsc_correlations import run_tpsc

        wtb = layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0)
        tpsc = run_tpsc(wtb, U=0.06, nk=6, kT=0.25, density=0.70, n_freq=48, compute_self_energy=True)
        flx = run_flex(wtb, hubbard_kernel([0], 0.06), kT=0.25, density=0.70, nk=6, n_freq=48, tol=1.0e-11, max_iter=80)
        assert tpsc.sigma_tpsc is not None
        mid = slice(40, 56)
        scale = float(np.max(np.abs(flx.sigma[mid])))

        def passes(prefactor: float) -> bool:
            # definition: suite tolerance 2.5 % on weak-coupling TPSC vs FLEX self-energy.
            return float(np.max(np.abs(prefactor * tpsc.sigma_tpsc[mid] - flx.sigma[mid]))) <= 2.5e-2 * scale

        assert_falsifiable(passes, 1.0, 1.06, what="TPSC weak-coupling self-energy prefactor vs FLEX")

    def test_tpsc_3d_cell_green_integral_rejects_wrong_dimension_scaling(self):
        from equipoise.fluctuation_filon import _gauss_legendre
        from equipoise.tpsc_correlations import _schwinger_3d_cell_integral

        x_gl, w_gl = _gauss_legendre(16)
        t_max = math.asinh(1.0)
        t_gl = 0.5 * t_max * (x_gl + 1.0)
        exact = 24.0 * 0.5 * t_max * float(np.dot(w_gl, np.arctan(np.tanh(t_gl))))

        def passes(a2_val: float) -> bool:
            val = _schwinger_3d_cell_integral(0.0, 1.0, 1.0, a2_val)
            # definition: suite tolerance 1e-10 relative on 3D critical cell Green integral.
            return abs(val - exact) <= 1.0e-10 * exact

        assert_falsifiable(passes, 1.0, 0.99, what="3D TPSC critical cell Schwinger integral")

    def test_tpsc_spinor_su2_parity_rejects_exchange_anisotropy(self):
        from equipoise.fluctuation_pairing import layered_stack_wannier
        from equipoise.spin_orbit_pairing import SpinorTightBinding
        from equipoise.tpsc_correlations import run_spinor_tpsc, run_tpsc

        wtb = layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.20, t_perp=0.0)
        ref = run_tpsc(wtb, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=24, compute_self_energy=False)
        stb = SpinorTightBinding.from_spinless_wannier(wtb, ising_soc=0.0, rashba_soc=0.0)
        scale = float(ref.u_spin_sites[0])

        def passes(gz_val: float) -> bool:
            r = run_spinor_tpsc(
                stb, U=3.5, spin_exchange_anisotropy=(1.0, 1.0, gz_val), nk=(6, 6), kT=0.25, density=0.85, n_freq=24
            )
            # definition: suite tolerance 1e-9 relative on SU(2) spinor TPSC parity.
            return abs(float(r.u_spin_sites[0]) - scale) <= 1.0e-9 * scale

        assert_falsifiable(passes, 1.0, 1.05, what="SU(2) spinor TPSC vs spinless TPSC parity")


if __name__ == "__main__":
    unittest.main()
