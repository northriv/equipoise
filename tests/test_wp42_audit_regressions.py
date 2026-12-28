# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP42 Regression Tests
=====================
Covers WP42 remediations (`V21-1`–`V21-10` and unharnessed small items):
  - `V21-1`: Scheil post-solute-exhaustion pure solvent evaporation & over-evaporation refusal
  - `V21-2`: Scheil full-crystallization `max_instantaneous_drift` and `decant_temperature_for_drift_limit_K`
  - `V21-3`, Small #3/#4: `find_selective_leaching_window` ligand passivation (`AgCl`), `ligand_activities_M`,
    and `include_builtin_aqueous_ions=True` with open ligands
  - `V21-4`: consistent `[meV / non-(O, H) atom]` driving force for ligand-bearing fluxes
  - `V21-5`: back-scattering (`~178 deg`) Scherrer broad-tail window invariance
  - `V21-6`, Small #1/#2: HC3 sandwich SEs under Poisson counting noise, explicit `intensity_sigma`,
    $5\sigma$ background-only signal gating, and underdetermined-DOF `NaN` uncertainties
  - `V21-7`, `V21-8`, `V21-9`: coarse 2D lattice-pair global minimum search, nonlinear profile-likelihood
    identifiability, and $\Delta\chi^2$-based competing-minimum identifiability
  - `V21-10`: memory-capped `run_flex_gap` retry in `find_pairing_instability_temperature`
  - Small #5: softening-point context in external-overpressure ampoule warnings
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from equipoise import container_compatibility as cc
from equipoise import fluctuation_flex_gap as ffg
from equipoise import fluctuation_instability as fi
from equipoise import fluctuation_pairing as fp
from equipoise import melt_growth as mg
from equipoise import pourbaix_leaching as pl
from equipoise import powder_xrd as pxrd
from equipoise.abinitio import CrystalSite, CrystalStructure, WannierTightBinding
from equipoise.verification import assert_falsifiable, within, worst

KB_EV = 8.617333262e-5  # ref: CODATA 2018 Boltzmann constant in eV/K


def _cubic_crystal(a_A: float, el: str = "Al", fcc: bool = True) -> CrystalStructure:
    pts = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)] if fcc else [(0.0, 0.0, 0.0)]
    sites = [CrystalSite(i, f"{el}{i}", el, p, tuple(a_A * x for x in p)) for i, p in enumerate(pts)]
    return CrystalStructure(np.diag([a_A, a_A, a_A]), sites, formula=el)


class TestWP42AuditRegressions(unittest.TestCase):
    def test_v21_1_and_v21_2_scheil_post_exhaustion_evap_and_full_drift(self) -> None:
        # analytic (V21-1): after all 0.50 mol solutes crystallize, continued solvent evaporation reduces liquid F only
        liq = mg.CalphadLiquidModel([
            mg.LiquidEndmemberSpec("A", {"A": 1.0}, 1500.0, 0.35, 0.0),
            mg.LiquidEndmemberSpec("B", {"B": 1.0}, 1500.0, 0.35, 0.0),
            mg.LiquidEndmemberSpec("F", {"F": 1.0}, 900.0, 0.1, 0.0),
        ])
        sub = mg.SublatticePartitionSpec("AB", 1.0, ("A", "B"), {"A": "A", "B": "B"}, {"A": 0.0, "B": 0.06})
        fu = [0.0, 0.25, 0.50, 0.50, 0.50]
        ev = [0.0, 0.10, 0.20, 0.35, 0.50]
        res = mg.simulate_scheil_gulliver_crystallization(
            liq, sub, {"A": 0.30, "B": 0.20, "F": 1.0}, list(np.linspace(1300.0, 1100.0, 5)), fu,
            evaporated_solvent_moles_schedule={"F": ev},
        )
        max_liq_err = float(worst([abs(st.remaining_liquid_moles - (1.50 - f - e)) for st, f, e in zip(res.steps, fu, ev)]))
        assert_falsifiable(
            lambda err: within(err, 1.0e-6),  # analytic: exact mass conservation
            max_liq_err,
            0.1,
            what="V21-1 post-exhaustion evaporation liquid conservation",
        )
        # Control: evaporating more F than exists must raise ValueError
        with self.assertRaises(ValueError):
            mg.simulate_scheil_gulliver_crystallization(
                liq, sub, {"A": 0.30, "B": 0.20, "F": 1.0}, list(np.linspace(1300.0, 1100.0, 5)), fu,
                evaporated_solvent_moles_schedule={"F": [0.0, 0.2, 0.4, 0.8, 1.15]},
            )

        # analytic (V21-2): full crystallization limit gives last solid = pure rejected B, so max_instantaneous_drift == y0(A)
        # With dE = 0.045 eV, terminal-leaf subdivision keeps drift error ~0.02% whereas omitting it gives 0.7%-1.7%.
        a_m, b_m, de_v = 0.32, 0.22, 0.045
        q0 = a_m * math.exp(de_v / (KB_EV * 1300.0))
        y0_a = q0 / (q0 + b_m)  # analytic: initial equilibrium site fraction of preferred species A
        sub2 = mg.SublatticePartitionSpec("AB", 1.0, ("A", "B"), {"A": "A", "B": "B"}, {"A": 0.0, "B": de_v})
        for n_pts in (2, 5):
            r_full = mg.simulate_scheil_gulliver_crystallization(
                liq, sub2, {"A": a_m, "B": b_m, "F": 1.0},
                list(np.linspace(1300.0, 1100.0, n_pts)),
                list(np.linspace(0.0, a_m + b_m, n_pts)),
            )
            assert_falsifiable(
                lambda rel: within(rel, 3.0e-3),  # analytic: terminal-leaf subdivision matches exact y0(A) within 0.3%
                abs(r_full.max_instantaneous_drift / y0_a - 1.0),
                0.015,
                what=f"V21-2 full crystallization drift ({n_pts} points)",
            )
            self.assertIsNotNone(r_full.decant_temperature_for_drift_limit_K)
            self.assertGreater(float(r_full.decant_temperature_for_drift_limit_K), 1101.0)  # definition: before end T=1100 K

    def test_v21_3_v21_4_pourbaix_passivation_unit_and_ligand_activities(self) -> None:
        # analytic (V21-3 + Small #3): Ag in 0.08 M Cl- at Eh=0.879 V is passivated by AgCl (driving force ~25 meV < 50 meV)
        kj = lambda n, t, c, g, z=0: pl.PourbaixSpeciesSpec.from_kJ_per_mol(n, t, c, g, z)
        pool_pass = [
            pl.PourbaixSpeciesSpec("Ag", "solid", {"Ag": 1.0}, 0.0),
            kj("Ag2O", "solid", {"Ag": 2.0, "O": 1.0}, -11.2),
            kj("AgCl", "solid", {"Ag": 1.0, "Cl": 1.0}, -109.789),  # ref: NBS/Pourbaix AgCl(s)
            kj("Ag+", "aqueous", {"Ag": 1.0}, 77.107, 1),  # ref: NBS/Pourbaix Ag+(aq)
            kj("AgCl2-", "aqueous", {"Ag": 1.0, "Cl": 2.0}, -215.4, -1),  # ref: NBS/Pourbaix AgCl2-(aq)
            kj("Cl-", "aqueous", {"Cl": 1.0}, -131.228, -1),  # ref: NBS/Pourbaix Cl-(aq)
            kj("TiO2", "solid", {"Ti": 1.0, "O": 2.0}, -888.8),
            kj("TiO2+", "aqueous", {"Ti": 1.0, "O": 1.0}, -577.4, 2),
        ]
        r_low = pl.find_selective_leaching_window(
            pool_pass, "TiO2", "Ag", [0.0],
            eh_V_for_pH_fn=lambda _ph: 0.879,
            available_ligand_elements=("Cl",),
            ligand_activities_M={"Cl": 0.08},
        )
        self.assertFalse(r_low.has_selective_window)
        # Control: at 1.5 M Cl-, AgCl + Cl- -> AgCl2- exceeds 50 meV/atom and opens the window
        r_high = pl.find_selective_leaching_window(
            pool_pass, "TiO2", "Ag", [0.0],
            eh_V_for_pH_fn=lambda _ph: 0.879,
            available_ligand_elements=("Cl",),
            ligand_activities_M={"Cl": 1.5},
        )
        self.assertTrue(r_high.has_selective_window)
        # Small #4: include_builtin_aqueous_ions=True supplies Cl- automatically when omitted from species_pool
        pool_no_cl = [s for s in pool_pass if s.name != "Cl-"]
        r_builtin = pl.find_selective_leaching_window(
            pool_no_cl, "TiO2", "Ag", [0.0],
            eh_V_for_pH_fn=lambda _ph: 0.879,
            include_builtin_aqueous_ions=True,
            available_ligand_elements=("Cl",),
            ligand_activities_M={"Cl": 1.5},
        )
        self.assertTrue(r_builtin.has_selective_window)
        # Small #3 validation: undeclared ligand in ligand_activities_M must raise ValueError
        with self.assertRaises(ValueError):
            pl.evaluate_pourbaix_stability_point(
                pool_pass, "Ag", 0.0, 0.879, available_ligand_elements=(), ligand_activities_M={"Cl": 0.1}
            )
        # Verify target-phase stability also honors ligand_activities_M inside find_selective_leaching_window:
        # At Eh = 0.255 V, Ag + Cl- -> AgCl + e- (E0 = 0.2223 V at 1 M Cl-) is above E0 by 32.7 mV (> 10 meV/atom) at 1 M Cl-,
        # so Ag passivates/corrodes at [Cl-] = 2.0 M (window closed), whereas at [Cl-] = 1e-3 M E shifts up by +0.177 V
        # keeping target Ag stable while flux Zn dissolves (window open).
        pool_tgt = pool_pass + [
            pl.PourbaixSpeciesSpec("Zn", "solid", {"Zn": 1.0}, 0.0),
            kj("Zn2+", "aqueous", {"Zn": 1.0}, -147.06, 2),  # ref: NBS/Pourbaix Zn2+(aq)
        ]
        w_dilute_cl = pl.find_selective_leaching_window(
            pool_tgt, "Ag", "Zn", [0.0],
            eh_V_for_pH_fn=lambda _ph: 0.255,
            available_ligand_elements=("Cl",),
            ligand_activities_M={"Cl": 1.0e-3},
        )
        w_conc_cl = pl.find_selective_leaching_window(
            pool_tgt, "Ag", "Zn", [0.0],
            eh_V_for_pH_fn=lambda _ph: 0.255,
            available_ligand_elements=("Cl",),
            ligand_activities_M={"Cl": 2.0},
        )
        self.assertTrue(w_dilute_cl.has_selective_window)
        self.assertFalse(w_conc_cl.has_selective_window)

        # analytic (V21-4): ligand-bearing flux A3BCl6 (10 non-(O,H) atoms) has identical driving force per non-(O,H) atom
        # whether Cl is declared open or not.
        cl_s = pl.PourbaixSpeciesSpec("Cl-", "aqueous", {"Cl": 1.0}, -1.36, charge=-1)
        a_s = pl.PourbaixSpeciesSpec("A+", "aqueous", {"A": 1.0}, -2.80, charge=1)
        b_s = pl.PourbaixSpeciesSpec("B3+", "aqueous", {"B": 1.0}, -5.20, charge=3)
        t_sol = pl.PourbaixSpeciesSpec("T", "solid", {"T": 1.0, "O": 2.0}, -9.0)
        t_aq = pl.PourbaixSpeciesSpec("T+", "aqueous", {"T": 1.0}, 0.0, charge=1)
        ph_v, eh_v = 0.0, 0.85
        aq_fu = (
            3.0 * pl.evaluate_pourbaix_species_potential(a_s, ph_v, eh_v, aqueous_activity_M=1.0)
            + pl.evaluate_pourbaix_species_potential(b_s, ph_v, eh_v, aqueous_activity_M=1.0)
            + 6.0 * pl.evaluate_pourbaix_species_potential(cl_s, ph_v, eh_v, aqueous_activity_M=1.0)
        )
        want_mev = 35.0  # analytic: 35 meV / non-(O,H) atom < 50 meV threshold -> no window
        flux_cl = pl.PourbaixSpeciesSpec("A3BCl6", "solid", {"A": 3.0, "B": 1.0, "Cl": 6.0}, aq_fu + 10.0 * want_mev / 1000.0)
        p_unit = [flux_cl, a_s, b_s, cl_s, t_sol, t_aq]
        pt_closed = pl.evaluate_pourbaix_stability_point(p_unit, "A3BCl6", ph_v, eh_v, aqueous_activity_M=1.0)
        pt_open = pl.evaluate_pourbaix_stability_point(
            p_unit, "A3BCl6", ph_v, eh_v, aqueous_activity_M=1.0, available_ligand_elements=("Cl",)
        )
        assert_falsifiable(
            lambda err: within(err, 1.0e-6),  # analytic: exact non-(O,H) atom normalization
            abs(pt_open.energy_above_pourbaix_hull_meV_per_atom - want_mev),
            want_mev * (10.0 / 4.0 - 1.0),
            what="V21-4 open-ligand per non-(O,H) atom normalization",
        )
        self.assertTrue(within(abs(pt_open.energy_above_pourbaix_hull_meV_per_atom - pt_closed.energy_above_pourbaix_hull_meV_per_atom), 1.0e-6))

    def test_v21_5_xrd_backscattering_window_invariance(self) -> None:
        # definition (V21-5): small crystallite (8 nm) with a line near 178 deg must give window-invariant intensity in [100, 140]
        lam = 1.5406  # ref: Cu Ka1 wavelength in Angstrom
        tt_line = 178.0
        a_cell = lam * math.sqrt(13.0) / (2.0 * math.sin(math.radians(0.5 * tt_line)))
        s = _cubic_crystal(a_cell, el="Al", fcc=False)
        narrow = pxrd.simulate_powder_xrd(s, two_theta_min_deg=100.0, two_theta_max_deg=140.0, step_deg=0.1, crystallite_size_nm=8.0)
        wide = pxrd.simulate_powder_xrd(s, two_theta_min_deg=5.0, two_theta_max_deg=179.8, step_deg=0.1, crystallite_size_nm=8.0)
        w_on_n = np.interp(narrow.two_theta_grid_deg, wide.two_theta_grid_deg, wide.absolute_profile_intensity)
        rel_diff = float(worst(np.abs(narrow.absolute_profile_intensity - w_on_n)) / worst(np.abs(w_on_n)))
        assert_falsifiable(
            lambda d: within(d, 0.01),  # definition: window independence within 1%
            rel_diff,
            0.15,
            what="V21-5 back-scattering 1/cos(theta) window invariance",
        )

    def test_v21_6_to_v21_9_and_xrd_small_items(self) -> None:
        rng = np.random.default_rng(4242)
        pat_al = pxrd.simulate_powder_xrd(_cubic_crystal(4.05, "Al"), two_theta_min_deg=25.0, two_theta_max_deg=80.0, step_deg=0.1)
        pat_cu = pxrd.simulate_powder_xrd(_cubic_crystal(3.61, "Cu"), two_theta_min_deg=25.0, two_theta_max_deg=80.0, step_deg=0.1)
        y0 = 0.55 * pat_al.absolute_profile_intensity + 0.45 * pat_cu.absolute_profile_intensity
        y0 = y0 / float(np.max(y0))

        # analytic (V21-6): HC3 sandwich SE matches empirical scatter under Poisson counting noise
        vals = []
        for _ in range(40):
            y_cnt = rng.poisson(2500.0 * y0 + 20.0).astype(np.float64)
            ru = pxrd.unmix_multiphase_xrd_weights(
                pat_al.two_theta_grid_deg, y_cnt, [pat_al, pat_cu], phase_names=["Al", "Cu"],
                refine_lattice_strain=False, refine_peak_width=False,
            )
            vals.append((ru.volume_fractions["Al"], ru.volume_fraction_errors["Al"]))
        f_arr, e_arr = np.array(vals).T
        ratio_se = float(f_arr.std(ddof=1) / e_arr.mean())
        assert_falsifiable(
            lambda q: 0.65 < q < 1.5,  # definition: reported SE within [0.65, 1.5] of empirical scatter
            ratio_se,
            3.5,
            what="V21-6 HC3 sandwich SE under Poisson counting noise",
        )

        # definition (Small #1): pure noise / zero signal must be marked unidentifiable with NaN errors
        r_zero = pxrd.unmix_multiphase_xrd_weights(
            pat_al.two_theta_grid_deg, np.zeros_like(y0), [pat_al, pat_cu], phase_names=["Al", "Cu"],
            refine_lattice_strain=False, refine_peak_width=False,
        )
        self.assertFalse(r_zero.is_identifiable)
        self.assertTrue(math.isnan(r_zero.volume_fraction_errors["Al"]))

        # definition (Small #2): fewer/equal points than fitted parameters gives NaN errors and is_identifiable=False
        r_few = pxrd.unmix_multiphase_xrd_weights(
            pat_al.two_theta_grid_deg[:4], y0[:4], [pat_al, pat_cu], phase_names=["Al", "Cu"],
            fit_linear_background=True, refine_lattice_strain=False, refine_peak_width=False,
        )
        self.assertFalse(r_few.is_identifiable)
        self.assertTrue(math.isnan(r_few.volume_fraction_errors["Al"]))

        # definition (V21-6 optional intensity_sigma): explicit pointwise sigma yields SE matching empirical scatter
        y_sig = 2500.0 * y0 + 20.0
        sig_pt = np.sqrt(y_sig)
        vals_sig = []
        for _ in range(30):
            r_sig = pxrd.unmix_multiphase_xrd_weights(
                pat_al.two_theta_grid_deg, y_sig + sig_pt * rng.normal(size=y_sig.size), [pat_al, pat_cu],
                phase_names=["Al", "Cu"], refine_lattice_strain=False, refine_peak_width=False, intensity_sigma=sig_pt,
            )
            self.assertTrue(r_sig.is_identifiable)
            vals_sig.append((r_sig.volume_fractions["Al"], r_sig.volume_fraction_errors["Al"]))
        f_sig, e_sig = np.array(vals_sig).T
        assert_falsifiable(
            lambda q: 0.65 < q < 1.5,  # analytic: WLS standard error matches empirical scatter within [0.65, 1.5]
            float(f_sig.std(ddof=1) / e_sig.mean()),
            3.5,
            what="V21-6 explicit intensity_sigma SE vs empirical scatter",
        )

        # definition (V21-7): strained 0.2% Ag/Au draw #6 (seed 21) requires 2D coarse lattice-pair search
        # (without it, chi^2 is worse than the exact-pattern fit by +267).
        rng_v7 = np.random.default_rng([21, 2107])
        for _draw_i in range(6):
            els_7 = [str(z) for z in rng_v7.permutation(["Ag", "Au"])]
            x_7 = round(float(rng_v7.uniform(0.25, 0.75)), 2)
            a_7 = float(rng_v7.uniform(3.8, 4.1))
            q_7 = rng_v7.uniform(-0.004, 0.004, 2)
            p_a7 = pxrd.simulate_powder_xrd(_cubic_crystal(a_7, els_7[0]), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
            p_b7 = pxrd.simulate_powder_xrd(_cubic_crystal(a_7 * 1.002, els_7[1]), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
            s_a7 = pxrd.simulate_powder_xrd(_cubic_crystal(a_7 * (1.0 + float(q_7[0])), els_7[0]), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05).absolute_profile_intensity
            s_b7 = pxrd.simulate_powder_xrd(_cubic_crystal(a_7 * 1.002 * (1.0 + float(q_7[1])), els_7[1]), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05).absolute_profile_intensity
            y_c7 = x_7 * s_a7 + (1.0 - x_7) * s_b7
            m_7 = float(np.max(y_c7))
            y_obs_7 = y_c7 / m_7 + 0.003 * rng_v7.normal(size=y_c7.size)
        m_lin7 = np.column_stack([s_a7 / m_7, s_b7 / m_7, np.ones_like(y_obs_7), p_a7.two_theta_grid_deg])
        r_true_7 = float(np.linalg.norm(y_obs_7 - m_lin7 @ np.linalg.lstsq(m_lin7, y_obs_7, rcond=None)[0]))
        r_v7 = pxrd.unmix_multiphase_xrd_weights(p_a7.two_theta_grid_deg, y_obs_7, [p_a7, p_b7], phase_names=["P", "Q"])
        dchi2_v7 = (float(np.linalg.norm(y_obs_7 - r_v7.fitted_intensity)) ** 2 - r_true_7 ** 2) / (0.003 ** 2)
        assert_falsifiable(
            lambda c: c < 25.0,  # definition: global 2D lattice-pair minimum within 5 sigma (+25 chi^2) of true pattern
            dchi2_v7,
            250.0,
            what="V21-7 2D coarse lattice-pair global minimum search",
        )

        # definition (V21-8): profile-likelihood nonlinear refit catches strained Al/Au near-degeneracy (seed 100064
        # returns 0.974 as identifiable if profile-likelihood refit is disabled).
        rng_v8 = np.random.default_rng(100064)
        a_v8 = float(rng_v8.uniform(3.8, 4.1))
        q_v8 = rng_v8.uniform(-0.003, 0.003, 2)
        p_al_ref = pxrd.simulate_powder_xrd(_cubic_crystal(a_v8, "Al"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
        p_au_ref = pxrd.simulate_powder_xrd(_cubic_crystal(a_v8 * 1.0026, "Au"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
        s_al = pxrd.simulate_powder_xrd(_cubic_crystal(a_v8 * (1.0 + float(q_v8[0])), "Al"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05).absolute_profile_intensity
        s_au = pxrd.simulate_powder_xrd(_cubic_crystal(a_v8 * 1.0026 * (1.0 + float(q_v8[1])), "Au"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05).absolute_profile_intensity
        y_v8 = 0.51 * s_al + 0.49 * s_au
        y_v8 = y_v8 / float(np.max(y_v8)) + 0.005 * rng_v8.normal(size=y_v8.size)
        r_v8 = pxrd.unmix_multiphase_xrd_weights(p_al_ref.two_theta_grid_deg, y_v8, [p_al_ref, p_au_ref], phase_names=["Al", "Au"])
        self.assertFalse(
            r_v8.is_identifiable
            and not r_v8.warnings
            and abs(r_v8.volume_fractions["Al"] - 0.51) > max(0.15, 4.0 * r_v8.volume_fraction_errors["Al"])
        )

        # definition (V21-9): identical lattices must never be identifiable, whereas distinct 0.23% Au/Ag
        # even at 1.0% noise (where 2% of residual norm^2 would be ~64 >> 16) stays identifiable!
        a0 = 4.08
        p_au = pxrd.simulate_powder_xrd(_cubic_crystal(a0, "Au"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
        p_ag_same = pxrd.simulate_powder_xrd(_cubic_crystal(a0, "Ag"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
        y_same = 0.6 * p_au.absolute_profile_intensity + 0.4 * p_ag_same.absolute_profile_intensity
        y_same = y_same / float(np.max(y_same)) + 0.01 * rng.normal(size=y_same.size)
        r_same = pxrd.unmix_multiphase_xrd_weights(
            p_au.two_theta_grid_deg, y_same, [p_au, p_ag_same], phase_names=["Au", "Ag"], refine_peak_width=False
        )
        self.assertFalse(r_same.is_identifiable)

        p_ag_sep = pxrd.simulate_powder_xrd(_cubic_crystal(a0 * 1.0023, "Ag"), two_theta_min_deg=30.0, two_theta_max_deg=110.0, step_deg=0.05)
        y_sep = 0.52 * p_au.absolute_profile_intensity + 0.48 * p_ag_sep.absolute_profile_intensity
        y_sep = y_sep / float(np.max(y_sep)) + 0.01 * np.random.default_rng(909).normal(size=y_sep.size)
        r_sep = pxrd.unmix_multiphase_xrd_weights(
            p_au.two_theta_grid_deg, y_sep, [p_au, p_ag_sep], phase_names=["Au", "Ag"], refine_peak_width=False
        )
        self.assertTrue(r_sep.is_identifiable)
        assert_falsifiable(
            lambda err: within(err, 0.06),  # definition: accurate global minimum within 6% at 1% noise
            abs(r_sep.volume_fractions["Au"] - 0.52),
            0.35,
            what="V21-9 0.23% Au/Ag 1%-noise identifiability",
        )

    def test_v21_10_flex_instability_memory_capped_retry_and_ampoule_warning(self) -> None:
        # definition (V21-10): memory-capped gap retry must return a result instead of raising FluctuationPairingRefusal
        m = 6
        h_map = {r: -np.eye(m, dtype=np.complex128) for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))}
        h_map[(0, 0, 0)] = -0.02 * (np.eye(m, k=1) + np.eye(m, k=-1)).astype(np.complex128)
        r_keys = sorted(h_map)
        tb = WannierTightBinding(
            num_wann=m,
            r_vectors=np.array(r_keys, dtype=np.int64),
            ndegen=np.ones(len(r_keys), dtype=np.int64),
            h_r_meV=np.array([h_map[r] for r in r_keys], dtype=np.complex128),
            orbital_site_indices=list(range(m)),
            orbital_labels=[f"o{i}" for i in range(m)],
        )
        kern = fp.hubbard_kernel(list(range(m)), 3.0)
        orig_solve = ffg.solve_flex_gap

        def _capped(fr, *a, **k):
            k["max_bytes"] = 16 * (fr.state.h_k.size + fr.green.size) * 104 + 96 * fr.green.size
            return orig_solve(fr, *a, **k)

        ffg.solve_flex_gap = _capped
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = fi.find_pairing_instability_temperature(
                    tb, kern, kT_min=0.05, kT_max=0.15, density=0.85 * m,
                    nk=4, target_eigenvalue=0.32, n_freq_max=24, solver="flex",
                )
        finally:
            ffg.solve_flex_gap = orig_solve
        self.assertTrue(bool(res.points))

        # definition (Small #5): external overpressure below softening point warns with softening context and is_safe=None
        amp = cc.audit_sealed_ampoule_pressure_safety(
            inner_diameter_mm=8.0, outer_diameter_mm=11.0, temperature_K=1380.0,
            internal_pressure_bar=0.05, external_pressure_bar=1.0, softening_point_K=1473.0,
        )
        self.assertIs(amp.is_safe, None)
        self.assertTrue(any("soften" in w.lower() for w in amp.warnings))


if __name__ == "__main__":
    unittest.main()
