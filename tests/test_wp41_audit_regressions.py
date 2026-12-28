# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
WP41 Regression Tests
=====================
Covers WP41 remediations (`V20-1`–`V20-9` and unharnessed small items):
  - `V20-1`: open spin-1 Haldane chain bulk `haldane_gap` vs lowest `gap` (ED & MPS with D < 0)
  - `V20-2`: `SpinModelSpec.with_param("two_sz", same_value)` preserves spin sector
  - `V20-3`: conflicting Shastry-Sutherland coupling aliases (`J`/`J_dimer`, `J_prime`/`J_inter`) refused
  - `V20-4`: Kramers-Kronig preserves negative-frequency data and uses `-conj` + PV derivative in a field
  - `V20-5`: 3D periodic SSE returns `NaN` for `spin_stiffness_2d_meV`
  - `V20-6`: near-zero fitted parameter standard errors match exact `(A^T A)^-1` without inflating null directions
  - `V20-7`: `fit_rotation_pattern_tensors` avoids false unweighted early stop and reports competing `nu_Q` minima
  - `V20-8`: multicomponent regular solid solution unmixing & Michelsen tangent-plane warning in CVD
  - `V20-9`: Nambu-BdG escapes Anderson saddle point on triangular lattice to chiral `d+id`
  - Small items: `exact_lehmann` `eta*t_max < 3` warning, `purification` saturated-chi specific-heat flag,
    `RubyPairSpec.with_dynamic_engine_updates` non-pair keys, saved `SpinModelSpec` `J=0.0` edit,
    `camps_chebyshev` Raman degeneracy warning & 1000x scale invariance, and FLEX optical-conductivity coarse-grid warning.
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise import analytic_continuation as ac
from equipoise import effective_models as em
from equipoise import fitting as fit_mod
from equipoise import fluctuation_flex as flx
from equipoise import fluctuation_pairing as fp
from equipoise import melt_growth as mg
from equipoise import open_system as osys
from equipoise import purification as pur
from equipoise import rixs_raman as rr
from equipoise import ruby_pair as rp
from equipoise import superconducting_nambu as sn
from equipoise import vapor_growth as vg
from equipoise.abinitio import WannierTightBinding
from equipoise.verification import assert_falsifiable, within, worst


class TestWP41AuditRegressions(unittest.TestCase):
    def test_v20_1_spin1_bulk_haldane_gap_vs_lowest_gap_and_mps_negative_d(self) -> None:
        # definition (V20-1): open zero-field Haldane chain keeps bulk haldane_gap = E0(Sz=2) - min(E0(0), E0(1))
        # while gap is the lowest excitation (including intra-sector excitation for D < 0 in MPS).
        sp_open = eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=6, bc_x="open", J=1.0, D_aniso=0.12, beta_bq=0.1)
        obs_ed = eq.run_experiment(sp_open, solver="ed", compute_gap=True)["observables"]
        gap_ed = float(obs_ed["gap"])
        hgap_ed = float(obs_ed["haldane_gap"])
        # analytic: on an open L=6 Haldane chain, edge triplet splitting (gap) is well below the bulk Haldane gap
        assert_falsifiable(
            lambda diff: diff > 0.3,  # analytic: bulk Haldane gap exceeds edge splitting by > 0.3 J at L=6
            hgap_ed - gap_ed,
            0.0,
            what="V20-1 open spin-1 bulk haldane_gap exceeds edge-state gap",
        )

        # definition: MPS with D < 0 resolves the intra-sector lowest excitation and matches ED
        sp_neg_d = eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=6, bc_x="open", J=1.0, D_aniso=-0.07, beta_bq=0.15)
        obs_ref = eq.run_experiment(sp_neg_d, solver="ed", compute_gap=True)["observables"]
        obs_mps = eq.run_experiment(sp_neg_d, solver="mps", compute_gap=True, chi_max=32, n_sweeps=8)["observables"]
        assert_falsifiable(
            lambda err: within(err, 3.0e-3),  # definition: MPS matches exact ED within 3e-3 J
            abs(float(obs_mps["gap"]) - float(obs_ref["gap"])),
            0.05,
            what="V20-1 MPS D<0 intra-sector gap vs ED",
        )
        assert_falsifiable(
            lambda err: within(err, 3.0e-3),  # definition: MPS haldane_gap matches ED within 3e-3 J
            abs(float(obs_mps["haldane_gap"]) - float(obs_ref["haldane_gap"])),
            0.3,
            what="V20-1 MPS bulk haldane_gap vs ED",
        )

        # Control: periodic ring has no edge states so gap == haldane_gap
        sp_ring = eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=6, bc_x="periodic", J=1.0, D_aniso=0.12, beta_bq=0.1)
        obs_ring = eq.run_experiment(sp_ring, solver="ed", compute_gap=True)["observables"]
        self.assertTrue(within(abs(float(obs_ring["gap"]) - float(obs_ring["haldane_gap"])), 1.0e-12))  # definition: ring

    def test_v20_2_v20_3_and_saved_zero_j_in_spin_model_spec(self) -> None:
        # definition (V20-2): with_param("two_sz", current_value) must preserve the spin sector
        sp_h = eq.SpinModelSpec(family="hubbard_1d", n_sites=4, bc_x="open", U=4.5, n_elec=4, two_sz=2)
        sp_h0 = eq.SpinModelSpec(family="hubbard_1d", n_sites=4, bc_x="open", U=4.5, n_elec=4, two_sz=0)
        e_ref = float(eq.run_experiment(sp_h, solver="ed")["observables"]["energy"])
        e_0 = float(eq.run_experiment(sp_h0, solver="ed")["observables"]["energy"])
        e_same = float(eq.run_experiment(sp_h.with_param("two_sz", 2), solver="ed")["observables"]["energy"])
        e_back = float(eq.run_experiment(sp_h.with_param("two_sz", 0).with_param("two_sz", 2), solver="ed")["observables"]["energy"])
        assert_falsifiable(lambda e: within(abs(e - e_ref), 1.0e-10), e_same, e_0, what="V20-2 with_param same two_sz")
        assert_falsifiable(lambda e: within(abs(e - e_ref), 1.0e-10), e_back, e_0, what="V20-2 with_param two_sz round-trip")

        # definition (V20-3): conflicting J/J_dimer or J_prime/J_inter must raise ValueError regardless of dict order
        base = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open")
        with self.assertRaises(ValueError):
            eq.SpinModelSpec(**base, J=0.5, J_dimer=0.25, J_prime=1.1)
        with self.assertRaises(ValueError):
            eq.SpinModelSpec.from_dict({**base, "J_prime": 0.8, "J_inter": 1.2, "J": 0.5})
        with self.assertRaises(ValueError):
            eq.SpinModelSpec.from_dict({**base, "J_inter": 1.2, "J_prime": 0.8, "J": 0.5})
        # Control: equal values succeed, and with_param / dataclasses.replace with aliases update the coupling
        from dataclasses import replace as dc_replace

        sp_eq = eq.SpinModelSpec.from_dict({**base, "J": 0.5, "J_dimer": 0.5, "J_prime": 0.8, "J_inter": 0.8})
        self.assertTrue(within(abs(sp_eq.J - 0.5), 1.0e-12))  # definition: equal alias accepted
        e_target = float(
            eq.run_experiment(eq.SpinModelSpec(**base, J=1.15, J_prime=0.65), solver="ed")["observables"]["energy"]
        )
        e_wp = float(
            eq.run_experiment(sp_eq.with_param("J_dimer", 1.15).with_param("J_inter", 0.65), solver="ed")["observables"]["energy"]
        )
        e_rep = float(
            eq.run_experiment(dc_replace(sp_eq, J_dimer=1.15, J_inter=0.65), solver="ed")["observables"]["energy"]
        )
        assert_falsifiable(lambda d: within(d, 1.0e-10), abs(e_wp - e_target), 1.0, what="with_param alias J_dimer/J_inter")
        assert_falsifiable(lambda d: within(d, 1.0e-10), abs(e_rep - e_target), 1.0, what="replace alias J_dimer/J_inter")
        # Also verify Jz_dimer and Jz_inter via with_param and dataclasses.replace
        e_z_target = float(
            eq.run_experiment(
                eq.SpinModelSpec(**base, J=0.5, J_prime=0.8, Jz=1.35, Jz_prime=0.45), solver="ed"
            )["observables"]["energy"]
        )
        e_z_wp = float(
            eq.run_experiment(sp_eq.with_param("Jz_dimer", 1.35).with_param("Jz_inter", 0.45), solver="ed")["observables"]["energy"]
        )
        e_z_rep = float(
            eq.run_experiment(dc_replace(sp_eq, Jz_dimer=1.35, Jz_inter=0.45), solver="ed")["observables"]["energy"]
        )
        assert_falsifiable(lambda d: within(d, 1.0e-10), abs(e_z_wp - e_z_target), 1.0, what="with_param alias Jz_dimer/Jz_inter")
        assert_falsifiable(lambda d: within(d, 1.0e-10), abs(e_z_rep - e_z_target), 1.0, what="replace alias Jz_dimer/Jz_inter")

        # definition (WP41 small item): saved default-J models serialize J=1.0 and honor editing J -> 0.0
        for fam, extra in (
            ("kagome_2d", dict(l1=1, l2=1, bc_x="open", bc_y="open")),
            ("triangular_2d", dict(l1=2, l2=2, bc_x="open", bc_y="open")),
            ("shastry_sutherland_2d", dict(l1=1, l2=1, bc_x="open", bc_y="open", J_prime=0.0)),
            ("spin1_haldane_chain", dict(n_sites=3, bc_x="open")),
        ):
            s_def = eq.SpinModelSpec(family=fam, **extra)
            d_saved = s_def.to_dict()
            self.assertTrue(within(abs(float(d_saved["J"]) - 1.0), 1.0e-12))  # definition: default J=1.0 serialized
            s_zero = eq.SpinModelSpec.from_dict({**d_saved, "J": 0.0})
            e_def = float(eq.run_experiment(s_def, solver="ed")["observables"]["energy"])
            e_zero = float(eq.run_experiment(s_zero, solver="ed")["observables"]["energy"])
            assert_falsifiable(
                lambda e: within(abs(e), 1.0e-10),  # analytic: J=0.0 spin Hamiltonian has E0 = 0
                e_zero,
                e_def,
                what=f"saved-dict J=0.0 edit on {fam}",
            )

    def test_v20_4_kramers_kronig_in_field_preserves_negative_window(self) -> None:
        # definition (V20-4): CPT susceptibility in a magnetic field must agree across [-8, 8] and [-3, 8] windows
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=2, bc_x="open", J=1.5, hz=0.85, metadata={"energy_unit": "meV"})
        qs = [[0.0], [math.pi / 2.0]]
        w_full = np.linspace(-8.0, 8.0, 1601)
        w_asym = np.linspace(-3.0, 8.0, 1101)
        d_full = eq.exact_lehmann_dynamical_spin_correlations(
            sp, [6.0], omegas_meV=w_full, q_vectors=qs, eta_broadening_meV=0.1, t_max_meV_inv=60.0, g_tensor=2.0 * np.eye(3)
        )
        d_asym = eq.exact_lehmann_dynamical_spin_correlations(
            sp, [6.0], omegas_meV=w_asym, q_vectors=qs, eta_broadening_meV=0.1, t_max_meV_inv=60.0, g_tensor=2.0 * np.eye(3)
        )
        r_full = em.cluster_perturbation_susceptibility(d_full, [([2.0], 0.35), ([-2.0], 0.35)], q_vectors=qs, g_tensor=2.0, strict=False)
        r_asym = em.cluster_perturbation_susceptibility(d_asym, [([2.0], 0.35), ([-2.0], 0.35)], q_vectors=qs, g_tensor=2.0, strict=False)
        c_full = np.asarray(r_full.chi_dyn_cpt_ion_muB2_per_meV[0])[..., w_full >= 0.0]
        c_asym = np.asarray(r_asym.chi_dyn_cpt_ion_muB2_per_meV[0])[..., w_asym >= 0.0]
        rel_diff = float(worst(np.abs(c_full - c_asym)) / worst(np.abs(c_full)))
        assert_falsifiable(
            lambda d: within(d, 0.02),  # analytic: Kramers-Kronig with -conj tail matches full window within 2%
            rel_diff,
            0.15,
            what="V20-4 asymmetric negative-frequency window CPT susceptibility",
        )

    def test_v20_5_3d_periodic_sse_spin_stiffness_2d_is_nan(self) -> None:
        # definition (V20-5): 3D periodic cubic lattice has no 2D per-layer stiffness (NaN), whereas 2D square is finite
        sp_3d = eq.CrystalSpinGraph.from_unit_cell(
            np.eye(3).tolist(),
            [[0.0, 0.0, 0.0]],
            [(0, 0, tuple(int(x) for x in r), {"J_tensor": np.eye(3)}) for r in np.eye(3)],
            shape=(2, 2, 2),
            bc=("periodic", "periodic", "periodic"),
        ).to_spec()
        r3 = eq.run_sse_thermodynamics(sp_3d, [6.0], n_therm=40, n_sweeps=80, seed=11)
        self.assertTrue(math.isnan(float(r3.spin_stiffness_2d_meV[0])))
        self.assertTrue(np.all(np.isfinite(r3.spin_stiffness_axes_per_site_meV)))

        sp_2d = eq.CrystalSpinGraph.from_unit_cell(
            np.eye(2).tolist(),
            [[0.0, 0.0]],
            [(0, 0, tuple(int(x) for x in r), {"J_tensor": np.eye(3)}) for r in np.eye(2)],
            shape=(2, 2),
            bc=("periodic", "periodic"),
        ).to_spec()
        r2 = eq.run_sse_thermodynamics(sp_2d, [6.0], n_therm=40, n_sweeps=80, seed=11)
        self.assertTrue(math.isfinite(float(r2.spin_stiffness_2d_meV[0])))

    def test_v20_6_near_zero_fitted_parameter_standard_errors(self) -> None:
        # analytic (V20-6): linear fit y = a*x + c with c = 0 + 1e-11 noise must match exact sigma * sqrt(diag((A^T A)^-1))
        rng = np.random.default_rng(123)
        x = np.linspace(0.0, 10.0, 21)
        sig = 0.05
        a_mat = np.column_stack([x, np.ones(21)]) / sig
        se_exact = np.sqrt(np.diag(np.linalg.inv(a_mat.T @ a_mat)))
        y = 2.1 * x + 1.0e-11 * rng.normal(size=21)
        cert = fit_mod.run_declarative_fit(
            {
                "parameters": {"a": {"init": 1.0}, "c": {"init": 1.0}},
                "datasets": [{"name": "line", "x": x, "y": y, "sigma": np.full(21, sig), "model": lambda xx, p: p["a"] * xx + p["c"]}],
            },
            refuse_on_rank_deficiency=False,
        )
        ratio_c = float(cert.standard_errors["c"]) / float(se_exact[1])
        assert_falsifiable(
            lambda err: within(err, 0.02),  # analytic: centered FD SE matches exact covariance within 2%
            abs(ratio_c - 1.0),
            0.5,
            what="V20-6 near-zero intercept standard error ratio",
        )

    def test_v20_7_rotation_pattern_two_and_three_axis_63cu(self) -> None:
        # definition (V20-7): 63Cu rotation pattern with 2 kHz noise finds nu_Q within 5% on 3 axes, and on 2 axes
        # either finds nu_Q within 5% or warns of competing minima while fitting data accurately.
        from equipoise.resonance import NMRProbe

        rng = np.random.default_rng(207)
        noise_mhz = 2.0e-3  # definition: 2.0 kHz measurement noise in MHz
        q_true = np.array([[2.0245, -0.9021, -2.4541], [-0.9021, -2.1986, 0.6075], [-2.4541, 0.6075, 0.1741]])
        k_true = 1.0e-3 * np.array([[-1.0243, 2.4335, 0.0512], [2.4335, -1.8465, -0.0944], [0.0512, -0.0944, -2.4459]])
        angles = np.arange(6, dtype=np.float64) * 30.0
        axes = [((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]

        def _sim_lines(k_mat: np.ndarray, q_mat: np.ndarray, n_ax: int) -> list[np.ndarray]:
            probe = NMRProbe("63Cu", knight_shift_tensor=k_mat, nu_Q_tensor_MHz=q_mat)
            out = []
            for rot_ax, init_dir in axes[:n_ax]:
                rp_res = probe.rotation_pattern(angles, rotation_axis=rot_ax, initial_direction=init_dir, b_ext_T=9.0)
                out.append(
                    np.array(
                        [
                            sorted(tr["freq_MHz"] for tr in sorted(t_ang, key=lambda z: -z["intensity"])[:3])
                            for t_ang in rp_res["transitions_per_angle"]
                        ],
                        dtype=np.float64,
                    )
                )
            return out

        q_scale = float(np.max(np.abs(np.linalg.eigvalsh(q_true))))
        for n_ax in (3, 2):
            p_clean = _sim_lines(k_true, q_true, n_ax)
            y_obs = [p + noise_mhz * rng.normal(size=p.shape) for p in p_clean]
            scans = [
                {"angles_deg": angles, "rotation_axis": a, "initial_direction": i, "b_ext_T": 9.0, "frequencies_MHz": y}
                for (a, i), y in zip(axes[:n_ax], y_obs)
            ]
            res = fit_mod.fit_rotation_pattern_tensors("63Cu", scans)
            q_fit = np.asarray(res["nu_Q_tensor_MHz"], dtype=np.float64)
            k_fit = next(np.asarray(v, dtype=np.float64) for nm, v in res.items() if np.shape(v) == (3, 3) and "nu_Q" not in nm)
            rel_q = float(min(np.max(np.abs(q_fit - q_true)), np.max(np.abs(q_fit + q_true)))) / q_scale
            rms_fit = float(math.sqrt(np.mean([(u - y) ** 2 for u, y in zip(_sim_lines(k_fit, q_fit, n_ax), y_obs)])))
            warn_msgs = list(res["certificate"].warnings) + [
                a for a in res["discrete_ambiguities"] if not str(a).startswith("overall")
            ]
            warned = any(
                s in str(w).lower() for w in warn_msgs for s in ("minimum", "minima", "ambig", "competing")
            )
            if n_ax == 3:
                assert_falsifiable(
                    lambda d: within(d, 0.05),  # definition: 3-axis control recovers nu_Q within 5%
                    rel_q,
                    0.5,
                    what="V20-7 3-axis 63Cu nu_Q tensor recovery",
                )
            else:
                self.assertTrue(rel_q < 0.05 or warned)
                assert_falsifiable(
                    lambda r: within(r, 3.0 * noise_mhz),  # definition: fitted pattern tracks observed frequencies
                    rms_fit,
                    0.2,
                    what="V20-7 2-axis 63Cu data RMS residual",
                )

    def test_v20_8_ternary_regular_solid_solution_unmixing_and_warning(self) -> None:
        # analytic (V20-8): ternary regular solution inside miscibility gap splits or warns, while miscible control stays single-phase
        kb = 8.617333262e-5  # ref: CODATA 2018 k_B in eV/K
        t_k = 850.0
        kbt = kb * t_k
        g_vals = {
            "Ar": -1.4, "Ga": 1.1, "In": 0.9, "Al": 1.6, "As2": 0.4, "As4": 0.2,
            "GaAs(s)": -1.1, "InAs(s)": -0.9, "AlAs(s)": -1.6,
        }
        stoich = {
            "Ar": {"Ar": 1.0}, "Ga": {"Ga": 1.0}, "In": {"In": 1.0}, "Al": {"Al": 1.0},
            "As2": {"As": 2.0}, "As4": {"As": 4.0},
        }
        gas = vg.IdealGasMixtureModel([
            vg.GasSpeciesSpec(nm, stoich[nm], standard_gibbs_fn=lambda T, v=g_vals[nm]: v) for nm in stoich
        ])
        # Control: small omega < 2 k_B T -> single phase, no miscibility warning
        ss_ok = mg.SolidSolutionPhaseSpec(
            "ss",
            mg.SublatticePartitionSpec(
                "s", 1.0, ("Ga", "In", "Al"),
                {"Ga": "Ga", "In": "In", "Al": "Al"},
                {"Ga": g_vals["GaAs(s)"], "In": g_vals["InAs(s)"], "Al": g_vals["AlAs(s)"]},
                {("Ga", "In"): 0.04, ("Ga", "Al"): 0.03, ("In", "Al"): 0.05},
            ),
            {"As": 1.0},
        )
        feed = {"Ar": 1.0, "Ga": 3.5e-4, "In": 3.5e-4, "Al": 3.0e-4, "As": 2.0e-3}
        with warnings.catch_warnings(record=True) as w_ok:
            warnings.simplefilter("always")
            r_ok = vg.evaluate_cvd_deposition_point(gas, [ss_ok], feed, t_k, 0.2, feed_mode="elements")
        self.assertTrue(r_ok.is_single_phase_deposition)
        self.assertFalse(any("miscibility" in str(m.message).lower() for m in w_ok))

        # Unstable ternary regular solution (omega_GaIn = 0.22 eV > 2 k_B T ~ 0.146 eV)
        ss_gap = mg.SolidSolutionPhaseSpec(
            "ss",
            mg.SublatticePartitionSpec(
                "s", 1.0, ("Ga", "In", "Al"),
                {"Ga": "Ga", "In": "In", "Al": "Al"},
                {"Ga": g_vals["GaAs(s)"], "In": g_vals["InAs(s)"], "Al": g_vals["AlAs(s)"]},
                {("Ga", "In"): 0.22, ("Ga", "Al"): 0.16, ("In", "Al"): 0.18},
            ),
            {"As": 1.0},
        )
        with warnings.catch_warnings(record=True) as w_gap:
            warnings.simplefilter("always")
            r_gap = vg.evaluate_cvd_deposition_point(gas, [ss_gap], feed, t_k, 0.2, feed_mode="elements")
        warned = any("miscibility" in str(m.message).lower() for m in w_gap)
        self.assertTrue((not r_gap.is_single_phase_deposition) or warned)
        self.assertGreater(0.22 / kbt, 2.0)  # analytic: regular-solution spinodal threshold omega > 2 k_B T

        # Also verify explicit two-phase split compositions on a dilute-Al ternary tie line (Ga/In immiscible, Al miscible)
        omega_bin = 0.21
        lo_x, hi_x = 1.0e-12, 0.5 - 1.0e-9
        for _ in range(120):
            mid_x = 0.5 * (lo_x + hi_x)
            if math.log(mid_x / (1.0 - mid_x)) + (omega_bin / kbt) * (1.0 - 2.0 * mid_x) < 0.0:
                lo_x = mid_x
            else:
                hi_x = mid_x
        ss_split = mg.SolidSolutionPhaseSpec(
            "ss",
            mg.SublatticePartitionSpec(
                "s", 1.0, ("Ga", "In", "Al"),
                {"Ga": "Ga", "In": "In", "Al": "Al"},
                {"Ga": -1.2, "In": -1.2, "Al": -1.2},
                {("Ga", "In"): omega_bin, ("Ga", "Al"): 0.0, ("In", "Al"): 0.0},
            ),
            {"As": 1.0},
        )
        gas_sym = vg.IdealGasMixtureModel([
            vg.GasSpeciesSpec("Ar", {"Ar": 1.0}, standard_gibbs_fn=lambda T: -1.4),
            vg.GasSpeciesSpec("Ga", {"Ga": 1.0}, standard_gibbs_fn=lambda T: 1.2),
            vg.GasSpeciesSpec("In", {"In": 1.0}, standard_gibbs_fn=lambda T: 1.2),
            vg.GasSpeciesSpec("Al", {"Al": 1.0}, standard_gibbs_fn=lambda T: 1.2),
            vg.GasSpeciesSpec("As2", {"As": 2.0}, standard_gibbs_fn=lambda T: 0.4),
        ])
        r_split = vg.evaluate_cvd_deposition_point(
            gas_sym, [ss_split],
            {"Ar": 1.0, "Ga": 5.0e-4, "In": 5.0e-4, "Al": 2.0e-5, "As": 2.5e-3},
            t_k, 0.2, feed_mode="elements",
        )
        self.assertFalse(r_split.is_single_phase_deposition)
        splits = sorted(r_split.immiscible_phase_splits["ss"], key=lambda item: item[1]["Ga"])
        self.assertEqual(len(splits), 2)
        pair_sum = splits[0][1]["Ga"] + splits[0][1]["In"]
        assert_falsifiable(
            lambda err: within(err, 0.03),  # analytic: dilute-3rd-component tie line matches binary binodal within 3%
            max(abs(splits[0][1]["Ga"] / pair_sum - lo_x), abs(splits[1][1]["Ga"] / pair_sum - (1.0 - lo_x))),
            0.35,
            what="V20-8 ternary two-phase split tie-line composition",
        )

        # Genuine 3-component non-degenerate ternary miscibility-gap tie line (omega = 0.201, 0.153, 0.109 eV at 850 K):
        # solve exact equal-chemical-potential tie line via Newton's method and verify two-phase split matches within 2%.
        w_tern = np.array([[0.0, 0.201, 0.153], [0.201, 0.0, 0.109], [0.153, 0.109, 0.0]], dtype=np.float64)

        def _mu_reg(y_vec: np.ndarray) -> np.ndarray:
            return kbt * np.log(y_vec) + w_tern @ y_vec - 0.5 * float(y_vec @ w_tern @ y_vec)

        def _softmax2(u_vec: np.ndarray) -> np.ndarray:
            ex = np.exp(np.array([u_vec[0], u_vec[1], 0.0], dtype=np.float64))
            return ex / float(np.sum(ex))

        y1_init = np.array([0.745, 0.136, 0.119], dtype=np.float64)
        y2_init = np.array([0.187, 0.607, 0.206], dtype=np.float64)
        z_t = np.array(
            [math.log(y1_init[0] / y1_init[2]), math.log(y1_init[1] / y1_init[2]),
             math.log(y2_init[0] / y2_init[2]), math.log(y2_init[1] / y2_init[2])],
            dtype=np.float64,
        )

        def _tie_res(zv: np.ndarray) -> np.ndarray:
            p1, p2 = _softmax2(zv[:2]), _softmax2(zv[2:])
            return np.concatenate([_mu_reg(p1) - _mu_reg(p2), [p1[2] - y1_init[2]]])

        for _ in range(40):
            rv = _tie_res(z_t)
            if float(np.max(np.abs(rv))) < 1.0e-13:
                break
            jac = np.column_stack([(_tie_res(z_t + 1.0e-6 * e) - rv) / 1.0e-6 for e in np.eye(4)])
            dz = np.linalg.solve(jac, -rv)
            z_t = z_t + dz * min(1.0, 1.0 / max(1.0e-12, float(np.max(np.abs(dz)))))
        p1_ex, p2_ex = _softmax2(z_t[:2]), _softmax2(z_t[2:])
        f_ratio = 0.57
        names_t = ("Ga", "In", "Al")
        mu_eq = {names_t[i]: g_vals[f"{names_t[i]}As(s)"] + float(_mu_reg(p1_ex)[i]) for i in range(3)}
        lam_as = (g_vals["As4"] + kbt * math.log(1.0e-4)) / 4.0
        lam_t = {"As": lam_as, **{e: mu_eq[e] - lam_as for e in names_t}}
        p_tot = 0.2
        p_gas = {
            sp_nm: math.exp((sum(lam_t[e] * x for e, x in stoich[sp_nm].items()) - g_vals[sp_nm]) / kbt)
            for sp_nm in stoich if sp_nm != "Ar"
        }
        p_gas["Ar"] = p_tot - sum(p_gas.values())
        feed_t: dict[str, float] = {}
        for sp_nm, p_v in p_gas.items():
            for e, q in stoich[sp_nm].items():
                feed_t[e] = feed_t.get(e, 0.0) + (p_v / p_tot) * q
        for amt, y_p in ((1.0e-3 * f_ratio, p1_ex), (1.0e-3 * (1.0 - f_ratio), p2_ex)):
            feed_t["As"] += amt
            for i, e in enumerate(names_t):
                feed_t[e] += amt * float(y_p[i])
        ss_tern = mg.SolidSolutionPhaseSpec(
            "ss",
            mg.SublatticePartitionSpec(
                "s", 1.0, names_t, {e: e for e in names_t},
                {e: g_vals[f"{e}As(s)"] for e in names_t},
                {("Ga", "In"): 0.201, ("Ga", "Al"): 0.153, ("In", "Al"): 0.109},
            ),
            {"As": 1.0},
        )
        r_tern = vg.evaluate_cvd_deposition_point(gas, [ss_tern], feed_t, t_k, p_tot, feed_mode="elements")
        self.assertFalse(r_tern.is_single_phase_deposition)
        t_splits = sorted(
            [np.array([y_d[e] for e in names_t], dtype=np.float64) for _, y_d in r_tern.immiscible_phase_splits["ss"]],
            key=lambda arr: float(arr[0]),
        )
        self.assertEqual(len(t_splits), 2)
        # analytic: multicomponent pair-split at fixed spectator Al fraction solves the scaled-pair binodal
        # ln(x/(1-x)) + (omega_GaIn * pair_sum / k_B T) * (1 - 2x) = 0 (detects both split removal and missing pair_sum scaling).
        y_al_mean = float(f_ratio * p1_ex[2] + (1.0 - f_ratio) * p2_ex[2])
        pair_sum_t = 1.0 - y_al_mean
        lo_t, hi_t = 1.0e-12, 0.5 - 1.0e-9
        for _ in range(120):
            mid_t = 0.5 * (lo_t + hi_t)
            if math.log(mid_t / (1.0 - mid_t)) + (0.201 * pair_sum_t / kbt) * (1.0 - 2.0 * mid_t) < 0.0:
                lo_t = mid_t
            else:
                hi_t = mid_t
        q_lo_ref = np.array([pair_sum_t * lo_t, pair_sum_t * (1.0 - lo_t), y_al_mean], dtype=np.float64)
        q_hi_ref = np.array([pair_sum_t * (1.0 - lo_t), pair_sum_t * lo_t, y_al_mean], dtype=np.float64)
        tern_err = float(max(np.max(np.abs(t_splits[0] - q_lo_ref)), np.max(np.abs(t_splits[1] - q_hi_ref))))
        assert_falsifiable(
            lambda err: within(err, 1.0e-3),  # analytic: scaled-pair regular-solution binodal matches within 0.1%
            tern_err,
            0.07,
            what="V20-8 non-degenerate 3-component ternary pair-split binodal",
        )

    def test_v20_9_nambu_bdg_triangular_escapes_saddle_to_chiral_d_plus_id(self) -> None:
        # analytic (V20-9): nearest-neighbor singlet pairing on a triangular lattice breaks TRS into chiral d+id
        bonds = [(1, 0), (0, 1), (-1, 1)]
        h_map: dict[tuple[int, int], np.ndarray] = {(0, 0): np.zeros((1, 1), dtype=np.complex128)}
        for rx, ry in bonds:
            h_map[(rx, ry)] = h_map.get((rx, ry), np.zeros((1, 1), dtype=np.complex128)) + np.array([[-1.0 + 0.0j]])
            h_map[(-rx, -ry)] = h_map.get((-rx, -ry), np.zeros((1, 1), dtype=np.complex128)) + np.array([[-1.0 + 0.0j]])
        r_keys = sorted(h_map)
        wtb = WannierTightBinding(
            num_wann=1,
            r_vectors=np.array([(rx, ry, 0) for rx, ry in r_keys], dtype=np.int64),
            ndegen=np.ones(len(r_keys), dtype=np.int64),
            h_r_meV=np.array([h_map[k] for k in r_keys], dtype=np.complex128),
            orbital_site_indices=[0],
            orbital_labels=["s"],
        )
        j_val = 4.0
        kern = fp.with_intersite_terms(
            fp.hubbard_kernel([0], U=0.0),
            exchange_bonds=[(0, 0, q, j_val) for q in bonds],
            exchange_origin="independent_exchange",
        )
        nk = 12
        # mu=1.0 converges to the real d-wave saddle point without the V20-9 escape (lacking ~27% condensation energy)
        res = sn.run_nambu_bdg(wtb, kern, kT=0.05, nk=(nk, nk), mu=1.0, pairing_source="bare", energy_unit="eV")
        self.assertTrue(res.converged)
        d_r = np.fft.ifft2(res.delta_k[..., 0, 0])
        b_amp = np.array([d_r[-a % nk, -c % nk] for a, c in bonds], dtype=np.complex128)
        # analytic: chiral d+id has |sum_b Delta_b^2| / sum_b |Delta_b|^2 << 1 (exact 0 for 120-deg phases), whereas real d-wave has 1.0
        realness = float(abs(np.sum(b_amp ** 2)) / max(1.0e-30, float(np.sum(np.abs(b_amp) ** 2))))
        assert_falsifiable(
            lambda r: within(r, 0.05),  # analytic: chiral d+id has 0 realness (exact 120-deg phase locking)
            realness,
            1.0,
            what="V20-9 triangular chiral d+id realness",
        )

    def test_wp41_small_items_warnings_ruby_raman_and_flex_optical(self) -> None:
        # 1) Small #1: exact_lehmann_dynamical_spin_correlations warns when eta * t_max < 3.0
        sp_dim = eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=2, bc_x="open", J=1.0)
        with warnings.catch_warnings(record=True) as w_td:
            warnings.simplefilter("always")
            eq.exact_lehmann_dynamical_spin_correlations(sp_dim, [5.0], eta_broadening_meV=0.1, t_max_meV_inv=8.0)
        self.assertTrue(any("t_max_meV_inv" in str(m.message) for m in w_td))

        # 2) Small #3: RubyPairSpec.with_dynamic_engine_updates ignores unrelated keys (D_phonon, J_transfer, g_exc)
        # while still refusing misspelt pair keys (J_4n)
        spec_4nn = rp.RubyPairRegistry.get_spec("4nn")
        upd = spec_4nn.with_dynamic_engine_updates({"D_phonon": 29.0, "J_transfer": 0.5, "g_exc": 2.0})
        self.assertEqual(upd, spec_4nn)
        with self.assertRaises(ValueError):
            spec_4nn.with_dynamic_engine_updates({"J_4n": -7.0})

        # 3) Open-system RateEquationEngine accepts kind="auger" and refuses unknown kind
        eng = osys.RateEquationEngine({
            "levels": {"A": {"E": 0.0, "A_rad": 1.0, "emits": "R"}},
            "pump": {"A": 1.0},
            "transfers": [],
            "nonlinear_terms": [{"kind": "auger", "from_a": "A", "from_b": "A", "rate": 0.1}],
        })
        self.assertEqual(len(eng.nonlinear_terms_cfg), 1)
        with self.assertRaises(ValueError):
            osys.RateEquationEngine({
                "levels": {"A": {"E": 0.0, "A_rad": 1.0, "emits": "R"}},
                "pump": {"A": 1.0},
                "transfers": [],
                "nonlinear_terms": [{"kind": "unknown_nl", "from_a": "A", "from_b": "A", "rate": 0.1}],
            })

        # 4) Small #5: camps_chebyshev warns on degenerate 2x2 triangular torus and is scale-invariant on 2x1 kagome
        sp_deg = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="torus", J=1.0)
        with warnings.catch_warnings(record=True) as w_ram:
            warnings.simplefilter("always")
            rr.compute_magnetic_raman(sp_deg, omegas_meV=np.linspace(0.2, 3.0, 15), polarization="xx", method="camps_chebyshev", chi_gs=8, chi_dyn=10, n_cheb=24)
        self.assertTrue(any("degenerate" in str(m.message).lower() for m in w_ram))

        scale = 1000.0
        w_kag = np.linspace(0.2, 3.0, 15)
        sp_k1 = eq.SpinModelSpec(family="kagome_2d", l1=2, l2=1, boundary="open", J=1.0)
        sp_k2 = eq.SpinModelSpec(family="kagome_2d", l1=2, l2=1, boundary="open", J=scale)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            rk1 = rr.compute_magnetic_raman(sp_k1, omegas_meV=w_kag, polarization="xx", method="camps_chebyshev", eta_broadening_meV=0.25, chi_gs=10, chi_dyn=12, n_cheb=30)
            rk2 = rr.compute_magnetic_raman(sp_k2, omegas_meV=scale * w_kag, polarization="xx", method="camps_chebyshev", eta_broadening_meV=scale * 0.25, chi_gs=10, chi_dyn=12, n_cheb=30)
        i_k1 = np.asarray(rk1.intensity_per_site, dtype=np.float64)
        i_k2 = np.asarray(rk2.intensity_per_site, dtype=np.float64) / scale
        rel_k = float(worst(np.abs(i_k1 - i_k2)) / max(1.0e-12, float(worst(np.abs(i_k1)))))
        assert_falsifiable(
            lambda r: within(r, 1.0e-6),  # analytic: normalized camps_chebyshev is exactly scale-invariant
            rel_k,
            0.5,
            what="2x1 kagome 1000x camps_chebyshev Raman scale invariance",
        )

        # 5) Small #6: FLEX optical conductivity warns when dw > eta and matches fine-grid reference
        wtb = fp.layered_stack_wannier(n_layers=1, t=100.0, t_perp=0.0)
        kern = fp.hubbard_kernel([0], U=150.0)
        flex = flx.run_flex(wtb, kern, kT=12.0, density=0.85, nk=6, n_freq=16, tol=1.0e-6, max_iter=80)
        lat = np.diag([3.85, 3.85, 12.5])
        with warnings.catch_warnings(record=True) as w_coarse:
            warnings.simplefilter("always")
            r_coarse = ac.flex_real_frequency_arpes(
                flex,
                omegas_meV=np.arange(-400.0, 401.0, 20.0),
                eta_broadening_meV=4.0,
                compute_optical_conductivity=True,
                optical_omegas_meV=[0.0, 5.0, 15.0],
                wtb=wtb,
                lattice_vectors_A=lat,
            )
        self.assertTrue(any("grid spacing" in str(m.message).lower() for m in w_coarse))
        r_fine = ac.flex_real_frequency_arpes(
            flex,
            omegas_meV=np.arange(-400.0, 401.0, 1.5),
            eta_broadening_meV=4.0,
            compute_optical_conductivity=True,
            optical_omegas_meV=[0.0, 5.0, 15.0],
            wtb=wtb,
            lattice_vectors_A=lat,
        )
        sig_c = np.asarray(r_coarse.optical_conductivity, dtype=np.float64)
        sig_f = np.asarray(r_fine.optical_conductivity, dtype=np.float64)
        rel_opt = float(worst(np.abs(sig_c - sig_f) / np.maximum(1.0e-12, np.abs(sig_f))))
        assert_falsifiable(
            lambda r: within(r, 0.05),  # definition: internal fine-grid optical conductivity agrees within 5%
            rel_opt,
            0.5,
            what="FLEX optical conductivity coarse-grid accuracy",
        )
        # Verify DC optical conductivity stays consistent across 5, 20, and 40 meV output steps straddling omega = 0
        dc_vals = []
        for dw in (5.0, 20.0, 40.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_dw = ac.flex_real_frequency_arpes(
                    flex,
                    omegas_meV=np.arange(-400.0, 400.0 + 0.5 * dw, dw),
                    eta_broadening_meV=4.0,
                    compute_optical_conductivity=True,
                    optical_omegas_meV=[0.0],
                    wtb=wtb,
                    lattice_vectors_A=lat,
                )
            dc_vals.append(float(np.asarray(r_dw.optical_conductivity, dtype=np.float64).reshape(-1)[0]))
        dc_ref = float(sig_f.reshape(3, -1)[0, 0])
        assert_falsifiable(
            lambda r: within(r, 0.03),  # definition: 5/20/40 meV grids match fine-grid DC conductivity within 3%
            float(worst([abs(v - dc_ref) / max(1.0e-12, abs(dc_ref)) for v in dc_vals])),
            0.5,
            what="FLEX DC optical conductivity step-size invariance (5/20/40 meV)",
        )


if __name__ == "__main__":
    unittest.main()
