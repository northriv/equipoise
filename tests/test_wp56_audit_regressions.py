# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP56 (V34-1 to V34-6) and the 5 previously unguarded WP54 module repairs."""

from __future__ import annotations

import dataclasses
import io
import json
import math
import pathlib
import tempfile
import unittest
import warnings

import numpy as np

from equipoise import SpinModelSpec, run_experiment
from equipoise.bec_qcp import KB_MEV_PER_K, Quasi2DMagnonBECModel
from equipoise.dfpt import BOHR_A, E_CHARGE_C, QEGammaDynamicalMatrix, RY_J, field_induced_displacements
from equipoise.disorder import run_disordered_spin_ensemble
from equipoise.downfolding import run_downfolding_pipeline
from equipoise.ftlm import run_ftlm_thermodynamics
from equipoise.mcp_server import serve_stdio
from equipoise.metts import run_metts_thermodynamics
from equipoise.odmr_uncertainty import evaluate_odmr_parameter_uncertainty
from equipoise.open_system import ElectronicManifold, OpticalCycleModel
from equipoise.p1_bath import simulate_nv_p1_static_spectrum
from equipoise.resonance import ODMRProbe
from equipoise.statevector import adjacent_gap_ratio
from equipoise.stm import Root, Snapshot


class TestWP56AuditRegressions(unittest.TestCase):
    def test_v34_1_and_v34_3_susceptibility_and_entropy_nonnegative_and_published_json(self) -> None:
        for kw in ({}, {"J_perp_meV": 0.0}, {"J_xy_meV": 0.35, "J_z_meV": 0.5}, {"J_xy_meV": 0.5, "J_z_meV": 0.3}):
            q = Quasi2DMagnonBECModel(**kw)
            for t in (0.15, 0.3, 0.6, 1.0, 1.4, 1.8, 2.2, 3.0):
                for h in q.saturation_field_T * np.linspace(0.66, 1.05, 14):
                    p, m = (q.point_state(t + d, float(h)).grand_potential_meV for d in (1.0e-3, -1.0e-3))
                    # ref: dM/dH = beta Var(M) >= 0 and S = -dOmega/dT >= 0 hold for every T > 0 (statistical mechanics)
                    self.assertGreater(q.point_state(t, float(h)).dM_dH_muB_per_T, -1.0e-6, (kw, t, h))
                    self.assertGreater((m - p) / (2.0e-3 * KB_MEV_PER_K), -1.0e-5, (kw, t, h))

        root = pathlib.Path(__file__).resolve().parents[1]
        bec_pub = json.loads((root / "docs" / "ybcl3_saturation_qcp_results.json").read_text(encoding="utf-8"))["bec"]
        for key in ("dMdH", "q2d_cmp_dMdH", "q2d_full_dMdH"):
            # ref: published thermodynamic dM/dH = beta Var(M) >= 0 everywhere
            self.assertGreater(float(np.nanmin(np.asarray(bec_pub[key], dtype=np.float64))), -1.0e-6, key)

    def test_v34_4_uncoupled_impurity_separates_from_the_bath(self) -> None:
        cases = (
            (6, 5, 0.0, -2.3, 1),
            (6, 5, 0.0, -2.3, 2),
            (6, 6, 3.0, -1.2, 3),
            (6, 3, 4.7, -1.6, 1),
            (6, 2, 0.0, 0.3, 2),
            (6, 2, 0.0, -1.0, 42),
        )
        for use_cpp in (True, False):
            for n_sites, n_elec, u, eps, seed in cases:
                lev = np.sort(-2.0 * np.cos(math.pi * np.arange(1, n_sites) / n_sites))
                up, dn = (n_elec + 1) // 2, n_elec // 2
                # analytic: V_hyb = 0 decouples impurity and open free-electron bath
                exact = min(
                    eps * (a + b) + u * a * b + float(lev[: up - a].sum()) + float(lev[: dn - b].sum())
                    for a in (0, 1)
                    for b in (0, 1)
                    if 0 <= up - a < n_sites and 0 <= dn - b < n_sites
                )
                spec = SpinModelSpec(
                    family="anderson_impurity_1d",
                    n_sites=n_sites,
                    boundary="open",
                    t=1.0,
                    U=u,
                    eps_f=eps,
                    V_hyb=0.0,
                    n_elec=n_elec,
                )
                e = float(
                    run_experiment(spec, solver="mps", chi_max=32, n_sweeps=10, seed=seed, use_cpp=use_cpp)["observables"]["energy"]
                )
                self.assertAlmostEqual(e, exact, delta=1.0e-4, msg=str((use_cpp, n_sites, n_elec, u, eps)))

    def test_v34_5_replace_b_cubic_and_from_dict_consistency(self) -> None:
        kw = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.0)
        base = SpinModelSpec(**kw, hz=0.5)
        for h in (0.0, 1.0, 2.0):
            swept = dataclasses.replace(base, B_cubic=(0.0, 0.0, h))
            e, r = (
                run_experiment(s, solver="ed")["observables"]["energy"]
                for s in (swept, SpinModelSpec(**kw, B_cubic=(0.0, 0.0, h)))
            )
            self.assertAlmostEqual(e, r, places=10)
        self.assertEqual(dataclasses.replace(base, hz=2.0).B_cubic, (0.0, 0.0, 2.0))
        # Both constructor and from_dict reject conflicting hz and B_cubic[2]
        with self.assertRaises(ValueError):
            SpinModelSpec.from_dict({"family": "heisenberg_xyz_chain", "n_sites": 4, "hz": 0.0, "B_cubic": [0.0, 0.0, 1.0]})

    def test_v34_6_json_that_is_no_object_does_not_end_the_server(self) -> None:
        good = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}).encode() + b"\n"
        for line in (b"5\n", b"[1, 2]\n", b'"text"\n'):
            with tempfile.TemporaryDirectory() as d:
                out = io.BytesIO()
                serve_stdio(stdin=io.BytesIO(line + good), stdout=out, workspace_dir=pathlib.Path(d))
            replies = [json.loads(x) for x in out.getvalue().splitlines()]
            self.assertEqual([r.get("id") for r in replies], [None, 7])
            # definition: JSON-RPC 2.0 Invalid Request error code is -32600
            self.assertEqual(replies[0]["error"]["code"], -32600)

    def test_wp54_unguarded_disorder_stm_odmr_p1bath_and_statevector(self) -> None:
        # 1. disorder.py (V32-15): odd-spin excitation gap skips Kramers partner (3-site open AFM chain: E(1/2)=-J, E(3/2)=+J/2 => gap=1.5)
        ens_odd = run_disordered_spin_ensemble("1d_chain", n_sites=3, boundary="open", disorder_delta=0.0, n_samples=1, temperatures_K=(2.0,))
        # analytic: 3-spin open S=1/2 Heisenberg chain has E_0(S=1/2) = -1.0 J and E_0(S=3/2) = +0.5 J => magnetic gap = 1.5 J
        self.assertAlmostEqual(float(ens_odd.singlet_triplet_gap_mean_meV), 1.5, places=10)
        with self.assertRaises(ValueError):
            run_disordered_spin_ensemble("triangular_2d", l1=2, l2=2, n_sites=6, n_samples=1, temperatures_K=(2.0,))

        # 2. stm.py (V32-16): RunSnapshot preserves final physical energy_per_spin and finite C++ METTS entropy
        sp_imp = SpinModelSpec(family="anderson_impurity_1d", n_sites=4, t=1.0, V_hyb=0.6, U=2.0, n_up=2, n_down=2)
        r_imp = run_experiment(sp_imp, solver="camps", chi_max=16, n_sweeps=6, n_trials=2, seed=7)
        snap_imp = Snapshot(Root()["active"])
        self.assertAlmostEqual(float(snap_imp.best_energy_per_spin), float(r_imp["observables"]["energy_per_spin"]), places=10)

        sp_ch = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="open", J=1.0)
        ex_ch = run_ftlm_thermodynamics(sp_ch, [10.0, 40.0], method="exact_full")
        mt_ch = run_metts_thermodynamics(sp_ch, [10.0, 40.0], chi_max=8, n_samples=16, n_warmup=4, seed=11)
        snap_mt = Snapshot(Root()["active"])
        self.assertTrue(np.all(np.isfinite(snap_mt.entropy_J_per_mol_K)))
        self.assertLessEqual(
            abs(float(snap_mt.entropy_J_per_mol_K[0]) - float(ex_ch.entropy_J_per_mol_K[0])),
            4.5 * float(mt_ch.entropy_err_J_per_mol_K[0]) + 0.5,
        )

        # 3. odmr_uncertainty.py (V32-18, V32-19): custom cycle asymmetric rates preserved & high-field Zeeman window tracks lines
        custom_cyc = OpticalCycleModel(
            manifolds=[
                ElectronicManifold("ground", spin=1.0, zfs_D_GHz=2.870, zfs_E_GHz=0.0, g_tensor=2.0028, role="ground", mw_drive=True),
                ElectronicManifold("excited", spin=1.0, zfs_D_GHz=1.420, zfs_E_GHz=0.0, g_tensor=2.0028, energy_offset_K=20000.0, role="excited"),
                ElectronicManifold("shelving", spin=0.0, energy_offset_K=8000.0, role="metastable"),
            ],
            transitions=[
                {"from": "ground", "to": "excited", "kind": "optical_pump", "spin_conserving": True},
                {"from": "excited", "to": "ground", "kind": "radiative", "rate_per_us": 65.0, "spin_conserving": True, "emits": "PL"},
                {"from": "excited", "to": "shelving", "kind": "isc", "rates_by_ms": {0.0: 6.0, 1.0: 85.0, -1.0: 35.0}},
                {"from": "shelving", "to": "ground", "kind": "isc", "rates_by_ms": {0.0: 4.5, 1.0: 1.0, -1.0: 1.0}},
            ],
            relaxation={"t1_rate_per_us": 1.0e-3, "dephasing_rate_per_us": 2.0},
        )
        unc_hi = evaluate_odmr_parameter_uncertainty(
            custom_cyc,
            {"mw_rabi_MHz": {"kind": "uniform", "min": 1.9, "max": 2.1}},
            b_ext_T=(0.0, 0.0, 0.018),
            mw_rabi_MHz=2.0,
        )
        # analytic: at B_z = 0.018 T (~505 MHz Zeeman shift), m_s=+1 line moves to ~3375 MHz (> 3350 MHz >> 2935 MHz old window)
        self.assertGreater(float(np.max(unc_hi["freqs_MHz"])), 3350.0)
        self.assertGreater(float(unc_hi["nominal_evaluation"]["peak_contrast"]), 0.01)
        direct_cw = ODMRProbe.from_optical_cycle(custom_cyc).cw_spectrum(
            unc_hi["freqs_MHz"], b_ext_T=(0.0, 0.0, 0.018), laser_rate_per_us=1.5, mw_rabi_MHz=2.0
        )
        np.testing.assert_allclose(unc_hi["nominal_evaluation"]["contrast_spectrum"], direct_cw["contrast"], atol=1.0e-12)

        # 4. p1_bath.py (V32-21): narrow intrinsic_fwhm_MHz default grid resolves sharp peaks without losing spectral weight
        p1_sharp = simulate_nv_p1_static_spectrum(0.05, (0.0, 0.0, 0.03), intrinsic_fwhm_MHz=0.005, exact_pair_radius_nm=0.0)
        area = float(np.trapezoid(p1_sharp["line_strength"], p1_sharp["freqs_MHz"]))
        w_tot = float(np.sum(p1_sharp["bare_transitions"]["weight"]))
        self.assertAlmostEqual(area / w_tot, 1.0, delta=0.03)

        # 5. statevector.py: adjacent_gap_ratio distinguishes wide real energy spectra (> 2*pi) from circle phases
        # analytic: equally spaced real energy levels E_n = n have adjacent spacing ratio r_n = 1/1 = 1.0
        self.assertAlmostEqual(adjacent_gap_ratio(np.arange(40, dtype=np.float64)), 1.0, places=12)

        # 6. dfpt.py: negative-curvature optical mode emits RuntimeWarning and matches u = Phi^+ Z*^T e E
        k_neg = -0.05  # Ry / bohr^2 (optical eigenvalue = 2 * k_neg = -0.10 Ry / bohr^2 < 0)
        fc = np.block([[k_neg * np.eye(3), -k_neg * np.eye(3)], [-k_neg * np.eye(3), k_neg * np.eye(3)]])
        zst = np.stack([2.0 * np.eye(3), -2.0 * np.eye(3)], axis=0)
        dyn_neg = QEGammaDynamicalMatrix(
            alat_bohr=8.0,
            lattice_alat=np.eye(3),
            species=["A", "B"],
            species_masses_ry=np.array([20000.0, 20000.0]),
            type_index=np.array([0, 1]),
            positions_alat=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            force_constants=fc,
            force_constants_max_imag=0.0,
            q_2pi_over_alat=np.zeros(3),
            eps_inf=2.0 * np.eye(3),
            zstar=zst,
        )
        with warnings.catch_warnings(record=True) as caught_dfpt:
            warnings.simplefilter("always", RuntimeWarning)
            u_disp = field_induced_displacements(dyn_neg)
        self.assertTrue(any("unstable" in str(w.message) for w in caught_dfpt))
        # analytic: optical eigenvector (I, -I)/sqrt(2) has eigenvalue 2*k_neg, so u_0 = (Z / (2*k_neg_SI)) * e * 1e16
        k_si = k_neg * RY_J / (BOHR_A * 1.0e-10) ** 2
        u0_exact = (2.0 * E_CHARGE_C / (2.0 * k_si)) * 1.0e16
        np.testing.assert_allclose(u_disp[0], u0_exact * np.eye(3), rtol=1.0e-12)

        # 7. downfolding.py: single-ion observe stage magnetization_vs_field matches exact S=1/2 Brillouin curve
        from equipoise.units import MUB_MEV_PER_T

        df_res = run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "Cu2+",
                    "soc": 0.0,
                    "g_spin": 2.0,
                    "orbital_reduction_k": 0.0,
                    "crystal_field": {"10Dq": 1500.0, "tetragonal": 300.0},
                },
                {"stage": "project", "keep": "lowest_multiplet"},
                {"stage": "observe", "quantities": ["m_h"], "fields_T": [0.0, 2.0, 5.0], "field_temperature_K": 2.0},
            ]
        )
        mh_obs = np.asarray(df_res.observations["magnetization_vs_field"]["M_parallel_muB_per_site"], dtype=np.float64)
        # analytic: pure spin S=1/2 (soc=0, k=0, g_spin=2) at T=2 K has M(B) = tanh(mu_B B / (k_B T)) mu_B
        mh_brillouin = np.tanh(MUB_MEV_PER_T * np.array([0.0, 2.0, 5.0]) / (KB_MEV_PER_K * 2.0))
        np.testing.assert_allclose(mh_obs, mh_brillouin, rtol=1.0e-11, atol=1.0e-12)


if __name__ == "__main__":
    unittest.main()
