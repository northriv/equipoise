# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP48 Regression Tests
=====================
Covers WP48 remediations (`V27-1` to `V27-9`) for 3D pyrochlore spin-ice CMC, 3D-FFT scattering
and local fields, `^{17}\mathrm{O}` NMR sample shape, `dy2ti2o7_gdsm` couplings, continuation RNG
independence, periodic dipolar self-image energy, C++/Python parity, and `equipoise spin-ice` CLI.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import tracemalloc
import unittest

import numpy as np

from equipoise import cli
from equipoise.spin_ice import (
    SPIN_ICE_MATERIAL_PRESETS,
    PyrochloreSpinIceModel,
    _cpp,
    build_ewald_dipolar_field_tensor_T,
    build_pyrochlore_b_sites,
    build_pyrochlore_oxygen_sites,
    load_spin_ice_checkpoint,
    save_spin_ice_checkpoint,
    simulate_spin_ice_17o_nmr,
)
from equipoise.verification import assert_falsifiable

MU_B_OVER_K_B = 0.6717138155  # ref: CODATA 2018, K/T
BACKENDS = (True, False) if _cpp is not None else (False,)


def _direct_s_perp(model: PyrochloreSpinIceModel, conf: np.ndarray, q_vec: np.ndarray) -> float:
    """Direct sum of |F_perp(Q)|^2 / N over the configurations."""
    amp = (conf * np.exp(-1j * (model.positions @ q_vec))) @ model.easy_axes
    q2 = float(q_vec @ q_vec)
    s = np.sum(np.abs(amp) ** 2, axis=1)
    if q2 > 0.0:
        s = s - np.abs(amp @ q_vec) ** 2 / q2
    return float(np.mean(s)) / model.n_spins


def _sphere_field(model: PyrochloreSpinIceModel, sigma: np.ndarray, site: int, r_cut: float = 12.0) -> np.ndarray:
    """Dipolar field [units of the moment / a^3] at a spin from all others inside a sphere of radius r_cut."""
    g = np.arange(-math.ceil(r_cut) - 1, math.ceil(r_cut) + 2, dtype=float)
    cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3) * np.array(model.box_lengths)
    out = np.zeros(3)
    for j in range(model.n_spins):
        dr = model.positions[j] + cells - model.positions[site]
        r2 = np.sum(dr * dr, axis=1)
        keep = (r2 > 1.0e-9) & (r2 <= r_cut**2)
        dr, r2 = dr[keep], r2[keep]
        mom = sigma[j] * model.easy_axes[j]
        out += np.sum(3.0 * (dr @ mom)[:, None] * dr / r2[:, None] ** 2.5 - mom / r2[:, None] ** 1.5, axis=0)
    return out


def _run_cli(*argv: str) -> tuple[object, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            code: object = cli.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue()


class TestWP48SpinIce(unittest.TestCase):
    def test_v27_1_no_excitations_far_below_the_gap(self) -> None:
        # analytic (V27-1): waiting time of low-T BKL updates exceeds 2^63 steps; must not wrap to an immediate flip.
        for field, temps in (((0.0, 0.0, 5.0), [2.0, 0.5, 0.2]), ((0.0, 0.0, 0.0), [1.0, 0.1, 0.05])):
            model = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", field_tesla=field)
            exact = model.exact_partition_function_thermodynamics(temps)
            for use_cpp in BACKENDS:
                run = model.run_cmc(temps, n_therm=100, n_meas=200, use_cpp=use_cpp, seed=1)
                self.assertEqual(run["single_monopole_density"][-1], 0.0)  # analytic: exp(-gap / T) < 1e-30
                self.assertAlmostEqual(run["energy_per_spin_K"][-1], exact["energy_per_spin_K"][-1], delta=2.0e-3)
                self.assertGreater(run["total_bkl_jumps"], 0)

    def test_v27_2_structure_factor_and_fields_average_over_the_run(self) -> None:
        # analytic (V27-2): Lx = 3 has non-real FFT so phase/conjugation errors cannot cancel.
        model = PyrochloreSpinIceModel(lx=3, ly=1, lz=1)
        n_meas = 40
        kw = dict(n_therm=10, n_meas=n_meas, seed=5)
        plain = model.run_cmc([6.0, 2.0], **kw)
        rec = model.run_cmc([6.0, 2.0], snapshot_stride=1, max_snapshots_per_T=n_meas, **kw)
        conf = np.asarray(rec["sampled_sigmas_per_T"][-1], dtype=float)
        rng = np.random.default_rng(0)

        def deviation(result: dict) -> float:
            dev = 0.0
            for _ in range(30):
                i, j, k = (int(rng.integers(len(result[x]))) for x in ("h_rlu", "k_rlu", "l_rlu"))
                q_vec = 2.0 * math.pi * np.array([result["h_rlu"][i], result["k_rlu"][j], result["l_rlu"][k]])
                dev = max(dev, abs(result["s_perp_3d"][i, j, k] - _direct_s_perp(model, conf, q_vec)))
            return dev

        one = model.compute_3d_fft_structure_factor(plain["final_low_T_sigma"], q_zones=2)
        for source in (conf, plain, rec, plain["spin_corr_low_T"]):
            assert_falsifiable(
                lambda r: deviation(r) < 1.0e-9,
                model.compute_3d_fft_structure_factor(source, q_zones=2),
                one,
                what="S_perp(Q) of the whole run against a direct sum (control: the last configuration only)",
            )
        maps = [
            np.asarray(model.compute_hhl_pinch_point_map(x, n_grid=6, polarized_sf=False)["intensity"])
            for x in (plain["spin_corr_low_T"], conf.astype(np.int8))
        ]
        np.testing.assert_allclose(maps[1], maps[0], atol=1.0e-10)
        h = np.linspace(-2.5, 2.5, 6)
        q_vec = 2.0 * math.pi * np.array([h[1], h[1], h[4]])
        self.assertAlmostEqual(maps[0][1, 4], _direct_s_perp(model, conf, q_vec), places=10)
        mean_b = float(np.mean(model.compute_local_fields(conf, site="b_site")["field_magnitudes_T"]))
        self.assertAlmostEqual(model.compute_local_fields(rec, site="b_site")["mean_field_magnitude_T"], mean_b, places=12)
        self.assertEqual(model.compute_local_fields(plain, site="b_site")["n_snapshots"], 1)
        with self.assertRaises(ValueError):
            model.compute_local_fields(plain["spin_corr_low_T"], site="b_site")
        # Rank-1 frozen correlation matrix sigma_0 @ sigma_0.T (|C_ij| == 1 everywhere) is also refused for local fields.
        m1 = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", field_tesla=(0.0, 0.0, 5.0))
        s0 = np.sign(m1.easy_axes[:, 2])
        c_rank1 = np.outer(s0, s0)
        with self.assertRaises(ValueError):
            m1.compute_local_fields(c_rank1, site="b_site")

    def test_v27_2_local_fields_for_three_cells_against_dense_tensor(self) -> None:
        model = PyrochloreSpinIceModel(lx=3, ly=1, lz=2, material_preset="dy2ti2o7", field_tesla=(0.3, -0.2, 0.5))
        sigma = np.random.default_rng(8).choice([-1.0, 1.0], size=(2, model.n_spins))
        oxygen = build_pyrochlore_oxygen_sites(model)
        b_sites = build_pyrochlore_b_sites(model)
        a_tr = 0.03
        for site, pos, near in (
            ("b_site", b_sites["b_site_positions"], b_sites["b_site_nn6_a"]),
            ("tet_center", oxygen["tet_center_positions"], oxygen["tet_center_nn4_dy"]),
            ("bridging_48f", oxygen["bridging_48f_positions"], oxygen["bridging_48f_nn2_dy"]),
        ):
            tensor = build_ewald_dipolar_field_tensor_T(
                pos, model.positions, model.easy_axes, model.box_lengths, mu_eff_muB=model.mu_eff_muB,
                lattice_a_angstrom=model.lattice_a_angstrom, demag_factor=0.2,
            )
            hyperfine = np.einsum("mpz,pza->mpa", sigma[:, near], model.easy_axes[near]) * a_tr * model.mu_eff_muB
            ref = np.einsum("paj,mj->mpa", tensor, sigma) + hyperfine + model.field_tesla
            got = model.compute_local_fields(sigma, site=site, demag_factor=0.2, A_tr_T_per_muB=a_tr)["fields_T"]
            assert_falsifiable(
                lambda f: float(np.max(np.abs(f - ref))) < 1.0e-10,
                got,
                np.roll(got, pos.shape[0] // 6, axis=1),
                what=f"local field at {site} (control: shifted by one cell)",
            )

    def test_v27_4_v27_7_a_site_field_and_energy_against_open_sphere_sums(self) -> None:
        d_k = 1.3
        model = PyrochloreSpinIceModel(lx=1, J_global_K=0.0, D_dipolar_K=d_k, demag_factor=1.0 / 3.0)
        sigma = np.random.default_rng(3).choice([-1.0, 1.0], size=16)
        got = model.compute_local_fields(sigma, site="a_site")["fields_T"][0]
        scale = d_k * (math.sqrt(2.0) / 4.0) ** 3 / (model.mu_eff_muB * MU_B_OVER_K_B)
        # At N = 1/3 the images of the spin itself and its own share of the shape field cancel.
        ref = scale * np.array([_sphere_field(model, sigma, i) for i in range(16)])  # analytic: direct dipole sum
        axial = np.sum(ref * model.easy_axes, axis=1)[:, None] * model.easy_axes
        assert_falsifiable(
            lambda f: float(np.max(np.abs(f - ref))) < 5.0e-3,
            got,
            axial,
            what="field at the A site, three components (control: the component along the easy axis only)",
        )
        exchange = PyrochloreSpinIceModel(lx=1, J_global_K=3.0, D_dipolar_K=0.0)
        got_ex = exchange.compute_local_fields(np.ones(16), site="a_site")["fields_T"][0]
        b_ex = -6.0 / (exchange.mu_eff_muB * MU_B_OVER_K_B)  # analytic: 6 neighbours, J_nn = 1 K, all in / all out
        np.testing.assert_allclose(got_ex, b_ex * exchange.easy_axes, atol=1.0e-6)
        run = model.run_cmc([2.0], n_therm=0, n_meas=1, enable_loop_updates=False, snapshot_stride=1, max_snapshots_per_T=1)
        s = np.asarray(run["sampled_sigmas_per_T"][0][0], dtype=float)
        e_ref = -0.5 * float(np.mean([scale * _sphere_field(model, s, i) @ model.easy_axes[i] * s[i] for i in range(16)]))
        e_ref *= model.mu_eff_muB * MU_B_OVER_K_B
        assert_falsifiable(
            lambda e: abs(e - e_ref) < 5.0e-3,
            run["energy_per_spin_K"][0],
            run["energy_per_spin_K"][0] + 2.0 * math.pi / 3.0 * d_k * (math.sqrt(2.0) / 4.0) ** 3,
            what="absolute dipolar energy of a sphere (control: without the images of a spin itself)",
        )
        other = PyrochloreSpinIceModel(lx=1, J_global_K=0.0, D_dipolar_K=d_k, demag_factor=0.1)
        np.testing.assert_allclose(other.compute_local_fields(sigma, site="a_site", demag_factor=1.0 / 3.0)["fields_T"][0], got, atol=1.0e-10)
        with self.assertRaises(ValueError):
            model.compute_local_fields(sigma, site="a_site", A_tr_T_per_muB=0.1)

    def test_v27_3_nmr_uses_the_shape_of_the_model(self) -> None:
        shape = [0.1, 0.1, 0.8]
        model = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", demag_factor=shape, field_tesla=(0.0, 0.0, 3.0))
        kw = dict(temperatures_K=(1.5,), n_therm=10, n_meas=40, n_snapshots_per_T=12, seed=2)

        def field(result: dict) -> float:
            return result["results_per_T"][0]["tet_center_8a_8b"]["mean_B_ice_rule_T"]

        ref = field(simulate_spin_ice_17o_nmr(model, demag_factor=shape, **kw))
        code, text = _run_cli(
            "spin-ice", "--lx", "1", "--temperatures", "1.5", "--n-therm", "10", "--n-meas", "40", "--seed", "2",
            "--demag=0.1,0.1,0.8", "--field=0,0,3", "--nmr-17o", "--json",
        )
        self.assertEqual(code, 0)
        no_model = simulate_spin_ice_17o_nmr(
            None, lx=1, material_preset="dy2ti2o7", field_tesla=(0.0, 0.0, 3.0), demag_factor=shape, **kw
        )
        for value in (field(simulate_spin_ice_17o_nmr(model, **kw)), field(json.loads(text)["nmr_17o"]), field(no_model)):
            assert_falsifiable(
                lambda b: abs(b - ref) < 1.0e-9,
                value,
                field(simulate_spin_ice_17o_nmr(model, demag_factor=1.0 / 3.0, **kw)),
                what="17O field of a flat sample (control: a sphere)",
            )

    def test_v27_5_gdsm_preset_matches_published_j3(self) -> None:
        m = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7_gdsm")
        self.assertAlmostEqual(m.J3a_global_K, -0.025, places=12)  # ref: Yavors'kii et al. PRL 101, 037204 (2008)
        self.assertAlmostEqual(m.J3b_global_K, -0.025, places=12)  # ref: Yavors'kii et al. PRL 101, 037204 (2008)

    def test_v27_6_continuation_gets_its_own_random_numbers(self) -> None:
        model = PyrochloreSpinIceModel(lx=1)
        coupling = np.asarray(model.m_total_K)
        kw = dict(n_therm=50, n_meas=600, snapshot_stride=1, max_snapshots_per_T=600)

        def energies(result: dict) -> np.ndarray:
            conf = np.asarray(result["sampled_sigmas_per_T"][-1], dtype=float)
            return 0.5 * np.einsum("mi,ij,mj->m", conf, coupling, conf)

        corr = []
        for seed in range(4):
            first = model.run_cmc([3.0, 1.0], seed=seed, **kw)
            second = model.run_cmc([3.0, 1.0], seed=seed, initial_sigmas=first["final_sigmas_all_T"], **kw)
            corr.append(np.corrcoef(energies(first), energies(second))[0, 1])
        self.assertLess(abs(float(np.mean(corr))), 0.2)
        for use_cpp in BACKENDS:
            again = model.run_cmc([3.0, 1.0], seed=3, initial_sigmas=first["final_sigmas_all_T"], use_cpp=use_cpp, **kw)
            np.testing.assert_array_equal(again["final_sigmas_all_T"], second["final_sigmas_all_T"])

    def test_v27_8_error_of_the_magnetization_and_engine_parity(self) -> None:
        field = np.array([0.1, 0.35, 0.3])
        b_hat = field / np.linalg.norm(field)
        model = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7", field_tesla=field)
        for use_cpp in BACKENDS:
            run = model.run_cmc([6.0, 1.5], n_therm=10, n_meas=60, snapshot_stride=1, max_snapshots_per_T=60, use_cpp=use_cpp, seed=9)
            for k, conf in enumerate(run["sampled_sigmas_per_T"]):
                proj = np.asarray(conf, dtype=float) @ (model.easy_axes @ b_hat) / 16.0
                jack = np.array([np.delete(proj.reshape(10, 6), b, axis=0).mean() for b in range(10)])
                err = math.sqrt(0.9 * float(np.sum((jack - jack.mean()) ** 2)))  # analytic: jackknife of 10 bins
                self.assertAlmostEqual(run["mag_parallel_err"][k], err, places=12)
        nn = PyrochloreSpinIceModel(lx=2, material_preset="nn_spin_ice")
        self.assertEqual(set(np.unique(nn.m_total_K)), {0.0, 1.0})  # definition: J_nn = 1 K, no rounding
        if _cpp is not None:
            for seed in range(3):
                a, b = (nn.run_cmc([5.0, 0.5], n_therm=10, n_meas=30, seed=seed, use_cpp=u) for u in (True, False))
                np.testing.assert_array_equal(a["final_sigmas_all_T"], b["final_sigmas_all_T"])

    def test_v27_9_checkpoint_command_line_and_arguments(self) -> None:
        model = PyrochloreSpinIceModel(lx=2)
        run = model.run_cmc([5.0, 2.0], n_therm=1, n_meas=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            self.assertTrue(save_spin_ice_checkpoint(path, model, run).exists())
            np.testing.assert_array_equal(load_spin_ice_checkpoint(path)["final_sigmas_all_T"], run["final_sigmas_all_T"])
            common = ("spin-ice", "--temperatures", "5,2", "--n-therm", "1", "--n-meas", "2", "--checkpoint-in", str(path), "--json")
            self.assertEqual(_run_cli(*common, "--lx", "2")[0], 0)
            self.assertIn("supercell", str(_run_cli(*common, "--lx", "1", "--ly", "2", "--lz", "4")[0]))
        text = " ".join(_run_cli("spin-ice", "--help")[1].split())
        names = text.split("Material preset (")[1].split(")")[0].split(", ")
        self.assertEqual({x for x in names if x != "custom"}, set(SPIN_ICE_MATERIAL_PRESETS))
        sigma = np.sign(model.easy_axes[:, 2])
        ref = model.compute_local_fields(sigma, demag_factor=1.0)["fields_T"]
        for value in (np.int64(1), np.float32(1.0), 1):
            np.testing.assert_array_equal(model.compute_local_fields(sigma, demag_factor=value)["fields_T"], ref)
        for bad in (float("nan"), -1.0):
            with self.assertRaises(ValueError):
                model.compute_local_fields(sigma, demag_factor=bad)
        small = PyrochloreSpinIceModel(lx=1)
        for use_cpp in BACKENDS:
            kept = small.run_cmc(
                [20.0], n_therm=0, n_meas=230, dense_low_t_corr=False, snapshot_stride=1, max_snapshots_per_T=230, use_cpp=use_cpp
            )
            all_conf = np.asarray(kept["sampled_sigmas_per_T"][0])
            last = np.flatnonzero((all_conf == np.asarray(kept["spin_corr_low_T"])[-1]).all(axis=1)).max()
            self.assertGreater(last, 0.9 * 230)

    def test_v27_9_oxygen_sites_memory_linear_in_n_spins(self) -> None:
        peak = []
        for lx in (2, 4):
            model = PyrochloreSpinIceModel(lx=lx)
            tracemalloc.start()
            sites = build_pyrochlore_oxygen_sites(model)
            peak.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        self.assertLess(peak[1], 16 * peak[0])  # analytic: 8 times as many spins; 64 times for a full distance table
        box = np.array(model.box_lengths)
        for p in range(0, sites["bridging_48f_positions"].shape[0], 101):
            dr = model.positions - sites["bridging_48f_positions"][p]
            dist = np.linalg.norm(dr - np.round(dr / box) * box, axis=1)
            self.assertEqual(set(np.argsort(dist)[:2]), set(sites["bridging_48f_nn2_dy"][p]))


if __name__ == "__main__":
    unittest.main()
