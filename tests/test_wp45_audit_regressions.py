# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP45 Regression Tests
=====================
Covers WP45 remediations (`V24-1`, `V24-2`, and unharnessed small items):
  - `V24-1`: `run_nambu_bdg` saddle-point check uses the exact HFB variational mean-field grand potential
    `Omega(d) - 2 Re<d, phi'> + <phi', K phi'>` and adaptive damping for repulsive interactions so default
    RPA spin-fluctuation and bond-exchange + on-site-repulsion ground states emit zero false saddle warnings
  - `V24-2`: `SpinModelSpec` coupling edits via aliases (`J_dimer`, `Jz_dimer`, `J_inter`, `Jz_inter`),
    `0.0`, and `None` (on built and loaded models, `dataclasses.replace`, `with_param`, and `from_dict`)
    match freshly constructed models
  - Small items: empty `custom_bonds=[]` / `custom_hoppings=[]` accepted on non-custom families,
    `RubyPairModel` `ignore_keys` across all 3 dynamic callables, and `unmix_multiphase_xrd_weights`
    reduced-$\chi^2$ error scaling + warning on unlisted-phase model mismatch with `intensity_sigma`.
"""

from __future__ import annotations

import dataclasses
import json
import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_pairing as fp
from equipoise import powder_xrd as pxrd
from equipoise import ruby_pair as rp
from equipoise import superconducting_nambu as sn
from equipoise.abinitio import CrystalSite, CrystalStructure
from equipoise.verification import assert_falsifiable, within


def _fcc_crystal(a_A: float, el: str) -> CrystalStructure:
    pts = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    sites = [CrystalSite(i, f"{el}{i}", el, p, tuple(a_A * x for x in p)) for i, p in enumerate(pts)]
    return CrystalStructure(np.diag([a_A, a_A, a_A]), sites, formula=el)


def _independent_damped_bdg_omega(vq: np.ndarray, tp: float, mu: float, kt: float, n: int) -> float:
    a = 2.0 * np.pi * np.arange(n) / float(n)
    kx, ky = np.meshgrid(a, a, indexing="ij")
    xi = -2.0 * np.cos(kx) - 2.0 * np.cos(ky) - 4.0 * tp * np.cos(kx) * np.cos(ky) - mu
    k_r = -np.fft.ifft2(vq)

    def _th(d_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ek = np.sqrt(xi * xi + np.abs(d_arr) ** 2) + 1.0e-300
        return ek, np.tanh(ek / (2.0 * kt)) / (2.0 * ek)

    def _omega(d_arr: np.ndarray) -> float:
        ek, h_val = _th(d_arr)
        return float(np.mean(xi - ek - 2.0 * kt * np.log1p(np.exp(-ek / kt)) + (np.abs(d_arr) ** 2) * h_val))

    def _even(d_arr: np.ndarray) -> np.ndarray:
        return 0.5 * (d_arr + np.roll(d_arr[::-1, ::-1], (1, 1), (0, 1)))

    def _step(d_arr: np.ndarray) -> np.ndarray:
        return _even(np.fft.fft2(k_r * np.fft.ifft2(d_arr * _th(d_arr)[1])))

    om0 = _omega(np.zeros((n, n), dtype=np.complex128))
    best_ce = 0.0
    rng = np.random.default_rng(2401)
    for _ in range(3):
        d_cur = _step(_even(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))))
        alpha = 0.04
        for _it in range(3000):
            d_nxt = _step(d_cur)
            if float(np.max(np.abs(d_nxt - d_cur))) < 1.0e-9 * max(1.0, float(np.max(np.abs(d_cur)))):
                break
            d_cur = d_cur + alpha * (d_nxt - d_cur)
        best_ce = min(best_ce, _omega(d_cur) - om0)
    return best_ce


class TestWP45AuditRegressions(unittest.TestCase):
    def test_v24_1_repulsive_rpa_and_bond_pairing_variational_saddle_check(self) -> None:
        # analytic (V24-1): spin-fluctuation RPA (default source) and bond pairing + strong on-site repulsion
        # reach the lowest mean-field grand potential and emit zero false saddle-point warnings.
        n = 10
        q = 2.0 * np.pi * np.arange(n) / float(n)
        kx, ky = np.meshgrid(q, q, indexing="ij")

        # 1) Default pairing_source="rpa" (spin fluctuations)
        wtb_rpa = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0)
        r_rpa = sn.run_nambu_bdg(
            wtb_rpa, fp.hubbard_kernel([0], U=2.0), kT=0.06, nk=(n, n), mu=-0.35,
            vertex_scale=12.0, energy_unit="eV",
        )
        self.assertTrue(r_rpa.converged and r_rpa.superconducting)
        self.assertFalse(any("lower free energy" in w.lower() or "saddle" in w.lower() for w in r_rpa.warnings))

        # 2) Bond exchange J=2.8 with strong on-site repulsion U=+4.3 (pairing_source="bare")
        j_val, u_val, mu_b, kt_b = 2.8, 4.3, -0.8, 0.08
        vq_b = u_val - 1.5 * j_val * (np.cos(kx) + np.cos(ky))
        ce_ref = _independent_damped_bdg_omega(vq_b, 0.0, mu_b, kt_b, n)
        wtb_sq = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0, t_perp=0.0)
        k_bond_u = fp.with_intersite_terms(
            fp.hubbard_kernel([0], U=u_val),
            exchange_bonds=[(0, 0, (1, 0), j_val), (0, 0, (0, 1), j_val)],
            exchange_origin="independent_exchange",
        )
        r_bu = sn.run_nambu_bdg(
            wtb_sq, k_bond_u, kT=kt_b, nk=(n, n), mu=mu_b, pairing_source="bare", energy_unit="eV",
        )
        self.assertTrue(r_bu.converged and r_bu.superconducting)
        self.assertFalse(any("lower free energy" in w.lower() or "saddle" in w.lower() for w in r_bu.warnings))
        assert_falsifiable(
            lambda rel: within(rel, 1.0e-2),  # analytic: matches independent damped HFB condensation energy within 1%
            abs(r_bu.condensation_energy / ce_ref - 1.0),
            0.25,
            what="V24-1 bond+U repulsive pairing condensation energy",
        )

    def test_v24_2_coupling_alias_zero_and_none_edits_and_small_items(self) -> None:
        # definition (V24-2): all 4 alias/zero/None edit patterns match freshly constructed models
        ss_base = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open")

        # 1) replace(m, J_dimer=None) restores default J=1.0; replace(m, Jz_dimer=None) restores isotropic Jz=J
        m_j = eq.SpinModelSpec(**ss_base, J_dimer=0.75, Jz_dimer=1.4, J_prime=0.6)
        m_j_none = dataclasses.replace(m_j, J_dimer=None)
        m_jz_none = dataclasses.replace(m_j, Jz_dimer=None)
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: J_dimer=None restores default J=1.0
            abs(m_j_none.resolved_frustrated_2d_couplings()[0] - 1.0),
            1.0,
            what="V24-2 replace J_dimer=None restores default J=1.0",
        )
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: Jz_dimer=None restores isotropic Jz == J
            abs(m_jz_none.resolved_frustrated_2d_couplings()[1] - 0.75),
            0.75,
            what="V24-2 replace Jz_dimer=None restores isotropic Jz=J",
        )

        # 2) J_dimer=0.0 yields zero J on shastry_sutherland_2d, triangular_2d, kagome_2d, spin1_haldane_chain, and tj_lattice
        ss_zero = eq.SpinModelSpec(family="shastry_sutherland_2d", l1=1, l2=2, J_dimer=0.0, J_prime=0.6)
        assert_falsifiable(
            lambda v: within(abs(v), 1.0e-12),  # definition: explicit J_dimer=0.0 on shastry_sutherland_2d gives zero dimer exchange
            float(ss_zero.resolved_frustrated_2d_couplings()[0]),
            1.0,
            what="V24-2 shastry_sutherland_2d J_dimer=0.0",
        )
        for fam, extra in (
            ("triangular_2d", dict(l1=2, l2=2, bc_x="open", bc_y="open")),
            ("kagome_2d", dict(l1=1, l2=1, bc_x="open", bc_y="open")),
        ):
            c_vals = eq.SpinModelSpec(family=fam, J_dimer=0.0, **extra).resolved_frustrated_2d_couplings()
            assert_falsifiable(
                lambda v: within(abs(v), 1.0e-12),  # definition: explicit J_dimer=0.0 gives zero exchange
                float(c_vals[0]),
                1.0,
                what=f"V24-2 {fam} J_dimer=0.0",
            )
        self.assertTrue(within(abs(eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=4, J_dimer=0.0).J), 1.0e-12))
        self.assertTrue(within(abs(eq.SpinModelSpec(family="tj_lattice", l1=2, l2=2, J_dimer=0.0).J), 1.0e-12))
        # definition: triangular_2d requires Jx == Jy; setting only Jx != default J raises ValueError, while Jx == J succeeds
        with self.assertRaises(ValueError):
            eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, Jx=1.4).resolved_frustrated_2d_couplings()
        tri_eq = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, Jx=1.4, J=1.4).resolved_frustrated_2d_couplings()
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: matching Jx=J=1.4 resolves isotropic exchange 1.4
            abs(float(tri_eq[0]) - 1.4),
            1.4,
            what="V24-2 triangular_2d Jx=J=1.4",
        )

        # 3) Loaded default-J model edited via replace(m, J=0.0) gives J=0.0
        m_loaded = eq.SpinModelSpec.from_dict(json.loads(json.dumps(eq.SpinModelSpec(**ss_base, Jz_prime=0.3).to_dict())))
        m_zero = dataclasses.replace(m_loaded, J=0.0)
        assert_falsifiable(
            lambda v: within(abs(v), 1.0e-12),  # definition: loaded default-J model edited to J=0.0 stays 0.0
            float(m_zero.resolved_frustrated_2d_couplings()[0]),
            1.0,
            what="V24-2 loaded default-J replace J=0.0",
        )

        # 4) Saved dict with J set to None restores default J=1.0 on from_dict
        d_none = json.loads(json.dumps(eq.SpinModelSpec(**ss_base, J=0.65, J_prime=0.4).to_dict()))
        d_none["J"] = None
        m_from_none = eq.SpinModelSpec.from_dict(d_none)
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: saved dict with J=None restores default J=1.0
            abs(m_from_none.resolved_frustrated_2d_couplings()[0] - 1.0),
            1.0,
            what="V24-2 from_dict with J=None restores default J=1.0",
        )

        # Small item 1: empty custom_bonds=[] / custom_hoppings=[] are accepted on non-custom families
        m_empty_cb = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1.0, custom_bonds=[])
        m_empty_ch = eq.SpinModelSpec(family="hubbard_1d", n_sites=4, U=2.0, custom_hoppings=[])
        self.assertEqual(m_empty_cb.family, "heisenberg_xyz_chain")
        self.assertEqual(m_empty_ch.family, "hubbard_1d")

        # Small item 2: RubyPairModel ignore_keys works across all 3 dynamic callables, and error text mentions ignore_keys
        rm = rp.RubyPairModel("4nn")
        with self.assertRaisesRegex(ValueError, "ignore_keys"):
            rm.spec.with_dynamic_engine_updates({"D_4A2": 1.0})
        for fn in (
            rm.acceptor_thermal_factor_callable(dynamic_params=True, ignore_keys=("D_4A2",)),
            rm.excited_partition_function_callable(dynamic_params=True, ignore_keys=("D_4A2",)),
            rm.excited_zpl_branching_callable(dynamic_params=True, ignore_keys=("D_4A2",)),
        ):
            val = float(fn(50.0, {"D_4A2": 1.0}))
            self.assertGreater(val, 0.0)

        # Small item 3: unlisted 3rd crystalline phase with explicit intensity_sigma triggers reduced-chi^2 warning & SE scaling
        p_al = pxrd.simulate_powder_xrd(_fcc_crystal(4.05, "Al"), two_theta_min_deg=30.0, two_theta_max_deg=90.0, step_deg=0.05)
        p_cu = pxrd.simulate_powder_xrd(_fcc_crystal(3.61, "Cu"), two_theta_min_deg=30.0, two_theta_max_deg=90.0, step_deg=0.05)
        p_ni = pxrd.simulate_powder_xrd(_fcc_crystal(3.52, "Ni"), two_theta_min_deg=30.0, two_theta_max_deg=90.0, step_deg=0.05)
        y_3ph = 0.30 * p_al.absolute_profile_intensity + 0.20 * p_cu.absolute_profile_intensity + 0.50 * p_ni.absolute_profile_intensity
        y_3ph = 1500.0 * y_3ph / float(np.max(y_3ph)) + 20.0
        rng = np.random.default_rng(4501)
        sig_3ph = np.sqrt(y_3ph)
        r_mis = pxrd.unmix_multiphase_xrd_weights(
            p_al.two_theta_grid_deg,
            rng.poisson(y_3ph).astype(np.float64),
            [p_al, p_cu],
            phase_names=["Al", "Cu"],
            refine_lattice_strain=False,
            refine_peak_width=False,
            intensity_sigma=sig_3ph,
        )
        self.assertTrue(any("reduced chi^2" in w for w in r_mis.warnings))
        self.assertGreater(r_mis.volume_fraction_errors["Al"], 0.02)  # definition: Birge-scaled SE reflects model mismatch

    def test_v24_2_replace_inter_dimer_alias_on_built_model(self) -> None:
        # definition (WP46/V24-2): dataclasses.replace with J_inter/Jz_inter on directly built shastry_sutherland_2d specs
        m = eq.SpinModelSpec(
            family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open",
            J_dimer=1.1, J_inter=0.6, Jz_inter=0.8,
        )
        m_jp = dataclasses.replace(m, J_inter=0.35)
        m_jzp = dataclasses.replace(m, Jz_inter=0.45)
        m_jp_none = dataclasses.replace(m, J_inter=None)
        m_jzp_none = dataclasses.replace(m, Jz_inter=None)
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: replace(m, J_inter=0.35) updates J_prime to 0.35
            abs(float(m_jp.resolved_frustrated_2d_couplings()[2]) - 0.35),
            0.25,
            what="replace J_inter=0.35 on built shastry_sutherland_2d",
        )
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: replace(m, Jz_inter=0.45) updates Jz_prime to 0.45
            abs(float(m_jzp.resolved_frustrated_2d_couplings()[3]) - 0.45),
            0.35,
            what="replace Jz_inter=0.45 on built shastry_sutherland_2d",
        )
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: replace(m, J_inter=None) restores default J_prime=0.5
            abs(float(m_jp_none.resolved_frustrated_2d_couplings()[2]) - 0.5),
            0.1,
            what="replace J_inter=None restores default J_prime=0.5",
        )
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: replace(m, Jz_inter=None) restores isotropic Jz_prime == J_prime
            abs(float(m_jzp_none.resolved_frustrated_2d_couplings()[3]) - 0.6),
            0.2,
            what="replace Jz_inter=None restores isotropic Jz_prime=J_prime",
        )

    def test_ruby_ignore_keys_given_as_one_string(self) -> None:
        # definition (WP46): passing ignore_keys as a single str ("D_4A2") ignores that exact key without splitting into characters
        rm = rp.RubyPairModel("4nn")
        with self.assertRaisesRegex(ValueError, "ignore_keys"):
            rm.spec.with_dynamic_engine_updates({"D_4A2": 1.25})
        updated = rm.spec.with_dynamic_engine_updates({"D_4A2": 1.25}, ignore_keys="D_4A2")
        self.assertEqual(updated.pair_type, rm.spec.pair_type)
        with self.assertRaisesRegex(ValueError, "ignore_keys"):
            rm.spec.with_dynamic_engine_updates({"J_4m": 1.25}, ignore_keys="D_4A2")
        fn = rm.acceptor_thermal_factor_callable(dynamic_params=True, ignore_keys="D_4A2")
        self.assertGreater(float(fn(50.0, {"D_4A2": 1.25})), 0.0)


if __name__ == "__main__":
    unittest.main()
