# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP43 Regression Tests
=====================
Covers WP43 remediations (`V22-1`–`V22-4` and unharnessed small items):
  - `V22-1`: `apply_hydrostatic_pressure_to_structure` compresses along the `ab`-plane normal `a x b`
    so monoclinic and triclinic lattices scale in-plane lengths by `s_ab` and layer spacing by `s_c` without tilting
  - `V22-2`: `run_nambu_bdg` saddle-point check uses variational pairing energy `<phi_s, K phi_s>` and U(1)
    equivalence early-stopping so genuine ground states never emit spurious `"lower free energy"` warnings
  - `V22-3`: `run_nambu_bdg(..., channel="triplet", feedback_chi=True)` clears `feedback_chi` when ignored so
    saddle-point escape and converged gap/condensation energy match `feedback_chi=False`
  - `V22-4`: `SpinModelSpec.from_dict` resolves edited Shastry-Sutherland coupling aliases (`J_dimer`, `J_inter`,
    `Jz_dimer`, `Jz_inter`) on serialized `to_dict()` payloads using `metadata["_saved_values"]`
  - Small items: vectorized `property_tensor_projector` group-closure speed on 48-element `m-3m`, refusal of
    unused `custom_bonds` / `custom_hoppings` on non-custom families, and `RubyPairSpec` typo detection (`J_4m`,
    `J4nn`, `V_resz`, `Jz_ex`, `J_exc`, `Dg_ex`, `J_4NN`).
"""

from __future__ import annotations

import json
import math
import time
import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise import downfolding as dfold
from equipoise import fluctuation_pairing as fp
from equipoise import property_tensors as pt
from equipoise import ruby_pair as rp
from equipoise import superconducting_nambu as sn
from equipoise.abinitio import CrystalSite, CrystalStructure, WannierTightBinding
from equipoise.verification import assert_falsifiable, within, worst


def _cell_from_params(a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    ca, cb, cg = (math.cos(math.radians(q)) for q in (alpha_deg, beta_deg, gamma_deg))
    sg = math.sqrt(1.0 - cg * cg)
    cy = (ca - cb * cg) / sg
    cz = math.sqrt(1.0 - cb * cb - cy * cy)
    return np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [c * cb, c * cy, c * cz]], dtype=np.float64)


def _square_wtb(t_hop: float = 1.0) -> WannierTightBinding:
    h_map = {
        (0, 0, 0): np.zeros((1, 1), dtype=np.complex128),
        (1, 0, 0): np.array([[-t_hop + 0.0j]]),
        (-1, 0, 0): np.array([[-t_hop + 0.0j]]),
        (0, 1, 0): np.array([[-t_hop + 0.0j]]),
        (0, -1, 0): np.array([[-t_hop + 0.0j]]),
    }
    r_keys = sorted(h_map)
    return WannierTightBinding(
        num_wann=1,
        r_vectors=np.array(r_keys, dtype=np.int64),
        ndegen=np.ones(len(r_keys), dtype=np.int64),
        h_r_meV=np.array([h_map[k] for k in r_keys], dtype=np.complex128),
        orbital_site_indices=[0],
        orbital_labels=["s"],
    )


def _bcs_swave_tc_and_gap(u_attr: float, mu: float, n_grid: int, frac_tc: float) -> tuple[float, float]:
    q = 2.0 * np.pi * np.arange(n_grid) / float(n_grid)
    kx, ky = np.meshgrid(q, q, indexing="ij")
    xi = -2.0 * np.cos(kx) - 2.0 * np.cos(ky) - mu

    def _gap_eq(delta: float, temp: float) -> float:
        ek = np.maximum(np.sqrt(xi * xi + delta * delta), 1.0e-12)
        return u_attr * float(np.mean(np.tanh(ek / (2.0 * temp)) / (2.0 * ek))) - 1.0

    def _bisect(fn, lo: float, hi: float) -> float:
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if fn(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return lo

    tc = _bisect(lambda t: _gap_eq(0.0, t), 1.0e-3, 3.0)
    t_eval = frac_tc * tc
    return t_eval, _bisect(lambda d: _gap_eq(d, t_eval), 0.0, 6.0)


class TestWP43AuditRegressions(unittest.TestCase):
    def test_v22_1_monoclinic_and_triclinic_hydrostatic_compression(self) -> None:
        # definition (V22-1): ab-plane lengths scale by s_ab, angle gamma and layer normal stay invariant,
        # and interlayer spacing d_ab = |c . (a x b)| / |a x b| scales by s_c across monoclinic & triclinic cells.
        rng = np.random.default_rng(4301)
        p_gpa, b_ab, b_c = 5.0, 0.004, 0.020
        s_ab = (1.0 + 3.0 * b_ab * p_gpa) ** (-1.0 / 3.0)
        s_c = (1.0 + 3.0 * b_c * p_gpa) ** (-1.0 / 3.0)

        for label, cell_args in (
            ("monoclinic_rucl3", (5.96, 10.32, 6.01, 90.0, 108.8, 90.0)),
            ("triclinic", (5.40, 6.80, 7.50, 83.0, 104.5, 88.0)),
        ):
            lat0 = _cell_from_params(*cell_args)
            q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rot = q_mat * np.sign(np.linalg.det(q_mat))
            for turned in (False, True):
                lat = lat0 @ rot if turned else lat0
                frac = (0.15, 0.25, 0.35)
                st = CrystalStructure(
                    lat,
                    [CrystalSite(0, "Ru0", "Ru", frac, tuple(np.asarray(frac) @ lat))],
                    formula="Ru",
                )
                comp = dfold.apply_hydrostatic_pressure_to_structure(
                    st, p_gpa, linear_compressibility_ab_per_GPa=b_ab, linear_compressibility_c_per_GPa=b_c
                )
                lat_p = np.asarray(comp.lattice_vectors_angstrom, dtype=np.float64)
                n0 = np.cross(lat[0], lat[1])
                n1 = np.cross(lat_p[0], lat_p[1])
                u0 = n0 / float(np.linalg.norm(n0))
                u1 = n1 / float(np.linalg.norm(n1))
                cos_g0 = float(lat[0] @ lat[1]) / (float(np.linalg.norm(lat[0])) * float(np.linalg.norm(lat[1])))
                cos_g1 = float(lat_p[0] @ lat_p[1]) / (float(np.linalg.norm(lat_p[0])) * float(np.linalg.norm(lat_p[1])))
                d0 = abs(float(lat[2] @ u0))
                d1 = abs(float(lat_p[2] @ u1))
                err = float(
                    worst(
                        [
                            abs(float(np.linalg.norm(lat_p[0]) / np.linalg.norm(lat[0])) - s_ab),
                            abs(float(np.linalg.norm(lat_p[1]) / np.linalg.norm(lat[1])) - s_ab),
                            abs(cos_g1 - cos_g0),
                            abs(1.0 - float(np.dot(u0, u1))),
                            abs(d1 / d0 - s_c),
                        ]
                    )
                )
                assert_falsifiable(
                    lambda e: within(e, 1.0e-12),  # analytic: exact anisotropic strain along a x b normal
                    err,
                    5.0e-3,
                    what=f"V22-1 {label} turned={turned} hydrostatic compression",
                )

    def test_v22_2_swave_bdg_no_spurious_saddle_warning(self) -> None:
        # analytic (V22-2): attractive on-site Hubbard has a unique s-wave minimum; converged runs at 0.55 Tc and 0.88 Tc
        # must match the exact BCS gap equation within 0.1% and emit zero saddle-point warnings.
        wtb = _square_wtb(1.0)
        for u_val, mu_val, nk_val, frac_tc in ((3.2, -1.1, 12, 0.88), (2.9, 0.6, 10, 0.55), (3.8, -0.4, 12, 0.92)):
            t_eval, gap_exact = _bcs_swave_tc_and_gap(u_val, mu_val, nk_val, frac_tc)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = sn.run_nambu_bdg(
                    wtb,
                    fp.hubbard_kernel([0], U=-u_val),
                    kT=t_eval,
                    nk=(nk_val, nk_val),
                    mu=mu_val,
                    pairing_source="bare",
                    energy_unit="eV",
                )
            self.assertTrue(res.converged)
            assert_falsifiable(
                lambda rel: within(rel, 1.0e-3),  # analytic: matches BCS gap root within 0.1%
                abs(res.max_gap / gap_exact - 1.0),
                0.2,
                what=f"V22-2 s-wave gap at U={u_val}, frac={frac_tc}",
            )
            all_w = " ".join([str(m.message) for m in caught] + list(res.warnings)).lower()
            self.assertNotIn("lower free energy", all_w)
            self.assertNotIn("saddle point", all_w)

        # Also verify repulsive-interaction RPA and bond+U cases (V24-1) emit zero false saddle-point warnings
        wtb_rpa = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0)
        r_rpa = sn.run_nambu_bdg(
            wtb_rpa, fp.hubbard_kernel([0], U=2.0), kT=0.06, nk=(10, 10), mu=-0.35,
            vertex_scale=12.0, energy_unit="eV",
        )
        self.assertTrue(r_rpa.converged and r_rpa.superconducting)
        self.assertFalse(any("lower free energy" in w.lower() or "saddle" in w.lower() for w in r_rpa.warnings))

    def test_v22_3_ignored_feedback_chi_matches_false_in_triplet_rpa(self) -> None:
        # definition (V22-3): triplet RPA pairing ignores feedback_chi=True with a warning and produces the exact same state
        wtb = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2, t_perp=0.0)
        kern = fp.with_intersite_terms(
            fp.hubbard_kernel([0], U=1.5),
            density_bonds=[(0, 0, (1, 0), -0.35), (0, 0, (0, 1), -0.35)],
        )
        r_false = sn.run_nambu_bdg(
            wtb, kern, kT=0.05, nk=12, density=0.85, channel="triplet", vertex_scale=9.1,
            feedback_chi=False, energy_unit="eV",
        )
        r_true = sn.run_nambu_bdg(
            wtb, kern, kT=0.05, nk=12, density=0.85, channel="triplet", vertex_scale=9.1,
            feedback_chi=True, energy_unit="eV",
        )
        self.assertTrue(r_false.converged and r_true.converged)
        self.assertTrue(any("feedback_chi" in w for w in r_true.warnings))
        assert_falsifiable(
            lambda err: within(err, 1.0e-4),  # definition: ignored option gives identical gap and condensation energy
            max(
                abs(r_true.max_gap - r_false.max_gap) / max(abs(r_false.max_gap), 1.0e-9),
                abs(r_true.condensation_energy - r_false.condensation_energy) / max(abs(r_false.condensation_energy), 1.0e-9),
            ),
            0.08,
            what="V22-3 triplet RPA ignored feedback_chi equivalence",
        )

    def test_v22_4_saved_alias_edits_and_wp43_small_items(self) -> None:
        # definition (V22-4): editing any Shastry-Sutherland alias in to_dict() matches direct constructor energy
        base = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open")
        for init_kw, edit_key, canon_key, new_v in (
            ({"J": 0.55, "J_prime": 0.80}, "J_dimer", "J", 1.25),
            ({"J_dimer": 0.55, "J_inter": 0.80}, "J_inter", "J_prime", 1.15),
            ({"J": 0.50, "Jz": 0.75}, "Jz_dimer", "Jz", 1.30),
            ({"J_prime": 0.60, "Jz_prime": 0.85}, "Jz_inter", "Jz_prime", 1.20),
        ):
            m0 = eq.SpinModelSpec(**base, **init_kw)
            d_json = json.loads(json.dumps(m0.to_dict()))
            d_json[edit_key] = new_v
            m_ed = eq.SpinModelSpec.from_dict(d_json)
            ref_kw = {
                ("J" if k == "J_dimer" else "J_prime" if k == "J_inter" else "Jz" if k == "Jz_dimer" else "Jz_prime" if k == "Jz_inter" else k): v
                for k, v in init_kw.items()
            }
            ref_kw[canon_key] = new_v
            m_ref = eq.SpinModelSpec(**base, **ref_kw)
            e_ed = float(eq.run_experiment(m_ed, solver="ed", compute_gap=False)["observables"]["energy"])
            e_ref = float(eq.run_experiment(m_ref, solver="ed", compute_gap=False)["observables"]["energy"])
            assert_falsifiable(
                lambda err: within(err, 1.0e-10),  # definition: identical Hamiltonian ground-state energy
                abs(e_ed - e_ref),
                0.5,
                what=f"V22-4 saved model alias edit {edit_key}",
            )
        # Control: editing BOTH canonical and alias to different values in a saved dict is still refused
        d_both = json.loads(json.dumps(eq.SpinModelSpec(**base, J_dimer=0.9).to_dict()))
        d_both["J"], d_both["J_dimer"] = 0.45, 0.75
        with self.assertRaises(ValueError):
            eq.SpinModelSpec.from_dict(d_both)

        # Small item: unused custom_bonds / custom_hoppings on non-custom families must raise ValueError
        with self.assertRaises(ValueError):
            eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, custom_bonds=[(0, 1, 1.0)])
        with self.assertRaises(ValueError):
            eq.SpinModelSpec(family="hubbard_1d", n_sites=4, custom_hoppings=[(0, 1, 1.0)])

        # Small item: RubyPairSpec.with_dynamic_engine_updates catches all 6 WP43 typo forms while allowing engine keys
        spec_4nn = rp.RubyPairRegistry.get_spec("4nn")
        self.assertEqual(
            spec_4nn.with_dynamic_engine_updates({"D_phonon": 29.0, "J_transfer": 0.5, "g_exc": 2.0, "D3": 1.0}),
            spec_4nn,
        )
        for typo in ("J_4m", "J4nn", "V_resz", "Jz_ex", "J_exc", "Dg_ex", "J_4NN"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for typo {typo!r}"):
                spec_4nn.with_dynamic_engine_updates({typo: -5.0})

        # Small item: vectorized 48-element m-3m group check runs fast (< 0.5 s) and builds an idempotent projector
        t0 = time.perf_counter()
        proj = pt.property_tensor_projector("m-3m", ["polar", "polar", "polar", "polar"])
        dt = time.perf_counter() - t0
        self.assertLess(dt, 0.5)
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: idempotent group-average projector P^2 == P
            float(np.max(np.abs(proj @ proj - proj))),
            0.2,
            what="m-3m rank-4 property_tensor_projector idempotence",
        )


if __name__ == "__main__":
    unittest.main()
