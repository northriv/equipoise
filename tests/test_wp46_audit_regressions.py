# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
WP46 Regression Tests
=====================
Covers WP46 remediations (`V25-1` and companion symmetry/ergonomics items):
  - `V25-1`: `_solve_multicomponent_regular_two_phase_split` (`_rr_phi`) no longer aborts on
    float64 rounding at iteration 0 (`f0 <= 0` when `f1 < 0`), so 3-component regular-solution
    tie lines match exact equal-chemical-potential Newton equilibria across interaction regimes
    and phase shares
  - `SpinModelSpec` `dataclasses.replace(m, J=None)` and `m.with_param(..., None)` restore defaults
    symmetrically on built and loaded specs while rejecting vector components with `ValueError`
"""

from __future__ import annotations

import dataclasses
import json
import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import melt_growth as mg
from equipoise import vapor_growth as vg
from equipoise.verification import assert_falsifiable, within


def _solve_ternary_regular_tie_line(
    omegas: tuple[float, float, float],
    kbt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-component symmetric regular-solution two-phase tie line via Newton's method."""
    w01, w02, w12 = omegas
    w_mat = np.array(
        [[0.0, w01, w02], [w01, 0.0, w12], [w02, w12, 0.0]],
        dtype=np.float64,
    )

    def _softmax(u: np.ndarray) -> np.ndarray:
        v = np.array([u[0], u[1], 0.0], dtype=np.float64)
        v -= float(np.max(v))
        e = np.exp(v)
        return e / float(np.sum(e))

    def _mu(y: np.ndarray) -> np.ndarray:
        wy = w_mat @ y
        return kbt * np.log(np.maximum(y, 1.0e-300)) + wy - 0.5 * float(y @ wy)

    def _res(z: np.ndarray) -> np.ndarray:
        p1, p2 = _softmax(z[:2]), _softmax(z[2:])
        dmu = _mu(p1) - _mu(p2)
        return np.array([dmu[0], dmu[1], dmu[2], float(p1[2] - p2[2] - 0.0) * 0.0], dtype=np.float64)[:3]

    # Solve 3 chemical-potential equalities with one fixed tie-line anchor p1[2] + p2[2] = 0.28
    # by parameterizing (u1, u2) in 4D with fixed average spectator fraction 0.14.
    def _res4(z: np.ndarray) -> np.ndarray:
        p1, p2 = _softmax(z[:2]), _softmax(z[2:])
        dmu = _mu(p1) - _mu(p2)
        return np.array([dmu[0], dmu[1], dmu[2], 0.5 * (p1[2] + p2[2]) - 0.14], dtype=np.float64)

    z = np.array([2.2, -0.5, -0.5, 2.2], dtype=np.float64)
    for _ in range(80):
        rv = _res4(z)
        if float(np.max(np.abs(rv))) < 1.0e-13:
            break
        jac = np.column_stack([(_res4(z + 1.0e-6 * e) - rv) / 1.0e-6 for e in np.eye(4)])
        dz = np.linalg.solve(jac, -rv)
        z = z + dz * min(1.0, 1.0 / max(1.0e-12, float(np.max(np.abs(dz)))))
    p1, p2 = _softmax(z[:2]), _softmax(z[2:])
    assert float(np.max(np.abs(_mu(p1) - _mu(p2)))) < 1.0e-10
    return p1, p2


class TestWP46AuditRegressions(unittest.TestCase):
    def test_v25_1_multicomponent_regular_solution_tie_line_share_invariance(self) -> None:
        # analytic (V25-1): 3-component regular-solution flash recovers exact Newton tie-line compositions
        # and lever-rule mole shares across asymmetric interaction sets and phase shares (0.28..0.76).
        t_k = 850.0
        p_tot = 0.2
        kbt = 8.617333262e-5 * t_k
        names = ("Ga", "In", "Al")
        stoich = {
            "Ga": {"Ga": 1.0},
            "In": {"In": 1.0},
            "Al": {"Al": 1.0},
            "As4": {"As": 4.0},
            "Ar": {"Ar": 1.0},
        }
        g_vals = {
            "Ga": 0.0,
            "In": 0.0,
            "Al": 0.0,
            "As4": 0.0,
            "Ar": 0.0,
            "GaAs(s)": -1.30,
            "InAs(s)": -1.28,
            "AlAs(s)": -1.32,
        }
        gas = vg.IdealGasMixtureModel([
            vg.GasSpeciesSpec(nm, st, standard_gibbs_fn=lambda T, v=g_vals[nm]: v)
            for nm, st in stoich.items()
        ])

        for omegas in ((0.218, 0.028, 0.168), (0.195, 0.142, 0.085)):
            p1_ex, p2_ex = _solve_ternary_regular_tie_line(omegas, kbt)
            w_mat = np.array(
                [[0.0, omegas[0], omegas[1]], [omegas[0], 0.0, omegas[2]], [omegas[1], omegas[2], 0.0]],
                dtype=np.float64,
            )
            wy1 = w_mat @ p1_ex
            mu_ex = kbt * np.log(p1_ex) + wy1 - 0.5 * float(p1_ex @ wy1)
            mu_eq = {names[i]: g_vals[f"{names[i]}As(s)"] + float(mu_ex[i]) for i in range(3)}
            lam_as = (g_vals["As4"] + kbt * math.log(1.0e-4)) / 4.0
            lam = {"As": lam_as, **{e: mu_eq[e] - lam_as for e in names}}
            p_gas = {
                sp_nm: math.exp((sum(lam[e] * x for e, x in stoich[sp_nm].items()) - g_vals[sp_nm]) / kbt)
                for sp_nm in stoich if sp_nm != "Ar"
            }
            p_gas["Ar"] = p_tot - sum(p_gas.values())
            ss_tern = mg.SolidSolutionPhaseSpec(
                "ss",
                mg.SublatticePartitionSpec(
                    "s", 1.0, names, {e: e for e in names},
                    {e: g_vals[f"{e}As(s)"] for e in names},
                    {("Ga", "In"): omegas[0], ("Ga", "Al"): omegas[1], ("In", "Al"): omegas[2]},
                ),
                {"As": 1.0},
            )
            # Align reference ordering by Ga fraction
            ref_pairs = sorted([(p1_ex, True), (p2_ex, False)], key=lambda item: float(item[0][0]))
            for f_ratio in (0.28, 0.44, 0.57, 0.76):
                feed: dict[str, float] = {}
                for sp_nm, p_v in p_gas.items():
                    for e, q in stoich[sp_nm].items():
                        feed[e] = feed.get(e, 0.0) + (p_v / p_tot) * q
                for amt, y_p in ((1.0e-3 * f_ratio, p1_ex), (1.0e-3 * (1.0 - f_ratio), p2_ex)):
                    feed["As"] += amt
                    for i, e in enumerate(names):
                        feed[e] += amt * float(y_p[i])
                res = vg.evaluate_cvd_deposition_point(gas, [ss_tern], feed, t_k, p_tot, feed_mode="elements")
                self.assertFalse(res.is_single_phase_deposition)
                splits = sorted(
                    [(float(n_p), np.array([y_d[e] for e in names], dtype=np.float64)) for n_p, y_d in res.immiscible_phase_splits["ss"]],
                    key=lambda item: float(item[1][0]),
                )
                self.assertEqual(len(splits), 2)
                n_tot = splits[0][0] + splits[1][0]
                comp_err = float(
                    max(
                        np.max(np.abs(splits[0][1] - ref_pairs[0][0])),
                        np.max(np.abs(splits[1][1] - ref_pairs[1][0])),
                    )
                )
                ref_share0 = f_ratio if ref_pairs[0][1] else (1.0 - f_ratio)
                share_err = abs(splits[0][0] / n_tot - ref_share0)
                assert_falsifiable(
                    lambda err: within(err, 1.0e-2),  # analytic: Newton 3-component tie-line compositions match within 0.01
                    comp_err,
                    0.12,
                    what=f"V25-1 ternary tie-line composition omegas={omegas} f={f_ratio}",
                )
                assert_falsifiable(
                    lambda err: within(err, 1.0e-2),  # analytic: lever-rule phase mole share matches within 0.01
                    share_err,
                    0.25,
                    what=f"V25-1 ternary tie-line mole share omegas={omegas} f={f_ratio}",
                )

        # Control 1: miscible 3-component regular solution remains single-phase
        ss_misc = mg.SolidSolutionPhaseSpec(
            "ss",
            mg.SublatticePartitionSpec(
                "s", 1.0, names, {e: e for e in names},
                {e: g_vals[f"{e}As(s)"] for e in names},
                {("Ga", "In"): 0.04, ("Ga", "Al"): 0.04, ("In", "Al"): 0.04},
            ),
            {"As": 1.0},
        )
        y_m = np.array([0.4, 0.35, 0.25], dtype=np.float64)
        feed_m = {"Ar": 0.998, "As": 0.002, "Ga": 0.001 * y_m[0], "In": 0.001 * y_m[1], "Al": 0.001 * y_m[2]}
        r_misc = vg.evaluate_cvd_deposition_point(gas, [ss_misc], feed_m, t_k, p_tot, feed_mode="elements")
        self.assertTrue(r_misc.is_single_phase_deposition)
        self.assertNotIn("ss", r_misc.immiscible_phase_splits)

        # Control 2: binary (Ga, In)As regular-solution miscibility gap still splits cleanly
        bin_names = ("Ga", "In")
        gas_bin = vg.IdealGasMixtureModel([
            vg.GasSpeciesSpec(nm, stoich[nm], standard_gibbs_fn=lambda T, v=g_vals[nm]: v)
            for nm in ("Ga", "In", "As4", "Ar")
        ])
        ss_bin = mg.SolidSolutionPhaseSpec(
            "ss_bin",
            mg.SublatticePartitionSpec(
                "s", 1.0, bin_names, {e: e for e in bin_names},
                {e: g_vals[f"{e}As(s)"] for e in bin_names},
                {("Ga", "In"): 0.201},
            ),
            {"As": 1.0},
        )
        feed_b = {"Ar": 0.998, "As": 0.002, "Ga": 0.00055, "In": 0.00045}
        r_bin = vg.evaluate_cvd_deposition_point(gas_bin, [ss_bin], feed_b, t_k, p_tot, feed_mode="elements")
        self.assertFalse(r_bin.is_single_phase_deposition)
        self.assertEqual(len(r_bin.immiscible_phase_splits["ss_bin"]), 2)

    def test_wp46_replace_and_with_param_none_symmetry(self) -> None:
        # definition (WP46): dataclasses.replace(m, J=None) and m.with_param(..., None) restore defaults
        # symmetrically on both built and JSON-loaded specs; vector components raise ValueError.
        ss_built = eq.SpinModelSpec(
            family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open",
            J=0.65, Jz=1.35, J_prime=0.55,
        )
        ss_loaded = eq.SpinModelSpec.from_dict(json.loads(json.dumps(ss_built.to_dict())))
        for label, m in (("built", ss_built), ("loaded", ss_loaded)):
            m_rep_j = dataclasses.replace(m, J=None)
            m_wp_j = m.with_param("J", None)
            m_wp_jd = m.with_param("J_dimer", None)
            m_wp_jz = m.with_param("Jz", None)
            m_wp_ji = m.with_param("J_inter", None)
            for tag, spec, idx, expected in (
                ("replace(J=None)", m_rep_j, 0, 1.0),
                ("with_param('J', None)", m_wp_j, 0, 1.0),
                ("with_param('J_dimer', None)", m_wp_jd, 0, 1.0),
                ("with_param('Jz', None)", m_wp_jz, 1, 0.65),
                ("with_param('J_inter', None)", m_wp_ji, 2, 0.5),
            ):
                got = float(spec.resolved_frustrated_2d_couplings()[idx])
                assert_falsifiable(
                    lambda err: within(err, 1.0e-12),  # definition: None resets coupling to family default
                    abs(got - expected),
                    1.0,
                    what=f"WP46 {label} shastry_sutherland_2d {tag}",
                )

        # triangular_2d and tj_lattice built + loaded symmetry
        tri_built = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, bc_x="open", bc_y="open", J=0.4)
        tri_loaded = eq.SpinModelSpec.from_dict(json.loads(json.dumps(tri_built.to_dict())))
        for label, m in (("built", tri_built), ("loaded", tri_loaded)):
            for tag, spec in (("replace(J=None)", dataclasses.replace(m, J=None)), ("with_param('J', None)", m.with_param("J", None))):
                assert_falsifiable(
                    lambda err: within(err, 1.0e-12),  # definition: None restores triangular_2d default J=1.0
                    abs(float(spec.resolved_frustrated_2d_couplings()[0]) - 1.0),
                    0.6,
                    what=f"WP46 {label} triangular_2d {tag}",
                )

        tj_built = eq.SpinModelSpec(family="tj_lattice", l1=2, l2=2, J=0.0)
        tj_loaded = eq.SpinModelSpec.from_dict(json.loads(json.dumps(tj_built.to_dict())))
        for label, m in (("built", tj_built), ("loaded", tj_loaded)):
            for tag, spec in (("replace(J=None)", dataclasses.replace(m, J=None)), ("with_param('J', None)", m.with_param("J", None))):
                assert_falsifiable(
                    lambda err: within(err, 1.0e-12),  # definition: None restores tj_lattice default J=0.4
                    abs(float(spec.J) - 0.4),
                    0.4,
                    what=f"WP46 {label} tj_lattice {tag}",
                )

        # Vector component None raises clear ValueError
        with self.assertRaisesRegex(ValueError, "vector component"):
            ss_built.with_param("Bx", None)

    def test_one_of_jx_jy_with_explicit_zero_j(self) -> None:
        # definition (WP47/V24-2): J_dimer=0.0 is an explicit zero also when only one of Jx and Jy is given
        m = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, J_dimer=0.0, Jx=0.0)
        self.assertEqual(m.resolved_frustrated_2d_couplings()[0], 0.0)

    def test_model_family_is_not_optional(self) -> None:
        # definition (WP47/V26-1): family=None is rejected across constructor, replace, and from_dict
        with self.assertRaisesRegex(ValueError, "family"):
            eq.SpinModelSpec(family=None, l1=2, l2=2)
        m = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2)
        with self.assertRaisesRegex(ValueError, "family"):
            dataclasses.replace(m, family=None)
        with self.assertRaisesRegex(ValueError, "family"):
            eq.SpinModelSpec.from_dict({**json.loads(json.dumps(m.to_dict())), "family": None})


if __name__ == "__main__":
    unittest.main()
