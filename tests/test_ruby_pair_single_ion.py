# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Single-ion (spin-changing) part of the `Cr^3+` pair transition strengths and the `2nn` preset.

The reference is a closed form written here: for `D = Dg_exc = Delta_2E = 0` the spins `S` (ground) and `S*`
(excited), the orbital sign `t` (`tau_x = t/2`) and the exciton parity `p` are good quantum numbers, so level
energies and strengths follow from 6j symbols without any matrix.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np

from equipoise import ruby_pair as rpair
from equipoise.cross_check import _ruby_single_ion_strength_error
from equipoise.downfolding import ExcitedPairExchangeResult
from equipoise.single_ion import clebsch_gordan, wigner_6j
from equipoise.verification import assert_falsifiable, within, worst

HC_OVER_KB = 100.0 * 6.62607015e-34 * 299792458.0 / 1.380649e-23  # cm K, exact SI constants (2019)
PURE = {"D": 0.0, "Dg_exc": 0.0, "Delta_2E": 0.0}


def _strength(s_exc: int, s_gnd: int, rank: int = 1) -> float:
    """
    Strength `S* -> S` of a spin tensor of the given rank on the excited ion, summed over `M, M', q`, for one
    orbital state and one exciton parity. The factor 4 is the sum of all squared `<1/2 m; k q|3/2 M>`.
    """
    return 4.0 * (2 * s_gnd + 1) * (2 * s_exc + 1) * wigner_6j(1.5, s_gnd, 1.5, s_exc, 0.5, rank) ** 2


def _closed_form(spec: rpair.RubyPairSpec) -> list:
    """`(S, S*, p, excited energy, ground energy, total strength)` for every multiplet pair of a pure-spin pair."""
    rows = []
    for s_exc in (1, 2):
        for t in (1, -1):
            for p in (1, -1):
                e_exc = (
                    spec.E0_cm_inv
                    + (spec.J_a_cm_inv + 0.5 * t * spec.J_c_cm_inv) * 0.5 * (s_exc * (s_exc + 1) - 4.5)
                    + p * (spec.V_res_cm_inv + 0.5 * t * spec.V_res_x_cm_inv)
                )
                for s_gnd in range(4):
                    x = 0.5 * (s_gnd * (s_gnd + 1) - 7.5)
                    # Ground states are even under site exchange for S = 3, 1. [T_A, -P12 T_A] joins p = -1 to even states.
                    w = spec.dipole_weight_antisym if (p == -1) == (s_gnd % 2 == 1) else spec.dipole_weight_sym
                    # Exchange-induced part per state: 5/3 (S = 1) and 3 (S = 2), Delta S = 0 only
                    tms = {1: 5.0, 2: 15.0}[s_exc] if s_exc == s_gnd else 0.0
                    strength = w * (tms + 1.25 * spec.single_ion_strength * _strength(s_exc, s_gnd))
                    rows.append((s_gnd, s_exc, p, e_exc, spec.J_cm_inv * x + spec.j_cm_inv * x * x, strength))
    return rows


def _boltzmann(energies: np.ndarray, degeneracies: np.ndarray, t_k: float) -> tuple:
    b = np.exp(-(energies - energies.min()) * HC_OVER_KB / t_k)
    return b, float(np.sum(degeneracies * b))


def _closed_form_intensities(spec: rpair.RubyPairSpec, t_k: float) -> dict:
    """`{(S, S*, branch, rounded energy): (energy, emission, absorption)}` of every line with a strength above zero."""
    rows = _closed_form(spec)
    exc = {(r[1], r[2], r[3]) for r in rows}
    e_exc = np.array([e for _, _, e in exc])
    _, z_exc = _boltzmann(e_exc, np.array([2 * s + 1 for s, _, _ in exc]), t_k)
    gnd = {(r[0], r[4]) for r in rows}
    e_gnd = np.array([e for _, e in gnd])
    _, z_gnd = _boltzmann(e_gnd, np.array([2 * s + 1 for s, _ in gnd]), t_k)
    out = {}
    for s_gnd, s_exc, p, ee, eg, strength in rows:
        if strength > 1.0e-12:
            em = strength * math.exp(-(ee - e_exc.min()) * HC_OVER_KB / t_k) / z_exc
            ab = strength * math.exp(-(eg - e_gnd.min()) * HC_OVER_KB / t_k) / z_gnd
            out[(s_gnd, s_exc, "sym" if p == 1 else "antisym", round(ee - eg, 3))] = (ee - eg, em, ab)
    return out


def _line_error(model: rpair.RubyPairModel, reference: dict, t_k: float) -> float:
    """Largest intensity error relative to the strongest line; `inf` if the lists of lines differ."""
    got: dict = {}
    for ln in model.n_transitions(temperature_K=t_k):
        key = (ln["ground_S"], ln["excited_S"], ln["exciton_branch"], round(ln["energy_cm_inv"], 3))
        em, ab = got.get(key, (0.0, 0.0))
        got[key] = (em + ln["emission_intensity"], ab + ln["absorption_intensity"])
    if set(got) != set(reference):
        return math.inf
    scale = [max(v[i] for v in reference.values()) for i in (1, 2)]
    return float(worst([abs(got[k][i] - reference[k][i + 1]) / scale[i] for k in got for i in (0, 1)]))


def _pure_spec(**updates: float) -> rpair.RubyPairSpec:
    # Parameters unlike any preset; every multiplet has its own energy.
    base = rpair.RubyPairSpec(
        pair_type="pure", J_cm_inv=31.0, j_cm_inv=-1.7, D1_cm_inv=0.0, Dg_exc_cm_inv=0.0, Delta_2E_cm_inv=0.0,
        E0_cm_inv=14000.0, J_a_cm_inv=-21.0, J_c_cm_inv=-47.0, V_res_cm_inv=17.0, V_res_x_cm_inv=71.0,
        single_ion_strength=0.7,
    )
    return base.with_updates(updates)


class TestSingleIonOperator(unittest.TestCase):
    @staticmethod
    def _table(ops: dict) -> np.ndarray:
        """Strength `S* -> S` of sector-A operators for one orbital state, with spin projectors built here."""
        def projectors(s1: float, s2: float, spins: tuple) -> dict:
            m1, m2 = (np.arange(s, -s - 1.0, -1.0) for s in (s1, s2))
            out = {}
            for s in spins:
                v = np.array([[[clebsch_gordan(s1, s2, a, b, s, m) if abs(a + b - m) < 1e-9 else 0.0 for m in range(-s, s + 1)]
                               for b in m2] for a in m1]).reshape(m1.size * m2.size, 2 * s + 1)
                out[s] = v @ v.T
            return out

        gnd, exc = projectors(1.5, 1.5, (0, 1, 2, 3)), projectors(0.5, 1.5, (1, 2))
        blocks = [t[:, :8] for (sector, tau, _), t in ops.items() if sector == "A" and tau == 0]
        return np.array([[sum(np.sum(np.abs(gnd[s] @ t @ exc[se]) ** 2) for t in blocks) for s in range(4)] for se in (1, 2)])

    def test_strengths_follow_the_rank_one_6j(self) -> None:
        reference = np.array([[_strength(se, s) for s in range(4)] for se in (1, 2)])
        # analytic: 4 (2S+1)(2S*+1) {3/2 S 3/2; S* 1/2 1}^2 in closed fractions
        np.testing.assert_allclose(reference, [[1.0, 2.5, 2.5, 0.0], [0.0, 0.5, 2.5, 7.0]], atol=1.0e-13)

        rank2 = {}
        for q in range(-2, 3):
            v_q = np.array([[clebsch_gordan(0.5, 2, m, q, 1.5, mm) if abs(m + q - mm) < 1e-9 else 0.0 for m in (0.5, -0.5)]
                            for mm in (1.5, 0.5, -0.5, -1.5)])
            rank2[("A", 0, q)] = np.kron(np.kron(np.array([[1.0, 0.0]]), v_q), np.eye(4))
        # Negative control: a rank-2 tensor of the same total strength must be rejected.
        self.assertAlmostEqual(float(self._table(rank2).sum()), float(reference.sum()), places=12)
        assert_falsifiable(
            lambda ops: within(worst(np.abs(self._table(ops) - reference)), 1.0e-12 * 7.0),
            rpair._SINGLE_ION_OPS_16,
            rank2,
            what="rank-1 single-ion strengths",
        )

    def test_cross_check_component_rejects_a_rank_two_tensor(self) -> None:
        # definition: tolerance of the component check in the suite, 1e-10 of the largest strength 7
        assert_falsifiable(
            lambda rank: within(_ruby_single_ion_strength_error(rank), 1.0e-10 * 7.0), 1, 2, what="ruby single-ion strengths vs 6j"
        )

    def test_total_strength_is_r_times_the_exchange_total(self) -> None:
        # The sum over all states does not depend on the Hamiltonian, so the full 2nn parameters and a field are used.
        r = 0.37

        def passes(weights: tuple) -> bool:
            sol = rpair.RubyPairRegistry.get_model(
                "2nn", single_ion_strength=r, dipole_weight_sym=weights[0], dipole_weight_antisym=weights[1], b_ext_T=(0.6, -0.3, 4.0)
            ).solve()
            # analytic: 16 spin sum x 2 orbital states x 2 sites x 5/4 = 80 for the two weights summing to 2
            return within(abs(sol["single_ion_weight_matrix"].sum() - 80.0 * r), 1.0e-11 * 80.0) and within(
                abs(sol["delta_s0_weight_matrix"].sum() - 80.0), 1.0e-11 * 80.0
            )

        assert_falsifiable(passes, (1.0, 1.0), (1.0, 0.5), what="total strength")
        self.assertTrue(passes((0.0, 2.0)))
        one_site = rpair.RubyPairRegistry.get_model("2nn", single_ion_strength=r, homonuclear_resonance=False).solve()
        self.assertAlmostEqual(float(one_site["single_ion_weight_matrix"].sum()), 40.0 * r, places=10)
        self.assertAlmostEqual(float(one_site["delta_s0_weight_matrix"].sum()), 40.0, places=10)


class TestLinesAgainstClosedForm(unittest.TestCase):
    def test_line_list_and_intensities(self) -> None:
        for weights in ((0.0, 2.0), (1.0, 1.0), (0.4, 1.6)):
            spec = _pure_spec(dipole_weight_sym=weights[0], dipole_weight_antisym=weights[1])
            for t_k in (40.0, 300.0):
                reference = _closed_form_intensities(spec, t_k)
                for wrong in ({"single_ion_strength": 0.72}, {"dipole_weight_sym": weights[0] + 0.02}):
                    assert_falsifiable(
                        lambda sp: within(_line_error(rpair.RubyPairModel(sp), reference, t_k), 1.0e-9),
                        spec,
                        spec.with_updates(wrong),
                        what=f"line list, weights {weights}, {t_k} K",
                    )

    def test_line_parts_add_up_to_the_total(self) -> None:
        lines = rpair.RubyPairModel(_pure_spec()).n_transitions(temperature_K=100.0)
        self.assertEqual({(ln["excited_S"], ln["ground_S"]) for ln in lines}, {(1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3)})
        for ln in lines:
            self.assertAlmostEqual(ln["transition_weight"], ln["delta_s0_weight"] + ln["single_ion_weight"], places=12)
            if ln["ground_S"] != ln["excited_S"]:
                self.assertLess(ln["delta_s0_weight"], 1.0e-20)
                self.assertGreater(ln["single_ion_weight"], 0.1)

    def test_branching_centroid_manifold_and_labels_use_the_total(self) -> None:
        # Weights (0, 2): the lowest level (S* = 2, antisym) is dark without the single-ion part.
        spec = _pure_spec(dipole_weight_sym=0.0, dipole_weight_antisym=2.0)
        window, t_k = 30.0, 60.0

        # Both functions return: lowest bright level, highest bright level in the window, highest level in the window,
        # emission share of the window (times `window`), emission centroid; all in cm^-1.
        def reference(sp: rpair.RubyPairSpec) -> np.ndarray:
            rows = _closed_form(sp)
            bright = [r for r in rows if r[5] > 1.0e-12]
            low = min(r[3] for r in bright)
            em = [(r[3], r[3] - r[4], r[5] * math.exp(-(r[3] - low) * HC_OVER_KB / t_k)) for r in bright]
            total = sum(w for _, _, w in em)
            return np.array([
                low,
                max(r[3] for r in bright if r[3] - low <= window),
                max(r[3] for r in rows if r[3] - low <= window),
                window * sum(w for e, _, w in em if e - low <= window) / total,
                sum(wn * w for _, wn, w in em) / total,
            ])

        def from_model(sp: rpair.RubyPairSpec) -> np.ndarray:
            model = rpair.RubyPairModel(sp)
            evals = model.solve()["excited_evals_cm_inv"]
            table = model.excited_zpl_transition_table(temperature_K=t_k, window_cm_inv=window)
            bright = [float(evals[ln["excited_index"]]) for ln in table]
            manifold = model.to_rate_engine_excited_manifold(
                base_energy_expr="0", zpl_channel="Z", hot_channel="H", zpl_window_cm_inv=window, energy_unit="cm-1"
            )
            return np.array([
                min(bright),
                max(bright),
                float(evals[0]) + max(float(v["E"].split("+")[-1]) for v in manifold.values() if v["emits"] == "Z"),
                window * model.excited_zpl_branching_callable(window_cm_inv=window)(t_k, {}),
                float(model.predict_for_fit([t_k], {}, observable="emission_centroid_cm_inv")[0]),
            ])

        dark = spec.with_updates(single_ion_strength=0.0)
        self.assertGreater(reference(dark)[0] - reference(spec)[0], window)
        for good, bad in ((spec, dark), (dark, spec)):
            ref = reference(good)
            # The manifold energies are written with 8 decimals: 5e-9 cm^-1
            assert_falsifiable(
                lambda sp: within(worst(np.abs(from_model(sp) - ref)), 1.0e-9 * window), good, bad, what="uses of the total strength"
            )

        # Labels: strongest emission into each ground spin, S = 0 and 3 included; "low": lowest excited level.
        model = rpair.RubyPairModel(spec)
        lines = _closed_form_intensities(spec, 4.2)
        for s_gnd in range(4):
            want = max((v for k, v in lines.items() if k[0] == s_gnd), key=lambda v: v[1])[0]
            self.assertAlmostEqual(model._match_line_or_level_label_cm_inv(f"N(S={s_gnd})"), want, places=8)
        self.assertAlmostEqual(
            model._match_line_or_level_label_cm_inv("N_main"), max(lines.values(), key=lambda v: v[1])[0], places=8
        )
        low = min((r for r in _closed_form(spec) if r[0] == 1 and r[5] > 1.0e-12), key=lambda r: r[3])
        self.assertAlmostEqual(model._match_line_or_level_label_cm_inv("N(low,S=1)"), low[3] - low[4], places=8)
        with self.assertRaises(KeyError):
            model._match_line_or_level_label_cm_inv("N(antisym,S=2)")


class TestSecondNeighbourPreset(unittest.TestCase):
    @staticmethod
    def _groups(model: rpair.RubyPairModel, key: str, t_k: float = 4.2, floor: float = 1.0e-6) -> dict:
        """Intensity by `(ground S, wavelength in 0.1 nm steps)`, relative to the sum, above `floor`."""
        lines = model.n_transitions(temperature_K=t_k)
        total = sum(ln[key] for ln in lines)
        out: dict = {}
        for ln in lines:
            k = (ln["ground_S"], round(ln["wavelength_nm"], 1))
            out[k] = out.get(k, 0.0) + ln[key] / total
        return {k: v for k, v in out.items() if v > floor}

    def test_parity_rule(self) -> None:
        def passes(weights: tuple) -> bool:
            model = rpair.RubyPairRegistry.get_model("2nn", dipole_weight_sym=weights[0], dipole_weight_antisym=weights[1])
            pairs = {(ln["exciton_branch"], ln["ground_S"]) for ln in model.n_transitions(temperature_K=77.0, min_weight=1.0e-20)}
            return pairs == {("antisym", 3), ("antisym", 1), ("sym", 2), ("sym", 0)}

        spec = rpair.RubyPairRegistry.get_spec("2nn")
        assert_falsifiable(passes, (spec.dipole_weight_sym, spec.dipole_weight_antisym), (1.0, 1.0), what="parity rule")

    def test_two_emission_lines_at_4k(self) -> None:
        model = rpair.RubyPairRegistry.get_model("2nn")
        # calibrated: the excited parameters were chosen on these two lines (input check, not a test of the model).
        # ref: Kisliuk et al., Phys. Rev. 184, 367 (1969), Table III: emission at 4 K only at 745.2 nm (S = 3) and 721.4 nm (S = 1)
        self.assertEqual(set(self._groups(model, "emission_intensity")), {(3, 745.2), (1, 721.4)})
        without = rpair.RubyPairRegistry.get_model("2nn", single_ion_strength=0.0)
        self.assertNotIn((3, 745.2), self._groups(without, "emission_intensity"))  # calibrated: same line as above
        # The excited parameters drop out of the separation of the two lines: it tests J and j of the paper alone.
        sep = model._match_line_or_level_label_cm_inv("N(S=1)") - model._match_line_or_level_label_cm_inv("N(S=3)")
        # ref: 7214 and 7452 A (air) of Table III; 1 A is 1.9 cm^-1
        observed = [1.0e7 / (1.00028 * wl) for wl in (721.4, 745.2)]
        self.assertAlmostEqual(sep, observed[0] - observed[1], delta=2.0)

    def test_lowest_level_label_takes_the_strongest_line(self) -> None:
        # In a field along c the lowest excited level is S* = 2, M = -2. A rank-1 tensor takes it to S = 3 with
        # M = -3, -2, -1 in the ratio 15 : 5 : 1, so the label must give the line to M = -3.
        model = rpair.RubyPairRegistry.get_model("2nn", b_ext_T=(0.0, 0.0, 1.0))
        exc = model.excited_levels()[0]
        self.assertAlmostEqual(exc["M_S"], -2.0, places=9)
        ground = {round(lv["M_S"]): lv["energy_cm_inv"] for lv in model.ground_levels() if lv["S_nearest"] == 3}
        got = model._match_line_or_level_label_cm_inv("N(low,S=3)")
        assert_falsifiable(
            lambda m_s: within(abs(got - (exc["energy_cm_inv"] - ground[m_s])), 1.0e-6), -3, -2, what="strongest line of the lowest level"
        )

    def test_intensity_ratio_of_pure_spin_states_is_one_to_fourteen(self) -> None:
        # S* = 2 -> S = 1 and 3: strengths 1/2 and 7, whatever R is; the exchange-induced part is parity-forbidden.
        def ratio(updates: dict) -> float:
            g = self._groups(rpair.RubyPairRegistry.get_model("2nn", **updates), "emission_intensity")
            s1, s3 = (sum(v for k, v in g.items() if k[0] == s) for s in (1, 3))
            return s1 / s3

        for r in (0.25, 4.0):
            assert_falsifiable(
                lambda upd: within(abs(ratio({"single_ion_strength": r, **upd}) - 1.0 / 14.0), 1.0e-9),
                PURE,
                {},  # Delta_2E mixes S* = 1 into the emitting level and changes the ratio
                what="line ratio of pure spin states",
            )

    def test_absorption_from_the_singlet_ground_state(self) -> None:
        # analytic: from S = 0 only S* = 1 (sym): strength 1 x weight 2 x 2 orbital states x 5/4 R = 5 R. The axial
        # term D mixes S = 2 into the ground state (amplitude ~ D / 382 cm^-1), which stays far below 1e-4.
        def absorbed(r: float) -> float:
            model = rpair.RubyPairRegistry.get_model("2nn", single_ion_strength=r)
            return sum(ln["absorption_intensity"] for ln in model.n_transitions(temperature_K=4.2, min_weight=1.0e-12))

        for r in (0.3, 1.0):
            assert_falsifiable(lambda x: within(abs(absorbed(x) - 5.0 * r), 1.0e-4 * 5.0 * r), r, 1.01 * r, what="4 K absorption")


class TestDefaultsAndValidation(unittest.TestCase):
    def test_other_presets_keep_the_exchange_part_alone(self) -> None:
        for name in ("1nn", "3nn", "4nn"):
            model = rpair.RubyPairRegistry.get_model(name)
            sp = model.spec
            self.assertEqual((sp.dipole_weight_sym, sp.dipole_weight_antisym, sp.single_ion_strength), (1.0, 1.0, 0.0))
            sol = model.solve()
            self.assertTrue(np.array_equal(sol["transition_weight_matrix"], sol["delta_s0_weight_matrix"]))
            self.assertFalse(np.any(sol["single_ion_weight_matrix"]))

    def test_negative_or_non_finite_strengths_are_refused(self) -> None:
        for name in ("dipole_weight_sym", "dipole_weight_antisym", "single_ion_strength"):
            for bad in (-1.0e-3, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    rpair.RubyPairSpec(**{name: bad})
                with self.assertRaises(ValueError):
                    rpair.RubyPairModel({"pair_type": "2nn", name: bad})
            self.assertEqual(getattr(rpair.RubyPairSpec(**{name: 0.0}), name), 0.0)

    def test_downfolding_to_ruby_pair_spec_sets_2nn_inversion_weights(self) -> None:
        gnd = SimpleNamespace(
            exchange_tensor_meV=10.0 * np.eye(3, dtype=np.float64),
            J_biquadratic_meV=-1.0,
            mean_energy_shift_meV=0.0,
        )
        z16 = np.zeros((16, 16), dtype=np.complex128)
        exc = ExcitedPairExchangeResult(
            bond_label="2nn_test",
            method_used="second_order_sw",
            cluster_hilbert_dim=924,
            sector_dim=16,
            total_target_dim=32,
            hopping_matrix_meV=np.zeros((3, 3), dtype=np.float64),
            effective_hamiltonian_meV=np.zeros((32, 32), dtype=np.complex128),
            block_EG_meV=z16,
            block_GE_meV=z16,
            resonant_transfer_block_meV=z16,
            eigenvalues_rel_meV=np.zeros(32, dtype=np.float64),
            excitation_origin_meV=1700.0,
            delta_2E_meV=3.6,
            J_exc_isotropic_meV=-3.0,
            J_exc_orbital_diff_meV=0.0,
            V_res_scalar_meV=3.0,
            V_res_rms_meV=3.0,
            certificate=None,  # type: ignore[arg-type]
        )
        sp_2nn = exc.to_ruby_pair_spec(gnd, pair_type="2nn")  # type: ignore[arg-type]
        sp_4nn = exc.to_ruby_pair_spec(gnd, pair_type="4nn")  # type: ignore[arg-type]
        self.assertEqual((sp_2nn.dipole_weight_sym, sp_2nn.dipole_weight_antisym), (0.0, 2.0))
        self.assertEqual((sp_4nn.dipole_weight_sym, sp_4nn.dipole_weight_antisym), (1.0, 1.0))

    def test_low_t_radiative_rate_scale_matches_A_rad_and_3nn_preset_accuracy(self) -> None:
        # analytic (X7M-3 / V18-68): low-T thermal average of per-level radiative rates must equal A_rad_per_s
        a_rad = 1000.0
        m = rpair.RubyPairRegistry.get_model("4nn")
        man = m.to_rate_engine_excited_manifold(
            base_energy_expr="0", A_rad_per_s=a_rad, zpl_channel="N2", hot_channel="N2_hot"
        )
        e_k = np.array([float(str(v["E"]).split("+")[-1]) for v in man.values()], dtype=np.float64)
        g_lvl = np.array([float(v.get("g", 1.0)) for v in man.values()], dtype=np.float64)
        a_lvl = np.array([float(v["A_rad"]) for v in man.values()], dtype=np.float64)
        w_boltz = g_lvl * np.exp(-(e_k - e_k.min()) / 4.2)
        a_avg = float(np.sum(w_boltz * a_lvl) / np.sum(w_boltz))
        assert_falsifiable(
            lambda rate: within(abs(rate - a_rad) / a_rad, 0.05),
            a_avg,
            0.3 * a_rad,
            what="4nn low-T thermal radiative rate scale vs A_rad_per_s",
        )
        # ref: Kisliuk et al. (1969) / v0.18.0 3nn preset E0=14256.22, J_a=-56.23, V_res=-7.01 cm^-1 (V18-71)
        sp_3nn = rpair.RubyPairRegistry.get_spec("3nn")
        self.assertAlmostEqual(float(sp_3nn.E0_cm_inv), 14256.22, places=2)  # ref: v0.18.0 3nn preset
        self.assertAlmostEqual(float(sp_3nn.J_a_cm_inv), -56.23, places=2)  # ref: v0.18.0 3nn preset
        self.assertAlmostEqual(float(sp_3nn.V_res_cm_inv), -7.01, places=2)  # ref: v0.18.0 3nn preset


if __name__ == "__main__":
    unittest.main()
