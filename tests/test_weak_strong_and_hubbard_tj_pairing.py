# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for:
  1. `compare_hubbard_and_tj_strong_coupling`: Schrieffer-Wolff finite-U convergence of energy,
     2-hole pair-binding energy Delta_pair (O((t/U)^2) with 3-site terms vs O(t/U) without),
     and connected interlayer/intralayer superconducting pair correlations.
  2. `compare_weak_and_strong_pairing`: 5-solver bilayer d_{x^2-y^2} <-> s+- crossover across
     RPA, linearized Eliashberg, self-consistent FLEX, parent Hubbard ED, and derived t-J ED,
     plus multi-orbital Wannier (2-orbital Kanamori bilayer) RPA vs FermionGraphModel FTLM.
"""

from __future__ import annotations

import unittest

import numpy as np

from equipoise.abinitio import WannierTightBinding
from equipoise.effective_models import compare_hubbard_and_tj_strong_coupling
from equipoise.fluctuation_pairing import (
    compare_weak_and_strong_pairing,
    hubbard_kernel,
    kanamori_kernel,
)
from equipoise.multilayer_hubbard import MultilayerHubbardModel


def _two_orbital_bilayer_wtb(t_xy: float = 140.0, t_z_perp: float = 220.0, t_hyb: float = 35.0) -> WannierTightBinding:
    """Generic 4-orbital (2 orbitals x 2 layers) bilayer Wannier model."""
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    h_r = np.zeros((len(r_vecs), 4, 4), dtype=np.complex128)
    # Orbitals: (layer0_orb0, layer0_orb1, layer1_orb0, layer1_orb1)
    h_r[0] = np.array(
        [
            [0.0, 0.0, -30.0, 0.0],
            [0.0, 0.0, 0.0, -t_z_perp],
            [-30.0, 0.0, 0.0, 0.0],
            [0.0, -t_z_perp, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    hx_blk = np.array([[-t_xy, -t_hyb], [-t_hyb, -40.0]], dtype=np.complex128)
    hy_blk = np.array([[-t_xy, +t_hyb], [+t_hyb, -40.0]], dtype=np.complex128)
    hx = np.zeros((4, 4), dtype=np.complex128)
    hy = np.zeros((4, 4), dtype=np.complex128)
    hx[0:2, 0:2] = hx_blk
    hx[2:4, 2:4] = hx_blk
    hy[0:2, 0:2] = hy_blk
    hy[2:4, 2:4] = hy_blk
    h_r[1] = hx
    h_r[2] = hx.conj().T
    h_r[3] = hy
    h_r[4] = hy.conj().T
    return WannierTightBinding(
        num_wann=4,
        r_vectors=np.asarray(r_vecs, dtype=np.int64),
        ndegen=np.ones(len(r_vecs), dtype=np.int64),
        h_r_meV=h_r,
        orbital_labels=("L0_a", "L0_b", "L1_a", "L1_b"),
        orbital_site_indices=(0, 0, 1, 1),
        fermi_energy_meV=0.0,
    )


def _run_hubbard_to_tj_pair_binding_and_pairing_convergence() -> None:
    """2nd-order SW with 3-site terms gives O((t/U)^2) pair-binding order vs O(t/U) without, and monotone P_BA decay."""
    u_seq = (32.0, 64.0, 128.0, 256.0)
    res_3s = compare_hubbard_and_tj_strong_coupling(
        lx=2,
        ly=2,
        n_layers=2,
        t=1.0,
        t_perp=0.8,
        J_perp_bare=0.4,
        n_holes=2,
        U_sequence=u_seq,
        include_three_site=True,
        compute_pair_binding=True,
    )
    res_2s = compare_hubbard_and_tj_strong_coupling(
        lx=2,
        ly=2,
        n_layers=2,
        t=1.0,
        t_perp=0.8,
        J_perp_bare=0.4,
        n_holes=2,
        U_sequence=u_seq,
        include_three_site=False,
        compute_pair_binding=True,
    )

    # analytic: 2nd-order SW with 3-site terms has O(t^3/U^2) error for E_0 and Delta_pair; without 3-site terms O(t^2/U)
    assert abs(float(res_3s["energy_order"]) - 2.0) <= float(res_3s["energy_order_err"])
    assert abs(float(res_3s["pair_binding_order"]) - 2.0) <= float(res_3s["pair_binding_order_err"])
    assert abs(float(res_2s["pair_binding_order"]) - 2.0) > float(res_3s["pair_binding_order_err"])
    assert abs(float(res_2s["pair_binding_order"]) - 1.0) < 0.2

    # Monotonic convergence of connected interlayer s+- pair correlation P_BA^{conn} as U -> inf
    ba_errs = [float(pt["pair_interband_BA_conn_abs_err"]) for pt in res_3s["points"]]
    assert all(ba_errs[i + 1] < ba_errs[i] for i in range(len(ba_errs) - 1))
    ba_ref_hi = abs(float(res_3s["points"][-1]["pair_interband_BA_conn_hubbard"]))
    # analytic: undressed-operator O(t/U) residual is below 0.5% of signal at U/t = 256
    assert ba_errs[-1] < 0.005 * ba_ref_hi


def _run_weak_vs_strong_bilayer_five_solver_crossover() -> None:
    """RPA, Eliashberg, FLEX, Hubbard ED, and t-J ED all track the bilayer d_{x^2-y^2} -> s+- crossover."""
    # tuned: U=4.0 at t_perp=0.12t keeps weak and strong-coupling 2x2x2 clusters in the same d-wave regime;
    # at stronger U=6, 8, 12 on this 2x2x2 cluster, finite-size extended-s fluctuations compete with d-wave (X8-11).
    m_weak = MultilayerHubbardModel(
        2, 2, 2, bc_x="open", bc_y="open", t=1.0, t_prime=-0.15, t_perp=0.12, U=4.0, n_up=3, n_down=3
    )
    m_strong = MultilayerHubbardModel(
        2, 2, 2, bc_x="open", bc_y="open", t=1.0, t_prime=-0.15, t_perp=0.95, U=8.0, n_up=3, n_down=3
    )
    cmp_w = compare_weak_and_strong_pairing(
        m_weak,
        kT_rpa=8.0,
        alpha_stoner_target=0.90,
        nk_rpa=16,
        nk_fs=12,
        include_eliashberg=True,
        nk_eliashberg=12,
        n_matsubara=12,
        include_flex=True,
        flex_kernel=hubbard_kernel([0, 1], 240.0),
        nk_flex=(12, 12),
        n_freq_flex=24,
        include_tj=True,
        exact_dim_threshold=16,
        n_samples_ftlm=4,
        seed=42,
    )
    cmp_s = compare_weak_and_strong_pairing(
        m_strong,
        kT_rpa=8.0,
        alpha_stoner_target=0.90,
        nk_rpa=16,
        nk_fs=12,
        include_eliashberg=True,
        nk_eliashberg=12,
        n_matsubara=12,
        include_flex=True,
        flex_kernel=hubbard_kernel([0, 1], 360.0),
        nk_flex=(12, 12),
        n_freq_flex=24,
        include_tj=True,
        exact_dim_threshold=16,
        n_samples_ftlm=4,
        seed=43,
    )

    assert cmp_w["weak_methods_agree"] is True
    assert cmp_s["weak_methods_agree"] is True
    assert cmp_w["weak_dominant_regime"] == "d_wave_intralayer"
    assert cmp_s["weak_dominant_regime"] == "s_pm_interlayer"
    assert cmp_w["regimes_consistent"] is True
    assert cmp_s["regimes_consistent"] is True

    tj_w = cmp_w["strong_coupling"]["tj_ed"]
    tj_s = cmp_s["strong_coupling"]["tj_ed"]
    assert tj_w["pair_intralayer_parallel_disjoint_mean"] > tj_w["pair_interlayer_nonlocal_nn_mean"]
    assert tj_s["pair_interlayer_nonlocal_nn_mean"] > tj_s["pair_intralayer_parallel_disjoint_mean"]
    assert tj_s["pair_interband_BA_conn"] < tj_w["pair_interband_BA_conn"]


def _run_weak_vs_strong_multiorbital_wannier_kanamori_path() -> None:
    """Multi-orbital 2-orbital-per-site bilayer Wannier + Kanamori runs RPA alongside FermionGraphModel FTLM."""
    wtb = _two_orbital_bilayer_wtb()
    kern = kanamori_kernel(wtb.orbital_site_indices, U=800.0, J_hund=120.0)
    res = compare_weak_and_strong_pairing(
        wtb,
        kern,
        density=3.6,
        kT_rpa=15.0,
        alpha_stoner_target=0.85,
        nk_rpa=12,
        nk_fs=10,
        include_eliashberg=False,
        include_flex=False,
        cluster_shape=(2, 1),
        cluster_bc="open",
        cluster_temperature_K=150.0,
        exact_dim_threshold=16,
        n_samples_ftlm=6,
        seed=7,
    )

    assert res["weak_coupling"]["rpa"]["leading_channel"] != "none"
    cl = res["strong_coupling"]["cluster_ftlm"]
    # definition: 2x1 cells x 4 orbitals/cell = 8 orbitals, 4 physical sites
    assert cl["n_orbitals"] == 8
    assert cl["n_physical_sites"] == 4
    assert cl["mean_interlayer_rung_pair_conn"] is not None
    assert cl["mean_interlayer_rung_spin_corr"] is not None
    assert np.isfinite(float(cl["mean_interlayer_rung_pair_conn"]))
    assert float(cl["mean_interlayer_rung_spin_corr"]) < 0.0


class TestWeakStrongAndHubbardTjPairing(unittest.TestCase):
    def test_hubbard_to_tj_pair_binding_and_pairing_convergence(self) -> None:
        _run_hubbard_to_tj_pair_binding_and_pairing_convergence()

    def test_weak_vs_strong_bilayer_five_solver_crossover(self) -> None:
        _run_weak_vs_strong_bilayer_five_solver_crossover()

    def test_weak_vs_strong_multiorbital_wannier_kanamori_path(self) -> None:
        _run_weak_vs_strong_multiorbital_wannier_kanamori_path()


if __name__ == "__main__":
    unittest.main()
