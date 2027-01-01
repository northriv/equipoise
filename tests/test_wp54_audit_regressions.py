# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP54 (V32-1 to V32-57) across physics solvers, C++20 kernels, and verification invariants.

Every numerical expectation is derived from an analytic formula, a definition, literature,
or an independent exact calculation written directly in this file.
"""

from __future__ import annotations

import inspect
import itertools
import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import cef_superposition as cs
from equipoise import pulsed_odmr as po
from equipoise import thermal_hall as th
from equipoise.abinitio import WannierTightBinding
from equipoise.bec_qcp import Quasi2DMagnonBECModel, exact_honeycomb_cluster_thermodynamics
from equipoise.boson import BoseHubbardChain, run_bose_hubbard_mps
from equipoise.charge_neutrality import ChargeStateDefect, solve_charge_neutrality
from equipoise.frame_benchmark import FrameCandidateSpec, benchmark_frames
from equipoise.frames import GaussianOrbitalFrame
from equipoise.kitaev import KitaevHoneycombModel
from equipoise.kitaev3d import KitaevHyperhoneycomb3D
from equipoise.lab import QuantumLatticeModelSpec, SpinModelSpec, run_experiment
from equipoise.lattice_graph import CrystalSpinGraph
from equipoise.lswt import (
    LinearSpinWaveModel,
    build_honeycomb_jkgamma_crystal_lswt,
    build_triangular_3sublattice_crystal_lswt,
    run_lswt_experiment,
)
from equipoise.metts import run_metts_thermodynamics
from equipoise.resonance import ODMRProbe
from equipoise.sectors import InterSectorOperator, SectorDecomposition, SectorResolvedThermalSolver
from equipoise.single_ion import project_low_energy_multiplet, solve_single_ion
from equipoise.spin1 import Spin1HaldaneChain
from equipoise.spin_orbit_pairing import SpinorTightBinding, run_spinful_nambu_bdg
from equipoise.stm import Snapshot
from equipoise.symmetry import SymmetryReducedSolver
from equipoise.units import KB_MEV_PER_K, MUB_MEV_PER_T

_S0 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SZ = np.diag([1.0, -1.0]).astype(np.complex128)
_ISY = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)


def _dense_spins(n_sites: int, spin_s: float = 0.5) -> list[list[np.ndarray]]:
    d = int(round(2.0 * spin_s + 1.0))
    m = spin_s - np.arange(d)
    sp = np.zeros((d, d), dtype=np.complex128)
    for k in range(d - 1):
        sp[k, k + 1] = math.sqrt(spin_s * (spin_s + 1.0) - m[k + 1] * (m[k + 1] + 1.0))
    ops = ((sp + sp.T) * 0.5, (sp - sp.T) / 2j, np.diag(m).astype(np.complex128))
    out: list[list[np.ndarray]] = []
    for i in range(n_sites):
        left = np.eye(d**i, dtype=np.complex128)
        right = np.eye(d ** (n_sites - 1 - i), dtype=np.complex128)
        out.append([np.kron(np.kron(left, op), right) for op in ops])
    return out


def _bose_exact_evals(L: int, N: int, n_max: int, t: float, U: float, V: float, bc: str = "open") -> np.ndarray:
    states = [c for c in itertools.product(range(n_max + 1), repeat=L) if sum(c) == N]
    idx = {c: i for i, c in enumerate(states)}
    H = np.zeros((len(states), len(states)), dtype=np.float64)
    bonds = [(i, i + 1) for i in range(L - 1)] + ([(L - 1, 0)] if bc == "periodic" else [])
    for c, i in idx.items():
        H[i, i] = 0.5 * U * sum(x * (x - 1) for x in c) + V * sum(c[a] * c[b] for a, b in bonds)
        for a, b in bonds + [(b, a) for a, b in bonds]:
            if c[b] > 0 and c[a] < n_max:
                d = list(c)
                d[b] -= 1
                d[a] += 1
                H[idx[tuple(d)], i] -= t * math.sqrt(c[b] * (c[a] + 1))
    return np.linalg.eigvalsh(H)


def _hubbard_exact_gs(
    L: int,
    bonds: list[tuple[int, int]],
    t: float,
    U: float,
    n_up: int,
    n_down: int,
    *,
    hole: int | None = None,
) -> float:
    sites = [i for i in range(L) if i != hole]

    def _one_spin(n: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
        basis = list(itertools.combinations(sites, n))
        ix = {x: k for k, x in enumerate(basis)}
        T = np.zeros((len(basis), len(basis)), dtype=np.float64)
        for x in basis:
            for p, q in bonds + [(b, a) for a, b in bonds]:
                if p in x and q not in x:
                    y = list(x)
                    y[y.index(p)] = q
                    order = np.argsort(y)
                    sgn = round(np.linalg.det(np.eye(n)[order])) if n else 1
                    T[ix[tuple(sorted(y))], ix[x]] -= t * sgn
        return basis, T

    ba, ha = _one_spin(n_up)
    bb, hb = _one_spin(n_down)
    H = (
        np.kron(ha, np.eye(len(bb)))
        + np.kron(np.eye(len(ba)), hb)
        + np.diag([U * len(set(x) & set(y)) for x in ba for y in bb])
    )
    return float(np.linalg.eigvalsh(H)[0])


def _g_vectors(lat: np.ndarray, n: int) -> np.ndarray:
    m = np.arange(-n, n + 1)
    grid = np.stack(np.meshgrid(m, m, m, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.any(grid != 0, axis=1)]
    return grid @ (2.0 * np.pi * np.linalg.inv(lat).T)


class TestWP54SpinWaveThermalHallAndBEC(unittest.TestCase):
    def test_v32_1_bdg_strong_attraction_selects_global_minimum(self) -> None:
        t, U, mu, kt, h = 100.0, 750.0, -100.0, 3.0, 193.0
        n = 12
        hops = {
            (0, 0): -h * _SZ,
            (1, 0): -t * _S0,
            (-1, 0): -t * _S0,
            (0, 1): -t * _S0,
            (0, -1): -t * _S0,
        }
        wtb = WannierTightBinding(
            num_wann=2,
            r_vectors=np.array([(*r, 0) for r in hops]),
            ndegen=np.ones(len(hops), dtype=int),
            h_r_meV=np.array(list(hops.values()), dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["o0", "o1"],
            spinor=True,
        )
        stb = SpinorTightBinding(wtb=wtb, num_spatial_orbitals=1, spatial_site_indices=(0,), spatial_orbital_labels=("p0",))
        res = run_spinful_nambu_bdg(stb, pairing_u_attr_meV=U, nk=n, kT=kt, mu=mu, max_iter=800)
        got_gap = complex(res.delta_k[0, 0][0, 1])

        k = np.arange(n) / n
        H = np.zeros((n, n, 2, 2), dtype=np.complex128)
        for (rx, ry), mat in hops.items():
            H += np.exp(2j * np.pi * (k[:, None] * rx + k[None, :] * ry))[..., None, None] * mat
        h_k = H - mu * np.eye(2)
        hole = -np.swapaxes(np.roll(h_k[::-1, ::-1], (1, 1), (0, 1)), -1, -2)

        def _omega(d: complex) -> float:
            bdg = np.zeros((n, n, 4, 4), dtype=np.complex128)
            bdg[..., :2, :2] = h_k
            bdg[..., 2:, 2:] = hole
            bdg[..., :2, 2:] = d * _ISY
            bdg[..., 2:, :2] = (d * _ISY).conj().T
            ev = np.linalg.eigvalsh(bdg)
            return float(-0.5 * kt * np.logaddexp(0.0, -ev / kt).sum(-1).mean() + abs(d) ** 2 / U)

        e0 = _omega(0.0)
        grid_e = [_omega(d) - e0 for d in np.linspace(0.0, 0.55 * U, 34)]
        # definition: BdG solver selects the global free-energy minimum, not the metastable normal state
        self.assertLessEqual(_omega(got_gap) - e0, min(grid_e) + 1.0e-3 * abs(min(grid_e)))
        self.assertGreater(abs(got_gap), 100.0)

    def test_v32_2_to_6_lswt_v_state_mesh_ins_anisotropy_and_detailed_balance(self) -> None:
        # V32-2: triangular V-state angles
        J, S, m = 1.5, 1.0, 2.0
        ca = (m * m + 3.0) / (4.0 * m)
        cb = (m * m - 3.0) / (2.0 * m)
        _, n_v = build_triangular_3sublattice_crystal_lswt(J_meV=J, field_z_meV=3.0 * J * S * m, spin_s=S, state="V")
        # analytic: 2 cos(a) + cos(b) = h/(3JS) and 2 sin(a) = sin(b)
        np.testing.assert_allclose(np.sort(n_v[:, 2]), np.sort([ca, ca, cb]), atol=1.0e-6)

        # V32-3: uniform BZ mesh for energy & ordered moment
        sp_sq = CrystalSpinGraph.from_unit_cell(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0]],
            [(0, 0, (1, 0), 1.0), (0, 0, (0, 1), 1.0)],
            shape=(4, 4),
            bc="periodic",
        ).to_spec()
        r_sq = run_lswt_experiment(sp_sq)
        # ref: linear spin-wave theory on 2D square S=1/2 Heisenberg AFM (e0/J = -0.65795, m = 0.3034)
        self.assertAlmostEqual(r_sq["energy_per_spin"], -0.65795, delta=1.0e-3)
        self.assertGreater(r_sq["mean_ordered_spin_length_t0"], 0.301)
        self.assertLess(r_sq["mean_ordered_spin_length_t0"], 0.325)

        sp_tri = SpinModelSpec(family="triangular_2d", l1=3, l2=3, J=1.0, boundary="torus")
        r_tri = run_lswt_experiment(sp_tri)
        # ref: linear spin-wave theory on 2D triangular S=1/2 Heisenberg AFM (e0/J = -0.53880, m = 0.2387)
        self.assertAlmostEqual(r_tri["energy_per_spin"], -0.53880, delta=1.0e-3)
        self.assertGreater(r_tri["mean_ordered_spin_length_t0"], 0.236)
        self.assertLess(r_tri["mean_ordered_spin_length_t0"], 0.260)

        # V32-4: cubic-frame INS polarization projector for isotropic FM along c*
        g = 2.1
        mod_fm, n_fm = build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-1.2, K_meV=0.0, Gamma_meV=0.0, J3_meV=0.0, field_tesla=5.0, theta_deg=0.0, g_ab=g, g_c=g, spin_s=0.5
        )
        qs = np.array([[1.0, 0.0, 0.0], [0.5, 0.8, 0.0], [-0.7, 0.4, 0.0]])
        ins_w = np.asarray(mod_fm.solve_spectrum(qs, spin_dirs=n_fm)["ins_unpolarized_mode_weights_muB2"]).sum(axis=1)
        # analytic: isotropic FM with field along c* gives g^2 S / 2 for every in-plane q
        np.testing.assert_allclose(ins_w, np.full(3, g * g * 0.5 / 2.0), rtol=1.0e-6)

        # V32-5: classical_large_s single-ion anisotropy energy vs exact ED
        S_big, K_an, h_x = 10.0, 1.5, 55.0
        ms = np.arange(S_big, -S_big - 1.0, -1.0)
        sp_m = np.diag(np.sqrt(S_big * (S_big + 1.0) - ms[1:] * (ms[1:] + 1.0)), 1)
        ex_e0 = float(np.linalg.eigvalsh(K_an * np.diag(ms * ms) - h_x * 0.5 * (sp_m + sp_m.T))[0])
        lswt_an = LinearSpinWaveModel(
            1,
            [],
            spin_lengths=S_big,
            onsite_anisotropy_meV=np.diag([0.0, 0.0, K_an]),
            eff_field_meV=(h_x, 0.0, 0.0),
            single_ion_renormalization="classical_large_s",
        )
        e_lswt = lswt_an.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=[[1.0, 0.0, 0.0]])["lswt_ground_energy_per_spin_meV"]
        # ref: exact diagonalization of single spin S=10 with K Sz^2 - h Sx
        self.assertAlmostEqual(e_lswt, ex_e0, delta=0.1 * K_an)

        # V32-6: detailed balance
        w0, T0 = 1.1, 15.0
        m1 = LinearSpinWaveModel(1, [], spin_lengths=0.5, eff_field_meV=(0.0, 0.0, w0))
        I_pm = np.asarray(
            m1.solve_spectrum([[0.0, 0.0, 0.3]], spin_dirs=[[0.0, 0.0, 1.0]], temperature_K=T0, omega_grid_meV=[-w0, w0])[
                "ins_intensity_muB2_per_meV"
            ]
        )[0]
        # analytic: detailed balance I(-w) / I(+w) = exp(-w / kB T)
        self.assertAlmostEqual(I_pm[0] / I_pm[1], math.exp(-w0 / (KB_MEV_PER_K * T0)), delta=1.0e-3)

    def test_v32_7_to_9_bec_nmr_continuity_and_bkt(self) -> None:
        # V32-7: 35Cl 1/T1 g-factor prefactor & low-gap NaN refusal below H_s
        m2d = Quasi2DMagnonBECModel(J_perp_meV=0.0)
        hbar_meV_s = 6.582119569e-13
        T, gap = 0.40, 0.09
        # analytic: pi hbar (gamma_n A g)^2 rho^2 kB T / (exp(Delta/kT) - 1)
        rhs = (
            math.pi
            * hbar_meV_s
            * (2.0 * math.pi * 4.1765e6 * m2d.cl35_hyperfine_offdiag_T_per_muB * m2d.g_field) ** 2
            * m2d.dos_2d_band_edge_per_meV**2
            * KB_MEV_PER_K
            * T
            / math.expm1(gap / (KB_MEV_PER_K * T))
        )
        got_t1 = m2d.cl35_nmr_t1_rate_s_inv(T, 6.2, gap)
        # definition: matches analytical free-magnon density-correlation rate within 15%
        self.assertLess(abs(got_t1 / rhs - 1.0), 0.15)
        m3d = Quasi2DMagnonBECModel()
        # definition: direct call refuses uncondensed low-gap regime below saturation with NaN
        self.assertTrue(math.isnan(m3d.cl35_nmr_t1_rate_s_inv(1.1, 4.80, 1.0e-6, 0.0)))

        # V32-8: continuity across J_perp -> 0 and H -> H_s + 12-site ED check
        m_eps = Quasi2DMagnonBECModel(J_perp_over_J=1.0e-12)
        T_c, H_c = 2.5, 5.0
        n_eps = 0.5 - m_eps.point_state(T_c, H_c).spin_polarization
        n_zero = 0.5 - m2d.point_state(T_c, H_c).spin_polarization
        n_ed = 0.5 - exact_honeycomb_cluster_thermodynamics([T_c], [H_c], l1=3)["magnetization_muB_per_ion"][0][0] / 3.68
        # definition: magnon density is continuous as J_perp -> 0+
        self.assertLess(abs(n_eps - n_zero), 0.01 * n_zero)
        # ref: 12-site honeycomb exact diagonalization
        self.assertLess(abs(n_eps - n_ed), 0.10 * n_ed)
        chi_lo = m3d.point_state(T_c, m3d.saturation_field_T - 0.02).dM_dH_muB_per_T
        chi_hi = m3d.point_state(T_c, m3d.saturation_field_T + 0.02).dM_dH_muB_per_T
        # analytic: thermodynamic dM/dH is smooth across H_s above Tc
        self.assertLess(abs(chi_lo / chi_hi - 1.0), 0.06)

        # V32-9: Prokof'ev-Ruebenacker-Svistunov BKT formula without extra 2*pi
        H_bkt = m3d.saturation_field_T - 0.35
        t_bkt = m3d.estimate_2d_bkt_temperature_K(H_bkt)
        g_dim = 2.0 * math.pi * m3d.dos_2d_band_edge_per_meV * m3d.effective_2d_t_matrix_u_meV(t_bkt, H_bkt)
        # ref: Prokof'ev, Ruebenacker & Svistunov, PRL 87, 270402 (2001)
        t_ref = math.pi * m3d.g_mub_meV_per_T * (m3d.saturation_field_T - H_bkt) / (g_dim * math.log(13.2 / g_dim)) / KB_MEV_PER_K
        self.assertAlmostEqual(t_bkt / t_ref, 1.0, delta=0.01)

    def test_v32_10_11_36_thermal_hall_cell_invariance_mesh_and_spacing(self) -> None:
        # V32-36: invariance under shifting atom B by a lattice vector
        mod, n_dir = build_honeycomb_jkgamma_crystal_lswt(
            J_meV=-0.5, K_meV=-5.0, Gamma_meV=2.5, J3_meV=0.5, field_tesla=14.0, theta_deg=60.0, phi_deg=0.0
        )
        T_arr = np.array([5.5, 8.5, 13.0, 20.0])
        k1 = th.compute_magnon_thermal_hall(mod, T_arr, spin_dirs=n_dir, nk=48).kappa_xy_over_T_over_kappa0
        pos0 = np.asarray(mod.sublattice_positions).copy()
        mod.sublattice_positions = pos0.copy()
        mod.sublattice_positions[1, :2] -= np.asarray(mod.lattice_vectors)[1, :2]
        k2 = th.compute_magnon_thermal_hall(mod, T_arr, spin_dirs=n_dir, nk=48).kappa_xy_over_T_over_kappa0
        mod.sublattice_positions = pos0
        # analytic: shifting basis atom by a lattice vector cannot change bulk kappa_xy
        np.testing.assert_allclose(k1, k2, atol=1.0e-10)

        # V32-10: default mesh either agrees with 1/nk^2 extrapolation within 2% or emits convergence warning
        r_def = th.compute_magnon_thermal_hall(mod, [8.0, 15.0, 30.0], spin_dirs=n_dir)
        k32 = np.asarray(th.compute_magnon_thermal_hall(mod, [8.0, 15.0, 30.0], spin_dirs=n_dir, nk=32).kappa_xy_over_T_over_kappa0)
        k64 = np.asarray(th.compute_magnon_thermal_hall(mod, [8.0, 15.0, 30.0], spin_dirs=n_dir, nk=64).kappa_xy_over_T_over_kappa0)
        k_ext = (4.0 * k64 - k32) / 3.0
        rel_err = float(np.max(np.abs(np.asarray(r_def.kappa_xy_over_T_over_kappa0) - k_ext)) / np.max(np.abs(k_ext)))
        # definition: default mesh accuracy is within 2% of Richardson extrapolation or warns on nk
        self.assertTrue(rel_err < 0.02 or any(("converge" in w or "nk" in w) for w in r_def.warnings))

        # V32-11: SrCu2(BO3)2 c/2 spacing & open-cluster length-unit invariance
        d_def = inspect.signature(th.ShastrySutherlandTriplonThermalHall.__init__).parameters["interlayer_spacing_angstrom"].default
        # ref: SrCu2(BO3)2 c = 6.65 A with two CuBO3 layers per unit cell (c/2 = 3.325 A)
        self.assertAlmostEqual(float(d_def), 3.325, delta=0.05)
        J_mat = -np.eye(3) + np.array([[0.0, 0.3, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(0.75)]])
        v1 = th.compute_open_cluster_kubo_thermal_hall(coords, [(0, 1, J_mat), (1, 2, J_mat), (2, 0, J_mat)], [6.0], eff_field_meV=(0.0, 0.0, 0.4)).two_me_over_T_over_kappa0[0]
        v2 = th.compute_open_cluster_kubo_thermal_hall(coords * 0.4, [(0, 1, J_mat), (1, 2, J_mat), (2, 0, J_mat)], [6.0], eff_field_meV=(0.0, 0.0, 0.4)).two_me_over_T_over_kappa0[0]
        # analytic: 2D cluster thermal Hall conductance is invariant under coordinate rescaling
        self.assertAlmostEqual(v2 / v1, 1.0, delta=1.0e-6)


class TestWP54BosonMETTSODMRAndDefects(unittest.TestCase):
    def test_v32_12_14_16_bose_hubbard_metts_and_snapshot(self) -> None:
        # V32-12: neutral_gap in Bose-Hubbard chain (Python & run_experiment)
        w = _bose_exact_evals(6, 6, 3, 1.0, 10.0, 0.0, "open")
        r_py = BoseHubbardChain(6, bc="open", n_max=3, n_bosons=6, t=1.0, U=10.0).exact_sector_ed()
        r_exp = run_experiment(QuantumLatticeModelSpec(family="bose_hubbard_1d", n_sites=6, U=10.0, n_max=3, n_bosons=6), solver="ed")
        # ref: exact diagonalization of 6-site Bose-Hubbard chain in N=6 sector
        self.assertAlmostEqual(r_py["neutral_gap"], float(w[1] - w[0]), delta=1.0e-4)
        self.assertAlmostEqual(r_exp["observables"]["neutral_gap"], float(w[1] - w[0]), delta=1.0e-4)

        # V32-14: cdw_insulator label, large-mu fixed-N DMRG, and ideal gas t < 0
        r_cdw = BoseHubbardChain(10, bc="open", n_max=1, n_bosons=5, t=1.0, V=12.0).exact_sector_ed()
        # ref: hard-core bosons at half filling with V > 2t form a CDW insulator
        self.assertEqual(r_cdw["phase_diagnosis"], "cdw_insulator")
        r_mu = run_bose_hubbard_mps(BoseHubbardChain(6, n_max=3, n_bosons=6, t=1.0, U=2.0, mu=35.0), chi_max=24, n_sweeps=6, n_trials=1)
        w_mu = _bose_exact_evals(6, 6, 3, 1.0, 2.0, 0.0, "open")
        # ref: exact diagonalization with fixed N=6 and chemical potential shift -mu*N
        self.assertAlmostEqual(r_mu["n_bosons_expectation"], 6.0, delta=1.0e-3)
        self.assertAlmostEqual(r_mu["energy"], float(w_mu[0] - 35.0 * 6), delta=1.0e-2)
        q_gas = run_experiment(QuantumLatticeModelSpec(family="bose_hubbard_1d", n_sites=5, bc_x="periodic", n_max=3, n_bosons=3, t=-1.0, U=0.0, V=0.0), solver="ed", compute_gap=False)
        # analytic: lowest single-particle mode on 5-site ring with t=-1 has energy -2 cos(pi/5)
        self.assertAlmostEqual(q_gas["observables"]["energy_per_spin"], -6.0 * math.cos(math.pi / 5.0) / 5.0, delta=1.0e-6)

        # V32-13: METTS easy-axis FM Ising chi_zz
        N, J, T = 8, -1.35, 2.0
        K = -J / (4.0 * KB_MEV_PER_K * T)
        idx = np.arange(N)
        # analytic: open Ising chain chi_zz = sum_{ij} tanh(K)^|i-j|
        chi_exact = (
            6.02214076e23
            * (9.2740100783e-21) ** 2
            / 1.602176634e-15
            / (KB_MEV_PER_K * T)
            * float(np.sum(math.tanh(K) ** np.abs(idx[:, None] - idx[None, :])))
            / N
        )
        r_m = run_metts_thermodynamics(
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=N, boundary="open", Jx=0.0, Jy=0.0, Jz=J, metadata={"energy_unit": "meV"}),
            [T],
            n_samples=40,
            seed=32,
            g_tensor=2.0 * np.eye(3),
        )
        c_zz = float(r_m.chi_kubo_tensor_emu_per_mol[0, 2, 2])
        e_zz = float(r_m.chi_kubo_tensor_err_emu_per_mol[0, 2, 2])
        # definition: within 5 sigma + 2% of exact analytic susceptibility, with small error bar
        self.assertLess(abs(c_zz - chi_exact), 5.0 * e_zz + 0.02 * chi_exact)
        self.assertLess(e_zz, 0.3 * chi_exact)

        # V32-16: certified Snapshot preserves METTS entropy
        r_metts = run_metts_thermodynamics(
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="open", Jx=1.0, Jy=1.0, Jz=1.0, metadata={"energy_unit": "meV"}),
            [8.0, 40.0, 120.0],
            n_samples=6,
        )
        snap = Snapshot()
        s_snap = np.asarray(snap.entropy_J_per_mol_K, dtype=np.float64)
        s_res = np.asarray(r_metts.entropy_J_per_mol_K, dtype=np.float64)
        # definition: snapshot entropy matches returned finite entropy array
        np.testing.assert_allclose(s_snap, s_res, equal_nan=True)
        self.assertTrue(np.isfinite(s_snap).all())

    def test_v32_17_20_22_odmr_and_superposition_cef(self) -> None:
        # V32-17: NV-14N pi pulse ignores weak nuclear-spin-flip transitions
        probe = ODMRProbe.diamond_nv_minus()
        B = (0.0, 0.0, 0.003)
        w, v = np.linalg.eigh(probe.system.hamiltonian_MHz(b_ext_T=B))
        M = np.abs(v.conj().T @ probe.system.S0_ops[0] @ v)
        lines = sorted(w[j] - w[i] for i in range(9) for j in range(9) if w[j] - w[i] > 2880.0 and M[j, i] > 0.5)
        r_p = probe.run_pulse_protocol(po.build_pulsed_odmr_protocol([lines[1]], mw_rabi_MHz=1.5), b_ext_T=B)
        # analytic: pi pulse duration 1 / (2 sqrt(2) Omega) for S=1 transition
        self.assertAlmostEqual(r_p["pi_us"] * 2.0 * math.sqrt(2.0) * 1.5, 1.0, delta=0.03)
        r_h = probe.run_pulse_protocol(po.build_hahn_echo_protocol([1.0], mw_freq_MHz=lines[2], mw_rabi_MHz=10.0, optical_readout=False), b_ext_T=B)
        self.assertAlmostEqual(r_h["pi_us"] * 20.0 * math.sqrt(2.0), 1.0, delta=0.03)

        # V32-20: Ramsey shot-noise sensitivity includes e factor
        T2s, C, R, g = 4.2, 0.16, 4.0e4, 2.0
        gam = 2.0 * math.pi * g * MUB_MEV_PER_T / 4.135667696e-6
        # analytic: shot-noise limit at tau = T2* and mid-fringe
        eta_ref = 1.0e9 * math.sqrt((1.0 - 0.5 * C) / R) / (0.5 * C * math.exp(-1.0) * T2s * gam)
        eta_got = po.compute_odmr_sensitivity(coherence_time_us=T2s, contrast=C, count_rate_cps=R, g_eff=g, profile="ramsey")["eta_nT_per_sqrt_Hz"]
        self.assertAlmostEqual(eta_got / eta_ref, 1.0, delta=0.15)

        # V32-22: scale-invariant Stark derivative
        a = 2.4
        pos = [a * np.array(x, float) for x in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 0.92), (0, 0, -1))]
        fit = cs.fit_superposition_cef(cs.superposition_cef_hamiltonian(3.5, pos, {2: 1.0, 4: 0.01, 6: 1.0e-4}, r0_A=a), pos, 3.5, r0_A=a)
        ligs = [(i + 1, r) for i, r in enumerate(pos)]
        u = np.zeros((7, 3, 3))
        u[0] = 0.2 * np.eye(3)
        u[1:] = -0.1 * np.eye(3)
        d1 = cs.stark_operators_from_displacements(fit, ligs, u, 0)[2]
        d2 = cs.stark_operators_from_displacements(fit, ligs, u * 1.0e-4, 0)[2] / 1.0e-4
        # analytic: linear Stark derivative is invariant under displacement unit rescaling
        np.testing.assert_allclose(d1, d2, rtol=1.0e-5, atol=1.0e-6)

    def test_v32_23_24_28_defects_and_charge_neutrality(self) -> None:
        # V32-23: FNV -q Delta V alignment sign & model-charge-width invariance
        K = 14.39964547842567
        q, sigma, eps = 1, 1.25, 7.5
        lat = np.array([[12.0, 0.0, 0.0], [-6.0, 12.0 * math.sqrt(0.75), 0.0], [0.0, 0.0, 11.0]])
        g = _g_vectors(lat, 12)
        g2 = (g * g).sum(axis=1)
        vol = abs(np.linalg.det(lat))
        # analytic: isolated minus periodic Gaussian charge energy in reciprocal space
        e_ref = K * q * q / (2.0 * math.sqrt(math.pi) * sigma * eps) - 2.0 * math.pi * K * q * q / (eps * vol) * float(
            np.sum(np.exp(-sigma * sigma * g2) / g2)
        )
        rng = np.random.default_rng(23)
        pts = rng.random((60, 3)) @ lat
        v_pot = np.cos(pts @ g.T) @ (4.0 * math.pi * K * q / (eps * vol) * np.exp(-0.5 * sigma * sigma * g2) / g2)
        for w in (0.7, 1.0, 1.6):
            got = eq.compute_fnv_charge_correction(
                lat,
                q,
                eps,
                gaussian_width_A=w,
                defect_potential=v_pot,
                bulk_potential=0.0 * v_pot,
                sample_positions_cart_A=pts,
                potential_unit="V",
                alignment_cutoff_radius_A=5.0,
            )["total_correction_eV"]
            # definition: aligned FNV correction is independent of model Gaussian width
            self.assertAlmostEqual(got / e_ref, 1.0, delta=0.01)

        # V32-24: closed-shell spin-spin ZFS cancellation
        L, n = 13.0, 36
        x = (np.arange(n) / n - 0.5) * L
        r = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
        lat_c = np.eye(3) * L
        g_fn = lambda s, c=(0.0, 0.0, 0.0): np.exp(-((r - np.array(c)) ** 2).sum(axis=-1) / (2.0 * s * s))
        unpaired = [r[..., 0] * g_fn(0.75), r[..., 1] * g_fn(0.75)]
        core = [g_fn(0.7), g_fn(0.7, (0.4, -0.3, 0.2))]
        zfs_u = eq.compute_spin_dipolar_zfs_from_orbitals(lat_c, unpaired)
        zfs_b = eq.compute_spin_dipolar_zfs_from_orbitals(lat_c, core + unpaired, core)
        # analytic: doubly occupied orbitals cancel in spin-spin dipolar ZFS
        self.assertAlmostEqual(zfs_b.D_MHz / zfs_u.D_MHz, 1.0, delta=0.02)
        self.assertAlmostEqual(zfs_b.E_MHz, zfs_u.E_MHz, delta=0.02 * abs(zfs_u.D_MHz))

        # V32-28: compensated donor-acceptor Fermi level & uncompensated ValueError
        ed, ea = 3.8, 2.0
        D = ChargeStateDefect.from_transition_levels("D", 1.0e18, {(1, 0): ed}, degeneracy={0: 2})
        A = ChargeStateDefect.from_transition_levels("A", 1.0e18, {(0, -1): ea}, degeneracy={0: 2})
        ef = solve_charge_neutrality([D, A], band_gap_eV=5.47, temperature_K=100.0)["fermi_level_eV"]
        # analytic: symmetric compensated donor+acceptor pins Ef at (E_D + E_A)/2
        self.assertAlmostEqual(ef, 0.5 * (ed + ea), delta=1.0e-3)
        with self.assertRaises(ValueError):
            solve_charge_neutrality([D], band_gap_eV=5.47, temperature_K=300.0)


class TestWP54KitaevSpin1FramesPlateausAndSymmetry(unittest.TestCase):
    def test_v32_30_to_33_kitaev_hall_sign_parity_and_qmc_entropy(self) -> None:
        # V32-30: kappa = 0 -> zero Hall & zero Chern, C_3 rotation invariance
        m0 = KitaevHoneycombModel(6, 6, jx=0.95, jy=1.09, jz=1.08)
        # analytic: time-reversal symmetric kappa=0 Kitaev model has zero Hall conductance and Chern number
        np.testing.assert_allclose(m0.thermal_hall_conductance([0.02, 0.1, 0.4]), 0.0, atol=1.0e-6)
        self.assertEqual(m0.chern_number(nk=31), 0)
        J_cyc = [0.85, 1.05, 1.25]
        vals = [
            KitaevHoneycombModel(6, 6, jx=x[0], jy=x[1], jz=x[2], kappa=0.15).thermal_hall_conductance([0.6])[0]
            for x in (J_cyc, np.roll(J_cyc, 1), np.roll(J_cyc, 2))
        ]
        # analytic: cyclic permutation of (Jx, Jy, Jz) is a C3 rotation leaving kappa_xy invariant
        self.assertLess(float(np.ptp(vals)), 0.002)

        # V32-31: Chern & thermal Hall sign matches sign(kappa)
        # ref: Kitaev, Ann. Phys. 321, 2 (2006)
        self.assertEqual(KitaevHoneycombModel(8, 8, kappa=0.15).chern_number(), 1)
        self.assertEqual(KitaevHoneycombModel(8, 8, kappa=-0.15).chern_number(), -1)
        self.assertAlmostEqual(KitaevHoneycombModel(8, 8, kappa=0.15).thermal_hall_conductance([0.02])[0], 0.5, delta=0.02)
        self.assertEqual(KitaevHoneycombModel(8, 8).chern_number(floquet_tau=0.12, floquet_order="xyz"), 1)
        self.assertEqual(KitaevHoneycombModel(8, 8).chern_number(floquet_tau=0.12, floquet_order="zyx"), -1)

        # V32-32: parity-projected S_aa(t=0) == 1
        # definition: sigma_i^a sigma_i^a = 1 for any physical spin state
        self.assertAlmostEqual(float(KitaevHoneycombModel(6, 6).dynamical_spin_correlations([0.0])[0][0].real), 1.0, delta=1.0e-6)
        self.assertAlmostEqual(float(KitaevHyperhoneycomb3D(3, 3, 3).dynamical_spin_correlations([0.0])[0][0].real), 1.0, delta=1.0e-6)

        # V32-33: sparse-T Majorana QMC entropy vs 8-spin ED on 2x2 torus
        m2 = KitaevHoneycombModel(2, 2, jx=0.9, jy=1.0, jz=1.1)
        S = _dense_spins(8, 0.5)
        H = sum(-4.0 * j * S[a]["xyz".index(c)] @ S[b]["xyz".index(c)] for a, b, c, j in m2.bonds)
        ev = np.linalg.eigvalsh(H)
        T_qmc = np.array([0.3, 3.0, 25.0])
        s_ref = []
        for t in T_qmc:
            p = np.exp(-(ev - ev[0]) / t)
            z = float(p.sum())
            s_ref.append((math.log(z) + float(((ev - ev[0]) * p).sum()) / (z * t)) / 8.0)
        s_qmc = m2.thermodynamics_majorana_qmc(T_qmc, n_therm=100, n_sweeps=400, rng=np.random.default_rng(33))["entropy_per_spin"]
        # ref: exact diagonalization of 8-spin 2x2 Kitaev torus
        np.testing.assert_allclose(s_qmc, s_ref, atol=0.03)

    def test_v32_34_spin1_large_d_dim_and_moment(self) -> None:
        D = 1.25
        S = _dense_spins(6, 1.0)
        H = sum(S[i][a] @ S[i + 1][a] for i in range(5) for a in range(3)) + D * sum(s[2] @ s[2] for s in S)
        ev = np.linalg.eigvalsh(H)
        gap_ref = float((ev - ev[0])[ev - ev[0] > 1.0e-7][0])
        r = Spin1HaldaneChain(6, D=D).exact_sector_ed()
        # ref: exact diagonalization of 6-site open spin-1 chain with single-ion anisotropy D=1.25
        self.assertAlmostEqual(r["haldane_gap"], gap_ref, delta=1.0e-5)
        self.assertEqual(r["phase_diagnosis"], "trivial_large_d_or_polarized")
        # analytic: trinomial coefficient for Sz=0 sector of 48 spin-1 sites
        dim_ref = sum(math.comb(48, 2 * k) * math.comb(2 * k, k) for k in range(25))
        self.assertEqual(Spin1HaldaneChain(48).sector_dimension, dim_ref)
        # definition: magnetic moment = g * Sz
        o = run_experiment(SpinModelSpec(family="spin1_haldane_chain", num_spins=6, J=1.0, g_ab=2.1, g_c=2.1, sz_target=2), solver="ed")["observables"]
        self.assertAlmostEqual(o["magnetic_moment_total_muB"], 4.2, delta=1.0e-6)

    def test_v32_37_40_47_57_frames_benchmark_fermion_and_impurity(self) -> None:
        # V32-37: det=-1 particle-hole frame preserves physical observables
        L, U, w = 4, 3.8, 0.6
        Z, a = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]])
        c = []
        for q in range(2 * L):
            mat = np.eye(1)
            for k in range(2 * L):
                mat = np.kron(mat, Z if k < q else a if k == q else _S0)
            c.append(mat)
        N_ops = [x.T @ x for x in c]
        H = (
            sum(-(c[2 * i + s].T @ c[2 * i + 2 + s] + c[2 * i + 2 + s].T @ c[2 * i + s]) for i in range(L - 1) for s in (0, 1))
            + sum(U * N_ops[2 * i] @ N_ops[2 * i + 1] for i in range(L))
            + w * (N_ops[0] + N_ops[1])
        )
        nu = sum(N_ops[::2])
        nd = sum(N_ops[1::2])
        sel = np.flatnonzero((np.abs(np.diag(nu) - 2.0) < 1.0e-9) & (np.abs(np.diag(nd) - 1.0) < 1.0e-9))
        ev, vec = np.linalg.eigh(H[np.ix_(sel, sel)])
        g = np.zeros(4**L, dtype=np.complex128)
        g[sel] = vec[:, 0]
        docc_ref = float(np.real(sum(g.conj() @ N_ops[2 * i] @ N_ops[2 * i + 1] @ g for i in range(L)) / L))
        diag_ph = []
        for q in range(2 * L):
            diag_ph += [1.0, 1.0] if q % 2 == 0 else ([1.0, -1.0] if (q // 2) % 2 == 0 else [-1.0, 1.0])
        sp_ph = SpinModelSpec(family="hubbard_1d", n_sites=L, boundary="open", t=1.0, U=U, V_imp=w, impurity_site=0, n_up=2, n_down=1)
        o_ph = eq.run_framed_experiment(sp_ph, frame=GaussianOrbitalFrame(sp_ph.P, np.diag(diag_ph), name="ph"), chi_max=32, n_sweeps=8, n_trials=2)["observables"]
        # ref: own Jordan-Wigner exact diagonalization of open 4-site Hubbard chain
        self.assertAlmostEqual(o_ph["energy"], float(ev[0]), delta=1.0e-4)
        self.assertAlmostEqual(o_ph["double_occupancy"], docc_ref, delta=1.0e-4)
        self.assertAlmostEqual(o_ph["n_up_expectation"], 2.0, delta=1.0e-4)
        self.assertAlmostEqual(o_ph["n_down_expectation"], 1.0, delta=1.0e-4)

        # V32-40: no strict_win without equal-wall-time MPS baseline
        sp_tv = SpinModelSpec(family="tv_chain_1d", n_sites=8, boundary="open", t=1.0, V=2.0, n_elec=4)
        fb = benchmark_frames(
            sp_tv,
            candidates=[FrameCandidateSpec("identity_mps", "mps"), FrameCandidateSpec("clifford_z2f_12coset", "camps")],
            chi_max=6,
            n_sweeps=6,
            n_trials=1,
            include_equal_time_mps=False,
        )
        cand = next(c for c in fb["candidates"] if c["name"] == "clifford_z2f_12coset")
        # definition: equal_chi_win must not claim strict_win without an equal-wall-time MPS run
        self.assertNotEqual(cand["verdict"], "strict_win")

        # V32-47: vacancy-cut Hubbard chain MPS finds ground state across partitions
        e_vac_ref = _hubbard_exact_gs(5, [(i, i + 1) for i in range(4) if 1 not in (i, i + 1)], 1.0, 1.0, 1, 1, hole=1)
        o_vac = run_experiment(
            SpinModelSpec(family="hubbard_1d", n_sites=5, boundary="open", t=1.0, U=1.0, vacancy_sites=(1,), n_up=1, n_down=1),
            solver="mps",
            chi_max=32,
            n_sweeps=8,
        )["observables"]
        # ref: exact diagonalization of vacancy-cut 5-site Hubbard chain
        self.assertAlmostEqual(o_vac["energy"], e_vac_ref, delta=1.0e-4)

        # V32-57: V_hyb=0 Anderson impurity MPS enumerates all valid impurity occupations
        bath = np.sort(-2.0 * np.cos(np.pi * np.arange(1, 6) / 6.0))
        U_imp, eps_f = 3.5, -1.0
        # analytic: separated impurity + free-electron bath ground energy
        e_imp_ref = min(eps_f * (a + c) + U_imp * a * c + float(bath[: 1 - a].sum() + bath[: 1 - c].sum()) for a in (0, 1) for c in (0, 1))
        sp_imp = SpinModelSpec(family="anderson_impurity_1d", n_sites=6, boundary="open", t=1.0, U=U_imp, eps_f=eps_f, V_hyb=0.0, n_elec=2)
        e_imp_ed = run_experiment(sp_imp, solver="ed")["observables"]["energy"]
        e_imp_mps = run_experiment(sp_imp, solver="mps", chi_max=32, n_sweeps=10)["observables"]["energy"]
        self.assertAlmostEqual(e_imp_ed, e_imp_ref, delta=1.0e-6)
        self.assertAlmostEqual(e_imp_mps, e_imp_ref, delta=1.0e-4)

    def test_v32_41_42_44_50_52_plateaus_sectors_single_ion_and_symmetry(self) -> None:
        # V32-41: triangular 1/3 uud 8:4 NMR internal fields & g-scaling
        kw = dict(target_m_over_msat=(1, 3), isotope="59Co", b_ext_T=10.0, hyperfine_T_per_muB=-5.0)
        lines2 = sorted(
            [(l["multiplicity"], l["b_int_z_T"]) for l in eq.simulate_plateau_nmr_spectrum(SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2), **kw)["sublattice_internal_fields"]],
            reverse=True,
        )
        lines3 = sorted(
            [(l["multiplicity"], l["b_int_z_T"]) for l in eq.simulate_plateau_nmr_spectrum(SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2, g_ab=3.0, g_c=3.0), **kw)["sublattice_internal_fields"]],
            reverse=True,
        )
        # ref: Chubukov & Golosov, J. Phys.: Condens. Matter 3, 69 (1991) uud 2:1 sublattice splitting
        self.assertEqual([x[0] for x in lines2], [8, 4])
        self.assertLess(lines2[0][1], -3.0)
        self.assertGreater(lines2[1][1], 2.0)
        # definition: internal field scales linearly with g
        np.testing.assert_allclose([x[1] for x in lines3], [1.5 * x[1] for x in lines2], rtol=1.0e-6)

        # V32-42: honeycomb M1/M2/M3 equivalence
        d_hc = SectorDecomposition.from_spec(SpinModelSpec(family="kitaev_heisenberg", l1=2, l2=2, boundary="torus", K=0.0, J=1.0, B_cubic=(0.0, 0.0, 0.25)))
        a = np.array([[-math.sqrt(0.75), -1.5], [math.sqrt(0.75), -1.5]])  # definition: the cell of the honeycomb families, neighbours at distance 1
        B = 2.0 * np.pi * np.linalg.inv(a).T
        s_ms = []
        for q in (B[0] / 2.0, B[1] / 2.0, (B[0] + B[1]) / 2.0):
            x = SectorResolvedThermalSolver(d_hc).solve(
                [5.0],
                probe_operator_b=InterSectorOperator.u1_magnetic_moment(d_hc, "z", q_vector=q, total_sum=False),
                omegas_meV=np.linspace(-9.0, 9.0, 601),
                eta_broadening_meV=0.1,
            )
            s_ms.append(float(np.trapezoid(x.sqw_forward[0], x.omegas_meV) / (2.0 * np.pi)))
        # definition: isotropic honeycomb M1, M2, M3 are symmetry-equivalent
        np.testing.assert_allclose(s_ms, [s_ms[0]] * 3, rtol=1.0e-3)

        # V32-44: bernu_12 n_down=5 degenerate ground state inside single Sz sector (dim=792 > 128)
        sp_b = SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, B_cubic=(0.0, 0.0, 1.0))
        o_b = run_experiment(sp_b, solver="ed", compute_gap=True, seed=7)["observables"]
        sec_b = next(s for s in eq.solve_magnetization_plateaus(SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0), seed=7).sectors if s["n_down"] == 5)
        # ref: exact diagonalization shows doubly degenerate ground state in n_down=5 sector of bernu_12
        self.assertAlmostEqual(o_b["gap"], 0.0, delta=1.0e-5)
        self.assertTrue(o_b["ground_state_degenerate"])
        self.assertAlmostEqual(sec_b["intra_sector_gap"], 0.0, delta=1.0e-5)

        # V32-50: Yb3+ effective doublet at 8 T & Er3+ susceptibility at 73 K
        r_yb = solve_single_ion({"shell": "Yb3+", "crystal_field": dict(B20=-0.281, B40=-0.0113, B43=0.9294, B60=0.0005024, B63=-0.01633), "b_field_T": (0.0, 0.0, 8.0)})
        p_yb = project_low_energy_multiplet(r_yb, keep=2, strict=False)
        k_idx = list(p_yb.certificate.selected_indices)
        P_yb = r_yb.eigenvectors[:, k_idx]
        h_eff = np.linalg.eigvalsh(p_yb.operator_dictionary.effective_operators["H_eff_meV"])
        mz_eff = np.linalg.eigvalsh(p_yb.operator_dictionary.effective_operators["Mz"])
        mz_ref = np.linalg.eigvalsh(P_yb.conj().T @ r_yb.model.Mz @ P_yb)
        # definition: projected doublet reproduces exact full-ion splitting and Mz eigenvalues
        self.assertAlmostEqual(float(h_eff[1] - h_eff[0]), float(r_yb.energies_meV[k_idx[1]] - r_yb.energies_meV[k_idx[0]]), delta=1.0e-5)
        np.testing.assert_allclose(mz_eff, mz_ref, atol=1.0e-4)

        r_er = solve_single_ion({"shell": "Er3+", "crystal_field": dict(B20=-1.0889, B22=0.2209, B40=0.002, B44=-0.009, B42=0.0048)})
        chi_eff = np.diag(project_low_energy_multiplet(r_er, keep=4).effective_susceptibility_vs_T([73.0])["chi_tensor_emu_per_mol"][0])
        chi_ref = np.diag(r_er.susceptibility_tensor_vs_T([73.0])["chi_tensor_emu_per_mol"][0])
        # ref: full-multiplet Er3+ susceptibility includes Van Vleck contribution
        np.testing.assert_allclose(chi_eff / chi_ref, np.ones(3), atol=0.05)

        # V32-52: open-cluster 1/T1 independent of q_vectors & Python/C++ parity
        kw_t1 = dict(omegas_meV=np.linspace(-6.0, 6.0, 61), t_max_meV_inv=8, dt_meV_inv=0.2, eta_broadening_meV=0.5, nmr_isotope="63Cu", hyperfine_T_per_muB=1.0)
        sp_11 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=11, J=1.0, boundary="open")
        r_all = SymmetryReducedSolver(sp_11, energy_unit="meV", g_tensor=2.0 * np.eye(3), use_cpp=False).solve_dynamical_correlations([20.0], q_vectors=None, use_cpp=False, **kw_t1)
        r_one = SymmetryReducedSolver(sp_11, energy_unit="meV", g_tensor=2.0 * np.eye(3), use_cpp=False).solve_dynamical_correlations([20.0], q_vectors=[[1.81]], use_cpp=False, **kw_t1)
        # analytic: on-site correlation at t=0 is g^2 S(S+1)/3 = 1 for g=2, S=1/2
        self.assertAlmostEqual(float(r_all.wightman_local_t[0, 2, 0].real), 1.0, delta=1.0e-3)
        self.assertAlmostEqual(float(r_one.wightman_local_t[0, 2, 0].real), 1.0, delta=1.0e-3)
        self.assertAlmostEqual(float(r_one.nmr_inv_t1_s_inv[0]) / float(r_all.nmr_inv_t1_s_inv[0]), 1.0, delta=1.0e-3)
        g8 = CrystalSpinGraph(8, [(i, i + 1, j * np.eye(3)) for i, j in enumerate([0.05] + [1.0] * 6)])
        t1_py = SymmetryReducedSolver(g8, energy_unit="meV", g_tensor=2.0 * np.eye(3), use_cpp=False).solve_dynamical_correlations([3.0], use_cpp=False, **kw_t1).nmr_inv_t1_s_inv[0]
        t1_cp = SymmetryReducedSolver(g8, energy_unit="meV", g_tensor=2.0 * np.eye(3), use_cpp=True).solve_dynamical_correlations([3.0], use_cpp=True, **kw_t1).nmr_inv_t1_s_inv[0]
        # definition: Python and C++ backends average 1/T1 over the identical real-space sites
        self.assertAlmostEqual(float(t1_py) / float(t1_cp), 1.0, delta=1.0e-3)

    def test_v32_56_cpp_kitaev_modes_chebyshev_norm_and_spin1_gap(self) -> None:
        try:
            import equipoise_cpp as cpp_mod
        except ImportError:
            self.skipTest("equipoise_cpp extension is not built")
        L, kappa = 12, 0.23
        mk = cpp_mod.KitaevHoneycombCpp(L, L, 1.0, 1.0, 1.0, kappa)
        u = np.asarray(mk.uniform_flux_bonds())
        grid = 2.0 * np.pi * np.arange(L) / L
        A, B = np.meshgrid(grid, grid)
        # analytic: exact eigenvalues of uniform-flux Kitaev Majorana hopping matrix iK
        e_ref = np.sort(np.sqrt(np.abs(1.0 + np.exp(1j * A) + np.exp(1j * B)) ** 2 + (2.0 * kappa * (np.sin(A) - np.sin(B) + np.sin(B - A))) ** 2).ravel())
        e_got = np.sort(np.asarray(mk.low_energy_majorana_modes(u, 2)[0]))
        np.testing.assert_allclose(e_got, e_ref[:2], atol=0.01)

        m3 = cpp_mod.KitaevHoneycombCpp(3, 3, 1.0, 1.0, 1.0, -0.4)
        v = np.random.default_rng(56).normal(size=18)
        v /= np.linalg.norm(v)
        # analytic: unitary Chebyshev time evolution preserves vector norm = 1
        norm_out = float(np.linalg.norm(np.asarray(m3.propagate_majorana_chebyshev(v, 1000.0, True))))
        self.assertAlmostEqual(norm_out, 1.0, delta=1.0e-8)

        S = _dense_spins(4, 1.0)
        lev = np.linalg.eigvalsh(sum(S[i][a] @ S[i + 1][a] for i in range(3) for a in range(3)))
        r_s1 = cpp_mod.Spin1HaldaneCpp(4, False, 1.0, 0.0, 0.0, 0.0, 0.0, 0).exact_sector_ed()
        # ref: exact diagonalization of 4-site open spin-1 Heisenberg chain
        self.assertAlmostEqual(float(r_s1["gap"]), float(lev[1] - lev[0]), delta=1.0e-5)


if __name__ == "__main__":
    unittest.main()
