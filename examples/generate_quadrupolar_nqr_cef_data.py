# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates certified numerical datasets for `docs/quadrupolar_nqr_cef_explorer.html`
from Equipoise's exact nuclear-spin, crystal-electric-field / spin-orbit-coupling,
and hyperfine-tensor forward engines:

  1. Exact quadrupolar + internal-field Zeeman NQR spectra (`equipoise.resonance.simulate_nqr_internal_field_spectrum`
     and `canonicalize_quadrupole_frame`) for `I = 7/2`, `I = 5/2`, and `I = 3/2` across internal-field orientations
     `B_int || V_xx`, `B_int || V_yy`, and `B_int || V_zz`, serving both as precomputed inhomogeneous-broadening
     benchmarks and as a machine-precision reference for the interactive in-browser `(2I+1)x(2I+1)` solver.
  2. Full-multiplet single-ion `CEF + SOC` (`equipoise.single_ion.solve_single_ion`, `project_low_energy_multiplet`,
     `static_operator_susceptibility`) across trigonal crystal-field distortions `Delta_trig in [-60, +60] meV` for:
       - `Co2+` (`3d^7`, full `C(10, 7) = 120`-state Slater-Condon + `10Dq` + trigonal + SOC exact diagonalization),
       - `Ru3+` (`4d^5` low-spin `t_2g^5`, `6`-state spin-orbital Kitaev `j_eff = 1/2` doublet),
       - `Yb3+` (`4f^13`, `8`-state `J = 7/2` rare-earth Stevens crystal-field multiplet),
     including temperature-dependent `chi_parallel(T)`, `chi_perp(T)`, and `chi * T` Van Vleck crossovers.
  3. Hyperfine coupling tensor `A_hf = A_iso * I + A_dip` (`point_dipole_field_tensor_T_per_muB`,
     `knight_shift_from_susceptibility`, `NMRProbe`) mapping sublattice magnetic moments `{m_j}` to nuclear
     internal fields `B_int`, angular Knight-shift profiles `K(theta)`, and high-field quadrupolar-split NMR spectra
     across apical-spacer and planar-bridging coordination geometries.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "cpp"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise.resonance import (
    NMRProbe,
    point_dipole_field_tensor_T_per_muB,
    simulate_nqr_internal_field_spectrum,
)
from equipoise.single_ion import (
    SingleIonSpec,
    project_low_energy_multiplet,
    solve_single_ion,
    static_operator_susceptibility,
)

# Conversion `mu_B^2 / meV -> emu / mol`: `N_A * mu_B^2 / (1 meV) = 0.03232776 emu / mol`
MUB2_PER_MEV_TO_EMU_MOL = 0.03232776158


def _round_list(arr: Any, ndigits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return round(float(a), ndigits)
    if a.ndim == 1:
        return [round(float(x), ndigits) for x in a]
    return [_round_list(sub, ndigits=ndigits) for sub in a]


def build_tab1_nqr_benchmarks() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Certified reference runs for I = 7/2, 5/2, 3/2 comparing B_int along V_xx, V_yy, V_zz
    presets = [
        ("I7_2", "I = 7/2 (3 NQR lines: 1ν_Q, 2ν_Q, 3ν_Q; γ/2π = 6.061 MHz/T)", 3.5, 6.0612, 5.00, 0.16, 0.45),
        ("I5_2", "I = 5/2 (2 NQR lines: 1ν_Q, 2ν_Q; γ/2π = 5.772 MHz/T)", 2.5, 5.7719, 4.20, 0.24, 0.40),
        ("I3_2", "I = 3/2 (1 NQR line: ν_Q√(1+η²/3); γ/2π = 11.285 MHz/T)", 1.5, 11.2850, 7.50, 0.22, 0.35),
    ]
    f_grid = np.linspace(1.5, 22.0, 411, dtype=np.float64)
    bench: Dict[str, Any] = {}
    for key, label, spin_val, gam, nu_q, eta_q, b_mag in presets:
        axes_runs: Dict[str, Any] = {}
        for ax_name, b_vec in (
            ("zero", (0.0, 0.0, 0.0)),
            ("V_xx", (b_mag, 0.0, 0.0)),
            ("V_yy", (0.0, b_mag, 0.0)),
            ("V_zz", (0.0, 0.0, b_mag)),
        ):
            r = simulate_nqr_internal_field_spectrum(
                f_grid,
                spin=spin_val,
                gamma_MHz_per_T=gam,
                nu_Q_MHz=nu_q,
                eta_fixed=eta_q,
                b_int_T=b_vec,
                fwhm_MHz=0.18,
                lineshape="lorentzian",
            )
            axes_runs[ax_name] = {
                "intensity": _round_list(r["intensity"], 5),
                "stick_freqs_MHz": _round_list(r["stick_freqs_MHz"], 5),
                "stick_weights": _round_list(r["stick_weights"], 5),
            }
        # Also include an inhomogeneously broadened `field_spread_sigma = 0.06 T` Gaussian-quadrature curve for B || V_yy
        r_spread = simulate_nqr_internal_field_spectrum(
            f_grid,
            spin=spin_val,
            gamma_MHz_per_T=gam,
            nu_Q_MHz=nu_q,
            eta_fixed=eta_q,
            b_int_T=(0.0, b_mag, 0.0),
            field_spread_sigma=0.06,
            n_field_quadrature=17,
            fwhm_MHz=0.18,
            lineshape="lorentzian",
        )
        bench[key] = {
            "label": label,
            "spin": spin_val,
            "gamma_MHz_per_T": gam,
            "nu_Q_MHz": nu_q,
            "eta_Q": eta_q,
            "b_int_T": b_mag,
            "fwhm_MHz": 0.18,
            "axes": axes_runs,
            "V_yy_field_spread_0p06T": _round_list(r_spread["intensity"], 5),
        }

    print(f"[Tab 1] Exact NQR reference benchmarks built in {time.perf_counter() - t0:.2f}s")
    return {
        "freqs_MHz": _round_list(f_grid, 4),
        "presets": bench,
    }


def _ion_susceptibility_curves(ion_res: Any, temps_K: np.ndarray, *, c3_axis: str = "111") -> Tuple[np.ndarray, np.ndarray]:
    """Computes exact full-multiplet `chi_parallel(T)` and `chi_perp(T)` in `emu / mol`."""
    mod = ion_res.model
    h_mat = mod.H_ion_meV
    if c3_axis == "111":
        # Cubic `[111]` trigonal axis for octahedral `TransitionMetalIonCEF`
        m_par = (mod.Mx + mod.My + mod.Mz) / math.sqrt(3.0)
        m_perp = (mod.Mx - mod.My) / math.sqrt(2.0)
    else:
        # Axial `z` quantisation axis for Stevens `B_2^0` (`RareEarthJMultipletCEF`)
        m_par = mod.Mz
        m_perp = mod.Mx
    chi_ion = static_operator_susceptibility(h_mat, [m_par, m_perp], temps_K)  # (N_T, 2, 2) in mu_B^2 / meV
    chi_emu = MUB2_PER_MEV_TO_EMU_MOL * chi_ion
    return chi_emu[:, 0, 0], chi_emu[:, 1, 1]


def build_tab2_cef_soc() -> Dict[str, Any]:
    t0 = time.perf_counter()
    trig_grid = np.linspace(-60.0, 60.0, 13, dtype=np.float64)
    temps_K = np.array([2.0, 4.0, 7.0, 10.0, 15.0, 22.0, 32.0, 45.0, 65.0, 95.0, 140.0, 200.0, 300.0], dtype=np.float64)

    ions_out: Dict[str, Any] = {}

    # 1. Co2+ (`3d^7`, full 120-state Slater-Condon + 10Dq + trigonal + SOC)
    co_g_par, co_g_perp, co_gap1, co_gap2 = [], [], [], []
    co_chi_by_idx: Dict[str, Any] = {}
    for idx, dt in enumerate(trig_grid):
        sp = SingleIonSpec(
            shell="Co2+",
            soc=65.0,
            U=3500.0,
            J_hund=800.0,
            crystal_field={"ten_Dq": 950.0, "trigonal": float(dt)},
        )
        res = solve_single_ion(sp)
        proj = project_low_energy_multiplet(res)
        kd0 = proj.kramers_doublets[0]
        e_rel = res.energies_meV - res.energies_meV[0]
        co_g_par.append(abs(float(kd0["g_c3_parallel"])))
        co_g_perp.append(abs(float(kd0["g_c3_perp"])))
        co_gap1.append(float(e_rel[2]))
        co_gap2.append(float(e_rel[4]))
        if idx in (2, 6, 10):  # -40, 0, +40 meV
            c_par, c_perp = _ion_susceptibility_curves(res, temps_K)
            co_chi_by_idx[str(idx)] = {
                "trigonal_meV": float(dt),
                "chi_par_emu_mol": _round_list(c_par, 5),
                "chi_perp_emu_mol": _round_list(c_perp, 5),
                "chiT_par": _round_list(c_par * temps_K, 4),
                "chiT_perp": _round_list(c_perp * temps_K, 4),
                "van_vleck_par_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[2, 2]), 5),
                "van_vleck_perp_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[0, 0]), 5),
            }
    ions_out["Co2+"] = {
        "label": "Co²⁺ (3d⁷, full 120-state Slater–Condon + 10Dq + SOC + Δ_trig)",
        "fock_dim": 120,
        "x_param_label": "Trigonal Crystal Field Δ_trig (meV)",
        "x_values": _round_list(trig_grid, 2),
        "g_parallel": _round_list(co_g_par, 4),
        "g_perp": _round_list(co_g_perp, 4),
        "gap1_meV": _round_list(co_gap1, 3),
        "gap2_meV": _round_list(co_gap2, 3),
        "susceptibility_presets": co_chi_by_idx,
    }

    # 2. Ru3+ (`4d^5` low-spin `t2g^5`, 6-state Kitaev `j_eff = 1/2` doublet, `lambda_SOC = 140 meV`)
    ru_g_par, ru_g_perp, ru_gap1, ru_gap2 = [], [], [], []
    ru_chi_by_idx: Dict[str, Any] = {}
    ru_trig = np.linspace(-120.0, 120.0, 13, dtype=np.float64)
    for idx, dt in enumerate(ru_trig):
        sp = SingleIonSpec(
            shell="t2g5",
            soc=140.0,
            crystal_field={"trigonal": float(dt)},
        )
        res = solve_single_ion(sp)
        proj = project_low_energy_multiplet(res)
        kd0 = proj.kramers_doublets[0]
        e_rel = res.energies_meV - res.energies_meV[0]
        ru_g_par.append(abs(float(kd0["g_c3_parallel"])))
        ru_g_perp.append(abs(float(kd0["g_c3_perp"])))
        ru_gap1.append(float(e_rel[2]))
        ru_gap2.append(float(e_rel[4]))
        if idx in (2, 6, 10):  # -80, 0, +80 meV
            c_par, c_perp = _ion_susceptibility_curves(res, temps_K)
            ru_chi_by_idx[str(idx)] = {
                "trigonal_meV": float(dt),
                "chi_par_emu_mol": _round_list(c_par, 5),
                "chi_perp_emu_mol": _round_list(c_perp, 5),
                "chiT_par": _round_list(c_par * temps_K, 4),
                "chiT_perp": _round_list(c_perp * temps_K, 4),
                "van_vleck_par_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[2, 2]), 5),
                "van_vleck_perp_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[0, 0]), 5),
            }
    ions_out["Ru3+"] = {
        "label": "Ru³⁺ / Ir⁴⁺ (t₂g⁵, 6-state j_eff = 1/2 Kitaev doublet, λ_SOC = 140 meV)",
        "fock_dim": 6,
        "x_param_label": "Trigonal Splitting Δ_trig (meV)",
        "x_values": _round_list(ru_trig, 2),
        "g_parallel": _round_list(ru_g_par, 4),
        "g_perp": _round_list(ru_g_perp, 4),
        "gap1_meV": _round_list(ru_gap1, 3),
        "gap2_meV": _round_list(ru_gap2, 3),
        "susceptibility_presets": ru_chi_by_idx,
    }

    # 3. Yb3+ (`4f^13`, 8-state `J = 7/2` multiplet sweeping axial Stevens `B_2^0 in [-0.60, +0.60] meV` at `cubic_B4 = -0.015 meV`)
    yb_b20 = np.linspace(-0.60, 0.60, 13, dtype=np.float64)
    yb_g_par, yb_g_perp, yb_gap1, yb_gap2 = [], [], [], []
    yb_chi_by_idx: Dict[str, Any] = {}
    for idx, b20 in enumerate(yb_b20):
        sp = SingleIonSpec(
            shell="Yb3+",
            crystal_field={"cubic_B4": -0.015, "B20": float(b20)},
        )
        res = solve_single_ion(sp)
        proj = project_low_energy_multiplet(res)
        kd0 = proj.kramers_doublets[0]
        g_mat = np.asarray(kd0["g_tensor"], dtype=np.float64)
        e_rel = res.energies_meV - res.energies_meV[0]
        yb_g_par.append(float(np.linalg.norm(g_mat[:, 2])))
        yb_g_perp.append(float(np.linalg.norm(g_mat[:, 0])))
        yb_gap1.append(float(e_rel[2]))
        yb_gap2.append(float(e_rel[4]))
        if idx in (2, 6, 10):  # -0.40, 0.0, +0.40 meV
            c_par, c_perp = _ion_susceptibility_curves(res, temps_K, c3_axis="z")
            yb_chi_by_idx[str(idx)] = {
                "trigonal_meV": float(b20),
                "chi_par_emu_mol": _round_list(c_par, 5),
                "chi_perp_emu_mol": _round_list(c_perp, 5),
                "chiT_par": _round_list(c_par * temps_K, 4),
                "chiT_perp": _round_list(c_perp * temps_K, 4),
                "van_vleck_par_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[2, 2]), 5),
                "van_vleck_perp_emu_mol": round(float(proj.operator_dictionary.van_vleck_chi_emu_per_mol[0, 0]), 5),
            }
    ions_out["Yb3+"] = {
        "label": "Yb³⁺ (4f¹³, 8-state J = 7/2 Stevens crystal-field multiplet)",
        "fock_dim": 8,
        "x_param_label": "Axial Stevens Parameter B₂⁰ (meV)",
        "x_values": _round_list(yb_b20, 3),
        "g_parallel": _round_list(yb_g_par, 4),
        "g_perp": _round_list(yb_g_perp, 4),
        "gap1_meV": _round_list(yb_gap1, 3),
        "gap2_meV": _round_list(yb_gap2, 3),
        "susceptibility_presets": yb_chi_by_idx,
    }

    print(f"[Tab 2] Single-ion CEF + SOC datasets built in {time.perf_counter() - t0:.2f}s")
    return {
        "temperatures_K": _round_list(temps_K, 2),
        "ions": ions_out,
    }


def build_tab3_hyperfine_mapping() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Geometry A: Apical / spacer nuclear site at `(0, 0, 0)` coupled to:
    #   - 1 apical magnetic ion at `(0, 0, -2.15 A)` (`A_iso = +2.40 T/mu_B` + point-dipole tensor)
    #   - 4 square-plaquette neighbors at `(+-1.95, +-1.95, +1.70 A)` (`A_iso = -0.35 T/mu_B` + point-dipole tensor)
    r_apical = (0.0, 0.0, -2.15)
    r_plaq = [
        (+1.95, +1.95, +1.70),
        (-1.95, +1.95, +1.70),
        (-1.95, -1.95, +1.70),
        (+1.95, -1.95, +1.70),
    ]
    a_apical = 2.40 * np.eye(3, dtype=np.float64) + point_dipole_field_tensor_T_per_muB(r_apical)
    a_plaq = [-0.35 * np.eye(3, dtype=np.float64) + point_dipole_field_tensor_T_per_muB(rv) for rv in r_plaq]

    # Geometry B: Planar bridging oxygen site `(0, 0, 0)` midway between 2 magnetic ions at `(+-1.95, 0, 0 A)`
    # (`A_iso = +3.20 T/mu_B` + uniaxial 2p_sigma transferred anisotropy `diag(+1.10, -0.55, -0.55)` + point-dipole)
    a_p_aniso = np.diag([1.10, -0.55, -0.55])
    a_bridge_L = 3.20 * np.eye(3) + a_p_aniso + point_dipole_field_tensor_T_per_muB((-1.95, 0.0, 0.0))
    a_bridge_R = 3.20 * np.eye(3) + a_p_aniso + point_dipole_field_tensor_T_per_muB((+1.95, 0.0, 0.0))

    # Total uniform (q = 0) hyperfine tensor `A_tot = sum_j A_j` -> Knight shift `K(theta, phi)` for uniform chi
    # Assume slightly anisotropic molar susceptibility `chi_mol = diag(4.2e-3, 4.2e-3, 5.6e-3) emu/mol`
    # `K_tensor = (A_tot [T/mu_B] * chi_mol [emu/mol]) / (N_A * mu_B / 1e4) = A_tot * chi_mol / 0.55849`
    NA_MUB_PER_T_CGS = 0.55849397  # `(N_A * mu_B) / 10^4` in `emu / mol` per `mu_B`
    chi_mol = np.diag([4.2e-3, 4.2e-3, 5.6e-3])

    thetas_deg = np.linspace(0.0, 180.0, 73, dtype=np.float64)
    f_shift_MHz = np.linspace(-3.6, 3.6, 361, dtype=np.float64)  # relative to Larmor `gamma * B0` at `B0 = 10 T`

    def _build_site_payload(
        label: str,
        a_bonds: List[np.ndarray],
        orders: Dict[str, Tuple[str, List[np.ndarray]]],
        nu_q_MHz: float,
        eta_q: float,
        spin_I: float,
        gamma_MHz_T: float,
    ) -> Dict[str, Any]:
        a_tot = sum(a_bonds, np.zeros((3, 3), dtype=np.float64))
        k_tensor = (a_tot @ chi_mol) / NA_MUB_PER_T_CGS  # dimensionless fraction (`* 100` for `%`)
        k_xz_pct: List[float] = []
        k_xy_pct: List[float] = []
        for th_d in thetas_deg:
            th = math.radians(float(th_d))
            n_xz = np.array([math.sin(th), 0.0, math.cos(th)], dtype=np.float64)
            n_xy = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
            k_xz_pct.append(100.0 * float(n_xz @ k_tensor @ n_xz))
            k_xy_pct.append(100.0 * float(n_xy @ k_tensor @ n_xy))

        # High-field (`B0 = 10 T`) quadrupolar-split NMR spectrum `(2I` transitions: central + `2I - 1` satellites)
        # across field angle `theta in {0, 54.7 (magic), 90} deg` in the `xz` plane using `NMRProbe`!
        probe = NMRProbe(
            "17O" if abs(spin_I - 2.5) < 0.1 else "139La",
            nu_Q_MHz=nu_q_MHz,
            eta=eta_q,
            knight_shift_tensor=k_tensor,
            gamma_MHz_per_T_override=gamma_MHz_T,
        )
        b0_T = 10.0
        f0_MHz = gamma_MHz_T * b0_T
        high_field_spectra: Dict[str, Any] = {}
        for ang_key, th_d in (("0", 0.0), ("54.7", 54.7356), ("90", 90.0)):
            th = math.radians(th_d)
            b_vec = b0_T * np.array([math.sin(th), 0.0, math.cos(th)], dtype=np.float64)
            # Exact `(2I+1)x(2I+1)` nuclear Hamiltonian in `NMRProbe`
            h_nuc = probe.nuclear_hamiltonian_MHz(b_vec) if hasattr(probe, "nuclear_hamiltonian_MHz") else None
            if h_nuc is None:
                # Build exact Zeeman `(1 + K) B` + Quadrupole Hamiltonian directly
                from equipoise.single_ion import spin_matrices

                ops = spin_matrices(spin_I)
                ix, iy, iz = ops["Sx"], ops["Sy"], ops["Sz"]
                b_eff = (np.eye(3) + k_tensor) @ b_vec
                hz = -gamma_MHz_T * (b_eff[0] * ix + b_eff[1] * iy + b_eff[2] * iz)
                i2 = spin_I * (spin_I + 1.0) * np.eye(int(2 * spin_I + 1), dtype=np.complex128)
                hq = (nu_q_MHz / 6.0) * (3.0 * (iz @ iz) - i2 + 0.5 * eta_q * ((ix @ ix) - (iy @ iy)))
                h_nuc = hz + hq
            ew, ev = np.linalg.eigh(0.5 * (h_nuc + h_nuc.conj().T))
            # Perpendicular RF coil along `y` (`I_y`)
            from equipoise.single_ion import spin_matrices

            iy_op = spin_matrices(spin_I)["Sy"]
            m_iy = np.abs(ev.conj().T @ iy_op @ ev) ** 2
            sticks_df: List[float] = []
            sticks_w: List[float] = []
            dim_n = ew.size
            for a in range(dim_n):
                for b in range(a + 1, dim_n):
                    wt = float(m_iy[a, b])
                    if wt > 1.0e-5:
                        sticks_df.append(float((ew[b] - ew[a]) - f0_MHz))
                        sticks_w.append(wt)
            gam_h = 0.045
            spec = np.zeros_like(f_shift_MHz)
            for df_v, wt_v in zip(sticks_df, sticks_w):
                spec += wt_v * (gam_h / math.pi) / (((f_shift_MHz - df_v) ** 2) + gam_h * gam_h)
            high_field_spectra[ang_key] = {
                "theta_deg": round(th_d, 1),
                "spectrum": _round_list(spec / max(1.0e-12, float(np.max(spec))), 5),
                "stick_shifts_MHz": _round_list(sticks_df, 4),
            }

        orders_out: Dict[str, Any] = {}
        for ord_k, (ord_lbl, moms) in orders.items():
            b_loc = sum((a_j @ m_j for a_j, m_j in zip(a_bonds, moms)), np.zeros(3, dtype=np.float64))
            orders_out[ord_k] = {
                "label": ord_lbl,
                "b_int_T": _round_list(b_loc, 4),
                "b_int_norm_T": round(float(np.linalg.norm(b_loc)), 4),
            }

        return {
            "label": label,
            "spin": spin_I,
            "nu_Q_MHz": nu_q_MHz,
            "eta_Q": eta_q,
            "A_total_T_per_muB": _round_list(a_tot, 4),
            "K_tensor_pct": _round_list(100.0 * k_tensor, 4),
            "K_xz_pct": _round_list(k_xz_pct, 4),
            "K_xy_pct": _round_list(k_xy_pct, 4),
            "orders": orders_out,
            "high_field_10T": high_field_spectra,
        }

    m_x = np.array([0.85, 0.0, 0.0])
    m_z = np.array([0.0, 0.0, 0.85])
    apical_orders = {
        "fm_c": ("Ferromagnetic m || ĉ (0.85 μ_B)", [m_z, m_z, m_z, m_z, m_z]),
        "afm_neel_x": ("Checkerboard Néel m || x̂ (plaquette cancels, apical survives)", [m_x, m_x, -m_x, m_x, -m_x]),
        "stripe_x": ("Stripe q = (π, 0) m || x̂ (dipolar off-diagonal + apical)", [m_x, m_x, -m_x, -m_x, m_x]),
    }
    bridge_orders = {
        "afm_collinear": ("Commensurate AF (+m, −m): Exact Symmetry Cancellation B_int = 0", [m_x, -m_x]),
        "canted_afm": ("Canted AF (+m_x + δm_z, −m_x + δm_z): Net Ferromagnetic Component", [m_x + 0.15 * m_z, -m_x + 0.15 * m_z]),
        "fm_x": ("Ferromagnetic (+m_x, +m_x): Constructive Transferred + Dipolar Sum", [m_x, m_x]),
    }

    sites = {
        "apical_spacer": _build_site_payload(
            "Apical Spacer Site (I = 7/2, 1 apical + 4 plaquette magnetic neighbors)",
            [a_apical, *a_plaq],
            apical_orders,
            nu_q_MHz=0.85,
            eta_q=0.14,
            spin_I=3.5,
            gamma_MHz_T=6.0612,
        ),
        "planar_bridge": _build_site_payload(
            "Planar Bridging ¹⁷O Site (I = 5/2, symmetric M–O–M bond)",
            [a_bridge_L, a_bridge_R],
            bridge_orders,
            nu_q_MHz=1.10,
            eta_q=0.32,
            spin_I=2.5,
            gamma_MHz_T=5.7719,
        ),
    }

    print(f"[Tab 3] Hyperfine tensor & high-field NMR mapping built in {time.perf_counter() - t0:.2f}s")
    return {
        "thetas_deg": _round_list(thetas_deg, 2),
        "freq_shifts_MHz": _round_list(f_shift_MHz, 4),
        "sites": sites,
    }


def main() -> None:
    out_path = ROOT / "docs" / "quadrupolar_nqr_cef_results.json"
    payload = {
        "software": eq.software_provenance(),
        "tab1": build_tab1_nqr_benchmarks(),
        "tab2": build_tab2_cef_soc(),
        "tab3": build_tab3_hyperfine_mapping(),
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
