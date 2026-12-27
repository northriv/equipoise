# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Cluster-Correlation Expansion (CCE) Hahn-Echo `T_2` Solver (`F19`)
==================================================================

Computes nuclear-spin-bath-limited Hahn-echo coherence `\mathcal{L}(t = 2\tau)` and coherence times
`T_2` (with stretched-exponential decay `\exp(-(t / T_2)^n)` and Leave-One-Realization-Out Jackknife
uncertainties) for solid-state defect spin qubits (`NV^-` in diamond, divacancies in `4H-SiC`,
spin-`1/2` donors/defects in `Si`, `V_B^-` in `hBN`, or arbitrary CIF host crystals) built on `F11`
(`equipoise.substitutional_lattice.generate_nuclear_spin_bath`):

- **Microscopic Bath Hamiltonian (in `Hz`)** conditioned on secular electron spin projection
  `m_s \in \{m_\alpha, m_\beta\}` along defect quantization axis `\hat{z}_e`:
  `H_C^{(m_s)} / h = \sum_{n \in C} [ -\gamma_n B \cdot I_n + m_s (\hat{z}_e \cdot A_n \cdot I_n) + H_{Q, n} / h ]`
  `                 + \sum_{n < m \in C} I_n \cdot D_{nm} \cdot I_m`,
  with exact SI point-dipole electron-nuclear hyperfine tensors `A_n` (plus optional DFT/custom site
  hyperfine overrides), exact SI nuclear-nuclear magnetic dipole-dipole tensors `D_{nm}`, and
  optional axial nuclear electric-quadrupole couplings `C_Q = e^2 q Q / h` (`I >= 1`, e.g. `11B`,
  `10B`, `14N` in `hBN`).
- **Cluster-Correlation Expansion (`CCE-1`, `CCE-2`, `CCE-3`)**:
  Evaluates exact Hahn-echo (`\pi/2 - \tau - \pi - \tau`, total time `t = 2\tau`) cluster traces
  `L_C(t) = (1 / d_C) \mathrm{Tr}[ U_C^{(\alpha)\dagger}(\tau) U_C^{(\beta)\dagger}(\tau) U_C^{(\alpha)}(\tau) U_C^{(\beta)}(\tau) ]`
  via batched unitary spectral decomposition (`np.linalg.eigh`), recursive irreducible cluster
  factorization `\tilde{L}_C(t) = L_C(t) / \prod_{C' \subsetneq C} \tilde{L}_{C'}(t)` with `pyCCE`-compatible
  ESEEM node stabilization, and multi-host benchmarks against `pyCCE` (Onizhuk & Galli 2021) and
  Kanai et al., *Proc. Natl. Acad. Sci. U.S.A.* **119**, e2121808119 (2022).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .abinitio import CrystalStructure
from .fitting import levenberg_marquardt_least_squares
from .single_ion import spin_matrices
from .stm import scoped_solver_run
from .substitutional_lattice import generate_nuclear_spin_bath


def _try_load_cce_cpp() -> Any:
    try:
        import equipoise_cpp  # type: ignore

        if hasattr(equipoise_cpp, "evaluate_cce_batch_cpp"):
            return equipoise_cpp
    except Exception:
        pass
    return None

# Exact CODATA 2018 / SI physical constants
_MU0_OVER_4PI: float = 1.0e-7  # T * m / A
_PLANCK_H_J_S: float = 6.62607015e-34  # J * s
_BOHR_MAGNETON_J_PER_T: float = 9.2740100783e-24  # J / T
# Electron-nuclear point-dipole prefactor: (mu_0 / 4pi) * mu_B / (1 Angstrom)^3 * 1e6 [Hz * A^3 / (MHz/T)]
# so A_dip [Hz] = _HYPERFINE_DIP_HZ_A3_PER_GE_GAMMA * g_e * gamma_MHz_per_T * (3 r_hat r_hat^T - I) / r_A^3
_HYPERFINE_DIP_HZ_A3_PER_GE_GAMMA: float = (
    _MU0_OVER_4PI * _BOHR_MAGNETON_J_PER_T * 1.0e6 / 1.0e-30
)  # 9.2740100783e5 Hz * A^3 / (MHz/T)
# Nuclear-nuclear point-dipole prefactor: (mu_0 / 4pi) * h * 1e12 / (1 Angstrom)^3 [Hz * A^3 / (MHz/T)^2]
# so D_nm [Hz] = _NUC_DIP_HZ_A3_PER_GAMMA2 * gamma1_MHz_T * gamma2_MHz_T * (I - 3 r_hat r_hat^T) / r_A^3
_NUC_DIP_HZ_A3_PER_GAMMA2: float = (
    _MU0_OVER_4PI * _PLANCK_H_J_S * 1.0e12 / 1.0e-30
)  # 66.2607015 Hz * A^3 / (MHz/T)^2


# ============================================================================
# 1. Host-Defect CCE Presets & Declarative Specification
# ============================================================================


@dataclass(frozen=True)
class CCESpec:
    """Declarative specification for a Cluster-Correlation Expansion Hahn-echo `T_2` calculation (`F19`)."""

    preset_name: str = "custom"
    structure_or_cif: CrystalStructure | str | Path = "diamond"
    center_cart_A: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    exclude_positions_A: Tuple[Tuple[float, float, float], ...] = ()
    exclude_tol_A: float = 0.25
    min_radius_A: float = 0.25
    bath_radius_A: float = 22.0
    pair_cutoff_A: float = 8.0
    triple_cutoff_A: float = 5.2
    quad_cutoff_A: float = 3.8
    order: int = 2  # 1 (CCE-1), 2 (CCE-2), 3 (CCE-3), or 4 (CCE-4)
    max_pairs: int = 4000
    max_triples: int = 600
    max_quads: int = 150

    # Qubit & external magnetic field
    qubit_ms: Tuple[float, float] = (0.0, -1.0)
    g_electron: float = 2.0028
    quantization_axis: Tuple[float, float, float] | None = (
        0.5773502691896258,
        0.5773502691896258,
        0.5773502691896258,
    )
    b_ext_T: Tuple[float, float, float] = (
        0.02886751345948129,
        0.02886751345948129,
        0.02886751345948129,
    )  # 0.05 T || [111]

    # Optional isotope abundance overrides & axial nuclear quadrupole couplings C_Q = e^2 q Q / h [MHz]
    abundance_overrides: Mapping[str, float] | None = None
    quadrupole_cq_MHz_by_isotope: Mapping[str, float] = field(default_factory=dict)
    quadrupole_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    default_max_time_ms: float = 2.0

    # Disorder ensemble averaging
    n_realizations: int = 20
    seed: int = 2026

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not isinstance(self.structure_or_cif, str):
            d["structure_or_cif"] = str(self.structure_or_cif)
        return d


_KNOWN_PRESET_KEYS = {
    "diamond_nv_minus", "diamond", "nv_minus", "diamond_nv",
    "4h_sic_divacancy", "4h_sic", "sic", "sic_vv0",
    "silicon_donor", "silicon", "si", "si_spin_half", "silicon_defect", "si_t_center",
    "hbn_vb_minus", "hbn", "vb_minus",
}


def _estimate_bath_physics(
    structure_or_cif: CrystalStructure | str | Path,
    abundance_overrides: Mapping[str, float] | None = None,
) -> Dict[str, Any]:
    """Computes effective nuclear-spin density, dipolar rate scale, dominant |gamma|, and spin species."""
    from .substitutional_lattice import _ISOTOPES_BY_ELEMENT, resolve_crystal_structure

    struct = resolve_crystal_structure(structure_or_cif)
    vol_A3 = abs(float(np.linalg.det(np.asarray(struct.lattice_vectors_angstrom, dtype=np.float64))))
    if vol_A3 <= 1.0e-12:
        return {
            "rho_spin_A3": 0.0,
            "rho_natural_A3": 0.0,
            "dipolar_rate_sum": 0.0,
            "dipolar_rate_natural": 0.0,
            "dominant_gamma_MHz_per_T": 0.0,
            "single_dominant_isotope": False,
            "max_spin": 0.0,
            "quadrupolar_isotopes": [],
        }

    _SPIN0_NATURAL = {
        "C": {"12C": 0.9893},
        "Si": {"28Si": 0.92223, "30Si": 0.03092},
        "O": {"16O": 0.99757, "18O": 0.00205},
        "S": {"32S": 0.9499, "34S": 0.0425},
        "Ca": {"40Ca": 0.96941, "44Ca": 0.02086},
        "Mg": {"24Mg": 0.7899, "26Mg": 0.1101},
        "Ti": {"46Ti": 0.0825, "48Ti": 0.7372, "50Ti": 0.0518},
        "Zn": {"64Zn": 0.4917, "66Zn": 0.2773, "68Zn": 0.1845},
        "Ge": {"70Ge": 0.2057, "72Ge": 0.2745, "74Ge": 0.3650, "76Ge": 0.0775},
    }

    def _site_iso_probs(ov_map: Mapping[str, float]) -> Dict[str, Tuple[float, float, float]]:
        # Returns {iso_symbol: (count_per_cell, abs_gamma_MHz_per_T, spin_I)}
        acc: Dict[str, List[float]] = {}
        for site in struct.sites:
            el = site.element
            if el in ov_map and float(ov_map[el]) <= 0.0:
                continue
            mag_isos = [iso for iso in _ISOTOPES_BY_ELEMENT.get(el, []) if iso.spin > 0.0]
            if not mag_isos:
                continue
            nat_probs: Dict[str, float] = {iso.symbol: max(0.0, float(iso.natural_abundance)) for iso in mag_isos}
            for s0_sym, s0_p in _SPIN0_NATURAL.get(el, {}).items():
                nat_probs[s0_sym] = s0_p
            s_nat = sum(nat_probs.values())
            if s_nat < 1.0 - 1.0e-6:
                nat_probs["__spin0_natural__"] = 1.0 - s_nat

            ov_for_el = {sym: float(ov_map[sym]) for sym in nat_probs if sym in ov_map}
            if el in ov_map and float(ov_map[el]) > 0.0:
                if ov_for_el:
                    eff_probs = dict(ov_for_el)
                else:
                    target_mag = float(ov_map[el])
                    nat_mag_sum = sum(nat_probs.get(iso.symbol, 0.0) for iso in mag_isos)
                    eff_probs = {
                        iso.symbol: (nat_probs[iso.symbol] * (target_mag / nat_mag_sum) if nat_mag_sum > 0.0 else 0.0)
                        for iso in mag_isos
                    }
            elif ov_for_el:
                rem = max(0.0, 1.0 - sum(ov_for_el.values()))
                un_ov = [sym for sym in nat_probs if sym not in ov_for_el]
                un_ov_sum = sum(nat_probs[sym] for sym in un_ov)
                eff_probs = dict(ov_for_el)
                for sym in un_ov:
                    eff_probs[sym] = (rem * (nat_probs[sym] / un_ov_sum)) if un_ov_sum > 0.0 else 0.0
            else:
                eff_probs = dict(nat_probs)

            for iso in mag_isos:
                p_iso = max(0.0, min(1.0, float(eff_probs.get(iso.symbol, 0.0))))
                if p_iso > 0.0:
                    if iso.symbol not in acc:
                        acc[iso.symbol] = [0.0, abs(float(iso.gamma_MHz_per_T)), float(iso.spin)]
                    acc[iso.symbol][0] += p_iso
        return {k: (v[0], v[1], v[2]) for k, v in acc.items()}

    ov_clean = {str(k).strip(): float(v) for k, v in (abundance_overrides or {}).items()}
    nat_map = _site_iso_probs({})
    eff_map = _site_iso_probs(ov_clean) if ov_clean else nat_map

    rho_nat = sum(v[0] for v in nat_map.values()) / vol_A3
    rho_eff = sum(v[0] for v in eff_map.values()) / vol_A3
    rate_nat = sum((v[0] / vol_A3) * (v[1] ** 2) * math.sqrt(v[2] * (v[2] + 1.0)) for v in nat_map.values())
    rate_eff = sum((v[0] / vol_A3) * (v[1] ** 2) * math.sqrt(v[2] * (v[2] + 1.0)) for v in eff_map.values())

    total_eff = sum(v[0] for v in eff_map.values())
    dom_gamma = 0.0
    single_dom = False
    max_spin = 0.0
    eff_spin = 0.0
    quad_isos: List[str] = []
    if total_eff > 1.0e-15:
        dom_sym, dom_vals = max(eff_map.items(), key=lambda kv: kv[1][0])
        single_dom = (dom_vals[0] / total_eff) >= 0.85
        dom_gamma = dom_vals[1] if single_dom else sum(v[0] * v[1] for v in eff_map.values()) / total_eff
        max_spin = max(v[2] for v in eff_map.values())
        eff_spin = sum(v[0] * v[2] for v in eff_map.values()) / total_eff
        quad_isos = sorted(sym for sym, v in eff_map.items() if v[2] >= 1.0 - 1.0e-9)

    return {
        "rho_spin_A3": float(rho_eff),
        "rho_natural_A3": float(rho_nat),
        "dipolar_rate_sum": float(rate_eff),
        "dipolar_rate_natural": float(rate_nat),
        "dominant_gamma_MHz_per_T": float(dom_gamma),
        "single_dominant_isotope": bool(single_dom),
        "max_spin": float(max_spin),
        "effective_spin": float(eff_spin),
        "quadrupolar_isotopes": quad_isos,
    }


def compute_recommended_cce_bath_params(
    structure_or_cif: CrystalStructure | str | Path,
    *,
    b_field_T: float = 0.05,
    abundance_overrides: Mapping[str, float] | None = None,
) -> Dict[str, Any]:
    """
    Computes physically scaled CCE bath radius, pair cutoff, max_pairs, and default time window
    from nuclear-spin density, nuclear magnetic moment (gamma, I), and Larmor revival period 2/(gamma*B).
    """
    phys = _estimate_bath_physics(structure_or_cif, abundance_overrides)
    rho = float(phys["rho_spin_A3"])
    rate = float(phys["dipolar_rate_sum"])
    eff_spin = float(phys["effective_spin"])
    dom_gamma = float(phys["dominant_gamma_MHz_per_T"])

    if rho <= 1.0e-12:
        return {
            "bath_radius_A": 35.0,
            "pair_cutoff_A": 12.0,
            "max_pairs": 20000,
            "default_max_time_ms": 2.0,
            "physics": phys,
        }

    d_mean_A = rho ** (-1.0 / 3.0)
    if eff_spin <= 0.55:
        # Spin-1/2 dominated bath (pair dim = 4, e.g. 13C, 29Si, 89Y): use converged bath & pair shell
        n_target = 1200.0
        r_pair = 2.25 * d_mean_A
    elif eff_spin <= 1.55:
        n_target = 600.0
        r_pair = 1.8 * d_mean_A
    else:
        # High nuclear spin dominated bath (I >= 2, e.g. 27Al I=5/2): pair Hilbert dim (2I+1)^2 >= 25
        n_target = 320.0
        r_pair = 1.65 * d_mean_A

    r_bath = ((3.0 * n_target) / (4.0 * math.pi * rho)) ** (1.0 / 3.0)
    r_bath = max(8.0, min(250.0, float(r_bath)))
    r_pair = max(3.5, min(120.0, float(r_pair)))

    t2_est_ms = (0.25 / rate) if rate > 1.0e-12 else 2.0
    t_max_ms = 2.5 * t2_est_ms
    b_abs = abs(float(b_field_T))
    if dom_gamma > 0.0 and b_abs > 1.0e-12:
        p_rev_ms = 2.0e-3 / (dom_gamma * b_abs)
        t_max_ms = max(t_max_ms, 8.0 * p_rev_ms)
    t_max_ms = max(1.0e-3, min(5.0e3, float(t_max_ms)))

    return {
        "bath_radius_A": r_bath,
        "pair_cutoff_A": r_pair,
        "max_pairs": 50000,
        "default_max_time_ms": t_max_ms,
        "physics": phys,
    }


def get_cce_host_preset(
    name: str,
    *,
    b_field_T: float | Sequence[float] = 0.05,
    n_realizations: int | None = None,
    order: int = 2,
    seed: int = 2026,
    **overrides: Any,
) -> CCESpec:
    """
    Returns literature-calibrated host-defect `CCESpec` presets for `pyCCE` and Kanai et al.
    (*PNAS* **119**, e2121808119 (2022)) coherence comparisons:
      - `'diamond_nv_minus'` (`'diamond'`, `'nv_minus'`): `NV^-` along `[111]` in natural diamond (`1.07% 13C`)
      - `'4h_sic_divacancy'` (`'4h_sic'`, `'sic'`): axial `kk` `V_Si V_C^0` divacancy (`(0,0,0)` & `(0,0,0.1875c)`) along `[0001]` in `4H-SiC`
      - `'silicon_donor'` (`'silicon'`, `'si'`): substitutional `S = 1/2` spin in natural silicon (`4.68% 29Si`)
      - `'hbn_vb_minus'` (`'hbn'`, `'vb_minus'`): negatively charged boron vacancy `V_B^-` along `[0001]` in `hBN`
    """
    key = str(name).strip().lower().replace("-", "_")

    def _resolve_b_vec(axis_hat: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if (
            (isinstance(b_field_T, (int, float, np.floating, np.integer)) and not isinstance(b_field_T, bool))
            or (isinstance(b_field_T, np.ndarray) and b_field_T.ndim == 0)
        ):
            bm = float(b_field_T)
            return (bm * axis_hat[0], bm * axis_hat[1], bm * axis_hat[2])
        bv = tuple(float(x) for x in b_field_T)
        if len(bv) != 3:
            raise ValueError(f"b_field_T vector must have length 3, got {b_field_T!r}.")
        return (bv[0], bv[1], bv[2])

    overrides = dict(overrides)
    ax_override_unit: Tuple[float, float, float] | None = None
    if "quantization_axis" in overrides and overrides["quantization_axis"] is not None:
        ax_arr = np.asarray(overrides["quantization_axis"], dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax_arr))
        if ax_n <= 1.0e-12:
            raise ValueError("quantization_axis must be a non-zero 3-vector.")
        ax_override_unit = (float(ax_arr[0] / ax_n), float(ax_arr[1] / ax_n), float(ax_arr[2] / ax_n))
        overrides["quantization_axis"] = ax_override_unit

    n_real_eff = 8 if (n_realizations is None and key in ("hbn_vb_minus", "hbn", "vb_minus")) else int(20 if n_realizations is None else n_realizations)

    if key in ("diamond_nv_minus", "diamond", "nv_minus", "diamond_nv"):
        a = 3.5668
        inv_s3 = 1.0 / math.sqrt(3.0)
        ax = ax_override_unit if ax_override_unit is not None else (inv_s3, inv_s3, inv_s3)
        base = CCESpec(
            preset_name="diamond_nv_minus",
            structure_or_cif="diamond",
            center_cart_A=(0.0, 0.0, 0.0),
            exclude_positions_A=((0.0, 0.0, 0.0), (0.25 * a, 0.25 * a, 0.25 * a)),
            bath_radius_A=40.0,
            pair_cutoff_A=12.0,
            triple_cutoff_A=5.5,
            max_pairs=20000,
            order=int(order),
            qubit_ms=(0.0, -1.0),
            g_electron=2.0028,
            quantization_axis=ax,
            b_ext_T=_resolve_b_vec(ax),
            default_max_time_ms=2.0,
            n_realizations=n_real_eff,
            seed=int(seed),
        )
    elif key in ("4h_sic_divacancy", "4h_sic", "sic", "sic_vv0"):
        c = 10.0530
        ax = ax_override_unit if ax_override_unit is not None else (0.0, 0.0, 1.0)
        base = CCESpec(
            preset_name="4h_sic_divacancy",
            structure_or_cif="4h_sic",
            center_cart_A=(0.0, 0.0, 0.09375 * c),
            exclude_positions_A=((0.0, 0.0, 0.0), (0.0, 0.0, 0.1875 * c)),
            bath_radius_A=40.0,
            pair_cutoff_A=12.5,
            triple_cutoff_A=6.0,
            max_pairs=20000,
            order=int(order),
            qubit_ms=(0.0, -1.0),
            g_electron=2.0028,
            quantization_axis=ax,
            b_ext_T=_resolve_b_vec(ax),
            default_max_time_ms=2.4,
            n_realizations=n_real_eff,
            seed=int(seed),
        )
    elif key in ("silicon_donor", "silicon", "si", "si_spin_half", "silicon_defect", "si_t_center"):
        # Note: in cubic diamond-lattice Si, [001] has 4 equivalent nearest-neighbor directions
        # (Abe et al. PRB 2010); for S=1 (0, -1) with B || [001], CCE-2 yields T2 ~ 2.0 ms,
        # whereas B || [111] yields ~1.1 ms (below 4H-SiC ~1.35 ms). In Kanai et al. (PNAS 2022,
        # arXiv:2102.02986 Fig. 1b, S=1/2 at 5 T), 4H-SiC (1.35(9) ms) > Si (1.24(23) ms) > diamond (0.97(12) ms).
        # 'silicon_donor' uses S=1/2 (+1/2, -1/2) with point-dipole hyperfine only (see CO-11 warning).
        ax = ax_override_unit if ax_override_unit is not None else (0.0, 0.0, 1.0)
        b_vec = _resolve_b_vec(ax)
        b_norm = math.sqrt(b_vec[0] ** 2 + b_vec[1] ** 2 + b_vec[2] ** 2)
        q_ax = (
            ax_override_unit
            if ax_override_unit is not None
            else ((b_vec[0] / b_norm, b_vec[1] / b_norm, b_vec[2] / b_norm) if b_norm > 1.0e-12 else ax)
        )
        is_s1 = key in ("silicon_defect", "si_t_center")
        base = CCESpec(
            preset_name="silicon_defect" if is_s1 else "silicon_donor",
            structure_or_cif="silicon",
            center_cart_A=(0.0, 0.0, 0.0),
            exclude_positions_A=((0.0, 0.0, 0.0),),
            bath_radius_A=42.0,
            pair_cutoff_A=15.0,
            triple_cutoff_A=8.0,
            max_pairs=25000,
            order=int(order),
            qubit_ms=(0.0, -1.0) if is_s1 else (0.5, -0.5),
            g_electron=1.9985,
            quantization_axis=q_ax,
            b_ext_T=b_vec,
            default_max_time_ms=4.2,
            n_realizations=n_real_eff,
            seed=int(seed),
        )
    elif key in ("hbn_vb_minus", "hbn", "vb_minus"):
        # In HBN_CIF: B1 is at fractional (1/3, 2/3, 1/4) -> Cartesian (0.0, 1.44568, 1.66525)
        a_hbn, c_hbn = 2.5040, 6.6610
        # a1 = (a, 0, 0), a2 = (-a/2, a*sqrt(3)/2, 0) -> (1/3)*a1 + (2/3)*a2 = (0, a/sqrt(3), 0)
        b1_cart = (0.0, a_hbn / math.sqrt(3.0), 0.25 * c_hbn)
        ax = ax_override_unit if ax_override_unit is not None else (0.0, 0.0, 1.0)
        b_vec_hbn = _resolve_b_vec(ax)
        b_mag_hbn = math.sqrt(b_vec_hbn[0] ** 2 + b_vec_hbn[1] ** 2 + b_vec_hbn[2] ** 2)
        t_max_hbn = 0.09 if b_mag_hbn >= 0.5 else (0.015 if b_mag_hbn >= 0.1 else 0.0015)
        base = CCESpec(
            preset_name="hbn_vb_minus",
            structure_or_cif="hbn",
            center_cart_A=b1_cart,
            exclude_positions_A=(b1_cart,),
            # Dense 100% spin-full bath: r_bath = 12.5 A with max_pairs=35000 avoids pair truncation at 5 T
            bath_radius_A=12.5,
            pair_cutoff_A=4.5,
            triple_cutoff_A=2.8,
            order=int(order),
            max_pairs=35000,
            qubit_ms=(0.0, -1.0),
            g_electron=2.0000,
            quantization_axis=ax,
            b_ext_T=b_vec_hbn,
            quadrupole_cq_MHz_by_isotope={"11B": 2.90, "10B": 6.05, "14N": 0.14},
            quadrupole_axis=(0.0, 0.0, 1.0),
            default_max_time_ms=t_max_hbn,
            n_realizations=n_real_eff,
            seed=int(seed),
        )
    else:
        raise KeyError(
            f"Unknown CCE host preset {name!r}; available: 'diamond_nv_minus', '4h_sic_divacancy', "
            "'silicon_donor', 'hbn_vb_minus'."
        )
    if overrides.get("abundance_overrides"):
        phys = _estimate_bath_physics(
            overrides.get("structure_or_cif", base.structure_or_cif),
            overrides["abundance_overrides"],
        )
        rho_eff = float(phys["rho_spin_A3"])
        rho_nat = float(phys["rho_natural_A3"])
        if rho_eff > 1.0e-12 and rho_nat > 1.0e-12:
            dens_ratio = rho_nat / rho_eff
            if abs(dens_ratio - 1.0) > 0.05:
                len_scale = dens_ratio ** (1.0 / 3.0)
                if "bath_radius_A" not in overrides:
                    overrides["bath_radius_A"] = min(250.0, float(base.bath_radius_A) * len_scale)
                if "pair_cutoff_A" not in overrides:
                    overrides["pair_cutoff_A"] = min(120.0, float(base.pair_cutoff_A) * len_scale)
                if "triple_cutoff_A" not in overrides:
                    overrides["triple_cutoff_A"] = min(60.0, float(base.triple_cutoff_A) * len_scale)
                if "default_max_time_ms" not in overrides:
                    rate_eff = float(phys["dipolar_rate_sum"])
                    rate_nat = float(phys["dipolar_rate_natural"])
                    time_scale = (rate_nat / rate_eff) if (rate_eff > 1.0e-12 and rate_nat > 1.0e-12) else dens_ratio
                    overrides["default_max_time_ms"] = min(5.0e3, float(base.default_max_time_ms) * time_scale)
    if overrides:
        base = replace(base, **overrides)
    return base


def list_cce_host_presets() -> Tuple[str, ...]:
    return ("diamond_nv_minus", "4h_sic_divacancy", "silicon_defect", "silicon_donor", "hbn_vb_minus")


# ============================================================================
# 2. Spin Operator Cache, Dipolar Tensors & Batched Hahn-Echo Trace Kernel
# ============================================================================


_SPIN_MAT_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_spin_ops(spin_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns cached `(Ix, Iy, Iz, I_eye)` complex128 matrices of dimension `2I + 1`."""
    two_i = int(round(2.0 * float(spin_val)))
    if two_i not in _SPIN_MAT_CACHE:
        s_ops = spin_matrices(0.5 * two_i)
        ix, iy, iz = s_ops["Sx"], s_ops["Sy"], s_ops["Sz"]
        eye = np.eye(two_i + 1, dtype=np.complex128)
        _SPIN_MAT_CACHE[two_i] = (
            np.asarray(ix, dtype=np.complex128),
            np.asarray(iy, dtype=np.complex128),
            np.asarray(iz, dtype=np.complex128),
            eye,
        )
    return _SPIN_MAT_CACHE[two_i]


def compute_hyperfine_dipole_tensors_Hz(
    positions_rel_A: np.ndarray,
    gamma_MHz_per_T: np.ndarray,
    *,
    g_electron: float = 2.0028,
) -> np.ndarray:
    """
    Computes exact SI point-dipole electron-nuclear hyperfine tensors `A_n` [`(N, 3, 3)` in `Hz`]:
        `A_{n, uv} = (mu_0 / 4pi h) * (g_e mu_B) * (h gamma_n) * (3 r_hat_u r_hat_v - delta_{uv}) / r_n^3`.
    """
    pos = np.asarray(positions_rel_A, dtype=np.float64).reshape(-1, 3)
    gam = np.asarray(gamma_MHz_per_T, dtype=np.float64).reshape(-1)
    n = pos.shape[0]
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    r = np.maximum(1.0e-9, np.linalg.norm(pos, axis=1))
    r_hat = pos / r[:, None]
    pref = _HYPERFINE_DIP_HZ_A3_PER_GE_GAMMA * float(g_electron) * gam / (r ** 3)
    rr = np.einsum("nu,nv->nuv", r_hat, r_hat)
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    return pref[:, None, None] * (3.0 * rr - eye3)


def compute_nuclear_dipole_tensors_Hz(
    dr_nm_A: np.ndarray,
    gamma_n_MHz_per_T: np.ndarray,
    gamma_m_MHz_per_T: np.ndarray,
) -> np.ndarray:
    """
    Computes exact SI nuclear-nuclear magnetic dipole-dipole tensors `D_{nm}` [`(M, 3, 3)` in `Hz`]:
        `D_{nm, uv} = (mu_0 h gamma_n gamma_m / 4pi r_{nm}^3) * (delta_{uv} - 3 r_hat_u r_hat_v)`.
    """
    dr = np.asarray(dr_nm_A, dtype=np.float64).reshape(-1, 3)
    g1 = np.asarray(gamma_n_MHz_per_T, dtype=np.float64).reshape(-1)
    g2 = np.asarray(gamma_m_MHz_per_T, dtype=np.float64).reshape(-1)
    m = dr.shape[0]
    if m == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    r = np.maximum(1.0e-9, np.linalg.norm(dr, axis=1))
    r_hat = dr / r[:, None]
    pref = _NUC_DIP_HZ_A3_PER_GAMMA2 * g1 * g2 / (r ** 3)
    rr = np.einsum("mu,mv->muv", r_hat, r_hat)
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    return pref[:, None, None] * (eye3 - 3.0 * rr)


def _batched_hahn_echo_coherence(
    h_alpha_Hz: np.ndarray,
    h_beta_Hz: np.ndarray,
    tau_s: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    r"""
    Evaluates the exact unpolarized-bath Hahn-echo (`\pi/2 - \tau - \pi - \tau`, total time `t = 2\tau`)
    cluster coherence `L_C(2\tau)` for a batch of `M` clusters of Hilbert dimension `D`:
        `L_C(2\tau) = (1 / D) \mathrm{Tr}[ e^{+i 2\pi H_\alpha \tau} e^{+i 2\pi H_\beta \tau} e^{-i 2\pi H_\alpha \tau} e^{-i 2\pi H_\beta \tau} ]`
    using the unitary eigenbasis identity
        `L_C(2\tau) = (1 / D) \sum_{k, l} |P_{lk}(\tau)|^2 e^{i 2\pi (\lambda_{\beta, l} - \lambda_{\beta, k}) \tau}`,
    where `P(\tau) = W^\dagger \mathrm{diag}(e^{-i 2\pi \lambda_\alpha \tau}) W` and `W = V_\alpha^\dagger V_\beta`.
    Returns complex128 array of shape `(M, N_t)`.
    """
    m_tot, d_dim, _ = h_alpha_Hz.shape
    n_t = tau_s.size
    if m_tot == 0:
        return np.ones((0, n_t), dtype=np.complex128)

    out = np.empty((m_tot, n_t), dtype=np.complex128)
    two_pi_tau = (2.0 * math.pi) * np.asarray(tau_s, dtype=np.float64).reshape(1, 1, n_t)

    # Adjust chunk size inversely with D^2 to keep scratch memory < 16 MiB
    c_sz = max(8, min(int(chunk_size), max(8, 4096 // max(1, d_dim * d_dim))))

    for i0 in range(0, m_tot, c_sz):
        i1 = min(m_tot, i0 + c_sz)
        ha = 0.5 * (h_alpha_Hz[i0:i1] + np.swapaxes(h_alpha_Hz[i0:i1].conj(), -1, -2))
        hb = 0.5 * (h_beta_Hz[i0:i1] + np.swapaxes(h_beta_Hz[i0:i1].conj(), -1, -2))
        lam_a, va = np.linalg.eigh(ha)  # (mc, D), (mc, D, D)
        lam_b, vb = np.linalg.eigh(hb)
        w_ov = np.einsum("mji,mjk->mik", va.conj(), vb)  # (mc, D, D)

        ph_a = np.exp(-1.0j * lam_a[:, :, None] * two_pi_tau)  # (mc, D, N_t)
        # P_{m, l, k, t} = sum_i W^*_{m, i, l} * ph_a_{m, i, t} * W_{m, i, k}
        wp = np.einsum("mil,mit->milt", w_ov.conj(), ph_a)
        p_mat = np.einsum("milt,mik->mlkt", wp, w_ov)
        p_abs2 = (p_mat.real * p_mat.real + p_mat.imag * p_mat.imag)  # (mc, D, D, N_t)

        dlam_b = lam_b[:, :, None] - lam_b[:, None, :]  # (mc, D_l, D_k)
        ph_b = np.exp(1.0j * dlam_b[:, :, :, None] * two_pi_tau[:, None, :, :])  # (mc, D, D, N_t)
        out[i0:i1, :] = np.sum(p_abs2 * ph_b, axis=(1, 2)) / float(d_dim)

    return out


# ============================================================================
# 3. Single-Realization CCE-1 / CCE-2 / CCE-3 Evaluation
# ============================================================================


def _stabilize_irreducible_factor(raw_tilde: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """
    Guards `\tilde{L}_C(t) = L_C(t) / denom(t)` against exact zero-denominator nodes (`|denom| <= 1e-12`)
    without clamping valid `|\tilde{L}_C| > 1` ratios that are required for exact cluster cancellation.
    """
    return np.where(np.abs(denom) > 1.0e-12, raw_tilde, 1.0 + 0.0j)


def _resolve_cce_axes(spec: CCESpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_vec = np.asarray(spec.b_ext_T, dtype=np.float64).reshape(3)
    b_norm = float(np.linalg.norm(b_vec))
    if spec.quantization_axis is not None:
        z_e = np.asarray(spec.quantization_axis, dtype=np.float64).reshape(3)
    elif b_norm > 1.0e-12:
        z_e = b_vec / b_norm
    else:
        z_e = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_e = z_e / max(1.0e-15, float(np.linalg.norm(z_e)))
    q_ax = np.asarray(spec.quadrupole_axis, dtype=np.float64).reshape(3)
    q_ax = q_ax / max(1.0e-15, float(np.linalg.norm(q_ax)))
    return z_e, b_vec, q_ax


def _pack_bath_for_cpp(
    bath: Mapping[str, Any],
    spec: CCESpec,
    custom_site_hyperfine_Hz: Mapping[int, np.ndarray] | None,
) -> Dict[str, Any]:
    n_spins = int(bath["n_nuclear_spins"])
    isotopes: List[str] = list(bath["isotopes"])
    cq_arr = np.array(
        [float(spec.quadrupole_cq_MHz_by_isotope.get(isotopes[n], 0.0)) for n in range(n_spins)],
        dtype=np.float64,
    )
    d: Dict[str, Any] = {
        "pos_A": np.ascontiguousarray(bath["positions_rel_A"], dtype=np.float64).reshape(n_spins, 3),
        "two_spins": np.ascontiguousarray(np.round(2.0 * np.asarray(bath["spins"], dtype=np.float64)), dtype=np.int32),
        "gammas": np.ascontiguousarray(bath["gamma_MHz_per_T"], dtype=np.float64).reshape(n_spins),
        "cq_MHz": cq_arr,
        "override_indices": None,
        "override_a_Hz": None,
    }
    if custom_site_hyperfine_Hz:
        n_cand = int(bath.get("n_candidate_lattice_sites", n_spins))
        site_ids = bath.get("lattice_site_indices")
        lat_to_spin = (
            {int(lat_i): s_i for s_i, lat_i in enumerate(site_ids)}
            if site_ids is not None
            else {s_i: s_i for s_i in range(n_spins)}
        )
        ov_idx: List[int] = []
        ov_mat: List[np.ndarray] = []
        for idx_s, a_ov in custom_site_hyperfine_Hz.items():
            ii = int(idx_s)
            if ii < 0 or ii >= n_cand:
                raise ValueError(
                    f"custom_site_hyperfine_Hz lattice site index {ii} out of range [0, {n_cand})."
                )
            if ii in lat_to_spin:
                ov_idx.append(int(lat_to_spin[ii]))
                ov_mat.append(np.asarray(a_ov, dtype=np.float64).reshape(3, 3))
        if ov_idx:
            d["override_indices"] = ov_idx
            d["override_a_Hz"] = np.ascontiguousarray(np.stack(ov_mat, axis=0), dtype=np.float64)
    return d


def evaluate_cce_realization(
    spec: CCESpec,
    times_ms: np.ndarray,
    *,
    realization_seed: int,
    custom_site_hyperfine_Hz: Mapping[int, np.ndarray] | None = None,
    use_cpp: bool = True,
    _warn_divergence: bool = True,
) -> Dict[str, Any]:
    r"""
    Generates one random nuclear-spin-bath realization via `F11` and evaluates the CCE coherence
    curve `\mathcal{L}(t)` up to `spec.order` (`1`, `2`, `3`, or `4`) at total echo times `times_ms` (`t = 2\tau`).
    """
    t_ms = np.asarray(times_ms, dtype=np.float64).reshape(-1)
    tau_s = 0.5 * (t_ms * 1.0e-3)  # Hahn echo t_total = 2 * tau
    n_t = t_ms.size

    bath = generate_nuclear_spin_bath(
        spec.structure_or_cif,
        center_cart_A=spec.center_cart_A,
        cutoff_radius_A=spec.bath_radius_A,
        min_radius_A=spec.min_radius_A,
        exclude_positions_A=spec.exclude_positions_A,
        exclude_tol_A=spec.exclude_tol_A,
        abundance_overrides=spec.abundance_overrides,
        seed=int(realization_seed),
    )
    n_spins = int(bath["n_nuclear_spins"])
    if n_spins == 0:
        ones = np.ones(n_t, dtype=np.complex128)
        return {
            "n_nuclear_spins": 0,
            "n_pairs": 0,
            "n_triples": 0,
            "n_quads": 0,
            "coherence_cce1": ones,
            "coherence_cce2": ones.copy(),
            "coherence_cce3": ones.copy(),
            "coherence_cce4": ones.copy(),
            "coherence": ones.copy(),
        }

    cpp_mod = _try_load_cce_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        z_e_c, b_vec_c, q_ax_c = _resolve_cce_axes(spec)
        packed = _pack_bath_for_cpp(bath, spec, custom_site_hyperfine_Hz)
        rc = cpp_mod.evaluate_cce_batch_cpp(
            baths=[packed],
            tau_s=np.ascontiguousarray(tau_s, dtype=np.float64),
            order=int(spec.order),
            pair_cutoff_A=float(spec.pair_cutoff_A),
            triple_cutoff_A=float(spec.triple_cutoff_A),
            quad_cutoff_A=float(spec.quad_cutoff_A),
            max_pairs=int(spec.max_pairs),
            max_triples=int(spec.max_triples),
            max_quads=int(spec.max_quads),
            m_alpha=float(spec.qubit_ms[0]),
            m_beta=float(spec.qubit_ms[1]),
            g_electron=float(spec.g_electron),
            z_e=(float(z_e_c[0]), float(z_e_c[1]), float(z_e_c[2])),
            b_ext_T=(float(b_vec_c[0]), float(b_vec_c[1]), float(b_vec_c[2])),
            quad_axis=(float(q_ax_c[0]), float(q_ax_c[1]), float(q_ax_c[2])),
        )[0]
        out_cpp = dict(rc)
        if _warn_divergence:
            _coh_c = np.asarray(out_cpp["coherence"])
            _max_l = float(np.max(np.abs(_coh_c))) if _coh_c.size > 0 else 0.0
            if (not np.all(np.isfinite(_coh_c))) or _max_l > 1.05:
                import warnings as _warnings
                _warnings.warn(
                    f"CCE cluster expansion diverged beyond the physical bound |L(t)| <= 1 "
                    f"(max |L| = {_max_l:.3g}), likely due to low-field ESEEM near-zero subcluster "
                    "denominators or insufficient CCE order; use a higher magnetic field or sample at "
                    "nuclear Larmor revival times 2k/(gamma*B).",
                    UserWarning,
                    stacklevel=2,
                )
        return out_cpp

    pos_A = bath["positions_rel_A"]  # (N, 3)
    spins = bath["spins"]  # (N,)
    gammas = bath["gamma_MHz_per_T"]  # (N,)
    isotopes: List[str] = bath["isotopes"]

    b_vec = np.asarray(spec.b_ext_T, dtype=np.float64).reshape(3)
    b_norm = float(np.linalg.norm(b_vec))
    if spec.quantization_axis is not None:
        z_e = np.asarray(spec.quantization_axis, dtype=np.float64).reshape(3)
    elif b_norm > 1.0e-12:
        z_e = b_vec / b_norm
    else:
        z_e = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_e = z_e / max(1.0e-15, float(np.linalg.norm(z_e)))

    q_ax = np.asarray(spec.quadrupole_axis, dtype=np.float64).reshape(3)
    q_ax = q_ax / max(1.0e-15, float(np.linalg.norm(q_ax)))

    a_tensors_Hz = compute_hyperfine_dipole_tensors_Hz(pos_A, gammas, g_electron=spec.g_electron)
    if custom_site_hyperfine_Hz:
        n_cand = int(bath.get("n_candidate_lattice_sites", n_spins))
        site_ids = bath.get("lattice_site_indices")
        lat_to_spin = (
            {int(lat_i): s_i for s_i, lat_i in enumerate(site_ids)}
            if site_ids is not None
            else {s_i: s_i for s_i in range(n_spins)}
        )
        for idx_s, a_ov in custom_site_hyperfine_Hz.items():
            ii = int(idx_s)
            if ii < 0 or ii >= n_cand:
                raise ValueError(
                    f"custom_site_hyperfine_Hz lattice site index {ii} out of range [0, {n_cand})."
                )
            if ii in lat_to_spin:
                a_tensors_Hz[int(lat_to_spin[ii])] = np.asarray(a_ov, dtype=np.float64).reshape(3, 3)

    # Secular hyperfine field vector a_n = z_e . A_n [Hz] (shape (N, 3))
    a_vecs_Hz = np.einsum("u,nuv->nv", z_e, a_tensors_Hz)
    # Nuclear Zeeman vector omega_L,n = -gamma_n * B [Hz] (shape (N, 3))
    zeeman_vecs_Hz = -(gammas[:, None] * 1.0e6) * b_vec[None, :]

    m_a, m_b = float(spec.qubit_ms[0]), float(spec.qubit_ms[1])

    # Precompute single-spin Hamiltonians h1_alpha[n], h1_beta[n] in Hz
    h1_alpha: List[np.ndarray] = []
    h1_beta: List[np.ndarray] = []
    two_spins = np.round(2.0 * spins).astype(np.int32)

    for n in range(n_spins):
        ix, iy, iz, eye_n = _get_spin_ops(float(spins[n]))
        iq = q_ax[0] * ix + q_ax[1] * iy + q_ax[2] * iz
        cq_mhz = float(spec.quadrupole_cq_MHz_by_isotope.get(isotopes[n], 0.0))
        i_val = float(spins[n])
        if abs(cq_mhz) > 0.0 and i_val >= 1.0 - 1.0e-9:
            # H_Q / h = [e^2 q Q / (4 I (2I - 1) h)] * (3 I_q^2 - I(I+1))
            nu_q_pref_Hz = (cq_mhz * 1.0e6) / (4.0 * i_val * (2.0 * i_val - 1.0))
            hq_Hz = nu_q_pref_Hz * (3.0 * (iq @ iq) - (i_val * (i_val + 1.0)) * eye_n)
        else:
            hq_Hz = np.zeros_like(eye_n)

        fa = zeeman_vecs_Hz[n] + m_a * a_vecs_Hz[n]
        fb = zeeman_vecs_Hz[n] + m_b * a_vecs_Hz[n]
        h1_alpha.append(fa[0] * ix + fa[1] * iy + fa[2] * iz + hq_Hz)
        h1_beta.append(fb[0] * ix + fb[1] * iy + fb[2] * iz + hq_Hz)

    # ---- CCE-1: group single spins by Hilbert dimension 2I+1 ----
    l1_each = np.ones((n_spins, n_t), dtype=np.complex128)
    for two_i_val in sorted(set(int(x) for x in two_spins)):
        idxs = [n for n in range(n_spins) if int(two_spins[n]) == two_i_val]
        ha_b = np.stack([h1_alpha[n] for n in idxs], axis=0)
        hb_b = np.stack([h1_beta[n] for n in idxs], axis=0)
        l1_grp = _batched_hahn_echo_coherence(ha_b, hb_b, tau_s)
        for k_loc, n_glob in enumerate(idxs):
            l1_each[n_glob] = l1_grp[k_loc]

    l_cce1 = np.prod(l1_each, axis=0)
    if int(spec.order) <= 1 or n_spins < 2:
        return {
            "n_nuclear_spins": n_spins,
            "n_pairs": 0,
            "n_triples": 0,
            "n_quads": 0,
            "coherence_cce1": l_cce1,
            "coherence_cce2": l_cce1.copy(),
            "coherence_cce3": l_cce1.copy(),
            "coherence_cce4": l_cce1.copy(),
            "coherence": l_cce1.copy(),
        }

    # ---- CCE-2: enumerate pairs within `pair_cutoff_A` ----
    dr_mat = pos_A[None, :, :] - pos_A[:, None, :]  # dr[i, j] = r_j - r_i
    dist_mat = np.linalg.norm(dr_mat, axis=-1)
    pi_arr, pj_arr = np.where((np.triu(dist_mat, k=1) > 1.0e-6) & (np.triu(dist_mat, k=1) <= float(spec.pair_cutoff_A)))
    if pi_arr.size > int(spec.max_pairs):
        # Keep the strongest dipolarly coupled (shortest internuclear distance) pairs
        d_sub = dist_mat[pi_arr, pj_arr]
        keep_ord = np.argsort(d_sub, kind="mergesort")[: int(spec.max_pairs)]
        pi_arr = pi_arr[keep_ord]
        pj_arr = pj_arr[keep_ord]

    n_pairs = int(pi_arr.size)
    if n_pairs == 0:
        return {
            "n_nuclear_spins": n_spins,
            "n_pairs": 0,
            "n_triples": 0,
            "n_quads": 0,
            "coherence_cce1": l_cce1,
            "coherence_cce2": l_cce1.copy(),
            "coherence_cce3": l_cce1.copy(),
            "coherence_cce4": l_cce1.copy(),
            "coherence": l_cce1.copy(),
        }

    dr_pairs = dr_mat[pi_arr, pj_arr]
    d_tensors_Hz = compute_nuclear_dipole_tensors_Hz(dr_pairs, gammas[pi_arr], gammas[pj_arr])

    # Group pairs by `(two_I_i, two_I_j)` so Kronecker products are vectorized per dimension block!
    pair_groups: Dict[Tuple[int, int], List[int]] = {}
    for p_idx in range(n_pairs):
        key_g = (int(two_spins[int(pi_arr[p_idx])]), int(two_spins[int(pj_arr[p_idx])]))
        pair_groups.setdefault(key_g, []).append(p_idx)

    tilde_l2 = np.ones((n_pairs, n_t), dtype=np.complex128)
    for (ti1, ti2), p_indices in pair_groups.items():
        ix1, iy1, iz1, e1 = _get_spin_ops(0.5 * ti1)
        ix2, iy2, iz2, e2 = _get_spin_ops(0.5 * ti2)
        d12 = (ti1 + 1) * (ti2 + 1)
        # Precompute the 9 two-spin basis operators I_{1u} x I_{2v} once per spin-species pair!
        ops1 = (ix1, iy1, iz1)
        ops2 = (ix2, iy2, iz2)
        kron_12 = np.array(
            [[np.kron(ops1[u], ops2[v]) for v in range(3)] for u in range(3)],
            dtype=np.complex128,
        )  # (3, 3, d12, d12)

        p_arr = np.array(p_indices, dtype=np.int32)
        i_nodes = pi_arr[p_arr]
        j_nodes = pj_arr[p_arr]
        m_grp = p_arr.size

        h_dip_grp = np.einsum("muv,uvab->mab", d_tensors_Hz[p_arr], kron_12)  # (m_grp, d12, d12)
        ha1_grp = np.stack([h1_alpha[int(i)] for i in i_nodes], axis=0)
        ha2_grp = np.stack([h1_alpha[int(j)] for j in j_nodes], axis=0)
        hb1_grp = np.stack([h1_beta[int(i)] for i in i_nodes], axis=0)
        hb2_grp = np.stack([h1_beta[int(j)] for j in j_nodes], axis=0)

        # Batched Kronecker sum H1 x I2 + I1 x H2 + H_dip
        ha_pair = (
            np.einsum("mab,cd->macbd", ha1_grp, e2).reshape(m_grp, d12, d12)
            + np.einsum("ab,mcd->macbd", e1, ha2_grp).reshape(m_grp, d12, d12)
            + h_dip_grp
        )
        hb_pair = (
            np.einsum("mab,cd->macbd", hb1_grp, e2).reshape(m_grp, d12, d12)
            + np.einsum("ab,mcd->macbd", e1, hb2_grp).reshape(m_grp, d12, d12)
            + h_dip_grp
        )
        l2_grp = _batched_hahn_echo_coherence(ha_pair, hb_pair, tau_s)
        denom_grp = l1_each[i_nodes] * l1_each[j_nodes]
        tilde_grp = _stabilize_irreducible_factor(
            l2_grp / np.where(np.abs(denom_grp) > 1.0e-12, denom_grp, 1.0),
            denom_grp,
        )
        tilde_l2[p_arr] = tilde_grp

    l_cce2 = l_cce1 * np.prod(tilde_l2, axis=0)
    if int(spec.order) <= 2 or n_spins < 3:
        if _warn_divergence:
            _max_l_py = float(np.max(np.abs(l_cce2))) if l_cce2.size > 0 else 0.0
            if (not np.all(np.isfinite(l_cce2))) or _max_l_py > 1.05:
                import warnings as _warnings
                _warnings.warn(
                    f"CCE cluster expansion diverged beyond the physical bound |L(t)| <= 1 "
                    f"(max |L| = {_max_l_py:.3g}), likely due to low-field ESEEM near-zero subcluster "
                    "denominators or insufficient CCE order; use a higher magnetic field or sample at "
                    "nuclear Larmor revival times 2k/(gamma*B).",
                    UserWarning,
                    stacklevel=2,
                )
        return {
            "n_nuclear_spins": n_spins,
            "n_pairs": n_pairs,
            "n_triples": 0,
            "n_quads": 0,
            "coherence_cce1": l_cce1,
            "coherence_cce2": l_cce2,
            "coherence_cce3": l_cce2.copy(),
            "coherence_cce4": l_cce2.copy(),
            "coherence": l_cce2.copy(),
        }

    # ---- Optional CCE-3: connected 3-spin clusters within `triple_cutoff_A` ----
    r3_cut = float(spec.triple_cutoff_A)
    pair_lookup: Dict[Tuple[int, int], int] = {
        (int(pi_arr[p]), int(pj_arr[p])): p for p in range(n_pairs)
    }
    adj3: List[List[int]] = [[] for _ in range(n_spins)]
    for p in range(n_pairs):
        ia, ib = int(pi_arr[p]), int(pj_arr[p])
        if dist_mat[ia, ib] <= r3_cut:
            adj3[ia].append(ib)
            adj3[ib].append(ia)

    triples_set: set[Tuple[int, int, int]] = set()
    for center in range(n_spins):
        nbs = sorted(adj3[center])
        for idx_a in range(len(nbs)):
            for idx_b in range(idx_a + 1, len(nbs)):
                tri = tuple(sorted((center, nbs[idx_a], nbs[idx_b])))
                triples_set.add(tri)  # connected 3-spin graph (>= 2 bonds within r3_cut)

    triples_list = sorted(triples_set)
    if len(triples_list) > int(spec.max_triples):
        triples_list.sort(key=lambda t: dist_mat[t[0], t[1]] + dist_mat[t[1], t[2]] + dist_mat[t[0], t[2]])
        triples_list = triples_list[: int(spec.max_triples)]

    n_triples = len(triples_list)
    tilde_l3 = np.ones((max(1, n_triples), n_t), dtype=np.complex128)
    l_cce3 = l_cce2.copy()
    if n_triples > 0:
        for tr_idx, (i, j, k) in enumerate(triples_list):
            ops_i = _get_spin_ops(float(spins[i]))
            ops_j = _get_spin_ops(float(spins[j]))
            ops_k = _get_spin_ops(float(spins[k]))
            ei, ej, ek = ops_i[3], ops_j[3], ops_k[3]

            def _kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
                return np.kron(np.kron(a, b), c)

            ha3 = _kron3(h1_alpha[i], ej, ek) + _kron3(ei, h1_alpha[j], ek) + _kron3(ei, ej, h1_alpha[k])
            hb3 = _kron3(h1_beta[i], ej, ek) + _kron3(ei, h1_beta[j], ek) + _kron3(ei, ej, h1_beta[k])

            for u_idx, v_idx, pos_slot in ((i, j, "ij"), (i, k, "ik"), (j, k, "jk")):
                d_uv = compute_nuclear_dipole_tensors_Hz(
                    (pos_A[v_idx] - pos_A[u_idx])[None, :],
                    np.array([gammas[u_idx]]),
                    np.array([gammas[v_idx]]),
                )[0]
                ou = _get_spin_ops(float(spins[u_idx]))
                ov = _get_spin_ops(float(spins[v_idx]))
                for a_c in range(3):
                    for b_c in range(3):
                        val_d = float(d_uv[a_c, b_c])
                        if abs(val_d) <= 1.0e-12:
                            continue
                        if pos_slot == "ij":
                            term = _kron3(ou[a_c], ov[b_c], ek)
                        elif pos_slot == "ik":
                            term = _kron3(ou[a_c], ej, ov[b_c])
                        else:
                            term = _kron3(ei, ou[a_c], ov[b_c])
                        ha3 = ha3 + val_d * term
                        hb3 = hb3 + val_d * term

            l3_val = _batched_hahn_echo_coherence(ha3[None, :, :], hb3[None, :, :], tau_s)[0]
            denom3 = l1_each[i] * l1_each[j] * l1_each[k]
            for pa, pb in ((i, j), (i, k), (j, k)):
                p_id = pair_lookup.get((pa, pb))
                if p_id is not None:
                    denom3 = denom3 * tilde_l2[p_id]
            tilde3 = _stabilize_irreducible_factor(
                l3_val / np.where(np.abs(denom3) > 1.0e-12, denom3, 1.0),
                denom3,
            )
            tilde_l3[tr_idx] = tilde3
            l_cce3 = l_cce3 * tilde3

    if int(spec.order) <= 3 or n_spins < 4:
        if _warn_divergence:
            _max_l_py = float(np.max(np.abs(l_cce3))) if l_cce3.size > 0 else 0.0
            if (not np.all(np.isfinite(l_cce3))) or _max_l_py > 1.05:
                import warnings as _warnings
                _warnings.warn(
                    f"CCE cluster expansion diverged beyond the physical bound |L(t)| <= 1 "
                    f"(max |L| = {_max_l_py:.3g}), likely due to low-field ESEEM near-zero subcluster "
                    "denominators or insufficient CCE order; use a higher magnetic field or sample at "
                    "nuclear Larmor revival times 2k/(gamma*B).",
                    UserWarning,
                    stacklevel=2,
                )
        return {
            "n_nuclear_spins": n_spins,
            "n_pairs": n_pairs,
            "n_triples": n_triples,
            "n_quads": 0,
            "coherence_cce1": l_cce1,
            "coherence_cce2": l_cce2,
            "coherence_cce3": l_cce3,
            "coherence_cce4": l_cce3.copy(),
            "coherence": l_cce3,
        }

    # ---- Optional CCE-4: connected 4-spin clusters within `quad_cutoff_A` ----
    r4_cut = float(spec.quad_cutoff_A)
    adj4: List[List[int]] = [[] for _ in range(n_spins)]
    for p in range(n_pairs):
        ia, ib = int(pi_arr[p]), int(pj_arr[p])
        if dist_mat[ia, ib] <= r4_cut:
            adj4[ia].append(ib)
            adj4[ib].append(ia)
    for nb_l in adj4:
        nb_l.sort()

    quads_set: set[Tuple[int, int, int, int]] = set()
    for center in range(n_spins):
        nbs = adj4[center]
        for x in range(len(nbs)):
            for y in range(x + 1, len(nbs)):
                for z_i in range(y + 1, len(nbs)):
                    q4 = tuple(sorted((center, nbs[x], nbs[y], nbs[z_i])))
                    quads_set.add(q4)  # type: ignore[arg-type]
        for b in nbs:
            if b <= center:
                continue
            for u in nbs:
                if u == b:
                    continue
                for v in adj4[b]:
                    if v == center or v == u:
                        continue
                    q4 = tuple(sorted((u, center, b, v)))
                    quads_set.add(q4)  # type: ignore[arg-type]

    quads_list = sorted(quads_set)
    if len(quads_list) > int(spec.max_quads):
        quads_list.sort(
            key=lambda q: sum(dist_mat[q[a], q[b]] for a in range(4) for b in range(a + 1, 4))
        )
        quads_list = quads_list[: int(spec.max_quads)]

    n_quads = len(quads_list)
    l_cce4 = l_cce3.copy()
    if n_quads > 0:
        triple_lookup = {tri: tr_idx for tr_idx, tri in enumerate(triples_list)}

        def _kron4(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
            return np.kron(np.kron(a, b), np.kron(c, d))

        for q in quads_list:
            ops4 = [_get_spin_ops(float(spins[q[a]])) for a in range(4)]
            eyes = [ops4[a][3] for a in range(4)]
            ha4 = (
                _kron4(h1_alpha[q[0]], eyes[1], eyes[2], eyes[3])
                + _kron4(eyes[0], h1_alpha[q[1]], eyes[2], eyes[3])
                + _kron4(eyes[0], eyes[1], h1_alpha[q[2]], eyes[3])
                + _kron4(eyes[0], eyes[1], eyes[2], h1_alpha[q[3]])
            )
            hb4 = (
                _kron4(h1_beta[q[0]], eyes[1], eyes[2], eyes[3])
                + _kron4(eyes[0], h1_beta[q[1]], eyes[2], eyes[3])
                + _kron4(eyes[0], eyes[1], h1_beta[q[2]], eyes[3])
                + _kron4(eyes[0], eyes[1], eyes[2], h1_beta[q[3]])
            )
            for a_pos in range(4):
                for b_pos in range(a_pos + 1, 4):
                    ua, ub = q[a_pos], q[b_pos]
                    d_ab = compute_nuclear_dipole_tensors_Hz(
                        (pos_A[ub] - pos_A[ua])[None, :],
                        np.array([gammas[ua]]),
                        np.array([gammas[ub]]),
                    )[0]
                    for ac in range(3):
                        for bc in range(3):
                            val_d = float(d_ab[ac, bc])
                            if abs(val_d) <= 1.0e-12:
                                continue
                            mats = list(eyes)
                            mats[a_pos] = ops4[a_pos][ac]
                            mats[b_pos] = ops4[b_pos][bc]
                            term = _kron4(mats[0], mats[1], mats[2], mats[3])
                            ha4 = ha4 + val_d * term
                            hb4 = hb4 + val_d * term

            l4_val = _batched_hahn_echo_coherence(ha4[None, :, :], hb4[None, :, :], tau_s)[0]
            denom4 = l1_each[q[0]] * l1_each[q[1]] * l1_each[q[2]] * l1_each[q[3]]
            for a_pos in range(4):
                for b_pos in range(a_pos + 1, 4):
                    p_id = pair_lookup.get((q[a_pos], q[b_pos]))
                    if p_id is not None:
                        denom4 = denom4 * tilde_l2[p_id]
            for s3 in ((q[0], q[1], q[2]), (q[0], q[1], q[3]), (q[0], q[2], q[3]), (q[1], q[2], q[3])):
                t_id = triple_lookup.get(s3)
                if t_id is not None:
                    denom4 = denom4 * tilde_l3[t_id]
            tilde4 = _stabilize_irreducible_factor(
                l4_val / np.where(np.abs(denom4) > 1.0e-12, denom4, 1.0),
                denom4,
            )
            l_cce4 = l_cce4 * tilde4

    if _warn_divergence:
        _max_l_py = float(np.max(np.abs(l_cce4))) if l_cce4.size > 0 else 0.0
        if (not np.all(np.isfinite(l_cce4))) or _max_l_py > 1.05:
            import warnings as _warnings
            _warnings.warn(
                f"CCE cluster expansion diverged beyond the physical bound |L(t)| <= 1 "
                f"(max |L| = {_max_l_py:.3g}), likely due to low-field ESEEM near-zero subcluster "
                "denominators or insufficient CCE order; use a higher magnetic field or sample at "
                "nuclear Larmor revival times 2k/(gamma*B).",
                UserWarning,
                stacklevel=2,
            )

    return {
        "n_nuclear_spins": n_spins,
        "n_pairs": n_pairs,
        "n_triples": n_triples,
        "n_quads": n_quads,
        "coherence_cce1": l_cce1,
        "coherence_cce2": l_cce2,
        "coherence_cce3": l_cce3,
        "coherence_cce4": l_cce4,
        "coherence": l_cce4,
    }


# ============================================================================
# 4. Stretched-Exponential Envelope Fitting & Ensemble Jackknife CCE Solver
# ============================================================================


def fit_cce_stretched_exponential(
    times_ms: np.ndarray,
    coherence_envelope: np.ndarray,
    *,
    use_upper_envelope_if_modulated: bool = True,
) -> Dict[str, float]:
    r"""
    Fits `|\mathcal{L}(t)|` to `\exp(-(t / T_2)^n)` via `levenberg_marquardt_least_squares`.
    When low-field ESEEM modulations cause non-monotonic revivals, extracts local revival peaks
    so `T_2` reflects the true irreversible decoherence envelope rather than the first ESEEM dip.
    """
    t = np.asarray(times_ms, dtype=np.float64).reshape(-1)
    y_raw = np.clip(np.asarray(coherence_envelope, dtype=np.float64).reshape(-1), 0.0, 1.05)
    if t.size < 3:
        return {"T2_ms": float("nan"), "stretch_exponent": float("nan"), "fit_rmse": float("nan")}

    # Detect non-monotonic ESEEM revivals via grid-spacing-independent bounce above running minimum
    running_min = np.minimum.accumulate(y_raw)
    max_bounce = float(np.max(y_raw - running_min)) if y_raw.size > 1 else 0.0
    is_modulated = bool(use_upper_envelope_if_modulated and max_bounce > 0.08 and t.size >= 8)
    if is_modulated:
        # Select t=0 + future-unexceeded local maxima (revival peaks not exceeded by any later point)
        rev_cummax = np.maximum.accumulate(y_raw[::-1])[::-1]
        all_local_max: List[int] = []
        pk_mask = np.zeros(t.size, dtype=bool)
        pk_mask[0] = True
        for idx in range(1, t.size - 1):
            if y_raw[idx] >= y_raw[idx - 1] and y_raw[idx] >= y_raw[idx + 1]:
                all_local_max.append(idx)
                if y_raw[idx] >= rev_cummax[idx] - 1.0e-12:
                    pk_mask[idx] = True
        if y_raw[-1] >= y_raw[-2] and y_raw[-1] >= rev_cummax[-1] - 1.0e-12:
            all_local_max.append(t.size - 1)
            pk_mask[-1] = True

        # Warn if modulation is coarsely sampled (fewer than ~8 grid points per oscillation cycle)
        if len(all_local_max) >= 2:
            med_pts_per_cycle = float(np.median(np.diff(np.asarray(all_local_max, dtype=np.float64))))
            if med_pts_per_cycle < 8.0:
                import warnings as _warnings
                _warnings.warn(
                    f"Modulated echo curve is coarsely sampled ({med_pts_per_cycle:.1f} grid points per "
                    "modulation peak); envelope fit T2 may be biased by aliasing. Use a finer grid or "
                    "sample directly at revival times 2k/(gamma*B).",
                    UserWarning,
                    stacklevel=2,
                )

        if int(np.sum(pk_mask)) >= 3:
            t_fit = t[pk_mask]
            y_fit = y_raw[pk_mask]
        else:
            t_fit, y_fit = t, rev_cummax
    else:
        t_fit, y_fit = t, y_raw

    # Initial T2 seed from 1/e crossing; if the curve never decayed appreciably, report inf!
    inv_e = math.exp(-1.0)
    if float(np.min(y_fit)) > 0.995:
        return {
            "T2_ms": float("inf"),
            "T2_us": float("inf"),
            "stretch_exponent": float("nan"),
            "fit_rmse": 0.0,
            "eseem_modulated": is_modulated,
        }
    below = np.where(y_fit <= inv_e)[0]
    if below.size > 0:
        ib = int(below[0])
        if ib > 0 and y_fit[ib - 1] > y_fit[ib]:
            frac = (y_fit[ib - 1] - inv_e) / (y_fit[ib - 1] - y_fit[ib])
            t2_init = float(t_fit[ib - 1] + frac * (t_fit[ib] - t_fit[ib - 1]))
        else:
            t2_init = max(1.0e-5, float(t_fit[ib]))
    else:
        y_end = max(1.0e-4, min(0.995, float(y_fit[-1])))
        t2_init = max(1.0e-5, float(t_fit[-1]) / ((-math.log(y_end)) ** 0.5))

    def _res_fn(p: np.ndarray) -> np.ndarray:
        t2_v = max(1.0e-7, float(p[0]))
        n_v = max(0.2, min(6.0, float(p[1])))
        pred = np.exp(-((np.maximum(0.0, t_fit) / t2_v) ** n_v))
        return pred - y_fit

    lm = levenberg_marquardt_least_squares(
        _res_fn,
        np.array([t2_init, 2.0], dtype=np.float64),
        lower=np.array([1.0e-6, 0.3], dtype=np.float64),
        upper=np.array([1.0e4, 5.5], dtype=np.float64),
        max_iter=120,
    )
    t2_opt = float(lm["x"][0])
    n_opt = float(lm["x"][1])
    pred_full = np.exp(-((np.maximum(0.0, t_fit) / t2_opt) ** n_opt))
    rmse = float(np.sqrt(np.mean((pred_full - y_fit) ** 2)))
    if n_opt <= 0.305:
        import warnings as _warnings
        _warnings.warn(
            f"Stretched-exponential fit exponent hit lower bound (n = {n_opt:.3f} <= 0.305, "
            f"RMSE = {rmse:.3f}); T2 = {t2_opt:.4g} ms may be unreliable due to unresolved "
            "modulation or non-exponential decay.",
            UserWarning,
            stacklevel=2,
        )
    # If the optimizer hits the upper box ceiling (1e4 ms), the decay is unresolved on this window.
    if t2_opt >= 9.9e3:
        return {
            "T2_ms": float("inf"),
            "T2_us": float("inf"),
            "stretch_exponent": float("nan"),
            "fit_rmse": rmse,
            "eseem_modulated": is_modulated,
        }
    return {
        "T2_ms": t2_opt,
        "T2_us": t2_opt * 1.0e3,
        "stretch_exponent": n_opt,
        "fit_rmse": rmse,
        "eseem_modulated": is_modulated,
    }


def compute_cce_hahn_echo_t2(
    spec_or_preset: CCESpec | Mapping[str, Any] | str = "diamond_nv_minus",
    *,
    times_ms: Sequence[float] | None = None,
    n_time_points: int = 49,
    custom_site_hyperfine_Hz: Mapping[int, np.ndarray] | None = None,
    use_cpp: bool = True,
    **preset_overrides: Any,
) -> Dict[str, Any]:
    r"""
    Computes disorder-averaged Hahn-echo coherence `\mathcal{L}(t = 2\tau)` and `T_2` (with
    Leave-One-Realization-Out Jackknife uncertainty) via the Cluster-Correlation Expansion (`F19`).
    """
    if isinstance(spec_or_preset, str):
        sp = get_cce_host_preset(spec_or_preset, **preset_overrides)
    elif isinstance(spec_or_preset, CCESpec):
        ov_sp = dict(preset_overrides)
        if "abundance_overrides" in ov_sp and ov_sp["abundance_overrides"] is not None:
            phys_old = _estimate_bath_physics(spec_or_preset.structure_or_cif, spec_or_preset.abundance_overrides)
            phys_new = _estimate_bath_physics(
                ov_sp.get("structure_or_cif", spec_or_preset.structure_or_cif),
                ov_sp["abundance_overrides"],
            )
            rho_old = float(phys_old["rho_spin_A3"])
            rho_new = float(phys_new["rho_spin_A3"])
            if rho_old > 1.0e-12 and rho_new > 1.0e-12:
                dens_ratio = rho_old / rho_new
                if abs(dens_ratio - 1.0) > 0.05:
                    len_scale = dens_ratio ** (1.0 / 3.0)
                    if "bath_radius_A" not in ov_sp:
                        ov_sp["bath_radius_A"] = max(8.0, min(250.0, float(spec_or_preset.bath_radius_A) * len_scale))
                    if "pair_cutoff_A" not in ov_sp:
                        ov_sp["pair_cutoff_A"] = max(3.5, min(120.0, float(spec_or_preset.pair_cutoff_A) * len_scale))
                    if "triple_cutoff_A" not in ov_sp:
                        ov_sp["triple_cutoff_A"] = max(2.0, min(60.0, float(spec_or_preset.triple_cutoff_A) * len_scale))
                    if "default_max_time_ms" not in ov_sp:
                        rate_old = float(phys_old["dipolar_rate_sum"])
                        rate_new = float(phys_new["dipolar_rate_sum"])
                        time_scale = (rate_old / rate_new) if (rate_old > 1.0e-12 and rate_new > 1.0e-12) else dens_ratio
                        ov_sp["default_max_time_ms"] = max(
                            1.0e-3, min(5.0e3, float(spec_or_preset.default_max_time_ms) * time_scale)
                        )
        sp = replace(spec_or_preset, **ov_sp) if ov_sp else spec_or_preset
    elif isinstance(spec_or_preset, Mapping):
        merged = dict(spec_or_preset)
        merged.update(preset_overrides)
        p_nm_raw = merged.get("preset_name", None)
        p_nm_key = str(p_nm_raw).strip().lower().replace("-", "_") if p_nm_raw is not None else ""
        if p_nm_raw is not None and p_nm_key in _KNOWN_PRESET_KEYS:
            p_nm = str(merged.pop("preset_name"))
            sp = get_cce_host_preset(p_nm, **merged)
        elif p_nm_raw is not None and merged.get("structure_or_cif", None) is None:
            raise KeyError(
                f"Unknown CCE host preset {p_nm_raw!r} (no 'structure_or_cif' provided); "
                "available presets: 'diamond_nv_minus', '4h_sic_divacancy', 'silicon_donor', 'hbn_vb_minus'."
            )
        else:
            if "b_field_T" in merged and "b_ext_T" not in merged:
                import numbers as _numbers

                bf = merged.pop("b_field_T")
                if (
                    (isinstance(bf, (_numbers.Real, np.floating, np.integer)) and not isinstance(bf, bool))
                    or (isinstance(bf, np.ndarray) and bf.ndim == 0)
                ):
                    q_ax_in = merged.get("quantization_axis", CCESpec.quantization_axis)
                    if q_ax_in is None:
                        q_ax_in = (0.0, 0.0, 1.0)
                    ax_a = np.asarray(q_ax_in, dtype=np.float64).reshape(3)
                    ax_a = ax_a / max(1.0e-15, float(np.linalg.norm(ax_a)))
                    merged["b_ext_T"] = tuple(float(bf) * float(c) for c in ax_a)
                else:
                    merged["b_ext_T"] = tuple(float(c) for c in bf)
            valid_fields = set(CCESpec.__dataclass_fields__.keys())
            unknown_keys = sorted(k for k in merged if k not in valid_fields)
            if unknown_keys:
                raise ValueError(
                    f"Unknown CCESpec keys {unknown_keys}; valid keys: {sorted(valid_fields)}."
                )
            sp = CCESpec(**merged)
    else:
        raise TypeError(f"Expected CCESpec, preset name, or dict, got {type(spec_or_preset).__name__}.")

    if not (1 <= int(sp.order) <= 4):
        raise ValueError(f"CCE order must be in {{1, 2, 3, 4}}, got {sp.order}.")

    import warnings as _warnings
    if sp.preset_name == "silicon_donor":
        _warnings.warn(
            "silicon_donor preset uses a point-dipole electron spin approximation without the extended "
            "6-valley Kohn-Luttinger shallow-donor Fermi-contact envelope; for quantitative Si:P T2 "
            "provide DFT/Kohn-Luttinger custom_site_hyperfine_Hz.",
            UserWarning,
            stacklevel=2,
        )

    phys_bath = _estimate_bath_physics(sp.structure_or_cif, sp.abundance_overrides)
    b_mag_T = float(np.linalg.norm(np.asarray(sp.b_ext_T, dtype=np.float64).reshape(3)))
    dom_gamma = float(phys_bath["dominant_gamma_MHz_per_T"])
    p_rev_ms: float | None = (
        (2.0e-3 / (dom_gamma * b_mag_T))
        if (dom_gamma > 0.0 and b_mag_T > 1.0e-12)
        else None
    )
    use_revival_snapping = bool(
        p_rev_ms is not None
        and phys_bath["single_dominant_isotope"]
        and p_rev_ms > 0.0
        and b_mag_T < 0.5
    )

    def _build_auto_grid(t_max_val: float, n_pts: int) -> np.ndarray:
        n_eff = max(9, int(n_pts))
        raw = np.linspace(0.0, float(t_max_val), n_eff, dtype=np.float64)
        if use_revival_snapping and p_rev_ms is not None and p_rev_ms <= float(t_max_val) / 3.0:
            k_raw = np.unique(np.maximum(1, np.round(raw[1:] / p_rev_ms).astype(np.int64)))
            if k_raw.size < 8:
                k_raw = np.arange(1, max(9, int(round(float(t_max_val) / p_rev_ms))) + 1, dtype=np.int64)
            return np.concatenate([np.array([0.0], dtype=np.float64), k_raw.astype(np.float64) * p_rev_ms])
        return raw

    auto_time_window = times_ms is None
    if auto_time_window:
        t_arr = _build_auto_grid(float(sp.default_max_time_ms), int(n_time_points))
    else:
        t_arr = np.asarray(times_ms, dtype=np.float64).reshape(-1)
    if t_arr.size < 3:
        raise ValueError("times_ms must contain at least 3 time points.")

    n_r = max(1, int(sp.n_realizations))
    root_ss = np.random.SeedSequence(int(sp.seed))
    child_streams = root_ss.spawn(n_r)
    realization_seeds = [int(ch_ss.generate_state(1, dtype=np.uint32)[0]) for ch_ss in child_streams]

    cpp_mod = _try_load_cce_cpp() if bool(use_cpp) else None
    packed_baths: List[Dict[str, Any]] | None = None
    if cpp_mod is not None:
        packed_baths = []
        for r_seed in realization_seeds:
            bath = generate_nuclear_spin_bath(
                sp.structure_or_cif,
                center_cart_A=sp.center_cart_A,
                cutoff_radius_A=sp.bath_radius_A,
                min_radius_A=sp.min_radius_A,
                exclude_positions_A=sp.exclude_positions_A,
                exclude_tol_A=sp.exclude_tol_A,
                abundance_overrides=sp.abundance_overrides,
                seed=r_seed,
            )
            packed_baths.append(_pack_bath_for_cpp(bath, sp, custom_site_hyperfine_Hz))

    def _eval_on_grid(t_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int], List[int], List[int], List[int]]:
        cr = np.zeros((n_r, t_grid.size), dtype=np.float64)
        c1 = np.zeros((n_r, t_grid.size), dtype=np.float64)
        c2 = np.zeros((n_r, t_grid.size), dtype=np.float64)
        c3 = np.zeros((n_r, t_grid.size), dtype=np.float64)
        sc_l: List[int] = []
        pc_l: List[int] = []
        tc_l: List[int] = []
        qc_l: List[int] = []
        if cpp_mod is not None and packed_baths is not None:
            z_e_c, b_vec_c, q_ax_c = _resolve_cce_axes(sp)
            tau_s = 0.5 * (t_grid * 1.0e-3)
            with scoped_solver_run(action="compute_cce_hahn_echo_t2", family=sp.preset_name, solver="cce_cpp20"):
                evs = cpp_mod.evaluate_cce_batch_cpp(
                    baths=packed_baths,
                    tau_s=np.ascontiguousarray(tau_s, dtype=np.float64),
                    order=int(sp.order),
                    pair_cutoff_A=float(sp.pair_cutoff_A),
                    triple_cutoff_A=float(sp.triple_cutoff_A),
                    quad_cutoff_A=float(sp.quad_cutoff_A),
                    max_pairs=int(sp.max_pairs),
                    max_triples=int(sp.max_triples),
                    max_quads=int(sp.max_quads),
                    m_alpha=float(sp.qubit_ms[0]),
                    m_beta=float(sp.qubit_ms[1]),
                    g_electron=float(sp.g_electron),
                    z_e=(float(z_e_c[0]), float(z_e_c[1]), float(z_e_c[2])),
                    b_ext_T=(float(b_vec_c[0]), float(b_vec_c[1]), float(b_vec_c[2])),
                    quad_axis=(float(q_ax_c[0]), float(q_ax_c[1]), float(q_ax_c[2])),
                )
            for r_idx, ev in enumerate(evs):
                cr[r_idx] = np.real(ev["coherence"])
                c1[r_idx] = np.real(ev["coherence_cce1"])
                c2[r_idx] = np.real(ev["coherence_cce2"])
                c3[r_idx] = np.real(ev["coherence_cce3"])
                sc_l.append(int(ev["n_nuclear_spins"]))
                pc_l.append(int(ev["n_pairs"]))
                tc_l.append(int(ev["n_triples"]))
                qc_l.append(int(ev.get("n_quads", 0)))
        else:
            for r_idx, r_seed in enumerate(realization_seeds):
                ev = evaluate_cce_realization(
                    sp,
                    t_grid,
                    realization_seed=r_seed,
                    custom_site_hyperfine_Hz=custom_site_hyperfine_Hz,
                    use_cpp=False,
                    _warn_divergence=False,
                )
                cr[r_idx] = np.real(ev["coherence"])
                c1[r_idx] = np.real(ev["coherence_cce1"])
                c2[r_idx] = np.real(ev["coherence_cce2"])
                c3[r_idx] = np.real(ev["coherence_cce3"])
                sc_l.append(int(ev["n_nuclear_spins"]))
                pc_l.append(int(ev["n_pairs"]))
                tc_l.append(int(ev["n_triples"]))
                qc_l.append(int(ev.get("n_quads", 0)))
        return cr, c1, c2, c3, sc_l, pc_l, tc_l, qc_l

    coh_reals, coh_cce1_reals, coh_cce2_reals, coh_cce3_reals, spin_counts, pair_counts, triple_counts, quad_counts = _eval_on_grid(t_arr)
    coh_mean = np.mean(coh_reals, axis=0)
    env_mean = np.abs(coh_mean)

    # Adaptively extend automatic time window if the late-time echo envelope has not decayed below 1/e
    if auto_time_window:
        inv_e_thr = math.exp(-1.0)
        for _ext in range(2):
            tail_n = max(3, env_mean.size // 8)
            tail_max = float(np.max(env_mean[-tail_n:]))
            if (
                np.all(np.isfinite(coh_reals))
                and float(np.max(np.abs(coh_reals))) <= 1.05
                and tail_max > inv_e_thr
                and float(np.min(env_mean)) < 0.995
            ):
                t_arr = _build_auto_grid(float(t_arr[-1]) * 3.0, int(n_time_points))
                coh_reals, coh_cce1_reals, coh_cce2_reals, coh_cce3_reals, spin_counts, pair_counts, triple_counts, quad_counts = _eval_on_grid(t_arr)
                coh_mean = np.mean(coh_reals, axis=0)
                env_mean = np.abs(coh_mean)
            else:
                break

    coh_cce1_mean = np.mean(coh_cce1_reals, axis=0)
    coh_cce2_mean = np.mean(coh_cce2_reals, axis=0)
    coh_cce3_mean = np.mean(coh_cce3_reals, axis=0)
    if n_r > 1:
        coh_se = np.sqrt(np.sum((coh_reals - coh_mean[None, :]) ** 2, axis=0) / float(n_r * (n_r - 1)))
    else:
        coh_se = np.full_like(coh_mean, float("nan"))

    # Detect CCE cluster-expansion divergence (|L| > 1.05) without silent clipping
    max_abs_l_real = float(np.max(np.abs(coh_reals))) if coh_reals.size > 0 else 0.0
    if (not np.all(np.isfinite(coh_reals))) or max_abs_l_real > 1.05:
        _warnings.warn(
            f"CCE cluster expansion diverged beyond the physical bound |L(t)| <= 1 "
            f"(max |L| = {max_abs_l_real:.3g}), likely due to low-field ESEEM near-zero subcluster "
            "denominators or insufficient CCE order; use a higher magnetic field or sample at "
            "nuclear Larmor revival times 2k/(gamma*B).",
            UserWarning,
            stacklevel=2,
        )

    ends_before_first_revival = bool(
        p_rev_ms is not None
        and float(t_arr[-1]) < p_rev_ms
        and b_mag_T > 1.0e-12
    )
    if ends_before_first_revival and p_rev_ms is not None:
        _warnings.warn(
            f"Simulated time window (t_max = {float(t_arr[-1]):.4g} ms) ends before the first nuclear "
            f"Larmor revival 2/(gamma*B) = {p_rev_ms:.4g} ms; the initial single-spin ESEEM collapse is "
            "not irreversible T2. Sample at revival times 2k/(gamma*B) or extend times_ms.",
            UserWarning,
            stacklevel=2,
        )

    tail_n_final = max(3, env_mean.size // 8)
    tail_max_final = float(np.max(env_mean[-tail_n_final:]))
    fit_main = fit_cce_stretched_exponential(t_arr, env_mean)
    if not math.isfinite(float(fit_main["T2_ms"])):
        _warnings.warn(
            "Hahn-echo coherence did not decay appreciably on the simulated time window; returning T2 = inf.",
            UserWarning,
            stacklevel=2,
        )
    elif tail_max_final > math.exp(-1.0):
        _warnings.warn(
            f"Hahn-echo coherence envelope did not decay below 1/e by the end of the simulated time window "
            f"(tail max |L| = {tail_max_final:.3f} near t_max = {float(t_arr[-1]):.4g} ms); "
            "extend times_ms for an accurate T2.",
            UserWarning,
            stacklevel=2,
        )
    elif t_arr.size >= 3 and float(env_mean[1]) < math.exp(-1.0) and not ends_before_first_revival:
        if fit_main["eseem_modulated"] or (p_rev_ms is not None and float(t_arr[1]) < p_rev_ms):
            _warnings.warn(
                f"Coherence dipped below 1/e at the first time step (L(t_1={float(t_arr[1]):.4g} ms) = "
                f"{float(env_mean[1]):.3f}) under nuclear Larmor modulation; sample at revival times "
                "2k/(gamma*B) to extract the irreversible T2 envelope.",
                UserWarning,
                stacklevel=2,
            )
        else:
            _warnings.warn(
                f"Coherence decayed below 1/e within the first time step (L(t_1={float(t_arr[1]):.4g} ms) = "
                f"{float(env_mean[1]):.3f}); supply a finer/shorter times_ms grid to resolve T2 accurately.",
                UserWarning,
                stacklevel=2,
            )
    if pair_counts and max(pair_counts) >= int(sp.max_pairs):
        _warnings.warn(
            f"CCE nuclear pair count hit max_pairs={int(sp.max_pairs)} cap; increase max_pairs or "
            "reduce bath_radius_A / pair_cutoff_A for converged T2.",
            UserWarning,
            stacklevel=2,
        )
    if int(sp.order) >= 3 and triple_counts and max(triple_counts) >= int(sp.max_triples):
        _warnings.warn(
            f"CCE nuclear triple count hit max_triples={int(sp.max_triples)} cap; increase max_triples or "
            "reduce triple_cutoff_A for converged CCE-3 T2.",
            UserWarning,
            stacklevel=2,
        )

    # Leave-one-realization-out Jackknife uncertainty on T2 and stretch exponent n
    if n_r > 1 and math.isfinite(float(fit_main["T2_ms"])):
        tot_c = np.sum(coh_reals, axis=0)
        jk_t2 = np.zeros(n_r, dtype=np.float64)
        jk_n = np.zeros(n_r, dtype=np.float64)
        for r_idx in range(n_r):
            c_leave = (tot_c - coh_reals[r_idx]) / float(n_r - 1)
            f_jk = fit_cce_stretched_exponential(
                t_arr,
                np.abs(c_leave),
                use_upper_envelope_if_modulated=bool(fit_main.get("eseem_modulated", False)),
            )
            jk_t2[r_idx] = f_jk["T2_ms"]
            jk_n[r_idx] = f_jk["stretch_exponent"]
        if not np.all(np.isfinite(jk_t2)):
            t2_se_ms = float("inf")
            n_se = float("nan")
            _warnings.warn(
                "One or more jackknife subsamples did not decay within the fit window; T2 uncertainty is unbounded (inf).",
                UserWarning,
                stacklevel=2,
            )
        else:
            t2_bar = float(np.mean(jk_t2))
            var_t2 = float((n_r - 1) / float(n_r) * np.sum((jk_t2 - t2_bar) ** 2))
            t2_se_ms = math.sqrt(max(0.0, var_t2)) if math.isfinite(var_t2) else float("inf")
            if np.all(np.isfinite(jk_n)):
                n_bar = float(np.mean(jk_n))
                var_n = float((n_r - 1) / float(n_r) * np.sum((jk_n - n_bar) ** 2))
                n_se = math.sqrt(max(0.0, var_n)) if math.isfinite(var_n) else float("nan")
            else:
                n_se = float("nan")
    else:
        t2_se_ms = float("nan")
        n_se = float("nan")

    return {
        "spec": sp.to_dict(),
        "preset_name": sp.preset_name,
        "order": int(sp.order),
        "times_ms": t_arr,
        "coherence_mean": coh_mean,
        "coherence_se": coh_se,
        "coherence_envelope": env_mean,
        "coherence_cce1_mean": coh_cce1_mean,
        "coherence_cce2_mean": coh_cce2_mean,
        "coherence_cce3_mean": coh_cce3_mean,
        "coherence_realizations": coh_reals,
        "T2_ms": float(fit_main["T2_ms"]),
        "T2_se_ms": t2_se_ms,
        "T2_us": float(fit_main["T2_us"]),
        "T2_se_us": t2_se_ms * 1.0e3,
        "stretch_exponent": float(fit_main["stretch_exponent"]),
        "stretch_exponent_se": n_se,
        "fit_rmse": float(fit_main["fit_rmse"]),
        "eseem_modulated": bool(fit_main["eseem_modulated"]),
        "backend_used": ("cpp20_eigen" if cpp_mod is not None else "python_numpy"),
        "bath_statistics": {
            "mean_nuclear_spins": float(np.mean(spin_counts)),
            "mean_pairs": float(np.mean(pair_counts)),
            "mean_triples": float(np.mean(triple_counts)),
            "mean_quads": float(np.mean(quad_counts)),
        },
        "certificate": {
            "seed": int(sp.seed),
            "realization_seeds": realization_seeds,
            "n_realizations": n_r,
            "uncertainty_method": "leave_one_realization_out_jackknife",
            "reference_benchmarks": (
                "Onizhuk & Galli, Adv. Theory Simul. 4, 2100254 (2021) [pyCCE]; "
                "Kanai et al., PNAS 119, e2121808119 (2022)"
            ),
        },
    }


def compare_host_coherence_kanai2022(
    hosts: Sequence[str] = ("silicon_defect", "4h_sic_divacancy", "diamond_nv_minus", "hbn_vb_minus"),
    *,
    b_field_T: float = 5.0,
    n_realizations: int = 16,
    order: int = 2,
    seed: int = 2026,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates and ranks natural-abundance Hahn-echo `T_2` across multiple host crystals in the
    high-field decoupled regime (`b_field_T = 5.0 T` by default, matching Materials & Methods of
    Kanai et al., *PNAS* **119**, e2121808119 (2022)), reproducing the multi-host coherence ordering
    `Si (~2.1 ms) > 4H-SiC (~1.2 ms) > diamond (~0.89 ms) >> hBN (~0.02-0.05 ms)`.
    """
    results_by_host: Dict[str, Dict[str, Any]] = {}
    summary_table: List[Dict[str, Any]] = []
    for idx_h, h_name in enumerate(hosts):
        res_h = compute_cce_hahn_echo_t2(
            h_name,
            b_field_T=b_field_T,
            n_realizations=n_realizations,
            order=order,
            seed=int(seed) + 7919 * idx_h,
            use_cpp=use_cpp,
        )
        results_by_host[h_name] = res_h
        summary_table.append(
            {
                "host_preset": res_h["preset_name"],
                "T2_ms": res_h["T2_ms"],
                "T2_se_ms": res_h["T2_se_ms"],
                "T2_us": res_h["T2_us"],
                "stretch_exponent": res_h["stretch_exponent"],
                "mean_nuclear_spins": res_h["bath_statistics"]["mean_nuclear_spins"],
                "mean_pairs": res_h["bath_statistics"]["mean_pairs"],
            }
        )
    ranked = sorted(summary_table, key=lambda r: -float(r["T2_ms"]))
    return {
        "b_field_T": float(b_field_T),
        "order": int(order),
        "summary_table": summary_table,
        "ranked_by_T2_desc": [r["host_preset"] for r in ranked],
        "results": results_by_host,
    }
