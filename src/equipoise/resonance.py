# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Generalized Local-Spin Magnetic Resonance & Form-Factor Probe Engine (`equipoise.resonance`)
============================================================================================

Unifies Nuclear Magnetic / Quadrupole Resonance (`NMR` / `NQR`), Electron Spin Resonance
(`ESR` / `EPR`), and Optically Detected Magnetic Resonance (`ODMR`, e.g. diamond `NV^-`
and hBN `V_B^-` quantum sensors) on a single exact local-spin cluster engine in pure
Python + NumPy, while preserving the distinct physics of each spectroscopy:

1. **Shared Generalized Spin-Cluster Kernel (`LocalSpinResonanceSystem`)**:
   - Arbitrary primary probe spin `S_0` (`I` or `S >= 1/2`) optionally coupled to local
     ancillary nuclear spins `{I_k}` (`H_loc = H_{S_0} otimes bigotimes_k H_{I_k}`,
     `dim <= 64`, e.g. `NV^-` `S = 1` + `14N` `I = 1` [`dim = 9`] or `15N` `I = 1/2`
     [`dim = 6`]).
   - Exact algebraic equivalence between nuclear electric quadrupole coupling `(nu_Q, eta)`
     and electronic Zero-Field Splitting `(D_ZFS, E_ZFS)`:
         (nu_Q / 6) [3 I_z^2 - I(I+1) + eta (I_x^2 - I_y^2)]
         <=> D_ZFS [S_z^2 - S(S+1)/3] + E_ZFS (S_x^2 - S_y^2)
     (`D_ZFS = nu_Q / 2`, `E_ZFS = nu_Q * eta / 6`), plus arbitrary rotated `3 x 3`
     traceless quadrupole / ZFS tensors and higher-order single-ion CEF Hamiltonians
     imported directly from `equipoise.single_ion`.
   - Both **frequency-swept** (`NQR`, `ODMR`, pulsed/broadband `NMR`, `THz-ESR`) and
     **field-swept** (`CW-ESR`, field-swept `NMR`) solvers with single-crystal,
     internal-field distribution, and spherical Fibonacci powder orientation averaging.
   - Three physical population & readout regimes:
     * `"high_temp_linear"` (`h nu << k_B T` standard NMR / NQR),
     * `"boltzmann"` (exact finite-temperature thermal populations `exp(-E / k_B T) / Z`
       for high-field / low-`T` GHz-THz ESR),
     * `"optical_ms0"` (non-thermal optical `m_S = 0` ISC spin polarization and
       photoluminescence contrast readout `Delta PL` for `ODMR`, capturing off-axis
       transverse-field state mixing and contrast quenching).
   - Exact magnetic-dipole Redfield master-equation `T_1` recovery normal-mode solver
     (`spin_lattice_relaxation_modes`, reproducing `(1:9)` at rates `(1, 6)` for `I = 3/2`
     NMR central lines, single-exponential rate `3 / T_1` for `I = 3/2` NQR at any `eta`,
     `(1/84, 3/44, 75/364, 1225/1716)` for `139La` `I = 7/2`, and arbitrary internal-field
     mixed NQR modes) plus exact analytical 2nd-order quadrupolar shift cross-checks.

2. **Many-Body Lattice-to-Experiment Bridges (`NMRProbe`, `ESRProbe`, `ODMRProbe`)**:
   - **Static Clogston-Jaccarino & Internal-Field Bridge**: converts many-body or FTLM
     susceptibility `chi(T) + chi_VV` [`emu / mol`] and site moments `{m_i [mu_B]}` into
     Knight-shift tensors `K(T)` and internal hyperfine / stray dipolar fields `B_int [T]`.
   - **Dynamical Form-Factor `1 / T_1` Bridge**: filters q-space dynamical spin structure
     factors `S^{ab}(q, omega)` through either transferred hyperfine form factors
     `|A(q)_perp|^2` (Moriya `1 / (T_1 T)` with antiferromagnetic symmetry cancellation)
     or nanoscale standoff evanescent dipolar filters `|q|^2 exp(-2 |q| d)` (`NV-ODMR`
     relaxometry).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import warnings
from typing import Any, Dict, List, Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from .single_ion import (
    TRIGONAL_C3_TO_CUBIC_MATRIX,
    ProjectedMultipletResult,
    SingleIonResult,
    spin_matrices,
)
from .units import (
    KB_MEV_PER_K,
    MEV_TO_INV_CM,
    MEV_TO_MHZ,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_GHZ_PER_T,
    convert_energy,
    energy_to_mev,
    read_observable,
)

MUB_MHZ_PER_T: float = MUB_GHZ_PER_T * 1.0e3  # 13996.2449361 MHz / T
MHZ_TO_MEV: float = 1.0 / MEV_TO_MHZ
# Point-dipole field prefactor (mu_0 / 4 pi) * mu_B / (1 Angstrom)^3 in [T * A^3 / mu_B]
DIPOLE_T_ANG3_PER_MUB: float = 0.92740100783


# ============================================================================
# 1. Nuclear Isotope Reference Table (Spin I, gamma [MHz/T], Q [barn], Abundance)
# ============================================================================


@dataclass(frozen=True)
class NuclearIsotope:
    """
    NMR-active nuclear isotope metadata.

    Note on chemical-shift reference origin (`gamma_MHz_per_T`):
      Values in `NUCLEAR_ISOTOPES` follow the **IUPAC 2001 frequency-ratio `Xi` standard reference
      compound** convention (`gamma_ref / (2 pi) = (Xi / 100%) * gamma_{1H, TMS} / (2 pi)` [MHz / T];
      R. K. Harris et al., Pure Appl. Chem. 73, 1795 (2001)), so `K = 0` corresponds directly to
      the experimental IUPAC reference compound used in condensed-matter Knight-shift measurements.
      For heavy `4d`/`5d`/actinide nuclei (`195Pt`, `207Pb`, `59Co`, `205Tl`, `235U`, etc.), this
      chemically referenced `gamma_ref` differs by the diamagnetic/Ramsey chemical shielding of the
      reference compound (`~0.3%–1.7%`) from bare vacuum nuclear magnetic-moment tables.
    """

    symbol: str
    spin: float
    gamma_MHz_per_T: float  # signed IUPAC Xi-referenced gyromagnetic ratio nu_ref / B0 [MHz / T]
    quadrupole_barn: float  # electric quadrupole moment Q [10^-28 m^2 = barn]
    natural_abundance: float  # fraction in [0, 1]


# Complete 118-isotope NMR reference table derived from IUPAC Recommendations 2001 (frequency
# ratios Xi relative to 1H TMS -> shift origin K = 0 at each IUPAC standard reference compound)
# & CODATA 2002 (compiled by T. Ohama, Chiba University; Q in barn = 10^-28 m^2, abundance in [0, 1]).
NUCLEAR_ISOTOPES: Dict[str, NuclearIsotope] = {
    "1H": NuclearIsotope("1H", 0.5, 42.5763875, 0.0, 0.999885),
    "2H": NuclearIsotope("2H", 1.0, 6.5357348, 0.00286, 0.000115),
    "3He": NuclearIsotope("3He", 0.5, -32.4344523, 0.0, 0.00000137),
    "6Li": NuclearIsotope("6Li", 1.0, 6.2655778, -0.000808, 0.0759),
    "7Li": NuclearIsotope("7Li", 1.5, 16.5468008, -0.0401, 0.9241),
    "9Be": NuclearIsotope("9Be", 1.5, -5.9827544, 0.05288, 1.0),
    "10B": NuclearIsotope("10B", 3.0, 4.5742615, 0.08459, 0.199),
    "11B": NuclearIsotope("11B", 1.5, 13.6601971, 0.04059, 0.801),
    "13C": NuclearIsotope("13C", 0.5, 10.7058412, 0.0, 0.0107),
    "14N": NuclearIsotope("14N", 1.0, 3.0767047, 0.02044, 0.99632),
    "15N": NuclearIsotope("15N", 0.5, -4.3158692, 0.0, 0.00368),
    "17O": NuclearIsotope("17O", 2.5, -5.7718497, -0.02558, 0.00038),
    "19F": NuclearIsotope("19F", 0.5, 40.0618307, 0.0, 1.0),
    "21Ne": NuclearIsotope("21Ne", 1.5, -3.3611061, 0.10155, 0.0027),
    "23Na": NuclearIsotope("23Na", 1.5, 11.2622634, 0.104, 1.0),
    "25Mg": NuclearIsotope("25Mg", 2.5, -2.6063710, 0.1994, 0.1000),
    "27Al": NuclearIsotope("27Al", 2.5, 11.0940693, 0.1466, 1.0),
    "29Si": NuclearIsotope("29Si", 0.5, -8.4587305, 0.0, 0.046832),
    "31P": NuclearIsotope("31P", 0.5, 17.2352376, 0.0, 1.0),
    "33S": NuclearIsotope("33S", 1.5, 3.2681635, -0.0678, 0.0076),
    "35Cl": NuclearIsotope("35Cl", 1.5, 4.1715957, -0.08165, 0.7578),
    "37Cl": NuclearIsotope("37Cl", 1.5, 3.4724131, -0.06435, 0.2422),
    "39K": NuclearIsotope("39K", 1.5, 1.9867731, 0.0585, 0.932581),
    "40K": NuclearIsotope("40K", 4.0, -2.4702897, -0.073, 0.000117),
    "41K": NuclearIsotope("41K", 1.5, 1.0905111, 0.0711, 0.067302),
    "43Ca": NuclearIsotope("43Ca", 3.5, -2.8654032, -0.0408, 0.00135),
    "45Sc": NuclearIsotope("45Sc", 3.5, 10.3425483, -0.220, 1.0),
    "47Ti": NuclearIsotope("47Ti", 2.5, -2.4002583, 0.302, 0.0744),
    "49Ti": NuclearIsotope("49Ti", 3.5, -2.4008982, 0.247, 0.0541),
    "50V": NuclearIsotope("50V", 6.0, 4.2449974, 0.210, 0.00250),
    "51V": NuclearIsotope("51V", 3.5, 11.1988451, -0.052, 0.99750),
    "53Cr": NuclearIsotope("53Cr", 1.5, -2.4066286, -0.150, 0.09501),
    "55Mn": NuclearIsotope("55Mn", 2.5, 10.5543535, 0.330, 1.0),
    "57Fe": NuclearIsotope("57Fe", 0.5, 1.3785289, 0.0, 0.02119),
    "59Co": NuclearIsotope("59Co", 3.5, 10.1021310, 0.420, 1.0),
    "61Ni": NuclearIsotope("61Ni", 1.5, -3.8046477, 0.162, 0.011399),
    "63Cu": NuclearIsotope("63Cu", 1.5, 11.2893305, -0.220, 0.6917),
    "65Cu": NuclearIsotope("65Cu", 1.5, 12.0932664, -0.204, 0.3083),
    "67Zn": NuclearIsotope("67Zn", 2.5, 2.6639207, 0.150, 0.0410),
    "69Ga": NuclearIsotope("69Ga", 1.5, 10.2189095, 0.171, 0.60108),
    "71Ga": NuclearIsotope("71Ga", 1.5, 12.9843949, 0.107, 0.39892),
    "73Ge": NuclearIsotope("73Ge", 4.5, -1.4851985, -0.196, 0.0773),
    "75As": NuclearIsotope("75As", 1.5, 7.2901905, 0.314, 1.0),
    "77Se": NuclearIsotope("77Se", 0.5, 8.1199613, 0.0, 0.0763),
    "79Br": NuclearIsotope("79Br", 1.5, 10.6670796, 0.313, 0.5069),
    "81Br": NuclearIsotope("81Br", 1.5, 11.4983998, 0.262, 0.4931),
    "83Kr": NuclearIsotope("83Kr", 4.5, -1.6381691, 0.259, 0.1149),
    "85Rb": NuclearIsotope("85Rb", 2.5, 4.1107259, 0.276, 0.7217),
    "87Rb": NuclearIsotope("87Rb", 1.5, 13.9311873, 0.1335, 0.2783),
    "87Sr": NuclearIsotope("87Sr", 4.5, -1.8451848, 0.335, 0.0700),
    "89Y": NuclearIsotope("89Y", 0.5, -2.0863273, 0.0, 1.0),
    "91Zr": NuclearIsotope("91Zr", 2.5, -3.9580279, -0.176, 0.1122),
    "93Nb": NuclearIsotope("93Nb", 4.5, 10.4210690, -0.320, 1.0),
    "95Mo": NuclearIsotope("95Mo", 2.5, -2.7746717, -0.022, 0.1592),
    "97Mo": NuclearIsotope("97Mo", 2.5, -2.8329030, 0.255, 0.0955),
    "99Ru": NuclearIsotope("99Ru", 2.5, -1.9607069, 0.079, 0.1276),
    "101Ru": NuclearIsotope("101Ru", 2.5, -2.1975245, 0.457, 0.1706),
    "103Rh": NuclearIsotope("103Rh", 0.5, -1.3566740, 0.0, 1.0),
    "105Pd": NuclearIsotope("105Pd", 2.5, -1.9483381, 0.660, 0.2233),
    "107Ag": NuclearIsotope("107Ag", 0.5, -1.7234151, 0.0, 0.51839),
    "109Ag": NuclearIsotope("109Ag", 0.5, -1.9813062, 0.0, 0.48161),
    "111Cd": NuclearIsotope("111Cd", 0.5, -9.0327850, 0.0, 0.1280),
    "113Cd": NuclearIsotope("113Cd", 0.5, -9.4490522, 0.0, 0.1222),
    "113In": NuclearIsotope("113In", 4.5, 9.3096486, 0.799, 0.0429),
    "115In": NuclearIsotope("115In", 4.5, 9.3296058, 0.810, 0.9571),
    "115Sn": NuclearIsotope("115Sn", 0.5, -13.9304614, 0.0, 0.0034),
    "117Sn": NuclearIsotope("117Sn", 0.5, -15.1709287, 0.0, 0.0768),
    "119Sn": NuclearIsotope("119Sn", 0.5, -15.8770040, 0.0, 0.0859),
    "121Sb": NuclearIsotope("121Sb", 2.5, 10.1887752, -0.360, 0.5721),
    "123Sb": NuclearIsotope("123Sb", 3.5, 5.5175664, -0.490, 0.4279),
    "123Te": NuclearIsotope("123Te", 0.5, -11.1421308, 0.0, 0.0089),
    "125Te": NuclearIsotope("125Te", 0.5, -13.4327519, 0.0, 0.0707),
    "127I": NuclearIsotope("127I", 2.5, 8.5184648, -0.710, 1.0),
    "129Xe": NuclearIsotope("129Xe", 0.5, -11.8405726, 0.0, 0.2644),
    "131Xe": NuclearIsotope("131Xe", 1.5, 3.5099638, -0.114, 0.2118),
    "133Cs": NuclearIsotope("133Cs", 3.5, 5.5843794, -0.00343, 1.0),
    "135Ba": NuclearIsotope("135Ba", 1.5, 4.2297329, 0.160, 0.06592),
    "137Ba": NuclearIsotope("137Ba", 1.5, 4.7314833, 0.245, 0.11232),
    "138La": NuclearIsotope("138La", 5.0, 5.6176563, 0.450, 0.00090),
    # Q(139La) = +0.206(4) barn: IAEA evaluated nuclear electric quadrupole moment
    # (N. J. Stone, At. Data Nucl. Data Tables 111-112, 1 (2016); INDC(NDS)-0833 (2021))
    # from relativistic Fock-space coupled-cluster atomic hyperfine calibration
    # (I. Itkin, E. Eliav, & U. Kaldor, Theor. Chem. Acc. 129, 409 (2011); P. Pyykko, Mol. Phys. 116, 1328 (2018)).
    "139La": NuclearIsotope("139La", 3.5, 6.0141876, 0.206, 0.99910),
    "141Pr": NuclearIsotope("141Pr", 2.5, 13.037, -0.0589, 1.0),
    "143Nd": NuclearIsotope("143Nd", 3.5, -2.320, -0.630, 0.122),
    "145Nd": NuclearIsotope("145Nd", 3.5, -1.431, -0.330, 0.083),
    "147Sm": NuclearIsotope("147Sm", 3.5, -1.775, -0.259, 0.1499),
    "149Sm": NuclearIsotope("149Sm", 3.5, -1.465, 0.074, 0.1382),
    "151Eu": NuclearIsotope("151Eu", 2.5, 10.584, 0.903, 0.4781),
    "153Eu": NuclearIsotope("153Eu", 2.5, 4.675, 2.412, 0.5219),
    "155Gd": NuclearIsotope("155Gd", 1.5, -1.307, 1.270, 0.1480),
    "157Gd": NuclearIsotope("157Gd", 1.5, -1.716, 1.350, 0.1565),
    "159Tb": NuclearIsotope("159Tb", 1.5, 10.235, 1.432, 1.0),
    "161Dy": NuclearIsotope("161Dy", 2.5, -1.465, 2.507, 0.1891),
    "163Dy": NuclearIsotope("163Dy", 2.5, 2.052, 2.648, 0.2490),
    "165Ho": NuclearIsotope("165Ho", 3.5, 9.086, 3.580, 1.0),
    "167Er": NuclearIsotope("167Er", 3.5, -1.226, 3.565, 0.2293),
    "169Tm": NuclearIsotope("169Tm", 0.5, -3.53, 0.0, 1.0),
    "171Yb": NuclearIsotope("171Yb", 0.5, 7.4505723, 0.0, 0.1428),
    "173Yb": NuclearIsotope("173Yb", 2.5, -2.0526, 2.800, 0.1613),
    "175Lu": NuclearIsotope("175Lu", 3.5, 4.8554, 3.490, 0.9741),
    "176Lu": NuclearIsotope("176Lu", 7.0, 3.4619, 4.970, 0.0259),
    "177Hf": NuclearIsotope("177Hf", 3.5, 1.706, 3.365, 0.1860),
    "179Hf": NuclearIsotope("179Hf", 4.5, -1.0716, 3.793, 0.1362),
    "181Ta": NuclearIsotope("181Ta", 3.5, 5.1047386, 3.170, 0.99988),
    "183W": NuclearIsotope("183W", 0.5, 1.7738971, 0.0, 0.1431),
    "185Re": NuclearIsotope("185Re", 2.5, 9.5901610, 2.180, 0.3740),
    "187Re": NuclearIsotope("187Re", 2.5, 9.6868094, 2.070, 0.6260),
    "187Os": NuclearIsotope("187Os", 0.5, 0.9717341, 0.0, 0.0196),
    "189Os": NuclearIsotope("189Os", 1.5, 3.3062268, 0.856, 0.1615),
    "191Ir": NuclearIsotope("191Ir", 1.5, 0.7315, 0.816, 0.373),
    "193Ir": NuclearIsotope("193Ir", 1.5, 0.7966, 0.751, 0.627),
    "195Pt": NuclearIsotope("195Pt", 0.5, 9.1525541, 0.0, 0.33832),
    "197Au": NuclearIsotope("197Au", 1.5, 0.7361, 0.547, 1.0),
    "199Hg": NuclearIsotope("199Hg", 0.5, 7.6257810, 0.0, 0.1687),
    "201Hg": NuclearIsotope("201Hg", 1.5, -2.8149732, 0.386, 0.1318),
    "203Tl": NuclearIsotope("203Tl", 0.5, 24.3209950, 0.0, 0.29524),
    "205Tl": NuclearIsotope("205Tl", 0.5, 24.5596944, 0.0, 0.70476),
    "207Pb": NuclearIsotope("207Pb", 0.5, 8.9072353, 0.0, 0.221),
    "209Bi": NuclearIsotope("209Bi", 4.5, 6.8417223, -0.516, 1.0),
    "235U": NuclearIsotope("235U", 3.5, -0.7840016, 4.936, 0.007200),
}


def get_nuclear_isotope(symbol: str) -> NuclearIsotope:
    """Looks up a nuclear isotope case-insensitively (e.g. `'139La'`, `'35Cl'`, `'63Cu'`)."""
    s = str(symbol).strip().lower()
    for k, iso in NUCLEAR_ISOTOPES.items():
        if k.lower() == s:
            return iso
    raise ValueError(
        f"Unknown nuclear isotope {symbol!r}; registered isotopes: {sorted(NUCLEAR_ISOTOPES.keys())}"
    )


# ============================================================================
# 2. Analytical NMR / Hyperfine Formulas & Spherical Orientation Grid
# ============================================================================


def second_order_quadrupolar_shift(
    spin_I: float,
    m_upper: float = 0.5,
    *,
    nu_Q_MHz: float,
    eta: float = 0.0,
    nu_ref_MHz: float,
    theta_rad: float = 0.0,
    phi_rad: float = 0.0,
    K_iso: float = 0.0,
    K_ax: float = 0.0,
    K_aniso: float = 0.0,
    gamma_sign: float = 1.0,
) -> float:
    """
    Analytical 1st + 2nd-order perturbation fractional frequency shift `(nu_{m <-> m-1} - nu_ref) / nu_ref`
    for magnetic transition `|m_upper> <-> |m_upper - 1>` of a spin-`I` nucleus in high field
    (`nu_Q << nu_ref`), with `(theta_rad, phi_rad)` polar angles of `B_0` in the standard Abragam
    EFG principal frame `H_Q = (nu_Q / 6) [3 I_z^2 - I(I+1) + eta (I_x^2 - I_y^2)]`.

    At `m_upper = +1/2` and `eta = 0`, reduces to the classic central-transition shift:
        `K(theta) + (nu_Q^2 / (16 nu_ref^2)) (I(I+1) - 3/4) (1 - cos^2 theta)(1 - 9 cos^2 theta)`.
    """
    I = float(spin_I)
    m_s = float(m_upper)
    # For gamma > 0, H_Z = -|gamma| B_0 I_z' gives E_Z(m_s) = -m_s nu_L, so energy-increasing index is m_E = 1 - m_s;
    # for gamma < 0, E_Z(m_s) = +m_s nu_L, so m_E = m_s. (For central m_s = +1/2, m_E == +1/2 either way!)
    m_e = (1.0 - m_s) if float(gamma_sign) >= 0.0 else m_s
    nuq = float(nu_Q_MHz)
    et = float(eta)
    nuref = abs(float(nu_ref_MHz))
    if nuref <= 1.0e-12:
        raise ValueError("nu_ref_MHz must be non-zero for perturbation shift.")
    mu = math.cos(float(theta_rad))
    cos2ph = math.cos(2.0 * float(phi_rad))

    k_knight = (
        float(K_iso)
        + 0.5 * float(K_ax) * (3.0 * mu * mu - 1.0)
        - 0.5 * float(K_aniso) * (1.0 - mu * mu) * cos2ph
    )
    k_obs = k_knight + (0.5 * nuq * (m_e - 0.5) / nuref) * (
        (3.0 * mu * mu - 1.0) + et * (1.0 - mu * mu) * cos2ph
    )
    # 2nd-order quadrupolar perturbation (Abragam / Narita-Yamada-Idogaki mapped to +eta(I_x^2 - I_y^2))
    ec = -et * cos2ph
    ii1 = I * (I + 1.0)
    mm1 = m_e * (m_e - 1.0)
    nuref_eff = nuref * (1.0 + k_knight)
    k_obs += (
        (nuq * nuq / (32.0 * nuref_eff * nuref))
        * (1.0 - mu * mu)
        * (
            (102.0 * mm1 - 18.0 * ii1 + 39.0) * (mu * mu) * (1.0 + (2.0 / 3.0) * ec)
            - (6.0 * mm1 - 2.0 * ii1 + 3.0) * (1.0 - (2.0 / 3.0) * ec)
        )
    )
    k_obs += (
        (et * et * nuq * nuq / (72.0 * nuref_eff * nuref))
        * (
            24.0 * mm1
            - 4.0 * ii1
            + 9.0
            - (30.0 * mm1 - 6.0 * ii1 + 12.0) * (mu * mu)
            - (25.5 * mm1 - 4.5 * ii1 + 9.75) * (cos2ph * cos2ph) * ((mu * mu - 1.0) ** 2)
        )
    )
    return float(k_obs)


def knight_shift_from_susceptibility(
    chi_emu_per_mol: np.ndarray | float,
    hyperfine_T_per_muB: np.ndarray | float,
    *,
    K_orbital: np.ndarray | float = 0.0,
) -> np.ndarray:
    """
    Clogston-Jaccarino conversion from molar susceptibility `chi` [`emu / mol`] and hyperfine
    coupling tensor `A_hf` [`T / mu_B`] to dimensionless fractional Knight-shift tensor `K`:

        K(T) = A_hf [T / mu_B] * (chi [emu / mol] / (N_A * mu_B [erg / Oe] * 10^-4)) + K_orb
             = A_hf * (chi / 0.55849398) + K_orb.
    """
    denom = MU_B_PER_ION_TO_EMU_PER_MOL * 1.0e-4  # 0.55849398... T * emu / (mol * mu_B)
    chi_arr = np.asarray(chi_emu_per_mol, dtype=np.float64)
    a_arr = np.asarray(hyperfine_T_per_muB, dtype=np.float64)
    k_orb = np.asarray(K_orbital, dtype=np.float64)
    if a_arr.ndim == 0 or chi_arr.ndim == 0:
        return (a_arr * chi_arr) / denom + k_orb
    if chi_arr.ndim == 2 and a_arr.shape == (3, 3):
        return (a_arr @ chi_arr) / denom + k_orb
    if chi_arr.ndim == 3 and a_arr.shape == (3, 3):
        return np.einsum("ab,tbc->tac", a_arr, chi_arr) / denom + k_orb
    return (a_arr * chi_arr) / denom + k_orb


def point_dipole_field_tensor_T_per_muB(displacement_angstrom: Sequence[float]) -> np.ndarray:
    """
    Classical point-dipole magnetic field tensor `D(r)` [in `T / mu_B`] at displacement
    `r = r_probe - R_spin` [in Ångströms]:
        `B_dip [T] = D(r) @ m [mu_B]`,   `D(r) = (0.92740100783 / |r|^3) (3 r_hat r_hat^T - I_3)`.
    """
    r_vec = np.asarray(displacement_angstrom, dtype=np.float64).reshape(3)
    r_norm = float(np.linalg.norm(r_vec))
    if r_norm <= 1.0e-12:
        raise ValueError("Dipole displacement vector must be non-zero.")
    r_hat = r_vec / r_norm
    return (DIPOLE_T_ANG3_PER_MUB / (r_norm ** 3)) * (3.0 * np.outer(r_hat, r_hat) - np.eye(3))


def fibonacci_sphere_directions(n_orientations: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic quasi-uniform Fibonacci lattice on the unit sphere `S^2` for fast,
    aliasing-free powder NMR / ESR orientation averaging. Returns `(unit_vectors [N x 3], weights [N])`.
    """
    n = max(1, int(n_orientations))
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=np.float64), np.array([1.0], dtype=np.float64)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / float(n)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = golden * idx
    vecs = np.column_stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z])
    weights = np.full(n, 1.0 / float(n), dtype=np.float64)
    return vecs, weights


# ============================================================================
# 3. Generalized Local-Spin Cluster Resonance Engine (NMR / NQR / ESR / ODMR)
# ============================================================================


VALID_PROVENANCE_SOURCES: Tuple[str, ...] = (
    "ab_initio",
    "experimental_fit",
    "literature",
    "assumed",
    "cef_soc",
    "qe_gipaw",
    "qe_gipaw_magres",
    "pyzfs",
)


@dataclass(frozen=True)
class ParameterProvenance:
    """
    Explicit scientific provenance and convention metadata attached to magnetic-resonance and
    optical-cycle parameters (§3.2).

    Canonical `source` categories:
      - `'ab_initio'` / `'qe_gipaw'` / `'qe_gipaw_magres'` / `'pyzfs'`: first-principles DFT / GIPAW / PyZFS
      - `'experimental_fit'`: fitted against experimental data (e.g. via `equipoise.fitting`)
      - `'literature'`: published experimental or theoretical value (include `reference`)
      - `'assumed'`: model assumption or uncalibrated placeholder
      - `'cef_soc'`: derived from single-ion crystal-field + spin-orbit calculation (`equipoise.single_ion`)
    """

    source: str
    convention: str
    reference: str | None = None
    unit: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not str(self.source).strip():
            raise ValueError("ParameterProvenance.source must be a non-empty string.")
        if not str(self.convention).strip():
            raise ValueError("ParameterProvenance.convention must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "convention": self.convention,
            "reference": self.reference,
            "unit": self.unit,
            "notes": self.notes,
        }


def _rodrigues_rotation_so3(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    """Right-handed active `SO(3)` rotation matrix around `axis` by `angle_rad`."""
    ax = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(ax))
    if norm <= 1.0e-15:
        raise ValueError("Rotation axis must be non-zero.")
    n = ax / norm
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    k_mat = np.array(
        [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]],
        dtype=np.float64,
    )
    return c * np.eye(3, dtype=np.float64) + (1.0 - c) * np.outer(n, n) + s * k_mat


@dataclass
class ZeroFieldSplittingData:
    r"""
    Electronic Zero-Field Splitting (`ZFS`) tensor `D_{ab}` with explicit provenance (`source`)
    and Hamiltonian convention (`convention`) tags.

    Standard EPR / ODMR convention (`convention='H_ZFS = S . D . S, Tr(D) = 0, D = 3/2 D_zz, E = (D_xx - D_yy)/2'`):
      - `H_ZFS / h = \sum_{a, b} D_{ab} S_a S_b = D [S_{Z}^2 - S(S+1)/3] + E (S_{X}^2 - S_{Y}^2)` [in `MHz`],
      - Principal values ordered by `|D_{ZZ}| >= |D_{YY}| >= |D_{XX}|` (or `|E / D| <= 1/3`),
        with `D = (3 / 2) D_{ZZ}` and `E = (D_{XX} - D_{YY}) / 2`.
    """

    D_tensor_MHz: np.ndarray  # shape (3, 3), traceless symmetric [MHz]
    D_principal_MHz: Tuple[float, float, float]  # (D_XX, D_YY, D_ZZ) [MHz]
    R_pas_so3: np.ndarray  # shape (3, 3) in SO(3), columns = PAS axes in crystal frame
    D_MHz: float
    E_MHz: float
    spin: float | None = None
    source: str = "assumed"
    convention: str = (
        "H_ZFS/h = S . D . S (Tr D = 0) = D [S_Z^2 - S(S+1)/3] + E (S_X^2 - S_Y^2), "
        "|D_ZZ| >= max(|D_XX|, |D_YY|), D = (3/2) D_ZZ, |E/D| <= 1/3"
    )
    reference: str | None = None
    raw_trace_residual_MHz: float = 0.0

    def __post_init__(self) -> None:
        self.D_tensor_MHz = np.asarray(self.D_tensor_MHz, dtype=np.float64).reshape(3, 3)
        self.R_pas_so3 = np.asarray(self.R_pas_so3, dtype=np.float64).reshape(3, 3)
        if not str(self.source).strip():
            raise ValueError("ZeroFieldSplittingData.source must be non-empty.")
        if not str(self.convention).strip():
            raise ValueError("ZeroFieldSplittingData.convention must be non-empty.")

    @property
    def provenance(self) -> ParameterProvenance:
        return ParameterProvenance(
            source=self.source,
            convention=self.convention,
            reference=self.reference,
            unit="MHz",
        )

    @property
    def D_GHz(self) -> float:
        return self.D_MHz * 1.0e-3

    @property
    def E_GHz(self) -> float:
        return self.E_MHz * 1.0e-3

    @property
    def D_meV(self) -> float:
        return self.D_MHz * MHZ_TO_MEV

    @property
    def E_meV(self) -> float:
        return self.E_MHz * MHZ_TO_MEV

    @property
    def D_cm_inv(self) -> float:
        return self.D_meV * MEV_TO_INV_CM

    @property
    def E_cm_inv(self) -> float:
        return self.E_meV * MEV_TO_INV_CM

    @property
    def D_tensor_GHz(self) -> np.ndarray:
        return self.D_tensor_MHz * 1.0e-3

    @property
    def D_tensor_meV(self) -> np.ndarray:
        return self.D_tensor_MHz * MHZ_TO_MEV

    @classmethod
    def from_tensor(
        cls,
        d_tensor: np.ndarray | Sequence[Sequence[float]],
        *,
        unit: str = "MHz",
        spin: float | None = None,
        source: str = "ab_initio",
        convention: str | None = None,
        reference: str | None = None,
    ) -> "ZeroFieldSplittingData":
        scale_mhz = convert_energy(1.0, unit, "MHz")
        d_raw = scale_mhz * np.asarray(d_tensor, dtype=np.float64).reshape(3, 3)
        d_sym = 0.5 * (d_raw + d_raw.T)
        tr_raw = float(np.trace(d_sym))
        d_trless = d_sym - (tr_raw / 3.0) * np.eye(3, dtype=np.float64)

        evals, evecs = np.linalg.eigh(d_trless)
        ord_abs = np.argsort(np.abs(evals), kind="stable")
        i_z = int(ord_abs[2])
        d_zz = float(evals[i_z])
        # Choose (X, Y) ordering so E = (D_XX - D_YY)/2 has the same sign as D (standard |E/D| <= 1/3 convention)
        i0, i1 = int(ord_abs[0]), int(ord_abs[1])
        d_scalar = 1.5 * d_zz
        if (d_scalar >= 0.0 and float(evals[i0] - evals[i1]) < 0.0) or (
            d_scalar < 0.0 and float(evals[i0] - evals[i1]) > 0.0
        ):
            i_x, i_y = i1, i0
        else:
            i_x, i_y = i0, i1
        d_xx, d_yy = float(evals[i_x]), float(evals[i_y])
        e_scalar = 0.5 * (d_xx - d_yy)
        r_pas = evecs[:, [i_x, i_y, i_z]].copy()
        if float(np.linalg.det(r_pas)) < 0.0:
            r_pas[:, 0] *= -1.0

        conv_str = (
            convention
            if convention is not None
            else (
                "H_ZFS/h = S . D . S (Tr D = 0) = D [S_Z^2 - S(S+1)/3] + E (S_X^2 - S_Y^2), "
                "|D_ZZ| >= max(|D_XX|, |D_YY|), D = (3/2) D_ZZ, E = (D_XX - D_YY)/2"
            )
        )
        return cls(
            D_tensor_MHz=d_trless,
            D_principal_MHz=(d_xx, d_yy, d_zz),
            R_pas_so3=r_pas,
            D_MHz=float(d_scalar),
            E_MHz=float(e_scalar),
            spin=float(spin) if spin is not None else None,
            source=str(source),
            convention=conv_str,
            reference=reference,
            raw_trace_residual_MHz=abs(tr_raw),
        )

    @classmethod
    def from_D_E(
        cls,
        D: float,
        E: float = 0.0,
        *,
        unit: str = "MHz",
        rotation_so3: np.ndarray | None = None,
        spin: float | None = None,
        source: str = "literature",
        convention: str | None = None,
        reference: str | None = None,
    ) -> "ZeroFieldSplittingData":
        d_mhz = convert_energy(float(D), unit, "MHz")
        e_mhz = convert_energy(float(E), unit, "MHz")
        d_xx = -(d_mhz / 3.0) + e_mhz
        d_yy = -(d_mhz / 3.0) - e_mhz
        d_zz = (2.0 / 3.0) * d_mhz
        d_pas = np.diag([d_xx, d_yy, d_zz]).astype(np.float64)
        if rotation_so3 is not None:
            r_mat = np.asarray(rotation_so3, dtype=np.float64).reshape(3, 3)
            if float(np.max(np.abs(r_mat.T @ r_mat - np.eye(3)))) > 1.0e-8 or abs(
                float(np.linalg.det(r_mat)) - 1.0
            ) > 1.0e-8:
                raise ValueError("rotation_so3 must be a proper SO(3) rotation matrix.")
        else:
            r_mat = np.eye(3, dtype=np.float64)
        d_cryst = r_mat @ d_pas @ r_mat.T
        conv_str = (
            convention
            if convention is not None
            else "H_ZFS/h = D [S_Z^2 - S(S+1)/3] + E (S_X^2 - S_Y^2) in principal frame R_pas_so3"
        )
        return cls(
            D_tensor_MHz=0.5 * (d_cryst + d_cryst.T),
            D_principal_MHz=(float(d_xx), float(d_yy), float(d_zz)),
            R_pas_so3=r_mat.copy(),
            D_MHz=float(d_mhz),
            E_MHz=float(e_mhz),
            spin=float(spin) if spin is not None else None,
            source=str(source),
            convention=conv_str,
            reference=reference,
            raw_trace_residual_MHz=0.0,
        )

    @classmethod
    def from_projected_multiplet(
        cls,
        projected: ProjectedMultipletResult,
        *,
        reference: str | None = None,
    ) -> "ZeroFieldSplittingData":
        """Extracts `ZeroFieldSplittingData` from a Stage-2 `ProjectedMultipletResult` with `source='cef_soc'`."""
        od = projected.operator_dictionary
        ref = reference or f"equipoise.single_ion ({projected.ion_result.spec.shell})"
        return cls.from_tensor(
            od.zfs_tensor_meV,
            unit="meV",
            spin=od.effective_spin,
            source="cef_soc",
            convention=(
                "Projected effective spin Hamiltonian H_ZFS = S_eff . D . S_eff (Tr D = 0) in cubic "
                "frame from exact Fock-space CEF + SOC diagonalization"
            ),
            reference=ref,
        )

    @classmethod
    def from_single_ion_ground_quartet_c3(
        cls,
        ion_result: SingleIonResult,
        *,
        reference: str | None = None,
    ) -> "ZeroFieldSplittingData":
        """
        Extracts uniaxial `S = 3/2` ZFS (`H_ZFS = D [S_{c3}^2 - 5/4]`, `2D = E(+-3/2 = 2Abar) - E(+-1/2 = Ebar)`)
        directly from a `C_3`-symmetric `d^3` (`^4A_2`, e.g. ruby `Cr^3+`) `SingleIonResult`, tagged `source='cef_soc'`.
        """
        lt = ion_result.level_table()
        if len(lt) >= 2 and lt[0]["degeneracy"] == 2 and lt[1]["degeneracy"] == 2:
            ir0 = lt[0].get("c3_irrep", "")
            ir1 = lt[1].get("c3_irrep", "")
            de_mev = float(lt[1]["energy_meV"] - lt[0]["energy_meV"])
            if ir0 == "2Abar" and ir1 == "Ebar":
                two_d_mev = -de_mev
            elif ir0 == "Ebar" and ir1 == "2Abar":
                two_d_mev = +de_mev
            else:
                raise ValueError(
                    f"Lowest two doublets have C3 irreps ({ir0!r}, {ir1!r}); expected ('2Abar', 'Ebar') for S=3/2 quartet."
                )
        elif len(lt) >= 1 and lt[0]["degeneracy"] == 4:
            two_d_mev = 0.0
        else:
            raise ValueError("Ground manifold is not an S = 3/2 quartet (4-fold or two Kramers doublets).")

        ref = reference or f"equipoise.single_ion ({ion_result.spec.shell}, C3 || [111])"
        return cls.from_D_E(
            0.5 * two_d_meV if (two_d_meV := two_d_mev) is not None else 0.0,
            0.0,
            unit="meV",
            rotation_so3=TRIGONAL_C3_TO_CUBIC_MATRIX,
            spin=1.5,
            source="cef_soc",
            convention="Uniaxial C3 || [111] S = 3/2 quartet: 2D = E(2Abar, +-3/2) - E(Ebar, +-1/2)",
            reference=ref,
        )

    @classmethod
    def from_pyzfs(
        cls,
        data_or_text: str | Mapping[str, Any],
        *,
        unit: str | None = None,
        spin: float = 1.0,
        reference: str | None = None,
    ) -> "ZeroFieldSplittingData":
        """
        Imports first-principles spin-spin ZFS tensor output from `PyZFS` (dict/JSON or stdout text),
        attaching `source='pyzfs'` and PyZFS's traceless `H_ZFS = S . D . S` convention tag.
        """
        if isinstance(data_or_text, Mapping):
            d_map = dict(data_or_text)
        else:
            s_txt = str(data_or_text).strip()
            if s_txt.startswith("{"):
                d_map = json.loads(s_txt)
            else:
                # Parse PyZFS stdout block: `D tensor (in MHz):` (or `cm^-1`) followed by 3 rows of 3 floats
                m_hdr = re.search(
                    r"D\s+tensor\s*(?:\((?:in\s+)?([A-Za-z0-9^\-]+)\))?\s*:?",
                    s_txt,
                    flags=re.IGNORECASE,
                )
                u_det = unit or (m_hdr.group(1) if (m_hdr and m_hdr.group(1)) else "MHz")
                search_body = s_txt[m_hdr.end() :] if m_hdr else s_txt
                float_re = r"[+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?"
                row_re = re.compile(rf"^\s*({float_re})\s+({float_re})\s+({float_re})\s*$")
                rows: List[List[float]] = []
                for ln in search_body.splitlines():
                    if not ln.strip():
                        if rows:
                            break
                        continue
                    mr = row_re.match(ln.replace("D", "e").replace("d", "e"))
                    if mr:
                        rows.append([float(mr.group(1)), float(mr.group(2)), float(mr.group(3))])
                        if len(rows) == 3:
                            break
                if len(rows) != 3:
                    raise ValueError("Could not parse 3x3 D tensor from PyZFS text output.")
                return cls.from_tensor(
                    rows,
                    unit=u_det,
                    spin=spin,
                    source="pyzfs",
                    convention=(
                        "PyZFS first-principles spin-spin dipolar ZFS: H_ZFS/h = S . D . S (Tr D = 0), "
                        "D = (3/2) D_ZZ, E = (D_XX - D_YY)/2"
                    ),
                    reference=reference or "PyZFS (Ma, Govoni & Galli, npj Comput. Mater. 6, 85 (2020))",
                )

        u_use = str(unit or d_map.get("unit", "MHz"))
        for key_t in ("D_tensor_MHz", "D_tensor", "d_tensor", "tensor"):
            if key_t in d_map and d_map[key_t] is not None:
                t_unit = "MHz" if key_t == "D_tensor_MHz" else u_use
                return cls.from_tensor(
                    d_map[key_t],
                    unit=t_unit,
                    spin=float(d_map.get("spin", spin)),
                    source=str(d_map.get("source", "pyzfs")),
                    convention=(
                        "PyZFS first-principles spin-spin dipolar ZFS: H_ZFS/h = S . D . S (Tr D = 0), "
                        "D = (3/2) D_ZZ, E = (D_XX - D_YY)/2"
                    ),
                    reference=reference
                    or d_map.get("reference")
                    or "PyZFS (Ma, Govoni & Galli, npj Comput. Mater. 6, 85 (2020))",
                )
        if "D" in d_map or "D_MHz" in d_map:
            d_v = float(d_map.get("D_MHz", d_map.get("D", 0.0)))
            e_v = float(d_map.get("E_MHz", d_map.get("E", 0.0)))
            de_unit = "MHz" if "D_MHz" in d_map else u_use
            return cls.from_D_E(
                d_v,
                e_v,
                unit=de_unit,
                spin=float(d_map.get("spin", spin)),
                source=str(d_map.get("source", "pyzfs")),
                reference=reference
                or d_map.get("reference")
                or "PyZFS (Ma, Govoni & Galli, npj Comput. Mater. 6, 85 (2020))",
            )
        raise ValueError("PyZFS mapping must contain 'D_tensor' / 'D_tensor_MHz' or ('D', 'E').")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "D_tensor_MHz": self.D_tensor_MHz.tolist(),
            "D_principal_MHz": list(self.D_principal_MHz),
            "R_pas_so3": self.R_pas_so3.tolist(),
            "D_MHz": self.D_MHz,
            "E_MHz": self.E_MHz,
            "D_GHz": self.D_GHz,
            "E_GHz": self.E_GHz,
            "D_cm_inv": self.D_cm_inv,
            "E_cm_inv": self.E_cm_inv,
            "spin": self.spin,
            "source": self.source,
            "convention": self.convention,
            "reference": self.reference,
            "raw_trace_residual_MHz": self.raw_trace_residual_MHz,
        }


@dataclass
class CoupledHyperfineSpin:
    """
    Ancillary local spin `I_k` coupled to the primary probe spin `S_0` via `S_0 . A_k . I_k`
    (e.g. host `14N` [`I = 1`] or `15N` [`I = 1/2`] or `13C` [`I = 1/2`] on an `NV^-` center
    or transition-metal / rare-earth ESR ion), carrying explicit provenance & convention metadata.
    """

    spin: float
    hyperfine_MHz: np.ndarray | Tuple[float, float, float] | float
    gamma_MHz_per_T: float = 0.0
    quadrupole_P_MHz: float = 0.0  # axial P * [I_z^2 - I(I+1)/3] (e.g. -4.95 MHz for 14N in NV^-)
    eta: float = 0.0
    quadrupole_tensor_MHz: np.ndarray | None = None
    efg_rotation: np.ndarray | None = None
    label: str = ""
    source: str = "assumed"
    convention: str = (
        "H_hf/h = S_0 . A . I_k + P [I_{kz}^2 - I_k(I_k+1)/3 + (eta/3)(I_{kx}^2 - I_{ky}^2)] "
        "- gamma_k B . I_k [MHz]"
    )
    reference: str | None = None

    @property
    def provenance(self) -> ParameterProvenance:
        return ParameterProvenance(
            source=self.source,
            convention=self.convention,
            reference=self.reference,
            unit="MHz",
        )

    def resolved_hyperfine_matrix_MHz(self) -> np.ndarray:
        a = self.hyperfine_MHz
        if isinstance(a, (int, float)):
            return float(a) * np.eye(3, dtype=np.float64)
        arr = np.asarray(a, dtype=np.float64)
        if arr.shape == (3,):
            return np.diag(arr)
        if arr.shape == (3, 3):
            return arr.copy()
        raise ValueError(f"hyperfine_MHz must be scalar, (3,), or (3, 3), got shape {arr.shape}")

    def resolved_quadrupole_zfs_tensor_MHz(self) -> np.ndarray:
        if self.quadrupole_tensor_MHz is not None:
            q = np.asarray(self.quadrupole_tensor_MHz, dtype=np.float64).reshape(3, 3)
            q_sym = 0.5 * (q + q.T)
            return q_sym - (float(np.trace(q_sym)) / 3.0) * np.eye(3, dtype=np.float64)
        d_val = float(self.quadrupole_P_MHz)
        e_val = float(self.quadrupole_P_MHz) * float(self.eta) / 3.0
        d_ten = np.diag([-(d_val / 3.0) + e_val, -(d_val / 3.0) - e_val, 2.0 * d_val / 3.0])
        if self.efg_rotation is not None:
            r_mat = np.asarray(self.efg_rotation, dtype=np.float64).reshape(3, 3)
            d_ten = r_mat @ d_ten @ r_mat.T
        return 0.5 * (d_ten + d_ten.T)

    def rotated(self, rotation_so3: np.ndarray) -> "CoupledHyperfineSpin":
        r_mat = np.asarray(rotation_so3, dtype=np.float64).reshape(3, 3)
        a_rot = r_mat @ self.resolved_hyperfine_matrix_MHz() @ r_mat.T
        q_ten = self.resolved_quadrupole_zfs_tensor_MHz()
        q_rot = (r_mat @ q_ten @ r_mat.T) if float(np.max(np.abs(q_ten))) > 0.0 else None
        return CoupledHyperfineSpin(
            spin=self.spin,
            hyperfine_MHz=a_rot,
            gamma_MHz_per_T=self.gamma_MHz_per_T,
            quadrupole_P_MHz=self.quadrupole_P_MHz if q_rot is None else 0.0,
            eta=self.eta if q_rot is None else 0.0,
            quadrupole_tensor_MHz=q_rot,
            efg_rotation=None,
            label=self.label,
            source=self.source,
            convention=self.convention,
            reference=self.reference,
        )


def _build_zfs_matrix_MHz(
    spin_s: float,
    *,
    zfs_D_MHz: float = 0.0,
    zfs_E_MHz: float = 0.0,
    zfs_tensor_MHz: np.ndarray | None = None,
    nu_Q_MHz: float | None = None,
    eta: float = 0.0,
    nu_Q_tensor_MHz: np.ndarray | None = None,
    efg_rotation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Constructs the exact `(2S + 1) x (2S + 1)` quadratic traceless anisotropy Hamiltonian
    [in `MHz`] from either `(nu_Q_MHz, eta)` / `nu_Q_tensor_MHz` (NMR/NQR convention) or
    `(zfs_D_MHz, zfs_E_MHz)` / `zfs_tensor_MHz` (ESR/ODMR convention).
    """
    sm = spin_matrices(spin_s)
    sx, sy, sz, s2 = sm["Sx"], sm["Sy"], sm["Sz"], sm["S2"]
    s_ops = (sx, sy, sz)
    dim = sz.shape[0]
    if dim < 2:
        return np.zeros((dim, dim), dtype=np.complex128)

    if nu_Q_tensor_MHz is not None:
        # Matches previousNMR/nmr.py setupHQ: HQ = (1/9) sum_{a,b} nu_{ab} [3/2 (I_a I_b + I_b I_a) - delta_{ab} I^2]
        nu_t = np.asarray(nu_Q_tensor_MHz, dtype=np.float64).reshape(3, 3)
        if efg_rotation is not None:
            r_mat = np.asarray(efg_rotation, dtype=np.float64).reshape(3, 3)
            nu_t = r_mat @ nu_t @ r_mat.T
        hq = np.zeros((dim, dim), dtype=np.complex128)
        for a in range(3):
            for b in range(3):
                if abs(nu_t[a, b]) <= 1.0e-15:
                    continue
                if a == b:
                    hq += nu_t[a, a] * (3.0 * (s_ops[a] @ s_ops[a]) - s2)
                else:
                    hq += nu_t[a, b] * 1.5 * (s_ops[a] @ s_ops[b] + s_ops[b] @ s_ops[a])
        return 0.5 * (hq + hq.conj().T) / 9.0

    if zfs_tensor_MHz is not None:
        d_ten = np.asarray(zfs_tensor_MHz, dtype=np.float64).reshape(3, 3)
    else:
        if nu_Q_MHz is not None:
            d_val = 0.5 * float(nu_Q_MHz)
            e_val = float(nu_Q_MHz) * float(eta) / 6.0
        else:
            d_val = float(zfs_D_MHz)
            e_val = float(zfs_E_MHz)
        d_ten = np.diag([-(d_val / 3.0) + e_val, -(d_val / 3.0) - e_val, (2.0 * d_val / 3.0)])
        if efg_rotation is not None:
            r_mat = np.asarray(efg_rotation, dtype=np.float64).reshape(3, 3)
            d_ten = r_mat @ d_ten @ r_mat.T

    # H_ZFS = sum_{a,b} D_{ab} * 1/2 (S_a S_b + S_b S_a) (for traceless D_ten, trace shift is zero!)
    d_trless = d_ten - (float(np.trace(d_ten)) / 3.0) * np.eye(3)
    hzfs = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(3):
        for b in range(3):
            if abs(d_trless[a, b]) > 1.0e-15:
                hzfs += 0.5 * d_trless[a, b] * (s_ops[a] @ s_ops[b] + s_ops[b] @ s_ops[a])
    return 0.5 * (hzfs + hzfs.conj().T)


class LocalSpinResonanceSystem:
    """
    Unified exact local-spin resonance diagonalizer & spectrum simulator supporting
    `NMR` / `NQR`, `ESR`, and `ODMR` over `H_loc = H_{S_0} (otimes H_{I_1} otimes ...)`.

    All internal Hamiltonian matrix elements are stored in **`MHz`** (`H / h`).
    """

    def __init__(
        self,
        spin: float,
        *,
        mode: str = "nmr",  # "nmr", "esr", or "odmr"
        gamma_MHz_per_T: float | None = None,
        g_tensor: np.ndarray | Sequence[float] | float | None = None,
        knight_shift_tensor: np.ndarray | Sequence[float] | float | None = None,
        K_iso: float = 0.0,
        K_ax: float = 0.0,
        K_aniso: float = 0.0,
        nu_Q_MHz: float | None = None,
        eta: float = 0.0,
        nu_Q_tensor_MHz: np.ndarray | None = None,
        zfs_D_MHz: float = 0.0,
        zfs_E_MHz: float = 0.0,
        zfs_tensor_MHz: np.ndarray | None = None,
        zfs: ZeroFieldSplittingData | None = None,
        efg_rotation: np.ndarray | None = None,
        extra_static_H_MHz: np.ndarray | None = None,
        coupled_spins: Sequence[CoupledHyperfineSpin] = (),
        optical_polarization: float = 0.85,
    ) -> None:
        self.primary_spin = float(spin)
        self.mode = str(mode).strip().lower()
        if self.mode not in ("nmr", "nqr", "esr", "epr", "odmr"):
            raise ValueError(f"Unsupported resonance mode {mode!r}; expected 'nmr', 'esr', or 'odmr'.")
        self.is_electronic = self.mode in ("esr", "epr", "odmr")
        self.optical_polarization = float(optical_polarization)
        self.coupled_spins = tuple(coupled_spins)
        self.zfs_data: ZeroFieldSplittingData | None = zfs
        self.nu_Q_MHz = float(nu_Q_MHz) if nu_Q_MHz is not None else 0.0
        self.eta = float(eta)
        if efg_rotation is not None:
            r_efg = np.asarray(efg_rotation, dtype=np.float64).reshape(3, 3)
            if float(np.max(np.abs(r_efg.T @ r_efg - np.eye(3)))) > 1.0e-8 or abs(
                float(np.linalg.det(r_efg)) - 1.0
            ) > 1.0e-8:
                raise ValueError("efg_rotation must belong to SO(3) (R^T R = I, det R = +1).")
            self.efg_rotation_so3 = r_efg.copy()
        else:
            self.efg_rotation_so3 = np.eye(3, dtype=np.float64)
        if nu_Q_tensor_MHz is not None:
            q_raw = np.asarray(nu_Q_tensor_MHz, dtype=np.float64).reshape(3, 3)
            self.nu_Q_tensor_MHz: np.ndarray | None = (
                self.efg_rotation_so3 @ q_raw @ self.efg_rotation_so3.T
            ).copy()
        elif nu_Q_MHz is not None:
            q_diag = np.diag(
                [
                    -0.5 * self.nu_Q_MHz * (1.0 - self.eta),
                    -0.5 * self.nu_Q_MHz * (1.0 + self.eta),
                    self.nu_Q_MHz,
                ]
            ).astype(np.float64)
            self.nu_Q_tensor_MHz = self.efg_rotation_so3 @ q_diag @ self.efg_rotation_so3.T
        else:
            self.nu_Q_tensor_MHz = None
        if zfs is not None:
            zfs_tensor_MHz = zfs.D_tensor_MHz

        dims = [int(round(2.0 * self.primary_spin + 1.0))] + [
            int(round(2.0 * cs.spin + 1.0)) for cs in self.coupled_spins
        ]
        self.sub_dims = tuple(dims)
        self.dim = int(math.prod(dims))
        if self.dim > 128:
            raise ValueError(
                f"LocalSpinResonanceSystem local cluster dim = {self.dim} exceeds 128; reduce coupled ancillary spins."
            )

        # Lift single-spin operators S_0^{x,y,z} and I_k^{x,y,z} to full tensor-product space
        def _embed_op(slot: int, op_mat: np.ndarray) -> np.ndarray:
            cur = np.array([[1.0]], dtype=np.complex128)
            for idx, d_i in enumerate(self.sub_dims):
                cur = np.kron(
                    cur,
                    op_mat if idx == slot else np.eye(d_i, dtype=np.complex128),
                )
            return cur

        sm0 = spin_matrices(self.primary_spin)
        self.S0_ops = (
            _embed_op(0, sm0["Sx"]),
            _embed_op(0, sm0["Sy"]),
            _embed_op(0, sm0["Sz"]),
        )
        self.anc_ops: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for k_idx, cs in enumerate(self.coupled_spins):
            sm_k = spin_matrices(cs.spin)
            self.anc_ops.append(
                (
                    _embed_op(k_idx + 1, sm_k["Sx"]),
                    _embed_op(k_idx + 1, sm_k["Sy"]),
                    _embed_op(k_idx + 1, sm_k["Sz"]),
                )
            )

        # Bright-state projector P_{m_S = 0} for ODMR optical pumping & PL contrast readout
        d0 = self.sub_dims[0]
        p_ms0_sub = np.zeros((d0, d0), dtype=np.complex128)
        if (d0 & 1) == 1:
            # Integer spin S_0 (e.g. S_0 = 1 triplet: index S_0 corresponds to m_S == 0!)
            p_ms0_sub[d0 // 2, d0 // 2] = 1.0
        else:
            p_ms0_sub[0, 0] = 1.0
        self.P_ms0 = _embed_op(0, p_ms0_sub)

        # Static zero-field Hamiltonian H_0 [MHz]: primary ZFS/quadrupole + extra CEF + hyperfine + ancillary quadrupole
        h0_prim = _build_zfs_matrix_MHz(
            self.primary_spin,
            zfs_D_MHz=zfs_D_MHz,
            zfs_E_MHz=zfs_E_MHz,
            zfs_tensor_MHz=zfs_tensor_MHz,
            nu_Q_MHz=nu_Q_MHz,
            eta=eta,
            nu_Q_tensor_MHz=nu_Q_tensor_MHz,
            efg_rotation=efg_rotation,
        )
        if extra_static_H_MHz is not None:
            ex_h = np.asarray(extra_static_H_MHz, dtype=np.complex128)
            if ex_h.shape != (d0, d0):
                raise ValueError(f"extra_static_H_MHz shape {ex_h.shape} != ({d0}, {d0})")
            h0_prim = h0_prim + ex_h
        h_static = _embed_op(0, h0_prim)

        for k_idx, cs in enumerate(self.coupled_spins):
            a_mat = cs.resolved_hyperfine_matrix_MHz()
            ik_ops = self.anc_ops[k_idx]
            for a in range(3):
                for b in range(3):
                    if abs(a_mat[a, b]) > 1.0e-15:
                        h_static = h_static + a_mat[a, b] * (self.S0_ops[a] @ ik_ops[b])
            q_ten_k = cs.resolved_quadrupole_zfs_tensor_MHz()
            if float(np.max(np.abs(q_ten_k))) > 1.0e-15 and int(round(2.0 * cs.spin)) >= 2:
                hq_k = _build_zfs_matrix_MHz(cs.spin, zfs_tensor_MHz=q_ten_k)
                h_static = h_static + _embed_op(k_idx + 1, hq_k)

        self.H_static_MHz = 0.5 * (h_static + h_static.conj().T)

        # Zeeman tensor coupling Z_eff [MHz / T] such that H_Zeeman(B) = sum_a B_a * (Z_op_a)
        #   - Electronic (ESR/ODMR): H_Z / h = +(mu_B / h) B . g . S_0 - sum_k gamma_k B . I_k
        #   - Nuclear (NMR/NQR):     H_Z / h = -gamma_n B_ext . (I + K) . I_0 - gamma_n B_int . I_0
        if self.is_electronic:
            if g_tensor is None:
                g_mat = 2.0023193 * np.eye(3, dtype=np.float64)
            elif isinstance(g_tensor, (int, float)):
                g_mat = float(g_tensor) * np.eye(3, dtype=np.float64)
            else:
                g_arr = np.asarray(g_tensor, dtype=np.float64)
                g_mat = np.diag(g_arr) if g_arr.shape == (3,) else g_arr.reshape(3, 3)
            self.g_tensor = g_mat
            self.gamma_MHz_per_T = float(gamma_MHz_per_T or 0.0)
            self.knight_tensor = np.zeros((3, 3), dtype=np.float64)
            # Primary coupling tensor [MHz / T]: +(mu_B / h) * g_mat
            self.zeeman_coupling_ext_MHz_per_T = MUB_MHZ_PER_T * g_mat
            self.zeeman_coupling_int_MHz_per_T = MUB_MHZ_PER_T * g_mat
        else:
            gam = float(gamma_MHz_per_T if gamma_MHz_per_T is not None else 10.0)
            self.gamma_MHz_per_T = gam
            self.g_tensor = np.eye(3, dtype=np.float64)
            if knight_shift_tensor is not None:
                k_arr = np.asarray(knight_shift_tensor, dtype=np.float64)
                k_mat = (
                    float(k_arr) * np.eye(3)
                    if k_arr.ndim == 0
                    else (np.diag(k_arr) if k_arr.shape == (3,) else k_arr.reshape(3, 3))
                )
            else:
                # Standard principal-frame Knight shift:
                # K(theta, phi) = K_iso + K_ax (3 cos^2 theta - 1)/2 - (K_aniso / 2) sin^2 theta cos(2 phi)
                # => K_xx = K_iso - K_ax/2 - K_aniso/2, K_yy = K_iso - K_ax/2 + K_aniso/2, K_zz = K_iso + K_ax
                k_mat = np.diag(
                    [
                        float(K_iso) - 0.5 * float(K_ax) - 0.5 * float(K_aniso),
                        float(K_iso) - 0.5 * float(K_ax) + 0.5 * float(K_aniso),
                        float(K_iso) + float(K_ax),
                    ]
                )
                if efg_rotation is not None:
                    r_mat = np.asarray(efg_rotation, dtype=np.float64).reshape(3, 3)
                    k_mat = r_mat @ k_mat @ r_mat.T
            self.knight_tensor = k_mat
            self.zeeman_coupling_ext_MHz_per_T = -gam * (np.eye(3) + k_mat)
            self.zeeman_coupling_int_MHz_per_T = -gam * np.eye(3)

        # RF / Microwave B_1 drive dipole operators (dimensionless normalized by primary coupling scale)
        if self.is_electronic:
            # B_1 couples primarily to g . S_0
            self.drive_ops = tuple(
                self.g_tensor[a, 0] * self.S0_ops[0]
                + self.g_tensor[a, 1] * self.S0_ops[1]
                + self.g_tensor[a, 2] * self.S0_ops[2]
                for a in range(3)
            )
        else:
            self.drive_ops = self.S0_ops

    def hamiltonian_MHz(
        self,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Builds the full `dim x dim` Hermitian spin Hamiltonian `H / h` [in `MHz`]."""
        be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
        bi = np.asarray(b_int_T, dtype=np.float64).reshape(3)
        h = self.H_static_MHz.copy()

        c_prim = be @ self.zeeman_coupling_ext_MHz_per_T + bi @ self.zeeman_coupling_int_MHz_per_T
        for a in range(3):
            if abs(c_prim[a]) > 1.0e-15:
                h = h + float(c_prim[a]) * self.S0_ops[a]

        btot = be + bi
        if float(np.linalg.norm(btot)) > 1.0e-15:
            for k_idx, cs in enumerate(self.coupled_spins):
                if abs(cs.gamma_MHz_per_T) > 1.0e-15:
                    ik_ops = self.anc_ops[k_idx]
                    for a in range(3):
                        if abs(btot[a]) > 1.0e-15:
                            h = h - (cs.gamma_MHz_per_T * float(btot[a])) * ik_ops[a]

        return 0.5 * (h + h.conj().T)

    def transitions(
        self,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        population_mode: str | None = None,
        temperature_K: float = 4.2,
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
        frequency_exponent: float = 0.0,
    ) -> List[Dict[str, float]]:
        """
        Diagonalizes `H(B_ext, B_int)` and returns all resonance transitions `(a -> b)` with
        `freq_MHz`, `freq_GHz`, `matrix_element_sq`, `intensity`, and (for ODMR) `pl_contrast`.
        """
        pop_mode = (
            str(population_mode).strip().lower()
            if population_mode is not None
            else ("optical_ms0" if self.mode == "odmr" else ("boltzmann" if self.is_electronic else "high_temp_linear"))
        )

        h_mat = self.hamiltonian_MHz(b_ext_T=b_ext_T, b_int_T=b_int_T)
        w, v = np.linalg.eigh(h_mat)

        # Evaluate microwave/RF transition matrix element squared |<b | V_drive | a>|^2
        if coil_direction is not None:
            c_vec = np.asarray(coil_direction, dtype=np.float64).reshape(3)
            cn = float(np.linalg.norm(c_vec))
            if cn <= 1.0e-15:
                raise ValueError("coil_direction must be non-zero.")
            u_c = c_vec / cn
            d_op = (
                u_c[0] * self.drive_ops[0]
                + u_c[1] * self.drive_ops[1]
                + u_c[2] * self.drive_ops[2]
            )
            m_sq = np.abs(v.conj().T @ d_op @ v) ** 2
        else:
            # Isotropic unpolarized / powder RF average (1/3) sum_{a=x,y,z} |<b | D_a | a>|^2
            # or perpendicular microwave average when B_ext != 0:
            be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
            bn = float(np.linalg.norm(be))
            if bn > 1.0e-9:
                # Average over the 2 transverse directions perpendicular to B_ext!
                b_hat = be / bn
                ref = np.array([1.0, 0.0, 0.0]) if abs(b_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                e1 = np.cross(b_hat, ref)
                e1 /= float(np.linalg.norm(e1))
                e2 = np.cross(b_hat, e1)
                op1 = e1[0] * self.drive_ops[0] + e1[1] * self.drive_ops[1] + e1[2] * self.drive_ops[2]
                op2 = e2[0] * self.drive_ops[0] + e2[1] * self.drive_ops[1] + e2[2] * self.drive_ops[2]
                m_sq = 0.5 * (
                    np.abs(v.conj().T @ op1 @ v) ** 2 + np.abs(v.conj().T @ op2 @ v) ** 2
                )
            else:
                m_sq = (
                    np.abs(v.conj().T @ self.drive_ops[0] @ v) ** 2
                    + np.abs(v.conj().T @ self.drive_ops[1] @ v) ** 2
                    + np.abs(v.conj().T @ self.drive_ops[2] @ v) ** 2
                ) / 3.0

        # Eigenstate populations & ODMR bright-state weights w_n^(0) = <n | P_{m_S = 0} | n>
        ms0_weights = np.real(np.einsum("in,ij,jn->n", v.conj(), self.P_ms0, v))
        if pop_mode == "boltzmann":
            t_k = max(1.0e-4, float(temperature_K))
            beta_mhz = MHZ_TO_MEV / (KB_MEV_PER_K * t_k)
            e_shift = w - float(w[0])
            boltz = np.exp(-beta_mhz * e_shift)
            pops = boltz / float(np.sum(boltz))
        elif pop_mode == "optical_ms0":
            # Non-thermal optical ISC pumping into m_S = 0 bright character
            pol = max(0.0, min(1.0, self.optical_polarization))
            raw_p = (1.0 - pol) / float(self.dim) + pol * ms0_weights
            pops = raw_p / max(float(np.sum(raw_p)), 1.0e-15)
        elif pop_mode == "high_temp_linear":
            pops = np.full(self.dim, 1.0 / float(self.dim), dtype=np.float64)
        else:
            raise ValueError(
                f"Unknown population_mode {pop_mode!r}; expected 'high_temp_linear', 'boltzmann', or 'optical_ms0'."
            )

        out: List[Dict[str, float]] = []
        for a in range(self.dim):
            for b in range(a + 1, self.dim):
                df = float(w[b] - w[a])
                if df < float(min_freq_MHz):
                    continue
                msq = float(np.real(m_sq[a, b]))
                if msq <= 1.0e-14:
                    continue
                if pop_mode == "high_temp_linear":
                    intens = msq
                    contrast = 0.0
                elif pop_mode == "boltzmann":
                    intens = abs(float(pops[a] - pops[b])) * msq
                    contrast = 0.0
                else:
                    # ODMR Delta PL contrast: microwave saturation equalizes (p_a, p_b) -> 0.5*(p_a + p_b),
                    # changing bright fluorescence by -0.5 * (p_a - p_b) * (w_a^(0) - w_b^(0)) * saturation_eff!
                    contrast = float(
                        0.5 * (pops[a] - pops[b]) * (ms0_weights[a] - ms0_weights[b]) * msq
                    )
                    intens = abs(contrast)
                if abs(float(frequency_exponent)) > 1.0e-15:
                    intens = float(intens) * (df ** float(frequency_exponent))
                out.append(
                    {
                        "level_low": float(a),
                        "level_high": float(b),
                        "freq_MHz": df,
                        "freq_GHz": df * 1.0e-3,
                        "matrix_element_sq": msq,
                        "intensity": intens,
                        "odmr_pl_contrast": contrast,
                    }
                )
        return out

    def frequency_spectrum(
        self,
        freqs_MHz: Sequence[float] | np.ndarray,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        internal_field_distribution: Sequence[Tuple[float, Sequence[float]]] | None = None,
        powder_orientations: int = 0,
        b_ext_magnitude_T: float | None = None,
        fwhm_MHz: float = 0.15,
        lineshape: str = "lorentzian",
        empirical_kernel: Mapping[str, Any] | None = None,
        population_mode: str | None = None,
        temperature_K: float = 4.2,
        coil_direction: Sequence[float] | None = None,
        frequency_exponent: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Simulates a frequency-swept `NMR`, `NQR`, `ESR`, or `ODMR` spectrum over `freqs_MHz`
        (supporting single-crystal, multi-component internal-field distributions such as SDW
        sublattices, or `powder_orientations > 0` spherical powder averaging).
        """
        f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
        spec = np.zeros_like(f_grid, dtype=np.float64)
        odmr_dip = np.zeros_like(f_grid, dtype=np.float64)
        hwhm = 0.5 * max(1.0e-9, float(fwhm_MHz))
        sigma_g = float(fwhm_MHz) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        ls = str(lineshape).strip().lower()
        if empirical_kernel is None and ls not in ("lorentzian", "gaussian"):
            raise ValueError(
                f"Unknown lineshape {lineshape!r}; expected 'lorentzian' or 'gaussian'."
            )

        b_int_entries: List[Tuple[float, np.ndarray]] = (
            [(float(w), np.asarray(v, dtype=np.float64).reshape(3)) for w, v in internal_field_distribution]
            if internal_field_distribution is not None
            else [(1.0, np.asarray(b_int_T, dtype=np.float64).reshape(3))]
        )

        configs: List[Tuple[float, np.ndarray, np.ndarray]] = []
        if powder_orientations and int(powder_orientations) > 1:
            b_mag = (
                float(b_ext_magnitude_T)
                if b_ext_magnitude_T is not None
                else float(np.linalg.norm(b_ext_T))
            )
            dirs, wts = fibonacci_sphere_directions(int(powder_orientations))
            for u_vec, wt_p in zip(dirs, wts):
                for wt_i, bi_vec in b_int_entries:
                    configs.append((float(wt_p) * float(wt_i), b_mag * u_vec, bi_vec))
        else:
            be_base = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
            for wt_i, bi_vec in b_int_entries:
                configs.append((float(wt_i), be_base, bi_vec))

        all_lines: List[Dict[str, float]] = []
        kern_offsets: np.ndarray | None = None
        kern_values: np.ndarray | None = None
        if empirical_kernel is not None:
            kern_offsets = np.asarray(empirical_kernel["offset_freqs_MHz"], dtype=np.float64).reshape(-1)
            kern_values = np.asarray(empirical_kernel["kernel_density_per_MHz"], dtype=np.float64).reshape(-1)

        for wt, be_v, bi_v in configs:
            lines = self.transitions(
                b_ext_T=be_v,
                b_int_T=bi_v,
                population_mode=population_mode,
                temperature_K=temperature_K,
                coil_direction=coil_direction if powder_orientations <= 1 else None,
                frequency_exponent=frequency_exponent,
            )
            if len(configs) == 1:
                all_lines = lines
            for ln in lines:
                f0 = ln["freq_MHz"]
                amp = wt * ln["intensity"]
                c_amp = wt * ln["odmr_pl_contrast"]
                df = f_grid - f0
                if kern_offsets is not None and kern_values is not None:
                    prof = np.interp(df, kern_offsets, kern_values, left=0.0, right=0.0)
                elif ls == "gaussian":
                    prof = np.exp(-0.5 * (df / sigma_g) ** 2) / (
                        sigma_g * math.sqrt(2.0 * math.pi)
                    )
                else:
                    # Area-normalized Lorentzian (1 / pi) * hwhm / (df^2 + hwhm^2)
                    prof = (hwhm / math.pi) / (df * df + hwhm * hwhm)
                spec += amp * prof
                odmr_dip -= c_amp * prof

        return {
            "freqs_MHz": f_grid,
            "freqs_GHz": f_grid * 1.0e-3,
            "intensity": spec,
            "odmr_normalized_pl": (
                1.0 + (0.05 * odmr_dip) / (1.0 + (0.05 / 0.30) * np.abs(odmr_dip))
                if self.mode == "odmr"
                else None
            ),
            "odmr_delta_pl": odmr_dip if self.mode == "odmr" else None,
            "transitions": all_lines,
        }

    def field_swept_spectrum(
        self,
        freq_MHz: float,
        fields_T: Sequence[float] | np.ndarray,
        *,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        powder_orientations: int = 0,
        fwhm_T: float = 0.01,
        population_mode: str | None = None,
        temperature_K: float = 4.2,
        p1_over_T1: float | None = None,
    ) -> Dict[str, Any]:
        """
        Simulates a field-swept CW-`ESR` or field-swept `NMR` spectrum at fixed irradiation
        frequency `freq_MHz` across `fields_T` (solving exact level-crossing roots
        `E_b(B) - E_a(B) = freq_MHz` via bracketed interpolation + secant refinement).
        """
        target_f = float(freq_MHz)
        if target_f <= 0.0:
            raise ValueError(f"Excitation frequency freq_MHz must be positive, got {target_f}")
        b_grid = np.asarray(fields_T, dtype=np.float64).reshape(-1)
        if b_grid.size < 2:
            raise ValueError("fields_T must contain at least 2 field points.")

        spec = np.zeros_like(b_grid, dtype=np.float64)
        hwhm_b = 0.5 * max(1.0e-9, float(fwhm_T))
        bi_vec = np.asarray(b_int_T, dtype=np.float64).reshape(3)

        if powder_orientations and int(powder_orientations) > 1:
            dirs, wts = fibonacci_sphere_directions(int(powder_orientations))
        else:
            d_raw = np.asarray(direction, dtype=np.float64).reshape(3)
            dn = float(np.linalg.norm(d_raw))
            if dn <= 1.0e-15:
                raise ValueError("Field direction vector must be non-zero.")
            dirs = (d_raw / dn)[None, :]
            wts = np.array([1.0], dtype=np.float64)

        # Coarse root-bracketing grid across [min(b_grid), max(b_grid)]
        b_min, b_max = float(np.min(b_grid)), float(np.max(b_grid))
        n_coarse = min(80, max(24, b_grid.size // 4))
        b_coarse = np.linspace(b_min, b_max, n_coarse)

        resonances: List[Dict[str, float]] = []
        for u_dir, wt in zip(dirs, wts):
            e_coarse = np.array(
                [
                    np.linalg.eigvalsh(self.hamiltonian_MHz(b_ext_T=b_c * u_dir, b_int_T=bi_vec))
                    for b_c in b_coarse
                ],
                dtype=np.float64,
            )  # shape (n_coarse, dim)

            for a in range(self.dim):
                for b in range(a + 1, self.dim):
                    df_c = e_coarse[:, b] - e_coarse[:, a] - target_f
                    # Locate sign changes using half-open [a, b) intervals to avoid double-counting roots on grid nodes,
                    # while keeping the right endpoint of the final interval.
                    n_seg = df_c.size - 1
                    is_last = np.zeros(n_seg, dtype=bool)
                    if n_seg > 0:
                        is_last[-1] = True
                    cross_mask = (df_c[:-1] * df_c[1:] < 0.0) | (df_c[:-1] == 0.0) | (is_last & (df_c[1:] == 0.0))
                    crossings = np.flatnonzero(cross_mask)
                    for idx_c in crossings:
                        bl, br = float(b_coarse[idx_c]), float(b_coarse[idx_c + 1])
                        fl, fr = float(df_c[idx_c]), float(df_c[idx_c + 1])
                        if abs(fl - fr) < 1.0e-15:
                            b_res = 0.5 * (bl + br)
                        else:
                            b_res = bl - fl * (br - bl) / (fr - fl)
                        # 3-step bracketed secant/bisection polish
                        for _ in range(4):
                            w_mid = np.linalg.eigvalsh(
                                self.hamiltonian_MHz(b_ext_T=b_res * u_dir, b_int_T=bi_vec)
                            )
                            fm = float(w_mid[b] - w_mid[a] - target_f)
                            if abs(fm) < 1.0e-6 * target_f:
                                break
                            if fl * fm <= 0.0:
                                br, fr = b_res, fm
                            else:
                                bl, fl = b_res, fm
                            b_res = (
                                0.5 * (bl + br)
                                if abs(fr - fl) < 1.0e-15
                                else (bl - fl * (br - bl) / (fr - fl))
                            )

                        # Evaluate intensity and field-sweep Jacobian |d(df)/dB|^-1 at b_res
                        db_j = max(1.0e-5, 1.0e-4 * max(1.0, abs(b_res)))
                        wp = np.linalg.eigvalsh(
                            self.hamiltonian_MHz(b_ext_T=(b_res + db_j) * u_dir, b_int_T=bi_vec)
                        )
                        wm = np.linalg.eigvalsh(
                            self.hamiltonian_MHz(b_ext_T=(b_res - db_j) * u_dir, b_int_T=bi_vec)
                        )
                        slope = abs(float((wp[b] - wp[a]) - (wm[b] - wm[a])) / (2.0 * db_j))
                        if slope <= 1.0e-9:
                            continue

                        tr_list = self.transitions(
                            b_ext_T=b_res * u_dir,
                            b_int_T=bi_vec,
                            population_mode=population_mode,
                            temperature_K=temperature_K,
                        )
                        # Match transition (a, b)
                        amp_ab = 0.0
                        for tr in tr_list:
                            if int(tr["level_low"]) == a and int(tr["level_high"]) == b:
                                amp_ab = tr["intensity"]
                                break
                        if amp_ab <= 1.0e-15:
                            continue

                        sat_factor = 1.0
                        if p1_over_T1 is not None and float(p1_over_T1) > 0.0:
                            rel_ab = self.spin_lattice_relaxation_modes(
                                b_ext_T=b_res * u_dir,
                                b_int_T=bi_vec,
                                level_low=a,
                                level_high=b,
                            )
                            rem = sum(
                                float(m["weight"]) * math.exp(-float(m["rate_multiplier"]) * float(p1_over_T1))
                                for m in rel_ab["modes"]
                            )
                            sat_factor = max(0.0, 1.0 - rem)

                        eff_weight = wt * amp_ab * sat_factor / slope
                        if dirs.shape[0] == 1:
                            resonances.append(
                                {
                                    "field_T": b_res,
                                    "level_low": float(a),
                                    "level_high": float(b),
                                    "intensity": eff_weight,
                                    "df_dB_MHz_per_T": slope,
                                }
                            )
                        db_arr = b_grid - b_res
                        spec += eff_weight * ((hwhm_b / math.pi) / (db_arr * db_arr + hwhm_b * hwhm_b))

        return {
            "freq_MHz": target_f,
            "freq_GHz": target_f * 1.0e-3,
            "fields_T": b_grid,
            "intensity": spec,
            "resonances": resonances,
        }

    def rotation_pattern(
        self,
        angles_deg: Sequence[float] | np.ndarray,
        *,
        rotation_axis: Sequence[float] = (0.0, 0.0, 1.0),
        b_ext_T: float | Sequence[float] = 1.0,
        initial_direction: Sequence[float] | None = None,
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        rotate: str = "field",
        population_mode: str | None = None,
        temperature_K: float = 4.2,
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
    ) -> Dict[str, Any]:
        """
        Computes single-crystal angular rotation resonance frequencies and intensities across
        `angles_deg` around `rotation_axis` by repeatedly calling `self.transitions(...)`:
          - `rotate='field'` (default): rotates the external field `B(theta) = R_axis(+theta) B_0`
            in the crystal frame.
          - `rotate='crystal'`: rotates the crystal by `+theta` around `rotation_axis` in a fixed
            lab field `B_0`, equivalent to `B_cryst(theta) = R_axis(-theta) B_0` (and rotating a
            lab-fixed `coil_direction` by `R_axis(-theta)`).
        """
        ang_arr = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
        ax = np.asarray(rotation_axis, dtype=np.float64).reshape(3)
        ax_norm = float(np.linalg.norm(ax))
        if ax_norm <= 1.0e-15:
            raise ValueError("rotation_axis must be non-zero.")
        n_hat = ax / ax_norm

        rot_mode = str(rotate).strip().lower()
        if rot_mode not in ("field", "crystal"):
            raise ValueError(f"rotate must be 'field' or 'crystal', got {rotate!r}.")

        if isinstance(b_ext_T, (int, float)):
            b_mag = float(b_ext_T)
            if initial_direction is not None:
                d0 = np.asarray(initial_direction, dtype=np.float64).reshape(3)
                d0_norm = float(np.linalg.norm(d0))
                if d0_norm <= 1.0e-15:
                    raise ValueError("initial_direction must be non-zero.")
                u0 = d0 / d0_norm
            else:
                # Choose deterministic unit vector perpendicular to n_hat (e.g. +x when n_hat = +z)
                if abs(n_hat[2]) > 0.999999:
                    u0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    ref = np.array([0.0, 0.0, 1.0]) if abs(n_hat[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
                    u0 = np.cross(ref, n_hat)
                    u0 /= float(np.linalg.norm(u0))
            b0_vec = b_mag * u0
        else:
            b0_vec = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
            if initial_direction is not None:
                b_mag = float(np.linalg.norm(b0_vec))
                d0 = np.asarray(initial_direction, dtype=np.float64).reshape(3)
                d0_norm = float(np.linalg.norm(d0))
                if d0_norm <= 1.0e-15:
                    raise ValueError("initial_direction must be non-zero.")
                b0_vec = b_mag * (d0 / d0_norm)

        coil0 = (
            np.asarray(coil_direction, dtype=np.float64).reshape(3)
            if coil_direction is not None
            else None
        )
        sign_rot = 1.0 if rot_mode == "field" else -1.0

        field_vecs = np.zeros((ang_arr.size, 3), dtype=np.float64)
        transitions_per_angle: List[List[Dict[str, float]]] = []
        branch_keys_seen: set[Tuple[int, int]] = set()

        for i_ang, deg_val in enumerate(ang_arr):
            r_mat = _rodrigues_rotation_so3(n_hat, sign_rot * math.radians(float(deg_val)))
            b_cur = r_mat @ b0_vec
            field_vecs[i_ang] = b_cur
            c_cur = (r_mat @ coil0) if (coil0 is not None and rot_mode == "crystal") else coil0
            trs = self.transitions(
                b_ext_T=b_cur,
                b_int_T=b_int_T,
                population_mode=population_mode,
                temperature_K=temperature_K,
                coil_direction=c_cur,
                min_freq_MHz=min_freq_MHz,
            )
            transitions_per_angle.append(trs)
            for tr in trs:
                branch_keys_seen.add((int(tr["level_low"]), int(tr["level_high"])))

        sorted_branches = sorted(branch_keys_seen)
        n_br = len(sorted_branches)
        br_index = {bk: j for j, bk in enumerate(sorted_branches)}
        freq_mat = np.full((ang_arr.size, n_br), np.nan, dtype=np.float64)
        intens_mat = np.zeros((ang_arr.size, n_br), dtype=np.float64)
        msq_mat = np.zeros((ang_arr.size, n_br), dtype=np.float64)
        contrast_mat = np.zeros((ang_arr.size, n_br), dtype=np.float64)

        for i_ang, trs in enumerate(transitions_per_angle):
            for tr in trs:
                j_b = br_index[(int(tr["level_low"]), int(tr["level_high"]))]
                freq_mat[i_ang, j_b] = tr["freq_MHz"]
                intens_mat[i_ang, j_b] = tr["intensity"]
                msq_mat[i_ang, j_b] = tr["matrix_element_sq"]
                contrast_mat[i_ang, j_b] = tr["odmr_pl_contrast"]

        branches_dict: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
        for j_b, bk in enumerate(sorted_branches):
            branches_dict[bk] = {
                "freq_MHz": freq_mat[:, j_b].copy(),
                "intensity": intens_mat[:, j_b].copy(),
                "matrix_element_sq": msq_mat[:, j_b].copy(),
                "odmr_pl_contrast": contrast_mat[:, j_b].copy(),
            }

        return {
            "angles_deg": ang_arr,
            "rotation_axis_unit": n_hat,
            "rotate_mode": rot_mode,
            "initial_b_ext_T": b0_vec,
            "field_vectors_T": field_vecs,
            "branch_pairs": sorted_branches,
            "branch_frequencies_MHz": freq_mat,
            "branch_intensities": intens_mat,
            "branches": branches_dict,
            "transitions_per_angle": transitions_per_angle,
        }

    def spin_lattice_relaxation_modes(
        self,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        level_low: int | None = None,
        level_high: int | None = None,
        target_freq_MHz: float | None = None,
        degeneracy_tol_MHz: float = 0.02,
    ) -> Dict[str, Any]:
        """
        Solves the exact magnetic-dipole Redfield master equation `dp / dt = Gamma p` in the
        eigenbasis of `H(B_ext, B_int)` under the standard NMR/NQR normalization `1 / T_1 == 2 W`
        (transverse magnetic transition probabilities `R_{ab} = W (|<a|S_+|b>|^2 + |<a|S_-|b>|^2)`
        along the field quantization axis in high field, or isotropic `(2/3)`-scaled 3-axis average
        in zero-field NQR, automatically grouping Kramers-degenerate NQR doublets!):

            [M(inf) - M(t)] / M(inf) = sum_m weight_m * exp(-rate_multiplier_m * t / T_1),
            sum_m weight_m == 1.0.
        """
        h_mat = self.hamiltonian_MHz(b_ext_T=b_ext_T, b_int_T=b_int_T)
        w, v = np.linalg.eigh(h_mat)

        btot = np.asarray(b_ext_T, dtype=np.float64).reshape(3) + np.asarray(
            b_int_T, dtype=np.float64
        ).reshape(3)
        bn = float(np.linalg.norm(btot))

        # Construct SO(3)-invariant isotropic magnetic-dipole transition rate matrix
        # R_{ab} / (1/T_1) = sum_{alpha=x,y,z} |<a|S_alpha|b>|^2 (with diagonal zeroed).
        # In high-field Zeeman NMR, the longitudinal component (b_hat . S) is diagonal in the
        # eigenbasis so off-diagonal elements automatically reduce to the two transverse components,
        # while avoiding any unphysical branch discontinuity at small transverse fields in NQR.
        r_mat = (
            np.abs(v.conj().T @ self.S0_ops[0] @ v) ** 2
            + np.abs(v.conj().T @ self.S0_ops[1] @ v) ** 2
            + np.abs(v.conj().T @ self.S0_ops[2] @ v) ** 2
        )

        np.fill_diagonal(r_mat, 0.0)
        # Master-equation generator in units of (1 / T_1): dp / dt = G p, G_{ab} = R_{ab} (a != b), G_{aa} = -sum_{b!=a} R_{ab}
        g_gen = r_mat - np.diag(np.sum(r_mat, axis=1))
        g_gen = 0.5 * (g_gen + g_gen.T)

        # Group degenerate energy levels (e.g. zero-field Kramers NQR doublets) around the saturated transition
        if target_freq_MHz is not None:
            best_pair = (0, self.dim - 1)
            best_df_err = float("inf")
            for a in range(self.dim):
                for b in range(a + 1, self.dim):
                    df = float(w[b] - w[a])
                    if r_mat[a, b] > 1.0e-8 and abs(df - float(target_freq_MHz)) < best_df_err:
                        best_df_err = abs(df - float(target_freq_MHz))
                        best_pair = (a, b)
            low_i, high_i = best_pair
        elif level_low is not None and level_high is not None:
            low_i, high_i = int(level_low), int(level_high)
        else:
            # Default: central transition for half-integer spin in field, or lowest nonzero transition
            mid = self.dim // 2
            low_i, high_i = max(0, mid - 1), min(self.dim - 1, mid)
            if abs(float(w[high_i] - w[low_i])) <= float(degeneracy_tol_MHz) and self.dim >= 3:
                # Zero-field NQR: pick first transition across ground doublet -> first excited doublet
                for b in range(1, self.dim):
                    if float(w[b] - w[0]) > float(degeneracy_tol_MHz):
                        low_i, high_i = 0, b
                        break

        low_group = [i for i in range(self.dim) if abs(float(w[i] - w[low_i])) <= float(degeneracy_tol_MHz)]
        high_group = [i for i in range(self.dim) if abs(float(w[i] - w[high_i])) <= float(degeneracy_tol_MHz)]

        # Symmetric initial population deviation vector delta_p(0) & detection vector d_obs:
        dp0 = np.zeros(self.dim, dtype=np.float64)
        for i in high_group:
            dp0[i] = 1.0 / float(len(high_group))
        for i in low_group:
            dp0[i] = -1.0 / float(len(low_group))

        # Diagonalize symmetric G_gen: eigenvalues lam <= 0 => decay multipliers gamma_m = -lam_m >= 0
        lam, u_modes = np.linalg.eigh(g_gen)
        rates = np.maximum(0.0, -lam)
        proj_weights = (u_modes.T @ dp0) ** 2
        norm_w = float(np.sum(proj_weights))
        if norm_w > 1.0e-15:
            proj_weights = proj_weights / norm_w

        # Merge degenerate rate multipliers within 1e-6
        order = np.argsort(rates)
        merged: List[Tuple[float, float]] = []
        for idx_m in order:
            rt = float(rates[idx_m])
            wt = float(proj_weights[idx_m])
            if wt <= 1.0e-7 or rt <= 1.0e-8:
                continue
            if merged and abs(rt - merged[-1][0]) <= 1.0e-5 * max(1.0, rt):
                w_sum = merged[-1][1] + wt
                r_avg = (merged[-1][0] * merged[-1][1] + rt * wt) / w_sum
                merged[-1] = (r_avg, w_sum)
            else:
                merged.append((rt, wt))

        tot_merged = sum(wt for _, wt in merged)
        if tot_merged > 1.0e-12:
            merged = [(rt, wt / tot_merged) for rt, wt in merged]

        return {
            "transition_freq_MHz": float(w[high_i] - w[low_i]),
            "low_levels": low_group,
            "high_levels": high_group,
            "modes": [{"rate_multiplier": float(r), "weight": float(wt)} for r, wt in merged],
        }


# ============================================================================
# 4. High-Level Physical Probes (`NMRProbe`, `ESRProbe`, `ODMRProbe`) & 1/T_1
# ============================================================================


# Exact SI constants for quantitative Moriya NMR 1/T_1 & NV/V_B^- magnetostatic stray-field relaxometry (F17)
_MU0_SI: float = 4.0e-7 * math.pi  # T * m / A
_MU_B_SI: float = 9.2740100783e-24  # J / T = A * m^2
_HBAR_SI: float = 1.054571817e-34  # J * s
_MEV_SI_J: float = 1.602176634e-22  # J / meV
_HBAR_MEV_S_SI: float = _HBAR_SI / _MEV_SI_J  # 6.582119569e-13 meV * s


def _normalize_sqw_3x3_per_q(sqw_in: Any, n_q: int) -> Tuple[np.ndarray, bool]:
    """
    Normalizes scalar `(n_q,)` or tensor `(3, 3, n_q)` / `(n_q, 3, 3)` dynamical structure factors
    into complex128 shape `(n_q, 3, 3)`. Returns `(sqw_q33, was_scalar)`.

    With three wave vectors both tensor shapes are `(3, 3, 3)`. S_ab(q, w) is Hermitian in a and b, which only the right reading shows (an
    array that is Hermitian in both readings is the same in both).
    """
    arr = np.asarray(sqw_in)
    if arr.ndim == 1:
        v = np.asarray(arr, dtype=np.float64).reshape(n_q)
        eye3 = np.eye(3, dtype=np.complex128)
        # Note: if scalar sqw is total trace S_xx + S_yy + S_zz, isotropic per-component is (1/3) S_tot;
        # callers passing per-component isotropic S0 use scalar_is_trace=False (handled by caller scaling).
        return v[:, None, None] * eye3[None, :, :], True
    if arr.ndim == 3:
        readings = [
            np.asarray(x, dtype=np.complex128)
            for x, shape in ((arr, (n_q, 3, 3)), (np.moveaxis(arr, -1, 0), (3, 3, n_q)))
            if arr.shape == shape
        ]  # fmt: skip
        if readings:
            return min(readings, key=lambda x: float(np.max(np.abs(x - np.swapaxes(x.conj(), 1, 2)), initial=0.0))), False
    raise ValueError(f"Expected sqw shape ({n_q},), ({n_q}, 3, 3), or (3, 3, {n_q}), got {arr.shape}.")


def moriya_t1_form_factor_rate(
    q_vectors: np.ndarray,
    sqw_low_freq: np.ndarray,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], np.ndarray | float]],
    *,
    gamma_MHz_per_T: float = 1.0,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    sqw_is_magnetic_moment_meV_inv: bool = True,
    sample_g_factor: float = 2.0,
) -> Dict[str, Any]:
    """
    Evaluates the q-space hyperfine form-factor-filtered Moriya `1 / T_1` relaxation sum, supporting
    both scalar `S(q, omega_0)` `(N_q,)` and full `3 x 3` tensor `S_{ab}(q, omega_0)` (`(3, 3, N_q)` or
    `(N_q, 3, 3)`):
        `A(q) = sum_j A_j exp(+i q . delta_j)`  [in `T / mu_B`],
        `1 / T_1 = (gamma_n^2 * hbar / 2) * (1 / N_q) sum_q Tr[ P_perp A(q) S(q, omega_0) A(q)^dag ]`
    where `P_perp = I_3 - b_hat b_hat^T` projects onto fluctuations perpendicular to `field_direction`.

    `S(q)` is a mean over the sites. For bonds to several sites the sum is the rate of a nucleus only in a lattice with one site in its unit cell.
    """
    qs = np.asarray(q_vectors, dtype=np.float64)
    if qs.ndim == 1:
        qs = qs[:, None]
    n_q, spatial_dim = qs.shape

    b_vec = np.asarray(field_direction, dtype=np.float64).reshape(3)
    b_hat = b_vec / max(float(np.linalg.norm(b_vec)), 1.0e-15)
    p_perp = np.eye(3, dtype=np.float64) - np.outer(b_hat, b_hat)

    a_q = np.zeros((n_q, 3, 3), dtype=np.complex128)
    for delta_raw, a_raw in hyperfine_bonds:
        d_vec = np.asarray(delta_raw, dtype=np.float64).reshape(-1)
        if d_vec.size != spatial_dim:
            raise ValueError(
                f"Hyperfine bond displacement dim {d_vec.size} != q_vectors dim {spatial_dim}"
            )
        if isinstance(a_raw, (int, float)):
            a_mat = float(a_raw) * np.eye(3, dtype=np.float64)
        else:
            arr = np.asarray(a_raw, dtype=np.float64)
            a_mat = np.diag(arr) if arr.shape == (3,) else arr.reshape(3, 3)
        phase = np.exp(+1j * (qs @ d_vec))
        a_q += phase[:, None, None] * a_mat[None, :, :]

    aa_dag = np.einsum("qab,qcb->qac", a_q, a_q.conj())
    f_perp = np.real(np.einsum("ab,qba->q", p_perp, aa_dag))

    sqw_q33, was_scalar = _normalize_sqw_3x3_per_q(sqw_low_freq, n_q)
    gam_rad_per_us_T = 2.0 * math.pi * float(gamma_MHz_per_T)
    gam_rad_per_s_T = gam_rad_per_us_T * 1.0e6

    if was_scalar:
        sqw_1d = np.asarray(sqw_low_freq, dtype=np.float64).reshape(n_q)
        rate_index = (gam_rad_per_us_T ** 2) * float(np.mean(f_perp * sqw_1d))
        # Isotropic per-component S_{aa} = (1/3) S_tot when scalar is total trace
        asa_q = f_perp * (sqw_1d / 3.0)
    else:
        # Full 3x3 contraction: Re Tr[ P_perp @ A(q) @ S(q, w0) @ A(q)^dag ]
        as_q = np.einsum("qab,qbc->qac", a_q, sqw_q33)
        asa_mat = np.einsum("qac,qdc->qad", as_q, a_q.conj())
        asa_q = np.maximum(0.0, np.real(np.einsum("ad,qda->q", p_perp, asa_mat)))
        rate_index = (gam_rad_per_us_T ** 2) * float(np.mean(asa_q))

    g_mult = 1.0 if sqw_is_magnetic_moment_meV_inv else (float(sample_g_factor) ** 2)
    nmr_inv_t1_s_inv = 0.5 * (gam_rad_per_s_T ** 2) * _HBAR_MEV_S_SI * g_mult * float(np.mean(asa_q))
    return {
        "form_factor_perp": f_perp,
        "form_factor_matrix": np.einsum("qba,bc,qcd->qad", a_q.conj(), p_perp, a_q),  # A(q)^dag P_perp A(q)
        "mean_form_factor_perp": float(np.mean(f_perp)),
        "filtered_relaxation_rate": rate_index,
        "nmr_inv_t1_s_inv": nmr_inv_t1_s_inv,
        "nmr_T1_s": (1.0 / nmr_inv_t1_s_inv) if nmr_inv_t1_s_inv > 1.0e-30 else float("inf"),
    }


def _collapse_qz_duplicates(
    qs_2d: np.ndarray,
    *arrays: np.ndarray | None,
    tol: float = 1.0e-9,
) -> Tuple[np.ndarray, List[np.ndarray | None]]:
    """
    Groups points sharing the same in-plane `(q_x, q_y)` (e.g. stacked `q_z` slices)
    and averages any accompanying per-q arrays over `q_z` so `q_z` multiplicity never
    double-counts the 2D stray-field integral (V16-247).
    """
    n_q = int(qs_2d.shape[0])
    if n_q <= 1:
        return qs_2d, list(arrays)
    scale = 1.0 / max(1.0e-12, float(tol))
    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(n_q):
        key = (int(round(float(qs_2d[idx, 0]) * scale)), int(round(float(qs_2d[idx, 1]) * scale)))
        groups.setdefault(key, []).append(idx)
    if len(groups) == n_q:
        return qs_2d, list(arrays)
    idx_lists = list(groups.values())
    n_u = len(idx_lists)
    qs_out = np.zeros((n_u, 2), dtype=np.float64)
    for g_i, idxs in enumerate(idx_lists):
        qs_out[g_i] = np.mean(qs_2d[idxs], axis=0)
    arrs_out: List[np.ndarray | None] = []
    for arr in arrays:
        if arr is None:
            arrs_out.append(None)
        else:
            a_np = np.asarray(arr)
            out_a = np.zeros((n_u,) + a_np.shape[1:], dtype=a_np.dtype)
            for g_i, idxs in enumerate(idx_lists):
                out_a[g_i] = np.mean(a_np[idxs], axis=0)
            arrs_out.append(out_a)
    return qs_out, arrs_out


def _infer_2d_lattice_basis(qs_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float] | None:
    """
    Infers the primitive 2D reciprocal mesh basis `(v1, v2)` and cell area `|v1 x v2|` from an
    arbitrary uniform 2D Bravais mesh (rectangular, triangular/hexagonal, oblique, or disk-windowed).
    Returns `None` if fewer than 4 points or points are collinear (1D).
    Raises `ValueError` if a 2D point cloud is non-uniform (e.g. logarithmic or polar mesh, V16-248).
    """
    n_q = int(qs_2d.shape[0])
    if n_q < 4:
        return None
    # Pick the mesh point closest to the centroid so we are in the interior of any disk/window
    centroid = np.mean(qs_2d, axis=0)
    c_idx = int(np.argmin(np.linalg.norm(qs_2d - centroid[None, :], axis=1)))
    diffs = qs_2d - qs_2d[c_idx : c_idx + 1]
    dists = np.linalg.norm(diffs, axis=1)
    order = np.argsort(dists)
    v1: np.ndarray | None = None
    d1 = 0.0
    for idx in order:
        if dists[idx] > 1.0e-11:
            v1 = diffs[idx]
            d1 = float(dists[idx])
            break
    if v1 is None or d1 <= 1.0e-11:
        return None
    v2: np.ndarray | None = None
    area = 0.0
    for idx in order:
        d_i = float(dists[idx])
        if d_i <= 1.0e-11:
            continue
        cand = diffs[idx]
        cross = abs(float(v1[0] * cand[1] - v1[1] * cand[0]))
        if cross > 0.1 * d1 * d_i:
            v2 = cand
            area = cross
            break
    if v2 is None or area <= 1.0e-22:
        return None
    # Refine (v1, v2, q0_off) by linear least squares over all points so rounding of 3-5 decimals in
    # text/table q-meshes does not accumulate linearly with distance from the centroid (X7-7),
    # while still refusing truly non-uniform logarithmic or polar meshes (V16-248).
    v_mat = np.vstack([v1, v2])
    q0_off = np.zeros(2, dtype=np.float64)
    for _ in range(2):
        coords = (diffs - q0_off[None, :]) @ np.linalg.inv(v_mat)
        n_int = np.round(coords)
        design = np.column_stack([n_int, np.ones(n_q, dtype=np.float64)])
        sol_ls, _, rank_ls, _ = np.linalg.lstsq(design, diffs, rcond=None)
        if rank_ls < 3:
            break
        v_cand = sol_ls[:2, :]
        area_cand = abs(float(v_cand[0, 0] * v_cand[1, 1] - v_cand[0, 1] * v_cand[1, 0]))
        if area_cand <= 1.0e-22:
            break
        v_mat = v_cand
        q0_off = sol_ls[2, :]
    v1_fit = v_mat[0].copy()
    v2_fit = v_mat[1].copy()
    area_fit = abs(float(v1_fit[0] * v2_fit[1] - v1_fit[1] * v2_fit[0]))
    coords_fit = (diffs - q0_off[None, :]) @ np.linalg.inv(v_mat)
    max_frac_err = float(np.max(np.abs(coords_fit - np.round(coords_fit))))
    if max_frac_err > 2.5e-2:
        raise ValueError(
            f"Non-uniform 2D wavevector mesh detected (max integer-lattice residual = {max_frac_err:.3f}); "
            "pass explicit dq_area_inv_angstrom2 or use a uniform 2D Bravais q-mesh."
        )
    return v1_fit, v2_fit, area_fit


def _infer_2d_q_cell_area(qs_2d: np.ndarray, site_area_angstrom2: float) -> float:
    """
    Infers the 2D reciprocal-space area element `Delta^2 q` [`Angstrom^-2`] per wavevector sample:
      - Uses the primitive 2D mesh basis `(v1, v2)` area `|v1 x v2|` for any regular 2D grid
        (rectangular, triangular/hexagonal, oblique, or circular/windowed subsets).
      - Falls back to full-Brillouin-zone uniform weight `(2*pi)^2 / (N_q * site_area_angstrom2)`
        only when points are collinear (1D) or fewer than 4 samples.
    """
    n_q = qs_2d.shape[0]
    basis = _infer_2d_lattice_basis(qs_2d)
    if basis is not None:
        return float(basis[2])
    return (4.0 * math.pi * math.pi) / max(1.0e-12, float(n_q) * float(site_area_angstrom2))


def _resolve_sqw_frequency_factor(sqw_frequency_convention: str) -> Tuple[str, float]:
    """Resolves `S(q, omega)` frequency integration convention to its `fourier_2pi` multiplier."""
    key = str(sqw_frequency_convention).strip().lower()
    if key == "fourier_2pi":
        return key, 1.0
    if key == "unit_area":
        return key, 2.0 * math.pi
    raise ValueError(
        f"Unsupported sqw_frequency_convention {sqw_frequency_convention!r}; "
        "expected 'fourier_2pi' (int dw/(2 pi) S = M0) or 'unit_area' (int dw S = M0)."
    )


def _validate_surface_side(surface_side: int) -> int:
    sz = int(surface_side)
    if sz not in (-1, 1):
        raise ValueError(f"surface_side must be +1 (upper +z) or -1 (lower -z), got {surface_side!r}.")
    return sz


def _reciprocal_basis_2d(a1_2d: np.ndarray, a2_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes 2D reciprocal vectors `(b1, b2)` (`a_i . b_j = 2 pi delta_{ij}`) and positive cell area."""
    det = float(a1_2d[0] * a2_2d[1] - a1_2d[1] * a2_2d[0])
    area = abs(det)
    if not area > 1.0e-9 * math.hypot(*a1_2d) * math.hypot(*a2_2d):
        raise ValueError("Degenerate 2D lattice vectors with near-zero cell area.")
    b1 = (2.0 * math.pi / det) * np.array([a2_2d[1], -a2_2d[0]], dtype=np.float64)
    b2 = (2.0 * math.pi / det) * np.array([-a1_2d[1], a1_2d[0]], dtype=np.float64)
    return b1, b2, area


def _pearl_screening_transmission(q_mag_m: np.ndarray, pearl_lambda_angstrom: float | None) -> np.ndarray:
    """
    Thin-film static Maxwell-London Pearl screening transmission factor:
        `f_Pearl(Q) = Q / (Q + 1 / Lambda_Pearl)`
    where `Lambda_Pearl = 2 lambda_L^2 / d`. Returns ones when `pearl_lambda_angstrom` is `None` or `+inf`.
    """
    if pearl_lambda_angstrom is None:
        return np.ones_like(q_mag_m, dtype=np.float64)
    lp_A = float(pearl_lambda_angstrom)
    if math.isnan(lp_A) or lp_A <= 0.0:
        raise ValueError(f"pearl_lambda_angstrom must be positive, +inf, or None, got {pearl_lambda_angstrom!r}.")
    if math.isinf(lp_A):
        return np.ones_like(q_mag_m, dtype=np.float64)
    lp_m = lp_A * 1.0e-10
    return q_mag_m / (q_mag_m + 1.0 / lp_m)


def _above_zero(value: Any, name: str) -> float:
    number = float(value)
    if not 0.0 < number < math.inf:
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return number


def _across(direction: Sequence[float], name: str) -> np.ndarray:
    """The projector on the plane across a direction."""
    along = np.asarray(direction, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(along))
    if not 0.0 < length < math.inf:
        raise ValueError(f"{name} must be a direction, got {tuple(along.tolist())}.")
    return np.eye(3) - np.outer(along, along) / length**2


def nv_stray_field_t1_rate(
    q_vectors_inv_angstrom: np.ndarray,
    sqw_at_nv_freq: np.ndarray,
    standoff_distance_angstrom: float,
    *,
    nv_axis: Sequence[float] = (0.0, 0.0, 1.0),
    sensor_g_factor: float = 2.0028,
    sample_g_factor: float = 2.0,
    sqw_is_magnetic_moment_meV_inv: bool = True,
    scalar_sqw_is_trace: bool = True,
    sqw_frequency_convention: str = "fourier_2pi",
    site_area_angstrom2: float = 10.0,
    dq_area_inv_angstrom2: float | None = None,
    surface_side: int = +1,
) -> Dict[str, Any]:
    r"""
    Evaluates the quantitative orientation- and `q`-dependent magnetostatic stray-field spin-lattice
    relaxation rate `1 / T_1` [`s^-1` and `us^-1`] of a nanoscale `NV^-` / `V_B^-` spin sensor at
    standoff height `d` [in `Angstrom`] above (`surface_side=+1`) or below (`surface_side=-1`) a 2D
    magnetic layer (`F17`):

    - **Exact `3 x 3` Evanescent Dipolar Kernel**:
        `D_{\alpha\beta}(q_\parallel, d) = (\mu_0 / 2) |q_\parallel| e^{-|q_\parallel| d} w_\alpha(\hat{q}_\parallel) w_\beta(\hat{q}_\parallel)`,
        `w(\hat{q}_\parallel) = (-i s_z \hat{q}_x, -i s_z \hat{q}_y, 1)`  (`D_{ab}(0, d) = 0`),
    - **Frequency Normalization (`sqw_frequency_convention`)**:
        * `"fourier_2pi"` (default): `\int (d\omega / 2\pi) S(\omega) = M_0` (matches `single_ion_cef_lehmann_response`, `thermo_dynamics`, `multiplet_lattice`).
        * `"unit_area"`: `\int d\omega\, S(\omega) = M_0` (matches `LinearSpinWaveModel.solve_spectrum`; automatically multiplied by `2\pi`).
    - **Transverse Sensor Contraction**:
        `S_{B_\perp}(\omega_s, d) = \int \frac{d^2 q}{(2\pi)^2} \mathrm{Tr}[ P_\perp(\hat{n}_s) D(q, d) S_{\mathrm{2D}}(q, \omega_s) D(q, d)^\dagger ]`,
        `1 / T_1(d) = \frac{1}{2} \gamma_e^2 S_{B_\perp}(\omega_s, d)`  [in `s^-1`],
      where `P_\perp(\hat{n}_s) = I_3 - \hat{n}_s \hat{n}_s^T` projects onto fluctuations perpendicular
      to `nv_axis`. For an uncorrelated 2D spin sheet (`S_{ab}(q, \omega_s) = S_0 \delta_{ab}`), this
      integral evaluates analytically to
        `1 / T_1(d) = \frac{3 \gamma_e^2 \mu_0^2 (3 - n_{s,z}^2)}{128 \pi d^4} S_{\mathrm{2D}, 0} \propto d^{-4}`.
    """
    conv_key, freq_conv_factor = _resolve_sqw_frequency_factor(sqw_frequency_convention)
    sz = _validate_surface_side(surface_side)

    qs_raw = np.asarray(q_vectors_inv_angstrom, dtype=np.float64)
    if qs_raw.ndim == 1:
        qs_raw = qs_raw[:, None]
    n_q, q_dim = qs_raw.shape
    if q_dim == 1:
        qs_2d = np.column_stack([qs_raw[:, 0], np.zeros(n_q, dtype=np.float64)])
    else:
        qs_2d = qs_raw[:, :2]

    # Collapse identical in-plane (q_x, q_y) points across q_z slices (V16-247)
    if q_dim >= 3:
        sqw_tmp, was_sc_tmp = _normalize_sqw_3x3_per_q(sqw_at_nv_freq, n_q)
        qs_2d, [sqw_tmp_c] = _collapse_qz_duplicates(qs_2d, sqw_tmp)
        assert sqw_tmp_c is not None
        sqw_at_nv_freq = sqw_tmp_c[:, 0, 0].real if was_sc_tmp else sqw_tmp_c
        n_q = int(qs_2d.shape[0])

    d_A = _above_zero(standoff_distance_angstrom, "standoff_distance_angstrom")
    d_m = d_A * 1.0e-10

    p_perp = _across(nv_axis, "nv_axis")

    q_mag_A = np.linalg.norm(qs_2d, axis=1)
    q_hat_2d = np.zeros_like(qs_2d)
    nz_mask = q_mag_A > 1.0e-15
    q_hat_2d[nz_mask] = qs_2d[nz_mask] / q_mag_A[nz_mask, None]

    # Build w(q_hat) = (-i s_z q_hat_x, -i s_z q_hat_y, 1) for q != 0, and 0 at q == 0
    w_vec = np.zeros((n_q, 3), dtype=np.complex128)
    w_vec[nz_mask, 0] = -1.0j * float(sz) * q_hat_2d[nz_mask, 0]
    w_vec[nz_mask, 1] = -1.0j * float(sz) * q_hat_2d[nz_mask, 1]
    w_vec[nz_mask, 2] = 1.0 + 0.0j

    # Dimensionless shape kernel K_{ab}(q_hat) = w_a w_b (NOT w_b^*!), and physical SI D_{ab}(q, d) [T / A]
    q_mag_m = q_mag_A * 1.0e10
    exp_qd = np.exp(-q_mag_A * d_A)
    pref_D_SI = 0.5 * _MU0_SI * q_mag_m * exp_qd  # (n_q,) [T / A]
    d_kernel_SI = pref_D_SI[:, None, None] * np.einsum("qa,qb->qab", w_vec, w_vec)  # (n_q, 3, 3)

    sqw_q33, was_scalar = _normalize_sqw_3x3_per_q(sqw_at_nv_freq, n_q)
    if was_scalar and scalar_sqw_is_trace:
        sqw_q33 = sqw_q33 / 3.0

    # Collapse identical in-plane (q_x, q_y) points across q_z slices so q_z multiplicity never multiplies rates
    if q_dim >= 3:
        qs_2d, [sqw_q33_c] = _collapse_qz_duplicates(qs_2d, sqw_q33)
        assert sqw_q33_c is not None
        sqw_q33 = sqw_q33_c
        n_q = int(qs_2d.shape[0])
        q_mag_A = np.linalg.norm(qs_2d, axis=1)
        q_hat_2d = np.zeros_like(qs_2d)
        nz_mask = q_mag_A > 1.0e-15
        q_hat_2d[nz_mask] = qs_2d[nz_mask] / q_mag_A[nz_mask, None]
        w_vec = np.zeros((n_q, 3), dtype=np.complex128)
        w_vec[nz_mask, 0] = -1.0j * float(sz) * q_hat_2d[nz_mask, 0]
        w_vec[nz_mask, 1] = -1.0j * float(sz) * q_hat_2d[nz_mask, 1]
        w_vec[nz_mask, 2] = 1.0 + 0.0j
        q_mag_m = q_mag_A * 1.0e10
        exp_qd = np.exp(-q_mag_A * d_A)
        pref_D_SI = 0.5 * _MU0_SI * q_mag_m * exp_qd
        d_kernel_SI = pref_D_SI[:, None, None] * np.einsum("qa,qb->qab", w_vec, w_vec)

    # Per-q contraction: Re Tr[ P_perp @ D(q, d) @ S_code(q, w) @ D(q, d)^dag ]
    ds_q = np.einsum("qab,qbc->qac", d_kernel_SI, sqw_q33)
    dsd_q = np.einsum("qac,qdc->qad", ds_q, d_kernel_SI.conj())
    raw_trace_perp_q = np.real(np.einsum("ad,qda->q", p_perp, dsd_q))
    min_q_integrand_raw = float(np.min(raw_trace_perp_q)) if raw_trace_perp_q.size > 0 else 0.0
    trace_perp_q = np.maximum(0.0, raw_trace_perp_q)

    # Convert S_code [mu_eff^2 / meV] -> S_{m2D} [A^2 m^2 s] via freq_conv_factor * (mu_eff^2 * hbar_meV_s / A_site_m2)
    mu_eff_SI = _MU_B_SI if sqw_is_magnetic_moment_meV_inv else (float(sample_g_factor) * _MU_B_SI)
    a_site_m2 = _above_zero(site_area_angstrom2, "site_area_angstrom2") * 1.0e-20
    s2d_scale_SI = freq_conv_factor * (mu_eff_SI ** 2) * _HBAR_MEV_S_SI / a_site_m2

    dq_A2 = (
        _infer_2d_q_cell_area(qs_2d, site_area_angstrom2)
        if dq_area_inv_angstrom2 is None
        else _above_zero(dq_area_inv_angstrom2, "dq_area_inv_angstrom2")
    )
    dq_m2_over_4pi2 = (dq_A2 * 1.0e20) / (4.0 * math.pi * math.pi)

    # Stray-field transverse noise spectral density S_{B_perp}(omega_s, d) [T^2 / Hz = T^2 * s]
    sb_perp_T2_per_Hz = s2d_scale_SI * dq_m2_over_4pi2 * float(np.sum(trace_perp_q))
    gamma_sensor = float(sensor_g_factor) * _MU_B_SI / _HBAR_SI  # rad / (s * T)
    rate_per_s = 0.5 * (gamma_sensor ** 2) * sb_perp_T2_per_Hz
    rate_per_us = rate_per_s * 1.0e-6

    # Legacy dimensionless evanescent filter & rate index (preserved for backward compatibility)
    evan = (q_mag_A * q_mag_A) * np.exp(-2.0 * q_mag_A * d_A)
    # Dimensionless tensor filter weight per q (normalized by (0.5 * mu_0 * 1e10)^2)
    dimless_q_weight = trace_perp_q / ((0.5 * _MU0_SI * 1.0e10) ** 2)
    rate_idx = float(np.mean(dimless_q_weight))

    return {
        "q_magnitudes_inv_angstrom": q_mag_A,
        "evanescent_filter": evan,
        "nv_relaxation_rate_index": rate_idx,
        "rate_per_s": rate_per_s,
        "rate_per_us": rate_per_us,
        "T1_s": (1.0 / rate_per_s) if rate_per_s > 1.0e-30 else float("inf"),
        "T1_us": (1.0 / rate_per_us) if rate_per_us > 1.0e-30 else float("inf"),
        "stray_field_noise_T2_per_Hz": sb_perp_T2_per_Hz,
        "dq_area_inv_angstrom2": dq_A2,
        "dipolar_kernel_T_per_A": d_kernel_SI,
        "q_integrand_T2_per_A2_meV": trace_perp_q,
        "min_q_integrand_raw": min_q_integrand_raw,
        "sqw_frequency_convention": conv_key,
        "surface_side": sz,
    }


def evaluate_uncorrelated_2d_sheet_t1_rate(
    standoff_distance_angstrom: float | Sequence[float],
    *,
    s0_per_component_meV_inv: float = 0.25,
    nv_axis: Sequence[float] = (0.0, 0.0, 1.0),
    sensor_g_factor: float = 2.0028,
    sample_g_factor: float = 2.0,
    site_area_angstrom2: float = 10.0,
    n_q_axis: int = 121,
) -> Dict[str, Any]:
    r"""
    Evaluates `nv_stray_field_t1_rate` on a converged 2D Cartesian wavevector mesh `[-q_{\max}, +q_{\max}]^2`
    (`q_{\max} = 11 / d`) for an uncorrelated 2D spin sheet `S_{\alpha\beta}(q, \omega_s) = S_0 \delta_{\alpha\beta}`
    and compares directly against the closed-form analytical `d^{-4}` law (`F17` acceptance gate):
        `\Gamma_1^{\mathrm{exact}}(d) = \frac{3 \gamma_e^2 \mu_0^2 (3 - n_z^2)}{128 \pi d^4} \frac{(g_{\mathrm{sample}} \mu_B)^2 \hbar_{\mathrm{meV\cdot s}}}{A_{\mathrm{site}}} S_0`.
    """
    d_arr = np.atleast_1d(np.asarray(standoff_distance_angstrom, dtype=np.float64)).reshape(-1)
    n_hat = np.asarray(nv_axis, dtype=np.float64).reshape(3)
    n_hat /= max(1.0e-15, float(np.linalg.norm(n_hat)))

    gamma_sensor = float(sensor_g_factor) * _MU_B_SI / _HBAR_SI
    s2d_0 = ((float(sample_g_factor) * _MU_B_SI) ** 2) * _HBAR_MEV_S_SI * float(s0_per_component_meV_inv) / (
        float(site_area_angstrom2) * 1.0e-20
    )

    num_rates = np.zeros(d_arr.size, dtype=np.float64)
    exact_rates = np.zeros(d_arr.size, dtype=np.float64)
    nq = max(41, int(n_q_axis))

    for idx_d, d_A in enumerate(d_arr):
        q_lim = 11.0 / float(d_A)
        ax_1d = np.linspace(-q_lim, +q_lim, nq, dtype=np.float64)
        dq = float(ax_1d[1] - ax_1d[0])
        qx, qy = np.meshgrid(ax_1d, ax_1d, indexing="ij")
        q_grid = np.column_stack([qx.reshape(-1), qy.reshape(-1)])
        s_ten = np.broadcast_to(
            float(s0_per_component_meV_inv) * np.eye(3, dtype=np.float64),
            (q_grid.shape[0], 3, 3),
        )
        rt = nv_stray_field_t1_rate(
            q_grid,
            s_ten,
            float(d_A),
            nv_axis=n_hat,
            sensor_g_factor=sensor_g_factor,
            sample_g_factor=sample_g_factor,
            sqw_is_magnetic_moment_meV_inv=False,
            site_area_angstrom2=site_area_angstrom2,
            dq_area_inv_angstrom2=dq * dq,
        )
        num_rates[idx_d] = rt["rate_per_s"]
        d_m = float(d_A) * 1.0e-10
        exact_rates[idx_d] = (
            3.0 * (gamma_sensor ** 2) * (_MU0_SI ** 2) * (3.0 - float(n_hat[2] ** 2)) * s2d_0
            / (128.0 * math.pi * (d_m ** 4))
        )

    slope = float("nan")
    if d_arr.size >= 2:
        slope = float(np.polyfit(np.log(d_arr), np.log(np.maximum(1.0e-300, num_rates)), 1)[0])

    return {
        "standoff_distances_A": d_arr,
        "rates_per_s": num_rates,
        "analytical_rates_per_s": exact_rates,
        "max_relative_error": float(np.max(np.abs(num_rates - exact_rates) / np.maximum(1.0e-300, exact_rates))),
        "fitted_log_log_exponent": slope,
    }


def _noise_of_spin_waves(
    model: Any, spin_dirs: np.ndarray, waves: np.ndarray, weights: np.ndarray, frequency: float, sigma: float, temperature_K: float
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    The correlations `(q, 3, 3)` [mu_B^2 / meV per site] of the moments of spin waves at one frequency [meV], if each sublattice counts with its own
    weight `(q, sublattice)`, for lines of the width `sigma`. Also the energies `(q, mode)`, how many wave vectors are unstable (they do not count),
    and the largest error of a transformation. `LinearSpinWaveModel.solve_spectrum` does the same for one wave vector after the other.
    """
    from .units import KB_MEV_PER_K

    compiled, m = model._compile_local_bond_coefficients(spin_dirs), int(model.num_sublattices)
    signs = np.repeat([1.0, -1.0], m)
    matrices = np.zeros((len(waves), 2 * m, 2 * m), dtype=np.complex128)
    matrices[:, np.arange(2 * m), np.arange(2 * m)] = np.tile(compiled["diag_a"], 2)
    matrices[:, np.arange(m), m + np.arange(m)] = compiled["diag_b"]
    phases = np.exp(1.0j * (waves @ compiled["b_delta"].T))
    for k, (u, v) in enumerate(zip(compiled["b_u"], compiled["b_v"])):  # D(q) = [[A(q), B(q)], [B(q)^+, A(-q)^T]], the lower left part later
        there, back = phases[:, k], phases[:, k].conj()
        hop = compiled["hop_uv"][k]
        matrices[:, u, v] += hop * there
        matrices[:, v, u] += np.conj(hop) * back
        matrices[:, m + v, m + u] += hop * back
        matrices[:, m + u, m + v] += np.conj(hop) * there
        matrices[:, u, m + v] += compiled["pair_uv"][k] * there
        matrices[:, v, m + u] += compiled["pair_vu"][k] * back
    matrices[:, m:, :m] = np.swapaxes(matrices[:, :m, m:], 1, 2).conj()
    matrices = 0.5 * (matrices + np.swapaxes(matrices, 1, 2).conj())

    levels = np.linalg.eigvalsh(matrices)
    clear = levels[:, 0] > 1.0e-9 * np.maximum(1.0, levels[:, -1])
    plus, minus, usable = np.zeros((len(waves), m)), np.zeros((len(waves), m)), np.ones(len(waves), dtype=bool)
    modes, residual = np.zeros_like(matrices), 0.0
    if np.any(clear):  # the transformation of Colpa: D = K^+ K, K sigma_z K^+ = Q L Q^+, T = K^-1 Q |L|^(1/2)
        upper = np.swapaxes(np.linalg.cholesky(matrices[clear]), 1, 2).conj()
        energies, vectors = np.linalg.eigh((upper * signs) @ np.swapaxes(upper, 1, 2).conj())
        order = np.concatenate([np.arange(m, 2 * m), np.arange(m)[::-1]])  # the positive ones, then the negative ones
        energies, vectors = np.abs(energies[:, order]), vectors[:, :, order]
        modes[clear] = np.linalg.solve(upper, vectors * np.sqrt(energies)[:, None, :])
        plus[clear], minus[clear] = energies[:, :m], energies[:, m:]
        residual = float(np.max(np.abs((modes[clear] * signs) @ np.swapaxes(modes[clear], 1, 2).conj() - np.diag(signs))))
    for k in np.flatnonzero(~clear):  # modes without an energy, and unstable ones
        one = model.colpa_diagonalize(matrices[k])
        plus[k], minus[k], usable[k] = one["omega_plus_meV"], one["omega_minus_meV"], one["dynamically_stable"]
        if usable[k]:
            modes[k], residual = one["T_paraunitary"], max(residual, float(one["paraunitary_residual"]))

    noise = np.zeros((len(waves), 3, 3), dtype=np.complex128)
    up = np.sqrt(model.spin_lengths)[:, None] * np.einsum("uab,ub->ua", model.g_tensors, compiled["u_c"])
    down = np.sqrt(model.spin_lengths)[:, None] * np.einsum("uab,ub->ua", model.g_tensors, compiled["u_conj"])
    for energies, part, made in ((plus, slice(0, m), True), (minus, slice(m, None), False)):
        occupied = np.zeros_like(energies)
        if temperature_K > 0.0:
            occupied = np.where(energies > 1.0e-9, 1.0 / np.expm1(np.clip(energies / (KB_MEV_PER_K * temperature_K), 1.0e-300, 700.0)), 0.0)
        lines = (1.0 + occupied if made else occupied) * np.exp(-0.5 * ((frequency - energies if made else frequency + energies) / sigma) ** 2)
        moments = np.einsum("qu,quk,ua->qka", weights, modes[:, :m, part], up) + np.einsum("qu,quk,ua->qka", weights, modes[:, m:, part], down)
        noise += np.einsum("qk,qka,qkb->qab", lines * usable[:, None], moments, moments.conj())
    return noise / (2.0 * m * math.sqrt(2.0 * math.pi) * sigma), plus, int(np.sum(~usable)), residual


def evaluate_lswt_stray_field_t1_rate(
    lswt_model: Any,
    spin_dirs: np.ndarray,
    standoff_distance_angstrom: float,
    *,
    probe_omega_meV: float = 0.0,
    lattice_scale_angstrom: float = 1.0,
    temperature_K: float = 0.0,
    sigma_magnon_meV: float = 0.50,
    n_q_1bz: int = 16,
    nv_axis: Sequence[float] = (0.0, 0.0, 1.0),
    sensor_g_factor: float = 2.0028,
    surface_side: int = +1,
    q_cutoff_factor: float = 11.0,
    max_umklapp_shell: int = 6,
    torque_tol_meV: float = 1.0e-7,
) -> Dict[str, Any]:
    r"""
    Bridges `LinearSpinWaveModel.solve_spectrum` directly to `nv_stray_field_t1_rate` across
    Umklapp-tiled extended 2D Brillouin zones, handling:
      1. `unit_area` (`\int d\omega\, S = M_0`) -> `fourier_2pi` (`2\pi`) frequency conversion;
      2. Gaussian `sigma_magnon_meV` -> `broadening_fwhm_meV = 2 \sqrt{2 \ln 2}\,\sigma`;
      3. Per-spin `1 / M_{\mathrm{sub}}` LSWT normalization (`site_area_angstrom2 = A_{\mathrm{cell}} / M_{\mathrm{sub}}`),
         guaranteeing exact supercell invariance;
      4. Both magnon creation (`+omegas_meV`, `moment_structure_weights_plus_muB2`) and
         annihilation (`-omegas_minus_meV`, `moment_structure_weights_minus_muB2`) branches.
    `nv_axis` is given on the axes of the layer, with z as its normal. `spin_dirs` are on the axes of the spins (`lattice_to_spin_rotation`).

    `standoff_distance_angstrom` is the height above the topmost sites (`surface_side=-1`: below the lowest ones). The layer is the (x, y) plane of
    the site positions. Of a crystal with a third period one period below the sensor counts, as in `evaluate_defect_relaxometry_and_nmr_bridge`:
    the correlations between its sites are the mean over q_z (`n_qz_effective` values) if bonds join it to the next period. Any basis vectors of the
    lattice give the same rate. More layers count in a model with a larger magnetic cell across the plane.

    The wave vectors in the plane follow the distance (`n_q_1bz` is the least number along a side of the zone), not the width of the lines: lines that
    are narrower than the steps of the energy from one wave vector to the next (far below the default `sigma_magnon_meV`) need a larger `n_q_1bz`.
    """
    d_A = _above_zero(standoff_distance_angstrom, "standoff_distance_angstrom")
    a_scale = _above_zero(lattice_scale_angstrom, "lattice_scale_angstrom")
    lv = getattr(lswt_model, "lattice_vectors", None)
    if lv is None or np.asarray(lv).shape[0] < 2:
        raise ValueError("lswt_model must define 2D lattice_vectors of shape (>= 2, >= 2).")
    from .thermo_dynamics import _Lattice

    m_sub, sz = int(lswt_model.num_sublattices), _validate_surface_side(surface_side)
    # The periods in the plane, which can be sums of the given ones, and one across it at most. Below the layer the crystal is turned upside down.
    upright = np.array([1.0, 1.0, float(sz)])
    places, crystal = _sorted_for_the_plane(
        np.asarray(lswt_model.sublattice_positions, dtype=np.float64) * upright,
        _Lattice(m_sub, np.asarray(lv, dtype=np.float64) * upright, (True,) * len(lv)),
    )
    flat = crystal.spans[:, 2] == 0.0
    if int(np.sum(flat)) != 2:
        raise ValueError(f"The lattice_vectors of the model have no two periods in the plane (x, y) under the sensor, got {np.asarray(lv).tolist()}.")
    a1_A, a2_A = _shortest_pair(*(a_scale * crystal.spans[flat, :2]))
    b1_A, b2_A, cell_area_A2 = _reciprocal_basis_2d(a1_A, a2_A)
    places, depth = places * upright, float(np.max(places[:, 2])) - places[:, 2]  # below the topmost sites, in the unit of the model
    thickness = float(abs(crystal.spans[~flat][0, 2])) if len(lv) > 2 else 0.0
    least = 0.5 * thickness if thickness else 1.0e-2 * float(np.linalg.norm(a1_A)) / a_scale
    across = [b for b in lswt_model.bonds if abs(float(b.delta_pos[2] - places[b.v, 2] + places[b.u, 2])) > least]  # from one period to the next one
    if not thickness:  # the bonds of a model with two periods need no height: that of their sites is known
        across = [b for b in across if b.delta_pos[2] != 0.0]
    if across and not thickness:
        raise ValueError("Bonds of the model lead across its plane: give their period across it in `lattice_vectors`, and the heights of all sites.")

    q_target_A = float(q_cutoff_factor) / max(0.5, d_A)
    g_min_A = min(float(np.linalg.norm(b1_A)), float(np.linalg.norm(b2_A)))
    g_max_A = max(float(np.linalg.norm(b1_A)), float(np.linalg.norm(b2_A)))
    m_shell = max(0, min(int(max_umklapp_shell), int(math.ceil(q_target_A / max(1.0e-12, g_min_A)))))

    # Auto-refine n_q_1bz so dq <= 0.4 / d_A resolves the evanescent filter peak q ~ 1 / (2 d).
    # In the large-standoff small-q disk regime (q_target_A < 0.45 * g_min_A), sample only the
    # small-q disk |q| <= q_target_A without capping nq_side at 512 (V16-249).
    nq_needed = int(math.ceil(g_max_A * d_A / 0.4))
    if q_target_A < 0.45 * g_min_A:
        m_shell = 0
        nq_side = max(1, int(n_q_1bz), nq_needed)
        nq_1bz = nq_side * nq_side
        u_lim = min(0.5, (q_target_A / max(1.0e-12, g_min_A)) * 1.5 + 2.0 / float(nq_side))
        k_lim = max(1, int(math.ceil(u_lim * float(nq_side))))
        k_vals = np.arange(-k_lim, k_lim, dtype=np.float64)
        u_sub = (k_vals + 0.5) / float(nq_side)
        u_sub = u_sub[np.abs(u_sub) <= 0.5]
        if u_sub.size == 0:
            u_sub = np.array([0.0], dtype=np.float64)
        u1g, u2g = np.meshgrid(u_sub, u_sub, indexing="ij")
        f_tiled = np.column_stack([u1g.ravel(), u2g.ravel()])
        q_par_A = f_tiled[:, 0:1] * b1_A[None, :] + f_tiled[:, 1:2] * b2_A[None, :]
        q_mag_A = np.linalg.norm(q_par_A, axis=1)
        keep_mask = q_mag_A <= q_target_A
        if not np.any(keep_mask):
            keep_mask[:] = True
        q_par_keep = q_par_A[keep_mask]
    else:
        nq_side = max(1, int(n_q_1bz), min(512, nq_needed))
        nq_1bz = nq_side * nq_side
        u_vals = (np.arange(nq_side, dtype=np.float64) + 0.5) / float(nq_side) - 0.5
        u1g, u2g = np.meshgrid(u_vals, u_vals, indexing="ij")
        f_grid = np.column_stack([u1g.ravel(), u2g.ravel()])
        shifts = np.array(
            [(m1, m2) for m1 in range(-m_shell, m_shell + 1) for m2 in range(-m_shell, m_shell + 1)],
            dtype=np.float64,
        )
        f_tiled = (f_grid[None, :, :] + shifts[:, None, :]).reshape(shifts.shape[0] * nq_1bz, 2)
        q_par_A = f_tiled[:, 0:1] * b1_A[None, :] + f_tiled[:, 1:2] * b2_A[None, :]
        q_mag_A = np.linalg.norm(q_par_A, axis=1)
        keep_mask = q_mag_A <= (q_target_A + 1.5 * g_min_A)
        i_zero_shift = (m_shell * (2 * m_shell + 1) + m_shell) * nq_1bz
        keep_mask[i_zero_shift : i_zero_shift + nq_1bz] = True
        q_par_keep = q_par_A[keep_mask]

    q_mag_keep = np.linalg.norm(q_par_keep, axis=1)
    q_model_3d = np.zeros((q_par_keep.shape[0], 3), dtype=np.float64)
    q_model_3d[:, :2] = q_par_keep * a_scale

    sig_m = max(1.0e-5, float(sigma_magnon_meV))
    fwhm_m = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sig_m
    om = float(probe_omega_meV)
    norm_g = 1.0 / (math.sqrt(2.0 * math.pi) * sig_m)
    n_qz = 1

    if not across and float(np.max(depth)) <= 1.0e-12:
        spec = lswt_model.solve_spectrum(
            q_model_3d,
            spin_dirs=spin_dirs,
            temperature_K=float(temperature_K),
            broadening_fwhm_meV=fwhm_m,
            torque_tol_meV=torque_tol_meV,
        )
        omegas_p = np.asarray(spec["omegas_meV"], dtype=np.float64)
        omegas_m = np.asarray(spec["omegas_minus_meV"], dtype=np.float64)
        w_plus = np.asarray(spec["moment_structure_weights_plus_muB2"], dtype=np.complex128)
        w_minus = np.asarray(spec["moment_structure_weights_minus_muB2"], dtype=np.complex128)
        gauss_p = norm_g * np.exp(-0.5 * (((om - omegas_p) / sig_m) ** 2))
        gauss_m = norm_g * np.exp(-0.5 * (((om + omegas_m) / sig_m) ** 2))
        sqw_m_q33 = np.einsum("qmab,qm->qab", w_plus, gauss_p) + np.einsum("qmab,qm->qab", w_minus, gauss_m)
        max_para_res = float(spec["max_paraunitary_residual"])
        dyn_stable = bool(spec["dynamically_stable"])
        lswt_warns = list(spec["warnings"])
    else:
        def at_the_sensor(waves: np.ndarray, number: int) -> Tuple[np.ndarray, np.ndarray, int, float]:
            """Mean over `number` values of q_z, with each sublattice at its depth, for some wave vectors in the plane: see `_noise_of_spin_waves`."""
            q_z = (np.arange(number) + 0.5) * (2.0 * math.pi / (number * thickness)) if number > 1 else np.zeros(1)
            total, lowest, unstable, residual = np.zeros((len(waves), 3, 3), dtype=np.complex128), [], 0, 0.0
            for part in np.array_split(np.arange(len(waves) * number), max(1, len(waves) * number * m_sub**2 // 200000)):
                plane, along = waves[part // number], q_z[part % number]
                weights = np.exp(-np.outer(np.linalg.norm(plane, axis=1), depth) + 1.0j * np.outer(along, places[:, 2]))
                noise, energies, bad, worst_residual = _noise_of_spin_waves(
                    lswt_model, n_dirs, np.column_stack([plane, along]), weights, om, sig_m, float(temperature_K)
                )
                np.add.at(total, part // number, noise / number)
                lowest.append(energies)
                unstable, residual = unstable + bad, max(residual, worst_residual)
            return total, np.concatenate(lowest), unstable, residual

        n_dirs = np.asarray(spin_dirs, dtype=np.float64).reshape(m_sub, 3)
        n_dirs = n_dirs / np.maximum(1.0e-15, np.linalg.norm(n_dirs, axis=1, keepdims=True))
        lswt_model.audit_stationarity(n_dirs, torque_tol_meV=torque_tol_meV, strict=True)
        waves, lswt_warns = q_model_3d[:, :2], list(lswt_model.remarks)
        if across:  # as many values of q_z as the mean needs, tried at some wave vectors in the plane that count
            order = np.argsort(q_mag_keep)
            share = np.cumsum(q_mag_keep[order] ** 2 * np.exp(-2.0 * q_mag_keep[order] * d_A))
            some = waves[order[np.searchsorted(share, (np.arange(8) + 0.5) / 8.0 * share[-1])]]
            band = 4.0 * float(np.max(lswt_model.spin_lengths)) * sum(float(np.linalg.norm(b.j_meV, 2)) for b in across)  # at most as wide along q_z
            n_qz = 4 + int(min(1000.0, band / sig_m))
            # Modes of a broken symmetry have no energy at q = 0 alone. Are there some that have none anywhere in the plane?
            anywhere = np.array([[0.31, 0.17], [0.13, 0.42], [0.44, -0.29]]) @ np.array([b1_A, b2_A]) * a_scale
            ends = np.column_stack([np.repeat(anywhere, 2, axis=0), np.tile([0.0, math.pi / thickness], len(anywhere))])
            energies = _noise_of_spin_waves(lswt_model, n_dirs, ends, np.ones((len(ends), m_sub)), om, sig_m, float(temperature_K))[1]
            without_energy = bool(np.max(np.min(energies.reshape(len(anywhere), -1), axis=1)) < 1.0e-6 * np.max(energies))
            if without_energy:
                lswt_warns.append(
                    "Modes of this crystal have no energy for all wave vectors in the plane (at q_z = 0 or at the end of the zone). The rate has no limit: "
                    f"it grows with the number of values of q_z, {n_qz} here. Such an order is not stable."
                )
            coarse, change = at_the_sensor(some, n_qz)[0], 0.0 if without_energy else 1.0
            while change > 1.0e-3 and n_qz < 4000:
                finer = at_the_sensor(some, 2 * n_qz)[0]
                change = float(np.max(np.abs(finer - coarse))) / max(1.0e-300, float(np.max(np.abs(finer))))
                n_qz, coarse = (2 * n_qz, finer) if change > 1.0e-3 else (n_qz, coarse)
            if change > 1.0e-3:
                lswt_warns.append(f"The mean over q_z is not converged with {n_qz} values. Use a larger sigma_magnon_meV.")
        sqw_m_q33, omegas_p, unstable, max_para_res = at_the_sensor(waves, n_qz)
        dyn_stable = unstable == 0
        if unstable:
            lswt_warns.append(f"Dynamical magnon instability detected at {unstable}/{len(omegas_p)} q-points, which the rate leaves out.")

    min_magnon_gap_meV = float(np.min(omegas_p)) if omegas_p.size > 0 else 0.0
    if min_magnon_gap_meV > abs(om) + 1.0e-6:
        gap_msg = (
            f"Minimum LSWT magnon gap ({min_magnon_gap_meV:.4g} meV) exceeds probe_omega_meV ({om:.4g} meV); "
            f"the computed stray-field rate is governed by the artificial Gaussian broadening tail "
            f"(sigma_magnon_meV={sig_m:.4g} meV)."
        )
        lswt_warns.append(gap_msg)
        warnings.warn(gap_msg, UserWarning, stacklevel=2)

    to_spins = getattr(lswt_model, "lattice_to_spin_rotation", None)
    if to_spins is not None:  # the spins of the Kitaev models have cubic axes, and the field is that of moments on the axes of the layer
        sqw_m_q33 = np.einsum("ca,qcd,db->qab", to_spins, sqw_m_q33, to_spins)
    dq_area_A2 = (4.0 * math.pi * math.pi) / (float(nq_1bz) * cell_area_A2)
    out = nv_stray_field_t1_rate(
        q_par_keep,
        sqw_m_q33,
        d_A,
        nv_axis=nv_axis,
        sensor_g_factor=sensor_g_factor,
        sqw_is_magnetic_moment_meV_inv=True,
        sqw_frequency_convention="unit_area",
        site_area_angstrom2=cell_area_A2 / float(m_sub),
        dq_area_inv_angstrom2=dq_area_A2,
        surface_side=surface_side,
    )
    out.update(
        {
            "num_sublattices": m_sub,
            "cell_area_angstrom2": cell_area_A2,
            "n_umklapp_shells": m_shell,
            "n_q_1bz_effective": nq_side,
            "n_qz_effective": n_qz,
            "n_q_evaluated": int(q_par_keep.shape[0]),
            "min_magnon_gap_meV": min_magnon_gap_meV,
            "max_paraunitary_residual": max_para_res,
            "dynamically_stable": dyn_stable,
            "lswt_warnings": lswt_warns,
            "warnings": list(lswt_warns),
        }
    )
    return out


def stray_field_singlet_triplet_gradient_rate(
    q_vectors_inv_angstrom: np.ndarray,
    sqw_at_transition_freq: np.ndarray,
    standoff_distance_angstrom: float,
    transition_dipole_angstrom: Sequence[complex] | np.ndarray = (0.0, 0.0, 0.7414 / math.sqrt(3.0)),
    *,
    probe_gamma_rad_s_T: float = 2.6752218708e8,
    sample_g_factor: float = 2.0,
    sqw_is_magnetic_moment_meV_inv: bool = True,
    scalar_sqw_is_trace: bool = True,
    sqw_frequency_convention: str = "fourier_2pi",
    site_area_angstrom2: float = 10.0,
    dq_area_inv_angstrom2: float | None = None,
    kernel_mode: str = "gradient",
    bond_vector_angstrom: Sequence[float] | np.ndarray | None = None,
    orientation_directions: np.ndarray | None = None,
    orientation_pair_weights: np.ndarray | None = None,
    bond_length_angstrom: float = 0.7414,
    pearl_lambda_angstrom: float | None = None,
    layer_depths_angstrom: Sequence[float] | None = None,
    layer_offsets_angstrom: Sequence[Sequence[float]] | None = None,
    surface_side: int = +1,
) -> Dict[str, Any]:
    r"""
    Evaluates the quantitative two-point magnetic-gradient (nuclear singlet-triplet spin-pair,
    e.g., ortho-para `H_2` or singlet-NMR pair) evanescent relaxation rate `Gamma_{T -> S}` [`s^-1`]
    at standoff distance `d` [`Angstrom`] above (`surface_side=+1`) or below (`surface_side=-1`)
    a 2D or multi-layer magnetic / superconducting surface:

        `\Gamma = \frac{\gamma_p^2}{12} \int \frac{d^2 q}{(2\pi)^2} \mu_0^2 |q|^2 e^{-2|q| d} f_{\mathrm{Pearl}}(|q|)^2 |M_{0n}(q)|^2 S_{\mathrm{ev}}(q, \omega_0)`

    where:
      - `kernel_mode="gradient"`: `|M_{0n}(q)|^2 = |q|^2 |w_s(\hat{q}) \cdot d_{0n}|^2` (scaling as `d^{-6}`
        for an uncorrelated 2D sheet, with exact `2x` out-of-plane vs in-plane anisotropy);
      - `kernel_mode="finite_bond"`: exact finite-bond `2 \sinh[(i q_\parallel \cdot r_\parallel - s_z |q| r_z) / 2]`
        evaluated either at a fixed bond vector or integrated over `(orientation_directions, orientation_pair_weights)`;
      - `layer_depths_angstrom`: if provided, treats `sqw_at_transition_freq` as a multi-layer / multi-orbital
        spin-isotropic `(N_q, M, M)` density block projected to the surface via
        `v_a(q) = \exp(-i q_\parallel \cdot \tau_a - |q| \Delta z_a)`.
      - `pearl_lambda_angstrom`: optional thin-sheet Pearl screening length `\Lambda_{\mathrm{Pearl}} = 2 \lambda_L^2 / d`.
    """
    conv_key, freq_conv_factor = _resolve_sqw_frequency_factor(sqw_frequency_convention)
    sz = _validate_surface_side(surface_side)

    qs_raw = np.asarray(q_vectors_inv_angstrom, dtype=np.float64)
    if qs_raw.ndim == 1:
        qs_raw = qs_raw[:, None]
    n_q, q_dim = qs_raw.shape
    if q_dim == 1:
        qs_2d = np.column_stack([qs_raw[:, 0], np.zeros(n_q, dtype=np.float64)])
    else:
        qs_2d = qs_raw[:, :2]

    # Collapse identical in-plane (q_x, q_y) points across q_z slices (V16-247)
    if q_dim >= 3:
        sqw_tmp, was_sc_tmp = _normalize_sqw_3x3_per_q(sqw_at_transition_freq, n_q)
        qs_2d, [sqw_tmp_c] = _collapse_qz_duplicates(qs_2d, sqw_tmp)
        assert sqw_tmp_c is not None
        sqw_at_transition_freq = sqw_tmp_c[:, 0, 0].real if was_sc_tmp else sqw_tmp_c
        n_q = int(qs_2d.shape[0])

    d_A = _above_zero(standoff_distance_angstrom, "standoff_distance_angstrom")

    q_mag_A = np.linalg.norm(qs_2d, axis=1)
    q_hat_2d = np.zeros_like(qs_2d)
    nz_mask = q_mag_A > 1.0e-15
    q_hat_2d[nz_mask] = qs_2d[nz_mask] / q_mag_A[nz_mask, None]
    q_mag_m = q_mag_A * 1.0e10

    w_vec = np.zeros((n_q, 3), dtype=np.complex128)
    w_vec[nz_mask, 0] = -1.0j * float(sz) * q_hat_2d[nz_mask, 0]
    w_vec[nz_mask, 1] = -1.0j * float(sz) * q_hat_2d[nz_mask, 1]
    w_vec[nz_mask, 2] = 1.0 + 0.0j

    f_pearl = _pearl_screening_transmission(q_mag_m, pearl_lambda_angstrom)
    base_pref_q = (_MU0_SI ** 2) * (q_mag_m ** 2) * np.exp(-2.0 * q_mag_A * d_A) * (f_pearl ** 2)

    # Surface spin/moment spectral weight projection
    if layer_depths_angstrom is not None:
        depths = np.asarray(layer_depths_angstrom, dtype=np.float64).reshape(-1)
        m_lay = int(depths.size)
        if m_lay == 0 or np.any(depths < 0.0):
            raise ValueError("layer_depths_angstrom must be a non-empty sequence of non-negative depths.")
        if layer_offsets_angstrom is None:
            offsets = np.zeros((m_lay, 2), dtype=np.float64)
        else:
            offsets = np.asarray(layer_offsets_angstrom, dtype=np.float64).reshape(m_lay, 2)
        sqw_mm = np.asarray(sqw_at_transition_freq, dtype=np.complex128)
        if sqw_mm.shape != (n_q, m_lay, m_lay):
            raise ValueError(
                f"Expected multi-layer sqw shape ({n_q}, {m_lay}, {m_lay}), got {sqw_mm.shape}."
            )
        v_layer = np.zeros((n_q, m_lay), dtype=np.complex128)
        for a in range(m_lay):
            v_layer[:, a] = np.exp(-1.0j * (qs_2d @ offsets[a]) - q_mag_A * depths[a])
        ev_spin_raw_q = np.real(np.einsum("qa,qab,qb->q", v_layer, sqw_mm, np.conj(v_layer)))
        if scalar_sqw_is_trace:
            ev_spin_raw_q = ev_spin_raw_q / 3.0
    else:
        sqw_q33, was_scalar = _normalize_sqw_3x3_per_q(sqw_at_transition_freq, n_q)
        if was_scalar and scalar_sqw_is_trace:
            sqw_q33 = sqw_q33 / 3.0
        # Exact Halbach anisotropic evanescent projection: equals S_0 for S = S_0 I_3 since |w|^2 == 2
        ev_spin_raw_q = 0.5 * np.real(np.einsum("qa,qab,qb->q", w_vec, sqw_q33, np.conj(w_vec)))

    # Dimensionless two-point difference factor |M_{0n}(q)|^2
    km = str(kernel_mode).strip().lower()
    if km == "gradient":
        d_vec_m = np.asarray(transition_dipole_angstrom, dtype=np.complex128).reshape(3) * 1.0e-10
        d_dot_w = w_vec @ d_vec_m
        diff_factor_sq_q = (q_mag_m ** 2) * (np.abs(d_dot_w) ** 2)
    elif km == "finite_bond":
        if orientation_directions is not None and orientation_pair_weights is not None:
            r_dirs = np.asarray(orientation_directions, dtype=np.float64).reshape(-1, 3)
            pair_w = np.asarray(orientation_pair_weights, dtype=np.complex128).reshape(r_dirs.shape[0])
            r_vec_A = float(bond_length_angstrom) * r_dirs
            diff_factor_sq_q = np.zeros(n_q, dtype=np.float64)
            chunk = 1024
            for i0 in range(0, n_q, chunk):
                i1 = min(n_q, i0 + chunk)
                qq = qs_2d[i0:i1]
                qm = q_mag_A[i0:i1]
                arg = 0.5 * (1.0j * (qq @ r_vec_A[:, :2].T) - float(sz) * qm[:, None] * r_vec_A[None, :, 2])
                mat_el = (2.0 * np.sinh(np.clip(np.real(arg), -50.0, 50.0) + 1.0j * np.imag(arg))) @ pair_w
                diff_factor_sq_q[i0:i1] = np.abs(mat_el) ** 2
        else:
            r_src = bond_vector_angstrom if bond_vector_angstrom is not None else np.real(transition_dipole_angstrom)
            r_vec_A = np.asarray(r_src, dtype=np.float64).reshape(3)
            arg = 0.5 * (1.0j * (qs_2d @ r_vec_A[:2]) - float(sz) * q_mag_A * r_vec_A[2])
            fac = 2.0 * np.sinh(np.clip(np.real(arg), -50.0, 50.0) + 1.0j * np.imag(arg))
            diff_factor_sq_q = np.abs(fac) ** 2
    else:
        raise ValueError(f"Unknown kernel_mode {kernel_mode!r}; expected 'gradient' or 'finite_bond'.")

    raw_q = base_pref_q * diff_factor_sq_q * ev_spin_raw_q
    min_q_integrand_raw = float(np.min(raw_q)) if raw_q.size > 0 else 0.0
    clipped_q = np.maximum(0.0, raw_q)

    mu_eff_SI = _MU_B_SI if sqw_is_magnetic_moment_meV_inv else (float(sample_g_factor) * _MU_B_SI)
    a_site_m2 = _above_zero(site_area_angstrom2, "site_area_angstrom2") * 1.0e-20
    s2d_scale_SI = freq_conv_factor * (mu_eff_SI ** 2) * _HBAR_MEV_S_SI / a_site_m2

    dq_A2 = (
        _infer_2d_q_cell_area(qs_2d, site_area_angstrom2)
        if dq_area_inv_angstrom2 is None
        else _above_zero(dq_area_inv_angstrom2, "dq_area_inv_angstrom2")
    )
    dq_m2_over_4pi2 = (dq_A2 * 1.0e20) / (4.0 * math.pi * math.pi)

    field_diff_noise = s2d_scale_SI * dq_m2_over_4pi2 * float(np.sum(clipped_q))
    rate_per_s = (1.0 / 12.0) * (float(probe_gamma_rad_s_T) ** 2) * field_diff_noise

    return {
        "q_magnitudes_inv_angstrom": q_mag_A,
        "rate_per_s": rate_per_s,
        "T_S_s": (1.0 / rate_per_s) if rate_per_s > 1.0e-300 else float("inf"),
        "field_difference_noise_T2_per_Hz": field_diff_noise,
        "dq_area_inv_angstrom2": dq_A2,
        "min_q_integrand_raw": min_q_integrand_raw,
        "q_integrand_T2_per_A2_meV": clipped_q,
        "kernel_mode": km,
        "sqw_frequency_convention": conv_key,
        "surface_side": sz,
    }


def evaluate_uncorrelated_2d_sheet_gradient_rate(
    standoff_distance_angstrom: float | Sequence[float],
    transition_dipole_angstrom: Sequence[complex] | np.ndarray = (0.0, 0.0, 0.7414 / math.sqrt(3.0)),
    *,
    s0_per_component_meV_inv: float = 0.25,
    probe_gamma_rad_s_T: float = 2.6752218708e8,
    sample_g_factor: float = 2.0,
    site_area_angstrom2: float = 10.0,
    n_q_axis: int = 121,
    q_cutoff_factor: float = 14.0,
    kernel_mode: str = "gradient",
    pearl_lambda_angstrom: float | None = None,
) -> Dict[str, Any]:
    r"""
    Evaluates `stray_field_singlet_triplet_gradient_rate` on a converged 2D Cartesian wavevector
    mesh `[-q_{\max}, +q_{\max}]^2` (`q_{\max} = q_{\mathrm{cutoff}} / d`) for an uncorrelated 2D
    spin sheet `S_{\alpha\beta}(q, \omega_0) = S_0 \delta_{\alpha\beta}` and compares against the
    closed-form unscreened `d^{-6}` analytical law:
        `\Gamma_{\mathrm{exact}}(d) = \frac{5 \gamma_p^2 \mu_0^2}{64 \pi d^6} \left(\frac{|d_x|^2 + |d_y|^2}{2} + |d_z|^2\right) \frac{(g_{\mathrm{sample}} \mu_B)^2 \hbar_{\mathrm{meV\cdot s}}}{A_{\mathrm{site}}} S_0`.
    """
    d_arr = np.atleast_1d(np.asarray(standoff_distance_angstrom, dtype=np.float64)).reshape(-1)
    d_vec_A = np.asarray(transition_dipole_angstrom, dtype=np.complex128).reshape(3)
    d_vec_m = d_vec_A * 1.0e-10
    d_aniso = 0.5 * (abs(d_vec_m[0]) ** 2 + abs(d_vec_m[1]) ** 2) + abs(d_vec_m[2]) ** 2

    s2d_0 = ((float(sample_g_factor) * _MU_B_SI) ** 2) * _HBAR_MEV_S_SI * float(s0_per_component_meV_inv) / (
        float(site_area_angstrom2) * 1.0e-20
    )

    num_rates = np.zeros(d_arr.size, dtype=np.float64)
    exact_rates = np.zeros(d_arr.size, dtype=np.float64)
    nq = max(41, int(n_q_axis))

    for idx_d, d_A in enumerate(d_arr):
        q_lim = float(q_cutoff_factor) / float(d_A)
        ax_1d = np.linspace(-q_lim, +q_lim, nq, dtype=np.float64)
        dq = float(ax_1d[1] - ax_1d[0])
        qx, qy = np.meshgrid(ax_1d, ax_1d, indexing="ij")
        q_grid = np.column_stack([qx.reshape(-1), qy.reshape(-1)])
        s_ten = np.broadcast_to(
            float(s0_per_component_meV_inv) * np.eye(3, dtype=np.float64),
            (q_grid.shape[0], 3, 3),
        )
        rt = stray_field_singlet_triplet_gradient_rate(
            q_grid,
            s_ten,
            float(d_A),
            d_vec_A,
            probe_gamma_rad_s_T=probe_gamma_rad_s_T,
            sample_g_factor=sample_g_factor,
            sqw_is_magnetic_moment_meV_inv=False,
            site_area_angstrom2=site_area_angstrom2,
            dq_area_inv_angstrom2=dq * dq,
            kernel_mode=kernel_mode,
            pearl_lambda_angstrom=pearl_lambda_angstrom,
        )
        num_rates[idx_d] = rt["rate_per_s"]
        d_m = float(d_A) * 1.0e-10
        exact_rates[idx_d] = (
            5.0 * (float(probe_gamma_rad_s_T) ** 2) * (_MU0_SI ** 2) * d_aniso * s2d_0
            / (64.0 * math.pi * (d_m ** 6))
        )

    slope = float("nan")
    if d_arr.size >= 2:
        slope = float(np.polyfit(np.log(d_arr), np.log(np.maximum(1.0e-300, num_rates)), 1)[0])

    return {
        "standoff_distances_A": d_arr,
        "rates_per_s": num_rates,
        "analytical_rates_per_s": exact_rates,
        "max_relative_error": float(np.max(np.abs(num_rates - exact_rates) / np.maximum(1.0e-300, exact_rates))),
        "fitted_power_law_exponent": slope,
    }


_COPIES_APART = 40.0  # distance between the copies of a cluster with free ends, in units of the standoff distance: an error below 1e-4


def _weights_of_a_sensor(
    positions: np.ndarray,
    lattice: Any,
    sources: Sequence[int],
    *,
    lattice_constant_angstrom: float,
    standoff_distance_angstrom: float,
    nv_axis: Sequence[float],
    area_per_moment_angstrom2: float,
) -> Tuple[np.ndarray, float, List[str]]:
    """
    Weights `M_ab(j, s)` in the relaxation rate [1/s] of a sensor above a layer that is made of copies of a cluster,
    `sum_{j, a, b} M_ab(j, s) S_ab(j, s; w)` (mean over the source sites s), where `S_ab(j, s; w)` [mu_B^2 / meV] is the correlation function of
    the moments of the sites j and s. Shape `(3, 3, n_sites, n_sources)`, for components on the axes of the `positions` (z is the normal of the
    layer). Also the largest step between the wave vectors of a periodic direction [1/Angstrom], and remarks for the user.

    `M_ab(j, s) = sum_k K_ba(k) v_j(k) v_s(k)*` with the kernel K(k) of `nv_stray_field_t1_rate` and `v_j(k) = exp(-|k| h_j - i k.r_j)` for a site
    at r_j in the plane, h_j below the topmost one. Along a period of the `lattice` (a `thermo_dynamics._Lattice`) k has the values that fit
    it. Across free ends the copies are so far apart that they do not matter, as in a layer of independent clusters.
    """
    a, d = float(lattice_constant_angstrom), float(standoff_distance_angstrom)
    sites = np.pad(positions, ((0, 0), (0, 3 - positions.shape[1]))) * a
    plane, depth = sites[:, :2], np.max(sites[:, 2]) - sites[:, 2]
    periods = [np.pad(v, (0, 3 - len(v))) * a for v in lattice.periods]
    repeated = [v[:2] for v in periods if abs(float(v[2])) < 1.0e-9 * float(np.linalg.norm(v))]
    if len(repeated) == 2:
        repeated = list(_shortest_pair(*repeated))  # the given ones can be sums of these, with much longer steps between the wave vectors
    remarks = []
    if len(repeated) < len(periods):
        remarks.append(
            f"The rate of the sensor is that of one period of this cluster across the plane, with its topmost sites at the standoff distance and "
            f"its lowest ones {float(np.max(depth)):.3g} Angstrom below them. The crystal below is left out."
        )
    if lattice.remark:
        remarks.append(lattice.remark)
    cell = list(repeated[:2])
    for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        if len(cell) < 2:
            across = np.array([-cell[0][1], cell[0][0]]) / float(np.linalg.norm(cell[0])) if cell else axis
            cell.append(across * (float(np.ptp(plane @ across)) + _COPIES_APART * d))
    b1, b2, cell_area = _reciprocal_basis_2d(*cell)
    step = float(np.max([0.0] + [np.linalg.norm(b) for b in (b1, b2)[: len(repeated)]]))

    reach = 11.0 / d  # the kernel falls off as exp(-2 k d)
    counts = [max(1, int(math.ceil(reach * float(np.linalg.norm(v)) / (2.0 * math.pi)))) for v in cell]
    n1, n2 = np.meshgrid(*(np.arange(-n, n + 1, dtype=np.float64) for n in counts), indexing="ij")
    k = n1.reshape(-1, 1) * b1 + n2.reshape(-1, 1) * b2
    k = k[(np.linalg.norm(k, axis=1) <= reach) | (np.maximum(np.abs(n1), np.abs(n2)).reshape(-1) <= 1.0)]
    weights = np.zeros((3, 3, len(plane), len(sources)), dtype=np.float64)
    for part in np.array_split(k, 1 + len(k) // 20000):
        field = nv_stray_field_t1_rate(
            part,
            np.broadcast_to(np.eye(3), (len(part), 3, 3)),
            d,
            nv_axis=nv_axis,
            site_area_angstrom2=area_per_moment_angstrom2,
            dq_area_inv_angstrom2=4.0 * math.pi * math.pi / cell_area,
        )
        dipolar = field["dipolar_kernel_T_per_A"]
        kernel = np.einsum("kba,bc,kcd->kad", dipolar.conj(), _across(nv_axis, "nv_axis"), dipolar)
        kernel *= field["rate_per_s"] / max(float(np.real(np.einsum("kaa->", kernel))), 1.0e-300)
        waves = np.exp(-np.linalg.norm(part, axis=1) * depth[:, None] - 1j * (plane @ part.T))  # (n_sites, n_k)
        for i in range(3):
            for j in range(3):  # k and -k are both in the sum, which is real
                weights[i, j] += np.real((waves * kernel[:, j, i]) @ waves[list(sources)].conj().T)
    return weights, step, remarks


def _kernels_of_wave_vectors(
    q_vectors: np.ndarray, positions: np.ndarray, sources: Sequence[int], weights: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Kernels `K(q)` that give the rate of `weights` (`_weights_of_a_sensor`) from a result that has only S(q): `sum_q Tr[K(q) S(q)]` with
    `sum_q K_ba(q) exp(-i q.(r_j - r_s)) = M_ab(j, s)`. Shape `(n_q, 3, 3)`. Also how far the wave vectors miss this, in units of the weight of a
    single moment: they are too few if this is not small. Pairs with the same displacement have their mean weight, because S(q) has only
    their sum.
    """
    steps = (positions[:, None, :] - positions[None, list(sources), :]).reshape(-1, positions.shape[1])
    size = float(np.max(np.abs(steps))) or 1.0
    _, kind = np.unique(np.round(steps / size, 6), axis=0, return_inverse=True)
    kind = np.ravel(kind)
    mean = np.zeros((int(kind.max()) + 1, len(kind)))
    mean[kind, np.arange(len(kind))] = 1.0 / np.bincount(kind)[kind]
    wanted = mean @ np.moveaxis(weights, (0, 1), (2, 3)).reshape(-1, 9)
    waves = np.exp(-1j * (mean @ steps) @ q_vectors.T)
    found = np.linalg.lstsq(waves, wanted, rcond=1.0e-3)[0]
    of_one = float(np.linalg.norm(wanted[kind[int(np.argmin(np.linalg.norm(steps, axis=1)))]]))
    missed = float(np.max(np.linalg.norm(waves @ found - wanted, axis=1))) / max(of_one, 1.0e-300)
    return np.swapaxes(found.reshape(-1, 3, 3), 1, 2), missed


def _area_from_a_mesh(qs_base_2d: np.ndarray, a_lat: float, site_positions: np.ndarray) -> float:
    """
    Area [Angstrom^2] for each site of a layer, from a uniform mesh of wave vectors in the plane [1/Angstrom] that covers whole zones of the lattice
    of its sites (in units of `a_lat`).
    """
    n_q_eff = len(qs_base_2d)
    basis_2d = _infer_2d_lattice_basis(qs_base_2d)
    if basis_2d is None:
        raise ValueError(
            "Cannot infer 2D reciprocal basis and site_area_angstrom2 from the wave vectors of this result; pass explicit site_area_angstrom2."
        )
    v1, v2, _ = basis_2d
    # Recover exact 2D Bravais reciprocal lattice vectors (G1, G2) from the mesh span,
    # testing unimodular shears (v1, v2), (v1, v2 - v1), (v1, v2 + v1) for oblique (e.g. 120-deg) 1BZ tiles.
    g1_vec = None
    g2_vec = None
    for u1_c, u2_c in ((v1, v2), (v1, v2 - v1), (v1, v2 + v1), (v1 - v2, v2), (v1 + v2, v2)):
        v_mat = np.vstack([u1_c, u2_c])
        if abs(float(np.linalg.det(v_mat))) <= 1.0e-22:
            continue
        coords = qs_base_2d @ np.linalg.inv(v_mat)
        l1_cnt = max(1, int(round(float(np.ptp(coords[:, 0])))) + 1)
        l2_cnt = max(1, int(round(float(np.ptp(coords[:, 1])))) + 1)
        if abs(l1_cnt * l2_cnt - n_q_eff) <= max(1, n_q_eff // 10):
            g1_vec = float(l1_cnt) * u1_c
            g2_vec = float(l2_cnt) * u2_c
            break
    if g1_vec is None or g2_vec is None:
        raise ValueError(
            "Cannot infer site_area_angstrom2 and 2D Bravais reciprocal tiling vectors from "
            "a non-parallelogram (e.g. folded hexagonal) q-mesh; pass explicit site_area_angstrom2."
        )
    bz_area = abs(float(g1_vec[0] * g2_vec[1] - g1_vec[1] * g2_vec[0]))
    bz_area_dimless = bz_area * (a_lat * a_lat)
    if bz_area_dimless < 10.0:
        raise ValueError(
            f"The wave vectors of this result cover only a part of the Brillouin zone (area = {bz_area_dimless:.2f} / a^2); "
            "pass explicit site_area_angstrom2."
        )
    # Detect multi-sublattice 2D models (kagome, honeycomb) from _site_positions
    inferred_area_dimless: float | None = None
    bravais_vecs: List[np.ndarray] = []
    sp2 = np.asarray(site_positions, dtype=np.float64)[:, :2]
    if sp2.shape[0] >= 2:
        dmat = np.linalg.norm(sp2[:, None, :] - sp2[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        d_nn = float(np.min(dmat))
        is_kagome = sp2.shape[0] >= 3 and abs(d_nn - 0.5) < 0.05
        is_honeycomb = False
        if is_kagome:
            # Kagome lattice: 3 sites per triangular unit cell of area sqrt(3)/2
            inferred_area_dimless = math.sqrt(3.0) / 6.0
            nn_pairs = np.argwhere(np.abs(dmat - d_nn) < 0.05)
            for i_p, j_p in nn_pairs:
                if i_p < j_p:
                    bravais_vecs.append(2.0 * (sp2[j_p] - sp2[i_p]))
        elif abs(d_nn - 1.0) < 0.05 and sp2.shape[0] >= 4:
            # Distinguish bipartite honeycomb (zero NN triangles, 2 sites/cell, area/site = 3*sqrt(3)/4)
            # from triangular (has 60-deg NN triangles) and square lattices (X7M-1).
            nn_adj = np.abs(dmat - d_nn) < 0.05
            nn_counts = np.sum(nn_adj, axis=1)
            has_nn_triangle = bool(np.any((nn_adj.astype(np.int64) @ nn_adj.astype(np.int64)) & nn_adj))
            d_2nn = float(np.min(np.where(dmat > d_nn + 0.05, dmat, np.inf)))
            if (not has_nn_triangle) and abs(d_2nn - math.sqrt(3.0)) < 0.08 and int(np.max(nn_counts)) <= 3:
                is_honeycomb = True
                inferred_area_dimless = 0.75 * math.sqrt(3.0)
                n2_pairs = np.argwhere(np.abs(dmat - d_2nn) < 0.08)
                for i_p, j_p in n2_pairs:
                    if i_p < j_p:
                        bravais_vecs.append(sp2[j_p] - sp2[i_p])
        if (not is_kagome) and (not is_honeycomb):
            nn_pairs = np.argwhere(np.abs(dmat - d_nn) < 0.05)
            for i_p, j_p in nn_pairs:
                if i_p < j_p:
                    bravais_vecs.append(sp2[j_p] - sp2[i_p])

    # Verify that the inferred reciprocal span (g1_vec, g2_vec) is commensurate with the
    # real-space Bravais lattice translations (G . R / (2 pi) in Z), rejecting partial windows
    # (e.g. 0.4, 0.7, 0.8, 0.95 zone widths) when site_area_angstrom2 is omitted (V18-74).
    if bravais_vecs:
        r_arr = np.asarray(bravais_vecs, dtype=np.float64)
        g_dim = np.vstack([g1_vec * a_lat, g2_vec * a_lat]) / (2.0 * math.pi)
        gr_vals = g_dim @ r_arr.T
        max_gr_err = float(np.max(np.abs(gr_vals - np.round(gr_vals))))
        if max_gr_err > 0.05:
            raise ValueError(
                f"The wave vectors of this result do not span a complete Brillouin zone of the lattice "
                f"(max non-integer G.R/(2*pi) residual = {max_gr_err:.3f}); "
                "pass explicit site_area_angstrom2."
            )
        turns = np.round(gr_vals)
        # The zones of the lattice in the mesh: two of its neighbour vectors span one cell for each of them.
        spanned = np.abs(np.outer(turns[0], turns[1]) - np.outer(turns[1], turns[0]))
        zones = float(np.min(spanned[spanned > 0.5], initial=math.inf))
        if inferred_area_dimless is None and math.isinf(zones):
            raise ValueError("The site positions do not show the area of the lattice for each site; pass explicit site_area_angstrom2.")

    if inferred_area_dimless is not None:
        return float(inferred_area_dimless * (a_lat * a_lat))
    return float((4.0 * math.pi * math.pi) / max(1.0e-12, bz_area)) * (zones if bravais_vecs else 1.0)


def _shortest_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two short basis vectors of the lattice of `a` and `b` (Gauss), the shorter one first."""
    while float(b @ b) < float(a @ a) or abs(float(a @ b)) > 0.500001 * float(a @ a):
        a, b = (b, a) if float(b @ b) < float(a @ a) else (a, b - np.rint(float(a @ b) / float(a @ a)) * a)
    return a, b


class _ZoneOfASpectrum(NamedTuple):
    """What a uniform mesh of wave vectors in the plane [1/Angstrom] tells about a lattice with one site in its unit cell, of which nothing else is known."""

    site_area: float  # [Angstrom^2]
    periods: np.ndarray  # one row for each of the two vectors after which the mesh is continued; no rows if it has no such form
    points: np.ndarray  # a number for each wave vector: those that differ by a period share it
    missing: float  # the part of the weight of the sensor that belongs to wave vectors beyond the mesh, if this is not a whole number of zones
    step_area: float  # the area of q for each point
    largest_step: float
    remark: str = ""  # what was assumed about the lattice


def _zone_of_a_spectrum(wave_vectors: np.ndarray, lattice_constant: float, site_area: float | None, distance: float) -> _ZoneOfASpectrum:
    """
    The wave vectors of a cluster are listed as a parallelogram, with one or with both ends of the zone, or for as many cells in both directions in any
    form that has each of them once. They are a whole zone if the cell of their lattice has the given area for each site (or a part of it: several
    zones). If no area is given, the lattice must be a square or triangular one with this lattice constant: the list does not show whether it has one
    end of the zone or both. Most clusters with tilted periods have other lists, but some of theirs look like those of an ordinary one.
    """
    basis = _infer_2d_lattice_basis(wave_vectors)
    if basis is None:
        raise ValueError("The wave vectors of this result are too few for the rate of a sensor: they do not show the steps of a mesh in the plane.")
    v1, v2, step_area = basis
    number, square, forms = len(wave_vectors), math.isqrt(len(wave_vectors)), []
    for steps in ((v1, v2), (v1, v2 - v1), (v1, v2 + v1), (v1 - v2, v2), (v1 + v2, v2)):
        at = np.rint((wave_vectors - wave_vectors[0]) @ np.linalg.inv(steps)).astype(int)
        zero = np.rint(-wave_vectors[0] @ np.linalg.inv(steps)).astype(int) - np.min(at, axis=0)
        at -= np.min(at, axis=0)
        sides = np.max(at, axis=0) + 1
        without_zero = np.all((zero >= 0) & (zero < sides)) and not np.any(np.all(at == zero, axis=1))
        if len(np.unique(at, axis=0)) == number == int(np.prod(sides)) - int(without_zero):
            counts_of_cells = [sides - ends for ends in np.ndindex(2, 2) if np.all(sides > ends)]
        elif len(np.unique(at % square, axis=0)) == number == square**2:
            counts_of_cells = [np.array([square, square])]
        else:
            continue
        for counts in counts_of_cells:
            periods = np.array(_shortest_pair(*(counts[:, None] * np.array(steps))))
            cell = 2.0 * math.pi * np.linalg.inv(periods).T
            size = abs(float(np.linalg.det(cell)))
            a, b = _shortest_pair(*cell) / np.float64(lattice_constant)
            angle = abs(float(a @ b))  # half of the squared lattice constant, or zero
            unlike = [max(abs(float(a @ a) - 1.0), abs(float(b @ b) - 1.0), min(angle, abs(angle - 0.5)))]
            if site_area is not None:
                zones = max(1, round(site_area / size))
                unlike = [abs(size * zones / site_area - 1.0), zones, *unlike]
            points = np.unique(at % counts, axis=0, return_inverse=True)[1].reshape(-1)
            forms.append((*np.round(unlike, 3).tolist(), len(forms), periods, points, cell, size, bool(without_zero)))
    largest_step = max(float(np.linalg.norm(v1)), float(np.linalg.norm(v2)))
    if forms and min(forms)[0] < (0.005 if site_area is None else 0.02):
        *unlike, _, periods, points, cell, size, no_zero = min(forms)
        remark = "The wave vectors of this result have no q = 0, and both rates leave it out." if no_zero else ""
        if unlike[-1] > 0.005 and site_area < 1.5 * size:
            a, b = (f"({x[0]:.3g}, {x[1]:.3g})" for x in _shortest_pair(*cell) / np.float64(lattice_constant))
            remark += " " * bool(remark) + (
                f"This result does not know its lattice. Its wave vectors are taken as those of a cluster with the cell vectors {a} and {b}, in lattice "
                "constants, and without tilted periods. If that is not so, the rate of the sensor needs the result of a run that knows its sites."
            )
        return _ZoneOfASpectrum(size if site_area is None else site_area, periods, points, 0.0, step_area, largest_step, remark)
    if site_area is None:
        raise ValueError(
            "The wave vectors of this result are not one Brillouin zone, listed as a parallelogram, of a square or triangular lattice with this "
            "lattice_constant_angstrom. Its area is not known: pass explicit site_area_angstrom2."
        )
    # Only the wave vectors of the list: the sensor sees q with the weight q^2 exp(-2 q d). What part of it belongs to points of the mesh that are missing?
    inverse, reach = np.linalg.inv((v1, v2)), 1.5 * largest_step + 8.0 / distance
    zero, half = -wave_vectors[0] @ inverse, reach * np.linalg.norm(inverse, axis=0) + 1.0
    at, missing = np.rint((wave_vectors - wave_vectors[0]) @ inverse).astype(int), 1.0
    if 4.0 * float(np.prod(half)) < 200.0 * (number + 100):  # otherwise the list is only a small part of what the sensor sees
        first, last = (np.floor(x).astype(int) for x in (zero - half, zero + half))
        mesh = np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(first, last)), indexing="ij"), axis=-1).reshape(-1, 2)
        lengths = np.linalg.norm(mesh @ np.array((v1, v2)) + wave_vectors[0], axis=1)
        lengths[lengths < 1.0e-3 * largest_step] = 0.0
        seen = lengths**2 * np.exp(-2.0 * distance * (lengths - np.min(lengths[lengths > 0.0])))
        width = int(last[1] - first[1]) + 1
        inside = np.all((at >= first) & (at <= last), axis=1)
        in_the_list = np.zeros(len(mesh), dtype=bool)
        in_the_list[(at[inside] - first) @ np.array([width, 1])] = True
        missing = float(np.sum(seen[~in_the_list]) / np.sum(seen))
    no_zero = bool(np.max(np.abs(zero - np.rint(zero))) < 1.0e-2) and not np.any(np.all(at == np.rint(zero), axis=1))
    in_a_zone = 4.0 * math.pi * math.pi / (step_area * site_area)  # points of the mesh, a whole number if the given area is exact
    zones, known = (number + no_zero) / in_a_zone, abs(in_a_zone - round(in_a_zone)) < (0.25 if in_a_zone < 250.0 else 1.0e-2)
    whole = (number + no_zero) % max(1, round(in_a_zone)) == 0 if known else abs(zones - max(1, round(zones))) < 0.02 * zones
    remark = "The wave vectors of this result have no q = 0, and both rates leave it out." if no_zero else ""
    if not whole or len(np.unique(at, axis=0)) < number:
        remark = "The wave vectors of this result do not cover whole Brillouin zones. The rate of the nucleus is the mean over them."
    return _ZoneOfASpectrum(site_area, np.zeros((0, 2)), np.arange(number), missing, step_area, largest_step, remark)


def _kernels_of_a_mesh(
    q_vectors: np.ndarray,
    *,
    lattice_constant_angstrom: float,
    standoff_distance_angstrom: float,
    nv_axis: Sequence[float],
    site_area_angstrom2: float | None,
) -> Tuple[np.ndarray, np.ndarray, float, float, List[str]]:
    """
    Kernels `(n_q, 3, 3)` of the rate [1/s] of a sensor, `sum_q Tr[K(q) S(q, w)]`, for a spectrum whose lattice is not known. S(q) is that of a
    lattice with one site in its unit cell, `S(q + G) = S(q)`, and the wave vectors (in units of the inverse lattice constant) are its mesh.
    Those on one line belong to independent chains side by side. Also the share of every wave vector in a mean over the zone, the largest step
    between them [1/Angstrom], the part of the weight of the sensor that belongs to unknown wave vectors, and remarks for the user.
    """
    a_lat, d_A, n_q = lattice_constant_angstrom, standoff_distance_angstrom, len(q_vectors)
    remarks: List[str] = []
    missing = 0.0
    plane = np.pad(q_vectors[:, :2], ((0, 0), (0, 2 - q_vectors[:, :2].shape[1]))) / a_lat
    apart = np.linalg.norm(plane - plane[0], axis=1)
    along = (plane[int(np.argmax(apart))] - plane[0]) / np.max(apart) if np.max(apart) > 0.0 else np.array([1.0, 0.0])
    across = np.array([-along[1], along[0]])
    if float(np.max(np.abs((plane - plane[0]) @ across))) < 1.0e-6 / a_lat:
        # Chains: the sum over the wave vectors along them, and the integral across them.
        if q_vectors.shape[1] > 1:
            remarks.append("The wave vectors of this result are on one line. The layer is taken as independent chains along it, side by side.")
        a_site = float(a_lat * a_lat if site_area_angstrom2 is None else site_area_angstrom2)
        turns = (plane @ along * a_lat / (2.0 * math.pi) + 0.5) % 1.0 - 0.5
        points, member_of = np.unique(np.round(1.0e4 * turns) % 1.0e4, return_inverse=True)  # both ends of a zone are one point
        members = [np.flatnonzero(np.ravel(member_of) == k) for k in range(len(points))]
        gaps = np.diff(np.append(points, points[0] + 1.0e4)) * len(points) / 1.0e4
        if len(points) == 1 or float(np.ptp(gaps)) > 0.05:
            remarks.append("The wave vectors of this result do not cover the Brillouin zone evenly. Both rates are means over them.")
        base = np.outer(2.0 * math.pi * turns[[x[0] for x in members]] / a_lat, along)
        step = 2.0 * math.pi / (a_lat * len(points))
        shells = max(1, min(8, int(math.ceil(10.0 / max(1.0, d_A) * a_lat / (2.0 * math.pi)))))
        q_y = np.linspace(-11.0 / max(0.5, d_A), 11.0 / max(0.5, d_A), 65)
        shifts = np.array([2.0 * math.pi * m / a_lat * along + y * across for y in q_y for m in range(-shells, shells + 1)])
        dq_area = step * float(q_y[1] - q_y[0])
    else:
        members = [np.array([i]) for i in range(n_q)]  # the wave vectors of every point of the mesh, which share its weight
        if q_vectors.shape[1] >= 3:  # the mean over q_z
            _, member_of = np.unique(np.round(plane, 9), axis=0, return_inverse=True)
            members = [np.flatnonzero(np.ravel(member_of) == k) for k in range(int(np.max(member_of)) + 1)]
        a_site, periods, of_point, missing, dq_area, step, remark = _zone_of_a_spectrum(
            np.array([np.mean(plane[x], axis=0) for x in members]), a_lat, site_area_angstrom2, d_A
        )
        remarks += [remark] if remark else []
        members = [np.concatenate([members[i] for i in np.flatnonzero(of_point == k)]) for k in range(int(np.max(of_point)) + 1)]
        base = np.array([plane[x[0]] for x in members])
        shifts = np.zeros((1, 2))
        if len(periods):
            shortest = float(np.min(np.linalg.norm(periods, axis=1)))
            shells = max(1, min(8, int(math.ceil((10.0 / max(1.0, d_A)) / max(1.0e-12, shortest)))))
            shifts = np.array([m * periods[0] + n * periods[1] for m in range(-shells, shells + 1) for n in range(-shells, shells + 1)])
    tiled = (base[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
    tiled[np.linalg.norm(tiled, axis=1) < 1.0e-3 * step] = 0.0  # a copy of q = 0, but for the digits of the list: a far sensor would see it best
    field = nv_stray_field_t1_rate(
        tiled,
        np.broadcast_to(np.eye(3), (len(tiled), 3, 3)),
        d_A,
        nv_axis=nv_axis,
        site_area_angstrom2=a_site,
        dq_area_inv_angstrom2=dq_area,
    )
    dipolar = field["dipolar_kernel_T_per_A"]
    kernel = np.einsum("qba,bc,qcd->qad", dipolar.conj(), _across(nv_axis, "nv_axis"), dipolar)
    kernel *= field["rate_per_s"] / max(float(np.real(np.einsum("qaa->", kernel))), 1.0e-300)
    of_points = np.sum(kernel.reshape(len(shifts), -1, 3, 3), axis=0)
    out, share = np.zeros((n_q, 3, 3), dtype=np.complex128), np.zeros(n_q)
    for k, x in enumerate(members):
        out[x], share[x] = of_points[k] / len(x), 1.0 / (len(x) * len(members))
    return out, share, step, missing, remarks


def _sorted_for_the_plane(positions: np.ndarray, lattice: Any) -> Tuple[np.ndarray, Any]:
    """
    A crystal with other basis vectors of the lattice of its periods: as many as possible in the plane of the layer (in the crystals of the user
    they can be sums of the given ones, as for the primitive vectors of fcc and bcc lattices), and at most one across it. Then the sites that lie
    one such period or more below the topmost site take the place of their copy above, so that every layer is complete.
    """
    if positions.shape[1] < 3 or not any(lattice.periodic):
        return positions, lattice
    wraps = np.array(lattice.periodic, dtype=bool)
    spans = np.array(lattice.spans, dtype=np.float64)
    periods, sums = spans[wraps], np.eye(int(np.sum(wraps)))  # the periods, and how many of the given ones each of them has
    size = float(np.max(np.abs(periods)))
    # Periods that were given with few decimals have an error, and so have their sums. Numbers with one decimal or none are meant to be exact.
    decimals = next((k for k in range(7) if np.allclose(periods, np.round(periods, k), rtol=0.0, atol=1.0e-12 * size)), 0)
    error = 0.5 * 10.0**-decimals if decimals > 1 else 0.0
    for _ in range(12):  # the algorithm of Euclid for the components across the plane
        number, lengths = np.sum(np.abs(sums), axis=1), np.linalg.norm(periods, axis=1)
        slope = np.where(number < 4, 3.0e-3 * lengths, np.minimum(error * number, 5.0e-3 * lengths))  # the plane may lean by 0.2 degrees
        periods[np.abs(periods[:, 2]) <= np.maximum(1.0e-6 * size, slope), 2] = 0.0
        up = np.flatnonzero(periods[:, 2])
        if len(up) < 2 or (error > 0.0 and np.max(number) > 15):
            break
        lowest = up[np.argmin(np.abs(periods[up, 2]))]
        others = up[up != lowest]
        times = np.rint(periods[others, 2] / periods[lowest, 2])
        periods[others] -= np.outer(times, periods[lowest])
        sums[others] -= np.outer(times, sums[lowest])
    apart = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    shortest = float(np.min(apart[apart > 1.0e-9 * size], initial=size))
    too_thin = len(up) == 1 and abs(float(periods[up[0], 2])) < 0.05 * shortest  # sums that lie in no plane of the crystal
    if len(up) > 1 or too_thin or (error > 0.0 and np.max(number) > 15):
        raise ValueError(
            "The crystal does not repeat itself in the plane (x, y) under the sensor: its periods have no sums there. Turn the site positions and "
            "the periods so that a plane of the lattice lies in this plane, and give them with all digits."
        )
    places, everywhere = positions, lattice.positions
    for period in periods[up]:
        top = float(np.max(positions[:, 2]))
        places, everywhere = (
            None if x is None else x + np.outer(np.floor((top + 0.02 * shortest - x[:, 2]) / abs(period[2])), period * np.sign(period[2]))
            for x in (positions, everywhere)
        )
    spans[wraps] = periods
    return places, lattice._replace(spans=spans, positions=everywhere)


def _copies_by_translation(positions: np.ndarray, periods: Sequence[np.ndarray]) -> np.ndarray:
    """
    The site that each translation of the positions of a periodic cluster makes of each site: one translation in each row, the first one is zero.
    Those of a Shastry-Sutherland lattice do not all keep its bonds, but its sites are alike.
    """
    cell = np.array(periods, dtype=np.float64).reshape(len(periods), -1)[:, : positions.shape[1]]
    inverse, copies = np.linalg.pinv(cell), []
    for first in positions:
        steps = (positions + first - positions[0])[:, None] - positions[None]
        same = np.linalg.norm(steps - np.rint(steps @ inverse) @ cell, axis=2) < 1.0e-6 * float(np.max(np.abs(cell)))
        if np.all(np.any(same, axis=1)):
            copies.append(np.argmax(same, axis=1))
    return np.array(copies)


def _area_from_the_positions(positions: np.ndarray) -> float | None:
    """
    Area of the plane for each site of a cluster (its layers together), in the units of the positions, or None if they do not show it: the
    smallest cell of a lattice that fits, times the number of cells in the largest layer. The translations of such a lattice bring every site to
    another one or out of the cluster, and each of its two basis vectors joins a third of the sites. For a row of sites it is the square of
    their mean distance: rows side by side, as far apart as their sites.
    """
    sites = np.pad(positions, ((0, 0), (0, 3 - positions.shape[1])))
    apart = np.linalg.norm(sites[:, None] - sites[None], axis=2)
    nothing = 1.0e-9 * float(np.max(apart))
    near = 0.02 * float(np.min(apart[apart > nothing], initial=math.inf))
    if not math.isfinite(near):
        return None
    places = np.unique(np.argmax(apart <= nothing, axis=1))
    if len(places) < len(sites):  # several spins at one place
        area = _area_from_the_positions(sites[places])
        return None if area is None else area * len(places) / len(sites)
    plane, same_height = sites[:, :2], np.abs(sites[:, None, 2] - sites[None, :, 2]) <= near
    _, width, axes = np.linalg.svd(plane - np.mean(plane, axis=0))
    if len(sites) == 2 or width[1] <= near:
        if not np.all(same_height):
            return None
        beside = 50.0 * near  # a second row next to this one makes a cell of the length of one of its own
        of_two_rows = _area_from_the_positions(np.concatenate([plane, plane + beside * axes[1]]))
        return (float(np.ptp(plane @ axes[0])) / (len(sites) - 1) if of_two_rows is None else of_two_rows / beside) ** 2

    steps = (plane[None] - plane[:, None])[same_height]
    steps = np.unique(np.round(steps[np.linalg.norm(steps, axis=1) > near] / near, 7), axis=0) * near
    normals = np.unique(np.round(steps[:, ::-1] * [1.0, -1.0] / np.linalg.norm(steps, axis=1)[:, None], 6), axis=0)
    touching = [np.sum(plane[on] @ normals.T > np.max(plane[on] @ normals.T, axis=0) - near, axis=0) for on in same_height]
    normals = normals[np.max(touching, axis=0) > 1]  # those of the edges of the hull around the sites at the height of each site
    normals = np.concatenate([normals, normals[:, ::-1] * [1.0, -1.0], np.eye(2), -np.eye(2)])
    reach = np.array([np.max(plane[on] @ normals.T, axis=0) for on in same_height]) + near

    def joined(step: np.ndarray) -> int:
        return int(np.sum((np.linalg.norm(plane[:, None] + step - plane[None], axis=2) <= near) & same_height))

    ahead = (steps[:, 0] > near) | ((np.abs(steps[:, 0]) <= near) & (steps[:, 1] > 0.0))
    steps = np.array([step for step in steps[ahead] if 3 * joined(step) >= len(sites)]).reshape(-1, 2)
    pairs = [(abs(float(a[0] * b[1] - a[1] * b[0])), float(a @ a + b @ b), i, j) for i, a in enumerate(steps) for j, b in enumerate(steps[:i])]
    least = 0.8 * float(np.min(np.sum(steps * steps, axis=1), initial=math.inf))  # cell of a lattice without shorter translations: sqrt(3) / 2
    for cell, _, i, j in sorted(pair for pair in pairs if pair[0] > least):
        basis = np.array([steps[i], steps[j]])
        number = plane @ np.linalg.inv(basis)
        offsets = number[:, None] - number[None]
        same = (np.linalg.norm((offsets - np.rint(offsets)) @ basis, axis=2) <= 2.0 * near) & same_height
        first = np.flatnonzero(np.argmax(same, axis=1) == np.arange(len(sites)))  # one site of each kind
        far = int(math.ceil(float(np.max(np.ptp(number, axis=0))))) + 1
        shifts = np.array([(m, n) for m in range(-far, far + 1) for n in range(-far, far + 1)]) @ basis
        inside = [np.sum(np.all((plane[k] + shifts) @ normals.T <= reach[k], axis=1)) for k in first]
        if np.array_equal(inside, np.sum(same, axis=1)[first]):
            cells = float(np.max(np.sum(same_height[first], axis=1) / np.sum(same_height[first][:, first], axis=1)))  # in the largest layer
            return cell * cells / len(sites)
    return None


def _area_of_a_site(lattice: Any, positions: np.ndarray, q_vectors: np.ndarray, lattice_constant_angstrom: float) -> float:
    """Area of a layer for each of its sites [Angstrom^2], removed sites and the sites of all layers included, if the user does not give it."""
    a = lattice_constant_angstrom
    spans = [] if lattice.spans is None else [v[:2] for v in lattice.spans if np.all(np.abs(v[2:]) < 1.0e-9 * float(np.linalg.norm(v)))]
    if len(spans) == 2:
        return _reciprocal_basis_2d(*spans)[2] * a * a / lattice.sites
    everywhere = positions if lattice.positions is None else lattice.positions
    for span in spans:
        length, beside = float(np.linalg.norm(span)), np.pad(everywhere - everywhere[0], ((0, 0), (0, 3 - everywhere.shape[1])))
        along = beside[:, : len(span)] @ span / length**2
        beside[:, : len(span)] -= np.outer(along, span)
        if float(np.max(np.abs(beside))) < 1.0e-6 * length:  # a row, whose length is known: rows side by side, as far apart as their places
            places = lattice.sites if lattice.positions is None else len(np.unique(np.round(along % 1.0, 6) % 1.0))  # of several spins each
            return (length * a) ** 2 / (places * lattice.sites)
    area = _area_from_the_positions(everywhere)
    if area is not None:
        return area * a * a
    if everywhere.shape[1] >= 3 and float(np.ptp(everywhere[:, 2])) > 1.0e-6 * float(np.max(np.ptp(everywhere, axis=0))):
        raise ValueError(
            "The sites of this lattice are in several layers, and its area is not known. Pass explicit site_area_angstrom2: the area of the "
            "cluster in the plane divided by the number of all its sites. Or give its periods as metadata['periodic_vectors']."
        )
    plane = np.unique(np.round(q_vectors[:, :2] / a, 9), axis=0)
    return _area_from_a_mesh(plane, a, everywhere)


def _rates_of_a_sensor_and_a_nucleus(
    dyn: Any,
    *,
    standoff_distance_angstrom: float,
    nv_axis: Sequence[float],
    omega_sensor_meV: float,
    lattice_constant_angstrom: float,
    site_area_angstrom2: float | None,
    nmr_isotope: str,
    hyperfine_bonds: Sequence[Tuple[Sequence[float], np.ndarray | float]] | None,
    field_direction: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    The relaxation rates [1/s] of a sensor above a layer and of a nucleus in it at the temperatures of a dynamics result, and the warnings.

    A run knows the correlation functions of all pairs of its sites in space and time, or the levels of its ions. The rate of the sensor is
    their sum with the weights of `_weights_of_a_sensor`, that of the nucleus is the 1 / T1 of `compute_nmr_t1`. A run that has kept only S(q, t)
    or S(q, w) gives the same rate of the sensor if its wave vectors determine the correlations in space. A result that does not know its
    sites is taken as the spectrum of a lattice with one site in its unit cell.
    """
    from .thermo_dynamics import _SAVED_WITHOUT_ITS_LATTICE, _bonds_to_several_sites, _sites_are_alike, _warn_if_the_broadening_sets_the_rate

    messages: List[str] = []

    def tell(text: str) -> None:
        messages.append(text)
        warnings.warn(text, UserWarning, stacklevel=4)

    a_lat, d = lattice_constant_angstrom, standoff_distance_angstrom
    for name, length in (("standoff_distance_angstrom", d), ("lattice_constant_angstrom", a_lat), ("site_area_angstrom2", site_area_angstrom2)):
        if length is not None:
            _above_zero(length, name)
    if getattr(dyn, "temperatures_K", None) is None:
        raise ValueError("The relaxation rates need a result at finite temperature, as from run_finite_t_spin_dynamics.")
    missing = [c for c in ("x", "y", "z") if c not in tuple(getattr(dyn, "components", ("x", "y", "z")))]
    if dyn.sqw_tensor is None and missing:
        raise ValueError(
            "The rates of the sensor and of the nucleus come from the fluctuations of all three spin components. This run has no "
            f"{' and '.join(missing)}: repeat it without `components`."
        )
    q_vectors = np.asarray(dyn.q_vectors, dtype=np.float64)
    q_vectors = q_vectors.reshape(len(q_vectors), -1)

    # From the components of the run, on the axes of the spins, to the moments on the axes of the layer: m = turn^T g S
    turn = getattr(dyn, "_lattice_to_spin_rotation", None)
    turn = np.eye(3) if turn is None else np.asarray(turn, dtype=np.float64)
    g = np.eye(3)
    if read_observable(getattr(dyn, "observable", "magnetic_moment")) != "magnetic_moment":
        given = getattr(dyn, "_resolved_g_tensor", None)
        g = np.asarray(2.0 if given is None else given, dtype=np.float64)
        g = g.reshape(3, 3) if g.size == 9 else g * np.eye(3)
    to_run = g.T @ turn

    share: np.ndarray | None = None  # of every wave vector in the mean over the zone
    missing = 0.0  # the part of the weight of the sensor that belongs to unknown wave vectors
    found: Tuple[np.ndarray, List[Any]] | None = None
    positions, lattice = getattr(dyn, "_site_positions", None), getattr(dyn, "_lattice", None)
    if positions is not None and lattice is None:
        raise ValueError(_SAVED_WITHOUT_ITS_LATTICE)
    if positions is not None and lattice is not None:
        of_the_run = np.asarray(positions, dtype=np.float64)
        positions, lattice = _sorted_for_the_plane(of_the_run, lattice)
        sources = np.array([int(x) for x in dyn._sources_of_the_rates])
        area = _area_of_a_site(lattice, positions, q_vectors, a_lat) if site_area_angstrom2 is None else float(site_area_angstrom2)
        # In a model that knows its translations the source sites stand for their copies, also for those in the other layers of a crystal.
        depth = a_lat * (np.max(positions[:, 2]) - positions[:, 2]) if positions.shape[1] >= 3 else np.zeros(len(positions))
        several = len(sources) < len(positions) and float(np.max(depth)) > 1.0e-6 * d
        copies = np.arange(len(positions))[None]
        if len(sources) < len(positions) and getattr(dyn, "_is_ti_cluster", False):
            copies = _copies_by_translation(positions, lattice.periods)
        like_them = copies[:, sources]
        if several and abs(np.mean(np.exp(-depth[like_them] / d)) / np.mean(np.exp(-depth / d)) - 1.0) > 0.03:
            raise ValueError(
                "The source sites of this run are not at the same distances from the sensor as all of its sites, so that their fluctuations do not "
                "give its rate. Repeat the run with source_sites='all', or with the same share of the sites of every layer."
            )
        weights, step, remarks = _weights_of_a_sensor(
            positions,
            lattice,
            range(len(positions)) if several else sources,
            lattice_constant_angstrom=a_lat,
            standoff_distance_angstrom=d,
            nv_axis=nv_axis,
            area_per_moment_angstrom2=area * lattice.sites / len(positions),  # a removed site has an area, but no moment
        )
        if several:
            weights = np.mean([weights[:, :, copy[:, None], copy[sources]] for copy in copies], axis=0)
        if len(np.unique(like_them)) < len(positions):
            remarks.append(
                "The rate of the sensor counts all sites like the source sites of this run, and some of the others may fluctuate in another way. "
                "Repeat the run with source_sites='all' for the mean over all sites."
            )
        weights = np.einsum("ac,cdjs,bd->abjs", to_run, weights, to_run)
        found = dyn._rates_in_space(weights[None], (omega_sensor_meV,))
        if found is None:
            kernels, missed = _kernels_of_wave_vectors(q_vectors, of_the_run, sources, weights)
            if missed > 0.03:
                remarks.append(
                    "This result has no correlation functions in space, and its wave vectors do not determine them: in the rate of the sensor pairs "
                    f"of sites count with errors of up to {100.0 * missed:.2g} % of a single site. Repeat the run with a complete mesh of wave vectors."
                )
            if float(np.max(depth)) > 1.0e-6 * d and not _sites_are_alike(of_the_run, dyn._lattice):
                remarks.append(
                    "This result has no correlation functions in space, only their mean over all sites. The rate of the sensor is right only if the "
                    "sites of all layers are alike."
                )
    else:
        kernels, share, step, missing, remarks = _kernels_of_a_mesh(
            q_vectors,
            lattice_constant_angstrom=a_lat,
            standoff_distance_angstrom=d,
            nv_axis=nv_axis,
            site_area_angstrom2=site_area_angstrom2,
        )
        kernels = np.einsum("ac,qcd,bd->qab", to_run, kernels, to_run)
    if step * d > 1.2:
        tell(
            f"Wavevector mesh step dq ~ {step:.4g} A^-1 is too coarse to resolve the evanescent stray-field filter peak q ~ 1/(2 d) = "
            f"{0.5 / d:.4g} A^-1 at standoff d = {d:g} A (dq * d = {step * d:.2f} > 1.2). A larger periodic cluster has a finer mesh. Open "
            "boundaries give the field of separate clusters."
        )
    for text in remarks:
        tell(text)
    if found is None and hasattr(dyn, "_rates_of_kernels"):
        found = dyn._rates_of_kernels(kernels[None], (omega_sensor_meV,))

    bonds = [(np.zeros(q_vectors.shape[1]), 1.5)] if hyperfine_bonds is None else hyperfine_bonds
    nucleus = None
    if hasattr(dyn, "_nmr_t1"):
        which = {"hyperfine_T_per_muB": 1.5} if hyperfine_bonds is None else {"hyperfine_bonds": hyperfine_bonds}
        nucleus = dyn._nmr_t1(nmr_isotope, field_direction=field_direction, **which)

    # What the result has only as a spectrum: the value at the nearest frequency
    from_spectrum = {}
    if found is None:
        from_spectrum["sensor"] = (omega_sensor_meV, kernels)
    if nucleus is None:
        if _bonds_to_several_sites(bonds):
            tell(
                "The rate of the nucleus comes from S(q, w), which is a mean over all sites. With hyperfine_bonds to several sites that is right only "
                "if the lattice has one site in its unit cell."
            )
        nmr = moriya_t1_form_factor_rate(
            q_vectors,
            np.broadcast_to(np.eye(3), (len(q_vectors), 3, 3)),
            bonds,
            gamma_MHz_per_T=get_nuclear_isotope(nmr_isotope).gamma_MHz_per_T,
            field_direction=field_direction,
        )
        of_nucleus = nmr["form_factor_matrix"] * (nmr["nmr_inv_t1_s_inv"] / max(float(np.mean(nmr["form_factor_perp"])), 1.0e-300))
        of_nucleus = of_nucleus * (np.full(len(q_vectors), 1.0 / len(q_vectors)) if share is None else share)[:, None, None]
        from_spectrum["nucleus"] = (0.0, np.einsum("ca,qcd,db->qab", g, of_nucleus, g))
    rates: Dict[str, np.ndarray] = {}
    if from_spectrum:
        omegas = np.asarray(dyn.omegas_meV, dtype=np.float64)
        if dyn.sqw_tensor is not None:
            stored = np.asarray(dyn.sqw_tensor)
        else:
            stored = np.einsum("tqw,ab->tabqw", np.asarray(dyn.sqw_total), np.eye(3) / 3.0)
        eta, far = getattr(dyn, "eta_broadening_meV", None), []
        of_rates = None if eta is None else getattr(dyn, "_eta_of_the_rates", None)
        if of_rates is not None and of_rates < 0.99 * eta:
            tell(
                f"This result has only a spectrum for the rate of the {' and of the '.join(from_spectrum)}, with a broadening of {eta:.3g} meV. Weaker "
                f"couplings decide the rates, which need one of {of_rates:.3g} meV. Use the run with its correlation functions."
            )
        for name, (frequency, kernel) in from_spectrum.items():
            nearest = int(np.argmin(np.abs(omegas - frequency)))
            rates[name] = np.maximum(0.0, np.real(np.einsum("qba,tabq->t", kernel, stored[..., nearest])))
            if name == "sensor" and missing > 0.0:
                strongest = np.max(np.real(np.einsum("taaq->tq", stored[..., nearest])), axis=1)
                beyond = missing * float(np.real(np.einsum("qaa->", kernel))) * strongest
                if not np.all(beyond <= 0.03 * (1.0 - missing) * rates[name]):
                    raise ValueError(
                        "The wave vectors of this result are not whole Brillouin zones, listed as parallelograms, of a lattice with this area for each "
                        "site. The sensor is so near that it also sees what is beyond them. Its rate needs the result of a run that knows its sites."
                    )
            if eta is not None and abs(float(omegas[nearest]) - frequency) > float(eta):
                far.append(f"{frequency:.4g} meV ({name})")
        if far:
            tell(
                f"This result has only a spectrum, and no frequency near these: {', '.join(far)}. The rates are not reliable. Repeat the run with "
                "these frequencies among omegas_meV."
            )
    if found is not None:
        rates["sensor"] = found[0][0]
    if nucleus is not None:
        rates["nucleus"] = np.asarray(nucleus["inv_t1_s_inv"], dtype=np.float64)

    if getattr(dyn, "_slow_couplings_meV", None) is not None:  # a default broadening
        # Also if the run has a 1 / T1 of its own: its warning is about its field direction and its hyperfine couplings. A nucleus with one bond
        # sees the fluctuations of single sites, the sensor those of a source site together with all sites, and every component of a moment.
        measured = [] if found is None else [("sensor", found[1][0], None, None)]
        if nucleus is not None:
            alone = getattr(dyn, "_compact_source_sites", None) if hyperfine_bonds is None else None
            measured.append(("nucleus", nucleus["resolution"], nucleus["form_factor_of_one_moment"], alone))
        for name, resolution, components, sites in measured:
            message = _warn_if_the_broadening_sets_the_rate(
                resolution,
                np.asarray(dyn.temperatures_K, dtype=np.float64).reshape(-1),
                dyn._eta_of_the_rates,
                dyn._slow_couplings_meV,
                f"Relaxation of the {name}",
                seen=components,
                sites=sites,
                stacklevel=4,
            )
            if message is not None:
                messages.append(message)
    return rates["sensor"], rates["nucleus"], messages


def evaluate_defect_relaxometry_and_nmr_bridge(
    dynamics_or_spec: Any,
    *,
    standoff_distance_angstrom: float = 25.0,
    nv_axis: Sequence[float] | None = None,
    sensor_preset: str = "diamond_nv_minus",
    optical_cycle: Any | None = None,
    sensor_freq_GHz: float | None = None,
    lattice_constant_angstrom: float = 3.8,
    site_area_angstrom2: float | None = None,
    nmr_isotope: str = "63Cu",
    hyperfine_bonds: Sequence[Tuple[Sequence[float], np.ndarray | float]] | None = None,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    temperatures_K: Sequence[float] = (15.0,),
    wait_times_us: Sequence[float] | None = None,
    cw_freqs_MHz: Sequence[float] | None = None,
    laser_rate_per_us: float = 2.0,
    mw_rabi_MHz: float = 2.5,
    b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """
    End-to-end `F17` quantitative bridge connecting a many-body dynamical spin correlation tensor
    `S_{ab}(q, omega; T)` (from `run_finite_t_spin_dynamics` / `exact_lehmann_dynamical_spin_correlations`
    or a `SpinModelSpec`) simultaneously to:
      1. **Defect-Sensor Stray-Field Relaxometry (`nv_stray_field_t1_rate`)**:
         The single-transition `Gamma` (`sensor_stray_field_t1_rate_per_s`) from the noise of the field of the moments above the layer.
         The correlation functions of all pairs of sites count with the magnetostatic dipolar kernel `D_{ab}(q, d)`, summed over all wave
         vectors `q + G` that fit the periods of the cluster. Across open boundaries the layer is made of separate clusters.
      2. **Open-System `F14` Optical-Cycle Response (`OpticalCycleModel` + `F16` T1 protocol & CW ODMR)**:
         Adds `3 * Gamma` (for spin-1 defects, Tetienne et al. PRB 2013, where `t1_rate_per_us` is the
         `m_s = 0` population decay rate) to the defect's intrinsic ground-state `t1_rate_per_us` and
         computes both the time-domain `T_1` spin-polarization relaxation curve (recorded at the end
         of the dark wait interval prior to readout laser re-polarization) and the CW ODMR contrast
         change `Delta C` centered on the Zeeman-shifted resonance.
      3. **Nuclear Spin-Lattice Relaxation (`1 / T_1^{NMR}(T)`, [`s^-1`])**:
         From the **identical** correlations, as `compute_nmr_t1` of the result with `hyperfine_bonds` (by default 1.5 T / mu_B of its own site).

    Axes and lengths:
      - `standoff_distance_angstrom` is the height above the topmost sites, along z. The layer is the (x, y) plane of the site positions, and
        `nv_axis` is given on these axes.
      - `field_direction` and the tensors in `hyperfine_bonds` are on the axes of the spins. For the Kitaev models these are the cubic axes of
        their octahedra, not those of the layer. The displacements in `hyperfine_bonds` are those of the site positions.
      - `b_ext_T` acts on the sensor alone, on its own axes (z along `nv_axis`).
      - `lattice_constant_angstrom` is the length of one unit of the site positions: for honeycomb lattices the distance of neighbours.
      - `site_area_angstrom2` is the area of the cluster in the plane divided by the number of its sites, where removed sites and the sites of
        all layers count. By default it comes from the lattice, or from own site positions that show a lattice. A chain stands for a layer of
        independent chains, by default as far apart as their sites.

    The periods of a lattice that is given by its own site positions come from `metadata["periodic_vectors"]`, in the units of the positions; an
    empty list says that its ends are free. The wave vectors of a run do not change the rate, except that a complete mesh of them can show periods
    that are not given. Of a crystal that repeats itself across the plane one period below the sensor counts, with complete layers.

    A result without the positions of its sites is taken as the spectrum of a lattice with one site in its unit cell. Its wave vectors, in units of
    the inverse lattice constant, must be whole Brillouin zones, or as many that the sensor does not see what is beyond them. Without
    `site_area_angstrom2` the lattice is a square or triangular one.
    """
    from .open_system import OpticalCycleModel
    from .pulsed_odmr import build_t1_relaxometry_protocol, run_pulsed_protocol

    if hasattr(dynamics_or_spec, "sqw_tensor") and hasattr(dynamics_or_spec, "omegas_meV"):
        dyn = dynamics_or_spec
        if dyn.omegas_meV is None or (dyn.sqw_tensor is None and getattr(dyn, "sqw_total", None) is None):
            raise ValueError("This result has no S(q, w): repeat its calculation with the dynamics (compute_dynamics=True).")
    else:
        from .thermo_dynamics import run_finite_t_spin_dynamics

        # The run is asked for 1 / T1, so that its default times follow the couplings that decide the relaxation.
        dyn = run_finite_t_spin_dynamics(dynamics_or_spec, temperatures_K, nmr_isotope=nmr_isotope, field_direction=field_direction)

    sp_key = str(sensor_preset).strip().lower().replace("-", "_")
    if optical_cycle is not None:
        base_cycle = optical_cycle
    else:
        if sp_key in ("hbn_vb_minus", "vb_minus", "hbn"):
            base_cycle = OpticalCycleModel.hbn_vb_minus_preset(n_host_14N=0)
        elif sp_key in ("diamond_nv_minus", "nv_minus", "nv"):
            base_cycle = OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
        else:
            raise ValueError(
                f"Unknown sensor_preset {sensor_preset!r}; expected 'diamond_nv_minus' or 'hbn_vb_minus'."
            )

    if nv_axis is None:
        if sp_key in ("hbn_vb_minus", "vb_minus", "hbn"):
            resolved_nv_axis: Sequence[float] = (0.0, 0.0, 1.0)
        else:
            resolved_nv_axis = (0.5773502691896258, 0.5773502691896258, 0.5773502691896258)
    else:
        resolved_nv_axis = nv_axis

    b_ext_vec = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
    gnd_man = base_cycle.ground_manifold
    d_ghz = abs(float(gnd_man.zfs.D_MHz) * 1.0e-3) if gnd_man.zfs is not None else 2.870
    g_sens = abs(float(getattr(gnd_man, "g_factor", 2.0028)))
    gamma_e_GHz_per_T = g_sens * MUB_MHZ_PER_T * 1.0e-3
    if sensor_freq_GHz is None:
        # Track the lower Zeeman-shifted resonance |D - gamma_e * |B_z||
        f_sens_ghz = abs(d_ghz - gamma_e_GHz_per_T * abs(float(b_ext_vec[2])))
    else:
        f_sens_ghz = float(sensor_freq_GHz)
    # 1 GHz = 1e3 MHz -> in meV: f_MHz / MEV_TO_MHZ
    omega_sens_meV = (f_sens_ghz * 1.0e3) / MEV_TO_MHZ

    sensor_rates_per_s, nmr_rates_per_s, bridge_warnings = _rates_of_a_sensor_and_a_nucleus(
        dyn,
        standoff_distance_angstrom=float(standoff_distance_angstrom),
        nv_axis=resolved_nv_axis,
        omega_sensor_meV=omega_sens_meV,
        lattice_constant_angstrom=float(lattice_constant_angstrom),
        site_area_angstrom2=site_area_angstrom2,
        nmr_isotope=nmr_isotope,
        hyperfine_bonds=hyperfine_bonds,
        field_direction=field_direction,
    )
    t_arr = np.asarray(dyn.temperatures_K, dtype=np.float64).reshape(-1)
    iso_obj = get_nuclear_isotope(nmr_isotope)

    # Inject T=T_0 sensor stray-field 1/T_1 into F14 OpticalCycleModel:
    # For a spin-1 defect (NV^-, V_B^-), the m_s = 0 population decay rate is 3 * Gamma (Tetienne et al. 2013),
    # matching OpticalCycleModel's `t1_rate_per_us` convention.
    spin1_mult = 3.0 if int(round(2.0 * float(getattr(gnd_man, "spin", 1.0)))) == 2 else 1.0
    delta_t1_us = spin1_mult * 1.0e-6 * float(sensor_rates_per_s[0])
    base_t1_us = float(base_cycle.relaxation_cfg.get("t1_rate_per_us", 1.0e-3))
    total_t1_us = base_t1_us + delta_t1_us

    coupled_relax = dict(base_cycle.relaxation_cfg)
    coupled_relax["t1_rate_per_us"] = total_t1_us
    coupled_cycle = OpticalCycleModel(
        manifolds=base_cycle.manifolds,
        nuclei=base_cycle.nuclei,
        transitions=base_cycle.transitions_cfg,
        relaxation=coupled_relax,
        temperature_K=base_cycle.temperature_K,
        max_liouvillian_dim=base_cycle.max_liouvillian_dim,
        sources=base_cycle.sources,
    )

    if wait_times_us is None:
        t_char_us = min(2000.0, 2.5 / max(1.0e-4, total_t1_us))
        w_grid_us = np.linspace(0.0, t_char_us, 25, dtype=np.float64)
    else:
        w_grid_us = np.asarray(wait_times_us, dtype=np.float64).reshape(-1)

    t1_prot = build_t1_relaxometry_protocol(w_grid_us, laser_rate_per_us=laser_rate_per_us)
    t1_base_res = run_pulsed_protocol(base_cycle, t1_prot, b_ext_T=b_ext_T)
    t1_coup_res = run_pulsed_protocol(coupled_cycle, t1_prot, b_ext_T=b_ext_T)

    # Record ground-state spin populations at the end of the dark wait interval tau (BEFORE readout laser),
    # properly tracing over any coupled nuclear spin subspace (V16-245).
    def _pre_readout_ground_pops(cyc: Any) -> np.ndarray:
        p_init_mat = cyc.segment_propagator(
            duration_us=3.0, laser_rate_per_us=float(laser_rate_per_us), b_ext_T=b_ext_T
        )[0]
        d_tot = round(math.sqrt(p_init_mat.shape[0]))
        g_man = cyc.ground_manifold
        d_g = int(g_man.dim_spin)
        d_nuc = int(getattr(cyc, "dim_nuc", 1))
        ig_man = cyc.manifold_index[g_man.name]
        g_e0, g_e1 = cyc.elec_slices[ig_man]
        g_s0, g_s1 = g_e0 * d_nuc, g_e1 * d_nuc
        d_g_full = g_s1 - g_s0

        # Start from maximally mixed ground electronic x nuclear state and apply 3 us init laser
        rho0 = np.zeros((d_tot, d_tot), dtype=np.complex128)
        for j in range(g_s0, g_s1):
            rho0[j, j] = 1.0 / float(max(1, d_g_full))
        rho_after_laser = (p_init_mat @ rho0.ravel()).reshape(d_tot, d_tot)

        # Drain short-lived excited / singlet shelves into the ground electronic x nuclear manifold
        # without ground-state T1 decay before tau = 0 so dark wait tau measures pure ground-state T1
        # while preserving nuclear-spin correlations and optical ISC polarization (NV-19 & V16-245).
        desh_relax = dict(cyc.relaxation_cfg)
        desh_relax["t1_rate_per_us"] = 0.0
        desh_relax["gamma_1_per_us"] = 0.0
        desh_relax["nuclear_t1_rate_per_us"] = 0.0
        if g_man.name in desh_relax and isinstance(desh_relax[g_man.name], Mapping):
            g_sub = dict(desh_relax[g_man.name])
            g_sub["t1_rate_per_us"] = 0.0
            g_sub["gamma_1_per_us"] = 0.0
            g_sub["nuclear_t1_rate_per_us"] = 0.0
            desh_relax[g_man.name] = g_sub
        cyc_deshelve = OpticalCycleModel(
            manifolds=cyc.manifolds,
            nuclei=cyc.nuclei,
            transitions=cyc.transitions_cfg,
            relaxation=desh_relax,
            temperature_K=cyc.temperature_K,
            max_liouvillian_dim=cyc.max_liouvillian_dim,
            sources=cyc.sources,
        )
        p_desh = cyc_deshelve.segment_propagator(
            duration_us=2.5, laser_rate_per_us=0.0, b_ext_T=b_ext_T
        )[0]
        rho_desh = (p_desh @ rho_after_laser.ravel()).reshape(d_tot, d_tot)
        rho_init = np.zeros((d_tot, d_tot), dtype=np.complex128)
        g_blk = rho_desh[g_s0:g_s1, g_s0:g_s1]
        g_tr = float(np.real(np.trace(g_blk)))
        if g_tr > 1.0e-15:
            rho_init[g_s0:g_s1, g_s0:g_s1] = g_blk / g_tr
        else:
            for j in range(g_s0, g_s1):
                rho_init[j, j] = 1.0 / float(max(1, d_g_full))

        pops = np.zeros((w_grid_us.size, d_g), dtype=np.float64)
        for iw_t, tau_us in enumerate(w_grid_us):
            if float(tau_us) > 1.0e-15:
                p_wait = cyc.segment_propagator(
                    duration_us=float(tau_us), laser_rate_per_us=0.0, b_ext_T=b_ext_T
                )[0]
                rho_w = (p_wait @ rho_init.ravel()).reshape(d_tot, d_tot)
            else:
                rho_w = rho_init
            rho_g_sub = rho_w[g_s0:g_s1, g_s0:g_s1].reshape(d_g, d_nuc, d_g, d_nuc)
            rho_g_elec = np.einsum("aibi->ab", rho_g_sub)
            g_diag = np.maximum(0.0, np.real(np.diag(rho_g_elec)))
            g_sum = float(np.sum(g_diag))
            pops[iw_t] = (g_diag / g_sum) if g_sum > 1.0e-15 else np.full(d_g, 1.0 / float(d_g), dtype=np.float64)
        return pops

    gnd_pops_base = _pre_readout_ground_pops(base_cycle)
    gnd_pops_coup = _pre_readout_ground_pops(coupled_cycle)

    f_center_mhz = f_sens_ghz * 1.0e3
    if cw_freqs_MHz is None:
        f_grid_mhz = np.linspace(f_center_mhz - 80.0, f_center_mhz + 80.0, 81, dtype=np.float64)
    else:
        f_grid_mhz = np.asarray(cw_freqs_MHz, dtype=np.float64).reshape(-1)

    probe_base = ODMRProbe.from_optical_cycle(base_cycle)
    probe_coup = ODMRProbe.from_optical_cycle(coupled_cycle)
    cw_base = probe_base.cw_spectrum(
        f_grid_mhz, b_ext_T=b_ext_T, laser_rate_per_us=laser_rate_per_us, mw_rabi_MHz=mw_rabi_MHz
    )
    cw_coup = probe_coup.cw_spectrum(
        f_grid_mhz, b_ext_T=b_ext_T, laser_rate_per_us=laser_rate_per_us, mw_rabi_MHz=mw_rabi_MHz
    )
    c_base = np.asarray(cw_base["contrast"], dtype=np.float64)
    c_coup = np.asarray(cw_coup["contrast"], dtype=np.float64)

    return {
        "temperatures_K": t_arr,
        "standoff_distance_angstrom": float(standoff_distance_angstrom),
        "nv_axis": tuple(float(x) for x in resolved_nv_axis),
        "sensor_freq_GHz": f_sens_ghz,
        "sensor_stray_field_t1_rate_per_s": sensor_rates_per_s,
        "sensor_stray_field_t1_rate_per_us": 1.0e-6 * sensor_rates_per_s,
        "nmr_isotope": iso_obj.symbol,
        "nmr_inv_t1_per_s": nmr_rates_per_s,
        "sensor_to_nmr_t1_rate_ratio": sensor_rates_per_s / np.maximum(1.0e-30, nmr_rates_per_s),
        "warnings": bridge_warnings,
        "t1_relaxometry_curve": {
            "wait_times_us": w_grid_us,
            "intrinsic_t1_rate_per_us": base_t1_us,
            "total_t1_rate_per_us": total_t1_us,
            "signal_baseline": np.asarray(t1_base_res["normalized_pl"], dtype=np.float64),
            "signal_with_sample": np.asarray(t1_coup_res["normalized_pl"], dtype=np.float64),
            "ground_populations_baseline": gnd_pops_base,
            "ground_populations_with_sample": gnd_pops_coup,
        },
        "cw_odmr_comparison": {
            "freqs_MHz": f_grid_mhz,
            "contrast_baseline": c_base,
            "contrast_with_sample": c_coup,
            "peak_contrast_baseline": float(np.max(c_base)),
            "peak_contrast_with_sample": float(np.max(c_coup)),
            "peak_contrast_delta": float(np.max(c_coup) - np.max(c_base)),
        },
    }


class NMRProbe:
    """
    Convenience experimental `NMR` / `NQR` forward-probe wrapper around `LocalSpinResonanceSystem`
    and `NUCLEAR_ISOTOPES`.

    Note: `self.isotope.gamma_MHz_per_T` uses the IUPAC 2001 `Xi` reference-compound frequency ratio,
    so Knight shifts `K` are defined relative to the IUPAC standard reference compound (`K = 0` at
    `nu_ref = |gamma_MHz_per_T| * B_0`; pass a custom `LocalSpinResonanceSystem` if comparing against
    bare-vacuum nuclear magnetic moments on heavy nuclei).
    """

    def __init__(
        self,
        isotope: str,
        *,
        nu_Q_MHz: float = 0.0,
        eta: float = 0.0,
        nu_Q_tensor_MHz: np.ndarray | None = None,
        K_iso: float = 0.0,
        K_ax: float = 0.0,
        K_aniso: float = 0.0,
        knight_shift_tensor: np.ndarray | None = None,
        efg_rotation: np.ndarray | None = None,
        gamma_MHz_per_T_override: float | None = None,
        axis_labels: Tuple[str, str, str] = ("x", "y", "z"),
    ) -> None:
        self.isotope = get_nuclear_isotope(isotope)
        self.axis_labels: Tuple[str, str, str] = (
            str(axis_labels[0]),
            str(axis_labels[1]),
            str(axis_labels[2]),
        )
        gam_val = (
            float(gamma_MHz_per_T_override)
            if gamma_MHz_per_T_override is not None
            else self.isotope.gamma_MHz_per_T
        )
        self.system = LocalSpinResonanceSystem(
            self.isotope.spin,
            mode="nmr",
            gamma_MHz_per_T=gam_val,
            knight_shift_tensor=knight_shift_tensor,
            K_iso=K_iso,
            K_ax=K_ax,
            K_aniso=K_aniso,
            nu_Q_MHz=nu_Q_MHz,
            eta=eta,
            nu_Q_tensor_MHz=nu_Q_tensor_MHz,
            efg_rotation=efg_rotation,
        )

    @classmethod
    def from_efg(
        cls,
        efg_or_v_tensor: Any,
        isotope: str | None = None,
        *,
        unit: str = "hartree_au",
        quadrupole_barn_override: float | None = None,
        gamma_MHz_per_T_override: float | None = None,
        rescale_to_obs_freq_MHz: float | None = None,
        rescale_branch_index: int = -1,
        K_iso: float = 0.0,
        K_ax: float = 0.0,
        K_aniso: float = 0.0,
        knight_shift_tensor: np.ndarray | None = None,
    ) -> "NMRProbe":
        """
        Constructs an `NMRProbe` directly from an `EFGSiteData` instance or a raw `3 x 3` EFG
        tensor `V_{\\alpha\\beta}`, optionally rescaling the overall quadrupolar magnitude so a chosen
        zero-field NQR transition branch (`rescale_branch_index=-1` for the highest-frequency
        zero-field NQR peak, e.g. `nu_0 = nu_Q sqrt(1 + eta^2 / 3)` for `I = 3/2` or `3 nu_Q` for
        `I = 7/2`) matches an experimentally observed paramagnetic reference frequency
        `rescale_to_obs_freq_MHz` while preserving the exact ab-initio `eta` and `3 x 3` principal
        orientation!
        """
        if hasattr(efg_or_v_tensor, "nu_Q_tensor_MHz") and hasattr(efg_or_v_tensor, "isotope"):
            iso_sym = str(isotope if isotope is not None else efg_or_v_tensor.isotope)
            nu_ten = np.asarray(efg_or_v_tensor.nu_Q_tensor_MHz, dtype=np.float64).reshape(3, 3).copy()
            if quadrupole_barn_override is not None and abs(float(efg_or_v_tensor.quadrupole_barn)) > 0.0:
                nu_ten *= float(quadrupole_barn_override) / float(efg_or_v_tensor.quadrupole_barn)
        else:
            if isotope is None:
                raise ValueError("isotope must be specified when passing a raw 3x3 EFG tensor to NMRProbe.from_efg.")
            from .abinitio import EFGSiteData

            efg_obj = EFGSiteData.from_efg_tensor(
                0,
                isotope,
                efg_or_v_tensor,
                unit=unit,  # type: ignore[arg-type]
                quadrupole_barn_override=quadrupole_barn_override,
            )
            iso_sym = efg_obj.isotope
            nu_ten = efg_obj.nu_Q_tensor_MHz.copy()

        if rescale_to_obs_freq_MHz is not None:
            f_obs = float(rescale_to_obs_freq_MHz)
            if f_obs <= 0.0:
                raise ValueError(f"rescale_to_obs_freq_MHz must be positive, got {f_obs}.")
            probe0 = cls(
                iso_sym,
                nu_Q_tensor_MHz=nu_ten,
                gamma_MHz_per_T_override=gamma_MHz_per_T_override,
            )
            zf_trs = probe0.transitions(min_freq_MHz=1.0e-5)
            # Deduplicate degenerate zero-field NQR branches
            uniq_freqs: List[float] = []
            for tr in sorted(zf_trs, key=lambda d: d["freq_MHz"]):
                f_cur = float(tr["freq_MHz"])
                if not uniq_freqs or abs(f_cur - uniq_freqs[-1]) > 1.0e-5:
                    uniq_freqs.append(f_cur)
            if not uniq_freqs:
                raise ValueError("Cannot rescale zero EFG tensor to observed NQR frequency.")
            f_ref = float(uniq_freqs[int(rescale_branch_index)])
            nu_ten = nu_ten * (f_obs / f_ref)

        return cls(
            iso_sym,
            nu_Q_tensor_MHz=nu_ten,
            K_iso=K_iso,
            K_ax=K_ax,
            K_aniso=K_aniso,
            knight_shift_tensor=knight_shift_tensor,
            gamma_MHz_per_T_override=gamma_MHz_per_T_override,
        )

    def transitions(
        self,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
        frequency_exponent: float = 0.0,
        population_mode: str | None = None,
        temperature_K: float = 4.2,
    ) -> List[Dict[str, float]]:
        """Exact `(2I + 1) x (2I + 1)` diagonalized NQR / NMR transition frequencies and intensities."""
        return self.system.transitions(
            b_ext_T=b_ext_T,
            b_int_T=b_int_T,
            population_mode=population_mode,
            temperature_K=temperature_K,
            coil_direction=coil_direction,
            min_freq_MHz=min_freq_MHz,
            frequency_exponent=frequency_exponent,
        )

    def frequency_spectrum(
        self,
        freqs_MHz: Sequence[float] | np.ndarray,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        internal_field_distribution: Sequence[Tuple[float, Sequence[float]]] | None = None,
        powder_orientations: int = 0,
        b_ext_magnitude_T: float | None = None,
        fwhm_MHz: float = 0.15,
        lineshape: str = "lorentzian",
        empirical_kernel: Mapping[str, Any] | None = None,
        coil_direction: Sequence[float] | None = None,
        frequency_exponent: float = 0.0,
    ) -> Dict[str, Any]:
        """Frequency-swept NQR or NMR spectrum over `freqs_MHz`."""
        return self.system.frequency_spectrum(
            freqs_MHz,
            b_ext_T=b_ext_T,
            b_int_T=b_int_T,
            internal_field_distribution=internal_field_distribution,
            powder_orientations=powder_orientations,
            b_ext_magnitude_T=b_ext_magnitude_T,
            fwhm_MHz=fwhm_MHz,
            lineshape=lineshape,
            empirical_kernel=empirical_kernel,
            coil_direction=coil_direction,
            frequency_exponent=frequency_exponent,
        )

    def field_swept_spectrum(
        self,
        freq_MHz: float,
        fields_T: Sequence[float] | np.ndarray,
        *,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        powder_orientations: int = 0,
        fwhm_T: float = 0.01,
        p1_over_T1: float | None = None,
    ) -> Dict[str, Any]:
        """Field-swept NMR spectrum at fixed irradiation frequency `freq_MHz`."""
        return self.system.field_swept_spectrum(
            freq_MHz,
            fields_T,
            direction=direction,
            b_int_T=b_int_T,
            powder_orientations=powder_orientations,
            fwhm_T=fwhm_T,
            p1_over_T1=p1_over_T1,
        )

    def relaxation_modes(
        self,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        level_low: int | None = None,
        level_high: int | None = None,
        target_freq_MHz: float | None = None,
        degeneracy_tol_MHz: float = 0.02,
    ) -> Dict[str, Any]:
        """Exact Redfield magnetic-dipole `T_1` normal modes `sum_m w_m exp(-lambda_m t / T_1)`."""
        return self.system.spin_lattice_relaxation_modes(
            b_ext_T=b_ext_T,
            b_int_T=b_int_T,
            level_low=level_low,
            level_high=level_high,
            target_freq_MHz=target_freq_MHz,
            degeneracy_tol_MHz=degeneracy_tol_MHz,
        )

    def canonicalize_efg(
        self,
        *,
        axis_labels: Tuple[str, str, str] | None = None,
    ) -> Dict[str, Any]:
        """
        Converts fixed-frame quadrupolar parameters `(nu_Q_MHz, eta)` (where `eta` may be negative
        or exceed `1` during continuous sweeps/fits with fixed `(x, y, z)` axes) into the standard
        canonical NQR Principal Axis System (`|V_ZZ| >= |V_YY| >= |V_XX|`, `eta_Q in [0, 1]`).
        """
        labels = axis_labels if axis_labels is not None else self.axis_labels
        if self.system.nu_Q_tensor_MHz is not None and abs(self.system.nu_Q_MHz) <= 1.0e-15:
            # Diagonalize full 3x3 nu_Q_tensor_MHz directly into canonical PAS
            q_sym = 0.5 * (self.system.nu_Q_tensor_MHz + self.system.nu_Q_tensor_MHz.T)
            q_sym = q_sym - (float(np.trace(q_sym)) / 3.0) * np.eye(3)
            evals, evecs = np.linalg.eigh(q_sym)
            ord_abs = np.argsort(np.abs(evals), kind="stable")
            qx, qy, qz = float(evals[ord_abs[0]]), float(evals[ord_abs[1]]), float(evals[ord_abs[2]])
            r_pas = evecs[:, ord_abs].copy()
            if float(np.linalg.det(r_pas)) < 0.0:
                r_pas[:, 0] *= -1.0
            eta_c = 0.0 if abs(qz) <= 1.0e-15 else float(max(0.0, min(1.0, (qx - qy) / qz)))
            return {
                "nu_Q_MHz": abs(qz),
                "nu_Q_signed_MHz": qz,
                "eta_Q": eta_c,
                "principal_values_MHz": (qx, qy, qz),
                "R_pas_so3": r_pas,
                "nu_Q_tensor_MHz": q_sym,
            }
        return canonicalize_quadrupole_frame(
            self.system.nu_Q_MHz,
            self.system.eta,
            frame_so3=self.system.efg_rotation_so3,
            axis_labels=labels,
        )

    def rotation_pattern(
        self,
        angles_deg: Sequence[float] | np.ndarray,
        *,
        rotation_axis: Sequence[float] = (0.0, 0.0, 1.0),
        b_ext_T: float | Sequence[float] = 10.0,
        initial_direction: Sequence[float] | None = None,
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        rotate: str = "field",
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
    ) -> Dict[str, Any]:
        """
        Computes single-crystal NMR / NQR angular rotation frequencies and intensities across
        `angles_deg` around `rotation_axis` by repeatedly calling `self.system.transitions(...)`.
        """
        return self.system.rotation_pattern(
            angles_deg,
            rotation_axis=rotation_axis,
            b_ext_T=b_ext_T,
            initial_direction=initial_direction,
            b_int_T=b_int_T,
            rotate=rotate,
            coil_direction=coil_direction,
            min_freq_MHz=min_freq_MHz,
        )

    def simulate_plateau_spectrum(
        self,
        spec_or_model: Any,
        *,
        target_m_over_msat: Any = (1, 3),
        b_ext_T: float = 12.0,
        hyperfine_T_per_muB: Any = -10.0,
        probe_geometry: str = "onsite",
        ligand_couplings: Any = None,
        g_tensor: Any = 2.0,
        pinning_field: float | None = None,
        pinning_sublattice: int = 0,
        freqs_MHz: Sequence[float] | np.ndarray | None = None,
        fwhm_MHz: float = 0.25,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Forwards a frustrated-magnet plateau state (`triangular_2d`, `kagome_2d`, or
        `shastry_sutherland_2d`) directly to a site-resolved internal-field NMR spectrum
        using this probe's isotope, quadrupolar `(nu_Q_MHz, eta)`, and orbital shift `K_iso`.
        """
        from .plateaus import simulate_plateau_nmr_spectrum

        if getattr(self.system, "nu_Q_tensor_MHz", None) is not None:
            can_efg = self.canonicalize_efg()
            nuq_val = float(can_efg["nu_Q_MHz"])
            eta_val = float(can_efg["eta_Q"])
        else:
            nuq_val = float(self.system.nu_Q_MHz) if hasattr(self.system, "nu_Q_MHz") else 0.0
            eta_val = float(self.system.eta) if hasattr(self.system, "eta") else 0.0
        k_iso_val = float(np.trace(self.system.knight_tensor) / 3.0)
        return simulate_plateau_nmr_spectrum(
            spec_or_model,
            target_m_over_msat=target_m_over_msat,
            isotope=self.isotope.symbol,
            b_ext_T=b_ext_T,
            hyperfine_T_per_muB=hyperfine_T_per_muB,
            probe_geometry=probe_geometry,
            ligand_couplings=ligand_couplings,
            g_tensor=g_tensor,
            pinning_field=pinning_field,
            pinning_sublattice=pinning_sublattice,
            nu_Q_MHz=nuq_val,
            eta=eta_val,
            K_orbital=k_iso_val,
            freqs_MHz=freqs_MHz,
            fwhm_MHz=fwhm_MHz,
            seed=seed,
            nmr_probe=self,
        )


class ESRProbe:
    """
    Experimental `ESR` / `EPR` forward-probe wrapper accepting either a downfolded
    `ProjectedMultipletResult` (`g_tensor_signed` + `zfs_tensor_meV`), a full multi-level
    `SingleIonResult` (for inter-multiplet THz-ESR), a `ZeroFieldSplittingData` object, or
    explicit `(spin, g_tensor, D_GHz, E_GHz)`.
    """

    def __init__(
        self,
        *,
        spin: float = 0.5,
        g_tensor: np.ndarray | Sequence[float] | float = 2.0023193,
        zfs_D_GHz: float = 0.0,
        zfs_E_GHz: float = 0.0,
        zfs: ZeroFieldSplittingData | None = None,
        coupled_spins: Sequence[CoupledHyperfineSpin] = (),
        source: str = "assumed",
        reference: str | None = None,
    ) -> None:
        self.zfs_data = (
            zfs
            if zfs is not None
            else ZeroFieldSplittingData.from_D_E(
                zfs_D_GHz,
                zfs_E_GHz,
                unit="GHz",
                spin=spin,
                source=source,
                reference=reference,
            )
        )
        self.system = LocalSpinResonanceSystem(
            spin,
            mode="esr",
            g_tensor=g_tensor,
            zfs=self.zfs_data,
            coupled_spins=coupled_spins,
        )

    def rotation_pattern(
        self,
        angles_deg: Sequence[float] | np.ndarray,
        *,
        rotation_axis: Sequence[float] = (0.0, 0.0, 1.0),
        b_ext_T: float | Sequence[float] = 0.35,
        initial_direction: Sequence[float] | None = None,
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        rotate: str = "field",
        temperature_K: float = 4.2,
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
    ) -> Dict[str, Any]:
        return self.system.rotation_pattern(
            angles_deg,
            rotation_axis=rotation_axis,
            b_ext_T=b_ext_T,
            initial_direction=initial_direction,
            b_int_T=b_int_T,
            rotate=rotate,
            temperature_K=temperature_K,
            coil_direction=coil_direction,
            min_freq_MHz=min_freq_MHz,
        )

    @classmethod
    def from_projected_multiplet(
        cls,
        projected: ProjectedMultipletResult,
        *,
        coupled_spins: Sequence[CoupledHyperfineSpin] = (),
    ) -> "ESRProbe":
        od = projected.operator_dictionary
        zfs_obj = ZeroFieldSplittingData.from_projected_multiplet(projected)
        probe = cls.__new__(cls)
        probe.zfs_data = zfs_obj
        probe.system = LocalSpinResonanceSystem(
            od.effective_spin,
            mode="esr",
            g_tensor=od.g_tensor_signed,
            zfs=zfs_obj,
            coupled_spins=coupled_spins,
        )
        return probe

    @classmethod
    def from_full_single_ion(cls, ion_result: SingleIonResult) -> "ESRProbe":
        """Constructs a full-CEF multi-level ESR/THz-ESR probe directly on `SingleIonResult` (`4f^n`!)."""
        from .single_ion import RareEarthJMultipletCEF

        mod = ion_result.model
        if not isinstance(mod, RareEarthJMultipletCEF):
            raise ValueError(
                "from_full_single_ion currently targets 4f RareEarthJMultipletCEF J-manifolds; "
                "use from_projected_multiplet for d^n Fock-space ions."
            )
        probe = cls.__new__(cls)
        probe.zfs_data = None
        h_rel_mhz = (
            mod.H_ion_meV - ion_result.ground_energy_raw_meV * np.eye(mod.dim, dtype=np.complex128)
        ) * MEV_TO_MHZ
        probe.system = LocalSpinResonanceSystem(
            mod.J,
            mode="esr",
            g_tensor=mod.g_J,
            extra_static_H_MHz=h_rel_mhz,
        )
        return probe


class ODMRProbe:
    """
    Optically Detected Magnetic Resonance (`ODMR`) defect quantum-sensor probe (`NV^-` in
    diamond, `V_B^-` in hBN, or custom defect), carrying explicit provenance & convention tags
    and supporting both legacy `population_mode='optical_ms0'` and open-system `OpticalCycleModel`
    Lindblad steady-state / pulsed solvers (`ODMRProbe.from_optical_cycle`).
    """

    def __init__(
        self,
        *,
        spin: float = 1.0,
        zfs_D_GHz: float = 2.870,
        zfs_E_GHz: float = 0.0,
        zfs: ZeroFieldSplittingData | None = None,
        g_tensor: np.ndarray | Sequence[float] | float = 2.0028,
        host_nitrogen: str | None = None,  # "14N", "15N", or None
        optical_polarization: float = 0.85,
        coupled_spins: Sequence[CoupledHyperfineSpin] = (),
        source: str = "assumed",
        reference: str | None = None,
    ) -> None:
        anc = list(coupled_spins)
        preset_prov: Dict[str, ParameterProvenance] = {}
        if host_nitrogen is not None:
            hn = str(host_nitrogen).strip().upper()
            if hn == "14N":
                cs_14n = CoupledHyperfineSpin(
                    spin=1.0,
                    hyperfine_MHz=(-2.70, -2.70, -2.16),
                    gamma_MHz_per_T=3.0777,
                    quadrupole_P_MHz=-4.95,
                    label="14N",
                    source="literature",
                    convention=(
                        "Axial C_3v ground-state ^3A_2 hyperfine + quadrupole in diamond NV^-: "
                        "H_hf/h = A_perp (S_x I_x + S_y I_y) + A_par S_z I_z + P [I_z^2 - I(I+1)/3] - gamma_N B . I "
                        "(A_perp = -2.70 MHz, A_par = -2.16 MHz, P = -4.95 MHz)"
                    ),
                    reference="Felton et al., Phys. Rev. B 79, 075203 (2009); Smeltzer, Childress & Gali, Phys. Rev. A 80, 050302(R) (2009)",
                )
                anc.insert(0, cs_14n)
                preset_prov["host_nitrogen_14N"] = cs_14n.provenance
            elif hn == "15N":
                cs_15n = CoupledHyperfineSpin(
                    spin=0.5,
                    hyperfine_MHz=(3.65, 3.65, 3.03),
                    gamma_MHz_per_T=-4.3173,
                    label="15N",
                    source="literature",
                    convention=(
                        "Axial C_3v ground-state ^3A_2 hyperfine in diamond NV^-: "
                        "H_hf/h = A_perp (S_x I_x + S_y I_y) + A_par S_z I_z - gamma_N B . I "
                        "(A_perp = +3.65 MHz, A_par = +3.03 MHz)"
                    ),
                    reference="Felton et al., Phys. Rev. B 79, 075203 (2009)",
                )
                anc.insert(0, cs_15n)
                preset_prov["host_nitrogen_15N"] = cs_15n.provenance
            else:
                raise ValueError(f"Unsupported host_nitrogen preset {host_nitrogen!r}; use '14N' or '15N'.")

        self.zfs_data = (
            zfs
            if zfs is not None
            else ZeroFieldSplittingData.from_D_E(
                zfs_D_GHz,
                zfs_E_GHz,
                unit="GHz",
                spin=spin,
                source=source,
                reference=reference,
            )
        )
        preset_prov["zfs"] = self.zfs_data.provenance
        preset_prov["g_tensor"] = ParameterProvenance(
            source=source,
            convention="H_Zeeman/h = +(mu_B / h) B . g . S [MHz]",
            reference=reference,
            unit="dimensionless",
        )
        for idx_cs, cs_item in enumerate(anc):
            key_cs = cs_item.label or f"coupled_spin_{idx_cs}"
            preset_prov.setdefault(key_cs, cs_item.provenance)
        self.parameter_provenance: Dict[str, ParameterProvenance] = preset_prov
        self.optical_cycle: Any = None

        self.system = LocalSpinResonanceSystem(
            spin,
            mode="odmr",
            g_tensor=g_tensor,
            zfs=self.zfs_data,
            coupled_spins=anc,
            optical_polarization=optical_polarization,
        )

    def rotation_pattern(
        self,
        angles_deg: Sequence[float] | np.ndarray,
        *,
        rotation_axis: Sequence[float] = (0.0, 0.0, 1.0),
        b_ext_T: float | Sequence[float] = 0.01,
        initial_direction: Sequence[float] | None = None,
        b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
        rotate: str = "field",
        coil_direction: Sequence[float] | None = None,
        min_freq_MHz: float = 1.0e-3,
    ) -> Dict[str, Any]:
        return self.system.rotation_pattern(
            angles_deg,
            rotation_axis=rotation_axis,
            b_ext_T=b_ext_T,
            initial_direction=initial_direction,
            b_int_T=b_int_T,
            rotate=rotate,
            coil_direction=coil_direction,
            min_freq_MHz=min_freq_MHz,
        )

    @classmethod
    def from_optical_cycle(
        cls,
        cycle: Any,
        *,
        optical_polarization: float = 0.85,
    ) -> "ODMRProbe":
        """
        Constructs an `ODMRProbe` backed by a driven-dissipative `OpticalCycleModel` (F14),
        wiring its primary ground electronic manifold and coupled nuclear spins into `probe.system`
        so both `probe.cw_spectrum(...)` (Lindblad steady state) and legacy `probe.system.transitions(...)`
        (`population_mode='optical_ms0'` or `'boltzmann'`) operate on the identical spin Hamiltonian.
        """
        g_man = cycle.ground_manifold
        anc_ground = cycle.coupled_spins_for_manifold(g_man.name)
        probe = cls(
            spin=g_man.spin,
            zfs=g_man.zfs,
            g_tensor=g_man.g_tensor,
            host_nitrogen=None,
            optical_polarization=optical_polarization,
            coupled_spins=anc_ground,
            source=g_man.zfs.source,
            reference=g_man.zfs.reference,
        )
        probe.optical_cycle = cycle
        probe.parameter_provenance.update(cycle.sources)
        return probe

    def cw_spectrum(
        self,
        freqs_MHz: Sequence[float] | np.ndarray,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        laser_rate_per_us: float = 1.0,
        mw_rabi_MHz: float = 0.25,
        coil_direction: Sequence[float] | None = None,
        adiabatic_elimination: bool = False,
        temperature_K: float | None = None,
    ) -> Dict[str, Any]:
        """
        Computes the steady-state CW ODMR spectrum `C(omega) = (I_off - I_on(omega)) / I_off` from
        the underlying `OpticalCycleModel` Lindblad master equation (auto-constructing an `NV^-`-type
        triplet-singlet optical cycle if called on a legacy `ODMRProbe` without `from_optical_cycle`).
        """
        cyc = self.optical_cycle
        if cyc is None:
            from .open_system import OpticalCycleModel

            cyc = OpticalCycleModel.from_odmr_probe_ground_system(self)
            self.optical_cycle = cyc
        return cyc.cw_spectrum(
            freqs_MHz,
            b_ext_T=b_ext_T,
            laser_rate_per_us=laser_rate_per_us,
            mw_rabi_MHz=mw_rabi_MHz,
            coil_direction=coil_direction,
            adiabatic_elimination=adiabatic_elimination,
            temperature_K=temperature_K,
        )

    def run_pulse_protocol(
        self,
        protocol_spec: Mapping[str, Any],
        *,
        b_ext_T: Sequence[float] | None = None,
        coil_direction: Sequence[float] | None = None,
        initial_rho: np.ndarray | None = None,
        adiabatic_elimination: bool | None = None,
        temperature_K: float | None = None,
        state_observables: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Executes a declarative `F16` pulse-sequence specification (`run_pulsed_protocol`) on this probe."""
        from .pulsed_odmr import run_pulsed_protocol

        return run_pulsed_protocol(
            self,
            protocol_spec,
            b_ext_T=b_ext_T,
            coil_direction=coil_direction,
            initial_rho=initial_rho,
            adiabatic_elimination=adiabatic_elimination,
            temperature_K=temperature_K,
            state_observables=state_observables,
        )

    def estimate_sensitivity(
        self,
        *,
        from_result: Mapping[str, Any] | None = None,
        linewidth_MHz: float | None = None,
        contrast: float | None = None,
        count_rate_cps: float = 1.0e5,
        profile: str = "cw_lorentzian",
        coherence_time_us: float | None = None,
        duty_cycle: float = 1.0,
    ) -> Dict[str, Any]:
        """Computes shot-noise-limited magnetic-field sensitivity `eta_B` (`T / sqrt(Hz)`, `F16`) for this probe."""
        from .pulsed_odmr import compute_odmr_sensitivity

        g_iso = float(np.mean(np.diag(self.system.g_tensor)))
        return compute_odmr_sensitivity(
            linewidth_MHz=linewidth_MHz,
            contrast=contrast,
            count_rate_cps=count_rate_cps,
            g_eff=g_iso,
            profile=profile,
            coherence_time_us=coherence_time_us,
            duty_cycle=duty_cycle,
            from_result=from_result,
        )

    @classmethod
    def diamond_nv_minus(
        cls,
        *,
        host_nitrogen: str | None = "14N",
        zfs_E_GHz: float = 0.0,
        stress_GPa: np.ndarray | None = None,
        nv_orientation: int = 0,
        stress_parameters: str | Mapping[str, float] = "experiment",
        zfs: "ZeroFieldSplittingData | None" = None,
        zfs_reference_stress_GPa: np.ndarray | None = None,
    ) -> "ODMRProbe":
        """
        Diamond NV^- (NV frame: z || NV axis). `stress_GPa` (crystal frame, tensile +) adds the ground-state
        spin-stress coupling of NV orientation `nv_orientation` (`equipoise.nv_stress`). A supplied `zfs`
        (e.g. from a DFT supercell) needs `zfs_reference_stress_GPa` when stress is applied, so that only
        the stress increment is added (no double counting).
        """
        ref_nv = "Doherty et al., Phys. Rep. 528, 1 (2013); Felton et al., Phys. Rev. B 79, 075203 (2009)"
        if stress_GPa is None and zfs is None:
            zfs_nv = ZeroFieldSplittingData.from_D_E(
                2.870,
                zfs_E_GHz,
                unit="GHz",
                spin=1.0,
                source="literature",
                convention="Diamond NV^- ^3A_2 ground-state ZFS along C_3v [111]: H_ZFS/h = D (S_z^2 - 2/3) + E (S_x^2 - S_y^2), T ~ 300 K",
                reference=ref_nv,
            )
        else:
            from .nv_stress import stressed_nv_zfs

            zfs_nv = stressed_nv_zfs(
                stress_GPa, nv_orientation, stress_parameters, base_zfs=zfs,
                base_reference_stress_GPa=zfs_reference_stress_GPa, zfs_E_GHz=zfs_E_GHz,
            )
        return cls(
            spin=1.0,
            zfs=zfs_nv,
            g_tensor=2.0028,
            host_nitrogen=host_nitrogen,
            source="literature",
            reference=ref_nv,
        )

    @classmethod
    def hbn_vb_minus(
        cls,
        *,
        zfs_E_GHz: float = 0.050,
        stress_GPa: np.ndarray | None = None,
        spin_stress: Any = None,
        defect_orientation: int = 0,
        zfs: "ZeroFieldSplittingData | None" = None,
        zfs_reference_stress_GPa: np.ndarray | None = None,
    ) -> "ODMRProbe":
        """
        hBN V_B^- (defect frame: z || c). `stress_GPa` (host frame z || c, x || a; tensile +) needs
        `spin_stress` (`spin_stress.hbn_vb_defect(coefficients)`, e.g. fitted to DFT); a supplied `zfs`
        needs `zfs_reference_stress_GPa` so that only the stress increment is added.
        """
        ref_vb = "Gottscholl et al., Nat. Mater. 19, 540 (2020)"
        from .spin_stress import stressed_ground_zfs

        zfs_vb = stressed_ground_zfs(
            spin=1.0, zfs_D_GHz=3.470, zfs_E_GHz=zfs_E_GHz, stress_GPa=stress_GPa, spin_stress=spin_stress,
            orientation=defect_orientation, ground_zfs=zfs, ground_zfs_reference_stress_GPa=zfs_reference_stress_GPa,
            reference=ref_vb,
        )
        if zfs_vb is None:
            zfs_vb = ZeroFieldSplittingData.from_D_E(
                3.470,
                zfs_E_GHz,
                unit="GHz",
                spin=1.0,
                source="literature",
                convention="hBN V_B^- ^3A_2' ground-state ZFS along c-axis: H_ZFS/h = D (S_z^2 - 2/3) + E (S_x^2 - S_y^2), T ~ 300 K",
                reference=ref_vb,
            )
        return cls(
            spin=1.0,
            zfs=zfs_vb,
            g_tensor=2.000,
            host_nitrogen=None,
            source="literature",
            reference=ref_vb,
        )


# ============================================================================
# 5. Fixed-Frame Quadrupolar Canonicalization, NQR Internal-Field Fitting,
#    Empirical Lineshape Kernels, and Distributed T_1 / Stretched T_2 Analysis
# ============================================================================


def canonicalize_quadrupole_frame(
    nu_Q_MHz: float,
    eta_fixed: float,
    *,
    frame_so3: np.ndarray | Sequence[Sequence[float]] | None = None,
    axis_labels: Tuple[str, str, str] = ("x", "y", "z"),
) -> Dict[str, Any]:
    r"""
    Maps a **fixed-frame** nuclear electric quadrupole parameterization `(nu_Q_MHz, eta_fixed)`
    — where the analysis basis `frame_so3 = [e_x, e_y, e_z]` was kept fixed without sorting
    `|V_zz| >= |V_yy| >= |V_xx|` and `eta_fixed = (V_xx - V_yy) / V_zz` was allowed to take **any
    real value** in `(-inf, +inf)` (avoiding discontinuous eigenvector jumps across `eta = 0` or
    `eta = +-1` during DFT sweeps and NQR fits!) — onto the standard canonical NQR Principal Axis
    System (`|V_ZZ| >= |V_YY| >= |V_XX|`, `eta_Q in [0, 1]`, `det(R_pas) == +1`).

    Exact algebraic invariance:
      In the fixed frame `(e_x, e_y, e_z)`,
        `H_Q / h = (nu_Q / 6) [3 I_z^2 - I(I+1) + eta_fixed (I_x^2 - I_y^2)]`
      corresponds to the traceless diagonal tensor
        `q_x = -(nu_Q / 2) (1 - eta_fixed)`, `q_y = -(nu_Q / 2) (1 + eta_fixed)`, `q_z = +nu_Q`,
      satisfying `q_x + q_y + q_z == 0` and `(q_x - q_y) / q_z == eta_fixed` for all `eta_fixed in R`.
      Permuting `(x, y, z) -> (X, Y, Z)` by `P in SO(3)` preserves `H_Q` (and `H_Q + H_Z(B)`)
      identically to machine precision (`< 10^-14 MHz`), while transforming any field vector
      `B_fixed` expressed in the fixed frame via `B_canonical_pas = P^T @ B_fixed`.
    """
    nu_q = float(nu_Q_MHz)
    eta_f = float(eta_fixed)
    if frame_so3 is None:
        r_fix = np.eye(3, dtype=np.float64)
    else:
        r_fix = np.asarray(frame_so3, dtype=np.float64).reshape(3, 3)
        if float(np.max(np.abs(r_fix.T @ r_fix - np.eye(3)))) > 1.0e-8 or abs(
            float(np.linalg.det(r_fix)) - 1.0
        ) > 1.0e-8:
            raise ValueError("frame_so3 must belong to SO(3) (R^T R = I, det R = +1).")
        r_fix = r_fix.copy()

    labels = (str(axis_labels[0]), str(axis_labels[1]), str(axis_labels[2]))
    q_fixed = np.array(
        [
            -0.5 * nu_q * (1.0 - eta_f),
            -0.5 * nu_q * (1.0 + eta_f),
            nu_q,
        ],
        dtype=np.float64,
    )
    q_ten_cryst = r_fix @ np.diag(q_fixed) @ r_fix.T

    if abs(nu_q) <= 1.0e-15 and float(np.max(np.abs(q_fixed))) <= 1.0e-15:
        return {
            "input_nu_Q_MHz": nu_q,
            "input_eta_fixed": eta_f,
            "fixed_principal_values_MHz": (0.0, 0.0, 0.0),
            "nu_Q_MHz": 0.0,
            "nu_Q_signed_MHz": 0.0,
            "eta_Q": 0.0,
            "canonical_principal_values_MHz": (0.0, 0.0, 0.0),
            "R_fixed_so3": r_fix,
            "permutation_so3": np.eye(3, dtype=np.float64),
            "R_pas_so3": r_fix.copy(),
            "canonical_to_fixed_axis_map": {"V_xx": labels[0], "V_yy": labels[1], "V_zz": labels[2]},
            "fixed_to_canonical_axis_map": {labels[0]: "V_xx", labels[1]: "V_yy", labels[2]: "V_zz"},
            "axes_swapped_xy": False,
            "principal_axis_reassigned_z": False,
            "nu_Q_tensor_MHz": q_ten_cryst,
        }

    ord_abs = [int(i) for i in np.argsort(np.abs(q_fixed), kind="stable")]
    ix, iy, iz = ord_abs[0], ord_abs[1], ord_abs[2]
    p_mat = np.zeros((3, 3), dtype=np.float64)
    p_mat[ix, 0] = 1.0
    p_mat[iy, 1] = 1.0
    p_mat[iz, 2] = 1.0
    if float(np.linalg.det(p_mat)) < 0.0:
        p_mat[:, 0] *= -1.0

    qx, qy, qz = float(q_fixed[ix]), float(q_fixed[iy]), float(q_fixed[iz])
    eta_can = 0.0 if abs(qz) <= 1.0e-15 else float(max(0.0, min(1.0, (qx - qy) / qz)))
    r_pas = r_fix @ p_mat

    can_to_fix = {"V_xx": labels[ix], "V_yy": labels[iy], "V_zz": labels[iz]}
    fix_to_can = {labels[ix]: "V_xx", labels[iy]: "V_yy", labels[iz]: "V_zz"}

    return {
        "input_nu_Q_MHz": nu_q,
        "input_eta_fixed": eta_f,
        "fixed_principal_values_MHz": (float(q_fixed[0]), float(q_fixed[1]), float(q_fixed[2])),
        "nu_Q_MHz": abs(qz),
        "nu_Q_signed_MHz": qz,
        "eta_Q": eta_can,
        "canonical_principal_values_MHz": (qx, qy, qz),
        "R_fixed_so3": r_fix,
        "permutation_so3": p_mat,
        "R_pas_so3": r_pas,
        "canonical_to_fixed_axis_map": can_to_fix,
        "fixed_to_canonical_axis_map": fix_to_can,
        "axes_swapped_xy": bool(ix != 0 or iy != 1),
        "principal_axis_reassigned_z": bool(iz != 2),
        "nu_Q_tensor_MHz": q_ten_cryst,
    }


def extract_empirical_lineshape_kernel(
    freqs_MHz: Sequence[float] | np.ndarray,
    signal: Sequence[float] | np.ndarray,
    *,
    peak_window_MHz: Tuple[float, float] | None = None,
    baseline_windows_MHz: Sequence[Tuple[float, float]] | None = None,
    baseline_half_offset_MHz: Tuple[float, float] | None = None,
    width_stretch: float = 1.0,
    grid_step_MHz: float = 0.001,
    clip_negative: bool = True,
) -> Dict[str, Any]:
    """
    Extracts an area-normalized (`integral == 1.0`) empirical paramagnetic NQR/NMR lineshape kernel
    `K(Delta f)` centered at `Delta f = 0` from an observed reference frequency sweep `(freqs_MHz, signal)`.

    Steps:
      1. Restricts to `peak_window_MHz` (if provided) and locates the peak center `f_peak_MHz` by a
         3-point parabolic vertex refinement around the discrete maximum.
      2. Estimates the background baseline as the median over `baseline_windows_MHz` (or symmetric
         flank windows `[f_peak +- hi, f_peak +- lo]` when `baseline_half_offset_MHz=(lo, hi)` is given).
      3. Subtracts the baseline, optionally clips negative wing noise (`clip_negative=True`), applies
         horizontal width stretching `Delta f -> width_stretch * Delta f`, and resamples onto a uniform
         offset grid of spacing `grid_step_MHz` normalized to unit area.
    """
    f_arr = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(signal, dtype=np.float64).reshape(-1)
    if f_arr.size != y_arr.size or f_arr.size < 5:
        raise ValueError("freqs_MHz and signal must have matching length >= 5.")
    if float(width_stretch) <= 0.0 or float(grid_step_MHz) <= 0.0:
        raise ValueError("width_stretch and grid_step_MHz must be strictly positive.")

    order = np.argsort(f_arr)
    f_arr = f_arr[order]
    y_arr = y_arr[order]

    if peak_window_MHz is not None:
        lo_p, hi_p = float(peak_window_MHz[0]), float(peak_window_MHz[1])
        mask_p = (f_arr >= lo_p) & (f_arr <= hi_p)
        if int(np.sum(mask_p)) < 3:
            raise ValueError(f"Fewer than 3 points fall inside peak_window_MHz={peak_window_MHz}.")
        f_win = f_arr[mask_p]
        y_win = y_arr[mask_p]
    else:
        f_win = f_arr
        y_win = y_arr

    i_max = int(np.argmax(y_win))
    if 0 < i_max < (f_win.size - 1):
        # Quadratic Lagrange vertex interpolation through (i_max - 1, i_max, i_max + 1)
        x0, x1, x2 = float(f_win[i_max - 1]), float(f_win[i_max]), float(f_win[i_max + 1])
        y0, y1, y2 = float(y_win[i_max - 1]), float(y_win[i_max]), float(y_win[i_max + 1])
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a_quad = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom if abs(denom) > 1e-18 else 0.0
        b_quad = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom if abs(denom) > 1e-18 else 0.0
        if a_quad < -1.0e-15:
            f_peak = -b_quad / (2.0 * a_quad)
            f_peak = max(x0, min(x2, f_peak))
        else:
            f_peak = x1
    else:
        f_peak = float(f_win[i_max])

    baseline = 0.0
    if baseline_windows_MHz is not None and len(baseline_windows_MHz) > 0:
        b_mask = np.zeros_like(f_arr, dtype=bool)
        for bw_lo, bw_hi in baseline_windows_MHz:
            b_mask |= (f_arr >= float(bw_lo)) & (f_arr <= float(bw_hi))
        if np.any(b_mask):
            baseline = float(np.median(y_arr[b_mask]))
    elif baseline_half_offset_MHz is not None:
        d_lo, d_hi = float(baseline_half_offset_MHz[0]), float(baseline_half_offset_MHz[1])
        df_abs = np.abs(f_arr - f_peak)
        b_mask = (df_abs >= d_lo) & (df_abs <= d_hi)
        if np.any(b_mask):
            baseline = float(np.median(y_arr[b_mask]))

    y_sub = y_win - baseline
    if clip_negative:
        y_sub = np.maximum(0.0, y_sub)

    stretch = float(width_stretch)
    df_stretched = (f_win - f_peak) * stretch
    step = float(grid_step_MHz)
    half_span = max(abs(float(df_stretched[0])), abs(float(df_stretched[-1])))
    n_half = max(4, int(math.ceil(half_span / step)))
    offset_grid = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    k_vals = np.interp(offset_grid, df_stretched, y_sub, left=0.0, right=0.0)
    area = float(np.sum(k_vals) * step)
    if area <= 1.0e-15:
        raise ValueError("Empirical lineshape kernel has zero positive area after baseline subtraction.")
    k_vals = k_vals / area

    return {
        "peak_center_MHz": float(f_peak),
        "baseline_subtracted": float(baseline),
        "width_stretch": stretch,
        "grid_step_MHz": step,
        "offset_freqs_MHz": offset_grid,
        "kernel_density_per_MHz": k_vals,
    }


def fit_spectrum_scale_and_baseline(
    freqs_MHz: Sequence[float] | np.ndarray,
    observed_signal: Sequence[float] | np.ndarray,
    model_signal: Sequence[float] | np.ndarray,
    *,
    fit_window_MHz: Tuple[float, float] | None = None,
    baseline_order: int = 0,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Fits an overall amplitude `scale` and polynomial background `sum_{k=0}^{baseline_order} c_k u^k`
    (`u = (f - f_mid) / half_width`) to match `model_signal` against `observed_signal` within
    `fit_window_MHz` via exact weighted linear least squares.

    Reports both raw residual RMS (`rms_raw`), flat-baseline RMS (`flat_line_rms`), model peak
    height above baseline (`model_peak_height`), and peak-normalized RMS (`rms_over_peak_height`).
    """
    f_arr = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
    y_obs = np.asarray(observed_signal, dtype=np.float64).reshape(-1)
    y_mod = np.asarray(model_signal, dtype=np.float64).reshape(-1)
    if not (f_arr.size == y_obs.size == y_mod.size) or f_arr.size < 3:
        raise ValueError("freqs_MHz, observed_signal, and model_signal must have matching length >= 3.")
    b_ord = int(baseline_order)
    if b_ord < -1 or b_ord > 4:
        raise ValueError("baseline_order must be in [-1, 4] (-1 disables baseline offset).")

    if fit_window_MHz is not None:
        mask = (f_arr >= float(fit_window_MHz[0])) & (f_arr <= float(fit_window_MHz[1]))
    else:
        mask = np.ones_like(f_arr, dtype=bool)
    if int(np.sum(mask)) < max(3, b_ord + 2):
        raise ValueError("Insufficient points inside fit_window_MHz for linear scale+baseline fit.")

    fw = f_arr[mask]
    yw = y_obs[mask]
    mw = y_mod[mask]
    if weights is not None:
        ww = np.maximum(0.0, np.asarray(weights, dtype=np.float64).reshape(-1)[mask])
    else:
        ww = np.ones_like(fw)
    w_sum = float(np.sum(ww))
    if w_sum <= 1.0e-15:
        raise ValueError("Total weight in fit_window_MHz must be positive.")
    sw = np.sqrt(ww)

    f_mid = 0.5 * float(fw[0] + fw[-1])
    f_half = max(1.0e-9, 0.5 * float(fw[-1] - fw[0]))
    u_win = (fw - f_mid) / f_half
    u_all = (f_arr - f_mid) / f_half

    cols_win = [mw] + [u_win ** k for k in range(b_ord + 1)]
    cols_all = [y_mod] + [u_all ** k for k in range(b_ord + 1)]
    design_win = np.column_stack(cols_win)
    design_all = np.column_stack(cols_all)

    coeffs, _, _, _ = np.linalg.lstsq(design_win * sw[:, None], yw * sw, rcond=None)
    scale = float(coeffs[0])
    base_coeffs = [float(c) for c in coeffs[1:]]

    fitted_all = design_all @ coeffs
    fitted_win = design_win @ coeffs
    base_win = (design_win[:, 1:] @ coeffs[1:]) if b_ord >= 0 else np.zeros_like(fw)
    resid_win = yw - fitted_win

    rms_raw = math.sqrt(float(np.sum(ww * resid_win * resid_win)) / w_sum)
    mean_yw = float(np.sum(ww * yw)) / w_sum
    flat_rms = math.sqrt(float(np.sum(ww * (yw - mean_yw) ** 2)) / w_sum)
    model_component_win = scale * mw
    peak_height = float(np.max(model_component_win) - np.min(model_component_win))
    if peak_height <= 1.0e-15:
        peak_height = abs(float(np.max(np.abs(model_component_win))))
    rms_norm = rms_raw / peak_height if peak_height > 1.0e-15 else float("inf")
    r2 = 1.0 - (rms_raw * rms_raw) / (flat_rms * flat_rms) if flat_rms > 1.0e-15 else 0.0

    return {
        "scale": scale,
        "baseline_coeffs": base_coeffs,
        "fitted_signal": fitted_all,
        "fitted_window_mask": mask,
        "baseline_window_signal": base_win,
        "rms_raw": rms_raw,
        "flat_line_rms": flat_rms,
        "model_peak_height": peak_height,
        "rms_over_peak_height": rms_norm,
        "r_squared": r2,
    }


def simulate_nqr_internal_field_spectrum(
    freqs_MHz: Sequence[float] | np.ndarray,
    *,
    isotope: str | None = None,
    spin: float | None = None,
    gamma_MHz_per_T: float | None = None,
    nu_Q_MHz: float = 0.0,
    eta_fixed: float = 0.0,
    nu_Q_tensor_MHz: np.ndarray | None = None,
    efg_rotation: np.ndarray | None = None,
    b_int_T: Sequence[float] = (0.0, 0.0, 0.0),
    components: Sequence[Tuple[float, Sequence[float]]] | None = None,
    field_spread_sigma: float = 0.0,
    n_field_quadrature: int = 17,
    eta_sigma: float = 0.0,
    n_eta_quadrature: int = 11,
    frequency_exponent: float = 0.0,
    fwhm_MHz: float = 0.10,
    lineshape: str = "lorentzian",
    empirical_kernel: Mapping[str, Any] | None = None,
    min_freq_MHz: float = 0.1,
) -> Dict[str, Any]:
    """
    Simulates a zero-external-field NQR / internal-field NMR frequency spectrum across `freqs_MHz`
    by exact `(2I + 1) x (2I + 1)` diagonalization of
      `H / h = (nu_Q / 6) [3 I_z^2 - I(I + 1) + eta_fixed (I_x^2 - I_y^2)] - gamma B_int . I`
    (or full Cartesian `nu_Q_tensor_MHz`), supporting:
      - Unclamped fixed-frame `eta_fixed in (-inf, +inf)` (smooth across `eta = 0` without PAS axis swaps!),
      - Multi-component internal-field mixtures `components = [(weight, B_int_vec_T), ...]`
        (e.g. commensurate / incommensurate SDW sublattices or zero-field + magnetic-half mixtures),
      - Gaussian fractional internal-field amplitude spread `(1 + field_spread_sigma * z) B_int` (`z ~ N(0, 1)`),
      - Gaussian fixed-frame asymmetry distribution `eta_fixed + eta_sigma * z` (`z ~ N(0, 1)`),
      - Powder RF pickup averaging `(1/3) (|<a|I_x|b>|^2 + |<a|I_y|b>|^2 + |<a|I_z|b>|^2) * f^{frequency_exponent}`,
      - Broadening by Lorentzian, Gaussian, or an empirical lineshape kernel (`extract_empirical_lineshape_kernel`).
    """
    if isotope is not None:
        iso_obj = get_nuclear_isotope(isotope)
        s_val = float(iso_obj.spin if spin is None else spin)
        g_val = float(iso_obj.gamma_MHz_per_T if gamma_MHz_per_T is None else gamma_MHz_per_T)
    else:
        if spin is None or gamma_MHz_per_T is None:
            raise ValueError("Provide either `isotope` or both `spin` and `gamma_MHz_per_T`.")
        s_val = float(spin)
        g_val = float(gamma_MHz_per_T)

    comp_list: List[Tuple[float, np.ndarray]] = (
        [(float(w), np.asarray(bv, dtype=np.float64).reshape(3)) for w, bv in components]
        if components is not None
        else [(1.0, np.asarray(b_int_T, dtype=np.float64).reshape(3))]
    )

    # Uniform Gaussian quadrature nodes z ~ N(0, 1) on [-3, +3] (avoids Gauss-Hermite comb gaps when sigma >= FWHM)
    def _gauss_nodes_weights(sigma_val: float, n_pts: int) -> List[Tuple[float, float]]:
        if abs(float(sigma_val)) <= 1.0e-12 or int(n_pts) <= 1:
            return [(0.0, 1.0)]
        n_q = max(3, int(n_pts))
        z_grid = np.linspace(-3.0, 3.0, n_q, dtype=np.float64)
        w_grid = np.exp(-0.5 * z_grid * z_grid)
        w_grid /= float(np.sum(w_grid))
        return [(float(z), float(w)) for z, w in zip(z_grid, w_grid)]

    eta_quad = _gauss_nodes_weights(eta_sigma, n_eta_quadrature)
    fld_quad = _gauss_nodes_weights(field_spread_sigma, n_field_quadrature)

    f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
    spec = np.zeros_like(f_grid, dtype=np.float64)
    emp_pad = 0.0
    if empirical_kernel is not None:
        k_off_tmp = np.asarray(empirical_kernel["offset_freqs_MHz"], dtype=np.float64).reshape(-1)
        if k_off_tmp.size > 0:
            emp_pad = max(abs(float(k_off_tmp[0])), abs(float(k_off_tmp[-1])))
    stick_margin = max(2.5, 20.0 * abs(float(fwhm_MHz)), emp_pad + 0.5)
    f_lo_stick = float(np.min(f_grid)) - stick_margin
    f_hi_stick = float(np.max(f_grid)) + stick_margin

    # Fast stick-binning + FFT/discrete convolution when an empirical kernel or dense ensemble is used
    sticks_f: List[float] = []
    sticks_w: List[float] = []

    # Pre-decompose explicit nu_Q_tensor_MHz when eta_sigma > 0 so eta broadening applies to tensor inputs too (V16-236)
    q_ten_pas_r: np.ndarray | None = None
    q_ten_qz: float = 0.0
    q_ten_eta0: float = 0.0
    if nu_Q_tensor_MHz is not None and float(eta_sigma) > 0.0:
        q_raw_sym = np.asarray(nu_Q_tensor_MHz, dtype=np.float64).reshape(3, 3)
        q_raw_sym = 0.5 * (q_raw_sym + q_raw_sym.T)
        q_raw_sym = q_raw_sym - (float(np.trace(q_raw_sym)) / 3.0) * np.eye(3)
        ev_q, vc_q = np.linalg.eigh(q_raw_sym)
        ord_q = np.argsort(np.abs(ev_q), kind="stable")
        qx0, qy0, qz0 = float(ev_q[ord_q[0]]), float(ev_q[ord_q[1]]), float(ev_q[ord_q[2]])
        r_q = vc_q[:, ord_q].copy()
        if float(np.linalg.det(r_q)) < 0.0:
            r_q[:, 0] *= -1.0
        q_ten_pas_r = r_q
        q_ten_qz = qz0
        q_ten_eta0 = 0.0 if abs(qz0) <= 1.0e-15 else float((qx0 - qy0) / qz0)

    for z_eta, w_eta in eta_quad:
        eta_cur = float(eta_fixed) + float(eta_sigma) * z_eta
        if q_ten_pas_r is not None:
            eta_t_cur = q_ten_eta0 + float(eta_sigma) * z_eta
            q_diag_cur = np.diag(
                [-0.5 * q_ten_qz * (1.0 - eta_t_cur), -0.5 * q_ten_qz * (1.0 + eta_t_cur), q_ten_qz]
            )
            q_ten_cur: np.ndarray | None = q_ten_pas_r @ q_diag_cur @ q_ten_pas_r.T
        else:
            q_ten_cur = nu_Q_tensor_MHz
        sys_cur = LocalSpinResonanceSystem(
            s_val,
            mode="nmr",
            gamma_MHz_per_T=g_val,
            nu_Q_MHz=nu_Q_MHz if nu_Q_tensor_MHz is None else None,
            eta=eta_cur,
            nu_Q_tensor_MHz=q_ten_cur,
            efg_rotation=efg_rotation,
        )
        for comp_w, b_base in comp_list:
            b_norm = float(np.linalg.norm(b_base))
            cur_fld_quad = fld_quad if b_norm > 1.0e-12 else [(0.0, 1.0)]
            for z_f, w_f in cur_fld_quad:
                wt_tot = float(w_eta) * float(comp_w) * float(w_f)
                if wt_tot <= 1.0e-15:
                    continue
                b_cur = (1.0 + float(field_spread_sigma) * z_f) * b_base
                trs = sys_cur.transitions(
                    b_int_T=b_cur,
                    min_freq_MHz=min_freq_MHz,
                    frequency_exponent=frequency_exponent,
                )
                for tr in trs:
                    fc = tr["freq_MHz"]
                    if f_lo_stick <= fc <= f_hi_stick:
                        sticks_f.append(fc)
                        sticks_w.append(wt_tot * tr["intensity"])

    sf_arr = np.asarray(sticks_f, dtype=np.float64)
    sw_arr = np.asarray(sticks_w, dtype=np.float64)

    if empirical_kernel is not None:
        k_off = np.asarray(empirical_kernel["offset_freqs_MHz"], dtype=np.float64).reshape(-1)
        k_val = np.asarray(empirical_kernel["kernel_density_per_MHz"], dtype=np.float64).reshape(-1)
        step = float(empirical_kernel.get("grid_step_MHz", k_off[1] - k_off[0]))
        pad = max(abs(float(k_off[0])), abs(float(k_off[-1]))) + 10.0 * step
        g_min = float(np.min(f_grid)) - pad
        g_max = float(np.max(f_grid)) + pad
        n_bins = max(16, int(math.ceil((g_max - g_min) / step)) + 1)
        fine_f = g_min + np.arange(n_bins, dtype=np.float64) * step
        stick_hist = np.zeros(n_bins, dtype=np.float64)
        if sf_arr.size > 0:
            pos = (sf_arr - g_min) / step
            i0 = np.floor(pos).astype(np.int64)
            frac = pos - i0
            valid0 = (i0 >= 0) & (i0 < n_bins)
            valid1 = (i0 + 1 >= 0) & (i0 + 1 < n_bins)
            np.add.at(stick_hist, i0[valid0], sw_arr[valid0] * (1.0 - frac[valid0]))
            np.add.at(stick_hist, (i0 + 1)[valid1], sw_arr[valid1] * frac[valid1])
        # Convolve stick histogram with kernel (k_off centered around 0)
        i_zero = int(np.argmin(np.abs(k_off)))
        conv_full = np.convolve(stick_hist, k_val, mode="full")
        conv_aligned = conv_full[i_zero : i_zero + n_bins]
        spec = np.interp(f_grid, fine_f, conv_aligned, left=0.0, right=0.0)
    else:
        ls = str(lineshape).strip().lower()
        if ls not in ("lorentzian", "gaussian"):
            raise ValueError(
                f"Unknown lineshape {lineshape!r}; expected 'lorentzian' or 'gaussian'."
            )
        hwhm = 0.5 * max(1.0e-9, float(fwhm_MHz))
        sigma_g = max(1.0e-9, float(fwhm_MHz)) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        if sf_arr.size > 0:
            # Chunked vectorized evaluation to keep memory small even for 10,000+ sticks
            chunk = 512
            for start in range(0, sf_arr.size, chunk):
                df_mat = f_grid[:, None] - sf_arr[None, start : start + chunk]
                w_sub = sw_arr[start : start + chunk]
                if ls == "gaussian":
                    prof = np.exp(-0.5 * (df_mat / sigma_g) ** 2) / (
                        sigma_g * math.sqrt(2.0 * math.pi)
                    )
                else:
                    prof = (hwhm / math.pi) / (df_mat * df_mat + hwhm * hwhm)
                spec += prof @ w_sub

    return {
        "freqs_MHz": f_grid,
        "intensity": spec,
        "stick_freqs_MHz": sf_arr,
        "stick_weights": sw_arr,
        "canonical_efg": canonicalize_quadrupole_frame(
            nu_Q_MHz,
            eta_fixed,
            frame_so3=efg_rotation,
        )
        if nu_Q_tensor_MHz is None
        else None,
    }


def _optimal_1d_injective_sq_error(obs_sorted: np.ndarray, pred_sorted: np.ndarray) -> Tuple[float, List[int]]:
    """
    Exact O(K * M) dynamic program minimizing `sum_{i=0}^{K-1} (obs_sorted[i] - pred_sorted[p_i])^2`
    over strictly increasing indices `0 <= p_0 < p_1 < ... < p_{K-1} < M` (when `M >= K`), or
    nearest-neighbor matching when `M < K`.
    """
    k_len = int(obs_sorted.size)
    m_len = int(pred_sorted.size)
    if m_len == 0:
        return float("inf"), []
    if m_len < k_len:
        idxs = [int(np.argmin(np.abs(pred_sorted - f_o))) for f_o in obs_sorted]
        err = float(np.sum((obs_sorted - pred_sorted[idxs]) ** 2))
        return err, idxs

    dp = np.full((k_len + 1, m_len + 1), np.inf, dtype=np.float64)
    choice = np.zeros((k_len + 1, m_len + 1), dtype=np.int64)
    dp[0, :] = 0.0
    for i in range(1, k_len + 1):
        f_i = float(obs_sorted[i - 1])
        for j in range(i, m_len - (k_len - i) + 1):
            skip_cost = dp[i, j - 1]
            take_cost = dp[i - 1, j - 1] + (f_i - float(pred_sorted[j - 1])) ** 2
            if take_cost <= skip_cost:
                dp[i, j] = take_cost
                choice[i, j] = 1
            else:
                dp[i, j] = skip_cost
                choice[i, j] = 0

    matched: List[int] = []
    i_c, j_c = k_len, m_len
    while i_c > 0 and j_c > 0:
        if choice[i_c, j_c] == 1:
            matched.append(j_c - 1)
            i_c -= 1
            j_c -= 1
        else:
            j_c -= 1
    matched.reverse()
    return float(dp[k_len, m_len]), matched


def _nelder_mead_minimize(
    fn: Any,
    x0: np.ndarray,
    step: np.ndarray,
    *,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    max_iter: int = 160,
    tol: float = 1.0e-7,
) -> Tuple[np.ndarray, float]:
    """Bounded Nelder-Mead (`fitting.nelder_mead_minimize`), returning `(x_best, f_best)`."""
    from .fitting import nelder_mead_minimize  # fitting imports this module

    res = nelder_mead_minimize(fn, x0, step, bounds=(bounds_lo, bounds_hi), max_iter=max_iter, tol=tol)
    return res.x, res.fun


def fit_nqr_internal_field(
    observed_freqs_MHz: Sequence[float] | np.ndarray,
    *,
    isotope: str,
    nu_Q_MHz: float = 0.0,
    eta_fixed: float = 0.0,
    nu_Q_tensor_MHz: np.ndarray | None = None,
    efg_or_v_tensor: Any = None,
    efg_unit: str = "hartree_au",
    rescale_to_obs_freq_MHz: float | None = None,
    gamma_MHz_per_T_override: float | None = None,
    fixed_angles_deg: Tuple[float, float] | None = None,
    fixed_direction: Sequence[float] | None = None,
    field_bounds_T: Tuple[float, float] = (0.0, 5.0),
    min_relative_intensity: float = 0.02,
    min_freq_MHz: float | None = None,
    enforce_distinct_transitions: bool = True,
    n_angle_starts: int = 24,
) -> Dict[str, Any]:
    """
    Inverts an internal hyperfine magnetic field `B_int` (`field_T` and polar/azimuthal angles
    `(theta_deg, phi_deg)` in the EFG principal frame) from observed Zeeman-split NQR transition
    frequencies `observed_freqs_MHz` in pure Python + NumPy (generalizing `NQR35Sim` to arbitrary
    quadrupolar spin `I >= 1`).

    Supports:
      - Direct fixed-frame `(nu_Q_MHz, eta_fixed)` (`eta_fixed in R`), `nu_Q_tensor_MHz`, or an
        `EFGSiteData` / raw `3 x 3` EFG tensor with optional `rescale_to_obs_freq_MHz` calibration.
      - 1D field-magnitude fit when `fixed_angles_deg=(theta_deg, phi_deg)` (in EFG PAS) or
        `fixed_direction=(ux, uy, uz)` (in crystal frame) is supplied, or full 3D `(B, theta, phi)`
        inversion via deterministic spherical Fibonacci multi-start + Nelder-Mead simplex polish.
    """
    obs_arr = np.sort(np.asarray(observed_freqs_MHz, dtype=np.float64).reshape(-1))
    if obs_arr.size < 1:
        raise ValueError("observed_freqs_MHz must contain at least 1 observed NQR line.")

    if efg_or_v_tensor is not None:
        probe = NMRProbe.from_efg(
            efg_or_v_tensor,
            isotope,
            unit=efg_unit,
            rescale_to_obs_freq_MHz=rescale_to_obs_freq_MHz,
            gamma_MHz_per_T_override=gamma_MHz_per_T_override,
        )
    else:
        probe = NMRProbe(
            isotope,
            nu_Q_MHz=nu_Q_MHz,
            eta=eta_fixed,
            nu_Q_tensor_MHz=nu_Q_tensor_MHz,
            gamma_MHz_per_T_override=gamma_MHz_per_T_override,
        )

    can_efg = probe.canonicalize_efg()
    r_pas = np.asarray(can_efg["R_pas_so3"], dtype=np.float64).reshape(3, 3)
    f_cut = float(min_freq_MHz) if min_freq_MHz is not None else max(0.05, 0.35 * float(obs_arr[0]))
    b_lo, b_hi = max(0.0, float(field_bounds_T[0])), max(1.0e-4, float(field_bounds_T[1]))

    def _dir_pas_to_cryst(th_rad: float, ph_rad: float) -> np.ndarray:
        u_pas = np.array(
            [
                math.sin(th_rad) * math.cos(ph_rad),
                math.sin(th_rad) * math.sin(ph_rad),
                math.cos(th_rad),
            ],
            dtype=np.float64,
        )
        return r_pas @ u_pas

    def _eval_b_cryst(b_cryst: np.ndarray) -> Tuple[float, List[Dict[str, float]], List[int]]:
        trs = probe.transitions(b_int_T=b_cryst, min_freq_MHz=f_cut)
        if not trs:
            return 1.0e12, [], []
        max_int = max(tr["intensity"] for tr in trs)
        thr = float(min_relative_intensity) * max(max_int, 1.0e-15)
        active = [tr for tr in trs if tr["intensity"] >= thr]
        if not active:
            active = trs
        active.sort(key=lambda d: d["freq_MHz"])
        pred_f = np.array([tr["freq_MHz"] for tr in active], dtype=np.float64)
        if enforce_distinct_transitions:
            sq_err, idxs = _optimal_1d_injective_sq_error(obs_arr, pred_f)
        else:
            idxs = [int(np.argmin(np.abs(pred_f - f_o))) for f_o in obs_arr]
            sq_err = float(np.sum((obs_arr - pred_f[idxs]) ** 2))
        return sq_err, active, idxs

    # Rough field scale guess from observed splitting vs gyromagnetic ratio
    gam_abs = max(1.0e-3, abs(probe.system.gamma_MHz_per_T))
    split_span = max(0.02, float(obs_arr[-1] - obs_arr[0]))
    b_guess0 = min(0.8 * b_hi, max(b_lo + 1.0e-3, 0.35 * split_span / gam_abs))

    if fixed_direction is not None or fixed_angles_deg is not None:
        if fixed_direction is not None:
            u_c = np.asarray(fixed_direction, dtype=np.float64).reshape(3)
            un = float(np.linalg.norm(u_c))
            if un <= 1.0e-15:
                raise ValueError("fixed_direction must be non-zero.")
            u_cryst = u_c / un
            u_pas_fixed = r_pas.T @ u_cryst
            th_deg_out = math.degrees(math.acos(max(-1.0, min(1.0, float(u_pas_fixed[2])))))
            ph_deg_out = math.degrees(math.atan2(float(u_pas_fixed[1]), float(u_pas_fixed[0]))) % 360.0
        else:
            assert fixed_angles_deg is not None
            th_deg_out = float(fixed_angles_deg[0])
            ph_deg_out = float(fixed_angles_deg[1])
            u_cryst = _dir_pas_to_cryst(math.radians(th_deg_out), math.radians(ph_deg_out))

        # Coarse 1D scan across the full user field_bounds_T + golden-section refinement
        b_lin = np.linspace(b_lo, b_hi, 128)
        b_extra = [b_guess0, float(obs_arr[0]) / gam_abs]
        b_extra_valid = [bv for bv in b_extra if b_lo <= bv <= b_hi]
        b_grid = np.unique(np.concatenate([b_lin, np.asarray(b_extra_valid, dtype=np.float64)]))
        errs = [_eval_b_cryst(float(b_v) * u_cryst)[0] for b_v in b_grid]
        i_min = int(np.argmin(errs))
        a_b = float(b_grid[max(0, i_min - 1)])
        c_b = float(b_grid[min(b_grid.size - 1, i_min + 1)])
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        for _ in range(48):
            x1 = c_b - gr * (c_b - a_b)
            x2 = a_b + gr * (c_b - a_b)
            if _eval_b_cryst(x1 * u_cryst)[0] < _eval_b_cryst(x2 * u_cryst)[0]:
                c_b = x2
            else:
                a_b = x1
        best_b = 0.5 * (a_b + c_b)
        best_b_vec = best_b * u_cryst
    else:
        # 3D global multi-start over first octant of canonical PAS (D_2h + time-reversal symmetry maps
        # every (Bx, By, Bz) to (|Bx|, |By|, |Bz|) with identical spectrum) spanning full field_bounds_T (V16-230).
        alt_fields_T: List[float] = []
        fit_warnings: List[str] = []
        dirs_all, _ = fibonacci_sphere_directions(max(120, int(n_angle_starts) * 6))
        dirs_oct = [u_p for u_p in dirs_all if u_p[0] >= -1.0e-9 and u_p[1] >= -1.0e-9 and u_p[2] >= -1.0e-9]
        # Always include canonical PAS axes, face diagonals, and body diagonal
        _canon_dirs = [
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0),
            np.array([1.0, 0.0, 1.0], dtype=np.float64) / math.sqrt(2.0),
            np.array([0.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(2.0),
            np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0),
        ]
        dirs_oct.extend(_canon_dirs)
        if len(dirs_oct) < 20:
            th_g = np.linspace(0.05, 0.5 * math.pi, 5)
            ph_g = np.linspace(0.0, 0.5 * math.pi, 5)
            dirs_oct.extend(
                np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)], dtype=np.float64)
                for th in th_g
                for ph in ph_g
            )

        b_lo_pos = max(b_lo, 0.02)
        b_hi_pos = max(b_hi, b_lo_pos * 1.1)
        b_log = np.geomspace(b_lo_pos, b_hi_pos, 13)
        b_lin_s = np.linspace(b_lo, b_hi, 19)
        b_extra_s = [bv for bv in (0.5 * b_guess0, b_guess0, 1.8 * b_guess0) if b_lo <= bv <= b_hi]
        b_seeds_arr = np.unique(np.concatenate([b_log, b_lin_s, np.asarray(b_extra_s, dtype=np.float64)]))
        # Thin seeds that are nearly identical
        b_seeds: List[float] = []
        for bv in b_seeds_arr:
            if not b_seeds or (float(bv) - b_seeds[-1]) > 0.025 * max(0.15, b_seeds[-1]):
                b_seeds.append(float(bv))

        candidates: List[Tuple[float, np.ndarray]] = []
        for u_p in dirs_oct:
            th0 = math.acos(max(-1.0, min(1.0, float(u_p[2]))))
            ph0 = math.atan2(max(0.0, float(u_p[1])), max(0.0, float(u_p[0])))
            u_cr = r_pas @ u_p
            for bs in b_seeds:
                err_s = _eval_b_cryst(bs * u_cr)[0]
                candidates.append((err_s, np.array([bs, th0, ph0], dtype=np.float64)))
        candidates.sort(key=lambda t: t[0])

        lo_3d = np.array([b_lo, 0.0, -0.25 * math.pi], dtype=np.float64)
        hi_3d = np.array([b_hi, 0.75 * math.pi, 0.75 * math.pi], dtype=np.float64)

        def _obj3(x_vec: np.ndarray) -> float:
            b_m, th_r, ph_r = float(x_vec[0]), float(x_vec[1]), float(x_vec[2])
            return _eval_b_cryst(b_m * _dir_pas_to_cryst(th_r, ph_r))[0]

        # Select up to 36 diverse starting points (avoiding refining duplicates from the exact same basin)
        diverse_starts: List[np.ndarray] = []
        for _, x_cand in candidates:
            if len(diverse_starts) >= 36:
                break
            is_dup = False
            for x_prev in diverse_starts:
                if (
                    abs(float(x_cand[0] - x_prev[0])) < 0.05 * max(0.1, float(x_prev[0]))
                    and abs(float(x_cand[1] - x_prev[1])) < 0.16
                    and abs(float(x_cand[2] - x_prev[2])) < 0.20
                ):
                    is_dup = True
                    break
            if not is_dup:
                diverse_starts.append(x_cand)

        refined_sols: List[Tuple[float, np.ndarray]] = []
        for x_start in diverse_starts:
            step_3d = np.array([max(0.01, 0.14 * float(x_start[0])), 0.18, 0.22], dtype=np.float64)
            x_opt, f_opt = _nelder_mead_minimize(
                _obj3,
                x_start,
                step_3d,
                bounds_lo=lo_3d,
                bounds_hi=hi_3d,
                max_iter=360,
                tol=1.0e-10,
            )
            refined_sols.append((float(f_opt), x_opt))
        refined_sols.sort(key=lambda t: t[0])

        # Second multi-start polish if residual is still noticeable
        if math.sqrt(max(0.0, refined_sols[0][0]) / float(obs_arr.size)) > 5.0e-3:
            best_b0 = float(refined_sols[0][1][0])
            b_pass2 = np.unique(
                np.clip(
                    np.concatenate([
                        np.linspace(b_lo, b_hi, 13),
                        np.asarray([0.80, 0.90, 1.10, 1.25], dtype=np.float64) * best_b0,
                    ]),
                    b_lo,
                    b_hi,
                )
            )
            cands2: List[Tuple[float, np.ndarray]] = []
            for u_p in dirs_oct[::max(1, len(dirs_oct) // 16)]:
                th0 = math.acos(max(-1.0, min(1.0, float(u_p[2]))))
                ph0 = math.atan2(max(0.0, float(u_p[1])), max(0.0, float(u_p[0])))
                u_cr = r_pas @ u_p
                for bs in b_pass2:
                    err_s = _eval_b_cryst(float(bs) * u_cr)[0]
                    cands2.append((err_s, np.array([float(bs), th0, ph0], dtype=np.float64)))
            cands2.sort(key=lambda t: t[0])
            for _, x_start in cands2[:18]:
                step_3d = np.array([max(0.01, 0.12 * float(x_start[0])), 0.16, 0.20], dtype=np.float64)
                x_opt, f_opt = _nelder_mead_minimize(
                    _obj3,
                    x_start,
                    step_3d,
                    bounds_lo=lo_3d,
                    bounds_hi=hi_3d,
                    max_iter=420,
                    tol=1.0e-10,
                )
                refined_sols.append((float(f_opt), x_opt))
            refined_sols.sort(key=lambda t: t[0])

        best_err, best_x = refined_sols[0]
        best_b = float(best_x[0])
        th_deg_out = math.degrees(float(best_x[1]))
        ph_deg_out = math.degrees(float(best_x[2])) % 360.0
        best_b_vec = best_b * _dir_pas_to_cryst(float(best_x[1]), float(best_x[2]))

        # Detect distinct-magnitude ambiguous solutions with comparable RMS residual
        best_rms_est = math.sqrt(max(0.0, best_err) / float(obs_arr.size))
        rms_thresh = max(0.03, 3.0 * best_rms_est)
        for f_alt, x_alt in refined_sols[1:]:
            rms_alt = math.sqrt(max(0.0, f_alt) / float(obs_arr.size))
            if rms_alt > rms_thresh:
                continue
            b_alt = float(x_alt[0])
            if abs(b_alt - best_b) > 0.03 * max(best_b, b_alt, 0.05):
                if not any(abs(b_alt - b_prev) <= 0.03 * max(b_alt, b_prev, 0.05) for b_prev in alt_fields_T):
                    alt_fields_T.append(b_alt)

    sq_err_final, active_final, matched_idxs = _eval_b_cryst(best_b_vec)
    rms_mhz = math.sqrt(sq_err_final / float(obs_arr.size))
    b_pas_vec = r_pas.T @ best_b_vec
    matched_freqs = [float(active_final[idx]["freq_MHz"]) for idx in matched_idxs]

    if fixed_angles_deg is not None or fixed_direction is not None:
        alt_fields_T = []
        fit_warnings = []
    converged = rms_mhz <= 0.05
    is_unique = len(alt_fields_T) == 0
    if not converged:
        msg_conv = (
            f"fit_nqr_internal_field: large RMS frequency residual ({rms_mhz:.4f} MHz > 0.05 MHz); "
            "fit may not have converged to the global optimum."
        )
        fit_warnings.append(msg_conv)
        warnings.warn(msg_conv, UserWarning, stacklevel=2)
    if not is_unique:
        alt_str = ", ".join(f"{bv:.4f} T" for bv in alt_fields_T)
        msg_amb = (
            f"fit_nqr_internal_field: ambiguous internal field magnitude — best {best_b:.4f} T "
            f"(rms {rms_mhz:.4f} MHz), alternative solution(s) with comparable residual at [{alt_str}]."
        )
        fit_warnings.append(msg_amb)
        warnings.warn(msg_amb, UserWarning, stacklevel=2)

    return {
        "isotope": probe.isotope.symbol,
        "nu_Q_MHz": float(can_efg["nu_Q_MHz"]),
        "eta_Q": float(can_efg["eta_Q"]),
        "field_T": best_b,
        "theta_pas_deg": th_deg_out,
        "phi_pas_deg": ph_deg_out,
        "b_int_pas_T": b_pas_vec,
        "b_int_crystal_T": best_b_vec,
        "observed_freqs_MHz": obs_arr,
        "alternative_fields_T": alt_fields_T,
        "is_unique": is_unique,
        "converged": converged,
        "warnings": fit_warnings,
        "matched_predicted_freqs_MHz": np.array(matched_freqs, dtype=np.float64),
        "rms_freq_error_MHz": rms_mhz,
        "active_transitions": active_final,
    }


# Precomputed 16-point Gauss-Hermite nodes/weights for log-normal 1/T_1 distributions (pure NumPy)
_GH16_Z, _GH16_W_RAW = np.polynomial.hermite.hermgauss(16)
_GH16_W = _GH16_W_RAW / math.sqrt(math.pi)


def evaluate_t1_recovery_master_curve(
    x_scaled: Sequence[float] | np.ndarray,
    modes: Sequence[Mapping[str, float] | Tuple[float, float]],
    *,
    lognormal_sigma: float = 0.0,
) -> np.ndarray:
    """
    Evaluates the normalized spin-lattice relaxation deviation master curve
      `g(x; sigma) = < sum_m w_m exp(-lambda_m * x * e^{sigma z}) >_{z ~ N(0, 1)}`
    at dimensionless delay `x = t / T_1 = W_0 * t` using 16-point Gauss-Hermite quadrature.
    """
    x_arr = np.asarray(x_scaled, dtype=np.float64).reshape(-1)
    rates_l: List[float] = []
    weights_l: List[float] = []
    for m in modes:
        if isinstance(m, Mapping):
            rates_l.append(float(m["rate_multiplier"]))
            weights_l.append(float(m["weight"]))
        else:
            rates_l.append(float(m[0]))
            weights_l.append(float(m[1]))
    r_vec = np.asarray(rates_l, dtype=np.float64)
    w_vec = np.asarray(weights_l, dtype=np.float64)
    w_sum = float(np.sum(w_vec))
    if w_sum > 1.0e-15:
        w_vec = w_vec / w_sum

    sig = max(0.0, float(lognormal_sigma))
    if sig <= 1.0e-12:
        return np.exp(-np.outer(x_arr, r_vec)) @ w_vec
    w_nodes = np.exp(math.sqrt(2.0) * sig * _GH16_Z)
    exps = np.exp(-np.einsum("i,j,k->ijk", x_arr, r_vec, w_nodes))
    return np.einsum("ijk,j,k->i", exps, w_vec, _GH16_W)


def fit_nmr_t1_recovery(
    delays_s: Sequence[float] | np.ndarray,
    signal: Sequence[float] | np.ndarray,
    *,
    modes: Sequence[Mapping[str, float] | Tuple[float, float]] | None = None,
    isotope: str | None = None,
    spin: float | None = None,
    resonance_type: str = "nmr_central",
    eta: float = 0.0,
    weights: Sequence[float] | np.ndarray | None = None,
    fit_lognormal_sigma: bool = False,
    fixed_lognormal_sigma: float = 0.0,
    sigma_max: float = 1.2,
) -> Dict[str, Any]:
    """
    Fits an experimental NMR or NQR inversion/saturation-recovery curve
      `M(t) = M_inf - c * g(t / T_1; sigma)`
    to exact magnetic-dipole Redfield multi-exponential normal modes `g(x; sigma)` in pure NumPy
    (porting `previousNMR/relaxfit.py` & `t1_distribution.py`).

    `modes` may be passed explicitly as `[{"rate_multiplier": lam_m, "weight": w_m}, ...]` (from
    `LocalSpinResonanceSystem.spin_lattice_relaxation_modes`) or `[(lam_m, w_m), ...]`, or generated
    automatically from `isotope` / `spin` and `resonance_type` (`"nmr_central"`, `"nqr_1nuQ"`,
    `"nqr_2nuQ"`, `"nqr_3nuQ"`).
    """
    t_arr = np.asarray(delays_s, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(signal, dtype=np.float64).reshape(-1)
    if t_arr.size != y_arr.size or t_arr.size < 4:
        raise ValueError("delays_s and signal must have matching length >= 4.")
    if np.any(t_arr < 0.0):
        raise ValueError("delays_s must be non-negative.")

    if weights is not None:
        wt_arr = np.maximum(0.0, np.asarray(weights, dtype=np.float64).reshape(-1))
    else:
        wt_arr = np.ones_like(t_arr)
    sw = np.sqrt(wt_arr)

    if modes is None:
        if isotope is not None:
            s_val = get_nuclear_isotope(isotope).spin
        elif spin is not None:
            s_val = float(spin)
        else:
            s_val = 0.5
        rtype = str(resonance_type).strip().lower()
        m_nqr_line = re.fullmatch(r"nqr_(\d+)nuq", rtype)
        if rtype not in ("nmr_central", "nmr", "nqr") and m_nqr_line is None:
            raise ValueError(
                f"Unknown resonance_type {resonance_type!r}; expected 'nmr_central', 'nmr', 'nqr', or 'nqr_<n>nuQ'."
            )
        if rtype.startswith("nqr"):
            if s_val < 1.0 - 1.0e-9:
                raise ValueError(
                    f"NQR resonance_type={resonance_type!r} requires nuclear spin I >= 1 (got I={s_val})."
                )
            sys_m = LocalSpinResonanceSystem(s_val, mode="nmr", nu_Q_MHz=6.0, eta=float(eta))
            w_zf = np.linalg.eigvalsh(sys_m.hamiltonian_MHz(b_ext_T=(0.0, 0.0, 0.0)))
            # Group zero-field eigenstates into energy-ordered Kramers doublets (or distinct levels for integer I)
            # so NQR line n joins adjacent doublets n and n + 1 without counting forbidden sum lines (X7-3).
            e_clusters: List[List[int]] = []
            for idx_e in range(w_zf.size):
                if not e_clusters or abs(float(w_zf[idx_e] - w_zf[e_clusters[-1][0]])) > 1.0e-3:
                    e_clusters.append([idx_e])
                else:
                    e_clusters[-1].append(idx_e)
            n_avail = max(0, len(e_clusters) - 1)
            if n_avail < 1:
                raise ValueError(
                    f"No distinct zero-field NQR transitions available for nuclear spin I={s_val}, eta={eta}."
                )
            if m_nqr_line is not None:
                n_req = int(m_nqr_line.group(1))
                if n_req < 1 or n_req > n_avail:
                    raise ValueError(
                        f"Requested NQR line {resonance_type!r} does not exist for nuclear spin I={s_val} "
                        f"(valid NQR lines: 1..{n_avail})."
                    )
                harm_idx = n_req - 1
            else:
                harm_idx = n_avail - 1
            resolved_modes = sys_m.spin_lattice_relaxation_modes(
                level_low=e_clusters[harm_idx][0],
                level_high=e_clusters[harm_idx + 1][0],
            )["modes"]
        else:
            sys_m = LocalSpinResonanceSystem(s_val, mode="nmr", gamma_MHz_per_T=10.0)
            resolved_modes = sys_m.spin_lattice_relaxation_modes(b_ext_T=(0.0, 0.0, 10.0))["modes"]
    else:
        resolved_modes = [
            {"rate_multiplier": float(m["rate_multiplier"]), "weight": float(m["weight"])}
            if isinstance(m, Mapping)
            else {"rate_multiplier": float(m[0]), "weight": float(m[1])}
            for m in modes
        ]

    t_pos = t_arr[t_arr > 0.0]
    t_min = float(np.min(t_pos)) if t_pos.size > 0 else 1.0e-4
    t_max = max(float(np.max(t_arr)), t_min * 10.0)
    w_lo = 0.05 / t_max
    w_hi = 20.0 / t_min

    def _solve_at_sigma(sig_val: float) -> Tuple[float, float, float, float]:
        def _eval_w(w_rate: float) -> Tuple[float, np.ndarray]:
            g_vec = evaluate_t1_recovery_master_curve(t_arr * w_rate, resolved_modes, lognormal_sigma=sig_val)
            mat = np.column_stack([np.ones_like(g_vec), -g_vec])
            co, _, _, _ = np.linalg.lstsq(mat * sw[:, None], y_arr * sw, rcond=None)
            res = y_arr - mat @ co
            return float(np.sum(wt_arr * res * res)), co

        w_grid = np.exp(np.linspace(math.log(w_lo), math.log(w_hi), 180))
        q_vals = [_eval_w(float(wv))[0] for wv in w_grid]
        idx_b = int(np.argmin(q_vals))
        a_w = float(w_grid[max(0, idx_b - 1)])
        b_w = float(w_grid[min(w_grid.size - 1, idx_b + 1)])
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        for _ in range(56):
            c1 = b_w - gr * (b_w - a_w)
            c2 = a_w + gr * (b_w - a_w)
            if _eval_w(c1)[0] < _eval_w(c2)[0]:
                b_w = c2
            else:
                a_w = c1
        w_best = 0.5 * (a_w + b_w)
        chi2_best, co_best = _eval_w(w_best)
        return chi2_best, float(co_best[0]), float(co_best[1]), w_best

    if fit_lognormal_sigma:
        s_coarse = np.linspace(0.0, max(0.05, float(sigma_max)), 25)
        c_coarse = np.array([_solve_at_sigma(float(sv))[0] for sv in s_coarse], dtype=np.float64)
        j0 = int(np.argmin(c_coarse))
        s_fine = np.linspace(
            float(s_coarse[max(0, j0 - 1)]),
            float(s_coarse[min(s_coarse.size - 1, j0 + 1)]),
            33,
        )
        c_fine = np.array([_solve_at_sigma(float(sv))[0] for sv in s_fine], dtype=np.float64)
        jf = int(np.argmin(c_fine))
        best_sig = float(s_fine[jf])
        chi2_min, m_inf, amp_c, w_opt = _solve_at_sigma(best_sig)
        dof = max(1, int(t_arr.size) - 4)
        chi2_scale = max(1.0e-18, chi2_min / float(dof))
        ok_1s = s_fine[(c_fine - chi2_min) / chi2_scale <= 1.0]
        sig_err = (
            (best_sig - float(np.min(ok_1s)), float(np.max(ok_1s)) - best_sig)
            if ok_1s.size > 0
            else (0.0, 0.0)
        )
    else:
        best_sig = max(0.0, float(fixed_lognormal_sigma))
        chi2_min, m_inf, amp_c, w_opt = _solve_at_sigma(best_sig)
        dof = max(1, int(t_arr.size) - 3)
        sig_err = (0.0, 0.0)

    # Estimate 1-sigma uncertainty on 1/T_1 from full multi-parameter Gauss-Newton covariance (J^T J)^{-1} s^2
    chi2_scale = max(1.0e-18, chi2_min / float(dof))
    g_fit = evaluate_t1_recovery_master_curve(t_arr * w_opt, resolved_modes, lognormal_sigma=best_sig)
    dw = max(1.0e-7, 1.0e-4 * w_opt)
    g_p = evaluate_t1_recovery_master_curve(t_arr * (w_opt + dw), resolved_modes, lognormal_sigma=best_sig)
    g_m = evaluate_t1_recovery_master_curve(t_arr * max(1.0e-12, w_opt - dw), resolved_modes, lognormal_sigma=best_sig)
    dg_dw = (g_p - g_m) / ((w_opt + dw) - max(1.0e-12, w_opt - dw))
    j_cols = [np.ones_like(t_arr), -g_fit, -amp_c * dg_dw]
    if fit_lognormal_sigma and best_sig > 1.0e-6:
        dsig = max(1.0e-4, 1.0e-2 * best_sig)
        g_sp = evaluate_t1_recovery_master_curve(t_arr * w_opt, resolved_modes, lognormal_sigma=best_sig + dsig)
        g_sm = evaluate_t1_recovery_master_curve(
            t_arr * w_opt, resolved_modes, lognormal_sigma=max(0.0, best_sig - dsig)
        )
        dg_ds = (g_sp - g_sm) / ((best_sig + dsig) - max(0.0, best_sig - dsig))
        j_cols.append(-amp_c * dg_ds)
    j_mat = np.column_stack(j_cols) * sw[:, None]
    jtj = j_mat.T @ j_mat
    try:
        cov_mat = chi2_scale * np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        cov_mat = chi2_scale * np.linalg.pinv(jtj)
    w_err = math.sqrt(max(1.0e-30, float(cov_mat[2, 2])))
    if fit_lognormal_sigma and cov_mat.shape[0] >= 4:
        sig_se_cov = math.sqrt(max(1.0e-30, float(cov_mat[3, 3])))
        sig_err = (sig_se_cov, sig_se_cov)
    y_fit = m_inf - amp_c * g_fit
    t1_s = 1.0 / w_opt
    t1_err_s = w_err / (w_opt * w_opt)
    sat_frac = amp_c / m_inf if abs(m_inf) > 1.0e-15 else 0.0

    return {
        "T1_s": t1_s,
        "T1_err_s": t1_err_s,
        "rate_1_over_T1_s_inv": w_opt,
        "rate_err_s_inv": w_err,
        "M_inf": m_inf,
        "amplitude_c": amp_c,
        "saturation_fraction": sat_frac,
        "lognormal_sigma": best_sig,
        "lognormal_sigma_err_asym": sig_err,
        "chi2": chi2_min,
        "reduced_chi2": chi2_min / float(dof),
        "modes": resolved_modes,
        "fitted_signal": y_fit,
        "universal_x": t_arr * w_opt,
        "universal_deviation": (m_inf - y_arr) / amp_c if abs(amp_c) > 1.0e-15 else np.zeros_like(y_arr),
    }


def fit_nmr_t2_decay(
    two_tau: Sequence[float] | np.ndarray | Sequence[Tuple[Sequence[float], Sequence[float]]],
    signal: Sequence[float] | np.ndarray | None = None,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    beta_grid: Sequence[float] | np.ndarray | None = None,
    n_t2_grid: int = 320,
) -> Dict[str, Any]:
    """
    Fits spin-echo `T_2` decay(s) `y(2 tau) = A exp(-(2 tau / T_2)^beta)` for both single-exponential
    (`beta = 1`) and stretched/compressed exponential (`beta` profiled on `beta_grid`) in pure NumPy
    (porting `previousNMR/t2_twopulse.py`, including inverse-variance + Birge-ratio error inflation
    when multiple repeat decay tuples `[(two_tau_1, signal_1), (two_tau_2, signal_2), ...]` are passed).
    """
    repeats: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if signal is not None:
        x_a = np.asarray(two_tau, dtype=np.float64).reshape(-1)
        y_a = np.asarray(signal, dtype=np.float64).reshape(-1)
        w_a = (
            np.maximum(0.0, np.asarray(weights, dtype=np.float64).reshape(-1))
            if weights is not None
            else np.ones_like(x_a)
        )
        repeats.append((x_a, y_a, w_a))
    else:
        for item in two_tau:  # type: ignore[union-attr]
            if len(item) == 3:
                x_i, y_i, w_i = item  # type: ignore[misc]
                repeats.append(
                    (
                        np.asarray(x_i, dtype=np.float64).reshape(-1),
                        np.asarray(y_i, dtype=np.float64).reshape(-1),
                        np.maximum(0.0, np.asarray(w_i, dtype=np.float64).reshape(-1)),
                    )
                )
            else:
                x_i, y_i = item  # type: ignore[misc]
                xa = np.asarray(x_i, dtype=np.float64).reshape(-1)
                ya = np.asarray(y_i, dtype=np.float64).reshape(-1)
                repeats.append((xa, ya, np.ones_like(xa)))

    if not repeats or any(x.size != y.size or x.size < 3 for x, y, _ in repeats):
        raise ValueError("Each T2 decay trace must have matching length >= 3.")

    all_x = np.concatenate([x for x, _, _ in repeats])
    x_pos = all_x[all_x > 0.0]
    x_min = float(np.min(x_pos)) if x_pos.size > 0 else 1.0e-4
    x_max = max(float(np.max(all_x)), x_min * 10.0)
    t2_grid = np.exp(np.linspace(math.log(0.1 * x_min), math.log(10.0 * x_max), max(64, int(n_t2_grid))))
    betas = (
        np.asarray(beta_grid, dtype=np.float64).reshape(-1)
        if beta_grid is not None
        else np.linspace(0.4, 2.0, 81, dtype=np.float64)
    )

    def _profile_single_trace(x_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray) -> Tuple[float, float, float]:
        # Single exponential beta == 1.0: coarse grid start + full 2-parameter Gauss-Newton + covariance
        e_mat = np.exp(-x_tr[None, :] / t2_grid[:, None])
        denom = np.maximum(1.0e-30, (e_mat * e_mat * w_tr[None, :]).sum(axis=1))
        amp_grid = (e_mat * (w_tr * y_tr)[None, :]).sum(axis=1) / denom
        chi_v = (((y_tr[None, :] - amp_grid[:, None] * e_mat) ** 2) * w_tr[None, :]).sum(axis=1)
        j_best = int(np.argmin(chi_v))
        a_cur = float(amp_grid[j_best])
        k_cur = 1.0 / float(t2_grid[j_best])
        sw_tr = np.sqrt(w_tr)

        for _ in range(25):
            e_v = np.exp(-k_cur * x_tr)
            res_v = y_tr - a_cur * e_v
            j_2 = np.column_stack([e_v, -a_cur * x_tr * e_v]) * sw_tr[:, None]
            step, _, _, _ = np.linalg.lstsq(j_2, res_v * sw_tr, rcond=None)
            a_new = a_cur + float(step[0])
            k_new = max(1.0e-15, k_cur + float(step[1]))
            if abs(a_new - a_cur) <= 1.0e-12 * max(1.0, abs(a_cur)) and abs(k_new - k_cur) <= 1.0e-12 * max(1.0, abs(k_cur)):
                a_cur, k_cur = a_new, k_new
                break
            a_cur, k_cur = a_new, k_new

        e_v = np.exp(-k_cur * x_tr)
        res_v = y_tr - a_cur * e_v
        dof_1 = max(1, int(x_tr.size) - 2)
        s2 = float(np.sum(w_tr * res_v * res_v)) / float(dof_1)
        j_2 = np.column_stack([e_v, -a_cur * x_tr * e_v]) * sw_tr[:, None]
        jtj = j_2.T @ j_2
        try:
            cov_2 = s2 * np.linalg.inv(jtj)
        except np.linalg.LinAlgError:
            cov_2 = s2 * np.linalg.pinv(jtj)
        rate_err = math.sqrt(max(1.0e-30, float(cov_2[1, 1])))
        return k_cur, rate_err, a_cur

    single_fits = [_profile_single_trace(x, y, w) for x, y, w in repeats]
    rates_rep = np.array([f[0] for f in single_fits], dtype=np.float64)
    errs_rep = np.array([f[1] for f in single_fits], dtype=np.float64)
    inv_var = 1.0 / (errs_rep * errs_rep)
    rate_comb = float(np.sum(inv_var * rates_rep) / np.sum(inv_var))
    rate_se = float(1.0 / math.sqrt(float(np.sum(inv_var))))
    birge_ratio = 1.0
    if len(repeats) > 1:
        birge_ratio = math.sqrt(
            float(np.sum(((rates_rep - rate_comb) ** 2) * inv_var)) / float(len(repeats) - 1)
        )
        rate_se *= max(1.0, birge_ratio)

    # Joint stretched-exponential profile over (betas, t2_grid) with per-trace amplitude A_k
    chi_mat = np.zeros((betas.size, t2_grid.size), dtype=np.float64)
    for i_b, b_val in enumerate(betas):
        c_tot = np.zeros(t2_grid.size, dtype=np.float64)
        for x_tr, y_tr, w_tr in repeats:
            e_mat = np.exp(-((x_tr[None, :] / t2_grid[:, None]) ** float(b_val)))
            denom = np.maximum(1.0e-30, (e_mat * e_mat * w_tr[None, :]).sum(axis=1))
            amp = (e_mat * (w_tr * y_tr)[None, :]).sum(axis=1) / denom
            c_tot += (((y_tr[None, :] - amp[:, None] * e_mat) ** 2) * w_tr[None, :]).sum(axis=1)
        chi_mat[i_b] = c_tot

    i0, j0 = np.unravel_index(int(np.argmin(chi_mat)), chi_mat.shape)
    c0 = float(chi_mat[i0, j0])
    n_pts_tot = int(all_x.size)
    n_rep = len(repeats)
    dof_st = max(1, n_pts_tot - 2 - n_rep)
    t2_st = float(t2_grid[j0])
    beta_st = float(betas[i0])

    # Nonlinear least-squares (Levenberg-Marquardt) refinement of (T2, beta, A_0..A_{R-1})
    # followed by exact Gauss-Newton covariance standard errors (V16-231).
    amps_st_arr = np.zeros(n_rep, dtype=np.float64)
    for ir, (x_tr, y_tr, w_tr) in enumerate(repeats):
        e_vec = np.exp(-((np.maximum(0.0, x_tr) / t2_st) ** beta_st))
        amps_st_arr[ir] = float(np.sum(w_tr * y_tr * e_vec) / max(1.0e-30, float(np.sum(w_tr * e_vec * e_vec))))

    def _eval_st_res_jac(t2_v: float, beta_v: float, a_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        res_list: List[np.ndarray] = []
        jac_rows: List[np.ndarray] = []
        for ir, (x_tr, y_tr, w_tr) in enumerate(repeats):
            sw_r = np.sqrt(w_tr)
            u = np.maximum(0.0, x_tr) / t2_v
            u_b = np.power(u, beta_v)
            e_r = np.exp(-u_b)
            a_r = float(a_vec[ir])
            res_r = (y_tr - a_r * e_r) * sw_r
            res_list.append(res_r)
            j_r = np.zeros((x_tr.size, 2 + n_rep), dtype=np.float64)
            j_r[:, 0] = (a_r * e_r * (beta_v / t2_v) * u_b) * sw_r
            log_u = np.where(u > 1.0e-30, np.log(np.maximum(u, 1.0e-30)), 0.0)
            j_r[:, 1] = (-a_r * e_r * u_b * log_u) * sw_r
            j_r[:, 2 + ir] = e_r * sw_r
            jac_rows.append(j_r)
        r_all = np.concatenate(res_list)
        j_all = np.vstack(jac_rows)
        return float(np.dot(r_all, r_all)), r_all, j_all

    c_cur, r_cur, j_cur = _eval_st_res_jac(t2_st, beta_st, amps_st_arr)
    lam_lm = 1.0e-4
    for _lm in range(25):
        jtj_st = j_cur.T @ j_cur
        g_st = j_cur.T @ r_cur
        diag_s = np.maximum(1.0e-12, np.diag(jtj_st))
        try:
            delta_p = np.linalg.solve(jtj_st + lam_lm * np.diag(diag_s), g_st)
        except np.linalg.LinAlgError:
            delta_p = np.linalg.pinv(jtj_st + lam_lm * np.diag(diag_s)) @ g_st
        t2_try = max(1.0e-12, t2_st + float(delta_p[0]))
        beta_try = float(np.clip(beta_st + float(delta_p[1]), 0.05, 10.0))
        a_try = amps_st_arr + delta_p[2:]
        c_try, r_try, j_try = _eval_st_res_jac(t2_try, beta_try, a_try)
        if c_try < c_cur:
            rel_impr = (c_cur - c_try) / max(1.0e-30, c_cur)
            t2_st, beta_st, amps_st_arr = t2_try, beta_try, a_try
            c_cur, r_cur, j_cur = c_try, r_try, j_try
            lam_lm = max(1.0e-9, lam_lm * 0.3)
            if rel_impr < 1.0e-12:
                break
        else:
            lam_lm = min(1.0e6, lam_lm * 5.0)

    c0 = c_cur
    s2_st = max(1.0e-30, c0 / float(dof_st))
    jtj_final = j_cur.T @ j_cur
    try:
        cov_st = s2_st * np.linalg.inv(jtj_final)
    except np.linalg.LinAlgError:
        cov_st = s2_st * np.linalg.pinv(jtj_final)
    t2_st_err = math.sqrt(max(1.0e-30, float(cov_st[0, 0])))
    beta_st_err = math.sqrt(max(1.0e-30, float(cov_st[1, 1])))

    amps_st: List[float] = [float(a) for a in amps_st_arr]
    fitted_traces: List[np.ndarray] = [
        float(amps_st_arr[ir]) * np.exp(-((np.maximum(0.0, x_tr) / t2_st) ** beta_st))
        for ir, (x_tr, _, _) in enumerate(repeats)
    ]

    if rate_comb > 1.0e-15:
        single_t2_val = 1.0 / rate_comb
        single_t2_err = rate_se / (rate_comb * rate_comb)
        t2_unbounded = rate_comb <= 1.5 * rate_se
    else:
        single_t2_val = float("inf")
        single_t2_err = float("inf")
        t2_unbounded = True
    if t2_unbounded:
        warnings.warn(
            f"fit_nmr_t2_decay: fitted single-exponential decay rate ({rate_comb:.4g} +- {rate_se:.4g}) "
            "is consistent with zero (T2 has no finite upper bound; only a lower bound is constrained).",
            UserWarning,
            stacklevel=2,
        )

    return {
        "single_exp_T2": single_t2_val,
        "single_exp_T2_err": single_t2_err,
        "single_exp_T2_unbounded": t2_unbounded,
        "single_exp_rate_1_over_T2": rate_comb,
        "single_exp_rate_err": rate_se,
        "birge_ratio": birge_ratio,
        "stretched_T2": t2_st,
        "stretched_T2_err": t2_st_err,
        "stretched_beta": beta_st,
        "stretched_beta_err": beta_st_err,
        "stretched_amplitudes": amps_st,
        "reduced_chi2": c0 / float(dof_st),
        "n_repeats": len(repeats),
        "fitted_signal": fitted_traces[0] if signal is not None else fitted_traces,
    }
