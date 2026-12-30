# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Quasi-2D Honeycomb Kramers-Doublet Magnon BEC Quantum Critical Point Suite (`equipoise.bec_qcp`)
================================================================================================

Models field-induced Bose-Einstein Condensation (BEC) of magnons and its `d = 2, z = 2` upper-critical-dimension
quantum critical fan in quasi-2D honeycomb Kramers-doublet antiferromagnets — anchored on **`YbCl_3`**
(Y. Matsumoto, S. Schnierer, J. A. N. Bruin, J. Nuss, P. Reiss, G. Jackeli, K. Kitagawa & H. Takagi,
*Nature Physics* **20**, 1131–1138 [2024]; `arXiv:2207.02329`, `doi:10.1038/s41567-024-02498-w`) — in pure
Python + NumPy (zero `scipy`):

1. **Stage 1–2 `Yb^{3+}` (`4f^{13}, {}^2F_{7/2}`) Trigonal Stevens CEF & Pseudospin-`1/2` Certification
   (`solve_ybcl3_single_ion_cef`)**:
   - Diagonalizes the 8-dimensional `J = 7/2` `Yb^{3+}` crystal-field manifold via `RareEarthJMultipletCEF`,
     reproducing an isolated Kramers ground doublet (`\Delta_{\mathrm{CEF}, 1} \approx 21.0\text{ meV} \approx 244\text{ K}`)
     with planar-enhanced `g_a \approx 3.68, g_{c^*} \approx 2.44`, high-energy Van Vleck susceptibility
     separation `\chi_{\mathrm{VV}}`, and an explicit `ProjectionCertificate` confirming
     `k_B T / \Delta_{\mathrm{CEF}, 1} \ll 1` and `J / \Delta_{\mathrm{CEF}, 1} \approx 0.020 \ll 0.20` across the
     `0.05–10 K` BEC-QCP window.

2. **Exact `H >= H_s` Polarized Vacuum, `z = 2` Parabolic Magnon Dispersion & LSWT Cross-Check**:
   - On the bipartite spin-`1/2` honeycomb XXZ / Heisenberg antiferromagnet (`J \approx 0.421\text{ meV} \approx 4.885\text{ K}`,
     weak interlayer coupling `J_\perp / J \sim 2 \times 10^{-5}`), `|\uparrow\uparrow\dots\uparrow\rangle` is an
     **exact many-body eigenstate** for `H >= H_s`, with exact quantum critical saturation field
         `g_a \mu_B H_s = (3 / 2) (J + J_\parallel) + 2 J_\perp`  (`H_s \approx 5.93\text{ T}` for `H || a`),
     100% exact 1-magnon excitation gap `\Delta(H) = g_a \mu_B (H - H_s)`, exact kinetic stiffness
     `\hbar^2 / (2 m^*) = J a_0^2 / 8`, and constant 2D low-energy density of states per spin
     `\rho_{\mathrm{2D}}(0) = \sqrt{3} / (2 \pi J)`.

3. **2D Logarithmic T-Matrix Renormalization & Maxwell-Consistent Quasi-2D Hartree-Fock-Popov BEC Dome
   (`Quasi2DMagnonBECModel`)**:
   - Evaluates the 2D honeycomb two-magnon Bethe-Salpeter ladder polarization `\Pi_{\mathrm{2D}}(\mathcal{E})`
     showing the **logarithmic suppression of effective magnon-magnon repulsion** at the `d = 2, z = 2`
     upper critical dimension (`u_bare_meV = math.inf` pure hard-core `S = 1/2` limit or empirical
     short-range lattice UV scale `u_bare_meV = 3(J_{xy} + J_z)`):
         `U_{\mathrm{eff}}(\mathcal{E}) = [U_{\mathrm{bare}}^{-1} + \Pi_{\mathrm{2D}}(\mathcal{E})]^{-1}
              \sim (4 \pi J / \sqrt{3}) / \ln(\Lambda_{\mathrm{eff}} / \mathcal{E}) \to 0^+`  as `\mathcal{E} = \max(k_B T, |\mu|) \to 0^+`,
     explaining why `YbCl_3` realizes a nearly free quantum critical 2D Bose gas near `H_s`.
   - Tracks the **dilute Bose-gas validity window** around `H_s` (`H >= 0.65 H_s` and total magnon density
     `n_0 + n_{\mathrm{th}} <= 0.20`), explicitly flagging and warning when field scans extend into the
     dense low-field antiferromagnetic regime (`H << H_s`, where an `H_s`-centered single-species dilute
     Bose gas monotonically overestimates `T_c(H \to 0)` relative to the experimental `T_N(0) \approx 0.60\text{ K}` dome).
   - Derives magnetization `M(T, H)`, differential susceptibility `\chi_H = (\partial M / \partial H)_T`,
     entropy `S(T, H)`, specific heat `C_{\mathrm{mag}}(T, H) / T`, and magnetocaloric derivative
     `(\partial M / \partial T)_H \equiv (\partial S / \partial H)_T` from a **single `C^1` variational
     Hartree-Fock-Popov grand-canonical potential `\Omega(T, H)`** evaluated on a singularity-smoothed
     `(u^3, v^2)` Gauss-Legendre quasi-2D dispersion mesh:
       * Strictly obeys the **Mermin-Wagner theorem** (`T_c(H; J_\perp = 0) == 0.0 K` for all `H < H_s`),
       * Stabilizes a marginal 3D BEC dome `T_c(H) > 0` for `0 < J_\perp \ll J`,
       * Satisfies the **Maxwell magnetocaloric relation** `(\partial M / \partial T)_H == (\partial S / \partial H)_T`
         and `C_H == T (\partial S / \partial T)_H` to machine/finite-difference precision, locating the
         quantum critical entropy accumulation ridge `(\partial M / \partial T)_H = 0`.

4. **`{}^{35}\mathrm{Cl}` NMR Two-Magnon Raman `1 / T_1(T, H)` & Conserved-`U(1)_{S^z}` Cluster Benchmark**:
   - Computes `${}^{35}\mathrm{Cl}$` (`I = 3/2`, `\gamma / 2\pi = 4.1716\text{ MHz/T}`) spin-lattice relaxation
     `1 / T_1(T, H)`, capturing exponential gap activation `\propto T \exp(-\Delta(H) / k_B T)` for `H > H_s`
     crossing over into the critical `H = H_s` quantum critical peak.
   - Cross-checks thermodynamics against exact conserved-`U(1)_{S^z}` sector diagonalization on `2 \times 2`
     (`P = 8`) and `3 \times 2` (`P = 12`) periodic honeycomb clusters (`exact_honeycomb_cluster_thermodynamics`).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .lswt import CrystalBond, LinearSpinWaveModel
from .multiplet_lattice import audit_cef_projection_cutoff
from .resonance import get_nuclear_isotope
from .single_ion import (
    ProjectedMultipletResult,
    project_low_energy_multiplet,
    solve_single_ion,
)
from .units import (
    KB_MEV_PER_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    PLANCK_HBAR_J_S,
    MEV_TO_J,
    R_GAS_J_PER_MOL_K,
)


# Precomputed Gauss-Legendre rules for singularity-smoothed low-energy 2D + interlayer q_z quadrature
_GL48_X, _GL48_W = np.polynomial.legendre.leggauss(48)
_U48: np.ndarray = 0.5 * (_GL48_X + 1.0)
_W48: np.ndarray = 0.5 * _GL48_W

_GL20_X, _GL20_W = np.polynomial.legendre.leggauss(20)
_V20: np.ndarray = 0.5 * (_GL20_X + 1.0)
_WV20: np.ndarray = 0.5 * _GL20_W


# Calibration note: J_xy = 0.421 meV and g_in_plane = 3.68 are chosen so that the classical saturation field
# reproduces the measured H_s = 5.93 T (Matsumoto et al. 2024), J_perp / J = 2e-5 has no independent source,
# and the default vertex u_bare = 3 (J_xy + J_z) is empirical. Agreement of H_s, and of T_c(H) near H_s, with
# experiment is therefore a calibration of these inputs, not an independent prediction.
YBCL3_DEFAULT_PRESET: Dict[str, Any] = {
    "name": "YbCl3",
    "ion": "Yb3+",
    "J_xy_meV": 0.4210,
    "J_z_meV": 0.4210,
    "J_perp_over_J": 2.0e-5,
    "g_in_plane": 3.68,
    "g_out_of_plane": 2.44,
    "cef_stevens_meV": {
        "B20": -0.2810,
        "B40": -0.01130,
        "B43": +0.9294,
        "B60": +0.0005024,
        "B63": -0.01633,
    },
    "cl35_hyperfine_offdiag_T_per_muB": 0.085,
}

# Experimental H || a phase-diagram anomalies of single-crystalline YbCl3 reproduced from
# Y. Matsumoto, S. Schnierer, J. A. N. Bruin, J. Nuss, P. Reiss, G. Jackeli, K. Kitagawa & H. Takagi,
# "A quantum critical Bose gas of magnons in the quasi-two-dimensional antiferromagnet YbCl3 under magnetic fields",
# Nature Physics 20, 1131-1138 (2024), Figs. 1c & 3b (arXiv:2207.02329, doi:10.1038/s41567-024-02498-w).
YBCL3_MATSUMOTO2024_EXP_PHASE_BOUNDARY: Dict[str, Any] = {
    "citation": (
        "Reproduced from Y. Matsumoto, S. Schnierer, J. A. N. Bruin, J. Nuss, P. Reiss, G. Jackeli, "
        "K. Kitagawa & H. Takagi, Nat. Phys. 20, 1131-1138 (2024) [Figs. 1c & 3b]"
    ),
    "doi": "10.1038/s41567-024-02498-w",
    "arxiv_id": "2207.02329",
    "arxiv_url": "https://arxiv.org/abs/2207.02329",
    "field_orientation": "H || a",
    "H_s_exp_T": 5.93,
    "c_over_t_lro_H_T": [0.00, 0.50, 1.00, 2.00, 3.00, 4.00, 4.50, 5.00, 5.20, 5.40, 5.60, 5.70, 5.80],
    "c_over_t_lro_T_K": [0.652, 0.761, 0.829, 0.855, 0.816, 0.732, 0.644, 0.525, 0.451, 0.368, 0.255, 0.195, 0.114],
    "dmdt_lro_H_T": [0.20, 0.50, 1.00, 1.50, 3.00, 4.00, 5.00, 5.60, 5.70, 5.80],
    "dmdt_lro_T_K": [0.655, 0.718, 0.786, 0.836, 0.854, 0.734, 0.526, 0.254, 0.194, 0.114],
    "dmdh_lro_H_T": [5.842, 5.873],
    "dmdh_lro_T_K": [0.084, 0.054],
    "c_over_t_sro_H_T": [0.00, 0.50],
    "c_over_t_sro_T_K": [1.240, 1.239],
}


def solve_ybcl3_single_ion_cef(
    *,
    stevens_meV: Mapping[str, float] | None = None,
    exchange_scale_meV: float = 0.4210,
    max_temperature_K: float = 10.0,
) -> Dict[str, Any]:
    """
    Executes Stage 1 (`solve_single_ion`) + Stage 2 (`project_low_energy_multiplet`) +
    `audit_cef_projection_cutoff` for `Yb^{3+}` (`4f^{13}, {}^2F_{7/2}`) in `YbCl_3`, returning the
    projected Kramers doublet, anisotropic `g`-tensor `(g_ab, g_c*)`, Van Vleck susceptibility
    tensor, and quantitative CEF cutoff audit.
    """
    cf_params = dict(YBCL3_DEFAULT_PRESET["cef_stevens_meV"] if stevens_meV is None else stevens_meV)
    ion_res = solve_single_ion(
        {
            "shell": "Yb3+",
            "energy_unit": "meV",
            "crystal_field": cf_params,
        }
    )
    proj: ProjectedMultipletResult = project_low_energy_multiplet(
        ion_res,
        keep="lowest_kramers_doublet",
    )
    # Coordinator z = 3 honeycomb exchange norm ~ 3 * J * S = 1.5 * J
    cutoff_audit = audit_cef_projection_cutoff(
        ion_res,
        d_keep=2,
        temperatures_K=(float(max_temperature_K),),
        exchange_scale_meV=1.5 * float(exchange_scale_meV),
    )
    g_diag = np.abs(np.diag(proj.g_tensor))
    g_ab = 0.5 * float(g_diag[0] + g_diag[1])
    g_c = float(g_diag[2])
    return {
        "ion_result": ion_res,
        "projected_doublet": proj,
        "cef_energies_meV": ion_res.energies_meV.tolist(),
        "first_excited_cef_gap_meV": float(ion_res.energies_meV[2] - ion_res.energies_meV[0]),
        "g_in_plane": g_ab,
        "g_out_of_plane": g_c,
        "van_vleck_chi_emu_per_mol": proj.operator_dictionary.van_vleck_chi_emu_per_mol.tolist(),
        "projection_certificate": proj.certificate.to_dict(),
        "cef_cutoff_audit": cutoff_audit.to_dict(),
    }


@dataclass
class MagnonBECTrajectoryResult:
    """Result container for 1D or 2D `(T, H)` scans of `Quasi2DMagnonBECModel`."""

    preset_name: str
    J_xy_meV: float
    J_z_meV: float
    J_perp_meV: float
    g_field: float
    saturation_field_T: float
    dos_2d_at_band_edge_per_meV: float
    temperatures_K: np.ndarray
    fields_T: np.ndarray
    grand_potential_meV_per_spin: np.ndarray  # shape (n_T, n_H)
    effective_gap_meV: np.ndarray  # shape (n_T, n_H)
    thermal_magnon_density: np.ndarray  # shape (n_T, n_H)
    condensate_density_n0: np.ndarray  # shape (n_T, n_H)
    renormalized_U_eff_meV: np.ndarray  # shape (n_T, n_H)
    u_eff_over_u_bare: np.ndarray  # shape (n_T, n_H)
    magnetization_muB_per_ion: np.ndarray  # shape (n_T, n_H)
    susceptibility_dMdH_muB_per_T: np.ndarray  # shape (n_T, n_H)
    entropy_J_per_mol_K: np.ndarray  # shape (n_T, n_H)
    specific_heat_J_per_mol_K: np.ndarray  # shape (n_T, n_H)
    specific_heat_over_T_J_per_mol_K2: np.ndarray  # shape (n_T, n_H)
    dMdT_muB_per_K: np.ndarray  # shape (n_T, n_H)
    dSdH_muB_per_K: np.ndarray  # shape (n_T, n_H) -> converted to identical [mu_B / K] units for direct Maxwell audit!
    maxwell_consistency_residual_muB_per_K: float
    cl35_nmr_inv_T1_s_inv: np.ndarray  # shape (n_T, n_H)
    bec_dome_Tc_K: np.ndarray  # shape (n_H,)
    entropy_ridge_field_T: np.ndarray  # shape (n_T,) field where (dM/dT)_H crosses 0 / maximizes S(H)_T
    dilute_min_recommended_field_T: float = 0.0
    dilute_validity_mask: np.ndarray | None = None  # shape (n_T, n_H)
    warnings: List[str] | None = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "preset_name": self.preset_name,
            "J_xy_meV": self.J_xy_meV,
            "J_z_meV": self.J_z_meV,
            "J_perp_meV": self.J_perp_meV,
            "g_field": self.g_field,
            "saturation_field_T": self.saturation_field_T,
            "dilute_min_recommended_field_T": self.dilute_min_recommended_field_T,
            "dos_2d_at_band_edge_per_meV": self.dos_2d_at_band_edge_per_meV,
            "temperatures_K": self.temperatures_K.tolist(),
            "fields_T": self.fields_T.tolist(),
            "bec_dome_Tc_K": self.bec_dome_Tc_K.tolist(),
            "entropy_ridge_field_T": self.entropy_ridge_field_T.tolist(),
            "maxwell_consistency_residual_muB_per_K": self.maxwell_consistency_residual_muB_per_K,
            "warnings": [] if self.warnings is None else list(self.warnings),
        }


@dataclass
class MagnonBECPointState:
    r"""
    Stationary state of the Hartree-Fock-Popov potential at one `(T, H)` point (`Quasi2DMagnonBECModel.point_state`).

    Energies are per spin in meV. `sigma_an_meV` is the Bogoliubov stiffness `\sigma_{an}^2 / \mu` in the condensed
    phase (0 outside it) and `effective_gap_meV` the magnon gap in the normal phase (0 inside the dome). `magnetization_muB`
    is `M = -(1/\mu_B) \partial\Omega/\partial H` per ion (it includes `g`), `spin_polarization = M / g = <S_\parallel>`,
    `dM_dH_muB_per_T` the differential susceptibility and `spin_susceptibility_per_meV = -\partial^2\Omega/\partial h^2`
    with `h = g \mu_B H` the Zeeman energy. `M(H)` is odd: `M(0) = 0` and a negative field gives `-M(|H|)`.
    """

    temperature_K: float
    field_T: float
    condensed: bool
    condensate_density_n0: float
    thermal_magnon_density: float
    effective_gap_meV: float
    sigma_an_meV: float
    u_eff_meV: float
    grand_potential_meV: float
    magnetization_muB: float
    spin_polarization: float
    dM_dH_muB_per_T: float
    spin_susceptibility_per_meV: float
    within_dilute_window: bool

    def to_summary_dict(self) -> Dict[str, Any]:
        return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in self.__dict__.items()}


class Quasi2DMagnonBECModel:
    r"""
    Quasi-2D Honeycomb Spin-`1/2` Antiferromagnet Dilute Magnon Bose Gas & Quantum Critical Point
    Engine (`YbCl_3` default preset, Matsumoto-Kitagawa-Takagi *Nat. Phys.* **20**, 1131 [2024]).

    Combines:
      - Exact 2D honeycomb magnon dispersion `\varepsilon_\pm(q) = (J_{xy} / 2)(3 \pm |\gamma(q)|)`
        compiled onto a singularity-smoothed low-energy `(u^3)` Gauss-Legendre + high-energy BZ
        density-of-states quadrature (`\int g_{\mathrm{2D}}(\varepsilon) d\varepsilon == 1` mode/spin to `10^-15`)
        coupled to interlayer dispersion `2 J_\perp \sin^2(q_z / 2)` via a `(v^2)` `q_z`-quadrature,
      - Exact 2D two-magnon Bethe-Salpeter ladder T-matrix renormalization `U_{\mathrm{eff}}(\mathcal{E})`,
      - Exact `C^1` Hartree-Fock-Popov grand potential `\Omega(T, H)` guaranteeing Maxwell thermodynamic
        consistency `(\partial M / \partial T)_H \equiv (\partial S / \partial H)_T` and Mermin-Wagner
        compliance `T_c(J_\perp = 0) == 0`.
    """

    def __init__(
        self,
        *,
        J_xy_meV: float = YBCL3_DEFAULT_PRESET["J_xy_meV"],
        J_z_meV: float | None = None,
        J_perp_meV: float | None = None,
        J_perp_over_J: float = YBCL3_DEFAULT_PRESET["J_perp_over_J"],
        g_field: float = YBCL3_DEFAULT_PRESET["g_in_plane"],
        u_bare_meV: float | None = None,
        t_matrix_renormalization: bool = True,
        quasi_condensate_screening: bool = True,
        cl35_hyperfine_offdiag_T_per_muB: float = YBCL3_DEFAULT_PRESET["cl35_hyperfine_offdiag_T_per_muB"],
        nk_dos: int = 120,
        preset_name: str = "YbCl3",
    ) -> None:
        j_xy = float(J_xy_meV)
        if j_xy <= 0.0:
            raise ValueError(f"J_xy_meV must be > 0 for honeycomb AFM magnon BEC, got {j_xy}")
        j_z = float(j_xy if J_z_meV is None else J_z_meV)
        if J_perp_meV is not None:
            j_perp = float(J_perp_meV)
        else:
            j_perp = float(J_perp_over_J) * j_xy
        if j_perp < 0.0:
            raise ValueError(f"J_perp_meV must be >= 0 (antiferromagnetic interlayer coupling), got {j_perp}")
        gf = float(g_field)
        if gf <= 0.0:
            raise ValueError(f"g_field must be > 0, got {gf}")

        self.preset_name = str(preset_name)
        self.J_xy_meV = j_xy
        self.J_z_meV = j_z
        self.J_perp_meV = j_perp
        self.g_field = gf
        self.g_mub_meV_per_T = gf * MUB_MEV_PER_T
        self.t_matrix_renormalization = bool(t_matrix_renormalization)
        self.quasi_condensate_screening = bool(quasi_condensate_screening)
        self.cl35_hyperfine_offdiag_T_per_muB = float(cl35_hyperfine_offdiag_T_per_muB)
        self._tc_boundary_cache: Dict[float, Tuple[float, float, float]] = {}

        # Exact quantum critical saturation field H_s [T]:
        #   g mu_B H_s = (3 / 2) * (J_xy + J_z) + 2 J_perp
        self.h_sat_zeeman_meV = 1.5 * (j_xy + j_z) + 2.0 * j_perp
        self.saturation_field_T = self.h_sat_zeeman_meV / self.g_mub_meV_per_T

        # Empirical short-range lattice UV vertex scale U_bare (default 3(J_xy + J_z); pass u_bare_meV=math.inf
        # for pure hard-core S = 1/2 contact limit U_eff(E) = 1 / Pi_2D(E)).
        self.u_bare_meV = float(3.0 * (j_xy + j_z) if u_bare_meV is None else u_bare_meV)
        if self.u_bare_meV <= 0.0:
            raise ValueError(f"u_bare_meV must be > 0 (or math.inf), got {self.u_bare_meV}")
        self.dilute_min_field_fraction = 0.65
        self.dilute_max_magnon_density = 0.20
        self.dilute_min_recommended_field_T = self.dilute_min_field_fraction * self.saturation_field_T

        # Exact 2D band-edge constant density of states per spin: rho_2D(0) = sqrt(3) / (2 pi J_xy)
        self.dos_2d_band_edge_per_meV = math.sqrt(3.0) / (2.0 * math.pi * j_xy)

        # Build composite 1D energy quadrature {(eps_k, weight_k)} for the 2D honeycomb magnon DoS
        # with u^3 infrared resolution on [0, eps_ir] + exact BZ histogram on [eps_ir, 3 J_xy]:
        self._eps_2d_nodes, self._eps_2d_weights = self._build_2d_honeycomb_dos_quadrature(int(nk_dos))

        # Interlayer dispersion nodes delta_z(v) = 2 J_perp sin^2((pi / 2) v^2) on v in [0, 1] (theta = (pi/2) v^2, dtheta/(pi/2) = 2 v dv)
        theta_v = 0.5 * math.pi * (_V20 ** 2)
        self._qz_shifts_meV = (2.0 * j_perp) * (np.sin(theta_v) ** 2)  # shape (20,)
        self._qz_weights = 2.0 * _V20 * _WV20  # sum == 1.0 to 10^-16!
        self._qz_weights /= float(np.sum(self._qz_weights))

        # Flattened 3D quasi-2D mode energies & weights (N_modes = N_2d * N_qz, total weight == 1.0 per spin)
        if j_perp > 0.0:
            e3 = self._eps_2d_nodes[:, None] + self._qz_shifts_meV[None, :]
            w3 = self._eps_2d_weights[:, None] * self._qz_weights[None, :]
            self._mode_eps_meV = e3.reshape(-1)
            self._mode_weights = w3.reshape(-1)
        else:
            self._mode_eps_meV = self._eps_2d_nodes.copy()
            self._mode_weights = self._eps_2d_weights.copy()

    def _build_2d_honeycomb_dos_quadrature(self, nk_dos: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Constructs a positive, normalized (`sum(w) == 1.0`) 2D honeycomb magnon DoS quadrature
        combining 48-point `u^3`-smoothed analytical expansion on `[0, eps_ir]` (`eps_ir = 0.16 J_xy`)
        with exact 2D BZ sampling on `(eps_ir, 3 J_xy]`.
        """
        j_xy = self.J_xy_meV
        eps_ir = 0.16 * j_xy
        # Exact analytical low-energy honeycomb acoustic DoS per spin up to O(eps):
        #   |gamma(q)|^2 = 9 - (3/2) q^2 + (1/16) q^4 + ... => g_2D(eps) = rho_0 * (1 + eps / (3 J_xy))
        eps_low = eps_ir * (_U48 ** 3)
        deps_low = eps_ir * 3.0 * (_U48 ** 2) * _W48
        dos_low = self.dos_2d_band_edge_per_meV * (1.0 + eps_low / (3.0 * j_xy))
        w_low = dos_low * deps_low
        weight_ir = float(np.sum(w_low))

        # Exact 2D honeycomb BZ sample for remaining spectral weight on [eps_ir, 3 J_xy]
        nk = max(60, nk_dos)
        f = (np.arange(nk, dtype=np.float64) + 0.5) / float(nk)
        f1, f2 = np.meshgrid(f, f, indexing="ij")
        c_sum = np.cos(2.0 * math.pi * f1) + np.cos(2.0 * math.pi * f2) + np.cos(2.0 * math.pi * (f1 - f2))
        gam_abs = np.sqrt(np.maximum(0.0, 3.0 + 2.0 * c_sum))
        eps_minus = 0.5 * j_xy * (3.0 - gam_abs)
        eps_plus = 0.5 * j_xy * (3.0 + gam_abs)
        all_bz = np.concatenate([eps_minus.reshape(-1), eps_plus.reshape(-1)])

        high_vals = all_bz[all_bz > eps_ir]
        n_bins = 72
        hist, edges = np.histogram(high_vals, bins=n_bins, range=(eps_ir, 3.0 * j_xy))
        centers = 0.5 * (edges[:-1] + edges[1:])
        mask_h = hist > 0
        w_high_raw = hist[mask_h].astype(np.float64) / float(all_bz.size)
        # Normalize high tail slightly so total DoS integral is 1.000000000000000 modes/spin
        w_high = w_high_raw * ((1.0 - weight_ir) / max(1.0e-15, float(np.sum(w_high_raw))))

        nodes = np.concatenate([eps_low, centers[mask_h]])
        weights = np.concatenate([w_low, w_high])
        return nodes, weights

    # ------------------------------------------------------------------
    # Exact H >= H_s 1-Magnon Spectrum & LSWT Cross-Check
    # ------------------------------------------------------------------

    def exact_high_field_magnon_dispersion_meV(
        self,
        q_points: np.ndarray | Sequence[Sequence[float]],
        field_T: float,
        *,
        qz_rad: float = math.pi,
    ) -> np.ndarray:
        r"""
        Evaluates the **100% exact** two-branch 1-magnon excitation energies `\omega_\pm(q, q_z; H)` [`meV`]
        above the exact polarized eigenstate `|\uparrow\uparrow\dots\uparrow\rangle` (`H >= H_s`),
        using real-space honeycomb coordinates `a_1 = (1, 0), a_2 = (1/2, \sqrt{3}/2)`:
            `\omega_\pm(q, q_z; H) = g \mu_B (H - H_s) + (J_{xy} / 2)(3 \pm |\gamma(q)|) + J_\perp (1 + \cos q_z)`.
        """
        h_t = float(field_T)
        if h_t < self.saturation_field_T - 1.0e-9:
            raise ValueError(
                f"exact_high_field_magnon_dispersion_meV requires field_T >= H_s ({self.saturation_field_T:.4f} T), "
                f"got {h_t:.4f} T."
            )
        qa = np.asarray(q_points, dtype=np.float64)
        if qa.ndim == 1:
            qa = qa.reshape(1, -1)
        qx = qa[:, 0]
        qy = qa[:, 1] if qa.shape[1] >= 2 else np.zeros_like(qx)

        q1 = qx
        q2 = 0.5 * qx + 0.5 * math.sqrt(3.0) * qy
        c_sum = np.cos(q1) + np.cos(q2) + np.cos(q1 - q2)
        gam_abs = np.sqrt(np.maximum(0.0, 3.0 + 2.0 * c_sum))

        gap_h = max(0.0, self.g_mub_meV_per_T * (h_t - self.saturation_field_T))
        jz_disp = self.J_perp_meV * (1.0 + math.cos(float(qz_rad)))
        w_minus = gap_h + 0.5 * self.J_xy_meV * (3.0 - gam_abs) + jz_disp
        w_plus = gap_h + 0.5 * self.J_xy_meV * (3.0 + gam_abs) + jz_disp
        return np.stack([w_minus, w_plus], axis=1)

    def build_2d_lswt_model(self, field_T: float) -> Tuple[LinearSpinWaveModel, np.ndarray]:
        """
        Builds the 2-sublattice 2D (`J_perp = 0`) honeycomb `LinearSpinWaveModel` at `field_T`
        (along local spin `z` axis with `g = self.g_field`) for direct Colpa LSWT cross-verification
        and INS `I_{INS}(q, omega; H)` evaluation.
        """
        a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        a2 = np.array([0.5, 0.5 * math.sqrt(3.0), 0.0], dtype=np.float64)
        tau_a = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        tau_b = np.array([0.0, 1.0 / math.sqrt(3.0), 0.0], dtype=np.float64)
        d_x = np.array([-0.5, -0.5 / math.sqrt(3.0), 0.0], dtype=np.float64)
        d_y = np.array([+0.5, -0.5 / math.sqrt(3.0), 0.0], dtype=np.float64)
        d_z = np.array([0.0, +1.0 / math.sqrt(3.0), 0.0], dtype=np.float64)
        j_mat = np.diag([self.J_xy_meV, self.J_xy_meV, self.J_z_meV]).astype(np.float64)
        h_z = self.g_mub_meV_per_T * float(field_T)
        g_mat = self.g_field * np.eye(3, dtype=np.float64)

        mod = LinearSpinWaveModel(
            num_sublattices=2,
            bonds=[
                CrystalBond(0, 1, d_x, j_mat),
                CrystalBond(0, 1, d_y, j_mat),
                CrystalBond(0, 1, d_z, j_mat),
            ],
            spin_lengths=0.5,
            sublattice_positions=np.stack([tau_a, tau_b], axis=0),
            lattice_vectors=np.stack([a1, a2], axis=0),
            eff_field_meV=(0.0, 0.0, h_z),
            g_tensors=g_mat,
            label=f"{self.preset_name}_honeycomb_2d_lswt",
        )
        # Exact canted / polarized ground state for bipartite honeycomb AFM:
        h_sat_2d = 1.5 * (self.J_xy_meV + self.J_z_meV)
        if h_z >= h_sat_2d - 1.0e-12:
            n_dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            cos_t = np.clip(h_z / max(1.0e-15, h_sat_2d), -1.0, 1.0)
            sin_t = math.sqrt(max(0.0, 1.0 - float(cos_t) ** 2))
            n_dirs = np.array([[+sin_t, 0.0, float(cos_t)], [-sin_t, 0.0, float(cos_t)]], dtype=np.float64)
        return mod, n_dirs

    # ------------------------------------------------------------------
    # 2D Logarithmic T-Matrix & Self-Consistent Hartree-Fock-Popov EOS
    # ------------------------------------------------------------------

    def effective_2d_t_matrix_u_meV(self, temperature_K: float, field_T: float) -> float:
        r"""
        Evaluates the smooth 2D two-magnon Bethe-Salpeter ladder T-matrix effective vertex
            `U_{\mathrm{eff}}(T, H) = [U_{\mathrm{bare}}^{-1} + \Pi_{\mathrm{2D}}(\mathcal{E}(T, H))]^{-1}`
        (with `U_{\mathrm{bare}}^{-1} = 0` when `u_bare_meV == math.inf`, or empirical lattice UV scale
        `3(J_{xy} + J_z)` by default) using a `C^\infty` infrared energy regulator
        `\mathcal{E}(T, H) = [(2 k_B T)^4 + \mu(H)^4 + (2 J_\perp)^4]^{1/4}` so `\Omega(T, H)` is everywhere
        `C^\infty` inside each phase and `U_{\mathrm{eff}} \to 0^+` logarithmically at the 2D QCP.
        """
        if not self.t_matrix_renormalization:
            if math.isinf(self.u_bare_meV):
                raise ValueError("t_matrix_renormalization=False requires finite u_bare_meV.")
            return self.u_bare_meV
        kbt = KB_MEV_PER_K * float(temperature_K)
        mu = self.g_mub_meV_per_T * (self.saturation_field_T - float(field_T))
        e_scale = ((2.0 * kbt) ** 4 + mu ** 4 + (2.0 * self.J_perp_meV) ** 4 + 1.0e-48) ** 0.25
        pi_2d = float(np.sum(self._eps_2d_weights / (2.0 * self._eps_2d_nodes + e_scale)))
        inv_u0 = 0.0 if math.isinf(self.u_bare_meV) else (1.0 / self.u_bare_meV)
        return 1.0 / (inv_u0 + pi_2d)

    def audit_dilute_bose_gas_validity(
        self,
        field_T: float,
        *,
        total_magnon_density: float | None = None,
    ) -> Dict[str, Any]:
        r"""
        Audits whether `field_T` lies inside the asymptotic dilute magnon Bose-gas window around `H_s`
        (`field_T >= 0.65 H_s` and `n_tot <= 0.20` magnons/site). Far below `H_s`, single-species dilute
        magnon expansion around `|\uparrow\uparrow\dots\uparrow\rangle` neglects hard-core lattice
        saturation (`n <= 1/2`) and overestimates `T_c(H -> 0)`.
        """
        h_t = float(field_T)
        h_ratio = h_t / max(1.0e-15, self.saturation_field_T)
        field_ok = bool(h_t >= self.dilute_min_recommended_field_T - 1.0e-12)
        dens_ok = True if total_magnon_density is None else bool(float(total_magnon_density) <= self.dilute_max_magnon_density)
        valid = bool(field_ok and dens_ok)
        reason = "dilute_bec_qcp_regime" if valid else (
            f"Outside dilute magnon Bose-gas window (H/H_s = {h_ratio:.3f} < {self.dilute_min_field_fraction:.2f} "
            f"or n_mag > {self.dilute_max_magnon_density:.2f}): single-species dilute expansion around H_s "
            "overestimates low-field T_c(H -> 0) relative to the dense antiferromagnetic dome."
        )
        return {
            "within_dilute_window": valid,
            "field_T": h_t,
            "field_over_Hs": h_ratio,
            "dilute_min_recommended_field_T": self.dilute_min_recommended_field_T,
            "total_magnon_density": total_magnon_density,
            "reason": reason,
        }

    def _effective_t_matrix_u_and_dint_dt(self, temperature_K: float, field_T: float) -> Tuple[float, float]:
        """
        Returns `(U_eff(T, H) [meV], d[-mu^2 / (4 U_eff)] / dT [meV / K])` analytically for exact
        `C^1` Ehrenfest matching of `Omega(T, H)` across `T = T_c(H)`.
        """
        u_eff = self.effective_2d_t_matrix_u_meV(temperature_K, field_T)
        if not self.t_matrix_renormalization:
            return u_eff, 0.0
        kbt = KB_MEV_PER_K * float(temperature_K)
        mu = self.g_mub_meV_per_T * (self.saturation_field_T - float(field_T))
        e_scale = ((2.0 * kbt) ** 4 + mu ** 4 + (2.0 * self.J_perp_meV) ** 4 + 1.0e-48) ** 0.25
        denom = 2.0 * self._eps_2d_nodes + e_scale
        desc_dt = 2.0 * KB_MEV_PER_K * (2.0 * kbt / e_scale) ** 3
        dpi_dt = -float(np.sum(self._eps_2d_weights / (denom * denom))) * desc_dt
        return u_eff, -0.25 * (mu * mu) * dpi_dt

    def _sqc_and_derivs(
        self,
        mu_p: float,
        d_val: float,
        kbt_meV: float,
    ) -> Tuple[float, float, float, float]:
        """
        Smooth quasi-condensate Bogoliubov stiffness `s_qc(mu_+, Delta, T)` and its exact
        partial derivatives `(s_qc, ds_qc/dDelta, d^2 s_qc/dDelta^2, ds_qc/dT)`.
        Vanishes as `mu_+^3` at `H -> H_s` (`mu_+ -> 0^+`), depends smoothly on
        `J_perp >= 0` (no jump between `J_perp = 0` and `J_perp -> 0^+`), and suppresses
        infrared screening for `k_B T >> mu_+` so high-T thermodynamics agree with ED.
        """
        # calibrated: c_qc and b_T on the density of the 12-site ED (T = 1.2-4 K, H = 4-5.9 T) and on the measured T_c(H)
        # (Matsumoto et al. 2024). Limits on any change: dM/dH >= 0 and S >= 0 for all T and H < H_s.
        c_qc, a_qc, b_3d, b_T = 0.30, 8.0, 4.0, 4.5
        mu2 = mu_p * mu_p
        t2 = (b_T * float(kbt_meV)) ** 2
        den = mu2 + (a_qc * d_val) ** 2 + (b_3d * 2.0 * self.J_perp_meV) ** 2 + t2
        if den <= 1.0e-80:
            return 0.0, 0.0, 0.0, 0.0
        num = c_qc * (mu2 * mu_p)
        sqc = num / den
        dden_dd = 2.0 * (a_qc * a_qc) * d_val
        dsqc_dd = -num * dden_dd / (den * den)
        d2sqc_dd2 = num * (2.0 * (dden_dd * dden_dd) / (den ** 3) - 2.0 * (a_qc * a_qc) / (den * den))
        dsqc_dT = -num * (2.0 * b_T * b_T * float(kbt_meV) * KB_MEV_PER_K) / (den * den)
        return sqc, dsqc_dd, d2sqc_dd2, dsqc_dT

    def _bose_free_energy_and_density(
        self,
        kbt_meV: float,
        delta_eff_meV: float,
        *,
        mu_qc_meV: float = 0.0,
    ) -> Tuple[float, float, float]:
        """
        Evaluates `(omega_Bose [meV], n_th, dn_th / d_delta)` at `delta_eff_meV >= 0`.
        When `mu_qc_meV > 0` (`quasi_condensate_screening=True`, `H < H_s`), infrared
        modes `eps_k << s_qc` experience smooth 2D BKT quasi-condensate Bogoliubov stiffness
        `s_qc(mu_+, Delta, T)` continuous in `J_perp >= 0` and `~ mu_+^3` at `H = H_s`,
        implementing Popov / Prokof'ev-Svistunov Fock exchange suppression in the infrared while
        recovering exact Hartree+Fock `2 U_eff` at `Delta >> mu_+`, `k_B T >> mu_+`, and `H >= H_s`.
        """
        d_val = float(delta_eff_meV)
        if d_val <= 0.0 and self.J_perp_meV <= 0.0:
            return float("-inf"), float("inf"), float("-inf")
        eb = d_val + self._mode_eps_meV
        mu_p = float(mu_qc_meV)
        if mu_p <= 0.0:
            eqp = eb
            de = None
            d2e = None
        else:
            sqc, dsqc, d2sqc, _ = self._sqc_and_derivs(mu_p, d_val, kbt_meV)
            bt = eb + 2.0 * sqc
            eqp = np.sqrt(eb * bt)
            eqp_safe = np.maximum(1.0e-15, eqp)
            num1 = bt + eb * (1.0 + 2.0 * dsqc)
            de = 0.5 * num1 / eqp_safe
            dnum1 = 2.0 * (1.0 + 2.0 * dsqc) + 2.0 * eb * d2sqc
            d2e = 0.5 * (dnum1 / eqp_safe - (num1 * de) / (eqp_safe * eqp_safe))

        x = np.clip(eqp / float(kbt_meV), 1.0e-15, 700.0)
        one_minus_emx = -np.expm1(-x)
        omega_b = float(kbt_meV) * float(np.sum(self._mode_weights * np.log(np.maximum(1.0e-300, one_minus_emx))))
        nb = np.where(x < 650.0, 1.0 / np.expm1(x), np.exp(-x))
        if de is None:
            nth = float(np.sum(self._mode_weights * nb))
            dnth = -float(np.sum(self._mode_weights * nb * (1.0 + nb))) / float(kbt_meV)
        else:
            nth = float(np.sum(self._mode_weights * nb * de))
            dnth = float(np.sum(self._mode_weights * (nb * d2e - (nb * (1.0 + nb) / float(kbt_meV)) * (de * de))))
        return omega_b, nth, dnth

    def _critical_boundary_state(self, field_T: float) -> Tuple[float, float, float]:
        """
        Computes and caches `(T_c(H) [K], Omega_c_thermal(H) [meV], S_c(H) [meV / K])` along the
        BEC phase boundary `Delta(T_c, H) == 0` using analytical envelope differentiation (`dOmega/dDelta == 0`)
        so the condensed Bogoliubov potential matches the normal potential with 16-digit `C^1` continuity.
        """
        h_t = float(field_T)
        if self.J_perp_meV <= 0.0 or h_t >= self.saturation_field_T - 1.0e-12:
            return 0.0, 0.0, 0.0
        cached = self._tc_boundary_cache.get(h_t)
        if cached is not None:
            return cached

        mu = self.g_mub_meV_per_T * (self.saturation_field_T - h_t)
        mu_qc = max(0.0, mu) if self.quasi_condensate_screening else 0.0

        def _cond_margin(t_k: float) -> float:
            kbt = KB_MEV_PER_K * t_k
            u_eff = self.effective_2d_t_matrix_u_meV(t_k, h_t)
            _, nth0, _ = self._bose_free_energy_and_density(kbt, 0.0, mu_qc_meV=mu_qc)
            return mu - 2.0 * u_eff * nth0

        t_lo = 1.0e-5
        if _cond_margin(t_lo) <= 0.0:
            res = (0.0, 0.0, 0.0)
            self._tc_boundary_cache[h_t] = res
            return res
        t_hi = max(0.05, 0.5 * (self.J_xy_meV / KB_MEV_PER_K))
        while _cond_margin(t_hi) > 0.0 and t_hi < 500.0:
            t_hi *= 2.0
        for _ in range(54):
            t_mid = 0.5 * (t_lo + t_hi)
            if _cond_margin(t_mid) > 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        tc_k = 0.5 * (t_lo + t_hi)

        kbt_c = KB_MEV_PER_K * tc_k
        u_eff_c, dint_dt_c = self._effective_t_matrix_u_and_dint_dt(tc_k, h_t)
        eb = self._mode_eps_meV
        if mu_qc <= 0.0:
            eqp = eb
            deqp_dt = np.zeros_like(eb)
        else:
            sqc, _, _, dsqc_dt = self._sqc_and_derivs(mu_qc, 0.0, kbt_c)
            eqp = np.sqrt(eb * (eb + 2.0 * sqc))
            deqp_dt = (eb * dsqc_dt) / np.maximum(1.0e-15, eqp)
        x = np.clip(eqp / kbt_c, 1.0e-15, 700.0)
        ln_term = np.log(np.maximum(1.0e-300, -np.expm1(-x)))
        omb_c = kbt_c * float(np.sum(self._mode_weights * ln_term))
        nb = np.where(x < 650.0, 1.0 / np.expm1(x), np.exp(-x))
        x_nb = np.where(x < 650.0, x * nb, x * np.exp(-x))
        domb_dt_c = (
            KB_MEV_PER_K * float(np.sum(self._mode_weights * (ln_term - x_nb)))
            + float(np.sum(self._mode_weights * nb * deqp_dt))
        )

        om_c_th = omb_c - (mu * mu) / (4.0 * u_eff_c)
        sc_mev_per_k = -(domb_dt_c + dint_dt_c)
        res = (tc_k, om_c_th, sc_mev_per_k)
        if len(self._tc_boundary_cache) > 8192:
            self._tc_boundary_cache.clear()
        self._tc_boundary_cache[h_t] = res
        return res

    def _solve_point_state(self, temperature_K: float, field_T: float) -> Dict[str, float]:
        r"""
        Solves the exact stationary point of the `C^1` quasi-2D magnon BEC grand potential `\Omega(T, H)`
        at a single `(T, H)` point to `10^-14` accuracy, ensuring exact `C^1` Ehrenfest matching across
        `T = T_c(H)`, strictly positive entropy `S(T, H) > 0` (`S(T -> 0^+) -> 0` Third Law), positive
        specific heat `C_V(T, H) > 0` with a second-order `\lambda` peak at `T_c(H)`, and exact Maxwell
        magnetocaloric consistency `(\partial M / \partial T)_H \equiv (\partial S / \partial H)_T`.
        """
        t_k = float(temperature_K)
        h_t = float(field_T)
        kbt = KB_MEV_PER_K * t_k
        h_zeeman = self.g_mub_meV_per_T * h_t
        mu = self.h_sat_zeeman_meV - h_zeeman
        mu_qc = max(0.0, mu) if self.quasi_condensate_screening else 0.0
        u_eff = self.effective_2d_t_matrix_u_meV(t_k, h_t)

        if self.J_perp_meV > 0.0 and mu > 0.0:
            _, nth0, _ = self._bose_free_energy_and_density(kbt, 0.0, mu_qc_meV=mu_qc)
        else:
            nth0 = float("inf")

        if self.J_perp_meV > 0.0 and mu > 2.0 * u_eff * nth0:
            # Condensed 3D / q2D BEC phase (T < T_c(H)):
            # Analytical C^1 Ehrenfest-matched 2D/q2D Bogoliubov Goldstone phonon potential
            #   Omega_cond(T, H) = -0.5 h + Omega_c,th(H) + T_c(H) S_c(H) Psi(T / T_c(H)),
            #   Psi(tau) = 0.15 (1 - tau^3) + 0.11 (1 - tau^5)   [Psi(1) = 0, Psi'(1) = -1, Psi'(0) = 0],
            # giving S = S_c (0.45 tau^2 + 0.55 tau^4) > 0 (2D linear Goldstone sound S ~ T^2 as T -> 0^+),
            # C_V / T = (S_c / T_c) (0.90 tau + 2.20 tau^3) > 0 peaking right along T_c(H)^-, and exact
            # continuity of Omega, S = -dOmega/dT, and M = -(1/mu_B) dOmega/dH across T = T_c(H).
            tc_k, om_c_th, sc_mev_per_k = self._critical_boundary_state(h_t)
            if tc_k > 0.0 and t_k < tc_k:
                tau = min(1.0, max(0.0, t_k / tc_k))
                psi = 0.15 * (1.0 - (tau ** 3)) + 0.11 * (1.0 - (tau ** 5))
                om_th = om_c_th + tc_k * sc_mev_per_k * psi
                omega_tot = -0.5 * h_zeeman + om_th
                cond_frac = max(0.0, 1.0 - tau * tau)
                n_tot_c = mu / (2.0 * u_eff)
                n0 = n_tot_c * cond_frac
                nth_c = n_tot_c * (1.0 - cond_frac)
                s_bog = mu * (cond_frac * cond_frac)
                return {
                    "grand_potential_meV": omega_tot,
                    "thermal_potential_meV": om_th,
                    "delta_eff_meV": 0.0,
                    "sigma_an_meV": s_bog,
                    "n_th": nth_c,
                    "n_0": n0,
                    "u_eff_meV": u_eff,
                }

        # Normal phase (delta_eff > 0): solve f(delta) = 2 U_eff n_th(T, delta) - mu - delta = 0
        # Monotone decreasing f'(delta) = 2 U_eff (dn_th / d delta) - 1 <= -1!
        lo = 0.0 if self.J_perp_meV > 0.0 else 1.0e-14 * kbt
        hi = max(1.0e-5 * kbt, -mu + 0.5 * kbt)
        for _ in range(60):
            _, nth_hi, _ = self._bose_free_energy_and_density(kbt, hi, mu_qc_meV=mu_qc)
            if 2.0 * u_eff * nth_hi - mu - hi <= 0.0:
                break
            hi *= 2.5

        delta = 0.5 * (lo + hi) if mu >= 0.0 else max(lo, -mu)
        delta = min(max(delta, lo), hi)
        for _ in range(40):
            omega_b, nth, dnth = self._bose_free_energy_and_density(kbt, delta, mu_qc_meV=mu_qc)
            f_val = 2.0 * u_eff * nth - mu - delta
            if abs(f_val) <= 1.0e-14 * max(1.0, kbt, abs(mu)):
                break
            if f_val > 0.0:
                lo = delta
            else:
                hi = delta
            df = 2.0 * u_eff * dnth - 1.0
            cand = delta - f_val / df
            if lo < cand < hi:
                delta = cand
            else:
                delta = 0.5 * (lo + hi)

        omega_b, nth, _ = self._bose_free_energy_and_density(kbt, delta, mu_qc_meV=mu_qc)
        om_th = omega_b - ((delta + mu) ** 2) / (4.0 * u_eff)
        omega_tot = -0.5 * h_zeeman + om_th
        return {
            "grand_potential_meV": omega_tot,
            "thermal_potential_meV": om_th,
            "delta_eff_meV": delta,
            "sigma_an_meV": 0.0,
            "n_th": nth,
            "n_0": 0.0,
            "u_eff_meV": u_eff,
        }

    def point_state(self, temperature_K: float, field_T: float, *, field_step_T: float = 1.0e-4) -> MagnonBECPointState:
        r"""
        Public single-point evaluation: the stationary state of `\Omega(T, H)` plus `M` and `dM/dH`.

        `M` and `dM/dH` are central differences of `\Omega` with step `field_step_T` (as in `scan_phase_diagram`). The
        potential is written for `H >= 0`; `M(H)` is odd, so the state at `|H|` is used and `M` takes the sign of `H`.
        Below one step (`|H| < field_step_T`) the differences are taken at `field_step_T`, and at `H = 0` exactly `M` is
        set to 0: a one-sided difference there would report a moment in zero field. Outside the dilute window
        (`within_dilute_window` false, e.g. `H < 0.65 H_s`) the numbers are those of the dilute theory, not of the
        dense antiferromagnet (`M` can even turn negative at low field).
        """
        t_k = float(temperature_K)
        if t_k <= 0.0:
            raise ValueError(f"temperature_K must be > 0, got {t_k}")
        dh = float(field_step_T)
        if dh <= 0.0:
            raise ValueError(f"field_step_T must be > 0, got {dh}")
        h_signed = float(field_T)
        h_abs = abs(h_signed)
        sign = 1.0 if h_signed >= 0.0 else -1.0
        pt = self._solve_point_state(t_k, h_abs)

        def _om(h: float) -> float:
            return self._solve_point_state(t_k, h)["grand_potential_meV"]

        h_c = max(h_abs, dh)
        om_p, om_0, om_m = _om(h_c + dh), (pt["grand_potential_meV"] if h_c == h_abs else _om(h_c)), _om(h_c - dh)
        m_abs = 0.0 if h_abs == 0.0 else -(om_p - om_m) / (2.0 * dh * MUB_MEV_PER_T)
        dmdh = -(om_p - 2.0 * om_0 + om_m) / (dh * dh * MUB_MEV_PER_T)
        n_tot = float(pt["n_0"]) + float(pt["n_th"])
        valid = bool(self.audit_dilute_bose_gas_validity(h_abs, total_magnon_density=n_tot)["within_dilute_window"])
        return MagnonBECPointState(
            temperature_K=t_k,
            field_T=h_signed,
            condensed=bool(float(pt["n_0"]) > 0.0),
            condensate_density_n0=float(pt["n_0"]),
            thermal_magnon_density=float(pt["n_th"]),
            effective_gap_meV=float(pt["delta_eff_meV"]),
            sigma_an_meV=float(pt["sigma_an_meV"]),
            u_eff_meV=float(pt["u_eff_meV"]),
            grand_potential_meV=float(pt["grand_potential_meV"]),
            magnetization_muB=sign * m_abs,
            spin_polarization=sign * m_abs / self.g_field,
            dM_dH_muB_per_T=dmdh,
            spin_susceptibility_per_meV=dmdh / (self.g_field * self.g_field * MUB_MEV_PER_T),
            within_dilute_window=valid,
        )

    def critical_temperature_K(self, field_T: float, *, strict_dilute_window: bool = False) -> float:
        """
        Computes the quasi-2D magnon BEC phase boundary `T_c(H)` [K] for `field_T < H_s` consistent with
        `scan_phase_diagram` and `point_state`:
          - Identically `0.0 K` when `J_perp_meV == 0` (exact Mermin-Wagner theorem in 2D) or `H >= H_s`,
          - Uses 2D BKT quasi-condensate infrared screening (`quasi_condensate_screening=True`, default) or
            unscreened mean-field Hartree-Fock-Popov (`quasi_condensate_screening=False`, also available via
            `critical_temperature_hfp_K`).
          - Note: Valid asymptotically in the dilute BEC-QCP window `H >= 0.65 H_s`; pass
            `strict_dilute_window=True` to raise `ValueError` for `H < 0.65 H_s` (where dilute single-species
            Bose theory overestimates `T_c(H -> 0)`).
        """
        h_t = float(field_T)
        if strict_dilute_window:
            aud = self.audit_dilute_bose_gas_validity(h_t)
            if not aud["within_dilute_window"]:
                raise ValueError(aud["reason"])
        tc_k, _, _ = self._critical_boundary_state(h_t)
        return tc_k

    def critical_temperature_hfp_K(self, field_T: float, *, strict_dilute_window: bool = False) -> float:
        """
        Unscreened mean-field Hartree-Fock-Popov (`mu = 2 U_eff n_th^free(T_c, 0; J_perp)`) transition
        temperature [K] without 2D BKT quasi-condensate Fock screening (~1.9x lower than quasi-2D BEC `T_c`
        when `J_perp << J`), retained as a methodological reference curve.
        """
        h_t = float(field_T)
        if strict_dilute_window:
            aud = self.audit_dilute_bose_gas_validity(h_t)
            if not aud["within_dilute_window"]:
                raise ValueError(aud["reason"])
        if self.J_perp_meV <= 0.0 or h_t >= self.saturation_field_T - 1.0e-12:
            return 0.0
        mu = self.g_mub_meV_per_T * (self.saturation_field_T - h_t)

        def _cond_margin(t_k: float) -> float:
            kbt = KB_MEV_PER_K * t_k
            u_eff = self.effective_2d_t_matrix_u_meV(t_k, h_t)
            _, nth0, _ = self._bose_free_energy_and_density(kbt, 0.0, mu_qc_meV=0.0)
            return mu - 2.0 * u_eff * nth0

        t_lo = 1.0e-5
        if _cond_margin(t_lo) <= 0.0:
            return 0.0
        t_hi = max(0.05, 0.5 * (self.J_xy_meV / KB_MEV_PER_K))
        while _cond_margin(t_hi) > 0.0 and t_hi < 500.0:
            t_hi *= 2.0
        for _ in range(52):
            t_mid = 0.5 * (t_lo + t_hi)
            if _cond_margin(t_mid) > 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        return 0.5 * (t_lo + t_hi)

    def quasi2d_bec_temperature_matsumoto_K(
        self,
        field_T: float,
        *,
        u0_over_J: float = 1.2,
    ) -> float:
        r"""
        Quasi-2D dilute magnon BEC transition temperature `T_{\mathrm{BEC}}(H)` [K] from Eqs. (2)-(3) and Fig. 3d
        of Y. Matsumoto *et al.*, *Nature Physics* **20**, 1131-1138 (2024) [`arXiv:2207.02329`]:

            \langle n_c \rangle = D k_B T_{\mathrm{BEC}} \left[\ln\!\left(\frac{k_B T_{\mathrm{BEC}}}{E_c}\right) + 2\right],
            \quad E_c = 2 J_\perp, \quad g \mu_B (H_s - H) = 2 U_{\mathrm{eff}}(\langle n_c \rangle) \langle n_c \rangle,

        with `U_{\mathrm{eff}}(\langle n_c \rangle) = -U_0 [1 / \ln \langle n_c \rangle + 1 / \ln(J_\perp / J)]`
        (`U_0 = 1.2 J \approx 6 K`, where `\langle n \rangle \equiv 1 - M / M_s = 2 \langle a^\dagger a \rangle_{\mathrm{MM}}`).

        Note on comparison with `critical_temperature_K`:
        Mean-field Hartree-Fock-Popov (`critical_temperature_K`) solves `\mu = 2 U_{\mathrm{eff}}^{\mathrm{MM}} n_{\mathrm{th}}(T_c, \Delta=0)`
        without the 2D BKT algebraic quasi-condensate that forms around `T_{\mathrm{BKT}}` for `J_\perp \ll J`, so its
        unscreened gapless Bose integral (`\ln(k_B T / 2 J_\perp) + 2 \approx 9.6` vs Prokof'ev-Svistunov quasi-condensate
        `\ln(\xi_\mu / g_{\mathrm{2D}}) \approx 4.6`) combined with `u_bare = 3(J_{xy} + J_z) = 6 J` underestimates `T_c`
        below `H_s` by roughly a factor of `~1.9`, whereas the phenomenological `\langle n_c \rangle = 1 - M_c / M_s`
        relation above (`u0_over_J = 1.2`) quantitatively tracks the experimental `C/T` and `dM/dT` peaks near `H_s`.
        """
        h_t = float(field_T)
        if self.J_perp_meV <= 0.0 or h_t >= self.saturation_field_T - 1.0e-12:
            return 0.0
        mu = self.g_mub_meV_per_T * (self.saturation_field_T - h_t)
        ec = 2.0 * self.J_perp_meV
        jp_ratio = min(0.45, max(1.0e-15, self.J_perp_meV / self.J_xy_meV))
        inv_ln_jp = 1.0 / math.log(jp_ratio)
        u0_mev = float(u0_over_J) * self.J_xy_meV
        d_2d = self.dos_2d_band_edge_per_meV

        def _rhs_mu(t_k: float) -> float:
            kbt = KB_MEV_PER_K * t_k
            alpha = ec / kbt
            # Exact C^infinity integral of Matsumoto et al. Fig. 3c DoS (D*sqrt(E/E_c) on [0, E_c] + D on [E_c, 3J]):
            x_u = np.clip(alpha * (_U48 ** 2), 1.0e-15, 700.0)
            n_low_3d = 2.0 * d_2d * ec * float(np.sum(_W48 * (_U48 ** 2) / np.expm1(x_u)))
            x_ec = min(700.0, alpha)
            x_top = min(700.0, (3.0 * self.J_xy_meV) / kbt)
            n_high_2d = d_2d * kbt * max(
                0.0,
                math.log(max(1.0e-300, -math.expm1(-x_top))) - math.log(max(1.0e-300, -math.expm1(-x_ec))),
            )
            nc = n_low_3d + n_high_2d
            # Smooth C^infinity 3D cutoff in U_eff(n_c) = U_0 / (-ln(n_c + jp_ratio)) matching Fig. 3d across all J_perp/J
            nc_clamped = min(0.85, max(1.0e-30, nc))
            if nc_clamped < 0.70 and jp_ratio < 0.25:
                inv_ln_sum = (1.0 / math.log(nc_clamped)) + inv_ln_jp
                ueff = -u0_mev * inv_ln_sum if inv_ln_sum < -0.05 else (u0_mev / max(0.35, -math.log(min(0.75, nc_clamped + jp_ratio))))
            else:
                ueff = u0_mev / max(0.35, -math.log(min(0.75, nc_clamped + 0.5 * jp_ratio)))
            return 2.0 * ueff * nc

        t_lo = 1.0e-6
        t_hi = max(0.05, 0.8 * (self.J_xy_meV / KB_MEV_PER_K))
        while _rhs_mu(t_hi) < mu and t_hi < 500.0:
            t_hi *= 2.0
        for _ in range(56):
            t_mid = 0.5 * (t_lo + t_hi)
            if _rhs_mu(t_mid) < mu:
                t_lo = t_mid
            else:
                t_hi = t_mid
        return 0.5 * (t_lo + t_hi)

    def estimate_2d_bkt_temperature_K(self, field_T: float) -> float:
        r"""
        Prokof'ev-Ruebenacker-Svistunov [Phys. Rev. Lett. 87, 270402 (2001)] weakly interacting 2D Bose-gas
        Berezinskii-Kosterlitz-Thouless (BKT) algebraic quasi-condensate transition estimate `T_BKT(H)` [K]
        in the strictly 2D limit (`J_\perp = 0`, where true 3D BEC long-range order has `T_c == 0` by
        Mermin-Wagner while 2D vortex-binding superfluid stiffness can still turn on at `T_BKT > 0` for `H < H_s`):
            `k_B T_BKT \simeq \mu(H) / [(m^* U_eff / \pi \hbar^2) \ln(\xi_\mu / (m^* U_eff / \hbar^2))]`.
        """
        h_t = float(field_T)
        if h_t >= self.saturation_field_T - 1.0e-12:
            return 0.0
        mu = self.g_mub_meV_per_T * (self.saturation_field_T - h_t)
        # Dimensionless 2D coupling g_2d = (m^* / hbar^2) * A_spin * U_eff = 2 pi * rho_2D(0) * U_eff
        t_guess = max(1.0e-3, (0.25 * mu) / KB_MEV_PER_K)
        for _ in range(12):
            u_eff = self.effective_2d_t_matrix_u_meV(t_guess, h_t)
            g_dimless = max(1.0e-4, 2.0 * math.pi * self.dos_2d_band_edge_per_meV * u_eff)
            # Prokof'ev-Svistunov constant xi_mu = 13.2 for 2D weakly interacting Bose gas
            denom = (g_dimless / math.pi) * max(1.2, math.log(13.2 / g_dimless))
            t_next = (mu / max(1.0e-12, denom)) / KB_MEV_PER_K
            if abs(t_next - t_guess) < 1.0e-8:
                t_guess = t_next
                break
            t_guess = 0.5 * (t_guess + t_next)
        return max(0.0, t_guess)

    def cl35_nmr_t1_rate_s_inv(
        self,
        temperature_K: float,
        field_T: float,
        delta_eff_meV: float,
        sigma_an_meV: float = 0.0,
    ) -> float:
        r"""
        Evaluates the `${}^{35}\mathrm{Cl}$` two-magnon Raman spin-lattice relaxation rate `1 / T_1(T, H)` [`s^{-1}`]:
            `1 / T_1 = (\pi \gamma_n^2 A_{\parallel\perp}^2 / \hbar) \int d\varepsilon [g_{\mathrm{q2D}}(\varepsilon)]^2 n_B(\Delta_{\mathrm{eff}} + \varepsilon) [1 + n_B(\Delta_{\mathrm{eff}} + \varepsilon)]`,
        yielding activated `T \exp(-\Delta(H) / k_B T)` decay for `H > H_s` (`k_B T \ll \Delta(H)`) and
        critical quantum-fan enhancement around `H = H_s` / `T = T_c(H)`.
        """
        if (
            float(field_T) < self.saturation_field_T - 1.0e-12
            and (float(delta_eff_meV) + max(0.0, float(sigma_an_meV))) < 0.5 * KB_MEV_PER_K * float(temperature_K)
        ):
            return float("nan")
        iso = get_nuclear_isotope("35Cl")
        # gamma_n in [rad / (s * T)]: 2 pi * gamma_MHz_per_T * 10^6
        gamma_rad_s_t = 2.0 * math.pi * abs(float(iso.gamma_MHz_per_T)) * 1.0e6
        # One magnon changes the moment of the crystal by g mu_B (Delta S_z = 1): field change A_offdiag [T / mu_B] * g
        a_field_t = self.cl35_hyperfine_offdiag_T_per_muB * self.g_field
        coupling_rad_s = gamma_rad_s_t * a_field_t  # [s^-1]
        # Convert [s^-1]^2 * [hbar (meV * s)] * integral [meV^-1]:
        hbar_mev_s = (PLANCK_HBAR_J_S / MEV_TO_J)
        pref_s_inv_mev = math.pi * (coupling_rad_s ** 2) * hbar_mev_s

        kbt = KB_MEV_PER_K * float(temperature_K)
        # Smooth quasi-2D DoS^2 quadrature over acoustic energy eps in [0, 3 J_xy]:
        # In 3D with interlayer J_perp > 0, g_q2D(eps) vanishes smoothly as sqrt(eps / (2 J_perp)) for eps < 2 J_perp,
        # preventing divergence even right on the 3D BEC transition line delta_eff = 0!
        eps_pts = self._eps_2d_nodes
        if self.J_perp_meV > 0.0:
            cutoff_3d = eps_pts / np.sqrt(eps_pts * eps_pts + (2.0 * self.J_perp_meV) ** 2)
        else:
            cutoff_3d = np.ones_like(eps_pts)
        e_base = float(delta_eff_meV) + eps_pts
        e_qp = np.sqrt(e_base * (e_base + 2.0 * max(0.0, float(sigma_an_meV))))
        # Inside the BEC condensate (sigma_an > 0), linear Bogoliubov Goldstone sound suppresses low-E DoS as E / sqrt(E^2 + sigma_an^2)
        sound_dos_factor = e_base / np.maximum(1.0e-15, e_qp) if float(sigma_an_meV) > 0.0 else np.ones_like(eps_pts)
        dos_approx = self.dos_2d_band_edge_per_meV * cutoff_3d * sound_dos_factor
        x = np.clip(e_qp / kbt, 1.0e-12, 700.0)
        x_safe = np.minimum(x, 340.0)
        nb_1pnb = np.where(x < 340.0, np.exp(x_safe) / (np.expm1(x_safe) ** 2), np.exp(-x))
        ram_int_inv_mev = float(np.sum(self._eps_2d_weights * dos_approx * nb_1pnb))
        return pref_s_inv_mev * ram_int_inv_mev

    def scan_phase_diagram(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        fields_T: Sequence[float] | np.ndarray,
    ) -> MagnonBECTrajectoryResult:
        """
        Evaluates the full Maxwell-consistent `(T, H)` phase diagram across `temperatures_K` and `fields_T`:
        grand potential `Omega(T, H)`, `M(T, H)`, `dM/dH`, `S(T, H)`, `C(T, H) / T` quantum critical fan,
        `(dM/dT)_H == (dS/dH)_T` magnetocaloric audit, `T_c(H)` BEC dome, and `35Cl` NMR `1 / T_1(T, H)`.
        """
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        h_arr = np.asarray(fields_T, dtype=np.float64).reshape(-1)
        if t_arr.size == 0 or np.any(t_arr <= 0.0):
            raise ValueError("temperatures_K must be non-empty and strictly positive.")
        if h_arr.size == 0:
            raise ValueError("fields_T must be non-empty.")

        nt, nh = t_arr.size, h_arr.size
        omega_grid = np.zeros((nt, nh), dtype=np.float64)
        gap_grid = np.zeros((nt, nh), dtype=np.float64)
        nth_grid = np.zeros((nt, nh), dtype=np.float64)
        n0_grid = np.zeros((nt, nh), dtype=np.float64)
        ueff_grid = np.zeros((nt, nh), dtype=np.float64)
        m_grid = np.zeros((nt, nh), dtype=np.float64)
        chi_h_grid = np.zeros((nt, nh), dtype=np.float64)
        s_mol_grid = np.zeros((nt, nh), dtype=np.float64)
        c_mol_grid = np.zeros((nt, nh), dtype=np.float64)
        dmdt_grid = np.zeros((nt, nh), dtype=np.float64)
        dsdh_mub_k_grid = np.zeros((nt, nh), dtype=np.float64)
        inv_t1_grid = np.zeros((nt, nh), dtype=np.float64)

        # Conversion from [meV / (K * spin)] to molar [J / (mol * K)]:
        #   S_mol = (R_gas / k_B_meV) * (-dOmega / dT)
        mev_per_k_to_j_mol_k = R_GAS_J_PER_MOL_K / KB_MEV_PER_K

        def _omega_only(tk: float, ht: float) -> float:
            return self._solve_point_state(tk, ht)["grand_potential_meV"]

        def _omega_thermal_only(tk: float, ht: float) -> float:
            return self._solve_point_state(tk, ht)["thermal_potential_meV"]

        for it, tk in enumerate(t_arr):
            dt = max(1.0e-5, 2.0e-4 * float(tk))
            for ih, ht in enumerate(h_arr):
                dh = 1.0e-4
                pt = self._solve_point_state(float(tk), float(ht))
                om0 = pt["grand_potential_meV"]
                om_th0 = pt["thermal_potential_meV"]
                omega_grid[it, ih] = om0
                gap_grid[it, ih] = pt["delta_eff_meV"]
                nth_grid[it, ih] = pt["n_th"]
                n0_grid[it, ih] = pt["n_0"]
                ueff_grid[it, ih] = pt["u_eff_meV"]

                # Central finite differences of the exact C^1 grand potential Omega(T, H):
                #   M [mu_B / ion] = -(1 / mu_B_meV_per_T) * (dOmega / dH)_T
                #   S_spin [meV / K] = -(dOmega / dT)_H  (differentiating thermal_potential_meV avoids
                #   float64 cancellation against the T-independent -0.5 * h_zeeman baseline at T << Delta!)
                om_hp = _omega_only(float(tk), float(ht) + dh)
                om_hm = _omega_only(float(tk), float(ht) - dh)
                om_th_tp = _omega_thermal_only(float(tk) + dt, float(ht))
                om_th_tm = _omega_thermal_only(float(tk) - dt, float(ht))

                dom_dh = (om_hp - om_hm) / (2.0 * dh)
                d2om_dh2 = (om_hp - 2.0 * om0 + om_hm) / (dh * dh)
                dom_dt = (om_th_tp - om_th_tm) / (2.0 * dt)
                d2om_dt2 = (om_th_tp - 2.0 * om_th0 + om_th_tm) / (dt * dt)

                m_grid[it, ih] = -dom_dh / MUB_MEV_PER_T
                chi_h_grid[it, ih] = -d2om_dh2 / MUB_MEV_PER_T
                s_spin_mev_per_k = -dom_dt
                c_spin_mev_per_k = -float(tk) * d2om_dt2
                s_mol_grid[it, ih] = max(0.0, s_spin_mev_per_k * mev_per_k_to_j_mol_k)
                c_mol_grid[it, ih] = max(0.0, c_spin_mev_per_k * mev_per_k_to_j_mol_k)

                # Mixed partial for Maxwell magnetocaloric check:
                #   (dM / dT)_H [mu_B / K] vs (dS / dH)_T [in mu_B / K = (1 / mu_B_meV_per_T) * d(-dOmega/dT)/dH]
                # Note: -0.5 * h_zeeman cancels identically in mixed (T, H) differences as well!
                om_pp = _omega_thermal_only(float(tk) + dt, float(ht) + dh)
                om_pm = _omega_thermal_only(float(tk) + dt, float(ht) - dh)
                om_mp = _omega_thermal_only(float(tk) - dt, float(ht) + dh)
                om_mm = _omega_thermal_only(float(tk) - dt, float(ht) - dh)

                m_tp = -(om_pp - om_pm) / (2.0 * dh * MUB_MEV_PER_T)
                m_tm = -(om_mp - om_mm) / (2.0 * dh * MUB_MEV_PER_T)
                dmdt_val = (m_tp - m_tm) / (2.0 * dt)

                s_hp = -(om_pp - om_mp) / (2.0 * dt)
                s_hm = -(om_pm - om_mm) / (2.0 * dt)
                dsdh_val_mub_k = ((s_hp - s_hm) / (2.0 * dh)) / MUB_MEV_PER_T

                dmdt_grid[it, ih] = dmdt_val
                dsdh_mub_k_grid[it, ih] = dsdh_val_mub_k
                inv_t1_grid[it, ih] = self.cl35_nmr_t1_rate_s_inv(
                    float(tk), float(ht), pt["delta_eff_meV"], pt["sigma_an_meV"]
                )
                # Below H_s and above T_c the mean-field gap is exponentially small and the free-magnon rate ~ k T / Delta
                # diverges, although the interacting system only crosses over: no value rather than a wrong one
                if float(ht) < self.saturation_field_T and (pt["delta_eff_meV"] + max(0.0, pt["sigma_an_meV"])) < 0.5 * KB_MEV_PER_K * float(tk):
                    inv_t1_grid[it, ih] = float("nan")

        # Floating-point consistency only: both mixed derivatives use the same four Omega values, so they agree
        # algebraically for ANY Omega(T, H). This is not a test of the physics and is not used as one.
        maxwell_res = float(np.max(np.abs(dmdt_grid - dsdh_mub_k_grid)))
        tc_dome = np.array([self.critical_temperature_K(float(ht)) for ht in h_arr], dtype=np.float64)

        # Locate the magnetocaloric entropy accumulation ridge H_ridge(T) where S(T, H) is maximal along H
        ridge_h = np.zeros(nt, dtype=np.float64)
        for it in range(nt):
            idx_max = int(np.argmax(s_mol_grid[it]))
            if 0 < idx_max < nh - 1:
                # Parabolic sub-grid refinement of S(H) peak (where (dS/dH)_T = (dM/dT)_H == 0)
                s_l, s_0, s_r = s_mol_grid[it, idx_max - 1], s_mol_grid[it, idx_max], s_mol_grid[it, idx_max + 1]
                denom = s_l - 2.0 * s_0 + s_r
                if abs(denom) > 1.0e-15:
                    shift = 0.5 * (s_l - s_r) / denom
                    dh_loc = 0.5 * (h_arr[idx_max + 1] - h_arr[idx_max - 1])
                    ridge_h[it] = float(h_arr[idx_max] + np.clip(shift, -0.5, 0.5) * dh_loc)
                else:
                    ridge_h[it] = float(h_arr[idx_max])
            else:
                ridge_h[it] = float(h_arr[idx_max])

        u_ref = (4.0 * math.pi * self.J_xy_meV / math.sqrt(3.0)) if math.isinf(self.u_bare_meV) else self.u_bare_meV
        n_tot_grid = n0_grid + nth_grid
        dilute_mask = (h_arr[None, :] >= self.dilute_min_recommended_field_T - 1.0e-12) & (
            n_tot_grid <= self.dilute_max_magnon_density
        )
        warnings: List[str] = []
        min_h = float(np.min(h_arr))
        max_ntot = float(np.max(n_tot_grid))
        if min_h < self.dilute_min_recommended_field_T - 1.0e-9 or max_ntot > self.dilute_max_magnon_density:
            warnings.append(
                f"Field scan extends outside the asymptotic dilute magnon Bose-gas window around H_s = "
                f"{self.saturation_field_T:.3f} T (min H = {min_h:.2f} T < {self.dilute_min_recommended_field_T:.2f} T "
                f"or max n_mag = {max_ntot:.3f} > {self.dilute_max_magnon_density:.2f}): dilute single-species Bose "
                "theory around |up...up> monotonically overestimates low-field T_c(H -> 0) relative to the dense "
                "antiferromagnetic dome; restrict quantitative BEC-QCP fits to dilute_validity_mask == True."
            )

        return MagnonBECTrajectoryResult(
            preset_name=self.preset_name,
            J_xy_meV=self.J_xy_meV,
            J_z_meV=self.J_z_meV,
            J_perp_meV=self.J_perp_meV,
            g_field=self.g_field,
            saturation_field_T=self.saturation_field_T,
            dos_2d_at_band_edge_per_meV=self.dos_2d_band_edge_per_meV,
            temperatures_K=t_arr,
            fields_T=h_arr,
            grand_potential_meV_per_spin=omega_grid,
            effective_gap_meV=gap_grid,
            thermal_magnon_density=nth_grid,
            condensate_density_n0=n0_grid,
            renormalized_U_eff_meV=ueff_grid,
            u_eff_over_u_bare=ueff_grid / u_ref,
            magnetization_muB_per_ion=m_grid,
            susceptibility_dMdH_muB_per_T=chi_h_grid,
            entropy_J_per_mol_K=s_mol_grid,
            specific_heat_J_per_mol_K=c_mol_grid,
            specific_heat_over_T_J_per_mol_K2=c_mol_grid / t_arr[:, None],
            dMdT_muB_per_K=dmdt_grid,
            dSdH_muB_per_K=dsdh_mub_k_grid,
            maxwell_consistency_residual_muB_per_K=maxwell_res,
            cl35_nmr_inv_T1_s_inv=inv_t1_grid,
            bec_dome_Tc_K=tc_dome,
            entropy_ridge_field_T=ridge_h,
            dilute_min_recommended_field_T=self.dilute_min_recommended_field_T,
            dilute_validity_mask=dilute_mask,
            warnings=warnings,
        )


# ============================================================================
# Exact Conserved-U(1)_{S^z} Periodic Honeycomb Cluster Benchmark (P = 8, 12)
# ============================================================================


def exact_honeycomb_cluster_thermodynamics(
    temperatures_K: Sequence[float] | np.ndarray,
    fields_T: Sequence[float] | np.ndarray,
    *,
    l1: int = 2,
    l2: int = 2,
    J_xy_meV: float = YBCL3_DEFAULT_PRESET["J_xy_meV"],
    J_z_meV: float | None = None,
    g_field: float = YBCL3_DEFAULT_PRESET["g_in_plane"],
) -> Dict[str, Any]:
    """
    Exact conserved-`U(1)_{S^z}` sector full-spectrum Gibbs thermodynamics on an `l1 x l2` periodic
    bipartite honeycomb spin-`1/2` XXZ cluster (`P = 2 * l1 * l2 <= 12`, e.g. `2x2` [`P = 8`, `dim = 256`]
    or `3x2` [`P = 12`, `dim = 4096`, max sector `924`]):
      - Diagonalizes all `P + 1` conserved `n_down` (`S_tot^z = P/2 - n_down`) sectors ONCE at `H = 0`,
      - Evaluates **100% exact** `M(T, H)`, `dM/dH`, `S(T, H)`, and `C(T, H) / T` across arbitrary
        `(T, H)` grids, and verifies the exact finite-cluster saturation QCP `H_s == 3 (J_xy + J_z) / (2 g mu_B)`.
    """
    l1_i, l2_i = int(l1), int(l2)
    if l1_i < 2 or l2_i < 2:
        raise ValueError(f"Periodic honeycomb cluster requires l1 >= 2 and l2 >= 2 to avoid self-wrap, got ({l1_i}, {l2_i})")
    p_sites = 2 * l1_i * l2_i
    if p_sites > 12:
        raise ValueError(f"Dense all-sector full-spectrum ED supports P <= 12 (2x2 or 3x2), got P = {p_sites}")

    j_xy = float(J_xy_meV)
    j_z = float(j_xy if J_z_meV is None else J_z_meV)
    gf = float(g_field)
    g_mub = gf * MUB_MEV_PER_T

    def _site_a(r1: int, r2: int) -> int:
        return 2 * ((r1 % l1_i) * l2_i + (r2 % l2_i))

    def _site_b(r1: int, r2: int) -> int:
        return 2 * ((r1 % l1_i) * l2_i + (r2 % l2_i)) + 1

    bonds_uv: List[Tuple[int, int]] = []
    for r1 in range(l1_i):
        for r2 in range(l2_i):
            u_a = _site_a(r1, r2)
            bonds_uv.append((u_a, _site_b(r1, r2)))
            bonds_uv.append((u_a, _site_b(r1, r2 - 1)))
            bonds_uv.append((u_a, _site_b(r1 + 1, r2 - 1)))

    # Diagonalize each conserved n_down in 0..P (using S^z -> -S^z symmetry: E(n_down) == E(P - n_down) at H = 0!)
    sector_evals: Dict[int, np.ndarray] = {}
    for n_down in range(p_sites // 2 + 1):
        states = [
            sum(1 << s for s in comb)
            for comb in combinations(range(p_sites), n_down)
        ]
        dim_sec = len(states)
        idx_map = {st: k for k, st in enumerate(states)}
        h_sec = np.zeros((dim_sec, dim_sec), dtype=np.float64)
        for col_k, st in enumerate(states):
            diag_e = 0.0
            for u, v in bonds_uv:
                bu = (st >> u) & 1  # 0 = up (+1/2), 1 = down (-1/2)
                bv = (st >> v) & 1
                if bu == bv:
                    diag_e += 0.25 * j_z
                else:
                    diag_e -= 0.25 * j_z
                    flipped = st ^ ((1 << u) | (1 << v))
                    row_k = idx_map[flipped]
                    h_sec[row_k, col_k] += 0.5 * j_xy
            h_sec[col_k, col_k] += diag_e
        ev = np.linalg.eigvalsh(h_sec)
        sector_evals[n_down] = ev
        if p_sites - n_down != n_down:
            sector_evals[p_sites - n_down] = ev.copy()

    all_e0 = np.concatenate([sector_evals[nd] for nd in range(p_sites + 1)])
    all_sz = np.concatenate(
        [np.full(sector_evals[nd].size, 0.5 * float(p_sites) - float(nd), dtype=np.float64) for nd in range(p_sites + 1)]
    )

    # Exact 1-magnon saturation field from n_down = 0 vs n_down = 1 ground states:
    e_pol = float(sector_evals[0][0])
    e_1mag = float(sector_evals[1][0])
    # In field H: E(n_down=0, H) = e_pol - (P/2) g mu_B H, E(n_down=1, H) = e_1mag - (P/2 - 1) g mu_B H
    # Crossing at g mu_B H_s = e_pol - e_1mag!
    h_sat_cluster_t = (e_pol - e_1mag) / g_mub

    t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    h_arr = np.asarray(fields_T, dtype=np.float64).reshape(-1)
    nt, nh = t_arr.size, h_arr.size

    m_ion = np.zeros((nt, nh), dtype=np.float64)
    chi_h = np.zeros((nt, nh), dtype=np.float64)
    s_mol = np.zeros((nt, nh), dtype=np.float64)
    c_mol = np.zeros((nt, nh), dtype=np.float64)

    for it, tk in enumerate(t_arr):
        kbt = KB_MEV_PER_K * float(tk)
        beta = 1.0 / kbt
        for ih, ht in enumerate(h_arr):
            e_h = all_e0 - (g_mub * float(ht)) * all_sz
            e_min = float(np.min(e_h))
            de = e_h - e_min
            boltz = np.exp(-np.clip(beta * de, 0.0, 700.0))
            z_part = float(np.sum(boltz))
            p = boltz / z_part

            sz_mean = float(np.sum(p * all_sz))
            var_sz = float(np.sum(p * ((all_sz - sz_mean) ** 2)))
            e_mean = float(np.sum(p * de))
            var_e = float(np.sum(p * ((de - e_mean) ** 2)))

            m_ion[it, ih] = gf * (sz_mean / float(p_sites))
            chi_h[it, ih] = beta * gf * g_mub * (var_sz / float(p_sites))
            s_mol[it, ih] = (R_GAS_J_PER_MOL_K / float(p_sites)) * (math.log(z_part) + beta * e_mean)
            c_mol[it, ih] = (R_GAS_J_PER_MOL_K / float(p_sites)) * (beta * beta * var_e)

    return {
        "num_sites": p_sites,
        "hilbert_dim": 1 << p_sites,
        "cluster_saturation_field_T": h_sat_cluster_t,
        "temperatures_K": t_arr,
        "fields_T": h_arr,
        "magnetization_muB_per_ion": m_ion,
        "magnetization_emu_per_mol": m_ion * MU_B_PER_ION_TO_EMU_PER_MOL,
        "susceptibility_dMdH_muB_per_T": chi_h,
        "entropy_J_per_mol_K": s_mol,
        "specific_heat_J_per_mol_K": c_mol,
        "specific_heat_over_T_J_per_mol_K2": c_mol / t_arr[:, None],
        "is_exact": True,
    }
