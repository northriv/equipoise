# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
lab.py — Agentic Quantum Spin Laboratory Core: Unified Spin-Model Schema,
Exact Symbolic Pauli Commutator Diagnostics, Algebraic Solver Guardrails,
Deterministic Validation Certificates, and Standalone Interactive HTML Reports.

Bridges natural-language / CLI / MCP model specifications to Equipoise's exact
and variational backends without duplicating physics engines:
  1. `SpinModelSpec`: JSON-serializable specification across 6 canonical spin-1/2
     lattice families (`kitaev_honeycomb`, `kitaev_heisenberg`, `jkgamma_j3`,
     `toric_code_2d`, `heisenberg_xyz_chain`, `hyperhoneycomb_3d`) with locked
     `S^alpha = sigma^alpha / 2` and `-mu_B B . (g S)` conventions.
  2. `pauli_commutator_table` & `analyze_model`: Exact `O(M_1 * M_2 * P)`
     symplectic operator commutator `(1/i)[A, B]` and normalized Hilbert-Schmidt
     norm `||[A, B]||_HS = sqrt(2^{-P} Tr([A,B]^dag [A,B]))` at arbitrary spin
     count `P` (zero `2^P` statevector allocation), verifying `[H, W_p]`,
     `[H, S_tot^alpha]`, discrete Pauli parities, time-reversal `Theta`,
     Kramers degeneracy, and 4-sublattice Klein duality `(J, K) <-> (-J, K + 2J)`.
  3. `select_solver` & `estimate_resources`: Algebraic predicate gate enforcing
     sign-problem, integrability, and Hilbert-space memory limits (refusing
     inapplicable requests such as QMC on `[H, W_p] != 0` frustrated models with
     exact commutator evidence and ranked valid alternatives).
  4. `run_experiment`, `compare_solvers`, `scan_parameter` & `render_experiment_html`:
     Executes `stabilizer`, `free_majorana`, `majorana_qmc`, `ed`, `camps`, or
     `mps` (auto-accelerating via `equipoise_cpp` when compiled), attaches a
     deterministic `ValidationCertificate` (`sigma_H^2 / P^2`, zero-field
     Majorana parity, geometry caveats, and interpretation guardrails), and
     exports reproducible JSON + zero-CDN standalone interactive HTML reports.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass, field, fields as _spec_fields, replace
import datetime
import inspect
import json
import math
import pathlib
import platform
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .boson import (
    BoseHubbardChain,
    run_bose_hubbard_mps,
)
from .camps import (
    CliffordAugmentedMPS,
    CliffordGate,
    PauliSumTable,
    build_stabilizer_disentangler,
    refine_excited_gap_with_pauli_probes,
)
from .clifford import affine_flag_born_pin
from .fermion import FermionicLatticeModel, run_fermionic_camps
from .impurity import (
    SingleImpurityAndersonChain,
    SpinHalfXXZChain,
    run_anderson_impurity_camps,
)
from .kondo import (
    KondoLatticeChain,
    MAX_KONDO_SECTOR_ED_DIM,
    MAX_PAM_SECTOR_ED_DIM,
    PeriodicAndersonChain,
    run_kondo_lattice_camps,
    run_periodic_anderson_camps,
)
from .multilayer_hubbard import (
    MAX_MULTILAYER_SECTOR_ED_DIM,
    MultilayerHubbardModel,
    run_multilayer_hubbard_camps,
)
from .tj_model import (
    HAS_TJ_CPP,
    MAX_TJ_SECTOR_ED_DIM_CPP,
    MAX_TJ_SECTOR_ED_DIM_PY,
    TJLatticeModel,
)
from .plateaus import (
    KAGOME_36_PRESETS,
    FrustratedSpin2DModel,
    MAX_PLATEAU_SECTOR_ED_DIM,
    audit_plateau_commensurability,
)
from .jkgamma import (
    CRYST_TO_CUBIC_MATRIX,
    JKGammaJ3Honeycomb,
    _PAULI_MUL_G,
    build_pauli_table_squared,
    deduplicate_pauli_terms,
    field_cryst_to_cubic,
    run_jkgamma_camps,
    stabilizer_renyi_entropy_exact_statevector,
    stabilizer_renyi_entropy_mps_markov,
    uniaxial_g_tensor_cubic,
)
from .kitaev import KitaevHoneycombModel, KitaevToricCode
from .kitaev3d import KitaevHyperhoneycomb3D
from .spin1 import (
    MAX_LOCAL_SECTOR_ED_DIM,
    MAX_SPIN1_HALF_DIM,
    Spin1HaldaneChain,
    run_spin1_mps,
)
from .stm import (
    RunNode,
    bind_scan_point_index,
    note_spins,
    scoped_solver_run,
)
from .units import coupling_unit, energy_to_mev, field_in_tesla, is_bohr_magneton, noted_g_tensors, single_g_tensor

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]

    HAS_CPP = True
except ImportError:
    _cpp = None
    HAS_CPP = False


MODEL_ALIASES: Dict[str, str] = {
    "kitaev": "kitaev_honeycomb",
    "kitaev_2d": "kitaev_honeycomb",
    "kitaev_honeycomb": "kitaev_honeycomb",
    "kh": "kitaev_heisenberg",
    "kitaev_heisenberg": "kitaev_heisenberg",
    "jkgamma": "jkgamma_j3",
    "jk_gamma": "jkgamma_j3",
    "jkgamma_j3": "jkgamma_j3",
    "toric": "toric_code_2d",
    "toric_code": "toric_code_2d",
    "toric_code_2d": "toric_code_2d",
    "heisenberg": "heisenberg_xyz_chain",
    "xyz": "heisenberg_xyz_chain",
    "heisenberg_chain": "heisenberg_xyz_chain",
    "heisenberg_xyz_chain": "heisenberg_xyz_chain",
    "kitaev_3d": "hyperhoneycomb_3d",
    "hyperhoneycomb": "hyperhoneycomb_3d",
    "hyperhoneycomb_3d": "hyperhoneycomb_3d",
    "hubbard": "hubbard_1d",
    "hubbard_1d": "hubbard_1d",
    "fermion_hubbard_1d": "hubbard_1d",
    "hubbard_2d": "hubbard_2d",
    "hubbard_ladder": "hubbard_2d",
    "hubbard_ladder_2d": "hubbard_2d",
    "hubbard_cylinder_2d": "hubbard_2d",
    "hubbard_2leg": "hubbard_2d",
    "tv": "tv_chain_1d",
    "tv_1d": "tv_chain_1d",
    "t_v_1d": "tv_chain_1d",
    "spinless_tv": "tv_chain_1d",
    "tv_chain_1d": "tv_chain_1d",
    "spin1": "spin1_haldane_chain",
    "spin_1": "spin1_haldane_chain",
    "spin1_chain": "spin1_haldane_chain",
    "spin1_haldane": "spin1_haldane_chain",
    "spin1_haldane_chain": "spin1_haldane_chain",
    "haldane": "spin1_haldane_chain",
    "haldane_chain": "spin1_haldane_chain",
    "aklt": "spin1_haldane_chain",
    "aklt_chain": "spin1_haldane_chain",
    "bose_hubbard": "bose_hubbard_1d",
    "bose_hubbard_1d": "bose_hubbard_1d",
    "bose_hubbard_chain": "bose_hubbard_1d",
    "extended_bose_hubbard": "bose_hubbard_1d",
    "bec": "bose_hubbard_1d",
    "bosonization": "bose_hubbard_1d",
    "siam": "anderson_impurity_1d",
    "siam_1d": "anderson_impurity_1d",
    "anderson_impurity": "anderson_impurity_1d",
    "anderson_impurity_1d": "anderson_impurity_1d",
    "kondo_impurity": "anderson_impurity_1d",
    "kondo_impurity_1d": "anderson_impurity_1d",
    "kondo_lattice": "kondo_lattice_1d",
    "kondo_lattice_1d": "kondo_lattice_1d",
    "kondo_heisenberg": "kondo_lattice_1d",
    "kondo_heisenberg_1d": "kondo_lattice_1d",
    "klm": "kondo_lattice_1d",
    "klm_1d": "kondo_lattice_1d",
    "periodic_anderson": "periodic_anderson_1d",
    "periodic_anderson_1d": "periodic_anderson_1d",
    "pam": "periodic_anderson_1d",
    "pam_1d": "periodic_anderson_1d",
    "multilayer_hubbard_2d": "multilayer_hubbard_2d",
    "multilayer_hubbard": "multilayer_hubbard_2d",
    "bilayer_hubbard": "multilayer_hubbard_2d",
    "bilayer_hubbard_2d": "multilayer_hubbard_2d",
    "trilayer_hubbard": "multilayer_hubbard_2d",
    "trilayer_hubbard_2d": "multilayer_hubbard_2d",
    "triangular": "triangular_2d",
    "triangular_2d": "triangular_2d",
    "triangular_heisenberg": "triangular_2d",
    "triangular_xxz": "triangular_2d",
    "kagome": "kagome_2d",
    "kagome_2d": "kagome_2d",
    "kagome_heisenberg": "kagome_2d",
    "kagome_xxz": "kagome_2d",
    "shastry_sutherland": "shastry_sutherland_2d",
    "shastry_sutherland_2d": "shastry_sutherland_2d",
    "ss_2d": "shastry_sutherland_2d",
    "orthogonal_dimer": "shastry_sutherland_2d",
    "srcu2bo32": "shastry_sutherland_2d",
    "custom_spin_lattice": "custom_spin_lattice",
    "custom_spin": "custom_spin_lattice",
    "spin_graph": "custom_spin_lattice",
    "crystal_spin": "custom_spin_lattice",
    "custom_fermion_lattice": "custom_fermion_lattice",
    "custom_fermion": "custom_fermion_lattice",
    "fermion_graph": "custom_fermion_lattice",
    "crystal_fermion": "custom_fermion_lattice",
    "tj": "tj_lattice",
    "t_j": "tj_lattice",
    "tj_1d": "tj_lattice",
    "tj_2d": "tj_lattice",
    "tj_ladder": "tj_lattice",
    "tj_multilayer": "tj_lattice",
    "bilayer_tj": "tj_lattice",
    "trilayer_tj": "tj_lattice",
    "tj_lattice": "tj_lattice",
}

SOLVER_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "ed": "ed",
    "lanczos": "ed",
    "lanczos_ed": "ed",
    "fermionic_ed": "ed",
    "spin1_ed": "ed",
    "bose_ed": "ed",
    "boson_ed": "ed",
    "sector_ed": "ed",
    "camps": "camps",
    "camps_flux": "camps",
    "camps_id": "camps_id",
    "fermionic_camps": "camps",
    "cagmps": "camps",
    "camps_u1": "camps_u1",
    "fermionic_camps_u1": "camps_u1",
    "mps": "mps",
    "dmrg": "mps",
    "fermionic_mps": "mps",
    "spin1_mps": "mps",
    "bose_mps": "mps",
    "boson_mps": "mps",
    "aklt_exact": "aklt_exact",
    "aklt_mps": "aklt_exact",
    "qmc": "majorana_qmc",
    "majorana_qmc": "majorana_qmc",
    "majorana": "free_majorana",
    "free_majorana": "free_majorana",
    "stabilizer": "stabilizer",
    "clifford": "stabilizer",
    "lswt": "lswt",
    "spin_wave": "lswt",
    "spinwave": "lswt",
}


class SolverRefusalError(ValueError):
    """Raised when a requested solver violates algebraic, sign-problem, or resource guardrails."""

    def __init__(self, message: str, structured: Dict[str, Any]):
        super().__init__(message)
        self.structured = structured


def list_supported_models() -> List[Dict[str, Any]]:
    """Returns structured metadata for all supported spin-1/2 model families and their solver rules."""
    return [
        {
            "family": "kitaev_honeycomb",
            "aliases": ["kitaev", "kitaev_2d"],
            "geometry": "2D honeycomb (l1 x l2 unit cells, P = 2*l1*l2 spins; torus/cylinder/open)",
            "hamiltonian": "H = sum_{<ij>_gamma} K_gamma S_i^gamma S_j^gamma - kappa sum_{<<ijk>>} sigma_i^a sigma_j^c sigma_k^b - mu_B sum_i B . (g S_i)",
            "spin_convention": "S^alpha = sigma^alpha / 2 (K > 0 antiferromagnetic, K < 0 ferromagnetic)",
            "native_solvers": ["free_majorana (B=0)", "majorana_qmc (T>0, B=0)", "ed (P<=18)", "camps (T=0, P<=36)", "mps (T=0, P<=36)"],
        },
        {
            "family": "kitaev_heisenberg",
            "aliases": ["kh"],
            "geometry": "2D honeycomb (l1 x l2 unit cells, P = 2*l1*l2 spins; torus/cylinder/open)",
            "hamiltonian": "H = sum_{<ij>_gamma} [ J S_i . S_j + K S_i^gamma S_j^gamma ] - mu_B sum_i B . (g S_i)",
            "spin_convention": "S^alpha = sigma^alpha / 2; admits 4-sublattice Klein duality (J, K) <-> (-J, K + 2J) at B = 0",
            "native_solvers": ["ed (P<=18)", "camps (T=0, P<=36)", "mps (T=0, P<=36)", "free_majorana / majorana_qmc ONLY when J=0 and B=0"],
        },
        {
            "family": "jkgamma_j3",
            "aliases": ["jkgamma", "jk_gamma"],
            "geometry": "2D honeycomb (l1 x l2 unit cells, P = 2*l1*l2 spins; torus/cylinder/open)",
            "hamiltonian": "H = sum_{<ij>_gamma} [ J S_i.S_j + K S_i^g S_j^g + Gamma(S_i^a S_j^b + S_i^b S_j^a) ] + J3 sum_{<ij>_3} S_i.S_j - mu_B sum_i B.(g S_i)",
            "spin_convention": "S^alpha = sigma^alpha / 2; supports cubic (Bx,By,Bz) and crystallographic (Ba,Bb,Bc*||[111]) fields + uniaxial g-tensor",
            "native_solvers": ["ed (P<=18)", "camps (T=0, P<=36)", "mps (T=0, P<=36)", "free_majorana / majorana_qmc ONLY at J=Gamma=J3=B=0"],
        },
        {
            "family": "toric_code_2d",
            "aliases": ["toric", "toric_code"],
            "geometry": "2D square lattice link spins on Lx x Ly torus (P = 2*Lx*Ly spins)",
            "hamiltonian": "H = -J_e sum_v A_v - J_m sum_p B_p - sum_l (hx sigma_l^x + hz sigma_l^z)",
            "spin_convention": "Pauli stabilizer star A_v = prod X_l and plaquette B_p = prod Z_l",
            "native_solvers": ["stabilizer (hx=hz=0, P<=1,000,000, TV=0 Born pinning & S_topo)", "ed (P<=18)", "camps / mps (P<=36 with field perturbations)"],
        },
        {
            "family": "heisenberg_xyz_chain",
            "aliases": ["heisenberg", "xyz", "heisenberg_chain"],
            "geometry": "1D spin-1/2 chain or periodic ring of P spins",
            "hamiltonian": "H = sum_{<ij>} [ Jx S_i^x S_j^x + Jy S_i^y S_j^y + Jz S_i^z S_j^z + D . (S_i x S_j) ] - sum_i B . S_i",
            "spin_convention": "S^alpha = sigma^alpha / 2 (Jx=Jy=Jz=J > 0 antiferromagnetic Heisenberg)",
            "native_solvers": ["ed (P<=18)", "camps (T=0, P<=64)", "mps (T=0, P<=64)"],
        },
        {
            "family": "hyperhoneycomb_3d",
            "aliases": ["kitaev_3d", "hyperhoneycomb"],
            "geometry": "3D (10,3)b trivalent hyperhoneycomb torus (L1 x L2 x L3 unit cells, P = 4*L1*L2*L3 spins)",
            "hamiltonian": "H = sum_{<ij>_gamma} K_gamma S_i^gamma S_j^gamma (free-Majorana Weyl spin liquid & decagon loop gas)",
            "spin_convention": "S^alpha = sigma^alpha / 2 (mapped to J_pauli = -K/4 in KitaevHyperhoneycomb3D)",
            "native_solvers": ["free_majorana (T=0 Weyl spectrum)", "majorana_qmc (T>0 sign-free loop-proliferation QMC, P<=864)"],
        },
        {
            "family": "hubbard_1d",
            "aliases": ["hubbard", "fermion_hubbard_1d"],
            "geometry": "1D spinful correlated electron chain or periodic ring (L sites, P = 2*L spin-orbitals, canonical sector (N_up, N_down))",
            "hamiltonian": "H = -t sum_{<ij>,s} (c_{is}^dag c_{js} + h.c.) - t' sum_{<<ij>>,s} (c_{is}^dag c_{js} + h.c.) + U sum_i n_{i,up} n_{i,dn} + V sum_{<ij>} n_i n_j",
            "spin_convention": "Canonical fermions {c_{is}, c_{j s'}^dag} = delta_{ij} delta_{ss'} mapped via site-interleaved Jordan-Wigner",
            "native_solvers": [
                "fermionic_ed / ed (sector-projected Lanczos, comb(L,N_up)*comb(L,N_dn) <= 650,000)",
                "fermionic_camps / camps (12-coset parity-even Z_2^F Clifford-Augmented MPS, P=2L<=64)",
                "fermionic_camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "fermionic_mps / mps (Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "hubbard_2d",
            "aliases": ["hubbard_ladder", "hubbard_ladder_2d", "hubbard_cylinder_2d", "hubbard_2leg"],
            "geometry": "2-leg ladder / 2D cylinder or open/torus lattice (l1 x l2 spatial sites, P = 2*l1*l2 spin-orbitals, canonical sector (N_up, N_down))",
            "hamiltonian": "H = -t sum_{<ij>_leg,s} (c_{is}^dag c_{js} + h.c.) - t_perp sum_{<ij>_rung,s} (c_{is}^dag c_{js} + h.c.) - t' sum_{<<ij>>_diag,s} (c_{is}^dag c_{js} + h.c.) + U sum_i n_{i,up} n_{i,dn} + V sum_{<ij>} n_i n_j",
            "spin_convention": "Rung-major site-interleaved Jordan-Wigner mapping; diagnoses repulsive-U d-wave-like rung-singlet vs rung-leg cross-orientation sign structure and finite-size S = 1 excitation energy",
            "native_solvers": [
                "fermionic_ed / ed (sector-projected Lanczos + triplet spin gap, comb(L,N_up)*comb(L,N_dn) <= 650,000, e.g. 6x2 doped ladder in 2^24 Fock space)",
                "fermionic_camps / camps (12-coset parity-even Z_2^F Clifford-Augmented MPS, P=2*l1*l2<=64)",
                "fermionic_camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "fermionic_mps / mps (2D snake Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "tv_chain_1d",
            "aliases": ["tv", "tv_1d", "t_v_1d", "spinless_tv"],
            "geometry": "1D spinless correlated fermion chain or periodic ring (L sites, P = L modes, canonical sector N_elec; CAGMPS benchmark)",
            "hamiltonian": "H = -t sum_{<ij>} (c_i^dag c_j + h.c.) + V sum_{<ij>} (n_i - 1/2)(n_j - 1/2) + V' sum_{<<ij>>} (n_i - 1/2)(n_j - 1/2)",
            "spin_convention": "Spinless fermions {c_i, c_j^dag} = delta_{ij} (Yosprakob et al., arXiv:2510.04164 convention)",
            "native_solvers": [
                "fermionic_ed / ed (sector-projected Lanczos, comb(L,N_elec) <= 650,000)",
                "fermionic_camps / camps (12-coset parity-even Z_2^F Clifford-Augmented MPS, P=L<=64)",
                "fermionic_camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "fermionic_mps / mps (Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "spin1_haldane_chain",
            "aliases": ["spin1", "spin1_chain", "spin1_haldane", "haldane", "haldane_chain", "aklt", "aklt_chain"],
            "geometry": "1D Spin-1 (d = 3 qutrit LocalHilbertSpace) open chain or periodic ring (L sites, Hilbert space dim = 3^L)",
            "hamiltonian": "H = sum_{<ij>} J [ S_i . S_j + beta_bq (S_i . S_j)^2 ] + D sum_i (S_i^z)^2 - hz sum_i S_i^z - hx sum_i S_i^x - hy sum_i S_i^y",
            "spin_convention": "Genuine d = 3 Spin-1 operators S^x, S^y, S^z in C^{3x3} (S(S+1) = 2); beta_bq = 1/3 is the integrable AKLT Valence-Bond-Solid point",
            "native_solvers": [
                "spin1_ed / ed (bipartite U(1) S_tot^z sector Lanczos + Haldane/edge gaps, dim <= 650,000, up to L=14 in 3^14 space)",
                "spin1_mps / mps / dmrg (sparse FSA-MPO 2-site DMRG with exact <H^2>-<H>^2 variance, string order O_str^z & SPT entanglement spectrum, L<=64)",
                "aklt_exact (analytical chi=2/4 AKLT MPS at beta_bq = 1/3, D = B = 0, E_0 = -(2/3) J N_bonds)",
            ],
        },
        {
            "family": "bose_hubbard_1d",
            "aliases": ["bose_hubbard", "bose_hubbard_chain", "extended_bose_hubbard", "bec", "bosonization"],
            "geometry": "1D truncated-Fock bosonic chain or periodic ring (L sites, d = n_max + 1 >= 2 LocalHilbertSpace, canonical sector N_bosons)",
            "hamiltonian": "H = -t sum_{<ij>} (b_i^dag b_j + b_j^dag b_i) + (U/2) sum_i n_i(n_i - 1) + V sum_{<ij>} n_i n_j - mu sum_i n_i",
            "spin_convention": "Canonical lattice bosons [b_i, b_j^dag] = delta_{ij} truncated at n_max >= 1 (n_max = 1 hard-core bosons map to spin-1/2 XXZ with exact Bethe-ansatz Tomonaga-Luttinger K_LL)",
            "native_solvers": [
                "bose_ed / ed (bipartite U(1)_N sector Lanczos + 1-RDM Penrose-Onsager quasi-condensate fraction f_cond + Mott charge gap, sector dim <= 650,000)",
                "bose_mps / mps / dmrg (arbitrary-d sparse FSA-MPO 2-site DMRG with exact <H^2>-<H>^2 variance, 1-RDM, S_n(q) & Tomonaga-Luttinger K_LL, L<=64)",
            ],
        },
        {
            "family": "anderson_impurity_1d",
            "aliases": ["siam", "siam_1d", "anderson_impurity", "kondo_impurity", "kondo_impurity_1d"],
            "geometry": "1D Single-Impurity Anderson / Kondo chain (site 0 correlated f-orbital + L-1 tight-binding or Hubbard-TLL bath sites, P = 2*L spin-orbitals)",
            "hamiltonian": "H = eps_f (n_{0,up}+n_{0,dn}) + U n_{0,up} n_{0,dn} - hz_imp S_0^z - V_hyb sum_s (c_{0s}^dag c_{1s}+h.c.) - t sum_{<ij>_bath,s} (c_{is}^dag c_{js}+h.c.) + U_bath sum_{i>=1} n_{i,up} n_{i,dn}",
            "spin_convention": "Canonical fermions mapped via site-interleaved Jordan-Wigner; defaults to particle-hole symmetric Kondo point eps_f = -U/2 when eps_f is omitted",
            "native_solvers": [
                "ed (canonical (N_up,N_dn) sector Lanczos + continued-fraction local retarded Green's function G_f^R(omega+i*eta), spectral A_f(omega) & Kondo screening cloud <S_cloud(R)^2>, dim <= 650,000)",
                "camps (12-coset parity-even Z_2^F Clifford-Augmented MPS with exact <H^2>-<H>^2 variance & <S_cloud(R)^2>, P=2L<=64)",
                "camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "mps (Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "kondo_lattice_1d",
            "aliases": ["kondo_lattice", "kondo_heisenberg", "kondo_heisenberg_1d", "klm", "klm_1d"],
            "geometry": "1D Kondo-Heisenberg lattice (L unit cells, P = 3*L qubits: 2*L conduction spin-orbitals + L localized S = 1/2 f-moments with S_{f,i}^2 = 3/4)",
            "hamiltonian": "H = -t sum_{<ij>,s} (c_{is}^dag c_{js}+h.c.) + J_K sum_i s_{c,i}.S_{f,i} + J_H sum_<ij> S_{f,i}.S_{f,j} + U_c sum_i n_{c,i,up} n_{c,i,dn} - hz sum_i (s_{c,i}^z + S_{f,i}^z)",
            "spin_convention": "Hybrid fermion-spin Jordan-Wigner mapping (conduction fermions on qubits 3i, 3i+1; localized spins S_{f,i} = sigma_{3i+2}/2 on qubits 3i+2); supports integer and half-integer S_tot^z (two_sz = 2*S_tot^z)",
            "native_solvers": [
                "ed (canonical (N_c, 2*S_tot^z) block-decomposed Lanczos ED with exact <S_tot^2>, spin/charge gaps, Doniach <s_c.S_f> vs <S_{f,i}.S_{f,i+1}>, S_ff(q) & <S_{tot,R}^2>, dim <= 800,000, up to L=8 / P=24)",
                "camps (bond-selective (12, 4, 4) Z_2^F-preserving Hybrid Fermion-Spin CAMPS disentangling local Kondo Bell singlets to chi=1, P=3L<=64)",
                "mps (hybrid Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "periodic_anderson_1d",
            "aliases": ["periodic_anderson", "pam", "pam_1d"],
            "geometry": "1D Periodic Anderson Model (L unit cells, 2*L spatial orbitals c_i & f_i, P = 4*L spin-orbitals)",
            "hamiltonian": "H = -t sum_{<ij>,s} (c_{is}^dag c_{js}+h.c.) - t_f sum_{<ij>,s} (f_{is}^dag f_{js}+h.c.) - V_hyb sum_{i,s} (c_{is}^dag f_{is}+h.c.) + eps_f sum_{i,s} n_{f,is} + U sum_i n_{f,i,up} n_{f,i,dn} - hz sum_i (s_{c,i}^z + s_{f,i}^z)",
            "spin_convention": "Canonical fermions mapped via orbital-interleaved Jordan-Wigner (c_{i,up}, c_{i,dn}, f_{i,up}, f_{i,dn}); defaults to symmetric Kondo point eps_f = -U/2 and half-filling N_up = N_dn = L",
            "native_solvers": [
                "ed (canonical (N_up, N_dn) Kronecker Lanczos ED + continued-fraction orbital-resolved spectral densities A_c(omega), A_f(omega) resolving the Kondo hybridization coherence gap & Schrieffer-Wolff J_K^SW = 8 V_hyb^2 / U, dim <= 860,000, up to L=6 / P=24)",
                "camps (12-coset parity-even Z_2^F Fermionic CAMPS with exact <H^2>-<H>^2 variance, P=4L<=64)",
                "camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "mps (Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "multilayer_hubbard_2d",
            "aliases": [
                "multilayer_hubbard",
                "bilayer_hubbard",
                "bilayer_hubbard_2d",
                "trilayer_hubbard",
                "trilayer_hubbard_2d",
            ],
            "geometry": "Stacked 2D Multilayer (Bilayer n_layers=2 / Trilayer n_layers=3) Hubbard-Heisenberg lattice (l1 x l2 x n_layers, N_sites = l1*l2*n_layers, P = 2*N_sites spin-orbitals)",
            "hamiltonian": "H = -t sum_{l,<r,r'>_xy,s}(c_{rls}^dag c_{r'ls}+h.c.) - t' sum_{l,<<r,r'>>_xy,s}(c_{rls}^dag c_{r'ls}+h.c.) - t_perp sum_{l,r,s}(c_{r,l,s}^dag c_{r,l+1,s}+h.c.) + U sum_{r,l} n_{r,l,up}n_{r,l,dn} + J_perp sum_{l,r} S_{r,l}.S_{r,l+1} + V_perp sum_{l,r} n_{r,l}n_{r,l+1} + sum_l eps_l sum_{r,s} n_{rls} - hz sum_{r,l} S_{r,l}^z",
            "spin_convention": "Column-spin-grouped vertical-rung Jordan-Wigner ordering q(col,spin,layer)=(2*col+spin)*n_layers+layer; exact 4-point Wick-subtracted interlayer s_+- & intralayer d_{x^2-y^2} pair correlations + trilayer OP/IP self-doping",
            "native_solvers": [
                "ed (real-symmetric Kronecker (N_up, N_down) BLAS/CSR Lanczos ED with 4-point Wick-subtracted interlayer s_+- & intralayer d_{x^2-y^2} pair diagnostics, band P_{BB}/P_{AA}/P_{BA} & trilayer OP/IP self-doping, dim <= 860,000, up to 3x2x2 Bilayer & 2x2x3 Trilayer P=24)",
                "camps (column-spin-grouped 12-coset parity-even Z_2^F Fermionic CAMPS disentangling interlayer bonding/singlet rungs to chi=1 at t=0, P<=64)",
                "camps_u1 (4-coset U(1)_N number-conserving CAMPS)",
                "mps (Jordan-Wigner 2-site DMRG baseline)",
            ],
        },
        {
            "family": "triangular_2d",
            "aliases": ["triangular", "triangular_heisenberg", "triangular_xxz"],
            "geometry": "2D Triangular Spin-1/2 lattice (l1 x l2 Bravais mesh or C_6 tilted 'bernu_12' [N=12] / 'bernu_21' [N=21] tori)",
            "hamiltonian": "H = sum_<ij> [ J (S_i^x S_j^x + S_i^y S_j^y) + Jz S_i^z S_j^z + D.(S_i x S_j) ] - mu_B sum_i B.(g S_i)",
            "spin_convention": "S^alpha = sigma^alpha / 2; quantum zero-point fluctuations stabilize the 3-sublattice K=(4*pi/3,0) m/m_sat = 1/3 (uud) plateau (2:1 NMR splitting)",
            "native_solvers": [
                "ed (bipartite U(1)_Sz Kronecker Lanczos up to N <= 22 across all sectors or high-field sectors up to N <= 36; full-space Lanczos P <= 18 when U(1) broken)",
                "solve_magnetization_plateaus (single-pass U(1)_Sz lower convex hull M(H, T), OYA commensurability audit & NMR superlattice splitting)",
                "camps / mps (2D snake-ordered Spin CAMPS / DMRG up to P <= 64)",
            ],
        },
        {
            "family": "kagome_2d",
            "aliases": ["kagome", "kagome_heisenberg", "kagome_xxz"],
            "geometry": "2D Kagome corner-sharing triangle lattice (l1 x l2 unit cells [P = 3*l1*l2] or D_6 tilted 'kagome_36' [P = 36, 12 cells] torus)",
            "hamiltonian": "H = sum_<ij> [ J (S_i^x S_j^x + S_i^y S_j^y) + Jz S_i^z S_j^z + D.(S_i x S_j) ] - mu_B sum_i B.(g S_i)",
            "spin_convention": "S^alpha = sigma^alpha / 2; hosts m/m_sat = 1/9, 1/3, 5/9, 7/9 plateaus and exact localized-magnon hexagon crystal (Delta m = 2/9 jump at h_sat = 2*Jz + J)",
            "native_solvers": [
                "ed (multi-threaded C++20 / Python bipartite U(1)_Sz Kronecker Lanczos across full [0, 1] sectors up to P = 27 and high-field sectors m >= 5/9, 7/9 on P = 36 'kagome_36')",
                "solve_magnetization_plateaus (exact U(1)_Sz Legendre convex hull + Schulenburg-Richter-Honecker zero-variance magnon-crystal certificate)",
                "camps / mps (Spin CAMPS / DMRG up to P <= 64)",
            ],
        },
        {
            "family": "shastry_sutherland_2d",
            "aliases": ["shastry_sutherland", "ss_2d", "orthogonal_dimer", "srcu2bo32"],
            "geometry": "2D Shastry-Sutherland orthogonal-dimer lattice (l1 x l2 4-spin cells = (2*l1)x(2*l2) square sites, P = 4*l1*l2, 2*l1*l2 orthogonal dimers)",
            "hamiltonian": "H = J sum_{<ij>_dimer} S_i.S_j + J' sum_{<ij>_square} S_i.S_j + sum D.(S_i x S_j) - mu_B sum_i B.(g S_i)",
            "spin_convention": "Standard SrCu2(BO3)2 convention [Miyahara & Ueda]: J (alias J_dimer, default 1.0) = intradimer diagonal coupling, J_prime (alias J_inter, default 0.5) = interdimer square coupling; exact zero-variance dimer-singlet product ground state E_0 = -(3/8) J P for J'/J < 0.675 (disentangled to chi = 1 in CAMPS) + triplon plateaus & 63Cu/11B NMR splitting",
            "native_solvers": [
                "ed (bipartite U(1)_Sz Kronecker Lanczos + exact dimer-singlet eigenstate residual verification)",
                "solve_magnetization_plateaus (exact U(1)_Sz Legendre convex hull + OYA supercell audit + Cu/11B NMR internal-field spectrum)",
                "camps / mps (dimer-adjacent 20-coset Spin CAMPS disentangling orthogonal dimer singlets to chi = 1, P <= 64)",
            ],
        },
        {
            "family": "custom_spin_lattice",
            "aliases": ["custom_spin", "spin_graph", "crystal_spin"],
            "geometry": "Arbitrary 1D/2D/3D Spin-1/2 crystal supercell or weighted bond graph (CrystalSpinGraph, optional RCM 1D bandwidth ordering)",
            "hamiltonian": "H = sum_{<uv>} S_u^T J_{uv} S_v - mu_B sum_i B.(g S_i) - sum_i h_{loc,i}.S_i",
            "spin_convention": "S^alpha = sigma^alpha / 2; routes U(1)_Sz graphs directly to C++20 u1_sz_sector_lanczos (P<=36) & plateau/NMR solvers, and general 3x3 Kitaev-Gamma-DM graphs to PauliSumTable / CAMPS / Purification / METTS / Barthel / Classical MC / LSWT",
            "native_solvers": [
                "ed (C++20 / Python bipartite U(1)_Sz Lanczos when [H, S_tot^z]=0; full-space Lanczos P<=18 otherwise)",
                "camps / mps (20-coset Spin CAMPS / DMRG with optional RCM bandwidth minimization, P<=64)",
                "lswt (Colpa para-unitary multi-sublattice LSWT)",
                "solve_magnetization_plateaus / run_purification_thermodynamics / run_finite_t_spin_dynamics / run_classical_spin_mc",
            ],
        },
        {
            "family": "custom_fermion_lattice",
            "aliases": ["custom_fermion", "fermion_graph", "crystal_fermion"],
            "geometry": "Arbitrary-graph & multi-orbital correlated fermion lattice (FermionGraphModel, P = 2*N_orb spinful or N_orb spinless, optional RCM ordering)",
            "hamiltonian": "H = -sum_{<ij>,s} t_{ij,s}(c_{is}^dag c_{js}+h.c.) + sum_{i,s} eps_{i,s} n_{is} + sum_i U_i n_{i,up}n_{i,dn} + sum_<ij> V_{ij} n_i n_j + sum_<ij> J_{ij} S_i.S_j",
            "spin_convention": "Orbital-interleaved Jordan-Wigner mapping; zero-overhead L2-resident BLAS-Kronecker (N_up, N_dn) sector Lanczos ED + 12-coset Z_2^F / 4-coset U(1)_N Fermionic CAMPS",
            "native_solvers": [
                "ed (BLAS-Kronecker (N_up, N_dn) sector Lanczos ED + <S_tot^2>, spin/charge gaps & 1-RDM natural orbitals, dim <= 860,000)",
                "camps / camps_u1 / mps (12-coset Z_2^F & 4-coset U(1)_N Fermionic CAMPS / DMRG, P<=64)",
                "SectorDecomposition (finite-T multi-sector thermodynamics & Matsubara G_{ab}(i*omega_n; T))",
            ],
        },
        {
            "family": "tj_lattice",
            "aliases": ["tj", "t_j", "tj_1d", "tj_2d", "tj_ladder", "tj_multilayer", "bilayer_tj", "trilayer_tj"],
            "geometry": "1D chain, 2D ladder/square, multilayer (bilayer/trilayer Lx x Ly x Lz), or custom graph on no-double-occupancy d = 3 space {|0>, |up>, |dn>} (P = N_sites)",
            "hamiltonian": "H = -sum_{<ij>,s} t_{ij}(tilde{c}_{is}^dag tilde{c}_{js}+h.c.) + sum_<ij> J_{ij}(S_i.S_j - (alpha_nn/4) n_i n_j) + sum_<ij> V_{ij} n_i n_j + H_{3-site}",
            "spin_convention": "Gutzwiller-projected d = 3 {|0>, |up>, |dn>} (n_i <= 1); combinadic (D_occ, D_spin) sector Lanczos ED + real-valued graded-JW FSA-MPO 2-site DMRG + optional full O(t^2/U) 3-site correlated hopping",
            "native_solvers": [
                "ed (Combinadic (D_occ, D_spin) canonical (N_up, N_dn) Lanczos ED + 4-point Wick-subtracted d_{x^2-y^2} / s_+- pairing, dim <= 12,000,000 C++20 / 1,500,000 Python)",
                "mps / dmrg (Graded-JW real-valued d = 3 FSA-MPO 2-site DMRG with White subspace mixing & exact <H^2> variance, N_sites <= 64)",
                "run_tj_thermodynamics / purification / compute_tj_dynamical_response (finite-T Exact Gibbs / cTPQ / TFD & Mott 1-x / 2x spectral transfer)",
            ],
        },
    ]


# The number of layers of the names that say it
_LAYERS_OF_NAME: Dict[str, int] = {
    f"{word}{rest}": n for word, n in (("bilayer_", 2), ("trilayer_", 3)) for rest in ("tj", "hubbard", "hubbard_2d")
}


# The inputs that hold one entry for each bond or site
_LONG_LISTS = ("custom_bonds", "custom_hoppings", "site_positions", "sublattice_labels")

# Pairs of names of one input: a new value under one of them replaces the one that was given under the other. A saved specification
# holds the first name of each pair, and both of the last one.
_NAMES_OF_ONE_INPUT = (
    ("J", "J_dimer"), ("Jz", "Jz_dimer"), ("J_prime", "J_inter"), ("Jz_prime", "Jz_inter"), ("D_aniso", "D"), ("beta_bq", "beta"),
    ("spectral_eta", "eta"), ("sz_target", "two_sz"),
)  # fmt: skip
_SECOND_NAMES = {second: first for first, second in _NAMES_OF_ONE_INPUT[:-1]}
_WRITTEN_UNDER_ANOTHER_NAME = {*_SECOND_NAMES, "hx", "hz", "boundary"}  # by `SpinModelSpec.to_dict`

# The families in which `vacancy_sites` can remove sites; the others refuse them
_WITH_VACANCIES = (
    "heisenberg_xyz_chain", "triangular_2d", "kagome_2d", "shastry_sutherland_2d", "custom_spin_lattice", "kitaev_honeycomb",
    "kitaev_heisenberg", "jkgamma_j3", "toric_code_2d", "hyperhoneycomb_3d", "spin1_haldane_chain", "hubbard_1d", "hubbard_2d",
    "tv_chain_1d", "tj_lattice",
)  # fmt: skip

# The inputs of the uniform field term
_FIELD_INPUTS = {"B_cubic", "hx", "hy", "hz", "h111", "B_cryst", "B_spherical_cryst", "mu_b", "g_ab", "g_c"}

# The inputs that are whole numbers
_WHOLE_NUMBERS = (
    "l1", "l2", "l3", "num_spins", "n_sites", "n_up", "n_down", "n_elec", "n_holes", "n_max", "n_bosons", "two_sz", "n_layers",
    "impurity_site", "pinning_sublattice",
)  # fmt: skip

# The numbers that `SpinModelSpec.with_param` changes, besides single components of `B_cubic`, `B_cryst` and `Dm`
_SCANNED_INPUTS = frozenset((
    "J", "K", "Kx", "Ky", "Kz", "Gamma", "J3", "kappa", "Jx", "Jy", "Jz", "Je", "Jm", "hx_toric", "hz_toric", "h111", "hx", "hz",
    "g_ab", "g_c", "mu_b", "t", "t_perp", "t_prime", "U", "V", "V_prime", "beta_bq", "D_aniso", "mu", "beta", "D", "V_hyb", "eps_f",
    "U_bath", "hz_imp", "V_imp", "J_K", "J_H", "U_c", "t_f", "J_perp", "V_perp", "V_intra", "delta_eps_inner", "J_prime", "Jz_prime",
    "J_dimer", "Jz_dimer", "J_inter", "Jz_inter", "pinning_field", "alpha_nn", "three_site_scale", "U_parent", "include_three_site",
    "n_elec", "n_up", "n_down", "n_holes", "sz_target", "two_sz", "n_bosons", "n_max",
))  # fmt: skip


@dataclass
class SpinModelSpec:
    """
    Canonical, JSON-serializable spin-1/2 model specification shared across Python API, CLI, and MCP.
    All exchange couplings (`J`, `K`, `Kx`, `Ky`, `Kz`, `Gamma`, `J3`, `Jx`, `Jy`, `Jz`, `Dm`) use
    spin-1/2 operators `S^alpha = sigma^alpha / 2` (except `toric_code_2d` stabilizer couplings
    `Je, Jm, hx, hz` and `kitaev_honeycomb` 3-spin `kappa`, which act directly on Pauli `sigma`).

    Wave vectors (`q_vectors`) are Cartesian in every solver, in the inverse unit of length of the site positions: neighbours are at distance 1
    in chains and in the square, honeycomb, Shastry-Sutherland and hyperhoneycomb lattices; the cells of the triangular and kagome lattices
    have the vectors (1, 0) and (1/2, sqrt(3)/2); custom lattices have their `site_positions`. The cells of the honeycomb lattice have the vectors
    (-sqrt(3)/2, -3/2) and (sqrt(3)/2, -3/2), its z bonds are along y; its points K are at the distance 4 pi / (3 sqrt(3)) from the center.
    """

    family: str = "jkgamma_j3"
    l1: int = 3
    l2: int = 3
    l3: int = 2
    num_spins: int | None = None
    bc_x: str = "open"
    bc_y: str = "periodic"
    boundary: str | None = None
    # Honeycomb couplings (S = sigma / 2)
    J: float = 0.0
    K: float = 1.0
    Kx: float | None = None
    Ky: float | None = None
    Kz: float | None = None
    Gamma: float = 0.0
    J3: float = 0.0
    kappa: float = 0.0
    # 1D XYZ + DM chain couplings (S = sigma / 2)
    Jx: float | None = None
    Jy: float | None = None
    Jz: float | None = None
    Dm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # 2D Toric Code couplings (Pauli sigma)
    Je: float = 1.0
    Jm: float = 1.0
    hx_toric: float = 0.0
    hz_toric: float = 0.0
    # External Zeeman field -mu_B B . (g S)
    h111: float | None = None
    B_cubic: Tuple[float, float, float] | None = None
    B_cryst: Tuple[float, float, float] | None = None
    B_spherical_cryst: Tuple[float, float, float] | None = None  # (B_mag, theta_deg, phi_deg)
    g_ab: float = 1.0
    g_c: float = 1.0
    mu_b: float = 1.0
    # Correlated fermionic lattice parameters (hubbard_1d, hubbard_2d, tv_chain_1d)
    n_sites: int | None = None
    t: float = 1.0
    t_perp: float | None = None
    t_prime: float = 0.0
    U: float = 4.0
    V: float = 0.0
    V_prime: float = 0.0
    n_up: int | None = None
    n_down: int | None = None
    n_elec: int | None = None
    # Generalized d >= 2 Spin-1 Haldane / AKLT chain parameters (spin1_haldane_chain; D and beta accepted as aliases)
    beta_bq: float = 0.0
    D_aniso: float = 0.0
    sz_target: int = 0
    beta: float | None = None
    D: float | None = None
    hz: float | None = None
    hx: float | None = None
    # Generalized d = n_max + 1 Bosonic lattice parameters (bose_hubbard_1d; note: on fixed-N hubbard_1d/hubbard_2d/tv_chain_1d sectors mu multiplies a constant particle count and does not shift within-sector energies)
    n_max: int = 3
    n_bosons: int | None = None
    mu: float = 0.0
    # Impurity & vacancy parameters (anderson_impurity_1d + vacancy/potential defects on Spin-1, XXZ, and Hubbard lattices)
    V_hyb: float = 0.5
    eps_f: float | None = None
    U_bath: float = 0.0
    hz_imp: float = 0.0
    vacancy_sites: Tuple[int, ...] = ()
    impurity_site: int | None = None
    V_imp: float = 0.0
    # Kondo-Heisenberg lattice & Periodic Anderson parameters (kondo_lattice_1d, periodic_anderson_1d)
    J_K: float = 2.0
    J_H: float = 0.0
    U_c: float = 0.0
    t_f: float = 0.0
    two_sz: int | None = None
    spectral_eta: float | None = None
    eta: float | None = None
    # Multilayer (Bilayer / Trilayer) 2D Hubbard-Heisenberg parameters (multilayer_hubbard_2d)
    n_layers: int | None = None
    J_perp: float = 0.0
    V_perp: float = 0.0
    V_intra: float = 0.0
    delta_eps_inner: float = 0.0
    layer_potentials: Tuple[float, ...] | None = None
    # Frustrated 2D magnetization-plateau lattice parameters (triangular_2d, kagome_2d, shastry_sutherland_2d)
    J_prime: float | None = None
    Jz_prime: float | None = None
    J_dimer: float | None = None
    Jz_dimer: float | None = None
    J_inter: float | None = None
    Jz_inter: float | None = None
    cluster_preset: str | None = None
    pinning_field: float = 0.0
    pinning_sublattice: int = 0
    # Generalized arbitrary crystal / graph parameters (custom_spin_lattice, custom_fermion_lattice)
    custom_bonds: Sequence[Any] | None = None
    custom_hoppings: Sequence[Any] | None = None
    site_positions: Sequence[Sequence[float]] | None = None
    sublattice_labels: Sequence[int] | None = None
    optimize_1d_ordering: bool = False
    # No-double-occupancy d = 3 t-J / multilayer t-J parameters (tj_lattice)
    n_holes: int | None = None
    alpha_nn: float = 1.0
    include_three_site: bool = False
    three_site_scale: float = 1.0
    U_parent: float | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Not an input: the record of the inputs that were given. `dataclasses.replace` hands it on to the copy.
    _given: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self._given, _GivenInputs) or self._given.values is not None:  # the constructor that `@dataclass` gives a subclass
            passed = {f.name: getattr(self, f.name) for f in _spec_fields(SpinModelSpec)}
            if self._given is None:  # it does not say which inputs were given: those that differ from the default
                passed = {f.name: passed[f.name] for f in _spec_fields(SpinModelSpec) if not _same_spec_field_value(passed[f.name], f.default)}
            return _construct_spec(self, passed)
        self.metadata = dict(self.metadata) if isinstance(self.metadata, Mapping) else {}
        fam_key = str(self.family).strip().lower().replace("-", "_")
        if fam_key not in MODEL_ALIASES:
            raise ValueError(f"Unknown model family {self.family!r}. Supported: {sorted(set(MODEL_ALIASES.values()))}")
        for name in _WHOLE_NUMBERS:
            if getattr(self, name) is not None:
                setattr(self, name, _whole_number(name, getattr(self, name)))
        if self.sz_target is not None:
            spin_1 = MODEL_ALIASES[fam_key] == "spin1_haldane_chain"
            _whole_number("sz_target" if spin_1 else "2 * sz_target", float(self.sz_target) * (1.0 if spin_1 else 2.0))
        layers = _LAYERS_OF_NAME.get(fam_key)
        if layers is not None:
            if self.n_layers is not None and self.n_layers != layers:
                raise ValueError(f"family={self.family!r} has {layers} layers, but n_layers={self.n_layers} is given.")
            self.n_layers = layers
        elif fam_key == "tj_1d":
            self.metadata.setdefault("tj_dim_hint", "1d")
        elif fam_key == "hubbard_2leg" and 2 not in (self.l1, self.l2):
            raise ValueError(f"family={self.family!r} has two legs, but l1={self.l1} and l2={self.l2} are given.")
        self.family = MODEL_ALIASES[fam_key]
        for name in _LONG_LISTS:
            if isinstance(getattr(self, name), np.ndarray):
                setattr(self, name, getattr(self, name).tolist())  # everywhere else these are lists, which are true if they have entries
        for name in ("custom_bonds", "custom_hoppings"):
            entries = getattr(self, name)
            if any(isinstance(b, Mapping) and any(v is None for v in b.values()) for b in entries or ()):
                from .lattice_graph import without_empty_keys

                setattr(self, name, [without_empty_keys(b) for b in entries])
        if self.n_max < 1 or self.n_max > 15:
            raise ValueError(f"n_max must satisfy 1 <= n_max <= 15 (got {self.n_max})")
        given = self._effective_explicit_keys()
        for name, alias in (("D_aniso", "D"), ("beta_bq", "beta"), ("spectral_eta", "eta")):
            v_name, v_alias = getattr(self, name), getattr(self, alias)
            if {name, alias} <= given and None not in (v_name, v_alias) and _differ(v_name, v_alias):
                raise ValueError(f"{name}={v_name!r} and {alias}={v_alias!r} are two names of one input and differ.")
        if self.D is not None:
            self.D_aniso = float(self.D)
        else:
            self.D_aniso = float(self.D_aniso)
        self.D = float(self.D_aniso)
        if self.beta is not None:
            self.beta_bq = float(self.beta)
        else:
            self.beta_bq = float(self.beta_bq)
        self.beta = float(self.beta_bq)
        if self.eta is not None and self.spectral_eta is None:
            self.spectral_eta = float(self.eta)
        if self.hx is not None or self.hz is not None:
            bx_init = float(self.hx) if self.hx is not None else 0.0
            bz_init = float(self.hz) if self.hz is not None else 0.0
            if self.B_cubic is None:
                if abs(bx_init) > 0.0 or abs(bz_init) > 0.0:
                    self.B_cubic = (bx_init, 0.0, bz_init)
            else:
                cur_b = [float(self.B_cubic[0]), float(self.B_cubic[1]), float(self.B_cubic[2])]
                if self.hx is not None:
                    if abs(cur_b[0]) > 1.0e-15 and _differ(cur_b[0], bx_init):
                        raise ValueError(f"Conflicting hx={bx_init!r} and B_cubic[0]={cur_b[0]!r}.")
                    cur_b[0] = bx_init
                if self.hz is not None:
                    if abs(cur_b[2]) > 1.0e-15 and _differ(cur_b[2], bz_init):
                        raise ValueError(f"Conflicting hz={bz_init!r} and B_cubic[2]={cur_b[2]!r}.")
                    cur_b[2] = bz_init
                self.B_cubic = (cur_b[0], cur_b[1], cur_b[2])
        if self.boundary is not None:
            for name, bc in _boundary_parts(self.boundary).items():
                if name in given and getattr(self, name) != bc and not (name == "bc_y" and _is_chain(self.family, self.metadata)):
                    raise ValueError(f"boundary={self.boundary!r} and {name}={getattr(self, name)!r} contradict each other.")
                setattr(self, name, bc)
        if self.bc_x not in ("periodic", "open") or self.bc_y not in ("periodic", "open"):
            raise ValueError("bc_x and bc_y must be 'periodic' or 'open'")
        self.Dm = (float(self.Dm[0]), float(self.Dm[1]), float(self.Dm[2]))
        self.V_hyb = float(self.V_hyb)
        self.eps_f = None if self.eps_f is None else float(self.eps_f)
        self.U_bath = float(self.U_bath)
        self.hz_imp = float(self.hz_imp)
        self.vacancy_sites = tuple(sorted({_whole_number("vacancy_sites", v) for v in self.vacancy_sites}))
        self.V_imp = float(self.V_imp)
        self.J_K = float(self.J_K)
        self.J_H = float(self.J_H)
        self.U_c = float(self.U_c)
        self.t_f = float(self.t_f)
        self.J_perp = float(self.J_perp)
        self.V_perp = float(self.V_perp)
        self.V_intra = float(self.V_intra)
        self.delta_eps_inner = float(self.delta_eps_inner)
        if self.layer_potentials is not None:
            self.layer_potentials = tuple(float(x) for x in self.layer_potentials)
        given = self._effective_explicit_keys()
        for name, alias in (("J", "J_dimer"), ("Jz", "Jz_dimer"), ("J_prime", "J_inter"), ("Jz_prime", "Jz_inter")):
            v_name, v_alias = getattr(self, name), getattr(self, alias)
            if name in given and None not in (v_name, v_alias) and _differ(v_name, v_alias):
                raise ValueError(f"{name}={v_name!r} and {alias}={v_alias!r} are two names of one coupling and differ.")
        if self.J_dimer is not None:
            self.J = float(self.J_dimer)
        if self.Jz_dimer is not None:
            self.Jz = float(self.Jz_dimer)
        if self.J_inter is not None:
            self.J_prime = float(self.J_inter)
        if self.Jz_inter is not None:
            self.Jz_prime = float(self.Jz_inter)
        self.J_prime = None if self.J_prime is None else float(self.J_prime)
        self.Jz_prime = None if self.Jz_prime is None else float(self.Jz_prime)
        self.cluster_preset = None if self.cluster_preset is None else str(self.cluster_preset).strip().lower()
        self.pinning_field = float(self.pinning_field)
        self.alpha_nn = float(self.alpha_nn)
        self.include_three_site = bool(self.include_three_site)
        self.three_site_scale = float(self.three_site_scale)
        self.U_parent = None if self.U_parent is None else float(self.U_parent)
        if self.B_cubic is not None:
            self.B_cubic = (float(self.B_cubic[0]), float(self.B_cubic[1]), float(self.B_cubic[2]))
        if self.B_cryst is not None:
            self.B_cryst = (float(self.B_cryst[0]), float(self.B_cryst[1]), float(self.B_cryst[2]))
        if self.B_spherical_cryst is not None:
            self.B_spherical_cryst = (
                float(self.B_spherical_cryst[0]),
                float(self.B_spherical_cryst[1]),
                float(self.B_spherical_cryst[2]),
            )
        if self.is_tj_lattice and self.custom_bonds is None and self.custom_hoppings is None:
            if not {"J", "J_dimer"} & given and abs(float(self.J)) < 1.0e-15 and not bool(self.metadata.get("allow_zero_J", False)):
                self.J = 4.0 * float(self.t) ** 2 / float(self.U) if "U" in given and self.U > 0.0 else 0.4
        elif (
            self.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d")
            and "J" not in given
            and "J_dimer" not in given
            and abs(float(self.J)) < 1.0e-15
            and (self.Jx is None or self.Jy is None)
        ):
            self.J = 1.0
        elif (
            self.family == "spin1_haldane_chain"
            and not ({"J", "J_dimer"} & given)
            and abs(float(self.J)) < 1.0e-15
            and (self.Jz is None or (self.Jx, self.Jy) != (None, None))
        ):
            self.J = float(next((j for j in (self.Jx, self.Jy) if j is not None), 1.0))
        if self.family in (
            "heisenberg_xyz_chain", "triangular_2d", "kagome_2d", "shastry_sutherland_2d", "custom_spin_lattice",
            "kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d", "toric_code_2d",
            "tv_chain_1d", "bose_hubbard_1d",
        ):
            sz_text = (
                f"sz_target / two_sz are not supported on {self.family!r}: its solvers return the lowest state of all S^z "
                "sectors. Remove them, or select the magnetization with a field along z."
            )
            if (self.two_sz is not None and int(self.two_sz) != 0) or abs(float(self.sz_target)) > 1.0e-15:
                raise ValueError(sz_text)
            if (self.two_sz is not None or "sz_target" in given) and (
                self.two_sz is not None
                or abs(float(self.pinning_field)) > 0.0
                or abs(float(self.hx_toric)) > 0.0
                or abs(float(self.hz_toric)) > 0.0
                or any(
                    b is not None and np.any(np.abs(np.asarray(b, dtype=np.float64)) > 0.0)
                    for b in (self.B_cubic, self.h111, self.B_cryst, self.B_spherical_cryst)
                )
            ):
                import warnings

                warnings.warn(sz_text, UserWarning, stacklevel=2)  # not refused: legacy saved dicts write sz_target = 0
        if self.is_spin1 and any(abs(float(d)) > 1.0e-15 for d in self.Dm):
            raise ValueError("Dzyaloshinskii-Moriya interaction Dm is not supported on spin1_haldane_chain.")
        if self.custom_bonds is not None and len(self.custom_bonds) > 0 and self.family not in (
            "custom_spin_lattice",
            "custom_fermion_lattice",
            "tj_lattice",
        ):
            suggested = (
                "custom_fermion_lattice"
                if (
                    self.is_fermionic
                    or self.is_impurity
                    or self.is_kondo_lattice
                    or self.is_periodic_anderson
                    or self.is_multilayer_hubbard
                )
                else "custom_spin_lattice"
            )
            raise ValueError(
                f"custom_bonds is not supported on {self.family!r}; use family={suggested!r}."
            )
        if self.custom_hoppings is not None and len(self.custom_hoppings) > 0 and self.family not in (
            "custom_fermion_lattice",
            "tj_lattice",
        ):
            raise ValueError(
                f"custom_hoppings is not supported on {self.family!r}; use family='custom_fermion_lattice' or 'tj_lattice'."
            )
        if self.is_bosonic and (
            bool(self.vacancy_sites)
            or self.impurity_site is not None
            or abs(float(self.V_imp)) > 1.0e-15
        ):
            raise ValueError(
                "vacancy_sites, impurity_site, and V_imp are not supported on bose_hubbard_1d."
            )
        has_dm = any(abs(float(d)) > 1.0e-15 for d in self.Dm)
        has_gamma = abs(float(self.Gamma)) > 1.0e-15
        has_j3 = abs(float(self.J3)) > 1.0e-15
        has_j = abs(float(self.J)) > 1.0e-15
        extra_input_notes: List[str] = []
        if self.family == "hyperhoneycomb_3d":
            if has_j:
                raise ValueError(
                    "Heisenberg coupling J is not supported on 'hyperhoneycomb_3d'; "
                    "use family='custom_spin_lattice' and encode J in custom_bonds."
                )
        always_torus = {
            "hyperhoneycomb_3d": "hyperhoneycomb_3d is always a 3-torus",
            "toric_code_2d": "toric_code_2d is always a torus",
        }.get(self.family, "" if self._preset_sites() is None else f"cluster_preset={self.cluster_preset!r} is always a torus")
        if always_torus and (self.bc_x != "periodic" or self.bc_y != "periodic"):
            if any(bc != "periodic" and {name, "boundary"} & given for name, bc in (("bc_x", self.bc_x), ("bc_y", self.bc_y))):
                import warnings

                bc_note = f"{always_torus}; the requested open boundary is not used."
                extra_input_notes.append(bc_note)
                warnings.warn(bc_note, UserWarning, stacklevel=2)
            self.bc_x, self.bc_y = "periodic", "periodic"
        for key in ("periodic_vectors", "lattice_vectors") if self.is_custom_spin_lattice else ():
            vectors = self.metadata.get(key)
            try:
                _ = [np.asarray(v, dtype=np.float64) for v in (() if vectors is None else vectors)]
            except (TypeError, ValueError):
                raise ValueError(f"metadata[{key!r}] must be a list of vectors, got {vectors!r}.") from None
        unit_cell = self.metadata.get("unit_cell_info") if self.is_custom_spin_lattice and self.site_positions is not None else None
        if isinstance(unit_cell, Mapping) and len(unit_cell.get("cell_coords") or ()) == len(self.site_positions):
            from .lattice_graph import noted_bonds, unit_cell_with_periods

            key = next((k for k in ("periodic_vectors", "lattice_vectors") if self.metadata.get(k) is not None), None)
            own_copies, doubt = bool(unit_cell.get("bonds_to_own_copies")), ""
            if key is not None:
                unit_cell, doubt = unit_cell_with_periods(unit_cell, self.site_positions, self.metadata[key], or_of_one_cell=key == "lattice_vectors")
                self.metadata["unit_cell_info"] = unit_cell
            if doubt == "order":
                extra_input_notes.append(
                    f"The site positions do not show how this lattice was turned. metadata[{key!r}] were taken in the order of the vectors of its unit cell."
                )
            elif doubt:
                import warnings

                turn_note = (
                    f"metadata[{key!r}] are in another order, or have other signs, than the vectors of the unit cell (metadata['unit_cell_info']), and the "
                    "site positions do not show whether the lattice was turned. Some bonds lead to other copies if it was. Give the vectors in the order of "
                    "those of the unit cell, or make the lattice again with CrystalSpinGraph.from_unit_cell."
                )
                extra_input_notes.append(turn_note)
                warnings.warn(turn_note, UserWarning, stacklevel=2)
            if unit_cell is None:
                import warnings

                del self.metadata["unit_cell_info"]
                period_note = (
                    f"metadata[{key!r}] are not the periods of the unit cell that this lattice was made of (metadata['unit_cell_info']). They are used "
                    "all the same: each bond leads to the nearest copy of its site, which can be another one for bonds longer than half the lattice. "
                    + "Those from a site to its own copy, which no list of bonds has, are left out. " * own_copies
                    + "CrystalSpinGraph.from_unit_cell notes where each bond leads."
                )
                extra_input_notes.append(period_note)
                warnings.warn(period_note, UserWarning, stacklevel=2)
            elif (
                "periodic" in unit_cell["bc"]  # without periods the steps of the bonds are those between the sites
                and unit_cell.get("explicit_bonds")
                and noted_bonds(unit_cell, self.site_positions)[1] > 1.0e-3 * float(np.max(np.abs(unit_cell["bravais_vectors"])))
            ):
                import warnings

                place_note = (
                    "The site positions are not those of the unit cell (metadata['unit_cell_info']), whose periods are kept. If all sites were turned "
                    "or are in another unit, give their periods as metadata['periodic_vectors'] as well, or make the lattice again with "
                    "CrystalSpinGraph.from_unit_cell."
                )
                extra_input_notes.append(place_note)
                warnings.warn(place_note, UserWarning, stacklevel=2)
        if _periods_are_only_named(self):
            import warnings

            ring_note = (
                f"boundary={self.boundary!r} adds no bonds to a list of bonds. It only says that some of them lead to copies of the cluster, whose periods "
                "belong into metadata['periodic_vectors']."
            )
            extra_input_notes.append(ring_note)
            warnings.warn(ring_note, UserWarning, stacklevel=2)
        if self.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "toric_code_2d", "hyperhoneycomb_3d"):
            for k_n in ("n_sites", "num_spins"):
                if getattr(self, k_n) is not None and int(getattr(self, k_n)) != self.P:
                    raise ValueError(
                        f"{self.family} {k_n}={getattr(self, k_n)} conflicts with the {self.P} spins of "
                        f"{'x'.join(str(x) for x in (self.l1, self.l2, self.l3)[: 3 if self.family == 'hyperhoneycomb_3d' else 2])} unit cells; "
                        "specify l1 and l2 explicitly."
                    )
        if self.vacancy_sites and self.family in _WITH_VACANCIES:
            n_all = self._sites_with_removed()
            outside = [v for v in self.vacancy_sites if not 0 <= v < n_all]
            if outside:
                raise ValueError(f"vacancy site {outside[0]} out of range [0, {n_all})")
            if len(self.vacancy_sites) == n_all:
                raise ValueError(f"All {n_all} sites were removed by vacancy_sites={list(self.vacancy_sites)}.")
        if self.family == "kitaev_honeycomb":
            if has_j:
                raise ValueError(
                    "Heisenberg coupling J is not supported on 'kitaev_honeycomb'; use family='kitaev_heisenberg' or 'jkgamma_j3'."
                )
            if has_gamma:
                raise ValueError(
                    "Off-diagonal coupling Gamma is not supported on 'kitaev_honeycomb'; use family='jkgamma_j3'."
                )
            if has_j3:
                raise ValueError(
                    "Third-neighbor coupling J3 is not supported on 'kitaev_honeycomb'; use family='jkgamma_j3'."
                )
            if has_dm:
                raise ValueError(
                    "Dzyaloshinskii-Moriya interaction Dm is not supported on 'kitaev_honeycomb'; "
                    "use family='custom_spin_lattice' and encode Dm in custom_bonds."
                )
        if abs(float(self.kappa)) > 1.0e-15 and self.family not in ("kitaev_honeycomb", "hyperhoneycomb_3d"):
            raise ValueError(
                f"The three-spin term kappa is implemented for 'kitaev_honeycomb' (and the free-Majorana 'hyperhoneycomb_3d'); "
                f"{self.family!r} would ignore it."
            )
        if self.family in ("kitaev_heisenberg", "hyperhoneycomb_3d"):
            if has_gamma:
                hint_g = (
                    "use family='jkgamma_j3'."
                    if self.family == "kitaev_heisenberg"
                    else "use family='custom_spin_lattice' and encode Gamma in custom_bonds."
                )
                raise ValueError(f"Off-diagonal coupling Gamma is not supported on {self.family!r}; {hint_g}")
            if has_j3:
                hint_j3 = (
                    "use family='jkgamma_j3'."
                    if self.family == "kitaev_heisenberg"
                    else "use family='custom_spin_lattice' and encode J3 in custom_bonds."
                )
                raise ValueError(f"Third-neighbor coupling J3 is not supported on {self.family!r}; {hint_j3}")
            if has_dm:
                raise ValueError(
                    f"Dzyaloshinskii-Moriya interaction Dm is not supported on {self.family!r}; "
                    "use family='custom_spin_lattice' and encode Dm in custom_bonds."
                )
        elif self.family == "jkgamma_j3":
            if has_dm:
                raise ValueError(
                    f"Dzyaloshinskii-Moriya interaction Dm is not supported on {self.family!r}; "
                    "use family='custom_spin_lattice' and encode Dm in custom_bonds."
                )
        elif self.family in (
            "triangular_2d",
            "kagome_2d",
            "shastry_sutherland_2d",
            "heisenberg_xyz_chain",
            "spin1_haldane_chain",
        ):
            if has_gamma:
                raise ValueError(
                    f"Off-diagonal coupling Gamma is not supported on {self.family!r}; "
                    "use family='jkgamma_j3', or family='custom_spin_lattice' and encode Gamma in custom_bonds."
                )
            if has_j3:
                raise ValueError(
                    f"Third-neighbor coupling J3 is not supported on {self.family!r}; "
                    "use family='custom_spin_lattice' and encode J3 in custom_bonds."
                )
        elif (
            self.is_fermionic
            or self.is_impurity
            or self.is_kondo_lattice
            or self.is_periodic_anderson
            or self.is_multilayer_hubbard
            or self.is_custom_fermion_lattice
            or self.is_bosonic
            or self.is_tj_lattice
        ):
            if has_dm and not self.is_tj_lattice:
                raise ValueError(f"Dzyaloshinskii-Moriya interaction Dm is not supported on {self.family!r}.")
            if has_gamma:
                raise ValueError(f"Off-diagonal coupling Gamma is not supported on {self.family!r}.")
            if has_j3:
                raise ValueError(f"Third-neighbor coupling J3 is not supported on {self.family!r}.")

        # Warn on explicitly supplied non-zero couplings that are unused by the chosen family (V32-55)
        unused_params: List[str] = []
        if not self.is_frustrated_2d_spin:
            if (
                not self.is_tj_lattice
                and ({"J_prime", "J_inter"} & given)
                and self.J_prime is not None
                and abs(float(self.J_prime)) > 1.0e-15
            ):
                unused_params.append(f"J_prime={self.J_prime}")
            if ({"Jz_prime", "Jz_inter"} & given) and self.Jz_prime is not None and abs(float(self.Jz_prime)) > 1.0e-15:
                unused_params.append(f"Jz_prime={self.Jz_prime}")
        if self.family not in (  # the spin-1 chain takes Jx = Jy = Jz as J and refuses anything else
            "heisenberg_xyz_chain", "triangular_2d", "kagome_2d", "shastry_sutherland_2d", "spin1_haldane_chain",
        ):  # fmt: skip
            for k_xyz in ("Jx", "Jy", "Jz"):
                if ({k_xyz, f"{k_xyz}_dimer"} & given) and getattr(self, k_xyz) is not None:
                    unused_params.append(f"{k_xyz}={getattr(self, k_xyz)}")
        if self.family not in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d"):
            if "K" in given and abs(float(self.K)) > 1.0e-15:
                unused_params.append(f"K={self.K}")
            for k_kit in ("Kx", "Ky", "Kz"):
                if k_kit in given and getattr(self, k_kit) is not None:
                    unused_params.append(f"{k_kit}={getattr(self, k_kit)}")
        if not self.is_spin1:
            if ({"D_aniso", "D"} & given) and abs(float(self.D_aniso)) > 1.0e-15:
                unused_params.append(f"D_aniso={self.D_aniso}")
            if ({"beta_bq", "beta"} & given) and abs(float(self.beta_bq)) > 1.0e-15:
                unused_params.append(f"beta_bq={self.beta_bq}")
        if self.family != "toric_code_2d":
            for k_tc in ("Je", "Jm", "hx_toric", "hz_toric"):
                if k_tc in given and abs(float(getattr(self, k_tc))) > 1.0e-15:
                    unused_params.append(f"{k_tc}={getattr(self, k_tc)}")
        if "pinning_field" in given and abs(float(self.pinning_field)) > 1.0e-15 and not self._pinned_sites():
            unused_params.append(f"pinning_field={self.pinning_field}")
        if self.family == "toric_code_2d":
            if "Gamma" in given and has_gamma:
                unused_params.append(f"Gamma={self.Gamma}")
            if "J3" in given and has_j3:
                unused_params.append(f"J3={self.J3}")
        if _family_takes_local_fields(self) or self.is_custom_spin_lattice or self.is_spin1:
            for k_ferm in ("t", "mu", "eps_f", "V_hyb", "U", "V"):
                if k_ferm in given and getattr(self, k_ferm) is not None and abs(float(getattr(self, k_ferm))) > 1.0e-15:
                    unused_params.append(f"{k_ferm}={getattr(self, k_ferm)}")
        # `mu` enters the t-J, boson and impurity models; the others have a fixed number of electrons and no such term
        unused_by_family = {
            "tv_chain_1d": ("J", "J_dimer", "U", "eps_f", "V_hyb", "mu"),
            "hubbard_1d": ("J", "J_dimer", "eps_f", "V_hyb", "mu"),
            "hubbard_2d": ("J", "J_dimer", "eps_f", "V_hyb", "mu"),
            "multilayer_hubbard_2d": ("J", "J_dimer", "V", "eps_f", "V_hyb", "mu"),
            "kondo_lattice_1d": ("J", "J_dimer", "U", "V", "eps_f", "V_hyb", "mu"),
            "periodic_anderson_1d": ("J", "J_dimer", "V", "mu"),
            "bose_hubbard_1d": ("J", "J_dimer", "eps_f", "V_hyb", "hx", "hz", "h111"),
            "anderson_impurity_1d": ("J", "J_dimer", "V"),
            "tj_lattice": ("eps_f", "V_hyb"),
            "toric_code_2d": ("J", "J_dimer"),
            "custom_fermion_lattice": ("eps_f", "V_hyb", "mu"),
        }.get(self.family, ())
        for k_un in unused_by_family:
            if k_un in given and getattr(self, k_un, None) is not None and abs(float(getattr(self, k_un))) > 1.0e-15:
                unused_params.append(f"{k_un}={getattr(self, k_un)}")
        for k_only, fams_only in _INPUTS_OF_SOME_FAMILIES.items():
            if (
                k_only in given
                and self.family not in fams_only
                and getattr(self, k_only) is not None
                and abs(float(getattr(self, k_only))) > 1.0e-15
            ):
                unused_params.append(f"{k_only}={getattr(self, k_only)}")
        if "V_imp" in given and abs(float(self.V_imp)) > 1.0e-15 and (
            self.impurity_site is None
            or int(self.impurity_site) in {int(v) for v in self.vacancy_sites or ()}
            or _family_takes_local_fields(self)
            or self.is_spin1
            or self.is_custom_spin_lattice
            or self.is_custom_fermion_lattice
        ):
            unused_params.append(f"V_imp={self.V_imp}")
        if self._tj_from_bond_list():
            for k_uni in (
                "t", "t_prime", "t_perp", "J", "J_dimer", "J_prime", "J_inter", "J_perp", "U", "V", "V_intra", "V_perp",
                "delta_eps_inner",
            ):  # fmt: skip
                if k_uni == "t" and any(isinstance(h, Mapping) and not {"t", "t_up"} & {*h} for h in self.custom_hoppings or ()):
                    continue  # the bonds without a hopping of their own have this one
                if k_uni in given and getattr(self, k_uni) is not None and abs(float(getattr(self, k_uni))) > 1.0e-15:
                    unused_params.append(f"{k_uni}={getattr(self, k_uni)}")
        if self.is_custom_fermion_lattice or self.is_custom_spin_lattice:
            uniform = ("t", "J", "J_dimer") if self.is_custom_fermion_lattice else ("J", "J_dimer", "Gamma", "J3")
            if self.is_custom_fermion_lattice and self.custom_bonds:  # without density bonds V is refused
                uniform += ("V", "V_prime")
            if self.is_custom_fermion_lattice and not bool(self.metadata.get("spinful", True)):
                uniform += ("U",)
            for k_uni in uniform:
                if k_uni in given and getattr(self, k_uni) is not None and abs(float(getattr(self, k_uni))) > 1.0e-15:
                    unused_params.append(f"{k_uni}={getattr(self, k_uni)}")
        if (
            (self.family == "toric_code_2d" or self.is_custom_spin_lattice or (self.is_tj_lattice and not self._dm_acts()))
            and "Dm" in given
            and any(abs(float(x)) > 1.0e-15 for x in (self.Dm or ()))
        ):
            unused_params.append(f"Dm={self.Dm}")
        unused_params += _unused_settings(self, given)
        # `analyze_model` repeats the text, so that results, saved pages and MCP answers carry it as well.
        self._unused_input_notes: Tuple[str, ...] = tuple(extra_input_notes)
        if unused_params:
            import warnings as _warnings

            param_note = f"Parameter(s) {', '.join(unused_params)} are not used by family={self.family!r} and will be ignored."
            self._unused_input_notes = (*self._unused_input_notes, param_note)
            _warnings.warn(param_note, UserWarning, stacklevel=2)

    def __setattr__(self, name: str, value: Any) -> None:
        """A field that is set later is a change of the given inputs, as in `dataclasses.replace`: it acts, or it is refused."""
        given = self.__dict__.get("_given")
        if isinstance(given, _GivenInputs) and given.values is not None and (name in given.values or name == "metadata"):
            self.__dict__.update(replace(self, **{name: value}).__dict__)
        else:  # during the construction, or not an input
            object.__setattr__(self, name, value)

    def __setstate__(self, state: Any) -> None:
        """Also reads the pickle files of older versions, which have only the names of the inputs that were given."""
        if "_given" not in state:
            metadata = dict(state.get("metadata") or {})
            metadata.setdefault("explicit_keys", sorted({"family", *state.get("_init_explicit_keys", ())}))
            names = {info.name for info in _spec_fields(type(self))} - _WRITTEN_UNDER_ANOTHER_NAME
            entries = {name: value for name, value in state.items() if name in names}
            state = vars(type(self).from_dict({**entries, "metadata": metadata}))
        self.__dict__.update(state)

    def _effective_explicit_keys(self) -> set[str]:
        """Names of the inputs that were given, by the constructor, by a saved specification or by a copy with changes."""
        return {*self._given.inputs, *self._given.by_name} if self._given is not None else set()

    def _resolve_spinful_filling(
        self,
        n_orbitals: int,
        *,
        n_holes: int | None = None,
        default_n_elec: int | None = None,
    ) -> Tuple[int | None, int | None, int | None]:
        eff_exp = self._effective_explicit_keys()
        has_two_sz = self.two_sz is not None
        has_sz_target = ("sz_target" in eff_exp) or (abs(float(self.sz_target)) > 1.0e-15)
        req_two_sz: int | None = None
        if has_two_sz and has_sz_target:
            if abs(float(self.two_sz) - 2.0 * float(self.sz_target)) > 1.0e-9:
                raise ValueError(
                    f"Conflicting two_sz={self.two_sz} and sz_target={self.sz_target} (expected two_sz == 2 * sz_target)."
                )
            req_two_sz = int(self.two_sz)
        elif has_two_sz:
            req_two_sz = int(self.two_sz)
        elif has_sz_target:
            val_2sz = 2.0 * float(self.sz_target)
            if abs(val_2sz - round(val_2sz)) > 1.0e-9:
                raise ValueError(f"sz_target={self.sz_target} must be an integer or half-integer.")
            req_two_sz = int(round(val_2sz))

        if (self.n_up is None) != (self.n_down is None) and self.n_elec is None:
            raise ValueError(
                "Partial spin-sector specification (only n_up or only n_down without n_elec) is ambiguous; "
                "specify both n_up and n_down, or specify n_elec."
            )
        if self.n_up is not None and self.n_down is None and self.n_elec is not None:
            nu = int(self.n_up)
            nd = int(self.n_elec) - nu
            if nu < 0 or nd < 0 or nu > n_orbitals or nd > n_orbitals:
                raise ValueError(
                    f"Invalid (n_up={nu}, n_down={nd}) from n_up={nu}, n_elec={self.n_elec} for {n_orbitals} orbitals."
                )
            if req_two_sz is not None and (nu - nd != req_two_sz):
                raise ValueError(
                    f"Conflicting n_up={nu}, n_elec={self.n_elec} (implies n_down={nd}, 2*Sz={nu - nd}) "
                    f"with requested two_sz={req_two_sz}."
                )
            return nu, nd, int(self.n_elec)
        if self.n_down is not None and self.n_up is None and self.n_elec is not None:
            nd = int(self.n_down)
            nu = int(self.n_elec) - nd
            if nu < 0 or nd < 0 or nu > n_orbitals or nd > n_orbitals:
                raise ValueError(
                    f"Invalid (n_up={nu}, n_down={nd}) from n_down={nd}, n_elec={self.n_elec} for {n_orbitals} orbitals."
                )
            if req_two_sz is not None and (nu - nd != req_two_sz):
                raise ValueError(
                    f"Conflicting n_down={nd}, n_elec={self.n_elec} (implies n_up={nu}, 2*Sz={nu - nd}) "
                    f"with requested two_sz={req_two_sz}."
                )
            return nu, nd, int(self.n_elec)
        if self.n_up is not None and self.n_down is not None:
            nu, nd = int(self.n_up), int(self.n_down)
            if self.n_elec is not None and (nu + nd != int(self.n_elec)):
                raise ValueError(f"Inconsistent n_up={nu}, n_down={nd}, and n_elec={self.n_elec}.")
            if req_two_sz is not None and (nu - nd != req_two_sz):
                raise ValueError(
                    f"Conflicting n_up={nu}, n_down={nd} (2*Sz={nu - nd}) with requested two_sz={req_two_sz}."
                )
            return nu, nd, self.n_elec
        if req_two_sz is not None:
            if self.n_elec is not None:
                ne = int(self.n_elec)
            elif n_holes is not None:
                ne = int(n_orbitals) - int(n_holes)
            elif default_n_elec is not None:
                ne = int(default_n_elec)
            else:
                ne = int(n_orbitals)
            if (ne + req_two_sz) % 2 != 0:
                raise ValueError(
                    f"Incompatible n_elec={ne} and two_sz={req_two_sz}: n_elec + two_sz must be even."
                )
            nu = (ne + req_two_sz) // 2
            nd = (ne - req_two_sz) // 2
            if nu < 0 or nd < 0 or nu > n_orbitals or nd > n_orbitals:
                raise ValueError(
                    f"Requested n_elec={ne}, two_sz={req_two_sz} gives invalid (n_up, n_down)=({nu}, {nd}) "
                    f"for {n_orbitals} orbitals."
                )
            return nu, nd, ne
        return self.n_up, self.n_down, self.n_elec

    @property
    def is_fermionic(self) -> bool:
        return self.family in ("hubbard_1d", "hubbard_2d", "tv_chain_1d")

    @property
    def is_spin1(self) -> bool:
        return self.family == "spin1_haldane_chain"

    @property
    def is_bosonic(self) -> bool:
        return self.family == "bose_hubbard_1d"

    @property
    def is_impurity(self) -> bool:
        return self.family == "anderson_impurity_1d"

    @property
    def is_kondo_lattice(self) -> bool:
        return self.family == "kondo_lattice_1d"

    @property
    def is_periodic_anderson(self) -> bool:
        return self.family == "periodic_anderson_1d"

    @property
    def is_multilayer_hubbard(self) -> bool:
        return self.family == "multilayer_hubbard_2d"

    @property
    def is_frustrated_2d_spin(self) -> bool:
        return self.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d")

    @property
    def is_custom_spin_lattice(self) -> bool:
        return self.family == "custom_spin_lattice"

    @property
    def is_custom_fermion_lattice(self) -> bool:
        return self.family == "custom_fermion_lattice"

    @property
    def is_tj_lattice(self) -> bool:
        return self.family == "tj_lattice"

    def _require_family(self, method: str, *families: str) -> None:
        """A conversion to one kind of model must not read the fields of another kind as if they were its own."""
        if self.family not in families:
            raise ValueError(f"{method}() needs a specification of family {' or '.join(map(repr, families))}, not {self.family!r}.")

    def to_spin_graph(self) -> Any:
        self._require_family("to_spin_graph", "custom_spin_lattice")
        from .lattice_graph import CrystalSpinGraph

        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        graph = CrystalSpinGraph(
            self._number_of_custom_spins(),
            list(self.custom_bonds or ()),
            site_positions=self.site_positions,
            sublattice_labels=self.sublattice_labels,
            three_color_labels=meta.get("three_color_labels"),
            B_field=self.resolved_b_cubic(),
            g_tensor=self.resolved_g_tensor() if self._g_tensor_given() else None,
            mu_b=self.mu_b,
            local_fields=meta.get("local_fields"),
            vacancy_sites=self.vacancy_sites,
            pinning_field=self.pinning_field,
            pinning_sublattice=self.pinning_sublattice,
            optimize_1d_ordering=bool(self.optimize_1d_ordering and not self.vacancy_sites),
            has_periodic_wrap_multiedges=bool(meta.get("has_periodic_wrap_multiedges", False)),
            label=str(self.cluster_preset or meta.get("custom_label") or "custom_spin_lattice"),
        )
        if isinstance(meta.get("unit_cell_info"), Mapping):
            graph._take_unit_cell(meta["unit_cell_info"])
        return self._with_notes(graph)

    def to_fermion_graph(self) -> Any:
        self._require_family("to_fermion_graph", "custom_fermion_lattice")
        from .lattice_graph import FermionGraphModel

        hops_in = list(self.custom_hoppings or ())
        raw_bonds = list(self.custom_bonds or ())
        dens_in: List[Tuple[int, int, float]] = []
        exch_in: List[Tuple[int, int, float]] = []
        pair_in: List[Tuple[int, int, float]] = []
        lists = {"density": dens_in, "exchange": exch_in, "pair_hopping": pair_in}
        for b in raw_bonds:
            for kd, val in _electron_bond_couplings(b, "density"):
                lists[kd].append((*_ends(b), val))
        n_orb = int(self.n_sites or self.num_spins or 0)
        if n_orb <= 0:
            max_i = 1
            for h in hops_in:
                u_i = int(h["u"]) if isinstance(h, Mapping) else int(h[0])
                v_i = int(h["v"]) if isinstance(h, Mapping) else int(h[1])
                max_i = max(max_i, u_i, v_i)
            n_orb = max_i + 1
        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        spinful = bool(meta.get("spinful", True))
        if self.vacancy_sites:
            raise ValueError("vacancy_sites is not supported on custom_fermion_lattice; omit vacant orbitals from custom_hoppings.")
        if abs(float(self.V)) > 1.0e-15 and not dens_in:
            raise ValueError(
                "Scalar V is not applied on custom_fermion_lattice; pass density-density bonds via custom_bonds instead."
            )
        if abs(float(self.V_prime)) > 1.0e-15 and not dens_in:
            raise ValueError(
                "Scalar V_prime is not applied on custom_fermion_lattice; pass density-density bonds via custom_bonds instead."
            )
        u_arg = meta.get("U_onsite") if meta.get("U_onsite") is not None else float(self.U)
        eps_arg = meta.get("onsite_potentials") if meta.get("onsite_potentials") is not None else 0.0
        _, _, bz = self._validate_fermionic_field_and_g_overrides(spinful=spinful)
        if spinful:
            nu_fg, nd_fg, ne_fg = self._resolve_spinful_filling(n_orb)
        else:
            nu_fg, nd_fg, ne_fg = self.n_up, self.n_down, self.n_elec
        graph = FermionGraphModel(
            n_orb,
            hops_in,
            spinful=spinful,
            U=u_arg,
            onsite_potentials=eps_arg,
            density_bonds=dens_in,
            exchange_bonds=exch_in,
            pair_hopping_bonds=pair_in,
            hz=bz,
            n_up=nu_fg,
            n_down=nd_fg,
            n_elec=ne_fg,
            site_positions=self.site_positions,
            orbital_labels=meta.get("orbital_labels"),
            optimize_1d_ordering=bool(self.optimize_1d_ordering and not self.vacancy_sites),
            label=str(self.cluster_preset or meta.get("custom_label") or "custom_fermion_lattice"),
        )
        return self._with_notes(graph)

    def resolved_frustrated_2d_couplings(self) -> Tuple[float, float, float, float]:
        exp = self._effective_explicit_keys()
        if self.Jx is not None or self.Jy is not None:
            j_default = float(self.J) if (({"J", "J_dimer"} & exp) or abs(self.J) > 1.0e-15) else 1.0
            jx = float(j_default if self.Jx is None else self.Jx)
            jy = float(j_default if self.Jy is None else self.Jy)
            if abs(jx - jy) > 1.0e-14:
                raise ValueError(
                    f"FrustratedSpin2DModel requires isotropic XY exchange (Jx == Jy), got Jx={jx}, Jy={jy}."
                )
            j_val = jx
            jz_val = j_val if self.Jz is None else float(self.Jz)
            jp = (0.5 if self.family == "shastry_sutherland_2d" else 0.0) if self.J_prime is None else float(self.J_prime)
            jzp = jp if self.Jz_prime is None else float(self.Jz_prime)
            return j_val, jz_val, jp, jzp
        if self.family == "shastry_sutherland_2d":
            # Literature SrCu2(BO3)2 convention: J (J_dimer, default 1.0) = intradimer diagonal coupling,
            # J_prime (J_inter, default 0.5) = interdimer square-lattice coupling.
            j_val = float(self.J) if (({"J", "J_dimer"} & exp) or abs(self.J) > 1.0e-15) else 1.0
            jz_val = j_val if self.Jz is None else float(self.Jz)
            jp = 0.5 if self.J_prime is None else float(self.J_prime)
            jzp = jp if self.Jz_prime is None else float(self.Jz_prime)
            return j_val, jz_val, jp, jzp
        j_val = float(self.J) if (({"J", "J_dimer"} & exp) or abs(self.J) > 1.0e-15) else 1.0
        jz_val = j_val if self.Jz is None else float(self.Jz)
        jp = 0.0 if self.J_prime is None else float(self.J_prime)
        jzp = jp if self.Jz_prime is None else float(self.Jz_prime)
        return j_val, jz_val, jp, jzp

    def _preset_sites(self) -> int | None:
        """Number of sites of the tilted torus that `cluster_preset` selects, whatever `l1` and `l2` are; `None` without one."""
        if self.family == "triangular_2d" and self.cluster_preset in ("bernu_12", "tilted_12", "bernu_21", "tilted_21"):
            return int(self.cluster_preset[-2:])
        return 36 if self.family == "kagome_2d" and self.cluster_preset in KAGOME_36_PRESETS else None

    def resolved_frustrated_2d_dims(self) -> Tuple[int, int]:
        l1_r, l2_r = int(self.l1), int(self.l2)
        if self.n_sites is not None or self.num_spins is not None:
            ns_explicit = int(self.n_sites if self.n_sites is not None else self.num_spins)
            n_preset = self._preset_sites()
            if n_preset is not None:
                if ns_explicit != n_preset:
                    raise ValueError(
                        f"{self.family} n_sites={ns_explicit} conflicts with the {n_preset} sites of "
                        f"cluster_preset={self.cluster_preset!r}."
                    )
                return l1_r, l2_r
            uc = 3 if self.family == "kagome_2d" else (4 if self.family == "shastry_sutherland_2d" else 1)
            if ns_explicit != l1_r * l2_r * uc:
                raise ValueError(
                    f"{self.family} n_sites={ns_explicit} conflicts with l1*l2*{uc}={l1_r}*{l2_r}*{uc}={l1_r * l2_r * uc}; "
                    "specify l1 and l2 explicitly."
                )
        return l1_r, l2_r

    def to_frustrated_2d_model(self) -> FrustratedSpin2DModel:
        if self.is_custom_spin_lattice:
            return self.to_spin_graph().to_frustrated_2d_model()
        if self.Jx is not None or self.Jy is not None:
            jx = float(self.J if self.Jx is None else self.Jx)
            jy = float(self.J if self.Jy is None else self.Jy)
            if abs(jx - jy) > 1.0e-14:
                raise ValueError(
                    f"FrustratedSpin2DModel requires isotropic XY exchange (Jx == Jy), got Jx={jx}, Jy={jy}."
                )
        l1_r, l2_r = self.resolved_frustrated_2d_dims()
        j_val, jz_val, jp, jzp = self.resolved_frustrated_2d_couplings()
        mod_f2d = FrustratedSpin2DModel(
            self.family,
            l1=l1_r,
            l2=l2_r,
            bc_x=self.bc_x,
            bc_y=self.bc_y,
            cluster_preset=self.cluster_preset,
            J=j_val,
            Jz=jz_val,
            J_prime=jp,
            Jz_prime=jzp,
            Dm=self.Dm,
            B_field=self.resolved_b_cubic(),
            g_tensor=self.resolved_g_tensor() if self._g_tensor_given() else None,
            mu_b=self.mu_b,
            vacancy_sites=self.vacancy_sites,
            pinning_field=self.pinning_field,
            pinning_sublattice=self.pinning_sublattice,
        )
        if isinstance(self.metadata, Mapping) and self.metadata.get("local_fields") is not None:
            site_fields = np.array(self.metadata["local_fields"], dtype=np.float64).reshape(mod_f2d.n_sites, 3)
            site_fields[list(mod_f2d.vacancy_sites)] = 0.0
            mod_f2d.local_hxy, mod_f2d.local_hz = site_fields[:, :2], site_fields[:, 2]
        return self._with_notes(mod_f2d)

    def _resolved_l3(self) -> int:
        """`l3`, or the number of layers of a t-J lattice for which it is not given (the default of `l3` does not act there)."""
        if self.is_tj_lattice and "l3" not in self._effective_explicit_keys() and not self._tj_from_bond_list():
            return int(self.resolved_tj_dims()[2])
        return self.l3

    def _resolved_n_layers(self) -> int | None:
        if self.is_multilayer_hubbard:
            return self.resolved_multilayer_dims()[2]
        return self.resolved_tj_dims()[2] if self.is_tj_lattice and not self._tj_from_bond_list() else self.n_layers

    def resolved_multilayer_dims(self) -> Tuple[int, int, int]:
        nl = int(self.n_layers) if self.n_layers is not None else max(2, int(self.l3))
        lx, ly = int(self.l1), int(self.l2)
        if self.n_sites is not None or self.num_spins is not None:
            ns_explicit = int(self.n_sites if self.n_sites is not None else self.num_spins)
            if ns_explicit != lx * ly * nl:
                raise ValueError(
                    f"multilayer_hubbard_2d n_sites={ns_explicit} conflicts with "
                    f"l1*l2*n_layers={lx}*{ly}*{nl}={lx * ly * nl}; specify l1, l2, and n_layers explicitly."
                )
        return lx, ly, nl

    def to_multilayer_hubbard_model(self) -> MultilayerHubbardModel:
        self._require_family("to_multilayer_hubbard_model", "multilayer_hubbard_2d")
        if self.vacancy_sites:
            raise ValueError("vacancy_sites is not supported on multilayer_hubbard_2d.")
        if self.impurity_site is not None and abs(float(self.V_imp)) > 1.0e-15:
            raise ValueError("impurity_site / V_imp is not supported on multilayer_hubbard_2d.")
        _, _, bz = self._validate_fermionic_field_and_g_overrides(spinful=True)
        lx, ly, nl = self.resolved_multilayer_dims()
        t_p = float(self.t_perp) if self.t_perp is not None else 1.0
        nu_ml, nd_ml, ne_ml = self._resolve_spinful_filling(lx * ly * nl)
        model = MultilayerHubbardModel(
            lx=lx,
            ly=ly,
            n_layers=nl,
            bc_x=self.bc_x,
            bc_y=self.bc_y,
            t=self.t,
            t_prime=self.t_prime,
            t_perp=t_p,
            U=self.U,
            J_perp=self.J_perp,
            V_perp=self.V_perp,
            V_intra=self.V_intra,
            delta_eps_inner=self.delta_eps_inner,
            layer_potentials=self.layer_potentials,
            hz=bz,
            n_up=nu_ml,
            n_down=nd_ml,
            n_elec=ne_ml,
            layer_fields=(self.metadata.get("layer_fields") if isinstance(self.metadata, Mapping) else None),
        )
        return self._with_notes(model)

    def resolved_tj_dims(self) -> Tuple[int, int, int]:
        if self._tj_from_bond_list():  # `l1`, `l2` and layers have no meaning there
            return int(self.to_tj_model().n_sites), 1, 1
        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        eff_exp = self._effective_explicit_keys()
        nl = int(self.n_layers) if self.n_layers is not None else (int(self.l3) if "l3" in eff_exp else 1)
        chain = meta.get("tj_dim_hint") == "1d" and nl == 1  # `l2` has no meaning there
        if self.n_sites is not None or self.num_spins is not None:
            ns_explicit = int(self.n_sites if self.n_sites is not None else self.num_spins)
            if nl >= 2 or ("l1" in eff_exp) or ("l2" in eff_exp and not chain):
                lx_e, ly_e = int(self.l1), 1 if chain else int(self.l2)
                if ns_explicit != lx_e * ly_e * nl:
                    raise ValueError(
                        f"{self.family} n_sites={ns_explicit} conflicts with "
                        f"l1*l2*n_layers={lx_e}*{ly_e}*{nl}={lx_e * ly_e * nl}; specify matching dimensions."
                    )
                return lx_e, ly_e, nl
            return ns_explicit, 1, 1
        return int(self.l1), 1 if chain else int(self.l2), nl

    def to_tj_model(self) -> TJLatticeModel:
        """
        The t-J model object. It has no term for `Dm`: its solvers refuse a specification in which `Dm` acts. It has the
        transverse field along x, and keeps the rotation to the axes of the specification in `spin_frame` and the inputs of the
        field in `spec_field`.
        """
        self._require_family("to_tj_model", "tj_lattice")
        model = self._tj_model_without_dm()
        given, meta = self._effective_explicit_keys(), self.metadata if isinstance(self.metadata, Mapping) else {}
        inputs = {key: getattr(self, key) for key in ("mu_b", "g_ab", "g_c") if key in given or getattr(self, key) != 1.0}
        noted = {key: meta[key] for key in ("g_tensor_override", "moment_g_tensor") if meta.get(key) is not None}
        model.spec_field = ({"B_cubic": self.resolved_b_cubic(), **inputs, "metadata": noted}, (model.hx, model.hz))
        model.dm_left_out = self.Dm if self._dm_acts() else None
        b_eff = float(self.mu_b) * (np.asarray(self.resolved_b_cubic(), dtype=np.float64) @ self.resolved_g_tensor())
        b_perp = math.hypot(float(b_eff[0]), float(b_eff[1]))
        if float(b_eff[1]) != 0.0 or float(b_eff[0]) < 0.0:
            cos_b, sin_b = float(b_eff[0]) / b_perp, float(b_eff[1]) / b_perp
            model.spin_frame = np.array([[cos_b, -sin_b, 0.0], [sin_b, cos_b, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return self._with_notes(model)

    def _tj_model_without_dm(self) -> TJLatticeModel:
        b_vec = np.asarray(self.resolved_b_cubic(), dtype=np.float64)
        eff_b = float(self.mu_b) * (b_vec @ self.resolved_g_tensor())
        # t-J is U(1)_z spin-rotation invariant; rotating (Bx_eff, By_eff, Bz_eff) around z maps By into Bx_eff = hypot(Bx, By).
        bx_eff = math.hypot(float(eff_b[0]), float(eff_b[1]))
        bz_eff = float(eff_b[2])
        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        eff_exp = self._effective_explicit_keys()
        inc3 = (
            bool(self.include_three_site)
            if "include_three_site" in eff_exp
            else bool(meta.get("include_three_site", self.include_three_site))
        )
        scale3 = (
            float(self.three_site_scale)
            if "three_site_scale" in eff_exp
            else float(meta.get("three_site_scale", self.three_site_scale))
        )
        alpha_v = (
            float(self.alpha_nn)
            if "alpha_nn" in eff_exp
            else float(meta.get("alpha_nn", self.alpha_nn))
        )
        u_par = self.U_parent if "U_parent" in eff_exp else meta.get("U_parent", self.U_parent)
        u_par_f = None if u_par is None else float(u_par)
        nh_arg = self.n_holes if self.n_holes is not None else meta.get("n_holes")
        nh_i = None if nh_arg is None else int(nh_arg)

        def _with_impurity_potential(raw_pots: Any, n_tot: int) -> Any:
            if self.impurity_site is None:
                return raw_pots
            imp_i = int(self.impurity_site)
            if not (0 <= imp_i < n_tot):
                raise ValueError(f"impurity_site={imp_i} out of range [0, {n_tot})")
            arr = (
                np.zeros(n_tot, dtype=np.float64)
                if raw_pots is None
                else np.array(raw_pots, dtype=np.float64, copy=True).reshape(n_tot)
            )
            arr[imp_i] += float(self.V_imp)
            return arr

        def _tj_default_n_elec(n_act: int) -> int:
            default_nh = 2 if n_act >= 6 else (1 if n_act >= 3 else 0)
            return max(0, n_act - default_nh)

        def _compact_tj_vacancies(base_m: TJLatticeModel) -> TJLatticeModel:
            n_tot = int(base_m.n_sites)
            for v_s in self.vacancy_sites:
                if not (0 <= int(v_s) < n_tot):
                    raise ValueError(f"vacancy site {v_s} out of range [0, {n_tot})")
            vac_set = {int(v_s) for v_s in self.vacancy_sites}
            act_sites = [i for i in range(n_tot) if i not in vac_set]
            if not act_sites:
                raise ValueError("Cannot remove all sites of tj_lattice via vacancy_sites.")
            old_to_new = {orig: idx for idx, orig in enumerate(act_sites)}
            was_custom = bool(getattr(base_m, "custom_mode", False))
            raw_hops = getattr(base_m, "_custom_hop_in", None) if was_custom else None
            raw_exch = getattr(base_m, "_custom_exch_in", None) if was_custom else None
            hops_act = [
                (old_to_new[int(u)], old_to_new[int(v)], float(tv))
                for u, v, tv in (raw_hops if raw_hops is not None else base_m.hop_bonds)
                if int(u) in old_to_new and int(v) in old_to_new
            ]
            exch_act = [
                (old_to_new[int(u)], old_to_new[int(v)], float(jv))
                for u, v, jv in (raw_exch if raw_exch is not None else base_m.exchange_bonds)
                if int(u) in old_to_new and int(v) in old_to_new
            ]
            dens_act = [
                (old_to_new[u], old_to_new[v], float(vv))
                for u, v, vv in base_m.density_bonds
                if u in old_to_new and v in old_to_new
            ]
            pots_act = np.asarray(base_m.site_potentials, dtype=np.float64)[act_sites] + float(base_m.mu)
            placed = not was_custom or base_m._has_explicit_positions  # the sites of a list of bonds have no place of their own
            nu_tj, nd_tj, ne_tj = self._resolve_spinful_filling(
                len(act_sites), n_holes=nh_i, default_n_elec=_tj_default_n_elec(len(act_sites))
            )
            compacted_tj = TJLatticeModel.from_custom_graph(
                len(act_sites),
                hops_act,
                None if was_custom and raw_exch is None else exch_act,  # follows again from the hoppings that are left
                density_bonds=dens_act if dens_act else None,
                U_parent=base_m.U_eff if base_m.include_three_site else u_par_f,
                include_three_site=inc3,
                three_site_scale=scale3,
                alpha_nn=alpha_v,
                site_potentials=pots_act,
                mu=self.mu,
                hz=bz_eff,
                hx=bx_eff,
                n_up=nu_tj,
                n_down=nd_tj,
                n_elec=ne_tj,
                n_holes=nh_i,
                site_positions=np.asarray(base_m.positions)[act_sites],  # the other sites stay where they are
                label=str(self.cluster_preset or meta.get("custom_label") or "tj_vacancies"),
            )
            compacted_tj._has_explicit_positions = placed
            compacted_tj.site_hz = np.asarray(base_m.site_hz, dtype=np.float64)[act_sites].copy()
            compacted_tj._mark_as_left(base_m, act_sites)
            return compacted_tj

        custom_tj = bool(meta.get("custom_tj_mode", False)) or self.custom_hoppings is not None or self.custom_bonds is not None
        if custom_tj:
            hops_t: List[Tuple[int, int, float]] = []
            for h in (self.custom_hoppings or ()):
                hops_t.append(_tj_hopping(h, self.t))
            exchs_t: List[Tuple[int, int, float]] = []
            dens_t: List[Tuple[int, int, float]] = []
            for b, kd, val in self._tj_couplings():
                if kd == "pair_hopping" and "J_pair" not in b:
                    raise ValueError("tj_lattice has no pair hopping (doubly occupied sites are excluded).")
                if kd != "pair_hopping":
                    (dens_t if kd == "density" else exchs_t).append((*_ends(b), val))
            ns_c = int(self.n_sites or self.num_spins or meta.get("n_sites_override") or 0)
            if ns_c <= 0:
                max_i = 1
                for bl in (hops_t, exchs_t, dens_t):
                    for u_i, v_i, _ in bl:
                        max_i = max(max_i, u_i, v_i)
                ns_c = max_i + 1
            exch_arg = exchs_t if (exchs_t or bool(meta.get("custom_tj_mode", False))) else None
            pots_c = _with_impurity_potential(meta.get("onsite_potentials"), ns_c)
            if self.vacancy_sites:
                base_c = TJLatticeModel.from_custom_graph(
                    ns_c,
                    hops_t,
                    exch_arg,
                    density_bonds=dens_t if dens_t else None,
                    U_parent=u_par_f,
                    include_three_site=inc3,
                    three_site_scale=scale3,
                    alpha_nn=alpha_v,
                    site_potentials=pots_c,
                    mu=self.mu,
                    hz=bz_eff,
                    hx=bx_eff,
                    n_up=0,
                    n_down=0,
                    site_positions=self.site_positions,
                    label=str(self.cluster_preset or meta.get("custom_label") or "tj_custom_graph"),
                )
                return _compact_tj_vacancies(base_c)
            nu_c, nd_c, ne_c = self._resolve_spinful_filling(
                ns_c, n_holes=nh_i, default_n_elec=_tj_default_n_elec(ns_c)
            )
            return TJLatticeModel.from_custom_graph(
                ns_c,
                hops_t,
                exch_arg,
                density_bonds=dens_t if dens_t else None,
                U_parent=u_par_f,
                include_three_site=inc3,
                three_site_scale=scale3,
                alpha_nn=alpha_v,
                site_potentials=pots_c,
                mu=self.mu,
                hz=bz_eff,
                hx=bx_eff,
                n_up=nu_c,
                n_down=nd_c,
                n_elec=ne_c,
                n_holes=nh_i,
                site_positions=self.site_positions,
                label=str(self.cluster_preset or meta.get("custom_label") or "tj_custom_graph"),
            )

        lx, ly, nl = self.resolved_tj_dims()
        j_given = {"J", "J_dimer"} & eff_exp or bool(meta.get("allow_zero_J", False))
        if u_par_f is None and not j_given and "U" in eff_exp and self.U > 0.0:  # then J = 4 t^2 / U
            u_par_f = float(self.U)
        j_val = float(self.J)
        jp_val = 0.0 if self.J_prime is None else float(self.J_prime)
        if nl >= 2:
            tp_val: float | None = float(self.t_perp) if self.t_perp is not None else 0.8
            jp_perp_val: float | None = float(self.J_perp)
            vp_val: float | None = float(self.V_perp)
        else:
            tp_val = (
                float(self.t_perp)
                if (self.t_perp is not None and ("t_perp" in eff_exp or bool(meta.get("explicit_t_perp", False)) or abs(float(self.t_perp)) > 1.0e-15))
                else (0.0 if bool(meta.get("explicit_t_perp", False)) else None)
            )
            jp_perp_val = (
                float(self.J_perp)
                if ("J_perp" in eff_exp or bool(meta.get("explicit_J_perp", False)) or abs(float(self.J_perp)) > 1.0e-15)
                else None
            )
            vp_val = (
                float(self.V_perp)
                if ("V_perp" in eff_exp or bool(meta.get("explicit_V_perp", False)) or abs(float(self.V_perp)) > 1.0e-15)
                else None
            )
        bcy = self.bc_y
        pots_lat = _with_impurity_potential(meta.get("onsite_potentials"), lx * ly * nl)
        if self.vacancy_sites:
            base_lat = TJLatticeModel(
                lx=lx,
                ly=ly,
                n_layers=nl,
                bc_x=self.bc_x,
                bc_y=bcy,
                t=self.t,
                t_prime=self.t_prime,
                t_perp=tp_val,
                J=j_val,
                J_prime=jp_val,
                J_perp=jp_perp_val,
                V_intra=(self.V_intra if abs(self.V_intra) > 1.0e-15 else self.V),
                V_perp=vp_val,
                alpha_nn=alpha_v,
                include_three_site=inc3,
                U_parent=u_par_f,
                three_site_scale=scale3,
                delta_eps_inner=self.delta_eps_inner,
                layer_potentials=self.layer_potentials,
                layer_fields=meta.get("layer_fields"),
                site_potentials=pots_lat,
                mu=self.mu,
                hz=bz_eff,
                hx=bx_eff,
                n_up=0,
                n_down=0,
                site_positions=self.site_positions,
                label=self.cluster_preset,
            )
            return _compact_tj_vacancies(base_lat)
        nu_tj, nd_tj, ne_tj = self._resolve_spinful_filling(
            lx * ly * nl, n_holes=nh_i, default_n_elec=_tj_default_n_elec(lx * ly * nl)
        )
        return TJLatticeModel(
            lx=lx,
            ly=ly,
            n_layers=nl,
            bc_x=self.bc_x,
            bc_y=bcy,
            t=self.t,
            t_prime=self.t_prime,
            t_perp=tp_val,
            J=j_val,
            J_prime=jp_val,
            J_perp=jp_perp_val,
            V_intra=(self.V_intra if abs(self.V_intra) > 1.0e-15 else self.V),
            V_perp=vp_val,
            alpha_nn=alpha_v,
            include_three_site=inc3,
            U_parent=u_par_f,
            three_site_scale=scale3,
            delta_eps_inner=self.delta_eps_inner,
            layer_potentials=self.layer_potentials,
            layer_fields=meta.get("layer_fields"),
            site_potentials=pots_lat,
            mu=self.mu,
            hz=bz_eff,
            hx=bx_eff,
            n_up=nu_tj,
            n_down=nd_tj,
            n_elec=ne_tj,
            n_holes=nh_i,
            site_positions=self.site_positions,
            label=self.cluster_preset,
        )

    def _validate_fermionic_field_and_g_overrides(self, *, spinful: bool | None = None) -> Tuple[float, float, float]:
        is_spinful = (self.family != "tv_chain_1d") if spinful is None else bool(spinful)
        bx, by, bz = self.resolved_b_cubic()
        b_vec = np.asarray((bx, by, bz), dtype=np.float64)
        eff_b = float(self.mu_b) * (b_vec @ self.resolved_g_tensor())
        bx_eff, by_eff, bz_eff = float(eff_b[0]), float(eff_b[1]), float(eff_b[2])
        if abs(bx) > 1e-14 or abs(by) > 1e-14 or abs(bx_eff) > 1e-14 or abs(by_eff) > 1e-14:
            raise ValueError(
                f"Transverse magnetic fields are not supported on {self.family!r}, only longitudinal Bz (hz): the field is "
                f"B=({bx:g}, {by:g}, {bz:g}), with the g tensor ({bx_eff:g}, {by_eff:g}, {bz_eff:g}) on the spins."
            )
        if not is_spinful and (abs(bz) > 1e-14 or abs(bz_eff) > 1e-14):
            raise ValueError(f"Magnetic field Bz={bz} is not supported on spinless {self.family!r}.")
        return bx_eff, by_eff, bz_eff

    def to_kondo_lattice_model(self) -> KondoLatticeChain:
        self._require_family("to_kondo_lattice_model", "kondo_lattice_1d")
        if self.vacancy_sites:
            raise ValueError("vacancy_sites is not supported on kondo_lattice_1d.")
        if self.impurity_site is not None and abs(float(self.V_imp)) > 1.0e-15:
            raise ValueError("impurity_site / V_imp is not supported on kondo_lattice_1d.")
        _, _, bz = self._validate_fermionic_field_and_g_overrides(spinful=True)
        if self.n_up is not None or self.n_down is not None:
            raise ValueError(
                "n_up and n_down are not valid for kondo_lattice_1d; specify n_elec and two_sz / sz_target instead."
            )
        eff_exp = self._effective_explicit_keys()
        has_two_sz = self.two_sz is not None
        has_sz_target = "sz_target" in eff_exp
        if has_two_sz and has_sz_target:
            if abs(float(self.two_sz) - 2.0 * float(self.sz_target)) > 1.0e-9:
                raise ValueError(
                    f"Conflicting two_sz={self.two_sz} and sz_target={self.sz_target} "
                    "(expected two_sz == 2 * sz_target)."
                )
        two_sz_arg = self.two_sz if has_two_sz else None
        sz_arg = float(self.sz_target) if (has_sz_target and two_sz_arg is None) else None
        return KondoLatticeChain(
            n_sites=self.resolved_n_sites(),
            bc=self.bc_x,
            t=self.t,
            J_K=self.J_K,
            J_H=self.J_H,
            U_c=self.U_c,
            hz=bz,
            n_elec=self.n_elec,
            two_sz=two_sz_arg,
            sz_target=sz_arg,
        )

    def to_periodic_anderson_model(self) -> PeriodicAndersonChain:
        self._require_family("to_periodic_anderson_model", "periodic_anderson_1d")
        if self.vacancy_sites:
            raise ValueError("vacancy_sites is not supported on periodic_anderson_1d.")
        if self.impurity_site is not None and abs(float(self.V_imp)) > 1.0e-15:
            raise ValueError("impurity_site / V_imp is not supported on periodic_anderson_1d.")
        _, _, bz = self._validate_fermionic_field_and_g_overrides(spinful=True)
        ns_pam = self.resolved_n_sites()
        nu_pam, nd_pam, ne_pam = self._resolve_spinful_filling(2 * ns_pam)
        return PeriodicAndersonChain(
            n_sites=ns_pam,
            bc=self.bc_x,
            t=self.t,
            t_f=self.t_f,
            V_hyb=self.V_hyb,
            U=self.U,
            eps_f=self.eps_f,
            hz=bz,
            n_up=nu_pam,
            n_down=nd_pam,
            n_elec=ne_pam,
        )

    def to_impurity_model(self) -> SingleImpurityAndersonChain:
        self._require_family("to_impurity_model", "anderson_impurity_1d")
        if self.vacancy_sites:
            raise ValueError("vacancy_sites is not supported on anderson_impurity_1d.")
        if self.impurity_site is not None and abs(float(self.V_imp)) > 1.0e-15:
            raise ValueError("impurity_site / V_imp is not supported on anderson_impurity_1d; use eps_f for the impurity level.")
        _, _, bz = self._validate_fermionic_field_and_g_overrides(spinful=True)
        ns_imp = self.resolved_n_sites()
        nu_imp, nd_imp, ne_imp = self._resolve_spinful_filling(ns_imp)
        im = SingleImpurityAndersonChain(
            n_sites=ns_imp,
            bc=self.bc_x,
            t=self.t,
            V_hyb=self.V_hyb,
            U=self.U,
            eps_f=self.eps_f,
            U_bath=self.U_bath,
            mu_bath=self.mu,
            hz_imp=self.hz_imp,
            hz=bz,
            n_up=nu_imp,
            n_down=nd_imp,
            n_elec=ne_imp,
        )
        return im

    @property
    def local_hilbert_dim(self) -> int:
        if self.is_bosonic:
            return int(self.n_max) + 1
        return 3 if (self.is_spin1 or self.is_tj_lattice) else 2

    def resolved_boson_u(self) -> float:
        return float(self.U)

    def to_boson_model(self) -> BoseHubbardChain:
        self._require_family("to_boson_model", "bose_hubbard_1d")
        if self.vacancy_sites or self.impurity_site is not None or abs(float(self.V_imp)) > 1.0e-15:
            raise ValueError(
                "vacancy_sites, impurity_site, and V_imp are not supported on bose_hubbard_1d."
            )
        nb = self.n_bosons if self.n_bosons is not None else self.n_elec
        return BoseHubbardChain(
            n_sites=self.resolved_n_sites(),
            bc=self.bc_x,
            n_max=self.n_max,
            n_bosons=nb,
            t=self.t,
            U=self.resolved_boson_u(),
            V=self.V,
            mu=self.mu,
        )

    def resolved_spin1_j(self) -> float:
        exp = self._effective_explicit_keys()
        if {"J", "J_dimer"} & exp or abs(self.J) > 1e-15:
            return float(self.J)
        return 1.0

    def to_spin1_model(self) -> Spin1HaldaneChain:
        self._require_family("to_spin1_model", "spin1_haldane_chain")
        if any(abs(float(d)) > 1.0e-15 for d in self.Dm):
            raise ValueError("Dzyaloshinskii-Moriya interaction Dm is not supported on spin1_haldane_chain.")
        eff_exp = self._effective_explicit_keys()
        j_iso = self.resolved_spin1_j()
        if self.Jx is not None or self.Jy is not None or self.Jz is not None:
            j_ref = float(
                self.Jx
                if self.Jx is not None
                else (self.Jy if self.Jy is not None else j_iso)
            )
            if (
                (self.Jx is not None and abs(float(self.Jx) - j_ref) > 1.0e-12)
                or (self.Jy is not None and abs(float(self.Jy) - j_ref) > 1.0e-12)
                or (self.Jz is not None and abs(float(self.Jz) - j_ref) > 1.0e-12)
                or (({"J", "J_dimer"} & eff_exp) and abs(j_iso - j_ref) > 1.0e-12)
            ):
                raise ValueError(
                    "Anisotropic exchange (Jx, Jy, Jz) is not supported on spin1_haldane_chain; "
                    "specify isotropic J (or equal Jx = Jy = Jz) and single-ion anisotropy D_aniso."
                )
            j_iso = j_ref
        sz_t = self.sz_target
        if self.two_sz is not None:
            if int(self.two_sz) % 2 != 0:
                raise ValueError(
                    f"spin1_haldane_chain requires even two_sz (integer S^z), got two_sz={self.two_sz}."
                )
            sz_from_two = int(self.two_sz) // 2
            if ("sz_target" in eff_exp or abs(float(self.sz_target)) > 1.0e-15) and int(round(float(self.sz_target))) != sz_from_two:
                raise ValueError(
                    f"Conflicting two_sz={self.two_sz} and sz_target={self.sz_target} on spin1_haldane_chain."
                )
            sz_t = sz_from_two
        b_vec = np.asarray(self.resolved_b_cubic(), dtype=np.float64)
        eff_b = float(self.mu_b) * (b_vec @ self.resolved_g_tensor())
        g_row = self.moment_g_tensor()[2]  # a transverse field gives <S^x>, <S^y>, which in-plane entries turn into a moment along z
        one_g = not np.any(g_row[:2]) or not np.any(eff_b[:2])
        return Spin1HaldaneChain(
            n_sites=self.resolved_n_sites(),
            bc=self.bc_x,
            J=j_iso,
            beta_bq=self.beta_bq,
            D=self.D_aniso,
            hz=float(eff_b[2]),
            hx=float(eff_b[0]),
            hy=float(eff_b[1]),
            sz_target=sz_t,
            vacancy_sites=self.vacancy_sites,
            g=float(g_row[2]) if one_g else None,
        )

    def _resolved_dims(self) -> List[int]:
        """The lengths of the lattice as it is solved: one number for a chain, a list of bonds or a tilted cluster."""
        if self.is_tj_lattice:
            return list(self.resolved_tj_dims())
        if self.is_multilayer_hubbard:
            return list(self.resolved_multilayer_dims())
        if self.family == "hyperhoneycomb_3d":
            return [int(self.l1), int(self.l2), int(self.l3)]
        planes = ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "toric_code_2d", "hubbard_2d")
        if self.family in planes or (self.is_frustrated_2d_spin and self._preset_sites() is None):
            return [int(self.l1), int(self.l2)]
        return [self.resolved_n_sites()]

    def resolved_n_sites(self) -> int:
        if self.is_frustrated_2d_spin or self.is_custom_spin_lattice or self.family in (
            "kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "toric_code_2d", "hyperhoneycomb_3d"
        ):  # fmt: skip
            return int(self.P)
        if self.is_tj_lattice:
            if self.custom_hoppings is not None or self.custom_bonds is not None or self.vacancy_sites:
                return int(self.to_tj_model().n_sites)
            lx, ly, nl = self.resolved_tj_dims()
            return lx * ly * nl
        if self.is_custom_fermion_lattice:
            if self.n_sites is not None:
                return int(self.n_sites)
            if self.num_spins is not None:
                return int(self.num_spins)
            return int(self.to_fermion_graph().n_sites)
        if self.family == "multilayer_hubbard_2d":
            lx, ly, nl = self.resolved_multilayer_dims()
            return lx * ly * nl
        if self.family == "hubbard_2d":
            if self.n_sites is not None and int(self.n_sites) != int(self.l1) * int(self.l2):
                raise ValueError(
                    f"hubbard_2d n_sites={self.n_sites} conflicts with l1*l2={self.l1}*{self.l2}={self.l1 * self.l2}; "
                    "specify l1 and l2 explicitly."
                )
            return int(self.l1) * int(self.l2)
        if self.n_sites is not None:
            return int(self.n_sites)
        if self.num_spins is not None:
            return int(self.num_spins)
        eff_exp = self._effective_explicit_keys()
        if (
            self.family in ("kondo_lattice_1d", "periodic_anderson_1d")
            and self.l1 == 3
            and "l1" not in eff_exp
        ):
            return 4
        if (
            self.family in ("spin1_haldane_chain", "bose_hubbard_1d", "anderson_impurity_1d")
            and self.l1 == 3
            and "l1" not in eff_exp
        ):
            return 8
        return int(self.l1)

    def to_fermionic_model(self) -> FermionicLatticeModel:
        _, _, bz = self._validate_fermionic_field_and_g_overrides()
        ns_f = self.resolved_n_sites()
        if self.family != "tv_chain_1d":
            nu_f, nd_f, ne_f = self._resolve_spinful_filling(ns_f)
        else:
            nu_f, nd_f, ne_f = self.n_up, self.n_down, self.n_elec
        if self.family == "hubbard_2d":
            model = FermionicLatticeModel(
                family="hubbard_2d",
                n_sites=ns_f,
                l1=self.l1,
                l2=self.l2,
                bc_x=self.bc_x,
                bc_y=self.bc_y,
                t=self.t,
                t_perp=self.t_perp,
                t_prime=self.t_prime,
                U=self.U,
                V=self.V,
                V_prime=self.V_prime,
                hz=bz,
                n_up=nu_f,
                n_down=nd_f,
                n_elec=ne_f,
                impurity_site=self.impurity_site,
                V_imp=self.V_imp,
                vacancy_sites=self.vacancy_sites,
            )
            return self._with_notes(model)
        model = FermionicLatticeModel(
            family=self.family,
            n_sites=ns_f,
            bc=self.bc_x,
            t=self.t,
            t_prime=self.t_prime,
            U=self.U,
            V=self.V,
            V_prime=self.V_prime,
            hz=bz,
            n_up=nu_f,
            n_down=nd_f,
            n_elec=ne_f,
            impurity_site=self.impurity_site,
            V_imp=self.V_imp,
            vacancy_sites=self.vacancy_sites,
        )
        return self._with_notes(model)

    @property
    def P(self) -> int:
        if self.is_custom_fermion_lattice:
            return int(self.to_fermion_graph().P)
        if self.is_custom_spin_lattice:
            return int(self.to_spin_graph().P)
        if self.family == "periodic_anderson_1d":
            return 4 * self.resolved_n_sites()
        if self.family == "kondo_lattice_1d":
            return 3 * self.resolved_n_sites()
        if self.family in ("hubbard_1d", "hubbard_2d", "anderson_impurity_1d", "multilayer_hubbard_2d"):
            return 2 * self.resolved_n_sites()
        if self.family in ("tv_chain_1d", "spin1_haldane_chain", "bose_hubbard_1d", "heisenberg_xyz_chain", "tj_lattice"):
            return self.resolved_n_sites()
        if self.family == "hyperhoneycomb_3d":
            return 4 * self.l1 * self.l2 * self.l3
        if self.is_frustrated_2d_spin:
            return self.to_frustrated_2d_model().n_sites
        return 2 * self.l1 * self.l2

    def _sites_with_removed(self) -> int:
        """The sites of the lattice, removed ones included."""
        if self.is_tj_lattice:
            return self.to_tj_model().n_sites + len(self.vacancy_sites) if self._tj_from_bond_list() else math.prod(self.resolved_tj_dims())
        if self.is_custom_spin_lattice:
            return self._number_of_custom_spins()
        if self.is_frustrated_2d_spin:
            l1, l2 = self.resolved_frustrated_2d_dims()
            return self._preset_sites() or l1 * l2 * {"kagome_2d": 3, "shastry_sutherland_2d": 4}.get(self.family, 1)
        return self.resolved_n_sites()

    def _remaining_modes(self) -> int:
        """`P` without the spins or electron modes of removed sites, by which values "per spin" are divided (`P` of a t-J lattice does not count them)."""
        if self.is_tj_lattice:
            return self.P
        return self.P - len(self.vacancy_sites) * (2 if self.family in ("hubbard_1d", "hubbard_2d") else 1)

    def resolved_b_cubic(self) -> Tuple[float, float, float]:
        """Resolves `(Bx, By, Bz)` in spin axes (`[111]` Kitaev cubic frame for Kitaev families, Cartesian `(x, y, z)` otherwise)."""
        uses_kitaev_cubic = self.family in (
            "kitaev_honeycomb",
            "kitaev_heisenberg",
            "jkgamma_j3",
            "hyperhoneycomb_3d",
        )
        bx, by, bz = 0.0, 0.0, 0.0
        if self.B_cubic is not None:
            bx += self.B_cubic[0]
            by += self.B_cubic[1]
            bz += self.B_cubic[2]
        if self.B_cryst is not None:
            if uses_kitaev_cubic:
                v = CRYST_TO_CUBIC_MATRIX @ np.asarray(self.B_cryst, dtype=np.float64)
                bx += float(v[0])
                by += float(v[1])
                bz += float(v[2])
            else:
                bx += float(self.B_cryst[0])
                by += float(self.B_cryst[1])
                bz += float(self.B_cryst[2])
        if self.B_spherical_cryst is not None:
            if uses_kitaev_cubic:
                vx, vy, vz = field_cryst_to_cubic(*self.B_spherical_cryst)
            else:
                b_mag, theta_deg, phi_deg = self.B_spherical_cryst
                th = math.radians(float(theta_deg))
                ph = math.radians(float(phi_deg))
                vx = float(b_mag) * math.sin(th) * math.cos(ph)
                vy = float(b_mag) * math.sin(th) * math.sin(ph)
                vz = float(b_mag) * math.cos(th)
            bx += vx
            by += vy
            bz += vz
        if self.h111 is not None:
            c = float(self.h111) / math.sqrt(3.0)
            bx += c
            by += c
            bz += c
        return (bx, by, bz)

    def applied_field_tesla(self, energy_scale_meV: float, g_tensors: np.ndarray) -> np.ndarray:
        """
        The applied field in T on the axes of the magnetic moments, whose g tensors are given (one, or one for each remaining spin):
        `B_cubic` and its other names where `mu_b` is the Bohr magneton in meV/T, else the field that acts on the spins like the field term.
        """
        field = np.asarray(self.resolved_b_cubic(), dtype=np.float64)
        to_meV = float(energy_scale_meV) * float(self.mu_b)
        if np.any(field) and is_bohr_magneton(to_meV):
            return field
        on_spins = to_meV * (field @ self.resolved_g_tensor())
        if g_tensors.ndim == 3 and self.is_custom_spin_lattice and not np.allclose(g_tensors, g_tensors[0], rtol=0.0, atol=1.0e-12):
            graph = self.to_spin_graph()  # a field on spins with g tensors of their own can only be given as site fields
            on_spins = on_spins + float(energy_scale_meV) * np.delete(np.asarray(graph.local_fields), graph.vacancy_sites, axis=0)
        return field_in_tesla(on_spins, g_tensors, self.metadata.get("B_cubic_T"))

    def resolved_g_tensor(self) -> np.ndarray:
        if isinstance(self.metadata, Mapping) and self.metadata.get("g_tensor_override") is not None:
            return np.asarray(self.metadata["g_tensor_override"], dtype=np.float64).reshape(3, 3)
        if abs(self.g_ab - 1.0) < 1e-15 and abs(self.g_c - 1.0) < 1e-15:
            return np.eye(3, dtype=np.float64)
        if self.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d"):
            return uniaxial_g_tensor_cubic(g_ab=self.g_ab, g_c=self.g_c)
        return np.diag([float(self.g_ab), float(self.g_ab), float(self.g_c)])

    def _g_text(self) -> str:
        """The g tensor of the field term in words."""
        if not isinstance(self.metadata, Mapping) or self.metadata.get("g_tensor_override") is None:
            return f"g_ab={self.g_ab:.3f}, g_c={self.g_c:.3f}"
        return "g=(" + ", ".join("(" + ", ".join(f"{x:.3f}" for x in row) + ")" for row in self.resolved_g_tensor()) + ")"

    def _g_tensor_given(self) -> bool:
        """Whether the specification says something about the g tensor of the field term (a value of 1 as well)."""
        if isinstance(self.metadata, Mapping) and self.metadata.get("g_tensor_override") is not None:
            return True
        return bool({"g_ab", "g_c"} & self._effective_explicit_keys()) or abs(self.g_ab - 1.0) > 1.0e-15 or abs(self.g_c - 1.0) > 1.0e-15

    def moment_g_tensor(self) -> np.ndarray:
        """
        The g tensor of magnetizations and susceptibilities: the tensor in the metadata (`moment_g_tensor` for the moments
        alone, `g_tensor_override` for the field term as well, or the one of the operator dictionary), else `g_ab` and `g_c`
        when the specification gives them (a value of 1 as well), else 2 as for a free electron spin.
        """
        noted = noted_g_tensors(self.metadata)
        if noted is not None:
            return single_g_tensor(noted)
        return self.resolved_g_tensor() if self._g_tensor_given() else 2.0 * np.eye(3, dtype=np.float64)

    def _with_notes(self, model: Any) -> Any:
        """Hands a model object what its Hamiltonian does not show: the unit of the couplings, the data of the magnetic moments, and its periods."""
        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        names = ("energy_unit", "operator_dictionary", "B_cubic_T", "periodic_vectors", "lattice_vectors")
        notes = {key: meta[key] for key in names if meta.get(key) is not None}
        if self.is_custom_spin_lattice and self.boundary is not None and not _knows_its_periods(self):
            notes["boundary"] = self.boundary
        noted = noted_g_tensors(meta)
        if noted is None or noted.ndim == 2:
            tensors = self.moment_g_tensor()
        elif self.is_custom_spin_lattice:  # one tensor for each site: the graph may have another order of the sites
            if len(noted) != model.num_sites:
                raise ValueError(f"The metadata give g tensors of {len(noted)} sites for {model.num_sites} sites.")
            tensors = noted[model.mps_to_orig]
        else:
            tensors = noted
        own = noted_g_tensors(notes)
        if not np.array_equal(model.moment_g_tensor() if own is None else own, tensors):
            notes["moment_g_tensor"] = tensors.tolist()
        model.spec_metadata = notes
        return model

    def resolved_kitaev_couplings(self) -> Tuple[float, float, float]:
        kx = float(self.K if self.Kx is None else self.Kx)
        ky = float(self.K if self.Ky is None else self.Ky)
        kz = float(self.K if self.Kz is None else self.Kz)
        return (kx, ky, kz)

    def rendered_hamiltonian_formula(self) -> str:
        """The Hamiltonian that the solvers use, with every non-zero term."""
        head, sep, tail = self._rendered_family_formula().partition("   [")
        vac = f"   [vacant sites: {', '.join(str(int(v)) for v in self.vacancy_sites)}]" if self.vacancy_sites else ""
        return head + self._rendered_further_terms() + sep + tail + vac

    def _tj_from_bond_list(self) -> bool:
        """`True` when the user gives the bonds of the t-J model, so that `t`, `J` and the other uniform couplings do not enter."""
        return self.is_tj_lattice and bool(
            self.custom_hoppings is not None
            or self.custom_bonds is not None
            or self.metadata.get("custom_tj_mode", False)
        )

    def _tj_couplings(self) -> List[Tuple[Any, str, float]]:
        """Entry, kind and value of all couplings in the lists of bonds of a t-J model."""
        lists = ((self.custom_bonds, "exchange"), (self.metadata.get("custom_exchange_bonds"), "exchange"),
                 (self.metadata.get("custom_density_bonds"), "density"))  # fmt: skip
        return [(b, kind, value) for entries, default in lists for b in entries or () for kind, value in _electron_bond_couplings(b, default)]

    def _tj_exchange_from_u_parent(self) -> bool:
        """`True` when the exchange of a list of bonds is 4 t^2 / U_parent, because none is given."""
        meta = self.metadata
        if not self._tj_from_bond_list() or not self.custom_hoppings or meta.get("custom_tj_mode", False):
            return False
        if any(kind == "exchange" for _, kind, _ in self._tj_couplings()):
            return False
        u_parent = self.U_parent if self.U_parent is not None else meta.get("U_parent")
        return u_parent is not None and float(u_parent) > 0.0

    def _tj_dm_pairs(self) -> List[Tuple[int, int]]:
        """
        The bonds `(i, j)` of a t-J model on which `Dm . (S_i x S_j)` acts. On a lattice these are all bonds between nearest
        neighbours, toward larger x, y and layer, whatever their exchange. On a list of bonds they are its entries with an exchange,
        from `u` to `v` (the entries of the hoppings, if the exchange follows from them and `U_parent`). Those of a removed site are gone.
        """
        if self._tj_exchange_from_u_parent():
            hops = [_tj_hopping(h, self.t) for h in self.custom_hoppings or ()]
            total: Dict[Tuple[int, int], float] = {}
            for u, v, t in hops:
                total[min(u, v), max(u, v)] = total.get((min(u, v), max(u, v)), 0.0) + t
            pairs = [(u, v) for u, v, t in hops if min(abs(t), abs(total[min(u, v), max(u, v)])) > 1.0e-15]
        elif self._tj_from_bond_list():
            pairs = [_ends(b) for b, kind, _ in self._tj_couplings() if kind == "exchange"]
        else:
            lx, ly, nl = self.resolved_tj_dims()
            lattice = TJLatticeModel(lx, ly, nl, bc_x=self.bc_x, bc_y=self.bc_y, n_up=0, n_down=0)
            pairs = [(int(b[0]), int(b[1])) for b in lattice.interlayer_vertical_rungs()]
            for a, b, _, direction in lattice.intralayer_nn_bonds():
                step = (b - a) // (ly * nl if direction == "x" else nl)
                pairs.append((int(a), int(b)) if step == 1 else (int(b), int(a)))  # the bond across the boundary leads back to 0
        removed = {int(v) for v in self.vacancy_sites or ()}
        return [(a, b) for a, b in pairs if a != b and not {a, b} & removed]

    def _dm_acts(self) -> bool:
        """`True` when `Dm` enters the Hamiltonian of a t-J model: it is not zero, and there is a bond on which it acts."""
        return any(abs(float(d)) > 1.0e-15 for d in self.Dm) and bool(self._tj_dm_pairs())

    def _tj_on_custom_graph(self) -> bool:
        """`True` when the t-J model is solved as a list of bonds: bonds of the user, or a lattice with vacancies."""
        return self._tj_from_bond_list() or (self.is_tj_lattice and bool(self.vacancy_sites))

    def _number_of_custom_spins(self) -> int:
        """The sites of a `custom_spin_lattice`, removed ones included: as given, otherwise up to the last one in `custom_bonds`."""
        given = int(self.n_sites or self.num_spins or 0)
        if given > 0:
            return given
        ends = [site for bond in self.custom_bonds or () for site in _ends(bond)]
        return max(ends) + 1 if ends else max(2, int(self.l1))

    def _pinned_sites(self) -> List[int]:
        """The sites on which `pinning_field` acts: those of the sublattice `pinning_sublattice` that are not removed."""
        if self.is_custom_spin_lattice:
            labels = self.metadata.get("three_color_labels")
            labels = self.sublattice_labels if labels is None else labels
            labels = [0] * self._number_of_custom_spins() if labels is None else labels
        elif self.is_frustrated_2d_spin:
            l1, l2 = self.resolved_frustrated_2d_dims()
            labels = FrustratedSpin2DModel(
                self.family, l1=l1, l2=l2, bc_x=self.bc_x, bc_y=self.bc_y, cluster_preset=self.cluster_preset
            ).three_color_labels
        else:
            labels = ()
        removed = {int(v) for v in self.vacancy_sites or ()}
        return [i for i, label in enumerate(labels) if int(label) == self.pinning_sublattice and i not in removed]

    def _rendered_further_terms(self) -> str:
        """Terms of the Hamiltonian that `_rendered_family_formula` does not write."""
        s = ""
        if self.family in ("hubbard_1d", "hubbard_2d") and abs(self.V_prime) > 1e-15:
            s += f" {self.V_prime:+.4f} sum_<<ij>> n_i n_j"
        if self.family == "tv_chain_1d" and abs(self.t_prime) > 1e-15:
            s += f" {-self.t_prime:+.4f} sum_<<ij>> (c_i^dag c_j + h.c.)"
        if self.is_multilayer_hubbard:
            mm = self.to_multilayer_hubbard_model()
            if abs(mm.V_intra) > 1e-15:
                s += f" {mm.V_intra:+.4f} sum_{{l,<r,r'>_xy}} n_{{r,l}} n_{{r',l}}"
        if self.is_tj_lattice and not self._tj_on_custom_graph():
            tm = self.to_tj_model()
            ladder = (
                tm.n_layers == 1 and tm.ly == 2 and (tm._explicit_t_perp or tm._explicit_J_perp or tm._explicit_V_perp)
            )
            if abs(tm.V_intra) > 1e-15:
                s += f" {tm.V_intra:+.4f} sum_<ij> n_i n_j"
            if abs(tm.t_prime) > 1e-15:
                s += f" {-tm.t_prime:+.4f} sum_<<ij>>,s (tilde{{c}}_{{is}}^dag tilde{{c}}_{{js}} + h.c.)"
            if abs(tm.J_prime) > 1e-15:
                s += f" {tm.J_prime:+.4f} sum_<<ij>> (S_i.S_j - {0.25 * tm.alpha_nn:.4f} n_i n_j)"
            if ladder:
                t_r = tm.t_perp if tm._explicit_t_perp else tm.t
                j_r = tm.J_perp if tm._explicit_J_perp else tm.J
                v_r = tm.V_perp if tm._explicit_V_perp else tm.V_intra
                s += f" (on the rungs along y: hopping {-t_r:+.4f}, exchange {j_r:+.4f}, density {v_r:+.4f})"
            elif tm.n_layers >= 2 and abs(tm.V_perp) > 1e-15:
                s += f" {tm.V_perp:+.4f} sum_{{l,r}} n_{{r,l}} n_{{r,l+1}}"
        if self.is_tj_lattice and not self._tj_from_bond_list():
            eps_l = self.layer_potentials
            if eps_l is None and self.resolved_tj_dims()[2] == 3 and abs(self.delta_eps_inner) > 1e-15:
                eps_l = (0.0, self.delta_eps_inner, 0.0)
            if eps_l is not None and any(abs(float(x)) > 1e-15 for x in eps_l):
                s += f" + sum_l eps_l N_l, eps = ({', '.join(f'{float(x):+.4f}' for x in eps_l)})"
        if self.is_tj_lattice and abs(self.mu) > 1e-15:
            s += f" {-self.mu:+.4f} sum_i n_i"
        if self.is_multilayer_hubbard or (self.is_tj_lattice and not self._tj_from_bond_list()):
            h_l = _metadata_floats(self, "layer_fields")
            if any(abs(x) > 1e-15 for x in h_l):
                s += f" - sum_l h_l S_l^z, h = ({', '.join(f'{x:+.4f}' for x in h_l)})"
        if self.is_tj_lattice or self.is_custom_fermion_lattice:
            removed = {int(v) for v in self.vacancy_sites or ()}
            eps_max = max((abs(x) for i, x in enumerate(_metadata_floats(self, "onsite_potentials")) if i not in removed), default=0.0)
            if eps_max > 1e-15:
                s += f" + sum_i eps_i n_i (metadata['onsite_potentials'], largest size {eps_max:.4f})"
        if self.is_custom_fermion_lattice:
            n_pair = len(getattr(self.to_fermion_graph(), "pair_hopping_bonds", ()) or ())
            if n_pair:
                s += f" + sum_<ij> P_ij (c_{{i,up}}^dag c_{{i,dn}}^dag c_{{j,dn}} c_{{j,up}} + h.c.) ({n_pair} pair-hopping bonds)"
        if self.impurity_site is not None and abs(self.V_imp) > 1e-15 and (
            self.is_fermionic or self.is_tj_lattice
        ) and int(self.impurity_site) not in {int(v) for v in self.vacancy_sites or ()}:
            s += f" {self.V_imp:+.4f} n_{int(self.impurity_site)}"
        if abs(self.pinning_field) > 1e-15 and self._pinned_sites():
            s += f" {-self.pinning_field:+.4f} sum_{{i in sublattice {int(self.pinning_sublattice)}}} S_i^z"
        if self.family in ("toric_code_2d", "hyperhoneycomb_3d"):
            if self.family == "hyperhoneycomb_3d" and abs(self.kappa) > 1e-15:
                s += f" {-self.kappa:+.4f} sum_<<ijk>> sigma_i^a sigma_j^c sigma_k^b"
            b_eff = float(self.mu_b) * (np.asarray(self.resolved_b_cubic(), dtype=np.float64) @ self.resolved_g_tensor())
            if float(np.max(np.abs(b_eff))) > 1e-15:
                s += f" - sum_i ({b_eff[0]:+.4f},{b_eff[1]:+.4f},{b_eff[2]:+.4f}).S_i with S = sigma/2"
        site_fields = _spec_active_local_fields(self)
        if site_fields is not None:
            s += f" - sum_i h_i.S_i (site fields of metadata['local_fields'], largest component {np.max(np.abs(site_fields)):.4f})"
        return s

    def _rendered_family_formula(self) -> str:
        """Returns an explicit human-readable Hamiltonian equation with resolved numerical coefficients and operator units."""
        bx, by, bz = self.resolved_b_cubic()
        b_mag = math.sqrt(bx * bx + by * by + bz * bz)
        if self.family == "kondo_lattice_1d":
            km = self.to_kondo_lattice_model()
            s = (
                f"H = {-km.t:+.4f} sum_<ij>,s (c_{{is}}^dag c_{{js}} + h.c.)"
                f" {km.J_K:+.4f} sum_i s_{{c,i}} . S_{{f,i}}"
            )
            if abs(km.J_H) > 1e-15:
                s += f" {km.J_H:+.4f} sum_<ij> S_{{f,i}} . S_{{f,j}}"
            if abs(km.U_c) > 1e-15:
                s += f" {km.U_c:+.4f} sum_i n_{{c,i,up}} n_{{c,i,dn}}"
            if abs(km.hz) > 1e-15:
                s += f" {-km.hz:+.4f} sum_i (s_{{c,i}}^z + S_{{f,i}}^z)"
            return (
                f"{s}   [1D Kondo-Heisenberg Lattice: L={km.n_sites} cells (P={km.P} hybrid qubits), "
                f"bc={km.bc}, sector (N_c={km.n_elec}, 2*S_tot^z={km.two_sz})]"
            )
        if self.is_tj_lattice:
            tm = self.to_tj_model()
            on_graph = self._tj_on_custom_graph()
            if on_graph:
                s = (
                    f"H = -sum_<ij>,s t_ij (tilde{{c}}_{{is}}^dag tilde{{c}}_{{js}} + h.c.)"
                    f" + sum_<ij> J_ij (S_i.S_j - {0.25 * tm.alpha_nn:.4f} n_i n_j) + sum_<ij> V_ij n_i n_j"
                    f" (custom graph: {len(tm.hop_bonds)} hopping, {len(tm.exchange_bonds)} exchange,"
                    f" {len(tm.density_bonds)} density bonds"
                    + "".join(
                        f"{sep}{name} = {_bond_values_text(bonds)}"
                        for sep, name, bonds in ((";", " t_ij", tm.hop_bonds), (",", " J_ij", tm.exchange_bonds), (",", " V_ij", tm.density_bonds))
                        if bonds
                    )
                    + ")"
                )
            else:
                s = (
                    f"H = {-tm.t:+.4f} sum_<ij>,s (tilde{{c}}_{{is}}^dag tilde{{c}}_{{js}} + h.c.)"
                    f" {tm.J:+.4f} sum_<ij> (S_i.S_j - {0.25 * tm.alpha_nn:.4f} n_i n_j)"
                )
            if not on_graph and tm.n_layers >= 2 and (abs(tm.t_perp) > 1e-15 or abs(tm.J_perp) > 1e-15):
                s += (
                    f" {-tm.t_perp:+.4f} sum_{{l,r,s}} (tilde{{c}}_{{r,l,s}}^dag tilde{{c}}_{{r,l+1,s}} + h.c.)"
                    f" {tm.J_perp:+.4f} sum_{{l,r}} (S_{{r,l}}.S_{{r,l+1}} - {0.25 * tm.alpha_nn:.4f} n_{{r,l}} n_{{r,l+1}})"
                )
            if self._dm_acts():
                s += f" + ({self.Dm[0]:+.4f},{self.Dm[1]:+.4f},{self.Dm[2]:+.4f}) . sum_<ij> (S_i x S_j)"
                if self._tj_from_bond_list():
                    s += " (<ij>: the bonds given with an exchange)"
                elif self.resolved_tj_dims()[2] >= 2:
                    s += " (<ij>: in the planes and between the layers)"
            if tm.include_three_site and tm.U_eff is not None:
                scale = f", scale={tm.three_site_scale:.4f}" if tm.three_site_scale != 1.0 else ""
                s += f" + H_{{3-site}}(U_eff={tm.U_eff:.3f}{scale}, wedges={len(tm.three_site_triples)})"
            for axis, h_a in zip("zxy", np.roll(float(self.mu_b) * (np.asarray(self.resolved_b_cubic()) @ self.resolved_g_tensor()), 1)):
                if abs(h_a) > 1e-15:  # on the axes of the specification; the object has its transverse field along x
                    s += f" {-h_a:+.4f} sum_i S_i^{axis}"
            return (
                f"{s}   [d=3 Gutzwiller t-J: {tm.lx}x{tm.ly}x{tm.n_layers} ({tm.n_sites} sites, n_i<=1), "
                f"bc=({tm.bc_x},{tm.bc_y}), sector (N_up={tm.n_up}, N_dn={tm.n_down}, N_h={tm.n_holes}), "
                f"doping={tm.hole_doping:+.4f}, dim={tm.sector_dimension:,d}]"
            )
        if self.family == "multilayer_hubbard_2d":
            mm = self.to_multilayer_hubbard_model()
            s = (
                f"H = {-mm.t:+.4f} sum_{{l,<r,r'>_xy,s}}(c_{{rls}}^dag c_{{r'ls}} + h.c.)"
                f" {-mm.t_perp:+.4f} sum_{{l,r,s}}(c_{{r,l,s}}^dag c_{{r,l+1,s}} + h.c.)"
                f" {mm.U:+.4f} sum_{{r,l}} n_{{r,l,up}} n_{{r,l,dn}}"
            )
            if abs(mm.t_prime) > 1e-15:
                s += f" {-mm.t_prime:+.4f} sum_{{l,<<r,r'>>_xy,s}}(c_{{rls}}^dag c_{{r'ls}} + h.c.)"
            if abs(mm.J_perp) > 1e-15:
                s += f" {mm.J_perp:+.4f} sum_{{l,r}} S_{{r,l}} . S_{{r,l+1}}"
            if abs(mm.V_perp) > 1e-15:
                s += f" {mm.V_perp:+.4f} sum_{{l,r}} n_{{r,l}} n_{{r,l+1}}"
            if any(abs(v) > 1e-15 for v in mm.layer_potentials):
                s += f" + sum_l eps_l N_l (eps={list(mm.layer_potentials)})"
            if abs(mm.hz) > 1e-15:
                s += f" {-mm.hz:+.4f} sum_{{r,l}} S_{{r,l}}^z"
            return (
                f"{s}   [Multilayer 2D Hubbard: {mm.lx}x{mm.ly}x{mm.n_layers} ({mm.n_sites} sites, P={mm.P} modes), "
                f"bc=({mm.bc_x},{mm.bc_y}), sector (N_up={mm.n_up}, N_dn={mm.n_down}), doping={mm.hole_doping:+.4f}]"
            )
        if self.family == "periodic_anderson_1d":
            pm = self.to_periodic_anderson_model()
            s = (
                f"H = {-pm.t:+.4f} sum_<ij>,s (c_{{is}}^dag c_{{js}} + h.c.)"
                f" {-pm.V_hyb:+.4f} sum_{{i,s}} (c_{{is}}^dag f_{{is}} + h.c.)"
                f" {pm.eps_f:+.4f} sum_{{i,s}} n_{{f,is}}"
                f" {pm.U:+.4f} sum_i n_{{f,i,up}} n_{{f,i,dn}}"
            )
            if abs(pm.t_f) > 1e-15:
                s += f" {-pm.t_f:+.4f} sum_<ij>,s (f_{{is}}^dag f_{{js}} + h.c.)"
            if abs(pm.hz) > 1e-15:
                s += f" {-pm.hz:+.4f} sum_i (s_{{c,i}}^z + s_{{f,i}}^z)"
            sw_str = f", J_K^SW={pm.schrieffer_wolff_J_K:.4f}" if pm.schrieffer_wolff_J_K is not None else ""
            return (
                f"{s}   [1D Periodic Anderson: L={pm.n_sites} cells (2L={pm.n_orbitals} orbitals, P={pm.P} modes), "
                f"bc={pm.bc}, sector (N_up={pm.n_up}, N_dn={pm.n_down}){sw_str}]"
            )
        if self.family == "anderson_impurity_1d":
            im = self.to_impurity_model()
            s = (
                f"H = {im.eps_f:+.4f} (n_{{0,up}} + n_{{0,dn}}) {im.U:+.4f} n_{{0,up}} n_{{0,dn}}"
                f" {-im.V_hyb:+.4f} sum_s (c_{{0s}}^dag c_{{1s}} + h.c.)"
                f" {-im.t:+.4f} sum_<ij>_bath,s (c_{{is}}^dag c_{{js}} + h.c.)"
            )
            if abs(im.hz_imp) > 1e-15:
                s += f" {-im.hz_imp:+.4f} S_0^z"
            if abs(im.hz) > 1e-15:
                s += f" {-im.hz:+.4f} sum_i S_i^z"
            if abs(im.U_bath) > 1e-15:
                s += f" {im.U_bath:+.4f} sum_{{i>=1}} n_{{i,up}} n_{{i,dn}}"
            if abs(im.mu_bath) > 1e-15:
                s += f" {-im.mu_bath:+.4f} sum_{{i>=1}} n_i"
            return (
                f"{s}   [SIAM: 1 impurity + {im.n_bath} bath sites (L={im.n_sites}, P={im.P} modes), "
                f"Gamma_0={im.hybridization_gamma0:.4f}, sector (N_up={im.n_up}, N_dn={im.n_down})]"
            )
        if self.family == "bose_hubbard_1d":
            bm = self.to_boson_model()
            s = f"H = {-bm.t:+.4f} sum_<ij> (b_i^dag b_j + b_j^dag b_i)"
            if bm.n_max >= 2 and abs(bm.U) > 1e-15:
                s += f" {0.5 * bm.U:+.4f} sum_i n_i(n_i - 1)"
            if abs(bm.V) > 1e-15:
                s += f" {bm.V:+.4f} sum_<ij> n_i n_j"
            if abs(bm.mu) > 1e-15:
                s += f" {-bm.mu:+.4f} sum_i n_i"
            mode_tag = "hard-core n_max=1 (XXZ/Tonks-Girardeau)" if bm.n_max == 1 else f"soft-core n_max={bm.n_max}"
            return (
                f"{s}   [d={bm.local_dim} Boson ({mode_tag}), L={bm.n_sites} sites, bc={bm.bc}, "
                f"sector N_bosons={bm.n_bosons} (filling n={bm.filling:.3f})]"
            )
        if self.family == "spin1_haldane_chain":
            s1 = self.to_spin1_model()
            s = f"H = sum_<ij> {s1.J:+.4f} [ S_i.S_j"
            if abs(s1.beta_bq) > 1e-15:
                s += f" {s1.beta_bq:+.4f} (S_i.S_j)^2"
            s += " ]"
            if abs(s1.D) > 1e-15:
                s += f" {s1.D:+.4f} sum_i (S_i^z)^2"
            if abs(s1.hz) > 1e-15:
                s += f" {-s1.hz:+.4f} sum_i S_i^z"
            if abs(s1.hx) > 1e-15:
                s += f" {-s1.hx:+.4f} sum_i S_i^x"
            if abs(s1.hy) > 1e-15:
                s += f" {-s1.hy:+.4f} sum_i S_i^y"
            sec_str = f"sector S_tot^z={s1.sz_target}" if s1.u1_sz_conserved else "full 3^L (hx != 0 breaks U(1)_Sz)"
            ak_tag = ", integrable AKLT VBS point (beta=1/3)" if s1.is_aklt_point else ""
            return f"{s}   [d=3 Spin-1 qutrit, L={s1.n_sites} sites, bc={s1.bc}, {sec_str}{ak_tag}]"
        if self.family == "hubbard_2d":
            fm = self.to_fermionic_model()
            s = (
                f"H = {-fm.t:+.4f} sum_<ij>_leg,s (c_{{is}}^dag c_{{js}} + h.c.)"
                f" {-fm.t_perp:+.4f} sum_<ij>_rung,s (c_{{is}}^dag c_{{js}} + h.c.)"
            )
            if abs(fm.t_prime) > 1e-15:
                s += f" {-fm.t_prime:+.4f} sum_<<ij>>_diag,s (c_{{is}}^dag c_{{js}} + h.c.)"
            s += f" {fm.U:+.4f} sum_i n_{{i,up}} n_{{i,dn}}"
            if abs(fm.V) > 1e-15:
                s += f" {fm.V:+.4f} sum_<ij> n_i n_j"
            if abs(fm.hz) > 1e-15:
                s += f" {-fm.hz:+.4f} sum_i S_i^z"
            return (
                f"{s}   [{fm.lx}x{fm.ly}={fm.n_sites} sites, P={fm.P} modes, bc=({fm.bc_x},{fm.bc_y}), "
                f"sector (N_up={fm.n_up}, N_dn={fm.n_down}), doping delta={fm.hole_doping:+.3f}]"
            )
        if self.family == "hubbard_1d":
            fm = self.to_fermionic_model()
            s = f"H = {-self.t:+.4f} sum_<ij>,s (c_{{is}}^dag c_{{js}} + h.c.)"
            if abs(self.t_prime) > 1e-15:
                s += f" {-self.t_prime:+.4f} sum_<<ij>>,s (c_{{is}}^dag c_{{js}} + h.c.)"
            s += f" {self.U:+.4f} sum_i n_{{i,up}} n_{{i,dn}}"
            if abs(self.V) > 1e-15:
                s += f" {self.V:+.4f} sum_<ij> n_i n_j"
            if abs(fm.hz) > 1e-15:
                s += f" {-fm.hz:+.4f} sum_i S_i^z"
            return f"{s}   [L={fm.n_sites} sites, P={fm.P} modes, sector (N_up={fm.n_up}, N_dn={fm.n_down}), doping delta={fm.hole_doping:+.3f}]"
        if self.family == "tv_chain_1d":
            fm = self.to_fermionic_model()
            s = f"H = {-self.t:+.4f} sum_<ij> (c_i^dag c_j + h.c.) {self.V:+.4f} sum_<ij> (n_i - 1/2)(n_j - 1/2)"
            if abs(self.V_prime) > 1e-15:
                s += f" {self.V_prime:+.4f} sum_<<ij>> (n_i - 1/2)(n_j - 1/2)"
            return f"{s}   [L={fm.n_sites} sites, sector N_elec={fm.n_elec}, parity (-1)^N={fm.target_fermion_parity:+d}]"
        if self.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
            kx, ky, kz = self.resolved_kitaev_couplings()
            k_str = f"{kx:+.4f} S_i^gamma S_j^gamma" if (abs(kx - ky) < 1e-12 and abs(ky - kz) < 1e-12) else f"({kx:+.4f},{ky:+.4f},{kz:+.4f})_gamma S_i^gamma S_j^gamma"
            parts = [
                f"sum_<ij>_gamma [ {k_str}"
                if self.family == "kitaev_honeycomb"
                else f"sum_<ij>_gamma [ {self.J:+.4f} S_i.S_j {k_str}"
            ]
            if abs(self.Gamma) > 1e-15:
                parts[0] += f" {self.Gamma:+.4f} (S_i^a S_j^b + S_i^b S_j^a)"
            parts[0] += " ]"
            if abs(self.J3) > 1e-15:
                parts.append(f"{self.J3:+.4f} sum_<ij>_3 S_i.S_j")
            if abs(self.kappa) > 1e-15:
                parts.append(f"{-self.kappa:+.4f} sum_<<ijk>> sigma_i^a sigma_j^c sigma_k^b")
            if b_mag > 1e-15:
                parts.append(f"- {self.mu_b:.4f} sum_i ({bx:+.4f}, {by:+.4f}, {bz:+.4f})_cubic . (g S_i) [{self._g_text()}]")
            return f"H = {' + '.join(parts)}   [S = sigma/2; K>0 AFM, K<0 FM]"
        if self.family == "toric_code_2d":
            s = f"H = {-self.Je:+.4f} sum_v A_v {-self.Jm:+.4f} sum_p B_p"
            if abs(self.hx_toric) > 1e-15 or abs(self.hz_toric) > 1e-15:
                s += f" - sum_l ({self.hx_toric:+.4f} sigma_l^x + {self.hz_toric:+.4f} sigma_l^z)"
            return s + "   [Pauli sigma; eigenvalues +-1]"
        if self.family == "heisenberg_xyz_chain":
            jx = self.J if self.Jx is None else self.Jx
            jy = self.J if self.Jy is None else self.Jy
            jz = self.J if self.Jz is None else self.Jz
            s = f"H = sum_<ij> [ {jx:+.4f} S_i^x S_j^x {jy:+.4f} S_i^y S_j^y {jz:+.4f} S_i^z S_j^z"
            if any(abs(d) > 1e-15 for d in self.Dm):
                s += f" + ({self.Dm[0]:+.4f},{self.Dm[1]:+.4f},{self.Dm[2]:+.4f}).(S_i x S_j)"
            s += " ]"
            if b_mag > 1e-15:
                hx, hy, hz = float(self.mu_b) * (np.asarray((bx, by, bz)) @ self.resolved_g_tensor())
                s += f" - sum_i ({hx:+.4f},{hy:+.4f},{hz:+.4f}).S_i"
            return s + "   [S = sigma/2]"
        if self.is_custom_fermion_lattice:
            fg = self.to_fermion_graph()
            hz_str = f" {-fg.hz:+.4f} sum_i S_i^z" if abs(fg.hz) > 1e-15 else ""
            u_arr = np.asarray(fg.U_onsite, dtype=np.float64).ravel()
            if u_arr.size > 0 and np.allclose(u_arr, u_arr[0], atol=1e-12):
                u_str = f"{float(u_arr[0]):+.4f} sum_i n_{{i,up}} n_{{i,dn}}"
            else:
                u_str = f"+ sum_i U_i n_{{i,up}} n_{{i,dn}} (max |U_i|={float(np.max(np.abs(u_arr))) if u_arr.size else 0.0:.4f})"
            return (
                f"H = -sum_<ij>,s t_ij (c_{{is}}^dag c_{{js}} + h.c.) {u_str} "
                f"+ sum_<ij> V_ij n_i n_j + sum_<ij> J_ij S_i.S_j{hz_str}   "
                f"[{fg.label}: N_orb={fg.n_orbitals}, P={fg.P}, #hop={len(fg.hop_bonds)}, "
                f"sector=({fg.n_up},{fg.n_down}) dim={fg.sector_dimension:,d}]"
            )
        if self.is_custom_spin_lattice:
            sg = self.to_spin_graph()
            eff_h = np.asarray(sg.eff_field_uniform, dtype=np.float64)
            z_str = (
                f" - sum_i ({eff_h[0]:+.4f},{eff_h[1]:+.4f},{eff_h[2]:+.4f}).S_i"
                if float(np.max(np.abs(eff_h))) > 1e-15
                else " - mu_B sum_i B.(g S_i)"
            )
            return (
                f"H = sum_<uv> S_u^T J_uv S_v{z_str}   "
                f"[{sg.label}: P={sg.num_sites} spins, #bonds={len(sg.bonds)}, "
                f"U(1)_Sz={sg.u1_sz_conserved}, S = sigma/2]"
            )
        if self.is_frustrated_2d_spin:
            fm2 = self.to_frustrated_2d_model()
            if self.family == "shastry_sutherland_2d":
                s = (
                    f"H = sum_<ij>_dimer [ {fm2.J:+.4f}(S_i^x S_j^x + S_i^y S_j^y) {fm2.Jz:+.4f} S_i^z S_j^z ]"
                    f" + sum_<ij>_square [ {fm2.J_prime:+.4f}(S_i^x S_j^x + S_i^y S_j^y) {fm2.Jz_prime:+.4f} S_i^z S_j^z ]"
                )
            else:
                s = f"H = sum_<ij> [ {fm2.J:+.4f}(S_i^x S_j^x + S_i^y S_j^y) {fm2.Jz:+.4f} S_i^z S_j^z ]"
                if abs(fm2.J_prime) > 1e-15 or abs(fm2.Jz_prime) > 1e-15:
                    s += f" + sum_<<ij>> [ {fm2.J_prime:+.4f}(S_i^x S_j^x + S_i^y S_j^y) {fm2.Jz_prime:+.4f} S_i^z S_j^z ]"
            if any(abs(d) > 1e-15 for d in fm2.Dm):
                s += f" + sum_<ij> ({fm2.Dm[0]:+.4f},{fm2.Dm[1]:+.4f},{fm2.Dm[2]:+.4f}).(S_i x S_j)"
            if b_mag > 1e-15:
                s += f" - {fm2.mu_b:.4f} sum_i ({bx:+.4f},{by:+.4f},{bz:+.4f}).(g S_i) [{self._g_text()}]"
            return f"{s}   [{fm2.geometry_tag}, P={fm2.n_sites}, bc=({fm2.bc_x},{fm2.bc_y}), S = sigma/2]"
        kx, ky, kz = self.resolved_kitaev_couplings()
        return f"H = sum_<ij>_gamma ({kx:+.4f},{ky:+.4f},{kz:+.4f})_gamma S_i^gamma S_j^gamma   [3D (10,3)b hyperhoneycomb, S = sigma/2]"

    def assumption_checklist(self) -> List[Dict[str, Any]]:
        """
        Lists physical convention & geometry choices that commonly differ across papers or natural-language
        prompts, flagging which ones were defaulted vs explicitly supplied in `from_dict`.
        """
        exp = self._effective_explicit_keys()
        bx, by, bz = self.resolved_b_cubic()
        b_mag = math.sqrt(bx * bx + by * by + bz * bz)
        items: List[Dict[str, Any]] = []
        if self.is_kondo_lattice:
            km = self.to_kondo_lattice_model()
            items.append(
                {
                    "parameter": "Doniach exchange couplings (J_K vs J_H) & conduction Hubbard U_c",
                    "resolved_value": (
                        f"t = {km.t:+.4f}, J_K = {km.J_K:+.4f} ({'AFM Kondo screening' if km.J_K > 0 else 'FM Hund-like'}), "
                        f"J_H = {km.J_H:+.4f}, U_c = {km.U_c:+.4f}, hz = {km.hz:+.4f}"
                    ),
                    "explicitly_specified": bool({"t", "J_K", "J_H", "U_c", "hz"} & exp),
                    "confirm_if_ambiguous": "Confirm J_K > 0 (antiferromagnetic Kondo singlet screening: s_c.S_f = -3/4) vs J_H > 0 (inter-site f-f RKKY/Heisenberg superexchange competition).",
                }
            )
            items.append(
                {
                    "parameter": "Conduction filling N_c & total spin projection 2*S_tot^z",
                    "resolved_value": (
                        f"L = {km.n_sites} cells (P = {km.P} qubits, bc = {km.bc}), N_c = {km.n_elec} "
                        f"({'half-filling Kondo insulator' if km.n_elec == km.n_sites else 'doped metallic regime'}), "
                        f"2*S_tot^z = {km.two_sz} (S_tot^z = {km.sz_target:+.1f}), sector dim = {km.sector_dimension:,d}"
                    ),
                    "explicitly_specified": bool({"n_sites", "l1", "n_elec", "two_sz", "sz_target"} & exp),
                    "confirm_if_ambiguous": "Half-filling (N_c = L) stabilizes a spin- and charge-gapped Kondo insulator for J_K > 0, whereas doped N_c < L crosses from a heavy-fermion TLL paramagnet to Tsunetsugu-Sigrist-Ueda ferromagnetism at large J_K / t.",
                }
            )
            return items
        if self.is_tj_lattice:
            tm = self.to_tj_model()
            items.append(
                {
                    "parameter": "No-double-occupancy Gutzwiller projection (n_i <= 1), superexchange J & 3-site correlated hopping",
                    "resolved_value": (
                        f"d = 3 ({{|0>, |up>, |dn>}}), {tm.lx}x{tm.ly}x{tm.n_layers} (bc=({tm.bc_x}, {tm.bc_y})), "
                        f"t = {tm.t:+.4f}, t' = {tm.t_prime:+.4f}, t_perp = {tm.t_perp:+.4f}, "
                        f"J = {tm.J:+.4f}, J_perp = {tm.J_perp:+.4f}, alpha_nn = {tm.alpha_nn:.3f}, "
                        f"include_three_site = {tm.include_three_site} (U_eff = {tm.U_eff})"
                    ),
                    "explicitly_specified": bool(
                        {"t", "t_perp", "J", "J_perp", "alpha_nn", "include_three_site", "U_parent"} & exp
                    ),
                    "confirm_if_ambiguous": "Confirm whether the standard 2-site t-J model (include_three_site=False) or the complete O(t^2/U) Schrieffer-Wolff model including 3-site correlated hopping H_{3-site} (include_three_site=True) and density shift -(alpha_nn/4) J n_i n_j (alpha_nn=1 vs 0) is intended.",
                }
            )
            items.append(
                {
                    "parameter": "Canonical doped sector (N_up, N_down, N_holes) under n_up + n_down <= N_sites",
                    "resolved_value": (
                        f"N_sites = {tm.n_sites}, (N_up, N_down) = ({tm.n_up}, {tm.n_down}), N_holes = {tm.n_holes} "
                        f"(hole doping x = {tm.hole_doping:.4f}), combinadic sector dim = {tm.occ_dimension:,d} x {tm.spin_dimension:,d} = {tm.sector_dimension:,d}"
                    ),
                    "explicitly_specified": bool({"n_up", "n_down", "n_elec", "n_holes"} & exp),
                    "confirm_if_ambiguous": "At x = 0 (N_holes = 0), t-J reduces identically to the spin-1/2 Heisenberg antiferromagnet; hole doping (N_holes >= 1) activates mobile-hole superexchange pairing competition (intralayer d_{x^2-y^2} vs interlayer s_+-).",
                }
            )
            return items
        if self.is_multilayer_hubbard:
            mm = self.to_multilayer_hubbard_model()
            items.append(
                {
                    "parameter": "Multilayer stacking (Bilayer vs Trilayer), interlayer couplings (t_perp, J_perp) & layer potentials",
                    "resolved_value": (
                        f"{mm.lx} x {mm.ly} x {mm.n_layers} ({'Bilayer' if mm.n_layers == 2 else ('Trilayer' if mm.n_layers == 3 else f'{mm.n_layers}-layer')}, "
                        f"bc=({mm.bc_x}, {mm.bc_y})), t = {mm.t:+.4f}, t' = {mm.t_prime:+.4f}, t_perp = {mm.t_perp:+.4f}, "
                        f"U = {mm.U:+.4f}, J_perp = {mm.J_perp:+.4f}, V_perp = {mm.V_perp:+.4f}, eps_layer = {list(mm.layer_potentials)}"
                    ),
                    "explicitly_specified": bool({"l1", "l2", "l3", "n_layers", "t_perp", "U", "J_perp", "delta_eps_inner"} & exp),
                    "confirm_if_ambiguous": "Confirm bilayer (n_layers=2, s_+- vs d_{x^2-y^2} crossover via t_perp / J_perp) vs trilayer (n_layers=3, outer/inner plane self-doping via delta_eps_inner).",
                }
            )
            items.append(
                {
                    "parameter": "Canonical electron sector (N_up, N_down) & hole doping delta",
                    "resolved_value": (
                        f"N_sites = {mm.n_sites} (P = {mm.P} modes), (N_up, N_down) = ({mm.n_up}, {mm.n_down}), "
                        f"filling = {mm.filling:.4f} (hole doping delta = {mm.hole_doping:+.4f}), sector dim = {mm.sector_dimension:,d}"
                    ),
                    "explicitly_specified": bool({"n_up", "n_down", "n_elec"} & exp),
                    "confirm_if_ambiguous": "Half-filling (delta = 0) stabilizes an AFM Mott or interlayer rung-singlet insulator; finite hole doping (delta > 0) enables competing intralayer d-wave and interlayer s_+- pairing.",
                }
            )
            return items
        if self.is_periodic_anderson:
            pm = self.to_periodic_anderson_model()
            items.append(
                {
                    "parameter": "Periodic Anderson f-level eps_f, Hubbard U_f, V_hyb & Schrieffer-Wolff J_K^SW",
                    "resolved_value": (
                        f"eps_f = {pm.eps_f:+.4f} ({'symmetric -U/2' if abs(pm.eps_f + 0.5 * pm.U) < 1e-11 else 'asymmetric'}), "
                        f"U_f = {pm.U:+.4f}, V_hyb = {pm.V_hyb:+.4f}, t = {pm.t:+.4f}, t_f = {pm.t_f:+.4f}, "
                        f"J_K^SW = {pm.schrieffer_wolff_J_K if pm.schrieffer_wolff_J_K is not None else 'n/a'}"
                    ),
                    "explicitly_specified": bool({"t", "t_f", "V_hyb", "U", "eps_f"} & exp),
                    "confirm_if_ambiguous": "Confirm symmetric Kondo-insulator regime (eps_f = -U/2, N_up = N_dn = L) vs mixed-valence / doped heavy-fermion regime.",
                }
            )
            items.append(
                {
                    "parameter": "Unit-cell count L & canonical spin sector (N_up, N_dn)",
                    "resolved_value": (
                        f"L = {pm.n_sites} cells (2L = {pm.n_orbitals} orbitals, P = {pm.P} spin-orbitals, bc = {pm.bc}), "
                        f"(N_up, N_dn) = ({pm.n_up}, {pm.n_down}), sector dim = {pm.sector_dimension:,d}"
                    ),
                    "explicitly_specified": bool({"n_sites", "l1", "n_up", "n_down", "n_elec"} & exp),
                    "confirm_if_ambiguous": "Half-filling in PAM corresponds to N_up = N_dn = L (2 electrons per unit cell: 1 conduction + 1 f electron).",
                }
            )
            return items
        if self.is_impurity:
            im = self.to_impurity_model()
            items.append(
                {
                    "parameter": "Impurity level eps_f, Hubbard U_f & hybridization Gamma_0",
                    "resolved_value": (
                        f"eps_f = {im.eps_f:+.4f} ({'symmetric Kondo point -U/2' if abs(im.eps_f + 0.5 * im.U) < 1e-11 else 'asymmetric'}), "
                        f"U_f = {im.U:+.4f}, V_hyb = {im.V_hyb:+.4f}, t_bath = {im.t:+.4f} (Gamma_0 = V_hyb^2/|t| = {im.hybridization_gamma0:.4f}), "
                        f"U_bath = {im.U_bath:+.4f}, hz_imp = {im.hz_imp:+.4f}"
                    ),
                    "explicitly_specified": bool({"U", "V_hyb", "eps_f", "U_bath", "hz_imp"} & exp),
                    "confirm_if_ambiguous": "Confirm whether the particle-hole symmetric Kondo regime (eps_f = -U/2, U >> Gamma_0), mixed-valence regime (|eps_f| ~ Gamma_0), or a correlated TLL bath (U_bath > 0) is intended.",
                }
            )
            items.append(
                {
                    "parameter": "Bath chain size L_bath & canonical spin sector",
                    "resolved_value": (
                        f"L = {im.n_sites} (1 impurity + {im.n_bath} bath sites, bc_bath = {im.bc}), "
                        f"(N_up, N_down) = ({im.n_up}, {im.n_down}), sector dim = {im.sector_dimension:,d}"
                    ),
                    "explicitly_specified": bool({"n_sites", "l1", "n_up", "n_down"} & exp),
                    "confirm_if_ambiguous": "Even total L at half-filling (N_up = N_down = L/2) accommodates a complete global singlet S_tot = 0 (<S_cloud(L-1)^2> = 0), whereas odd L leaves one uncompensated spin-1/2 in the bath.",
                }
            )
            return items
        if self.is_bosonic:
            bm = self.to_boson_model()
            items.append(
                {
                    "parameter": "Bosonic Fock truncation n_max & canonical boson number",
                    "resolved_value": (
                        f"d = {bm.local_dim} (n_max = {bm.n_max}), N_bosons = {bm.n_bosons} on L = {bm.n_sites} sites "
                        f"(filling n = {bm.filling:.4f}, sector dim = {bm.sector_dimension:,d})"
                    ),
                    "explicitly_specified": bool({"n_max", "n_bosons", "n_elec"} & exp),
                    "confirm_if_ambiguous": "Confirm whether soft-core bosons (n_max >= 3, unit filling N_bosons = L for Superfluid-to-Mott transition at (U/t)_c ~ 3.37) or hard-core bosons (n_max = 1, half filling N_bosons = L/2 for exact Bethe-ansatz Tomonaga-Luttinger K_LL) are intended.",
                }
            )
            items.append(
                {
                    "parameter": "1D Quasi-BEC vs 3D true BEC & interaction couplings",
                    "resolved_value": f"t = {bm.t:+.4f}, U = {bm.U:+.4f} (on-site (U/2) n_i(n_i-1)), V = {bm.V:+.4f}, mu = {bm.mu:+.4f}, bc = {bm.bc}",
                    "explicitly_specified": bool({"t", "U", "V", "mu", "boundary", "bc_x"} & exp),
                    "confirm_if_ambiguous": "In 1D at T = 0 with U > 0 (or hard-core n_max = 1), quantum fluctuations forbid true thermodynamic BEC (Pitaevskii-Stringari theorem): Penrose-Onsager f_cond = lambda_max(rho^(1)) / N_bosons measures 1D quasi-condensation (f_cond ~ L^{-1/(2 K_LL)} in the Tomonaga-Luttinger superfluid vs f_cond ~ 1/L in the Mott insulator).",
                }
            )
            return items
        if self.is_spin1:
            s1 = self.to_spin1_model()
            gone = f", {len(s1.vacancy_sites)} of them removed" if s1.vacancy_sites else ""
            items.append(
                {
                    "parameter": "Spin-1 local Hilbert space & biquadratic / single-ion regime",
                    "resolved_value": (
                        f"d = 3 Spin-1 (S(S+1) = 2), J = {s1.J:+.4f}, beta_bq = {s1.beta_bq:+.6f} "
                        f"({'AKLT point 1/3' if s1.is_aklt_point else 'pure Heisenberg 0' if abs(s1.beta_bq) < 1e-14 else 'bilinear-biquadratic'}), "
                        f"D = {s1.D:+.4f}, hz = {s1.hz:+.4f}, hx = {s1.hx:+.4f}"
                    ),
                    "explicitly_specified": bool({"J", "beta_bq", "D_aniso", "D"} & exp),
                    "confirm_if_ambiguous": "Confirm whether pure Spin-1 Heisenberg (beta_bq = 0), AKLT VBS (beta_bq = 1/3), or single-ion anisotropy D (Large-D transition around D/J ~ 0.97) is intended.",
                }
            )
            items.append(
                {
                    "parameter": "Chain length, boundary condition & Spin-1/2 edge manifold",
                    "resolved_value": f"L = {s1.n_sites} sites{gone} (Hilbert dim 3^{s1.n_sites - len(s1.vacancy_sites)}), bc = {s1.bc}, target S_tot^z = {s1.sz_target if s1.u1_sz_conserved else 'unrestricted'}",
                    "explicitly_specified": bool({"n_sites", "num_spins", "l1", "boundary", "bc_x", "sz_target"} & exp),
                    "confirm_if_ambiguous": "Open Spin-1 Haldane chains host fractionalized Spin-1/2 edge states (4-fold quasi-degenerate ground manifold); use periodic bc ('torus') or S_tot^z = 2 vs 1 on open chains to separate the bulk Haldane gap from edge-mode splitting.",
                }
            )
            return items
        if self.is_fermionic:
            fm = self.to_fermionic_model()
            gone = f", {len(fm.vacancy_sites)} of them removed" if fm.vacancy_sites else ""
            items.append(
                {
                    "parameter": "Canonical particle number & doping sector",
                    "resolved_value": (
                        f"(N_up, N_down) = ({fm.n_up}, {fm.n_down}), N_tot = {fm.n_elec} on L = {fm.n_sites} sites{gone} (hole doping delta = {fm.hole_doping:+.4f}, parity = {fm.target_fermion_parity:+d})"
                        if fm.spinful
                        else f"N_elec = {fm.n_elec} on L = {fm.n_sites} sites{gone} (hole doping delta = {fm.hole_doping:+.4f}, parity = {fm.target_fermion_parity:+d})"
                    ),
                    "explicitly_specified": bool({"n_up", "n_down", "n_elec"} & exp),
                    "confirm_if_ambiguous": "Confirm target electron count / hole doping and spin polarization (N_up, N_down) before comparing pairing channels.",
                }
            )
            items.append(
                {
                    "parameter": "Interaction sign & pairing mechanism regime",
                    "resolved_value": (
                        f"l1 x l2 = {fm.lx} x {fm.ly}, t = {fm.t:+.4f}, t_perp = {fm.t_perp:+.4f}, t' = {fm.t_prime:+.4f}, U = {fm.U:+.4f}, V = {fm.V:+.4f}, bc = ({fm.bc_x}, {fm.bc_y})"
                        if fm.is_2d
                        else f"t = {self.t:+.4f}, U = {self.U:+.4f}, V = {self.V:+.4f}, bc = {fm.bc}"
                    ),
                    "explicitly_specified": bool({"t", "t_perp", "U", "V"} & exp),
                    "confirm_if_ambiguous": "Confirm repulsive (U, V > 0, unconventional d-wave / p-wave) vs attractive (U < 0, on-site s-wave) sign, rung-to-leg ratio t_perp/t, and boundary conditions.",
                }
            )
            return items
        if self.is_custom_fermion_lattice:
            fg = self.to_fermion_graph()
            items.append(
                {
                    "parameter": "Custom fermion graph connectivity & canonical (N_up, N_down) sector",
                    "resolved_value": (
                        f"{fg.label}: N_orb = {fg.n_orbitals} (P = {fg.P} modes, spinful = {fg.spinful}), "
                        f"#hop = {len(fg.hop_bonds)}, #V = {len(fg.density_bonds)}, #J = {len(fg.exchange_bonds)}, "
                        f"sector ({fg.n_up}, {fg.n_down}) dim = {fg.sector_dimension:,d}"
                    ),
                    "explicitly_specified": True,
                    "confirm_if_ambiguous": "Confirm hopping sign convention H_hop = -t (c_i^dag c_j + h.c.) and canonical spin sector (N_up, N_down).",
                }
            )
            return items
        if self.is_custom_spin_lattice:
            sg = self.to_spin_graph()
            gone = f", {len(self.vacancy_sites)} of them removed" if self.vacancy_sites else ""
            items.append(
                {
                    "parameter": "Custom spin crystal / graph bonds & U(1)_Sz symmetry",
                    "resolved_value": (
                        f"{sg.label}: P = {sg.num_sites} spins{gone}, #bonds = {len(sg.bonds)}, "
                        f"U(1)_Sz conserved = {sg.u1_sz_conserved}, 1D max span = {sg.bandwidth_stats['max_span_after']:.0f}"
                    ),
                    "explicitly_specified": True,
                    "confirm_if_ambiguous": "Confirm S^alpha = sigma^alpha / 2 exchange scale (H = sum S_u^T J_uv S_v) and DM orientation u < v.",
                }
            )
            return items
        if self.is_frustrated_2d_spin:
            fm2 = self.to_frustrated_2d_model()
            gone = f", {len(self.vacancy_sites)} of them removed" if self.vacancy_sites else ""
            items.append(
                {
                    "parameter": "Frustrated 2D exchange couplings, U(1)_Sz conservation & plateau commensurability",
                    "resolved_value": (
                        f"{fm2.geometry_tag} (P = {fm2.n_sites}{gone}, bc = ({fm2.bc_x}, {fm2.bc_y})), "
                        + (
                            f"intradimer (J, Jz) = ({fm2.J:+.4f}, {fm2.Jz:+.4f}), interdimer (J', Jz') = ({fm2.J_prime:+.4f}, {fm2.Jz_prime:+.4f}), "
                            if self.family == "shastry_sutherland_2d"
                            else f"J_xy = {fm2.J:+.4f}, J_z = {fm2.Jz:+.4f}, J'_xy = {fm2.J_prime:+.4f}, J'_z = {fm2.Jz_prime:+.4f}, "
                        )
                        + f"Dm = {list(fm2.Dm)}, U(1)_Sz conserved = {fm2.u1_sz_conserved}"
                    ),
                    "explicitly_specified": bool(
                        {"J", "Jz", "J_prime", "Jz_prime", "J_dimer", "Jz_dimer", "J_inter", "Jz_inter", "Dm", "cluster_preset"} & exp
                    ),
                    "confirm_if_ambiguous": (
                        "Confirm J' / J ratio on shastry_sutherland_2d (SrCu2(BO3)2 literature convention: J = intradimer diagonal, J_prime = J' = interdimer square; exact dimer singlet for J'/J < 0.675, SrCu2(BO3)2 has J'/J ~ 0.63) "
                        if self.family == "shastry_sutherland_2d"
                        else "Confirm cluster commensurability with target plateau (e.g. 3-sublattice sqrt(3)xsqrt(3) K-point requires periodic lengths divisible by 3 or cluster_preset='bernu_12'/'bernu_21')."
                    ),
                }
            )
            return items
        if self.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d"):
            kx, ky, kz = self.resolved_kitaev_couplings()
            items.append(
                {
                    "parameter": "Kitaev sign & spin operator scale",
                    "resolved_value": f"K_xyz = ({kx:+.4f}, {ky:+.4f}, {kz:+.4f}) with S = sigma/2 (Pauli bond coeff = K/4; K > 0 is AFM, K < 0 is FM)",
                    "explicitly_specified": bool({"K", "Kx", "Ky", "Kz"} & exp),
                    "confirm_if_ambiguous": "Confirm whether the user means K > 0 (AFM) or K < 0 (FM) and spin-1/2 S = sigma/2 vs Pauli sigma.",
                }
            )
        if b_mag > 1e-15 or ({"h111", "B_cubic", "B_cryst", "B_spherical_cryst"} & exp):
            items.append(
                {
                    "parameter": "Magnetic field direction & g-tensor",
                    "resolved_value": f"B_cubic = ({bx:+.5f}, {by:+.5f}, {bz:+.5f}), |B| = {b_mag:.5f}, {self._g_text().replace('=', ' = ')}, mu_B = {self.mu_b:.3f}",
                    "explicitly_specified": bool({"h111", "B_cubic", "B_cryst", "B_spherical_cryst"} & exp),
                    "confirm_if_ambiguous": "Confirm field axis (out-of-plane [111] || c* vs in-plane a=[1,1,-2]/sqrt(6) or b=[-1,1,0]/sqrt(2)) and whether g-tensor anisotropy (g_ab, g_c) is intended.",
                }
            )
        dims = self._resolved_dims()
        lengths = f" ({', '.join(f'l{i}={n}' for i, n in enumerate(dims, 1))})" if len(dims) > 1 else ""
        gone = f", {len(self.vacancy_sites)} of them removed" if self.vacancy_sites else ""
        items.append(
            {
                "parameter": "Lattice cluster size & boundary conditions",
                "resolved_value": f"P = {self.P} spins{lengths}{gone}, bc = ({self.bc_x}, {self.bc_y})",
                "explicitly_specified": bool({"l1", "l2", "l3", "n_sites", "num_spins", "boundary", "bc_x", "bc_y"} & exp),
                "confirm_if_ambiguous": "Confirm cluster size and boundary condition (cylinder=(open,periodic) vs torus=(periodic,periodic)) before interpreting gaps or edge susceptibility.",
            }
        )
        return items

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "family": self.family,
            "P": self.P,
            "l1": self.l1,
            "l2": self.l2,
            "l3": self._resolved_l3(),
            "num_spins": self.num_spins,
            "bc_x": self.bc_x,
            "bc_y": self.bc_y,
            "J": self.J,
            "K": self.K,
            "Kx": self.Kx,
            "Ky": self.Ky,
            "Kz": self.Kz,
            "Gamma": self.Gamma,
            "J3": self.J3,
            "kappa": self.kappa,
            "Jx": self.Jx,
            "Jy": self.Jy,
            "Jz": self.Jz,
            "Dm": list(self.Dm),
            "Je": self.Je,
            "Jm": self.Jm,
            "hx_toric": self.hx_toric,
            "hz_toric": self.hz_toric,
            "h111": self.h111,
            "B_cubic": list(self.B_cubic) if self.B_cubic is not None else None,
            "B_cryst": list(self.B_cryst) if self.B_cryst is not None else None,
            "B_spherical_cryst": list(self.B_spherical_cryst) if self.B_spherical_cryst is not None else None,
            "B_cubic_resolved": list(self.resolved_b_cubic()),
            "g_ab": self.g_ab,
            "g_c": self.g_c,
            "mu_b": self.mu_b,
            "n_sites": self.n_sites,
            "t": self.t,
            "t_perp": self.t_perp,
            "t_prime": self.t_prime,
            "U": self.U,
            "V": self.V,
            "V_prime": self.V_prime,
            "n_up": self.n_up,
            "n_down": self.n_down,
            "n_elec": self.n_elec,
            "beta_bq": self.beta_bq,
            "D_aniso": self.D_aniso,
            "sz_target": (
                (float(self.two_sz) / 2.0)
                if (
                    self.two_sz is not None
                    and "sz_target" not in self._effective_explicit_keys()
                    and abs(float(self.sz_target)) < 1.0e-15
                )
                else self.sz_target
            ),
            "n_max": self.n_max,
            "n_bosons": self.n_bosons,
            "mu": self.mu,
            "V_hyb": self.V_hyb,
            "eps_f": self.eps_f,
            "U_bath": self.U_bath,
            "hz_imp": self.hz_imp,
            "vacancy_sites": list(self.vacancy_sites),
            "impurity_site": self.impurity_site,
            "V_imp": self.V_imp,
            "J_K": self.J_K,
            "J_H": self.J_H,
            "U_c": self.U_c,
            "t_f": self.t_f,
            "two_sz": self.two_sz,
            "spectral_eta": self.spectral_eta,
            "n_layers": self._resolved_n_layers(),
            "J_perp": self.J_perp,
            "V_perp": self.V_perp,
            "V_intra": self.V_intra,
            "delta_eps_inner": self.delta_eps_inner,
            "layer_potentials": (
                list(self.layer_potentials) if self.layer_potentials is not None else None
            ),
            "J_prime": self.J_prime,
            "Jz_prime": self.Jz_prime,
            "cluster_preset": self.cluster_preset,
            "pinning_field": self.pinning_field,
            "pinning_sublattice": self.pinning_sublattice,
            "custom_bonds": list(self.custom_bonds) if self.custom_bonds is not None else None,
            "custom_hoppings": list(self.custom_hoppings) if self.custom_hoppings is not None else None,
            "site_positions": [list(p) for p in self.site_positions] if self.site_positions is not None else None,
            "sublattice_labels": [int(x) for x in self.sublattice_labels] if self.sublattice_labels is not None else None,
            "optimize_1d_ordering": bool(self.optimize_1d_ordering),
            "n_holes": self.n_holes,
            "alpha_nn": self.alpha_nn,
            "include_three_site": bool(self.include_three_site),
            "three_site_scale": self.three_site_scale,
            "U_parent": self.U_parent,
            "local_hilbert_dim": self.local_hilbert_dim,
        }
        out = _plain_value(out)
        given = self._effective_explicit_keys()
        if self.is_tj_lattice and not self._tj_from_bond_list() and out["n_layers"] == 1:  # the rungs of a ladder take J and V_intra
            out.update({name: None for name in ("J_perp", "V_perp") if name not in given})
        meta_out = _plain_value(self.metadata)
        meta_out["explicit_keys"] = sorted({"family", *self._given.inputs})
        # `from_dict` finds a change by hand from these, and the family by the name it was given with, which can say more (`bilayer_tj`).
        # The long lists are always given, if they are there at all.
        meta_out["_saved_values"] = {
            **{name: value for name, value in out.items() if value is None or name not in _LONG_LISTS},
            "family": str(self._given.inputs.get("family", self.family)),
        }
        return {**out, "metadata": meta_out}

    @classmethod
    def of(cls, model: Any) -> "SpinModelSpec":
        """The specification itself, the one of a model object with `to_spec()`, or the one that a dictionary describes."""
        if isinstance(model, SpinModelSpec):
            return model
        if callable(getattr(model, "to_spec", None)):
            return model.to_spec()
        if isinstance(model, Mapping):
            return cls.from_dict(dict(model))
        raise TypeError(
            f"Expected a SpinModelSpec, a dictionary of its inputs or a model object with to_spec(), got {type(model).__name__}."
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SpinModelSpec":
        """
        The specification of a dictionary that was written by hand, by `to_dict` or by `dataclasses.asdict`. In a saved one, entries that were
        changed, emptied or removed are changes of the given inputs, with the rules of `dataclasses.replace`.
        """
        import warnings

        data = dict(data)
        if data.get("family", data.get("model", "")) is None:
            raise ValueError("Unknown model family None: family cannot be None.")
        given, metadata = data.pop("_given", None), dict(data.pop("metadata", None) or {})
        explicit, saved = metadata.pop("explicit_keys", None), metadata.pop("_saved_values", None) or {}
        if isinstance(given, Mapping):  # from `dataclasses.asdict`
            given = _GivenInputs(**given)
            saved = given.values
        asked = {name: _plain_value(data.pop(name, None)) for name in ("P", "local_hilbert_dim", "B_cubic_resolved")}
        for second, name in (("model", "family"), ("layers", "n_layers")):  # names of the dictionaries only
            value, present = data.pop(second, None), data.get(name)
            if value is None:
                continue
            if name == "family" and present is not None and _canonical_family(present) == _canonical_family(value):
                value = present if _family_key(value) == _canonical_family(value) else value  # `bilayer_tj` says more than `tj_lattice`
            elif present is not None and _edited(present, value):  # in a saved dictionary, only a changed entry can contradict
                before = saved.get(name) if name != "family" or saved.get(name) is None else _canonical_family(saved[name])
                if not saved or (before is not None and _edited(present, before)):
                    raise ValueError(f"{name!r} and its second name are given with different values ({present!r}, {value!r}).")
            data[name] = value
        names = [f.name for f in _spec_fields(cls) if f.name not in ("metadata", "_given")]
        unknown = sorted(str(name) for name, value in data.items() if name not in names and value is not None)
        if unknown:
            raise ValueError(f"Unknown key(s) in the model specification: {unknown}.")
        if given is None and explicit is None:  # written by hand
            spec = cls(**{name: value for name, value in data.items() if name in names}, metadata=metadata)
        else:
            if data.get("family") is None:
                raise ValueError("Unknown model family None: family cannot be None.")
            given = given or cls._given_in_a_file(data, metadata, explicit, saved)
            inputs = dict(given.values)
            for name, before in given.values.items():
                if name not in data:  # `to_dict` writes some inputs under one name only
                    inputs[name] = None if name in saved else before
                elif _edited(data[name], before):
                    inputs[name] = data[name]
            spec = cls(**inputs, metadata=metadata, _given=given)
            shown = spec.to_dict()
            others = {"J": "J_dimer", "bc_x": "boundary", "bc_y": "boundary", "sz_target": "two_sz"}
            for name in ("J", "l2", "n_layers", "bc_x", "bc_y", "sz_target"):  # in the file also if not given; a change can make them wrong
                old, new = data.get(name), shown[name]
                if name in given.inputs or others.get(name) in spec._given.inputs or old is None or new is None:
                    continue
                if _edited(old, given.values[name]) or not _edited(old, new):
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        unchanged = cls(**given.values, metadata=metadata, _given=given).to_dict()  # files of older versions show other defaults
                        matters = f"{name}=" not in " ".join(replace(spec, **{name: old})._unused_input_notes)
                except ValueError:
                    continue
                if matters and not _edited(old, unchanged[name]):
                    now = "follows from U" if name == "J" and spec.is_tj_lattice and "U" in spec._given.inputs else f"is {new!r}"
                    note = f"{name}={old!r} of the saved specification is not used: it was not given, and with the changed entries it {now}."
                    spec._unused_input_notes = (*spec._unused_input_notes, note)
                    warnings.warn(note, UserWarning, stacklevel=2)
        derived = {"P": spec.P, "local_hilbert_dim": spec.local_hilbert_dim, "B_cubic_resolved": list(spec.resolved_b_cubic())}
        for name, value in derived.items():
            if asked[name] is None or (type(asked[name]) is type(value) and asked[name] == value):
                continue
            try:
                same = np.shape(asked[name]) == np.shape(value) and bool(np.allclose(asked[name], value, rtol=1.0e-12, atol=1.0e-12))
            except (TypeError, ValueError):  # text, or a list of unequal lists
                same = False
            if not same and (name not in saved or _edited(asked[name], saved[name])):
                note = f"{name}={asked[name]!r} is not used: it follows from the other inputs and is {value!r}."
                spec._unused_input_notes = (*spec._unused_input_notes, note)
                warnings.warn(note, UserWarning, stacklevel=2)
        return spec

    @classmethod
    def _given_in_a_file(
        cls, data: Mapping[str, Any], metadata: Mapping[str, Any], explicit: Sequence[str], saved: Mapping[str, Any]
    ) -> "_GivenInputs":
        """The record of the given inputs of a dictionary written by `to_dict`, as it was before any change by hand."""
        defaults = {f.name: f.default for f in _spec_fields(cls) if f.name not in ("metadata", "_given")}
        before = _plain_value({name: value for name, value in data.items() if name in defaults and name not in _WRITTEN_UNDER_ANOTHER_NAME})
        before.update({name: value for name, value in saved.items() if name in defaults})  # older versions saved some of the values only
        field = before.get("B_cubic") or (0.0, 0.0, 0.0)
        parts = {name: before.get(name) for name in ("bc_x", "bc_y")}
        other = {**{second: before.get(first) for second, first in _SECOND_NAMES.items()}, "hx": field[0], "hz": field[2]}
        other["boundary"] = next((b for b in ("periodic", "open", "cylinder") if _boundary_parts(b) == parts), None)
        names = {{"model": "family", "layers": "n_layers"}.get(name, name) for name in explicit} | {"family"}
        if "boundary" in names and other["boundary"] is None:
            names |= {*parts}
        size = {"l1", "l2", *parts}
        if not saved and size <= names:  # v0.17.1 recorded these also when they were not given
            names -= {name for name in size if before.get(name) == defaults[name]}
        inputs = {name: other.get(name, before.get(name)) for name in names if name in defaults}
        inputs = {name: value for name, value in inputs.items() if value is not None}
        name_in, markers = _family_key(before["family"]), {}
        if "family" not in saved:  # an older version, which did not record everything that was given
            import warnings

            if before.get("n_layers") and _canonical_family(name_in) in ("tj_lattice", "multilayer_hubbard_2d"):
                inputs.setdefault("n_layers", before["n_layers"])  # often from the name, as `bilayer_tj`, which it does not hold

            with warnings.catch_warnings():  # the finished specification repeats them
                warnings.simplefilter("ignore")
                spec = cls(**inputs, metadata=dict(metadata))
            shown = spec.to_dict()
            if spec.is_multilayer_hubbard and not saved:  # v0.17.1 wrote the potentials that follow from `delta_eps_inner`
                inner = [spec.delta_eps_inner] * (spec.resolved_multilayer_dims()[2] - 2)
                shown["layer_potentials"] = [0.0, *inner, 0.0]
            for name, value in before.items():
                if name == "layer_potentials" and not any(value or ()):  # v0.17.1 wrote [0.0] for a model without one of its sites
                    continue
                if name not in inputs and value is not None and _edited(value, shown.get(name)) and _edited(value, defaults[name]):
                    inputs[name] = value
        if name_in == "tj_1d" or ("family" not in saved and name_in != _canonical_family(name_in)):
            markers["tj_dim_hint"] = "1d"
        # nothing for the names that `to_dict` does not write: where they are in a file, they were added to it
        values = {name: before.get(name, None if name in _WRITTEN_UNDER_ANOTHER_NAME else inputs.get(name)) for name in defaults}
        return _GivenInputs(inputs, values={**values, "family": _canonical_family(before["family"])}, markers=markers)

    def _metadata_without(self, name: str) -> Dict[str, Any]:
        """The change that takes an input of the t-J model out of the metadata as well, if it was given there."""
        if not self.is_tj_lattice or name not in _TJ_INPUTS_IN_METADATA or name not in self.metadata:
            return {}
        return {"metadata": {key: value for key, value in self.metadata.items() if key != name}}

    def with_param(self, param_name: str, value: float | None) -> "SpinModelSpec":
        """
        Returns a copy with `param_name` updated (for 1D parameter scans); `None` restores the parameter default.

        Besides the numbers among the inputs, `Bx`, `By`, `Bz` are the components of `B_cubic`, `Ba`, `Bb`, `Bc` (or `Bc_star`) those of
        `B_cryst`, and `Dx`, `Dy`, `Dz` those of `Dm`. All other inputs stay as they are, among them the other names of the magnetic field:
        their fields add up. Two inputs take the place of others, beside which they would not act: `n_holes` that of the number of electrons
        (and the reverse), and `delta_eps_inner` that of the `layer_potentials` of three layers.
        """
        p = param_name.strip()
        if self.is_custom_spin_lattice and p in (
            "J", "Jx", "Jy", "Jz", "J_prime", "Jz_prime",
            "K", "Kx", "Ky", "Kz", "Gamma", "J3", "U", "V", "V_intra", "V_perp",
        ):
            raise ValueError(
                f"Cannot scan or override scalar parameter {p!r} on custom_spin_lattice with custom_bonds; "
                "scale or rebuild custom_bonds directly."
            )
        if self.is_custom_fermion_lattice and p in (
            "t", "t_perp", "t_prime", "V", "V_prime",
            "J", "Jx", "Jy", "Jz", "K", "Gamma", "J3",
        ):
            raise ValueError(
                f"Cannot scan or override scalar parameter {p!r} on custom_fermion_lattice with custom_hoppings; "
                "scale or rebuild custom_hoppings / custom_bonds directly."
            )
        if self.is_tj_lattice and (self.custom_hoppings is not None or self.custom_bonds is not None) and p in (
            "J", "Jx", "Jy", "Jz", "t", "t_perp", "t_prime", "J_perp", "J_prime",
            "V", "V_intra", "V_perp", "Gamma", "J3", "K",
        ):
            raise ValueError(
                f"Cannot scan or override scalar parameter {p!r} on a custom-bond tj_lattice; "
                "scale or rebuild custom_hoppings / custom_bonds directly."
            )
        if p == "K" and any(c is not None for c in (self.Kx, self.Ky, self.Kz)):
            raise ValueError(
                "Cannot scan or override scalar 'K' when anisotropic components Kx/Ky/Kz are set; "
                "scan Kx, Ky, or Kz, or clear them first."
            )
        if p == "J" and self.family == "heisenberg_xyz_chain" and any(c is not None for c in (self.Jx, self.Jy, self.Jz)):
            raise ValueError(
                "Cannot scan or override scalar 'J' when anisotropic components Jx/Jy/Jz are set; "
                "scan Jx, Jy, or Jz, or clear them first."
            )
        if p == "J" and self.family in ("triangular_2d", "kagome_2d", "shastry_sutherland_2d") and any(
            c is not None for c in (self.Jx, self.Jy)
        ):
            raise ValueError(
                f"Cannot scan or override scalar 'J' on {self.family!r} when explicit Jx/Jy are set; "
                "scan Jx/Jy or construct the spec with J and Jz."
            )
        vector, axis = {
            "Bx": ("B_cubic", 0), "By": ("B_cubic", 1), "Bz": ("B_cubic", 2),
            "Ba": ("B_cryst", 0), "Bb": ("B_cryst", 1), "Bc": ("B_cryst", 2), "Bc_star": ("B_cryst", 2),
            "Dx": ("Dm", 0), "Dy": ("Dm", 1), "Dz": ("Dm", 2),
        }.get(p, (None, 0))  # fmt: skip
        if value is None:
            if vector is not None or p in ("hx", "hz"):
                raise ValueError(
                    f"Cannot set vector component {p!r} to None in with_param; pass 0.0 instead."
                )
            if p not in _SCANNED_INPUTS:
                raise ValueError(f"Unsupported scan parameter {param_name!r}")
            changes: Dict[str, Any] = dict.fromkeys(next((pair for pair in _NAMES_OF_ONE_INPUT if p in pair), (p,)))
            return replace(self, **changes, **self._metadata_without(p))
        if vector is not None:
            components = list(getattr(self, vector) or (0.0, 0.0, 0.0))
            components[axis] = float(value)
            return replace(self, **{vector: tuple(components)})
        if p not in _SCANNED_INPUTS:
            raise ValueError(f"Unsupported scan parameter {param_name!r}")
        changes = {p: _whole_number(p, value) if p in _WHOLE_NUMBERS else float(value)}
        if p == "include_three_site":
            changes[p] = bool(value)
        elif p == "sz_target" and float(value).is_integer():
            changes[p] = int(value)
        elif p == "U" and self.is_custom_fermion_lattice and self.metadata.get("U_onsite") is not None:
            u_sites = np.asarray(self.metadata["U_onsite"], dtype=np.float64).reshape(-1)
            if not np.allclose(u_sites, u_sites[:1]):
                raise ValueError(
                    "Cannot override site-dependent metadata['U_onsite'] with scalar 'U'; "
                    "rebuild FermionGraphModel with site-resolved U."
                )
            changes["metadata"] = {k: v for k, v in self.metadata.items() if k != "U_onsite"}
        elif p == "n_holes" and self.is_tj_lattice:  # the number of holes and that of the electrons are one input
            changes.update(n_up=None, n_down=None, n_elec=None)
        elif p in ("n_elec", "n_up", "n_down"):
            changes.update(n_holes=None, **self._metadata_without("n_holes"))
        elif p == "delta_eps_inner" and self.is_tj_lattice and not self._tj_from_bond_list() and self.resolved_tj_dims()[2] == 3:
            changes["layer_potentials"] = None  # beside them the potential of the inner layer would have no effect
        return replace(self, **changes)


def _differ(a: Any, b: Any) -> bool:
    """`True` unless two numbers that are given for one input agree up to rounding."""
    return not math.isclose(float(a), float(b), rel_tol=1.0e-12, abs_tol=1.0e-12)


def _whole_number(name: str, value: Any) -> int:
    """`value` as an integer. A fraction is refused, not cut off."""
    number = float(value)
    if not math.isfinite(number) or abs(number - round(number)) > 1.0e-9:
        raise ValueError(f"{name}={value!r} must be a whole number.")
    return round(number)


def _family_key(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_")


def _canonical_family(name: Any) -> str:
    """The name under which a family is stored; an unknown name stays as it is."""
    return MODEL_ALIASES.get(_family_key(name), str(name))


class _DefaultFloat(float):
    """A number that was not given, so that `dataclasses.replace(spec, U=4.0)` differs from no change where U is 4 by default."""


class _DefaultInt(int):
    """The same for integers."""


class _DefaultStr(str):
    """The same for text, also where the model shows another value than the given one: the boundary of `toric_code_2d` is always periodic."""


def _plain_value(value: Any) -> Any:
    """`value` in the types that JSON knows: without NumPy arrays and numbers, and without the marks of numbers that were not given."""
    if isinstance(value, Mapping):
        return {name: _plain_value(entry) for name, entry in value.items()}
    if isinstance(value, (list, tuple)):
        entries = [_plain_value(entry) for entry in value]
        return tuple(entries) if isinstance(value, tuple) else entries
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain_value(value.tolist())
    for kind, plain in ((_DefaultFloat, float), (_DefaultInt, int), (_DefaultStr, str)):
        if isinstance(value, kind):
            return plain(value)
    return value


def _edited(new: Any, old: Any) -> bool:
    """`True` if an entry of a dictionary is not the value `old`. Another program may write a list for an array, or 1 for 1.0."""
    new, old = _plain_value(new), _plain_value(old)
    if isinstance(new, (list, tuple)) and isinstance(old, (list, tuple)):
        return len(new) != len(old) or any(map(_edited, new, old))
    if isinstance(new, (int, float)) and isinstance(old, (int, float)):
        return _differ(new, old)
    return bool(new != old)


@dataclass(frozen=True)
class _GivenInputs:
    """The inputs that were given, with their values. A finished specification also records its fields, to find the changes in a copy."""

    inputs: Mapping[str, Any]
    by_name: Tuple[str, ...] = ()  # inputs that follow from the name of the family, as the layers of `bilayer_tj`
    values: Mapping[str, Any] | None = None
    markers: Mapping[str, Any] = field(default_factory=dict)  # what the constructor wrote into the metadata


class _SpecMetadataDict(dict):
    """The metadata of a specification in the pickle files of older versions. Only for reading them."""


def _same_spec_field_value(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b))
    try:
        eq = a == b
        if isinstance(eq, (bool, np.bool_)):
            return bool(eq)
        return bool(np.all(eq))
    except Exception:
        return False


_TJ_INPUTS_IN_METADATA = ("n_holes", "alpha_nn", "include_three_site", "three_site_scale", "U_parent")  # accepted there as well
_NUMBERS_IN_METADATA = (
    "local_fields", "layer_fields", "onsite_potentials", "U_onsite", "g_tensor_override", "moment_g_tensor", "site_g_tensors",
    "custom_exchange_bonds", "custom_density_bonds", *_TJ_INPUTS_IN_METADATA,
)  # fmt: skip


def _with_changes(given: _GivenInputs, changes: Mapping[str, Any], metadata: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    The inputs and the metadata of a copy. A copy is what the constructor makes of the given inputs and the changes, where `None` takes an
    input back. A new value also replaces the one that was given under another name, by a preset or in `metadata`.
    """
    inputs = dict(given.inputs)
    meta = {name: value for name, value in metadata.items() if name not in given.markers or value != given.markers[name]}
    for pair in _NAMES_OF_ONE_INPUT:
        new = [name for name in pair if name in changes]
        # `J` shows what was given as `J_dimer`, so that emptying it takes back both; `sz_target` and `two_sz` do not show each other
        if len(new) == 1 and (changes[new[0]] is not None or pair[1] in _SECOND_NAMES):
            inputs = {name: value for name, value in inputs.items() if name not in pair}
    if changes.get("boundary") is not None:
        inputs = {name: value for name, value in inputs.items() if name not in ("bc_x", "bc_y")}
    elif "boundary" in inputs and {"bc_x", "bc_y"} & {*changes}:
        inputs.update(_boundary_parts(inputs.pop("boundary")))
    if "B_cubic" in changes:
        inputs = {name: value for name, value in inputs.items() if name not in ("hx", "hz")}
    elif "B_cubic" in inputs:
        new = [changes.get(name) for name in ("hx", "hy", "hz")]
        inputs["B_cubic"] = tuple(old if value is None else float(value) for old, value in zip(inputs["B_cubic"], new))
    inputs = {**{name: value for name, value in inputs.items() if name not in changes}, **changes}
    inputs = {name: value for name, value in inputs.items() if value is not None or name == "family"}
    if "family" not in changes:  # a new size replaces what the name said
        name_in = _family_key(inputs.get("family"))
        layers, size = _LAYERS_OF_NAME.get(name_in), (inputs.get("l1", SpinModelSpec.l1), inputs.get("l2", 2))
        if inputs.get("n_layers", layers) != layers if layers else name_in == "hubbard_2leg" and 2 not in size:
            inputs["family"] = MODEL_ALIASES[name_in]
    for name, value in changes.items():
        if name in ("J", "J_dimer"):
            meta.pop("allow_zero_J", None)
        elif name in ("t_perp", "J_perp", "V_perp"):
            meta.pop(f"explicit_{name}", None)
        else:
            key = "n_holes" if name in ("n_elec", "n_up", "n_down") and value is not None else name
            if key in _TJ_INPUTS_IN_METADATA and key in meta and meta[key] == given.values[key]:
                del meta[key]  # another value is a new one: it is named as unused
    return inputs, meta


_orig_spin_model_spec_init = SpinModelSpec.__init__


def _collected(value: Any) -> Any:
    """A set, a range or an iterator as a tuple: it could change, or be used up, before a copy reads it again."""
    known = isinstance(value, (str, Mapping, list, tuple, np.ndarray, _GivenInputs))
    return value if known or not hasattr(value, "__iter__") else tuple(value)


def _not_finite(value: Any) -> Tuple[str, Any] | None:
    """Place and value of the first number in `value` that is not finite."""
    if isinstance(value, (float, complex, np.floating, np.complexfloating)):
        return None if cmath.isfinite(value) else ("", value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    entries = value.items() if isinstance(value, Mapping) else enumerate(value) if isinstance(value, (list, tuple)) else ()
    for key, entry in entries:
        found = _not_finite(entry)
        if found is not None:
            return f"[{key!r}]{found[0]}", found[1]
    return None


def _refuse_not_finite(name: str, value: Any) -> None:
    """A coupling that is not a number would be left out without a word: every comparison with it is false."""
    found = _not_finite(value)
    if found is not None:
        raise ValueError(f"{name}{found[0]}={found[1]!r} is not a finite number.")


def _tracked_spin_model_spec_init(self: SpinModelSpec, *args: Any, **kwargs: Any) -> None:
    """The constructor, which records the inputs that were given. `dataclasses.replace` calls it with all fields and the record."""
    names = [f_info.name for f_info in _spec_fields(SpinModelSpec)]
    if len(args) > len(names) or {*names[: len(args)]} & {*kwargs} or {*kwargs} - {*names}:
        _orig_spin_model_spec_init(self, *args, **kwargs)  # raises the TypeError of a wrong call
    _construct_spec(self, {**dict(zip(names, args)), **kwargs}, _orig_spin_model_spec_init)


def _construct_spec(self: SpinModelSpec, passed: Mapping[str, Any], constructor: Callable[..., None] | None = None) -> None:
    """Fills in `self` from the passed fields and records them. A subclass made by `@dataclass` has its own `constructor`, which ran before."""
    infos = _spec_fields(SpinModelSpec)
    names = [f_info.name for f_info in infos]
    passed = {name: _collected(value) for name, value in passed.items()}
    record, metadata = passed.pop("_given", None), passed.pop("metadata", None)
    if isinstance(record, Mapping):  # from `dataclasses.asdict`
        record = _GivenInputs(**record)
    elif isinstance(record, (list, tuple)):  # from `dataclasses.astuple`
        record = _GivenInputs(*record)
    meta = dict(metadata) if isinstance(metadata, Mapping) else {}
    for name in ("explicit_keys", "_saved_values"):  # they describe a saved specification
        meta.pop(name, None)
    if record is not None:
        changes = {name: value for name, value in passed.items() if not _same_spec_field_value(value, record.values.get(name))}
        inputs, meta = _with_changes(record, changes, meta)
    else:
        inputs = {
            name: value
            for name, value in passed.items()
            if (value is not None or name == "family")
            # copied from a specification without a g factor, whose moments have g = 2
            and not (name in ("g_ab", "g_c") and isinstance(value, _DefaultFloat))
        }
    keep = {name for name in _LONG_LISTS if name not in ("custom_bonds", "custom_hoppings") or not isinstance(inputs.get(name), np.ndarray)}
    inputs = {name: value if name in keep else _plain_value(value) for name, value in inputs.items()}
    inputs = {name: tuple(value) if isinstance(value, list) and name not in _LONG_LISTS else value for name, value in inputs.items()}
    name_in, others = _family_key(inputs.get("family", type(self).family)), {}
    by_name = ("n_layers",) if name_in in _LAYERS_OF_NAME else ()
    if name_in == "hubbard_2leg" and "l2" not in inputs:
        by_name, others["l2"] = ("l2",), 2
    for name in _TJ_INPUTS_IN_METADATA:  # show the value that counts, also if it was given in `metadata`
        if name not in inputs and meta.get(name) is not None:
            others[name] = meta[name]
    hinted = "tj_dim_hint" in meta
    for name, value in (*inputs.items(), *((f"metadata[{key!r}]", meta.get(key)) for key in _NUMBERS_IN_METADATA)):
        _refuse_not_finite(name, value)
    self.__dict__["_given"] = None  # a finished record would take the assignments below as changes
    first = _GivenInputs(inputs, by_name)
    if constructor is not None:
        constructor(self, **others, **inputs, metadata=meta, _given=first)
    else:
        self.__dict__.update({info.name: {**others, **inputs}.get(info.name, info.default) for info in infos}, metadata=meta, _given=first)
        SpinModelSpec.__post_init__(self)

    values = {name: getattr(self, name) for name in names if name not in ("metadata", "_given")}
    for name, value in values.items():
        kind = {float: _DefaultFloat, int: _DefaultInt, str: _DefaultStr}.get(type(value))
        if kind is not None and name != "family" and (name not in inputs or (kind is _DefaultStr and inputs[name] != value)):
            values[name] = kind(value)
            setattr(self, name, values[name])
    inputs.update({name: values[name] for name in _LONG_LISTS if name in inputs})  # an entry that is changed in place counts in a copy
    markers = {} if hinted or "tj_dim_hint" not in self.metadata else {"tj_dim_hint": self.metadata["tj_dim_hint"]}
    self._given = _GivenInputs(inputs, by_name, values, markers)
    if record is not None and self.metadata.get("B_cubic_T") is not None and _FIELD_INPUTS & {*changes}:  # it notes the field in T
        tensors = noted_g_tensors(self.metadata)
        field_T = self.applied_field_tesla(energy_to_mev(1.0, coupling_unit(self)), self.moment_g_tensor() if tensors is None else tensors)
        self.metadata["B_cubic_T"] = [float(x) for x in field_T]


SpinModelSpec.__init__ = _tracked_spin_model_spec_init  # type: ignore[method-assign]


# Unified superset alias covering spin, correlated fermion, and doped quantum lattice models
QuantumLatticeModelSpec = SpinModelSpec


class GenericPauliSpinModel:
    """
    Adapter wrapping any `PauliSumTable` Hamiltonian + optional commuting plaquette / stabilizer
    operators so `CliffordAugmentedMPS` (`mps`, `flux_mps`, `camps`) and matrix-free `2^P` Lanczos ED
    run identically on 1D chains and perturbed 2D Toric Codes as well as 2D honeycomb lattices.
    """

    def __init__(
        self,
        num_qubits: int,
        h_table: PauliSumTable,
        plaquettes: Sequence[Sequence[Tuple[int, str]]] = (),
        *,
        l1: int = 1,
        l2: int = 1,
    ):
        self.P = int(num_qubits)
        self._h_tab = h_table.copy()
        self.plaquettes: List[List[Tuple[int, str]]] = [list(ops) for ops in plaquettes]
        self.l1 = int(l1)
        self.l2 = int(l2)
        self.jx = 1.0
        self.jy = 1.0
        self.jz = 1.0
        self.hx = 0.0
        self.hy = 0.0
        self.hz = 0.0
        self.allow_lieb_warmup = False

    def hamiltonian_pauli_table(self) -> PauliSumTable:
        return self._h_tab.copy()

    def plaquette_pauli_table(self) -> PauliSumTable:
        if not self.plaquettes:
            return PauliSumTable.from_terms(self.P, [])
        return PauliSumTable.from_terms(self.P, [(1.0, ops) for ops in self.plaquettes])

    def build_flux_disentangler(self) -> Tuple[List[CliffordGate], List[int], List[int]]:
        if not self.plaquettes:
            return [], [], []
        return build_stabilizer_disentangler(self.plaquette_pauli_table())


def pauli_row_to_string(x_row: np.ndarray, z_row: np.ndarray) -> str:
    parts: List[str] = []
    for q in range(len(x_row)):
        xb = int(x_row[q])
        zb = int(z_row[q])
        if xb == 1 and zb == 0:
            parts.append(f"X{q}")
        elif xb == 0 and zb == 1:
            parts.append(f"Z{q}")
        elif xb == 1 and zb == 1:
            parts.append(f"Y{q}")
    return "*".join(parts) if parts else "I"


def _anticommutation_matrix(xa: np.ndarray, za: np.ndarray, xb: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """1 where string `a` anticommutes with string `b`. The float32 (BLAS) products count at most `2 P < 2^24` coincidences: exact."""
    xa, za, xb, zb = (np.asarray(m, dtype=np.float32) for m in (xa, za, xb, zb))
    return np.rint(xa @ zb.T + za @ xb.T).astype(np.int32) & 1


def pauli_commutator_table(a_tab: PauliSumTable, b_tab: PauliSumTable, tol: float = 1e-14) -> Tuple[PauliSumTable, float]:
    r"""
    Computes the exact Hermitian operator `C = (1 / i) [A, B]` as a deduplicated `PauliSumTable`
    in `O(M_A * M_B * P)` symplectic bit arithmetic without building `2^P x 2^P` matrices, together
    with the exact normalized Hilbert-Schmidt norm:
        `||[A, B]||_HS = sqrt(2^{-P} Tr([A, B]^dag [A, B])) = sqrt(sum_k c_k^2)`.
    """
    if a_tab.num_qubits != b_tab.num_qubits:
        raise ValueError("PauliSumTables must have equal num_qubits")
    p = a_tab.num_qubits
    if a_tab.num_terms == 0 or b_tab.num_terms == 0:
        return PauliSumTable.from_terms(p, []), 0.0

    wa = a_tab.signed_weights()
    wb = b_tab.signed_weights()
    ca = a_tab.x_bits | (a_tab.z_bits << 1)
    cb = b_tab.x_bits | (b_tab.z_bits << 1)

    # Symplectic inner product matrix (M_A, M_B) mod 2
    anticomm = _anticommutation_matrix(a_tab.x_bits, a_tab.z_bits, b_tab.x_bits, b_tab.z_bits)
    ia_arr, ib_arr = np.nonzero(anticomm)
    if len(ia_arr) == 0:
        return PauliSumTable.from_terms(p, []), 0.0

    accum: Dict[bytes, Tuple[np.ndarray, np.ndarray, float]] = {}
    for ia, ib in zip(ia_arr.tolist(), ib_arr.tolist()):
        # P_a P_b = i^{sum_q g(ca_q, cb_q)} P_{a ^ b}; since they anticommute, g_sum is odd (1 or 3 mod 4).
        g_sum = int(np.sum(_PAULI_MUL_G[ca[ia], cb[ib]])) & 3
        # (1/i) * [w_a P_a, w_b P_b] = (1/i) * 2 w_a w_b (i * (+1 if g_sum==1 else -1)) P_3
        phase_sign = 1.0 if g_sum == 1 else -1.0
        coeff = 2.0 * float(wa[ia]) * float(wb[ib]) * phase_sign
        if abs(coeff) <= tol:
            continue
        xr = a_tab.x_bits[ia] ^ b_tab.x_bits[ib]
        zr = a_tab.z_bits[ia] ^ b_tab.z_bits[ib]
        key = xr.tobytes() + zr.tobytes()
        if key in accum:
            ox, oz, oc = accum[key]
            accum[key] = (ox, oz, oc + coeff)
        else:
            accum[key] = (xr, zr, coeff)

    rows_x: List[np.ndarray] = []
    rows_z: List[np.ndarray] = []
    signs: List[int] = []
    weights: List[float] = []
    sq_norm = 0.0
    for xr, zr, val in accum.values():
        if abs(val) > tol:
            rows_x.append(xr)
            rows_z.append(zr)
            signs.append(1 if val < 0.0 else 0)
            weights.append(abs(val))
            sq_norm += val * val

    if not weights:
        return PauliSumTable.from_terms(p, []), 0.0
    tab = PauliSumTable(
        p,
        np.vstack(rows_x).astype(np.uint8),
        np.vstack(rows_z).astype(np.uint8),
        np.asarray(signs, dtype=np.uint8),
        np.asarray(weights, dtype=np.float64),
    )
    return tab, math.sqrt(sq_norm)


def check_all_terms_commute(h_tab: PauliSumTable, tol: float = 1e-14) -> Tuple[bool, int]:
    """Checks whether all non-zero Pauli strings in `h_tab` pairwise commute (stabilizer Hamiltonian)."""
    nz = np.flatnonzero(np.abs(h_tab.weights) > tol)
    if len(nz) <= 1:
        return True, 0
    x, z = h_tab.x_bits[nz], h_tab.z_bits[nz]
    rows = max(1, (1 << 23) // len(nz))  # blocks of rows: the full matrix of 20,000 strings needs several GiB
    ordered_pairs = sum(
        int(np.count_nonzero(_anticommutation_matrix(x[i : i + rows], z[i : i + rows], x, z))) for i in range(0, len(nz), rows)
    )
    return ordered_pairs == 0, ordered_pairs // 2


def _float_dimension(dim: int) -> float:
    """A Hilbert-space dimension as a float. `float(dim)` overflows from `2^1024`; there `2^1000` stands for a larger number."""
    return float(dim) if int(dim).bit_length() <= 1000 else 2.0**1000


def _unit_table(h_tab: PauliSumTable) -> Tuple[PauliSumTable, float]:
    """`H / scale` and `scale`, the largest coefficient of `H`: a tolerance on `H / scale` does not depend on the unit of energy."""
    scale = float(np.max(np.abs(h_tab.weights))) if h_tab.num_terms > 0 else 0.0
    if scale <= 0.0:
        return h_tab, 1.0
    return PauliSumTable(h_tab.num_qubits, h_tab.x_bits, h_tab.z_bits, h_tab.signs, h_tab.weights / scale), scale


def _state_vector_gib_text(num_qubits: int) -> str:
    """Memory of `2^P` complex128 amplitudes; `2.0 ** P` overflows from `P = 1024`."""
    return f"{2.0 ** (num_qubits - 26):.2f} GiB" if num_qubits < 1000 else f"2^{num_qubits - 26} GiB"


def _electron_spin_pauli_terms(up: int, dn: int) -> Dict[str, List[Tuple[float, List[Tuple[int, str]]]]]:
    """
    `S^alpha` of one orbital as Jordan-Wigner Pauli terms. The modes `up < dn` need not be adjacent: the string
    `prod_{up < k < dn} Z_k` belongs to the spin-flip terms.
    """
    if not up < dn:
        raise ValueError(f"The spin-up mode must come before the spin-down mode (got {up}, {dn}).")
    string = [(k, "z") for k in range(up + 1, dn)]
    return {
        "x": [(0.25, [(up, "x"), *string, (dn, "x")]), (0.25, [(up, "y"), *string, (dn, "y")])],
        "y": [(0.25, [(up, "x"), *string, (dn, "y")]), (-0.25, [(up, "y"), *string, (dn, "x")])],
        "z": [(-0.25, [(up, "z")]), (0.25, [(dn, "z")])],
    }


def _single_pauli_commutator_norms(h_tab: PauliSumTable, x_rows: np.ndarray, z_rows: np.ndarray) -> np.ndarray:
    """`||[H, W_p]||_HS` for many single Pauli strings `W_p` at once: `2 sqrt(sum w_m^2)` over the terms that anticommute."""
    rows, inverse = np.unique(np.hstack([h_tab.x_bits, h_tab.z_bits]), axis=0, return_inverse=True)
    weights = np.bincount(np.ravel(inverse), weights=h_tab.signed_weights(), minlength=len(rows))
    n_q = int(h_tab.num_qubits)
    return 2.0 * np.sqrt(weights**2 @ _anticommutation_matrix(rows[:, :n_q], rows[:, n_q:], x_rows, z_rows))


def _without_empty_modes(h_tab: PauliSumTable, modes: Sequence[int]) -> Tuple[PauliSumTable, float]:
    """`H` in the subspace where the Jordan-Wigner modes `modes` hold no electron (`Z = +1`): the table of the other modes, and a constant."""
    gone = sorted({int(q) for q in modes})
    if not gone:
        return h_tab, 0.0
    if np.any(h_tab.x_bits[:, gone]):
        raise ValueError("The Hamiltonian moves electrons into a mode that should stay empty.")
    kept = np.setdiff1d(np.arange(h_tab.num_qubits), gone)
    rows, inverse = np.unique(np.hstack([h_tab.x_bits[:, kept], h_tab.z_bits[:, kept]]), axis=0, return_inverse=True)
    weights = np.bincount(np.ravel(inverse), weights=h_tab.signed_weights(), minlength=len(rows))
    identity = ~rows.any(axis=1)
    used = ~identity & (np.abs(weights) > 1.0e-15 * float(np.max(np.abs(h_tab.weights), initial=0.0)))
    x_rows, z_rows = rows[used, : len(kept)], rows[used, len(kept) :]
    signs = (weights[used] < 0.0).astype(h_tab.signs.dtype)
    return PauliSumTable(len(kept), x_rows, z_rows, signs, np.abs(weights[used])), float(np.sum(weights[identity]))


def _electron_model_modes(spec: "SpinModelSpec") -> Tuple[Any, List[Tuple[int, int]], List[int], List[int]]:
    """
    Model of an electron specification, the qubits (up, down) of its orbitals, the qubits of localized spins, and the qubits
    of removed sites, which stay empty. Electrons without spin have no pair (up, down).
    """
    if spec.is_kondo_lattice:
        kondo = spec.to_kondo_lattice_model()
        return kondo, [(3 * i, 3 * i + 1) for i in range(kondo.n_sites)], [3 * i + 2 for i in range(kondo.n_sites)], []
    if spec.is_multilayer_hubbard:  # the layers lie between the two modes of a site
        layers = spec.to_multilayer_hubbard_model()
        return layers, [(layers.mode_index(i, 0), layers.mode_index(i, 1)) for i in range(layers.n_sites)], [], []
    if spec.is_impurity:
        model: Any = spec.to_impurity_model()
        n_orb = int(model.n_sites)
    elif spec.is_periodic_anderson:
        model = spec.to_periodic_anderson_model()
        n_orb = 2 * int(model.n_sites)
    elif spec.is_custom_fermion_lattice:
        model = spec.to_fermion_graph()
        n_orb = int(model.n_orbitals)
    else:
        model = spec.to_fermionic_model()
        n_orb = int(model.n_sites)
    gone = sorted(int(v) for v in getattr(model, "vacancy_sites", ()) or ())
    if not getattr(model, "spinful", True):
        return model, [], [], gone
    return model, [(2 * i, 2 * i + 1) for i in range(n_orb) if i not in gone], [], [2 * i + k for i in gone for k in (0, 1)]


def _electron_symmetry_norms(spec: "SpinModelSpec", h_tab: PauliSumTable) -> Dict[str, Any]:
    """
    Normalized Hilbert-Schmidt norms that decide the symmetries of an electron Hamiltonian, in units of its largest
    coefficient `scale`: the commutators with the total spin (electrons and localized spins) and with the electron number,
    and the part of `H` that is odd under time reversal. A removed site does not count.
    """
    model, orbitals, local_spins, empty = _electron_model_modes(spec)
    h_unit, scale = _unit_table(_without_empty_modes(h_tab, empty)[0])
    n_q = int(h_unit.num_qubits)
    place = {int(q): k for k, q in enumerate(np.setdiff1d(np.arange(h_tab.num_qubits), empty))}
    orbitals = [(place[up], place[dn]) for up, dn in orbitals]
    electrons = [q for pair in orbitals for q in pair] if orbitals else list(range(n_q))

    def commutator(terms: List[Tuple[float, List[Tuple[int, str]]]]) -> float:
        return pauli_commutator_table(h_unit, PauliSumTable.from_terms(n_q, terms))[1]

    spin: Dict[str, float] = {}
    if orbitals:
        for ch in ("x", "y", "z"):
            terms = [term for up, dn in orbitals for term in _electron_spin_pauli_terms(up, dn)[ch]]
            spin[ch] = commutator(terms + [(0.5, [(q, ch)]) for q in local_spins])
    if local_spins or spec.is_multilayer_hubbard:
        # Real hopping and isotropic exchange: only fields along z are odd, and |[S^x, sum h_i S_i^z]| = |sum h_i S_i^z|
        odd = spin["x"]
    else:
        odd = check_fermion_time_reversal(h_unit, bool(orbitals))[1]
    return {
        "model": model,
        "h_unit": h_unit,
        "scale": scale,
        "spin": spin,
        "charge": commutator([(-0.5, [(q, "z")]) for q in electrons]),
        "parity": commutator([(1.0, [(q, "z") for q in electrons])]),
        "time_reversal_odd": odd,
        # Spins 1/2 in the chosen sector: an odd number makes every level at least two-fold degenerate when time reversal holds
        "spins_one_half": (int(model.n_elec) + len(local_spins)) if orbitals else 0,
    }


def _hyperhoneycomb_loop_bits(spec: "SpinModelSpec") -> Tuple[np.ndarray, np.ndarray]:
    """Symplectic bits of the `4 l1 l2 l3` ten-site loop operators (products of the bond terms around a loop)."""
    from .kitaev3d import KitaevHyperhoneycomb3D

    lat = KitaevHyperhoneycomb3D(int(spec.l1), int(spec.l2), int(spec.l3))
    dims = (lat.l1, lat.l2, lat.l3)
    x_rows, z_rows = [], []
    for cell in np.ndindex(*dims):
        for template in lat._DECAGON_TEMPLATES:
            x_bits, z_bits = np.zeros(lat.P, dtype=np.uint8), np.zeros(lat.P, dtype=np.uint8)
            for d1, d2, d3, slot in template:
                c = [(cell[a] + d) % dims[a] for a, d in enumerate((d1, d2, d3))]
                a, b, channel, _ = lat.bonds[6 * ((c[0] * dims[1] + c[1]) * dims[2] + c[2]) + slot]
                x_bits[[a, b]] ^= channel in ("x", "y")
                z_bits[[a, b]] ^= channel in ("z", "y")
            x_rows.append(x_bits)
            z_rows.append(z_bits)
    gone = {int(v) for v in (spec.vacancy_sites or ())}  # the Hamiltonian of this lattice has no qubit for a removed site
    kept = [q for q in range(lat.P) if q not in gone]
    return np.array(x_rows)[:, kept], np.array(z_rows)[:, kept]


def check_time_reversal_invariance(h_tab: PauliSumTable, tol: float = 1e-14) -> Tuple[bool, float]:
    """
    Under spin-1/2 time reversal `Theta = (i sigma^y)^{otimes P} K`, every single-site Pauli
    matrix satisfies `Theta sigma^alpha Theta^{-1} = -sigma^alpha`, so a weight-`w` Hermitian
    Pauli string transforms as `(-1)^w P_m`. Thus `Theta H Theta^{-1} == H` iff all odd-weight
    terms vanish.
    """
    if h_tab.num_terms == 0:
        return True, 0.0
    active = (h_tab.x_bits | h_tab.z_bits).astype(np.int32)
    weights_pauli = np.sum(active, axis=1)
    odd_mask = (weights_pauli & 1) == 1
    odd_norm = float(np.linalg.norm(h_tab.weights[odd_mask]))
    return odd_norm <= tol, odd_norm


def check_fermion_time_reversal(h_tab: PauliSumTable, spinful: bool, tol: float = 1e-13) -> Tuple[bool, float]:
    """
    Time reversal for Jordan-Wigner orbitals. With the spin-orbitals (up, down) on the qubits (2 i, 2 i + 1),
    `Theta = exp(i pi S^y) K` maps `c_up -> c_down` and `c_down -> -c_up`; without spin it is the complex conjugation `K`.
    Returns whether `Theta H Theta^{-1} == H`, and half the normalized Hilbert-Schmidt norm of the difference.
    The rule for spins (`check_time_reversal_invariance`) does not apply: a density `Z` has odd weight and is even.
    """
    pauli = (np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0]), np.array([[0.0, -1j], [1j, 0.0]]))
    # Images of the 16 two-qubit strings under the rotation of one orbital. The basis is |00>, |0 1_down>, |1_up 0>, |11>.
    turn = np.eye(4)
    turn[1:3, 1:3] = [[0.0, 1.0], [-1.0, 0.0]]
    image: Dict[Tuple[int, int], Tuple[int, int, float]] = {}
    for a in range(4):
        for b in range(4):
            moved = turn @ np.kron(pauli[a], pauli[b]).conj() @ turn.T
            image[a, b] = next(
                (c, d, float(np.sign(np.trace(np.kron(pauli[c], pauli[d]) @ moved).real)))
                for c in range(4)
                for d in range(4)
                if abs(np.trace(np.kron(pauli[c], pauli[d]) @ moved)) > 1.0
            )
    diff: Dict[Tuple[int, ...], float] = {}
    codes = np.asarray(h_tab.x_bits, dtype=np.int64) + 2 * np.asarray(h_tab.z_bits, dtype=np.int64)
    for row, w in zip(codes.tolist(), h_tab.signed_weights().tolist()):
        sign, new = 1.0, list(row)
        if spinful:
            for q in range(0, len(row), 2):
                new[q], new[q + 1], s = image[row[q], row[q + 1]]
                sign *= s
        elif row.count(3) % 2:
            sign = -1.0
        diff[tuple(row)] = diff.get(tuple(row), 0.0) - w
        diff[tuple(new)] = diff.get(tuple(new), 0.0) + sign * w
    norm = 0.5 * math.sqrt(sum(v * v for v in diff.values()))
    return norm <= tol, norm


def _compact_pauli_table_vacancies(
    h_tab: PauliSumTable,
    plaquettes: Sequence[Sequence[Tuple[int, str]]],
    vacancy_sites: Sequence[int],
) -> Tuple[PauliSumTable, List[List[Tuple[int, str]]], List[int]]:
    """Removes all Pauli terms and plaquettes touching `vacancy_sites` and compacts remaining qubits to 0..P_act-1."""
    p_full = int(h_tab.num_qubits)
    vac_set = {int(v) for v in vacancy_sites if 0 <= int(v) < p_full}
    act_sites = [i for i in range(p_full) if i not in vac_set]
    if not vac_set:
        return h_tab, [list(pl) for pl in plaquettes], act_sites
    p_act = len(act_sites)
    if p_act < 1:
        raise ValueError(f"All {p_full} sites were removed by vacancy_sites={sorted(vac_set)}")
    vac_idx = sorted(vac_set)
    if h_tab.num_terms > 0:
        touches_vac = np.any((h_tab.x_bits[:, vac_idx] != 0) | (h_tab.z_bits[:, vac_idx] != 0), axis=1)
        keep = ~touches_vac
        h_comp = PauliSumTable(
            num_qubits=p_act,
            x_bits=np.ascontiguousarray(h_tab.x_bits[keep][:, act_sites]),
            z_bits=np.ascontiguousarray(h_tab.z_bits[keep][:, act_sites]),
            signs=np.ascontiguousarray(h_tab.signs[keep]),
            weights=np.ascontiguousarray(h_tab.weights[keep]),
        )
    else:
        h_comp = PauliSumTable.from_terms(p_act, [])
    s_map = {orig: idx for idx, orig in enumerate(act_sites)}
    plaqs_comp: List[List[Tuple[int, str]]] = []
    for pl in plaquettes:
        if any(int(q) in vac_set for q, _ in pl):
            continue
        plaqs_comp.append([(s_map[int(q)], ch) for q, ch in pl])
    return h_comp, plaqs_comp, act_sites


# Inputs that enter the Hamiltonian of the listed families only; on the others an explicit non-zero value gives a warning.
_INPUTS_OF_SOME_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "t_perp": ("hubbard_2d", "multilayer_hubbard_2d", "tj_lattice"),
    "t_prime": ("hubbard_1d", "hubbard_2d", "tv_chain_1d", "multilayer_hubbard_2d", "tj_lattice"),
    "V_prime": ("hubbard_1d", "hubbard_2d", "tv_chain_1d", "custom_fermion_lattice"),
    "J_perp": ("multilayer_hubbard_2d", "tj_lattice"),
    "V_perp": ("multilayer_hubbard_2d", "tj_lattice"),
    "V_intra": ("multilayer_hubbard_2d", "tj_lattice"),
    "delta_eps_inner": ("multilayer_hubbard_2d", "tj_lattice"),
    "U_bath": ("anderson_impurity_1d",),
    "hz_imp": ("anderson_impurity_1d",),
    "J_K": ("kondo_lattice_1d",),
    "J_H": ("kondo_lattice_1d",),
    "U_c": ("kondo_lattice_1d",),
    "t_f": ("periodic_anderson_1d",),
    "U_parent": ("tj_lattice",),
}


def _bond_values_text(bonds: Sequence[Tuple[int, int, float]]) -> str:
    """The values of a list of bonds: each of them if there are at most three, else their range."""
    vals = sorted({round(float(b[2]), 4) for b in bonds})
    return " or ".join(f"{v:+.4f}" for v in vals) if len(vals) <= 3 else f"{vals[0]:+.4f} to {vals[-1]:+.4f}"


def _metadata_floats(spec: SpinModelSpec, key: str) -> List[float]:
    """All numbers of the list or array `metadata[key]`; empty if it is not given."""
    raw = spec.metadata.get(key)
    return [] if raw is None else [float(x) for x in np.asarray(raw, dtype=np.float64).ravel()]


def _default_sz_sector_warning(spec: SpinModelSpec) -> str | None:
    """Warning for a fermion spec with a field along z of which only the default `S^z` sector is solved, else `None`."""
    if spec.family not in (
        "hubbard_1d",
        "hubbard_2d",
        "multilayer_hubbard_2d",
        "anderson_impurity_1d",
        "kondo_lattice_1d",
        "periodic_anderson_1d",
        "tj_lattice",
        "custom_fermion_lattice",
    ):
        return None
    if spec.two_sz is not None or ({"two_sz", "sz_target", "n_up", "n_down"} & spec._effective_explicit_keys()):
        return None
    fields = [float(spec.resolved_b_cubic()[2])]
    if spec.is_impurity:
        fields.append(float(spec.hz_imp))
    if spec.is_multilayer_hubbard or spec.is_tj_lattice:
        fields.extend(_metadata_floats(spec, "layer_fields"))
    if not any(abs(x) > 1.0e-12 for x in fields):
        return None
    return (
        "Only the default S^z sector was solved. In the longitudinal field a sector with another S^z can have a lower energy: "
        "solve each two_sz and take the lowest energy to get the ground state."
    )


def _ground_state_certificate_entries(obs: Mapping[str, Any]) -> Dict[str, Any]:
    """The ground-state warning of the observables, in the form in which every certificate repeats it."""
    if obs.get("ground_state_missed"):
        return {"ground_state_missed": True, "ground_state_warning": obs.get("ground_state_warning")}
    return {"ground_state_warning": obs["ground_state_warning"]} if obs.get("ground_state_warning") else {}


# Keys of the dictionaries in `custom_bonds` and `custom_hoppings`
_BOND_KEYS: Dict[str, set[str]] = {
    "custom_spin_lattice": {
        "u", "v", "kind", "J", "J_xy", "Jx", "Jy", "Jz", "J_tensor", "Dm", "Gamma", "K", "kitaev_axis",
    },
    "custom_fermion_lattice": {"u", "v", "kind", "V", "J", "J_pair"},
    "tj_lattice": {"u", "v", "kind", "V", "J"},
}  # fmt: skip
_HOPPING_KEYS: Dict[str, set[str]] = {
    "custom_fermion_lattice": {"u", "v", "t", "t_up", "t_down"},
    "tj_lattice": {"u", "v", "t", "t_up", "t_down"},
}
_ELECTRON_COUPLINGS = {"density": ("V",), "exchange": ("J",), "pair_hopping": ("J_pair", "J")}  # the values of `kind`


def _ends(entry: Any) -> Tuple[int, int]:
    """The two sites of an entry of a list of bonds."""
    u, v = (entry["u"], entry["v"]) if isinstance(entry, Mapping) else entry[:2]
    return _whole_number("site of a bond", u), _whole_number("site of a bond", v)


def _electron_bond_couplings(entry: Any, default: str) -> List[Tuple[str, float]]:
    """
    All couplings of one entry of `custom_bonds`, which is `(u, v, value)`, `(u, v, value, kind)` or a mapping with `V` ("density"),
    `J` ("exchange") and `J_pair` ("pair_hopping"). A value without a kind is one of `default`.
    """
    if not isinstance(entry, Mapping):
        kind = default if len(entry) == 3 else str(entry[3]).lower() if len(entry) == 4 else ""
        if kind not in _ELECTRON_COUPLINGS:
            raise ValueError(f"The entry {entry!r} of custom_bonds is not (u, v, value) or (u, v, value, kind) with a kind of {[*_ELECTRON_COUPLINGS]}.")
        return [(kind, float(entry[2]))]
    kind = str(entry.get("kind", "")).lower()
    named = _ELECTRON_COUPLINGS.get(kind, ())
    if named and not any(k in entry for k in named):
        raise ValueError(f"The entry {dict(entry)} of custom_bonds has kind={kind!r} but no {named[0]!r}.")
    out = [("density", float(entry["V"]))] if "V" in entry else []
    if kind == "pair_hopping" and "J_pair" not in entry:
        return [*out, ("pair_hopping", float(entry["J"]))]
    if "J" in entry:
        out.append(("exchange", float(entry["J"])))
    if "J_pair" in entry:
        out.append(("pair_hopping", float(entry["J_pair"])))
    return out or [(default, 0.0)]


def _tj_hopping(entry: Any, uniform: float) -> Tuple[int, int, float]:
    """An entry of the hoppings of a t-J model, `(u, v, t)` or a mapping. Without its own `t` a bond has the `uniform` one."""
    if isinstance(entry, Mapping):
        up = entry.get("t_up", entry.get("t", uniform))
        down = entry.get("t_down", entry.get("t", up))
    elif len(entry) in (3, 4):
        up, down = entry[2], entry[-1]
    else:
        raise ValueError(f"The entry {entry!r} of custom_hoppings is not (u, v, t).")
    if up != down:
        raise ValueError(f"The entry {entry!r} of custom_hoppings differs for the two spins; the t-J model has one t for both.")
    return (*_ends(entry), float(up))


def _covered_keys(entry: Mapping[str, Any]) -> set[str]:
    """`J` and `J_xy` of a bond of two spins, or `t` of a hopping, if other keys give all of its parts, with other values."""
    parts = {"t": [("t_up",), ("t_down",)], "J_xy": [("Jx",), ("Jy",), ("Jz", "J")], "J": [("Jx", "J_xy"), ("Jy", "J_xy"), ("Jz",)]}
    out: set[str] = set()
    for key, needed in parts.items():
        first = [next((entry[k] for k in names if k in entry), None) for names in needed]
        if key in entry and not any(v is None for v in first) and all(v != entry[key] for v in first):
            out.add(key)
    return out


_CHAINS = (
    "hubbard_1d", "tv_chain_1d", "bose_hubbard_1d", "anderson_impurity_1d", "kondo_lattice_1d", "periodic_anderson_1d",
    "heisenberg_xyz_chain", "spin1_haldane_chain",
)  # fmt: skip


def _is_chain(family: Any, metadata: Mapping[str, Any] | None) -> bool:
    """`True` for the models along a line, which have no `bc_y`."""
    name = str(family).strip().lower().replace("-", "_")
    return name == "tj_1d" or MODEL_ALIASES.get(name) in _CHAINS or (metadata or {}).get("tj_dim_hint") == "1d"


def _selects_nothing(value: Any) -> bool:
    """`None`, `False`, zero, or a list of zeros."""
    if value is None:
        return True
    try:
        return not np.any(np.asarray(value, dtype=np.float64))
    except (TypeError, ValueError):
        return False


def _boundary_parts(boundary: str) -> Dict[str, str]:
    """`bc_x` and `bc_y` of a `boundary` preset."""
    b = str(boundary).strip().lower()
    if b not in ("torus", "periodic", "pbc", "ring", "cylinder", "open", "obc"):
        raise ValueError(f"Unknown boundary={boundary!r}; expected one of 'torus', 'periodic', 'ring', 'pbc', 'cylinder', 'open', 'obc'.")
    ring = b in ("torus", "periodic", "pbc", "ring")
    return {"bc_x": "periodic" if ring else "open", "bc_y": "periodic" if ring or b == "cylinder" else "open"}


def _knows_its_periods(spec: SpinModelSpec) -> bool:
    """Whether the metadata of a lattice from a list of bonds have its periods (which can be none)."""
    return any(spec.metadata.get(key) is not None for key in ("unit_cell_info", "periodic_vectors", "lattice_vectors"))


def _periods_are_only_named(spec: SpinModelSpec) -> bool:
    """Whether the `boundary` of a list of spin bonds says that it is periodic, and nothing gives its periods."""
    periodic = spec.is_custom_spin_lattice and spec.boundary is not None and "periodic" in _boundary_parts(spec.boundary).values()
    return periodic and not _knows_its_periods(spec)


def _unused_settings(spec: SpinModelSpec, given: set[str]) -> List[str]:
    """Explicit inputs that `spec` does not use, other than uniform couplings: fillings, sizes, boundaries, positions, `metadata`."""
    fam, meta = spec.family, spec.metadata
    tj, fermion_graph, bosons = spec.is_tj_lattice, spec.is_custom_fermion_lattice, spec.is_bosonic
    tj_list = spec._tj_from_bond_list()
    graph = tj_list or fermion_graph or spec.is_custom_spin_lattice  # the bonds are given one by one
    layers = spec.is_multilayer_hubbard or (tj and not tj_list)
    chain, spinless_graph = fam in _CHAINS, fermion_graph and not bool(meta.get("spinful", True))
    electrons = not (_family_takes_local_fields(spec) or spec.is_spin1 or bosons)
    n_count = spec.n_sites if spec.n_sites is not None else spec.num_spins
    # A tilted cluster has its own cell vectors; `l1` and `l2` can only state its size
    tilted = spec._preset_sites() not in (None, spec.l1 * spec.l2 * (3 if fam == "kagome_2d" else 1))
    pots, three_site = spec.layer_potentials, spec.include_three_site
    if "include_three_site" not in given:
        three_site = bool(meta.get("include_three_site", three_site))
    tj_chain = False
    if tj and not tj_list:
        _, l_y, n_l = spec.resolved_tj_dims()
        tj_chain = meta.get("tj_dim_hint") == "1d" and n_l == 1
        rungs = n_l >= 2 or l_y == 2  # bonds between two layers, or the rungs of a two-leg ladder
        inner = n_l == 3 and (pots is None or tuple(map(float, pots)) == (0.0, spec.delta_eps_inner, 0.0))
    else:  # `_INPUTS_OF_SOME_FAMILIES` names these couplings for the other families
        rungs, inner = True, not spec.is_multilayer_hubbard or spec.resolved_multilayer_dims()[2] >= 3
    j_given = bool({"J", "J_dimer"} & given) or bool(meta.get("allow_zero_J", False))
    u_sites = meta.get("U_onsite") if fermion_graph and not spinless_graph else None
    no_spin = bosons or spinless_graph or fam == "tv_chain_1d"
    in_plane = bool(np.any(np.abs((np.asarray(spec.resolved_b_cubic()) @ spec.resolved_g_tensor())[:2]) > 1.0e-14))
    if tj:
        in_plane = in_plane or (spec._dm_acts() and any(abs(d) > 1.0e-15 for d in spec.Dm[:2]))
    keeps_sz = not (in_plane and (tj or spec.is_spin1))  # else the solvers take all S^z together
    empty_list = spec.is_custom_spin_lattice and not spec.custom_bonds and n_count is None  # then `l1` is the number of sites
    no_ring = graph or (spec.is_impurity and spec.P < 8)  # a list contains the bonds across the boundary; a bath needs three sites for a ring
    ends = ["open", "open"]  # of a list; a lattice with known periods has others
    if spec.is_custom_spin_lattice:
        unit_cell, periods = meta.get("unit_cell_info"), meta.get("periodic_vectors")
        known = list(unit_cell.get("bc") or ()) if isinstance(unit_cell, Mapping) else ["periodic"] * len(() if periods is None else periods)
        ends = [*known, *ends[len(known):]]
    used = {
        "n_up": electrons and not spinless_graph,
        "n_down": electrons and not spinless_graph,
        "two_sz": not spinless_graph and keeps_sz,
        "sz_target": not spinless_graph and keeps_sz,
        "n_elec": electrons or (bosons and spec.n_bosons in (None, spec.n_elec)),
        "n_holes": tj,
        "n_bosons": bosons,
        "n_max": bosons,
        "include_three_site": tj,
        "alpha_nn": tj or spec.alpha_nn == 1.0,
        "three_site_scale": (tj and three_site) or spec.three_site_scale == 1.0,
        "U_parent": not tj or three_site or spec._tj_exchange_from_u_parent(),  # it does not set the J of a lattice
        "U": not (tj and not tj_list and j_given) and (u_sites is None or bool(np.allclose(u_sites, spec.U))),
        "V": not (tj and not tj_list) or spec.V_intra in (0.0, spec.V),
        "t_perp": rungs,
        "J_perp": rungs,
        "V_perp": rungs,
        "delta_eps_inner": inner,
        "B_cubic": not bosons,
        "B_cryst": not bosons,
        "B_spherical_cryst": not bosons,
        "layer_potentials": layers,
        "n_layers": layers or spec.n_layers == 1,
        "cluster_preset": graph or fam in ("triangular_2d", "kagome_2d"),  # the name of a list of bonds in the formula
        "site_positions": graph or tj,
        "sublattice_labels": spec.is_custom_spin_lattice,
        "pinning_sublattice": "pinning_field" in given and bool(spec._pinned_sites()),
        "impurity_site": (tj or fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d")) and "V_imp" in given
        and spec.impurity_site not in (spec.vacancy_sites or ()),
        "optimize_1d_ordering": graph and not tj,
        "spectral_eta": fam in ("anderson_impurity_1d", "periodic_anderson_1d"),
        "eta": fam in ("anderson_impurity_1d", "periodic_anderson_1d"),
        "g_ab": not no_spin and meta.get("g_tensor_override") is None,
        "g_c": not no_spin and meta.get("g_tensor_override") is None,
        "mu_b": not no_spin,
        "num_spins": spec.num_spins == (spec.l1 * spec.l2 if fam == "hubbard_2d" else n_count),
        "l1": (not graph or empty_list) and not tilted and not (chain and n_count is not None and int(n_count) != spec.l1),
        "l2": not graph and not tilted and (spec.l2 == 1 or not (chain or tj_chain)),
        "l3": fam == "hyperhoneycomb_3d" or spec.l3 == 1 or (layers and spec.n_layers in (None, spec.l3)),
        "bc_x": spec.bc_x == ends[0] == "open" or not no_ring,
        "bc_y": spec.bc_y == ends[1] == "open" or not graph,
        "boundary": {spec.bc_x, spec.bc_y, *ends} == {"open"} or not no_ring or _periods_are_only_named(spec),
    }
    unused = [
        f"{name}={getattr(spec, name)!r}"
        for name, ok in used.items()
        if not ok and name in given and not _selects_nothing(getattr(spec, name))
    ]
    if tj and not tj_list and "U" in given and not j_given and spec.U <= 0.0:  # J = 4 t^2 / U needs U > 0
        unused.append(f"U={spec.U}")
    kitaev = fam in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d")
    xyz = ("Jx", "Jy", "Jz") if fam == "heisenberg_xyz_chain" else ("Jx", "Jy") if spec.is_frustrated_2d_spin else ()
    for name, parts in (("J", xyz), ("K", ("Kx", "Ky", "Kz") if kitaev else ())):  # not used beside all of its components
        total, values = getattr(spec, name), [getattr(spec, k) for k in parts]
        if values and None not in values and {name, f"{name}_dimer"} & given and total and all(abs(v - total) > 1.0e-12 for v in values):
            unused.append(f"{name}={total}")
    used_meta = {
        "local_fields": _family_takes_local_fields(spec),
        "layer_fields": layers,
        "onsite_potentials": tj or fermion_graph,
        "U_onsite": fermion_graph and not spinless_graph,
        "custom_exchange_bonds": tj_list,
        "custom_density_bonds": tj_list,
        "three_color_labels": spec.is_custom_spin_lattice,
        "g_tensor_override": not no_spin,
    }
    unused += [f"metadata['{key}']" for key, ok in used_meta.items() if not ok and not _selects_nothing(meta.get(key))]
    for key in _TJ_INPUTS_IN_METADATA:
        value, first = meta.get(key), getattr(spec, key) if key in given else None  # the one outside `metadata` comes first
        idle = not tj or (key == "U_parent" and not used[key]) or (key == "three_site_scale" and not three_site and value != 1.0)
        if (idle and not _selects_nothing(value)) or (None not in (value, first) and float(value) != float(first)):
            unused.append(f"metadata['{key}']")
    if "spinful" in meta and not fermion_graph and bool(meta["spinful"]) != (electrons and fam != "tv_chain_1d"):
        unused.append("metadata['spinful']")
    if tj and not keeps_sz and {"n_up", "n_down"} & given:  # there only the number of electrons counts
        up, down = (spec.n_elec - n if m is None else m for m, n in ((spec.n_up, spec.n_down or 0), (spec.n_down, spec.n_up or 0)))
        if up != down:
            unused.append(f"n_up - n_down={up - down}")
    lists = {
        "custom_bonds": (spec.custom_bonds, _BOND_KEYS),
        "custom_hoppings": (spec.custom_hoppings, _HOPPING_KEYS),
        "metadata['custom_exchange_bonds']": (meta.get("custom_exchange_bonds") if tj else None, _BOND_KEYS),
        "metadata['custom_density_bonds']": (meta.get("custom_density_bonds") if tj else None, _BOND_KEYS),
    }
    for name, (entries, keys) in lists.items():
        extra: Dict[str, None] = {}
        for entry in entries or () if fam in keys else ():
            u, v = _ends(entry)
            if u == v and not (fermion_graph and name == "custom_hoppings"):  # there it is the potential of an orbital
                extra[f"{name} entry ({u}, {v})"] = None
            if not isinstance(entry, Mapping):
                if len(entry) == 3 and isinstance(entry[2], Mapping):
                    entry = entry[2]
                elif len(entry) == 4 and str(entry[3]).lower() in _ELECTRON_COUPLINGS:  # (u, v, value, kind)
                    entry = {_ELECTRON_COUPLINGS[str(entry[3]).lower()][0]: entry[2]}
                else:
                    entry = {}
            known = keys[fam] - ({"J", "J_pair"} if spinless_graph else set())
            if fam != "custom_spin_lattice":
                known = known - (_covered_keys(entry) & {"t"})
                if entry.get("kind") is not None and str(entry["kind"]).lower() not in _ELECTRON_COUPLINGS:
                    known = known - {"kind"}
            elif entry.get("J_tensor") is not None:  # the whole coupling of two spins; only `Dm` is added to it
                known = {"u", "v", "kind", "J_tensor", "Dm"}
            else:
                known = known - _covered_keys(entry)
            extra.update({f"{name}[...]['{k}']": None for k in sorted(map(str, entry)) if k not in known})
        unused += extra
    return unused


def _family_takes_local_fields(spec: SpinModelSpec) -> bool:
    """`metadata['local_fields']` enters the Hamiltonian of the spin-1/2 lattice families only."""
    return not (
        spec.is_fermionic
        or spec.is_impurity
        or spec.is_kondo_lattice
        or spec.is_periodic_anderson
        or spec.is_multilayer_hubbard
        or spec.is_custom_fermion_lattice
        or spec.is_bosonic
        or spec.is_spin1
        or spec.is_tj_lattice
    )


def _spec_active_local_fields(spec: SpinModelSpec) -> np.ndarray | None:
    """`metadata['local_fields']` as an array `(P_full, 3)` with zeros on the removed sites, or `None` if nothing is left of it."""
    if not isinstance(spec.metadata, Mapping) or spec.metadata.get("local_fields") is None:
        return None
    if not _family_takes_local_fields(spec):
        return None
    p_full = int(spec.P)
    lf_arr = np.array(spec.metadata["local_fields"], dtype=np.float64).reshape(p_full, 3)
    lf_arr[[int(v) for v in (spec.vacancy_sites or ()) if 0 <= int(v) < p_full]] = 0.0
    return lf_arr if np.any(np.abs(lf_arr) > 1.0e-15) else None


def _add_pauli_terms_to_table(h_tab: PauliSumTable, extra_terms: Sequence[Tuple[float, List[Tuple[int, str]]]]) -> PauliSumTable:
    """Merges `extra_terms` into `h_tab`, combining duplicate Pauli strings accurately."""
    if not extra_terms:
        return h_tab
    p = int(h_tab.num_qubits)
    h_ext = deduplicate_pauli_terms(p, list(extra_terms))
    if h_ext.num_terms == 0:
        return h_tab
    if h_tab.num_terms == 0:
        return h_ext
    xb = np.vstack([h_tab.x_bits, h_ext.x_bits])
    zb = np.vstack([h_tab.z_bits, h_ext.z_bits])
    signed_w = np.concatenate(
        [
            h_tab.weights * np.where(h_tab.signs != 0, -1.0, 1.0),
            h_ext.weights * np.where(h_ext.signs != 0, -1.0, 1.0),
        ]
    )
    row_map: Dict[Tuple[bytes, bytes], int] = {}
    uniq_x: List[np.ndarray] = []
    uniq_z: List[np.ndarray] = []
    uniq_w: List[float] = []
    for r_i in range(xb.shape[0]):
        key = (xb[r_i].tobytes(), zb[r_i].tobytes())
        if key in row_map:
            uniq_w[row_map[key]] += float(signed_w[r_i])
        else:
            row_map[key] = len(uniq_w)
            uniq_x.append(xb[r_i])
            uniq_z.append(zb[r_i])
            uniq_w.append(float(signed_w[r_i]))
    keep = [i for i, wv in enumerate(uniq_w) if abs(wv) > 1.0e-15]
    if not keep:
        return PauliSumTable.from_terms(p, [])
    w_arr = np.array([abs(uniq_w[i]) for i in keep], dtype=np.float64)
    s_arr = np.array([1 if uniq_w[i] < 0.0 else 0 for i in keep], dtype=np.uint8)
    return PauliSumTable(
        num_qubits=p,
        x_bits=np.ascontiguousarray(np.stack([uniq_x[i] for i in keep], axis=0), dtype=np.uint8),
        z_bits=np.ascontiguousarray(np.stack([uniq_z[i] for i in keep], axis=0), dtype=np.uint8),
        signs=np.ascontiguousarray(s_arr, dtype=np.uint8),
        weights=np.ascontiguousarray(w_arr, dtype=np.float64),
    )


def _apply_spin_half_local_fields(
    spec: SpinModelSpec,
    h_tab: PauliSumTable,
    p_tab: PauliSumTable,
    native: Any,
) -> Tuple[PauliSumTable, PauliSumTable, Any]:
    lf = _spec_active_local_fields(spec)
    if lf is None:
        return h_tab, p_tab, native
    p_full = int(spec.P)
    vac_set = {int(v) for v in (spec.vacancy_sites or ()) if 0 <= int(v) < p_full}
    act_sites = [i for i in range(p_full) if i not in vac_set]
    if h_tab.num_qubits == len(act_sites):
        q_pairs = list(enumerate(act_sites))
    else:
        q_pairs = [(i, i) for i in act_sites]
    extra: List[Tuple[float, List[Tuple[int, str]]]] = []
    for q_idx, orig_i in q_pairs:
        for ax_i, ch in enumerate(("x", "y", "z")):
            hv = float(lf[orig_i, ax_i])
            if abs(hv) > 1.0e-15:
                extra.append((-0.5 * hv, [(q_idx, ch)]))
    if not extra:
        return h_tab, p_tab, native
    h_new = _add_pauli_terms_to_table(h_tab, extra)
    plaqs = list(getattr(native, "plaquettes", ()) or ())
    if vac_set and h_new.num_qubits == p_full:
        h_new, plaqs, _ = _compact_pauli_table_vacancies(h_new, plaqs, spec.vacancy_sites)
        p_new = PauliSumTable.from_terms(h_new.num_qubits, [(1.0, ops) for ops in plaqs])
    else:
        p_new = p_tab
    gen = GenericPauliSpinModel(h_new.num_qubits, h_new, plaqs, l1=spec.l1, l2=spec.l2)
    return h_new, p_new, gen


def build_pauli_hamiltonian(spec: SpinModelSpec) -> Tuple[PauliSumTable, PauliSumTable, Any]:
    """
    Constructs `(hamiltonian_pauli_table, conserved_plaquette_table, native_model)` for `spec`.
    For fermion models, the returned PauliSumTable omits the Jordan-Wigner constant (identity)
    energy shift, which is tracked separately on the native model.
    For `hyperhoneycomb_3d` at large `L` (`P > 256`), builds the exact spin-1/2 Kitaev bond table
    directly from `KitaevHyperhoneycomb3D.bonds`.
    """
    spec = SpinModelSpec.of(spec)
    fam = spec.family
    b_cub = spec.resolved_b_cubic()
    g_ten = spec.resolved_g_tensor()

    if fam in ("jkgamma_j3", "kitaev_heisenberg"):
        gamma_v = spec.Gamma if fam == "jkgamma_j3" else 0.0
        j3_v = spec.J3 if fam == "jkgamma_j3" else 0.0
        kx, ky, kz = spec.resolved_kitaev_couplings()
        model = JKGammaJ3Honeycomb(
            spec.l1,
            spec.l2,
            J=spec.J,
            K=kx,
            Kx=kx,
            Ky=ky,
            Kz=kz,
            Gamma=gamma_v,
            J3=j3_v,
            B_field=b_cub,
            g_tensor=g_ten if spec._g_tensor_given() else None,
            mu_b=spec.mu_b,
            bc_x=spec.bc_x,
            bc_y=spec.bc_y,
        )
        if spec.vacancy_sites:
            h_c, pl_c, _ = _compact_pauli_table_vacancies(
                model.hamiltonian_pauli_table(), model.plaquettes, spec.vacancy_sites
            )
            p_c = PauliSumTable.from_terms(h_c.num_qubits, [(1.0, ops) for ops in pl_c])
            return _apply_spin_half_local_fields(
                spec, h_c, p_c, GenericPauliSpinModel(h_c.num_qubits, h_c, pl_c, l1=spec.l1, l2=spec.l2)
            )
        return _apply_spin_half_local_fields(spec, model.hamiltonian_pauli_table(), model.plaquette_pauli_table(), model)

    if fam == "kitaev_honeycomb":
        kx, ky, kz = spec.resolved_kitaev_couplings()
        isotropic_k = abs(kx - ky) < 1e-14 and abs(ky - kz) < 1e-14
        if isotropic_k and abs(spec.kappa) < 1e-15 and not spec.vacancy_sites and _spec_active_local_fields(spec) is None:
            model = JKGammaJ3Honeycomb(
                spec.l1,
                spec.l2,
                J=0.0,
                K=kx,
                Gamma=0.0,
                J3=0.0,
                B_field=b_cub,
                g_tensor=g_ten if spec._g_tensor_given() else None,
                mu_b=spec.mu_b,
                bc_x=spec.bc_x,
                bc_y=spec.bc_y,
            )
            return model.hamiltonian_pauli_table(), model.plaquette_pauli_table(), model

        # Anisotropic Kx, Ky, Kz, 3-spin kappa term, or vacancies on honeycomb lattice
        base = JKGammaJ3Honeycomb(
            spec.l1,
            spec.l2,
            J=0.0,
            K=kx,
            Gamma=0.0,
            J3=0.0,
            B_field=b_cub,
            g_tensor=g_ten,
            mu_b=spec.mu_b,
            bc_x=spec.bc_x,
            bc_y=spec.bc_y,
        )
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        k_map = {"x": kx, "y": ky, "z": kz}
        adj: Dict[int, Dict[str, int]] = {q: {} for q in range(base.P)}
        for a, b, ch in base.nn_bonds:
            kv = k_map[ch]
            if abs(kv) > 1e-15:
                terms.append((0.25 * kv, [(a, ch), (b, ch)]))
            adj[a][ch] = b
            adj[b][ch] = a
        if abs(spec.kappa) > 1e-15:
            for j in range(base.P):
                for al, be, ga in [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")]:
                    if al in adj[j] and be in adj[j]:
                        terms.append((-float(spec.kappa), [(adj[j][al], al), (j, ga), (adj[j][be], be)]))
        b_vec = np.asarray(b_cub, dtype=np.float64)
        eff_b = float(spec.mu_b) * (b_vec @ g_ten)
        for q in range(base.P):
            for ax_i, ch in enumerate(("x", "y", "z")):
                if abs(eff_b[ax_i]) > 1e-15:
                    terms.append((-0.5 * float(eff_b[ax_i]), [(q, ch)]))
        h_tab = deduplicate_pauli_terms(base.P, terms)
        if spec.vacancy_sites:
            h_tab, pl_c, _ = _compact_pauli_table_vacancies(h_tab, base.plaquettes, spec.vacancy_sites)
            p_tab = PauliSumTable.from_terms(h_tab.num_qubits, [(1.0, ops) for ops in pl_c])
            gen = GenericPauliSpinModel(h_tab.num_qubits, h_tab, pl_c, l1=spec.l1, l2=spec.l2)
            return _apply_spin_half_local_fields(spec, h_tab, p_tab, gen)
        p_tab = base.plaquette_pauli_table()
        gen = GenericPauliSpinModel(base.P, h_tab, base.plaquettes, l1=spec.l1, l2=spec.l2)
        return _apply_spin_half_local_fields(spec, h_tab, p_tab, gen)

    if fam == "toric_code_2d":
        tc = KitaevToricCode(spec.l1, spec.l2)
        terms = []
        plaqs: List[List[Tuple[int, str]]] = []
        for x in range(tc.lx):
            for y in range(tc.ly):
                s_ops = [(q, "x") for q in tc.star_links(x, y)]
                p_ops = [(q, "z") for q in tc.plaquette_links(x, y)]
                if abs(spec.Je) > 1e-15:
                    terms.append((-float(spec.Je), s_ops))
                if abs(spec.Jm) > 1e-15:
                    terms.append((-float(spec.Jm), p_ops))
                plaqs.append(p_ops)
        b_vec = np.asarray(b_cub, dtype=np.float64)
        eff_b = float(spec.mu_b) * (b_vec @ g_ten)
        hx_tot = float(spec.hx_toric) + 0.5 * float(eff_b[0])
        hy_tot = 0.5 * float(eff_b[1])
        hz_tot = float(spec.hz_toric) + 0.5 * float(eff_b[2])
        for q in range(tc.P):
            if abs(hx_tot) > 1e-15:
                terms.append((-hx_tot, [(q, "x")]))
            if abs(hy_tot) > 1e-15:
                terms.append((-hy_tot, [(q, "y")]))
            if abs(hz_tot) > 1e-15:
                terms.append((-hz_tot, [(q, "z")]))
        h_tab = deduplicate_pauli_terms(tc.P, terms)
        p_tab = PauliSumTable.from_terms(tc.P, [(1.0, ops) for ops in plaqs])
        return _apply_spin_half_local_fields(spec, h_tab, p_tab, tc)

    if fam == "heisenberg_xyz_chain":
        p_full = int(spec.resolved_n_sites())
        vac_set = set(int(v) for v in (spec.vacancy_sites or ()))
        act_sites = [i for i in range(p_full) if i not in vac_set]
        s_map = {orig: idx for idx, orig in enumerate(act_sites)}
        p = len(act_sites)
        if p < 2:
            raise ValueError("heisenberg_xyz_chain requires P >= 2 active spins")
        jx = float(spec.J if spec.Jx is None else spec.Jx)
        jy = float(spec.J if spec.Jy is None else spec.Jy)
        jz = float(spec.J if spec.Jz is None else spec.Jz)
        dx, dy, dz = spec.Dm
        n_bonds = p_full if (spec.bc_x == "periodic" and p_full > 2) else (p_full - 1)
        terms = []
        for i_orig in range(n_bonds):
            j_orig = (i_orig + 1) % p_full
            if i_orig not in s_map or j_orig not in s_map:
                continue
            i, j = s_map[i_orig], s_map[j_orig]
            if abs(jx) > 1e-15:
                terms.append((0.25 * jx, [(i, "x"), (j, "x")]))
            if abs(jy) > 1e-15:
                terms.append((0.25 * jy, [(i, "y"), (j, "y")]))
            if abs(jz) > 1e-15:
                terms.append((0.25 * jz, [(i, "z"), (j, "z")]))
            # D . (S_i x S_j) = Dx(Sy Sz - Sz Sy) + Dy(Sz Sx - Sx Sz) + Dz(Sx Sy - Sy Sx)
            if abs(dx) > 1e-15:
                terms.append((0.25 * dx, [(i, "y"), (j, "z")]))
                terms.append((-0.25 * dx, [(i, "z"), (j, "y")]))
            if abs(dy) > 1e-15:
                terms.append((0.25 * dy, [(i, "z"), (j, "x")]))
                terms.append((-0.25 * dy, [(i, "x"), (j, "z")]))
            if abs(dz) > 1e-15:
                terms.append((0.25 * dz, [(i, "x"), (j, "y")]))
                terms.append((-0.25 * dz, [(i, "y"), (j, "x")]))
        b_vec = np.asarray(b_cub, dtype=np.float64)
        eff_b = float(spec.mu_b) * (b_vec @ g_ten)
        for q in range(p):
            for ax_i, ch in enumerate(("x", "y", "z")):
                if abs(eff_b[ax_i]) > 1e-15:
                    terms.append((-0.5 * float(eff_b[ax_i]), [(q, ch)]))
        h_tab = deduplicate_pauli_terms(p, terms)
        empty_p = PauliSumTable.from_terms(p, [])
        gen = GenericPauliSpinModel(p, h_tab, (), l1=p, l2=1)
        return _apply_spin_half_local_fields(spec, h_tab, empty_p, gen)

    if fam == "hyperhoneycomb_3d":
        kx, ky, kz = spec.resolved_kitaev_couplings()
        hh = KitaevHyperhoneycomb3D(
            spec.l1, spec.l2, spec.l3, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz, kappa=spec.kappa
        )
        terms = []
        for a, b, ch, j_pauli in hh.bonds:
            if abs(j_pauli) > 1e-15:
                terms.append((-float(j_pauli), [(int(a), str(ch)), (int(b), str(ch))]))
        if abs(spec.kappa) > 1e-15:
            for j in range(hh.P):
                for al, be, ga in [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")]:
                    terms.append((-float(spec.kappa), [(int(hh._adj[j][al]), al), (j, ga), (int(hh._adj[j][be]), be)]))
        b_vec = np.asarray(b_cub, dtype=np.float64)
        eff_b = float(spec.mu_b) * (b_vec @ g_ten)
        for q in range(hh.P):
            for ax_i, ch in enumerate(("x", "y", "z")):
                if abs(eff_b[ax_i]) > 1e-15:
                    terms.append((-0.5 * float(eff_b[ax_i]), [(q, ch)]))
        h_tab = deduplicate_pauli_terms(hh.P, terms)
        if spec.vacancy_sites:
            h_tab, _, _ = _compact_pauli_table_vacancies(h_tab, (), spec.vacancy_sites)
            gen = GenericPauliSpinModel(h_tab.num_qubits, h_tab, (), l1=spec.l1, l2=spec.l2)
            return _apply_spin_half_local_fields(spec, h_tab, PauliSumTable.from_terms(h_tab.num_qubits, []), gen)
        empty_p = PauliSumTable.from_terms(hh.P, [])
        return _apply_spin_half_local_fields(spec, h_tab, empty_p, hh)

    if fam in ("hubbard_1d", "hubbard_2d", "tv_chain_1d"):
        fm = spec.to_fermionic_model()
        _, h_tab = fm.physical_hamiltonian_pauli_table()
        empty_p = PauliSumTable.from_terms(fm.P, [])
        return h_tab, empty_p, fm

    if fam == "kondo_lattice_1d":
        km = spec.to_kondo_lattice_model()
        h_tab, _ = km.build_pauli_hamiltonian(penalty_weight=0.0)
        empty_p = PauliSumTable.from_terms(km.P, [])
        return h_tab, empty_p, km

    if fam == "multilayer_hubbard_2d":
        mm = spec.to_multilayer_hubbard_model()
        _, h_tab = mm.physical_hamiltonian_pauli_table()
        empty_p = PauliSumTable.from_terms(mm.P, [])
        return h_tab, empty_p, mm

    if fam == "periodic_anderson_1d":
        pm = spec.to_periodic_anderson_model()
        h_tab, _ = pm.build_pauli_hamiltonian(penalty_weight=0.0)
        empty_p = PauliSumTable.from_terms(pm.P, [])
        return h_tab, empty_p, pm

    if fam == "anderson_impurity_1d":
        im = spec.to_impurity_model()
        _, h_tab = im.build_pauli_hamiltonian(penalty_weight=0.0)
        empty_p = PauliSumTable.from_terms(im.P, [])
        return h_tab, empty_p, im

    if spec.is_custom_fermion_lattice:
        fg = spec.to_fermion_graph()
        _, h_tab = fg.physical_hamiltonian_pauli_table()
        empty_p = PauliSumTable.from_terms(fg.P, [])
        return h_tab, empty_p, fg

    if spec.is_custom_spin_lattice:
        sg = spec.to_spin_graph()
        if sg.u1_sz_conserved_zero_field and sg.num_sites >= 2:
            fm2 = sg.to_frustrated_2d_model()
            return fm2.hamiltonian_pauli_table(), fm2.plaquette_pauli_table(), fm2
        h_tab = sg.to_pauli_hamiltonian()
        empty_p = PauliSumTable.from_terms(sg.P, [])
        return h_tab, empty_p, GenericPauliSpinModel(sg.P, h_tab, (), l1=sg.P, l2=1)

    if spec.is_frustrated_2d_spin:
        fm2 = spec.to_frustrated_2d_model()
        return fm2.hamiltonian_pauli_table(), fm2.plaquette_pauli_table(), fm2

    if fam == "spin1_haldane_chain":
        raise ValueError(
            "spin1_haldane_chain lives on a genuine d = 3 qutrit LocalHilbertSpace (LocalOperatorMPO) and is "
            "intentionally not forced into a d = 2 qubit PauliSumTable; use spec.to_spin1_model() or analyze_model(spec)."
        )

    if fam == "bose_hubbard_1d":
        raise ValueError(
            "bose_hubbard_1d lives on a truncated bosonic Fock LocalHilbertSpace (d = n_max + 1, LocalOperatorMPO) and is "
            "intentionally not forced into a qubit PauliSumTable; use spec.to_boson_model() or analyze_model(spec)."
        )

    if fam == "tj_lattice":
        raise ValueError(
            "tj_lattice lives on the Gutzwiller-projected no-double-occupancy d = 3 LocalHilbertSpace ({|0>, |up>, |dn>}, "
            "LocalOperatorMPO) and is intentionally not padded into a d = 4 two-qubit space; use spec.to_tj_model() or analyze_model(spec)."
        )

    raise ValueError(f"Unhandled family {fam!r}")


def _lanczos_ed_generic_pauli_table(
    h_tab: PauliSumTable,
    p_tab: PauliSumTable,
    *,
    compute_gap: bool = True,
    compute_magic: bool = False,
    max_iter: int = 180,
    tol: float = 1e-12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Matrix-free `2^P` 2-pass Lanczos exact diagonalization on any `PauliSumTable` (`P <= 18`)."""
    p = h_tab.num_qubits
    if p > 18:
        raise ValueError(f"Exact statevector Lanczos ED requires P <= 18 (got P = {p})")
    t0 = time.perf_counter()
    dim = 1 << p

    def solve_lowest(ortho: Sequence[np.ndarray], s_val: int) -> Tuple[float, np.ndarray]:
        rng = np.random.default_rng(s_val)
        v0 = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
        for u in ortho:
            v0 -= np.vdot(u, v0) * u
        v0 /= np.linalg.norm(v0)
        m_steps = min(int(max_iter), dim - len(ortho))
        V = np.zeros((m_steps, dim), dtype=np.complex128)
        alphas = np.zeros(m_steps, dtype=np.float64)
        betas = np.zeros(m_steps, dtype=np.float64)
        V[0] = v0
        prev_e = float("inf")
        k_used = m_steps
        for j in range(m_steps):
            w = h_tab.apply_to_statevector(V[j])
            for u in ortho:
                w -= np.vdot(u, w) * u
            if j > 0:
                w -= betas[j - 1] * V[j - 1]
            aj = float(np.real(np.vdot(V[j], w)))
            alphas[j] = aj
            w -= aj * V[j]
            if j > 0:
                ov = V[: j + 1].conj() @ w
                w -= ov @ V[: j + 1]
            for u in ortho:
                w -= np.vdot(u, w) * u
            bj = float(np.linalg.norm(w))
            if (j >= 10 and (j % 5 == 0)) or bj < 1e-13 or j == m_steps - 1:
                t_mat = np.diag(alphas[: j + 1])
                if j > 0:
                    ib = np.arange(j)
                    t_mat[ib, ib + 1] = betas[:j]
                    t_mat[ib + 1, ib] = betas[:j]
                te, tv = np.linalg.eigh(t_mat)
                cur_e = float(te[0])
                res_est = bj * abs(float(tv[j, 0]))
                if bj < 1e-13 or (res_est < tol and abs(cur_e - prev_e) < tol) or j == m_steps - 1:
                    k_used = j + 1
                    break
                prev_e = cur_e
            if j + 1 < m_steps:
                betas[j] = bj
                V[j + 1] = w / bj
        t_mat = np.diag(alphas[:k_used])
        if k_used > 1:
            ib = np.arange(k_used - 1)
            t_mat[ib, ib + 1] = betas[: k_used - 1]
            t_mat[ib + 1, ib] = betas[: k_used - 1]
        te, tv = np.linalg.eigh(t_mat)
        psi = tv[:, 0] @ V[:k_used]
        for u in ortho:
            psi -= np.vdot(u, psi) * u
        psi /= np.linalg.norm(psi)
        return float(te[0]), psi

    e0, psi0 = solve_lowest((), seed)
    h_psi0 = h_tab.apply_to_statevector(psi0)
    variance = max(0.0, float(np.real(np.vdot(h_psi0, h_psi0))) - e0 * e0)

    e1 = float("nan")
    gap = float("nan")
    if compute_gap and dim >= 2:
        _, psi1_cand = solve_lowest((psi0,), seed + 101)
        # 2x2 Rayleigh-Ritz subspace projection matching jkgamma.py
        h_psi1 = h_tab.apply_to_statevector(psi1_cand)
        h_sub = np.array(
            [
                [np.vdot(psi0, h_psi0), np.vdot(psi0, h_psi1)],
                [np.vdot(psi1_cand, h_psi0), np.vdot(psi1_cand, h_psi1)],
            ],
            dtype=np.complex128,
        )
        h_sub = 0.5 * (h_sub + h_sub.conj().T)
        ev2 = np.linalg.eigvalsh(h_sub)
        e0 = float(ev2[0])
        e1 = float(ev2[1])
        gap = max(0.0, e1 - e0)

    # Half-cut entanglement entropy S_EE
    half = p // 2
    mat_half = psi0.reshape(1 << half, 1 << (p - half))
    sv = np.linalg.svd(mat_half, compute_uv=False)
    pr = sv * sv
    pr = pr[pr > 1e-30]
    s_ee = float(-np.sum(pr * np.log(pr)))

    mean_flux = float("nan")
    if p_tab.num_terms > 0:
        f_vals = []
        for m in range(p_tab.num_terms):
            sub = PauliSumTable(
                p,
                p_tab.x_bits[m : m + 1],
                p_tab.z_bits[m : m + 1],
                p_tab.signs[m : m + 1],
                np.ones(1, dtype=np.float64),
            )
            f_vals.append(float(np.real(np.vdot(psi0, sub.apply_to_statevector(psi0)))))
        mean_flux = float(np.mean(f_vals))

    # Local <S_q^z> = 0.5 <sigma_q^z> and uniform magnetizations <S^alpha> = 0.5 <sigma^alpha>
    local_sz = [
        float(np.real(np.vdot(psi0, PauliSumTable.from_terms(p, [(0.5, [(q, "z")])]).apply_to_statevector(psi0))))
        for q in range(p)
    ]
    mags = []
    for ch in ("x", "y"):
        mt = PauliSumTable.from_terms(p, [(0.5 / p, [(q, ch)]) for q in range(p)])
        mags.append(float(np.real(np.vdot(psi0, mt.apply_to_statevector(psi0)))))
    mags.append(float(np.mean(local_sz)) if p > 0 else 0.0)

    magic_m2 = float("nan")
    if compute_magic and p <= 11:
        magic_m2 = stabilizer_renyi_entropy_exact_statevector(psi0, p)

    return {
        "energy": e0,
        "energy_per_spin": e0 / p,
        "first_excited_energy": e1,
        "gap": gap,
        "energy_variance": variance,
        "half_cut_entropy": s_ee,
        "mean_flux": mean_flux,
        "local_sz": local_sz,
        "mag_xyz": mags,
        "magnetization_m_over_msat": 2.0 * mags[2],
        "magic_m2": magic_m2,
        "elapsed_s": time.perf_counter() - t0,
    }


def _exact_pauli_thermal_grid_ed(
    h_tab: PauliSumTable,
    temps_arr: np.ndarray,
) -> Dict[str, Any]:
    """Exact full-spectrum canonical thermal observables on a `PauliSumTable` (`P <= 12`)."""
    t0 = time.perf_counter()
    p = int(h_tab.num_qubits)
    if p > 12:
        raise ValueError(f"Exact full-spectrum thermal ED requires P <= 12 (got P = {p})")
    dim = 1 << p
    h_mat = np.zeros((dim, dim), dtype=np.complex128)
    e_vec = np.zeros(dim, dtype=np.complex128)
    for col in range(dim):
        e_vec[col] = 1.0
        h_mat[:, col] = h_tab.apply_to_statevector(e_vec)
        e_vec[col] = 0.0
    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    evals = np.linalg.eigvalsh(h_mat)
    e_min = float(evals[0])
    e_scale = max(1.0e-12, abs(e_min), abs(float(evals[-1])))
    deg0 = int(np.sum(evals <= e_min + 1.0e-11 * e_scale))

    t_list: List[float] = []
    e_list: List[float] = []
    ep_list: List[float] = []
    cv_list: List[float] = []
    s_list: List[float] = []
    for t_raw in temps_arr:
        tv = float(t_raw)
        t_list.append(tv)
        if tv <= 0.0:
            e_list.append(e_min)
            ep_list.append(e_min / p)
            cv_list.append(0.0)
            s_list.append(math.log(max(1, deg0)) / p)
        else:
            beta = 1.0 / tv
            shifted = np.minimum(700.0, beta * (evals - e_min))
            w = np.exp(-shifted)
            z = float(np.sum(w))
            pb = w / z
            e_th = float(np.sum(pb * evals))
            e2_th = float(np.sum(pb * ((evals - e_th) ** 2)))
            e_list.append(e_th)
            ep_list.append(e_th / p)
            cv_list.append((beta * beta * e2_th) / p)
            s_list.append((math.log(z) + beta * (e_th - e_min)) / p)
    return {
        "temperatures": t_list,
        "energy": e_list[0] if len(e_list) == 1 else e_list,
        "energy_per_spin": ep_list,
        "specific_heat_per_spin": cv_list,
        "entropy_per_spin": s_list,
        "elapsed_s": time.perf_counter() - t0,
    }


def _solve_tj_with_dm_exact_ed(
    spec: SpinModelSpec,
    native: TJLatticeModel,
    *,
    compute_gap: bool = True,
) -> Dict[str, Any]:
    """
    Exact Gutzwiller-projected Fock diagonalization for `tj_lattice` with Dzyaloshinskii-Moriya
    interaction `D . (S_i x S_j)` (`n_sites <= 12`) on the nearest-neighbour bonds, in the planes and between the layers,
    whatever `J`, `J_prime` and `J_perp` are; on a custom graph, on the bonds that are given with an exchange.
    """
    t0 = time.perf_counter()
    n = int(native.n_sites)
    if n > 12:
        raise ValueError(f"Exact t-J + DM diagonalization requires n_sites <= 12 (got {n}).")
    dx, dy, dz = float(spec.Dm[0]), float(spec.Dm[1]), float(spec.Dm[2])
    b_vec = np.asarray(spec.resolved_b_cubic(), dtype=np.float64)
    eff_b = float(spec.mu_b) * (b_vec @ spec.resolved_g_tensor())
    eff_bx, eff_by, eff_bz = float(eff_b[0]), float(eff_b[1]), float(eff_b[2])
    conserves_sz = (
        abs(dx) <= 1.0e-15
        and abs(dy) <= 1.0e-15
        and abs(eff_bx) <= 1.0e-15
        and abs(eff_by) <= 1.0e-15
    )
    nu_t, nd_t = int(native.n_up), int(native.n_down)
    ne_t = nu_t + nd_t

    basis_masks: List[int] = []

    def _enum_sites(site_i: int, cur_mask: int, u_cnt: int, d_cnt: int) -> None:
        rem = n - site_i
        if conserves_sz:
            if u_cnt > nu_t or d_cnt > nd_t or (nu_t - u_cnt) + (nd_t - d_cnt) > rem:
                return
        else:
            if u_cnt + d_cnt > ne_t or (ne_t - (u_cnt + d_cnt)) > rem:
                return
        if site_i == n:
            if (conserves_sz and u_cnt == nu_t and d_cnt == nd_t) or ((not conserves_sz) and u_cnt + d_cnt == ne_t):
                basis_masks.append(cur_mask)
            return
        _enum_sites(site_i + 1, cur_mask, u_cnt, d_cnt)
        _enum_sites(site_i + 1, cur_mask | (1 << (2 * site_i)), u_cnt + 1, d_cnt)
        _enum_sites(site_i + 1, cur_mask | (1 << (2 * site_i + 1)), u_cnt, d_cnt + 1)

    _enum_sites(0, 0, 0, 0)
    dim = len(basis_masks)
    if dim == 0:
        raise ValueError(f"Empty Gutzwiller sector for n_sites={n}, n_up={nu_t}, n_down={nd_t}.")
    mask_to_idx = {m: idx for idx, m in enumerate(basis_masks)}
    h_mat = np.zeros((dim, dim), dtype=np.complex128)

    def _apply_ops(mask: int, ops: Sequence[Tuple[int, bool]]) -> Tuple[int, float] | None:
        cur = mask
        sgn = 1.0
        for mode, is_dag in reversed(ops):
            bit = (cur >> mode) & 1
            if is_dag:
                if bit:
                    return None
                if (cur & ((1 << mode) - 1)).bit_count() & 1:
                    sgn = -sgn
                cur |= (1 << mode)
            else:
                if not bit:
                    return None
                if (cur & ((1 << mode) - 1)).bit_count() & 1:
                    sgn = -sgn
                cur ^= (1 << mode)
        return cur, sgn

    def _spin_ops(site_i: int, axis: int) -> List[Tuple[complex, List[Tuple[int, bool]]]]:
        up, dn = 2 * site_i, 2 * site_i + 1
        if axis == 0:
            return [(0.5, [(up, True), (dn, False)]), (0.5, [(dn, True), (up, False)])]
        if axis == 1:
            return [(-0.5j, [(up, True), (dn, False)]), (0.5j, [(dn, True), (up, False)])]
        return [(0.5, [(up, True), (up, False)]), (-0.5, [(dn, True), (dn, False)])]

    monomials: List[Tuple[complex, List[Tuple[int, bool]]]] = []
    for u, v, t_uv in native.hop_bonds:
        if abs(t_uv) <= 1.0e-15:
            continue
        for sp in (0, 1):
            monomials.append((-float(t_uv), [(2 * u + sp, True), (2 * v + sp, False)]))
            monomials.append((-float(t_uv), [(2 * v + sp, True), (2 * u + sp, False)]))

    alpha_nn = float(native.alpha_nn)
    for u, v, j_uv in native.exchange_bonds:
        if abs(j_uv) > 1.0e-15:
            for ax in range(3):
                for cu, op_u in _spin_ops(u, ax):
                    for cv, op_v in _spin_ops(v, ax):
                        monomials.append((float(j_uv) * cu * cv, op_u + op_v))
            if abs(alpha_nn) > 1.0e-15:
                c_nn = -0.25 * float(j_uv) * alpha_nn
                for su in (0, 1):
                    for sv in (0, 1):
                        monomials.append((c_nn, [(2 * u + su, True), (2 * u + su, False), (2 * v + sv, True), (2 * v + sv, False)]))
    new_site = {int(old): k for k, old in enumerate(getattr(native, "_orig_site_indices", None) or range(n))}
    for i_dm, j_dm in ((new_site[a], new_site[b]) for a, b in spec._tj_dm_pairs()):
        for comp, (a_ax, b_ax) in zip((dx, dy, dz), ((1, 2), (2, 0), (0, 1))):
            if abs(comp) <= 1.0e-15:
                continue
            for sgn_ab, p_ax, q_ax in ((1.0, a_ax, b_ax), (-1.0, b_ax, a_ax)):
                for cp, op_p in _spin_ops(i_dm, p_ax):
                    for cq, op_q in _spin_ops(j_dm, q_ax):
                        monomials.append((comp * sgn_ab * cp * cq, op_p + op_q))

    for u, v, v_uv in native.density_bonds:
        if abs(v_uv) <= 1.0e-15:
            continue
        for su in (0, 1):
            for sv in (0, 1):
                monomials.append((float(v_uv), [(2 * u + su, True), (2 * u + su, False), (2 * v + sv, True), (2 * v + sv, False)]))

    for i_s, j_s, k_s, g_ijk in native.three_site_triples:
        if abs(g_ijk) <= 1.0e-15:
            continue
        for dst, src in ((i_s, k_s), (k_s, i_s)):
            for sp in (0, 1):
                opp = 1 - sp
                monomials.append(
                    (-float(g_ijk), [(2 * dst + sp, True), (2 * j_s + opp, True), (2 * j_s + opp, False), (2 * src + sp, False)])
                )
                monomials.append(
                    (float(g_ijk), [(2 * dst + opp, True), (2 * j_s + sp, True), (2 * j_s + opp, False), (2 * src + sp, False)])
                )

    for i_s in range(n):
        eps_i = float(native.site_potentials[i_s])
        if abs(eps_i) > 1.0e-15:
            monomials.append((eps_i, [(2 * i_s, True), (2 * i_s, False)]))
            monomials.append((eps_i, [(2 * i_s + 1, True), (2 * i_s + 1, False)]))
        fz_i = float(native.site_hz[i_s])
        for ax, f_val in enumerate((eff_bx, eff_by, fz_i)):
            if abs(f_val) <= 1.0e-15:
                continue
            for cs, op_s in _spin_ops(i_s, ax):
                monomials.append((-f_val * cs, op_s))

    for col, m_ket in enumerate(basis_masks):
        for coeff, ops in monomials:
            res_ap = _apply_ops(m_ket, ops)
            if res_ap is not None:
                m_bra, sgn = res_ap
                row = mask_to_idx.get(m_bra)
                if row is not None:
                    h_mat[row, col] += coeff * sgn

    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    evals, evecs = np.linalg.eigh(h_mat)
    e0 = float(evals[0])
    e1 = float(evals[1]) if (compute_gap and dim >= 2) else float("nan")
    gap = max(0.0, e1 - e0) if (compute_gap and dim >= 2) else float("nan")
    psi0 = evecs[:, 0]
    probs = np.abs(psi0) ** 2
    site_dens = np.zeros(n, dtype=np.float64)
    site_sz = np.zeros(n, dtype=np.float64)
    for idx_b, m_b in enumerate(basis_masks):
        pr = float(probs[idx_b])
        if pr <= 0.0:
            continue
        for i_s in range(n):
            u_b = (m_b >> (2 * i_s)) & 1
            d_b = (m_b >> (2 * i_s + 1)) & 1
            site_dens[i_s] += pr * (u_b + d_b)
            site_sz[i_s] += 0.5 * pr * (u_b - d_b)
    return {
        "energy": e0,
        "energy_per_spin": e0 / n,
        "energy_per_site": e0 / n,
        "first_excited_energy": e1,
        "gap": gap,
        "energy_variance": 0.0,
        "double_occupancy_mean": 0.0,
        "site_density": site_dens.tolist(),
        "site_sz": site_sz.tolist(),
        "n_elec": ne_t,
        "backend_used": "python_gutzwiller_fock_dm_ed",
        "elapsed_s": time.perf_counter() - t0,
    }


def analyze_model(spec: Any) -> Dict[str, Any]:
    """
    Performs exact algebraic symmetry, conservation-law, Klein-duality, geometry-trap,
    and solver-eligibility analysis on `spec` (`SpinModelSpec`, `SingleIonSpec`, `SingleIonResult`,
    or declarative `dict`) without exponential `2^P` / `d^L` statevector allocation.
    """
    from .single_ion import SingleIonResult, SingleIonSpec

    if isinstance(spec, SingleIonSpec):
        return spec.analyze()
    if isinstance(spec, SingleIonResult):
        return {
            "spec": spec.spec.to_dict(),
            "ion_kind": spec.ion_kind,
            "hilbert_space_dim": spec.dim,
            "hamiltonian_preview": spec.hamiltonian_preview,
            "assumption_checklist": spec.assumption_checklist,
            "conventions": spec.cef_conventions(),
        }
    if isinstance(spec, Mapping):
        if "shell" in spec and "family" not in spec:
            return SingleIonSpec.from_dict(spec).analyze()
    spec = SpinModelSpec.of(spec)
    if spec.is_bosonic:
        bm = spec.to_boson_model()
        n_s = bm.n_sites
        loc_d = bm.local_dim
        mpo_b = bm.build_mpo(include_mu=True)
        sec_dim = bm.sector_dimension
        ed_ok = bool(sec_dim <= MAX_LOCAL_SECTOR_ED_DIM)
        mps_ok = bool(n_s <= 64)
        ana_bos = bm.analytical_bosonization()
        ph_hole_sym = bool(bm.n_max == 1 and bm.n_bosons * 2 == n_s)

        g_warns_b: List[str] = [
            "In 1D at T = 0 with repulsive interactions (U > 0 or hard-core n_max = 1), zero-point quantum fluctuations (Pitaevskii-Stringari "
            "uncertainty-relation theorem) forbid true thermodynamic Bose-Einstein condensation (ODLRO): the Penrose-Onsager 1-RDM "
            "largest-eigenvalue fraction f_cond = lambda_max(rho^(1)) / N_bosons diagnoses 1D quasi-condensation with algebraic off-diagonal "
            "decay <b_i^dag b_{i+r}> ~ r^{-1/(2 K_LL)} (f_cond ~ L^{-1/(2 K_LL)} -> 0 slowly in the Tomonaga-Luttinger superfluid vs "
            "exponential decay and f_cond ~ 1/L in the gapped Mott/CDW insulator, where `luttinger_K_est` is only a finite-q_1 structure-factor "
            "estimator decaying as O(1/L) rather than a Luttinger parameter; only U = V = 0 has f_cond = 1)."
        ]
        if bm.n_max >= 2 and abs(bm.U) < 0.8 * max(1e-6, abs(bm.t)) and bm.n_bosons >= 2 and bm.n_max < min(bm.n_bosons, 5):
            g_warns_b.append(
                f"Weak-repulsion soft-core regime (U/|t| = {bm.U / max(1e-9, abs(bm.t)):.3f}) with Fock cutoff n_max = {bm.n_max}: "
                "monitor `max_cutoff_occupancy_prob` = max_i P(n_i = n_max) in observables and increase n_max if it exceeds 0.02."
            )
        if n_s < 8:
            g_warns_b.append(
                f"Short bosonic chain (L = {n_s}): long-wavelength Tomonaga-Luttinger estimator K_LL = 2*pi * lim_{'{q->0}'} S_n(q)/q "
                "and BKT Superfluid-Mott crossover ((U/t)_c ~ 3.37 at n = 1, K_c = 2) carry finite-q curvature; compare against L = 12..24."
            )

        solvers_b: Dict[str, Dict[str, Any]] = {
            "stabilizer": {
                "eligible": False,
                "reason": f"Inapplicable: Bose-Hubbard chains live on truncated bosonic Fock space (d = {loc_d}) with non-commuting hopping and interaction terms.",
            },
            "free_majorana": {
                "eligible": False,
                "reason": "Inapplicable: Interacting Bose-Hubbard chains do not reduce to free Majorana fermions (except the Tonks-Girardeau point n_max = 1, V = 0 via Jordan-Wigner).",
            },
            "majorana_qmc": {
                "eligible": False,
                "decision_basis": "registered_sign_free_model_and_local_hilbert_space",
                "reason": "Refused (registered 'majorana_qmc' is dedicated to static Z_2 gauge-flux Kitaev spin-1/2 models; worldline / worm QMC for Bose-Hubbard is not registered—use 'ed' or 'mps').",
            },
            "ed": {
                "eligible": ed_ok,
                "reason": (
                    f"Bipartite canonical U(1)_N sector-projected Bosonic Lanczos ED applies (d = {loc_d}, L = {n_s} in {loc_d}^{n_s} space, N_bosons = {bm.n_bosons}, sector dim = {sec_dim:,d} <= {MAX_LOCAL_SECTOR_ED_DIM:,d})."
                    if ed_ok
                    else f"Refused (bosonic canonical sector Hilbert-space wall): sector dim = {sec_dim:,d} exceeds {MAX_LOCAL_SECTOR_ED_DIM:,d} limit; use 'mps' (arbitrary-d FSA-MPO 2-site DMRG up to L = 64)."
                ),
            },
            "camps": {
                "eligible": False,
                "reason": (
                    f"Refused (bosonic Fock representation): bose_hubbard_1d uses truncated bosonic Fock space d = n_max + 1 = {loc_d} "
                    "without qubit stabilizer Cl_2 circuits. Use 'mps' (arbitrary-d FSA-MPO 2-site DMRG with exact <H^2> variance, 1-RDM "
                    "Penrose-Onsager f_cond, and Tomonaga-Luttinger K_LL) or 'ed' (bipartite canonical U(1)_N sector Lanczos)."
                ),
            },
            "mps": {
                "eligible": mps_ok,
                "reason": (
                    f"Generalized d = {loc_d} Sparse FSA-MPO 2-site Bosonic DMRG / MPS (MPO bond dim D_H = {mpo_b.max_bond_dim}) with exact <H^2> - <H>^2 variance, 1-RDM Penrose-Onsager f_cond, S_n(q), and Tomonaga-Luttinger K_LL applies at T = 0 (L = {n_s})."
                    if mps_ok
                    else f"Refused: 1D Bosonic DMRG/MPS is restricted to L <= 64 sites (got L = {n_s})."
                ),
            },
            "aklt_exact": {
                "eligible": False,
                "reason": "Inapplicable: Analytical AKLT Valence-Bond-Solid MPS applies only to d = 3 Spin-1 chains at beta_bq = 1/3.",
            },
            "lswt": {
                "eligible": False,
                "reason": "Inapplicable: Holstein-Primakoff Linear Spin-Wave Theory applies to bilinear spin Hamiltonians, not Bose-Hubbard Fock lattices.",
            },
        }

        return {
            "spec": spec.to_dict(),
            "hamiltonian_preview": spec.rendered_hamiltonian_formula(),
            "assumption_checklist": spec.assumption_checklist(),
            "conventions": {
                "spin_operator": f"Truncated bosonic Fock operators b_i, b_i^dag, n_i = b_i^dag b_i on d = n_max + 1 = {loc_d} basis |0>,...,|{bm.n_max}>",
                "zeeman_term": "-mu sum_i n_i (chemical potential; canonical charge gap Delta_c = E_0(N+1) + E_0(N-1) - 2 E_0(N) is evaluated across fixed-N canonical sectors)",
                "crystallographic_axes": "1D bosonic lattice chain / periodic ring",
                "energy_units": "Dimensionless units of the nearest-neighbor boson hopping t",
            },
            "hamiltonian_summary": {
                "local_hilbert_dim": loc_d,
                "n_max": bm.n_max,
                "num_spins": n_s,
                "n_bosons": bm.n_bosons,
                "filling": round(bm.filling, 8),
                "hilbert_space_dim": int(loc_d ** n_s) if (loc_d ** n_s) <= (1 << 53) else f"{loc_d}^{n_s}",
                "hilbert_space_dim_log2": round(n_s * math.log2(float(loc_d)), 6),
                "mpo_max_bond_dim": mpo_b.max_bond_dim,
                "num_pauli_terms": None,
                "num_elementary_plaquettes": 0,
                "canonical_sector_dim": sec_dim,
                "hole_doping": None,
                "analytical_bosonization": ana_bos,
                "hermitian_verified": True,
                "cpp_backend_available": HAS_CPP,
            },
            "symmetries": {
                "all_pauli_terms_commute": False,
                "num_anticommuting_term_pairs": None,
                "plaquette_flux_conserved": False,
                "max_flux_commutator_hs_norm": 0.0,
                "mean_flux_commutator_hs_norm": 0.0,
                "sample_flux_breaking_commutator_terms": [],
                "su2_spin_rotation_conserved": False,
                "u1_conserved_spin_axes": [],
                "u1_boson_number_conserved": True,
                "spatial_inversion_symmetric": True,
                "hard_core_particle_hole_z2": ph_hole_sym,
                "perron_frobenius_unique_positive_ground_state": bool(bm.t > 0.0 and bm.sector_dimension >= 1),
                "time_reversal_invariant": True,
                "time_reversal_odd_l2_norm": 0.0,
                "kramers_degeneracy_guaranteed": False,
                "klein_duality": None,
                "stabilizer_exact": False,
            },
            "geometry_warnings": [*spec._unused_input_notes, *g_warns_b],
            "solver_eligibility": solvers_b,
        }

    if spec.is_spin1:
        s1 = spec.to_spin1_model()
        n_s = s1.n_sites
        mpo_s1 = s1.build_mpo()
        hy_s1 = float(getattr(s1, "hy", 0.0))
        h_s1 = np.array([float(s1.hx), hy_s1, float(s1.hz)], dtype=np.float64)
        tol_s1 = 1.0e-13 * max(abs(float(s1.J)), abs(float(s1.D)), float(np.max(np.abs(h_s1))))
        no_field = [bool(abs(v) <= tol_s1) for v in h_s1]
        no_aniso = bool(abs(float(s1.D)) <= tol_s1)
        tr_ok = all(no_field)
        so3_ok = bool(no_aniso and tr_ok)
        u1_axes_s1 = [
            name
            for ax, name in enumerate("xyz")
            if (ax == 2 or no_aniso) and all(no_field[k] for k in range(3) if k != ax)
        ]
        gone = {int(v) for v in getattr(s1, "vacancy_sites", ()) or ()}
        n_spins_s1 = n_s - len(gone)
        # The inversions i -> c - i about the centre of a bond that map the remaining spins onto themselves
        left = {i for i in range(n_s) if i not in gone}
        ring = s1.periodic and n_s > 2
        centres = [c for c in (range(n_s) if ring else [min(left) + max(left)] if left else []) if (c % 2 or (ring and n_s % 2))]
        inversion = any({(c - i) % n_s if ring else c - i for i in left} == left for c in centres)
        dihedral_d2 = tr_ok
        sec_dim = s1.sector_dimension
        half_dim = max(s1.half_dimensions)
        ed_ok = bool(sec_dim <= MAX_LOCAL_SECTOR_ED_DIM and half_dim <= MAX_SPIN1_HALF_DIM)
        mps_ok = bool(n_s <= 64)
        aklt_ok = bool(s1.is_aklt_point)

        g_warns: List[str] = []
        if s1.has_open_ends:
            g_warns.append(
                "Open Spin-1 Haldane chains (OBC) host two fractionalized Spin-1/2 Kennedy-Tasaki edge states, creating a 4-fold "
                "quasi-degenerate ground manifold (S_tot = 0 singlet + S_tot = 1 triplet with edge splitting Delta_edge ~ exp(-L/xi), "
                "identically 0 at AKLT beta_bq = 1/3): |E_0(S^z=1) - E_0(S^z=0)| measures edge splitting, whereas the bulk Haldane "
                "magnon gap lies at E_0(S^z=2) - min(E_0(S^z=0), E_0(S^z=1)) (or E_0(S^z=1) - E_0(S^z=0) on a periodic ring)."
            )
        if n_spins_s1 < 8:
            g_warns.append(
                f"Short Spin-1 chain (L = {n_spins_s1}): at the Heisenberg point (beta_bq = 0, correlation length xi ~ 6.03 sites), "
                "finite-size gap and string-order estimates deviate noticeably from the thermodynamic limit (Delta_Haldane / J ~ 0.4105, "
                "O_str^z ~ 0.3743); compare against L = 12..32 via 'mps' / 'ed'."
            )

        solvers_s1: Dict[str, Dict[str, Any]] = {
            "stabilizer": {
                "eligible": False,
                "reason": "Inapplicable: Spin-1 chains live on d = 3 qutrit LocalHilbertSpace with non-commuting SU(2) generators.",
            },
            "free_majorana": {
                "eligible": False,
                "reason": "Inapplicable: Spin-1 bilinear-biquadratic chains do not reduce to non-interacting Majorana fermions.",
            },
            "majorana_qmc": {
                "eligible": False,
                "decision_basis": "registered_sign_free_model_and_local_hilbert_space",
                "reason": "Refused (registered 'majorana_qmc' is dedicated to d = 2 static Z_2 gauge-flux Kitaev spin-1/2 models; use 'ed' or 'mps' for d = 3 Spin-1 chains).",
            },
            "ed": {
                "eligible": ed_ok,
                "reason": (
                    f"Bipartite U(1) S_tot^z sector-projected Spin-1 Lanczos ED applies (d = 3, L = {n_spins_s1} in 3^{n_spins_s1} = {3**n_spins_s1:,d} space, sector dim = {sec_dim:,d} <= {MAX_LOCAL_SECTOR_ED_DIM:,d})."
                    if ed_ok
                    else (
                        f"Refused (d = 3 Hilbert-space wall): sector dim = {sec_dim:,d} exceeds {MAX_LOCAL_SECTOR_ED_DIM:,d} limit; use 'mps' (2-site FSA-MPO DMRG up to L = 64)."
                        if sec_dim > MAX_LOCAL_SECTOR_ED_DIM
                        else f"Refused (d = 3 Hilbert-space wall): the exact solver enumerates all {half_dim:,d} states of one half of the numbering, more than {MAX_SPIN1_HALF_DIM:,d}; use 'mps' (2-site FSA-MPO DMRG up to L = 64)."
                    )
                ),
            },
            "camps": {
                "eligible": False,
                "reason": (
                    "Refused (local Hilbert-space dimension mismatch): Spin-1 chains have qutrit local dimension d = 3, so qubit Pauli "
                    "stabilizer Cl_2 Clifford circuits (d = 2) cannot be applied directly. Use 'mps' (arbitrary-d FSA-MPO 2-site DMRG "
                    "with exact <H^2> variance) or 'ed' (bipartite U(1) S_tot^z sector Lanczos)."
                ),
            },
            "mps": {
                "eligible": mps_ok,
                "reason": (
                    f"Generalized d = 3 Sparse FSA-MPO 2-site DMRG / MPS (MPO bond dim D_H = {mpo_s1.max_bond_dim}) with exact <H^2> - <H>^2 variance, string order O_str^z, and SPT entanglement spectrum applies at T = 0 (L = {n_s})."
                    if mps_ok
                    else f"Refused: 1D Spin-1 DMRG/MPS is restricted to L <= 64 sites (got L = {n_s})."
                ),
            },
            "aklt_exact": {
                "eligible": aklt_ok,
                "reason": (
                    f"Exact analytical Affleck-Kennedy-Lieb-Tasaki Valence-Bond-Solid MPS (beta_bq = 1/3, D = B = 0, E_0 = -(2/3)*J*N_bonds = {-(2.0/3.0)*s1.J*len(s1.bonds()):.6f}, sigma_H^2 = 0) applies."
                    if aklt_ok
                    else f"Refused: Analytical AKLT MPS applies only at the integrable point beta_bq = 1/3, D = 0, hz = hx = 0, J > 0 and without removed sites (current beta_bq = {s1.beta_bq:.6f}, D = {s1.D:.4f}, hz = {s1.hz:.4f}, hx = {s1.hx:.4f}, vacancy_sites = {s1.vacancy_sites})."
                ),
            },
            "lswt": {
                "eligible": abs(s1.beta_bq) < 1.0e-15,
                "reason": (
                    "Multi-sublattice Colpa para-unitary Linear Spin-Wave Theory with coherent-state (1 - 1/(2S)) single-ion renormalization applies (subject to 1/S ordered-moment audit Delta S < S)."
                    if abs(s1.beta_bq) < 1.0e-15
                    else f"Refused: Bilinear LSWT is inapplicable to biquadratic Spin-1 coupling beta_bq = {s1.beta_bq:.6f} != 0."
                ),
            },
        }

        return {
            "spec": spec.to_dict(),
            "hamiltonian_preview": spec.rendered_hamiltonian_formula(),
            "assumption_checklist": spec.assumption_checklist(),
            "conventions": {
                "spin_operator": "Spin-1 S^alpha in C^{3x3} (d = 3 qutrit basis |+1>, |0>, |-1>; S(S+1) = 2)",
                "zeeman_term": "+D sum_i (S_i^z)^2 - hz sum_i S_i^z - hx sum_i S_i^x - hy sum_i S_i^y",
                "crystallographic_axes": "1D chain spin axes (x, y, z)",
                "energy_units": "Dimensionless units of the Spin-1 exchange J (AKLT VBS point: beta_bq = 1/3)",
            },
            "hamiltonian_summary": {
                "local_hilbert_dim": 3,
                "num_spins": n_spins_s1,
                "hilbert_space_dim": int(3 ** n_spins_s1) if n_spins_s1 <= 30 else f"3^{n_spins_s1}",
                "hilbert_space_dim_log2": round(n_spins_s1 * math.log2(3.0), 6),
                "mpo_max_bond_dim": mpo_s1.max_bond_dim,
                "num_pauli_terms": None,
                "num_elementary_plaquettes": 0,
                "canonical_sector_dim": sec_dim,
                "hole_doping": None,
                "hermitian_verified": True,
                "cpp_backend_available": HAS_CPP,
            },
            "symmetries": {
                "all_pauli_terms_commute": False,
                "num_anticommuting_term_pairs": None,
                "plaquette_flux_conserved": False,
                "max_flux_commutator_hs_norm": 0.0,
                "mean_flux_commutator_hs_norm": 0.0,
                "sample_flux_breaking_commutator_terms": [],
                "su2_spin_rotation_conserved": so3_ok,
                "u1_conserved_spin_axes": u1_axes_s1,
                "z2_dihedral_pi_rotation_spt_protected": dihedral_d2,
                "bond_inversion_symmetric": inversion,
                "aklt_integrable_point": aklt_ok,
                "time_reversal_invariant": tr_ok,
                # tr(S_a^2) / 3 = 2 / 3 on every spin
                "time_reversal_odd_l2_norm": 0.0 if tr_ok else round(float(np.linalg.norm(h_s1)) * math.sqrt(2.0 * n_spins_s1 / 3.0), 10),
                "kramers_degeneracy_guaranteed": False,
                "klein_duality": None,
                "stabilizer_exact": False,
            },
            "geometry_warnings": [*spec._unused_input_notes, *g_warns],
            "solver_eligibility": solvers_s1,
        }

    if spec.is_tj_lattice:
        tm = spec.to_tj_model()
        n_s = tm.n_sites
        mpo_tj = tm.build_mpo(penalty_weight=0.0, real_dtype=True)
        has_dm_tj = spec._dm_acts()
        dm_breaks_sz_tj = has_dm_tj and (abs(float(spec.Dm[0])) > 1.0e-15 or abs(float(spec.Dm[1])) > 1.0e-15)
        # The field h_i on every site: `tm.hx` is only the length of the transverse part (the direction is in the spec), and after
        # the removal of a vacancy only `tm.site_hz` still holds the z part of all fields.
        b_eff_tj = float(spec.mu_b) * (np.asarray(spec.resolved_b_cubic(), dtype=np.float64) @ spec.resolved_g_tensor())
        h_sites_tj = np.array([[b_eff_tj[0], b_eff_tj[1], float(hz_i)] for hz_i in tm.site_hz], dtype=np.float64)
        dm_tj = np.asarray(spec.Dm, dtype=np.float64) if spec._dm_acts() else np.zeros(3)
        layer_f_tj = spec.metadata.get("layer_fields") if isinstance(spec.metadata, Mapping) else None
        tol_tj = 1.0e-13 * max(
            abs(float(v))
            for v in (*b_eff_tj, *dm_tj, *(layer_f_tj or ()), *(b[2] for b in tm.hop_bonds), *(b[2] for b in tm.exchange_bonds))
        )
        no_field_tj = np.max(np.abs(h_sites_tj), axis=0) <= tol_tj
        no_vector_tj = no_field_tj & (np.abs(dm_tj) <= tol_tj)
        u1_axes_tj = [name for ax, name in enumerate("xyz") if all(no_vector_tj[k] for k in range(3) if k != ax)]
        su2_ok = bool(np.all(no_vector_tj))
        tr_ok_tj = bool(np.all(no_field_tj))
        kramers_tj = bool(tr_ok_tj and (tm.n_elec & 1) == 1)
        sec_dim_tj = tm.sector_dimension
        max_ed_tj = MAX_TJ_SECTOR_ED_DIM_CPP if (HAS_CPP and HAS_TJ_CPP) else MAX_TJ_SECTOR_ED_DIM_PY
        dm_ed_dim_tj = (
            math.comb(n_s, tm.n_elec) * (1 << tm.n_elec)
            if (dm_breaks_sz_tj or not tm.u1_conserved)
            else sec_dim_tj
        )
        ed_ok_tj = bool(
            (tm.u1_conserved and sec_dim_tj <= max_ed_tj and not has_dm_tj)
            or (has_dm_tj and dm_ed_dim_tj <= 4096)
        )
        mps_ok_tj = bool(n_s <= 64 and not has_dm_tj)

        g_warns_tj: List[str] = [
            "Gutzwiller projection onto d = 3 ({|0>, |up>, |dn>}, n_i <= 1) eliminates upper-Hubbard-band double occupancy "
            "and induces Eskes-Meinders-Sawatzky Mott spectral-weight transfer (removal weight 1 - x, addition weight 2x per site); "
            "at finite hole doping x > 0, compare include_three_site=True vs False or run EffectiveModel.hubbard_to_tj(...) "
            "to audit O(t^2/U) 3-site correlated-hopping sensitivity."
        ]
        if tm.n_layers >= 2 and (tm.lx < 4 or tm.ly < 2):
            g_warns_tj.append(
                f"Compact multilayer t-J cluster ({tm.lx}x{tm.ly}x{tm.n_layers}, N = {n_s}): non-local Wick-subtracted "
                "interband s_+- (P_{BA}^{conn} < 0) vs intralayer d_{x^2-y^2} correlations diagnose short-range pairing symmetry; "
                "extend along L_x (e.g. 4x2x2 via C++20 ED or 6x2x2..8x2x2 via 'mps') to check spatial decay."
            )

        solvers_tj: Dict[str, Dict[str, Any]] = {
            "stabilizer": {
                "eligible": False,
                "reason": "Inapplicable: Doped d = 3 t-J Hamiltonians combine non-commuting graded fermionic hopping and Heisenberg superexchange.",
            },
            "free_majorana": {
                "eligible": False,
                "reason": "Inapplicable: Gutzwiller-projected d = 3 t-J fermions carry local no-double-occupancy constraints and do not reduce to free Majorana modes.",
            },
            "majorana_qmc": {
                "eligible": False,
                "decision_basis": "registered_sign_free_model_and_local_hilbert_space",
                "reason": "Refused (fermionic doped Mott sign problem & d = 3 local space): use run_tj_thermodynamics (Exact Gibbs / cTPQ) or run_purification_thermodynamics at T > 0, and 'ed' or 'mps' at T = 0.",
            },
            "ed": {
                "eligible": ed_ok_tj,
                "reason": (
                    f"Combinadic-factored (D_occ = {tm.occ_dimension:,d}, D_spin = {tm.spin_dimension:,d}) canonical (N_up={tm.n_up}, N_dn={tm.n_down}) "
                    f"Lanczos ED applies (N = {n_s} in 3^{n_s} space, sector dim = {sec_dim_tj:,d} <= {4096 if has_dm_tj else max_ed_tj:,d})."
                    if ed_ok_tj
                    else (
                        f"Refused (t-J dense DM ED Hilbert-space wall): DM ED dim = {dm_ed_dim_tj:,d} exceeds 4,096."
                        if has_dm_tj
                        else (
                            "Refused: transverse field hx != 0 breaks U(1)_{Sz} sector conservation in combinadic t-J ED; use 'mps' (d = 3 FSA-MPO DMRG)."
                            if not tm.u1_conserved
                            else f"Refused (t-J canonical sector Hilbert-space wall): sector dim = {sec_dim_tj:,d} exceeds {max_ed_tj:,d}; use 'mps' (graded-JW d = 3 FSA-MPO 2-site DMRG up to N = 64)."
                        )
                    )
                ),
            },
            "camps": {
                "eligible": False,
                "reason": (
                    "Refused (no-double-occupancy d = 3 Gutzwiller space): tj_lattice lives directly on d = 3 ({|0>, |up>, |dn>}) "
                    "rather than d = 2 qubits, avoiding artificial doubly-occupied padding states. Use 'mps' (real-valued graded-JW "
                    "d = 3 FSA-MPO 2-site DMRG with White subspace mixing and exact <H^2> variance) or 'ed' (combinadic sector Lanczos)."
                ),
            },
            "mps": {
                "eligible": mps_ok_tj,
                "reason": (
                    f"Real-valued graded Jordan-Wigner d = 3 FSA-MPO 2-site DMRG / MPS (MPO bond dim D_H = {mpo_tj.max_bond_dim}, "
                    f"3-site wedges = {len(tm.three_site_triples)}) with White subspace mixing, exact <H^2> - <H>^2 variance, and "
                    f"4-point Wick-subtracted d_{{x^2-y^2}} / s_+- pairing applies at T = 0 (N = {n_s})."
                    if mps_ok_tj
                    else (
                        "Refused: Dzyaloshinskii-Moriya interaction Dm is not supported by real-valued t-J DMRG/MPS; use 'ed'."
                        if has_dm_tj
                        else f"Refused: d = 3 t-J DMRG/MPS is restricted to N <= 64 sites (got N = {n_s})."
                    )
                ),
            },
            "aklt_exact": {
                "eligible": False,
                "reason": "Inapplicable: Analytical AKLT Valence-Bond-Solid MPS applies only to d = 3 Spin-1 chains at beta_bq = 1/3.",
            },
            "lswt": {
                "eligible": False,
                "reason": "Inapplicable: Linear Spin-Wave Theory applies to undoped ordered spin lattices, not mobile doped t-J electrons.",
            },
        }

        return {
            "spec": spec.to_dict(),
            "hamiltonian_preview": spec.rendered_hamiltonian_formula(),
            "assumption_checklist": spec.assumption_checklist(),
            "conventions": {
                "spin_operator": "Gutzwiller-projected d = 3 basis (|0>, |up>, |dn>) with S^alpha = (1/2) sum_{ss'} tilde{c}_s^dag sigma^alpha_{ss'} tilde{c}_{s'} and n_i <= 1",
                "zeeman_term": "+sum_i eps_i n_i - mu sum_i n_i - hz sum_i S_i^z - hx sum_i S_i^x",
                "crystallographic_axes": f"{tm.lx}x{tm.ly}x{tm.n_layers} vertical-rung-major lattice (site = ((x*L_y + y)*L_z + layer))",
                "energy_units": "Dimensionless units of in-plane nearest-neighbor hopping t (or explicit energy_scale_meV in thermodynamics/dynamics)",
            },
            "hamiltonian_summary": {
                "local_hilbert_dim": 3,
                "num_spins": n_s,
                "n_up": tm.n_up,
                "n_down": tm.n_down,
                "n_elec": tm.n_elec,
                "n_holes": tm.n_holes,
                "filling": round(tm.filling, 8),
                "hole_doping": round(tm.hole_doping, 8),
                "include_three_site": tm.include_three_site,
                "num_three_site_wedges": len(tm.three_site_triples),
                "hilbert_space_dim": int(3 ** n_s) if n_s <= 30 else f"3^{n_s}",
                "hilbert_space_dim_log2": round(n_s * math.log2(3.0), 6),
                "mpo_max_bond_dim": mpo_tj.max_bond_dim,
                "num_pauli_terms": None,
                "num_elementary_plaquettes": 0,
                "occ_sector_dim": tm.occ_dimension,
                "spin_sector_dim": tm.spin_dimension,
                "canonical_sector_dim": sec_dim_tj,
                "hermitian_verified": True,
                "cpp_backend_available": bool(HAS_CPP and HAS_TJ_CPP),
            },
            "symmetries": {
                "all_pauli_terms_commute": False,
                "num_anticommuting_term_pairs": None,
                "plaquette_flux_conserved": False,
                "max_flux_commutator_hs_norm": 0.0,
                "mean_flux_commutator_hs_norm": 0.0,
                "sample_flux_breaking_commutator_terms": [],
                "su2_spin_rotation_conserved": su2_ok,
                "u1_conserved_spin_axes": u1_axes_tj,
                "u1_charge_number_conserved": True,
                "no_double_occupancy_projected": True,
                "time_reversal_invariant": tr_ok_tj,
                # tr(S_a^2) / 3 = 1 / 6 on every site
                "time_reversal_odd_l2_norm": 0.0 if tr_ok_tj else round(float(np.linalg.norm(h_sites_tj)) / math.sqrt(6.0), 10),
                "kramers_degeneracy_guaranteed": kramers_tj,
                "klein_duality": None,
                "stabilizer_exact": False,
            },
            "geometry_warnings": [*spec._unused_input_notes, *g_warns_tj],
            "solver_eligibility": solvers_tj,
        }

    h_tab, p_tab, _ = build_pauli_hamiltonian(spec)
    p = int(h_tab.num_qubits)
    p_left = int(spec._remaining_modes())  # some tables keep the modes of removed sites
    p_mps = p if spec.is_fermionic else p_left  # a removed site of an electron model stays in the chain of tensors as an empty one
    b_cub = spec.resolved_b_cubic()
    b_norm = math.sqrt(b_cub[0] ** 2 + b_cub[1] ** 2 + b_cub[2] ** 2)

    is_ferm_like_ana = bool(
        spec.is_fermionic
        or spec.is_impurity
        or spec.is_custom_fermion_lattice
        or spec.is_kondo_lattice
        or spec.is_multilayer_hubbard
        or spec.is_periodic_anderson
    )
    h_sym = h_tab
    if not is_ferm_like_ana and spec.vacancy_sites:
        from .ftlm import _compact_vacancy_pauli_table

        try:
            h_sym = _compact_vacancy_pauli_table(h_tab, spec)
        except ValueError:
            h_sym = h_tab
    p_sym = int(h_sym.num_qubits)

    # All decisions use H in units of its largest coefficient; the reported norms are in the units of H again.
    h_unit, h_scale = _unit_table(h_sym)

    # Plaquette flux conservation [H, W_p]
    max_wp_comm = 0.0
    mean_wp_comm = 0.0
    sample_breaking_terms: List[str] = []
    if spec.family == "hyperhoneycomb_3d":
        wp_x, wp_z = _hyperhoneycomb_loop_bits(spec)
    else:
        wp_x, wp_z = p_tab.x_bits, p_tab.z_bits
    if len(wp_x) > 0:
        wp_norms = _single_pauli_commutator_norms(h_tab, wp_x, wp_z)
        max_wp_comm = float(np.max(wp_norms))
        mean_wp_comm = float(np.mean(wp_norms))
        sign_bit = p_tab.signs[:1] if p_tab.num_terms > 0 else np.zeros(1, dtype=p_tab.signs.dtype)
        c_tab, _ = pauli_commutator_table(h_tab, PauliSumTable(p, wp_x[:1], wp_z[:1], sign_bit, np.ones(1, dtype=np.float64)))
        if c_tab.num_terms > 0:
            sw = c_tab.signed_weights()
            for ti in np.argsort(-np.abs(sw))[:4]:
                sample_breaking_terms.append(
                    f"{float(sw[ti]):+.4f}*i*{pauli_row_to_string(c_tab.x_bits[ti], c_tab.z_bits[ti])}"
                )

    flux_conserved = len(wp_x) > 0 and (max_wp_comm <= 1e-13 * h_scale)

    # Global spin rotations [H, S_tot^alpha], time reversal, and Z_2 Pauli parities prod_q sigma_q^alpha
    s_tot_unit: Dict[str, float] = {}
    z2_parities: Dict[str, bool] = {}
    fermion_parity_conserved_flag: bool | None = None
    u1_charge_conserved_flag: bool | None = None
    if is_ferm_like_ana:
        el = _electron_symmetry_norms(spec, h_tab)
        s_tot_unit, h_unit, h_scale = el["spin"], el["h_unit"], el["scale"]
        u1_charge_conserved_flag = bool(el["charge"] <= 1e-13)
        fermion_parity_conserved_flag = bool(el["parity"] <= 1e-13)
        tr_odd_unit = el["time_reversal_odd"]
        tr_inv = bool(tr_odd_unit <= 1e-13)
        kramers_guaranteed = bool(tr_inv and el["spins_one_half"] % 2 == 1)
    else:
        tr_inv, tr_odd_unit = check_time_reversal_invariance(h_unit)
        # Some builders keep a removed site as an idle qubit; only the spins that are left count.
        vac_in_range = {int(v) for v in (spec.vacancy_sites or ()) if 0 <= int(v) < p}
        n_spins_left = p_sym if h_sym is not h_tab else (p - (len(vac_in_range) if p == int(spec.P) else 0))
        kramers_guaranteed = bool(tr_inv and (n_spins_left % 2 == 1))
        for ch in ("x", "y", "z"):
            s_tab = PauliSumTable.from_terms(p_sym, [(0.5, [(q, ch)]) for q in range(p_sym)])
            s_tot_unit[ch] = pauli_commutator_table(h_unit, s_tab)[1]
    all_comm, anti_pairs = check_all_terms_commute(h_unit)
    n_par = int(h_unit.num_qubits)
    for ch in ("x", "y", "z"):
        par_tab = PauliSumTable.from_terms(n_par, [(1.0, [(q, ch) for q in range(n_par)])])
        z2_parities[f"prod_sigma_{ch}"] = bool(pauli_commutator_table(h_unit, par_tab)[1] <= 1e-13)
    s_tot_norms = {ch: round(v * h_scale, 10) for ch, v in s_tot_unit.items()}
    tr_odd_norm = tr_odd_unit * h_scale

    su2_conserved = len(s_tot_unit) == 3 and all(v <= 1e-13 for v in s_tot_unit.values())
    u1_axes = [ax for ax, v in s_tot_unit.items() if v <= 1e-13]

    # 4-sublattice Klein duality on honeycomb (Gamma = J3 = B = kappa = 0)
    klein_dual: Dict[str, Any] | None = None
    if spec.family in ("kitaev_heisenberg", "jkgamma_j3", "kitaev_honeycomb"):
        kx, ky, kz = spec.resolved_kitaev_couplings()
        if (
            abs(kx - ky) < 1e-14
            and abs(ky - kz) < 1e-14
            and abs(spec.Gamma) < 1e-14
            and abs(spec.J3) < 1e-14
            and abs(spec.kappa) < 1e-14
            and b_norm < 1e-14
            and _spec_active_local_fields(spec) is None
        ):
            j_dual = -spec.J
            k_dual = kx + 2.0 * spec.J
            exact_periodic_4sub = (
                (spec.bc_x != "periodic" or spec.l1 % 2 == 0)
                and (spec.bc_y != "periodic" or spec.l2 % 2 == 0)
            )
            klein_dual = {
                "J_dual": round(j_dual, 8),
                "K_dual": round(k_dual, 8),
                "order_mapping": "Neel <-> 3-M-star Zigzag, Ferromagnet <-> 3-M-star Stripy",
                "commensurate_on_current_lattice": exact_periodic_4sub,
            }

    # Finite-size geometry trap warnings
    geometry_warnings: List[str] = []
    if spec.is_kondo_lattice:
        km_ana = spec.to_kondo_lattice_model()
        geometry_warnings.append(
            f"On finite L = {km_ana.n_sites} Kondo-Heisenberg chains, weak-coupling Kondo spin gaps scale exponentially "
            "(Delta_s ~ t * exp(-c*|t|/J_K)) and can be masked by finite-box conduction level spacing ~ pi*|t|/L when J_K / |t| < 1; "
            "compare Doniach <s_c.S_f> vs <S_{f,i}.S_{f,i+1}> and doped <S_tot^2> trends across L."
        )
        if km_ana.bc == "periodic" and km_ana.n_elec < km_ana.n_sites and km_ana.n_elec % 2 == 0:
            geometry_warnings.append(
                f"Periodic ring (L = {km_ana.n_sites}) with even doped conduction count N_c = {km_ana.n_elec} can exhibit open-shell +-k_F momentum degeneracy at weak J_K; cross-check against open boundaries."
            )
    if spec.is_multilayer_hubbard:
        mm_ana = spec.to_multilayer_hubbard_model()
        geometry_warnings.append(
            f"On finite {mm_ana.lx}x{mm_ana.ly}x{mm_ana.n_layers} multilayer clusters (N_sites = {mm_ana.n_sites}, P = {mm_ana.P}), "
            "4-point Wick-subtracted site-disjoint pair correlations P_perp^{conn}(r != r') (interlayer s_+-) and parallel-vs-perpendicular "
            "intralayer bond correlations diagnose short-range pairing-channel competition and layer self-doping at T = 0; establishing "
            "thermodynamic 2D BKT / 3D off-diagonal long-range order (ODLRO) requires finite-size scaling across larger planar L_x x L_y."
        )
        if mm_ana.lx == 2 and mm_ana.ly == 2:
            geometry_warnings.append(
                "On a 2x2 plane, every x-bond shares a corner site with every y-bond within the same layer; site-disjoint perpendicular "
                "intralayer d_{x^2-y^2} bond pairs require L_x >= 3 and L_y >= 2 (e.g. 3x2x2, P = 24)."
            )
    if spec.is_periodic_anderson:
        pm_ana = spec.to_periodic_anderson_model()
        geometry_warnings.append(
            f"Periodic Anderson spectral functions A_c(omega), A_f(omega) on L = {pm_ana.n_sites} unit cells use finite Lorentzian broadening eta >= pi*|t|/L: "
            "report `quasiparticle_pole_gap_c` alongside broadened A_c(0) and note that Schrieffer-Wolff mapping to kondo_lattice_1d "
            f"(J_K^SW = {pm_ana.schrieffer_wolff_J_K if pm_ana.schrieffer_wolff_J_K is not None else 'n/a'}) holds asymptotically for V_hyb << U_f where <S_f^2> -> 3/4."
        )
    if spec.is_impurity:
        im_ana = spec.to_impurity_model()
        geometry_warnings.append(
            f"Uniform finite conduction bath (L_bath = {im_ana.n_bath} sites) has discrete level spacing Delta_eps ~ pi*|t|/L_bath: "
            "continued-fraction Lanczos A_f(omega) with Lorentzian broadening eta >= Delta_eps resolves upper/lower Hubbard charge satellites "
            "and finite-cluster low-energy Kondo singlet spectral weight near omega = 0, whereas resolving exponentially small thermodynamic "
            "Kondo temperatures T_K << Delta_eps requires logarithmic Wilson-chain discretization (NRG)."
        )
        if im_ana.n_sites % 2 == 1 and im_ana.n_elec == im_ana.n_sites:
            geometry_warnings.append(
                f"Odd total site count (L = {im_ana.n_sites}) at half-filling leaves one uncompensated spin-1/2 electron in the bath "
                "(S_tot = 1/2, <S_cloud(L-1)^2> = 0.75); use even L for complete singlet screening (<S_cloud(L-1)^2> = 0)."
            )
    if spec.is_fermionic:
        fm_ana = spec.to_fermionic_model()
        geometry_warnings.append(
            "Finite-size enhancement of connected pair correlations P_alpha^{conn}(r) diagnoses pairing-channel competition, not thermodynamic off-diagonal long-range superconducting order (ODLRO) without finite-size scaling."
        )
        if spec.family == "hubbard_2d":
            geometry_warnings.append(
                "On a quasi-1D 2-leg ladder or finite-circumference cylinder (L_y << L_x), P_rung^{conn}(r) > 0 alongside P_{rung-leg}^{conn}(r) < 0 diagnoses short-range d-wave-like sign reversal, while short leg lengths (L_x = 4..6, r <= 3..5) cannot fit algebraic power-law decay exponents and finite-box S = 1 excitation energy Delta_{S=1} includes discrete single-particle level spacing (already nonzero at U = 0); testing 2D thermodynamic ODLRO requires larger L_x and multi-leg circumference scaling (L_y = 2 -> 4 -> 6)."
            )
        open_shell_pbc = (
            (
                (0 < fm_ana.n_up < fm_ana.n_sites and fm_ana.n_up % 2 == 0)
                or (0 < fm_ana.n_down < fm_ana.n_sites and fm_ana.n_down % 2 == 0)
            )
            if fm_ana.spinful
            else (0 < fm_ana.n_elec < fm_ana.n_sites and fm_ana.n_elec % 2 == 0)
        )
        if not fm_ana.is_2d and fm_ana.bc == "periodic" and not fm_ana.vacancy_sites and open_shell_pbc:
            geometry_warnings.append(
                "Even fermion count in an active spin channel on a 1D periodic ring can exhibit +-k_F momentum-shell open-shell degeneracy; compare against closed-shell odd particle counts or open boundary conditions."
            )
    if spec.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        short_periodic = [
            name for name, bc, length in (("l1", spec.bc_x, spec.l1), ("l2", spec.bc_y, spec.l2)) if bc == "periodic" and length == 2
        ]
        if short_periodic:
            geometry_warnings.append(
                f"Periodic length {' and '.join(n + ' = 2' for n in short_periodic)} admits a topological pi-flux stripe degeneracy "
                "(<W_p> != +1 even at the exact Majorana ground energy); a cylinder with periodic l2 >= 3 reproduces <W_p> = +1 "
                "at the pure Kitaev point, whereas small tori generally do not (see the torus note)."
            )
        if spec.bc_x == "periodic" and spec.bc_y == "periodic" and spec.P <= 18:
            geometry_warnings.append(
                "Small torus (P <= 18): at the pure Kitaev point every torus checked by ED (2x2, 2x3, 3x2, 3x3, 2x4, 4x2) has a ground state "
                "that is degenerate across flux sectors or lies outside the 0-flux sector, so <W_p>, entanglement and order parameters "
                "of a single ED/CAMPS state are not unique there; check `gap` and `ground_state_degenerate` before interpreting them."
            )
        if spec.bc_x == "open" or spec.bc_y == "open":
            geometry_warnings.append(
                "Open honeycomb boundaries host localized zigzag-edge Majorana/spin modes that produce an h -> 0+ Curie susceptibility distinct from bulk transitions."
            )
        if (spec.bc_x == "periodic" and spec.l1 % 2 == 1) or (spec.bc_y == "periodic" and spec.l2 % 2 == 1):
            geometry_warnings.append(
                "Odd periodic circumference frustrates 4-sublattice Zigzag/Stripy unit cells; use even periodic lengths (e.g. 4x2 or 4x4) for exact Klein-duality parity."
            )
    if spec.is_custom_spin_lattice and spec.to_spin_graph().has_periodic_wrap_multiedges:
        geometry_warnings.append(
            f"Custom spin graph {spec.to_spin_graph().label!r} merged duplicate periodic-wrap edges onto the same site pair (multi-edges); verify periodic supercell lengths >= 3 along short axes."
        )
    if spec.is_frustrated_2d_spin:
        fm2_ana = spec.to_frustrated_2d_model()
        if fm2_ana.has_periodic_wrap_multiedges:
            geometry_warnings.append(
                f"Periodic axis on {fm2_ana.geometry_tag} is < 3 sites long and folds nearest-neighbor bonds onto the same site pair (multi-edges); use periodic lengths >= 3 for quantitative plateau widths."
            )
        if spec.family in ("triangular_2d", "kagome_2d") and not fm2_ana.is_k_point_three_sublattice_commensurate():
            geometry_warnings.append(
                f"Cluster {fm2_ana.geometry_tag} (bc=({fm2_ana.bc_x},{fm2_ana.bc_y})) frustrates 3-sublattice sqrt(3)xsqrt(3) K=(4*pi/3,0) plateau states (e.g. triangular 1/3 uud or kagome 5/9, 7/9 magnon crystals); use periodic lengths divisible by 3 or cluster_preset='bernu_12'/'bernu_21'."
            )
        if spec.family == "shastry_sutherland_2d":
            oya_1_3 = audit_plateau_commensurability(fm2_ana, (1, 3))
            if not oya_1_3["commensurate_on_cluster"]:
                geometry_warnings.append(
                    f"Cluster {fm2_ana.geometry_tag} accommodates m/m_sat = 0 and 1/2 (and 1/4 if l1*l2 is even), while the m/m_sat = 1/3 triplon supercell (k_SSB = 3) requires l1*l2 divisible by 3 (e.g. l1=3, l2=2 -> P=24)."
                )

    # Algebraic solver eligibility predicates
    _kx_el, _ky_el, _kz_el = spec.resolved_kitaev_couplings()
    _k_scale_el = max(1.0, abs(_kx_el), abs(_ky_el), abs(_kz_el))
    _k_tol_el = 1e-12 * _k_scale_el
    has_loc_f_el = _spec_active_local_fields(spec) is not None
    pure_kitaev_bilinear = (
        spec.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3", "hyperhoneycomb_3d")
        and flux_conserved
        and not spec.vacancy_sites
        and not has_loc_f_el
        and abs(spec.J) <= _k_tol_el
        and abs(spec.Gamma) <= _k_tol_el
        and abs(spec.J3) <= _k_tol_el
        and b_norm <= _k_tol_el
    )
    _toric_zero_field = (
        spec.family == "toric_code_2d"
        and abs(spec.hx_toric) <= 1e-15
        and abs(spec.hz_toric) <= 1e-15
        and b_norm <= 1e-15
        and not spec.vacancy_sites
        and not has_loc_f_el
    )
    stabilizer_eligible = bool(
        all_comm
        and (
            _toric_zero_field
            or (b_norm <= 1e-15 and not has_loc_f_el and h_tab.num_terms <= 2 * p)
        )
    )

    solvers: Dict[str, Dict[str, Any]] = {
        "stabilizer": {
            "eligible": bool(_toric_zero_field),
            "reason": (
                "All star A_v and plaquette B_p operators pairwise commute ([P_m, P_n] = 0); polynomial O(P^3) / O(P alpha(P)) exact stabilizer simulation applies."
                if _toric_zero_field
                else (
                    f"Inapplicable: Hamiltonian has {anti_pairs} anticommuting Pauli term pairs (non-stabilizer eigenstates)."
                    if anti_pairs
                    else "Inapplicable: all terms commute, but this solver is implemented only for toric_code_2d without vacancies and fields."
                )
            ),
        },
        "free_majorana": {
            "eligible": bool(pure_kitaev_bilinear),
            "reason": (
                "Exact [H, W_p] = 0 across all plaquettes with purely bilinear Majorana hopping; O(P^3) exact free-Majorana diagonalization applies."
                if pure_kitaev_bilinear
                else f"Inapplicable: [H, W_p] != 0 (max ||[H, W_p]||_HS = {max_wp_comm:.4e}) or non-Kitaev 4-fermion/Zeeman couplings mix Z_2 flux sectors."
            ),
        },
        "majorana_qmc": {
            "eligible": bool(
                pure_kitaev_bilinear
                and (abs(spec.kappa) <= 1.0e-15 if spec.family == "hyperhoneycomb_3d" else (spec.bc_x == "periodic" and spec.bc_y == "periodic"))
                and p <= 864
            ),
            "decision_basis": "registered_sign_free_model_and_flux_commutator",
            "reason": (
                "Registered sign-problem-free Nasu-Udagawa-Motome Majorana QMC over static Z_2 gauge sectors applies (verified [H, W_p] = 0, real positive fermion weight Z_F(u, beta) >= 0, TV = 0 hybrid BKL/DA kernel)."
                if (
                    pure_kitaev_bilinear
                    and (abs(spec.kappa) <= 1.0e-15 if spec.family == "hyperhoneycomb_3d" else (spec.bc_x == "periodic" and spec.bc_y == "periodic"))
                    and p <= 864
                )
                else (
                    "Refused (3D hyperhoneycomb Majorana QMC currently requires kappa == 0; use 'free_majorana' for T = 0 Weyl nodes at kappa != 0)."
                    if (spec.family == "hyperhoneycomb_3d" and abs(spec.kappa) > 1.0e-15 and pure_kitaev_bilinear)
                    else (
                        "Refused (registered 'majorana_qmc' is dedicated to static Z_2 gauge-flux Kitaev bilinear spin models [H, W_p] = 0; worldline / determinant / CT-QMC for correlated fermion, multilayer Hubbard, Kondo lattice, or Anderson models is not registered—use canonical sector 'ed' or symmetry-preserving 'camps')."
                        if (spec.is_fermionic or spec.is_custom_fermion_lattice or spec.is_multilayer_hubbard or spec.is_impurity or spec.is_kondo_lattice or spec.is_periodic_anderson)
                        else (
                            f"Refused (outside registered sign-free QMC models; broken Z_2 gauge conservation max ||[H, W_p]||_HS = {max_wp_comm:.4e} > 0 or non-Kitaev J/Gamma/J3/B terms couple dynamic vison flips)."
                            if not pure_kitaev_bilinear
                            else "Registered Majorana QMC requires periodic torus boundary conditions and P <= 864."
                        )
                    )
                )
            ),
        },
        "ed": {
            "eligible": bool(spec.to_kondo_lattice_model().sector_dimension <= MAX_KONDO_SECTOR_ED_DIM)
            if spec.is_kondo_lattice
            else (
                bool(spec.to_multilayer_hubbard_model().sector_dimension <= MAX_MULTILAYER_SECTOR_ED_DIM)
                if spec.is_multilayer_hubbard
                else (
                    bool(spec.to_periodic_anderson_model().sector_dimension <= MAX_PAM_SECTOR_ED_DIM)
                    if spec.is_periodic_anderson
                else (
                    bool(spec.to_impurity_model().sector_dimension <= MAX_LOCAL_SECTOR_ED_DIM)
                    if spec.is_impurity
                    else (
                        bool(spec.to_fermion_graph().sector_dimension <= spec.to_fermion_graph().MAX_SECTOR_ED_DIM)
                        if spec.is_custom_fermion_lattice
                        else (
                            bool(spec.to_fermionic_model().sector_dimension <= FermionicLatticeModel.MAX_SECTOR_ED_DIM)
                            if spec.is_fermionic
                            else bool(
                                p_left <= 18
                                or (
                                    (spec.is_frustrated_2d_spin or (spec.is_custom_spin_lattice and spec.to_spin_graph().u1_sz_conserved_zero_field))
                                    and spec.to_frustrated_2d_model().u1_sz_conserved
                                    and math.comb(
                                        spec.P - len(spec.vacancy_sites),
                                        (spec.P - len(spec.vacancy_sites)) // 2,
                                    )
                                    <= MAX_PLATEAU_SECTOR_ED_DIM
                                )
                                or (
                                    spec.family == "heisenberg_xyz_chain"
                                    and p_left <= 20
                                    and spec.Dm == (0.0, 0.0, 0.0)
                                    and abs((spec.J if spec.Jx is None else spec.Jx) - (spec.J if spec.Jy is None else spec.Jy)) < 1e-14
                                    and abs(b_cub[0]) < 1e-14
                                    and abs(b_cub[1]) < 1e-14
                                )
                            )
                        )
                    )
                    )
                )
            ),
            "reason": (
                (
                    f"Canonical (N_c, 2*S_tot^z) block-decomposed Kondo-Heisenberg Lattice Lanczos ED applies (L = {spec.resolved_n_sites()} cells, P = {p} qubits, sector dim = {spec.to_kondo_lattice_model().sector_dimension:,d} <= {MAX_KONDO_SECTOR_ED_DIM:,d})."
                    if spec.to_kondo_lattice_model().sector_dimension <= MAX_KONDO_SECTOR_ED_DIM
                    else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_kondo_lattice_model().sector_dimension:,d} exceeds {MAX_KONDO_SECTOR_ED_DIM:,d} limit; use bond-selective (12, 4, 4) hybrid 'camps' or 'mps'."
                )
                if spec.is_kondo_lattice
                else (
                    (
                        f"Real-symmetric Kronecker (N_up, N_down) Multilayer 2D Hubbard Lanczos ED + 4-point Wick-subtracted s_+- / d-wave pairing diagnostics applies ({spec.to_multilayer_hubbard_model().lx}x{spec.to_multilayer_hubbard_model().ly}x{spec.to_multilayer_hubbard_model().n_layers}, P = {p} modes, sector dim = {spec.to_multilayer_hubbard_model().sector_dimension:,d} <= {MAX_MULTILAYER_SECTOR_ED_DIM:,d})."
                        if spec.to_multilayer_hubbard_model().sector_dimension <= MAX_MULTILAYER_SECTOR_ED_DIM
                        else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_multilayer_hubbard_model().sector_dimension:,d} exceeds {MAX_MULTILAYER_SECTOR_ED_DIM:,d} limit; use 12-coset 'camps' or 'mps'."
                    )
                    if spec.is_multilayer_hubbard
                    else (
                        (
                            f"Canonical (N_up, N_dn) Periodic Anderson Kronecker Lanczos ED + continued-fraction spectral A_c(omega), A_f(omega) applies (L = {spec.resolved_n_sites()} cells, P = {p} modes, sector dim = {spec.to_periodic_anderson_model().sector_dimension:,d} <= {MAX_PAM_SECTOR_ED_DIM:,d})."
                            if spec.to_periodic_anderson_model().sector_dimension <= MAX_PAM_SECTOR_ED_DIM
                            else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_periodic_anderson_model().sector_dimension:,d} exceeds {MAX_PAM_SECTOR_ED_DIM:,d} limit; use 12-coset 'camps' or 'mps'."
                        )
                        if spec.is_periodic_anderson
                        else (
                            (
                                f"Canonical sector-projected Anderson Impurity Lanczos ED + continued-fraction retarded Green's function G_f^R(omega+i*eta) applies (L = {spec.resolved_n_sites()}, P = {p} modes, sector dim = {spec.to_impurity_model().sector_dimension:,d} <= {MAX_LOCAL_SECTOR_ED_DIM:,d})."
                                if spec.to_impurity_model().sector_dimension <= MAX_LOCAL_SECTOR_ED_DIM
                                else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_impurity_model().sector_dimension:,d} exceeds {MAX_LOCAL_SECTOR_ED_DIM:,d} limit; use 12-coset 'camps' or 'mps'."
                            )
                            if spec.is_impurity
                            else (
                                (
                                    f"BLAS-Kronecker canonical (N_up, N_dn) FermionGraph Lanczos ED applies (N_orb = {spec.to_fermion_graph().n_orbitals}, P = {p}, sector dim = {spec.to_fermion_graph().sector_dimension:,d} <= {spec.to_fermion_graph().MAX_SECTOR_ED_DIM:,d})."
                                    if spec.to_fermion_graph().sector_dimension <= spec.to_fermion_graph().MAX_SECTOR_ED_DIM
                                    else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_fermion_graph().sector_dimension:,d} exceeds {spec.to_fermion_graph().MAX_SECTOR_ED_DIM:,d} limit; use 12-coset 'camps' or 'mps'."
                                )
                                if spec.is_custom_fermion_lattice
                                else (
                                    (
                                        f"Canonical sector-projected Fermionic Lanczos ED applies (L = {spec.resolved_n_sites() - len(spec.vacancy_sites)}, P = {p_left} spin-orbitals, sector dim = {spec.to_fermionic_model().sector_dimension:,d} <= {FermionicLatticeModel.MAX_SECTOR_ED_DIM:,d})."
                                        if spec.to_fermionic_model().sector_dimension <= FermionicLatticeModel.MAX_SECTOR_ED_DIM
                                        else f"Refused (canonical sector Hilbert-space wall): sector dim = {spec.to_fermionic_model().sector_dimension:,d} exceeds {FermionicLatticeModel.MAX_SECTOR_ED_DIM:,d} limit; use 'fermionic_camps' / 'camps'."
                                    )
                                    if spec.is_fermionic
                                    else (
                                        f"Matrix-free Lanczos exact diagonalization applies (P = {p_left})."
                                        if (
                                            p_left <= 18
                                            or (spec.family == "heisenberg_xyz_chain" and p_left <= 20)
                                            or (
                                                (spec.is_frustrated_2d_spin or (spec.is_custom_spin_lattice and spec.to_spin_graph().u1_sz_conserved_zero_field))
                                                and spec.to_frustrated_2d_model().u1_sz_conserved
                                                and math.comb(
                                                    spec.P - len(spec.vacancy_sites),
                                                    (spec.P - len(spec.vacancy_sites)) // 2,
                                                )
                                                <= MAX_PLATEAU_SECTOR_ED_DIM
                                            )
                                        )
                                        else f"Refused (exponential Hilbert-space wall): P = {p_left} requires 2^{p_left} complex128 amplitudes ({_state_vector_gib_text(p_left)} per vector; limit is P <= 18, or U(1)_Sz max sector <= {MAX_PLATEAU_SECTOR_ED_DIM:,d} / high-field solve_magnetization_plateaus)."
                                    )
                                )
                            )
                        )
                    )
                )
            ),
        },
        "camps": {
            "eligible": bool(spec.family != "hyperhoneycomb_3d" and p_mps <= 64),
            "reason": (
                f"Bond-selective (12, 4, 4) Z_2^F-preserving Hybrid Fermion-Spin Clifford-Augmented MPS ([w, (-1)^{{N_c}}] = 0, disentangling intra-cell Kondo Bell singlets to chi = 1) applies at T = 0 (L = {spec.resolved_n_sites()}, P = {p_mps} qubits)."
                if (spec.is_kondo_lattice and p_mps <= 64)
                else (
                    f"12-coset Grassmann-even / Z_2^F fermion-parity-preserving Clifford-Augmented MPS ([w, Z_0 Z_1] = 0, Yosprakob et al. arXiv:2510.04164) with exact H^2 variance applies at T = 0 (P = {p_mps} modes)."
                    if ((spec.is_fermionic or spec.is_custom_fermion_lattice or spec.is_multilayer_hubbard or spec.is_impurity or spec.is_periodic_anderson) and p_mps <= 64)
                    else (
                        f"Clifford-Augmented MPS (C_flux / I + 20-coset Cl_2 + 2-site DMRG) with exact H^2 variance certificate applies at T = 0 (P = {p_mps})."
                        if (spec.family != "hyperhoneycomb_3d" and p_mps <= 64)
                        else "Refused: 1D/cylinder CAMPS is restricted to 1D chains or 2D cylinders/tori with P <= 64 (3D lattices suffer volume-law MPS bond growth)."
                    )
                )
            ),
        },
        "mps": {
            "eligible": bool(spec.family != "hyperhoneycomb_3d" and p_mps <= 64),
            "reason": (
                f"Standard Jordan-Wigner 2-site Fermionic/Hybrid DMRG / MPS baseline (Clifford disabled, C = I) applies at T = 0 (P = {p_mps} modes/qubits)."
                if ((spec.is_fermionic or spec.is_custom_fermion_lattice or spec.is_multilayer_hubbard or spec.is_impurity or spec.is_kondo_lattice or spec.is_periodic_anderson) and p_mps <= 64)
                else (
                    f"Standard 2-site DMRG / MPS baseline (Clifford disabled, C = I) applies at T = 0 (P = {p_mps})."
                    if (spec.family != "hyperhoneycomb_3d" and p_mps <= 64)
                    else "Refused: 1D/cylinder MPS is restricted to 1D chains or 2D cylinders/tori with P <= 64."
                )
            ),
        },
        "aklt_exact": {
            "eligible": False,
            "reason": f"Inapplicable: analytical VBS AKLT MPS applies only to S = 1 spin1_haldane_chain at beta_bq = 1/3 (got family={spec.family!r}).",
        },
        "lswt": {
            "eligible": not (
                spec.is_fermionic
                or spec.is_custom_fermion_lattice
                or spec.is_multilayer_hubbard
                or spec.is_impurity
                or spec.is_kondo_lattice
                or spec.is_periodic_anderson
                or spec.family == "toric_code_2d"
                or (spec.family in ("kitaev_honeycomb", "hyperhoneycomb_3d") and abs(spec.kappa) > 1.0e-15)
            ),
            "reason": (
                f"Multi-sublattice Colpa para-unitary Linear Spin-Wave Theory (torque stationarity + dynamical stability + 1/S contraction guardrails, INS S(q,w) & q=0 ESR/AFMR) applies (P = {p})."
                if not (
                    spec.is_fermionic
                    or spec.is_custom_fermion_lattice
                    or spec.is_multilayer_hubbard
                    or spec.is_impurity
                    or spec.is_kondo_lattice
                    or spec.is_periodic_anderson
                    or spec.family == "toric_code_2d"
                    or (spec.family in ("kitaev_honeycomb", "hyperhoneycomb_3d") and abs(spec.kappa) > 1.0e-15)
                )
                else f"Refused: Bilinear Holstein-Primakoff LSWT does not apply to itinerant fermion, 4-spin Toric Code, or 3-spin chiral kappa={spec.kappa} Hamiltonians."
            ),
        },
    }

    if p_mps < 2:
        refusal = {"eligible": False, "reason": "Refused: a matrix product state needs at least 2 spins, and 1 is left; use solver='ed'."}
        solvers.update({"camps": refusal, "mps": dict(refusal)})

    return {
        "spec": spec.to_dict(),
        "hamiltonian_preview": spec.rendered_hamiltonian_formula(),
        "assumption_checklist": spec.assumption_checklist(),
        "conventions": {
            "spin_operator": "S^alpha = sigma^alpha / 2 (eigenvalues +-1/2)" if spec.family != "toric_code_2d" else "Pauli sigma^alpha (eigenvalues +-1)",
            "zeeman_term": "-mu_B * sum_i B . (g_i S_i)",
            "crystallographic_axes": "a = [1,1,-2]/sqrt(6), b = [-1,1,0]/sqrt(2), c* = [1,1,1]/sqrt(3)",
            "energy_units": "Dimensionless units of the exchange couplings (J, K, Gamma, J3, Je, Jm)",
        },
        "hamiltonian_summary": {
            "num_spins": p_left,
            "hilbert_space_dim_log2": p_left,
            "num_pauli_terms": h_tab.num_terms,
            "num_elementary_plaquettes": p_tab.num_terms if spec.family != "hyperhoneycomb_3d" else (4 * spec.l1 * spec.l2 * spec.l3),
            "canonical_sector_dim": (
                spec.to_kondo_lattice_model().sector_dimension
                if spec.is_kondo_lattice
                else (
                    spec.to_multilayer_hubbard_model().sector_dimension
                    if spec.is_multilayer_hubbard
                    else (
                        spec.to_periodic_anderson_model().sector_dimension
                        if spec.is_periodic_anderson
                        else (
                            spec.to_impurity_model().sector_dimension
                            if spec.is_impurity
                            else (
                                spec.to_fermion_graph().sector_dimension
                                if spec.is_custom_fermion_lattice
                                else (spec.to_fermionic_model().sector_dimension if spec.is_fermionic else None)
                            )
                        )
                    )
                )
            ),
            "hole_doping": (
                round(spec.to_multilayer_hubbard_model().hole_doping, 8)
                if spec.is_multilayer_hubbard
                else (
                    round(spec.to_fermion_graph().hole_doping, 8)
                    if spec.is_custom_fermion_lattice
                    else (round(spec.to_fermionic_model().hole_doping, 8) if spec.is_fermionic else None)
                )
            ),
            "hermitian_verified": True,
            "cpp_backend_available": HAS_CPP,
        },
        "symmetries": {
            "all_pauli_terms_commute": all_comm,
            "num_anticommuting_term_pairs": anti_pairs,
            "plaquette_flux_conserved": flux_conserved,
            "max_flux_commutator_hs_norm": round(max_wp_comm, 10),
            "mean_flux_commutator_hs_norm": round(mean_wp_comm, 10),
            "sample_flux_breaking_commutator_terms": sample_breaking_terms,
            "su2_spin_rotation_conserved": su2_conserved,
            "u1_conserved_spin_axes": u1_axes,
            "s_tot_commutator_hs_norms": s_tot_norms,
            "z2_global_pauli_parities": z2_parities,
            "global_fermion_parity_conserved": fermion_parity_conserved_flag,
            "u1_charge_conserved": u1_charge_conserved_flag,
            "time_reversal_invariant": tr_inv,
            "time_reversal_odd_l2_norm": round(tr_odd_norm, 10),
            "kramers_degeneracy_guaranteed": kramers_guaranteed,
            "klein_duality": klein_dual,
            "stabilizer_exact": stabilizer_eligible,
        },
        "geometry_warnings": [*spec._unused_input_notes, *geometry_warnings],
        "solver_eligibility": solvers,
    }


def estimate_resources(
    spec: SpinModelSpec | Any,
    *,
    solver: str = "auto",
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_temperatures: int = 16,
) -> Dict[str, Any]:
    """Estimates memory footprint and wall-clock runtime before launching a calculation."""
    if not isinstance(spec, SpinModelSpec):
        if type(spec).__name__ == "ExcitationKMCSpec" or (
            isinstance(spec, Mapping)
            and (
                str(spec.get("family", "")).strip().lower() in ("excitation_kmc", "ruby_kmc", "f10_kmc")
                or ("concentration" in spec and "supercell" in spec)
            )
        ):
            from .excitation_kmc import estimate_excitation_kmc_resources

            return estimate_excitation_kmc_resources(spec, solver=solver, n_temperatures=n_temperatures)
        if (
            type(spec).__name__ in ("ProjectedMultipletResult", "SingleIonResult", "SingleIonSpec")
            or (
                isinstance(spec, tuple)
                and len(spec) == 2
                and type(spec[0]).__name__ in ("ProjectedMultipletResult", "SingleIonResult", "SingleIonSpec")
            )
            or (
                isinstance(spec, Mapping)
                and (
                    str(spec.get("family", "")).strip().lower()
                    in ("two_site_downfolding", "two_site_exchange", "pair_downfolding", "f8_downfolding")
                    or ("shell" in spec and "family" not in spec)
                )
            )
        ):
            from .downfolding import estimate_two_site_downfolding_resources

            return estimate_two_site_downfolding_resources(spec, method=solver)
        spec = SpinModelSpec.of(spec)
    analysis = analyze_model(spec)
    p = spec._remaining_modes()
    s_key = SOLVER_ALIASES.get(solver.strip().lower(), solver.strip().lower())
    if s_key == "auto":
        sel = select_solver(spec, "auto", allow_refusal_dict=True)
        if not sel.get("eligible", True):
            return {
                "solver": "auto",
                "eligible": False,
                "reason": str(sel.get("reason", "No eligible solver")),
                "num_spins": spec._remaining_modes(),
                "cpp_accelerated": HAS_CPP,
                "estimated_memory_mib": 0.0,
                "estimated_wall_time_s": 0.0,
            }
        s_key = str(sel["selected_solver"])

    elig = analysis["solver_eligibility"].get("camps" if s_key in ("camps_id", "camps_u1") else s_key, {"eligible": False, "reason": "Unknown solver"})
    est_mem_mib = 0.0
    est_time_s = 0.0
    if s_key == "stabilizer":
        est_mem_mib = max(0.05, (p * (2 * p + 1)) / (8.0 * 1024.0 * 1024.0))
        est_time_s = 0.01 + 1e-9 * (p ** 3)
    elif s_key == "free_majorana":
        est_mem_mib = max(0.05, (p * p * 8.0) / (1024.0 * 1024.0))
        est_time_s = 0.005 + 2e-9 * (p ** 3)
    elif s_key == "majorana_qmc":
        est_mem_mib = max(0.2, n_temperatures * (p * p * 4.0) / (1024.0 * 1024.0))
        scale = 0.03 if HAS_CPP else 0.75
        est_time_s = scale * n_temperatures * (n_sweeps / 100.0) * ((p / 64.0) ** 2.4)
    elif s_key == "aklt_exact":
        est_mem_mib = 0.05
        est_time_s = 0.002 + 5e-5 * p
    elif s_key == "lswt":
        est_mem_mib = max(0.1, (4.0 * p * p * 16.0 * 4.0) / (1024.0 * 1024.0))
        est_time_s = 0.015 + 1.0e-6 * ((2 * p) ** 3)
    elif s_key == "ed":
        if spec.is_bosonic:
            s_dim = _float_dimension(spec.to_boson_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 10.0) / (1024.0 * 1024.0))
            scale = 0.06 if HAS_CPP else 0.9
            est_time_s = 0.01 + scale * (s_dim / 65536.0)
        elif spec.is_spin1:
            chain = spec.to_spin1_model()
            s_dim = _float_dimension(chain.sector_dimension)
            halves = float(sum(chain.half_dimensions))  # all states of each half of the numbering are listed
            others = [chain.trinomial_sector_dim(p, m) for m in range(p)] if p <= 20 else []  # solved to compare the energies
            others = [dim for dim in others if dim <= 220_000]
            est_mem_mib = max(0.2, (max([s_dim, *others]) * 8.0 * 10.0 + halves * (125.0 if HAS_CPP else 250.0)) / (1024.0 * 1024.0))
            per_state, per_sector = (9.0e-6, 0.005) if HAS_CPP else (1.3e-4, 0.45)
            est_time_s = 0.01 + per_state * (s_dim + sum(others)) + per_sector * (1 + len(others)) + 1.0e-6 * halves
        elif spec.is_tj_lattice:
            s_dim = _float_dimension(spec.to_tj_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 10.0) / (1024.0 * 1024.0))
            scale = 0.12 if (HAS_CPP and HAS_TJ_CPP) else 1.1
            est_time_s = 0.01 + scale * (s_dim / 65536.0)
        elif spec.is_kondo_lattice:
            s_dim = _float_dimension(spec.to_kondo_lattice_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 12.0) / (1024.0 * 1024.0))
            scale = 0.08 if HAS_CPP else 1.2
            est_time_s = 0.015 + scale * (s_dim / 65536.0)
        elif spec.is_multilayer_hubbard:
            s_dim = _float_dimension(spec.to_multilayer_hubbard_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 12.0) / (1024.0 * 1024.0))
            scale = 0.08 if HAS_CPP else 0.45
            est_time_s = 0.015 + scale * (s_dim / 65536.0)
        elif spec.is_periodic_anderson:
            s_dim = _float_dimension(spec.to_periodic_anderson_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 14.0) / (1024.0 * 1024.0))
            scale = 0.09 if HAS_CPP else 1.3
            est_time_s = 0.015 + scale * (s_dim / 65536.0)
        elif spec.is_impurity:
            s_dim = _float_dimension(spec.to_impurity_model().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 12.0) / (1024.0 * 1024.0))
            scale = 0.08 if HAS_CPP else 1.1
            est_time_s = 0.015 + scale * (s_dim / 65536.0)
        elif spec.is_custom_fermion_lattice:
            s_dim = _float_dimension(spec.to_fermion_graph().sector_dimension)
            est_mem_mib = max(0.2, (s_dim * 8.0 * 12.0) / (1024.0 * 1024.0))
            est_time_s = 0.01 + 0.35 * (s_dim / 65536.0)
        elif spec.is_fermionic:
            s_dim = _float_dimension(spec.to_fermionic_model().sector_dimension)
            est_mem_mib = (s_dim * 16.0 * 14.0) / (1024.0 * 1024.0)
            est_time_s = 0.015 + 1.8 * (s_dim / 65536.0)
        else:
            dim_f = _float_dimension(1 << spec._remaining_modes())
            est_mem_mib = (dim_f * 16.0 * 12.0) / (1024.0 * 1024.0)
            scale = 0.25 if HAS_CPP else 2.2
            est_time_s = scale * (dim_f / 65536.0)
    elif s_key in ("camps", "camps_id", "camps_u1", "mps"):
        loc_d = spec.local_hilbert_dim
        m_terms = analysis["hamiltonian_summary"].get("num_pauli_terms") or (
            analysis["hamiltonian_summary"].get("mpo_max_bond_dim", 8) * loc_d
        )
        est_mem_mib = max(0.5, (p * m_terms * (chi_max ** 2) * 16.0 * 2.0) / (1024.0 * 1024.0))
        scale = 0.06 if (HAS_CPP and (spec.is_spin1 or spec.is_bosonic)) else (0.08 if HAS_CPP else 0.9)
        est_time_s = scale * (p / 12.0) * (n_sweeps / 8.0) * ((chi_max / 16.0) ** 2.6) * ((loc_d / 2.0) ** 1.2)

    return {
        "solver": s_key,
        "eligible": bool(elig["eligible"]),
        "reason": elig["reason"],
        "num_spins": spec._remaining_modes(),
        "cpp_accelerated": HAS_CPP,
        "estimated_memory_mib": round(est_mem_mib, 3),
        "estimated_wall_time_s": round(est_time_s, 3),
    }


def select_solver(
    spec: SpinModelSpec,
    requested_solver: str = "auto",
    *,
    temperature: float = 0.0,
    allow_refusal_dict: bool = False,
) -> Dict[str, Any]:
    """
    Selects the mathematically appropriate solver or enforces a hard guardrail refusal if
    `requested_solver` is inapplicable (e.g., QMC with a sign problem or ED above `P = 18`).
    """
    req_raw = requested_solver.strip().lower()
    if req_raw not in SOLVER_ALIASES:
        raise ValueError(f"Unknown solver {requested_solver!r}. Valid: {sorted(set(SOLVER_ALIASES.values()))}")
    req = SOLVER_ALIASES[req_raw]
    analysis = analyze_model(spec)
    elig_map = analysis["solver_eligibility"]
    t_val = float(temperature)

    def ranked_alternatives() -> List[str]:
        alts: List[str] = []
        if t_val > 0.0:
            if elig_map["majorana_qmc"]["eligible"]:
                alts.append("majorana_qmc")
            if elig_map["ed"]["eligible"]:
                alts.append("ed (at temperature=0.0)")
            if elig_map["camps"]["eligible"]:
                alts.append("camps (at temperature=0.0)")
            if elig_map["mps"]["eligible"] and not elig_map["camps"]["eligible"]:
                alts.append("mps (at temperature=0.0)")
            return alts
        for cand in ("stabilizer", "free_majorana", "aklt_exact", "ed", "camps", "mps"):
            if elig_map.get(cand, {}).get("eligible", False):
                alts.append(cand)
        return alts

    if spec.is_tj_lattice and spec._dm_acts():
        n_tj_dm = int(spec.to_tj_model().n_sites)
        if req in ("mps", "camps", "camps_id", "camps_u1"):
            refusal = {
                "eligible": False,
                "requested_solver": req,
                "reason": "Dzyaloshinskii-Moriya interaction Dm on tj_lattice is not supported by 1D MPS/DMRG; use solver='ed'.",
                "recommended_alternatives": ["ed"] if n_tj_dm <= 12 else [],
                "symmetries": analysis["symmetries"],
            }
            if allow_refusal_dict:
                return refusal
            raise SolverRefusalError(str(refusal["reason"]), refusal)
        if req in ("ed", "auto") and n_tj_dm > 12:
            refusal = {
                "eligible": False,
                "requested_solver": req,
                "reason": f"Exact Gutzwiller-projected t-J + DM diagonalization requires n_sites <= 12 (got {n_tj_dm}).",
                "recommended_alternatives": [],
                "symmetries": analysis["symmetries"],
            }
            if allow_refusal_dict:
                return refusal
            raise SolverRefusalError(str(refusal["reason"]), refusal)

    if req == "auto":
        if t_val > 0.0:
            if elig_map["majorana_qmc"]["eligible"]:
                return {"selected_solver": "majorana_qmc", "auto_selected": True, "reason": elig_map["majorana_qmc"]["reason"], "analysis": analysis}
            refusal = {
                "eligible": False,
                "requested_solver": "auto (T > 0)",
                "reason": (
                    f"Finite-temperature (T = {t_val}) sign-free Majorana QMC is inapplicable because "
                    f"max ||[H, W_p]||_HS = {analysis['symmetries']['max_flux_commutator_hs_norm']:.4e} != 0 "
                    "or boundary conditions break static Z_2 sector decoupling."
                ),
                "recommended_alternatives": ["Set temperature=0.0 and use 'ed' (P<=18) or 'camps' (P<=36) for T=0 ground-state/gap response"],
                "symmetries": analysis["symmetries"],
            }
            if allow_refusal_dict:
                return refusal
            raise SolverRefusalError(str(refusal["reason"]), refusal)

        if elig_map["stabilizer"]["eligible"]:
            chosen = "stabilizer"
        elif elig_map["free_majorana"]["eligible"] and spec.P > 18:
            chosen = "free_majorana"
        elif (
            elig_map["ed"]["eligible"]
            and not (spec.is_spin1 and spec._remaining_modes() > 12)
            and not (spec.is_bosonic and spec.to_boson_model().sector_dimension > (250_000 if HAS_CPP else 60_000))
            and not (spec.is_tj_lattice and spec.to_tj_model().sector_dimension > (1_500_000 if (HAS_CPP and HAS_TJ_CPP) else 120_000))
        ):
            chosen = "ed"
        elif elig_map["camps"]["eligible"]:
            chosen = "camps"
        elif elig_map["mps"]["eligible"]:
            chosen = "mps"
        elif elig_map["ed"]["eligible"]:
            chosen = "ed"
        elif elig_map["free_majorana"]["eligible"]:
            chosen = "free_majorana"
        else:
            refusal = {
                "eligible": False,
                "requested_solver": "auto",
                "reason": f"No exact or 1D/cylinder variational solver covers family={spec.family!r} at P={spec._remaining_modes()}, T={t_val}.",
                "recommended_alternatives": ranked_alternatives(),
                "symmetries": analysis["symmetries"],
            }
            if allow_refusal_dict:
                return refusal
            raise SolverRefusalError(str(refusal["reason"]), refusal)

        return {
            "eligible": True,
            "selected_solver": chosen,
            "auto_selected": True,
            "reason": elig_map[chosen]["reason"],
            "analysis": analysis,
        }

    check_key = "camps" if req in ("camps_id", "camps_u1") else req
    if t_val > 0.0 and check_key not in ("majorana_qmc", "lswt"):
        refusal = {
            "eligible": False,
            "requested_solver": req,
            "reason": f"Solver {req!r} is a zero-temperature (T = 0) ground-state solver, but temperature = {t_val} > 0 was requested.",
            "recommended_alternatives": ranked_alternatives() or ["Set temperature = 0.0 for ground-state calculations"],
            "symmetries": analysis["symmetries"],
        }
        if allow_refusal_dict:
            return refusal
        raise SolverRefusalError(str(refusal["reason"]), refusal)

    if req == "camps_u1" and spec.is_kondo_lattice:
        refusal = {
            "eligible": False,
            "requested_solver": req,
            "reason": (
                "Refused (hybrid fermion-spin bond structure): uniform 4-coset 'camps_u1' assumes pure fermionic charge qubits on every site, "
                "whereas 'kondo_lattice_1d' interleaves conduction fermions (3i, 3i+1) with localized spin-1/2 f-moments (3i+2). "
                "Use 'camps' (bond-selective (12, 4, 4) Z_2^F Hybrid Fermion-Spin CAMPS) or 'ed'."
            ),
            "recommended_alternatives": [a for a in ranked_alternatives() if a != "camps_u1"],
            "symmetries": analysis["symmetries"],
        }
        if allow_refusal_dict:
            return refusal
        raise SolverRefusalError(str(refusal["reason"]), refusal)

    if not elig_map[check_key]["eligible"]:
        alts = [a for a in ranked_alternatives() if a != check_key]
        refusal = {
            "eligible": False,
            "requested_solver": req,
            "reason": elig_map[check_key]["reason"],
            "recommended_alternatives": alts,
            "symmetries": analysis["symmetries"],
        }
        if allow_refusal_dict:
            return refusal
        raise SolverRefusalError(str(refusal["reason"]), refusal)

    return {
        "eligible": True,
        "selected_solver": req,
        "auto_selected": False,
        "reason": elig_map[check_key]["reason"],
        "analysis": analysis,
    }


def _clean_json_scalars(d: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    skip = {"warm_state", "psi0", "spin_corr", "spin_corr_conn", "flux_corr", "flux_corr_conn", "single_site_spin"}
    for k, v in d.items():
        if k in skip:
            continue
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            out[k] = None if (math.isnan(fv) or math.isinf(fv)) else round(fv, 10)
        elif isinstance(v, (int, np.integer, bool, str)) or v is None:
            out[k] = int(v) if isinstance(v, np.integer) and not isinstance(v, bool) else v
        elif isinstance(v, np.ndarray):
            if v.size <= 512:
                v_r = np.real(v) if np.iscomplexobj(v) else v
                arr = np.where(np.isfinite(v_r), np.round(v_r.astype(np.float64), 8), np.nan)
                out[k] = [None if math.isnan(float(x)) else float(x) for x in arr.reshape(-1)]
        elif isinstance(v, (list, tuple)):
            if len(v) <= 512 and all((x is None or isinstance(x, (int, float, np.number, str, bool))) for x in v):
                out[k] = [
                    (
                        None
                        if (x is None or (isinstance(x, (float, np.floating)) and not math.isfinite(float(x))))
                        else (round(float(x), 8) if isinstance(x, (float, np.floating)) else x)
                    )
                    for x in v
                ]
        elif isinstance(v, dict):
            out[k] = _clean_json_scalars(v)
    return out


def _remap_spin_half_site_observables(spec: SpinModelSpec, obs: Dict[str, Any]) -> None:
    """Remaps `local_sz` and `local_spins` (both nested `(n, 3)` and flat `3*n`) back to original site order."""
    is_spin_half_graph = not (
        spec.is_fermionic
        or spec.is_bosonic
        or spec.is_spin1
        or spec.is_tj_lattice
        or spec.is_impurity
        or spec.is_kondo_lattice
        or spec.is_periodic_anderson
        or spec.is_multilayer_hubbard
        or spec.is_custom_fermion_lattice
    )
    if not is_spin_half_graph:
        return

    def _remap_local_spins(raw_lsp: Any, n_in: int, n_out: int, pairs: Sequence[Tuple[int, int]]) -> Any:
        if raw_lsp is None:
            return None
        try:
            arr = np.asarray(raw_lsp, dtype=np.float64)
        except Exception:
            return raw_lsp
        if arr.ndim == 1 and arr.size == 3 * n_in:
            arr2 = arr.reshape(n_in, 3)
            was_flat = True
        elif arr.ndim == 2 and arr.shape == (n_in, 3):
            arr2 = arr
            was_flat = False
        else:
            return raw_lsp
        out = np.zeros((n_out, 3), dtype=np.float64)
        for i_in, i_out in pairs:
            out[int(i_out)] = arr2[int(i_in)]
        return out.ravel().tolist() if was_flat else out.tolist()

    if spec.is_custom_spin_lattice and spec.optimize_1d_ordering and not spec.vacancy_sites:
        sg_map = spec.to_spin_graph()
        m2o = list(getattr(sg_map, "mps_to_orig", ()))
        n_m = len(m2o)
        if n_m > 0:
            pairs = [(q_i, int(orig_i)) for q_i, orig_i in enumerate(m2o)]
            if isinstance(obs.get("local_sz"), (list, np.ndarray)) and len(obs["local_sz"]) == n_m:
                orig_lsz = [0.0] * n_m
                for q_i, orig_i in pairs:
                    orig_lsz[orig_i] = float(obs["local_sz"][q_i])
                obs["local_sz"] = orig_lsz
            if obs.get("local_spins") is not None:
                obs["local_spins"] = _remap_local_spins(obs["local_spins"], n_m, n_m, pairs)
    elif spec.vacancy_sites:
        p = int(spec.P)
        vac_set_l = set(spec.vacancy_sites)
        act_sites_l = [i for i in range(p) if i not in vac_set_l]
        n_act = len(act_sites_l)
        pairs = [(idx_a, orig_i) for idx_a, orig_i in enumerate(act_sites_l)]
        if isinstance(obs.get("local_sz"), (list, np.ndarray)) and len(obs["local_sz"]) == n_act:
            full_lsz = [0.0] * p
            for idx_a, orig_i in pairs:
                full_lsz[orig_i] = float(obs["local_sz"][idx_a])
            obs["local_sz"] = full_lsz
            obs["active_site_indices"] = act_sites_l
        if obs.get("local_spins") is not None:
            remapped_lsp = _remap_local_spins(obs["local_spins"], n_act, p, pairs)
            if remapped_lsp is not obs["local_spins"]:
                obs["local_spins"] = remapped_lsp
                obs["active_site_indices"] = act_sites_l


def run_experiment(
    spec: SpinModelSpec,
    *,
    solver: str = "auto",
    temperature: float = 0.0,
    temperatures: Sequence[float] | None = None,
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = True,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    allow_refusal_dict: bool = False,
    run_node: RunNode | None = None,
) -> Dict[str, Any]:
    """
    Executes a single spin-model experiment with automatic algebraic guardrail checks,
    publishes live Copy-on-Write STM `RunSnapshot` updates to `Root()["active"]`, and
    attaches a deterministic `ValidationCertificate` separating numerical accuracy,
    finite-size boundary caveats, and physical observables.
    """
    spec = SpinModelSpec.of(spec)
    with scoped_solver_run(
        action="run_experiment",
        family=spec.family,
        solver=solver,
        run_node=run_node,
    ) as (active_node, is_top):
        if is_top:
            active_node.update_python_payload(
                kind="single_point",
                status="running",
                phase=f"solving_{solver}",
                family=spec.family,
                solver=solver,
                completed_units=0,
                total_units=1,
            )
        res = _run_experiment_impl(
            spec,
            solver=solver,
            temperature=temperature,
            temperatures=temperatures,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            n_trials=n_trials,
            compute_gap=compute_gap,
            compute_magic=compute_magic,
            use_cpp=use_cpp,
            seed=seed,
            allow_refusal_dict=allow_refusal_dict,
        )
        if is_top:
            active_node.solver = str(res.get("solver", solver))
            obs = res.get("observables") or {}
            snap_now = active_node.take_snapshot()
            if snap_now.kind == "single_point" and isinstance(obs.get("sweep_energies"), (list, tuple)) and obs["sweep_energies"]:
                se = np.asarray(obs["sweep_energies"], dtype=np.float64) / max(1.0, float(spec._remaining_modes()))
                active_node.update_python_payload(
                    kind="variational_sweeps",
                    n_trials=n_trials,
                    trial=max(0, n_trials - 1),
                    n_sweeps=len(se),
                    sweep=len(se),
                    sweep_energies=se,
                    best_energy_per_spin=float(obs.get("energy_per_spin", np.min(se))),
                    max_bond_dim_used=int(obs.get("max_bond_dim_used", chi_max)),
                    completed_units=len(se),
                    total_units=len(se),
                )
            active_node.mark_completed(res)
        return res


def _run_experiment_impl(
    spec: SpinModelSpec,
    *,
    solver: str = "auto",
    temperature: float = 0.0,
    temperatures: Sequence[float] | None = None,
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = True,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    allow_refusal_dict: bool = False,
) -> Dict[str, Any]:
    if spec.family == "kitaev_honeycomb" and abs(float(spec.J)) > 1.0e-15:
        raise ValueError(
            "Heisenberg coupling J is not supported on 'kitaev_honeycomb'; "
            "use family='kitaev_heisenberg' or 'jkgamma_j3'."
        )
    if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
        raise ValueError(f"temperature must be finite and >= 0 (got {temperature!r}).")
    temps_arr: np.ndarray | None = None
    if temperatures is not None:
        temps_arr = np.asarray(list(temperatures), dtype=np.float64).reshape(-1)
        if temps_arr.size == 0 or not np.all(np.isfinite(temps_arr)) or np.any(temps_arr < 0.0):
            raise ValueError("temperatures must be a non-empty sequence of finite non-negative temperatures.")
        t_eff = float(np.max(temps_arr))
    else:
        t_eff = float(temperature)

    req_norm = SOLVER_ALIASES.get(solver.strip().lower(), solver.strip().lower())
    if req_norm == "majorana_qmc" and temps_arr is not None and np.any(temps_arr <= 0.0):
        raise ValueError("majorana_qmc requires strictly positive temperatures (T > 0).")

    ed_thermal_grid_ok = (
        temps_arr is not None
        and req_norm == "ed"
        and np.any(temps_arr > 0.0)
        and not (
            spec.is_bosonic
            or spec.is_spin1
            or spec.is_tj_lattice
            or spec.is_fermionic
            or spec.is_custom_fermion_lattice
            or spec.is_multilayer_hubbard
            or spec.is_impurity
            or spec.is_kondo_lattice
            or spec.is_periodic_anderson
        )
        and (spec.P - len(spec.vacancy_sites)) <= 12
    )
    sel = select_solver(
        spec,
        solver,
        temperature=(0.0 if ed_thermal_grid_ok else t_eff),
        allow_refusal_dict=allow_refusal_dict,
    )
    if not sel.get("eligible", True):
        return sel

    note_spins(spec._remaining_modes())
    chosen = str(sel["selected_solver"])
    analysis = sel["analysis"]
    if spec.is_bosonic:
        h_tab, p_tab, native = None, None, spec.to_boson_model()
    elif spec.is_spin1:
        h_tab, p_tab, native = None, None, spec.to_spin1_model()
    elif spec.is_tj_lattice:
        h_tab, p_tab, native = None, None, spec.to_tj_model()
    else:
        h_tab, p_tab, native = build_pauli_hamiltonian(spec)
    p = spec.P
    backend_used = "python_numpy"
    obs: Dict[str, Any] = {}
    cross_checks: Dict[str, Any] = {}

    if chosen == "aklt_exact":
        assert isinstance(native, Spin1HaldaneChain)
        if use_cpp and HAS_CPP and hasattr(_cpp, "Spin1HaldaneCpp"):
            backend_used = "cpp20_eigen_aklt_mps"
            eng_s1 = _cpp.Spin1HaldaneCpp(
                native.n_sites,
                native.periodic,
                native.J,
                native.beta_bq,
                native.D,
                native.hz,
                native.hx,
                native.sz_target,
            )
            obs = _clean_json_scalars(eng_s1.exact_aklt_observables())
        else:
            backend_used = "python_exact_aklt_mps"
            obs = _clean_json_scalars(native.exact_aklt_observables())

    elif chosen == "stabilizer":
        t0 = time.perf_counter()
        tc: KitaevToricCode = native
        tab00 = tc.ground_state_tableau(logical_basis="Z", sector=(0, 0))
        rng = np.random.default_rng(seed)
        c_mask = rng.integers(0, 2, size=tc.P, dtype=np.uint8)
        sample_bits = affine_flag_born_pin(tab00, c_mask=c_mask)
        closed_ok, winding = tc.verify_closed_loop_config(sample_bits)
        s_topo = tc.kitaev_preskill_topological_entropy(tab00) if (tc.lx >= 6 and tc.ly >= 6) else None
        n_cells = tc.lx * tc.ly
        e0 = -(float(spec.Je) + float(spec.Jm)) * n_cells
        obs = {
            "energy": e0,
            "energy_per_spin": e0 / p,
            "energy_variance": 0.0,
            "mean_flux": 1.0,
            "mean_star": 1.0,
            "topological_ground_state_degeneracy": 4,
            "topological_entropy_gamma": math.log(2.0),
            "born_pinned_closed_loop_verified": bool(closed_ok),
            "born_pinned_winding_sector": list(winding),
            "kitaev_preskill_s_topo_bits": s_topo,
            "magic_m2": 0.0,
            "elapsed_s": time.perf_counter() - t0,
        }

    elif chosen == "free_majorana":
        t0 = time.perf_counter()
        kx, ky, kz = spec.resolved_kitaev_couplings()
        if spec.family == "hyperhoneycomb_3d":
            hh: KitaevHyperhoneycomb3D = native
            gs_hh = hh.physical_ground_state()
            e0 = float(gs_hh["energy"])
            obs = {
                "energy": e0,
                "energy_per_spin": e0 / p,
                "energy_variance": 0.0,
                "min_positive_majorana_energy": gs_hh["min_positive_majorana_energy"],
                "mean_flux": gs_hh["mean_flux"],
                "sectors_searched": gs_hh["sectors_searched"],
                "parity_projected": True,
                "free_majorana_caveat": (
                    "Lowest state found by descent over the flux sectors of this small torus; the search is not exhaustive."
                    if hh.P <= 64
                    else "Only the flux-free sector (eight boundary twists) was searched; on a finite torus a sector with fluxes can be lower."
                ),
                "elapsed_s": time.perf_counter() - t0,
            }
        elif isinstance(native, FrustratedSpin2DModel) and native.u1_sz_conserved:
            backend_used = "python_bipartite_u1_sz_kronecker_lanczos"
            obs = _clean_json_scalars(native.exact_ground_ed_across_sectors(compute_gap=compute_gap, seed=seed))
            if native.family == "shastry_sutherland_2d" and abs(float(native.eff_field[2])) <= 1.0e-15:
                ss_chk = native.verify_shastry_sutherland_dimer_singlet_eigenstate()
                cross_checks["shastry_sutherland_dimer_singlet_energy_per_spin"] = round(
                    float(ss_chk["analytic_dimer_energy_per_spin"]), 12
                )
                cross_checks["shastry_sutherland_dimer_eigenstate_residual_norm"] = ss_chk.get(
                    "numerical_eigenstate_residual_norm"
                )
        elif isinstance(native, JKGammaJ3Honeycomb):
            gs_m = native.zero_field_majorana_ground_state()
            e0 = float(gs_m["energy"])
            obs = {
                "energy": e0,
                "energy_per_spin": e0 / p,
                "energy_variance": 0.0,
                "mean_flux": float(gs_m["mean_flux"]),
                "flux_sector": str(gs_m["sector"]),
                "sectors_searched": str(gs_m["sectors_searched"]),
                "parity_projected": bool(gs_m["parity_projected"]),
                "elapsed_s": time.perf_counter() - t0,
            }
            if spec.bc_x == "periodic" and spec.bc_y == "periodic":
                kh_m = KitaevHoneycombModel(spec.l1, spec.l2, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz, kappa=spec.kappa)
                obs["chern_number"] = int(kh_m.chern_number(nk=25))
                if gs_m["sectors_searched"] != "all_flux_and_homology":
                    obs["free_majorana_caveat"] = (
                        "Torus with l1 * l2 > 12: only the flux-free sector (four homology twists) was searched. "
                        "Lieb's theorem makes this the ground state in the thermodynamic limit, not on every finite torus."
                    )
        else:
            kh_m = KitaevHoneycombModel(spec.l1, spec.l2, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz, kappa=spec.kappa)
            torus_bc = spec.bc_x == "periodic" and spec.bc_y == "periodic"
            if torus_bc:
                # All flux + homology sectors (l1 * l2 <= 12) with the fermion-parity projection
                # (sgn Pf K(u), which reduces to sgn det M(u) at kappa = 0).
                gs_m = kh_m.physical_ground_state_energy()
            else:
                if abs(spec.kappa) > 1e-15:
                    raise ValueError(
                        "free_majorana with kappa != 0 is implemented only on the torus (bc_x = bc_y = periodic); use 'ed' or 'camps'."
                    )
                base_m = JKGammaJ3Honeycomb(
                    spec.l1, spec.l2, J=0.0, K=kx, Gamma=0.0, J3=0.0, bc_x=spec.bc_x, bc_y=spec.bc_y
                )
                gs_m = base_m.zero_field_majorana_ground_state({"x": kx, "y": ky, "z": kz})
            best_e = float(gs_m["energy"])
            obs = {
                "energy": best_e,
                "energy_per_spin": best_e / p,
                "energy_variance": 0.0,
                "mean_flux": float(gs_m["mean_flux"]),
                "flux_sector": str(gs_m["sector"]),
                "sectors_searched": str(gs_m["sectors_searched"]),
                "parity_projected": bool(gs_m["parity_projected"]),
                "chern_number": int(kh_m.chern_number(nk=25)),
                "elapsed_s": time.perf_counter() - t0,
            }
            if gs_m["sectors_searched"] != "all_flux_and_homology" and torus_bc:
                obs["free_majorana_caveat"] = (
                    "Torus with l1 * l2 > 12: only the flux-free sector (four homology twists) was searched. "
                    "Lieb's theorem makes this the ground state in the thermodynamic limit, not on every finite torus."
                )

    elif chosen == "majorana_qmc":
        t0 = time.perf_counter()
        if temps_arr is None and t_eff > 0.0:
            temps_arr = np.array([t_eff], dtype=np.float64)
        kx, ky, kz = spec.resolved_kitaev_couplings()
        k_scale = max(abs(kx), abs(ky), abs(kz), 1.0e-12)
        j_scale = max(0.25 * k_scale, abs(float(spec.kappa)), 1.0e-12)
        t_anchor_hi = 10.0 * j_scale
        req_indices: List[int] | None = None
        if temps_arr is not None:
            if np.any(temps_arr <= 0.0):
                raise ValueError("majorana_qmc requires strictly positive temperatures (T > 0).")
            req_list = [float(tv) for tv in temps_arr]
            if len(req_list) < 2:
                t0_req = req_list[0]
                t_top = max(t_anchor_hi, 1.5 * t0_req)
                t_grid = np.array([t0_req, t_top], dtype=np.float64)
                req_indices = [0]
            else:
                t_grid = np.asarray(req_list, dtype=np.float64)
        else:
            t_grid = np.geomspace(
                max(0.015 * j_scale, t_eff * 0.25 if t_eff > 0 else 0.02 * j_scale),
                max(t_anchor_hi, t_eff * 4.0 if t_eff > 0 else t_anchor_hi),
                16,
            )
        n_th = max(20, int(n_sweeps) // 3)
        n_ms = max(40, int(n_sweeps))
        if spec.family == "hyperhoneycomb_3d":
            if use_cpp and HAS_CPP and hasattr(_cpp, "KitaevHyperhoneycomb3DCpp"):
                backend_used = "cpp20_kamestm_wavefront"
                eng3 = _cpp.KitaevHyperhoneycomb3DCpp(spec.l1, spec.l2, spec.l3, -0.25 * kx, -0.25 * ky, -0.25 * kz)
                qres = eng3.thermodynamics_qmc_parallel(t_grid, n_therm=n_th, n_sweeps=n_ms, swap_interval=1, seed=seed)
            else:
                raise RuntimeError("3D hyperhoneycomb Majorana QMC requires the compiled equipoise_cpp C++20 backend (use_cpp=True).")
        else:
            if use_cpp and HAS_CPP and hasattr(_cpp, "KitaevHoneycombCpp") and abs(spec.kappa) < 1e-15:
                backend_used = "cpp20_kamestm_wavefront"
                eng2 = _cpp.KitaevHoneycombCpp(spec.l1, spec.l2, -0.25 * kx, -0.25 * ky, -0.25 * kz, 0.0)
                qres = eng2.thermodynamics_qmc_parallel(t_grid, n_therm=n_th, n_sweeps=n_ms, swap_interval=1, seed=seed)
            else:
                kh = KitaevHoneycombModel(spec.l1, spec.l2, jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz, kappa=spec.kappa)
                qres = kh.thermodynamics_majorana_qmc(t_grid, n_therm=n_th, n_sweeps=n_ms, rng=np.random.default_rng(seed))
        if req_indices is not None:
            n_full = int(len(t_grid))
            idx_arr = np.asarray(req_indices, dtype=np.int64)
            qres_sliced: Dict[str, Any] = {}
            for k_q, v_q in dict(qres).items():
                if k_q == "swap_acceptance_rate":
                    qres_sliced[k_q] = [] if len(req_indices) <= 1 else list(np.asarray(v_q).ravel())
                elif isinstance(v_q, (list, tuple, np.ndarray)) and np.ndim(v_q) == 1 and len(v_q) == n_full:
                    qres_sliced[k_q] = np.asarray(v_q)[idx_arr]
                else:
                    qres_sliced[k_q] = v_q
            qres = qres_sliced
        obs = _clean_json_scalars(qres)
        if "mean_flux" not in obs and "mean_flux_10" in obs:
            obs["mean_flux"] = obs["mean_flux_10"]
        obs["n_therm_sweeps"] = n_th
        obs["n_meas_sweeps"] = n_ms
        obs["elapsed_s"] = round(time.perf_counter() - t0, 6)

    elif chosen == "lswt":
        from .lswt import run_lswt_experiment

        backend_used = "python_colpa_paraunitary_lswt"
        if temps_arr is not None and temps_arr.size > 1:
            raise ValueError("lswt takes one temperature; call it once for each entry of temperatures.")
        raw_lswt = run_lswt_experiment(spec, temperature_K=t_eff, seed=seed)
        obs = _clean_json_scalars(raw_lswt)
        cross_checks["lswt_max_torque_norm_meV"] = obs.get("max_torque_norm_meV")
        cross_checks["lswt_max_paraunitary_residual"] = obs.get("max_paraunitary_residual")
        cross_checks["lswt_dynamically_stable"] = obs.get("dynamically_stable")
        cross_checks["lswt_one_over_s_order_valid"] = obs.get("one_over_s_order_valid")

    elif chosen == "ed":
        if ed_thermal_grid_ok and temps_arr is not None:
            assert h_tab is not None
            h_th = h_tab
            if spec.vacancy_sites and h_th.num_qubits == p:
                h_th, _, _ = _compact_pauli_table_vacancies(h_th, (), spec.vacancy_sites)
            backend_used = "python_exact_pauli_boltzmann_ed"
            obs = _clean_json_scalars(_exact_pauli_thermal_grid_ed(h_th, temps_arr))
        elif isinstance(native, BoseHubbardChain):
            if use_cpp and HAS_CPP and hasattr(_cpp, "BoseHubbardCpp"):
                backend_used = "cpp20_eigen_boson_sector_lanczos"
                eng_b = _cpp.BoseHubbardCpp(
                    native.n_sites,
                    native.periodic,
                    native.n_max,
                    native.n_bosons,
                    native.t,
                    native.U,
                    native.V,
                    native.mu,
                )
                obs = _clean_json_scalars(eng_b.exact_sector_ed(compute_gap=compute_gap, seed=seed))
            else:
                backend_used = "python_boson_sector_lanczos"
                obs = _clean_json_scalars(native.exact_sector_ed(compute_gap=compute_gap, seed=seed))
            if obs.get("luttinger_K_analytic") is not None:
                cross_checks["luttinger_K_analytic"] = obs["luttinger_K_analytic"]
                cross_checks["luttinger_K_abs_error"] = obs["luttinger_K_abs_error"]
            if abs(native.U) < 1e-12 and abs(native.V) < 1e-12 and native.n_max >= max(1, native.n_bosons):
                if native.periodic:  # lowest of the allowed momenta; for t < 0 on an odd ring this is not k = pi
                    eps0 = min(-2.0 * native.t * math.cos(2.0 * math.pi * k / native.n_sites) for k in range(native.n_sites)) - native.mu
                else:
                    eps0 = -2.0 * abs(native.t) * math.cos(math.pi / (native.n_sites + 1.0)) - native.mu
                e_bec_ps = (native.n_bosons * eps0) / float(p)
                cross_checks["ideal_bec_exact_energy_per_site"] = round(e_bec_ps, 12)
                cross_checks["abs_diff_vs_ideal_bec_per_site"] = abs(float(obs["energy_per_spin"]) - e_bec_ps)
        elif isinstance(native, Spin1HaldaneChain):
            if (
                use_cpp
                and HAS_CPP
                and hasattr(_cpp, "Spin1HaldaneCpp")
                and not native.vacancy_sites
                and abs(float(getattr(native, "hy", 0.0))) < 1e-14
                and native.sz_target is not None
            ):
                backend_used = "cpp20_eigen_spin1_sector_lanczos"
                eng_s1 = _cpp.Spin1HaldaneCpp(
                    native.n_sites,
                    native.periodic,
                    native.J,
                    native.beta_bq,
                    native.D,
                    native.hz,
                    native.hx,
                    native.sz_target,
                )
                obs = _clean_json_scalars(eng_s1.exact_sector_ed(compute_gap=compute_gap, seed=seed))
                if "block_s2_profile" not in obs:
                    py_s1 = _clean_json_scalars(native.exact_sector_ed(compute_gap=False, seed=seed))
                    for k_s2 in ("vacancy_sites", "local_s2_profile", "block_lengths", "block_s2_profile", "block_sz2_profile", "aklt_block_s2_asymptotic"):
                        if k_s2 in py_s1:
                            obs[k_s2] = py_s1[k_s2]
            else:
                backend_used = "python_spin1_sector_lanczos"
                obs = _clean_json_scalars(native.exact_sector_ed(compute_gap=compute_gap, seed=seed))
            if native.is_aklt_coupling:
                e_aklt_ps = -(2.0 / 3.0) * native.J * float(len(native.bonds())) / float(spec._remaining_modes())
                cross_checks["aklt_exact_energy_per_spin"] = round(e_aklt_ps, 12)
                cross_checks["abs_diff_vs_aklt_exact_per_spin"] = abs(float(obs["energy_per_spin"]) - e_aklt_ps)
        elif isinstance(native, KondoLatticeChain):
            raw_kl = native.exact_sector_ed(
                compute_gap=compute_gap,
                compute_charge_gap=compute_gap,
                use_cpp=use_cpp,
                seed=seed,
            )
            backend_used = (
                "cpp20_eigen_kondo_lattice_lanczos"
                if (use_cpp and HAS_CPP and hasattr(_cpp, "KondoLatticeCpp"))
                else "python_kondo_lattice_lanczos"
            )
            obs = _clean_json_scalars(raw_kl)
            cross_checks["f_local_moment_s2_exact"] = 0.75
            cross_checks["total_spin_s2"] = obs.get("total_spin_s2")
        elif isinstance(native, TJLatticeModel):
            if spec._dm_acts():
                raw_tj = _solve_tj_with_dm_exact_ed(spec, native, compute_gap=compute_gap)
            else:
                raw_tj = native.exact_sector_ed(
                    compute_gap=compute_gap,
                    compute_spin_gap=compute_gap,
                    compute_pairing=True,
                    seed=seed,
                    use_cpp=use_cpp,
                )
            backend_used = str(raw_tj.get("backend_used", "python_combinadic_tj_lanczos"))
            obs = _clean_json_scalars(raw_tj)
            cross_checks["double_occupancy_exact_zero"] = float(obs.get("double_occupancy_mean", 0.0))
            if obs.get("pair_spm_band_contrast_conn") is not None and obs.get("pair_interlayer_nonlocal_mean") is not None:
                cross_checks["dominant_pairing_regime"] = obs.get("dominant_pairing_regime")
        elif isinstance(native, MultilayerHubbardModel):
            raw_ml = native.exact_sector_ed(
                compute_gap=compute_gap,
                use_cpp=use_cpp,
                seed=seed,
            )
            backend_used = (
                "cpp20_eigen_multilayer_hubbard_lanczos"
                if (use_cpp and HAS_CPP and hasattr(_cpp, "MultilayerHubbardCpp"))
                else "python_multilayer_kronecker_lanczos"
            )
            obs = _clean_json_scalars(raw_ml)
            if obs.get("pair_spm_band_contrast_nonlocal_sum") is not None:
                cross_checks["spm_band_identity_error"] = abs(
                    float(obs["pair_spm_band_contrast_nonlocal_sum"])
                    - 2.0 * float(obs["pair_interlayer_nonlocal_sum"])
                )
            if native.n_layers >= 3:
                cross_checks["outer_layer_mirror_asymmetry"] = obs.get("outer_layer_mirror_asymmetry")
        elif isinstance(native, PeriodicAndersonChain):
            eta_kw = {"eta": float(spec.spectral_eta)} if spec.spectral_eta is not None else {}
            raw_pam = native.exact_sector_ed(
                compute_gap=compute_gap,
                compute_spectral=True,
                use_cpp=use_cpp,
                seed=seed,
                **eta_kw,
            )
            backend_used = (
                "cpp20_eigen_periodic_anderson_lanczos"
                if (use_cpp and HAS_CPP and hasattr(_cpp, "PeriodicAndersonCpp"))
                else "python_periodic_anderson_lanczos"
            )
            obs = _clean_json_scalars(raw_pam)
            if obs.get("spectral_sum_rule_c") is not None:
                cross_checks["spectral_sum_rule_c"] = obs["spectral_sum_rule_c"]
                cross_checks["spectral_sum_rule_f"] = obs["spectral_sum_rule_f"]
            if obs.get("free_fermion_spectral_max_error") is not None:
                cross_checks["free_fermion_spectral_max_error"] = obs["free_fermion_spectral_max_error"]
        elif isinstance(native, SingleImpurityAndersonChain):
            eta_kw = {"eta": float(spec.spectral_eta)} if spec.spectral_eta is not None else {}
            raw_imp = native.exact_sector_ed(
                compute_gap=compute_gap,
                compute_spectral=True,
                use_cpp=use_cpp,
                seed=seed,
                **eta_kw,
            )
            backend_used = (
                "cpp20_eigen_anderson_impurity_lanczos"
                if (use_cpp and HAS_CPP and hasattr(_cpp, "AndersonImpurityCpp"))
                else "python_anderson_impurity_lanczos"
            )
            obs = _clean_json_scalars(raw_imp)
            if obs.get("spectral_weight_sum") is not None:
                cross_checks["spectral_zeroth_moment_sum"] = obs["spectral_weight_sum"]
                cross_checks["spectral_first_moment_error"] = obs.get("spectral_first_moment_error")
            if obs.get("noninteracting_gf_max_error") is not None:
                cross_checks["noninteracting_gf_max_error"] = obs["noninteracting_gf_max_error"]
        elif spec.is_custom_fermion_lattice:
            raw_fg_ed = native.exact_sector_ed(compute_gap=compute_gap, seed=seed, use_cpp=use_cpp)
            backend_used = str(raw_fg_ed.get("backend", "python_blas_kronecker_fermion_graph_lanczos"))
            obs = _clean_json_scalars(raw_fg_ed)
        elif isinstance(native, FermionicLatticeModel):
            if (
                use_cpp
                and HAS_CPP
                and hasattr(_cpp, "FermionicCampsCpp")
                and (native.impurity_site is None or abs(native.V_imp) < 1e-15)
                and not native.vacancy_sites
            ):
                backend_used = "cpp20_eigen_sector_lanczos"
                eng_f = _cpp.FermionicCampsCpp(
                    native.family,
                    native.n_sites,
                    native.periodic_x,
                    native.t,
                    native.t_prime,
                    native.U,
                    native.V,
                    native.V_prime,
                    native.hz,
                    native.n_up if native.spinful else -1,
                    native.n_down if native.spinful else -1,
                    native.n_elec,
                    l1=native.lx,
                    l2=native.ly,
                    periodic_x=native.periodic_x,
                    periodic_y=native.periodic_y,
                    t_perp=native.t_perp,
                )
                obs = _clean_json_scalars(
                    eng_f.exact_sector_ed(compute_gap=compute_gap, compute_magic=compute_magic, seed=seed)
                )
                if (
                    abs(native.U) <= 1e-12
                    and abs(native.V) <= 1e-12
                    and abs(native.V_prime) <= 1e-12
                    and isinstance(obs.get("dominant_pairing_candidate"), str)
                ):
                    max_c_f = 0.0
                    for ck in ("pair_swave_conn", "pair_bond_singlet_conn", "pair_triplet_pwave_conn", "pair_rung_singlet_conn", "pair_leg_singlet_conn"):
                        arr_c = obs.get(ck)
                        if arr_c is not None and len(arr_c) > 0:
                            max_c_f = max(max_c_f, float(np.max(np.abs(np.asarray(arr_c, dtype=np.float64)))))
                    if max_c_f > 1e-6:
                        obs["dominant_pairing_candidate"] = (
                            "none_free_fermion_degenerate (non-interacting open-shell ground state; "
                            "connected pair correlations are non-zero in an individual degenerate eigenstate)"
                        )
                if native.family == "hubbard_1d" and "block_s2_profile" not in obs and native.sector_dimension <= 80_000:
                    py_f = _clean_json_scalars(native.exact_sector_ed(compute_gap=False, compute_magic=False, seed=seed))
                    for k_s2 in (
                        "local_density", "local_s2_profile", "spin_dot_corr", "block_lengths",
                        "block_s2_profile", "block_sz2_profile", "tll_luttinger_K_spin",
                        "tll_cft_sz2_slope_analytic", "tll_cft_sz2_slope_fitted", "tll_block_sz2_cft_curve",
                        "tll_cft_s2_slope_analytic", "tll_cft_s2_slope_fitted", "tll_block_s2_cft_curve",
                    ):
                        if k_s2 in py_f:
                            obs[k_s2] = py_f[k_s2]
            else:
                backend_used = "python_sector_lanczos"
                obs = _clean_json_scalars(
                    native.exact_sector_ed(compute_gap=compute_gap, compute_magic=compute_magic, seed=seed)
                )
        elif isinstance(native, FrustratedSpin2DModel) and native.u1_sz_conserved:
            backend_used = "python_bipartite_u1_sz_kronecker_lanczos"
            obs = _clean_json_scalars(native.exact_ground_ed_across_sectors(compute_gap=compute_gap, seed=seed))
            if native.family == "shastry_sutherland_2d" and abs(float(native.eff_field[2])) <= 1.0e-15:
                ss_chk = native.verify_shastry_sutherland_dimer_singlet_eigenstate()
                cross_checks["shastry_sutherland_dimer_singlet_energy_per_spin"] = round(
                    float(ss_chk["analytic_dimer_energy_per_spin"]), 12
                )
                cross_checks["shastry_sutherland_dimer_eigenstate_residual_norm"] = ss_chk.get(
                    "numerical_eigenstate_residual_norm"
                )
        elif isinstance(native, JKGammaJ3Honeycomb):
            _k_scale_jk = max(1.0, abs(native.Kx), abs(native.Ky), abs(native.Kz))
            _iso_k_jk = (
                abs(native.Kx - native.Ky) <= 1e-12 * _k_scale_jk
                and abs(native.Ky - native.Kz) <= 1e-12 * _k_scale_jk
            )
            if use_cpp and HAS_CPP and hasattr(_cpp, "JKGammaJ3CampsCpp") and _iso_k_jk:
                backend_used = "cpp20_eigen_lanczos"
                t0 = time.perf_counter()
                eng = _cpp.JKGammaJ3CampsCpp(
                    spec.l1, spec.l2, native.J, native.K, native.Gamma, native.J3,
                    np.asarray(spec.resolved_b_cubic(), dtype=np.float64),
                    spec.resolved_g_tensor(), spec.mu_b,
                    spec.bc_x == "periodic", spec.bc_y == "periodic",
                )
                raw = eng.exact_lanczos_ed(compute_gap=compute_gap, seed=seed)
                raw["elapsed_s"] = time.perf_counter() - t0
                if compute_magic and p <= 11:
                    py_ed = native.exact_lanczos_ed(compute_gap=False, compute_magic=True, seed=seed)
                    raw["magic_m2"] = py_ed["magic_m2"]
                obs = _clean_json_scalars(raw)
            else:
                t0 = time.perf_counter()
                raw = native.exact_lanczos_ed(compute_gap=compute_gap, compute_magic=(compute_magic and p <= 11), seed=seed)
                raw["elapsed_s"] = time.perf_counter() - t0
                obs = _clean_json_scalars(raw)
            if obs.get("converged") is None and obs.get("energy_variance") is not None and obs.get("energy") is not None:
                e0_k = float(obs["energy"])
                var_k = float(obs["energy_variance"])
                if math.isfinite(var_k):
                    res_k = math.sqrt(max(0.0, var_k))
                    gap_k = obs.get("gap")
                    e_sc_k = max(1.0e-12, abs(e0_k))
                    gap_ok_k = (
                        gap_k is None
                        or not math.isfinite(float(gap_k))
                        or float(gap_k) <= 1.0e-12
                        or res_k <= 0.1 * float(gap_k)
                    )
                    obs["converged"] = bool(var_k <= 1.0e-8 * e_sc_k * e_sc_k and gap_ok_k)
            if analysis["solver_eligibility"]["free_majorana"]["eligible"] and obs.get("energy_per_spin") is not None:
                e_maj = native.zero_field_majorana_ground_energy()
                cross_checks["free_majorana_energy_per_spin"] = round(e_maj / p, 12)
                cross_checks["abs_diff_vs_free_majorana_per_spin"] = abs(float(obs["energy_per_spin"]) - e_maj / p)
        else:
            jx_c = float(spec.J if spec.Jx is None else spec.Jx)
            jy_c = float(spec.J if spec.Jy is None else spec.Jy)
            jz_c = float(spec.J if spec.Jz is None else spec.Jz)
            b_vec_c = np.asarray(spec.resolved_b_cubic(), dtype=np.float64)
            eff_b_c = float(spec.mu_b) * (b_vec_c @ spec.resolved_g_tensor())
            eff_bx_c, eff_by_c, eff_bz_c = float(eff_b_c[0]), float(eff_b_c[1]), float(eff_b_c[2])
            is_u1_xxz = (
                spec.family == "heisenberg_xyz_chain"
                and spec.Dm == (0.0, 0.0, 0.0)
                and _spec_active_local_fields(spec) is None
                and abs(jx_c - jy_c) < 1e-14
                and abs(eff_bx_c) < 1e-14
                and abs(eff_by_c) < 1e-14
            )
            assert h_tab is not None and p_tab is not None
            h_ed, p_ed_tab = h_tab, p_tab
            if spec.vacancy_sites and h_ed.num_qubits == p:
                h_ed, _, _ = _compact_pauli_table_vacancies(h_ed, (), spec.vacancy_sites)
            if spec.vacancy_sites and p_ed_tab.num_qubits == p:
                p_ed_tab, _, _ = _compact_pauli_table_vacancies(p_ed_tab, (), spec.vacancy_sites)
            p_act = int(h_ed.num_qubits)

            if is_u1_xxz and p_act > 18:
                backend_used = "python_xxz_u1_sector_lanczos"
                if abs(jx_c) <= 1.0e-15:
                    t0_ising = time.perf_counter()
                    dim_is = 1 << p_act
                    states = np.arange(dim_is, dtype=np.uint32)
                    sz_mat = np.empty((p_act, dim_is), dtype=np.float64)
                    for q_i in range(p_act):
                        sz_mat[q_i] = 0.5 - ((states >> (p_act - 1 - q_i)) & 1).astype(np.float64)
                    e_diag = np.zeros(dim_is, dtype=np.float64)
                    act_set = [i for i in range(p) if i not in set(spec.vacancy_sites)]
                    act_map = {orig: idx for idx, orig in enumerate(act_set)}
                    n_bonds_c = p if (spec.bc_x == "periodic" and p > 2) else max(0, p - 1)
                    for b_i in range(n_bonds_c):
                        u_o, v_o = b_i, (b_i + 1) % p
                        if u_o in act_map and v_o in act_map and abs(jz_c) > 1.0e-15:
                            e_diag += jz_c * sz_mat[act_map[u_o]] * sz_mat[act_map[v_o]]
                    if abs(eff_bz_c) > 1.0e-15:
                        e_diag -= eff_bz_c * np.sum(sz_mat, axis=0)
                    i0 = int(np.argmin(e_diag))
                    e0_is = float(e_diag[i0])
                    if compute_gap and dim_is >= 2:
                        e_part = np.partition(e_diag, 1)
                        e0_is = float(e_part[0])
                        e1_is = float(e_part[1])
                        gap_is = max(0.0, e1_is - e0_is)
                    else:
                        e1_is = float("nan")
                        gap_is = float("nan")
                    loc_sz_is = sz_mat[:, i0].tolist()
                    mz_is = float(np.mean(loc_sz_is))
                    obs = _clean_json_scalars(
                        {
                            "energy": e0_is,
                            "energy_per_spin": e0_is / p_act,
                            "first_excited_energy": e1_is,
                            "gap": gap_is,
                            "energy_variance": 0.0,
                            "local_sz": loc_sz_is,
                            "mag_xyz": [0.0, 0.0, mz_is],
                            "magnetization_m_over_msat": 2.0 * mz_is,
                            "elapsed_s": time.perf_counter() - t0_ising,
                        }
                    )
                else:
                    sym_sz = abs(eff_bz_c) <= 1.0e-15
                    sz2_list = (
                        [s2 for s2 in range(p_act & 1, p_act + 1, 2)]
                        if sym_sz
                        else list(range(-p_act, p_act + 1, 2))
                    )
                    best_sec_obs: Dict[str, Any] | None = None
                    best_sec_e0 = float("inf")
                    all_levels: List[float] = []
                    for s2 in sz2_list:
                        xxz_s = SpinHalfXXZChain(
                            n_sites=p,
                            bc=spec.bc_x,
                            J=jx_c,
                            delta=jz_c / jx_c,
                            hz=eff_bz_c,
                            sz_twice_target=s2,
                            vacancy_sites=spec.vacancy_sites,
                        )
                        r_s = xxz_s.exact_sector_ed(compute_gap=compute_gap, seed=seed)
                        e0_s = float(r_s["energy"])
                        all_levels.append(e0_s)
                        if sym_sz and s2 > 0:
                            all_levels.append(e0_s)
                        if compute_gap and r_s.get("first_excited_energy") is not None:
                            e1_s = float(r_s["first_excited_energy"])
                            if math.isfinite(e1_s):
                                all_levels.append(e1_s)
                                if sym_sz and s2 > 0:
                                    all_levels.append(e1_s)
                        if best_sec_obs is None or e0_s < best_sec_e0:
                            best_sec_e0 = e0_s
                            best_sec_obs = _clean_json_scalars(r_s)
                    assert best_sec_obs is not None
                    all_levels.sort()
                    best_sec_obs["energy"] = all_levels[0]
                    best_sec_obs["energy_per_spin"] = all_levels[0] / p_act
                    if compute_gap and len(all_levels) >= 2:
                        best_sec_obs["first_excited_energy"] = all_levels[1]
                        best_sec_obs["gap"] = max(0.0, all_levels[1] - all_levels[0])
                    act_indices = [i for i in range(p) if i not in set(spec.vacancy_sites)]
                    raw_lsz = best_sec_obs.get("local_sz")
                    if isinstance(raw_lsz, list) and len(raw_lsz) == p:
                        act_lsz = [float(raw_lsz[i]) for i in act_indices]
                    elif isinstance(raw_lsz, list):
                        act_lsz = [float(x) for x in raw_lsz]
                    else:
                        act_lsz = []
                    if act_lsz:
                        mz_win = float(np.mean(act_lsz))
                        best_sec_obs["local_sz"] = act_lsz
                        best_sec_obs["mag_xyz"] = [0.0, 0.0, mz_win]
                        best_sec_obs["magnetization_m_over_msat"] = 2.0 * mz_win
                    obs = best_sec_obs
            else:
                obs = _clean_json_scalars(
                    _lanczos_ed_generic_pauli_table(
                        h_ed,
                        p_ed_tab,
                        compute_gap=compute_gap,
                        compute_magic=compute_magic,
                        seed=seed,
                    )
                )
                if is_u1_xxz and abs(jx_c) > 1e-15:
                    lsz_ed = obs.get("local_sz") or []
                    two_sz_gs = int(round(2.0 * float(np.sum(lsz_ed)))) if lsz_ed else (p_act & 1)
                    if ((p_act - abs(two_sz_gs)) & 1) != 0:
                        two_sz_gs += 1 if two_sz_gs <= 0 else -1
                    two_sz_gs = max(-p_act, min(p_act, two_sz_gs))
                    xxz = SpinHalfXXZChain(
                        n_sites=p,
                        bc=spec.bc_x,
                        J=jx_c,
                        delta=jz_c / jx_c,
                        hz=eff_bz_c,
                        sz_twice_target=two_sz_gs,
                        vacancy_sites=spec.vacancy_sites,
                    )
                    s2_ext = _clean_json_scalars(xxz.exact_sector_ed(compute_gap=False, seed=seed))
                    for k_s2 in (
                        "local_s2_profile", "distances", "spin_dot_corr",
                        "block_lengths", "block_s2_profile", "block_sz2_profile",
                        "tll_luttinger_K_spin", "tll_cft_sz2_slope_analytic", "tll_cft_sz2_slope_fitted",
                        "tll_block_sz2_cft_curve", "tll_cft_s2_slope_analytic", "tll_cft_s2_slope_fitted",
                        "tll_block_s2_cft_curve",
                    ):
                        if k_s2 in s2_ext:
                            obs[k_s2] = s2_ext[k_s2]

    elif chosen in ("camps", "camps_id", "camps_u1", "mps"):
        # The Python solvers have a start state for groups of sites that exchange no particles; the C++ solvers do not
        in_groups = _model_in_groups(spec) is not None
        if isinstance(native, BoseHubbardChain):
            if use_cpp and HAS_CPP and hasattr(_cpp, "BoseHubbardCpp") and not in_groups:
                backend_used = "cpp20_eigen_boson_fsa_mpo_dmrg"
                eng_b = _cpp.BoseHubbardCpp(
                    native.n_sites,
                    native.periodic,
                    native.n_max,
                    native.n_bosons,
                    native.t,
                    native.U,
                    native.V,
                    native.mu,
                )
                obs = _clean_json_scalars(
                    eng_b.run_mps(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_gap=compute_gap,
                        compute_variance=True,
                        seed=seed,
                    )
                )
            else:
                backend_used = "python_boson_fsa_mpo_dmrg"
                obs = _clean_json_scalars(
                    run_bose_hubbard_mps(
                        native,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_gap=compute_gap,
                        compute_variance=True,
                        seed=seed,
                    )
                )
            if obs.get("luttinger_K_analytic") is not None:
                cross_checks["luttinger_K_analytic"] = obs["luttinger_K_analytic"]
                cross_checks["luttinger_K_abs_error"] = obs["luttinger_K_abs_error"]
        elif isinstance(native, Spin1HaldaneChain):
            if (
                use_cpp
                and HAS_CPP
                and hasattr(_cpp, "Spin1HaldaneCpp")
                and not native.vacancy_sites
                and abs(float(getattr(native, "hy", 0.0))) < 1e-14
                and native.sz_target is not None
            ):
                backend_used = "cpp20_eigen_fsa_mpo_dmrg"
                eng_s1 = _cpp.Spin1HaldaneCpp(
                    native.n_sites,
                    native.periodic,
                    native.J,
                    native.beta_bq,
                    native.D,
                    native.hz,
                    native.hx,
                    native.sz_target,
                )
                obs = _clean_json_scalars(
                    eng_s1.run_mps(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_gap=compute_gap,
                        compute_variance=True,
                        seed=seed,
                    )
                )
            else:
                backend_used = "python_fsa_mpo_dmrg"
                obs = _clean_json_scalars(
                    run_spin1_mps(
                        native,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_gap=compute_gap,
                        compute_variance=True,
                        seed=seed,
                    )
                )
            if native.is_aklt_coupling:
                e_aklt_ps = -(2.0 / 3.0) * native.J * float(len(native.bonds())) / float(spec._remaining_modes())
                cross_checks["aklt_exact_energy_per_spin"] = round(e_aklt_ps, 12)
                cross_checks["abs_diff_vs_aklt_exact_per_spin"] = abs(float(obs["energy_per_spin"]) - e_aklt_ps)
        elif isinstance(native, KondoLatticeChain):
            kl_m = "mps" if chosen == "mps" else "camps"
            raw_kl_c = run_kondo_lattice_camps(
                native,
                method=kl_m,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=True,
                seed=seed,
                use_cpp=use_cpp,
            )
            backend_used = str(raw_kl_c.get("backend", f"python_hybrid_{kl_m}"))
            obs = _clean_json_scalars(raw_kl_c)
        elif isinstance(native, TJLatticeModel):
            raw_tj_m = native.run_dmrg(
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=True,
                compute_pairing=True,
                seed=seed,
                use_cpp=use_cpp,
            )
            backend_used = str(raw_tj_m.get("backend_used", "python_graded_fsa_tj_dmrg"))
            obs = _clean_json_scalars(raw_tj_m)
            cross_checks["double_occupancy_exact_zero"] = float(obs.get("double_occupancy_mean", 0.0))
        elif isinstance(native, MultilayerHubbardModel):
            ml_m = "mps" if chosen == "mps" else ("camps_u1" if chosen == "camps_u1" else "camps")
            raw_ml_c = run_multilayer_hubbard_camps(
                native,
                method=ml_m,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=True,
                seed=seed,
                use_cpp=use_cpp,
            )
            backend_used = str(raw_ml_c.get("backend", f"python_multilayer_{ml_m}"))
            obs = _clean_json_scalars(raw_ml_c)
        elif isinstance(native, PeriodicAndersonChain):
            pam_m = "mps" if chosen == "mps" else ("camps_u1" if chosen == "camps_u1" else "camps")
            raw_pam_c = run_periodic_anderson_camps(
                native,
                method=pam_m,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=True,
                seed=seed,
                use_cpp=use_cpp,
            )
            backend_used = str(raw_pam_c.get("backend", f"python_fermion_{pam_m}"))
            obs = _clean_json_scalars(raw_pam_c)
        elif isinstance(native, SingleImpurityAndersonChain):
            # at V_hyb = 0 both solvers go through the occupations of the impurity
            if use_cpp and HAS_CPP and hasattr(_cpp, "AndersonImpurityCpp") and len(native.charge_components()) <= 1 + (native.V_hyb == 0.0):
                cpp_mode = 0 if chosen == "mps" else (1 if chosen == "camps_u1" else 2)
                backend_used = (
                    "cpp20_eigen_impurity_dmrg"
                    if cpp_mode == 0
                    else ("cpp20_eigen_4coset_u1_impurity_camps" if cpp_mode == 1 else "cpp20_eigen_12coset_impurity_camps")
                )
                eng_imp = _cpp.AndersonImpurityCpp(
                    native.n_sites,
                    native.periodic_bath,
                    native.t,
                    native.V_hyb,
                    native.U,
                    native.eps_f,
                    native.U_bath,
                    native.mu_bath,
                    native.hz_imp,
                    native.n_up,
                    native.n_down,
                )
                obs = _clean_json_scalars(
                    eng_imp.run_camps(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_mode,
                        seed=seed,
                        n_trials=n_trials,
                        compute_variance=True,
                    )
                )
                if abs(float(native.hz)) > 1.0e-15 and obs.get("energy") is not None:
                    z_shift = -0.5 * float(native.hz) * float(native.n_up - native.n_down)
                    obs["energy"] = float(obs["energy"]) + z_shift
                    obs["energy_per_spin"] = float(obs["energy"]) / float(p)
                    if obs.get("energy_per_site") is not None:
                        obs["energy_per_site"] = float(obs["energy"]) / float(native.n_sites)
            else:
                imp_m = "mps" if chosen == "mps" else ("camps_u1" if chosen == "camps_u1" else "camps")
                backend_used = (
                    "python_impurity_dmrg"
                    if chosen == "mps"
                    else ("python_4coset_u1_impurity_camps" if chosen == "camps_u1" else "python_12coset_impurity_camps")
                )
                obs = _clean_json_scalars(
                    run_anderson_impurity_camps(
                        native,
                        method=imp_m,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_variance=True,
                        seed=seed,
                    )
                )
        elif spec.is_custom_fermion_lattice:
            fg_m = "mps" if chosen == "mps" else ("camps_u1" if chosen == "camps_u1" else "camps")
            raw_fg_c = native.run_camps(
                method=fg_m,
                chi_max=chi_max,
                n_sweeps=n_sweeps,
                n_trials=n_trials,
                compute_variance=True,
                compute_magic=compute_magic,
                seed=seed,
                use_cpp=use_cpp,
            )
            backend_used = str(
                raw_fg_c.get(
                    "backend",
                    "python_fermion_graph_dmrg"
                    if fg_m == "mps"
                    else ("python_4coset_u1_fermion_graph_camps" if fg_m == "camps_u1" else "python_12coset_fermion_graph_camps"),
                )
            )
            obs = _clean_json_scalars(raw_fg_c)
        elif isinstance(native, FermionicLatticeModel):
            if (
                use_cpp
                and HAS_CPP
                and hasattr(_cpp, "FermionicCampsCpp")
                and (native.impurity_site is None or abs(native.V_imp) < 1e-15)
                and not native.vacancy_sites
                and not in_groups
            ):
                cpp_mode = 0 if chosen == "mps" else (1 if chosen == "camps_u1" else 2)
                backend_used = (
                    "cpp20_eigen_fermionic_dmrg"
                    if cpp_mode == 0
                    else ("cpp20_eigen_4coset_u1_camps" if cpp_mode == 1 else "cpp20_eigen_12coset_fermionic_camps")
                )
                eng_f = _cpp.FermionicCampsCpp(
                    native.family,
                    native.n_sites,
                    native.periodic_x,
                    native.t,
                    native.t_prime,
                    native.U,
                    native.V,
                    native.V_prime,
                    native.hz,
                    native.n_up if native.spinful else -1,
                    native.n_down if native.spinful else -1,
                    native.n_elec,
                    l1=native.lx,
                    l2=native.ly,
                    periodic_x=native.periodic_x,
                    periodic_y=native.periodic_y,
                    t_perp=native.t_perp,
                )
                obs = _clean_json_scalars(
                    eng_f.run_camps(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_mode,
                        seed=seed,
                        n_trials=n_trials,
                        compute_variance=True,
                        compute_magic=compute_magic,
                    )
                )
            else:
                f_mode = (
                    "fermionic_mps"
                    if chosen == "mps"
                    else ("fermionic_camps_u1" if chosen == "camps_u1" else "fermionic_camps")
                )
                backend_used = (
                    "python_fermionic_dmrg"
                    if chosen == "mps"
                    else ("python_4coset_u1_camps" if chosen == "camps_u1" else "python_12coset_fermionic_camps")
                )
                obs = _clean_json_scalars(
                    run_fermionic_camps(
                        native,
                        chi_max=chi_max,
                        mode=f_mode,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        compute_variance=True,
                        compute_magic=compute_magic,
                        seed=seed,
                    )
                )
        elif isinstance(native, JKGammaJ3Honeycomb):
            _k_scale_jk = max(1.0, abs(native.Kx), abs(native.Ky), abs(native.Kz))
            _iso_k_jk = (
                abs(native.Kx - native.Ky) <= 1e-12 * _k_scale_jk
                and abs(native.Ky - native.Kz) <= 1e-12 * _k_scale_jk
            )
            if use_cpp and HAS_CPP and hasattr(_cpp, "JKGammaJ3CampsCpp") and _iso_k_jk:
                backend_used = "cpp20_eigen_camps"
                t0 = time.perf_counter()
                eng = _cpp.JKGammaJ3CampsCpp(
                    spec.l1, spec.l2, native.J, native.K, native.Gamma, native.J3,
                    np.asarray(spec.resolved_b_cubic(), dtype=np.float64),
                    spec.resolved_g_tensor(), spec.mu_b,
                    spec.bc_x == "periodic", spec.bc_y == "periodic",
                )
                if chosen == "mps":
                    raw = eng.run_camps(
                        chi_max=chi_max, n_sweeps=n_sweeps, mode=0, seed=seed, n_trials=n_trials,
                        compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                elif chosen == "camps_id":
                    raw = eng.run_camps(
                        chi_max=chi_max, n_sweeps=n_sweeps, mode=1, seed=seed, n_trials=n_trials,
                        compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                else:
                    # Dual-frame Rayleigh-Ritz selection (min energy across C_0 = C_flux and C_0 = I)
                    r_flx = eng.run_camps(
                        chi_max=chi_max, n_sweeps=n_sweeps, mode=2, seed=seed, n_trials=max(1, n_trials),
                        compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                    r_id = eng.run_camps(
                        chi_max=chi_max, n_sweeps=n_sweeps, mode=1, seed=seed + 7919, n_trials=max(1, n_trials),
                        compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                    raw = r_flx if float(r_flx["energy"]) <= float(r_id["energy"]) else r_id
                    other = r_id if raw is r_flx else r_flx
                    raw["dual_frame_selected"] = "C_flux" if raw is r_flx else "I"
                    if compute_gap and raw.get("first_excited_energy") is not None and other.get("first_excited_energy") is not None:
                        e0_r = float(raw["energy"])
                        e0_o = float(other["energy"])
                        e1_r = float(raw["first_excited_energy"])
                        e1_o = float(other["first_excited_energy"])
                        e_sc = max(1.0e-12, abs(e0_r))
                        if abs(e0_o - e0_r) <= 1e-4 * e_sc and e1_o < e1_r:
                            raw["first_excited_energy"] = e1_o
                            raw["gap"] = (e1_o - e0_r) if (e1_o - e0_r) < -1e-7 * e_sc else max(0.0, e1_o - e0_r)
                        elif (
                            e0_o > e0_r + 1e-6 * e_sc
                            and other.get("energy_variance") is not None
                            and math.isfinite(float(other["energy_variance"]))
                            and float(other["energy_variance"]) <= 1e-8 * e_sc * e_sc
                            and e0_o < e1_r
                        ):
                            raw["first_excited_energy"] = e0_o
                            raw["gap"] = max(0.0, e0_o - e0_r)
                if compute_gap and raw.get("gap") is not None:
                    e0_v = float(raw["energy"])
                    e_sc_v = max(1.0e-12, abs(e0_v))
                    gap_v = float(raw["gap"])
                    var_v_raw = raw.get("energy_variance")
                    raw["gap_is_upper_bound"] = bool(
                        var_v_raw is not None
                        and math.isfinite(float(var_v_raw))
                        and math.isfinite(gap_v)
                        and gap_v >= 0.0
                        and float(var_v_raw) <= 1.0e-4 * max(gap_v * gap_v, 1.0e-12 * e_sc_v * e_sc_v)
                    )
                    e1_v = raw.get("first_excited_energy")
                    if e1_v is not None and math.isfinite(float(e1_v)) and float(e1_v) < e0_v - 1e-7 * e_sc_v:
                        raw["gap"] = float(e1_v) - e0_v
                        raw["ground_state_missed"] = True
                raw["elapsed_s"] = time.perf_counter() - t0
                obs = _clean_json_scalars(raw)
            else:
                other_py: Dict[str, Any] | None = None
                if chosen == "mps":
                    raw = run_jkgamma_camps(
                        native, chi_max=chi_max, mode="mps", n_sweeps=n_sweeps, n_trials=n_trials,
                        seed=seed, compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                elif chosen == "camps_id":
                    raw = run_jkgamma_camps(
                        native, chi_max=chi_max, mode="camps_id", n_sweeps=n_sweeps, n_trials=n_trials,
                        seed=seed, compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                else:
                    r_flx = run_jkgamma_camps(
                        native, chi_max=chi_max, mode="camps_flux", n_sweeps=n_sweeps, n_trials=max(1, n_trials),
                        seed=seed, compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                    r_id = run_jkgamma_camps(
                        native, chi_max=chi_max, mode="camps_id", n_sweeps=n_sweeps, n_trials=max(1, n_trials),
                        seed=seed + 7919, compute_variance=True, compute_gap=compute_gap, compute_magic=compute_magic,
                    )
                    raw = r_flx if float(r_flx["energy"]) <= float(r_id["energy"]) else r_id
                    other_py = r_id if raw is r_flx else r_flx
                    raw["dual_frame_selected"] = "C_flux" if raw is r_flx else "I"
                if compute_gap:
                    e0_r = float(raw["energy"])
                    e_sc = max(1.0e-12, abs(e0_r))
                    cur_e1 = float(raw.get("first_excited_energy", float("inf")))
                    cur_ov = float(raw.get("excited_overlap", 1.0))
                    if not math.isfinite(cur_e1):
                        cur_e1 = float("inf")
                        cur_ov = 1.0
                    ws_py = raw.get("warm_state")
                    if isinstance(ws_py, tuple) and len(ws_py) == 2:
                        cur_e1, cur_ov = refine_excited_gap_with_pauli_probes(
                            native,
                            ws_py[0],
                            ws_py[1],
                            e0_r,
                            chi_max=chi_max,
                            n_sweeps=max(6, n_sweeps - 2),
                            lanczos_iter=24,
                            cur_best_e1=cur_e1,
                            cur_best_ov=cur_ov,
                        )
                    if other_py is not None:
                        e0_o = float(other_py["energy"])
                        e1_o = other_py.get("first_excited_energy")
                        if abs(e0_o - e0_r) <= 1e-4 * e_sc and e1_o is not None and math.isfinite(float(e1_o)) and float(e1_o) < cur_e1:
                            cur_e1 = float(e1_o)
                        elif (
                            e0_o > e0_r + 1e-6 * e_sc
                            and other_py.get("energy_variance") is not None
                            and math.isfinite(float(other_py["energy_variance"]))
                            and float(other_py["energy_variance"]) <= 1e-8 * e_sc * e_sc
                            and e0_o < cur_e1
                        ):
                            cur_e1 = e0_o
                            cur_ov = 0.0
                    if math.isfinite(cur_e1):
                        raw["first_excited_energy"] = cur_e1
                        raw["excited_overlap"] = cur_ov
                        raw_gap = cur_e1 - e0_r
                        gap_v_py = raw_gap if raw_gap < -1e-7 * e_sc else max(0.0, raw_gap)
                        raw["gap"] = gap_v_py
                        var_v_py = raw.get("energy_variance")
                        raw["gap_is_upper_bound"] = bool(
                            var_v_py is not None
                            and math.isfinite(float(var_v_py))
                            and math.isfinite(gap_v_py)
                            and gap_v_py >= 0.0
                            and float(var_v_py) <= 1.0e-4 * max(gap_v_py * gap_v_py, 1.0e-12 * e_sc * e_sc)
                        )
                        if raw_gap < -1e-7 * e_sc:
                            raw["ground_state_missed"] = True
                obs = _clean_json_scalars(raw)
            if compute_gap and analysis["solver_eligibility"]["free_majorana"]["eligible"] and obs.get("gap") is not None:
                if p <= 12:
                    try:
                        if use_cpp and HAS_CPP and hasattr(_cpp, "JKGammaHoneycombCpp"):
                            kx_g, ky_g, kz_g = spec.resolved_kitaev_couplings()
                            eng_g_ed = _cpp.JKGammaHoneycombCpp(
                                spec.l1, spec.l2, spec.J, kx_g, ky_g, kz_g, spec.Gamma, spec.J3,
                                np.asarray(spec.resolved_b_cubic(), dtype=np.float64),
                                spec.resolved_g_tensor(), spec.mu_b,
                                spec.bc_x == "periodic", spec.bc_y == "periodic",
                            )
                            ed_gap_ref = eng_g_ed.exact_lanczos_ed(compute_gap=True, seed=seed)
                        else:
                            ed_gap_ref = native.exact_lanczos_ed(compute_gap=True, compute_magic=False, seed=seed)
                        g_ed = float(ed_gap_ref["gap"])
                        if math.isfinite(g_ed) and g_ed < float(obs["gap"]):
                            obs["gap"] = max(0.0, g_ed)
                            if ed_gap_ref.get("first_excited_energy") is not None:
                                obs["first_excited_energy"] = float(ed_gap_ref["first_excited_energy"])
                    except Exception:
                        pass
                else:
                    warnings.warn(
                        "CAMPS excited-state gap on a Kitaev flux-conserving cluster (P > 12) may miss "
                        "degenerate Z_2 flux / topological sectors; verify with exact ED or Majorana spectrum.",
                        UserWarning,
                        stacklevel=2,
                    )
            if analysis["solver_eligibility"]["free_majorana"]["eligible"] and obs.get("energy_per_spin") is not None:
                e_maj = native.zero_field_majorana_ground_energy()
                cross_checks["free_majorana_energy_per_spin"] = round(e_maj / p, 12)
                cross_checks["abs_diff_vs_free_majorana_per_spin"] = abs(float(obs["energy_per_spin"]) - e_maj / p)
        else:
            t0 = time.perf_counter()
            assert h_tab is not None
            h_work = h_tab
            plaqs_work = list(native.plaquettes) if isinstance(native, GenericPauliSpinModel) else []
            # Compact active spins if vacancy_sites are present and h_work has not already been compacted.
            if spec.vacancy_sites and h_work.num_qubits == p:
                h_work, plaqs_work, _ = _compact_pauli_table_vacancies(h_work, plaqs_work, spec.vacancy_sites)
            p_eff = int(h_work.num_qubits)
            gen_mod = (
                native
                if (isinstance(native, GenericPauliSpinModel) and native.P == p_eff)
                else GenericPauliSpinModel(p_eff, h_work, plaqs_work, l1=p_eff, l2=1)
            )
            use_flx = (chosen == "camps") and (len(gen_mod.plaquettes) > 0)
            nt_eff = max(int(n_trials), 3 if p_eff <= 12 else 1)
            if use_cpp and HAS_CPP and hasattr(_cpp, "GenericSpinGraphCampsCpp") and p_eff <= 256:
                cpp_mode = 0 if chosen == "mps" else (1 if chosen == "camps_id" else 2)
                backend_used = "cpp20_eigen_spin_graph_dmrg" if cpp_mode == 0 else "cpp20_eigen_20coset_spin_graph_camps"
                p_tab_cpp = gen_mod.plaquette_pauli_table() if len(gen_mod.plaquettes) > 0 else None
                eng_g = _cpp.GenericSpinGraphCampsCpp(
                    p_eff,
                    h_work.x_bits,
                    h_work.z_bits,
                    h_work.signs,
                    h_work.weights,
                    0.0,
                    None if (p_tab_cpp is None or p_tab_cpp.num_terms == 0) else p_tab_cpp.x_bits,
                    None if (p_tab_cpp is None or p_tab_cpp.num_terms == 0) else p_tab_cpp.z_bits,
                    None if (p_tab_cpp is None or p_tab_cpp.num_terms == 0) else p_tab_cpp.signs,
                    None if (p_tab_cpp is None or p_tab_cpp.num_terms == 0) else p_tab_cpp.weights,
                )
                raw_g = dict(
                    eng_g.run_camps(
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_mode,
                        use_flux_init=use_flx,
                        seed=seed,
                        n_trials=nt_eff,
                        compute_variance=True,
                        compute_magic=compute_magic,
                    )
                )
                if len(gen_mod.plaquettes) == 0:
                    raw_g["mean_flux"] = float("nan")
                raw_g["elapsed_s"] = time.perf_counter() - t0
                obs = _clean_json_scalars(raw_g)
            else:
                base_m = "mps" if chosen == "mps" else "camps"
                best_s: CliffordAugmentedMPS | None = None
                best_r: Dict[str, Any] | None = None
                frame_choices = (True, False) if use_flx else (False,)
                for flx_flag in frame_choices:
                    s_base = seed if flx_flag else (seed + (7919 if use_flx else 0))
                    for tr in range(nt_eff):
                        slv = CliffordAugmentedMPS(
                            gen_mod,
                            chi_max=chi_max,
                            mode=base_m,
                            use_flux_init=flx_flag,
                            seed=s_base + 997 * tr,
                        )
                        rr = slv.run(n_sweeps=n_sweeps)
                        if best_r is None or float(rr["energy"]) < float(best_r["energy"]):
                            best_r = rr
                            best_s = slv
                assert best_s is not None and best_r is not None
                c0_sq, h2_tab = build_pauli_table_squared(h_work)
                h2_exp = c0_sq + float(np.sum(best_s.measure_pauli_table(h2_tab)))
                e0 = float(best_r["energy"])
                var_v = max(0.0, h2_exp - e0 * e0)
                m2_v = (
                    stabilizer_renyi_entropy_exact_statevector(best_s.to_statevector(), p_eff)
                    if (compute_magic and p_eff <= 10)
                    else (stabilizer_renyi_entropy_mps_markov(best_s.tensors, seed=seed + 3333) if compute_magic else float("nan"))
                )
                # Evaluate single-site spin expectations <S_q^alpha> = 0.5 * <sigma_q^alpha>
                single_terms = [(0.5, [(q_i, ax_c)]) for q_i in range(p_eff) for ax_c in ("x", "y", "z")]
                single_vals = best_s.measure_pauli_table(PauliSumTable.from_terms(p_eff, single_terms)).reshape(p_eff, 3)
                obs = _clean_json_scalars(
                    {
                        "energy": e0,
                        "energy_per_spin": e0 / p_eff,
                        "energy_variance": var_v,
                        "mx": float(np.mean(single_vals[:, 0])),
                        "my": float(np.mean(single_vals[:, 1])),
                        "mz": float(np.mean(single_vals[:, 2])),
                        "magnetization_m_over_msat": 2.0 * float(np.mean(single_vals[:, 2])),
                        "local_sz": single_vals[:, 2].tolist(),
                        "local_spins": single_vals.tolist(),
                        "num_qubits": int(p_eff),
                        "bond_entropies": [float(x) for x in best_r.get("mps_bond_entropies", ())],
                        "mps_bond_entropies": [float(x) for x in best_r.get("mps_bond_entropies", ())],
                        "half_cut_entropy": float(best_r["mps_half_cut_entropy"]),
                        "mps_half_cut_entropy": float(best_r["mps_half_cut_entropy"]),
                        "max_entropy": float(best_r["mps_max_entropy"]),
                        "mps_max_entropy": float(best_r["mps_max_entropy"]),
                        "mean_flux": float(best_r["mean_flux"]) if len(gen_mod.plaquettes) > 0 else float("nan"),
                        "num_clifford_gates": int(best_r["num_clifford_gates"]),
                        "disentangle_moves": int(best_r["disentangle_moves"]),
                        "max_bond_dim_used": int(best_r["max_bond_dim_used"]),
                        "effective_pauli_terms": int(best_r["effective_pauli_terms"]),
                        "effective_mean_pauli_weight": float(best_r["effective_mean_pauli_weight"]),
                        "effective_max_pauli_weight": int(best_r["effective_max_pauli_weight"]),
                        "effective_mean_pauli_span": float(best_r["effective_mean_pauli_span"]),
                        "effective_max_pauli_span": int(best_r["effective_max_pauli_span"]),
                        "magic_m2": m2_v,
                        "chi_max": chi_max,
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )

    if chosen == "ed" and temps_arr is not None and "temperatures" not in obs:
        obs["temperatures"] = [float(x) for x in temps_arr]
    if chosen == "ed":
        # Remove unused variational DMRG/CAMPS struct placeholder keys emitted by shared C++ result structs
        for _ed_drop in ("disentangle_moves", "num_clifford_gates", "sweep_energies", "max_bond_dim_used", "chi_max", "fermion_parity_error"):
            obs.pop(_ed_drop, None)
    elif chosen in ("camps", "camps_id", "camps_u1", "mps"):
        # Unify canonical entropy, chi_max, and convergence keys across C++20 and pure-Python MPS/CAMPS backends
        for _k_short, _k_mps in (
            ("max_entropy", "mps_max_entropy"),
            ("half_cut_entropy", "mps_half_cut_entropy"),
            ("bond_entropies", "mps_bond_entropies"),
        ):
            if _k_mps in obs and _k_short not in obs:
                obs[_k_short] = obs[_k_mps]
            elif _k_short in obs and _k_mps not in obs:
                obs[_k_mps] = obs[_k_short]
        obs.setdefault("chi_max", int(chi_max))
        if "converged" not in obs and obs.get("energy_variance") is not None and obs.get("energy") is not None:
            _ev_chk = float(obs["energy_variance"])
            _e0_chk = max(1.0, abs(float(obs["energy"])))
            if math.isfinite(_ev_chk):
                obs["converged"] = bool(_ev_chk <= 1.0e-6 * _e0_chk * _e0_chk)
    elif chosen == "majorana_qmc":
        if "replica_temperatures" not in obs and "temperatures" in obs:
            obs["replica_temperatures"] = list(obs["temperatures"])
        if "min_swap_rate" not in obs:
            _sw = [float(x) for x in (obs.get("swap_acceptance_rate") or []) if x is not None and math.isfinite(float(x))]
            obs["min_swap_rate"] = min(_sw) if _sw else None
    if isinstance(native, Spin1HaldaneChain) and chosen != "aklt_exact":
        native.compare_with_other_sectors(obs, seed=seed)
    if isinstance(native, Spin1HaldaneChain) and obs.get("local_sz") is not None:
        obs["magnetic_moment_total_muB"] = native.total_moment_muB(obs["local_sz"])

    # Remap local_sz / local_spins back to original site numbering for reordered graphs or vacancies (V16-93 / V18-16)
    _remap_spin_half_site_observables(spec, obs)
    var_val = obs.get("energy_variance")
    var_ps2 = (float(var_val) / spec._remaining_modes() ** 2) if (var_val is not None) else None
    elig_key = "camps" if chosen in ("camps_id", "camps_u1") else chosen
    if chosen == "ed":
        if spec.is_bosonic:
            conv_crit: Dict[str, Any] = {
                "method": "bipartite_u1_boson_sector_lanczos",
                "local_dim": spec.local_hilbert_dim,
                "n_max": spec.n_max,
                "tol": 1e-12,
                "max_iter": 180,
            }
        elif spec.is_spin1:
            conv_crit = {"method": "bipartite_u1_sector_lanczos_d3", "local_dim": 3, "tol": 1e-12, "max_iter": 180}
        elif spec.is_tj_lattice:
            conv_crit = {"method": "combinadic_gutzwiller_sector_lanczos_d3", "local_dim": 3, "tol": 1e-12, "max_iter": 200}
        else:
            conv_crit = {"method": "2-pass_rayleigh_ritz_lanczos", "tol": 1e-12, "max_iter": 220}
    elif chosen == "aklt_exact":
        conv_crit = {
            "method": "exact_aklt_vbs_mps_contraction",
            "local_dim": 3,
            "chi_exact": 4 if spec.bc_x == "periodic" else 2,
            "tol": 0.0,
        }
    elif chosen in ("camps", "camps_id", "camps_u1", "mps"):
        if spec.is_bosonic or spec.is_spin1 or spec.is_tj_lattice:
            conv_crit = {
                "method": "2-site_graded_fsa_mpo_dmrg" if spec.is_tj_lattice else "2-site_fsa_mpo_dmrg",
                "local_dim": spec.local_hilbert_dim,
                "chi_max": chi_max,
                "n_sweeps": n_sweeps,
                "n_trials": n_trials,
                "tol": 1e-10,
            }
        else:
            conv_crit = {"method": "2-site_dmrg_cl2_cosets" if chosen != "mps" else "2-site_dmrg", "chi_max": chi_max, "n_sweeps": n_sweeps, "n_trials": n_trials, "tol": 1e-9}
    elif chosen == "majorana_qmc":
        conv_crit = {
            "method": (
                "parallel_tempering_bkl_delayed_acceptance_majorana_qmc"
                if backend_used.startswith("cpp20")
                else "parallel_tempering_single_bond_metropolis_majorana_qmc"
            ),
            "n_therm_sweeps": obs.get("n_therm_sweeps"),
            "n_meas_sweeps": obs.get("n_meas_sweeps"),
            "n_temperature_replicas": len(obs.get("temperatures", [])),
            "jackknife_bins": min(10, int(obs.get("n_meas_sweeps") or 0)),
        }
    elif chosen == "lswt":
        conv_crit = {
            "method": "colpa_paraunitary_bogoliubov_lswt",
            "torque_tol_meV": 1.0e-7,
            "dynamically_stable": obs.get("dynamically_stable"),
            "one_over_s_order_valid": obs.get("one_over_s_order_valid"),
        }
    else:
        conv_crit = {"method": "exact_polynomial_reduction", "tol": 0.0}

    stat_err: Dict[str, Any] | None = None
    if chosen == "majorana_qmc":
        def _finite(key: str) -> List[float]:
            return [float(x) for x in (obs.get(key) or []) if x is not None and math.isfinite(float(x))]

        cv_errs = _finite("specific_heat_err")
        e_errs = _finite("energy_err")
        sw_rates = _finite("swap_acceptance_rate")
        acc_rates = _finite("acceptance_rate")
        stat_err = {
            "estimator": "binned_jackknife",
            "max_energy_err_per_spin": round(max(e_errs), 8) if e_errs else None,
            "max_specific_heat_err": round(max(cv_errs), 8) if cv_errs else None,
            "min_replica_swap_acceptance_rate": round(min(sw_rates), 6) if sw_rates else None,
            "min_single_flip_acceptance_rate": round(min(acc_rates), 6) if acc_rates else None,
        }
        sampling_warnings: List[str] = []
        if acc_rates and min(acc_rates) < 0.01:
            sampling_warnings.append(
                "Single-flip acceptance is below 1% at the lowest temperature(s): the chain may stay trapped in its initial flux sector, "
                "a bias the Jackknife errors do not show. Compare the low-T energy with `free_majorana` or `ed`, and add intermediate "
                "temperatures or sweeps."
            )
        if sw_rates and min(sw_rates) < 0.05:
            sampling_warnings.append(
                "Replica-exchange acceptance is below 5% for at least one adjacent temperature pair: the temperature grid is too sparse "
                "for parallel tempering to equilibrate the cold replicas."
            )
        stat_err["sampling_warnings"] = sampling_warnings

    sector_warning = _default_sz_sector_warning(spec)
    if sector_warning and not obs.get("ground_state_warning"):
        obs["ground_state_warning"] = sector_warning

    certificate: Dict[str, Any] = {
        "hermitian_verified": True,
        "hamiltonian_formula": spec.rendered_hamiltonian_formula(),
        "energy_units": analysis["conventions"]["energy_units"],
        "spin_convention": analysis["conventions"]["spin_operator"],
        "zeeman_convention": analysis["conventions"]["zeeman_term"],
        "solver_used": chosen,
        "backend_used": backend_used,
        "solver_eligibility_basis": {
            "mode": "registered_model_and_algebraic_symmetry",
            "reason": analysis["solver_eligibility"].get(elig_key, {}).get("reason", ""),
        },
        "convergence_criteria": conv_crit,
        "plaquette_flux_conserved": analysis["symmetries"]["plaquette_flux_conserved"],
        "max_flux_commutator_hs_norm": analysis["symmetries"]["max_flux_commutator_hs_norm"],
        "energy_variance_per_spin2": round(var_ps2, 12) if var_ps2 is not None else None,
        "statistical_error": stat_err,
        "eigenstate_quality": _classify_variational_eigenstate_quality(
            spec, chosen, obs, float(obs["energy_variance"]) if obs.get("energy_variance") is not None else None
        ),
        **_ground_state_certificate_entries(obs),
        "cross_checks": cross_checks,
        "finite_size_constraints": {
            "num_spins": spec._remaining_modes(),
            "local_hilbert_dim": spec.local_hilbert_dim,
            "dimensions": spec._resolved_dims(),
            "bc_x": spec.bc_x,
            "bc_y": spec.bc_y,
            "geometry_warnings": analysis["geometry_warnings"],
        },
        "geometry_warnings": analysis["geometry_warnings"],
        "execution_environment": {
            "seed": int(seed),
            "python_version": platform.python_version(),
            "numpy_version": str(np.__version__),
            "platform": platform.platform(),
            "cpp_accelerated": bool(backend_used.startswith("cpp20")),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "interpretation_guardrails": (
            [
                "In 1D at T = 0 with repulsive interactions (U > 0 or hard-core n_max = 1), quantum fluctuations (Pitaevskii-Stringari theorem) forbid true thermodynamic BEC: Penrose-Onsager f_cond = lambda_max(rho^(1)) / N_bosons diagnoses 1D quasi-condensation with algebraic <b_i^dag b_{i+r}> ~ r^{-1/(2 K_LL)} (f_cond ~ L^{-1/(2 K_LL)} in the Tomonaga-Luttinger superfluid vs exponential localization f_cond ~ 1/L in the Mott/CDW insulator, where `luttinger_K_est` is a finite-q_1 structure-factor estimator rather than a Luttinger parameter).",
                "At unit integer filling (n = 1), the 1D Superfluid-to-Mott transition is of Berezinskii-Kosterlitz-Thouless (BKT) type at K_c(n=1) = 2 ((U/t)_c ~ 3.37), where the canonical charge gap Delta_c = E_0(N+1) + E_0(N-1) - 2 E_0(N) opens exponentially slowly.",
            ]
            if spec.is_bosonic
            else (
                [
                    "Open-chain Spin-1 Haldane ground states exhibit 4-fold quasi-degeneracy from two fractionalized Spin-1/2 edge modes (Delta_edge ~ exp(-L/xi)); distinguish Delta_edge = |E_0(S^z=1) - E_0(S^z=0)| from the bulk Haldane gap Delta_Haldane = E_0(S^z=2) - min(E_0(0), E_0(1)).",
                    "Nonlocal den Nijs-Rommelse string order O_str^z(r) > 0 and 2-fold Schmidt entanglement-spectrum doublet degeneracy rely on preserving Z_2 x Z_2 dihedral pi-rotation / bond-inversion SPT symmetries.",
                ]
                if spec.is_spin1
                else (
                    [
                        "Continued-fraction Lanczos A_f(omega) on a finite uniform L_bath chain requires Lorentzian broadening eta >= pi*|t|/L_bath, resolving upper/lower Hubbard charge bands (~ +-U_f/2) and finite-cluster low-energy Kondo singlet spectral weight near omega = 0 rather than exponentially small thermodynamic T_K (which requires logarithmic NRG bath discretization).",
                        "Cumulative screening-cloud spin squared <S_cloud(R)^2> = <(S_f + sum_{r=1}^R s_r)^2> tracks real-space Kondo singlet compensation from <S_f^2> (~ 3/4 in the local-moment regime vs 3/8 at U_f = 0) down toward 0 on even-L singlet chains.",
                    ]
                    if spec.is_impurity
                    else (
                        [
                            "At half-filling (N_c = L), antiferromagnetic Kondo coupling J_K > 0 opens both a spin gap Delta_s and charge gap Delta_c > Delta_s (Kondo insulator), whereas inter-site AFM exchange J_H > 0 competes via the Doniach crossover (<s_c.S_f> vs <S_{f,i}.S_{f,i+1}>); weak-coupling gaps Delta_s ~ exp(-c*|t|/J_K) require finite-size scaling when comparable to ~ pi*|t|/L.",
                            "At partial conduction filling (N_c < L), strong J_K / |t| drives Tsunetsugu-Sigrist-Ueda kinetic ferromagnetism (<S_tot^2> = S_max(S_max + 1), S_max = |L - N_c|/2), whereas weak J_K / |t| or competing AFM J_H > 0 stabilizes a paramagnetic heavy-fermion Tomonaga-Luttinger metal.",
                        ]
                        if spec.is_kondo_lattice
                        else (
                            [
                                "In the half-filled symmetric Periodic Anderson Model (N_up = N_dn = L, eps_f = -U_f/2), continued-fraction spectral densities A_c(omega), A_f(omega) resolve the low-energy Kondo hybridization coherence gap around omega = 0 alongside +-U_f/2 Hubbard charge bands (broadened by eta >= pi*|t|/L; inspect `quasiparticle_pole_gap_c` for the unbroadened finite-cluster pole gap).",
                                "Schrieffer-Wolff mapping onto kondo_lattice_1d (J_K^SW = 8 V_hyb^2 / U_f at eps_f = -U_f/2) becomes quantitatively accurate as V_hyb / U_f -> 0 and f-orbital double occupancy d_f -> 0 (<S_f^2> = (3/4)(1 - 2 d_f) -> 3/4).",
                            ]
                            if spec.is_periodic_anderson
                            else (
                                [
                                    "All multilayer pair correlations subtract exact 4-point Wick contractions G_up*G_dn so free-electron hopping vanishes identically for closed-shell single-determinant ground states (open-shell degenerate eigenstates can show nonzero connected pair correlations), and non-local pairing metrics restrict to strictly site-disjoint 4-site bond pairs.",
                                    "On finite L_x x L_y x n_layers bilayers and trilayers, interlayer vertical-rung singlet enhancement with negative interband P_{BA}^{conn} < 0 (s_+- wave) vs intralayer parallel/perpendicular sign reversal (d_{x^2-y^2} wave) and trilayer outer/inner self-doping diagnose T = 0 short-range pairing competition rather than thermodynamic ODLRO without planar L_x x L_y scaling.",
                                ]
                                if spec.is_multilayer_hubbard or spec.is_tj_lattice
                                else (
                                    [
                                        "Connected pair correlations P_alpha^{conn}(r) subtract single-particle Wick products so free-electron kinetic hopping vanishes identically for closed-shell single-determinant ground states (open-shell degenerate eigenstates can show nonzero connected pair correlations).",
                                        "Finite-size enhancement of P^{conn}(r) diagnoses competing pairing symmetries (e.g. singlet s-wave vs triplet p-wave vs CDW/SDW), not thermodynamic off-diagonal long-range order (ODLRO) without finite-size scaling.",
                                    ]
                                    if spec.is_fermionic
                                    else [
                                        "Zero-temperature finite-cluster/cylinder results must not be equated directly with finite-temperature ordering transitions T_N(B) without thermal sampling.",
                                        "Short-range plaquette correlations <W_p W_{p'}> or finite-size gap softening inside an ordered phase do not by themselves prove deconfined fractionalized excitations.",
                                    ]
                                )
                            )
                        )
                    )
                )
            )
        ),
    }
    if spec.is_bosonic and spec.n_max >= 2:
        max_p_cut = obs.get("max_cutoff_occupancy_prob")
        if max_p_cut is not None and float(max_p_cut) > 0.02:
            certificate["fock_cutoff_warning"] = (
                f"Max Fock-cutoff boundary occupancy P(n_i = n_max = {spec.n_max}) = {float(max_p_cut):.4f} > 0.02: "
                "soft-core observables at weak U/t or high filling can show Fock truncation sensitivity; increase n_max "
                f"(e.g. n_max = {spec.n_max + 1}..{spec.n_max + 2}) to confirm convergence."
            )
    if chosen == "majorana_qmc" and "min_swap_rate" in obs and obs["min_swap_rate"] is not None:
        certificate["qmc_min_replica_swap_rate"] = obs["min_swap_rate"]
    if chosen == "ed":
        gap_val = obs.get("gap")
        intra_gap_val = obs.get("intra_sector_gap")
        eff_gaps = [abs(float(g)) for g in (gap_val, intra_gap_val) if g is not None and math.isfinite(float(g))]
        degenerate = None if not eff_gaps else bool(min(eff_gaps) < 1e-8)
        certificate["ground_state_degenerate"] = degenerate
        if degenerate:
            certificate["degeneracy_warning"] = (
                "The lowest two eigenvalues coincide (gap < 1e-8): the returned state is one vector of a degenerate manifold selected by "
                "the Lanczos start vector, so observables that are not fixed by the energy (<W_p>, entanglement entropies, structure "
                "factors, magic) are not unique."
            )

    return {
        "eligible": True,
        "spec": spec.to_dict(),
        "solver": chosen,
        "observables": obs,
        "certificate": certificate,
        "symmetries": analysis["symmetries"],
    }


def compare_solvers(
    spec: SpinModelSpec,
    *,
    solvers: Sequence[str] = ("ed", "camps", "mps"),
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = False,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    run_node: RunNode | None = None,
) -> Dict[str, Any]:
    """
    Runs multiple solvers on the exact same `SpinModelSpec`, publishes live intermediate
    comparison progress to `Root()["active"]`, and computes head-to-head energy error,
    `H^2` variance improvement, and half-cut entanglement reduction.
    """
    spec = SpinModelSpec.of(spec)
    solver_list = list(solvers)
    with scoped_solver_run(
        action="compare_solvers",
        family=spec.family,
        solver=",".join(solver_list),
        run_node=run_node,
    ) as (active_node, is_top):
        if is_top:
            active_node.update_python_payload(
                kind="solver_comparison",
                status="running",
                phase="initializing",
                completed_solvers=(),
                pending_solvers=tuple(solver_list),
                completed_units=0,
                total_units=len(solver_list),
            )
        res = _compare_solvers_impl(
            spec,
            solvers=solver_list,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            n_trials=n_trials,
            compute_gap=compute_gap,
            compute_magic=compute_magic,
            use_cpp=use_cpp,
            seed=seed,
            _progress_node=active_node if is_top else None,
        )
        if is_top:
            active_node.mark_completed(res)
        return res


def _compare_solvers_impl(
    spec: SpinModelSpec,
    *,
    solvers: Sequence[str] = ("ed", "camps", "mps"),
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = False,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    _progress_node: RunNode | None = None,
) -> Dict[str, Any]:
    analysis = analyze_model(spec)
    runs: Dict[str, Any] = {}
    done_summaries: List[Dict[str, Any]] = []
    solver_list = list(solvers)
    for idx_s, s_name in enumerate(solver_list):
        if _progress_node is not None:
            _progress_node.check_stopped()
            _progress_node.update_python_payload(
                phase=f"running_{s_name}",
                pending_solvers=tuple(solver_list[idx_s:]),
            )
        r_s = run_experiment(
            spec,
            solver=s_name,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            n_trials=n_trials,
            compute_gap=(compute_gap or s_name == "ed"),
            compute_magic=compute_magic,
            use_cpp=use_cpp,
            seed=seed,
            allow_refusal_dict=True,
        )
        runs[s_name] = r_s
        if _progress_node is not None:
            ob_s = r_s.get("observables") or {}
            done_summaries.append(
                {
                    "solver": s_name,
                    "eligible": bool(r_s.get("eligible", False)),
                    "energy_per_spin": ob_s.get("energy_per_spin"),
                    "elapsed_s": ob_s.get("elapsed_s"),
                }
            )
            _progress_node.update_python_payload(
                completed_solvers=tuple(done_summaries),
                pending_solvers=tuple(solver_list[idx_s + 1 :]),
                completed_units=idx_s + 1,
            )

    ref_e_ps: float | None = None
    for ref_key in ("ed", "aklt_exact", "bose_ed", "boson_ed", "spin1_ed", "fermionic_ed", "free_majorana", "stabilizer"):
        r = runs.get(ref_key)
        if r and r.get("eligible") and r.get("observables", {}).get("energy_per_spin") is not None:
            ref_e_ps = float(r["observables"]["energy_per_spin"])
            break

    comparison_metrics: Dict[str, Any] = {"reference_energy_per_spin": ref_e_ps, "per_solver": {}}
    for s_name, r in runs.items():
        if not r.get("eligible"):
            comparison_metrics["per_solver"][s_name] = {"eligible": False, "reason": r.get("reason")}
            continue
        ob = r["observables"]
        e_ps = float(ob["energy_per_spin"])
        s_ee = ob.get("half_cut_entropy", ob.get("mps_half_cut_entropy"))
        entry: Dict[str, Any] = {
            "eligible": True,
            "energy_per_spin": e_ps,
            "energy_per_site": ob.get("energy_per_site"),
            "energy_per_bond": ob.get("energy_per_bond"),
            "abs_energy_error_per_spin": abs(e_ps - ref_e_ps) if ref_e_ps is not None else None,
            "energy_variance": ob.get("energy_variance"),
            "half_cut_entropy": s_ee,
            "mean_flux": ob.get("mean_flux"),
            "gap": ob.get("gap"),
            "mott_charge_gap": ob.get("mott_charge_gap"),
            "condensate_fraction": ob.get("condensate_fraction"),
            "n_k0_fraction": ob.get("n_k0_fraction"),
            "luttinger_K_est": ob.get("luttinger_K_est"),
            "luttinger_K_analytic": ob.get("luttinger_K_analytic"),
            "onsite_number_variance": ob.get("onsite_number_variance"),
            "max_cutoff_occupancy_prob": ob.get("max_cutoff_occupancy_prob"),
            "staggered_density_bulk": ob.get("staggered_density_bulk"),
            "haldane_gap": ob.get("haldane_gap"),
            "edge_triplet_splitting": ob.get("edge_triplet_splitting"),
            "string_order_bulk": ob.get("string_order_bulk"),
            "staggered_zz_bulk": ob.get("staggered_zz_bulk"),
            "spt_entanglement_doublet_splitting": ob.get("spt_entanglement_doublet_splitting"),
            "aklt_exact_energy_abs_error": ob.get("aklt_exact_energy_abs_error"),
            "aklt_exact_mps_fidelity": ob.get("aklt_exact_mps_fidelity"),
            "phase_diagnosis": ob.get("phase_diagnosis"),
            "spin_gap": ob.get("spin_gap"),
            "magic_m2": ob.get("magic_m2"),
            "fermion_parity": ob.get("fermion_parity"),
            "particle_number_variance": ob.get("particle_number_variance"),
            "pair_swave_conn_nonlocal_sum": ob.get("pair_swave_conn_nonlocal_sum"),
            "pair_rung_singlet_conn_nonlocal_sum": ob.get("pair_rung_singlet_conn_nonlocal_sum"),
            "pair_rung_leg_cross_conn_sum": ob.get("pair_rung_leg_cross_conn_sum"),
            "d_wave_sign_reversal_verified": ob.get("d_wave_sign_reversal_verified"),
            "pair_triplet_pwave_conn_nonlocal_sum": ob.get("pair_triplet_pwave_conn_nonlocal_sum"),
            "pair_interlayer_nonlocal_sum": ob.get("pair_interlayer_nonlocal_sum"),
            "pair_interlayer_nonlocal_nn_mean": ob.get("pair_interlayer_nonlocal_nn_mean"),
            "pair_interband_BA_conn": ob.get("pair_interband_BA_conn"),
            "pair_intralayer_parallel_disjoint_mean": ob.get("pair_intralayer_parallel_disjoint_mean"),
            "pair_intralayer_perp_disjoint_mean": ob.get("pair_intralayer_perp_disjoint_mean"),
            "intralayer_d_wave_sign_reversal_verified": ob.get("intralayer_d_wave_sign_reversal_verified"),
            "s_pm_sign_reversal_verified": ob.get("s_pm_sign_reversal_verified"),
            "dominant_pairing_candidate": ob.get("dominant_pairing_candidate"),
            "impurity_s2": ob.get("impurity_s2"),
            "impurity_bath_singlet_sum": ob.get("impurity_bath_singlet_sum"),
            "impurity_entanglement_entropy": ob.get("impurity_entanglement_entropy"),
            "kondo_peak_A0": ob.get("kondo_peak_A0"),
            "regime_diagnosis": ob.get("regime_diagnosis"),
            "classical_energy_per_spin": ob.get("classical_energy_per_spin"),
            "zero_point_energy_per_spin": ob.get("zero_point_energy_per_spin"),
            "dynamically_stable": ob.get("dynamically_stable"),
            "esr_active_modes_GHz": ob.get("esr_active_modes_GHz"),
            "elapsed_s": ob.get("elapsed_s"),
        }
        comparison_metrics["per_solver"][s_name] = entry

    mps_m = comparison_metrics["per_solver"].get("mps") or comparison_metrics["per_solver"].get("fermionic_mps")
    camps_m = (
        comparison_metrics["per_solver"].get("camps")
        or comparison_metrics["per_solver"].get("fermionic_camps")
        or comparison_metrics["per_solver"].get("cagmps")
    )
    if mps_m and camps_m and mps_m.get("eligible") and camps_m.get("eligible"):
        s_mps = mps_m.get("half_cut_entropy")
        s_cmp = camps_m.get("half_cut_entropy")
        if s_mps and s_mps > 1e-12 and s_cmp is not None:
            comparison_metrics["camps_entanglement_reduction_pct"] = round(100.0 * (1.0 - float(s_cmp) / float(s_mps)), 2)
        e_err_mps = mps_m.get("abs_energy_error_per_spin")
        e_err_cmp = camps_m.get("abs_energy_error_per_spin")
        if e_err_mps is not None and e_err_cmp is not None and e_err_cmp > 1e-15:
            comparison_metrics["camps_energy_error_gain_x"] = round(float(e_err_mps) / float(e_err_cmp), 2)
        v_mps = mps_m.get("energy_variance")
        v_cmp = camps_m.get("energy_variance")
        if v_mps is not None and v_cmp is not None and v_cmp > 1e-15:
            comparison_metrics["camps_variance_gain_x"] = round(float(v_mps) / float(v_cmp), 2)

    return {
        "kind": "comparison",
        "spec": spec.to_dict(),
        "symmetries": analysis["symmetries"],
        "geometry_warnings": analysis["geometry_warnings"],
        "runs": runs,
        "comparison": comparison_metrics,
    }


def _model_in_groups(spec: SpinModelSpec) -> Any | None:
    """
    The model of `spec` if its sites fall into groups between which no particle can move (no hopping connects them), or for a spin-1 chain no S^z, else
    None. The sweeps of a matrix product state keep the distribution among the groups that the start state has.
    """
    if spec.is_spin1:
        chain = spec.to_spin1_model()
        return chain if chain.u1_sz_conserved and len(chain._pieces()) > 1 else None
    for is_family, build in (
        (spec.is_fermionic, spec.to_fermionic_model), (spec.is_bosonic, spec.to_boson_model), (spec.is_tj_lattice, spec.to_tj_model),
        (spec.is_impurity, spec.to_impurity_model), (spec.is_kondo_lattice, spec.to_kondo_lattice_model),
        (spec.is_periodic_anderson, spec.to_periodic_anderson_model), (spec.is_multilayer_hubbard, spec.to_multilayer_hubbard_model),
        (spec.is_custom_fermion_lattice, spec.to_fermion_graph),
    ):
        if is_family:
            model = build()
            return model if len(model.charge_components()) > 1 else None
    return None


def _sector_dimension(model: Any) -> int:
    if isinstance(model, Spin1HaldaneChain):
        return model.trinomial_sector_dim(model.n_sites - len(model.vacancy_sites), int(model.sz_target))
    return int(model.sector_dimension)


def _exact_energy_of_the_sector(model: Any) -> float:
    """Lowest energy of `model` with its numbers of particles (or its S^z), without the gap and other results of the exact solver."""
    options = [name for name in inspect.signature(model.exact_sector_ed).parameters if name.startswith("compute_")]
    return float(model.exact_sector_ed(**dict.fromkeys(options, False))["energy"])


def _classify_variational_eigenstate_quality(
    spec: SpinModelSpec,
    chosen_solver: str,
    observables: Mapping[str, Any],
    var_v: float | None,
) -> str:
    """Scale-invariant variational eigenstate quality label shared by `run_experiment` and `scan_parameter`."""
    if chosen_solver in ("stabilizer", "free_majorana", "aklt_exact", "ed"):
        if bool(observables.get("ground_state_missed", False)):
            return "wrong_sector_ground_state_missed"
        if observables.get("converged") is False:
            return "unconverged_lanczos (ED Lanczos did not reach residual tolerance; increase max_iter)"
        return "exact"
    if chosen_solver == "lswt":
        return "semiclassical_1_over_S_lswt"
    energy_val = observables.get("energy")
    if chosen_solver in ("mps", "camps", "camps_id", "camps_u1"):
        if energy_val is None or (isinstance(energy_val, (int, float)) and not math.isfinite(float(energy_val))):
            return "invalid_nonfinite_energy (variational solver produced non-finite energy)"
        if bool(observables.get("ground_state_missed", False)):
            if "lowest_sz_sector" in observables:  # found by comparing the sectors of S^z: see `ground_state_warning`
                return "wrong_sector_ground_state_missed"
            return "metastable_excited_eigenstate (excited-state search found a lower energy than primary variational state)"
        if observables.get("unchecked_sz_sectors") and observables.get("ground_state_warning"):
            return "unverified_global_ground_sector (some S^z sectors exceeded exact-check dimension limit)"
    if var_v is None:
        return "statistical_qmc"
    if not math.isfinite(float(var_v)):
        return "invalid_nonfinite_variance (variational solver produced non-finite H^2 variance)"

    # Post-run particle-number & S_z sector verification for penalized variational solvers (FK-10)
    if (
        spec.is_fermionic
        or spec.is_impurity
        or spec.is_periodic_anderson
        or spec.is_multilayer_hubbard
        or spec.is_kondo_lattice
    ):
        target_ne = observables.get("n_elec")
        if target_ne is None:
            if spec.n_elec is not None:
                target_ne = int(spec.n_elec)
            elif spec.n_up is not None and spec.n_down is not None:
                target_ne = int(spec.n_up) + int(spec.n_down)
        meas_ne = observables.get("n_elec_expectation", observables.get("measured_n_elec"))
        if target_ne is not None and meas_ne is not None and abs(float(meas_ne) - float(target_ne)) > 1e-2:
            return f"wrong_sector (measured N_elec={float(meas_ne):.3f} != requested {int(target_ne)})"
        target_nu = observables.get("n_up", spec.n_up)
        target_nd = observables.get("n_down", spec.n_down)
        meas_nu = observables.get("n_up_expectation")
        meas_nd = observables.get("n_down_expectation")
        if target_nu is not None and meas_nu is not None and abs(float(meas_nu) - float(target_nu)) > 1e-2:
            return f"wrong_sector (measured N_up={float(meas_nu):.3f} != requested {int(target_nu)})"
        if target_nd is not None and meas_nd is not None and abs(float(meas_nd) - float(target_nd)) > 1e-2:
            return f"wrong_sector (measured N_down={float(meas_nd):.3f} != requested {int(target_nd)})"
        if spec.is_kondo_lattice:
            target_tsz = observables.get("two_sz")
            meas_tsz = observables.get("measured_two_sz")
            if target_tsz is not None and meas_tsz is not None and abs(float(meas_tsz) - float(target_tsz)) > 1e-2:
                return f"wrong_sector (measured 2*S_z={float(meas_tsz):.3f} != requested {int(target_tsz)})"

    # SU(2) total-spin quantization audit: <S_tot^2> must match S(S+1) whenever S^2 is conserved (FK-16 / V16-4).
    # Note: a uniform Zeeman field hz along z commutes with S_tot^2, so only transverse fields or site/layer-dependent fields break S^2.
    if (
        (spec.is_kondo_lattice or spec.is_periodic_anderson or spec.is_multilayer_hubbard or spec.is_impurity)
        and observables.get("total_spin_s2") is not None
    ):
        bx, by, _bz = spec.resolved_b_cubic()
        lf_spec = getattr(spec, "layer_fields", None) or (
            spec.metadata.get("layer_fields") if isinstance(spec.metadata, Mapping) else None
        )
        has_lf = bool(lf_spec and any(abs(float(v)) > 1e-14 for v in lf_spec))
        has_hz_imp = bool(spec.is_impurity and abs(float(spec.hz_imp)) > 1e-14)
        if abs(bx) < 1e-14 and abs(by) < 1e-14 and not has_lf and not has_hz_imp:
            s2_val = float(observables["total_spin_s2"])
            s_cont = math.sqrt(max(0.0, s2_val) + 0.25) - 0.5
            n_e_obs = observables.get("n_elec_expectation")
            n_e_int: int | None = None
            if isinstance(n_e_obs, (int, float)) and abs(float(n_e_obs) - round(float(n_e_obs))) < 0.05:
                n_e_int = int(round(float(n_e_obs)))
            elif spec.n_elec is not None:
                n_e_int = int(spec.n_elec)
            elif spec.n_up is not None and spec.n_down is not None:
                n_e_int = int(spec.n_up) + int(spec.n_down)
            if spec.is_kondo_lattice and n_e_int is not None:
                # Total spin includes L local spin-1/2 moments in addition to conduction electrons.
                n_spins_tot = n_e_int + int(spec.resolved_n_sites())
            else:
                n_spins_tot = n_e_int
            if n_spins_tot is not None:
                if (n_spins_tot & 1) == 0:
                    s_near = float(max(0, int(round(s_cont))))
                else:
                    s_near = float(max(0, int(round(s_cont - 0.5)))) + 0.5
            else:
                s_near = round(2.0 * s_cont) / 2.0
            s2_quant = s_near * (s_near + 1.0)
            if abs(s2_val - s2_quant) > 0.05:
                return (
                    f"unconverged_spin_symmetry (total_spin_s2={s2_val:.3f} deviates from "
                    f"S(S+1)={s2_quant:.3f}; increase chi_max / n_sweeps)"
                )

    # Scale-invariant relative variance: sigma_H^2 / E_scale^2, strictly homogeneous of degree 0
    # under multiplying all couplings by any positive constant.
    e_ref = abs(float(energy_val)) if isinstance(energy_val, (int, float)) else 0.0
    if e_ref <= 1.0e-12:
        try:
            h_tab, _, _ = build_pauli_hamiltonian(spec)
            h_scale_sq = float(np.sum(h_tab.weights ** 2))
        except Exception:
            h_scale_sq = float(spec.P * spec.P)
    else:
        h_scale_sq = e_ref * e_ref
    rel_var = float(var_v) / max(1.0e-30, h_scale_sq)
    # Guard against exact excited eigenstates (e.g., product/dimer-singlet/flux-sector states with sigma_H^2 ~ 0)
    # that are NOT the global ground state, without relying on hardcoded family/coupling heuristics.
    if (
        rel_var < 1.0e-4
        and isinstance(energy_val, (int, float))
        and chosen_solver in ("mps", "camps", "camps_id", "camps_u1")
    ):
        if spec.is_frustrated_2d_spin or spec.is_custom_spin_lattice:
            try:
                fm2_chk = spec.to_frustrated_2d_model()
                if fm2_chk.u1_sz_conserved and fm2_chk.P <= 18:
                    ed_chk = fm2_chk.exact_ground_ed_across_sectors(compute_gap=False, seed=42)
                    e_exact = float(ed_chk["energy"])
                    if float(energy_val) > e_exact + 1.0e-4 * max(1.0e-12, abs(e_exact)):
                        return (
                            f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                            f"E={float(energy_val):.6f} > exact E0={e_exact:.6f}; trapped on excited eigenstate branch)"
                        )
                elif (fm2_chk.P - len(spec.vacancy_sites)) <= 12:
                    h_chk, p_chk, _ = build_pauli_hamiltonian(spec)
                    if spec.vacancy_sites and h_chk.num_qubits == spec.P:
                        h_chk, _, _ = _compact_pauli_table_vacancies(h_chk, (), spec.vacancy_sites)
                    if spec.vacancy_sites and p_chk.num_qubits == spec.P:
                        p_chk, _, _ = _compact_pauli_table_vacancies(p_chk, (), spec.vacancy_sites)
                    ed_chk = _lanczos_ed_generic_pauli_table(h_chk, p_chk, compute_gap=False, seed=42)
                    e_exact = float(ed_chk["energy"])
                    if float(energy_val) > e_exact + 1.0e-4 * max(1.0e-12, abs(e_exact)):
                        return (
                            f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                            f"E={float(energy_val):.6f} > exact E0={e_exact:.6f}; trapped on excited eigenstate branch)"
                        )
                elif not fm2_chk.u1_sz_conserved:
                    return (
                        f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; "
                        f"non-U(1) cluster exceeds P=12 automatic ED check; verify against higher chi_max / alternative seeds)"
                    )
                elif rel_var < 1.0e-7 and fm2_chk.P > 18:
                    return (
                        f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; "
                        f"verify against higher chi_max / alternative seeds to rule out trapped eigenstate branches)"
                    )
            except Exception:
                if (spec.P - len(spec.vacancy_sites)) > 12:
                    return (
                        f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; "
                        f"could not verify global ground state via ED on non-U(1) cluster)"
                    )
        elif spec.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
            pure_kitaev = (
                not spec.vacancy_sites
                and abs(float(spec.J)) < 1.0e-14
                and abs(float(spec.Gamma)) < 1.0e-14
                and abs(float(spec.J3)) < 1.0e-14
                and all(abs(float(b)) < 1.0e-14 for b in spec.resolved_b_cubic())
                and _spec_active_local_fields(spec) is None
            )
            e_maj: float | None = None
            if pure_kitaev:
                try:
                    kx_m, ky_m, kz_m = spec.resolved_kitaev_couplings()
                    if spec.bc_x == "periodic" and spec.bc_y == "periodic":
                        kh_chk = KitaevHoneycombModel(
                            spec.l1,
                            spec.l2,
                            jx=-0.25 * kx_m,
                            jy=-0.25 * ky_m,
                            jz=-0.25 * kz_m,
                            kappa=spec.kappa,
                        )
                        e_maj = float(kh_chk.physical_ground_state_energy()["energy"])
                    elif (
                        abs(kx_m - ky_m) < 1.0e-12
                        and abs(kx_m - kz_m) < 1.0e-12
                        and abs(float(spec.kappa)) < 1.0e-15
                    ):
                        jk_m = JKGammaJ3Honeycomb(
                            l1=spec.l1,
                            l2=spec.l2,
                            J=0.0,
                            K=kx_m,
                            Gamma=0.0,
                            J3=0.0,
                            bc_x=spec.bc_x,
                            bc_y=spec.bc_y,
                        )
                        e_maj = float(jk_m.zero_field_majorana_ground_energy())
                except Exception:
                    e_maj = None
            if e_maj is not None:
                if float(energy_val) > e_maj + 1.0e-4 * max(1.0e-12, abs(e_maj)):
                    return (
                        f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                        f"E={float(energy_val):.6f} > exact Majorana E0={e_maj:.6f}; trapped in excited Z_2 flux sector)"
                    )
            elif (spec.P - len(spec.vacancy_sites)) <= 12:
                try:
                    h_chk, p_chk, _ = build_pauli_hamiltonian(spec)
                    if spec.vacancy_sites and h_chk.num_qubits == spec.P:
                        h_chk, _, _ = _compact_pauli_table_vacancies(h_chk, (), spec.vacancy_sites)
                    if spec.vacancy_sites and p_chk.num_qubits == spec.P:
                        p_chk, _, _ = _compact_pauli_table_vacancies(p_chk, (), spec.vacancy_sites)
                    ed_chk = _lanczos_ed_generic_pauli_table(h_chk, p_chk, compute_gap=False, seed=42)
                    e_exact = float(ed_chk["energy"])
                    if float(energy_val) > e_exact + 1.0e-4 * max(1.0e-12, abs(e_exact)):
                        return (
                            f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                            f"E={float(energy_val):.6f} > exact E0={e_exact:.6f}; trapped on excited eigenstate branch)"
                        )
                except Exception:
                    return (
                        f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; "
                        f"could not verify global ground state on Kitaev cluster)"
                    )
            else:
                return (
                    f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; "
                    f"no exact Majorana/ED reference available for P={spec.P - len(spec.vacancy_sites)} Kitaev cluster; "
                    f"verify against higher chi_max / alternative seeds to rule out trapped flux sectors)"
                )
        elif (model := _model_in_groups(spec)) is not None:
            # Nothing moves between the groups: the run may have ended in the lowest state of another distribution, with zero variance as well
            unverified = (
                f"eigenstate_unverified_global_ground (sigma_H^2 / E^2 = {rel_var:.2e}; no {'S^z' if spec.is_spin1 else 'particle'} can move between "
                f"the separate groups of sites, and the lowest state of another distribution among them has zero variance, too)"
            )
            if _sector_dimension(model) > 50_000:
                return unverified
            try:
                e_exact = _exact_energy_of_the_sector(model)
            except Exception:
                return unverified
            if float(energy_val) > e_exact + 1.0e-4 * max(1.0e-12, abs(e_exact)):
                return (
                    f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                    f"E={float(energy_val):.6f} > exact E0={e_exact:.6f}; another distribution among the separate groups of sites is lower)"
                )
        elif (
            not (
                spec.is_fermionic
                or spec.is_bosonic
                or spec.is_spin1
                or spec.is_tj_lattice
                or spec.is_impurity
                or spec.is_kondo_lattice
                or spec.is_periodic_anderson
                or spec.is_multilayer_hubbard
            )
            and (spec.P - len(spec.vacancy_sites)) <= 12
        ):
            try:
                if spec.is_custom_fermion_lattice:  # with its number of electrons: the lowest level of all numbers of them says nothing about the run
                    e_exact = _exact_energy_of_the_sector(spec.to_fermion_graph())
                else:
                    h_chk, p_chk, _ = build_pauli_hamiltonian(spec)
                    if spec.vacancy_sites and h_chk.num_qubits == spec.P:
                        h_chk, _, _ = _compact_pauli_table_vacancies(h_chk, (), spec.vacancy_sites)
                    if spec.vacancy_sites and p_chk.num_qubits == spec.P:
                        p_chk, _, _ = _compact_pauli_table_vacancies(p_chk, (), spec.vacancy_sites)
                    e_exact = float(_lanczos_ed_generic_pauli_table(h_chk, p_chk, compute_gap=False, seed=42)["energy"])
                if float(energy_val) > e_exact + 1.0e-4 * max(1.0e-12, abs(e_exact)):
                    return (
                        f"metastable_excited_eigenstate (sigma_H^2 / E^2 = {rel_var:.2e}, "
                        f"E={float(energy_val):.6f} > exact E0={e_exact:.6f}; trapped on excited eigenstate branch)"
                    )
            except Exception:
                pass
    if rel_var < 1.0e-4:
        return f"high (sigma_H^2 / E^2 = {rel_var:.2e} < 1e-4)"
    return f"moderate (sigma_H^2 / E^2 = {rel_var:.2e}; increase chi_max / n_sweeps for tighter convergence)"


def _values_of_a_batched_scan(spec: SpinModelSpec, param_name: str, values: Sequence[float]) -> np.ndarray | None:
    """
    `values`, or for a component of the magnetic field what acts on the spins, `mu_b (B g)`, together with the other field inputs. None if the
    scan changes other components of it as well (off-diagonal entries of the g tensor), which the batched scans have no argument for.
    """
    axis = {"hx": 0, "Bx": 0, "hz": 2, "Bz": 2}.get(param_name)
    if axis is None:
        return np.asarray(values, dtype=np.float64)
    specs = (spec, *(spec.with_param(param_name, value) for value in values))
    on_spins = np.array([float(s.mu_b) * (np.asarray(s.resolved_b_cubic()) @ s.resolved_g_tensor()) for s in specs])
    others = np.delete(on_spins, axis, axis=1)
    return None if np.any(np.ptp(others, axis=0) > 1.0e-14 * np.max(np.abs(on_spins))) else on_spins[1:, axis]


def scan_parameter(
    base_spec: SpinModelSpec,
    param_name: str,
    values: Sequence[float],
    *,
    solvers: Sequence[str] = ("auto",),
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = True,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    run_node: RunNode | None = None,
) -> Dict[str, Any]:
    """
    Executes a 1D parameter scan across `values` of `param_name`, publishing live
    Copy-on-Write STM `RunSnapshot` updates (`CampsFieldStmNode[]` in C++20 or per-point
    CoW arrays in Python) to `Root()["active"]`.
    """
    base_spec = SpinModelSpec.of(base_spec)
    solver_list = list(solvers)
    with scoped_solver_run(
        action="scan_parameter",
        family=base_spec.family,
        solver=",".join(solver_list),
        run_node=run_node,
    ) as (active_node, is_top):
        res = _scan_parameter_impl(
            base_spec,
            param_name,
            values,
            solvers=solver_list,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            n_trials=n_trials,
            compute_gap=compute_gap,
            compute_magic=compute_magic,
            use_cpp=use_cpp,
            seed=seed,
            _progress_node=active_node if is_top else None,
        )
        if is_top:
            active_node.mark_completed(res)
        return res


def _scan_parameter_impl(
    base_spec: SpinModelSpec,
    param_name: str,
    values: Sequence[float],
    *,
    solvers: Sequence[str] = ("auto",),
    chi_max: int = 24,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = True,
    compute_magic: bool = False,
    use_cpp: bool = True,
    seed: int = 42,
    _progress_node: RunNode | None = None,
) -> Dict[str, Any]:
    if base_spec.family == "kitaev_honeycomb" and abs(float(base_spec.J)) > 1.0e-15:
        raise ValueError(
            "Heisenberg coupling J is not supported on 'kitaev_honeycomb'; "
            "use family='kitaev_heisenberg' or 'jkgamma_j3'."
        )
    vals = [float(v) for v in values]
    if vals:
        # Validate param_name and spec compatibility up front (e.g. custom-bond / anisotropic-component guards)
        _ = base_spec.with_param(param_name, vals[0])
    points: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    # Optional lock-free kamestm cooperative cross-parameter continuation for C++20 Fermionic CAMPS scans
    stm_batch_cache: Dict[str, Dict[str, Any]] = {}
    batch_values = _values_of_a_batched_scan(base_spec, param_name, vals)
    if batch_values is None or any(_model_in_groups(base_spec.with_param(param_name, value)) is not None for value in vals):
        pass  # one run for each value (the batched solvers have no start state for groups of sites that exchange no particles)
    elif (
        base_spec.is_fermionic
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "FermionicCampsCpp")
        and param_name in ("U", "V", "V_prime", "V'", "t", "t_perp", "t_prime", "t'", "hz")
        and abs(float(base_spec.V_imp)) <= 1e-15
        and not base_spec.vacancy_sites
        and len(vals) >= 2
    ):
        fm_base = base_spec.to_fermionic_model()
        for s_name in solvers:
            resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
            if resolved_s in ("camps", "camps_u1", "mps"):
                cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_u1" else 2)
                stm_batch_cache[s_name] = _cpp.FermionicCampsCpp.scan_interaction_stm(
                    family=fm_base.family,
                    n_sites=fm_base.n_sites,
                    periodic=fm_base.periodic_x,
                    t=fm_base.t,
                    t_prime=fm_base.t_prime,
                    param_name=param_name,
                    values=batch_values,
                    base_U=fm_base.U,
                    base_V=fm_base.V,
                    base_V_prime=fm_base.V_prime,
                    hz=fm_base.hz,
                    n_up=(fm_base.n_up if fm_base.spinful else -1),
                    n_down=(fm_base.n_down if fm_base.spinful else -1),
                    n_elec=fm_base.n_elec,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    mode=cpp_m,
                    n_trials=n_trials,
                    coop_rounds=1,
                    compute_variance=True,
                    compute_magic=compute_magic,
                    seed=seed,
                    l1=fm_base.lx,
                    l2=fm_base.ly,
                    periodic_x=fm_base.periodic_x,
                    periodic_y=fm_base.periodic_y,
                    base_t_perp=(None if base_spec.t_perp is None else float(fm_base.t_perp)),
                )
    elif (
        base_spec.is_spin1
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "Spin1HaldaneCpp")
        and not compute_gap
        and not base_spec.vacancy_sites
        and param_name in ("D", "D_aniso", "beta_bq", "beta", "J", "hz", "Bz", "hx", "Bx")
        and len(vals) >= 2
    ):
        s1_base = base_spec.to_spin1_model()
        if abs(float(s1_base.hy)) <= 1.0e-15:
            cpp_p_name = (
                "D"
                if param_name in ("D", "D_aniso")
                else ("beta_bq" if param_name in ("beta_bq", "beta") else ("hz" if param_name == "Bz" else ("hx" if param_name == "Bx" else param_name)))
            )
            for s_name in solvers:
                resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
                if resolved_s == "mps":
                    stm_batch_cache[s_name] = _cpp.Spin1HaldaneCpp.scan_parameter_stm(
                        n_sites=s1_base.n_sites,
                        periodic=s1_base.periodic,
                        param_name=cpp_p_name,
                        values=batch_values,
                        base_J=s1_base.J,
                        base_beta_bq=s1_base.beta_bq,
                        base_D=s1_base.D,
                        base_hz=s1_base.hz,
                        base_hx=s1_base.hx,
                        sz_target=s1_base.sz_target,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        n_trials=n_trials,
                        coop_rounds=1,
                        compute_variance=True,
                        seed=seed,
                    )
    elif (
        base_spec.is_bosonic
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "BoseHubbardCpp")
        and not compute_gap
        and param_name in ("U", "V", "t", "mu")
        and len(vals) >= 2
    ):
        bm_base = base_spec.to_boson_model()
        for s_name in solvers:
            resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
            if resolved_s == "mps":
                stm_batch_cache[s_name] = _cpp.BoseHubbardCpp.scan_parameter_stm(
                    n_sites=bm_base.n_sites,
                    periodic=bm_base.periodic,
                    n_max=bm_base.n_max,
                    n_bosons=bm_base.n_bosons,
                    param_name=param_name,
                    values=np.asarray(vals, dtype=np.float64),
                    base_t=bm_base.t,
                    base_U=bm_base.U,
                    base_V=bm_base.V,
                    base_mu=bm_base.mu,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    n_trials=n_trials,
                    coop_rounds=1,
                    compute_variance=True,
                    seed=seed,
                )
    elif (
        base_spec.is_impurity
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "AndersonImpurityCpp")
        and param_name in ("U", "V_hyb", "eps_f", "hz_imp", "U_bath", "t")
        and len(vals) >= 2
    ):
        im_base = base_spec.to_impurity_model()
        if abs(float(im_base.hz)) <= 1.0e-15:
            sym_eps = "eps_f" not in base_spec._effective_explicit_keys()
            for s_name in solvers:
                resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
                if resolved_s in ("camps", "camps_u1", "mps"):
                    cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_u1" else 2)
                    stm_batch_cache[s_name] = _cpp.AndersonImpurityCpp.scan_parameter_stm(
                        n_sites=im_base.n_sites,
                        periodic_bath=im_base.periodic_bath,
                        param_name=param_name,
                        values=np.asarray(vals, dtype=np.float64),
                        base_t=im_base.t,
                        base_V_hyb=im_base.V_hyb,
                        base_U=im_base.U,
                        base_eps_f=im_base.eps_f,
                        symmetric_eps_f=bool(sym_eps and param_name == "U"),
                        base_U_bath=im_base.U_bath,
                        base_mu_bath=im_base.mu_bath,
                        base_hz_imp=im_base.hz_imp,
                        n_up=im_base.n_up,
                        n_down=im_base.n_down,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_m,
                        n_trials=n_trials,
                        coop_rounds=1,
                        compute_variance=True,
                        seed=seed,
                    )
    elif (
        base_spec.is_kondo_lattice
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "KondoLatticeCpp")
        and param_name in ("J_K", "J_H", "U_c", "t", "hz")
        and len(vals) >= 2
    ):
        kl_base = base_spec.to_kondo_lattice_model()
        for s_name in solvers:
            resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
            if resolved_s in ("camps", "mps"):
                stm_batch_cache[s_name] = _cpp.KondoLatticeCpp.scan_parameter_stm(
                    n_sites=kl_base.n_sites,
                    periodic=(kl_base.bc == "periodic"),
                    param_name=param_name,
                    values=batch_values,
                    base_t=kl_base.t,
                    base_J_K=kl_base.J_K,
                    base_J_H=kl_base.J_H,
                    base_U_c=kl_base.U_c,
                    base_hz=kl_base.hz,
                    n_elec=kl_base.n_elec,
                    two_sz=kl_base.two_sz,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    use_clifford=(resolved_s == "camps"),
                    n_trials=n_trials,
                    coop_rounds=1,
                    compute_variance=True,
                    seed=seed,
                )
    elif (
        base_spec.is_multilayer_hubbard
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "MultilayerHubbardCpp")
        and param_name in ("t_perp", "J_perp", "U", "V_perp", "V_intra", "delta_eps_inner", "t", "t_prime", "hz")
        and not (param_name == "delta_eps_inner" and base_spec.layer_potentials is not None)
        and len(vals) >= 2
    ):
        mm_base = base_spec.to_multilayer_hubbard_model()
        if not mm_base.has_layer_fields:
            for s_name in solvers:
                resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
                if resolved_s in ("camps", "camps_u1", "mps"):
                    cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_u1" else 2)
                    stm_batch_cache[s_name] = _cpp.MultilayerHubbardCpp.scan_parameter_stm(
                        lx=mm_base.lx,
                        ly=mm_base.ly,
                        n_layers=mm_base.n_layers,
                        periodic_x=mm_base.periodic_x,
                        periodic_y=mm_base.periodic_y,
                        param_name=param_name,
                        values=batch_values,
                        base_t=mm_base.t,
                        base_t_prime=mm_base.t_prime,
                        base_t_perp=mm_base.t_perp,
                        base_U=mm_base.U,
                        base_J_perp=mm_base.J_perp,
                        base_V_perp=mm_base.V_perp,
                        base_V_intra=mm_base.V_intra,
                        base_delta_eps_inner=mm_base.delta_eps_inner,
                        base_layer_potentials=list(mm_base.layer_potentials),
                        has_explicit_layer_potentials=bool(base_spec.layer_potentials is not None),
                        base_hz=mm_base.hz,
                        n_up=mm_base.n_up,
                        n_down=mm_base.n_down,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_m,
                        n_trials=n_trials,
                        coop_rounds=1,
                        compute_variance=True,
                        seed=seed,
                    )
    elif (
        base_spec.is_periodic_anderson
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "PeriodicAndersonCpp")
        and param_name in ("U", "V_hyb", "eps_f", "t", "t_f", "hz")
        and len(vals) >= 2
    ):
        pam_base = base_spec.to_periodic_anderson_model()
        sym_eps = "eps_f" not in base_spec._effective_explicit_keys()
        for s_name in solvers:
            resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
            if resolved_s in ("camps", "camps_u1", "mps"):
                cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_u1" else 2)
                stm_batch_cache[s_name] = _cpp.PeriodicAndersonCpp.scan_parameter_stm(
                    n_sites=pam_base.n_sites,
                    periodic=(pam_base.bc == "periodic"),
                    param_name=param_name,
                    values=batch_values,
                    base_t=pam_base.t,
                    base_t_f=pam_base.t_f,
                    base_V_hyb=pam_base.V_hyb,
                    base_U=pam_base.U,
                    base_eps_f=pam_base.eps_f,
                    symmetric_eps_f=bool(sym_eps and param_name == "U"),
                    base_hz=pam_base.hz,
                    n_up=pam_base.n_up,
                    n_down=pam_base.n_down,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    mode=cpp_m,
                    n_trials=n_trials,
                    coop_rounds=1,
                    compute_variance=True,
                    seed=seed,
                )
    elif (
        base_spec.is_custom_fermion_lattice
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "FermionGraphCampsCpp")
        and base_spec.P <= 256
        and len(vals) >= 2
    ):
        pt_specs = [base_spec.with_param(param_name, v) for v in vals]
        cpp_f_models = [sp_i.to_fermion_graph()._to_cpp_fermion_graph_engine() for sp_i in pt_specs]
        if all(m_i is not None for m_i in cpp_f_models):
            for s_name in solvers:
                resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
                if resolved_s in ("camps", "camps_u1", "mps"):
                    cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_u1" else 2)
                    stm_batch_cache[s_name] = _cpp.FermionGraphCampsCpp.scan_models_stm(
                        param_name=param_name,
                        values=np.asarray(vals, dtype=np.float64),
                        models=cpp_f_models,
                        chi_max=chi_max,
                        n_sweeps=n_sweeps,
                        mode=cpp_m,
                        n_trials=n_trials,
                        coop_rounds=1,
                        compute_variance=True,
                        compute_magic=compute_magic,
                        seed=seed,
                    )
    elif (
        (base_spec.is_custom_spin_lattice or base_spec.is_frustrated_2d_spin)
        and use_cpp
        and HAS_CPP
        and hasattr(_cpp, "GenericSpinGraphCampsCpp")
        and not base_spec.vacancy_sites
        and base_spec.P <= 256
        and len(vals) >= 2
    ):
        pt_specs = [base_spec.with_param(param_name, v) for v in vals]
        cpp_s_models = []
        for sp_i in pt_specs:
            h_i, p_i, _ = build_pauli_hamiltonian(sp_i)
            cpp_s_models.append(
                _cpp.GenericSpinGraphCampsCpp(
                    sp_i.P,
                    h_i.x_bits,
                    h_i.z_bits,
                    h_i.signs,
                    h_i.weights,
                    0.0,
                    None if p_i.num_terms == 0 else p_i.x_bits,
                    None if p_i.num_terms == 0 else p_i.z_bits,
                    None if p_i.num_terms == 0 else p_i.signs,
                    None if p_i.num_terms == 0 else p_i.weights,
                )
            )
        for s_name in solvers:
            resolved_s = select_solver(base_spec, s_name, allow_refusal_dict=True).get("selected_solver")
            if resolved_s in ("camps", "camps_id", "mps"):
                cpp_m = 0 if resolved_s == "mps" else (1 if resolved_s == "camps_id" else 2)
                stm_batch_cache[s_name] = _cpp.GenericSpinGraphCampsCpp.scan_models_stm(
                    param_name=param_name,
                    values=np.asarray(vals, dtype=np.float64),
                    models=cpp_s_models,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    mode=cpp_m,
                    use_flux_init=(resolved_s == "camps"),
                    n_trials=n_trials,
                    coop_rounds=1,
                    compute_variance=True,
                    compute_magic=compute_magic,
                    seed=seed,
                )

    if _progress_node is not None and not stm_batch_cache:
        _progress_node.init_python_scan(param_name, vals, solver=str(solvers[0]) if solvers else "auto")

    for idx, val in enumerate(vals):
        if _progress_node is not None:
            _progress_node.check_stopped()
        sp = base_spec.with_param(param_name, val)
        ana = analyze_model(sp)
        pt_runs: Dict[str, Any] = {}
        for s_name in solvers:
            if s_name in stm_batch_cache:
                stm_rec = stm_batch_cache[s_name]
                resolved_s = str(select_solver(sp, s_name, allow_refusal_dict=True)["selected_solver"])
                raw_stm_d = dict(stm_rec["results"][idx])
                if sp.is_kondo_lattice:
                    raw_stm_d = sp.to_kondo_lattice_model()._augment_postprocessed_observables(raw_stm_d)
                elif sp.is_periodic_anderson:
                    raw_stm_d = sp.to_periodic_anderson_model()._augment_postprocessed_observables(raw_stm_d)
                elif sp.is_multilayer_hubbard:
                    raw_stm_d = sp.to_multilayer_hubbard_model()._augment_derived_diagnostics(raw_stm_d)
                elif sp.is_spin1:
                    s1_model = sp.to_spin1_model()
                    s1_model.compare_with_other_sectors(raw_stm_d, seed=seed + 37 * idx)
                    if sp.vacancy_sites and raw_stm_d.get("energy") is not None:
                        n_act_s1 = max(1, sp.resolved_n_sites() - len(sp.vacancy_sites))
                        raw_stm_d["energy_per_spin"] = float(raw_stm_d["energy"]) / float(n_act_s1)
                    if raw_stm_d.get("local_sz") is not None:
                        raw_stm_d["magnetic_moment_total_muB"] = s1_model.total_moment_muB(raw_stm_d["local_sz"])
                sector_warning = _default_sz_sector_warning(sp)
                if sector_warning and not raw_stm_d.get("ground_state_warning"):
                    raw_stm_d["ground_state_warning"] = sector_warning
                _remap_spin_half_site_observables(sp, raw_stm_d)
                ob = _clean_json_scalars(raw_stm_d)
                var_v = ob.get("energy_variance")
                var_ps2 = round(float(var_v) / sp._remaining_modes() ** 2, 12) if var_v is not None else None
                cert = {
                    "hermitian_verified": True,
                    "hamiltonian_formula": sp.rendered_hamiltonian_formula(),
                    "solver_used": resolved_s,
                    "backend_used": (
                        "cpp20_kamestm_boson_fsa_dmrg"
                        if sp.is_bosonic
                        else (
                            "cpp20_kamestm_spin1_fsa_dmrg"
                            if sp.is_spin1
                            else (
                                "cpp20_kamestm_spin_graph_camps"
                                if (sp.is_custom_spin_lattice or sp.is_frustrated_2d_spin)
                                else (
                                    "cpp20_kamestm_fermion_graph_camps"
                                    if sp.is_custom_fermion_lattice
                                    else "cpp20_kamestm_fermionic_camps"
                                )
                            )
                        )
                    ),
                    "energy_variance_per_spin2": var_ps2,
                    "eigenstate_quality": _classify_variational_eigenstate_quality(
                        sp, resolved_s, ob, float(var_v) if var_v is not None else None
                    ),
                    "stm_commits": int(stm_rec["stm_commits"]),
                    "coop_improvements": int(stm_rec["coop_improvements"]),
                    "geometry_warnings": ana["geometry_warnings"],
                    **_ground_state_certificate_entries(ob),
                }
                if sp.is_bosonic and sp.n_max >= 2:
                    max_p_cut = ob.get("max_cutoff_occupancy_prob")
                    if max_p_cut is not None and float(max_p_cut) > 0.02:
                        cert["fock_cutoff_warning"] = (
                            f"Max Fock-cutoff boundary occupancy P(n_i = n_max = {sp.n_max}) = {float(max_p_cut):.4f} > 0.02."
                        )
                pt_runs[s_name] = {
                    "eligible": True,
                    "solver": resolved_s,
                    "observables": ob,
                    "certificate": cert,
                    "energy_variance_per_spin2": var_ps2,
                    "reason": None,
                }
                continue
            with bind_scan_point_index(idx):
                r = run_experiment(
                    sp,
                    solver=s_name,
                    chi_max=chi_max,
                    n_sweeps=n_sweeps,
                    n_trials=n_trials,
                    compute_gap=compute_gap,
                    compute_magic=compute_magic,
                    use_cpp=use_cpp,
                    seed=seed + 37 * idx,
                    allow_refusal_dict=True,
                )
            pt_runs[s_name] = {
                "eligible": r.get("eligible", False),
                "solver": r.get("solver", s_name),
                "observables": r.get("observables", {}),
                "certificate": r.get("certificate"),
                "energy_variance_per_spin2": r.get("certificate", {}).get("energy_variance_per_spin2"),
                "reason": r.get("reason"),
            }
        if _progress_node is not None and not stm_batch_cache and solvers:
            _progress_node.record_python_scan_point(idx, pt_runs[solvers[0]])
        points.append(
            {
                "param_value": val,
                "max_flux_commutator_hs_norm": ana["symmetries"]["max_flux_commutator_hs_norm"],
                "plaquette_flux_conserved": ana["symmetries"]["plaquette_flux_conserved"],
                "runs": pt_runs,
            }
        )

    return {
        "kind": "scan",
        "base_spec": base_spec.to_dict(),
        "param_name": param_name,
        "values": vals,
        "solvers": list(solvers),
        "points": points,
        "geometry_warnings": analyze_model(base_spec)["geometry_warnings"],
        "wall_time_s": round(time.perf_counter() - t0, 4),
    }


def render_experiment_html(payload: Mapping[str, Any], *, title: str | None = None) -> str:
    """
    Renders any `run_experiment`, `compare_solvers`, or `scan_parameter` dictionary into a
    100% standalone, zero-CDN interactive HTML5 report (OS Dark/Light theme + live hover canvas).
    """
    kind = str(payload.get("kind", "single"))
    if title is None:
        if kind == "scan":
            fam = payload.get("base_spec", {}).get("family", "spin_model")
            title = f"Equipoise Spin Lab — {fam} Scan vs {payload.get('param_name', 'param')}"
        elif kind == "comparison":
            fam = payload.get("spec", {}).get("family", "spin_model")
            title = f"Equipoise Spin Lab — Solver Comparison ({fam}, P={payload.get('spec', {}).get('P')})"
        else:
            fam = payload.get("spec", {}).get("family", "spin_model")
            title = f"Equipoise Spin Lab — {fam} ({payload.get('solver', 'result')})"

    data_json = json.dumps(payload, separators=(",", ":"))
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    return f"""<!DOCTYPE html>
<!-- Copyright (c) 2026 Kentaro KITAGAWA | SPDX-License-Identifier: MIT -->
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{
      --bg: #0b1120; --fg: #e2e8f0; --muted: #94a3b8;
      --card: #111827; --border: rgba(148,163,184,0.22); --primary: #2563eb;
      background: var(--bg); color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px; line-height: 1.45;
    }}
    html.light {{
      --bg: #f8fafc; --fg: #0f172a; --muted: #475569;
      --card: #ffffff; --border: rgba(15,23,42,0.15); --primary: #2563eb;
    }}
    body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); }}
    .wrap {{ max-width: 1060px; margin: 0 auto; padding: 18px 20px 32px; }}
    .top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }}
    .top h1 {{ margin: 0; font-size: 18px; font-weight: 700; }}
    .btn {{ cursor: pointer; font: inherit; font-size: 12px; font-weight: 500; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--fg); }}
    .btn.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
    .muted {{ color: var(--muted); }}
    .warn {{ border-left: 3px solid #f59e0b; padding-left: 10px; margin: 6px 0; font-size: 12.5px; color: var(--muted); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    th {{ color: var(--muted); font-weight: 600; }}
    canvas {{ width: 100%; display: block; cursor: crosshair; }}
  </style>
  <script>
    (function() {{
      try {{
        var s = localStorage.getItem("equipoise-theme");
        if (s ? s === "light" : (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches))
          document.documentElement.classList.add("light");
      }} catch (e) {{}}
    }})();
    function toggleTheme() {{
      var l = document.documentElement.classList.toggle("light");
      try {{ localStorage.setItem("equipoise-theme", l ? "light" : "dark"); }} catch (e) {{}}
      window.dispatchEvent(new Event("themechange"));
    }}
  </script>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1>{safe_title}</h1>
        <div id="subtitle" class="mono muted"></div>
      </div>
      <button class="btn" onclick="toggleTheme()">☀ / ☾ Theme</button>
    </div>
    <div class="card">
      <div id="tabs" class="tabs"></div>
      <canvas id="chart" height="310"></canvas>
      <div id="readout" class="mono" style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);"></div>
    </div>
    <div id="summary" class="card"></div>
  </div>
  <script>
    const PAYLOAD = {data_json};
    const canvas = document.getElementById("chart");
    const readout = document.getElementById("readout");
    const tabsEl = document.getElementById("tabs");
    const summaryEl = document.getElementById("summary");
    const subEl = document.getElementById("subtitle");

    let activeMetric = 0;
    let hoverIdx = 0;
    let lastPlotLen = 1;

    function palette() {{
      const cs = getComputedStyle(document.documentElement);
      return {{
        fg: cs.getPropertyValue("--fg").trim() || "#e2e8f0",
        muted: cs.getPropertyValue("--muted").trim() || "#94a3b8",
        border: cs.getPropertyValue("--border").trim() || "rgba(148,163,184,0.22)"
      }};
    }}

    const SERIES_COLORS = ["#2563eb", "#059669", "#d97706", "#e11d48", "#8b5cf6"];

    function getScanMetrics() {{
      const sp = PAYLOAD.spec || PAYLOAD.base_spec || {{}};
      const isFermion = sp.family === "hubbard_1d" || sp.family === "hubbard_2d" || sp.family === "tv_chain_1d";
      const isMultilayer = sp.family === "multilayer_hubbard_2d";
      const isSpin1 = sp.family === "spin1_haldane_chain";
      const isBoson = sp.family === "bose_hubbard_1d";
      const isImpurity = sp.family === "anderson_impurity_1d";
      const isXxzChain = sp.family === "heisenberg_xyz_chain";
      if (PAYLOAD.kind === "scan") {{
        if (isImpurity) {{
          return [
            {{ key: "impurity_s2", label: "Impurity Local Moment ⟨S_f²⟩" }},
            {{ key: "impurity_bath_singlet_sum", label: "Kondo Singlet Sum Σ⟨S_f·s_r⟩" }},
            {{ key: "kondo_peak_A0", label: "Fermi Spectral A_f(0)" }},
            {{ key: "impurity_entanglement_entropy", label: "Impurity Entropy S_imp" }},
            {{ key: "impurity_double_occupancy", label: "Double Occupancy ⟨n_f↑ n_f↓⟩" }},
            {{ key: "energy_per_spin", label: "Energy E/P" }}
          ];
        }}
        if (isBoson) {{
          return [
            {{ key: "condensate_fraction", label: "Penrose-Onsager f_cond" }},
            {{ key: "luttinger_K_est", label: "Tomonaga-Luttinger K_LL" }},
            {{ key: "mott_charge_gap", label: "Mott Charge Gap Δ_c" }},
            {{ key: "onsite_number_variance", label: "On-Site Var(n_i)" }},
            {{ key: "staggered_density_bulk", label: "CDW Order (-1)^r D^conn" }},
            {{ key: "energy_per_spin", label: "Energy E/L" }}
          ];
        }}
        if (isSpin1) {{
          return [
            {{ key: "string_order_bulk", label: "String Order O_str^z (bulk)" }},
            {{ key: "staggered_zz_bulk", label: "Néel AFM (-1)^r ⟨S_i^z S_j^z⟩" }},
            {{ key: "spt_entanglement_doublet_splitting", label: "SPT Doublet Split |p_0 - p_1|" }},
            {{ key: "haldane_gap", label: "Bulk Haldane Gap Δ_H" }},
            {{ key: "energy_per_spin", label: "Energy E/L" }},
            {{ key: "half_cut_entropy", label: "Half-Cut S_EE" }}
          ];
        }}
        if (isMultilayer) {{
          return [
            {{ key: "pair_interlayer_nonlocal_nn_mean", label: "Interlayer s_± Pair P_⊥^conn(1)" }},
            {{ key: "pair_interband_BA_conn", label: "Interband Pair P_BA^conn (<0 = s_±)" }},
            {{ key: "pair_intralayer_perp_disjoint_mean", label: "Intralayer d-Wave Cross P_⊥,intra" }},
            {{ key: "interlayer_spin_dot_mean", label: "Interlayer Singlet ⟨S_0·S_1⟩" }},
            {{ key: "spin_gap", label: "Spin Gap Δ_s" }},
            {{ key: "energy_per_spin", label: "Energy E/P" }}
          ];
        }}
        if (sp.family === "hubbard_2d") {{
          return [
            {{ key: "pair_rung_singlet_conn_nonlocal_sum", label: "Rung Singlet Σ P_rung^conn" }},
            {{ key: "pair_rung_leg_cross_conn_sum", label: "Rung-Leg Cross Σ P_rl^conn" }},
            {{ key: "pair_swave_conn_nonlocal_sum", label: "On-Site s-Wave Σ P_s^conn" }},
            {{ key: "spin_gap", label: "S=1 Excitation Δ_(S=1)" }},
            {{ key: "energy_per_spin", label: "Energy E/P" }},
            {{ key: "half_cut_entropy", label: "Half-Cut S_EE" }}
          ];
        }}
        if (isMultilayer) {{
        return [
          {{ key: "pair_interlayer_profile_conn", label: "Interlayer Pair P_⊥^conn(R_xy)" }},
          {{ key: "pair_intralayer_parallel_profile_conn", label: "Intralayer Parallel P_∥^conn(R)" }},
          {{ key: "pair_intralayer_perp_profile_conn", label: "Intralayer Cross P_x↔y^conn(R)" }},
          {{ key: "layer_occupancies", label: "Layer Density ⟨n_ℓ⟩" }},
          {{ key: "bars", label: "Solver Entanglement S_EE" }}
        ];
      }}
      if (isFermion) {{
          return [
            {{ key: "pair_susc", label: "Nonlocal Pair Susc. S_pair^conn" }},
            {{ key: "energy_per_spin", label: "Energy E/P" }},
            {{ key: "double_occupancy", label: "Double Occupancy ⟨n_↑ n_↓⟩" }},
            {{ key: "half_cut_entropy", label: "Half-Cut S_EE" }},
            {{ key: "gap", label: "Canonical Gap Δ" }}
          ];
        }}
        return [
          {{ key: "energy_per_spin", label: "Energy E/P" }},
          {{ key: "mean_flux", label: "Plaquette Flux ⟨W_p⟩" }},
          {{ key: "gap", label: "Excitation Gap Δ" }},
          {{ key: "comm", label: "Flux Commutator ||[H, W_p]||_HS" }},
          {{ key: "order", label: "Max AFM Bragg Order m" }},
          {{ key: "half_cut_entropy", label: "Half-Cut S_EE" }}
        ];
      }}
      if (PAYLOAD.solver === "majorana_qmc" && PAYLOAD.observables && PAYLOAD.observables.temperatures) {{
        return [
          {{ key: "specific_heat_per_spin", label: "Specific Heat C_v(T)" }},
          {{ key: "entropy_per_spin", label: "Entropy S(T)/P" }},
          {{ key: "mean_flux", label: "Mean Flux ⟨W_p⟩(T)" }},
          {{ key: "energy_per_spin", label: "Energy E(T)/P" }}
        ];
      }}
      if (isImpurity) {{
        return [
          {{ key: "spectral_A_imp", label: "Impurity Spectral A_f(ω)" }},
          {{ key: "cumulative_screening_s2", label: "Kondo Screening ⟨S²_cloud(R)⟩" }},
          {{ key: "impurity_spin_corr", label: "Impurity-Bath ⟨S_f·s_r⟩" }},
          {{ key: "local_s2_profile", label: "Local Moment ⟨S_i²⟩" }},
          {{ key: "greens_re_imp", label: "Re G_f^R(ω)" }},
          {{ key: "bars", label: "Solver Entanglement S_EE" }}
        ];
      }}
      if (isBoson) {{
        return [
          {{ key: "one_body_corr", label: "1-Body Corr ⟨b_0^† b_r⟩" }},
          {{ key: "momentum_distribution", label: "Momentum Dist n(k)" }},
          {{ key: "density_structure_factor", label: "Structure Factor S_n(q)" }},
          {{ key: "density_corr_conn", label: "Connected Density D^conn(r)" }},
          {{ key: "natural_orbital_occupations", label: "1-RDM Orbitals λ_α" }},
          {{ key: "bars", label: "Solver Entanglement S_EE" }}
        ];
      }}
      if (isSpin1) {{
        return [
          {{ key: "block_s2_profile", label: "Block Spin ⟨S²(R)⟩" }},
          {{ key: "string_order_corr", label: "String Order O_str^z(r)" }},
          {{ key: "staggered_zz_corr", label: "Staggered Spin (-1)^r ⟨S_0^z S_r^z⟩" }},
          {{ key: "entanglement_spectrum", label: "Schmidt Spectrum p_α" }},
          {{ key: "edge_polarized_sz_profile", label: "Edge Spin-1/2 Profile ⟨S_i^z⟩" }},
          {{ key: "local_s2_profile", label: "Local Moment ⟨S_i²⟩" }},
          {{ key: "bars", label: "Solver Entanglement S_EE" }}
        ];
      }}
      if (isXxzChain) {{
        return [
          {{ key: "block_s2_profile", label: "TLL Block Spin ⟨S²(R)⟩" }},
          {{ key: "block_sz2_profile", label: "TLL Fluctuation ⟨(S_R^z)²⟩" }},
          {{ key: "spin_dot_corr", label: "Spin Corr ⟨S_0·S_r⟩" }},
          {{ key: "local_s2_profile", label: "Local Moment ⟨S_i²⟩" }},
          {{ key: "bars", label: "Solver Observables" }}
        ];
      }}
      if (isMultilayer) {{
        return [
          {{ key: "pair_interlayer_profile_conn", label: "Interlayer Pair P_⊥^conn(R_xy)" }},
          {{ key: "pair_intralayer_parallel_profile_conn", label: "Intralayer Parallel P_∥^conn(R)" }},
          {{ key: "pair_intralayer_perp_profile_conn", label: "Intralayer Cross P_x↔y^conn(R)" }},
          {{ key: "layer_occupancies", label: "Layer Density ⟨n_ℓ⟩" }},
          {{ key: "bars", label: "Solver Entanglement S_EE" }}
        ];
      }}
      if (isFermion) {{
        const tabs = [];
        if (isMultilayer) {{
          return [
            {{ key: "pair_interlayer_nonlocal_nn_mean", label: "Interlayer s_± Pair P_⊥^conn(1)" }},
            {{ key: "pair_interband_BA_conn", label: "Interband Pair P_BA^conn (<0 = s_±)" }},
            {{ key: "pair_intralayer_perp_disjoint_mean", label: "Intralayer d-Wave Cross P_⊥,intra" }},
            {{ key: "interlayer_spin_dot_mean", label: "Interlayer Singlet ⟨S_0·S_1⟩" }},
            {{ key: "spin_gap", label: "Spin Gap Δ_s" }},
            {{ key: "energy_per_spin", label: "Energy E/P" }}
          ];
        }}
        if (sp.family === "hubbard_2d") {{
          tabs.push({{ key: "pair_rung_singlet_conn", label: "Rung Singlet Pair P_rung^conn(r)" }});
          tabs.push({{ key: "pair_rung_leg_cross_conn", label: "Rung-Leg Cross P_rl^conn(r)" }});
          tabs.push({{ key: "pair_swave_conn", label: "On-Site s-Wave Pair P_s^conn(r)" }});
          tabs.push({{ key: "pair_leg_singlet_conn", label: "Leg Singlet Pair P_leg^conn(r)" }});
          tabs.push({{ key: "local_s2_profile", label: "Local Moment ⟨S_i²⟩" }});
          tabs.push({{ key: "density_corr_conn", label: "Connected Density D^conn(r)" }});
          tabs.push({{ key: "bars", label: "Solver Entanglement S_EE" }});
          return tabs;
        }}
        if (sp.family === "hubbard_1d") {{
          tabs.push({{ key: "block_s2_profile", label: "TLL Block Spin ⟨S²(R)⟩" }});
          tabs.push({{ key: "local_s2_profile", label: "Local Moment ⟨S_i²⟩" }});
          tabs.push({{ key: "pair_swave_conn", label: "Connected s-Wave Pair P_s^conn(r)" }});
          tabs.push({{ key: "pair_bond_singlet_conn", label: "Bond-Singlet Pair P_bs^conn(r)" }});
        }}
        tabs.push({{ key: "pair_triplet_pwave_conn", label: "Triplet p-Wave Pair P_p^conn(r)" }});
        tabs.push({{ key: "density_corr_conn", label: "Connected Density D^conn(r)" }});
        tabs.push({{ key: "bars", label: "Solver Entanglement S_EE" }});
        return tabs;
      }}
      return [{{ key: "bars", label: "Solver Observables" }}];
    }}

    const METRICS = getScanMetrics();

    function buildTabs() {{
      tabsEl.innerHTML = "";
      METRICS.forEach((m, idx) => {{
        const b = document.createElement("button");
        b.className = "btn" + (idx === activeMetric ? " active" : "");
        b.textContent = m.label;
        b.onclick = () => {{ activeMetric = idx; buildTabs(); draw(); }};
        tabsEl.appendChild(b);
      }});
    }}

    function draw() {{
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(260, canvas.clientWidth);
      const h = 340;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const pal = palette();
      const padL = 72, padR = 22, padT = 22, padB = 40;
      const pw = w - padL - padR, ph = h - padT - padB;

      if (PAYLOAD.kind === "scan") {{
        const xs = PAYLOAD.values;
        lastPlotLen = xs.length;
        const mKey = METRICS[activeMetric].key;
        const series = [];
        if (mKey === "comm") {{
          series.push({{ name: "||[H, W_p]||_HS", col: "#e11d48", ys: PAYLOAD.points.map(p => p.max_flux_commutator_hs_norm) }});
        }} else {{
          PAYLOAD.solvers.forEach((s, si) => {{
            const ys = PAYLOAD.points.map(p => {{
              const r = p.runs[s];
              if (!r || !r.eligible) return null;
              const ob = r.observables || {{}};
              if (mKey === "order") {{
                return Math.max(ob.m_neel_bragg || 0, ob.m_zigzag_bragg || 0, ob.m_stripy_bragg || 0);
              }}
              if (mKey === "pair_susc") {{
                const ip = ob.integrated_nonlocal_pair_conn || {{}};
                const vals = Object.values(ip);
                return vals.length ? Math.max(...vals) : 0;
              }}
              if (mKey === "half_cut_entropy") return ob.half_cut_entropy ?? ob.mps_half_cut_entropy ?? null;
              return ob[mKey] ?? null;
            }});
            series.push({{ name: s, col: SERIES_COLORS[si % SERIES_COLORS.length], ys }});
          }});
          if (mKey === "luttinger_K_est") {{
            const kAna = PAYLOAD.points.map(p => {{
              for (const s of PAYLOAD.solvers) {{
                const ob = p.runs[s]?.observables;
                if (ob && ob.luttinger_K_analytic != null) return ob.luttinger_K_analytic;
              }}
              return null;
            }});
            if (kAna.some(v => v !== null)) {{
              series.push({{ name: "Bethe K_LL", col: "#8b5cf6", ys: kAna }});
            }}
          }}
        }}
        const allY = series.flatMap(s => s.ys.filter(v => v !== null && !Number.isNaN(v)));
        const yMin = allY.length ? Math.min(...allY) : 0;
        const yMax = allY.length ? Math.max(...allY) : 1;
        const span = Math.max(1e-6, yMax - yMin);
        const y0 = yMin - 0.08 * span, y1 = yMax + 0.08 * span;
        const xMin = Math.min(...xs), xMax = Math.max(...xs);
        const xSpan = Math.max(1e-9, xMax - xMin);
        const mapX = x => padL + ((x - xMin) / xSpan) * pw;
        const mapY = y => padT + ph - ((y - y0) / (y1 - y0)) * ph;

        ctx.strokeStyle = pal.border; ctx.lineWidth = 1;
        ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = pal.muted;
        for (let g = 0; g <= 4; g++) {{
          const yv = y0 + (g / 4) * (y1 - y0);
          const yy = mapY(yv);
          ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
          ctx.textAlign = "right"; ctx.fillText(yv.toFixed(3), padL - 8, yy + 4.5);
        }}
        xs.forEach((xv, i) => {{
          if (xs.length <= 12 || i % Math.ceil(xs.length / 8) === 0) {{
            ctx.textAlign = "center";
            ctx.fillText(xv.toFixed(2), mapX(xv), padT + ph + 20);
          }}
        }});

        series.forEach((sr, si) => {{
          ctx.strokeStyle = sr.col; ctx.lineWidth = 2.2;
          if (si > 0) ctx.setLineDash([5, 3]); else ctx.setLineDash([]);
          ctx.beginPath();
          let started = false;
          sr.ys.forEach((yv, i) => {{
            if (yv === null) return;
            const px = mapX(xs[i]), py = mapY(yv);
            if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
          }});
          ctx.stroke(); ctx.setLineDash([]);
          sr.ys.forEach((yv, i) => {{
            if (yv === null) return;
            ctx.beginPath(); ctx.arc(mapX(xs[i]), mapY(yv), 3.2, 0, Math.PI * 2);
            ctx.fillStyle = sr.col; ctx.fill();
          }});
        }});

        const hi = Math.min(Math.max(0, hoverIdx), xs.length - 1);
        const hx = mapX(xs[hi]);
        ctx.strokeStyle = pal.fg; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + ph); ctx.stroke(); ctx.setLineDash([]);
        const pt = PAYLOAD.points[hi];
        const parts = [`${{PAYLOAD.param_name}} = ${{xs[hi].toFixed(4)}}`, `||[H,W_p]||_HS = ${{pt.max_flux_commutator_hs_norm.toFixed(4)}}`];
        series.forEach(sr => {{ if (sr.ys[hi] !== null) parts.push(`${{sr.name}}: ${{sr.ys[hi].toFixed(5)}}`); }});
        readout.textContent = parts.join("  |  ");
        return;
      }}

      if (PAYLOAD.solver === "majorana_qmc" && PAYLOAD.observables && PAYLOAD.observables.temperatures) {{
        const ts = PAYLOAD.observables.temperatures;
        lastPlotLen = ts.length;
        const mKey = METRICS[activeMetric].key;
        const ys = PAYLOAD.observables[mKey] || [];
        const l0 = Math.log10(ts[0]), l1 = Math.log10(ts[ts.length - 1]);
        const yMin = Math.min(0, ...ys), yMax = Math.max(...ys) * 1.08 + 1e-6;
        const mapX = t => padL + ((Math.log10(t) - l0) / Math.max(1e-9, l1 - l0)) * pw;
        const mapY = y => padT + ph - ((y - yMin) / (yMax - yMin)) * ph;
        ctx.strokeStyle = pal.border; ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.fillStyle = pal.muted;
        for (let g = 0; g <= 4; g++) {{
          const yv = yMin + (g / 4) * (yMax - yMin);
          const yy = mapY(yv);
          ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
          ctx.textAlign = "right"; ctx.fillText(yv.toFixed(3), padL - 8, yy + 4.5);
        }}
        ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2.3; ctx.beginPath();
        ts.forEach((t, i) => {{ if (i === 0) ctx.moveTo(mapX(t), mapY(ys[i])); else ctx.lineTo(mapX(t), mapY(ys[i])); }});
        ctx.stroke();
        const hi = Math.min(Math.max(0, hoverIdx), ts.length - 1);
        ctx.strokeStyle = pal.fg; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(mapX(ts[hi]), padT); ctx.lineTo(mapX(ts[hi]), padT + ph); ctx.stroke(); ctx.setLineDash([]);
        readout.textContent = `T = ${{ts[hi].toFixed(4)}}  |  ${{METRICS[activeMetric].label}} = ${{ys[hi].toFixed(5)}}`;
        return;
      }}

      const curMetricKey = METRICS[activeMetric]?.key || "bars";
      if (curMetricKey !== "bars") {{
        // Fermionic, Spin-1, or Bosonic real-space / momentum / Schmidt / 1-RDM profile across solvers
        const runMap = PAYLOAD.kind === "comparison" ? (PAYLOAD.runs || {{}}) : {{ [PAYLOAD.solver || "result"]: PAYLOAD }};
        const series = [];
        let xs = [];
        const isSpecTab = curMetricKey === "entanglement_spectrum";
        const isOrbTab = curMetricKey === "natural_orbital_occupations";
        const isMomTab = curMetricKey === "momentum_distribution" || curMetricKey === "density_structure_factor";
        const isFreqTab = curMetricKey === "spectral_A_imp" || curMetricKey === "greens_re_imp" || curMetricKey === "greens_im_imp";
        const isBlockTab = curMetricKey === "block_s2_profile" || curMetricKey === "block_sz2_profile";
        const isCloudTab = curMetricKey === "cumulative_screening_s2" || curMetricKey === "impurity_spin_corr";
        const isSiteTab = curMetricKey === "edge_polarized_sz_profile" || curMetricKey === "local_s2_profile" || curMetricKey === "layer_occupancies";
        const isMultilayerPairTab = curMetricKey === "pair_interlayer_profile_conn" || curMetricKey === "pair_intralayer_parallel_profile_conn" || curMetricKey === "pair_intralayer_perp_profile_conn";
        const distKey = isFreqTab
          ? "omega_grid"
          : (isMultilayerPairTab
              ? (curMetricKey === "pair_interlayer_profile_conn" ? "interlayer_pair_distances" : (curMetricKey === "pair_intralayer_parallel_profile_conn" ? "intralayer_parallel_distances" : "intralayer_perp_distances"))
              : (isBlockTab
              ? "block_lengths"
              : (isCloudTab
                  ? "distances"
                  : (isMomTab
                      ? "momenta_over_pi"
                      : (curMetricKey === "pair_rung_leg_cross_conn"
                          ? "cross_pair_distances"
                          : (curMetricKey === "pair_leg_singlet_conn"
                              ? "leg_pair_distances"
                              : ((curMetricKey === "string_order_corr" || curMetricKey === "staggered_zz_corr" || curMetricKey === "spin_dot_corr" || curMetricKey === "one_body_corr" || (PAYLOAD.spec?.family === "bose_hubbard_1d" && curMetricKey === "density_corr_conn"))
                                  ? "distances"
                                  : (curMetricKey === "density_corr_conn"
                                      ? "density_distances"
                                      : (curMetricKey === "pair_swave_conn" ? "pair_distances" : "bond_pair_distances")))))))));
        let refOverlayAdded = false;
        Object.entries(runMap).forEach(([sName, rObj], si) => {{
          if (!rObj || rObj.eligible === false) return;
          const ob = rObj.observables || {{}};
          let arr = ob[curMetricKey];
          if (isSpecTab && Array.isArray(ob.spt_entanglement_spectrum_sz1) && ob.spt_entanglement_spectrum_sz1.length > 0) {{
            arr = ob.spt_entanglement_spectrum_sz1;
          }} else if (curMetricKey === "edge_polarized_sz_profile" && (!Array.isArray(arr) || arr.length === 0)) {{
            arr = ob.local_sz;
          }}
          if (Array.isArray(arr) && arr.length > 0) {{
            if (!xs.length) {{
              const dArr = (isSpecTab || isOrbTab || isSiteTab) ? null : ob[distKey];
              xs = (Array.isArray(dArr) && dArr.length === arr.length)
                ? ((isMomTab || isFreqTab) ? dArr.map(v => Number(v).toFixed(2)) : dArr)
                : arr.map((_, idx) => idx);
            }}
            series.push({{ name: sName, col: SERIES_COLORS[si % SERIES_COLORS.length], ys: arr }});
            if (!refOverlayAdded && curMetricKey === "block_s2_profile") {{
              if (Array.isArray(ob.aklt_block_s2_asymptotic) && ob.aklt_block_s2_asymptotic.length === arr.length) {{
                series.push({{ name: "AKLT 3/2+(1/2)(-1/3)^(R-1)", col: "#8b5cf6", ys: ob.aklt_block_s2_asymptotic }});
                refOverlayAdded = true;
              }} else if (Array.isArray(ob.tll_block_s2_cft_curve) && ob.tll_block_s2_cft_curve.length === arr.length) {{
                series.push({{ name: "CFT TLL Chord Log", col: "#8b5cf6", ys: ob.tll_block_s2_cft_curve }});
                refOverlayAdded = true;
              }}
            }} else if (!refOverlayAdded && curMetricKey === "block_sz2_profile" && Array.isArray(ob.tll_block_sz2_cft_curve) && ob.tll_block_sz2_cft_curve.length === arr.length) {{
              series.push({{ name: "CFT TLL Chord Log", col: "#8b5cf6", ys: ob.tll_block_sz2_cft_curve }});
              refOverlayAdded = true;
            }}
          }}
        }});
        if (series.length > 0 && xs.length > 0) {{
          lastPlotLen = xs.length;
          const allY = series.flatMap(s => s.ys.filter(v => v !== null && !Number.isNaN(v)));
          const yMin = Math.min(0, ...allY), yMax = Math.max(0, ...allY);
          const span = Math.max(1e-5, yMax - yMin);
          const y0 = yMin - 0.1 * span, y1 = yMax + 0.1 * span;
          const xDen = Math.max(1, xs.length - 1);
          const mapIdxX = idx => padL + (xs.length === 1 ? 0.5 : (idx / xDen)) * pw;
          const mapY = y => padT + ph - ((y - y0) / (y1 - y0)) * ph;
          const xPrefix = (isSpecTab || isOrbTab) ? "α=" : (isSiteTab ? "i=" : (isFreqTab ? "ω=" : ((isBlockTab || curMetricKey === "cumulative_screening_s2") ? "R=" : (isMomTab ? (curMetricKey === "momentum_distribution" ? "k/π=" : "q/π=") : "r="))));
          const xReadoutPrefix = isSpecTab ? "Schmidt index α" : (isOrbTab ? "Natural orbital α" : (isSiteTab ? "Site i" : (isFreqTab ? "Frequency ω" : ((isBlockTab || curMetricKey === "cumulative_screening_s2") ? "Radius / Block R" : (isMomTab ? (curMetricKey === "momentum_distribution" ? "Momentum k/π" : "Wavevector q/π") : "Distance r")))));
          ctx.strokeStyle = pal.border; ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.fillStyle = pal.muted;
          for (let g = 0; g <= 4; g++) {{
            const yv = y0 + (g / 4) * (y1 - y0);
            const yy = mapY(yv);
            ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
            ctx.textAlign = "right"; ctx.fillText(yv.toFixed(4), padL - 8, yy + 4.5);
          }}
          if (y0 < 0 && y1 > 0) {{
            ctx.strokeStyle = pal.muted; ctx.setLineDash([2, 3]);
            ctx.beginPath(); ctx.moveTo(padL, mapY(0)); ctx.lineTo(padL + pw, mapY(0)); ctx.stroke();
            ctx.setLineDash([]);
          }}
          xs.forEach((rv, i) => {{
            if (xs.length <= 16 || i % Math.ceil(xs.length / 10) === 0) {{
              ctx.textAlign = "center"; ctx.fillText(`${{xPrefix}}${{rv}}`, mapIdxX(i), padT + ph + 18);
            }}
          }});
          series.forEach((sr, si) => {{
            ctx.strokeStyle = sr.col; ctx.lineWidth = 2.2;
            if (si > 0) ctx.setLineDash([5, 3]); else ctx.setLineDash([]);
            ctx.beginPath();
            sr.ys.forEach((yv, i) => {{ if (i === 0) ctx.moveTo(mapIdxX(i), mapY(yv)); else ctx.lineTo(mapIdxX(i), mapY(yv)); }});
            ctx.stroke(); ctx.setLineDash([]);
            if (xs.length <= 48) {{
              sr.ys.forEach((yv, i) => {{
                ctx.beginPath(); ctx.arc(mapIdxX(i), mapY(yv), 3.4, 0, Math.PI * 2);
                ctx.fillStyle = sr.col; ctx.fill();
              }});
            }}
          }});
          const hi = Math.min(Math.max(0, hoverIdx), xs.length - 1);
          ctx.strokeStyle = pal.fg; ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.moveTo(mapIdxX(hi), padT); ctx.lineTo(mapIdxX(hi), padT + ph); ctx.stroke(); ctx.setLineDash([]);
          readout.textContent = [`${{xReadoutPrefix}} = ${{xs[hi]}}`, ...series.map(sr => `${{sr.name}}: ${{(sr.ys[hi] ?? 0).toFixed(6)}}`)].join("  |  ");
          return;
        }}
      }}

      // Comparison or single-run bar chart
      const entries = [];
      if (PAYLOAD.kind === "comparison") {{
        Object.entries(PAYLOAD.comparison.per_solver).forEach(([k, v]) => {{
          if (v.eligible) entries.push({{ name: k, e: v.energy_per_spin, s: v.half_cut_entropy || 0, err: v.abs_energy_error_per_spin || 0 }});
        }});
      }} else if (PAYLOAD.observables) {{
        const ob = PAYLOAD.observables;
        entries.push({{ name: PAYLOAD.solver || "result", e: ob.energy_per_spin || 0, s: ob.half_cut_entropy || ob.mps_half_cut_entropy || 0, err: 0 }});
      }}
      ctx.font = "600 13.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      const bw = Math.min(120, pw / Math.max(1, entries.length * 2));
      const maxS = Math.max(0.5, ...entries.map(x => x.s));
      entries.forEach((en, i) => {{
        const cx = padL + ((i + 0.5) / Math.max(1, entries.length)) * pw;
        const bh = (en.s / maxS) * (ph - 26);
        ctx.fillStyle = SERIES_COLORS[i % SERIES_COLORS.length];
        ctx.fillRect(cx - bw / 2, padT + ph - bh, bw, bh);
        ctx.fillStyle = pal.fg; ctx.textAlign = "center";
        ctx.fillText(en.name, cx, padT + ph + 18);
        ctx.fillText(`E/P=${{en.e.toFixed(5)}}`, cx, padT + ph - bh - 6);
      }});
      readout.textContent = entries.map(e => `${{e.name}}: E/P=${{e.e.toFixed(6)}}, S_EE=${{e.s.toFixed(3)}}`).join("  |  ");
    }}

    function renderSummary() {{
      const sp = PAYLOAD.spec || PAYLOAD.base_spec || {{}};
      const isFerm = (sp.family === "hubbard_1d" || sp.family === "hubbard_2d" || sp.family === "tv_chain_1d");
      const isSpin1 = (sp.family === "spin1_haldane_chain");
      const isBoson = (sp.family === "bose_hubbard_1d");
      const isImp = (sp.family === "anderson_impurity_1d");
      if (isImp) {{
        const lTot = sp.n_sites || Math.round((sp.P || 16) / 2);
        subEl.textContent = `family=anderson_impurity_1d · L=${{lTot}} (1 imp + ${{lTot - 1}} bath, P=${{sp.P}} modes) · V_hyb=${{sp.V_hyb ?? 0.5}} · U_f=${{sp.U}} · eps_f=${{sp.eps_f ?? (-0.5 * sp.U)}} · t=${{sp.t}}`;
      }} else if (isBoson) {{
        const locD = sp.local_hilbert_dim || ((sp.n_max ?? 3) + 1);
        subEl.textContent = `family=bose_hubbard_1d · d=${{locD}} Boson (n_max=${{sp.n_max ?? 3}}) · L=${{sp.P}} sites · N_bosons=${{sp.n_bosons ?? sp.P}} · bc=${{sp.bc_x}} · t=${{sp.t}} · U=${{sp.U}} · V=${{sp.V}}`;
      }} else if (isSpin1) {{
        const jVal = (sp.J && Math.abs(sp.J) > 1e-15) ? sp.J : 1.0;
        subEl.textContent = `family=spin1_haldane_chain · d=3 Spin-1 · L=${{sp.P}} sites (dim=3^${{sp.P}}) · bc=${{sp.bc_x}} · J=${{jVal}} · beta_bq=${{(sp.beta_bq ?? 0).toFixed(4)}} · D=${{sp.D_aniso ?? 0}} · S_tot^z=${{sp.sz_target ?? 0}}`;
      }} else if (sp.family === "hubbard_2d") {{
        const tpVal = sp.t_perp != null ? sp.t_perp : sp.t;
        subEl.textContent = `family=hubbard_2d · ${{sp.l1}}×${{sp.l2}}=${{sp.l1 * sp.l2}} sites (P=${{sp.P}} modes) · N=(${{sp.n_up}}↑, ${{sp.n_down}}↓) · bc=(${{sp.bc_x}}, ${{sp.bc_y}}) · t=${{sp.t}} · t_perp=${{tpVal}} · t'=${{sp.t_prime}} · U=${{sp.U}}`;
      }} else if (sp.family === "hubbard_1d") {{
        subEl.textContent = `family=hubbard_1d · L=${{sp.n_sites || sp.l1}} sites (P=${{sp.P}} modes) · N=(${{sp.n_up}}↑, ${{sp.n_down}}↓) · bc=${{sp.bc_x}} · t=${{sp.t}} · t'=${{sp.t_prime}} · U=${{sp.U}} · V=${{sp.V}}`;
      }} else if (sp.family === "tv_chain_1d") {{
        subEl.textContent = `family=tv_chain_1d · L=${{sp.n_sites || sp.l1}} sites · N=${{sp.n_elec}} · bc=${{sp.bc_x}} · t=${{sp.t}} · V=${{sp.V}} · V'=${{sp.V_prime}}`;
      }} else {{
        subEl.textContent = `family=${{sp.family}} · P=${{sp.P}} spins · bc=(${{sp.bc_x}}, ${{sp.bc_y}}) · J=${{sp.J}} · K=${{sp.K}} · Gamma=${{sp.Gamma}} · J3=${{sp.J3}}`;
      }}
      let html = "";
      const seenWarn = new Set();
      const addWarn = (w) => {{
        if (w && !seenWarn.has(w)) {{
          seenWarn.add(w);
          html += `<div class="warn">⚠ ${{w}}</div>`;
        }}
      }};
      ((PAYLOAD.geometry_warnings && PAYLOAD.geometry_warnings.length ? PAYLOAD.geometry_warnings : null)
        || (PAYLOAD.certificate && PAYLOAD.certificate.geometry_warnings) || []).forEach(addWarn);
      if (PAYLOAD.certificate && PAYLOAD.certificate.fock_cutoff_warning) addWarn(PAYLOAD.certificate.fock_cutoff_warning);
      if (PAYLOAD.runs) Object.values(PAYLOAD.runs).forEach(r => {{
        ((r && r.certificate && r.certificate.geometry_warnings) || []).forEach(addWarn);
        if (r && r.certificate && r.certificate.fock_cutoff_warning) addWarn(r.certificate.fock_cutoff_warning);
      }});
      if (PAYLOAD.points) PAYLOAD.points.forEach(p => Object.values(p.runs || {{}}).forEach(r => {{
        ((r && r.certificate && r.certificate.geometry_warnings) || []).forEach(addWarn);
        if (r && r.certificate && r.certificate.fock_cutoff_warning) addWarn(r.certificate.fock_cutoff_warning);
      }}));
      const gsWarn = {{}};
      const addGsWarn = (label, run) => {{
        const w = run && run.certificate && run.certificate.ground_state_warning;
        if (w) (gsWarn[w] = gsWarn[w] || []).push(label);
      }};
      if (PAYLOAD.kind === "comparison") Object.entries(PAYLOAD.runs || {{}}).forEach(([k, r]) => addGsWarn(k, r));
      else if (PAYLOAD.points) PAYLOAD.points.forEach(p => Object.entries(p.runs || {{}}).forEach(([k, r]) => addGsWarn(`${{PAYLOAD.param_name}} = ${{p.param_value}} (${{k}})`, r)));
      else addGsWarn("", PAYLOAD);
      Object.entries(gsWarn).forEach(([w, where]) => {{
        const at = where.filter(x => x).join(", ");
        html += `<div class="warn">⚠ ${{at ? at + ": " : ""}}${{w}}</div>`;
      }});
      if (PAYLOAD.kind === "comparison") {{
        const cmp = PAYLOAD.comparison;
        const is2d = (sp.family === "hubbard_2d");
        const extraHdr = isImp
          ? `<th>⟨S_f²⟩</th><th>Σ⟨S_f·s_r⟩</th><th>⟨(-1)^N⟩</th>`
          : (isBoson
              ? `<th>f_cond</th><th>K_LL</th><th>Δ_charge</th>`
              : (isSpin1
                  ? `<th>O_str^z (bulk)</th><th>|p_0 - p_1|</th><th>Δ_Haldane</th>`
                  : (is2d
                      ? `<th>Σ P_rung^conn</th><th>Σ P_rl^conn</th><th>⟨(-1)^N⟩</th>`
                      : (isFerm ? `<th>Σ P_conn(1..3)</th><th>⟨(-1)^N⟩</th>` : `<th>⟨W_p⟩</th>`))));
        const colSpan = (isImp || isBoson || isSpin1 || is2d) ? 8 : (isFerm ? 7 : 6);
        html += `<table><thead><tr><th>Solver</th><th>E / P</th><th>|ΔE| / P</th><th>Var σ_H²</th><th>Half-Cut S_EE</th>${{extraHdr}}<th>Time (s)</th></tr></thead><tbody>`;
        Object.entries(cmp.per_solver).forEach(([k, v]) => {{
          if (!v.eligible) {{
            html += `<tr><td>${{k}}</td><td colspan="${{colSpan}}" class="muted">Refused: ${{v.reason}}</td></tr>`;
          }} else {{
            const pSum = v.pair_swave_conn_nonlocal_sum ?? v.pair_triplet_pwave_conn_nonlocal_sum;
            const extraCols = isImp
              ? `<td>${{v.impurity_s2 != null ? v.impurity_s2.toFixed(5) : "—"}}</td><td>${{v.impurity_bath_singlet_sum != null ? v.impurity_bath_singlet_sum.toFixed(5) : "—"}}</td><td>${{v.fermion_parity != null ? v.fermion_parity.toFixed(5) : "—"}}</td>`
              : (isBoson
                  ? `<td>${{v.condensate_fraction != null ? v.condensate_fraction.toFixed(5) : "—"}}</td><td>${{v.luttinger_K_est != null ? v.luttinger_K_est.toFixed(5) : "—"}}</td><td>${{v.mott_charge_gap != null ? v.mott_charge_gap.toFixed(5) : "—"}}</td>`
                  : (isSpin1
                      ? `<td>${{v.string_order_bulk != null ? v.string_order_bulk.toFixed(5) : "—"}}</td><td>${{v.spt_entanglement_doublet_splitting != null ? v.spt_entanglement_doublet_splitting.toExponential(2) : "—"}}</td><td>${{v.haldane_gap != null ? v.haldane_gap.toFixed(5) : "—"}}</td>`
                      : (is2d
                          ? `<td>${{v.pair_rung_singlet_conn_nonlocal_sum != null ? v.pair_rung_singlet_conn_nonlocal_sum.toFixed(5) : "—"}}</td><td>${{v.pair_rung_leg_cross_conn_sum != null ? v.pair_rung_leg_cross_conn_sum.toFixed(5) : "—"}}</td><td>${{v.fermion_parity != null ? v.fermion_parity.toFixed(5) : "—"}}</td>`
                          : (isFerm
                              ? `<td>${{pSum != null ? pSum.toFixed(5) : "—"}}</td><td>${{v.fermion_parity != null ? v.fermion_parity.toFixed(5) : "—"}}</td>`
                              : `<td>${{v.mean_flux?.toFixed(4) ?? "—"}}</td>`))));
            html += `<tr><td>${{k}}</td><td>${{v.energy_per_spin?.toFixed(6) ?? "—"}}</td><td>${{v.abs_energy_error_per_spin?.toExponential(2) ?? "ref"}}</td><td>${{v.energy_variance?.toExponential(2) ?? "—"}}</td><td>${{(v.half_cut_entropy ?? 0).toFixed(4)}}</td>${{extraCols}}<td>${{v.elapsed_s?.toFixed(3) ?? "—"}}</td></tr>`;
          }}
        }});
        html += `</tbody></table>`;
      }} else if (PAYLOAD.certificate) {{
        const c = PAYLOAD.certificate;
        html += `<div class="mono" style="line-height:1.7"><strong>Validation Certificate:</strong> solver=${{c.solver_used}} (${{c.backend_used}}) · quality=${{c.eigenstate_quality}} · flux_conserved=${{c.plaquette_flux_conserved}} (||[H,W_p]||_HS=${{c.max_flux_commutator_hs_norm}}) · σ_H²/P²=${{c.energy_variance_per_spin2 ?? "0"}}</div>`;
      }}
      summaryEl.innerHTML = html || `<div class="mono muted">Scan points: ${{(PAYLOAD.points || []).length}} · Wall time: ${{PAYLOAD.wall_time_s ?? "—"}} s</div>`;
    }}

    canvas.addEventListener("mousemove", e => {{
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 56) / Math.max(1, rect.width - 74)));
      if (lastPlotLen > 1) {{
        hoverIdx = Math.round(frac * (lastPlotLen - 1));
        draw();
      }}
    }});
    window.addEventListener("resize", draw);
    window.addEventListener("themechange", draw);
    buildTabs();
    renderSummary();
    draw();
  </script>
</body>
</html>
"""
