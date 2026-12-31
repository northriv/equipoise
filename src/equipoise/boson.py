# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
1D Extended Bose-Hubbard Model, Penrose-Onsager Quasi-BEC 1-RDM Diagnostics,
and Tomonaga-Luttinger Liquid / Analytical Bosonization Cross-Validation
============================================================================

Builds on `LocalHilbertSpace.boson(n_max)` (`d = n_max + 1 >= 2`) and exact sparse
Finite-State-Automaton Matrix Product Operators (`LocalOperatorMPO`) to solve the
1D extended Bose-Hubbard chain across hard-core (`n_max = 1`) and soft-core (`n_max >= 2`)
regimes:

    H = -t sum_{<ij>} (b_i^dag b_j + b_j^dag b_i)
        + (U / 2) sum_{i=0}^{L-1} n_i (n_i - 1)
        + V sum_{<ij>} n_i n_j
        - mu sum_{i=0}^{L-1} n_i

Key Capabilities & Physical Diagnostics:
1. Bipartite `(L_A, L_B)` Canonical `U(1)_N` Sector-Projected Lanczos ED (`exact_sector_ed`):
   - Real-symmetric matrix-free block-Kronecker Lanczos solver up to `dim_sector <= 650,000`
     (e.g., `L = 10..11` unit-filling soft-core bosons at `n_max = 3` in `4^{11} = 4.19M` Fock
     space, or `L = 20` half-filled hard-core bosons in `2^{20} = 1.05M` space).
   - Evaluates the full `L x L` Hermitian 1-body reduced density matrix (1-RDM)
     `rho^{(1)}_{ij} = <b_i^dag b_j>` via an exact `N -> N - 1` Gram contraction
     `Phi @ Phi^T` (`Phi_i = b_i |psi_0>`), guaranteeing positive-semidefiniteness and
     `Tr(rho^{(1)}) = N_boson`.
2. Sparse FSA-MPO 2-Site DMRG (`run_bose_hubbard_mps`):
   - Scales to `L <= 64` sites with `O(1)`-channel quadratic `U(1)_N` particle-number
     targeting `Lambda * (sum_i n_i - N_boson)^2` and exact `O(L)` `<H^2> - <H>^2`
     variance certification on the unpenalized physical Hamiltonian.
3. Penrose-Onsager BEC / 1D Quasi-Condensate & Bosonization Suite:
   - Penrose-Onsager leading natural-orbital eigenvalue `condensate_eigenvalue = lambda_max(rho^{(1)})`
     and `condensate_fraction = lambda_max / N_boson` [Penrose & Onsager, Phys. Rev. 104, 576 (1956)],
   - Momentum distribution `n(k)` (`n_k0 = n(k = 0)` coherent zero-momentum peak),
   - Canonical Mott charge gap `mott_charge_gap = E_0(N + 1) + E_0(N - 1) - 2 E_0(N)`
     across the 1D Berezinskii-Kosterlitz-Thouless Superfluid-to-Mott transition
     `(U / t)_c ~ 3.37` at unit filling [Fisher et al., PRB 40, 546 (1989);
     Kühner, White & Monien, PRB 61, 12474 (2000), arXiv:cond-mat/9906019],
   - Long-wavelength Tomonaga-Luttinger liquid parameter `luttinger_K_est` extracted from
     the static density structure factor `S_n(q) -> (K_LL / (2*pi)) |q|` [Haldane, PRL 47, 1840 (1981)],
     cross-checked against the exact analytical Bethe-ansatz XXZ bosonization formula
     `K_LL = pi / [2 (pi - arccos(V / (2t)))]` in the hard-core boson limit (`n_max = 1`, `n_bar = 1/2`),
   - Fock-cutoff occupation audit `max_cutoff_occupancy_prob = max_i <P_{i, n_max}>`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .lattice_graph_components import EXTRA_HOPPING, connected_groups
from .spin1 import (
    MAX_LOCAL_SECTOR_ED_DIM,
    LocalHilbertSpace,
    LocalOperatorMPO,
    canonicalize_mps_right,
    mps_schmidt_spectrum_at_cut,
    run_local_dmrg_mps,
)
from .stm import start_state_run


@dataclass
class _BosonHalfBasis:
    """Enumeration of occupation-truncated bosonic configurations on `n_sub` sites."""

    n_sub: int
    n_max: int
    max_total_charge: int
    digits: np.ndarray  # (n_states, n_sub) int8
    charges: np.ndarray  # (n_states,) int32
    keys: np.ndarray  # (n_states,) int64 base-(n_max+1) encoded integer keys
    strides: np.ndarray  # (n_sub,) int64
    states_by_q: Dict[int, np.ndarray]  # q -> 1D int32 array of state indices in [0, n_states)
    flat_lookup: np.ndarray | None  # if d^n_sub <= 300_000: key -> state_idx, else None
    dict_lookup: Dict[int, int] | None

    def lookup_state(self, key: int) -> int:
        if self.flat_lookup is not None:
            return int(self.flat_lookup[key])
        assert self.dict_lookup is not None
        return self.dict_lookup.get(int(key), -1)


def _build_boson_half_basis(n_sub: int, n_max: int, max_total_charge: int) -> _BosonHalfBasis:
    d = int(n_max) + 1
    strides = np.array([d ** (n_sub - 1 - p) for p in range(n_sub)], dtype=np.int64)
    full_pow = int(d ** n_sub)
    q_cap = min(int(max_total_charge), n_sub * n_max)

    if full_pow <= 300_000:
        keys_all = np.arange(full_pow, dtype=np.int64)
        dig_all = np.zeros((full_pow, n_sub), dtype=np.int8)
        rem = keys_all.copy()
        for p in range(n_sub - 1, -1, -1):
            dig_all[:, p] = (rem % d).astype(np.int8)
            rem //= d
        q_all = np.sum(dig_all, axis=1, dtype=np.int32)
        mask = q_all <= q_cap
        sel_keys = keys_all[mask]
        sel_dig = dig_all[mask]
        sel_q = q_all[mask]
        flat_lu = np.full(full_pow, -1, dtype=np.int32)
        flat_lu[sel_keys] = np.arange(len(sel_keys), dtype=np.int32)
        dict_lu = None
    else:
        rows_dig: List[List[int]] = []
        rows_q: List[int] = []
        rows_key: List[int] = []
        cur = [0] * n_sub

        def _rec(pos: int, q_so_far: int, key_so_far: int) -> None:
            if pos == n_sub:
                rows_dig.append(cur.copy())
                rows_q.append(q_so_far)
                rows_key.append(key_so_far)
                return
            lim = min(n_max, q_cap - q_so_far)
            st = int(strides[pos])
            for occ in range(lim + 1):
                cur[pos] = occ
                _rec(pos + 1, q_so_far + occ, key_so_far + occ * st)

        _rec(0, 0, 0)
        sel_dig = np.asarray(rows_dig, dtype=np.int8)
        sel_q = np.asarray(rows_q, dtype=np.int32)
        sel_keys = np.asarray(rows_key, dtype=np.int64)
        flat_lu = None
        dict_lu = {int(k): i for i, k in enumerate(sel_keys)}

    by_q: Dict[int, np.ndarray] = {}
    for q in range(q_cap + 1):
        idx_q = np.flatnonzero(sel_q == q).astype(np.int32)
        if len(idx_q) > 0:
            by_q[q] = idx_q

    return _BosonHalfBasis(
        n_sub=n_sub,
        n_max=n_max,
        max_total_charge=q_cap,
        digits=sel_dig,
        charges=sel_q,
        keys=sel_keys,
        strides=strides,
        states_by_q=by_q,
        flat_lookup=flat_lu,
        dict_lookup=dict_lu,
    )


class BoseHubbardChain:
    """
    1D Extended Bose-Hubbard Model on `L` sites with local occupation cutoff `n_max` (`d = n_max + 1`):
      H = -t sum_{<ij>} (b_i^dag b_j + b_j^dag b_i)
          + (U / 2) sum_i n_i (n_i - 1)
          + V sum_{<ij>} n_i n_j
          - mu sum_i n_i
    """

    def __init__(
        self,
        n_sites: int = 8,
        *,
        bc: str = "open",
        n_max: int = 3,
        n_bosons: int | None = None,
        t: float = 1.0,
        U: float = 2.0,
        V: float = 0.0,
        mu: float = 0.0,
    ) -> None:
        if n_sites < 2:
            raise ValueError(f"BoseHubbardChain requires n_sites >= 2, got {n_sites}")
        if n_max < 1:
            raise ValueError(f"BoseHubbardChain requires n_max >= 1, got {n_max}")
        self.n_sites = int(n_sites)
        self.periodic = bc.strip().lower() in ("periodic", "torus", "pbc", "ring") and self.n_sites > 2  # two sites share one bond
        self.bc = "periodic" if self.periodic else "open"
        self.n_max = int(n_max)
        if n_bosons is None:
            default_nb = (self.n_sites // 2) if (self.n_max == 1) else self.n_sites
            self.n_bosons = int(default_nb)
        else:
            self.n_bosons = int(n_bosons)
        if self.n_bosons < 0 or self.n_bosons > self.n_sites * self.n_max:
            raise ValueError(
                f"n_bosons = {self.n_bosons} outside feasible [0, L * n_max] = [0, {self.n_sites * self.n_max}]"
            )
        self.t = float(t)
        self.U = float(U)
        self.V = float(V)
        self.mu = float(mu)

        self.local_space = LocalHilbertSpace.boson(self.n_max)
        self.spaces = tuple(self.local_space for _ in range(self.n_sites))

    @property
    def local_dim(self) -> int:
        return self.n_max + 1

    @property
    def filling(self) -> float:
        return float(self.n_bosons) / float(self.n_sites)

    @property
    def is_unit_integer_filling(self) -> bool:
        return self.n_bosons > 0 and (self.n_bosons % self.n_sites == 0) and (self.n_bosons // self.n_sites < self.n_max)

    @staticmethod
    def restricted_sector_dim(n_sites: int, n_bosons: int, n_max: int) -> int:
        """Exact canonical sector dimension `|{n in {0..n_max}^L : sum_i n_i == n_bosons}|`."""
        if n_bosons < 0 or n_bosons > n_sites * n_max:
            return 0
        dp = [0] * (n_bosons + 1)
        dp[0] = 1
        for _ in range(n_sites):
            nxt = [0] * (n_bosons + 1)
            running = 0
            for q in range(n_bosons + 1):
                running += dp[q]
                if q - (n_max + 1) >= 0:
                    running -= dp[q - (n_max + 1)]
                nxt[q] = running
            dp = nxt
        return int(dp[n_bosons])

    @property
    def sector_dimension(self) -> int:
        return self.restricted_sector_dim(self.n_sites, self.n_bosons, self.n_max)

    def bonds(self) -> List[Tuple[int, int]]:
        b = [(i, i + 1) for i in range(self.n_sites - 1)]
        if self.periodic:
            b.append((0, self.n_sites - 1))
        return b

    def charge_components(self) -> List[List[int]]:
        """Groups of sites connected by hopping; the particle number of each group is conserved."""
        return connected_groups(self.n_sites, self.bonds() if abs(self.t) > 1e-15 else [])

    def onsite_operator_dxd(self, *, include_mu: bool = True) -> np.ndarray:
        nn1 = self.local_space.op("n_n_minus_1")
        n_op = self.local_space.op("n")
        h1 = 0.5 * self.U * nn1
        if include_mu and abs(self.mu) > 0.0:
            h1 = h1 - self.mu * n_op
        return 0.5 * (h1 + h1.conj().T)

    def bond_operator_d2xd2(self) -> np.ndarray:
        b = self.local_space.op("b")
        bdag = self.local_space.op("bdag")
        n_op = self.local_space.op("n")
        h2 = -self.t * (np.kron(bdag, b) + np.kron(b, bdag))
        if abs(self.V) > 0.0:
            h2 = h2 + self.V * np.kron(n_op, n_op)
        return 0.5 * (h2 + h2.conj().T)

    def dense_hamiltonian_full_fock(self, *, include_mu: bool = True) -> np.ndarray:
        """Explicit `(n_max + 1)^L x (n_max + 1)^L` dense real-symmetric matrix for small-`L` unit tests."""
        d = self.local_dim
        dim = int(d ** self.n_sites)
        if dim > 6561:
            raise ValueError(f"dense_hamiltonian_full_fock restricted to d^L <= 6561 (got {d}^{self.n_sites} = {dim})")
        h = np.zeros((dim, dim), dtype=np.float64)
        id1 = np.eye(d, dtype=np.float64)
        h1 = np.real(self.onsite_operator_dxd(include_mu=include_mu)).astype(np.float64)
        if float(np.linalg.norm(h1)) > 0.0:
            for site in range(self.n_sites):
                op = np.array([[1.0]], dtype=np.float64)
                for k in range(self.n_sites):
                    op = np.kron(op, h1 if k == site else id1)
                h += op
        b_op = np.real(self.local_space.op("b")).astype(np.float64)
        bdag_op = np.real(self.local_space.op("bdag")).astype(np.float64)
        n_op = np.real(self.local_space.op("n")).astype(np.float64)
        for i, j in self.bonds():
            for oa, ob, coeff in [(bdag_op, b_op, -self.t), (b_op, bdag_op, -self.t), (n_op, n_op, self.V)]:
                if abs(coeff) == 0.0:
                    continue
                op = np.array([[1.0]], dtype=np.float64)
                for k in range(self.n_sites):
                    op = np.kron(op, oa if k == i else (ob if k == j else id1))
                h += coeff * op
        return 0.5 * (h + h.T)

    def build_mpo(
        self,
        *,
        u1_penalty_weight: float = 0.0,
        n_target: int | None = None,
        include_mu: bool = True,
    ) -> LocalOperatorMPO:
        h1_mat = self.onsite_operator_dxd(include_mu=include_mu)
        onsite = {i: h1_mat for i in range(self.n_sites)} if float(np.linalg.norm(h1_mat)) > 0.0 else {}
        h2_mat = self.bond_operator_d2xd2()
        two_site = [(i, j, h2_mat) for i, j in sorted(self.bonds())] if float(np.linalg.norm(h2_mat)) > 0.0 else []
        q_targ = (self.n_bosons if n_target is None else int(n_target)) if u1_penalty_weight > 0.0 else None
        return LocalOperatorMPO.build(
            self.spaces,
            onsite,
            two_site,
            u1_penalty_weight=u1_penalty_weight if q_targ is not None else 0.0,
            u1_target_charge_int=q_targ,
        )

    def analytical_bosonization(self) -> Dict[str, Any]:
        """
        Returns analytical Tomonaga-Luttinger / Bethe-ansatz or weak-coupling Bogoliubov
        bosonization benchmarks when applicable to the current microscopic parameters.
        """
        if self.n_max == 1 and (2 * self.n_bosons == self.n_sites) and abs(self.t) > 1e-14:
            delta_xxz = self.V / (2.0 * abs(self.t))
            if -1.0 < delta_xxz <= 1.0:
                aco = math.acos(max(-1.0, min(1.0, delta_xxz)))
                k_bethe = math.pi / (2.0 * (math.pi - aco))
                v_s = abs(self.t) * (math.pi * math.sin(aco) / aco) if aco > 1e-12 else (math.pi * abs(self.t))
                return {
                    "regime": "exact_bethe_ansatz_xxz_hard_core_boson",
                    "delta_xxz": round(delta_xxz, 10),
                    "luttinger_K_analytic": round(k_bethe, 10),
                    "sound_velocity_analytic": round(v_s, 10),
                    "one_body_decay_exponent": round(1.0 / (2.0 * k_bethe), 10),
                }
            if delta_xxz > 1.0:
                return {
                    "regime": "gapped_cdw_ising_insulator (V > 2|t|)",
                    "delta_xxz": round(delta_xxz, 10),
                    "luttinger_K_analytic": None,
                    "sound_velocity_analytic": None,
                    "one_body_decay_exponent": None,
                }
            return {
                "regime": "phase_separated_ferromagnetic_cluster (V <= -2|t|)",
                "delta_xxz": round(delta_xxz, 10),
                "luttinger_K_analytic": None,
                "sound_velocity_analytic": None,
                "one_body_decay_exponent": None,
            }

        if self.n_max >= 2 and self.U > 1e-12 and abs(self.V) < 1e-12 and abs(self.t) > 1e-14 and self.n_bosons > 0:
            n_bar = self.filling
            k_bog = math.pi * math.sqrt(2.0 * n_bar * abs(self.t) / self.U)
            v_bog = math.sqrt(2.0 * n_bar * abs(self.t) * self.U)
            q1 = (2.0 * math.pi / float(self.n_sites)) if self.periodic else (math.pi / float(self.n_sites + 1))
            eps1 = 2.0 * abs(self.t) * (1.0 - math.cos(q1))
            s_bog_q1 = n_bar * math.sqrt(eps1 / (eps1 + 2.0 * n_bar * self.U))
            k_bog_q1 = (2.0 * math.pi / q1) * s_bog_q1
            return {
                "regime": "weak_coupling_bogoliubov_reference (valid for U/t << 1)",
                "luttinger_K_analytic": None,
                "luttinger_K_bogoliubov": round(k_bog, 10),
                "luttinger_K_bogoliubov_finite_q1": round(k_bog_q1, 10),
                "sound_velocity_bogoliubov": round(v_bog, 10),
                "bkt_unit_filling_critical_K": 2.0 if self.is_unit_integer_filling else None,
            }

        return {
            "regime": "general_interacting_boson_chain",
            "luttinger_K_analytic": None,
        }

    def _package_boson_observables(
        self,
        rho1: np.ndarray,
        nn_mat: np.ndarray,
        cutoff_probs: Sequence[float],
    ) -> Dict[str, Any]:
        """
        Computes Penrose-Onsager 1-RDM condensate fraction, momentum distribution `n(k)`,
        connected density structure factor `S_n(q)`, CDW order, and Tomonaga-Luttinger `K_LL`.
        """
        n = self.n_sites
        rho_h = 0.5 * (rho1 + rho1.conj().T)
        local_n = np.real(np.diag(rho_h)).astype(np.float64)
        n_tot_exp = float(np.sum(local_n))
        n_tot_var = max(0.0, float(np.real(np.sum(nn_mat)) - n_tot_exp * n_tot_exp))
        onsite_var = float(np.mean(np.maximum(0.0, np.real(np.diag(nn_mat)) - local_n * local_n)))

        evals_1rdm, evecs_1rdm = np.linalg.eigh(rho_h)
        order = np.argsort(evals_1rdm)[::-1]
        nat_occ = np.maximum(0.0, np.real(evals_1rdm[order]))
        cond_eval = float(nat_occ[0]) if (len(nat_occ) > 0 and n_tot_exp > 1e-14) else 0.0
        cond_frac = (cond_eval / n_tot_exp) if n_tot_exp > 1e-14 else 0.0
        cond_orb = (np.abs(evecs_1rdm[:, order[0]]) ** 2).astype(np.float64) if len(nat_occ) > 0 else np.zeros(n)

        conn_nn = np.real(nn_mat) - np.outer(local_n, local_n)
        idx_j = np.arange(n, dtype=np.float64)
        diff_jl = idx_j[:, None] - idx_j[None, :]

        n_mom = n // 2 + 1
        mom_over_pi: List[float] = []
        n_k_list: List[float] = []
        sn_q_list: List[float] = []
        for m in range(n_mom):
            q_val = 2.0 * math.pi * float(m) / float(n)
            mom_over_pi.append(2.0 * float(m) / float(n))
            phase = np.exp(-1.0j * q_val * diff_jl)
            nk_m = float(np.real(np.sum(phase * rho_h)) / float(n))
            sn_m = float(np.real(np.sum(np.cos(q_val * diff_jl) * conn_nn)) / float(n))
            n_k_list.append(max(0.0, nk_m))
            sn_q_list.append(max(0.0, sn_m))

        stag_sign = np.where(((np.arange(n)[:, None] - np.arange(n)[None, :]) & 1) != 0, -1.0, 1.0)
        cdw_sf = max(0.0, float(np.sum(stag_sign * conn_nn)) / float(n * n))

        if self.periodic:
            # S_n(q_1 = 2*pi/L) = (K_LL / (2*pi)) * (2*pi/L) => K_LL = L * S_n(2*pi/L)
            k_ll_est = float(n) * sn_q_list[1] if len(sn_q_list) > 1 else 0.0
        else:
            # Exact open-box Dirichlet standing-wave estimator: equals 1 identically at K_LL = 1 for all L >= 2
            w_obc = 2.0 * np.cos(math.pi * (idx_j + 1.0) / float(n + 1))
            k_ll_est = max(0.0, float(w_obc @ conn_nn @ w_obc))

        max_r = (n // 2) if self.periodic else (n - 1)
        distances = list(range(max_r + 1))
        g1_corr: List[float] = []
        d_conn_corr: List[float] = []
        for r in distances:
            if r == 0:
                g1_corr.append(float(np.mean(local_n)))
                d_conn_corr.append(onsite_var)
                continue
            if self.periodic:
                vals_g1 = [float(np.real(rho_h[i, (i + r) % n])) for i in range(n)]
                vals_dc = [float(conn_nn[i, (i + r) % n]) for i in range(n)]
            else:
                vals_g1 = [float(np.real(rho_h[i, i + r])) for i in range(n - r)]
                vals_dc = [float(conn_nn[i, i + r]) for i in range(n - r)]
            g1_corr.append(float(np.mean(vals_g1)))
            d_conn_corr.append(float(np.mean(vals_dc)))

        c_probs = [float(x) for x in cutoff_probs]
        ana_bos = self.analytical_bosonization()
        k_ana = ana_bos.get("luttinger_K_analytic")
        k_abs_err = abs(k_ll_est - float(k_ana)) if k_ana is not None else None
        if len(d_conn_corr) >= 3:
            stag_bulk = float(
                np.mean([((-1.0 if (r & 1) else 1.0) * d_conn_corr[r]) for r in range(2, len(d_conn_corr))])
            )
        elif len(d_conn_corr) == 2:
            stag_bulk = -float(d_conn_corr[1])
        else:
            stag_bulk = 0.0

        return {
            "local_density": [float(x) for x in local_n],
            "n_bosons_expectation": n_tot_exp,
            "filling": self.filling,
            "particle_number_variance": n_tot_var,
            "onsite_number_variance": onsite_var,
            "cutoff_occupancy_profile": c_probs,
            "max_cutoff_occupancy_prob": max(c_probs) if c_probs else 0.0,
            "mean_cutoff_occupancy_prob": float(np.mean(c_probs)) if c_probs else 0.0,
            "condensate_eigenvalue": cond_eval,
            "condensate_fraction": cond_frac,
            "natural_orbital_occupations": [float(x) for x in nat_occ[: min(16, len(nat_occ))]],
            "condensate_orbital_density": [float(x) for x in cond_orb],
            "momenta_over_pi": mom_over_pi,
            "momentum_distribution": n_k_list,
            "n_k0": n_k_list[0],
            "n_k0_fraction": (n_k_list[0] / n_tot_exp) if n_tot_exp > 1e-14 else 0.0,
            "density_structure_factor": sn_q_list,
            "cdw_structure_factor": cdw_sf,
            "staggered_density_bulk": stag_bulk,
            "luttinger_K_est": k_ll_est,
            "luttinger_K_analytic": k_ana,
            "luttinger_K_abs_error": k_abs_err,
            "analytical_bosonization": ana_bos,
            "distances": distances,
            "one_body_corr": g1_corr,
            "density_corr_conn": d_conn_corr,
        }

    def _classify_boson_regime(self, obs: Mapping[str, Any]) -> str:
        if self.n_bosons == 0 or self.n_bosons == self.n_sites * self.n_max:
            return "band_or_vacuum_insulator"
        if abs(self.U) < 1e-12 and abs(self.V) < 1e-12 and self.n_max >= max(2, self.n_bosons):
            return "ideal_bec_condensate"
        stag_bulk = float(obs.get("staggered_density_bulk", 0.0))
        k_est = float(obs.get("luttinger_K_est", 1.0))
        mott_gap = obs.get("mott_charge_gap")
        onsite_var = float(obs.get("onsite_number_variance", 1.0))
        if self.n_max == 1 and 2 * self.n_bosons == self.n_sites and self.V > 2.0 * abs(self.t) + 1.0e-9:
            # Hard core at half filling = XXZ chain with Delta = V / (2 |t|) > 1: charge-density wave, also on an open chain
            # whose ends let the domain wall move (small staggered density of a finite chain)
            return "cdw_insulator"
        if self.V > 1e-12 and stag_bulk > 0.075 and (
            (self.n_max == 1 and self.V > 2.0 * abs(self.t) + 1e-9)
            or (self.n_max >= 2 and (k_est < 0.55 or (mott_gap is not None and float(mott_gap) > 0.35 * max(1e-6, abs(self.t)))))
        ):
            return "cdw_insulator"
        if self.is_unit_integer_filling:
            if mott_gap is not None and float(mott_gap) > 0.35 * max(1e-6, abs(self.t)):
                if k_est < 1.85 and onsite_var < 0.35 * self.filling:
                    return "mott_insulator"
            elif self.U > 3.4 * abs(self.t) and onsite_var < 0.30 * self.filling and k_est < 1.65:
                return "mott_insulator"
        return "tomonaga_luttinger_superfluid"

    def evaluate_mps_observables(self, mps_tensors: Sequence[np.ndarray]) -> Dict[str, Any]:
        """Evaluates exact 1-RDM, density structure factor, and cutoff probabilities on an MPS in O(L^2 chi^3 d)."""
        mps = canonicalize_mps_right(mps_tensors)
        n = self.n_sites
        b_op = self.local_space.op("b")
        bdag_op = self.local_space.op("bdag")
        n_op = self.local_space.op("n")
        n2_op = n_op @ n_op
        p_cut = np.zeros((self.local_dim, self.local_dim), dtype=np.complex128)
        p_cut[self.n_max, self.n_max] = 1.0

        def step_op(env: np.ndarray, ak: np.ndarray, op: np.ndarray | None = None) -> np.ndarray:
            t1 = np.tensordot(env, ak.conj(), axes=([0], [0]))  # (k_l, s_out, b_r)
            if op is not None:
                t_op = np.tensordot(t1, op, axes=([1], [0]))  # (k_l, b_r, s_in)
                return np.tensordot(t_op, ak, axes=([0, 2], [0, 1]))
            return np.tensordot(t1, ak, axes=([0, 1], [0, 1]))

        l_id: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)]
        for k in range(n):
            l_id.append(step_op(l_id[k], mps[k], None))

        rho1 = np.zeros((n, n), dtype=np.complex128)
        nn_mat = np.zeros((n, n), dtype=np.float64)
        cutoff_probs: List[float] = []

        for i in range(n):
            ni = float(np.real(np.trace(step_op(l_id[i], mps[i], n_op))))
            n2i = float(np.real(np.trace(step_op(l_id[i], mps[i], n2_op))))
            pci = max(0.0, float(np.real(np.trace(step_op(l_id[i], mps[i], p_cut)))))
            rho1[i, i] = ni
            nn_mat[i, i] = n2i
            cutoff_probs.append(pci)

            env_bdag = step_op(l_id[i], mps[i], bdag_op)
            env_n = step_op(l_id[i], mps[i], n_op)
            for j in range(i + 1, n):
                c_1rdm = complex(np.trace(step_op(env_bdag, mps[j], b_op)))
                c_nn = float(np.real(np.trace(step_op(env_n, mps[j], n_op))))
                rho1[i, j] = c_1rdm
                rho1[j, i] = c_1rdm.conjugate()
                nn_mat[i, j] = nn_mat[j, i] = c_nn
                if j < n - 1:
                    env_bdag = step_op(env_bdag, mps[j], None)
                    env_n = step_op(env_n, mps[j], None)

        return self._package_boson_observables(rho1, nn_mat, cutoff_probs)

    def _solve_bipartite_sector_lanczos(
        self,
        n_target: int,
        hb_a: _BosonHalfBasis,
        hb_b: _BosonHalfBasis,
        *,
        include_mu: bool = True,
        compute_intra_gap: bool = False,
        max_iter: int = 180,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Real-symmetric bipartite `(L_A, L_B)` canonical `N = n_target` Lanczos eigensolver.
        """
        blocks: List[Tuple[int, int, np.ndarray, np.ndarray, int, int]] = []
        off = 0
        for qa, idx_a in sorted(hb_a.states_by_q.items()):
            qb = n_target - qa
            idx_b = hb_b.states_by_q.get(qb)
            if idx_b is None or len(idx_b) == 0:
                continue
            sz = int(len(idx_a)) * int(len(idx_b))
            blocks.append((qa, qb, idx_a, idx_b, off, off + sz))
            off += sz

        tot_dim = off
        if tot_dim <= 0:
            raise ValueError(f"Empty Bose-Hubbard canonical sector n_bosons = {n_target}")
        if tot_dim > MAX_LOCAL_SECTOR_ED_DIM:
            raise ValueError(
                f"Bose-Hubbard sector dimension {tot_dim:,d} exceeds MAX_LOCAL_SECTOR_ED_DIM = {MAX_LOCAL_SECTOR_ED_DIM:,d}"
            )

        rank_a = np.full(len(hb_a.keys), -1, dtype=np.int32)
        rank_b = np.full(len(hb_b.keys), -1, dtype=np.int32)
        blk_by_qa: Dict[int, int] = {}
        for bi, (qa, _, idx_a, idx_b, _, _) in enumerate(blocks):
            blk_by_qa[qa] = bi
            rank_a[idx_a] = np.arange(len(idx_a), dtype=np.int32)
            rank_b[idx_b] = np.arange(len(idx_b), dtype=np.int32)

        mu_eff = self.mu if include_mu else 0.0
        merged_bonds: Dict[Tuple[int, int], float] = {}
        for i, j in self.bonds():
            key = (min(i, j), max(i, j))
            merged_bonds[key] = merged_bonds.get(key, 0.0) + 1.0

        def build_half_ops(
            hb: _BosonHalfBasis,
            site_off: int,
        ) -> Tuple[np.ndarray, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
            n_st = len(hb.keys)
            diag_h = np.zeros(n_st, dtype=np.float64)
            dig_f = hb.digits.astype(np.float64)
            if abs(self.U) > 0.0:
                diag_h += 0.5 * self.U * np.sum(dig_f * (dig_f - 1.0), axis=1)
            if abs(mu_eff) > 0.0:
                diag_h -= mu_eff * np.sum(dig_f, axis=1)

            hop_by_q: Dict[int, Tuple[List[int], List[int], List[float]]] = {}
            for (i_g, j_g), mult in merged_bonds.items():
                if not (site_off <= i_g < site_off + hb.n_sub and site_off <= j_g < site_off + hb.n_sub):
                    continue
                pi = i_g - site_off
                pj = j_g - site_off
                if abs(self.V) > 0.0:
                    diag_h += (mult * self.V) * dig_f[:, pi] * dig_f[:, pj]
                if abs(self.t) > 0.0:
                    for qa, idx_sub in hb.states_by_q.items():
                        # Ensure idx_sub participates in at least one active sector block
                        # by checking rank array >= 0 when used below
                        ni_arr = hb.digits[idx_sub, pi]
                        nj_arr = hb.digits[idx_sub, pj]
                        # Hop j -> i: b_i^dag b_j
                        m1 = (nj_arr >= 1) & (ni_arr < self.n_max)
                        # Hop i -> j: b_j^dag b_i
                        m2 = (ni_arr >= 1) & (nj_arr < self.n_max)
                        for mask_dir, src_p, dst_p in ((m1, pj, pi), (m2, pi, pj)):
                            if not np.any(mask_dir):
                                continue
                            src_states = idx_sub[mask_dir]
                            n_src = hb.digits[src_states, src_p].astype(np.float64)
                            n_dst = hb.digits[src_states, dst_p].astype(np.float64)
                            new_keys = hb.keys[src_states] - hb.strides[src_p] + hb.strides[dst_p]
                            if hb.flat_lookup is not None:
                                dst_states = hb.flat_lookup[new_keys]
                            else:
                                assert hb.dict_lookup is not None
                                dst_states = np.array([hb.dict_lookup[int(k)] for k in new_keys], dtype=np.int32)
                            amps = (-mult * self.t) * np.sqrt(n_src * (n_dst + 1.0))
                            rec = hop_by_q.setdefault(qa, ([], [], []))
                            rec[0].extend(dst_states.tolist())
                            rec[1].extend(src_states.tolist())
                            rec[2].extend(amps.tolist())

            packed_hops: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for qa, (d_l, s_l, a_l) in hop_by_q.items():
                packed_hops[qa] = (
                    np.asarray(d_l, dtype=np.int32),
                    np.asarray(s_l, dtype=np.int32),
                    np.asarray(a_l, dtype=np.float64),
                )
            return diag_h, packed_hops

        diag_a, hops_a = build_half_ops(hb_a, 0)
        diag_b, hops_b = build_half_ops(hb_b, hb_a.n_sub)

        # Cross-half bonds (i < L_A <= j)
        cross_bonds = [
            (i_g, j_g - hb_a.n_sub, mult)
            for (i_g, j_g), mult in merged_bonds.items()
            if i_g < hb_a.n_sub <= j_g
        ]

        # Precompute cross-half hopping tables per (cross_bond, qa)
        # Direction +1: b_i^dag b_j (qa -> qa + 1, qb -> qb - 1)
        # Direction -1: b_i b_j^dag (qa -> qa - 1, qb -> qb + 1)
        cross_hop_plus: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for pi, pj_b, mult in cross_bonds:
            if abs(self.t) == 0.0:
                continue
            for bi, (qa, qb, idx_a, idx_b, _, _) in enumerate(blocks):
                bi_p1 = blk_by_qa.get(qa + 1)
                if bi_p1 is None:
                    continue
                # A: b_pi^dag maps idx_a (qa) -> idx_a_p1 (qa + 1)
                ni_a = hb_a.digits[idx_a, pi]
                ma = ni_a < self.n_max
                if not np.any(ma):
                    continue
                # B: b_{pj_b} maps idx_b (qb) -> idx_b_m1 (qb - 1)
                nj_b = hb_b.digits[idx_b, pj_b]
                mb = nj_b >= 1
                if not np.any(mb):
                    continue
                ra_src = np.flatnonzero(ma).astype(np.int32)
                keys_a_dst = hb_a.keys[idx_a[ra_src]] + hb_a.strides[pi]
                st_a_dst = (
                    hb_a.flat_lookup[keys_a_dst]
                    if hb_a.flat_lookup is not None
                    else np.array([hb_a.dict_lookup[int(k)] for k in keys_a_dst], dtype=np.int32)  # type: ignore[index]
                )
                ra_dst = rank_a[st_a_dst]
                amp_a = np.sqrt(hb_a.digits[idx_a[ra_src], pi].astype(np.float64) + 1.0)

                rb_src = np.flatnonzero(mb).astype(np.int32)
                keys_b_dst = hb_b.keys[idx_b[rb_src]] - hb_b.strides[pj_b]
                st_b_dst = (
                    hb_b.flat_lookup[keys_b_dst]
                    if hb_b.flat_lookup is not None
                    else np.array([hb_b.dict_lookup[int(k)] for k in keys_b_dst], dtype=np.int32)  # type: ignore[index]
                )
                rb_dst = rank_b[st_b_dst]
                amp_b = np.sqrt(hb_b.digits[idx_b[rb_src], pj_b].astype(np.float64))

                cross_hop_plus.append((bi, bi_p1, ra_src, ra_dst, amp_a, rb_src, rb_dst, amp_b, -mult * self.t))

        def matvec(v: np.ndarray) -> np.ndarray:
            out = np.zeros_like(v)
            for bi, (qa, qb, idx_a, idx_b, o0, o1) in enumerate(blocks):
                na, nb = len(idx_a), len(idx_b)
                psi_q = v[o0:o1].reshape(na, nb)
                out_q = out[o0:o1].reshape(na, nb)
                # 1. Intra-half diagonals
                out_q += diag_a[idx_a, None] * psi_q + psi_q * diag_b[None, idx_b]
                # 2. Cross-half V n_i n_j diagonal
                if abs(self.V) > 0.0:
                    for pi, pj_b, mult in cross_bonds:
                        na_vec = hb_a.digits[idx_a, pi].astype(np.float64)
                        nb_vec = hb_b.digits[idx_b, pj_b].astype(np.float64)
                        out_q += (mult * self.V) * (na_vec[:, None] * psi_q * nb_vec[None, :])
                # 3. Intra-A hopping
                ha = hops_a.get(qa)
                if ha is not None:
                    d_st, s_st, amps = ha
                    np.add.at(out_q, rank_a[d_st], amps[:, None] * psi_q[rank_a[s_st], :])
                # 4. Intra-B hopping
                hb = hops_b.get(qb)
                if hb is not None:
                    d_st, s_st, amps = hb
                    # Accumulate along columns via transpose view
                    np.add.at(out_q.T, rank_b[d_st], amps[:, None] * psi_q.T[rank_b[s_st], :])

            # 5. Cross-half hopping (both b_i^dag b_j and Hermitian adjoint b_i b_j^dag!)
            for bi, bi_p1, ra_s, ra_d, aa, rb_s, rb_d, ab, coeff in cross_hop_plus:
                _, _, ia0, ib0, o0, o1 = blocks[bi]
                _, _, ia1, ib1, p0, p1 = blocks[bi_p1]
                psi0 = v[o0:o1].reshape(len(ia0), len(ib0))
                psi1 = v[p0:p1].reshape(len(ia1), len(ib1))
                out0 = out[o0:o1].reshape(len(ia0), len(ib0))
                out1 = out[p0:p1].reshape(len(ia1), len(ib1))

                # Forward: (bi -> bi_p1)
                sub0 = (aa[:, None] * psi0[ra_s[:, None], rb_s[None, :]]) * ab[None, :]
                tmp1 = np.zeros((len(ra_d), len(ib1)), dtype=np.float64)
                tmp1[:, rb_d] = coeff * sub0
                out1[ra_d, :] += tmp1

                # Adjoint: (bi_p1 -> bi)
                sub1 = (aa[:, None] * psi1[ra_d[:, None], rb_d[None, :]]) * ab[None, :]
                tmp0 = np.zeros((len(ra_s), len(ib0)), dtype=np.float64)
                tmp0[:, rb_s] = coeff * sub1
                out0[ra_s, :] += tmp0

            return out

        if tot_dim <= 64:
            h_small = np.column_stack([matvec(np.eye(tot_dim, dtype=np.float64)[:, c]) for c in range(tot_dim)])
            h_small = 0.5 * (h_small + h_small.T)
            evals, evecs = np.linalg.eigh(h_small)
            e0 = float(evals[0])
            psi0 = evecs[:, 0].astype(np.float64)
            intra_gap = float(evals[1] - evals[0]) if (compute_intra_gap and tot_dim >= 2) else None
        else:
            rng = np.random.default_rng(seed)
            v0 = rng.standard_normal(tot_dim)
            v0 /= float(np.linalg.norm(v0))
            m_it = min(int(max_iter), tot_dim)

            # 2-pass Lanczos (stores only scalars in Pass 1, reconstructs ground vector in Pass 2)
            alphas: List[float] = []
            betas: List[float] = []
            v_prev = np.zeros(tot_dim, dtype=np.float64)
            v_cur = v0.copy()
            prev_e0 = float("inf")
            prev_e1 = float("inf")
            for it in range(m_it):
                w = matvec(v_cur)
                if it > 0:
                    w -= betas[-1] * v_prev
                alpha = float(np.dot(v_cur, w))
                w -= alpha * v_cur
                # Local 1-step Gram-Schmidt refinement against v_cur and v_prev
                alpha_corr = float(np.dot(v_cur, w))
                w -= alpha_corr * v_cur
                alpha += alpha_corr
                alphas.append(alpha)
                beta = float(np.linalg.norm(w))
                if (it >= 8 and it % 4 == 0) or beta < 1e-13 or it == m_it - 1:
                    k_d = len(alphas)
                    tri = np.diag(np.asarray(alphas, dtype=np.float64))
                    if k_d > 1:
                        b_arr = np.asarray(betas, dtype=np.float64)
                        tri += np.diag(b_arr, 1) + np.diag(b_arr, -1)
                    ev_t = np.linalg.eigvalsh(tri)
                    cur_e0 = float(ev_t[0])
                    cur_e1 = float(ev_t[1]) if k_d > 1 else float("inf")
                    gap_conv = (not compute_intra_gap) or (k_d > 1 and abs(cur_e1 - prev_e1) < tol * 10.0)
                    if abs(cur_e0 - prev_e0) < tol and gap_conv:
                        break
                    prev_e0, prev_e1 = cur_e0, cur_e1
                if beta < 1e-13 or it == m_it - 1:
                    break
                betas.append(beta)
                v_prev = v_cur
                v_cur = w / beta

            k_fin = len(alphas)
            tri_fin = np.diag(np.asarray(alphas, dtype=np.float64))
            if k_fin > 1:
                b_arr = np.asarray(betas[: k_fin - 1], dtype=np.float64)
                tri_fin += np.diag(b_arr, 1) + np.diag(b_arr, -1)
            ev_t, evec_t = np.linalg.eigh(tri_fin)
            y0 = evec_t[:, 0]
            y1 = evec_t[:, 1] if (compute_intra_gap and k_fin >= 2) else None

            # Pass 2: reconstruct psi0 (and optional excited candidate psi1 for 2x2 Rayleigh-Ritz)
            psi0 = np.zeros(tot_dim, dtype=np.float64)
            psi1 = np.zeros(tot_dim, dtype=np.float64) if y1 is not None else None
            v_prev = np.zeros(tot_dim, dtype=np.float64)
            v_cur = v0.copy()
            for it in range(k_fin):
                psi0 += float(y0[it]) * v_cur
                if psi1 is not None and y1 is not None:
                    psi1 += float(y1[it]) * v_cur
                if it == k_fin - 1:
                    break
                w = matvec(v_cur)
                if it > 0:
                    w -= betas[it - 1] * v_prev
                a_step = float(np.dot(v_cur, w))
                w -= a_step * v_cur
                w -= float(np.dot(v_cur, w)) * v_cur
                b_step = float(np.linalg.norm(w))
                if b_step < 1e-13:
                    break
                v_prev = v_cur
                v_cur = w / b_step

            psi0 /= float(np.linalg.norm(psi0))
            h_psi0 = matvec(psi0)
            e0 = float(np.dot(psi0, h_psi0))
            intra_gap = None
            if psi1 is not None:
                psi1 -= float(np.dot(psi0, psi1)) * psi0
                n1 = float(np.linalg.norm(psi1))
                # A small remainder is a ghost of the ground state (no reorthogonalisation), not an excited state
                if n1 > 0.5:
                    psi1 /= n1
                    h_psi1 = matvec(psi1)
                    sub2 = np.array(
                        [
                            [e0, float(np.dot(psi0, h_psi1))],
                            [float(np.dot(psi1, h_psi0)), float(np.dot(psi1, h_psi1))],
                        ],
                        dtype=np.float64,
                    )
                    ev2 = np.linalg.eigvalsh(0.5 * (sub2 + sub2.T))
                    intra_gap = max(0.0, float(ev2[1] - ev2[0]))
                else:
                    # Orthogonal restart for degenerate/near-degenerate excited state
                    v1 = rng.standard_normal(tot_dim)
                    v1 -= float(np.dot(psi0, v1)) * psi0
                    v1 /= float(np.linalg.norm(v1))
                    al2: List[float] = []
                    be2: List[float] = []
                    vp2 = np.zeros(tot_dim, dtype=np.float64)
                    vc2 = v1.copy()
                    for it2 in range(min(180, tot_dim - 1)):
                        w2 = matvec(vc2)
                        if it2 > 0:
                            w2 -= be2[-1] * vp2
                        w2 -= float(np.dot(psi0, w2)) * psi0
                        a2 = float(np.dot(vc2, w2))
                        w2 -= a2 * vc2
                        w2 -= float(np.dot(psi0, w2)) * psi0
                        al2.append(a2)
                        b2 = float(np.linalg.norm(w2))
                        if b2 < 1e-13:
                            break
                        be2.append(b2)
                        vp2, vc2 = vc2, w2 / b2
                    t2 = np.diag(np.asarray(al2, dtype=np.float64))
                    if len(al2) > 1:
                        ba2 = np.asarray(be2[: len(al2) - 1], dtype=np.float64)
                        t2 += np.diag(ba2, 1) + np.diag(ba2, -1)
                    intra_gap = max(0.0, float(np.linalg.eigvalsh(t2)[0]) - e0)

        h_psi = matvec(psi0)
        e_var = max(0.0, float(np.dot(h_psi, h_psi)) - e0 * e0)
        return {
            "energy": e0,
            "energy_variance": e_var,
            "intra_sector_gap": intra_gap,
            "sector_dimension": tot_dim,
            "psi0": psi0,
            "blocks": blocks,
            "rank_a": rank_a,
            "rank_b": rank_b,
        }

    def exact_sector_ed(
        self,
        *,
        compute_gap: bool = True,
        max_iter: int = 180,
        tol: float = 1e-12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Solves `BoseHubbardChain` exactly in the canonical `N = n_bosons` sector via bipartite
        Lanczos ED, returning Penrose-Onsager 1-RDM condensate fraction, momentum distribution,
        static density structure factor, Tomonaga-Luttinger `K_LL`, and optional Mott charge gap.
        """
        t0 = time.perf_counter()
        n = self.n_sites
        n_a = n // 2
        n_b = n - n_a
        max_q_needed = self.n_bosons + (1 if (compute_gap and self.n_bosons < n * self.n_max) else 0)
        hb_a = _build_boson_half_basis(n_a, self.n_max, max_q_needed)
        hb_b = _build_boson_half_basis(n_b, self.n_max, max_q_needed)

        sol0 = self._solve_bipartite_sector_lanczos(
            self.n_bosons,
            hb_a,
            hb_b,
            include_mu=True,
            compute_intra_gap=compute_gap,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        psi0: np.ndarray = sol0["psi0"]
        blocks = sol0["blocks"]

        # Half-chain Schmidt entanglement spectrum directly across the (q_A, q_B) blocks!
        schmidt_list: List[np.ndarray] = []
        for _, _, idx_a, idx_b, o0, o1 in blocks:
            psi_blk = psi0[o0:o1].reshape(len(idx_a), len(idx_b))
            sv = np.linalg.svd(psi_blk, compute_uv=False)
            schmidt_list.append(sv * sv)
        schmidt_all = np.sort(np.concatenate(schmidt_list))[::-1]
        s_sum = float(np.sum(schmidt_all))
        if s_sum > 0.0:
            schmidt_all = schmidt_all / s_sum
        p_pos = schmidt_all[schmidt_all > 1e-16]
        s_half = float(-np.sum(p_pos * np.log(p_pos)))

        # Density correlations <n_i n_j> and cutoff occupancy probabilities <P_{i, n_max}>
        nn_mat = np.zeros((n, n), dtype=np.float64)
        cutoff_probs = np.zeros(n, dtype=np.float64)
        for _, _, idx_a, idx_b, o0, o1 in blocks:
            psi_sq = psi0[o0:o1].reshape(len(idx_a), len(idx_b)) ** 2
            wa = np.sum(psi_sq, axis=1)  # (|A_q|,)
            wb = np.sum(psi_sq, axis=0)  # (|B_q|,)
            da = hb_a.digits[idx_a].astype(np.float64)  # (|A_q|, L_A)
            db = hb_b.digits[idx_b].astype(np.float64)  # (|B_q|, L_B)

            cutoff_probs[:n_a] += np.sum((hb_a.digits[idx_a] == self.n_max) * wa[:, None], axis=0)
            cutoff_probs[n_a:] += np.sum((hb_b.digits[idx_b] == self.n_max) * wb[:, None], axis=0)

            # Intra-A, Intra-B, and Cross-AB <n_i n_j> via 3 small GEMMs!
            nn_mat[:n_a, :n_a] += (da * wa[:, None]).T @ da
            nn_mat[n_a:, n_a:] += (db * wb[:, None]).T @ db
            cross_ab = da.T @ psi_sq @ db
            nn_mat[:n_a, n_a:] += cross_ab
            nn_mat[n_a:, :n_a] += cross_ab.T

        # Exact L x L 1-RDM rho^{(1)}_{ij} = <b_i psi_0 | b_j psi_0> via (N - 1)-sector Gram matrix Phi @ Phi.T!
        if self.n_bosons == 0:
            rho1 = np.zeros((n, n), dtype=np.complex128)
        else:
            blocks_m1: List[Tuple[int, int, np.ndarray, np.ndarray, int, int]] = []
            off_m1 = 0
            rank_a_m1 = np.full(len(hb_a.keys), -1, dtype=np.int32)
            rank_b_m1 = np.full(len(hb_b.keys), -1, dtype=np.int32)
            blk_m1_by_qa: Dict[int, int] = {}
            for qa_m1, idx_a_m1 in sorted(hb_a.states_by_q.items()):
                qb_m1 = (self.n_bosons - 1) - qa_m1
                idx_b_m1 = hb_b.states_by_q.get(qb_m1)
                if idx_b_m1 is None or len(idx_b_m1) == 0:
                    continue
                sz_m1 = int(len(idx_a_m1)) * int(len(idx_b_m1))
                blk_m1_by_qa[qa_m1] = len(blocks_m1)
                blocks_m1.append((qa_m1, qb_m1, idx_a_m1, idx_b_m1, off_m1, off_m1 + sz_m1))
                rank_a_m1[idx_a_m1] = np.arange(len(idx_a_m1), dtype=np.int32)
                rank_b_m1[idx_b_m1] = np.arange(len(idx_b_m1), dtype=np.int32)
                off_m1 += sz_m1

            phi_mat = np.zeros((n, off_m1), dtype=np.float64)
            for qa, qb, idx_a, idx_b, o0, o1 in blocks:
                na_q, nb_q = len(idx_a), len(idx_b)
                psi_blk = psi0[o0:o1].reshape(na_q, nb_q)

                # Sites i in left half A: b_i maps (qa, qb) -> (qa - 1, qb)
                bi_m1_a = blk_m1_by_qa.get(qa - 1)
                if bi_m1_a is not None:
                    _, _, ia_m1, ib_m1, m0, m1 = blocks_m1[bi_m1_a]
                    for p in range(n_a):
                        occ_p = hb_a.digits[idx_a, p]
                        mask_p = occ_p >= 1
                        if not np.any(mask_p):
                            continue
                        ra_src = np.flatnonzero(mask_p)
                        new_keys = hb_a.keys[idx_a[ra_src]] - hb_a.strides[p]
                        st_dst = (
                            hb_a.flat_lookup[new_keys]
                            if hb_a.flat_lookup is not None
                            else np.array([hb_a.dict_lookup[int(k)] for k in new_keys], dtype=np.int32)  # type: ignore[index]
                        )
                        ra_dst = rank_a_m1[st_dst]
                        amps = np.sqrt(occ_p[ra_src].astype(np.float64))
                        phi_view = phi_mat[p, m0:m1].reshape(len(ia_m1), len(ib_m1))
                        phi_view[ra_dst, :] += amps[:, None] * psi_blk[ra_src, :]

                # Sites j in right half B: b_j maps (qa, qb) -> (qa, qb - 1)
                bi_m1_b = blk_m1_by_qa.get(qa)
                if bi_m1_b is not None:
                    _, _, ia_m1, ib_m1, m0, m1 = blocks_m1[bi_m1_b]
                    for p in range(n_b):
                        occ_p = hb_b.digits[idx_b, p]
                        mask_p = occ_p >= 1
                        if not np.any(mask_p):
                            continue
                        rb_src = np.flatnonzero(mask_p)
                        new_keys = hb_b.keys[idx_b[rb_src]] - hb_b.strides[p]
                        st_dst = (
                            hb_b.flat_lookup[new_keys]
                            if hb_b.flat_lookup is not None
                            else np.array([hb_b.dict_lookup[int(k)] for k in new_keys], dtype=np.int32)  # type: ignore[index]
                        )
                        rb_dst = rank_b_m1[st_dst]
                        amps = np.sqrt(occ_p[rb_src].astype(np.float64))
                        phi_view = phi_mat[n_a + p, m0:m1].reshape(len(ia_m1), len(ib_m1))
                        phi_view[:, rb_dst] += psi_blk[:, rb_src] * amps[None, :]

            rho1 = (phi_mat @ phi_mat.T).astype(np.complex128)

        obs_pkg = self._package_boson_observables(rho1, nn_mat, cutoff_probs)

        # Canonical Mott charge gap Delta_charge = E_0^{mu=0}(N+1) + E_0^{mu=0}(N-1) - 2 E_0^{mu=0}(N)
        mott_gap: float | None = None
        mu_plus: float | None = None
        mu_minus: float | None = None
        if compute_gap and (1 <= self.n_bosons <= n * self.n_max - 1):
            dim_p1 = self.restricted_sector_dim(n, self.n_bosons + 1, self.n_max)
            dim_m1 = self.restricted_sector_dim(n, self.n_bosons - 1, self.n_max)
            if dim_p1 <= MAX_LOCAL_SECTOR_ED_DIM and dim_m1 <= MAX_LOCAL_SECTOR_ED_DIM:
                e0_mu0 = float(sol0["energy"]) + self.mu * float(self.n_bosons)
                sol_p1 = self._solve_bipartite_sector_lanczos(
                    self.n_bosons + 1,
                    hb_a,
                    hb_b,
                    include_mu=False,
                    compute_intra_gap=False,
                    max_iter=max_iter,
                    tol=tol,
                    seed=seed + 101,
                )
                sol_m1 = self._solve_bipartite_sector_lanczos(
                    self.n_bosons - 1,
                    hb_a,
                    hb_b,
                    include_mu=False,
                    compute_intra_gap=False,
                    max_iter=max_iter,
                    tol=tol,
                    seed=seed + 203,
                )
                mu_plus = float(sol_p1["energy"]) - e0_mu0
                mu_minus = e0_mu0 - float(sol_m1["energy"])
                mott_gap = max(0.0, mu_plus - mu_minus)

        e0 = float(sol0["energy"])
        neutral_gap = sol0["intra_sector_gap"]
        res: Dict[str, Any] = {
            "family": "bose_hubbard_1d",
            "local_dim": self.local_dim,
            "n_max": self.n_max,
            "num_sites": n,
            "n_bosons": self.n_bosons,
            "bc": self.bc,
            "sector_dimension": int(sol0["sector_dimension"]),
            "energy": e0,
            "energy_per_spin": e0 / float(n),
            "energy_per_site": e0 / float(n),
            "energy_variance": float(sol0["energy_variance"]),
            "gap": mott_gap if mott_gap is not None else neutral_gap,
            "mott_charge_gap": mott_gap,
            "neutral_gap": neutral_gap,
            "mu_plus": mu_plus,
            "mu_minus": mu_minus,
            "half_cut_entropy": s_half,
            "entanglement_spectrum": [float(x) for x in schmidt_all[:12]],
            **obs_pkg,
        }
        res["phase_diagnosis"] = self._classify_boson_regime(res)
        res["elapsed_s"] = time.perf_counter() - t0
        return res

    def _build_dmrg_seed_mps_list(self, n_targ: int) -> List[List[np.ndarray]]:
        """Builds physically informed Mott-uniform, CDW-staggered, and coherent-superfluid seed MPS states."""
        n = self.n_sites
        d = self.local_dim
        seeds: List[List[np.ndarray]] = []
        if n_targ < 0 or n_targ > n * self.n_max:
            return seeds

        def make_prod(occ_list: Sequence[int]) -> List[np.ndarray]:
            out: List[np.ndarray] = []
            for occ in occ_list:
                v = np.zeros((1, d, 1), dtype=np.complex128)
                v[0, int(occ), 0] = 1.0
                out.append(v)
            return out

        # 1. Uniform / balanced Mott product state (spreads n_targ as evenly as possible across L sites)
        base_occ = n_targ // n
        rem = n_targ - base_occ * n
        unif = [base_occ for _ in range(n)]
        for k in range(rem):
            idx = int((k * n) // max(1, rem))
            unif[idx] = min(self.n_max, unif[idx] + 1)
        seeds.append(make_prod(unif))

        # 2. Staggered CDW product state (packs even sites first up to min(n_max, 2*n_bar), then odd sites)
        cdw = [0 for _ in range(n)]
        rem_c = n_targ
        cap_even = max(1, min(self.n_max, int(math.ceil(2.0 * float(n_targ) / float(n)))))
        for i in range(0, n, 2):
            add = min(cap_even, rem_c)
            cdw[i] = add
            rem_c -= add
        for i in range(1, n, 2):
            if rem_c <= 0:
                break
            add = min(self.n_max - cdw[i], rem_c)
            cdw[i] += add
            rem_c -= add
        for i in range(0, n, 2):
            if rem_c <= 0:
                break
            add = min(self.n_max - cdw[i], rem_c)
            cdw[i] += add
            rem_c -= add
        if cdw != unif:
            seeds.append(make_prod(cdw))

        # 3. Coherent Poisson-like local superfluid seed (mean n_bar, normalized)
        n_bar = float(n_targ) / float(n)
        alpha = math.sqrt(max(1e-4, n_bar))
        coh_vec = np.array(
            [(alpha ** m) / math.sqrt(float(math.factorial(m))) for m in range(d)],
            dtype=np.complex128,
        )
        coh_vec /= float(np.linalg.norm(coh_vec))
        seeds.append([coh_vec.reshape(1, d, 1).copy() for _ in range(n)])
        return seeds


def _start_states(model: BoseHubbardChain, n_target: int, penalty: float, *, chi_max: int, seed: int) -> List[List[np.ndarray]]:
    """
    The start states of a run with `n_target` particles. Without hopping each site keeps its number, which the sweeps then cannot change; one more
    start state then comes from short runs with a weak hopping that is taken down to zero.
    """
    seeds = model._build_dmrg_seed_mps_list(n_target)
    if len(model.charge_components()) > 1 and seeds:
        with_hopping, starts = copy.copy(model), seeds[:1]
        for x in EXTRA_HOPPING:
            with_hopping.t = x * max(abs(model.U), abs(model.V))
            with start_state_run():
                run = run_local_dmrg_mps(
                    with_hopping.build_mpo(u1_penalty_weight=penalty, n_target=n_target, include_mu=False),
                    chi_max=min(int(chi_max), 16), n_sweeps=3, seed_tensors_list=starts, n_random_trials=0, compute_variance=False, seed=seed,
                )
            starts = [run["mps_tensors"]]
        seeds += starts
    return seeds


def run_bose_hubbard_mps(
    model: BoseHubbardChain,
    *,
    chi_max: int = 32,
    n_sweeps: int = 10,
    n_trials: int = 2,
    compute_gap: bool = False,
    compute_variance: bool = True,
    u1_penalty_weight: float = 24.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs 2-site FSA-MPO DMRG / MPS on `BoseHubbardChain` (`d = n_max + 1`, `L <= 64`)
    with `O(1)`-channel quadratic `U(1)_N` particle-number targeting, exact `<H^2> - <H>^2`
    variance certificate, Penrose-Onsager 1-RDM condensate fraction, and Tomonaga-Luttinger `K_LL`.
    """
    t0 = time.perf_counter()
    scale_pen = max(abs(model.t), abs(model.U), abs(model.V), 1.0)
    pen_w = max(float(u1_penalty_weight), 12.0 * scale_pen)
    mpo_phys = model.build_mpo(u1_penalty_weight=0.0, include_mu=True)
    # -mu N is a constant in the target sector: optimising without it keeps the penalty effective for any mu
    mpo_opt0 = model.build_mpo(u1_penalty_weight=pen_w, n_target=model.n_bosons, include_mu=False)

    dmrg0 = run_local_dmrg_mps(
        mpo_opt0,
        mpo_phys=mpo_phys,
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        seed_tensors_list=_start_states(model, model.n_bosons, pen_w, chi_max=chi_max, seed=seed),
        n_random_trials=max(1, int(n_trials)),
        compute_variance=compute_variance,
        seed=seed,
    )
    mps0 = dmrg0["mps_tensors"]
    obs0 = model.evaluate_mps_observables(mps0)
    e0 = float(dmrg0["energy"])

    mott_gap: float | None = None
    mu_plus: float | None = None
    mu_minus: float | None = None
    if compute_gap and (1 <= model.n_bosons <= model.n_sites * model.n_max - 1):
        mpo_phys_mu0 = model.build_mpo(u1_penalty_weight=0.0, include_mu=False)
        e0_mu0 = e0 + model.mu * float(model.n_bosons)
        mpo_p1 = model.build_mpo(u1_penalty_weight=pen_w, n_target=model.n_bosons + 1, include_mu=False)
        dmrg_p1 = run_local_dmrg_mps(
            mpo_p1,
            mpo_phys=mpo_phys_mu0,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            seed_tensors_list=_start_states(model, model.n_bosons + 1, pen_w, chi_max=chi_max, seed=seed),
            n_random_trials=max(1, int(n_trials)),
            compute_variance=False,
            seed=seed + 101,
        )
        mpo_m1 = model.build_mpo(u1_penalty_weight=pen_w, n_target=model.n_bosons - 1, include_mu=False)
        dmrg_m1 = run_local_dmrg_mps(
            mpo_m1,
            mpo_phys=mpo_phys_mu0,
            chi_max=chi_max,
            n_sweeps=n_sweeps,
            seed_tensors_list=_start_states(model, model.n_bosons - 1, pen_w, chi_max=chi_max, seed=seed),
            n_random_trials=max(1, int(n_trials)),
            compute_variance=False,
            seed=seed + 203,
        )
        mu_plus = float(dmrg_p1["energy"]) - e0_mu0
        mu_minus = e0_mu0 - float(dmrg_m1["energy"])
        mott_gap = max(0.0, mu_plus - mu_minus)

    res: Dict[str, Any] = {
        "family": "bose_hubbard_1d",
        "local_dim": model.local_dim,
        "n_max": model.n_max,
        "num_sites": model.n_sites,
        "n_bosons": model.n_bosons,
        "bc": model.bc,
        "sector_dimension": model.sector_dimension,
        "energy": e0,
        "energy_per_spin": e0 / float(model.n_sites),
        "energy_per_site": e0 / float(model.n_sites),
        "energy_variance": dmrg0["energy_variance"],
        "gap": mott_gap,
        "mott_charge_gap": mott_gap,
        "neutral_gap": None,
        "mu_plus": mu_plus,
        "mu_minus": mu_minus,
        "half_cut_entropy": float(dmrg0["half_cut_entropy"]),
        "entanglement_spectrum": dmrg0["entanglement_spectrum"],
        "sweep_energies": dmrg0["sweep_energies"],
        "bond_entropies": dmrg0["bond_entropies"],
        "max_bond_dim_used": int(dmrg0["max_bond_dim_used"]),
        "chi_max": int(dmrg0["chi_max"]),
        **obs0,
    }
    res["phase_diagnosis"] = model._classify_boson_regime(res)
    res["elapsed_s"] = time.perf_counter() - t0
    return res
