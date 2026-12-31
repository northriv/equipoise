"""Stage 5 of the downfolding pipeline returns moments in the crystal frame, also when the lattice spec uses rotated spin axes."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from equipoise import downfolding as df
from equipoise.verification import assert_falsifiable, within

MUB = 5.7883818060e-2  # ref: CODATA 2018 Bohr magneton in meV/T
KB = 8.617333262e-2  # ref: CODATA 2018 Boltzmann constant in meV/K
N_SITES = 3
T_K = 6.0
# Tolerance 1e-6 below: the g tensors in the metadata are rounded to 10 digits.


def _spin_ops(s: float) -> list:
    d = int(round(2 * s)) + 1
    m = s - np.arange(d)
    sp = np.diag(np.sqrt(s * (s + 1) - m[1:] * (m[1:] + 1)), 1).astype(complex)
    return [(sp + sp.conj().T) / 2, (sp - sp.conj().T) / 2j, np.diag(m).astype(complex)]


def _on_site(op: np.ndarray, i: int) -> np.ndarray:
    d = op.shape[0]
    return np.kron(np.kron(np.eye(d**i), op), np.eye(d ** (N_SITES - i - 1)))


def _exact(pipe: df.DownfoldingPipelineResult, s: float, field_T: np.ndarray) -> tuple:
    """Magnetization at `field_T` and zero-field susceptibility per site (mu_B, mu_B^2/meV) in the crystal frame, by own ED."""
    od = pipe.projection.operator_dictionary
    bond = next(iter(pipe.exchange_bonds.values()))
    ops = _spin_ops(s)
    sites = [[_on_site(o, i) for o in ops] for i in range(N_SITES)]
    dim = sites[0][0].shape[0]
    ham = np.zeros((dim, dim), dtype=complex)
    if s == 1.0:
        g = np.asarray(od.g_tensor)
        j_mat = bond.J_spin1_haldane_meV * np.eye(3)
        ham += sum(_on_site(np.asarray(od.effective_operators["H_eff_meV"]), i) for i in range(N_SITES))
        for i in range(N_SITES - 1):
            dot = sum(sites[i][a] @ sites[i + 1][a] for a in range(3))
            ham += bond.beta_bq * bond.J_spin1_haldane_meV * (dot @ dot)
    else:
        g = np.asarray(od.g_tensor_signed)
        j_mat = np.asarray(bond.exchange_tensor_meV)
    for i in range(N_SITES - 1):
        for a in range(3):
            for b in range(3):
                ham += j_mat[a, b] * (sites[i][a] @ sites[i + 1][b])
    tot = [sum(sites[i][a] for i in range(N_SITES)) for a in range(3)]
    mom = [sum(g[a, b] * tot[b] for b in range(3)) for a in range(3)]
    vv = np.asarray(od.van_vleck_chi_ion_muB2_per_meV)

    def kubo(b_vec: np.ndarray) -> tuple:
        # Moment M = g S with energy -mu_B B.M; the overall sign of the spin does not matter without a field-odd exchange term.
        e, v = np.linalg.eigh(ham - MUB * sum(b_vec[a] * mom[a] for a in range(3)))
        beta = 1.0 / (KB * T_K)
        p = np.exp(-beta * (e - e[0]))
        p /= p.sum()
        me = [v.conj().T @ mom[a] @ v for a in range(3)]
        mean = np.array([float(np.real(np.sum(p * np.diag(me[a])))) for a in range(3)])
        de = e[:, None] - e[None, :]
        same = np.abs(de) < 1.0e-9
        w = np.where(same, beta * p[:, None], (p[None, :] - p[:, None]) / np.where(same, 1.0, de))
        chi = np.array([[float(np.real(np.sum(w * me[a] * me[b].T))) for b in range(3)] for a in range(3)])
        return mean / N_SITES, (chi - beta * np.outer(mean, mean)) / N_SITES

    return kubo(field_T)[0] + vv @ (MUB * field_T), kubo(np.zeros(3))[1] + vv


def _ni_chain(crystal_field: dict) -> list:
    return [
        {"stage": "single_ion", "shell": "Ni2+", "crystal_field": {"ten_Dq": 1400.0, **crystal_field}, "soc": 60.0,
         "U": 4500.0, "hund": 800.0},
        {"stage": "project", "keep": "triplet"},
        {"stage": "exchange", "method": "second_order_sw", "bonds": {"chain": {"angle": 180, "axis": "z", "t_sigma": 140.0}}},
        {"stage": "lattice", "family": "spin1_haldane_chain", "n_sites": N_SITES, "boundary": "open", "solver": "none"},
    ]


def _t2g5_chain() -> list:
    return [
        {"stage": "single_ion", "shell": "t2g5", "crystal_field": {"trigonal": -35.0}, "soc": 140.0, "U": 2500.0, "hund": 300.0},
        {"stage": "project", "keep": "lowest_kramers_doublet"},
        {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 130.0, "t1": 20.0, "t3": -30.0}}},
        {"stage": "lattice", "family": "heisenberg_xyz_chain", "n_sites": N_SITES, "boundary": "open", "solver": "none"},
    ]


def _cu_chain(crystal_field: dict) -> list:
    """Cu2+ has det(g_signed) > 0, unlike t2g5. The signed g is in the field term, so it must also be in the moments."""
    return [
        {"stage": "single_ion", "shell": "Cu2+", "crystal_field": {"ten_Dq": 1400.0, "tetragonal_eg": 300.0, **crystal_field}, "soc": 100.0, "U": 8000.0, "hund": 800.0},
        {"stage": "project", "keep": "lowest_kramers_doublet"},
        {"stage": "exchange", "bonds": {"x": {"angle": 180, "t_pi": 100.0, "t_sigma": 200.0}}},
        {"stage": "lattice", "family": "heisenberg_xyz_chain", "n_sites": N_SITES, "boundary": "open", "solver": "none"},
    ]


class TestDownfoldingSpinFrame(unittest.TestCase):
    def _deviation(self, stages: list, s: float, b_vec: np.ndarray) -> float:
        """Largest error of M (relative to |M|) and of the chi tensor (relative to its largest element)."""
        b_abs = float(np.linalg.norm(b_vec))
        pipe = df.run_downfolding_pipeline(
            stages
            + [{"stage": "observe", "quantities": ["m_h", "chi_t"], "temperatures_K": [T_K], "fields_T": [b_abs],
                "field_direction": (b_vec / b_abs).tolist(), "field_temperature_K": T_K}]
        )
        m = np.asarray(pipe.observations["magnetization_vs_field"]["M_vector_muB_per_site"][0])
        chi = np.asarray(pipe.thermo_result.chi_kubo_tensor_emu_per_mol)[0] / df.CHI_ION_MEV_TO_EMU_PER_MOL
        m_ref, chi_ref = _exact(pipe, s, b_vec)
        return float(np.maximum(np.abs(m - m_ref).max() / np.linalg.norm(m_ref), np.abs(chi - chi_ref).max() / np.abs(chi_ref).max()))

    def test_stage5_moments_and_susceptibility_are_in_the_crystal_frame(self) -> None:
        def not_rotated_back(meta: dict, r_spin: np.ndarray) -> None:
            meta["spin_frame_rotation"] = np.asarray(r_spin).tolist()

        cases = (
            ("tetragonal S = 1", _ni_chain({"tetragonal_eg": 120.0, "tetragonal_t2g": 40.0}), 1.0),
            ("trigonal S = 1", _ni_chain({"trigonal": 60.0}), 1.0),
            ("90 degree S = 1/2 with Gamma", _t2g5_chain(), 0.5),
            ("Cu2+", _cu_chain({}), 0.5),  # the magnetization pointed against the field
            ("Cu2+ in rotated axes", _cu_chain({"trigonal": 60.0}), 0.5),
        )
        for name, stages, s in cases:
            for b_vec in (np.array([0.0, 0.0, 9.0]), np.array([5.0, -3.0, 6.0])):
                with self.subTest(case=name, field=b_vec.tolist()):
                    self.assertTrue(within(self._deviation(stages, s, b_vec), 1.0e-6))
        stages, s, b_vec = cases[2][1], 0.5, np.array([5.0, -3.0, 6.0])

        def ok(rotate: object) -> bool:
            with mock.patch.object(df, "_rotate_g_metadata_to_lattice_spin_frame", rotate):
                return within(self._deviation(stages, s, b_vec), 1.0e-6)

        assert_falsifiable(ok, df._rotate_g_metadata_to_lattice_spin_frame, not_rotated_back, what="moments in the crystal frame")


if __name__ == "__main__":
    unittest.main()
