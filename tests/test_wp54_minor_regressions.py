# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP54 minor findings across Python solvers, MCP/notebook, verification, and C++20 bindings."""

from __future__ import annotations

import io
import json
import math
import pathlib
import tempfile
import unittest
import warnings

import numpy as np

from equipoise import defect_candidates, defect_screening, dfpt, nv_stress, p1_bath, pulsed_odmr, single_ion
from equipoise.lab import SpinModelSpec
from equipoise.mcp_server import serve_stdio
from equipoise.notebook_kernel import EmbeddedLabKernel
from equipoise.plateaus import FrustratedSpin2DModel, solve_magnetization_plateaus
from equipoise.symmetry import SymmetryReducedSolver
from equipoise.verification import within


class TestWP54MinorRegressions(unittest.TestCase):
    def test_spin_model_spec_merges_hz_and_b_cubic(self) -> None:
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=1.0, hz=3.0, B_cubic=(1.0, 0.0, 0.0))
        self.assertEqual(sp.B_cubic, (1.0, 0.0, 3.0))
        with self.assertRaises(ValueError):
            SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, Jx=1.0, Jy=1.0, Jz=1.0, hz=3.0, B_cubic=(1.0, 0.0, 2.0))

    def test_symmetry_vacancy_spin1_and_hubbard_no_reshape_error(self) -> None:
        for sp in (
            SpinModelSpec(family="spin1_haldane_chain", n_sites=5, J=1.0, vacancy_sites=(2,)),
            SpinModelSpec(family="hubbard_1d", n_sites=4, t=1.0, U=2.0, vacancy_sites=(1,)),
        ):
            solver = SymmetryReducedSolver(sp)
            dec = solver.thermo_decomposition
            self.assertGreater(dec.certificate.original_hilbert_dim, 0)  # definition: valid Hilbert dimension

    def test_plateaus_kagome_vacancy_and_dimensionless_unit_warning(self) -> None:
        mod = FrustratedSpin2DModel(family="kagome_2d", l1=2, l2=2, J=1.0, Jz=1.0, vacancy_sites=(0,))
        with self.assertRaises(ValueError):
            mod.verify_kagome_localized_magnon_crystal()
        sp = SpinModelSpec(family="triangular_2d", l1=2, l2=2, J=1.0, Jz=1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            res = solve_magnetization_plateaus(sp, energy_unit="J", temperatures_K=[1.0, 2.0])
        self.assertIsNone(res.magnetization_finite_t)
        self.assertTrue(any("dimensionless" in str(w.message) for w in caught))

    def test_single_ion_rare_earth_ignored_params_warn(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            single_ion.solve_single_ion({"shell": "Yb3+", "crystal_field": {"B4": -0.01}, "orbital_reduction_k": 0.8})
        self.assertTrue(any("orbital_reduction_k" in str(w.message) for w in caught))

    def test_defect_screening_siv_preset_and_spin_rep_ny_sign(self) -> None:
        res = defect_screening.screen_known_defect_preset("diamond_siv_minus")
        self.assertEqual(res["point_group"], "D3d")
        # analytic: D^(S=1)(Ry(pi/2)) must rotate S_z -> +S_x, i.e. D S_z D^dag == +S_x
        pg_c4 = defect_screening.PointGroupTable(
            name="test_ry",
            elements_o3=(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),),
            irreps={"A": np.ones(1, dtype=np.complex128)},
            centrosymmetric=False,
            axial_z_preserved=False,
        )
        d1 = defect_screening._spin_representation_matrices(pg_c4, 1.0)[0]
        ops = defect_screening.spin_matrices(1.0)
        rot_sz = d1 @ ops["Sz"] @ d1.conj().T
        self.assertLess(float(np.max(np.abs(rot_sz - ops["Sx"]))), 1.0e-12)  # analytic: Ry(+pi/2) maps z -> +x

    def test_gaussian_cube_with_blank_comment_lines(self) -> None:
        cube_txt = "\n\n1 0.0 0.0 0.0\n2 1.0 0.0 0.0\n2 0.0 1.0 0.0\n2 0.0 0.0 1.0\n6 6.0 0.0 0.0 0.0\n1 2 3 4 5 6 7 8\n"
        parsed = defect_candidates.parse_gaussian_cube(cube_txt)
        self.assertEqual(parsed["grid_shape"], (2, 2, 2))
        self.assertEqual(len(parsed["atoms"]), 1)

    def test_pulsed_odmr_t2_bound_and_hahn_ac_and_nv_stress_rank_deficiency(self) -> None:
        with self.assertRaises(ValueError):
            pulsed_odmr.build_isolated_spin_cycle(spin=0.5, t1_us=10.0, t2_us=25.0)
        # analytic: sinusoidal AC Hahn echo sensitivity prefactor is (pi / 2) e
        self.assertAlmostEqual(pulsed_odmr._SENSITIVITY_PREFACTORS["hahn_ac"][0], 0.5 * math.pi * math.e, places=12)

        # Hydrostatic stress alone cannot determine shear/non-hydrostatic couplings -> NaN + warning
        stresses = [p * np.eye(3) for p in (0.0, 1.0, 2.0)]
        tensors = [nv_stress.nv_stress_zfs_tensor_MHz(s, 0, "experiment") for s in stresses]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            fit = nv_stress.fit_nv_stress_parameters(stresses, tensors)
        self.assertTrue(len(fit["undetermined_parameters"]) > 0)
        self.assertTrue(all(math.isnan(fit["parameters"][k]) for k in fit["undetermined_parameters"]))
        self.assertTrue(any("rank-deficient" in str(w.message) for w in caught))

    def test_verification_within_rejects_inf_and_negative(self) -> None:
        self.assertFalse(within(5.0, math.inf))
        self.assertFalse(within(-1.0, 0.1))
        self.assertTrue(within(0.0, 0.0))

    def test_mcp_malformed_json_and_notebook_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp)
            kernel = EmbeddedLabKernel(workspace_dir=ws)
            with self.assertRaises(ValueError):
                kernel.notebook_edit(path="../outside.ipynb", index=0, source="x=1", mode="insert")
            inp = io.BytesIO(b"not-valid-json\n" + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode() + b"\n")
            out = io.BytesIO()
            serve_stdio(stdin=inp, stdout=out, workspace_dir=ws)
            lines = [json.loads(ln) for ln in out.getvalue().decode("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["error"]["code"], -32700)
            self.assertEqual(lines[1]["id"], 1)

    def test_cpp_bounds_checks_raise_value_error(self) -> None:
        try:
            import equipoise_cpp
        except ImportError:
            self.skipTest("equipoise_cpp not available")
        with self.assertRaises(ValueError):
            equipoise_cpp.u1_sz_sector_lanczos(4, 2, [0.0] * 4, [(0, 99, 1.0, 1.0, 0.0)], 1, 20, 1e-8, 1, False, False, False, 100)
        with self.assertRaises(ValueError):
            equipoise_cpp.permute_bitstates_u32_cpp(np.array([0, 1], dtype=np.uint32), 2, [0, 5])
        with self.assertRaises(ValueError):
            equipoise_cpp.apply_sparse_coo_to_isometry_cpp(
                np.zeros(2), np.array([0], dtype=np.int64), np.array([9], dtype=np.int64),
                np.array([1.0 + 0j], dtype=np.complex128), np.eye(2, dtype=np.complex128),
            )


if __name__ == "__main__":
    unittest.main()
