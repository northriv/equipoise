# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification suite for:
  1. Open-element grand-potential convex hull & ideal diatomic gas Delta mu(T, p),
  2. Direct ECI / binary point-defect lattice-gas CE factory & dilute Fermi-Dirac equilibrium,
  3. Supercell Wannier sublattice/shell summarizer & spatial-average unfolding,
  4. Connected pairing P_conn(T), density-density correlations, and charge/spin structure
     factors S_{n,s}(q, T) in Fermion FTLM and Twist-Averaged GCTA.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import (
    ClusterExpansionModel,
    CrystalSite,
    CrystalStructure,
    FermionGraphModel,
    KB_EV_PER_K,
    PhaseThermodynamicEntry,
    WannierTightBinding,
    build_cluster_space,
    build_defect_lattice_gas_ce,
    build_supercell_mapping,
    compile_supercell_hamiltonian,
    compute_convex_hull_stability,
    compute_grand_potential_hull_stability,
    evaluate_dilute_defect_equilibrium,
    evaluate_reaction_thermodynamics,
    exact_configurational_thermodynamics,
    ideal_diatomic_gas_delta_mu_eV,
    run_configurational_mc,
    run_fermion_ftlm_thermodynamics,
    run_twist_averaged_fermion_thermodynamics,
    summarize_wannier_shells_and_sublattices,
    unfold_supercell_wannier_spatial_average,
)
from equipoise.verification import within


def _build_fe_o_entries() -> list[PhaseThermodynamicEntry]:
    """
    Synthetic textbook Fe-O redox series with exact analytical crossover chemical potentials:
      - Fe    <-> FeO   : mu_O = -3.0 eV
      - FeO   <-> Fe3O4 : mu_O = -2.0 eV
      - Fe3O4 <-> Fe2O3 : mu_O = -0.5 eV
    """
    return [
        PhaseThermodynamicEntry("Fe", {"Fe": 1.0}, energy_eV_per_fu=0.0, volume_angstrom3_per_fu=11.8),
        PhaseThermodynamicEntry("FeO", {"Fe": 1.0, "O": 1.0}, energy_eV_per_fu=-3.0, volume_angstrom3_per_fu=20.0),
        PhaseThermodynamicEntry("Fe3O4", {"Fe": 3.0, "O": 4.0}, energy_eV_per_fu=-11.0, volume_angstrom3_per_fu=74.0),
        PhaseThermodynamicEntry("Fe2O3", {"Fe": 2.0, "O": 3.0}, energy_eV_per_fu=-7.5, volume_angstrom3_per_fu=50.5),
    ]


class TestOpenGrandPotentialHull(unittest.TestCase):
    """Exact Ong-Wang-Kang-Ceder grand-potential convex hull and ideal diatomic gas checks."""

    def test_fe_o_redox_sequence_and_reservoir_exchange_signs(self) -> None:
        entries = _build_fe_o_entries()

        # Reducing limit (mu_O = -3.5 eV < -3.0 eV): metallic Fe is the unique ground state
        rep_red = compute_grand_potential_hull_stability(entries, {"O": -3.5})
        self.assertEqual(rep_red.stable_phases, ("Fe",))
        self.assertEqual(rep_red.closed_elements, ("Fe",))
        pt_feo = rep_red.point_by_name("FeO")
        # analytic: Phi(FeO)/Fe - Phi(Fe)/Fe = (-3.0 - (-3.5)) = +0.5 eV / Fe = 250 meV/atom
        self.assertTrue(
            within(abs(pt_feo.energy_above_hull_meV_per_atom - 250.0), 1.0e-9),
            "FeO grand-potential distance at mu_O=-3.5 eV must equal 250 meV/atom",
        )
        # analytic: exact stoichiometry FeO -> Fe + 1 O gives delta_O = -1.0
        self.assertTrue(
            within(abs(pt_feo.open_reservoir_delta_atoms_per_fu["O"] - (-1.0)), 1.0e-12),
            "Reduction decomposition FeO -> Fe must report delta_O = -1.0",
        )

        # Intermediate window (-3.0 < mu_O = -2.5 < -2.0): FeO is the unique ground state
        rep_mid = compute_grand_potential_hull_stability(entries, {"O": -2.5})
        self.assertEqual(rep_mid.stable_phases, ("FeO",))
        pt_fe = rep_mid.point_by_name("Fe")
        # analytic: exact stoichiometry Fe + 1 O -> FeO gives delta_O = +1.0
        self.assertTrue(
            within(abs(pt_fe.open_reservoir_delta_atoms_per_fu["O"] - 1.0), 1.0e-12),
            "Oxidation decomposition Fe -> FeO must report delta_O = +1.0",
        )

        # Magnetite window (-2.0 < mu_O = -1.2 < -0.5): Fe3O4 is the unique ground state
        rep_mag = compute_grand_potential_hull_stability(entries, {"O": -1.2})
        self.assertEqual(rep_mag.stable_phases, ("Fe3O4",))

        # Oxidizing limit (mu_O = -0.1 eV > -0.5 eV): Fe2O3 is the unique ground state
        rep_ox = compute_grand_potential_hull_stability(entries, {"O": -0.1})
        self.assertEqual(rep_ox.stable_phases, ("Fe2O3",))

        # Exact two-phase equilibrium crossover mu_O = -2.0 eV: FeO and Fe3O4 coexist on hull
        rep_coex = compute_grand_potential_hull_stability(entries, {"O": -2.0})
        self.assertEqual(set(rep_coex.stable_phases), {"FeO", "Fe3O4"})

    def test_chemical_potential_shifts_open_vs_closed_regression(self) -> None:
        entries = _build_fe_o_entries()

        # Default project_shifted_elements_as_open=True projects O out as an open reservoir
        rep_low = compute_convex_hull_stability(entries, chemical_potential_shifts_eV={"O": -3.5})
        rep_high = compute_convex_hull_stability(entries, chemical_potential_shifts_eV={"O": -0.1})
        self.assertEqual(rep_low.stable_phases, ("Fe",))
        self.assertEqual(rep_high.stable_phases, ("Fe2O3",))

        # Explicit project_shifted_elements_as_open=False preserves closed-composition LP invariance
        rep_closed_a = compute_convex_hull_stability(
            entries,
            chemical_potential_shifts_eV={"O": -3.5},
            project_shifted_elements_as_open=False,
        )
        rep_closed_b = compute_convex_hull_stability(
            entries,
            chemical_potential_shifts_eV={"O": -0.1},
            project_shifted_elements_as_open=False,
        )
        self.assertEqual(rep_closed_a.stable_phases, rep_closed_b.stable_phases)
        # analytic: in closed composition LP, linear mu_O * N_O cancels identically
        diff_closed = abs(
            rep_closed_a.point_by_name("FeO").energy_above_hull_meV_per_atom
            - rep_closed_b.point_by_name("FeO").energy_above_hull_meV_per_atom
        )
        self.assertTrue(
            within(diff_closed, 1.0e-12),
            "Closed-LP mode must be strictly invariant to linear chemical_potential_shifts_eV",
        )

    def test_ideal_diatomic_gas_delta_mu_and_open_redox_reaction(self) -> None:
        t_k = 1000.0
        p1 = 1.0
        p2 = 10.0
        dmu1 = ideal_diatomic_gas_delta_mu_eV(t_k, p1, species="O2")
        dmu2 = ideal_diatomic_gas_delta_mu_eV(t_k, p2, species="O2")
        # analytic: d(Delta mu_O)/d(ln p) = (1/2) * k_B * T for ideal O2 gas
        expected_diff = 0.5 * KB_EV_PER_K * t_k * math.log(p2 / p1)
        self.assertTrue(
            within(abs((dmu2 - dmu1) - expected_diff), 1.0e-12),
            "Ideal diatomic gas pressure scaling must equal 0.5 * k_B * T * ln(p2 / p1)",
        )
        # Increasing temperature at fixed pressure lowers chemical potential (d mu / dT = -S/2 < 0)
        dmu_low_t = ideal_diatomic_gas_delta_mu_eV(300.0, 1.0, species="O2")
        self.assertLess(dmu1, dmu_low_t)

        # Open-reservoir redox reaction Fe + O(res) -> FeO at mu_O = -2.5 eV
        entries = _build_fe_o_entries()
        rxn = evaluate_reaction_thermodynamics(
            entries,
            ["Fe"],
            ["FeO"],
            open_chemical_potentials_eV={"O": -2.5},
        )
        # analytic: Delta Phi = (-3.0 - (-2.5)) - 0.0 = -0.5 eV
        self.assertTrue(
            within(abs(rxn.delta_enthalpy_eV - (-0.5)), 1.0e-12),
            "Open-reservoir redox reaction Delta Phi must equal -0.5 eV",
        )
        # analytic: Fe -> FeO absorbs +1.0 O atom from the reservoir
        self.assertTrue(
            within(abs(rxn.open_reservoir_delta_atoms["O"] - 1.0), 1.0e-12),
            "Open-reservoir redox reaction must report delta_O = +1.0",
        )


def _make_site(index: int, label: str, element: str, frac: tuple[float, float, float], lat: np.ndarray) -> CrystalSite:
    cart = tuple(float(c) for c in (np.asarray(frac, dtype=np.float64) @ lat))
    return CrystalSite(index=index, label=label, element=element, frac_coords=frac, cart_coords_angstrom=cart)


def _build_two_sublattice_defect_cell() -> CrystalStructure:
    """Generic tetragonal 2-sublattice anion lattice (1 apical + 2 planar sites per cell)."""
    lat = np.diag([4.0, 4.0, 6.0])
    sites = [
        _make_site(0, "apical", "O", (0.0, 0.0, 0.5), lat),
        _make_site(1, "planar", "O", (0.5, 0.0, 0.0), lat),
        _make_site(2, "planar", "O", (0.0, 0.5, 0.0), lat),
    ]
    return CrystalStructure(lattice_vectors_angstrom=lat, sites=sites)


class TestDefectLatticeGasCEAndDiluteEquilibrium(unittest.TestCase):
    """Analytic defect lattice-gas CE factory, dilute Fermi-Dirac limit, and MC STM scope."""

    def test_analytic_defect_ce_single_and_pair_energies(self) -> None:
        prim = _build_two_sublattice_defect_cell()
        cs = build_cluster_space(
            prim,
            site_species={0: ("O", "Va"), 1: ("O", "Va"), 2: ("O", "Va")},
            sublattice_labels={0: "apical", 1: "planar", 2: "planar"},
            pair_cutoff_angstrom=3.2,
            triplet_cutoff_angstrom=0.0,
        )
        # Nearest-neighbor planar-planar distance is sqrt(2^2 + 2^2) = 2.8284 A
        d_pp = math.sqrt(8.0)
        ef_ap = 0.40
        ef_pl = 0.85
        v_pp = 0.25
        e_ref = -12.5

        model = build_defect_lattice_gas_ce(
            cs,
            {"apical": ef_ap, "planar": ef_pl},
            pair_interactions_eV={("planar", "planar", d_pp): v_pp},
            reference_energy_eV_per_prim=e_ref,
        )
        self.assertIsInstance(model, ClusterExpansionModel)

        # Build a 2x2x1 supercell so isolated defects do not self-interact across PBC
        mp = build_supercell_mapping(cs, (2, 2, 1))
        n_sc = len(mp.template_supercell.sites)
        occ_pristine = np.zeros(n_sc, dtype=np.int64)
        e0 = model.predict_energy_per_prim_eV(occ_pristine, mapping=mp) * mp.num_primitive_cells
        # analytic: pristine supercell energy = N_cells * E_ref_prim = 4 * (-12.5) = -50.0 eV
        self.assertTrue(
            within(abs(e0 - 4.0 * e_ref), 1.0e-12),
            "Pristine supercell energy must match N_cells * reference_energy_eV_per_prim",
        )

        # Locate one apical site and two NN planar sites in the 2x2x1 supercell
        specs = cs.site_specs
        ap_sites = [i for i in range(n_sc) if specs[int(mp.sc_to_prim_site[i])].sublattice_label == "apical"]
        pl_sites = [i for i in range(n_sc) if specs[int(mp.sc_to_prim_site[i])].sublattice_label == "planar"]

        # Single isolated apical vacancy
        occ_ap = occ_pristine.copy()
        occ_ap[ap_sites[0]] = 1
        de_ap = model.predict_energy_per_prim_eV(occ_ap, mapping=mp) * mp.num_primitive_cells - e0
        # analytic: isolated apical defect formation energy == ef_ap
        self.assertTrue(
            within(abs(de_ap - ef_ap), 1.0e-12),
            "Isolated apical vacancy formation energy must equal E_f(apical)",
        )

        # Single isolated planar vacancy
        occ_pl = occ_pristine.copy()
        occ_pl[pl_sites[0]] = 1
        de_pl = model.predict_energy_per_prim_eV(occ_pl, mapping=mp) * mp.num_primitive_cells - e0
        # analytic: isolated planar defect formation energy == ef_pl
        self.assertTrue(
            within(abs(de_pl - ef_pl), 1.0e-12),
            "Isolated planar vacancy formation energy must equal E_f(planar)",
        )

        # Find a nearest-neighbor planar-planar pair (distance == sqrt(8) A)
        ham = compile_supercell_hamiltonian(model, (2, 2, 1))
        lat_sc = mp.template_supercell.lattice_vectors_angstrom
        fracs_sc = np.array([s.frac_coords for s in mp.template_supercell.sites], dtype=np.float64)
        nn_pair = None
        for i in pl_sites:
            for j in pl_sites:
                if j <= i:
                    continue
                df = fracs_sc[j] - fracs_sc[i]
                df -= np.rint(df)
                if abs(float(np.linalg.norm(df @ lat_sc)) - d_pp) < 1.0e-4:
                    nn_pair = (i, j)
                    break
            if nn_pair is not None:
                break
        self.assertIsNotNone(nn_pair)
        occ_pair = occ_pristine.copy()
        occ_pair[nn_pair[0]] = 1
        occ_pair[nn_pair[1]] = 1
        de_pair = ham.total_energy_eV(occ_pair) - ham.total_energy_eV(occ_pristine)
        # analytic: divacancy formation energy = 2 * E_f(planar) + V_pp
        self.assertTrue(
            within(abs(de_pair - (2.0 * ef_pl + v_pp)), 1.0e-12),
            "NN divacancy energy must equal 2 * E_f(planar) + V_pp",
        )

    def test_dilute_equilibrium_matches_exact_semi_grand_enumeration(self) -> None:
        prim = _build_two_sublattice_defect_cell()
        cs = build_cluster_space(
            prim,
            site_species={0: ("O", "Va"), 1: ("O", "Va"), 2: ("O", "Va")},
            sublattice_labels={0: "apical", 1: "planar", 2: "planar"},
            pair_cutoff_angstrom=3.2,
            triplet_cutoff_angstrom=0.0,
        )
        model = build_defect_lattice_gas_ce(
            cs,
            {"apical": 0.35, "planar": 0.75},
            reference_energy_eV_per_prim=0.0,
        )
        temps = (600.0, 1000.0, 1500.0)
        mu_vac = 0.15

        dil = evaluate_dilute_defect_equilibrium(
            model,
            temps,
            defect_chemical_potential_eV=mu_vac,
        )
        ex = exact_configurational_thermodynamics(
            model,
            supercell_dims=(2, 1, 1),
            temperatures_K=temps,
            ensemble="semi_grand_canonical",
            chemical_potentials_eV={"Va": mu_vac, "O": 0.0},
        )
        for ti in range(len(temps)):
            pt_ex = ex["points"][ti]
            # analytic: non-interacting semi-grand-canonical lattice gas equals exact Fermi-Dirac
            self.assertTrue(
                within(
                    abs(dil.sublattice_defect_fractions["apical"][ti] - pt_ex["sublattice_occupancies"]["apical"]["Va"]),
                    1.0e-11,
                ),
                "Dilute Fermi-Dirac apical fraction must match exact semi-grand enumeration",
            )
            self.assertTrue(
                within(
                    abs(dil.sublattice_defect_fractions["planar"][ti] - pt_ex["sublattice_occupancies"]["planar"]["Va"]),
                    1.0e-11,
                ),
                "Dilute Fermi-Dirac planar fraction must match exact semi-grand enumeration",
            )
            self.assertTrue(
                within(
                    abs(dil.configurational_entropy_kB_per_prim[ti] - pt_ex["entropy_kB_per_prim"]),
                    1.0e-11,
                ),
                "Dilute configurational entropy must match exact semi-grand enumeration",
            )
            self.assertTrue(
                within(
                    abs(dil.grand_potential_eV_per_prim[ti] - pt_ex["free_energy_eV_per_prim"]),
                    1.0e-11,
                ),
                "Dilute grand potential must match exact semi-grand enumeration",
            )

        # Smoke test: Python MC fallback executes cleanly inside scoped_solver_run
        mc = run_configurational_mc(
            model,
            supercell_dims=(2, 2, 1),
            temperatures_K=(800.0, 1200.0),
            ensemble="semi_grand_canonical",
            chemical_potentials_eV={"Va": mu_vac, "O": 0.0},
            n_equilibration_sweeps=10,
            n_production_sweeps=20,
            use_cpp=False,
            compute_free_energy=False,
            seed=7,
        )
        self.assertEqual(mc.backend, "python")
        self.assertEqual(len(mc.points), 2)


class TestSupercellWannierShellsAndUnfolding(unittest.TestCase):
    """Supercell Wannier spatial-average unfolding and sublattice/shell summarization."""

    def _build_bilayer_prim_and_supercell(
        self,
        *,
        perturbation_meV: float = 0.0,
    ) -> tuple[CrystalStructure, WannierTightBinding, CrystalStructure, WannierTightBinding]:
        lat_p = np.diag([3.8, 3.8, 12.0])
        prim = CrystalStructure(
            lattice_vectors_angstrom=lat_p,
            sites=[
                _make_site(0, "layer_bot", "M", (0.0, 0.0, 0.25), lat_p),
                _make_site(1, "layer_top", "M", (0.0, 0.0, 0.75), lat_p),
            ],
        )
        # 2-orbital bilayer model: onsite eps = (-100, +100) meV, t_perp = -600 meV, t_inplane = -400 meV
        r_prim = np.array(
            [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)],
            dtype=np.int64,
        )
        h_prim = np.zeros((len(r_prim), 2, 2), dtype=np.complex128)
        h_prim[0] = np.array([[-100.0, -600.0], [-600.0, 100.0]], dtype=np.complex128)
        for ir in range(1, len(r_prim)):
            h_prim[ir] = np.array([[-400.0, 0.0], [0.0, -400.0]], dtype=np.complex128)
        prim_wtb = WannierTightBinding(
            num_wann=2,
            r_vectors=r_prim,
            ndegen=np.ones(len(r_prim), dtype=np.int64),
            h_r_meV=h_prim,
            orbital_site_indices=[0, 1],
            orbital_labels=["orb_bot", "orb_top"],
            fermi_energy_meV=0.0,
        )

        # Tile onto a (2, 2, 1) supercell
        dims = (2, 2, 1)
        lat_sc = np.diag([3.8 * dims[0], 3.8 * dims[1], 12.0 * dims[2]])
        sc_sites: list[CrystalSite] = []
        cell_list: list[tuple[int, int, int]] = []
        for ix in range(dims[0]):
            for iy in range(dims[1]):
                cell_list.append((ix, iy, 0))
                for ps in prim.sites:
                    f_sc = (
                        (ps.frac_coords[0] + ix) / dims[0],
                        (ps.frac_coords[1] + iy) / dims[1],
                        ps.frac_coords[2],
                    )
                    sc_sites.append(_make_site(len(sc_sites), ps.label, ps.element, f_sc, lat_sc))
        sc_struct = CrystalStructure(lattice_vectors_angstrom=lat_sc, sites=sc_sites)
        n_sc_orb = len(sc_sites)

        sc_blocks: dict[tuple[int, int, int], np.ndarray] = {}
        cell_to_idx = {c: idx for idx, c in enumerate(cell_list)}
        for c_idx, (ix, iy, iz) in enumerate(cell_list):
            sign_mod = 1.0 if ((ix + iy) % 2 == 0) else -1.0
            for ir, rv in enumerate(r_prim):
                tx = ix + int(rv[0])
                ty = iy + int(rv[1])
                tz = iz + int(rv[2])
                rsc_x, mod_x = divmod(tx, dims[0])
                rsc_y, mod_y = divmod(ty, dims[1])
                rsc_z, mod_z = divmod(tz, dims[2])
                r_sc = (int(rsc_x), int(rsc_y), int(rsc_z))
                t_idx = cell_to_idx[(mod_x, mod_y, mod_z)]
                blk = sc_blocks.setdefault(r_sc, np.zeros((n_sc_orb, n_sc_orb), dtype=np.complex128))
                blk[2 * c_idx : 2 * c_idx + 2, 2 * t_idx : 2 * t_idx + 2] += h_prim[ir]
                if ir == 0 and abs(perturbation_meV) > 0.0:
                    blk[2 * c_idx, 2 * c_idx] += sign_mod * perturbation_meV
                    blk[2 * c_idx + 1, 2 * c_idx + 1] += sign_mod * perturbation_meV

        r_sc_sorted = sorted(sc_blocks.keys())
        sc_wtb = WannierTightBinding(
            num_wann=n_sc_orb,
            r_vectors=np.array(r_sc_sorted, dtype=np.int64),
            ndegen=np.ones(len(r_sc_sorted), dtype=np.int64),
            h_r_meV=np.array([sc_blocks[r] for r in r_sc_sorted], dtype=np.complex128),
            orbital_site_indices=list(range(n_sc_orb)),
            orbital_labels=[("orb_bot" if (i % 2 == 0) else "orb_top") for i in range(n_sc_orb)],
            fermi_energy_meV=0.0,
        )
        return prim, prim_wtb, sc_struct, sc_wtb

    def test_exact_supercell_unfolding_and_perturbation_averaging(self) -> None:
        prim, prim_wtb, sc_struct, sc_wtb = self._build_bilayer_prim_and_supercell(perturbation_meV=0.0)
        unfolded = unfold_supercell_wannier_spatial_average(sc_wtb, sc_struct, prim)
        self.assertEqual(unfolded.supercell_dims, (2, 2, 1))
        self.assertEqual(unfolded.num_primitive_cells, 4)
        # analytic: exact periodic tiling has zero spatial variance and zero Hermiticity error
        self.assertTrue(
            within(unfolded.max_spatial_std_meV, 1.0e-12),
            "Exact tiled supercell must unfold with zero spatial std",
        )
        self.assertTrue(
            within(unfolded.max_hermiticity_error_meV, 1.0e-12),
            "Unfolded primitive Hamiltonian must be strictly Hermitian",
        )

        # Verify exact Bloch eigenvalue reproduction across a 3D k-grid
        max_eig_diff = 0.0
        for kx in (0.0, 0.25, 0.5):
            for ky in (0.0, 0.25, 0.5):
                e_ref = np.linalg.eigvalsh(prim_wtb.bloch_hamiltonian_meV((kx, ky, 0.0)))
                e_unf = np.linalg.eigvalsh(unfolded.primitive_wtb.bloch_hamiltonian_meV((kx, ky, 0.0)))
                max_eig_diff = max(max_eig_diff, float(np.max(np.abs(e_unf - e_ref))))
        # analytic: unfolded Bloch eigenvalues must match primitive model identically
        self.assertTrue(
            within(max_eig_diff, 1.0e-12),
            "Unfolded Bloch eigenvalues must match primitive WannierTightBinding",
        )

        # Zero-mean checkerboard onsite perturbation +-25 meV must average out with exact std == 25 meV
        delta_meV = 25.0
        _, _, sc_struct_p, sc_wtb_p = self._build_bilayer_prim_and_supercell(perturbation_meV=delta_meV)
        unf_p = unfold_supercell_wannier_spatial_average(sc_wtb_p, sc_struct_p, prim)
        # analytic: checkerboard (+delta, -delta, -delta, +delta) has exact population std == delta
        self.assertTrue(
            within(abs(unf_p.max_spatial_std_meV - delta_meV), 1.0e-12),
            "Zero-mean +-delta onsite modulation must yield max_spatial_std_meV == delta",
        )
        e_ref0 = np.linalg.eigvalsh(prim_wtb.bloch_hamiltonian_meV((0.2, 0.3, 0.0)))
        e_unf0 = np.linalg.eigvalsh(unf_p.primitive_wtb.bloch_hamiltonian_meV((0.2, 0.3, 0.0)))
        # analytic: zero-mean perturbation cancels identically in spatial average
        self.assertTrue(
            within(float(np.max(np.abs(e_unf0 - e_ref0))), 1.0e-12),
            "Zero-mean perturbation must cancel identically in spatial-average unfolded bands",
        )

    def test_shell_and_sublattice_summary(self) -> None:
        _, _, sc_struct, sc_wtb = self._build_bilayer_prim_and_supercell(perturbation_meV=0.0)
        rep = summarize_wannier_shells_and_sublattices(sc_wtb, sc_struct, max_distance_angstrom=6.5)
        self.assertEqual(rep.sublattice_names, ("layer_bot", "layer_top"))
        # analytic: onsite crystal fields are -100 meV (layer_bot) and +100 meV (layer_top)
        self.assertTrue(
            within(abs(rep.sublattice_crystal_field_meV["layer_bot"]["orb_bot"] - (-100.0)), 1.0e-12),
            "layer_bot onsite crystal field must equal -100 meV",
        )
        self.assertTrue(
            within(abs(rep.sublattice_crystal_field_meV["layer_top"]["orb_top"] - 100.0), 1.0e-12),
            "layer_top onsite crystal field must equal +100 meV",
        )
        # In-plane NN shell at 3.8 A has H = -400 meV; interlayer shell at 6.0 A has H = -600 meV
        inplane_shells = [
            b for b in rep.bond_shells if abs(b.mean_distance_angstrom - 3.8) < 0.05
        ]
        self.assertEqual(len(inplane_shells), 2)
        for sh in inplane_shells:
            # analytic: in-plane NN hopping H_mn = -400 meV
            self.assertTrue(
                within(abs(sh.mean_real_hr_meV - (-400.0)), 1.0e-12),
                "In-plane NN shell mean H_mn must equal -400 meV",
            )


class TestTwistAveragedFermionConnectedPairingAndStructureFactors(unittest.TestCase):
    """Exact Wick cancellation, density correlation sum rules, and S_{n,s}(q, T) in FTLM & GCTA."""

    def _build_1d_chain_wtb(self, t_meV: float = 100.0) -> WannierTightBinding:
        r_vecs = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0)], dtype=np.int64)
        h_r = np.zeros((3, 1, 1), dtype=np.complex128)
        h_r[1, 0, 0] = -float(t_meV)
        h_r[2, 0, 0] = -float(t_meV)
        return WannierTightBinding(
            num_wann=1,
            r_vectors=r_vecs,
            ndegen=np.ones(3, dtype=np.int64),
            h_r_meV=h_r,
            orbital_site_indices=[0],
            orbital_labels=["s"],
            fermi_energy_meV=0.0,
        )

    def test_gcta_noninteracting_wick_cancellation_and_structure_factors(self) -> None:
        wtb = self._build_1d_chain_wtb(t_meV=100.0)
        temps = np.array([200.0, 500.0, 1000.0], dtype=np.float64)
        q_pts = np.array([[0.0], [math.pi]], dtype=np.float64)

        res0 = run_twist_averaged_fermion_thermodynamics(
            wtb,
            temperatures_K=temps,
            shape=(2,),
            n_twist_grid=4,
            target_density=0.85,
            hubbard_u=0.0,
            compute_observables=True,
            pair_probe_quads=[(0, 1, 0, 1), (0, 0, 1, 1)],
            pair_probe_labels=["nn_singlet", "onsite_offdiag"],
            structure_factor_q_points=q_pts,
        )
        self.assertIsNotNone(res0.pair_singlet_conn)
        self.assertIsNotNone(res0.charge_structure_factor)
        self.assertIsNotNone(res0.spin_structure_factor)

        # analytic: at U=0, per-twist Wick subtraction guarantees P_conn(T) == 0 identically
        max_pconn = float(np.max(np.abs(res0.pair_singlet_conn)))
        self.assertTrue(
            within(max_pconn, 1.0e-12),
            "Non-interacting GCTA P_conn(T) must vanish identically by Wick's theorem",
        )
        # Bochner positivity: S_n(q) >= 0 and S_s(q) >= 0 for every q and T
        self.assertTrue(bool(np.all(res0.charge_structure_factor >= -1.0e-12)))
        self.assertTrue(bool(np.all(res0.spin_structure_factor >= -1.0e-12)))

        # Interacting U > 0 enhances antiferromagnetic S_s(pi) and suppresses charge fluctuations S_n(0)
        res_u = run_twist_averaged_fermion_thermodynamics(
            wtb,
            temperatures_K=temps,
            shape=(2,),
            n_twist_grid=4,
            target_density=1.0,
            hubbard_u=600.0,
            compute_observables=True,
            pair_probe_quads=[(0, 1, 0, 1)],
            pair_probe_labels=["nn_singlet"],
            structure_factor_q_points=q_pts,
        )
        res_u0_hf = run_twist_averaged_fermion_thermodynamics(
            wtb,
            temperatures_K=temps,
            shape=(2,),
            n_twist_grid=4,
            target_density=1.0,
            hubbard_u=0.0,
            compute_observables=True,
            structure_factor_q_points=q_pts,
        )
        # At T = 200 K and half filling, repulsive U suppresses charge fluctuations S_n(0) and enhances S_s(pi)
        self.assertLess(float(res_u.charge_structure_factor[0, 0]), float(res_u0_hf.charge_structure_factor[0, 0]))
        self.assertGreater(float(res_u.spin_structure_factor[0, 1]), float(res_u0_hf.spin_structure_factor[0, 1]))

    def test_ftlm_canonical_density_correlation_sum_rule(self) -> None:
        wtb = self._build_1d_chain_wtb(t_meV=100.0)
        model = FermionGraphModel.from_wannier_cluster(
            wtb,
            shape=(2,),
            bc="periodic",
            hubbard_u=400.0,
            n_elec=2,
            optimize_1d_ordering=False,
        )
        temps = np.array([250.0, 800.0], dtype=np.float64)
        res = run_fermion_ftlm_thermodynamics(
            model,
            temps,
            ensemble="canonical_n",
            compute_observables=True,
        )
        self.assertIsNotNone(res.density_corr_raw)
        self.assertIsNotNone(res.density_corr_conn)
        self.assertEqual(res.density_corr_conn.shape, (2, 2, 2))
        for ti in range(len(temps)):
            # analytic: in fixed-N canonical ensemble, Var(N_tot) = sum_{i,j} (<n_i n_j> - <n_i><n_j>) == 0
            sum_conn = float(np.sum(res.density_corr_conn[ti]))
            self.assertTrue(
                within(abs(sum_conn), 1.0e-12),
                "Canonical fixed-N density_corr_conn must sum to 0 identically",
            )


if __name__ == "__main__":
    unittest.main()
