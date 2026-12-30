// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "boson_eigen.hpp"
#include "broken_symmetry_rpa_eigen.hpp"
#include "camps_eigen.hpp"
#include "cce_eigen.hpp"
#include "classical_mc_eigen.hpp"
#include "clifford_eigen.hpp"
#include "cluster_expansion_eigen.hpp"
#include "dmft_eigen.hpp"
#include "fermion_camps_eigen.hpp"
#include "flex_eigen.hpp"
#include "fluctuation_rpa_eigen.hpp"
#include "ftlm_tpq_eigen.hpp"
#include "impurity_eigen.hpp"
#include "jkgamma_eigen.hpp"
#include "kame_concurrency.hpp"
#include "kitaev_eigen.hpp"
#include "kondo_eigen.hpp"
#include "lattice_graph_camps_eigen.hpp"
#include "mps_dynamics_eigen.hpp"
#include "multilayer_hubbard_eigen.hpp"
#include "nambu_sc_eigen.hpp"
#include "plateaus_eigen.hpp"
#include "rixs_raman_eigen.hpp"
#include "spin1_eigen.hpp"
#include "spin_ice_eigen.hpp"
#include "sse_qmc_eigen.hpp"
#include "statevector_eigen.hpp"
#include "symmetry_eigen.hpp"
#include "thermo_eigen.hpp"
#include "tj_eigen.hpp"
#include "versor_eigen.hpp"

// Instantiate kamestm lock-free Node templates in this single translation unit.
#include "transaction_impl.h"
template class Transactional::Node<equipoise::QmcLadderStmNode>;
template class Transactional::Node<equipoise::CampsFieldStmNode>;
template class Transactional::Node<equipoise::RunTelemetryStmNode>;

namespace py = pybind11;

namespace equipoise {

namespace {

RowMatXcd py_arr_to_rowmat_cd(const py::handle& h_arr) {
    py::array_t<cd_t, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(h_arr);
    if (arr.ndim() != 2) {
        throw std::invalid_argument("Expected 2D complex array in py_arr_to_rowmat_cd");
    }
    RowMatXcd out(arr.shape(0), arr.shape(1));
    if (out.size() > 0) {
        std::memcpy(out.data(), arr.data(), static_cast<size_t>(out.size()) * sizeof(cd_t));
    }
    return out;
}

MpoSiteTensorCpp py_arr_to_mpo_site_cpp(const py::handle& h_arr) {
    py::array_t<cd_t, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(h_arr);
    if (arr.ndim() != 4 || arr.shape(1) != arr.shape(2)) {
        throw std::invalid_argument("Expected 4D (wl, d, d, wr) MPO tensor array");
    }
    MpoSiteTensorCpp out(static_cast<int>(arr.shape(0)), static_cast<int>(arr.shape(1)), static_cast<int>(arr.shape(3)));
    if (!out.data.empty()) {
        std::memcpy(out.data.data(), arr.data(), out.data.size() * sizeof(cd_t));
    }
    return out;
}

SuperSiteTensorCpp py_arr_to_super_site_cpp(const py::handle& h_arr) {
    py::array_t<cd_t, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(h_arr);
    if (arr.ndim() != 4 || arr.shape(1) != arr.shape(2)) {
        throw std::invalid_argument("Expected 4D (cl, d, d, cr) super-site tensor array");
    }
    SuperSiteTensorCpp out(static_cast<int>(arr.shape(0)), static_cast<int>(arr.shape(1)), static_cast<int>(arr.shape(3)));
    if (!out.data.empty()) {
        std::memcpy(out.data.data(), arr.data(), out.data.size() * sizeof(cd_t));
    }
    return out;
}

py::array_t<cd_t> super_site_cpp_to_py_arr(const SuperSiteTensorCpp& st) {
    py::array_t<cd_t> arr({st.cl, st.d, st.d, st.cr});
    if (!st.data.empty()) {
        std::memcpy(arr.mutable_data(), st.data.data(), st.data.size() * sizeof(cd_t));
    }
    return arr;
}

PurificationHamiltonianInputCpp parse_purif_ham_from_py(const py::dict& d_in) {
    PurificationHamiltonianInputCpp h;
    h.num_sites = py::cast<int>(d_in["num_sites"]);
    h.d = py::cast<int>(d_in["d"]);
    h.const_shift_meV = py::cast<double>(d_in["const_shift_meV"]);
    h.u_inf_meV = (d_in.contains("u_inf_meV") && !d_in["u_inf_meV"].is_none())
                      ? py::cast<double>(d_in["u_inf_meV"])
                      : h.const_shift_meV;
    h.energy_scale_typical_meV = py::cast<double>(d_in["energy_scale_typical_meV"]);

    if (d_in.contains("bond_hs") && !d_in["bond_hs"].is_none()) {
        py::sequence seq_b = py::cast<py::sequence>(d_in["bond_hs"]);
        h.bond_hs.reserve(py::len(seq_b));
        for (auto item : seq_b) h.bond_hs.push_back(py_arr_to_rowmat_cd(item));
    }
    py::sequence seq_m = py::cast<py::sequence>(d_in["mpo_tensors"]);
    h.mpo_sites.reserve(py::len(seq_m));
    for (auto item : seq_m) h.mpo_sites.push_back(py_arr_to_mpo_site_cpp(item));

    if (d_in.contains("mag_site_ops") && !d_in["mag_site_ops"].is_none()) {
        py::sequence seq3 = py::cast<py::sequence>(d_in["mag_site_ops"]);
        for (int a = 0; a < 3 && a < static_cast<int>(py::len(seq3)); ++a) {
            if (seq3[a].is_none()) continue;
            py::sequence sa = py::cast<py::sequence>(seq3[a]);
            h.mag_site_ops[static_cast<size_t>(a)].reserve(py::len(sa));
            for (auto m_it : sa) h.mag_site_ops[static_cast<size_t>(a)].push_back(py_arr_to_rowmat_cd(m_it));
        }
    }
    if (d_in.contains("mag_mpos") && !d_in["mag_mpos"].is_none()) {
        py::sequence seq3m = py::cast<py::sequence>(d_in["mag_mpos"]);
        for (int a = 0; a < 3 && a < static_cast<int>(py::len(seq3m)); ++a) {
            if (seq3m[a].is_none()) continue;
            py::sequence w_seq = py::cast<py::sequence>(seq3m[a]);
            h.mag_mpos[static_cast<size_t>(a)].reserve(py::len(w_seq));
            for (auto w_it : w_seq) h.mag_mpos[static_cast<size_t>(a)].push_back(py_arr_to_mpo_site_cpp(w_it));
        }
    }
    if (d_in.contains("mag_commutes") && !d_in["mag_commutes"].is_none()) {
        py::sequence mc = py::cast<py::sequence>(d_in["mag_commutes"]);
        for (int a = 0; a < 3 && a < static_cast<int>(py::len(mc)); ++a) {
            h.mag_commutes[static_cast<size_t>(a)] = py::cast<bool>(mc[a]);
        }
    }
    if (d_in.contains("init_tensors") && !d_in["init_tensors"].is_none()) {
        py::sequence seq_init = py::cast<py::sequence>(d_in["init_tensors"]);
        h.init_tensors.reserve(py::len(seq_init));
        for (auto t_it : seq_init) h.init_tensors.push_back(py_arr_to_super_site_cpp(t_it));
    }
    if (d_in.contains("init_ln_z0") && !d_in["init_ln_z0"].is_none()) {
        h.has_init_ln_z0 = true;
        h.init_ln_z0 = py::cast<double>(d_in["init_ln_z0"]);
    }
    if (d_in.contains("super_site_dq") && !d_in["super_site_dq"].is_none()) {
        py::sequence seq_dq = py::cast<py::sequence>(d_in["super_site_dq"]);
        h.super_site_dq.reserve(py::len(seq_dq));
        for (auto q_it : seq_dq) h.super_site_dq.push_back(py::cast<int>(q_it));
    }
    if (d_in.contains("init_bond_charges") && !d_in["init_bond_charges"].is_none()) {
        py::sequence seq_bc = py::cast<py::sequence>(d_in["init_bond_charges"]);
        h.init_bond_charges.reserve(py::len(seq_bc));
        for (auto bc_it : seq_bc) {
            py::sequence row_s = py::cast<py::sequence>(bc_it);
            std::vector<int> row_v;
            row_v.reserve(py::len(row_s));
            for (auto q_it : row_s) row_v.push_back(py::cast<int>(q_it));
            h.init_bond_charges.push_back(std::move(row_v));
        }
    }
    return h;
}

py::dict purif_traj_to_py_dict(const PurificationTrajectoryOutCpp& tr, bool include_states = false) {
    py::dict d;
    d["ln_z"] = tr.ln_z;
    d["u_tot"] = tr.u_tot;
    d["var_h"] = tr.var_h;
    d["du_dbeta"] = tr.du_dbeta;
    d["mag_tot"] = tr.mag_tot;
    const int m_pts = static_cast<int>(tr.ln_z.size());
    py::array_t<double> cov3({m_pts, 3, 3});
    auto cov_mut = cov3.mutable_unchecked<3>();
    for (int i = 0; i < m_pts; ++i) {
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) cov_mut(i, a, b) = tr.cov_comm_flat(i, a * 3 + b);
        }
    }
    d["cov_comm"] = cov3;
    d["half_s"] = tr.half_s;
    d["max_s"] = tr.max_s;
    d["max_chi"] = tr.max_chi;
    d["moves"] = tr.moves;
    d["max_discarded_weight"] = tr.max_discarded_weight;
    d["cumulative_discarded_weight"] = tr.cumulative_discarded_weight;
    if (include_states) {
        py::list states_py;
        for (const auto& st_vec : tr.saved_states) {
            py::list one_st;
            for (const auto& site_t : st_vec) one_st.append(super_site_cpp_to_py_arr(site_t));
            states_py.append(std::move(one_st));
        }
        d["saved_states"] = std::move(states_py);
    }
    return d;
}

py::dict camps_result_to_py_dict(const CampsRunResultCpp& r) {
    py::dict d;
    d["energy"] = r.energy;
    d["energy_per_spin"] = r.energy_per_spin;
    d["sweep_energies"] = r.sweep_energies;
    d["mps_bond_entropies"] = r.mps_bond_entropies;
    d["mps_half_cut_entropy"] = r.mps_half_cut_entropy;
    d["mps_max_entropy"] = r.mps_max_entropy;
    d["plaquette_fluxes"] = r.plaquette_fluxes;
    d["mean_flux"] = r.mean_flux;
    d["magnetization"] = r.magnetization;
    d["mag_111"] = r.mag_111;
    d["num_clifford_gates"] = r.num_clifford_gates;
    d["disentangle_moves"] = r.disentangle_moves;
    d["max_bond_dim_used"] = r.max_bond_dim_used;
    return d;
}

py::dict fermionic_obs_to_py_dict(const FermionicObservablesCpp& r) {
    py::dict d;
    d["energy"] = r.energy;
    d["energy_per_site"] = r.energy_per_site;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_variance"] = std::isnan(r.energy_variance) ? py::object(py::none()) : py::cast(r.energy_variance);
    d["converged"] = r.converged;
    d["lanczos_iterations"] = r.lanczos_iterations;
    d["gap"] = r.gap;
    if (std::isnan(r.spin_gap)) {
        d["spin_gap"] = py::none();
    } else {
        d["spin_gap"] = r.spin_gap;
    }
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["max_entropy"] = r.max_entropy;
    if (r.bond_entropies.size() > 0) d["bond_entropies"] = r.bond_entropies;
    if (r.sweep_energies.size() > 0) d["sweep_energies"] = r.sweep_energies;
    d["fermion_parity"] = r.fermion_parity;
    d["fermion_parity_error"] = r.fermion_parity_error;
    d["n_elec_expectation"] = r.n_elec_expectation;
    d["particle_number_variance"] = r.particle_number_variance;
    d["hole_doping"] = r.hole_doping;
    d["magic_m2"] = r.magic_m2;
    d["sector_dimension"] = r.sector_dimension;
    d["num_clifford_gates"] = r.num_clifford_gates;
    d["disentangle_moves"] = r.disentangle_moves;
    d["max_bond_dim_used"] = r.max_bond_dim_used;
    if (!r.clifford_coset_space.empty()) d["clifford_coset_space"] = r.clifford_coset_space;
    d["pair_distances"] = r.pair_distances;
    d["bond_pair_distances"] = r.bond_pair_distances;
    d["density_distances"] = r.density_distances;
    d["density_corr_conn"] = r.density_corr_conn;
    d["pair_triplet_pwave_raw"] = r.pair_triplet_pwave_raw;
    d["pair_triplet_pwave_conn"] = r.pair_triplet_pwave_conn;
    d["pair_triplet_pwave_conn_nonlocal_sum"] = r.pair_triplet_pwave_conn_nonlocal_sum;
    if (r.spinful) {
        d["n_up_expectation"] = r.n_up_expectation;
        d["n_down_expectation"] = r.n_down_expectation;
        d["double_occupancy"] = r.double_occupancy;
        d["pair_swave_raw"] = r.pair_swave_raw;
        d["pair_swave_conn"] = r.pair_swave_conn;
        d["pair_bond_singlet_raw"] = r.pair_bond_singlet_raw;
        d["pair_bond_singlet_conn"] = r.pair_bond_singlet_conn;
        d["spin_zz_corr"] = r.spin_zz_corr;
        d["pair_swave_conn_nonlocal_sum"] = r.pair_swave_conn_nonlocal_sum;
        d["pair_bond_singlet_conn_nonlocal_sum"] = r.pair_bond_singlet_conn_nonlocal_sum;
        if (r.is_2d) {
            d["mean_rung_sz_corr"] = r.mean_rung_sz_corr;
            d["pair_rung_singlet_raw"] = r.pair_bond_singlet_raw;
            d["pair_rung_singlet_conn"] = r.pair_bond_singlet_conn;
            d["pair_rung_singlet_conn_nonlocal_sum"] = r.pair_bond_singlet_conn_nonlocal_sum;
            d["leg_pair_distances"] = r.leg_pair_distances;
            d["pair_leg_singlet_raw"] = r.pair_leg_singlet_raw;
            d["pair_leg_singlet_conn"] = r.pair_leg_singlet_conn;
            d["pair_leg_singlet_conn_nonlocal_sum"] = r.pair_leg_singlet_conn_nonlocal_sum;
            d["cross_pair_distances"] = r.cross_pair_distances;
            d["pair_rung_leg_cross_raw"] = r.pair_rung_leg_cross_raw;
            d["pair_rung_leg_cross_conn"] = r.pair_rung_leg_cross_conn;
            d["pair_rung_leg_cross_conn_sum"] = r.pair_rung_leg_cross_conn_sum;
            d["d_wave_sign_reversal_verified"] = r.d_wave_sign_reversal_verified;
            py::dict ch;
            ch["d_wave_rung_singlet"] = r.d_wave_sign_reversal_verified ? r.pair_bond_singlet_conn_nonlocal_sum : 0.0;
            ch["rung_singlet"] = r.pair_bond_singlet_conn_nonlocal_sum;
            ch["rung_leg_cross_singlet"] = r.pair_rung_leg_cross_conn_sum;
            ch["leg_singlet"] = r.pair_leg_singlet_conn_nonlocal_sum;
            ch["onsite_singlet_s_wave"] = r.pair_swave_conn_nonlocal_sum;
            ch["rung_triplet_p_wave"] = r.pair_triplet_pwave_conn_nonlocal_sum;
            d["integrated_nonlocal_pair_conn"] = ch;
        } else {
            py::dict ch;
            ch["onsite_singlet_s_wave"] = r.pair_swave_conn_nonlocal_sum;
            ch["bond_singlet_extended_s_d"] = r.pair_bond_singlet_conn_nonlocal_sum;
            ch["bond_triplet_p_wave"] = r.pair_triplet_pwave_conn_nonlocal_sum;
            d["integrated_nonlocal_pair_conn"] = ch;
        }
    } else {
        py::dict ch;
        ch["spinless_triplet_p_wave"] = r.pair_triplet_pwave_conn_nonlocal_sum;
        d["integrated_nonlocal_pair_conn"] = ch;
    }
    d["dominant_pairing_candidate"] = r.dominant_pairing_candidate;
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict spin1_obs_to_py_dict(const Spin1ObservablesCpp& r) {
    py::dict d;
    d["family"] = "spin1_haldane_chain";
    d["local_dim"] = r.local_dim;
    d["num_sites"] = r.num_sites;
    d["bc"] = r.bc;
    d["sector_dimension"] = r.sector_dimension;
    d["energy"] = r.energy;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_per_bond"] = r.energy_per_bond;
    d["energy_variance"] = r.energy_variance;
    d["gap"] = r.has_lowest_gap ? py::cast(r.lowest_gap) : (r.has_gap ? py::cast(r.haldane_gap) : py::none());
    d["haldane_gap"] = r.has_gap ? py::cast(r.haldane_gap) : py::none();
    d["intra_sector_gap"] = r.has_intra_gap ? py::cast(r.intra_sector_gap) : py::none();
    d["edge_triplet_splitting"] = r.has_edge_splitting ? py::cast(r.edge_triplet_splitting) : py::none();
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["entanglement_spectrum"] = r.entanglement_spectrum;
    d["spt_entanglement_spectrum_sz1"] =
        r.has_spt_sz1 ? py::cast(r.spt_entanglement_spectrum_sz1) : py::none();
    d["spt_entanglement_doublet_splitting"] = r.spt_entanglement_doublet_splitting;
    d["aklt_exact_energy_abs_error"] =
        r.has_aklt_check ? py::cast(r.aklt_exact_energy_abs_error) : py::none();
    if (r.has_aklt_fidelity) {
        d["aklt_exact_mps_fidelity"] = r.aklt_exact_mps_fidelity;
    }
    d["local_sz"] = r.local_sz;
    d["total_sz"] = r.total_sz;
    d["sz_variance"] = r.sz_variance;
    d["edge_spin_left"] = r.edge_spin_left;
    d["edge_spin_right"] = r.edge_spin_right;
    if (r.has_edge_polarized) {
        d["edge_polarized_sz_profile"] = r.edge_polarized_sz_profile;
        d["edge_spin_left_polarized"] = r.edge_spin_left_polarized;
        d["edge_spin_right_polarized"] = r.edge_spin_right_polarized;
    }
    d["distances"] = r.distances;
    d["string_order_corr"] = r.string_order_corr;
    d["string_order_bulk"] = r.string_order_bulk;
    py::list win;
    win.append(r.string_order_window[0]);
    win.append(r.string_order_window[1]);
    d["string_order_window"] = win;
    d["spin_zz_corr"] = r.spin_zz_corr;
    d["staggered_zz_corr"] = r.staggered_zz_corr;
    d["staggered_zz_bulk"] = r.staggered_zz_bulk;
    d["spin_dot_corr"] = r.spin_dot_corr;
    d["vacancy_sites"] = py::list();
    d["local_s2_profile"] = r.local_s2_profile;
    d["block_lengths"] = r.block_lengths;
    d["block_s2_profile"] = r.block_s2_profile;
    d["block_sz2_profile"] = r.block_sz2_profile;
    if (r.has_aklt_block_s2) {
        d["aklt_block_s2_asymptotic"] = r.aklt_block_s2_asymptotic;
    }
    if (r.sweep_energies.size() > 0) d["sweep_energies"] = r.sweep_energies;
    if (r.bond_entropies.size() > 0) d["bond_entropies"] = r.bond_entropies;
    d["max_bond_dim_used"] = r.max_bond_dim_used;
    d["chi_max"] = r.chi_max;
    d["phase_diagnosis"] = r.phase_diagnosis;
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict boson_obs_to_py_dict(const BosonObservablesCpp& r) {
    py::dict d;
    d["family"] = "bose_hubbard_1d";
    d["local_dim"] = r.local_dim;
    d["n_max"] = r.n_max;
    d["num_sites"] = r.num_sites;
    d["n_bosons"] = r.n_bosons;
    d["bc"] = r.bc;
    d["sector_dimension"] = r.sector_dimension;
    d["energy"] = r.energy;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_per_site"] = r.energy_per_site;
    d["energy_variance"] = r.energy_variance;
    if (r.has_mott_gap) {
        d["gap"] = r.mott_charge_gap;
        d["mott_charge_gap"] = r.mott_charge_gap;
        d["mu_plus"] = r.mu_plus;
        d["mu_minus"] = r.mu_minus;
    } else {
        d["gap"] = r.has_neutral_gap ? py::cast(r.neutral_gap) : py::none();
        d["mott_charge_gap"] = py::none();
        d["mu_plus"] = py::none();
        d["mu_minus"] = py::none();
    }
    d["neutral_gap"] = r.has_neutral_gap ? py::cast(r.neutral_gap) : py::none();
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["entanglement_spectrum"] = r.entanglement_spectrum;
    d["local_density"] = r.local_density;
    d["n_bosons_expectation"] = r.n_bosons_expectation;
    d["filling"] = r.filling;
    d["particle_number_variance"] = r.particle_number_variance;
    d["onsite_number_variance"] = r.onsite_number_variance;
    d["cutoff_occupancy_profile"] = r.cutoff_occupancy_profile;
    d["max_cutoff_occupancy_prob"] = r.max_cutoff_occupancy_prob;
    d["mean_cutoff_occupancy_prob"] = r.mean_cutoff_occupancy_prob;
    d["condensate_eigenvalue"] = r.condensate_eigenvalue;
    d["condensate_fraction"] = r.condensate_fraction;
    d["natural_orbital_occupations"] = r.natural_orbital_occupations;
    d["condensate_orbital_density"] = r.condensate_orbital_density;
    d["momenta_over_pi"] = r.momenta_over_pi;
    d["momentum_distribution"] = r.momentum_distribution;
    d["n_k0"] = r.n_k0;
    d["n_k0_fraction"] = r.n_k0_fraction;
    d["density_structure_factor"] = r.density_structure_factor;
    d["cdw_structure_factor"] = r.cdw_structure_factor;
    d["staggered_density_bulk"] = r.staggered_density_bulk;
    d["luttinger_K_est"] = r.luttinger_K_est;
    d["luttinger_K_analytic"] = r.has_luttinger_K_analytic ? py::cast(r.luttinger_K_analytic) : py::none();
    d["luttinger_K_abs_error"] = r.has_luttinger_K_analytic ? py::cast(r.luttinger_K_abs_error) : py::none();
    py::dict ana;
    ana["regime"] = r.bosonization_regime;
    ana["luttinger_K_analytic"] = r.has_luttinger_K_analytic ? py::cast(r.luttinger_K_analytic) : py::none();
    if (r.has_delta_xxz) ana["delta_xxz"] = r.delta_xxz;
    if (r.has_sound_velocity_analytic) ana["sound_velocity_analytic"] = r.sound_velocity_analytic;
    if (r.has_one_body_decay_exponent) ana["one_body_decay_exponent"] = r.one_body_decay_exponent;
    if (r.has_bogoliubov_ref) {
        ana["luttinger_K_bogoliubov"] = r.luttinger_K_bogoliubov;
        ana["luttinger_K_bogoliubov_finite_q1"] = r.luttinger_K_bogoliubov_finite_q1;
        ana["sound_velocity_bogoliubov"] = r.sound_velocity_bogoliubov;
        ana["bkt_unit_filling_critical_K"] = r.has_bkt_critical_K ? py::cast(r.bkt_unit_filling_critical_K) : py::none();
    }
    d["analytical_bosonization"] = ana;
    d["distances"] = r.distances;
    d["one_body_corr"] = r.one_body_corr;
    d["density_corr_conn"] = r.density_corr_conn;
    if (r.sweep_energies.size() > 0) d["sweep_energies"] = r.sweep_energies;
    if (r.bond_entropies.size() > 0) d["bond_entropies"] = r.bond_entropies;
    d["max_bond_dim_used"] = r.max_bond_dim_used;
    d["chi_max"] = r.chi_max;
    d["phase_diagnosis"] = r.phase_diagnosis;
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict impurity_obs_to_py_dict(const ImpurityObservablesCpp& r) {
    py::dict d;
    d["energy"] = r.energy;
    d["penalized_energy"] = std::isnan(r.penalized_energy) ? py::none() : py::cast(r.penalized_energy);
    if (!std::isnan(r.scan_phase1_penalized_energy)) d["scan_phase1_penalized_energy"] = r.scan_phase1_penalized_energy;
    d["energy_per_site"] = r.energy_per_site;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_variance"] = std::isnan(r.energy_variance) ? py::object(py::none()) : py::cast(r.energy_variance);
    d["converged"] = r.converged;
    d["gap"] = std::isnan(r.gap) ? py::none() : py::cast(r.gap);
    d["spin_gap"] = std::isnan(r.spin_gap) ? py::none() : py::cast(r.spin_gap);
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["max_entropy"] = r.max_entropy;
    d["impurity_entanglement_entropy"] = r.impurity_entanglement_entropy;
    if (!r.impurity_schmidt_spectrum.empty()) d["impurity_schmidt_spectrum"] = r.impurity_schmidt_spectrum;
    if (!r.entanglement_spectrum.empty()) d["entanglement_spectrum"] = r.entanglement_spectrum;
    if (r.bond_entropies.size() > 0) d["bond_entropies"] = r.bond_entropies;
    if (r.sweep_energies.size() > 0) d["sweep_energies"] = r.sweep_energies;
    d["fermion_parity"] = r.fermion_parity;
    d["fermion_parity_error"] = r.fermion_parity_error;
    d["n_up_expectation"] = r.n_up_expectation;
    d["n_down_expectation"] = r.n_down_expectation;
    d["n_elec_expectation"] = r.n_elec_expectation;
    d["particle_number_variance"] = r.particle_number_variance;
    d["sector_dimension"] = r.sector_dimension;
    if (!r.clifford_coset_space.empty()) {
        d["num_clifford_gates"] = r.num_clifford_gates;
        d["disentangle_moves"] = r.disentangle_moves;
        d["max_bond_dim_used"] = r.max_bond_dim_used;
        d["clifford_coset_space"] = r.clifford_coset_space;
    }
    d["hybridization_gamma0"] = r.hybridization_gamma0;
    d["eps_f"] = r.eps_f;
    d["impurity_occupancy"] = r.impurity_occupancy;
    d["impurity_double_occupancy"] = r.impurity_double_occupancy;
    py::dict probs;
    probs["empty"] = r.prob_empty;
    probs["up"] = r.prob_up;
    probs["down"] = r.prob_down;
    probs["double"] = r.prob_double;
    d["impurity_state_probabilities"] = probs;
    d["impurity_s2"] = r.impurity_s2;
    d["impurity_bath_singlet_sum"] = r.impurity_bath_singlet_sum;
    d["total_spin_s2"] = r.total_spin_s2;
    d["kondo_screening_half_radius"] =
        std::isnan(r.kondo_screening_half_radius) ? py::none() : py::cast(r.kondo_screening_half_radius);
    d["distances"] = r.distances;
    d["block_lengths"] = r.block_lengths;
    d["local_density"] = r.local_density;
    d["local_sz"] = r.local_sz;
    d["local_double_occupancy"] = r.local_double_occupancy;
    d["local_s2_profile"] = r.local_s2_profile;
    d["impurity_spin_corr"] = r.impurity_spin_corr;
    d["cumulative_screening_s2"] = r.cumulative_screening_s2;
    d["block_s2_profile"] = r.block_s2_profile;
    d["block_sz2_profile"] = r.block_sz2_profile;
    d["regime_diagnosis"] = r.regime_diagnosis;
    if (r.has_spectral) {
        d["spectral_eta"] = r.spectral_eta;
        d["omega_grid"] = r.omega_grid;
        d["spectral_A_imp"] = r.spectral_A_imp;
        d["spectral_A_up"] = r.spectral_A_up;
        d["spectral_A_down"] = r.spectral_A_down;
        d["greens_re_imp"] = r.greens_re_imp;
        d["greens_im_imp"] = r.greens_im_imp;
        d["spectral_weight_sum"] = r.spectral_weight_sum;
        d["spectral_first_moment"] = r.spectral_first_moment;
        d["spectral_first_moment_exact"] = r.spectral_first_moment_exact;
        d["spectral_first_moment_error"] = r.spectral_first_moment_error;
        d["kondo_peak_A0"] = r.kondo_peak_A0;
        d["kondo_low_energy_window"] = r.kondo_low_energy_window;
        d["kondo_low_energy_weight"] = r.kondo_low_energy_weight;
        d["hubbard_satellite_omega_pos"] =
            std::isnan(r.hubbard_satellite_omega_pos) ? py::none() : py::cast(r.hubbard_satellite_omega_pos);
        d["hubbard_satellite_A_max"] =
            std::isnan(r.hubbard_satellite_A_max) ? py::none() : py::cast(r.hubbard_satellite_A_max);
    }
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict multilayer_hubbard_obs_to_py_dict(const MultilayerHubbardObservablesCpp& r) {
    py::dict d;
    d["family"] = "multilayer_hubbard_2d";
    d["method"] = r.method;
    d["lx"] = r.lx;
    d["ly"] = r.ly;
    d["n_layers"] = r.n_layers;
    d["n_sites"] = r.n_sites;
    d["num_qubits"] = r.num_qubits;
    d["bc_x"] = r.periodic_x ? "periodic" : "open";
    d["bc_y"] = r.periodic_y ? "periodic" : "open";
    d["t"] = r.t;
    d["t_prime"] = r.t_prime;
    d["t_perp"] = r.t_perp;
    d["U"] = r.U;
    d["J_perp"] = r.J_perp;
    d["V_perp"] = r.V_perp;
    d["V_intra"] = r.V_intra;
    d["delta_eps_inner"] = r.delta_eps_inner;
    d["layer_potentials"] = r.layer_potentials;
    d["hz"] = r.hz;
    d["n_up"] = r.n_up;
    d["n_down"] = r.n_down;
    d["n_elec"] = r.n_elec;
    d["filling"] = r.filling;
    d["hole_doping"] = r.hole_doping;
    d["sector_dimension"] = r.sector_dimension;
    d["energy"] = r.energy;
    d["ground_energy"] = r.energy;
    d["energy_per_site"] = r.energy_per_site;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_variance"] = std::isnan(r.energy_variance) ? py::none() : py::cast(r.energy_variance);
    d["converged"] = r.converged;
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["site_density"] = r.site_density;
    d["site_sz"] = r.site_sz;
    d["site_double_occupancy"] = r.site_double_occupancy;
    d["spin_corr_matrix"] = r.spin_corr_matrix;
    d["pair_onsite_swave_nonlocal_sum"] = r.pair_onsite_swave_nonlocal_sum;
    d["pair_interlayer_rung_matrix_conn"] = r.pair_interlayer_rung_matrix_conn;
    d["pair_interlayer_rung_matrix_raw"] = r.pair_interlayer_rung_matrix_raw;
    d["pair_intralayer_bond_matrix_conn"] = r.pair_intralayer_bond_matrix_conn;
    if (r.n_layers == 2 && !std::isnan(r.pair_band_BA_interband_nonlocal_sum)) {
        d["pair_band_BB_nonlocal_sum"] = r.pair_band_BB_nonlocal_sum;
        d["pair_band_AA_nonlocal_sum"] = r.pair_band_AA_nonlocal_sum;
        d["pair_band_BA_interband_nonlocal_sum"] = r.pair_band_BA_interband_nonlocal_sum;
        d["pair_spm_band_contrast_nonlocal_sum"] = r.pair_spm_band_contrast_nonlocal_sum;
    } else {
        d["pair_band_BB_nonlocal_sum"] = py::none();
        d["pair_band_AA_nonlocal_sum"] = py::none();
        d["pair_band_BA_interband_nonlocal_sum"] = py::none();
        d["pair_spm_band_contrast_nonlocal_sum"] = py::none();
    }
    if (r.method == "ed") {
        d["lanczos_iterations"] = r.lanczos_iterations;
        d["intra_sector_gap"] = std::isnan(r.intra_sector_gap) ? py::none() : py::cast(r.intra_sector_gap);
        d["spin_gap"] = std::isnan(r.spin_gap) ? py::none() : py::cast(r.spin_gap);
        d["charge_gap"] = std::isnan(r.charge_gap) ? py::none() : py::cast(r.charge_gap);
        if (!std::isnan(r.spin_gap)) d["gap"] = r.spin_gap;
        else if (!std::isnan(r.intra_sector_gap)) d["gap"] = r.intra_sector_gap;
        else d["gap"] = py::none();
        d["backend"] = "cpp20_eigen_multilayer_kronecker_lanczos";
    } else {
        d["chi_max"] = r.chi_max;
        d["n_sweeps"] = r.n_sweeps;
        d["penalty_weight"] = r.penalty_weight;
        d["penalized_energy"] = r.penalized_energy;
        d["mps_bond_entropies"] = r.mps_bond_entropies;
        d["mps_max_entropy"] = r.mps_max_entropy;
        d["mean_interlayer_bond_entropy"] = r.mean_interlayer_bond_entropy;
        d["mean_intercolumn_bond_entropy"] = r.mean_intercolumn_bond_entropy;
        d["num_clifford_gates"] = r.num_clifford_gates;
        d["disentangle_moves"] = r.disentangle_moves;
        d["max_bond_dim_used"] = r.max_bond_dim_used;
        d["measured_n_up"] = r.measured_n_up;
        d["measured_n_down"] = r.measured_n_down;
        d["measured_n_elec"] = r.measured_n_elec;
        d["fermion_parity_expectation"] = r.fermion_parity_expectation;
        d["backend"] = (r.method == "camps")
                           ? "cpp20_eigen_multilayer_12coset_camps"
                           : ((r.method == "camps_u1") ? "cpp20_eigen_multilayer_4coset_u1_camps" : "cpp20_eigen_multilayer_mps");
    }
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict jkgamma_obs_to_py_dict(const JKGammaObservablesCpp& r) {
    py::dict d;
    d["energy"] = r.energy;
    d["energy_per_spin"] = r.energy_per_spin;
    d["first_excited_energy"] = r.first_excited_energy;
    d["gap"] = r.gap;
    d["excited_overlap"] = r.excited_overlap;
    d["energy_variance"] = r.energy_variance;
    d["magic_m2"] = r.magic_m2;
    d["local_spins"] = r.local_spins;
    d["magnetization"] = r.magnetization;
    d["mag_parallel"] = r.mag_parallel;
    d["mag_c_star"] = r.mag_c_star;
    d["spin_corr"] = r.spin_corr;
    d["spin_corr_conn"] = r.spin_corr_conn;
    d["s_neel"] = r.s_neel;
    d["s_neel_conn"] = r.s_neel_conn;
    d["m_neel"] = r.m_neel;
    d["m_neel_bragg"] = r.m_neel_bragg;
    d["s_zigzag_xyz"] = r.s_zigzag_xyz;
    d["s_zigzag_conn_xyz"] = r.s_zigzag_conn_xyz;
    d["s_zigzag_max"] = r.s_zigzag_max;
    d["s_zigzag_conn_max"] = r.s_zigzag_conn_max;
    d["m_zigzag"] = r.m_zigzag;
    d["m_zigzag_bragg"] = r.m_zigzag_bragg;
    d["s_stripy_xyz"] = r.s_stripy_xyz;
    d["s_stripy_conn_xyz"] = r.s_stripy_conn_xyz;
    d["s_stripy_max"] = r.s_stripy_max;
    d["s_stripy_conn_max"] = r.s_stripy_conn_max;
    d["m_stripy"] = r.m_stripy;
    d["m_stripy_bragg"] = r.m_stripy_bragg;
    d["s_fm"] = r.s_fm;
    d["s_fm_conn"] = r.s_fm_conn;
    d["m_fm"] = r.m_fm;
    d["m_fm_conn"] = r.m_fm_conn;
    d["m_fm_bragg"] = r.m_fm_bragg;
    d["plaquette_fluxes"] = r.plaquette_fluxes;
    d["mean_flux"] = r.mean_flux;
    d["flux_corr"] = r.flux_corr;
    d["flux_corr_conn"] = r.flux_corr_conn;
    d["nn_flux_corr"] = r.nn_flux_corr;
    d["nn_flux_corr_conn"] = r.nn_flux_corr_conn;
    d["sweep_energies"] = r.sweep_energies;
    d["bond_entropies"] = r.bond_entropies;
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["max_entropy"] = r.max_entropy;
    d["num_clifford_gates"] = r.num_clifford_gates;
    d["disentangle_moves"] = r.disentangle_moves;
    d["max_bond_dim_used"] = r.max_bond_dim_used;
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

std::shared_ptr<MziMeshCircuitCpp> mzi_circuit_from_py_layers(
    int num_modes,
    int dim_n,
    bool compact_row0,
    const py::sequence& py_layers
) {
    auto circuit = kame_make_shared<MziMeshCircuitCpp>();
    circuit->num_modes = num_modes;
    circuit->dim_n = dim_n;
    circuit->depth = static_cast<int>(py::len(py_layers));
    circuit->compact_row0 = compact_row0;
    circuit->layers.reserve(py::len(py_layers));

    for (auto layer_handle : py_layers) {
        py::sequence ops_seq = py::reinterpret_borrow<py::sequence>(layer_handle);
        std::vector<MziBeamSplitterOp> ops;
        ops.reserve(py::len(ops_seq));
        for (auto op_handle : ops_seq) {
            py::sequence tup = py::reinterpret_borrow<py::sequence>(op_handle);
            if (py::len(tup) != 8) {
                throw std::invalid_argument("Each MZI op tuple must have 8 elements");
            }
            MziBeamSplitterOp op;
            op.mode_a = tup[0].cast<int>();
            op.mode_b = tup[1].cast<int>();
            op.u1_re = tup[2].cast<ArrayXi64>();
            op.u1_im = tup[3].cast<ArrayXi64>();
            op.u2_re = tup[4].cast<ArrayXi64>();
            op.u2_im = tup[5].cast<ArrayXi64>();
            op.det_re = tup[6].cast<ArrayXi64>();
            op.det_im = tup[7].cast<ArrayXi64>();
            op.finalize();
            ops.push_back(std::move(op));
        }
        circuit->layers.push_back(std::move(ops));
    }
    return circuit;
}

std::shared_ptr<ExpanderCircuitCpp> expander_circuit_from_py_tuple(const py::sequence& tup) {
    if (py::len(tup) != 4) {
        throw std::invalid_argument("Expander circuit tuple must have 4 elements");
    }
    auto circ = kame_make_shared<ExpanderCircuitCpp>();
    circ->ancilla_bases = tup[0].cast<std::vector<int>>();
    circ->twirl_bits = tup[1].cast<std::vector<int>>();
    circ->perm_init = tup[2].cast<std::vector<int>>();

    py::sequence py_layers = tup[3].cast<py::sequence>();
    circ->layers.reserve(py::len(py_layers));
    for (auto lh : py_layers) {
        py::sequence lt = py::reinterpret_borrow<py::sequence>(lh);
        if (py::len(lt) != 3) {
            throw std::invalid_argument("Each expander layer must have 3 elements");
        }
        ExpanderLayerCpp layer;
        layer.matching = lt[0].cast<std::vector<std::pair<int, int>>>();
        layer.t_idx = lt[1].cast<std::vector<int>>();
        layer.e_idx = lt[2].cast<std::vector<int>>();
        circ->layers.push_back(std::move(layer));
    }
    return circ;
}

py::object opt_double_or_none(double v) {
    if (std::isnan(v) || std::isinf(v)) return py::none();
    return py::float_(v);
}

py::dict kondo_lattice_obs_to_py_dict(const KondoLatticeObservablesCpp& r) {
    py::dict d;
    d["family"] = "kondo_lattice_1d";
    d["method"] = r.method;
    d["n_sites"] = r.n_sites;
    d["num_qubits"] = r.num_qubits;
    d["boundary"] = r.periodic ? "periodic" : "open";
    d["t"] = r.t;
    d["J_K"] = r.J_K;
    d["J_H"] = r.J_H;
    d["U_c"] = r.U_c;
    d["hz"] = r.hz;
    d["n_elec"] = r.n_elec;
    d["two_sz"] = r.two_sz;
    d["sz_target"] = 0.5 * static_cast<double>(r.two_sz);
    d["sector_dimension"] = r.sector_dimension;
    d["lanczos_iterations"] = r.lanczos_iterations;
    d["converged"] = r.converged;
    d["energy"] = r.energy;
    d["ground_energy"] = r.energy;
    d["energy_per_cell"] = r.energy_per_cell;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_variance"] = opt_double_or_none(r.energy_variance);
    d["first_excited_energy"] = opt_double_or_none(r.first_excited_energy);
    d["intra_sector_gap"] = opt_double_or_none(r.intra_sector_gap);
    d["spin_gap"] = opt_double_or_none(r.spin_gap);
    d["charge_gap"] = opt_double_or_none(r.charge_gap);
    d["gap"] = !std::isnan(r.spin_gap) ? opt_double_or_none(r.spin_gap) : opt_double_or_none(r.intra_sector_gap);
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["conduction_density_profile"] = r.conduction_density_profile;
    d["conduction_double_occupancy_profile"] = r.conduction_double_occupancy_profile;
    d["conduction_sz_profile"] = r.conduction_sz_profile;
    d["f_spin_sz_profile"] = r.f_spin_sz_profile;
    d["c_ff_matrix"] = r.c_ff_matrix;
    d["c_cc_matrix"] = r.c_cc_matrix;
    d["c_cf_matrix"] = r.c_cf_matrix;
    if (r.conduction_one_rdm.size() > 0) {
        d["conduction_one_rdm"] = r.conduction_one_rdm;
    }
    if (r.method != "ed") {
        d["chi_max"] = r.chi_max;
        d["n_sweeps"] = r.n_sweeps;
        d["penalty_weight"] = r.penalty_weight;
        d["penalized_energy"] = r.penalized_energy;
        d["measured_n_elec"] = r.measured_n_elec;
        d["measured_two_sz"] = r.measured_two_sz;
        d["fermion_parity_expectation"] = r.fermion_parity_expectation;
        d["mps_bond_entropies"] = r.mps_bond_entropies;
        d["mean_intra_cell_ff_entropy"] = r.mean_intra_cell_ff_entropy;
        d["mean_intra_cell_fs_entropy"] = r.mean_intra_cell_fs_entropy;
        d["mean_inter_cell_sf_entropy"] = r.mean_inter_cell_sf_entropy;
        d["mps_max_entropy"] = r.mps_max_entropy;
        d["num_clifford_gates"] = r.num_clifford_gates;
        d["disentangle_moves"] = r.disentangle_moves;
        d["max_bond_dim_used"] = r.max_bond_dim_used;
    }
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

py::dict periodic_anderson_obs_to_py_dict(const PeriodicAndersonObservablesCpp& r) {
    py::dict d;
    d["family"] = "periodic_anderson_1d";
    d["method"] = r.method;
    d["n_sites"] = r.n_sites;
    d["n_orbitals"] = r.n_orbitals;
    d["num_qubits"] = r.num_qubits;
    d["boundary"] = r.periodic ? "periodic" : "open";
    d["t"] = r.t;
    d["t_f"] = r.t_f;
    d["V_hyb"] = r.V_hyb;
    d["U"] = r.U;
    d["eps_f"] = r.eps_f;
    d["hz"] = r.hz;
    d["n_up"] = r.n_up;
    d["n_down"] = r.n_down;
    d["n_elec"] = r.n_elec;
    d["sector_dimension"] = r.sector_dimension;
    d["lanczos_iterations"] = r.lanczos_iterations;
    d["converged"] = r.converged;
    d["energy"] = r.energy;
    d["ground_energy"] = r.energy;
    d["energy_per_cell"] = r.energy_per_cell;
    d["energy_per_spin"] = r.energy_per_spin;
    d["energy_variance"] = opt_double_or_none(r.energy_variance);
    d["first_excited_energy"] = opt_double_or_none(r.first_excited_energy);
    d["intra_sector_gap"] = opt_double_or_none(r.intra_sector_gap);
    d["spin_gap"] = opt_double_or_none(r.spin_gap);
    d["gap"] = !std::isnan(r.spin_gap) ? opt_double_or_none(r.spin_gap) : opt_double_or_none(r.intra_sector_gap);
    d["half_cut_entropy"] = r.half_cut_entropy;
    d["schrieffer_wolff_J_K"] = opt_double_or_none(r.schrieffer_wolff_J_K);
    d["conduction_density_profile"] = r.conduction_density_profile;
    d["f_density_profile"] = r.f_density_profile;
    d["conduction_double_occupancy_profile"] = r.conduction_double_occupancy_profile;
    d["f_double_occupancy_profile"] = r.f_double_occupancy_profile;
    d["mean_f_double_occupancy"] = r.mean_f_double_occupancy;
    d["f_local_moment_s2_profile"] = r.f_local_moment_s2_profile;
    d["mean_f_local_moment_s2"] = r.mean_f_local_moment_s2;
    if (r.cf_hybridization_profile.size() > 0) {
        d["cf_hybridization_profile"] = r.cf_hybridization_profile;
        d["mean_cf_hybridization"] = r.mean_cf_hybridization;
    }
    d["c_ff_matrix"] = r.c_ff_matrix;
    d["c_cc_matrix"] = r.c_cc_matrix;
    d["c_cf_matrix"] = r.c_cf_matrix;
    if (r.has_spectral) {
        d["probe_cell"] = r.probe_cell;
        d["spectral_eta"] = r.spectral_eta;
        d["omega_grid"] = r.omega_grid;
        d["spectral_A_c"] = r.spectral_A_c;
        d["spectral_A_f"] = r.spectral_A_f;
        d["spectral_sum_rule_c"] = opt_double_or_none(r.spectral_sum_rule_c);
        d["spectral_sum_rule_f"] = opt_double_or_none(r.spectral_sum_rule_f);
        d["quasiparticle_pole_gap_c"] = opt_double_or_none(r.quasiparticle_pole_gap_c);
        d["quasiparticle_pole_gap_f"] = opt_double_or_none(r.quasiparticle_pole_gap_f);
        d["free_fermion_spectral_max_error"] = opt_double_or_none(r.free_fermion_spectral_max_error);
    } else {
        d["omega_grid"] = py::list();
        d["spectral_A_c"] = py::list();
        d["spectral_A_f"] = py::list();
        d["spectral_sum_rule_c"] = py::none();
        d["spectral_sum_rule_f"] = py::none();
        d["quasiparticle_pole_gap_c"] = py::none();
        d["quasiparticle_pole_gap_f"] = py::none();
        d["free_fermion_spectral_max_error"] = py::none();
    }
    if (r.method != "ed") {
        d["chi_max"] = r.chi_max;
        d["n_sweeps"] = r.n_sweeps;
        d["penalty_weight"] = r.penalty_weight;
        d["penalized_energy"] = r.penalized_energy;
        d["measured_n_elec"] = r.measured_n_elec;
        d["fermion_parity_expectation"] = r.fermion_parity_expectation;
        d["mps_bond_entropies"] = r.mps_bond_entropies;
        d["mps_max_entropy"] = r.mps_max_entropy;
        d["num_clifford_gates"] = r.num_clifford_gates;
        d["disentangle_moves"] = r.disentangle_moves;
        d["max_bond_dim_used"] = r.max_bond_dim_used;
    }
    d["elapsed_s"] = r.elapsed_s;
    return d;
}

}  // namespace

}  // namespace equipoise

PYBIND11_MODULE(equipoise_cpp, m) {
    using namespace equipoise;

    // Activate kamepoolalloc's 4-tier lock-free pool allocator on module import.
    activateAllocator();

    m.doc() = "C++20 + Eigen + kamestm/kamepoolalloc lock-free backend for Equipoise.";

    m.def("kame_pool_stats", []() {
        kame_pool_stats_t st{};
        st.version = KAME_POOL_STATS_VERSION;
        kame_pool_get_stats(&st);
        py::dict d;
        d["version_supported"] = st.version_supported;
        d["regions_populated"] = st.regions_populated;
        d["bytes_reserved"] = st.bytes_reserved;
        d["chunks_live"] = st.chunks_live;
        d["units_live"] = st.units_live;
        d["cache_bytes"] = st.cache_bytes;
        d["dedicated_chunk_bytes"] = st.dedicated_chunk_bytes;
        d["large_alloc_count"] = st.large_alloc_count;
        d["large_alloc_bytes"] = st.large_alloc_bytes;
        return d;
    });
    m.def("kame_pool_trim", []() { kame_pool_trim(); });

    m.attr("P_MERSENNE") = kPMersenne;
    m.attr("CIRCLE_ORDER") = kCircleOrder;
    m.attr("VERSOR_ORDER") = kVersorOrder;

    // 1. Versor & SL(2, F_8191) engine (shared_ptr holder)
    py::class_<VersorEngineCpp, std::shared_ptr<VersorEngineCpp>>(m, "VersorEngineCpp")
        .def(py::init([]() { return kame_make_shared<VersorEngineCpp>(); }))
        .def("index_to_su2", &VersorEngineCpp::index_to_su2, py::arg("indices"))
        .def(
            "su2_to_index",
            &VersorEngineCpp::su2_to_index,
            py::arg("u1r"),
            py::arg("u1i"),
            py::arg("u2r"),
            py::arg("u2i")
        )
        .def("index_to_sl2_flat", &VersorEngineCpp::index_to_sl2, py::arg("indices"))
        .def("sl2_flat_to_index", &VersorEngineCpp::sl2_to_index, py::arg("mats"))
        .def("multiply_indices", &VersorEngineCpp::multiply_indices, py::arg("left"), py::arg("right"))
        .def("inverse_index", &VersorEngineCpp::inverse_index, py::arg("indices"))
        .def("naive_sl2_unrank_flat", &VersorEngineCpp::naive_sl2_unrank, py::arg("indices"))
        .def("naive_sl2_rank_flat", &VersorEngineCpp::naive_sl2_rank, py::arg("mats"));

    // 2. FiniteUnitaryMeshM13 C++ engine & circuit (shared_ptr holders)
    py::class_<MziMeshCircuitCpp, std::shared_ptr<MziMeshCircuitCpp>>(m, "MziMeshCircuitCpp")
        .def_readonly("num_modes", &MziMeshCircuitCpp::num_modes)
        .def_readonly("dim_n", &MziMeshCircuitCpp::dim_n)
        .def_readonly("depth", &MziMeshCircuitCpp::depth)
        .def_readonly("compact_row0", &MziMeshCircuitCpp::compact_row0)
        .def_static(
            "from_python_layers",
            &mzi_circuit_from_py_layers,
            py::arg("num_modes"),
            py::arg("dim_n"),
            py::arg("compact_row0"),
            py::arg("layers")
        );

    py::class_<FiniteUnitaryMeshCpp, std::shared_ptr<FiniteUnitaryMeshCpp>>(m, "FiniteUnitaryMeshCpp")
        .def(
            py::init([](int num_modes, int dim_n, int depth, bool compact_row0) {
                return kame_make_shared<FiniteUnitaryMeshCpp>(num_modes, dim_n, depth, compact_row0);
            }),
            py::arg("num_modes") = 8,
            py::arg("dim_n") = 64,
            py::arg("depth") = 4,
            py::arg("compact_row0") = false
        )
        .def_property_readonly("num_modes", &FiniteUnitaryMeshCpp::num_modes)
        .def_property_readonly("dim_n", &FiniteUnitaryMeshCpp::dim_n)
        .def_property_readonly("depth", &FiniteUnitaryMeshCpp::depth)
        .def_property_readonly("compact_row0", &FiniteUnitaryMeshCpp::compact_row0)
        .def_property_readonly("lambda_display", &FiniteUnitaryMeshCpp::lambda_display)
        .def("sample_mesh_seeded", &FiniteUnitaryMeshCpp::sample_mesh_seeded, py::arg("seed"))
        .def("forward_mesh", &FiniteUnitaryMeshCpp::forward_mesh, py::arg("mode_phases"), py::arg("circuit"))
        .def("inverse_mesh", &FiniteUnitaryMeshCpp::inverse_mesh, py::arg("v_re"), py::arg("v_im"), py::arg("circuit"))
        .def(
            "lift_to_density_matrices",
            &FiniteUnitaryMeshCpp::lift_to_density_matrices,
            py::arg("v_re"),
            py::arg("v_im")
        );

    // 3. Bit-packed Symplectic Clifford + Classical Shadow engine (shared_ptr holders)
    py::class_<BitPackedTableauCpp, std::shared_ptr<BitPackedTableauCpp>>(m, "BitPackedTableau")
        .def(
            py::init([](int num_qubits, int num_rows) {
                return kame_make_shared<BitPackedTableauCpp>(num_qubits, num_rows);
            }),
            py::arg("num_qubits"),
            py::arg("num_rows")
        )
        .def_property_readonly("num_qubits", &BitPackedTableauCpp::num_qubits)
        .def_property_readonly("num_words", &BitPackedTableauCpp::num_words)
        .def_property_readonly("num_rows", &BitPackedTableauCpp::num_rows)
        .def_property_readonly(
            "xz_words",
            [](const BitPackedTableauCpp& self) -> const MatrixXu64Row& { return self.xz_words(); },
            py::return_value_policy::reference_internal
        )
        .def_property_readonly(
            "signs",
            [](const BitPackedTableauCpp& self) -> const ArrayXu8& { return self.signs(); },
            py::return_value_policy::reference_internal
        )
        .def("clone", &BitPackedTableauCpp::clone)
        .def_static("from_dense", &BitPackedTableauCpp::from_dense_tableau, py::arg("dense"))
        .def("to_dense", &BitPackedTableauCpp::to_dense_tableau)
        .def(
            "pack_canonical_bytes",
            [](const BitPackedTableauCpp& self) { return py::bytes(self.pack_canonical_bytes()); }
        )
        .def_static(
            "unpack_canonical_bytes",
            [](const py::bytes& raw, int num_qubits) {
                return BitPackedTableauCpp::unpack_canonical_bytes(std::string(raw), num_qubits);
            },
            py::arg("packed"),
            py::arg("num_qubits")
        );

    py::class_<CliffordCircuitCpp, std::shared_ptr<CliffordCircuitCpp>>(m, "CliffordCircuit")
        .def_readonly("num_qubits", &CliffordCircuitCpp::num_qubits)
        .def_property_readonly("num_transvections", &CliffordCircuitCpp::num_transvections)
        .def_static(
            "from_python_tuple",
            &CliffordCircuitCpp::from_python_tuple,
            py::arg("pauli_bits"),
            py::arg("transvections")
        )
        .def("to_python_tuple", &CliffordCircuitCpp::to_python_tuple);

    py::class_<SymplecticCliffordKernelCpp, std::shared_ptr<SymplecticCliffordKernelCpp>>(
        m, "SymplecticCliffordKernel"
    )
        .def(
            py::init([](int num_data, int num_syndrome) {
                return kame_make_shared<SymplecticCliffordKernelCpp>(num_data, num_syndrome);
            }),
            py::arg("num_data") = 16,
            py::arg("num_syndrome") = 128
        )
        .def_property_readonly("num_data", &SymplecticCliffordKernelCpp::num_data)
        .def_property_readonly("num_syndrome", &SymplecticCliffordKernelCpp::num_syndrome)
        .def_property_readonly("P", &SymplecticCliffordKernelCpp::total_qubits)
        .def_static("bell_pairs_packed", &SymplecticCliffordKernelCpp::bell_pairs_packed, py::arg("num_qubits"))
        .def_static("canonicalize_rref", &canonicalize_stabilizer_rref_packed, py::arg("tableau"))
        .def_static(
            "validate_tableau",
            &SymplecticCliffordKernelCpp::validate_stabilizer_tableau,
            py::arg("tableau"),
            py::arg("expected_n")
        )
        .def_static(
            "affine_flag_born_pin",
            &SymplecticCliffordKernelCpp::affine_flag_born_pin,
            py::arg("tableau"),
            py::arg("perm"),
            py::arg("c_mask")
        )
        .def(
            "sample_clifford_circuit_seeded",
            &SymplecticCliffordKernelCpp::sample_clifford_circuit_seeded,
            py::arg("seed")
        )
        .def(
            "conjugate_paulis",
            &SymplecticCliffordKernelCpp::conjugate_paulis,
            py::arg("paulis"),
            py::arg("circuit"),
            py::arg("inverse") = false
        )
        .def(
            "classical_shadow_signs",
            &SymplecticCliffordKernelCpp::classical_shadow_signs,
            py::arg("observables"),
            py::arg("circuit"),
            py::arg("outcome_bits")
        )
        .def(
            "classical_shadow_batch_seeded",
            &SymplecticCliffordKernelCpp::classical_shadow_batch_seeded,
            py::arg("observables"),
            py::arg("seeds"),
            py::arg("outcomes_matrix"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "encode_with_ancillas",
            &SymplecticCliffordKernelCpp::encode_with_ancillas,
            py::arg("data_tableau"),
            py::arg("circuit")
        )
        .def(
            "project_ancilla_core",
            [](const SymplecticCliffordKernelCpp& self,
               const BitPackedTableauCpp& encoded,
               const CliffordCircuitCpp& circuit) {
                auto [ok, prob, rand_anc, canon_bytes, post_data] = self.project_ancilla_core(encoded, circuit);
                return py::make_tuple(ok, prob, rand_anc, py::bytes(canon_bytes), post_data);
            },
            py::arg("encoded_tableau"),
            py::arg("circuit")
        );

    // 4. Statevector Expander C++ engine (shared_ptr holders)
    py::class_<ExpanderCircuitCpp, std::shared_ptr<ExpanderCircuitCpp>>(m, "ExpanderCircuitCpp")
        .def_static("from_python_tuple", &expander_circuit_from_py_tuple, py::arg("circuit"));

    py::class_<QuantumExpanderCpp, std::shared_ptr<QuantumExpanderCpp>>(m, "QuantumExpanderCpp")
        .def(
            py::init([](int num_data, int num_ancillas, int depth) {
                return kame_make_shared<QuantumExpanderCpp>(num_data, num_ancillas, depth);
            }),
            py::arg("num_data") = 4,
            py::arg("num_ancillas") = 8,
            py::arg("depth") = 24
        )
        .def("forward_circuit", &QuantumExpanderCpp::forward_circuit, py::arg("psi_data"), py::arg("circuit"))
        .def(
            "ancilla_zero_probability",
            &QuantumExpanderCpp::ancilla_zero_probability,
            py::arg("psi_scrambled"),
            py::arg("circuit")
        );

    // 5. Large-scale Kitaev Toric Code & Sparse/NEON Honeycomb Majorana engines (shared_ptr holders)
    py::class_<ToricCodeCpp, std::shared_ptr<ToricCodeCpp>>(m, "ToricCodeCpp")
        .def(
            py::init([](int lx, int ly) { return kame_make_shared<ToricCodeCpp>(lx, ly); }),
            py::arg("lx") = 100,
            py::arg("ly") = 100
        )
        .def_property_readonly("lx", &ToricCodeCpp::lx)
        .def_property_readonly("ly", &ToricCodeCpp::ly)
        .def_property_readonly("P", &ToricCodeCpp::total_spins)
        .def(
            "sample_closed_loop_config_graph",
            &ToricCodeCpp::sample_closed_loop_config_graph,
            py::arg("logical_basis_z"),
            py::arg("sx"),
            py::arg("sy"),
            py::arg("perm"),
            py::arg("c_mask")
        )
        .def(
            "sample_closed_loop_config_seeded",
            &ToricCodeCpp::sample_closed_loop_config_seeded,
            py::arg("logical_basis_z") = true,
            py::arg("sx") = 0,
            py::arg("sy") = 0,
            py::arg("seed") = 2026
        )
        .def("verify_closed_loop_config", &ToricCodeCpp::verify_closed_loop_config, py::arg("bits"));

    py::class_<KitaevHoneycombCpp, std::shared_ptr<KitaevHoneycombCpp>>(m, "KitaevHoneycombCpp")
        .def(
            py::init([](int l1, int l2, double jx, double jy, double jz, double kappa) {
                return kame_make_shared<KitaevHoneycombCpp>(l1, l2, jx, jy, jz, kappa);
            }),
            py::arg("l1") = 32,
            py::arg("l2") = 32,
            py::arg("jx") = 1.0,
            py::arg("jy") = 1.0,
            py::arg("jz") = 1.0,
            py::arg("kappa") = 0.25
        )
        .def_property_readonly("l1", &KitaevHoneycombCpp::l1)
        .def_property_readonly("l2", &KitaevHoneycombCpp::l2)
        .def_property_readonly("P", &KitaevHoneycombCpp::total_spins)
        .def("site_index", &KitaevHoneycombCpp::site_index, py::arg("r1"), py::arg("r2"), py::arg("sub"))
        .def("uniform_flux_bonds", &KitaevHoneycombCpp::uniform_flux_bonds)
        .def(
            "insert_vortex_pair",
            &KitaevHoneycombCpp::insert_vortex_pair,
            py::arg("u_in"),
            py::arg("r1_a"),
            py::arg("r2_a"),
            py::arg("r1_b"),
            py::arg("r2_b")
        )
        .def(
            "low_energy_majorana_modes",
            &KitaevHoneycombCpp::low_energy_majorana_modes,
            py::arg("u_vec"),
            py::arg("num_positive_modes") = 2,
            py::arg("sigma") = 1e-3,
            py::arg("n_iter") = 8
        )
        .def(
            "braid_four_vortices_sparse",
            &KitaevHoneycombCpp::braid_four_vortices_sparse,
            py::arg("kappa") = 0.25,
            py::arg("n_interp") = 6,
            py::arg("off1_override") = -1,
            py::arg("off2_override") = -1,
            py::arg("sigma") = 1e-3,
            py::arg("subspace_iters") = 4
        )
        .def(
            "propagate_majorana_chebyshev",
            &KitaevHoneycombCpp::propagate_majorana_chebyshev,
            py::arg("v0"),
            py::arg("t"),
            py::arg("open_r2") = false,
            py::arg("vacancy_r1") = -1
        )
        .def(
            "thermodynamics_qmc_parallel",
            [](
                const KitaevHoneycombCpp& self,
                const Eigen::Ref<const Eigen::VectorXd>& temperatures,
                int n_therm,
                int n_sweeps,
                int swap_interval,
                uint64_t seed,
                int n_bins,
                bool use_hybrid_accel,
                bool use_stm_wavefront
            ) {
                Eigen::VectorXd t_out, e_out, ee_out, cv_out, cve_out, s_out, sf_out, w_out, we_out, chi_out, acc_out, sw_out;
                int64_t total_evals = 0;
                int64_t stm_commits = 0;
                {
                    py::gil_scoped_release release;
                    std::tie(
                        t_out, e_out, ee_out, cv_out, cve_out, s_out, sf_out, w_out, we_out, chi_out, acc_out, sw_out, total_evals, stm_commits
                    ) = self.thermodynamics_qmc_parallel(
                        temperatures, n_therm, n_sweeps, swap_interval, seed, n_bins, use_hybrid_accel, use_stm_wavefront
                    );
                }
                py::dict res;
                res["temperatures"] = t_out;
                res["energy_per_spin"] = e_out;
                res["energy_err"] = ee_out;
                res["specific_heat_per_spin"] = cv_out;
                res["specific_heat_err"] = cve_out;
                res["entropy_per_spin"] = s_out;
                res["itinerant_entropy_per_spin"] = sf_out;
                res["mean_flux"] = w_out;
                res["mean_flux_err"] = we_out;
                res["flux_susceptibility"] = chi_out;
                res["acceptance_rate"] = acc_out;
                res["swap_acceptance_rate"] = sw_out;
                res["total_eigen_evals"] = total_evals;
                res["stm_commits"] = stm_commits;
                return res;
            },
            py::arg("temperatures"),
            py::arg("n_therm") = 120,
            py::arg("n_sweeps") = 300,
            py::arg("swap_interval") = 2,
            py::arg("seed") = 42ULL,
            py::arg("n_bins") = 10,
            py::arg("use_hybrid_accel") = true,
            py::arg("use_stm_wavefront") = true
        )
        .def("exact_plaquette_flux_distribution", &KitaevHoneycombCpp::exact_plaquette_flux_distribution, py::arg("temperature"))
        .def(
            "audit_qmc_single_chain",
            [](const KitaevHoneycombCpp& self, double temperature, int n_therm, int n_sweeps, int mode, uint64_t seed) {
                Eigen::Array<int64_t, Eigen::Dynamic, 1> sw_m, jp_m;
                Eigen::VectorXd e_tr, w_tr;
                int64_t evals = 0;
                {
                    py::gil_scoped_release release;
                    std::tie(sw_m, e_tr, w_tr, jp_m, evals) =
                        self.audit_qmc_single_chain(temperature, n_therm, n_sweeps, mode, seed);
                }
                py::dict d;
                d["sweep_plaq_masks"] = sw_m;
                d["energy_trace"] = e_tr;
                d["flux_trace"] = w_tr;
                d["unweighted_jump_masks"] = jp_m;
                d["total_eigen_evals"] = evals;
                return d;
            },
            py::arg("temperature"),
            py::arg("n_therm") = 500,
            py::arg("n_sweeps") = 5000,
            py::arg("mode") = 1,
            py::arg("seed") = 2026ULL
        );

    py::class_<KitaevHyperhoneycomb3DCpp, std::shared_ptr<KitaevHyperhoneycomb3DCpp>>(m, "KitaevHyperhoneycomb3DCpp")
        .def(
            py::init([](int l1, int l2, int l3, double jx, double jy, double jz) {
                return kame_make_shared<KitaevHyperhoneycomb3DCpp>(l1, l2, l3, jx, jy, jz);
            }),
            py::arg("l1") = 4,
            py::arg("l2") = 4,
            py::arg("l3") = 4,
            py::arg("jx") = 1.0,
            py::arg("jy") = 1.0,
            py::arg("jz") = 1.0
        )
        .def_property_readonly("l1", &KitaevHyperhoneycomb3DCpp::l1)
        .def_property_readonly("l2", &KitaevHyperhoneycomb3DCpp::l2)
        .def_property_readonly("l3", &KitaevHyperhoneycomb3DCpp::l3)
        .def_property_readonly("P", &KitaevHyperhoneycomb3DCpp::total_spins)
        .def("site_index", &KitaevHyperhoneycomb3DCpp::site_index, py::arg("n1"), py::arg("n2"), py::arg("n3"), py::arg("sub"))
        .def(
            "thermodynamics_qmc_parallel",
            [](
                const KitaevHyperhoneycomb3DCpp& self,
                const Eigen::Ref<const Eigen::VectorXd>& temperatures,
                int n_therm,
                int n_sweeps,
                int swap_interval,
                int n_bins,
                uint64_t seed,
                bool use_hybrid_accel,
                bool use_stm_wavefront
            ) {
                Eigen::VectorXd t_o, e_o, ee_o, cv_o, cve_o, s_o, sf_o, w_o, we_o, chi_o, acc_o, sw_o;
                int64_t total_evals = 0;
                int64_t stm_commits = 0;
                {
                    py::gil_scoped_release release;
                    std::tie(t_o, e_o, ee_o, cv_o, cve_o, s_o, sf_o, w_o, we_o, chi_o, acc_o, sw_o, total_evals, stm_commits) =
                        self.thermodynamics_qmc_parallel(
                            temperatures, n_therm, n_sweeps, swap_interval, n_bins, seed, use_hybrid_accel, use_stm_wavefront
                        );
                }
                py::dict res;
                res["temperatures"] = t_o;
                res["energy_per_spin"] = e_o;
                res["energy_err"] = ee_o;
                res["specific_heat_per_spin"] = cv_o;
                res["specific_heat_err"] = cve_o;
                res["entropy_per_spin"] = s_o;
                res["itinerant_entropy_per_spin"] = sf_o;
                res["mean_flux_10"] = w_o;
                res["mean_flux_err"] = we_o;
                res["flux_susceptibility"] = chi_o;
                res["acceptance_rate"] = acc_o;
                res["swap_acceptance_rate"] = sw_o;
                res["total_eigen_evals"] = total_evals;
                res["stm_commits"] = stm_commits;
                return res;
            },
            py::arg("temperatures"),
            py::arg("n_therm") = 200,
            py::arg("n_sweeps") = 800,
            py::arg("swap_interval") = 2,
            py::arg("n_bins") = 10,
            py::arg("seed") = 2026ULL,
            py::arg("use_hybrid_accel") = true,
            py::arg("use_stm_wavefront") = true
        )
        .def("exact_plaquette_flux_distribution", &KitaevHyperhoneycomb3DCpp::exact_plaquette_flux_distribution, py::arg("temperature"))
        .def(
            "audit_qmc_single_chain",
            [](const KitaevHyperhoneycomb3DCpp& self, double temperature, int n_therm, int n_sweeps, int mode, uint64_t seed) {
                Eigen::Array<int64_t, Eigen::Dynamic, 1> sw_m, jp_m;
                Eigen::VectorXd e_tr, w_tr;
                int64_t evals = 0;
                {
                    py::gil_scoped_release release;
                    std::tie(sw_m, e_tr, w_tr, jp_m, evals) =
                        self.audit_qmc_single_chain(temperature, n_therm, n_sweeps, mode, seed);
                }
                py::dict d;
                d["sweep_plaq_masks"] = sw_m;
                d["energy_trace"] = e_tr;
                d["flux_trace"] = w_tr;
                d["unweighted_jump_masks"] = jp_m;
                d["total_eigen_evals"] = evals;
                return d;
            },
            py::arg("temperature"),
            py::arg("n_therm") = 500,
            py::arg("n_sweeps") = 5000,
            py::arg("mode") = 1,
            py::arg("seed") = 2026ULL
        );

    py::class_<KitaevMagneticCampsCpp, std::shared_ptr<KitaevMagneticCampsCpp>>(m, "KitaevMagneticCampsCpp")
        .def(
            py::init([](
                int l1,
                int l2,
                double jx,
                double jy,
                double jz,
                double hx,
                double hy,
                double hz,
                bool periodic_x,
                bool periodic_y
            ) {
                return kame_make_shared<KitaevMagneticCampsCpp>(
                    l1, l2, jx, jy, jz, hx, hy, hz, periodic_x, periodic_y
                );
            }),
            py::arg("l1") = 3,
            py::arg("l2") = 3,
            py::arg("jx") = -1.0,
            py::arg("jy") = -1.0,
            py::arg("jz") = -1.0,
            py::arg("hx") = 0.0,
            py::arg("hy") = 0.0,
            py::arg("hz") = 0.0,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = true
        )
        .def_property_readonly("P", &KitaevMagneticCampsCpp::P)
        .def("site_index", &KitaevMagneticCampsCpp::site_index, py::arg("r1"), py::arg("r2"), py::arg("sub"))
        .def("zero_field_majorana_ground_energy", &KitaevMagneticCampsCpp::zero_field_majorana_ground_energy)
        .def(
            "exact_ground_state_ed",
            [](const KitaevMagneticCampsCpp& self, int max_iter, double tol, uint64_t seed) {
                double e0 = 0.0, mean_w = 0.0, m111 = 0.0, s_half = 0.0;
                Eigen::VectorXd fluxes, entropies;
                Eigen::Vector3d mag;
                {
                    py::gil_scoped_release release;
                    std::tie(e0, fluxes, mean_w, mag, m111, entropies, s_half) =
                        self.exact_ground_state_ed(max_iter, tol, seed);
                }
                py::dict d;
                d["energy"] = e0;
                d["energy_per_spin"] = e0 / static_cast<double>(self.P());
                d["plaquette_fluxes"] = fluxes;
                d["mean_flux"] = mean_w;
                d["magnetization"] = mag;
                d["mag_111"] = m111;
                d["bipartite_entropies"] = entropies;
                d["half_cut_entropy"] = s_half;
                return d;
            },
            py::arg("max_iter") = 220,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](
                const KitaevMagneticCampsCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                bool use_flux_init,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials
            ) {
                CampsRunResultCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, seed, n_trials
                    );
                }
                return camps_result_to_py_dict(r);
            },
            py::arg("chi_max") = 16,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("use_flux_init") = true,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 1
        )
        .def_static(
            "scan_field_111_stm",
            [](
                int l1,
                int l2,
                double jx,
                double jy,
                double jz,
                bool periodic_x,
                bool periodic_y,
                const Eigen::Ref<const Eigen::VectorXd>& h_values,
                int chi_max,
                int n_sweeps,
                int mode,
                bool use_flux_init,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                uint64_t seed
            ) {
                std::vector<CampsRunResultCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements) = KitaevMagneticCampsCpp::scan_field_111_stm(
                        l1,
                        l2,
                        jx,
                        jy,
                        jz,
                        periodic_x,
                        periodic_y,
                        h_values,
                        chi_max,
                        n_sweeps,
                        mode,
                        use_flux_init,
                        polish_sweeps,
                        lanczos_iter,
                        tol,
                        n_trials,
                        coop_rounds,
                        seed
                    );
                }
                const int n_h = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_h), energies_ps(n_h), fluxes(n_h), m111(n_h), s_half(n_h);
                py::list py_res;
                for (int i = 0; i < n_h; ++i) {
                    energies(i) = vec[static_cast<size_t>(i)].energy;
                    energies_ps(i) = vec[static_cast<size_t>(i)].energy_per_spin;
                    fluxes(i) = vec[static_cast<size_t>(i)].mean_flux;
                    m111(i) = vec[static_cast<size_t>(i)].mag_111;
                    s_half(i) = vec[static_cast<size_t>(i)].mps_half_cut_entropy;
                    py_res.append(camps_result_to_py_dict(vec[static_cast<size_t>(i)]));
                }
                py::dict out;
                out["h_values"] = Eigen::VectorXd(h_values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["mean_fluxes"] = fluxes;
                out["mag_111"] = m111;
                out["mps_half_cut_entropies"] = s_half;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                return out;
            },
            py::arg("l1") = 3,
            py::arg("l2") = 3,
            py::arg("jx") = -1.0,
            py::arg("jy") = -1.0,
            py::arg("jz") = -1.0,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = true,
            py::arg("h_values"),
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 11,
            py::arg("mode") = 2,
            py::arg("use_flux_init") = true,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("seed") = 42ULL
        );

    py::class_<JKGammaJ3CampsCpp, std::shared_ptr<JKGammaJ3CampsCpp>>(m, "JKGammaJ3CampsCpp")
        .def(
            py::init([](
                int l1,
                int l2,
                double J,
                double K,
                double Gamma,
                double J3,
                const Eigen::Vector3d& B_field,
                const Eigen::Matrix3d& g_tensor,
                double mu_b,
                bool periodic_x,
                bool periodic_y
            ) {
                return kame_make_shared<JKGammaJ3CampsCpp>(
                    l1, l2, J, K, Gamma, J3, B_field, g_tensor, mu_b, periodic_x, periodic_y
                );
            }),
            py::arg("l1") = 3,
            py::arg("l2") = 3,
            py::arg("J") = 0.0,
            py::arg("K") = 1.0,
            py::arg("Gamma") = 0.0,
            py::arg("J3") = 0.0,
            py::arg("B_field") = Eigen::Vector3d::Zero(),
            py::arg("g_tensor") = Eigen::Matrix3d::Identity(),
            py::arg("mu_b") = 1.0,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = true
        )
        .def_property_readonly("P", &JKGammaJ3CampsCpp::P)
        .def("site_index", &JKGammaJ3CampsCpp::site_index, py::arg("r1"), py::arg("r2"), py::arg("sub"))
        .def("zero_field_majorana_ground_energy", &JKGammaJ3CampsCpp::zero_field_majorana_ground_energy)
        .def(
            "exact_lanczos_ed",
            [](const JKGammaJ3CampsCpp& self, bool compute_gap, int max_iter, double tol, uint64_t seed) {
                JKGammaObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_lanczos_ed(compute_gap, max_iter, tol, seed);
                }
                return jkgamma_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("max_iter") = 220,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "dynamical_structure_factor_ed",
            [](
                const JKGammaJ3CampsCpp& self,
                const Eigen::Ref<const Eigen::VectorXd>& omegas,
                int pattern_id,
                double qx,
                double qy,
                double eta,
                int n_krylov,
                int max_iter,
                double tol,
                uint64_t seed
            ) {
                Eigen::VectorXd sqw_tot;
                Eigen::MatrixXd sqw_xyz;
                double sum_rule = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(sqw_tot, sqw_xyz, sum_rule) = self.dynamical_structure_factor_ed(
                        omegas, pattern_id, qx, qy, eta, n_krylov, max_iter, tol, seed
                    );
                }
                py::dict d;
                d["omegas"] = Eigen::VectorXd(omegas);
                d["sqw"] = sqw_tot;
                d["sqw_xyz"] = sqw_xyz;
                d["static_sum_rule"] = sum_rule;
                return d;
            },
            py::arg("omegas"),
            py::arg("pattern_id") = 0,
            py::arg("qx") = 0.0,
            py::arg("qy") = 0.0,
            py::arg("eta") = 0.05,
            py::arg("n_krylov") = 80,
            py::arg("max_iter") = 200,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](
                const JKGammaJ3CampsCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials,
                bool compute_variance,
                bool compute_gap,
                bool compute_magic,
                int magic_samples
            ) {
                JKGammaObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, seed, n_trials,
                        compute_variance, compute_gap, compute_magic, magic_samples
                    );
                }
                return jkgamma_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 1,
            py::arg("compute_variance") = true,
            py::arg("compute_gap") = false,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048
        )
        .def_static(
            "scan_field_stm",
            [](
                int l1,
                int l2,
                double J,
                double K,
                double Gamma,
                double J3,
                const Eigen::Ref<const Eigen::MatrixXd>& B_fields,
                const Eigen::Matrix3d& g_tensor,
                double mu_b,
                bool periodic_x,
                bool periodic_y,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                bool compute_gap,
                bool compute_magic,
                int magic_samples,
                uint64_t seed
            ) {
                std::vector<JKGammaObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) = JKGammaJ3CampsCpp::scan_field_stm(
                        l1, l2, J, K, Gamma, J3, B_fields, g_tensor, mu_b, periodic_x, periodic_y,
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, n_trials, coop_rounds,
                        compute_variance, compute_gap, compute_magic, magic_samples, seed
                    );
                }
                const int n_b = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_b), energies_ps(n_b), variances(n_b), gaps(n_b), magic(n_b);
                Eigen::VectorXd s_neel(n_b), m_neel(n_b), s_zz(n_b), m_zz(n_b), flux(n_b), nn_ff(n_b), s_half(n_b);
                py::list py_res;
                for (int i = 0; i < n_b; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    variances(i) = ri.energy_variance;
                    gaps(i) = ri.gap;
                    magic(i) = ri.magic_m2;
                    s_neel(i) = ri.s_neel_conn;
                    m_neel(i) = ri.m_neel;
                    s_zz(i) = ri.s_zigzag_conn_max;
                    m_zz(i) = ri.m_zigzag;
                    flux(i) = ri.mean_flux;
                    nn_ff(i) = ri.nn_flux_corr;
                    s_half(i) = ri.half_cut_entropy;
                    py_res.append(jkgamma_obs_to_py_dict(ri));
                }
                py::dict out;
                out["B_fields"] = Eigen::MatrixXd(B_fields);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["energy_variances"] = variances;
                out["gaps"] = gaps;
                out["magic_m2"] = magic;
                out["s_neel_conn"] = s_neel;
                out["m_neel"] = m_neel;
                out["s_zigzag_conn_max"] = s_zz;
                out["m_zigzag"] = m_zz;
                out["mean_fluxes"] = flux;
                out["nn_flux_corrs"] = nn_ff;
                out["mps_half_cut_entropies"] = s_half;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("l1") = 3,
            py::arg("l2") = 3,
            py::arg("J") = 0.0,
            py::arg("K") = 1.0,
            py::arg("Gamma") = 0.0,
            py::arg("J3") = 0.0,
            py::arg("B_fields"),
            py::arg("g_tensor") = Eigen::Matrix3d::Identity(),
            py::arg("mu_b") = 1.0,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = true,
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("compute_gap") = false,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("seed") = 42ULL
        )
        .def_static(
            "scan_jkh_grid_ed",
            [](
                int l1,
                int l2,
                const Eigen::Ref<const Eigen::VectorXd>& J_values,
                const Eigen::Ref<const Eigen::VectorXd>& K_values,
                const Eigen::Ref<const Eigen::VectorXd>& h_values,
                const Eigen::Vector3d& field_dir,
                double Gamma,
                double J3,
                const Eigen::Matrix3d& g_tensor,
                double mu_b,
                bool periodic_x,
                bool periodic_y,
                bool compute_gap,
                int max_iter,
                double tol,
                uint64_t seed
            ) {
                JKHGridEdResultCpp res;
                {
                    py::gil_scoped_release release;
                    res = JKGammaJ3CampsCpp::scan_jkh_grid_ed(
                        l1, l2, J_values, K_values, h_values, field_dir, Gamma, J3,
                        g_tensor, mu_b, periodic_x, periodic_y, compute_gap, max_iter, tol, seed
                    );
                }
                py::dict out;
                out["J_values"] = Eigen::VectorXd(J_values);
                out["K_values"] = Eigen::VectorXd(K_values);
                out["h_values"] = Eigen::VectorXd(h_values);
                out["energy_per_spin"] = res.energy_per_spin;
                out["gap"] = res.gap;
                out["mean_flux"] = res.mean_flux;
                out["nn_flux_corr"] = res.nn_flux_corr;
                out["mag_parallel"] = res.mag_parallel;
                out["mag_c_star"] = res.mag_c_star;
                out["m_neel"] = res.m_neel;
                out["m_zigzag"] = res.m_zigzag;
                out["m_stripy"] = res.m_stripy;
                out["m_fm"] = res.m_fm;
                out["m_fm_conn"] = res.m_fm_conn;
                out["m_neel_bragg"] = res.m_neel_bragg;
                out["m_zigzag_bragg"] = res.m_zigzag_bragg;
                out["m_stripy_bragg"] = res.m_stripy_bragg;
                out["m_fm_bragg"] = res.m_fm_bragg;
                out["s_neel_conn"] = res.s_neel_conn;
                out["s_zigzag_conn_max"] = res.s_zigzag_conn_max;
                out["s_stripy_conn_max"] = res.s_stripy_conn_max;
                out["s_fm_conn"] = res.s_fm_conn;
                out["half_cut_entropy"] = res.half_cut_entropy;
                out["wall_time_s"] = res.wall_time_s;
                return out;
            },
            py::arg("l1") = 4,
            py::arg("l2") = 2,
            py::arg("J_values"),
            py::arg("K_values"),
            py::arg("h_values"),
            py::arg("field_dir") = Eigen::Vector3d::Ones() / std::sqrt(3.0),
            py::arg("Gamma") = 0.0,
            py::arg("J3") = 0.0,
            py::arg("g_tensor") = Eigen::Matrix3d::Identity(),
            py::arg("mu_b") = 1.0,
            py::arg("periodic_x") = true,
            py::arg("periodic_y") = true,
            py::arg("compute_gap") = true,
            py::arg("max_iter") = 160,
            py::arg("tol") = 1e-11,
            py::arg("seed") = 42ULL
        );

    // ------------------------------------------------------------------------
    // 1D/2D Hubbard & Spinless t-V Canonical Sector ED + 12-Coset Fermionic CAMPS
    // ------------------------------------------------------------------------
    py::class_<FermionicCampsCpp>(m, "FermionicCampsCpp")
        .def(
            py::init([](const std::string& family,
                        int n_sites,
                        bool periodic,
                        double t,
                        double t_prime,
                        double U,
                        double V,
                        double V_prime,
                        double hz,
                        int n_up,
                        int n_down,
                        int n_elec,
                        int l1,
                        int l2,
                        std::optional<bool> periodic_x,
                        std::optional<bool> periodic_y,
                        std::optional<double> t_perp) {
                const int px_opt = periodic_x.has_value() ? (*periodic_x ? 1 : 0) : -1;
                const int py_opt = periodic_y.has_value() ? (*periodic_y ? 1 : 0) : -1;
                const double tp_val = t_perp.has_value() ? *t_perp : std::numeric_limits<double>::quiet_NaN();
                return std::make_unique<FermionicCampsCpp>(
                    family, n_sites, periodic, t, t_prime, U, V, V_prime, hz, n_up, n_down, n_elec,
                    l1, l2, px_opt, py_opt, tp_val
                );
            }),
            py::arg("family") = "hubbard_1d",
            py::arg("n_sites") = 6,
            py::arg("periodic") = false,
            py::arg("t") = 1.0,
            py::arg("t_prime") = 0.0,
            py::arg("U") = 0.0,
            py::arg("V") = 0.0,
            py::arg("V_prime") = 0.0,
            py::arg("hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1,
            py::arg("n_elec") = -1,
            py::arg("l1") = -1,
            py::arg("l2") = -1,
            py::arg("periodic_x") = py::none(),
            py::arg("periodic_y") = py::none(),
            py::arg("t_perp") = py::none()
        )
        .def_property_readonly("num_sites", &FermionicCampsCpp::num_sites)
        .def_property_readonly("num_modes", &FermionicCampsCpp::num_modes)
        .def_property_readonly("lx", &FermionicCampsCpp::lx)
        .def_property_readonly("ly", &FermionicCampsCpp::ly)
        .def_property_readonly("is_2d", &FermionicCampsCpp::is_2d)
        .def_property_readonly("sector_dimension", &FermionicCampsCpp::sector_dimension)
        .def_property_readonly("is_spinful", &FermionicCampsCpp::is_spinful)
        .def_property_readonly("hole_doping", &FermionicCampsCpp::hole_doping)
        .def_static(
            "parity_even_coset_count",
            []() { return static_cast<int>(get_cl2_parity_even_fermion_cosets_cpp().size()); }
        )
        .def_static(
            "u1_number_coset_count",
            []() { return static_cast<int>(get_cl2_u1_number_cosets_cpp().size()); }
        )
        .def(
            "exact_sector_ed",
            [](
                const FermionicCampsCpp& self,
                bool compute_gap,
                bool compute_magic,
                int max_iter,
                double tol,
                uint64_t seed
            ) {
                FermionicObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, compute_magic, max_iter, tol, seed);
                }
                return fermionic_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_magic") = false,
            py::arg("max_iter") = 200,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](
                const FermionicCampsCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials,
                bool compute_variance,
                bool compute_magic,
                int magic_samples
            ) {
                FermionicObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, seed, n_trials,
                        compute_variance, compute_magic, magic_samples
                    );
                }
                return fermionic_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048
        )
        .def_static(
            "scan_interaction_stm",
            [](
                const std::string& family,
                int n_sites,
                bool periodic,
                double t,
                double t_prime,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_U,
                double base_V,
                double base_V_prime,
                double hz,
                int n_up,
                int n_down,
                int n_elec,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                bool compute_magic,
                int magic_samples,
                uint64_t seed,
                int l1,
                int l2,
                std::optional<bool> periodic_x,
                std::optional<bool> periodic_y,
                std::optional<double> base_t_perp
            ) {
                const int px_opt = periodic_x.has_value() ? (*periodic_x ? 1 : 0) : -1;
                const int py_opt = periodic_y.has_value() ? (*periodic_y ? 1 : 0) : -1;
                const double tp_val = base_t_perp.has_value() ? *base_t_perp : std::numeric_limits<double>::quiet_NaN();
                std::vector<FermionicObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) = FermionicCampsCpp::scan_interaction_stm(
                        family, n_sites, periodic, t, t_prime, param_name, values,
                        base_U, base_V, base_V_prime, hz, n_up, n_down, n_elec,
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol,
                        n_trials, coop_rounds, compute_variance, compute_magic, magic_samples, seed,
                        l1, l2, px_opt, py_opt, tp_val
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), energies_site(n_pts), variances(n_pts);
                Eigen::VectorXd s_half(n_pts), pair_sums(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_site(i) = ri.energy_per_site;
                    energies_ps(i) = ri.energy_per_spin;
                    variances(i) = ri.energy_variance;
                    s_half(i) = ri.half_cut_entropy;
                    pair_sums(i) = ri.is_2d
                                       ? ri.pair_bond_singlet_conn_nonlocal_sum
                                       : (ri.spinful ? ri.pair_swave_conn_nonlocal_sum
                                                     : ri.pair_triplet_pwave_conn_nonlocal_sum);
                    py_res.append(fermionic_obs_to_py_dict(ri));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_site"] = energies_site;
                out["energies_per_spin"] = energies_ps;
                out["energy_variances"] = variances;
                out["half_cut_entropies"] = s_half;
                out["pair_nonlocal_sums"] = pair_sums;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("family") = "hubbard_1d",
            py::arg("n_sites") = 6,
            py::arg("periodic") = false,
            py::arg("t") = 1.0,
            py::arg("t_prime") = 0.0,
            py::arg("param_name") = "U",
            py::arg("values"),
            py::arg("base_U") = 0.0,
            py::arg("base_V") = 0.0,
            py::arg("base_V_prime") = 0.0,
            py::arg("hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1,
            py::arg("n_elec") = -1,
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("seed") = 42ULL,
            py::arg("l1") = -1,
            py::arg("l2") = -1,
            py::arg("periodic_x") = py::none(),
            py::arg("periodic_y") = py::none(),
            py::arg("base_t_perp") = py::none()
        );

    py::class_<Spin1HaldaneCpp, std::shared_ptr<Spin1HaldaneCpp>>(m, "Spin1HaldaneCpp")
        .def(
            py::init([](
                int n_sites,
                bool periodic,
                double J,
                double beta_bq,
                double D,
                double hz,
                double hx,
                int sz_target
            ) {
                return kame_make_shared<Spin1HaldaneCpp>(n_sites, periodic, J, beta_bq, D, hz, hx, sz_target);
            }),
            py::arg("n_sites") = 8,
            py::arg("periodic") = false,
            py::arg("J") = 1.0,
            py::arg("beta_bq") = 0.0,
            py::arg("D") = 0.0,
            py::arg("hz") = 0.0,
            py::arg("hx") = 0.0,
            py::arg("sz_target") = 0
        )
        .def_property_readonly("n_sites", &Spin1HaldaneCpp::n_sites)
        .def_property_readonly("periodic", &Spin1HaldaneCpp::periodic)
        .def_property_readonly("sector_dimension", &Spin1HaldaneCpp::sector_dimension)
        .def_property_readonly("u1_sz_conserved", &Spin1HaldaneCpp::u1_sz_conserved)
        .def_property_readonly("is_aklt_point", &Spin1HaldaneCpp::is_aklt_point)
        .def(
            "exact_aklt_observables",
            [](const Spin1HaldaneCpp& self) {
                Spin1ObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_aklt_observables();
                }
                return spin1_obs_to_py_dict(r);
            }
        )
        .def(
            "exact_sector_ed",
            [](const Spin1HaldaneCpp& self, bool compute_gap, int max_iter, double tol, uint64_t seed) {
                Spin1ObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, max_iter, tol, seed);
                }
                return spin1_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("max_iter") = 180,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_mps",
            [](
                const Spin1HaldaneCpp& self,
                int chi_max,
                int n_sweeps,
                int n_trials,
                bool compute_gap,
                bool compute_variance,
                double u1_penalty_weight,
                int lanczos_iter,
                double tol,
                uint64_t seed
            ) {
                Spin1ObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_mps(
                        chi_max, n_sweeps, n_trials, compute_gap, compute_variance,
                        u1_penalty_weight, lanczos_iter, tol, seed
                    );
                }
                return spin1_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 10,
            py::arg("n_trials") = 2,
            py::arg("compute_gap") = false,
            py::arg("compute_variance") = true,
            py::arg("u1_penalty_weight") = 20.0,
            py::arg("lanczos_iter") = 28,
            py::arg("tol") = 1e-10,
            py::arg("seed") = 42ULL
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int n_sites,
                bool periodic,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_J,
                double base_beta_bq,
                double base_D,
                double base_hz,
                double base_hx,
                int sz_target,
                int chi_max,
                int n_sweeps,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                double u1_penalty_weight,
                int lanczos_iter,
                double tol,
                uint64_t seed
            ) {
                std::vector<Spin1ObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) = Spin1HaldaneCpp::scan_parameter_stm(
                        n_sites, periodic, param_name, values, base_J, base_beta_bq, base_D, base_hz, base_hx,
                        sz_target, chi_max, n_sweeps, n_trials, coop_rounds, compute_variance,
                        u1_penalty_weight, lanczos_iter, tol, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), variances(n_pts), s_half(n_pts), str_bulk(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    variances(i) = ri.energy_variance;
                    s_half(i) = ri.half_cut_entropy;
                    str_bulk(i) = ri.string_order_bulk;
                    py_res.append(spin1_obs_to_py_dict(ri));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["energy_variances"] = variances;
                out["half_cut_entropies"] = s_half;
                out["string_order_bulks"] = str_bulk;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("n_sites") = 12,
            py::arg("periodic") = false,
            py::arg("param_name") = "D",
            py::arg("values"),
            py::arg("base_J") = 1.0,
            py::arg("base_beta_bq") = 0.0,
            py::arg("base_D") = 0.0,
            py::arg("base_hz") = 0.0,
            py::arg("base_hx") = 0.0,
            py::arg("sz_target") = 0,
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 10,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("u1_penalty_weight") = 20.0,
            py::arg("lanczos_iter") = 28,
            py::arg("tol") = 1e-10,
            py::arg("seed") = 42ULL
        );

    // 10. Generalized d = n_max + 1 1D Extended Bose-Hubbard + Penrose-Onsager BEC & Bosonization Engine
    py::class_<BoseHubbardCpp, std::shared_ptr<BoseHubbardCpp>>(m, "BoseHubbardCpp")
        .def(
            py::init([](
                int n_sites,
                bool periodic,
                int n_max,
                int n_bosons,
                double t,
                double U,
                double V,
                double mu
            ) {
                return kame_make_shared<BoseHubbardCpp>(n_sites, periodic, n_max, n_bosons, t, U, V, mu);
            }),
            py::arg("n_sites") = 8,
            py::arg("periodic") = false,
            py::arg("n_max") = 3,
            py::arg("n_bosons") = -1,
            py::arg("t") = 1.0,
            py::arg("U") = 2.0,
            py::arg("V") = 0.0,
            py::arg("mu") = 0.0
        )
        .def_property_readonly("n_sites", &BoseHubbardCpp::n_sites)
        .def_property_readonly("periodic", &BoseHubbardCpp::periodic)
        .def_property_readonly("n_max", &BoseHubbardCpp::n_max)
        .def_property_readonly("local_dim", &BoseHubbardCpp::local_dim)
        .def_property_readonly("n_bosons", &BoseHubbardCpp::n_bosons)
        .def_property_readonly("sector_dimension", &BoseHubbardCpp::sector_dimension)
        .def_property_readonly("filling", &BoseHubbardCpp::filling)
        .def(
            "exact_sector_ed",
            [](const BoseHubbardCpp& self, bool compute_gap, int max_iter, double tol, uint64_t seed) {
                BosonObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, max_iter, tol, seed);
                }
                return boson_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("max_iter") = 180,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_mps",
            [](
                const BoseHubbardCpp& self,
                int chi_max,
                int n_sweeps,
                int n_trials,
                bool compute_gap,
                bool compute_variance,
                double u1_penalty_weight,
                int lanczos_iter,
                double tol,
                uint64_t seed
            ) {
                BosonObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_mps(
                        chi_max, n_sweeps, n_trials, compute_gap, compute_variance,
                        u1_penalty_weight, lanczos_iter, tol, seed
                    );
                }
                return boson_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 10,
            py::arg("n_trials") = 2,
            py::arg("compute_gap") = false,
            py::arg("compute_variance") = true,
            py::arg("u1_penalty_weight") = 24.0,
            py::arg("lanczos_iter") = 28,
            py::arg("tol") = 1e-10,
            py::arg("seed") = 42ULL
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int n_sites,
                bool periodic,
                int n_max,
                int n_bosons,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_t,
                double base_U,
                double base_V,
                double base_mu,
                int chi_max,
                int n_sweeps,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                double u1_penalty_weight,
                int lanczos_iter,
                double tol,
                uint64_t seed
            ) {
                std::vector<BosonObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) = BoseHubbardCpp::scan_parameter_stm(
                        n_sites, periodic, n_max, n_bosons, param_name, values,
                        base_t, base_U, base_V, base_mu,
                        chi_max, n_sweeps, n_trials, coop_rounds, compute_variance,
                        u1_penalty_weight, lanczos_iter, tol, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), variances(n_pts), f_conds(n_pts), k_lls(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    variances(i) = ri.energy_variance;
                    f_conds(i) = ri.condensate_fraction;
                    k_lls(i) = ri.luttinger_K_est;
                    py_res.append(boson_obs_to_py_dict(ri));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["energy_variances"] = variances;
                out["condensate_fractions"] = f_conds;
                out["luttinger_K_ests"] = k_lls;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("n_sites") = 12,
            py::arg("periodic") = false,
            py::arg("n_max") = 3,
            py::arg("n_bosons") = -1,
            py::arg("param_name") = "U",
            py::arg("values"),
            py::arg("base_t") = 1.0,
            py::arg("base_U") = 2.0,
            py::arg("base_V") = 0.0,
            py::arg("base_mu") = 0.0,
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 10,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("u1_penalty_weight") = 24.0,
            py::arg("lanczos_iter") = 28,
            py::arg("tol") = 1e-10,
            py::arg("seed") = 42ULL
        );

    // 11. 1D Single-Impurity Anderson / Kondo Model (Kronecker Lanczos ED + Continued-Fraction G_f^R + 12-Coset CAMPS)
    py::class_<AndersonImpurityCpp, std::shared_ptr<AndersonImpurityCpp>>(m, "AndersonImpurityCpp")
        .def(
            py::init([](
                int n_sites,
                bool periodic_bath,
                double t,
                double V_hyb,
                double U,
                double eps_f,
                double U_bath,
                double mu_bath,
                double hz_imp,
                int n_up,
                int n_down
            ) {
                return kame_make_shared<AndersonImpurityCpp>(
                    n_sites, periodic_bath, t, V_hyb, U, eps_f, U_bath, mu_bath, hz_imp, n_up, n_down
                );
            }),
            py::arg("n_sites") = 8,
            py::arg("periodic_bath") = false,
            py::arg("t") = 1.0,
            py::arg("V_hyb") = 0.5,
            py::arg("U") = 4.0,
            py::arg("eps_f") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("U_bath") = 0.0,
            py::arg("mu_bath") = 0.0,
            py::arg("hz_imp") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1
        )
        .def_property_readonly("n_sites", &AndersonImpurityCpp::n_sites)
        .def_property_readonly("n_bath", &AndersonImpurityCpp::n_bath)
        .def_property_readonly("periodic_bath", &AndersonImpurityCpp::periodic_bath)
        .def_property_readonly("num_modes", &AndersonImpurityCpp::num_modes)
        .def_property_readonly("n_up", &AndersonImpurityCpp::n_up)
        .def_property_readonly("n_down", &AndersonImpurityCpp::n_down)
        .def_property_readonly("n_elec", &AndersonImpurityCpp::n_elec)
        .def_property_readonly("sector_dimension", &AndersonImpurityCpp::sector_dimension)
        .def_property_readonly("target_fermion_parity", &AndersonImpurityCpp::target_fermion_parity)
        .def_property_readonly("hybridization_gamma0", &AndersonImpurityCpp::hybridization_gamma0)
        .def(
            "exact_sector_ed",
            [](
                const AndersonImpurityCpp& self,
                bool compute_gap,
                bool compute_spectral,
                double omega_min,
                double omega_max,
                int num_omega,
                double eta,
                int lanczos_poles,
                int max_iter,
                double tol,
                uint64_t seed
            ) {
                ImpurityObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(
                        compute_gap, compute_spectral, omega_min, omega_max,
                        num_omega, eta, lanczos_poles, max_iter, tol, seed
                    );
                }
                return impurity_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_spectral") = true,
            py::arg("omega_min") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("omega_max") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("num_omega") = 241,
            py::arg("eta") = 0.12,
            py::arg("lanczos_poles") = 80,
            py::arg("max_iter") = 160,
            py::arg("tol") = 1e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](
                const AndersonImpurityCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials,
                bool compute_variance
            ) {
                ImpurityObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter,
                        tol, seed, n_trials, compute_variance
                    );
                }
                return impurity_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2,
            py::arg("compute_variance") = true
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int n_sites,
                bool periodic_bath,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_t,
                double base_V_hyb,
                double base_U,
                double base_eps_f,
                bool symmetric_eps_f,
                double base_U_bath,
                double base_mu_bath,
                double base_hz_imp,
                int n_up,
                int n_down,
                int chi_max,
                int n_sweeps,
                int mode,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                uint64_t seed
            ) {
                std::vector<ImpurityObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) = AndersonImpurityCpp::scan_parameter_stm(
                        n_sites, periodic_bath, param_name, values,
                        base_t, base_V_hyb, base_U, base_eps_f, symmetric_eps_f,
                        base_U_bath, base_mu_bath, base_hz_imp, n_up, n_down,
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter,
                        tol, n_trials, coop_rounds, compute_variance, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), variances(n_pts), imp_s2s(n_pts), sing_sums(n_pts);
                Eigen::VectorXd pen_es(n_pts), phase1_pen_es(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    variances(i) = ri.energy_variance;
                    imp_s2s(i) = ri.impurity_s2;
                    sing_sums(i) = ri.impurity_bath_singlet_sum;
                    pen_es(i) = ri.penalized_energy;
                    phase1_pen_es(i) = ri.scan_phase1_penalized_energy;
                    py_res.append(impurity_obs_to_py_dict(ri));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["energy_variances"] = variances;
                out["impurity_s2s"] = imp_s2s;
                out["impurity_bath_singlet_sums"] = sing_sums;
                out["penalized_energies"] = pen_es;
                out["phase1_penalized_energies"] = phase1_pen_es;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("n_sites") = 8,
            py::arg("periodic_bath") = false,
            py::arg("param_name") = "U",
            py::arg("values"),
            py::arg("base_t") = 1.0,
            py::arg("base_V_hyb") = 0.5,
            py::arg("base_U") = 4.0,
            py::arg("base_eps_f") = -2.0,
            py::arg("symmetric_eps_f") = false,
            py::arg("base_U_bath") = 0.0,
            py::arg("base_mu_bath") = 0.0,
            py::arg("base_hz_imp") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1,
            py::arg("chi_max") = 20,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL
        );

    py::class_<KondoLatticeCpp, std::shared_ptr<KondoLatticeCpp>>(m, "KondoLatticeCpp")
        .def(
            py::init([](int n_sites, bool periodic, double t, double J_K, double J_H, double U_c, double hz, int n_elec, int two_sz) {
                return kame_make_shared<KondoLatticeCpp>(n_sites, periodic, t, J_K, J_H, U_c, hz, n_elec, two_sz);
            }),
            py::arg("n_sites") = 4,
            py::arg("periodic") = false,
            py::arg("t") = 1.0,
            py::arg("J_K") = 2.0,
            py::arg("J_H") = 0.0,
            py::arg("U_c") = 0.0,
            py::arg("hz") = 0.0,
            py::arg("n_elec") = -1,
            py::arg("two_sz") = 999999
        )
        .def_property_readonly("n_sites", &KondoLatticeCpp::n_sites)
        .def_property_readonly("periodic", &KondoLatticeCpp::periodic)
        .def_property_readonly("num_qubits", &KondoLatticeCpp::num_qubits)
        .def_property_readonly("n_elec", &KondoLatticeCpp::n_elec)
        .def_property_readonly("two_sz", &KondoLatticeCpp::two_sz)
        .def_property_readonly("sector_dimension", &KondoLatticeCpp::sector_dimension)
        .def(
            "exact_sector_ed",
            [](const KondoLatticeCpp& self, bool compute_gap, bool compute_charge_gap, int max_iter, double tol, uint64_t seed) {
                KondoLatticeObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, compute_charge_gap, max_iter, tol, seed);
                }
                return kondo_lattice_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_charge_gap") = true,
            py::arg("max_iter") = 160,
            py::arg("tol") = 1e-11,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](const KondoLatticeCpp& self, const std::string& method, int chi_max, int n_sweeps, double penalty_weight, bool compute_variance, uint64_t seed, int n_trials) {
                KondoLatticeObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(method, chi_max, n_sweeps, penalty_weight, compute_variance, seed, n_trials);
                }
                return kondo_lattice_obs_to_py_dict(r);
            },
            py::arg("method") = "camps",
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("penalty_weight") = -1.0,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int n_sites,
                bool periodic,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_t,
                double base_J_K,
                double base_J_H,
                double base_U_c,
                double base_hz,
                int n_elec,
                int two_sz,
                int chi_max,
                int n_sweeps,
                bool use_clifford,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                uint64_t seed
            ) {
                std::vector<KondoLatticeObservablesCpp> vec;
                int64_t stm_commits = 0, coop_imp = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_imp, wall_s) = KondoLatticeCpp::scan_parameter_stm(
                        n_sites, periodic, param_name, values,
                        base_t, base_J_K, base_J_H, base_U_c, base_hz,
                        n_elec, two_sz, chi_max, n_sweeps, use_clifford,
                        n_trials, coop_rounds, compute_variance, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    energies(i) = vec[static_cast<size_t>(i)].energy;
                    energies_ps(i) = vec[static_cast<size_t>(i)].energy_per_spin;
                    py_res.append(kondo_lattice_obs_to_py_dict(vec[static_cast<size_t>(i)]));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_imp;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("n_sites") = 4,
            py::arg("periodic") = false,
            py::arg("param_name") = "J_K",
            py::arg("values"),
            py::arg("base_t") = 1.0,
            py::arg("base_J_K") = 2.0,
            py::arg("base_J_H") = 0.0,
            py::arg("base_U_c") = 0.0,
            py::arg("base_hz") = 0.0,
            py::arg("n_elec") = -1,
            py::arg("two_sz") = 999999,
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("use_clifford") = true,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL
        );

    py::class_<PeriodicAndersonCpp, std::shared_ptr<PeriodicAndersonCpp>>(m, "PeriodicAndersonCpp")
        .def(
            py::init([](int n_sites, bool periodic, double t, double t_f, double V_hyb, double U, double eps_f, double hz, int n_up, int n_down) {
                return kame_make_shared<PeriodicAndersonCpp>(n_sites, periodic, t, t_f, V_hyb, U, eps_f, hz, n_up, n_down);
            }),
            py::arg("n_sites") = 4,
            py::arg("periodic") = false,
            py::arg("t") = 1.0,
            py::arg("t_f") = 0.0,
            py::arg("V_hyb") = 0.6,
            py::arg("U") = 6.0,
            py::arg("eps_f") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1
        )
        .def_property_readonly("n_sites", &PeriodicAndersonCpp::n_sites)
        .def_property_readonly("n_orbitals", &PeriodicAndersonCpp::n_orbitals)
        .def_property_readonly("periodic", &PeriodicAndersonCpp::periodic)
        .def_property_readonly("num_qubits", &PeriodicAndersonCpp::num_qubits)
        .def_property_readonly("n_up", &PeriodicAndersonCpp::n_up)
        .def_property_readonly("n_down", &PeriodicAndersonCpp::n_down)
        .def_property_readonly("n_elec", &PeriodicAndersonCpp::n_elec)
        .def_property_readonly("sector_dimension", &PeriodicAndersonCpp::sector_dimension)
        .def_property_readonly("schrieffer_wolff_J_K", &PeriodicAndersonCpp::schrieffer_wolff_J_K)
        .def(
            "exact_sector_ed",
            [](
                const PeriodicAndersonCpp& self,
                bool compute_gap,
                bool compute_spectral,
                int n_lanczos_spectral,
                double omega_min,
                double omega_max,
                int n_omega,
                double eta,
                int probe_cell,
                int max_iter,
                double tol,
                uint64_t seed
            ) {
                PeriodicAndersonObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(
                        compute_gap, compute_spectral, n_lanczos_spectral,
                        omega_min, omega_max, n_omega, eta, probe_cell, max_iter, tol, seed
                    );
                }
                return periodic_anderson_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_spectral") = true,
            py::arg("n_lanczos_spectral") = 80,
            py::arg("omega_min") = -8.0,
            py::arg("omega_max") = 8.0,
            py::arg("n_omega") = 321,
            py::arg("eta") = 0.12,
            py::arg("probe_cell") = -1,
            py::arg("max_iter") = 160,
            py::arg("tol") = 1e-11,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](const PeriodicAndersonCpp& self, const std::string& method, int chi_max, int n_sweeps, double penalty_weight, bool compute_variance, uint64_t seed, int n_trials) {
                PeriodicAndersonObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(method, chi_max, n_sweeps, penalty_weight, compute_variance, seed, n_trials);
                }
                return periodic_anderson_obs_to_py_dict(r);
            },
            py::arg("method") = "camps",
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("penalty_weight") = -1.0,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int n_sites,
                bool periodic,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_t,
                double base_t_f,
                double base_V_hyb,
                double base_U,
                double base_eps_f,
                bool symmetric_eps_f,
                double base_hz,
                int n_up,
                int n_down,
                int chi_max,
                int n_sweeps,
                int mode,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                uint64_t seed
            ) {
                std::vector<PeriodicAndersonObservablesCpp> vec;
                int64_t stm_commits = 0, coop_imp = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_imp, wall_s) = PeriodicAndersonCpp::scan_parameter_stm(
                        n_sites, periodic, param_name, values,
                        base_t, base_t_f, base_V_hyb, base_U, base_eps_f, symmetric_eps_f, base_hz,
                        n_up, n_down, chi_max, n_sweeps, mode,
                        n_trials, coop_rounds, compute_variance, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    energies(i) = vec[static_cast<size_t>(i)].energy;
                    energies_ps(i) = vec[static_cast<size_t>(i)].energy_per_spin;
                    py_res.append(periodic_anderson_obs_to_py_dict(vec[static_cast<size_t>(i)]));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_imp;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("n_sites") = 4,
            py::arg("periodic") = false,
            py::arg("param_name") = "V_hyb",
            py::arg("values"),
            py::arg("base_t") = 1.0,
            py::arg("base_t_f") = 0.0,
            py::arg("base_V_hyb") = 0.6,
            py::arg("base_U") = 6.0,
            py::arg("base_eps_f") = -3.0,
            py::arg("symmetric_eps_f") = true,
            py::arg("base_hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1,
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("mode") = 2,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL
        );

    py::class_<MultilayerHubbardCpp, std::shared_ptr<MultilayerHubbardCpp>>(m, "MultilayerHubbardCpp")
        .def(
            py::init([](
                int lx,
                int ly,
                int n_layers,
                bool periodic_x,
                bool periodic_y,
                double t,
                double t_prime,
                double t_perp,
                double U,
                double J_perp,
                double V_perp,
                double V_intra,
                std::vector<double> layer_potentials,
                double hz,
                int n_up,
                int n_down
            ) {
                return kame_make_shared<MultilayerHubbardCpp>(
                    lx, ly, n_layers, periodic_x, periodic_y,
                    t, t_prime, t_perp, U, J_perp, V_perp, V_intra,
                    std::move(layer_potentials), hz, n_up, n_down
                );
            }),
            py::arg("lx") = 2,
            py::arg("ly") = 2,
            py::arg("n_layers") = 2,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = false,
            py::arg("t") = 1.0,
            py::arg("t_prime") = 0.0,
            py::arg("t_perp") = 1.0,
            py::arg("U") = 8.0,
            py::arg("J_perp") = 0.0,
            py::arg("V_perp") = 0.0,
            py::arg("V_intra") = 0.0,
            py::arg("layer_potentials") = std::vector<double>{},
            py::arg("hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1
        )
        .def_property_readonly("lx", &MultilayerHubbardCpp::lx)
        .def_property_readonly("ly", &MultilayerHubbardCpp::ly)
        .def_property_readonly("n_layers", &MultilayerHubbardCpp::n_layers)
        .def_property_readonly("n_sites", &MultilayerHubbardCpp::n_sites)
        .def_property_readonly("num_qubits", &MultilayerHubbardCpp::num_qubits)
        .def_property_readonly("n_up", &MultilayerHubbardCpp::n_up)
        .def_property_readonly("n_down", &MultilayerHubbardCpp::n_down)
        .def_property_readonly("n_elec", &MultilayerHubbardCpp::n_elec)
        .def_property_readonly("sector_dimension", &MultilayerHubbardCpp::sector_dimension)
        .def(
            "exact_sector_ed",
            [](const MultilayerHubbardCpp& self, bool compute_gap, bool compute_charge_gap, int max_iter, double tol, uint64_t seed) {
                MultilayerHubbardObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, compute_charge_gap, max_iter, tol, seed);
                }
                return multilayer_hubbard_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_charge_gap") = false,
            py::arg("max_iter") = 240,
            py::arg("tol") = 1e-11,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [](const MultilayerHubbardCpp& self, int chi_max, int n_sweeps, int mode, double penalty_weight, bool compute_variance, uint64_t seed, int n_trials) {
                MultilayerHubbardObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(chi_max, n_sweeps, mode, penalty_weight, compute_variance, seed, n_trials);
                }
                return multilayer_hubbard_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 8,
            py::arg("mode") = 2,
            py::arg("penalty_weight") = -1.0,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 1
        )
        .def_static(
            "scan_parameter_stm",
            [](
                int lx,
                int ly,
                int n_layers,
                bool periodic_x,
                bool periodic_y,
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                double base_t,
                double base_t_prime,
                double base_t_perp,
                double base_U,
                double base_J_perp,
                double base_V_perp,
                double base_V_intra,
                double base_delta_eps_inner,
                const std::vector<double>& base_layer_potentials,
                bool has_explicit_layer_potentials,
                double base_hz,
                int n_up,
                int n_down,
                int chi_max,
                int n_sweeps,
                int mode,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                uint64_t seed
            ) {
                std::vector<MultilayerHubbardObservablesCpp> vec;
                int64_t stm_commits = 0, coop_imp = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_imp, wall_s) = MultilayerHubbardCpp::scan_parameter_stm(
                        lx, ly, n_layers, periodic_x, periodic_y, param_name, values,
                        base_t, base_t_prime, base_t_perp, base_U, base_J_perp, base_V_perp, base_V_intra,
                        base_delta_eps_inner, base_layer_potentials, has_explicit_layer_potentials, base_hz,
                        n_up, n_down, chi_max, n_sweeps, mode,
                        n_trials, coop_rounds, compute_variance, seed
                    );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    energies(i) = vec[static_cast<size_t>(i)].energy;
                    energies_ps(i) = vec[static_cast<size_t>(i)].energy_per_spin;
                    py_res.append(multilayer_hubbard_obs_to_py_dict(vec[static_cast<size_t>(i)]));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_imp;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("lx") = 2,
            py::arg("ly") = 2,
            py::arg("n_layers") = 2,
            py::arg("periodic_x") = false,
            py::arg("periodic_y") = false,
            py::arg("param_name") = "t_perp",
            py::arg("values"),
            py::arg("base_t") = 1.0,
            py::arg("base_t_prime") = 0.0,
            py::arg("base_t_perp") = 1.0,
            py::arg("base_U") = 8.0,
            py::arg("base_J_perp") = 0.0,
            py::arg("base_V_perp") = 0.0,
            py::arg("base_V_intra") = 0.0,
            py::arg("base_delta_eps_inner") = 0.0,
            py::arg("base_layer_potentials") = std::vector<double>{},
            py::arg("has_explicit_layer_potentials") = false,
            py::arg("base_hz") = 0.0,
            py::arg("n_up") = -1,
            py::arg("n_down") = -1,
            py::arg("chi_max") = 32,
            py::arg("n_sweeps") = 8,
            py::arg("mode") = 2,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("seed") = 42ULL
        );

    py::class_<equipoise::StmRunHandleCpp, std::shared_ptr<equipoise::StmRunHandleCpp>>(m, "StmRunHandleCpp")
        .def(
            py::init<std::string, std::string, std::string>(),
            py::arg("run_id"),
            py::arg("family") = "",
            py::arg("solver") = ""
        )
        .def_property_readonly("run_id", &equipoise::StmRunHandleCpp::run_id)
        .def_property_readonly("family", &equipoise::StmRunHandleCpp::family)
        .def_property_readonly("solver", &equipoise::StmRunHandleCpp::solver)
        .def("request_stop", &equipoise::StmRunHandleCpp::request_stop)
        .def("reset_stop", &equipoise::StmRunHandleCpp::reset_stop)
        .def("stop_requested", &equipoise::StmRunHandleCpp::stop_requested)
        .def(
            "set_status",
            &equipoise::StmRunHandleCpp::set_status,
            py::arg("status"),
            py::arg("phase") = ""
        )
        .def(
            "init_finite_temperature",
            &equipoise::StmRunHandleCpp::init_finite_temperature,
            py::arg("temperatures_K"),
            py::arg("phase") = "initializing_cooling",
            py::arg("total_units") = 1,
            py::arg("total_samples") = 0
        )
        .def(
            "publish_finite_temperature_point",
            &equipoise::StmRunHandleCpp::publish_finite_temperature_point,
            py::arg("phase"),
            py::arg("completed_units"),
            py::arg("total_units"),
            py::arg("temp_idx"),
            py::arg("state_label"),
            py::arg("u_meV") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("c_J_mol_K") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("s_J_mol_K") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("chi_iso_emu_mol") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("half_cut_entropy") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("max_bond_dim") = 0,
            py::arg("sample_cnt") = -1
        )
        .def(
            "init_finite_temperature_dynamics",
            &equipoise::StmRunHandleCpp::init_finite_temperature_dynamics,
            py::arg("temperatures_K"),
            py::arg("times_meV_inv"),
            py::arg("phase") = "cooling_initial_tfd",
            py::arg("total_units") = 1
        )
        .def(
            "publish_finite_temperature_dynamics_step",
            &equipoise::StmRunHandleCpp::publish_finite_temperature_dynamics_step,
            py::arg("phase"),
            py::arg("completed_units"),
            py::arg("total_units"),
            py::arg("temp_idx"),
            py::arg("state_label"),
            py::arg("completed_steps_at_temp") = -1,
            py::arg("local_autocorr_re") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("nmr_inv_t1_s_inv") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("half_cut_entropy") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("max_bond_dim") = 0
        )
        .def("snapshot_dict", [](const equipoise::StmRunHandleCpp& h) -> py::dict {
            using RunShot = Transactional::Snapshot<equipoise::RunTelemetryStmNode>;
            using ScanShot = Transactional::Snapshot<equipoise::CampsFieldStmNode>;
            using QmcShot = Transactional::Snapshot<equipoise::QmcLadderStmNode>;

            RunShot rshot(*h.telemetry_node());
            const auto& pl = rshot[*h.telemetry_node()];
            int64_t stm_commits = static_cast<int64_t>(h.telemetry_node()->numTransactionsCommitted());

            int completed = pl.completed_units;
            if (pl.live_done_counter) {
                completed = pl.phase_done_offset + pl.live_done_counter->load(std::memory_order_acquire);
                if (pl.total_units > 0) completed = std::min(pl.total_units, completed);
            }

            py::dict out;
            out["run_id"] = h.run_id();
            out["family"] = h.family();
            out["solver"] = h.solver();
            out["kind"] = pl.kind;
            out["status"] = pl.status;
            out["phase"] = pl.phase;
            out["stop_requested"] = h.stop_requested();
            out["provisional"] = (pl.status != "done");
            out["energy_norm_divisor"] = pl.energy_norm_divisor;

            const double div = (pl.energy_norm_divisor > 0.0) ? pl.energy_norm_divisor : 1.0;

            if (pl.kind == "parameter_scan" && pl.scan_nodes && pl.scan_values) {
                const int n_pts = static_cast<int>(std::min(pl.scan_nodes->size(), pl.scan_values->size()));
                Eigen::VectorXd vals(n_pts), energies(n_pts), energies_ps(n_pts);
                Eigen::VectorXd half_s(n_pts), max_s(n_pts);
                Eigen::VectorXi gens(n_pts), coops(n_pts), bdims(n_pts), dmoves(n_pts);
                int seeded = 0;
                int64_t total_coop = 0;
                const double nan_v = std::numeric_limits<double>::quiet_NaN();

                for (int i = 0; i < n_pts; ++i) {
                    vals(i) = (*pl.scan_values)[static_cast<size_t>(i)];
                    const auto& nd = (*pl.scan_nodes)[static_cast<size_t>(i)];
                    stm_commits += static_cast<int64_t>(nd->numTransactionsCommitted());
                    ScanShot sshot(*nd);
                    const auto& spl = sshot[*nd];
                    gens(i) = spl.generation;
                    coops(i) = spl.coop_improvements;
                    total_coop += static_cast<int64_t>(spl.coop_improvements);
                    if (spl.incumbent) {
                        ++seeded;
                        const double ep = std::isnan(spl.incumbent->physical_energy)
                                              ? spl.incumbent->energy
                                              : spl.incumbent->physical_energy;
                        energies(i) = ep;
                        energies_ps(i) = ep / div;
                        half_s(i) = spl.incumbent->half_cut_entropy;
                        max_s(i) = spl.incumbent->max_entropy;
                        bdims(i) = spl.incumbent->max_bond_dim_used;
                        dmoves(i) = spl.incumbent->disentangle_moves;
                    } else {
                        energies(i) = nan_v;
                        energies_ps(i) = nan_v;
                        half_s(i) = nan_v;
                        max_s(i) = nan_v;
                        bdims(i) = 0;
                        dmoves(i) = 0;
                    }
                }
                out["param_name"] = pl.scan_param_name;
                out["n_points"] = n_pts;
                out["points_seeded"] = seeded;
                out["total_coop_improvements"] = total_coop;
                out["values"] = vals;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["generations"] = gens;
                out["coop_improvements"] = coops;
                out["half_cut_entropies"] = half_s;
                out["max_entropies"] = max_s;
                out["max_bond_dims"] = bdims;
                out["disentangle_moves"] = dmoves;
            } else if (pl.kind == "qmc_parallel_tempering" && pl.qmc_rep_nodes && pl.qmc_temperatures) {
                const int n_t = static_cast<int>(std::min(pl.qmc_rep_nodes->size(), pl.qmc_temperatures->size()));
                Eigen::VectorXd temps(n_t), lzf(n_t), eps_run(n_t);
                Eigen::VectorXi swept(n_t), swapped(n_t), ham(n_t), accel(n_t);
                const int n_b = std::max(0, n_t - 1);
                Eigen::VectorXd sw_att(n_b), sw_acc(n_b), sw_rate(n_b);
                int sum_swept = 0;
                const double nan_v = std::numeric_limits<double>::quiet_NaN();

                for (int k = 0; k < n_t; ++k) {
                    temps(k) = (*pl.qmc_temperatures)[static_cast<size_t>(k)];
                    const auto& rn = (*pl.qmc_rep_nodes)[static_cast<size_t>(k)];
                    stm_commits += static_cast<int64_t>(rn->numTransactionsCommitted());
                    QmcShot qshot(*rn);
                    const auto& qpl = qshot[*rn];
                    const int sw_k = std::min(pl.qmc_total_sweeps, qpl.swept_epoch * pl.qmc_chunk_sweeps);
                    const int sp_k = std::min(pl.qmc_total_sweeps, qpl.swapped_epoch * pl.qmc_chunk_sweeps);
                    swept(k) = sw_k;
                    swapped(k) = sp_k;
                    sum_swept += sw_k;
                    lzf(k) = qpl.log_zf;
                    ham(k) = qpl.gs_hamming;
                    accel(k) = qpl.accel_mode ? 1 : 0;
                    eps_run(k) = qpl.last_energy_per_spin;
                    if (k < n_b) {
                        sw_att(k) = static_cast<double>(qpl.swap_attempts);
                        sw_acc(k) = static_cast<double>(qpl.swap_accepts);
                        sw_rate(k) = (qpl.swap_attempts > 0)
                                         ? (static_cast<double>(qpl.swap_accepts) / static_cast<double>(qpl.swap_attempts))
                                         : nan_v;
                    }
                }
                completed = sum_swept;
                out["n_replicas"] = n_t;
                out["num_spins"] = pl.qmc_num_spins;
                out["total_sweeps"] = pl.qmc_total_sweeps;
                out["chunk_sweeps"] = pl.qmc_chunk_sweeps;
                out["thermalization_sweeps"] = pl.qmc_n_therm;
                out["temperatures"] = temps;
                out["swept_sweeps"] = swept;
                out["swapped_sweeps"] = swapped;
                out["log_zf"] = lzf;
                out["gs_hamming"] = ham;
                out["accel_mode"] = accel;
                out["running_energy_per_spin"] = eps_run;
                out["swap_attempts"] = sw_att;
                out["swap_accepts"] = sw_acc;
                out["swap_accept_rates"] = sw_rate;
            } else if (pl.kind == "variational_sweeps") {
                out["trial"] = pl.trial;
                out["n_trials"] = pl.n_trials;
                out["sweep"] = pl.sweep;
                out["n_sweeps"] = pl.n_sweeps;
                out["best_energy_per_spin"] = pl.best_energy / div;
                out["current_energy_per_spin"] = pl.current_energy / div;
                out["max_bond_dim_used"] = pl.max_bond_dim_used;
                out["half_cut_entropy"] = pl.half_cut_entropy;
                out["max_entropy"] = pl.max_entropy;
                out["disentangle_moves"] = pl.disentangle_moves;
                Eigen::VectorXd se(static_cast<int>(pl.sweep_energies.size()));
                for (size_t i = 0; i < pl.sweep_energies.size(); ++i) se(static_cast<int>(i)) = pl.sweep_energies[i];
                out["sweep_energies"] = se;
            } else if (pl.kind == "krylov_ed") {
                out["stage"] = pl.phase;
                out["sector_dim"] = pl.sector_dim;
                out["lanczos_iter"] = pl.lanczos_iter;
                out["max_lanczos_iter"] = pl.max_lanczos_iter;
                out["ritz_energy_per_spin"] = pl.current_energy / div;
                out["residual_norm"] = pl.residual_norm;
                Eigen::VectorXd re(static_cast<int>(pl.ritz_energies.size()));
                for (size_t i = 0; i < pl.ritz_energies.size(); ++i) re(static_cast<int>(i)) = pl.ritz_energies[i];
                out["ritz_energies"] = re;
            } else if (pl.kind == "finite_temperature") {
                const int n_t = static_cast<int>(pl.ft_temperatures_K.size());
                auto to_vec_d = [](const std::vector<double>& v) {
                    Eigen::VectorXd a(static_cast<int>(v.size()));
                    for (size_t i = 0; i < v.size(); ++i) a(static_cast<int>(i)) = v[i];
                    return a;
                };
                auto to_vec_i = [](const std::vector<int>& v) {
                    Eigen::VectorXi a(static_cast<int>(v.size()));
                    for (size_t i = 0; i < v.size(); ++i) a(static_cast<int>(i)) = v[i];
                    return a;
                };
                out["temperatures_K"] = to_vec_d(pl.ft_temperatures_K);
                out["temperatures"] = to_vec_d(pl.ft_temperatures_K);
                out["internal_energy_per_site_meV"] = to_vec_d(pl.ft_u_meV);
                out["specific_heat_J_per_mol_K"] = to_vec_d(pl.ft_c_J_mol_K);
                out["entropy_J_per_mol_K"] = to_vec_d(pl.ft_s_J_mol_K);
                out["chi_iso_emu_per_mol"] = to_vec_d(pl.ft_chi_iso_emu_mol);
                out["half_cut_entropies"] = to_vec_d(pl.ft_half_cut_entropies);
                out["max_bond_dims"] = to_vec_i(pl.ft_max_bond_dims);
                out["completed_samples"] = to_vec_i(pl.ft_completed_samples);
                out["total_samples"] = pl.ft_total_samples;
                py::list sts;
                for (int k = 0; k < n_t && k < static_cast<int>(pl.ft_states.size()); ++k) {
                    sts.append(pl.ft_states[static_cast<size_t>(k)]);
                }
                out["states"] = sts;
            } else if (pl.kind == "finite_temperature_dynamics") {
                const int n_t = static_cast<int>(pl.ft_temperatures_K.size());
                auto to_vec_d = [](const std::vector<double>& v) {
                    Eigen::VectorXd a(static_cast<int>(v.size()));
                    for (size_t i = 0; i < v.size(); ++i) a(static_cast<int>(i)) = v[i];
                    return a;
                };
                auto to_vec_i = [](const std::vector<int>& v) {
                    Eigen::VectorXi a(static_cast<int>(v.size()));
                    for (size_t i = 0; i < v.size(); ++i) a(static_cast<int>(i)) = v[i];
                    return a;
                };
                out["temperatures_K"] = to_vec_d(pl.ft_temperatures_K);
                out["temperatures"] = to_vec_d(pl.ft_temperatures_K);
                out["times_meV_inv"] = to_vec_d(pl.ft_times_meV_inv);
                out["completed_time_steps"] = to_vec_i(pl.ft_completed_time_steps);
                out["total_time_steps"] = pl.ft_total_time_steps;
                out["local_autocorr_re"] = to_vec_d(pl.ft_local_autocorr_re);
                out["nmr_inv_t1_s_inv"] = to_vec_d(pl.ft_nmr_inv_t1_s_inv);
                out["half_cut_entropies"] = to_vec_d(pl.ft_half_cut_entropies);
                out["max_bond_dims"] = to_vec_i(pl.ft_max_bond_dims);
                py::list sts;
                for (int k = 0; k < n_t && k < static_cast<int>(pl.ft_states.size()); ++k) {
                    sts.append(pl.ft_states[static_cast<size_t>(k)]);
                }
                out["states"] = sts;
            }

            out["completed_units"] = completed;
            out["total_units"] = pl.total_units;
            out["stm_commits"] = stm_commits;
            return out;
        });

    m.def(
        "set_thread_run_handle",
        [](std::shared_ptr<equipoise::StmRunHandleCpp> h) {
            equipoise::set_current_thread_run_handle(std::move(h));
        },
        py::arg("handle").none(true)
    );
    m.def("get_thread_run_handle", []() { return equipoise::current_thread_run_handle(); });
    m.def("clear_thread_run_handle", []() { equipoise::set_current_thread_run_handle(nullptr); });

    // --- C++20 Finite-Temperature Purification, Pure-State METTS & Barthel Real-Time Dynamics ---
    m.def(
        "run_purification_trajectories_parallel",
        [](const py::sequence& ham_dicts,
           const std::vector<double>& betas_asc,
           int chi_max,
           const std::vector<std::string>& evolvers,
           const std::vector<std::string>& gauges,
           const std::vector<bool>& u1_flags,
           const std::vector<int>& u1_charges,
           double dbeta_max_in,
           int n_disentangle_iters,
           const std::vector<int>& asc_to_orig_idx,
           bool save_base_states) -> py::list {
            std::vector<equipoise::PurificationHamiltonianInputCpp> hams;
            hams.reserve(py::len(ham_dicts));
            for (auto item : ham_dicts) {
                hams.push_back(equipoise::parse_purif_ham_from_py(py::cast<py::dict>(item)));
            }
            std::vector<equipoise::PurificationTrajectoryOutCpp> res;
            {
                py::gil_scoped_release release;
                res = equipoise::run_purification_trajectories_parallel_cpp(
                    hams, betas_asc, chi_max, evolvers, gauges, u1_flags, u1_charges,
                    dbeta_max_in, n_disentangle_iters, asc_to_orig_idx, save_base_states
                );
            }
            py::list out;
            for (size_t i = 0; i < res.size(); ++i) {
                out.append(equipoise::purif_traj_to_py_dict(res[i], (i == 0 && save_base_states)));
            }
            return out;
        },
        py::arg("ham_dicts"),
        py::arg("betas_asc"),
        py::arg("chi_max"),
        py::arg("evolvers"),
        py::arg("gauges"),
        py::arg("u1_flags"),
        py::arg("u1_charges"),
        py::arg("dbeta_max_in") = -1.0,
        py::arg("n_disentangle_iters") = 5,
        py::arg("asc_to_orig_idx") = std::vector<int>{},
        py::arg("save_base_states") = false
    );

    m.def(
        "cool_purification_with_saved_states",
        [](const py::dict& ham_dict,
           const std::vector<double>& betas_asc,
           int chi_max,
           const std::string& evolver,
           const std::string& ancilla_gauge,
           double dbeta_max_in,
           int n_disentangle_iters,
           bool use_u1_symmetry,
           const std::vector<int>& u1_charges) -> py::dict {
            auto ham = equipoise::parse_purif_ham_from_py(ham_dict);
            equipoise::PurificationTrajectoryOutCpp tr;
            {
                py::gil_scoped_release release;
                tr = equipoise::cool_purification_trajectory_cpp(
                    ham, betas_asc, chi_max, evolver, ancilla_gauge, use_u1_symmetry, u1_charges,
                    dbeta_max_in, n_disentangle_iters, true, true, false
                );
            }
            return equipoise::purif_traj_to_py_dict(tr, true);
        },
        py::arg("ham_dict"),
        py::arg("betas_asc"),
        py::arg("chi_max"),
        py::arg("evolver"),
        py::arg("ancilla_gauge") = "none",
        py::arg("dbeta_max_in") = -1.0,
        py::arg("n_disentangle_iters") = 0,
        py::arg("use_u1_symmetry") = false,
        py::arg("u1_charges") = std::vector<int>{}
    );

    m.def(
        "evaluate_super_product_strings_batch",
        [](const py::sequence& states_seq,
           const std::vector<int>& start_sites,
           const py::sequence& interval_ops_seq) -> py::array_t<equipoise::cd_t> {
            std::vector<std::vector<equipoise::SuperSiteTensorCpp>> states;
            states.reserve(py::len(states_seq));
            for (auto st_handle : states_seq) {
                py::sequence site_seq = py::cast<py::sequence>(st_handle);
                std::vector<equipoise::SuperSiteTensorCpp> one_st;
                one_st.reserve(py::len(site_seq));
                for (auto site_h : site_seq) {
                    one_st.push_back(equipoise::py_arr_to_super_site_cpp(site_h));
                }
                states.push_back(std::move(one_st));
            }
            std::vector<std::vector<equipoise::RowMatXcd>> interval_ops;
            interval_ops.reserve(py::len(interval_ops_seq));
            for (auto q_handle : interval_ops_seq) {
                py::sequence ops_q_seq = py::cast<py::sequence>(q_handle);
                std::vector<equipoise::RowMatXcd> ops_q;
                ops_q.reserve(py::len(ops_q_seq));
                for (auto m_h : ops_q_seq) {
                    ops_q.push_back(equipoise::py_arr_to_rowmat_cd(m_h));
                }
                interval_ops.push_back(std::move(ops_q));
            }
            equipoise::RowMatXcd res_mat;
            {
                py::gil_scoped_release release;
                res_mat = equipoise::evaluate_super_product_strings_batch_cpp(states, start_sites, interval_ops);
            }
            py::array_t<equipoise::cd_t> out({res_mat.rows(), res_mat.cols()});
            if (res_mat.size() > 0) {
                std::memcpy(out.mutable_data(), res_mat.data(), static_cast<size_t>(res_mat.size()) * sizeof(equipoise::cd_t));
            }
            return out;
        },
        py::arg("states"),
        py::arg("start_sites"),
        py::arg("interval_ops")
    );

    m.def(
        "run_metts_step",
        [](const py::dict& ham0_dict,
           const std::vector<std::pair<int, int>>& pert_keys,
           const py::sequence& pert_ham_dicts,
           const std::string& evolver0,
           const std::vector<std::string>& pert_evolvers,
           const py::sequence& cps_cur_seq,
           double beta_meV_inv,
           int chi_max,
           double dbeta_max_in,
           bool measure_observables,
           const py::sequence& collapse_bases_seq,
           const std::vector<double>& uniform_draws) -> py::dict {
            auto ham0 = equipoise::parse_purif_ham_from_py(ham0_dict);
            std::vector<equipoise::PurificationHamiltonianInputCpp> pert_hams;
            pert_hams.reserve(py::len(pert_ham_dicts));
            for (auto item : pert_ham_dicts) {
                pert_hams.push_back(equipoise::parse_purif_ham_from_py(py::cast<py::dict>(item)));
            }
            std::vector<std::vector<equipoise::cd_t>> cps_cur;
            cps_cur.reserve(py::len(cps_cur_seq));
            for (auto kv : cps_cur_seq) {
                py::array_t<equipoise::cd_t, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(kv);
                cps_cur.emplace_back(arr.data(), arr.data() + arr.size());
            }
            std::vector<equipoise::RowMatXcd> site_bases;
            site_bases.reserve(py::len(collapse_bases_seq));
            for (auto bv : collapse_bases_seq) site_bases.push_back(equipoise::py_arr_to_rowmat_cd(bv));

            equipoise::MettsStepOutCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::run_metts_step_cpp(
                    ham0, pert_keys, pert_hams, evolver0, pert_evolvers, cps_cur,
                    beta_meV_inv, chi_max, dbeta_max_in, measure_observables, site_bases, uniform_draws
                );
            }
            py::dict out;
            out["rec38"] = res.rec38;
            py::list nxt;
            for (const auto& v : res.next_cps) {
                py::array_t<equipoise::cd_t> a(static_cast<py::ssize_t>(v.size()));
                std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(equipoise::cd_t));
                nxt.append(std::move(a));
            }
            out["next_cps"] = std::move(nxt);
            out["half_s"] = res.half_s;
            out["max_s"] = res.max_s;
            out["max_chi"] = res.max_chi;
            return out;
        },
        py::arg("ham0_dict"),
        py::arg("pert_keys"),
        py::arg("pert_ham_dicts"),
        py::arg("evolver0"),
        py::arg("pert_evolvers"),
        py::arg("cps_cur"),
        py::arg("beta_meV_inv"),
        py::arg("chi_max"),
        py::arg("dbeta_max_in") = -1.0,
        py::arg("measure_observables") = true,
        py::arg("collapse_site_bases"),
        py::arg("uniform_draws")
    );

    m.def(
        "evolve_barthel_wightman_correlator",
        [](const py::dict& ham_dict,
           const py::sequence& tfd_state_seq,
           int source_site,
           const py::handle& source_op_b_py,
           const py::sequence& target_ops_seq,
           double dt_meV_inv,
           int n_steps,
           int chi_max,
           const std::string& evolver,
           bool publish_stm,
           int temp_orig_idx,
           int progress_offset,
           int progress_total,
           const std::string& phase_label) -> py::dict {
            auto ham = equipoise::parse_purif_ham_from_py(ham_dict);
            std::vector<equipoise::SuperSiteTensorCpp> tfd_state;
            tfd_state.reserve(py::len(tfd_state_seq));
            for (auto item : tfd_state_seq) tfd_state.push_back(equipoise::py_arr_to_super_site_cpp(item));
            auto op_b = equipoise::py_arr_to_rowmat_cd(source_op_b_py);
            std::vector<equipoise::RowMatXcd> ops_a;
            ops_a.reserve(py::len(target_ops_seq));
            for (auto item : target_ops_seq) ops_a.push_back(equipoise::py_arr_to_rowmat_cd(item));

            equipoise::BarthelCorrelatorOutCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::evolve_barthel_wightman_correlator_cpp(
                    ham, tfd_state, source_site, op_b, ops_a, dt_meV_inv, n_steps, chi_max, evolver,
                    publish_stm, temp_orig_idx, progress_offset, progress_total, phase_label
                );
            }
            py::dict out;
            out["wightman_spacetime"] = res.wightman_spacetime;
            out["half_cut_entropies"] = res.half_cut_entropies;
            out["max_bond_dims"] = res.max_bond_dims;
            return out;
        },
        py::arg("ham_dict"),
        py::arg("tfd_state"),
        py::arg("source_site"),
        py::arg("source_op_b"),
        py::arg("target_site_ops_a"),
        py::arg("dt_meV_inv"),
        py::arg("n_steps"),
        py::arg("chi_max"),
        py::arg("evolver"),
        py::arg("publish_stm") = false,
        py::arg("temp_orig_idx") = 0,
        py::arg("progress_offset") = 0,
        py::arg("progress_total") = 0,
        py::arg("phase_label") = "barthel_realtime"
    );

    m.def(
        "evolve_barthel_batch_parallel",
        [](const py::dict& ham_dict,
           const py::sequence& saved_states_seq,
           const py::sequence& ops_xyz_seq,
           const std::vector<std::array<int, 4>>& task_quads,
           double dt_meV_inv,
           int n_steps,
           int chi_max,
           const std::string& evolver) -> py::list {
            auto ham = equipoise::parse_purif_ham_from_py(ham_dict);
            std::vector<std::vector<equipoise::SuperSiteTensorCpp>> saved_states;
            saved_states.reserve(py::len(saved_states_seq));
            for (auto st_seq : saved_states_seq) {
                py::sequence s_inner = py::cast<py::sequence>(st_seq);
                std::vector<equipoise::SuperSiteTensorCpp> st;
                st.reserve(py::len(s_inner));
                for (auto ten : s_inner) st.push_back(equipoise::py_arr_to_super_site_cpp(ten));
                saved_states.push_back(std::move(st));
            }
            std::vector<std::vector<equipoise::RowMatXcd>> ops_xyz;
            ops_xyz.reserve(py::len(ops_xyz_seq));
            for (auto ax_seq : ops_xyz_seq) {
                py::sequence a_inner = py::cast<py::sequence>(ax_seq);
                std::vector<equipoise::RowMatXcd> ax_ops;
                ax_ops.reserve(py::len(a_inner));
                for (auto m_py : a_inner) ax_ops.push_back(equipoise::py_arr_to_rowmat_cd(m_py));
                ops_xyz.push_back(std::move(ax_ops));
            }
            std::vector<equipoise::BarthelBatchTaskCpp> tasks;
            tasks.reserve(task_quads.size());
            for (const auto& q : task_quads) {
                tasks.push_back({q[0], q[1], q[2], q[3]});
            }

            std::vector<equipoise::BarthelCorrelatorOutCpp> res_vec;
            {
                py::gil_scoped_release release;
                res_vec = equipoise::evolve_barthel_batch_parallel_cpp(
                    ham, saved_states, ops_xyz, tasks, dt_meV_inv, n_steps, chi_max, evolver
                );
            }
            py::list out_list;
            for (const auto& r : res_vec) {
                py::dict d;
                d["wightman_spacetime"] = r.wightman_spacetime;
                py::list ax_list;
                for (const auto& m_ax : r.wightman_spacetime_axes) {
                    ax_list.append(m_ax);
                }
                d["wightman_spacetime_axes"] = std::move(ax_list);
                d["half_cut_entropies"] = r.half_cut_entropies;
                d["max_bond_dims"] = r.max_bond_dims;
                out_list.append(std::move(d));
            }
            return out_list;
        },
        py::arg("ham_dict"),
        py::arg("saved_states"),
        py::arg("ops_xyz"),
        py::arg("task_quads"),
        py::arg("dt_meV_inv"),
        py::arg("n_steps"),
        py::arg("chi_max"),
        py::arg("evolver")
    );

    m.def(
        "u1_sz_sector_lanczos",
        [](int n_active,
           int n_down,
           const std::vector<double>& hz_act,
           const std::vector<std::tuple<int, int, double, double, double>>& bond_tuples,
           int k_lowest,
           int max_iter,
           double tol,
           uint64_t seed,
           bool compute_local_sz,
           bool compute_szz,
           bool compute_variance,
           int64_t full_reorth_max_dim) -> py::dict {
            if (n_active <= 0 || n_active > 62) {
                throw py::value_error("u1_sz_sector_lanczos: n_active must lie in [1, 62].");
            }
            if (n_down < 0 || n_down > n_active) {
                throw py::value_error("u1_sz_sector_lanczos: n_down must lie in [0, n_active].");
            }
            if (!hz_act.empty() && static_cast<int>(hz_act.size()) != n_active) {
                throw py::value_error("u1_sz_sector_lanczos: hz_act length must equal n_active.");
            }
            std::vector<equipoise::U1SzBondInputCpp> bonds;
            bonds.reserve(bond_tuples.size());
            for (const auto& bt : bond_tuples) {
                const int u = std::get<0>(bt);
                const int v = std::get<1>(bt);
                if (u < 0 || u >= n_active || v < 0 || v >= n_active) {
                    throw py::value_error("u1_sz_sector_lanczos: bond site index out of range [0, n_active).");
                }
                bonds.push_back({
                    u,
                    v,
                    std::get<2>(bt),
                    std::get<3>(bt),
                    std::get<4>(bt),
                });
            }
            equipoise::U1SzSectorResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::u1_sz_sector_lanczos_cpp(
                    n_active,
                    n_down,
                    hz_act,
                    bonds,
                    k_lowest,
                    max_iter,
                    tol,
                    seed,
                    compute_local_sz,
                    compute_szz,
                    compute_variance,
                    full_reorth_max_dim
                );
            }
            py::dict out;
            out["n_active"] = res.n_active;
            out["n_down"] = res.n_down;
            out["two_sz"] = res.two_sz;
            out["sector_dimension"] = res.sector_dimension;
            out["lanczos_iterations"] = res.lanczos_iterations;
            out["used_three_term_mode"] = res.used_three_term_mode;
            out["energy"] = res.energy;
            out["energy_variance"] = res.energy_variance;
            out["lowest_eigenvalues"] = res.lowest_eigenvalues;
            out["local_sz_active"] = res.has_local_sz ? py::cast(res.local_sz_active) : py::none();
            out["szz_matrix_active"] = res.has_szz_matrix ? py::cast(res.szz_matrix_active) : py::none();
            out["elapsed_s"] = res.elapsed_s;
            out["backend"] = res.used_three_term_mode
                                 ? "cpp20_eigen_bipartite_u1_sz_3term_lanczos"
                                 : "cpp20_eigen_bipartite_u1_sz_reorth_lanczos";
            return out;
        },
        py::arg("n_active"),
        py::arg("n_down"),
        py::arg("hz_act"),
        py::arg("bonds"),
        py::arg("k_lowest") = 1,
        py::arg("max_iter") = 180,
        py::arg("tol") = 1.0e-12,
        py::arg("seed") = 42,
        py::arg("compute_local_sz") = true,
        py::arg("compute_szz") = false,
        py::arg("compute_variance") = true,
        py::arg("full_reorth_max_dim") = 65536
    );

    // -----------------------------------------------------------------------
    // 14. Pyrochlore Dipolar & Nearest-Neighbor Spin Ice Deterministic CMC
    // -----------------------------------------------------------------------
    m.def(
        "run_spin_ice_cmc",
        [](const Eigen::MatrixXd& m_mat_K,
           const Eigen::VectorXd& h_zeeman_K,
           const Eigen::MatrixXd& easy_axes,
           const std::vector<std::array<int, 4>>& tet_spins,
           const std::vector<std::array<int, 2>>& spin_tets,
           const Eigen::VectorXd& temperatures_K,
           int n_therm,
           int n_meas,
           int chunk_sweeps,
           int loop_moves_per_sweep,
           bool enable_loop_updates,
           bool enable_bkl_low_t,
           bool use_stm_wavefront,
           bool record_low_t_corr,
           uint64_t master_seed) {
            equipoise::SpinIceCmcResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::run_spin_ice_cmc_cpp(
                    m_mat_K,
                    h_zeeman_K,
                    easy_axes,
                    tet_spins,
                    spin_tets,
                    temperatures_K,
                    n_therm,
                    n_meas,
                    chunk_sweeps,
                    loop_moves_per_sweep,
                    enable_loop_updates,
                    enable_bkl_low_t,
                    use_stm_wavefront,
                    record_low_t_corr,
                    master_seed
                );
            }
            std::vector<int> final_sig(res.final_low_T_sigma.begin(), res.final_low_T_sigma.end());
            py::dict out;
            out["n_spins"] = res.n_spins;
            out["n_tet"] = res.n_tet;
            out["n_temp"] = res.n_temp;
            out["stm_commits"] = res.stm_commits;
            out["total_single_flips"] = res.total_single_flips;
            out["total_bkl_jumps"] = res.total_bkl_jumps;
            out["total_loop_attempts"] = res.total_loop_attempts;
            out["total_loop_accepts"] = res.total_loop_accepts;
            out["elapsed_s"] = res.elapsed_s;
            out["energy_per_spin_K"] = res.energy_per_spin_K;
            out["energy_err_K"] = res.energy_err_K;
            out["specific_heat_per_spin_kB"] = res.specific_heat_per_spin_kB;
            out["specific_heat_err_kB"] = res.specific_heat_err_kB;
            out["ice_rule_fraction"] = res.ice_rule_fraction;
            out["single_monopole_density"] = res.single_monopole_density;
            out["double_monopole_density"] = res.double_monopole_density;
            out["magnetization_vec_per_spin"] = res.magnetization_vec_per_spin;
            out["mag_parallel_err"] = res.mag_parallel_err;
            out["swap_accept_rate"] = res.swap_accept_rate;
            out["spin_corr_low_T"] = (res.spin_corr_low_T.size() > 0) ? py::cast(res.spin_corr_low_T) : py::none();
            out["final_low_T_sigma"] = final_sig;
            out["backend"] = use_stm_wavefront ? "cpp20_kamestm_causal_wavefront_spin_ice_cmc"
                                               : "cpp20_synchronous_spin_ice_cmc";
            return out;
        },
        py::arg("m_mat_K"),
        py::arg("h_zeeman_K"),
        py::arg("easy_axes"),
        py::arg("tet_spins"),
        py::arg("spin_tets"),
        py::arg("temperatures_K"),
        py::arg("n_therm") = 400,
        py::arg("n_meas") = 1200,
        py::arg("chunk_sweeps") = 10,
        py::arg("loop_moves_per_sweep") = 4,
        py::arg("enable_loop_updates") = true,
        py::arg("enable_bkl_low_t") = true,
        py::arg("use_stm_wavefront") = true,
        py::arg("record_low_t_corr") = true,
        py::arg("master_seed") = 42ULL
    );

    m.def(
        "run_spin_ice_cmc_kernel",
        [](int lx,
           int ly,
           int lz,
           const Eigen::VectorXd& kernel_q_dc_p_K,
           double e_const_K,
           const Eigen::VectorXd& h_zeeman_K,
           const Eigen::MatrixXd& easy_axes,
           const Eigen::Vector3d& field_hat,
           bool has_field_dir,
           const std::vector<std::array<int, 4>>& tet_spins,
           const std::vector<std::array<int, 2>>& spin_tets,
           const Eigen::VectorXd& temperatures_K,
           int n_therm,
           int n_meas,
           int chunk_sweeps,
           int loop_moves_per_sweep,
           bool enable_loop_updates,
           bool enable_bkl_low_t,
           bool use_stm_wavefront,
           bool record_low_t_corr,
           bool dense_low_t_corr,
           int max_corr_snapshots,
           int snapshot_stride,
           int max_snapshots_per_T,
           const std::vector<int8_t>& initial_sigmas_flat,
           uint64_t master_seed) {
            equipoise::SpinIceCmcResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::run_spin_ice_cmc_kernel_cpp(
                    lx,
                    ly,
                    lz,
                    kernel_q_dc_p_K,
                    e_const_K,
                    h_zeeman_K,
                    easy_axes,
                    field_hat,
                    has_field_dir,
                    tet_spins,
                    spin_tets,
                    temperatures_K,
                    n_therm,
                    n_meas,
                    chunk_sweeps,
                    loop_moves_per_sweep,
                    enable_loop_updates,
                    enable_bkl_low_t,
                    use_stm_wavefront,
                    record_low_t_corr,
                    dense_low_t_corr,
                    max_corr_snapshots,
                    snapshot_stride,
                    max_snapshots_per_T,
                    initial_sigmas_flat,
                    master_seed
                );
            }
            std::vector<int> final_sig(res.final_low_T_sigma.begin(), res.final_low_T_sigma.end());
            py::dict out;
            out["n_spins"] = res.n_spins;
            out["n_tet"] = res.n_tet;
            out["n_temp"] = res.n_temp;
            out["stm_commits"] = res.stm_commits;
            out["total_single_flips"] = res.total_single_flips;
            out["total_bkl_jumps"] = res.total_bkl_jumps;
            out["total_loop_attempts"] = res.total_loop_attempts;
            out["total_loop_accepts"] = res.total_loop_accepts;
            out["elapsed_s"] = res.elapsed_s;
            out["energy_per_spin_K"] = res.energy_per_spin_K;
            out["energy_err_K"] = res.energy_err_K;
            out["specific_heat_per_spin_kB"] = res.specific_heat_per_spin_kB;
            out["specific_heat_err_kB"] = res.specific_heat_err_kB;
            out["ice_rule_fraction"] = res.ice_rule_fraction;
            out["single_monopole_density"] = res.single_monopole_density;
            out["double_monopole_density"] = res.double_monopole_density;
            out["magnetization_vec_per_spin"] = res.magnetization_vec_per_spin;
            out["mag_parallel_err"] = res.mag_parallel_err;
            out["sublattice_magnetization_per_spin"] = res.sublattice_mag_per_spin;
            py::array_t<double> chi_arr({res.n_temp, 3, 3});
            if (res.chi_spin_tensor_flat.size() == 9 * res.n_temp) {
                std::memcpy(chi_arr.mutable_data(), res.chi_spin_tensor_flat.data(),
                            static_cast<size_t>(9 * res.n_temp) * sizeof(double));
            }
            out["chi_spin_tensor_per_K"] = chi_arr;
            out["chi_iso_per_K"] = res.chi_iso_per_K;
            out["chi_iso_err_per_K"] = res.chi_iso_err_per_K;
            out["chi_parallel_per_K"] = res.chi_parallel_per_K;
            out["chi_parallel_err_per_K"] = res.chi_parallel_err_per_K;
            out["swap_accept_rate"] = res.swap_accept_rate;

            if (res.spin_corr_low_T.size() > 0) {
                out["spin_corr_low_T"] = py::cast(res.spin_corr_low_T);
                out["low_t_corr_sigmas"] = py::none();
            } else if (res.n_low_t_corr_snaps > 0) {
                py::array_t<int8_t> corr_snaps({res.n_low_t_corr_snaps, res.n_spins});
                std::memcpy(corr_snaps.mutable_data(), res.low_t_corr_sigmas_flat.data(),
                            res.low_t_corr_sigmas_flat.size());
                out["spin_corr_low_T"] = corr_snaps;
                out["low_t_corr_sigmas"] = corr_snaps;
            } else {
                out["spin_corr_low_T"] = py::none();
                out["low_t_corr_sigmas"] = py::none();
            }

            if (snapshot_stride > 0 && max_snapshots_per_T > 0) {
                py::list snaps_outer;
                for (int k = 0; k < res.n_temp; ++k) {
                    py::list snaps_k;
                    const int ns_k = res.n_sampled_snaps_per_T[static_cast<size_t>(k)];
                    const auto& buf_k = res.sampled_sigmas_flat_per_T[static_cast<size_t>(k)];
                    for (int m = 0; m < ns_k; ++m) {
                        py::array_t<int8_t> arr_m(res.n_spins);
                        std::memcpy(arr_m.mutable_data(),
                                    buf_k.data() + static_cast<size_t>(m) * static_cast<size_t>(res.n_spins),
                                    static_cast<size_t>(res.n_spins));
                        snaps_k.append(std::move(arr_m));
                    }
                    snaps_outer.append(std::move(snaps_k));
                }
                out["sampled_sigmas_per_T"] = snaps_outer;
            } else {
                out["sampled_sigmas_per_T"] = py::none();
            }

            py::array_t<int8_t> final_all({res.n_temp, res.n_spins});
            if (res.final_sigmas_all_T_flat.size() == static_cast<size_t>(res.n_temp) * static_cast<size_t>(res.n_spins)) {
                std::memcpy(final_all.mutable_data(), res.final_sigmas_all_T_flat.data(),
                            res.final_sigmas_all_T_flat.size());
            }
            out["final_sigmas_all_T"] = final_all;
            out["final_low_T_sigma"] = final_sig;
            out["backend"] = use_stm_wavefront ? "cpp20_kamestm_causal_wavefront_spin_ice_cmc"
                                               : "cpp20_synchronous_spin_ice_cmc";
            return out;
        },
        py::arg("lx"),
        py::arg("ly"),
        py::arg("lz"),
        py::arg("kernel_q_dc_p_K"),
        py::arg("e_const_K") = 0.0,
        py::arg("h_zeeman_K"),
        py::arg("easy_axes"),
        py::arg("field_hat"),
        py::arg("has_field_dir") = false,
        py::arg("tet_spins"),
        py::arg("spin_tets"),
        py::arg("temperatures_K"),
        py::arg("n_therm") = 400,
        py::arg("n_meas") = 1200,
        py::arg("chunk_sweeps") = 10,
        py::arg("loop_moves_per_sweep") = 4,
        py::arg("enable_loop_updates") = true,
        py::arg("enable_bkl_low_t") = true,
        py::arg("use_stm_wavefront") = true,
        py::arg("record_low_t_corr") = true,
        py::arg("dense_low_t_corr") = true,
        py::arg("max_corr_snapshots") = 128,
        py::arg("snapshot_stride") = 0,
        py::arg("max_snapshots_per_T") = 64,
        py::arg("initial_sigmas_flat") = std::vector<int8_t>{},
        py::arg("master_seed") = 42ULL
    );

    // -----------------------------------------------------------------------
    // 15. Multi-Orbital 2D/3D Self-Consistent FLEX, Dynamic Gap & kamestm Scan
    // -----------------------------------------------------------------------
    auto copy_py_c128_flat = [](const py::handle& h, std::size_t expected, const char* label) {
        py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(h);
        if (static_cast<std::size_t>(arr.size()) != expected) {
            throw std::invalid_argument(
                std::string(label) + " size mismatch: got " + std::to_string(arr.size()) +
                ", expected " + std::to_string(expected)
            );
        }
        std::vector<std::complex<double>> out(expected);
        if (expected > 0) {
            std::memcpy(out.data(), arr.data(), expected * sizeof(std::complex<double>));
        }
        return out;
    };

    auto parse_flex_model_py = [&](std::tuple<int, int, int> nk_tup,
                                   int num_orb,
                                   int n_freq,
                                   double kT,
                                   double density,
                                   const std::vector<int>& pair_first,
                                   const std::vector<int>& pair_second,
                                   const py::handle& h_k_py,
                                   const py::handle& u_spin_local_py,
                                   const py::handle& u_charge_local_py,
                                   const py::handle& u_bare_local_py,
                                   const py::object& u_spin_q_py,
                                   const py::object& u_charge_q_py) {
        equipoise::FlexModelInputCpp mod;
        mod.n1 = std::get<0>(nk_tup);
        mod.n2 = std::get<1>(nk_tup);
        mod.n3 = std::get<2>(nk_tup);
        if (mod.n1 < 1 || mod.n2 < 1 || mod.n3 < 1) {
            throw std::invalid_argument("nk dimensions must be >= 1");
        }
        mod.num_orb = num_orb;
        mod.num_pairs = static_cast<int>(pair_first.size());
        if (mod.num_orb < 1 || mod.num_pairs < 1 || pair_second.size() != pair_first.size()) {
            throw std::invalid_argument("invalid num_orb or pair_first/pair_second in FlexModelInputCpp");
        }
        mod.n_freq = n_freq;
        mod.kT = kT;
        mod.density = density;
        mod.pair_first = pair_first;
        mod.pair_second = pair_second;

        const std::size_t nk_tot = static_cast<std::size_t>(mod.nk_total());
        const std::size_t mm = static_cast<std::size_t>(mod.num_orb * mod.num_orb);
        const std::size_t pp = static_cast<std::size_t>(mod.num_pairs * mod.num_pairs);

        mod.h_k = copy_py_c128_flat(h_k_py, nk_tot * mm, "h_k");
        mod.u_spin_local = copy_py_c128_flat(u_spin_local_py, pp, "u_spin_local");
        mod.u_charge_local = copy_py_c128_flat(u_charge_local_py, pp, "u_charge_local");
        mod.u_bare_local = copy_py_c128_flat(u_bare_local_py, pp, "u_bare_local");
        if (!u_spin_q_py.is_none() && !u_charge_q_py.is_none()) {
            mod.u_is_q_dependent = true;
            mod.u_spin_q = copy_py_c128_flat(u_spin_q_py, nk_tot * pp, "u_spin_q");
            mod.u_charge_q = copy_py_c128_flat(u_charge_q_py, nk_tot * pp, "u_charge_q");
        }
        return mod;
    };

    m.def(
        "run_flex_cpp",
        [=](std::tuple<int, int, int> nk_tup,
            int num_orb,
            int n_freq,
            double kT,
            double density,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            const py::handle& h_k_py,
            const py::handle& u_spin_local_py,
            const py::handle& u_charge_local_py,
            const py::handle& u_bare_local_py,
            const py::object& u_spin_q_py,
            const py::object& u_charge_q_py,
            double mixing,
            double tol,
            int max_iter,
            const std::vector<double>& ramp,
            int max_ramp_splits,
            int diis_history,
            bool return_full_x0,
            const py::object& initial_sigma_py,
            double initial_mu,
            const std::string& hf_mode,
            bool dynamic,
            double hf_mixing,
            double hf_tol,
            int hf_max_iter,
            const py::object& initial_sigma_static_py) -> py::dict {
            auto mod = parse_flex_model_py(
                nk_tup, num_orb, n_freq, kT, density, pair_first, pair_second,
                h_k_py, u_spin_local_py, u_charge_local_py, u_bare_local_py, u_spin_q_py, u_charge_q_py
            );
            const std::size_t nk_tot = static_cast<std::size_t>(mod.nk_total());
            const std::size_t mm = static_cast<std::size_t>(mod.num_orb * mod.num_orb);
            const std::size_t pp = static_cast<std::size_t>(mod.num_pairs * mod.num_pairs);
            const std::size_t sig_elems = static_cast<std::size_t>(2 * mod.n_freq) * nk_tot * mm;

            std::vector<std::complex<double>> init_sig_vec;
            std::vector<std::complex<double>> init_hf_vec;
            equipoise::FlexRunOptionsCpp opts;
            opts.mixing = mixing;
            opts.tol = tol;
            opts.max_iter = max_iter;
            opts.ramp = ramp;
            opts.max_ramp_splits = max_ramp_splits;
            opts.diis_history = diis_history;
            opts.return_full_x0 = return_full_x0;
            opts.hf_mode = hf_mode;
            opts.dynamic = dynamic;
            opts.hf_mixing = hf_mixing;
            opts.hf_tol = hf_tol;
            opts.hf_max_iter = hf_max_iter;
            if (!initial_sigma_py.is_none()) {
                init_sig_vec = copy_py_c128_flat(initial_sigma_py, sig_elems, "initial_sigma");
                opts.has_initial_sigma = true;
                opts.initial_mu = initial_mu;
                opts.initial_sigma_ptr = init_sig_vec.data();
            }
            if (!initial_sigma_static_py.is_none()) {
                init_hf_vec = copy_py_c128_flat(initial_sigma_static_py, mm, "initial_sigma_static");
                opts.has_initial_sigma_static = true;
                opts.initial_mu = initial_mu;
                opts.initial_sigma_static_ptr = init_hf_vec.data();
            }

            equipoise::FlexRunResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::run_flex_cpp(mod, opts);
            }

            py::dict out;
            out["refusal_reason"] = res.refusal_reason;
            if (!res.refusal_reason.empty()) {
                out["failed_fraction"] = res.failed_fraction;
                out["last_converged_fraction"] = res.last_converged_fraction;
                out["n_splits"] = res.n_splits;
                out["alpha_spin"] = res.alpha_spin;
                out["alpha_charge"] = res.alpha_charge;
                out["elapsed_s"] = res.elapsed_s;
                return out;
            }

            py::array_t<std::complex<double>> sig_arr({
                static_cast<py::ssize_t>(2 * mod.n_freq),
                static_cast<py::ssize_t>(nk_tot),
                static_cast<py::ssize_t>(mod.num_orb),
                static_cast<py::ssize_t>(mod.num_orb),
            });
            py::array_t<std::complex<double>> grn_arr({
                static_cast<py::ssize_t>(2 * mod.n_freq),
                static_cast<py::ssize_t>(nk_tot),
                static_cast<py::ssize_t>(mod.num_orb),
                static_cast<py::ssize_t>(mod.num_orb),
            });
            py::array_t<std::complex<double>> jmp_arr({
                static_cast<py::ssize_t>(nk_tot),
                static_cast<py::ssize_t>(mod.num_pairs),
                static_cast<py::ssize_t>(mod.num_pairs),
            });
            std::memcpy(sig_arr.mutable_data(), res.sigma.data(), sig_elems * sizeof(std::complex<double>));
            std::memcpy(grn_arr.mutable_data(), res.green.data(), sig_elems * sizeof(std::complex<double>));
            std::memcpy(jmp_arr.mutable_data(), res.x0_jump.data(), nk_tot * pp * sizeof(std::complex<double>));

            if (return_full_x0) {
                const std::size_t x0_elems = static_cast<std::size_t>(2 * mod.n_freq) * nk_tot * pp;
                py::array_t<std::complex<double>> x0_arr({
                    static_cast<py::ssize_t>(2 * mod.n_freq),
                    static_cast<py::ssize_t>(nk_tot),
                    static_cast<py::ssize_t>(mod.num_pairs),
                    static_cast<py::ssize_t>(mod.num_pairs),
                });
                std::memcpy(x0_arr.mutable_data(), res.x0.data(), x0_elems * sizeof(std::complex<double>));
                out["x0"] = std::move(x0_arr);
            } else {
                out["x0"] = py::none();
            }

            py::list hist_py;
            for (const auto& h : res.history) {
                py::dict hd;
                hd["fraction"] = h.fraction;
                hd["iteration"] = h.iteration;
                hd["residual"] = h.residual;
                hd["alpha_spin"] = h.alpha_spin;
                hd["alpha_charge"] = h.alpha_charge;
                hd["mu"] = h.mu;
                if (hf_mode != "none") {
                    hd["hf_change"] = h.hf_change;
                }
                hist_py.append(std::move(hd));
            }

            if (hf_mode != "none" && res.sigma_static.size() == mm) {
                auto make_mm_arr = [&](const equipoise::flex_detail::KameComplexBuf& buf) {
                    py::array_t<std::complex<double>> a({
                        static_cast<py::ssize_t>(mod.num_orb),
                        static_cast<py::ssize_t>(mod.num_orb),
                    });
                    std::memcpy(a.mutable_data(), buf.data(), mm * sizeof(std::complex<double>));
                    return a;
                };
                py::array_t<std::complex<double>> hke_arr({
                    static_cast<py::ssize_t>(nk_tot),
                    static_cast<py::ssize_t>(mod.num_orb),
                    static_cast<py::ssize_t>(mod.num_orb),
                });
                std::memcpy(hke_arr.mutable_data(), res.h_k_effective.data(), nk_tot * mm * sizeof(std::complex<double>));
                out["sigma_static"] = make_mm_arr(res.sigma_static);
                out["density_matrix"] = make_mm_arr(res.density_matrix);
                out["reference_density_matrix"] = make_mm_arr(res.reference_density_matrix);
                out["noninteracting_density_matrix"] = make_mm_arr(res.noninteracting_density_matrix);
                out["h_k_effective"] = std::move(hke_arr);
            }

            out["mu"] = res.mu;
            out["mu_noninteracting"] = res.mu_noninteracting;
            out["alpha_spin"] = res.alpha_spin;
            out["alpha_charge"] = res.alpha_charge;
            out["alpha_spin_bare"] = res.alpha_spin_bare;
            out["orbital_occupations_per_spin"] = res.orbital_occupations_per_spin;
            out["converged"] = res.converged;
            out["iterations"] = res.iterations;
            out["warm_started"] = res.warm_started;
            out["interaction_fraction"] = res.interaction_fraction;
            out["history"] = std::move(hist_py);
            out["sigma"] = std::move(sig_arr);
            out["green"] = std::move(grn_arr);
            out["x0_jump"] = std::move(jmp_arr);
            out["elapsed_s"] = res.elapsed_s;
            out["backend"] = "cpp20_kamestm";
            return out;
        },
        py::arg("nk"),
        py::arg("num_orb"),
        py::arg("n_freq"),
        py::arg("kT"),
        py::arg("density"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("h_k"),
        py::arg("u_spin_local"),
        py::arg("u_charge_local"),
        py::arg("u_bare_local"),
        py::arg("u_spin_q") = py::none(),
        py::arg("u_charge_q") = py::none(),
        py::arg("mixing") = 0.5,
        py::arg("tol") = 1.0e-6,
        py::arg("max_iter") = 200,
        py::arg("ramp") = std::vector<double>{0.5, 1.0},
        py::arg("max_ramp_splits") = 40,
        py::arg("diis_history") = 0,
        py::arg("return_full_x0") = true,
        py::arg("initial_sigma") = py::none(),
        py::arg("initial_mu") = 0.0,
        py::arg("hf_mode") = "none",
        py::arg("dynamic") = true,
        py::arg("hf_mixing") = 0.5,
        py::arg("hf_tol") = 1.0e-5,
        py::arg("hf_max_iter") = 60,
        py::arg("initial_sigma_static") = py::none()
    );

    m.def(
        "solve_flex_gap_cpp",
        [=](std::tuple<int, int, int> nk_tup,
            int num_orb,
            int n_freq,
            double kT,
            double density,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            const py::handle& h_k_py,
            const py::handle& u_spin_local_py,
            const py::handle& u_charge_local_py,
            const py::handle& u_bare_local_py,
            const py::object& u_spin_q_py,
            const py::object& u_charge_q_py,
            const py::handle& green_py,
            const py::handle& x0_py,
            const py::handle& x0_jump_py,
            const std::string& channel,
            const std::string& vertex,
            int n_eig,
            int max_iter,
            double tol,
            const py::handle& x0_start_py) -> py::dict {
            auto mod = parse_flex_model_py(
                nk_tup, num_orb, n_freq, kT, density, pair_first, pair_second,
                h_k_py, u_spin_local_py, u_charge_local_py, u_bare_local_py, u_spin_q_py, u_charge_q_py
            );
            const std::size_t nk_tot = static_cast<std::size_t>(mod.nk_total());
            const std::size_t mm = static_cast<std::size_t>(mod.num_orb * mod.num_orb);
            const std::size_t pp = static_cast<std::size_t>(mod.num_pairs * mod.num_pairs);
            const std::size_t g_elems = static_cast<std::size_t>(2 * mod.n_freq) * nk_tot * mm;
            const bool is_dyn = (vertex == "dynamic");
            const std::size_t packed_elems = nk_tot * mm + (is_dyn ? g_elems : 0);

            auto green_vec = copy_py_c128_flat(green_py, g_elems, "green");
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> x0_arr = py::cast<py::array>(x0_py);
            const std::size_t x0_sz = static_cast<std::size_t>(x0_arr.size());
            const std::size_t x0_full_sz = static_cast<std::size_t>(2 * mod.n_freq) * nk_tot * pp;
            const std::size_t x0_pos_sz = static_cast<std::size_t>(mod.n_freq + 1) * nk_tot * pp;
            if (x0_sz != x0_full_sz && x0_sz != x0_pos_sz) {
                throw std::invalid_argument("x0 size must match either 2*n_freq or n_freq+1 frequencies");
            }
            std::vector<std::complex<double>> x0_vec(x0_arr.data(), x0_arr.data() + x0_sz);
            auto jmp_vec = copy_py_c128_flat(x0_jump_py, nk_tot * pp, "x0_jump");
            auto start_vec = copy_py_c128_flat(x0_start_py, packed_elems, "x0_start");

            equipoise::FlexGapResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::solve_flex_gap_cpp(
                    mod,
                    green_vec.data(),
                    x0_vec.data(),
                    x0_sz == x0_pos_sz,
                    jmp_vec.data(),
                    channel,
                    vertex,
                    n_eig,
                    max_iter,
                    tol,
                    start_vec.data()
                );
            }

            py::array_t<std::complex<double>> dinf_arr({
                static_cast<py::ssize_t>(res.n_found),
                static_cast<py::ssize_t>(nk_tot),
                static_cast<py::ssize_t>(mod.num_orb),
                static_cast<py::ssize_t>(mod.num_orb),
            });
            std::memcpy(
                dinf_arr.mutable_data(),
                res.d_inf.data(),
                static_cast<std::size_t>(res.n_found) * nk_tot * mm * sizeof(std::complex<double>)
            );

            py::dict out;
            out["channel"] = res.channel;
            out["vertex"] = res.vertex;
            out["eigenvalues"] = res.eigenvalues;
            out["eigenvalue_imaginary_parts"] = res.eigenvalue_imaginary_parts;
            out["residuals"] = res.residuals;
            out["frequency_parity"] = res.frequency_parity;
            out["d_inf"] = std::move(dinf_arr);
            if (is_dyn) {
                py::array_t<std::complex<double>> ddyn_arr({
                    static_cast<py::ssize_t>(res.n_found),
                    static_cast<py::ssize_t>(2 * mod.n_freq),
                    static_cast<py::ssize_t>(nk_tot),
                    static_cast<py::ssize_t>(mod.num_orb),
                    static_cast<py::ssize_t>(mod.num_orb),
                });
                std::memcpy(
                    ddyn_arr.mutable_data(),
                    res.d_dyn.data(),
                    static_cast<std::size_t>(res.n_found) * g_elems * sizeof(std::complex<double>)
                );
                out["d_dyn"] = std::move(ddyn_arr);
            } else {
                out["d_dyn"] = py::none();
            }
            out["iterations"] = res.iterations;
            out["converged"] = res.converged;
            out["elapsed_s"] = res.elapsed_s;
            out["backend"] = "cpp20_kamestm";
            return out;
        },
        py::arg("nk"),
        py::arg("num_orb"),
        py::arg("n_freq"),
        py::arg("kT"),
        py::arg("density"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("h_k"),
        py::arg("u_spin_local"),
        py::arg("u_charge_local"),
        py::arg("u_bare_local"),
        py::arg("u_spin_q"),
        py::arg("u_charge_q"),
        py::arg("green"),
        py::arg("x0"),
        py::arg("x0_jump"),
        py::arg("channel") = "singlet",
        py::arg("vertex") = "dynamic",
        py::arg("n_eig") = 4,
        py::arg("max_iter") = 80,
        py::arg("tol") = 1.0e-6,
        py::arg("x0_start") = py::none()
    );

    m.def(
        "scan_flex_parameter_stm_cpp",
        [=](const std::string& param_name,
            const std::vector<double>& param_values,
            const py::sequence& point_dicts,
            double mixing,
            double tol,
            int max_iter,
            const std::vector<double>& ramp,
            int max_ramp_splits,
            int diis_history,
            int coop_rounds,
            bool solve_gap,
            const std::string& gap_channel,
            const std::string& gap_vertex,
            int gap_n_eig,
            int gap_max_iter,
            double gap_tol,
            const py::sequence& gap_starts_seq,
            int max_concurrent_points,
            const std::string& hf_mode,
            bool dynamic,
            double hf_mixing,
            double hf_tol,
            int hf_max_iter) -> py::dict {
            const std::size_t n_pts = py::len(point_dicts);
            std::vector<equipoise::FlexModelInputCpp> models;
            models.reserve(n_pts);
            for (auto item : point_dicts) {
                py::dict d = py::cast<py::dict>(item);
                models.push_back(parse_flex_model_py(
                    py::cast<std::tuple<int, int, int>>(d["nk"]),
                    py::cast<int>(d["num_orb"]),
                    py::cast<int>(d["n_freq"]),
                    py::cast<double>(d["kT"]),
                    py::cast<double>(d["density"]),
                    py::cast<std::vector<int>>(d["pair_first"]),
                    py::cast<std::vector<int>>(d["pair_second"]),
                    d["h_k"],
                    d["u_spin_local"],
                    d["u_charge_local"],
                    d["u_bare_local"],
                    d.contains("u_spin_q") ? py::cast<py::object>(d["u_spin_q"]) : py::none(),
                    d.contains("u_charge_q") ? py::cast<py::object>(d["u_charge_q"]) : py::none()
                ));
            }
            std::vector<std::vector<std::complex<double>>> gap_starts;
            if (solve_gap) {
                gap_starts.reserve(py::len(gap_starts_seq));
                for (std::size_t i = 0; i < py::len(gap_starts_seq); ++i) {
                    const auto& mod = models[i];
                    const std::size_t nk_tot = static_cast<std::size_t>(mod.nk_total());
                    const std::size_t mm = static_cast<std::size_t>(mod.num_orb * mod.num_orb);
                    const std::size_t packed =
                        nk_tot * mm + ((gap_vertex == "dynamic") ? (static_cast<std::size_t>(2 * mod.n_freq) * nk_tot * mm) : 0);
                    gap_starts.push_back(copy_py_c128_flat(gap_starts_seq[i], packed, "gap_start"));
                }
            }

            equipoise::FlexRunOptionsCpp opts;
            opts.mixing = mixing;
            opts.tol = tol;
            opts.max_iter = max_iter;
            opts.ramp = ramp;
            opts.max_ramp_splits = max_ramp_splits;
            opts.diis_history = diis_history;
            opts.return_full_x0 = false;
            opts.hf_mode = hf_mode;
            opts.dynamic = dynamic;
            opts.hf_mixing = hf_mixing;
            opts.hf_tol = hf_tol;
            opts.hf_max_iter = hf_max_iter;

            equipoise::FlexScanStmResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::scan_flex_parameter_stm_cpp(
                    param_name,
                    param_values,
                    models,
                    opts,
                    coop_rounds,
                    solve_gap,
                    gap_channel,
                    gap_vertex,
                    gap_n_eig,
                    gap_max_iter,
                    gap_tol,
                    gap_starts,
                    max_concurrent_points
                );
            }

            py::list pts_py;
            for (const auto& pt : res.points) {
                py::dict pd;
                pd["value"] = pt.param_value;
                pd["stable"] = pt.stable;
                pd["refusal_reason"] = pt.refusal_reason;
                pd["converged"] = pt.converged;
                pd["warm_started"] = pt.warm_started;
                pd["iterations"] = pt.iterations;
                pd["mu"] = pt.mu;
                pd["mu_noninteracting"] = pt.mu_noninteracting;
                pd["alpha_spin"] = pt.alpha_spin;
                pd["alpha_charge"] = pt.alpha_charge;
                pd["alpha_spin_bare"] = pt.alpha_spin_bare;
                pd["residual"] = pt.residual;
                pd["orbital_occupations_per_spin"] = pt.orbital_occupations_per_spin;
                if (hf_mode != "none") {
                    pd["hf_change"] = pt.hf_change;
                    if (pt.sigma_static.size() > 0) {
                        pd["sigma_static"] = pt.sigma_static;
                        pd["density_matrix"] = pt.density_matrix;
                    } else {
                        pd["sigma_static"] = py::none();
                        pd["density_matrix"] = py::none();
                    }
                }
                if (solve_gap && pt.gap_eigenvalues.size() > 0) {
                    pd["gap_eigenvalues"] = pt.gap_eigenvalues;
                    pd["gap_residuals"] = pt.gap_residuals;
                    pd["gap_frequency_parity"] = pt.gap_frequency_parity;
                    pd["gap_converged"] = pt.gap_converged;
                    pd["gap_iterations"] = pt.gap_iterations;
                    pd["gap_warm_started"] = pt.gap_warm_started;
                } else {
                    pd["gap_eigenvalues"] = py::none();
                    pd["gap_residuals"] = py::none();
                    pd["gap_frequency_parity"] = py::none();
                    pd["gap_converged"] = false;
                    pd["gap_iterations"] = 0;
                    pd["gap_warm_started"] = false;
                }
                pts_py.append(std::move(pd));
            }

            py::dict out;
            out["param_name"] = res.param_name;
            out["n_points"] = res.n_points;
            out["stm_commits"] = res.stm_commits;
            out["coop_improvements"] = res.coop_improvements;
            out["elapsed_s"] = res.elapsed_s;
            out["backend"] = "cpp20_kamestm";
            out["points"] = std::move(pts_py);
            return out;
        },
        py::arg("param_name"),
        py::arg("param_values"),
        py::arg("point_dicts"),
        py::arg("mixing") = 0.5,
        py::arg("tol") = 1.0e-6,
        py::arg("max_iter") = 200,
        py::arg("ramp") = std::vector<double>{0.5, 1.0},
        py::arg("max_ramp_splits") = 40,
        py::arg("diis_history") = 5,
        py::arg("coop_rounds") = 2,
        py::arg("solve_gap") = false,
        py::arg("gap_channel") = "singlet",
        py::arg("gap_vertex") = "dynamic",
        py::arg("gap_n_eig") = 4,
        py::arg("gap_max_iter") = 60,
        py::arg("gap_tol") = 1.0e-6,
        py::arg("gap_starts") = py::list(),
        py::arg("max_concurrent_points") = 24,
        py::arg("hf_mode") = "none",
        py::arg("dynamic") = true,
        py::arg("hf_mixing") = 0.5,
        py::arg("hf_tol") = 1.0e-5,
        py::arg("hf_max_iter") = 60
    );

    m.def("set_max_threads", &equipoise::set_max_worker_threads, py::arg("n"),
          "Sets maximum C++ worker threads (0 restores EQUIPOISE_NUM_THREADS / OMP_NUM_THREADS / hardware_concurrency).");
    m.def("get_effective_threads", &equipoise::effective_worker_threads,
          "Returns active C++ worker thread cap.");
    m.def("set_mpo_dense_fill_threshold", &equipoise::set_mpo_dense_fill_threshold, py::arg("threshold"),
          "Sets the MPO fill fraction (nonzeros / (wl*d*d*wr)) from which purification contracts a site with "
          "GEMMs instead of per-entry loops; read when the MPO is set up (default 0.2, > 1 never, 0 always).");
    m.def("get_mpo_dense_fill_threshold", &equipoise::mpo_dense_fill_threshold,
          "Returns the MPO fill fraction from which purification uses GEMMs instead of per-entry loops.");
    m.add_object(
        "_persistent_pool_cleanup",
        py::capsule(reinterpret_cast<void*>(0x1), [](void*) {
            equipoise::shutdown_persistent_worker_pool();
        })
    );

    // 18. General Spin Graph (`GenericSpinGraphCampsCpp`) & Fermion Graph (`FermionGraphCampsCpp`)
    auto parse_bitpacked_pauli_py = [](int num_qubits, const py::object& x_obj, const py::object& z_obj,
                                       const py::object& s_obj, const py::object& w_obj) -> equipoise::BitPackedPauliSumCpp {
        if (x_obj.is_none() || w_obj.is_none()) {
            return equipoise::BitPackedPauliSumCpp(num_qubits);
        }
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> x_arr = py::cast<py::array>(x_obj);
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> z_arr = py::cast<py::array>(z_obj);
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> s_arr = py::cast<py::array>(s_obj);
        py::array_t<double, py::array::c_style | py::array::forcecast> w_arr = py::cast<py::array>(w_obj);
        const int m_terms = static_cast<int>(w_arr.size());
        if (m_terms == 0) {
            return equipoise::BitPackedPauliSumCpp(num_qubits);
        }
        if (x_arr.ndim() != 2 || z_arr.ndim() != 2 || x_arr.shape(0) != m_terms || x_arr.shape(1) != num_qubits
            || z_arr.shape(0) != m_terms || z_arr.shape(1) != num_qubits || s_arr.size() != m_terms) {
            throw std::invalid_argument("Pauli table arrays (x_bits, z_bits, signs, weights) have mismatched shapes");
        }
        return equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
            num_qubits, x_arr.data(), z_arr.data(), s_arr.data(), w_arr.data(), m_terms
        );
    };

    auto generic_spin_obs_to_py_dict = [](const equipoise::GenericSpinGraphObservablesCpp& r, int chi_max_arg) -> py::dict {
        py::dict d;
        d["num_qubits"] = r.num_qubits;
        d["energy"] = r.energy;
        d["energy_per_spin"] = r.energy_per_spin;
        d["energy_variance"] = std::isnan(r.energy_variance) ? py::object(py::none()) : py::cast(r.energy_variance);
        d["magic_m2"] = r.magic_m2;
        d["local_spins"] = r.local_spins;
        d["mx"] = r.magnetization(0);
        d["my"] = r.magnetization(1);
        d["mz"] = r.magnetization(2);
        d["magnetization_m_over_msat"] = r.magnetization_m_over_msat;
        if (r.local_spins.rows() == r.num_qubits && r.local_spins.cols() == 3) {
            Eigen::VectorXd lsz = r.local_spins.col(2);
            d["local_sz"] = lsz;
        }
        if (r.has_spin_corr) {
            d["spin_corr"] = r.spin_corr;
        }
        d["plaquette_fluxes"] = r.plaquette_fluxes;
        d["mean_flux"] = r.mean_flux;
        d["sweep_energies"] = r.sweep_energies;
        d["bond_entropies"] = r.bond_entropies;
        d["half_cut_entropy"] = r.half_cut_entropy;
        d["mps_max_entropy"] = r.max_entropy;
        d["num_clifford_gates"] = r.num_clifford_gates;
        d["disentangle_moves"] = r.disentangle_moves;
        d["max_bond_dim_used"] = r.max_bond_dim_used;
        d["dual_frame_selected"] = r.dual_frame_selected;
        d["effective_pauli_terms"] = r.effective_pauli_terms;
        d["effective_mean_pauli_weight"] = r.effective_mean_pauli_weight;
        d["effective_max_pauli_weight"] = r.effective_max_pauli_weight;
        d["effective_mean_pauli_span"] = r.effective_mean_pauli_span;
        d["effective_max_pauli_span"] = r.effective_max_pauli_span;
        d["chi_max"] = chi_max_arg;
        d["elapsed_s"] = r.elapsed_s;
        return d;
    };

    py::class_<equipoise::GenericSpinGraphCampsCpp, std::shared_ptr<equipoise::GenericSpinGraphCampsCpp>>(
        m, "GenericSpinGraphCampsCpp"
    )
        .def(
            py::init([parse_bitpacked_pauli_py](
                         int num_qubits,
                         const py::object& h_x,
                         const py::object& h_z,
                         const py::object& h_s,
                         const py::object& h_w,
                         double const_shift,
                         const py::object& p_x,
                         const py::object& p_z,
                         const py::object& p_s,
                         const py::object& p_w) {
                auto h_tab = parse_bitpacked_pauli_py(num_qubits, h_x, h_z, h_s, h_w);
                auto p_tab = parse_bitpacked_pauli_py(num_qubits, p_x, p_z, p_s, p_w);
                return equipoise::kame_make_shared<equipoise::GenericSpinGraphCampsCpp>(
                    num_qubits, std::move(h_tab), const_shift, std::move(p_tab)
                );
            }),
            py::arg("num_qubits"),
            py::arg("h_x_bits"),
            py::arg("h_z_bits"),
            py::arg("h_signs"),
            py::arg("h_weights"),
            py::arg("const_shift") = 0.0,
            py::arg("p_x_bits") = py::none(),
            py::arg("p_z_bits") = py::none(),
            py::arg("p_signs") = py::none(),
            py::arg("p_weights") = py::none()
        )
        .def_static(
            "from_spin_bonds",
            [](int num_sites, const py::sequence& bonds_seq, const Eigen::Ref<const Eigen::MatrixXd>& site_fields) {
                std::vector<equipoise::SpinGraphBondInputCpp> bonds;
                bonds.reserve(py::len(bonds_seq));
                for (auto item : bonds_seq) {
                    py::sequence tup = py::cast<py::sequence>(item);
                    equipoise::SpinGraphBondInputCpp b;
                    b.u = py::cast<int>(tup[0]);
                    b.v = py::cast<int>(tup[1]);
                    b.j_mat = py::cast<Eigen::Matrix3d>(tup[2]);
                    bonds.push_back(b);
                }
                return equipoise::GenericSpinGraphCampsCpp::from_spin_bonds(num_sites, bonds, site_fields);
            },
            py::arg("num_sites"),
            py::arg("bonds"),
            py::arg("site_fields")
        )
        .def_property_readonly("P", &equipoise::GenericSpinGraphCampsCpp::P)
        .def_property_readonly("num_terms", &equipoise::GenericSpinGraphCampsCpp::num_terms)
        .def_property_readonly("num_plaquettes", &equipoise::GenericSpinGraphCampsCpp::num_plaquettes)
        .def(
            "run_camps",
            [generic_spin_obs_to_py_dict](
                const equipoise::GenericSpinGraphCampsCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                bool use_flux_init,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials,
                bool compute_variance,
                bool compute_magic,
                int magic_samples,
                bool compute_spin_corr) {
                equipoise::GenericSpinGraphObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, seed,
                        n_trials, compute_variance, compute_magic, magic_samples, compute_spin_corr
                    );
                }
                return generic_spin_obs_to_py_dict(r, chi_max);
            },
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("use_flux_init") = true,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1.0e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("compute_spin_corr") = false
        )
        .def_static(
            "scan_models_stm",
            [generic_spin_obs_to_py_dict](
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                const std::vector<std::shared_ptr<equipoise::GenericSpinGraphCampsCpp>>& models,
                int chi_max,
                int n_sweeps,
                int mode,
                bool use_flux_init,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                bool compute_magic,
                int magic_samples,
                bool compute_spin_corr,
                uint64_t seed) {
                std::vector<equipoise::GenericSpinGraphObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) =
                        equipoise::GenericSpinGraphCampsCpp::scan_models_stm(
                            param_name, values, models, chi_max, n_sweeps, mode, use_flux_init,
                            polish_sweeps, lanczos_iter, tol, n_trials, coop_rounds, compute_variance,
                            compute_magic, magic_samples, compute_spin_corr, seed
                        );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), s_half(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    s_half(i) = ri.half_cut_entropy;
                    py_res.append(generic_spin_obs_to_py_dict(ri, chi_max));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["half_cut_entropies"] = s_half;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("param_name"),
            py::arg("values"),
            py::arg("models"),
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 10,
            py::arg("mode") = 2,
            py::arg("use_flux_init") = true,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1.0e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("compute_spin_corr") = false,
            py::arg("seed") = 42ULL
        );

    auto fermion_graph_obs_to_py_dict = [](const equipoise::FermionGraphObservablesCpp& r) -> py::dict {
        py::dict d;
        d["method"] = r.method;
        d["energy"] = r.energy;
        d["energy_per_site"] = r.energy_per_site;
        d["energy_per_spin"] = r.energy_per_spin;
        d["penalized_energy"] = r.penalized_energy;
        d["energy_variance"] = std::isnan(r.energy_variance) ? py::object(py::none()) : py::cast(r.energy_variance);
        d["gap"] = std::isnan(r.gap) ? py::object(py::none()) : py::cast(r.gap);
        d["spin_gap"] = std::isnan(r.spin_gap) ? py::object(py::none()) : py::cast(r.spin_gap);
        d["mott_charge_gap"] = std::isnan(r.mott_charge_gap) ? py::object(py::none()) : py::cast(r.mott_charge_gap);
        if (!std::isnan(r.magic_m2)) {
            d["magic_m2"] = r.magic_m2;
        }
        d["fermion_parity"] = r.fermion_parity;
        d["particle_number_variance"] = r.particle_number_variance;
        d["n_elec_expectation"] = r.n_elec_expectation;
        if (r.spinful && !std::isnan(r.total_spin_s2)) {
            d["total_spin_s2"] = r.total_spin_s2;
        }
        if (r.spinful) {
            d["double_occupancy_mean"] = r.double_occupancy_mean;
            d["orbital_spin_z"] = r.orbital_spin_z;
            d["orbital_double_occupancies"] = r.orbital_double_occupancies;
        }
        d["orbital_occupancies"] = r.orbital_occupancies;
        if (r.natural_orbital_occupancies.size() > 0) {
            d["natural_orbital_occupancies"] = r.natural_orbital_occupancies;
        }
        if (r.has_pair_and_spin_corr) {
            d["spin_corr_matrix"] = r.spin_corr_matrix;
            d["pair_onsite_swave_conn_matrix"] = r.pair_onsite_swave_conn_matrix;
            d["pair_onsite_swave_nonlocal_sum"] = r.pair_onsite_swave_nonlocal_sum;
        }
        if (r.method != "ed") {
            d["half_cut_entropy"] = r.half_cut_entropy;
            d["max_bond_entropy"] = r.max_bond_entropy;
            d["bond_entropies"] = r.bond_entropies;
            d["sweep_energies"] = r.sweep_energies;
            d["max_bond_dim_used"] = r.max_bond_dim_used;
            d["num_clifford_gates"] = r.num_clifford_gates;
            d["disentangle_moves"] = r.disentangle_moves;
            d["clifford_coset_space"] = r.clifford_coset_space;
        } else {
            d["lanczos_iterations"] = r.lanczos_iterations;
        }
        d["sector_dimension"] = r.sector_dimension;
        d["elapsed_s"] = r.elapsed_s;
        return d;
    };

    py::class_<equipoise::FermionGraphCampsCpp, std::shared_ptr<equipoise::FermionGraphCampsCpp>>(
        m, "FermionGraphCampsCpp"
    )
        .def(
            py::init([](int n_orbitals,
                        bool spinful,
                        const py::sequence& hop_seq,
                        const std::vector<double>& u_onsite,
                        const std::vector<double>& onsite_potentials,
                        const py::sequence& dens_seq,
                        const py::sequence& exch_seq,
                        const py::sequence& pair_seq,
                        double hz,
                        int n_up,
                        int n_down,
                        int n_elec,
                        const std::vector<int>& orig_to_mps) {
                std::vector<equipoise::FermionGraphHopBondCpp> hops;
                hops.reserve(py::len(hop_seq));
                for (auto item : hop_seq) {
                    py::sequence tup = py::cast<py::sequence>(item);
                    equipoise::FermionGraphHopBondCpp hb;
                    hb.u = py::cast<int>(tup[0]);
                    hb.v = py::cast<int>(tup[1]);
                    hb.t_up = py::cast<std::complex<double>>(tup[2]);
                    hb.t_down = (py::len(tup) >= 4) ? py::cast<std::complex<double>>(tup[3]) : hb.t_up;
                    hops.push_back(hb);
                }
                auto parse_scalar_bonds = [](const py::sequence& seq) {
                    std::vector<equipoise::FermionGraphScalarBondCpp> out;
                    out.reserve(py::len(seq));
                    for (auto item : seq) {
                        py::sequence tup = py::cast<py::sequence>(item);
                        out.push_back({py::cast<int>(tup[0]), py::cast<int>(tup[1]), py::cast<double>(tup[2])});
                    }
                    return out;
                };
                return equipoise::kame_make_shared<equipoise::FermionGraphCampsCpp>(
                    n_orbitals,
                    spinful,
                    std::move(hops),
                    u_onsite,
                    onsite_potentials,
                    parse_scalar_bonds(dens_seq),
                    parse_scalar_bonds(exch_seq),
                    parse_scalar_bonds(pair_seq),
                    hz,
                    n_up,
                    n_down,
                    n_elec,
                    orig_to_mps
                );
            }),
            py::arg("n_orbitals"),
            py::arg("spinful") = true,
            py::arg("hop_bonds"),
            py::arg("u_onsite"),
            py::arg("onsite_potentials"),
            py::arg("density_bonds") = py::list(),
            py::arg("exchange_bonds") = py::list(),
            py::arg("pair_hopping_bonds") = py::list(),
            py::arg("hz") = 0.0,
            py::arg("n_up") = 1,
            py::arg("n_down") = 1,
            py::arg("n_elec") = 2,
            py::arg("orig_to_mps") = std::vector<int>{}
        )
        .def_property_readonly("n_orbitals", &equipoise::FermionGraphCampsCpp::n_orbitals)
        .def_property_readonly("spinful", &equipoise::FermionGraphCampsCpp::spinful)
        .def_property_readonly("P", &equipoise::FermionGraphCampsCpp::P)
        .def_property_readonly("sector_dimension", &equipoise::FermionGraphCampsCpp::sector_dimension)
        .def_property_readonly("is_real_hamiltonian", &equipoise::FermionGraphCampsCpp::is_real_hamiltonian)
        .def(
            "exact_sector_ed",
            [fermion_graph_obs_to_py_dict](
                const equipoise::FermionGraphCampsCpp& self,
                bool compute_gap,
                bool compute_charge_gap,
                bool compute_pair_corr,
                int max_iter,
                double tol,
                uint64_t seed) {
                equipoise::FermionGraphObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.exact_sector_ed(compute_gap, compute_charge_gap, compute_pair_corr, max_iter, tol, seed);
                }
                return fermion_graph_obs_to_py_dict(r);
            },
            py::arg("compute_gap") = true,
            py::arg("compute_charge_gap") = false,
            py::arg("compute_pair_corr") = true,
            py::arg("max_iter") = 200,
            py::arg("tol") = 1.0e-12,
            py::arg("seed") = 42ULL
        )
        .def(
            "run_camps",
            [fermion_graph_obs_to_py_dict](
                const equipoise::FermionGraphCampsCpp& self,
                int chi_max,
                int n_sweeps,
                int mode,
                double penalty_weight,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                uint64_t seed,
                int n_trials,
                bool compute_variance,
                bool compute_magic,
                int magic_samples,
                bool compute_pair_corr) {
                equipoise::FermionGraphObservablesCpp r;
                {
                    py::gil_scoped_release release;
                    r = self.run_camps(
                        chi_max, n_sweeps, mode, penalty_weight, polish_sweeps, lanczos_iter, tol, seed,
                        n_trials, compute_variance, compute_magic, magic_samples, compute_pair_corr
                    );
                }
                return fermion_graph_obs_to_py_dict(r);
            },
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("mode") = 2,
            py::arg("penalty_weight") = -1.0,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1.0e-9,
            py::arg("seed") = 42ULL,
            py::arg("n_trials") = 2,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("compute_pair_corr") = false
        )
        .def_static(
            "scan_models_stm",
            [fermion_graph_obs_to_py_dict](
                const std::string& param_name,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                const std::vector<std::shared_ptr<equipoise::FermionGraphCampsCpp>>& models,
                int chi_max,
                int n_sweeps,
                int mode,
                double penalty_weight,
                int polish_sweeps,
                int lanczos_iter,
                double tol,
                int n_trials,
                int coop_rounds,
                bool compute_variance,
                bool compute_magic,
                int magic_samples,
                bool compute_pair_corr,
                uint64_t seed) {
                std::vector<equipoise::FermionGraphObservablesCpp> vec;
                int64_t stm_commits = 0;
                int64_t coop_improvements = 0;
                double wall_s = 0.0;
                {
                    py::gil_scoped_release release;
                    std::tie(vec, stm_commits, coop_improvements, wall_s) =
                        equipoise::FermionGraphCampsCpp::scan_models_stm(
                            param_name, values, models, chi_max, n_sweeps, mode, penalty_weight,
                            polish_sweeps, lanczos_iter, tol, n_trials, coop_rounds, compute_variance,
                            compute_magic, magic_samples, compute_pair_corr, seed
                        );
                }
                const int n_pts = static_cast<int>(vec.size());
                Eigen::VectorXd energies(n_pts), energies_ps(n_pts), s_half(n_pts);
                py::list py_res;
                for (int i = 0; i < n_pts; ++i) {
                    const auto& ri = vec[static_cast<size_t>(i)];
                    energies(i) = ri.energy;
                    energies_ps(i) = ri.energy_per_spin;
                    s_half(i) = ri.half_cut_entropy;
                    py_res.append(fermion_graph_obs_to_py_dict(ri));
                }
                py::dict out;
                out["param_name"] = param_name;
                out["values"] = Eigen::VectorXd(values);
                out["results"] = py_res;
                out["energies"] = energies;
                out["energies_per_spin"] = energies_ps;
                out["half_cut_entropies"] = s_half;
                out["stm_commits"] = stm_commits;
                out["coop_improvements"] = coop_improvements;
                out["wall_time_s"] = wall_s;
                return out;
            },
            py::arg("param_name"),
            py::arg("values"),
            py::arg("models"),
            py::arg("chi_max") = 24,
            py::arg("n_sweeps") = 8,
            py::arg("mode") = 2,
            py::arg("penalty_weight") = -1.0,
            py::arg("polish_sweeps") = 2,
            py::arg("lanczos_iter") = 24,
            py::arg("tol") = 1.0e-9,
            py::arg("n_trials") = 2,
            py::arg("coop_rounds") = 1,
            py::arg("compute_variance") = true,
            py::arg("compute_magic") = false,
            py::arg("magic_samples") = 2048,
            py::arg("compute_pair_corr") = false,
            py::arg("seed") = 42ULL
        );

    // =========================================================================
    // 1. Finite-Temperature Fermion Sector Green's Functions, Bath Fit & ED-DMFT
    // =========================================================================
    auto fermion_sector_greens_to_py_dict = [](const equipoise::FermionSectorGreensResultCpp& r, int n_sel) -> py::dict {
        py::dict d;
        const py::ssize_t n_t = static_cast<py::ssize_t>(r.temperatures_K.size());
        const py::ssize_t n_iw = static_cast<py::ssize_t>(r.matsubara_omegas_meV.cols());
        const py::ssize_t n_w = static_cast<py::ssize_t>(r.omegas_meV.size());
        const py::ssize_t n_tau = static_cast<py::ssize_t>(r.tau_rel_grid.size());
        const py::ssize_t ns = static_cast<py::ssize_t>(n_sel);

        d["method_used"] = r.method_used;
        d["is_exact"] = r.is_exact;
        d["n_orb"] = r.n_orb;
        d["active_transition_blocks"] = r.active_transition_blocks;
        d["global_ground_energy_meV"] = r.global_ground_energy_meV;
        d["bandwidth_meV"] = r.bandwidth_meV;
        d["temperatures_K"] = r.temperatures_K;
        d["matsubara_omegas_meV"] = r.matsubara_omegas_meV;
        d["omegas_meV"] = r.omegas_meV;
        d["eta_broadening_meV"] = r.eta_broadening_meV;
        d["tau_rel_grid"] = r.tau_rel_grid;

        py::array_t<std::complex<double>> g_iw({n_t, n_iw, ns, ns});
        if (!r.greens_matsubara.empty()) {
            std::memcpy(g_iw.mutable_data(), r.greens_matsubara.data(), r.greens_matsubara.size() * sizeof(std::complex<double>));
        }
        d["greens_matsubara"] = std::move(g_iw);

        py::array_t<std::complex<double>> g_ret({n_t, n_w, ns, ns});
        if (!r.greens_retarded.empty()) {
            std::memcpy(g_ret.mutable_data(), r.greens_retarded.data(), r.greens_retarded.size() * sizeof(std::complex<double>));
        }
        d["greens_retarded"] = std::move(g_ret);

        py::array_t<std::complex<double>> g_tau({n_t, n_tau, ns, ns});
        if (!r.greens_tau.empty()) {
            std::memcpy(g_tau.mutable_data(), r.greens_tau.data(), r.greens_tau.size() * sizeof(std::complex<double>));
        }
        d["greens_tau"] = std::move(g_tau);

        py::array_t<double> g_iw_err({n_t, n_iw, ns, ns});
        if (!r.greens_matsubara_err.empty()) {
            std::memcpy(g_iw_err.mutable_data(), r.greens_matsubara_err.data(), r.greens_matsubara_err.size() * sizeof(double));
        }
        d["greens_matsubara_err"] = std::move(g_iw_err);

        py::array_t<double> sp_err({n_t, n_w, ns});
        if (!r.spectral_diag_err.empty()) {
            std::memcpy(sp_err.mutable_data(), r.spectral_diag_err.data(), r.spectral_diag_err.size() * sizeof(double));
        }
        d["spectral_diag_err"] = std::move(sp_err);

        d["occupancies"] = r.occupancies;
        d["occupancies_opposite_spin"] = r.occupancies_opposite_spin;
        d["double_occupancies"] = r.double_occupancies;
        d["log_partition_function"] = r.log_partition_function;
        d["internal_energy_per_site_meV"] = r.internal_energy_per_site_meV;
        d["free_energy_per_site_meV"] = r.free_energy_per_site_meV;
        d["entropy_J_per_mol_K"] = r.entropy_J_per_mol_K;
        d["specific_heat_J_per_mol_K"] = r.specific_heat_J_per_mol_K;
        d["chi_tot_zz_emu_per_mol"] = r.chi_tot_zz_emu_per_mol;
        d["chi_orb0_local_kubo_emu_per_mol"] = r.chi_orb0_local_kubo_emu_per_mol;

        if (r.rung_s0_dot_s1.size() > 0) {
            d["rung_s0_dot_s1"] = r.rung_s0_dot_s1;
            d["rung_n_bonding"] = r.rung_n_bonding;
            d["rung_n_antibonding"] = r.rung_n_antibonding;
            d["rung_pair_weight_eq"] = r.rung_pair_weight_eq;
            d["rung_chi_pair_kubo_per_meV"] = r.rung_chi_pair_kubo_per_meV;
            d["rung_chi_spin_per_site_emu_per_mol"] = r.rung_chi_spin_per_site_emu_per_mol;
        }

        d["pole_sum_rule_max_abs_error"] = r.pole_sum_rule_max_abs_error;
        d["quadrature_sum_rule_max_abs_error"] = r.quadrature_sum_rule_max_abs_error;
        d["kms_tau_boundary_max_abs_error"] = r.kms_tau_boundary_max_abs_error;
        d["matsubara_high_freq_tail_error"] = r.matsubara_high_freq_tail_error;
        d["krylov_truncation_rel_audit"] = r.krylov_truncation_rel_audit;
        d["elapsed_s"] = r.elapsed_s;
        return d;
    };

    m.def(
        "solve_fermion_sector_greens_cpp",
        [fermion_sector_greens_to_py_dict](
            int n_orb,
            const std::vector<double>& onsite_up_meV,
            const std::vector<double>& onsite_dn_meV,
            const std::vector<double>& hubbard_u_meV,
            const py::sequence& hop_up_seq,
            const py::sequence& hop_dn_seq,
            const py::sequence& heis_seq,
            const Eigen::VectorXd& temperatures_K,
            const std::vector<int>& orbitals_sel,
            bool spin_is_up,
            const std::string& method,
            int n_matsubara,
            const Eigen::VectorXd& omegas_meV,
            double eta_broadening_meV,
            const Eigen::VectorXd& tau_rel_grid,
            bool compute_orb0_kubo_chi,
            bool compute_bilayer_rung_obs,
            int exact_max_total_dim,
            int exact_sector_dim_cutoff,
            int krylov_dim,
            int n_samples_per_sector,
            int n_deflate,
            uint64_t seed) {
            equipoise::dmft_detail::FermionClusterInputCpp cl;
            cl.n_orb = n_orb;
            cl.onsite_up_meV = onsite_up_meV;
            cl.onsite_dn_meV = onsite_dn_meV;
            cl.hubbard_u_meV = hubbard_u_meV;
            cl.hop_up.reserve(py::len(hop_up_seq));
            for (auto item : hop_up_seq) {
                py::sequence t = py::cast<py::sequence>(item);
                cl.hop_up.push_back({py::cast<int>(t[0]), py::cast<int>(t[1]), py::cast<double>(t[2])});
            }
            cl.hop_dn.reserve(py::len(hop_dn_seq));
            for (auto item : hop_dn_seq) {
                py::sequence t = py::cast<py::sequence>(item);
                cl.hop_dn.push_back({py::cast<int>(t[0]), py::cast<int>(t[1]), py::cast<double>(t[2])});
            }
            cl.heis_bonds.reserve(py::len(heis_seq));
            for (auto item : heis_seq) {
                py::sequence t = py::cast<py::sequence>(item);
                cl.heis_bonds.push_back({py::cast<int>(t[0]), py::cast<int>(t[1]), py::cast<double>(t[2])});
            }
            equipoise::FermionSectorGreensResultCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::solve_fermion_sector_greens_cpp(
                    cl, temperatures_K, orbitals_sel, spin_is_up, method, n_matsubara, omegas_meV,
                    eta_broadening_meV, tau_rel_grid, compute_orb0_kubo_chi, compute_bilayer_rung_obs,
                    exact_max_total_dim, exact_sector_dim_cutoff, krylov_dim, n_samples_per_sector,
                    n_deflate, seed
                );
            }
            return fermion_sector_greens_to_py_dict(res, static_cast<int>(orbitals_sel.size()));
        },
        py::arg("n_orb"),
        py::arg("onsite_up_meV"),
        py::arg("onsite_dn_meV"),
        py::arg("hubbard_u_meV"),
        py::arg("hop_up") = py::list(),
        py::arg("hop_dn") = py::list(),
        py::arg("heis_bonds") = py::list(),
        py::arg("temperatures_K"),
        py::arg("orbitals_sel"),
        py::arg("spin_is_up") = true,
        py::arg("method") = "exact_sector_lehmann",
        py::arg("n_matsubara") = 64,
        py::arg("omegas_meV") = Eigen::VectorXd(),
        py::arg("eta_broadening_meV") = 0.08,
        py::arg("tau_rel_grid") = Eigen::VectorXd::LinSpaced(41, 0.0, 1.0),
        py::arg("compute_orb0_kubo_chi") = false,
        py::arg("compute_bilayer_rung_obs") = false,
        py::arg("exact_max_total_dim") = 65536,
        py::arg("exact_sector_dim_cutoff") = 256,
        py::arg("krylov_dim") = 40,
        py::arg("n_samples_per_sector") = 10,
        py::arg("n_deflate") = 4,
        py::arg("seed") = 42ULL
    );

    m.def(
        "fit_star_bath_multistart_cpp",
        [](const Eigen::VectorXd& omegas_n_meV,
           const Eigen::VectorXcd& delta_target,
           int n_bath,
           double half_bandwidth_meV,
           bool enforce_ph_symmetry,
           double weight_power,
           const std::string& fit_target,
           double eps_imp_rel_meV,
           const std::optional<Eigen::VectorXd>& prev_eps,
           const std::optional<Eigen::VectorXd>& prev_v,
           int n_fit_matsubara,
           int n_multistart,
           int max_lm_iter,
           uint64_t seed) {
            equipoise::dmft_detail::BathFitResultCpp bf;
            {
                py::gil_scoped_release release;
                bf = equipoise::dmft_detail::fit_star_bath_multistart_cpp(
                    omegas_n_meV, delta_target, n_bath, half_bandwidth_meV, enforce_ph_symmetry,
                    weight_power, fit_target, eps_imp_rel_meV,
                    prev_eps ? &(*prev_eps) : nullptr,
                    prev_v ? &(*prev_v) : nullptr,
                    n_fit_matsubara, n_multistart, max_lm_iter, seed
                );
            }
            py::dict out;
            out["eps_bath"] = bf.eps_bath;
            out["v_bath"] = bf.v_bath;
            out["best_cost"] = bf.best_cost;
            out["multistart_spread"] = bf.multistart_spread;
            return out;
        },
        py::arg("omegas_n_meV"),
        py::arg("delta_target"),
        py::arg("n_bath"),
        py::arg("half_bandwidth_meV"),
        py::arg("enforce_ph_symmetry") = true,
        py::arg("weight_power") = 1.0,
        py::arg("fit_target") = "hybridization",
        py::arg("eps_imp_rel_meV") = 0.0,
        py::arg("prev_eps") = std::nullopt,
        py::arg("prev_v") = std::nullopt,
        py::arg("n_fit_matsubara") = 64,
        py::arg("n_multistart") = 8,
        py::arg("max_lm_iter") = 90,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_ed_dmft_cpp",
        [fermion_sector_greens_to_py_dict](
            double U_meV,
            double t_meV,
            double t_prime_meV,
            double mu_meV,
            double temperature_K,
            const std::string& lattice,
            int n_bath,
            int n_matsubara,
            int n_fit_matsubara,
            double weight_power,
            const std::string& fit_target,
            int enforce_ph_mode,
            const std::string& initial_guess,
            const std::optional<Eigen::VectorXd>& init_bath_eps,
            const std::optional<Eigen::VectorXd>& init_bath_v,
            double mixing,
            int max_iter,
            double tol_meV,
            double eta_broadening_meV,
            const Eigen::VectorXd& omegas_meV,
            int n_multistart,
            uint64_t seed) {
            equipoise::EdDmftRunResultCpp r;
            {
                py::gil_scoped_release release;
                r = equipoise::run_ed_dmft_cpp(
                    U_meV, t_meV, t_prime_meV, mu_meV, temperature_K, lattice, n_bath,
                    n_matsubara, n_fit_matsubara, weight_power, fit_target, enforce_ph_mode,
                    initial_guess,
                    init_bath_eps ? &(*init_bath_eps) : nullptr,
                    init_bath_v ? &(*init_bath_v) : nullptr,
                    mixing, max_iter, tol_meV, eta_broadening_meV, omegas_meV, n_multistart, seed
                );
            }
            py::dict out;
            out["converged"] = r.converged;
            out["iterations_used"] = r.iterations_used;
            out["warm_started"] = r.warm_started;
            out["half_bandwidth_meV"] = r.half_bandwidth_meV;
            out["dos_second_moment_meV2"] = r.dos_second_moment_meV2;
            out["mu_meV"] = r.mu_meV;
            out["enforce_ph_symmetry"] = r.enforce_ph_symmetry;
            out["bath_energies_meV"] = r.bath_energies_meV;
            out["bath_hybridizations_meV"] = r.bath_hybridizations_meV;
            out["matsubara_omegas_meV"] = r.matsubara_omegas_meV;
            out["g_loc_matsubara"] = r.g_loc_matsubara;
            out["g_imp_matsubara"] = r.g_imp_matsubara;
            out["self_energy_matsubara_meV"] = r.self_energy_matsubara_meV;
            out["delta_target_matsubara_meV"] = r.delta_target_matsubara_meV;
            out["delta_bath_matsubara_meV"] = r.delta_bath_matsubara_meV;
            out["quasiparticle_weight_z"] = r.quasiparticle_weight_z;
            out["occupancy"] = r.occupancy;
            out["double_occupancy"] = r.double_occupancy;
            out["local_moment_s2"] = r.local_moment_s2;
            out["chi_local_kubo_emu_per_mol"] = r.chi_local_kubo_emu_per_mol;
            out["self_consistency_delta_diff_meV"] = r.self_consistency_delta_diff_meV;
            out["gloc_gimp_matsubara_max_diff"] = r.gloc_gimp_matsubara_max_diff;
            out["bath_fit_cost"] = r.bath_fit_cost;
            out["bath_fit_multistart_spread"] = r.bath_fit_multistart_spread;
            py::list hist_py;
            for (const auto& h : r.history) {
                py::dict hd;
                hd["iter"] = h.iter;
                hd["delta_max_diff_meV"] = h.delta_max_diff_meV;
                hd["bath_step_diff_meV"] = h.bath_step_diff_meV;
                hd["z_est"] = h.z_est;
                hd["double_occupancy"] = h.double_occupancy;
                hd["bath_fit_cost"] = h.bath_fit_cost;
                hist_py.append(std::move(hd));
            }
            out["history"] = std::move(hist_py);
            out["final_impurity_greens"] = fermion_sector_greens_to_py_dict(r.final_impurity_greens, 1);
            out["elapsed_s"] = r.elapsed_s;
            return out;
        },
        py::arg("U_meV") = 3.0,
        py::arg("t_meV") = 1.0,
        py::arg("t_prime_meV") = 0.0,
        py::arg("mu_meV") = 1.5,
        py::arg("temperature_K") = 1.5,
        py::arg("lattice") = "bethe",
        py::arg("n_bath") = 4,
        py::arg("n_matsubara") = 128,
        py::arg("n_fit_matsubara") = 64,
        py::arg("weight_power") = 1.0,
        py::arg("fit_target") = "hybridization",
        py::arg("enforce_ph_mode") = -1,
        py::arg("initial_guess") = "metallic",
        py::arg("init_bath_eps") = std::nullopt,
        py::arg("init_bath_v") = std::nullopt,
        py::arg("mixing") = 0.55,
        py::arg("max_iter") = 40,
        py::arg("tol_meV") = 1.0e-4,
        py::arg("eta_broadening_meV") = 0.08,
        py::arg("omegas_meV") = Eigen::VectorXd(),
        py::arg("n_multistart") = 8,
        py::arg("seed") = 42ULL
    );

    m.def(
        "scan_ed_dmft_stm_cpp",
        [](const std::string& param_name,
           const std::vector<double>& values,
           double base_U_meV,
           double base_t_meV,
           double base_t_prime_meV,
           bool auto_half_filled_mu,
           double base_mu_meV,
           double base_temperature_K,
           const std::string& lattice,
           int n_bath,
           int n_matsubara,
           int n_fit_matsubara,
           double weight_power,
           const std::string& fit_target,
           const std::string& initial_guess,
           double mixing,
           int max_iter,
           double tol_meV,
           int n_multistart,
           int coop_rounds,
           uint64_t seed) {
            equipoise::EdDmftScanStmResultCpp r;
            {
                py::gil_scoped_release release;
                r = equipoise::scan_ed_dmft_stm_cpp(
                    param_name, values, base_U_meV, base_t_meV, base_t_prime_meV,
                    auto_half_filled_mu, base_mu_meV, base_temperature_K, lattice, n_bath,
                    n_matsubara, n_fit_matsubara, weight_power, fit_target, initial_guess,
                    mixing, max_iter, tol_meV, n_multistart, coop_rounds, seed
                );
            }
            py::dict out;
            out["param_name"] = r.param_name;
            out["n_points"] = r.n_points;
            out["stm_commits"] = r.stm_commits;
            out["coop_improvements"] = r.coop_improvements;
            out["elapsed_s"] = r.elapsed_s;
            py::list pts;
            for (const auto& p : r.points) {
                py::dict pd;
                pd["param_value"] = p.param_value;
                pd["converged"] = p.converged;
                pd["warm_started"] = p.warm_started;
                pd["iterations_used"] = p.iterations_used;
                pd["quasiparticle_weight_z"] = p.quasiparticle_weight_z;
                pd["occupancy"] = p.occupancy;
                pd["double_occupancy"] = p.double_occupancy;
                pd["local_moment_s2"] = p.local_moment_s2;
                pd["chi_local_kubo_emu_per_mol"] = p.chi_local_kubo_emu_per_mol;
                pd["self_consistency_delta_diff_meV"] = p.self_consistency_delta_diff_meV;
                pd["gloc_gimp_matsubara_max_diff"] = p.gloc_gimp_matsubara_max_diff;
                pd["bath_fit_cost"] = p.bath_fit_cost;
                pd["bath_energies_meV"] = p.bath_energies_meV;
                pd["bath_hybridizations_meV"] = p.bath_hybridizations_meV;
                pts.append(std::move(pd));
            }
            out["points"] = std::move(pts);
            return out;
        },
        py::arg("param_name"),
        py::arg("values"),
        py::arg("base_U_meV") = 3.0,
        py::arg("base_t_meV") = 1.0,
        py::arg("base_t_prime_meV") = 0.0,
        py::arg("auto_half_filled_mu") = true,
        py::arg("base_mu_meV") = 1.5,
        py::arg("base_temperature_K") = 1.5,
        py::arg("lattice") = "bethe",
        py::arg("n_bath") = 4,
        py::arg("n_matsubara") = 128,
        py::arg("n_fit_matsubara") = 64,
        py::arg("weight_power") = 1.0,
        py::arg("fit_target") = "hybridization",
        py::arg("initial_guess") = "metallic",
        py::arg("mixing") = 0.55,
        py::arg("max_iter") = 40,
        py::arg("tol_meV") = 1.0e-4,
        py::arg("n_multistart") = 8,
        py::arg("coop_rounds") = 1,
        py::arg("seed") = 42ULL
    );

    // =========================================================================
    // 2. Classical O(3) Vector-Spin Wavefront Parallel-Tempering Monte Carlo
    // =========================================================================
    m.def(
        "run_classical_spin_mc_cpp",
        [](int num_sites,
           double spin_length,
           const Eigen::VectorXi& bond_u,
           const Eigen::VectorXi& bond_v,
           const equipoise::classical_mc_detail::RowMatXd& bond_J_flat,
           const Eigen::VectorXi& adj_offsets,
           const Eigen::VectorXi& adj_nbr,
           const equipoise::classical_mc_detail::RowMatXd& adj_J_flat,
           const Eigen::VectorXi& color_offsets,
           const Eigen::VectorXi& color_sites,
           const equipoise::classical_mc_detail::RowMatX3d& eff_field_meV,
           bool has_onsite_anisotropy,
           const equipoise::classical_mc_detail::RowMatXd& onsite_K_flat,
           const Eigen::Matrix3d& g_tensor,
           const Eigen::Vector3d& b_hat,
           bool is_tri_3sub,
           const Eigen::VectorXi& sublattice_labels,
           bool has_q_grid,
           const equipoise::classical_mc_detail::RowMatXd& q_cos,
           const equipoise::classical_mc_detail::RowMatXd& q_sin,
           const Eigen::VectorXd& temperatures_sorted_K,
           int n_therm,
           int n_sweeps,
           int n_overrelaxation,
           int swap_interval,
           int n_jackknife_bins,
           uint64_t master_seed,
           bool use_stm_wavefront,
           int n_threads) {
            equipoise::ClassicalSpinMcResultCpp r;
            {
                py::gil_scoped_release release;
                r = equipoise::run_classical_spin_mc_cpp(
                    num_sites, spin_length, bond_u, bond_v, bond_J_flat,
                    adj_offsets, adj_nbr, adj_J_flat, color_offsets, color_sites,
                    eff_field_meV, has_onsite_anisotropy, onsite_K_flat, g_tensor, b_hat,
                    is_tri_3sub, sublattice_labels, has_q_grid, q_cos, q_sin,
                    temperatures_sorted_K, n_therm, n_sweeps, n_overrelaxation,
                    swap_interval, n_jackknife_bins, master_seed, use_stm_wavefront, n_threads
                );
            }
            const py::ssize_t n_t = static_cast<py::ssize_t>(r.internal_energy_per_site_meV.size());
            py::dict out;
            out["internal_energy_per_site_meV"] = r.internal_energy_per_site_meV;
            out["internal_energy_per_site_err_meV"] = r.internal_energy_per_site_err_meV;
            out["specific_heat_J_per_mol_K"] = r.specific_heat_J_per_mol_K;
            out["specific_heat_err_J_per_mol_K"] = r.specific_heat_err_J_per_mol_K;
            out["specific_heat_over_kB"] = r.specific_heat_over_kB;
            out["magnetization_m_over_msat"] = r.magnetization_m_over_msat;
            out["magnetization_rms_over_msat"] = r.magnetization_rms_over_msat;

            py::array_t<double> chi3({n_t, py::ssize_t{3}, py::ssize_t{3}});
            auto chi_mut = chi3.mutable_unchecked<3>();
            for (py::ssize_t ti = 0; ti < n_t; ++ti) {
                for (py::ssize_t a = 0; a < 3; ++a) {
                    for (py::ssize_t b = 0; b < 3; ++b) {
                        chi_mut(ti, a, b) = r.chi_spin_tensor_flat_emu_per_mol(ti, 3 * a + b);
                    }
                }
            }
            out["chi_spin_tensor_emu_per_mol"] = std::move(chi3);
            out["chi_iso_emu_per_mol"] = r.chi_iso_emu_per_mol;
            out["chi_iso_err_emu_per_mol"] = r.chi_iso_err_emu_per_mol;
            out["swap_acceptance_rates"] = r.swap_acceptance_rates;
            out["energy_tau_int_sweeps"] = r.energy_tau_int_sweeps;
            out["collinearity_parameter"] = r.collinearity_parameter;
            out["triangular_uud_order"] = r.has_uud ? py::cast(r.triangular_uud_order) : py::object(py::none());
            out["static_structure_factor_sq"] =
                r.has_sq ? py::cast(r.static_structure_factor_sq) : py::object(py::none());
            out["stm_commits"] = r.stm_commits;
            out["elapsed_s"] = r.elapsed_s;
            return out;
        },
        py::arg("num_sites"),
        py::arg("spin_length"),
        py::arg("bond_u"),
        py::arg("bond_v"),
        py::arg("bond_J_flat"),
        py::arg("adj_offsets"),
        py::arg("adj_nbr"),
        py::arg("adj_J_flat"),
        py::arg("color_offsets"),
        py::arg("color_sites"),
        py::arg("eff_field_meV"),
        py::arg("has_onsite_anisotropy"),
        py::arg("onsite_K_flat"),
        py::arg("g_tensor"),
        py::arg("b_hat"),
        py::arg("is_tri_3sub"),
        py::arg("sublattice_labels"),
        py::arg("has_q_grid"),
        py::arg("q_cos"),
        py::arg("q_sin"),
        py::arg("temperatures_sorted_K"),
        py::arg("n_therm") = 300,
        py::arg("n_sweeps") = 600,
        py::arg("n_overrelaxation") = 3,
        py::arg("swap_interval") = 1,
        py::arg("n_jackknife_bins") = 10,
        py::arg("master_seed") = 42ULL,
        py::arg("use_stm_wavefront") = true,
        py::arg("n_threads") = 0
    );

    // =========================================================================
    // 3. Automatic Symmetry Reduction & Selection-Rule Dynamical Correlations
    // =========================================================================
    auto rowmat_cd_to_py_arr = [](const equipoise::symmetry_detail::RowMatXcd& mat) -> py::array_t<std::complex<double>> {
        py::array_t<std::complex<double>> arr({static_cast<py::ssize_t>(mat.rows()), static_cast<py::ssize_t>(mat.cols())});
        if (mat.size() > 0) {
            std::memcpy(arr.mutable_data(), mat.data(), static_cast<size_t>(mat.size()) * sizeof(std::complex<double>));
        }
        return arr;
    };

    m.def(
        "permute_bitstates_u32_cpp",
        [](const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& states,
           int num_sites,
           const std::vector<int>& perm) {
            if (num_sites < 0 || num_sites > 32) {
                throw py::value_error("permute_bitstates_u32_cpp: num_sites must lie in [0, 32].");
            }
            if (static_cast<int>(perm.size()) != num_sites) {
                throw py::value_error("permute_bitstates_u32_cpp: perm length must equal num_sites.");
            }
            for (int p : perm) {
                if (p < 0 || p >= num_sites) {
                    throw py::value_error("permute_bitstates_u32_cpp: permutation index out of range [0, num_sites).");
                }
            }
            const size_t n = static_cast<size_t>(states.size());
            std::vector<uint32_t> vec;
            {
                py::gil_scoped_release release;
                vec = equipoise::permute_bitstates_u32_cpp(states.data(), n, num_sites, perm);
            }
            py::array_t<uint32_t> out(static_cast<py::ssize_t>(n));
            if (n > 0) std::memcpy(out.mutable_data(), vec.data(), n * sizeof(uint32_t));
            return out;
        },
        py::arg("states"),
        py::arg("num_sites"),
        py::arg("perm")
    );

    m.def(
        "build_spin_half_ambient_coo_cpp",
        [](int num_qubits,
           const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& x_masks,
           const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& z_masks,
           const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& y_counts,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& weights_meV,
           const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& states) {
            if (num_qubits <= 0 || num_qubits > 32) {
                throw py::value_error("build_spin_half_ambient_coo_cpp: num_qubits must lie in [1, 32].");
            }
            const size_t n_terms = static_cast<size_t>(weights_meV.size());
            if (static_cast<size_t>(x_masks.size()) != n_terms
                || static_cast<size_t>(z_masks.size()) != n_terms
                || static_cast<size_t>(y_counts.size()) != n_terms) {
                throw py::value_error("build_spin_half_ambient_coo_cpp: x_masks, z_masks, y_counts, and weights_meV must have equal length.");
            }
            const size_t dim = static_cast<size_t>(states.size());
            equipoise::SymmetryAmbientCooCpp coo;
            {
                py::gil_scoped_release release;
                coo = equipoise::build_spin_half_ambient_coo_cpp(
                    num_qubits, x_masks.data(), z_masks.data(), y_counts.data(),
                    weights_meV.data(), n_terms, states.data(), dim
                );
            }
            const py::ssize_t nnz = static_cast<py::ssize_t>(coo.row_idx.size());
            py::array_t<int64_t> rows_arr(nnz);
            py::array_t<int64_t> cols_arr(nnz);
            py::array_t<std::complex<double>> vals_arr(nnz);
            if (nnz > 0) {
                std::memcpy(rows_arr.mutable_data(), coo.row_idx.data(), static_cast<size_t>(nnz) * sizeof(int64_t));
                std::memcpy(cols_arr.mutable_data(), coo.col_idx.data(), static_cast<size_t>(nnz) * sizeof(int64_t));
                std::memcpy(vals_arr.mutable_data(), coo.off_vals.data(), static_cast<size_t>(nnz) * sizeof(std::complex<double>));
            }
            return py::make_tuple(coo.diag, std::move(rows_arr), std::move(cols_arr), std::move(vals_arr));
        },
        py::arg("num_qubits"),
        py::arg("x_masks"),
        py::arg("z_masks"),
        py::arg("y_counts"),
        py::arg("weights_meV"),
        py::arg("states")
    );

    m.def(
        "apply_sparse_coo_to_isometry_cpp",
        [rowmat_cd_to_py_arr](
            const Eigen::VectorXd& diag,
            const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& row_idx,
            const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& col_idx,
            const py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>& off_vals,
            const py::handle& v_iso_h) {
            equipoise::RowMatXcd v_iso = equipoise::py_arr_to_rowmat_cd(v_iso_h);
            const size_t nnz = static_cast<size_t>(row_idx.size());
            if (static_cast<size_t>(col_idx.size()) != nnz || static_cast<size_t>(off_vals.size()) != nnz) {
                throw py::value_error("apply_sparse_coo_to_isometry_cpp: row_idx, col_idx, and off_vals must have equal length.");
            }
            const int64_t dim_d = static_cast<int64_t>(diag.size());
            if (static_cast<int64_t>(v_iso.rows()) != dim_d) {
                throw py::value_error("apply_sparse_coo_to_isometry_cpp: v_iso row count must equal diag length.");
            }
            const int64_t* r_ptr = row_idx.data();
            const int64_t* c_ptr = col_idx.data();
            for (size_t k = 0; k < nnz; ++k) {
                if (r_ptr[k] < 0 || r_ptr[k] >= dim_d || c_ptr[k] < 0 || c_ptr[k] >= dim_d) {
                    throw py::value_error("apply_sparse_coo_to_isometry_cpp: sparse COO index out of range [0, dim).");
                }
            }
            equipoise::symmetry_detail::RowMatXcd hv;
            {
                py::gil_scoped_release release;
                hv = equipoise::apply_sparse_coo_to_isometry_cpp(
                    diag, row_idx.data(), col_idx.data(), off_vals.data(), nnz, v_iso
                );
            }
            return rowmat_cd_to_py_arr(hv);
        },
        py::arg("diag"),
        py::arg("row_idx"),
        py::arg("col_idx"),
        py::arg("off_vals"),
        py::arg("v_iso")
    );

    m.def(
        "build_translation_bloch_isometries_cpp",
        [rowmat_cd_to_py_arr](
            const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& states,
            int num_sites,
            const std::vector<int>& periods,
            const std::vector<std::vector<int>>& elem_perms,
            bool fold_neg_k) {
            const size_t dim = static_cast<size_t>(states.size());
            std::vector<std::tuple<std::vector<int>, int, equipoise::symmetry_detail::RowMatXcd>> vec;
            {
                py::gil_scoped_release release;
                vec = equipoise::build_translation_bloch_isometries_cpp(
                    states.data(), dim, num_sites, periods, elem_perms, fold_neg_k
                );
            }
            py::list out;
            for (const auto& [m_vec, k_deg, v_k] : vec) {
                py::tuple m_tup(m_vec.size());
                for (size_t i = 0; i < m_vec.size(); ++i) m_tup[i] = m_vec[i];
                out.append(py::make_tuple(std::move(m_tup), k_deg, rowmat_cd_to_py_arr(v_k)));
            }
            return out;
        },
        py::arg("states"),
        py::arg("num_sites"),
        py::arg("periods"),
        py::arg("elem_perms"),
        py::arg("fold_neg_k") = false
    );

    m.def(
        "apply_s_plus_between_sz_sectors_cpp",
        [rowmat_cd_to_py_arr](
            const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& states_src,
            const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& states_dst,
            int num_sites,
            const py::handle& v_src_h,
            const py::object& site_weights_opt) {
            equipoise::RowMatXcd v_src = equipoise::py_arr_to_rowmat_cd(v_src_h);
            std::vector<std::complex<double>> sw_vec;
            const std::complex<double>* sw_ptr = nullptr;
            if (!site_weights_opt.is_none()) {
                py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> sw_arr =
                    py::cast<py::array>(site_weights_opt);
                sw_vec.assign(sw_arr.data(), sw_arr.data() + sw_arr.size());
                sw_ptr = sw_vec.data();
            }
            equipoise::symmetry_detail::RowMatXcd res;
            {
                py::gil_scoped_release release;
                res = equipoise::apply_s_plus_between_sz_sectors_cpp(
                    states_src.data(), static_cast<size_t>(states_src.size()),
                    states_dst.data(), static_cast<size_t>(states_dst.size()),
                    num_sites, v_src, sw_ptr
                );
            }
            return rowmat_cd_to_py_arr(res);
        },
        py::arg("states_src"),
        py::arg("states_dst"),
        py::arg("num_sites"),
        py::arg("v_src"),
        py::arg("site_weights") = py::none()
    );

    m.def(
        "eigh_hermitian_blocks_parallel_cpp",
        [rowmat_cd_to_py_arr](const py::sequence& h_blocks_seq) {
            std::vector<equipoise::symmetry_detail::RowMatXcd> h_blocks;
            h_blocks.reserve(py::len(h_blocks_seq));
            for (auto item : h_blocks_seq) {
                h_blocks.push_back(equipoise::py_arr_to_rowmat_cd(item));
            }
            std::vector<std::pair<Eigen::VectorXd, equipoise::symmetry_detail::RowMatXcd>> eigs;
            {
                py::gil_scoped_release release;
                eigs = equipoise::eigh_hermitian_blocks_parallel_cpp(h_blocks);
            }
            py::list out;
            for (const auto& [w, v] : eigs) {
                out.append(py::make_tuple(w, rowmat_cd_to_py_arr(v)));
            }
            return out;
        },
        py::arg("h_blocks")
    );

    m.def(
        "apply_sq_axis_full_cpp",
        [rowmat_cd_to_py_arr](
            int num_sites,
            int axis,
            const py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>& phases_j,
            const py::handle& vecs_h) {
            equipoise::RowMatXcd vecs = equipoise::py_arr_to_rowmat_cd(vecs_h);
            equipoise::symmetry_detail::RowMatXcd res;
            {
                py::gil_scoped_release release;
                res = equipoise::apply_sq_axis_full_cpp(num_sites, axis, phases_j.data(), vecs);
            }
            return rowmat_cd_to_py_arr(res);
        },
        py::arg("num_sites"),
        py::arg("axis"),
        py::arg("phases_j"),
        py::arg("vecs")
    );

    m.def(
        "compute_symmetry_dynamical_gt_cpp",
        [](int mode_id,
           int num_sites,
           int n_t,
           int n_q,
           int n_steps,
           double dt_meV_inv,
           int n_k_sectors,
           const py::sequence& ambient_states_seq,
           const std::vector<int>& nd_to_amb,
           const std::vector<Eigen::VectorXd>& block_evals,
           const py::sequence& block_veig_seq,
           const py::sequence& block_p_by_temp_seq,
           const std::vector<int>& block_amb_id,
           const std::vector<int>& block_two_s,
           const std::vector<int>& block_nd,
           const std::vector<int>& block_k_id,
           const Eigen::MatrixXi& km_partner,
           const py::handle& ph_pos_h,
           const Eigen::Matrix3d& g_al) {
            std::vector<std::vector<uint32_t>> amb_states;
            amb_states.reserve(py::len(ambient_states_seq));
            for (auto item : ambient_states_seq) {
                py::array_t<uint32_t, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(item);
                amb_states.emplace_back(arr.data(), arr.data() + arr.size());
            }
            std::vector<equipoise::symmetry_detail::RowMatXcd> b_veig;
            b_veig.reserve(py::len(block_veig_seq));
            for (auto item : block_veig_seq) {
                b_veig.push_back(equipoise::py_arr_to_rowmat_cd(item));
            }
            std::vector<equipoise::symmetry_detail::RowMatXd> b_pt;
            b_pt.reserve(py::len(block_p_by_temp_seq));
            for (auto item : block_p_by_temp_seq) {
                py::array_t<double, py::array::c_style | py::array::forcecast> arr = py::cast<py::array>(item);
                equipoise::symmetry_detail::RowMatXd m_pt(arr.shape(0), arr.shape(1));
                if (m_pt.size() > 0) {
                    std::memcpy(m_pt.data(), arr.data(), static_cast<size_t>(m_pt.size()) * sizeof(double));
                }
                b_pt.push_back(std::move(m_pt));
            }
            equipoise::RowMatXcd ph_pos = equipoise::py_arr_to_rowmat_cd(ph_pos_h);

            equipoise::SymmetryDynamicalGtOutCpp r;
            {
                py::gil_scoped_release release;
                r = equipoise::compute_symmetry_dynamical_gt_cpp(
                    mode_id, num_sites, n_t, n_q, n_steps, dt_meV_inv, n_k_sectors,
                    amb_states, nd_to_amb, block_evals, b_veig, b_pt,
                    block_amb_id, block_two_s, block_nd, block_k_id,
                    km_partner, ph_pos, g_al
                );
            }
            const py::ssize_t nt_s = static_cast<py::ssize_t>(n_t);
            const py::ssize_t nq_s = static_cast<py::ssize_t>(n_q);
            const py::ssize_t nst_s = static_cast<py::ssize_t>(n_steps + 1);
            py::array_t<std::complex<double>> gw5({nt_s, py::ssize_t{3}, py::ssize_t{3}, nq_s, nst_s});
            if (r.gw_ten_flat.size() > 0) {
                std::memcpy(
                    gw5.mutable_data(),
                    r.gw_ten_flat.data(),
                    static_cast<size_t>(r.gw_ten_flat.size()) * sizeof(std::complex<double>)
                );
            }
            return py::make_tuple(std::move(gw5), r.evaluated_block_pairs);
        },
        py::arg("mode_id"),
        py::arg("num_sites"),
        py::arg("n_t"),
        py::arg("n_q"),
        py::arg("n_steps"),
        py::arg("dt_meV_inv"),
        py::arg("n_k_sectors"),
        py::arg("ambient_states"),
        py::arg("nd_to_amb"),
        py::arg("block_evals"),
        py::arg("block_veig"),
        py::arg("block_p_by_temp"),
        py::arg("block_amb_id"),
        py::arg("block_two_s"),
        py::arg("block_nd"),
        py::arg("block_k_id"),
        py::arg("km_partner"),
        py::arg("ph_pos"),
        py::arg("g_al")
    );

    // =========================================================================
    // Fluctuation RPA, Dynamic Vertices, Linearized Eliashberg & NMR Slope
    // =========================================================================

    m.def(
        "compute_particle_hole_mesh_cpp",
        [](
            py::array_t<double, py::array::c_style | py::array::forcecast> xi_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> evecs_arr,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            double kT,
            double eta,
            bool compute_x0,
            bool compute_y0,
            bool compute_y0_wide,
            const std::vector<int>& rep_q_indices,
            const std::vector<int>& orbit_offsets,
            const std::vector<int>& orbit_targets,
            const std::vector<uint8_t>& orbit_conj
        ) {
            if (xi_arr.ndim() != 3 || evecs_arr.ndim() != 4) {
                throw std::invalid_argument("compute_particle_hole_mesh_cpp expects xi (n1,n2,nb) and evecs (n1,n2,M,nb)");
            }
            const int n1 = static_cast<int>(xi_arr.shape(0));
            const int n2 = static_cast<int>(xi_arr.shape(1));
            const int n_band = static_cast<int>(xi_arr.shape(2));
            const int n_orb = static_cast<int>(evecs_arr.shape(2));
            const int n_pairs = static_cast<int>(pair_first.size());
            const double* xi_ptr = xi_arr.data();
            const std::complex<double>* ev_ptr = evecs_arr.data();

            equipoise::ParticleHoleMeshCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::compute_particle_hole_mesh_cpp(
                    n1, n2, n_orb, n_band, n_pairs,
                    xi_ptr, ev_ptr,
                    pair_first.data(), pair_second.data(),
                    kT, eta,
                    compute_x0, compute_y0, compute_y0_wide,
                    rep_q_indices, orbit_offsets, orbit_targets, orbit_conj
                );
            }
            py::dict out;
            const py::ssize_t n1_s = static_cast<py::ssize_t>(n1);
            const py::ssize_t n2_s = static_cast<py::ssize_t>(n2);
            const py::ssize_t np_s = static_cast<py::ssize_t>(n_pairs);
            auto to_arr4 = [&](const std::vector<std::complex<double>>& src) {
                py::array_t<std::complex<double>> a({n1_s, n2_s, np_s, np_s});
                if (!src.empty()) {
                    std::memcpy(a.mutable_data(), src.data(), src.size() * sizeof(std::complex<double>));
                }
                return a;
            };
            if (compute_x0) out["x0"] = to_arr4(r.x0);
            if (compute_y0) out["y0"] = to_arr4(r.y0);
            if (compute_y0_wide) out["y0_wide"] = to_arr4(r.y0_wide);
            return out;
        },
        py::arg("xi"),
        py::arg("evecs"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("kT"),
        py::arg("eta") = 0.05,
        py::arg("compute_x0") = true,
        py::arg("compute_y0") = false,
        py::arg("compute_y0_wide") = false,
        py::arg("rep_q_indices"),
        py::arg("orbit_offsets"),
        py::arg("orbit_targets"),
        py::arg("orbit_conj")
    );

    m.def(
        "matsubara_bare_susceptibility_cpp",
        [](
            py::array_t<double, py::array::c_style | py::array::forcecast> xi_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> evecs_arr,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            double kT,
            int n_matsubara,
            const std::string& method,
            int n_tau,
            int m_start,
            int m_count,
            bool compute_moments,
            const std::vector<double>& tau_nodes,
            std::optional<py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>> tau_weights
        ) {
            if (xi_arr.ndim() != 3 || evecs_arr.ndim() != 4) {
                throw std::invalid_argument("matsubara_bare_susceptibility_cpp expects xi (n1,n2,nb) and evecs (n1,n2,M,nb)");
            }
            const int n1 = static_cast<int>(xi_arr.shape(0));
            const int n2 = static_cast<int>(xi_arr.shape(1));
            const int n_band = static_cast<int>(xi_arr.shape(2));
            const int n_orb = static_cast<int>(evecs_arr.shape(2));
            const int n_pairs = static_cast<int>(pair_first.size());
            const double* xi_ptr = xi_arr.data();
            const std::complex<double>* ev_ptr = evecs_arr.data();

            // `method = "filon"`: caller-supplied nodes and `(m_count, n_nodes)` weights for this window
            const double* tau_ptr = nullptr;
            const std::complex<double>* w_ptr = nullptr;
            const int n_nodes = static_cast<int>(tau_nodes.size());
            if (method == "filon") {
                const int mc = (m_count < 0) ? (n_matsubara - m_start) : m_count;
                if (!tau_weights.has_value() || tau_weights->ndim() != 2 ||
                    tau_weights->shape(0) != static_cast<py::ssize_t>(mc) ||
                    tau_weights->shape(1) != static_cast<py::ssize_t>(n_nodes)) {
                    throw std::invalid_argument("method 'filon' needs tau_weights of shape (m_count, len(tau_nodes)).");
                }
                tau_ptr = tau_nodes.data();
                w_ptr = tau_weights->data();
            }

            equipoise::MatsubaraBareCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::matsubara_bare_susceptibility_cpp(
                    n1, n2, n_orb, n_band, n_pairs,
                    xi_ptr, ev_ptr,
                    pair_first.data(), pair_second.data(),
                    kT, n_matsubara, method, n_tau,
                    m_start, m_count, compute_moments,
                    tau_ptr, n_nodes, w_ptr
                );
            }
            const py::ssize_t nm_s = static_cast<py::ssize_t>(r.omegas.size());
            const py::ssize_t n1_s = static_cast<py::ssize_t>(n1);
            const py::ssize_t n2_s = static_cast<py::ssize_t>(n2);
            const py::ssize_t np_s = static_cast<py::ssize_t>(n_pairs);
            py::array_t<std::complex<double>> x0_a({nm_s, n1_s, n2_s, np_s, np_s});
            py::array_t<std::complex<double>> tail_a({n1_s, n2_s, np_s, np_s});
            py::array_t<std::complex<double>> t0_a({n1_s, n2_s, np_s, np_s});
            py::array_t<std::complex<double>> tb_a({n1_s, n2_s, np_s, np_s});
            py::array_t<double> om_a(nm_s);
            py::array_t<double> occ_a(static_cast<py::ssize_t>(n_orb));
            if (!r.x0.empty()) std::memcpy(x0_a.mutable_data(), r.x0.data(), r.x0.size() * sizeof(std::complex<double>));
            if (!r.tail.empty()) std::memcpy(tail_a.mutable_data(), r.tail.data(), r.tail.size() * sizeof(std::complex<double>));
            if (!r.chi_tau0.empty()) std::memcpy(t0_a.mutable_data(), r.chi_tau0.data(), r.chi_tau0.size() * sizeof(std::complex<double>));
            if (!r.chi_tau_beta.empty()) std::memcpy(tb_a.mutable_data(), r.chi_tau_beta.data(), r.chi_tau_beta.size() * sizeof(std::complex<double>));
            if (!r.omegas.empty()) std::memcpy(om_a.mutable_data(), r.omegas.data(), r.omegas.size() * sizeof(double));
            if (!r.orbital_occupations_per_spin.empty()) {
                std::memcpy(occ_a.mutable_data(), r.orbital_occupations_per_spin.data(), r.orbital_occupations_per_spin.size() * sizeof(double));
            }
            py::dict out;
            out["x0"] = std::move(x0_a);
            out["omegas"] = std::move(om_a);
            out["tail"] = std::move(tail_a);
            out["chi_tau0"] = std::move(t0_a);
            out["chi_tau_beta"] = std::move(tb_a);
            out["orbital_occupations_per_spin"] = std::move(occ_a);
            out["n_tau"] = r.n_tau;
            out["dtau_times_bandwidth"] = r.dtau_times_bandwidth;
            return out;
        },
        py::arg("xi"),
        py::arg("evecs"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("kT"),
        py::arg("n_matsubara") = 16,
        py::arg("method") = "fft",
        py::arg("n_tau") = 0,
        py::arg("m_start") = 0,
        py::arg("m_count") = -1,
        py::arg("compute_moments") = true,
        py::arg("tau_nodes") = std::vector<double>{},
        py::arg("tau_weights") = py::none()
    );
    m.attr("MATSUBARA_BARE_METHODS") = py::make_tuple("direct", "fft", "filon");

    m.def(
        "matsubara_rpa_cpp",
        [](
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> x0_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> us_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> uc_arr
        ) {
            if (x0_arr.ndim() != 5 || us_arr.ndim() != 4 || uc_arr.ndim() != 4) {
                throw std::invalid_argument("matsubara_rpa_cpp expects x0 (nm,n1,n2,P,P) and u_s/u_c (n1,n2,P,P)");
            }
            const int nm = static_cast<int>(x0_arr.shape(0));
            const int n1 = static_cast<int>(x0_arr.shape(1));
            const int n2 = static_cast<int>(x0_arr.shape(2));
            const int np = static_cast<int>(x0_arr.shape(3));
            if (nm <= 0 || n1 <= 0 || n2 <= 0 || np <= 0 ||
                x0_arr.shape(4) != np ||
                us_arr.shape(0) != n1 || us_arr.shape(1) != n2 || us_arr.shape(2) != np || us_arr.shape(3) != np ||
                uc_arr.shape(0) != n1 || uc_arr.shape(1) != n2 || uc_arr.shape(2) != np || uc_arr.shape(3) != np) {
                throw std::invalid_argument(
                    "matsubara_rpa_cpp shape mismatch: x0 must be (nm,n1,n2,P,P) and u_spin/u_charge must be (n1,n2,P,P) with positive dimensions"
                );
            }
            const std::complex<double>* x0_p = x0_arr.data();
            const std::complex<double>* us_p = us_arr.data();
            const std::complex<double>* uc_p = uc_arr.data();

            equipoise::MatsubaraRpaCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::matsubara_rpa_cpp(nm, n1 * n2, np, x0_p, us_p, uc_p);
            }
            py::dict out;
            out["stable"] = r.stable;
            out["alpha_spin"] = r.alpha_spin;
            out["alpha_charge"] = r.alpha_charge;
            if (r.stable) {
                const py::ssize_t nm_s = static_cast<py::ssize_t>(nm);
                const py::ssize_t n1_s = static_cast<py::ssize_t>(n1);
                const py::ssize_t n2_s = static_cast<py::ssize_t>(n2);
                const py::ssize_t np_s = static_cast<py::ssize_t>(np);
                py::array_t<std::complex<double>> cs_a({nm_s, n1_s, n2_s, np_s, np_s});
                py::array_t<std::complex<double>> cc_a({nm_s, n1_s, n2_s, np_s, np_s});
                if (!r.chi_spin.empty()) std::memcpy(cs_a.mutable_data(), r.chi_spin.data(), r.chi_spin.size() * sizeof(std::complex<double>));
                if (!r.chi_charge.empty()) std::memcpy(cc_a.mutable_data(), r.chi_charge.data(), r.chi_charge.size() * sizeof(std::complex<double>));
                out["chi_spin"] = std::move(cs_a);
                out["chi_charge"] = std::move(cc_a);
            }
            return out;
        },
        py::arg("x0"),
        py::arg("u_spin"),
        py::arg("u_charge")
    );

    m.def(
        "fermi_surface_vertices_cpp",
        [](
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> x0_dyn_arr,
            py::array_t<double, py::array::c_style | py::array::forcecast> k_fs_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> evec_fs_arr,
            const std::vector<int>& partner_fs,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            const std::vector<int>& pair_transpose,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> us_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> uc_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> ub_arr,
            py::object du_spin_fs_obj,
            py::object du_charge_fs_obj,
            bool channel_is_singlet,
            bool compute_pairing,
            bool compute_normal,
            bool return_complex_static
        ) {
            if (x0_dyn_arr.ndim() != 5 || k_fs_arr.ndim() != 2 || evec_fs_arr.ndim() != 2) {
                throw std::invalid_argument("fermi_surface_vertices_cpp expects x0_dyn (nm,n1,n2,P,P), k_fs (n_fs,2), evec_fs (n_fs,M)");
            }
            const int nm = static_cast<int>(x0_dyn_arr.shape(0));
            const int n1 = static_cast<int>(x0_dyn_arr.shape(1));
            const int n2 = static_cast<int>(x0_dyn_arr.shape(2));
            const int np = static_cast<int>(x0_dyn_arr.shape(3));
            const int n_fs = static_cast<int>(k_fs_arr.shape(0));
            const int n_orb = static_cast<int>(evec_fs_arr.shape(1));

            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> dus_arr;
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> duc_arr;
            const std::complex<double>* dus_ptr = nullptr;
            const std::complex<double>* duc_ptr = nullptr;
            if (!du_spin_fs_obj.is_none() && !du_charge_fs_obj.is_none()) {
                dus_arr = py::cast<py::array>(du_spin_fs_obj);
                duc_arr = py::cast<py::array>(du_charge_fs_obj);
                dus_ptr = dus_arr.data();
                duc_ptr = duc_arr.data();
            }

            const std::complex<double>* x0_p = x0_dyn_arr.data();
            const double* k_p = k_fs_arr.data();
            const std::complex<double>* ev_p = evec_fs_arr.data();
            const int* part_p = partner_fs.empty() ? nullptr : partner_fs.data();
            const std::complex<double>* us_p = us_arr.data();
            const std::complex<double>* uc_p = uc_arr.data();
            const std::complex<double>* ub_p = ub_arr.data();

            equipoise::FermiSurfaceVerticesCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::fermi_surface_vertices_cpp(
                    nm, n1, n2, n_orb, np, n_fs,
                    x0_p, k_p, ev_p, part_p,
                    pair_first.data(), pair_second.data(), pair_transpose.data(),
                    us_p, uc_p, ub_p, dus_ptr, duc_ptr,
                    channel_is_singlet, compute_pairing, compute_normal, return_complex_static
                );
            }
            const py::ssize_t nm_s = static_cast<py::ssize_t>(nm);
            const py::ssize_t nf_s = static_cast<py::ssize_t>(n_fs);
            py::dict out;
            out["max_imaginary_part"] = r.max_imaginary_part;
            out["max_hermiticity_error"] = r.max_hermiticity_error;
            if (compute_pairing) {
                py::array_t<double> pr({nm_s, nf_s, nf_s});
                py::array_t<double> pa({nf_s, nf_s});
                if (!r.pairing_real.empty()) std::memcpy(pr.mutable_data(), r.pairing_real.data(), r.pairing_real.size() * sizeof(double));
                if (!r.pairing_asymptote_real.empty()) std::memcpy(pa.mutable_data(), r.pairing_asymptote_real.data(), r.pairing_asymptote_real.size() * sizeof(double));
                out["pairing_real"] = std::move(pr);
                out["pairing_asymptote_real"] = std::move(pa);
            }
            if (compute_normal) {
                py::array_t<double> nr({nm_s, nf_s, nf_s});
                if (!r.normal_real.empty()) std::memcpy(nr.mutable_data(), r.normal_real.data(), r.normal_real.size() * sizeof(double));
                out["normal_real"] = std::move(nr);
            }
            if (return_complex_static && nm == 1) {
                auto to_c2 = [&](const std::vector<std::complex<double>>& v) {
                    py::array_t<std::complex<double>> a({nf_s, nf_s});
                    if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(std::complex<double>));
                    return a;
                };
                if (compute_pairing) {
                    out["static_total"] = to_c2(r.static_total);
                    out["static_bare"] = to_c2(r.static_bare);
                    out["static_spin"] = to_c2(r.static_spin);
                    out["static_charge"] = to_c2(r.static_charge);
                    out["static_intersite"] = to_c2(r.static_intersite);
                }
                if (compute_normal) {
                    out["static_normal"] = to_c2(r.static_normal);
                }
            }
            return out;
        },
        py::arg("x0_dyn"),
        py::arg("k_fs"),
        py::arg("evec_fs"),
        py::arg("partner_fs"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("pair_transpose"),
        py::arg("u_spin"),
        py::arg("u_charge"),
        py::arg("u_bare"),
        py::arg("du_spin_fs") = py::none(),
        py::arg("du_charge_fs") = py::none(),
        py::arg("channel_is_singlet") = true,
        py::arg("compute_pairing") = true,
        py::arg("compute_normal") = true,
        py::arg("return_complex_static") = false
    );

    m.def(
        "solve_linearized_eliashberg_cpp",
        [](
            py::array_t<double, py::array::c_style | py::array::forcecast> k_ext_arr,
            py::array_t<double, py::array::c_style | py::array::forcecast> sa_arr,
            double pref,
            int n_eig,
            const std::string& method,
            int max_iter,
            double tol,
            py::array_t<double, py::array::c_style | py::array::forcecast> v0_arr
        ) {
            if (k_ext_arr.ndim() != 3 || sa_arr.ndim() != 2) {
                throw std::invalid_argument("solve_linearized_eliashberg_cpp expects k_ext (2N,nf,nf) and sa (N,nf)");
            }
            const int n_mat = static_cast<int>(sa_arr.shape(0));
            const int n_fs = static_cast<int>(sa_arr.shape(1));
            const double* k_p = k_ext_arr.data();
            const double* sa_p = sa_arr.data();
            const double* v0_p = v0_arr.data();

            equipoise::EliashbergCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::solve_linearized_eliashberg_cpp(
                    n_mat, n_fs, k_p, sa_p, pref, n_eig, method, max_iter, tol, v0_p
                );
            }
            py::dict out;
            out["eigenvalues"] = r.eigenvalues;
            out["y_vecs"] = r.y_vecs;
            out["iterations"] = r.iterations;
            out["residuals"] = r.residuals;
            return out;
        },
        py::arg("k_ext"),
        py::arg("sa"),
        py::arg("pref"),
        py::arg("n_eig") = 4,
        py::arg("method") = "lanczos",
        py::arg("max_iter") = 300,
        py::arg("tol") = 1.0e-10,
        py::arg("v0")
    );

    // =========================================================================
    // Nuclear-Spin-Bath CCE-1..4 Hahn-Echo T2 Engine (`cce_eigen.hpp`)
    // =========================================================================

    m.def(
        "evaluate_cce_batch_cpp",
        [](
            const py::sequence& baths_seq,
            py::array_t<double, py::array::c_style | py::array::forcecast> tau_s_arr,
            int order,
            double pair_cutoff_A,
            double triple_cutoff_A,
            double quad_cutoff_A,
            int max_pairs,
            int max_triples,
            int max_quads,
            double m_alpha,
            double m_beta,
            double g_electron,
            const std::array<double, 3>& z_e_arr,
            const std::array<double, 3>& b_ext_arr,
            const std::array<double, 3>& quad_ax_arr
        ) {
            const int n_t = static_cast<int>(tau_s_arr.size());
            const double* tau_ptr = tau_s_arr.data();
            std::vector<equipoise::CceBathInputCpp> baths;
            baths.reserve(py::len(baths_seq));
            for (auto item : baths_seq) {
                py::dict bd = py::cast<py::dict>(item);
                equipoise::CceBathInputCpp b;
                py::array_t<double, py::array::c_style | py::array::forcecast> pos_a = py::cast<py::array>(bd["pos_A"]);
                py::array_t<int, py::array::c_style | py::array::forcecast> ts_a = py::cast<py::array>(bd["two_spins"]);
                py::array_t<double, py::array::c_style | py::array::forcecast> gam_a = py::cast<py::array>(bd["gammas"]);
                py::array_t<double, py::array::c_style | py::array::forcecast> cq_a = py::cast<py::array>(bd["cq_MHz"]);
                const int n_sp = static_cast<int>(ts_a.size());
                b.n_spins = n_sp;
                b.pos_A.resize(static_cast<size_t>(n_sp));
                b.two_spins.resize(static_cast<size_t>(n_sp));
                b.gammas_MHz_per_T.resize(static_cast<size_t>(n_sp));
                b.cq_MHz.resize(static_cast<size_t>(n_sp));
                const double* p_ptr = pos_a.data();
                const int* t_ptr = ts_a.data();
                const double* g_ptr = gam_a.data();
                const double* c_ptr = cq_a.data();
                for (int s = 0; s < n_sp; ++s) {
                    b.pos_A[static_cast<size_t>(s)] = Eigen::Vector3d(p_ptr[3 * s], p_ptr[3 * s + 1], p_ptr[3 * s + 2]);
                    b.two_spins[static_cast<size_t>(s)] = t_ptr[s];
                    b.gammas_MHz_per_T[static_cast<size_t>(s)] = g_ptr[s];
                    b.cq_MHz[static_cast<size_t>(s)] = c_ptr[s];
                }
                if (bd.contains("override_indices") && !bd["override_indices"].is_none()) {
                    b.override_indices = py::cast<std::vector<int>>(bd["override_indices"]);
                    py::array_t<double, py::array::c_style | py::array::forcecast> ov_a = py::cast<py::array>(bd["override_a_Hz"]);
                    const int n_ov = static_cast<int>(b.override_indices.size());
                    b.override_a_Hz.resize(static_cast<size_t>(n_ov));
                    const double* ov_ptr = ov_a.data();
                    for (int k = 0; k < n_ov; ++k) {
                        Eigen::Matrix3d m3;
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 3; ++c) {
                                m3(r, c) = ov_ptr[9 * k + 3 * r + c];
                            }
                        }
                        b.override_a_Hz[static_cast<size_t>(k)] = m3;
                    }
                }
                baths.push_back(std::move(b));
            }

            const Eigen::Vector3d z_e(z_e_arr[0], z_e_arr[1], z_e_arr[2]);
            const Eigen::Vector3d b_ext(b_ext_arr[0], b_ext_arr[1], b_ext_arr[2]);
            const Eigen::Vector3d q_ax(quad_ax_arr[0], quad_ax_arr[1], quad_ax_arr[2]);

            std::vector<equipoise::CceRealizationResultCpp> vec;
            {
                py::gil_scoped_release release;
                vec = equipoise::evaluate_cce_batch_cpp(
                    baths, tau_ptr, n_t, order,
                    pair_cutoff_A, triple_cutoff_A, quad_cutoff_A,
                    max_pairs, max_triples, max_quads,
                    m_alpha, m_beta, g_electron, z_e, b_ext, q_ax
                );
            }

            const py::ssize_t nt_s = static_cast<py::ssize_t>(n_t);
            py::list out;
            for (const auto& rv : vec) {
                auto to_c1 = [&](const std::vector<std::complex<double>>& v) {
                    py::array_t<std::complex<double>> a(nt_s);
                    if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(std::complex<double>));
                    return a;
                };
                py::dict d;
                d["n_nuclear_spins"] = rv.n_nuclear_spins;
                d["n_pairs"] = rv.n_pairs;
                d["n_triples"] = rv.n_triples;
                d["n_quads"] = rv.n_quads;
                d["coherence_cce1"] = to_c1(rv.coherence_cce1);
                d["coherence_cce2"] = to_c1(rv.coherence_cce2);
                d["coherence_cce3"] = to_c1(rv.coherence_cce3);
                d["coherence_cce4"] = to_c1(rv.coherence_cce4);
                d["coherence"] = to_c1(rv.coherence);
                out.append(std::move(d));
            }
            return out;
        },
        py::arg("baths"),
        py::arg("tau_s"),
        py::arg("order") = 2,
        py::arg("pair_cutoff_A") = 8.0,
        py::arg("triple_cutoff_A") = 5.2,
        py::arg("quad_cutoff_A") = 3.8,
        py::arg("max_pairs") = 4000,
        py::arg("max_triples") = 600,
        py::arg("max_quads") = 150,
        py::arg("m_alpha") = 0.0,
        py::arg("m_beta") = -1.0,
        py::arg("g_electron") = 2.0028,
        py::arg("z_e"),
        py::arg("b_ext_T"),
        py::arg("quad_axis")
    );

    // 25. Multi-Core Two-Krylov Kubo FTLM & O(D)-Memory Thermal Pure Quantum (`cTPQ` / `mTPQ`) Suite
    auto build_generic_spin_ops_py = [parse_bitpacked_pauli_py](const py::dict& spec_d) {
        equipoise::ftlm_tpq_detail::GenericSpinSystemOps sys;
        sys.is_spin1 = py::cast<bool>(spec_d["is_spin1"]);
        sys.num_sites = py::cast<int>(spec_d["num_sites"]);
        if (!sys.is_spin1) {
            const int nq = py::cast<int>(spec_d["num_qubits"]);
            auto h_tab = parse_bitpacked_pauli_py(
                nq, spec_d["h_x"], spec_d["h_z"], spec_d["h_s"], spec_d["h_w"]
            );
            sys.pauli_h = equipoise::ftlm_tpq_detail::FastPauliSpinHalfOpCpp(h_tab, 1.0);
            sys.dim = sys.pauli_h.dim();
            py::list m_list = py::cast<py::list>(spec_d["m_tables"]);
            if (py::len(m_list) != 3) {
                throw std::invalid_argument("m_tables must contain 3 Pauli tables (Mx, My, Mz).");
            }
            for (int a = 0; a < 3; ++a) {
                py::dict md = py::cast<py::dict>(m_list[a]);
                auto m_tab = parse_bitpacked_pauli_py(
                    nq, md["x"], md["z"], md["s"], md["w"]
                );
                sys.pauli_m[static_cast<std::size_t>(a)] =
                    equipoise::ftlm_tpq_detail::FastPauliSpinHalfOpCpp(m_tab, 1.0);
            }
        } else {
            const int n_act = py::cast<int>(spec_d["n_active"]);
            const Eigen::Matrix3cd h1 = py::cast<Eigen::Matrix3cd>(spec_d["h1_loc"]);
            const Eigen::Matrix<std::complex<double>, 9, 9> h2 =
                py::cast<Eigen::Matrix<std::complex<double>, 9, 9>>(spec_d["h2_bond"]);
            const auto bonds = py::cast<std::vector<std::pair<int, int>>>(spec_d["bonds"]);
            py::list m3_list = py::cast<py::list>(spec_d["m_ops_3x3"]);
            std::array<Eigen::Matrix3cd, 3> m3;
            for (int a = 0; a < 3; ++a) {
                m3[static_cast<std::size_t>(a)] = py::cast<Eigen::Matrix3cd>(m3_list[a]);
            }
            sys.spin1_op = std::make_unique<equipoise::ftlm_tpq_detail::FastSpin1ChainOpCpp>(
                n_act, h1, h2, bonds, m3
            );
            sys.dim = sys.spin1_op->dim();
        }
        return sys;
    };

    auto spin_thermo_to_py_dict = [](const equipoise::ftlm_tpq_detail::SpinThermoOutputCpp& r, int n_t) {
        py::dict d;
        d["method_used"] = r.method_used;
        d["backend_used"] = r.backend_used;
        d["hilbert_dim"] = r.hilbert_dim;
        d["num_sites"] = r.num_sites;
        d["n_samples"] = r.n_samples;
        d["n_krylov"] = r.n_krylov;
        d["n_deflated"] = r.n_deflated;
        d["internal_energy_per_site_meV"] = r.internal_energy_per_site_meV;
        d["internal_energy_err_meV"] = r.internal_energy_err_meV;
        d["specific_heat_J_per_mol_K"] = r.specific_heat_J_per_mol_K;
        d["specific_heat_err_J_per_mol_K"] = r.specific_heat_err_J_per_mol_K;
        d["entropy_J_per_mol_K"] = r.entropy_J_per_mol_K;
        d["entropy_err_J_per_mol_K"] = r.entropy_err_J_per_mol_K;
        d["magnetization_per_site_muB"] = r.magnetization_per_site_muB;
        d["magnetization_err_muB"] = r.magnetization_err_muB;

        py::array_t<double> chi_arr({static_cast<py::ssize_t>(n_t), py::ssize_t{3}, py::ssize_t{3}});
        py::array_t<double> chi_err({static_cast<py::ssize_t>(n_t), py::ssize_t{3}, py::ssize_t{3}});
        if (r.chi_kubo_flat_emu_per_mol.size() == n_t * 9) {
            std::memcpy(chi_arr.mutable_data(), r.chi_kubo_flat_emu_per_mol.data(),
                        static_cast<std::size_t>(n_t * 9) * sizeof(double));
            std::memcpy(chi_err.mutable_data(), r.chi_kubo_err_flat_emu_per_mol.data(),
                        static_cast<std::size_t>(n_t * 9) * sizeof(double));
        } else {
            std::memset(chi_arr.mutable_data(), 0, static_cast<std::size_t>(n_t * 9) * sizeof(double));
            std::memset(chi_err.mutable_data(), 0, static_cast<std::size_t>(n_t * 9) * sizeof(double));
        }
        d["chi_kubo_tensor_emu_per_mol"] = std::move(chi_arr);
        d["chi_kubo_tensor_err_emu_per_mol"] = std::move(chi_err);
        d["chi_iso_emu_per_mol"] = r.chi_iso_emu_per_mol;
        d["chi_iso_err_emu_per_mol"] = r.chi_iso_err_emu_per_mol;

        if (r.custom_obs_mean.cols() > 0) {
            d["custom_obs_mean"] = r.custom_obs_mean;
            d["custom_obs_err"] = r.custom_obs_err;
        }
        if (r.mtpq_steps.size() > 0) {
            d["mtpq_steps"] = r.mtpq_steps;
            d["mtpq_temperature_K"] = r.mtpq_temperature_K;
            d["mtpq_energy_per_site_meV"] = r.mtpq_energy_per_site_meV;
            d["mtpq_energy_variance_meV2"] = r.mtpq_energy_variance_meV2;
        }
        if (r.mtpq_canonical_u_per_site_meV.size() > 0) {
            d["mtpq_canonical_u_per_site_meV"] = r.mtpq_canonical_u_per_site_meV;
            d["mtpq_canonical_u_err_meV"] = r.mtpq_canonical_u_err_meV;
            d["mtpq_canonical_cv_J_mol_K"] = r.mtpq_canonical_cv_J_mol_K;
            d["mtpq_canonical_cv_err_J_mol_K"] = r.mtpq_canonical_cv_err_J_mol_K;
            d["mtpq_canonical_s_J_mol_K"] = r.mtpq_canonical_s_J_mol_K;
            d["mtpq_canonical_s_err_J_mol_K"] = r.mtpq_canonical_s_err_J_mol_K;
        }
        return d;
    };

    m.def(
        "run_ftlm_spin_cpp",
        [build_generic_spin_ops_py, spin_thermo_to_py_dict](
            const py::dict& spec_d,
            const Eigen::VectorXd& temperatures_K,
            const Eigen::Matrix3d& vv_molar,
            const Eigen::Vector3d& mu_vv_per_site,
            bool compute_susceptibility,
            bool use_exact,
            int n_samples,
            int n_krylov,
            int n_deflate,
            uint64_t seed
        ) {
            auto sys = build_generic_spin_ops_py(spec_d);
            equipoise::ftlm_tpq_detail::SpinThermoOutputCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::ftlm_tpq_detail::run_ftlm_spin_impl(
                    sys, temperatures_K, vv_molar, mu_vv_per_site,
                    compute_susceptibility, use_exact, n_samples, n_krylov, n_deflate, seed
                );
            }
            return spin_thermo_to_py_dict(res, static_cast<int>(temperatures_K.size()));
        },
        py::arg("spec_dict"),
        py::arg("temperatures_K"),
        py::arg("vv_molar"),
        py::arg("mu_vv_per_site"),
        py::arg("compute_susceptibility") = true,
        py::arg("use_exact") = false,
        py::arg("n_samples") = 24,
        py::arg("n_krylov") = 45,
        py::arg("n_deflate") = 8,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_tpq_spin_cpp",
        [build_generic_spin_ops_py, parse_bitpacked_pauli_py, spin_thermo_to_py_dict](
            const py::dict& spec_d,
            const py::list& custom_obs_py,
            const Eigen::VectorXd& temperatures_K,
            const Eigen::Matrix3d& vv_molar,
            const Eigen::Vector3d& mu_vv_per_site,
            bool compute_susceptibility,
            const std::string& ensemble_mode,
            int n_samples,
            int n_deflate,
            int mtpq_max_steps,
            uint64_t seed
        ) {
            auto sys = build_generic_spin_ops_py(spec_d);
            std::vector<equipoise::ftlm_tpq_detail::FastPauliSpinHalfOpCpp> custom_ops;
            if (!sys.is_spin1) {
                const int nq = py::cast<int>(spec_d["num_qubits"]);
                for (auto item : custom_obs_py) {
                    py::dict od = py::cast<py::dict>(item);
                    auto otab = parse_bitpacked_pauli_py(nq, od["x"], od["z"], od["s"], od["w"]);
                    custom_ops.emplace_back(otab, 1.0);
                }
            }
            equipoise::ftlm_tpq_detail::SpinThermoOutputCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::ftlm_tpq_detail::run_tpq_spin_impl(
                    sys, custom_ops, temperatures_K, vv_molar, mu_vv_per_site,
                    compute_susceptibility, ensemble_mode, n_samples, n_deflate, mtpq_max_steps, seed
                );
            }
            return spin_thermo_to_py_dict(res, static_cast<int>(temperatures_K.size()));
        },
        py::arg("spec_dict"),
        py::arg("custom_obs_tables"),
        py::arg("temperatures_K"),
        py::arg("vv_molar"),
        py::arg("mu_vv_per_site"),
        py::arg("compute_susceptibility") = true,
        py::arg("ensemble_mode") = "both",
        py::arg("n_samples") = 16,
        py::arg("n_deflate") = 4,
        py::arg("mtpq_max_steps") = 0,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_tpq_u1_sz_sectors_cpp",
        [spin_thermo_to_py_dict](
            int n_sites,
            const std::vector<double>& hz_site,
            const std::vector<std::tuple<int, int, double, double, double>>& bond_tuples,
            const Eigen::VectorXd& temperatures_K,
            double g_zz,
            double vv_zz_emu_per_mol,
            double mu_vv_z_per_site,
            int n_samples,
            int exact_sector_cutoff,
            uint64_t seed
        ) {
            std::vector<equipoise::ftlm_tpq_detail::U1SzBondTpqCpp> bonds;
            bonds.reserve(bond_tuples.size());
            for (const auto& [u, v, jxy, jz, dz] : bond_tuples) {
                bonds.push_back({u, v, jxy, jz, dz});
            }
            equipoise::ftlm_tpq_detail::SpinThermoOutputCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::ftlm_tpq_detail::run_tpq_u1_sz_sectors_impl(
                    n_sites, hz_site, bonds, temperatures_K, g_zz,
                    vv_zz_emu_per_mol, mu_vv_z_per_site, n_samples, exact_sector_cutoff, seed
                );
            }
            return spin_thermo_to_py_dict(res, static_cast<int>(temperatures_K.size()));
        },
        py::arg("n_sites"),
        py::arg("hz_site"),
        py::arg("bonds"),
        py::arg("temperatures_K"),
        py::arg("g_zz") = 2.0,
        py::arg("vv_zz_emu_per_mol") = 0.0,
        py::arg("mu_vv_z_per_site") = 0.0,
        py::arg("n_samples") = 12,
        py::arg("exact_sector_cutoff") = 512,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_tpq_fermion_sector_cpp",
        [](
            int n_orbitals,
            int n_up,
            int n_down,
            const std::vector<std::tuple<int, int, std::complex<double>, std::complex<double>>>& hop_tuples,
            const std::vector<double>& u_onsite,
            const std::vector<double>& onsite_potentials,
            const std::vector<std::tuple<int, int, double>>& density_tuples,
            const std::vector<std::tuple<int, int, double>>& exchange_tuples,
            const std::vector<std::tuple<int, int, double>>& pair_hop_tuples,
            double hz,
            const std::vector<std::pair<int, int>>& spin_probes,
            const std::vector<std::tuple<int, int, int, int>>& pair_probes_tuples,
            const Eigen::VectorXd& temperatures_K,
            const std::string& ensemble_mode,
            bool use_exact,
            int n_samples,
            int n_deflate,
            int mtpq_max_steps,
            uint64_t seed
        ) {
            std::vector<equipoise::ftlm_tpq_detail::FermionHopInputCpp> hops;
            hops.reserve(hop_tuples.size());
            for (const auto& [u, v, tu, td] : hop_tuples) hops.push_back({u, v, tu, td});
            auto parse_sc = [](const std::vector<std::tuple<int, int, double>>& src) {
                std::vector<equipoise::ftlm_tpq_detail::FermionScalarBondInputCpp> out;
                out.reserve(src.size());
                for (const auto& [u, v, c] : src) out.push_back({u, v, c});
                return out;
            };
            const auto v_b = parse_sc(density_tuples);
            const auto j_b = parse_sc(exchange_tuples);
            const auto p_b = parse_sc(pair_hop_tuples);
            std::vector<equipoise::ftlm_tpq_detail::FermionSingletPairProbeCpp> p_probes;
            p_probes.reserve(pair_probes_tuples.size());
            for (const auto& [a, b, c, d] : pair_probes_tuples) p_probes.push_back({a, b, c, d});

            equipoise::ftlm_tpq_detail::FermionTpqOutputCpp res;
            {
                py::gil_scoped_release release;
                equipoise::ftlm_tpq_detail::FastFermionKroneckerSectorCpp fop(
                    n_orbitals, n_up, n_down, hops, u_onsite, onsite_potentials, v_b, j_b, p_b, hz
                );
                res = equipoise::ftlm_tpq_detail::run_tpq_fermion_sector_impl(
                    fop, spin_probes, p_probes, temperatures_K, ensemble_mode,
                    use_exact, n_samples, n_deflate, mtpq_max_steps, seed
                );
            }

            py::dict d;
            d["method_used"] = res.method_used;
            d["backend_used"] = res.backend_used;
            d["n_orbitals"] = res.n_orbitals;
            d["n_up"] = n_up;
            d["n_down"] = n_down;
            d["sector_dimension"] = res.sector_dimension;
            d["n_samples"] = res.n_samples;
            d["n_deflated"] = res.n_deflated;
            d["internal_energy_per_orbital_meV"] = res.internal_energy_per_orbital_meV;
            d["internal_energy_err_meV"] = res.internal_energy_err_meV;
            d["specific_heat_J_per_mol_K"] = res.specific_heat_J_per_mol_K;
            d["specific_heat_err_J_per_mol_K"] = res.specific_heat_err_J_per_mol_K;
            d["canonical_entropy_J_per_mol_K"] = res.canonical_entropy_J_per_mol_K;
            d["canonical_entropy_err_J_per_mol_K"] = res.canonical_entropy_err_J_per_mol_K;
            d["double_occupancy"] = res.double_occupancy;
            d["double_occupancy_err"] = res.double_occupancy_err;
            d["orbital_density"] = res.orbital_density;
            d["orbital_density_err"] = res.orbital_density_err;
            d["spin_bond_corr"] = res.spin_bond_corr;
            d["spin_bond_corr_err"] = res.spin_bond_corr_err;
            d["pair_singlet_raw"] = res.pair_singlet_raw;
            d["pair_singlet_conn"] = res.pair_singlet_conn;
            d["pair_singlet_conn_err"] = res.pair_singlet_conn_err;
            d["pair_onsite_swave_nonlocal_sum"] = res.pair_onsite_swave_nonlocal_sum;
            d["pair_onsite_swave_nonlocal_err"] = res.pair_onsite_swave_nonlocal_err;
            if (res.mtpq_canonical_u_per_orbital_meV.size() > 0) {
                d["mtpq_canonical_u_per_orbital_meV"] = res.mtpq_canonical_u_per_orbital_meV;
                d["mtpq_canonical_cv_J_mol_K"] = res.mtpq_canonical_cv_J_mol_K;
                d["mtpq_canonical_s_J_mol_K"] = res.mtpq_canonical_s_J_mol_K;
            }
            return d;
        },
        py::arg("n_orbitals"),
        py::arg("n_up"),
        py::arg("n_down"),
        py::arg("hop_bonds"),
        py::arg("u_onsite"),
        py::arg("onsite_potentials"),
        py::arg("density_bonds"),
        py::arg("exchange_bonds"),
        py::arg("pair_hop_bonds"),
        py::arg("hz"),
        py::arg("spin_probes"),
        py::arg("pair_probes"),
        py::arg("temperatures_K"),
        py::arg("ensemble_mode") = "both",
        py::arg("use_exact") = false,
        py::arg("n_samples") = 16,
        py::arg("n_deflate") = 4,
        py::arg("mtpq_max_steps") = 0,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_tpq_realtime_dynamics_cpp",
        [build_generic_spin_ops_py](
            const py::dict& spec_d,
            const py::object& site_ops_obj,
            const std::vector<int>& source_sites,
            const Eigen::VectorXd& temperatures_K,
            double dt_meV_inv,
            int n_steps,
            int n_samples,
            uint64_t seed
        ) {
            auto sys = build_generic_spin_ops_py(spec_d);
            equipoise::ftlm_tpq_detail::LocalSiteSpinOpsCpp site_ops;
            site_ops.is_spin1 = sys.is_spin1;
            site_ops.n_sites = sys.num_sites;
            site_ops.dim = sys.dim;
            if (!sys.is_spin1) {
                py::array_t<double, py::array::c_style | py::array::forcecast> cf_arr =
                    py::cast<py::array>(site_ops_obj);  // shape (3, n_sites, 3)
                if (cf_arr.ndim() != 3 || cf_arr.shape(0) != 3 ||
                    cf_arr.shape(1) != sys.num_sites || cf_arr.shape(2) != 3) {
                    throw std::invalid_argument("Spin-1/2 site_ops array must have shape (3, n_sites, 3).");
                }
                const double* p = cf_arr.data();
                site_ops.pauli_site_coeffs.resize(static_cast<std::size_t>(3 * sys.num_sites));
                for (int a = 0; a < 3; ++a) {
                    for (int j = 0; j < sys.num_sites; ++j) {
                        const std::size_t idx = static_cast<std::size_t>(a * sys.num_sites + j);
                        site_ops.pauli_site_coeffs[idx] = {p[3 * idx], p[3 * idx + 1], p[3 * idx + 2]};
                    }
                }
            } else {
                py::list outer = py::cast<py::list>(site_ops_obj);  // 3 lists of n_sites 3x3 matrices
                site_ops.spin1_site_mats.resize(static_cast<std::size_t>(3 * sys.num_sites));
                site_ops.pow3.resize(static_cast<std::size_t>(sys.num_sites + 1), 1);
                for (int i = 1; i <= sys.num_sites; ++i) {
                    site_ops.pow3[static_cast<std::size_t>(i)] = 3 * site_ops.pow3[static_cast<std::size_t>(i - 1)];
                }
                for (int a = 0; a < 3; ++a) {
                    py::list sub = py::cast<py::list>(outer[a]);
                    for (int j = 0; j < sys.num_sites; ++j) {
                        site_ops.spin1_site_mats[static_cast<std::size_t>(a * sys.num_sites + j)] =
                            py::cast<Eigen::Matrix3cd>(sub[j]);
                    }
                }
            }

            equipoise::ftlm_tpq_detail::TpqWightmanDynamicsOutputCpp res;
            {
                py::gil_scoped_release release;
                res = equipoise::ftlm_tpq_detail::run_tpq_realtime_dynamics_impl(
                    sys, site_ops, source_sites, temperatures_K, dt_meV_inv, n_steps, n_samples, seed
                );
            }

            const py::ssize_t nt_s = static_cast<py::ssize_t>(temperatures_K.size());
            const py::ssize_t nsrc_s = static_cast<py::ssize_t>(source_sites.size());
            const py::ssize_t nstep_s = static_cast<py::ssize_t>(n_steps + 1);
            const py::ssize_t ns_s = static_cast<py::ssize_t>(sys.num_sites);
            py::array_t<std::complex<double>> gw_arr(
                {nt_s, py::ssize_t{3}, py::ssize_t{3}, nsrc_s, nstep_s, ns_s}
            );
            if (!res.wightman_tensor_spacetime.empty()) {
                std::memcpy(
                    gw_arr.mutable_data(),
                    res.wightman_tensor_spacetime.data(),
                    res.wightman_tensor_spacetime.size() * sizeof(std::complex<double>)
                );
            }
            return gw_arr;
        },
        py::arg("spec_dict"),
        py::arg("site_ops"),
        py::arg("source_sites"),
        py::arg("temperatures_K"),
        py::arg("dt_meV_inv"),
        py::arg("n_steps"),
        py::arg("n_samples") = 12,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_camps_chebyshev_moments_cpp",
        [](
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> h_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> p_w,
            const Eigen::Ref<const equipoise::mps_dyn_detail::RowMajorMatd>& pauli_site_coeffs,
            const Eigen::Ref<const equipoise::mps_dyn_detail::RowMajorMatcd>& q_phases,
            int chi_gs,
            int chi_dyn,
            int n_cheb,
            int gs_sweeps,
            int gs_polish_sweeps,
            int gs_trials,
            int gs_mode,
            int n_fit_sweeps,
            double energy_ceiling_override,
            uint64_t seed
        ) {
            if (h_x.ndim() != 2) throw std::invalid_argument("h_x must be a 2D uint8 array (M, P).");
            const int m_h = static_cast<int>(h_x.shape(0));
            const int p = static_cast<int>(h_x.shape(1));
            const int m_p = (p_x.ndim() == 2) ? static_cast<int>(p_x.shape(0)) : 0;

            equipoise::BitPackedPauliSumCpp h_phys = equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                p, h_x.data(), h_z.data(), h_s.data(), h_w.data(), m_h
            );
            equipoise::BitPackedPauliSumCpp stab_phys =
                (m_p > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, p_x.data(), p_z.data(), p_s.data(), p_w.data(), m_p
                      )
                    : equipoise::BitPackedPauliSumCpp(p);

            equipoise::mps_dyn_detail::ChebyshevDynamicsCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::mps_dyn_detail::run_camps_chebyshev_moments_impl(
                    h_phys, stab_phys, pauli_site_coeffs, q_phases,
                    chi_gs, chi_dyn, n_cheb, gs_sweeps, gs_polish_sweeps,
                    gs_trials, gs_mode, n_fit_sweeps, energy_ceiling_override, seed
                );
            }

            const py::ssize_t nq_s = static_cast<py::ssize_t>(q_phases.rows());
            const py::ssize_t nm_s = static_cast<py::ssize_t>(std::max(4, n_cheb));
            py::array_t<std::complex<double>> mom_arr({nq_s, py::ssize_t{3}, py::ssize_t{3}, nm_s});
            if (!res.moments_q_ab_n.empty()) {
                std::memcpy(
                    mom_arr.mutable_data(),
                    res.moments_q_ab_n.data(),
                    res.moments_q_ab_n.size() * sizeof(std::complex<double>)
                );
            }

            py::dict d;
            d["e0"] = res.e0;
            d["e_weyl_upper"] = res.e_weyl_upper;
            d["a_scale"] = res.a_scale;
            d["b_shift"] = res.b_shift;
            d["gs_half_cut_entropy"] = res.gs_half_cut_entropy;
            d["gs_disentangle_moves"] = res.gs_disentangle_moves;
            d["gs_num_clifford_gates"] = res.gs_num_clifford_gates;
            d["max_dyn_entropy"] = res.max_dyn_entropy;
            d["max_trunc_weight"] = res.max_trunc_weight;
            d["max_doubling_audit_error"] = res.max_doubling_audit_error;
            d["init_fit_norm_sq"] = res.init_fit_norm_sq;
            d["moments"] = mom_arr;
            return d;
        },
        py::arg("h_x"),
        py::arg("h_z"),
        py::arg("h_s"),
        py::arg("h_w"),
        py::arg("p_x"),
        py::arg("p_z"),
        py::arg("p_s"),
        py::arg("p_w"),
        py::arg("pauli_site_coeffs"),
        py::arg("q_phases"),
        py::arg("chi_gs") = 24,
        py::arg("chi_dyn") = 32,
        py::arg("n_cheb") = 120,
        py::arg("gs_sweeps") = 10,
        py::arg("gs_polish_sweeps") = 2,
        py::arg("gs_trials") = 2,
        py::arg("gs_mode") = 2,
        py::arg("n_fit_sweeps") = 2,
        py::arg("energy_ceiling_override") = std::numeric_limits<double>::quiet_NaN(),
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_camps_tdvp2_spacetime_cpp",
        [](
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> h_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> p_w,
            const Eigen::Ref<const equipoise::mps_dyn_detail::RowMajorMatd>& pauli_site_coeffs,
            const std::vector<int>& source_sites,
            int chi_gs,
            int chi_dyn,
            double dt_meV_inv,
            int n_steps,
            int krylov_dim,
            int gs_sweeps,
            int gs_polish_sweeps,
            int gs_trials,
            int gs_mode,
            uint64_t seed
        ) {
            if (h_x.ndim() != 2) throw std::invalid_argument("h_x must be a 2D uint8 array (M, P).");
            const int m_h = static_cast<int>(h_x.shape(0));
            const int p = static_cast<int>(h_x.shape(1));
            const int m_p = (p_x.ndim() == 2) ? static_cast<int>(p_x.shape(0)) : 0;

            equipoise::BitPackedPauliSumCpp h_phys = equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                p, h_x.data(), h_z.data(), h_s.data(), h_w.data(), m_h
            );
            equipoise::BitPackedPauliSumCpp stab_phys =
                (m_p > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, p_x.data(), p_z.data(), p_s.data(), p_w.data(), m_p
                      )
                    : equipoise::BitPackedPauliSumCpp(p);

            equipoise::mps_dyn_detail::Tdvp2SpacetimeDynamicsCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::mps_dyn_detail::run_camps_tdvp2_spacetime_impl(
                    h_phys, stab_phys, pauli_site_coeffs, source_sites,
                    chi_gs, chi_dyn, dt_meV_inv, n_steps, krylov_dim,
                    gs_sweeps, gs_polish_sweeps, gs_trials, gs_mode, seed
                );
            }

            const py::ssize_t nsrc_s = static_cast<py::ssize_t>(source_sites.size());
            const py::ssize_t nst_s = static_cast<py::ssize_t>(std::max(1, n_steps) + 1);
            const py::ssize_t num_qubits_s = static_cast<py::ssize_t>(p);
            py::array_t<std::complex<double>> corr_arr(
                {py::ssize_t{3}, py::ssize_t{3}, nsrc_s, nst_s, num_qubits_s}
            );
            if (!res.correlator_ab_src_t_j.empty()) {
                std::memcpy(
                    corr_arr.mutable_data(),
                    res.correlator_ab_src_t_j.data(),
                    res.correlator_ab_src_t_j.size() * sizeof(std::complex<double>)
                );
            }

            py::dict d;
            d["e0"] = res.e0;
            d["gs_half_cut_entropy"] = res.gs_half_cut_entropy;
            d["gs_disentangle_moves"] = res.gs_disentangle_moves;
            d["gs_num_clifford_gates"] = res.gs_num_clifford_gates;
            d["max_dyn_entropy"] = res.max_dyn_entropy;
            d["max_trunc_weight"] = res.max_trunc_weight;
            d["correlator"] = corr_arr;
            return d;
        },
        py::arg("h_x"),
        py::arg("h_z"),
        py::arg("h_s"),
        py::arg("h_w"),
        py::arg("p_x"),
        py::arg("p_z"),
        py::arg("p_s"),
        py::arg("p_w"),
        py::arg("pauli_site_coeffs"),
        py::arg("source_sites"),
        py::arg("chi_gs") = 24,
        py::arg("chi_dyn") = 32,
        py::arg("dt_meV_inv") = 0.08,
        py::arg("n_steps") = 125,
        py::arg("krylov_dim") = 18,
        py::arg("gs_sweeps") = 10,
        py::arg("gs_polish_sweeps") = 2,
        py::arg("gs_trials") = 2,
        py::arg("gs_mode") = 2,
        py::arg("seed") = 42ULL
    );

    // ========================================================================
    // Loudon-Fleury Magnetic Raman & Kramers-Heisenberg / UCL Core-Hole RIXS
    // ========================================================================
    m.def(
        "run_pauli_operator_lanczos_spectrum_cpp",
        [](
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> h_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> op_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> opi_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> opi_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> opi_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> opi_w,
            int n_krylov,
            uint64_t seed
        ) {
            if (h_x.ndim() != 2) throw std::invalid_argument("h_x must be a 2D uint8 array (M, P).");
            const int m_h = static_cast<int>(h_x.shape(0));
            const int p = static_cast<int>(h_x.shape(1));
            const int m_o = (op_x.ndim() == 2) ? static_cast<int>(op_x.shape(0)) : 0;
            const int m_oi = (opi_x.ndim() == 2) ? static_cast<int>(opi_x.shape(0)) : 0;

            equipoise::BitPackedPauliSumCpp h_phys = equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                p, h_x.data(), h_z.data(), h_s.data(), h_w.data(), m_h
            );
            equipoise::BitPackedPauliSumCpp op_phys =
                (m_o > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, op_x.data(), op_z.data(), op_s.data(), op_w.data(), m_o
                      )
                    : equipoise::BitPackedPauliSumCpp(p);
            equipoise::BitPackedPauliSumCpp op_im_phys =
                (m_oi > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, opi_x.data(), opi_z.data(), opi_s.data(), opi_w.data(), m_oi
                      )
                    : equipoise::BitPackedPauliSumCpp(p);

            equipoise::rixs_raman_detail::PauliOperatorLanczosOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::rixs_raman_detail::run_pauli_operator_lanczos_spectrum_impl(
                    h_phys, op_phys, op_im_phys, n_krylov, seed
                );
            }
            py::dict d;
            d["e0"] = res.e0;
            d["gs_degeneracy"] = res.gs_degeneracy;
            d["elastic_weight"] = res.elastic_weight;
            d["inelastic_total_weight"] = res.inelastic_total_weight;
            d["poles_meV"] = res.poles_meV;
            d["weights"] = res.weights;
            return d;
        },
        py::arg("h_x"),
        py::arg("h_z"),
        py::arg("h_s"),
        py::arg("h_w"),
        py::arg("op_x"),
        py::arg("op_z"),
        py::arg("op_s"),
        py::arg("op_w"),
        py::arg("opi_x"),
        py::arg("opi_z"),
        py::arg("opi_s"),
        py::arg("opi_w"),
        py::arg("n_krylov") = 140,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_camps_pauli_operator_chebyshev_cpp",
        [](
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> h_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> p_s_arr,
            py::array_t<double, py::array::c_style | py::array::forcecast> p_w,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> op_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> op_w,
            int chi_gs,
            int chi_dyn,
            int n_cheb,
            int gs_sweeps,
            int gs_polish_sweeps,
            int gs_trials,
            int gs_mode,
            int n_fit_sweeps,
            uint64_t seed
        ) {
            if (h_x.ndim() != 2) throw std::invalid_argument("h_x must be a 2D uint8 array (M, P).");
            const int m_h = static_cast<int>(h_x.shape(0));
            const int p = static_cast<int>(h_x.shape(1));
            const int m_p = (p_x.ndim() == 2) ? static_cast<int>(p_x.shape(0)) : 0;
            const int m_o = (op_x.ndim() == 2) ? static_cast<int>(op_x.shape(0)) : 0;

            equipoise::BitPackedPauliSumCpp h_phys = equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                p, h_x.data(), h_z.data(), h_s.data(), h_w.data(), m_h
            );
            equipoise::BitPackedPauliSumCpp stab_phys =
                (m_p > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, p_x.data(), p_z.data(), p_s_arr.data(), p_w.data(), m_p
                      )
                    : equipoise::BitPackedPauliSumCpp(p);
            equipoise::BitPackedPauliSumCpp op_phys =
                (m_o > 0)
                    ? equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                          p, op_x.data(), op_z.data(), op_s.data(), op_w.data(), m_o
                      )
                    : equipoise::BitPackedPauliSumCpp(p);

            equipoise::rixs_raman_detail::CampsOperatorChebyshevOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::rixs_raman_detail::run_camps_pauli_operator_chebyshev_impl(
                    h_phys, stab_phys, op_phys, chi_gs, chi_dyn, n_cheb,
                    gs_sweeps, gs_polish_sweeps, gs_trials, gs_mode, n_fit_sweeps, seed
                );
            }
            py::dict d;
            d["e0"] = res.e0;
            d["e_weyl_upper"] = res.e_weyl_upper;
            d["a_scale"] = res.a_scale;
            d["b_shift"] = res.b_shift;
            d["gs_half_cut_entropy"] = res.gs_half_cut_entropy;
            d["gs_disentangle_moves"] = res.gs_disentangle_moves;
            d["gs_num_clifford_gates"] = res.gs_num_clifford_gates;
            d["elastic_mean"] = res.elastic_mean;
            d["inelastic_static_weight"] = res.inelastic_static_weight;
            d["max_dyn_entropy"] = res.max_dyn_entropy;
            d["max_trunc_weight"] = res.max_trunc_weight;
            d["max_doubling_audit_error"] = res.max_doubling_audit_error;
            d["moments"] = res.moments;
            return d;
        },
        py::arg("h_x"),
        py::arg("h_z"),
        py::arg("h_s"),
        py::arg("h_w"),
        py::arg("p_x"),
        py::arg("p_z"),
        py::arg("p_s_arr"),
        py::arg("p_w"),
        py::arg("op_x"),
        py::arg("op_z"),
        py::arg("op_s"),
        py::arg("op_w"),
        py::arg("chi_gs") = 24,
        py::arg("chi_dyn") = 32,
        py::arg("n_cheb") = 120,
        py::arg("gs_sweeps") = 10,
        py::arg("gs_polish_sweeps") = 2,
        py::arg("gs_trials") = 2,
        py::arg("gs_mode") = 2,
        py::arg("n_fit_sweeps") = 2,
        py::arg("seed") = 42ULL
    );

    m.def(
        "run_kramers_heisenberg_rixs_ed_cpp",
        [](
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_x,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_z,
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast> h_s,
            py::array_t<double, py::array::c_style | py::array::forcecast> h_w,
            const std::vector<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>& vx_list,
            const std::vector<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>& vz_list,
            const std::vector<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>& vs_list,
            const std::vector<py::array_t<double, py::array::c_style | py::array::forcecast>>& vw_list,
            const Eigen::Ref<const equipoise::rixs_raman_detail::RowMajorMatcd>& q_exp_minus_iqr,
            const Eigen::Ref<const Eigen::VectorXd>& omega_in_grid,
            const Eigen::Ref<const Eigen::VectorXd>& omega_loss_grid,
            double gamma_core_meV,
            double eta_loss_meV,
            std::complex<double> w_sc_pol,
            const std::vector<std::complex<double>>& w_nsc_vec,
            double xas_in_weight_sq,
            int n_krylov,
            uint64_t seed
        ) {
            if (h_x.ndim() != 2) throw std::invalid_argument("h_x must be a 2D uint8 array (M, P).");
            const int m_h = static_cast<int>(h_x.shape(0));
            const int p = static_cast<int>(h_x.shape(1));
            if (static_cast<int>(vx_list.size()) != p || w_nsc_vec.size() != 3) {
                throw std::invalid_argument("vx_list length must equal P and w_nsc_vec must have length 3.");
            }

            equipoise::BitPackedPauliSumCpp h_phys = equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                p, h_x.data(), h_z.data(), h_s.data(), h_w.data(), m_h
            );
            std::vector<equipoise::BitPackedPauliSumCpp> v_core_by_site;
            v_core_by_site.reserve(static_cast<size_t>(p));
            for (int j = 0; j < p; ++j) {
                const auto& vx = vx_list[static_cast<size_t>(j)];
                const int m_v = (vx.ndim() == 2) ? static_cast<int>(vx.shape(0)) : 0;
                if (m_v > 0) {
                    v_core_by_site.push_back(
                        equipoise::detail_graph_camps::build_bitpacked_from_dense_u8(
                            p,
                            vx.data(),
                            vz_list[static_cast<size_t>(j)].data(),
                            vs_list[static_cast<size_t>(j)].data(),
                            vw_list[static_cast<size_t>(j)].data(),
                            m_v
                        )
                    );
                } else {
                    v_core_by_site.emplace_back(p);
                }
            }
            const std::array<std::complex<double>, 3> wnsc{{w_nsc_vec[0], w_nsc_vec[1], w_nsc_vec[2]}};

            equipoise::rixs_raman_detail::KramersHeisenbergRixsCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::rixs_raman_detail::run_kramers_heisenberg_rixs_ed_impl(
                    h_phys, v_core_by_site, q_exp_minus_iqr, omega_in_grid, omega_loss_grid,
                    gamma_core_meV, eta_loss_meV, w_sc_pol, wnsc, xas_in_weight_sq, n_krylov, seed
                );
            }
            const py::ssize_t nq_s = static_cast<py::ssize_t>(q_exp_minus_iqr.rows());
            const py::ssize_t nwin_s = static_cast<py::ssize_t>(omega_in_grid.size());
            const py::ssize_t nwl_s = static_cast<py::ssize_t>(omega_loss_grid.size());
            auto make_arr = [&](const std::vector<double>& src) {
                py::array_t<double> arr({nq_s, nwin_s, nwl_s});
                if (!src.empty()) {
                    std::memcpy(arr.mutable_data(), src.data(), src.size() * sizeof(double));
                }
                return arr;
            };
            py::dict d;
            d["e0"] = res.e0;
            d["gs_degeneracy"] = res.gs_degeneracy;
            d["xas_intensity"] = res.xas_intensity;
            d["elastic_q_win"] = res.elastic_q_win;
            d["rixs_total"] = make_arr(res.rixs_total_q_win_w);
            d["rixs_sc"] = make_arr(res.rixs_sc_q_win_w);
            d["rixs_nsc"] = make_arr(res.rixs_nsc_q_win_w);
            return d;
        },
        py::arg("h_x"),
        py::arg("h_z"),
        py::arg("h_s"),
        py::arg("h_w"),
        py::arg("vx_list"),
        py::arg("vz_list"),
        py::arg("vs_list"),
        py::arg("vw_list"),
        py::arg("q_exp_minus_iqr"),
        py::arg("omega_in_grid"),
        py::arg("omega_loss_grid"),
        py::arg("gamma_core_meV") = 5.0,
        py::arg("eta_loss_meV") = 0.18,
        py::arg("w_sc_pol") = std::complex<double>(1.0, 0.0),
        py::arg("w_nsc_vec") = std::vector<std::complex<double>>(3, std::complex<double>(0.0, 0.0)),
        py::arg("xas_in_weight_sq") = 1.25,
        py::arg("n_krylov") = 120,
        py::arg("seed") = 42ULL
    );

    m.def(
        "compute_sdw_lindhard_rpa_cpp",
        [](
            const py::array_t<double, py::array::c_style | py::array::forcecast>& xi_up,
            const py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>& evecs_up,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& xi_dn,
            const py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>& evecs_dn,
            const std::vector<int>& nk3,
            const std::vector<std::array<int, 3>>& q_shifts,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& u_spin,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& u_charge,
            double kT,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& omegas_arr,
            double eta,
            bool include_static
        ) {
            if (nk3.size() != 3 || nk3[0] < 1 || nk3[1] < 1 || nk3[2] < 1) {
                throw std::invalid_argument("nk3 must be 3 positive integers.");
            }
            const int n1 = nk3[0];
            const int n2 = nk3[1];
            const int n3 = nk3[2];
            const py::ssize_t nk = static_cast<py::ssize_t>(n1) * n2 * n3;
            if (xi_up.ndim() != 2 || xi_dn.ndim() != 2 || xi_up.shape(0) != nk || xi_dn.shape(0) != nk) {
                throw std::invalid_argument("xi_up and xi_dn must be 2D arrays of shape (n1*n2*n3, M_orb).");
            }
            const int m_orb = static_cast<int>(xi_up.shape(1));
            if (xi_dn.shape(1) != m_orb) {
                throw std::invalid_argument("xi_up and xi_dn orbital dimensions must match.");
            }
            if (evecs_up.ndim() != 3 || evecs_dn.ndim() != 3 ||
                evecs_up.shape(0) != nk || evecs_dn.shape(0) != nk ||
                evecs_up.shape(1) != m_orb || evecs_up.shape(2) != m_orb ||
                evecs_dn.shape(1) != m_orb || evecs_dn.shape(2) != m_orb) {
                throw std::invalid_argument("evecs_up and evecs_dn must have shape (N_k, M_orb, M_orb).");
            }
            if (pair_first.size() != pair_second.size() || pair_first.empty()) {
                throw std::invalid_argument("pair_first and pair_second must have equal non-zero length.");
            }
            const py::ssize_t p_s = static_cast<py::ssize_t>(pair_first.size());
            for (std::size_t i = 0; i < pair_first.size(); ++i) {
                if (pair_first[i] < 0 || pair_first[i] >= m_orb || pair_second[i] < 0 || pair_second[i] >= m_orb) {
                    throw std::invalid_argument("pair_first/pair_second index out of range [0, M_orb).");
                }
            }
            if (u_spin.ndim() != 2 || u_charge.ndim() != 2 ||
                u_spin.shape(0) != p_s || u_spin.shape(1) != p_s ||
                u_charge.shape(0) != p_s || u_charge.shape(1) != p_s) {
                throw std::invalid_argument("u_spin and u_charge must have shape (P, P).");
            }

            equipoise::rpa_detail::RowMatXd u_s_mat(p_s, p_s);
            equipoise::rpa_detail::RowMatXd u_c_mat(p_s, p_s);
            std::memcpy(u_s_mat.data(), u_spin.data(), static_cast<std::size_t>(p_s * p_s) * sizeof(double));
            std::memcpy(u_c_mat.data(), u_charge.data(), static_cast<std::size_t>(p_s * p_s) * sizeof(double));

            std::vector<double> omegas_vec(static_cast<std::size_t>(omegas_arr.size()));
            if (!omegas_vec.empty()) {
                std::memcpy(omegas_vec.data(), omegas_arr.data(), omegas_vec.size() * sizeof(double));
            }

            equipoise::sdw_rpa_detail::SdwLindhardRpaCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::sdw_rpa_detail::compute_sdw_lindhard_rpa_impl(
                    n1,
                    n2,
                    n3,
                    m_orb,
                    xi_up.data(),
                    evecs_up.data(),
                    xi_dn.data(),
                    evecs_dn.data(),
                    q_shifts,
                    pair_first,
                    pair_second,
                    u_s_mat,
                    u_c_mat,
                    kT,
                    omegas_vec,
                    eta,
                    include_static
                );
            }

            const py::ssize_t n_uq_s = static_cast<py::ssize_t>(q_shifts.size());
            const py::ssize_t n_w_s = static_cast<py::ssize_t>(omegas_vec.size());
            auto make_4d = [&](const std::vector<std::complex<double>>& src) {
                py::array_t<std::complex<double>> arr({n_uq_s, n_w_s, p_s, p_s});
                if (!src.empty()) {
                    std::memcpy(arr.mutable_data(), src.data(), src.size() * sizeof(std::complex<double>));
                }
                return arr;
            };
            auto make_3d = [&](const std::vector<std::complex<double>>& src) {
                py::array_t<std::complex<double>> arr({n_uq_s, p_s, p_s});
                if (!src.empty()) {
                    std::memcpy(arr.mutable_data(), src.data(), src.size() * sizeof(std::complex<double>));
                }
                return arr;
            };

            py::dict d;
            d["rpa_pm"] = make_4d(res.rpa_pm);
            d["rpa_mp"] = make_4d(res.rpa_mp);
            d["bare_pm"] = make_4d(res.bare_pm);
            d["bare_mp"] = make_4d(res.bare_mp);
            d["rpa_zz"] = make_4d(res.rpa_zz);
            d["rpa_cc"] = make_4d(res.rpa_cc);
            if (include_static) {
                d["chi0_pm_static"] = make_3d(res.chi0_pm_static);
                d["chi0_uu_static"] = make_3d(res.chi0_uu_static);
                d["chi0_dd_static"] = make_3d(res.chi0_dd_static);
            }
            return d;
        },
        py::arg("xi_up"),
        py::arg("evecs_up"),
        py::arg("xi_dn"),
        py::arg("evecs_dn"),
        py::arg("nk3"),
        py::arg("q_shifts"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("u_spin"),
        py::arg("u_charge"),
        py::arg("kT"),
        py::arg("omegas"),
        py::arg("eta") = 0.05,
        py::arg("include_static") = true
    );

    m.def(
        "run_sse_qmc_cpp",
        [](
            int num_sites,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& bond_u,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& bond_v,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& bond_dr,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& weights_6,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& p_exit,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& sublattice_signs,
            double total_c_shift,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& betas_arr,
            int n_therm,
            int n_sweeps,
            int n_bins,
            const py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>& q_exp_minus_iqr,
            int n_matsubara,
            int tau_samples,
            uint64_t seed
        ) {
            if (num_sites < 2) {
                throw std::invalid_argument("run_sse_qmc_cpp requires num_sites >= 2.");
            }
            if (bond_u.ndim() != 1 || bond_v.ndim() != 1 || bond_u.shape(0) != bond_v.shape(0) || bond_u.shape(0) < 1) {
                throw std::invalid_argument("bond_u and bond_v must be non-empty 1D arrays of equal length.");
            }
            const int n_bonds = static_cast<int>(bond_u.shape(0));
            if (bond_dr.ndim() != 2 || bond_dr.shape(0) != n_bonds || bond_dr.shape(1) != 3) {
                throw std::invalid_argument("bond_dr must have shape (N_b, 3).");
            }
            if (weights_6.ndim() != 2 || weights_6.shape(0) != n_bonds || weights_6.shape(1) != 6) {
                throw std::invalid_argument("weights_6 must have shape (N_b, 6).");
            }
            if (p_exit.ndim() != 4 || p_exit.shape(0) != n_bonds || p_exit.shape(1) != 6 || p_exit.shape(2) != 4 || p_exit.shape(3) != 4) {
                throw std::invalid_argument("p_exit must have shape (N_b, 6, 4, 4).");
            }
            if (sublattice_signs.ndim() != 1 || sublattice_signs.shape(0) != num_sites) {
                throw std::invalid_argument("sublattice_signs must have length num_sites.");
            }
            for (int b = 0; b < n_bonds; ++b) {
                if (bond_u.data()[b] < 0 || bond_u.data()[b] >= num_sites ||
                    bond_v.data()[b] < 0 || bond_v.data()[b] >= num_sites) {
                    throw std::invalid_argument("bond endpoint out of range [0, num_sites).");
                }
            }
            if (q_exp_minus_iqr.ndim() != 2 || (q_exp_minus_iqr.shape(0) > 0 && q_exp_minus_iqr.shape(1) != num_sites)) {
                throw std::invalid_argument("q_exp_minus_iqr must have shape (N_q, num_sites).");
            }
            const int n_q = static_cast<int>(q_exp_minus_iqr.shape(0));
            const int n_wm = std::max(0, n_matsubara);
            const int nb = std::max(2, n_bins);

            std::vector<double> betas_vec(static_cast<std::size_t>(betas_arr.size()));
            if (betas_vec.empty()) {
                throw std::invalid_argument("betas must be non-empty.");
            }
            std::memcpy(betas_vec.data(), betas_arr.data(), betas_vec.size() * sizeof(double));

            equipoise::sse_qmc_detail::SseQmcCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::sse_qmc_detail::run_sse_qmc_impl(
                    num_sites,
                    n_bonds,
                    bond_u.data(),
                    bond_v.data(),
                    bond_dr.data(),
                    weights_6.data(),
                    p_exit.data(),
                    sublattice_signs.data(),
                    total_c_shift,
                    betas_vec,
                    std::max(10, n_therm),
                    std::max(nb, n_sweeps),
                    nb,
                    n_q,
                    (n_q > 0) ? q_exp_minus_iqr.data() : nullptr,
                    n_wm,
                    std::max(1, tau_samples),
                    seed
                );
            }

            const py::ssize_t nt_s = static_cast<py::ssize_t>(betas_vec.size());
            const py::ssize_t nb_s = static_cast<py::ssize_t>(nb);
            const py::ssize_t nq_s = static_cast<py::ssize_t>(n_q);
            const py::ssize_t nwm_s = static_cast<py::ssize_t>(n_wm);
            const py::ssize_t nbond_s = static_cast<py::ssize_t>(n_bonds);

            auto make_2d_f = [&](const std::vector<double>& src) {
                py::array_t<double> arr({nt_s, nb_s});
                std::memcpy(arr.mutable_data(), src.data(), src.size() * sizeof(double));
                return arr;
            };

            py::dict d;
            d["bin_n"] = make_2d_f(res.bin_n);
            d["bin_n2"] = make_2d_f(res.bin_n2);
            d["bin_mz"] = make_2d_f(res.bin_mz);
            d["bin_mz2"] = make_2d_f(res.bin_mz2);
            d["bin_stag_eq"] = make_2d_f(res.bin_stag_eq);
            d["bin_stag_chi"] = make_2d_f(res.bin_stag_chi);
            d["bin_perp_stag_chi"] = make_2d_f(res.bin_perp_stag_chi);
            d["bin_perp_unif_chi"] = make_2d_f(res.bin_perp_unif_chi);
            {
                py::array_t<double> arr_j2({nt_s, nb_s, py::ssize_t{3}});
                std::memcpy(arr_j2.mutable_data(), res.bin_j2.data(), res.bin_j2.size() * sizeof(double));
                d["bin_j2"] = arr_j2;
            }
            d["cutoff_L"] = res.cutoff_L;
            d["bounce_rate"] = res.bounce_rate;
            if (n_q > 0) {
                py::array_t<double> arr_sq({nt_s, nb_s, nq_s});
                std::memcpy(arr_sq.mutable_data(), res.bin_sq_eq.data(), res.bin_sq_eq.size() * sizeof(double));
                d["bin_sq_eq"] = arr_sq;

                py::array_t<double> arr_pq({nt_s, nb_s, nq_s});
                std::memcpy(arr_pq.mutable_data(), res.bin_perp_chi_q.data(), res.bin_perp_chi_q.size() * sizeof(double));
                d["bin_perp_chi_q"] = arr_pq;
                if (n_wm > 0) {
                    py::array_t<double> arr_chi({nt_s, nb_s, nq_s, nwm_s});
                    std::memcpy(arr_chi.mutable_data(), res.bin_chi_iw.data(), res.bin_chi_iw.size() * sizeof(double));
                    d["bin_chi_iw"] = arr_chi;

                    py::array_t<std::complex<double>> arr_mq({nt_s, nb_s, nq_s});
                    std::memcpy(arr_mq.mutable_data(), res.bin_mq_mean.data(), res.bin_mq_mean.size() * sizeof(std::complex<double>));
                    d["bin_mq_mean"] = arr_mq;

                    py::array_t<double> arr_noff({nt_s, nb_s, nbond_s});
                    std::memcpy(arr_noff.mutable_data(), res.bin_noff_bond.data(), res.bin_noff_bond.size() * sizeof(double));
                    d["bin_noff_bond"] = arr_noff;
                }
            }
            return d;
        },
        py::arg("num_sites"),
        py::arg("bond_u"),
        py::arg("bond_v"),
        py::arg("bond_dr"),
        py::arg("weights_6"),
        py::arg("p_exit"),
        py::arg("sublattice_signs"),
        py::arg("total_c_shift"),
        py::arg("betas"),
        py::arg("n_therm") = 800,
        py::arg("n_sweeps") = 2400,
        py::arg("n_bins") = 10,
        py::arg("q_exp_minus_iqr"),
        py::arg("n_matsubara") = 0,
        py::arg("tau_samples") = 4,
        py::arg("seed") = 42ULL
    );

    m.def(
        "apply_tj_hamiltonian_cpp",
        [](
            int n_sites,
            int n_up,
            int n_down,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& hop_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& hop_amps,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& exch_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& exch_amps,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& dens_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& dens_amps,
            double alpha_nn,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& three_triples,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& three_amps,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& site_potentials,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& site_hz,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& vec_in
        ) {
            if (hop_bonds.ndim() != 2 || hop_bonds.shape(1) != 2 || hop_bonds.shape(0) != hop_amps.size()) {
                throw std::invalid_argument("hop_bonds/hop_amps shape mismatch.");
            }
            if (exch_bonds.ndim() != 2 || exch_bonds.shape(1) != 2 || exch_bonds.shape(0) != exch_amps.size()) {
                throw std::invalid_argument("exch_bonds/exch_amps shape mismatch.");
            }
            if (dens_bonds.ndim() != 2 || dens_bonds.shape(1) != 2 || dens_bonds.shape(0) != dens_amps.size()) {
                throw std::invalid_argument("dens_bonds/dens_amps shape mismatch.");
            }
            if (three_triples.ndim() != 2 || three_triples.shape(1) != 3 || three_triples.shape(0) != three_amps.size()) {
                throw std::invalid_argument("three_triples/three_amps shape mismatch.");
            }
            if (site_potentials.size() != n_sites || site_hz.size() != n_sites) {
                throw std::invalid_argument("site_potentials/site_hz must have length n_sites.");
            }
            equipoise::tj_detail::TJSectorOperatorCpp op(
                n_sites, n_up, n_down,
                static_cast<int>(hop_amps.size()), hop_bonds.data(), hop_amps.data(),
                static_cast<int>(exch_amps.size()), exch_bonds.data(), exch_amps.data(),
                static_cast<int>(dens_amps.size()), dens_bonds.data(), dens_amps.data(),
                alpha_nn,
                static_cast<int>(three_amps.size()), three_triples.data(), three_amps.data(),
                site_potentials.data(), site_hz.data()
            );
            if (vec_in.size() != op.dim) {
                throw std::invalid_argument("vec_in length does not match t-J sector dimension.");
            }
            py::array_t<double> out({static_cast<py::ssize_t>(op.dim)});
            {
                py::gil_scoped_release release;
                op.apply(vec_in.data(), out.mutable_data());
            }
            return out;
        }
    );

    m.def(
        "solve_tj_lanczos_ed_cpp",
        [](
            int n_sites,
            int n_up,
            int n_down,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& hop_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& hop_amps,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& exch_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& exch_amps,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& dens_bonds,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& dens_amps,
            double alpha_nn,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& three_triples,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& three_amps,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& site_potentials,
            const py::array_t<double, py::array::c_style | py::array::forcecast>& site_hz,
            const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& pair_bonds,
            bool compute_gap,
            int max_iter,
            double tol,
            int seed
        ) {
            if (hop_bonds.ndim() != 2 || hop_bonds.shape(1) != 2 || hop_bonds.shape(0) != hop_amps.size()) {
                throw std::invalid_argument("hop_bonds/hop_amps shape mismatch.");
            }
            if (exch_bonds.ndim() != 2 || exch_bonds.shape(1) != 2 || exch_bonds.shape(0) != exch_amps.size()) {
                throw std::invalid_argument("exch_bonds/exch_amps shape mismatch.");
            }
            if (dens_bonds.ndim() != 2 || dens_bonds.shape(1) != 2 || dens_bonds.shape(0) != dens_amps.size()) {
                throw std::invalid_argument("dens_bonds/dens_amps shape mismatch.");
            }
            if (three_triples.ndim() != 2 || three_triples.shape(1) != 3 || three_triples.shape(0) != three_amps.size()) {
                throw std::invalid_argument("three_triples/three_amps shape mismatch.");
            }
            if (pair_bonds.ndim() != 2 || pair_bonds.shape(1) != 2) {
                throw std::invalid_argument("pair_bonds must have shape (N_pair, 2).");
            }
            if (site_potentials.size() != n_sites || site_hz.size() != n_sites) {
                throw std::invalid_argument("site_potentials/site_hz must have length n_sites.");
            }
            equipoise::tj_detail::TJLanczosCppOut res;
            {
                py::gil_scoped_release release;
                equipoise::tj_detail::TJSectorOperatorCpp op(
                    n_sites, n_up, n_down,
                    static_cast<int>(hop_amps.size()), hop_bonds.data(), hop_amps.data(),
                    static_cast<int>(exch_amps.size()), exch_bonds.data(), exch_amps.data(),
                    static_cast<int>(dens_amps.size()), dens_bonds.data(), dens_amps.data(),
                    alpha_nn,
                    static_cast<int>(three_amps.size()), three_triples.data(), three_amps.data(),
                    site_potentials.data(), site_hz.data()
                );
                res = equipoise::tj_detail::solve_tj_lanczos_ed_impl(
                    op, static_cast<int>(pair_bonds.shape(0)), pair_bonds.data(), compute_gap, max_iter, tol, seed
                );
            }
            py::dict d;
            d["energy"] = res.energy;
            d["energy_variance"] = res.energy_variance;
            d["has_intra_gap"] = res.has_intra_gap;
            d["intra_gap"] = res.intra_gap;
            d["lanczos_iters"] = res.lanczos_iters;
            d["site_density"] = res.site_density;
            d["site_sz"] = res.site_sz;
            d["spin_zz_matrix"] = res.spin_zz_matrix;
            d["spin_corr_matrix"] = res.spin_corr_matrix;
            d["hole_corr_matrix"] = res.hole_corr_matrix;
            d["one_rdm_up"] = res.one_rdm_up;
            d["one_rdm_dn"] = res.one_rdm_dn;
            d["pair_gram_raw"] = res.pair_gram_raw;
            d["half_cut_entropy"] = res.half_cut_entropy;
            return d;
        }
    );

    m.def(
        "run_real_fsa_dmrg_cpp",
        [](
            const py::sequence& mpo_opt_seq,
            const py::sequence& mpo_phys_seq,
            const py::sequence& init_trials_seq,
            int chi_max,
            int n_sweeps,
            double mixer_noise,
            bool compute_variance,
            int seed
        ) {
            (void)seed;
            const int ns = static_cast<int>(py::len(mpo_opt_seq));
            if (ns < 2 || static_cast<int>(py::len(mpo_phys_seq)) != ns) {
                throw std::invalid_argument("mpo_opt_seq and mpo_phys_seq must have equal length >= 2.");
            }
            equipoise::tj_detail::RealFsaMpo mpo_opt;
            equipoise::tj_detail::RealFsaMpo mpo_phys;
            mpo_opt.sites.reserve(static_cast<std::size_t>(ns));
            mpo_phys.sites.reserve(static_cast<std::size_t>(ns));
            int d_loc = 0;
            for (int k = 0; k < ns; ++k) {
                py::array_t<double, py::array::c_style | py::array::forcecast> wo = py::cast<py::array>(mpo_opt_seq[k]);
                py::array_t<double, py::array::c_style | py::array::forcecast> wp = py::cast<py::array>(mpo_phys_seq[k]);
                if (wo.ndim() != 4 || wp.ndim() != 4 || wo.shape(1) != wo.shape(2) || wp.shape(1) != wp.shape(2)) {
                    throw std::invalid_argument("Expected 4D (dim_l, d, d, dim_r) real MPO tensors.");
                }
                if (k == 0) d_loc = static_cast<int>(wo.shape(1));
                mpo_opt.sites.push_back(
                    equipoise::tj_detail::dense_4d_to_sparse_fsa(
                        static_cast<int>(wo.shape(0)), d_loc, static_cast<int>(wo.shape(3)), wo.data()
                    )
                );
                mpo_phys.sites.push_back(
                    equipoise::tj_detail::dense_4d_to_sparse_fsa(
                        static_cast<int>(wp.shape(0)), d_loc, static_cast<int>(wp.shape(3)), wp.data()
                    )
                );
            }

            std::vector<std::vector<equipoise::tj_detail::RealSiteMps>> init_trials;
            for (auto tr_item : init_trials_seq) {
                py::sequence mps_seq = py::cast<py::sequence>(tr_item);
                if (static_cast<int>(py::len(mps_seq)) != ns) {
                    throw std::invalid_argument("Initial MPS length must equal MPO num_sites.");
                }
                std::vector<equipoise::tj_detail::RealSiteMps> mps_cpp(static_cast<std::size_t>(ns));
                for (int k = 0; k < ns; ++k) {
                    py::array_t<double, py::array::c_style | py::array::forcecast> ak = py::cast<py::array>(mps_seq[k]);
                    if (ak.ndim() != 3 || ak.shape(1) != d_loc) {
                        throw std::invalid_argument("Initial MPS site tensor must have shape (chi_l, d, chi_r).");
                    }
                    const int cl = static_cast<int>(ak.shape(0));
                    const int cr = static_cast<int>(ak.shape(2));
                    mps_cpp[static_cast<std::size_t>(k)].assign(static_cast<std::size_t>(d_loc), Eigen::MatrixXd(cl, cr));
                    for (int il = 0; il < cl; ++il) {
                        for (int s = 0; s < d_loc; ++s) {
                            const double* src = ak.data() + (static_cast<std::size_t>(il * d_loc + s) * static_cast<std::size_t>(cr));
                            for (int ir = 0; ir < cr; ++ir) {
                                mps_cpp[static_cast<std::size_t>(k)][static_cast<std::size_t>(s)](il, ir) = src[ir];
                            }
                        }
                    }
                }
                init_trials.push_back(std::move(mps_cpp));
            }

            equipoise::tj_detail::RealFsaDmrgCppOut res;
            {
                py::gil_scoped_release release;
                res = equipoise::tj_detail::run_real_fsa_dmrg_impl(
                    mpo_opt, mpo_phys, init_trials, chi_max, n_sweeps, mixer_noise, compute_variance
                );
            }

            py::list mps_py;
            for (int k = 0; k < ns; ++k) {
                const auto& site_m = res.best_mps[static_cast<std::size_t>(k)];
                const int cl = static_cast<int>(site_m[0].rows());
                const int cr = static_cast<int>(site_m[0].cols());
                py::array_t<double> arr({static_cast<py::ssize_t>(cl), static_cast<py::ssize_t>(d_loc), static_cast<py::ssize_t>(cr)});
                double* dst_base = arr.mutable_data();
                for (int il = 0; il < cl; ++il) {
                    for (int s = 0; s < d_loc; ++s) {
                        double* dst = dst_base + (static_cast<std::size_t>(il * d_loc + s) * static_cast<std::size_t>(cr));
                        for (int ir = 0; ir < cr; ++ir) {
                            dst[ir] = site_m[static_cast<std::size_t>(s)](il, ir);
                        }
                    }
                }
                mps_py.append(std::move(arr));
            }
            py::dict out;
            out["mps_tensors"] = mps_py;
            out["energy"] = res.energy;
            out["energy_variance"] = res.energy_variance;
            out["sweep_energies"] = res.sweep_energies;
            out["max_bond_dim_used"] = res.max_bond_dim_used;
            return out;
        }
    );

    // Superconducting ordered-state (T < T_inst) Nambu-BdG & Gor'kov spin response
    m.def(
        "evaluate_nambu_bdg_mesh_cpp",
        [](
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> h_k_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> delta_k_arr,
            double mu,
            double kT
        ) {
            if (h_k_arr.ndim() != 4 || delta_k_arr.ndim() != 4) {
                throw std::invalid_argument("h_k and delta_k must be 4D (n1, n2, n_orb, n_orb).");
            }
            const int n1 = static_cast<int>(h_k_arr.shape(0));
            const int n2 = static_cast<int>(h_k_arr.shape(1));
            const int n_orb = static_cast<int>(h_k_arr.shape(2));
            if (h_k_arr.shape(3) != n_orb || delta_k_arr.shape(0) != n1 || delta_k_arr.shape(1) != n2
                || delta_k_arr.shape(2) != n_orb || delta_k_arr.shape(3) != n_orb) {
                throw std::invalid_argument("h_k and delta_k shapes must match (n1, n2, n_orb, n_orb).");
            }
            const auto* h_ptr = h_k_arr.data();
            const auto* d_ptr = delta_k_arr.data();
            equipoise::NambuBdgMeshCppResult res;
            {
                py::gil_scoped_release release;
                res = equipoise::evaluate_nambu_bdg_mesh_cpp(n1, n2, n_orb, h_ptr, d_ptr, mu, kT);
            }
            const py::ssize_t s1 = static_cast<py::ssize_t>(n1);
            const py::ssize_t s2 = static_cast<py::ssize_t>(n2);
            const py::ssize_t sm = static_cast<py::ssize_t>(n_orb);
            const py::ssize_t snb = static_cast<py::ssize_t>(2 * n_orb);

            py::array_t<double> ev_py({s1, s2, snb});
            std::memcpy(ev_py.mutable_data(), res.evals.data(), res.evals.size() * sizeof(double));
            py::array_t<std::complex<double>> u_py({s1, s2, sm, snb});
            std::memcpy(u_py.mutable_data(), res.u_mat.data(), res.u_mat.size() * sizeof(std::complex<double>));
            py::array_t<std::complex<double>> v_py({s1, s2, sm, snb});
            std::memcpy(v_py.mutable_data(), res.v_mat.data(), res.v_mat.size() * sizeof(std::complex<double>));
            py::array_t<std::complex<double>> phi_py({s1, s2, sm, sm});
            std::memcpy(phi_py.mutable_data(), res.phi_k.data(), res.phi_k.size() * sizeof(std::complex<double>));
            py::array_t<double> occ_py({sm});
            std::memcpy(occ_py.mutable_data(), res.orbital_occupations.data(), res.orbital_occupations.size() * sizeof(double));

            py::dict out;
            out["evals"] = ev_py;
            out["u_mat"] = u_py;
            out["v_mat"] = v_py;
            out["phi_k"] = phi_py;
            out["orbital_occupations"] = occ_py;
            out["density"] = res.density;
            out["omega_kin_pair"] = res.omega_kin_pair;
            return out;
        },
        py::arg("h_k"),
        py::arg("delta_k"),
        py::arg("mu"),
        py::arg("kT")
    );

    m.def(
        "compute_nambu_spin_response_mesh_cpp",
        [](
            py::array_t<double, py::array::c_style | py::array::forcecast> evals_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> u_arr,
            py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> v_arr,
            const std::vector<int>& pair_first,
            const std::vector<int>& pair_second,
            double kT,
            double eta,
            bool kernel_is_gaussian,
            bool compute_x0,
            bool compute_y0,
            bool compute_y0_wide,
            const std::vector<int>& rep_q_indices,
            const std::vector<int>& orbit_offsets,
            const std::vector<int>& orbit_targets,
            const std::vector<uint8_t>& orbit_conj
        ) {
            if (evals_arr.ndim() != 3 || u_arr.ndim() != 4 || v_arr.ndim() != 4) {
                throw std::invalid_argument("Expected evals (n1,n2,2M) and u_mat/v_mat (n1,n2,M,2M).");
            }
            const int n1 = static_cast<int>(evals_arr.shape(0));
            const int n2 = static_cast<int>(evals_arr.shape(1));
            const int n_orb = static_cast<int>(u_arr.shape(2));
            const int nb = 2 * n_orb;
            if (evals_arr.shape(2) != nb || u_arr.shape(0) != n1 || u_arr.shape(1) != n2 || u_arr.shape(3) != nb
                || v_arr.shape(0) != n1 || v_arr.shape(1) != n2 || v_arr.shape(2) != n_orb || v_arr.shape(3) != nb) {
                throw std::invalid_argument("Shape mismatch in compute_nambu_spin_response_mesh_cpp.");
            }
            const int n_pairs = static_cast<int>(pair_first.size());
            if (static_cast<int>(pair_second.size()) != n_pairs || n_pairs < 1) {
                throw std::invalid_argument("pair_first and pair_second must have equal length >= 1.");
            }
            const double* ev_ptr = evals_arr.data();
            const auto* u_ptr = u_arr.data();
            const auto* v_ptr = v_arr.data();

            equipoise::ParticleHoleMeshCppResult res;
            {
                py::gil_scoped_release release;
                res = equipoise::compute_nambu_spin_response_mesh_cpp(
                    n1, n2, n_orb, n_pairs,
                    ev_ptr, u_ptr, v_ptr,
                    pair_first.data(), pair_second.data(),
                    kT, eta, kernel_is_gaussian,
                    compute_x0, compute_y0, compute_y0_wide,
                    rep_q_indices, orbit_offsets, orbit_targets, orbit_conj
                );
            }
            const py::ssize_t s1 = static_cast<py::ssize_t>(n1);
            const py::ssize_t s2 = static_cast<py::ssize_t>(n2);
            const py::ssize_t sp = static_cast<py::ssize_t>(n_pairs);

            auto wrap4 = [&](const std::vector<std::complex<double>>& vec) {
                py::array_t<std::complex<double>> a({s1, s2, sp, sp});
                if (!vec.empty()) std::memcpy(a.mutable_data(), vec.data(), vec.size() * sizeof(std::complex<double>));
                return a;
            };
            py::dict out;
            if (compute_x0) out["x0"] = wrap4(res.x0);
            if (compute_y0) out["y0"] = wrap4(res.y0);
            if (compute_y0_wide) out["y0_wide"] = wrap4(res.y0_wide);
            return out;
        },
        py::arg("evals"),
        py::arg("u_mat"),
        py::arg("v_mat"),
        py::arg("pair_first"),
        py::arg("pair_second"),
        py::arg("kT"),
        py::arg("eta"),
        py::arg("kernel_is_gaussian") = true,
        py::arg("compute_x0") = true,
        py::arg("compute_y0") = true,
        py::arg("compute_y0_wide") = false,
        py::arg("rep_q_indices"),
        py::arg("orbit_offsets"),
        py::arg("orbit_targets"),
        py::arg("orbit_conj")
    );

    // =========================================================================
    // Cluster Expansion Configurational Swap & Semi-Grand PT-MC (kamestm STM)
    // =========================================================================
    m.def(
        "run_configurational_mc_cpp",
        [](int n_sc,
           int n_cells,
           int m_max,
           double const_energy_eV,
           const Eigen::VectorXd& singlet_table_flat,
           const Eigen::VectorXi& pair_sites_flat,
           const Eigen::VectorXd& pair_tables_flat,
           const Eigen::VectorXi& s2p_offsets,
           const Eigen::VectorXi& s2p_pid,
           const Eigen::VectorXi& s2p_partner,
           const Eigen::VectorXi& s2p_side,
           const Eigen::VectorXi& tri_sites_flat,
           const Eigen::VectorXd& tri_tables_flat,
           const Eigen::VectorXi& s2t_offsets,
           const Eigen::VectorXi& s2t_tid,
           const Eigen::VectorXi& s2t_pos,
           const Eigen::VectorXi& s2t_other1,
           const Eigen::VectorXi& s2t_other2,
           const Eigen::VectorXi& active_sites,
           const Eigen::VectorXi& site_num_species,
           const Eigen::VectorXi& site_sublattice_id,
           int n_sublattices,
           const Eigen::VectorXi& sl_site_counts,
           const Eigen::VectorXi& occ_init,
           bool is_canonical,
           int n_elems,
           const Eigen::VectorXi& site_elem_to_code_flat,
           const Eigen::VectorXi& chan_bkt_a,
           const Eigen::VectorXi& chan_bkt_b,
           const Eigen::VectorXi& chan_elem_a,
           const Eigen::VectorXi& chan_elem_b,
           const Eigen::VectorXi& bkt_offsets,
           const Eigen::VectorXi& bkt_sites,
           const Eigen::VectorXd& temperatures_K,
           int n_equilibration_sweeps,
           int n_production_sweeps,
           int sample_interval_sweeps,
           int swap_interval_sweeps,
           bool enable_parallel_tempering,
           int n_jackknife_blocks,
           uint64_t master_seed,
           bool use_stm_wavefront,
           int n_threads) {
            equipoise::ConfigurationalMcCppResult r;
            {
                py::gil_scoped_release release;
                r = equipoise::run_configurational_mc_cpp(
                    n_sc, n_cells, m_max, const_energy_eV,
                    singlet_table_flat, pair_sites_flat, pair_tables_flat,
                    s2p_offsets, s2p_pid, s2p_partner, s2p_side,
                    tri_sites_flat, tri_tables_flat,
                    s2t_offsets, s2t_tid, s2t_pos, s2t_other1, s2t_other2,
                    active_sites, site_num_species, site_sublattice_id,
                    n_sublattices, sl_site_counts, occ_init,
                    is_canonical, n_elems, site_elem_to_code_flat,
                    chan_bkt_a, chan_bkt_b, chan_elem_a, chan_elem_b,
                    bkt_offsets, bkt_sites, temperatures_K,
                    n_equilibration_sweeps, n_production_sweeps,
                    sample_interval_sweeps, swap_interval_sweeps,
                    enable_parallel_tempering, n_jackknife_blocks,
                    master_seed, use_stm_wavefront, n_threads
                );
            }
            const py::ssize_t n_t = static_cast<py::ssize_t>(temperatures_K.size());
            const py::ssize_t n_sl = static_cast<py::ssize_t>(std::max(1, n_sublattices));
            const py::ssize_t mm = static_cast<py::ssize_t>(m_max);

            py::array_t<double> occ_mean({n_t, n_sl, mm});
            if (!r.sublattice_occ_mean_flat.empty()) {
                std::memcpy(occ_mean.mutable_data(), r.sublattice_occ_mean_flat.data(), r.sublattice_occ_mean_flat.size() * sizeof(double));
            }
            py::array_t<double> occ_sem({n_t, n_sl, mm});
            if (!r.sublattice_occ_sem_flat.empty()) {
                std::memcpy(occ_sem.mutable_data(), r.sublattice_occ_sem_flat.data(), r.sublattice_occ_sem_flat.size() * sizeof(double));
            }
            py::array_t<int32_t> final_occs({n_t, static_cast<py::ssize_t>(n_sc)});
            if (!r.final_occs_flat.empty()) {
                std::memcpy(final_occs.mutable_data(), r.final_occs_flat.data(), r.final_occs_flat.size() * sizeof(int32_t));
            }
            py::array_t<uint8_t> sampled_occs({n_t, static_cast<py::ssize_t>(r.n_snaps), static_cast<py::ssize_t>(n_sc)});
            if (!r.sampled_occs_flat.empty()) {
                std::memcpy(sampled_occs.mutable_data(), r.sampled_occs_flat.data(), r.sampled_occs_flat.size() * sizeof(uint8_t));
            }
            py::array_t<int32_t> lowest_occ({static_cast<py::ssize_t>(n_sc)});
            if (!r.lowest_occ.empty()) {
                std::memcpy(lowest_occ.mutable_data(), r.lowest_occ.data(), r.lowest_occ.size() * sizeof(int32_t));
            }

            py::dict out;
            out["mean_energy_eV_per_prim"] = r.mean_energy_eV_per_prim;
            out["energy_sem_eV_per_prim"] = r.energy_sem_eV_per_prim;
            out["heat_capacity_kB_per_prim"] = r.heat_capacity_kB_per_prim;
            out["acceptance_rate"] = r.acceptance_rate;
            out["replica_swap_acceptance_rate"] = r.replica_swap_acceptance_rate;
            out["energy_tau_int_sweeps"] = r.energy_tau_int_sweeps;
            out["sublattice_occ_mean"] = std::move(occ_mean);
            out["sublattice_occ_sem"] = std::move(occ_sem);
            out["final_occs"] = std::move(final_occs);
            out["sampled_occs"] = std::move(sampled_occs);
            out["lowest_occ"] = std::move(lowest_occ);
            out["lowest_energy_eV"] = r.lowest_energy_eV;
            out["max_energy_drift_eV"] = r.max_energy_drift_eV;
            out["stm_commits"] = r.stm_commits;
            out["elapsed_s"] = r.elapsed_s;
            return out;
        },
        py::arg("n_sc"),
        py::arg("n_cells"),
        py::arg("m_max"),
        py::arg("const_energy_eV"),
        py::arg("singlet_table_flat"),
        py::arg("pair_sites_flat"),
        py::arg("pair_tables_flat"),
        py::arg("s2p_offsets"),
        py::arg("s2p_pid"),
        py::arg("s2p_partner"),
        py::arg("s2p_side"),
        py::arg("tri_sites_flat"),
        py::arg("tri_tables_flat"),
        py::arg("s2t_offsets"),
        py::arg("s2t_tid"),
        py::arg("s2t_pos"),
        py::arg("s2t_other1"),
        py::arg("s2t_other2"),
        py::arg("active_sites"),
        py::arg("site_num_species"),
        py::arg("site_sublattice_id"),
        py::arg("n_sublattices"),
        py::arg("sl_site_counts"),
        py::arg("occ_init"),
        py::arg("is_canonical"),
        py::arg("n_elems"),
        py::arg("site_elem_to_code_flat"),
        py::arg("chan_bkt_a"),
        py::arg("chan_bkt_b"),
        py::arg("chan_elem_a"),
        py::arg("chan_elem_b"),
        py::arg("bkt_offsets"),
        py::arg("bkt_sites"),
        py::arg("temperatures_K"),
        py::arg("n_equilibration_sweeps"),
        py::arg("n_production_sweeps"),
        py::arg("sample_interval_sweeps"),
        py::arg("swap_interval_sweeps"),
        py::arg("enable_parallel_tempering"),
        py::arg("n_jackknife_blocks"),
        py::arg("master_seed"),
        py::arg("use_stm_wavefront") = true,
        py::arg("n_threads") = 0
    );
}
