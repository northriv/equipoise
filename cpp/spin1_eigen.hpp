// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// spin1_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for Generalized Local
// Hilbert Space (d = 3 Spin-1 qutrit) Bilinear-Biquadratic Haldane / AKLT Chains:
//   1. Bipartite (L_A, L_B) U(1)-Sector Block-Kronecker Matrix-Free Lanczos ED
//      (dim_sector <= 650,000, scaling to L = 14 Spin-1 sites in 3^14 = 4,782,969 space),
//   2. Sparse Finite-State-Automaton (FSA) Real MPO 2-Site DMRG / MPS with O(1)-channel
//      quadratic U(1) sector targeting and exact O(L) <H^2> - <H>^2 variance certificate,
//   3. Exact analytical chi = 2 / chi = 4 AKLT Valence-Bond-Solid MPS cross-validation,
//   4. den Nijs-Rommelse nonlocal string order O_str^z(i, j), Kennedy-Tasaki Spin-1/2
//      open-edge modes, and Pollmann-Berg-Turner-Oshikawa SPT entanglement spectrum,
//   5. Lock-free `kamestm` + `kamepoolalloc` cooperative parameter scanner (`scan_parameter_stm`).
#pragma once
#include "kame_concurrency.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "jkgamma_eigen.hpp"

namespace equipoise {

struct Spin1ObservablesCpp {
    int local_dim = 3;
    int num_sites = 0;
    std::string bc = "open";
    int64_t sector_dimension = 0;
    double energy = 0.0;
    double energy_per_spin = 0.0;
    double energy_per_bond = 0.0;
    double energy_variance = 0.0;
    bool has_gap = false;
    double haldane_gap = 0.0;
    bool has_lowest_gap = false;
    double lowest_gap = 0.0;
    bool has_intra_gap = false;
    double intra_sector_gap = 0.0;
    bool has_edge_splitting = false;
    double edge_triplet_splitting = 0.0;
    double half_cut_entropy = 0.0;
    std::vector<double> entanglement_spectrum;
    bool has_spt_sz1 = false;
    std::vector<double> spt_entanglement_spectrum_sz1;
    double spt_entanglement_doublet_splitting = 0.0;
    bool has_aklt_check = false;
    double aklt_exact_energy_abs_error = 0.0;
    bool has_aklt_fidelity = false;
    double aklt_exact_mps_fidelity = 0.0;

    std::vector<double> local_sz;
    double total_sz = 0.0;
    double sz_variance = 0.0;
    double edge_spin_left = 0.0;
    double edge_spin_right = 0.0;
    bool has_edge_polarized = false;
    std::vector<double> edge_polarized_sz_profile;
    double edge_spin_left_polarized = 0.0;
    double edge_spin_right_polarized = 0.0;

    std::vector<int> distances;
    Eigen::VectorXd string_order_corr;
    double string_order_bulk = 0.0;
    std::array<int, 2> string_order_window = {0, 1};
    Eigen::VectorXd spin_zz_corr;
    Eigen::VectorXd staggered_zz_corr;
    double staggered_zz_bulk = 0.0;
    Eigen::VectorXd spin_dot_corr;

    std::vector<double> local_s2_profile;
    std::vector<int> block_lengths;
    Eigen::VectorXd block_s2_profile;
    Eigen::VectorXd block_sz2_profile;
    bool has_aklt_block_s2 = false;
    Eigen::VectorXd aklt_block_s2_asymptotic;

    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd bond_entropies;
    int max_bond_dim_used = 1;
    int chi_max = 1;
    std::string phase_diagnosis = "haldane_spt";
    double elapsed_s = 0.0;
};

class Spin1HaldaneCpp : public KamePooledObject {
public:
    static constexpr int64_t kMaxSectorEdDim = 650000;
    using SiteTensor3 = std::array<Eigen::MatrixXd, 3>;

    Spin1HaldaneCpp(
        int n_sites = 8,
        bool periodic = false,
        double J = 1.0,
        double beta_bq = 0.0,
        double D = 0.0,
        double hz = 0.0,
        double hx = 0.0,
        int sz_target = 0
    )
        : n_sites_(n_sites),
          periodic_(periodic),
          J_(J),
          beta_bq_(beta_bq),
          D_(D),
          hz_(hz),
          hx_(hx),
          sz_target_(sz_target) {
        if (n_sites_ < 2) {
            throw std::invalid_argument("Spin1HaldaneCpp requires n_sites >= 2");
        }
        if (std::abs(sz_target_) > n_sites_) {
            throw std::invalid_argument("|sz_target| exceeds n_sites");
        }
        for (int i = 0; i < n_sites_ - 1; ++i) {
            bonds_.push_back({i, i + 1});
        }
        if (periodic_ && n_sites_ > 2) {
            bonds_.push_back({0, n_sites_ - 1});
        } else if (periodic_ && n_sites_ == 2) {
            bonds_.push_back({0, 1});
        }
        sector_dim_ = u1_sz_conserved() ? trinomial_sector_dim(n_sites_, sz_target_) : pow3_i64_(n_sites_);
    }

    int n_sites() const noexcept { return n_sites_; }
    bool periodic() const noexcept { return periodic_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }
    bool u1_sz_conserved() const noexcept { return std::abs(hx_) < 1e-14; }

    bool is_aklt_point() const noexcept {
        return J_ > 0.0 && std::abs(beta_bq_ - (1.0 / 3.0)) < 1e-11 && std::abs(D_) < 1e-12 &&
               std::abs(hz_) < 1e-12 && std::abs(hx_) < 1e-12;
    }

    static int64_t trinomial_sector_dim(int n_sites, int sz_val) {
        if (std::abs(sz_val) > n_sites) return 0;
        std::vector<int64_t> dp(static_cast<size_t>(2 * n_sites + 1), 0);
        dp[static_cast<size_t>(n_sites)] = 1;
        for (int step = 0; step < n_sites; ++step) {
            std::vector<int64_t> nxt(static_cast<size_t>(2 * n_sites + 1), 0);
            for (int idx = 0; idx <= 2 * n_sites; ++idx) {
                const int64_t c = dp[static_cast<size_t>(idx)];
                if (c == 0) continue;
                if (idx > 0) nxt[static_cast<size_t>(idx - 1)] += c;
                nxt[static_cast<size_t>(idx)] += c;
                if (idx < 2 * n_sites) nxt[static_cast<size_t>(idx + 1)] += c;
            }
            dp.swap(nxt);
        }
        return dp[static_cast<size_t>(n_sites + sz_val)];
    }

    // ------------------------------------------------------------------------
    // 1. Exact Analytical AKLT MPS Observables (`beta_bq = 1/3`)
    // ------------------------------------------------------------------------
    Spin1ObservablesCpp exact_aklt_observables() const {
        if (!is_aklt_point()) {
            throw std::invalid_argument(
                "Analytical AKLT MPS applies only at beta_bq = 1/3, D = 0, hz = 0, hx = 0, J > 0."
            );
        }
        const auto t_start = std::chrono::steady_clock::now();
        const FsaMpo mpo_phys = build_fsa_mpo_(0.0, 0);
        const int edge_sec = (periodic_ || sz_target_ == 0) ? 0 : ((sz_target_ > 0) ? 1 : -1);
        std::vector<SiteTensor3> mps = build_aklt_mps_(n_sites_, periodic_, edge_sec);
        const double e_phys = mpo_expectation_(mpo_phys, mps);
        const double var_phys = std::max(0.0, mpo_expectation_squared_(mpo_phys, mps) - e_phys * e_phys);

        Spin1ObservablesCpp obs;
        obs.local_dim = 3;
        obs.num_sites = n_sites_;
        obs.bc = periodic_ ? "periodic" : "open";
        obs.sector_dimension = sector_dim_;
        obs.energy = e_phys;
        obs.energy_per_spin = e_phys / static_cast<double>(n_sites_);
        obs.energy_per_bond = e_phys / static_cast<double>(bonds_.size());
        obs.energy_variance = var_phys;

        const Eigen::VectorXd sch0 = mps_schmidt_spectrum_(mps, n_sites_ / 2);
        double s_half = 0.0;
        const int n_keep0 = std::min<int>(12, static_cast<int>(sch0.size()));
        obs.entanglement_spectrum.resize(static_cast<size_t>(n_keep0));
        for (int i = 0; i < sch0.size(); ++i) {
            if (sch0(i) > 1e-16) s_half -= sch0(i) * std::log(sch0(i));
            if (i < n_keep0) obs.entanglement_spectrum[static_cast<size_t>(i)] = sch0(i);
        }
        obs.half_cut_entropy = s_half;
        obs.spt_entanglement_doublet_splitting = doublet_splitting_(obs.entanglement_spectrum);
        evaluate_mps_correlations_(mps, obs);

        if (!periodic_) {
            obs.has_edge_splitting = true;
            obs.edge_triplet_splitting = 0.0;
            std::vector<SiteTensor3> mps1 = build_aklt_mps_(n_sites_, false, 1);
            Spin1ObservablesCpp obs1;
            evaluate_mps_correlations_(mps1, obs1);
            obs.has_edge_polarized = true;
            obs.edge_polarized_sz_profile = obs1.local_sz;
            obs.edge_spin_left_polarized = obs1.edge_spin_left;
            obs.edge_spin_right_polarized = obs1.edge_spin_right;

            const Eigen::VectorXd sch1 = mps_schmidt_spectrum_(mps1, n_sites_ / 2);
            const int nk1 = std::min<int>(12, static_cast<int>(sch1.size()));
            obs.has_spt_sz1 = true;
            obs.spt_entanglement_spectrum_sz1.resize(static_cast<size_t>(nk1));
            for (int i = 0; i < nk1; ++i) obs.spt_entanglement_spectrum_sz1[static_cast<size_t>(i)] = sch1(i);
            if (n_sites_ % 2 == 0) {
                obs.spt_entanglement_doublet_splitting = doublet_splitting_(obs.spt_entanglement_spectrum_sz1);
            }
        }

        const int n_bonds = periodic_ ? n_sites_ : (n_sites_ - 1);
        const double e_exact = -(2.0 / 3.0) * J_ * static_cast<double>(n_bonds);
        obs.has_aklt_check = true;
        obs.aklt_exact_energy_abs_error = std::abs(e_phys - e_exact);
        obs.has_aklt_fidelity = true;
        obs.aklt_exact_mps_fidelity = 1.0;

        int max_bd = 1;
        for (const auto& t : mps) {
            max_bd = std::max({max_bd, static_cast<int>(t[0].rows()), static_cast<int>(t[0].cols())});
        }
        obs.max_bond_dim_used = max_bd;
        obs.chi_max = max_bd;
        obs.phase_diagnosis = "haldane_spt_aklt_point";
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // ------------------------------------------------------------------------
    // 2. Bipartite Block-Structured U(1) Canonical Sector Lanczos ED
    // ------------------------------------------------------------------------
    Spin1ObservablesCpp exact_sector_ed(bool compute_gap = true, int max_iter = 180, double tol = 1e-12, uint64_t seed = 42) const {
        const auto t_start = std::chrono::steady_clock::now();
        const std::optional<int> sz_arg = u1_sz_conserved() ? std::optional<int>(sz_target_) : std::nullopt;
        BipartiteSectorSolution sol0 = solve_bipartite_sector_lanczos_(sz_arg, compute_gap, max_iter, tol, seed);

        Spin1ObservablesCpp obs;
        obs.local_dim = 3;
        obs.num_sites = n_sites_;
        obs.bc = periodic_ ? "periodic" : "open";
        obs.sector_dimension = sol0.tot_dim;
        obs.energy = sol0.energy;
        obs.energy_per_spin = sol0.energy / static_cast<double>(n_sites_);
        obs.energy_per_bond = sol0.energy / static_cast<double>(bonds_.size());
        obs.energy_variance = sol0.energy_variance;
        obs.half_cut_entropy = sol0.half_cut_entropy;
        obs.entanglement_spectrum = sol0.entanglement_spectrum;
        obs.spt_entanglement_doublet_splitting = doublet_splitting_(obs.entanglement_spectrum);
        evaluate_bipartite_sector_correlations_(sol0, sz_arg, obs);

        if (sol0.has_e1) {
            obs.has_intra_gap = true;
            obs.intra_sector_gap = std::max(0.0, sol0.e1 - sol0.energy);
            obs.has_gap = true;
            obs.haldane_gap = obs.intra_sector_gap;
            obs.has_lowest_gap = true;
            obs.lowest_gap = obs.intra_sector_gap;
        }

        if (compute_gap && u1_sz_conserved() && sz_target_ == 0 && std::abs(hz_) < 1e-14 && n_sites_ >= 2 &&
            trinomial_sector_dim(n_sites_, 1) <= 220000) {
            BipartiteSectorSolution sol1 =
                solve_bipartite_sector_lanczos_(std::optional<int>(1), false, max_iter, tol, seed + 101ULL);
            const double e_sz1 = sol1.energy;
            if (periodic_) {
                double g = e_sz1 - sol0.energy;
                if (obs.has_intra_gap) g = std::min(g, obs.intra_sector_gap);
                obs.has_gap = true;
                obs.haldane_gap = g;
                obs.has_lowest_gap = true;
                obs.lowest_gap = g;
            } else {
                obs.has_edge_splitting = true;
                obs.edge_triplet_splitting = std::abs(e_sz1 - sol0.energy);
                obs.has_lowest_gap = true;
                obs.lowest_gap = obs.has_intra_gap
                                     ? std::min(obs.edge_triplet_splitting, obs.intra_sector_gap)
                                     : obs.edge_triplet_splitting;
                Spin1ObservablesCpp obs1;
                evaluate_bipartite_sector_correlations_(sol1, std::optional<int>(1), obs1);
                obs.has_edge_polarized = true;
                obs.edge_polarized_sz_profile = obs1.local_sz;
                obs.edge_spin_left_polarized = obs1.edge_spin_left;
                obs.edge_spin_right_polarized = obs1.edge_spin_right;
                obs.has_spt_sz1 = true;
                obs.spt_entanglement_spectrum_sz1 = sol1.entanglement_spectrum;
                if (n_sites_ % 2 == 0) {
                    obs.spt_entanglement_doublet_splitting = doublet_splitting_(obs.spt_entanglement_spectrum_sz1);
                }
                if (trinomial_sector_dim(n_sites_, 2) <= 220000) {
                    BipartiteSectorSolution sol2 =
                        solve_bipartite_sector_lanczos_(std::optional<int>(2), false, max_iter, tol, seed + 203ULL);
                    obs.has_gap = true;
                    obs.haldane_gap = sol2.energy - std::min(sol0.energy, e_sz1);
                }
            }
        }

        if (is_aklt_point()) {
            const int n_bonds = periodic_ ? n_sites_ : (n_sites_ - 1);
            obs.has_aklt_check = true;
            obs.aklt_exact_energy_abs_error = std::abs(obs.energy - (-(2.0 / 3.0) * J_ * static_cast<double>(n_bonds)));
        }
        obs.phase_diagnosis = classify_spin1_regime_(obs);
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // ------------------------------------------------------------------------
    // 3. Sparse FSA-MPO 2-Site DMRG / MPS (`d = 3`, `L <= 64`)
    // ------------------------------------------------------------------------
    Spin1ObservablesCpp run_mps(
        int chi_max = 32,
        int n_sweeps = 10,
        int n_trials = 2,
        bool compute_gap = false,
        bool compute_variance = true,
        double u1_penalty_weight = 20.0,
        int lanczos_iter = 28,
        double tol = 1e-10,
        uint64_t seed = 42
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        const FsaMpo mpo_phys = build_fsa_mpo_(0.0, 0);
        const double bw_ub =
            2.0 * static_cast<double>(n_sites_) *
                (std::abs(J_) * (2.0 + 4.0 * std::abs(beta_bq_)) + std::abs(D_) + std::abs(hz_) + std::abs(hx_)) +
            2.0;
        const double pen_w =
            (u1_sz_conserved() && u1_penalty_weight > 0.0) ? std::max(u1_penalty_weight, 1.5 * bw_ub) : 0.0;
        const FsaMpo mpo_opt0 = (pen_w > 0.0) ? build_fsa_mpo_(pen_w, sz_target_) : mpo_phys;

        local_shared_ptr<IncumbentState> best0(new IncumbentState());
        best0->energy = std::numeric_limits<double>::infinity();
        const auto seeds0 = build_seed_mps_list_(u1_sz_conserved() ? std::optional<int>(sz_target_) : std::nullopt);
        const int total_cands = static_cast<int>(seeds0.size()) + std::max(1, n_trials);
        for (int tr = 0; tr < total_cands; ++tr) {
            local_shared_ptr<IncumbentState> cand(new IncumbentState());
            const std::vector<SiteTensor3>* init_ptr =
                (tr < static_cast<int>(seeds0.size())) ? &seeds0[static_cast<size_t>(tr)] : nullptr;
            run_dmrg_single_trial_(
                mpo_opt0, mpo_phys, chi_max, n_sweeps, lanczos_iter, tol,
                seed + 997ULL * static_cast<uint64_t>(tr), init_ptr, *cand, false
            );
            if (cand->energy < best0->energy) {
                best0 = cand;
            }
        }
        finalize_mps_observables_(mpo_phys, *best0, compute_variance);

        if (compute_gap && u1_sz_conserved() && sz_target_ == 0 && std::abs(hz_) < 1e-14 && n_sites_ >= 2) {
            const double sec_pen = std::max({20.0, pen_w, 1.5 * bw_ub});
            auto solve_sec = [&](int sz_s, uint64_t s_off) -> local_shared_ptr<IncumbentState> {
                const FsaMpo mpo_s = build_fsa_mpo_(sec_pen, sz_s);
                const auto seeds_s = build_seed_mps_list_(std::optional<int>(sz_s));
                local_shared_ptr<IncumbentState> b_s(new IncumbentState());
                b_s->energy = std::numeric_limits<double>::infinity();
                const int n_c = static_cast<int>(seeds_s.size()) + std::max(1, n_trials);
                for (int tr = 0; tr < n_c; ++tr) {
                    local_shared_ptr<IncumbentState> cand(new IncumbentState());
                    const std::vector<SiteTensor3>* ip =
                        (tr < static_cast<int>(seeds_s.size())) ? &seeds_s[static_cast<size_t>(tr)] : nullptr;
                    run_dmrg_single_trial_(
                        mpo_s, mpo_phys, chi_max, n_sweeps, lanczos_iter, tol,
                        seed + s_off + 997ULL * static_cast<uint64_t>(tr), ip, *cand, false
                    );
                    if (cand->energy < b_s->energy) b_s = cand;
                }
                finalize_mps_observables_(mpo_phys, *b_s, false);
                return b_s;
            };
            local_shared_ptr<IncumbentState> sol1 = solve_sec(1, 10103ULL);
            const double e0 = best0->obs.energy;
            const double e1 = sol1->obs.energy;
            if (periodic_) {
                const double exc_pen = std::max({40.0, 2.5 * bw_ub, 2.0 * sec_pen});
                const FsaMpo mpo_exc0 = build_fsa_mpo_(exc_pen, 0);
                auto exc_seeds = build_seed_mps_list_(std::optional<int>(0));
                auto make_prod_exc = [&](const std::vector<int>& cfg) {
                    std::vector<SiteTensor3> t(static_cast<size_t>(n_sites_));
                    for (int i = 0; i < n_sites_; ++i) {
                        for (int s = 0; s < 3; ++s) {
                            t[static_cast<size_t>(i)][static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(1, 1);
                        }
                        t[static_cast<size_t>(i)][static_cast<size_t>(cfg[static_cast<size_t>(i)])](0, 0) = 1.0;
                    }
                    return t;
                };
                std::vector<int> rev_neel(static_cast<size_t>(n_sites_), 1);
                for (int i = 0; i + 1 < n_sites_; i += 2) {
                    rev_neel[static_cast<size_t>(i)] = 2;
                    rev_neel[static_cast<size_t>(i + 1)] = 0;
                }
                exc_seeds.push_back(make_prod_exc(rev_neel));
                std::vector<int> pair_exc(static_cast<size_t>(n_sites_), 1);
                pair_exc[0] = 0;
                pair_exc[1] = 2;
                exc_seeds.push_back(make_prod_exc(pair_exc));

                local_shared_ptr<IncumbentState> best_exc(new IncumbentState());
                best_exc->energy = std::numeric_limits<double>::infinity();
                const int n_exc_c = static_cast<int>(exc_seeds.size()) + std::max(2, n_trials);
                const int sw_exc = std::max(n_sweeps, 12);
                for (int tr = 0; tr < n_exc_c; ++tr) {
                    local_shared_ptr<IncumbentState> cand(new IncumbentState());
                    const std::vector<SiteTensor3>* ip =
                        (tr < static_cast<int>(exc_seeds.size())) ? &exc_seeds[static_cast<size_t>(tr)] : nullptr;
                    run_dmrg_single_trial_(
                        mpo_exc0, mpo_phys, chi_max, sw_exc, lanczos_iter, tol,
                        seed + 30709ULL + 997ULL * static_cast<uint64_t>(tr), ip, *cand, false,
                        &best0->tensors, exc_pen
                    );
                    if (cand->energy < best_exc->energy) best_exc = cand;
                }
                const double ov01 = mps_overlap_(best0->tensors, best_exc->tensors);
                const double nrm_sq = 1.0 - ov01 * ov01;
                best0->obs.has_gap = true;
                if (nrm_sq > 1e-8) {
                    const double h11 = mpo_expectation_(mpo_phys, best_exc->tensors);
                    const double h01 = mpo_matrix_element_(mpo_phys, best0->tensors, best_exc->tensors);
                    const double e1_tilde = (h11 - 2.0 * ov01 * h01 + (ov01 * ov01) * e0) / nrm_sq;
                    const double h01_ortho = (h01 - ov01 * e0) / std::sqrt(nrm_sq);
                    Eigen::Matrix2d h_sub;
                    h_sub << e0, h01_ortho, h01_ortho, e1_tilde;
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es2(h_sub);
                    const double e1_sz0 = es2.eigenvalues()(1);
                    best0->obs.has_intra_gap = true;
                    best0->obs.intra_sector_gap = std::max(0.0, e1_sz0 - e0);
                    best0->obs.haldane_gap = std::min(e1 - e0, best0->obs.intra_sector_gap);
                } else {
                    best0->obs.haldane_gap = e1 - e0;
                }
            } else {
                best0->obs.has_edge_splitting = true;
                best0->obs.edge_triplet_splitting = std::abs(e1 - e0);
                best0->obs.has_edge_polarized = true;
                best0->obs.edge_polarized_sz_profile = sol1->obs.local_sz;
                best0->obs.edge_spin_left_polarized = sol1->obs.edge_spin_left;
                best0->obs.edge_spin_right_polarized = sol1->obs.edge_spin_right;
                best0->obs.has_spt_sz1 = true;
                best0->obs.spt_entanglement_spectrum_sz1 = sol1->obs.entanglement_spectrum;
                if (n_sites_ % 2 == 0) {
                    best0->obs.spt_entanglement_doublet_splitting =
                        doublet_splitting_(best0->obs.spt_entanglement_spectrum_sz1);
                }
                local_shared_ptr<IncumbentState> sol2 = solve_sec(2, 20357ULL);
                best0->obs.has_gap = true;
                best0->obs.haldane_gap = sol2->obs.energy - std::min(e0, e1);
            }
            best0->obs.phase_diagnosis = classify_spin1_regime_(best0->obs);
        }

        best0->obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return best0->obs;
    }

    // ------------------------------------------------------------------------
    // 4. Lock-Free `kamestm` Cooperative Parameter Scanner (`scan_parameter_stm`)
    // ------------------------------------------------------------------------
    static std::tuple<std::vector<Spin1ObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int n_sites,
        bool periodic,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_J = 1.0,
        double base_beta_bq = 0.0,
        double base_D = 0.0,
        double base_hz = 0.0,
        double base_hx = 0.0,
        int sz_target = 0,
        int chi_max = 32,
        int n_sweeps = 10,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        double u1_penalty_weight = 20.0,
        int lanczos_iter = 28,
        double tol = 1e-10,
        uint64_t seed = 42
    ) {
        using NodeT = CampsFieldStmNode;
        using Tr = Transactional::Transaction<NodeT>;
        using Shot = Transactional::Snapshot<NodeT>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts < 1) {
            throw std::invalid_argument("scan_parameter_stm requires at least 1 parameter value");
        }

        std::vector<std::shared_ptr<Spin1HaldaneCpp>> models(static_cast<size_t>(n_pts));
        std::vector<FsaMpo> mpos_phys(static_cast<size_t>(n_pts));
        std::vector<FsaMpo> mpos_opt(static_cast<size_t>(n_pts));
        std::vector<std::vector<std::vector<SiteTensor3>>> seeds_per_pt(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double j_v = base_J, b_v = base_beta_bq, d_v = base_D, hz_v = base_hz, hx_v = base_hx;
            if (param_name == "beta_bq" || param_name == "beta") {
                b_v = values(i);
            } else if (param_name == "D" || param_name == "D_aniso") {
                d_v = values(i);
            } else if (param_name == "J") {
                j_v = values(i);
            } else if (param_name == "hz") {
                hz_v = values(i);
            } else if (param_name == "hx") {
                hx_v = values(i);
            } else {
                throw std::invalid_argument(
                    "Unsupported Spin-1 scan parameter '" + param_name + "' (use beta_bq, D, J, hz, hx)"
                );
            }
            models[static_cast<size_t>(i)] = kame_make_shared<Spin1HaldaneCpp>(
                n_sites, periodic, j_v, b_v, d_v, hz_v, hx_v, sz_target
            );
            const auto& m = *models[static_cast<size_t>(i)];
            mpos_phys[static_cast<size_t>(i)] = m.build_fsa_mpo_(0.0, 0);
            const double pw = m.u1_sz_conserved() ? std::max(0.0, u1_penalty_weight) : 0.0;
            mpos_opt[static_cast<size_t>(i)] = (pw > 0.0) ? m.build_fsa_mpo_(pw, sz_target) : mpos_phys[static_cast<size_t>(i)];
            seeds_per_pt[static_cast<size_t>(i)] =
                m.build_seed_mps_list_(m.u1_sz_conserved() ? std::optional<int>(sz_target) : std::nullopt);
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        // Phase 1: Flatten (point, candidate) tasks onto lock-free MPMC queue
        std::vector<uint64_t> tasks;
        for (int i = 0; i < n_pts; ++i) {
            const int n_c = static_cast<int>(seeds_per_pt[static_cast<size_t>(i)].size()) + std::max(1, n_trials);
            for (int tr = 0; tr < n_c; ++tr) {
                tasks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(tr));
            }
        }
        const int total_tasks = static_cast<int>(tasks.size());
        auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
        for (uint64_t tk : tasks) task_q->push(tk);

        auto done_tasks = std::make_shared<std::atomic<int>>(0);
        const unsigned hw = equipoise::effective_worker_threads();
        const int n_workers = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));
        auto run_h = current_thread_run_handle();
        const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_tasks + total_coop_tasks;
        if (run_h) {
            run_h->attach_camps_scan(param_name, values, static_cast<double>(n_sites), stm_nodes, grand_total);
            run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
        }

        auto phase1_worker = [&]() {
            StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
            Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
            while (!(run_h && run_h->stop_requested()) && done_tasks->load(std::memory_order_acquire) < total_tasks) {
                const uint64_t tok = task_q->atomicPopAny();
                if (tok == 0ULL) {
                    if (run_h && run_h->stop_requested()) break;
                    pause4spin();
                    std::this_thread::yield();
                    continue;
                }
                const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                const int tr = static_cast<int>(tok & 0xFFFFULL);
                const auto& s_list = seeds_per_pt[static_cast<size_t>(i)];
                const std::vector<SiteTensor3>* init_ptr =
                    (tr < static_cast<int>(s_list.size())) ? &s_list[static_cast<size_t>(tr)] : nullptr;
                const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(i);

                local_shared_ptr<IncumbentState> cand(new IncumbentState());
                models[static_cast<size_t>(i)]->run_dmrg_single_trial_(
                    mpos_opt[static_cast<size_t>(i)], mpos_phys[static_cast<size_t>(i)],
                    chi_max, n_sweeps, lanczos_iter, tol, t_seed, init_ptr, *cand, false
                );
                if (cand->bond_entropies.size() > 0) {
                    cand->half_cut_entropy = cand->bond_entropies(std::max<Eigen::Index>(0, cand->bond_entropies.size() / 2));
                    cand->max_entropy = cand->bond_entropies.maxCoeff();
                }
                if (run_h && run_h->stop_requested()) break;

                stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                    auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) {
                        return false;
                    }
                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                    pl.generation += 1;
                    return true;
                });
                done_tasks->fetch_add(1, std::memory_order_release);
            }
        };

        {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(phase1_worker);
            phase1_worker();
            for (auto& th : pool) th.join();
        }
        if (run_h) run_h->check_or_throw_stopped();

        // Phase 2: Bidirectional STM Snapshot adiabatic continuation (i +- 1 -> i)
        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(3, n_sweeps / 2);
            for (int rd = 0; rd < coop_rounds; ++rd) {
                std::vector<uint64_t> coop_tokens;
                for (int i = 0; i < n_pts; ++i) {
                    if (i > 0) {
                        coop_tokens.push_back(
                            (uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1)
                        );
                    }
                    if (i + 1 < n_pts) {
                        coop_tokens.push_back(
                            (uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1)
                        );
                    }
                }
                const int coop_cnt = static_cast<int>(coop_tokens.size());
                auto coop_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                for (uint64_t ct : coop_tokens) coop_q->push(ct);
                auto done_coop = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_tasks + rd * coop_cnt, done_coop, grand_total);
                }
                const int nw_c = std::min(coop_cnt, static_cast<int>(std::min(hw, 24U)));

                auto coop_worker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_coop->load(std::memory_order_acquire) < coop_cnt) {
                        const uint64_t tok = coop_q->atomicPopAny();
                        if (tok == 0ULL) {
                            if (run_h && run_h->stop_requested()) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int nb = static_cast<int>(tok & 0xFFFFULL);

                        local_shared_ptr<CampsStmIncumbentBase> nb_base;
                        {
                            Shot shot(*stm_nodes[static_cast<size_t>(nb)]);
                            nb_base = shot[*stm_nodes[static_cast<size_t>(nb)]].incumbent;
                        }
                        if (nb_base) {
                            const auto* nb_state = static_cast<const IncumbentState*>(nb_base.get());
                            const uint64_t w_seed =
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1));
                            local_shared_ptr<IncumbentState> cand(new IncumbentState());
                            models[static_cast<size_t>(i)]->run_dmrg_single_trial_(
                                mpos_opt[static_cast<size_t>(i)], mpos_phys[static_cast<size_t>(i)],
                                chi_max, warm_sweeps, lanczos_iter, tol, w_seed, &nb_state->tensors, *cand, false
                            );
                            if (cand->bond_entropies.size() > 0) {
                                cand->half_cut_entropy = cand->bond_entropies(std::max<Eigen::Index>(0, cand->bond_entropies.size() / 2));
                                cand->max_entropy = cand->bond_entropies.maxCoeff();
                            }
                            if (run_h && run_h->stop_requested()) break;
                            stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                                if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) {
                                    return false;
                                }
                                pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                pl.generation += 1;
                                pl.coop_improvements += 1;
                                return true;
                            });
                        }
                        done_coop->fetch_add(1, std::memory_order_release);
                    }
                };
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(std::max(0, nw_c - 1)));
                for (int w = 1; w < nw_c; ++w) pool.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }
        if (run_h) {
            run_h->set_scan_phase("finalizing_observables", grand_total, nullptr, grand_total);
        }

        // Phase 3: Parallel post-observable finalization (exact MPO <H^2> variance & string correlations)
        int64_t total_commits = 0;
        int64_t total_coop = 0;
        std::vector<IncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] =
                const_cast<IncumbentState*>(static_cast<const IncumbentState*>(pl.incumbent.get()));
        }

        {
            std::atomic<int> next_pt{0};
            const int nw_p = std::min(n_pts, static_cast<int>(std::min(hw, 24U)));
            auto post_worker = [&]() {
                while (true) {
                    const int i = next_pt.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pts) break;
                    models[static_cast<size_t>(i)]->finalize_mps_observables_(
                        mpos_phys[static_cast<size_t>(i)], *winners[static_cast<size_t>(i)], compute_variance
                    );
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(std::max(0, nw_p - 1)));
            for (int w = 1; w < nw_p; ++w) pool.emplace_back(post_worker);
            post_worker();
            for (auto& th : pool) th.join();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::vector<Spin1ObservablesCpp> out(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    struct MpoBlock3 {
        int u_l;
        int u_r;
        Eigen::Matrix3d op;
    };

    struct FsaMpoSite {
        int dim_l = 1;
        int dim_r = 1;
        std::vector<MpoBlock3> entries;
    };

    struct FsaMpo {
        std::vector<FsaMpoSite> sites;
    };

    struct IncumbentState : public CampsStmIncumbentBase {
        Spin1ObservablesCpp obs;
        std::vector<SiteTensor3> tensors;
        Eigen::VectorXd sweep_energies;
        Eigen::VectorXd bond_entropies;
        int chi_max = 1;
    };

    struct BipartiteBlock {
        int qa = 0;
        int qb = 0;
        std::vector<int> ca;
        std::vector<int> cb;
        int64_t lo = 0;
        int64_t hi = 0;
    };

    struct IntraHalfOp {
        std::vector<int> dst;
        std::vector<int> src;
        double amp = 0.0;
    };

    struct CrossOffOp {
        int b_dst = 0;
        int b_src = 0;
        std::vector<int> rd;
        std::vector<int> cd;
        std::vector<int> rs;
        std::vector<int> cs;
        double amp = 0.0;
    };

    struct BipartiteSectorSolution {
        int64_t tot_dim = 0;
        double energy = 0.0;
        bool has_e1 = false;
        double e1 = 0.0;
        double energy_variance = 0.0;
        double half_cut_entropy = 0.0;
        std::vector<double> entanglement_spectrum;
        Eigen::VectorXd psi0;
        int n_a = 1;
        int n_b = 1;
        std::vector<int8_t> dig_a;  // flattened d_a x n_a
        std::vector<int8_t> dig_b;  // flattened d_b x n_b
        std::vector<int> rank_a;
        std::vector<int> rank_b;
        std::unordered_map<int, int> blk_idx_by_qa;
        std::vector<int> strides_a;
        std::vector<int> strides_b;
        std::vector<BipartiteBlock> blocks;
    };

    int n_sites_;
    bool periodic_;
    double J_, beta_bq_, D_, hz_, hx_;
    int sz_target_;
    int64_t sector_dim_ = 0;
    std::vector<std::pair<int, int>> bonds_;

    static int64_t pow3_i64_(int k) {
        int64_t r = 1;
        for (int i = 0; i < k; ++i) r *= 3;
        return r;
    }

    static double doublet_splitting_(const std::vector<double>& spec) {
        if (spec.empty()) return 0.0;
        if (spec.size() == 1) return spec[0];
        return std::abs(spec[0] - spec[1]);
    }

    static std::string classify_spin1_regime_(const Spin1ObservablesCpp& obs) {
        if (obs.has_aklt_check && obs.aklt_exact_energy_abs_error < 1e-8) {
            return "haldane_spt_aklt_point";
        }
        if (obs.staggered_zz_bulk > 0.38 && obs.staggered_zz_bulk >= 0.75 * std::max(1e-12, obs.string_order_bulk)) {
            return "ising_neel_afm";
        }
        if (obs.string_order_bulk > 0.035) {
            return "haldane_spt";
        }
        return "trivial_large_d_or_polarized";
    }

    static Eigen::Matrix3d spin1_sx_() {
        const double s = 1.0 / std::sqrt(2.0);
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m(0, 1) = s;
        m(1, 0) = s;
        m(1, 2) = s;
        m(2, 1) = s;
        return m;
    }

    static Eigen::Matrix3d spin1_sy_imag_() {
        // Real matrix Y_im such that S^y = -i * Y_im, so S_i^y (x) S_j^y = -(Y_im (x) Y_im) is purely real!
        const double s = 1.0 / std::sqrt(2.0);
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m(0, 1) = s;
        m(1, 0) = -s;
        m(1, 2) = s;
        m(2, 1) = -s;
        return m;
    }

    static Eigen::Matrix3d spin1_sz_() {
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m(0, 0) = 1.0;
        m(2, 2) = -1.0;
        return m;
    }

    static Eigen::Matrix3d spin1_sz2_() {
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m(0, 0) = 1.0;
        m(2, 2) = 1.0;
        return m;
    }

    static Eigen::Matrix3d spin1_exp_ipi_sz_() {
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m(0, 0) = -1.0;
        m(1, 1) = 1.0;
        m(2, 2) = -1.0;
        return m;
    }

    Eigen::Matrix3d onsite_mat_3x3_() const {
        return D_ * spin1_sz2_() - hz_ * spin1_sz_() - hx_ * spin1_sx_();
    }

    Eigen::Matrix<double, 9, 9> bond_mat_9x9_() const {
        const Eigen::Matrix3d sx = spin1_sx_();
        const Eigen::Matrix3d yim = spin1_sy_imag_();
        const Eigen::Matrix3d sz = spin1_sz_();
        Eigen::Matrix<double, 9, 9> ss = Eigen::Matrix<double, 9, 9>::Zero();
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                ss.block<3, 3>(3 * a, 3 * b) = sx(a, b) * sx - yim(a, b) * yim + sz(a, b) * sz;
            }
        }
        return J_ * (ss + beta_bq_ * (ss * ss));
    }

    std::map<std::pair<int, int>, Eigen::Matrix<double, 9, 9>> merged_bonds_() const {
        const auto h2 = bond_mat_9x9_();
        std::map<std::pair<int, int>, Eigen::Matrix<double, 9, 9>> acc;
        for (const auto& [i, j] : bonds_) {
            const std::pair<int, int> key = {std::min(i, j), std::max(i, j)};
            auto it = acc.find(key);
            if (it == acc.end()) {
                acc.emplace(key, h2);
            } else {
                it->second += h2;
            }
        }
        return acc;
    }

    // ------------------------------------------------------------------------
    // Real Sparse FSA MPO Construction & Contractions
    // ------------------------------------------------------------------------
    FsaMpo build_fsa_mpo_(double u1_pen_weight, int u1_target_sz) const {
        const int n = n_sites_;
        std::vector<Eigen::Matrix3d> h1(static_cast<size_t>(n), onsite_mat_3x3_());
        const Eigen::Matrix3d id3 = Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d sz = spin1_sz_();
        const Eigen::Matrix3d sz2 = spin1_sz2_();

        const bool use_pen = (u1_pen_weight > 0.0 && u1_sz_conserved());
        if (use_pen) {
            const double qt = static_cast<double>(u1_target_sz);
            h1[0] += (u1_pen_weight * qt * qt) * id3;
            for (int k = 0; k < n; ++k) {
                h1[static_cast<size_t>(k)] += u1_pen_weight * (sz2 - (2.0 * qt) * sz);
            }
        }

        struct Flight {
            int i_s;
            int j_e;
            Eigen::Matrix3d a_op;
            Eigen::Matrix3d b_op;
        };
        std::vector<Flight> flights;
        for (const auto& [ij, mat9] : merged_bonds_()) {
            if (mat9.norm() <= 1e-15) continue;
            // Reorder (s_i, s_j; s_i', s_j') -> (s_i, s_i'; s_j, s_j') for 9x9 operator-Schmidt SVD
            Eigen::Matrix<double, 9, 9> reord;
            for (int si = 0; si < 3; ++si) {
                for (int sip = 0; sip < 3; ++sip) {
                    for (int sj = 0; sj < 3; ++sj) {
                        for (int sjp = 0; sjp < 3; ++sjp) {
                            reord(3 * si + sip, 3 * sj + sjp) = mat9(3 * si + sj, 3 * sip + sjp);
                        }
                    }
                }
            }
            Eigen::JacobiSVD<Eigen::Matrix<double, 9, 9>> svd(reord, Eigen::ComputeFullU | Eigen::ComputeFullV);
            const auto& sv = svd.singularValues();
            for (int r = 0; r < 9; ++r) {
                if (sv(r) <= 1e-13) continue;
                const double rs = std::sqrt(sv(r));
                Eigen::Matrix3d a_op, b_op;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        a_op(a, b) = rs * svd.matrixU()(3 * a + b, r);
                        b_op(a, b) = rs * svd.matrixV()(3 * a + b, r);
                    }
                }
                flights.push_back({ij.first, ij.second, a_op, b_op});
            }
        }

        std::vector<std::vector<int>> active_at_cut(static_cast<size_t>(n + 1));
        for (int fid = 0; fid < static_cast<int>(flights.size()); ++fid) {
            for (int b = flights[static_cast<size_t>(fid)].i_s + 1; b <= flights[static_cast<size_t>(fid)].j_e; ++b) {
                active_at_cut[static_cast<size_t>(b)].push_back(fid);
            }
        }

        auto bond_layout = [&](int b) -> std::tuple<int, std::unordered_map<int, int>, int, int> {
            if (b == 0) return {1, {}, -1, 0};
            if (b == n) return {1, {}, -1, -1};
            std::unordered_map<int, int> fmap;
            int nxt = 1;
            for (int fid : active_at_cut[static_cast<size_t>(b)]) {
                fmap[fid] = nxt++;
            }
            int u1_ch = -1;
            if (use_pen) u1_ch = nxt++;
            int start_ch = nxt;
            return {nxt + 1, std::move(fmap), u1_ch, start_ch};
        };

        FsaMpo mpo;
        mpo.sites.resize(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            auto [dim_l, fmap_l, u1_l, start_l] = bond_layout(k);
            auto [dim_r, fmap_r, u1_r, start_r] = bond_layout(k + 1);
            std::map<std::pair<int, int>, Eigen::Matrix3d> cell_map;
            auto add_cell = [&](int ul, int ur, const Eigen::Matrix3d& op) {
                if (op.norm() <= 1e-15) return;
                const std::pair<int, int> key = {ul, ur};
                auto it = cell_map.find(key);
                if (it == cell_map.end()) {
                    cell_map.emplace(key, op);
                } else {
                    it->second += op;
                }
            };

            if (k > 0) add_cell(0, 0, id3);
            if (start_r >= 0) add_cell(start_l, start_r, id3);
            add_cell(start_l, 0, h1[static_cast<size_t>(k)]);

            for (int fid = 0; fid < static_cast<int>(flights.size()); ++fid) {
                const auto& fl = flights[static_cast<size_t>(fid)];
                if (fl.i_s == k) {
                    add_cell(start_l, fmap_r.at(fid), fl.a_op);
                } else if (fl.i_s < k && k < fl.j_e) {
                    add_cell(fmap_l.at(fid), fmap_r.at(fid), id3);
                } else if (fl.j_e == k) {
                    add_cell(fmap_l.at(fid), 0, fl.b_op);
                }
            }

            if (use_pen) {
                if (u1_r >= 0) add_cell(start_l, u1_r, (2.0 * u1_pen_weight) * sz);
                if (u1_l >= 0 && u1_r >= 0) add_cell(u1_l, u1_r, id3);
                if (u1_l >= 0) add_cell(u1_l, 0, sz);
            }

            FsaMpoSite& st = mpo.sites[static_cast<size_t>(k)];
            st.dim_l = dim_l;
            st.dim_r = dim_r;
            for (auto& [key, mat] : cell_map) {
                if (mat.norm() > 1e-15) {
                    st.entries.push_back({key.first, key.second, mat});
                }
            }
        }
        return mpo;
    }

    static std::vector<Eigen::MatrixXd> push_left_mpo_(
        const std::vector<Eigen::MatrixXd>& l_cur,
        const SiteTensor3& a_k,
        const FsaMpoSite& w_k
    ) {
        const int cr = static_cast<int>(a_k[0].cols());
        std::vector<Eigen::MatrixXd> l_nxt(static_cast<size_t>(w_k.dim_r), Eigen::MatrixXd::Zero(cr, cr));
        // Precompute A[s_out]^T * L_cur[u_l] for active u_l
        const int cl = static_cast<int>(a_k[0].rows());
        std::vector<std::array<Eigen::MatrixXd, 3>> at_l(static_cast<size_t>(w_k.dim_l));
        std::vector<uint8_t> has_ul(static_cast<size_t>(w_k.dim_l), 0);
        for (const auto& e : w_k.entries) has_ul[static_cast<size_t>(e.u_l)] = 1;
        for (int ul = 0; ul < w_k.dim_l; ++ul) {
            if (!has_ul[static_cast<size_t>(ul)]) continue;
            for (int s = 0; s < 3; ++s) {
                at_l[static_cast<size_t>(ul)][static_cast<size_t>(s)].resize(cr, cl);
                at_l[static_cast<size_t>(ul)][static_cast<size_t>(s)].noalias() =
                    a_k[static_cast<size_t>(s)].transpose() * l_cur[static_cast<size_t>(ul)];
            }
        }
        Eigen::MatrixXd comb(cr, cl);
        for (const auto& e : w_k.entries) {
            for (int sin = 0; sin < 3; ++sin) {
                comb.setZero();
                bool any = false;
                for (int sout = 0; sout < 3; ++sout) {
                    const double c = e.op(sout, sin);
                    if (std::abs(c) > 1e-15) {
                        comb.noalias() += c * at_l[static_cast<size_t>(e.u_l)][static_cast<size_t>(sout)];
                        any = true;
                    }
                }
                if (any) {
                    l_nxt[static_cast<size_t>(e.u_r)].noalias() += comb * a_k[static_cast<size_t>(sin)];
                }
            }
        }
        return l_nxt;
    }

    static std::vector<Eigen::MatrixXd> push_right_mpo_(
        const std::vector<Eigen::MatrixXd>& r_cur,
        const SiteTensor3& b_k,
        const FsaMpoSite& w_k
    ) {
        const int cl = static_cast<int>(b_k[0].rows());
        const int cr = static_cast<int>(b_k[0].cols());
        std::vector<Eigen::MatrixXd> r_prev(static_cast<size_t>(w_k.dim_l), Eigen::MatrixXd::Zero(cl, cl));
        std::vector<std::array<Eigen::MatrixXd, 3>> r_bt(static_cast<size_t>(w_k.dim_r));
        std::vector<uint8_t> has_ur(static_cast<size_t>(w_k.dim_r), 0);
        for (const auto& e : w_k.entries) has_ur[static_cast<size_t>(e.u_r)] = 1;
        for (int ur = 0; ur < w_k.dim_r; ++ur) {
            if (!has_ur[static_cast<size_t>(ur)]) continue;
            for (int s = 0; s < 3; ++s) {
                r_bt[static_cast<size_t>(ur)][static_cast<size_t>(s)].resize(cr, cl);
                r_bt[static_cast<size_t>(ur)][static_cast<size_t>(s)].noalias() =
                    r_cur[static_cast<size_t>(ur)] * b_k[static_cast<size_t>(s)].transpose();
            }
        }
        Eigen::MatrixXd comb(cr, cl);
        for (const auto& e : w_k.entries) {
            for (int sout = 0; sout < 3; ++sout) {
                comb.setZero();
                bool any = false;
                for (int sin = 0; sin < 3; ++sin) {
                    const double c = e.op(sout, sin);
                    if (std::abs(c) > 1e-15) {
                        comb.noalias() += c * r_bt[static_cast<size_t>(e.u_r)][static_cast<size_t>(sin)];
                        any = true;
                    }
                }
                if (any) {
                    r_prev[static_cast<size_t>(e.u_l)].noalias() += b_k[static_cast<size_t>(sout)] * comb;
                }
            }
        }
        return r_prev;
    }

    static double mpo_expectation_(const FsaMpo& mpo, const std::vector<SiteTensor3>& mps) {
        std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
        for (size_t k = 0; k < mpo.sites.size(); ++k) {
            env = push_left_mpo_(env, mps[k], mpo.sites[k]);
        }
        return env[0](0, 0);
    }

    static double mpo_matrix_element_(
        const FsaMpo& mpo,
        const std::vector<SiteTensor3>& bra,
        const std::vector<SiteTensor3>& ket
    ) {
        std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
        for (size_t k = 0; k < mpo.sites.size(); ++k) {
            const auto& bk = bra[k];
            const auto& ak = ket[k];
            const auto& wk = mpo.sites[k];
            const int br = static_cast<int>(bk[0].cols());
            const int ar = static_cast<int>(ak[0].cols());
            std::vector<Eigen::MatrixXd> nxt(static_cast<size_t>(wk.dim_r), Eigen::MatrixXd::Zero(br, ar));
            for (const auto& e : wk.entries) {
                const Eigen::MatrixXd& ev = env[static_cast<size_t>(e.u_l)];
                if (ev.size() == 0) continue;
                for (int sout = 0; sout < 3; ++sout) {
                    for (int sin = 0; sin < 3; ++sin) {
                        const double c = e.op(sout, sin);
                        if (std::abs(c) > 1e-15) {
                            nxt[static_cast<size_t>(e.u_r)].noalias() +=
                                c * (bk[static_cast<size_t>(sout)].transpose() * ev * ak[static_cast<size_t>(sin)]);
                        }
                    }
                }
            }
            env.swap(nxt);
        }
        return env[0](0, 0);
    }

    static double mpo_expectation_squared_(const FsaMpo& mpo, const std::vector<SiteTensor3>& mps) {
        // Exact O(L * D_H^2 * chi^3) contraction of <psi | H^2 | psi>
        std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
        int d_cur = 1;
        for (size_t k = 0; k < mpo.sites.size(); ++k) {
            const auto& ak = mps[k];
            const auto& wk = mpo.sites[k];
            const int cl = static_cast<int>(ak[0].rows());
            const int cr = static_cast<int>(ak[0].cols());
            const int dn = wk.dim_r;

            // Step 1: contract bra A[sout]^T * env[u1, u2] and first MPO W1(u1 -> u1_n, sout, smid)
            // Group into T1[u1_n * d_cur + u2][smid] of shape (cr, cl)
            std::vector<std::array<Eigen::MatrixXd, 3>> t1(static_cast<size_t>(dn * d_cur));
            std::vector<uint8_t> t1_act(static_cast<size_t>(dn * d_cur), 0);

            for (const auto& e1 : wk.entries) {
                for (int u2 = 0; u2 < d_cur; ++u2) {
                    const Eigen::MatrixXd& ev = env[static_cast<size_t>(e1.u_l * d_cur + u2)];
                    if (ev.size() == 0 || ev.squaredNorm() <= 1e-32) continue;
                    std::array<Eigen::MatrixXd, 3> at_ev;
                    for (int sout = 0; sout < 3; ++sout) {
                        at_ev[static_cast<size_t>(sout)].noalias() = ak[static_cast<size_t>(sout)].transpose() * ev;
                    }
                    const size_t dst_slot = static_cast<size_t>(e1.u_r * d_cur + u2);
                    if (!t1_act[dst_slot]) {
                        for (int sm = 0; sm < 3; ++sm) t1[dst_slot][static_cast<size_t>(sm)] = Eigen::MatrixXd::Zero(cr, cl);
                        t1_act[dst_slot] = 1;
                    }
                    for (int sm = 0; sm < 3; ++sm) {
                        for (int sout = 0; sout < 3; ++sout) {
                            const double c = e1.op(sout, sm);
                            if (std::abs(c) > 1e-15) {
                                t1[dst_slot][static_cast<size_t>(sm)].noalias() += c * at_ev[static_cast<size_t>(sout)];
                            }
                        }
                    }
                }
            }

            // Step 2: contract second MPO W2(u2 -> u2_n, smid, sin) and ket A[sin]
            std::vector<Eigen::MatrixXd> nxt(static_cast<size_t>(dn * dn), Eigen::MatrixXd::Zero(cr, cr));
            Eigen::MatrixXd comb(cr, cl);
            for (int u1n = 0; u1n < dn; ++u1n) {
                for (const auto& e2 : wk.entries) {
                    const size_t slot = static_cast<size_t>(u1n * d_cur + e2.u_l);
                    if (!t1_act[slot]) continue;
                    for (int sin = 0; sin < 3; ++sin) {
                        comb.setZero();
                        bool any = false;
                        for (int sm = 0; sm < 3; ++sm) {
                            const double c = e2.op(sm, sin);
                            if (std::abs(c) > 1e-15) {
                                comb.noalias() += c * t1[slot][static_cast<size_t>(sm)];
                                any = true;
                            }
                        }
                        if (any) {
                            nxt[static_cast<size_t>(u1n * dn + e2.u_r)].noalias() += comb * ak[static_cast<size_t>(sin)];
                        }
                    }
                }
            }
            env.swap(nxt);
            d_cur = dn;
        }
        return env[0](0, 0);
    }

    static void canonicalize_mps_right_(std::vector<SiteTensor3>& mps) {
        const int n = static_cast<int>(mps.size());
        for (int k = n - 1; k > 0; --k) {
            const int cl = static_cast<int>(mps[static_cast<size_t>(k)][0].rows());
            const int cr = static_cast<int>(mps[static_cast<size_t>(k)][0].cols());
            Eigen::MatrixXd mat(cl, 3 * cr);
            for (int s = 0; s < 3; ++s) {
                mat.block(0, s * cr, cl, cr) = mps[static_cast<size_t>(k)][static_cast<size_t>(s)];
            }
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(mat.transpose());
            const int nb = std::min(cl, 3 * cr);
            const Eigen::MatrixXd q_t = qr.householderQ() * Eigen::MatrixXd::Identity(3 * cr, nb);
            const Eigen::MatrixXd r_t = qr.matrixQR().topRows(nb).triangularView<Eigen::Upper>();
            const Eigen::MatrixXd q = q_t.transpose();  // (nb, 3*cr)
            const Eigen::MatrixXd r = r_t.transpose();  // (cl, nb)
            for (int s = 0; s < 3; ++s) {
                mps[static_cast<size_t>(k)][static_cast<size_t>(s)] = q.block(0, s * cr, nb, cr);
                mps[static_cast<size_t>(k - 1)][static_cast<size_t>(s)] =
                    mps[static_cast<size_t>(k - 1)][static_cast<size_t>(s)] * r;
            }
        }
        double nrm2 = 0.0;
        for (int s = 0; s < 3; ++s) nrm2 += mps[0][static_cast<size_t>(s)].squaredNorm();
        if (nrm2 > 0.0) {
            const double inv = 1.0 / std::sqrt(nrm2);
            for (int s = 0; s < 3; ++s) mps[0][static_cast<size_t>(s)] *= inv;
        }
    }

    static Eigen::VectorXd mps_schmidt_spectrum_(const std::vector<SiteTensor3>& mps_in, int cut) {
        std::vector<SiteTensor3> rc = mps_in;
        canonicalize_mps_right_(rc);
        const int n = static_cast<int>(rc.size());
        const int c_idx = std::max(1, std::min(n - 1, cut));
        SiteTensor3 cur = rc[0];
        for (int k = 0; k < c_idx - 1; ++k) {
            const int cl = static_cast<int>(cur[0].rows());
            const int cr = static_cast<int>(cur[0].cols());
            Eigen::MatrixXd mat(3 * cl, cr);
            for (int s = 0; s < 3; ++s) mat.block(s * cl, 0, cl, cr) = cur[static_cast<size_t>(s)];
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(mat);
            const int nb = std::min(3 * cl, cr);
            const Eigen::MatrixXd r = qr.matrixQR().topRows(nb).triangularView<Eigen::Upper>();
            for (int s = 0; s < 3; ++s) {
                cur[static_cast<size_t>(s)] = r * rc[static_cast<size_t>(k + 1)][static_cast<size_t>(s)];
            }
        }
        const int cl = static_cast<int>(cur[0].rows());
        const int cr = static_cast<int>(cur[0].cols());
        Eigen::MatrixXd mat(3 * cl, cr);
        for (int s = 0; s < 3; ++s) mat.block(s * cl, 0, cl, cr) = cur[static_cast<size_t>(s)];
        Eigen::BDCSVD<Eigen::MatrixXd> svd(mat);
        Eigen::VectorXd p = svd.singularValues().array().square();
        const double st = p.sum();
        if (st > 0.0) p /= st;
        std::sort(p.data(), p.data() + p.size(), std::greater<double>());
        return p;
    }

    static double mps_overlap_(const std::vector<SiteTensor3>& bra, const std::vector<SiteTensor3>& ket) {
        Eigen::MatrixXd env = Eigen::MatrixXd::Ones(1, 1);
        for (size_t k = 0; k < bra.size(); ++k) {
            const int br = static_cast<int>(bra[k][0].cols());
            const int kr = static_cast<int>(ket[k][0].cols());
            Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(br, kr);
            for (int s = 0; s < 3; ++s) {
                nxt.noalias() += bra[k][static_cast<size_t>(s)].transpose() * env * ket[k][static_cast<size_t>(s)];
            }
            env.swap(nxt);
        }
        return env(0, 0);
    }

    static std::vector<SiteTensor3> build_aklt_mps_(int n_sites, bool periodic, int edge_sz_sector) {
        SiteTensor3 a_bulk;
        for (int s = 0; s < 3; ++s) a_bulk[static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(2, 2);
        a_bulk[0](0, 1) = std::sqrt(2.0 / 3.0);
        a_bulk[1](0, 0) = -std::sqrt(1.0 / 3.0);
        a_bulk[1](1, 1) = +std::sqrt(1.0 / 3.0);
        a_bulk[2](1, 0) = -std::sqrt(2.0 / 3.0);

        if (!periodic && (edge_sz_sector == 1 || edge_sz_sector == -1)) {
            Eigen::RowVector2d u_l = (edge_sz_sector == 1) ? Eigen::RowVector2d(1.0, 0.0) : Eigen::RowVector2d(0.0, 1.0);
            Eigen::Vector2d v_r = (edge_sz_sector == 1) ? Eigen::Vector2d(0.0, 1.0) : Eigen::Vector2d(1.0, 0.0);
            std::vector<SiteTensor3> out(static_cast<size_t>(n_sites));
            for (int s = 0; s < 3; ++s) {
                out[0][static_cast<size_t>(s)] = u_l * a_bulk[static_cast<size_t>(s)];
                out[static_cast<size_t>(n_sites - 1)][static_cast<size_t>(s)] = a_bulk[static_cast<size_t>(s)] * v_r;
            }
            for (int k = 1; k < n_sites - 1; ++k) out[static_cast<size_t>(k)] = a_bulk;
            canonicalize_mps_right_(out);
            return out;
        }

        // Exact chi = 4 open embedding of Tr(A^{(m_0)} ... A^{(m_{L-1})}): A_4^{(m)} = A_bulk^{(m)} (x) I_2
        SiteTensor3 a4;
        for (int s = 0; s < 3; ++s) {
            a4[static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(4, 4);
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    a4[static_cast<size_t>(s)].block<2, 2>(2 * r, 2 * c) =
                        a_bulk[static_cast<size_t>(s)](r, c) * Eigen::Matrix2d::Identity();
                }
            }
        }
        Eigen::RowVector4d bell_l(1.0, 0.0, 0.0, 1.0);
        Eigen::Vector4d bell_r(1.0, 0.0, 0.0, 1.0);
        std::vector<SiteTensor3> out(static_cast<size_t>(n_sites));
        for (int s = 0; s < 3; ++s) {
            out[0][static_cast<size_t>(s)] = bell_l * a4[static_cast<size_t>(s)];
            out[static_cast<size_t>(n_sites - 1)][static_cast<size_t>(s)] = a4[static_cast<size_t>(s)] * bell_r;
        }
        for (int k = 1; k < n_sites - 1; ++k) out[static_cast<size_t>(k)] = a4;
        canonicalize_mps_right_(out);
        return out;
    }

    std::vector<std::vector<SiteTensor3>> build_seed_mps_list_(std::optional<int> sz_sec) const {
        std::vector<std::vector<SiteTensor3>> seeds;
        const int edge_sec = (periodic_ || !sz_sec.has_value() || *sz_sec == 0) ? 0 : ((*sz_sec > 0) ? 1 : -1);
        if (!sz_sec.has_value() || std::abs(*sz_sec) <= 1) {
            seeds.push_back(build_aklt_mps_(n_sites_, periodic_, edge_sec));
        }
        auto make_prod = [&](const std::vector<int>& cfg) {
            std::vector<SiteTensor3> t(static_cast<size_t>(n_sites_));
            for (int i = 0; i < n_sites_; ++i) {
                for (int s = 0; s < 3; ++s) t[static_cast<size_t>(i)][static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(1, 1);
                t[static_cast<size_t>(i)][static_cast<size_t>(cfg[static_cast<size_t>(i)])](0, 0) = 1.0;
            }
            return t;
        };
        if (!sz_sec.has_value() || *sz_sec == 0) {
            seeds.push_back(make_prod(std::vector<int>(static_cast<size_t>(n_sites_), 1)));
            std::vector<int> neel(static_cast<size_t>(n_sites_), 1);
            for (int i = 0; i + 1 < n_sites_; i += 2) {
                neel[static_cast<size_t>(i)] = 0;
                neel[static_cast<size_t>(i + 1)] = 2;
            }
            seeds.push_back(make_prod(neel));
        } else {
            int rem = *sz_sec;
            std::vector<int> cfg(static_cast<size_t>(n_sites_), 1);
            for (int i = 0; i < n_sites_; ++i) {
                if (rem > 0) {
                    cfg[static_cast<size_t>(i)] = 0;
                    --rem;
                } else if (rem < 0) {
                    cfg[static_cast<size_t>(i)] = 2;
                    ++rem;
                }
            }
            seeds.push_back(make_prod(cfg));
        }
        return seeds;
    }

    static double solve_two_site_lanczos_(
        const std::vector<Eigen::MatrixXd>& l_env,
        const FsaMpoSite& w1,
        const FsaMpoSite& w2,
        const std::vector<Eigen::MatrixXd>& r_env,
        Eigen::VectorXd& theta_vec,
        int cl,
        int cr,
        int max_iter,
        const Eigen::VectorXd* ortho_phi = nullptr,
        double ortho_weight = 0.0
    ) {
        const int dim_th = 9 * cl * cr;
        const int dm = w1.dim_r;

        // Pre-index active u_l at w1 and active u_r at w2
        std::vector<int> active_uls;
        for (const auto& e : w1.entries) {
            if (std::find(active_uls.begin(), active_uls.end(), e.u_l) == active_uls.end()) {
                active_uls.push_back(e.u_l);
            }
        }
        std::sort(active_uls.begin(), active_uls.end());
        std::vector<int> active_urs;
        for (const auto& e : w2.entries) {
            if (std::find(active_urs.begin(), active_urs.end(), e.u_r) == active_urs.end()) {
                active_urs.push_back(e.u_r);
            }
        }
        std::sort(active_urs.begin(), active_urs.end());

        std::vector<Eigen::MatrixXd> r_env_t(static_cast<size_t>(w2.dim_r));
        for (int ur : active_urs) {
            r_env_t[static_cast<size_t>(ur)] = r_env[static_cast<size_t>(ur)].transpose();
        }

        std::vector<std::array<Eigen::MatrixXd, 9>> l_th(static_cast<size_t>(w1.dim_l));
        for (int ul : active_uls) {
            for (int s12 = 0; s12 < 9; ++s12) {
                l_th[static_cast<size_t>(ul)][static_cast<size_t>(s12)].resize(cl, cr);
            }
        }
        std::vector<std::array<Eigen::MatrixXd, 9>> g_mid(static_cast<size_t>(dm));
        std::vector<uint8_t> g_act(static_cast<size_t>(dm), 0);
        std::vector<std::array<Eigen::MatrixXd, 9>> q_ur(static_cast<size_t>(w2.dim_r));
        std::vector<uint8_t> q_act(static_cast<size_t>(w2.dim_r), 0);

        const std::size_t n_l_tasks = active_uls.size() * 9;
        const int64_t l_flops = static_cast<int64_t>(n_l_tasks) * static_cast<int64_t>(cl) *
                                static_cast<int64_t>(cl) * static_cast<int64_t>(cr) * 2;
        const int64_t r_flops = static_cast<int64_t>(active_urs.size()) * 9 * static_cast<int64_t>(cl) *
                                static_cast<int64_t>(cr) * static_cast<int64_t>(cr) * 2;

        auto apply_heff = [&](const Eigen::VectorXd& v_in, Eigen::VectorXd& v_out) {
            // 1. Multiply L_env[u_l] * Theta_{s1, s2} once per active u_l
            parallel_for_persistent_chunks(
                n_l_tasks,
                std::size_t{3},
                l_flops,
                int64_t{65536},
                [&](std::size_t t0, std::size_t t1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
                    for (std::size_t t = t0; t < t1; ++t) {
                        const int ul = active_uls[t / 9];
                        const int s12 = static_cast<int>(t % 9);
                        Eigen::Map<const Eigen::MatrixXd> th_blk(v_in.data() + s12 * cl * cr, cl, cr);
                        l_th[static_cast<size_t>(ul)][static_cast<size_t>(s12)].noalias() =
                            l_env[static_cast<size_t>(ul)] * th_blk;
                    }
                }
            );
            // 2. Accumulate into G_mid[u_m][3*s1_out + s2]
            std::fill(g_act.begin(), g_act.end(), 0);
            for (const auto& e1 : w1.entries) {
                const size_t um = static_cast<size_t>(e1.u_r);
                if (!g_act[um]) {
                    for (int idx = 0; idx < 9; ++idx) g_mid[um][static_cast<size_t>(idx)] = Eigen::MatrixXd::Zero(cl, cr);
                    g_act[um] = 1;
                }
                const auto& src = l_th[static_cast<size_t>(e1.u_l)];
                for (int s1p = 0; s1p < 3; ++s1p) {
                    for (int s1 = 0; s1 < 3; ++s1) {
                        const double c = e1.op(s1p, s1);
                        if (std::abs(c) > 1e-15) {
                            for (int s2 = 0; s2 < 3; ++s2) {
                                g_mid[um][static_cast<size_t>(3 * s1p + s2)].noalias() +=
                                    c * src[static_cast<size_t>(3 * s1 + s2)];
                            }
                        }
                    }
                }
            }
            // 3. Apply w2(u_m -> u_r) into Q_ur[u_r][3*s1_out + s2_out]
            std::fill(q_act.begin(), q_act.end(), 0);
            for (const auto& e2 : w2.entries) {
                const size_t um = static_cast<size_t>(e2.u_l);
                if (!g_act[um]) continue;
                const size_t ur = static_cast<size_t>(e2.u_r);
                if (!q_act[ur]) {
                    for (int idx = 0; idx < 9; ++idx) q_ur[ur][static_cast<size_t>(idx)] = Eigen::MatrixXd::Zero(cl, cr);
                    q_act[ur] = 1;
                }
                for (int s2p = 0; s2p < 3; ++s2p) {
                    for (int s2 = 0; s2 < 3; ++s2) {
                        const double c = e2.op(s2p, s2);
                        if (std::abs(c) > 1e-15) {
                            for (int s1p = 0; s1p < 3; ++s1p) {
                                q_ur[ur][static_cast<size_t>(3 * s1p + s2p)].noalias() +=
                                    c * g_mid[um][static_cast<size_t>(3 * s1p + s2)];
                            }
                        }
                    }
                }
            }
            // 4. Multiply on right by R_env[u_r]^T across disjoint output blocks s12p = 0..8
            v_out.resize(dim_th);
            parallel_for_persistent_chunks(
                std::size_t{9},
                std::size_t{2},
                r_flops,
                int64_t{65536},
                [&](std::size_t s0, std::size_t s1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
                    for (std::size_t sp = s0; sp < s1; ++sp) {
                        const int s12p = static_cast<int>(sp);
                        Eigen::Map<Eigen::MatrixXd> out_blk(v_out.data() + s12p * cl * cr, cl, cr);
                        out_blk.setZero();
                        for (int ur : active_urs) {
                            if (!q_act[static_cast<size_t>(ur)]) continue;
                            out_blk.noalias() +=
                                q_ur[static_cast<size_t>(ur)][static_cast<size_t>(s12p)] * r_env_t[static_cast<size_t>(ur)];
                        }
                    }
                }
            );
            if (ortho_phi != nullptr && ortho_weight > 0.0) {
                v_out.noalias() += (ortho_weight * ortho_phi->dot(v_in)) * (*ortho_phi);
            }
        };

        if (theta_vec.norm() < 1e-14) {
            theta_vec = Eigen::VectorXd::Constant(dim_th, 1.0 / std::sqrt(static_cast<double>(dim_th)));
        } else {
            theta_vec.normalize();
        }
        const int n_steps = std::min(max_iter, dim_th);
        std::vector<Eigen::VectorXd> basis;
        basis.reserve(static_cast<size_t>(n_steps));
        basis.push_back(theta_vec);
        std::vector<double> alphas, betas;

        Eigen::VectorXd w(dim_th);
        apply_heff(basis[0], w);
        const double a0 = basis[0].dot(w);
        alphas.push_back(a0);
        w.noalias() -= a0 * basis[0];

        for (int it = 1; it < n_steps; ++it) {
            const double b_val = w.norm();
            if (b_val < 1e-11) break;
            Eigen::VectorXd vn = w / b_val;
            for (const auto& pv : basis) {
                vn.noalias() -= pv.dot(vn) * pv;
            }
            const double nv = vn.norm();
            if (nv < 1e-13) break;
            vn /= nv;
            betas.push_back(b_val);
            basis.push_back(std::move(vn));
            apply_heff(basis.back(), w);
            w.noalias() -= b_val * basis[basis.size() - 2];
            const double ak = basis.back().dot(w);
            alphas.push_back(ak);
            w.noalias() -= ak * basis.back();
        }

        const int mk = static_cast<int>(alphas.size());
        Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(mk, mk);
        for (int i = 0; i < mk; ++i) tri(i, i) = alphas[static_cast<size_t>(i)];
        for (int i = 0; i < static_cast<int>(betas.size()); ++i) {
            tri(i, i + 1) = betas[static_cast<size_t>(i)];
            tri(i + 1, i) = betas[static_cast<size_t>(i)];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(tri);
        const double emin = es.eigenvalues()(0);
        const Eigen::VectorXd y = es.eigenvectors().col(0);
        theta_vec.setZero(dim_th);
        for (int i = 0; i < mk; ++i) {
            theta_vec.noalias() += y(i) * basis[static_cast<size_t>(i)];
        }
        theta_vec.normalize();
        return emin;
    }

    void run_dmrg_single_trial_(
        const FsaMpo& mpo_opt,
        const FsaMpo& /*mpo_phys*/,
        int chi_max,
        int n_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        const std::vector<SiteTensor3>* init_mps,
        IncumbentState& out_state,
        bool /*unused*/,
        const std::vector<SiteTensor3>* ortho_mps = nullptr,
        double ortho_weight = 0.0
    ) const {
        const int n = n_sites_;
        const int chi_cap = std::max(2, chi_max);
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);

        std::vector<SiteTensor3> mps(static_cast<size_t>(n));
        if (init_mps != nullptr) {
            mps = *init_mps;
            // Add tiny symmetry-safe perturbation if bond dim is 1 so 2-site DMRG explores full chi_cap smoothly
            for (int k = 0; k < n; ++k) {
                for (int s = 0; s < 3; ++s) {
                    auto& mat = mps[static_cast<size_t>(k)][static_cast<size_t>(s)];
                    for (int r = 0; r < mat.rows(); ++r) {
                        for (int c = 0; c < mat.cols(); ++c) {
                            mat(r, c) += 1e-3 * nd(rng);
                        }
                    }
                }
            }
        } else {
            const int ci = std::min(chi_cap, 8);
            for (int k = 0; k < n; ++k) {
                const int cl = (k == 0) ? 1 : ci;
                const int cr = (k == n - 1) ? 1 : ci;
                for (int s = 0; s < 3; ++s) {
                    mps[static_cast<size_t>(k)][static_cast<size_t>(s)] =
                        Eigen::MatrixXd::NullaryExpr(cl, cr, [&]() { return nd(rng); });
                }
            }
        }
        canonicalize_mps_right_(mps);

        std::vector<std::vector<Eigen::MatrixXd>> l_envs(static_cast<size_t>(n + 1));
        std::vector<std::vector<Eigen::MatrixXd>> r_envs(static_cast<size_t>(n + 1));
        l_envs[0] = {Eigen::MatrixXd::Ones(1, 1)};
        r_envs[static_cast<size_t>(n)] = {Eigen::MatrixXd::Ones(1, 1)};
        for (int k = n - 1; k > 0; --k) {
            r_envs[static_cast<size_t>(k)] =
                push_right_mpo_(r_envs[static_cast<size_t>(k + 1)], mps[static_cast<size_t>(k)], mpo_opt.sites[static_cast<size_t>(k)]);
        }

        const bool use_ortho = (ortho_mps != nullptr && ortho_weight > 0.0);
        auto push_ov_left = [](const Eigen::MatrixXd& ov_l, const SiteTensor3& bk, const SiteTensor3& ak) -> Eigen::MatrixXd {
            const int br = static_cast<int>(bk[0].cols());
            const int ar = static_cast<int>(ak[0].cols());
            Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(br, ar);
            for (int s = 0; s < 3; ++s) {
                nxt.noalias() += bk[static_cast<size_t>(s)].transpose() * ov_l * ak[static_cast<size_t>(s)];
            }
            return nxt;
        };
        auto push_ov_right = [](const Eigen::MatrixXd& ov_r, const SiteTensor3& bk, const SiteTensor3& ak) -> Eigen::MatrixXd {
            const int bl = static_cast<int>(bk[0].rows());
            const int al = static_cast<int>(ak[0].rows());
            Eigen::MatrixXd prv = Eigen::MatrixXd::Zero(bl, al);
            for (int s = 0; s < 3; ++s) {
                prv.noalias() += bk[static_cast<size_t>(s)] * ov_r * ak[static_cast<size_t>(s)].transpose();
            }
            return prv;
        };
        std::vector<Eigen::MatrixXd> ov_l_envs(static_cast<size_t>(n + 1), Eigen::MatrixXd::Ones(1, 1));
        std::vector<Eigen::MatrixXd> ov_r_envs(static_cast<size_t>(n + 1), Eigen::MatrixXd::Ones(1, 1));
        if (use_ortho) {
            for (int k = n - 1; k > 0; --k) {
                ov_r_envs[static_cast<size_t>(k)] =
                    push_ov_right(ov_r_envs[static_cast<size_t>(k + 1)], (*ortho_mps)[static_cast<size_t>(k)], mps[static_cast<size_t>(k)]);
            }
        }

        std::vector<double> sweep_hist;
        Eigen::VectorXd bond_ent = Eigen::VectorXd::Zero(n - 1);
        double prev_e = std::numeric_limits<double>::infinity();

        auto update_bond = [&](int i, bool moving_right) -> double {
            const int cl = static_cast<int>(mps[static_cast<size_t>(i)][0].rows());
            const int cr = static_cast<int>(mps[static_cast<size_t>(i + 1)][0].cols());
            Eigen::VectorXd th(9 * cl * cr);
            for (int s1 = 0; s1 < 3; ++s1) {
                for (int s2 = 0; s2 < 3; ++s2) {
                    Eigen::Map<Eigen::MatrixXd> blk(th.data() + (3 * s1 + s2) * cl * cr, cl, cr);
                    blk.noalias() =
                        mps[static_cast<size_t>(i)][static_cast<size_t>(s1)] * mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s2)];
                }
            }
            Eigen::VectorXd phi_vec;
            if (use_ortho) {
                phi_vec.resize(9 * cl * cr);
                const Eigen::MatrixXd ov_lt = ov_l_envs[static_cast<size_t>(i)].transpose();
                const Eigen::MatrixXd& ov_r = ov_r_envs[static_cast<size_t>(i + 2)];
                const auto& bi = (*ortho_mps)[static_cast<size_t>(i)];
                const auto& bip1 = (*ortho_mps)[static_cast<size_t>(i + 1)];
                for (int s1 = 0; s1 < 3; ++s1) {
                    const Eigen::MatrixXd lt_b1 = ov_lt * bi[static_cast<size_t>(s1)];
                    for (int s2 = 0; s2 < 3; ++s2) {
                        Eigen::Map<Eigen::MatrixXd> pblk(phi_vec.data() + (3 * s1 + s2) * cl * cr, cl, cr);
                        pblk.noalias() = (lt_b1 * bip1[static_cast<size_t>(s2)]) * ov_r;
                    }
                }
            }
            const double e_b = solve_two_site_lanczos_(
                l_envs[static_cast<size_t>(i)], mpo_opt.sites[static_cast<size_t>(i)],
                mpo_opt.sites[static_cast<size_t>(i + 1)], r_envs[static_cast<size_t>(i + 2)],
                th, cl, cr, lanczos_iter, use_ortho ? &phi_vec : nullptr, ortho_weight
            );

            // Reshape Theta(s1, cl; s2, cr) -> (3*cl, 3*cr) for SVD
            Eigen::MatrixXd mat_svd(3 * cl, 3 * cr);
            for (int s1 = 0; s1 < 3; ++s1) {
                for (int s2 = 0; s2 < 3; ++s2) {
                    Eigen::Map<const Eigen::MatrixXd> blk(th.data() + (3 * s1 + s2) * cl * cr, cl, cr);
                    mat_svd.block(s1 * cl, s2 * cr, cl, cr) = blk;
                }
            }
            Eigen::BDCSVD<Eigen::MatrixXd> svd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd sv = svd.singularValues();
            int keep = std::min<int>(chi_cap, static_cast<int>(sv.size()));
            while (keep > 1 && sv(keep - 1) < 1e-12) --keep;
            Eigen::VectorXd sk = sv.head(keep);
            if (sk.norm() > 0.0) sk /= sk.norm();

            double s_vn = 0.0;
            for (int r = 0; r < keep; ++r) {
                const double p = sk(r) * sk(r);
                if (p > 1e-16) s_vn -= p * std::log(p);
            }
            bond_ent(i) = s_vn;

            const Eigen::MatrixXd uk = svd.matrixU().leftCols(keep);
            const Eigen::MatrixXd vhk = svd.matrixV().leftCols(keep).transpose();
            if (moving_right) {
                for (int s1 = 0; s1 < 3; ++s1) {
                    mps[static_cast<size_t>(i)][static_cast<size_t>(s1)] = uk.block(s1 * cl, 0, cl, keep);
                }
                const Eigen::MatrixXd sv_vh = sk.asDiagonal() * vhk;
                for (int s2 = 0; s2 < 3; ++s2) {
                    mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s2)] = sv_vh.block(0, s2 * cr, keep, cr);
                }
                l_envs[static_cast<size_t>(i + 1)] =
                    push_left_mpo_(l_envs[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], mpo_opt.sites[static_cast<size_t>(i)]);
                if (use_ortho) {
                    ov_l_envs[static_cast<size_t>(i + 1)] =
                        push_ov_left(ov_l_envs[static_cast<size_t>(i)], (*ortho_mps)[static_cast<size_t>(i)], mps[static_cast<size_t>(i)]);
                }
            } else {
                const Eigen::MatrixXd u_sv = uk * sk.asDiagonal();
                for (int s1 = 0; s1 < 3; ++s1) {
                    mps[static_cast<size_t>(i)][static_cast<size_t>(s1)] = u_sv.block(s1 * cl, 0, cl, keep);
                }
                for (int s2 = 0; s2 < 3; ++s2) {
                    mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s2)] = vhk.block(0, s2 * cr, keep, cr);
                }
                r_envs[static_cast<size_t>(i + 1)] = push_right_mpo_(
                    r_envs[static_cast<size_t>(i + 2)], mps[static_cast<size_t>(i + 1)], mpo_opt.sites[static_cast<size_t>(i + 1)]
                );
                if (use_ortho) {
                    ov_r_envs[static_cast<size_t>(i + 1)] = push_ov_right(
                        ov_r_envs[static_cast<size_t>(i + 2)], (*ortho_mps)[static_cast<size_t>(i + 1)], mps[static_cast<size_t>(i + 1)]
                    );
                }
            }
            return e_b;
        };

        for (int sw = 0; sw < std::max(1, n_sweeps); ++sw) {
            double e_last = prev_e;
            for (int i = 0; i < n - 1; ++i) e_last = update_bond(i, true);
            for (int i = n - 2; i >= 0; --i) e_last = update_bond(i, false);
            sweep_hist.push_back(e_last);
            if (sw >= 1 && std::abs(e_last - prev_e) < tol) break;
            prev_e = e_last;
        }

        canonicalize_mps_right_(mps);
        double e_opt_final = mpo_expectation_(mpo_opt, mps);  // variational penalized energy for STM comparison
        if (use_ortho) {
            const double ov = mps_overlap_(*ortho_mps, mps);
            e_opt_final += ortho_weight * ov * ov;
        }
        out_state.energy = e_opt_final;
        out_state.tensors = std::move(mps);
        out_state.sweep_energies = Eigen::Map<const Eigen::VectorXd>(sweep_hist.data(), sweep_hist.size());
        out_state.bond_entropies = bond_ent;
        out_state.chi_max = chi_cap;
    }

    void finalize_mps_observables_(const FsaMpo& mpo_phys, IncumbentState& st, bool compute_variance) const {
        Spin1ObservablesCpp& obs = st.obs;
        obs.local_dim = 3;
        obs.num_sites = n_sites_;
        obs.bc = periodic_ ? "periodic" : "open";
        obs.sector_dimension = sector_dim_;

        const double e_phys = mpo_expectation_(mpo_phys, st.tensors);
        obs.energy = e_phys;
        obs.energy_per_spin = e_phys / static_cast<double>(n_sites_);
        obs.energy_per_bond = e_phys / static_cast<double>(bonds_.size());
        obs.energy_variance =
            compute_variance ? std::max(0.0, mpo_expectation_squared_(mpo_phys, st.tensors) - e_phys * e_phys) : 0.0;
        obs.sweep_energies = st.sweep_energies;
        obs.bond_entropies = st.bond_entropies;
        obs.chi_max = st.chi_max;

        int max_bd = 1;
        for (const auto& t : st.tensors) {
            max_bd = std::max({max_bd, static_cast<int>(t[0].rows()), static_cast<int>(t[0].cols())});
        }
        obs.max_bond_dim_used = max_bd;

        const Eigen::VectorXd sch = mps_schmidt_spectrum_(st.tensors, n_sites_ / 2);
        double s_half = 0.0;
        const int nk = std::min<int>(12, static_cast<int>(sch.size()));
        obs.entanglement_spectrum.resize(static_cast<size_t>(nk));
        for (int i = 0; i < sch.size(); ++i) {
            if (sch(i) > 1e-16) s_half -= sch(i) * std::log(sch(i));
            if (i < nk) obs.entanglement_spectrum[static_cast<size_t>(i)] = sch(i);
        }
        obs.half_cut_entropy = s_half;
        obs.spt_entanglement_doublet_splitting = doublet_splitting_(obs.entanglement_spectrum);

        evaluate_mps_correlations_(st.tensors, obs);

        if (is_aklt_point()) {
            const int n_bonds = periodic_ ? n_sites_ : (n_sites_ - 1);
            obs.has_aklt_check = true;
            obs.aklt_exact_energy_abs_error = std::abs(e_phys - (-(2.0 / 3.0) * J_ * static_cast<double>(n_bonds)));
            if (periodic_ || (u1_sz_conserved() && (sz_target_ == 1 || sz_target_ == -1))) {
                const int esec = periodic_ ? 0 : sz_target_;
                const auto ref_mps = build_aklt_mps_(n_sites_, periodic_, esec);
                const double ov = std::abs(mps_overlap_(ref_mps, st.tensors));
                obs.has_aklt_fidelity = true;
                obs.aklt_exact_mps_fidelity = std::min(1.0, ov * ov);
            }
        }
        obs.phase_diagnosis = classify_spin1_regime_(obs);
    }

    void evaluate_mps_correlations_(const std::vector<SiteTensor3>& mps_in, Spin1ObservablesCpp& obs) const {
        std::vector<SiteTensor3> mps = mps_in;
        canonicalize_mps_right_(mps);
        const int n = n_sites_;
        const Eigen::Matrix3d sz = spin1_sz_();
        const Eigen::Matrix3d sz2 = spin1_sz2_();
        const Eigen::Matrix3d sx = spin1_sx_();
        const Eigen::Matrix3d yim = spin1_sy_imag_();
        const Eigen::Matrix3d str_mid = spin1_exp_ipi_sz_();

        auto step_op = [](const Eigen::MatrixXd& env, const SiteTensor3& ak, const Eigen::Matrix3d* op) -> Eigen::MatrixXd {
            const int cr = static_cast<int>(ak[0].cols());
            Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(cr, cr);
            if (op == nullptr) {
                for (int s = 0; s < 3; ++s) {
                    nxt.noalias() += ak[static_cast<size_t>(s)].transpose() * env * ak[static_cast<size_t>(s)];
                }
            } else {
                for (int sout = 0; sout < 3; ++sout) {
                    for (int sin = 0; sin < 3; ++sin) {
                        const double c = (*op)(sout, sin);
                        if (std::abs(c) > 1e-15) {
                            nxt.noalias() += c * (ak[static_cast<size_t>(sout)].transpose() * env * ak[static_cast<size_t>(sin)]);
                        }
                    }
                }
            }
            return nxt;
        };

        std::vector<Eigen::MatrixXd> l_id(static_cast<size_t>(n + 1));
        l_id[0] = Eigen::MatrixXd::Ones(1, 1);
        for (int k = 0; k < n; ++k) {
            l_id[static_cast<size_t>(k + 1)] = step_op(l_id[static_cast<size_t>(k)], mps[static_cast<size_t>(k)], nullptr);
        }

        obs.local_sz.resize(static_cast<size_t>(n), 0.0);
        Eigen::MatrixXd str_mat = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd zz_mat = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd ss_mat = Eigen::MatrixXd::Zero(n, n);
        const Eigen::Matrix3d neg_sz = -sz;

        for (int i = 0; i < n; ++i) {
            obs.local_sz[static_cast<size_t>(i)] = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &sz).trace();
            zz_mat(i, i) = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &sz2).trace();
            ss_mat(i, i) = 2.0;

            Eigen::MatrixXd env_str = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &neg_sz);
            Eigen::MatrixXd env_zz = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &sz);
            Eigen::MatrixXd env_xx = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &sx);
            Eigen::MatrixXd env_yy = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &yim);

            for (int j = i + 1; j < n; ++j) {
                const double c_str = step_op(env_str, mps[static_cast<size_t>(j)], &sz).trace();
                const double c_zz = step_op(env_zz, mps[static_cast<size_t>(j)], &sz).trace();
                const double c_xx = step_op(env_xx, mps[static_cast<size_t>(j)], &sx).trace();
                // S_i^y S_j^y = (-i Y_im)_i (-i Y_im)_j = -(Y_im)_i (Y_im)_j
                const double c_yy = -step_op(env_yy, mps[static_cast<size_t>(j)], &yim).trace();

                str_mat(i, j) = str_mat(j, i) = c_str;
                zz_mat(i, j) = zz_mat(j, i) = c_zz;
                ss_mat(i, j) = ss_mat(j, i) = c_xx + c_yy + c_zz;

                if (j < n - 1) {
                    env_str = step_op(env_str, mps[static_cast<size_t>(j)], &str_mid);
                    env_zz = step_op(env_zz, mps[static_cast<size_t>(j)], nullptr);
                    env_xx = step_op(env_xx, mps[static_cast<size_t>(j)], nullptr);
                    env_yy = step_op(env_yy, mps[static_cast<size_t>(j)], nullptr);
                }
            }
        }

        package_correlation_summaries_(str_mat, zz_mat, ss_mat, obs);
    }

    // ------------------------------------------------------------------------
    // Bipartite Sector Lanczos ED Implementation
    // ------------------------------------------------------------------------
    BipartiteSectorSolution solve_bipartite_sector_lanczos_(
        std::optional<int> sz_sec,
        bool compute_intra_gap,
        int max_iter,
        double tol,
        uint64_t seed
    ) const {
        BipartiteSectorSolution sol;
        const int n = n_sites_;
        sol.n_a = n / 2;
        sol.n_b = n - sol.n_a;
        const int d_a = static_cast<int>(pow3_i64_(sol.n_a));
        const int d_b = static_cast<int>(pow3_i64_(sol.n_b));

        sol.strides_a.resize(static_cast<size_t>(sol.n_a));
        for (int p = 0; p < sol.n_a; ++p) sol.strides_a[static_cast<size_t>(p)] = static_cast<int>(pow3_i64_(sol.n_a - 1 - p));
        sol.strides_b.resize(static_cast<size_t>(sol.n_b));
        for (int p = 0; p < sol.n_b; ++p) sol.strides_b[static_cast<size_t>(p)] = static_cast<int>(pow3_i64_(sol.n_b - 1 - p));

        sol.dig_a.resize(static_cast<size_t>(d_a * sol.n_a));
        std::vector<int> qa_all(static_cast<size_t>(d_a), 0);
        for (int c = 0; c < d_a; ++c) {
            int rem = c, qsum = 0;
            for (int p = sol.n_a - 1; p >= 0; --p) {
                const int dg = rem % 3;
                rem /= 3;
                sol.dig_a[static_cast<size_t>(c * sol.n_a + p)] = static_cast<int8_t>(dg);
                qsum += (1 - dg);
            }
            qa_all[static_cast<size_t>(c)] = qsum;
        }

        sol.dig_b.resize(static_cast<size_t>(d_b * sol.n_b));
        std::vector<int> qb_all(static_cast<size_t>(d_b), 0);
        for (int c = 0; c < d_b; ++c) {
            int rem = c, qsum = 0;
            for (int p = sol.n_b - 1; p >= 0; --p) {
                const int dg = rem % 3;
                rem /= 3;
                sol.dig_b[static_cast<size_t>(c * sol.n_b + p)] = static_cast<int8_t>(dg);
                qsum += (1 - dg);
            }
            qb_all[static_cast<size_t>(c)] = qsum;
        }

        if (sz_sec.has_value()) {
            std::map<int, std::vector<int>> a_by_q, b_by_q;
            for (int c = 0; c < d_a; ++c) a_by_q[qa_all[static_cast<size_t>(c)]].push_back(c);
            for (int c = 0; c < d_b; ++c) b_by_q[qb_all[static_cast<size_t>(c)]].push_back(c);
            int64_t off = 0;
            for (auto& [qa, ca_vec] : a_by_q) {
                const int qb = *sz_sec - qa;
                auto itb = b_by_q.find(qb);
                if (itb == b_by_q.end()) continue;
                const int64_t sz_blk = static_cast<int64_t>(ca_vec.size()) * static_cast<int64_t>(itb->second.size());
                sol.blocks.push_back({qa, qb, ca_vec, itb->second, off, off + sz_blk});
                off += sz_blk;
            }
            sol.tot_dim = off;
        } else {
            std::vector<int> ca_all(static_cast<size_t>(d_a)), cb_all(static_cast<size_t>(d_b));
            std::iota(ca_all.begin(), ca_all.end(), 0);
            std::iota(cb_all.begin(), cb_all.end(), 0);
            sol.tot_dim = static_cast<int64_t>(d_a) * static_cast<int64_t>(d_b);
            sol.blocks.push_back({0, 0, std::move(ca_all), std::move(cb_all), 0, sol.tot_dim});
        }

        if (sol.tot_dim <= 0) {
            throw std::invalid_argument("Empty Spin-1 sector");
        }
        if (sol.tot_dim > kMaxSectorEdDim) {
            throw std::invalid_argument("Spin-1 sector dimension exceeds MAX_LOCAL_SECTOR_ED_DIM = 650,000");
        }

        sol.rank_a.assign(static_cast<size_t>(d_a), -1);
        sol.rank_b.assign(static_cast<size_t>(d_b), -1);
        for (int bi = 0; bi < static_cast<int>(sol.blocks.size()); ++bi) {
            const auto& blk = sol.blocks[static_cast<size_t>(bi)];
            sol.blk_idx_by_qa[blk.qa] = bi;
            for (int r = 0; r < static_cast<int>(blk.ca.size()); ++r) {
                sol.rank_a[static_cast<size_t>(blk.ca[static_cast<size_t>(r)])] = r;
            }
            for (int c = 0; c < static_cast<int>(blk.cb.size()); ++c) {
                sol.rank_b[static_cast<size_t>(blk.cb[static_cast<size_t>(c)])] = c;
            }
        }

        const Eigen::Matrix3d h1 = onsite_mat_3x3_();
        const auto bond_acc = merged_bonds_();

        auto build_half = [&](int n_sub, int d_sub, const std::vector<int8_t>& dig_sub, const std::vector<int>& strides_sub, int site_off)
            -> std::pair<std::vector<double>, std::vector<IntraHalfOp>> {
            std::vector<double> diag_s(static_cast<size_t>(d_sub), 0.0);
            std::vector<IntraHalfOp> offs;
            for (int p = 0; p < n_sub; ++p) {
                for (int sv = 0; sv < 3; ++sv) {
                    const double dv = h1(sv, sv);
                    std::vector<int> src_c;
                    for (int c = 0; c < d_sub; ++c) {
                        if (dig_sub[static_cast<size_t>(c * n_sub + p)] == sv) {
                            diag_s[static_cast<size_t>(c)] += dv;
                            src_c.push_back(c);
                        }
                    }
                    if (src_c.empty()) continue;
                    for (int sd = 0; sd < 3; ++sd) {
                        if (sd == sv) continue;
                        const double amp = h1(sd, sv);
                        if (std::abs(amp) <= 1e-15) continue;
                        std::vector<int> dst_c(src_c.size());
                        const int delta = (sd - sv) * strides_sub[static_cast<size_t>(p)];
                        for (size_t k = 0; k < src_c.size(); ++k) dst_c[k] = src_c[k] + delta;
                        offs.push_back({std::move(dst_c), src_c, amp});
                    }
                }
            }
            for (const auto& [ij, bmat] : bond_acc) {
                if (ij.first >= site_off && ij.first < site_off + n_sub && ij.second >= site_off && ij.second < site_off + n_sub) {
                    const int pi = ij.first - site_off;
                    const int pj = ij.second - site_off;
                    for (int si = 0; si < 3; ++si) {
                        for (int sj = 0; sj < 3; ++sj) {
                            const int col_idx = 3 * si + sj;
                            const double dv = bmat(col_idx, col_idx);
                            std::vector<int> src_c;
                            for (int c = 0; c < d_sub; ++c) {
                                if (dig_sub[static_cast<size_t>(c * n_sub + pi)] == si &&
                                    dig_sub[static_cast<size_t>(c * n_sub + pj)] == sj) {
                                    diag_s[static_cast<size_t>(c)] += dv;
                                    src_c.push_back(c);
                                }
                            }
                            if (src_c.empty()) continue;
                            for (int sid = 0; sid < 3; ++sid) {
                                for (int sjd = 0; sjd < 3; ++sjd) {
                                    const int row_idx = 3 * sid + sjd;
                                    if (row_idx == col_idx) continue;
                                    const double amp = bmat(row_idx, col_idx);
                                    if (std::abs(amp) <= 1e-15) continue;
                                    const int delta = (sid - si) * strides_sub[static_cast<size_t>(pi)] +
                                                      (sjd - sj) * strides_sub[static_cast<size_t>(pj)];
                                    std::vector<int> dst_c(src_c.size());
                                    for (size_t k = 0; k < src_c.size(); ++k) dst_c[k] = src_c[k] + delta;
                                    offs.push_back({std::move(dst_c), src_c, amp});
                                }
                            }
                        }
                    }
                }
            }
            return {std::move(diag_s), std::move(offs)};
        };

        auto [diag_a_full, off_a_full] = build_half(sol.n_a, d_a, sol.dig_a, sol.strides_a, 0);
        auto [diag_b_full, off_b_full] = build_half(sol.n_b, d_b, sol.dig_b, sol.strides_b, sol.n_a);

        const int n_blks = static_cast<int>(sol.blocks.size());
        std::vector<std::vector<IntraHalfOp>> intra_a(static_cast<size_t>(n_blks)), intra_b(static_cast<size_t>(n_blks));
        for (int bi = 0; bi < n_blks; ++bi) {
            const auto& blk = sol.blocks[static_cast<size_t>(bi)];
            std::vector<uint8_t> in_a(static_cast<size_t>(d_a), 0), in_b(static_cast<size_t>(d_b), 0);
            for (int c : blk.ca) in_a[static_cast<size_t>(c)] = 1;
            for (int c : blk.cb) in_b[static_cast<size_t>(c)] = 1;

            for (const auto& op : off_a_full) {
                std::vector<int> rd, rs;
                for (size_t k = 0; k < op.src.size(); ++k) {
                    const int sc = op.src[k];
                    const int dc = op.dst[k];
                    if (in_a[static_cast<size_t>(sc)] && in_a[static_cast<size_t>(dc)]) {
                        rs.push_back(sol.rank_a[static_cast<size_t>(sc)]);
                        rd.push_back(sol.rank_a[static_cast<size_t>(dc)]);
                    }
                }
                if (!rs.empty()) intra_a[static_cast<size_t>(bi)].push_back({std::move(rd), std::move(rs), op.amp});
            }
            for (const auto& op : off_b_full) {
                std::vector<int> cd, cs;
                for (size_t k = 0; k < op.src.size(); ++k) {
                    const int sc = op.src[k];
                    const int dc = op.dst[k];
                    if (in_b[static_cast<size_t>(sc)] && in_b[static_cast<size_t>(dc)]) {
                        cs.push_back(sol.rank_b[static_cast<size_t>(sc)]);
                        cd.push_back(sol.rank_b[static_cast<size_t>(dc)]);
                    }
                }
                if (!cs.empty()) intra_b[static_cast<size_t>(bi)].push_back({std::move(cd), std::move(cs), op.amp});
            }
        }

        Eigen::VectorXd diag_flat = Eigen::VectorXd::Zero(sol.tot_dim);
        for (int bi = 0; bi < n_blks; ++bi) {
            const auto& blk = sol.blocks[static_cast<size_t>(bi)];
            const int nr = static_cast<int>(blk.ca.size());
            const int nc = static_cast<int>(blk.cb.size());
            // Note: Eigen uses column-major by default; to keep row-major (r * nc + c) identical to Python,
            // we use RowMajor Matrix maps everywhere on psi blocks!
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> d_blk(
                diag_flat.data() + blk.lo, nr, nc
            );
            for (int r = 0; r < nr; ++r) {
                const double da = diag_a_full[static_cast<size_t>(blk.ca[static_cast<size_t>(r)])];
                for (int c = 0; c < nc; ++c) {
                    d_blk(r, c) = da + diag_b_full[static_cast<size_t>(blk.cb[static_cast<size_t>(c)])];
                }
            }
        }

        std::vector<CrossOffOp> cross_ops;
        for (const auto& [ij, bmat] : bond_acc) {
            if (!(ij.first < sol.n_a && ij.second >= sol.n_a)) continue;
            const int pi = ij.first;
            const int pj = ij.second - sol.n_a;
            for (int b_src = 0; b_src < n_blks; ++b_src) {
                const auto& blk = sol.blocks[static_cast<size_t>(b_src)];
                const int nr = static_cast<int>(blk.ca.size());
                const int nc = static_cast<int>(blk.cb.size());
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> d_blk(
                    diag_flat.data() + blk.lo, nr, nc
                );
                for (int si = 0; si < 3; ++si) {
                    std::vector<int> rs;
                    for (int r = 0; r < nr; ++r) {
                        if (sol.dig_a[static_cast<size_t>(blk.ca[static_cast<size_t>(r)] * sol.n_a + pi)] == si) rs.push_back(r);
                    }
                    if (rs.empty()) continue;
                    for (int sj = 0; sj < 3; ++sj) {
                        std::vector<int> cs;
                        for (int c = 0; c < nc; ++c) {
                            if (sol.dig_b[static_cast<size_t>(blk.cb[static_cast<size_t>(c)] * sol.n_b + pj)] == sj) cs.push_back(c);
                        }
                        if (cs.empty()) continue;
                        const int col_idx = 3 * si + sj;
                        const double dv = bmat(col_idx, col_idx);
                        if (std::abs(dv) > 1e-15) {
                            for (int r : rs) {
                                for (int c : cs) d_blk(r, c) += dv;
                            }
                        }
                        for (int sid = 0; sid < 3; ++sid) {
                            for (int sjd = 0; sjd < 3; ++sjd) {
                                const int row_idx = 3 * sid + sjd;
                                if (row_idx == col_idx) continue;
                                const double amp = bmat(row_idx, col_idx);
                                if (std::abs(amp) <= 1e-15) continue;
                                int b_dst = 0;
                                if (sz_sec.has_value()) {
                                    if ((sid + sjd) != (si + sj)) continue;
                                    const int qa_dst = blk.qa + (si - sid);
                                    auto it_d = sol.blk_idx_by_qa.find(qa_dst);
                                    if (it_d == sol.blk_idx_by_qa.end()) continue;
                                    b_dst = it_d->second;
                                }
                                std::vector<int> rd(rs.size()), cd(cs.size());
                                const int da_step = (sid - si) * sol.strides_a[static_cast<size_t>(pi)];
                                const int db_step = (sjd - sj) * sol.strides_b[static_cast<size_t>(pj)];
                                for (size_t k = 0; k < rs.size(); ++k) {
                                    rd[k] = sol.rank_a[static_cast<size_t>(blk.ca[static_cast<size_t>(rs[k])] + da_step)];
                                }
                                for (size_t k = 0; k < cs.size(); ++k) {
                                    cd[k] = sol.rank_b[static_cast<size_t>(blk.cb[static_cast<size_t>(cs[k])] + db_step)];
                                }
                                cross_ops.push_back({b_dst, b_src, std::move(rd), std::move(cd), rs, cs, amp});
                            }
                        }
                    }
                }
            }
        }

        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        auto matvec = [&](const Eigen::VectorXd& v, Eigen::VectorXd& out) {
            out.array() = diag_flat.array() * v.array();
            for (int bi = 0; bi < n_blks; ++bi) {
                const auto& blk = sol.blocks[static_cast<size_t>(bi)];
                const int nr = static_cast<int>(blk.ca.size());
                const int nc = static_cast<int>(blk.cb.size());
                Eigen::Map<const RowMat> vb(v.data() + blk.lo, nr, nc);
                Eigen::Map<RowMat> ob(out.data() + blk.lo, nr, nc);
                for (const auto& op : intra_a[static_cast<size_t>(bi)]) {
                    for (size_t k = 0; k < op.src.size(); ++k) {
                        ob.row(op.dst[k]).noalias() += op.amp * vb.row(op.src[k]);
                    }
                }
                for (const auto& op : intra_b[static_cast<size_t>(bi)]) {
                    for (size_t k = 0; k < op.src.size(); ++k) {
                        ob.col(op.dst[k]).noalias() += op.amp * vb.col(op.src[k]);
                    }
                }
            }
            for (const auto& cop : cross_ops) {
                const auto& bs = sol.blocks[static_cast<size_t>(cop.b_src)];
                const auto& bd = sol.blocks[static_cast<size_t>(cop.b_dst)];
                Eigen::Map<const RowMat> vs(v.data() + bs.lo, static_cast<int>(bs.ca.size()), static_cast<int>(bs.cb.size()));
                Eigen::Map<RowMat> od(out.data() + bd.lo, static_cast<int>(bd.ca.size()), static_cast<int>(bd.cb.size()));
                for (size_t ri = 0; ri < cop.rs.size(); ++ri) {
                    const int r_s = cop.rs[ri];
                    const int r_d = cop.rd[ri];
                    for (size_t ci = 0; ci < cop.cs.size(); ++ci) {
                        od(r_d, cop.cd[ci]) += cop.amp * vs(r_s, cop.cs[ci]);
                    }
                }
            }
        };

        if (sol.tot_dim <= 64) {
            const int td = static_cast<int>(sol.tot_dim);
            Eigen::MatrixXd hd(td, td);
            Eigen::VectorXd ek = Eigen::VectorXd::Zero(td), col_v(td);
            for (int c = 0; c < td; ++c) {
                ek.setZero();
                ek(c) = 1.0;
                matvec(ek, col_v);
                hd.col(c) = col_v;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(hd);
            sol.energy = es.eigenvalues()(0);
            sol.psi0 = es.eigenvectors().col(0);
            if (compute_intra_gap && td >= 2) {
                sol.has_e1 = true;
                sol.e1 = es.eigenvalues()(1);
            }
        } else {
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            Eigen::VectorXd v_start(sol.tot_dim);
            for (int64_t i = 0; i < sol.tot_dim; ++i) v_start(i) = nd(rng);
            v_start.normalize();

            auto two_pass = [&](const Eigen::VectorXd& v_init, const Eigen::VectorXd* ortho) -> std::pair<double, Eigen::VectorXd> {
                Eigen::VectorXd v = v_init;
                if (ortho != nullptr) v.noalias() -= ortho->dot(v) * (*ortho);
                v.normalize();
                Eigen::VectorXd v_prev = Eigen::VectorXd::Zero(sol.tot_dim);
                Eigen::VectorXd w(sol.tot_dim);
                std::vector<double> alphas, betas;
                double b_prev = 0.0;
                const int n_it = static_cast<int>(std::min<int64_t>(max_iter, sol.tot_dim - ((ortho != nullptr) ? 1 : 0)));
                for (int it = 0; it < n_it; ++it) {
                    matvec(v, w);
                    if (it > 0) w.noalias() -= b_prev * v_prev;
                    if (ortho != nullptr) w.noalias() -= ortho->dot(w) * (*ortho);
                    const double ak = v.dot(w);
                    alphas.push_back(ak);
                    w.noalias() -= ak * v;
                    if (ortho != nullptr) w.noalias() -= ortho->dot(w) * (*ortho);
                    const double bk = w.norm();
                    if (bk < tol || it == n_it - 1) break;
                    betas.push_back(bk);
                    v_prev.swap(v);
                    v = w / bk;
                    b_prev = bk;
                }
                const int mk = static_cast<int>(alphas.size());
                Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(mk, mk);
                for (int i = 0; i < mk; ++i) tri(i, i) = alphas[static_cast<size_t>(i)];
                for (int i = 0; i < static_cast<int>(betas.size()); ++i) {
                    tri(i, i + 1) = betas[static_cast<size_t>(i)];
                    tri(i + 1, i) = betas[static_cast<size_t>(i)];
                }
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(tri);
                const double e_low = es.eigenvalues()(0);
                const Eigen::VectorXd y = es.eigenvectors().col(0);

                v = v_init;
                if (ortho != nullptr) v.noalias() -= ortho->dot(v) * (*ortho);
                v.normalize();
                v_prev.setZero();
                Eigen::VectorXd psi = y(0) * v;
                for (int ki = 0; ki < mk - 1; ++ki) {
                    matvec(v, w);
                    if (ki > 0) w.noalias() -= betas[static_cast<size_t>(ki - 1)] * v_prev;
                    if (ortho != nullptr) w.noalias() -= ortho->dot(w) * (*ortho);
                    w.noalias() -= alphas[static_cast<size_t>(ki)] * v;
                    if (ortho != nullptr) w.noalias() -= ortho->dot(w) * (*ortho);
                    const double nw = w.norm();
                    if (nw < 1e-15) break;
                    v_prev.swap(v);
                    v = w / nw;
                    psi.noalias() += y(ki + 1) * v;
                }
                psi.normalize();
                return {e_low, std::move(psi)};
            };

            auto [e0_first, psi0_first] = two_pass(v_start, nullptr);
            Eigen::VectorXd jitter(sol.tot_dim);
            for (int64_t i = 0; i < sol.tot_dim; ++i) jitter(i) = 1e-6 * nd(rng);
            auto [e0_pol, psi0_pol] = two_pass(psi0_first + jitter, nullptr);
            sol.energy = e0_pol;
            sol.psi0 = std::move(psi0_pol);

            if (compute_intra_gap && sol.tot_dim >= 2) {
                Eigen::VectorXd v1_init(sol.tot_dim);
                for (int64_t i = 0; i < sol.tot_dim; ++i) v1_init(i) = nd(rng);
                auto [e1_raw, psi1] = two_pass(v1_init, &sol.psi0);
                Eigen::VectorXd hp0(sol.tot_dim), hp1(sol.tot_dim);
                matvec(sol.psi0, hp0);
                matvec(psi1, hp1);
                Eigen::Matrix2d hsub;
                hsub(0, 0) = sol.psi0.dot(hp0);
                hsub(0, 1) = sol.psi0.dot(hp1);
                hsub(1, 0) = hsub(0, 1);
                hsub(1, 1) = psi1.dot(hp1);
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es2(hsub);
                sol.energy = es2.eigenvalues()(0);
                sol.has_e1 = true;
                sol.e1 = es2.eigenvalues()(1);
                sol.psi0 = es2.eigenvectors()(0, 0) * sol.psi0 + es2.eigenvectors()(1, 0) * psi1;
                sol.psi0.normalize();
            }
        }

        Eigen::VectorXd hpsi(sol.tot_dim);
        matvec(sol.psi0, hpsi);
        sol.energy = sol.psi0.dot(hpsi);
        sol.energy_variance = std::max(0.0, hpsi.squaredNorm() - sol.energy * sol.energy);

        // Exact half-chain Schmidt entanglement spectrum across (n_a, n_b)
        std::vector<double> p_all;
        for (const auto& blk : sol.blocks) {
            const int nr = static_cast<int>(blk.ca.size());
            const int nc = static_cast<int>(blk.cb.size());
            Eigen::Map<const RowMat> mb(sol.psi0.data() + blk.lo, nr, nc);
            const Eigen::MatrixXd mb_col = mb;
            Eigen::BDCSVD<Eigen::MatrixXd> svd(mb_col);
            const auto& sv = svd.singularValues();
            for (int i = 0; i < sv.size(); ++i) p_all.push_back(sv(i) * sv(i));
        }
        std::sort(p_all.begin(), p_all.end(), std::greater<double>());
        double psum = 0.0;
        for (double x : p_all) psum += x;
        if (psum > 0.0) {
            for (double& x : p_all) x /= psum;
        }
        double sh = 0.0;
        for (double x : p_all) {
            if (x > 1e-16) sh -= x * std::log(x);
        }
        sol.half_cut_entropy = sh;
        const int nk = std::min<int>(12, static_cast<int>(p_all.size()));
        sol.entanglement_spectrum.assign(p_all.begin(), p_all.begin() + nk);
        return sol;
    }

    void evaluate_bipartite_sector_correlations_(
        const BipartiteSectorSolution& sol,
        std::optional<int> sz_sec,
        Spin1ObservablesCpp& obs
    ) const {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        const int n = n_sites_;
        const int na = sol.n_a;
        const int nb = sol.n_b;
        const int n_blks = static_cast<int>(sol.blocks.size());

        std::vector<RowMat> prob_blks(static_cast<size_t>(n_blks));
        std::vector<Eigen::VectorXd> row_w(static_cast<size_t>(n_blks));
        std::vector<Eigen::VectorXd> col_w(static_cast<size_t>(n_blks));
        for (int bi = 0; bi < n_blks; ++bi) {
            const auto& blk = sol.blocks[static_cast<size_t>(bi)];
            const int nr = static_cast<int>(blk.ca.size());
            const int nc = static_cast<int>(blk.cb.size());
            Eigen::Map<const RowMat> vb(sol.psi0.data() + blk.lo, nr, nc);
            prob_blks[static_cast<size_t>(bi)] = vb.array().square().matrix();
            row_w[static_cast<size_t>(bi)] = prob_blks[static_cast<size_t>(bi)].rowwise().sum();
            col_w[static_cast<size_t>(bi)] = prob_blks[static_cast<size_t>(bi)].colwise().sum().transpose();
        }

        auto sz_a = [&](int ca, int p) -> double {
            return static_cast<double>(1 - sol.dig_a[static_cast<size_t>(ca * na + p)]);
        };
        auto sz_b = [&](int cb, int p) -> double {
            return static_cast<double>(1 - sol.dig_b[static_cast<size_t>(cb * nb + p)]);
        };
        auto par_a = [&](int ca, int p) -> double {
            return (sol.dig_a[static_cast<size_t>(ca * na + p)] == 1) ? 1.0 : -1.0;
        };
        auto par_b = [&](int cb, int p) -> double {
            return (sol.dig_b[static_cast<size_t>(cb * nb + p)] == 1) ? 1.0 : -1.0;
        };

        obs.local_sz.assign(static_cast<size_t>(n), 0.0);
        for (int p = 0; p < na; ++p) {
            double acc = 0.0;
            for (int bi = 0; bi < n_blks; ++bi) {
                const auto& ca = sol.blocks[static_cast<size_t>(bi)].ca;
                for (int r = 0; r < static_cast<int>(ca.size()); ++r) {
                    acc += sz_a(ca[static_cast<size_t>(r)], p) * row_w[static_cast<size_t>(bi)](r);
                }
            }
            obs.local_sz[static_cast<size_t>(p)] = acc;
        }
        for (int p = 0; p < nb; ++p) {
            double acc = 0.0;
            for (int bi = 0; bi < n_blks; ++bi) {
                const auto& cb = sol.blocks[static_cast<size_t>(bi)].cb;
                for (int c = 0; c < static_cast<int>(cb.size()); ++c) {
                    acc += sz_b(cb[static_cast<size_t>(c)], p) * col_w[static_cast<size_t>(bi)](c);
                }
            }
            obs.local_sz[static_cast<size_t>(na + p)] = acc;
        }

        Eigen::MatrixXd str_mat = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd zz_mat = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd xy_mat = Eigen::MatrixXd::Zero(n, n);

        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            if (i < na) {
                for (int bi = 0; bi < n_blks; ++bi) {
                    const auto& ca = sol.blocks[static_cast<size_t>(bi)].ca;
                    for (int r = 0; r < static_cast<int>(ca.size()); ++r) {
                        const double s = sz_a(ca[static_cast<size_t>(r)], i);
                        acc += (s * s) * row_w[static_cast<size_t>(bi)](r);
                    }
                }
            } else {
                const int p = i - na;
                for (int bi = 0; bi < n_blks; ++bi) {
                    const auto& cb = sol.blocks[static_cast<size_t>(bi)].cb;
                    for (int c = 0; c < static_cast<int>(cb.size()); ++c) {
                        const double s = sz_b(cb[static_cast<size_t>(c)], p);
                        acc += (s * s) * col_w[static_cast<size_t>(bi)](c);
                    }
                }
            }
            zz_mat(i, i) = acc;
        }

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double v_zz = 0.0, v_str = 0.0;
                if (j < na) {
                    for (int bi = 0; bi < n_blks; ++bi) {
                        const auto& ca = sol.blocks[static_cast<size_t>(bi)].ca;
                        for (int r = 0; r < static_cast<int>(ca.size()); ++r) {
                            const int code = ca[static_cast<size_t>(r)];
                            const double zf = sz_a(code, i) * sz_a(code, j);
                            double mid = 1.0;
                            for (int k = i + 1; k < j; ++k) mid *= par_a(code, k);
                            const double w = row_w[static_cast<size_t>(bi)](r);
                            v_zz += zf * w;
                            v_str += (-zf * mid) * w;
                        }
                    }
                } else if (i >= na) {
                    const int pi = i - na, pj = j - na;
                    for (int bi = 0; bi < n_blks; ++bi) {
                        const auto& cb = sol.blocks[static_cast<size_t>(bi)].cb;
                        for (int c = 0; c < static_cast<int>(cb.size()); ++c) {
                            const int code = cb[static_cast<size_t>(c)];
                            const double zf = sz_b(code, pi) * sz_b(code, pj);
                            double mid = 1.0;
                            for (int k = pi + 1; k < pj; ++k) mid *= par_b(code, k);
                            const double w = col_w[static_cast<size_t>(bi)](c);
                            v_zz += zf * w;
                            v_str += (-zf * mid) * w;
                        }
                    }
                } else {
                    const int pi = i, pj = j - na;
                    for (int bi = 0; bi < n_blks; ++bi) {
                        const auto& blk = sol.blocks[static_cast<size_t>(bi)];
                        const int nr = static_cast<int>(blk.ca.size());
                        const int nc = static_cast<int>(blk.cb.size());
                        Eigen::VectorXd fa_zz(nr), fb_zz(nc), fa_st(nr), fb_st(nc);
                        for (int r = 0; r < nr; ++r) {
                            const int code = blk.ca[static_cast<size_t>(r)];
                            fa_zz(r) = sz_a(code, pi);
                            double mid = 1.0;
                            for (int k = pi + 1; k < na; ++k) mid *= par_a(code, k);
                            fa_st(r) = -fa_zz(r) * mid;
                        }
                        for (int c = 0; c < nc; ++c) {
                            const int code = blk.cb[static_cast<size_t>(c)];
                            fb_zz(c) = sz_b(code, pj);
                            double mid = 1.0;
                            for (int k = 0; k < pj; ++k) mid *= par_b(code, k);
                            fb_st(c) = fb_zz(c) * mid;
                        }
                        const auto& pb = prob_blks[static_cast<size_t>(bi)];
                        v_zz += fa_zz.dot(pb * fb_zz);
                        v_str += fa_st.dot(pb * fb_st);
                    }
                }
                zz_mat(i, j) = zz_mat(j, i) = v_zz;
                str_mat(i, j) = str_mat(j, i) = v_str;

                // Transverse <S_i^x S_j^x + S_i^y S_j^y> = <S_i^+ S_j^->
                double v_xy = 0.0;
                if (j < na) {
                    for (int bi = 0; bi < n_blks; ++bi) {
                        const auto& blk = sol.blocks[static_cast<size_t>(bi)];
                        const int nr = static_cast<int>(blk.ca.size());
                        const int nc = static_cast<int>(blk.cb.size());
                        Eigen::Map<const RowMat> vb(sol.psi0.data() + blk.lo, nr, nc);
                        for (int r = 0; r < nr; ++r) {
                            const int code = blk.ca[static_cast<size_t>(r)];
                            const int si = sol.dig_a[static_cast<size_t>(code * na + i)];
                            const int sj = sol.dig_a[static_cast<size_t>(code * na + j)];
                            if ((si == 1 || si == 2) && (sj == 0 || sj == 1)) {
                                const int cdst = code - sol.strides_a[static_cast<size_t>(i)] + sol.strides_a[static_cast<size_t>(j)];
                                const int rd = sol.rank_a[static_cast<size_t>(cdst)];
                                if (rd >= 0) v_xy += 2.0 * vb.row(rd).dot(vb.row(r));
                            }
                        }
                    }
                } else if (i >= na) {
                    const int pi = i - na, pj = j - na;
                    for (int bi = 0; bi < n_blks; ++bi) {
                        const auto& blk = sol.blocks[static_cast<size_t>(bi)];
                        const int nr = static_cast<int>(blk.ca.size());
                        const int nc = static_cast<int>(blk.cb.size());
                        Eigen::Map<const RowMat> vb(sol.psi0.data() + blk.lo, nr, nc);
                        for (int c = 0; c < nc; ++c) {
                            const int code = blk.cb[static_cast<size_t>(c)];
                            const int si = sol.dig_b[static_cast<size_t>(code * nb + pi)];
                            const int sj = sol.dig_b[static_cast<size_t>(code * nb + pj)];
                            if ((si == 1 || si == 2) && (sj == 0 || sj == 1)) {
                                const int cdst = code - sol.strides_b[static_cast<size_t>(pi)] + sol.strides_b[static_cast<size_t>(pj)];
                                const int cd = sol.rank_b[static_cast<size_t>(cdst)];
                                if (cd >= 0) v_xy += 2.0 * vb.col(cd).dot(vb.col(c));
                            }
                        }
                    }
                } else {
                    const int pi = i, pj = j - na;
                    for (int bs_idx = 0; bs_idx < n_blks; ++bs_idx) {
                        const auto& bs = sol.blocks[static_cast<size_t>(bs_idx)];
                        int bd_idx = 0;
                        if (sz_sec.has_value()) {
                            auto it = sol.blk_idx_by_qa.find(bs.qa + 1);
                            if (it == sol.blk_idx_by_qa.end()) continue;
                            bd_idx = it->second;
                        }
                        const auto& bd = sol.blocks[static_cast<size_t>(bd_idx)];
                        Eigen::Map<const RowMat> vs(
                            sol.psi0.data() + bs.lo, static_cast<int>(bs.ca.size()), static_cast<int>(bs.cb.size())
                        );
                        Eigen::Map<const RowMat> vd(
                            sol.psi0.data() + bd.lo, static_cast<int>(bd.ca.size()), static_cast<int>(bd.cb.size())
                        );
                        std::vector<std::pair<int, int>> row_pairs, col_pairs;
                        for (int r = 0; r < static_cast<int>(bs.ca.size()); ++r) {
                            const int code = bs.ca[static_cast<size_t>(r)];
                            const int si = sol.dig_a[static_cast<size_t>(code * na + pi)];
                            if (si == 1 || si == 2) {
                                const int rd = sol.rank_a[static_cast<size_t>(code - sol.strides_a[static_cast<size_t>(pi)])];
                                if (rd >= 0) row_pairs.push_back({r, rd});
                            }
                        }
                        for (int c = 0; c < static_cast<int>(bs.cb.size()); ++c) {
                            const int code = bs.cb[static_cast<size_t>(c)];
                            const int sj = sol.dig_b[static_cast<size_t>(code * nb + pj)];
                            if (sj == 0 || sj == 1) {
                                const int cd = sol.rank_b[static_cast<size_t>(code + sol.strides_b[static_cast<size_t>(pj)])];
                                if (cd >= 0) col_pairs.push_back({c, cd});
                            }
                        }
                        for (const auto& [rs, rd] : row_pairs) {
                            for (const auto& [cs, cd] : col_pairs) {
                                v_xy += 2.0 * vd(rd, cd) * vs(rs, cs);
                            }
                        }
                    }
                }
                xy_mat(i, j) = xy_mat(j, i) = v_xy;
            }
        }

        Eigen::MatrixXd ss_mat = zz_mat + xy_mat;
        for (int i = 0; i < n; ++i) ss_mat(i, i) = 2.0;
        package_correlation_summaries_(str_mat, zz_mat, ss_mat, obs);
    }

    void package_correlation_summaries_(
        const Eigen::MatrixXd& str_mat,
        const Eigen::MatrixXd& zz_mat,
        const Eigen::MatrixXd& ss_mat,
        Spin1ObservablesCpp& obs
    ) const {
        const int n = n_sites_;
        double sz_tot = 0.0, el = 0.0, er = 0.0;
        for (int i = 0; i < n; ++i) {
            sz_tot += obs.local_sz[static_cast<size_t>(i)];
            if (i < n / 2) {
                el += obs.local_sz[static_cast<size_t>(i)];
            } else {
                er += obs.local_sz[static_cast<size_t>(i)];
            }
        }
        obs.total_sz = sz_tot;
        obs.sz_variance = std::max(0.0, zz_mat.sum() - sz_tot * sz_tot);
        obs.edge_spin_left = el;
        obs.edge_spin_right = er;

        const int max_r = periodic_ ? (n / 2) : (n - 1);
        obs.distances.resize(static_cast<size_t>(max_r));
        obs.string_order_corr = Eigen::VectorXd::Zero(max_r);
        obs.spin_zz_corr = Eigen::VectorXd::Zero(max_r);
        obs.staggered_zz_corr = Eigen::VectorXd::Zero(max_r);
        obs.spin_dot_corr = Eigen::VectorXd::Zero(max_r);

        const int margin = (periodic_ || n < 6) ? 0 : 1;
        for (int r = 1; r <= max_r; ++r) {
            obs.distances[static_cast<size_t>(r - 1)] = r;
            int i_lo = 0, i_hi = n - r;
            if (!periodic_ && (n - r - margin > margin)) {
                i_lo = margin;
                i_hi = n - r - margin;
            }
            double s_str = 0.0, s_zz = 0.0, s_ss = 0.0;
            const int cnt = std::max(1, i_hi - i_lo);
            for (int i = i_lo; i < i_hi; ++i) {
                s_str += str_mat(i, i + r);
                s_zz += zz_mat(i, i + r);
                s_ss += ss_mat(i, i + r);
            }
            const double m_str = s_str / static_cast<double>(cnt);
            const double m_zz = s_zz / static_cast<double>(cnt);
            const double m_ss = s_ss / static_cast<double>(cnt);
            obs.string_order_corr(r - 1) = m_str;
            obs.spin_zz_corr(r - 1) = m_zz;
            obs.staggered_zz_corr(r - 1) = ((r & 1) ? -1.0 : 1.0) * m_zz;
            obs.spin_dot_corr(r - 1) = m_ss;
        }

        if (periodic_) {
            const int rb = std::max(1, n / 2);
            obs.string_order_window = {0, rb};
            double sb = 0.0, zb = 0.0;
            const int cnt = std::max(1, n - rb);
            for (int i = 0; i < n - rb; ++i) {
                sb += str_mat(i, i + rb);
                zb += zz_mat(i, i + rb);
            }
            obs.string_order_bulk = sb / static_cast<double>(cnt);
            obs.staggered_zz_bulk = ((rb & 1) ? -1.0 : 1.0) * (zb / static_cast<double>(cnt));
        } else {
            int ib = (n >= 6) ? (n / 4) : 0;
            int jb = (n >= 6) ? (n - 1 - (n / 4)) : (n - 1);
            if (jb <= ib) {
                ib = 0;
                jb = n - 1;
            }
            obs.string_order_window = {ib, jb};
            obs.string_order_bulk = str_mat(ib, jb);
            obs.staggered_zz_bulk = (((jb - ib) & 1) ? -1.0 : 1.0) * zz_mat(ib, jb);
        }

        obs.local_s2_profile.assign(static_cast<size_t>(n), 2.0);
        obs.block_lengths.resize(static_cast<size_t>(n));
        obs.block_s2_profile = Eigen::VectorXd::Zero(n);
        obs.block_sz2_profile = Eigen::VectorXd::Zero(n);
        for (int r_len = 1; r_len <= n; ++r_len) {
            obs.block_lengths[static_cast<size_t>(r_len - 1)] = r_len;
            if (periodic_) {
                double s2_acc = 0.0, sz2_acc = 0.0;
                for (int s0 = 0; s0 < n; ++s0) {
                    for (int a = 0; a < r_len; ++a) {
                        const int ia = (s0 + a) % n;
                        for (int b = 0; b < r_len; ++b) {
                            const int ib_idx = (s0 + b) % n;
                            s2_acc += ss_mat(ia, ib_idx);
                            sz2_acc += zz_mat(ia, ib_idx);
                        }
                    }
                }
                obs.block_s2_profile(r_len - 1) = s2_acc / static_cast<double>(n);
                obs.block_sz2_profile(r_len - 1) = sz2_acc / static_cast<double>(n);
            } else {
                obs.block_s2_profile(r_len - 1) = ss_mat.topLeftCorner(r_len, r_len).sum();
                obs.block_sz2_profile(r_len - 1) = zz_mat.topLeftCorner(r_len, r_len).sum();
            }
        }
        if (is_aklt_point()) {
            obs.has_aklt_block_s2 = true;
            obs.aklt_block_s2_asymptotic = Eigen::VectorXd::Zero(n);
            for (int r_len = 1; r_len <= n; ++r_len) {
                obs.aklt_block_s2_asymptotic(r_len - 1) = 1.5 + 0.5 * std::pow(-1.0 / 3.0, r_len - 1);
            }
        }
    }
};

}  // namespace equipoise
