// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// boson_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for Generalized Local
// Hilbert Space (d = n_max + 1 >= 2) 1D Extended Bose-Hubbard Chains, Penrose-Onsager
// Quasi-BEC 1-RDM Diagnostics, and Tomonaga-Luttinger Bosonization Cross-Validation:
//   1. Bipartite (L_A, L_B) Canonical U(1)_N Block-Kronecker Matrix-Free Lanczos ED
//      (dim_sector <= 650,000) with exact (N - 1)-sector Gram 1-RDM Phi * Phi^T,
//   2. Arbitrary-d Sparse Finite-State-Automaton (FSA) Real MPO 2-Site DMRG / MPS with
//      O(1)-channel quadratic U(1)_N particle-number targeting and exact <H^2> - <H>^2 variance,
//   3. Penrose-Onsager natural-orbital condensate fraction, momentum distribution n(k),
//      canonical Mott charge gap, Fock-cutoff occupancy audit, and Bethe-ansatz / Bogoliubov
//      Tomonaga-Luttinger parameter K_LL benchmarks,
//   4. Lock-free `kamestm` + `kamepoolalloc` cooperative parameter scanner (`scan_parameter_stm`).
#pragma once
#include "kame_concurrency.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "jkgamma_eigen.hpp"

namespace equipoise {

struct BosonObservablesCpp {
    int local_dim = 4;
    int n_max = 3;
    int num_sites = 0;
    int n_bosons = 0;
    std::string bc = "open";
    int64_t sector_dimension = 0;

    double energy = 0.0;
    double energy_per_spin = 0.0;
    double energy_per_site = 0.0;
    double energy_variance = 0.0;

    bool has_mott_gap = false;
    double mott_charge_gap = 0.0;
    double mu_plus = 0.0;
    double mu_minus = 0.0;
    bool has_neutral_gap = false;
    double neutral_gap = 0.0;

    double half_cut_entropy = 0.0;
    std::vector<double> entanglement_spectrum;

    std::vector<double> local_density;
    double n_bosons_expectation = 0.0;
    double filling = 0.0;
    double particle_number_variance = 0.0;
    double onsite_number_variance = 0.0;
    std::vector<double> cutoff_occupancy_profile;
    double max_cutoff_occupancy_prob = 0.0;
    double mean_cutoff_occupancy_prob = 0.0;

    double condensate_eigenvalue = 0.0;
    double condensate_fraction = 0.0;
    std::vector<double> natural_orbital_occupations;
    std::vector<double> condensate_orbital_density;

    std::vector<double> momenta_over_pi;
    Eigen::VectorXd momentum_distribution;
    double n_k0 = 0.0;
    double n_k0_fraction = 0.0;
    Eigen::VectorXd density_structure_factor;
    double cdw_structure_factor = 0.0;
    double staggered_density_bulk = 0.0;

    double luttinger_K_est = 0.0;
    bool has_luttinger_K_analytic = false;
    double luttinger_K_analytic = 0.0;
    double luttinger_K_abs_error = 0.0;
    std::string bosonization_regime = "general_interacting_boson_chain";
    bool has_delta_xxz = false;
    double delta_xxz = 0.0;
    bool has_sound_velocity_analytic = false;
    double sound_velocity_analytic = 0.0;
    bool has_one_body_decay_exponent = false;
    double one_body_decay_exponent = 0.0;
    bool has_bogoliubov_ref = false;
    double luttinger_K_bogoliubov = 0.0;
    double luttinger_K_bogoliubov_finite_q1 = 0.0;
    double sound_velocity_bogoliubov = 0.0;
    bool has_bkt_critical_K = false;
    double bkt_unit_filling_critical_K = 2.0;

    std::vector<int> distances;
    Eigen::VectorXd one_body_corr;
    Eigen::VectorXd density_corr_conn;

    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd bond_entropies;
    int max_bond_dim_used = 1;
    int chi_max = 1;
    std::string phase_diagnosis = "tomonaga_luttinger_superfluid";
    double elapsed_s = 0.0;
};

class BoseHubbardCpp : public KamePooledObject {
public:
    static constexpr int64_t kMaxSectorEdDim = 650000;
    using SiteTensorD = std::vector<Eigen::MatrixXd>;  // length d = n_max + 1

    BoseHubbardCpp(
        int n_sites = 8,
        bool periodic = false,
        int n_max = 3,
        int n_bosons = -1,
        double t = 1.0,
        double U = 2.0,
        double V = 0.0,
        double mu = 0.0
    )
        : n_sites_(n_sites),
          periodic_(periodic),
          n_max_(n_max),
          n_bosons_((n_bosons < 0) ? ((n_max == 1) ? (n_sites / 2) : n_sites) : n_bosons),
          t_(t),
          U_(U),
          V_(V),
          mu_(mu) {
        if (n_sites_ < 2) {
            throw std::invalid_argument("BoseHubbardCpp requires n_sites >= 2");
        }
        if (n_max_ < 1) {
            throw std::invalid_argument("BoseHubbardCpp requires n_max >= 1");
        }
        if (n_bosons_ < 0 || n_bosons_ > n_sites_ * n_max_) {
            throw std::invalid_argument("n_bosons outside feasible [0, n_sites * n_max]");
        }
        for (int i = 0; i < n_sites_ - 1; ++i) {
            bonds_.push_back({i, i + 1});
        }
        if (periodic_ && n_sites_ > 2) {
            bonds_.push_back({0, n_sites_ - 1});
        } else if (periodic_ && n_sites_ == 2) {
            bonds_.push_back({0, 1});
        }
        sector_dim_ = restricted_sector_dim(n_sites_, n_bosons_, n_max_);
    }

    int n_sites() const noexcept { return n_sites_; }
    bool periodic() const noexcept { return periodic_; }
    int n_max() const noexcept { return n_max_; }
    int local_dim() const noexcept { return n_max_ + 1; }
    int n_bosons() const noexcept { return n_bosons_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }
    double filling() const noexcept { return static_cast<double>(n_bosons_) / static_cast<double>(n_sites_); }

    bool is_unit_integer_filling() const noexcept {
        return n_bosons_ > 0 && (n_bosons_ % n_sites_ == 0) && ((n_bosons_ / n_sites_) < n_max_);
    }

    static int64_t restricted_sector_dim(int n_sites, int n_bosons, int n_max) {
        if (n_bosons < 0 || n_bosons > n_sites * n_max) return 0;
        std::vector<int64_t> dp(static_cast<size_t>(n_bosons + 1), 0);
        dp[0] = 1;
        for (int s = 0; s < n_sites; ++s) {
            std::vector<int64_t> nxt(static_cast<size_t>(n_bosons + 1), 0);
            int64_t run = 0;
            for (int q = 0; q <= n_bosons; ++q) {
                run += dp[static_cast<size_t>(q)];
                if (q - (n_max + 1) >= 0) {
                    run -= dp[static_cast<size_t>(q - (n_max + 1))];
                }
                nxt[static_cast<size_t>(q)] = run;
                if (nxt[static_cast<size_t>(q)] > 1000000000000LL) {
                    nxt[static_cast<size_t>(q)] = 1000000000000LL;
                }
            }
            dp.swap(nxt);
        }
        return dp[static_cast<size_t>(n_bosons)];
    }

    // ------------------------------------------------------------------------
    // 1. Bipartite (L_A, L_B) Canonical U(1)_N Sector Lanczos ED
    // ------------------------------------------------------------------------
    BosonObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        int max_iter = 180,
        double tol = 1e-12,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        const int n = n_sites_;
        const int n_a = n / 2;
        const int n_b = n - n_a;
        const int max_q = n_bosons_ + ((compute_gap && n_bosons_ < n * n_max_) ? 1 : 0);

        const BosonHalfBasis hb_a = build_half_basis_(n_a, n_max_, max_q);
        const BosonHalfBasis hb_b = build_half_basis_(n_b, n_max_, max_q);

        const BipartiteSectorSolution sol0 = solve_bipartite_sector_lanczos_(
            n_bosons_, hb_a, hb_b, true, compute_gap, max_iter, tol, seed
        );

        BosonObservablesCpp obs;
        obs.local_dim = local_dim();
        obs.n_max = n_max_;
        obs.num_sites = n;
        obs.n_bosons = n_bosons_;
        obs.bc = periodic_ ? "periodic" : "open";
        obs.sector_dimension = sol0.tot_dim;
        obs.energy = sol0.e0;
        obs.energy_per_spin = sol0.e0 / static_cast<double>(n);
        obs.energy_per_site = obs.energy_per_spin;
        obs.energy_variance = sol0.e_var;
        if (sol0.has_intra_gap) {
            obs.has_neutral_gap = true;
            obs.neutral_gap = sol0.intra_gap;
        }

        // Half-chain Schmidt spectrum across (q_A, q_B) blocks
        std::vector<double> sch_all;
        for (const auto& blk : sol0.blocks) {
            const int na = static_cast<int>(blk.idx_a.size());
            const int nb = static_cast<int>(blk.idx_b.size());
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mb(
                sol0.psi0.data() + blk.off0, na, nb
            );
            const Eigen::MatrixXd mb_col = mb;
            Eigen::BDCSVD<Eigen::MatrixXd> svd(mb_col);
            const auto& sv = svd.singularValues();
            for (int k = 0; k < sv.size(); ++k) {
                sch_all.push_back(sv(k) * sv(k));
            }
        }
        std::sort(sch_all.begin(), sch_all.end(), std::greater<double>());
        double sch_sum = std::accumulate(sch_all.begin(), sch_all.end(), 0.0);
        if (sch_sum > 0.0) {
            for (double& x : sch_all) x /= sch_sum;
        }
        double s_half = 0.0;
        for (double x : sch_all) {
            if (x > 1e-16) s_half -= x * std::log(x);
        }
        obs.half_cut_entropy = s_half;
        obs.entanglement_spectrum.assign(
            sch_all.begin(), sch_all.begin() + std::min<size_t>(12, sch_all.size())
        );

        // Density correlations <n_i n_j> and Fock-cutoff probabilities <P_{i, n_max}>
        Eigen::MatrixXd nn_mat = Eigen::MatrixXd::Zero(n, n);
        std::vector<double> cutoff_probs(static_cast<size_t>(n), 0.0);
        for (const auto& blk : sol0.blocks) {
            const int na = static_cast<int>(blk.idx_a.size());
            const int nb = static_cast<int>(blk.idx_b.size());
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mb(
                sol0.psi0.data() + blk.off0, na, nb
            );
            const Eigen::MatrixXd psi_sq = mb.array().square().matrix();
            const Eigen::VectorXd wa = psi_sq.rowwise().sum();
            const Eigen::VectorXd wb = psi_sq.colwise().sum().transpose();

            Eigen::MatrixXd da(na, n_a);
            for (int r = 0; r < na; ++r) {
                const int st = blk.idx_a[static_cast<size_t>(r)];
                const double w_r = wa(r);
                for (int p = 0; p < n_a; ++p) {
                    const int occ = hb_a.digits[static_cast<size_t>(st * n_a + p)];
                    da(r, p) = static_cast<double>(occ);
                    if (occ == n_max_) cutoff_probs[static_cast<size_t>(p)] += w_r;
                }
            }
            Eigen::MatrixXd db(nb, n_b);
            for (int c = 0; c < nb; ++c) {
                const int st = blk.idx_b[static_cast<size_t>(c)];
                const double w_c = wb(c);
                for (int p = 0; p < n_b; ++p) {
                    const int occ = hb_b.digits[static_cast<size_t>(st * n_b + p)];
                    db(c, p) = static_cast<double>(occ);
                    if (occ == n_max_) cutoff_probs[static_cast<size_t>(n_a + p)] += w_c;
                }
            }
            nn_mat.topLeftCorner(n_a, n_a).noalias() += (da.array().colwise() * wa.array()).matrix().transpose() * da;
            nn_mat.bottomRightCorner(n_b, n_b).noalias() += (db.array().colwise() * wb.array()).matrix().transpose() * db;
            const Eigen::MatrixXd cross_ab = da.transpose() * psi_sq * db;
            nn_mat.topRightCorner(n_a, n_b).noalias() += cross_ab;
            nn_mat.bottomLeftCorner(n_b, n_a).noalias() += cross_ab.transpose();
        }

        // Exact L x L 1-RDM rho^{(1)}_{ij} = <b_i psi_0 | b_j psi_0> via (N - 1)-sector Gram matrix Phi * Phi^T
        Eigen::MatrixXd rho1 = Eigen::MatrixXd::Zero(n, n);
        if (n_bosons_ > 0) {
            std::vector<SectorBlock> blocks_m1;
            std::vector<int> rank_a_m1(hb_a.keys.size(), -1);
            std::vector<int> rank_b_m1(hb_b.keys.size(), -1);
            std::unordered_map<int, int> blk_m1_by_qa;
            int64_t off_m1 = 0;
            for (const auto& [qa_m1, ia_m1] : hb_a.states_by_q) {
                const int qb_m1 = (n_bosons_ - 1) - qa_m1;
                auto itb = hb_b.states_by_q.find(qb_m1);
                if (itb == hb_b.states_by_q.end() || itb->second.empty()) continue;
                const int64_t sz_m1 = static_cast<int64_t>(ia_m1.size()) * static_cast<int64_t>(itb->second.size());
                blk_m1_by_qa[qa_m1] = static_cast<int>(blocks_m1.size());
                for (int r = 0; r < static_cast<int>(ia_m1.size()); ++r) {
                    rank_a_m1[static_cast<size_t>(ia_m1[static_cast<size_t>(r)])] = r;
                }
                for (int c = 0; c < static_cast<int>(itb->second.size()); ++c) {
                    rank_b_m1[static_cast<size_t>(itb->second[static_cast<size_t>(c)])] = c;
                }
                blocks_m1.push_back({qa_m1, qb_m1, ia_m1, itb->second, off_m1, off_m1 + sz_m1});
                off_m1 += sz_m1;
            }

            Eigen::MatrixXd phi = Eigen::MatrixXd::Zero(n, static_cast<int>(off_m1));
            for (const auto& blk : sol0.blocks) {
                const int na = static_cast<int>(blk.idx_a.size());
                const int nb = static_cast<int>(blk.idx_b.size());
                Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> psi_blk(
                    sol0.psi0.data() + blk.off0, na, nb
                );

                // Left half A: b_p maps (qa, qb) -> (qa - 1, qb)
                auto it_ma = blk_m1_by_qa.find(blk.qa - 1);
                if (it_ma != blk_m1_by_qa.end()) {
                    const auto& bm1 = blocks_m1[static_cast<size_t>(it_ma->second)];
                    const int na_m1 = static_cast<int>(bm1.idx_a.size());
                    for (int p = 0; p < n_a; ++p) {
                        for (int r = 0; r < na; ++r) {
                            const int st = blk.idx_a[static_cast<size_t>(r)];
                            const int occ = hb_a.digits[static_cast<size_t>(st * n_a + p)];
                            if (occ < 1) continue;
                            const int64_t new_k = hb_a.keys[static_cast<size_t>(st)] - hb_a.strides[static_cast<size_t>(p)];
                            const int st_d = hb_a.lookup_state(new_k);
                            const int rd = rank_a_m1[static_cast<size_t>(st_d)];
                            const double amp = std::sqrt(static_cast<double>(occ));
                            phi.block(p, static_cast<int>(bm1.off0) + rd * nb, 1, nb).noalias() +=
                                amp * psi_blk.row(r);
                            (void)na_m1;
                        }
                    }
                }

                // Right half B: b_p maps (qa, qb) -> (qa, qb - 1)
                auto it_mb = blk_m1_by_qa.find(blk.qa);
                if (it_mb != blk_m1_by_qa.end()) {
                    const auto& bm1 = blocks_m1[static_cast<size_t>(it_mb->second)];
                    const int nb_m1 = static_cast<int>(bm1.idx_b.size());
                    for (int p = 0; p < n_b; ++p) {
                        for (int c = 0; c < nb; ++c) {
                            const int st = blk.idx_b[static_cast<size_t>(c)];
                            const int occ = hb_b.digits[static_cast<size_t>(st * n_b + p)];
                            if (occ < 1) continue;
                            const int64_t new_k = hb_b.keys[static_cast<size_t>(st)] - hb_b.strides[static_cast<size_t>(p)];
                            const int st_d = hb_b.lookup_state(new_k);
                            const int cd = rank_b_m1[static_cast<size_t>(st_d)];
                            const double amp = std::sqrt(static_cast<double>(occ));
                            for (int r = 0; r < na; ++r) {
                                phi(n_a + p, static_cast<int>(bm1.off0) + r * nb_m1 + cd) += amp * psi_blk(r, c);
                            }
                        }
                    }
                }
            }
            rho1.noalias() = phi * phi.transpose();
        }

        package_boson_observables_(rho1, nn_mat, cutoff_probs, obs);

        // Canonical Mott charge gap Delta_charge = E_0^{mu=0}(N+1) + E_0^{mu=0}(N-1) - 2 E_0^{mu=0}(N)
        if (compute_gap && n_bosons_ >= 1 && n_bosons_ <= n * n_max_ - 1) {
            const int64_t d_p1 = restricted_sector_dim(n, n_bosons_ + 1, n_max_);
            const int64_t d_m1 = restricted_sector_dim(n, n_bosons_ - 1, n_max_);
            if (d_p1 <= kMaxSectorEdDim && d_m1 <= kMaxSectorEdDim) {
                const double e0_mu0 = sol0.e0 + mu_ * static_cast<double>(n_bosons_);
                const auto sp1 = solve_bipartite_sector_lanczos_(
                    n_bosons_ + 1, hb_a, hb_b, false, false, max_iter, tol, seed + 101ULL
                );
                const auto sm1 = solve_bipartite_sector_lanczos_(
                    n_bosons_ - 1, hb_a, hb_b, false, false, max_iter, tol, seed + 203ULL
                );
                obs.has_mott_gap = true;
                obs.mu_plus = sp1.e0 - e0_mu0;
                obs.mu_minus = e0_mu0 - sm1.e0;
                obs.mott_charge_gap = std::max(0.0, obs.mu_plus - obs.mu_minus);
            }
        }

        obs.phase_diagnosis = classify_boson_regime_(obs);
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // ------------------------------------------------------------------------
    // 2. Arbitrary-d Sparse FSA-MPO 2-Site DMRG / MPS
    // ------------------------------------------------------------------------
    BosonObservablesCpp run_mps(
        int chi_max = 32,
        int n_sweeps = 10,
        int n_trials = 2,
        bool compute_gap = false,
        bool compute_variance = true,
        double u1_penalty_weight = 24.0,
        int lanczos_iter = 28,
        double tol = 1e-10,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        const double scale_p = std::max({std::abs(t_), std::abs(U_), std::abs(V_), 1.0});
        const double pen_w = std::max(u1_penalty_weight, 12.0 * scale_p);
        const FsaMpo mpo_phys = build_fsa_mpo_(0.0, 0, true);
        // -mu N is a constant in the target sector: optimising without it keeps the penalty effective for any mu
        const FsaMpo mpo_opt0 = build_fsa_mpo_(pen_w, n_bosons_, false);

        const auto seeds0 = build_seed_mps_list_(n_bosons_);
        const int n_cands0 = static_cast<int>(seeds0.size()) + std::max(1, n_trials);

        local_shared_ptr<IncumbentState> best0(new IncumbentState());
        best0->energy = std::numeric_limits<double>::infinity();

        for (int tr = 0; tr < n_cands0; ++tr) {
            const std::vector<SiteTensorD>* init_ptr =
                (tr < static_cast<int>(seeds0.size())) ? &seeds0[static_cast<size_t>(tr)] : nullptr;
            local_shared_ptr<IncumbentState> cand(new IncumbentState());
            run_dmrg_single_trial_(
                mpo_opt0, mpo_phys, chi_max, n_sweeps, lanczos_iter, tol,
                seed + 997ULL * static_cast<uint64_t>(tr), init_ptr, *cand, false
            );
            if (cand->energy < best0->energy) {
                best0 = cand;
            }
        }
        finalize_mps_observables_(mpo_phys, *best0, compute_variance);

        if (compute_gap && n_bosons_ >= 1 && n_bosons_ <= n_sites_ * n_max_ - 1) {
            const FsaMpo mpo_phys_mu0 = build_fsa_mpo_(0.0, 0, false);
            const FsaMpo mpo_p1 = build_fsa_mpo_(pen_w, n_bosons_ + 1, false);
            const FsaMpo mpo_m1 = build_fsa_mpo_(pen_w, n_bosons_ - 1, false);

            auto solve_sec = [&](const FsaMpo& m_opt, int n_t, uint64_t s_off) -> double {
                const auto s_list = build_seed_mps_list_(n_t);
                const int nc = static_cast<int>(s_list.size()) + std::max(1, n_trials);
                local_shared_ptr<IncumbentState> b_st(new IncumbentState());
                b_st->energy = std::numeric_limits<double>::infinity();
                for (int tr = 0; tr < nc; ++tr) {
                    const std::vector<SiteTensorD>* ip =
                        (tr < static_cast<int>(s_list.size())) ? &s_list[static_cast<size_t>(tr)] : nullptr;
                    local_shared_ptr<IncumbentState> c_st(new IncumbentState());
                    run_dmrg_single_trial_(
                        m_opt, mpo_phys_mu0, chi_max, n_sweeps, lanczos_iter, tol,
                        seed + s_off + 997ULL * static_cast<uint64_t>(tr), ip, *c_st, false
                    );
                    if (c_st->energy < b_st->energy) b_st = c_st;
                }
                return mpo_expectation_(mpo_phys_mu0, b_st->tensors);
            };

            const double e0_mu0 = best0->obs.energy + mu_ * static_cast<double>(n_bosons_);
            const double ep1 = solve_sec(mpo_p1, n_bosons_ + 1, 101ULL);
            const double em1 = solve_sec(mpo_m1, n_bosons_ - 1, 203ULL);
            best0->obs.has_mott_gap = true;
            best0->obs.mu_plus = ep1 - e0_mu0;
            best0->obs.mu_minus = e0_mu0 - em1;
            best0->obs.mott_charge_gap = std::max(0.0, best0->obs.mu_plus - best0->obs.mu_minus);
            best0->obs.phase_diagnosis = classify_boson_regime_(best0->obs);
        }

        best0->obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return best0->obs;
    }

    // ------------------------------------------------------------------------
    // 3. Lock-Free `kamestm` Cooperative Parameter Scanner (`U`, `V`, `t`, `mu`)
    // ------------------------------------------------------------------------
    static std::tuple<std::vector<BosonObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int n_sites,
        bool periodic,
        int n_max,
        int n_bosons,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_t = 1.0,
        double base_U = 2.0,
        double base_V = 0.0,
        double base_mu = 0.0,
        int chi_max = 32,
        int n_sweeps = 10,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        double u1_penalty_weight = 24.0,
        int lanczos_iter = 28,
        double tol = 1e-10,
        uint64_t seed = 42ULL
    ) {
        using NodeT = CampsFieldStmNode;
        using Tr = Transactional::Transaction<NodeT>;
        using Shot = Transactional::Snapshot<NodeT>;

        const auto t_wall0 = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts == 0) {
            return {std::vector<BosonObservablesCpp>{}, 0, 0, 0.0};
        }

        std::vector<std::shared_ptr<BoseHubbardCpp>> models(static_cast<size_t>(n_pts));
        std::vector<FsaMpo> mpos_phys(static_cast<size_t>(n_pts));
        std::vector<FsaMpo> mpos_opt(static_cast<size_t>(n_pts));
        std::vector<std::vector<std::vector<SiteTensorD>>> seeds_per_pt(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double t_v = base_t, u_v = base_U, v_v = base_V, mu_v = base_mu;
            if (param_name == "U") {
                u_v = values(i);
            } else if (param_name == "V") {
                v_v = values(i);
            } else if (param_name == "t") {
                t_v = values(i);
            } else if (param_name == "mu") {
                mu_v = values(i);
            } else {
                throw std::invalid_argument(
                    "Unsupported Bose-Hubbard scan parameter '" + param_name + "' (use U, V, t, mu)"
                );
            }
            models[static_cast<size_t>(i)] = kame_make_shared<BoseHubbardCpp>(
                n_sites, periodic, n_max, n_bosons, t_v, u_v, v_v, mu_v
            );
            const auto& m = *models[static_cast<size_t>(i)];
            const double scale_p = std::max({std::abs(t_v), std::abs(u_v), std::abs(v_v), 1.0});
            const double pw = std::max(u1_penalty_weight, 12.0 * scale_p);
            mpos_phys[static_cast<size_t>(i)] = m.build_fsa_mpo_(0.0, 0, true);
            mpos_opt[static_cast<size_t>(i)] = m.build_fsa_mpo_(pw, m.n_bosons(), true);
            seeds_per_pt[static_cast<size_t>(i)] = m.build_seed_mps_list_(m.n_bosons());
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        std::vector<uint64_t> tasks;
        for (int i = 0; i < n_pts; ++i) {
            const int nc = static_cast<int>(seeds_per_pt[static_cast<size_t>(i)].size()) + std::max(1, n_trials);
            for (int tr = 0; tr < nc; ++tr) {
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
        const int total_coop_tasks = (coop_rounds > 0 && n_pts >= 2) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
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
                const std::vector<SiteTensorD>* init_ptr =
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

        // Phase 2: Bidirectional wait-free STM Snapshot cross-parameter continuation
        std::atomic<int64_t> coop_improvements{0};
        if (coop_rounds > 0 && n_pts >= 2) {
            const int polish_sweeps = std::max(3, n_sweeps / 2);
            for (int rd = 0; rd < coop_rounds; ++rd) {
                std::vector<uint64_t> c_tasks;
                for (int i = 0; i < n_pts; ++i) {
                    if (i > 0) c_tasks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                    if (i + 1 < n_pts) c_tasks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                }
                const int n_ct = static_cast<int>(c_tasks.size());
                auto coop_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                for (uint64_t tk : c_tasks) coop_q->push(tk);
                auto done_ct = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_tasks + rd * n_ct, done_ct, grand_total);
                }
                const int nw_c = std::min(n_ct, static_cast<int>(std::min(hw, 24U)));

                auto coop_worker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_ct->load(std::memory_order_acquire) < n_ct) {
                        const uint64_t tok = coop_q->atomicPopAny();
                        if (tok == 0ULL) {
                            if (run_h && run_h->stop_requested()) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int dst_i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int src_j = static_cast<int>(tok & 0xFFFFULL);
                        local_shared_ptr<CampsStmIncumbentBase> nb_base;
                        {
                            Shot snap_nb(*stm_nodes[static_cast<size_t>(src_j)]);
                            nb_base = snap_nb[*stm_nodes[static_cast<size_t>(src_j)]].incumbent;
                        }
                        const auto* inc_nb = static_cast<const IncumbentState*>(nb_base.get());
                        if (inc_nb != nullptr && !inc_nb->tensors.empty()) {
                            local_shared_ptr<IncumbentState> cand(new IncumbentState());
                            models[static_cast<size_t>(dst_i)]->run_dmrg_single_trial_(
                                mpos_opt[static_cast<size_t>(dst_i)], mpos_phys[static_cast<size_t>(dst_i)],
                                chi_max, polish_sweeps, lanczos_iter, tol,
                                seed + 5501ULL * static_cast<uint64_t>(rd + 1) + 131ULL * static_cast<uint64_t>(dst_i),
                                &inc_nb->tensors, *cand, false
                            );
                            if (cand->bond_entropies.size() > 0) {
                                cand->half_cut_entropy = cand->bond_entropies(std::max<Eigen::Index>(0, cand->bond_entropies.size() / 2));
                                cand->max_entropy = cand->bond_entropies.maxCoeff();
                            }
                            if (run_h && run_h->stop_requested()) break;
                            bool improved = false;
                            stm_nodes[static_cast<size_t>(dst_i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                auto& pl = txn[*stm_nodes[static_cast<size_t>(dst_i)]];
                                if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-11) {
                                    improved = false;
                                    return false;
                                }
                                pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                pl.generation += 1;
                                pl.coop_improvements += 1;
                                improved = true;
                                return true;
                            });
                            if (improved) coop_improvements.fetch_add(1, std::memory_order_relaxed);
                        }
                        done_ct->fetch_add(1, std::memory_order_release);
                    }
                };

                std::vector<std::thread> pool_c;
                pool_c.reserve(static_cast<size_t>(std::max(0, nw_c - 1)));
                for (int w = 1; w < nw_c; ++w) pool_c.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool_c) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }
        if (run_h) {
            run_h->set_scan_phase("finalizing_observables", grand_total, nullptr, grand_total);
        }

        // Phase 3: Parallel observable evaluation on winning incumbents
        std::vector<BosonObservablesCpp> out_obs(static_cast<size_t>(n_pts));
        int64_t total_commits = 0;
        std::vector<IncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot snap(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = snap[*stm_nodes[static_cast<size_t>(i)]];
            winners[static_cast<size_t>(i)] = const_cast<IncumbentState*>(
                static_cast<const IncumbentState*>(pl.incumbent.get())
            );
        }
        std::atomic<int> eval_idx{0};
        const int nw_e = std::min(n_pts, static_cast<int>(std::min(hw, 24U)));
        auto eval_worker = [&]() {
            while (true) {
                const int i = eval_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_pts) break;
                auto* win = winners[static_cast<size_t>(i)];
                if (win != nullptr) {
                    models[static_cast<size_t>(i)]->finalize_mps_observables_(
                        mpos_phys[static_cast<size_t>(i)], *win, compute_variance
                    );
                    out_obs[static_cast<size_t>(i)] = win->obs;
                }
            }
        };
        {
            std::vector<std::thread> pool_e;
            pool_e.reserve(static_cast<size_t>(std::max(0, nw_e - 1)));
            for (int w = 1; w < nw_e; ++w) pool_e.emplace_back(eval_worker);
            eval_worker();
            for (auto& th : pool_e) th.join();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
        return {std::move(out_obs), total_commits, coop_improvements.load(), wall_s};
    }

private:
    struct FsaMpoEntry {
        int u_l;
        int u_r;
        int s_out;
        int s_in;
        double val;
    };

    struct FsaMpoSite {
        int dim_l = 1;
        int dim_r = 1;
        std::vector<FsaMpoEntry> entries;
    };

    struct FsaMpo {
        std::vector<FsaMpoSite> sites;
    };

    struct IncumbentState : public CampsStmIncumbentBase {
        std::vector<SiteTensorD> tensors;
        Eigen::VectorXd sweep_energies;
        Eigen::VectorXd bond_entropies;
        int chi_max = 1;
        BosonObservablesCpp obs;
    };

    struct BosonHalfBasis {
        int n_sub = 0;
        int n_max = 1;
        int max_q = 0;
        std::vector<int8_t> digits;  // (n_states * n_sub)
        std::vector<int> charges;
        std::vector<int64_t> keys;
        std::vector<int64_t> strides;
        std::map<int, std::vector<int>> states_by_q;
        std::vector<int> flat_lookup;
        std::unordered_map<int64_t, int> dict_lookup;

        int lookup_state(int64_t key) const {
            if (!flat_lookup.empty()) {
                return flat_lookup[static_cast<size_t>(key)];
            }
            auto it = dict_lookup.find(key);
            return (it == dict_lookup.end()) ? -1 : it->second;
        }
    };

    struct SectorBlock {
        int qa;
        int qb;
        std::vector<int> idx_a;
        std::vector<int> idx_b;
        int64_t off0;
        int64_t off1;
    };

    struct BipartiteSectorSolution {
        double e0 = 0.0;
        double e_var = 0.0;
        bool has_intra_gap = false;
        double intra_gap = 0.0;
        int64_t tot_dim = 0;
        Eigen::VectorXd psi0;
        std::vector<SectorBlock> blocks;
    };

    int n_sites_;
    bool periodic_;
    int n_max_;
    int n_bosons_;
    double t_;
    double U_;
    double V_;
    double mu_;
    int64_t sector_dim_ = 0;
    std::vector<std::pair<int, int>> bonds_;

    static uint64_t splitmix64_next_(uint64_t& s) noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static double normal_draw_(uint64_t& s) noexcept {
        const double u1 = std::max(1e-15, (splitmix64_next_(s) >> 11) * 0x1.0p-53);
        const double u2 = (splitmix64_next_(s) >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }

    Eigen::MatrixXd boson_b_() const {
        const int d = local_dim();
        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(d, d);
        for (int occ = 1; occ < d; ++occ) {
            m(occ - 1, occ) = std::sqrt(static_cast<double>(occ));
        }
        return m;
    }

    Eigen::MatrixXd boson_n_() const {
        const int d = local_dim();
        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(d, d);
        for (int occ = 0; occ < d; ++occ) {
            m(occ, occ) = static_cast<double>(occ);
        }
        return m;
    }

    Eigen::MatrixXd onsite_mat_dxd_(bool include_mu) const {
        const int d = local_dim();
        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(d, d);
        for (int occ = 0; occ < d; ++occ) {
            const double nf = static_cast<double>(occ);
            m(occ, occ) = 0.5 * U_ * nf * (nf - 1.0) - (include_mu ? (mu_ * nf) : 0.0);
        }
        return m;
    }

    Eigen::MatrixXd bond_mat_d2xd2_() const {
        const int d = local_dim();
        const int d2 = d * d;
        const Eigen::MatrixXd b = boson_b_();
        const Eigen::MatrixXd bdag = b.transpose();
        const Eigen::MatrixXd nop = boson_n_();
        Eigen::MatrixXd h2 = Eigen::MatrixXd::Zero(d2, d2);
        for (int r = 0; r < d; ++r) {
            for (int c = 0; c < d; ++c) {
                h2.block(r * d, c * d, d, d) =
                    -t_ * (bdag(r, c) * b + b(r, c) * bdag) + V_ * (nop(r, c) * nop);
            }
        }
        return h2;
    }

    std::map<std::pair<int, int>, double> merged_bond_mult_() const {
        std::map<std::pair<int, int>, double> acc;
        for (const auto& [i, j] : bonds_) {
            const std::pair<int, int> key = {std::min(i, j), std::max(i, j)};
            acc[key] += 1.0;
        }
        return acc;
    }

    // ------------------------------------------------------------------------
    // Arbitrary-d Sparse FSA MPO Builder & Contractions
    // ------------------------------------------------------------------------
    FsaMpo build_fsa_mpo_(double u1_pen_weight, int u1_target_n, bool include_mu) const {
        const int n = n_sites_;
        const int d = local_dim();
        const int d2 = d * d;
        std::vector<Eigen::MatrixXd> h1(static_cast<size_t>(n), onsite_mat_dxd_(include_mu));
        const Eigen::MatrixXd id_d = Eigen::MatrixXd::Identity(d, d);
        const Eigen::MatrixXd nop = boson_n_();
        const Eigen::MatrixXd n2op = nop * nop;

        const bool use_pen = (u1_pen_weight > 0.0);
        if (use_pen) {
            const double qt = static_cast<double>(u1_target_n);
            h1[0] += (u1_pen_weight * qt * qt) * id_d;
            for (int k = 0; k < n; ++k) {
                h1[static_cast<size_t>(k)] += u1_pen_weight * (n2op - (2.0 * qt) * nop);
            }
        }

        struct Flight {
            int i_s;
            int j_e;
            Eigen::MatrixXd a_op;
            Eigen::MatrixXd b_op;
        };
        std::vector<Flight> flights;
        const Eigen::MatrixXd base_h2 = bond_mat_d2xd2_();
        for (const auto& [ij, mult] : merged_bond_mult_()) {
            const Eigen::MatrixXd mat_bond = mult * base_h2;
            if (mat_bond.norm() <= 1e-15) continue;
            Eigen::MatrixXd reord(d2, d2);
            for (int si = 0; si < d; ++si) {
                for (int sip = 0; sip < d; ++sip) {
                    for (int sj = 0; sj < d; ++sj) {
                        for (int sjp = 0; sjp < d; ++sjp) {
                            reord(si * d + sip, sj * d + sjp) = mat_bond(si * d + sj, sip * d + sjp);
                        }
                    }
                }
            }
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(reord, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const auto& sv = svd.singularValues();
            for (int r = 0; r < sv.size(); ++r) {
                if (sv(r) <= 1e-13) continue;
                const double rs = std::sqrt(sv(r));
                Eigen::MatrixXd a_op(d, d), b_op(d, d);
                for (int a = 0; a < d; ++a) {
                    for (int b = 0; b < d; ++b) {
                        a_op(a, b) = rs * svd.matrixU()(a * d + b, r);
                        b_op(a, b) = rs * svd.matrixV()(a * d + b, r);
                    }
                }
                flights.push_back({ij.first, ij.second, std::move(a_op), std::move(b_op)});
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
            for (int fid : active_at_cut[static_cast<size_t>(b)]) fmap[fid] = nxt++;
            int u1_ch = use_pen ? nxt++ : -1;
            int start_ch = nxt;
            return {nxt + 1, std::move(fmap), u1_ch, start_ch};
        };

        FsaMpo mpo;
        mpo.sites.resize(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            auto [dim_l, fmap_l, u1_l, start_l] = bond_layout(k);
            auto [dim_r, fmap_r, u1_r, start_r] = bond_layout(k + 1);
            std::map<std::pair<int, int>, Eigen::MatrixXd> cell_map;
            auto add_cell = [&](int ul, int ur, const Eigen::MatrixXd& op) {
                if (op.norm() <= 1e-15) return;
                const std::pair<int, int> key = {ul, ur};
                auto it = cell_map.find(key);
                if (it == cell_map.end()) {
                    cell_map.emplace(key, op);
                } else {
                    it->second += op;
                }
            };

            if (k > 0) add_cell(0, 0, id_d);
            if (start_r >= 0) add_cell(start_l, start_r, id_d);
            add_cell(start_l, 0, h1[static_cast<size_t>(k)]);

            for (int fid = 0; fid < static_cast<int>(flights.size()); ++fid) {
                const auto& fl = flights[static_cast<size_t>(fid)];
                if (fl.i_s == k) {
                    add_cell(start_l, fmap_r.at(fid), fl.a_op);
                } else if (fl.i_s < k && k < fl.j_e) {
                    add_cell(fmap_l.at(fid), fmap_r.at(fid), id_d);
                } else if (fl.j_e == k) {
                    add_cell(fmap_l.at(fid), 0, fl.b_op);
                }
            }
            if (use_pen) {
                if (u1_r >= 0) add_cell(start_l, u1_r, (2.0 * u1_pen_weight) * nop);
                if (u1_l >= 0 && u1_r >= 0) add_cell(u1_l, u1_r, id_d);
                if (u1_l >= 0) add_cell(u1_l, 0, nop);
            }

            FsaMpoSite site;
            site.dim_l = dim_l;
            site.dim_r = dim_r;
            for (const auto& [uv, mat] : cell_map) {
                for (int sout = 0; sout < d; ++sout) {
                    for (int sin = 0; sin < d; ++sin) {
                        const double v = mat(sout, sin);
                        if (std::abs(v) > 1e-15) {
                            site.entries.push_back({uv.first, uv.second, sout, sin, v});
                        }
                    }
                }
            }
            mpo.sites[static_cast<size_t>(k)] = std::move(site);
        }
        return mpo;
    }

    static std::vector<Eigen::MatrixXd> push_left_env_(
        const std::vector<Eigen::MatrixXd>& l_env,
        const SiteTensorD& ak,
        const FsaMpoSite& wk
    ) {
        const int cr = static_cast<int>(ak[0].cols());
        std::vector<Eigen::MatrixXd> nxt(static_cast<size_t>(wk.dim_r), Eigen::MatrixXd::Zero(cr, cr));
        for (const auto& e : wk.entries) {
            nxt[static_cast<size_t>(e.u_r)].noalias() +=
                e.val * (ak[static_cast<size_t>(e.s_out)].transpose() * l_env[static_cast<size_t>(e.u_l)] * ak[static_cast<size_t>(e.s_in)]);
        }
        return nxt;
    }

    static std::vector<Eigen::MatrixXd> push_right_env_(
        const std::vector<Eigen::MatrixXd>& r_env,
        const SiteTensorD& bk,
        const FsaMpoSite& wk
    ) {
        const int cl = static_cast<int>(bk[0].rows());
        std::vector<Eigen::MatrixXd> nxt(static_cast<size_t>(wk.dim_l), Eigen::MatrixXd::Zero(cl, cl));
        for (const auto& e : wk.entries) {
            nxt[static_cast<size_t>(e.u_l)].noalias() +=
                e.val * (bk[static_cast<size_t>(e.s_out)] * r_env[static_cast<size_t>(e.u_r)] * bk[static_cast<size_t>(e.s_in)].transpose());
        }
        return nxt;
    }

    static double mpo_expectation_(const FsaMpo& mpo, const std::vector<SiteTensorD>& mps) {
        std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
        for (size_t k = 0; k < mps.size(); ++k) {
            env = push_left_env_(env, mps[k], mpo.sites[k]);
        }
        return env[0](0, 0);
    }

    static double mpo_expectation_squared_(const FsaMpo& mpo, const std::vector<SiteTensorD>& mps) {
        std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
        int du = 1;
        for (size_t k = 0; k < mps.size(); ++k) {
            const auto& wk = mpo.sites[k];
            const auto& ak = mps[k];
            const int d = static_cast<int>(ak.size());
            const int cr = static_cast<int>(ak[0].cols());
            const int cl = static_cast<int>(ak[0].rows());
            const int du_nxt = wk.dim_r;

            std::vector<std::vector<Eigen::MatrixXd>> mid(
                static_cast<size_t>(du_nxt * du),
                std::vector<Eigen::MatrixXd>(static_cast<size_t>(d), Eigen::MatrixXd::Zero(cr, cl))
            );
            std::vector<uint8_t> mid_active(static_cast<size_t>(du_nxt * du * d), 0);
            for (const auto& e1 : wk.entries) {
                const Eigen::MatrixXd& a_out_t = ak[static_cast<size_t>(e1.s_out)].transpose();
                for (int vl = 0; vl < du; ++vl) {
                    const Eigen::MatrixXd& le = env[static_cast<size_t>(e1.u_l * du + vl)];
                    if (le.squaredNorm() <= 1e-30) continue;
                    const size_t idx_m = static_cast<size_t>(e1.u_r * du + vl);
                    mid[idx_m][static_cast<size_t>(e1.s_in)].noalias() += e1.val * (a_out_t * le);
                    mid_active[idx_m * static_cast<size_t>(d) + static_cast<size_t>(e1.s_in)] = 1;
                }
            }

            std::vector<Eigen::MatrixXd> nxt(static_cast<size_t>(du_nxt * du_nxt), Eigen::MatrixXd::Zero(cr, cr));
            for (const auto& e2 : wk.entries) {
                const Eigen::MatrixXd& a_in = ak[static_cast<size_t>(e2.s_in)];
                for (int ur = 0; ur < du_nxt; ++ur) {
                    const size_t idx_m = static_cast<size_t>(ur * du + e2.u_l);
                    if (!mid_active[idx_m * static_cast<size_t>(d) + static_cast<size_t>(e2.s_out)]) continue;
                    nxt[static_cast<size_t>(ur * du_nxt + e2.u_r)].noalias() +=
                        e2.val * (mid[idx_m][static_cast<size_t>(e2.s_out)] * a_in);
                }
            }
            env.swap(nxt);
            du = du_nxt;
        }
        return env[0](0, 0);
    }

    static void canonicalize_mps_right_(std::vector<SiteTensorD>& mps) {
        const int n = static_cast<int>(mps.size());
        const int d = static_cast<int>(mps[0].size());
        for (int k = n - 1; k > 0; --k) {
            const int cl = static_cast<int>(mps[static_cast<size_t>(k)][0].rows());
            const int cr = static_cast<int>(mps[static_cast<size_t>(k)][0].cols());
            Eigen::MatrixXd mat(cl, d * cr);
            for (int s = 0; s < d; ++s) {
                mat.block(0, s * cr, cl, cr) = mps[static_cast<size_t>(k)][static_cast<size_t>(s)];
            }
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(mat.transpose());
            const int nb = std::min(cl, d * cr);
            const Eigen::MatrixXd q_thin = qr.householderQ() * Eigen::MatrixXd::Identity(d * cr, nb);
            const Eigen::MatrixXd r_top = qr.matrixQR().topRows(nb).triangularView<Eigen::Upper>();
            const Eigen::MatrixXd q_row = q_thin.transpose();
            const Eigen::MatrixXd r_mul = r_top.transpose();
            for (int s = 0; s < d; ++s) {
                mps[static_cast<size_t>(k)][static_cast<size_t>(s)] = q_row.block(0, s * cr, nb, cr);
                mps[static_cast<size_t>(k - 1)][static_cast<size_t>(s)] =
                    mps[static_cast<size_t>(k - 1)][static_cast<size_t>(s)] * r_mul;
            }
        }
        double nrm2 = 0.0;
        for (int s = 0; s < d; ++s) nrm2 += mps[0][static_cast<size_t>(s)].squaredNorm();
        if (nrm2 > 0.0) {
            const double inv = 1.0 / std::sqrt(nrm2);
            for (int s = 0; s < d; ++s) mps[0][static_cast<size_t>(s)] *= inv;
        }
    }

    static Eigen::VectorXd mps_schmidt_spectrum_(const std::vector<SiteTensorD>& mps_in, int cut) {
        std::vector<SiteTensorD> rc = mps_in;
        canonicalize_mps_right_(rc);
        const int d = static_cast<int>(rc[0].size());
        SiteTensorD cur = rc[0];
        for (int k = 0; k < cut - 1; ++k) {
            const int cl = static_cast<int>(cur[0].rows());
            const int cr = static_cast<int>(cur[0].cols());
            Eigen::MatrixXd mat(cl * d, cr);
            for (int s = 0; s < d; ++s) mat.block(s * cl, 0, cl, cr) = cur[static_cast<size_t>(s)];
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(mat);
            const int nb = std::min(cl * d, cr);
            const Eigen::MatrixXd r_top = qr.matrixQR().topRows(nb).triangularView<Eigen::Upper>();
            SiteTensorD nxt(static_cast<size_t>(d));
            for (int s = 0; s < d; ++s) {
                nxt[static_cast<size_t>(s)] = r_top * rc[static_cast<size_t>(k + 1)][static_cast<size_t>(s)];
            }
            cur = std::move(nxt);
        }
        const int cl = static_cast<int>(cur[0].rows());
        const int cr = static_cast<int>(cur[0].cols());
        Eigen::MatrixXd mat(cl * d, cr);
        for (int s = 0; s < d; ++s) mat.block(s * cl, 0, cl, cr) = cur[static_cast<size_t>(s)];
        Eigen::BDCSVD<Eigen::MatrixXd> svd(mat);
        Eigen::VectorXd p = svd.singularValues().array().square();
        const double st = p.sum();
        if (st > 0.0) p /= st;
        std::sort(p.data(), p.data() + p.size(), std::greater<double>());
        return p;
    }

    std::vector<std::vector<SiteTensorD>> build_seed_mps_list_(int n_targ) const {
        const int d = local_dim();
        std::vector<std::vector<SiteTensorD>> seeds;
        if (n_targ < 0 || n_targ > n_sites_ * n_max_) return seeds;

        auto make_prod = [&](const std::vector<int>& occ_list) {
            std::vector<SiteTensorD> out(static_cast<size_t>(n_sites_), SiteTensorD(static_cast<size_t>(d), Eigen::MatrixXd::Zero(1, 1)));
            for (int i = 0; i < n_sites_; ++i) {
                out[static_cast<size_t>(i)][static_cast<size_t>(occ_list[static_cast<size_t>(i)])](0, 0) = 1.0;
            }
            return out;
        };

        // 1. Uniform Mott seed
        const int base_occ = n_targ / n_sites_;
        const int rem = n_targ - base_occ * n_sites_;
        std::vector<int> unif(static_cast<size_t>(n_sites_), base_occ);
        for (int k = 0; k < rem; ++k) {
            const int idx = (k * n_sites_) / std::max(1, rem);
            unif[static_cast<size_t>(idx)] = std::min(n_max_, unif[static_cast<size_t>(idx)] + 1);
        }
        seeds.push_back(make_prod(unif));

        // 2. Staggered CDW seed
        std::vector<int> cdw(static_cast<size_t>(n_sites_), 0);
        int rem_c = n_targ;
        const int cap_even = std::max(1, std::min(n_max_, static_cast<int>(std::ceil(2.0 * static_cast<double>(n_targ) / static_cast<double>(n_sites_)))));
        for (int i = 0; i < n_sites_; i += 2) {
            const int add = std::min(cap_even, rem_c);
            cdw[static_cast<size_t>(i)] = add;
            rem_c -= add;
        }
        for (int i = 1; i < n_sites_ && rem_c > 0; i += 2) {
            const int add = std::min(n_max_ - cdw[static_cast<size_t>(i)], rem_c);
            cdw[static_cast<size_t>(i)] += add;
            rem_c -= add;
        }
        for (int i = 0; i < n_sites_ && rem_c > 0; i += 2) {
            const int add = std::min(n_max_ - cdw[static_cast<size_t>(i)], rem_c);
            cdw[static_cast<size_t>(i)] += add;
            rem_c -= add;
        }
        if (cdw != unif) seeds.push_back(make_prod(cdw));

        // 3. Coherent Poisson-like superfluid seed
        const double n_bar = static_cast<double>(n_targ) / static_cast<double>(n_sites_);
        const double alpha = std::sqrt(std::max(1e-4, n_bar));
        std::vector<double> coh(static_cast<size_t>(d), 0.0);
        double fact = 1.0, p_al = 1.0, nrm2 = 0.0;
        for (int m = 0; m < d; ++m) {
            if (m > 0) {
                fact *= static_cast<double>(m);
                p_al *= alpha;
            }
            coh[static_cast<size_t>(m)] = p_al / std::sqrt(fact);
            nrm2 += coh[static_cast<size_t>(m)] * coh[static_cast<size_t>(m)];
        }
        const double inv_n = 1.0 / std::sqrt(nrm2);
        std::vector<SiteTensorD> coh_mps(static_cast<size_t>(n_sites_), SiteTensorD(static_cast<size_t>(d), Eigen::MatrixXd::Zero(1, 1)));
        for (int i = 0; i < n_sites_; ++i) {
            for (int m = 0; m < d; ++m) {
                coh_mps[static_cast<size_t>(i)][static_cast<size_t>(m)](0, 0) = coh[static_cast<size_t>(m)] * inv_n;
            }
        }
        seeds.push_back(std::move(coh_mps));
        return seeds;
    }

    static double solve_two_site_lanczos_(
        const std::vector<Eigen::MatrixXd>& l_env,
        const FsaMpoSite& w1,
        const FsaMpoSite& w2,
        const std::vector<Eigen::MatrixXd>& r_env,
        Eigen::VectorXd& theta_vec,
        int d,
        int cl,
        int cr,
        int max_iter
    ) {
        const int d2 = d * d;
        const int dim_th = d2 * cl * cr;
        const int dm = w1.dim_r;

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

        std::vector<std::vector<Eigen::MatrixXd>> l_th(
            static_cast<size_t>(w1.dim_l), std::vector<Eigen::MatrixXd>(static_cast<size_t>(d2))
        );
        for (int ul : active_uls) {
            for (int s12 = 0; s12 < d2; ++s12) {
                l_th[static_cast<size_t>(ul)][static_cast<size_t>(s12)].resize(cl, cr);
            }
        }
        std::vector<std::vector<Eigen::MatrixXd>> g_mid(
            static_cast<size_t>(dm), std::vector<Eigen::MatrixXd>(static_cast<size_t>(d2))
        );
        std::vector<uint8_t> g_act(static_cast<size_t>(dm), 0);
        std::vector<std::vector<Eigen::MatrixXd>> q_ur(
            static_cast<size_t>(w2.dim_r), std::vector<Eigen::MatrixXd>(static_cast<size_t>(d2))
        );
        std::vector<uint8_t> q_act(static_cast<size_t>(w2.dim_r), 0);

        const std::size_t n_l_tasks = active_uls.size() * static_cast<std::size_t>(d2);
        const int64_t l_flops = static_cast<int64_t>(n_l_tasks) * static_cast<int64_t>(cl) *
                                static_cast<int64_t>(cl) * static_cast<int64_t>(cr) * 2;
        const int64_t r_flops = static_cast<int64_t>(active_urs.size()) * static_cast<int64_t>(d2) *
                                static_cast<int64_t>(cl) * static_cast<int64_t>(cr) * static_cast<int64_t>(cr) * 2;

        auto apply_heff = [&](const Eigen::VectorXd& v_in, Eigen::VectorXd& v_out) {
            parallel_for_persistent_chunks(
                n_l_tasks,
                std::size_t{3},
                l_flops,
                int64_t{65536},
                [&](std::size_t t0, std::size_t t1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
                    for (std::size_t t = t0; t < t1; ++t) {
                        const int ul = active_uls[t / static_cast<std::size_t>(d2)];
                        const int s12 = static_cast<int>(t % static_cast<std::size_t>(d2));
                        Eigen::Map<const Eigen::MatrixXd> th_blk(v_in.data() + s12 * cl * cr, cl, cr);
                        l_th[static_cast<size_t>(ul)][static_cast<size_t>(s12)].noalias() =
                            l_env[static_cast<size_t>(ul)] * th_blk;
                    }
                }
            );
            std::fill(g_act.begin(), g_act.end(), 0);
            for (const auto& e1 : w1.entries) {
                const size_t um = static_cast<size_t>(e1.u_r);
                if (!g_act[um]) {
                    for (int s = 0; s < d2; ++s) g_mid[um][static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(cl, cr);
                    g_act[um] = 1;
                }
                for (int s2 = 0; s2 < d; ++s2) {
                    g_mid[um][static_cast<size_t>(e1.s_out * d + s2)].noalias() +=
                        e1.val * l_th[static_cast<size_t>(e1.u_l)][static_cast<size_t>(e1.s_in * d + s2)];
                }
            }
            std::fill(q_act.begin(), q_act.end(), 0);
            for (const auto& e2 : w2.entries) {
                const size_t um = static_cast<size_t>(e2.u_l);
                if (!g_act[um]) continue;
                const size_t ur = static_cast<size_t>(e2.u_r);
                if (!q_act[ur]) {
                    for (int s = 0; s < d2; ++s) q_ur[ur][static_cast<size_t>(s)] = Eigen::MatrixXd::Zero(cl, cr);
                    q_act[ur] = 1;
                }
                for (int s1 = 0; s1 < d; ++s1) {
                    q_ur[ur][static_cast<size_t>(s1 * d + e2.s_out)].noalias() +=
                        e2.val * g_mid[um][static_cast<size_t>(s1 * d + e2.s_in)];
                }
            }
            v_out.resize(dim_th);
            parallel_for_persistent_chunks(
                static_cast<std::size_t>(d2),
                std::size_t{2},
                r_flops,
                int64_t{65536},
                [&](std::size_t s0, std::size_t s1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
                    for (std::size_t sp = s0; sp < s1; ++sp) {
                        const int s12 = static_cast<int>(sp);
                        Eigen::Map<Eigen::MatrixXd> out_blk(v_out.data() + s12 * cl * cr, cl, cr);
                        out_blk.setZero();
                        for (int ur : active_urs) {
                            if (!q_act[static_cast<size_t>(ur)]) continue;
                            out_blk.noalias() +=
                                q_ur[static_cast<size_t>(ur)][static_cast<size_t>(s12)] * r_env_t[static_cast<size_t>(ur)];
                        }
                    }
                }
            );
        };

        if (dim_th <= 36) {
            Eigen::MatrixXd h_dense(dim_th, dim_th);
            Eigen::VectorXd ej = Eigen::VectorXd::Zero(dim_th);
            Eigen::VectorXd col(dim_th);
            for (int j = 0; j < dim_th; ++j) {
                ej(j) = 1.0;
                apply_heff(ej, col);
                h_dense.col(j) = col;
                ej(j) = 0.0;
            }
            h_dense = 0.5 * (h_dense + h_dense.transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h_dense);
            theta_vec = es.eigenvectors().col(0);
            return es.eigenvalues()(0);
        }

        const int m_it = std::min(max_iter, dim_th);
        double nrm0 = theta_vec.norm();
        if (nrm0 < 1e-14) {
            theta_vec.setConstant(dim_th, 1.0 / std::sqrt(static_cast<double>(dim_th)));
        } else {
            theta_vec /= nrm0;
        }

        std::vector<Eigen::VectorXd> basis;
        basis.reserve(static_cast<size_t>(m_it));
        basis.push_back(theta_vec);
        std::vector<double> alphas;
        std::vector<double> betas;
        Eigen::VectorXd w(dim_th);

        for (int it = 0; it < m_it; ++it) {
            apply_heff(basis[static_cast<size_t>(it)], w);
            if (it > 0) w.noalias() -= betas.back() * basis[static_cast<size_t>(it - 1)];
            const double al = basis[static_cast<size_t>(it)].dot(w);
            w.noalias() -= al * basis[static_cast<size_t>(it)];
            for (int p = 0; p <= it; ++p) {
                const double ov = basis[static_cast<size_t>(p)].dot(w);
                w.noalias() -= ov * basis[static_cast<size_t>(p)];
            }
            alphas.push_back(al);
            const double b = w.norm();
            if (b < 1e-12 || it == m_it - 1) break;
            betas.push_back(b);
            basis.push_back(w / b);
        }

        const int kd = static_cast<int>(alphas.size());
        Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(kd, kd);
        for (int i = 0; i < kd; ++i) tri(i, i) = alphas[static_cast<size_t>(i)];
        for (int i = 0; i < kd - 1; ++i) {
            tri(i, i + 1) = betas[static_cast<size_t>(i)];
            tri(i + 1, i) = betas[static_cast<size_t>(i)];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(tri);
        const Eigen::VectorXd y0 = es.eigenvectors().col(0);
        theta_vec.setZero(dim_th);
        for (int i = 0; i < kd; ++i) {
            theta_vec.noalias() += y0(i) * basis[static_cast<size_t>(i)];
        }
        theta_vec.normalize();
        return es.eigenvalues()(0);
    }

    void run_dmrg_single_trial_(
        const FsaMpo& mpo_opt,
        const FsaMpo& mpo_phys,
        int chi_max,
        int n_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        const std::vector<SiteTensorD>* init_mps,
        IncumbentState& out_state,
        bool /*unused*/
    ) const {
        (void)mpo_phys;
        const int n = n_sites_;
        const int d = local_dim();
        const int d2 = d * d;
        const int chi_cap = std::max(2, chi_max);
        std::vector<SiteTensorD> mps(static_cast<size_t>(n), SiteTensorD(static_cast<size_t>(d)));

        if (init_mps != nullptr && static_cast<int>(init_mps->size()) == n) {
            mps = *init_mps;
            uint64_t rng_s = seed ^ 0xA5A5F0F012345678ULL;
            for (int k = 0; k < n; ++k) {
                const int cl = static_cast<int>(mps[static_cast<size_t>(k)][0].rows());
                const int cr = static_cast<int>(mps[static_cast<size_t>(k)][0].cols());
                const int nl = (k == 0) ? 1 : std::min(chi_cap, std::max(cl, 2));
                const int nr = (k == n - 1) ? 1 : std::min(chi_cap, std::max(cr, 2));
                if (nl > cl || nr > cr) {
                    for (int s = 0; s < d; ++s) {
                        Eigen::MatrixXd pad = Eigen::MatrixXd::Zero(nl, nr);
                        for (int r = 0; r < nl; ++r) {
                            for (int c = 0; c < nr; ++c) pad(r, c) = 1e-3 * normal_draw_(rng_s);
                        }
                        pad.topLeftCorner(cl, cr) = mps[static_cast<size_t>(k)][static_cast<size_t>(s)];
                        mps[static_cast<size_t>(k)][static_cast<size_t>(s)] = std::move(pad);
                    }
                }
            }
        } else {
            uint64_t rng_s = seed;
            const int b0 = std::min(chi_cap, 6);
            for (int k = 0; k < n; ++k) {
                const int cl = (k == 0) ? 1 : b0;
                const int cr = (k == n - 1) ? 1 : b0;
                for (int s = 0; s < d; ++s) {
                    Eigen::MatrixXd m(cl, cr);
                    for (int r = 0; r < cl; ++r) {
                        for (int c = 0; c < cr; ++c) m(r, c) = normal_draw_(rng_s);
                    }
                    mps[static_cast<size_t>(k)][static_cast<size_t>(s)] = std::move(m);
                }
            }
        }
        canonicalize_mps_right_(mps);

        std::vector<std::vector<Eigen::MatrixXd>> l_envs(static_cast<size_t>(n + 1));
        std::vector<std::vector<Eigen::MatrixXd>> r_envs(static_cast<size_t>(n + 1));
        l_envs[0] = {Eigen::MatrixXd::Ones(1, 1)};
        r_envs[static_cast<size_t>(n)] = {Eigen::MatrixXd::Ones(1, 1)};
        for (int k = n - 1; k >= 1; --k) {
            r_envs[static_cast<size_t>(k)] = push_right_env_(
                r_envs[static_cast<size_t>(k + 1)], mps[static_cast<size_t>(k)], mpo_opt.sites[static_cast<size_t>(k)]
            );
        }

        std::vector<double> sweep_hist;
        Eigen::VectorXd bond_ent = Eigen::VectorXd::Zero(n - 1);
        double prev_e = std::numeric_limits<double>::infinity();

        auto pack_theta = [&](int i) -> std::tuple<Eigen::VectorXd, int, int> {
            const int cl = static_cast<int>(mps[static_cast<size_t>(i)][0].rows());
            const int cr = static_cast<int>(mps[static_cast<size_t>(i + 1)][0].cols());
            Eigen::VectorXd th(d2 * cl * cr);
            for (int s1 = 0; s1 < d; ++s1) {
                for (int s2 = 0; s2 < d; ++s2) {
                    const int s12 = s1 * d + s2;
                    Eigen::Map<Eigen::MatrixXd> blk(th.data() + s12 * cl * cr, cl, cr);
                    blk.noalias() = mps[static_cast<size_t>(i)][static_cast<size_t>(s1)] *
                                    mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s2)];
                }
            }
            return {std::move(th), cl, cr};
        };

        auto svd_split = [&](const Eigen::VectorXd& th, int cl, int cr, int i, bool left_to_right) {
            Eigen::MatrixXd mat(cl * d, d * cr);
            for (int s1 = 0; s1 < d; ++s1) {
                for (int s2 = 0; s2 < d; ++s2) {
                    Eigen::Map<const Eigen::MatrixXd> blk(th.data() + (s1 * d + s2) * cl * cr, cl, cr);
                    mat.block(s1 * cl, s2 * cr, cl, cr) = blk;
                }
            }
            Eigen::BDCSVD<Eigen::MatrixXd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const auto& sv = svd.singularValues();
            int keep = std::min<int>(chi_cap, static_cast<int>(sv.size()));
            while (keep > 1 && sv(keep - 1) < 1e-12) --keep;
            Eigen::VectorXd sv_k = sv.head(keep);
            const double sn = sv_k.norm();
            if (sn > 0.0) sv_k /= sn;

            double s_b = 0.0;
            for (int k = 0; k < keep; ++k) {
                const double pk = sv_k(k) * sv_k(k);
                if (pk > 1e-16) s_b -= pk * std::log(pk);
            }
            bond_ent(i) = s_b;

            const Eigen::MatrixXd u_k = svd.matrixU().leftCols(keep);
            const Eigen::MatrixXd vt_k = svd.matrixV().leftCols(keep).transpose();
            if (left_to_right) {
                const Eigen::MatrixXd sv_vt = sv_k.asDiagonal() * vt_k;
                for (int s = 0; s < d; ++s) {
                    mps[static_cast<size_t>(i)][static_cast<size_t>(s)] = u_k.block(s * cl, 0, cl, keep);
                    mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s)] = sv_vt.block(0, s * cr, keep, cr);
                }
            } else {
                const Eigen::MatrixXd u_sv = u_k * sv_k.asDiagonal();
                for (int s = 0; s < d; ++s) {
                    mps[static_cast<size_t>(i)][static_cast<size_t>(s)] = u_sv.block(s * cl, 0, cl, keep);
                    mps[static_cast<size_t>(i + 1)][static_cast<size_t>(s)] = vt_k.block(0, s * cr, keep, cr);
                }
            }
        };

        for (int sw = 0; sw < std::max(1, n_sweeps); ++sw) {
            double e_last = prev_e;
            for (int i = 0; i < n - 1; ++i) {
                auto [th, cl, cr] = pack_theta(i);
                e_last = solve_two_site_lanczos_(
                    l_envs[static_cast<size_t>(i)], mpo_opt.sites[static_cast<size_t>(i)],
                    mpo_opt.sites[static_cast<size_t>(i + 1)], r_envs[static_cast<size_t>(i + 2)],
                    th, d, cl, cr, lanczos_iter
                );
                svd_split(th, cl, cr, i, true);
                l_envs[static_cast<size_t>(i + 1)] = push_left_env_(
                    l_envs[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], mpo_opt.sites[static_cast<size_t>(i)]
                );
            }
            for (int i = n - 2; i >= 0; --i) {
                auto [th, cl, cr] = pack_theta(i);
                e_last = solve_two_site_lanczos_(
                    l_envs[static_cast<size_t>(i)], mpo_opt.sites[static_cast<size_t>(i)],
                    mpo_opt.sites[static_cast<size_t>(i + 1)], r_envs[static_cast<size_t>(i + 2)],
                    th, d, cl, cr, lanczos_iter
                );
                svd_split(th, cl, cr, i, false);
                r_envs[static_cast<size_t>(i + 1)] = push_right_env_(
                    r_envs[static_cast<size_t>(i + 2)], mps[static_cast<size_t>(i + 1)], mpo_opt.sites[static_cast<size_t>(i + 1)]
                );
            }
            sweep_hist.push_back(e_last);
            if (sw >= 1 && std::abs(e_last - prev_e) < tol) break;
            prev_e = e_last;
        }

        canonicalize_mps_right_(mps);
        out_state.energy = mpo_expectation_(mpo_opt, mps);
        out_state.tensors = std::move(mps);
        out_state.sweep_energies = Eigen::Map<const Eigen::VectorXd>(sweep_hist.data(), sweep_hist.size());
        out_state.bond_entropies = bond_ent;
        out_state.chi_max = chi_cap;
    }

    void finalize_mps_observables_(const FsaMpo& mpo_phys, IncumbentState& st, bool compute_variance) const {
        BosonObservablesCpp& obs = st.obs;
        obs.local_dim = local_dim();
        obs.n_max = n_max_;
        obs.num_sites = n_sites_;
        obs.n_bosons = n_bosons_;
        obs.bc = periodic_ ? "periodic" : "open";
        obs.sector_dimension = sector_dim_;

        const double e_phys = mpo_expectation_(mpo_phys, st.tensors);
        obs.energy = e_phys;
        obs.energy_per_spin = e_phys / static_cast<double>(n_sites_);
        obs.energy_per_site = obs.energy_per_spin;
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

        evaluate_mps_correlations_(st.tensors, obs);
        obs.phase_diagnosis = classify_boson_regime_(obs);
    }

    void evaluate_mps_correlations_(const std::vector<SiteTensorD>& mps_in, BosonObservablesCpp& obs) const {
        std::vector<SiteTensorD> mps = mps_in;
        canonicalize_mps_right_(mps);
        const int n = n_sites_;
        const int d = local_dim();
        const Eigen::MatrixXd bop = boson_b_();
        const Eigen::MatrixXd bdag = bop.transpose();
        const Eigen::MatrixXd nop = boson_n_();
        const Eigen::MatrixXd n2op = nop * nop;
        Eigen::MatrixXd p_cut = Eigen::MatrixXd::Zero(d, d);
        p_cut(n_max_, n_max_) = 1.0;

        auto step_op = [d](const Eigen::MatrixXd& env, const SiteTensorD& ak, const Eigen::MatrixXd* op) -> Eigen::MatrixXd {
            const int cr = static_cast<int>(ak[0].cols());
            Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(cr, cr);
            if (op == nullptr) {
                for (int s = 0; s < d; ++s) {
                    nxt.noalias() += ak[static_cast<size_t>(s)].transpose() * env * ak[static_cast<size_t>(s)];
                }
            } else {
                for (int sout = 0; sout < d; ++sout) {
                    for (int sin = 0; sin < d; ++sin) {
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

        Eigen::MatrixXd rho1 = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd nn_mat = Eigen::MatrixXd::Zero(n, n);
        std::vector<double> cutoff_probs(static_cast<size_t>(n), 0.0);

        for (int i = 0; i < n; ++i) {
            rho1(i, i) = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &nop).trace();
            nn_mat(i, i) = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &n2op).trace();
            cutoff_probs[static_cast<size_t>(i)] =
                std::max(0.0, step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &p_cut).trace());

            Eigen::MatrixXd env_bdag = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &bdag);
            Eigen::MatrixXd env_n = step_op(l_id[static_cast<size_t>(i)], mps[static_cast<size_t>(i)], &nop);
            for (int j = i + 1; j < n; ++j) {
                const double c_1rdm = step_op(env_bdag, mps[static_cast<size_t>(j)], &bop).trace();
                const double c_nn = step_op(env_n, mps[static_cast<size_t>(j)], &nop).trace();
                rho1(i, j) = rho1(j, i) = c_1rdm;
                nn_mat(i, j) = nn_mat(j, i) = c_nn;
                if (j < n - 1) {
                    env_bdag = step_op(env_bdag, mps[static_cast<size_t>(j)], nullptr);
                    env_n = step_op(env_n, mps[static_cast<size_t>(j)], nullptr);
                }
            }
        }

        package_boson_observables_(rho1, nn_mat, cutoff_probs, obs);
    }

    // ------------------------------------------------------------------------
    // Bipartite Half-Basis & Canonical Sector Lanczos Helpers
    // ------------------------------------------------------------------------
    static BosonHalfBasis build_half_basis_(int n_sub, int n_max, int max_total_q) {
        constexpr double kPi = 3.14159265358979323846;
        (void)kPi;
        BosonHalfBasis hb;
        hb.n_sub = n_sub;
        hb.n_max = n_max;
        hb.max_q = std::min(max_total_q, n_sub * n_max);
        const int d = n_max + 1;
        hb.strides.resize(static_cast<size_t>(n_sub));
        int64_t p_acc = 1;
        for (int p = n_sub - 1; p >= 0; --p) {
            hb.strides[static_cast<size_t>(p)] = p_acc;
            if (p_acc <= 1000000000LL) p_acc *= static_cast<int64_t>(d);
        }

        if (p_acc <= 300000LL) {
            const int full_pow = static_cast<int>(p_acc);
            hb.flat_lookup.assign(static_cast<size_t>(full_pow), -1);
            std::vector<int8_t> tmp_dig(static_cast<size_t>(n_sub), 0);
            for (int k = 0; k < full_pow; ++k) {
                int rem = k, qsum = 0;
                for (int p = n_sub - 1; p >= 0; --p) {
                    const int dg = rem % d;
                    rem /= d;
                    tmp_dig[static_cast<size_t>(p)] = static_cast<int8_t>(dg);
                    qsum += dg;
                }
                if (qsum <= hb.max_q) {
                    const int st_id = static_cast<int>(hb.keys.size());
                    hb.flat_lookup[static_cast<size_t>(k)] = st_id;
                    hb.keys.push_back(static_cast<int64_t>(k));
                    hb.charges.push_back(qsum);
                    hb.digits.insert(hb.digits.end(), tmp_dig.begin(), tmp_dig.end());
                    hb.states_by_q[qsum].push_back(st_id);
                }
            }
        } else {
            std::vector<int8_t> cur(static_cast<size_t>(n_sub), 0);
            auto rec = [&](auto& self, int pos, int q_so_far, int64_t key_so_far) -> void {
                if (pos == n_sub) {
                    const int st_id = static_cast<int>(hb.keys.size());
                    hb.dict_lookup.emplace(key_so_far, st_id);
                    hb.keys.push_back(key_so_far);
                    hb.charges.push_back(q_so_far);
                    hb.digits.insert(hb.digits.end(), cur.begin(), cur.end());
                    hb.states_by_q[q_so_far].push_back(st_id);
                    return;
                }
                const int lim = std::min(n_max, hb.max_q - q_so_far);
                const int64_t st = hb.strides[static_cast<size_t>(pos)];
                for (int occ = 0; occ <= lim; ++occ) {
                    cur[static_cast<size_t>(pos)] = static_cast<int8_t>(occ);
                    self(self, pos + 1, q_so_far + occ, key_so_far + static_cast<int64_t>(occ) * st);
                }
            };
            rec(rec, 0, 0, 0);
        }
        return hb;
    }

    BipartiteSectorSolution solve_bipartite_sector_lanczos_(
        int n_target,
        const BosonHalfBasis& hb_a,
        const BosonHalfBasis& hb_b,
        bool include_mu,
        bool compute_intra_gap,
        int max_iter,
        double tol,
        uint64_t seed
    ) const {
        BipartiteSectorSolution sol;
        int64_t off = 0;
        for (const auto& [qa, ia] : hb_a.states_by_q) {
            const int qb = n_target - qa;
            auto itb = hb_b.states_by_q.find(qb);
            if (itb == hb_b.states_by_q.end() || itb->second.empty()) continue;
            const int64_t sz = static_cast<int64_t>(ia.size()) * static_cast<int64_t>(itb->second.size());
            sol.blocks.push_back({qa, qb, ia, itb->second, off, off + sz});
            off += sz;
        }
        sol.tot_dim = off;
        if (sol.tot_dim <= 0) {
            throw std::invalid_argument("Empty Bose-Hubbard canonical sector");
        }
        if (sol.tot_dim > kMaxSectorEdDim) {
            throw std::invalid_argument("Bose-Hubbard sector dimension exceeds MAX_LOCAL_SECTOR_ED_DIM = 650,000");
        }

        std::vector<int> rank_a(hb_a.keys.size(), -1);
        std::vector<int> rank_b(hb_b.keys.size(), -1);
        std::unordered_map<int, int> blk_by_qa;
        for (int bi = 0; bi < static_cast<int>(sol.blocks.size()); ++bi) {
            const auto& blk = sol.blocks[static_cast<size_t>(bi)];
            blk_by_qa[blk.qa] = bi;
            for (int r = 0; r < static_cast<int>(blk.idx_a.size()); ++r) {
                rank_a[static_cast<size_t>(blk.idx_a[static_cast<size_t>(r)])] = r;
            }
            for (int c = 0; c < static_cast<int>(blk.idx_b.size()); ++c) {
                rank_b[static_cast<size_t>(blk.idx_b[static_cast<size_t>(c)])] = c;
            }
        }

        const double mu_eff = include_mu ? mu_ : 0.0;
        const auto mbonds = merged_bond_mult_();

        struct HopEntry {
            int dst_rank;
            int src_rank;
            double amp;
        };

        auto build_half_ops = [&](const BosonHalfBasis& hb, const std::vector<int>& r_map, int site_off) {
            const int n_st = static_cast<int>(hb.keys.size());
            std::vector<double> diag_h(static_cast<size_t>(n_st), 0.0);
            for (int s = 0; s < n_st; ++s) {
                double e_loc = 0.0;
                for (int p = 0; p < hb.n_sub; ++p) {
                    const double nf = static_cast<double>(hb.digits[static_cast<size_t>(s * hb.n_sub + p)]);
                    e_loc += 0.5 * U_ * nf * (nf - 1.0) - mu_eff * nf;
                }
                diag_h[static_cast<size_t>(s)] = e_loc;
            }

            std::unordered_map<int, std::vector<HopEntry>> hops_by_q;
            for (const auto& [ij, mult] : mbonds) {
                if (!(ij.first >= site_off && ij.first < site_off + hb.n_sub &&
                      ij.second >= site_off && ij.second < site_off + hb.n_sub)) {
                    continue;
                }
                const int pi = ij.first - site_off;
                const int pj = ij.second - site_off;
                if (std::abs(V_) > 0.0) {
                    for (int s = 0; s < n_st; ++s) {
                        const double ni = static_cast<double>(hb.digits[static_cast<size_t>(s * hb.n_sub + pi)]);
                        const double nj = static_cast<double>(hb.digits[static_cast<size_t>(s * hb.n_sub + pj)]);
                        diag_h[static_cast<size_t>(s)] += (mult * V_) * ni * nj;
                    }
                }
                if (std::abs(t_) > 0.0) {
                    for (const auto& [q_val, idx_vec] : hb.states_by_q) {
                        if (idx_vec.empty() || r_map[static_cast<size_t>(idx_vec[0])] < 0) continue;
                        auto& h_vec = hops_by_q[q_val];
                        for (int st : idx_vec) {
                            const int rs = r_map[static_cast<size_t>(st)];
                            const int ni = hb.digits[static_cast<size_t>(st * hb.n_sub + pi)];
                            const int nj = hb.digits[static_cast<size_t>(st * hb.n_sub + pj)];
                            if (nj >= 1 && ni < n_max_) {
                                const int64_t nk = hb.keys[static_cast<size_t>(st)] - hb.strides[static_cast<size_t>(pj)] + hb.strides[static_cast<size_t>(pi)];
                                const int rd = r_map[static_cast<size_t>(hb.lookup_state(nk))];
                                h_vec.push_back({rd, rs, (-mult * t_) * std::sqrt(static_cast<double>(nj) * static_cast<double>(ni + 1))});
                            }
                            if (ni >= 1 && nj < n_max_) {
                                const int64_t nk = hb.keys[static_cast<size_t>(st)] - hb.strides[static_cast<size_t>(pi)] + hb.strides[static_cast<size_t>(pj)];
                                const int rd = r_map[static_cast<size_t>(hb.lookup_state(nk))];
                                h_vec.push_back({rd, rs, (-mult * t_) * std::sqrt(static_cast<double>(ni) * static_cast<double>(nj + 1))});
                            }
                        }
                    }
                }
            }
            return std::make_pair(std::move(diag_h), std::move(hops_by_q));
        };

        auto [diag_a, hops_a] = build_half_ops(hb_a, rank_a, 0);
        auto [diag_b, hops_b] = build_half_ops(hb_b, rank_b, hb_a.n_sub);

        struct CrossBondV {
            int pi;
            int pj_b;
            double v_coeff;
        };
        struct CrossHopTransition {
            int src_r;
            int dst_r;
            double amp;
        };
        struct CrossHopBlock {
            int bi0;
            int bi1;
            double coeff;
            std::vector<CrossHopTransition> trans_a;  // b_i^dag: qa -> qa + 1
            std::vector<CrossHopTransition> trans_b;  // b_j    : qb -> qb - 1
        };

        std::vector<CrossBondV> cross_v;
        std::vector<CrossHopBlock> cross_hops;
        for (const auto& [ij, mult] : mbonds) {
            if (!(ij.first < hb_a.n_sub && ij.second >= hb_a.n_sub)) continue;
            const int pi = ij.first;
            const int pj_b = ij.second - hb_a.n_sub;
            if (std::abs(V_) > 0.0) {
                cross_v.push_back({pi, pj_b, mult * V_});
            }
            if (std::abs(t_) > 0.0) {
                for (int bi = 0; bi < static_cast<int>(sol.blocks.size()); ++bi) {
                    const auto& blk = sol.blocks[static_cast<size_t>(bi)];
                    auto it_p1 = blk_by_qa.find(blk.qa + 1);
                    if (it_p1 == blk_by_qa.end()) continue;
                    CrossHopBlock chb;
                    chb.bi0 = bi;
                    chb.bi1 = it_p1->second;
                    chb.coeff = -mult * t_;
                    for (int r = 0; r < static_cast<int>(blk.idx_a.size()); ++r) {
                        const int st = blk.idx_a[static_cast<size_t>(r)];
                        const int ni = hb_a.digits[static_cast<size_t>(st * hb_a.n_sub + pi)];
                        if (ni < n_max_) {
                            const int64_t nk = hb_a.keys[static_cast<size_t>(st)] + hb_a.strides[static_cast<size_t>(pi)];
                            const int rd = rank_a[static_cast<size_t>(hb_a.lookup_state(nk))];
                            chb.trans_a.push_back({r, rd, std::sqrt(static_cast<double>(ni + 1))});
                        }
                    }
                    for (int c = 0; c < static_cast<int>(blk.idx_b.size()); ++c) {
                        const int st = blk.idx_b[static_cast<size_t>(c)];
                        const int nj = hb_b.digits[static_cast<size_t>(st * hb_b.n_sub + pj_b)];
                        if (nj >= 1) {
                            const int64_t nk = hb_b.keys[static_cast<size_t>(st)] - hb_b.strides[static_cast<size_t>(pj_b)];
                            const int cd = rank_b[static_cast<size_t>(hb_b.lookup_state(nk))];
                            chb.trans_b.push_back({c, cd, std::sqrt(static_cast<double>(nj))});
                        }
                    }
                    if (!chb.trans_a.empty() && !chb.trans_b.empty()) {
                        cross_hops.push_back(std::move(chb));
                    }
                }
            }
        }

        auto matvec = [&](const Eigen::VectorXd& v_in, Eigen::VectorXd& v_out) {
            v_out.setZero(sol.tot_dim);
            for (const auto& blk : sol.blocks) {
                const int na = static_cast<int>(blk.idx_a.size());
                const int nb = static_cast<int>(blk.idx_b.size());
                Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> psi_q(
                    v_in.data() + blk.off0, na, nb
                );
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> out_q(
                    v_out.data() + blk.off0, na, nb
                );

                for (int r = 0; r < na; ++r) {
                    const double da = diag_a[static_cast<size_t>(blk.idx_a[static_cast<size_t>(r)])];
                    for (int c = 0; c < nb; ++c) {
                        out_q(r, c) += (da + diag_b[static_cast<size_t>(blk.idx_b[static_cast<size_t>(c)])]) * psi_q(r, c);
                    }
                }
                for (const auto& cv : cross_v) {
                    for (int r = 0; r < na; ++r) {
                        const double ni = static_cast<double>(hb_a.digits[static_cast<size_t>(blk.idx_a[static_cast<size_t>(r)] * hb_a.n_sub + cv.pi)]);
                        if (ni == 0.0) continue;
                        const double pref = cv.v_coeff * ni;
                        for (int c = 0; c < nb; ++c) {
                            const double nj = static_cast<double>(hb_b.digits[static_cast<size_t>(blk.idx_b[static_cast<size_t>(c)] * hb_b.n_sub + cv.pj_b)]);
                            out_q(r, c) += (pref * nj) * psi_q(r, c);
                        }
                    }
                }
                auto ita = hops_a.find(blk.qa);
                if (ita != hops_a.end()) {
                    for (const auto& h : ita->second) {
                        out_q.row(h.dst_rank).noalias() += h.amp * psi_q.row(h.src_rank);
                    }
                }
                auto itb = hops_b.find(blk.qb);
                if (itb != hops_b.end()) {
                    for (const auto& h : itb->second) {
                        for (int r = 0; r < na; ++r) {
                            out_q(r, h.dst_rank) += h.amp * psi_q(r, h.src_rank);
                        }
                    }
                }
            }

            for (const auto& chb : cross_hops) {
                const auto& b0 = sol.blocks[static_cast<size_t>(chb.bi0)];
                const auto& b1 = sol.blocks[static_cast<size_t>(chb.bi1)];
                const int na0 = static_cast<int>(b0.idx_a.size());
                const int nb0 = static_cast<int>(b0.idx_b.size());
                const int na1 = static_cast<int>(b1.idx_a.size());
                const int nb1 = static_cast<int>(b1.idx_b.size());
                Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> psi0(
                    v_in.data() + b0.off0, na0, nb0
                );
                Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> psi1(
                    v_in.data() + b1.off0, na1, nb1
                );
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> out0(
                    v_out.data() + b0.off0, na0, nb0
                );
                Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> out1(
                    v_out.data() + b1.off0, na1, nb1
                );

                // Factorized two-stage intermediate T(ra_src, rb_dst) so cost is O(|A|*nb + |B|*na) instead of O(|A|*|B|)!
                Eigen::MatrixXd mid_fwd = Eigen::MatrixXd::Zero(na0, nb1);
                for (const auto& tb : chb.trans_b) {
                    mid_fwd.col(tb.dst_r).noalias() += (chb.coeff * tb.amp) * psi0.col(tb.src_r);
                }
                for (const auto& ta : chb.trans_a) {
                    out1.row(ta.dst_r).noalias() += ta.amp * mid_fwd.row(ta.src_r);
                }

                Eigen::MatrixXd mid_adj = Eigen::MatrixXd::Zero(na0, nb1);
                for (const auto& ta : chb.trans_a) {
                    mid_adj.row(ta.src_r).noalias() += (chb.coeff * ta.amp) * psi1.row(ta.dst_r);
                }
                for (const auto& tb : chb.trans_b) {
                    out0.col(tb.src_r).noalias() += tb.amp * mid_adj.col(tb.dst_r);
                }
            }
        };

        const int dim = static_cast<int>(sol.tot_dim);
        if (dim <= 64) {
            Eigen::MatrixXd h_small(dim, dim);
            Eigen::VectorXd ej = Eigen::VectorXd::Zero(dim);
            Eigen::VectorXd col(dim);
            for (int c = 0; c < dim; ++c) {
                ej(c) = 1.0;
                matvec(ej, col);
                h_small.col(c) = col;
                ej(c) = 0.0;
            }
            h_small = 0.5 * (h_small + h_small.transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h_small);
            sol.e0 = es.eigenvalues()(0);
            sol.psi0 = es.eigenvectors().col(0);
            if (compute_intra_gap && dim >= 2) {
                sol.has_intra_gap = true;
                sol.intra_gap = es.eigenvalues()(1) - es.eigenvalues()(0);
            }
        } else {
            uint64_t rng_s = seed;
            Eigen::VectorXd v0(dim);
            for (int i = 0; i < dim; ++i) v0(i) = normal_draw_(rng_s);
            v0.normalize();

            const int m_it = std::min(max_iter, dim);
            std::vector<double> alphas;
            std::vector<double> betas;
            Eigen::VectorXd v_prev = Eigen::VectorXd::Zero(dim);
            Eigen::VectorXd v_cur = v0;
            Eigen::VectorXd w(dim);
            double prev_e0 = std::numeric_limits<double>::infinity();
            double prev_e1 = std::numeric_limits<double>::infinity();

            for (int it = 0; it < m_it; ++it) {
                matvec(v_cur, w);
                if (it > 0) w.noalias() -= betas.back() * v_prev;
                double al = v_cur.dot(w);
                w.noalias() -= al * v_cur;
                const double al_c = v_cur.dot(w);
                w.noalias() -= al_c * v_cur;
                al += al_c;
                alphas.push_back(al);
                const double b = w.norm();

                if ((it >= 8 && it % 4 == 0) || b < 1e-13 || it == m_it - 1) {
                    const int kd = static_cast<int>(alphas.size());
                    Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(kd, kd);
                    for (int j = 0; j < kd; ++j) tri(j, j) = alphas[static_cast<size_t>(j)];
                    for (int j = 0; j < kd - 1; ++j) {
                        tri(j, j + 1) = betas[static_cast<size_t>(j)];
                        tri(j + 1, j) = betas[static_cast<size_t>(j)];
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_t(tri, Eigen::EigenvaluesOnly);
                    const double c_e0 = es_t.eigenvalues()(0);
                    const double c_e1 = (kd > 1) ? es_t.eigenvalues()(1) : std::numeric_limits<double>::infinity();
                    const bool g_ok = (!compute_intra_gap) || (kd > 1 && std::abs(c_e1 - prev_e1) < tol * 10.0);
                    if (std::abs(c_e0 - prev_e0) < tol && g_ok) break;
                    prev_e0 = c_e0;
                    prev_e1 = c_e1;
                }
                if (b < 1e-13 || it == m_it - 1) break;
                betas.push_back(b);
                v_prev.swap(v_cur);
                v_cur = w / b;
            }

            const int kf = static_cast<int>(alphas.size());
            Eigen::MatrixXd tri_f = Eigen::MatrixXd::Zero(kf, kf);
            for (int j = 0; j < kf; ++j) tri_f(j, j) = alphas[static_cast<size_t>(j)];
            for (int j = 0; j < kf - 1; ++j) {
                tri_f(j, j + 1) = betas[static_cast<size_t>(j)];
                tri_f(j + 1, j) = betas[static_cast<size_t>(j)];
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_f(tri_f);
            const Eigen::VectorXd y0 = es_f.eigenvectors().col(0);
            const bool want_y1 = compute_intra_gap && kf >= 2;
            const Eigen::VectorXd y1 = want_y1 ? es_f.eigenvectors().col(1) : Eigen::VectorXd();

            sol.psi0 = Eigen::VectorXd::Zero(dim);
            Eigen::VectorXd psi1 = want_y1 ? Eigen::VectorXd::Zero(dim) : Eigen::VectorXd();
            v_prev.setZero(dim);
            v_cur = v0;
            for (int it = 0; it < kf; ++it) {
                sol.psi0.noalias() += y0(it) * v_cur;
                if (want_y1) psi1.noalias() += y1(it) * v_cur;
                if (it == kf - 1) break;
                matvec(v_cur, w);
                if (it > 0) w.noalias() -= betas[static_cast<size_t>(it - 1)] * v_prev;
                const double a_s = v_cur.dot(w);
                w.noalias() -= a_s * v_cur;
                w.noalias() -= v_cur.dot(w) * v_cur;
                const double b_s = w.norm();
                if (b_s < 1e-13) break;
                v_prev.swap(v_cur);
                v_cur = w / b_s;
            }
            sol.psi0.normalize();
            Eigen::VectorXd h_psi0(dim);
            matvec(sol.psi0, h_psi0);
            sol.e0 = sol.psi0.dot(h_psi0);

            if (want_y1) {
                psi1.noalias() -= sol.psi0.dot(psi1) * sol.psi0;
                const double n1 = psi1.norm();
                // A small remainder is a ghost of the ground state (no reorthogonalisation), not an excited state
                if (n1 > 0.5) {
                    psi1 /= n1;
                    Eigen::VectorXd h_psi1(dim);
                    matvec(psi1, h_psi1);
                    Eigen::Matrix2d sub2;
                    sub2(0, 0) = sol.e0;
                    sub2(0, 1) = sol.psi0.dot(h_psi1);
                    sub2(1, 0) = sub2(0, 1);
                    sub2(1, 1) = psi1.dot(h_psi1);
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es2(sub2);
                    sol.has_intra_gap = true;
                    sol.intra_gap = std::max(0.0, es2.eigenvalues()(1) - es2.eigenvalues()(0));
                } else if (dim >= 2) {
                    // Dedicated second Lanczos pass orthogonalized against sol.psi0
                    uint64_t rng2 = seed + 7919ULL;
                    Eigen::VectorXd v1(dim);
                    for (int i = 0; i < dim; ++i) v1(i) = normal_draw_(rng2);
                    v1.noalias() -= sol.psi0.dot(v1) * sol.psi0;
                    const double v1_nrm = v1.norm();
                    if (v1_nrm > 1e-13) {
                        v1 /= v1_nrm;
                        const int m2 = std::min(180, dim - 1);
                        std::vector<double> al2;
                        std::vector<double> be2;
                        al2.reserve(static_cast<size_t>(m2));
                        be2.reserve(static_cast<size_t>(m2));
                        Eigen::VectorXd vp2 = Eigen::VectorXd::Zero(dim);
                        Eigen::VectorXd vc2 = v1;
                        Eigen::VectorXd w2(dim);
                        double prev_e1_orth = std::numeric_limits<double>::infinity();
                        for (int it2 = 0; it2 < m2; ++it2) {
                            matvec(vc2, w2);
                            if (it2 > 0) w2.noalias() -= be2.back() * vp2;
                            double a2 = vc2.dot(w2);
                            w2.noalias() -= a2 * vc2;
                            w2.noalias() -= sol.psi0.dot(w2) * sol.psi0;
                            const double a2c = vc2.dot(w2);
                            w2.noalias() -= a2c * vc2;
                            a2 += a2c;
                            w2.noalias() -= sol.psi0.dot(w2) * sol.psi0;
                            al2.push_back(a2);
                            const double b2 = w2.norm();
                            if ((it2 >= 12 && it2 % 6 == 0) || b2 < 1e-13 || it2 == m2 - 1) {
                                const int kd2 = static_cast<int>(al2.size());
                                Eigen::MatrixXd t2 = Eigen::MatrixXd::Zero(kd2, kd2);
                                for (int j = 0; j < kd2; ++j) t2(j, j) = al2[static_cast<size_t>(j)];
                                for (int j = 0; j < kd2 - 1; ++j) {
                                    t2(j, j + 1) = be2[static_cast<size_t>(j)];
                                    t2(j + 1, j) = be2[static_cast<size_t>(j)];
                                }
                                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_o(t2, Eigen::EigenvaluesOnly);
                                const double c_e1 = es_o.eigenvalues()(0);
                                if (std::abs(c_e1 - prev_e1_orth) < tol * 10.0) break;
                                prev_e1_orth = c_e1;
                            }
                            if (b2 < 1e-13 || it2 == m2 - 1) break;
                            be2.push_back(b2);
                            vp2.swap(vc2);
                            vc2 = w2 / b2;
                        }
                        const int kf2 = static_cast<int>(al2.size());
                        Eigen::MatrixXd tf2 = Eigen::MatrixXd::Zero(kf2, kf2);
                        for (int j = 0; j < kf2; ++j) tf2(j, j) = al2[static_cast<size_t>(j)];
                        for (int j = 0; j < kf2 - 1; ++j) {
                            tf2(j, j + 1) = be2[static_cast<size_t>(j)];
                            tf2(j + 1, j) = be2[static_cast<size_t>(j)];
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_of(tf2, Eigen::EigenvaluesOnly);
                        sol.has_intra_gap = true;
                        sol.intra_gap = std::max(0.0, es_of.eigenvalues()(0) - sol.e0);
                    }
                }
            }
        }

        Eigen::VectorXd h_psi(dim);
        matvec(sol.psi0, h_psi);
        sol.e_var = std::max(0.0, h_psi.squaredNorm() - sol.e0 * sol.e0);
        return sol;
    }

    // ------------------------------------------------------------------------
    // Penrose-Onsager 1-RDM, Structure Factor, and Bosonization Packaging
    // ------------------------------------------------------------------------
    void populate_analytical_bosonization_(BosonObservablesCpp& obs) const {
        constexpr double kPi = 3.14159265358979323846;
        if (n_max_ == 1 && (2 * n_bosons_ == n_sites_) && std::abs(t_) > 1e-14) {
            const double d_xxz = V_ / (2.0 * std::abs(t_));
            obs.has_delta_xxz = true;
            obs.delta_xxz = d_xxz;
            if (d_xxz > -1.0 && d_xxz <= 1.0) {
                const double aco = std::acos(std::clamp(d_xxz, -1.0, 1.0));
                const double k_bethe = kPi / (2.0 * (kPi - aco));
                const double vs = (aco > 1e-12) ? (std::abs(t_) * kPi * std::sin(aco) / aco) : (kPi * std::abs(t_));
                obs.bosonization_regime = "exact_bethe_ansatz_xxz_hard_core_boson";
                obs.has_luttinger_K_analytic = true;
                obs.luttinger_K_analytic = k_bethe;
                obs.has_sound_velocity_analytic = true;
                obs.sound_velocity_analytic = vs;
                obs.has_one_body_decay_exponent = true;
                obs.one_body_decay_exponent = 1.0 / (2.0 * k_bethe);
            } else if (d_xxz > 1.0) {
                obs.bosonization_regime = "gapped_cdw_ising_insulator (V > 2|t|)";
            } else {
                obs.bosonization_regime = "phase_separated_ferromagnetic_cluster (V <= -2|t|)";
            }
            return;
        }

        if (n_max_ >= 2 && U_ > 1e-12 && std::abs(V_) < 1e-12 && std::abs(t_) > 1e-14 && n_bosons_ > 0) {
            const double nb = filling();
            const double k_bog = kPi * std::sqrt(2.0 * nb * std::abs(t_) / U_);
            const double v_bog = std::sqrt(2.0 * nb * std::abs(t_) * U_);
            const double q1 = periodic_ ? (2.0 * kPi / static_cast<double>(n_sites_))
                                        : (kPi / static_cast<double>(n_sites_ + 1));
            const double eps1 = 2.0 * std::abs(t_) * (1.0 - std::cos(q1));
            const double s_bog_q1 = nb * std::sqrt(eps1 / (eps1 + 2.0 * nb * U_));
            obs.bosonization_regime = "weak_coupling_bogoliubov_reference (valid for U/t << 1)";
            obs.has_bogoliubov_ref = true;
            obs.luttinger_K_bogoliubov = k_bog;
            obs.luttinger_K_bogoliubov_finite_q1 = (2.0 * kPi / q1) * s_bog_q1;
            obs.sound_velocity_bogoliubov = v_bog;
            obs.has_bkt_critical_K = is_unit_integer_filling();
            obs.bkt_unit_filling_critical_K = 2.0;
            return;
        }
        obs.bosonization_regime = "general_interacting_boson_chain";
    }

    void package_boson_observables_(
        const Eigen::MatrixXd& rho1_in,
        const Eigen::MatrixXd& nn_mat,
        const std::vector<double>& cutoff_probs,
        BosonObservablesCpp& obs
    ) const {
        constexpr double kPi = 3.14159265358979323846;
        const int n = n_sites_;
        const Eigen::MatrixXd rho_h = 0.5 * (rho1_in + rho1_in.transpose());
        const Eigen::VectorXd loc_n = rho_h.diagonal();

        obs.local_density.assign(loc_n.data(), loc_n.data() + n);
        obs.n_bosons_expectation = loc_n.sum();
        obs.filling = filling();
        obs.particle_number_variance = std::max(0.0, nn_mat.sum() - obs.n_bosons_expectation * obs.n_bosons_expectation);

        double ov_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            ov_sum += std::max(0.0, nn_mat(i, i) - loc_n(i) * loc_n(i));
        }
        obs.onsite_number_variance = ov_sum / static_cast<double>(n);

        obs.cutoff_occupancy_profile = cutoff_probs;
        obs.max_cutoff_occupancy_prob = cutoff_probs.empty() ? 0.0 : *std::max_element(cutoff_probs.begin(), cutoff_probs.end());
        obs.mean_cutoff_occupancy_prob =
            cutoff_probs.empty() ? 0.0 : (std::accumulate(cutoff_probs.begin(), cutoff_probs.end(), 0.0) / static_cast<double>(n));

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_1rdm(rho_h);
        const Eigen::VectorXd evals = es_1rdm.eigenvalues();
        const Eigen::MatrixXd evecs = es_1rdm.eigenvectors();
        const int n_nat = std::min(16, n);
        obs.natural_orbital_occupations.resize(static_cast<size_t>(n_nat));
        for (int k = 0; k < n_nat; ++k) {
            obs.natural_orbital_occupations[static_cast<size_t>(k)] = std::max(0.0, evals(n - 1 - k));
        }
        obs.condensate_eigenvalue = (obs.n_bosons_expectation > 1e-14) ? std::max(0.0, evals(n - 1)) : 0.0;
        obs.condensate_fraction =
            (obs.n_bosons_expectation > 1e-14) ? (obs.condensate_eigenvalue / obs.n_bosons_expectation) : 0.0;
        obs.condensate_orbital_density.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const double amp = evecs(i, n - 1);
            obs.condensate_orbital_density[static_cast<size_t>(i)] = amp * amp;
        }

        const Eigen::MatrixXd conn_nn = nn_mat - (loc_n * loc_n.transpose());
        const int n_mom = n / 2 + 1;
        obs.momenta_over_pi.resize(static_cast<size_t>(n_mom));
        obs.momentum_distribution = Eigen::VectorXd::Zero(n_mom);
        obs.density_structure_factor = Eigen::VectorXd::Zero(n_mom);
        for (int m = 0; m < n_mom; ++m) {
            const double q_val = 2.0 * kPi * static_cast<double>(m) / static_cast<double>(n);
            obs.momenta_over_pi[static_cast<size_t>(m)] = 2.0 * static_cast<double>(m) / static_cast<double>(n);
            double nk_acc = 0.0, sn_acc = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int l = 0; l < n; ++l) {
                    const double cs = std::cos(q_val * static_cast<double>(j - l));
                    nk_acc += cs * rho_h(j, l);
                    sn_acc += cs * conn_nn(j, l);
                }
            }
            obs.momentum_distribution(m) = std::max(0.0, nk_acc / static_cast<double>(n));
            obs.density_structure_factor(m) = std::max(0.0, sn_acc / static_cast<double>(n));
        }
        obs.n_k0 = obs.momentum_distribution(0);
        obs.n_k0_fraction = (obs.n_bosons_expectation > 1e-14) ? (obs.n_k0 / obs.n_bosons_expectation) : 0.0;

        double stag_acc = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int l = 0; l < n; ++l) {
                stag_acc += (((j - l) & 1) ? -1.0 : 1.0) * conn_nn(j, l);
            }
        }
        obs.cdw_structure_factor = std::max(0.0, stag_acc / static_cast<double>(n * n));

        if (periodic_) {
            obs.luttinger_K_est = (n_mom > 1) ? (static_cast<double>(n) * obs.density_structure_factor(1)) : 0.0;
        } else {
            Eigen::VectorXd w_obc(n);
            for (int j = 0; j < n; ++j) {
                w_obc(j) = 2.0 * std::cos(kPi * static_cast<double>(j + 1) / static_cast<double>(n + 1));
            }
            obs.luttinger_K_est = std::max(0.0, static_cast<double>(w_obc.transpose() * conn_nn * w_obc));
        }

        const int max_r = periodic_ ? (n / 2) : (n - 1);
        obs.distances.resize(static_cast<size_t>(max_r + 1));
        obs.one_body_corr = Eigen::VectorXd::Zero(max_r + 1);
        obs.density_corr_conn = Eigen::VectorXd::Zero(max_r + 1);
        obs.distances[0] = 0;
        obs.one_body_corr(0) = loc_n.mean();
        obs.density_corr_conn(0) = obs.onsite_number_variance;
        for (int r = 1; r <= max_r; ++r) {
            obs.distances[static_cast<size_t>(r)] = r;
            double g1_s = 0.0, dc_s = 0.0;
            const int cnt = periodic_ ? n : (n - r);
            for (int i = 0; i < cnt; ++i) {
                const int j = periodic_ ? ((i + r) % n) : (i + r);
                g1_s += rho_h(i, j);
                dc_s += conn_nn(i, j);
            }
            obs.one_body_corr(r) = g1_s / static_cast<double>(cnt);
            obs.density_corr_conn(r) = dc_s / static_cast<double>(cnt);
        }

        if (max_r >= 2) {
            double sb = 0.0;
            for (int r = 2; r <= max_r; ++r) {
                sb += ((r & 1) ? -1.0 : 1.0) * obs.density_corr_conn(r);
            }
            obs.staggered_density_bulk = sb / static_cast<double>(max_r - 1);
        } else if (max_r == 1) {
            obs.staggered_density_bulk = -obs.density_corr_conn(1);
        } else {
            obs.staggered_density_bulk = 0.0;
        }

        populate_analytical_bosonization_(obs);
        if (obs.has_luttinger_K_analytic) {
            obs.luttinger_K_abs_error = std::abs(obs.luttinger_K_est - obs.luttinger_K_analytic);
        }
    }

    std::string classify_boson_regime_(const BosonObservablesCpp& obs) const {
        if (n_bosons_ == 0 || n_bosons_ == n_sites_ * n_max_) {
            return "band_or_vacuum_insulator";
        }
        if (std::abs(U_) < 1e-12 && std::abs(V_) < 1e-12 && n_max_ >= std::max(2, n_bosons_)) {
            return "ideal_bec_condensate";
        }
        if (n_max_ == 1 && 2 * n_bosons_ == n_sites_ && V_ > 2.0 * std::abs(t_) + 1.0e-9) {
            return "cdw_insulator";
        }
        if (V_ > 1e-12 && obs.staggered_density_bulk > 0.075 &&
            ((n_max_ == 1 && V_ > 2.0 * std::abs(t_) + 1e-9) ||
             (n_max_ >= 2 && (obs.luttinger_K_est < 0.55 ||
                              (obs.has_mott_gap && obs.mott_charge_gap > 0.35 * std::max(1e-6, std::abs(t_))))))) {
            return "cdw_insulator";
        }
        if (is_unit_integer_filling()) {
            if (obs.has_mott_gap && obs.mott_charge_gap > 0.35 * std::max(1e-6, std::abs(t_))) {
                if (obs.luttinger_K_est < 1.85 && obs.onsite_number_variance < 0.35 * filling()) {
                    return "mott_insulator";
                }
            } else if (U_ > 3.4 * std::abs(t_) && obs.onsite_number_variance < 0.30 * filling() &&
                       obs.luttinger_K_est < 1.65) {
                return "mott_insulator";
            }
        }
        return "tomonaga_luttinger_superfluid";
    }
};

}  // namespace equipoise
