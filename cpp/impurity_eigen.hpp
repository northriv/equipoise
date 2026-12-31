// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// impurity_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for the
// 1D Single-Impurity Anderson / Kondo Model (SIAM):
//   1. Real-symmetric Kronecker-sector Lanczos ED (dim <= 650,000) with exact
//      Kondo screening-cloud <S_cloud(R)^2> profile, 4-state impurity RDM, and
//      reorthogonalized tridiagonal Lanczos local retarded Green's function
//      G_f^R(omega + i*eta) & spectral function A_f(omega) = -(1/pi) Im G_f^R.
//   2. 12-coset Grassmann-even (Z_2^F) & 4-coset U(1)_N Fermionic CAMPS / DMRG
//      with lock-free kamestm cooperative multi-trial & parameter-scan execution.
#pragma once
#include "kame_concurrency.hpp"

#include <bit>
#include <limits>
#include <numeric>
#include <thread>

#include "fermion_camps_eigen.hpp"

namespace equipoise {

struct ImpurityObservablesCpp {
    double energy = 0.0;
    double energy_per_site = 0.0;
    double energy_per_spin = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    bool converged = true;
    double gap = std::numeric_limits<double>::quiet_NaN();
    double spin_gap = std::numeric_limits<double>::quiet_NaN();
    double half_cut_entropy = 0.0;
    double max_entropy = 0.0;
    double impurity_entanglement_entropy = 0.0;
    std::vector<double> impurity_schmidt_spectrum;
    std::vector<double> entanglement_spectrum;
    Eigen::VectorXd bond_entropies;
    Eigen::VectorXd sweep_energies;

    double fermion_parity = 1.0;
    double fermion_parity_error = 0.0;
    double n_up_expectation = 0.0;
    double n_down_expectation = 0.0;
    double n_elec_expectation = 0.0;
    double particle_number_variance = 0.0;
    int64_t sector_dimension = 0;

    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;
    std::string clifford_coset_space;

    double hybridization_gamma0 = 0.0;
    double eps_f = 0.0;
    double impurity_occupancy = 0.0;
    double impurity_double_occupancy = 0.0;
    double prob_empty = 0.0;
    double prob_up = 0.0;
    double prob_down = 0.0;
    double prob_double = 0.0;

    double impurity_s2 = 0.0;
    double impurity_bath_singlet_sum = 0.0;
    // Objective the CAMPS solver minimizes (physical energy + sector penalty); the cooperative
    // `scan_parameter_stm` commits a candidate only if it lowers this value.
    double penalized_energy = std::numeric_limits<double>::quiet_NaN();
    // `scan_parameter_stm` only: incumbent penalized energy after the independent trials, before the
    // cooperative warm-start rounds (final `penalized_energy <= scan_phase1_penalized_energy`).
    double scan_phase1_penalized_energy = std::numeric_limits<double>::quiet_NaN();
    double total_spin_s2 = 0.0;
    double kondo_screening_half_radius = std::numeric_limits<double>::quiet_NaN();

    std::vector<int> distances;
    std::vector<int> block_lengths;
    Eigen::VectorXd local_density;
    Eigen::VectorXd local_sz;
    Eigen::VectorXd local_double_occupancy;
    Eigen::VectorXd local_s2_profile;
    Eigen::VectorXd impurity_spin_corr;
    Eigen::VectorXd cumulative_screening_s2;
    Eigen::VectorXd block_s2_profile;
    Eigen::VectorXd block_sz2_profile;
    std::string regime_diagnosis;

    bool has_spectral = false;
    double spectral_eta = 0.12;
    Eigen::VectorXd omega_grid;
    Eigen::VectorXd spectral_A_imp;
    Eigen::VectorXd spectral_A_up;
    Eigen::VectorXd spectral_A_down;
    Eigen::VectorXd greens_re_imp;
    Eigen::VectorXd greens_im_imp;
    double spectral_weight_sum = std::numeric_limits<double>::quiet_NaN();
    double spectral_first_moment = std::numeric_limits<double>::quiet_NaN();
    double spectral_first_moment_exact = std::numeric_limits<double>::quiet_NaN();
    double spectral_first_moment_error = std::numeric_limits<double>::quiet_NaN();
    double kondo_peak_A0 = std::numeric_limits<double>::quiet_NaN();
    double kondo_low_energy_window = std::numeric_limits<double>::quiet_NaN();
    double kondo_low_energy_weight = std::numeric_limits<double>::quiet_NaN();
    double hubbard_satellite_omega_pos = std::numeric_limits<double>::quiet_NaN();
    double hubbard_satellite_A_max = std::numeric_limits<double>::quiet_NaN();

    double elapsed_s = 0.0;
};

class AndersonImpurityCpp {
public:
    static constexpr int64_t kMaxImpuritySectorEdDim = 650000;
    using RowMajorMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;

    struct WeightedHopEntry {
        int src = 0;
        int dst = 0;
        double amp = 0.0;
    };

    struct SignHopEntry {
        int src = 0;
        int dst = 0;
        double sgn = 1.0;
    };

    struct ImpurityIncumbentState : public CampsStmIncumbentBase {
        double penalized_energy = std::numeric_limits<double>::infinity();
        ImpurityObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    AndersonImpurityCpp(
        int n_sites = 8,
        bool periodic_bath = false,
        double t = 1.0,
        double V_hyb = 0.5,
        double U = 4.0,
        double eps_f = std::numeric_limits<double>::quiet_NaN(),
        double U_bath = 0.0,
        double mu_bath = 0.0,
        double hz_imp = 0.0,
        int n_up = -1,
        int n_down = -1,
        double hz = 0.0
    )
        : n_sites_(n_sites),
          n_bath_(n_sites - 1),
          periodic_bath_(periodic_bath),
          P_(2 * n_sites),
          t_(t),
          V_hyb_(V_hyb),
          U_(U),
          eps_f_(std::isnan(eps_f) ? (-0.5 * U) : eps_f),
          U_bath_(U_bath),
          mu_bath_(mu_bath),
          hz_imp_(hz_imp),
          hz_(hz),
          h_phys_(2 * n_sites),
          h_pen_(2 * n_sites),
          corr_pauli_table_(2 * n_sites) {
        if (n_sites_ < 2 || n_sites_ > 62 || P_ > 256) {
            throw std::invalid_argument("AndersonImpurityCpp requires 2 <= n_sites <= 62");
        }
        if (n_up < -1 || n_down < -1) {
            throw std::invalid_argument("AndersonImpurityCpp requires n_up, n_down >= 0 (or -1 if omitted)");
        }
        if ((n_up >= 0) != (n_down >= 0)) {
            throw std::invalid_argument("Partial spin-sector specification (only n_up or only n_down) is ambiguous");
        }
        n_up_ = (n_up >= 0) ? n_up : ((n_sites_ + 1) / 2);
        n_down_ = (n_down >= 0) ? n_down : (n_sites_ / 2);
        if (n_up_ < 0 || n_up_ > n_sites_ || n_down_ < 0 || n_down_ > n_sites_) {
            throw std::invalid_argument("AndersonImpurityCpp requires 0 <= n_up, n_down <= n_sites");
        }
        n_elec_ = n_up_ + n_down_;
        sector_dim_ = binom_i64_(n_sites_, n_up_) * binom_i64_(n_sites_, n_down_);

        if (std::abs(V_hyb_) > 0.0) {
            hop_bonds_.emplace_back(0, 1, V_hyb_);
        }
        for (int i = 1; i < n_sites_ - 1; ++i) {
            if (std::abs(t_) > 0.0) {
                hop_bonds_.emplace_back(i, i + 1, t_);
            }
        }
        if (periodic_bath_ && n_bath_ >= 3 && std::abs(t_) > 0.0) {
            hop_bonds_.emplace_back(1, n_sites_ - 1, t_);
        }
    }

    int n_sites() const noexcept { return n_sites_; }
    int n_bath() const noexcept { return n_bath_; }
    bool periodic_bath() const noexcept { return periodic_bath_; }
    int num_modes() const noexcept { return P_; }
    int n_up() const noexcept { return n_up_; }
    int n_down() const noexcept { return n_down_; }
    int n_elec() const noexcept { return n_elec_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }
    int target_fermion_parity() const noexcept { return (n_elec_ & 1) ? -1 : 1; }
    double hybridization_gamma0() const noexcept {
        return (V_hyb_ * V_hyb_) / std::max(std::abs(t_), 1e-12);
    }

    // ------------------------------------------------------------------------
    // 1. Canonical (N_up, N_dn) Sector Lanczos ED + Continued-Fraction G_f^R(w)
    // ------------------------------------------------------------------------
    ImpurityObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        bool compute_spectral = true,
        double omega_min = std::numeric_limits<double>::quiet_NaN(),
        double omega_max = std::numeric_limits<double>::quiet_NaN(),
        int num_omega = 241,
        double eta = 0.12,
        int lanczos_poles = 80,
        int max_iter = 160,
        double tol = 1e-12,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        if (sector_dim_ > kMaxImpuritySectorEdDim) {
            throw std::invalid_argument("Anderson impurity sector dimension exceeds 650,000 ED guardrail");
        }
        const int L = n_sites_;

        const double w_bound = std::max(
            4.0 * std::max(std::abs(t_), 0.25),
            0.85 * std::abs(U_) + 2.5 * std::max({std::abs(t_), std::abs(V_hyb_), 0.25})
        );
        const double w_min = std::isnan(omega_min) ? (-w_bound) : omega_min;
        const double w_max = std::isnan(omega_max) ? (+w_bound) : omega_max;

        SectorOperator sec_gs = build_sector_operator_(n_up_, n_down_);
        auto [e0, gap_val, psi_mat] = lanczos_ground_matrix_(
            sec_gs, compute_gap, max_iter, tol, seed
        );

        RowMajorMat h_psi(sec_gs.du, sec_gs.dd);
        sec_gs.apply(psi_mat, h_psi);
        const double e_var = std::max(0.0, h_psi.squaredNorm() - e0 * e0);

        double spin_gap = std::numeric_limits<double>::quiet_NaN();
        if (compute_gap && n_up_ == n_down_ && n_up_ < L && n_down_ > 0 &&
            std::abs(hz_imp_) < 1e-12 && std::abs(hz_) < 1e-12) {
            const int64_t dim_s1 = binom_i64_(L, n_up_ + 1) * binom_i64_(L, n_down_ - 1);
            if (dim_s1 <= 200000) {
                SectorOperator sec_s1 = build_sector_operator_(n_up_ + 1, n_down_ - 1);
                auto [e0_s1, _g1, _p1] = lanczos_ground_matrix_(sec_s1, false, max_iter, tol, seed + 19ULL);
                (void)_g1;
                (void)_p1;
                spin_gap = std::max(0.0, e0_s1 - e0);
            }
        }

        // Spatial cut entropies: impurity cut (l_cut = 1) and half-chain cut (l_cut = max(1, L / 2))
        auto spatial_cut_entropy = [&](int l_cut) -> std::pair<double, std::vector<double>> {
            const uint64_t low_m = (uint64_t{1} << l_cut) - 1ULL;
            std::map<std::pair<uint64_t, uint64_t>, int> l_map, r_map;
            std::vector<uint64_t> u_l_id(static_cast<size_t>(sec_gs.du)), u_r_id(static_cast<size_t>(sec_gs.du));
            std::vector<int> nu_r_par(static_cast<size_t>(sec_gs.du));
            for (int iu = 0; iu < sec_gs.du; ++iu) {
                const uint64_t mu = sec_gs.u_masks[static_cast<size_t>(iu)];
                nu_r_par[static_cast<size_t>(iu)] = std::popcount(mu >> l_cut) & 1;
                u_l_id[static_cast<size_t>(iu)] = mu & low_m;
                u_r_id[static_cast<size_t>(iu)] = mu >> l_cut;
            }
            std::vector<uint64_t> d_l_id(static_cast<size_t>(sec_gs.dd)), d_r_id(static_cast<size_t>(sec_gs.dd));
            std::vector<int> nd_l_par(static_cast<size_t>(sec_gs.dd));
            for (int id = 0; id < sec_gs.dd; ++id) {
                const uint64_t md = sec_gs.d_masks[static_cast<size_t>(id)];
                nd_l_par[static_cast<size_t>(id)] = std::popcount(md & low_m) & 1;
                d_l_id[static_cast<size_t>(id)] = md & low_m;
                d_r_id[static_cast<size_t>(id)] = md >> l_cut;
            }

            std::vector<int> row_idx(static_cast<size_t>(sec_gs.du * sec_gs.dd));
            std::vector<int> col_idx(static_cast<size_t>(sec_gs.du * sec_gs.dd));
            for (int iu = 0; iu < sec_gs.du; ++iu) {
                const uint64_t ul = u_l_id[static_cast<size_t>(iu)];
                const uint64_t ur = u_r_id[static_cast<size_t>(iu)];
                for (int id = 0; id < sec_gs.dd; ++id) {
                    const std::pair<uint64_t, uint64_t> l_key = {ul, d_l_id[static_cast<size_t>(id)]};
                    const std::pair<uint64_t, uint64_t> r_key = {ur, d_r_id[static_cast<size_t>(id)]};
                    auto [itl, _1] = l_map.emplace(l_key, static_cast<int>(l_map.size()));
                    auto [itr, _2] = r_map.emplace(r_key, static_cast<int>(r_map.size()));
                    const size_t flat = static_cast<size_t>(iu * sec_gs.dd + id);
                    row_idx[flat] = itl->second;
                    col_idx[flat] = itr->second;
                }
            }
            Eigen::MatrixXd b_mat = Eigen::MatrixXd::Zero(
                static_cast<int>(l_map.size()), static_cast<int>(r_map.size())
            );
            for (int iu = 0; iu < sec_gs.du; ++iu) {
                const int pur = nu_r_par[static_cast<size_t>(iu)];
                for (int id = 0; id < sec_gs.dd; ++id) {
                    const double sgn = (pur & nd_l_par[static_cast<size_t>(id)]) ? -1.0 : 1.0;
                    const size_t flat = static_cast<size_t>(iu * sec_gs.dd + id);
                    b_mat(row_idx[flat], col_idx[flat]) = sgn * psi_mat(iu, id);
                }
            }
            Eigen::MatrixXd gram;
            if (b_mat.rows() <= b_mat.cols()) {
                gram.noalias() = b_mat * b_mat.transpose();
            } else {
                gram.noalias() = b_mat.transpose() * b_mat;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(gram, Eigen::EigenvaluesOnly);
            const auto& ev = es.eigenvalues();
            std::vector<double> schmidt;
            schmidt.reserve(8);
            double s_vn = 0.0;
            for (int idx = static_cast<int>(ev.size()) - 1; idx >= 0; --idx) {
                const double pv = std::max(0.0, ev(idx));
                if (pv > 1e-16) s_vn -= pv * std::log(pv);
                if (schmidt.size() < 8) schmidt.push_back(pv);
            }
            return {s_vn, std::move(schmidt)};
        };

        auto [s_imp, imp_schmidt] = spatial_cut_entropy(1);
        auto [s_half, half_schmidt] = spatial_cut_entropy(std::max(1, L / 2));

        // Densities, double occupancies, and full L x L spin correlation matrix C_{ij} = <S_i . S_j>
        RowMajorMat psi_sq = psi_mat.array().square().matrix();
        Eigen::VectorXd prob_u = psi_sq.rowwise().sum();
        Eigen::VectorXd prob_d = psi_sq.colwise().sum().transpose();

        Eigen::VectorXd n_up_sites = sec_gs.u_occ.transpose() * prob_u;
        Eigen::VectorXd n_dn_sites = sec_gs.d_occ.transpose() * prob_d;
        Eigen::MatrixXd uu_corr = sec_gs.u_occ.transpose() * prob_u.asDiagonal() * sec_gs.u_occ;
        Eigen::MatrixXd dd_corr = sec_gs.d_occ.transpose() * prob_d.asDiagonal() * sec_gs.d_occ;
        Eigen::MatrixXd ud_corr = sec_gs.u_occ.transpose() * psi_sq * sec_gs.d_occ;
        Eigen::VectorXd dbl_sites = ud_corr.diagonal();

        Eigen::VectorXd local_density = n_up_sites + n_dn_sites;
        Eigen::VectorXd local_sz = 0.5 * (n_up_sites - n_dn_sites);
        Eigen::VectorXd local_s2 = 0.75 * (n_up_sites + n_dn_sites - 2.0 * dbl_sites);

        Eigen::MatrixXd zz_mat = 0.25 * (uu_corr - ud_corr - ud_corr.transpose() + dd_corr);
        Eigen::MatrixXd ss_mat = zz_mat;
        for (int i = 0; i < L; ++i) {
            zz_mat(i, i) = 0.25 * (n_up_sites(i) + n_dn_sites(i) - 2.0 * dbl_sites(i));
            ss_mat(i, i) = local_s2(i);
        }

        // Prebuild 1-particle hop tables c_j^dag c_i for transverse spin correlations <S_i^+ S_j^->
        std::vector<std::vector<std::vector<SignHopEntry>>> u_1p(
            static_cast<size_t>(L), std::vector<std::vector<SignHopEntry>>(static_cast<size_t>(L))
        );
        std::vector<std::vector<std::vector<SignHopEntry>>> d_1p(
            static_cast<size_t>(L), std::vector<std::vector<SignHopEntry>>(static_cast<size_t>(L))
        );
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) {
                if (i == j) continue;
                u_1p[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    build_1p_sign_hops_(sec_gs.u_masks, sec_gs.u_map, /*j_cre=*/i, /*i_ann=*/j);
                d_1p[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                    build_1p_sign_hops_(sec_gs.d_masks, sec_gs.d_map, /*j_cre=*/j, /*i_ann=*/i);
            }
        }

        for (int i = 0; i < L; ++i) {
            for (int j = i + 1; j < L; ++j) {
                const auto& ou = u_1p[static_cast<size_t>(i)][static_cast<size_t>(j)];
                const auto& od = d_1p[static_cast<size_t>(j)][static_cast<size_t>(i)];
                double sp_sm = 0.0;
                if (!ou.empty() && !od.empty()) {
                    double acc = 0.0;
                    for (const auto& eu : ou) {
                        const double* dst_row = psi_mat.data() + static_cast<size_t>(eu.dst) * static_cast<size_t>(sec_gs.dd);
                        const double* src_row = psi_mat.data() + static_cast<size_t>(eu.src) * static_cast<size_t>(sec_gs.dd);
                        double r_sum = 0.0;
                        for (const auto& ed : od) {
                            r_sum += ed.sgn * dst_row[ed.dst] * src_row[ed.src];
                        }
                        acc += eu.sgn * r_sum;
                    }
                    sp_sm = -acc;
                }
                ss_mat(i, j) = zz_mat(i, j) + sp_sm;
                ss_mat(j, i) = ss_mat(i, j);
            }
        }

        ImpurityObservablesCpp obs;
        obs.energy = e0;
        obs.energy_per_site = e0 / static_cast<double>(L);
        obs.energy_per_spin = e0 / static_cast<double>(P_);
        obs.energy_variance = e_var;
        const double res_norm = std::sqrt(std::max(0.0, e_var));
        const bool base_conv = (e_var <= std::max(1e-10, 1e-8 * std::max(1.0, e0 * e0)));
        const bool gap_conv = (!std::isfinite(gap_val) || gap_val <= 1e-12 || res_norm <= 1e-2 * gap_val);
        obs.converged = (base_conv && gap_conv);
        obs.gap = gap_val;
        obs.spin_gap = spin_gap;
        obs.half_cut_entropy = s_half;
        obs.max_entropy = s_half;
        obs.impurity_entanglement_entropy = s_imp;
        obs.impurity_schmidt_spectrum = std::move(imp_schmidt);
        obs.entanglement_spectrum = std::move(half_schmidt);
        obs.fermion_parity = static_cast<double>(target_fermion_parity());
        obs.fermion_parity_error = 0.0;
        obs.n_up_expectation = static_cast<double>(n_up_);
        obs.n_down_expectation = static_cast<double>(n_down_);
        obs.n_elec_expectation = static_cast<double>(n_elec_);
        obs.particle_number_variance = 0.0;
        obs.sector_dimension = sector_dim_;
        obs.hybridization_gamma0 = hybridization_gamma0();
        obs.eps_f = eps_f_;

        populate_spin_and_impurity_profiles_(obs, n_up_sites, n_dn_sites, dbl_sites, local_s2, zz_mat, ss_mat);

        if (compute_spectral) {
            const int nw = std::max(11, num_omega);
            obs.has_spectral = true;
            obs.spectral_eta = eta;
            obs.omega_grid = Eigen::VectorXd::LinSpaced(nw, w_min, w_max);

            constexpr double kInvPi = 0.31830988618379067154;
            const double low_win = std::max(
                2.0 * eta,
                std::min(0.6 * std::max(obs.hybridization_gamma0, 0.15), 0.25 * std::max(std::abs(U_), 1.0))
            );

            auto eval_channel_gf = [&](bool is_up) -> std::tuple<Eigen::VectorXcd, double, double, double> {
                std::vector<double> all_om, all_wt;
                if (is_up) {
                    if (n_up_ < L) {
                        SectorOperator sec_p = build_sector_operator_(n_up_ + 1, n_down_);
                        RowMajorMat seed_p = RowMajorMat::Zero(sec_p.du, sec_gs.dd);
                        for (int iu = 0; iu < sec_gs.du; ++iu) {
                            const uint64_t m = sec_gs.u_masks[static_cast<size_t>(iu)];
                            if ((m & 1ULL) == 0ULL) {
                                const int dst = sec_p.u_map.at(m | 1ULL);
                                seed_p.row(dst) = psi_mat.row(iu);
                            }
                        }
                        append_lanczos_poles_(sec_p, seed_p, e0, /*is_addition=*/true, lanczos_poles, tol, all_om, all_wt);
                    }
                    if (n_up_ > 0) {
                        SectorOperator sec_m = build_sector_operator_(n_up_ - 1, n_down_);
                        RowMajorMat seed_m = RowMajorMat::Zero(sec_m.du, sec_gs.dd);
                        for (int iu = 0; iu < sec_gs.du; ++iu) {
                            const uint64_t m = sec_gs.u_masks[static_cast<size_t>(iu)];
                            if ((m & 1ULL) != 0ULL) {
                                const int dst = sec_m.u_map.at(m ^ 1ULL);
                                seed_m.row(dst) = psi_mat.row(iu);
                            }
                        }
                        append_lanczos_poles_(sec_m, seed_m, e0, /*is_addition=*/false, lanczos_poles, tol, all_om, all_wt);
                    }
                } else {
                    const double up_par_sgn = (n_up_ & 1) ? -1.0 : 1.0;
                    if (n_down_ < L) {
                        SectorOperator sec_p = build_sector_operator_(n_up_, n_down_ + 1);
                        RowMajorMat seed_p = RowMajorMat::Zero(sec_gs.du, sec_p.dd);
                        for (int id = 0; id < sec_gs.dd; ++id) {
                            const uint64_t m = sec_gs.d_masks[static_cast<size_t>(id)];
                            if ((m & 1ULL) == 0ULL) {
                                const int dst = sec_p.d_map.at(m | 1ULL);
                                seed_p.col(dst) = up_par_sgn * psi_mat.col(id);
                            }
                        }
                        append_lanczos_poles_(sec_p, seed_p, e0, /*is_addition=*/true, lanczos_poles, tol, all_om, all_wt);
                    }
                    if (n_down_ > 0) {
                        SectorOperator sec_m = build_sector_operator_(n_up_, n_down_ - 1);
                        RowMajorMat seed_m = RowMajorMat::Zero(sec_gs.du, sec_m.dd);
                        for (int id = 0; id < sec_gs.dd; ++id) {
                            const uint64_t m = sec_gs.d_masks[static_cast<size_t>(id)];
                            if ((m & 1ULL) != 0ULL) {
                                const int dst = sec_m.d_map.at(m ^ 1ULL);
                                seed_m.col(dst) = up_par_sgn * psi_mat.col(id);
                            }
                        }
                        append_lanczos_poles_(sec_m, seed_m, e0, /*is_addition=*/false, lanczos_poles, tol, all_om, all_wt);
                    }
                }

                Eigen::VectorXcd g_ret = Eigen::VectorXcd::Zero(nw);
                const size_t np = all_om.size();
                for (int iw = 0; iw < nw; ++iw) {
                    const std::complex<double> z(obs.omega_grid(iw), eta);
                    std::complex<double> acc(0.0, 0.0);
                    for (size_t p = 0; p < np; ++p) {
                        acc += all_wt[p] / (z - all_om[p]);
                    }
                    g_ret(iw) = acc;
                }
                double w_sum = 0.0, m1 = 0.0, low = 0.0;
                for (size_t p = 0; p < np; ++p) {
                    w_sum += all_wt[p];
                    m1 += all_om[p] * all_wt[p];
                    // Part of the broadened line between -low_win and low_win, whatever the frequency grid resolves.
                    low += all_wt[p] * kInvPi * (std::atan((low_win - all_om[p]) / eta) + std::atan((low_win + all_om[p]) / eta));
                }
                return {std::move(g_ret), w_sum, m1, low};
            };

            auto [g_up, wsum_up, m1_up, low_up] = eval_channel_gf(true);
            Eigen::VectorXcd g_dn;
            double wsum_dn = 0.0, m1_dn = 0.0, low_dn = 0.0;
            if (n_up_ == n_down_ && std::abs(hz_imp_) < 1e-13 && std::abs(hz_) < 1e-13) {
                g_dn = g_up;
                wsum_dn = wsum_up;
                m1_dn = m1_up;
                low_dn = low_up;
            } else {
                std::tie(g_dn, wsum_dn, m1_dn, low_dn) = eval_channel_gf(false);
            }

            Eigen::VectorXcd g_avg = 0.5 * (g_up + g_dn);
            obs.spectral_A_up = (-kInvPi) * g_up.imag();
            obs.spectral_A_down = (-kInvPi) * g_dn.imag();
            obs.spectral_A_imp = 0.5 * (obs.spectral_A_up + obs.spectral_A_down);
            obs.greens_re_imp = g_avg.real();
            obs.greens_im_imp = g_avg.imag();

            const double hz0_eff = hz_imp_ + hz_;
            const double m1_up_exact = (eps_f_ - 0.5 * hz0_eff) + U_ * n_dn_sites(0);
            const double m1_dn_exact = (eps_f_ + 0.5 * hz0_eff) + U_ * n_up_sites(0);
            obs.spectral_weight_sum = 0.5 * (wsum_up + wsum_dn);
            obs.spectral_first_moment = 0.5 * (m1_up + m1_dn);
            obs.spectral_first_moment_exact = 0.5 * (m1_up_exact + m1_dn_exact);
            obs.spectral_first_moment_error = std::abs(obs.spectral_first_moment - obs.spectral_first_moment_exact);

            int idx0 = 0;
            obs.omega_grid.cwiseAbs().minCoeff(&idx0);
            obs.kondo_peak_A0 = obs.spectral_A_imp(idx0);

            const double sat_thresh = std::max(0.25 * std::abs(U_), low_win);
            double best_sat_a = -1.0;
            double best_sat_w = std::numeric_limits<double>::quiet_NaN();
            for (int iw = 0; iw < nw; ++iw) {
                const double wv = obs.omega_grid(iw);
                if (std::abs(U_) > 1e-9 && wv >= sat_thresh && obs.spectral_A_imp(iw) > best_sat_a) {
                    best_sat_a = obs.spectral_A_imp(iw);
                    best_sat_w = wv;
                }
            }
            obs.kondo_low_energy_window = low_win;
            obs.kondo_low_energy_weight = 0.5 * (low_up + low_dn);
            if (best_sat_a >= 0.0) {
                obs.hubbard_satellite_omega_pos = best_sat_w;
                obs.hubbard_satellite_A_max = best_sat_a;
            }
        }

        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // ------------------------------------------------------------------------
    // 2. 12-Coset Parity-Even (Z_2^F) / 4-Coset U(1)_N Fermionic CAMPS & DMRG
    // ------------------------------------------------------------------------
    ImpurityObservablesCpp run_camps(
        int chi_max = 20,
        int n_sweeps = 10,
        int mode = 2,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        uint64_t seed = 42ULL,
        int n_trials = 2,
        bool compute_variance = true
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        ensure_pauli_tables_built_();
        const int nt_base = std::max(1, n_trials);
        std::vector<std::pair<int, int>> imp_parts;
        if (std::abs(V_hyb_) <= 1.0e-12) {
            for (int iu = 0; iu <= 1; ++iu) {
                for (int idn = 0; idn <= 1; ++idn) {
                    if (n_up_ - iu >= 0 && n_up_ - iu <= n_sites_ - 1 &&
                        n_down_ - idn >= 0 && n_down_ - idn <= n_sites_ - 1) {
                        imp_parts.emplace_back(iu, idn);
                    }
                }
            }
        }
        if (imp_parts.size() < 2) {
            imp_parts.clear();
            imp_parts.emplace_back(-1, -1);
        }
        const int n_parts = static_cast<int>(imp_parts.size());
        const int nt = nt_base * n_parts;
        std::vector<ImpurityIncumbentState> trials(static_cast<size_t>(nt));

        if (nt == 1) {
            run_single_trial_(
                chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, seed,
                nullptr, &trials[0], compute_variance, imp_parts[0]
            );
        } else {
            const unsigned hw = equipoise::effective_worker_threads();
            const int n_workers = std::min(nt, static_cast<int>(std::min(hw, 16U)));
            std::atomic<int> next_tr{0};
            auto worker = [&]() {
                ScopedParallelNestingGuard nest_guard(n_workers > 1);
                while (true) {
                    const int idx_all = next_tr.fetch_add(1, std::memory_order_relaxed);
                    if (idx_all >= nt) break;
                    const int p_idx = idx_all / nt_base;
                    const int tr = idx_all % nt_base;
                    const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(p_idx);
                    run_single_trial_(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, t_seed,
                        nullptr, &trials[static_cast<size_t>(idx_all)], false, imp_parts[static_cast<size_t>(p_idx)]
                    );
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        }

        int best_idx = 0;
        for (int tr = 1; tr < nt; ++tr) {
            if (trials[static_cast<size_t>(tr)].penalized_energy < trials[static_cast<size_t>(best_idx)].penalized_energy) {
                best_idx = tr;
            }
        }
        ImpurityIncumbentState& best = trials[static_cast<size_t>(best_idx)];
        if (nt > 1 && compute_variance) {
            finalize_variance_(best);
        }
        best.obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return best.obs;
    }

    // ------------------------------------------------------------------------
    // 3. Cooperative Lock-Free kamestm Parameter Scanner
    // ------------------------------------------------------------------------
    static std::tuple<std::vector<ImpurityObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int n_sites,
        bool periodic_bath,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_t = 1.0,
        double base_V_hyb = 0.5,
        double base_U = 4.0,
        double base_eps_f = -2.0,
        bool symmetric_eps_f = false,
        double base_U_bath = 0.0,
        double base_mu_bath = 0.0,
        double base_hz_imp = 0.0,
        int n_up = -1,
        int n_down = -1,
        int chi_max = 20,
        int n_sweeps = 10,
        int mode = 2,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        uint64_t seed = 42ULL,
        double base_hz = 0.0
    ) {
        using NodeT = CampsFieldStmNode;
        using Shot = Transactional::Snapshot<NodeT>;
        using Tr = Transactional::Transaction<NodeT>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts < 1) {
            return {{}, 0, 0, 0.0};
        }
        const int nt = std::max(1, n_trials);
        if (n_pts * nt > 2000) {
            throw std::invalid_argument("n_pts * n_trials must be <= 2000");
        }

        std::vector<std::unique_ptr<AndersonImpurityCpp>> models;
        models.reserve(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double t_v = base_t, vh_v = base_V_hyb, u_v = base_U, ef_v = base_eps_f;
            double ub_v = base_U_bath, mub_v = base_mu_bath, hz_v = base_hz_imp, hzu_v = base_hz;
            const double pv = values(i);
            if (param_name == "U") {
                u_v = pv;
                if (symmetric_eps_f) ef_v = -0.5 * u_v;
            } else if (param_name == "V_hyb") {
                vh_v = pv;
            } else if (param_name == "eps_f") {
                ef_v = pv;
            } else if (param_name == "hz_imp") {
                hz_v = pv;
            } else if (param_name == "hz") {
                hzu_v = pv;
            } else if (param_name == "U_bath") {
                ub_v = pv;
            } else if (param_name == "t") {
                t_v = pv;
            } else if (param_name == "mu" || param_name == "mu_bath") {
                mub_v = pv;
            } else {
                throw std::invalid_argument("Unsupported AndersonImpurityCpp scan parameter: " + param_name);
            }

            models.emplace_back(std::make_unique<AndersonImpurityCpp>(
                n_sites, periodic_bath, t_v, vh_v, u_v, ef_v, ub_v, mub_v, hz_v, n_up, n_down, hzu_v
            ));
            models.back()->ensure_pauli_tables_built_();
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        const int total_tasks = n_pts * nt;
        auto task_q = std::make_unique<equipoise::UnlimitedTaskQueue>();
        for (int i = 0; i < n_pts; ++i) {
            for (int tr = 0; tr < nt; ++tr) {
                const uint64_t tok = (uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(tr);
                task_q->push(tok);
            }
        }

        const unsigned hw = equipoise::effective_worker_threads();
        const int n_workers = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));
        auto done_tasks = std::make_shared<std::atomic<int>>(0);
        auto run_h = current_thread_run_handle();
        const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_tasks + total_coop_tasks;
        if (run_h) {
            run_h->attach_camps_scan(param_name, values, static_cast<double>(2 * n_sites), stm_nodes, grand_total);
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
                const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(i);
                local_shared_ptr<ImpurityIncumbentState> cand(new ImpurityIncumbentState());
                models[static_cast<size_t>(i)]->run_single_trial_(
                    chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, t_seed,
                    nullptr, cand.get(), false
                );
                cand->physical_energy = cand->obs.energy;
                cand->half_cut_entropy = cand->obs.half_cut_entropy;
                cand->max_entropy = cand->obs.max_entropy;
                cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                cand->disentangle_moves = cand->obs.disentangle_moves;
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

        std::vector<double> phase1_pen_e(static_cast<size_t>(n_pts), std::numeric_limits<double>::quiet_NaN());
        for (int i = 0; i < n_pts; ++i) {
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& inc = shot[*stm_nodes[static_cast<size_t>(i)]].incumbent;
            if (inc) phase1_pen_e[static_cast<size_t>(i)] = inc->energy;
        }

        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(3, n_sweeps / 2);
            const int warm_polish = std::min(polish_sweeps, std::max(1, warm_sweeps - 1));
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
                auto coop_q = std::make_unique<equipoise::UnlimitedTaskQueue>();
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
                            const auto* nb_state = static_cast<const ImpurityIncumbentState*>(nb_base.get());
                            const uint64_t w_seed =
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1));
                            local_shared_ptr<ImpurityIncumbentState> cand(new ImpurityIncumbentState());
                            models[static_cast<size_t>(i)]->run_single_trial_(
                                chi_max, warm_sweeps, mode, warm_polish, lanczos_iter, tol, w_seed,
                                nb_state, cand.get(), false
                            );
                            cand->physical_energy = cand->obs.energy;
                            cand->half_cut_entropy = cand->obs.half_cut_entropy;
                            cand->max_entropy = cand->obs.max_entropy;
                            cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                            cand->disentangle_moves = cand->obs.disentangle_moves;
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

        std::vector<ImpurityObservablesCpp> out(static_cast<size_t>(n_pts));
        int64_t total_commits = 0;
        int64_t total_coop_imp = 0;
        std::vector<ImpurityIncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop_imp += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<ImpurityIncumbentState*>(
                static_cast<const ImpurityIncumbentState*>(pl.incumbent.get())
            );
        }

        if (compute_variance) {
            std::atomic<int> next_pt{0};
            const int nw_p = std::min(n_pts, static_cast<int>(std::min(hw, 24U)));
            auto post_worker = [&]() {
                ScopedParallelNestingGuard nest_guard(nw_p > 1);
                while (true) {
                    const int i = next_pt.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pts) break;
                    models[static_cast<size_t>(i)]->finalize_variance_(*winners[static_cast<size_t>(i)]);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(std::max(0, nw_p - 1)));
            for (int w = 1; w < nw_p; ++w) pool.emplace_back(post_worker);
            post_worker();
            for (auto& th : pool) th.join();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            winners[static_cast<size_t>(i)]->obs.scan_phase1_penalized_energy = phase1_pen_e[static_cast<size_t>(i)];
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop_imp, wall_s};
    }

private:
    int n_sites_ = 8;
    int n_bath_ = 7;
    bool periodic_bath_ = false;
    int P_ = 16;
    double t_ = 1.0;
    double V_hyb_ = 0.5;
    double U_ = 4.0;
    double eps_f_ = -2.0;
    double U_bath_ = 0.0;
    double mu_bath_ = 0.0;
    double hz_imp_ = 0.0;
    double hz_ = 0.0;
    int n_up_ = 4;
    int n_down_ = 4;
    int n_elec_ = 8;
    int64_t sector_dim_ = 0;
    std::vector<std::tuple<int, int, double>> hop_bonds_;

    mutable std::once_flag pauli_init_flag_;
    mutable double c_phys_ = 0.0;
    mutable double c_pen_ = 0.0;
    mutable BitPackedPauliSumCpp h_phys_;
    mutable BitPackedPauliSumCpp h_pen_;
    mutable BitPackedPauliSumCpp corr_pauli_table_;
    mutable std::vector<double> corr_rows_c0_;
    mutable std::vector<std::vector<std::pair<int, double>>> corr_row_decomps_;
    mutable std::vector<int> z1_rows_;
    mutable std::map<std::pair<int, int>, int> z2_rows_;
    mutable std::map<std::pair<int, int>, int> xy_spin_rows_;

    struct SectorOperator {
        int L = 0;
        int du = 0;
        int dd = 0;
        std::vector<uint64_t> u_masks;
        std::vector<uint64_t> d_masks;
        std::unordered_map<uint64_t, int> u_map;
        std::unordered_map<uint64_t, int> d_map;
        RowMajorMat u_occ;
        RowMajorMat d_occ;
        RowMajorMat diag_mat;
        std::vector<WeightedHopEntry> u_hops;
        std::vector<WeightedHopEntry> d_hops;

        void apply(const RowMajorMat& psi_in, RowMajorMat& psi_out) const {
            psi_out = diag_mat.cwiseProduct(psi_in);
            for (const auto& h : u_hops) {
                psi_out.row(h.dst).noalias() += h.amp * psi_in.row(h.src);
            }
            if (!d_hops.empty()) {
                RowMajorMat psi_t = psi_in.transpose();
                RowMajorMat out_t = RowMajorMat::Zero(dd, du);
                for (const auto& h : d_hops) {
                    out_t.row(h.dst).noalias() += h.amp * psi_t.row(h.src);
                }
                psi_out.noalias() += out_t.transpose();
            }
        }
    };

    static int64_t binom_i64_(int n, int k) noexcept {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        const int kk = std::min(k, n - k);
        int64_t res = 1;
        for (int i = 1; i <= kk; ++i) {
            res = (res * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
        }
        return res;
    }

    static std::vector<uint64_t> enumerate_bitmasks_(int L, int k) {
        if (L > 62) throw std::invalid_argument("L > 62 exceeds 64-bit bitmask limit");
        if (k < 0 || k > L) return {};
        if (k == 0) return {0ULL};
        const int64_t cnt = binom_i64_(L, k);
        std::vector<uint64_t> out;
        out.reserve(static_cast<size_t>(cnt));
        uint64_t cur = (uint64_t{1} << k) - 1ULL;
        const uint64_t limit = uint64_t{1} << L;
        while (cur < limit) {
            out.push_back(cur);
            const uint64_t c = cur & (~cur + 1ULL);
            const uint64_t r = cur + c;
            cur = (((r ^ cur) >> 2) / c) | r;
        }
        return out;
    }

    static std::vector<SignHopEntry> build_1p_sign_hops_(
        const std::vector<uint64_t>& masks,
        const std::unordered_map<uint64_t, int>& m_map,
        int j_cre,
        int i_ann
    ) {
        std::vector<SignHopEntry> out;
        if (j_cre == i_ann || masks.empty()) return out;
        const int p = std::min(i_ann, j_cre);
        const int q = std::max(i_ann, j_cre);
        const uint64_t btw = ((uint64_t{1} << q) - 1ULL) ^ ((uint64_t{1} << (p + 1)) - 1ULL);
        const int n = static_cast<int>(masks.size());
        for (int idx = 0; idx < n; ++idx) {
            const uint64_t m = masks[static_cast<size_t>(idx)];
            if (((m >> i_ann) & 1ULL) && !((m >> j_cre) & 1ULL)) {
                const uint64_t dm = (m ^ (uint64_t{1} << i_ann)) | (uint64_t{1} << j_cre);
                const auto it = m_map.find(dm);
                if (it != m_map.end()) {
                    const double sg = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                    out.push_back({idx, it->second, sg});
                }
            }
        }
        return out;
    }

    std::vector<WeightedHopEntry> build_weighted_hops_(
        const std::vector<uint64_t>& masks,
        const std::unordered_map<uint64_t, int>& m_map
    ) const {
        std::vector<WeightedHopEntry> out;
        const int n = static_cast<int>(masks.size());
        if (n <= 1) return out;
        for (const auto& [b0, b1, amp] : hop_bonds_) {
            if (std::abs(amp) <= 1e-15) continue;
            const int p = std::min(b0, b1);
            const int q = std::max(b0, b1);
            const uint64_t btw = ((uint64_t{1} << q) - 1ULL) ^ ((uint64_t{1} << (p + 1)) - 1ULL);
            for (int idx = 0; idx < n; ++idx) {
                const uint64_t m = masks[static_cast<size_t>(idx)];
                const bool occ_p = ((m >> p) & 1ULL) != 0ULL;
                const bool occ_q = ((m >> q) & 1ULL) != 0ULL;
                if (occ_p != occ_q) {
                    const uint64_t dm = m ^ ((uint64_t{1} << p) | (uint64_t{1} << q));
                    const auto it = m_map.find(dm);
                    if (it != m_map.end()) {
                        const double sg = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                        out.push_back({idx, it->second, -amp * sg});
                    }
                }
            }
        }
        std::sort(out.begin(), out.end(), [](const WeightedHopEntry& a, const WeightedHopEntry& b) {
            return (a.dst < b.dst) || (a.dst == b.dst && a.src < b.src);
        });
        return out;
    }

    SectorOperator build_sector_operator_(int nu, int nd) const {
        SectorOperator sec;
        sec.L = n_sites_;
        sec.u_masks = enumerate_bitmasks_(n_sites_, nu);
        sec.d_masks = enumerate_bitmasks_(n_sites_, nd);
        sec.du = static_cast<int>(sec.u_masks.size());
        sec.dd = static_cast<int>(sec.d_masks.size());
        sec.u_map.reserve(static_cast<size_t>(sec.du * 2 + 4));
        sec.d_map.reserve(static_cast<size_t>(sec.dd * 2 + 4));
        sec.u_occ = RowMajorMat::Zero(sec.du, n_sites_);
        sec.d_occ = RowMajorMat::Zero(sec.dd, n_sites_);
        for (int iu = 0; iu < sec.du; ++iu) {
            const uint64_t m = sec.u_masks[static_cast<size_t>(iu)];
            sec.u_map[m] = iu;
            for (int x = 0; x < n_sites_; ++x) {
                if ((m >> x) & 1ULL) sec.u_occ(iu, x) = 1.0;
            }
        }
        for (int id = 0; id < sec.dd; ++id) {
            const uint64_t m = sec.d_masks[static_cast<size_t>(id)];
            sec.d_map[m] = id;
            for (int x = 0; x < n_sites_; ++x) {
                if ((m >> x) & 1ULL) sec.d_occ(id, x) = 1.0;
            }
        }
        sec.u_hops = build_weighted_hops_(sec.u_masks, sec.u_map);
        sec.d_hops = build_weighted_hops_(sec.d_masks, sec.d_map);

        const double hz0 = hz_imp_ + hz_;
        Eigen::VectorXd v_up = (eps_f_ - 0.5 * hz0) * sec.u_occ.col(0);
        Eigen::VectorXd v_dn = (eps_f_ + 0.5 * hz0) * sec.d_occ.col(0);
        if ((std::abs(mu_bath_) > 1e-15 || std::abs(hz_) > 1e-15) && n_sites_ > 1) {
            v_up.noalias() += (-mu_bath_ - 0.5 * hz_) * sec.u_occ.rightCols(n_sites_ - 1).rowwise().sum();
            v_dn.noalias() += (-mu_bath_ + 0.5 * hz_) * sec.d_occ.rightCols(n_sites_ - 1).rowwise().sum();
        }
        sec.diag_mat = RowMajorMat::Zero(sec.du, sec.dd);
        for (int iu = 0; iu < sec.du; ++iu) {
            sec.diag_mat.row(iu).array() = v_up(iu) + v_dn.transpose().array();
        }
        if (std::abs(U_) > 1e-15 || std::abs(U_bath_) > 1e-15) {
            Eigen::VectorXd u_vec = Eigen::VectorXd::Constant(n_sites_, U_bath_);
            u_vec(0) = U_;
            sec.diag_mat.noalias() += (sec.u_occ * u_vec.asDiagonal()) * sec.d_occ.transpose();
        }
        return sec;
    }

    static std::tuple<double, double, RowMajorMat> lanczos_ground_matrix_(
        const SectorOperator& sec,
        bool compute_gap,
        int max_iter,
        double tol,
        uint64_t seed
    ) {
        const int dim = sec.du * sec.dd;
        if (dim <= 0) {
            throw std::invalid_argument("Empty fermion sector in lanczos_ground_matrix_");
        }
        if (dim == 1) {
            RowMajorMat e1 = RowMajorMat::Ones(1, 1), he1(1, 1);
            sec.apply(e1, he1);
            return {he1(0, 0), 0.0, e1};
        }
        if (dim <= 64) {
            Eigen::MatrixXd h_dense = Eigen::MatrixXd::Zero(dim, dim);
            RowMajorMat e_mat = RowMajorMat::Zero(sec.du, sec.dd);
            RowMajorMat h_col(sec.du, sec.dd);
            for (int c = 0; c < dim; ++c) {
                e_mat.data()[c] = 1.0;
                sec.apply(e_mat, h_col);
                h_dense.col(c) = Eigen::Map<const Eigen::VectorXd>(h_col.data(), dim);
                e_mat.data()[c] = 0.0;
            }
            h_dense = 0.5 * (h_dense + h_dense.transpose().eval());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h_dense);
            const double e0 = es.eigenvalues()(0);
            const double gap = compute_gap ? std::max(0.0, es.eigenvalues()(1) - e0)
                                           : std::numeric_limits<double>::quiet_NaN();
            RowMajorMat psi(sec.du, sec.dd);
            Eigen::Map<Eigen::VectorXd>(psi.data(), dim) = es.eigenvectors().col(0);
            return {e0, gap, std::move(psi)};
        }

        const int m_sub = std::min(dim, std::max(40, std::min(max_iter, 120)));
        const int k_keep_max = std::min(8, std::max(2, m_sub / 4));
        const int max_restarts = 25;
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);

        Eigen::MatrixXd V(dim, m_sub);
        for (int i = 0; i < dim; ++i) V(i, 0) = nd(rng);
        V.col(0).normalize();

        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(m_sub, m_sub);
        RowMajorMat w_mat(sec.du, sec.dd);

        double best_e0 = 0.0;
        double best_gap = compute_gap ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd best_psi = V.col(0);

        int start_it = 0;
        for (int restart = 0; restart <= max_restarts; ++restart) {
            int used_m = start_it;
            double b_last = 0.0;
            Eigen::VectorXd w_last = Eigen::VectorXd::Zero(dim);

            for (int it = start_it; it < m_sub; ++it) {
                Eigen::Map<const RowMajorMat> v_map(V.col(it).data(), sec.du, sec.dd);
                sec.apply(v_map, w_mat);
                Eigen::VectorXd w = Eigen::Map<const Eigen::VectorXd>(w_mat.data(), dim);

                // Project against current orthonormal basis V(:, 0..it) (CGS2 for full reorthogonalization)
                Eigen::VectorXd h_col = V.leftCols(it + 1).transpose() * w;
                w.noalias() -= V.leftCols(it + 1) * h_col;
                Eigen::VectorXd corr = V.leftCols(it + 1).transpose() * w;
                w.noalias() -= V.leftCols(it + 1) * corr;
                h_col += corr;

                for (int r = 0; r <= it; ++r) {
                    T(r, it) = h_col(r);
                    T(it, r) = h_col(r);
                }

                used_m = it + 1;
                b_last = w.norm();
                if (b_last < 1e-13 || it == m_sub - 1) {
                    w_last = w;
                    break;
                }
                T(it + 1, it) = b_last;
                T(it, it + 1) = b_last;
                V.col(it + 1) = w / b_last;
            }

            Eigen::MatrixXd T_sub = 0.5 * (T.topLeftCorner(used_m, used_m) + T.topLeftCorner(used_m, used_m).transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(T_sub);
            const Eigen::VectorXd& ev = ts.eigenvalues();
            const Eigen::MatrixXd& U = ts.eigenvectors();

            best_e0 = ev(0);
            const double gap_est = (used_m >= 2) ? std::max(0.0, ev(1) - ev(0)) : 0.0;
            best_gap = compute_gap ? gap_est : std::numeric_limits<double>::quiet_NaN();
            best_psi = V.leftCols(used_m) * U.col(0);
            best_psi.normalize();

            const double res0 = b_last * std::abs(U(used_m - 1, 0));
            const double res1 = (used_m >= 2) ? (b_last * std::abs(U(used_m - 1, 1))) : 0.0;
            const double scale_e = std::max(1.0, std::abs(best_e0));
            const double res_tol = std::max(
                1e-12 * scale_e,
                std::min(std::max(tol, 1e-10) * scale_e, 1e-3 * std::max(gap_est, 1e-8))
            );
            const bool conv0 = (res0 <= res_tol);
            const bool conv1 = (!compute_gap || used_m < 2 || res1 <= 10.0 * res_tol);
            if (conv0 && conv1) {
                break;
            }
            if (restart == max_restarts || used_m >= dim) {
                break;
            }

            // Thick restart: keep lowest k_keep Ritz vectors + normalized residual vector
            const int k_keep = std::min(k_keep_max, used_m - 2);
            if (k_keep < 1) {
                break;
            }
            Eigen::MatrixXd V_new = V.leftCols(used_m) * U.leftCols(k_keep);
            V.leftCols(k_keep) = V_new;
            if (b_last < 1e-13) {
                // Lucky invariant subspace; inject a fresh orthogonal random vector to catch missed sectors
                Eigen::VectorXd fresh(dim);
                for (int i = 0; i < dim; ++i) fresh(i) = nd(rng);
                Eigen::VectorXd ov = V.leftCols(k_keep).transpose() * fresh;
                fresh.noalias() -= V.leftCols(k_keep) * ov;
                ov = V.leftCols(k_keep).transpose() * fresh;
                fresh.noalias() -= V.leftCols(k_keep) * ov;
                const double fn = fresh.norm();
                if (fn < 1e-13) break;
                V.col(k_keep) = fresh / fn;
                T.setZero();
                for (int r = 0; r < k_keep; ++r) T(r, r) = ev(r);
            } else {
                Eigen::VectorXd r_vec = w_last / b_last;
                Eigen::VectorXd ov = V.leftCols(k_keep).transpose() * r_vec;
                r_vec.noalias() -= V.leftCols(k_keep) * ov;
                const double rn = r_vec.norm();
                if (rn < 1e-13) break;
                V.col(k_keep) = r_vec / rn;
                T.setZero();
                for (int r = 0; r < k_keep; ++r) {
                    T(r, r) = ev(r);
                    const double coup = b_last * U(used_m - 1, r);
                    T(r, k_keep) = coup;
                    T(k_keep, r) = coup;
                }
            }
            start_it = k_keep;
        }

        RowMajorMat psi_out(sec.du, sec.dd);
        Eigen::Map<Eigen::VectorXd>(psi_out.data(), dim) = best_psi;
        return {best_e0, best_gap, std::move(psi_out)};
    }

    static void append_lanczos_poles_(
        const SectorOperator& sec,
        const RowMajorMat& seed_mat,
        double e0,
        bool is_addition,
        int n_poles,
        double tol,
        std::vector<double>& out_omegas,
        std::vector<double>& out_weights
    ) {
        const int dim = sec.du * sec.dd;
        const double norm_sq = seed_mat.squaredNorm();
        if (dim <= 0 || norm_sq < 1e-28) return;

        const int m_max = std::min(std::max(1, n_poles), dim);
        Eigen::MatrixXd V(dim, m_max);
        V.col(0) = Eigen::Map<const Eigen::VectorXd>(seed_mat.data(), dim) / std::sqrt(norm_sq);

        std::vector<double> alphas;
        std::vector<double> betas;
        alphas.reserve(static_cast<size_t>(m_max));
        betas.reserve(static_cast<size_t>(m_max));
        RowMajorMat w_mat(sec.du, sec.dd);
        int used_m = 0;

        for (int it = 0; it < m_max; ++it) {
            Eigen::Map<const RowMajorMat> v_map(V.col(it).data(), sec.du, sec.dd);
            sec.apply(v_map, w_mat);
            Eigen::VectorXd w = Eigen::Map<const Eigen::VectorXd>(w_mat.data(), dim);
            if (it > 0) {
                w.noalias() -= betas[static_cast<size_t>(it - 1)] * V.col(it - 1);
            }
            const double a_k = V.col(it).dot(w);
            alphas.push_back(a_k);
            w.noalias() -= a_k * V.col(it);
            if (it > 0) {
                Eigen::VectorXd ov = V.leftCols(it + 1).transpose() * w;
                w.noalias() -= V.leftCols(it + 1) * ov;
            }
            const double b_k = w.norm();
            used_m = it + 1;
            if (b_k < std::max(tol, 1e-12) || it == m_max - 1) {
                break;
            }
            betas.push_back(b_k);
            V.col(it + 1) = w / b_k;
        }

        Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(used_m, used_m);
        for (int r = 0; r < used_m; ++r) tri(r, r) = alphas[static_cast<size_t>(r)];
        for (int r = 0; r < static_cast<int>(betas.size()) && r + 1 < used_m; ++r) {
            tri(r, r + 1) = betas[static_cast<size_t>(r)];
            tri(r + 1, r) = betas[static_cast<size_t>(r)];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tri);
        for (int k = 0; k < used_m; ++k) {
            const double c0 = ts.eigenvectors()(0, k);
            const double wt = norm_sq * c0 * c0;
            if (wt > 1e-16) {
                const double ev = ts.eigenvalues()(k);
                out_omegas.push_back(is_addition ? (ev - e0) : (e0 - ev));
                out_weights.push_back(wt);
            }
        }
    }

    static double estimate_screening_half_radius_(const Eigen::VectorXd& cum_s2, double imp_s2) {
        if (cum_s2.size() < 2 || imp_s2 <= 1e-9) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double target = 0.5 * imp_s2;
        if (cum_s2(cum_s2.size() - 1) > target) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double prev = cum_s2(0);
        for (int r = 1; r < cum_s2.size(); ++r) {
            const double cur = cum_s2(r);
            if (cur <= target) {
                const double denom = std::max(1e-12, prev - cur);
                const double frac = std::clamp((prev - target) / denom, 0.0, 1.0);
                return static_cast<double>(r - 1) + frac;
            }
            prev = cur;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    static std::string classify_impurity_regime_(
        double U,
        double gamma0,
        double hz_imp,
        double imp_s2,
        double singlet_sum,
        double imp_occ
    ) {
        if (std::abs(U) < 1e-9) return "free_resonant_level";
        if (std::abs(hz_imp) > 0.25 * std::max(gamma0, 0.1)) return "zeeman_polarized_local_moment";
        if (std::abs(imp_occ - 1.0) > 0.30) return "mixed_valence_regime";
        if (imp_s2 >= 0.48 && singlet_sum <= -0.25) return "kondo_local_moment_singlet";
        return "weak_to_intermediate_correlated_impurity";
    }

    void populate_spin_and_impurity_profiles_(
        ImpurityObservablesCpp& obs,
        const Eigen::VectorXd& n_up_sites,
        const Eigen::VectorXd& n_dn_sites,
        const Eigen::VectorXd& dbl_sites,
        const Eigen::VectorXd& local_s2,
        const Eigen::MatrixXd& zz_mat,
        const Eigen::MatrixXd& ss_mat
    ) const {
        const int L = n_sites_;
        obs.local_density = n_up_sites + n_dn_sites;
        obs.local_sz = 0.5 * (n_up_sites - n_dn_sites);
        obs.local_double_occupancy = dbl_sites;
        obs.local_s2_profile = local_s2;

        obs.impurity_occupancy = obs.local_density(0);
        obs.impurity_double_occupancy = dbl_sites(0);
        obs.prob_double = dbl_sites(0);
        obs.prob_up = std::max(0.0, n_up_sites(0) - obs.prob_double);
        obs.prob_down = std::max(0.0, n_dn_sites(0) - obs.prob_double);
        obs.prob_empty = std::max(0.0, 1.0 - obs.prob_up - obs.prob_down - obs.prob_double);

        obs.distances.resize(static_cast<size_t>(L));
        obs.block_lengths.resize(static_cast<size_t>(L));
        obs.impurity_spin_corr = Eigen::VectorXd::Zero(L);
        obs.cumulative_screening_s2 = Eigen::VectorXd::Zero(L);
        obs.block_sz2_profile = Eigen::VectorXd::Zero(L);
        for (int r = 0; r < L; ++r) {
            obs.distances[static_cast<size_t>(r)] = r;
            obs.block_lengths[static_cast<size_t>(r)] = r + 1;
            obs.impurity_spin_corr(r) = ss_mat(0, r);
            obs.cumulative_screening_s2(r) = ss_mat.topLeftCorner(r + 1, r + 1).sum();
            obs.block_sz2_profile(r) = zz_mat.topLeftCorner(r + 1, r + 1).sum();
        }
        obs.block_s2_profile = obs.cumulative_screening_s2;
        obs.impurity_s2 = local_s2(0);
        obs.impurity_bath_singlet_sum = (L > 1) ? ss_mat.row(0).tail(L - 1).sum() : 0.0;
        obs.total_spin_s2 = obs.cumulative_screening_s2(L - 1);
        obs.kondo_screening_half_radius = estimate_screening_half_radius_(obs.cumulative_screening_s2, obs.impurity_s2);
        obs.regime_diagnosis = classify_impurity_regime_(
            U_, obs.hybridization_gamma0, hz_imp_ + hz_, obs.impurity_s2, obs.impurity_bath_singlet_sum, obs.impurity_occupancy
        );
    }

    // ------------------------------------------------------------------------
    // Pauli Hamiltonian, Correlation Catalog & 12-Coset CAMPS Internals
    // ------------------------------------------------------------------------
    void ensure_pauli_tables_built_() const {
        std::call_once(pauli_init_flag_, [this]() {
            build_pauli_hamiltonians_();
            build_correlation_catalog_();
        });
    }

    static void append_pauli_sum_(BitPackedPauliSumCpp& dst, const BitPackedPauliSumCpp& src) {
        for (int m = 0; m < src.num_terms; ++m) {
            dst.x_words.push_back(src.x_words[static_cast<size_t>(m)]);
            dst.z_words.push_back(src.z_words[static_cast<size_t>(m)]);
            dst.signs.push_back(src.signs[static_cast<size_t>(m)]);
            dst.weights.push_back(src.weights[static_cast<size_t>(m)]);
            ++dst.num_terms;
        }
    }

    void build_pauli_hamiltonians_() const {
        BitPackedPauliSumCpp raw_phys(P_);
        double c0 = 0.0;

        auto add_mon = [&](const std::vector<std::pair<int, bool>>& ops, double coeff) {
            if (std::abs(coeff) <= 1e-15) return;
            auto [dc, dt] = fermion_monomial_hermitian_bitpacked_cpp(P_, ops, std::complex<double>(coeff, 0.0));
            c0 += dc;
            append_pauli_sum_(raw_phys, dt);
        };

        // Impurity site 0 (modes 0 = up, 1 = down)
        const double hz0 = hz_imp_ + hz_;
        add_mon({{0, true}, {0, false}}, eps_f_ - 0.5 * hz0);
        add_mon({{1, true}, {1, false}}, eps_f_ + 0.5 * hz0);
        if (std::abs(U_) > 1e-15) {
            add_mon({{0, true}, {0, false}, {1, true}, {1, false}}, U_);
        }

        // Bath sites 1 .. L - 1
        const double eb_up = -mu_bath_ - 0.5 * hz_;
        const double eb_dn = -mu_bath_ + 0.5 * hz_;
        for (int i = 1; i < n_sites_; ++i) {
            const int qu = 2 * i, qd = 2 * i + 1;
            if (std::abs(eb_up) > 1e-15) {
                add_mon({{qu, true}, {qu, false}}, eb_up);
            }
            if (std::abs(eb_dn) > 1e-15) {
                add_mon({{qd, true}, {qd, false}}, eb_dn);
            }
            if (std::abs(U_bath_) > 1e-15) {
                add_mon({{qu, true}, {qu, false}, {qd, true}, {qd, false}}, U_bath_);
            }
        }

        // Hybridization + bath hopping bonds
        for (const auto& [i, j, amp] : hop_bonds_) {
            for (int sp = 0; sp < 2; ++sp) {
                add_mon({{2 * i + sp, true}, {2 * j + sp, false}}, -2.0 * amp);
            }
        }

        c_phys_ = c0;
        h_phys_ = deduplicate_bitpacked_pauli_sum(raw_phys);

        const double e_scale = std::max(
            std::abs(t_) + std::abs(V_hyb_) + std::abs(U_) + std::abs(eps_f_) +
            std::abs(mu_bath_) + std::abs(U_bath_) + std::abs(hz_imp_) + std::abs(hz_),
            1.0
        );
        const double lam = std::max(10.0, 6.0 * e_scale);
        BitPackedPauliSumCpp raw_pen = h_phys_;
        double c_pen = c_phys_;

        for (int sp = 0; sp < 2; ++sp) {
            const int n_target = (sp == 0) ? n_up_ : n_down_;
            const double lg = static_cast<double>(n_sites_);
            const double delta = 0.5 * lg - static_cast<double>(n_target);
            c_pen += lam * (delta * delta + 0.25 * lg);
            for (int ia = 0; ia < n_sites_; ++ia) {
                const int qa = 2 * ia + sp;
                if (std::abs(delta) > 1e-15) {
                    raw_pen.add_term(-lam * delta, {{qa, 2}});
                }
                for (int ib = ia + 1; ib < n_sites_; ++ib) {
                    const int qb = 2 * ib + sp;
                    raw_pen.add_term(0.5 * lam, {{qa, 2}, {qb, 2}});
                }
            }
        }
        c_pen_ = c_pen;
        h_pen_ = deduplicate_bitpacked_pauli_sum(raw_pen);
    }

    void build_correlation_catalog_() const {
        std::map<PauliWordKey, int> unique_paulis;
        auto intern_tab = [&](double c0, const BitPackedPauliSumCpp& tab) -> int {
            std::vector<std::pair<int, double>> decomp;
            decomp.reserve(static_cast<size_t>(tab.num_terms));
            for (int m = 0; m < tab.num_terms; ++m) {
                const PauliWordKey key{tab.x_words[static_cast<size_t>(m)], tab.z_words[static_cast<size_t>(m)]};
                auto it = unique_paulis.find(key);
                int uid = 0;
                if (it == unique_paulis.end()) {
                    uid = corr_pauli_table_.num_terms;
                    unique_paulis.emplace(key, uid);
                    corr_pauli_table_.x_words.push_back(key.first);
                    corr_pauli_table_.z_words.push_back(key.second);
                    corr_pauli_table_.signs.push_back(0);
                    corr_pauli_table_.weights.push_back(1.0);
                    ++corr_pauli_table_.num_terms;
                } else {
                    uid = it->second;
                }
                decomp.emplace_back(uid, tab.signed_weight(m));
            }
            const int r_idx = static_cast<int>(corr_rows_c0_.size());
            corr_rows_c0_.push_back(c0);
            corr_row_decomps_.push_back(std::move(decomp));
            return r_idx;
        };

        z1_rows_.resize(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            BitPackedPauliSumCpp t1(P_);
            t1.add_term(1.0, {{q, 2}});
            z1_rows_[static_cast<size_t>(q)] = intern_tab(0.0, t1);
        }
        for (int q1 = 0; q1 < P_; ++q1) {
            for (int q2 = q1 + 1; q2 < P_; ++q2) {
                BitPackedPauliSumCpp t2(P_);
                t2.add_term(1.0, {{q1, 2}, {q2, 2}});
                z2_rows_[{q1, q2}] = intern_tab(0.0, t2);
            }
        }
        for (int i = 0; i < n_sites_; ++i) {
            for (int j = i + 1; j < n_sites_; ++j) {
                auto [c0, t_xy] = fermion_monomial_hermitian_bitpacked_cpp(
                    P_,
                    {{2 * i, true}, {2 * i + 1, false}, {2 * j + 1, true}, {2 * j, false}},
                    std::complex<double>(1.0, 0.0)
                );
                xy_spin_rows_[{i, j}] = intern_tab(c0, t_xy);
            }
        }
    }

    std::vector<SiteTensor> build_parity_graded_seed_mps_(
        int chi_max,
        std::mt19937_64& rng,
        std::pair<int, int> imp_occ = {-1, -1}
    ) const {
        using cd = std::complex<double>;
        const int L = n_sites_;
        const bool fixed_imp = imp_occ.first >= 0 && imp_occ.second >= 0;
        // A fixed impurity needs more starting states: two-site updates cannot reach a cut sector that none of them has
        const int k_states = std::min(std::max(3, chi_max), fixed_imp ? 32 : 8);
        std::vector<std::vector<uint8_t>> bitstrings;
        bitstrings.reserve(static_cast<size_t>(k_states));

        if (fixed_imp) {
            const int iu = imp_occ.first;
            const int idn = imp_occ.second;
            const int rem_u = n_up_ - iu;
            const int rem_d = n_down_ - idn;
            std::vector<uint8_t> b1(static_cast<size_t>(P_), 0);
            b1[0] = static_cast<uint8_t>(iu);
            b1[1] = static_cast<uint8_t>(idn);
            // Staggered bath spins, as in the coupled chain (all up spins on one side is a poor start: sweeps get stuck)
            std::vector<int> order_u, order_d;
            for (int x = 1; x < L; x += 2) order_u.push_back(x);
            for (int x = 2; x < L; x += 2) order_u.push_back(x);
            for (int x = 2; x < L; x += 2) order_d.push_back(x);
            for (int x = (L % 2 == 0) ? L - 1 : L - 2; x >= 1; x -= 2) order_d.push_back(x);
            for (int k = 0; k < rem_u; ++k) b1[static_cast<size_t>(2 * order_u[static_cast<size_t>(k)])] = 1;
            for (int k = 0; k < rem_d; ++k) b1[static_cast<size_t>(2 * order_d[static_cast<size_t>(k)] + 1)] = 1;
            bitstrings.push_back(std::move(b1));
            auto sample_bath = [&](int count) {
                std::vector<int> pool(static_cast<size_t>(std::max(0, L - 1)));
                std::iota(pool.begin(), pool.end(), 1);
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(static_cast<size_t>(std::max(0, count)));
                return pool;
            };
            while (static_cast<int>(bitstrings.size()) < k_states) {
                std::vector<uint8_t> bk(static_cast<size_t>(P_), 0);
                bk[0] = static_cast<uint8_t>(iu);
                bk[1] = static_cast<uint8_t>(idn);
                for (int x : sample_bath(rem_u)) bk[static_cast<size_t>(2 * x)] = 1;
                for (int x : sample_bath(rem_d)) bk[static_cast<size_t>(2 * x + 1)] = 1;
                bitstrings.push_back(std::move(bk));
            }
        } else {
            // 1. Impurity singly occupied (up) + staggered bath spins
            std::vector<uint8_t> b1(static_cast<size_t>(P_), 0);
            std::vector<int> u_sites;
            for (int x = 0; x < L && static_cast<int>(u_sites.size()) < n_up_; x += 2) u_sites.push_back(x);
            for (int x = 0; x < L && static_cast<int>(u_sites.size()) < n_up_; ++x) {
                if (std::find(u_sites.begin(), u_sites.end(), x) == u_sites.end()) u_sites.push_back(x);
            }
            std::vector<int> d_sites;
            for (int x = 1; x < L && static_cast<int>(d_sites.size()) < n_down_; x += 2) d_sites.push_back(x);
            for (int x = L - 1; x >= 0 && static_cast<int>(d_sites.size()) < n_down_; --x) {
                if (std::find(d_sites.begin(), d_sites.end(), x) == d_sites.end()) d_sites.push_back(x);
            }
            for (int x : u_sites) b1[static_cast<size_t>(2 * x)] = 1;
            for (int x : d_sites) b1[static_cast<size_t>(2 * x + 1)] = 1;
            bitstrings.push_back(b1);

            // 2. Opposite-spin Kondo singlet partner
            if (n_up_ == n_down_) {
                std::vector<uint8_t> b2(static_cast<size_t>(P_), 0);
                for (int x = 0; x < L; ++x) {
                    b2[static_cast<size_t>(2 * x)] = b1[static_cast<size_t>(2 * x + 1)];
                    b2[static_cast<size_t>(2 * x + 1)] = b1[static_cast<size_t>(2 * x)];
                }
                bitstrings.push_back(std::move(b2));
            }

            auto sample_k = [&](int count) {
                std::vector<int> pool(static_cast<size_t>(L));
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(static_cast<size_t>(count));
                return pool;
            };
            while (static_cast<int>(bitstrings.size()) < k_states) {
                std::vector<uint8_t> bk(static_cast<size_t>(P_), 0);
                for (int x : sample_k(n_up_)) bk[static_cast<size_t>(2 * x)] = 1;
                for (int x : sample_k(n_down_)) bk[static_cast<size_t>(2 * x + 1)] = 1;
                bitstrings.push_back(std::move(bk));
            }
        }

        const int k_act = static_cast<int>(bitstrings.size());
        std::vector<std::vector<int>> cum_par(static_cast<size_t>(k_act), std::vector<int>(static_cast<size_t>(P_), 0));
        for (int ki = 0; ki < k_act; ++ki) {
            int p_acc = 0;
            for (int q = 0; q < P_; ++q) {
                p_acc ^= static_cast<int>(bitstrings[static_cast<size_t>(ki)][static_cast<size_t>(q)]);
                cum_par[static_cast<size_t>(ki)][static_cast<size_t>(q)] = p_acc;
            }
        }

        std::normal_distribution<double> nd(0.0, 1.0);
        Eigen::VectorXcd amps(k_act);
        for (int ki = 0; ki < k_act; ++ki) amps(ki) = cd(nd(rng), 0.25 * nd(rng));
        amps(0) = cd(1.4, 0.0);
        if (!fixed_imp && k_act >= 2 && n_up_ == n_down_) amps(1) = cd(1.4, 0.0);
        amps.normalize();

        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            const int dl = (q == 0) ? 1 : k_act;
            const int dr = (q == P_ - 1) ? 1 : k_act;
            tensors[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
            tensors[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int ki = 0; ki < k_act; ++ki) {
                const int occ = static_cast<int>(bitstrings[static_cast<size_t>(ki)][static_cast<size_t>(q)]);
                const int rl = (q == 0) ? 0 : ki;
                const int rr = (q == P_ - 1) ? 0 : ki;
                tensors[static_cast<size_t>(q)][occ](rl, rr) += (q == 0) ? amps(ki) : cd(1.0, 0.0);
                if (dl > 1 && dr > 1 && (!fixed_imp || q >= 2)) {
                    const int tp = cum_par[static_cast<size_t>(ki)][static_cast<size_t>(q)];
                    std::vector<int> partners;
                    for (int kp = 0; kp < dr; ++kp) {
                        if (kp != rr && cum_par[static_cast<size_t>(kp)][static_cast<size_t>(q)] == tp) {
                            partners.push_back(kp);
                        }
                    }
                    if (!partners.empty()) {
                        const int kp_sel = partners[static_cast<size_t>(ki) % partners.size()];
                        tensors[static_cast<size_t>(q)][occ](rl, kp_sel) += 0.02 * cd(nd(rng), 0.4 * nd(rng));
                    }
                }
            }
        }

        for (int q = 0; q < P_ - 1; ++q) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(2 * dl, dr);
            mat.topRows(dl) = tensors[static_cast<size_t>(q)][0];
            mat.bottomRows(dl) = tensors[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = std::max(1, std::min(chi_max, static_cast<int>(svd.singularValues().size())));
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(rk);
            tensors[static_cast<size_t>(q)][0] = uk.topRows(dl);
            tensors[static_cast<size_t>(q)][1] = uk.bottomRows(dl);
            Eigen::MatrixXcd sv_vh = svd.singularValues().head(rk).asDiagonal() * svd.matrixV().adjoint().topRows(rk);
            tensors[static_cast<size_t>(q + 1)][0] = sv_vh * tensors[static_cast<size_t>(q + 1)][0];
            tensors[static_cast<size_t>(q + 1)][1] = sv_vh * tensors[static_cast<size_t>(q + 1)][1];
        }
        return tensors;
    }

    static void apply_2q_pauli_block_(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
        using cd = std::complex<double>;
        const int p0 = (pc >> 2) & 3;
        const int p1 = pc & 3;
        TwoSiteBlock mid;
        if (p1 == 0) {
            mid = in;
        } else if (p1 == 1) {
            mid[0] = in[1];
            mid[1] = in[0];
            mid[2] = in[3];
            mid[3] = in[2];
        } else if (p1 == 2) {
            mid[0] = in[0];
            mid[1] = -in[1];
            mid[2] = in[2];
            mid[3] = -in[3];
        } else {
            mid[0] = cd(0.0, -1.0) * in[1];
            mid[1] = cd(0.0, 1.0) * in[0];
            mid[2] = cd(0.0, -1.0) * in[3];
            mid[3] = cd(0.0, 1.0) * in[2];
        }
        if (p0 == 0) {
            out = std::move(mid);
        } else if (p0 == 1) {
            out[0] = std::move(mid[2]);
            out[1] = std::move(mid[3]);
            out[2] = std::move(mid[0]);
            out[3] = std::move(mid[1]);
        } else if (p0 == 2) {
            out[0] = std::move(mid[0]);
            out[1] = std::move(mid[1]);
            out[2] = -mid[2];
            out[3] = -mid[3];
        } else {
            out[0] = cd(0.0, -1.0) * mid[2];
            out[1] = cd(0.0, -1.0) * mid[3];
            out[2] = cd(0.0, 1.0) * mid[0];
            out[3] = cd(0.0, 1.0) * mid[1];
        }
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_left_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
        const SiteTensor& a_ten,
        int q
    ) {
        return camps_parallel::contract_left_step(tab, l_prev, a_ten, q);
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_right_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
        const SiteTensor& b_ten,
        int q
    ) {
        return camps_parallel::contract_right_step(tab, r_next, b_ten, q);
    }

    Eigen::VectorXd measure_table_mps_(
        BitPackedPauliSumCpp obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) const {
        if (obs.num_terms == 0) return Eigen::VectorXd();
        if (!clifford_gates.empty()) {
            obs.conjugate_gates_in_place(clifford_gates, true);
        }
        return camps_parallel::eval_pauli_expectations(obs, tensors);
    }

    void finalize_variance_(ImpurityIncumbentState& inc) const {
        auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_phys_);
        const double e_phys = inc.obs.energy;
        const double h_off_exp = e_phys - c_phys_;
        const double h2_off_exp =
            (h_off_sq.num_terms > 0) ? measure_table_mps_(h_off_sq, inc.clifford_gates, inc.tensors).sum() : 0.0;
        const double h2_exp = (c_phys_ * c_phys_) + (2.0 * c_phys_ * h_off_exp) + c0_sq + h2_off_exp;
        inc.obs.energy_variance = std::max(0.0, h2_exp - e_phys * e_phys);
    }

    void assemble_correlations_from_mps_(
        ImpurityObservablesCpp& obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) const {
        const Eigen::VectorXd u_exp = measure_table_mps_(corr_pauli_table_, clifford_gates, tensors);
        std::vector<double> rv = corr_rows_c0_;
        for (size_t ri = 0; ri < rv.size(); ++ri) {
            double acc = rv[ri];
            for (const auto& [uid, w] : corr_row_decomps_[ri]) {
                acc += w * u_exp(uid);
            }
            rv[ri] = acc;
        }
        auto z1_val = [&](int q) -> double {
            return rv[static_cast<size_t>(z1_rows_[static_cast<size_t>(q)])];
        };
        auto z2_val = [&](int q1, int q2) -> double {
            if (q1 == q2) return 1.0;
            const int a = std::min(q1, q2), b = std::max(q1, q2);
            return rv[static_cast<size_t>(z2_rows_.at({a, b}))];
        };

        const int L = n_sites_;
        Eigen::VectorXd n_up_sites = Eigen::VectorXd::Zero(L);
        Eigen::VectorXd n_dn_sites = Eigen::VectorXd::Zero(L);
        Eigen::VectorXd dbl_sites = Eigen::VectorXd::Zero(L);
        for (int i = 0; i < L; ++i) {
            const double zu = z1_val(2 * i);
            const double zd = z1_val(2 * i + 1);
            const double zuzd = z2_val(2 * i, 2 * i + 1);
            n_up_sites(i) = 0.5 * (1.0 - zu);
            n_dn_sites(i) = 0.5 * (1.0 - zd);
            dbl_sites(i) = 0.25 * (1.0 - zu - zd + zuzd);
        }
        Eigen::VectorXd local_s2 = 0.75 * (n_up_sites + n_dn_sites - 2.0 * dbl_sites);

        Eigen::MatrixXd zz_mat = Eigen::MatrixXd::Zero(L, L);
        Eigen::MatrixXd ss_mat = Eigen::MatrixXd::Zero(L, L);
        for (int i = 0; i < L; ++i) {
            zz_mat(i, i) = 0.25 * (n_up_sites(i) + n_dn_sites(i) - 2.0 * dbl_sites(i));
            ss_mat(i, i) = local_s2(i);
            for (int j = i + 1; j < L; ++j) {
                const double zz_ij = 0.0625 * (
                    z2_val(2 * i, 2 * j) - z2_val(2 * i, 2 * j + 1) -
                    z2_val(2 * i + 1, 2 * j) + z2_val(2 * i + 1, 2 * j + 1)
                );
                const double xy_ij = rv[static_cast<size_t>(xy_spin_rows_.at({i, j}))];
                zz_mat(i, j) = zz_mat(j, i) = zz_ij;
                ss_mat(i, j) = ss_mat(j, i) = zz_ij + xy_ij;
            }
        }

        obs.n_up_expectation = n_up_sites.sum();
        obs.n_down_expectation = n_dn_sites.sum();
        obs.n_elec_expectation = obs.n_up_expectation + obs.n_down_expectation;

        // Particle-number variance Var(N)
        double n2_exp = 0.25 * static_cast<double>(P_ * P_ + P_);
        for (int q1 = 0; q1 < P_; ++q1) {
            n2_exp -= 0.5 * static_cast<double>(P_) * z1_val(q1);
            for (int q2 = q1 + 1; q2 < P_; ++q2) {
                n2_exp += 0.5 * z2_val(q1, q2);
            }
        }
        obs.particle_number_variance = std::max(0.0, n2_exp - obs.n_elec_expectation * obs.n_elec_expectation);

        populate_spin_and_impurity_profiles_(obs, n_up_sites, n_dn_sites, dbl_sites, local_s2, zz_mat, ss_mat);

        double s_imp_est = 0.0;
        for (double p : {obs.prob_empty, obs.prob_up, obs.prob_down, obs.prob_double}) {
            if (p > 1e-16) s_imp_est -= p * std::log(p);
        }
        obs.impurity_entanglement_entropy = s_imp_est;
    }

    void run_single_trial_(
        int chi_max,
        int n_sweeps,
        int mode,
        int polish_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        const ImpurityIncumbentState* warm_start,
        ImpurityIncumbentState* out_inc,
        bool compute_variance,
        std::pair<int, int> imp_occ = {-1, -1}
    ) const {
        using cd = std::complex<double>;
        const bool allow_clifford_moves = (mode == 1 || mode == 2);
        const auto& coset_list =
            (mode == 1) ? get_cl2_u1_number_cosets_cpp() : get_cl2_parity_even_fermion_cosets_cpp();

        BitPackedPauliSumCpp h_eff = h_pen_;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) {
                h_eff.conjugate_gates_in_place(clifford_gates, true);
            }
        } else {
            std::mt19937_64 rng(seed);
            tensors = build_parity_graded_seed_mps_(chi_max, rng, imp_occ);
        }

        // Right-canonicalize MPS
        for (int q = P_ - 1; q > 0; --q) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(dl, 2 * dr);
            mat.leftCols(dr) = tensors[static_cast<size_t>(q)][0];
            mat.rightCols(dr) = tensors[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = static_cast<int>(svd.singularValues().size());
            Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
            tensors[static_cast<size_t>(q)][0] = vh.leftCols(dr);
            tensors[static_cast<size_t>(q)][1] = vh.rightCols(dr);
            Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
            tensors[static_cast<size_t>(q - 1)][0] = tensors[static_cast<size_t>(q - 1)][0] * us;
            tensors[static_cast<size_t>(q - 1)][1] = tensors[static_cast<size_t>(q - 1)][1] * us;
        }
        const double n0 = std::sqrt(tensors[0][0].squaredNorm() + tensors[0][1].squaredNorm());
        tensors[0][0] /= n0;
        tensors[0][1] /= n0;

        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(static_cast<size_t>(P_ + 1));
        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(static_cast<size_t>(P_ + 1));
        for (int k = 0; k <= P_; ++k) {
            left_masks[static_cast<size_t>(k)].fill(0ULL);
            right_masks[static_cast<size_t>(k)].fill(0ULL);
            for (int q = 0; q < k; ++q) left_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
            for (int q = k; q < P_; ++q) right_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
        }

        const int m_terms = h_eff.num_terms;
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_envs(static_cast<size_t>(P_ + 1));
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_envs(static_cast<size_t>(P_ + 1));
        l_envs[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, true));
        r_envs[static_cast<size_t>(P_)].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, true));
        for (int q = P_ - 1; q >= 1; --q) {
            r_envs[static_cast<size_t>(q)] = contract_right_step_(
                h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q
            );
        }

        const int total_sweeps = std::max(1, n_sweeps);
        const int n_polish = allow_clifford_moves ? std::min(std::max(0, polish_sweeps), total_sweeps - 1) : 0;
        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        std::vector<double> sweep_e_hist;
        double cur_pen_off = 0.0;
        double prev_pen_off = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_and_update_bond = [&](int k, bool moving_right, bool allow_cl2) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
            const int vec_dim = 4 * dl * dr;
            const int blk_sz = dl * dr;

            std::array<double, 16> pure_weights{};
            bool has_pure = false;
            std::vector<std::pair<int, Eigen::MatrixXcd>> left_collapsed, right_collapsed;
            struct GenTerm {
                double w;
                const cd* L_ptr;
                const cd* R_ptr;
            };
            std::array<std::vector<GenTerm>, 16> gen_groups;
            std::array<Eigen::MatrixXcd, 16> l_sum_acc, r_sum_acc;
            std::array<bool, 16> has_l_acc{}, has_r_acc{};

            const auto& lm = left_masks[static_cast<size_t>(k)];
            const auto& rm = right_masks[static_cast<size_t>(k + 2)];
            const auto& l_slab = *l_envs[static_cast<size_t>(k)];
            const auto& r_slab = *r_envs[static_cast<size_t>(k + 2)];

            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                bool l_id = true, r_id = true;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & lm[w])
                        l_id = false;
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & rm[w])
                        r_id = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (l_id && r_id) {
                    pure_weights[static_cast<size_t>(pc)] += sw;
                    has_pure = true;
                } else if (l_id && !r_id) {
                    if (!has_r_acc[static_cast<size_t>(pc)]) {
                        r_sum_acc[static_cast<size_t>(pc)] = sw * r_slab.mat(r);
                        has_r_acc[static_cast<size_t>(pc)] = true;
                    } else {
                        r_sum_acc[static_cast<size_t>(pc)].noalias() += sw * r_slab.mat(r);
                    }
                } else if (!l_id && r_id) {
                    if (!has_l_acc[static_cast<size_t>(pc)]) {
                        l_sum_acc[static_cast<size_t>(pc)] = sw * l_slab.mat(r);
                        has_l_acc[static_cast<size_t>(pc)] = true;
                    } else {
                        l_sum_acc[static_cast<size_t>(pc)].noalias() += sw * l_slab.mat(r);
                    }
                } else {
                    gen_groups[static_cast<size_t>(pc)].push_back({sw, l_slab.mat(r).data(), r_slab.mat(r).data()});
                }
            }
            std::vector<camps_parallel::FlatGenTerm> flat_gen;
            std::array<bool, 16> has_gen_pc{};
            for (int pc = 0; pc < 16; ++pc) {
                if (has_l_acc[static_cast<size_t>(pc)])
                    left_collapsed.emplace_back(pc, std::move(l_sum_acc[static_cast<size_t>(pc)]));
                if (has_r_acc[static_cast<size_t>(pc)])
                    right_collapsed.emplace_back(pc, std::move(r_sum_acc[static_cast<size_t>(pc)]));
                if (!gen_groups[static_cast<size_t>(pc)].empty()) {
                    has_gen_pc[static_cast<size_t>(pc)] = true;
                    for (const auto& gt : gen_groups[static_cast<size_t>(pc)]) {
                        flat_gen.push_back({pc, gt.w, gt.L_ptr, gt.R_ptr});
                    }
                }
            }

            TwoSiteBlock p_th;
            std::array<TwoSiteBlock, 16> p_th_by_pc;
            auto apply_matvec = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock th_in, th_out;
                for (int s = 0; s < 4; ++s) {
                    th_in[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                    th_out[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
                }
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_weights[static_cast<size_t>(pc)] == 0.0) continue;
                        apply_2q_pauli_block_(th_in, pc, p_th);
                        for (int s = 0; s < 4; ++s)
                            th_out[static_cast<size_t>(s)].noalias() +=
                                pure_weights[static_cast<size_t>(pc)] * p_th[static_cast<size_t>(s)];
                    }
                }
                for (const auto& [pc, r_sum] : right_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s)
                        th_out[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * r_sum;
                }
                for (const auto& [pc, l_sum] : left_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s)
                        th_out[static_cast<size_t>(s)].noalias() += l_sum * p_th[static_cast<size_t>(s)];
                }
                if (!flat_gen.empty()) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (has_gen_pc[static_cast<size_t>(pc)]) {
                            apply_2q_pauli_block_(th_in, pc, p_th_by_pc[static_cast<size_t>(pc)]);
                        }
                    }
                    camps_parallel::accumulate_gen_terms_parallel(flat_gen, p_th_by_pc, dl, dr, th_out);
                }
                vout.resize(vec_dim);
                for (int s = 0; s < 4; ++s) {
                    std::copy_n(th_out[static_cast<size_t>(s)].data(), blk_sz, vout.data() + s * blk_sz);
                }
            };

            Eigen::VectorXcd v0(vec_dim);
            for (int s = 0; s < 4; ++s) {
                Eigen::MatrixXcd blk =
                    tensors[static_cast<size_t>(k)][(s >> 1) & 1] * tensors[static_cast<size_t>(k + 1)][s & 1];
                std::copy_n(blk.data(), blk_sz, v0.data() + s * blk_sz);
            }
            if (v0.norm() < 1e-14) v0.setOnes();
            v0.normalize();

            Eigen::VectorXcd v_opt(vec_dim);
            if (vec_dim <= 16) {
                Eigen::MatrixXcd hl(vec_dim, vec_dim);
                Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(vec_dim), hc(vec_dim);
                for (int c = 0; c < vec_dim; ++c) {
                    ec(c) = 1.0;
                    apply_matvec(ec, hc);
                    hl.col(c) = hc;
                    ec(c) = 0.0;
                }
                hl = 0.5 * (hl + hl.adjoint().eval());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hl);
                cur_pen_off = es.eigenvalues()(0);
                v_opt = es.eigenvectors().col(0);
            } else {
                const int m_st = std::min(lanczos_iter, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_matvec(V.col(j), w);
                    if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[static_cast<size_t>(j)] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) {
                        Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                        w.noalias() -= V.leftCols(j + 1) * ov;
                    }
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[static_cast<size_t>(r)];
                        for (int r = 0; r < j; ++r) {
                            tm(r, r + 1) = be[static_cast<size_t>(r)];
                            tm(r + 1, r) = be[static_cast<size_t>(r)];
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                        const double ce = ts.eigenvalues()(0);
                        const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                        if (bj < 1e-13 || (res < 1e-11 && std::abs(ce - pe) < 1e-11) || j == m_st - 1) {
                            cur_pen_off = ce;
                            Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                            v_opt.setZero();
                            for (int r = 0; r <= j; ++r) v_opt.noalias() += c0(r) * V.col(r);
                            v_opt.normalize();
                            break;
                        }
                        pe = ce;
                    }
                    if (j + 1 < m_st) {
                        be[static_cast<size_t>(j)] = bj;
                        V.col(j + 1) = w / bj;
                    }
                }
            }

            TwoSiteBlock th_opt;
            for (int s = 0; s < 4; ++s) {
                th_opt[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + s * blk_sz, dl, dr);
            }

            if (allow_cl2) {
                TwoSiteBlock best_blk;
                const int best_c = camps_parallel::select_best_coset(th_opt, coset_list, chi_max, best_blk);
                if (best_c != 0) {
                    th_opt = std::move(best_blk);
                    const int q_map[2] = {k, k + 1};
                    std::vector<CliffordGateOp> remapped;
                    remapped.reserve(coset_list[static_cast<size_t>(best_c)].gates.size());
                    for (const auto& g : coset_list[static_cast<size_t>(best_c)].gates) {
                        remapped.push_back({g.op, q_map[g.q0], (g.q1 >= 0) ? q_map[g.q1] : -1});
                    }
                    h_eff.conjugate_gates_in_place(remapped, true);
                    clifford_gates.insert(clifford_gates.end(), remapped.begin(), remapped.end());
                    ++disentangle_moves;
                }
            }

            Eigen::MatrixXcd mat_svd(2 * dl, 2 * dr);
            mat_svd.topLeftCorner(dl, dr) = th_opt[0];
            mat_svd.topRightCorner(dl, dr) = th_opt[1];
            mat_svd.bottomLeftCorner(dl, dr) = th_opt[2];
            mat_svd.bottomRightCorner(dl, dr) = th_opt[3];

            Eigen::BDCSVD<Eigen::MatrixXcd> svd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd sv = svd.singularValues();
            if (sv.norm() > 0.0) sv /= sv.norm();

            double s_vn = 0.0;
            int keep = 0;
            for (int i = 0; i < sv.size(); ++i) {
                const double p = sv(i) * sv(i);
                if (p > 1e-15) s_vn -= p * std::log(p);
                if (sv(i) > 1e-12) ++keep;
            }
            keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));
            bond_entropies(k) = s_vn;

            Eigen::VectorXd sk = sv.head(keep);
            sk /= sk.norm();
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(keep);
            Eigen::MatrixXcd vhk = svd.matrixV().adjoint().topRows(keep);

            if (moving_right) {
                tensors[static_cast<size_t>(k)][0] = uk.topRows(dl);
                tensors[static_cast<size_t>(k)][1] = uk.bottomRows(dl);
                Eigen::MatrixXcd sv_vh = sk.asDiagonal() * vhk;
                tensors[static_cast<size_t>(k + 1)][0] = sv_vh.leftCols(dr);
                tensors[static_cast<size_t>(k + 1)][1] = sv_vh.rightCols(dr);
                l_envs[static_cast<size_t>(k + 1)] =
                    contract_left_step_(h_eff, l_envs[static_cast<size_t>(k)], tensors[static_cast<size_t>(k)], k);
            } else {
                Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
                tensors[static_cast<size_t>(k)][0] = u_sv.topRows(dl);
                tensors[static_cast<size_t>(k)][1] = u_sv.bottomRows(dl);
                tensors[static_cast<size_t>(k + 1)][0] = vhk.leftCols(dr);
                tensors[static_cast<size_t>(k + 1)][1] = vhk.rightCols(dr);
                r_envs[static_cast<size_t>(k + 1)] = contract_right_step_(
                    h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1
                );
            }
        };

        for (int sw = 0; sw < total_sweeps; ++sw) {
            const bool allow_cl2 = allow_clifford_moves && (sw < total_sweeps - n_polish);
            for (int k = 0; k < P_ - 1; ++k) solve_and_update_bond(k, true, allow_cl2);
            for (int k = P_ - 2; k >= 0; --k) solve_and_update_bond(k, false, allow_cl2);
            sweep_e_hist.push_back(c_pen_ + cur_pen_off);
            if (sw >= 2 && !allow_cl2 && std::abs(cur_pen_off - prev_pen_off) < tol) break;
            prev_pen_off = cur_pen_off;
        }

        const double pen_e = c_pen_ + measure_table_mps_(h_eff, {}, tensors).sum();
        const double phys_e =
            c_phys_ + ((h_phys_.num_terms > 0) ? measure_table_mps_(h_phys_, clifford_gates, tensors).sum() : 0.0);

        BitPackedPauliSumCpp par_tab(P_);
        std::vector<std::pair<int, int>> par_ops(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) par_ops[static_cast<size_t>(q)] = {q, 2};
        par_tab.add_term(1.0, par_ops);
        const double f_par = measure_table_mps_(par_tab, clifford_gates, tensors)(0);

        ImpurityObservablesCpp obs;
        obs.energy = phys_e;
        obs.energy_per_site = phys_e / static_cast<double>(n_sites_);
        obs.energy_per_spin = phys_e / static_cast<double>(P_);
        obs.sweep_energies = Eigen::Map<const Eigen::VectorXd>(sweep_e_hist.data(), sweep_e_hist.size());
        obs.bond_entropies = bond_entropies;
        const int hb_siam = std::clamp(2 * (n_sites_ / 2) - 1, 0, static_cast<int>(bond_entropies.size()) - 1);
        obs.half_cut_entropy = bond_entropies(hb_siam);
        obs.max_entropy = bond_entropies.maxCoeff();
        obs.fermion_parity = f_par;
        obs.fermion_parity_error = std::abs(f_par - static_cast<double>(target_fermion_parity()));
        obs.sector_dimension = sector_dim_;
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        obs.clifford_coset_space =
            (mode == 2) ? "12_coset_z2f_parity_even" : ((mode == 1) ? "4_coset_u1_number_conserving" : "none_standard_jw_mps");
        obs.hybridization_gamma0 = hybridization_gamma0();
        obs.eps_f = eps_f_;

        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) {
            max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        }
        obs.max_bond_dim_used = max_bd;

        assemble_correlations_from_mps_(obs, clifford_gates, tensors);

        obs.penalized_energy = pen_e;
        out_inc->energy = pen_e;
        out_inc->penalized_energy = pen_e;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);

        if (compute_variance) {
            finalize_variance_(*out_inc);
        }
    }
};

}  // namespace equipoise
