// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// jkgamma_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for the Magnetic-Field
// Extended Kitaev Honeycomb Model (J-K-Gamma-J3 + mu_B B . g . S, S^alpha = sigma^alpha / 2).
#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "camps_eigen.hpp"

namespace equipoise {

// Exact 64-bit word-parallel mod-4 Pauli multiplication phase sum G = sum_q g(c1_q, c2_q)
// where sigma^{c1} sigma^{c2} = i^G sigma^{c1 ^ c2}:
//   - Two Hermitian Pauli strings commute iff (G & 1) == 0.
//   - When commuting, their product carries sign -1 iff (G & 3) == 2, else +1.
inline int pauli_commute_phase_mod4(
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& x1,
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& z1,
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& x2,
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& z2
) noexcept {
    int g_total = 0;
    for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
        const uint64_t a = x1[w], b = z1[w], c = x2[w], d = z2[w];
        const uint64_t pos_mask = (a & ~b & c & d) | (a & b & ~c & d) | (~a & b & c & ~d);
        const uint64_t neg_mask = (a & b & c & ~d) | (~a & b & c & d) | (a & ~b & ~c & d);
        g_total += std::popcount(pos_mask) - std::popcount(neg_mask);
    }
    return ((g_total % 4) + 4) % 4;
}

using PauliWordKey = std::pair<
    std::array<uint64_t, BitPackedPauliSumCpp::kWords>,
    std::array<uint64_t, BitPackedPauliSumCpp::kWords>
>;

inline BitPackedPauliSumCpp deduplicate_bitpacked_pauli_sum(const BitPackedPauliSumCpp& raw, double tol = 1e-15) {
    std::map<PauliWordKey, double> accum;
    for (int m = 0; m < raw.num_terms; ++m) {
        const double sw = raw.signed_weight(m);
        if (std::abs(sw) <= tol) continue;
        accum[{raw.x_words[m], raw.z_words[m]}] += sw;
    }
    BitPackedPauliSumCpp out(raw.num_qubits);
    for (const auto& [key, val] : accum) {
        if (std::abs(val) <= tol) continue;
        out.x_words.push_back(key.first);
        out.z_words.push_back(key.second);
        out.signs.push_back(val < 0.0 ? 1 : 0);
        out.weights.push_back(std::abs(val));
        ++out.num_terms;
    }
    return out;
}

inline std::pair<double, BitPackedPauliSumCpp> build_bitpacked_pauli_squared(
    const BitPackedPauliSumCpp& h_tab, double tol = 1e-15
) {
    double const_shift = 0.0;
    std::map<PauliWordKey, double> accum;
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords> zero_w{};

    for (int i = 0; i < h_tab.num_terms; ++i) {
        const double ci = h_tab.signed_weight(i);
        if (std::abs(ci) <= tol) continue;
        const_shift += ci * ci;

        for (int j = i + 1; j < h_tab.num_terms; ++j) {
            const double cj = h_tab.signed_weight(j);
            if (std::abs(cj) <= tol) continue;
            const int g4 = pauli_commute_phase_mod4(
                h_tab.x_words[i], h_tab.z_words[i], h_tab.x_words[j], h_tab.z_words[j]
            );
            if (g4 & 1) continue;  // Anti-commuting pair {P_i, P_j} = 0 cancels identically!
            const double sgn = (g4 == 2) ? -1.0 : 1.0;
            const double val = 2.0 * ci * cj * sgn;
            std::array<uint64_t, BitPackedPauliSumCpp::kWords> xw{}, zw{};
            for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                xw[w] = h_tab.x_words[i][w] ^ h_tab.x_words[j][w];
                zw[w] = h_tab.z_words[i][w] ^ h_tab.z_words[j][w];
            }
            if (xw == zero_w && zw == zero_w) {
                const_shift += val;
            } else {
                accum[{xw, zw}] += val;
            }
        }
    }

    BitPackedPauliSumCpp out(h_tab.num_qubits);
    for (const auto& [key, val] : accum) {
        if (std::abs(val) <= tol) continue;
        out.x_words.push_back(key.first);
        out.z_words.push_back(key.second);
        out.signs.push_back(val < 0.0 ? 1 : 0);
        out.weights.push_back(std::abs(val));
        ++out.num_terms;
    }
    return {const_shift, std::move(out)};
}

struct JKGammaObservablesCpp {
    double energy = 0.0;
    double energy_per_spin = 0.0;
    double first_excited_energy = std::numeric_limits<double>::quiet_NaN();
    double gap = std::numeric_limits<double>::quiet_NaN();
    double excited_overlap = std::numeric_limits<double>::quiet_NaN();
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double magic_m2 = std::numeric_limits<double>::quiet_NaN();

    Eigen::MatrixXd local_spins;       // (P, 3) <S_i^alpha>
    Eigen::Vector3d magnetization = Eigen::Vector3d::Zero();
    double mag_parallel = 0.0;
    double mag_c_star = 0.0;

    Eigen::MatrixXd spin_corr;         // (P, P) <S_i . S_j>
    Eigen::MatrixXd spin_corr_conn;    // (P, P) <S_i . S_j> - <S_i>.<S_j>
    double s_neel = 0.0;
    double s_neel_conn = 0.0;
    double m_neel = 0.0;
    double m_neel_bragg = 0.0;
    Eigen::Vector3d s_zigzag_xyz = Eigen::Vector3d::Zero();
    Eigen::Vector3d s_zigzag_conn_xyz = Eigen::Vector3d::Zero();
    double s_zigzag_max = 0.0;
    double s_zigzag_conn_max = 0.0;
    double m_zigzag = 0.0;
    double m_zigzag_bragg = 0.0;
    Eigen::Vector3d s_stripy_xyz = Eigen::Vector3d::Zero();
    Eigen::Vector3d s_stripy_conn_xyz = Eigen::Vector3d::Zero();
    double s_stripy_max = 0.0;
    double s_stripy_conn_max = 0.0;
    double m_stripy = 0.0;
    double m_stripy_bragg = 0.0;
    double s_fm = 0.0;
    double s_fm_conn = 0.0;
    double m_fm = 0.0;
    double m_fm_conn = 0.0;
    double m_fm_bragg = 0.0;

    Eigen::VectorXd plaquette_fluxes;  // (N_p) <W_p>
    double mean_flux = 1.0;
    Eigen::MatrixXd flux_corr;         // (N_p, N_p) <W_p W_{p'}>
    Eigen::MatrixXd flux_corr_conn;    // (N_p, N_p) <W_p W_{p'}> - <W_p><W_{p'}>
    double nn_flux_corr = 1.0;
    double nn_flux_corr_conn = 0.0;

    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd bond_entropies;    // (P - 1)
    double half_cut_entropy = 0.0;
    double max_entropy = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;
    double elapsed_s = 0.0;
};

struct JKHGridEdResultCpp {
    Eigen::VectorXd energy_per_spin;
    Eigen::VectorXd gap;
    Eigen::VectorXd mean_flux;
    Eigen::VectorXd nn_flux_corr;
    Eigen::VectorXd mag_parallel;
    Eigen::VectorXd mag_c_star;
    Eigen::VectorXd m_neel;
    Eigen::VectorXd m_zigzag;
    Eigen::VectorXd m_stripy;
    Eigen::VectorXd m_fm;
    Eigen::VectorXd m_fm_conn;
    Eigen::VectorXd m_neel_bragg;
    Eigen::VectorXd m_zigzag_bragg;
    Eigen::VectorXd m_stripy_bragg;
    Eigen::VectorXd m_fm_bragg;
    Eigen::VectorXd s_neel_conn;
    Eigen::VectorXd s_zigzag_conn_max;
    Eigen::VectorXd s_stripy_conn_max;
    Eigen::VectorXd s_fm_conn;
    Eigen::VectorXd half_cut_entropy;
    double wall_time_s = 0.0;
};

class JKGammaJ3CampsCpp : public KamePooledObject {
public:
    JKGammaJ3CampsCpp(
        int l1,
        int l2,
        double J,
        double K,
        double Gamma,
        double J3,
        const Eigen::Vector3d& B_field,
        const Eigen::Matrix3d& g_tensor,
        double mu_b = 1.0,
        bool periodic_x = false,
        bool periodic_y = true
    )
        : l1_(l1),
          l2_(l2),
          P_(2 * l1 * l2),
          J_(J),
          K_(K),
          Gamma_(Gamma),
          J3_(J3),
          B_field_(B_field),
          g_tensor_(g_tensor),
          mu_b_(mu_b),
          periodic_x_(periodic_x),
          periodic_y_(periodic_y),
          h_table_(2 * l1 * l2),
          plaq_table_(2 * l1 * l2),
          plaq_pair_table_(2 * l1 * l2),
          s1_table_(2 * l1 * l2),
          s2_table_(2 * l1 * l2) {
        if (l1 < 2 || l2 < 2 || P_ > 256) {
            throw std::invalid_argument("Require l1, l2 >= 2 with P = 2*l1*l2 <= 256");
        }

        h_eff_vec_ = mu_b_ * (g_tensor_.transpose() * B_field_);

        // 1. Build NN bonds (a, b, pauli: 1=X, 3=Y, 2=Z)
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                const int a = site_index(r1, r2, 0);
                if (periodic_x_ || (r1 + 1 < l1_)) {
                    nn_bonds_.push_back({a, site_index(r1 + 1, r2, 1), 1});
                }
                if (periodic_y_ || (r2 + 1 < l2_)) {
                    nn_bonds_.push_back({a, site_index(r1, r2 + 1, 1), 3});
                }
                nn_bonds_.push_back({a, site_index(r1, r2, 1), 2});
            }
        }

        // 2. Build 3rd-NN J3 bonds across hexagon diameters: (+1,+1), (-1,+1), (+1,-1)
        const std::array<std::pair<int, int>, 3> j3_shifts = {{{1, 1}, {-1, 1}, {1, -1}}};
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                const int a = site_index(r1, r2, 0);
                for (const auto& [dr1, dr2] : j3_shifts) {
                    const int nr1 = r1 + dr1;
                    const int nr2 = r2 + dr2;
                    if (!periodic_x_ && (nr1 < 0 || nr1 >= l1_)) continue;
                    if (!periodic_y_ && (nr2 < 0 || nr2 >= l2_)) continue;
                    j3_bonds_.push_back({a, site_index(nr1, nr2, 1)});
                }
            }
        }

        // Unique 2D bond pairs for non-local Pauli-Markov SRE jumps
        for (const auto& nb : nn_bonds_) {
            all_bond_pairs_.push_back({std::min(nb.a, nb.b), std::max(nb.a, nb.b)});
        }
        for (const auto& jb : j3_bonds_) {
            all_bond_pairs_.push_back({std::min(jb.first, jb.second), std::max(jb.first, jb.second)});
        }
        std::sort(all_bond_pairs_.begin(), all_bond_pairs_.end());
        all_bond_pairs_.erase(std::unique(all_bond_pairs_.begin(), all_bond_pairs_.end()), all_bond_pairs_.end());

        // 3. Build raw Hamiltonian Pauli terms (S^alpha = sigma^alpha / 2 => factor 1/4 on 2-spin, 1/2 on Zeeman)
        BitPackedPauliSumCpp h_raw(P_);
        auto other_two = [](int gamma) -> std::pair<int, int> {
            if (gamma == 1) return {3, 2};  // X -> (Y, Z)
            if (gamma == 3) return {2, 1};  // Y -> (Z, X)
            return {1, 3};                  // Z -> (X, Y)
        };
        for (const auto& bnd : nn_bonds_) {
            const auto [alpha, beta] = other_two(bnd.pauli);
            if (J_ + K_ != 0.0) {
                h_raw.add_term(0.25 * (J_ + K_), {{bnd.a, bnd.pauli}, {bnd.b, bnd.pauli}});
            }
            if (J_ != 0.0) {
                h_raw.add_term(0.25 * J_, {{bnd.a, alpha}, {bnd.b, alpha}});
                h_raw.add_term(0.25 * J_, {{bnd.a, beta}, {bnd.b, beta}});
            }
            if (Gamma_ != 0.0) {
                h_raw.add_term(0.25 * Gamma_, {{bnd.a, alpha}, {bnd.b, beta}});
                h_raw.add_term(0.25 * Gamma_, {{bnd.a, beta}, {bnd.b, alpha}});
            }
        }
        if (J3_ != 0.0) {
            for (const auto& [a, b] : j3_bonds_) {
                for (int code : {1, 3, 2}) {
                    h_raw.add_term(0.25 * J3_, {{a, code}, {b, code}});
                }
            }
        }
        for (int q = 0; q < P_; ++q) {
            if (h_eff_vec_(0) != 0.0) h_raw.add_term(-0.5 * h_eff_vec_(0), {{q, 1}});
            if (h_eff_vec_(1) != 0.0) h_raw.add_term(-0.5 * h_eff_vec_(1), {{q, 3}});
            if (h_eff_vec_(2) != 0.0) h_raw.add_term(-0.5 * h_eff_vec_(2), {{q, 2}});
        }
        h_table_ = deduplicate_bitpacked_pauli_sum(h_raw);

        // 4. Plaquette operators W_p and plaquette pairs W_p W_{p'}
        const int r1_max = periodic_x_ ? l1_ : (l1_ - 1);
        const int r2_max = periodic_y_ ? l2_ : (l2_ - 1);
        std::map<std::pair<int, int>, int> coord_to_p;
        for (int r1 = 0; r1 < r1_max; ++r1) {
            for (int r2 = 0; r2 < r2_max; ++r2) {
                const int pid = static_cast<int>(plaq_coords_.size());
                plaq_coords_.push_back({r1, r2});
                coord_to_p[{r1, r2}] = pid;
                plaq_table_.add_term(
                    1.0,
                    {
                        {site_index(r1, r2, 0), 2},
                        {site_index(r1 + 1, r2, 1), 3},
                        {site_index(r1 + 1, r2, 0), 1},
                        {site_index(r1 + 1, r2 + 1, 1), 2},
                        {site_index(r1, r2 + 1, 0), 3},
                        {site_index(r1, r2 + 1, 1), 1},
                    }
                );
            }
        }
        const int n_p = plaq_table_.num_terms;
        for (int p1 = 0; p1 < n_p; ++p1) {
            for (int p2 = p1 + 1; p2 < n_p; ++p2) {
                const int g4 = pauli_commute_phase_mod4(
                    plaq_table_.x_words[p1], plaq_table_.z_words[p1],
                    plaq_table_.x_words[p2], plaq_table_.z_words[p2]
                );
                std::array<uint64_t, BitPackedPauliSumCpp::kWords> xw{}, zw{};
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    xw[w] = plaq_table_.x_words[p1][w] ^ plaq_table_.x_words[p2][w];
                    zw[w] = plaq_table_.z_words[p1][w] ^ plaq_table_.z_words[p2][w];
                }
                const uint8_t sgn = static_cast<uint8_t>(
                    plaq_table_.signs[p1] ^ plaq_table_.signs[p2] ^ ((g4 == 2) ? 1U : 0U)
                );
                plaq_pairs_.push_back({p1, p2});
                plaq_pair_table_.x_words.push_back(xw);
                plaq_pair_table_.z_words.push_back(zw);
                plaq_pair_table_.signs.push_back(sgn);
                plaq_pair_table_.weights.push_back(1.0);
                ++plaq_pair_table_.num_terms;
            }
        }
        const std::array<std::pair<int, int>, 3> p_nbs = {{{1, 0}, {0, 1}, {1, -1}}};
        for (int pid = 0; pid < n_p; ++pid) {
            const auto [r1, r2] = plaq_coords_[pid];
            for (const auto& [dr1, dr2] : p_nbs) {
                const int nr1 = periodic_x_ ? (((r1 + dr1) % l1_ + l1_) % l1_) : (r1 + dr1);
                const int nr2 = periodic_y_ ? (((r2 + dr2) % l2_ + l2_) % l2_) : (r2 + dr2);
                auto it = coord_to_p.find({nr1, nr2});
                if (it != coord_to_p.end() && it->second != pid) {
                    nn_plaq_edges_.push_back({pid, it->second});
                }
            }
        }

        // 5. Spin observable tables (3*P single-spin + 3*P*(P-1)/2 two-spin)
        const int codes_xyz[3] = {1, 3, 2};
        for (int q = 0; q < P_; ++q) {
            for (int ax = 0; ax < 3; ++ax) {
                s1_table_.add_term(0.5, {{q, codes_xyz[ax]}});
            }
        }
        for (int i = 0; i < P_; ++i) {
            for (int j = i + 1; j < P_; ++j) {
                ij_pairs_.push_back({i, j});
                for (int ax = 0; ax < 3; ++ax) {
                    s2_table_.add_term(0.25, {{i, codes_xyz[ax]}, {j, codes_xyz[ax]}});
                }
            }
        }

        // 6. Real-space coordinates and Néel / 3-domain zigzag / 3-domain stripy pattern vectors
        positions_.resize(P_, 2);
        sign_neel_.resize(P_);
        sign_zigzag_.resize(3, P_);
        sign_stripy_.resize(3, P_);
        const Eigen::Vector2d a1(-0.5 * std::sqrt(3.0), -1.5);
        const Eigen::Vector2d a2(0.5 * std::sqrt(3.0), -1.5);
        const Eigen::Vector2d dz(0.0, 1.0);
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                const Eigen::Vector2d cell = static_cast<double>(r1) * a1 + static_cast<double>(r2) * a2;
                for (int s = 0; s < 2; ++s) {
                    const int q = site_index(r1, r2, s);
                    const Eigen::Vector2d pos = (s == 1) ? Eigen::Vector2d(cell + dz) : cell;
                    positions_.row(q) = pos.transpose();
                    const double sn = (s == 0) ? 1.0 : -1.0;
                    sign_neel_(q) = sn;
                    sign_zigzag_(0, q) = (r1 & 1) ? -1.0 : 1.0;
                    sign_zigzag_(1, q) = (r2 & 1) ? -1.0 : 1.0;
                    sign_zigzag_(2, q) = ((r1 + r2 + s) & 1) ? -1.0 : 1.0;
                    sign_stripy_(0, q) = sn * sign_zigzag_(0, q);
                    sign_stripy_(1, q) = sn * sign_zigzag_(1, q);
                    sign_stripy_(2, q) = sn * sign_zigzag_(2, q);
                }
            }
        }
    }

    int P() const noexcept { return P_; }

    int site_index(int r1, int r2, int sub) const noexcept {
        const int x = ((r1 % l1_) + l1_) % l1_;
        const int y = ((r2 % l2_) + l2_) % l2_;
        return 2 * (x * l2_ + y) + sub;
    }

    double zero_field_majorana_ground_energy() const {
        if (std::abs(J_) > 1e-15 || std::abs(Gamma_) > 1e-15 || std::abs(J3_) > 1e-15 || B_field_.norm() > 1e-15) {
            throw std::invalid_argument("Exact free-Majorana energy requires J = Gamma = J3 = B = 0");
        }
        const std::vector<int> tx = periodic_x_ ? std::vector<int>{1, -1} : std::vector<int>{1};
        const std::vector<int> ty = periodic_y_ ? std::vector<int>{1, -1} : std::vector<int>{1};
        const double j_pauli = -0.25 * K_;
        double best_e = std::numeric_limits<double>::infinity();
        for (int wx : tx) {
            for (int wy : ty) {
                for (double base_u : {1.0, -1.0}) {
                    Eigen::MatrixXcd h_maj = Eigen::MatrixXcd::Zero(P_, P_);
                    for (const auto& bnd : nn_bonds_) {
                        const int r1_a = (bnd.a / 2) / l2_;
                        const int r2_a = (bnd.a / 2) % l2_;
                        double ue = base_u;
                        if (periodic_x_ && bnd.pauli == 1 && r1_a == l1_ - 1) ue *= static_cast<double>(wx);
                        if (periodic_y_ && bnd.pauli == 3 && r2_a == l2_ - 1) ue *= static_cast<double>(wy);
                        const double v = j_pauli * ue;
                        h_maj(bnd.a, bnd.b) += std::complex<double>(0.0, v);
                        h_maj(bnd.b, bnd.a) -= std::complex<double>(0.0, v);
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(h_maj, Eigen::EigenvaluesOnly);
                    best_e = std::min(best_e, -eig.eigenvalues().tail(P_ / 2).sum());
                }
            }
        }
        return best_e;
    }

    JKGammaObservablesCpp exact_lanczos_ed(
        bool compute_gap = true,
        int max_iter = 220,
        double tol = 1e-12,
        uint64_t seed = 42ULL,
        bool only_half_cut = false
    ) const {
        if (P_ > 18) {
            throw std::invalid_argument("exact_lanczos_ed requires P <= 18");
        }
        const auto t_start = std::chrono::steady_clock::now();
        using cd = std::complex<double>;
        const int dim = 1 << P_;
        const auto terms = compile_fast_terms_(h_table_);

        auto apply_h = [&](const Eigen::VectorXcd& v, Eigen::VectorXcd& out) {
            out.setZero(dim);
            const cd* vp = v.data();
            cd* op = out.data();
            for (const auto& t : terms) {
                for (int idx = 0; idx < dim; ++idx) {
                    const int par = std::popcount(static_cast<uint32_t>(idx) & t.z_mask) & 1;
                    const cd c = par ? -t.coeff : t.coeff;
                    op[idx] += c * vp[idx ^ t.x_mask];
                }
            }
        };

        double e0 = 0.0;
        double e1 = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXcd psi0(dim);

        if (P_ <= 10) {
            Eigen::MatrixXcd hd = Eigen::MatrixXcd::Zero(dim, dim);
            Eigen::VectorXcd e_col = Eigen::VectorXcd::Zero(dim);
            Eigen::VectorXcd h_col(dim);
            for (int c = 0; c < dim; ++c) {
                e_col(c) = 1.0;
                apply_h(e_col, h_col);
                hd.col(c) = h_col;
                e_col(c) = 0.0;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hd);
            e0 = es.eigenvalues()(0);
            e1 = es.eigenvalues()(1);
            psi0 = es.eigenvectors().col(0);
        } else {
            std::tie(e0, psi0) = lanczos_deflated_state_(apply_h, dim, nullptr, max_iter, tol, seed);
            if (compute_gap) {
                Eigen::VectorXcd psi1;
                std::tie(e1, psi1) = lanczos_deflated_state_(apply_h, dim, &psi0, max_iter, tol, seed + 1009ULL);
                psi1.noalias() -= psi0 * psi0.dot(psi1);
                const double n1 = psi1.norm();
                if (n1 > 1e-13) {
                    psi1 /= n1;
                    Eigen::VectorXcd h0(dim), h1(dim);
                    apply_h(psi0, h0);
                    apply_h(psi1, h1);
                    Eigen::Matrix2cd h2;
                    h2(0, 0) = cd(std::real(psi0.dot(h0)), 0.0);
                    h2(1, 1) = cd(std::real(psi1.dot(h1)), 0.0);
                    const cd h01 = psi0.dot(h1);
                    h2(0, 1) = h01;
                    h2(1, 0) = std::conj(h01);
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es2(h2);
                    e0 = es2.eigenvalues()(0);
                    e1 = es2.eigenvalues()(1);
                    Eigen::VectorXcd psi_rot = es2.eigenvectors()(0, 0) * psi0 + es2.eigenvectors()(1, 0) * psi1;
                    psi0 = psi_rot.normalized();
                }
            }
        }

        Eigen::VectorXcd h_psi(dim);
        apply_h(psi0, h_psi);
        const double variance = std::max(0.0, h_psi.squaredNorm() - e0 * e0);

        auto eval_tab_sv = [&](const BitPackedPauliSumCpp& tab) -> Eigen::VectorXd {
            Eigen::VectorXd out(tab.num_terms);
            static const std::array<cd, 4> neg_i_pow = {cd(1, 0), cd(0, -1), cd(-1, 0), cd(0, 1)};
            const cd* p = psi0.data();
            for (int r = 0; r < tab.num_terms; ++r) {
                uint32_t xm = 0, zm = 0;
                int ny = 0;
                for (int q = 0; q < P_; ++q) {
                    const int pc = tab.pauli_at(r, q);
                    if (pc == 0) continue;
                    const uint32_t bit = uint32_t{1} << (P_ - 1 - q);
                    if (pc & 1) xm |= bit;
                    if (pc & 2) zm |= bit;
                    if (pc == 3) ++ny;
                }
                const cd ph = tab.signed_weight(r) * neg_i_pow[ny & 3];
                cd acc(0.0, 0.0);
                for (int idx = 0; idx < dim; ++idx) {
                    const int par = std::popcount(static_cast<uint32_t>(idx) & zm) & 1;
                    acc += std::conj(p[idx]) * ((par ? -ph : ph) * p[idx ^ xm]);
                }
                out(r) = std::real(acc);
            }
            return out;
        };

        JKGammaObservablesCpp obs;
        obs.energy = e0;
        obs.energy_per_spin = e0 / static_cast<double>(P_);
        obs.first_excited_energy = e1;
        obs.gap = compute_gap ? (e1 - e0) : std::numeric_limits<double>::quiet_NaN();
        obs.energy_variance = variance;

        populate_correlation_summary_(
            obs,
            eval_tab_sv(s1_table_),
            eval_tab_sv(s2_table_),
            eval_tab_sv(plaq_table_),
            eval_tab_sv(plaq_pair_table_)
        );

        obs.bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        const int cut_start = only_half_cut ? (P_ / 2) : 1;
        const int cut_end = only_half_cut ? (P_ / 2) : (P_ - 1);
        for (int cut = cut_start; cut <= cut_end; ++cut) {
            const int rows = 1 << cut;
            const int cols = 1 << (P_ - cut);
            Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mc(
                psi0.data(), rows, cols
            );
            Eigen::MatrixXcd gram;
            if (rows <= cols) {
                gram.noalias() = mc * mc.adjoint();
            } else {
                gram.noalias() = mc.adjoint() * mc;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(gram, Eigen::EigenvaluesOnly);
            double s_vn = 0.0;
            for (int i = 0; i < gs.eigenvalues().size(); ++i) {
                const double pv = gs.eigenvalues()(i);
                if (pv > 1e-15) s_vn -= pv * std::log(pv);
            }
            obs.bond_entropies(cut - 1) = s_vn;
        }
        obs.half_cut_entropy = obs.bond_entropies(P_ / 2 - 1);
        obs.max_entropy = obs.bond_entropies.maxCoeff();
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // Exact Lanczos continued-fraction dynamical structure factor S(q, omega; B) (P <= 18):
    // pattern_id: 0=neel, 1=zigzag_x, 2=zigzag_y, 3=zigzag_z, 4=euclidean (qx, qy)
    std::tuple<Eigen::VectorXd, Eigen::MatrixXd, double> dynamical_structure_factor_ed(
        const Eigen::Ref<const Eigen::VectorXd>& omegas,
        int pattern_id = 0,
        double qx = 0.0,
        double qy = 0.0,
        double eta = 0.05,
        int n_krylov = 80,
        int max_iter = 200,
        double tol = 1e-12,
        uint64_t seed = 42ULL
    ) const {
        if (P_ > 18) {
            throw std::invalid_argument("dynamical_structure_factor_ed requires P <= 18");
        }
        using cd = std::complex<double>;
        const int dim = 1 << P_;
        const auto terms = compile_fast_terms_(h_table_);
        auto apply_h = [&](const Eigen::VectorXcd& v, Eigen::VectorXcd& out) {
            out.setZero(dim);
            const cd* vp = v.data();
            cd* op = out.data();
            for (const auto& t : terms) {
                for (int idx = 0; idx < dim; ++idx) {
                    const int par = std::popcount(static_cast<uint32_t>(idx) & t.z_mask) & 1;
                    op[idx] += (par ? -t.coeff : t.coeff) * vp[idx ^ t.x_mask];
                }
            }
        };

        double e0 = 0.0;
        Eigen::VectorXcd psi0(dim);
        if (P_ <= 10) {
            Eigen::MatrixXcd hd = Eigen::MatrixXcd::Zero(dim, dim);
            Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(dim), hc(dim);
            for (int c = 0; c < dim; ++c) {
                ec(c) = 1.0;
                apply_h(ec, hc);
                hd.col(c) = hc;
                ec(c) = 0.0;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hd);
            e0 = es.eigenvalues()(0);
            psi0 = es.eigenvectors().col(0);
        } else {
            std::tie(e0, psi0) = lanczos_deflated_state_(apply_h, dim, nullptr, max_iter, tol, seed);
        }

        Eigen::VectorXcd phases(P_);
        if (pattern_id == 0) {
            phases = sign_neel_.cast<cd>();
        } else if (pattern_id >= 1 && pattern_id <= 3) {
            phases = sign_zigzag_.row(pattern_id - 1).transpose().cast<cd>();
        } else if (pattern_id >= 5 && pattern_id <= 7) {
            phases = sign_stripy_.row(pattern_id - 5).transpose().cast<cd>();
        } else if (pattern_id == 8) {
            phases = Eigen::VectorXcd::Ones(P_);
        } else {
            const Eigen::Vector2d qv(qx, qy);
            for (int q = 0; q < P_; ++q) {
                const double ang = positions_.row(q).dot(qv);
                phases(q) = cd(std::cos(ang), std::sin(ang));
            }
        }

        const int n_w = static_cast<int>(omegas.size());
        Eigen::VectorXd sqw_tot = Eigen::VectorXd::Zero(n_w);
        Eigen::MatrixXd sqw_xyz = Eigen::MatrixXd::Zero(3, n_w);
        double static_sum = 0.0;
        const double inv_sp = 1.0 / std::sqrt(static_cast<double>(P_));
        const int codes_xyz[3] = {1, 3, 2};

        for (int ax = 0; ax < 3; ++ax) {
            const int p_code = codes_xyz[ax];
            Eigen::VectorXcd chi = Eigen::VectorXcd::Zero(dim);
            const cd* p0 = psi0.data();
            for (int q = 0; q < P_; ++q) {
                const uint32_t bit = uint32_t{1} << (P_ - 1 - q);
                const uint32_t xm = (p_code & 1) ? bit : 0U;
                const uint32_t zm = (p_code & 2) ? bit : 0U;
                const cd ph_op = (p_code == 3) ? cd(0.0, -0.5) : cd(0.5, 0.0);
                // First compute <psi0 | S_q^ax | psi0>
                cd s_exp(0.0, 0.0);
                for (int idx = 0; idx < dim; ++idx) {
                    const bool zflip = (idx & zm) != 0U;
                    s_exp += std::conj(p0[idx]) * ((zflip ? -ph_op : ph_op) * p0[idx ^ xm]);
                }
                const double s_mean = std::real(s_exp);
                const cd scale = inv_sp * phases(q);
                for (int idx = 0; idx < dim; ++idx) {
                    const bool zflip = (idx & zm) != 0U;
                    const cd sv = ((zflip ? -ph_op : ph_op) * p0[idx ^ xm]) - s_mean * p0[idx];
                    chi(idx) += scale * sv;
                }
            }
            const double norm_sq = chi.squaredNorm();
            static_sum += norm_sq;
            if (norm_sq <= 1e-15) continue;

            const int m_st = std::min(n_krylov, dim);
            Eigen::MatrixXcd V(dim, m_st);
            V.col(0) = chi / std::sqrt(norm_sq);
            std::vector<double> al(m_st, 0.0), be(m_st, 0.0);
            Eigen::VectorXcd w(dim);
            int k_used = m_st;
            for (int j = 0; j < m_st; ++j) {
                apply_h(V.col(j), w);
                if (j > 0) w.noalias() -= be[j - 1] * V.col(j - 1);
                const double aj = std::real(V.col(j).dot(w));
                al[j] = aj;
                w.noalias() -= aj * V.col(j);
                if (j > 0) {
                    Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                    w.noalias() -= V.leftCols(j + 1) * ov;
                }
                const double bj = w.norm();
                if (bj < 1e-13 || j == m_st - 1) {
                    k_used = j + 1;
                    break;
                }
                be[j] = bj;
                V.col(j + 1) = w / bj;
            }
            Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
            for (int r = 0; r < k_used; ++r) tm(r, r) = al[r];
            for (int r = 0; r + 1 < k_used; ++r) {
                tm(r, r + 1) = be[r];
                tm(r + 1, r) = be[r];
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
            for (int n = 0; n < k_used; ++n) {
                const double pole = ts.eigenvalues()(n) - e0;
                const double wt = norm_sq * std::norm(ts.eigenvectors()(0, n));
                for (int iw = 0; iw < n_w; ++iw) {
                    const double d = omegas(iw) - pole;
                    const double lor = (eta / M_PI) / (d * d + eta * eta);
                    sqw_xyz(ax, iw) += wt * lor;
                }
            }
            sqw_tot += sqw_xyz.row(ax).transpose();
        }
        return {sqw_tot, sqw_xyz, static_sum};
    }

    // mode: 0 = mps (C = I), 1 = camps_id (C_0 = I + Cl_2 learning),
    //       2 = camps_flux (C_0 = C_flux + Cl_2 learning), 3 = flux_mps (C_0 = C_flux fixed)
    JKGammaObservablesCpp run_camps(
        int chi_max = 20,
        int n_sweeps = 10,
        int mode = 2,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        uint64_t seed = 42ULL,
        int n_trials = 1,
        bool compute_variance = true,
        bool compute_gap = false,
        bool compute_magic = false,
        int magic_samples = 2048
    ) const {
        if (chi_max < 1) throw std::invalid_argument("chi_max must be >= 1");
        if (mode < 0 || mode > 3) throw std::invalid_argument("mode must be 0 (mps), 1 (camps_id), 2 (camps_flux), or 3 (flux_mps)");
        const auto t_start = std::chrono::steady_clock::now();

        ensure_h2_built_(compute_variance);

        const int trials = std::max(1, n_trials);
        std::vector<local_shared_ptr<IncumbentState>> cands(static_cast<size_t>(trials));
        for (int t = 0; t < trials; ++t) cands[static_cast<size_t>(t)].reset(new IncumbentState());

        if (trials == 1) {
            run_single_trial_(
                chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, seed,
                compute_variance, compute_gap, compute_magic, magic_samples, nullptr, cands[0].get()
            );
        } else {
            const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
            const int n_workers = std::min(trials, static_cast<int>(std::min(hw, 24U)));
            std::atomic<int> next_t{0};
            auto worker = [&]() {
                while (true) {
                    const int t = next_t.fetch_add(1, std::memory_order_relaxed);
                    if (t >= trials) break;
                    const uint64_t t_seed = seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);
                    run_single_trial_(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, t_seed,
                        false, false, false, magic_samples, nullptr, cands[static_cast<size_t>(t)].get(), t
                    );
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();

            int best_t = 0;
            for (int t = 1; t < trials; ++t) {
                if (cands[static_cast<size_t>(t)]->energy < cands[static_cast<size_t>(best_t)]->energy) {
                    best_t = t;
                }
            }
            finalize_expensive_post_observables_(
                *cands[static_cast<size_t>(best_t)], chi_max, n_sweeps, lanczos_iter, seed + 7777ULL,
                compute_variance, compute_gap, compute_magic, magic_samples
            );
            cands[0] = cands[static_cast<size_t>(best_t)];
        }

        cands[0]->obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return cands[0]->obs;
    }

    // Bidirectional Cooperative Lock-Free STM Field-Scan Engine (`kamestm` + `kamepoolalloc`):
    //   - `B_fields` is `(N_B, 3)` allowing arbitrary field directions ([111], in-plane a/b, angle sweeps).
    //   - Phase 1 saturates all cores across `(field_idx, trial_idx)` via `atomic_nonzero_pod_queue`.
    //   - Phase 2 executes `coop_rounds` bidirectional (`k - 1 -> k` ascending & `k + 1 -> k` descending)
    //     adiabatic cross-seeding passes via wait-free `Transactional::Snapshot` reads and `iterate_commit_while`.
    static std::tuple<std::vector<JKGammaObservablesCpp>, int64_t, int64_t, double> scan_field_stm(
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
        int chi_max = 24,
        int n_sweeps = 10,
        int mode = 2,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        bool compute_gap = false,
        bool compute_magic = false,
        int magic_samples = 2048,
        uint64_t seed = 42ULL
    ) {
        using Shot = Transactional::Snapshot<CampsFieldStmNode>;
        using Tr = Transactional::Transaction<CampsFieldStmNode>;

        if (B_fields.cols() != 3 || B_fields.rows() < 1) {
            throw std::invalid_argument("B_fields must have shape (N_B >= 1, 3)");
        }
        const int n_b = static_cast<int>(B_fields.rows());
        const int trials = std::max(1, n_trials);
        if (n_b * trials > 2000) {
            throw std::invalid_argument("N_B * n_trials must be <= 2000");
        }
        const auto t_start = std::chrono::steady_clock::now();

        std::vector<std::unique_ptr<JKGammaJ3CampsCpp>> models(static_cast<size_t>(n_b));
        std::vector<std::shared_ptr<CampsFieldStmNode>> field_nodes(static_cast<size_t>(n_b));
        for (int i = 0; i < n_b; ++i) {
            const Eigen::Vector3d bv = B_fields.row(i).transpose();
            models[static_cast<size_t>(i)] = std::make_unique<JKGammaJ3CampsCpp>(
                l1, l2, J, K, Gamma, J3, bv, g_tensor, mu_b, periodic_x, periodic_y
            );
            models[static_cast<size_t>(i)]->ensure_h2_built_(compute_variance);
            field_nodes[static_cast<size_t>(i)].reset(CampsFieldStmNode::create<CampsFieldStmNode>());
        }

        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        auto run_h = current_thread_run_handle();
        const int total_p1 = n_b * trials;
        const int total_p2 = (n_b >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_b - 1)) : 0;
        const int grand_total = total_p1 + total_p2;
        if (run_h) {
            Eigen::VectorXd b_vals(n_b);
            for (int i = 0; i < n_b; ++i) b_vals(i) = B_fields.row(i).norm();
            run_h->attach_camps_scan("|B|", b_vals, static_cast<double>(2 * l1 * l2), field_nodes, grand_total);
        }

        // Phase 1: Lock-free work-stealing over all (field_idx, trial_idx) initial searches
        {
            const int total_tasks = total_p1;
            auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
            for (int i = 0; i < n_b; ++i) {
                for (int t = 0; t < trials; ++t) {
                    work_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(t));
                }
            }
            auto done_tasks = std::make_shared<std::atomic<int>>(0);
            if (run_h) {
                run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
            }
            const int n_workers = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));

            auto p1_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                while (!(run_h && run_h->stop_requested()) && done_tasks->load(std::memory_order_acquire) < total_tasks) {
                    const uint64_t tok = work_q->atomicPopAny();
                    if (tok == 0ULL) {
                        if (run_h && run_h->stop_requested()) break;
                        pause4spin();
                        std::this_thread::yield();
                        continue;
                    }
                    const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                    const int t = static_cast<int>(tok & 0xFFFFULL);
                    const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(i) +
                                            0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);
                    local_shared_ptr<IncumbentState> cand(new IncumbentState());
                    const int init_kind = (t == 2) ? (2 + (i % 3)) : t;
                    models[static_cast<size_t>(i)]->run_single_trial_(
                        chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol, t_seed,
                        false, false, false, magic_samples, nullptr, cand.get(), init_kind
                    );
                    cand->physical_energy = cand->obs.energy;
                    cand->half_cut_entropy = cand->obs.half_cut_entropy;
                    cand->max_entropy = cand->obs.max_entropy;
                    cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                    cand->disentangle_moves = cand->obs.disentangle_moves;
                    if (run_h && run_h->stop_requested()) break;
                    field_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                        auto& pl = tr[*field_nodes[static_cast<size_t>(i)]];
                        if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-13) {
                            return false;
                        }
                        pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                        pl.generation += 1;
                        return true;
                    });
                    done_tasks->fetch_add(1, std::memory_order_release);
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(p1_worker);
            p1_worker();
            for (auto& th : pool) th.join();
            if (run_h) run_h->check_or_throw_stopped();
        }

        // Phase 2: Bidirectional (B_{i-1} -> B_i and B_{i+1} -> B_i) STM Snapshot adiabatic continuation
        if (n_b >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(4, (n_sweeps + 1) / 2);
            const int warm_polish = std::min(polish_sweeps, std::max(1, warm_sweeps / 2));

            for (int rd = 0; rd < coop_rounds; ++rd) {
                auto coop_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                int coop_tasks = 0;
                for (int i = 0; i < n_b; ++i) {
                    if (i - 1 >= 0) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                        ++coop_tasks;
                    }
                    if (i + 1 < n_b) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                        ++coop_tasks;
                    }
                }
                auto done_coop = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_p1 + rd * coop_tasks, done_coop, grand_total);
                }
                const int n_workers = std::min(coop_tasks, static_cast<int>(std::min(hw, 24U)));

                auto coop_worker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_coop->load(std::memory_order_acquire) < coop_tasks) {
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
                            Shot shot(*field_nodes[static_cast<size_t>(nb)]);
                            nb_base = shot[*field_nodes[static_cast<size_t>(nb)]].incumbent;
                        }
                        if (nb_base) {
                            const auto* nb_st = static_cast<const IncumbentState*>(nb_base.get());
                            const uint64_t w_seed =
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 37 + nb + 1));
                            local_shared_ptr<IncumbentState> cand(new IncumbentState());
                            models[static_cast<size_t>(i)]->run_single_trial_(
                                chi_max, warm_sweeps, mode, warm_polish, lanczos_iter, tol, w_seed,
                                false, false, false, magic_samples, nb_st, cand.get()
                            );
                            cand->physical_energy = cand->obs.energy;
                            cand->half_cut_entropy = cand->obs.half_cut_entropy;
                            cand->max_entropy = cand->obs.max_entropy;
                            cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                            cand->disentangle_moves = cand->obs.disentangle_moves;
                            if (run_h && run_h->stop_requested()) break;
                            field_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                                auto& pl = tr[*field_nodes[static_cast<size_t>(i)]];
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
                for (int w = 1; w < n_workers; ++w) pool.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }
        if (run_h) {
            run_h->set_scan_phase("finalizing_observables", grand_total, nullptr, grand_total);
        }

        // Phase 3: Parallel evaluation of post-convergence observables (sigma_H^2, Delta_CAMPS, M_2) on winning incumbents
        std::vector<JKGammaObservablesCpp> results(static_cast<size_t>(n_b));
        int64_t total_commits = 0;
        int64_t total_coop = 0;
        std::vector<local_shared_ptr<IncumbentState>> winners(static_cast<size_t>(n_b));
        for (int i = 0; i < n_b; ++i) {
            total_commits += static_cast<int64_t>(field_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*field_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*field_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)].reset(
                new IncumbentState(*static_cast<const IncumbentState*>(pl.incumbent.get()))
            );
        }

        if (compute_variance || compute_gap || compute_magic) {
            std::atomic<int> next_i{0};
            const int n_workers = std::min(n_b, static_cast<int>(std::min(hw, 24U)));
            auto post_worker = [&]() {
                while (true) {
                    const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_b) break;
                    models[static_cast<size_t>(i)]->finalize_expensive_post_observables_(
                        *winners[static_cast<size_t>(i)], chi_max, n_sweeps, lanczos_iter,
                        seed + 7777ULL + static_cast<uint64_t>(i) * 131ULL,
                        compute_variance, compute_gap, compute_magic, magic_samples
                    );
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(post_worker);
            post_worker();
            for (auto& th : pool) th.join();
        }

        const double total_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (int i = 0; i < n_b; ++i) {
            results[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(results), total_commits, total_coop, total_wall_s};
    }

    // Multi-core lock-free work-stealing 3D (J, K, h) orthogonal grid scanner using exact 2^P Lanczos ED (P <= 18):
    static JKHGridEdResultCpp scan_jkh_grid_ed(
        int l1,
        int l2,
        const Eigen::Ref<const Eigen::VectorXd>& J_values,
        const Eigen::Ref<const Eigen::VectorXd>& K_values,
        const Eigen::Ref<const Eigen::VectorXd>& h_values,
        const Eigen::Vector3d& field_dir,
        double Gamma = 0.0,
        double J3 = 0.0,
        const Eigen::Matrix3d& g_tensor = Eigen::Matrix3d::Identity(),
        double mu_b = 1.0,
        bool periodic_x = true,
        bool periodic_y = true,
        bool compute_gap = true,
        int max_iter = 160,
        double tol = 1e-11,
        uint64_t seed = 42ULL
    ) {
        const int p_tot = 2 * l1 * l2;
        if (l1 < 2 || l2 < 2 || p_tot > 18) {
            throw std::invalid_argument("scan_jkh_grid_ed requires l1, l2 >= 2 and P = 2*l1*l2 <= 18");
        }
        const int n_j = static_cast<int>(J_values.size());
        const int n_k = static_cast<int>(K_values.size());
        const int n_h = static_cast<int>(h_values.size());
        if (n_j < 1 || n_k < 1 || n_h < 1) {
            throw std::invalid_argument("J_values, K_values, and h_values must all be non-empty");
        }
        const int n_tot = n_j * n_k * n_h;
        Eigen::Vector3d u_dir = field_dir;
        if (u_dir.norm() > 1e-15) {
            u_dir.normalize();
        } else {
            u_dir = Eigen::Vector3d::Ones() / std::sqrt(3.0);
        }

        const auto t_start = std::chrono::steady_clock::now();
        JKHGridEdResultCpp out;
        out.energy_per_spin.resize(n_tot);
        out.gap.resize(n_tot);
        out.mean_flux.resize(n_tot);
        out.nn_flux_corr.resize(n_tot);
        out.mag_parallel.resize(n_tot);
        out.mag_c_star.resize(n_tot);
        out.m_neel.resize(n_tot);
        out.m_zigzag.resize(n_tot);
        out.m_stripy.resize(n_tot);
        out.m_fm.resize(n_tot);
        out.m_fm_conn.resize(n_tot);
        out.m_neel_bragg.resize(n_tot);
        out.m_zigzag_bragg.resize(n_tot);
        out.m_stripy_bragg.resize(n_tot);
        out.m_fm_bragg.resize(n_tot);
        out.s_neel_conn.resize(n_tot);
        out.s_zigzag_conn_max.resize(n_tot);
        out.s_stripy_conn_max.resize(n_tot);
        out.s_fm_conn.resize(n_tot);
        out.half_cut_entropy.resize(n_tot);

        std::atomic<int> next_idx{0};
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const int n_workers = std::min(n_tot, static_cast<int>(std::min(hw, 24U)));

        auto worker = [&]() {
            while (true) {
                const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tot) break;
                const int ih = idx % n_h;
                const int tmp = idx / n_h;
                const int ik = tmp % n_k;
                const int ij = tmp / n_k;

                const double j_v = J_values(ij);
                const double k_v = K_values(ik);
                const double h_v = h_values(ih);
                const Eigen::Vector3d b_vec = h_v * u_dir;

                JKGammaJ3CampsCpp mdl(
                    l1, l2, j_v, k_v, Gamma, J3, b_vec, g_tensor, mu_b, periodic_x, periodic_y
                );
                const JKGammaObservablesCpp obs = mdl.exact_lanczos_ed(
                    compute_gap, max_iter, tol, seed + 131ULL * static_cast<uint64_t>(idx), true
                );

                out.energy_per_spin(idx) = obs.energy_per_spin;
                out.gap(idx) = obs.gap;
                out.mean_flux(idx) = obs.mean_flux;
                out.nn_flux_corr(idx) = obs.nn_flux_corr;
                out.mag_parallel(idx) = obs.mag_parallel;
                out.mag_c_star(idx) = obs.mag_c_star;
                out.m_neel(idx) = obs.m_neel;
                out.m_zigzag(idx) = obs.m_zigzag;
                out.m_stripy(idx) = obs.m_stripy;
                out.m_fm(idx) = obs.m_fm;
                out.m_fm_conn(idx) = obs.m_fm_conn;
                out.m_neel_bragg(idx) = obs.m_neel_bragg;
                out.m_zigzag_bragg(idx) = obs.m_zigzag_bragg;
                out.m_stripy_bragg(idx) = obs.m_stripy_bragg;
                out.m_fm_bragg(idx) = obs.m_fm_bragg;
                out.s_neel_conn(idx) = obs.s_neel_conn;
                out.s_zigzag_conn_max(idx) = obs.s_zigzag_conn_max;
                out.s_stripy_conn_max(idx) = obs.s_stripy_conn_max;
                out.s_fm_conn(idx) = obs.s_fm_conn;
                out.half_cut_entropy(idx) = obs.half_cut_entropy;
            }
        };
        std::vector<std::thread> pool;
        for (int w = 1; w < n_workers; ++w) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();

        out.wall_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return out;
    }

private:
    struct NnBond {
        int a;
        int b;
        int pauli;  // 1=X, 3=Y, 2=Z
    };

    struct FastTerm {
        uint32_t x_mask;
        uint32_t z_mask;
        std::complex<double> coeff;
    };

    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;

    struct IncumbentState : public CampsStmIncumbentBase {
        JKGammaObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
        IncumbentState() = default;
        IncumbentState(const IncumbentState& o)
            : CampsStmIncumbentBase(), obs(o.obs), clifford_gates(o.clifford_gates), tensors(o.tensors) {
            this->energy = o.energy;
        }
    };

    int l1_;
    int l2_;
    int P_;
    double J_, K_, Gamma_, J3_;
    Eigen::Vector3d B_field_;
    Eigen::Matrix3d g_tensor_;
    double mu_b_;
    Eigen::Vector3d h_eff_vec_;
    bool periodic_x_, periodic_y_;

    std::vector<NnBond> nn_bonds_;
    std::vector<std::pair<int, int>> j3_bonds_;
    std::vector<std::pair<int, int>> all_bond_pairs_;
    std::vector<std::pair<int, int>> plaq_coords_;
    std::vector<std::pair<int, int>> plaq_pairs_;
    std::vector<std::pair<int, int>> nn_plaq_edges_;
    std::vector<std::pair<int, int>> ij_pairs_;

    BitPackedPauliSumCpp h_table_;
    BitPackedPauliSumCpp plaq_table_;
    BitPackedPauliSumCpp plaq_pair_table_;
    BitPackedPauliSumCpp s1_table_;
    BitPackedPauliSumCpp s2_table_;

    mutable bool h2_ready_ = false;
    mutable double h2_const_ = 0.0;
    mutable BitPackedPauliSumCpp h2_table_;

    Eigen::MatrixXd positions_;
    Eigen::VectorXd sign_neel_;
    Eigen::MatrixXd sign_zigzag_;
    Eigen::MatrixXd sign_stripy_;

    void ensure_h2_built_(bool needed) const {
        if (!needed || h2_ready_) return;
        std::tie(h2_const_, h2_table_) = build_bitpacked_pauli_squared(h_table_);
        h2_ready_ = true;
    }

    std::vector<FastTerm> compile_fast_terms_(const BitPackedPauliSumCpp& tab) const {
        using cd = std::complex<double>;
        static const std::array<cd, 4> neg_i_pow = {cd(1, 0), cd(0, -1), cd(-1, 0), cd(0, 1)};
        std::vector<FastTerm> terms;
        terms.reserve(static_cast<size_t>(tab.num_terms));
        for (int m = 0; m < tab.num_terms; ++m) {
            const double sw = tab.signed_weight(m);
            if (sw == 0.0) continue;
            uint32_t xm = 0, zm = 0;
            int ny = 0;
            for (int q = 0; q < P_; ++q) {
                const int pc = tab.pauli_at(m, q);
                if (pc == 0) continue;
                const uint32_t bit = uint32_t{1} << (P_ - 1 - q);
                if (pc & 1) xm |= bit;
                if (pc & 2) zm |= bit;
                if (pc == 3) ++ny;
            }
            terms.push_back({xm, zm, sw * neg_i_pow[ny & 3]});
        }
        return terms;
    }

    template <typename ApplyFn>
    static std::pair<double, Eigen::VectorXcd> lanczos_deflated_state_(
        ApplyFn&& apply_h,
        int dim,
        const Eigen::VectorXcd* ortho_vec,
        int max_iter,
        double tol,
        uint64_t seed
    ) {
        using cd = std::complex<double>;
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        const int m_steps = std::min(max_iter, dim - (ortho_vec ? 1 : 0));
        Eigen::MatrixXcd V(dim, m_steps);
        for (int i = 0; i < dim; ++i) V(i, 0) = cd(nd(rng), nd(rng));
        if (ortho_vec) V.col(0).noalias() -= ortho_vec->dot(V.col(0)) * (*ortho_vec);
        V.col(0).normalize();

        std::vector<double> al(m_steps, 0.0), be(m_steps, 0.0);
        Eigen::VectorXcd w(dim);
        int k_used = m_steps;
        double prev_e = std::numeric_limits<double>::infinity();
        double e_out = 0.0;
        Eigen::VectorXcd psi_out = Eigen::VectorXcd::Zero(dim);

        for (int j = 0; j < m_steps; ++j) {
            apply_h(V.col(j), w);
            if (ortho_vec) w.noalias() -= ortho_vec->dot(w) * (*ortho_vec);
            if (j > 0) w.noalias() -= be[j - 1] * V.col(j - 1);
            const double aj = std::real(V.col(j).dot(w));
            al[j] = aj;
            w.noalias() -= aj * V.col(j);
            if (j > 0) {
                Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                w.noalias() -= V.leftCols(j + 1) * ov;
            }
            if (ortho_vec) w.noalias() -= ortho_vec->dot(w) * (*ortho_vec);
            const double bj = w.norm();
            if ((j >= 12 && (j % 5 == 0)) || bj < 1e-13 || j == m_steps - 1) {
                Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                for (int r = 0; r <= j; ++r) tm(r, r) = al[r];
                for (int r = 0; r < j; ++r) {
                    tm(r, r + 1) = be[r];
                    tm(r + 1, r) = be[r];
                }
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                const double cur_e = ts.eigenvalues()(0);
                const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                if (bj < 1e-13 || (res < tol && std::abs(cur_e - prev_e) < tol) || j == m_steps - 1) {
                    k_used = j + 1;
                    e_out = cur_e;
                    Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                    for (int r = 0; r < k_used; ++r) psi_out.noalias() += c0(r) * V.col(r);
                    if (ortho_vec) psi_out.noalias() -= ortho_vec->dot(psi_out) * (*ortho_vec);
                    psi_out.normalize();
                    break;
                }
                prev_e = cur_e;
            }
            if (j + 1 < m_steps) {
                be[j] = bj;
                V.col(j + 1) = w / bj;
            }
        }
        return {e_out, std::move(psi_out)};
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
        using cd = std::complex<double>;
        const int m = tab.num_terms;
        const int dr = static_cast<int>(a_ten[0].cols());
        local_shared_ptr<PooledComplexMatrixSlab> l_next(new PooledComplexMatrixSlab(m, dr, dr));
        const Eigen::MatrixXcd a0_h = a_ten[0].adjoint();
        const Eigen::MatrixXcd a1_h = a_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto lp = l_prev->mat(r);
            t0.noalias() = lp * a_ten[0];
            t1.noalias() = lp * a_ten[1];
            auto dst = l_next->mat(r);
            if (pc == 0) {
                dst.noalias() = a0_h * t0;
                dst.noalias() += a1_h * t1;
            } else if (pc == 1) {
                dst.noalias() = a0_h * t1;
                dst.noalias() += a1_h * t0;
            } else if (pc == 2) {
                dst.noalias() = a0_h * t0;
                dst.noalias() -= a1_h * t1;
            } else {
                dst.noalias() = a1_h * t0;
                dst.noalias() -= a0_h * t1;
                dst *= cd(0.0, 1.0);
            }
        }
        return l_next;
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_right_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
        const SiteTensor& b_ten,
        int q
    ) {
        using cd = std::complex<double>;
        const int m = tab.num_terms;
        const int dl = static_cast<int>(b_ten[0].rows());
        local_shared_ptr<PooledComplexMatrixSlab> r_prev(new PooledComplexMatrixSlab(m, dl, dl));
        const Eigen::MatrixXcd b0_h = b_ten[0].adjoint();
        const Eigen::MatrixXcd b1_h = b_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto rn = r_next->mat(r);
            t0.noalias() = rn * b0_h;
            t1.noalias() = rn * b1_h;
            auto dst = r_prev->mat(r);
            if (pc == 0) {
                dst.noalias() = b_ten[0] * t0;
                dst.noalias() += b_ten[1] * t1;
            } else if (pc == 1) {
                dst.noalias() = b_ten[1] * t0;
                dst.noalias() += b_ten[0] * t1;
            } else if (pc == 2) {
                dst.noalias() = b_ten[0] * t0;
                dst.noalias() -= b_ten[1] * t1;
            } else {
                dst.noalias() = b_ten[0] * t1;
                dst.noalias() -= b_ten[1] * t0;
                dst *= cd(0.0, 1.0);
            }
        }
        return r_prev;
    }

    Eigen::VectorXd measure_table_mps_(
        BitPackedPauliSumCpp obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) const {
        using cd = std::complex<double>;
        if (obs.num_terms == 0) return Eigen::VectorXd();
        if (!clifford_gates.empty()) {
            obs.conjugate_gates_in_place(clifford_gates, true);
        }

        // Precompute left & right identity transfer chains once in O(P * chi^3):
        //   id_L[q] has (row=bra, col=ket); id_R[q] has (row=ket, col=bra).
        std::vector<Eigen::MatrixXcd> id_L(static_cast<size_t>(P_ + 1));
        std::vector<Eigen::MatrixXcd> id_R(static_cast<size_t>(P_ + 1));
        std::vector<Eigen::MatrixXcd> a0_h(static_cast<size_t>(P_));
        std::vector<Eigen::MatrixXcd> a1_h(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            a0_h[static_cast<size_t>(q)] = tensors[static_cast<size_t>(q)][0].adjoint();
            a1_h[static_cast<size_t>(q)] = tensors[static_cast<size_t>(q)][1].adjoint();
        }
        id_L[0] = Eigen::MatrixXcd::Ones(1, 1);
        for (int q = 0; q < P_; ++q) {
            const auto& a = tensors[static_cast<size_t>(q)];
            id_L[static_cast<size_t>(q + 1)].noalias() = a0_h[static_cast<size_t>(q)] * (id_L[static_cast<size_t>(q)] * a[0]);
            id_L[static_cast<size_t>(q + 1)].noalias() += a1_h[static_cast<size_t>(q)] * (id_L[static_cast<size_t>(q)] * a[1]);
        }
        id_R[static_cast<size_t>(P_)] = Eigen::MatrixXcd::Ones(1, 1);
        for (int q = P_ - 1; q >= 0; --q) {
            const auto& b = tensors[static_cast<size_t>(q)];
            id_R[static_cast<size_t>(q)].noalias() = b[0] * (id_R[static_cast<size_t>(q + 1)] * a0_h[static_cast<size_t>(q)]);
            id_R[static_cast<size_t>(q)].noalias() += b[1] * (id_R[static_cast<size_t>(q + 1)] * a1_h[static_cast<size_t>(q)]);
        }

        // Contract each Pauli string strictly over its active support [q_first .. q_last]
        Eigen::VectorXd out(obs.num_terms);
        Eigen::MatrixXcd cur, nxt, t0, t1;
        for (int r = 0; r < obs.num_terms; ++r) {
            const double sw = obs.signed_weight(r);
            if (sw == 0.0) {
                out(r) = 0.0;
                continue;
            }
            int q_first = P_;
            int q_last = -1;
            for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                const uint64_t supp = obs.x_words[static_cast<size_t>(r)][w] | obs.z_words[static_cast<size_t>(r)][w];
                if (supp != 0ULL) {
                    if (q_first == P_) {
                        q_first = (w << 6) + std::countr_zero(supp);
                    }
                    q_last = (w << 6) + 63 - std::countl_zero(supp);
                }
            }
            if (q_first > q_last) {
                out(r) = std::real(id_L[static_cast<size_t>(P_)](0, 0)) * sw;
                continue;
            }
            cur = id_L[static_cast<size_t>(q_first)];
            for (int q = q_first; q <= q_last; ++q) {
                const auto& a = tensors[static_cast<size_t>(q)];
                const auto& ah0 = a0_h[static_cast<size_t>(q)];
                const auto& ah1 = a1_h[static_cast<size_t>(q)];
                t0.noalias() = cur * a[0];
                t1.noalias() = cur * a[1];
                const int pc = obs.pauli_at(r, q);
                if (pc == 0) {
                    nxt.noalias() = ah0 * t0;
                    nxt.noalias() += ah1 * t1;
                } else if (pc == 1) {
                    nxt.noalias() = ah0 * t1;
                    nxt.noalias() += ah1 * t0;
                } else if (pc == 2) {
                    nxt.noalias() = ah0 * t0;
                    nxt.noalias() -= ah1 * t1;
                } else {
                    nxt.noalias() = ah1 * t0;
                    nxt.noalias() -= ah0 * t1;
                    nxt *= cd(0.0, 1.0);
                }
                cur.swap(nxt);
            }
            const double exp_r = std::real(
                (cur.array() * id_R[static_cast<size_t>(q_last + 1)].transpose().array()).sum()
            );
            out(r) = exp_r * sw;
        }
        return out;
    }

    void populate_correlation_summary_(
        JKGammaObservablesCpp& obs,
        const Eigen::VectorXd& s1_vals,
        const Eigen::VectorXd& s2_vals,
        const Eigen::VectorXd& fluxes,
        const Eigen::VectorXd& f_pair_vals
    ) const {
        obs.local_spins.resize(P_, 3);
        for (int q = 0; q < P_; ++q) {
            obs.local_spins(q, 0) = s1_vals(3 * q + 0);
            obs.local_spins(q, 1) = s1_vals(3 * q + 1);
            obs.local_spins(q, 2) = s1_vals(3 * q + 2);
        }
        obs.magnetization = obs.local_spins.colwise().mean().transpose();
        const double b_norm = B_field_.norm();
        obs.mag_parallel = (b_norm > 1e-15) ? (obs.magnetization.dot(B_field_) / b_norm) : 0.0;
        obs.mag_c_star = (obs.magnetization(0) + obs.magnetization(1) + obs.magnetization(2)) / std::sqrt(3.0);

        std::array<Eigen::MatrixXd, 3> c_axes;
        for (int ax = 0; ax < 3; ++ax) {
            c_axes[ax] = Eigen::MatrixXd::Zero(P_, P_);
            for (int q = 0; q < P_; ++q) c_axes[ax](q, q) = 0.25;
        }
        obs.spin_corr = Eigen::MatrixXd::Zero(P_, P_);
        for (int q = 0; q < P_; ++q) obs.spin_corr(q, q) = 0.75;
        for (size_t idx = 0; idx < ij_pairs_.size(); ++idx) {
            const auto [i, j] = ij_pairs_[idx];
            const double cx = s2_vals(static_cast<int>(3 * idx + 0));
            const double cy = s2_vals(static_cast<int>(3 * idx + 1));
            const double cz = s2_vals(static_cast<int>(3 * idx + 2));
            c_axes[0](i, j) = cx;
            c_axes[0](j, i) = cx;
            c_axes[1](i, j) = cy;
            c_axes[1](j, i) = cy;
            c_axes[2](i, j) = cz;
            c_axes[2](j, i) = cz;
            const double dot_ij = cx + cy + cz;
            obs.spin_corr(i, j) = dot_ij;
            obs.spin_corr(j, i) = dot_ij;
        }
        obs.spin_corr_conn = obs.spin_corr - (obs.local_spins * obs.local_spins.transpose());

        const double inv_p = 1.0 / static_cast<double>(P_);
        const double inv_bragg = 1.0 / static_cast<double>(std::max(1, P_ - 1));
        obs.s_neel = sign_neel_.dot(obs.spin_corr * sign_neel_) * inv_p;
        obs.s_neel_conn = sign_neel_.dot(obs.spin_corr_conn * sign_neel_) * inv_p;
        obs.m_neel = std::sqrt(std::max(0.0, obs.s_neel_conn) * inv_p);
        obs.m_neel_bragg = std::sqrt(std::max(0.0, (obs.s_neel - 0.75) * inv_bragg));

        double s_zz_locked = 0.0;
        double s_st_locked = 0.0;
        double zz_star_sq = 0.0;
        double st_star_sq = 0.0;
        for (int d = 0; d < 3; ++d) {
            const Eigen::VectorXd sz = sign_zigzag_.row(d).transpose();
            obs.s_zigzag_xyz(d) = sz.dot(obs.spin_corr * sz) * inv_p;
            obs.s_zigzag_conn_xyz(d) = sz.dot(obs.spin_corr_conn * sz) * inv_p;
            s_zz_locked += sz.dot(c_axes[d] * sz) * inv_p;
            zz_star_sq += std::max(0.0, (obs.s_zigzag_xyz(d) - 0.75) * inv_bragg);

            const Eigen::VectorXd ss = sign_stripy_.row(d).transpose();
            obs.s_stripy_xyz(d) = ss.dot(obs.spin_corr * ss) * inv_p;
            obs.s_stripy_conn_xyz(d) = ss.dot(obs.spin_corr_conn * ss) * inv_p;
            s_st_locked += ss.dot(c_axes[d] * ss) * inv_p;
            st_star_sq += std::max(0.0, (obs.s_stripy_xyz(d) - 0.75) * inv_bragg);
        }
        obs.s_zigzag_max = obs.s_zigzag_xyz.maxCoeff();
        obs.s_zigzag_conn_max = obs.s_zigzag_conn_xyz.maxCoeff();
        obs.m_zigzag = std::sqrt(std::max(0.0, obs.s_zigzag_conn_max) * inv_p);
        obs.m_zigzag_bragg = std::sqrt(std::max(zz_star_sq, std::max(0.0, (s_zz_locked - 0.75) * inv_bragg)));

        obs.s_stripy_max = obs.s_stripy_xyz.maxCoeff();
        obs.s_stripy_conn_max = obs.s_stripy_conn_xyz.maxCoeff();
        obs.m_stripy = std::sqrt(std::max(0.0, obs.s_stripy_conn_max) * inv_p);
        obs.m_stripy_bragg = std::sqrt(std::max(st_star_sq, std::max(0.0, (s_st_locked - 0.75) * inv_bragg)));

        obs.s_fm = obs.spin_corr.sum() * inv_p;
        obs.s_fm_conn = obs.spin_corr_conn.sum() * inv_p;
        obs.m_fm = std::sqrt(std::max(0.0, obs.s_fm) * inv_p);
        obs.m_fm_conn = std::sqrt(std::max(0.0, obs.s_fm_conn) * inv_p);
        obs.m_fm_bragg = std::sqrt(std::max(0.0, (obs.s_fm - 0.75) * inv_bragg));

        obs.plaquette_fluxes = fluxes;
        const int n_p = static_cast<int>(fluxes.size());
        obs.mean_flux = (n_p > 0) ? fluxes.mean() : 1.0;
        obs.flux_corr = Eigen::MatrixXd::Identity(n_p, n_p);
        for (size_t idx = 0; idx < plaq_pairs_.size(); ++idx) {
            const auto [p1, p2] = plaq_pairs_[idx];
            obs.flux_corr(p1, p2) = f_pair_vals(static_cast<int>(idx));
            obs.flux_corr(p2, p1) = f_pair_vals(static_cast<int>(idx));
        }
        obs.flux_corr_conn = (n_p > 0) ? (obs.flux_corr - fluxes * fluxes.transpose()) : Eigen::MatrixXd();
        if (!nn_plaq_edges_.empty()) {
            double s_ff = 0.0, s_ffc = 0.0;
            for (const auto& [p1, p2] : nn_plaq_edges_) {
                s_ff += obs.flux_corr(p1, p2);
                s_ffc += obs.flux_corr_conn(p1, p2);
            }
            const double inv_e = 1.0 / static_cast<double>(nn_plaq_edges_.size());
            obs.nn_flux_corr = s_ff * inv_e;
            obs.nn_flux_corr_conn = s_ffc * inv_e;
        } else {
            obs.nn_flux_corr = 1.0;
            obs.nn_flux_corr_conn = 0.0;
        }
    }

    // Identity-Stratified Exact Zero-Bias (TV = 0, i.i.d.) Right-Canonical Perfect Pauli Sampling
    // for M_2(|Phi_MPS>) == M_2(|Psi>) [Lami & Collura, Phys. Rev. Lett. 131, 180401 (2023)]:
    //   - Right-canonicalizes & normalizes `tensors` at entry (100% scale-invariant),
    //   - Eliminates burn-in and multi-site stabilizer / cat-state ergodicity traps completely.
    double estimate_magic_m2_mps_(
        const std::vector<SiteTensor>& tensors,
        int n_samples,
        uint64_t seed
    ) const {
        using cd = std::complex<double>;
        if (P_ <= 0) return 0.0;

        std::vector<SiteTensor> rc = tensors;
        for (int q = P_ - 1; q > 0; --q) {
            const int dl = static_cast<int>(rc[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(rc[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(dl, 2 * dr);
            mat.leftCols(dr) = rc[static_cast<size_t>(q)][0];
            mat.rightCols(dr) = rc[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = std::max(1, static_cast<int>(svd.singularValues().size()));
            Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
            rc[static_cast<size_t>(q)][0] = vh.leftCols(dr);
            rc[static_cast<size_t>(q)][1] = vh.rightCols(dr);
            Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
            rc[static_cast<size_t>(q - 1)][0] = rc[static_cast<size_t>(q - 1)][0] * us;
            rc[static_cast<size_t>(q - 1)][1] = rc[static_cast<size_t>(q - 1)][1] * us;
        }
        const double n0 = std::sqrt(rc[0][0].squaredNorm() + rc[0][1].squaredNorm());
        if (n0 <= 1e-30) {
            throw std::invalid_argument("MPS state must have non-zero norm");
        }
        rc[0][0] /= n0;
        rc[0][1] /= n0;

        std::vector<Eigen::MatrixXcd> b0_h(static_cast<size_t>(P_));
        std::vector<Eigen::MatrixXcd> b1_h(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            b0_h[static_cast<size_t>(q)] = rc[static_cast<size_t>(q)][0].adjoint();
            b1_h[static_cast<size_t>(q)] = rc[static_cast<size_t>(q)][1].adjoint();
        }

        const int total_samples = std::max(1, n_samples);
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double sq_non_id_sum = 0.0;

        Eigen::MatrixXcd l_cur, t0, t1, a00, a11, a01, a10;
        std::array<Eigen::MatrixXcd, 4> cands;
        for (int s = 0; s < total_samples; ++s) {
            l_cur = Eigen::MatrixXcd::Ones(1, 1);
            bool still_id = true;
            for (int q = 0; q < P_; ++q) {
                const auto& b = rc[static_cast<size_t>(q)];
                const auto& bh0 = b0_h[static_cast<size_t>(q)];
                const auto& bh1 = b1_h[static_cast<size_t>(q)];
                t0.noalias() = l_cur * b[0];
                t1.noalias() = l_cur * b[1];
                a00.noalias() = bh0 * t0;
                a11.noalias() = bh1 * t1;
                a01.noalias() = bh0 * t1;
                a10.noalias() = bh1 * t0;

                cands[0] = a00 + a11;
                cands[1] = a01 + a10;
                cands[2] = a00 - a11;
                cands[3] = cd(0.0, 1.0) * (a10 - a01);

                std::array<double, 4> wts{};
                for (int c = 0; c < 4; ++c) {
                    wts[c] = 0.5 * cands[c].squaredNorm();
                }
                if (still_id) {
                    wts[0] = std::max(0.0, wts[0] - std::ldexp(1.0, -(P_ - q)));
                }
                const double w_tot = wts[0] + wts[1] + wts[2] + wts[3];
                int pick = 3;
                if (w_tot > 1e-300) {
                    const double target = udist(rng) * w_tot;
                    double acc = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        acc += wts[c];
                        if (target <= acc) {
                            pick = c;
                            break;
                        }
                    }
                }
                l_cur = std::move(cands[pick]);
                still_id = still_id && (pick == 0);
            }
            sq_non_id_sum += std::norm(l_cur(0, 0));
        }

        const double p_id = std::ldexp(1.0, -P_);
        const double xi_est = p_id + (1.0 - p_id) * (sq_non_id_sum / static_cast<double>(total_samples));
        return std::max(0.0, -std::log(std::max(xi_est, 1e-300)));
    }

    // Penalty-projected 2-site DMRG inside fixed Clifford frame C_0 for variational first-excited energy E_1
    std::pair<double, double> solve_excited_in_fixed_frame_(
        const BitPackedPauliSumCpp& h_eff,
        const std::vector<SiteTensor>& tensors0_in,
        double e0,
        int chi_max,
        int n_sweeps,
        int lanczos_iter,
        uint64_t seed
    ) const {
        using cd = std::complex<double>;
        std::vector<SiteTensor> tensors0 = tensors0_in;
        // Normalize tensors0
        Eigen::MatrixXcd nrm_mat = Eigen::MatrixXcd::Ones(1, 1);
        for (int q = 0; q < P_; ++q) {
            const auto& a = tensors0[static_cast<size_t>(q)];
            nrm_mat = a[0].adjoint() * (nrm_mat * a[0]) + a[1].adjoint() * (nrm_mat * a[1]);
        }
        const double nrm0 = std::sqrt(std::max(std::real(nrm_mat(0, 0)), 1e-30));
        tensors0[0][0] /= nrm0;
        tensors0[0][1] /= nrm0;

        // Random initial right-canonical excited MPS tensors1
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        const int chi0 = std::min(chi_max, 4);
        std::vector<int> dims(static_cast<size_t>(P_ + 1), 1);
        for (int k = 1; k < P_; ++k) {
            dims[static_cast<size_t>(k)] = std::min(chi0, 1 << std::min({k, P_ - k, 10}));
        }
        std::vector<SiteTensor> tensors1(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            const int dl = dims[static_cast<size_t>(q)], dr = dims[static_cast<size_t>(q + 1)];
            tensors1[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
            tensors1[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int r = 0; r < dl; ++r) {
                for (int c = 0; c < dr; ++c) {
                    tensors1[static_cast<size_t>(q)][0](r, c) = cd(nd(rng), nd(rng));
                    tensors1[static_cast<size_t>(q)][1](r, c) = cd(nd(rng), nd(rng));
                }
            }
        }
        for (int q = P_ - 1; q > 0; --q) {
            const int dl = static_cast<int>(tensors1[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors1[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(dl, 2 * dr);
            mat.leftCols(dr) = tensors1[static_cast<size_t>(q)][0];
            mat.rightCols(dr) = tensors1[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = static_cast<int>(svd.singularValues().size());
            Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
            tensors1[static_cast<size_t>(q)][0] = vh.leftCols(dr);
            tensors1[static_cast<size_t>(q)][1] = vh.rightCols(dr);
            Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
            tensors1[static_cast<size_t>(q - 1)][0] = tensors1[static_cast<size_t>(q - 1)][0] * us;
            tensors1[static_cast<size_t>(q - 1)][1] = tensors1[static_cast<size_t>(q - 1)][1] * us;
        }
        const double n10 = std::sqrt(tensors1[0][0].squaredNorm() + tensors1[0][1].squaredNorm());
        tensors1[0][0] /= n10;
        tensors1[0][1] /= n10;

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
                h_eff, r_envs[static_cast<size_t>(q + 1)], tensors1[static_cast<size_t>(q)], q
            );
        }

        // Overlap environments ov_L[q] (d0_l x d1_l) and ov_R[q] (d0_l x d1_l) for <Phi_0 | Phi_1>
        auto step_ov_l = [&](const Eigen::MatrixXcd& ol, int q) -> Eigen::MatrixXcd {
            const auto& a0 = tensors0[static_cast<size_t>(q)];
            const auto& a1 = tensors1[static_cast<size_t>(q)];
            return a0[0].adjoint() * (ol * a1[0]) + a0[1].adjoint() * (ol * a1[1]);
        };
        auto step_ov_r = [&](const Eigen::MatrixXcd& or_nxt, int q) -> Eigen::MatrixXcd {
            const auto& b0 = tensors0[static_cast<size_t>(q)];
            const auto& b1 = tensors1[static_cast<size_t>(q)];
            // sum_s B0[s]^* * or_nxt * B1[s]^T -> wait: <Phi0|Phi1> = sum A0*[a0,s,b0] ov_L[a0,a1] A1[a1,s,b1] ov_R[b0,b1]
            // => ov_R_prev[a0, a1] = sum_{s, b0, b1} B0*[a0, b0] ov_R[b0, b1] B1[a1, b1] = sum_s B0[s].conjugate() * or_nxt * B1[s].transpose()
            return b0[0].conjugate() * or_nxt * b1[0].transpose() +
                   b0[1].conjugate() * or_nxt * b1[1].transpose();
        };

        std::vector<Eigen::MatrixXcd> ov_l(static_cast<size_t>(P_ + 1), Eigen::MatrixXcd::Ones(1, 1));
        std::vector<Eigen::MatrixXcd> ov_r(static_cast<size_t>(P_ + 1), Eigen::MatrixXcd::Ones(1, 1));
        for (int q = P_ - 1; q >= 0; --q) {
            ov_r[static_cast<size_t>(q)] = step_ov_r(ov_r[static_cast<size_t>(q + 1)], q);
        }

        const double w_pen = std::max(20.0, 2.5 * std::abs(e0));
        double cur_e1 = 0.0;
        double prev_e1 = std::numeric_limits<double>::infinity();

        auto update_bond_exc = [&](int k, bool moving_right) {
            const int dl = static_cast<int>(tensors1[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(tensors1[static_cast<size_t>(k + 1)][0].cols());
            const int vec_dim = 4 * dl * dr;
            const int blk_sz = dl * dr;

            // Projected reference vector phi0_loc in local 2-site space:
            // <Phi_0 | Phi_1> = sum_{s0,s1} Tr( (ov_L[k]^H * Th0[s0,s1] * ov_R[k+2]^*)^H * Th1[s0,s1] )
            // Verify: ((ov_L^H Th0 ov_R^*)_{a1, c1})^* = ov_L_{a0, a1} Th0^*_{a0, c0} ov_R_{c0, c1}! Exact!
            Eigen::VectorXcd phi0_vec(vec_dim);
            const auto& a0 = tensors0[static_cast<size_t>(k)];
            const auto& b0 = tensors0[static_cast<size_t>(k + 1)];
            const Eigen::MatrixXcd ol_h = ov_l[static_cast<size_t>(k)].adjoint();
            const Eigen::MatrixXcd or_c = ov_r[static_cast<size_t>(k + 2)].conjugate();
            for (int s = 0; s < 4; ++s) {
                const Eigen::MatrixXcd th0_s = a0[(s >> 1) & 1] * b0[s & 1];
                const Eigen::MatrixXcd p_blk = ol_h * th0_s * or_c;
                std::copy_n(p_blk.data(), blk_sz, phi0_vec.data() + s * blk_sz);
            }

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
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & lm[w]) l_id = false;
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & rm[w]) r_id = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (l_id && r_id) {
                    pure_weights[pc] += sw;
                    has_pure = true;
                } else if (l_id && !r_id) {
                    if (!has_r_acc[pc]) {
                        r_sum_acc[pc] = sw * r_slab.mat(r);
                        has_r_acc[pc] = true;
                    } else {
                        r_sum_acc[pc].noalias() += sw * r_slab.mat(r);
                    }
                } else if (!l_id && r_id) {
                    if (!has_l_acc[pc]) {
                        l_sum_acc[pc] = sw * l_slab.mat(r);
                        has_l_acc[pc] = true;
                    } else {
                        l_sum_acc[pc].noalias() += sw * l_slab.mat(r);
                    }
                } else {
                    gen_groups[pc].push_back({sw, l_slab.mat(r).data(), r_slab.mat(r).data()});
                }
            }
            for (int pc = 0; pc < 16; ++pc) {
                if (has_l_acc[pc]) left_collapsed.push_back({pc, std::move(l_sum_acc[pc])});
                if (has_r_acc[pc]) right_collapsed.push_back({pc, std::move(r_sum_acc[pc])});
            }

            TwoSiteBlock p_th;
            Eigen::MatrixXcd tmp_lr(dl, dr);
            auto apply_matvec = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock th_in, th_out;
                for (int s = 0; s < 4; ++s) {
                    th_in[s] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                    th_out[s] = Eigen::MatrixXcd::Zero(dl, dr);
                }
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_weights[pc] == 0.0) continue;
                        apply_2q_pauli_block_(th_in, pc, p_th);
                        for (int s = 0; s < 4; ++s) th_out[s].noalias() += pure_weights[pc] * p_th[s];
                    }
                }
                for (const auto& [pc, r_sum] : right_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) th_out[s].noalias() += p_th[s] * r_sum;
                }
                for (const auto& [pc, l_sum] : left_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) th_out[s].noalias() += l_sum * p_th[s];
                }
                for (int pc = 0; pc < 16; ++pc) {
                    if (gen_groups[pc].empty()) continue;
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (const auto& gt : gen_groups[pc]) {
                        Eigen::Map<const Eigen::MatrixXcd> l_map(gt.L_ptr, dl, dl);
                        Eigen::Map<const Eigen::MatrixXcd> r_map(gt.R_ptr, dr, dr);
                        for (int s = 0; s < 4; ++s) {
                            tmp_lr.noalias() = l_map * p_th[s];
                            th_out[s].noalias() += gt.w * (tmp_lr * r_map);
                        }
                    }
                }
                vout.resize(vec_dim);
                for (int s = 0; s < 4; ++s) {
                    std::copy_n(th_out[s].data(), blk_sz, vout.data() + s * blk_sz);
                }
                // Rank-1 ground-state penalty projector w_pen * |Phi_0><Phi_0|
                vout.noalias() += (w_pen * phi0_vec.dot(vin)) * phi0_vec;
            };

            Eigen::VectorXcd v0(vec_dim);
            for (int s = 0; s < 4; ++s) {
                Eigen::MatrixXcd blk =
                    tensors1[static_cast<size_t>(k)][(s >> 1) & 1] * tensors1[static_cast<size_t>(k + 1)][s & 1];
                std::copy_n(blk.data(), blk_sz, v0.data() + s * blk_sz);
            }
            v0.noalias() -= phi0_vec.dot(v0) * phi0_vec;
            if (v0.norm() < 1e-13) v0.setRandom();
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
                cur_e1 = es.eigenvalues()(0);
                v_opt = es.eigenvectors().col(0);
            } else {
                const int m_st = std::min(lanczos_iter, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(m_st, 0.0), be(m_st, 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_matvec(V.col(j), w);
                    if (j > 0) w.noalias() -= be[j - 1] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[j] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) {
                        Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                        w.noalias() -= V.leftCols(j + 1) * ov;
                    }
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[r];
                        for (int r = 0; r < j; ++r) {
                            tm(r, r + 1) = be[r];
                            tm(r + 1, r) = be[r];
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                        const double ce = ts.eigenvalues()(0);
                        const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                        if (bj < 1e-13 || (res < 1e-11 && std::abs(ce - pe) < 1e-11) || j == m_st - 1) {
                            cur_e1 = ce;
                            Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                            v_opt.setZero();
                            for (int r = 0; r <= j; ++r) v_opt.noalias() += c0(r) * V.col(r);
                            v_opt.normalize();
                            break;
                        }
                        pe = ce;
                    }
                    if (j + 1 < m_st) {
                        be[j] = bj;
                        V.col(j + 1) = w / bj;
                    }
                }
            }

            Eigen::MatrixXcd mat_svd(2 * dl, 2 * dr);
            mat_svd.topLeftCorner(dl, dr) = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data(), dl, dr);
            mat_svd.topRightCorner(dl, dr) = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + blk_sz, dl, dr);
            mat_svd.bottomLeftCorner(dl, dr) = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + 2 * blk_sz, dl, dr);
            mat_svd.bottomRightCorner(dl, dr) = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + 3 * blk_sz, dl, dr);

            Eigen::BDCSVD<Eigen::MatrixXcd> svd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd sv = svd.singularValues();
            if (sv.norm() > 0.0) sv /= sv.norm();
            int keep = 0;
            for (int i = 0; i < sv.size(); ++i) {
                if (sv(i) > 1e-12) ++keep;
            }
            keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));
            Eigen::VectorXd sk = sv.head(keep);
            sk /= sk.norm();
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(keep);
            Eigen::MatrixXcd vhk = svd.matrixV().adjoint().topRows(keep);

            if (moving_right) {
                tensors1[static_cast<size_t>(k)][0] = uk.topRows(dl);
                tensors1[static_cast<size_t>(k)][1] = uk.bottomRows(dl);
                Eigen::MatrixXcd sv_vh = sk.asDiagonal() * vhk;
                tensors1[static_cast<size_t>(k + 1)][0] = sv_vh.leftCols(dr);
                tensors1[static_cast<size_t>(k + 1)][1] = sv_vh.rightCols(dr);
                l_envs[static_cast<size_t>(k + 1)] =
                    contract_left_step_(h_eff, l_envs[static_cast<size_t>(k)], tensors1[static_cast<size_t>(k)], k);
                ov_l[static_cast<size_t>(k + 1)] = step_ov_l(ov_l[static_cast<size_t>(k)], k);
            } else {
                Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
                tensors1[static_cast<size_t>(k)][0] = u_sv.topRows(dl);
                tensors1[static_cast<size_t>(k)][1] = u_sv.bottomRows(dl);
                tensors1[static_cast<size_t>(k + 1)][0] = vhk.leftCols(dr);
                tensors1[static_cast<size_t>(k + 1)][1] = vhk.rightCols(dr);
                r_envs[static_cast<size_t>(k + 1)] = contract_right_step_(
                    h_eff, r_envs[static_cast<size_t>(k + 2)], tensors1[static_cast<size_t>(k + 1)], k + 1
                );
                ov_r[static_cast<size_t>(k + 1)] = step_ov_r(ov_r[static_cast<size_t>(k + 2)], k + 1);
            }
        };

        const int exc_sweeps = std::max(4, n_sweeps - 2);
        for (int sw = 0; sw < exc_sweeps; ++sw) {
            for (int k = 0; k < P_ - 1; ++k) update_bond_exc(k, true);
            for (int k = P_ - 2; k >= 0; --k) update_bond_exc(k, false);
            if (sw >= 2 && std::abs(cur_e1 - prev_e1) < 1e-8) break;
            prev_e1 = cur_e1;
        }
        const Eigen::MatrixXcd ov_tot = step_ov_r(ov_r[1], 0);
        const double ov_abs = std::abs(ov_tot(0, 0));
        const double e1_pure = measure_table_mps_(h_eff, {}, tensors1).sum();
        return {e1_pure, ov_abs};
    }

    void finalize_expensive_post_observables_(
        IncumbentState& inc,
        int chi_max,
        int n_sweeps,
        int lanczos_iter,
        uint64_t seed,
        bool compute_variance,
        bool compute_gap,
        bool compute_magic,
        int magic_samples
    ) const {
        if (compute_variance) {
            ensure_h2_built_(true);
            const double h2_off = measure_table_mps_(h2_table_, inc.clifford_gates, inc.tensors).sum();
            inc.obs.energy_variance = std::max(0.0, (h2_const_ + h2_off) - inc.obs.energy * inc.obs.energy);
        }
        if (compute_gap) {
            BitPackedPauliSumCpp h_eff = h_table_;
            h_eff.conjugate_gates_in_place(inc.clifford_gates, true);
            auto [e1, ov] = solve_excited_in_fixed_frame_(
                h_eff, inc.tensors, inc.obs.energy, chi_max, n_sweeps, lanczos_iter, seed
            );
            inc.obs.first_excited_energy = e1;
            inc.obs.gap = e1 - inc.obs.energy;
            inc.obs.excited_overlap = ov;
        }
        if (compute_magic) {
            inc.obs.magic_m2 = estimate_magic_m2_mps_(inc.tensors, magic_samples, seed ^ 0x94D049BB133111EBULL);
        }
    }

    void run_single_trial_(
        int chi_max,
        int n_sweeps,
        int mode,
        int polish_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        bool compute_variance,
        bool compute_gap,
        bool compute_magic,
        int magic_samples,
        const IncumbentState* warm_start,
        IncumbentState* out_inc,
        int init_kind = 0
    ) const {
        using cd = std::complex<double>;
        const bool do_flux_init = (mode == 2 || mode == 3);
        const bool allow_clifford_moves = (mode == 1 || mode == 2);

        BitPackedPauliSumCpp h_eff = h_table_;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<uint8_t> is_flux_qubit(static_cast<size_t>(P_), 0);

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            h_eff.conjugate_gates_in_place(clifford_gates, true);
        } else if (do_flux_init && plaq_table_.num_terms > 0) {
            auto [fg, fq, _] = build_stabilizer_disentangler_cpp(plaq_table_);
            clifford_gates = std::move(fg);
            for (int q : fq) is_flux_qubit[static_cast<size_t>(q)] = 1;
            h_eff.conjugate_gates_in_place(clifford_gates, true);
        }

        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(static_cast<size_t>(P_ + 1));
        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(static_cast<size_t>(P_ + 1));
        for (int k = 0; k <= P_; ++k) {
            left_masks[static_cast<size_t>(k)].fill(0ULL);
            right_masks[static_cast<size_t>(k)].fill(0ULL);
            for (int q = 0; q < k; ++q) left_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
            for (int q = k; q < P_; ++q) right_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
        }

        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));
        if (warm_start != nullptr) {
            tensors = warm_start->tensors;
        } else {
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            const int chi0 = std::min(chi_max, 4);
            std::vector<int> dims(static_cast<size_t>(P_ + 1), 1);
            for (int k = 1; k < P_; ++k) {
                dims[static_cast<size_t>(k)] = std::min(chi0, 1 << std::min({k, P_ - k, 10}));
            }
            const double inv_s2 = 1.0 / std::sqrt(2.0);
            // Multi-ansatz initial state diversification across trials (t=0: paramagnetic |+x>,
            // t=1: staggered Néel along random S^2 axis, t=2..4: 3-domain zigzag along random S^2 axis):
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const double cos_th = 2.0 * u01(rng) - 1.0;
            const double th_s2 = std::acos(std::clamp(cos_th, -1.0, 1.0));
            const double ph_s2 = 2.0 * M_PI * u01(rng);
            const cd e_iph(std::cos(ph_s2), std::sin(ph_s2));
            const cd up_c0 = std::cos(0.5 * th_s2);
            const cd up_c1 = e_iph * std::sin(0.5 * th_s2);
            const cd dn_c0 = -std::sin(0.5 * th_s2);
            const cd dn_c1 = e_iph * std::cos(0.5 * th_s2);

            for (int q = 0; q < P_; ++q) {
                const int dl = dims[static_cast<size_t>(q)], dr = dims[static_cast<size_t>(q + 1)];
                tensors[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
                tensors[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
                if (is_flux_qubit[static_cast<size_t>(q)]) {
                    for (int a = 0; a < std::min(dl, dr); ++a) tensors[static_cast<size_t>(q)][0](a, a) = 1.0;
                } else {
                    for (int r = 0; r < dl; ++r) {
                        for (int c = 0; c < dr; ++c) {
                            tensors[static_cast<size_t>(q)][0](r, c) = 0.25 * cd(nd(rng), nd(rng));
                            tensors[static_cast<size_t>(q)][1](r, c) = 0.25 * cd(nd(rng), nd(rng));
                        }
                    }
                    cd b0 = inv_s2, b1 = inv_s2;
                    if (!do_flux_init && init_kind == 0 && h_eff_vec_.norm() > 1e-9) {
                        const Eigen::Vector3d uh = h_eff_vec_.normalized();
                        const double th_h = std::acos(std::clamp(uh(2), -1.0, 1.0));
                        const double ph_h = std::atan2(uh(1), uh(0));
                        b0 = std::cos(0.5 * th_h);
                        b1 = cd(std::cos(ph_h), std::sin(ph_h)) * std::sin(0.5 * th_h);
                    } else if (!do_flux_init && init_kind == 1) {
                        const bool pos = (sign_neel_(q) >= 0.0);
                        b0 = pos ? up_c0 : dn_c0;
                        b1 = pos ? up_c1 : dn_c1;
                    } else if (!do_flux_init && init_kind >= 2 && init_kind <= 4) {
                        const bool prefer_stripy = (K_ < -1e-9 && J_ > 0.0);
                        const double sg = prefer_stripy ? sign_stripy_(init_kind - 2, q)
                                                        : sign_zigzag_(init_kind - 2, q);
                        const bool pos = (sg >= 0.0);
                        b0 = pos ? up_c0 : dn_c0;
                        b1 = pos ? up_c1 : dn_c1;
                    } else if (!do_flux_init && init_kind >= 5 && init_kind <= 7) {
                        const bool pos = (sign_stripy_(init_kind - 5, q) >= 0.0);
                        b0 = pos ? up_c0 : dn_c0;
                        b1 = pos ? up_c1 : dn_c1;
                    } else if (!do_flux_init && init_kind >= 8) {
                        b0 = cd(0.0, 0.0);
                        b1 = cd(0.0, 0.0);
                    }
                    for (int a = 0; a < std::min(dl, dr); ++a) {
                        tensors[static_cast<size_t>(q)][0](a, a) += b0;
                        tensors[static_cast<size_t>(q)][1](a, a) += b1;
                    }
                }
            }
        }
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

        const auto& cl2_cosets = get_cl2_entangling_cosets_cpp();
        const int total_sweeps = std::max(1, n_sweeps);
        const int n_polish = allow_clifford_moves ? std::min(std::max(0, polish_sweeps), total_sweeps - 1) : 0;
        const double non_k = std::abs(J_) + std::abs(Gamma_) + std::abs(J3_);
        const double k_pauli_scale = std::max(1e-9, 0.25 * std::abs(K_));
        const double h_pauli_mag = 0.5 * h_eff_vec_.norm();
        const bool lieb_warmup = (warm_start == nullptr) && do_flux_init && (total_sweeps >= 2) &&
                                 (l1_ >= 3 || l2_ >= 3) && (non_k <= 0.20 * std::max(std::abs(K_), 1e-12)) &&
                                 (h_pauli_mag <= 0.70 * k_pauli_scale);

        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        std::vector<double> sweep_e_hist;
        double cur_energy = 0.0;
        double prev_energy = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_and_update_bond = [&](int k, bool moving_right, bool pin_flux_sw0, bool allow_cl2) {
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
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & lm[w]) l_id = false;
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & rm[w]) r_id = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (l_id && r_id) {
                    pure_weights[pc] += sw;
                    has_pure = true;
                } else if (l_id && !r_id) {
                    if (!has_r_acc[pc]) {
                        r_sum_acc[pc] = sw * r_slab.mat(r);
                        has_r_acc[pc] = true;
                    } else {
                        r_sum_acc[pc].noalias() += sw * r_slab.mat(r);
                    }
                } else if (!l_id && r_id) {
                    if (!has_l_acc[pc]) {
                        l_sum_acc[pc] = sw * l_slab.mat(r);
                        has_l_acc[pc] = true;
                    } else {
                        l_sum_acc[pc].noalias() += sw * l_slab.mat(r);
                    }
                } else {
                    gen_groups[pc].push_back({sw, l_slab.mat(r).data(), r_slab.mat(r).data()});
                }
            }
            for (int pc = 0; pc < 16; ++pc) {
                if (has_l_acc[pc]) left_collapsed.push_back({pc, std::move(l_sum_acc[pc])});
                if (has_r_acc[pc]) right_collapsed.push_back({pc, std::move(r_sum_acc[pc])});
            }

            const bool k0_pin = pin_flux_sw0 && is_flux_qubit[static_cast<size_t>(k)];
            const bool k1_pin = pin_flux_sw0 && is_flux_qubit[static_cast<size_t>(k + 1)];
            auto pack_block = [&](const TwoSiteBlock& blk, Eigen::VectorXcd& v) {
                v.resize(vec_dim);
                for (int s = 0; s < 4; ++s) std::copy_n(blk[s].data(), blk_sz, v.data() + s * blk_sz);
            };
            auto unpack_block = [&](const Eigen::VectorXcd& v, TwoSiteBlock& blk) {
                for (int s = 0; s < 4; ++s) blk[s] = Eigen::Map<const Eigen::MatrixXcd>(v.data() + s * blk_sz, dl, dr);
            };
            auto project_pin = [&](TwoSiteBlock& blk) {
                if (k0_pin) {
                    blk[2].setZero();
                    blk[3].setZero();
                }
                if (k1_pin) {
                    blk[1].setZero();
                    blk[3].setZero();
                }
            };

            TwoSiteBlock p_th;
            Eigen::MatrixXcd tmp_lr(dl, dr);
            auto apply_matvec = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock th_in, th_out;
                unpack_block(vin, th_in);
                if (k0_pin || k1_pin) project_pin(th_in);
                for (int s = 0; s < 4; ++s) th_out[s] = Eigen::MatrixXcd::Zero(dl, dr);
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_weights[pc] == 0.0) continue;
                        apply_2q_pauli_block_(th_in, pc, p_th);
                        for (int s = 0; s < 4; ++s) th_out[s].noalias() += pure_weights[pc] * p_th[s];
                    }
                }
                for (const auto& [pc, r_sum] : right_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) th_out[s].noalias() += p_th[s] * r_sum;
                }
                for (const auto& [pc, l_sum] : left_collapsed) {
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) th_out[s].noalias() += l_sum * p_th[s];
                }
                for (int pc = 0; pc < 16; ++pc) {
                    if (gen_groups[pc].empty()) continue;
                    apply_2q_pauli_block_(th_in, pc, p_th);
                    for (const auto& gt : gen_groups[pc]) {
                        Eigen::Map<const Eigen::MatrixXcd> l_map(gt.L_ptr, dl, dl);
                        Eigen::Map<const Eigen::MatrixXcd> r_map(gt.R_ptr, dr, dr);
                        for (int s = 0; s < 4; ++s) {
                            tmp_lr.noalias() = l_map * p_th[s];
                            th_out[s].noalias() += gt.w * (tmp_lr * r_map);
                        }
                    }
                }
                if (k0_pin || k1_pin) project_pin(th_out);
                pack_block(th_out, vout);
            };

            TwoSiteBlock th_init;
            th_init[0].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][0];
            th_init[1].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][1];
            th_init[2].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][0];
            th_init[3].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][1];
            if (k0_pin || k1_pin) project_pin(th_init);

            Eigen::VectorXcd v0;
            pack_block(th_init, v0);
            if (v0.norm() < 1e-14) {
                v0.setOnes();
                if (k0_pin || k1_pin) {
                    unpack_block(v0, th_init);
                    project_pin(th_init);
                    pack_block(th_init, v0);
                }
            }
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
                int idx_min = 0;
                if (k0_pin || k1_pin) {
                    double best_ev = std::numeric_limits<double>::infinity();
                    for (int c = 0; c < vec_dim; ++c) {
                        TwoSiteBlock tb;
                        unpack_block(es.eigenvectors().col(c), tb);
                        project_pin(tb);
                        const double pn =
                            tb[0].squaredNorm() + tb[1].squaredNorm() + tb[2].squaredNorm() + tb[3].squaredNorm();
                        if (pn > 0.5 && es.eigenvalues()(c) < best_ev) {
                            best_ev = es.eigenvalues()(c);
                            idx_min = c;
                        }
                    }
                }
                cur_energy = es.eigenvalues()(idx_min);
                v_opt = es.eigenvectors().col(idx_min);
            } else {
                const int m_st = std::min(lanczos_iter, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(m_st, 0.0), be(m_st, 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_matvec(V.col(j), w);
                    if (j > 0) w.noalias() -= be[j - 1] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[j] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) {
                        Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                        w.noalias() -= V.leftCols(j + 1) * ov;
                    }
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[r];
                        for (int r = 0; r < j; ++r) {
                            tm(r, r + 1) = be[r];
                            tm(r + 1, r) = be[r];
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                        const double ce = ts.eigenvalues()(0);
                        const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                        if (bj < 1e-13 || (res < 1e-11 && std::abs(ce - pe) < 1e-11) || j == m_st - 1) {
                            cur_energy = ce;
                            Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                            v_opt.setZero();
                            for (int r = 0; r <= j; ++r) v_opt.noalias() += c0(r) * V.col(r);
                            v_opt.normalize();
                            break;
                        }
                        pe = ce;
                    }
                    if (j + 1 < m_st) {
                        be[j] = bj;
                        V.col(j + 1) = w / bj;
                    }
                }
            }

            TwoSiteBlock th_opt;
            unpack_block(v_opt, th_opt);
            if (k0_pin || k1_pin) project_pin(th_opt);

            if (allow_cl2) {
                int best_c = 0;
                double best_score = std::numeric_limits<double>::infinity();
                TwoSiteBlock best_blk = th_opt;
                Eigen::MatrixXcd mat_cut(2 * dl, 2 * dr);
                Eigen::MatrixXcd gram;

                for (size_t ci = 0; ci < cl2_cosets.size(); ++ci) {
                    TwoSiteBlock cand;
                    if (ci == 0) {
                        cand = th_opt;
                    } else {
                        const Eigen::Matrix4cd& ud = cl2_cosets[ci].u_dag;
                        for (int s = 0; s < 4; ++s) {
                            cand[s] = ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] +
                                      ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
                        }
                    }
                    mat_cut.topLeftCorner(dl, dr) = cand[0];
                    mat_cut.topRightCorner(dl, dr) = cand[1];
                    mat_cut.bottomLeftCorner(dl, dr) = cand[2];
                    mat_cut.bottomRightCorner(dl, dr) = cand[3];
                    if (2 * dl <= 2 * dr) {
                        gram.noalias() = mat_cut * mat_cut.adjoint();
                    } else {
                        gram.noalias() = mat_cut.adjoint() * mat_cut;
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(gram, Eigen::EigenvaluesOnly);
                    const auto& ev = gs.eigenvalues();
                    const int n_ev = static_cast<int>(ev.size());
                    double tot = 0.0;
                    for (int i = 0; i < n_ev; ++i) tot += std::max(0.0, ev(i));
                    if (tot <= 0.0) continue;
                    double s_vn = 0.0, trunc_err = 0.0;
                    for (int rk_i = 0; rk_i < n_ev; ++rk_i) {
                        const double pv = std::max(0.0, ev(n_ev - 1 - rk_i)) / tot;
                        if (pv > 1e-15) s_vn -= pv * std::log(pv);
                        if (rk_i >= chi_max) trunc_err += pv;
                    }
                    const double score = 1000.0 * trunc_err + s_vn;
                    if (ci == 0) {
                        best_score = score;
                    } else if (score < best_score - 1e-9) {
                        best_score = score;
                        best_c = static_cast<int>(ci);
                        best_blk = std::move(cand);
                    }
                }
                if (best_c != 0) {
                    th_opt = std::move(best_blk);
                    const int q_map[2] = {k, k + 1};
                    std::vector<CliffordGateOp> remapped;
                    remapped.reserve(cl2_cosets[best_c].gates.size());
                    for (const auto& g : cl2_cosets[best_c].gates) {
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
            const bool pin_sw0 = lieb_warmup && (sw == 0);
            const bool allow_cl2 = allow_clifford_moves && (!pin_sw0) && (sw < total_sweeps - n_polish);
            for (int k = 0; k < P_ - 1; ++k) solve_and_update_bond(k, true, pin_sw0, allow_cl2);
            for (int k = P_ - 2; k >= 0; --k) solve_and_update_bond(k, false, pin_sw0, allow_cl2);
            sweep_e_hist.push_back(cur_energy);
            if (sw >= 2 && !allow_cl2 && std::abs(cur_energy - prev_energy) < tol) break;
            prev_energy = cur_energy;
        }

        // Evaluate exact post-truncation Rayleigh-Ritz variational energy <Phi_MPS | H_eff | Phi_MPS>
        cur_energy = measure_table_mps_(h_eff, {}, tensors).sum();

        JKGammaObservablesCpp obs;
        obs.energy = cur_energy;
        obs.energy_per_spin = cur_energy / static_cast<double>(P_);
        obs.sweep_energies = Eigen::Map<const Eigen::VectorXd>(sweep_e_hist.data(), sweep_e_hist.size());
        obs.bond_entropies = bond_entropies;
        obs.half_cut_entropy = bond_entropies(P_ / 2 - 1);
        obs.max_entropy = bond_entropies.maxCoeff();
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) {
            max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        }
        obs.max_bond_dim_used = max_bd;

        populate_correlation_summary_(
            obs,
            measure_table_mps_(s1_table_, clifford_gates, tensors),
            measure_table_mps_(s2_table_, clifford_gates, tensors),
            measure_table_mps_(plaq_table_, clifford_gates, tensors),
            measure_table_mps_(plaq_pair_table_, clifford_gates, tensors)
        );

        out_inc->energy = obs.energy;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);

        if (compute_variance || compute_gap || compute_magic) {
            finalize_expensive_post_observables_(
                *out_inc, chi_max, n_sweeps, lanczos_iter, seed + 7777ULL,
                compute_variance, compute_gap, compute_magic, magic_samples
            );
        }
    }
};

}  // namespace equipoise
