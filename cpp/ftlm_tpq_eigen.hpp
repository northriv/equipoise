// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// ftlm_tpq_eigen.hpp — Unified Multi-Core C++20 + Eigen + kamestm Engine for:
//   1. General Spin-1/2 & Spin-1 Prelovsek-Bonca Two-Krylov Kubo Finite-Temperature Lanczos
//      (`run_ftlm_spin_cpp`), with deterministic low-eigenstate deflation, exact P-Q Van Vleck
//      cross-block (`[H, M_a] != 0` safe at `T -> 0`), Leave-One-Out Jackknife 1-sigma error bars,
//      thread-count invariance (`0 ULP` across 1..N threads), and live `StmRunHandleCpp` telemetry.
//   2. O(D)-Memory Canonical & Microcanonical Thermal Pure Quantum States (`run_tpq_spin_cpp`):
//      - `cTPQ` [Sugiura & Shimizu, Phys. Rev. Lett. 111, 010401 (2013)]: Bessel-Chebyshev
//        imaginary-time cooling `|\beta_j> = exp(-\beta_j H / 2) |0>` paired with **forward-mode
//        tangent Chebyshev Kubo propagation** `|\partial_\gamma \beta_j>` yielding exact linear-response
//        Kubo susceptibilities `\chi_{ab}^{Kubo}(T)` (zero finite-difference step bias, exact `T -> 0`
//        Van Vleck plateau, and strictly `O(D)` vector memory up to `P <= 24`).
//      - `mTPQ` [Sugiura & Shimizu, Phys. Rev. Lett. 108, 240401 (2012)]: 2-vector microcanonical
//        recursion `|k + 1> = (E_top - H) |k>` + exact positive-series Legendre canonical transform
//        for automatic finite-size ensemble-equivalence auditing (`cTPQ` vs `mTPQ`).
//   3. Multi-Sector `U(1)_{S^z}` Hybrid Exact + `cTPQ` Frustrated Spin Thermodynamics
//      (`run_tpq_u1_sz_sectors_cpp`).
//   4. Canonical-Doping `(N_up, N_dn)` Kronecker Fermion `cTPQ` & `mTPQ` Engine
//      (`run_tpq_fermion_sector_cpp`), evaluating finite-temperature `U(T)`, `C_v(T)`, `S_canon(T)`,
//      double occupancy `d(T)`, spin correlations `<S_u . S_v>_T`, and ensemble-1RDM-Wick-subtracted
//      connected superconducting pair correlations `P^{conn}(T)` (`P^{conn}(T) == 0` at `U = V = J = 0`).
//   5. O(D)-Memory Two-Vector Bessel-Chebyshev Real-Time Symmetric Wightman `cTPQ` Dynamics
//      (`run_tpq_realtime_dynamics_cpp`), producing exact KMS-compliant `G^W_{ja, r0 b}(t; T)`
//      without thermal energy-variance broadening artifacts.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "camps_eigen.hpp"

namespace equipoise {

namespace ftlm_tpq_detail {

using cd = std::complex<double>;
using VecCd = Eigen::VectorXcd;
using MatCd = Eigen::MatrixXcd;
using RowMajorMatd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMajorMatcd = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMevToJ = 1.602176634e-22;
constexpr double kKbJPerK = 1.380649e-23;
constexpr double kNaPerMol = 6.02214076e23;
constexpr double kMubJPerT = 9.2740100783e-24;
constexpr double kKbMeVPerK = kKbJPerK / kMevToJ;
constexpr double kRGasJPerMolK = kNaPerMol * kKbJPerK;
constexpr double kChiIonMeVToEmuPerMol = kNaPerMol * (0.1 * (kMubJPerT * kMubJPerT) / kMevToJ);

inline double expm1c_neg(double neg_x) noexcept {
    if (neg_x >= -1.0e-9) {
        return 1.0 + 0.5 * neg_x + (neg_x * neg_x) / 6.0;
    }
    if (neg_x < -700.0) {
        return 1.0 / (-neg_x);
    }
    return -std::expm1(neg_x) / (-neg_x);
}

struct SplitMix64Rng {
    uint64_t state;
    explicit SplitMix64Rng(uint64_t seed) noexcept : state(seed) {}

    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline double next_uniform_open01() noexcept {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    inline std::pair<double, double> next_normal_pair() noexcept {
        const double u1 = std::max(1.0e-300, next_uniform_open01());
        const double u2 = (static_cast<double>(next_u64() >> 11)) * ((2.0 * kPi) / 9007199254740992.0);
        const double r = std::sqrt(-2.0 * std::log(u1));
        return {r * std::cos(u2), r * std::sin(u2)};
    }

    inline cd next_complex_std_normal() noexcept {
        // Matches `rng.standard_normal() + 1j * rng.standard_normal()` covariance (`E[|z|^2] = 2`)
        const auto [g1, g2] = next_normal_pair();
        return cd(g1, g2);
    }
};

inline uint64_t derive_stream_seed(uint64_t base_seed, uint64_t tag, uint64_t index) noexcept {
    SplitMix64Rng mix(base_seed ^ (tag * 0xD1B54A32D192ED03ULL) ^ ((index + 1ULL) * 0x9E3779B97F4A7C15ULL));
    return mix.next_u64();
}

// Portable 16-digit Miller downward recurrence for exponentially scaled Modified Bessel
// `tilde_I_n(alpha) = exp(-alpha) * I_n(alpha)` (`alpha >= 0`, `n = 0 .. max_order`),
// normalized by the strictly positive identity `I_0(alpha) + 2 sum_{n >= 1} I_n(alpha) == exp(alpha)`.
inline std::vector<double> scaled_bessel_i_series(double alpha, double tol = 1.0e-15) {
    if (alpha <= 1.0e-15) {
        return {1.0};
    }
    const int n_start = std::max(44, static_cast<int>(std::ceil(alpha)) + 36);
    std::vector<double> b(static_cast<std::size_t>(n_start + 2), 0.0);
    b[static_cast<std::size_t>(n_start)] = 1.0;
    for (int n = n_start; n >= 1; --n) {
        b[static_cast<std::size_t>(n - 1)] =
            (2.0 * static_cast<double>(n) / alpha) * b[static_cast<std::size_t>(n)] +
            b[static_cast<std::size_t>(n + 1)];
        if (b[static_cast<std::size_t>(n - 1)] > 1.0e120) {
            for (int k = n - 1; k <= n_start; ++k) {
                b[static_cast<std::size_t>(k)] *= 1.0e-120;
            }
        }
    }
    double norm_sum = b[0];
    for (int n = 1; n <= n_start; ++n) {
        norm_sum += 2.0 * b[static_cast<std::size_t>(n)];
    }
    int m_keep = 0;
    std::vector<double> out(static_cast<std::size_t>(n_start + 1), 0.0);
    for (int n = 0; n <= n_start; ++n) {
        out[static_cast<std::size_t>(n)] = b[static_cast<std::size_t>(n)] / norm_sum;
        if (2.0 * out[static_cast<std::size_t>(n)] >= tol) {
            m_keep = n;
        }
    }
    out.resize(static_cast<std::size_t>(m_keep + 1));
    return out;
}

// Portable 16-digit Miller downward recurrence for Bessel `J_n(z)` (`0 <= z <= 2.2`),
// normalized by the strictly positive Abramowitz & Stegun (9.1.46) sum `J_0(z) + 2 sum_{k >= 1} J_{2k}(z) == 1`.
inline std::vector<double> bessel_j_series_small_z(double z, double tol = 1.0e-15) {
    if (z <= 1.0e-15) {
        return {1.0};
    }
    const int n_start = std::max(44, static_cast<int>(std::ceil(z)) + 36);
    std::vector<double> b(static_cast<std::size_t>(n_start + 2), 0.0);
    b[static_cast<std::size_t>(n_start)] = 1.0;
    for (int n = n_start; n >= 1; --n) {
        b[static_cast<std::size_t>(n - 1)] =
            (2.0 * static_cast<double>(n) / z) * b[static_cast<std::size_t>(n)] -
            b[static_cast<std::size_t>(n + 1)];
        if (std::abs(b[static_cast<std::size_t>(n - 1)]) > 1.0e120) {
            for (int k = n - 1; k <= n_start; ++k) {
                b[static_cast<std::size_t>(k)] *= 1.0e-120;
            }
        }
    }
    double norm_sum = b[0];
    for (int n = 2; n <= n_start; n += 2) {
        norm_sum += 2.0 * b[static_cast<std::size_t>(n)];
    }
    int m_keep = 0;
    std::vector<double> out(static_cast<std::size_t>(n_start + 1), 0.0);
    for (int n = 0; n <= n_start; ++n) {
        out[static_cast<std::size_t>(n)] = b[static_cast<std::size_t>(n)] / norm_sum;
        if (2.0 * std::abs(out[static_cast<std::size_t>(n)]) >= tol) {
            m_keep = n;
        }
    }
    out.resize(static_cast<std::size_t>(m_keep + 1));
    return out;
}

// ============================================================================
// 1. Matrix-Free Operators: x_mask-Coalesced Bit-Packed Pauli (`P <= 24`) & Spin-1 (`L <= 13`)
// ============================================================================

struct CoalescedPauliGroup {
    uint64_t x_mask = 0ULL;
    struct Term {
        uint64_t z_mask = 0ULL;
        cd coeff = cd(0.0, 0.0);  // includes (-i)^{popcount(x & z)} phase!
    };
    std::vector<Term> terms;
};

class FastPauliSpinHalfOpCpp {
public:
    FastPauliSpinHalfOpCpp() = default;

    explicit FastPauliSpinHalfOpCpp(const BitPackedPauliSumCpp& tab, double scale = 1.0)
        : num_qubits_(tab.num_qubits),
          dim_(int64_t{1} << static_cast<unsigned>(tab.num_qubits)) {
        if (num_qubits_ < 1 || num_qubits_ > 24) {
            throw std::invalid_argument("FastPauliSpinHalfOpCpp requires 1 <= P <= 24 qubits.");
        }
        std::unordered_map<uint64_t, std::size_t> x_to_grp;
        for (int r = 0; r < tab.num_terms; ++r) {
            const double w = scale * tab.signed_weight(r);
            if (std::abs(w) <= 1.0e-16) continue;
            const uint64_t xm = tab.x_words[static_cast<std::size_t>(r)][0];
            const uint64_t zm = tab.z_words[static_cast<std::size_t>(r)][0];
            const int ny = std::popcount(xm & zm);
            // Action on computational basis state |b>:
            //   X_j |b_j> = |b_j ^ 1>
            //   Z_j |b_j> = (-1)^{b_j} |b_j>
            //   Y_j |b_j> = i (-1)^{b_j} |b_j ^ 1>
            // Hence P |b> = (i)^{ny} (-1)^{popcount(b & zm)} |b ^ xm>!
            cd phase_i(1.0, 0.0);
            if ((ny & 3) == 1) phase_i = cd(0.0, 1.0);
            else if ((ny & 3) == 2) phase_i = cd(-1.0, 0.0);
            else if ((ny & 3) == 3) phase_i = cd(0.0, -1.0);
            const cd c_val = w * phase_i;

            if (xm == 0ULL) {
                diag_terms_.push_back({zm, std::real(c_val)});
            } else {
                auto it = x_to_grp.find(xm);
                if (it == x_to_grp.end()) {
                    const std::size_t gi = off_groups_.size();
                    x_to_grp.emplace(xm, gi);
                    off_groups_.push_back(CoalescedPauliGroup{xm, {{zm, c_val}}});
                } else {
                    off_groups_[it->second].terms.push_back({zm, c_val});
                }
            }
        }
        // Precompute dense real diagonal `diag_vec_` when `dim_ <= 4,194,304` (`P <= 22`, <= 32 MB)
        if (!diag_terms_.empty() && dim_ <= (int64_t{1} << 22)) {
            has_precomputed_diag_ = true;
            diag_vec_.resize(static_cast<Eigen::Index>(dim_));
            const int64_t flops = dim_ * static_cast<int64_t>(diag_terms_.size()) * 4;
            parallel_for_persistent_chunks(
                static_cast<std::size_t>(dim_),
                std::size_t{1024},
                flops,
                int64_t{262144},
                [&](std::size_t b0, std::size_t b1, std::size_t, std::size_t) {
                    for (std::size_t b = b0; b < b1; ++b) {
                        const uint64_t ub = static_cast<uint64_t>(b);
                        double acc = 0.0;
                        for (const auto& dt : diag_terms_) {
                            const double sgn = (std::popcount(ub & dt.first) & 1) ? -1.0 : 1.0;
                            acc += sgn * dt.second;
                        }
                        diag_vec_(static_cast<Eigen::Index>(b)) = acc;
                    }
                }
            );
        }
    }

    int num_qubits() const noexcept { return num_qubits_; }
    int64_t dim() const noexcept { return dim_; }

    void apply(const VecCd& psi, VecCd& out) const {
        out.resize(static_cast<Eigen::Index>(dim_));
        const cd* src = psi.data();
        cd* dst = out.data();
        const int64_t n_off_terms = total_off_terms_();
        const int64_t flops = dim_ * (2 + 8 * std::max<int64_t>(1, n_off_terms));

        parallel_for_persistent_chunks(
            static_cast<std::size_t>(dim_),
            std::size_t{1024},
            flops,
            int64_t{262144},
            [&](std::size_t b0, std::size_t b1, std::size_t, std::size_t) {
                for (std::size_t b = b0; b < b1; ++b) {
                    const uint64_t ub = static_cast<uint64_t>(b);
                    cd acc(0.0, 0.0);
                    if (has_precomputed_diag_) {
                        acc = diag_vec_(static_cast<Eigen::Index>(b)) * src[b];
                    } else if (!diag_terms_.empty()) {
                        double d_val = 0.0;
                        for (const auto& dt : diag_terms_) {
                            d_val += ((std::popcount(ub & dt.first) & 1) ? -dt.second : dt.second);
                        }
                        acc = d_val * src[b];
                    }
                    // Destination-gather `<b | P | b ^ xm> = <b ^ xm | P^dag | b>*`; since P is Hermitian:
                    // `(P psi)[b] = sum_P <b | P | b ^ xm> psi[b ^ xm]`, where `P |b ^ xm> = i^{ny} (-1)^{pop((b ^ xm) & zm)} |b>`!
                    for (const auto& grp : off_groups_) {
                        const uint64_t src_b = ub ^ grp.x_mask;
                        const cd v_src = src[static_cast<std::size_t>(src_b)];
                        cd g_coeff(0.0, 0.0);
                        for (const auto& tm : grp.terms) {
                            if (std::popcount(src_b & tm.z_mask) & 1) {
                                g_coeff -= tm.coeff;
                            } else {
                                g_coeff += tm.coeff;
                            }
                        }
                        acc += g_coeff * v_src;
                    }
                    dst[b] = acc;
                }
            }
        );
    }

    double expectation_real(const VecCd& psi) const {
        const cd* src = psi.data();
        const std::size_t n_d = static_cast<std::size_t>(dim_);
        double acc_tot = 0.0;
        for (std::size_t b = 0; b < n_d; ++b) {
            const uint64_t ub = static_cast<uint64_t>(b);
            const cd vb_conj = std::conj(src[b]);
            if (has_precomputed_diag_) {
                acc_tot += diag_vec_(static_cast<Eigen::Index>(b)) * std::norm(src[b]);
            } else if (!diag_terms_.empty()) {
                double dv = 0.0;
                for (const auto& dt : diag_terms_) {
                    dv += ((std::popcount(ub & dt.first) & 1) ? -dt.second : dt.second);
                }
                acc_tot += dv * std::norm(src[b]);
            }
            for (const auto& grp : off_groups_) {
                const uint64_t src_b = ub ^ grp.x_mask;
                cd g_coeff(0.0, 0.0);
                for (const auto& tm : grp.terms) {
                    if (std::popcount(src_b & tm.z_mask) & 1) {
                        g_coeff -= tm.coeff;
                    } else {
                        g_coeff += tm.coeff;
                    }
                }
                acc_tot += std::real(vb_conj * g_coeff * src[static_cast<std::size_t>(src_b)]);
            }
        }
        return acc_tot;
    }

    MatCd build_dense() const {
        if (dim_ > 4096) {
            throw std::invalid_argument("Dense matrix construction is limited to dim <= 4096.");
        }
        MatCd h = MatCd::Zero(static_cast<Eigen::Index>(dim_), static_cast<Eigen::Index>(dim_));
        for (int64_t col = 0; col < dim_; ++col) {
            const uint64_t uc = static_cast<uint64_t>(col);
            if (has_precomputed_diag_) {
                h(static_cast<Eigen::Index>(col), static_cast<Eigen::Index>(col)) +=
                    cd(diag_vec_(static_cast<Eigen::Index>(col)), 0.0);
            } else {
                double dv = 0.0;
                for (const auto& dt : diag_terms_) {
                    dv += ((std::popcount(uc & dt.first) & 1) ? -dt.second : dt.second);
                }
                h(static_cast<Eigen::Index>(col), static_cast<Eigen::Index>(col)) += cd(dv, 0.0);
            }
            for (const auto& grp : off_groups_) {
                const uint64_t row = uc ^ grp.x_mask;
                cd g_coeff(0.0, 0.0);
                for (const auto& tm : grp.terms) {
                    if (std::popcount(uc & tm.z_mask) & 1) {
                        g_coeff -= tm.coeff;
                    } else {
                        g_coeff += tm.coeff;
                    }
                }
                h(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col)) += g_coeff;
            }
        }
        return 0.5 * (h + h.adjoint());
    }

private:
    int64_t total_off_terms_() const noexcept {
        int64_t c = 0;
        for (const auto& g : off_groups_) c += static_cast<int64_t>(g.terms.size());
        return c;
    }

    int num_qubits_ = 0;
    int64_t dim_ = 0;
    std::vector<std::pair<uint64_t, double>> diag_terms_;
    bool has_precomputed_diag_ = false;
    Eigen::VectorXd diag_vec_;
    std::vector<CoalescedPauliGroup> off_groups_;
};

class FastSpin1ChainOpCpp {
public:
    FastSpin1ChainOpCpp(
        int n_active,
        const Eigen::Matrix3cd& h1_loc,
        const Eigen::Matrix<cd, 9, 9>& h2_bond,
        std::vector<std::pair<int, int>> bonds,
        std::array<Eigen::Matrix3cd, 3> m_ops_3x3
    )
        : n_act_(n_active),
          h1_loc_(h1_loc),
          has_h1_(h1_loc.norm() > 1.0e-15),
          h2_bond_(h2_bond),
          bonds_(std::move(bonds)),
          m_ops_(std::move(m_ops_3x3)) {
        if (n_act_ < 1 || n_act_ > 13) {
            throw std::invalid_argument("FastSpin1ChainOpCpp requires 1 <= L_active <= 13.");
        }
        pow3_.resize(static_cast<std::size_t>(n_act_ + 1), 1);
        for (int i = 1; i <= n_act_; ++i) {
            pow3_[static_cast<std::size_t>(i)] = 3 * pow3_[static_cast<std::size_t>(i - 1)];
        }
        dim_ = pow3_[static_cast<std::size_t>(n_act_)];
        // Transpose site legs of h2_bond for wrap-around `p2 < p1` bonds
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                for (int c = 0; c < 3; ++c) {
                    for (int d = 0; d < 3; ++d) {
                        h2_bond_swapped_(3 * b + a, 3 * d + c) = h2_bond_(3 * a + b, 3 * c + d);
                    }
                }
            }
        }
    }

    int64_t dim() const noexcept { return dim_; }
    int num_sites() const noexcept { return n_act_; }

    void apply(const VecCd& psi, VecCd& out) const {
        if (has_h1_) {
            apply_1site_matrix_helper(n_act_, pow3_, h1_loc_, psi, out);
        } else {
            out.setZero(static_cast<Eigen::Index>(dim_));
        }
        const cd* src = psi.data();
        cd* dst = out.data();
        for (const auto& [raw_p1, raw_p2] : bonds_) {
            const bool swapped = (raw_p2 < raw_p1);
            const int p1 = swapped ? raw_p2 : raw_p1;
            const int p2 = swapped ? raw_p1 : raw_p2;
            const auto& h9 = swapped ? h2_bond_swapped_ : h2_bond_;

            const int64_t d_left = pow3_[static_cast<std::size_t>(p1)];
            const int64_t d_mid = pow3_[static_cast<std::size_t>(p2 - p1 - 1)];
            const int64_t d_right = pow3_[static_cast<std::size_t>(n_act_ - 1 - p2)];
            const int64_t st_p2 = d_right;
            const int64_t st_mid = 3 * d_right;
            const int64_t st_p1 = d_mid * st_mid;
            const int64_t st_left = 3 * st_p1;

            for (int64_t l = 0; l < d_left; ++l) {
                for (int64_t m = 0; m < d_mid; ++m) {
                    const int64_t base_lm = l * st_left + m * st_mid;
                    for (int64_t r = 0; r < d_right; ++r) {
                        std::array<cd, 9> vin{};
                        for (int c1 = 0; c1 < 3; ++c1) {
                            for (int c2 = 0; c2 < 3; ++c2) {
                                vin[static_cast<std::size_t>(3 * c1 + c2)] =
                                    src[base_lm + c1 * st_p1 + c2 * st_p2 + r];
                            }
                        }
                        for (int a1 = 0; a1 < 3; ++a1) {
                            for (int a2 = 0; a2 < 3; ++a2) {
                                const int row = 3 * a1 + a2;
                                cd acc(0.0, 0.0);
                                for (int col = 0; col < 9; ++col) {
                                    acc += h9(row, col) * vin[static_cast<std::size_t>(col)];
                                }
                                dst[base_lm + a1 * st_p1 + a2 * st_p2 + r] += acc;
                            }
                        }
                    }
                }
            }
        }
    }

    void apply_moment(int alpha, const VecCd& psi, VecCd& out) const {
        apply_1site_matrix_helper(n_act_, pow3_, m_ops_[static_cast<std::size_t>(alpha)], psi, out);
    }

    MatCd build_dense() const {
        if (dim_ > 4096) {
            throw std::invalid_argument("Dense Spin-1 matrix construction limited to dim <= 4096.");
        }
        MatCd h(static_cast<Eigen::Index>(dim_), static_cast<Eigen::Index>(dim_));
        VecCd e_col = VecCd::Zero(static_cast<Eigen::Index>(dim_));
        VecCd hv;
        for (int64_t j = 0; j < dim_; ++j) {
            e_col(static_cast<Eigen::Index>(j)) = cd(1.0, 0.0);
            apply(e_col, hv);
            h.col(static_cast<Eigen::Index>(j)) = hv;
            e_col(static_cast<Eigen::Index>(j)) = cd(0.0, 0.0);
        }
        return 0.5 * (h + h.adjoint());
    }

private:
    static void apply_1site_matrix_helper(
        int n_act,
        const std::vector<int64_t>& pow3,
        const Eigen::Matrix3cd& op3,
        const VecCd& psi,
        VecCd& out
    ) {
        const int64_t dim = pow3[static_cast<std::size_t>(n_act)];
        out.setZero(static_cast<Eigen::Index>(dim));
        const cd* src = psi.data();
        cd* dst = out.data();
        for (int pos = 0; pos < n_act; ++pos) {
            const int64_t dl = pow3[static_cast<std::size_t>(pos)];
            const int64_t dr = pow3[static_cast<std::size_t>(n_act - 1 - pos)];
            const int64_t stride_l = 3 * dr;
            for (int64_t l = 0; l < dl; ++l) {
                const int64_t base = l * stride_l;
                for (int64_t r = 0; r < dr; ++r) {
                    const cd v0 = src[base + r];
                    const cd v1 = src[base + dr + r];
                    const cd v2 = src[base + 2 * dr + r];
                    dst[base + r] += op3(0, 0) * v0 + op3(0, 1) * v1 + op3(0, 2) * v2;
                    dst[base + dr + r] += op3(1, 0) * v0 + op3(1, 1) * v1 + op3(1, 2) * v2;
                    dst[base + 2 * dr + r] += op3(2, 0) * v0 + op3(2, 1) * v1 + op3(2, 2) * v2;
                }
            }
        }
    }

    int n_act_ = 0;
    int64_t dim_ = 0;
    std::vector<int64_t> pow3_;
    Eigen::Matrix3cd h1_loc_;
    bool has_h1_ = false;
    Eigen::Matrix<cd, 9, 9> h2_bond_;
    Eigen::Matrix<cd, 9, 9> h2_bond_swapped_;
    std::vector<std::pair<int, int>> bonds_;
    std::array<Eigen::Matrix3cd, 3> m_ops_;
};

// Polymorphic thin adapter unifying Spin-1/2 and Spin-1 full-space operators
struct GenericSpinSystemOps {
    bool is_spin1 = false;
    int num_sites = 0;
    int64_t dim = 0;
    FastPauliSpinHalfOpCpp pauli_h;
    std::array<FastPauliSpinHalfOpCpp, 3> pauli_m;
    std::unique_ptr<FastSpin1ChainOpCpp> spin1_op;

    void apply_h(const VecCd& psi, VecCd& out) const {
        if (is_spin1) spin1_op->apply(psi, out);
        else pauli_h.apply(psi, out);
    }

    void apply_m(int alpha, const VecCd& psi, VecCd& out) const {
        if (is_spin1) spin1_op->apply_moment(alpha, psi, out);
        else pauli_m[static_cast<std::size_t>(alpha)].apply(psi, out);
    }

    MatCd build_dense() const {
        if (is_spin1) return spin1_op->build_dense();
        return pauli_h.build_dense();
    }
};

// ============================================================================
// 2. Shared Krylov Helpers: Spectral Bounds, Low-Subspace Deflation, Full-Reorth Lanczos & Jackknife
// ============================================================================

template <typename ApplyHFn>
inline std::pair<double, double> estimate_spectral_bounds_3term(
    ApplyHFn&& apply_h,
    int64_t dim,
    uint64_t seed,
    int n_steps = 32
) {
    if (dim <= 1) {
        VecCd e0 = VecCd::Ones(1);
        VecCd he0;
        apply_h(e0, he0);
        const double v = std::real(he0(0));
        return {v - 0.5, v + 0.5};
    }
    SplitMix64Rng rng(derive_stream_seed(seed, 0x51EC7A1ULL, 0ULL));
    VecCd q_prev = VecCd::Zero(static_cast<Eigen::Index>(dim));
    VecCd q_cur(static_cast<Eigen::Index>(dim));
    for (int64_t i = 0; i < dim; ++i) {
        q_cur(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
    }
    q_cur /= std::max(1.0e-30, q_cur.norm());

    std::vector<double> alphas;
    std::vector<double> betas;
    const int m_lim = static_cast<int>(std::min<int64_t>(n_steps, dim));
    VecCd w;
    double beta_prev = 0.0;
    for (int step = 0; step < m_lim; ++step) {
        apply_h(q_cur, w);
        if (step > 0) {
            w.noalias() -= beta_prev * q_prev;
        }
        const double a_k = std::real(q_cur.dot(w));
        alphas.push_back(a_k);
        if (step == m_lim - 1) break;
        w.noalias() -= a_k * q_cur;
        const double b_k = w.norm();
        if (b_k <= 1.0e-12) break;
        betas.push_back(b_k);
        q_prev.swap(q_cur);
        q_cur = w / b_k;
        beta_prev = b_k;
    }

    const int k_act = static_cast<int>(alphas.size());
    Eigen::VectorXd diag_a = Eigen::Map<const Eigen::VectorXd>(alphas.data(), k_act);
    Eigen::VectorXd sub_b = Eigen::VectorXd::Zero(std::max(0, k_act - 1));
    for (int i = 0; i + 1 < k_act; ++i) sub_b(i) = betas[static_cast<std::size_t>(i)];

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    es.computeFromTridiagonal(diag_a, sub_b, Eigen::EigenvaluesOnly);
    const double l_min = es.eigenvalues()(0);
    const double l_max = es.eigenvalues()(k_act - 1);
    const double b_tail = betas.empty() ? 0.0 : betas.back();
    const double raw_span = std::max(0.0, l_max - l_min) + 2.0 * b_tail;
    const double scale_h = std::max(raw_span, std::max(1.0e-6 * std::max(std::abs(l_min), std::abs(l_max)), 1.0e-12));
    const double margin = 0.20 * scale_h;
    // Gershgorin + scale-relative 20% safety margin guarantees strict containment `spec(H) \subset (e_lo, e_hi)`
    return {l_min - b_tail - margin, l_max + b_tail + margin};
}

inline void project_out_deflated_twice(const MatCd* v_deflate, VecCd& v) {
    if (v_deflate == nullptr || v_deflate->cols() == 0) return;
    VecCd ov = v_deflate->adjoint() * v;
    v.noalias() -= (*v_deflate) * ov;
    ov.noalias() = v_deflate->adjoint() * v;
    v.noalias() -= (*v_deflate) * ov;
}

struct LanczosRitzCpp {
    double beta0 = 0.0;
    Eigen::VectorXd ritz_energies;
    MatCd q_basis;          // D x m
    Eigen::MatrixXd u_tri;  // m x m
};

template <typename ApplyHFn>
inline LanczosRitzCpp lanczos_ritz_decomposition_cpp(
    ApplyHFn&& apply_h,
    const VecCd& v_start,
    int n_krylov,
    const MatCd* v_deflate = nullptr
) {
    LanczosRitzCpp res;
    const Eigen::Index dim = v_start.size();
    VecCd v0 = v_start;
    project_out_deflated_twice(v_deflate, v0);
    res.beta0 = v0.norm();
    const int k_def = (v_deflate != nullptr) ? static_cast<int>(v_deflate->cols()) : 0;
    const int m_max = std::min(n_krylov, static_cast<int>(dim) - k_def);
    if (res.beta0 <= 1.0e-14 || m_max <= 0) {
        return res;
    }

    MatCd q_mat(dim, m_max);
    q_mat.col(0) = v0 / res.beta0;
    std::vector<double> alphas;
    std::vector<double> betas;
    alphas.reserve(static_cast<std::size_t>(m_max));
    betas.reserve(static_cast<std::size_t>(m_max));

    VecCd w;
    int m_act = 0;
    for (int step = 0; step < m_max; ++step) {
        apply_h(q_mat.col(step), w);
        if (k_def > 0) {
            VecCd ov = v_deflate->adjoint() * w;
            w.noalias() -= (*v_deflate) * ov;
        }
        const double alpha = std::real(q_mat.col(step).dot(w));
        alphas.push_back(alpha);
        m_act = step + 1;
        if (step == m_max - 1) break;

        auto q_cur_blk = q_mat.leftCols(m_act);
        VecCd c1 = q_cur_blk.adjoint() * w;
        w.noalias() -= q_cur_blk * c1;
        project_out_deflated_twice(v_deflate, w);
        VecCd c2 = q_cur_blk.adjoint() * w;
        w.noalias() -= q_cur_blk * c2;

        const double beta_nxt = w.norm();
        if (beta_nxt <= 1.0e-13) break;
        betas.push_back(beta_nxt);
        q_mat.col(step + 1) = w / beta_nxt;
    }

    Eigen::VectorXd diag_a = Eigen::Map<const Eigen::VectorXd>(alphas.data(), m_act);
    Eigen::VectorXd sub_b = Eigen::VectorXd::Zero(std::max(0, m_act - 1));
    for (int i = 0; i + 1 < m_act; ++i) sub_b(i) = betas[static_cast<std::size_t>(i)];

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    es.computeFromTridiagonal(diag_a, sub_b, Eigen::ComputeEigenvectors);
    res.ritz_energies = es.eigenvalues();
    res.u_tri = es.eigenvectors();
    res.q_basis = q_mat.leftCols(m_act);
    return res;
}

template <typename ApplyHFn>
inline std::pair<Eigen::VectorXd, MatCd> deflate_low_eigenstates_cpp(
    ApplyHFn&& apply_h,
    int64_t dim_i64,
    int n_deflate,
    uint64_t seed,
    double residual_tol = 1.0e-5
) {
    const int dim = static_cast<int>(dim_i64);
    const int k_req = std::min(n_deflate, dim / 2);
    if (k_req <= 0 || dim <= 16) {
        return {Eigen::VectorXd(), MatCd(dim, 0)};
    }

    const int b_blk = std::min(std::max(4, k_req + 2), dim / 2);
    const int n_steps = std::min(14, std::max(10, (dim + b_blk - 1) / b_blk));
    SplitMix64Rng rng(derive_stream_seed(seed, 0xDEF1A7EULL, 0ULL));
    MatCd g0(dim, b_blk);
    for (int c = 0; c < b_blk; ++c) {
        for (int r = 0; r < dim; ++r) {
            g0(r, c) = rng.next_complex_std_normal();
        }
    }
    Eigen::HouseholderQR<MatCd> qr0(g0);
    MatCd v_seed = qr0.householderQ() * MatCd::Identity(dim, b_blk);

    Eigen::VectorXd ew_cand;
    MatCd psi_cand(dim, 0);
    MatCd hq_cand(dim, 0);

    for (int round = 0; round < 2; ++round) {
        std::vector<MatCd> q_blocks = {v_seed};
        std::vector<MatCd> hq_blocks;
        int total_cols = static_cast<int>(v_seed.cols());

        for (int step = 0; step < n_steps; ++step) {
            const MatCd& q_cur = q_blocks.back();
            MatCd hq_cur(dim, q_cur.cols());
            VecCd tmp_col;
            for (Eigen::Index c = 0; c < q_cur.cols(); ++c) {
                apply_h(VecCd(q_cur.col(c)), tmp_col);
                hq_cur.col(c) = tmp_col;
            }
            hq_blocks.push_back(hq_cur);
            if (step == n_steps - 1) break;

            MatCd q_all(dim, total_cols);
            int off = 0;
            for (const auto& qb : q_blocks) {
                q_all.middleCols(off, qb.cols()) = qb;
                off += static_cast<int>(qb.cols());
            }
            MatCd w = hq_cur - q_all * (q_all.adjoint() * hq_cur);
            w -= q_all * (q_all.adjoint() * w);

            Eigen::JacobiSVD<MatCd> svd(w, Eigen::ComputeThinU);
            const auto& sv = svd.singularValues();
            std::vector<int> keep;
            for (Eigen::Index c = 0; c < sv.size(); ++c) {
                if (sv(c) > 1.0e-12) keep.push_back(static_cast<int>(c));
            }
            if (keep.empty() || total_cols >= dim) break;
            MatCd q_nxt(dim, static_cast<Eigen::Index>(keep.size()));
            for (std::size_t i = 0; i < keep.size(); ++i) {
                q_nxt.col(static_cast<Eigen::Index>(i)) = svd.matrixU().col(keep[i]);
            }
            q_nxt -= q_all * (q_all.adjoint() * q_nxt);
            Eigen::HouseholderQR<MatCd> qrn(q_nxt);
            q_nxt = qrn.householderQ() * MatCd::Identity(dim, q_nxt.cols());
            total_cols += static_cast<int>(q_nxt.cols());
            q_blocks.push_back(std::move(q_nxt));
        }

        int tot_c = 0;
        for (const auto& qb : q_blocks) tot_c += static_cast<int>(qb.cols());
        MatCd q_tot(dim, tot_c);
        MatCd hq_tot(dim, tot_c);
        int off = 0;
        for (std::size_t bi = 0; bi < q_blocks.size(); ++bi) {
            const int bc = static_cast<int>(q_blocks[bi].cols());
            q_tot.middleCols(off, bc) = q_blocks[bi];
            hq_tot.middleCols(off, bc) = hq_blocks[bi];
            off += bc;
        }
        MatCd h_sub = q_tot.adjoint() * hq_tot;
        h_sub = 0.5 * (h_sub + h_sub.adjoint());
        Eigen::SelfAdjointEigenSolver<MatCd> es(h_sub);
        const int m_keep = std::min(b_blk, static_cast<int>(es.eigenvalues().size()));
        ew_cand = es.eigenvalues().head(m_keep);
        psi_cand = q_tot * es.eigenvectors().leftCols(m_keep);
        hq_cand = hq_tot * es.eigenvectors().leftCols(m_keep);
        v_seed = psi_cand;
    }

    int k_conv = 0;
    for (int idx = 0; idx < std::min(k_req, static_cast<int>(ew_cand.size())); ++idx) {
        const double res_nrm = (hq_cand.col(idx) - ew_cand(idx) * psi_cand.col(idx)).norm();
        const double scale_e = std::max(1.0, std::abs(ew_cand(idx)));
        if (res_nrm <= residual_tol * scale_e) {
            k_conv = idx + 1;
        } else {
            break;
        }
    }
    while (k_conv < static_cast<int>(ew_cand.size()) && k_conv > 0 &&
           std::abs(ew_cand(k_conv) - ew_cand(k_conv - 1)) <= 1.0e-5) {
        const double res_nrm = (hq_cand.col(k_conv) - ew_cand(k_conv) * psi_cand.col(k_conv)).norm();
        if (res_nrm <= residual_tol * std::max(1.0, std::abs(ew_cand(k_conv)))) {
            ++k_conv;
        } else {
            const double e_deg = ew_cand(k_conv - 1);
            while (k_conv > 0 && std::abs(ew_cand(k_conv - 1) - e_deg) <= 1.0e-5) {
                --k_conv;
            }
            break;
        }
    }
    if (k_conv == 0) {
        return {Eigen::VectorXd(), MatCd(dim, 0)};
    }
    Eigen::HouseholderQR<MatCd> qro(psi_cand.leftCols(k_conv));
    MatCd v_out = qro.householderQ() * MatCd::Identity(dim, k_conv);
    MatCd hv_out(dim, k_conv);
    VecCd tmp;
    for (int c = 0; c < k_conv; ++c) {
        apply_h(VecCd(v_out.col(c)), tmp);
        hv_out.col(c) = tmp;
    }
    MatCd h_p = v_out.adjoint() * hv_out;
    h_p = 0.5 * (h_p + h_p.adjoint());
    Eigen::SelfAdjointEigenSolver<MatCd> esp(h_p);
    return {esp.eigenvalues(), v_out * esp.eigenvectors()};
}

template <typename EstimatorFn>
inline std::pair<RowMajorMatd, RowMajorMatd> jackknife_mean_and_se_2d(
    const std::vector<RowMajorMatd>& samples,
    EstimatorFn&& estimator_fn
) {
    const std::size_t r_cnt = samples.size();
    if (r_cnt == 0) {
        throw std::invalid_argument("Cannot run Jackknife on empty sample list.");
    }
    RowMajorMatd tot = RowMajorMatd::Zero(samples[0].rows(), samples[0].cols());
    for (const auto& s : samples) tot += s;
    const RowMajorMatd full_est = estimator_fn(tot / static_cast<double>(r_cnt));
    if (r_cnt == 1) {
        return {full_est, RowMajorMatd::Zero(full_est.rows(), full_est.cols())};
    }

    std::vector<RowMajorMatd> loo_ests(r_cnt);
    RowMajorMatd loo_mean = RowMajorMatd::Zero(full_est.rows(), full_est.cols());
    for (std::size_t i = 0; i < r_cnt; ++i) {
        loo_ests[i] = estimator_fn((tot - samples[i]) / static_cast<double>(r_cnt - 1));
        loo_mean += loo_ests[i];
    }
    loo_mean /= static_cast<double>(r_cnt);

    RowMajorMatd var_jk = RowMajorMatd::Zero(full_est.rows(), full_est.cols());
    for (std::size_t i = 0; i < r_cnt; ++i) {
        const RowMajorMatd diff = loo_ests[i] - loo_mean;
        var_jk.array() += diff.array().square();
    }
    var_jk *= static_cast<double>(r_cnt - 1) / static_cast<double>(r_cnt);
    RowMajorMatd se = var_jk.cwiseMax(0.0).cwiseSqrt();
    return {full_est, se};
}

// ============================================================================
// 3. Multi-Core Two-Krylov Kubo FTLM Engine (`run_ftlm_spin_impl`)
// ============================================================================

struct SpinThermoOutputCpp {
    std::string method_used;
    std::string backend_used = "cpp20_kamestm";
    int64_t hilbert_dim = 0;
    int num_sites = 0;
    int n_samples = 0;
    int n_krylov = 0;
    int n_deflated = 0;
    Eigen::VectorXd internal_energy_per_site_meV;
    Eigen::VectorXd internal_energy_err_meV;
    Eigen::VectorXd specific_heat_J_per_mol_K;
    Eigen::VectorXd specific_heat_err_J_per_mol_K;
    Eigen::VectorXd entropy_J_per_mol_K;
    Eigen::VectorXd entropy_err_J_per_mol_K;
    RowMajorMatd magnetization_per_site_muB;       // (n_T, 3)
    RowMajorMatd magnetization_err_muB;            // (n_T, 3)
    Eigen::VectorXd chi_kubo_flat_emu_per_mol;     // (n_T * 9)
    Eigen::VectorXd chi_kubo_err_flat_emu_per_mol; // (n_T * 9)
    Eigen::VectorXd chi_iso_emu_per_mol;
    Eigen::VectorXd chi_iso_err_emu_per_mol;

    // Extra TPQ fields (populated by `run_tpq_spin_impl`)
    RowMajorMatd custom_obs_mean;                  // (n_T, n_obs)
    RowMajorMatd custom_obs_err;                   // (n_T, n_obs)
    Eigen::VectorXd mtpq_steps;
    Eigen::VectorXd mtpq_temperature_K;
    Eigen::VectorXd mtpq_energy_per_site_meV;
    Eigen::VectorXd mtpq_energy_variance_meV2;
    Eigen::VectorXd mtpq_canonical_u_per_site_meV;
    Eigen::VectorXd mtpq_canonical_u_err_meV;
    Eigen::VectorXd mtpq_canonical_cv_J_mol_K;
    Eigen::VectorXd mtpq_canonical_cv_err_J_mol_K;
    Eigen::VectorXd mtpq_canonical_s_J_mol_K;
    Eigen::VectorXd mtpq_canonical_s_err_J_mol_K;
};

inline SpinThermoOutputCpp run_exact_full_spin_impl(
    const GenericSpinSystemOps& sys,
    const Eigen::VectorXd& temps_K,
    const Eigen::Matrix3d& vv_molar,
    const Eigen::Vector3d& mu_vv_per_site,
    bool compute_susceptibility
) {
    const int n_t = static_cast<int>(temps_K.size());
    const int dim = static_cast<int>(sys.dim);
    const int n_sites = sys.num_sites;

    MatCd h_dense = sys.build_dense();
    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    Eigen::SelfAdjointEigenSolver<MatCd> es(h_dense);
    if (es.info() != Eigen::Success) {
        throw std::runtime_error("SelfAdjointEigenSolver failed in exact_full FTLM.");
    }
    const Eigen::VectorXd e_raw = es.eigenvalues();
    const MatCd& v_eig = es.eigenvectors();
    const double e0 = e_raw(0);
    const Eigen::VectorXd e_rel = e_raw.array() - e0;

    std::array<MatCd, 3> m_eig;
    std::array<Eigen::VectorXd, 3> m_diags;
    for (int alpha = 0; alpha < 3; ++alpha) {
        MatCd m_v(dim, dim);
        VecCd tmp;
        for (int j = 0; j < dim; ++j) {
            sys.apply_m(alpha, VecCd(v_eig.col(j)), tmp);
            m_v.col(j) = tmp;
        }
        m_eig[static_cast<std::size_t>(alpha)].noalias() = v_eig.adjoint() * m_v;
        m_diags[static_cast<std::size_t>(alpha)] =
            m_eig[static_cast<std::size_t>(alpha)].diagonal().real();
    }

    std::array<Eigen::MatrixXd, 9> s_ab;
    if (compute_susceptibility) {
        for (int a = 0; a < 3; ++a) {
            for (int b = a; b < 3; ++b) {
                Eigen::MatrixXd prod =
                    (m_eig[static_cast<std::size_t>(a)].array() *
                     m_eig[static_cast<std::size_t>(b)].transpose().array()).real().matrix();
                s_ab[static_cast<std::size_t>(3 * a + b)] = prod;
                if (b != a) s_ab[static_cast<std::size_t>(3 * b + a)] = prod;
            }
        }
    }

    SpinThermoOutputCpp out;
    out.method_used = "exact_full";
    out.hilbert_dim = sys.dim;
    out.num_sites = n_sites;
    out.n_samples = 0;
    out.n_krylov = dim;
    out.internal_energy_per_site_meV.setZero(n_t);
    out.internal_energy_err_meV.setZero(n_t);
    out.specific_heat_J_per_mol_K.setZero(n_t);
    out.specific_heat_err_J_per_mol_K.setZero(n_t);
    out.entropy_J_per_mol_K.setZero(n_t);
    out.entropy_err_J_per_mol_K.setZero(n_t);
    out.magnetization_per_site_muB = RowMajorMatd::Zero(n_t, 3);
    out.magnetization_err_muB = RowMajorMatd::Zero(n_t, 3);
    out.chi_kubo_flat_emu_per_mol.setZero(n_t * 9);
    out.chi_kubo_err_flat_emu_per_mol.setZero(n_t * 9);
    out.chi_iso_emu_per_mol.setZero(n_t);
    out.chi_iso_err_emu_per_mol.setZero(n_t);

    for (int ti = 0; ti < n_t; ++ti) {
        if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
        const double beta = 1.0 / (kKbMeVPerK * temps_K(ti));
        const Eigen::VectorXd boltz = (-beta * e_rel.array()).exp().matrix();
        const double z_p = boltz.sum();
        const Eigen::VectorXd p = boltz / z_p;
        const double e_mean_rel = p.dot(e_rel);
        const Eigen::VectorXd de = e_rel.array() - e_mean_rel;
        const double var_e = p.dot(de.cwiseProduct(de));

        out.internal_energy_per_site_meV(ti) = (e0 + e_mean_rel) / static_cast<double>(n_sites);
        out.specific_heat_J_per_mol_K(ti) =
            (kRGasJPerMolK / static_cast<double>(n_sites)) * (beta * beta * var_e);
        out.entropy_J_per_mol_K(ti) =
            (kRGasJPerMolK / static_cast<double>(n_sites)) * (std::log(z_p) + beta * e_mean_rel);

        Eigen::Vector3d m_exp;
        for (int a = 0; a < 3; ++a) m_exp(a) = p.dot(m_diags[static_cast<std::size_t>(a)]);
        out.magnetization_per_site_muB.row(ti) =
            (m_exp / static_cast<double>(n_sites) + mu_vv_per_site).transpose();

        if (compute_susceptibility) {
            Eigen::MatrixXd kern(dim, dim);
            for (int n = 0; n < dim; ++n) {
                for (int m = n; m < dim; ++m) {
                    const double emin = std::min(e_rel(n), e_rel(m));
                    const double ade = std::abs(e_rel(m) - e_rel(n));
                    const double kv = (std::exp(-beta * emin) / z_p) * beta * expm1c_neg(-beta * ade);
                    kern(n, m) = kv;
                    kern(m, n) = kv;
                }
            }
            Eigen::Matrix3d chi_ion = Eigen::Matrix3d::Zero();
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    const double ksum =
                        (kern.array() * s_ab[static_cast<std::size_t>(3 * a + b)].array()).sum();
                    chi_ion(a, b) = (ksum - beta * m_exp(a) * m_exp(b)) / static_cast<double>(n_sites);
                }
            }
            const Eigen::Matrix3d chi_m =
                kChiIonMeVToEmuPerMol * (0.5 * (chi_ion + chi_ion.transpose())) + vv_molar;
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    out.chi_kubo_flat_emu_per_mol(ti * 9 + 3 * a + b) = chi_m(a, b);
                }
            }
            out.chi_iso_emu_per_mol(ti) = chi_m.trace() / 3.0;
        }
    }
    return out;
}

struct FtlmCompactSampleCpp {
    bool empty = true;
    double norm_r = 0.0;
    Eigen::VectorXd ew_r;
    Eigen::VectorXd u0_r;
    Eigen::VectorXd w_r_trace;
    std::array<Eigen::VectorXd, 3> m_diag_trace;
    std::array<double, 3> sec_norm{};
    std::array<Eigen::VectorXd, 3> sec_ew;
    std::array<Eigen::VectorXd, 3> sec_u0;
    std::array<Eigen::MatrixXd, 9> cross_overlaps_re;
};

inline SpinThermoOutputCpp run_ftlm_spin_impl(
    const GenericSpinSystemOps& sys,
    const Eigen::VectorXd& temps_K,
    const Eigen::Matrix3d& vv_molar,
    const Eigen::Vector3d& mu_vv_per_site,
    bool compute_susceptibility,
    bool use_exact,
    int n_samples,
    int n_krylov,
    int n_deflate,
    uint64_t seed
) {
    if (use_exact) {
        return run_exact_full_spin_impl(sys, temps_K, vv_molar, mu_vv_per_site, compute_susceptibility);
    }

    const int n_t = static_cast<int>(temps_K.size());
    const int64_t dim = sys.dim;
    const int n_sites = sys.num_sites;
    const int r_samples = std::max(2, n_samples);
    const int m_kry = std::max(8, n_krylov);
    Eigen::VectorXd betas(n_t);
    for (int ti = 0; ti < n_t; ++ti) betas(ti) = 1.0 / (kKbMeVPerK * temps_K(ti));

    auto apply_h_fn = [&](const VecCd& v, VecCd& w) { sys.apply_h(v, w); };
    auto [ew_low, v_low] = deflate_low_eigenstates_cpp(apply_h_fn, dim, n_deflate, seed);
    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");

    const int k_def = static_cast<int>(v_low.cols());
    const int64_t dim_q = dim - static_cast<int64_t>(k_def);
    const MatCd* v_def_ptr = (k_def > 0) ? &v_low : nullptr;

    std::vector<FtlmCompactSampleCpp> records(static_cast<std::size_t>(r_samples));
    std::atomic<int> done_cnt{0};
    auto run_h = current_thread_run_handle();

    parallel_for_std_threads(static_cast<std::size_t>(r_samples), [&](std::size_t s_sz) {
        if (tls_stop_requested()) return;
        FtlmCompactSampleCpp rec;
        if (dim_q <= 0) {
            records[s_sz] = std::move(rec);
            return;
        }
        SplitMix64Rng rng(derive_stream_seed(seed, 0xF7135A3ULL, static_cast<uint64_t>(s_sz)));
        VecCd g_q(static_cast<Eigen::Index>(dim));
        for (int64_t i = 0; i < dim; ++i) {
            g_q(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
        }
        project_out_deflated_twice(v_def_ptr, g_q);
        const double g_norm = std::max(1.0e-15, g_q.norm());
        const VecCd r_vec = (std::sqrt(static_cast<double>(dim_q)) / g_norm) * g_q;

        auto lr_r = lanczos_ritz_decomposition_cpp(apply_h_fn, r_vec, m_kry, v_def_ptr);
        const int m_r = static_cast<int>(lr_r.ritz_energies.size());
        if (m_r == 0) {
            records[s_sz] = std::move(rec);
            return;
        }
        rec.empty = false;
        rec.norm_r = lr_r.beta0;
        rec.ew_r = lr_r.ritz_energies;
        rec.u0_r = lr_r.u_tri.row(0).transpose();
        rec.w_r_trace = (rec.norm_r * rec.norm_r) * rec.u0_r.cwiseProduct(rec.u0_r);

        std::array<VecCd, 3> mr_q_vecs;
        for (int a = 0; a < 3; ++a) {
            sys.apply_m(a, r_vec, mr_q_vecs[static_cast<std::size_t>(a)]);
            project_out_deflated_twice(v_def_ptr, mr_q_vecs[static_cast<std::size_t>(a)]);
            const VecCd phi_mr =
                lr_r.u_tri.transpose() * (lr_r.q_basis.adjoint() * mr_q_vecs[static_cast<std::size_t>(a)]);
            rec.m_diag_trace[static_cast<std::size_t>(a)] =
                rec.norm_r * rec.u0_r.cwiseProduct(phi_mr.real());
        }

        if (compute_susceptibility) {
            std::array<MatCd, 3> q_sec_list;
            std::array<Eigen::MatrixXd, 3> u_sec_list;
            for (int b = 0; b < 3; ++b) {
                if (tls_stop_requested()) return;
                auto lr_rb = lanczos_ritz_decomposition_cpp(
                    apply_h_fn, mr_q_vecs[static_cast<std::size_t>(b)], m_kry, v_def_ptr
                );
                rec.sec_norm[static_cast<std::size_t>(b)] = lr_rb.beta0;
                rec.sec_ew[static_cast<std::size_t>(b)] = lr_rb.ritz_energies;
                rec.sec_u0[static_cast<std::size_t>(b)] =
                    (lr_rb.ritz_energies.size() > 0) ? lr_rb.u_tri.row(0).transpose() : Eigen::VectorXd();
                q_sec_list[static_cast<std::size_t>(b)] = std::move(lr_rb.q_basis);
                u_sec_list[static_cast<std::size_t>(b)] = std::move(lr_rb.u_tri);
            }

            VecCd mq_col;
            for (int a = 0; a < 3; ++a) {
                MatCd mq_a(static_cast<Eigen::Index>(dim), m_r);
                for (int col = 0; col < m_r; ++col) {
                    sys.apply_m(a, VecCd(lr_r.q_basis.col(col)), mq_col);
                    mq_a.col(col) = mq_col;
                }
                for (int b = 0; b < 3; ++b) {
                    const auto& q_rb = q_sec_list[static_cast<std::size_t>(b)];
                    if (q_rb.cols() == 0) {
                        rec.cross_overlaps_re[static_cast<std::size_t>(3 * a + b)] =
                            Eigen::MatrixXd::Zero(m_r, 0);
                    } else {
                        const MatCd ov_q = mq_a.adjoint() * q_rb;
                        const MatCd ov_ritz =
                            lr_r.u_tri.transpose() * ov_q * u_sec_list[static_cast<std::size_t>(b)];
                        rec.cross_overlaps_re[static_cast<std::size_t>(3 * a + b)] = ov_ritz.real();
                    }
                }
            }
        }

        records[s_sz] = std::move(rec);
        const int cur_done = done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (run_h) {
            run_h->publish_finite_temperature_point(
                "ftlm_sampling", cur_done, r_samples, 0, "sampling",
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                0, cur_done
            );
        }
    });

    if (tls_stop_requested()) {
        if (run_h) run_h->check_or_throw_stopped();
        throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    }

    double e_min_global = (k_def > 0) ? ew_low(0) : std::numeric_limits<double>::infinity();
    for (const auto& rec : records) {
        if (!rec.empty && rec.ew_r.size() > 0) {
            e_min_global = std::min(e_min_global, rec.ew_r(0));
            if (compute_susceptibility) {
                for (int b = 0; b < 3; ++b) {
                    if (rec.sec_ew[static_cast<std::size_t>(b)].size() > 0) {
                        e_min_global = std::min(e_min_global, rec.sec_ew[static_cast<std::size_t>(b)](0));
                    }
                }
            }
        }
    }
    if (!std::isfinite(e_min_global)) e_min_global = 0.0;

    // Deterministic P-P + P-Q + Q-P block
    RowMajorMatd det_arr = RowMajorMatd::Zero(n_t, 15);
    if (k_def > 0) {
        Eigen::VectorXd ew_p_rel = (ew_low.array() - e_min_global).max(0.0).matrix();
        std::array<MatCd, 3> mp_vecs;
        std::array<MatCd, 3> m_pp;
        std::array<Eigen::VectorXd, 3> m_pp_diag;
        for (int a = 0; a < 3; ++a) {
            mp_vecs[static_cast<std::size_t>(a)].resize(static_cast<Eigen::Index>(dim), k_def);
            VecCd tmp;
            for (int n = 0; n < k_def; ++n) {
                sys.apply_m(a, VecCd(v_low.col(n)), tmp);
                mp_vecs[static_cast<std::size_t>(a)].col(n) = tmp;
            }
            m_pp[static_cast<std::size_t>(a)].noalias() =
                v_low.adjoint() * mp_vecs[static_cast<std::size_t>(a)];
            m_pp_diag[static_cast<std::size_t>(a)] = m_pp[static_cast<std::size_t>(a)].diagonal().real();
        }

        for (int ti = 0; ti < n_t; ++ti) {
            const Eigen::VectorXd bp = (-betas(ti) * ew_p_rel.array()).exp().matrix();
            det_arr(ti, 0) = bp.sum();
            det_arr(ti, 1) = bp.dot(ew_p_rel);
            det_arr(ti, 2) = bp.dot(ew_p_rel.cwiseProduct(ew_p_rel));
            for (int a = 0; a < 3; ++a) {
                det_arr(ti, 3 + a) = bp.dot(m_pp_diag[static_cast<std::size_t>(a)]);
            }
        }

        if (compute_susceptibility) {
            std::array<Eigen::MatrixXd, 9> s_pp;
            for (int a = 0; a < 3; ++a) {
                for (int b = a; b < 3; ++b) {
                    Eigen::MatrixXd prod =
                        (m_pp[static_cast<std::size_t>(a)].array() *
                         m_pp[static_cast<std::size_t>(b)].transpose().array()).real().matrix();
                    s_pp[static_cast<std::size_t>(3 * a + b)] = prod;
                    if (b != a) s_pp[static_cast<std::size_t>(3 * b + a)] = prod;
                }
            }
            std::vector<Eigen::Matrix3d> k_det_ten(static_cast<std::size_t>(n_t), Eigen::Matrix3d::Zero());
            for (int ti = 0; ti < n_t; ++ti) {
                const double bv = betas(ti);
                Eigen::MatrixXd kern_pp(k_def, k_def);
                for (int n = 0; n < k_def; ++n) {
                    for (int m = n; m < k_def; ++m) {
                        const double emin = std::min(ew_p_rel(n), ew_p_rel(m));
                        const double ade = std::abs(ew_p_rel(m) - ew_p_rel(n));
                        const double kv = std::exp(-bv * emin) * bv * expm1c_neg(-bv * ade);
                        kern_pp(n, m) = kv;
                        kern_pp(m, n) = kv;
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        k_det_ten[static_cast<std::size_t>(ti)](a, b) +=
                            (kern_pp.array() * s_pp[static_cast<std::size_t>(3 * a + b)].array()).sum();
                    }
                }
            }

            std::vector<Eigen::Matrix3d> i_pq(static_cast<std::size_t>(n_t), Eigen::Matrix3d::Zero());
            for (int n_idx = 0; n_idx < k_def; ++n_idx) {
                const double en_rel = ew_p_rel(n_idx);
                for (int b = 0; b < 3; ++b) {
                    VecCd v_nb_q = mp_vecs[static_cast<std::size_t>(b)].col(n_idx);
                    project_out_deflated_twice(v_def_ptr, v_nb_q);
                    auto lr_nb = lanczos_ritz_decomposition_cpp(apply_h_fn, v_nb_q, m_kry, v_def_ptr);
                    if (lr_nb.ritz_energies.size() == 0 || lr_nb.beta0 <= 1.0e-14) continue;
                    const Eigen::VectorXd ew_nb_rel =
                        (lr_nb.ritz_energies.array() - e_min_global).max(0.0).matrix();
                    const Eigen::VectorXd u0_nb = lr_nb.u_tri.row(0).transpose();

                    std::array<Eigen::VectorXd, 3> w_pq_a;
                    for (int a = 0; a < 3; ++a) {
                        const VecCd ov_a =
                            lr_nb.u_tri.transpose() *
                            (lr_nb.q_basis.adjoint() * mp_vecs[static_cast<std::size_t>(a)].col(n_idx)).conjugate();
                        w_pq_a[static_cast<std::size_t>(a)] =
                            lr_nb.beta0 * u0_nb.cwiseProduct(ov_a.real());
                    }
                    for (int ti = 0; ti < n_t; ++ti) {
                        const double bv = betas(ti);
                        Eigen::VectorXd kern_pq(ew_nb_rel.size());
                        for (Eigen::Index k = 0; k < ew_nb_rel.size(); ++k) {
                            const double emin = std::min(en_rel, ew_nb_rel(k));
                            const double ade = std::abs(ew_nb_rel(k) - en_rel);
                            kern_pq(k) = std::exp(-bv * emin) * bv * expm1c_neg(-bv * ade);
                        }
                        for (int a = 0; a < 3; ++a) {
                            i_pq[static_cast<std::size_t>(ti)](a, b) +=
                                kern_pq.dot(w_pq_a[static_cast<std::size_t>(a)]);
                        }
                    }
                }
            }

            for (int ti = 0; ti < n_t; ++ti) {
                k_det_ten[static_cast<std::size_t>(ti)] +=
                    i_pq[static_cast<std::size_t>(ti)] + i_pq[static_cast<std::size_t>(ti)].transpose();
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        det_arr(ti, 6 + 3 * a + b) = k_det_ten[static_cast<std::size_t>(ti)](a, b);
                    }
                }
            }
        }
    }

    // Combine deterministic P block with per-sample stochastic Q-Q block
    std::vector<RowMajorMatd> packed_samples(static_cast<std::size_t>(r_samples), det_arr);
    for (int s = 0; s < r_samples; ++s) {
        const auto& rec = records[static_cast<std::size_t>(s)];
        auto& arr = packed_samples[static_cast<std::size_t>(s)];
        if (rec.empty) continue;
        const Eigen::VectorXd ew_rel = (rec.ew_r.array() - e_min_global).max(0.0).matrix();
        for (int ti = 0; ti < n_t; ++ti) {
            const Eigen::VectorXd boltz = (-betas(ti) * ew_rel.array()).exp().matrix();
            const Eigen::VectorXd wb = boltz.cwiseProduct(rec.w_r_trace);
            arr(ti, 0) += wb.sum();
            arr(ti, 1) += wb.dot(ew_rel);
            arr(ti, 2) += wb.dot(ew_rel.cwiseProduct(ew_rel));
            for (int a = 0; a < 3; ++a) {
                arr(ti, 3 + a) += boltz.dot(rec.m_diag_trace[static_cast<std::size_t>(a)]);
            }
        }
        if (compute_susceptibility) {
            for (int b = 0; b < 3; ++b) {
                const double norm_rb = rec.sec_norm[static_cast<std::size_t>(b)];
                const auto& ew_rb_raw = rec.sec_ew[static_cast<std::size_t>(b)];
                if (ew_rb_raw.size() == 0 || norm_rb <= 1.0e-14) continue;
                const Eigen::VectorXd ew_rb_rel = (ew_rb_raw.array() - e_min_global).max(0.0).matrix();
                const Eigen::MatrixXd amp_jk =
                    (rec.norm_r * norm_rb) * (rec.u0_r * rec.sec_u0[static_cast<std::size_t>(b)].transpose());
                std::array<Eigen::MatrixXd, 3> w_ab;
                for (int a = 0; a < 3; ++a) {
                    w_ab[static_cast<std::size_t>(a)] =
                        amp_jk.cwiseProduct(rec.cross_overlaps_re[static_cast<std::size_t>(3 * a + b)]);
                }
                const int mr = static_cast<int>(ew_rel.size());
                const int mc = static_cast<int>(ew_rb_rel.size());
                Eigen::MatrixXd kern_jk(mr, mc);
                for (int ti = 0; ti < n_t; ++ti) {
                    const double bv = betas(ti);
                    for (int j = 0; j < mr; ++j) {
                        for (int k = 0; k < mc; ++k) {
                            const double emin = std::min(ew_rel(j), ew_rb_rel(k));
                            const double ade = std::abs(ew_rel(j) - ew_rb_rel(k));
                            kern_jk(j, k) = std::exp(-bv * emin) * bv * expm1c_neg(-bv * ade);
                        }
                    }
                    for (int a = 0; a < 3; ++a) {
                        arr(ti, 6 + 3 * a + b) +=
                            (kern_jk.array() * w_ab[static_cast<std::size_t>(a)].array()).sum();
                    }
                }
            }
        }
    }

    auto estimate_obs = [&](const RowMajorMatd& mean_arr) -> RowMajorMatd {
        RowMajorMatd out_o = RowMajorMatd::Zero(n_t, 16);
        for (int ti = 0; ti < n_t; ++ti) {
            const double z_tot = std::max(mean_arr(ti, 0), 1.0e-300);
            const double e_rel_m = mean_arr(ti, 1) / z_tot;
            const double e2_rel_m = mean_arr(ti, 2) / z_tot;
            const double var_e = std::max(0.0, e2_rel_m - e_rel_m * e_rel_m);
            const double bv = betas(ti);

            out_o(ti, 0) = (e_min_global + e_rel_m) / static_cast<double>(n_sites);
            out_o(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (bv * bv * var_e);
            out_o(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (std::log(z_tot) + bv * e_rel_m);

            Eigen::Vector3d m_tot;
            for (int a = 0; a < 3; ++a) m_tot(a) = mean_arr(ti, 3 + a) / z_tot;
            for (int a = 0; a < 3; ++a) {
                out_o(ti, 3 + a) = (m_tot(a) / static_cast<double>(n_sites)) + mu_vv_per_site(a);
            }
            if (compute_susceptibility) {
                Eigen::Matrix3d chi_ion;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double kraw = mean_arr(ti, 6 + 3 * a + b) / z_tot;
                        chi_ion(a, b) = (kraw - bv * m_tot(a) * m_tot(b)) / static_cast<double>(n_sites);
                    }
                }
                const Eigen::Matrix3d chi_m =
                    kChiIonMeVToEmuPerMol * (0.5 * (chi_ion + chi_ion.transpose())) + vv_molar;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        out_o(ti, 6 + 3 * a + b) = chi_m(a, b);
                    }
                }
                out_o(ti, 15) = chi_m.trace() / 3.0;
            }
        }
        return out_o;
    };

    const auto [obs_est, obs_err] = jackknife_mean_and_se_2d(packed_samples, estimate_obs);

    SpinThermoOutputCpp out;
    out.method_used = "ftlm";
    out.hilbert_dim = dim;
    out.num_sites = n_sites;
    out.n_samples = r_samples;
    out.n_krylov = std::min<int>(m_kry, static_cast<int>(dim));
    out.n_deflated = k_def;
    out.internal_energy_per_site_meV = obs_est.col(0);
    out.internal_energy_err_meV = obs_err.col(0);
    out.specific_heat_J_per_mol_K = obs_est.col(1);
    out.specific_heat_err_J_per_mol_K = obs_err.col(1);
    out.entropy_J_per_mol_K = obs_est.col(2);
    out.entropy_err_J_per_mol_K = obs_err.col(2);
    out.magnetization_per_site_muB = obs_est.middleCols(3, 3);
    out.magnetization_err_muB = obs_err.middleCols(3, 3);
    out.chi_kubo_flat_emu_per_mol.resize(n_t * 9);
    out.chi_kubo_err_flat_emu_per_mol.resize(n_t * 9);
    for (int ti = 0; ti < n_t; ++ti) {
        for (int c = 0; c < 9; ++c) {
            out.chi_kubo_flat_emu_per_mol(ti * 9 + c) = obs_est(ti, 6 + c);
            out.chi_kubo_err_flat_emu_per_mol(ti * 9 + c) = obs_err(ti, 6 + c);
        }
    }
    out.chi_iso_emu_per_mol = obs_est.col(15);
    out.chi_iso_err_emu_per_mol = obs_err.col(15);
    return out;
}

// ============================================================================
// 4. O(D)-Memory Canonical (`cTPQ` + Tangent Chebyshev Kubo) & Microcanonical (`mTPQ`) Spin Engine
// ============================================================================

// Applies `exp(-0.5 * dbeta * H)` to `psi` (and optionally propagates 3 forward-mode tangent
// states `eta_gamma = d/dh_gamma exp(-0.5 * beta * (H - h . M)) |0> |_{h=0}`) via substepped
// Bessel-Chebyshev expansion (`alpha_step <= 2.5`, 14+ digit accuracy, zero Krylov basis!).
inline void chebyshev_cool_step_spin(
    const GenericSpinSystemOps& sys,
    double c_center,
    double a_halfwidth,
    double dbeta,
    const MatCd* v_def_ptr,
    VecCd& psi_norm,
    double& log_half_z,
    bool propagate_kubo_tangents,
    std::array<VecCd, 3>& eta_scaled
) {
    if (dbeta <= 0.0) return;
    const double alpha_tot = 0.5 * dbeta * a_halfwidth;
    const int n_sub = std::max(1, static_cast<int>(std::ceil(alpha_tot / 2.5)));
    const double db_sub = dbeta / static_cast<double>(n_sub);
    const double alpha = 0.5 * db_sub * a_halfwidth;
    const std::vector<double> tilde_i = scaled_bessel_i_series(alpha, 1.0e-15);
    const int mc = static_cast<int>(tilde_i.size()) - 1;
    const double inv_a = 1.0 / a_halfwidth;

    auto apply_h_tilde = [&](const VecCd& vin, VecCd& vout) {
        sys.apply_h(vin, vout);
        vout.noalias() -= c_center * vin;
        vout *= inv_a;
        project_out_deflated_twice(v_def_ptr, vout);
    };

    VecCd v_prev, v_cur, v_nxt, phi_acc;
    std::array<VecCd, 3> vp_prev, vp_cur, vp_nxt, zeta_acc;
    VecCd m_vn;

    for (int sub = 0; sub < n_sub; ++sub) {
        v_prev = psi_norm;
        phi_acc = tilde_i[0] * v_prev;
        if (propagate_kubo_tangents) {
            for (int g = 0; g < 3; ++g) {
                vp_prev[static_cast<std::size_t>(g)] = eta_scaled[static_cast<std::size_t>(g)];
                zeta_acc[static_cast<std::size_t>(g)] = tilde_i[0] * vp_prev[static_cast<std::size_t>(g)];
            }
        }

        if (mc >= 1) {
            apply_h_tilde(v_prev, v_cur);
            const double w1 = -2.0 * tilde_i[1];
            phi_acc.noalias() += w1 * v_cur;
            if (propagate_kubo_tangents) {
                for (int g = 0; g < 3; ++g) {
                    apply_h_tilde(vp_prev[static_cast<std::size_t>(g)], vp_cur[static_cast<std::size_t>(g)]);
                    sys.apply_m(g, v_prev, m_vn);
                    project_out_deflated_twice(v_def_ptr, m_vn);
                    vp_cur[static_cast<std::size_t>(g)].noalias() -= inv_a * m_vn;
                    zeta_acc[static_cast<std::size_t>(g)].noalias() += w1 * vp_cur[static_cast<std::size_t>(g)];
                }
            }

            for (int n = 1; n < mc; ++n) {
                apply_h_tilde(v_cur, v_nxt);
                v_nxt *= 2.0;
                v_nxt.noalias() -= v_prev;
                const double wn1 = (((n + 1) & 1) ? -2.0 : 2.0) * tilde_i[static_cast<std::size_t>(n + 1)];
                phi_acc.noalias() += wn1 * v_nxt;

                if (propagate_kubo_tangents) {
                    for (int g = 0; g < 3; ++g) {
                        apply_h_tilde(vp_cur[static_cast<std::size_t>(g)], vp_nxt[static_cast<std::size_t>(g)]);
                        vp_nxt[static_cast<std::size_t>(g)] *= 2.0;
                        sys.apply_m(g, v_cur, m_vn);
                        project_out_deflated_twice(v_def_ptr, m_vn);
                        vp_nxt[static_cast<std::size_t>(g)].noalias() -= (2.0 * inv_a) * m_vn;
                        vp_nxt[static_cast<std::size_t>(g)].noalias() -= vp_prev[static_cast<std::size_t>(g)];
                        zeta_acc[static_cast<std::size_t>(g)].noalias() +=
                            wn1 * vp_nxt[static_cast<std::size_t>(g)];
                        vp_prev[static_cast<std::size_t>(g)].swap(vp_cur[static_cast<std::size_t>(g)]);
                        vp_cur[static_cast<std::size_t>(g)].swap(vp_nxt[static_cast<std::size_t>(g)]);
                    }
                }
                v_prev.swap(v_cur);
                v_cur.swap(v_nxt);
            }
        }

        project_out_deflated_twice(v_def_ptr, phi_acc);
        const double r_nrm = std::max(1.0e-300, phi_acc.norm());
        psi_norm = phi_acc / r_nrm;
        if (propagate_kubo_tangents) {
            for (int g = 0; g < 3; ++g) {
                project_out_deflated_twice(v_def_ptr, zeta_acc[static_cast<std::size_t>(g)]);
                eta_scaled[static_cast<std::size_t>(g)] = zeta_acc[static_cast<std::size_t>(g)] / r_nrm;
            }
        }
        // `tilde_I_n(alpha) = exp(-alpha) * I_n(alpha)` factored out `exp(+alpha)`, so:
        // `exp(-0.5 * db_sub * H) = exp(-0.5 * db_sub * c_center + alpha) * [sum tilde_w_n T_n(H_tilde)]`!
        log_half_z += std::log(r_nrm) + alpha - 0.5 * db_sub * c_center;
    }
}

struct TpqSampleRecordCpp {
    // Per original temperature index `ti`:
    Eigen::VectorXd log_z_q;         // `2 * ell_ti` such that `Z_Q^{(s)}(ti) = exp(log_z_q(ti))`
    Eigen::VectorXd e1_norm;         // `<tilde_beta | H | tilde_beta>`
    Eigen::VectorXd e2_centered_norm;// `<tilde_beta | (H - e1)^2 | tilde_beta>` (variance, >= 0!)
    RowMajorMatd m_norm;             // (n_T, 3)
    RowMajorMatd kubo_qq_norm;       // (n_T, 9): `2 Re <tilde_eta_b | M_a | tilde_beta>`
    RowMajorMatd custom_norm;        // (n_T, n_obs)

    // Microcanonical mTPQ Legendre-transformed canonical accumulators on `Q`
    Eigen::VectorXd mtpq_log_z_q;
    Eigen::VectorXd mtpq_e1_over_z;
    Eigen::VectorXd mtpq_var_over_z;

    // Microcanonical step trajectory (recorded from sample 0 / averaged across samples)
    Eigen::VectorXd mtpq_t_K;
    Eigen::VectorXd mtpq_u_site_meV;
    Eigen::VectorXd mtpq_var_meV2;
};

inline SpinThermoOutputCpp run_tpq_spin_impl(
    const GenericSpinSystemOps& sys,
    const std::vector<FastPauliSpinHalfOpCpp>& custom_obs,
    const Eigen::VectorXd& temps_K,
    const Eigen::Matrix3d& vv_molar,
    const Eigen::Vector3d& mu_vv_per_site,
    bool compute_susceptibility,
    const std::string& ensemble_mode,  // "ctpq", "mtpq", or "both"
    int n_samples,
    int n_deflate,
    int mtpq_max_steps,
    uint64_t seed
) {
    const int n_t = static_cast<int>(temps_K.size());
    const int64_t dim = sys.dim;
    const int n_sites = sys.num_sites;
    const int n_obs = static_cast<int>(custom_obs.size());
    const int r_samples = std::max(2, n_samples);

    const bool do_ctpq = (ensemble_mode == "ctpq" || ensemble_mode == "both");
    const bool do_mtpq = (ensemble_mode == "mtpq" || ensemble_mode == "both");
    if (!do_ctpq && !do_mtpq) {
        throw std::invalid_argument("TPQ ensemble_mode must be 'ctpq', 'mtpq', or 'both'.");
    }

    Eigen::VectorXd betas(n_t);
    for (int ti = 0; ti < n_t; ++ti) betas(ti) = 1.0 / (kKbMeVPerK * temps_K(ti));

    // Sort temperatures descending (`beta` ascending) for single-pass cTPQ cooling
    std::vector<int> order(static_cast<std::size_t>(n_t));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return betas(a) < betas(b); });

    auto apply_h_fn = [&](const VecCd& v, VecCd& w) { sys.apply_h(v, w); };
    const auto [e_lo_bound, e_hi_bound] = estimate_spectral_bounds_3term(apply_h_fn, dim, seed, 36);
    const double c_center = 0.5 * (e_hi_bound + e_lo_bound);
    const double a_halfwidth = std::max(1.0e-12, 0.5 * (e_hi_bound - e_lo_bound));
    const double e_top = e_hi_bound;

    // Optional low-subspace deflation (pure mTPQ without cTPQ defaults to n_deflate == 0 unless requested,
    // or uses the same P + Q split!)
    const int eff_deflate = (dim > 524288 && n_deflate < 0) ? 0 : std::max(0, n_deflate);
    auto [ew_low, v_low] = deflate_low_eigenstates_cpp(apply_h_fn, dim, eff_deflate, seed);
    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    const int k_def = static_cast<int>(v_low.cols());
    const int64_t dim_q = dim - static_cast<int64_t>(k_def);
    const MatCd* v_def_ptr = (k_def > 0) ? &v_low : nullptr;

    // Determine mTPQ step count `k_max` so `T_micro(k_max) ~ (e_top - e_lo) / (2 * k_max * k_B) <= 0.4 * T_min`
    const double beta_max = betas(order.back());
    int k_mtpq = mtpq_max_steps;
    if (k_mtpq <= 0) {
        const double target_steps = 1.35 * beta_max * (e_top - e_lo_bound) + 48.0;
        k_mtpq = static_cast<int>(std::clamp(std::ceil(target_steps), 64.0, 6000.0));
    }

    std::vector<TpqSampleRecordCpp> records(static_cast<std::size_t>(r_samples));
    std::atomic<int> done_cnt{0};
    auto run_h = current_thread_run_handle();

    parallel_for_std_threads(static_cast<std::size_t>(r_samples), [&](std::size_t s_sz) {
        if (tls_stop_requested()) return;
        TpqSampleRecordCpp rec;
        rec.log_z_q = Eigen::VectorXd::Constant(n_t, -1.0e300);
        rec.e1_norm = Eigen::VectorXd::Zero(n_t);
        rec.e2_centered_norm = Eigen::VectorXd::Zero(n_t);
        rec.m_norm = RowMajorMatd::Zero(n_t, 3);
        rec.kubo_qq_norm = RowMajorMatd::Zero(n_t, 9);
        rec.custom_norm = RowMajorMatd::Zero(n_t, n_obs);
        rec.mtpq_log_z_q = Eigen::VectorXd::Constant(n_t, -1.0e300);
        rec.mtpq_e1_over_z = Eigen::VectorXd::Zero(n_t);
        rec.mtpq_var_over_z = Eigen::VectorXd::Zero(n_t);

        if (dim_q <= 0) {
            records[s_sz] = std::move(rec);
            return;
        }

        SplitMix64Rng rng(derive_stream_seed(seed, 0x7905EEDULL, static_cast<uint64_t>(s_sz)));
        VecCd psi0(static_cast<Eigen::Index>(dim));
        for (int64_t i = 0; i < dim; ++i) {
            psi0(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
        }
        project_out_deflated_twice(v_def_ptr, psi0);
        psi0 /= std::max(1.0e-30, psi0.norm());
        const double log_half_z0 = 0.5 * std::log(static_cast<double>(dim_q));

        // --- Branch A: Canonical TPQ (`cTPQ`) + Tangent Chebyshev Kubo ---
        if (do_ctpq) {
            VecCd psi_cur = psi0;
            double ell_cur = log_half_z0;
            std::array<VecCd, 3> eta_cur;
            if (compute_susceptibility) {
                for (int g = 0; g < 3; ++g) {
                    eta_cur[static_cast<std::size_t>(g)] = VecCd::Zero(static_cast<Eigen::Index>(dim));
                }
            }

            double beta_prev = 0.0;
            VecCd h_psi, m_psi;
            for (int ord_i = 0; ord_i < n_t; ++ord_i) {
                if (tls_stop_requested()) return;
                const int ti = order[static_cast<std::size_t>(ord_i)];
                const double dbeta = betas(ti) - beta_prev;
                chebyshev_cool_step_spin(
                    sys, c_center, a_halfwidth, dbeta, v_def_ptr,
                    psi_cur, ell_cur, compute_susceptibility, eta_cur
                );
                beta_prev = betas(ti);

                rec.log_z_q(ti) = 2.0 * ell_cur;
                sys.apply_h(psi_cur, h_psi);
                const double e1 = std::real(psi_cur.dot(h_psi));
                rec.e1_norm(ti) = e1;
                rec.e2_centered_norm(ti) = std::max(0.0, (h_psi - e1 * psi_cur).squaredNorm());

                for (int a = 0; a < 3; ++a) {
                    sys.apply_m(a, psi_cur, m_psi);
                    rec.m_norm(ti, a) = std::real(psi_cur.dot(m_psi));
                    if (compute_susceptibility) {
                        for (int b = 0; b < 3; ++b) {
                            rec.kubo_qq_norm(ti, 3 * a + b) =
                                2.0 * std::real(eta_cur[static_cast<std::size_t>(b)].dot(m_psi));
                        }
                    }
                }
                for (int oi = 0; oi < n_obs; ++oi) {
                    rec.custom_norm(ti, oi) = custom_obs[static_cast<std::size_t>(oi)].expectation_real(psi_cur);
                }
            }
        }

        // --- Branch B: 2-Vector Microcanonical TPQ (`mTPQ`) + Positive-Series Legendre Transform ---
        if (do_mtpq) {
            VecCd psi_k = psi0;
            VecCd w_k;
            double log_g_2k = std::log(static_cast<double>(dim_q));

            std::vector<double> ek_hist;
            std::vector<double> vark_hist;
            std::vector<double> nuk_hist;
            std::vector<double> log_g2k_hist;
            ek_hist.reserve(static_cast<std::size_t>(k_mtpq + 1));
            vark_hist.reserve(static_cast<std::size_t>(k_mtpq + 1));
            nuk_hist.reserve(static_cast<std::size_t>(k_mtpq + 1));
            log_g2k_hist.reserve(static_cast<std::size_t>(k_mtpq + 1));

            rec.mtpq_t_K.resize(k_mtpq);
            rec.mtpq_u_site_meV.resize(k_mtpq);
            rec.mtpq_var_meV2.resize(k_mtpq);

            int actual_steps = 0;
            for (int k = 0; k <= k_mtpq; ++k) {
                if (tls_stop_requested()) return;
                sys.apply_h(psi_k, w_k);
                project_out_deflated_twice(v_def_ptr, w_k);
                const double ek = std::real(psi_k.dot(w_k));
                const double var_k = std::max(0.0, (w_k - ek * psi_k).squaredNorm());
                const double d_top = std::max(1.0e-12, e_top - ek);

                ek_hist.push_back(ek);
                vark_hist.push_back(var_k);
                log_g2k_hist.push_back(log_g_2k);

                if (k >= 1) {
                    const double kbt = d_top / (2.0 * static_cast<double>(k));
                    rec.mtpq_t_K(k - 1) = kbt / kKbMeVPerK;
                    rec.mtpq_u_site_meV(k - 1) = ek / static_cast<double>(n_sites);
                    rec.mtpq_var_meV2(k - 1) = var_k;
                    actual_steps = k;
                }
                if (k == k_mtpq) {
                    nuk_hist.push_back(d_top);
                    break;
                }

                // `|phi_{k+1}> = (e_top - H) |psi_k> = e_top * psi_k - w_k` (ONLY 2 vectors in RAM!)
                w_k = e_top * psi_k - w_k;
                project_out_deflated_twice(v_def_ptr, w_k);
                const double nu_k = std::max(1.0e-300, w_k.norm());
                nuk_hist.push_back(nu_k);
                psi_k = w_k / nu_k;
                log_g_2k += 2.0 * std::log(nu_k);
            }
            rec.mtpq_t_K.conservativeResize(actual_steps);
            rec.mtpq_u_site_meV.conservativeResize(actual_steps);
            rec.mtpq_var_meV2.conservativeResize(actual_steps);

            // Exact positive-weight Sugiura-Shimizu Legendre series `m = 0 .. 2 * actual_steps`
            const int m_tot = 2 * actual_steps + 1;
            double e_ref = ek_hist[0];
            for (double ev : ek_hist) e_ref = std::min(e_ref, ev);
            e_ref -= 1.0e-6;  // ensures `tilde_E = E - e_ref >= 0` strictly
            const double delta_top = e_top - e_ref;

            std::vector<double> log_gm(static_cast<std::size_t>(m_tot), -1.0e300);
            std::vector<double> e_tilde_m(static_cast<std::size_t>(m_tot), 0.0);
            std::vector<double> e2_tilde_m(static_cast<std::size_t>(m_tot), 0.0);
            std::vector<double> log_fact(static_cast<std::size_t>(m_tot), 0.0);
            for (int m = 1; m < m_tot; ++m) {
                log_fact[static_cast<std::size_t>(m)] =
                    log_fact[static_cast<std::size_t>(m - 1)] + std::log(static_cast<double>(m));
            }

            for (int k = 0; k <= actual_steps; ++k) {
                const std::size_t idx_even = static_cast<std::size_t>(2 * k);
                const double ek = ek_hist[static_cast<std::size_t>(k)];
                const double vk = vark_hist[static_cast<std::size_t>(k)];
                const double d_top = std::max(1.0e-14, e_top - ek);
                const double et = std::max(0.0, ek - e_ref);

                log_gm[idx_even] = log_g2k_hist[static_cast<std::size_t>(k)];
                e_tilde_m[idx_even] = et;
                e2_tilde_m[idx_even] = et * et + vk;

                if (k < actual_steps) {
                    const std::size_t idx_odd = static_cast<std::size_t>(2 * k + 1);
                    const double nu_k = nuk_hist[static_cast<std::size_t>(k)];
                    const double et_nxt = std::max(0.0, ek_hist[static_cast<std::size_t>(k + 1)] - e_ref);
                    log_gm[idx_odd] = log_g2k_hist[static_cast<std::size_t>(k)] + std::log(d_top);
                    // `<k | tilde_H K | k> / <k | K | k> = et - vk / d_top`
                    const double h1_cross_over_nu = (et * d_top - vk) / nu_k;
                    const double e1_odd = std::max(0.0, et - vk / d_top);
                    // Exact algebraic identity: `<tilde_psi_k | tilde_H^2 | tilde_psi_{k+1}> = delta_top * <tilde_psi_k | tilde_H | tilde_psi_{k+1}> - nu_k * et_{k+1}`
                    const double h2_cross_over_nu = delta_top * h1_cross_over_nu - nu_k * et_nxt;
                    const double e2_odd = std::max(e1_odd * e1_odd, (nu_k / d_top) * h2_cross_over_nu);
                    e_tilde_m[idx_odd] = e1_odd;
                    e2_tilde_m[idx_odd] = e2_odd;
                }
            }

            for (int ti = 0; ti < n_t; ++ti) {
                const double bv = betas(ti);
                const double log_b = std::log(bv);
                double max_lw = -1.0e300;
                std::vector<double> lw(static_cast<std::size_t>(m_tot));
                for (int m = 0; m < m_tot; ++m) {
                    lw[static_cast<std::size_t>(m)] =
                        static_cast<double>(m) * log_b - log_fact[static_cast<std::size_t>(m)] +
                        log_gm[static_cast<std::size_t>(m)];
                    max_lw = std::max(max_lw, lw[static_cast<std::size_t>(m)]);
                }
                double sum_w = 0.0;
                double sum_we1 = 0.0;
                double sum_we2 = 0.0;
                for (int m = 0; m < m_tot; ++m) {
                    const double wm = std::exp(lw[static_cast<std::size_t>(m)] - max_lw);
                    sum_w += wm;
                    sum_we1 += wm * e_tilde_m[static_cast<std::size_t>(m)];
                    sum_we2 += wm * e2_tilde_m[static_cast<std::size_t>(m)];
                }
                const double et_mean = sum_we1 / std::max(sum_w, 1.0e-300);
                const double var_mean = std::max(0.0, (sum_we2 / std::max(sum_w, 1.0e-300)) - et_mean * et_mean);
                rec.mtpq_log_z_q(ti) = -bv * e_top + max_lw + std::log(std::max(sum_w, 1.0e-300));
                rec.mtpq_e1_over_z(ti) = e_ref + et_mean;
                rec.mtpq_var_over_z(ti) = var_mean;
            }
        }

        records[s_sz] = std::move(rec);
        const int cur_done = done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (run_h) {
            run_h->publish_finite_temperature_point(
                "tpq_sampling", cur_done, r_samples, 0, "sampling",
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                0, cur_done
            );
        }
    });

    if (tls_stop_requested()) {
        if (run_h) run_h->check_or_throw_stopped();
        throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    }

    // Deterministic deflated low-subspace `P` contribution (`log_z_p`, `e1_p`, `var_p`, `m_p`, `kubo_pp + pq`)
    Eigen::VectorXd log_z_p = Eigen::VectorXd::Constant(n_t, -1.0e300);
    Eigen::VectorXd e1_p_mean = Eigen::VectorXd::Zero(n_t);
    Eigen::VectorXd var_p_mean = Eigen::VectorXd::Zero(n_t);
    RowMajorMatd m_p_mean = RowMajorMatd::Zero(n_t, 3);
    RowMajorMatd kubo_p_over_zp = RowMajorMatd::Zero(n_t, 9);
    RowMajorMatd custom_p_mean = RowMajorMatd::Zero(n_t, n_obs);

    if (k_def > 0) {
        const double e0_p = ew_low(0);
        const Eigen::VectorXd ew_p_rel = ew_low.array() - e0_p;

        std::array<MatCd, 3> mp_vecs;
        std::array<MatCd, 3> m_pp;
        for (int a = 0; a < 3; ++a) {
            mp_vecs[static_cast<std::size_t>(a)].resize(static_cast<Eigen::Index>(dim), k_def);
            VecCd tmp;
            for (int n = 0; n < k_def; ++n) {
                sys.apply_m(a, VecCd(v_low.col(n)), tmp);
                mp_vecs[static_cast<std::size_t>(a)].col(n) = tmp;
            }
            m_pp[static_cast<std::size_t>(a)].noalias() =
                v_low.adjoint() * mp_vecs[static_cast<std::size_t>(a)];
        }
        RowMajorMatd custom_diag_p = RowMajorMatd::Zero(k_def, n_obs);
        for (int oi = 0; oi < n_obs; ++oi) {
            for (int n = 0; n < k_def; ++n) {
                custom_diag_p(n, oi) =
                    custom_obs[static_cast<std::size_t>(oi)].expectation_real(VecCd(v_low.col(n)));
            }
        }

        // Exact P-Q + Q-P Kubo block via small Lanczos (only `3 * k_def` runs, e.g. `3 * 4 = 12`!)
        std::vector<Eigen::Matrix3d> i_pq_rel(static_cast<std::size_t>(n_t), Eigen::Matrix3d::Zero());
        if (do_ctpq && compute_susceptibility) {
            for (int n_idx = 0; n_idx < k_def; ++n_idx) {
                const double en_rel = ew_p_rel(n_idx);
                for (int b = 0; b < 3; ++b) {
                    VecCd v_nb_q = mp_vecs[static_cast<std::size_t>(b)].col(n_idx);
                    project_out_deflated_twice(v_def_ptr, v_nb_q);
                    auto lr_nb = lanczos_ritz_decomposition_cpp(apply_h_fn, v_nb_q, 36, v_def_ptr);
                    if (lr_nb.ritz_energies.size() == 0 || lr_nb.beta0 <= 1.0e-14) continue;
                    const Eigen::VectorXd ew_nb_rel =
                        (lr_nb.ritz_energies.array() - e0_p).max(0.0).matrix();
                    const Eigen::VectorXd u0_nb = lr_nb.u_tri.row(0).transpose();
                    std::array<Eigen::VectorXd, 3> w_pq_a;
                    for (int a = 0; a < 3; ++a) {
                        const VecCd ov_a =
                            lr_nb.u_tri.transpose() *
                            (lr_nb.q_basis.adjoint() * mp_vecs[static_cast<std::size_t>(a)].col(n_idx)).conjugate();
                        w_pq_a[static_cast<std::size_t>(a)] =
                            lr_nb.beta0 * u0_nb.cwiseProduct(ov_a.real());
                    }
                    for (int ti = 0; ti < n_t; ++ti) {
                        const double bv = betas(ti);
                        for (Eigen::Index k = 0; k < ew_nb_rel.size(); ++k) {
                            const double emin = std::min(en_rel, ew_nb_rel(k));
                            const double ade = std::abs(ew_nb_rel(k) - en_rel);
                            const double kv = std::exp(-bv * emin) * bv * expm1c_neg(-bv * ade);
                            for (int a = 0; a < 3; ++a) {
                                i_pq_rel[static_cast<std::size_t>(ti)](a, b) +=
                                    kv * w_pq_a[static_cast<std::size_t>(a)](k);
                            }
                        }
                    }
                }
            }
        }

        for (int ti = 0; ti < n_t; ++ti) {
            const double bv = betas(ti);
            const Eigen::VectorXd bp = (-bv * ew_p_rel.array()).exp().matrix();
            const double zp_rel = std::max(bp.sum(), 1.0e-300);
            const Eigen::VectorXd pp = bp / zp_rel;
            log_z_p(ti) = -bv * e0_p + std::log(zp_rel);
            const double ep_rel = pp.dot(ew_p_rel);
            e1_p_mean(ti) = e0_p + ep_rel;
            const Eigen::VectorXd dep = ew_p_rel.array() - ep_rel;
            var_p_mean(ti) = pp.dot(dep.cwiseProduct(dep));
            for (int a = 0; a < 3; ++a) {
                m_p_mean(ti, a) = pp.dot(m_pp[static_cast<std::size_t>(a)].diagonal().real());
            }
            for (int oi = 0; oi < n_obs; ++oi) {
                custom_p_mean(ti, oi) = pp.dot(custom_diag_p.col(oi));
            }
            if (do_ctpq && compute_susceptibility) {
                Eigen::Matrix3d k_pp = Eigen::Matrix3d::Zero();
                for (int n = 0; n < k_def; ++n) {
                    for (int m = 0; m < k_def; ++m) {
                        const double emin = std::min(ew_p_rel(n), ew_p_rel(m));
                        const double ade = std::abs(ew_p_rel(m) - ew_p_rel(n));
                        const double kv = (std::exp(-bv * emin) / zp_rel) * bv * expm1c_neg(-bv * ade);
                        for (int a = 0; a < 3; ++a) {
                            for (int b = 0; b < 3; ++b) {
                                k_pp(a, b) += kv * std::real(
                                    m_pp[static_cast<std::size_t>(a)](n, m) *
                                    m_pp[static_cast<std::size_t>(b)](m, n)
                                );
                            }
                        }
                    }
                }
                const Eigen::Matrix3d k_tot_over_zp =
                    k_pp + (i_pq_rel[static_cast<std::size_t>(ti)] +
                            i_pq_rel[static_cast<std::size_t>(ti)].transpose()) / zp_rel;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        kubo_p_over_zp(ti, 3 * a + b) = k_tot_over_zp(a, b);
                    }
                }
            }
        }
    }

    // Helper assembling Jackknife-ready scaled accumulators from `log_z_q`, `e1`, `var` (+ optional `m`, `kubo`, `custom`)
    SpinThermoOutputCpp out;
    out.method_used = ensemble_mode;
    out.hilbert_dim = dim;
    out.num_sites = n_sites;
    out.n_samples = r_samples;
    out.n_krylov = 0;
    out.n_deflated = k_def;

    // 1. Assemble primary output (from `cTPQ` when `do_ctpq`, else from `mTPQ` Legendre canonical transform!)
    if (do_ctpq) {
        Eigen::VectorXd log_scale(n_t);
        Eigen::VectorXd e_anchor(n_t);
        for (int ti = 0; ti < n_t; ++ti) {
            double lz_max = log_z_p(ti);
            double e_sum = 0.0;
            int e_cnt = 0;
            for (const auto& r : records) {
                if (r.log_z_q(ti) > -1.0e290) {
                    lz_max = std::max(lz_max, r.log_z_q(ti));
                    e_sum += r.e1_norm(ti);
                    ++e_cnt;
                }
            }
            log_scale(ti) = (lz_max > -1.0e290) ? lz_max : 0.0;
            e_anchor(ti) = (k_def > 0) ? e1_p_mean(ti) : ((e_cnt > 0) ? (e_sum / e_cnt) : 0.0);
        }

        const int n_cols = 15 + n_obs;
        std::vector<RowMajorMatd> packed(static_cast<std::size_t>(r_samples), RowMajorMatd::Zero(n_t, n_cols));
        for (int s = 0; s < r_samples; ++s) {
            const auto& r = records[static_cast<std::size_t>(s)];
            auto& arr = packed[static_cast<std::size_t>(s)];
            for (int ti = 0; ti < n_t; ++ti) {
                const double wp = (k_def > 0 && log_z_p(ti) - log_scale(ti) > -700.0)
                                      ? std::exp(log_z_p(ti) - log_scale(ti))
                                      : 0.0;
                const double wq = (r.log_z_q(ti) - log_scale(ti) > -700.0)
                                      ? std::exp(r.log_z_q(ti) - log_scale(ti))
                                      : 0.0;
                const double dep = e1_p_mean(ti) - e_anchor(ti);
                const double deq = r.e1_norm(ti) - e_anchor(ti);

                arr(ti, 0) = wp + wq;
                arr(ti, 1) = wp * dep + wq * deq;
                arr(ti, 2) = wp * (var_p_mean(ti) + dep * dep) + wq * (r.e2_centered_norm(ti) + deq * deq);
                for (int a = 0; a < 3; ++a) {
                    arr(ti, 3 + a) = wp * m_p_mean(ti, a) + wq * r.m_norm(ti, a);
                }
                if (compute_susceptibility) {
                    for (int c = 0; c < 9; ++c) {
                        arr(ti, 6 + c) = wp * kubo_p_over_zp(ti, c) + wq * r.kubo_qq_norm(ti, c);
                    }
                }
                for (int oi = 0; oi < n_obs; ++oi) {
                    arr(ti, 15 + oi) = wp * custom_p_mean(ti, oi) + wq * r.custom_norm(ti, oi);
                }
            }
        }

        auto est_fn = [&](const RowMajorMatd& mean_arr) -> RowMajorMatd {
            RowMajorMatd res = RowMajorMatd::Zero(n_t, 16 + n_obs);
            for (int ti = 0; ti < n_t; ++ti) {
                const double z_sc = std::max(mean_arr(ti, 0), 1.0e-300);
                const double de_m = mean_arr(ti, 1) / z_sc;
                const double e_tot = e_anchor(ti) + de_m;
                const double var_e = std::max(0.0, (mean_arr(ti, 2) / z_sc) - de_m * de_m);
                const double bv = betas(ti);
                const double ln_z_full = log_scale(ti) + std::log(z_sc);

                res(ti, 0) = e_tot / static_cast<double>(n_sites);
                res(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (bv * bv * var_e);
                res(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (ln_z_full + bv * e_tot);

                Eigen::Vector3d m_tot;
                for (int a = 0; a < 3; ++a) {
                    m_tot(a) = mean_arr(ti, 3 + a) / z_sc;
                    res(ti, 3 + a) = (m_tot(a) / static_cast<double>(n_sites)) + mu_vv_per_site(a);
                }
                if (compute_susceptibility) {
                    Eigen::Matrix3d chi_ion;
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            const double kraw = mean_arr(ti, 6 + 3 * a + b) / z_sc;
                            chi_ion(a, b) = (kraw - bv * m_tot(a) * m_tot(b)) / static_cast<double>(n_sites);
                        }
                    }
                    const Eigen::Matrix3d chi_m =
                        kChiIonMeVToEmuPerMol * (0.5 * (chi_ion + chi_ion.transpose())) + vv_molar;
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            res(ti, 6 + 3 * a + b) = chi_m(a, b);
                        }
                    }
                    res(ti, 15) = chi_m.trace() / 3.0;
                }
                for (int oi = 0; oi < n_obs; ++oi) {
                    res(ti, 16 + oi) = mean_arr(ti, 15 + oi) / z_sc;
                }
            }
            return res;
        };

        const auto [est, err] = jackknife_mean_and_se_2d(packed, est_fn);
        out.internal_energy_per_site_meV = est.col(0);
        out.internal_energy_err_meV = err.col(0);
        out.specific_heat_J_per_mol_K = est.col(1);
        out.specific_heat_err_J_per_mol_K = err.col(1);
        out.entropy_J_per_mol_K = est.col(2);
        out.entropy_err_J_per_mol_K = err.col(2);
        out.magnetization_per_site_muB = est.middleCols(3, 3);
        out.magnetization_err_muB = err.middleCols(3, 3);
        out.chi_kubo_flat_emu_per_mol.resize(n_t * 9);
        out.chi_kubo_err_flat_emu_per_mol.resize(n_t * 9);
        for (int ti = 0; ti < n_t; ++ti) {
            for (int c = 0; c < 9; ++c) {
                out.chi_kubo_flat_emu_per_mol(ti * 9 + c) = est(ti, 6 + c);
                out.chi_kubo_err_flat_emu_per_mol(ti * 9 + c) = err(ti, 6 + c);
            }
        }
        out.chi_iso_emu_per_mol = est.col(15);
        out.chi_iso_err_emu_per_mol = err.col(15);
        if (n_obs > 0) {
            out.custom_obs_mean = est.middleCols(16, n_obs);
            out.custom_obs_err = err.middleCols(16, n_obs);
        }
    }

    // 2. Assemble `mTPQ` microcanonical trajectory + Legendre canonical profiles
    if (do_mtpq) {
        int min_steps = std::numeric_limits<int>::max();
        for (const auto& r : records) {
            if (r.mtpq_t_K.size() > 0) {
                min_steps = std::min(min_steps, static_cast<int>(r.mtpq_t_K.size()));
            }
        }
        if (min_steps == std::numeric_limits<int>::max()) min_steps = 0;
        out.mtpq_steps.resize(min_steps);
        out.mtpq_temperature_K.setZero(min_steps);
        out.mtpq_energy_per_site_meV.setZero(min_steps);
        out.mtpq_energy_variance_meV2.setZero(min_steps);
        int valid_s = 0;
        for (const auto& r : records) {
            if (r.mtpq_t_K.size() >= min_steps && min_steps > 0) {
                out.mtpq_temperature_K += r.mtpq_t_K.head(min_steps);
                out.mtpq_energy_per_site_meV += r.mtpq_u_site_meV.head(min_steps);
                out.mtpq_energy_variance_meV2 += r.mtpq_var_meV2.head(min_steps);
                ++valid_s;
            }
        }
        for (int k = 0; k < min_steps; ++k) out.mtpq_steps(k) = static_cast<double>(k + 1);
        if (valid_s > 0) {
            out.mtpq_temperature_K /= static_cast<double>(valid_s);
            out.mtpq_energy_per_site_meV /= static_cast<double>(valid_s);
            out.mtpq_energy_variance_meV2 /= static_cast<double>(valid_s);
        }

        Eigen::VectorXd log_scale_m(n_t);
        Eigen::VectorXd e_anchor_m(n_t);
        for (int ti = 0; ti < n_t; ++ti) {
            double lzm = log_z_p(ti);
            double esm = 0.0;
            int ec = 0;
            for (const auto& r : records) {
                if (r.mtpq_log_z_q(ti) > -1.0e290) {
                    lzm = std::max(lzm, r.mtpq_log_z_q(ti));
                    esm += r.mtpq_e1_over_z(ti);
                    ++ec;
                }
            }
            log_scale_m(ti) = (lzm > -1.0e290) ? lzm : 0.0;
            e_anchor_m(ti) = (k_def > 0) ? e1_p_mean(ti) : ((ec > 0) ? (esm / ec) : 0.0);
        }

        std::vector<RowMajorMatd> packed_m(static_cast<std::size_t>(r_samples), RowMajorMatd::Zero(n_t, 3));
        for (int s = 0; s < r_samples; ++s) {
            const auto& r = records[static_cast<std::size_t>(s)];
            auto& arr = packed_m[static_cast<std::size_t>(s)];
            for (int ti = 0; ti < n_t; ++ti) {
                const double wp = (k_def > 0 && log_z_p(ti) - log_scale_m(ti) > -700.0)
                                      ? std::exp(log_z_p(ti) - log_scale_m(ti))
                                      : 0.0;
                const double wq = (r.mtpq_log_z_q(ti) - log_scale_m(ti) > -700.0)
                                      ? std::exp(r.mtpq_log_z_q(ti) - log_scale_m(ti))
                                      : 0.0;
                const double dep = e1_p_mean(ti) - e_anchor_m(ti);
                const double deq = r.mtpq_e1_over_z(ti) - e_anchor_m(ti);
                arr(ti, 0) = wp + wq;
                arr(ti, 1) = wp * dep + wq * deq;
                arr(ti, 2) = wp * (var_p_mean(ti) + dep * dep) + wq * (r.mtpq_var_over_z(ti) + deq * deq);
            }
        }

        auto est_m_fn = [&](const RowMajorMatd& mean_arr) -> RowMajorMatd {
            RowMajorMatd res = RowMajorMatd::Zero(n_t, 3);
            for (int ti = 0; ti < n_t; ++ti) {
                const double z_sc = std::max(mean_arr(ti, 0), 1.0e-300);
                const double de_m = mean_arr(ti, 1) / z_sc;
                const double e_tot = e_anchor_m(ti) + de_m;
                const double var_e = std::max(0.0, (mean_arr(ti, 2) / z_sc) - de_m * de_m);
                const double bv = betas(ti);
                const double ln_z = log_scale_m(ti) + std::log(z_sc);
                res(ti, 0) = e_tot / static_cast<double>(n_sites);
                res(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (bv * bv * var_e);
                res(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (ln_z + bv * e_tot);
            }
            return res;
        };

        const auto [est_m, err_m] = jackknife_mean_and_se_2d(packed_m, est_m_fn);
        out.mtpq_canonical_u_per_site_meV = est_m.col(0);
        out.mtpq_canonical_u_err_meV = err_m.col(0);
        out.mtpq_canonical_cv_J_mol_K = est_m.col(1);
        out.mtpq_canonical_cv_err_J_mol_K = err_m.col(1);
        out.mtpq_canonical_s_J_mol_K = est_m.col(2);
        out.mtpq_canonical_s_err_J_mol_K = err_m.col(2);

        if (!do_ctpq) {
            out.internal_energy_per_site_meV = out.mtpq_canonical_u_per_site_meV;
            out.internal_energy_err_meV = out.mtpq_canonical_u_err_meV;
            out.specific_heat_J_per_mol_K = out.mtpq_canonical_cv_J_mol_K;
            out.specific_heat_err_J_per_mol_K = out.mtpq_canonical_cv_err_J_mol_K;
            out.entropy_J_per_mol_K = out.mtpq_canonical_s_J_mol_K;
            out.entropy_err_J_per_mol_K = out.mtpq_canonical_s_err_J_mol_K;
            out.magnetization_per_site_muB = RowMajorMatd::Zero(n_t, 3);
            out.magnetization_err_muB = RowMajorMatd::Zero(n_t, 3);
            out.chi_kubo_flat_emu_per_mol = Eigen::VectorXd::Zero(n_t * 9);
            out.chi_kubo_err_flat_emu_per_mol = Eigen::VectorXd::Zero(n_t * 9);
            out.chi_iso_emu_per_mol = Eigen::VectorXd::Zero(n_t);
            out.chi_iso_err_emu_per_mol = Eigen::VectorXd::Zero(n_t);
            out.custom_obs_mean = RowMajorMatd::Zero(n_t, n_obs);
            out.custom_obs_err = RowMajorMatd::Zero(n_t, n_obs);
        }
    }

    return out;
}

// ============================================================================
// 5. Multi-Sector U(1)_{S^z} Hybrid Exact + `cTPQ` Spin-1/2 Engine (`N <= 26`)
// ============================================================================

struct U1SzBondTpqCpp {
    int u = 0;
    int v = 0;
    double j_xy = 0.0;
    double j_z = 0.0;
    double dz = 0.0;
};

class FastU1SzSectorOpCpp {
public:
    FastU1SzSectorOpCpp(
        int n_sites,
        int n_down,
        const std::vector<double>& hz_site,  // enters H as `-sum_i hz_site[i] S_i^z`
        const std::vector<U1SzBondTpqCpp>& bonds
    )
        : n_(n_sites),
          nd_(n_down),
          na_(n_sites / 2),
          nb_(n_sites - n_sites / 2),
          hz_(hz_site),
          bonds_(bonds) {
        if (n_ < 1 || n_ > 26) {
            throw std::invalid_argument("FastU1SzSectorOpCpp supports 1 <= N <= 26.");
        }
        int64_t off = 0;
        blocks_.resize(static_cast<std::size_t>(nd_ + 1));
        for (int ka = 0; ka <= nd_; ++ka) {
            const int kb = nd_ - ka;
            if (ka > na_ || kb > nb_) continue;
            auto& blk = blocks_[static_cast<std::size_t>(ka)];
            blk.valid = true;
            blk.ka = ka;
            blk.kb = kb;
            build_comb_masks_(na_, ka, blk.masks_a, blk.lut_a);
            build_comb_masks_(nb_, kb, blk.masks_b, blk.lut_b);
            blk.da = static_cast<int64_t>(blk.masks_a.size());
            blk.db = static_cast<int64_t>(blk.masks_b.size());
            blk.offset = off;
            off += blk.da * blk.db;
        }
        dim_ = off;
    }

    int64_t dim() const noexcept { return dim_; }
    double two_sz() const noexcept { return static_cast<double>(n_ - 2 * nd_); }

    uint32_t mask_at(int64_t idx) const noexcept {
        for (const auto& blk : blocks_) {
            if (!blk.valid) continue;
            const int64_t sz = blk.da * blk.db;
            if (idx >= blk.offset && idx < blk.offset + sz) {
                const int64_t loc = idx - blk.offset;
                const int64_t ia = loc / blk.db;
                const int64_t ib = loc % blk.db;
                return blk.masks_a[static_cast<std::size_t>(ia)] |
                       (blk.masks_b[static_cast<std::size_t>(ib)] << static_cast<unsigned>(na_));
            }
        }
        return 0U;
    }

    int64_t index_of(uint32_t m) const noexcept {
        const uint32_t ma = m & ((uint32_t{1} << static_cast<unsigned>(na_)) - 1U);
        const uint32_t mb = m >> static_cast<unsigned>(na_);
        const int ka = std::popcount(ma);
        if (ka < 0 || ka > nd_) return -1;
        const auto& blk = blocks_[static_cast<std::size_t>(ka)];
        if (!blk.valid) return -1;
        const int32_t ia = blk.lut_a[ma];
        const int32_t ib = blk.lut_b[mb];
        if (ia < 0 || ib < 0) return -1;
        return blk.offset + static_cast<int64_t>(ia) * blk.db + static_cast<int64_t>(ib);
    }

    void apply(const VecCd& psi, VecCd& out) const {
        out.resize(static_cast<Eigen::Index>(dim_));
        const cd* src = psi.data();
        cd* dst = out.data();
        for (const auto& blk : blocks_) {
            if (!blk.valid) continue;
            for (int64_t ia = 0; ia < blk.da; ++ia) {
                const uint32_t ma = blk.masks_a[static_cast<std::size_t>(ia)];
                for (int64_t ib = 0; ib < blk.db; ++ib) {
                    const uint32_t mb = blk.masks_b[static_cast<std::size_t>(ib)];
                    const uint32_t m = ma | (mb << static_cast<unsigned>(na_));
                    const int64_t row = blk.offset + ia * blk.db + ib;

                    double diag = 0.0;
                    for (int i = 0; i < n_; ++i) {
                        const double szi = ((m >> static_cast<unsigned>(i)) & 1U) ? -0.5 : 0.5;
                        diag -= hz_[static_cast<std::size_t>(i)] * szi;
                    }
                    cd acc(0.0, 0.0);
                    for (const auto& b : bonds_) {
                        const uint32_t bu = (m >> static_cast<unsigned>(b.u)) & 1U;
                        const uint32_t bv = (m >> static_cast<unsigned>(b.v)) & 1U;
                        if (bu == bv) {
                            diag += 0.25 * b.j_z;
                        } else {
                            diag -= 0.25 * b.j_z;
                            const uint32_t m_flip =
                                m ^ (uint32_t{1} << static_cast<unsigned>(b.u)) ^
                                (uint32_t{1} << static_cast<unsigned>(b.v));
                            const int64_t col = index_of(m_flip);
                            // `<row | 0.5 J_xy (S_u^+ S_v^- + S_u^- S_v^+) + D_z (S_u^x S_v^y - S_u^y S_v^x) | col>`:
                            // `S_u^x S_v^y - S_u^y S_v^x = (i / 2) (S_u^- S_v^+ - S_u^+ S_v^-)`.
                            // If `row` has `bu == 0 (up), bv == 1 (down)`, `S_u^+ S_v^- |col>` maps `col -> row`!
                            const double sgn_dm = (bu == 0U) ? -0.5 : +0.5;
                            acc += cd(0.5 * b.j_xy, sgn_dm * b.dz) * src[col];
                        }
                    }
                    dst[row] = diag * src[row] + acc;
                }
            }
        }
    }

    MatCd build_dense() const {
        MatCd h = MatCd::Zero(static_cast<Eigen::Index>(dim_), static_cast<Eigen::Index>(dim_));
        VecCd ecol = VecCd::Zero(static_cast<Eigen::Index>(dim_));
        VecCd hv;
        for (int64_t c = 0; c < dim_; ++c) {
            ecol(static_cast<Eigen::Index>(c)) = cd(1.0, 0.0);
            apply(ecol, hv);
            h.col(static_cast<Eigen::Index>(c)) = hv;
            ecol(static_cast<Eigen::Index>(c)) = cd(0.0, 0.0);
        }
        return 0.5 * (h + h.adjoint());
    }

private:
    struct Block {
        bool valid = false;
        int ka = 0;
        int kb = 0;
        int64_t da = 0;
        int64_t db = 0;
        int64_t offset = 0;
        std::vector<uint32_t> masks_a;
        std::vector<int32_t> lut_a;
        std::vector<uint32_t> masks_b;
        std::vector<int32_t> lut_b;
    };

    static void build_comb_masks_(int n, int k, std::vector<uint32_t>& masks, std::vector<int32_t>& lut) {
        masks.clear();
        lut.assign(std::size_t{1} << static_cast<unsigned>(n), -1);
        if (k < 0 || k > n) return;
        if (k == 0) {
            masks.push_back(0U);
            lut[0] = 0;
            return;
        }
        std::vector<int> idx(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i) idx[static_cast<std::size_t>(i)] = i;
        while (true) {
            uint32_t m = 0U;
            for (int i = 0; i < k; ++i) m |= (uint32_t{1} << static_cast<unsigned>(idx[static_cast<std::size_t>(i)]));
            lut[m] = static_cast<int32_t>(masks.size());
            masks.push_back(m);
            int p = k - 1;
            while (p >= 0 && idx[static_cast<std::size_t>(p)] == n - k + p) --p;
            if (p < 0) break;
            ++idx[static_cast<std::size_t>(p)];
            for (int j = p + 1; j < k; ++j) {
                idx[static_cast<std::size_t>(j)] = idx[static_cast<std::size_t>(j - 1)] + 1;
            }
        }
    }

    int n_ = 0;
    int nd_ = 0;
    int na_ = 0;
    int nb_ = 0;
    int64_t dim_ = 0;
    std::vector<double> hz_;
    std::vector<U1SzBondTpqCpp> bonds_;
    std::vector<Block> blocks_;
};

inline SpinThermoOutputCpp run_tpq_u1_sz_sectors_impl(
    int n_sites,
    const std::vector<double>& hz_site,
    const std::vector<U1SzBondTpqCpp>& bonds,
    const Eigen::VectorXd& temps_K,
    double g_zz,
    double vv_zz_emu_per_mol,
    double mu_vv_z_per_site,
    int n_samples,
    int exact_sector_cutoff,
    uint64_t seed
) {
    const int n_t = static_cast<int>(temps_K.size());
    const int r_samples = std::max(2, n_samples);
    Eigen::VectorXd betas(n_t);
    for (int ti = 0; ti < n_t; ++ti) betas(ti) = 1.0 / (kKbMeVPerK * temps_K(ti));

    std::vector<int> order(static_cast<std::size_t>(n_t));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return betas(a) < betas(b); });

    struct SectorRes {
        bool is_exact = false;
        double mz_muB = 0.0;
        Eigen::VectorXd log_z_exact;
        Eigen::VectorXd e1_exact;
        Eigen::VectorXd var_exact;
        // For TPQ sectors (`r_samples x n_t`):
        RowMajorMatd log_z_samples;
        RowMajorMatd e1_samples;
        RowMajorMatd var_samples;
    };

    std::vector<SectorRes> sec_results(static_cast<std::size_t>(n_sites + 1));
    parallel_for_std_threads(static_cast<std::size_t>(n_sites + 1), [&](std::size_t nd_sz) {
        if (tls_stop_requested()) return;
        const int nd = static_cast<int>(nd_sz);
        FastU1SzSectorOpCpp op(n_sites, nd, hz_site, bonds);
        const int64_t d_sec = op.dim();
        SectorRes sr;
        sr.mz_muB = 0.5 * g_zz * op.two_sz();

        if (d_sec <= static_cast<int64_t>(exact_sector_cutoff)) {
            sr.is_exact = true;
            sr.log_z_exact.resize(n_t);
            sr.e1_exact.resize(n_t);
            sr.var_exact.resize(n_t);
            MatCd hd = op.build_dense();
            Eigen::SelfAdjointEigenSolver<MatCd> es(hd);
            const Eigen::VectorXd ew = es.eigenvalues();
            const double e0 = ew(0);
            const Eigen::VectorXd erel = ew.array() - e0;
            for (int ti = 0; ti < n_t; ++ti) {
                const double bv = betas(ti);
                const Eigen::VectorXd bp = (-bv * erel.array()).exp().matrix();
                const double z_rel = std::max(bp.sum(), 1.0e-300);
                const Eigen::VectorXd p = bp / z_rel;
                const double em = p.dot(erel);
                const Eigen::VectorXd de = erel.array() - em;
                sr.log_z_exact(ti) = -bv * e0 + std::log(z_rel);
                sr.e1_exact(ti) = e0 + em;
                sr.var_exact(ti) = p.dot(de.cwiseProduct(de));
            }
        } else {
            sr.is_exact = false;
            sr.log_z_samples = RowMajorMatd(r_samples, n_t);
            sr.e1_samples = RowMajorMatd(r_samples, n_t);
            sr.var_samples = RowMajorMatd(r_samples, n_t);

            auto apply_fn = [&](const VecCd& v, VecCd& w) { op.apply(v, w); };
            const auto [elo, ehi] = estimate_spectral_bounds_3term(
                apply_fn, d_sec, seed ^ (static_cast<uint64_t>(nd) * 0x9E37ULL), 32
            );
            const double c_c = 0.5 * (ehi + elo);
            const double a_hw = std::max(1.0e-12, 0.5 * (ehi - elo));
            const double inv_a = 1.0 / a_hw;

            for (int s = 0; s < r_samples; ++s) {
                if (tls_stop_requested()) return;
                SplitMix64Rng rng(derive_stream_seed(
                    seed, 0x5EC70ULL + static_cast<uint64_t>(nd), static_cast<uint64_t>(s)
                ));
                VecCd psi(static_cast<Eigen::Index>(d_sec));
                for (int64_t i = 0; i < d_sec; ++i) {
                    psi(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
                }
                psi /= std::max(1.0e-30, psi.norm());
                double ell = 0.5 * std::log(static_cast<double>(d_sec));
                double b_prev = 0.0;

                VecCd v_prev, v_cur, v_nxt, phi_acc, h_psi;
                for (int ord_i = 0; ord_i < n_t; ++ord_i) {
                    const int ti = order[static_cast<std::size_t>(ord_i)];
                    const double db = betas(ti) - b_prev;
                    if (db > 0.0) {
                        const double a_tot = 0.5 * db * a_hw;
                        const int n_sub = std::max(1, static_cast<int>(std::ceil(a_tot / 2.5)));
                        const double db_sub = db / static_cast<double>(n_sub);
                        const double alpha = 0.5 * db_sub * a_hw;
                        const auto ti_bess = scaled_bessel_i_series(alpha, 1.0e-15);
                        const int mc = static_cast<int>(ti_bess.size()) - 1;
                        for (int sub = 0; sub < n_sub; ++sub) {
                            v_prev = psi;
                            phi_acc = ti_bess[0] * v_prev;
                            if (mc >= 1) {
                                op.apply(v_prev, v_cur);
                                v_cur.noalias() -= c_c * v_prev;
                                v_cur *= inv_a;
                                phi_acc.noalias() += (-2.0 * ti_bess[1]) * v_cur;
                                for (int n = 1; n < mc; ++n) {
                                    op.apply(v_cur, v_nxt);
                                    v_nxt.noalias() -= c_c * v_cur;
                                    v_nxt *= (2.0 * inv_a);
                                    v_nxt.noalias() -= v_prev;
                                    const double wn1 =
                                        (((n + 1) & 1) ? -2.0 : 2.0) * ti_bess[static_cast<std::size_t>(n + 1)];
                                    phi_acc.noalias() += wn1 * v_nxt;
                                    v_prev.swap(v_cur);
                                    v_cur.swap(v_nxt);
                                }
                            }
                            const double rn = std::max(1.0e-300, phi_acc.norm());
                            psi = phi_acc / rn;
                            ell += std::log(rn) + alpha - 0.5 * db_sub * c_c;
                        }
                    }
                    b_prev = betas(ti);
                    op.apply(psi, h_psi);
                    const double e1 = std::real(psi.dot(h_psi));
                    sr.log_z_samples(s, ti) = 2.0 * ell;
                    sr.e1_samples(s, ti) = e1;
                    sr.var_samples(s, ti) = std::max(0.0, (h_psi - e1 * psi).squaredNorm());
                }
            }
        }
        sec_results[nd_sz] = std::move(sr);
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");

    Eigen::VectorXd log_scale(n_t);
    Eigen::VectorXd e_anchor(n_t);
    bool all_exact = true;
    for (int ti = 0; ti < n_t; ++ti) {
        double lmax = -1.0e300;
        double e_best = 0.0;
        for (const auto& sr : sec_results) {
            if (sr.is_exact) {
                if (sr.log_z_exact(ti) > lmax) {
                    lmax = sr.log_z_exact(ti);
                    e_best = sr.e1_exact(ti);
                }
            } else {
                all_exact = false;
                for (int s = 0; s < r_samples; ++s) {
                    if (sr.log_z_samples(s, ti) > lmax) {
                        lmax = sr.log_z_samples(s, ti);
                        e_best = sr.e1_samples(s, ti);
                    }
                }
            }
        }
        log_scale(ti) = lmax;
        e_anchor(ti) = e_best;
    }

    // Columns per T: [Z, dE*Z, (var + dE^2)*Z, Mz*Z, Mz^2*Z]
    std::vector<RowMajorMatd> packed(static_cast<std::size_t>(r_samples), RowMajorMatd::Zero(n_t, 5));
    for (int s = 0; s < r_samples; ++s) {
        auto& arr = packed[static_cast<std::size_t>(s)];
        for (int ti = 0; ti < n_t; ++ti) {
            for (const auto& sr : sec_results) {
                const double lz = sr.is_exact ? sr.log_z_exact(ti) : sr.log_z_samples(s, ti);
                if (lz - log_scale(ti) < -700.0) continue;
                const double w = std::exp(lz - log_scale(ti));
                const double e1 = sr.is_exact ? sr.e1_exact(ti) : sr.e1_samples(s, ti);
                const double vr = sr.is_exact ? sr.var_exact(ti) : sr.var_samples(s, ti);
                const double de = e1 - e_anchor(ti);
                arr(ti, 0) += w;
                arr(ti, 1) += w * de;
                arr(ti, 2) += w * (vr + de * de);
                arr(ti, 3) += w * sr.mz_muB;
                arr(ti, 4) += w * (sr.mz_muB * sr.mz_muB);
            }
        }
    }

    auto est_fn = [&](const RowMajorMatd& mean_arr) -> RowMajorMatd {
        RowMajorMatd res = RowMajorMatd::Zero(n_t, 5);
        for (int ti = 0; ti < n_t; ++ti) {
            const double z_sc = std::max(mean_arr(ti, 0), 1.0e-300);
            const double de_m = mean_arr(ti, 1) / z_sc;
            const double e_tot = e_anchor(ti) + de_m;
            const double var_e = std::max(0.0, (mean_arr(ti, 2) / z_sc) - de_m * de_m);
            const double bv = betas(ti);
            const double ln_z = log_scale(ti) + std::log(z_sc);
            const double mz = mean_arr(ti, 3) / z_sc;
            const double mz2 = mean_arr(ti, 4) / z_sc;
            const double var_mz = std::max(0.0, mz2 - mz * mz);

            res(ti, 0) = e_tot / static_cast<double>(n_sites);
            res(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (bv * bv * var_e);
            res(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_sites)) * (ln_z + bv * e_tot);
            res(ti, 3) = (mz / static_cast<double>(n_sites)) + mu_vv_z_per_site;
            res(ti, 4) =
                kChiIonMeVToEmuPerMol * ((bv * var_mz) / static_cast<double>(n_sites)) + vv_zz_emu_per_mol;
        }
        return res;
    };

    const auto [est, err] = jackknife_mean_and_se_2d(packed, est_fn);
    SpinThermoOutputCpp out;
    out.method_used = all_exact ? "u1_sector_exact" : "u1_sector_ctpq";
    out.hilbert_dim = (n_sites <= 60) ? (int64_t{1} << static_cast<unsigned>(n_sites)) : 0;
    out.num_sites = n_sites;
    out.n_samples = all_exact ? 0 : r_samples;
    out.internal_energy_per_site_meV = est.col(0);
    out.internal_energy_err_meV = all_exact ? Eigen::VectorXd::Zero(n_t).eval() : Eigen::VectorXd(err.col(0));
    out.specific_heat_J_per_mol_K = est.col(1);
    out.specific_heat_err_J_per_mol_K = all_exact ? Eigen::VectorXd::Zero(n_t).eval() : Eigen::VectorXd(err.col(1));
    out.entropy_J_per_mol_K = est.col(2);
    out.entropy_err_J_per_mol_K = all_exact ? Eigen::VectorXd::Zero(n_t).eval() : Eigen::VectorXd(err.col(2));
    out.magnetization_per_site_muB = RowMajorMatd::Zero(n_t, 3);
    out.magnetization_err_muB = RowMajorMatd::Zero(n_t, 3);
    out.magnetization_per_site_muB.col(2) = est.col(3);
    if (!all_exact) out.magnetization_err_muB.col(2) = err.col(3);
    out.chi_kubo_flat_emu_per_mol = Eigen::VectorXd::Zero(n_t * 9);
    out.chi_kubo_err_flat_emu_per_mol = Eigen::VectorXd::Zero(n_t * 9);
    for (int ti = 0; ti < n_t; ++ti) {
        out.chi_kubo_flat_emu_per_mol(ti * 9 + 8) = est(ti, 4);
        if (!all_exact) out.chi_kubo_err_flat_emu_per_mol(ti * 9 + 8) = err(ti, 4);
    }
    out.chi_iso_emu_per_mol = est.col(4) / 3.0;
    out.chi_iso_err_emu_per_mol = all_exact ? Eigen::VectorXd::Zero(n_t).eval() : Eigen::VectorXd(err.col(4) / 3.0);
    return out;
}

// ============================================================================
// 6. Canonical `(N_up, N_dn)` Kronecker Fermion `cTPQ` / `mTPQ` Engine
// ============================================================================

struct FermionHopInputCpp {
    int u = 0;
    int v = 0;
    cd t_up = cd(0.0, 0.0);
    cd t_down = cd(0.0, 0.0);
};

struct FermionScalarBondInputCpp {
    int u = 0;
    int v = 0;
    double coeff = 0.0;
};

struct FermionSingletPairProbeCpp {
    int a = 0;
    int b = 0;
    int c = 0;
    int d = 0;
};

struct FermionTpqOutputCpp {
    std::string method_used;
    std::string backend_used = "cpp20_kamestm";
    int n_orbitals = 0;
    int n_up = 0;
    int n_down = 0;
    int64_t sector_dimension = 0;
    int n_samples = 0;
    int n_deflated = 0;
    Eigen::VectorXd internal_energy_per_orbital_meV;
    Eigen::VectorXd internal_energy_err_meV;
    Eigen::VectorXd specific_heat_J_per_mol_K;
    Eigen::VectorXd specific_heat_err_J_per_mol_K;
    Eigen::VectorXd canonical_entropy_J_per_mol_K;
    Eigen::VectorXd canonical_entropy_err_J_per_mol_K;
    Eigen::VectorXd double_occupancy;
    Eigen::VectorXd double_occupancy_err;
    RowMajorMatd orbital_density;        // (n_T, n_orb)
    RowMajorMatd orbital_density_err;    // (n_T, n_orb)
    RowMajorMatd spin_bond_corr;         // (n_T, n_spin_probes)
    RowMajorMatd spin_bond_corr_err;
    RowMajorMatd pair_singlet_raw;       // (n_T, n_pair_probes)
    RowMajorMatd pair_singlet_conn;      // (n_T, n_pair_probes): ensemble-1RDM-Wick-subtracted!
    RowMajorMatd pair_singlet_conn_err;
    Eigen::VectorXd pair_onsite_swave_nonlocal_sum;
    Eigen::VectorXd pair_onsite_swave_nonlocal_err;
    Eigen::VectorXd mtpq_canonical_u_per_orbital_meV;
    Eigen::VectorXd mtpq_canonical_cv_J_mol_K;
    Eigen::VectorXd mtpq_canonical_s_J_mol_K;
};

class FastFermionKroneckerSectorCpp {
public:
    struct DirectedHop1P {
        std::vector<int32_t> src;
        std::vector<int32_t> dst;
        std::vector<double> sgn;
    };

    struct SpinBasis {
        int dim = 0;
        std::vector<uint64_t> masks;
        std::unordered_map<uint64_t, int32_t> lut;
        RowMajorMatd occ;  // (dim, n_orb) in {0, 1}
        Eigen::VectorXd diag_1p;
        std::vector<int32_t> hop_row;
        std::vector<int32_t> hop_col;
        std::vector<cd> hop_val;
    };

    FastFermionKroneckerSectorCpp(
        int n_orb,
        int n_up,
        int n_dn,
        const std::vector<FermionHopInputCpp>& hop_bonds,
        const std::vector<double>& u_onsite,
        const std::vector<double>& eps_onsite,
        const std::vector<FermionScalarBondInputCpp>& v_bonds,
        const std::vector<FermionScalarBondInputCpp>& j_bonds,
        const std::vector<FermionScalarBondInputCpp>& pair_hop_bonds,
        double hz
    )
        : n_orb_(n_orb),
          n_up_(n_up),
          n_dn_(n_dn),
          u_onsite_(u_onsite),
          v_bonds_(v_bonds),
          j_bonds_(j_bonds),
          pair_hop_bonds_(pair_hop_bonds) {
        if (n_orb_ < 2 || n_orb_ > 30) {
            throw std::invalid_argument("FastFermionKroneckerSectorCpp requires 2 <= n_orbitals <= 30.");
        }
        build_spin_basis_(n_up_, eps_onsite, -0.5 * hz, hop_bonds, true, up_);
        build_spin_basis_(n_dn_, eps_onsite, +0.5 * hz, hop_bonds, false, dn_);
        du_ = up_.dim;
        dd_ = dn_.dim;
        dim_ = static_cast<int64_t>(du_) * static_cast<int64_t>(dd_);

        // Precompute `(n_orb x n_orb)` directed 1-particle hop tables `c_i^dag c_j` for BOTH spins
        hops_up_.resize(static_cast<std::size_t>(n_orb_ * n_orb_));
        hops_dn_.resize(static_cast<std::size_t>(n_orb_ * n_orb_));
        for (int i = 0; i < n_orb_; ++i) {
            for (int j = 0; j < n_orb_; ++j) {
                if (i == j) continue;
                hops_up_[static_cast<std::size_t>(i * n_orb_ + j)] = build_1p_hop_(up_, i, j);
                hops_dn_[static_cast<std::size_t>(i * n_orb_ + j)] = build_1p_hop_(dn_, i, j);
            }
        }

        // Precompute full `du x dd` diagonal interaction energy table (`U`, `V`, `J_z S_u^z S_v^z`, `eps`, `hz`)
        diag_2p_ = RowMajorMatd::Zero(du_, dd_);
        for (int r = 0; r < du_; ++r) {
            for (int c = 0; c < dd_; ++c) {
                diag_2p_(r, c) = up_.diag_1p(r) + dn_.diag_1p(c);
            }
        }
        for (int i = 0; i < n_orb_; ++i) {
            if (std::abs(u_onsite_[static_cast<std::size_t>(i)]) > 1.0e-15) {
                const double ui = u_onsite_[static_cast<std::size_t>(i)];
                for (int r = 0; r < du_; ++r) {
                    if (up_.occ(r, i) < 0.5) continue;
                    for (int c = 0; c < dd_; ++c) {
                        if (dn_.occ(c, i) > 0.5) diag_2p_(r, c) += ui;
                    }
                }
            }
        }
        for (const auto& vb : v_bonds_) {
            if (std::abs(vb.coeff) <= 1.0e-15) continue;
            // Both intra-spin (already in diag_1p? No: keep all `V n_u n_v` here so it's crystal clear!)
            for (int r = 0; r < du_; ++r) {
                const double nu_u = up_.occ(r, vb.u);
                const double nv_u = up_.occ(r, vb.v);
                for (int c = 0; c < dd_; ++c) {
                    const double nu = nu_u + dn_.occ(c, vb.u);
                    const double nv = nv_u + dn_.occ(c, vb.v);
                    diag_2p_(r, c) += vb.coeff * nu * nv;
                }
            }
        }
        for (const auto& jb : j_bonds_) {
            if (std::abs(jb.coeff) <= 1.0e-15) continue;
            for (int r = 0; r < du_; ++r) {
                const double nu_u = up_.occ(r, jb.u);
                const double nv_u = up_.occ(r, jb.v);
                for (int c = 0; c < dd_; ++c) {
                    const double sz_u = 0.5 * (nu_u - dn_.occ(c, jb.u));
                    const double sz_v = 0.5 * (nv_u - dn_.occ(c, jb.v));
                    diag_2p_(r, c) += jb.coeff * sz_u * sz_v;
                }
            }
        }
    }

    int n_orb() const noexcept { return n_orb_; }
    int du() const noexcept { return du_; }
    int dd() const noexcept { return dd_; }
    int64_t dim() const noexcept { return dim_; }
    const SpinBasis& up() const noexcept { return up_; }
    const SpinBasis& dn() const noexcept { return dn_; }
    const DirectedHop1P& hop_up(int i, int j) const noexcept {
        return hops_up_[static_cast<std::size_t>(i * n_orb_ + j)];
    }
    const DirectedHop1P& hop_dn(int i, int j) const noexcept {
        return hops_dn_[static_cast<std::size_t>(i * n_orb_ + j)];
    }

    void apply(const VecCd& psi, VecCd& out) const {
        out.resize(static_cast<Eigen::Index>(dim_));
        Eigen::Map<const RowMajorMatcd> x(psi.data(), du_, dd_);
        Eigen::Map<RowMajorMatcd> y(out.data(), du_, dd_);

        // 1. Diagonal energy
        y.array() = x.array() * diag_2p_.array().cast<cd>();

        // 2. 1-particle up-spin & down-spin hoppings
        for (std::size_t idx = 0; idx < up_.hop_row.size(); ++idx) {
            y.row(up_.hop_row[idx]).noalias() += up_.hop_val[idx] * x.row(up_.hop_col[idx]);
        }
        for (std::size_t idx = 0; idx < dn_.hop_row.size(); ++idx) {
            y.col(dn_.hop_row[idx]).noalias() += dn_.hop_val[idx] * x.col(dn_.hop_col[idx]);
        }

        // 3. Spin-flip exchange `0.5 J (S_u^+ S_v^- + S_u^- S_v^+) = -0.5 J (c_{u,up}^dag c_{v,up} c_{v,dn}^dag c_{u,dn} + h.c.)`
        for (const auto& jb : j_bonds_) {
            if (std::abs(jb.coeff) <= 1.0e-15 || jb.u == jb.v) continue;
            const double w = -0.5 * jb.coeff;
            const auto& u_uv = hop_up(jb.u, jb.v);
            const auto& d_vu = hop_dn(jb.v, jb.u);
            for (std::size_t ku = 0; ku < u_uv.src.size(); ++ku) {
                const int ru_s = u_uv.src[ku];
                const int ru_d = u_uv.dst[ku];
                const double su = w * u_uv.sgn[ku];
                for (std::size_t kd = 0; kd < d_vu.src.size(); ++kd) {
                    const int cd_s = d_vu.src[kd];
                    const int cd_d = d_vu.dst[kd];
                    const double s_tot = su * d_vu.sgn[kd];
                    y(ru_d, cd_d) += s_tot * x(ru_s, cd_s);
                    y(ru_s, cd_s) += s_tot * x(ru_d, cd_d);
                }
            }
        }

        // 4. Kanamori pair-hopping `J_pair (c_{u,up}^dag c_{u,dn}^dag c_{v,dn} c_{v,up} + h.c.)`
        //    `= +J_pair (c_{u,up}^dag c_{v,up})(c_{u,dn}^dag c_{v,dn}) + h.c.`
        for (const auto& pb : pair_hop_bonds_) {
            if (std::abs(pb.coeff) <= 1.0e-15 || pb.u == pb.v) continue;
            const auto& u_uv = hop_up(pb.u, pb.v);
            const auto& d_uv = hop_dn(pb.u, pb.v);
            for (std::size_t ku = 0; ku < u_uv.src.size(); ++ku) {
                const int ru_s = u_uv.src[ku];
                const int ru_d = u_uv.dst[ku];
                const double su = pb.coeff * u_uv.sgn[ku];
                for (std::size_t kd = 0; kd < d_uv.src.size(); ++kd) {
                    const int cd_s = d_uv.src[kd];
                    const int cd_d = d_uv.dst[kd];
                    const double s_tot = su * d_uv.sgn[kd];
                    y(ru_d, cd_d) += s_tot * x(ru_s, cd_s);
                    y(ru_s, cd_s) += s_tot * x(ru_d, cd_d);
                }
            }
        }
    }

    MatCd build_dense() const {
        if (dim_ > 4096) {
            throw std::invalid_argument("Dense fermion sector matrix limited to dim <= 4096.");
        }
        MatCd h = MatCd::Zero(static_cast<Eigen::Index>(dim_), static_cast<Eigen::Index>(dim_));
        VecCd ecol = VecCd::Zero(static_cast<Eigen::Index>(dim_));
        VecCd hv;
        for (int64_t c = 0; c < dim_; ++c) {
            ecol(static_cast<Eigen::Index>(c)) = cd(1.0, 0.0);
            apply(ecol, hv);
            h.col(static_cast<Eigen::Index>(c)) = hv;
            ecol(static_cast<Eigen::Index>(c)) = cd(0.0, 0.0);
        }
        return 0.5 * (h + h.adjoint());
    }

    // Evaluates all 1-body (`G_up`, `G_dn`, `dbl_occ`), spin-bond (`<S_u . S_v>`), on-site s-wave pair,
    // and arbitrary singlet bond-pair raw expectations `<Delta_{ab}^dag Delta_{cd}>` on normalized `psi`!
    void measure_snapshot(
        const VecCd& psi_norm,
        const std::vector<std::pair<int, int>>& spin_probes,
        const std::vector<FermionSingletPairProbeCpp>& pair_probes,
        double& out_mean_dbl_occ,
        Eigen::VectorXd& out_orb_density,
        Eigen::MatrixXcd& out_g_up,
        Eigen::MatrixXcd& out_g_dn,
        Eigen::VectorXd& out_spin_corr,
        Eigen::MatrixXd& out_pair_onsite_raw,
        Eigen::VectorXd& out_pair_singlet_raw
    ) const {
        Eigen::Map<const RowMajorMatcd> x(psi_norm.data(), du_, dd_);
        RowMajorMatd x2(du_, dd_);
        for (int r = 0; r < du_; ++r) {
            for (int c = 0; c < dd_; ++c) {
                x2(r, c) = std::norm(x(r, c));
            }
        }
        const Eigen::VectorXd p_up = x2.rowwise().sum();
        const Eigen::VectorXd p_dn = x2.colwise().sum().transpose();
        const Eigen::VectorXd n_up = up_.occ.transpose() * p_up;
        const Eigen::VectorXd n_dn = dn_.occ.transpose() * p_dn;
        out_orb_density = n_up + n_dn;

        const RowMajorMatd up_x2 = up_.occ.transpose() * x2;
        Eigen::VectorXd dbl(n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            dbl(i) = up_x2.row(i).dot(dn_.occ.col(i));
        }
        out_mean_dbl_occ = dbl.mean();

        out_g_up = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);
        out_g_dn = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            out_g_up(i, i) = cd(n_up(i), 0.0);
            out_g_dn(i, i) = cd(n_dn(i), 0.0);
        }
        for (int i = 0; i < n_orb_; ++i) {
            for (int j = i + 1; j < n_orb_; ++j) {
                const auto& u_ij = hop_up(i, j);
                const auto& d_ij = hop_dn(i, j);
                cd gu(0.0, 0.0), gd(0.0, 0.0);
                for (std::size_t k = 0; k < u_ij.src.size(); ++k) {
                    const double s = u_ij.sgn[k];
                    const int sr = u_ij.src[k];
                    const int ds = u_ij.dst[k];
                    for (int c = 0; c < dd_; ++c) gu += s * std::conj(x(ds, c)) * x(sr, c);
                }
                for (std::size_t l = 0; l < d_ij.src.size(); ++l) {
                    const double s = d_ij.sgn[l];
                    const int sr = d_ij.src[l];
                    const int ds = d_ij.dst[l];
                    for (int r = 0; r < du_; ++r) gd += s * std::conj(x(r, ds)) * x(r, sr);
                }
                out_g_up(i, j) = gu;
                out_g_up(j, i) = std::conj(gu);
                out_g_dn(i, j) = gd;
                out_g_dn(j, i) = std::conj(gd);
            }
        }

        // Helper evaluating `< (c_{p,up}^dag c_{q,up}) (c_{r,dn}^dag c_{s,dn}) >` for arbitrary `(p, q)` and `(r, s)`
        auto eval_up_dn_bilinear = [&](int p, int q, int r, int s) -> double {
            if (p == q && r == s) {
                return up_x2.row(p).dot(dn_.occ.col(r));
            }
            if (p == q) {
                const auto& d_rs = hop_dn(r, s);
                cd acc(0.0, 0.0);
                for (int ru = 0; ru < du_; ++ru) {
                    if (up_.occ(ru, p) < 0.5) continue;
                    for (std::size_t l = 0; l < d_rs.src.size(); ++l) {
                        acc += d_rs.sgn[l] * std::conj(x(ru, d_rs.dst[l])) * x(ru, d_rs.src[l]);
                    }
                }
                return std::real(acc);
            }
            if (r == s) {
                const auto& u_pq = hop_up(p, q);
                cd acc(0.0, 0.0);
                for (int cd_i = 0; cd_i < dd_; ++cd_i) {
                    if (dn_.occ(cd_i, r) < 0.5) continue;
                    for (std::size_t k = 0; k < u_pq.src.size(); ++k) {
                        acc += u_pq.sgn[k] * std::conj(x(u_pq.dst[k], cd_i)) * x(u_pq.src[k], cd_i);
                    }
                }
                return std::real(acc);
            }
            const auto& u_pq = hop_up(p, q);
            const auto& d_rs = hop_dn(r, s);
            cd acc(0.0, 0.0);
            for (std::size_t k = 0; k < u_pq.src.size(); ++k) {
                const double su = u_pq.sgn[k];
                const int us = u_pq.src[k];
                const int ud = u_pq.dst[k];
                for (std::size_t l = 0; l < d_rs.src.size(); ++l) {
                    acc += (su * d_rs.sgn[l]) * std::conj(x(ud, d_rs.dst[l])) * x(us, d_rs.src[l]);
                }
            }
            return std::real(acc);
        };

        out_spin_corr.resize(static_cast<Eigen::Index>(spin_probes.size()));
        for (std::size_t si = 0; si < spin_probes.size(); ++si) {
            const auto [u, v] = spin_probes[si];
            if (u == v) {
                out_spin_corr(static_cast<Eigen::Index>(si)) = 0.75 * (n_up(u) + n_dn(u) - 2.0 * dbl(u));
            } else {
                double szz = 0.0;
                for (int r = 0; r < du_; ++r) {
                    const double nu_u = up_.occ(r, u);
                    const double nv_u = up_.occ(r, v);
                    for (int c = 0; c < dd_; ++c) {
                        const double sz_u = 0.5 * (nu_u - dn_.occ(c, u));
                        const double sz_v = 0.5 * (nv_u - dn_.occ(c, v));
                        szz += x2(r, c) * sz_u * sz_v;
                    }
                }
                const double sf = 2.0 * eval_up_dn_bilinear(u, v, v, u);
                out_spin_corr(static_cast<Eigen::Index>(si)) = szz - 0.5 * sf;
            }
        }

        out_pair_onsite_raw = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            out_pair_onsite_raw(i, i) = dbl(i);
            for (int j = i + 1; j < n_orb_; ++j) {
                const double pij = eval_up_dn_bilinear(i, j, i, j);
                out_pair_onsite_raw(i, j) = pij;
                out_pair_onsite_raw(j, i) = pij;
            }
        }

        out_pair_singlet_raw.resize(static_cast<Eigen::Index>(pair_probes.size()));
        for (std::size_t pi = 0; pi < pair_probes.size(); ++pi) {
            const auto& pr = pair_probes[pi];
            // Exact 4-term decomposition of `<Delta_{ab}^dag Delta_{cd}>` with `Delta_{ab} = (c_{a,dn} c_{b,up} - c_{a,up} c_{b,dn}) / sqrt(2)`:
            // `0.5 * [ <(c_{b,up}^dag c_{d,up})(c_{a,dn}^dag c_{c,dn})>
            //        + <(c_{b,up}^dag c_{c,up})(c_{a,dn}^dag c_{d,dn})>
            //        + <(c_{a,up}^dag c_{d,up})(c_{b,dn}^dag c_{c,dn})>
            //        + <(c_{a,up}^dag c_{c,up})(c_{b,dn}^dag c_{d,dn})> ]`
            const double val = 0.5 * (
                eval_up_dn_bilinear(pr.b, pr.d, pr.a, pr.c) +
                eval_up_dn_bilinear(pr.b, pr.c, pr.a, pr.d) +
                eval_up_dn_bilinear(pr.a, pr.d, pr.b, pr.c) +
                eval_up_dn_bilinear(pr.a, pr.c, pr.b, pr.d)
            );
            out_pair_singlet_raw(static_cast<Eigen::Index>(pi)) = val;
        }
    }

private:
    static double fermion_hop_sign_(uint64_t mask, int dst, int src) noexcept {
        const int lo = std::min(dst, src);
        const int hi = std::max(dst, src);
        if (hi - lo <= 1) return 1.0;
        const uint64_t between = ((uint64_t{1} << static_cast<unsigned>(hi)) - 1ULL) ^
                                 ((uint64_t{1} << static_cast<unsigned>(lo + 1)) - 1ULL);
        return (std::popcount(mask & between) & 1) ? -1.0 : 1.0;
    }

    void build_spin_basis_(
        int n_part,
        const std::vector<double>& eps,
        double zeeman_shift,
        const std::vector<FermionHopInputCpp>& hops,
        bool is_up,
        SpinBasis& out_b
    ) const {
        out_b.masks.clear();
        out_b.lut.clear();
        if (n_part == 0) {
            out_b.masks.push_back(0ULL);
            out_b.lut.emplace(0ULL, 0);
        } else {
            std::vector<int> idx(static_cast<std::size_t>(n_part));
            for (int i = 0; i < n_part; ++i) idx[static_cast<std::size_t>(i)] = i;
            while (true) {
                uint64_t m = 0ULL;
                for (int i = 0; i < n_part; ++i) {
                    m |= (uint64_t{1} << static_cast<unsigned>(idx[static_cast<std::size_t>(i)]));
                }
                out_b.lut.emplace(m, static_cast<int32_t>(out_b.masks.size()));
                out_b.masks.push_back(m);
                int p = n_part - 1;
                while (p >= 0 && idx[static_cast<std::size_t>(p)] == n_orb_ - n_part + p) --p;
                if (p < 0) break;
                ++idx[static_cast<std::size_t>(p)];
                for (int j = p + 1; j < n_part; ++j) {
                    idx[static_cast<std::size_t>(j)] = idx[static_cast<std::size_t>(j - 1)] + 1;
                }
            }
        }
        out_b.dim = static_cast<int>(out_b.masks.size());
        out_b.occ = RowMajorMatd::Zero(out_b.dim, n_orb_);
        out_b.diag_1p = Eigen::VectorXd::Zero(out_b.dim);
        for (int r = 0; r < out_b.dim; ++r) {
            const uint64_t m = out_b.masks[static_cast<std::size_t>(r)];
            double d = 0.0;
            for (int o = 0; o < n_orb_; ++o) {
                if ((m >> static_cast<unsigned>(o)) & 1ULL) {
                    out_b.occ(r, o) = 1.0;
                    d += eps[static_cast<std::size_t>(o)] + zeeman_shift;
                }
            }
            out_b.diag_1p(r) = d;
        }
        for (const auto& hb : hops) {
            const cd t_val = is_up ? hb.t_up : hb.t_down;
            if (std::abs(t_val) <= 1.0e-15 || hb.u == hb.v) continue;
            // Convention: `-t * c_u^dag c_v - conj(t) * c_v^dag c_u`
            for (int col = 0; col < out_b.dim; ++col) {
                const uint64_t m = out_b.masks[static_cast<std::size_t>(col)];
                const bool has_u = ((m >> static_cast<unsigned>(hb.u)) & 1ULL) != 0ULL;
                const bool has_v = ((m >> static_cast<unsigned>(hb.v)) & 1ULL) != 0ULL;
                if (!has_u && has_v) {
                    const double s = fermion_hop_sign_(m, hb.u, hb.v);
                    const uint64_t m2 = m ^ (uint64_t{1} << static_cast<unsigned>(hb.u)) ^
                                        (uint64_t{1} << static_cast<unsigned>(hb.v));
                    const int32_t row = out_b.lut.at(m2);
                    out_b.hop_row.push_back(row);
                    out_b.hop_col.push_back(col);
                    out_b.hop_val.push_back(-t_val * s);
                } else if (has_u && !has_v) {
                    const double s = fermion_hop_sign_(m, hb.v, hb.u);
                    const uint64_t m2 = m ^ (uint64_t{1} << static_cast<unsigned>(hb.u)) ^
                                        (uint64_t{1} << static_cast<unsigned>(hb.v));
                    const int32_t row = out_b.lut.at(m2);
                    out_b.hop_row.push_back(row);
                    out_b.hop_col.push_back(col);
                    out_b.hop_val.push_back(-std::conj(t_val) * s);
                }
            }
        }
    }

    DirectedHop1P build_1p_hop_(const SpinBasis& b, int dst_orb, int src_orb) const {
        DirectedHop1P out;
        for (int col = 0; col < b.dim; ++col) {
            const uint64_t m = b.masks[static_cast<std::size_t>(col)];
            if (((m >> static_cast<unsigned>(src_orb)) & 1ULL) &&
                !((m >> static_cast<unsigned>(dst_orb)) & 1ULL)) {
                const double s = fermion_hop_sign_(m, dst_orb, src_orb);
                const uint64_t m2 = m ^ (uint64_t{1} << static_cast<unsigned>(src_orb)) ^
                                    (uint64_t{1} << static_cast<unsigned>(dst_orb));
                out.src.push_back(col);
                out.dst.push_back(b.lut.at(m2));
                out.sgn.push_back(s);
            }
        }
        return out;
    }

    int n_orb_ = 0;
    int n_up_ = 0;
    int n_dn_ = 0;
    int du_ = 0;
    int dd_ = 0;
    int64_t dim_ = 0;
    std::vector<double> u_onsite_;
    std::vector<FermionScalarBondInputCpp> v_bonds_;
    std::vector<FermionScalarBondInputCpp> j_bonds_;
    std::vector<FermionScalarBondInputCpp> pair_hop_bonds_;
    SpinBasis up_;
    SpinBasis dn_;
    RowMajorMatd diag_2p_;
    std::vector<DirectedHop1P> hops_up_;
    std::vector<DirectedHop1P> hops_dn_;
};

inline FermionTpqOutputCpp run_tpq_fermion_sector_impl(
    const FastFermionKroneckerSectorCpp& fop,
    const std::vector<std::pair<int, int>>& spin_probes,
    const std::vector<FermionSingletPairProbeCpp>& pair_probes,
    const Eigen::VectorXd& temps_K,
    const std::string& ensemble_mode,
    bool use_exact,
    int n_samples,
    int n_deflate,
    int mtpq_max_steps,
    uint64_t seed
) {
    const int n_t = static_cast<int>(temps_K.size());
    const int n_orb = fop.n_orb();
    const int64_t dim = fop.dim();
    for (const auto& sp_b : spin_probes) {
        if (sp_b.first < 0 || sp_b.first >= n_orb || sp_b.second < 0 || sp_b.second >= n_orb) {
            throw std::out_of_range("spin_probes site index out of range [0, n_orbitals).");
        }
    }
    for (const auto& pp_q : pair_probes) {
        if (pp_q.a < 0 || pp_q.a >= n_orb || pp_q.b < 0 || pp_q.b >= n_orb ||
            pp_q.c < 0 || pp_q.c >= n_orb || pp_q.d < 0 || pp_q.d >= n_orb) {
            throw std::out_of_range("pair_probes site index out of range [0, n_orbitals).");
        }
    }
    const int n_sp = static_cast<int>(spin_probes.size());
    const int n_pp = static_cast<int>(pair_probes.size());
    const int n_g_elems = n_orb * n_orb;  // Re & Im of G_up and G_dn for exact ensemble Wick subtraction!
    const int n_sw_off = (n_orb * (n_orb - 1)) / 2;

    Eigen::VectorXd betas(n_t);
    for (int ti = 0; ti < n_t; ++ti) betas(ti) = 1.0 / (kKbMeVPerK * temps_K(ti));

    // Layout of linear trace accumulators per temperature `ti`:
    //   0: Z_scaled
    //   1: dE * Z
    //   2: (var + dE^2) * Z
    //   3: dbl_occ * Z
    //   [4 .. 4 + n_orb): orb_density * Z
    //   [4 + n_orb .. 4 + n_orb + n_sp): spin_corr * Z
    //   [.. + n_pp): pair_singlet_raw * Z
    //   [.. + n_sw_off): pair_onsite_offdiag_raw * Z
    //   [.. + 4 * n_g_elems): Re(G_up), Im(G_up), Re(G_dn), Im(G_dn) * Z
    const int col_dens = 4;
    const int col_sp = col_dens + n_orb;
    const int col_pp = col_sp + n_sp;
    const int col_sw = col_pp + n_pp;
    const int col_g = col_sw + n_sw_off;
    const int total_cols = col_g + 4 * n_g_elems;

    auto pack_snapshot_obs = [&](
        RowMajorMatd& dst_row_mat,
        int ti,
        double weight,
        double dbl_occ,
        const Eigen::VectorXd& orb_dens,
        const Eigen::MatrixXcd& g_up,
        const Eigen::MatrixXcd& g_dn,
        const Eigen::VectorXd& sp_c,
        const Eigen::MatrixXd& sw_raw,
        const Eigen::VectorXd& pp_raw
    ) {
        dst_row_mat(ti, 3) += weight * dbl_occ;
        for (int i = 0; i < n_orb; ++i) dst_row_mat(ti, col_dens + i) += weight * orb_dens(i);
        for (int i = 0; i < n_sp; ++i) dst_row_mat(ti, col_sp + i) += weight * sp_c(i);
        for (int i = 0; i < n_pp; ++i) dst_row_mat(ti, col_pp + i) += weight * pp_raw(i);
        int sw_idx = 0;
        for (int i = 0; i < n_orb; ++i) {
            for (int j = i + 1; j < n_orb; ++j) {
                dst_row_mat(ti, col_sw + sw_idx) += weight * sw_raw(i, j);
                ++sw_idx;
            }
        }
        for (int i = 0; i < n_orb; ++i) {
            for (int j = 0; j < n_orb; ++j) {
                const int flat = i * n_orb + j;
                dst_row_mat(ti, col_g + flat) += weight * std::real(g_up(i, j));
                dst_row_mat(ti, col_g + n_g_elems + flat) += weight * std::imag(g_up(i, j));
                dst_row_mat(ti, col_g + 2 * n_g_elems + flat) += weight * std::real(g_dn(i, j));
                dst_row_mat(ti, col_g + 3 * n_g_elems + flat) += weight * std::imag(g_dn(i, j));
            }
        }
    };

    auto decode_nonlinear_obs = [&](
        const RowMajorMatd& mean_arr,
        const Eigen::VectorXd& log_scale,
        const Eigen::VectorXd& e_anchor
    ) -> RowMajorMatd {
        // Output columns:
        //   0: u_per_orb, 1: cv, 2: s_canon, 3: dbl_occ, 4: onsite_swave_nonlocal_conn_sum,
        //   [5 .. 5 + n_orb): orb_dens,
        //   [.. + n_sp): spin_corr,
        //   [.. + n_pp): pair_singlet_raw,
        //   [.. + n_pp): pair_singlet_conn (Wick-subtracted!)
        const int out_cols = 5 + n_orb + n_sp + 2 * n_pp;
        RowMajorMatd res = RowMajorMatd::Zero(n_t, out_cols);
        for (int ti = 0; ti < n_t; ++ti) {
            const double z_sc = std::max(mean_arr(ti, 0), 1.0e-300);
            const double de_m = mean_arr(ti, 1) / z_sc;
            const double e_tot = e_anchor(ti) + de_m;
            const double var_e = std::max(0.0, (mean_arr(ti, 2) / z_sc) - de_m * de_m);
            const double bv = betas(ti);
            const double ln_z = log_scale(ti) + std::log(z_sc);

            res(ti, 0) = e_tot / static_cast<double>(n_orb);
            res(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_orb)) * (bv * bv * var_e);
            res(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_orb)) * (ln_z + bv * e_tot);
            res(ti, 3) = mean_arr(ti, 3) / z_sc;

            Eigen::MatrixXcd g_up(n_orb, n_orb);
            Eigen::MatrixXcd g_dn(n_orb, n_orb);
            for (int i = 0; i < n_orb; ++i) {
                for (int j = 0; j < n_orb; ++j) {
                    const int fl = i * n_orb + j;
                    g_up(i, j) = cd(mean_arr(ti, col_g + fl) / z_sc,
                                    mean_arr(ti, col_g + n_g_elems + fl) / z_sc);
                    g_dn(i, j) = cd(mean_arr(ti, col_g + 2 * n_g_elems + fl) / z_sc,
                                    mean_arr(ti, col_g + 3 * n_g_elems + fl) / z_sc);
                }
            }

            double sw_conn_sum = 0.0;
            int sw_idx = 0;
            for (int i = 0; i < n_orb; ++i) {
                for (int j = i + 1; j < n_orb; ++j) {
                    const double raw_ij = mean_arr(ti, col_sw + sw_idx) / z_sc;
                    const double wick_ij = std::real(g_up(i, j) * g_dn(i, j));
                    sw_conn_sum += 2.0 * (raw_ij - wick_ij);
                    ++sw_idx;
                }
            }
            res(ti, 4) = sw_conn_sum / static_cast<double>(n_orb);

            int oc = 5;
            for (int i = 0; i < n_orb; ++i) res(ti, oc + i) = mean_arr(ti, col_dens + i) / z_sc;
            oc += n_orb;
            for (int i = 0; i < n_sp; ++i) res(ti, oc + i) = mean_arr(ti, col_sp + i) / z_sc;
            oc += n_sp;
            for (int i = 0; i < n_pp; ++i) {
                const double raw_p = mean_arr(ti, col_pp + i) / z_sc;
                const auto& pr = pair_probes[static_cast<std::size_t>(i)];
                const double wick_p = 0.5 * std::real(
                    g_up(pr.b, pr.d) * g_dn(pr.a, pr.c) +
                    g_up(pr.b, pr.c) * g_dn(pr.a, pr.d) +
                    g_up(pr.a, pr.d) * g_dn(pr.b, pr.c) +
                    g_up(pr.a, pr.c) * g_dn(pr.b, pr.d)
                );
                res(ti, oc + i) = raw_p;
                res(ti, oc + n_pp + i) = raw_p - wick_p;
            }
        }
        return res;
    };

    FermionTpqOutputCpp out;
    out.n_orbitals = n_orb;
    out.n_up = 0;
    out.n_down = 0;
    out.sector_dimension = dim;

    if (use_exact) {
        MatCd hd = fop.build_dense();
        Eigen::SelfAdjointEigenSolver<MatCd> es(hd);
        const Eigen::VectorXd ew = es.eigenvalues();
        const MatCd& ve = es.eigenvectors();
        const double e0 = ew(0);
        const Eigen::VectorXd erel = ew.array() - e0;

        RowMajorMatd exact_acc = RowMajorMatd::Zero(n_t, total_cols);
        Eigen::VectorXd log_scale(n_t);
        Eigen::VectorXd e_anchor = Eigen::VectorXd::Constant(n_t, e0);
        std::vector<Eigen::VectorXd> p_by_t(static_cast<std::size_t>(n_t));

        for (int ti = 0; ti < n_t; ++ti) {
            const double bv = betas(ti);
            const Eigen::VectorXd bp = (-bv * erel.array()).exp().matrix();
            const double z_rel = std::max(bp.sum(), 1.0e-300);
            p_by_t[static_cast<std::size_t>(ti)] = bp / z_rel;
            log_scale(ti) = -bv * e0 + std::log(z_rel);
            const double em = p_by_t[static_cast<std::size_t>(ti)].dot(erel);
            const Eigen::VectorXd de = erel.array() - em;
            exact_acc(ti, 0) = 1.0;
            exact_acc(ti, 1) = em;
            exact_acc(ti, 2) = p_by_t[static_cast<std::size_t>(ti)].dot(de.cwiseProduct(de)) + em * em;
        }

        double dbl_n = 0.0;
        Eigen::VectorXd dens_n, sp_n, pp_n;
        Eigen::MatrixXcd gu_n, gd_n;
        Eigen::MatrixXd sw_n;
        for (int n = 0; n < static_cast<int>(dim); ++n) {
            fop.measure_snapshot(VecCd(ve.col(n)), spin_probes, pair_probes, dbl_n, dens_n, gu_n, gd_n, sp_n, sw_n, pp_n);
            for (int ti = 0; ti < n_t; ++ti) {
                const double pn = p_by_t[static_cast<std::size_t>(ti)](n);
                if (pn > 1.0e-18) {
                    pack_snapshot_obs(exact_acc, ti, pn, dbl_n, dens_n, gu_n, gd_n, sp_n, sw_n, pp_n);
                }
            }
        }

        const RowMajorMatd est = decode_nonlinear_obs(exact_acc, log_scale, e_anchor);
        out.method_used = "exact_sector";
        out.n_samples = 0;
        out.internal_energy_per_orbital_meV = est.col(0);
        out.internal_energy_err_meV = Eigen::VectorXd::Zero(n_t);
        out.specific_heat_J_per_mol_K = est.col(1);
        out.specific_heat_err_J_per_mol_K = Eigen::VectorXd::Zero(n_t);
        out.canonical_entropy_J_per_mol_K = est.col(2);
        out.canonical_entropy_err_J_per_mol_K = Eigen::VectorXd::Zero(n_t);
        out.double_occupancy = est.col(3);
        out.double_occupancy_err = Eigen::VectorXd::Zero(n_t);
        out.pair_onsite_swave_nonlocal_sum = est.col(4);
        out.pair_onsite_swave_nonlocal_err = Eigen::VectorXd::Zero(n_t);
        out.orbital_density = est.middleCols(5, n_orb);
        out.orbital_density_err = RowMajorMatd::Zero(n_t, n_orb);
        out.spin_bond_corr = est.middleCols(5 + n_orb, n_sp);
        out.spin_bond_corr_err = RowMajorMatd::Zero(n_t, n_sp);
        out.pair_singlet_raw = est.middleCols(5 + n_orb + n_sp, n_pp);
        out.pair_singlet_conn = est.middleCols(5 + n_orb + n_sp + n_pp, n_pp);
        out.pair_singlet_conn_err = RowMajorMatd::Zero(n_t, n_pp);
        return out;
    }

    const int r_samples = std::max(2, n_samples);
    const bool do_mtpq = (ensemble_mode == "mtpq" || ensemble_mode == "both");
    std::vector<int> order(static_cast<std::size_t>(n_t));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return betas(a) < betas(b); });

    auto apply_fn = [&](const VecCd& v, VecCd& w) { fop.apply(v, w); };
    const auto [elo, ehi] = estimate_spectral_bounds_3term(apply_fn, dim, seed, 36);
    const double c_c = 0.5 * (ehi + elo);
    const double a_hw = std::max(1.0e-12, 0.5 * (ehi - elo));
    const double inv_a = 1.0 / a_hw;
    const double e_top = ehi;

    auto [ew_low, v_low] = deflate_low_eigenstates_cpp(apply_fn, dim, std::max(0, n_deflate), seed);
    const int k_def = static_cast<int>(v_low.cols());
    const int64_t dim_q = dim - static_cast<int64_t>(k_def);
    const MatCd* v_def_ptr = (k_def > 0) ? &v_low : nullptr;

    int k_mtpq = mtpq_max_steps;
    if (k_mtpq <= 0) {
        k_mtpq = static_cast<int>(std::clamp(std::ceil(1.35 * betas(order.back()) * (e_top - elo) + 48.0), 64.0, 5000.0));
    }

    struct FermSampleRec {
        Eigen::VectorXd log_z_q;
        Eigen::VectorXd e1_q;
        Eigen::VectorXd var_q;
        RowMajorMatd obs_unweighted;  // uses weight = 1.0 per T; rescaled by `wq` after global `log_scale`!
        Eigen::VectorXd mtpq_log_z_q;
        Eigen::VectorXd mtpq_e1_q;
        Eigen::VectorXd mtpq_var_q;
    };

    std::vector<FermSampleRec> records(static_cast<std::size_t>(r_samples));
    parallel_for_std_threads(static_cast<std::size_t>(r_samples), [&](std::size_t s_sz) {
        if (tls_stop_requested()) return;
        FermSampleRec rec;
        rec.log_z_q = Eigen::VectorXd::Constant(n_t, -1.0e300);
        rec.e1_q = Eigen::VectorXd::Zero(n_t);
        rec.var_q = Eigen::VectorXd::Zero(n_t);
        rec.obs_unweighted = RowMajorMatd::Zero(n_t, total_cols);
        rec.mtpq_log_z_q = Eigen::VectorXd::Constant(n_t, -1.0e300);
        rec.mtpq_e1_q = Eigen::VectorXd::Zero(n_t);
        rec.mtpq_var_q = Eigen::VectorXd::Zero(n_t);

        if (dim_q <= 0) {
            records[s_sz] = std::move(rec);
            return;
        }
        SplitMix64Rng rng(derive_stream_seed(seed, 0xFE83104ULL, static_cast<uint64_t>(s_sz)));
        VecCd psi0(static_cast<Eigen::Index>(dim));
        for (int64_t i = 0; i < dim; ++i) psi0(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
        project_out_deflated_twice(v_def_ptr, psi0);
        psi0 /= std::max(1.0e-30, psi0.norm());

        // cTPQ cooling pass
        {
            VecCd psi = psi0;
            double ell = 0.5 * std::log(static_cast<double>(dim_q));
            double b_prev = 0.0;
            VecCd v_prev, v_cur, v_nxt, phi_acc, h_psi;
            double dbl_v = 0.0;
            Eigen::VectorXd dens_v, sp_v, pp_v;
            Eigen::MatrixXcd gu_v, gd_v;
            Eigen::MatrixXd sw_v;

            for (int ord_i = 0; ord_i < n_t; ++ord_i) {
                if (tls_stop_requested()) return;
                const int ti = order[static_cast<std::size_t>(ord_i)];
                const double db = betas(ti) - b_prev;
                if (db > 0.0) {
                    const double a_tot = 0.5 * db * a_hw;
                    const int n_sub = std::max(1, static_cast<int>(std::ceil(a_tot / 2.5)));
                    const double db_sub = db / static_cast<double>(n_sub);
                    const double alpha = 0.5 * db_sub * a_hw;
                    const auto ti_bess = scaled_bessel_i_series(alpha, 1.0e-15);
                    const int mc = static_cast<int>(ti_bess.size()) - 1;
                    for (int sub = 0; sub < n_sub; ++sub) {
                        v_prev = psi;
                        phi_acc = ti_bess[0] * v_prev;
                        if (mc >= 1) {
                            fop.apply(v_prev, v_cur);
                            v_cur.noalias() -= c_c * v_prev;
                            v_cur *= inv_a;
                            project_out_deflated_twice(v_def_ptr, v_cur);
                            phi_acc.noalias() += (-2.0 * ti_bess[1]) * v_cur;
                            for (int n = 1; n < mc; ++n) {
                                fop.apply(v_cur, v_nxt);
                                v_nxt.noalias() -= c_c * v_cur;
                                v_nxt *= (2.0 * inv_a);
                                v_nxt.noalias() -= v_prev;
                                project_out_deflated_twice(v_def_ptr, v_nxt);
                                const double wn1 =
                                    (((n + 1) & 1) ? -2.0 : 2.0) * ti_bess[static_cast<std::size_t>(n + 1)];
                                phi_acc.noalias() += wn1 * v_nxt;
                                v_prev.swap(v_cur);
                                v_cur.swap(v_nxt);
                            }
                        }
                        project_out_deflated_twice(v_def_ptr, phi_acc);
                        const double rn = std::max(1.0e-300, phi_acc.norm());
                        psi = phi_acc / rn;
                        ell += std::log(rn) + alpha - 0.5 * db_sub * c_c;
                    }
                }
                b_prev = betas(ti);
                fop.apply(psi, h_psi);
                const double e1 = std::real(psi.dot(h_psi));
                rec.log_z_q(ti) = 2.0 * ell;
                rec.e1_q(ti) = e1;
                rec.var_q(ti) = std::max(0.0, (h_psi - e1 * psi).squaredNorm());
                fop.measure_snapshot(psi, spin_probes, pair_probes, dbl_v, dens_v, gu_v, gd_v, sp_v, sw_v, pp_v);
                pack_snapshot_obs(rec.obs_unweighted, ti, 1.0, dbl_v, dens_v, gu_v, gd_v, sp_v, sw_v, pp_v);
            }
        }

        if (do_mtpq) {
            VecCd psi_k = psi0;
            VecCd w_k;
            double log_g2k = std::log(static_cast<double>(dim_q));
            std::vector<double> ek_h, vk_h, nuk_h, lg_h;
            for (int k = 0; k <= k_mtpq; ++k) {
                fop.apply(psi_k, w_k);
                project_out_deflated_twice(v_def_ptr, w_k);
                const double ek = std::real(psi_k.dot(w_k));
                const double vk = std::max(0.0, (w_k - ek * psi_k).squaredNorm());
                ek_h.push_back(ek);
                vk_h.push_back(vk);
                lg_h.push_back(log_g2k);
                if (k == k_mtpq) {
                    nuk_h.push_back(std::max(1.0e-12, e_top - ek));
                    break;
                }
                w_k = e_top * psi_k - w_k;
                project_out_deflated_twice(v_def_ptr, w_k);
                const double nu = std::max(1.0e-300, w_k.norm());
                nuk_h.push_back(nu);
                psi_k = w_k / nu;
                log_g2k += 2.0 * std::log(nu);
            }
            const int m_tot = 2 * k_mtpq + 1;
            double eref = *std::min_element(ek_h.begin(), ek_h.end()) - 1.0e-6;
            const double dtop = e_top - eref;
            std::vector<double> lgm(m_tot), etm(m_tot), e2m(m_tot), lfact(m_tot, 0.0);
            for (int m = 1; m < m_tot; ++m) lfact[m] = lfact[m - 1] + std::log(static_cast<double>(m));
            for (int k = 0; k <= k_mtpq; ++k) {
                const double ek = ek_h[k];
                const double vk = vk_h[k];
                const double dt = std::max(1.0e-14, e_top - ek);
                const double et = std::max(0.0, ek - eref);
                lgm[2 * k] = lg_h[k];
                etm[2 * k] = et;
                e2m[2 * k] = et * et + vk;
                if (k < k_mtpq) {
                    const double nu = nuk_h[k];
                    const double etn = std::max(0.0, ek_h[k + 1] - eref);
                    lgm[2 * k + 1] = lg_h[k] + std::log(dt);
                    const double h1c = (et * dt - vk) / nu;
                    const double e1o = std::max(0.0, et - vk / dt);
                    const double e2o = std::max(e1o * e1o, (nu / dt) * (dtop * h1c - nu * etn));
                    etm[2 * k + 1] = e1o;
                    e2m[2 * k + 1] = e2o;
                }
            }
            for (int ti = 0; ti < n_t; ++ti) {
                const double bv = betas(ti);
                const double lb = std::log(bv);
                double mlw = -1.0e300;
                std::vector<double> lw(m_tot);
                for (int m = 0; m < m_tot; ++m) {
                    lw[m] = m * lb - lfact[m] + lgm[m];
                    mlw = std::max(mlw, lw[m]);
                }
                double sw = 0.0, swe1 = 0.0, swe2 = 0.0;
                for (int m = 0; m < m_tot; ++m) {
                    const double wm = std::exp(lw[m] - mlw);
                    sw += wm;
                    swe1 += wm * etm[m];
                    swe2 += wm * e2m[m];
                }
                const double em = swe1 / std::max(sw, 1.0e-300);
                rec.mtpq_log_z_q(ti) = -bv * e_top + mlw + std::log(std::max(sw, 1.0e-300));
                rec.mtpq_e1_q(ti) = eref + em;
                rec.mtpq_var_q(ti) = std::max(0.0, swe2 / std::max(sw, 1.0e-300) - em * em);
            }
        }

        records[s_sz] = std::move(rec);
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");

    // Deterministic deflated `P` block
    Eigen::VectorXd log_z_p = Eigen::VectorXd::Constant(n_t, -1.0e300);
    Eigen::VectorXd e1_p = Eigen::VectorXd::Zero(n_t);
    Eigen::VectorXd var_p = Eigen::VectorXd::Zero(n_t);
    RowMajorMatd obs_p_mean = RowMajorMatd::Zero(n_t, total_cols);
    if (k_def > 0) {
        const double e0 = ew_low(0);
        const Eigen::VectorXd erel = ew_low.array() - e0;
        std::vector<Eigen::VectorXd> pp_t(static_cast<std::size_t>(n_t));
        for (int ti = 0; ti < n_t; ++ti) {
            const double bv = betas(ti);
            const Eigen::VectorXd bp = (-bv * erel.array()).exp().matrix();
            const double zr = std::max(bp.sum(), 1.0e-300);
            pp_t[static_cast<std::size_t>(ti)] = bp / zr;
            log_z_p(ti) = -bv * e0 + std::log(zr);
            const double em = pp_t[static_cast<std::size_t>(ti)].dot(erel);
            const Eigen::VectorXd de = erel.array() - em;
            e1_p(ti) = e0 + em;
            var_p(ti) = pp_t[static_cast<std::size_t>(ti)].dot(de.cwiseProduct(de));
        }
        double dbl_n = 0.0;
        Eigen::VectorXd dens_n, sp_n, pp_n;
        Eigen::MatrixXcd gu_n, gd_n;
        Eigen::MatrixXd sw_n;
        for (int n = 0; n < k_def; ++n) {
            fop.measure_snapshot(VecCd(v_low.col(n)), spin_probes, pair_probes, dbl_n, dens_n, gu_n, gd_n, sp_n, sw_n, pp_n);
            for (int ti = 0; ti < n_t; ++ti) {
                pack_snapshot_obs(obs_p_mean, ti, pp_t[static_cast<std::size_t>(ti)](n), dbl_n, dens_n, gu_n, gd_n, sp_n, sw_n, pp_n);
            }
        }
    }

    Eigen::VectorXd log_scale(n_t);
    Eigen::VectorXd e_anchor(n_t);
    for (int ti = 0; ti < n_t; ++ti) {
        double lmax = log_z_p(ti);
        double es = 0.0;
        int ec = 0;
        for (const auto& r : records) {
            if (r.log_z_q(ti) > -1.0e290) {
                lmax = std::max(lmax, r.log_z_q(ti));
                es += r.e1_q(ti);
                ++ec;
            }
        }
        log_scale(ti) = (lmax > -1.0e290) ? lmax : 0.0;
        e_anchor(ti) = (k_def > 0) ? e1_p(ti) : ((ec > 0) ? (es / ec) : 0.0);
    }

    std::vector<RowMajorMatd> packed(static_cast<std::size_t>(r_samples), RowMajorMatd::Zero(n_t, total_cols));
    for (int s = 0; s < r_samples; ++s) {
        const auto& r = records[static_cast<std::size_t>(s)];
        auto& arr = packed[static_cast<std::size_t>(s)];
        for (int ti = 0; ti < n_t; ++ti) {
            const double wp = (k_def > 0 && log_z_p(ti) - log_scale(ti) > -700.0)
                                  ? std::exp(log_z_p(ti) - log_scale(ti))
                                  : 0.0;
            const double wq = (r.log_z_q(ti) - log_scale(ti) > -700.0)
                                  ? std::exp(r.log_z_q(ti) - log_scale(ti))
                                  : 0.0;
            const double dep = e1_p(ti) - e_anchor(ti);
            const double deq = r.e1_q(ti) - e_anchor(ti);
            arr(ti, 0) = wp + wq;
            arr(ti, 1) = wp * dep + wq * deq;
            arr(ti, 2) = wp * (var_p(ti) + dep * dep) + wq * (r.var_q(ti) + deq * deq);
            for (int c = 3; c < total_cols; ++c) {
                arr(ti, c) = wp * obs_p_mean(ti, c) + wq * r.obs_unweighted(ti, c);
            }
        }
    }

    const auto [est, err] = jackknife_mean_and_se_2d(
        packed,
        [&](const RowMajorMatd& m_arr) { return decode_nonlinear_obs(m_arr, log_scale, e_anchor); }
    );

    out.method_used = ensemble_mode;
    out.n_samples = r_samples;
    out.n_deflated = k_def;
    out.internal_energy_per_orbital_meV = est.col(0);
    out.internal_energy_err_meV = err.col(0);
    out.specific_heat_J_per_mol_K = est.col(1);
    out.specific_heat_err_J_per_mol_K = err.col(1);
    out.canonical_entropy_J_per_mol_K = est.col(2);
    out.canonical_entropy_err_J_per_mol_K = err.col(2);
    out.double_occupancy = est.col(3);
    out.double_occupancy_err = err.col(3);
    out.pair_onsite_swave_nonlocal_sum = est.col(4);
    out.pair_onsite_swave_nonlocal_err = err.col(4);
    out.orbital_density = est.middleCols(5, n_orb);
    out.orbital_density_err = err.middleCols(5, n_orb);
    out.spin_bond_corr = est.middleCols(5 + n_orb, n_sp);
    out.spin_bond_corr_err = err.middleCols(5 + n_orb, n_sp);
    out.pair_singlet_raw = est.middleCols(5 + n_orb + n_sp, n_pp);
    out.pair_singlet_conn = est.middleCols(5 + n_orb + n_sp + n_pp, n_pp);
    out.pair_singlet_conn_err = err.middleCols(5 + n_orb + n_sp + n_pp, n_pp);

    if (do_mtpq) {
        Eigen::VectorXd lsm(n_t), eam(n_t);
        for (int ti = 0; ti < n_t; ++ti) {
            double lm = log_z_p(ti);
            double es = 0.0;
            int ec = 0;
            for (const auto& r : records) {
                if (r.mtpq_log_z_q(ti) > -1.0e290) {
                    lm = std::max(lm, r.mtpq_log_z_q(ti));
                    es += r.mtpq_e1_q(ti);
                    ++ec;
                }
            }
            lsm(ti) = (lm > -1.0e290) ? lm : 0.0;
            eam(ti) = (k_def > 0) ? e1_p(ti) : ((ec > 0) ? (es / ec) : 0.0);
        }
        std::vector<RowMajorMatd> pm(static_cast<std::size_t>(r_samples), RowMajorMatd::Zero(n_t, 3));
        for (int s = 0; s < r_samples; ++s) {
            const auto& r = records[static_cast<std::size_t>(s)];
            for (int ti = 0; ti < n_t; ++ti) {
                const double wp = (k_def > 0 && log_z_p(ti) - lsm(ti) > -700.0) ? std::exp(log_z_p(ti) - lsm(ti)) : 0.0;
                const double wq = (r.mtpq_log_z_q(ti) - lsm(ti) > -700.0) ? std::exp(r.mtpq_log_z_q(ti) - lsm(ti)) : 0.0;
                const double dep = e1_p(ti) - eam(ti);
                const double deq = r.mtpq_e1_q(ti) - eam(ti);
                pm[static_cast<std::size_t>(s)](ti, 0) = wp + wq;
                pm[static_cast<std::size_t>(s)](ti, 1) = wp * dep + wq * deq;
                pm[static_cast<std::size_t>(s)](ti, 2) = wp * (var_p(ti) + dep * dep) + wq * (r.mtpq_var_q(ti) + deq * deq);
            }
        }
        const auto [em, _erm] = jackknife_mean_and_se_2d(pm, [&](const RowMajorMatd& ma) {
            RowMajorMatd rr = RowMajorMatd::Zero(n_t, 3);
            for (int ti = 0; ti < n_t; ++ti) {
                const double zs = std::max(ma(ti, 0), 1.0e-300);
                const double dm = ma(ti, 1) / zs;
                const double et = eam(ti) + dm;
                const double ve = std::max(0.0, ma(ti, 2) / zs - dm * dm);
                const double bv = betas(ti);
                rr(ti, 0) = et / static_cast<double>(n_orb);
                rr(ti, 1) = (kRGasJPerMolK / static_cast<double>(n_orb)) * (bv * bv * ve);
                rr(ti, 2) = (kRGasJPerMolK / static_cast<double>(n_orb)) * (lsm(ti) + std::log(zs) + bv * et);
            }
            return rr;
        });
        out.mtpq_canonical_u_per_orbital_meV = em.col(0);
        out.mtpq_canonical_cv_J_mol_K = em.col(1);
        out.mtpq_canonical_s_J_mol_K = em.col(2);
    }

    return out;
}

// ============================================================================
// 7. Two-Vector Bessel-Chebyshev Real-Time Symmetric Wightman `cTPQ` Dynamics
// ============================================================================

struct TpqWightmanDynamicsOutputCpp {
    // Flattened shape `(n_T, 3, 3, n_src, n_steps + 1, n_sites)`
    std::vector<cd> wightman_tensor_spacetime;
};

inline void chebyshev_realtime_step_spin(
    const GenericSpinSystemOps& sys,
    double c_center,
    double a_halfwidth,
    double dt_step,  // evolves `exp(-i * dt_step * H)`
    VecCd& psi
) {
    if (std::abs(dt_step) <= 1.0e-16) return;
    const double z_tot = std::abs(dt_step) * a_halfwidth;
    const int n_sub = std::max(1, static_cast<int>(std::ceil(z_tot / 1.8)));
    const double dt_sub = dt_step / static_cast<double>(n_sub);
    const double z = std::abs(dt_sub) * a_halfwidth;
    const double sgn = (dt_sub >= 0.0) ? -1.0 : +1.0;  // `exp(i * sgn * z * H_tilde - i * dt_sub * c_center)`
    const std::vector<double> j_bess = bessel_j_series_small_z(z, 1.0e-15);
    const int mc = static_cast<int>(j_bess.size()) - 1;
    const double inv_a = 1.0 / a_halfwidth;
    const cd global_phase = std::exp(cd(0.0, -dt_sub * c_center));

    VecCd v_prev, v_cur, v_nxt, acc;
    for (int sub = 0; sub < n_sub; ++sub) {
        v_prev = psi;
        acc = j_bess[0] * v_prev;
        if (mc >= 1) {
            sys.apply_h(v_prev, v_cur);
            v_cur.noalias() -= c_center * v_prev;
            v_cur *= inv_a;
            cd i_pow(0.0, sgn);  // `(i * sgn)^1`
            acc.noalias() += (2.0 * j_bess[1] * i_pow) * v_cur;
            for (int n = 1; n < mc; ++n) {
                sys.apply_h(v_cur, v_nxt);
                v_nxt.noalias() -= c_center * v_cur;
                v_nxt *= (2.0 * inv_a);
                v_nxt.noalias() -= v_prev;
                i_pow *= cd(0.0, sgn);  // `(i * sgn)^{n + 1}`
                acc.noalias() += (2.0 * j_bess[static_cast<std::size_t>(n + 1)] * i_pow) * v_nxt;
                v_prev.swap(v_cur);
                v_cur.swap(v_nxt);
            }
        }
        psi = global_phase * acc;
    }
}

// Local site operator adapter `O_{j, alpha}` for Spin-1/2 (`3 x 3` site `g`-weighted or spin Pauli) & Spin-1
struct LocalSiteSpinOpsCpp {
    bool is_spin1 = false;
    int n_sites = 0;
    int64_t dim = 0;
    // Spin-1/2: per `(alpha, j)`, `O_{j, alpha} = sum_{b in x,y,z} coeff[b] * sigma_j^b`
    std::vector<std::array<double, 3>> pauli_site_coeffs;  // size `3 * n_sites`
    // Spin-1: per `(alpha, j)`, `3 x 3` local matrix + `pow3`
    std::vector<Eigen::Matrix3cd> spin1_site_mats;         // size `3 * n_sites`
    std::vector<int64_t> pow3;

    void apply_site_op(int alpha, int site_j, const VecCd& vin, VecCd& vout) const {
        vout.resize(static_cast<Eigen::Index>(dim));
        const cd* src = vin.data();
        cd* dst = vout.data();
        if (!is_spin1) {
            const auto& cf = pauli_site_coeffs[static_cast<std::size_t>(alpha * n_sites + site_j)];
            const double cx = cf[0], cy = cf[1], cz = cf[2];
            const uint64_t bit = uint64_t{1} << static_cast<unsigned>(site_j);
            for (int64_t b = 0; b < dim; ++b) {
                const uint64_t ub = static_cast<uint64_t>(b);
                const bool is_one = (ub & bit) != 0ULL;
                const cd v_same = src[b];
                const cd v_flip = src[static_cast<int64_t>(ub ^ bit)];
                // `<b | cx X + cy Y + cz Z | psi>`:
                // if `b_j == 0`: `+cz v_0 + (cx - i cy) v_1`
                // if `b_j == 1`: `-cz v_1 + (cx + i cy) v_0`
                if (!is_one) {
                    dst[b] = cz * v_same + cd(cx, -cy) * v_flip;
                } else {
                    dst[b] = -cz * v_same + cd(cx, +cy) * v_flip;
                }
            }
            return;
        }
        const auto& op3 = spin1_site_mats[static_cast<std::size_t>(alpha * n_sites + site_j)];
        const int64_t dl = pow3[static_cast<std::size_t>(site_j)];
        const int64_t dr = pow3[static_cast<std::size_t>(n_sites - 1 - site_j)];
        const int64_t stride_l = 3 * dr;
        for (int64_t l = 0; l < dl; ++l) {
            const int64_t base = l * stride_l;
            for (int64_t r = 0; r < dr; ++r) {
                const cd v0 = src[base + r];
                const cd v1 = src[base + dr + r];
                const cd v2 = src[base + 2 * dr + r];
                dst[base + r] = op3(0, 0) * v0 + op3(0, 1) * v1 + op3(0, 2) * v2;
                dst[base + dr + r] = op3(1, 0) * v0 + op3(1, 1) * v1 + op3(1, 2) * v2;
                dst[base + 2 * dr + r] = op3(2, 0) * v0 + op3(2, 1) * v1 + op3(2, 2) * v2;
            }
        }
    }

    // Fast single-pass inner products `<psi_L | O_{j, alpha} | psi_R>` for ALL `alpha in 0..2, j in 0..N-1`!
    void measure_all_sites_overlap(
        const VecCd& psi_l,
        const VecCd& psi_r,
        std::array<Eigen::VectorXcd, 3>& out_by_alpha
    ) const {
        for (int a = 0; a < 3; ++a) out_by_alpha[static_cast<std::size_t>(a)].setZero(n_sites);
        const cd* vl = psi_l.data();
        const cd* vr = psi_r.data();
        if (!is_spin1) {
            std::vector<cd> x_ov(static_cast<std::size_t>(n_sites), cd(0.0, 0.0));
            std::vector<cd> y_ov(static_cast<std::size_t>(n_sites), cd(0.0, 0.0));
            std::vector<cd> z_ov(static_cast<std::size_t>(n_sites), cd(0.0, 0.0));
            for (int64_t b = 0; b < dim; ++b) {
                const uint64_t ub = static_cast<uint64_t>(b);
                const cd prod_diag = std::conj(vl[b]) * vr[b];
                for (int j = 0; j < n_sites; ++j) {
                    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(j);
                    if ((ub & bit) == 0ULL) {
                        const int64_t b1 = static_cast<int64_t>(ub | bit);
                        const cd c01 = std::conj(vl[b]) * vr[b1];
                        const cd c10 = std::conj(vl[b1]) * vr[b];
                        x_ov[static_cast<std::size_t>(j)] += (c01 + c10);
                        y_ov[static_cast<std::size_t>(j)] += cd(0.0, -1.0) * (c01 - c10);
                        z_ov[static_cast<std::size_t>(j)] += prod_diag;
                    } else {
                        z_ov[static_cast<std::size_t>(j)] -= prod_diag;
                    }
                }
            }
            for (int a = 0; a < 3; ++a) {
                for (int j = 0; j < n_sites; ++j) {
                    const auto& cf = pauli_site_coeffs[static_cast<std::size_t>(a * n_sites + j)];
                    out_by_alpha[static_cast<std::size_t>(a)](j) =
                        cf[0] * x_ov[static_cast<std::size_t>(j)] +
                        cf[1] * y_ov[static_cast<std::size_t>(j)] +
                        cf[2] * z_ov[static_cast<std::size_t>(j)];
                }
            }
            return;
        }
        VecCd tmp;
        for (int a = 0; a < 3; ++a) {
            for (int j = 0; j < n_sites; ++j) {
                apply_site_op(a, j, psi_r, tmp);
                out_by_alpha[static_cast<std::size_t>(a)](j) = psi_l.dot(tmp);
            }
        }
    }
};

inline TpqWightmanDynamicsOutputCpp run_tpq_realtime_dynamics_impl(
    const GenericSpinSystemOps& sys,
    const LocalSiteSpinOpsCpp& site_ops,
    const std::vector<int>& source_sites,
    const Eigen::VectorXd& temps_K,
    double dt_meV_inv,
    int n_steps,
    int n_samples,
    uint64_t seed
) {
    const int n_t = static_cast<int>(temps_K.size());
    const int n_sites = sys.num_sites;
    const int n_src = static_cast<int>(source_sites.size());
    const int64_t dim = sys.dim;
    const int r_samples = std::max(1, n_samples);

    if (n_t <= 0) {
        throw std::invalid_argument("temps_K must be non-empty.");
    }
    for (int ti = 0; ti < n_t; ++ti) {
        if (!std::isfinite(temps_K(ti)) || temps_K(ti) <= 0.0) {
            throw std::invalid_argument("temps_K must contain finite strictly positive temperatures.");
        }
    }
    if (n_src <= 0) {
        throw std::invalid_argument("source_sites must not be empty.");
    }
    for (int si = 0; si < n_src; ++si) {
        const int r0 = source_sites[static_cast<std::size_t>(si)];
        if (r0 < 0 || r0 >= n_sites) {
            throw std::out_of_range(
                "source_sites index " + std::to_string(r0) + " out of range [0, " + std::to_string(n_sites) + ")."
            );
        }
    }

    auto apply_h_fn = [&](const VecCd& v, VecCd& w) { sys.apply_h(v, w); };
    const auto [elo, ehi] = estimate_spectral_bounds_3term(apply_h_fn, dim, seed, 36);
    const double c_center = 0.5 * (ehi + elo);
    const double a_hw = std::max(1.0e-12, 0.5 * (ehi - elo));
    std::array<VecCd, 3> dummy_eta;

    const std::size_t stride_site = 1;
    const std::size_t stride_step = static_cast<std::size_t>(n_sites) * stride_site;
    const std::size_t stride_src = static_cast<std::size_t>(n_steps + 1) * stride_step;
    const std::size_t stride_b = static_cast<std::size_t>(n_src) * stride_src;
    const std::size_t stride_a = 3 * stride_b;
    const std::size_t per_temp_elems = 3 * stride_a;

    struct SampleDynRec {
        Eigen::VectorXd log_z;                    // `2 * ell_beta` per T
        RowMajorMatd static_means;                // `(n_T, 3 * n_sites)`
        std::vector<cd> raw_gw;                   // `n_T * per_temp_elems`, already scaled by `exp(ell_L + ell_R - 2 ell_beta)`!
    };

    std::vector<SampleDynRec> records(static_cast<std::size_t>(r_samples));
    parallel_for_std_threads(static_cast<std::size_t>(r_samples), [&](std::size_t s_sz) {
        if (tls_stop_requested()) return;
        SampleDynRec rec;
        rec.log_z = Eigen::VectorXd::Zero(n_t);
        rec.static_means = RowMajorMatd::Zero(n_t, 3 * n_sites);
        rec.raw_gw.assign(static_cast<std::size_t>(n_t) * per_temp_elems, cd(0.0, 0.0));

        SplitMix64Rng rng(derive_stream_seed(seed, 0xD74A31C5ULL, static_cast<uint64_t>(s_sz)));
        VecCd psi0(static_cast<Eigen::Index>(dim));
        for (int64_t i = 0; i < dim; ++i) psi0(static_cast<Eigen::Index>(i)) = rng.next_complex_std_normal();
        psi0 /= std::max(1.0e-30, psi0.norm());
        const double ell0 = 0.5 * std::log(static_cast<double>(dim));

        for (int ti = 0; ti < n_t; ++ti) {
            if (tls_stop_requested()) return;
            const double beta = 1.0 / (kKbMeVPerK * temps_K(ti));

            // 1. `|beta> = exp(-beta H / 2) |0>` (`dbeta = beta` inside `exp(-0.5 * dbeta * H)`)
            //    By trace cyclicity `E[ <beta | e^{+i H t} O_{j,a} e^{-i H t} O_{r0,b} | beta> ] == Tr[ e^{-beta H} O_{j,a}(t) O_{r0,b}(0) ]`!
            VecCd psi_beta = psi0;
            double ell_beta = ell0;
            chebyshev_cool_step_spin(sys, c_center, a_hw, beta, nullptr, psi_beta, ell_beta, false, dummy_eta);
            rec.log_z(ti) = 2.0 * ell_beta;

            std::array<Eigen::VectorXcd, 3> st_ov;
            site_ops.measure_all_sites_overlap(psi_beta, psi_beta, st_ov);
            for (int a = 0; a < 3; ++a) {
                for (int j = 0; j < n_sites; ++j) {
                    rec.static_means(ti, a * n_sites + j) = std::real(st_ov[static_cast<std::size_t>(a)](j));
                }
            }

            // 2. Prepare all `3 * n_src` right vectors `|psi_R(0)> = O_{r0, b} |tilde_beta>`
            const int n_traj = 3 * n_src;
            std::vector<VecCd> psi_r_list(static_cast<std::size_t>(n_traj));
            std::vector<double> amp_scale(static_cast<std::size_t>(n_traj), 0.0);
            for (int b_src = 0; b_src < 3; ++b_src) {
                for (int si = 0; si < n_src; ++si) {
                    const int tid = b_src * n_src + si;
                    VecCd u_vec;
                    site_ops.apply_site_op(b_src, source_sites[static_cast<std::size_t>(si)], psi_beta, u_vec);
                    const double ru = u_vec.norm();
                    if (ru <= 1.0e-30) continue;
                    u_vec /= ru;
                    amp_scale[static_cast<std::size_t>(tid)] = ru;
                    psi_r_list[static_cast<std::size_t>(tid)] = std::move(u_vec);
                }
            }

            // 3. Simultaneous real-time evolution of `psi_L(t) = e^{-i H t} |tilde_beta>` and `psi_R(t)`
            VecCd psi_l_t = psi_beta;
            std::array<Eigen::VectorXcd, 3> ov_t;
            const std::size_t base_ti = static_cast<std::size_t>(ti) * per_temp_elems;
            for (int step = 0; step <= n_steps; ++step) {
                if (step > 0) {
                    chebyshev_realtime_step_spin(sys, c_center, a_hw, dt_meV_inv, psi_l_t);
                    for (int tid = 0; tid < n_traj; ++tid) {
                        if (amp_scale[static_cast<std::size_t>(tid)] > 0.0) {
                            chebyshev_realtime_step_spin(
                                sys, c_center, a_hw, dt_meV_inv, psi_r_list[static_cast<std::size_t>(tid)]
                            );
                        }
                    }
                }
                for (int b_src = 0; b_src < 3; ++b_src) {
                    for (int si = 0; si < n_src; ++si) {
                        const int tid = b_src * n_src + si;
                        const double asc = amp_scale[static_cast<std::size_t>(tid)];
                        if (asc <= 0.0) continue;
                        site_ops.measure_all_sites_overlap(
                            psi_l_t, psi_r_list[static_cast<std::size_t>(tid)], ov_t
                        );
                        for (int a_tgt = 0; a_tgt < 3; ++a_tgt) {
                            const std::size_t off_cell =
                                base_ti + static_cast<std::size_t>(a_tgt) * stride_a +
                                static_cast<std::size_t>(b_src) * stride_b +
                                static_cast<std::size_t>(si) * stride_src +
                                static_cast<std::size_t>(step) * stride_step;
                            for (int j = 0; j < n_sites; ++j) {
                                rec.raw_gw[off_cell + static_cast<std::size_t>(j)] =
                                    asc * ov_t[static_cast<std::size_t>(a_tgt)](j);
                            }
                        }
                    }
                }
            }
        }
        records[s_sz] = std::move(rec);
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");

    // Combine across `r_samples` with Boltzmann weights `w^{(s)}(T) = exp(log_z^{(s)}(T) - max_s log_z^{(s)}(T))`
    // and subtract ensemble-averaged disconnected product `<O_{j, a}>_T * <O_{r0, b}>_T`!
    TpqWightmanDynamicsOutputCpp out;
    out.wightman_tensor_spacetime.assign(static_cast<std::size_t>(n_t) * per_temp_elems, cd(0.0, 0.0));

    for (int ti = 0; ti < n_t; ++ti) {
        double lmax = -1.0e300;
        for (const auto& r : records) lmax = std::max(lmax, r.log_z(ti));
        double z_sum = 0.0;
        Eigen::VectorXd mean_static = Eigen::VectorXd::Zero(3 * n_sites);
        const std::size_t base_ti = static_cast<std::size_t>(ti) * per_temp_elems;

        for (const auto& r : records) {
            if (r.log_z(ti) - lmax < -700.0) continue;
            const double ws = std::exp(r.log_z(ti) - lmax);
            z_sum += ws;
            mean_static += ws * r.static_means.row(ti).transpose();
            for (std::size_t idx = 0; idx < per_temp_elems; ++idx) {
                out.wightman_tensor_spacetime[base_ti + idx] += ws * r.raw_gw[base_ti + idx];
            }
        }
        z_sum = std::max(z_sum, 1.0e-300);
        mean_static /= z_sum;
        for (std::size_t idx = 0; idx < per_temp_elems; ++idx) {
            out.wightman_tensor_spacetime[base_ti + idx] /= z_sum;
        }

        for (int a_tgt = 0; a_tgt < 3; ++a_tgt) {
            for (int b_src = 0; b_src < 3; ++b_src) {
                for (int si = 0; si < n_src; ++si) {
                    const int r0 = source_sites[static_cast<std::size_t>(si)];
                    const double m_src = mean_static(b_src * n_sites + r0);
                    for (int step = 0; step <= n_steps; ++step) {
                        const std::size_t off_cell =
                            base_ti + static_cast<std::size_t>(a_tgt) * stride_a +
                            static_cast<std::size_t>(b_src) * stride_b +
                            static_cast<std::size_t>(si) * stride_src +
                            static_cast<std::size_t>(step) * stride_step;
                        for (int j = 0; j < n_sites; ++j) {
                            const double disc = mean_static(a_tgt * n_sites + j) * m_src;
                            out.wightman_tensor_spacetime[off_cell + static_cast<std::size_t>(j)] -=
                                cd(disc, 0.0);
                        }
                    }
                }
            }
        }
    }

    return out;
}

}  // namespace ftlm_tpq_detail

}  // namespace equipoise
