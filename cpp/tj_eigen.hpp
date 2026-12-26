// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// tj_eigen.hpp — Multi-core C++20 + Eigen + kamestm no-double-occupancy (`d = 3`)
// `t-J` & multilayer `t-t_perp-J-J_perp` (+ 3-site Schrieffer-Wolff correlated hopping) engine:
//   1. Pull-based row-disjoint combinadic `(D_occ, D_spin)` matrix-free Hamiltonian operator
//      with strict `0-ULP` thread-count invariance (`parallel_for_std_threads` over `oi in [0, D_occ)`),
//   2. Full-reorthogonalization real-symmetric Lanczos ED + exact 1-RDM, spin/hole correlations,
//      half-cut entanglement entropy, and `(N_up - 1, N_down - 1)` 4-point pairing Gram matrix,
//   3. Sparse real-valued Finite-State-Automaton (`FsaMpoSite`) `d = 3` 2-site DMRG with
//      White density-matrix subspace mixing and exact `O(N)` `<H_phys^2> - <H_phys>^2` variance.
#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {
namespace tj_detail {

struct BinomTable32 {
    int64_t c[33][33];
    constexpr BinomTable32() : c{} {
        for (int n = 0; n <= 32; ++n) {
            c[n][0] = 1;
            for (int k = 1; k <= n; ++k) {
                c[n][k] = c[n - 1][k - 1] + c[n - 1][k];
            }
        }
    }
};

inline constexpr BinomTable32 kBinom32{};

inline int64_t binom_i64(int n, int k) noexcept {
    if (k < 0 || k > n) return 0;
    if (n <= 32) return kBinom32.c[n][k];
    int kk = std::min(k, n - k);
    int64_t res = 1;
    for (int i = 1; i <= kk; ++i) {
        res = (res * (n - kk + i)) / i;
    }
    return res;
}

// Combinadic rank of `mask` among ascending Gosper bitmasks!
// Wait: Gosper's lexicographic order on integer values `mask` ORDERS BY HIGHEST SET BITS FIRST,
// which coincides identically with combinadic ranking `sum_{r=1}^{k} C(b_r, r)`!
// Let's verify: for n=4, k=2, ascending masks are:
//   0b0011 (b1=0,b2=1): C(0,1)+C(1,2) = 0+0 = 0
//   0b0101 (b1=0,b2=2): C(0,1)+C(2,2) = 0+1 = 1
//   0b0110 (b1=1,b2=2): C(1,1)+C(2,2) = 1+1 = 2
//   0b1001 (b1=0,b2=3): C(0,1)+C(3,2) = 0+3 = 3
//   0b1010 (b1=1,b2=3): C(1,1)+C(3,2) = 1+3 = 4
//   0b1100 (b1=2,b2=3): C(2,1)+C(3,2) = 2+3 = 5.
// Exact 1-to-1 match with ascending integer Gosper order!
inline int32_t combinadic_rank_u32(uint32_t mask) noexcept {
    int32_t rank = 0;
    int r = 1;
    while (mask != 0U) {
        const int b = std::countr_zero(mask);
        rank += static_cast<int32_t>(kBinom32.c[b][r]);
        ++r;
        mask &= (mask - 1U);
    }
    return rank;
}

inline std::vector<uint32_t> enumerate_gosper_u32(int n_bits, int k_set) {
    if (k_set < 0 || k_set > n_bits) return {};
    if (k_set == 0) return {0U};
    const std::size_t dim = static_cast<std::size_t>(binom_i64(n_bits, k_set));
    std::vector<uint32_t> out(dim);
    uint64_t cur = (uint64_t{1} << k_set) - 1ULL;
    const uint64_t lim = uint64_t{1} << n_bits;
    std::size_t pos = 0;
    while (cur < lim) {
        out[pos++] = static_cast<uint32_t>(cur);
        const uint64_t c = cur & (~cur + 1ULL);
        const uint64_t r = cur + c;
        cur = (((r ^ cur) >> 2) / c) | r;
    }
    return out;
}

class TJSectorOperatorCpp {
public:
    int n_sites = 0;
    int n_up = 0;
    int n_dn = 0;
    int n_e = 0;
    int32_t d_occ = 0;
    int32_t d_spin = 0;
    int64_t dim = 0;

    std::vector<uint32_t> occ_masks;
    std::vector<uint32_t> spin_masks;
    std::vector<int32_t> spin_lut;  // direct O(1) LUT when n_e <= 20; empty otherwise

    std::vector<double> e_occ_base;
    std::vector<int16_t> occ_site_to_slot;  // (d_occ * n_sites)
    bool has_zeeman = false;
    std::vector<double> site_hz;

    struct ExchRec {
        int16_t ra;
        int16_t rb;
        double j_val;
    };
    struct HopPullRec {
        int32_t oi_col;
        int16_t r_dst;  // slot of dst_s in row `oi`
        int16_t r_src;  // slot of src_s in col `oi_col`
        double amp;     // -t_ab * jw_sign
    };
    struct ThreePullRec {
        int32_t oi_col;
        int16_t r_j_row;   // slot of middle site j in row `oi`
        int16_t r_dst_row; // slot of dst_s in row `oi`
        int16_t r_src_col; // slot of src_s in col `oi_col`
        double g_sgn;      // g_val * jw_sign
    };

    std::vector<std::vector<ExchRec>> exch_rows;
    std::vector<std::vector<HopPullRec>> hop_rows;
    std::vector<std::vector<ThreePullRec>> three_rows;

    inline int32_t rank_spin(uint32_t sm) const noexcept {
        if (!spin_lut.empty()) {
            return spin_lut[sm];
        }
        return combinadic_rank_u32(sm);
    }

    TJSectorOperatorCpp(
        int ns,
        int nu,
        int nd,
        int n_hop,
        const int32_t* hop_bonds,
        const double* hop_amps,
        int n_exch,
        const int32_t* exch_bonds,
        const double* exch_amps,
        int n_dens,
        const int32_t* dens_bonds,
        const double* dens_amps,
        double alpha_nn,
        int n_three,
        const int32_t* three_triples,
        const double* three_amps,
        const double* site_pot,
        const double* site_hz_in
    )
        : n_sites(ns),
          n_up(nu),
          n_dn(nd),
          n_e(nu + nd),
          site_hz(site_hz_in, site_hz_in + ns) {
        if (ns < 2 || ns > 31) {
            throw std::invalid_argument("TJSectorOperatorCpp supports 2 <= n_sites <= 31.");
        }
        occ_masks = enumerate_gosper_u32(ns, n_e);
        spin_masks = enumerate_gosper_u32(n_e, nu);
        d_occ = static_cast<int32_t>(occ_masks.size());
        d_spin = static_cast<int32_t>(spin_masks.size());
        dim = static_cast<int64_t>(d_occ) * static_cast<int64_t>(d_spin);

        if (n_e <= 20) {
            spin_lut.assign(std::size_t{1} << n_e, -1);
            for (int32_t si = 0; si < d_spin; ++si) {
                spin_lut[spin_masks[static_cast<std::size_t>(si)]] = si;
            }
        }

        for (int s = 0; s < ns; ++s) {
            if (std::abs(site_hz[static_cast<std::size_t>(s)]) > 1.0e-15) {
                has_zeeman = true;
                break;
            }
        }

        e_occ_base.assign(static_cast<std::size_t>(d_occ), 0.0);
        occ_site_to_slot.assign(static_cast<std::size_t>(d_occ) * static_cast<std::size_t>(ns), -1);
        for (int32_t oi = 0; oi < d_occ; ++oi) {
            const uint32_t m = occ_masks[static_cast<std::size_t>(oi)];
            int16_t slot = 0;
            double ev = 0.0;
            for (int s = 0; s < ns; ++s) {
                if ((m >> s) & 1U) {
                    occ_site_to_slot[static_cast<std::size_t>(oi) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(s)] = slot++;
                    ev += site_pot[s];
                }
            }
            for (int b = 0; b < n_dens; ++b) {
                const int u = dens_bonds[2 * b];
                const int v = dens_bonds[2 * b + 1];
                if (((m >> u) & 1U) && ((m >> v) & 1U)) {
                    ev += dens_amps[b];
                }
            }
            if (std::abs(alpha_nn) > 1.0e-15) {
                for (int b = 0; b < n_exch; ++b) {
                    const int u = exch_bonds[2 * b];
                    const int v = exch_bonds[2 * b + 1];
                    if (((m >> u) & 1U) && ((m >> v) & 1U)) {
                        ev -= 0.25 * alpha_nn * exch_amps[b];
                    }
                }
            }
            e_occ_base[static_cast<std::size_t>(oi)] = ev;
        }

        exch_rows.resize(static_cast<std::size_t>(d_occ));
        hop_rows.resize(static_cast<std::size_t>(d_occ));
        three_rows.resize(static_cast<std::size_t>(d_occ));

        parallel_for_std_threads(static_cast<std::size_t>(d_occ), [&](std::size_t oi_sz) {
            const uint32_t m = occ_masks[oi_sz];
            const int16_t* row_slots = &occ_site_to_slot[oi_sz * static_cast<std::size_t>(ns)];

            auto& ex_vec = exch_rows[oi_sz];
            for (int b = 0; b < n_exch; ++b) {
                const int u = exch_bonds[2 * b];
                const int v = exch_bonds[2 * b + 1];
                const int16_t ru = row_slots[u];
                const int16_t rv = row_slots[v];
                if (ru >= 0 && rv >= 0) {
                    ex_vec.push_back({ru, rv, exch_amps[b]});
                }
            }

            auto& hp_vec = hop_rows[oi_sz];
            for (int b = 0; b < n_hop; ++b) {
                const int a = hop_bonds[2 * b];
                const int c = hop_bonds[2 * b + 1];
                const int lo = std::min(a, c);
                const int hi = std::max(a, c);
                const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                const double t_ab = hop_amps[b];
                // Pull into row `oi`: `dst_s` is occupied in `m`, `src_s` is empty in `m`
                for (int dir = 0; dir < 2; ++dir) {
                    const int dst_s = (dir == 0) ? a : c;
                    const int src_s = (dir == 0) ? c : a;
                    if (((m >> dst_s) & 1U) && !((m >> src_s) & 1U)) {
                        const uint32_t m_col = (m ^ (uint32_t{1} << dst_s)) | (uint32_t{1} << src_s);
                        const int32_t oi_col = combinadic_rank_u32(m_col);
                        const int16_t r_dst = row_slots[dst_s];
                        const int16_t r_src = static_cast<int16_t>(std::popcount(m_col & ((uint32_t{1} << src_s) - 1U)));
                        const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                        hp_vec.push_back({oi_col, r_dst, r_src, -t_ab * sgn});
                    }
                }
            }

            auto& th_vec = three_rows[oi_sz];
            for (int t_i = 0; t_i < n_three; ++t_i) {
                const int i_s = three_triples[3 * t_i];
                const int j_s = three_triples[3 * t_i + 1];
                const int k_s = three_triples[3 * t_i + 2];  // i_s < k_s
                if (!((m >> j_s) & 1U)) continue;
                const uint32_t btw_ik = ((uint32_t{1} << k_s) - 1U) ^ ((uint32_t{1} << (i_s + 1)) - 1U);
                const double g_val = three_amps[t_i];
                for (int dir = 0; dir < 2; ++dir) {
                    const int dst_s = (dir == 0) ? i_s : k_s;
                    const int src_s = (dir == 0) ? k_s : i_s;
                    if (((m >> dst_s) & 1U) && !((m >> src_s) & 1U)) {
                        const uint32_t m_col = (m ^ (uint32_t{1} << dst_s)) | (uint32_t{1} << src_s);
                        const int32_t oi_col = combinadic_rank_u32(m_col);
                        const int16_t r_j_row = row_slots[j_s];
                        const int16_t r_dst_row = row_slots[dst_s];
                        const int16_t r_src_col = static_cast<int16_t>(std::popcount(m_col & ((uint32_t{1} << src_s) - 1U)));
                        const double sgn = (std::popcount(m & btw_ik) & 1) ? -1.0 : 1.0;
                        th_vec.push_back({oi_col, r_j_row, r_dst_row, r_src_col, g_val * sgn});
                    }
                }
            }
        });
    }

    void apply(const double* x_in, double* y_out) const {
        if (dim == 0) return;
        parallel_for_std_threads(static_cast<std::size_t>(d_occ), [&](std::size_t oi_sz) {
            double* y_row = y_out + oi_sz * static_cast<std::size_t>(d_spin);
            const double* x_row = x_in + oi_sz * static_cast<std::size_t>(d_spin);
            const double e0_occ = e_occ_base[oi_sz];

            // 1. Base occupancy potential + density-density
            for (int32_t si = 0; si < d_spin; ++si) {
                y_row[si] = e0_occ * x_row[si];
            }

            // 2. Zeeman -sum_s hz_s S_s^z
            if (has_zeeman && n_e > 0) {
                const uint32_t m = occ_masks[oi_sz];
                std::array<double, 32> hz_slot{};
                int sl = 0;
                uint32_t tmp = m;
                while (tmp != 0U) {
                    const int s = std::countr_zero(tmp);
                    hz_slot[static_cast<std::size_t>(sl++)] = site_hz[static_cast<std::size_t>(s)];
                    tmp &= (tmp - 1U);
                }
                for (int32_t si = 0; si < d_spin; ++si) {
                    const uint32_t sm = spin_masks[static_cast<std::size_t>(si)];
                    double ez = 0.0;
                    for (int r = 0; r < n_e; ++r) {
                        ez -= (((sm >> r) & 1U) ? 0.5 : -0.5) * hz_slot[static_cast<std::size_t>(r)];
                    }
                    y_row[si] += ez * x_row[si];
                }
            }

            // 3. 2-site Heisenberg exchange `J * (Sz_a Sz_b + 0.5 * (Sp_a Sm_b + Sm_a Sp_b))`
            for (const auto& ex : exch_rows[oi_sz]) {
                const int ra = ex.ra;
                const int rb = ex.rb;
                const uint32_t xmask = (uint32_t{1} << ra) | (uint32_t{1} << rb);
                const double j_quarter = 0.25 * ex.j_val;
                const double j_half = 0.5 * ex.j_val;
                for (int32_t si = 0; si < d_spin; ++si) {
                    const uint32_t sm = spin_masks[static_cast<std::size_t>(si)];
                    const uint32_t ba = (sm >> ra) & 1U;
                    const uint32_t bb = (sm >> rb) & 1U;
                    if (ba == bb) {
                        y_row[si] += j_quarter * x_row[si];
                    } else {
                        const int32_t si_flip = rank_spin(sm ^ xmask);
                        y_row[si] -= j_quarter * x_row[si] - j_half * x_row[si_flip];
                    }
                }
            }

            // 4. 2-site Gutzwiller hopping (pull from `oi_col`)
            for (const auto& hp : hop_rows[oi_sz]) {
                const double* x_col = x_in + static_cast<std::size_t>(hp.oi_col) * static_cast<std::size_t>(d_spin);
                const double amp = hp.amp;
                if (hp.r_dst == hp.r_src) {
                    Eigen::Map<Eigen::VectorXd>(y_row, d_spin).noalias() +=
                        amp * Eigen::Map<const Eigen::VectorXd>(x_col, d_spin);
                } else {
                    const int r_rem = hp.r_dst;
                    const int r_ins = hp.r_src;
                    const uint32_t low_rem = (uint32_t{1} << r_rem) - 1U;
                    const uint32_t low_ins = (uint32_t{1} << r_ins) - 1U;
                    for (int32_t si = 0; si < d_spin; ++si) {
                        const uint32_t sm = spin_masks[static_cast<std::size_t>(si)];
                        const uint32_t bit_v = (sm >> r_rem) & 1U;
                        const uint32_t rem = (sm & low_rem) | ((sm >> (r_rem + 1)) << r_rem);
                        const uint32_t sm_col = (rem & low_ins) | (bit_v << r_ins) | ((rem >> r_ins) << (r_ins + 1));
                        y_row[si] += amp * x_col[rank_spin(sm_col)];
                    }
                }
            }

            // 5. 3-site Schrieffer-Wolff correlated hopping (pull from `oi_col`)
            for (const auto& th : three_rows[oi_sz]) {
                const double* x_col = x_in + static_cast<std::size_t>(th.oi_col) * static_cast<std::size_t>(d_spin);
                const int r_j = th.r_j_row;
                const int r_dst = th.r_dst_row;
                const int r_src = th.r_src_col;
                const int rj_rem = (r_j < r_dst) ? r_j : (r_j - 1);
                const uint32_t low_dst = (uint32_t{1} << r_dst) - 1U;
                const uint32_t low_src = (uint32_t{1} << r_src) - 1U;
                const double gs = th.g_sgn;
                for (int32_t si = 0; si < d_spin; ++si) {
                    const uint32_t sm = spin_masks[static_cast<std::size_t>(si)];
                    const uint32_t b_j = (sm >> r_j) & 1U;
                    const uint32_t b_dst = (sm >> r_dst) & 1U;
                    if (b_j == b_dst) continue;  // Singlet virtual doublon requires opposite spins on `(j, dst)`!
                    const uint32_t rem = (sm & low_dst) | ((sm >> (r_dst + 1)) << r_dst);
                    // Branch 1 (spin-preserving): src had `b_dst`, j had `b_j`
                    const uint32_t sm_keep = (rem & low_src) | (b_dst << r_src) | ((rem >> r_src) << (r_src + 1));
                    // Branch 2 (spin-flipping): src had `b_j` (`1 - b_dst`), j had `b_dst` (`1 - b_j`)
                    const uint32_t rem_f = rem ^ (uint32_t{1} << rj_rem);
                    const uint32_t sm_flip = (rem_f & low_src) | (b_j << r_src) | ((rem_f >> r_src) << (r_src + 1));
                    y_row[si] += gs * (-x_col[rank_spin(sm_keep)] + x_col[rank_spin(sm_flip)]);
                }
            }
        });
    }
};

struct TJLanczosCppOut {
    double energy = 0.0;
    double energy_variance = 0.0;
    bool has_intra_gap = false;
    double intra_gap = 0.0;
    int lanczos_iters = 0;
    Eigen::VectorXd site_density;
    Eigen::VectorXd site_sz;
    Eigen::MatrixXd spin_zz_matrix;
    Eigen::MatrixXd spin_corr_matrix;
    Eigen::MatrixXd hole_corr_matrix;
    Eigen::MatrixXd one_rdm_up;
    Eigen::MatrixXd one_rdm_dn;
    Eigen::MatrixXd pair_gram_raw;
    double half_cut_entropy = 0.0;
};

inline Eigen::MatrixXd compute_tj_pair_gram_impl(
    const TJSectorOperatorCpp& op,
    const Eigen::VectorXd& psi0,
    int n_pair_bonds,
    const int32_t* pair_bonds
);

inline TJLanczosCppOut solve_tj_lanczos_ed_impl(
    const TJSectorOperatorCpp& op,
    int n_pair_bonds,
    const int32_t* pair_bonds,
    bool compute_gap,
    int max_iter,
    double tol,
    int seed
) {
    if (op.dim <= 0) {
        throw std::invalid_argument("Empty t-J Hilbert-space sector.");
    }
    TJLanczosCppOut out;
    const int64_t dim = op.dim;
    const int ns = op.n_sites;
    Eigen::VectorXd psi0(dim);

    auto run_h = current_thread_run_handle();

    if (dim <= 64) {
        Eigen::MatrixXd hd = Eigen::MatrixXd::Zero(dim, dim);
        Eigen::VectorXd ej = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd col(dim);
        for (int64_t j = 0; j < dim; ++j) {
            ej(j) = 1.0;
            op.apply(ej.data(), col.data());
            hd.col(j) = col;
            ej(j) = 0.0;
        }
        hd = 0.5 * (hd + hd.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(hd);
        out.energy = es.eigenvalues()(0);
        psi0 = es.eigenvectors().col(0);
        if (compute_gap && dim >= 2) {
            out.has_intra_gap = true;
            out.intra_gap = std::max(0.0, es.eigenvalues()(1) - out.energy);
        }
        out.lanczos_iters = static_cast<int>(dim);
    } else {
        auto single_pass = [&](const Eigen::VectorXd& v_init, const std::vector<Eigen::VectorXd>& orth)
            -> std::tuple<double, Eigen::VectorXd, int> {
            Eigen::VectorXd v0 = v_init;
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& u : orth) v0.noalias() -= u.dot(v0) * u;
            }
            double nrm = v0.norm();
            if (nrm < 1.0e-14) {
                v0.setOnes();
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& u : orth) v0.noalias() -= u.dot(v0) * u;
                }
                nrm = v0.norm();
            }
            v0 /= nrm;

            const int m_max = std::min<int>(max_iter, static_cast<int>(dim) - static_cast<int>(orth.size()));
            // Store Krylov vectors as columns of `V_mat` (`dim x m_max`)
            Eigen::MatrixXd V_mat(dim, m_max);
            std::vector<double> alphas(static_cast<std::size_t>(m_max), 0.0);
            std::vector<double> betas(static_cast<std::size_t>(m_max), 0.0);
            V_mat.col(0) = v0;
            Eigen::VectorXd w(dim);
            double prev_e = std::numeric_limits<double>::infinity();
            int k_used = m_max;

            for (int j = 0; j < m_max; ++j) {
                if ((j & 7) == 0 && run_h) {
                    run_h->check_or_throw_stopped();
                }
                op.apply(V_mat.col(j).data(), w.data());
                for (const auto& u : orth) {
                    w.noalias() -= u.dot(w) * u;
                }
                if (j > 0) {
                    w.noalias() -= betas[static_cast<std::size_t>(j - 1)] * V_mat.col(j - 1);
                }
                const double aj = V_mat.col(j).dot(w);
                alphas[static_cast<std::size_t>(j)] = aj;
                w.noalias() -= aj * V_mat.col(j);
                // Twice-is-enough Gram-Schmidt reorthogonalization against Krylov basis and `orth`
                Eigen::VectorXd ov = V_mat.leftCols(j + 1).transpose() * w;
                w.noalias() -= V_mat.leftCols(j + 1) * ov;
                for (const auto& u : orth) {
                    w.noalias() -= u.dot(w) * u;
                }
                Eigen::VectorXd ov2 = V_mat.leftCols(j + 1).transpose() * w;
                w.noalias() -= V_mat.leftCols(j + 1) * ov2;
                for (const auto& u : orth) {
                    w.noalias() -= u.dot(w) * u;
                }
                const double bj = w.norm();
                if ((j >= 10 && j % 5 == 0) || bj < 1.0e-13 || j == m_max - 1) {
                    Eigen::MatrixXd t_sub = Eigen::MatrixXd::Zero(j + 1, j + 1);
                    for (int r = 0; r <= j; ++r) {
                        t_sub(r, r) = alphas[static_cast<std::size_t>(r)];
                        if (r < j) {
                            t_sub(r, r + 1) = betas[static_cast<std::size_t>(r)];
                            t_sub(r + 1, r) = betas[static_cast<std::size_t>(r)];
                        }
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(t_sub);
                    const double cur_e = es.eigenvalues()(0);
                    const double res_est = bj * std::abs(es.eigenvectors()(j, 0));
                    if (orth.empty() && run_h) {
                        run_h->publish_krylov_iter(
                            "ground_state_lanczos", dim, j + 1, m_max, cur_e, static_cast<double>(ns), res_est
                        );
                    }
                    if (bj < 1.0e-13 || (res_est < tol && std::abs(cur_e - prev_e) < tol) || j == m_max - 1) {
                        k_used = j + 1;
                        Eigen::VectorXd eig_v = V_mat.leftCols(k_used) * es.eigenvectors().col(0);
                        for (int pass = 0; pass < 2; ++pass) {
                            for (const auto& u : orth) eig_v.noalias() -= u.dot(eig_v) * u;
                        }
                        eig_v.normalize();
                        return {cur_e, std::move(eig_v), k_used};
                    }
                    prev_e = cur_e;
                }
                if (j + 1 < m_max) {
                    betas[static_cast<std::size_t>(j)] = bj;
                    V_mat.col(j + 1) = w / bj;
                }
            }
            return {prev_e, V_mat.col(0), k_used};
        };

        std::mt19937_64 rng(static_cast<uint64_t>(seed));
        std::normal_distribution<double> ndist(0.0, 1.0);
        Eigen::VectorXd v_init(dim);
        for (int64_t i = 0; i < dim; ++i) v_init(i) = ndist(rng);
        auto [e0, vec0, it0] = single_pass(v_init, {});
        out.energy = e0;
        psi0 = std::move(vec0);
        out.lanczos_iters = it0;

        if (compute_gap && dim >= 2) {
            Eigen::VectorXd v_init1(dim);
            for (int64_t i = 0; i < dim; ++i) v_init1(i) = ndist(rng);
            auto [e1, vec1, it1] = single_pass(v_init1, {psi0});
            (void)vec1;
            out.has_intra_gap = true;
            out.intra_gap = std::max(0.0, e1 - out.energy);
            out.lanczos_iters += it1;
        }
    }

    // Exact variance `<H^2> - <H>^2`
    {
        Eigen::VectorXd h_psi(dim);
        op.apply(psi0.data(), h_psi.data());
        out.energy_variance = std::max(0.0, h_psi.squaredNorm() - out.energy * out.energy);
    }

    // Observables: site_density, site_sz, spin_zz, spin_corr, hole_corr, 1-RDMs `G_up`, `G_dn`
    const int32_t d_occ = op.d_occ;
    const int32_t d_spin = op.d_spin;
    const int ne = op.n_e;

    Eigen::VectorXd occ_u = Eigen::VectorXd::Zero(ns);
    Eigen::VectorXd occ_d = Eigen::VectorXd::Zero(ns);
    out.hole_corr_matrix = Eigen::MatrixXd::Zero(ns, ns);
    out.spin_zz_matrix = Eigen::MatrixXd::Zero(ns, ns);
    out.spin_corr_matrix = Eigen::MatrixXd::Zero(ns, ns);

    for (int32_t oi = 0; oi < d_occ; ++oi) {
        const double* p_row = psi0.data() + static_cast<std::size_t>(oi) * static_cast<std::size_t>(d_spin);
        double w_oi = 0.0;
        for (int32_t si = 0; si < d_spin; ++si) {
            w_oi += p_row[si] * p_row[si];
        }
        if (w_oi <= 1.0e-30) continue;
        const uint32_t m = op.occ_masks[static_cast<std::size_t>(oi)];

        for (int a = 0; a < ns; ++a) {
            if (!((m >> a) & 1U)) {
                for (int b = 0; b < ns; ++b) {
                    if (!((m >> b) & 1U)) {
                        out.hole_corr_matrix(a, b) += w_oi;
                    }
                }
            }
        }

        if (ne > 0) {
            std::array<int, 32> occ_sites{};
            int cnt = 0;
            uint32_t tmp = m;
            while (tmp != 0U) {
                occ_sites[static_cast<std::size_t>(cnt++)] = std::countr_zero(tmp);
                tmp &= (tmp - 1U);
            }
            for (int r = 0; r < ne; ++r) {
                const int sa = occ_sites[static_cast<std::size_t>(r)];
                out.spin_zz_matrix(sa, sa) += 0.25 * w_oi;
                out.spin_corr_matrix(sa, sa) += 0.75 * w_oi;
            }
            for (int32_t si = 0; si < d_spin; ++si) {
                const double p2 = p_row[si] * p_row[si];
                if (p2 <= 1.0e-32) continue;
                const uint32_t sm = op.spin_masks[static_cast<std::size_t>(si)];
                for (int ra = 0; ra < ne; ++ra) {
                    const int sa = occ_sites[static_cast<std::size_t>(ra)];
                    const uint32_t ba = (sm >> ra) & 1U;
                    if (ba) {
                        occ_u(sa) += p2;
                    } else {
                        occ_d(sa) += p2;
                    }
                    for (int rb = ra + 1; rb < ne; ++rb) {
                        const int sb = occ_sites[static_cast<std::size_t>(rb)];
                        const uint32_t bb = (sm >> rb) & 1U;
                        const double zz_v = (ba == bb) ? (0.25 * p2) : (-0.25 * p2);
                        out.spin_zz_matrix(sa, sb) += zz_v;
                        out.spin_zz_matrix(sb, sa) += zz_v;
                        out.spin_corr_matrix(sa, sb) += zz_v;
                        out.spin_corr_matrix(sb, sa) += zz_v;
                    }
                }
            }
            for (int ra = 0; ra < ne; ++ra) {
                const int sa = occ_sites[static_cast<std::size_t>(ra)];
                for (int rb = ra + 1; rb < ne; ++rb) {
                    const int sb = occ_sites[static_cast<std::size_t>(rb)];
                    const uint32_t xmask = (uint32_t{1} << ra) | (uint32_t{1} << rb);
                    double xy_v = 0.0;
                    for (int32_t si = 0; si < d_spin; ++si) {
                        const uint32_t sm = op.spin_masks[static_cast<std::size_t>(si)];
                        if (((sm >> ra) & 1U) != ((sm >> rb) & 1U)) {
                            const int32_t si_flip = op.rank_spin(sm ^ xmask);
                            xy_v += 0.5 * p_row[si_flip] * p_row[si];
                        }
                    }
                    out.spin_corr_matrix(sa, sb) += xy_v;
                    out.spin_corr_matrix(sb, sa) += xy_v;
                }
            }
        }
    }

    out.site_density = occ_u + occ_d;
    out.site_sz = 0.5 * (occ_u - occ_d);
    out.one_rdm_up = occ_u.asDiagonal();
    out.one_rdm_dn = occ_d.asDiagonal();

    if (ne > 0) {
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                const uint32_t btw = ((uint32_t{1} << b) - 1U) ^ ((uint32_t{1} << (a + 1)) - 1U);
                double vu = 0.0;
                double vd = 0.0;
                for (int32_t oi = 0; oi < d_occ; ++oi) {
                    const uint32_t m = op.occ_masks[static_cast<std::size_t>(oi)];
                    if (((m >> b) & 1U) && !((m >> a) & 1U)) {
                        const uint32_t m_new = (m ^ (uint32_t{1} << b)) | (uint32_t{1} << a);
                        const int32_t oi_dst = combinadic_rank_u32(m_new);
                        const int r_src = op.occ_site_to_slot[static_cast<std::size_t>(oi) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(b)];
                        const int r_dst = op.occ_site_to_slot[static_cast<std::size_t>(oi_dst) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(a)];
                        const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                        const double* p_src = psi0.data() + static_cast<std::size_t>(oi) * static_cast<std::size_t>(d_spin);
                        const double* p_dst = psi0.data() + static_cast<std::size_t>(oi_dst) * static_cast<std::size_t>(d_spin);
                        const uint32_t low_src = (uint32_t{1} << r_src) - 1U;
                        const uint32_t low_dst = (uint32_t{1} << r_dst) - 1U;
                        for (int32_t si = 0; si < d_spin; ++si) {
                            const uint32_t sm = op.spin_masks[static_cast<std::size_t>(si)];
                            const uint32_t bit_v = (sm >> r_src) & 1U;
                            int32_t si_dst = si;
                            if (r_src != r_dst) {
                                const uint32_t rem = (sm & low_src) | ((sm >> (r_src + 1)) << r_src);
                                const uint32_t ins = (rem & low_dst) | (bit_v << r_dst) | ((rem >> r_dst) << (r_dst + 1));
                                si_dst = op.rank_spin(ins);
                            }
                            const double prod = sgn * p_dst[si_dst] * p_src[si];
                            if (bit_v) {
                                vu += prod;
                            } else {
                                vd += prod;
                            }
                        }
                    }
                }
                out.one_rdm_up(a, b) = out.one_rdm_up(b, a) = vu;
                out.one_rdm_dn(a, b) = out.one_rdm_dn(b, a) = vd;
            }
        }
    }

    // Half-cut entanglement entropy across `s < ns // 2`
    out.half_cut_entropy = 0.0;
    const int n_left = ns / 2;
    if (n_left > 0 && n_left < ns) {
        const uint32_t low_mask = (uint32_t{1} << n_left) - 1U;
        struct BlockData {
            std::unordered_map<uint64_t, int> map_l;
            std::unordered_map<uint64_t, int> map_r;
            std::vector<std::tuple<int, int, double>> entries;
        };
        std::map<std::pair<int, int>, BlockData> blocks;
        for (int32_t oi = 0; oi < d_occ; ++oi) {
            const uint32_t m = op.occ_masks[static_cast<std::size_t>(oi)];
            const uint32_t m_l = m & low_mask;
            const uint32_t m_r = m >> n_left;
            const int ne_l = std::popcount(m_l);
            const uint32_t low_s = (uint32_t{1} << ne_l) - 1U;
            const double* p_row = psi0.data() + static_cast<std::size_t>(oi) * static_cast<std::size_t>(d_spin);
            for (int32_t si = 0; si < d_spin; ++si) {
                const double amp = p_row[si];
                if (std::abs(amp) <= 1.0e-16) continue;
                const uint32_t sm = op.spin_masks[static_cast<std::size_t>(si)];
                const uint32_t sm_l = sm & low_s;
                const uint32_t sm_r = sm >> ne_l;
                const int nu_l = std::popcount(sm_l);
                auto& blk = blocks[{ne_l, nu_l}];
                const uint64_t kl = (static_cast<uint64_t>(m_l) << (ne_l + 1)) | sm_l;
                const uint64_t kr = (static_cast<uint64_t>(m_r) << (ne - ne_l + 1)) | sm_r;
                auto it_l = blk.map_l.find(kl);
                int il = 0;
                if (it_l == blk.map_l.end()) {
                    il = static_cast<int>(blk.map_l.size());
                    blk.map_l.emplace(kl, il);
                } else {
                    il = it_l->second;
                }
                auto it_r = blk.map_r.find(kr);
                int ir = 0;
                if (it_r == blk.map_r.end()) {
                    ir = static_cast<int>(blk.map_r.size());
                    blk.map_r.emplace(kr, ir);
                } else {
                    ir = it_r->second;
                }
                blk.entries.emplace_back(il, ir, amp);
            }
        }
        double ent = 0.0;
        for (const auto& [qk, blk] : blocks) {
            (void)qk;
            Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(blk.map_l.size(), blk.map_r.size());
            for (const auto& [il, ir, amp] : blk.entries) {
                mat(il, ir) += amp;
            }
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(mat);
            const auto& sv = svd.singularValues();
            for (int i = 0; i < sv.size(); ++i) {
                const double p = sv(i) * sv(i);
                if (p > 1.0e-16) ent -= p * std::log(p);
            }
        }
        out.half_cut_entropy = std::max(0.0, ent);
    }

    // 4-point pairing Gram matrix `Phi @ Phi^T` in `(n_up - 1, n_dn - 1)` sector
    out.pair_gram_raw = compute_tj_pair_gram_impl(op, psi0, n_pair_bonds, pair_bonds);
    return out;
}

// Separate RowMajor helper for pairing Gram so memory layout is 100% contiguous!
inline Eigen::MatrixXd compute_tj_pair_gram_impl(
    const TJSectorOperatorCpp& op,
    const Eigen::VectorXd& psi0,
    int n_pair_bonds,
    const int32_t* pair_bonds
) {
    using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(n_pair_bonds, n_pair_bonds);
    if (n_pair_bonds <= 0 || op.n_up < 1 || op.n_dn < 1) return gram;
    const int ns = op.n_sites;
    const int ne = op.n_e;
    const int ne_m2 = ne - 2;
    const int32_t d_occ_m2 = static_cast<int32_t>(binom_i64(ns, ne_m2));
    const int32_t d_spin_m2 = static_cast<int32_t>(binom_i64(ne_m2, op.n_up - 1));
    const int64_t dim_m2 = static_cast<int64_t>(d_occ_m2) * static_cast<int64_t>(d_spin_m2);
    if (dim_m2 <= 0) return gram;

    std::vector<int32_t> spin_lut_m2;
    if (ne_m2 <= 20) {
        auto sm2 = enumerate_gosper_u32(ne_m2, op.n_up - 1);
        spin_lut_m2.assign(std::size_t{1} << ne_m2, -1);
        for (int32_t i = 0; i < d_spin_m2; ++i) {
            spin_lut_m2[sm2[static_cast<std::size_t>(i)]] = i;
        }
    }
    auto rank_s2 = [&](uint32_t sm) noexcept -> int32_t {
        return (!spin_lut_m2.empty()) ? spin_lut_m2[sm] : combinadic_rank_u32(sm);
    };

    const double inv_rt2 = 1.0 / std::sqrt(2.0);
    RowMatXd phi = RowMatXd::Zero(n_pair_bonds, dim_m2);
    parallel_for_std_threads(static_cast<std::size_t>(n_pair_bonds), [&](std::size_t cid) {
        const int a = std::min(pair_bonds[2 * cid], pair_bonds[2 * cid + 1]);
        const int b = std::max(pair_bonds[2 * cid], pair_bonds[2 * cid + 1]);
        const uint32_t btw = ((uint32_t{1} << b) - 1U) ^ ((uint32_t{1} << (a + 1)) - 1U);
        double* phi_row = phi.data() + cid * static_cast<std::size_t>(dim_m2);

        for (int32_t oi = 0; oi < op.d_occ; ++oi) {
            const int ra = op.occ_site_to_slot[static_cast<std::size_t>(oi) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(a)];
            const int rb = op.occ_site_to_slot[static_cast<std::size_t>(oi) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(b)];
            if (ra < 0 || rb < 0) continue;
            const uint32_t m = op.occ_masks[static_cast<std::size_t>(oi)];
            const uint32_t m_m2 = m ^ (uint32_t{1} << a) ^ (uint32_t{1} << b);
            const int32_t oi_m2 = combinadic_rank_u32(m_m2);
            const double jw = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
            const uint32_t low_b = (uint32_t{1} << rb) - 1U;
            const uint32_t low_a = (uint32_t{1} << ra) - 1U;
            const double* p_row = psi0.data() + static_cast<std::size_t>(oi) * static_cast<std::size_t>(op.d_spin);
            double* dst_row = phi_row + static_cast<std::size_t>(oi_m2) * static_cast<std::size_t>(d_spin_m2);

            for (int32_t si = 0; si < op.d_spin; ++si) {
                const uint32_t sm = op.spin_masks[static_cast<std::size_t>(si)];
                const uint32_t ba = (sm >> ra) & 1U;
                const uint32_t bb = (sm >> rb) & 1U;
                if (ba == bb) continue;
                const uint32_t t1 = (sm & low_b) | ((sm >> (rb + 1)) << rb);
                const uint32_t t2 = (t1 & low_a) | ((t1 >> (ra + 1)) << ra);
                const double s_sgn = ba ? inv_rt2 : -inv_rt2;
                dst_row[rank_s2(t2)] += (jw * s_sgn) * p_row[si];
            }
        }
    });
    gram.noalias() = phi * phi.transpose();
    return gram;
}

// ============================================================================
// Sparse Real Finite-State-Automaton MPO (`d >= 2`) 2-Site DMRG with White Mixer
// ============================================================================

struct RealFsaEntry {
    int u_l;
    int u_r;
    int s_out;
    int s_in;
    double val;
};

struct RealFsaSite {
    int dim_l = 1;
    int d = 3;
    int dim_r = 1;
    std::vector<RealFsaEntry> entries;
};

struct RealFsaMpo {
    std::vector<RealFsaSite> sites;
};

using RealSiteMps = std::vector<Eigen::MatrixXd>;  // length d, each (chi_l x chi_r)

inline RealFsaSite dense_4d_to_sparse_fsa(int dim_l, int d, int dim_r, const double* ptr) {
    RealFsaSite s;
    s.dim_l = dim_l;
    s.d = d;
    s.dim_r = dim_r;
    for (int ul = 0; ul < dim_l; ++ul) {
        for (int so = 0; so < d; ++so) {
            for (int si = 0; si < d; ++si) {
                const double* base = ptr + (((static_cast<std::size_t>(ul) * d + so) * d + si) * dim_r);
                for (int ur = 0; ur < dim_r; ++ur) {
                    const double v = base[ur];
                    if (std::abs(v) > 1.0e-15) {
                        s.entries.push_back({ul, ur, so, si, v});
                    }
                }
            }
        }
    }
    return s;
}

inline std::vector<Eigen::MatrixXd> fsa_push_left(
    const std::vector<Eigen::MatrixXd>& l_env,
    const RealSiteMps& ak,
    const RealFsaSite& wk
) {
    const int cr = static_cast<int>(ak[0].cols());
    std::vector<Eigen::MatrixXd> nxt(static_cast<std::size_t>(wk.dim_r), Eigen::MatrixXd::Zero(cr, cr));
    for (const auto& e : wk.entries) {
        const Eigen::MatrixXd& le = l_env[static_cast<std::size_t>(e.u_l)];
        if (le.size() == 0) continue;
        nxt[static_cast<std::size_t>(e.u_r)].noalias() +=
            e.val * (ak[static_cast<std::size_t>(e.s_out)].transpose() * le * ak[static_cast<std::size_t>(e.s_in)]);
    }
    return nxt;
}

inline std::vector<Eigen::MatrixXd> fsa_push_right(
    const std::vector<Eigen::MatrixXd>& r_env,
    const RealSiteMps& bk,
    const RealFsaSite& wk
) {
    const int cl = static_cast<int>(bk[0].rows());
    std::vector<Eigen::MatrixXd> nxt(static_cast<std::size_t>(wk.dim_l), Eigen::MatrixXd::Zero(cl, cl));
    for (const auto& e : wk.entries) {
        const Eigen::MatrixXd& re = r_env[static_cast<std::size_t>(e.u_r)];
        if (re.size() == 0) continue;
        nxt[static_cast<std::size_t>(e.u_l)].noalias() +=
            e.val * (bk[static_cast<std::size_t>(e.s_out)] * re * bk[static_cast<std::size_t>(e.s_in)].transpose());
    }
    return nxt;
}

inline double fsa_mpo_expectation(const RealFsaMpo& mpo, const std::vector<RealSiteMps>& mps) {
    std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
    for (std::size_t k = 0; k < mps.size(); ++k) {
        env = fsa_push_left(env, mps[k], mpo.sites[k]);
    }
    return env[0](0, 0);
}

inline double fsa_mpo_expectation_squared(const RealFsaMpo& mpo, const std::vector<RealSiteMps>& mps) {
    std::vector<Eigen::MatrixXd> env(1, Eigen::MatrixXd::Ones(1, 1));
    int du = 1;
    for (std::size_t k = 0; k < mps.size(); ++k) {
        const auto& wk = mpo.sites[k];
        const auto& ak = mps[k];
        const int d = wk.d;
        const int cr = static_cast<int>(ak[0].cols());
        const int cl = static_cast<int>(ak[0].rows());
        const int du_nxt = wk.dim_r;

        std::vector<std::vector<Eigen::MatrixXd>> mid(
            static_cast<std::size_t>(du_nxt * du),
            std::vector<Eigen::MatrixXd>(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(cr, cl))
        );
        std::vector<uint8_t> mid_act(static_cast<std::size_t>(du_nxt * du * d), 0);
        for (const auto& e1 : wk.entries) {
            const Eigen::MatrixXd& a_out_t = ak[static_cast<std::size_t>(e1.s_out)].transpose();
            for (int vl = 0; vl < du; ++vl) {
                const Eigen::MatrixXd& le = env[static_cast<std::size_t>(e1.u_l * du + vl)];
                if (le.squaredNorm() <= 1.0e-30) continue;
                const std::size_t idx_m = static_cast<std::size_t>(e1.u_r * du + vl);
                mid[idx_m][static_cast<std::size_t>(e1.s_in)].noalias() += e1.val * (a_out_t * le);
                mid_act[idx_m * static_cast<std::size_t>(d) + static_cast<std::size_t>(e1.s_in)] = 1;
            }
        }
        std::vector<Eigen::MatrixXd> nxt(static_cast<std::size_t>(du_nxt * du_nxt), Eigen::MatrixXd::Zero(cr, cr));
        for (const auto& e2 : wk.entries) {
            const Eigen::MatrixXd& a_in = ak[static_cast<std::size_t>(e2.s_in)];
            for (int ur = 0; ur < du_nxt; ++ur) {
                const std::size_t idx_m = static_cast<std::size_t>(ur * du + e2.u_l);
                if (!mid_act[idx_m * static_cast<std::size_t>(d) + static_cast<std::size_t>(e2.s_out)]) continue;
                nxt[static_cast<std::size_t>(ur * du_nxt + e2.u_r)].noalias() +=
                    e2.val * (mid[idx_m][static_cast<std::size_t>(e2.s_out)] * a_in);
            }
        }
        env.swap(nxt);
        du = du_nxt;
    }
    return env[0](0, 0);
}

struct MergedTwoSiteTerm {
    int u_l;
    int u_r;
    int p_out;  // s0_out * d + s1_out
    int p_in;   // s0_in * d + s1_in
    double val;
};

inline std::vector<MergedTwoSiteTerm> build_merged_two_site_terms(const RealFsaSite& wl, const RealFsaSite& wr) {
    const int d = wl.d;
    // Group wr entries by u_m = wr.u_l
    std::vector<std::vector<std::size_t>> wr_by_ul(static_cast<std::size_t>(wl.dim_r));
    for (std::size_t j = 0; j < wr.entries.size(); ++j) {
        if (wr.entries[j].u_l < wl.dim_r) {
            wr_by_ul[static_cast<std::size_t>(wr.entries[j].u_l)].push_back(j);
        }
    }
    std::map<std::tuple<int, int, int, int>, double> acc;
    for (const auto& el : wl.entries) {
        for (std::size_t j : wr_by_ul[static_cast<std::size_t>(el.u_r)]) {
            const auto& er = wr.entries[j];
            const double v = el.val * er.val;
            if (std::abs(v) <= 1.0e-15) continue;
            const int pout = el.s_out * d + er.s_out;
            const int pin = el.s_in * d + er.s_in;
            acc[{el.u_l, er.u_r, pout, pin}] += v;
        }
    }
    std::vector<MergedTwoSiteTerm> out;
    out.reserve(acc.size());
    for (const auto& [k, v] : acc) {
        if (std::abs(v) > 1.0e-15) {
            out.push_back({std::get<0>(k), std::get<1>(k), std::get<2>(k), std::get<3>(k), v});
        }
    }
    return out;
}

inline Eigen::VectorXd solve_two_site_fsa_lanczos(
    int cl,
    int d,
    int cr,
    const std::vector<Eigen::MatrixXd>& l_env,
    const std::vector<MergedTwoSiteTerm>& terms2,
    const std::vector<Eigen::MatrixXd>& r_env,
    const Eigen::VectorXd& th0
) {
    const int d2 = d * d;
    const int dim2 = cl * d2 * cr;

    auto apply_h2 = [&](const Eigen::VectorXd& v_in, Eigen::VectorXd& v_out) {
        v_out.setZero(dim2);
        // Interpret `th` as `d2` blocks of `(cl x cr)` matrices (row-major within each block or column-major Eigen blocks):
        // Note: Python packs `th4(cl, d, d, cr)` in C-order: index `((il * d2 + p) * cr + ir)`.
        // Let's map `p`-th `(cl x cr)` slice directly via `Eigen::Map<const Eigen::Matrix<double, Dynamic, Dynamic, RowMajor>>`!
        using RMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        std::vector<RMat> slices_in(static_cast<std::size_t>(d2), RMat(cl, cr));
        std::vector<RMat> slices_out(static_cast<std::size_t>(d2), RMat::Zero(cl, cr));
        for (int il = 0; il < cl; ++il) {
            for (int p = 0; p < d2; ++p) {
                const double* src = v_in.data() + (static_cast<std::size_t>(il * d2 + p) * static_cast<std::size_t>(cr));
                std::memcpy(slices_in[static_cast<std::size_t>(p)].row(il).data(), src, static_cast<std::size_t>(cr) * sizeof(double));
            }
        }

        for (const auto& t : terms2) {
            const Eigen::MatrixXd& le = l_env[static_cast<std::size_t>(t.u_l)];
            const Eigen::MatrixXd& re = r_env[static_cast<std::size_t>(t.u_r)];
            // le(bl, kl) * slice_in(kl, kr) * re^T(kr, br)  [note r_env is (br, kr)!]
            slices_out[static_cast<std::size_t>(t.p_out)].noalias() +=
                t.val * (le * slices_in[static_cast<std::size_t>(t.p_in)] * re.transpose());
        }

        for (int il = 0; il < cl; ++il) {
            for (int p = 0; p < d2; ++p) {
                double* dst = v_out.data() + (static_cast<std::size_t>(il * d2 + p) * static_cast<std::size_t>(cr));
                std::memcpy(dst, slices_out[static_cast<std::size_t>(p)].row(il).data(), static_cast<std::size_t>(cr) * sizeof(double));
            }
        }
    };

    if (dim2 <= 36) {
        Eigen::MatrixXd hd = Eigen::MatrixXd::Zero(dim2, dim2);
        Eigen::VectorXd ej = Eigen::VectorXd::Zero(dim2);
        Eigen::VectorXd col(dim2);
        for (int j = 0; j < dim2; ++j) {
            ej(j) = 1.0;
            apply_h2(ej, col);
            hd.col(j) = col;
            ej(j) = 0.0;
        }
        hd = 0.5 * (hd + hd.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(hd);
        return es.eigenvectors().col(0);
    }

    Eigen::VectorXd v0 = th0;
    double nrm = v0.norm();
    if (nrm <= 1.0e-14) {
        v0.setOnes();
        v0.normalize();
    } else {
        v0 /= nrm;
    }
    const int m_k = std::min(30, dim2);
    Eigen::MatrixXd V(dim2, m_k);
    std::vector<double> al(static_cast<std::size_t>(m_k), 0.0);
    std::vector<double> be(static_cast<std::size_t>(m_k), 0.0);
    V.col(0) = v0;
    Eigen::VectorXd w(dim2);
    int k_act = m_k;
    for (int j = 0; j < m_k; ++j) {
        apply_h2(V.col(j), w);
        if (j > 0) w.noalias() -= be[static_cast<std::size_t>(j - 1)] * V.col(j - 1);
        const double aj = V.col(j).dot(w);
        al[static_cast<std::size_t>(j)] = aj;
        w.noalias() -= aj * V.col(j);
        Eigen::VectorXd ov = V.leftCols(j + 1).transpose() * w;
        w.noalias() -= V.leftCols(j + 1) * ov;
        Eigen::VectorXd ov2 = V.leftCols(j + 1).transpose() * w;
        w.noalias() -= V.leftCols(j + 1) * ov2;
        const double bj = w.norm();
        if (bj < 1.0e-12 || j == m_k - 1) {
            k_act = j + 1;
            break;
        }
        be[static_cast<std::size_t>(j)] = bj;
        V.col(j + 1) = w / bj;
    }
    Eigen::MatrixXd tsub = Eigen::MatrixXd::Zero(k_act, k_act);
    for (int r = 0; r < k_act; ++r) {
        tsub(r, r) = al[static_cast<std::size_t>(r)];
        if (r + 1 < k_act) {
            tsub(r, r + 1) = be[static_cast<std::size_t>(r)];
            tsub(r + 1, r) = be[static_cast<std::size_t>(r)];
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(tsub);
    Eigen::VectorXd out = V.leftCols(k_act) * es.eigenvectors().col(0);
    out.normalize();
    return out;
}

inline void split_two_site_with_white_mixer(
    int cl,
    int d,
    int cr,
    const Eigen::VectorXd& th_flat,
    const std::vector<Eigen::MatrixXd>& env_mix,
    const RealFsaSite& w_site,
    int chi_max,
    bool go_right,
    double mix_amp,
    RealSiteMps& out_left,
    RealSiteMps& out_right
) {
    using RMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    // `th_flat` has C-order `(cl, d, d, cr)` == `(cl * d, d * cr)` RowMajor!
    Eigen::Map<const RMat> mat_rm(th_flat.data(), cl * d, d * cr);
    Eigen::MatrixXd mat = mat_rm;

    if (mix_amp <= 1.0e-15) {
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const auto& sv = svd.singularValues();
        int keep = 0;
        for (int i = 0; i < sv.size(); ++i) {
            if (sv(i) > 1.0e-13) ++keep;
        }
        keep = std::clamp(keep, 1, std::min<int>(chi_max, static_cast<int>(sv.size())));
        Eigen::VectorXd sv_k = sv.head(keep);
        const double sn = sv_k.norm();
        if (sn > 0.0) sv_k /= sn;

        out_left.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(cl, keep));
        out_right.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(keep, cr));
        Eigen::MatrixXd u_k = svd.matrixU().leftCols(keep);
        Eigen::MatrixXd vh_k = svd.matrixV().leftCols(keep).transpose();
        if (go_right) {
            vh_k = sv_k.asDiagonal() * vh_k;
        } else {
            u_k = u_k * sv_k.asDiagonal();
        }
        for (int il = 0; il < cl; ++il) {
            for (int s0 = 0; s0 < d; ++s0) {
                out_left[static_cast<std::size_t>(s0)].row(il) = u_k.row(il * d + s0);
            }
        }
        for (int s1 = 0; s1 < d; ++s1) {
            for (int ir = 0; ir < cr; ++ir) {
                out_right[static_cast<std::size_t>(s1)].col(ir) = vh_k.col(s1 * cr + ir);
            }
        }
        return;
    }

    if (go_right) {
        Eigen::MatrixXd rho = mat * mat.transpose();  // (cl*d) x (cl*d)
        // Sparse channel perturbations `P_vr(bl*d + s_out, s1*cr + ir) = sum_{ul, s_in} env_mix[ul](bl, kl) * w(ul, s_out, s_in, vr) * th(kl, s_in, s1, ir)`
        std::vector<Eigen::MatrixXd> p_ch(static_cast<std::size_t>(w_site.dim_r), Eigen::MatrixXd::Zero(cl * d, d * cr));
        std::vector<uint8_t> ch_used(static_cast<std::size_t>(w_site.dim_r), 0);
        // Extract `d` slices `th_in[s_in]` of shape `(cl, d * cr)`
        std::vector<Eigen::MatrixXd> th_in(static_cast<std::size_t>(d), Eigen::MatrixXd(cl, d * cr));
        for (int il = 0; il < cl; ++il) {
            for (int si = 0; si < d; ++si) {
                th_in[static_cast<std::size_t>(si)].row(il) = mat.row(il * d + si);
            }
        }
        for (const auto& e : w_site.entries) {
            const Eigen::MatrixXd& le = env_mix[static_cast<std::size_t>(e.u_l)];
            if (le.squaredNorm() <= 1.0e-30) continue;
            Eigen::MatrixXd prod = e.val * (le * th_in[static_cast<std::size_t>(e.s_in)]);  // (cl, d*cr)
            auto& dst = p_ch[static_cast<std::size_t>(e.u_r)];
            for (int bl = 0; bl < cl; ++bl) {
                dst.row(bl * d + e.s_out).noalias() += prod.row(bl);
            }
            ch_used[static_cast<std::size_t>(e.u_r)] = 1;
        }
        const double w_scale = mix_amp / static_cast<double>(std::max(1, w_site.dim_r));
        for (int vr = 0; vr < w_site.dim_r; ++vr) {
            if (!ch_used[static_cast<std::size_t>(vr)]) continue;
            const double n2 = p_ch[static_cast<std::size_t>(vr)].squaredNorm();
            if (n2 > 1.0e-24) {
                rho.noalias() += (w_scale / n2) * (p_ch[static_cast<std::size_t>(vr)] * p_ch[static_cast<std::size_t>(vr)].transpose());
            }
        }
        rho = 0.5 * (rho + rho.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(rho);
        const auto& ew = es.eigenvalues();
        const auto& ev = es.eigenvectors();
        const int n_tot = static_cast<int>(ew.size());
        int keep = 0;
        for (int i = n_tot - 1; i >= 0; --i) {
            if (ew(i) > 1.0e-15) ++keep;
        }
        keep = std::clamp(keep, 1, std::min(chi_max, n_tot));
        Eigen::MatrixXd u_keep(cl * d, keep);
        for (int c = 0; c < keep; ++c) {
            u_keep.col(c) = ev.col(n_tot - 1 - c);
        }
        Eigen::MatrixXd b_right = u_keep.transpose() * mat;
        const double bn = b_right.norm();
        if (bn > 0.0) b_right /= bn;

        out_left.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(cl, keep));
        out_right.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(keep, cr));
        for (int il = 0; il < cl; ++il) {
            for (int s0 = 0; s0 < d; ++s0) {
                out_left[static_cast<std::size_t>(s0)].row(il) = u_keep.row(il * d + s0);
            }
        }
        for (int s1 = 0; s1 < d; ++s1) {
            for (int ir = 0; ir < cr; ++ir) {
                out_right[static_cast<std::size_t>(s1)].col(ir) = b_right.col(s1 * cr + ir);
            }
        }
    } else {
        Eigen::MatrixXd rho = mat.transpose() * mat;  // (d*cr) x (d*cr)
        std::vector<Eigen::MatrixXd> p_ch(static_cast<std::size_t>(w_site.dim_l), Eigen::MatrixXd::Zero(cl * d, d * cr));
        std::vector<uint8_t> ch_used(static_cast<std::size_t>(w_site.dim_l), 0);
        // Extract `d` slices `th_in[s1_in]` of shape `(cl * d, cr)`
        std::vector<Eigen::MatrixXd> th_in(static_cast<std::size_t>(d), Eigen::MatrixXd(cl * d, cr));
        for (int si = 0; si < d; ++si) {
            for (int ir = 0; ir < cr; ++ir) {
                th_in[static_cast<std::size_t>(si)].col(ir) = mat.col(si * cr + ir);
            }
        }
        for (const auto& e : w_site.entries) {
            const Eigen::MatrixXd& re = env_mix[static_cast<std::size_t>(e.u_r)];  // (br, kr)
            if (re.squaredNorm() <= 1.0e-30) continue;
            Eigen::MatrixXd prod = e.val * (th_in[static_cast<std::size_t>(e.s_in)] * re.transpose());  // (cl*d, cr)
            auto& dst = p_ch[static_cast<std::size_t>(e.u_l)];
            for (int br = 0; br < cr; ++br) {
                dst.col(e.s_out * cr + br).noalias() += prod.col(br);
            }
            ch_used[static_cast<std::size_t>(e.u_l)] = 1;
        }
        const double w_scale = mix_amp / static_cast<double>(std::max(1, w_site.dim_l));
        for (int ul = 0; ul < w_site.dim_l; ++ul) {
            if (!ch_used[static_cast<std::size_t>(ul)]) continue;
            const double n2 = p_ch[static_cast<std::size_t>(ul)].squaredNorm();
            if (n2 > 1.0e-24) {
                rho.noalias() += (w_scale / n2) * (p_ch[static_cast<std::size_t>(ul)].transpose() * p_ch[static_cast<std::size_t>(ul)]);
            }
        }
        rho = 0.5 * (rho + rho.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(rho);
        const auto& ew = es.eigenvalues();
        const auto& ev = es.eigenvectors();
        const int n_tot = static_cast<int>(ew.size());
        int keep = 0;
        for (int i = n_tot - 1; i >= 0; --i) {
            if (ew(i) > 1.0e-15) ++keep;
        }
        keep = std::clamp(keep, 1, std::min(chi_max, n_tot));
        Eigen::MatrixXd vh_keep(keep, d * cr);
        for (int c = 0; c < keep; ++c) {
            vh_keep.row(c) = ev.col(n_tot - 1 - c).transpose();
        }
        Eigen::MatrixXd a_left = mat * vh_keep.transpose();
        const double an = a_left.norm();
        if (an > 0.0) a_left /= an;

        out_left.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(cl, keep));
        out_right.assign(static_cast<std::size_t>(d), Eigen::MatrixXd::Zero(keep, cr));
        for (int il = 0; il < cl; ++il) {
            for (int s0 = 0; s0 < d; ++s0) {
                out_left[static_cast<std::size_t>(s0)].row(il) = a_left.row(il * d + s0);
            }
        }
        for (int s1 = 0; s1 < d; ++s1) {
            for (int ir = 0; ir < cr; ++ir) {
                out_right[static_cast<std::size_t>(s1)].col(ir) = vh_keep.col(s1 * cr + ir);
            }
        }
    }
}

struct RealFsaDmrgCppOut {
    std::vector<RealSiteMps> best_mps;
    double energy = 0.0;
    double energy_variance = 0.0;
    std::vector<double> sweep_energies;
    int max_bond_dim_used = 1;
};

inline RealFsaDmrgCppOut run_real_fsa_dmrg_impl(
    const RealFsaMpo& mpo_opt,
    const RealFsaMpo& mpo_phys,
    const std::vector<std::vector<RealSiteMps>>& init_trials,
    int chi_max,
    int n_sweeps,
    double mixer_noise,
    bool compute_variance
) {
    const int ns = static_cast<int>(mpo_opt.sites.size());
    const int d = mpo_opt.sites[0].d;
    auto run_h = current_thread_run_handle();

    std::vector<std::vector<MergedTwoSiteTerm>> merged_bonds(static_cast<std::size_t>(ns - 1));
    for (int b = 0; b < ns - 1; ++b) {
        merged_bonds[static_cast<std::size_t>(b)] = build_merged_two_site_terms(
            mpo_opt.sites[static_cast<std::size_t>(b)], mpo_opt.sites[static_cast<std::size_t>(b + 1)]
        );
    }

    auto pack_two_site = [&](const RealSiteMps& al, const RealSiteMps& br) -> Eigen::VectorXd {
        const int cl = static_cast<int>(al[0].rows());
        const int cr = static_cast<int>(br[0].cols());
        Eigen::VectorXd th(cl * d * d * cr);
        for (int s0 = 0; s0 < d; ++s0) {
            for (int s1 = 0; s1 < d; ++s1) {
                Eigen::MatrixXd prod = al[static_cast<std::size_t>(s0)] * br[static_cast<std::size_t>(s1)];
                const int p = s0 * d + s1;
                for (int il = 0; il < cl; ++il) {
                    double* dst = th.data() + static_cast<std::size_t>(il * d * d + p) * static_cast<std::size_t>(cr);
                    for (int ir = 0; ir < cr; ++ir) dst[ir] = prod(il, ir);
                }
            }
        }
        return th;
    };

    double best_e_opt = std::numeric_limits<double>::infinity();
    RealFsaDmrgCppOut out;
    const int nt = static_cast<int>(init_trials.size());
    const int n_sw = std::max(2, n_sweeps);

    for (int t_idx = 0; t_idx < nt; ++t_idx) {
        std::vector<RealSiteMps> mps = init_trials[static_cast<std::size_t>(t_idx)];
        std::vector<std::vector<Eigen::MatrixXd>> r_envs(
            static_cast<std::size_t>(ns + 1), std::vector<Eigen::MatrixXd>(1, Eigen::MatrixXd::Ones(1, 1))
        );
        for (int k = ns - 1; k > 0; --k) {
            r_envs[static_cast<std::size_t>(k)] = fsa_push_right(
                r_envs[static_cast<std::size_t>(k + 1)], mps[static_cast<std::size_t>(k)], mpo_opt.sites[static_cast<std::size_t>(k)]
            );
        }
        std::vector<std::vector<Eigen::MatrixXd>> l_envs(
            static_cast<std::size_t>(ns + 1), std::vector<Eigen::MatrixXd>(1, Eigen::MatrixXd::Ones(1, 1))
        );

        std::vector<double> sw_hist;
        sw_hist.reserve(static_cast<std::size_t>(n_sw));
        for (int sw = 0; sw < n_sw; ++sw) {
            if (run_h) run_h->check_or_throw_stopped();
            const double mix_cur = (sw < std::max(1, (3 * n_sw) / 5))
                                       ? (mixer_noise * std::pow(0.2, static_cast<double>(sw)))
                                       : 0.0;

            for (int b = 0; b < ns - 1; ++b) {
                const int cl = static_cast<int>(mps[static_cast<std::size_t>(b)][0].rows());
                const int cr = static_cast<int>(mps[static_cast<std::size_t>(b + 1)][0].cols());
                Eigen::VectorXd th0 = pack_two_site(mps[static_cast<std::size_t>(b)], mps[static_cast<std::size_t>(b + 1)]);
                Eigen::VectorXd th_opt = solve_two_site_fsa_lanczos(
                    cl, d, cr, l_envs[static_cast<std::size_t>(b)], merged_bonds[static_cast<std::size_t>(b)],
                    r_envs[static_cast<std::size_t>(b + 2)], th0
                );
                RealSiteMps al, br;
                split_two_site_with_white_mixer(
                    cl, d, cr, th_opt, l_envs[static_cast<std::size_t>(b)], mpo_opt.sites[static_cast<std::size_t>(b)],
                    chi_max, true, mix_cur, al, br
                );
                mps[static_cast<std::size_t>(b)] = std::move(al);
                mps[static_cast<std::size_t>(b + 1)] = std::move(br);
                l_envs[static_cast<std::size_t>(b + 1)] = fsa_push_left(
                    l_envs[static_cast<std::size_t>(b)], mps[static_cast<std::size_t>(b)], mpo_opt.sites[static_cast<std::size_t>(b)]
                );
            }

            for (int b = ns - 2; b >= 0; --b) {
                const int cl = static_cast<int>(mps[static_cast<std::size_t>(b)][0].rows());
                const int cr = static_cast<int>(mps[static_cast<std::size_t>(b + 1)][0].cols());
                Eigen::VectorXd th0 = pack_two_site(mps[static_cast<std::size_t>(b)], mps[static_cast<std::size_t>(b + 1)]);
                Eigen::VectorXd th_opt = solve_two_site_fsa_lanczos(
                    cl, d, cr, l_envs[static_cast<std::size_t>(b)], merged_bonds[static_cast<std::size_t>(b)],
                    r_envs[static_cast<std::size_t>(b + 2)], th0
                );
                RealSiteMps al, br;
                split_two_site_with_white_mixer(
                    cl, d, cr, th_opt, r_envs[static_cast<std::size_t>(b + 2)], mpo_opt.sites[static_cast<std::size_t>(b + 1)],
                    chi_max, false, mix_cur, al, br
                );
                mps[static_cast<std::size_t>(b)] = std::move(al);
                mps[static_cast<std::size_t>(b + 1)] = std::move(br);
                r_envs[static_cast<std::size_t>(b + 1)] = fsa_push_right(
                    r_envs[static_cast<std::size_t>(b + 2)], mps[static_cast<std::size_t>(b + 1)], mpo_opt.sites[static_cast<std::size_t>(b + 1)]
                );
            }

            r_envs[0] = fsa_push_right(r_envs[1], mps[0], mpo_opt.sites[0]);
            const double e_sw = r_envs[0][0](0, 0);
            sw_hist.push_back(e_sw);
            int max_chi_now = 1;
            for (int k = 0; k < ns - 1; ++k) {
                max_chi_now = std::max(max_chi_now, static_cast<int>(mps[static_cast<std::size_t>(k)][0].cols()));
            }
            if (run_h) {
                run_h->publish_variational_sweep(
                    t_idx, nt, sw + 1, n_sw, e_sw, max_chi_now, static_cast<double>(ns)
                );
            }
        }

        if (sw_hist.back() < best_e_opt) {
            best_e_opt = sw_hist.back();
            out.best_mps = std::move(mps);
            out.sweep_energies = std::move(sw_hist);
        }
    }

    out.energy = fsa_mpo_expectation(mpo_phys, out.best_mps);
    out.energy_variance = 0.0;
    if (compute_variance) {
        const double h2 = fsa_mpo_expectation_squared(mpo_phys, out.best_mps);
        out.energy_variance = std::max(0.0, h2 - out.energy * out.energy);
    }
    int max_chi = 1;
    for (int k = 0; k < ns - 1; ++k) {
        max_chi = std::max(max_chi, static_cast<int>(out.best_mps[static_cast<std::size_t>(k)][0].cols()));
    }
    out.max_bond_dim_used = max_chi;
    return out;
}

// Connected Wick subtraction for 4-fermion singlet pair correlations `<D_ab^dag D_cd>_conn`
// including spin-flip 1-RDM cross terms `G_ud(i, j) = <c_{i,up}^dag c_{j,dn}>` and
// `G_du(i, j) = <c_{i,dn}^dag c_{j,up}>` when a transverse field breaks `U(1)_{Sz}`.
inline double tj_singlet_pair_wick_subtraction(
    int a,
    int b,
    int c,
    int d,
    const Eigen::MatrixXd& g_up,
    const Eigen::MatrixXd& g_dn,
    const Eigen::MatrixXd& g_ud,
    const Eigen::MatrixXd& g_du
) noexcept {
    double wick = g_up(a, c) * g_dn(b, d)
                + g_up(a, d) * g_dn(b, c)
                + g_up(b, c) * g_dn(a, d)
                + g_up(b, d) * g_dn(a, c);
    if (g_ud.size() > 0 && g_du.size() > 0) {
        wick -= g_ud(a, c) * g_du(b, d)
              + g_ud(a, d) * g_du(b, c)
              + g_ud(b, c) * g_du(a, d)
              + g_ud(b, d) * g_du(a, c);
    }
    return 0.5 * wick;
}

struct RealMpsTjRdmAndPairsCpp {
    Eigen::MatrixXd one_rdm_up;
    Eigen::MatrixXd one_rdm_dn;
    Eigen::MatrixXd one_rdm_up_dn;
    Eigen::MatrixXd one_rdm_dn_up;
    Eigen::MatrixXd pair_raw;
    Eigen::MatrixXd pair_conn;
};

inline RealMpsTjRdmAndPairsCpp evaluate_real_mps_tj_rdm_and_pairs_impl(
    const std::vector<RealSiteMps>& mps_in,
    int n_pair_bonds,
    const int32_t* pair_bonds
) {
    const int ns = static_cast<int>(mps_in.size());
    RealMpsTjRdmAndPairsCpp out;
    out.one_rdm_up = Eigen::MatrixXd::Zero(ns, ns);
    out.one_rdm_dn = Eigen::MatrixXd::Zero(ns, ns);
    out.one_rdm_up_dn = Eigen::MatrixXd::Zero(ns, ns);
    out.one_rdm_dn_up = Eigen::MatrixXd::Zero(ns, ns);
    out.pair_raw = Eigen::MatrixXd::Zero(n_pair_bonds, n_pair_bonds);
    out.pair_conn = Eigen::MatrixXd::Zero(n_pair_bonds, n_pair_bonds);
    if (ns == 0) return out;

    // Identity overlap environments on `d = 3` (`0: |0>, 1: |up>, 2: |dn>`)
    std::vector<Eigen::MatrixXd> l_id(static_cast<std::size_t>(ns + 1), Eigen::MatrixXd::Ones(1, 1));
    for (int k = 0; k < ns; ++k) {
        const auto& ak = mps_in[static_cast<std::size_t>(k)];
        const int cr = static_cast<int>(ak[0].cols());
        Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(cr, cr);
        for (int s = 0; s < 3; ++s) {
            nxt.noalias() += ak[static_cast<std::size_t>(s)].transpose() * l_id[static_cast<std::size_t>(k)] * ak[static_cast<std::size_t>(s)];
        }
        l_id[static_cast<std::size_t>(k + 1)] = std::move(nxt);
    }
    const double norm_sq = l_id[static_cast<std::size_t>(ns)](0, 0);
    const double inv_norm_sq = (norm_sq > 1.0e-30) ? (1.0 / norm_sq) : 1.0;

    std::vector<Eigen::MatrixXd> r_id(static_cast<std::size_t>(ns + 1), Eigen::MatrixXd::Ones(1, 1));
    for (int k = ns - 1; k >= 0; --k) {
        const auto& ak = mps_in[static_cast<std::size_t>(k)];
        const int cl = static_cast<int>(ak[0].rows());
        Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(cl, cl);
        for (int s = 0; s < 3; ++s) {
            nxt.noalias() += ak[static_cast<std::size_t>(s)] * r_id[static_cast<std::size_t>(k + 1)] * ak[static_cast<std::size_t>(s)].transpose();
        }
        r_id[static_cast<std::size_t>(k)] = std::move(nxt);
    }

    auto step_f = [&](const Eigen::MatrixXd& env, int k) -> Eigen::MatrixXd {
        const auto& ak = mps_in[static_cast<std::size_t>(k)];
        return ak[0].transpose() * env * ak[0]
             - ak[1].transpose() * env * ak[1]
             - ak[2].transpose() * env * ak[2];
    };
    // Single-transition step `<bra| |s_bra><s_ket| |ket>`: `ak[s_bra]^T * env * ak[s_ket]`
    auto step_trans = [&](const Eigen::MatrixXd& env, int k, int s_bra, int s_ket) -> Eigen::MatrixXd {
        const auto& ak = mps_in[static_cast<std::size_t>(k)];
        return ak[static_cast<std::size_t>(s_bra)].transpose() * env * ak[static_cast<std::size_t>(s_ket)];
    };

    for (int a = 0; a < ns; ++a) {
        const Eigen::MatrixXd& la = l_id[static_cast<std::size_t>(a)];
        const Eigen::MatrixXd& ra = r_id[static_cast<std::size_t>(a + 1)];
        out.one_rdm_up(a, a) = (step_trans(la, a, 1, 1).cwiseProduct(ra)).sum() * inv_norm_sq;
        out.one_rdm_dn(a, a) = (step_trans(la, a, 2, 2).cwiseProduct(ra)).sum() * inv_norm_sq;
        const double sp_a = (step_trans(la, a, 1, 2).cwiseProduct(ra)).sum() * inv_norm_sq;
        const double sm_a = (step_trans(la, a, 2, 1).cwiseProduct(ra)).sum() * inv_norm_sq;
        out.one_rdm_up_dn(a, a) = sp_a;
        out.one_rdm_dn_up(a, a) = sm_a;

        // cdu = |1><0| -> s_bra = 1, s_ket = 0; cdd = |2><0| -> s_bra = 2, s_ket = 0
        Eigen::MatrixXd env_cdu = step_trans(la, a, 1, 0);
        Eigen::MatrixXd env_cdd = step_trans(la, a, 2, 0);
        for (int b = a + 1; b < ns; ++b) {
            const Eigen::MatrixXd& rb = r_id[static_cast<std::size_t>(b + 1)];
            // cu = |0><1| -> s_bra = 0, s_ket = 1; cd = |0><2| -> s_bra = 0, s_ket = 2
            const double gu = (step_trans(env_cdu, b, 0, 1).cwiseProduct(rb)).sum() * inv_norm_sq;
            const double gd = (step_trans(env_cdd, b, 0, 2).cwiseProduct(rb)).sum() * inv_norm_sq;
            const double gud = (step_trans(env_cdu, b, 0, 2).cwiseProduct(rb)).sum() * inv_norm_sq;
            const double gdu = (step_trans(env_cdd, b, 0, 1).cwiseProduct(rb)).sum() * inv_norm_sq;
            out.one_rdm_up(a, b) = out.one_rdm_up(b, a) = gu;
            out.one_rdm_dn(a, b) = out.one_rdm_dn(b, a) = gd;
            out.one_rdm_up_dn(a, b) = gud;
            out.one_rdm_dn_up(b, a) = gud;
            out.one_rdm_dn_up(a, b) = gdu;
            out.one_rdm_up_dn(b, a) = gdu;
            if (b + 1 < ns) {
                env_cdu = step_f(env_cdu, b);
                env_cdd = step_f(env_cdd, b);
            }
        }
    }

    if (n_pair_bonds <= 0) return out;

    auto apply_two_site = [&](int a_in, int b_in, int s_a, int s_b) -> std::vector<RealSiteMps> {
        const int a = std::min(a_in, b_in);
        const int b = std::max(a_in, b_in);
        const int sa = (a_in < b_in) ? s_a : s_b;
        const int sb = (a_in < b_in) ? s_b : s_a;
        std::vector<RealSiteMps> m = mps_in;
        auto zero_and_ann = [&](RealSiteMps& site_t, int spin_s) {
            const int cl = static_cast<int>(site_t[0].rows());
            const int cr = static_cast<int>(site_t[0].cols());
            site_t[0] = site_t[static_cast<std::size_t>(spin_s)];
            site_t[1] = Eigen::MatrixXd::Zero(cl, cr);
            site_t[2] = Eigen::MatrixXd::Zero(cl, cr);
        };
        zero_and_ann(m[static_cast<std::size_t>(a)], sa);
        for (int r = a + 1; r < b; ++r) {
            m[static_cast<std::size_t>(r)][1] = -m[static_cast<std::size_t>(r)][1];
            m[static_cast<std::size_t>(r)][2] = -m[static_cast<std::size_t>(r)][2];
        }
        zero_and_ann(m[static_cast<std::size_t>(b)], sb);
        return m;
    };

    auto overlap_mps = [&](const std::vector<RealSiteMps>& ma, const std::vector<RealSiteMps>& mb) -> double {
        Eigen::MatrixXd env = Eigen::MatrixXd::Ones(1, 1);
        for (int k = 0; k < ns; ++k) {
            const int cr_a = static_cast<int>(ma[static_cast<std::size_t>(k)][0].cols());
            const int cr_b = static_cast<int>(mb[static_cast<std::size_t>(k)][0].cols());
            Eigen::MatrixXd nxt = Eigen::MatrixXd::Zero(cr_a, cr_b);
            for (int s = 0; s < 3; ++s) {
                nxt.noalias() += ma[static_cast<std::size_t>(k)][static_cast<std::size_t>(s)].transpose()
                               * env
                               * mb[static_cast<std::size_t>(k)][static_cast<std::size_t>(s)];
            }
            env = std::move(nxt);
        }
        return env(0, 0) * inv_norm_sq;
    };

    std::vector<std::pair<std::vector<RealSiteMps>, std::vector<RealSiteMps>>> branches(static_cast<std::size_t>(n_pair_bonds));
    for (int i = 0; i < n_pair_bonds; ++i) {
        const int a = std::min(pair_bonds[2 * i], pair_bonds[2 * i + 1]);
        const int b = std::max(pair_bonds[2 * i], pair_bonds[2 * i + 1]);
        branches[static_cast<std::size_t>(i)] = {apply_two_site(a, b, 1, 2), apply_two_site(a, b, 2, 1)};
    }
    for (int i = 0; i < n_pair_bonds; ++i) {
        const int sa = pair_bonds[2 * i];
        const int sb = pair_bonds[2 * i + 1];
        const auto& [m1_i, m2_i] = branches[static_cast<std::size_t>(i)];
        for (int j = i; j < n_pair_bonds; ++j) {
            const int sc = pair_bonds[2 * j];
            const int sd = pair_bonds[2 * j + 1];
            const auto& [m1_j, m2_j] = branches[static_cast<std::size_t>(j)];
            const double raw_v = 0.5 * (
                overlap_mps(m1_i, m1_j) - overlap_mps(m1_i, m2_j)
                - overlap_mps(m2_i, m1_j) + overlap_mps(m2_i, m2_j)
            );
            const double conn_v = raw_v - tj_singlet_pair_wick_subtraction(
                sa, sb, sc, sd, out.one_rdm_up, out.one_rdm_dn, out.one_rdm_up_dn, out.one_rdm_dn_up
            );
            out.pair_raw(i, j) = out.pair_raw(j, i) = raw_v;
            out.pair_conn(i, j) = out.pair_conn(j, i) = conn_v;
        }
    }
    return out;
}

}  // namespace tj_detail
}  // namespace equipoise
