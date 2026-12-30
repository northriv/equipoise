// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <arm_neon.h>
#endif
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <dispatch/dispatch.h>
#else
#include <exception>
#include <mutex>
#include <thread>
#endif

#include "kame_concurrency.hpp"

namespace equipoise {

// ============================================================================
// 1. ToricCodeCpp: O(P alpha(P)) Graphic-Matroid Closed-Loop Born Pinning
//    Scales cleanly to P = 100,000 - 1,000,000+ link spins in milliseconds,
//    bit-for-bit identical to dense O(P^3) `affine_flag_born_pin`.
// ============================================================================
class ToricCodeCpp : public KamePooledObject {
public:
    using ArrayXu8 = Eigen::Array<uint8_t, Eigen::Dynamic, 1>;
    using ArrayXi64 = Eigen::Array<int64_t, Eigen::Dynamic, 1>;

    ToricCodeCpp(int lx, int ly) : lx_(lx), ly_(ly), v_cnt_(lx * ly), P_(2 * lx * ly) {
        if (lx_ < 2 || ly_ < 2 || static_cast<int64_t>(lx_) * static_cast<int64_t>(ly_) > 2000000LL) {
            throw std::invalid_argument("Require lx, ly >= 2 and lx * ly <= 2,000,000");
        }
        u_dual_ = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(P_));
        v_dual_ = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(P_));
        omega_ = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(P_), 0);

        for (int x = 0; x < lx_; ++x) {
            const int xm = (x == 0) ? (lx_ - 1) : (x - 1);
            for (int y = 0; y < ly_; ++y) {
                const int ym = (y == 0) ? (ly_ - 1) : (y - 1);
                const int cell = x * ly_ + y;
                const int eh = 2 * cell;
                const int ev = 2 * cell + 1;
                (*u_dual_)[static_cast<size_t>(eh)] = cell;
                (*v_dual_)[static_cast<size_t>(eh)] = x * ly_ + ym;
                if (y == 0) (*omega_)[static_cast<size_t>(eh)] = 1;

                (*u_dual_)[static_cast<size_t>(ev)] = cell;
                (*v_dual_)[static_cast<size_t>(ev)] = xm * ly_ + y;
                if (x == 0) (*omega_)[static_cast<size_t>(ev)] = 2;
            }
        }
    }

    int lx() const noexcept { return lx_; }
    int ly() const noexcept { return ly_; }
    int total_spins() const noexcept { return P_; }

    ArrayXu8 sample_closed_loop_config_graph(
        bool logical_basis_z,
        int sx,
        int sy,
        const Eigen::Ref<const ArrayXi64>& perm,
        const Eigen::Ref<const ArrayXu8>& c_mask
    ) const {
        if (perm.size() != P_ || c_mask.size() != P_) {
            throw std::invalid_argument("perm and c_mask must have length P");
        }
        return run_core(logical_basis_z, sx & 1, sy & 1, perm.data(), c_mask.data());
    }

    ArrayXu8 sample_closed_loop_config_seeded(bool logical_basis_z, int sx, int sy, uint64_t seed) const {
        std::mt19937_64 gen(seed);
        auto perm = std::make_unique<std::vector<int64_t>>(static_cast<size_t>(P_));
        std::iota(perm->begin(), perm->end(), int64_t{0});
        for (int i = P_ - 1; i > 0; --i) {
            int j = static_cast<int>(gen() % static_cast<uint64_t>(i + 1));
            std::swap((*perm)[static_cast<size_t>(i)], (*perm)[static_cast<size_t>(j)]);
        }
        auto cmask = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(P_));
        uint64_t bits = 0;
        for (int i = 0; i < P_; ++i) {
            if ((i & 63) == 0) bits = gen();
            (*cmask)[static_cast<size_t>(i)] = static_cast<uint8_t>((bits >> (i & 63)) & 1ULL);
        }
        return run_core(logical_basis_z, sx & 1, sy & 1, perm->data(), cmask->data());
    }

    std::pair<bool, std::pair<int, int>> verify_closed_loop_config(const Eigen::Ref<const ArrayXu8>& bits) const {
        if (bits.size() != P_) {
            throw std::invalid_argument("bits length must equal P");
        }
        const uint8_t* b = bits.data();
        for (int x = 0; x < lx_; ++x) {
            const int xp = (x + 1 == lx_) ? 0 : (x + 1);
            for (int y = 0; y < ly_; ++y) {
                const int yp = (y + 1 == ly_) ? 0 : (y + 1);
                int s = b[2 * (x * ly_ + y)] ^ b[2 * (xp * ly_ + y) + 1] ^
                        b[2 * (x * ly_ + yp)] ^ b[2 * (x * ly_ + y) + 1];
                if (s & 1) return {false, {0, 0}};
            }
        }
        int wx = 0, wy = 0;
        for (int x = 0; x < lx_; ++x) wx ^= b[2 * (x * ly_)];
        for (int y = 0; y < ly_; ++y) wy ^= b[2 * y + 1];
        return {true, {wx & 1, wy & 1}};
    }

private:
    ArrayXu8 run_core(
        bool use_z,
        int sx,
        int sy,
        const int64_t* perm_ptr,
        const uint8_t* c_ptr
    ) const {
        auto parent = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(v_cnt_));
        std::iota(parent->begin(), parent->end(), int32_t{0});
        auto pot = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(v_cnt_), 0);
        std::vector<int32_t> uf_stack;
        uf_stack.reserve(64);

        auto find_uf = [&](int32_t x) noexcept -> std::pair<int32_t, int> {
            uf_stack.clear();
            int32_t cur = x;
            while ((*parent)[static_cast<size_t>(cur)] != cur) {
                uf_stack.push_back(cur);
                cur = (*parent)[static_cast<size_t>(cur)];
            }
            const int32_t root = cur;
            int acc = 0;
            for (auto it = uf_stack.rbegin(); it != uf_stack.rend(); ++it) {
                acc ^= static_cast<int>((*pot)[static_cast<size_t>(*it)]);
                (*pot)[static_cast<size_t>(*it)] = static_cast<uint8_t>(acc);
                (*parent)[static_cast<size_t>(*it)] = root;
            }
            return {root, acc};
        };

        struct TreeEdge {
            int32_t u;
            int32_t v;
            int32_t e;
        };
        auto tree_edges = std::make_unique<std::vector<TreeEdge>>();
        tree_edges->reserve(static_cast<size_t>(v_cnt_ - 1));

        std::array<std::pair<int32_t, int>, 2> hom_pivots{};
        int n_hom = 0;
        std::array<int, 2> hom_basis{0, 0};
        int n_basis = 0;

        ArrayXu8 x_out(P_);
        uint8_t* x_ptr = x_out.data();
        const int32_t* ud = u_dual_->data();
        const int32_t* vd = v_dual_->data();
        const uint8_t* om = omega_->data();

        for (int i = 0; i < P_; ++i) {
            x_ptr[perm_ptr[i]] = c_ptr[i] & 1U;
        }

        for (int i = P_ - 1; i >= 0; --i) {
            const int32_t e = static_cast<int32_t>(perm_ptr[i]);
            const int32_t u = ud[e];
            const int32_t v = vd[e];
            auto [ru, pu] = find_uf(u);
            auto [rv, pv] = find_uf(v);
            const int w_e = static_cast<int>(om[e]);
            if (ru != rv) {
                (*parent)[static_cast<size_t>(ru)] = rv;
                (*pot)[static_cast<size_t>(ru)] = static_cast<uint8_t>(pu ^ pv ^ w_e);
                tree_edges->push_back({u, v, e});
            } else if (use_z && n_hom < 2) {
                const int cyc_w = pu ^ pv ^ w_e;
                int res = cyc_w;
                for (int b_i = 0; b_i < n_basis; ++b_i) {
                    if ((res ^ hom_basis[static_cast<size_t>(b_i)]) < res) {
                        res ^= hom_basis[static_cast<size_t>(b_i)];
                    }
                }
                if (res != 0) {
                    hom_pivots[static_cast<size_t>(n_hom++)] = {e, cyc_w};
                    hom_basis[static_cast<size_t>(n_basis++)] = res;
                    if (n_basis == 2 && hom_basis[0] < hom_basis[1]) {
                        std::swap(hom_basis[0], hom_basis[1]);
                    }
                }
            }
        }

        // Compressed CSR adjacency for the spanning tree (exact 2 * (V - 1) directed half-edges)
        auto head = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(v_cnt_), -1);
        auto next_he = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(2 * (v_cnt_ - 1)));
        auto to_v = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(2 * (v_cnt_ - 1)));
        auto he_edge = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(2 * (v_cnt_ - 1)));
        int he_cnt = 0;
        auto add_he = [&](int32_t a, int32_t b, int32_t edge_id) noexcept {
            (*to_v)[static_cast<size_t>(he_cnt)] = b;
            (*he_edge)[static_cast<size_t>(he_cnt)] = edge_id;
            (*next_he)[static_cast<size_t>(he_cnt)] = (*head)[static_cast<size_t>(a)];
            (*head)[static_cast<size_t>(a)] = he_cnt++;
        };
        for (const auto& te : *tree_edges) {
            add_he(te.u, te.v, te.e);
            add_he(te.v, te.u, te.e);
        }

        auto order_bfs = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(v_cnt_));
        auto p_node = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(v_cnt_), -1);
        auto p_edge = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(v_cnt_), -1);
        (*order_bfs)[0] = 0;
        (*p_node)[0] = 0;
        int q_head = 0, q_tail = 1;
        while (q_head < q_tail) {
            const int32_t cur = (*order_bfs)[static_cast<size_t>(q_head++)];
            for (int32_t h = (*head)[static_cast<size_t>(cur)]; h != -1; h = (*next_he)[static_cast<size_t>(h)]) {
                const int32_t nb = (*to_v)[static_cast<size_t>(h)];
                if ((*p_node)[static_cast<size_t>(nb)] == -1) {
                    (*p_node)[static_cast<size_t>(nb)] = cur;
                    (*p_edge)[static_cast<size_t>(nb)] = (*he_edge)[static_cast<size_t>(h)];
                    (*order_bfs)[static_cast<size_t>(q_tail++)] = nb;
                }
            }
        }

        auto deg_par = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(v_cnt_), 0);
        auto solve_tree = [&]() noexcept {
            for (const auto& te : *tree_edges) x_ptr[te.e] = 0;
            std::fill(deg_par->begin(), deg_par->end(), uint8_t{0});
            uint8_t* dp = deg_par->data();
            for (int e = 0; e < P_; ++e) {
                if (x_ptr[e]) {
                    dp[ud[e]] ^= 1U;
                    dp[vd[e]] ^= 1U;
                }
            }
            const int32_t* ord = order_bfs->data();
            const int32_t* pn = p_node->data();
            const int32_t* pe = p_edge->data();
            for (int idx = v_cnt_ - 1; idx > 0; --idx) {
                const int32_t nd = ord[idx];
                if (dp[nd]) {
                    x_ptr[pe[nd]] = 1U;
                    dp[pn[nd]] ^= 1U;
                }
            }
        };

        if (use_z) {
            for (int k = 0; k < n_hom; ++k) x_ptr[hom_pivots[static_cast<size_t>(k)].first] = 0;
        }
        solve_tree();

        if (use_z) {
            int cur_w = 0;
            for (int e = 0; e < P_; ++e) {
                if (x_ptr[e]) cur_w ^= static_cast<int>(om[e]);
            }
            const int need = cur_w ^ (sx | (sy << 1));
            if (need != 0 && n_hom == 2) {
                const auto [e1, h1] = hom_pivots[0];
                const auto [e2, h2] = hom_pivots[1];
                bool done = false;
                for (int a1 = 0; a1 <= 1 && !done; ++a1) {
                    for (int a2 = 0; a2 <= 1; ++a2) {
                        if (((a1 * h1) ^ (a2 * h2)) == need) {
                            x_ptr[e1] = static_cast<uint8_t>(a1);
                            x_ptr[e2] = static_cast<uint8_t>(a2);
                            done = true;
                            break;
                        }
                    }
                }
                solve_tree();
            }
        }
        return x_out;
    }

    int lx_;
    int ly_;
    int v_cnt_;
    int P_;
    std::unique_ptr<std::vector<int32_t>> u_dual_;
    std::unique_ptr<std::vector<int32_t>> v_dual_;
    std::unique_ptr<std::vector<uint8_t>> omega_;
};

// ============================================================================
// 2. KitaevHoneycombCpp: Sparse SimplicialLDLT Kato 4-Vortex Braiding
//    (O(P^1.5) per step + Apple GCD parallelization) & ARM64 NEON
//    Bessel-Chebyshev Real-Time Majorana Propagator (O(P) memory, P >= 50,000).
// ============================================================================
class KitaevHoneycombCpp : public KamePooledObject {
public:
    using VectorXd = Eigen::VectorXd;
    using MatrixXd = Eigen::MatrixXd;
    using Matrix4d = Eigen::Matrix4d;
    using SparseMat = Eigen::SparseMatrix<double>;

    struct TopologyTag {};
    KitaevHoneycombCpp(TopologyTag, const KitaevHoneycombCpp& base, bool open_r2, int vacancy_r1)
        : l1_(base.l1_),
          l2_(base.l2_),
          P_(base.P_),
          jx_(base.jx_),
          jy_(base.jy_),
          jz_(base.jz_),
          kappa_(base.kappa_) {
        build_topology(!open_r2, vacancy_r1);
    }

    KitaevHoneycombCpp(int l1, int l2, double jx = 1.0, double jy = 1.0, double jz = 1.0, double kappa = 0.25)
        : l1_(l1), l2_(l2), P_(2 * l1 * l2), jx_(jx), jy_(jy), jz_(jz), kappa_(kappa) {
        if (l1_ < 2 || l2_ < 2 || static_cast<int64_t>(l1_) * static_cast<int64_t>(l2_) > 500000LL) {
            throw std::invalid_argument("Require l1, l2 >= 2 and l1 * l2 <= 500,000");
        }
        build_topology(true, -1);
    }

    int l1() const noexcept { return l1_; }
    int l2() const noexcept { return l2_; }
    int total_spins() const noexcept { return P_; }

    int site_index(int r1, int r2, int sub) const noexcept {
        int c1 = ((r1 % l1_) + l1_) % l1_;
        int c2 = ((r2 % l2_) + l2_) % l2_;
        return 2 * (c1 * l2_ + c2) + sub;
    }

    VectorXd uniform_flux_bonds() const {
        return VectorXd::Ones(static_cast<Eigen::Index>(bonds_.size()));
    }

    VectorXd insert_vortex_pair(const Eigen::Ref<const VectorXd>& u_in, int r1_a, int r2_a, int r1_b, int r2_b) const {
        if (u_in.size() != static_cast<Eigen::Index>(bonds_.size())) {
            throw std::invalid_argument("u_in length must match bond count");
        }
        VectorXd out = u_in;
        auto path = shortest_dual_path({r1_a, r2_a}, {r1_b, r2_b});
        for (size_t m = 0; m + 1 < path.size(); ++m) {
            out(dual_edge_bond_index(path[m], path[m + 1])) *= -1.0;
        }
        return out;
    }

    // Computes the lowest `num_modes` positive Majorana energies and their summed spatial probability
    // density `rho_j = sum_a |v_a(j)|^2` via sparse SimplicialLDLT shift-invert Rayleigh-Ritz!
    std::pair<VectorXd, VectorXd> low_energy_majorana_modes(
        const Eigen::Ref<const VectorXd>& u_vec,
        int num_positive_modes = 2,
        double sigma = 1e-3,
        int n_iter = 32
    ) const {
        if (u_vec.size() != static_cast<Eigen::Index>(bonds_.size())) {
            throw std::invalid_argument("u_vec length mismatch");
        }
        const int block_cols = std::min(P_, std::max(12, 2 * num_positive_modes + 8));
        const int eff_iter = std::max(1, n_iter);
        SparseMat K = build_sparse_k(u_vec, kappa_);
        SparseMat KTK = (K.transpose() * K).pruned(0.0);
        SparseMat M = KTK;
        SparseMat I_sp(P_, P_);
        I_sp.setIdentity();
        M += (sigma * sigma) * I_sp;

        Eigen::SimplicialLDLT<SparseMat> ldlt;
        ldlt.compute(M);
        if (ldlt.info() != Eigen::Success) {
            throw std::runtime_error("Sparse SimplicialLDLT factorization failed");
        }

        auto orthonormalize_tol = [](const MatrixXd& raw) -> MatrixXd {
            Eigen::JacobiSVD<MatrixXd> svd(raw, Eigen::ComputeThinU);
            const VectorXd& sv = svd.singularValues();
            const double thresh = (sv.size() > 0) ? (1e-10 * sv(0)) : 0.0;
            int keep_c = 0;
            for (Eigen::Index i = 0; i < sv.size(); ++i) {
                if (sv(i) > thresh) ++keep_c;
            }
            return svd.matrixU().leftCols(std::max(1, keep_c));
        };

        std::mt19937_64 gen(2026);
        std::normal_distribution<double> ndist(0.0, 1.0);
        MatrixXd Q(P_, block_cols);
        for (int c = 0; c < block_cols; ++c) {
            for (int r = 0; r < P_; ++r) Q(r, c) = ndist(gen);
        }
        orthonormalize_columns(Q);

        for (int it = 0; it < eff_iter; ++it) {
            Q = ldlt.solve(Q);
            orthonormalize_columns(Q);
        }

        const int target_pairs = std::min(num_positive_modes, P_ / 2);
        VectorXd pos_evals;
        MatrixXd V_modes;
        for (int retry = 0; retry < 3; ++retry) {
            // Augment Q with K*Q so the Rayleigh-Ritz subspace is invariant under K and pairs (+eps, -eps) cleanly.
            MatrixXd Q_raw(P_, 2 * Q.cols());
            Q_raw.leftCols(Q.cols()) = Q;
            Q_raw.rightCols(Q.cols()) = K * Q;
            MatrixXd Q_aug = orthonormalize_tol(Q_raw);

            MatrixXd KQ = K * Q_aug;
            MatrixXd G_sub = KQ.transpose() * KQ;
            G_sub = 0.5 * (G_sub + G_sub.transpose());
            Eigen::SelfAdjointEigenSolver<MatrixXd> eig(G_sub);
            const int n_ev = static_cast<int>(eig.eigenvalues().size());
            const int keep = std::min(target_pairs, n_ev / 2);
            const int n_vec = std::min(2 * keep, n_ev);
            V_modes = Q_aug * eig.eigenvectors().leftCols(n_vec);

            double max_res = 0.0;
            for (int m = 0; m < n_vec; ++m) {
                const double lam = std::max(0.0, eig.eigenvalues()(m));
                VectorXd r_vec = KTK * V_modes.col(m) - lam * V_modes.col(m);
                const double scale = std::max(1.0, lam);
                max_res = std::max(max_res, r_vec.norm() / scale);
            }
            pos_evals.resize(keep);
            for (int m = 0; m < keep; ++m) {
                const double lam_pair = 0.5 * (std::max(0.0, eig.eigenvalues()(2 * m)) +
                                               std::max(0.0, eig.eigenvalues()(2 * m + 1)));
                pos_evals(m) = std::sqrt(lam_pair);
            }
            if (max_res < 1e-4 || retry == 2) break;
            for (int it = 0; it < 24; ++it) {
                Q = ldlt.solve(Q);
                orthonormalize_columns(Q);
            }
        }
        VectorXd density = V_modes.rowwise().squaredNorm();
        return {pos_evals, density};
    }

    // O(P^1.5) per-step Sparse SimplicialLDLT + Warm-Started Subspace Kato 4-Vortex Braiding
    // (parallelized across O_12 and O_23 via Apple GCD / std::thread!).
    std::tuple<VectorXd, Matrix4d, Matrix4d, VectorXd> braid_four_vortices_sparse(
        double kappa = 0.25,
        int n_interp = 6,
        int off1_override = -1,
        int off2_override = -1,
        double sigma = 1e-3,
        int subspace_iters = 4
    ) const {
        if (l1_ < 12 || l2_ < 12) {
            throw std::invalid_argument("4-vortex braiding requires l1 >= 12 and l2 >= 12");
        }
        const int s1 = (l1_ - 2) / 2;
        const int s2 = (l2_ - 2) / 2;
        const std::pair<int, int> v1{2, 2}, v2{2, 2 + s2}, v3{2 + s1, 2 + s2}, v4{2 + s1, 2};

        VectorXd u0 = uniform_flux_bonds();
        u0 = insert_vortex_pair(u0, v1.first, v1.second, v2.first, v2.second);
        u0 = insert_vortex_pair(u0, v3.first, v3.second, v4.first, v4.second);

        // Initial 4-zero-mode frame V_init (P x 4) via 10-column Rayleigh-Ritz shift-invert
        SparseMat K0 = build_sparse_k(u0, kappa);
        SparseMat I_sp(P_, P_);
        I_sp.setIdentity();
        SparseMat M0 = K0.transpose() * K0 + (sigma * sigma) * I_sp;

        Eigen::SimplicialLDLT<SparseMat> ldlt0;
        ldlt0.compute(M0);
        if (ldlt0.info() != Eigen::Success) {
            throw std::runtime_error("Initial SimplicialLDLT factorization failed");
        }

        constexpr int kInitCols = 10;
        std::mt19937_64 gen(1337);
        std::normal_distribution<double> ndist(0.0, 1.0);
        MatrixXd Q0(P_, kInitCols);
        for (int c = 0; c < kInitCols; ++c) {
            for (int r = 0; r < P_; ++r) Q0(r, c) = ndist(gen);
        }
        orthonormalize_columns(Q0);
        for (int it = 0; it < 8; ++it) {
            Q0 = ldlt0.solve(Q0);
            orthonormalize_columns(Q0);
        }

        MatrixXd B0 = Q0.transpose() * (K0 * Q0);
        Eigen::MatrixXcd H0 = std::complex<double>(0.0, 1.0) * B0.cast<std::complex<double>>();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig0(H0);
        const int mid0 = kInitCols / 2;
        VectorXd zm_evals = eig0.eigenvalues().segment(mid0 - 2, 4);

        Eigen::MatrixXcd Uc0 = eig0.eigenvectors().middleCols(mid0 - 2, 4);
        MatrixXd Vr0(P_, 8);
        Vr0.leftCols(4) = Q0 * Uc0.real();
        Vr0.rightCols(4) = Q0 * Uc0.imag();
        Eigen::JacobiSVD<MatrixXd> svd0(Vr0, Eigen::ComputeThinU);
        MatrixXd V_init = svd0.matrixU().leftCols(4);
        VectorXd init_density = V_init.rowwise().squaredNorm();

        const int off1 = (off1_override > 0) ? off1_override : std::max(3, s1 / 2);
        const int off2 = (off2_override > 0) ? off2_override : std::max(3, s2 / 2);
        const std::pair<int, int> aux12{((2 - off1) % l1_ + l1_) % l1_, 2 + s2 / 2};
        const std::pair<int, int> aux23{2 + s1 / 2, (2 + s2 + off2) % l2_};

        using LegList = std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>>;
        LegList legs12{{v1, aux12}, {v2, v1}, {aux12, v2}};
        LegList legs23{{v2, aux23}, {v3, v2}, {aux23, v3}};

        auto run_exchange = [&](const LegList& legs) -> Matrix4d {
            VectorXd u_c = u0;
            MatrixXd v_c = V_init;
            // Build fixed-pattern sparse template with tiny non-pruned structure so analyzePattern runs ONCE!
            Eigen::SimplicialLDLT<SparseMat> solver;
            bool analyzed = false;

            for (const auto& [pa, pb] : legs) {
                auto pth = shortest_dual_path(pa, pb);
                for (size_t m = 0; m + 1 < pth.size(); ++m) {
                    const int e_idx = dual_edge_bond_index(pth[m], pth[m + 1]);
                    const double u_orig = u_c(e_idx);
                    for (int s = 1; s <= n_interp; ++s) {
                        u_c(e_idx) = u_orig * std::cos(M_PI * static_cast<double>(s) / static_cast<double>(n_interp));
                        SparseMat Ks = build_sparse_k(u_c, kappa);
                        SparseMat Ms = Ks.transpose() * Ks + (sigma * sigma) * I_sp;
                        if (!analyzed) {
                            solver.analyzePattern(Ms);
                            analyzed = true;
                        }
                        solver.factorize(Ms);
                        if (solver.info() != Eigen::Success) {
                            solver.compute(Ms);
                        }
                        // Warm-started inverse subspace iteration from previous 4-mode basis v_c!
                        MatrixXd P4 = v_c;
                        for (int it = 0; it < subspace_iters; ++it) {
                            P4 = solver.solve(P4);
                            orthonormalize_columns(P4);
                        }
                        // Kato orthogonal polar projection: v_c <- P4 * polar(P4^T * v_c)
                        Matrix4d ov = P4.transpose() * v_c;
                        Eigen::JacobiSVD<Matrix4d> svd_k(ov, Eigen::ComputeFullU | Eigen::ComputeFullV);
                        v_c = P4 * (svd_k.matrixU() * svd_k.matrixV().transpose());
                    }
                    u_c(e_idx) = -u_orig;
                }
            }

            VectorXd tau = solve_site_gauge(u0, u_c);
            MatrixXd v_gauged = tau.asDiagonal() * v_c;
            Matrix4d o_raw = V_init.transpose() * v_gauged;
            if (o_raw.trace() < 0.0) o_raw = -o_raw;
            return o_raw;
        };

        std::array<Matrix4d, 2> results{};
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
        if (!equipoise::is_forked_child_process() && equipoise::effective_worker_threads() > 1U) {
            const LegList* p12 = &legs12;
            const LegList* p23 = &legs23;
            Matrix4d* res_ptr = results.data();
            dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                res_ptr[idx] = run_exchange(idx == 0 ? *p12 : *p23);
            });
        } else {
            parallel_for_std_threads(2, [&](size_t idx) {
                results[idx] = run_exchange(idx == 0 ? legs12 : legs23);
            });
        }
#else
        parallel_for_std_threads(2, [&](size_t idx) {
            results[idx] = run_exchange(idx == 0 ? legs12 : legs23);
        });
#endif
        return {zm_evals, results[0], results[1], init_density};
    }

    // ARM64 NEON Fixed-Degree (ELLPACK-9) Bessel-Chebyshev Real-Time Propagator:
    // Computes `v(t) = exp(2 K t) v_0` to machine precision (`~1e-15`) in O(P) memory without diagonalization!
    // Supports periodic torus (`open_r2 = false`) and open boundary cylinder (`open_r2 = true`, with optional vacancy).
    VectorXd propagate_majorana_chebyshev(
        const Eigen::Ref<const VectorXd>& v0,
        double t,
        bool open_r2 = false,
        int vacancy_r1 = -1
    ) const {
        if (v0.size() != P_) {
            throw std::invalid_argument("v0 length must equal P");
        }
        if (std::abs(t) < 1e-15) {
            return v0;
        }

        // Build 9-slot ELLPACK table (`nbr_idx[q * 9 + c]`, `nbr_val[q * 9 + c]`) for K
        std::unique_ptr<KitaevHoneycombCpp> cyl_holder;
        const KitaevHoneycombCpp* topo = this;
        if (open_r2 || vacancy_r1 >= 0) {
            cyl_holder = std::make_unique<KitaevHoneycombCpp>(TopologyTag{}, *this, open_r2, vacancy_r1);
            topo = cyl_holder.get();
        }

        constexpr int kMaxDeg = 9;
        auto ell_idx = std::make_unique<std::vector<int32_t>>(static_cast<size_t>(P_ * kMaxDeg), 0);
        auto ell_val = std::make_unique<std::vector<double>>(static_cast<size_t>(P_ * kMaxDeg), 0.0);
        auto deg_cnt = std::make_unique<std::vector<int>>(static_cast<size_t>(P_), 0);

        auto accum_entry = [&](int r, int c, double val) {
            int& cnt = (*deg_cnt)[static_cast<size_t>(r)];
            for (int k = 0; k < cnt; ++k) {
                if ((*ell_idx)[static_cast<size_t>(r * kMaxDeg + k)] == c) {
                    (*ell_val)[static_cast<size_t>(r * kMaxDeg + k)] += val;
                    return;
                }
            }
            if (cnt < kMaxDeg) {
                (*ell_idx)[static_cast<size_t>(r * kMaxDeg + cnt)] = c;
                (*ell_val)[static_cast<size_t>(r * kMaxDeg + cnt)] = val;
                ++cnt;
            }
        };

        for (const auto& bd : topo->bonds_) {
            accum_entry(bd.a, bd.b, bd.j);
            accum_entry(bd.b, bd.a, -bd.j);
        }
        if (kappa_ != 0.0) {
            for (const auto& nnn : topo->nnn_terms_) {
                accum_entry(nnn.i, nnn.k, kappa_);
                accum_entry(nnn.k, nnn.i, -kappa_);
            }
        }

        // Strict Gershgorin spectral bound on ||2 K||_2 <= 2 * max_r sum_c |K_{rc}|
        double max_row_sum = 0.0;
        for (int r = 0; r < P_; ++r) {
            double s = 0.0;
            for (int c = 0; c < kMaxDeg; ++c) {
                s += std::abs((*ell_val)[static_cast<size_t>(r * kMaxDeg + c)]);
            }
            max_row_sum = std::max(max_row_sum, s);
        }
        const double omega = std::max(1e-9, 2.0 * max_row_sum);
        const double sgn_t = (t >= 0.0) ? 1.0 : -1.0;
        const double abs_arg = omega * std::abs(t);
        const int pad = std::max(48, static_cast<int>(std::ceil(10.0 * std::cbrt(std::max(1.0, abs_arg)) + 28.0)));
        const int max_m = static_cast<int>(std::ceil(abs_arg)) + pad;
        const auto j_coeffs = bessel_j_table(abs_arg, max_m);

        const int32_t* const idx_ptr = ell_idx->data();
        const double* const val_ptr = ell_val->data();

        auto apply_scaled_k = [&](const double* __restrict x, double* __restrict y, double scale) noexcept {
            for (int r = 0; r < P_; ++r) {
                const int32_t* ip = idx_ptr + r * kMaxDeg;
                const double* vp = val_ptr + r * kMaxDeg;
                double acc = vp[0] * x[ip[0]] + vp[1] * x[ip[1]] + vp[2] * x[ip[2]] +
                             vp[3] * x[ip[3]] + vp[4] * x[ip[4]] + vp[5] * x[ip[5]] +
                             vp[6] * x[ip[6]] + vp[7] * x[ip[7]] + vp[8] * x[ip[8]];
                y[r] = scale * acc;
            }
        };

        VectorXd t_prev = v0;
        VectorXd t_cur(P_);
        VectorXd t_next(P_);
        apply_scaled_k(t_prev.data(), t_cur.data(), sgn_t * (2.0 / omega));

        VectorXd out = j_coeffs[0] * t_prev + (2.0 * j_coeffs[1]) * t_cur;
        const double four_over_omega = sgn_t * (4.0 / omega);

        for (int m = 2; m <= max_m; ++m) {
            const double jm = 2.0 * j_coeffs[static_cast<size_t>(m)];
            if (m > abs_arg + 0.5 * static_cast<double>(pad) && std::abs(jm) < 1e-16) {
                break;
            }
            apply_scaled_k(t_cur.data(), t_next.data(), four_over_omega);

            double* __restrict nxt = t_next.data();
            const double* __restrict prv = t_prev.data();
            double* __restrict dst = out.data();
            int q = 0;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
            const float64x2_t v_jm = vdupq_n_f64(jm);
            for (; q + 2 <= P_; q += 2) {
                float64x2_t vn = vaddq_f64(vld1q_f64(nxt + q), vld1q_f64(prv + q));
                vst1q_f64(nxt + q, vn);
                vst1q_f64(dst + q, vfmaq_f64(vld1q_f64(dst + q), v_jm, vn));
            }
#endif
            for (; q < P_; ++q) {
                nxt[q] += prv[q];
                dst[q] += jm * nxt[q];
            }
            t_prev.swap(t_cur);
            t_cur.swap(t_next);
        }
        return out;
    }

    // Sign-problem-free Nasu-Udagawa-Motome Finite-Temperature Majorana QMC with:
    //   1. Two-pass (x, y)-first spanning-tree Z_2 gauge fixing (N_cell + 1 co-tree bonds, local 2-hexagon z flips),
    //   2. Lowest-energy flux-free boundary twist (wx, wy) in {+1, -1}^2 initialization (Lieb Casimir sector),
    //   3. Real half-sized (P/2) x (P/2) bipartite G = M^T M solver with O(1) 4-entry rank update when kappa == 0
    //      (and general real symmetric K^T K solver when kappa != 0) + O(1) incremental hexagon flux & chi_W(T),
    //   4. Barrier-free `kamestm` 1D causal-wavefront Parallel Tempering (`use_stm_wavefront = true`, TV = 0)
    //      + `kamepoolalloc` lock-free replica pooling + n_bins delete-1 Jackknife specific-heat error bars.
    std::tuple<VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, int64_t, int64_t>
    thermodynamics_qmc_parallel(
        const Eigen::Ref<const VectorXd>& temps_in,
        int n_therm = 120,
        int n_sweeps = 300,
        int swap_interval = 2,
        uint64_t seed = 42,
        int n_bins = 10,
        bool use_hybrid_accel = true,
        bool use_stm_wavefront = true
    ) const {
        const int n_req = static_cast<int>(temps_in.size());
        if (n_req < 2) {
            throw std::invalid_argument("temperatures must contain at least 2 positive values");
        }
        for (int k = 0; k < n_req; ++k) {
            if (!(temps_in(k) > 0.0)) {
                throw std::invalid_argument("all temperatures must be strictly positive");
            }
        }
        const double max_j_sc = std::max({1.0e-6, std::abs(jx_), std::abs(jy_), std::abs(jz_), std::abs(kappa_)});
        std::vector<double> knots;
        knots.reserve(static_cast<size_t>(n_req) + 1);
        for (int k = 0; k < n_req; ++k) knots.push_back(temps_in(k));
        const double t_max_req = *std::max_element(knots.begin(), knots.end());
        knots.push_back(std::max(t_max_req, 10.0 * max_j_sc));
        std::sort(knots.begin(), knots.end());
        std::vector<double> uniq;
        for (double v : knots) {
            if (uniq.empty() || std::abs(v - uniq.back()) > 1e-12 * std::max(1.0, std::abs(v))) {
                uniq.push_back(v);
            }
        }
        std::vector<double> ladder;
        ladder.push_back(uniq[0]);
        constexpr double kMaxRatio = 1.25;
        const double log_max_r = std::log(kMaxRatio);
        for (size_t i = 0; i + 1 < uniq.size(); ++i) {
            const double lo = uniq[i];
            const double hi = uniq[i + 1];
            const int n_seg = std::max(1, static_cast<int>(std::ceil(std::log(hi / lo) / log_max_r)));
            for (int s = 1; s <= n_seg; ++s) {
                ladder.push_back(lo * std::pow(hi / lo, static_cast<double>(s) / static_cast<double>(n_seg)));
            }
        }
        if (static_cast<int>(ladder.size()) == n_req) {
            return thermodynamics_qmc_parallel_core_(
                temps_in, n_therm, n_sweeps, swap_interval, seed, n_bins, use_hybrid_accel, use_stm_wavefront
            );
        }
        VectorXd t_all(static_cast<Eigen::Index>(ladder.size()));
        for (size_t i = 0; i < ladder.size(); ++i) t_all(static_cast<Eigen::Index>(i)) = ladder[i];
        auto full = thermodynamics_qmc_parallel_core_(
            t_all, n_therm, n_sweeps, swap_interval, seed, n_bins, use_hybrid_accel, use_stm_wavefront
        );
        std::vector<int> pick(static_cast<size_t>(n_req), 0);
        for (int i = 0; i < n_req; ++i) {
            const double tgt = temps_in(i);
            int best_j = 0;
            double best_d = std::abs(ladder[0] - tgt);
            for (size_t j = 1; j < ladder.size(); ++j) {
                const double d = std::abs(ladder[j] - tgt);
                if (d < best_d) {
                    best_d = d;
                    best_j = static_cast<int>(j);
                }
            }
            pick[static_cast<size_t>(i)] = best_j;
        }
        auto gather = [&](const VectorXd& src) -> VectorXd {
            VectorXd dst(n_req);
            for (int i = 0; i < n_req; ++i) dst(i) = src(pick[static_cast<size_t>(i)]);
            return dst;
        };
        const VectorXd& sw_full = std::get<11>(full);
        std::vector<int> ord_req(static_cast<size_t>(n_req));
        std::iota(ord_req.begin(), ord_req.end(), 0);
        std::sort(ord_req.begin(), ord_req.end(), [&](int a, int b) { return temps_in(a) < temps_in(b); });
        VectorXd sw_req(n_req - 1);
        for (int k = 0; k < n_req - 1; ++k) {
            const int j0 = pick[static_cast<size_t>(ord_req[static_cast<size_t>(k)])];
            const int j1 = pick[static_cast<size_t>(ord_req[static_cast<size_t>(k + 1)])];
            if (j1 <= j0) {
                sw_req(k) = (j0 < sw_full.size()) ? sw_full(j0) : 1.0;
            } else {
                double mn = sw_full(j0);
                for (int j = j0 + 1; j < j1 && j < sw_full.size(); ++j) mn = std::min(mn, sw_full(j));
                sw_req(k) = mn;
            }
        }
        return {
            temps_in,
            gather(std::get<1>(full)),
            gather(std::get<2>(full)),
            gather(std::get<3>(full)),
            gather(std::get<4>(full)),
            gather(std::get<5>(full)),
            gather(std::get<6>(full)),
            gather(std::get<7>(full)),
            gather(std::get<8>(full)),
            gather(std::get<9>(full)),
            gather(std::get<10>(full)),
            sw_req,
            std::get<12>(full),
            std::get<13>(full),
        };
    }

    std::tuple<VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, VectorXd, int64_t, int64_t>
    thermodynamics_qmc_parallel_core_(
        const Eigen::Ref<const VectorXd>& temps_in,
        int n_therm = 120,
        int n_sweeps = 300,
        int swap_interval = 2,
        uint64_t seed = 42,
        int n_bins = 10,
        bool use_hybrid_accel = true,
        bool use_stm_wavefront = true
    ) const {
        const int n_t = static_cast<int>(temps_in.size());
        if (n_t < 2) {
            throw std::invalid_argument("temperatures must contain at least 2 positive values");
        }
        for (int k = 0; k < n_t; ++k) {
            if (!(temps_in(k) > 0.0)) {
                throw std::invalid_argument("all temperatures must be strictly positive");
            }
        }
        if (n_therm < 0 || n_sweeps < 2 || n_bins < 2) {
            throw std::invalid_argument("Require n_therm >= 0, n_sweeps >= 2, and n_bins >= 2");
        }
        if (P_ > 1024) {
            throw std::invalid_argument("Dense O(N^3) per-bond Majorana QMC requires P <= 1,024");
        }
        n_bins = std::min(n_bins, n_sweeps);

        std::vector<int> ord(static_cast<size_t>(n_t));
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return temps_in(a) < temps_in(b); });

        VectorXd t_sorted(n_t);
        VectorXd betas(n_t);
        for (int k = 0; k < n_t; ++k) {
            t_sorted(k) = temps_in(ord[static_cast<size_t>(k)]);
            betas(k) = 1.0 / t_sorted(k);
        }

        const int n_cell = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());

        // Two-pass spanning-tree Z_2 gauge fixing: ('x', 'y') bonds first so nearly all 'z' bonds remain local 2-hexagon flips
        std::vector<int> parent(static_cast<size_t>(P_));
        std::iota(parent.begin(), parent.end(), 0);
        auto find_root = [&](int x) {
            while (parent[static_cast<size_t>(x)] != x) {
                parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
                x = parent[static_cast<size_t>(x)];
            }
            return x;
        };
        std::vector<int> tree_edges;
        tree_edges.reserve(static_cast<size_t>(P_));
        std::vector<int> cotree;
        cotree.reserve(static_cast<size_t>(n_cell + 4));
        for (int pass = 0; pass < 2; ++pass) {
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const bool is_z = (bonds_[static_cast<size_t>(b_id)].ch == 'z');
                if ((pass == 0 && is_z) || (pass == 1 && !is_z)) continue;
                const int ra = find_root(bonds_[static_cast<size_t>(b_id)].a);
                const int rb = find_root(bonds_[static_cast<size_t>(b_id)].b);
                if (ra != rb) {
                    parent[static_cast<size_t>(ra)] = rb;
                    tree_edges.push_back(b_id);
                } else {
                    cotree.push_back(b_id);
                }
            }
        }
        const int n_co = static_cast<int>(cotree.size());

        // Precompute B-column neighbors of each A-row for O(1) symmetric G = M^T M update
        std::vector<std::array<int, 3>> a_cols(static_cast<size_t>(n_cell), {-1, -1, -1});
        for (int r_a = 0; r_a < n_cell; ++r_a) {
            const int a_site = 2 * r_a;
            for (int ci = 0; ci < 3; ++ci) {
                const int b_id = bond_lookup_[static_cast<size_t>(a_site * 3 + ci)];
                if (b_id >= 0) {
                    a_cols[static_cast<size_t>(r_a)][static_cast<size_t>(ci)] = bonds_[static_cast<size_t>(b_id)].b / 2;
                }
            }
        }

        // Precompute the 6 bond indices around each complete hexagonal plaquette and bond -> plaquettes map
        std::vector<std::array<int, 6>> plaq_bonds;
        plaq_bonds.reserve(static_cast<size_t>(n_cell));
        std::vector<std::vector<int>> bond_to_plaqs(static_cast<size_t>(n_bonds));
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                std::array<int, 6> cand_slots = {
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 1)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 1)],
                };
                bool ok_p = true;
                for (int sl : cand_slots) {
                    if (sl < 0) ok_p = false;
                }
                if (ok_p) {
                    const int p_id = static_cast<int>(plaq_bonds.size());
                    plaq_bonds.push_back(cand_slots);
                    for (int sl : cand_slots) {
                        auto& vec = bond_to_plaqs[static_cast<size_t>(sl)];
                        auto it = std::find(vec.begin(), vec.end(), p_id);
                        if (it == vec.end()) {
                            vec.push_back(p_id);
                        } else {
                            vec.erase(it);
                        }
                    }
                }
            }
        }
        const int n_plaq = static_cast<int>(plaq_bonds.size());

        const bool bipartite = (std::abs(kappa_) < 1e-15);
        const double s0_par = parity_projection_base_sign_();
        const double max_j_scale = std::max({1.0e-6, std::abs(jx_), std::abs(jy_), std::abs(jz_), std::abs(kappa_)});

        auto eval_log_zf = [](const VectorXd& eps, double beta) noexcept -> double {
            return std::get<0>(projected_sector_moments_signed_eps_(eps, beta));
        };

        struct ReplicaState : public QmcStmStateBase {
            VectorXd u;
            MatrixXd M;
            MatrixXd G;
            VectorXd eps;
            std::vector<int8_t> w_plaq;
            int sum_w = 0;
            int diff_from_gs = 0;
            int flips_since_refresh = 0;
            double log_zf = 0.0;
            // KAME-style low-T waiting-time (BKL) + ping-pong probability cache state
            bool accel_mode = false;
            int cached_beta_idx = -1;
            int64_t rem_wait = 0;
            VectorXd cur_probs;
            double cur_sum_p = 0.0;
            VectorXd saved_probs;
            double saved_sum_p = 0.0;
            int saved_return_ci = -1;
            int saved_beta_idx = -1;
            double log_zf_f32 = 0.0;
            bool has_f32 = false;

            const VectorXd& spectrum() const noexcept override { return eps; }
            int gs_hamming_distance() const noexcept override { return diff_from_gs; }
        };

        std::vector<local_shared_ptr<ReplicaState>> reps_vec(static_cast<size_t>(n_t));
        auto solvers_holder = std::make_unique<std::vector<Eigen::SelfAdjointEigenSolver<MatrixXd>>>();
        solvers_holder->reserve(static_cast<size_t>(n_t));
        auto rngs_holder = std::make_unique<std::vector<std::mt19937_64>>();
        rngs_holder->reserve(static_cast<size_t>(n_t));

        for (int k = 0; k < n_t; ++k) {
            reps_vec[static_cast<size_t>(k)].reset(new ReplicaState());
            solvers_holder->emplace_back(bipartite ? n_cell : P_);
            rngs_holder->emplace_back(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(k + 1)));
        }

        auto build_full_spectrum = [&](ReplicaState& st, Eigen::SelfAdjointEigenSolver<MatrixXd>& solver) {
            if (bipartite) {
                st.M.setZero(n_cell, n_cell);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    st.M(bd.a / 2, bd.b / 2) += bd.j * st.u(b_id);
                }
                st.G.noalias() = st.M.transpose() * st.M;
                solver.compute(st.G, Eigen::EigenvaluesOnly);
                const auto& ev = solver.eigenvalues();
                st.eps.resize(n_cell);
                for (int m = 0; m < n_cell; ++m) {
                    st.eps(m) = std::sqrt(std::max(0.0, ev(m)));
                }
                if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, st.eps(0)) < -0.5) {
                    st.eps(0) = -st.eps(0);
                }
            } else {
                MatrixXd K = MatrixXd::Zero(P_, P_);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    const double val = bd.j * st.u(b_id);
                    K(bd.a, bd.b) += val;
                    K(bd.b, bd.a) -= val;
                }
                for (const auto& nnn : nnn_terms_) {
                    const double val = kappa_ * st.u(nnn.e1) * st.u(nnn.e2);
                    K(nnn.i, nnn.k) += val;
                    K(nnn.k, nnn.i) -= val;
                }
                st.G.noalias() = K.transpose() * K;
                solver.compute(st.G, Eigen::EigenvaluesOnly);
                const auto& ev = solver.eigenvalues();
                st.eps.resize(n_cell);
                for (int m = 0; m < n_cell; ++m) {
                    st.eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                }
                if (n_cell > 0 && sector_parity_sign_general_(s0_par, st.u, K, st.eps(0)) < -0.5) {
                    st.eps(0) = -st.eps(0);
                }
            }
            st.w_plaq.assign(static_cast<size_t>(n_plaq), 1);
            st.sum_w = 0;
            for (int p_id = 0; p_id < n_plaq; ++p_id) {
                int sgn = 1;
                for (int b_id : plaq_bonds[static_cast<size_t>(p_id)]) {
                    if (st.u(b_id) < 0.0) sgn = -sgn;
                }
                st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
                st.sum_w += sgn;
            }
        };

        // Evaluate all 4 flux-free boundary twists (wx, wy) in {+1, -1}^2 gauge-fixed onto tree_edges
        std::vector<std::vector<std::pair<int, int>>> tree_adj(static_cast<size_t>(P_));
        for (int b_id : tree_edges) {
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].a)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].b, b_id
            );
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].b)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].a, b_id
            );
        }
        VectorXd u_gs = VectorXd::Ones(n_bonds);
        std::array<VectorXd, 3> hom_mults;
        {
            double best_e0 = 1e300;
            ReplicaState probe;
            for (int mask = 0; mask < 4; ++mask) {
                const double wx = (mask & 1) ? -1.0 : 1.0;
                const double wy = (mask & 2) ? -1.0 : 1.0;
                VectorXd u_raw = VectorXd::Ones(n_bonds);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    const int r1 = (bd.a / 2) / l2_;
                    const int r2 = (bd.a / 2) % l2_;
                    if (bd.ch == 'x' && r1 == l1_ - 1) u_raw(b_id) *= wx;
                    if (bd.ch == 'y' && r2 == l2_ - 1) u_raw(b_id) *= wy;
                }
                std::vector<int> tau(static_cast<size_t>(P_), 0);
                for (int q = 0; q < P_; ++q) {
                    if (tau[static_cast<size_t>(q)] != 0) continue;
                    tau[static_cast<size_t>(q)] = 1;
                    std::vector<int> stk{q};
                    while (!stk.empty()) {
                        const int cur = stk.back();
                        stk.pop_back();
                        for (const auto& [nb, e_id] : tree_adj[static_cast<size_t>(cur)]) {
                            if (tau[static_cast<size_t>(nb)] == 0) {
                                const int sgn = (u_raw(e_id) > 0.0) ? 1 : -1;
                                tau[static_cast<size_t>(nb)] = tau[static_cast<size_t>(cur)] * sgn;
                                stk.push_back(nb);
                            }
                        }
                    }
                }
                probe.u.resize(n_bonds);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    probe.u(b_id) =
                        u_raw(b_id) * static_cast<double>(tau[static_cast<size_t>(bd.a)] * tau[static_cast<size_t>(bd.b)]);
                }
                if (mask >= 1) {
                    hom_mults[static_cast<size_t>(mask - 1)] = probe.u;
                }
                build_full_spectrum(probe, (*solvers_holder)[0]);
                const double e_bcs = -probe.eps.cwiseAbs().sum();
                const double e0 = (probe.eps.size() > 0 && probe.eps(0) < 0.0)
                                      ? (e_bcs + 2.0 * std::abs(probe.eps(0)))
                                      : e_bcs;
                if (e0 < best_e0) {
                    best_e0 = e0;
                    u_gs = probe.u;
                }
            }
            if (n_co <= 8) {
                const int n_cfg_gs = 1 << n_co;
                for (int mask = 0; mask < n_cfg_gs; ++mask) {
                    probe.u = VectorXd::Ones(n_bonds);
                    for (int ci = 0; ci < n_co; ++ci) {
                        probe.u(cotree[static_cast<size_t>(ci)]) = ((mask >> ci) & 1) ? -1.0 : 1.0;
                    }
                    build_full_spectrum(probe, (*solvers_holder)[0]);
                    const double e_bcs = -probe.eps.cwiseAbs().sum();
                    const double e0 = (probe.eps.size() > 0 && probe.eps(0) < 0.0)
                                          ? (e_bcs + 2.0 * std::abs(probe.eps(0)))
                                          : e_bcs;
                    if (e0 < best_e0 - 1.0e-13) {
                        best_e0 = e0;
                        u_gs = probe.u;
                    }
                }
            }
        }

        // Precompute exact 1-bond-flip spectra from u_gs once (n_co solves total) for:
        //   1) Zero-eigensolve KAME vacuum probability table {prob_vac(k, ci)} in accel_mode,
        //   2) Calibrated antisymmetric 2-vison gap scale gamma_plaq(k) for exact 2-stage Metropolis.
        VectorXd eps_gs;
        std::vector<int8_t> gs_probe_w;
        std::vector<VectorXd> eps_1flip(static_cast<size_t>(n_co));
        {
            ReplicaState gs_probe;
            gs_probe.u = u_gs;
            build_full_spectrum(gs_probe, (*solvers_holder)[0]);
            eps_gs = gs_probe.eps;
            gs_probe_w = gs_probe.w_plaq;
            for (int ci = 0; ci < n_co; ++ci) {
                const int b_id = cotree[static_cast<size_t>(ci)];
                gs_probe.u(b_id) = -u_gs(b_id);
                build_full_spectrum(gs_probe, (*solvers_holder)[0]);
                eps_1flip[static_cast<size_t>(ci)] = gs_probe.eps;
                gs_probe.u(b_id) = u_gs(b_id);
            }
        }

        VectorXd lzf_gs(n_t);
        MatrixXd dlog_vac(n_t, n_co);
        MatrixXd prob_vac(n_t, n_co);
        VectorXd sum_p_vac(n_t);
        VectorXd gamma_plaq = VectorXd::Zero(n_t);
        for (int k = 0; k < n_t; ++k) {
            lzf_gs(k) = eval_log_zf(eps_gs, betas(k));
            double sp = 0.0;
            double max_dl_2p = -1e300;
            bool has_2p = false;
            for (int ci = 0; ci < n_co; ++ci) {
                const double dl = eval_log_zf(eps_1flip[static_cast<size_t>(ci)], betas(k)) - lzf_gs(k);
                dlog_vac(k, ci) = dl;
                const double pr = (dl >= 0.0) ? 1.0 : std::exp(dl);
                prob_vac(k, ci) = pr;
                sp += pr;
                if (bond_to_plaqs[static_cast<size_t>(cotree[static_cast<size_t>(ci)])].size() == 2) {
                    max_dl_2p = std::max(max_dl_2p, dl);
                    has_2p = true;
                }
            }
            sum_p_vac(k) = sp;
            if (use_hybrid_accel && bipartite && has_2p && max_dl_2p < 0.0) {
                gamma_plaq(k) = -0.75 * max_dl_2p;
            }
            // Unify vacuum BKL probabilities with 2-stage DA transition kernel p_i^DA(u_gs) = q_1 * q_2 so P_BKL == P_DA everywhere
            if (gamma_plaq(k) > 0.0) {
                double sp_da = 0.0;
                for (int ci = 0; ci < n_co; ++ci) {
                    const int b_id = cotree[static_cast<size_t>(ci)];
                    double d_surr = 0.0;
                    if (bond_to_plaqs[static_cast<size_t>(b_id)].size() == 2) {
                        const int s_e = static_cast<int>(gs_probe_w[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][0])])
                                        + static_cast<int>(gs_probe_w[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][1])]);
                        d_surr = -0.5 * gamma_plaq(k) * static_cast<double>(s_e);
                    }
                    const double dl = dlog_vac(k, ci);
                    const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                    const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                    prob_vac(k, ci) = q1 * q2;
                    sp_da += prob_vac(k, ci);
                }
                sum_p_vac(k) = sp_da;
            }
        }

        std::uniform_real_distribution<double> udist(0.0, 1.0);
        for (int k = 0; k < n_t; ++k) {
            auto& st = *reps_vec[static_cast<size_t>(k)];
            auto& gen = (*rngs_holder)[static_cast<size_t>(k)];
            st.u = u_gs;
            // Keep cold replicas where vacuum sum_p <= 3.0 in exact W_p == +1 ground state with KAME accel_mode active
            const double t_k = t_sorted(k);
            const double p_flip =
                (sum_p_vac(k) <= 3.0 || t_k <= 0.028) ? 0.0 : (0.5 * std::min(1.0, std::pow((t_k - 0.028) / 0.35, 1.3)));
            if (p_flip > 0.0) {
                for (int b_id : cotree) {
                    if (udist(gen) < p_flip) st.u(b_id) = -st.u(b_id);
                }
            }
            build_full_spectrum(st, (*solvers_holder)[static_cast<size_t>(k)]);
            st.diff_from_gs = 0;
            for (int ci = 0; ci < n_co; ++ci) {
                const int b_id = cotree[static_cast<size_t>(ci)];
                if (st.u(b_id) * u_gs(b_id) < 0.0) ++st.diff_from_gs;
            }
            st.log_zf = eval_log_zf(st.eps, betas(k));
            st.accel_mode = (use_hybrid_accel && sum_p_vac(k) <= 3.0 && st.diff_from_gs == 0);
        }

        MatrixXd bin_e = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_e2 = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_cdiag = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_sf = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_w = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_w2 = MatrixXd::Zero(n_t, n_bins);
        VectorXd bin_cnt = VectorXd::Zero(n_bins);
        std::vector<int64_t> acc_moves(static_cast<size_t>(n_t), 0);
        std::vector<int64_t> eig_counts(static_cast<size_t>(n_t), 0);
        VectorXd swap_acc = VectorXd::Zero(n_t - 1);
        VectorXd swap_att = VectorXd::Zero(n_t - 1);

        const int total_sweeps = n_therm + n_sweeps;
        const int chunk = (swap_interval > 0) ? swap_interval : total_sweeps;

        for (int sw = 0; sw < n_sweeps; ++sw) {
            const int b_idx = std::min(n_bins - 1, (sw * n_bins) / n_sweeps);
            bin_cnt(b_idx) += 1.0;
        }

        Eigen::SelfAdjointEigenSolver<MatrixXd>* solvers_ptr = solvers_holder->data();
        std::mt19937_64* rngs_ptr = rngs_holder->data();
        const int* cotree_ptr = cotree.data();
        const BondInfo* bonds_ptr = bonds_.data();
        const std::array<int, 3>* a_cols_ptr = a_cols.data();
        const std::vector<int>* b2p_ptr = bond_to_plaqs.data();
        const double* betas_ptr = betas.data();
        const double* u_gs_ptr = u_gs.data();
        const VectorXd* eps_1flip_ptr = eps_1flip.data();
        const double* lzf_gs_ptr = lzf_gs.data();
        const double* dlog_vac_ptr = dlog_vac.data();
        const double* prob_vac_ptr = prob_vac.data();
        const double* sum_p_vac_ptr = sum_p_vac.data();
        const double* gamma_ptr = gamma_plaq.data();
        int64_t* acc_ptr = acc_moves.data();
        int64_t* eig_ptr = eig_counts.data();
        double* be_ptr = bin_e.data();
        double* be2_ptr = bin_e2.data();
        double* bcd_ptr = bin_cdiag.data();
        double* bsf_ptr = bin_sf.data();
        double* bw_ptr = bin_w.data();
        double* bw2_ptr = bin_w2.data();

        auto run_replica_chunk = [&](
            size_t k_idx,
            ReplicaState& st,
            Eigen::SelfAdjointEigenSolver<MatrixXd>& solver,
            int sw_base,
            int sw_end
        ) {
                auto& gen = rngs_ptr[k_idx];
                const double beta_k = betas_ptr[k_idx];
                const double gamma_k = gamma_ptr[k_idx];
                std::uniform_real_distribution<double> uni(1e-300, 1.0);
                std::uniform_int_distribution<int> bond_dist(0, n_co - 1);
                std::uniform_int_distribution<int> hom_dist(0, 2);
                VectorXd cand_eps(n_cell);
                int64_t local_acc = 0;
                int64_t local_eigs = 0;

                // Evaluate d_log = log Z_F(u (+) cotree[ci]) - st.log_zf without mutating st
                auto eval_candidate_dlog = [&](int ci) -> double {
                    const int b_id = cotree_ptr[ci];
                    if (bipartite) {
                        const int r_a = bonds_ptr[b_id].a / 2;
                        const int r_b = bonds_ptr[b_id].b / 2;
                        const double v_old = st.M(r_a, r_b);
                        const auto& cols = a_cols_ptr[r_a];
                        std::array<std::pair<int, double>, 2> deltas{};
                        int d_cnt = 0;
                        for (int m_c = 0; m_c < 3; ++m_c) {
                            const int c_col = cols[static_cast<size_t>(m_c)];
                            if (c_col >= 0 && c_col != r_b) {
                                const double dl = -2.0 * v_old * st.M(r_a, c_col);
                                st.G(r_b, c_col) += dl;
                                st.G(c_col, r_b) += dl;
                                deltas[static_cast<size_t>(d_cnt++)] = {c_col, dl};
                            }
                        }
                        st.M(r_a, r_b) = -v_old;
                        st.u(b_id) = -st.u(b_id);
                        solver.compute(st.G, Eigen::EigenvaluesOnly);
                        ++local_eigs;
                        const auto& ev = solver.eigenvalues();
                        for (int m = 0; m < n_cell; ++m) {
                            cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                        }
                        if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, cand_eps(0)) < -0.5) {
                            cand_eps(0) = -cand_eps(0);
                        }
                        const double lzf_new = eval_log_zf(cand_eps, beta_k);
                        st.M(r_a, r_b) = v_old;
                        st.u(b_id) = -st.u(b_id);
                        for (int di = 0; di < d_cnt; ++di) {
                            const int c_col = deltas[static_cast<size_t>(di)].first;
                            const double dl = deltas[static_cast<size_t>(di)].second;
                            st.G(r_b, c_col) -= dl;
                            st.G(c_col, r_b) -= dl;
                        }
                        return lzf_new - st.log_zf;
                    } else {
                        st.u(b_id) = -st.u(b_id);
                        MatrixXd K = MatrixXd::Zero(P_, P_);
                        for (int e_i = 0; e_i < n_bonds; ++e_i) {
                            const auto& bd = bonds_ptr[e_i];
                            const double val = bd.j * st.u(e_i);
                            K(bd.a, bd.b) += val;
                            K(bd.b, bd.a) -= val;
                        }
                        for (const auto& nnn : nnn_terms_) {
                            const double val = kappa_ * st.u(nnn.e1) * st.u(nnn.e2);
                            K(nnn.i, nnn.k) += val;
                            K(nnn.k, nnn.i) -= val;
                        }
                        MatrixXd G_tmp = K.transpose() * K;
                        solver.compute(G_tmp, Eigen::EigenvaluesOnly);
                        ++local_eigs;
                        const auto& ev = solver.eigenvalues();
                        for (int m = 0; m < n_cell; ++m) {
                            cand_eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                        }
                        if (n_cell > 0 && sector_parity_sign_general_(s0_par, st.u, K, cand_eps(0)) < -0.5) {
                            cand_eps(0) = -cand_eps(0);
                        }
                        st.u(b_id) = -st.u(b_id);
                        const double lzf_new = eval_log_zf(cand_eps, beta_k);
                        return lzf_new - st.log_zf;
                    }
                };

                // Permanently apply flip chosen_ci inside accel_mode (using zero-eigensolve lookup when leaving/entering u_gs)
                auto commit_flip_accel = [&](int chosen_ci) {
                    const int b_id = cotree_ptr[chosen_ci];
                    const bool was_gs = (st.diff_from_gs == 0);
                    st.u(b_id) = -st.u(b_id);
                    st.diff_from_gs += (st.u(b_id) * u_gs_ptr[b_id] < 0.0) ? 1 : -1;
                    const bool now_gs = (st.diff_from_gs == 0);
                    for (int p_id : b2p_ptr[b_id]) {
                        const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                        st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                        st.sum_w -= 2 * static_cast<int>(old_w);
                    }
                    if (bipartite) {
                        const int r_a = bonds_ptr[b_id].a / 2;
                        const int r_b = bonds_ptr[b_id].b / 2;
                        const double v_old = st.M(r_a, r_b);
                        const auto& cols = a_cols_ptr[r_a];
                        for (int m_c = 0; m_c < 3; ++m_c) {
                            const int c_col = cols[static_cast<size_t>(m_c)];
                            if (c_col >= 0 && c_col != r_b) {
                                const double dl = -2.0 * v_old * st.M(r_a, c_col);
                                st.G(r_b, c_col) += dl;
                                st.G(c_col, r_b) += dl;
                            }
                        }
                        st.M(r_a, r_b) = -v_old;
                        if (++st.flips_since_refresh >= 64) {
                            st.G.noalias() = st.M.transpose() * st.M;
                            st.flips_since_refresh = 0;
                        }
                        if (was_gs) {
                            st.eps = eps_1flip_ptr[chosen_ci];
                            st.log_zf =
                                lzf_gs_ptr[k_idx] + dlog_vac_ptr[static_cast<size_t>(chosen_ci) * static_cast<size_t>(n_t) + k_idx];
                        } else if (now_gs) {
                            st.eps = eps_gs;
                            st.log_zf = lzf_gs_ptr[k_idx];
                        } else {
                            solver.compute(st.G, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_cell; ++m) {
                                st.eps(m) = std::sqrt(std::max(0.0, ev(m)));
                            }
                            if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, st.eps(0)) < -0.5) {
                                st.eps(0) = -st.eps(0);
                            }
                            st.log_zf = eval_log_zf(st.eps, beta_k);
                        }
                    } else {
                        MatrixXd K = MatrixXd::Zero(P_, P_);
                        for (int e_i = 0; e_i < n_bonds; ++e_i) {
                            const auto& bd = bonds_ptr[e_i];
                            const double val = bd.j * st.u(e_i);
                            K(bd.a, bd.b) += val;
                            K(bd.b, bd.a) -= val;
                        }
                        for (const auto& nnn : nnn_terms_) {
                            const double val = kappa_ * st.u(nnn.e1) * st.u(nnn.e2);
                            K(nnn.i, nnn.k) += val;
                            K(nnn.k, nnn.i) -= val;
                        }
                        st.G.noalias() = K.transpose() * K;
                        solver.compute(st.G, Eigen::EigenvaluesOnly);
                        ++local_eigs;
                        const auto& ev = solver.eigenvalues();
                        for (int m = 0; m < n_cell; ++m) {
                            st.eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                        }
                        if (n_cell > 0 && sector_parity_sign_general_(s0_par, st.u, K, st.eps(0)) < -0.5) {
                            st.eps(0) = -st.eps(0);
                        }
                        st.log_zf = eval_log_zf(st.eps, beta_k);
                    }
                };

                for (int sw = sw_base; sw < sw_end; ++sw) {
                    int trials_left = n_co;

                    // 1) KAME-style exact geometric waiting-time + ping-pong mode when sum_p <= 3.0
                    while (trials_left > 0 && st.accel_mode) {
                        if (st.rem_wait <= 0) {
                            if (st.cached_beta_idx != static_cast<int>(k_idx)) {
                                if (st.diff_from_gs == 0) {
                                    st.cur_probs.resize(n_co);
                                    for (int ci = 0; ci < n_co; ++ci) {
                                        st.cur_probs(ci) =
                                            prob_vac_ptr[static_cast<size_t>(ci) * static_cast<size_t>(n_t) + k_idx];
                                    }
                                    st.cur_sum_p = sum_p_vac_ptr[k_idx];
                                } else {
                                    st.cur_probs.resize(n_co);
                                    double sp = 0.0;
                                    for (int ci = 0; ci < n_co; ++ci) {
                                        const int b_id = cotree_ptr[ci];
                                        double d_surr = 0.0;
                                        if (gamma_k > 0.0 && b2p_ptr[b_id].size() == 2) {
                                            const int s_e = static_cast<int>(st.w_plaq[static_cast<size_t>(b2p_ptr[b_id][0])])
                                                            + static_cast<int>(st.w_plaq[static_cast<size_t>(b2p_ptr[b_id][1])]);
                                            d_surr = -0.5 * gamma_k * static_cast<double>(s_e);
                                        }
                                        const double dl = eval_candidate_dlog(ci);
                                        const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                                        const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                                        const double pr = q1 * q2;
                                        st.cur_probs(ci) = pr;
                                        sp += pr;
                                        if (sp > 3.0) break;
                                    }
                                    st.cur_sum_p = sp;
                                }
                                st.cached_beta_idx = static_cast<int>(k_idx);
                            }
                            if (st.cur_sum_p > 3.0) {
                                // Exit accel_mode back to standard Metropolis (gamma_k == 0 here!) once sum_p > 3.0
                                st.accel_mode = false;
                                st.cached_beta_idx = -1;
                                st.saved_beta_idx = -1;
                                st.saved_return_ci = -1;
                                break;
                            }
                            const double p_av = st.cur_sum_p / static_cast<double>(n_co);
                            if (p_av <= 1e-300) {
                                st.rem_wait = 0;
                                trials_left = 0;
                                break;
                            } else {
                                const double u_wait = std::generate_canonical<double, 53>(gen);
                                const double p_clamped = std::min(p_av, 1.0 - 1e-16);
                                const double raw_k = 1.0 + std::floor(std::log1p(-u_wait) / std::log1p(-p_clamped));
                                st.rem_wait = (raw_k > 1e15) ? 1000000000000000LL
                                                             : std::max<int64_t>(1LL, static_cast<int64_t>(raw_k));
                            }
                        }

                        if (st.rem_wait > trials_left) {
                            st.rem_wait -= trials_left;
                            trials_left = 0;
                        } else {
                            trials_left -= static_cast<int>(st.rem_wait);
                            st.rem_wait = 0;
                            const double target = std::generate_canonical<double, 53>(gen) * st.cur_sum_p;
                            int chosen_ci = 0;
                            for (int ci = n_co - 1; ci >= 0; --ci) {
                                if (st.cur_probs(ci) > 0.0) {
                                    chosen_ci = ci;
                                    break;
                                }
                            }
                            double cum = 0.0;
                            for (int ci = 0; ci < n_co; ++ci) {
                                const double pr = st.cur_probs(ci);
                                if (pr <= 0.0) continue;
                                cum += pr;
                                if (cum > target) {
                                    chosen_ci = ci;
                                    break;
                                }
                            }
                            commit_flip_accel(chosen_ci);
                            if (sw >= n_therm) ++local_acc;

                            // KAME m_play_back_buffer ping-pong check: if chosen_ci immediately reverses the last flip
                            if (chosen_ci == st.saved_return_ci && st.saved_beta_idx == static_cast<int>(k_idx)) {
                                st.cur_probs.swap(st.saved_probs);
                                std::swap(st.cur_sum_p, st.saved_sum_p);
                                st.cached_beta_idx = static_cast<int>(k_idx);
                            } else {
                                st.saved_probs = st.cur_probs;
                                st.saved_sum_p = st.cur_sum_p;
                                st.saved_return_ci = chosen_ci;
                                st.saved_beta_idx = static_cast<int>(k_idx);
                                st.cached_beta_idx = -1;
                            }
                        }
                    }

                    // 2) Exact Plaquette-Guided Two-Stage Delayed-Acceptance Metropolis for remaining trials
                    if (trials_left > 0) {
                        st.saved_beta_idx = -1;
                        st.saved_return_ci = -1;
                        int flips_in_rem = 0;
                        for (int step = 0; step < trials_left; ++step) {
                            const int ci = bond_dist(gen);
                            const int b_id = cotree_ptr[ci];
                            double d_surr = 0.0;
                            if (gamma_k > 0.0 && b2p_ptr[b_id].size() == 2) {
                                const int s_e = static_cast<int>(st.w_plaq[static_cast<size_t>(b2p_ptr[b_id][0])])
                                                + static_cast<int>(st.w_plaq[static_cast<size_t>(b2p_ptr[b_id][1])]);
                                d_surr = -0.5 * gamma_k * static_cast<double>(s_e);
                                if (d_surr < 0.0 && std::log(uni(gen)) >= d_surr) {
                                    continue; // Stage-1 O(1) rejection without matrix diagonalization!
                                }
                            }

                            if (bipartite) {
                                const int r_a = bonds_ptr[b_id].a / 2;
                                const int r_b = bonds_ptr[b_id].b / 2;
                                const double v_old = st.M(r_a, r_b);
                                const auto& cols = a_cols_ptr[r_a];
                                std::array<std::pair<int, double>, 2> deltas{};
                                int d_cnt = 0;
                                for (int m_c = 0; m_c < 3; ++m_c) {
                                    const int c_col = cols[static_cast<size_t>(m_c)];
                                    if (c_col >= 0 && c_col != r_b) {
                                        const double dl = -2.0 * v_old * st.M(r_a, c_col);
                                        st.G(r_b, c_col) += dl;
                                        st.G(c_col, r_b) += dl;
                                        deltas[static_cast<size_t>(d_cnt++)] = {c_col, dl};
                                    }
                                }
                                st.M(r_a, r_b) = -v_old;
                                st.u(b_id) = -st.u(b_id);

                                solver.compute(st.G, Eigen::EigenvaluesOnly);
                                ++local_eigs;
                                const auto& ev = solver.eigenvalues();
                                for (int m = 0; m < n_cell; ++m) {
                                    cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                                }
                                if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, cand_eps(0)) < -0.5) {
                                    cand_eps(0) = -cand_eps(0);
                                }
                                const double lzf_new = eval_log_zf(cand_eps, beta_k);
                                const double log_q2 = (lzf_new - st.log_zf) - d_surr;
                                if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                                    st.eps.swap(cand_eps);
                                    st.log_zf = lzf_new;
                                    st.diff_from_gs += (st.u(b_id) * u_gs_ptr[b_id] < 0.0) ? 1 : -1;
                                    for (int p_id : b2p_ptr[b_id]) {
                                        const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                                        st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                        st.sum_w -= 2 * static_cast<int>(old_w);
                                    }
                                    if (++st.flips_since_refresh >= 64) {
                                        st.G.noalias() = st.M.transpose() * st.M;
                                        st.flips_since_refresh = 0;
                                    }
                                    ++flips_in_rem;
                                    if (sw >= n_therm) ++local_acc;
                                } else {
                                    st.M(r_a, r_b) = v_old;
                                    st.u(b_id) = -st.u(b_id);
                                    for (int di = 0; di < d_cnt; ++di) {
                                        const int c_col = deltas[static_cast<size_t>(di)].first;
                                        const double dl = deltas[static_cast<size_t>(di)].second;
                                        st.G(r_b, c_col) -= dl;
                                        st.G(c_col, r_b) -= dl;
                                    }
                                }
                            } else {
                                st.u(b_id) = -st.u(b_id);
                                MatrixXd K = MatrixXd::Zero(P_, P_);
                                for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                    const auto& bd = bonds_ptr[e_i];
                                    const double val = bd.j * st.u(e_i);
                                    K(bd.a, bd.b) += val;
                                    K(bd.b, bd.a) -= val;
                                }
                                for (const auto& nnn : nnn_terms_) {
                                    const double val = kappa_ * st.u(nnn.e1) * st.u(nnn.e2);
                                    K(nnn.i, nnn.k) += val;
                                    K(nnn.k, nnn.i) -= val;
                                }
                                st.G.noalias() = K.transpose() * K;
                                solver.compute(st.G, Eigen::EigenvaluesOnly);
                                ++local_eigs;
                                const auto& ev = solver.eigenvalues();
                                for (int m = 0; m < n_cell; ++m) {
                                    cand_eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                                }
                                if (n_cell > 0 && sector_parity_sign_general_(s0_par, st.u, K, cand_eps(0)) < -0.5) {
                                    cand_eps(0) = -cand_eps(0);
                                }
                                const double lzf_new = eval_log_zf(cand_eps, beta_k);
                                const double log_q2 = (lzf_new - st.log_zf) - d_surr;
                                if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                                    st.eps.swap(cand_eps);
                                    st.log_zf = lzf_new;
                                    st.diff_from_gs += (st.u(b_id) * u_gs_ptr[b_id] < 0.0) ? 1 : -1;
                                    for (int p_id : b2p_ptr[b_id]) {
                                        const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                                        st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                        st.sum_w -= 2 * static_cast<int>(old_w);
                                    }
                                    ++flips_in_rem;
                                    if (sw >= n_therm) ++local_acc;
                                } else {
                                    st.u(b_id) = -st.u(b_id);
                                }
                            }
                        }
                        // Just like KAME doTests() line 520: if an entire full sweep accepted 0 flips, enter accel_mode!
                        if (use_hybrid_accel && trials_left == n_co && flips_in_rem == 0 && sum_p_vac_ptr[k_idx] <= 3.0) {
                            st.accel_mode = true;
                            st.cached_beta_idx = -1;
                            st.rem_wait = 0;
                        }
                    }

                    // 3) Zero-vison-barrier topological homology-twist proposal once per sweep (except ultra-frozen T -> 0)
                    if (beta_k * max_j_scale < 400.0) {
                        const VectorXd& hm = hom_mults[static_cast<size_t>(hom_dist(gen))];
                        VectorXd u_hm = st.u.cwiseProduct(hm);
                        MatrixXd m_hm, g_hm;
                        if (bipartite) {
                            m_hm = MatrixXd::Zero(n_cell, n_cell);
                            for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                const auto& bd = bonds_ptr[e_i];
                                m_hm(bd.a / 2, bd.b / 2) += bd.j * u_hm(e_i);
                            }
                            g_hm.noalias() = m_hm.transpose() * m_hm;
                            solver.compute(g_hm, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_cell; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                            }
                            if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u_hm, m_hm, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                        } else {
                            MatrixXd K = MatrixXd::Zero(P_, P_);
                            for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                const auto& bd = bonds_ptr[e_i];
                                const double val = bd.j * u_hm(e_i);
                                K(bd.a, bd.b) += val;
                                K(bd.b, bd.a) -= val;
                            }
                            for (const auto& nnn : nnn_terms_) {
                                const double val = kappa_ * u_hm(nnn.e1) * u_hm(nnn.e2);
                                K(nnn.i, nnn.k) += val;
                                K(nnn.k, nnn.i) -= val;
                            }
                            g_hm.noalias() = K.transpose() * K;
                            solver.compute(g_hm, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_cell; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                            }
                            if (n_cell > 0 && sector_parity_sign_general_(s0_par, u_hm, K, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                        }
                        const double lzf_hm = eval_log_zf(cand_eps, beta_k);
                        const double d_hm = lzf_hm - st.log_zf;
                        if (d_hm >= 0.0 || std::log(uni(gen)) < d_hm) {
                            st.u.swap(u_hm);
                            if (bipartite) st.M.swap(m_hm);
                            st.G.swap(g_hm);
                            st.eps.swap(cand_eps);
                            st.log_zf = lzf_hm;
                            st.flips_since_refresh = 0;
                            st.diff_from_gs = 0;
                            for (int ci_d = 0; ci_d < n_co; ++ci_d) {
                                const int bid_d = cotree_ptr[ci_d];
                                if (st.u(bid_d) * u_gs_ptr[bid_d] < 0.0) ++st.diff_from_gs;
                            }
                            st.cached_beta_idx = -1;
                            st.saved_beta_idx = -1;
                            st.saved_return_ci = -1;
                            st.rem_wait = 0;
                            if (st.diff_from_gs > 4) st.accel_mode = false;
                        }
                    }

                    // 4) Symmetric 2-cotree-bond pair-flip proposal once per sweep (bridges 2-vison barriers on small tori)
                    if (n_co >= 2 && beta_k * max_j_scale < 400.0) {
                        std::uniform_int_distribution<int> pair_second_dist(0, n_co - 2);
                        const int ci1 = bond_dist(gen);
                        const int ci2_raw = pair_second_dist(gen);
                        const int ci2 = (ci2_raw >= ci1) ? (ci2_raw + 1) : ci2_raw;
                        const int b1 = cotree_ptr[ci1];
                        const int b2 = cotree_ptr[ci2];
                        VectorXd u_pr = st.u;
                        u_pr(b1) = -u_pr(b1);
                        u_pr(b2) = -u_pr(b2);
                        MatrixXd m_pr, g_pr;
                        if (bipartite) {
                            m_pr = MatrixXd::Zero(n_cell, n_cell);
                            for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                const auto& bd = bonds_ptr[e_i];
                                m_pr(bd.a / 2, bd.b / 2) += bd.j * u_pr(e_i);
                            }
                            g_pr.noalias() = m_pr.transpose() * m_pr;
                            solver.compute(g_pr, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_cell; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                            }
                            if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u_pr, m_pr, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                        } else {
                            MatrixXd K = MatrixXd::Zero(P_, P_);
                            for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                const auto& bd = bonds_ptr[e_i];
                                const double val = bd.j * u_pr(e_i);
                                K(bd.a, bd.b) += val;
                                K(bd.b, bd.a) -= val;
                            }
                            for (const auto& nnn : nnn_terms_) {
                                const double val = kappa_ * u_pr(nnn.e1) * u_pr(nnn.e2);
                                K(nnn.i, nnn.k) += val;
                                K(nnn.k, nnn.i) -= val;
                            }
                            g_pr.noalias() = K.transpose() * K;
                            solver.compute(g_pr, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_cell; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(2 * m)));
                            }
                            if (n_cell > 0 && sector_parity_sign_general_(s0_par, u_pr, K, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                        }
                        const double lzf_pr = eval_log_zf(cand_eps, beta_k);
                        const double d_pr = lzf_pr - st.log_zf;
                        if (d_pr >= 0.0 || std::log(uni(gen)) < d_pr) {
                            st.u.swap(u_pr);
                            if (bipartite) st.M.swap(m_pr);
                            st.G.swap(g_pr);
                            st.eps.swap(cand_eps);
                            st.log_zf = lzf_pr;
                            st.flips_since_refresh = 0;
                            for (int bf : {b1, b2}) {
                                for (int p_id : b2p_ptr[bf]) {
                                    const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                                    st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                    st.sum_w -= 2 * static_cast<int>(old_w);
                                }
                            }
                            st.diff_from_gs = 0;
                            for (int ci_d = 0; ci_d < n_co; ++ci_d) {
                                const int bid_d = cotree_ptr[ci_d];
                                if (st.u(bid_d) * u_gs_ptr[bid_d] < 0.0) ++st.diff_from_gs;
                            }
                            st.cached_beta_idx = -1;
                            st.saved_beta_idx = -1;
                            st.saved_return_ci = -1;
                            st.rem_wait = 0;
                            if (st.diff_from_gs > 4) st.accel_mode = false;
                        }
                    }

                    if (sw >= n_therm) {
                        const int meas_i = sw - n_therm;
                        const int b_bin = std::min(n_bins - 1, (meas_i * n_bins) / n_sweeps);
                        const size_t idx_mat = static_cast<size_t>(b_bin) * static_cast<size_t>(n_t) + k_idx;
                        auto [lz_cur, ef, var_h, sf] = projected_sector_moments_signed_eps_(st.eps, beta_k);
                        (void)lz_cur;
                        const double cdiag = beta_k * beta_k * var_h;
                        const double w_mean =
                            (n_plaq > 0) ? (static_cast<double>(st.sum_w) / static_cast<double>(n_plaq)) : 0.0;
                        be_ptr[idx_mat] += ef;
                        be2_ptr[idx_mat] += ef * ef;
                        bcd_ptr[idx_mat] += cdiag;
                        bsf_ptr[idx_mat] += sf;
                        bw_ptr[idx_mat] += w_mean;
                        bw2_ptr[idx_mat] += w_mean * w_mean;
                    }
                }
                acc_ptr[k_idx] += local_acc;
                eig_ptr[k_idx] += local_eigs;
        };

        int64_t stm_commits = 0;
        if (use_stm_wavefront) {
            stm_commits = run_causal_wavefront_stm_qmc(
                n_t,
                total_sweeps,
                chunk,
                n_therm,
                bipartite ? n_cell : P_,
                seed,
                use_hybrid_accel,
                betas_ptr,
                sum_p_vac_ptr,
                reps_vec,
                swap_acc,
                swap_att,
                run_replica_chunk,
                eval_log_zf
            );
        } else {
            local_shared_ptr<ReplicaState>* reps_ptr = reps_vec.data();
            int sw_base = 0;
            int swap_step = 0;
            while (sw_base < total_sweeps) {
                const int sw_end = std::min(total_sweeps, sw_base + chunk);
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
                if (!equipoise::is_forked_child_process() && equipoise::effective_worker_threads() > 1U) {
                    dispatch_apply(static_cast<size_t>(n_t), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k_idx) {
                        run_replica_chunk(k_idx, *reps_ptr[k_idx], solvers_ptr[k_idx], sw_base, sw_end);
                    });
                } else {
                    parallel_for_std_threads(static_cast<size_t>(n_t), [&](size_t ki) {
                        run_replica_chunk(ki, *reps_ptr[ki], solvers_ptr[ki], sw_base, sw_end);
                    });
                }
#else
                parallel_for_std_threads(static_cast<size_t>(n_t), [&](size_t ki) {
                    run_replica_chunk(ki, *reps_ptr[ki], solvers_ptr[ki], sw_base, sw_end);
                });
#endif

                if (swap_interval > 0 && sw_end < total_sweeps) {
                    const int epoch = swap_step;
                    const int parity = swap_step & 1;
                    ++swap_step;
                    for (int k = parity; k + 1 < n_t; k += 2) {
                        auto& ha = reps_vec[static_cast<size_t>(k)];
                        auto& hb = reps_vec[static_cast<size_t>(k + 1)];
                        const double lzf_ab = eval_log_zf(hb->eps, betas(k));
                        const double lzf_ba = eval_log_zf(ha->eps, betas(k + 1));
                        const double d_sw = (lzf_ab + lzf_ba) - (ha->log_zf + hb->log_zf);
                        if (sw_end > n_therm) swap_att(k) += 1.0;
                        const double u_sw = deterministic_swap_uniform(seed, epoch, k);
                        if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                            std::swap(ha, hb);
                            ha->log_zf = lzf_ab;
                            hb->log_zf = lzf_ba;
                            // Invalidate temperature-dependent waiting-time & ping-pong caches on swapped replicas
                            ha->cached_beta_idx = -1;
                            ha->saved_beta_idx = -1;
                            ha->saved_return_ci = -1;
                            ha->rem_wait = 0;
                            ha->has_f32 = false;
                            ha->accel_mode = (use_hybrid_accel && sum_p_vac(k) <= 3.0 && ha->diff_from_gs <= 4);
                            hb->cached_beta_idx = -1;
                            hb->saved_beta_idx = -1;
                            hb->saved_return_ci = -1;
                            hb->rem_wait = 0;
                            hb->has_f32 = false;
                            hb->accel_mode = (use_hybrid_accel && sum_p_vac(k + 1) <= 3.0 && hb->diff_from_gs <= 4);
                            if (sw_end > n_therm) swap_acc(k) += 1.0;
                        }
                    }
                }
                sw_base = sw_end;
            }
        }

        const double inv_n = 1.0 / static_cast<double>(n_sweeps);
        const double inv_p = 1.0 / static_cast<double>(P_);
        VectorXd e_sorted(n_t), e_err_sorted(n_t), cv_sorted(n_t), cv_err_sorted(n_t);
        VectorXd s_sorted(n_t), sf_sorted(n_t), w_sorted(n_t), w_err_sorted(n_t), chi_w_sorted(n_t), acc_sorted(n_t);

        for (int k = 0; k < n_t; ++k) {
            const double tot_e = bin_e.row(k).sum();
            const double tot_e2 = bin_e2.row(k).sum();
            const double tot_cd = bin_cdiag.row(k).sum();
            const double tot_sf = bin_sf.row(k).sum();
            const double tot_w = bin_w.row(k).sum();
            const double tot_w2 = bin_w2.row(k).sum();

            const double em = tot_e * inv_n;
            const double e2m = tot_e2 * inv_n;
            const double cdm = tot_cd * inv_n;
            const double var_e = std::max(0.0, e2m - em * em);
            e_sorted(k) = em * inv_p;
            cv_sorted(k) = (betas(k) * betas(k) * var_e + cdm) * inv_p;
            sf_sorted(k) = (tot_sf * inv_n) * inv_p;

            const double wm = tot_w * inv_n;
            const double w2m = tot_w2 * inv_n;
            w_sorted(k) = wm;
            chi_w_sorted(k) = static_cast<double>(n_plaq) * std::max(0.0, w2m - wm * wm);
            acc_sorted(k) = static_cast<double>(acc_moves[static_cast<size_t>(k)])
                            / static_cast<double>(std::max<int64_t>(1LL, static_cast<int64_t>(n_sweeps) * n_co));

            // Delete-1 Jackknife error on E(T)/P, C_v(T)/P, and <W_p>(T) across n_bins
            VectorXd e_jk(n_bins), cv_jk(n_bins), w_jk(n_bins);
            for (int b = 0; b < n_bins; ++b) {
                const double rem_cnt = std::max(1.0, static_cast<double>(n_sweeps) - bin_cnt(b));
                const double ej = (tot_e - bin_e(k, b)) / rem_cnt;
                const double e2j = (tot_e2 - bin_e2(k, b)) / rem_cnt;
                const double cdj = (tot_cd - bin_cdiag(k, b)) / rem_cnt;
                const double wj = (tot_w - bin_w(k, b)) / rem_cnt;
                e_jk(b) = ej * inv_p;
                cv_jk(b) = (betas(k) * betas(k) * std::max(0.0, e2j - ej * ej) + cdj) * inv_p;
                w_jk(b) = wj;
            }
            const double jk_scale = static_cast<double>(n_bins - 1) / static_cast<double>(n_bins);
            const double e_jk_mean = e_jk.mean();
            e_err_sorted(k) = std::sqrt(std::max(0.0, jk_scale * (e_jk.array() - e_jk_mean).square().sum()));
            const double jk_mean = cv_jk.mean();
            const double jk_var = jk_scale * (cv_jk.array() - jk_mean).square().sum();
            cv_err_sorted(k) = std::sqrt(std::max(0.0, jk_var));
            const double w_jk_mean = w_jk.mean();
            w_err_sorted(k) = std::sqrt(std::max(0.0, jk_scale * (w_jk.array() - w_jk_mean).square().sum()));
        }

        // Exact 1st-moment free-energy integration: ln Z(beta) = ln(2) - int_0^beta E(b) db with cubic Hermite steps
        // (dE/d beta = -C_v / beta^2) so sparse grids or sharp low-T flux peaks do not distort S(T).
        VectorXd log_z(n_t);
        log_z(n_t - 1) = std::log(2.0) - 0.5 * betas(n_t - 1) * e_sorted(n_t - 1);
        s_sorted(n_t - 1) = log_z(n_t - 1) + betas(n_t - 1) * e_sorted(n_t - 1);
        for (int k = n_t - 2; k >= 0; --k) {
            const double b_lo = betas(k + 1);
            const double b_hi = betas(k);
            const double h = b_hi - b_lo;
            const double de_lo = -cv_sorted(k + 1) / (b_lo * b_lo);
            const double de_hi = -cv_sorted(k) / (b_hi * b_hi);
            const double step = 0.5 * h * (e_sorted(k + 1) + e_sorted(k)) + (h * h / 12.0) * (de_lo - de_hi);
            log_z(k) = log_z(k + 1) - step;
            s_sorted(k) = log_z(k) + b_hi * e_sorted(k);
        }

        VectorXd swap_rates(n_t - 1);
        for (int k = 0; k < n_t - 1; ++k) {
            swap_rates(k) = (swap_att(k) > 0.0) ? (swap_acc(k) / swap_att(k)) : 0.0;
        }

        VectorXd t_out(n_t), e_out(n_t), ee_out(n_t), cv_out(n_t), cve_out(n_t), s_out(n_t), sf_out(n_t), w_out(n_t), we_out(n_t), chi_out(n_t), acc_out(n_t);
        for (int k = 0; k < n_t; ++k) {
            const int orig_i = ord[static_cast<size_t>(k)];
            t_out(orig_i) = t_sorted(k);
            e_out(orig_i) = e_sorted(k);
            ee_out(orig_i) = e_err_sorted(k);
            cv_out(orig_i) = cv_sorted(k);
            cve_out(orig_i) = cv_err_sorted(k);
            s_out(orig_i) = s_sorted(k);
            sf_out(orig_i) = sf_sorted(k);
            w_out(orig_i) = w_sorted(k);
            we_out(orig_i) = w_err_sorted(k);
            chi_out(orig_i) = chi_w_sorted(k);
            acc_out(orig_i) = acc_sorted(k);
        }
        int64_t total_evals = 4LL + static_cast<int64_t>(n_co) + static_cast<int64_t>(n_t);
        for (int64_t ec : eig_counts) total_evals += ec;
        return {t_out, e_out, ee_out, cv_out, cve_out, s_out, sf_out, w_out, we_out, chi_out, acc_out, swap_rates, total_evals, stm_commits};
    }

    // Exact enumeration of gauge-invariant plaquette-flux Boltzmann probabilities pi_exact(W) over all 2^n_co co-tree sectors
    std::pair<Eigen::Array<int64_t, Eigen::Dynamic, 1>, VectorXd>
    exact_plaquette_flux_distribution(double temperature) const {
        if (!(temperature > 0.0)) {
            throw std::invalid_argument("temperature must be strictly positive");
        }
        const int n_cell = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        std::vector<int> parent(static_cast<size_t>(P_));
        std::iota(parent.begin(), parent.end(), 0);
        auto find_root = [&](int x) {
            while (parent[static_cast<size_t>(x)] != x) {
                parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
                x = parent[static_cast<size_t>(x)];
            }
            return x;
        };
        std::vector<int> cotree;
        for (int pass = 0; pass < 2; ++pass) {
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const bool is_z = (bonds_[static_cast<size_t>(b_id)].ch == 'z');
                if ((pass == 0 && is_z) || (pass == 1 && !is_z)) continue;
                const int ra = find_root(bonds_[static_cast<size_t>(b_id)].a);
                const int rb = find_root(bonds_[static_cast<size_t>(b_id)].b);
                if (ra != rb) {
                    parent[static_cast<size_t>(ra)] = rb;
                } else {
                    cotree.push_back(b_id);
                }
            }
        }
        const int n_co = static_cast<int>(cotree.size());
        if (n_co > 16) {
            throw std::invalid_argument("Exact 2^n_co enumeration requires n_co <= 16");
        }

        std::vector<std::array<int, 6>> plaq_bonds;
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                std::array<int, 6> cand_slots = {
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 1)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 1)],
                };
                bool ok_p = true;
                for (int sl : cand_slots) {
                    if (sl < 0) ok_p = false;
                }
                if (ok_p) plaq_bonds.push_back(cand_slots);
            }
        }
        const int n_plaq = static_cast<int>(plaq_bonds.size());
        const bool bipartite = (std::abs(kappa_) == 0.0);
        const double s0_par = parity_projection_base_sign_();
        const double beta = 1.0 / temperature;
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(bipartite ? n_cell : P_);

        const int total_cfg = 1 << n_co;
        std::vector<std::pair<int64_t, double>> raw(static_cast<size_t>(total_cfg));
        double max_lzf = -1e300;
        VectorXd u = VectorXd::Ones(n_bonds);
        VectorXd eps_cfg(n_cell);
        for (int mask = 0; mask < total_cfg; ++mask) {
            for (int ci = 0; ci < n_co; ++ci) {
                u(cotree[static_cast<size_t>(ci)]) = ((mask >> ci) & 1) ? -1.0 : 1.0;
            }
            if (bipartite) {
                MatrixXd M = MatrixXd::Zero(n_cell, n_cell);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    M(bd.a / 2, bd.b / 2) += bd.j * u(b_id);
                }
                MatrixXd G = M.transpose() * M;
                solver.compute(G, Eigen::EigenvaluesOnly);
                for (int m = 0; m < n_cell; ++m) {
                    eps_cfg(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                }
                if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u, M, eps_cfg(0)) < -0.5) {
                    eps_cfg(0) = -eps_cfg(0);
                }
            } else {
                MatrixXd K = MatrixXd::Zero(P_, P_);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    const double val = bd.j * u(b_id);
                    K(bd.a, bd.b) += val;
                    K(bd.b, bd.a) -= val;
                }
                for (const auto& nnn : nnn_terms_) {
                    const double val = kappa_ * u(nnn.e1) * u(nnn.e2);
                    K(nnn.i, nnn.k) += val;
                    K(nnn.k, nnn.i) -= val;
                }
                MatrixXd G = K.transpose() * K;
                solver.compute(G, Eigen::EigenvaluesOnly);
                for (int m = 0; m < n_cell; ++m) {
                    eps_cfg(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(2 * m)));
                }
                if (n_cell > 0 && sector_parity_sign_general_(s0_par, u, K, eps_cfg(0)) < -0.5) {
                    eps_cfg(0) = -eps_cfg(0);
                }
            }
            const double lzf = std::get<0>(projected_sector_moments_signed_eps_(eps_cfg, beta));
            int64_t w_mask = 0;
            for (int p_id = 0; p_id < n_plaq; ++p_id) {
                int sgn = 1;
                for (int b_id : plaq_bonds[static_cast<size_t>(p_id)]) {
                    if (u(b_id) < 0.0) sgn = -sgn;
                }
                if (sgn < 0) w_mask |= (1LL << p_id);
            }
            raw[static_cast<size_t>(mask)] = {w_mask, lzf};
            max_lzf = std::max(max_lzf, lzf);
        }

        std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<int64_t> uniq_masks;
        std::vector<double> uniq_weights;
        double z_sum = 0.0;
        for (const auto& [wm, lzf] : raw) {
            const double wt = std::exp(lzf - max_lzf);
            z_sum += wt;
            if (!uniq_masks.empty() && uniq_masks.back() == wm) {
                uniq_weights.back() += wt;
            } else {
                uniq_masks.push_back(wm);
                uniq_weights.push_back(wt);
            }
        }
        Eigen::Array<int64_t, Eigen::Dynamic, 1> masks_out(static_cast<Eigen::Index>(uniq_masks.size()));
        VectorXd probs_out(static_cast<Eigen::Index>(uniq_masks.size()));
        for (size_t i = 0; i < uniq_masks.size(); ++i) {
            masks_out(static_cast<Eigen::Index>(i)) = uniq_masks[i];
            probs_out(static_cast<Eigen::Index>(i)) = uniq_weights[i] / z_sum;
        }
        return {masks_out, probs_out};
    }

    // Single-temperature Markov chain trace for auditing exact detailed balance, BKL residence-time weighting,
    // and single-chain integrated autocorrelation time tau_int (mode: 0=Metropolis, 1=Hybrid, 2=Pure DA, 3=Pure BKL).
    std::tuple<
        Eigen::Array<int64_t, Eigen::Dynamic, 1>,  // sweep_plaq_masks (residence-time weighted per sweep)
        VectorXd,                                  // energy_per_spin_trace
        VectorXd,                                  // mean_flux_trace
        Eigen::Array<int64_t, Eigen::Dynamic, 1>,  // unweighted_jump_plaq_masks (weight=1 per accepted flip)
        int64_t                                    // total_eigen_evals
    >
    audit_qmc_single_chain(
        double temperature,
        int n_therm = 500,
        int n_sweeps = 5000,
        int mode = 1,
        uint64_t seed = 2026
    ) const {
        if (!(temperature > 0.0) || n_therm < 0 || n_sweeps < 1) {
            throw std::invalid_argument("Require temperature > 0, n_therm >= 0, n_sweeps >= 1");
        }
        const int n_cell = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        const double beta = 1.0 / temperature;
        const bool bipartite = (std::abs(kappa_) == 0.0);

        std::vector<int> parent(static_cast<size_t>(P_));
        std::iota(parent.begin(), parent.end(), 0);
        auto find_root = [&](int x) {
            while (parent[static_cast<size_t>(x)] != x) {
                parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
                x = parent[static_cast<size_t>(x)];
            }
            return x;
        };
        std::vector<int> tree_edges;
        std::vector<int> cotree;
        for (int pass = 0; pass < 2; ++pass) {
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const bool is_z = (bonds_[static_cast<size_t>(b_id)].ch == 'z');
                if ((pass == 0 && is_z) || (pass == 1 && !is_z)) continue;
                const int ra = find_root(bonds_[static_cast<size_t>(b_id)].a);
                const int rb = find_root(bonds_[static_cast<size_t>(b_id)].b);
                if (ra != rb) {
                    parent[static_cast<size_t>(ra)] = rb;
                    tree_edges.push_back(b_id);
                } else {
                    cotree.push_back(b_id);
                }
            }
        }
        const int n_co = static_cast<int>(cotree.size());

        std::vector<std::array<int, 3>> a_cols(static_cast<size_t>(n_cell), {-1, -1, -1});
        for (int r_a = 0; r_a < n_cell; ++r_a) {
            const int a_site = 2 * r_a;
            for (int ci = 0; ci < 3; ++ci) {
                const int b_id = bond_lookup_[static_cast<size_t>(a_site * 3 + ci)];
                if (b_id >= 0) {
                    a_cols[static_cast<size_t>(r_a)][static_cast<size_t>(ci)] = bonds_[static_cast<size_t>(b_id)].b / 2;
                }
            }
        }

        std::vector<std::array<int, 6>> plaq_bonds;
        std::vector<std::vector<int>> bond_to_plaqs(static_cast<size_t>(n_bonds));
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                std::array<int, 6> cand_slots = {
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1 + 1, r2, 0) * 3 + 1)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 0)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2 + 1, 0) * 3 + 2)],
                    bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 1)],
                };
                bool ok_p = true;
                for (int sl : cand_slots) {
                    if (sl < 0) ok_p = false;
                }
                if (ok_p) {
                    const int p_id = static_cast<int>(plaq_bonds.size());
                    plaq_bonds.push_back(cand_slots);
                    for (int sl : cand_slots) {
                        auto& vec = bond_to_plaqs[static_cast<size_t>(sl)];
                        auto it = std::find(vec.begin(), vec.end(), p_id);
                        if (it == vec.end()) vec.push_back(p_id);
                        else vec.erase(it);
                    }
                }
            }
        }
        const int n_plaq = static_cast<int>(plaq_bonds.size());
        const double s0_par = parity_projection_base_sign_();
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(bipartite ? n_cell : P_);

        auto eval_log_zf = [](const VectorXd& eps, double b_val) noexcept -> double {
            return std::get<0>(projected_sector_moments_signed_eps_(eps, b_val));
        };

        // Determine u_gs across the 4 boundary twists
        std::vector<std::vector<std::pair<int, int>>> tree_adj(static_cast<size_t>(P_));
        for (int b_id : tree_edges) {
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].a)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].b, b_id
            );
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].b)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].a, b_id
            );
        }
        auto eval_spectrum = [&](const VectorXd& u_vec, MatrixXd& M_out, MatrixXd& G_out, VectorXd& eps_out) {
            if (bipartite) {
                M_out.setZero(n_cell, n_cell);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    M_out(bd.a / 2, bd.b / 2) += bd.j * u_vec(b_id);
                }
                G_out.noalias() = M_out.transpose() * M_out;
                solver.compute(G_out, Eigen::EigenvaluesOnly);
                eps_out.resize(n_cell);
                for (int m = 0; m < n_cell; ++m) eps_out(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u_vec, M_out, eps_out(0)) < -0.5) {
                    eps_out(0) = -eps_out(0);
                }
            } else {
                MatrixXd K = MatrixXd::Zero(P_, P_);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    const double val = bd.j * u_vec(b_id);
                    K(bd.a, bd.b) += val;
                    K(bd.b, bd.a) -= val;
                }
                for (const auto& nnn : nnn_terms_) {
                    const double val = kappa_ * u_vec(nnn.e1) * u_vec(nnn.e2);
                    K(nnn.i, nnn.k) += val;
                    K(nnn.k, nnn.i) -= val;
                }
                G_out.noalias() = K.transpose() * K;
                solver.compute(G_out, Eigen::EigenvaluesOnly);
                eps_out.resize(n_cell);
                for (int m = 0; m < n_cell; ++m) eps_out(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(2 * m)));
                if (n_cell > 0 && sector_parity_sign_general_(s0_par, u_vec, K, eps_out(0)) < -0.5) {
                    eps_out(0) = -eps_out(0);
                }
            }
        };

        VectorXd u_gs = VectorXd::Ones(n_bonds);
        std::array<VectorXd, 3> hom_mults_ac;
        int hm_ac_idx = 0;
        double best_e0 = 1e300;
        MatrixXd tmpM, tmpG;
        VectorXd tmpEps;
        for (int wx : {1, -1}) {
            for (int wy : {1, -1}) {
                VectorXd u_raw = VectorXd::Ones(n_bonds);
                for (int r2 = 0; r2 < l2_; ++r2) {
                    const int bx = bond_lookup_[static_cast<size_t>(site_index(l1_ - 1, r2, 0) * 3 + 0)];
                    if (bx >= 0) u_raw(bx) = static_cast<double>(wx);
                }
                for (int r1 = 0; r1 < l1_; ++r1) {
                    const int by = bond_lookup_[static_cast<size_t>(site_index(r1, l2_ - 1, 0) * 3 + 1)];
                    if (by >= 0) u_raw(by) = static_cast<double>(wy);
                }
                std::vector<int> tau(static_cast<size_t>(P_), 0);
                tau[0] = 1;
                std::vector<int> stk{0};
                while (!stk.empty()) {
                    const int cur = stk.back();
                    stk.pop_back();
                    for (const auto& [nb, e_id] : tree_adj[static_cast<size_t>(cur)]) {
                        if (tau[static_cast<size_t>(nb)] == 0) {
                            tau[static_cast<size_t>(nb)] = tau[static_cast<size_t>(cur)] * ((u_raw(e_id) > 0.0) ? 1 : -1);
                            stk.push_back(nb);
                        }
                    }
                }
                VectorXd ug(n_bonds);
                for (int b_id = 0; b_id < n_bonds; ++b_id) {
                    const auto& bd = bonds_[static_cast<size_t>(b_id)];
                    ug(b_id) = u_raw(b_id) * static_cast<double>(tau[static_cast<size_t>(bd.a)] * tau[static_cast<size_t>(bd.b)]);
                }
                if (!(wx == 1 && wy == 1) && hm_ac_idx < 3) {
                    hom_mults_ac[static_cast<size_t>(hm_ac_idx++)] = ug;
                }
                eval_spectrum(ug, tmpM, tmpG, tmpEps);
                const double e_bcs = -tmpEps.cwiseAbs().sum();
                const double e0 = (tmpEps.size() > 0 && tmpEps(0) < 0.0) ? (e_bcs + 2.0 * std::abs(tmpEps(0))) : e_bcs;
                if (e0 < best_e0) {
                    best_e0 = e0;
                    u_gs = ug;
                }
            }
        }
        if (n_co <= 8) {
            VectorXd u_enum = VectorXd::Ones(n_bonds);
            const int n_cfg_gs = 1 << n_co;
            for (int mask = 0; mask < n_cfg_gs; ++mask) {
                for (int ci = 0; ci < n_co; ++ci) {
                    u_enum(cotree[static_cast<size_t>(ci)]) = ((mask >> ci) & 1) ? -1.0 : 1.0;
                }
                eval_spectrum(u_enum, tmpM, tmpG, tmpEps);
                const double e_bcs = -tmpEps.cwiseAbs().sum();
                const double e0 = (tmpEps.size() > 0 && tmpEps(0) < 0.0) ? (e_bcs + 2.0 * std::abs(tmpEps(0))) : e_bcs;
                if (e0 < best_e0 - 1.0e-13) {
                    best_e0 = e0;
                    u_gs = u_enum;
                }
            }
        }

        VectorXd eps_gs;
        eval_spectrum(u_gs, tmpM, tmpG, eps_gs);
        const double lzf_gs = eval_log_zf(eps_gs, beta);
        std::vector<VectorXd> eps_1flip(static_cast<size_t>(n_co));
        VectorXd dlog_vac(n_co), prob_vac(n_co);
        double sum_p_vac = 0.0;
        double max_dl_2p = -1e300;
        bool has_2p = false;
        {
            VectorXd u_p = u_gs;
            for (int ci = 0; ci < n_co; ++ci) {
                const int b_id = cotree[static_cast<size_t>(ci)];
                u_p(b_id) = -u_gs(b_id);
                eval_spectrum(u_p, tmpM, tmpG, eps_1flip[static_cast<size_t>(ci)]);
                u_p(b_id) = u_gs(b_id);
                const double dl = eval_log_zf(eps_1flip[static_cast<size_t>(ci)], beta) - lzf_gs;
                dlog_vac(ci) = dl;
                const double pr = (dl >= 0.0) ? 1.0 : std::exp(dl);
                prob_vac(ci) = pr;
                sum_p_vac += pr;
                if (bond_to_plaqs[static_cast<size_t>(b_id)].size() == 2) {
                    max_dl_2p = std::max(max_dl_2p, dl);
                    has_2p = true;
                }
            }
        }
        int64_t total_evals = 4LL + (n_co <= 8 ? (1LL << n_co) : 0LL) + 1LL + static_cast<int64_t>(n_co);

        const bool allow_bkl = (mode == 3) || (mode == 1);
        const bool allow_da = (mode == 2) || (mode == 1);
        const double gamma_k = (allow_da && bipartite && has_2p && max_dl_2p < 0.0) ? (-0.75 * max_dl_2p) : 0.0;
        if (gamma_k > 0.0) {
            sum_p_vac = 0.0;
            for (int ci = 0; ci < n_co; ++ci) {
                const int b_id = cotree[static_cast<size_t>(ci)];
                double d_surr = 0.0;
                if (bond_to_plaqs[static_cast<size_t>(b_id)].size() == 2) {
                    int s_e = 0;
                    for (int p_id : bond_to_plaqs[static_cast<size_t>(b_id)]) {
                        int sgn = 1;
                        for (int sb : plaq_bonds[static_cast<size_t>(p_id)]) {
                            if (u_gs(sb) < 0.0) sgn = -sgn;
                        }
                        s_e += sgn;
                    }
                    d_surr = -0.5 * gamma_k * static_cast<double>(s_e);
                }
                const double dl = dlog_vac(ci);
                const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                prob_vac(ci) = q1 * q2;
                sum_p_vac += prob_vac(ci);
            }
        }

        VectorXd u = u_gs;
        MatrixXd M, G;
        VectorXd eps;
        eval_spectrum(u, M, G, eps);
        ++total_evals;
        double log_zf = eval_log_zf(eps, beta);
        int diff_from_gs = 0;
        int flips_since_refresh = 0;
        std::vector<int8_t> w_plaq(static_cast<size_t>(n_plaq), 1);
        int sum_w = 0;
        for (int p_id = 0; p_id < n_plaq; ++p_id) {
            int sgn = 1;
            for (int b_id : plaq_bonds[static_cast<size_t>(p_id)]) {
                if (u(b_id) < 0.0) sgn = -sgn;
            }
            w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
            sum_w += sgn;
        }

        bool accel_mode = allow_bkl;
        bool has_cached_probs = false;
        int64_t rem_wait = 0;
        VectorXd cur_probs(n_co), saved_probs(n_co);
        double cur_sum_p = 0.0, saved_sum_p = 0.0;
        int saved_return_ci = -1;

        std::mt19937_64 gen(seed ^ 0x9E3779B97F4A7C15ULL);
        std::uniform_real_distribution<double> uni(1e-300, 1.0);
        std::uniform_int_distribution<int> bond_dist(0, n_co - 1);
        VectorXd cand_eps(n_cell);

        auto pack_w_mask = [&]() -> int64_t {
            int64_t wm = 0;
            const int lim = std::min(n_plaq, 62);
            for (int p_id = 0; p_id < lim; ++p_id) {
                if (w_plaq[static_cast<size_t>(p_id)] < 0) wm |= (1LL << p_id);
            }
            return wm;
        };

        Eigen::Array<int64_t, Eigen::Dynamic, 1> sweep_masks(n_sweeps);
        VectorXd e_trace(n_sweeps), w_trace(n_sweeps);
        std::vector<int64_t> jump_masks;
        jump_masks.reserve(static_cast<size_t>(std::min(n_sweeps * 4, 500000)));

        const int total_sweeps = n_therm + n_sweeps;
        for (int sw = 0; sw < total_sweeps; ++sw) {
            int trials_left = n_co;
            while (trials_left > 0 && accel_mode) {
                if (rem_wait <= 0) {
                    if (!has_cached_probs) {
                        if (diff_from_gs == 0) {
                            cur_probs = prob_vac;
                            cur_sum_p = sum_p_vac;
                        } else {
                            double sp = 0.0;
                            for (int ci = 0; ci < n_co; ++ci) {
                                const int b_id = cotree[static_cast<size_t>(ci)];
                                double dl = 0.0;
                                if (bipartite) {
                                    const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                                    const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                                    const double v_old = M(r_a, r_b);
                                    std::array<std::pair<int, double>, 2> deltas{};
                                    int d_cnt = 0;
                                    for (int m_c = 0; m_c < 3; ++m_c) {
                                        const int c_col = a_cols[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                                        if (c_col >= 0 && c_col != r_b) {
                                            const double dlt = -2.0 * v_old * M(r_a, c_col);
                                            G(r_b, c_col) += dlt;
                                            G(c_col, r_b) += dlt;
                                            deltas[static_cast<size_t>(d_cnt++)] = {c_col, dlt};
                                        }
                                    }
                                    M(r_a, r_b) = -v_old;
                                    u(b_id) = -u(b_id);
                                    solver.compute(G, Eigen::EigenvaluesOnly);
                                    ++total_evals;
                                    for (int m = 0; m < n_cell; ++m) {
                                        cand_eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                                    }
                                    if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u, M, cand_eps(0)) < -0.5) {
                                        cand_eps(0) = -cand_eps(0);
                                    }
                                    const double lzf_n = eval_log_zf(cand_eps, beta);
                                    M(r_a, r_b) = v_old;
                                    u(b_id) = -u(b_id);
                                    for (int di = 0; di < d_cnt; ++di) {
                                        G(r_b, deltas[static_cast<size_t>(di)].first) -= deltas[static_cast<size_t>(di)].second;
                                        G(deltas[static_cast<size_t>(di)].first, r_b) -= deltas[static_cast<size_t>(di)].second;
                                    }
                                    dl = lzf_n - log_zf;
                                } else {
                                    u(b_id) = -u(b_id);
                                    MatrixXd tmpM2, tmpG2;
                                    VectorXd tmpE2;
                                    eval_spectrum(u, tmpM2, tmpG2, tmpE2);
                                    ++total_evals;
                                    u(b_id) = -u(b_id);
                                    dl = eval_log_zf(tmpE2, beta) - log_zf;
                                }
                                double d_surr = 0.0;
                                if (gamma_k > 0.0 && bond_to_plaqs[static_cast<size_t>(b_id)].size() == 2) {
                                    const int s_e = static_cast<int>(w_plaq[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][0])])
                                                    + static_cast<int>(w_plaq[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][1])]);
                                    d_surr = -0.5 * gamma_k * static_cast<double>(s_e);
                                }
                                const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                                const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                                const double pr = q1 * q2;
                                cur_probs(ci) = pr;
                                sp += pr;
                                if (sp > 3.0) break;
                            }
                            cur_sum_p = sp;
                        }
                        has_cached_probs = true;
                    }
                    if (cur_sum_p > 3.0) {
                        accel_mode = false;
                        has_cached_probs = false;
                        saved_return_ci = -1;
                        break;
                    }
                    const double p_av = cur_sum_p / static_cast<double>(n_co);
                    if (p_av <= 1e-300) {
                        rem_wait = 0;
                        trials_left = 0;
                        break;
                    } else {
                        const double u_wait = std::generate_canonical<double, 53>(gen);
                        const double p_clamped = std::min(p_av, 1.0 - 1e-16);
                        const double raw_k = 1.0 + std::floor(std::log1p(-u_wait) / std::log1p(-p_clamped));
                        rem_wait = (raw_k > 1e15) ? 1000000000000000LL : std::max<int64_t>(1LL, static_cast<int64_t>(raw_k));
                    }
                }
                if (rem_wait > trials_left) {
                    rem_wait -= trials_left;
                    trials_left = 0;
                } else {
                    trials_left -= static_cast<int>(rem_wait);
                    rem_wait = 0;
                    const double target = std::generate_canonical<double, 53>(gen) * cur_sum_p;
                    int chosen_ci = 0;
                    for (int ci = n_co - 1; ci >= 0; --ci) {
                        if (cur_probs(ci) > 0.0) {
                            chosen_ci = ci;
                            break;
                        }
                    }
                    double cum = 0.0;
                    for (int ci = 0; ci < n_co; ++ci) {
                        const double pr = cur_probs(ci);
                        if (pr <= 0.0) continue;
                        cum += pr;
                        if (cum > target) {
                            chosen_ci = ci;
                            break;
                        }
                    }
                    const int b_id = cotree[static_cast<size_t>(chosen_ci)];
                    const bool was_gs = (diff_from_gs == 0);
                    u(b_id) = -u(b_id);
                    diff_from_gs += (u(b_id) * u_gs(b_id) < 0.0) ? 1 : -1;
                    const bool now_gs = (diff_from_gs == 0);
                    for (int p_id : bond_to_plaqs[static_cast<size_t>(b_id)]) {
                        const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                        w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                        sum_w -= 2 * static_cast<int>(old_w);
                    }
                    if (bipartite) {
                        const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                        const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                        const double v_old = M(r_a, r_b);
                        for (int m_c = 0; m_c < 3; ++m_c) {
                            const int c_col = a_cols[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                            if (c_col >= 0 && c_col != r_b) {
                                const double dlt = -2.0 * v_old * M(r_a, c_col);
                                G(r_b, c_col) += dlt;
                                G(c_col, r_b) += dlt;
                            }
                        }
                        M(r_a, r_b) = -v_old;
                        if (++flips_since_refresh >= 64) {
                            G.noalias() = M.transpose() * M;
                            flips_since_refresh = 0;
                        }
                        if (was_gs) {
                            eps = eps_1flip[static_cast<size_t>(chosen_ci)];
                            log_zf = lzf_gs + dlog_vac(chosen_ci);
                        } else if (now_gs) {
                            eps = eps_gs;
                            log_zf = lzf_gs;
                        } else {
                            solver.compute(G, Eigen::EigenvaluesOnly);
                            ++total_evals;
                            for (int m = 0; m < n_cell; ++m) eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                            if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u, M, eps(0)) < -0.5) {
                                eps(0) = -eps(0);
                            }
                            log_zf = eval_log_zf(eps, beta);
                        }
                    } else {
                        eval_spectrum(u, M, G, eps);
                        ++total_evals;
                        log_zf = eval_log_zf(eps, beta);
                    }
                    if (sw >= n_therm && jump_masks.size() < 500000) jump_masks.push_back(pack_w_mask());
                    if (chosen_ci == saved_return_ci) {
                        cur_probs.swap(saved_probs);
                        std::swap(cur_sum_p, saved_sum_p);
                        has_cached_probs = true;
                    } else {
                        saved_probs = cur_probs;
                        saved_sum_p = cur_sum_p;
                        saved_return_ci = chosen_ci;
                        has_cached_probs = false;
                    }
                }
            }

            if (trials_left > 0) {
                saved_return_ci = -1;
                int flips_in_rem = 0;
                for (int step = 0; step < trials_left; ++step) {
                    const int ci = bond_dist(gen);
                    const int b_id = cotree[static_cast<size_t>(ci)];
                    double d_surr = 0.0;
                    if (gamma_k > 0.0 && bond_to_plaqs[static_cast<size_t>(b_id)].size() == 2) {
                        const int s_e = static_cast<int>(w_plaq[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][0])])
                                        + static_cast<int>(w_plaq[static_cast<size_t>(bond_to_plaqs[static_cast<size_t>(b_id)][1])]);
                        d_surr = -0.5 * gamma_k * static_cast<double>(s_e);
                        if (d_surr < 0.0 && std::log(uni(gen)) >= d_surr) continue;
                    }
                    if (bipartite) {
                        const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                        const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                        const double v_old = M(r_a, r_b);
                        std::array<std::pair<int, double>, 2> deltas{};
                        int d_cnt = 0;
                        for (int m_c = 0; m_c < 3; ++m_c) {
                            const int c_col = a_cols[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                            if (c_col >= 0 && c_col != r_b) {
                                const double dlt = -2.0 * v_old * M(r_a, c_col);
                                G(r_b, c_col) += dlt;
                                G(c_col, r_b) += dlt;
                                deltas[static_cast<size_t>(d_cnt++)] = {c_col, dlt};
                            }
                        }
                        M(r_a, r_b) = -v_old;
                        u(b_id) = -u(b_id);
                        solver.compute(G, Eigen::EigenvaluesOnly);
                        ++total_evals;
                        for (int m = 0; m < n_cell; ++m) {
                            cand_eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                        }
                        if (n_cell > 0 && sector_parity_sign_bipartite_(s0_par, u, M, cand_eps(0)) < -0.5) {
                            cand_eps(0) = -cand_eps(0);
                        }
                        const double lzf_new = eval_log_zf(cand_eps, beta);
                        const double log_q2 = (lzf_new - log_zf) - d_surr;
                        if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                            eps.swap(cand_eps);
                            log_zf = lzf_new;
                            diff_from_gs += (u(b_id) * u_gs(b_id) < 0.0) ? 1 : -1;
                            for (int p_id : bond_to_plaqs[static_cast<size_t>(b_id)]) {
                                const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                                w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                sum_w -= 2 * static_cast<int>(old_w);
                            }
                            if (++flips_since_refresh >= 64) {
                                G.noalias() = M.transpose() * M;
                                flips_since_refresh = 0;
                            }
                            ++flips_in_rem;
                            if (sw >= n_therm && jump_masks.size() < 500000) jump_masks.push_back(pack_w_mask());
                        } else {
                            M(r_a, r_b) = v_old;
                            u(b_id) = -u(b_id);
                            for (int di = 0; di < d_cnt; ++di) {
                                G(r_b, deltas[static_cast<size_t>(di)].first) -= deltas[static_cast<size_t>(di)].second;
                                G(deltas[static_cast<size_t>(di)].first, r_b) -= deltas[static_cast<size_t>(di)].second;
                            }
                        }
                    } else {
                        u(b_id) = -u(b_id);
                        MatrixXd tmpM2, tmpG2;
                        eval_spectrum(u, tmpM2, tmpG2, cand_eps);
                        ++total_evals;
                        const double lzf_new = eval_log_zf(cand_eps, beta);
                        const double log_q2 = (lzf_new - log_zf) - d_surr;
                        if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                            eps.swap(cand_eps);
                            log_zf = lzf_new;
                            diff_from_gs += (u(b_id) * u_gs(b_id) < 0.0) ? 1 : -1;
                            for (int p_id : bond_to_plaqs[static_cast<size_t>(b_id)]) {
                                const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                                w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                sum_w -= 2 * static_cast<int>(old_w);
                            }
                            ++flips_in_rem;
                            if (sw >= n_therm && jump_masks.size() < 500000) jump_masks.push_back(pack_w_mask());
                        } else {
                            u(b_id) = -u(b_id);
                        }
                    }
                }
                if (allow_bkl && trials_left == n_co && flips_in_rem == 0) {
                    accel_mode = true;
                    has_cached_probs = false;
                    rem_wait = 0;
                }
            }

            // Symmetric homology-twist proposal once per sweep (zero vison barrier; leaves w_plaq unchanged)
            if (hm_ac_idx > 0) {
                std::uniform_int_distribution<int> hom_dist_ac(0, hm_ac_idx - 1);
                const VectorXd& hm = hom_mults_ac[static_cast<size_t>(hom_dist_ac(gen))];
                VectorXd u_cand = u.cwiseProduct(hm);
                MatrixXd m_cand, g_cand;
                VectorXd eps_cand;
                eval_spectrum(u_cand, m_cand, g_cand, eps_cand);
                ++total_evals;
                const double lzf_cand = eval_log_zf(eps_cand, beta);
                const double d_hm = lzf_cand - log_zf;
                if (d_hm >= 0.0 || std::log(uni(gen)) < d_hm) {
                    u.swap(u_cand);
                    if (bipartite) M.swap(m_cand);
                    G.swap(g_cand);
                    eps.swap(eps_cand);
                    log_zf = lzf_cand;
                    flips_since_refresh = 0;
                    diff_from_gs = 0;
                    for (int ci_d = 0; ci_d < n_co; ++ci_d) {
                        const int bid_d = cotree[static_cast<size_t>(ci_d)];
                        if (u(bid_d) * u_gs(bid_d) < 0.0) ++diff_from_gs;
                    }
                    has_cached_probs = false;
                    saved_return_ci = -1;
                    rem_wait = 0;
                    if (diff_from_gs > 4) accel_mode = false;
                }
            }

            // Symmetric 2-cotree-bond pair-flip proposal once per sweep (bridges 2-vison barriers on small tori)
            if (n_co >= 2) {
                std::uniform_int_distribution<int> pair_second_dist(0, n_co - 2);
                const int ci1 = bond_dist(gen);
                const int ci2_raw = pair_second_dist(gen);
                const int ci2 = (ci2_raw >= ci1) ? (ci2_raw + 1) : ci2_raw;
                const int b1 = cotree[static_cast<size_t>(ci1)];
                const int b2 = cotree[static_cast<size_t>(ci2)];
                VectorXd u_cand = u;
                u_cand(b1) = -u_cand(b1);
                u_cand(b2) = -u_cand(b2);
                MatrixXd m_cand, g_cand;
                VectorXd eps_cand;
                eval_spectrum(u_cand, m_cand, g_cand, eps_cand);
                ++total_evals;
                const double lzf_cand = eval_log_zf(eps_cand, beta);
                const double d_pr = lzf_cand - log_zf;
                if (d_pr >= 0.0 || std::log(uni(gen)) < d_pr) {
                    u.swap(u_cand);
                    if (bipartite) M.swap(m_cand);
                    G.swap(g_cand);
                    eps.swap(eps_cand);
                    log_zf = lzf_cand;
                    flips_since_refresh = 0;
                    for (int bf : {b1, b2}) {
                        for (int p_id : bond_to_plaqs[static_cast<size_t>(bf)]) {
                            const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                            w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                            sum_w -= 2 * static_cast<int>(old_w);
                        }
                    }
                    diff_from_gs = 0;
                    for (int ci_d = 0; ci_d < n_co; ++ci_d) {
                        const int bid_d = cotree[static_cast<size_t>(ci_d)];
                        if (u(bid_d) * u_gs(bid_d) < 0.0) ++diff_from_gs;
                    }
                    has_cached_probs = false;
                    saved_return_ci = -1;
                    rem_wait = 0;
                    if (diff_from_gs > 4) accel_mode = false;
                }
            }

            if (sw >= n_therm) {
                const int mi = sw - n_therm;
                sweep_masks(mi) = pack_w_mask();
                auto [lz_m, ef, var_h, sf] = projected_sector_moments_signed_eps_(eps, beta);
                (void)lz_m;
                (void)var_h;
                (void)sf;
                e_trace(mi) = ef / static_cast<double>(P_);
                w_trace(mi) = static_cast<double>(sum_w) / static_cast<double>(std::max(1, n_plaq));
            }
        }

        Eigen::Array<int64_t, Eigen::Dynamic, 1> jumps_out(static_cast<Eigen::Index>(jump_masks.size()));
        for (size_t i = 0; i < jump_masks.size(); ++i) jumps_out(static_cast<Eigen::Index>(i)) = jump_masks[i];
        return {sweep_masks, e_trace, w_trace, jumps_out, total_evals};
    }

private:
    struct BondInfo {
        int a;
        int b;
        char ch;
        double j;
    };
    struct NnnInfo {
        int i;
        int k;
        int e1;
        int e2;
    };

    double parity_projection_base_sign_() const {
        const int n_cell = P_ / 2;
        auto ch_slot = [](char ch) noexcept -> int { return (ch == 'x') ? 0 : ((ch == 'y') ? 1 : 2); };
        std::vector<int> perm;
        perm.reserve(static_cast<size_t>(4 * P_));
        for (const auto& bd : bonds_) {
            perm.push_back(4 * bd.a + ch_slot(bd.ch));
            perm.push_back(4 * bd.b + ch_slot(bd.ch));
        }
        for (int r = 0; r < n_cell; ++r) {
            perm.push_back(4 * (2 * r) + 3);
        }
        for (int r = 0; r < n_cell; ++r) {
            perm.push_back(4 * (2 * r + 1) + 3);
        }
        int64_t inv = 0;
        const size_t np = perm.size();
        for (size_t i = 0; i < np; ++i) {
            const int pi = perm[i];
            for (size_t j = i + 1; j < np; ++j) {
                if (pi > perm[j]) ++inv;
            }
        }
        const int64_t pair_interleave = (static_cast<int64_t>(n_cell) * static_cast<int64_t>(n_cell - 1)) / 2;
        return ((inv + static_cast<int64_t>(n_cell) + pair_interleave) & 1LL) ? -1.0 : 1.0;
    }

    static double prod_u_sign_(const VectorXd& u_vec) noexcept {
        int neg = 0;
        for (Eigen::Index i = 0; i < u_vec.size(); ++i) {
            if (u_vec(i) < 0.0) ++neg;
        }
        return (neg & 1) ? -1.0 : 1.0;
    }

    static int det_sign_real_(MatrixXd a) {
        const Eigen::Index n = a.rows();
        if (n == 0 || a.cols() != n) return 0;
        const double scale = a.cwiseAbs().maxCoeff();
        if (scale <= 1.0e-300) return 0;
        int sgn = 1;
        for (Eigen::Index k = 0; k < n; ++k) {
            Eigen::Index kp = k;
            double max_v = std::abs(a(k, k));
            for (Eigen::Index r = k + 1; r < n; ++r) {
                const double v = std::abs(a(r, k));
                if (v > max_v) {
                    max_v = v;
                    kp = r;
                }
            }
            if (max_v <= 1.0e-12 * scale) return 0;
            if (kp != k) {
                a.row(k).swap(a.row(kp));
                sgn = -sgn;
            }
            const double piv = a(k, k);
            if (piv < 0.0) sgn = -sgn;
            if (k + 1 < n) {
                a.col(k).tail(n - k - 1) /= piv;
                a.bottomRightCorner(n - k - 1, n - k - 1).noalias() -=
                    a.col(k).tail(n - k - 1) * a.row(k).tail(n - k - 1);
            }
        }
        return sgn;
    }

    static int pfaffian_sign_real_(MatrixXd a) {
        const Eigen::Index n = a.rows();
        if ((n & 1) != 0 || a.cols() != n) return 0;
        const double scale = (a.size() > 0) ? a.cwiseAbs().maxCoeff() : 0.0;
        if (scale <= 1.0e-300) return 0;
        int sgn = 1;
        for (Eigen::Index k = 0; k + 1 < n; k += 2) {
            Eigen::Index kp = k + 1;
            double max_v = std::abs(a(k + 1, k));
            for (Eigen::Index r = k + 2; r < n; ++r) {
                const double v = std::abs(a(r, k));
                if (v > max_v) {
                    max_v = v;
                    kp = r;
                }
            }
            if (kp != k + 1) {
                a.row(k + 1).swap(a.row(kp));
                a.col(k + 1).swap(a.col(kp));
                sgn = -sgn;
            }
            const double piv = a(k, k + 1);
            if (std::abs(piv) <= 1.0e-13 * scale) return 0;
            if (piv < 0.0) sgn = -sgn;
            if (k + 2 < n) {
                const Eigen::Index rem = n - k - 2;
                Eigen::VectorXd tau = a.row(k).tail(rem).transpose() / piv;
                Eigen::VectorXd col_k1 = a.col(k + 1).tail(rem);
                a.bottomRightCorner(rem, rem).noalias() += tau * col_k1.transpose() - col_k1 * tau.transpose();
            }
        }
        return sgn;
    }

    double sector_parity_sign_bipartite_(
        double s0_par,
        const VectorXd& u_vec,
        const MatrixXd& m_mat,
        double ep_min
    ) const {
        if (ep_min <= 1.0e-12) return 0.0;
        const int ds = det_sign_real_(m_mat);
        if (ds == 0) return 0.0;
        return s0_par * prod_u_sign_(u_vec) * static_cast<double>(ds);
    }

    double sector_parity_sign_general_(
        double s0_par,
        const VectorXd& u_vec,
        const MatrixXd& k_mat,
        double ep_min
    ) const {
        if (ep_min <= 1.0e-12) return 0.0;
        const int ps = pfaffian_sign_real_(k_mat);
        if (ps == 0) return 0.0;
        return s0_par * prod_u_sign_(u_vec) * static_cast<double>(ps);
    }

    static std::tuple<double, double, double, double> projected_sector_moments_signed_eps_(
        const VectorXd& signed_eps,
        double beta
    ) noexcept {
        const Eigen::Index n_m = signed_eps.size();
        if (n_m == 0) return {0.0, 0.0, 0.0, 0.0};
        const bool want_odd = (signed_eps(0) < 0.0);
        const double ep0 = std::abs(signed_eps(0));
        const double w0 = 2.0 * ep0;
        double e_bcs = -ep0;
        for (Eigen::Index m = 1; m < n_m; ++m) {
            e_bcs -= std::abs(signed_eps(m));
        }

        double e0 = 1.0, e1 = 0.0, e2 = 0.0;
        double o0 = 1.0, o1 = 0.0, o2 = 0.0;
        double log_scale = 0.0;
        const double scale_down = std::ldexp(1.0, -256);
        const double log_up = 256.0 * std::log(2.0);

        for (Eigen::Index m = 1; m < n_m; ++m) {
            const double ep_m = std::max(ep0, std::abs(signed_eps(m)));
            const double wm = 2.0 * ep_m;
            const double sig = wm + w0;
            const double dlt = std::max(0.0, wm - w0);
            const double b_sig = beta * sig;
            const double b_dlt = beta * dlt;
            const double zm = (b_sig > 709.0) ? 0.0 : std::exp(-b_sig);
            const double ym = (b_dlt > 709.0) ? 0.0 : std::exp(-b_dlt);

            double ne0 = e0 + zm * o0;
            double ne1 = e1 + zm * (o1 + sig * o0);
            double ne2 = e2 + zm * (o2 + 2.0 * sig * o1 + sig * sig * o0);

            double no0 = o0 + ym * e0;
            double no1 = o1 + ym * (e1 + dlt * e0);
            double no2 = o2 + ym * (e2 + 2.0 * dlt * e1 + dlt * dlt * e0);

            if (ne0 > 1.0e100 || no0 > 1.0e100) {
                ne0 *= scale_down;
                ne1 *= scale_down;
                ne2 *= scale_down;
                no0 *= scale_down;
                no1 *= scale_down;
                no2 *= scale_down;
                log_scale += log_up;
            }
            e0 = ne0;
            e1 = ne1;
            e2 = ne2;
            o0 = no0;
            o1 = no1;
            o2 = no2;
        }

        double log_z = 0.0, e_mean = 0.0, var_h = 0.0;
        if (want_odd) {
            log_z = -beta * (e_bcs + w0) + log_scale + std::log(std::max(o0, 1.0e-300));
            const double dh_mean = o1 / o0;
            e_mean = (e_bcs + w0) + dh_mean;
            var_h = std::max(0.0, (o2 / o0) - dh_mean * dh_mean);
        } else {
            log_z = -beta * e_bcs + log_scale + std::log(std::max(e0, 1.0e-300));
            const double dh_mean = e1 / e0;
            e_mean = e_bcs + dh_mean;
            var_h = std::max(0.0, (e2 / e0) - dh_mean * dh_mean);
        }
        const double sf = std::max(0.0, log_z + beta * e_mean);
        return {log_z, e_mean, var_h, sf};
    }

    static std::vector<double> bessel_j_table(double z, int max_m) {
        std::vector<double> j(static_cast<size_t>(max_m + 1), 0.0);
        if (z < 1e-15) {
            j[0] = 1.0;
            return j;
        }
        const int top = max_m + std::max(48, static_cast<int>(0.5 * z) + 32);
        std::vector<double> buf(static_cast<size_t>(top + 2), 0.0);
        buf[static_cast<size_t>(top)] = 1.0;
        for (int k = top; k >= 1; --k) {
            buf[static_cast<size_t>(k - 1)] =
                (2.0 * static_cast<double>(k) / z) * buf[static_cast<size_t>(k)] - buf[static_cast<size_t>(k + 1)];
            if (std::abs(buf[static_cast<size_t>(k - 1)]) > 1e150) {
                for (int m = k - 1; m <= top; ++m) buf[static_cast<size_t>(m)] *= 1e-150;
            }
        }
        double norm = buf[0];
        for (int k = 2; k <= top; k += 2) {
            norm += 2.0 * buf[static_cast<size_t>(k)];
        }
        for (int m = 0; m <= max_m; ++m) {
            j[static_cast<size_t>(m)] = buf[static_cast<size_t>(m)] / norm;
        }
        return j;
    }

    static void orthonormalize_columns(MatrixXd& mat) {
        const Eigen::Index cols = mat.cols();
        for (Eigen::Index c = 0; c < cols; ++c) {
            for (Eigen::Index prev = 0; prev < c; ++prev) {
                mat.col(c) -= mat.col(prev).dot(mat.col(c)) * mat.col(prev);
            }
            double nrm = mat.col(c).norm();
            if (nrm > 1e-14) mat.col(c) /= nrm;
        }
    }

    void build_topology(bool periodic_r2, int vacancy_r1) {
        bonds_.clear();
        nnn_terms_.clear();
        bond_lookup_.assign(static_cast<size_t>(P_ * 3), -1);
        std::vector<std::array<int, 3>> adj(static_cast<size_t>(P_), {-1, -1, -1});
        auto ch_idx = [](char ch) noexcept -> int { return (ch == 'x') ? 0 : ((ch == 'y') ? 1 : 2); };

        const int vac_site = (vacancy_r1 >= 0) ? site_index(vacancy_r1, 0, 1) : -1;
        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                const int a = site_index(r1, r2, 0);
                std::array<std::tuple<char, int, double>, 3> cands{{
                    {'x', site_index(r1 + 1, r2, 1), jx_},
                    {'y', site_index(r1, r2 + 1, 1), jy_},
                    {'z', site_index(r1, r2, 1), jz_},
                }};
                for (const auto& [ch, b, jv] : cands) {
                    if (!periodic_r2 && ch == 'y' && r2 + 1 >= l2_) continue;
                    if (vac_site >= 0 && (a == vac_site || b == vac_site)) continue;
                    const int b_id = static_cast<int>(bonds_.size());
                    bonds_.push_back({a, b, ch, jv});
                    const int ci = ch_idx(ch);
                    adj[static_cast<size_t>(a)][static_cast<size_t>(ci)] = b;
                    adj[static_cast<size_t>(b)][static_cast<size_t>(ci)] = a;
                    bond_lookup_[static_cast<size_t>(a * 3 + ci)] = b_id;
                    bond_lookup_[static_cast<size_t>(b * 3 + ci)] = b_id;
                }
            }
        }

        for (int j = 0; j < P_; ++j) {
            constexpr std::array<std::pair<int, int>, 3> pairs{{{0, 1}, {1, 2}, {2, 0}}};
            for (const auto& [al, be] : pairs) {
                const int i = adj[static_cast<size_t>(j)][static_cast<size_t>(al)];
                const int k = adj[static_cast<size_t>(j)][static_cast<size_t>(be)];
                if (i >= 0 && k >= 0) {
                    const int e1 = bond_lookup_[static_cast<size_t>(j * 3 + al)];
                    const int e2 = bond_lookup_[static_cast<size_t>(j * 3 + be)];
                    nnn_terms_.push_back({i, k, e1, e2});
                }
            }
        }
    }

    int dual_edge_bond_index(std::pair<int, int> pa, std::pair<int, int> pb) const {
        const int r1 = ((pa.first % l1_) + l1_) % l1_;
        const int r2 = ((pa.second % l2_) + l2_) % l2_;
        const int q1 = ((pb.first % l1_) + l1_) % l1_;
        const int q2 = ((pb.second % l2_) + l2_) % l2_;
        const int d1 = (q1 - r1 + l1_) % l1_;
        const int d2 = (q2 - r2 + l2_) % l2_;
        if (d1 == 0 && d2 == l2_ - 1) return bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 0)];
        if (d1 == 0 && d2 == 1) return bond_lookup_[static_cast<size_t>(site_index(q1, q2, 0) * 3 + 0)];
        if (d1 == l1_ - 1 && d2 == 0) return bond_lookup_[static_cast<size_t>(site_index(r1, r2, 0) * 3 + 1)];
        if (d1 == 1 && d2 == 0) return bond_lookup_[static_cast<size_t>(site_index(q1, q2, 0) * 3 + 1)];
        throw std::invalid_argument("Non-adjacent plaquettes in dual_edge_bond_index");
    }

    std::vector<std::pair<int, int>> shortest_dual_path(
        std::pair<int, int> p_start,
        std::pair<int, int> p_end
    ) const {
        int r1 = ((p_start.first % l1_) + l1_) % l1_;
        int r2 = ((p_start.second % l2_) + l2_) % l2_;
        const int q1 = ((p_end.first % l1_) + l1_) % l1_;
        const int q2 = ((p_end.second % l2_) + l2_) % l2_;
        std::vector<std::pair<int, int>> path{{r1, r2}};
        while (r1 != q1) {
            int step = (((q1 - r1 + l1_) % l1_) < ((r1 - q1 + l1_) % l1_)) ? 1 : -1;
            r1 = (r1 + step + l1_) % l1_;
            path.emplace_back(r1, r2);
        }
        while (r2 != q2) {
            int step = (((q2 - r2 + l2_) % l2_) < ((r2 - q2 + l2_) % l2_)) ? 1 : -1;
            r2 = (r2 + step + l2_) % l2_;
            path.emplace_back(r1, r2);
        }
        return path;
    }

    SparseMat build_sparse_k(const Eigen::Ref<const VectorXd>& u_vec, double kap) const {
        using Triplet = Eigen::Triplet<double>;
        std::vector<Triplet> trips;
        trips.reserve(bonds_.size() * 2 + nnn_terms_.size() * 2);
        for (size_t idx = 0; idx < bonds_.size(); ++idx) {
            const auto& bd = bonds_[idx];
            const double val = bd.j * u_vec(static_cast<Eigen::Index>(idx));
            trips.emplace_back(bd.a, bd.b, val);
            trips.emplace_back(bd.b, bd.a, -val);
        }
        if (kap != 0.0) {
            for (const auto& nnn : nnn_terms_) {
                const double val = kap * u_vec(nnn.e1) * u_vec(nnn.e2);
                trips.emplace_back(nnn.i, nnn.k, val);
                trips.emplace_back(nnn.k, nnn.i, -val);
            }
        }
        SparseMat K(P_, P_);
        K.setFromTriplets(trips.begin(), trips.end());
        return K;
    }

    VectorXd solve_site_gauge(const VectorXd& u_ref, const VectorXd& u_end) const {
        VectorXd tau = VectorXd::Zero(P_);
        tau(0) = 1.0;
        std::vector<int> stack{0};
        std::vector<std::vector<std::pair<int, double>>> nbrs(static_cast<size_t>(P_));
        for (size_t idx = 0; idx < bonds_.size(); ++idx) {
            const double r = (u_ref(static_cast<Eigen::Index>(idx)) * u_end(static_cast<Eigen::Index>(idx)) > 0.0)
                                 ? 1.0
                                 : -1.0;
            nbrs[static_cast<size_t>(bonds_[idx].a)].emplace_back(bonds_[idx].b, r);
            nbrs[static_cast<size_t>(bonds_[idx].b)].emplace_back(bonds_[idx].a, r);
        }
        while (!stack.empty()) {
            const int q = stack.back();
            stack.pop_back();
            for (const auto& [nb, r] : nbrs[static_cast<size_t>(q)]) {
                if (tau(nb) == 0.0) {
                    tau(nb) = tau(q) * r;
                    stack.push_back(nb);
                } else if (tau(nb) != tau(q) * r) {
                    throw std::runtime_error("Non-trivial homology winding in vortex exchange loop");
                }
            }
        }
        return tau;
    }

    int l1_;
    int l2_;
    int P_;
    double jx_;
    double jy_;
    double jz_;
    double kappa_;
    std::vector<BondInfo> bonds_;
    std::vector<NnnInfo> nnn_terms_;
    std::vector<int> bond_lookup_;
};

// ============================================================================
// 3. KitaevHyperhoneycomb3DCpp: 3D (10,3)b Hyperhoneycomb Sign-Problem-Free QMC
//    - Translation-symmetric local 4-decagon z-bond loop updates + 1D xy-chain holonomies
//    - O(1) 4-entry symmetric G = M^T M bipartite rank updates + O(1) decagon flux tracking
//    - Optimal flux-free twist initialization + Apple GCD multi-core Parallel Tempering
//    - 10-bin delete-1 Jackknife statistical error bars & 3D flux-loop susceptibility chi_W(T)
// ============================================================================
class KitaevHyperhoneycomb3DCpp : public KamePooledObject {
public:
    using VectorXd = Eigen::VectorXd;
    using MatrixXd = Eigen::MatrixXd;

    KitaevHyperhoneycomb3DCpp(
        int l1 = 4,
        int l2 = 4,
        int l3 = 4,
        double jx = 1.0,
        double jy = 1.0,
        double jz = 1.0
    )
        : l1_(l1),
          l2_(l2),
          l3_(l3),
          n_uc_(l1 * l2 * l3),
          P_(4 * l1 * l2 * l3),
          jx_(jx),
          jy_(jy),
          jz_(jz) {
        if (l1_ < 2 || l2_ < 2 || l3_ < 1 || P_ > 2048) {
            throw std::invalid_argument("Require l1, l2 >= 2, l3 >= 1 and P = 4*l1*l2*l3 <= 2,048");
        }
        build_lattice();
    }

    int l1() const noexcept { return l1_; }
    int l2() const noexcept { return l2_; }
    int l3() const noexcept { return l3_; }
    int total_spins() const noexcept { return P_; }

    int site_index(int n1, int n2, int n3, int sub) const noexcept {
        const int x1 = ((n1 % l1_) + l1_) % l1_;
        const int x2 = ((n2 % l2_) + l2_) % l2_;
        const int x3 = ((n3 % l3_) + l3_) % l3_;
        return 4 * ((x1 * l2_ + x2) * l3_ + x3) + sub;
    }

    std::tuple<
        VectorXd,  // temperatures
        VectorXd,  // energy_per_spin
        VectorXd,  // energy_err (10-bin Jackknife)
        VectorXd,  // specific_heat_per_spin
        VectorXd,  // specific_heat_err (10-bin Jackknife)
        VectorXd,  // entropy_per_spin
        VectorXd,  // itinerant_entropy_per_spin
        VectorXd,  // mean_flux_10 (<W_10>)
        VectorXd,  // mean_flux_err (10-bin Jackknife)
        VectorXd,  // flux_susceptibility (chi_W)
        VectorXd,  // acceptance_rate
        VectorXd,  // swap_acceptance_rate
        int64_t,   // total_eigen_evals
        int64_t    // stm_commits
    >
    thermodynamics_qmc_parallel(
        const Eigen::Ref<const VectorXd>& temps_in,
        int n_therm = 200,
        int n_sweeps = 800,
        int swap_interval = 2,
        int n_bins = 10,
        uint64_t seed = 2026,
        bool use_hybrid_accel = true,
        bool use_stm_wavefront = true
    ) const {
        const int n_req = static_cast<int>(temps_in.size());
        if (n_req < 2) {
            throw std::invalid_argument("temperatures must contain at least 2 positive values");
        }
        for (int k = 0; k < n_req; ++k) {
            if (!(temps_in(k) > 0.0)) {
                throw std::invalid_argument("all temperatures must be strictly positive");
            }
        }
        const double max_j_sc = std::max({1.0e-6, std::abs(jx_), std::abs(jy_), std::abs(jz_)});
        std::vector<double> knots;
        knots.reserve(static_cast<size_t>(n_req) + 1);
        for (int k = 0; k < n_req; ++k) knots.push_back(temps_in(k));
        const double t_max_req = *std::max_element(knots.begin(), knots.end());
        knots.push_back(std::max(t_max_req, 10.0 * max_j_sc));
        std::sort(knots.begin(), knots.end());
        std::vector<double> uniq;
        for (double v : knots) {
            if (uniq.empty() || std::abs(v - uniq.back()) > 1e-12 * std::max(1.0, std::abs(v))) {
                uniq.push_back(v);
            }
        }
        std::vector<double> ladder;
        ladder.push_back(uniq[0]);
        constexpr double kMaxRatio = 1.25;
        const double log_max_r = std::log(kMaxRatio);
        for (size_t i = 0; i + 1 < uniq.size(); ++i) {
            const double lo = uniq[i];
            const double hi = uniq[i + 1];
            const int n_seg = std::max(1, static_cast<int>(std::ceil(std::log(hi / lo) / log_max_r)));
            for (int s = 1; s <= n_seg; ++s) {
                ladder.push_back(lo * std::pow(hi / lo, static_cast<double>(s) / static_cast<double>(n_seg)));
            }
        }
        if (static_cast<int>(ladder.size()) == n_req) {
            return thermodynamics_qmc_parallel_core_(
                temps_in, n_therm, n_sweeps, swap_interval, n_bins, seed, use_hybrid_accel, use_stm_wavefront
            );
        }
        VectorXd t_all(static_cast<Eigen::Index>(ladder.size()));
        for (size_t i = 0; i < ladder.size(); ++i) t_all(static_cast<Eigen::Index>(i)) = ladder[i];
        auto full = thermodynamics_qmc_parallel_core_(
            t_all, n_therm, n_sweeps, swap_interval, n_bins, seed, use_hybrid_accel, use_stm_wavefront
        );
        std::vector<int> pick(static_cast<size_t>(n_req), 0);
        for (int i = 0; i < n_req; ++i) {
            const double tgt = temps_in(i);
            int best_j = 0;
            double best_d = std::abs(ladder[0] - tgt);
            for (size_t j = 1; j < ladder.size(); ++j) {
                const double d = std::abs(ladder[j] - tgt);
                if (d < best_d) {
                    best_d = d;
                    best_j = static_cast<int>(j);
                }
            }
            pick[static_cast<size_t>(i)] = best_j;
        }
        auto gather = [&](const VectorXd& src) -> VectorXd {
            VectorXd dst(n_req);
            for (int i = 0; i < n_req; ++i) dst(i) = src(pick[static_cast<size_t>(i)]);
            return dst;
        };
        const VectorXd& sw_full = std::get<11>(full);
        std::vector<int> ord_req(static_cast<size_t>(n_req));
        std::iota(ord_req.begin(), ord_req.end(), 0);
        std::sort(ord_req.begin(), ord_req.end(), [&](int a, int b) { return temps_in(a) < temps_in(b); });
        VectorXd sw_req(n_req - 1);
        for (int k = 0; k < n_req - 1; ++k) {
            const int j0 = pick[static_cast<size_t>(ord_req[static_cast<size_t>(k)])];
            const int j1 = pick[static_cast<size_t>(ord_req[static_cast<size_t>(k + 1)])];
            if (j1 <= j0) {
                sw_req(k) = (j0 < sw_full.size()) ? sw_full(j0) : 1.0;
            } else {
                double mn = sw_full(j0);
                for (int j = j0 + 1; j < j1 && j < sw_full.size(); ++j) mn = std::min(mn, sw_full(j));
                sw_req(k) = mn;
            }
        }
        return {
            temps_in,
            gather(std::get<1>(full)),
            gather(std::get<2>(full)),
            gather(std::get<3>(full)),
            gather(std::get<4>(full)),
            gather(std::get<5>(full)),
            gather(std::get<6>(full)),
            gather(std::get<7>(full)),
            gather(std::get<8>(full)),
            gather(std::get<9>(full)),
            gather(std::get<10>(full)),
            sw_req,
            std::get<12>(full),
            std::get<13>(full),
        };
    }

    std::tuple<
        VectorXd,  // temperatures
        VectorXd,  // energy_per_spin
        VectorXd,  // energy_err (10-bin Jackknife)
        VectorXd,  // specific_heat_per_spin
        VectorXd,  // specific_heat_err (10-bin Jackknife)
        VectorXd,  // entropy_per_spin
        VectorXd,  // itinerant_entropy_per_spin
        VectorXd,  // mean_flux_10 (<W_10>)
        VectorXd,  // mean_flux_err (10-bin Jackknife)
        VectorXd,  // flux_susceptibility (chi_W)
        VectorXd,  // acceptance_rate
        VectorXd,  // swap_acceptance_rate
        int64_t,   // total_eigen_evals
        int64_t    // stm_commits
    >
    thermodynamics_qmc_parallel_core_(
        const Eigen::Ref<const VectorXd>& temps_in,
        int n_therm = 200,
        int n_sweeps = 800,
        int swap_interval = 2,
        int n_bins = 10,
        uint64_t seed = 2026,
        bool use_hybrid_accel = true,
        bool use_stm_wavefront = true
    ) const {
        const int n_t = static_cast<int>(temps_in.size());
        if (n_t < 2) {
            throw std::invalid_argument("temperatures must contain at least 2 positive values");
        }
        for (int k = 0; k < n_t; ++k) {
            if (!(temps_in(k) > 0.0)) {
                throw std::invalid_argument("all temperatures must be strictly positive");
            }
        }
        if (n_therm < 0 || n_sweeps < n_bins || n_bins < 2) {
            throw std::invalid_argument("Require n_therm >= 0, n_bins >= 2, and n_sweeps >= n_bins");
        }

        std::vector<int> ord(static_cast<size_t>(n_t));
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return temps_in(a) < temps_in(b); });

        VectorXd t_sorted(n_t);
        VectorXd betas(n_t);
        for (int k = 0; k < n_t; ++k) {
            t_sorted(k) = temps_in(ord[static_cast<size_t>(k)]);
            betas(k) = 1.0 / t_sorted(k);
        }

        const int n_half = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        const int n_flip = static_cast<int>(flippable_bonds_.size());
        const int n_plaq = 4 * n_uc_;

        // Find the lowest-energy physical flux-free boundary twist u_gs and 7 gauge-fixed homology multipliers
        const double max_j_scale = std::max({1.0e-6, std::abs(jx_), std::abs(jy_), std::abs(jz_)});
        const double s0_par = parity_projection_base_sign_();
        const auto gs_and_hom = best_flux_free_twist_and_homology_mults_();
        const VectorXd& u_gs = gs_and_hom.first;
        const std::array<VectorXd, 7>& hom_mults = gs_and_hom.second;
        const VectorXd* hom_mults_ptr = hom_mults.data();
        const std::array<int, 10>* plaq_ptr = plaq_bonds_.data();

        auto eval_log_zf = [](const VectorXd& eps, double beta) noexcept -> double {
            return std::get<0>(projected_sector_moments_signed_eps_(eps, beta));
        };

        struct ReplicaState : public QmcStmStateBase {
            VectorXd u;
            MatrixXd M;
            MatrixXd G;
            VectorXd eps;
            std::vector<int8_t> w_plaq;
            int sum_w = 0;
            int diff_from_gs = 0;
            int flips_since_refresh = 0;
            double log_zf = 0.0;
            // KAME-style low-T waiting-time (BKL) + ping-pong probability cache state
            bool accel_mode = false;
            int cached_beta_idx = -1;
            int64_t rem_wait = 0;
            VectorXd cur_probs;
            double cur_sum_p = 0.0;
            VectorXd saved_probs;
            double saved_sum_p = 0.0;
            int saved_return_ci = -1;
            int saved_beta_idx = -1;
            double log_zf_f32 = 0.0;
            bool has_f32 = false;

            const VectorXd& spectrum() const noexcept override { return eps; }
            int gs_hamming_distance() const noexcept override { return diff_from_gs; }
        };

        std::vector<local_shared_ptr<ReplicaState>> reps_vec(static_cast<size_t>(n_t));
        auto solvers_holder = std::make_unique<std::vector<Eigen::SelfAdjointEigenSolver<MatrixXd>>>();
        solvers_holder->reserve(static_cast<size_t>(n_t));
        auto rngs_holder = std::make_unique<std::vector<std::mt19937_64>>();
        rngs_holder->reserve(static_cast<size_t>(n_t));

        for (int k = 0; k < n_t; ++k) {
            reps_vec[static_cast<size_t>(k)].reset(new ReplicaState());
            solvers_holder->emplace_back(n_half);
            rngs_holder->emplace_back(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(k + 1)));
        }

        auto rebuild_state = [&](ReplicaState& st, Eigen::SelfAdjointEigenSolver<MatrixXd>& solver) {
            st.M.setZero(n_half, n_half);
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const auto& bd = bonds_[static_cast<size_t>(b_id)];
                st.M(bd.a / 2, bd.b / 2) += bd.j * st.u(b_id);
            }
            st.G.noalias() = st.M.transpose() * st.M;
            solver.compute(st.G, Eigen::EigenvaluesOnly);
            const auto& ev = solver.eigenvalues();
            st.eps.resize(n_half);
            for (int m = 0; m < n_half; ++m) {
                st.eps(m) = std::sqrt(std::max(0.0, ev(m)));
            }
            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, st.eps(0)) < -0.5) {
                st.eps(0) = -st.eps(0);
            }
            st.w_plaq.assign(static_cast<size_t>(n_plaq), 1);
            st.sum_w = 0;
            for (int p_id = 0; p_id < n_plaq; ++p_id) {
                int sgn = 1;
                for (int b_id : plaq_bonds_[static_cast<size_t>(p_id)]) {
                    if (st.u(b_id) < 0.0) sgn = -sgn;
                }
                st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
                st.sum_w += sgn;
            }
        };

        // Precompute exact 1-bond-flip spectra from u_gs once (n_flip solves total) for:
        //   1) Zero-eigensolve KAME vacuum probability table {prob_vac(k, ci)} in accel_mode (sum_p <= 3.0),
        //   2) Calibrated antisymmetric per-decagon loop-tension scale eta_plaq(k) for exact 2-stage Metropolis.
        VectorXd eps_gs;
        std::vector<int8_t> gs_probe_w3;
        std::vector<VectorXd> eps_1flip(static_cast<size_t>(n_flip));
        {
            ReplicaState gs_probe;
            gs_probe.u = u_gs;
            rebuild_state(gs_probe, (*solvers_holder)[0]);
            eps_gs = gs_probe.eps;
            gs_probe_w3 = gs_probe.w_plaq;
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                gs_probe.u(b_id) = -u_gs(b_id);
                rebuild_state(gs_probe, (*solvers_holder)[0]);
                eps_1flip[static_cast<size_t>(ci)] = gs_probe.eps;
                gs_probe.u(b_id) = u_gs(b_id);
            }
        }

        VectorXd lzf_gs(n_t);
        MatrixXd dlog_vac(n_t, n_flip);
        MatrixXd prob_vac(n_t, n_flip);
        MatrixXd gamma_vac = MatrixXd::Zero(n_t, n_flip);
        VectorXd sum_p_vac(n_t);
        for (int k = 0; k < n_t; ++k) {
            lzf_gs(k) = eval_log_zf(eps_gs, betas(k));
            double sp = 0.0;
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                const double dl = eval_log_zf(eps_1flip[static_cast<size_t>(ci)], betas(k)) - lzf_gs(k);
                dlog_vac(k, ci) = dl;
                double gv = 0.0;
                if (use_hybrid_accel && dl < 0.0) {
                    // Conservative 25% vacuum lower bound guarantees d_surr >= Delta_exact even in disordered critical bulk
                    gv = 0.25 * (-dl);
                    gamma_vac(k, ci) = gv;
                }
                double d_surr = 0.0;
                const int m_p = static_cast<int>(bond_to_plaqs_[static_cast<size_t>(b_id)].size());
                if (m_p > 0 && gv > 0.0) {
                    int s_e = 0;
                    for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                        s_e += static_cast<int>(gs_probe_w3[static_cast<size_t>(p_id)]);
                    }
                    if (s_e == m_p) d_surr = -gv;
                    else if (s_e == -m_p) d_surr = gv;
                }
                const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                const double pr = q1 * q2;
                prob_vac(k, ci) = pr;
                sp += pr;
            }
            sum_p_vac(k) = sp;
        }

        const double l_eff = static_cast<double>(std::min({l1_, l2_, l3_}));
        const double t_seed = std::max(0.0128, 0.0285 - 0.140 / (l_eff * l_eff));
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        for (int k = 0; k < n_t; ++k) {
            auto& st = *reps_vec[static_cast<size_t>(k)];
            auto& gen = (*rngs_holder)[static_cast<size_t>(k)];
            st.u = u_gs;
            // Seed loop disorder above t_seed(L) < T_c(L) to prevent superheating across the 3D Peierls barrier,
            // while keeping all cold ordered replicas (T <= t_seed(L)) in exact W_10 == +1 with KAME accel_mode active
            const double t_k = t_sorted(k);
            const double p_flip = (t_k <= t_seed) ? 0.0 : (0.5 * std::min(1.0, std::pow((t_k - t_seed) / 0.25, 1.3)));
            if (p_flip > 0.0) {
                for (int b_id : flippable_bonds_) {
                    if (udist(gen) < p_flip) st.u(b_id) = -st.u(b_id);
                }
            }
            rebuild_state(st, (*solvers_holder)[static_cast<size_t>(k)]);
            st.diff_from_gs = 0;
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                if (st.u(b_id) * u_gs(b_id) < 0.0) ++st.diff_from_gs;
            }
            st.log_zf = eval_log_zf(st.eps, betas(k));
            st.accel_mode = (use_hybrid_accel && sum_p_vac(k) <= 3.0 && st.diff_from_gs == 0);
        }

        MatrixXd bin_e = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_e2 = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_cdiag = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_sf = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_w = MatrixXd::Zero(n_t, n_bins);
        MatrixXd bin_w2 = MatrixXd::Zero(n_t, n_bins);
        VectorXd bin_cnt = VectorXd::Zero(n_bins);
        std::vector<int64_t> acc_moves(static_cast<size_t>(n_t), 0);
        std::vector<int64_t> eig_counts(static_cast<size_t>(n_t), 0);
        VectorXd swap_acc = VectorXd::Zero(n_t - 1);
        VectorXd swap_att = VectorXd::Zero(n_t - 1);

        const int total_sweeps = n_therm + n_sweeps;
        const int chunk = (swap_interval > 0) ? swap_interval : total_sweeps;

        for (int sw = 0; sw < n_sweeps; ++sw) {
            const int b_idx = std::min(n_bins - 1, (sw * n_bins) / n_sweeps);
            bin_cnt(b_idx) += 1.0;
        }

        Eigen::SelfAdjointEigenSolver<MatrixXd>* solvers_ptr = solvers_holder->data();
        std::mt19937_64* rngs_ptr = rngs_holder->data();
        const int* flip_ptr = flippable_bonds_.data();
        const BondInfo* bonds_ptr = bonds_.data();
        const std::array<int, 3>* a_cols_ptr = a_cols_.data();
        const std::vector<int>* b2p_ptr = bond_to_plaqs_.data();
        const double* betas_ptr = betas.data();
        const double* u_gs_ptr = u_gs.data();
        const VectorXd* eps_1flip_ptr = eps_1flip.data();
        const double* lzf_gs_ptr = lzf_gs.data();
        const double* dlog_vac_ptr = dlog_vac.data();
        const double* prob_vac_ptr = prob_vac.data();
        const double* gamma_vac_ptr = gamma_vac.data();
        const double* sum_p_vac_ptr = sum_p_vac.data();
        int64_t* acc_ptr = acc_moves.data();
        int64_t* eig_ptr = eig_counts.data();
        double* be_ptr = bin_e.data();
        double* be2_ptr = bin_e2.data();
        double* bcd_ptr = bin_cdiag.data();
        double* bsf_ptr = bin_sf.data();
        double* bw_ptr = bin_w.data();
        double* bw2_ptr = bin_w2.data();

        auto run_replica_chunk = [&](
            size_t k_idx,
            ReplicaState& st,
            Eigen::SelfAdjointEigenSolver<MatrixXd>& solver,
            int sw_base,
            int sw_end
        ) {
                auto& gen = rngs_ptr[k_idx];
                const double beta_k = betas_ptr[k_idx];
                std::uniform_real_distribution<double> uni(1e-300, 1.0);
                std::uniform_int_distribution<int> bond_dist(0, n_flip - 1);
                std::uniform_int_distribution<int> hom_dist(0, 6);
                VectorXd cand_eps(n_half);
                int64_t local_acc = 0;
                int64_t local_eigs = 0;

                auto eval_candidate_dlog = [&](int ci) -> double {
                    const int b_id = flip_ptr[ci];
                    const int r_a = bonds_ptr[b_id].a / 2;
                    const int r_b = bonds_ptr[b_id].b / 2;
                    const double v_old = st.M(r_a, r_b);
                    const auto& cols = a_cols_ptr[r_a];
                    std::array<std::pair<int, double>, 2> deltas{};
                    int d_cnt = 0;
                    for (int m_c = 0; m_c < 3; ++m_c) {
                        const int c_col = cols[static_cast<size_t>(m_c)];
                        if (c_col >= 0 && c_col != r_b) {
                            const double dl = -2.0 * v_old * st.M(r_a, c_col);
                            st.G(r_b, c_col) += dl;
                            st.G(c_col, r_b) += dl;
                            deltas[static_cast<size_t>(d_cnt++)] = {c_col, dl};
                        }
                    }
                    solver.compute(st.G, Eigen::EigenvaluesOnly);
                    ++local_eigs;
                    const auto& ev = solver.eigenvalues();
                    for (int m = 0; m < n_half; ++m) {
                        cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                    }
                    st.u(b_id) = -st.u(b_id);
                    st.M(r_a, r_b) = -v_old;
                    if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, cand_eps(0)) < -0.5) {
                        cand_eps(0) = -cand_eps(0);
                    }
                    st.u(b_id) = -st.u(b_id);
                    st.M(r_a, r_b) = v_old;
                    const double lzf_new = eval_log_zf(cand_eps, beta_k);
                    for (int di = 0; di < d_cnt; ++di) {
                        const int c_col = deltas[static_cast<size_t>(di)].first;
                        const double dl = deltas[static_cast<size_t>(di)].second;
                        st.G(r_b, c_col) -= dl;
                        st.G(c_col, r_b) -= dl;
                    }
                    return lzf_new - st.log_zf;
                };

                auto commit_flip_accel = [&](int chosen_ci) {
                    const int b_id = flip_ptr[chosen_ci];
                    const bool was_gs = (st.diff_from_gs == 0);
                    st.u(b_id) = -st.u(b_id);
                    st.diff_from_gs += (st.u(b_id) * u_gs_ptr[b_id] < 0.0) ? 1 : -1;
                    const bool now_gs = (st.diff_from_gs == 0);
                    for (int p_id : b2p_ptr[b_id]) {
                        const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                        st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                        st.sum_w -= 2 * static_cast<int>(old_w);
                    }
                    const int r_a = bonds_ptr[b_id].a / 2;
                    const int r_b = bonds_ptr[b_id].b / 2;
                    const double v_old = st.M(r_a, r_b);
                    const auto& cols = a_cols_ptr[r_a];
                    for (int m_c = 0; m_c < 3; ++m_c) {
                        const int c_col = cols[static_cast<size_t>(m_c)];
                        if (c_col >= 0 && c_col != r_b) {
                            const double dl = -2.0 * v_old * st.M(r_a, c_col);
                            st.G(r_b, c_col) += dl;
                            st.G(c_col, r_b) += dl;
                        }
                    }
                    st.M(r_a, r_b) = -v_old;
                    st.has_f32 = false;
                    if (++st.flips_since_refresh >= 64) {
                        st.G.noalias() = st.M.transpose() * st.M;
                        st.flips_since_refresh = 0;
                    }
                    if (was_gs) {
                        st.eps = eps_1flip_ptr[chosen_ci];
                        st.log_zf =
                            lzf_gs_ptr[k_idx] + dlog_vac_ptr[static_cast<size_t>(chosen_ci) * static_cast<size_t>(n_t) + k_idx];
                    } else if (now_gs) {
                        st.eps = eps_gs;
                        st.log_zf = lzf_gs_ptr[k_idx];
                    } else {
                        solver.compute(st.G, Eigen::EigenvaluesOnly);
                        ++local_eigs;
                        const auto& ev = solver.eigenvalues();
                        for (int m = 0; m < n_half; ++m) {
                            st.eps(m) = std::sqrt(std::max(0.0, ev(m)));
                        }
                        if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, st.eps(0)) < -0.5) {
                            st.eps(0) = -st.eps(0);
                        }
                        st.log_zf = eval_log_zf(st.eps, beta_k);
                    }
                };

                for (int sw = sw_base; sw < sw_end; ++sw) {
                    int trials_left = n_flip;

                    // 1) KAME-style exact geometric waiting-time + ping-pong mode when sum_p <= 3.0
                    while (trials_left > 0 && st.accel_mode) {
                        if (st.rem_wait <= 0) {
                            if (st.cached_beta_idx != static_cast<int>(k_idx)) {
                                if (st.diff_from_gs == 0) {
                                    st.cur_probs.resize(n_flip);
                                    for (int ci = 0; ci < n_flip; ++ci) {
                                        st.cur_probs(ci) =
                                            prob_vac_ptr[static_cast<size_t>(ci) * static_cast<size_t>(n_t) + k_idx];
                                    }
                                    st.cur_sum_p = sum_p_vac_ptr[k_idx];
                                } else {
                                    st.cur_probs.resize(n_flip);
                                    double sp = 0.0;
                                    for (int ci = 0; ci < n_flip; ++ci) {
                                        const int b_id = flip_ptr[ci];
                                        double d_surr = 0.0;
                                        const int m_p = static_cast<int>(b2p_ptr[b_id].size());
                                        if (m_p > 0) {
                                            const double gv =
                                                gamma_vac_ptr[static_cast<size_t>(ci) * static_cast<size_t>(n_t) + k_idx];
                                            if (gv > 0.0) {
                                                int s_e = 0;
                                                for (int p_id : b2p_ptr[b_id]) {
                                                    s_e += static_cast<int>(st.w_plaq[static_cast<size_t>(p_id)]);
                                                }
                                                if (s_e == m_p) d_surr = -gv;
                                                else if (s_e == -m_p) d_surr = gv;
                                            }
                                        }
                                        const double dl = eval_candidate_dlog(ci);
                                        const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                                        const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                                        const double pr = q1 * q2;
                                        st.cur_probs(ci) = pr;
                                        sp += pr;
                                        if (sp > 3.0) break;
                                    }
                                    st.cur_sum_p = sp;
                                }
                                st.cached_beta_idx = static_cast<int>(k_idx);
                            }
                            if (st.cur_sum_p > 3.0) {
                                // Exit accel_mode back to standard Metropolis (gamma_vac == 0 here!) once sum_p > 3.0
                                st.accel_mode = false;
                                st.cached_beta_idx = -1;
                                st.saved_beta_idx = -1;
                                st.saved_return_ci = -1;
                                break;
                            }
                            const double p_av = st.cur_sum_p / static_cast<double>(n_flip);
                            if (p_av <= 1e-300) {
                                st.rem_wait = 0;
                                trials_left = 0;
                                break;
                            } else {
                                const double u_wait = std::generate_canonical<double, 53>(gen);
                                const double p_clamped = std::min(p_av, 1.0 - 1e-16);
                                const double raw_k = 1.0 + std::floor(std::log1p(-u_wait) / std::log1p(-p_clamped));
                                st.rem_wait = (raw_k > 1e15) ? 1000000000000000LL
                                                             : std::max<int64_t>(1LL, static_cast<int64_t>(raw_k));
                            }
                        }

                        if (st.rem_wait > trials_left) {
                            st.rem_wait -= trials_left;
                            trials_left = 0;
                        } else {
                            trials_left -= static_cast<int>(st.rem_wait);
                            st.rem_wait = 0;
                            const double target = std::generate_canonical<double, 53>(gen) * st.cur_sum_p;
                            int chosen_ci = 0;
                            for (int ci = n_flip - 1; ci >= 0; --ci) {
                                if (st.cur_probs(ci) > 0.0) {
                                    chosen_ci = ci;
                                    break;
                                }
                            }
                            double cum = 0.0;
                            for (int ci = 0; ci < n_flip; ++ci) {
                                const double pr = st.cur_probs(ci);
                                if (pr <= 0.0) continue;
                                cum += pr;
                                if (cum > target) {
                                    chosen_ci = ci;
                                    break;
                                }
                            }
                            commit_flip_accel(chosen_ci);
                            if (sw >= n_therm) ++local_acc;

                            if (chosen_ci == st.saved_return_ci && st.saved_beta_idx == static_cast<int>(k_idx)) {
                                st.cur_probs.swap(st.saved_probs);
                                std::swap(st.cur_sum_p, st.saved_sum_p);
                                st.cached_beta_idx = static_cast<int>(k_idx);
                            } else {
                                st.saved_probs = st.cur_probs;
                                st.saved_sum_p = st.cur_sum_p;
                                st.saved_return_ci = chosen_ci;
                                st.saved_beta_idx = static_cast<int>(k_idx);
                                st.cached_beta_idx = -1;
                            }
                        }
                    }

                    // 2) Exact Two-Stage Delayed-Acceptance Metropolis (Christen-Fox, TV = 0):
                    //    Conservative vacuum loop filter (|s_e| == m_p, d_surr = -0.25*|dlog_vac|, zero Peskun loss)
                    if (trials_left > 0) {
                        st.saved_beta_idx = -1;
                        st.saved_return_ci = -1;
                        int flips_in_rem = 0;
                        for (int step = 0; step < trials_left; ++step) {
                            const int ci = bond_dist(gen);
                            const int b_id = flip_ptr[ci];
                            double d_surr = 0.0;
                            const int m_p = static_cast<int>(b2p_ptr[b_id].size());
                            if (m_p > 0) {
                                const double gv =
                                    gamma_vac_ptr[static_cast<size_t>(ci) * static_cast<size_t>(n_t) + k_idx];
                                if (gv > 0.0) {
                                    int s_e = 0;
                                    for (int p_id : b2p_ptr[b_id]) {
                                        s_e += static_cast<int>(st.w_plaq[static_cast<size_t>(p_id)]);
                                    }
                                    if (s_e == m_p) {
                                        d_surr = -gv;
                                        if (std::log(uni(gen)) >= d_surr) {
                                            continue; // Stage-1 O(1) rejection without matrix diagonalization!
                                        }
                                    } else if (s_e == -m_p) {
                                        d_surr = gv;
                                    }
                                }
                            }

                            const int r_a = bonds_ptr[b_id].a / 2;
                            const int r_b = bonds_ptr[b_id].b / 2;
                            const double v_old = st.M(r_a, r_b);
                            const auto& cols = a_cols_ptr[r_a];
                            std::array<std::pair<int, double>, 2> deltas{};
                            int d_cnt = 0;
                            for (int m_c = 0; m_c < 3; ++m_c) {
                                const int c_col = cols[static_cast<size_t>(m_c)];
                                if (c_col >= 0 && c_col != r_b) {
                                    const double dl = -2.0 * v_old * st.M(r_a, c_col);
                                    st.G(r_b, c_col) += dl;
                                    st.G(c_col, r_b) += dl;
                                    deltas[static_cast<size_t>(d_cnt++)] = {c_col, dl};
                                }
                            }
                            st.M(r_a, r_b) = -v_old;
                            st.u(b_id) = -st.u(b_id);

                            solver.compute(st.G, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_half; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                            }
                            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, st.u, st.M, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                            const double lzf_new = eval_log_zf(cand_eps, beta_k);
                            const double log_q2 = (lzf_new - st.log_zf) - d_surr;
                            if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                                st.eps.swap(cand_eps);
                                st.log_zf = lzf_new;
                                st.diff_from_gs += (st.u(b_id) * u_gs_ptr[b_id] < 0.0) ? 1 : -1;
                                for (int p_id : b2p_ptr[b_id]) {
                                    const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                                    st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                    st.sum_w -= 2 * static_cast<int>(old_w);
                                }
                                if (++st.flips_since_refresh >= 64) {
                                    st.G.noalias() = st.M.transpose() * st.M;
                                    st.flips_since_refresh = 0;
                                }
                                ++flips_in_rem;
                                if (sw >= n_therm) ++local_acc;
                            } else {
                                st.M(r_a, r_b) = v_old;
                                st.u(b_id) = -st.u(b_id);
                                for (int di = 0; di < d_cnt; ++di) {
                                    const int c_col = deltas[static_cast<size_t>(di)].first;
                                    const double dl = deltas[static_cast<size_t>(di)].second;
                                    st.G(r_b, c_col) -= dl;
                                    st.G(c_col, r_b) -= dl;
                                }
                            }
                        }
                        if (use_hybrid_accel && trials_left == n_flip && flips_in_rem == 0 && sum_p_vac_ptr[k_idx] <= 3.0) {
                            st.accel_mode = true;
                            st.cached_beta_idx = -1;
                            st.rem_wait = 0;
                        }
                    }

                    // 3) Zero-vison-barrier 3D topological homology-twist proposal once per sweep (except ultra-frozen T -> 0)
                    if (beta_k * max_j_scale < 400.0) {
                        const VectorXd& hm = hom_mults_ptr[hom_dist(gen)];
                        VectorXd u_hm = st.u.cwiseProduct(hm);
                        MatrixXd m_hm = MatrixXd::Zero(n_half, n_half);
                        for (int e_i = 0; e_i < n_bonds; ++e_i) {
                            const auto& bd = bonds_ptr[e_i];
                            m_hm(bd.a / 2, bd.b / 2) += bd.j * u_hm(e_i);
                        }
                        MatrixXd g_hm = m_hm.transpose() * m_hm;
                        solver.compute(g_hm, Eigen::EigenvaluesOnly);
                        ++local_eigs;
                        const auto& ev = solver.eigenvalues();
                        for (int m = 0; m < n_half; ++m) {
                            cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                        }
                        if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u_hm, m_hm, cand_eps(0)) < -0.5) {
                            cand_eps(0) = -cand_eps(0);
                        }
                        const double lzf_hm = eval_log_zf(cand_eps, beta_k);
                        const double d_hm = lzf_hm - st.log_zf;
                        if (d_hm >= 0.0 || std::log(uni(gen)) < d_hm) {
                            st.u.swap(u_hm);
                            st.M.swap(m_hm);
                            st.G.swap(g_hm);
                            st.eps.swap(cand_eps);
                            st.log_zf = lzf_hm;
                            st.flips_since_refresh = 0;
                            st.sum_w = 0;
                            for (int p_id = 0; p_id < n_plaq; ++p_id) {
                                int sgn = 1;
                                for (int b_id_p : plaq_ptr[p_id]) {
                                    if (st.u(b_id_p) < 0.0) sgn = -sgn;
                                }
                                st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
                                st.sum_w += sgn;
                            }
                            st.diff_from_gs = 0;
                            for (int ci_d = 0; ci_d < n_flip; ++ci_d) {
                                const int bid_d = flip_ptr[ci_d];
                                if (st.u(bid_d) * u_gs_ptr[bid_d] < 0.0) ++st.diff_from_gs;
                            }
                            st.cached_beta_idx = -1;
                            st.saved_beta_idx = -1;
                            st.saved_return_ci = -1;
                            st.rem_wait = 0;
                            st.has_f32 = false;
                            if (st.diff_from_gs > 4) st.accel_mode = false;
                        }
                    }

                    // 4) Symmetric 2-flippable-bond pair-flip proposals twice per sweep (bridges odd-fermion-parity 1-flip barriers)
                    if (n_flip >= 2 && beta_k * max_j_scale < 400.0) {
                        std::uniform_int_distribution<int> pair_second_dist(0, n_flip - 2);
                        for (int pf_it = 0; pf_it < 2; ++pf_it) {
                            const int ci1 = bond_dist(gen);
                            const int ci2_raw = pair_second_dist(gen);
                            const int ci2 = (ci2_raw >= ci1) ? (ci2_raw + 1) : ci2_raw;
                            const int b1 = flip_ptr[ci1];
                            const int b2 = flip_ptr[ci2];
                            VectorXd u_pr = st.u;
                            u_pr(b1) = -u_pr(b1);
                            u_pr(b2) = -u_pr(b2);
                            MatrixXd m_pr = MatrixXd::Zero(n_half, n_half);
                            for (int e_i = 0; e_i < n_bonds; ++e_i) {
                                const auto& bd = bonds_ptr[e_i];
                                m_pr(bd.a / 2, bd.b / 2) += bd.j * u_pr(e_i);
                            }
                            MatrixXd g_pr = m_pr.transpose() * m_pr;
                            solver.compute(g_pr, Eigen::EigenvaluesOnly);
                            ++local_eigs;
                            const auto& ev = solver.eigenvalues();
                            for (int m = 0; m < n_half; ++m) {
                                cand_eps(m) = std::sqrt(std::max(0.0, ev(m)));
                            }
                            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u_pr, m_pr, cand_eps(0)) < -0.5) {
                                cand_eps(0) = -cand_eps(0);
                            }
                            const double lzf_pr = eval_log_zf(cand_eps, beta_k);
                            const double d_pr = lzf_pr - st.log_zf;
                            if (d_pr >= 0.0 || std::log(uni(gen)) < d_pr) {
                                st.u.swap(u_pr);
                                st.M.swap(m_pr);
                                st.G.swap(g_pr);
                                st.eps.swap(cand_eps);
                                st.log_zf = lzf_pr;
                                st.flips_since_refresh = 0;
                                for (int bf : {b1, b2}) {
                                    for (int p_id : b2p_ptr[bf]) {
                                        const int8_t old_w = st.w_plaq[static_cast<size_t>(p_id)];
                                        st.w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                        st.sum_w -= 2 * static_cast<int>(old_w);
                                    }
                                }
                                st.diff_from_gs = 0;
                                for (int ci_d = 0; ci_d < n_flip; ++ci_d) {
                                    const int bid_d = flip_ptr[ci_d];
                                    if (st.u(bid_d) * u_gs_ptr[bid_d] < 0.0) ++st.diff_from_gs;
                                }
                                st.cached_beta_idx = -1;
                                st.saved_beta_idx = -1;
                                st.saved_return_ci = -1;
                                st.rem_wait = 0;
                                st.has_f32 = false;
                                if (st.diff_from_gs > 4) st.accel_mode = false;
                            }
                        }
                    }

                    if (sw >= n_therm) {
                        const int meas_i = sw - n_therm;
                        const int b_bin = std::min(n_bins - 1, (meas_i * n_bins) / n_sweeps);
                        const size_t idx_mat = static_cast<size_t>(b_bin) * static_cast<size_t>(n_t) + k_idx;
                        auto [lz_cur, ef, var_h, sf] = projected_sector_moments_signed_eps_(st.eps, beta_k);
                        (void)lz_cur;
                        const double cdiag = beta_k * beta_k * var_h;
                        const double w_mean = static_cast<double>(st.sum_w) / static_cast<double>(n_plaq);
                        be_ptr[idx_mat] += ef;
                        be2_ptr[idx_mat] += ef * ef;
                        bcd_ptr[idx_mat] += cdiag;
                        bsf_ptr[idx_mat] += sf;
                        bw_ptr[idx_mat] += w_mean;
                        bw2_ptr[idx_mat] += w_mean * w_mean;
                    }
                }
                acc_ptr[k_idx] += local_acc;
                eig_ptr[k_idx] += local_eigs;
        };

        int64_t stm_commits = 0;
        if (use_stm_wavefront) {
            stm_commits = run_causal_wavefront_stm_qmc(
                n_t,
                total_sweeps,
                chunk,
                n_therm,
                n_half,
                seed,
                use_hybrid_accel,
                betas_ptr,
                sum_p_vac_ptr,
                reps_vec,
                swap_acc,
                swap_att,
                run_replica_chunk,
                eval_log_zf
            );
        } else {
            local_shared_ptr<ReplicaState>* reps_ptr = reps_vec.data();
            int sw_base = 0;
            int swap_step = 0;
            while (sw_base < total_sweeps) {
                const int sw_end = std::min(total_sweeps, sw_base + chunk);
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
                if (!equipoise::is_forked_child_process() && equipoise::effective_worker_threads() > 1U) {
                    dispatch_apply(static_cast<size_t>(n_t), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k_idx) {
                        run_replica_chunk(k_idx, *reps_ptr[k_idx], solvers_ptr[k_idx], sw_base, sw_end);
                    });
                } else {
                    parallel_for_std_threads(static_cast<size_t>(n_t), [&](size_t ki) {
                        run_replica_chunk(ki, *reps_ptr[ki], solvers_ptr[ki], sw_base, sw_end);
                    });
                }
#else
                parallel_for_std_threads(static_cast<size_t>(n_t), [&](size_t ki) {
                    run_replica_chunk(ki, *reps_ptr[ki], solvers_ptr[ki], sw_base, sw_end);
                });
#endif

                if (swap_interval > 0 && sw_end < total_sweeps) {
                    const int epoch = swap_step;
                    const int parity = swap_step & 1;
                    ++swap_step;
                    for (int k = parity; k + 1 < n_t; k += 2) {
                        auto& ha = reps_vec[static_cast<size_t>(k)];
                        auto& hb = reps_vec[static_cast<size_t>(k + 1)];
                        const double lzf_ab = eval_log_zf(hb->eps, betas(k));
                        const double lzf_ba = eval_log_zf(ha->eps, betas(k + 1));
                        const double d_sw = (lzf_ab + lzf_ba) - (ha->log_zf + hb->log_zf);
                        if (sw_end > n_therm) swap_att(k) += 1.0;
                        const double u_sw = deterministic_swap_uniform(seed, epoch, k);
                        if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                            std::swap(ha, hb);
                            ha->log_zf = lzf_ab;
                            hb->log_zf = lzf_ba;
                            ha->cached_beta_idx = -1;
                            ha->saved_beta_idx = -1;
                            ha->saved_return_ci = -1;
                            ha->rem_wait = 0;
                            ha->has_f32 = false;
                            ha->accel_mode = (use_hybrid_accel && sum_p_vac(k) <= 3.0 && ha->diff_from_gs <= 4);
                            hb->cached_beta_idx = -1;
                            hb->saved_beta_idx = -1;
                            hb->saved_return_ci = -1;
                            hb->rem_wait = 0;
                            hb->has_f32 = false;
                            hb->accel_mode = (use_hybrid_accel && sum_p_vac(k + 1) <= 3.0 && hb->diff_from_gs <= 4);
                            if (sw_end > n_therm) swap_acc(k) += 1.0;
                        }
                    }
                }
                sw_base = sw_end;
            }
        }

        const double inv_n = 1.0 / static_cast<double>(n_sweeps);
        const double inv_p = 1.0 / static_cast<double>(P_);
        VectorXd e_sorted(n_t), e_err_sorted(n_t), cv_sorted(n_t), cv_err_sorted(n_t);
        VectorXd s_sorted(n_t), sf_sorted(n_t), w_sorted(n_t), w_err_sorted(n_t), chi_w_sorted(n_t), acc_sorted(n_t);

        for (int k = 0; k < n_t; ++k) {
            const double tot_e = bin_e.row(k).sum();
            const double tot_e2 = bin_e2.row(k).sum();
            const double tot_cd = bin_cdiag.row(k).sum();
            const double tot_sf = bin_sf.row(k).sum();
            const double tot_w = bin_w.row(k).sum();
            const double tot_w2 = bin_w2.row(k).sum();

            const double em = tot_e * inv_n;
            const double e2m = tot_e2 * inv_n;
            const double cdm = tot_cd * inv_n;
            const double var_e = std::max(0.0, e2m - em * em);
            e_sorted(k) = em * inv_p;
            cv_sorted(k) = (betas(k) * betas(k) * var_e + cdm) * inv_p;
            sf_sorted(k) = (tot_sf * inv_n) * inv_p;

            const double wm = tot_w * inv_n;
            const double w2m = tot_w2 * inv_n;
            w_sorted(k) = wm;
            chi_w_sorted(k) = static_cast<double>(n_plaq) * std::max(0.0, w2m - wm * wm);
            acc_sorted(k) = static_cast<double>(acc_moves[static_cast<size_t>(k)])
                            / static_cast<double>(std::max<int64_t>(1LL, static_cast<int64_t>(n_sweeps) * n_flip));

            // Delete-1 Jackknife error on E(T)/P, C_v(T)/P, and <W_10>(T) across n_bins
            VectorXd e_jk(n_bins), cv_jk(n_bins), w_jk(n_bins);
            for (int b = 0; b < n_bins; ++b) {
                const double rem_cnt = std::max(1.0, static_cast<double>(n_sweeps) - bin_cnt(b));
                const double ej = (tot_e - bin_e(k, b)) / rem_cnt;
                const double e2j = (tot_e2 - bin_e2(k, b)) / rem_cnt;
                const double cdj = (tot_cd - bin_cdiag(k, b)) / rem_cnt;
                const double wj = (tot_w - bin_w(k, b)) / rem_cnt;
                e_jk(b) = ej * inv_p;
                cv_jk(b) = (betas(k) * betas(k) * std::max(0.0, e2j - ej * ej) + cdj) * inv_p;
                w_jk(b) = wj;
            }
            const double jk_scale = static_cast<double>(n_bins - 1) / static_cast<double>(n_bins);
            const double e_jk_mean = e_jk.mean();
            e_err_sorted(k) = std::sqrt(std::max(0.0, jk_scale * (e_jk.array() - e_jk_mean).square().sum()));
            const double jk_mean = cv_jk.mean();
            const double jk_var = jk_scale * (cv_jk.array() - jk_mean).square().sum();
            cv_err_sorted(k) = std::sqrt(std::max(0.0, jk_var));
            const double w_jk_mean = w_jk.mean();
            w_err_sorted(k) = std::sqrt(std::max(0.0, jk_scale * (w_jk.array() - w_jk_mean).square().sum()));
        }

        // Exact 1st-moment free-energy integration: ln Z(beta) = ln(2) - int_0^beta E(b) db with cubic Hermite steps
        VectorXd log_z(n_t);
        log_z(n_t - 1) = std::log(2.0) - 0.5 * betas(n_t - 1) * e_sorted(n_t - 1);
        s_sorted(n_t - 1) = log_z(n_t - 1) + betas(n_t - 1) * e_sorted(n_t - 1);
        for (int k = n_t - 2; k >= 0; --k) {
            const double b_lo = betas(k + 1);
            const double b_hi = betas(k);
            const double h = b_hi - b_lo;
            const double de_lo = -cv_sorted(k + 1) / (b_lo * b_lo);
            const double de_hi = -cv_sorted(k) / (b_hi * b_hi);
            const double step = 0.5 * h * (e_sorted(k + 1) + e_sorted(k)) + (h * h / 12.0) * (de_lo - de_hi);
            log_z(k) = log_z(k + 1) - step;
            s_sorted(k) = log_z(k) + b_hi * e_sorted(k);
        }

        VectorXd swap_rates(n_t - 1);
        for (int k = 0; k < n_t - 1; ++k) {
            swap_rates(k) = (swap_att(k) > 0.0) ? (swap_acc(k) / swap_att(k)) : 0.0;
        }

        VectorXd t_out(n_t), e_out(n_t), ee_out(n_t), cv_out(n_t), cve_out(n_t), s_out(n_t), sf_out(n_t), w_out(n_t), we_out(n_t), chi_out(n_t), acc_out(n_t);
        for (int k = 0; k < n_t; ++k) {
            const int orig_i = ord[static_cast<size_t>(k)];
            t_out(orig_i) = t_sorted(k);
            e_out(orig_i) = e_sorted(k);
            ee_out(orig_i) = e_err_sorted(k);
            cv_out(orig_i) = cv_sorted(k);
            cve_out(orig_i) = cv_err_sorted(k);
            s_out(orig_i) = s_sorted(k);
            sf_out(orig_i) = sf_sorted(k);
            w_out(orig_i) = w_sorted(k);
            we_out(orig_i) = w_err_sorted(k);
            chi_out(orig_i) = chi_w_sorted(k);
            acc_out(orig_i) = acc_sorted(k);
        }
        int64_t total_evals = 8LL + 1LL + static_cast<int64_t>(n_flip) + static_cast<int64_t>(n_t);
        for (int64_t ec : eig_counts) total_evals += ec;
        return {t_out, e_out, ee_out, cv_out, cve_out, s_out, sf_out, w_out, we_out, chi_out, acc_out, swap_rates, total_evals, stm_commits};
    }

    // Exact enumeration of 3D decagon-flux Boltzmann probabilities pi_exact(W_10) over all 2^n_flip configurations
    std::pair<Eigen::Array<int64_t, Eigen::Dynamic, 1>, VectorXd>
    exact_plaquette_flux_distribution(double temperature) const {
        if (!(temperature > 0.0)) {
            throw std::invalid_argument("temperature must be strictly positive");
        }
        const int n_flip = static_cast<int>(flippable_bonds_.size());
        if (n_flip > 16) {
            throw std::invalid_argument("Exact 2^n_flip enumeration requires n_flip <= 16");
        }
        const int n_half = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        const int n_plaq = 4 * n_uc_;
        const double beta = 1.0 / temperature;
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(n_half);

        const double s0_par = parity_projection_base_sign_();
        const VectorXd u_gs = best_flux_free_twist_gauge_fixed();
        VectorXd u = u_gs;
        const int total_cfg = 1 << n_flip;
        std::vector<std::pair<int64_t, double>> raw(static_cast<size_t>(total_cfg));
        double max_lzf = -1e300;
        VectorXd eps_cfg(n_half);
        for (int mask = 0; mask < total_cfg; ++mask) {
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                u(b_id) = ((mask >> ci) & 1) ? -u_gs(b_id) : u_gs(b_id);
            }
            MatrixXd M = MatrixXd::Zero(n_half, n_half);
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const auto& bd = bonds_[static_cast<size_t>(b_id)];
                M(bd.a / 2, bd.b / 2) += bd.j * u(b_id);
            }
            MatrixXd G = M.transpose() * M;
            solver.compute(G, Eigen::EigenvaluesOnly);
            for (int m = 0; m < n_half; ++m) {
                eps_cfg(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
            }
            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u, M, eps_cfg(0)) < -0.5) {
                eps_cfg(0) = -eps_cfg(0);
            }
            const double lzf = std::get<0>(projected_sector_moments_signed_eps_(eps_cfg, beta));
            int64_t w_mask = 0;
            const int lim = std::min(n_plaq, 62);
            for (int p_id = 0; p_id < lim; ++p_id) {
                int sgn = 1;
                for (int b_id : plaq_bonds_[static_cast<size_t>(p_id)]) {
                    if (u(b_id) < 0.0) sgn = -sgn;
                }
                if (sgn < 0) w_mask |= (1LL << p_id);
            }
            raw[static_cast<size_t>(mask)] = {w_mask, lzf};
            max_lzf = std::max(max_lzf, lzf);
        }

        std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<int64_t> uniq_masks;
        std::vector<double> uniq_weights;
        double z_sum = 0.0;
        for (const auto& [wm, lzf] : raw) {
            const double wt = std::exp(lzf - max_lzf);
            z_sum += wt;
            if (!uniq_masks.empty() && uniq_masks.back() == wm) {
                uniq_weights.back() += wt;
            } else {
                uniq_masks.push_back(wm);
                uniq_weights.push_back(wt);
            }
        }
        Eigen::Array<int64_t, Eigen::Dynamic, 1> masks_out(static_cast<Eigen::Index>(uniq_masks.size()));
        VectorXd probs_out(static_cast<Eigen::Index>(uniq_masks.size()));
        for (size_t i = 0; i < uniq_masks.size(); ++i) {
            masks_out(static_cast<Eigen::Index>(i)) = uniq_masks[i];
            probs_out(static_cast<Eigen::Index>(i)) = uniq_weights[i] / z_sum;
        }
        return {masks_out, probs_out};
    }

    // Single-temperature 3D Markov chain trace for auditing exact detailed balance, BKL residence-time weighting,
    // and single-chain integrated autocorrelation time tau_int (mode: 0=Metropolis, 1=Hybrid, 2=Pure DA, 3=Pure BKL).
    std::tuple<
        Eigen::Array<int64_t, Eigen::Dynamic, 1>,  // sweep_plaq_masks
        VectorXd,                                  // energy_per_spin_trace
        VectorXd,                                  // mean_flux_10_trace
        Eigen::Array<int64_t, Eigen::Dynamic, 1>,  // unweighted_jump_plaq_masks
        int64_t                                    // total_eigen_evals
    >
    audit_qmc_single_chain(
        double temperature,
        int n_therm = 500,
        int n_sweeps = 5000,
        int mode = 1,
        uint64_t seed = 2026
    ) const {
        if (!(temperature > 0.0) || n_therm < 0 || n_sweeps < 1) {
            throw std::invalid_argument("Require temperature > 0, n_therm >= 0, n_sweeps >= 1");
        }
        const int n_half = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        const int n_flip = static_cast<int>(flippable_bonds_.size());
        const int n_plaq = 4 * n_uc_;
        const double beta = 1.0 / temperature;
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(n_half);

        const double s0_par = parity_projection_base_sign_();
        auto eval_log_zf = [](const VectorXd& eps, double b_val) noexcept -> double {
            return std::get<0>(projected_sector_moments_signed_eps_(eps, b_val));
        };
        auto eval_spec = [&](const VectorXd& u_vec, MatrixXd& M_out, MatrixXd& G_out, VectorXd& eps_out) {
            M_out.setZero(n_half, n_half);
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const auto& bd = bonds_[static_cast<size_t>(b_id)];
                M_out(bd.a / 2, bd.b / 2) += bd.j * u_vec(b_id);
            }
            G_out.noalias() = M_out.transpose() * M_out;
            solver.compute(G_out, Eigen::EigenvaluesOnly);
            eps_out.resize(n_half);
            for (int m = 0; m < n_half; ++m) eps_out(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u_vec, M_out, eps_out(0)) < -0.5) {
                eps_out(0) = -eps_out(0);
            }
        };

        const auto gs_and_hom = best_flux_free_twist_and_homology_mults_();
        const VectorXd& u_gs = gs_and_hom.first;
        const std::array<VectorXd, 7>& hom_mults_ac = gs_and_hom.second;
        MatrixXd tmpM, tmpG;
        VectorXd eps_gs;
        eval_spec(u_gs, tmpM, tmpG, eps_gs);
        const double lzf_gs = eval_log_zf(eps_gs, beta);

        std::vector<VectorXd> eps_1flip(static_cast<size_t>(n_flip));
        VectorXd dlog_vac(n_flip), prob_vac(n_flip), gamma_vac = VectorXd::Zero(n_flip);
        double sum_p_vac = 0.0;
        {
            VectorXd u_p = u_gs;
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                u_p(b_id) = -u_gs(b_id);
                eval_spec(u_p, tmpM, tmpG, eps_1flip[static_cast<size_t>(ci)]);
                u_p(b_id) = u_gs(b_id);
                const double dl = eval_log_zf(eps_1flip[static_cast<size_t>(ci)], beta) - lzf_gs;
                dlog_vac(ci) = dl;
                const double pr = (dl >= 0.0) ? 1.0 : std::exp(dl);
                prob_vac(ci) = pr;
                sum_p_vac += pr;
                if (dl < 0.0) gamma_vac(ci) = 0.25 * (-dl);
            }
        }
        int64_t total_evals = 8LL + 1LL + static_cast<int64_t>(n_flip);

        const bool allow_bkl = (mode == 3) || (mode == 1);
        const bool allow_da = (mode == 2) || (mode == 1);
        if (!allow_da) {
            gamma_vac.setZero();
        } else {
            sum_p_vac = 0.0;
            for (int ci = 0; ci < n_flip; ++ci) {
                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                double d_surr = 0.0;
                const int m_p = static_cast<int>(bond_to_plaqs_[static_cast<size_t>(b_id)].size());
                if (m_p > 0 && gamma_vac(ci) > 0.0) {
                    int s_e = 0;
                    for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                        int sgn = 1;
                        for (int sb : plaq_bonds_[static_cast<size_t>(p_id)]) {
                            if (u_gs(sb) < 0.0) sgn = -sgn;
                        }
                        s_e += sgn;
                    }
                    if (s_e == m_p) d_surr = -gamma_vac(ci);
                    else if (s_e == -m_p) d_surr = gamma_vac(ci);
                }
                const double dl = dlog_vac(ci);
                const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                prob_vac(ci) = q1 * q2;
                sum_p_vac += prob_vac(ci);
            }
        }

        std::mt19937_64 gen(seed ^ 0x9E3779B97F4A7C15ULL);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        std::uniform_real_distribution<double> uni(1e-300, 1.0);
        std::uniform_int_distribution<int> bond_dist(0, n_flip - 1);

        const double l_eff = static_cast<double>(std::min({l1_, l2_, l3_}));
        const double t_seed = std::max(0.0128, 0.0285 - 0.140 / (l_eff * l_eff));
        const double p_flip = (temperature <= t_seed) ? 0.0 : (0.5 * std::min(1.0, std::pow((temperature - t_seed) / 0.25, 1.3)));
        VectorXd u = u_gs;
        if (p_flip > 0.0) {
            for (int b_id : flippable_bonds_) {
                if (udist(gen) < p_flip) u(b_id) = -u(b_id);
            }
        }
        MatrixXd M, G;
        VectorXd eps;
        eval_spec(u, M, G, eps);
        ++total_evals;
        double log_zf = eval_log_zf(eps, beta);
        int diff_from_gs = 0;
        for (int ci = 0; ci < n_flip; ++ci) {
            const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
            if (u(b_id) * u_gs(b_id) < 0.0) ++diff_from_gs;
        }
        int flips_since_refresh = 0;
        std::vector<int8_t> w_plaq(static_cast<size_t>(n_plaq), 1);
        int sum_w = 0;
        for (int p_id = 0; p_id < n_plaq; ++p_id) {
            int sgn = 1;
            for (int b_id : plaq_bonds_[static_cast<size_t>(p_id)]) {
                if (u(b_id) < 0.0) sgn = -sgn;
            }
            w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
            sum_w += sgn;
        }

        bool accel_mode = allow_bkl && (diff_from_gs == 0);
        bool has_cached_probs = false;
        int64_t rem_wait = 0;
        VectorXd cur_probs(n_flip), saved_probs(n_flip);
        double cur_sum_p = 0.0, saved_sum_p = 0.0;
        int saved_return_ci = -1;
        VectorXd cand_eps(n_half);

        auto pack_w_mask = [&]() -> int64_t {
            int64_t wm = 0;
            const int lim = std::min(n_plaq, 62);
            for (int p_id = 0; p_id < lim; ++p_id) {
                if (w_plaq[static_cast<size_t>(p_id)] < 0) wm |= (1LL << p_id);
            }
            return wm;
        };

        Eigen::Array<int64_t, Eigen::Dynamic, 1> sweep_masks(n_sweeps);
        VectorXd e_trace(n_sweeps), w_trace(n_sweeps);
        std::vector<int64_t> jump_masks;
        jump_masks.reserve(static_cast<size_t>(std::min(n_sweeps * 4, 500000)));

        const int total_sweeps = n_therm + n_sweeps;
        for (int sw = 0; sw < total_sweeps; ++sw) {
            int trials_left = n_flip;
            while (trials_left > 0 && accel_mode) {
                if (rem_wait <= 0) {
                    if (!has_cached_probs) {
                        if (diff_from_gs == 0) {
                            cur_probs = prob_vac;
                            cur_sum_p = sum_p_vac;
                        } else {
                            double sp = 0.0;
                            for (int ci = 0; ci < n_flip; ++ci) {
                                const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                                const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                                const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                                const double v_old = M(r_a, r_b);
                                std::array<std::pair<int, double>, 2> deltas{};
                                int d_cnt = 0;
                                for (int m_c = 0; m_c < 3; ++m_c) {
                                    const int c_col = a_cols_[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                                    if (c_col >= 0 && c_col != r_b) {
                                        const double dlt = -2.0 * v_old * M(r_a, c_col);
                                        G(r_b, c_col) += dlt;
                                        G(c_col, r_b) += dlt;
                                        deltas[static_cast<size_t>(d_cnt++)] = {c_col, dlt};
                                    }
                                }
                                solver.compute(G, Eigen::EigenvaluesOnly);
                                ++total_evals;
                                for (int m = 0; m < n_half; ++m) {
                                    cand_eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                                }
                                u(b_id) = -u(b_id);
                                M(r_a, r_b) = -v_old;
                                if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u, M, cand_eps(0)) < -0.5) {
                                    cand_eps(0) = -cand_eps(0);
                                }
                                u(b_id) = -u(b_id);
                                M(r_a, r_b) = v_old;
                                const double lzf_n = eval_log_zf(cand_eps, beta);
                                for (int di = 0; di < d_cnt; ++di) {
                                    G(r_b, deltas[static_cast<size_t>(di)].first) -= deltas[static_cast<size_t>(di)].second;
                                    G(deltas[static_cast<size_t>(di)].first, r_b) -= deltas[static_cast<size_t>(di)].second;
                                }
                                const double dl = lzf_n - log_zf;
                                double d_surr = 0.0;
                                const int m_p = static_cast<int>(bond_to_plaqs_[static_cast<size_t>(b_id)].size());
                                if (m_p > 0 && gamma_vac(ci) > 0.0) {
                                    int s_e = 0;
                                    for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                                        s_e += static_cast<int>(w_plaq[static_cast<size_t>(p_id)]);
                                    }
                                    if (s_e == m_p) d_surr = -gamma_vac(ci);
                                    else if (s_e == -m_p) d_surr = gamma_vac(ci);
                                }
                                const double q1 = (d_surr >= 0.0) ? 1.0 : std::exp(d_surr);
                                const double q2 = (dl - d_surr >= 0.0) ? 1.0 : std::exp(dl - d_surr);
                                const double pr = q1 * q2;
                                cur_probs(ci) = pr;
                                sp += pr;
                                if (sp > 3.0) break;
                            }
                            cur_sum_p = sp;
                        }
                        has_cached_probs = true;
                    }
                    if (cur_sum_p > 3.0) {
                        accel_mode = false;
                        has_cached_probs = false;
                        saved_return_ci = -1;
                        break;
                    }
                    const double p_av = cur_sum_p / static_cast<double>(n_flip);
                    if (p_av <= 1e-300) {
                        rem_wait = 0;
                        trials_left = 0;
                        break;
                    } else {
                        const double u_wait = std::generate_canonical<double, 53>(gen);
                        const double p_clamped = std::min(p_av, 1.0 - 1e-16);
                        const double raw_k = 1.0 + std::floor(std::log1p(-u_wait) / std::log1p(-p_clamped));
                        rem_wait = (raw_k > 1e15) ? 1000000000000000LL : std::max<int64_t>(1LL, static_cast<int64_t>(raw_k));
                    }
                }
                if (rem_wait > trials_left) {
                    rem_wait -= trials_left;
                    trials_left = 0;
                } else {
                    trials_left -= static_cast<int>(rem_wait);
                    rem_wait = 0;
                    const double target = std::generate_canonical<double, 53>(gen) * cur_sum_p;
                    int chosen_ci = 0;
                    for (int ci = n_flip - 1; ci >= 0; --ci) {
                        if (cur_probs(ci) > 0.0) {
                            chosen_ci = ci;
                            break;
                        }
                    }
                    double cum = 0.0;
                    for (int ci = 0; ci < n_flip; ++ci) {
                        const double pr = cur_probs(ci);
                        if (pr <= 0.0) continue;
                        cum += pr;
                        if (cum > target) {
                            chosen_ci = ci;
                            break;
                        }
                    }
                    const int b_id = flippable_bonds_[static_cast<size_t>(chosen_ci)];
                    const bool was_gs = (diff_from_gs == 0);
                    u(b_id) = -u(b_id);
                    diff_from_gs += (u(b_id) * u_gs(b_id) < 0.0) ? 1 : -1;
                    const bool now_gs = (diff_from_gs == 0);
                    for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                        const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                        w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                        sum_w -= 2 * static_cast<int>(old_w);
                    }
                    const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                    const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                    const double v_old = M(r_a, r_b);
                    for (int m_c = 0; m_c < 3; ++m_c) {
                        const int c_col = a_cols_[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                        if (c_col >= 0 && c_col != r_b) {
                            const double dlt = -2.0 * v_old * M(r_a, c_col);
                            G(r_b, c_col) += dlt;
                            G(c_col, r_b) += dlt;
                        }
                    }
                    M(r_a, r_b) = -v_old;
                    if (++flips_since_refresh >= 64) {
                        G.noalias() = M.transpose() * M;
                        flips_since_refresh = 0;
                    }
                    if (was_gs) {
                        eps = eps_1flip[static_cast<size_t>(chosen_ci)];
                        log_zf = lzf_gs + dlog_vac(chosen_ci);
                    } else if (now_gs) {
                        eps = eps_gs;
                        log_zf = lzf_gs;
                    } else {
                        solver.compute(G, Eigen::EigenvaluesOnly);
                        ++total_evals;
                        for (int m = 0; m < n_half; ++m) eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                        if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u, M, eps(0)) < -0.5) {
                            eps(0) = -eps(0);
                        }
                        log_zf = eval_log_zf(eps, beta);
                    }
                    if (sw >= n_therm && jump_masks.size() < 500000) jump_masks.push_back(pack_w_mask());
                    if (chosen_ci == saved_return_ci) {
                        cur_probs.swap(saved_probs);
                        std::swap(cur_sum_p, saved_sum_p);
                        has_cached_probs = true;
                    } else {
                        saved_probs = cur_probs;
                        saved_sum_p = cur_sum_p;
                        saved_return_ci = chosen_ci;
                        has_cached_probs = false;
                    }
                }
            }

            if (trials_left > 0) {
                saved_return_ci = -1;
                int flips_in_rem = 0;
                for (int step = 0; step < trials_left; ++step) {
                    const int ci = bond_dist(gen);
                    const int b_id = flippable_bonds_[static_cast<size_t>(ci)];
                    double d_surr = 0.0;
                    const int m_p = static_cast<int>(bond_to_plaqs_[static_cast<size_t>(b_id)].size());
                    if (m_p > 0 && gamma_vac(ci) > 0.0) {
                        int s_e = 0;
                        for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                            s_e += static_cast<int>(w_plaq[static_cast<size_t>(p_id)]);
                        }
                        if (s_e == m_p) {
                            d_surr = -gamma_vac(ci);
                            if (std::log(uni(gen)) >= d_surr) continue;
                        } else if (s_e == -m_p) {
                            d_surr = gamma_vac(ci);
                        }
                    }
                    const int r_a = bonds_[static_cast<size_t>(b_id)].a / 2;
                    const int r_b = bonds_[static_cast<size_t>(b_id)].b / 2;
                    const double v_old = M(r_a, r_b);
                    std::array<std::pair<int, double>, 2> deltas{};
                    int d_cnt = 0;
                    for (int m_c = 0; m_c < 3; ++m_c) {
                        const int c_col = a_cols_[static_cast<size_t>(r_a)][static_cast<size_t>(m_c)];
                        if (c_col >= 0 && c_col != r_b) {
                            const double dlt = -2.0 * v_old * M(r_a, c_col);
                            G(r_b, c_col) += dlt;
                            G(c_col, r_b) += dlt;
                            deltas[static_cast<size_t>(d_cnt++)] = {c_col, dlt};
                        }
                    }
                    M(r_a, r_b) = -v_old;
                    u(b_id) = -u(b_id);
                    solver.compute(G, Eigen::EigenvaluesOnly);
                    ++total_evals;
                    for (int m = 0; m < n_half; ++m) {
                        cand_eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                    }
                    if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u, M, cand_eps(0)) < -0.5) {
                        cand_eps(0) = -cand_eps(0);
                    }
                    const double lzf_new = eval_log_zf(cand_eps, beta);
                    const double log_q2 = (lzf_new - log_zf) - d_surr;
                    if (log_q2 >= 0.0 || std::log(uni(gen)) < log_q2) {
                        eps.swap(cand_eps);
                        log_zf = lzf_new;
                        diff_from_gs += (u(b_id) * u_gs(b_id) < 0.0) ? 1 : -1;
                        for (int p_id : bond_to_plaqs_[static_cast<size_t>(b_id)]) {
                            const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                            w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                            sum_w -= 2 * static_cast<int>(old_w);
                        }
                        if (++flips_since_refresh >= 64) {
                            G.noalias() = M.transpose() * M;
                            flips_since_refresh = 0;
                        }
                        ++flips_in_rem;
                        if (sw >= n_therm && jump_masks.size() < 500000) jump_masks.push_back(pack_w_mask());
                    } else {
                        M(r_a, r_b) = v_old;
                        u(b_id) = -u(b_id);
                        for (int di = 0; di < d_cnt; ++di) {
                            G(r_b, deltas[static_cast<size_t>(di)].first) -= deltas[static_cast<size_t>(di)].second;
                            G(deltas[static_cast<size_t>(di)].first, r_b) -= deltas[static_cast<size_t>(di)].second;
                        }
                    }
                }
                if (allow_bkl && trials_left == n_flip && flips_in_rem == 0) {
                    accel_mode = true;
                    has_cached_probs = false;
                    rem_wait = 0;
                }
            }

            // Symmetric 3D homology-twist proposal once per sweep (zero vison barrier)
            {
                std::uniform_int_distribution<int> hom_dist_ac(0, 6);
                const VectorXd& hm = hom_mults_ac[static_cast<size_t>(hom_dist_ac(gen))];
                VectorXd u_cand = u.cwiseProduct(hm);
                MatrixXd m_cand, g_cand;
                VectorXd eps_cand;
                eval_spec(u_cand, m_cand, g_cand, eps_cand);
                ++total_evals;
                const double lzf_cand = eval_log_zf(eps_cand, beta);
                const double d_hm = lzf_cand - log_zf;
                if (d_hm >= 0.0 || std::log(uni(gen)) < d_hm) {
                    u.swap(u_cand);
                    M.swap(m_cand);
                    G.swap(g_cand);
                    eps.swap(eps_cand);
                    log_zf = lzf_cand;
                    flips_since_refresh = 0;
                    sum_w = 0;
                    for (int p_id = 0; p_id < n_plaq; ++p_id) {
                        int sgn = 1;
                        for (int b_id_p : plaq_bonds_[static_cast<size_t>(p_id)]) {
                            if (u(b_id_p) < 0.0) sgn = -sgn;
                        }
                        w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(sgn);
                        sum_w += sgn;
                    }
                    diff_from_gs = 0;
                    for (int ci_d = 0; ci_d < n_flip; ++ci_d) {
                        const int bid_d = flippable_bonds_[static_cast<size_t>(ci_d)];
                        if (u(bid_d) * u_gs(bid_d) < 0.0) ++diff_from_gs;
                    }
                    has_cached_probs = false;
                    saved_return_ci = -1;
                    rem_wait = 0;
                    if (diff_from_gs > 4) accel_mode = false;
                }
            }

            // Symmetric 2-flippable-bond pair-flip proposals twice per sweep (bridges odd-parity 1-flip barriers)
            if (n_flip >= 2) {
                std::uniform_int_distribution<int> pair_second_dist(0, n_flip - 2);
                for (int pf_it = 0; pf_it < 2; ++pf_it) {
                    const int ci1 = bond_dist(gen);
                    const int ci2_raw = pair_second_dist(gen);
                    const int ci2 = (ci2_raw >= ci1) ? (ci2_raw + 1) : ci2_raw;
                    const int b1 = flippable_bonds_[static_cast<size_t>(ci1)];
                    const int b2 = flippable_bonds_[static_cast<size_t>(ci2)];
                    VectorXd u_cand = u;
                    u_cand(b1) = -u_cand(b1);
                    u_cand(b2) = -u_cand(b2);
                    MatrixXd m_cand, g_cand;
                    VectorXd eps_cand;
                    eval_spec(u_cand, m_cand, g_cand, eps_cand);
                    ++total_evals;
                    const double lzf_cand = eval_log_zf(eps_cand, beta);
                    const double d_pr = lzf_cand - log_zf;
                    if (d_pr >= 0.0 || std::log(uni(gen)) < d_pr) {
                        u.swap(u_cand);
                        M.swap(m_cand);
                        G.swap(g_cand);
                        eps.swap(eps_cand);
                        log_zf = lzf_cand;
                        flips_since_refresh = 0;
                        for (int bf : {b1, b2}) {
                            for (int p_id : bond_to_plaqs_[static_cast<size_t>(bf)]) {
                                const int8_t old_w = w_plaq[static_cast<size_t>(p_id)];
                                w_plaq[static_cast<size_t>(p_id)] = static_cast<int8_t>(-old_w);
                                sum_w -= 2 * static_cast<int>(old_w);
                            }
                        }
                        diff_from_gs = 0;
                        for (int ci_d = 0; ci_d < n_flip; ++ci_d) {
                            const int bid_d = flippable_bonds_[static_cast<size_t>(ci_d)];
                            if (u(bid_d) * u_gs(bid_d) < 0.0) ++diff_from_gs;
                        }
                        has_cached_probs = false;
                        saved_return_ci = -1;
                        rem_wait = 0;
                        if (diff_from_gs > 4) accel_mode = false;
                    }
                }
            }

            if (sw >= n_therm) {
                const int mi = sw - n_therm;
                sweep_masks(mi) = pack_w_mask();
                const double ef = std::get<1>(projected_sector_moments_signed_eps_(eps, beta));
                e_trace(mi) = ef / static_cast<double>(P_);
                w_trace(mi) = static_cast<double>(sum_w) / static_cast<double>(std::max(1, n_plaq));
            }
        }

        Eigen::Array<int64_t, Eigen::Dynamic, 1> jumps_out(static_cast<Eigen::Index>(jump_masks.size()));
        for (size_t i = 0; i < jump_masks.size(); ++i) jumps_out(static_cast<Eigen::Index>(i)) = jump_masks[i];
        return {sweep_masks, e_trace, w_trace, jumps_out, total_evals};
    }

private:
    struct BondInfo {
        int a;
        int b;
        char ch;
        double j;
        int d1;
        int d2;
        int d3;
        int n1;
        int n2;
        int n3;
    };

    void build_lattice() {
        bonds_.clear();
        bonds_.reserve(static_cast<size_t>(6 * n_uc_));
        a_cols_.assign(static_cast<size_t>(P_ / 2), {-1, -1, -1});

        constexpr std::array<std::tuple<int, int, int, int, int, char>, 6> unit_bonds{{
            {0, 1, 0, 0, 0, 'z'},
            {2, 3, 0, 0, 0, 'z'},
            {0, 3, 0, 0, 0, 'x'},
            {0, 3, 1, 0, 0, 'y'},
            {2, 1, 0, 0, 1, 'x'},
            {2, 1, 0, 1, 1, 'y'},
        }};
        auto j_of = [&](char ch) noexcept -> double { return (ch == 'x') ? jx_ : ((ch == 'y') ? jy_ : jz_); };
        auto ci_of = [](char ch) noexcept -> int { return (ch == 'x') ? 0 : ((ch == 'y') ? 1 : 2); };

        for (int n1 = 0; n1 < l1_; ++n1) {
            for (int n2 = 0; n2 < l2_; ++n2) {
                for (int n3 = 0; n3 < l3_; ++n3) {
                    for (const auto& [sa, sb, d1, d2, d3, ch] : unit_bonds) {
                        const int a = site_index(n1, n2, n3, sa);
                        const int b = site_index(n1 + d1, n2 + d2, n3 + d3, sb);
                        bonds_.push_back({a, b, ch, j_of(ch), d1, d2, d3, n1, n2, n3});
                        a_cols_[static_cast<size_t>(a / 2)][static_cast<size_t>(ci_of(ch))] = b / 2;
                    }
                }
            }
        }

        // Build spanning forest on (x, y) bonds only; closing xy bonds + all z bonds form flippable_bonds_
        std::vector<int> parent(static_cast<size_t>(P_));
        std::iota(parent.begin(), parent.end(), 0);
        auto find_root = [&](int x) {
            while (parent[static_cast<size_t>(x)] != x) {
                parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
                x = parent[static_cast<size_t>(x)];
            }
            return x;
        };
        xy_tree_edges_.clear();
        flippable_bonds_.clear();
        for (int b_id = 0; b_id < static_cast<int>(bonds_.size()); ++b_id) {
            const auto& bd = bonds_[static_cast<size_t>(b_id)];
            if (bd.ch == 'z') {
                flippable_bonds_.push_back(b_id);
            } else {
                const int ra = find_root(bd.a);
                const int rb = find_root(bd.b);
                if (ra != rb) {
                    parent[static_cast<size_t>(ra)] = rb;
                    xy_tree_edges_.push_back(b_id);
                } else {
                    flippable_bonds_.push_back(b_id);
                }
            }
        }

        // Build all 4 * l1 * l2 * l3 elementary 10-bond decagonal plaquettes
        constexpr std::array<std::array<std::array<int, 4>, 10>, 4> tmpls{{
            {{{0,0,0,1},{0,0,0,2},{0,0,0,3},{0,0,0,4},{0,0,1,0},{0,0,1,3},{1,0,0,1},{1,0,0,4},{1,0,1,0},{1,0,1,2}}},
            {{{0,0,0,1},{0,0,0,2},{0,0,0,3},{0,0,0,5},{0,1,1,0},{0,1,1,3},{1,0,0,1},{1,0,0,5},{1,1,1,0},{1,1,1,2}}},
            {{{0,0,0,4},{0,0,0,5},{0,0,1,0},{0,0,1,1},{0,0,1,2},{0,0,1,5},{0,1,1,0},{0,1,1,1},{0,1,1,2},{0,1,1,4}}},
            {{{0,0,0,4},{0,0,0,5},{0,0,1,0},{0,0,1,3},{0,1,1,0},{0,1,1,3},{1,0,1,1},{1,0,1,5},{1,1,1,1},{1,1,1,4}}},
        }};
        plaq_bonds_.assign(static_cast<size_t>(4 * n_uc_), {});
        bond_to_plaqs_.assign(bonds_.size(), {});
        int p_id = 0;
        for (int n1 = 0; n1 < l1_; ++n1) {
            for (int n2 = 0; n2 < l2_; ++n2) {
                for (int n3 = 0; n3 < l3_; ++n3) {
                    for (int t = 0; t < 4; ++t) {
                        for (int s = 0; s < 10; ++s) {
                            const int x1 = (n1 + tmpls[static_cast<size_t>(t)][static_cast<size_t>(s)][0]) % l1_;
                            const int x2 = (n2 + tmpls[static_cast<size_t>(t)][static_cast<size_t>(s)][1]) % l2_;
                            const int x3 = (n3 + tmpls[static_cast<size_t>(t)][static_cast<size_t>(s)][2]) % l3_;
                            const int sl = tmpls[static_cast<size_t>(t)][static_cast<size_t>(s)][3];
                            const int b_id = 6 * ((x1 * l2_ + x2) * l3_ + x3) + sl;
                            plaq_bonds_[static_cast<size_t>(p_id)][static_cast<size_t>(s)] = b_id;
                            auto& vec = bond_to_plaqs_[static_cast<size_t>(b_id)];
                            auto it = std::find(vec.begin(), vec.end(), p_id);
                            if (it == vec.end()) {
                                vec.push_back(p_id);
                            } else {
                                vec.erase(it);
                            }
                        }
                        ++p_id;
                    }
                }
            }
        }
    }

    double parity_projection_base_sign_() const {
        const int n_half = P_ / 2;
        auto ch_slot = [](char ch) noexcept -> int { return (ch == 'x') ? 0 : ((ch == 'y') ? 1 : 2); };
        std::vector<int> perm;
        perm.reserve(static_cast<size_t>(4 * P_));
        for (const auto& bd : bonds_) {
            perm.push_back(4 * bd.a + ch_slot(bd.ch));
            perm.push_back(4 * bd.b + ch_slot(bd.ch));
        }
        for (int r = 0; r < n_half; ++r) {
            perm.push_back(4 * (2 * r) + 3);
        }
        for (int r = 0; r < n_half; ++r) {
            perm.push_back(4 * (2 * r + 1) + 3);
        }
        int64_t inv = 0;
        const size_t np = perm.size();
        for (size_t i = 0; i < np; ++i) {
            const int pi = perm[i];
            for (size_t j = i + 1; j < np; ++j) {
                if (pi > perm[j]) ++inv;
            }
        }
        const int64_t pair_interleave = (static_cast<int64_t>(n_half) * static_cast<int64_t>(n_half - 1)) / 2;
        return ((inv + static_cast<int64_t>(n_half) + pair_interleave) & 1LL) ? -1.0 : 1.0;
    }

    static double prod_u_sign_(const VectorXd& u_vec) noexcept {
        int neg = 0;
        for (Eigen::Index i = 0; i < u_vec.size(); ++i) {
            if (u_vec(i) < 0.0) ++neg;
        }
        return (neg & 1) ? -1.0 : 1.0;
    }

    static int det_sign_real_(MatrixXd a) {
        const Eigen::Index n = a.rows();
        if (n == 0 || a.cols() != n) return 0;
        const double scale = a.cwiseAbs().maxCoeff();
        if (scale <= 1.0e-300) return 0;
        int sgn = 1;
        for (Eigen::Index k = 0; k < n; ++k) {
            Eigen::Index kp = k;
            double max_v = std::abs(a(k, k));
            for (Eigen::Index r = k + 1; r < n; ++r) {
                const double v = std::abs(a(r, k));
                if (v > max_v) {
                    max_v = v;
                    kp = r;
                }
            }
            if (max_v <= 1.0e-12 * scale) return 0;
            if (kp != k) {
                a.row(k).swap(a.row(kp));
                sgn = -sgn;
            }
            const double piv = a(k, k);
            if (piv < 0.0) sgn = -sgn;
            if (k + 1 < n) {
                a.col(k).tail(n - k - 1) /= piv;
                a.bottomRightCorner(n - k - 1, n - k - 1).noalias() -=
                    a.col(k).tail(n - k - 1) * a.row(k).tail(n - k - 1);
            }
        }
        return sgn;
    }

    double sector_parity_sign_bipartite_(
        double s0_par,
        const VectorXd& u_vec,
        const MatrixXd& m_mat,
        double ep_min
    ) const {
        if (ep_min <= 1.0e-12) return 0.0;
        const int ds = det_sign_real_(m_mat);
        if (ds == 0) return 0.0;
        return s0_par * prod_u_sign_(u_vec) * static_cast<double>(ds);
    }

    static std::tuple<double, double, double, double> projected_sector_moments_signed_eps_(
        const VectorXd& signed_eps,
        double beta
    ) noexcept {
        const Eigen::Index n_m = signed_eps.size();
        if (n_m == 0) return {0.0, 0.0, 0.0, 0.0};
        const bool want_odd = (signed_eps(0) < 0.0);
        const double ep0 = std::abs(signed_eps(0));
        const double w0 = 2.0 * ep0;
        double e_bcs = -ep0;
        for (Eigen::Index m = 1; m < n_m; ++m) {
            e_bcs -= std::abs(signed_eps(m));
        }

        double e0 = 1.0, e1 = 0.0, e2 = 0.0;
        double o0 = 1.0, o1 = 0.0, o2 = 0.0;
        double log_scale = 0.0;
        const double scale_down = std::ldexp(1.0, -256);
        const double log_up = 256.0 * std::log(2.0);

        for (Eigen::Index m = 1; m < n_m; ++m) {
            const double ep_m = std::max(ep0, std::abs(signed_eps(m)));
            const double wm = 2.0 * ep_m;
            const double sig = wm + w0;
            const double dlt = std::max(0.0, wm - w0);
            const double b_sig = beta * sig;
            const double b_dlt = beta * dlt;
            const double zm = (b_sig > 709.0) ? 0.0 : std::exp(-b_sig);
            const double ym = (b_dlt > 709.0) ? 0.0 : std::exp(-b_dlt);

            double ne0 = e0 + zm * o0;
            double ne1 = e1 + zm * (o1 + sig * o0);
            double ne2 = e2 + zm * (o2 + 2.0 * sig * o1 + sig * sig * o0);

            double no0 = o0 + ym * e0;
            double no1 = o1 + ym * (e1 + dlt * e0);
            double no2 = o2 + ym * (e2 + 2.0 * dlt * e1 + dlt * dlt * e0);

            if (ne0 > 1.0e100 || no0 > 1.0e100) {
                ne0 *= scale_down;
                ne1 *= scale_down;
                ne2 *= scale_down;
                no0 *= scale_down;
                no1 *= scale_down;
                no2 *= scale_down;
                log_scale += log_up;
            }
            e0 = ne0;
            e1 = ne1;
            e2 = ne2;
            o0 = no0;
            o1 = no1;
            o2 = no2;
        }

        double log_z = 0.0, e_mean = 0.0, var_h = 0.0;
        if (want_odd) {
            log_z = -beta * (e_bcs + w0) + log_scale + std::log(std::max(o0, 1.0e-300));
            const double dh_mean = o1 / o0;
            e_mean = (e_bcs + w0) + dh_mean;
            var_h = std::max(0.0, (o2 / o0) - dh_mean * dh_mean);
        } else {
            log_z = -beta * e_bcs + log_scale + std::log(std::max(e0, 1.0e-300));
            const double dh_mean = e1 / e0;
            e_mean = e_bcs + dh_mean;
            var_h = std::max(0.0, (e2 / e0) - dh_mean * dh_mean);
        }
        const double sf = std::max(0.0, log_z + beta * e_mean);
        return {log_z, e_mean, var_h, sf};
    }

    std::pair<VectorXd, std::array<VectorXd, 7>> best_flux_free_twist_and_homology_mults_() const {
        const int n_half = P_ / 2;
        const int n_bonds = static_cast<int>(bonds_.size());
        const double s0_par = parity_projection_base_sign_();
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(n_half);

        // Adjacency on xy_tree_edges_ to gauge-fix all xy tree bonds to +1
        std::vector<std::vector<std::pair<int, int>>> tree_adj(static_cast<size_t>(P_));
        for (int b_id : xy_tree_edges_) {
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].a)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].b, b_id
            );
            tree_adj[static_cast<size_t>(bonds_[static_cast<size_t>(b_id)].b)].emplace_back(
                bonds_[static_cast<size_t>(b_id)].a, b_id
            );
        }

        double best_e0 = 1e300;
        VectorXd best_u = VectorXd::Ones(n_bonds);
        std::array<VectorXd, 7> hom_mults;

        for (int mask = 0; mask < 8; ++mask) {
            const double wx = (mask & 1) ? -1.0 : 1.0;
            const double wy = (mask & 2) ? -1.0 : 1.0;
            const double wz = (mask & 4) ? -1.0 : 1.0;
            VectorXd u_raw = VectorXd::Ones(n_bonds);
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const auto& bd = bonds_[static_cast<size_t>(b_id)];
                if (bd.d1 == 1 && bd.n1 == l1_ - 1) u_raw(b_id) *= wx;
                if (bd.d2 == 1 && bd.n2 == l2_ - 1) u_raw(b_id) *= wy;
                if (bd.d3 == 1 && bd.n3 == l3_ - 1) u_raw(b_id) *= wz;
            }
            // Gauge transform tau_j in {+1, -1} so u_gauged(b_id) == +1 on all xy_tree_edges_
            std::vector<int> tau(static_cast<size_t>(P_), 0);
            for (int q = 0; q < P_; ++q) {
                if (tau[static_cast<size_t>(q)] != 0) continue;
                tau[static_cast<size_t>(q)] = 1;
                std::vector<int> st{q};
                while (!st.empty()) {
                    const int cur = st.back();
                    st.pop_back();
                    for (const auto& [nb, e_id] : tree_adj[static_cast<size_t>(cur)]) {
                        if (tau[static_cast<size_t>(nb)] == 0) {
                            const int sgn = (u_raw(e_id) > 0.0) ? 1 : -1;
                            tau[static_cast<size_t>(nb)] = tau[static_cast<size_t>(cur)] * sgn;
                            st.push_back(nb);
                        }
                    }
                }
            }
            VectorXd u_g(n_bonds);
            MatrixXd M = MatrixXd::Zero(n_half, n_half);
            for (int b_id = 0; b_id < n_bonds; ++b_id) {
                const auto& bd = bonds_[static_cast<size_t>(b_id)];
                u_g(b_id) = u_raw(b_id) * static_cast<double>(tau[static_cast<size_t>(bd.a)] * tau[static_cast<size_t>(bd.b)]);
                M(bd.a / 2, bd.b / 2) += bd.j * u_g(b_id);
            }
            if (mask > 0) {
                hom_mults[static_cast<size_t>(mask - 1)] = u_g;
            }
            MatrixXd G = M.transpose() * M;
            solver.compute(G, Eigen::EigenvaluesOnly);
            VectorXd eps(n_half);
            double e0 = 0.0;
            for (int m = 0; m < n_half; ++m) {
                eps(m) = std::sqrt(std::max(0.0, solver.eigenvalues()(m)));
                e0 -= eps(m);
            }
            if (n_half > 0 && sector_parity_sign_bipartite_(s0_par, u_g, M, eps(0)) < -0.5) {
                e0 += 2.0 * eps(0);
            }
            if (e0 < best_e0) {
                best_e0 = e0;
                best_u = u_g;
            }
        }
        return {best_u, hom_mults};
    }

    VectorXd best_flux_free_twist_gauge_fixed() const {
        return best_flux_free_twist_and_homology_mults_().first;
    }

    int l1_;
    int l2_;
    int l3_;
    int n_uc_;
    int P_;
    double jx_;
    double jy_;
    double jz_;
    std::vector<BondInfo> bonds_;
    std::vector<std::array<int, 3>> a_cols_;
    std::vector<int> xy_tree_edges_;
    std::vector<int> flippable_bonds_;
    std::vector<std::array<int, 10>> plaq_bonds_;
    std::vector<std::vector<int>> bond_to_plaqs_;
};

}  // namespace equipoise
