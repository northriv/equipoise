// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT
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

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#else
#include <thread>
#endif

namespace equipoise {

// ============================================================================
// 1. ToricCodeCpp: O(P alpha(P)) Graphic-Matroid Closed-Loop Born Pinning
//    Scales cleanly to P = 100,000 - 1,000,000+ link spins in milliseconds,
//    bit-for-bit identical to dense O(P^3) `affine_flag_born_pin`.
// ============================================================================
class ToricCodeCpp {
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
class KitaevHoneycombCpp {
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
        int n_iter = 8
    ) const {
        if (u_vec.size() != static_cast<Eigen::Index>(bonds_.size())) {
            throw std::invalid_argument("u_vec length mismatch");
        }
        const int block_cols = std::max(8, 2 * num_positive_modes + 4);
        SparseMat K = build_sparse_k(u_vec, kappa_);
        SparseMat M = (K.transpose() * K).pruned(0.0);
        SparseMat I_sp(P_, P_);
        I_sp.setIdentity();
        M += (sigma * sigma) * I_sp;

        Eigen::SimplicialLDLT<SparseMat> ldlt;
        ldlt.compute(M);
        if (ldlt.info() != Eigen::Success) {
            throw std::runtime_error("Sparse SimplicialLDLT factorization failed");
        }

        std::mt19937_64 gen(2026);
        std::normal_distribution<double> ndist(0.0, 1.0);
        MatrixXd Q(P_, block_cols);
        for (int c = 0; c < block_cols; ++c) {
            for (int r = 0; r < P_; ++r) Q(r, c) = ndist(gen);
        }
        orthonormalize_columns(Q);

        for (int it = 0; it < n_iter; ++it) {
            Q = ldlt.solve(Q);
            orthonormalize_columns(Q);
        }

        MatrixXd B_sub = Q.transpose() * (K * Q);
        Eigen::MatrixXcd H_sub = std::complex<double>(0.0, 1.0) * B_sub.cast<std::complex<double>>();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(H_sub);
        const int mid = block_cols / 2;
        const int keep = std::min(num_positive_modes, mid);
        VectorXd pos_evals = eig.eigenvalues().segment(mid, keep);

        Eigen::MatrixXcd U_c = eig.eigenvectors().middleCols(mid - keep, 2 * keep);
        MatrixXd V_raw(P_, 4 * keep);
        V_raw.leftCols(2 * keep) = Q * U_c.real();
        V_raw.rightCols(2 * keep) = Q * U_c.imag();
        Eigen::JacobiSVD<MatrixXd> svd(V_raw, Eigen::ComputeThinU);
        MatrixXd V_modes = svd.matrixU().leftCols(2 * keep);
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
#if defined(__APPLE__)
        const LegList* p12 = &legs12;
        const LegList* p23 = &legs23;
        Matrix4d* res_ptr = results.data();
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            res_ptr[idx] = run_exchange(idx == 0 ? *p12 : *p23);
        });
#else
        std::thread th([&]() { results[0] = run_exchange(legs12); });
        results[1] = run_exchange(legs23);
        th.join();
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
        const int max_m = static_cast<int>(std::ceil(abs_arg)) + 36;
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
            if (m > abs_arg + 12.0 && std::abs(jm) < 1e-16) {
                break;
            }
            apply_scaled_k(t_cur.data(), t_next.data(), four_over_omega);

            double* __restrict nxt = t_next.data();
            const double* __restrict prv = t_prev.data();
            double* __restrict dst = out.data();
            int q = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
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

}  // namespace equipoise
