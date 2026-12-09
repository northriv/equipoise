// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// kondo_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for:
//   1. 1D Kondo-Heisenberg Lattice Model (`KondoLatticeCpp`, P = 3*L hybrid qubits):
//      - Canonical (N_c, 2*S_tot^z) block-decomposed real-symmetric Lanczos ED
//        (dim <= 800,000, up to L = 8 unit cells / P = 24 qubits in 8^8 = 16,777,216 space),
//        supporting integer & half-integer S_tot^z, exact <S_tot^2>, spin & charge gaps,
//        Doniach <s_c . S_f> vs <S_{f,i} . S_{f,i+1}>, S_ff(q), and <S_{tot,R}^2>.
//      - Bond-selective (12, 4, 4) Z_2^F-preserving Hybrid Fermion-Spin CAMPS & DMRG
//        with lock-free kamestm cooperative multi-trial & parameter-scan execution.
//   2. 1D Periodic Anderson Model (`PeriodicAndersonCpp`, 2*L orbitals, P = 4*L modes):
//      - Canonical (N_up, N_dn) BLAS dgemm Kronecker Lanczos ED (dim <= 860,000, up to
//        L = 6 unit cells / P = 24 modes) + reorthogonalized tridiagonal Lanczos
//        orbital-resolved retarded spectral functions A_c(omega), A_f(omega).
//      - 12-coset Z_2^F & 4-coset U(1)_N Fermionic CAMPS / DMRG + kamestm scans.
#pragma once

#include <bit>
#include <limits>
#include <numeric>
#include <thread>

#include "impurity_eigen.hpp"

namespace equipoise {

// ============================================================================
// 1. Bond-Selective (4, 4) Hybrid Fermion-Spin Clifford Cosets (FS & SF bonds)
// ============================================================================
inline const std::pair<std::vector<Cl2CosetCpp>, std::vector<Cl2CosetCpp>>&
get_cl2_hybrid_fermion_spin_coset_pair_cpp() {
    static const std::unique_ptr<std::pair<std::vector<Cl2CosetCpp>, std::vector<Cl2CosetCpp>>> instance = []() {
        using cd = std::complex<double>;
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        auto gate_u4 = [inv_s2](const CliffordGateOp& g) -> Eigen::Matrix4cd {
            Eigen::Matrix2cd h1, s1, x1, i1;
            h1 << cd(inv_s2, 0), cd(inv_s2, 0), cd(inv_s2, 0), cd(-inv_s2, 0);
            s1 << cd(1, 0), cd(0, 0), cd(0, 0), cd(0, 1);
            x1 << cd(0, 0), cd(1, 0), cd(1, 0), cd(0, 0);
            i1 = Eigen::Matrix2cd::Identity();
            Eigen::Matrix4cd out = Eigen::Matrix4cd::Zero();
            if (g.op == 0 || g.op == 1 || g.op == 3) {
                const Eigen::Matrix2cd& m1 = (g.op == 0) ? h1 : ((g.op == 1) ? s1 : x1);
                const Eigen::Matrix2cd& a = (g.q0 == 0) ? m1 : i1;
                const Eigen::Matrix2cd& b = (g.q0 == 1) ? m1 : i1;
                for (int r = 0; r < 2; ++r) {
                    for (int c = 0; c < 2; ++c) {
                        out.block<2, 2>(2 * r, 2 * c) = a(r, c) * b;
                    }
                }
                return out;
            }
            if (g.op == 6 && g.q0 == 0 && g.q1 == 1) {
                out(0, 0) = 1.0;
                out(1, 1) = 1.0;
                out(2, 3) = 1.0;
                out(3, 2) = 1.0;
                return out;
            }
            out(0, 0) = 1.0;
            out(1, 3) = 1.0;
            out(2, 2) = 1.0;
            out(3, 1) = 1.0;
            return out;
        };

        auto symp_key = [](const std::vector<CliffordGateOp>& seq) -> uint16_t {
            BitPackedPauliSumCpp tab(2);
            tab.add_term(1.0, {{0, 1}});
            tab.add_term(1.0, {{1, 1}});
            tab.add_term(1.0, {{0, 2}});
            tab.add_term(1.0, {{1, 2}});
            tab.conjugate_gates_in_place(seq, true);
            uint16_t key = 0;
            int bit = 0;
            for (int r = 0; r < 4; ++r) {
                for (int q = 0; q < 2; ++q) {
                    if ((tab.x_words[r][0] >> q) & 1ULL) key |= (uint16_t{1} << bit);
                    ++bit;
                }
                for (int q = 0; q < 2; ++q) {
                    if ((tab.z_words[r][0] >> q) & 1ULL) key |= (uint16_t{1} << bit);
                    ++bit;
                }
            }
            return key;
        };

        auto mul_f2_4 = [](uint16_t a, uint16_t b) -> uint16_t {
            uint16_t c = 0;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    int acc = 0;
                    for (int k = 0; k < 4; ++k) {
                        acc ^= ((a >> (4 * i + k)) & 1) & ((b >> (4 * k + j)) & 1);
                    }
                    if (acc) c |= (uint16_t{1} << (4 * i + j));
                }
            }
            return c;
        };

        const std::vector<CliffordGateOp> all_gens = {
            {0, 0, -1}, {1, 0, -1}, {0, 1, -1}, {1, 1, -1}, {6, 0, 1}, {6, 1, 0}
        };
        const uint16_t id_k = symp_key({});
        struct Node {
            std::vector<CliffordGateOp> seq;
            Eigen::Matrix4cd u;
        };
        std::vector<uint16_t> bfs_keys = {id_k};
        std::vector<Node> bfs_nodes = {{{}, Eigen::Matrix4cd::Identity()}};
        std::set<uint16_t> seen = {id_k};
        for (size_t h = 0; h < bfs_keys.size(); ++h) {
            auto cur_seq = bfs_nodes[h].seq;
            Eigen::Matrix4cd cur_u = bfs_nodes[h].u;
            for (const auto& g : all_gens) {
                auto nxt_seq = cur_seq;
                nxt_seq.push_back(g);
                uint16_t nk = symp_key(nxt_seq);
                if (seen.insert(nk).second) {
                    bfs_keys.push_back(nk);
                    bfs_nodes.push_back({std::move(nxt_seq), cur_u * gate_u4(g)});
                }
            }
        }

        auto build_for_fermion_qubit = [&](int q_f) -> std::vector<Cl2CosetCpp> {
            // Row 2 is Z0 (target 0b0100 = 0x4), Row 3 is Z1 (target 0b1000 = 0x8)
            const int shift_row = (q_f == 0) ? 8 : 12;
            const uint16_t target_row = (q_f == 0) ? 0x4U : 0x8U;
            Eigen::Matrix4cd z_mat = Eigen::Matrix4cd::Zero();
            if (q_f == 0) {
                z_mat(0, 0) = 1.0; z_mat(1, 1) = 1.0; z_mat(2, 2) = -1.0; z_mat(3, 3) = -1.0;
            } else {
                z_mat(0, 0) = 1.0; z_mat(1, 1) = -1.0; z_mat(2, 2) = 1.0; z_mat(3, 3) = -1.0;
            }
            const CliffordGateOp flip_g = {3, q_f, -1};
            const Eigen::Matrix4cd flip_u = gate_u4(flip_g);

            std::vector<size_t> stab_idx;
            std::set<uint16_t> loc_sub;
            for (size_t idx = 0; idx < bfs_keys.size(); ++idx) {
                const uint16_t k = bfs_keys[idx];
                if (((k >> shift_row) & 0xFU) != target_row) continue;
                stab_idx.push_back(idx);
                // Local check: off-diagonal 2x2 blocks between qubit 0 and qubit 1 must vanish
                // Rows: 0=X0, 1=X1, 2=Z0, 3=Z1; Cols: bit0=x0, bit1=x1, bit2=z0, bit3=z1
                const uint16_t r0 = k & 0xFU, r1 = (k >> 4) & 0xFU, r2 = (k >> 8) & 0xFU, r3 = (k >> 12) & 0xFU;
                const bool is_loc = ((r0 & 0xAU) == 0) && ((r2 & 0xAU) == 0) && ((r1 & 0x5U) == 0) && ((r3 & 0x5U) == 0);
                if (is_loc) loc_sub.insert(k);
            }
            if (stab_idx.size() != 48 || loc_sub.size() != 12) {
                throw std::runtime_error("Hybrid fermion-spin Clifford stabilizer enumeration mismatch");
            }

            std::vector<Cl2CosetCpp> cosets;
            std::set<uint16_t> visited;
            for (size_t idx : stab_idx) {
                const uint16_t k = bfs_keys[idx];
                uint16_t canon = 0xFFFFU;
                for (uint16_t lk : loc_sub) canon = std::min(canon, mul_f2_4(k, lk));
                if (!visited.insert(canon).second) continue;
                auto seq = bfs_nodes[idx].seq;
                Eigen::Matrix4cd u = bfs_nodes[idx].u;
                if ((u.adjoint() * z_mat * u - z_mat).norm() > 1e-10) {
                    seq.push_back(flip_g);
                    u = u * flip_u;
                }
                if ((u.adjoint() * z_mat * u - z_mat).norm() > 1e-10) {
                    throw std::runtime_error("Hybrid Clifford coset failed strict +Z_fermion preservation");
                }
                cosets.push_back({std::move(seq), u.adjoint()});
            }
            if (cosets.size() != 4) {
                throw std::runtime_error("Expected 4 hybrid fermion-spin Clifford cosets");
            }
            return cosets;
        };

        auto out = std::make_unique<std::pair<std::vector<Cl2CosetCpp>, std::vector<Cl2CosetCpp>>>();
        out->first = build_for_fermion_qubit(0);   // FS: (c_{i,dn}, f_i)
        out->second = build_for_fermion_qubit(1);  // SF: (f_i, c_{i+1,up})
        return out;
    }();
    return *instance;
}

// Shared real-symmetric reorthogonalized Lanczos helper for KondoLatticeCpp & PeriodicAndersonCpp
template <typename MatVecFn>
inline std::tuple<Eigen::VectorXd, Eigen::MatrixXd, int> reorth_real_lanczos_lowest_cpp(
    MatVecFn&& matvec,
    int64_t dim64,
    int num_eigs,
    int max_iter,
    double tol,
    uint64_t seed
) {
    if (dim64 <= 0) {
        throw std::invalid_argument("Sector dimension must be positive");
    }
    const int dim = static_cast<int>(dim64);
    const int k_req = std::min(std::max(1, num_eigs), dim);

    if (dim <= 512) {
        Eigen::MatrixXd h_mat(dim, dim);
        Eigen::VectorXd e_col = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd w_col(dim);
        for (int c = 0; c < dim; ++c) {
            e_col(c) = 1.0;
            matvec(e_col, w_col);
            h_mat.col(c) = w_col;
            e_col(c) = 0.0;
        }
        h_mat = 0.5 * (h_mat + h_mat.transpose().eval());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h_mat);
        return {es.eigenvalues().head(k_req), es.eigenvectors().leftCols(k_req), dim};
    }

    const int m_steps = std::min(std::max(max_iter, 24), dim);
    Eigen::MatrixXd V(dim, m_steps);
    std::vector<double> alphas(static_cast<size_t>(m_steps), 0.0);
    std::vector<double> betas(static_cast<size_t>(m_steps), 0.0);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < dim; ++i) V(i, 0) = nd(rng);
    V.col(0).normalize();

    Eigen::VectorXd w(dim);
    double prev_e0 = std::numeric_limits<double>::infinity();
    double prev_e1 = std::numeric_limits<double>::infinity();
    int k_used = m_steps;

    auto run_h_lanczos = current_thread_run_handle();
    for (int j = 0; j < m_steps; ++j) {
        if ((j & 3) == 0 && run_h_lanczos) {
            run_h_lanczos->check_or_throw_stopped();
        }
        matvec(V.col(j), w);
        if (j > 0) {
            w.noalias() -= betas[static_cast<size_t>(j - 1)] * V.col(j - 1);
        }
        const double aj = V.col(j).dot(w);
        alphas[static_cast<size_t>(j)] = aj;
        w.noalias() -= aj * V.col(j);
        if (j > 0) {
            Eigen::VectorXd ov = V.leftCols(j + 1).transpose() * w;
            w.noalias() -= V.leftCols(j + 1) * ov;
            Eigen::VectorXd ov2 = V.leftCols(j + 1).transpose() * w;
            w.noalias() -= V.leftCols(j + 1) * ov2;
        }
        const double bj = w.norm();

        if (bj < 1e-12) {
            if (j + 1 < k_req && j + 1 < m_steps) {
                Eigen::VectorXd v_new(dim);
                for (int i = 0; i < dim; ++i) v_new(i) = nd(rng);
                v_new.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).transpose() * v_new);
                v_new.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).transpose() * v_new);
                const double nn = v_new.norm();
                if (nn > 1e-12) {
                    betas[static_cast<size_t>(j)] = 0.0;
                    V.col(j + 1) = v_new / nn;
                    continue;
                }
            }
            k_used = j + 1;
            break;
        }

        if ((j >= std::max(16, k_req + 4) && (j % 5 == 0)) || j == m_steps - 1) {
            Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
            for (int r = 0; r <= j; ++r) tm(r, r) = alphas[static_cast<size_t>(r)];
            for (int r = 0; r < j; ++r) {
                tm(r, r + 1) = betas[static_cast<size_t>(r)];
                tm(r + 1, r) = betas[static_cast<size_t>(r)];
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
            const double ce0 = ts.eigenvalues()(0);
            const double ce1 = (k_req >= 2 && j + 1 >= 2) ? ts.eigenvalues()(1) : ce0;
            const double r0 = bj * std::abs(ts.eigenvectors()(j, 0));
            const double r1 = (k_req >= 2 && j + 1 >= 2) ? (bj * std::abs(ts.eigenvectors()(j, 1))) : 0.0;
            if (run_h_lanczos) {
                run_h_lanczos->publish_krylov_iter("krylov_lanczos", dim64, j + 1, m_steps, ce0, 1.0, std::max(r0, r1));
            }
            if ((std::max(r0, r1) < tol && std::abs(ce0 - prev_e0) < tol && std::abs(ce1 - prev_e1) < tol) ||
                j == m_steps - 1) {
                k_used = j + 1;
                break;
            }
            prev_e0 = ce0;
            prev_e1 = ce1;
        }

        if (j + 1 < m_steps) {
            betas[static_cast<size_t>(j)] = bj;
            V.col(j + 1) = w / bj;
        }
    }

    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
    for (int r = 0; r < k_used; ++r) tm(r, r) = alphas[static_cast<size_t>(r)];
    for (int r = 0; r < k_used - 1; ++r) {
        tm(r, r + 1) = betas[static_cast<size_t>(r)];
        tm(r + 1, r) = betas[static_cast<size_t>(r)];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
    const int k_out = std::min(k_req, k_used);
    Eigen::MatrixXd evecs = V.leftCols(k_used) * ts.eigenvectors().leftCols(k_out);
    for (int c = 0; c < k_out; ++c) {
        const double nrm = evecs.col(c).norm();
        if (nrm > 0.0) evecs.col(c) /= nrm;
    }
    return {ts.eigenvalues().head(k_out), std::move(evecs), k_used};
}

// ============================================================================
// 2. KondoLatticeCpp — 1D Kondo-Heisenberg Lattice Engine
// ============================================================================
struct KondoLatticeObservablesCpp {
    int n_sites = 4;
    int num_qubits = 12;
    bool periodic = false;
    double t = 1.0;
    double J_K = 2.0;
    double J_H = 0.0;
    double U_c = 0.0;
    double hz = 0.0;
    int n_elec = 4;
    int two_sz = 0;
    int64_t sector_dimension = 0;
    int lanczos_iterations = 0;

    double energy = 0.0;
    double energy_per_cell = 0.0;
    double energy_per_spin = 0.0;
    double penalized_energy = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double first_excited_energy = std::numeric_limits<double>::quiet_NaN();
    double intra_sector_gap = std::numeric_limits<double>::quiet_NaN();
    double spin_gap = std::numeric_limits<double>::quiet_NaN();
    double charge_gap = std::numeric_limits<double>::quiet_NaN();
    double half_cut_entropy = 0.0;

    std::string method = "ed";
    int chi_max = 0;
    int n_sweeps = 0;
    double penalty_weight = 0.0;
    double measured_n_elec = 0.0;
    double measured_two_sz = 0.0;
    double fermion_parity_expectation = 1.0;
    Eigen::VectorXd mps_bond_entropies;
    double mean_intra_cell_ff_entropy = 0.0;
    double mean_intra_cell_fs_entropy = 0.0;
    double mean_inter_cell_sf_entropy = 0.0;
    double mps_max_entropy = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;

    Eigen::VectorXd conduction_density_profile;
    Eigen::VectorXd conduction_double_occupancy_profile;
    Eigen::VectorXd conduction_sz_profile;
    Eigen::VectorXd f_spin_sz_profile;
    Eigen::MatrixXd c_ff_matrix;
    Eigen::MatrixXd c_cc_matrix;
    Eigen::MatrixXd c_cf_matrix;
    Eigen::MatrixXd conduction_one_rdm;
    double elapsed_s = 0.0;
};

class KondoLatticeCpp {
public:
    static constexpr int64_t kMaxKondoSectorEdDim = 800000;
    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;

    struct KondoIncumbentState : public CampsStmIncumbentBase {
        double penalized_energy = std::numeric_limits<double>::infinity();
        KondoLatticeObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    KondoLatticeCpp(
        int n_sites = 4,
        bool periodic = false,
        double t = 1.0,
        double J_K = 2.0,
        double J_H = 0.0,
        double U_c = 0.0,
        double hz = 0.0,
        int n_elec = -1,
        int two_sz = 999999
    )
        : n_sites_(n_sites),
          periodic_(periodic),
          P_(3 * n_sites),
          t_(t),
          J_K_(J_K),
          J_H_(J_H),
          U_c_(U_c),
          hz_(hz) {
        if (n_sites_ < 2 || P_ > 256) {
            throw std::invalid_argument("KondoLatticeCpp requires 2 <= n_sites <= 85");
        }
        n_elec_ = (n_elec >= 0) ? n_elec : n_sites_;
        if (n_elec_ < 0 || n_elec_ > 2 * n_sites_) {
            throw std::invalid_argument("n_elec out of range [0, 2*n_sites]");
        }
        const int par_req = (n_sites_ + n_elec_) & 1;
        if (two_sz == 999999) {
            two_sz_ = par_req ? 1 : 0;
        } else {
            two_sz_ = two_sz;
        }
        const int max_tsz = n_sites_ + std::min(n_elec_, 2 * n_sites_ - n_elec_);
        if (((two_sz_ & 1) != par_req) || std::abs(two_sz_) > max_tsz) {
            throw std::invalid_argument("Incompatible two_sz for (n_sites, n_elec)");
        }
        for (int i = 0; i < n_sites_ - 1; ++i) bonds_.emplace_back(i, i + 1);
        if (periodic_ && n_sites_ > 2) bonds_.emplace_back(n_sites_ - 1, 0);
        sector_dim_ = sector_dim_for_(n_elec_, two_sz_);
    }

    int n_sites() const noexcept { return n_sites_; }
    bool periodic() const noexcept { return periodic_; }
    int num_qubits() const noexcept { return P_; }
    int n_elec() const noexcept { return n_elec_; }
    int two_sz() const noexcept { return two_sz_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }

    KondoLatticeObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        bool compute_charge_gap = true,
        int max_iter = 160,
        double tol = 1e-11,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        if (sector_dim_ <= 0 || sector_dim_ > kMaxKondoSectorEdDim) {
            throw std::invalid_argument("KondoLatticeCpp sector dimension exceeds 800,000 limit");
        }

        SectorArena arena = build_sector_arena_(n_elec_, two_sz_);
        auto [evals, evecs, iters] = reorth_real_lanczos_lowest_cpp(
            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                apply_arena_matvec_(arena, vin, vout);
            },
            arena.total_dim,
            compute_gap ? 2 : 1,
            max_iter,
            tol,
            seed
        );

        KondoLatticeObservablesCpp obs;
        obs.n_sites = n_sites_;
        obs.num_qubits = P_;
        obs.periodic = periodic_;
        obs.t = t_;
        obs.J_K = J_K_;
        obs.J_H = J_H_;
        obs.U_c = U_c_;
        obs.hz = hz_;
        obs.n_elec = n_elec_;
        obs.two_sz = two_sz_;
        obs.sector_dimension = sector_dim_;
        obs.lanczos_iterations = iters;
        obs.energy = evals(0);
        obs.energy_per_cell = obs.energy / static_cast<double>(n_sites_);
        obs.energy_per_spin = obs.energy / static_cast<double>(P_);
        obs.energy_variance = 0.0;
        if (evals.size() >= 2) {
            obs.first_excited_energy = evals(1);
            obs.intra_sector_gap = evals(1) - evals(0);
        }

        const int max_tsz = n_sites_ + std::min(n_elec_, 2 * n_sites_ - n_elec_);
        if (compute_gap && std::abs(hz_) < 1e-14 && std::abs(two_sz_) + 2 <= max_tsz) {
            const int tsz_sp = std::abs(two_sz_) + 2;
            const int64_t d_sp = sector_dim_for_(n_elec_, tsz_sp);
            if (d_sp > 0 && d_sp <= kMaxKondoSectorEdDim) {
                SectorArena ar_sp = build_sector_arena_(n_elec_, tsz_sp);
                auto [ev_sp, _, __] = reorth_real_lanczos_lowest_cpp(
                    [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                        apply_arena_matvec_(ar_sp, vin, vout);
                    },
                    ar_sp.total_dim, 1, max_iter, tol, seed + 17ULL
                );
                obs.spin_gap = ev_sp(0) - obs.energy;
            }
        }

        if (compute_charge_gap && n_elec_ >= 1 && n_elec_ <= 2 * n_sites_ - 1 && std::abs(hz_) < 1e-14) {
            const int tsz_pm = ((n_sites_ + n_elec_ + 1) & 1) ? 1 : 0;
            const int64_t dp = sector_dim_for_(n_elec_ + 1, tsz_pm);
            const int64_t dm = sector_dim_for_(n_elec_ - 1, tsz_pm);
            if (dp > 0 && dp <= kMaxKondoSectorEdDim && dm > 0 && dm <= kMaxKondoSectorEdDim) {
                SectorArena ar_p = build_sector_arena_(n_elec_ + 1, tsz_pm);
                SectorArena ar_m = build_sector_arena_(n_elec_ - 1, tsz_pm);
                auto [ev_p, _, __] = reorth_real_lanczos_lowest_cpp(
                    [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                        apply_arena_matvec_(ar_p, vin, vout);
                    },
                    ar_p.total_dim, 1, max_iter, tol, seed + 31ULL
                );
                auto [ev_m, ___, ____] = reorth_real_lanczos_lowest_cpp(
                    [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                        apply_arena_matvec_(ar_m, vin, vout);
                    },
                    ar_m.total_dim, 1, max_iter, tol, seed + 47ULL
                );
                obs.charge_gap = ev_p(0) + ev_m(0) - 2.0 * obs.energy;
            }
        }

        evaluate_ed_observables_(arena, evecs.col(0), obs);
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    KondoLatticeObservablesCpp run_camps(
        const std::string& method = "camps",
        int chi_max = 24,
        int n_sweeps = 8,
        double penalty_weight = -1.0,
        bool compute_variance = true,
        uint64_t seed = 42ULL,
        int n_trials = 2
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        const bool use_clifford = (method != "mps" && method != "dmrg");
        const double lam = (penalty_weight > 0.0)
                               ? penalty_weight
                               : std::max(6.0, 2.5 * (std::abs(t_) + std::abs(J_K_) + std::abs(J_H_) + std::abs(U_c_)));

        BitPackedPauliSumCpp h_phys(P_), h_pen(P_);
        double c_phys = 0.0, c_pen = 0.0;
        build_pauli_hamiltonian_(0.0, h_phys, c_phys);
        build_pauli_hamiltonian_(lam, h_pen, c_pen);

        const int nt = std::max(1, n_trials);
        std::vector<KondoIncumbentState> trials(static_cast<size_t>(nt));
        const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
        const int nw = std::min(nt, static_cast<int>(std::min(hw, 16U)));
        std::atomic<int> nxt{0};
        auto worker = [&]() {
            while (true) {
                const int tr = nxt.fetch_add(1, std::memory_order_relaxed);
                if (tr >= nt) break;
                run_single_trial_(
                    h_phys, c_phys, h_pen, c_pen, lam, use_clifford, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr), nullptr, &trials[static_cast<size_t>(tr)], false
                );
            }
        };
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        } else {
            worker();
        }

        size_t best_i = 0;
        for (size_t i = 1; i < trials.size(); ++i) {
            if (trials[i].penalized_energy < trials[best_i].penalized_energy) best_i = i;
        }
        auto& winner = trials[best_i];
        if (compute_variance && P_ <= 30 && h_phys.num_terms <= 240) {
            finalize_variance_(h_phys, c_phys, winner);
        }
        winner.obs.method = use_clifford ? "camps" : "mps";
        winner.obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(winner.obs);
    }

    static std::tuple<std::vector<KondoLatticeObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int n_sites,
        bool periodic,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_t = 1.0,
        double base_J_K = 2.0,
        double base_J_H = 0.0,
        double base_U_c = 0.0,
        double base_hz = 0.0,
        int n_elec = -1,
        int two_sz = 999999,
        int chi_max = 24,
        int n_sweeps = 8,
        bool use_clifford = true,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        uint64_t seed = 42ULL
    ) {
        using NodeT = CampsFieldStmNode;
        using Shot = Transactional::Snapshot<NodeT>;
        using Tr = Transactional::Transaction<NodeT>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts < 1) return {{}, 0, 0, 0.0};
        const int nt = std::max(1, n_trials);

        struct ScanModelItem {
            std::unique_ptr<KondoLatticeCpp> model;
            BitPackedPauliSumCpp h_phys;
            BitPackedPauliSumCpp h_pen;
            double c_phys = 0.0;
            double c_pen = 0.0;
            double lam = 6.0;
            explicit ScanModelItem(int p) : h_phys(p), h_pen(p) {}
        };
        std::vector<ScanModelItem> items;
        items.reserve(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double tv = base_t, jkv = base_J_K, jhv = base_J_H, ucv = base_U_c, hzv = base_hz;
            const double pv = values(i);
            if (param_name == "J_K") jkv = pv;
            else if (param_name == "J_H") jhv = pv;
            else if (param_name == "U_c") ucv = pv;
            else if (param_name == "t") tv = pv;
            else if (param_name == "hz") hzv = pv;
            else throw std::invalid_argument("Unsupported KondoLatticeCpp scan parameter: " + param_name);

            ScanModelItem it(3 * n_sites);
            it.model = std::make_unique<KondoLatticeCpp>(n_sites, periodic, tv, jkv, jhv, ucv, hzv, n_elec, two_sz);
            it.lam = std::max(6.0, 2.5 * (std::abs(tv) + std::abs(jkv) + std::abs(jhv) + std::abs(ucv)));
            it.model->build_pauli_hamiltonian_(0.0, it.h_phys, it.c_phys);
            it.model->build_pauli_hamiltonian_(it.lam, it.h_pen, it.c_pen);
            items.push_back(std::move(it));
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        const int total_tasks = n_pts * nt;
        auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
        for (int i = 0; i < n_pts; ++i) {
            for (int tr = 0; tr < nt; ++tr) {
                task_q->push((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(tr));
            }
        }
        const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
        const int nw = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));
        auto done_tasks = std::make_shared<std::atomic<int>>(0);
        auto run_h = current_thread_run_handle();
        const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_tasks + total_coop_tasks;
        if (run_h) {
            run_h->attach_camps_scan(param_name, values, static_cast<double>(3 * n_sites), stm_nodes, grand_total);
            run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
        }

        auto phase1 = [&]() {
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
                const auto& it = items[static_cast<size_t>(i)];
                local_shared_ptr<KondoIncumbentState> cand(new KondoIncumbentState());
                it.model->run_single_trial_(
                    it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, use_clifford, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(i),
                    nullptr, cand.get(), false
                );
                cand->physical_energy = cand->obs.energy;
                cand->half_cut_entropy = cand->obs.half_cut_entropy;
                cand->max_entropy = cand->obs.mps_max_entropy;
                cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                cand->disentangle_moves = cand->obs.disentangle_moves;
                if (run_h && run_h->stop_requested()) break;
                stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                    auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                    pl.generation += 1;
                    return true;
                });
                done_tasks->fetch_add(1, std::memory_order_release);
            }
        };
        {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(phase1);
            phase1();
            for (auto& th : pool) th.join();
        }
        if (run_h) run_h->check_or_throw_stopped();

        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(3, n_sweeps / 2);
            for (int rd = 0; rd < coop_rounds; ++rd) {
                std::vector<uint64_t> ctoks;
                for (int i = 0; i < n_pts; ++i) {
                    if (i > 0) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                    if (i + 1 < n_pts) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                }
                const int ccnt = static_cast<int>(ctoks.size());
                auto cq = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                for (uint64_t ct : ctoks) cq->push(ct);
                auto done_c = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_tasks + rd * ccnt, done_c, grand_total);
                }
                const int nwc = std::min(ccnt, static_cast<int>(std::min(hw, 24U)));
                auto cworker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_c->load(std::memory_order_acquire) < ccnt) {
                        const uint64_t tok = cq->atomicPopAny();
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
                            const auto* nb_st = static_cast<const KondoIncumbentState*>(nb_base.get());
                            const auto& it = items[static_cast<size_t>(i)];
                            local_shared_ptr<KondoIncumbentState> cand(new KondoIncumbentState());
                            it.model->run_single_trial_(
                                it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, use_clifford, chi_max, warm_sweeps,
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1)),
                                nb_st, cand.get(), false
                            );
                            cand->physical_energy = cand->obs.energy;
                            cand->half_cut_entropy = cand->obs.half_cut_entropy;
                            cand->max_entropy = cand->obs.mps_max_entropy;
                            cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                            cand->disentangle_moves = cand->obs.disentangle_moves;
                            if (run_h && run_h->stop_requested()) break;
                            stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                                if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                                pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                pl.generation += 1;
                                pl.coop_improvements += 1;
                                return true;
                            });
                        }
                        done_c->fetch_add(1, std::memory_order_release);
                    }
                };
                std::vector<std::thread> pool;
                for (int w = 1; w < nwc; ++w) pool.emplace_back(cworker);
                cworker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }

        std::vector<KondoLatticeObservablesCpp> out(static_cast<size_t>(n_pts));
        int64_t total_commits = 0, total_coop = 0;
        std::vector<KondoIncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<KondoIncumbentState*>(
                static_cast<const KondoIncumbentState*>(pl.incumbent.get())
            );
        }
        if (compute_variance && 3 * n_sites <= 30) {
            for (int i = 0; i < n_pts; ++i) {
                const auto& it = items[static_cast<size_t>(i)];
                if (it.h_phys.num_terms <= 240) {
                    it.model->finalize_variance_(it.h_phys, it.c_phys, *winners[static_cast<size_t>(i)]);
                }
            }
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.method = use_clifford ? "camps" : "mps";
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    int n_sites_ = 4;
    bool periodic_ = false;
    int P_ = 12;
    double t_ = 1.0;
    double J_K_ = 2.0;
    double J_H_ = 0.0;
    double U_c_ = 0.0;
    double hz_ = 0.0;
    int n_elec_ = 4;
    int two_sz_ = 0;
    int64_t sector_dim_ = 0;
    std::vector<std::pair<int, int>> bonds_;

    struct HopTriplet {
        int src = 0;
        int dst = 0;
        double val = 0.0;
    };

    struct SiteTransitionMap {
        std::vector<int> u_src, u_dst;
        std::vector<double> u_sgn;
        std::vector<int> d_src, d_dst;
        std::vector<double> d_sgn;
        std::vector<int> f_src, f_dst;
    };

    struct KondoBlock {
        int n_u = 0, n_d = 0, n_f = 0;
        int du = 0, dd = 0, df = 0;
        int64_t offset = 0, bdim = 0;
        std::vector<uint32_t> st_u, st_d, st_f;
        std::unordered_map<uint32_t, int> map_u, map_d, map_f;
        Eigen::VectorXd v_diag;
        std::vector<HopTriplet> hop_u, hop_d, flip_f;
    };

    struct KondoCoupling {
        int b_lo = 0;
        int b_hi = 0;
        std::vector<SiteTransitionMap> sites;
    };

    struct SectorArena {
        int64_t total_dim = 0;
        std::vector<KondoBlock> blocks;
        std::vector<KondoCoupling> couplings;
    };

    static int64_t binom_i64_(int n, int k) noexcept {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        const int kk = std::min(k, n - k);
        int64_t r = 1;
        for (int i = 1; i <= kk; ++i) r = (r * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
        return r;
    }

    static std::vector<uint32_t> enumerate_masks_(int n_bits, int k_ones) {
        if (k_ones < 0 || k_ones > n_bits) return {};
        if (k_ones == 0) return {0U};
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(binom_i64_(n_bits, k_ones)));
        uint32_t cur = (uint32_t{1} << k_ones) - 1U;
        const uint32_t lim = uint32_t{1} << n_bits;
        while (cur < lim) {
            out.push_back(cur);
            const uint32_t c = cur & (~cur + 1U);
            const uint32_t r = cur + c;
            cur = (((r ^ cur) >> 2) / c) | r;
        }
        return out;
    }

    int64_t sector_dim_for_(int nc, int tsz) const noexcept {
        if (nc < 0 || nc > 2 * n_sites_) return 0;
        const int num = n_sites_ + nc + tsz;
        if ((num & 1) != 0) return 0;
        const int hs = num / 2;
        int64_t tot = 0;
        for (int nu = std::max(0, nc - n_sites_); nu <= std::min(n_sites_, nc); ++nu) {
            const int nd = nc - nu;
            const int nf = hs - nu;
            if (nf >= 0 && nf <= n_sites_) {
                tot += binom_i64_(n_sites_, nu) * binom_i64_(n_sites_, nd) * binom_i64_(n_sites_, nf);
            }
        }
        return tot;
    }

    SectorArena build_sector_arena_(int nc, int tsz) const {
        SectorArena ar;
        const int L = n_sites_;
        const int hs = (L + nc + tsz) / 2;
        std::unordered_map<int, int> nu_to_b;

        for (int nu = std::max(0, nc - L); nu <= std::min(L, nc); ++nu) {
            const int nd = nc - nu;
            const int nf = hs - nu;
            if (nf < 0 || nf > L) continue;
            const int64_t bdim = binom_i64_(L, nu) * binom_i64_(L, nd) * binom_i64_(L, nf);
            if (bdim <= 0) continue;

            KondoBlock blk;
            blk.n_u = nu; blk.n_d = nd; blk.n_f = nf;
            blk.st_u = enumerate_masks_(L, nu);
            blk.st_d = enumerate_masks_(L, nd);
            blk.st_f = enumerate_masks_(L, nf);
            blk.du = static_cast<int>(blk.st_u.size());
            blk.dd = static_cast<int>(blk.st_d.size());
            blk.df = static_cast<int>(blk.st_f.size());
            blk.offset = ar.total_dim;
            blk.bdim = bdim;
            for (int r = 0; r < blk.du; ++r) blk.map_u[blk.st_u[static_cast<size_t>(r)]] = r;
            for (int r = 0; r < blk.dd; ++r) blk.map_d[blk.st_d[static_cast<size_t>(r)]] = r;
            for (int r = 0; r < blk.df; ++r) blk.map_f[blk.st_f[static_cast<size_t>(r)]] = r;

            auto build_f_hops = [&](const std::vector<uint32_t>& st, const std::unordered_map<uint32_t, int>& mp) {
                std::vector<HopTriplet> hops;
                if (std::abs(t_) <= 1e-15) return hops;
                for (int r = 0; r < static_cast<int>(st.size()); ++r) {
                    const uint32_t m = st[static_cast<size_t>(r)];
                    for (const auto& [i, j] : bonds_) {
                        if (((m >> i) & 1U) == ((m >> j) & 1U)) continue;
                        const int lo = std::min(i, j), hi = std::max(i, j);
                        const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                        const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                        const int c = mp.at(m ^ (uint32_t{1} << i) ^ (uint32_t{1} << j));
                        hops.push_back({c, r, -t_ * sgn});
                    }
                }
                return hops;
            };
            blk.hop_u = build_f_hops(blk.st_u, blk.map_u);
            blk.hop_d = build_f_hops(blk.st_d, blk.map_d);

            if (std::abs(J_H_) > 1e-15) {
                for (int r = 0; r < blk.df; ++r) {
                    const uint32_t mf = blk.st_f[static_cast<size_t>(r)];
                    for (const auto& [i, j] : bonds_) {
                        if (((mf >> i) & 1U) == ((mf >> j) & 1U)) continue;
                        const int cf = blk.map_f.at(mf ^ (uint32_t{1} << i) ^ (uint32_t{1} << j));
                        blk.flip_f.push_back({cf, r, 0.5 * J_H_});
                    }
                }
            }

            blk.v_diag.resize(bdim);
            std::vector<double> vf_diag(static_cast<size_t>(blk.df), -0.5 * hz_ * static_cast<double>(tsz));
            if (std::abs(J_H_) > 1e-15) {
                for (int rf = 0; rf < blk.df; ++rf) {
                    const uint32_t mf = blk.st_f[static_cast<size_t>(rf)];
                    double acc = 0.0;
                    for (const auto& [i, j] : bonds_) {
                        const double si = ((mf >> i) & 1U) ? 0.5 : -0.5;
                        const double sj = ((mf >> j) & 1U) ? 0.5 : -0.5;
                        acc += J_H_ * si * sj;
                    }
                    vf_diag[static_cast<size_t>(rf)] += acc;
                }
            }

            for (int iu = 0; iu < blk.du; ++iu) {
                const uint32_t mu = blk.st_u[static_cast<size_t>(iu)];
                for (int id = 0; id < blk.dd; ++id) {
                    const uint32_t md = blk.st_d[static_cast<size_t>(id)];
                    const double e_uc = (std::abs(U_c_) > 1e-15)
                                            ? (U_c_ * static_cast<double>(std::popcount(mu & md)))
                                            : 0.0;
                    const int64_t base_ud = (static_cast<int64_t>(iu) * blk.dd + id) * blk.df;
                    for (int rf = 0; rf < blk.df; ++rf) {
                        const uint32_t mf = blk.st_f[static_cast<size_t>(rf)];
                        double e_jk = 0.0;
                        if (std::abs(J_K_) > 1e-15) {
                            for (int i = 0; i < L; ++i) {
                                const int sc2 = static_cast<int>((mu >> i) & 1U) - static_cast<int>((md >> i) & 1U);
                                if (sc2 != 0) {
                                    const double sfz = ((mf >> i) & 1U) ? 0.5 : -0.5;
                                    e_jk += 0.5 * J_K_ * static_cast<double>(sc2) * sfz;
                                }
                            }
                        }
                        blk.v_diag(base_ud + rf) = e_uc + vf_diag[static_cast<size_t>(rf)] + e_jk;
                    }
                }
            }

            nu_to_b[nu] = static_cast<int>(ar.blocks.size());
            ar.blocks.push_back(std::move(blk));
            ar.total_dim += bdim;
        }

        for (const auto& [nu, b_lo_i] : nu_to_b) {
            auto it_hi = nu_to_b.find(nu + 1);
            if (it_hi == nu_to_b.end()) continue;
            const int b_hi_i = it_hi->second;
            const auto& blo = ar.blocks[static_cast<size_t>(b_lo_i)];
            const auto& bhi = ar.blocks[static_cast<size_t>(b_hi_i)];
            const double nu_sgn = (nu & 1) ? -1.0 : 1.0;

            KondoCoupling kc;
            kc.b_lo = b_lo_i;
            kc.b_hi = b_hi_i;
            kc.sites.resize(static_cast<size_t>(L));
            for (int i = 0; i < L; ++i) {
                const uint32_t bit = uint32_t{1} << i;
                const uint32_t low = bit - 1U;
                auto& sm = kc.sites[static_cast<size_t>(i)];
                for (int r = 0; r < blo.du; ++r) {
                    const uint32_t mu = blo.st_u[static_cast<size_t>(r)];
                    if ((mu & bit) == 0U) {
                        sm.u_src.push_back(r);
                        sm.u_dst.push_back(bhi.map_u.at(mu ^ bit));
                        sm.u_sgn.push_back(((std::popcount(mu & low) & 1) ? -1.0 : 1.0) * nu_sgn);
                    }
                }
                for (int r = 0; r < blo.dd; ++r) {
                    const uint32_t md = blo.st_d[static_cast<size_t>(r)];
                    if ((md & bit) != 0U) {
                        sm.d_src.push_back(r);
                        sm.d_dst.push_back(bhi.map_d.at(md ^ bit));
                        sm.d_sgn.push_back((std::popcount(md & low) & 1) ? -1.0 : 1.0);
                    }
                }
                for (int r = 0; r < blo.df; ++r) {
                    const uint32_t mf = blo.st_f[static_cast<size_t>(r)];
                    if ((mf & bit) != 0U) {
                        sm.f_src.push_back(r);
                        sm.f_dst.push_back(bhi.map_f.at(mf ^ bit));
                    }
                }
            }
            ar.couplings.push_back(std::move(kc));
        }
        return ar;
    }

    void apply_arena_matvec_(const SectorArena& ar, const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) const {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        vout.resize(ar.total_dim);
        for (const auto& blk : ar.blocks) {
            const int du = blk.du, dd = blk.dd, df = blk.df;
            vout.segment(blk.offset, blk.bdim) = blk.v_diag.cwiseProduct(vin.segment(blk.offset, blk.bdim));

            Eigen::Map<const RowMat> v_u(vin.data() + blk.offset, du, dd * df);
            Eigen::Map<RowMat> w_u(vout.data() + blk.offset, du, dd * df);
            for (const auto& h : blk.hop_u) {
                w_u.row(h.dst).noalias() += h.val * v_u.row(h.src);
            }

            if (!blk.hop_d.empty()) {
                for (int iu = 0; iu < du; ++iu) {
                    Eigen::Map<const RowMat> v_d(vin.data() + blk.offset + static_cast<int64_t>(iu) * dd * df, dd, df);
                    Eigen::Map<RowMat> w_d(vout.data() + blk.offset + static_cast<int64_t>(iu) * dd * df, dd, df);
                    for (const auto& h : blk.hop_d) {
                        w_d.row(h.dst).noalias() += h.val * v_d.row(h.src);
                    }
                }
            }

            if (!blk.flip_f.empty()) {
                Eigen::Map<const RowMat> v_f(vin.data() + blk.offset, du * dd, df);
                Eigen::Map<RowMat> w_f(vout.data() + blk.offset, du * dd, df);
                for (const auto& h : blk.flip_f) {
                    w_f.col(h.dst).noalias() += h.val * v_f.col(h.src);
                }
            }
        }

        const double jkh = 0.5 * J_K_;
        if (std::abs(jkh) > 1e-15) {
            for (const auto& kc : ar.couplings) {
                const auto& blo = ar.blocks[static_cast<size_t>(kc.b_lo)];
                const auto& bhi = ar.blocks[static_cast<size_t>(kc.b_hi)];
                const double* vlo = vin.data() + blo.offset;
                const double* vhi = vin.data() + bhi.offset;
                double* wlo = vout.data() + blo.offset;
                double* whi = vout.data() + bhi.offset;

                for (int i = 0; i < n_sites_; ++i) {
                    const auto& sm = kc.sites[static_cast<size_t>(i)];
                    if (sm.u_src.empty() || sm.d_src.empty() || sm.f_src.empty()) continue;
                    const size_t nu_s = sm.u_src.size(), nd_s = sm.d_src.size(), nf_s = sm.f_src.size();
                    for (size_t ui = 0; ui < nu_s; ++ui) {
                        const int64_t ulo_off = static_cast<int64_t>(sm.u_src[ui]) * blo.dd * blo.df;
                        const int64_t uhi_off = static_cast<int64_t>(sm.u_dst[ui]) * bhi.dd * bhi.df;
                        const double su = jkh * sm.u_sgn[ui];
                        for (size_t di = 0; di < nd_s; ++di) {
                            const int64_t ud_lo = ulo_off + static_cast<int64_t>(sm.d_src[di]) * blo.df;
                            const int64_t ud_hi = uhi_off + static_cast<int64_t>(sm.d_dst[di]) * bhi.df;
                            const double sud = su * sm.d_sgn[di];
                            for (size_t fi = 0; fi < nf_s; ++fi) {
                                const int64_t idx_lo = ud_lo + sm.f_src[fi];
                                const int64_t idx_hi = ud_hi + sm.f_dst[fi];
                                whi[idx_hi] += sud * vlo[idx_lo];
                                wlo[idx_lo] += sud * vhi[idx_hi];
                            }
                        }
                    }
                }
            }
        }
    }

    void evaluate_ed_observables_(
        const SectorArena& ar,
        const Eigen::Ref<const Eigen::VectorXd>& psi0,
        KondoLatticeObservablesCpp& obs
    ) const {
        const int L = n_sites_;
        obs.conduction_density_profile = Eigen::VectorXd::Zero(L);
        obs.conduction_double_occupancy_profile = Eigen::VectorXd::Zero(L);
        obs.conduction_sz_profile = Eigen::VectorXd::Zero(L);
        obs.f_spin_sz_profile = Eigen::VectorXd::Zero(L);
        obs.c_ff_matrix = Eigen::MatrixXd::Zero(L, L);
        obs.c_cc_matrix = Eigen::MatrixXd::Zero(L, L);
        obs.c_cf_matrix = Eigen::MatrixXd::Zero(L, L);
        obs.conduction_one_rdm = Eigen::MatrixXd::Zero(L, L);

        for (const auto& blk : ar.blocks) {
            const int du = blk.du, dd = blk.dd, df = blk.df;
            const double* p_ptr = psi0.data() + blk.offset;

            Eigen::VectorXd wu = Eigen::VectorXd::Zero(du);
            Eigen::VectorXd wd = Eigen::VectorXd::Zero(dd);
            Eigen::VectorXd wf = Eigen::VectorXd::Zero(df);
            Eigen::MatrixXd wud = Eigen::MatrixXd::Zero(du, dd);
            Eigen::MatrixXd wuf = Eigen::MatrixXd::Zero(du, df);
            Eigen::MatrixXd wdf = Eigen::MatrixXd::Zero(dd, df);

            for (int iu = 0; iu < du; ++iu) {
                for (int id = 0; id < dd; ++id) {
                    const double* row_f = p_ptr + (static_cast<int64_t>(iu) * dd + id) * df;
                    double s_ud = 0.0;
                    for (int rf = 0; rf < df; ++rf) {
                        const double p2 = row_f[rf] * row_f[rf];
                        s_ud += p2;
                        wf(rf) += p2;
                        wuf(iu, rf) += p2;
                        wdf(id, rf) += p2;
                    }
                    wu(iu) += s_ud;
                    wd(id) += s_ud;
                    wud(iu, id) = s_ud;
                }
            }

            Eigen::MatrixXd bu(du, L), bd(dd, L), szf(df, L);
            for (int r = 0; r < du; ++r)
                for (int i = 0; i < L; ++i) bu(r, i) = static_cast<double>((blk.st_u[static_cast<size_t>(r)] >> i) & 1U);
            for (int r = 0; r < dd; ++r)
                for (int i = 0; i < L; ++i) bd(r, i) = static_cast<double>((blk.st_d[static_cast<size_t>(r)] >> i) & 1U);
            for (int r = 0; r < df; ++r)
                for (int i = 0; i < L; ++i) szf(r, i) = ((blk.st_f[static_cast<size_t>(r)] >> i) & 1U) ? 0.5 : -0.5;

            Eigen::VectorXd nu_v = bu.transpose() * wu;
            Eigen::VectorXd nd_v = bd.transpose() * wd;
            obs.conduction_density_profile += nu_v + nd_v;
            obs.conduction_sz_profile += 0.5 * (nu_v - nd_v);
            obs.f_spin_sz_profile += szf.transpose() * wf;
            for (int i = 0; i < L; ++i) {
                const double docc_i = bu.col(i).dot(wud * bd.col(i));
                obs.conduction_double_occupancy_profile(i) += docc_i;
                obs.conduction_one_rdm(i, i) += nu_v(i) + nd_v(i);
                obs.c_cc_matrix(i, i) += 0.5 * (nu_v(i) + nd_v(i) - 2.0 * docc_i);
            }

            // C_ff via rho_f (df x df)
            using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            Eigen::Map<const RowMat> p_flat_f(p_ptr, du * dd, df);
            Eigen::MatrixXd rho_f = p_flat_f.transpose() * p_flat_f;
            obs.c_ff_matrix.noalias() += szf.transpose() * wf.asDiagonal() * szf;
            for (int i = 0; i < L; ++i) {
                for (int j = i + 1; j < L; ++j) {
                    const uint32_t bij = (uint32_t{1} << i) ^ (uint32_t{1} << j);
                    double vij = 0.0;
                    for (int rf = 0; rf < df; ++rf) {
                        const uint32_t mf = blk.st_f[static_cast<size_t>(rf)];
                        if (((mf >> i) & 1U) != ((mf >> j) & 1U)) {
                            vij += 0.5 * rho_f(rf, blk.map_f.at(mf ^ bij));
                        }
                    }
                    obs.c_ff_matrix(i, j) += vij;
                    obs.c_ff_matrix(j, i) += vij;
                }
            }

            // C_cc diagonal z + transverse + 1-RDM
            Eigen::MatrixXd uu = bu.transpose() * wu.asDiagonal() * bu;
            Eigen::MatrixXd ddm = bd.transpose() * wd.asDiagonal() * bd;
            Eigen::MatrixXd ud = bu.transpose() * wud * bd;
            obs.c_cc_matrix.noalias() += 0.25 * (uu + ddm - ud - ud.transpose());

            Eigen::Map<const RowMat> p_flat_u(p_ptr, du, dd * df);
            Eigen::MatrixXd rho_u = p_flat_u * p_flat_u.transpose();
            Eigen::MatrixXd rho_d = Eigen::MatrixXd::Zero(dd, dd);
            for (int iu = 0; iu < du; ++iu) {
                Eigen::Map<const RowMat> sub_df(p_ptr + static_cast<int64_t>(iu) * dd * df, dd, df);
                rho_d.noalias() += sub_df * sub_df.transpose();
            }

            for (int i = 0; i < L; ++i) {
                for (int j = i + 1; j < L; ++j) {
                    const uint32_t bmask = ((uint32_t{1} << j) - 1U) ^ ((uint32_t{1} << (i + 1)) - 1U);
                    const uint32_t bij = (uint32_t{1} << i) ^ (uint32_t{1} << j);
                    std::vector<int> hu_r, hu_c, hd_r, hd_c;
                    std::vector<double> hu_s, hd_s;
                    double rdm_u = 0.0, rdm_d = 0.0;

                    for (int ru = 0; ru < du; ++ru) {
                        const uint32_t mu = blk.st_u[static_cast<size_t>(ru)];
                        if (((mu >> j) & 1U) && !((mu >> i) & 1U)) {
                            const int cu = blk.map_u.at(mu ^ bij);
                            const double s = (std::popcount(mu & bmask) & 1) ? -1.0 : 1.0;
                            hu_r.push_back(cu); hu_c.push_back(ru); hu_s.push_back(s);
                            rdm_u += s * rho_u(cu, ru);
                        }
                    }
                    for (int rd = 0; rd < dd; ++rd) {
                        const uint32_t md = blk.st_d[static_cast<size_t>(rd)];
                        if (((md >> i) & 1U) && !((md >> j) & 1U)) {
                            const int cd_i = blk.map_d.at(md ^ bij);
                            const double s = (std::popcount(md & bmask) & 1) ? -1.0 : 1.0;
                            hd_r.push_back(cd_i); hd_c.push_back(rd); hd_s.push_back(s);
                            rdm_d += s * rho_d(cd_i, rd);
                        }
                    }
                    obs.conduction_one_rdm(i, j) += rdm_u + rdm_d;
                    obs.conduction_one_rdm(j, i) += rdm_u + rdm_d;

                    if (!hu_r.empty() && !hd_r.empty()) {
                        double val_cc = 0.0;
                        for (size_t ui = 0; ui < hu_r.size(); ++ui) {
                            const int64_t br_u = static_cast<int64_t>(hu_r[ui]) * dd * df;
                            const int64_t kt_u = static_cast<int64_t>(hu_c[ui]) * dd * df;
                            for (size_t di = 0; di < hd_r.size(); ++di) {
                                const double* br_f = p_ptr + br_u + static_cast<int64_t>(hd_r[di]) * df;
                                const double* kt_f = p_ptr + kt_u + static_cast<int64_t>(hd_c[di]) * df;
                                double dot_f = 0.0;
                                for (int rf = 0; rf < df; ++rf) dot_f += br_f[rf] * kt_f[rf];
                                val_cc -= hu_s[ui] * hd_s[di] * dot_f;
                            }
                        }
                        obs.c_cc_matrix(i, j) += val_cc;
                        obs.c_cc_matrix(j, i) += val_cc;
                    }
                }
            }

            obs.c_cf_matrix.noalias() += 0.5 * (bu.transpose() * wuf * szf - bd.transpose() * wdf * szf);
        }

        // C_cf transverse across n_u <-> n_u + 1
        for (const auto& kc : ar.couplings) {
            const auto& blo = ar.blocks[static_cast<size_t>(kc.b_lo)];
            const auto& bhi = ar.blocks[static_cast<size_t>(kc.b_hi)];
            const double* plo = psi0.data() + blo.offset;
            const double* phi = psi0.data() + bhi.offset;
            for (int i = 0; i < L; ++i) {
                const auto& sm_i = kc.sites[static_cast<size_t>(i)];
                if (sm_i.u_src.empty() || sm_i.d_src.empty()) continue;
                for (int j = 0; j < L; ++j) {
                    const auto& sm_j = kc.sites[static_cast<size_t>(j)];
                    if (sm_j.f_src.empty()) continue;
                    double acc = 0.0;
                    for (size_t ui = 0; ui < sm_i.u_src.size(); ++ui) {
                        const int64_t ulo = static_cast<int64_t>(sm_i.u_src[ui]) * blo.dd * blo.df;
                        const int64_t uhi = static_cast<int64_t>(sm_i.u_dst[ui]) * bhi.dd * bhi.df;
                        for (size_t di = 0; di < sm_i.d_src.size(); ++di) {
                            const int64_t ud_lo = ulo + static_cast<int64_t>(sm_i.d_src[di]) * blo.df;
                            const int64_t ud_hi = uhi + static_cast<int64_t>(sm_i.d_dst[di]) * bhi.df;
                            const double sud = sm_i.u_sgn[ui] * sm_i.d_sgn[di];
                            double dot_f = 0.0;
                            for (size_t fi = 0; fi < sm_j.f_src.size(); ++fi) {
                                dot_f += plo[ud_lo + sm_j.f_src[fi]] * phi[ud_hi + sm_j.f_dst[fi]];
                            }
                            acc += sud * dot_f;
                        }
                    }
                    obs.c_cf_matrix(i, j) += acc;
                }
            }
        }
        for (int i = 0; i < L; ++i) obs.c_ff_matrix(i, i) = 0.75;

        // Exact half-chain bipartite entanglement entropy across unit-cell cut L_A = L / 2
        const int la = L / 2;
        const int lb = L - la;
        const uint32_t mask_a = (uint32_t{1} << la) - 1U;
        std::map<std::pair<int, int>, std::unordered_map<uint32_t, int>> l_maps, r_maps;
        std::map<std::pair<int, int>, std::vector<std::tuple<int, int, double>>> entries_map;

        for (const auto& blk : ar.blocks) {
            const double* p_ptr = psi0.data() + blk.offset;
            for (int iu = 0; iu < blk.du; ++iu) {
                const uint32_t mu = blk.st_u[static_cast<size_t>(iu)];
                const uint32_t ua = mu & mask_a, ub = mu >> la;
                const int nua = std::popcount(ua), nub = blk.n_u - nua;
                for (int id = 0; id < blk.dd; ++id) {
                    const uint32_t md = blk.st_d[static_cast<size_t>(id)];
                    const uint32_t da = md & mask_a, db = md >> la;
                    const int nda = std::popcount(da);
                    const double sgn_sw = ((nda * nub) & 1) ? -1.0 : 1.0;
                    const double* row_f = p_ptr + (static_cast<int64_t>(iu) * blk.dd + id) * blk.df;
                    for (int rf = 0; rf < blk.df; ++rf) {
                        if (std::abs(row_f[rf]) <= 1e-16) continue;
                        const uint32_t mf = blk.st_f[static_cast<size_t>(rf)];
                        const uint32_t fa = mf & mask_a, fb = mf >> la;
                        const int nfa = std::popcount(fa);
                        const std::pair<int, int> key = {nua + nda, (nua - nda) + (2 * nfa - la)};
                        const uint32_t ca = (ua << (2 * la)) | (da << la) | fa;
                        const uint32_t cb = (ub << (2 * lb)) | (db << lb) | fb;
                        auto& lm = l_maps[key];
                        auto& rm = r_maps[key];
                        int ia = static_cast<int>(lm.size());
                        auto [it_a, ins_a] = lm.emplace(ca, ia);
                        if (!ins_a) ia = it_a->second;
                        int ib = static_cast<int>(rm.size());
                        auto [it_b, ins_b] = rm.emplace(cb, ib);
                        if (!ins_b) ib = it_b->second;
                        entries_map[key].emplace_back(ia, ib, sgn_sw * row_f[rf]);
                    }
                }
            }
        }
        double s_vn = 0.0;
        for (const auto& [key, ents] : entries_map) {
            Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(
                static_cast<int>(l_maps[key].size()), static_cast<int>(r_maps[key].size())
            );
            for (const auto& [ia, ib, amp] : ents) mat(ia, ib) += amp;
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(mat);
            for (int i = 0; i < svd.singularValues().size(); ++i) {
                const double p = svd.singularValues()(i) * svd.singularValues()(i);
                if (p > 1e-15) s_vn -= p * std::log(p);
            }
        }
        obs.half_cut_entropy = s_vn;
    }

    void build_pauli_hamiltonian_(double lam, BitPackedPauliSumCpp& out_tab, double& out_c0) const {
        const int L = n_sites_;
        std::map<PauliWordKey, double> acc;
        double c0 = 0.0;

        auto add_pauli_term = [&](double coeff, const std::vector<std::pair<int, int>>& ops) {
            if (std::abs(coeff) <= 1e-15) return;
            PauliWordKey k{};
            for (const auto& [q, ax] : ops) {
                const int wi = q >> 6;
                const uint64_t b = uint64_t{1} << (q & 63);
                if (ax == 1 || ax == 3) k.first[wi] |= b;
                if (ax == 2 || ax == 3) k.second[wi] |= b;
            }
            if (k == PauliWordKey{}) {
                c0 += coeff;
            } else {
                acc[k] += coeff;
            }
        };

        auto add_fermion_2l = [&](const std::vector<std::pair<int, bool>>& ops, double coeff) {
            if (std::abs(coeff) <= 1e-15) return;
            auto [sh, sub] = fermion_monomial_hermitian_bitpacked_cpp(2 * L, ops, std::complex<double>(coeff, 0.0));
            c0 += sh;
            for (int r = 0; r < sub.num_terms; ++r) {
                const double sw = sub.signed_weight(r);
                std::vector<std::pair<int, int>> remapped;
                for (int m = 0; m < 2 * L; ++m) {
                    const int pc = sub.pauli_at(r, m);
                    if (pc != 0) remapped.emplace_back(3 * (m / 2) + (m % 2), pc);
                }
                add_pauli_term(sw, remapped);
            }
        };

        for (const auto& [i, j] : bonds_) {
            for (int s = 0; s < 2; ++s) {
                add_fermion_2l({{2 * i + s, true}, {2 * j + s, false}}, -2.0 * t_);
            }
        }
        if (std::abs(U_c_) > 1e-15) {
            for (int i = 0; i < L; ++i) {
                add_fermion_2l({{2 * i, true}, {2 * i, false}, {2 * i + 1, true}, {2 * i + 1, false}}, U_c_);
            }
        }
        if (std::abs(J_K_) > 1e-15) {
            const double jk8 = 0.125 * J_K_;
            for (int i = 0; i < L; ++i) {
                const int qu = 3 * i, qd = 3 * i + 1, qf = 3 * i + 2;
                add_pauli_term(jk8, {{qu, 1}, {qd, 1}, {qf, 1}});
                add_pauli_term(jk8, {{qu, 3}, {qd, 3}, {qf, 1}});
                add_pauli_term(jk8, {{qu, 1}, {qd, 3}, {qf, 3}});
                add_pauli_term(-jk8, {{qu, 3}, {qd, 1}, {qf, 3}});
                add_pauli_term(-jk8, {{qu, 2}, {qf, 2}});
                add_pauli_term(jk8, {{qd, 2}, {qf, 2}});
            }
        }
        if (std::abs(J_H_) > 1e-15) {
            const double jh4 = 0.25 * J_H_;
            for (const auto& [i, j] : bonds_) {
                for (int ax : {1, 2, 3}) add_pauli_term(jh4, {{3 * i + 2, ax}, {3 * j + 2, ax}});
            }
        }
        if (std::abs(hz_) > 1e-15) {
            for (int i = 0; i < L; ++i) {
                add_pauli_term(0.25 * hz_, {{3 * i, 2}});
                add_pauli_term(-0.25 * hz_, {{3 * i + 1, 2}});
                add_pauli_term(-0.5 * hz_, {{3 * i + 2, 2}});
            }
        }
        if (lam > 1e-15) {
            std::vector<int> fqs;
            for (int i = 0; i < L; ++i) { fqs.push_back(3 * i); fqs.push_back(3 * i + 1); }
            const double dnc = static_cast<double>(L - n_elec_);
            c0 += lam * (dnc * dnc + 0.25 * static_cast<double>(fqs.size()));
            if (std::abs(dnc) > 1e-15) {
                for (int q : fqs) add_pauli_term(-lam * dnc, {{q, 2}});
            }
            for (size_t a = 0; a < fqs.size(); ++a)
                for (size_t b = a + 1; b < fqs.size(); ++b)
                    add_pauli_term(0.5 * lam, {{fqs[a], 2}, {fqs[b], 2}});

            std::vector<std::pair<int, double>> sz2;
            for (int i = 0; i < L; ++i) {
                sz2.emplace_back(3 * i, -0.5);
                sz2.emplace_back(3 * i + 1, 0.5);
                sz2.emplace_back(3 * i + 2, 1.0);
            }
            const double ds = -static_cast<double>(two_sz_);
            const double lams = 0.25 * lam;
            double sum_c2 = 0.0;
            for (const auto& [_, cv] : sz2) sum_c2 += cv * cv;
            c0 += lams * (ds * ds + sum_c2);
            if (std::abs(ds) > 1e-15) {
                for (const auto& [q, cv] : sz2) add_pauli_term(2.0 * lams * ds * cv, {{q, 2}});
            }
            for (size_t a = 0; a < sz2.size(); ++a)
                for (size_t b = a + 1; b < sz2.size(); ++b)
                    add_pauli_term(2.0 * lams * sz2[a].second * sz2[b].second, {{sz2[a].first, 2}, {sz2[b].first, 2}});
        }

        out_tab = BitPackedPauliSumCpp(P_);
        for (const auto& [k, v] : acc) {
            if (std::abs(v) <= 1e-15) continue;
            out_tab.x_words.push_back(k.first);
            out_tab.z_words.push_back(k.second);
            out_tab.signs.push_back(v < 0.0 ? 1 : 0);
            out_tab.weights.push_back(std::abs(v));
            ++out_tab.num_terms;
        }
        out_c0 = c0;
    }

    static void apply_2q_pauli_block_(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
        using cd = std::complex<double>;
        const int p0 = (pc >> 2) & 3;
        const int p1 = pc & 3;
        TwoSiteBlock mid;
        if (p1 == 0) mid = in;
        else if (p1 == 1) { mid[0] = in[1]; mid[1] = in[0]; mid[2] = in[3]; mid[3] = in[2]; }
        else if (p1 == 2) { mid[0] = in[0]; mid[1] = -in[1]; mid[2] = in[2]; mid[3] = -in[3]; }
        else { mid[0] = cd(0, -1) * in[1]; mid[1] = cd(0, 1) * in[0]; mid[2] = cd(0, -1) * in[3]; mid[3] = cd(0, 1) * in[2]; }

        if (p0 == 0) out = std::move(mid);
        else if (p0 == 1) { out[0] = std::move(mid[2]); out[1] = std::move(mid[3]); out[2] = std::move(mid[0]); out[3] = std::move(mid[1]); }
        else if (p0 == 2) { out[0] = std::move(mid[0]); out[1] = std::move(mid[1]); out[2] = -mid[2]; out[3] = -mid[3]; }
        else { out[0] = cd(0, -1) * mid[2]; out[1] = cd(0, -1) * mid[3]; out[2] = cd(0, 1) * mid[0]; out[3] = cd(0, 1) * mid[1]; }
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
        const Eigen::MatrixXcd a0_h = a_ten[0].adjoint(), a1_h = a_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto lp = l_prev->mat(r);
            t0.noalias() = lp * a_ten[0];
            t1.noalias() = lp * a_ten[1];
            auto dst = l_next->mat(r);
            if (pc == 0) { dst.noalias() = a0_h * t0; dst.noalias() += a1_h * t1; }
            else if (pc == 1) { dst.noalias() = a0_h * t1; dst.noalias() += a1_h * t0; }
            else if (pc == 2) { dst.noalias() = a0_h * t0; dst.noalias() -= a1_h * t1; }
            else { dst.noalias() = a1_h * t0; dst.noalias() -= a0_h * t1; dst *= cd(0.0, 1.0); }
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
        const Eigen::MatrixXcd b0_h = b_ten[0].adjoint(), b1_h = b_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto rn = r_next->mat(r);
            t0.noalias() = rn * b0_h;
            t1.noalias() = rn * b1_h;
            auto dst = r_prev->mat(r);
            if (pc == 0) { dst.noalias() = b_ten[0] * t0; dst.noalias() += b_ten[1] * t1; }
            else if (pc == 1) { dst.noalias() = b_ten[1] * t0; dst.noalias() += b_ten[0] * t1; }
            else if (pc == 2) { dst.noalias() = b_ten[0] * t0; dst.noalias() -= b_ten[1] * t1; }
            else { dst.noalias() = b_ten[0] * t1; dst.noalias() -= b_ten[1] * t0; dst *= cd(0.0, 1.0); }
        }
        return r_prev;
    }

    static Eigen::VectorXd measure_table_mps_(
        int P,
        BitPackedPauliSumCpp obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) {
        if (obs.num_terms == 0) return Eigen::VectorXd();
        if (!clifford_gates.empty()) obs.conjugate_gates_in_place(clifford_gates, true);
        local_shared_ptr<PooledComplexMatrixSlab> cur(new PooledComplexMatrixSlab(obs.num_terms, 1, 1, true));
        for (int q = 0; q < P; ++q) cur = contract_left_step_(obs, cur, tensors[static_cast<size_t>(q)], q);
        Eigen::VectorXd out(obs.num_terms);
        for (int r = 0; r < obs.num_terms; ++r) out(r) = std::real(cur->mat(r)(0, 0)) * obs.signed_weight(r);
        return out;
    }

    void finalize_variance_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        KondoIncumbentState& inc
    ) const {
        auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_phys);
        const double e_phys = inc.obs.energy;
        const double h_off_exp = e_phys - c_phys;
        const double h2_off_exp =
            (h_off_sq.num_terms > 0) ? measure_table_mps_(P_, h_off_sq, inc.clifford_gates, inc.tensors).sum() : 0.0;
        const double h2_exp = (c_phys * c_phys) + (2.0 * c_phys * h_off_exp) + c0_sq + h2_off_exp;
        inc.obs.energy_variance = std::max(0.0, h2_exp - e_phys * e_phys);
    }

    void run_single_trial_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        const BitPackedPauliSumCpp& h_pen,
        double c_pen,
        double lam,
        bool use_clifford,
        int chi_max,
        int n_sweeps,
        uint64_t seed,
        const KondoIncumbentState* warm_start,
        KondoIncumbentState* out_inc,
        bool compute_variance
    ) const {
        using cd = std::complex<double>;
        const int L = n_sites_;
        const auto& ff_cosets = get_cl2_parity_even_fermion_cosets_cpp();
        const auto& hyb_pair = get_cl2_hybrid_fermion_spin_coset_pair_cpp();
        const auto& fs_cosets = hyb_pair.first;
        const auto& sf_cosets = hyb_pair.second;

        BitPackedPauliSumCpp h_eff = h_pen;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) h_eff.conjugate_gates_in_place(clifford_gates, true);
        } else {
            // Pick balanced conduction spin block (n_u0, n_d0, n_f0) with antiparallel local f-spins!
            const int hs = (L + n_elec_ + two_sz_) / 2;
            int best_nu = -1, best_diff = 999999;
            for (int nu = std::max(0, n_elec_ - L); nu <= std::min(L, n_elec_); ++nu) {
                const int nd = n_elec_ - nu;
                const int nf = hs - nu;
                if (nf >= 0 && nf <= L && std::abs(nu - nd) < best_diff) {
                    best_diff = std::abs(nu - nd);
                    best_nu = nu;
                }
            }
            const int nu0 = best_nu, nd0 = n_elec_ - nu0, nf0 = hs - nu0;
            std::vector<int> occ(static_cast<size_t>(P_), 0);
            for (int k = 0; k < nu0; ++k) {
                int cell = (k * L) / std::max(1, nu0);
                while (occ[static_cast<size_t>(3 * cell)] == 1) cell = (cell + 1) % L;
                occ[static_cast<size_t>(3 * cell)] = 1;
            }
            for (int k = 0; k < nd0; ++k) {
                int cell = (L - 1 - (k * L) / std::max(1, nd0) + L) % L;
                while (occ[static_cast<size_t>(3 * cell + 1)] == 1) cell = (cell + 1) % L;
                occ[static_cast<size_t>(3 * cell + 1)] = 1;
            }
            const int n_f_dn = L - nf0;
            std::vector<int> pref, fall;
            for (int c = 0; c < L; ++c) {
                if (occ[static_cast<size_t>(3 * c)] == 1 && occ[static_cast<size_t>(3 * c + 1)] == 0) pref.push_back(c);
                else fall.push_back(c);
            }
            pref.insert(pref.end(), fall.begin(), fall.end());
            for (int k = 0; k < n_f_dn && k < static_cast<int>(pref.size()); ++k) {
                occ[static_cast<size_t>(3 * pref[static_cast<size_t>(k)] + 2)] = 1;
            }

            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            const int chi0 = std::min(chi_max, 4);
            std::vector<int> dims(static_cast<size_t>(P_ + 1), 1);
            for (int k = 1; k < P_; ++k) {
                const int sh = std::min({k, P_ - k, 8});
                dims[static_cast<size_t>(k)] = std::min(chi0, 1 << sh);
            }
            for (int q = 0; q < P_; ++q) {
                const int dl = dims[static_cast<size_t>(q)], dr = dims[static_cast<size_t>(q + 1)];
                for (int s = 0; s < 2; ++s) {
                    tensors[static_cast<size_t>(q)][s].resize(dl, dr);
                    for (int r = 0; r < dl; ++r)
                        for (int c = 0; c < dr; ++c)
                            tensors[static_cast<size_t>(q)][s](r, c) = 3e-2 * cd(nd(rng), nd(rng));
                }
                tensors[static_cast<size_t>(q)][occ[static_cast<size_t>(q)]](0, 0) += cd(1.0, 0.0);
            }
        }

        // Right-canonicalize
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
            r_envs[static_cast<size_t>(q)] =
                contract_right_step_(h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q);
        }

        const int total_sweeps = std::max(1, n_sweeps);
        const int n_polish = (use_clifford && total_sweeps >= 3) ? 1 : 0;
        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        double cur_pen_off = 0.0, prev_pen_off = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_bond = [&](int k, bool moving_right, bool allow_cl2) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
            const int vec_dim = 4 * dl * dr, blk_sz = dl * dr;

            std::array<double, 16> pure_w{};
            bool has_pure = false;
            std::vector<std::pair<int, Eigen::MatrixXcd>> l_col, r_col;
            struct GenT { double w; const cd* lp; const cd* rp; };
            std::array<std::vector<GenT>, 16> gen_g;
            std::array<Eigen::MatrixXcd, 16> l_acc, r_acc;
            std::array<bool, 16> hl{}, hr{};

            const auto& lm = left_masks[static_cast<size_t>(k)];
            const auto& rm = right_masks[static_cast<size_t>(k + 2)];
            const auto& ls = *l_envs[static_cast<size_t>(k)];
            const auto& rs = *r_envs[static_cast<size_t>(k + 2)];

            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                bool lid = true, rid = true;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & lm[w]) lid = false;
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & rm[w]) rid = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (lid && rid) { pure_w[static_cast<size_t>(pc)] += sw; has_pure = true; }
                else if (lid) {
                    if (!hr[static_cast<size_t>(pc)]) { r_acc[static_cast<size_t>(pc)] = sw * rs.mat(r); hr[static_cast<size_t>(pc)] = true; }
                    else r_acc[static_cast<size_t>(pc)].noalias() += sw * rs.mat(r);
                } else if (rid) {
                    if (!hl[static_cast<size_t>(pc)]) { l_acc[static_cast<size_t>(pc)] = sw * ls.mat(r); hl[static_cast<size_t>(pc)] = true; }
                    else l_acc[static_cast<size_t>(pc)].noalias() += sw * ls.mat(r);
                } else {
                    gen_g[static_cast<size_t>(pc)].push_back({sw, ls.mat(r).data(), rs.mat(r).data()});
                }
            }
            for (int pc = 0; pc < 16; ++pc) {
                if (hl[static_cast<size_t>(pc)]) l_col.emplace_back(pc, std::move(l_acc[static_cast<size_t>(pc)]));
                if (hr[static_cast<size_t>(pc)]) r_col.emplace_back(pc, std::move(r_acc[static_cast<size_t>(pc)]));
            }

            TwoSiteBlock p_th;
            Eigen::MatrixXcd tmp_lr(dl, dr);
            auto apply_mv = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock tin, tout;
                for (int s = 0; s < 4; ++s) {
                    tin[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                    tout[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
                }
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_w[static_cast<size_t>(pc)] == 0.0) continue;
                        apply_2q_pauli_block_(tin, pc, p_th);
                        for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += pure_w[static_cast<size_t>(pc)] * p_th[static_cast<size_t>(s)];
                    }
                }
                for (const auto& [pc, rm_s] : r_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * rm_s;
                }
                for (const auto& [pc, lm_s] : l_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += lm_s * p_th[static_cast<size_t>(s)];
                }
                for (int pc = 0; pc < 16; ++pc) {
                    if (gen_g[static_cast<size_t>(pc)].empty()) continue;
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (const auto& gt : gen_g[static_cast<size_t>(pc)]) {
                        Eigen::Map<const Eigen::MatrixXcd> l_m(gt.lp, dl, dl);
                        Eigen::Map<const Eigen::MatrixXcd> r_m(gt.rp, dr, dr);
                        for (int s = 0; s < 4; ++s) {
                            tmp_lr.noalias() = l_m * p_th[static_cast<size_t>(s)];
                            tout[static_cast<size_t>(s)].noalias() += gt.w * (tmp_lr * r_m);
                        }
                    }
                }
                vout.resize(vec_dim);
                for (int s = 0; s < 4; ++s) std::copy_n(tout[static_cast<size_t>(s)].data(), blk_sz, vout.data() + s * blk_sz);
            };

            Eigen::VectorXcd v0(vec_dim);
            for (int s = 0; s < 4; ++s) {
                Eigen::MatrixXcd blk = tensors[static_cast<size_t>(k)][(s >> 1) & 1] * tensors[static_cast<size_t>(k + 1)][s & 1];
                std::copy_n(blk.data(), blk_sz, v0.data() + s * blk_sz);
            }
            if (v0.norm() < 1e-14) v0.setOnes();
            v0.normalize();

            Eigen::VectorXcd v_opt(vec_dim);
            if (vec_dim <= 16) {
                Eigen::MatrixXcd hl_m(vec_dim, vec_dim);
                Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(vec_dim), hc(vec_dim);
                for (int c = 0; c < vec_dim; ++c) { ec(c) = 1.0; apply_mv(ec, hc); hl_m.col(c) = hc; ec(c) = 0.0; }
                hl_m = 0.5 * (hl_m + hl_m.adjoint().eval());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hl_m);
                cur_pen_off = es.eigenvalues()(0);
                v_opt = es.eigenvectors().col(0);
            } else {
                const int m_st = std::min(24, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_mv(V.col(j), w);
                    if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[static_cast<size_t>(j)] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) w.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).adjoint() * w);
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[static_cast<size_t>(r)];
                        for (int r = 0; r < j; ++r) { tm(r, r + 1) = be[static_cast<size_t>(r)]; tm(r + 1, r) = be[static_cast<size_t>(r)]; }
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
                    if (j + 1 < m_st) { be[static_cast<size_t>(j)] = bj; V.col(j + 1) = w / bj; }
                }
            }

            TwoSiteBlock th_opt;
            for (int s = 0; s < 4; ++s) th_opt[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + s * blk_sz, dl, dr);

            if (allow_cl2) {
                const auto& coset_list = ((k % 3) == 0) ? ff_cosets : (((k % 3) == 1) ? fs_cosets : sf_cosets);
                int best_c = 0;
                double best_score = std::numeric_limits<double>::infinity();
                TwoSiteBlock best_blk = th_opt;
                Eigen::MatrixXcd mat_cut(2 * dl, 2 * dr), gram;

                for (size_t ci = 0; ci < coset_list.size(); ++ci) {
                    TwoSiteBlock cand;
                    if (ci == 0) cand = th_opt;
                    else {
                        const Eigen::Matrix4cd& ud = coset_list[ci].u_dag;
                        for (int s = 0; s < 4; ++s)
                            cand[static_cast<size_t>(s)] = ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] + ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
                    }
                    mat_cut.topLeftCorner(dl, dr) = cand[0];
                    mat_cut.topRightCorner(dl, dr) = cand[1];
                    mat_cut.bottomLeftCorner(dl, dr) = cand[2];
                    mat_cut.bottomRightCorner(dl, dr) = cand[3];
                    if (2 * dl <= 2 * dr) gram.noalias() = mat_cut * mat_cut.adjoint();
                    else gram.noalias() = mat_cut.adjoint() * mat_cut;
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
                    if (ci == 0) best_score = score;
                    else if (score < best_score - 1e-9) { best_score = score; best_c = static_cast<int>(ci); best_blk = std::move(cand); }
                }
                if (best_c != 0) {
                    th_opt = std::move(best_blk);
                    const int q_map[2] = {k, k + 1};
                    std::vector<CliffordGateOp> remapped;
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
            bond_entropies(k) = std::max(0.0, s_vn);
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
                r_envs[static_cast<size_t>(k + 1)] =
                    contract_right_step_(h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1);
            }
        };

        for (int sw = 0; sw < total_sweeps; ++sw) {
            const bool allow_cl2 = use_clifford && (sw < total_sweeps - n_polish);
            for (int k = 0; k < P_ - 1; ++k) solve_bond(k, true, allow_cl2);
            for (int k = P_ - 2; k >= 0; --k) solve_bond(k, false, allow_cl2);
            if (sw >= 2 && !allow_cl2 && std::abs(cur_pen_off - prev_pen_off) < 1e-9) break;
            prev_pen_off = cur_pen_off;
        }

        const double pen_e = c_pen + measure_table_mps_(P_, h_eff, {}, tensors).sum();
        const double phys_e = c_phys + ((h_phys.num_terms > 0) ? measure_table_mps_(P_, h_phys, clifford_gates, tensors).sum() : 0.0);

        KondoLatticeObservablesCpp obs;
        obs.n_sites = L;
        obs.num_qubits = P_;
        obs.periodic = periodic_;
        obs.t = t_; obs.J_K = J_K_; obs.J_H = J_H_; obs.U_c = U_c_; obs.hz = hz_;
        obs.n_elec = n_elec_; obs.two_sz = two_sz_;
        obs.sector_dimension = sector_dim_;
        obs.chi_max = chi_max;
        obs.n_sweeps = n_sweeps;
        obs.penalty_weight = lam;
        obs.energy = phys_e;
        obs.penalized_energy = pen_e;
        obs.energy_per_cell = phys_e / static_cast<double>(L);
        obs.energy_per_spin = phys_e / static_cast<double>(P_);
        obs.mps_bond_entropies = bond_entropies;
        obs.mps_max_entropy = std::max(0.0, bond_entropies.maxCoeff());
        const int hb = std::max(0, std::min(static_cast<int>(bond_entropies.size()) - 1, 3 * (L / 2) - 1));
        obs.half_cut_entropy = bond_entropies(hb);
        double ff_sum = 0.0, fs_sum = 0.0, sf_sum = 0.0;
        int ff_c = 0, fs_c = 0, sf_c = 0;
        for (int k = 0; k < P_ - 1; ++k) {
            if ((k % 3) == 0) { ff_sum += bond_entropies(k); ++ff_c; }
            else if ((k % 3) == 1) { fs_sum += bond_entropies(k); ++fs_c; }
            else { sf_sum += bond_entropies(k); ++sf_c; }
        }
        obs.mean_intra_cell_ff_entropy = ff_c > 0 ? (ff_sum / ff_c) : 0.0;
        obs.mean_intra_cell_fs_entropy = fs_c > 0 ? (fs_sum / fs_c) : 0.0;
        obs.mean_inter_cell_sf_entropy = sf_c > 0 ? (sf_sum / sf_c) : 0.0;
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        obs.max_bond_dim_used = max_bd;

        // Measure Z_q, (-1)^{N_c}, C_ff, C_cc, C_cf
        BitPackedPauliSumCpp z_tab(P_);
        for (int q = 0; q < P_; ++q) z_tab.add_term(1.0, {{q, 2}});
        std::vector<std::pair<int, int>> fp_ops;
        for (int i = 0; i < L; ++i) { fp_ops.emplace_back(3 * i, 2); fp_ops.emplace_back(3 * i + 1, 2); }
        z_tab.add_term(1.0, fp_ops);
        Eigen::VectorXd zv = measure_table_mps_(P_, z_tab, clifford_gates, tensors);
        obs.fermion_parity_expectation = zv(P_);

        obs.conduction_density_profile = Eigen::VectorXd::Zero(L);
        obs.conduction_sz_profile = Eigen::VectorXd::Zero(L);
        obs.f_spin_sz_profile = Eigen::VectorXd::Zero(L);
        for (int i = 0; i < L; ++i) {
            const double nu = 0.5 * (1.0 - zv(3 * i));
            const double nd = 0.5 * (1.0 - zv(3 * i + 1));
            obs.conduction_density_profile(i) = nu + nd;
            obs.conduction_sz_profile(i) = 0.5 * (nu - nd);
            obs.f_spin_sz_profile(i) = 0.5 * zv(3 * i + 2);
        }
        obs.measured_n_elec = obs.conduction_density_profile.sum();
        obs.measured_two_sz = 2.0 * (obs.conduction_sz_profile.sum() + obs.f_spin_sz_profile.sum());

        BitPackedPauliSumCpp c_tab(P_);
        struct MetaEntry { int i; int j; double w; int idx; };
        std::vector<MetaEntry> m_ff, m_cf, m_cc;
        std::vector<std::pair<int, int>> m_docc;

        for (int i = 0; i < L; ++i) {
            for (int j = i + 1; j < L; ++j) {
                for (int ax : {1, 2, 3}) {
                    m_ff.push_back({i, j, 0.25, c_tab.num_terms});
                    c_tab.add_term(1.0, {{3 * i + 2, ax}, {3 * j + 2, ax}});
                }
            }
        }
        for (int i = 0; i < L; ++i) {
            const int qu = 3 * i, qd = 3 * i + 1;
            for (int j = 0; j < L; ++j) {
                const int qf = 3 * j + 2;
                m_cf.push_back({i, j, 0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qu, 1}, {qd, 1}, {qf, 1}});
                m_cf.push_back({i, j, 0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qu, 3}, {qd, 3}, {qf, 1}});
                m_cf.push_back({i, j, 0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qu, 1}, {qd, 3}, {qf, 3}});
                m_cf.push_back({i, j, -0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qu, 3}, {qd, 1}, {qf, 3}});
                m_cf.push_back({i, j, -0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qu, 2}, {qf, 2}});
                m_cf.push_back({i, j, 0.125, c_tab.num_terms}); c_tab.add_term(1.0, {{qd, 2}, {qf, 2}});
            }
            m_docc.emplace_back(i, c_tab.num_terms);
            c_tab.add_term(1.0, {{qu, 2}, {qd, 2}});
        }
        for (int i = 0; i < L; ++i) {
            for (int j = i + 1; j < L; ++j) {
                auto [_, sub] = fermion_monomial_hermitian_bitpacked_cpp(
                    2 * L, {{2 * i, true}, {2 * i + 1, false}, {2 * j + 1, true}, {2 * j, false}}, cd(1.0, 0.0)
                );
                for (int r = 0; r < sub.num_terms; ++r) {
                    std::vector<std::pair<int, int>> ops;
                    for (int m = 0; m < 2 * L; ++m) {
                        const int pc = sub.pauli_at(r, m);
                        if (pc != 0) ops.emplace_back(3 * (m / 2) + (m % 2), pc);
                    }
                    m_cc.push_back({i, j, sub.signed_weight(r), c_tab.num_terms});
                    c_tab.add_term(1.0, ops);
                }
                for (int su = 0; su < 2; ++su) {
                    for (int sd = 0; sd < 2; ++sd) {
                        const double sg = (su == 0 ? 1.0 : -1.0) * (sd == 0 ? 1.0 : -1.0);
                        m_cc.push_back({i, j, 0.0625 * sg, c_tab.num_terms});
                        c_tab.add_term(1.0, {{3 * i + su, 2}, {3 * j + sd, 2}});
                    }
                }
            }
        }
        Eigen::VectorXd cv = measure_table_mps_(P_, c_tab, clifford_gates, tensors);
        obs.c_ff_matrix = Eigen::MatrixXd::Zero(L, L);
        for (int i = 0; i < L; ++i) obs.c_ff_matrix(i, i) = 0.75;
        for (const auto& e : m_ff) {
            const double v = e.w * cv(e.idx);
            obs.c_ff_matrix(e.i, e.j) += v;
            obs.c_ff_matrix(e.j, e.i) += v;
        }
        obs.c_cf_matrix = Eigen::MatrixXd::Zero(L, L);
        for (const auto& e : m_cf) obs.c_cf_matrix(e.i, e.j) += e.w * cv(e.idx);

        obs.conduction_double_occupancy_profile = Eigen::VectorXd::Zero(L);
        for (const auto& [i, idx] : m_docc) {
            obs.conduction_double_occupancy_profile(i) = 0.25 * (1.0 - zv(3 * i) - zv(3 * i + 1) + cv(idx));
        }
        obs.c_cc_matrix = Eigen::MatrixXd::Zero(L, L);
        for (int i = 0; i < L; ++i) {
            obs.c_cc_matrix(i, i) = 0.75 * (obs.conduction_density_profile(i) - 2.0 * obs.conduction_double_occupancy_profile(i));
        }
        for (const auto& e : m_cc) {
            const double v = e.w * cv(e.idx);
            obs.c_cc_matrix(e.i, e.j) += v;
            obs.c_cc_matrix(e.j, e.i) += v;
        }

        out_inc->energy = pen_e;
        out_inc->penalized_energy = pen_e;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);
        if (compute_variance && P_ <= 30 && h_phys.num_terms <= 240) {
            finalize_variance_(h_phys, c_phys, *out_inc);
        }
    }
};

// ============================================================================
// 3. PeriodicAndersonCpp — 1D Periodic Anderson Model Engine
// ============================================================================
struct PeriodicAndersonObservablesCpp {
    int n_sites = 4;
    int n_orbitals = 8;
    int num_qubits = 16;
    bool periodic = false;
    double t = 1.0;
    double t_f = 0.0;
    double V_hyb = 0.6;
    double U = 6.0;
    double eps_f = -3.0;
    double hz = 0.0;
    int n_up = 4;
    int n_down = 4;
    int n_elec = 8;
    int64_t sector_dimension = 0;
    int lanczos_iterations = 0;

    double energy = 0.0;
    double energy_per_cell = 0.0;
    double energy_per_spin = 0.0;
    double penalized_energy = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double first_excited_energy = std::numeric_limits<double>::quiet_NaN();
    double intra_sector_gap = std::numeric_limits<double>::quiet_NaN();
    double spin_gap = std::numeric_limits<double>::quiet_NaN();
    double half_cut_entropy = 0.0;
    double schrieffer_wolff_J_K = std::numeric_limits<double>::quiet_NaN();

    std::string method = "ed";
    int chi_max = 0;
    int n_sweeps = 0;
    double penalty_weight = 0.0;
    double measured_n_elec = 0.0;
    double fermion_parity_expectation = 1.0;
    Eigen::VectorXd mps_bond_entropies;
    double mps_max_entropy = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;

    Eigen::VectorXd conduction_density_profile;
    Eigen::VectorXd f_density_profile;
    Eigen::VectorXd conduction_double_occupancy_profile;
    Eigen::VectorXd f_double_occupancy_profile;
    double mean_f_double_occupancy = 0.0;
    Eigen::VectorXd f_local_moment_s2_profile;
    double mean_f_local_moment_s2 = 0.0;
    Eigen::VectorXd cf_hybridization_profile;
    double mean_cf_hybridization = 0.0;
    Eigen::MatrixXd c_ff_matrix;
    Eigen::MatrixXd c_cc_matrix;
    Eigen::MatrixXd c_cf_matrix;

    bool has_spectral = false;
    int probe_cell = 0;
    double spectral_eta = 0.08;
    Eigen::VectorXd omega_grid;
    Eigen::VectorXd spectral_A_c;
    Eigen::VectorXd spectral_A_f;
    double spectral_sum_rule_c = std::numeric_limits<double>::quiet_NaN();
    double spectral_sum_rule_f = std::numeric_limits<double>::quiet_NaN();
    double quasiparticle_pole_gap_c = std::numeric_limits<double>::quiet_NaN();
    double quasiparticle_pole_gap_f = std::numeric_limits<double>::quiet_NaN();
    double free_fermion_spectral_max_error = std::numeric_limits<double>::quiet_NaN();
    double elapsed_s = 0.0;
};

class PeriodicAndersonCpp {
public:
    static constexpr int64_t kMaxPamSectorEdDim = 860000;
    using RowMajorMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;

    struct PamIncumbentState : public CampsStmIncumbentBase {
        double penalized_energy = std::numeric_limits<double>::infinity();
        PeriodicAndersonObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    PeriodicAndersonCpp(
        int n_sites = 4,
        bool periodic = false,
        double t = 1.0,
        double t_f = 0.0,
        double V_hyb = 0.6,
        double U = 6.0,
        double eps_f = std::numeric_limits<double>::quiet_NaN(),
        double hz = 0.0,
        int n_up = -1,
        int n_down = -1
    )
        : n_sites_(n_sites),
          n_orbitals_(2 * n_sites),
          periodic_(periodic),
          P_(4 * n_sites),
          t_(t),
          t_f_(t_f),
          V_hyb_(V_hyb),
          U_(U),
          eps_f_(std::isnan(eps_f) ? (-0.5 * U) : eps_f),
          hz_(hz) {
        if (n_sites_ < 2 || P_ > 256) {
            throw std::invalid_argument("PeriodicAndersonCpp requires 2 <= n_sites <= 64");
        }
        n_up_ = (n_up >= 0) ? n_up : n_sites_;
        n_down_ = (n_down >= 0) ? n_down : n_sites_;
        if (n_up_ < 0 || n_up_ > n_orbitals_ || n_down_ < 0 || n_down_ > n_orbitals_) {
            throw std::invalid_argument("(n_up, n_down) out of range [0, 2*n_sites]");
        }
        n_elec_ = n_up_ + n_down_;
        for (int i = 0; i < n_sites_ - 1; ++i) bonds_.emplace_back(i, i + 1);
        if (periodic_ && n_sites_ > 2) bonds_.emplace_back(n_sites_ - 1, 0);
        sector_dim_ = binom_i64_(n_orbitals_, n_up_) * binom_i64_(n_orbitals_, n_down_);
    }

    int n_sites() const noexcept { return n_sites_; }
    int n_orbitals() const noexcept { return n_orbitals_; }
    bool periodic() const noexcept { return periodic_; }
    int num_qubits() const noexcept { return P_; }
    int n_up() const noexcept { return n_up_; }
    int n_down() const noexcept { return n_down_; }
    int n_elec() const noexcept { return n_elec_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }
    double schrieffer_wolff_J_K() const noexcept {
        if (eps_f_ < -1e-12 && (eps_f_ + U_) > 1e-12) {
            return 2.0 * V_hyb_ * V_hyb_ * (1.0 / (-eps_f_) + 1.0 / (eps_f_ + U_));
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    PeriodicAndersonObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        bool compute_spectral = true,
        int n_lanczos_spectral = 80,
        double omega_min = -8.0,
        double omega_max = 8.0,
        int n_omega = 321,
        double eta = 0.12,
        int probe_cell = -1,
        int max_iter = 160,
        double tol = 1e-11,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        if (sector_dim_ <= 0 || sector_dim_ > kMaxPamSectorEdDim) {
            throw std::invalid_argument("PeriodicAndersonCpp sector dimension exceeds 860,000 limit");
        }
        const int p_cell = (probe_cell >= 0) ? probe_cell : (periodic_ ? 0 : (n_sites_ / 2));
        if (p_cell < 0 || p_cell >= n_sites_) {
            throw std::invalid_argument("probe_cell out of range");
        }

        PamSectorOps ops0 = build_sector_ops_(n_up_, n_down_);
        auto [evals, evecs, iters] = reorth_real_lanczos_lowest_cpp(
            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                ops0.apply(vin, vout);
            },
            ops0.dim,
            compute_gap ? 2 : 1,
            max_iter,
            tol,
            seed
        );

        PeriodicAndersonObservablesCpp obs;
        obs.n_sites = n_sites_;
        obs.n_orbitals = n_orbitals_;
        obs.num_qubits = P_;
        obs.periodic = periodic_;
        obs.t = t_; obs.t_f = t_f_; obs.V_hyb = V_hyb_; obs.U = U_; obs.eps_f = eps_f_; obs.hz = hz_;
        obs.n_up = n_up_; obs.n_down = n_down_; obs.n_elec = n_elec_;
        obs.sector_dimension = sector_dim_;
        obs.lanczos_iterations = iters;
        obs.energy = evals(0);
        obs.energy_per_cell = obs.energy / static_cast<double>(n_sites_);
        obs.energy_per_spin = obs.energy / static_cast<double>(P_);
        obs.energy_variance = 0.0;
        obs.schrieffer_wolff_J_K = schrieffer_wolff_J_K();
        if (evals.size() >= 2) {
            obs.first_excited_energy = evals(1);
            obs.intra_sector_gap = evals(1) - evals(0);
        }

        if (compute_gap && std::abs(hz_) < 1e-14 && n_up_ == n_down_ && n_up_ + 1 <= n_orbitals_ && n_down_ >= 1) {
            const int64_t dsp = binom_i64_(n_orbitals_, n_up_ + 1) * binom_i64_(n_orbitals_, n_down_ - 1);
            if (dsp > 0 && dsp <= kMaxPamSectorEdDim) {
                PamSectorOps ops_sp = build_sector_ops_(n_up_ + 1, n_down_ - 1);
                auto [ev_sp, _, __] = reorth_real_lanczos_lowest_cpp(
                    [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                        ops_sp.apply(vin, vout);
                    },
                    ops_sp.dim, 1, max_iter, tol, seed + 19ULL
                );
                obs.spin_gap = ev_sp(0) - obs.energy;
            }
        }

        const Eigen::Map<const RowMajorMat> p2d(evecs.col(0).data(), ops0.du, ops0.dd);
        evaluate_ed_observables_(ops0, p2d, obs);

        if (compute_spectral) {
            obs.has_spectral = true;
            obs.probe_cell = p_cell;
            obs.spectral_eta = eta;
            const int nw = std::max(11, n_omega);
            obs.omega_grid = Eigen::VectorXd::LinSpaced(nw, omega_min, omega_max);
            Eigen::VectorXcd gc = Eigen::VectorXcd::Zero(nw);
            Eigen::VectorXcd gf = Eigen::VectorXcd::Zero(nw);
            double wc_sum = 0.0, wf_sum = 0.0;
            std::vector<double> pc_pos, pc_neg, pf_pos, pf_neg;

            std::map<std::pair<int, int>, PamSectorOps> adj_cache;
            auto get_adj = [&](int nu_t, int nd_t) -> const PamSectorOps* {
                if (nu_t < 0 || nu_t > n_orbitals_ || nd_t < 0 || nd_t > n_orbitals_) return nullptr;
                const int64_t da = binom_i64_(n_orbitals_, nu_t) * binom_i64_(n_orbitals_, nd_t);
                if (da <= 0 || da > kMaxPamSectorEdDim * 2) return nullptr;
                auto it = adj_cache.find({nu_t, nd_t});
                if (it == adj_cache.end()) {
                    it = adj_cache.emplace(std::make_pair(nu_t, nd_t), build_sector_ops_(nu_t, nd_t)).first;
                }
                return &it->second;
            };

            const std::vector<int> spins = (n_up_ == n_down_ && std::abs(hz_) < 1e-14) ? std::vector<int>{0} : std::vector<int>{0, 1};
            const double sw_fac = (spins.size() == 1) ? 1.0 : 0.5;

            for (int s : spins) {
                for (bool is_add : {true, false}) {
                    const int nu_t = n_up_ + ((s == 0) ? (is_add ? 1 : -1) : 0);
                    const int nd_t = n_down_ + ((s == 1) ? (is_add ? 1 : -1) : 0);
                    const PamSectorOps* adj = get_adj(nu_t, nd_t);
                    if (adj == nullptr) continue;

                    for (bool is_f : {false, true}) {
                        const int orb = 2 * p_cell + (is_f ? 1 : 0);
                        Eigen::VectorXd phi = apply_mode_op_(p2d, ops0, *adj, orb, s, is_add);
                        auto [poles, weights] = lanczos_poles_real_(
                            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                                adj->apply(vin, vout);
                            },
                            phi, obs.energy, is_add, n_lanczos_spectral, tol
                        );
                        if (poles.size() == 0) continue;
                        for (int ip = 0; ip < poles.size(); ++ip) {
                            const double wp = weights(ip);
                            const double pp = poles(ip);
                            if (wp <= 0.0) continue;
                            for (int iw = 0; iw < nw; ++iw) {
                                const std::complex<double> z(obs.omega_grid(iw) - pp, eta);
                                if (is_f) gf(iw) += sw_fac * wp / z;
                                else gc(iw) += sw_fac * wp / z;
                            }
                            if (is_f) {
                                wf_sum += sw_fac * wp;
                                if (wp > 1e-4) {
                                    if (is_add) pf_pos.push_back(pp);
                                    else pf_neg.push_back(pp);
                                }
                            } else {
                                wc_sum += sw_fac * wp;
                                if (wp > 1e-4) {
                                    if (is_add) pc_pos.push_back(pp);
                                    else pc_neg.push_back(pp);
                                }
                            }
                        }
                    }
                }
            }
            constexpr double kPi = 3.14159265358979323846;
            obs.spectral_A_c = (-gc.imag()) / kPi;
            obs.spectral_A_f = (-gf.imag()) / kPi;
            obs.spectral_sum_rule_c = wc_sum;
            obs.spectral_sum_rule_f = wf_sum;
            if (!pc_pos.empty() && !pc_neg.empty()) {
                obs.quasiparticle_pole_gap_c =
                    *std::min_element(pc_pos.begin(), pc_pos.end()) - *std::max_element(pc_neg.begin(), pc_neg.end());
            }
            if (!pf_pos.empty() && !pf_neg.empty()) {
                obs.quasiparticle_pole_gap_f =
                    *std::min_element(pf_pos.begin(), pf_pos.end()) - *std::max_element(pf_neg.begin(), pf_neg.end());
            }
            if (std::abs(U_) < 1e-13) {
                auto [ac_ref, af_ref] = free_fermion_spectral_ref_(obs.omega_grid, eta, p_cell);
                obs.free_fermion_spectral_max_error = std::max(
                    (obs.spectral_A_c - ac_ref).cwiseAbs().maxCoeff(),
                    (obs.spectral_A_f - af_ref).cwiseAbs().maxCoeff()
                );
            }
        }

        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    PeriodicAndersonObservablesCpp run_camps(
        const std::string& method = "camps",
        int chi_max = 24,
        int n_sweeps = 8,
        double penalty_weight = -1.0,
        bool compute_variance = true,
        uint64_t seed = 42ULL,
        int n_trials = 2
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        const int mode = (method == "mps" || method == "dmrg") ? 0 : ((method == "camps_u1" || method == "u1_camps") ? 1 : 2);
        const double lam = (penalty_weight > 0.0)
                               ? penalty_weight
                               : std::max(6.0, 2.5 * (std::abs(t_) + std::abs(V_hyb_) + 0.5 * std::abs(U_)));

        BitPackedPauliSumCpp h_phys(P_), h_pen(P_);
        double c_phys = 0.0, c_pen = 0.0;
        build_pauli_hamiltonian_(0.0, h_phys, c_phys);
        build_pauli_hamiltonian_(lam, h_pen, c_pen);

        const int nt = std::max(1, n_trials);
        std::vector<PamIncumbentState> trials(static_cast<size_t>(nt));
        const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
        const int nw = std::min(nt, static_cast<int>(std::min(hw, 16U)));
        std::atomic<int> nxt{0};
        auto worker = [&]() {
            while (true) {
                const int tr = nxt.fetch_add(1, std::memory_order_relaxed);
                if (tr >= nt) break;
                run_single_trial_(
                    h_phys, c_phys, h_pen, c_pen, lam, mode, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr), nullptr, &trials[static_cast<size_t>(tr)], false
                );
            }
        };
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        } else {
            worker();
        }

        size_t best_i = 0;
        for (size_t i = 1; i < trials.size(); ++i) {
            if (trials[i].penalized_energy < trials[best_i].penalized_energy) best_i = i;
        }
        auto& winner = trials[best_i];
        if (compute_variance && P_ <= 28 && h_phys.num_terms <= 240) {
            finalize_variance_(h_phys, c_phys, winner);
        }
        winner.obs.method = (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps");
        winner.obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(winner.obs);
    }

    static std::tuple<std::vector<PeriodicAndersonObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int n_sites,
        bool periodic,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_t = 1.0,
        double base_t_f = 0.0,
        double base_V_hyb = 0.6,
        double base_U = 6.0,
        double base_eps_f = -3.0,
        bool symmetric_eps_f = true,
        double base_hz = 0.0,
        int n_up = -1,
        int n_down = -1,
        int chi_max = 24,
        int n_sweeps = 8,
        int mode = 2,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        uint64_t seed = 42ULL
    ) {
        using NodeT = CampsFieldStmNode;
        using Shot = Transactional::Snapshot<NodeT>;
        using Tr = Transactional::Transaction<NodeT>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts < 1) return {{}, 0, 0, 0.0};
        const int nt = std::max(1, n_trials);

        struct ScanItem {
            std::unique_ptr<PeriodicAndersonCpp> model;
            BitPackedPauliSumCpp h_phys;
            BitPackedPauliSumCpp h_pen;
            double c_phys = 0.0;
            double c_pen = 0.0;
            double lam = 6.0;
            explicit ScanItem(int p) : h_phys(p), h_pen(p) {}
        };
        std::vector<ScanItem> items;
        items.reserve(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double tv = base_t, tfv = base_t_f, vhv = base_V_hyb, uv = base_U, efv = base_eps_f, hzv = base_hz;
            const double pv = values(i);
            if (param_name == "U") {
                uv = pv;
                if (symmetric_eps_f) efv = -0.5 * uv;
            } else if (param_name == "V_hyb") vhv = pv;
            else if (param_name == "eps_f") efv = pv;
            else if (param_name == "t") tv = pv;
            else if (param_name == "t_f") tfv = pv;
            else if (param_name == "hz") hzv = pv;
            else throw std::invalid_argument("Unsupported PeriodicAndersonCpp scan parameter: " + param_name);

            ScanItem it(4 * n_sites);
            it.model = std::make_unique<PeriodicAndersonCpp>(n_sites, periodic, tv, tfv, vhv, uv, efv, hzv, n_up, n_down);
            it.lam = std::max(6.0, 2.5 * (std::abs(tv) + std::abs(vhv) + 0.5 * std::abs(uv)));
            it.model->build_pauli_hamiltonian_(0.0, it.h_phys, it.c_phys);
            it.model->build_pauli_hamiltonian_(it.lam, it.h_pen, it.c_pen);
            items.push_back(std::move(it));
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        const int total_tasks = n_pts * nt;
        auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
        for (int i = 0; i < n_pts; ++i)
            for (int tr = 0; tr < nt; ++tr)
                task_q->push((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(tr));

        const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
        const int nw = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));
        auto done_tasks = std::make_shared<std::atomic<int>>(0);
        auto run_h = current_thread_run_handle();
        const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_tasks + total_coop_tasks;
        if (run_h) {
            run_h->attach_camps_scan(param_name, values, static_cast<double>(4 * n_sites), stm_nodes, grand_total);
            run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
        }
        auto phase1 = [&]() {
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
                const auto& it = items[static_cast<size_t>(i)];
                local_shared_ptr<PamIncumbentState> cand(new PamIncumbentState());
                it.model->run_single_trial_(
                    it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, mode, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(i),
                    nullptr, cand.get(), false
                );
                cand->physical_energy = cand->obs.energy;
                cand->half_cut_entropy = cand->obs.half_cut_entropy;
                cand->max_entropy = cand->obs.mps_max_entropy;
                cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                cand->disentangle_moves = cand->obs.disentangle_moves;
                if (run_h && run_h->stop_requested()) break;
                stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                    auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                    pl.generation += 1;
                    return true;
                });
                done_tasks->fetch_add(1, std::memory_order_release);
            }
        };
        {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(phase1);
            phase1();
            for (auto& th : pool) th.join();
        }
        if (run_h) run_h->check_or_throw_stopped();

        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(3, n_sweeps / 2);
            for (int rd = 0; rd < coop_rounds; ++rd) {
                std::vector<uint64_t> ctoks;
                for (int i = 0; i < n_pts; ++i) {
                    if (i > 0) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                    if (i + 1 < n_pts) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                }
                const int ccnt = static_cast<int>(ctoks.size());
                auto cq = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                for (uint64_t ct : ctoks) cq->push(ct);
                auto done_c = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_tasks + rd * ccnt, done_c, grand_total);
                }
                const int nwc = std::min(ccnt, static_cast<int>(std::min(hw, 24U)));
                auto cworker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_c->load(std::memory_order_acquire) < ccnt) {
                        const uint64_t tok = cq->atomicPopAny();
                        if (tok == 0ULL) {
                            if (run_h && run_h->stop_requested()) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int nb = static_cast<int>(tok & 0xFFFFULL);
                        local_shared_ptr<CampsStmIncumbentBase> nb_base;
                        { Shot shot(*stm_nodes[static_cast<size_t>(nb)]); nb_base = shot[*stm_nodes[static_cast<size_t>(nb)]].incumbent; }
                        if (nb_base) {
                            const auto* nb_st = static_cast<const PamIncumbentState*>(nb_base.get());
                            const auto& it = items[static_cast<size_t>(i)];
                            local_shared_ptr<PamIncumbentState> cand(new PamIncumbentState());
                            it.model->run_single_trial_(
                                it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, mode, chi_max, warm_sweeps,
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1)),
                                nb_st, cand.get(), false
                            );
                            cand->physical_energy = cand->obs.energy;
                            cand->half_cut_entropy = cand->obs.half_cut_entropy;
                            cand->max_entropy = cand->obs.mps_max_entropy;
                            cand->max_bond_dim_used = cand->obs.max_bond_dim_used;
                            cand->disentangle_moves = cand->obs.disentangle_moves;
                            if (run_h && run_h->stop_requested()) break;
                            stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                                if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                                pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                pl.generation += 1;
                                pl.coop_improvements += 1;
                                return true;
                            });
                        }
                        done_c->fetch_add(1, std::memory_order_release);
                    }
                };
                std::vector<std::thread> pool;
                for (int w = 1; w < nwc; ++w) pool.emplace_back(cworker);
                cworker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }

        std::vector<PeriodicAndersonObservablesCpp> out(static_cast<size_t>(n_pts));
        int64_t total_commits = 0, total_coop = 0;
        std::vector<PamIncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<PamIncumbentState*>(
                static_cast<const PamIncumbentState*>(pl.incumbent.get())
            );
        }
        if (compute_variance && 4 * n_sites <= 28) {
            for (int i = 0; i < n_pts; ++i) {
                const auto& it = items[static_cast<size_t>(i)];
                if (it.h_phys.num_terms <= 240) it.model->finalize_variance_(it.h_phys, it.c_phys, *winners[static_cast<size_t>(i)]);
            }
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.method = (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps");
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    int n_sites_ = 4;
    int n_orbitals_ = 8;
    bool periodic_ = false;
    int P_ = 16;
    double t_ = 1.0;
    double t_f_ = 0.0;
    double V_hyb_ = 0.6;
    double U_ = 6.0;
    double eps_f_ = -3.0;
    double hz_ = 0.0;
    int n_up_ = 4;
    int n_down_ = 4;
    int n_elec_ = 8;
    int64_t sector_dim_ = 0;
    std::vector<std::pair<int, int>> bonds_;

    struct HopTriplet {
        int src = 0;
        int dst = 0;
        double val = 0.0;
    };

    struct PamSectorOps {
        int du = 0;
        int dd = 0;
        int64_t dim = 0;
        std::vector<uint32_t> st_u, st_d;
        std::unordered_map<uint32_t, int> map_u, map_d;
        RowMajorMat v_diag;
        std::vector<HopTriplet> hop_u, hop_d;
        bool use_dense = false;
        RowMajorMat t_u_dense, t_d_dense;

        void apply(const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) const {
            vout.resize(dim);
            Eigen::Map<const RowMajorMat> x(vin.data(), du, dd);
            Eigen::Map<RowMajorMat> y(vout.data(), du, dd);
            y = v_diag.cwiseProduct(x);
            if (use_dense) {
                y.noalias() += t_u_dense * x;
                y.noalias() += x * t_d_dense.transpose();
            } else {
                for (const auto& h : hop_u) y.row(h.dst).noalias() += h.val * x.row(h.src);
                if (!hop_d.empty()) {
                    RowMajorMat xt = x.transpose();
                    RowMajorMat yt = RowMajorMat::Zero(dd, du);
                    for (const auto& h : hop_d) yt.row(h.dst).noalias() += h.val * xt.row(h.src);
                    y.noalias() += yt.transpose();
                }
            }
        }
    };

    static int64_t binom_i64_(int n, int k) noexcept {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        const int kk = std::min(k, n - k);
        int64_t r = 1;
        for (int i = 1; i <= kk; ++i) r = (r * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
        return r;
    }

    static std::vector<uint32_t> enumerate_masks_(int n_bits, int k_ones) {
        if (k_ones < 0 || k_ones > n_bits) return {};
        if (k_ones == 0) return {0U};
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(binom_i64_(n_bits, k_ones)));
        uint32_t cur = (uint32_t{1} << k_ones) - 1U;
        const uint32_t lim = uint32_t{1} << n_bits;
        while (cur < lim) {
            out.push_back(cur);
            const uint32_t c = cur & (~cur + 1U);
            const uint32_t r = cur + c;
            cur = (((r ^ cur) >> 2) / c) | r;
        }
        return out;
    }

    PamSectorOps build_sector_ops_(int nu, int nd) const {
        PamSectorOps op;
        op.st_u = enumerate_masks_(n_orbitals_, nu);
        op.st_d = enumerate_masks_(n_orbitals_, nd);
        op.du = static_cast<int>(op.st_u.size());
        op.dd = static_cast<int>(op.st_d.size());
        op.dim = static_cast<int64_t>(op.du) * op.dd;
        for (int r = 0; r < op.du; ++r) op.map_u[op.st_u[static_cast<size_t>(r)]] = r;
        for (int r = 0; r < op.dd; ++r) op.map_d[op.st_d[static_cast<size_t>(r)]] = r;

        std::vector<std::tuple<int, int, double>> hb;
        for (int i = 0; i < n_sites_; ++i) hb.emplace_back(2 * i, 2 * i + 1, V_hyb_);
        for (const auto& [i, j] : bonds_) {
            hb.emplace_back(2 * i, 2 * j, t_);
            if (std::abs(t_f_) > 1e-15) hb.emplace_back(2 * i + 1, 2 * j + 1, t_f_);
        }

        auto build_hops = [&](const std::vector<uint32_t>& st, const std::unordered_map<uint32_t, int>& mp) {
            std::vector<HopTriplet> hops;
            for (int r = 0; r < static_cast<int>(st.size()); ++r) {
                const uint32_t m = st[static_cast<size_t>(r)];
                std::map<int, double> row_e;
                for (const auto& [a, b, amp] : hb) {
                    if (std::abs(amp) <= 1e-15 || a == b) continue;
                    if (((m >> a) & 1U) == ((m >> b) & 1U)) continue;
                    const int lo = std::min(a, b), hi = std::max(a, b);
                    const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                    const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                    const int c = mp.at(m ^ (uint32_t{1} << a) ^ (uint32_t{1} << b));
                    row_e[c] += -amp * sgn;
                }
                for (const auto& [c, v] : row_e) {
                    if (std::abs(v) > 1e-15) hops.push_back({c, r, v});
                }
            }
            return hops;
        };
        op.hop_u = build_hops(op.st_u, op.map_u);
        op.hop_d = build_hops(op.st_d, op.map_d);

        op.use_dense = (std::max(op.du, op.dd) <= 24);
        if (op.use_dense) {
            op.t_u_dense = RowMajorMat::Zero(op.du, op.du);
            for (const auto& h : op.hop_u) op.t_u_dense(h.dst, h.src) += h.val;
            op.t_d_dense = RowMajorMat::Zero(op.dd, op.dd);
            for (const auto& h : op.hop_d) op.t_d_dense(h.dst, h.src) += h.val;
        }

        uint32_t f_mask = 0U;
        for (int i = 0; i < n_sites_; ++i) f_mask |= (uint32_t{1} << (2 * i + 1));

        op.v_diag.resize(op.du, op.dd);
        std::vector<uint32_t> fu_m(static_cast<size_t>(op.du)), fd_m(static_cast<size_t>(op.dd));
        std::vector<double> eu(static_cast<size_t>(op.du)), ed(static_cast<size_t>(op.dd));
        for (int r = 0; r < op.du; ++r) {
            fu_m[static_cast<size_t>(r)] = op.st_u[static_cast<size_t>(r)] & f_mask;
            eu[static_cast<size_t>(r)] = eps_f_ * static_cast<double>(std::popcount(fu_m[static_cast<size_t>(r)])) - 0.5 * hz_ * static_cast<double>(nu);
        }
        for (int c = 0; c < op.dd; ++c) {
            fd_m[static_cast<size_t>(c)] = op.st_d[static_cast<size_t>(c)] & f_mask;
            ed[static_cast<size_t>(c)] = eps_f_ * static_cast<double>(std::popcount(fd_m[static_cast<size_t>(c)])) + 0.5 * hz_ * static_cast<double>(nd);
        }
        for (int r = 0; r < op.du; ++r) {
            const uint32_t fum = fu_m[static_cast<size_t>(r)];
            const double eur = eu[static_cast<size_t>(r)];
            for (int c = 0; c < op.dd; ++c) {
                op.v_diag(r, c) = eur + ed[static_cast<size_t>(c)] + U_ * static_cast<double>(std::popcount(fum & fd_m[static_cast<size_t>(c)]));
            }
        }
        return op;
    }

    static Eigen::VectorXd apply_mode_op_(
        const Eigen::Ref<const RowMajorMat>& psi_2d,
        const PamSectorOps& src,
        const PamSectorOps& dst,
        int orbital,
        int spin,
        bool is_creation
    ) {
        RowMajorMat out = RowMajorMat::Zero(dst.du, dst.dd);
        const uint32_t bit = uint32_t{1} << orbital;
        const uint32_t low = bit - 1U;
        const uint32_t want = is_creation ? 0U : bit;

        if (spin == 0) {
            for (int r = 0; r < src.du; ++r) {
                const uint32_t m = src.st_u[static_cast<size_t>(r)];
                if ((m & bit) == want) {
                    const int rd = dst.map_u.at(m ^ bit);
                    const double sgn = (std::popcount(m & low) & 1) ? -1.0 : 1.0;
                    out.row(rd).noalias() += sgn * psi_2d.row(r);
                }
            }
        } else {
            const int nu = src.du > 0 ? std::popcount(src.st_u[0]) : 0;
            const double nu_s = (nu & 1) ? -1.0 : 1.0;
            for (int c = 0; c < src.dd; ++c) {
                const uint32_t m = src.st_d[static_cast<size_t>(c)];
                if ((m & bit) == want) {
                    const int cd_i = dst.map_d.at(m ^ bit);
                    const double sgn = ((std::popcount(m & low) & 1) ? -1.0 : 1.0) * nu_s;
                    out.col(cd_i).noalias() += sgn * psi_2d.col(c);
                }
            }
        }
        return Eigen::Map<const Eigen::VectorXd>(out.data(), dst.dim);
    }

    template <typename MatVecFn>
    static std::pair<Eigen::VectorXd, Eigen::VectorXd> lanczos_poles_real_(
        MatVecFn&& matvec,
        const Eigen::Ref<const Eigen::VectorXd>& phi,
        double e0,
        bool is_addition,
        int n_lanczos,
        double tol
    ) {
        const double norm2 = phi.squaredNorm();
        if (norm2 <= 1e-15 || phi.size() == 0) return {Eigen::VectorXd(), Eigen::VectorXd()};
        const int dim = static_cast<int>(phi.size());
        const int m_st = std::min(std::max(1, n_lanczos), dim);
        Eigen::MatrixXd V(dim, m_st);
        V.col(0) = phi / std::sqrt(norm2);
        std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
        Eigen::VectorXd w(dim);
        int k_used = m_st;
        for (int j = 0; j < m_st; ++j) {
            matvec(V.col(j), w);
            if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
            const double aj = V.col(j).dot(w);
            al[static_cast<size_t>(j)] = aj;
            w.noalias() -= aj * V.col(j);
            if (j > 0) {
                w.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).transpose() * w);
                w.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).transpose() * w);
            }
            const double bj = w.norm();
            if (bj < std::max(tol, 1e-12) || j == m_st - 1) {
                k_used = j + 1;
                break;
            }
            be[static_cast<size_t>(j)] = bj;
            V.col(j + 1) = w / bj;
        }
        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
        for (int r = 0; r < k_used; ++r) tm(r, r) = al[static_cast<size_t>(r)];
        for (int r = 0; r < k_used - 1; ++r) {
            tm(r, r + 1) = be[static_cast<size_t>(r)];
            tm(r + 1, r) = be[static_cast<size_t>(r)];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
        Eigen::VectorXd weights = norm2 * ts.eigenvectors().row(0).transpose().array().square().matrix();
        Eigen::VectorXd poles(k_used);
        if (is_addition) {
            poles = (ts.eigenvalues().array() - e0).matrix();
        } else {
            poles = (e0 - ts.eigenvalues().array()).matrix();
        }
        return {std::move(poles), std::move(weights)};
    }

    std::pair<Eigen::VectorXd, Eigen::VectorXd> free_fermion_spectral_ref_(
        const Eigen::VectorXd& om,
        double eta,
        int p_cell
    ) const {
        constexpr double kPi = 3.14159265358979323846;
        const int co = 2 * p_cell, fo = 2 * p_cell + 1;
        Eigen::VectorXd ac = Eigen::VectorXd::Zero(om.size());
        Eigen::VectorXd af = Eigen::VectorXd::Zero(om.size());
        for (int s = 0; s < 2; ++s) {
            const double sz_s = (s == 0) ? 0.5 : -0.5;
            Eigen::MatrixXd h1 = Eigen::MatrixXd::Zero(n_orbitals_, n_orbitals_);
            for (int i = 0; i < n_sites_; ++i) {
                h1(2 * i, 2 * i) = -hz_ * sz_s;
                h1(2 * i + 1, 2 * i + 1) = eps_f_ - hz_ * sz_s;
                h1(2 * i, 2 * i + 1) = -V_hyb_;
                h1(2 * i + 1, 2 * i) = -V_hyb_;
            }
            for (const auto& [i, j] : bonds_) {
                h1(2 * i, 2 * j) -= t_; h1(2 * j, 2 * i) -= t_;
                h1(2 * i + 1, 2 * j + 1) -= t_f_; h1(2 * j + 1, 2 * i + 1) -= t_f_;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h1);
            for (int k = 0; k < n_orbitals_; ++k) {
                const double ek = es.eigenvalues()(k);
                const double wc = es.eigenvectors()(co, k) * es.eigenvectors()(co, k);
                const double wf = es.eigenvectors()(fo, k) * es.eigenvectors()(fo, k);
                for (int iw = 0; iw < om.size(); ++iw) {
                    const double lor = (eta / kPi) / ((om(iw) - ek) * (om(iw) - ek) + eta * eta);
                    ac(iw) += 0.5 * wc * lor;
                    af(iw) += 0.5 * wf * lor;
                }
            }
        }
        return {std::move(ac), std::move(af)};
    }

    void evaluate_ed_observables_(
        const PamSectorOps& ops0,
        const Eigen::Ref<const RowMajorMat>& p2d,
        PeriodicAndersonObservablesCpp& obs
    ) const {
        const int L = n_sites_, norb = n_orbitals_, du = ops0.du, dd = ops0.dd;
        RowMajorMat psq = p2d.cwiseProduct(p2d);
        Eigen::VectorXd wu = psq.rowwise().sum();
        Eigen::VectorXd wd = psq.colwise().sum().transpose();

        Eigen::MatrixXd bu(du, norb), bd(dd, norb);
        for (int r = 0; r < du; ++r)
            for (int a = 0; a < norb; ++a) bu(r, a) = static_cast<double>((ops0.st_u[static_cast<size_t>(r)] >> a) & 1U);
        for (int c = 0; c < dd; ++c)
            for (int a = 0; a < norb; ++a) bd(c, a) = static_cast<double>((ops0.st_d[static_cast<size_t>(c)] >> a) & 1U);

        Eigen::VectorXd occ_u = bu.transpose() * wu;
        Eigen::VectorXd occ_d = bd.transpose() * wd;
        obs.conduction_density_profile = Eigen::VectorXd::Zero(L);
        obs.f_density_profile = Eigen::VectorXd::Zero(L);
        obs.conduction_double_occupancy_profile = Eigen::VectorXd::Zero(L);
        obs.f_double_occupancy_profile = Eigen::VectorXd::Zero(L);
        obs.f_local_moment_s2_profile = Eigen::VectorXd::Zero(L);
        obs.cf_hybridization_profile = Eigen::VectorXd::Zero(L);

        for (int i = 0; i < L; ++i) {
            obs.conduction_density_profile(i) = occ_u(2 * i) + occ_d(2 * i);
            obs.f_density_profile(i) = occ_u(2 * i + 1) + occ_d(2 * i + 1);
            obs.conduction_double_occupancy_profile(i) = bu.col(2 * i).dot(psq * bd.col(2 * i));
            obs.f_double_occupancy_profile(i) = bu.col(2 * i + 1).dot(psq * bd.col(2 * i + 1));
            obs.f_local_moment_s2_profile(i) = 0.75 * (obs.f_density_profile(i) - 2.0 * obs.f_double_occupancy_profile(i));
        }
        obs.mean_f_double_occupancy = obs.f_double_occupancy_profile.mean();
        obs.mean_f_local_moment_s2 = obs.f_local_moment_s2_profile.mean();

        Eigen::MatrixXd uu = bu.transpose() * wu.asDiagonal() * bu;
        Eigen::MatrixXd ddm = bd.transpose() * wd.asDiagonal() * bd;
        Eigen::MatrixXd ud = bu.transpose() * psq * bd;
        Eigen::MatrixXd c_orb = 0.25 * (uu + ddm - ud - ud.transpose());
        for (int a = 0; a < norb; ++a) {
            const double docc_a = bu.col(a).dot(psq * bd.col(a));
            c_orb(a, a) = 0.75 * (occ_u(a) + occ_d(a) - 2.0 * docc_a);
        }

        Eigen::MatrixXd rho_u = p2d * p2d.transpose();
        Eigen::MatrixXd rho_d = p2d.transpose() * p2d;

        for (int a = 0; a < norb; ++a) {
            for (int b = a + 1; b < norb; ++b) {
                const uint32_t bmask = ((uint32_t{1} << b) - 1U) ^ ((uint32_t{1} << (a + 1)) - 1U);
                const uint32_t bab = (uint32_t{1} << a) ^ (uint32_t{1} << b);
                std::vector<int> hu_d, hu_s, hd_d, hd_s;
                std::vector<double> su_v, sd_v;
                double hyb_u = 0.0, hyb_d = 0.0;

                for (int ru = 0; ru < du; ++ru) {
                    const uint32_t mu = ops0.st_u[static_cast<size_t>(ru)];
                    if (((mu >> b) & 1U) && !((mu >> a) & 1U)) {
                        const int rd = ops0.map_u.at(mu ^ bab);
                        const double s = (std::popcount(mu & bmask) & 1) ? -1.0 : 1.0;
                        hu_d.push_back(rd); hu_s.push_back(ru); su_v.push_back(s);
                        if ((a % 2 == 0) && (b == a + 1)) hyb_u += s * rho_u(rd, ru);
                    }
                }
                for (int rd_i = 0; rd_i < dd; ++rd_i) {
                    const uint32_t md = ops0.st_d[static_cast<size_t>(rd_i)];
                    if (((md >> a) & 1U) && !((md >> b) & 1U)) {
                        const int cd_i = ops0.map_d.at(md ^ bab);
                        const double s = (std::popcount(md & bmask) & 1) ? -1.0 : 1.0;
                        hd_d.push_back(cd_i); hd_s.push_back(rd_i); sd_v.push_back(s);
                        if ((a % 2 == 0) && (b == a + 1)) hyb_d += s * rho_d(cd_i, rd_i);
                    }
                }
                if ((a % 2 == 0) && (b == a + 1)) {
                    obs.cf_hybridization_profile(a / 2) = hyb_u + hyb_d;
                }
                if (!hu_d.empty() && !hd_d.empty()) {
                    double vab = 0.0;
                    for (size_t ui = 0; ui < hu_d.size(); ++ui) {
                        const int rud = hu_d[ui], rus = hu_s[ui];
                        const double su = su_v[ui];
                        double row_acc = 0.0;
                        for (size_t di = 0; di < hd_d.size(); ++di) {
                            row_acc += sd_v[di] * p2d(rud, hd_d[di]) * p2d(rus, hd_s[di]);
                        }
                        vab -= su * row_acc;
                    }
                    c_orb(a, b) += vab;
                    c_orb(b, a) += vab;
                }
            }
        }
        obs.mean_cf_hybridization = obs.cf_hybridization_profile.mean();

        obs.c_cc_matrix.resize(L, L);
        obs.c_ff_matrix.resize(L, L);
        obs.c_cf_matrix.resize(L, L);
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) {
                obs.c_cc_matrix(i, j) = c_orb(2 * i, 2 * j);
                obs.c_ff_matrix(i, j) = c_orb(2 * i + 1, 2 * j + 1);
                obs.c_cf_matrix(i, j) = c_orb(2 * i, 2 * j + 1);
            }
        }

        // Exact half-chain bipartite entanglement entropy across unit-cell cut L_A = L / 2
        const int la_orb = 2 * (L / 2);
        const int lb_orb = norb - la_orb;
        const uint32_t mask_a = (uint32_t{1} << la_orb) - 1U;
        std::map<std::pair<int, int>, std::unordered_map<uint32_t, int>> l_maps, r_maps;
        std::map<std::pair<int, int>, std::vector<std::tuple<int, int, double>>> ents_map;
        for (int iu = 0; iu < du; ++iu) {
            const uint32_t mu = ops0.st_u[static_cast<size_t>(iu)];
            const uint32_t ua = mu & mask_a, ub = mu >> la_orb;
            const int nua = std::popcount(ua), nub = n_up_ - nua;
            for (int id = 0; id < dd; ++id) {
                const double amp = p2d(iu, id);
                if (std::abs(amp) <= 1e-16) continue;
                const uint32_t md = ops0.st_d[static_cast<size_t>(id)];
                const uint32_t da = md & mask_a, db = md >> la_orb;
                const int nda = std::popcount(da);
                const double sgn = ((nda * nub) & 1) ? -1.0 : 1.0;
                const std::pair<int, int> key = {nua, nda};
                const uint32_t ca = (ua << la_orb) | da;
                const uint32_t cb = (ub << lb_orb) | db;
                auto& lm = l_maps[key];
                auto& rm = r_maps[key];
                int ia = static_cast<int>(lm.size());
                auto [it_a, ins_a] = lm.emplace(ca, ia);
                if (!ins_a) ia = it_a->second;
                int ib = static_cast<int>(rm.size());
                auto [it_b, ins_b] = rm.emplace(cb, ib);
                if (!ins_b) ib = it_b->second;
                ents_map[key].emplace_back(ia, ib, sgn * amp);
            }
        }
        double s_vn = 0.0;
        for (const auto& [key, ents] : ents_map) {
            Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(
                static_cast<int>(l_maps[key].size()), static_cast<int>(r_maps[key].size())
            );
            for (const auto& [ia, ib, amp] : ents) mat(ia, ib) += amp;
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(mat);
            for (int i = 0; i < svd.singularValues().size(); ++i) {
                const double p = svd.singularValues()(i) * svd.singularValues()(i);
                if (p > 1e-15) s_vn -= p * std::log(p);
            }
        }
        obs.half_cut_entropy = s_vn;
    }

    void build_pauli_hamiltonian_(double lam, BitPackedPauliSumCpp& out_tab, double& out_c0) const {
        std::map<PauliWordKey, double> acc;
        double c0 = 0.0;
        auto add_mono = [&](const std::vector<std::pair<int, bool>>& ops, double coeff) {
            if (std::abs(coeff) <= 1e-15) return;
            auto [sh, sub] = fermion_monomial_hermitian_bitpacked_cpp(P_, ops, std::complex<double>(coeff, 0.0));
            c0 += sh;
            for (int r = 0; r < sub.num_terms; ++r) {
                PauliWordKey k{sub.x_words[static_cast<size_t>(r)], sub.z_words[static_cast<size_t>(r)]};
                acc[k] += sub.signed_weight(r);
            }
        };
        auto add_z_pair = [&](double coeff, int qa, int qb) {
            if (std::abs(coeff) <= 1e-15) return;
            PauliWordKey k{};
            k.second[qa >> 6] |= (uint64_t{1} << (qa & 63));
            if (qb >= 0) k.second[qb >> 6] |= (uint64_t{1} << (qb & 63));
            acc[k] += coeff;
        };

        for (const auto& [i, j] : bonds_) {
            for (int s = 0; s < 2; ++s) {
                add_mono({{4 * i + s, true}, {4 * j + s, false}}, -2.0 * t_);
                if (std::abs(t_f_) > 1e-15) add_mono({{4 * i + 2 + s, true}, {4 * j + 2 + s, false}}, -2.0 * t_f_);
            }
        }
        for (int i = 0; i < n_sites_; ++i) {
            for (int s = 0; s < 2; ++s) {
                const double sz_s = (s == 0) ? 0.5 : -0.5;
                add_mono({{4 * i + s, true}, {4 * i + 2 + s, false}}, -2.0 * V_hyb_);
                if (std::abs(hz_) > 1e-15) add_mono({{4 * i + s, true}, {4 * i + s, false}}, -hz_ * sz_s);
                const double efs = eps_f_ - hz_ * sz_s;
                if (std::abs(efs) > 1e-15) add_mono({{4 * i + 2 + s, true}, {4 * i + 2 + s, false}}, efs);
            }
            if (std::abs(U_) > 1e-15) {
                add_mono({{4 * i + 2, true}, {4 * i + 2, false}, {4 * i + 3, true}, {4 * i + 3, false}}, U_);
            }
        }
        if (lam > 1e-15) {
            for (int s = 0; s < 2; ++s) {
                const int nt = (s == 0) ? n_up_ : n_down_;
                std::vector<int> qs;
                for (int o = 0; o < n_orbitals_; ++o) qs.push_back(2 * o + s);
                const double dc = 0.5 * static_cast<double>(qs.size()) - static_cast<double>(nt);
                c0 += lam * (dc * dc + 0.25 * static_cast<double>(qs.size()));
                if (std::abs(dc) > 1e-15) {
                    for (int q : qs) add_z_pair(-lam * dc, q, -1);
                }
                for (size_t a = 0; a < qs.size(); ++a)
                    for (size_t b = a + 1; b < qs.size(); ++b)
                        add_z_pair(0.5 * lam, qs[a], qs[b]);
            }
        }
        out_tab = BitPackedPauliSumCpp(P_);
        for (const auto& [k, v] : acc) {
            if (std::abs(v) <= 1e-15) continue;
            out_tab.x_words.push_back(k.first);
            out_tab.z_words.push_back(k.second);
            out_tab.signs.push_back(v < 0.0 ? 1 : 0);
            out_tab.weights.push_back(std::abs(v));
            ++out_tab.num_terms;
        }
        out_c0 = c0;
    }

    static void apply_2q_pauli_block_(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
        using cd = std::complex<double>;
        const int p0 = (pc >> 2) & 3, p1 = pc & 3;
        TwoSiteBlock mid;
        if (p1 == 0) mid = in;
        else if (p1 == 1) { mid[0] = in[1]; mid[1] = in[0]; mid[2] = in[3]; mid[3] = in[2]; }
        else if (p1 == 2) { mid[0] = in[0]; mid[1] = -in[1]; mid[2] = in[2]; mid[3] = -in[3]; }
        else { mid[0] = cd(0, -1) * in[1]; mid[1] = cd(0, 1) * in[0]; mid[2] = cd(0, -1) * in[3]; mid[3] = cd(0, 1) * in[2]; }

        if (p0 == 0) out = std::move(mid);
        else if (p0 == 1) { out[0] = std::move(mid[2]); out[1] = std::move(mid[3]); out[2] = std::move(mid[0]); out[3] = std::move(mid[1]); }
        else if (p0 == 2) { out[0] = std::move(mid[0]); out[1] = std::move(mid[1]); out[2] = -mid[2]; out[3] = -mid[3]; }
        else { out[0] = cd(0, -1) * mid[2]; out[1] = cd(0, -1) * mid[3]; out[2] = cd(0, 1) * mid[0]; out[3] = cd(0, 1) * mid[1]; }
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_left_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
        const SiteTensor& a_ten,
        int q
    ) {
        using cd = std::complex<double>;
        const int m = tab.num_terms, dr = static_cast<int>(a_ten[0].cols());
        local_shared_ptr<PooledComplexMatrixSlab> l_next(new PooledComplexMatrixSlab(m, dr, dr));
        const Eigen::MatrixXcd a0_h = a_ten[0].adjoint(), a1_h = a_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto lp = l_prev->mat(r);
            t0.noalias() = lp * a_ten[0];
            t1.noalias() = lp * a_ten[1];
            auto dst = l_next->mat(r);
            if (pc == 0) { dst.noalias() = a0_h * t0; dst.noalias() += a1_h * t1; }
            else if (pc == 1) { dst.noalias() = a0_h * t1; dst.noalias() += a1_h * t0; }
            else if (pc == 2) { dst.noalias() = a0_h * t0; dst.noalias() -= a1_h * t1; }
            else { dst.noalias() = a1_h * t0; dst.noalias() -= a0_h * t1; dst *= cd(0.0, 1.0); }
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
        const int m = tab.num_terms, dl = static_cast<int>(b_ten[0].rows());
        local_shared_ptr<PooledComplexMatrixSlab> r_prev(new PooledComplexMatrixSlab(m, dl, dl));
        const Eigen::MatrixXcd b0_h = b_ten[0].adjoint(), b1_h = b_ten[1].adjoint();
        Eigen::MatrixXcd t0, t1;
        for (int r = 0; r < m; ++r) {
            const int pc = tab.pauli_at(r, q);
            auto rn = r_next->mat(r);
            t0.noalias() = rn * b0_h;
            t1.noalias() = rn * b1_h;
            auto dst = r_prev->mat(r);
            if (pc == 0) { dst.noalias() = b_ten[0] * t0; dst.noalias() += b_ten[1] * t1; }
            else if (pc == 1) { dst.noalias() = b_ten[1] * t0; dst.noalias() += b_ten[0] * t1; }
            else if (pc == 2) { dst.noalias() = b_ten[0] * t0; dst.noalias() -= b_ten[1] * t1; }
            else { dst.noalias() = b_ten[0] * t1; dst.noalias() -= b_ten[1] * t0; dst *= cd(0.0, 1.0); }
        }
        return r_prev;
    }

    static Eigen::VectorXd measure_table_mps_(
        int P,
        BitPackedPauliSumCpp obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) {
        if (obs.num_terms == 0) return Eigen::VectorXd();
        if (!clifford_gates.empty()) obs.conjugate_gates_in_place(clifford_gates, true);
        local_shared_ptr<PooledComplexMatrixSlab> cur(new PooledComplexMatrixSlab(obs.num_terms, 1, 1, true));
        for (int q = 0; q < P; ++q) cur = contract_left_step_(obs, cur, tensors[static_cast<size_t>(q)], q);
        Eigen::VectorXd out(obs.num_terms);
        for (int r = 0; r < obs.num_terms; ++r) out(r) = std::real(cur->mat(r)(0, 0)) * obs.signed_weight(r);
        return out;
    }

    void finalize_variance_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        PamIncumbentState& inc
    ) const {
        auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_phys);
        const double e_phys = inc.obs.energy;
        const double h_off_exp = e_phys - c_phys;
        const double h2_off_exp =
            (h_off_sq.num_terms > 0) ? measure_table_mps_(P_, h_off_sq, inc.clifford_gates, inc.tensors).sum() : 0.0;
        const double h2_exp = (c_phys * c_phys) + (2.0 * c_phys * h_off_exp) + c0_sq + h2_off_exp;
        inc.obs.energy_variance = std::max(0.0, h2_exp - e_phys * e_phys);
    }

    void run_single_trial_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        const BitPackedPauliSumCpp& h_pen,
        double c_pen,
        double lam,
        int mode,
        int chi_max,
        int n_sweeps,
        uint64_t seed,
        const PamIncumbentState* warm_start,
        PamIncumbentState* out_inc,
        bool compute_variance
    ) const {
        using cd = std::complex<double>;
        const bool allow_clifford = (mode == 1 || mode == 2);
        const auto& coset_list = (mode == 1) ? get_cl2_u1_number_cosets_cpp() : get_cl2_parity_even_fermion_cosets_cpp();

        BitPackedPauliSumCpp h_eff = h_pen;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) h_eff.conjugate_gates_in_place(clifford_gates, true);
        } else {
            std::vector<int> occ(static_cast<size_t>(P_), 0);
            int ru = n_up_, rd = n_down_;
            for (int i = 0; i < n_sites_; ++i) {
                if ((i % 2 == 0) && ru > 0) { occ[static_cast<size_t>(4 * i + 2)] = 1; --ru; }
                else if ((i % 2 == 1) && rd > 0) { occ[static_cast<size_t>(4 * i + 3)] = 1; --rd; }
            }
            for (int i = 0; i < n_sites_; ++i) {
                if ((i % 2 == 1) && ru > 0) { occ[static_cast<size_t>(4 * i)] = 1; --ru; }
                if ((i % 2 == 0) && rd > 0) { occ[static_cast<size_t>(4 * i + 1)] = 1; --rd; }
            }
            for (int o = 0; o < n_orbitals_; ++o) {
                if (ru > 0 && occ[static_cast<size_t>(2 * o)] == 0) { occ[static_cast<size_t>(2 * o)] = 1; --ru; }
                if (rd > 0 && occ[static_cast<size_t>(2 * o + 1)] == 0) { occ[static_cast<size_t>(2 * o + 1)] = 1; --rd; }
            }

            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            const int chi0 = std::min(chi_max, 4);
            std::vector<int> dims(static_cast<size_t>(P_ + 1), 1);
            for (int k = 1; k < P_; ++k) dims[static_cast<size_t>(k)] = std::min(chi0, 1 << std::min({k, P_ - k, 8}));
            for (int q = 0; q < P_; ++q) {
                const int dl = dims[static_cast<size_t>(q)], dr = dims[static_cast<size_t>(q + 1)];
                for (int s = 0; s < 2; ++s) {
                    tensors[static_cast<size_t>(q)][s].resize(dl, dr);
                    for (int r = 0; r < dl; ++r)
                        for (int c = 0; c < dr; ++c)
                            tensors[static_cast<size_t>(q)][s](r, c) = 2e-2 * cd(nd(rng), nd(rng));
                }
                tensors[static_cast<size_t>(q)][occ[static_cast<size_t>(q)]](0, 0) += cd(1.0, 0.0);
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
            r_envs[static_cast<size_t>(q)] =
                contract_right_step_(h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q);
        }

        const int total_sweeps = std::max(1, n_sweeps);
        const int n_polish = (allow_clifford && total_sweeps >= 3) ? 1 : 0;
        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        double cur_pen_off = 0.0, prev_pen_off = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_bond = [&](int k, bool moving_right, bool allow_cl2) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
            const int vec_dim = 4 * dl * dr, blk_sz = dl * dr;

            std::array<double, 16> pure_w{};
            bool has_pure = false;
            std::vector<std::pair<int, Eigen::MatrixXcd>> l_col, r_col;
            struct GenT { double w; const cd* lp; const cd* rp; };
            std::array<std::vector<GenT>, 16> gen_g;
            std::array<Eigen::MatrixXcd, 16> l_acc, r_acc;
            std::array<bool, 16> hl{}, hr{};

            const auto& lm = left_masks[static_cast<size_t>(k)];
            const auto& rm = right_masks[static_cast<size_t>(k + 2)];
            const auto& ls = *l_envs[static_cast<size_t>(k)];
            const auto& rs = *r_envs[static_cast<size_t>(k + 2)];

            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                bool lid = true, rid = true;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & lm[w]) lid = false;
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & rm[w]) rid = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (lid && rid) { pure_w[static_cast<size_t>(pc)] += sw; has_pure = true; }
                else if (lid) {
                    if (!hr[static_cast<size_t>(pc)]) { r_acc[static_cast<size_t>(pc)] = sw * rs.mat(r); hr[static_cast<size_t>(pc)] = true; }
                    else r_acc[static_cast<size_t>(pc)].noalias() += sw * rs.mat(r);
                } else if (rid) {
                    if (!hl[static_cast<size_t>(pc)]) { l_acc[static_cast<size_t>(pc)] = sw * ls.mat(r); hl[static_cast<size_t>(pc)] = true; }
                    else l_acc[static_cast<size_t>(pc)].noalias() += sw * ls.mat(r);
                } else {
                    gen_g[static_cast<size_t>(pc)].push_back({sw, ls.mat(r).data(), rs.mat(r).data()});
                }
            }
            for (int pc = 0; pc < 16; ++pc) {
                if (hl[static_cast<size_t>(pc)]) l_col.emplace_back(pc, std::move(l_acc[static_cast<size_t>(pc)]));
                if (hr[static_cast<size_t>(pc)]) r_col.emplace_back(pc, std::move(r_acc[static_cast<size_t>(pc)]));
            }

            TwoSiteBlock p_th;
            Eigen::MatrixXcd tmp_lr(dl, dr);
            auto apply_mv = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock tin, tout;
                for (int s = 0; s < 4; ++s) {
                    tin[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                    tout[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
                }
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_w[static_cast<size_t>(pc)] == 0.0) continue;
                        apply_2q_pauli_block_(tin, pc, p_th);
                        for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += pure_w[static_cast<size_t>(pc)] * p_th[static_cast<size_t>(s)];
                    }
                }
                for (const auto& [pc, rm_s] : r_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * rm_s;
                }
                for (const auto& [pc, lm_s] : l_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += lm_s * p_th[static_cast<size_t>(s)];
                }
                for (int pc = 0; pc < 16; ++pc) {
                    if (gen_g[static_cast<size_t>(pc)].empty()) continue;
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (const auto& gt : gen_g[static_cast<size_t>(pc)]) {
                        Eigen::Map<const Eigen::MatrixXcd> l_m(gt.lp, dl, dl);
                        Eigen::Map<const Eigen::MatrixXcd> r_m(gt.rp, dr, dr);
                        for (int s = 0; s < 4; ++s) {
                            tmp_lr.noalias() = l_m * p_th[static_cast<size_t>(s)];
                            tout[static_cast<size_t>(s)].noalias() += gt.w * (tmp_lr * r_m);
                        }
                    }
                }
                vout.resize(vec_dim);
                for (int s = 0; s < 4; ++s) std::copy_n(tout[static_cast<size_t>(s)].data(), blk_sz, vout.data() + s * blk_sz);
            };

            Eigen::VectorXcd v0(vec_dim);
            for (int s = 0; s < 4; ++s) {
                Eigen::MatrixXcd blk = tensors[static_cast<size_t>(k)][(s >> 1) & 1] * tensors[static_cast<size_t>(k + 1)][s & 1];
                std::copy_n(blk.data(), blk_sz, v0.data() + s * blk_sz);
            }
            if (v0.norm() < 1e-14) v0.setOnes();
            v0.normalize();

            Eigen::VectorXcd v_opt(vec_dim);
            if (vec_dim <= 16) {
                Eigen::MatrixXcd hl_m(vec_dim, vec_dim);
                Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(vec_dim), hc(vec_dim);
                for (int c = 0; c < vec_dim; ++c) { ec(c) = 1.0; apply_mv(ec, hc); hl_m.col(c) = hc; ec(c) = 0.0; }
                hl_m = 0.5 * (hl_m + hl_m.adjoint().eval());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hl_m);
                cur_pen_off = es.eigenvalues()(0);
                v_opt = es.eigenvectors().col(0);
            } else {
                const int m_st = std::min(24, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_mv(V.col(j), w);
                    if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[static_cast<size_t>(j)] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) w.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).adjoint() * w);
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[static_cast<size_t>(r)];
                        for (int r = 0; r < j; ++r) { tm(r, r + 1) = be[static_cast<size_t>(r)]; tm(r + 1, r) = be[static_cast<size_t>(r)]; }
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
                    if (j + 1 < m_st) { be[static_cast<size_t>(j)] = bj; V.col(j + 1) = w / bj; }
                }
            }

            TwoSiteBlock th_opt;
            for (int s = 0; s < 4; ++s) th_opt[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + s * blk_sz, dl, dr);

            if (allow_cl2) {
                int best_c = 0;
                double best_score = std::numeric_limits<double>::infinity();
                TwoSiteBlock best_blk = th_opt;
                Eigen::MatrixXcd mat_cut(2 * dl, 2 * dr), gram;
                for (size_t ci = 0; ci < coset_list.size(); ++ci) {
                    TwoSiteBlock cand;
                    if (ci == 0) cand = th_opt;
                    else {
                        const Eigen::Matrix4cd& ud = coset_list[ci].u_dag;
                        for (int s = 0; s < 4; ++s)
                            cand[static_cast<size_t>(s)] = ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] + ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
                    }
                    mat_cut.topLeftCorner(dl, dr) = cand[0];
                    mat_cut.topRightCorner(dl, dr) = cand[1];
                    mat_cut.bottomLeftCorner(dl, dr) = cand[2];
                    mat_cut.bottomRightCorner(dl, dr) = cand[3];
                    if (2 * dl <= 2 * dr) gram.noalias() = mat_cut * mat_cut.adjoint();
                    else gram.noalias() = mat_cut.adjoint() * mat_cut;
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
                    if (ci == 0) best_score = score;
                    else if (score < best_score - 1e-9) { best_score = score; best_c = static_cast<int>(ci); best_blk = std::move(cand); }
                }
                if (best_c != 0) {
                    th_opt = std::move(best_blk);
                    const int q_map[2] = {k, k + 1};
                    std::vector<CliffordGateOp> remapped;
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
            bond_entropies(k) = std::max(0.0, s_vn);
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
                r_envs[static_cast<size_t>(k + 1)] =
                    contract_right_step_(h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1);
            }
        };

        for (int sw = 0; sw < total_sweeps; ++sw) {
            const bool allow_cl2 = allow_clifford && (sw < total_sweeps - n_polish);
            for (int k = 0; k < P_ - 1; ++k) solve_bond(k, true, allow_cl2);
            for (int k = P_ - 2; k >= 0; --k) solve_bond(k, false, allow_cl2);
            if (sw >= 2 && !allow_cl2 && std::abs(cur_pen_off - prev_pen_off) < 1e-9) break;
            prev_pen_off = cur_pen_off;
        }

        const double pen_e = c_pen + measure_table_mps_(P_, h_eff, {}, tensors).sum();
        const double phys_e = c_phys + ((h_phys.num_terms > 0) ? measure_table_mps_(P_, h_phys, clifford_gates, tensors).sum() : 0.0);

        PeriodicAndersonObservablesCpp obs;
        obs.n_sites = n_sites_;
        obs.n_orbitals = n_orbitals_;
        obs.num_qubits = P_;
        obs.periodic = periodic_;
        obs.t = t_; obs.t_f = t_f_; obs.V_hyb = V_hyb_; obs.U = U_; obs.eps_f = eps_f_; obs.hz = hz_;
        obs.n_up = n_up_; obs.n_down = n_down_; obs.n_elec = n_elec_;
        obs.sector_dimension = sector_dim_;
        obs.schrieffer_wolff_J_K = schrieffer_wolff_J_K();
        obs.chi_max = chi_max;
        obs.n_sweeps = n_sweeps;
        obs.penalty_weight = lam;
        obs.energy = phys_e;
        obs.penalized_energy = pen_e;
        obs.energy_per_cell = phys_e / static_cast<double>(n_sites_);
        obs.energy_per_spin = phys_e / static_cast<double>(P_);
        obs.mps_bond_entropies = bond_entropies;
        obs.mps_max_entropy = std::max(0.0, bond_entropies.maxCoeff());
        obs.half_cut_entropy = bond_entropies(P_ / 2 - 1);
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        obs.max_bond_dim_used = max_bd;

        BitPackedPauliSumCpp z_tab(P_);
        for (int q = 0; q < P_; ++q) z_tab.add_term(1.0, {{q, 2}});
        std::vector<std::pair<int, int>> fp_ops;
        for (int q = 0; q < P_; ++q) fp_ops.emplace_back(q, 2);
        z_tab.add_term(1.0, fp_ops);
        Eigen::VectorXd zv = measure_table_mps_(P_, z_tab, clifford_gates, tensors);
        obs.fermion_parity_expectation = zv(P_);

        Eigen::VectorXd occ_q = 0.5 * (Eigen::VectorXd::Ones(P_) - zv.head(P_));
        obs.measured_n_elec = occ_q.sum();
        obs.conduction_density_profile = Eigen::VectorXd::Zero(n_sites_);
        obs.f_density_profile = Eigen::VectorXd::Zero(n_sites_);
        for (int i = 0; i < n_sites_; ++i) {
            obs.conduction_density_profile(i) = occ_q(4 * i) + occ_q(4 * i + 1);
            obs.f_density_profile(i) = occ_q(4 * i + 2) + occ_q(4 * i + 3);
        }

        BitPackedPauliSumCpp c_tab(P_);
        std::vector<std::pair<int, int>> m_docc;
        for (int o = 0; o < n_orbitals_; ++o) {
            m_docc.emplace_back(o, c_tab.num_terms);
            c_tab.add_term(1.0, {{2 * o, 2}, {2 * o + 1, 2}});
        }
        struct OrbMeta { int a; int b; double w; int idx; };
        std::vector<OrbMeta> m_orb;
        for (int a = 0; a < n_orbitals_; ++a) {
            for (int b = a + 1; b < n_orbitals_; ++b) {
                auto [_, sub] = fermion_monomial_hermitian_bitpacked_cpp(
                    P_, {{2 * a, true}, {2 * a + 1, false}, {2 * b + 1, true}, {2 * b, false}}, cd(1.0, 0.0)
                );
                for (int r = 0; r < sub.num_terms; ++r) {
                    std::vector<std::pair<int, int>> ops;
                    for (int q = 0; q < P_; ++q) {
                        const int pc = sub.pauli_at(r, q);
                        if (pc != 0) ops.emplace_back(q, pc);
                    }
                    m_orb.push_back({a, b, sub.signed_weight(r), c_tab.num_terms});
                    c_tab.add_term(1.0, ops);
                }
                for (int sa = 0; sa < 2; ++sa) {
                    for (int sb = 0; sb < 2; ++sb) {
                        const double sg = (sa == 0 ? 1.0 : -1.0) * (sb == 0 ? 1.0 : -1.0);
                        m_orb.push_back({a, b, 0.0625 * sg, c_tab.num_terms});
                        c_tab.add_term(1.0, {{2 * a + sa, 2}, {2 * b + sb, 2}});
                    }
                }
            }
        }
        Eigen::VectorXd cv = measure_table_mps_(P_, c_tab, clifford_gates, tensors);
        Eigen::VectorXd docc_o = Eigen::VectorXd::Zero(n_orbitals_);
        for (const auto& [o, idx] : m_docc) {
            docc_o(o) = 0.25 * (1.0 - zv(2 * o) - zv(2 * o + 1) + cv(idx));
        }
        Eigen::MatrixXd c_orb = Eigen::MatrixXd::Zero(n_orbitals_, n_orbitals_);
        for (int o = 0; o < n_orbitals_; ++o) {
            c_orb(o, o) = 0.75 * ((occ_q(2 * o) + occ_q(2 * o + 1)) - 2.0 * docc_o(o));
        }
        for (const auto& e : m_orb) {
            const double v = e.w * cv(e.idx);
            c_orb(e.a, e.b) += v;
            c_orb(e.b, e.a) += v;
        }
        obs.conduction_double_occupancy_profile = Eigen::VectorXd::Zero(n_sites_);
        obs.f_double_occupancy_profile = Eigen::VectorXd::Zero(n_sites_);
        obs.f_local_moment_s2_profile = Eigen::VectorXd::Zero(n_sites_);
        obs.c_cc_matrix.resize(n_sites_, n_sites_);
        obs.c_ff_matrix.resize(n_sites_, n_sites_);
        obs.c_cf_matrix.resize(n_sites_, n_sites_);
        for (int i = 0; i < n_sites_; ++i) {
            obs.conduction_double_occupancy_profile(i) = docc_o(2 * i);
            obs.f_double_occupancy_profile(i) = docc_o(2 * i + 1);
            obs.f_local_moment_s2_profile(i) = c_orb(2 * i + 1, 2 * i + 1);
            for (int j = 0; j < n_sites_; ++j) {
                obs.c_cc_matrix(i, j) = c_orb(2 * i, 2 * j);
                obs.c_ff_matrix(i, j) = c_orb(2 * i + 1, 2 * j + 1);
                obs.c_cf_matrix(i, j) = c_orb(2 * i, 2 * j + 1);
            }
        }
        obs.mean_f_double_occupancy = obs.f_double_occupancy_profile.mean();
        obs.mean_f_local_moment_s2 = obs.f_local_moment_s2_profile.mean();

        out_inc->energy = pen_e;
        out_inc->penalized_energy = pen_e;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);
        if (compute_variance && P_ <= 28 && h_phys.num_terms <= 240) {
            finalize_variance_(h_phys, c_phys, *out_inc);
        }
    }
};

}  // namespace equipoise
