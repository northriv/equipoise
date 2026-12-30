// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include <exception>
#include <mutex>

#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <dispatch/dispatch.h>
#endif

#include "kame_concurrency.hpp"

namespace equipoise {

struct CliffordGateOp {
    // op: 0=H, 1=S, 2=SDG, 3=X, 4=Y, 5=Z, 6=CX
    int op = 0;
    int q0 = 0;
    int q1 = -1;
};

struct BitPackedPauliSumCpp {
    static constexpr int kWords = 4;  // Supports up to P <= 256 spins on stack

    int num_qubits = 0;
    int num_terms = 0;
    std::vector<std::array<uint64_t, kWords>> x_words;
    std::vector<std::array<uint64_t, kWords>> z_words;
    std::vector<uint8_t> signs;
    std::vector<double> weights;

    BitPackedPauliSumCpp() = default;
    explicit BitPackedPauliSumCpp(int p) : num_qubits(p) {
        if (p < 1 || p > kWords * 64) {
            throw std::invalid_argument("BitPackedPauliSumCpp supports num_qubits in [1, 256]");
        }
    }

    void add_term(double coeff, const std::vector<std::pair<int, int>>& ops) {
        // pauli code: 1=X, 2=Z, 3=Y
        std::array<uint64_t, kWords> xw{};
        std::array<uint64_t, kWords> zw{};
        uint8_t sgn = 0;
        double w = coeff;
        if (w < 0.0) {
            sgn = 1;
            w = -w;
        }
        for (const auto& [q, code] : ops) {
            int wi = q >> 6;
            uint64_t bit = uint64_t{1} << (q & 63);
            if (code & 1) xw[wi] |= bit;
            if (code & 2) zw[wi] |= bit;
        }
        x_words.push_back(xw);
        z_words.push_back(zw);
        signs.push_back(sgn);
        weights.push_back(w);
        ++num_terms;
    }

    int pauli_at(int m, int q) const noexcept {
        int wi = q >> 6;
        uint64_t bit = uint64_t{1} << (q & 63);
        int xb = (x_words[m][wi] & bit) ? 1 : 0;
        int zb = (z_words[m][wi] & bit) ? 1 : 0;
        return xb | (zb << 1);
    }

    double signed_weight(int m) const noexcept {
        return signs[m] ? -weights[m] : weights[m];
    }

    void conjugate_gate_in_place(const CliffordGateOp& g, bool adjoint = true) noexcept {
        const int wi0 = g.q0 >> 6;
        const int sh0 = g.q0 & 63;
        const uint64_t bit0 = uint64_t{1} << sh0;

        if (g.op == 0) {  // H
            for (int m = 0; m < num_terms; ++m) {
                uint64_t xb = (x_words[m][wi0] >> sh0) & 1ULL;
                uint64_t zb = (z_words[m][wi0] >> sh0) & 1ULL;
                signs[m] ^= static_cast<uint8_t>(xb & zb);
                if (xb != zb) {
                    x_words[m][wi0] ^= bit0;
                    z_words[m][wi0] ^= bit0;
                }
            }
        } else if (g.op == 1 || g.op == 2) {  // S or SDG
            bool heis_s = (g.op == 1 && adjoint) || (g.op == 2 && !adjoint);
            for (int m = 0; m < num_terms; ++m) {
                uint64_t xb = (x_words[m][wi0] >> sh0) & 1ULL;
                uint64_t zb = (z_words[m][wi0] >> sh0) & 1ULL;
                if (heis_s) {
                    signs[m] ^= static_cast<uint8_t>(xb & (1ULL ^ zb));
                } else {
                    signs[m] ^= static_cast<uint8_t>(xb & zb);
                }
                if (xb) z_words[m][wi0] ^= bit0;
            }
        } else if (g.op == 3) {  // X
            for (int m = 0; m < num_terms; ++m) {
                signs[m] ^= static_cast<uint8_t>((z_words[m][wi0] >> sh0) & 1ULL);
            }
        } else if (g.op == 4) {  // Y
            for (int m = 0; m < num_terms; ++m) {
                uint64_t xb = (x_words[m][wi0] >> sh0) & 1ULL;
                uint64_t zb = (z_words[m][wi0] >> sh0) & 1ULL;
                signs[m] ^= static_cast<uint8_t>(xb ^ zb);
            }
        } else if (g.op == 5) {  // Z
            for (int m = 0; m < num_terms; ++m) {
                signs[m] ^= static_cast<uint8_t>((x_words[m][wi0] >> sh0) & 1ULL);
            }
        } else if (g.op == 6) {  // CX(c=q0, t=q1)
            const int wi1 = g.q1 >> 6;
            const int sh1 = g.q1 & 63;
            const uint64_t bit1 = uint64_t{1} << sh1;
            for (int m = 0; m < num_terms; ++m) {
                uint64_t xc = (x_words[m][wi0] >> sh0) & 1ULL;
                uint64_t zc = (z_words[m][wi0] >> sh0) & 1ULL;
                uint64_t xt = (x_words[m][wi1] >> sh1) & 1ULL;
                uint64_t zt = (z_words[m][wi1] >> sh1) & 1ULL;
                signs[m] ^= static_cast<uint8_t>(xc & zt & (xt ^ zc ^ 1ULL));
                if (xc) x_words[m][wi1] ^= bit1;
                if (zt) z_words[m][wi0] ^= bit0;
            }
        }
    }

    void conjugate_gates_in_place(const std::vector<CliffordGateOp>& gates, bool adjoint = true) noexcept {
        if (adjoint) {
            for (const auto& g : gates) conjugate_gate_in_place(g, true);
        } else {
            for (auto it = gates.rbegin(); it != gates.rend(); ++it) conjugate_gate_in_place(*it, false);
        }
    }
};

struct Cl2CosetCpp {
    std::vector<CliffordGateOp> gates;
    Eigen::Matrix4cd u_dag;
};

inline const std::vector<Cl2CosetCpp>& get_cl2_entangling_cosets_cpp() {
    static const std::unique_ptr<std::vector<Cl2CosetCpp>> instance = []() {
        using cd = std::complex<double>;
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        auto gate_u4 = [inv_s2](const CliffordGateOp& g) -> Eigen::Matrix4cd {
            Eigen::Matrix2cd h1, s1, i1;
            h1 << cd(inv_s2, 0), cd(inv_s2, 0), cd(inv_s2, 0), cd(-inv_s2, 0);
            s1 << cd(1, 0), cd(0, 0), cd(0, 0), cd(0, 1);
            i1 = Eigen::Matrix2cd::Identity();
            Eigen::Matrix4cd out = Eigen::Matrix4cd::Zero();
            if (g.op == 0 || g.op == 1) {
                const Eigen::Matrix2cd& m1 = (g.op == 0) ? h1 : s1;
                const Eigen::Matrix2cd& a = (g.q0 == 0) ? m1 : i1;
                const Eigen::Matrix2cd& b = (g.q0 == 1) ? m1 : i1;
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 2; ++c)
                        out.block<2, 2>(2 * r, 2 * c) = a(r, c) * b;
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
            tab.add_term(1.0, {{0, 1}});  // X0
            tab.add_term(1.0, {{1, 1}});  // X1
            tab.add_term(1.0, {{0, 2}});  // Z0
            tab.add_term(1.0, {{1, 2}});  // Z1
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

        std::vector<CliffordGateOp> loc_gens = {{0, 0, -1}, {1, 0, -1}, {0, 1, -1}, {1, 1, -1}};
        std::vector<CliffordGateOp> all_gens = loc_gens;
        all_gens.push_back({6, 0, 1});
        all_gens.push_back({6, 1, 0});

        uint16_t id_k = symp_key({});
        std::set<uint16_t> loc_set = {id_k};
        std::vector<std::vector<CliffordGateOp>> lq = {{}};
        for (size_t h = 0; h < lq.size(); ++h) {
            auto cur = lq[h];
            for (const auto& g : loc_gens) {
                auto nxt = cur;
                nxt.push_back(g);
                uint16_t k = symp_key(nxt);
                if (loc_set.insert(k).second) lq.push_back(std::move(nxt));
            }
        }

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

        auto out = std::make_unique<std::vector<Cl2CosetCpp>>();
        std::set<uint16_t> seen_coset;
        for (size_t i = 0; i < bfs_keys.size(); ++i) {
            uint16_t k = bfs_keys[i];
            uint16_t canon = 0xFFFFU;
            for (uint16_t lk : loc_set) {
                canon = std::min(canon, mul_f2_4(k, lk));
            }
            if (seen_coset.insert(canon).second) {
                out->push_back({bfs_nodes[i].seq, bfs_nodes[i].u.adjoint()});
            }
        }
        return out;
    }();
    return *instance;
}

inline std::tuple<std::vector<CliffordGateOp>, std::vector<int>, std::vector<int>>
build_stabilizer_disentangler_cpp(const BitPackedPauliSumCpp& stabilizers) {
    const int p = stabilizers.num_qubits;
    const int m = stabilizers.num_terms;
    BitPackedPauliSumCpp work = stabilizers;

    std::vector<uint8_t> used(p, 0);
    std::vector<int> target_qubits;
    std::vector<int> indep_rows;
    std::vector<CliffordGateOp> gates;

    auto emit = [&](int op, int q0, int q1 = -1) {
        CliffordGateOp g{op, q0, q1};
        gates.push_back(g);
        work.conjugate_gate_in_place(g, true);
    };

    for (int r = 0; r < m; ++r) {
        int piv_q = -1;
        for (int q = 0; q < p; ++q) {
            if (!used[q] && work.pauli_at(r, q) != 0) {
                piv_q = q;
                break;
            }
        }
        if (piv_q < 0) continue;

        int pc_piv = work.pauli_at(r, piv_q);
        if (pc_piv == 2) emit(0, piv_q);       // Z -> H -> X
        else if (pc_piv == 3) emit(1, piv_q);  // Y -> S -> X

        for (int q = 0; q < p; ++q) {
            if (q == piv_q || used[q]) continue;
            int pc = work.pauli_at(r, q);
            if (pc == 0) continue;
            if (pc == 2) emit(0, q);
            else if (pc == 3) emit(1, q);
            emit(6, piv_q, q);
        }

        emit(0, piv_q);  // X_{piv_q} -> Z_{piv_q}

        for (int q_prev : target_qubits) {
            if (work.pauli_at(r, q_prev) & 2) {
                emit(6, q_prev, piv_q);
            }
        }
        if (work.signs[r]) {
            emit(3, piv_q);  // X flips -Z -> +Z
        }

        used[piv_q] = 1;
        target_qubits.push_back(piv_q);
        indep_rows.push_back(r);
    }
    return {std::move(gates), std::move(target_qubits), std::move(indep_rows)};
}

// ============================================================================
// Shared Threshold-Guarded Multi-Core CAMPS Contraction & Disentangling Kernels
// ============================================================================
namespace camps_parallel {

using cd = std::complex<double>;
using SiteTensor2 = std::array<Eigen::MatrixXcd, 2>;
using TwoSiteBlock4 = std::array<Eigen::MatrixXcd, 4>;

struct FlatGenTerm {
    int pc = 0;
    double w = 0.0;
    const cd* L_ptr = nullptr;
    const cd* R_ptr = nullptr;
};

inline uint64_t splitmix64_draw(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double splitmix64_uniform01(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_draw(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline local_shared_ptr<PooledComplexMatrixSlab> contract_left_step(
    const BitPackedPauliSumCpp& tab,
    const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
    const SiteTensor2& a_ten,
    int q
) {
    const int m = tab.num_terms;
    const int dl = static_cast<int>(a_ten[0].rows());
    const int dr = static_cast<int>(a_ten[0].cols());
    local_shared_ptr<PooledComplexMatrixSlab> l_next(new PooledComplexMatrixSlab(m, dr, dr));
    if (m <= 0) return l_next;

    const Eigen::MatrixXcd a0_h = a_ten[0].adjoint();
    const Eigen::MatrixXcd a1_h = a_ten[1].adjoint();
    const int64_t flops = static_cast<int64_t>(m) * static_cast<int64_t>(dl) * static_cast<int64_t>(dr) *
                          static_cast<int64_t>(dl + dr) * 4;

    parallel_for_persistent_chunks(
        static_cast<std::size_t>(m),
        std::size_t{8},
        flops,
        int64_t{65536},
        [&](std::size_t r0, std::size_t r1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd t0(dl, dr);
            Eigen::MatrixXcd t1(dl, dr);
            for (std::size_t r_sz = r0; r_sz < r1; ++r_sz) {
                const int r = static_cast<int>(r_sz);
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
        }
    );
    return l_next;
}

inline local_shared_ptr<PooledComplexMatrixSlab> contract_right_step(
    const BitPackedPauliSumCpp& tab,
    const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
    const SiteTensor2& b_ten,
    int q
) {
    const int m = tab.num_terms;
    const int dl = static_cast<int>(b_ten[0].rows());
    const int dr = static_cast<int>(b_ten[0].cols());
    local_shared_ptr<PooledComplexMatrixSlab> r_prev(new PooledComplexMatrixSlab(m, dl, dl));
    if (m <= 0) return r_prev;

    const Eigen::MatrixXcd b0_h = b_ten[0].adjoint();
    const Eigen::MatrixXcd b1_h = b_ten[1].adjoint();
    const int64_t flops = static_cast<int64_t>(m) * static_cast<int64_t>(dl) * static_cast<int64_t>(dr) *
                          static_cast<int64_t>(dl + dr) * 4;

    parallel_for_persistent_chunks(
        static_cast<std::size_t>(m),
        std::size_t{8},
        flops,
        int64_t{65536},
        [&](std::size_t r0, std::size_t r1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd t0(dr, dl);
            Eigen::MatrixXcd t1(dr, dl);
            for (std::size_t r_sz = r0; r_sz < r1; ++r_sz) {
                const int r = static_cast<int>(r_sz);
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
        }
    );
    return r_prev;
}

// Zero-slab, support-bounded `[q_min(r), q_max(r)]` parallel Pauli-table expectation evaluator.
// Precomputes identity boundary environments `L_id[0..P]` and `R_id[0..P]^T` once in `O(P chi^3)`
// and contracts each Pauli string only across its active support span in L1/L2-resident buffers.
inline Eigen::VectorXd eval_pauli_expectations(
    const BitPackedPauliSumCpp& obs,
    const std::vector<SiteTensor2>& tensors
) {
    const int m = obs.num_terms;
    if (m <= 0) return Eigen::VectorXd();
    const int p = obs.num_qubits;
    if (static_cast<int>(tensors.size()) != p) {
        throw std::invalid_argument("eval_pauli_expectations: MPS length must equal obs.num_qubits");
    }

    std::vector<SiteTensor2> a_adj(static_cast<std::size_t>(p));
    int max_chi = 1;
    for (int q = 0; q < p; ++q) {
        a_adj[static_cast<std::size_t>(q)][0] = tensors[static_cast<std::size_t>(q)][0].adjoint();
        a_adj[static_cast<std::size_t>(q)][1] = tensors[static_cast<std::size_t>(q)][1].adjoint();
        max_chi = std::max({
            max_chi,
            static_cast<int>(tensors[static_cast<std::size_t>(q)][0].rows()),
            static_cast<int>(tensors[static_cast<std::size_t>(q)][0].cols()),
        });
    }

    std::vector<Eigen::MatrixXcd> l_id(static_cast<std::size_t>(p + 1));
    std::vector<Eigen::MatrixXcd> r_id_t(static_cast<std::size_t>(p + 1));
    l_id[0] = Eigen::MatrixXcd::Ones(1, 1);
    for (int q = 0; q < p; ++q) {
        const auto& aq = tensors[static_cast<std::size_t>(q)];
        const auto& ah = a_adj[static_cast<std::size_t>(q)];
        const Eigen::MatrixXcd t0 = l_id[static_cast<std::size_t>(q)] * aq[0];
        const Eigen::MatrixXcd t1 = l_id[static_cast<std::size_t>(q)] * aq[1];
        l_id[static_cast<std::size_t>(q + 1)].noalias() = ah[0] * t0 + ah[1] * t1;
    }
    Eigen::MatrixXcd r_cur = Eigen::MatrixXcd::Ones(1, 1);
    r_id_t[static_cast<std::size_t>(p)] = r_cur;
    for (int q = p - 1; q >= 0; --q) {
        const auto& bq = tensors[static_cast<std::size_t>(q)];
        const auto& bh = a_adj[static_cast<std::size_t>(q)];
        const Eigen::MatrixXcd t0 = r_cur * bh[0];
        const Eigen::MatrixXcd t1 = r_cur * bh[1];
        Eigen::MatrixXcd r_prev = bq[0] * t0 + bq[1] * t1;
        r_id_t[static_cast<std::size_t>(q)] = r_prev.transpose();
        r_cur = std::move(r_prev);
    }

    const double norm_val = std::real(l_id[static_cast<std::size_t>(p)](0, 0));
    Eigen::VectorXd out(m);
    const int64_t flops = static_cast<int64_t>(m) * 4 * static_cast<int64_t>(max_chi) *
                          static_cast<int64_t>(max_chi) * static_cast<int64_t>(max_chi);

    parallel_for_persistent_chunks(
        static_cast<std::size_t>(m),
        std::size_t{16},
        flops,
        int64_t{32768},
        [&](std::size_t r0, std::size_t r1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd cur;
            Eigen::MatrixXcd nxt;
            Eigen::MatrixXcd t0;
            Eigen::MatrixXcd t1;
            for (std::size_t r_sz = r0; r_sz < r1; ++r_sz) {
                const int r = static_cast<int>(r_sz);
                const double sw = obs.signed_weight(r);
                if (sw == 0.0) {
                    out(r) = 0.0;
                    continue;
                }
                int q_min = -1;
                int q_max = -1;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    const uint64_t supp = obs.x_words[static_cast<std::size_t>(r)][static_cast<std::size_t>(w)] |
                                          obs.z_words[static_cast<std::size_t>(r)][static_cast<std::size_t>(w)];
                    if (supp != 0ULL) {
                        q_min = w * 64 + std::countr_zero(supp);
                        break;
                    }
                }
                if (q_min < 0) {
                    out(r) = norm_val * sw;
                    continue;
                }
                for (int w = BitPackedPauliSumCpp::kWords - 1; w >= 0; --w) {
                    const uint64_t supp = obs.x_words[static_cast<std::size_t>(r)][static_cast<std::size_t>(w)] |
                                          obs.z_words[static_cast<std::size_t>(r)][static_cast<std::size_t>(w)];
                    if (supp != 0ULL) {
                        q_max = w * 64 + (63 - std::countl_zero(supp));
                        break;
                    }
                }
                q_max = std::min(q_max, p - 1);

                cur = l_id[static_cast<std::size_t>(q_min)];
                for (int q = q_min; q <= q_max; ++q) {
                    const int pc = obs.pauli_at(r, q);
                    const auto& aq = tensors[static_cast<std::size_t>(q)];
                    const auto& ah = a_adj[static_cast<std::size_t>(q)];
                    t0.noalias() = cur * aq[0];
                    t1.noalias() = cur * aq[1];
                    if (pc == 0) {
                        nxt.noalias() = ah[0] * t0;
                        nxt.noalias() += ah[1] * t1;
                    } else if (pc == 1) {
                        nxt.noalias() = ah[0] * t1;
                        nxt.noalias() += ah[1] * t0;
                    } else if (pc == 2) {
                        nxt.noalias() = ah[0] * t0;
                        nxt.noalias() -= ah[1] * t1;
                    } else {
                        nxt.noalias() = ah[1] * t0;
                        nxt.noalias() -= ah[0] * t1;
                        nxt *= cd(0.0, 1.0);
                    }
                    cur.swap(nxt);
                }
                const double ex = std::real(cur.cwiseProduct(r_id_t[static_cast<std::size_t>(q_max + 1)]).sum());
                out(r) = ex * sw;
            }
        }
    );
    return out;
}

// Multi-core thread-count-invariant (`diff == 0.0`) Identity-Stratified Right-Canonical Perfect Pauli
// Sampling for Stabilizer Renyi Entropy `M_2(|Phi_MPS>)` (Lami & Collura, PRL 131, 180401 (2023)).
inline double estimate_magic_m2_mps(
    const std::vector<SiteTensor2>& raw_tensors,
    int n_samples,
    uint64_t seed
) {
    const int p = static_cast<int>(raw_tensors.size());
    if (p <= 0) return 0.0;

    std::vector<SiteTensor2> rc = raw_tensors;
    int max_chi = 1;
    for (int q = p - 1; q > 0; --q) {
        const int dl = static_cast<int>(rc[static_cast<std::size_t>(q)][0].rows());
        const int dr = static_cast<int>(rc[static_cast<std::size_t>(q)][0].cols());
        max_chi = std::max({max_chi, dl, dr});
        Eigen::MatrixXcd mat(dl, 2 * dr);
        mat.leftCols(dr) = rc[static_cast<std::size_t>(q)][0];
        mat.rightCols(dr) = rc[static_cast<std::size_t>(q)][1];
        Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const int rk = std::max(1, static_cast<int>(svd.singularValues().size()));
        Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
        rc[static_cast<std::size_t>(q)][0] = vh.leftCols(dr);
        rc[static_cast<std::size_t>(q)][1] = vh.rightCols(dr);
        Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
        rc[static_cast<std::size_t>(q - 1)][0] = rc[static_cast<std::size_t>(q - 1)][0] * us;
        rc[static_cast<std::size_t>(q - 1)][1] = rc[static_cast<std::size_t>(q - 1)][1] * us;
    }
    const double n0 = std::sqrt(rc[0][0].squaredNorm() + rc[0][1].squaredNorm());
    if (n0 <= 1.0e-30) {
        throw std::invalid_argument("MPS state must have non-zero norm");
    }
    rc[0][0] /= n0;
    rc[0][1] /= n0;

    std::vector<Eigen::MatrixXcd> b0_h(static_cast<std::size_t>(p));
    std::vector<Eigen::MatrixXcd> b1_h(static_cast<std::size_t>(p));
    for (int q = 0; q < p; ++q) {
        b0_h[static_cast<std::size_t>(q)] = rc[static_cast<std::size_t>(q)][0].adjoint();
        b1_h[static_cast<std::size_t>(q)] = rc[static_cast<std::size_t>(q)][1].adjoint();
    }

    const int total_samples = std::max(1, n_samples);
    std::vector<double> sample_sq(static_cast<std::size_t>(total_samples), 0.0);
    const int64_t flops = static_cast<int64_t>(total_samples) * static_cast<int64_t>(p) *
                          static_cast<int64_t>(max_chi) * static_cast<int64_t>(max_chi) *
                          static_cast<int64_t>(max_chi) * 6;

    parallel_for_persistent_chunks(
        static_cast<std::size_t>(total_samples),
        std::size_t{16},
        flops,
        int64_t{65536},
        [&](std::size_t s0, std::size_t s1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd l_cur, t0, t1, a00, a11, a01, a10;
            std::array<Eigen::MatrixXcd, 4> cands;
            for (std::size_t s_sz = s0; s_sz < s1; ++s_sz) {
                uint64_t rng_state = seed ^ (0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(s_sz) + 1ULL));
                l_cur = Eigen::MatrixXcd::Ones(1, 1);
                bool still_id = true;
                for (int q = 0; q < p; ++q) {
                    const auto& b = rc[static_cast<std::size_t>(q)];
                    const auto& bh0 = b0_h[static_cast<std::size_t>(q)];
                    const auto& bh1 = b1_h[static_cast<std::size_t>(q)];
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
                        wts[static_cast<std::size_t>(c)] = 0.5 * cands[static_cast<std::size_t>(c)].squaredNorm();
                    }
                    if (still_id) {
                        wts[0] = std::max(0.0, wts[0] - std::ldexp(1.0, -(p - q)));
                    }
                    const double w_tot = wts[0] + wts[1] + wts[2] + wts[3];
                    int pick = 3;
                    if (w_tot > 1.0e-300) {
                        const double target = splitmix64_uniform01(rng_state) * w_tot;
                        double acc = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            acc += wts[static_cast<std::size_t>(c)];
                            if (target <= acc) {
                                pick = c;
                                break;
                            }
                        }
                    }
                    l_cur = std::move(cands[static_cast<std::size_t>(pick)]);
                    still_id = still_id && (pick == 0);
                }
                sample_sq[s_sz] = std::norm(l_cur(0, 0));
            }
        }
    );

    double sq_non_id_sum = 0.0;
    for (int s = 0; s < total_samples; ++s) {
        sq_non_id_sum += sample_sq[static_cast<std::size_t>(s)];
    }
    const double p_id = std::ldexp(1.0, -p);
    const double xi_est = p_id + (1.0 - p_id) * (sq_non_id_sum / static_cast<double>(total_samples));
    return std::max(0.0, -std::log(std::max(xi_est, 1.0e-300)));
}

// Parallel evaluation of 2-qubit Clifford coset entanglement scores (`1000 * trunc_err + S_vN`),
// reduced deterministically in ascending `ci = 0 .. cosets.size() - 1` order.
inline int select_best_coset(
    const TwoSiteBlock4& th_opt,
    const std::vector<Cl2CosetCpp>& cosets,
    int chi_max,
    TwoSiteBlock4& out_best_blk
) {
    const std::size_t n_c = cosets.size();
    if (n_c <= 1) {
        out_best_blk = th_opt;
        return 0;
    }
    const int dl = static_cast<int>(th_opt[0].rows());
    const int dr = static_cast<int>(th_opt[0].cols());
    const int d_min = 2 * std::min(dl, dr);
    const int64_t flops = static_cast<int64_t>(n_c) * static_cast<int64_t>(2 * dl) *
                          static_cast<int64_t>(2 * dr) * static_cast<int64_t>(d_min) * 4;

    std::vector<double> scores(n_c, std::numeric_limits<double>::infinity());
    parallel_for_persistent_chunks(
        n_c,
        std::size_t{2},
        flops,
        int64_t{65536},
        [&](std::size_t c0, std::size_t c1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd mat_cut(2 * dl, 2 * dr);
            Eigen::MatrixXcd gram;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs;
            TwoSiteBlock4 cand;
            for (std::size_t ci = c0; ci < c1; ++ci) {
                if (ci == 0) {
                    mat_cut.topLeftCorner(dl, dr) = th_opt[0];
                    mat_cut.topRightCorner(dl, dr) = th_opt[1];
                    mat_cut.bottomLeftCorner(dl, dr) = th_opt[2];
                    mat_cut.bottomRightCorner(dl, dr) = th_opt[3];
                } else {
                    const Eigen::Matrix4cd& ud = cosets[ci].u_dag;
                    for (int s = 0; s < 4; ++s) {
                        cand[static_cast<std::size_t>(s)] =
                            ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] + ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
                    }
                    mat_cut.topLeftCorner(dl, dr) = cand[0];
                    mat_cut.topRightCorner(dl, dr) = cand[1];
                    mat_cut.bottomLeftCorner(dl, dr) = cand[2];
                    mat_cut.bottomRightCorner(dl, dr) = cand[3];
                }
                if (2 * dl <= 2 * dr) {
                    gram.noalias() = mat_cut * mat_cut.adjoint();
                } else {
                    gram.noalias() = mat_cut.adjoint() * mat_cut;
                }
                gs.compute(gram, Eigen::EigenvaluesOnly);
                const auto& ev = gs.eigenvalues();
                const int n_ev = static_cast<int>(ev.size());
                double tot = 0.0;
                for (int i = 0; i < n_ev; ++i) tot += std::max(0.0, ev(i));
                if (tot <= 0.0) continue;
                double s_vn = 0.0;
                double trunc_err = 0.0;
                for (int rk_i = 0; rk_i < n_ev; ++rk_i) {
                    const double pv = std::max(0.0, ev(n_ev - 1 - rk_i)) / tot;
                    if (pv > 1.0e-15) s_vn -= pv * std::log(pv);
                    if (rk_i >= chi_max) trunc_err += pv;
                }
                scores[ci] = 1000.0 * trunc_err + s_vn;
            }
        }
    );

    int best_c = 0;
    double best_score = scores[0];
    for (std::size_t ci = 1; ci < n_c; ++ci) {
        if (scores[ci] < best_score - 1.0e-9) {
            best_score = scores[ci];
            best_c = static_cast<int>(ci);
        }
    }
    if (best_c == 0) {
        out_best_blk = th_opt;
    } else {
        const Eigen::Matrix4cd& ud = cosets[static_cast<std::size_t>(best_c)].u_dag;
        for (int s = 0; s < 4; ++s) {
            out_best_blk[static_cast<std::size_t>(s)] =
                ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] + ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
        }
    }
    return best_c;
}

// Parallel accumulation of non-identity 2-site Lanczos `L_r * (P_{pc} Theta) * R_r` terms
// partitioned across fixed `(s, [c0, c0 + dc))` output column tiles (`kColTile = 8`), guaranteeing
// zero partial-sum buffers, zero post-reduction overhead, and bit-exact (`0 ULP`) thread-count invariance.
inline void accumulate_gen_terms_parallel(
    const std::vector<FlatGenTerm>& flat_gen,
    const std::array<TwoSiteBlock4, 16>& p_th_by_pc,
    int dl,
    int dr,
    TwoSiteBlock4& th_out
) {
    const std::size_t n_terms = flat_gen.size();
    if (n_terms == 0 || dl <= 0 || dr <= 0) return;

    constexpr int kColTile = 8;
    const int tiles_per_s = (dr + kColTile - 1) / kColTile;
    const std::size_t n_tiles = static_cast<std::size_t>(4 * tiles_per_s);
    const int64_t flops = static_cast<int64_t>(n_terms) * 4 * static_cast<int64_t>(dl) *
                          static_cast<int64_t>(dr) * static_cast<int64_t>(dl + dr) * 4;

    parallel_for_persistent_chunks(
        n_tiles,
        std::size_t{1},
        flops,
        int64_t{98304},
        [&](std::size_t tile0, std::size_t tile1, std::size_t /*w_idx*/, std::size_t /*n_w*/) {
            Eigen::MatrixXcd tmp_pr;
            Eigen::MatrixXcd tmp_lpr;
            for (std::size_t tid = tile0; tid < tile1; ++tid) {
                const int s = static_cast<int>(tid / static_cast<std::size_t>(tiles_per_s));
                const int tb = static_cast<int>(tid % static_cast<std::size_t>(tiles_per_s));
                const int c0 = tb * kColTile;
                const int dc = std::min(kColTile, dr - c0);
                tmp_pr.resize(dl, dc);
                tmp_lpr.resize(dl, dc);
                auto dst = th_out[static_cast<std::size_t>(s)].middleCols(c0, dc);
                for (std::size_t idx = 0; idx < n_terms; ++idx) {
                    const auto& gt = flat_gen[idx];
                    const auto& p_th_s = p_th_by_pc[static_cast<std::size_t>(gt.pc)][static_cast<std::size_t>(s)];
                    Eigen::Map<const Eigen::MatrixXcd> l_map(gt.L_ptr, dl, dl);
                    Eigen::Map<const Eigen::MatrixXcd> r_sub(gt.R_ptr + c0 * dr, dr, dc);
                    tmp_pr.noalias() = p_th_s * r_sub;
                    tmp_lpr.noalias() = l_map * tmp_pr;
                    dst.noalias() += gt.w * tmp_lpr;
                }
            }
        }
    );
}

}  // namespace camps_parallel

struct CampsRunResultCpp {
    double energy = 0.0;
    double energy_per_spin = 0.0;
    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd mps_bond_entropies;
    double mps_half_cut_entropy = 0.0;
    double mps_max_entropy = 0.0;
    Eigen::VectorXd plaquette_fluxes;
    double mean_flux = 1.0;
    Eigen::Vector3d magnetization = Eigen::Vector3d::Zero();
    double mag_111 = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;
};

class KitaevMagneticCampsCpp : public KamePooledObject {
public:
    KitaevMagneticCampsCpp(
        int l1,
        int l2,
        double jx,
        double jy,
        double jz,
        double hx,
        double hy,
        double hz,
        bool periodic_x = true,
        bool periodic_y = true
    )
        : l1_(l1),
          l2_(l2),
          P_(2 * l1 * l2),
          jx_(jx),
          jy_(jy),
          jz_(jz),
          hx_(hx),
          hy_(hy),
          hz_(hz),
          periodic_x_(periodic_x),
          periodic_y_(periodic_y),
          h_table_(2 * l1 * l2),
          plaq_table_(2 * l1 * l2) {
        if (l1 < 2 || l2 < 2 || P_ > 256) {
            throw std::invalid_argument("l1, l2 must be >= 2 with P = 2*l1*l2 <= 256");
        }

        for (int r1 = 0; r1 < l1_; ++r1) {
            for (int r2 = 0; r2 < l2_; ++r2) {
                int a = site_index(r1, r2, 0);
                if (periodic_x_ || (r1 + 1 < l1_)) {
                    int b = site_index(r1 + 1, r2, 1);
                    bonds_.push_back({a, b, 1, jx_});
                    if (jx_ != 0.0) h_table_.add_term(-jx_, {{a, 1}, {b, 1}});
                }
                if (periodic_y_ || (r2 + 1 < l2_)) {
                    int b = site_index(r1, r2 + 1, 1);
                    bonds_.push_back({a, b, 3, jy_});
                    if (jy_ != 0.0) h_table_.add_term(-jy_, {{a, 3}, {b, 3}});
                }
                int bz = site_index(r1, r2, 1);
                bonds_.push_back({a, bz, 2, jz_});
                if (jz_ != 0.0) h_table_.add_term(-jz_, {{a, 2}, {bz, 2}});
            }
        }

        for (int q = 0; q < P_; ++q) {
            if (hx_ != 0.0) h_table_.add_term(-hx_, {{q, 1}});
            if (hy_ != 0.0) h_table_.add_term(-hy_, {{q, 3}});
            if (hz_ != 0.0) h_table_.add_term(-hz_, {{q, 2}});
        }

        int r1_max = periodic_x_ ? l1_ : (l1_ - 1);
        int r2_max = periodic_y_ ? l2_ : (l2_ - 1);
        for (int r1 = 0; r1 < r1_max; ++r1) {
            for (int r2 = 0; r2 < r2_max; ++r2) {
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
    }

    int P() const noexcept { return P_; }

    int site_index(int r1, int r2, int sub) const noexcept {
        int x = ((r1 % l1_) + l1_) % l1_;
        int y = ((r2 % l2_) + l2_) % l2_;
        return 2 * (x * l2_ + y) + sub;
    }

    double zero_field_majorana_ground_energy() const {
        if (!periodic_x_ || !periodic_y_) {
            // Open / cylinder boundary: no global fermion-parity obstruction across homology cycles
            std::vector<int> tx = periodic_x_ ? std::vector<int>{1, -1} : std::vector<int>{1};
            std::vector<int> ty = periodic_y_ ? std::vector<int>{1, -1} : std::vector<int>{1};
            double best_e = std::numeric_limits<double>::infinity();
            for (int wx : tx) {
                for (int wy : ty) {
                    for (double base_u : {1.0, -1.0}) {
                        Eigen::MatrixXcd h_maj = Eigen::MatrixXcd::Zero(P_, P_);
                        for (const auto& bnd : bonds_) {
                            int r1_a = (bnd.a / 2) / l2_;
                            int r2_a = (bnd.a / 2) % l2_;
                            double ue = base_u;
                            if (periodic_x_ && bnd.pauli == 1 && r1_a == l1_ - 1) ue *= static_cast<double>(wx);
                            if (periodic_y_ && bnd.pauli == 3 && r2_a == l2_ - 1) ue *= static_cast<double>(wy);
                            double v = bnd.j_val * ue;
                            h_maj(bnd.a, bnd.b) += std::complex<double>(0.0, v);
                            h_maj(bnd.b, bnd.a) -= std::complex<double>(0.0, v);
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(h_maj, Eigen::EigenvaluesOnly);
                        double e0 = -eig.eigenvalues().tail(P_ / 2).sum();
                        best_e = std::min(best_e, e0);
                    }
                }
            }
            return best_e;
        }

        // Exact torus fermion-parity-projected ground-state energy (matching KitaevHoneycombModel.physical_ground_state_energy)
        const int n_cell = P_ / 2;
        auto pauli_to_tag = [](int p) -> int { return (p == 1) ? 0 : ((p == 3) ? 1 : 2); };
        std::vector<int> perm;
        perm.reserve(static_cast<size_t>(4 * P_));
        for (const auto& bnd : bonds_) {
            const int tg = pauli_to_tag(bnd.pauli);
            perm.push_back(4 * bnd.a + tg);
            perm.push_back(4 * bnd.b + tg);
        }
        for (int r = 0; r < n_cell; ++r) perm.push_back(4 * (2 * r) + 3);
        for (int r = 0; r < n_cell; ++r) perm.push_back(4 * (2 * r + 1) + 3);
        int64_t inv = 0;
        for (size_t i = 0; i < perm.size(); ++i) {
            for (size_t j = i + 1; j < perm.size(); ++j) {
                if (perm[i] > perm[j]) ++inv;
            }
        }
        const int64_t pair_interleave = static_cast<int64_t>(n_cell) * (n_cell - 1) / 2;
        const double s0 = (((inv + n_cell + pair_interleave) & 1LL) != 0LL) ? -1.0 : 1.0;

        auto eval_sector = [&](const std::vector<double>& u_vec) -> double {
            Eigen::MatrixXd m_blk = Eigen::MatrixXd::Zero(n_cell, n_cell);
            double prod_u = 1.0;
            for (size_t bi = 0; bi < bonds_.size(); ++bi) {
                const auto& bnd = bonds_[bi];
                const double ue = u_vec[bi];
                prod_u *= ue;
                m_blk(bnd.a / 2, bnd.b / 2) += bnd.j_val * ue;
            }
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(m_blk);
            const Eigen::VectorXd& sv = svd.singularValues();
            const double e_bcs = -sv.sum();
            const double min_sv = sv.minCoeff();
            const double m_scale = m_blk.cwiseAbs().maxCoeff();
            double sign_pf = 0.0;
            if (m_scale > 0.0) {
                const Eigen::MatrixXd m_norm = m_blk / m_scale;
                const double det_norm = m_norm.determinant();
                if (std::isfinite(det_norm) && std::abs(det_norm) > 1e-12) {
                    sign_pf = (det_norm > 0.0) ? 1.0 : -1.0;
                }
            }
            const double s_par = (sign_pf == 0.0) ? 0.0 : (s0 * prod_u * sign_pf);
            return (s_par >= 0.0) ? e_bcs : (e_bcs + 2.0 * min_sv);
        };

        double best_e = std::numeric_limits<double>::infinity();
        if (n_cell <= 12) {
            // Spanning tree BFS to identify the (n_cell + 1) independent co-tree bonds
            std::vector<std::vector<std::pair<int, int>>> adj(static_cast<size_t>(P_));
            for (int bi = 0; bi < static_cast<int>(bonds_.size()); ++bi) {
                adj[static_cast<size_t>(bonds_[static_cast<size_t>(bi)].a)].push_back({bonds_[static_cast<size_t>(bi)].b, bi});
                adj[static_cast<size_t>(bonds_[static_cast<size_t>(bi)].b)].push_back({bonds_[static_cast<size_t>(bi)].a, bi});
            }
            std::vector<bool> vis(static_cast<size_t>(P_), false);
            std::vector<bool> in_tree(bonds_.size(), false);
            std::vector<int> q;
            q.push_back(0);
            vis[0] = true;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int u = q[qi];
                for (const auto& [v, bi] : adj[static_cast<size_t>(u)]) {
                    if (!vis[static_cast<size_t>(v)]) {
                        vis[static_cast<size_t>(v)] = true;
                        in_tree[static_cast<size_t>(bi)] = true;
                        q.push_back(v);
                    }
                }
            }
            std::vector<int> cotree;
            for (int bi = 0; bi < static_cast<int>(bonds_.size()); ++bi) {
                if (!in_tree[static_cast<size_t>(bi)]) cotree.push_back(bi);
            }
            const uint64_t n_masks = uint64_t{1} << cotree.size();
            std::vector<double> u_vec(bonds_.size(), 1.0);
            for (uint64_t mask = 0; mask < n_masks; ++mask) {
                std::fill(u_vec.begin(), u_vec.end(), 1.0);
                for (size_t k = 0; k < cotree.size(); ++k) {
                    if ((mask >> k) & 1ULL) u_vec[static_cast<size_t>(cotree[k])] = -1.0;
                }
                best_e = std::min(best_e, eval_sector(u_vec));
            }
        } else {
            std::vector<double> u_vec(bonds_.size(), 1.0);
            for (int wx : {1, -1}) {
                for (int wy : {1, -1}) {
                    for (size_t bi = 0; bi < bonds_.size(); ++bi) {
                        const auto& bnd = bonds_[bi];
                        int r1_a = (bnd.a / 2) / l2_;
                        int r2_a = (bnd.a / 2) % l2_;
                        double ue = 1.0;
                        if (bnd.pauli == 1 && r1_a == l1_ - 1) ue *= static_cast<double>(wx);
                        if (bnd.pauli == 3 && r2_a == l2_ - 1) ue *= static_cast<double>(wy);
                        u_vec[bi] = ue;
                    }
                    best_e = std::min(best_e, eval_sector(u_vec));
                }
            }
        }
        return best_e;
    }

    std::tuple<double, Eigen::VectorXd, double, Eigen::Vector3d, double, Eigen::VectorXd, double>
    exact_ground_state_ed(int max_iter = 220, double tol = 1e-12, uint64_t seed = 42ULL) const {
        if (P_ > 18) {
            throw std::invalid_argument("exact_ground_state_ed requires P <= 18");
        }
        const int dim = 1 << P_;
        using cd = std::complex<double>;

        struct FastTerm {
            uint32_t x_mask;
            uint32_t z_mask;
            cd coeff;
        };
        std::vector<FastTerm> terms;
        terms.reserve(h_table_.num_terms);
        for (int m = 0; m < h_table_.num_terms; ++m) {
            double sw = h_table_.signed_weight(m);
            if (sw == 0.0) continue;
            uint32_t xm = 0, zm = 0;
            int ny = 0;
            for (int q = 0; q < P_; ++q) {
                int pc = h_table_.pauli_at(m, q);
                if (pc == 0) continue;
                uint32_t bit = uint32_t{1} << (P_ - 1 - q);
                if (pc & 1) xm |= bit;
                if (pc & 2) zm |= bit;
                if (pc == 3) ++ny;
            }
            static const std::array<cd, 4> neg_i_pow = {cd(1, 0), cd(0, -1), cd(-1, 0), cd(0, 1)};
            terms.push_back({xm, zm, sw * neg_i_pow[ny & 3]});
        }

        auto apply_h = [&](const Eigen::VectorXcd& v, Eigen::VectorXcd& out) {
            out.setZero(dim);
            const cd* vp = v.data();
            cd* op = out.data();
            for (const auto& t : terms) {
                for (int idx = 0; idx < dim; ++idx) {
                    int par = std::popcount(static_cast<uint32_t>(idx) & t.z_mask) & 1;
                    cd sgn_c = par ? -t.coeff : t.coeff;
                    op[idx] += sgn_c * vp[idx ^ t.x_mask];
                }
            }
        };

        double e0 = 0.0;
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
            psi0 = es.eigenvectors().col(0);
        } else {
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            int m_steps = std::min(max_iter, dim);
            Eigen::MatrixXcd V(dim, m_steps);
            for (int i = 0; i < dim; ++i) V(i, 0) = cd(nd(rng), nd(rng));
            V.col(0).normalize();
            std::vector<double> alphas(m_steps, 0.0), betas(m_steps, 0.0);
            Eigen::VectorXcd w(dim);
            int k_used = m_steps;
            double prev_e = std::numeric_limits<double>::infinity();

            for (int j = 0; j < m_steps; ++j) {
                apply_h(V.col(j), w);
                if (j > 0) w.noalias() -= betas[j - 1] * V.col(j - 1);
                double aj = std::real(V.col(j).dot(w));
                alphas[j] = aj;
                w.noalias() -= aj * V.col(j);
                if (j > 0) {
                    Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                    w.noalias() -= V.leftCols(j + 1) * ov;
                }
                double bj = w.norm();
                if ((j >= 12 && (j % 5 == 0)) || bj < 1e-13 || j == m_steps - 1) {
                    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                    for (int r = 0; r <= j; ++r) tm(r, r) = alphas[r];
                    for (int r = 0; r < j; ++r) {
                        tm(r, r + 1) = betas[r];
                        tm(r + 1, r) = betas[r];
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                    double cur_e = ts.eigenvalues()(0);
                    double res = bj * std::abs(ts.eigenvectors()(j, 0));
                    if (bj < 1e-13 || (res < tol && std::abs(cur_e - prev_e) < tol) || j == m_steps - 1) {
                        k_used = j + 1;
                        e0 = cur_e;
                        Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                        psi0.setZero(dim);
                        for (int r = 0; r < k_used; ++r) psi0.noalias() += c0(r) * V.col(r);
                        psi0.normalize();
                        break;
                    }
                    prev_e = cur_e;
                }
                if (j + 1 < m_steps) {
                    betas[j] = bj;
                    V.col(j + 1) = w / bj;
                }
            }
        }

        auto exp_single_pauli = [&](const BitPackedPauliSumCpp& tab, int row) -> double {
            uint32_t xm = 0, zm = 0;
            int ny = 0;
            for (int q = 0; q < P_; ++q) {
                int pc = tab.pauli_at(row, q);
                if (pc == 0) continue;
                uint32_t bit = uint32_t{1} << (P_ - 1 - q);
                if (pc & 1) xm |= bit;
                if (pc & 2) zm |= bit;
                if (pc == 3) ++ny;
            }
            static const std::array<cd, 4> neg_i_pow = {cd(1, 0), cd(0, -1), cd(-1, 0), cd(0, 1)};
            cd ph = tab.signed_weight(row) * neg_i_pow[ny & 3];
            cd acc(0.0, 0.0);
            const cd* p = psi0.data();
            for (int idx = 0; idx < dim; ++idx) {
                int par = std::popcount(static_cast<uint32_t>(idx) & zm) & 1;
                cd c = par ? -ph : ph;
                acc += std::conj(p[idx]) * (c * p[idx ^ xm]);
            }
            return std::real(acc);
        };

        Eigen::VectorXd fluxes(plaq_table_.num_terms);
        for (int r = 0; r < plaq_table_.num_terms; ++r) {
            fluxes(r) = exp_single_pauli(plaq_table_, r);
        }
        double mean_w = (plaq_table_.num_terms > 0) ? fluxes.mean() : 1.0;

        Eigen::Vector3d mag = Eigen::Vector3d::Zero();
        const int codes[3] = {1, 3, 2};  // x, y, z
        for (int ax = 0; ax < 3; ++ax) {
            BitPackedPauliSumCpp mt(P_);
            for (int q = 0; q < P_; ++q) mt.add_term(1.0, {{q, codes[ax]}});
            double s = 0.0;
            for (int q = 0; q < P_; ++q) s += exp_single_pauli(mt, q);
            mag(ax) = s / static_cast<double>(P_);
        }
        double m111 = (mag(0) + mag(1) + mag(2)) / std::sqrt(3.0);

        Eigen::VectorXd entropies(P_ - 1);
        for (int cut = 1; cut < P_; ++cut) {
            int rows = 1 << cut;
            int cols = 1 << (P_ - cut);
            Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> m_cut(
                psi0.data(), rows, cols
            );
            Eigen::MatrixXcd gram;
            if (rows <= cols) {
                gram.noalias() = m_cut * m_cut.adjoint();
            } else {
                gram.noalias() = m_cut.adjoint() * m_cut;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(gram, Eigen::EigenvaluesOnly);
            double s_vn = 0.0;
            for (int i = 0; i < gs.eigenvalues().size(); ++i) {
                double pv = gs.eigenvalues()(i);
                if (pv > 1e-15) s_vn -= pv * std::log(pv);
            }
            entropies(cut - 1) = s_vn;
        }
        return {e0, fluxes, mean_w, mag, m111, entropies, entropies(P_ / 2 - 1)};
    }

    CampsRunResultCpp run_camps(
        int chi_max = 16,
        int n_sweeps = 10,
        int mode = 2,  // 0=mps, 1=flux_mps, 2=camps
        bool use_flux_init = true,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        uint64_t seed = 42ULL,
        int n_trials = 1
    ) const {
        if (chi_max < 1) throw std::invalid_argument("chi_max must be >= 1");
        if (mode < 0 || mode > 2) throw std::invalid_argument("mode must be 0 (mps), 1 (flux_mps), or 2 (camps)");
        int trials = std::max(1, n_trials);
        if (trials == 1) {
            return run_single_trial_(chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, seed);
        }

        std::vector<CampsRunResultCpp> results(trials);
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
        if (!equipoise::is_forked_child_process() && equipoise::effective_worker_threads() > 1U) {
            CampsRunResultCpp* res_ptr = results.data();
            dispatch_apply(static_cast<size_t>(trials), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
                ScopedParallelNestingGuard nest_guard(true);
                uint64_t t_seed = seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);
                res_ptr[t] = this->run_single_trial_(
                    chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, t_seed
                );
            });
        } else {
            parallel_for_std_threads(static_cast<size_t>(trials), [&](size_t t) {
                uint64_t t_seed = seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);
                results[t] = run_single_trial_(
                    chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, t_seed
                );
            });
        }
#else
        parallel_for_std_threads(static_cast<size_t>(trials), [&](size_t t) {
            uint64_t t_seed = seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);
            results[t] = run_single_trial_(
                chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, t_seed
            );
        });
#endif
        int best_t = 0;
        for (int t = 1; t < trials; ++t) {
            // Exact Rayleigh-Ritz variational upper-bound principle: lower <psi|H|psi> is strictly closer to E_0
            if (results[t].energy < results[best_t].energy) {
                best_t = t;
            }
        }
        return results[best_t];
    }

    // Cooperative Lock-Free STM Cross-Field [111] CAMPS Phase-Diagram Scanner:
    //   1. Flattens all `(field_idx, trial_idx)` initial optimizations into `kamestm`'s lock-free MPMC
    //      `atomic_nonzero_pod_queue` so every hardware thread stays saturated with zero per-field barriers.
    //   2. Publishes converged `(C, |phi>)` variational states (`CampsIncumbentState`, pooled via `kamepoolalloc`)
    //      into per-field `CampsFieldStmNode`s via `iterate_commit_if` (Rayleigh-Ritz monotone energy acceptance).
    //   3. Executes `coop_rounds` adiabatic cross-seeding passes where workers take O(1) wait-free STM `Snapshot`s
    //      of neighboring fields `h_{i-1}` and `h_{i+1}`, warm-start `(C, |phi>)` at `h_i`, and atomically commit
    //      any lower-energy state — eliminating metastable hysteresis near QSL -> intermediate -> polarized transitions.
    // Returns `(results_per_h, total_stm_commits, total_coop_improvements)`.
    static std::tuple<std::vector<CampsRunResultCpp>, int64_t, int64_t> scan_field_111_stm(
        int l1,
        int l2,
        double jx,
        double jy,
        double jz,
        bool periodic_x,
        bool periodic_y,
        const Eigen::Ref<const Eigen::VectorXd>& h_values,
        int chi_max = 20,
        int n_sweeps = 11,
        int mode = 2,
        bool use_flux_init = true,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1e-9,
        int n_trials = 2,
        int coop_rounds = 1,
        uint64_t seed = 42ULL
    ) {
        using Shot = Transactional::Snapshot<CampsFieldStmNode>;
        using Tr = Transactional::Transaction<CampsFieldStmNode>;

        const int n_h = static_cast<int>(h_values.size());
        if (n_h < 1) {
            throw std::invalid_argument("h_values must contain at least 1 magnetic-field value");
        }
        const int trials = std::max(1, n_trials);
        if (n_h * trials > 2000) {
            throw std::invalid_argument("n_h * n_trials must be <= 2000");
        }

        std::vector<std::unique_ptr<KitaevMagneticCampsCpp>> models(static_cast<size_t>(n_h));
        std::vector<std::shared_ptr<CampsFieldStmNode>> field_nodes(static_cast<size_t>(n_h));
        for (int i = 0; i < n_h; ++i) {
            const double h = h_values(i);
            models[static_cast<size_t>(i)] = std::make_unique<KitaevMagneticCampsCpp>(
                l1, l2, jx, jy, jz, h, h, h, periodic_x, periodic_y
            );
            field_nodes[static_cast<size_t>(i)].reset(CampsFieldStmNode::create<CampsFieldStmNode>());
        }

        const unsigned int hw = equipoise::effective_worker_threads();
        auto run_h = current_thread_run_handle();
        const int total_p1 = n_h * trials;
        const int total_p2 = (n_h >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_h - 1)) : 0;
        const int grand_total = total_p1 + total_p2;
        if (run_h) {
            run_h->attach_camps_scan("h111", h_values, static_cast<double>(2 * l1 * l2), field_nodes, grand_total);
        }

        // Phase 1: Lock-free work-stealing over all (field_idx, trial_idx) tasks simultaneously
        {
            const int total_tasks = total_p1;
            auto work_q = std::make_unique<equipoise::UnlimitedTaskQueue>();
            for (int i = 0; i < n_h; ++i) {
                for (int t = 0; t < trials; ++t) {
                    const uint64_t tok = (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(t) | (1ULL << 32);
                    work_q->push(tok);
                }
            }
            auto done_tasks = std::make_shared<std::atomic<int>>(0);
            if (run_h) {
                run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
            }
            const int n_workers = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));

            auto phase1_worker = [&]() {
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
                    const uint64_t t_seed = seed + 1000ULL * static_cast<uint64_t>(i) +
                                            0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);

                    local_shared_ptr<CampsIncumbentState> cand(new CampsIncumbentState());
                    models[static_cast<size_t>(i)]->run_single_trial_(
                        chi_max, n_sweeps, mode, use_flux_init, polish_sweeps, lanczos_iter, tol, t_seed, nullptr, cand.get()
                    );
                    cand->physical_energy = cand->result.energy;
                    cand->half_cut_entropy = cand->result.mps_half_cut_entropy;
                    cand->max_entropy = cand->result.mps_max_entropy;
                    cand->max_bond_dim_used = cand->result.max_bond_dim_used;
                    cand->disentangle_moves = cand->result.disentangle_moves;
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
            pool.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
            for (int w = 1; w < n_workers; ++w) pool.emplace_back(phase1_worker);
            phase1_worker();
            for (auto& th : pool) th.join();
            if (run_h) run_h->check_or_throw_stopped();
        }

        // Phase 2: Cooperative adiabatic cross-seeding from STM Snapshots of neighboring fields h_{i +/- 1}
        if (n_h >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(4, (n_sweeps + 1) / 2);
            const int warm_polish = std::min(polish_sweeps, std::max(1, warm_sweeps / 2));

            for (int rd = 0; rd < coop_rounds; ++rd) {
                auto coop_q = std::make_unique<equipoise::UnlimitedTaskQueue>();
                int coop_tasks = 0;
                for (int i = 0; i < n_h; ++i) {
                    if (i - 1 >= 0) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                        ++coop_tasks;
                    }
                    if (i + 1 < n_h) {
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

                        // Wait-free O(1) STM Snapshot read of neighbor's best variational (C, MPS) state!
                        local_shared_ptr<CampsStmIncumbentBase> nb_base;
                        {
                            Shot shot(*field_nodes[static_cast<size_t>(nb)]);
                            nb_base = shot[*field_nodes[static_cast<size_t>(nb)]].incumbent;
                        }
                        if (nb_base) {
                            const auto* nb_state = static_cast<const CampsIncumbentState*>(nb_base.get());
                            const uint64_t w_seed = seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1));
                            local_shared_ptr<CampsIncumbentState> cand(new CampsIncumbentState());
                            models[static_cast<size_t>(i)]->run_single_trial_(
                                chi_max, warm_sweeps, mode, use_flux_init, warm_polish, lanczos_iter, tol, w_seed, nb_state, cand.get()
                            );
                            cand->physical_energy = cand->result.energy;
                            cand->half_cut_entropy = cand->result.mps_half_cut_entropy;
                            cand->max_entropy = cand->result.mps_max_entropy;
                            cand->max_bond_dim_used = cand->result.max_bond_dim_used;
                            cand->disentangle_moves = cand->result.disentangle_moves;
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
                pool.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
                for (int w = 1; w < n_workers; ++w) pool.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }

        std::vector<CampsRunResultCpp> out(static_cast<size_t>(n_h));
        int64_t total_commits = 0;
        int64_t total_coop_imp = 0;
        for (int i = 0; i < n_h; ++i) {
            total_commits += static_cast<int64_t>(field_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*field_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*field_nodes[static_cast<size_t>(i)]];
            total_coop_imp += static_cast<int64_t>(pl.coop_improvements);
            const auto* inc = static_cast<const CampsIncumbentState*>(pl.incumbent.get());
            out[static_cast<size_t>(i)] = inc->result;
        }
        return {std::move(out), total_commits, total_coop_imp};
    }

private:
    struct BondInfo {
        int a;
        int b;
        int pauli;
        double j_val;
    };

    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;  // [0]=00, [1]=01, [2]=10, [3]=11

    struct CampsIncumbentState : public CampsStmIncumbentBase {
        CampsRunResultCpp result;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    int l1_;
    int l2_;
    int P_;
    double jx_, jy_, jz_;
    double hx_, hy_, hz_;
    bool periodic_x_, periodic_y_;
    std::vector<BondInfo> bonds_;
    BitPackedPauliSumCpp h_table_;
    BitPackedPauliSumCpp plaq_table_;

    static void apply_2q_pauli_block_(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
        using cd = std::complex<double>;
        const int p0 = (pc >> 2) & 3;
        const int p1 = pc & 3;
        // Step 1: apply p1 on right qubit (01 <-> 00, 11 <-> 10)
        TwoSiteBlock mid;
        if (p1 == 0) {
            mid = in;
        } else if (p1 == 1) {  // X
            mid[0] = in[1];
            mid[1] = in[0];
            mid[2] = in[3];
            mid[3] = in[2];
        } else if (p1 == 2) {  // Z
            mid[0] = in[0];
            mid[1] = -in[1];
            mid[2] = in[2];
            mid[3] = -in[3];
        } else {  // Y: (OA)_0 = -i A_1, (OA)_1 = +i A_0
            mid[0] = cd(0.0, -1.0) * in[1];
            mid[1] = cd(0.0, 1.0) * in[0];
            mid[2] = cd(0.0, -1.0) * in[3];
            mid[3] = cd(0.0, 1.0) * in[2];
        }
        // Step 2: apply p0 on left qubit (0s <-> 1s)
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
        const BitPackedPauliSumCpp& h_eff,
        const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
        const SiteTensor& a_ten,
        int q
    ) {
        return camps_parallel::contract_left_step(h_eff, l_prev, a_ten, q);
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_right_step_(
        const BitPackedPauliSumCpp& h_eff,
        const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
        const SiteTensor& b_ten,
        int q
    ) {
        return camps_parallel::contract_right_step(h_eff, r_next, b_ten, q);
    }

    CampsRunResultCpp run_single_trial_(
        int chi_max,
        int n_sweeps,
        int mode,
        bool use_flux_init,
        int polish_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        const CampsIncumbentState* warm_start = nullptr,
        CampsIncumbentState* out_incumbent = nullptr
    ) const {
        using cd = std::complex<double>;
        const bool do_flux_init = (mode == 2) ? use_flux_init : (mode == 1);
        BitPackedPauliSumCpp h_eff = h_table_;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<int> flux_qubits;
        std::vector<uint8_t> is_flux_qubit(P_, 0);

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            h_eff.conjugate_gates_in_place(clifford_gates, true);
        } else if (do_flux_init && plaq_table_.num_terms > 0) {
            auto [fg, fq, _] = build_stabilizer_disentangler_cpp(plaq_table_);
            clifford_gates = std::move(fg);
            flux_qubits = std::move(fq);
            for (int q : flux_qubits) is_flux_qubit[q] = 1;
            h_eff.conjugate_gates_in_place(clifford_gates, true);
        }

        // Precompute prefix/suffix bitmasks for O(1) left-identity and right-identity checks
        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(P_ + 1);
        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(P_ + 1);
        for (int k = 0; k <= P_; ++k) {
            left_masks[k].fill(0ULL);
            right_masks[k].fill(0ULL);
            for (int q = 0; q < k; ++q) left_masks[k][q >> 6] |= (uint64_t{1} << (q & 63));
            for (int q = k; q < P_; ++q) right_masks[k][q >> 6] |= (uint64_t{1} << (q & 63));
        }

        // Initialize or warm-start right-canonical MPS
        std::vector<SiteTensor> tensors(P_);
        if (warm_start != nullptr) {
            tensors = warm_start->tensors;
        } else {
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            int chi0 = std::min(chi_max, 4);
            std::vector<int> dims(P_ + 1, 1);
            for (int k = 1; k < P_; ++k) {
                int cap = 1 << std::min({k, P_ - k, 10});
                dims[k] = std::min(chi0, cap);
            }
            const double inv_s2 = 1.0 / std::sqrt(2.0);
            for (int q = 0; q < P_; ++q) {
                int dl = dims[q], dr = dims[q + 1];
                tensors[q][0] = Eigen::MatrixXcd::Zero(dl, dr);
                tensors[q][1] = Eigen::MatrixXcd::Zero(dl, dr);
                if (is_flux_qubit[q]) {
                    for (int a = 0; a < std::min(dl, dr); ++a) tensors[q][0](a, a) = 1.0;
                } else {
                    for (int r = 0; r < dl; ++r) {
                        for (int c = 0; c < dr; ++c) {
                            tensors[q][0](r, c) = 0.25 * cd(nd(rng), nd(rng));
                            tensors[q][1](r, c) = 0.25 * cd(nd(rng), nd(rng));
                        }
                    }
                    for (int a = 0; a < std::min(dl, dr); ++a) {
                        tensors[q][0](a, a) += inv_s2;
                        tensors[q][1](a, a) += inv_s2;
                    }
                }
            }
        }
        for (int q = P_ - 1; q > 0; --q) {
            int dl = static_cast<int>(tensors[q][0].rows());
            int dr = static_cast<int>(tensors[q][0].cols());
            Eigen::MatrixXcd mat(dl, 2 * dr);
            mat.leftCols(dr) = tensors[q][0];
            mat.rightCols(dr) = tensors[q][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            int rk = static_cast<int>(svd.singularValues().size());
            Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
            tensors[q][0] = vh.leftCols(dr);
            tensors[q][1] = vh.rightCols(dr);
            Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
            tensors[q - 1][0] = tensors[q - 1][0] * us;
            tensors[q - 1][1] = tensors[q - 1][1] * us;
        }
        double n0 = std::sqrt(tensors[0][0].squaredNorm() + tensors[0][1].squaredNorm());
        tensors[0][0] /= n0;
        tensors[0][1] /= n0;

        const int m_terms = h_eff.num_terms;
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_envs(P_ + 1);
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_envs(P_ + 1);
        l_envs[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
        r_envs[P_].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
        for (int q = P_ - 1; q >= 1; --q) {
            r_envs[q] = contract_right_step_(h_eff, r_envs[q + 1], tensors[q], q);
        }

        const auto& cl2_cosets = get_cl2_entangling_cosets_cpp();
        int total_sweeps = std::max(1, n_sweeps);
        int n_polish = (mode == 2) ? std::min(std::max(0, polish_sweeps), total_sweeps - 1) : 0;
        double j_scale = std::max(1e-9, (std::abs(jx_) + std::abs(jy_) + std::abs(jz_)) / 3.0);
        double h_mag = std::sqrt(hx_ * hx_ + hy_ * hy_ + hz_ * hz_);
        bool lieb_warmup =
            (warm_start == nullptr) && do_flux_init && (total_sweeps >= 2) && (l1_ >= 3 || l2_ >= 3) && (h_mag <= 0.55 * j_scale);

        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        std::vector<double> sweep_e_hist;
        double cur_energy = 0.0;
        double prev_energy = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_and_update_bond = [&](int k, bool moving_right, bool pin_flux_sw0, bool allow_cl2) {
            const int dl = static_cast<int>(tensors[k][0].rows());
            const int dr = static_cast<int>(tensors[k + 1][0].cols());
            const int vec_dim = 4 * dl * dr;

            // Group Pauli terms at bond (k, k+1) with O(1) bitmask identity collapse
            std::array<double, 16> pure_weights{};
            bool has_pure = false;
            std::vector<std::pair<int, Eigen::MatrixXcd>> left_collapsed;
            std::vector<std::pair<int, Eigen::MatrixXcd>> right_collapsed;
            struct GenTerm {
                double w;
                const cd* L_ptr;
                const cd* R_ptr;
            };
            std::array<std::vector<GenTerm>, 16> gen_groups;

            std::array<Eigen::MatrixXcd, 16> l_sum_acc;
            std::array<Eigen::MatrixXcd, 16> r_sum_acc;
            std::array<bool, 16> has_l_acc{}, has_r_acc{};

            const auto& lm = left_masks[k];
            const auto& rm = right_masks[k + 2];
            const auto& l_slab = *l_envs[k];
            const auto& r_slab = *r_envs[k + 2];
            for (int r = 0; r < m_terms; ++r) {
                double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                bool l_id = true;
                bool r_id = true;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & lm[w]) l_id = false;
                    if ((h_eff.x_words[r][w] | h_eff.z_words[r][w]) & rm[w]) r_id = false;
                }
                int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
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
            std::vector<camps_parallel::FlatGenTerm> flat_gen;
            std::array<bool, 16> has_gen_pc{};
            for (int pc = 0; pc < 16; ++pc) {
                if (has_l_acc[pc]) left_collapsed.push_back({pc, std::move(l_sum_acc[pc])});
                if (has_r_acc[pc]) right_collapsed.push_back({pc, std::move(r_sum_acc[pc])});
                if (!gen_groups[pc].empty()) {
                    has_gen_pc[static_cast<std::size_t>(pc)] = true;
                    for (const auto& gt : gen_groups[pc]) {
                        flat_gen.push_back({pc, gt.w, gt.L_ptr, gt.R_ptr});
                    }
                }
            }

            const bool k0_pin = pin_flux_sw0 && is_flux_qubit[k];
            const bool k1_pin = pin_flux_sw0 && is_flux_qubit[k + 1];

            auto pack_block = [&](const TwoSiteBlock& blk, Eigen::VectorXcd& v) {
                v.resize(vec_dim);
                const int blk_sz = dl * dr;
                for (int s = 0; s < 4; ++s) {
                    std::copy_n(blk[s].data(), blk_sz, v.data() + s * blk_sz);
                }
            };
            auto unpack_block = [&](const Eigen::VectorXcd& v, TwoSiteBlock& blk) {
                const int blk_sz = dl * dr;
                for (int s = 0; s < 4; ++s) {
                    blk[s] = Eigen::Map<const Eigen::MatrixXcd>(v.data() + s * blk_sz, dl, dr);
                }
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
            std::array<TwoSiteBlock, 16> p_th_by_pc;
            auto apply_matvec = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock th_in;
                unpack_block(vin, th_in);
                if (k0_pin || k1_pin) project_pin(th_in);

                TwoSiteBlock th_out;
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
                if (!flat_gen.empty()) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (has_gen_pc[static_cast<std::size_t>(pc)]) {
                            apply_2q_pauli_block_(th_in, pc, p_th_by_pc[static_cast<std::size_t>(pc)]);
                        }
                    }
                    camps_parallel::accumulate_gen_terms_parallel(flat_gen, p_th_by_pc, dl, dr, th_out);
                }
                if (k0_pin || k1_pin) project_pin(th_out);
                pack_block(th_out, vout);
            };

            // Initial 2-site block Theta = A_k * B_{k+1}
            TwoSiteBlock th_init;
            th_init[0].noalias() = tensors[k][0] * tensors[k + 1][0];
            th_init[1].noalias() = tensors[k][0] * tensors[k + 1][1];
            th_init[2].noalias() = tensors[k][1] * tensors[k + 1][0];
            th_init[3].noalias() = tensors[k][1] * tensors[k + 1][1];
            if (k0_pin || k1_pin) project_pin(th_init);

            Eigen::VectorXcd v0;
            pack_block(th_init, v0);
            double nrm0 = v0.norm();
            if (nrm0 < 1e-14) {
                v0.setOnes();
                if (k0_pin || k1_pin) {
                    unpack_block(v0, th_init);
                    project_pin(th_init);
                    pack_block(th_init, v0);
                }
                nrm0 = v0.norm();
            }
            v0 /= nrm0;

            Eigen::VectorXcd v_opt(vec_dim);
            if (vec_dim <= 16) {
                Eigen::MatrixXcd h_loc(vec_dim, vec_dim);
                Eigen::VectorXcd e_col = Eigen::VectorXcd::Zero(vec_dim);
                Eigen::VectorXcd h_col(vec_dim);
                for (int c = 0; c < vec_dim; ++c) {
                    e_col(c) = 1.0;
                    apply_matvec(e_col, h_col);
                    h_loc.col(c) = h_col;
                    e_col(c) = 0.0;
                }
                h_loc = 0.5 * (h_loc + h_loc.adjoint().eval());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(h_loc);
                int idx_min = 0;
                if ((k0_pin || k1_pin)) {
                    // Pick lowest eigenvector inside non-zero pinned subspace
                    double best_ev = std::numeric_limits<double>::infinity();
                    for (int c = 0; c < vec_dim; ++c) {
                        TwoSiteBlock tb;
                        unpack_block(es.eigenvectors().col(c), tb);
                        project_pin(tb);
                        double p_nrm = tb[0].squaredNorm() + tb[1].squaredNorm() + tb[2].squaredNorm() + tb[3].squaredNorm();
                        if (p_nrm > 0.5 && es.eigenvalues()(c) < best_ev) {
                            best_ev = es.eigenvalues()(c);
                            idx_min = c;
                        }
                    }
                }
                cur_energy = es.eigenvalues()(idx_min);
                v_opt = es.eigenvectors().col(idx_min);
            } else {
                int m_st = std::min(lanczos_iter, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(m_st, 0.0), be(m_st, 0.0);
                Eigen::VectorXcd w(vec_dim);
                int k_used = m_st;
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_matvec(V.col(j), w);
                    if (j > 0) w.noalias() -= be[j - 1] * V.col(j - 1);
                    double aj = std::real(V.col(j).dot(w));
                    al[j] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) {
                        Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                        w.noalias() -= V.leftCols(j + 1) * ov;
                    }
                    double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[r];
                        for (int r = 0; r < j; ++r) {
                            tm(r, r + 1) = be[r];
                            tm(r + 1, r) = be[r];
                        }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                        double ce = ts.eigenvalues()(0);
                        double res = bj * std::abs(ts.eigenvectors()(j, 0));
                        if (bj < 1e-13 || (res < 1e-11 && std::abs(ce - pe) < 1e-11) || j == m_st - 1) {
                            k_used = j + 1;
                            cur_energy = ce;
                            Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                            v_opt.setZero();
                            for (int r = 0; r < k_used; ++r) v_opt.noalias() += c0(r) * V.col(r);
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

            // 20-coset Cl_2 / (Cl_1 x Cl_1) entanglement & truncation optimization
            if (allow_cl2) {
                TwoSiteBlock best_blk;
                const int best_c = camps_parallel::select_best_coset(th_opt, cl2_cosets, chi_max, best_blk);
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

            // SVD split across (k | k+1)
            Eigen::MatrixXcd mat_svd(2 * dl, 2 * dr);
            mat_svd.topLeftCorner(dl, dr) = th_opt[0];
            mat_svd.topRightCorner(dl, dr) = th_opt[1];
            mat_svd.bottomLeftCorner(dl, dr) = th_opt[2];
            mat_svd.bottomRightCorner(dl, dr) = th_opt[3];

            Eigen::VectorXd sv;
            Eigen::MatrixXcd u_full, v_full;
            if (mat_svd.allFinite()) {
                Eigen::BDCSVD<Eigen::MatrixXcd> svd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
                if (svd.singularValues().allFinite() && svd.matrixU().allFinite() && svd.matrixV().allFinite()) {
                    sv = svd.singularValues();
                    u_full = svd.matrixU();
                    v_full = svd.matrixV();
                } else {
                    Eigen::JacobiSVD<Eigen::MatrixXcd> jsvd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
                    sv = jsvd.singularValues();
                    u_full = jsvd.matrixU();
                    v_full = jsvd.matrixV();
                }
            } else {
                Eigen::MatrixXcd safe_mat = mat_svd.unaryExpr(
                    [](const std::complex<double>& z) {
                        return (std::isfinite(z.real()) && std::isfinite(z.imag())) ? z : std::complex<double>(0.0, 0.0);
                    }
                );
                Eigen::JacobiSVD<Eigen::MatrixXcd> jsvd(safe_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
                sv = jsvd.singularValues();
                u_full = jsvd.matrixU();
                v_full = jsvd.matrixV();
            }
            sv = sv.cwiseMax(0.0);
            double sn = sv.norm();
            if (sn > 0.0) sv /= sn;

            double s_vn = 0.0;
            int keep = 0;
            for (int i = 0; i < sv.size(); ++i) {
                double p = sv(i) * sv(i);
                if (p > 1e-15) s_vn -= p * std::log(p);
                if (sv(i) > 1e-12) ++keep;
            }
            keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));
            bond_entropies(k) = s_vn;

            Eigen::VectorXd sk = sv.head(keep);
            const double sk_n = sk.norm();
            if (sk_n > 0.0) {
                sk /= sk_n;
            } else {
                sk.setZero();
                sk(0) = 1.0;
            }
            Eigen::MatrixXcd uk = u_full.leftCols(keep);
            Eigen::MatrixXcd vhk = v_full.adjoint().topRows(keep);

            if (moving_right) {
                tensors[k][0] = uk.topRows(dl);
                tensors[k][1] = uk.bottomRows(dl);
                Eigen::MatrixXcd sv_vh = sk.asDiagonal() * vhk;
                tensors[k + 1][0] = sv_vh.leftCols(dr);
                tensors[k + 1][1] = sv_vh.rightCols(dr);
                l_envs[k + 1] = contract_left_step_(h_eff, l_envs[k], tensors[k], k);
            } else {
                Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
                tensors[k][0] = u_sv.topRows(dl);
                tensors[k][1] = u_sv.bottomRows(dl);
                tensors[k + 1][0] = vhk.leftCols(dr);
                tensors[k + 1][1] = vhk.rightCols(dr);
                r_envs[k + 1] = contract_right_step_(h_eff, r_envs[k + 2], tensors[k + 1], k + 1);
            }
        };

        for (int sw = 0; sw < total_sweeps; ++sw) {
            bool pin_sw0 = lieb_warmup && (sw == 0);
            bool allow_cl2 = (mode == 2) && (!pin_sw0) && (sw < total_sweeps - n_polish);

            for (int k = 0; k < P_ - 1; ++k) {
                solve_and_update_bond(k, true, pin_sw0, allow_cl2);
            }
            for (int k = P_ - 2; k >= 0; --k) {
                solve_and_update_bond(k, false, pin_sw0, allow_cl2);
            }
            sweep_e_hist.push_back(cur_energy);
            if (sw >= 2 && !allow_cl2 && std::abs(cur_energy - prev_energy) < tol) {
                break;
            }
            prev_energy = cur_energy;
        }

        auto measure_table = [&](BitPackedPauliSumCpp obs) -> Eigen::VectorXd {
            if (obs.num_terms == 0) return Eigen::VectorXd();
            obs.conjugate_gates_in_place(clifford_gates, true);
            return camps_parallel::eval_pauli_expectations(obs, tensors);
        };

        CampsRunResultCpp res;
        // Re-evaluate true variational expectation value <phi_final | H_eff | phi_final> on the truncated MPS
        const double final_energy = camps_parallel::eval_pauli_expectations(h_eff, tensors).sum();
        res.energy = final_energy;
        res.energy_per_spin = final_energy / static_cast<double>(P_);
        res.sweep_energies = Eigen::Map<const Eigen::VectorXd>(sweep_e_hist.data(), sweep_e_hist.size());
        res.mps_bond_entropies = bond_entropies;
        res.mps_half_cut_entropy = bond_entropies(P_ / 2 - 1);
        res.mps_max_entropy = bond_entropies.maxCoeff();
        res.plaquette_fluxes = measure_table(plaq_table_);
        res.mean_flux = (plaq_table_.num_terms > 0)
            ? res.plaquette_fluxes.mean()
            : std::numeric_limits<double>::quiet_NaN();

        const int codes[3] = {1, 3, 2};
        for (int ax = 0; ax < 3; ++ax) {
            BitPackedPauliSumCpp mt(P_);
            for (int q = 0; q < P_; ++q) mt.add_term(1.0, {{q, codes[ax]}});
            res.magnetization(ax) = measure_table(mt).mean();
        }
        res.mag_111 = (res.magnetization(0) + res.magnetization(1) + res.magnetization(2)) / std::sqrt(3.0);
        res.num_clifford_gates = static_cast<int>(clifford_gates.size());
        res.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) {
            max_bd = std::max(max_bd, static_cast<int>(tensors[q][0].cols()));
        }
        res.max_bond_dim_used = max_bd;
        if (out_incumbent != nullptr) {
            out_incumbent->energy = res.energy;
            out_incumbent->result = res;
            out_incumbent->clifford_gates = std::move(clifford_gates);
            out_incumbent->tensors = std::move(tensors);
        }
        return res;
    }
};

}  // namespace equipoise
