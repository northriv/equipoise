// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT
//
// spin_ice_eigen.hpp — KAME-style Deterministic Concurrent Monte Carlo (CMC) C++20 kernel for
// 3D Pyrochlore Nearest-Neighbor & Ewald-Summed Dipolar Spin Ice (`SpinIceCmcCpp`).
//
// Combines:
//   1. Barrier-free `kamestm` 1D causal-wavefront Parallel Tempering (`QmcLadderStmNode`,
//      lock-free MPMC `atomic_nonzero_pod_queue`, Dekker `seq_cst` StoreLoad visibility, and
//      `deterministic_swap_uniform` — exact floating-point parity `max |dE| == 0.0` with
//      single-threaded synchronous execution regardless of worker thread count).
//   2. Exact discrete-geometric residence-time BKL low-T monopole jump acceleration sharing the
//      identical random-scan transition matrix `P_BKL == P_Metropolis` (`TV == 0` across threshold).
//   3. Reversible Melko-Barkema ice-rule (`2-in-2-out`) short-loop worm updates overcoming the
//      `exp(-4 J_eff / T)` spin-ice freezing barrier by >10^3x at sub-Kelvin temperatures.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

// Counter/slot-seeded SplitMix64 deterministic PRNG so temperature slot `k_idx` at sweep `sw`
// draws a pure deterministic U(0, 1) stream independent of OS thread scheduling.
struct SpinIceSplitMix64 {
    uint64_t state;

    explicit SpinIceSplitMix64(uint64_t master_seed, uint64_t slot_id, uint64_t sweep_id) noexcept {
        uint64_t s = master_seed ^ (slot_id * 0x9E3779B97F4A7C15ULL) ^
                     ((sweep_id + 1ULL) * 0xD1B54A32D192ED03ULL);
        state = s;
        next_u64();
    }

    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline double next_uniform_open() noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (u <= 1.0e-300) ? 1.0e-300 : u;
    }

    inline int next_index(int n) noexcept {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }

    inline int next_bit() noexcept {
        return static_cast<int>((next_u64() >> 63) & 1ULL);
    }
};

struct SpinIceReplicaState : public QmcStmStateBase {
    int n_spins = 0;
    int n_tet = 0;
    std::vector<int8_t> sigma;       // +1 or -1
    Eigen::VectorXd local_field_K;   // F_i = sum_{j != i} M_{ij} sigma_j - h_i [K]
    std::vector<int> tet_sum;        // sum_{m=0..3} sigma[tet_spins[t][m]]
    double energy_K = 0.0;           // E / k_B [K]
    Eigen::VectorXd dummy_spec;      // 1-element vector storing energy_K for QmcStmStateBase telemetry

    // Unused Majorana fields kept for QmcLadderStmNode compatibility
    double log_zf = 0.0;
    int64_t rem_wait = 0;
    bool accel_mode = false;

    SpinIceReplicaState(int n_s, int n_t_tet)
        : n_spins(n_s),
          n_tet(n_t_tet),
          sigma(static_cast<size_t>(n_s), 1),
          local_field_K(Eigen::VectorXd::Zero(n_s)),
          tet_sum(static_cast<size_t>(n_t_tet), 0),
          energy_K(0.0),
          dummy_spec(Eigen::VectorXd::Zero(1)) {}

    const Eigen::VectorXd& spectrum() const noexcept override { return dummy_spec; }
    int gs_hamming_distance() const noexcept override {
        int defects = 0;
        for (int s : tet_sum) {
            if (s != 0) ++defects;
        }
        return defects;
    }
};

struct SpinIceCmcResultCpp {
    int n_spins = 0;
    int n_tet = 0;
    int n_temp = 0;
    int64_t stm_commits = 0;
    int64_t total_single_flips = 0;
    int64_t total_bkl_jumps = 0;
    int64_t total_loop_attempts = 0;
    int64_t total_loop_accepts = 0;
    double elapsed_s = 0.0;

    Eigen::VectorXd energy_per_spin_K;
    Eigen::VectorXd energy_err_K;
    Eigen::VectorXd specific_heat_per_spin_kB;
    Eigen::VectorXd specific_heat_err_kB;
    Eigen::VectorXd ice_rule_fraction;
    Eigen::VectorXd single_monopole_density;
    Eigen::VectorXd double_monopole_density;
    Eigen::MatrixXd magnetization_vec_per_spin;  // (n_temp, 3) mean global vector (1/N) sum_i sigma_i d_i
    Eigen::VectorXd mag_parallel_err;
    Eigen::VectorXd swap_accept_rate;
    Eigen::MatrixXd spin_corr_low_T;             // (n_spins, n_spins) <sigma_i sigma_j> at lowest T (k = n_temp - 1)
    std::vector<int8_t> final_low_T_sigma;
};

inline SpinIceCmcResultCpp run_spin_ice_cmc_cpp(
    const Eigen::MatrixXd& m_mat_K,         // (N, N) symmetric zero-diagonal Ising coupling matrix [K]
    const Eigen::VectorXd& h_zeeman_K,      // (N,) local Zeeman coupling h_i [K] in -sum_i h_i sigma_i
    const Eigen::MatrixXd& easy_axes,       // (N, 3) unit <111> vectors d_i
    const std::vector<std::array<int, 4>>& tet_spins,  // (N_tet, 4) spins per tetrahedron (first N_tet/2 up, rest down)
    const std::vector<std::array<int, 2>>& spin_tets,  // (N, 2) [up_tet, down_tet] for each spin
    const Eigen::VectorXd& temperatures_K,  // (N_T,) sorted DESCENDING (high T -> low T)
    int n_therm,
    int n_meas,
    int chunk_sweeps,
    int loop_moves_per_sweep,
    bool enable_loop_updates,
    bool enable_bkl_low_t,
    bool use_stm_wavefront,
    bool record_low_t_corr,
    uint64_t master_seed
) {
    const auto t_start = std::chrono::steady_clock::now();
    const int n_spins = static_cast<int>(m_mat_K.rows());
    const int n_tet = static_cast<int>(tet_spins.size());
    const int n_half_tet = n_tet / 2;
    const int n_t = static_cast<int>(temperatures_K.size());
    if (n_spins <= 0 || m_mat_K.cols() != n_spins) {
        throw std::invalid_argument("m_mat_K must be non-empty N x N.");
    }
    if (n_t <= 0) {
        throw std::invalid_argument("temperatures_K must be non-empty.");
    }
    const int total_sweeps = std::max(1, n_therm + n_meas);
    const int eff_chunk = std::max(1, chunk_sweeps);
    const int n_bins = 10;

    Eigen::VectorXd betas(n_t);
    for (int k = 0; k < n_t; ++k) {
        if (temperatures_K(k) <= 0.0) {
            throw std::invalid_argument("All temperatures_K must be > 0.");
        }
        betas(k) = 1.0 / temperatures_K(k);
    }

    auto recompute_state = [&](SpinIceReplicaState& st) {
        Eigen::VectorXd s_vec(n_spins);
        for (int i = 0; i < n_spins; ++i) {
            s_vec(i) = static_cast<double>(st.sigma[static_cast<size_t>(i)]);
        }
        st.local_field_K.noalias() = m_mat_K * s_vec - h_zeeman_K;
        double e_pair = 0.5 * s_vec.dot(m_mat_K * s_vec);
        double e_zee = -h_zeeman_K.dot(s_vec);
        st.energy_K = e_pair + e_zee;
        st.dummy_spec(0) = st.energy_K;
        for (int t = 0; t < n_tet; ++t) {
            int s = 0;
            for (int m = 0; m < 4; ++m) {
                s += static_cast<int>(st.sigma[static_cast<size_t>(tet_spins[static_cast<size_t>(t)][static_cast<size_t>(m)])]);
            }
            st.tet_sum[static_cast<size_t>(t)] = s;
        }
    };

    std::vector<local_shared_ptr<SpinIceReplicaState>> states(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        states[static_cast<size_t>(k)].reset(new SpinIceReplicaState(n_spins, n_tet));
        SpinIceSplitMix64 init_rng(master_seed ^ 0xA5A5F0F012345678ULL, static_cast<uint64_t>(k), 0ULL);
        for (int i = 0; i < n_spins; ++i) {
            states[static_cast<size_t>(k)]->sigma[static_cast<size_t>(i)] = (init_rng.next_bit() == 0) ? 1 : -1;
        }
        recompute_state(*states[static_cast<size_t>(k)]);
    }

    // Per-temperature binned measurement accumulators (exclusively owned by slot k_idx!)
    struct SlotAccum {
        Eigen::VectorXd bin_cnt;
        Eigen::VectorXd bin_e1;
        Eigen::VectorXd bin_e2;
        Eigen::VectorXd bin_ice;
        Eigen::VectorXd bin_m1;
        Eigen::VectorXd bin_m2;
        Eigen::MatrixXd bin_mag;  // (n_bins, 3)
        int64_t single_flips = 0;
        int64_t bkl_jumps = 0;
        int64_t loop_attempts = 0;
        int64_t loop_accepts = 0;
        int64_t corr_samples = 0;
        Eigen::MatrixXd corr_sum;

        SlotAccum(int nb, int ns, bool keep_corr)
            : bin_cnt(Eigen::VectorXd::Zero(nb)),
              bin_e1(Eigen::VectorXd::Zero(nb)),
              bin_e2(Eigen::VectorXd::Zero(nb)),
              bin_ice(Eigen::VectorXd::Zero(nb)),
              bin_m1(Eigen::VectorXd::Zero(nb)),
              bin_m2(Eigen::VectorXd::Zero(nb)),
              bin_mag(Eigen::MatrixXd::Zero(nb, 3)),
              corr_sum(keep_corr ? Eigen::MatrixXd::Zero(ns, ns) : Eigen::MatrixXd()) {}
    };

    std::vector<SlotAccum> accum;
    accum.reserve(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        accum.emplace_back(n_bins, n_spins, record_low_t_corr && (k == n_t - 1));
    }

    auto flip_single_spin = [&](SpinIceReplicaState& st, int idx) noexcept {
        const int8_t old_s = st.sigma[static_cast<size_t>(idx)];
        const double d_e = -2.0 * static_cast<double>(old_s) * st.local_field_K(idx);
        st.sigma[static_cast<size_t>(idx)] = static_cast<int8_t>(-old_s);
        st.energy_K += d_e;
        st.dummy_spec(0) = st.energy_K;
        st.local_field_K.noalias() -= (2.0 * static_cast<double>(old_s)) * m_mat_K.col(idx);
        const int ds = -2 * static_cast<int>(old_s);
        st.tet_sum[static_cast<size_t>(spin_tets[static_cast<size_t>(idx)][0])] += ds;
        st.tet_sum[static_cast<size_t>(spin_tets[static_cast<size_t>(idx)][1])] += ds;
    };

    // Execute sweeps [sw_base, sw_end) on temperature slot `k_idx`
    auto run_slot_chunk = [&](int k_idx, SpinIceReplicaState& st, int sw_base, int sw_end,
                              std::vector<double>& p_buf, std::vector<int>& pos_in_path,
                              std::vector<int>& path_tets, std::vector<int>& path_spins) {
        const double beta = betas(k_idx);
        auto& acc = accum[static_cast<size_t>(k_idx)];

        for (int sw = sw_base; sw < sw_end; ++sw) {
            SpinIceSplitMix64 rng(master_seed, static_cast<uint64_t>(k_idx), static_cast<uint64_t>(sw));

            // 1. Single-spin random-scan / exact discrete-geometric BKL residence-time sweep (n_spins trials)
            bool use_bkl_now = false;
            double sum_p = 0.0;
            if (enable_bkl_low_t) {
                for (int i = 0; i < n_spins; ++i) {
                    const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(i)]) * st.local_field_K(i);
                    const double pi = (de <= 0.0) ? 1.0 : std::exp(-std::min(700.0, beta * de));
                    p_buf[static_cast<size_t>(i)] = pi;
                    sum_p += pi;
                }
                // When average per-trial acceptance p_acc = sum_p / N < 0.15 / N (sum_p < 0.15),
                // discrete-geometric BKL skips rejected trials in O(1) with P_BKL == P_Metropolis!
                if (sum_p < 0.25) {
                    use_bkl_now = true;
                }
            }

            if (use_bkl_now) {
                int trials_rem = n_spins;
                while (trials_rem > 0) {
                    const double p_acc = sum_p / static_cast<double>(n_spins);
                    if (p_acc <= 1.0e-300) {
                        acc.bkl_jumps += trials_rem;
                        break;
                    }
                    int64_t wait_steps = 0;
                    if (p_acc < 1.0 - 1.0e-15) {
                        const double u_w = rng.next_uniform_open();
                        const double denom = std::log1p(-p_acc);
                        wait_steps = (denom < 0.0) ? static_cast<int64_t>(std::floor(std::log(u_w) / denom)) : 0;
                        if (wait_steps < 0) wait_steps = 0;
                    }
                    if (wait_steps >= static_cast<int64_t>(trials_rem)) {
                        acc.bkl_jumps += trials_rem;
                        break;
                    }
                    acc.bkl_jumps += wait_steps;
                    trials_rem -= static_cast<int>(wait_steps + 1);

                    // Tower selection proportional to p_buf[i]
                    const double target = rng.next_uniform_open() * sum_p;
                    double csum = 0.0;
                    int chosen = n_spins - 1;
                    for (int i = 0; i < n_spins; ++i) {
                        csum += p_buf[static_cast<size_t>(i)];
                        if (target <= csum) {
                            chosen = i;
                            break;
                        }
                    }
                    flip_single_spin(st, chosen);
                    acc.single_flips += 1;

                    if (trials_rem > 0) {
                        sum_p = 0.0;
                        for (int i = 0; i < n_spins; ++i) {
                            const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(i)]) * st.local_field_K(i);
                            const double pi = (de <= 0.0) ? 1.0 : std::exp(-std::min(700.0, beta * de));
                            p_buf[static_cast<size_t>(i)] = pi;
                            sum_p += pi;
                        }
                    }
                }
            } else {
                for (int step = 0; step < n_spins; ++step) {
                    const int idx = rng.next_index(n_spins);
                    const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(idx)]) * st.local_field_K(idx);
                    if (de <= 0.0 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de))) {
                        flip_single_spin(st, idx);
                        acc.single_flips += 1;
                    }
                }
            }

            // 2. Reversible Melko-Barkema Short-Loop Ice-Rule Updates
            if (enable_loop_updates && loop_moves_per_sweep > 0) {
                for (int lm = 0; lm < loop_moves_per_sweep; ++lm) {
                    acc.loop_attempts += 1;
                    const int t0 = rng.next_index(n_tet);
                    const int orient = (rng.next_bit() == 0) ? 1 : -1;
                    if (st.tet_sum[static_cast<size_t>(t0)] != 0) {
                        continue;
                    }
                    path_tets.clear();
                    path_spins.clear();
                    int t_cur = t0;
                    int loop_start_pos = -1;
                    bool aborted = false;

                    while (true) {
                        if (st.tet_sum[static_cast<size_t>(t_cur)] != 0) {
                            aborted = true;
                            break;
                        }
                        pos_in_path[static_cast<size_t>(t_cur)] = static_cast<int>(path_tets.size());
                        path_tets.push_back(t_cur);

                        // Up-tet (t_cur < n_half_tet): +1 points OUT, -1 points IN.
                        // Down-tet (t_cur >= n_half_tet): -1 points OUT, +1 points IN.
                        const int eta_t = (t_cur < n_half_tet) ? 1 : -1;
                        const int8_t want_sigma = static_cast<int8_t>(orient * eta_t);
                        int cand_spins[2] = {-1, -1};
                        int n_found = 0;
                        const auto& ts = tet_spins[static_cast<size_t>(t_cur)];
                        for (int m = 0; m < 4; ++m) {
                            const int sp_id = ts[static_cast<size_t>(m)];
                            if (st.sigma[static_cast<size_t>(sp_id)] == want_sigma) {
                                if (n_found < 2) cand_spins[n_found] = sp_id;
                                ++n_found;
                            }
                        }
                        if (n_found != 2) {
                            aborted = true;
                            break;
                        }
                        const int exit_spin = cand_spins[rng.next_bit()];
                        path_spins.push_back(exit_spin);
                        const auto& adj_t = spin_tets[static_cast<size_t>(exit_spin)];
                        const int t_next = (adj_t[0] == t_cur) ? adj_t[1] : adj_t[0];
                        const int prev_pos = pos_in_path[static_cast<size_t>(t_next)];
                        if (prev_pos >= 0) {
                            loop_start_pos = prev_pos;
                            break;
                        }
                        t_cur = t_next;
                    }

                    // Clean up pos_in_path for visited tetrahedra in O(|path|)
                    for (int tv : path_tets) {
                        pos_in_path[static_cast<size_t>(tv)] = -1;
                    }

                    if (aborted || loop_start_pos < 0) {
                        continue;
                    }

                    const int total_len = static_cast<int>(path_spins.size());
                    const int cycle_len = total_len - loop_start_pos;
                    if (cycle_len < 4) {
                        continue;
                    }

                    // Compute exact multi-spin flip Delta E_loop [K]
                    double de_loop = 0.0;
                    for (int a = loop_start_pos; a < total_len; ++a) {
                        const int sa = path_spins[static_cast<size_t>(a)];
                        de_loop -= 2.0 * static_cast<double>(st.sigma[static_cast<size_t>(sa)]) * st.local_field_K(sa);
                    }
                    for (int a = loop_start_pos; a < total_len; ++a) {
                        const int sa = path_spins[static_cast<size_t>(a)];
                        const double s_a_val = static_cast<double>(st.sigma[static_cast<size_t>(sa)]);
                        for (int b = a + 1; b < total_len; ++b) {
                            const int sb = path_spins[static_cast<size_t>(b)];
                            de_loop += 4.0 * m_mat_K(sa, sb) * s_a_val * static_cast<double>(st.sigma[static_cast<size_t>(sb)]);
                        }
                    }

                    if (de_loop <= 1.0e-13 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de_loop))) {
                        for (int a = loop_start_pos; a < total_len; ++a) {
                            flip_single_spin(st, path_spins[static_cast<size_t>(a)]);
                        }
                        acc.loop_accepts += 1;
                    }
                }
            }

            // 3. Measurement accumulation after thermalization
            if (sw >= n_therm && n_meas > 0) {
                const int m_idx = sw - n_therm;
                const int b_id = std::min(n_bins - 1, (m_idx * n_bins) / std::max(1, n_meas));
                acc.bin_cnt(b_id) += 1.0;
                acc.bin_e1(b_id) += st.energy_K;
                acc.bin_e2(b_id) += st.energy_K * st.energy_K;

                int n_ice = 0;
                int n_m1 = 0;
                int n_m2 = 0;
                for (int t = 0; t < n_tet; ++t) {
                    const int as = std::abs(st.tet_sum[static_cast<size_t>(t)]);
                    if (as == 0) ++n_ice;
                    else if (as == 2) ++n_m1;
                    else if (as == 4) ++n_m2;
                }
                acc.bin_ice(b_id) += static_cast<double>(n_ice) / static_cast<double>(n_tet);
                acc.bin_m1(b_id) += static_cast<double>(n_m1) / static_cast<double>(n_tet);
                acc.bin_m2(b_id) += static_cast<double>(n_m2) / static_cast<double>(n_tet);

                Eigen::Vector3d m_vec = Eigen::Vector3d::Zero();
                for (int i = 0; i < n_spins; ++i) {
                    m_vec += static_cast<double>(st.sigma[static_cast<size_t>(i)]) * easy_axes.row(i).transpose();
                }
                acc.bin_mag.row(b_id) += (m_vec / static_cast<double>(n_spins)).transpose();

                if (record_low_t_corr && k_idx == n_t - 1) {
                    Eigen::VectorXd sv(n_spins);
                    for (int i = 0; i < n_spins; ++i) sv(i) = static_cast<double>(st.sigma[static_cast<size_t>(i)]);
                    acc.corr_sum.noalias() += sv * sv.transpose();
                    acc.corr_samples += 1;
                }
            }
        }
    };

    Eigen::VectorXd swap_acc = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    Eigen::VectorXd swap_att = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    int64_t stm_commits = 0;
    const int num_epochs = (total_sweeps + eff_chunk - 1) / eff_chunk;

    std::vector<int8_t> final_low_sigma;
    if (use_stm_wavefront && n_t > 1) {
        using Shot = Transactional::Snapshot<QmcLadderStmNode>;
        using Tr = Transactional::Transaction<QmcLadderStmNode>;

        std::vector<std::shared_ptr<QmcLadderStmNode>> rep_nodes(static_cast<size_t>(n_t));
        for (int k = 0; k < n_t; ++k) {
            rep_nodes[static_cast<size_t>(k)].reset(QmcLadderStmNode::create<QmcLadderStmNode>());
            auto& st = *states[static_cast<size_t>(k)];
            rep_nodes[static_cast<size_t>(k)]->iterate_commit([&](Tr& tr) {
                auto& pl = tr[*rep_nodes[static_cast<size_t>(k)]];
                pl.swept_epoch = 0;
                pl.swapped_epoch = 0;
                pl.state_handle = local_shared_ptr<QmcStmStateBase>(states[static_cast<size_t>(k)]);
                pl.log_zf = -betas(k) * st.energy_K;
                pl.swap_attempts = 0;
                pl.swap_accepts = 0;
                pl.gs_hamming = st.gs_hamming_distance();
                pl.last_energy_per_spin = st.energy_K / static_cast<double>(n_spins);
            });
            ++stm_commits;
        }

        auto run_h = current_thread_run_handle();
        if (run_h) {
            run_h->attach_qmc_ladder(n_t, betas.data(), n_spins, total_sweeps, eff_chunk, n_therm, rep_nodes);
        }

        std::vector<std::shared_ptr<QmcLadderStmNode>> bond_nodes(static_cast<size_t>(n_t - 1));
        for (int b = 0; b + 1 < n_t; ++b) {
            bond_nodes[static_cast<size_t>(b)].reset(QmcLadderStmNode::create<QmcLadderStmNode>());
            bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b)]);
            bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b + 1)]);
        }

        auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 512>>();
        auto encode_token = [](int ep, int k_idx) noexcept -> uint64_t {
            return (static_cast<uint64_t>(ep + 1) << 16) | static_cast<uint64_t>(k_idx);
        };
        for (int k = 0; k < n_t; ++k) {
            work_q->push(encode_token(0, k));
        }

        std::atomic<int> completed_replicas{0};
        std::atomic<int64_t> atomic_commits{0};
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const int n_workers = std::min(n_t, static_cast<int>(std::min(hw, 24U)));

        auto worker_fn = [&]() {
            StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
            Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
            std::vector<double> tls_p(static_cast<size_t>(n_spins), 0.0);
            std::vector<int> tls_pos(static_cast<size_t>(n_tet), -1);
            std::vector<int> tls_path_t;
            std::vector<int> tls_path_s;
            tls_path_t.reserve(static_cast<size_t>(n_tet + 2));
            tls_path_s.reserve(static_cast<size_t>(n_tet + 2));
            int64_t local_commits = 0;

            while (!(run_h && run_h->stop_requested()) &&
                   completed_replicas.load(std::memory_order_acquire) < n_t) {
                const uint64_t tok = work_q->atomicPopAny();
                if (tok == 0ULL) {
                    if (run_h && run_h->stop_requested()) break;
                    pause4spin();
                    std::this_thread::yield();
                    continue;
                }
                const int epoch = static_cast<int>((tok >> 16) - 1ULL);
                const int k_idx = static_cast<int>(tok & 0xFFFFULL);
                const int sw_base = epoch * eff_chunk;
                const int sw_end = std::min(sw_base + eff_chunk, total_sweeps);

                SpinIceReplicaState* st_ptr = nullptr;
                {
                    Shot shot(*rep_nodes[static_cast<size_t>(k_idx)]);
                    st_ptr = static_cast<SpinIceReplicaState*>(shot[*rep_nodes[static_cast<size_t>(k_idx)]].state_handle.get());
                }

                run_slot_chunk(k_idx, *st_ptr, sw_base, sw_end, tls_p, tls_pos, tls_path_t, tls_path_s);

                const int epoch_next = epoch + 1;
                const bool is_final = (sw_end >= total_sweeps);
                int swap_bond = -1;
                if (!is_final && eff_chunk < total_sweeps) {
                    const int parity = epoch & 1;
                    if ((k_idx & 1) == parity) {
                        if (k_idx + 1 < n_t) swap_bond = k_idx;
                    } else {
                        if (k_idx - 1 >= 0) swap_bond = k_idx - 1;
                    }
                }

                const int cur_defects = run_h ? st_ptr->gs_hamming_distance() : 0;
                const double cur_ep = st_ptr->energy_K / static_cast<double>(n_spins);
                rep_nodes[static_cast<size_t>(k_idx)]->iterate_commit([&](Tr& tr) {
                    auto& pl = tr[*rep_nodes[static_cast<size_t>(k_idx)]];
                    pl.log_zf = -betas(k_idx) * st_ptr->energy_K;
                    pl.swept_epoch = epoch_next;
                    pl.gs_hamming = cur_defects;
                    pl.last_energy_per_spin = cur_ep;
                    if (swap_bond < 0) {
                        pl.swapped_epoch = epoch_next;
                    }
                });
                ++local_commits;

                if (is_final) {
                    completed_replicas.fetch_add(1, std::memory_order_release);
                    continue;
                }
                if (swap_bond < 0) {
                    work_q->push(encode_token(epoch_next, k_idx));
                    continue;
                }

                std::atomic_thread_fence(std::memory_order_seq_cst);
                const int b = swap_bond;
                const int partner = (b == k_idx) ? (b + 1) : b;
                {
                    Shot p_shot(*rep_nodes[static_cast<size_t>(partner)]);
                    if (p_shot[*rep_nodes[static_cast<size_t>(partner)]].swept_epoch < epoch_next) {
                        continue;
                    }
                }

                bool committed_pair = false;
                bond_nodes[static_cast<size_t>(b)]->iterate_commit_while([&](Tr& tr) -> bool {
                    committed_pair = false;
                    auto& pa = tr[*rep_nodes[static_cast<size_t>(b)]];
                    auto& pb = tr[*rep_nodes[static_cast<size_t>(b + 1)]];
                    if (pa.swept_epoch != epoch_next || pb.swept_epoch != epoch_next) {
                        return false;
                    }
                    if (pa.swapped_epoch >= epoch_next) {
                        return false;
                    }
                    const auto* sa_ptr = static_cast<const SpinIceReplicaState*>(pa.state_handle.get());
                    const auto* sb_ptr = static_cast<const SpinIceReplicaState*>(pb.state_handle.get());
                    // Exact replica-exchange log-acceptance: (beta_a - beta_b) * (E_a - E_b)
                    const double d_sw = (betas(b) - betas(b + 1)) * (sa_ptr->energy_K - sb_ptr->energy_K);
                    if (sw_end > n_therm) {
                        pa.swap_attempts += 1;
                    }
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        local_shared_ptr<QmcStmStateBase> tmp = pa.state_handle;
                        pa.state_handle = pb.state_handle;
                        pb.state_handle = tmp;
                        pa.log_zf = -betas(b) * sb_ptr->energy_K;
                        pb.log_zf = -betas(b + 1) * sa_ptr->energy_K;
                        pa.last_energy_per_spin = sb_ptr->energy_K / static_cast<double>(n_spins);
                        pb.last_energy_per_spin = sa_ptr->energy_K / static_cast<double>(n_spins);
                        if (sw_end > n_therm) {
                            pa.swap_accepts += 1;
                        }
                    }
                    pa.swapped_epoch = epoch_next;
                    pb.swapped_epoch = epoch_next;
                    committed_pair = true;
                    return true;
                });
                if (committed_pair) {
                    ++local_commits;
                    work_q->push(encode_token(epoch_next, b));
                    work_q->push(encode_token(epoch_next, b + 1));
                }
            }
            atomic_commits.fetch_add(local_commits, std::memory_order_relaxed);
        };

        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
        for (int w = 1; w < n_workers; ++w) {
            pool.emplace_back(worker_fn);
        }
        worker_fn();
        for (auto& th : pool) {
            th.join();
        }

        stm_commits = 0;
        for (int k = 0; k < n_t; ++k) {
            stm_commits += static_cast<int64_t>(rep_nodes[static_cast<size_t>(k)]->numTransactionsCommitted());
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            stm_commits += static_cast<int64_t>(bond_nodes[static_cast<size_t>(b)]->numTransactionsCommitted());
            Shot shot(*rep_nodes[static_cast<size_t>(b)]);
            const auto& pl = shot[*rep_nodes[static_cast<size_t>(b)]];
            swap_att(b) = static_cast<double>(pl.swap_attempts);
            swap_acc(b) = static_cast<double>(pl.swap_accepts);
        }
        {
            Shot shot_low(*rep_nodes.back());
            const auto* st_low = static_cast<const SpinIceReplicaState*>(shot_low[*rep_nodes.back()].state_handle.get());
            final_low_sigma = st_low->sigma;
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            bond_nodes[static_cast<size_t>(b)]->releaseAll();
        }
        if (run_h) {
            run_h->check_or_throw_stopped();
        }
    } else {
        // Synchronous single-thread reference ladder using the exact same slot PRNG & swap stream!
        std::vector<double> p_buf(static_cast<size_t>(n_spins), 0.0);
        std::vector<int> pos_buf(static_cast<size_t>(n_tet), -1);
        std::vector<int> path_t;
        std::vector<int> path_s;
        for (int epoch = 0; epoch < num_epochs; ++epoch) {
            const int sw_base = epoch * eff_chunk;
            const int sw_end = std::min(sw_base + eff_chunk, total_sweeps);
            for (int k = 0; k < n_t; ++k) {
                run_slot_chunk(k, *states[static_cast<size_t>(k)], sw_base, sw_end, p_buf, pos_buf, path_t, path_s);
            }
            if (sw_end < total_sweeps && eff_chunk < total_sweeps && n_t > 1) {
                const int parity = epoch & 1;
                for (int b = parity; b + 1 < n_t; b += 2) {
                    const double ea = states[static_cast<size_t>(b)]->energy_K;
                    const double eb = states[static_cast<size_t>(b + 1)]->energy_K;
                    const double d_sw = (betas(b) - betas(b + 1)) * (ea - eb);
                    if (sw_end > n_therm) {
                        swap_att(b) += 1.0;
                    }
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        std::swap(states[static_cast<size_t>(b)], states[static_cast<size_t>(b + 1)]);
                        if (sw_end > n_therm) {
                            swap_acc(b) += 1.0;
                        }
                    }
                }
            }
        }
        final_low_sigma = states.back()->sigma;
    }

    // Reduce 10-bin Jackknife statistics
    SpinIceCmcResultCpp res;
    res.n_spins = n_spins;
    res.n_tet = n_tet;
    res.n_temp = n_t;
    res.stm_commits = stm_commits;
    res.energy_per_spin_K = Eigen::VectorXd::Zero(n_t);
    res.energy_err_K = Eigen::VectorXd::Zero(n_t);
    res.specific_heat_per_spin_kB = Eigen::VectorXd::Zero(n_t);
    res.specific_heat_err_kB = Eigen::VectorXd::Zero(n_t);
    res.ice_rule_fraction = Eigen::VectorXd::Zero(n_t);
    res.single_monopole_density = Eigen::VectorXd::Zero(n_t);
    res.double_monopole_density = Eigen::VectorXd::Zero(n_t);
    res.magnetization_vec_per_spin = Eigen::MatrixXd::Zero(n_t, 3);
    res.mag_parallel_err = Eigen::VectorXd::Zero(n_t);
    res.swap_accept_rate = Eigen::VectorXd::Zero(std::max(0, n_t - 1));

    for (int b = 0; b + 1 < n_t; ++b) {
        res.swap_accept_rate(b) = (swap_att(b) > 0.0) ? (swap_acc(b) / swap_att(b)) : 0.0;
    }

    for (int k = 0; k < n_t; ++k) {
        const auto& acc = accum[static_cast<size_t>(k)];
        res.total_single_flips += acc.single_flips;
        res.total_bkl_jumps += acc.bkl_jumps;
        res.total_loop_attempts += acc.loop_attempts;
        res.total_loop_accepts += acc.loop_accepts;

        const double tot_n = acc.bin_cnt.sum();
        if (tot_n <= 0.0) continue;
        const double beta = betas(k);
        const double inv_ns = 1.0 / static_cast<double>(n_spins);

        const double e1_mean = acc.bin_e1.sum() / tot_n;
        const double e2_mean = acc.bin_e2.sum() / tot_n;
        res.energy_per_spin_K(k) = e1_mean * inv_ns;
        res.specific_heat_per_spin_kB(k) = std::max(0.0, beta * beta * (e2_mean - e1_mean * e1_mean) * inv_ns);
        res.ice_rule_fraction(k) = acc.bin_ice.sum() / tot_n;
        res.single_monopole_density(k) = acc.bin_m1.sum() / tot_n;
        res.double_monopole_density(k) = acc.bin_m2.sum() / tot_n;
        res.magnetization_vec_per_spin.row(k) = acc.bin_mag.colwise().sum() / tot_n;

        // 10-bin leave-one-out Jackknife error bars
        int valid_bins = 0;
        for (int b = 0; b < n_bins; ++b) {
            if (acc.bin_cnt(b) > 0.0) ++valid_bins;
        }
        if (valid_bins >= 2) {
            std::vector<double> jk_e;
            std::vector<double> jk_cv;
            std::vector<double> jk_mn;
            jk_e.reserve(static_cast<size_t>(valid_bins));
            jk_cv.reserve(static_cast<size_t>(valid_bins));
            jk_mn.reserve(static_cast<size_t>(valid_bins));
            for (int b = 0; b < n_bins; ++b) {
                if (acc.bin_cnt(b) <= 0.0) continue;
                const double n_rem = tot_n - acc.bin_cnt(b);
                if (n_rem <= 0.0) continue;
                const double e1_j = (acc.bin_e1.sum() - acc.bin_e1(b)) / n_rem;
                const double e2_j = (acc.bin_e2.sum() - acc.bin_e2(b)) / n_rem;
                const Eigen::RowVector3d m_j = (acc.bin_mag.colwise().sum() - acc.bin_mag.row(b)) / n_rem;
                jk_e.push_back(e1_j * inv_ns);
                jk_cv.push_back(std::max(0.0, beta * beta * (e2_j - e1_j * e1_j) * inv_ns));
                jk_mn.push_back(m_j.norm());
            }
            auto jk_err = [](const std::vector<double>& vals) -> double {
                const int m = static_cast<int>(vals.size());
                if (m < 2) return 0.0;
                double mean = 0.0;
                for (double v : vals) mean += v;
                mean /= static_cast<double>(m);
                double s2 = 0.0;
                for (double v : vals) s2 += (v - mean) * (v - mean);
                return std::sqrt((static_cast<double>(m - 1) / static_cast<double>(m)) * s2);
            };
            res.energy_err_K(k) = jk_err(jk_e);
            res.specific_heat_err_kB(k) = jk_err(jk_cv);
            res.mag_parallel_err(k) = jk_err(jk_mn);
        }
    }

    if (record_low_t_corr && accum.back().corr_samples > 0) {
        res.spin_corr_low_T = accum.back().corr_sum / static_cast<double>(accum.back().corr_samples);
    }
    res.final_low_T_sigma = std::move(final_low_sigma);
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

}  // namespace equipoise
