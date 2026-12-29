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
    Eigen::MatrixXd sublattice_mag_per_spin;     // (n_temp, 4) mean <sigma>_mu per tetrahedral sublattice
    Eigen::VectorXd chi_spin_tensor_flat;        // n_temp * 9 row-major (n_temp, 3, 3) [1/K]
    Eigen::VectorXd chi_iso_per_K;               // (n_temp,) [1/K]
    Eigen::VectorXd chi_iso_err_per_K;           // (n_temp,) [1/K]
    Eigen::VectorXd chi_parallel_per_K;          // (n_temp,) [1/K]
    Eigen::VectorXd chi_parallel_err_per_K;      // (n_temp,) [1/K]
    std::vector<int8_t> low_t_corr_sigmas_flat;  // (n_low_t_corr_snaps * n_spins)
    int n_low_t_corr_snaps = 0;
    std::vector<std::vector<int8_t>> sampled_sigmas_flat_per_T;
    std::vector<int> n_sampled_snaps_per_T;
    std::vector<int8_t> final_sigmas_all_T_flat; // (n_temp * n_spins)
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
    if (n_meas < 1 || n_therm < 0) {
        throw std::invalid_argument("n_meas must be >= 1 and n_therm >= 0.");
    }
    const int total_sweeps = std::max(1, n_therm + n_meas);
    const int eff_chunk = std::max(1, chunk_sweeps);
    const int n_bins = 10;

    Eigen::VectorXd betas(n_t);
    for (int k = 0; k < n_t; ++k) {
        if (!(temperatures_K(k) > 0.0) || !std::isfinite(temperatures_K(k))) {
            throw std::invalid_argument("All temperatures_K must be finite and > 0.");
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
                    const double pi = (de <= 1.0e-10) ? 1.0 : std::exp(-std::min(700.0, beta * de));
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
                        // Compare as double: for p_acc < ~1e-19 the waiting time does not fit into int64_t.
                        const double wait_d = (denom < 0.0) ? std::floor(std::log(u_w) / denom) : 0.0;
                        wait_steps = (wait_d < static_cast<double>(trials_rem)) ? static_cast<int64_t>(std::max(0.0, wait_d)) : trials_rem;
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
                            const double pi = (de <= 1.0e-10) ? 1.0 : std::exp(-std::min(700.0, beta * de));
                            p_buf[static_cast<size_t>(i)] = pi;
                            sum_p += pi;
                        }
                    }
                }
            } else {
                for (int step = 0; step < n_spins; ++step) {
                    const int idx = rng.next_index(n_spins);
                    const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(idx)]) * st.local_field_K(idx);
                    // dE below 1e-10 K counts as zero (_DE_TIE_K in spin_ice.py): the rounding of an exact tie must not
                    // decide whether a random number is drawn.
                    if (de <= 1.0e-10 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de))) {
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

                    if (de_loop <= 1.0e-10 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de_loop))) {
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

// O(N)-memory translation-invariant kernel CMC engine supporting large pyrochlore supercells
// (L = 8..12+, N = 8,192..27,648+), C++20 snapshot sampling, 3x3 susceptibility tensor chi(T),
// 4-sublattice magnetizations, warm-start initial_sigmas, and O(N) compact correlation snapshots.
inline SpinIceCmcResultCpp run_spin_ice_cmc_kernel_cpp(
    int lx,
    int ly,
    int lz,
    const Eigen::VectorXd& kernel_q_dc_p_K,   // (16 * n_cells * 16): ((q * n_cells + dc) << 4) + p
    double e_const_K,
    const Eigen::VectorXd& h_zeeman_K,        // (N,)
    const Eigen::MatrixXd& easy_axes,         // (N, 3)
    const Eigen::Vector3d& field_hat,         // unit vector along B if has_field_dir
    bool has_field_dir,
    const std::vector<std::array<int, 4>>& tet_spins,
    const std::vector<std::array<int, 2>>& spin_tets,
    const Eigen::VectorXd& temperatures_K,    // (N_T,) sorted DESCENDING
    int n_therm,
    int n_meas,
    int chunk_sweeps,
    int loop_moves_per_sweep,
    bool enable_loop_updates,
    bool enable_bkl_low_t,
    bool use_stm_wavefront,
    bool record_low_t_corr,
    bool dense_low_t_corr,
    int max_corr_snapshots,
    int snapshot_stride,
    int max_snapshots_per_T,
    const std::vector<int8_t>& initial_sigmas_flat,
    uint64_t master_seed
) {
    const auto t_start = std::chrono::steady_clock::now();
    if (lx < 1 || ly < 1 || lz < 1) {
        throw std::invalid_argument("Supercell dimensions (lx, ly, lz) must be >= 1.");
    }
    const int n_cells = lx * ly * lz;
    const int n_spins = 16 * n_cells;
    const int n_tet = static_cast<int>(tet_spins.size());
    const int n_half_tet = n_tet / 2;
    const int n_t = static_cast<int>(temperatures_K.size());
    if (kernel_q_dc_p_K.size() != static_cast<Eigen::Index>(256LL * n_cells)) {
        throw std::invalid_argument("kernel_q_dc_p_K length must equal 256 * lx * ly * lz.");
    }
    if (h_zeeman_K.size() != n_spins || easy_axes.rows() != n_spins || easy_axes.cols() != 3) {
        throw std::invalid_argument("h_zeeman_K / easy_axes dimensions do not match 16 * lx * ly * lz.");
    }
    if (n_t <= 0) {
        throw std::invalid_argument("temperatures_K must be non-empty.");
    }
    if (n_meas < 1 || n_therm < 0) {
        throw std::invalid_argument("n_meas must be >= 1 and n_therm >= 0.");
    }
    if (!initial_sigmas_flat.empty() &&
        initial_sigmas_flat.size() != static_cast<size_t>(n_spins) &&
        initial_sigmas_flat.size() != static_cast<size_t>(n_t) * static_cast<size_t>(n_spins)) {
        throw std::invalid_argument("initial_sigmas_flat must have size 0, n_spins, or n_temp * n_spins.");
    }

    const int total_sweeps = std::max(1, n_therm + n_meas);
    const int eff_chunk = std::max(1, chunk_sweeps);
    const int n_bins = 10;
    const int corr_stride = (record_low_t_corr && !dense_low_t_corr && max_corr_snapshots > 0)
                                ? std::max(1, (n_meas + max_corr_snapshots - 1) / max_corr_snapshots)
                                : 0;

    Eigen::VectorXd betas(n_t);
    for (int k = 0; k < n_t; ++k) {
        if (!(temperatures_K(k) > 0.0) || !std::isfinite(temperatures_K(k))) {
            throw std::invalid_argument("All temperatures_K must be finite and > 0.");
        }
        betas(k) = 1.0 / temperatures_K(k);
    }

    // Precompute cell coordinates & 4 tetrahedral easy axes for O(1) hot-loop lookups
    std::vector<int> cell_ix(static_cast<size_t>(n_cells));
    std::vector<int> cell_iy(static_cast<size_t>(n_cells));
    std::vector<int> cell_iz(static_cast<size_t>(n_cells));
    {
        int c = 0;
        for (int ix = 0; ix < lx; ++ix) {
            for (int iy = 0; iy < ly; ++iy) {
                for (int iz = 0; iz < lz; ++iz) {
                    cell_ix[static_cast<size_t>(c)] = ix;
                    cell_iy[static_cast<size_t>(c)] = iy;
                    cell_iz[static_cast<size_t>(c)] = iz;
                    ++c;
                }
            }
        }
    }
    std::array<Eigen::Vector3d, 4> d_sub;
    for (int mu = 0; mu < 4; ++mu) {
        d_sub[static_cast<size_t>(mu)] = easy_axes.row(mu).transpose();
    }

    const double* k_data = kernel_q_dc_p_K.data();

    auto lookup_coupling = [&](int sa, int sb) noexcept -> double {
        const int ca = sa >> 4;
        const int pa = sa & 15;
        const int cb = sb >> 4;
        const int qb = sb & 15;
        int dx = cell_ix[static_cast<size_t>(ca)] - cell_ix[static_cast<size_t>(cb)];
        if (dx < 0) dx += lx;
        int dy = cell_iy[static_cast<size_t>(ca)] - cell_iy[static_cast<size_t>(cb)];
        if (dy < 0) dy += ly;
        int dz = cell_iz[static_cast<size_t>(ca)] - cell_iz[static_cast<size_t>(cb)];
        if (dz < 0) dz += lz;
        const int dc = (dx * ly + dy) * lz + dz;
        return k_data[((qb * n_cells + dc) << 4) + pa];
    };

    auto recompute_state = [&](SpinIceReplicaState& st) {
        st.local_field_K.setZero();
        for (int cb = 0; cb < n_cells; ++cb) {
            const int ixb = cell_ix[static_cast<size_t>(cb)];
            const int iyb = cell_iy[static_cast<size_t>(cb)];
            const int izb = cell_iz[static_cast<size_t>(cb)];
            for (int q = 0; q < 16; ++q) {
                const double s_val = static_cast<double>(st.sigma[static_cast<size_t>((cb << 4) | q)]);
                const double* k_base = k_data + (static_cast<size_t>(q * n_cells) << 4);
                int ca = 0;
                for (int ixa = 0; ixa < lx; ++ixa) {
                    int dx = ixa - ixb;
                    if (dx < 0) dx += lx;
                    for (int iya = 0; iya < ly; ++iya) {
                        int dy = iya - iyb;
                        if (dy < 0) dy += ly;
                        const int dxy = (dx * ly + dy) * lz;
                        for (int iza = 0; iza < lz; ++iza) {
                            int dz = iza - izb;
                            if (dz < 0) dz += lz;
                            const int dc = dxy + dz;
                            Eigen::Map<Eigen::Array<double, 16, 1>>(st.local_field_K.data() + (ca << 4)) +=
                                s_val * Eigen::Map<const Eigen::Array<double, 16, 1>>(k_base + (dc << 4));
                            ++ca;
                        }
                    }
                }
            }
        }
        double e_pair = 0.0;
        double e_zee = 0.0;
        for (int i = 0; i < n_spins; ++i) {
            const double s_i = static_cast<double>(st.sigma[static_cast<size_t>(i)]);
            e_pair += 0.5 * s_i * st.local_field_K(i);
            e_zee -= h_zeeman_K(i) * s_i;
            st.local_field_K(i) -= h_zeeman_K(i);
        }
        st.energy_K = e_pair + e_zee + e_const_K;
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
        if (initial_sigmas_flat.empty()) {
            SpinIceSplitMix64 init_rng(master_seed ^ 0xA5A5F0F012345678ULL, static_cast<uint64_t>(k), 0ULL);
            for (int i = 0; i < n_spins; ++i) {
                states[static_cast<size_t>(k)]->sigma[static_cast<size_t>(i)] = (init_rng.next_bit() == 0) ? 1 : -1;
            }
        } else if (initial_sigmas_flat.size() == static_cast<size_t>(n_spins)) {
            std::copy(initial_sigmas_flat.begin(), initial_sigmas_flat.end(),
                      states[static_cast<size_t>(k)]->sigma.begin());
        } else {
            const size_t off = static_cast<size_t>(k) * static_cast<size_t>(n_spins);
            std::copy(initial_sigmas_flat.begin() + static_cast<ptrdiff_t>(off),
                      initial_sigmas_flat.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(n_spins)),
                      states[static_cast<size_t>(k)]->sigma.begin());
        }
        recompute_state(*states[static_cast<size_t>(k)]);
    }

    struct SlotAccumK {
        Eigen::VectorXd bin_cnt;
        Eigen::VectorXd bin_e1;
        Eigen::VectorXd bin_e2;
        Eigen::VectorXd bin_ice;
        Eigen::VectorXd bin_m1;
        Eigen::VectorXd bin_m2;
        Eigen::MatrixXd bin_mag;             // (n_bins, 3)
        std::array<Eigen::Matrix3d, 10> bin_mag_outer;
        Eigen::MatrixXd bin_sublat;          // (n_bins, 4)
        int64_t single_flips = 0;
        int64_t bkl_jumps = 0;
        int64_t loop_attempts = 0;
        int64_t loop_accepts = 0;
        int64_t corr_samples = 0;
        Eigen::MatrixXd corr_sum;
        std::vector<int8_t> corr_sigmas_flat;
        int n_corr_snaps = 0;
        std::vector<int8_t> sampled_sigmas_flat;
        int n_sampled_snaps = 0;

        SlotAccumK(int nb, int ns, bool keep_dense_corr)
            : bin_cnt(Eigen::VectorXd::Zero(nb)),
              bin_e1(Eigen::VectorXd::Zero(nb)),
              bin_e2(Eigen::VectorXd::Zero(nb)),
              bin_ice(Eigen::VectorXd::Zero(nb)),
              bin_m1(Eigen::VectorXd::Zero(nb)),
              bin_m2(Eigen::VectorXd::Zero(nb)),
              bin_mag(Eigen::MatrixXd::Zero(nb, 3)),
              bin_sublat(Eigen::MatrixXd::Zero(nb, 4)),
              corr_sum(keep_dense_corr ? Eigen::MatrixXd::Zero(ns, ns) : Eigen::MatrixXd()) {
            for (auto& m : bin_mag_outer) {
                m.setZero();
            }
        }
    };

    std::vector<SlotAccumK> accum;
    accum.reserve(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        accum.emplace_back(n_bins, n_spins, record_low_t_corr && dense_low_t_corr && (k == n_t - 1));
    }

    auto flip_single_spin = [&](SpinIceReplicaState& st, int idx) noexcept {
        const int8_t old_s = st.sigma[static_cast<size_t>(idx)];
        const double d_e = -2.0 * static_cast<double>(old_s) * st.local_field_K(idx);
        st.sigma[static_cast<size_t>(idx)] = static_cast<int8_t>(-old_s);
        st.energy_K += d_e;
        st.dummy_spec(0) = st.energy_K;

        const int cb = idx >> 4;
        const int q = idx & 15;
        const int ixb = cell_ix[static_cast<size_t>(cb)];
        const int iyb = cell_iy[static_cast<size_t>(cb)];
        const int izb = cell_iz[static_cast<size_t>(cb)];
        const double scale = 2.0 * static_cast<double>(old_s);
        const double* k_base = k_data + (static_cast<size_t>(q * n_cells) << 4);
        double* fld_ptr = st.local_field_K.data();

        int ca = 0;
        for (int ixa = 0; ixa < lx; ++ixa) {
            int dx = ixa - ixb;
            if (dx < 0) dx += lx;
            for (int iya = 0; iya < ly; ++iya) {
                int dy = iya - iyb;
                if (dy < 0) dy += ly;
                const int dxy = (dx * ly + dy) * lz;
                for (int iza = 0; iza < lz; ++iza) {
                    int dz = iza - izb;
                    if (dz < 0) dz += lz;
                    const int dc = dxy + dz;
                    Eigen::Map<Eigen::Array<double, 16, 1>>(fld_ptr + (ca << 4)) -=
                        scale * Eigen::Map<const Eigen::Array<double, 16, 1>>(k_base + (dc << 4));
                    ++ca;
                }
            }
        }

        const int ds = -2 * static_cast<int>(old_s);
        st.tet_sum[static_cast<size_t>(spin_tets[static_cast<size_t>(idx)][0])] += ds;
        st.tet_sum[static_cast<size_t>(spin_tets[static_cast<size_t>(idx)][1])] += ds;
    };

    auto run_slot_chunk = [&](int k_idx, SpinIceReplicaState& st, int sw_base, int sw_end,
                              std::vector<double>& p_buf, std::vector<int>& pos_in_path,
                              std::vector<int>& path_tets, std::vector<int>& path_spins) {
        const double beta = betas(k_idx);
        auto& acc = accum[static_cast<size_t>(k_idx)];

        for (int sw = sw_base; sw < sw_end; ++sw) {
            SpinIceSplitMix64 rng(master_seed, static_cast<uint64_t>(k_idx), static_cast<uint64_t>(sw));

            // 1. Single-spin random-scan / exact discrete-geometric BKL sweep
            bool use_bkl_now = false;
            double sum_p = 0.0;
            if (enable_bkl_low_t) {
                for (int i = 0; i < n_spins; ++i) {
                    const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(i)]) * st.local_field_K(i);
                    const double pi = (de <= 1.0e-10) ? 1.0 : std::exp(-std::min(700.0, beta * de));
                    p_buf[static_cast<size_t>(i)] = pi;
                    sum_p += pi;
                }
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
                        // Compare as double: for p_acc < ~1e-19 the waiting time does not fit into int64_t.
                        const double wait_d = (denom < 0.0) ? std::floor(std::log(u_w) / denom) : 0.0;
                        wait_steps = (wait_d < static_cast<double>(trials_rem)) ? static_cast<int64_t>(std::max(0.0, wait_d)) : trials_rem;
                    }
                    if (wait_steps >= static_cast<int64_t>(trials_rem)) {
                        acc.bkl_jumps += trials_rem;
                        break;
                    }
                    acc.bkl_jumps += wait_steps;
                    trials_rem -= static_cast<int>(wait_steps + 1);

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
                            const double pi = (de <= 1.0e-10) ? 1.0 : std::exp(-std::min(700.0, beta * de));
                            p_buf[static_cast<size_t>(i)] = pi;
                            sum_p += pi;
                        }
                    }
                }
            } else {
                for (int step = 0; step < n_spins; ++step) {
                    const int idx = rng.next_index(n_spins);
                    const double de = -2.0 * static_cast<double>(st.sigma[static_cast<size_t>(idx)]) * st.local_field_K(idx);
                    // dE below 1e-10 K counts as zero (_DE_TIE_K in spin_ice.py): the rounding of an exact tie must not
                    // decide whether a random number is drawn.
                    if (de <= 1.0e-10 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de))) {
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
                            de_loop += 4.0 * lookup_coupling(sa, sb) * s_a_val * static_cast<double>(st.sigma[static_cast<size_t>(sb)]);
                        }
                    }

                    if (de_loop <= 1.0e-10 || rng.next_uniform_open() < std::exp(-std::min(700.0, beta * de_loop))) {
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

                int64_t sum_mu[4] = {0, 0, 0, 0};
                const int8_t* sig_ptr = st.sigma.data();
                for (int i = 0; i < n_spins; i += 4) {
                    sum_mu[0] += sig_ptr[i];
                    sum_mu[1] += sig_ptr[i + 1];
                    sum_mu[2] += sig_ptr[i + 2];
                    sum_mu[3] += sig_ptr[i + 3];
                }
                const double inv_ns = 1.0 / static_cast<double>(n_spins);
                const Eigen::Vector3d m_vec =
                    (static_cast<double>(sum_mu[0]) * d_sub[0] +
                     static_cast<double>(sum_mu[1]) * d_sub[1] +
                     static_cast<double>(sum_mu[2]) * d_sub[2] +
                     static_cast<double>(sum_mu[3]) * d_sub[3]) * inv_ns;
                acc.bin_mag.row(b_id) += m_vec.transpose();
                acc.bin_mag_outer[static_cast<size_t>(b_id)].noalias() += m_vec * m_vec.transpose();
                const double inv_sub = 4.0 * inv_ns;
                for (int mu = 0; mu < 4; ++mu) {
                    acc.bin_sublat(b_id, mu) += static_cast<double>(sum_mu[mu]) * inv_sub;
                }

                if (record_low_t_corr && k_idx == n_t - 1) {
                    if (dense_low_t_corr) {
                        Eigen::VectorXd sv(n_spins);
                        for (int i = 0; i < n_spins; ++i) sv(i) = static_cast<double>(sig_ptr[i]);
                        acc.corr_sum.noalias() += sv * sv.transpose();
                        acc.corr_samples += 1;
                    } else if (corr_stride > 0 && (m_idx % corr_stride == 0) && acc.n_corr_snaps < max_corr_snapshots) {
                        acc.corr_sigmas_flat.insert(acc.corr_sigmas_flat.end(), st.sigma.begin(), st.sigma.end());
                        acc.n_corr_snaps += 1;
                    }
                }

                if (snapshot_stride > 0 && max_snapshots_per_T > 0 &&
                    (m_idx % snapshot_stride == 0) &&
                    acc.n_sampled_snaps < max_snapshots_per_T) {
                    acc.sampled_sigmas_flat.insert(acc.sampled_sigmas_flat.end(), st.sigma.begin(), st.sigma.end());
                    acc.n_sampled_snaps += 1;
                }
            }
        }
    };

    Eigen::VectorXd swap_acc = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    Eigen::VectorXd swap_att = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    int64_t stm_commits = 0;
    const int num_epochs = (total_sweeps + eff_chunk - 1) / eff_chunk;

    std::vector<int8_t> final_low_sigma;
    std::vector<int8_t> final_all_sigmas(static_cast<size_t>(n_t) * static_cast<size_t>(n_spins), 1);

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
            Shot shot_k(*rep_nodes[static_cast<size_t>(k)]);
            const auto* st_k = static_cast<const SpinIceReplicaState*>(shot_k[*rep_nodes[static_cast<size_t>(k)]].state_handle.get());
            std::copy(st_k->sigma.begin(), st_k->sigma.end(),
                      final_all_sigmas.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(k) * static_cast<size_t>(n_spins)));
            if (k == n_t - 1) {
                final_low_sigma = st_k->sigma;
            }
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            stm_commits += static_cast<int64_t>(bond_nodes[static_cast<size_t>(b)]->numTransactionsCommitted());
            Shot shot(*rep_nodes[static_cast<size_t>(b)]);
            const auto& pl = shot[*rep_nodes[static_cast<size_t>(b)]];
            swap_att(b) = static_cast<double>(pl.swap_attempts);
            swap_acc(b) = static_cast<double>(pl.swap_accepts);
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            bond_nodes[static_cast<size_t>(b)]->releaseAll();
        }
        if (run_h) {
            run_h->check_or_throw_stopped();
        }
    } else {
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
        for (int k = 0; k < n_t; ++k) {
            std::copy(states[static_cast<size_t>(k)]->sigma.begin(),
                      states[static_cast<size_t>(k)]->sigma.end(),
                      final_all_sigmas.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(k) * static_cast<size_t>(n_spins)));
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
    res.sublattice_mag_per_spin = Eigen::MatrixXd::Zero(n_t, 4);
    res.chi_spin_tensor_flat = Eigen::VectorXd::Zero(9 * n_t);
    res.chi_iso_per_K = Eigen::VectorXd::Zero(n_t);
    res.chi_iso_err_per_K = Eigen::VectorXd::Zero(n_t);
    res.chi_parallel_per_K = Eigen::VectorXd::Zero(n_t);
    res.chi_parallel_err_per_K = Eigen::VectorXd::Zero(n_t);
    res.sampled_sigmas_flat_per_T.resize(static_cast<size_t>(n_t));
    res.n_sampled_snaps_per_T.assign(static_cast<size_t>(n_t), 0);

    for (int b = 0; b + 1 < n_t; ++b) {
        res.swap_accept_rate(b) = (swap_att(b) > 0.0) ? (swap_acc(b) / swap_att(b)) : 0.0;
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

    for (int k = 0; k < n_t; ++k) {
        auto& acc = accum[static_cast<size_t>(k)];
        res.total_single_flips += acc.single_flips;
        res.total_bkl_jumps += acc.bkl_jumps;
        res.total_loop_attempts += acc.loop_attempts;
        res.total_loop_accepts += acc.loop_accepts;
        res.sampled_sigmas_flat_per_T[static_cast<size_t>(k)] = std::move(acc.sampled_sigmas_flat);
        res.n_sampled_snaps_per_T[static_cast<size_t>(k)] = acc.n_sampled_snaps;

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

        const Eigen::Vector3d m_sum = acc.bin_mag.colwise().sum().transpose();
        const Eigen::Vector3d m_mean = m_sum / tot_n;
        res.magnetization_vec_per_spin.row(k) = m_mean.transpose();
        res.sublattice_mag_per_spin.row(k) = acc.bin_sublat.colwise().sum() / tot_n;

        Eigen::Matrix3d m2_sum = Eigen::Matrix3d::Zero();
        for (int b = 0; b < n_bins; ++b) {
            m2_sum += acc.bin_mag_outer[static_cast<size_t>(b)];
        }
        const Eigen::Matrix3d chi_mat =
            (beta * static_cast<double>(n_spins)) * ((m2_sum / tot_n) - m_mean * m_mean.transpose());
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                res.chi_spin_tensor_flat(9 * k + 3 * r + c) = chi_mat(r, c);
            }
        }
        const double chi_iso = std::max(0.0, chi_mat.trace() / 3.0);
        const double chi_par = has_field_dir ? std::max(0.0, field_hat.dot(chi_mat * field_hat)) : chi_iso;
        res.chi_iso_per_K(k) = chi_iso;
        res.chi_parallel_per_K(k) = chi_par;

        int valid_bins = 0;
        for (int b = 0; b < n_bins; ++b) {
            if (acc.bin_cnt(b) > 0.0) ++valid_bins;
        }
        if (valid_bins >= 2) {
            std::vector<double> jk_e, jk_cv, jk_mn, jk_chi_iso, jk_chi_par;
            jk_e.reserve(static_cast<size_t>(valid_bins));
            jk_cv.reserve(static_cast<size_t>(valid_bins));
            jk_mn.reserve(static_cast<size_t>(valid_bins));
            jk_chi_iso.reserve(static_cast<size_t>(valid_bins));
            jk_chi_par.reserve(static_cast<size_t>(valid_bins));
            for (int b = 0; b < n_bins; ++b) {
                if (acc.bin_cnt(b) <= 0.0) continue;
                const double n_rem = tot_n - acc.bin_cnt(b);
                if (n_rem <= 0.0) continue;
                const double e1_j = (acc.bin_e1.sum() - acc.bin_e1(b)) / n_rem;
                const double e2_j = (acc.bin_e2.sum() - acc.bin_e2(b)) / n_rem;
                const Eigen::Vector3d m_j = (m_sum - acc.bin_mag.row(b).transpose()) / n_rem;
                const Eigen::Matrix3d m2_j = (m2_sum - acc.bin_mag_outer[static_cast<size_t>(b)]) / n_rem;
                const Eigen::Matrix3d chi_j =
                    (beta * static_cast<double>(n_spins)) * (m2_j - m_j * m_j.transpose());
                const double ciso_j = std::max(0.0, chi_j.trace() / 3.0);
                const double cpar_j = has_field_dir ? std::max(0.0, field_hat.dot(chi_j * field_hat)) : ciso_j;
                jk_e.push_back(e1_j * inv_ns);
                jk_cv.push_back(std::max(0.0, beta * beta * (e2_j - e1_j * e1_j) * inv_ns));
                jk_mn.push_back(has_field_dir ? m_j.dot(field_hat) : m_j.norm());
                jk_chi_iso.push_back(ciso_j);
                jk_chi_par.push_back(cpar_j);
            }
            res.energy_err_K(k) = jk_err(jk_e);
            res.specific_heat_err_kB(k) = jk_err(jk_cv);
            res.mag_parallel_err(k) = jk_err(jk_mn);
            res.chi_iso_err_per_K(k) = jk_err(jk_chi_iso);
            res.chi_parallel_err_per_K(k) = jk_err(jk_chi_par);
        }
    }

    if (record_low_t_corr) {
        if (dense_low_t_corr && accum.back().corr_samples > 0) {
            res.spin_corr_low_T = accum.back().corr_sum / static_cast<double>(accum.back().corr_samples);
        } else if (!dense_low_t_corr && accum.back().n_corr_snaps > 0) {
            res.low_t_corr_sigmas_flat = std::move(accum.back().corr_sigmas_flat);
            res.n_low_t_corr_snaps = accum.back().n_corr_snaps;
        }
    }
    res.final_low_T_sigma = std::move(final_low_sigma);
    res.final_sigmas_all_T_flat = std::move(final_all_sigmas);
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

}  // namespace equipoise
