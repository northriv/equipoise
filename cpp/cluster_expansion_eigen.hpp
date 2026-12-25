// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

// ============================================================================
// C++20 + Eigen + kamestm / kamepoolalloc Configurational Swap & Semi-Grand
// Parallel-Tempering Monte Carlo (`cluster_expansion.py` <-> `cluster_expansion_eigen.hpp`)
//
// Accelerates compiled multi-sublattice 1-, 2-, and 3-body Cluster Expansion
// Hamiltonians via:
//   1. Zero-allocation CSR O(z) local delta-E evaluation for both canonical
//      Kawasaki swaps (intra- and inter-sublattice) and semi-grand single-site
//      Metropolis flips, with periodic exact total-energy refresh to eliminate
//      floating-point drift at arbitrary energy offsets.
//   2. Barrier-free 1D causal-wavefront `kamestm` (`QmcLadderStmNode`) Parallel
//      Tempering with deterministic per-(temperature_slot, sweep) SplitMix64
//      PRNG streams and `deterministic_swap_uniform(master_seed, epoch, bond)`,
//      guaranteeing exact detailed balance (TV = 0) and strict bitwise
//      thread-count invariance (`max |dE| == 0.0` across 1..N worker threads).
//   3. Cancellation-safe shifted variance for heat capacity C_V / k_B,
//      block-jackknife uncertainties for energy and sublattice occupancies,
//      and self-consistent windowed Madras-Sokal integrated autocorrelation time.
// ============================================================================

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

namespace ce_mc_detail {

constexpr double kKbEvPerK = 8.617333262e-5;

// Deterministic per-(temperature_slot, sweep) SplitMix64 stream ensuring strict
// schedule- & thread-count invariance across asynchronous wavefront PT workers.
struct ConfigSplitMix64 {
    uint64_t state;

    ConfigSplitMix64(uint64_t master_seed, int temp_slot, int sweep_idx) noexcept {
        uint64_t z = master_seed ^ 0xA0761D6478BD642FULL;
        z ^= static_cast<uint64_t>(temp_slot + 1) * 0x9E3779B97F4A7C15ULL;
        z ^= static_cast<uint64_t>(static_cast<int64_t>(sweep_idx) + 31LL) * 0xBF58476D1CE4E5B9ULL;
        state = z;
        (void)next_u64();
    }

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    int randint(int bound) noexcept {
        if (bound <= 1) return 0;
        const uint64_t r = next_u64();
#if defined(__SIZEOF_INT128__)
        return static_cast<int>((static_cast<unsigned __int128>(r) * static_cast<uint64_t>(bound)) >> 64);
#else
        return static_cast<int>(r % static_cast<uint64_t>(bound));
#endif
    }
};

inline double ce_madras_sokal_tau_int(const double* series, int n) {
    if (n < 8) return 0.5;
    const double ref0 = series[0];
    double mean_s = 0.0;
    for (int i = 0; i < n; ++i) mean_s += (series[i] - ref0);
    mean_s /= static_cast<double>(n);

    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (series[i] - ref0) - mean_s;
        var += d * d;
    }
    var /= static_cast<double>(n);
    if (var <= 1.0e-30) return 0.5;

    const int max_lag = std::min(n / 2, 256);
    double tau = 0.5;
    for (int lag = 1; lag <= max_lag; ++lag) {
        double cov = 0.0;
        const int lim = n - lag;
        for (int i = 0; i < lim; ++i) {
            cov += ((series[i] - ref0) - mean_s) * ((series[i + lag] - ref0) - mean_s);
        }
        const double rho = (cov / static_cast<double>(lim)) / var;
        if (rho <= 0.0) break;
        tau += rho;
        if (static_cast<double>(lag) >= 6.0 * tau) break;
    }
    return std::max(0.5, tau);
}

struct ConfigReplicaState : public QmcStmStateBase {
    std::vector<int32_t> occ;
    std::vector<std::vector<int32_t>> buckets;
    double energy_eV = 0.0;
    Eigen::VectorXd empty_spec;

    ConfigReplicaState(
        const int32_t* occ_init_ptr,
        int n_sc,
        const int32_t* bkt_offsets_ptr,
        const int32_t* bkt_sites_ptr,
        int n_buckets,
        double e_init)
        : occ(occ_init_ptr, occ_init_ptr + n_sc), energy_eV(e_init) {
        buckets.resize(static_cast<size_t>(n_buckets));
        for (int b = 0; b < n_buckets; ++b) {
            const int lo = bkt_offsets_ptr[b];
            const int hi = bkt_offsets_ptr[b + 1];
            buckets[static_cast<size_t>(b)].assign(bkt_sites_ptr + lo, bkt_sites_ptr + hi);
        }
    }

    const Eigen::VectorXd& spectrum() const noexcept override { return empty_spec; }
    int gs_hamming_distance() const noexcept override { return 0; }
};

}  // namespace ce_mc_detail

struct ConfigurationalMcCppResult {
    Eigen::VectorXd mean_energy_eV_per_prim;
    Eigen::VectorXd energy_sem_eV_per_prim;
    Eigen::VectorXd heat_capacity_kB_per_prim;
    Eigen::VectorXd acceptance_rate;
    Eigen::VectorXd replica_swap_acceptance_rate;
    Eigen::VectorXd energy_tau_int_sweeps;
    std::vector<double> sublattice_occ_mean_flat;  // (n_t, n_sl, m_max)
    std::vector<double> sublattice_occ_sem_flat;   // (n_t, n_sl, m_max)
    std::vector<int32_t> final_occs_flat;          // (n_t, n_sc)
    std::vector<uint8_t> sampled_occs_flat;        // (n_t, n_snaps, n_sc)
    int n_snaps = 0;
    std::vector<int32_t> lowest_occ;               // (n_sc)
    double lowest_energy_eV = 0.0;
    double max_energy_drift_eV = 0.0;
    int64_t stm_commits = 0;
    double elapsed_s = 0.0;
};

inline ConfigurationalMcCppResult run_configurational_mc_cpp(
    int n_sc,
    int n_cells,
    int m_max,
    double const_energy_eV,
    const Eigen::VectorXd& singlet_table_flat,
    const Eigen::VectorXi& pair_sites_flat,
    const Eigen::VectorXd& pair_tables_flat,
    const Eigen::VectorXi& s2p_offsets,
    const Eigen::VectorXi& s2p_pid,
    const Eigen::VectorXi& s2p_partner,
    const Eigen::VectorXi& s2p_side,
    const Eigen::VectorXi& tri_sites_flat,
    const Eigen::VectorXd& tri_tables_flat,
    const Eigen::VectorXi& s2t_offsets,
    const Eigen::VectorXi& s2t_tid,
    const Eigen::VectorXi& s2t_pos,
    const Eigen::VectorXi& s2t_other1,
    const Eigen::VectorXi& s2t_other2,
    const Eigen::VectorXi& active_sites,
    const Eigen::VectorXi& site_num_species,
    const Eigen::VectorXi& site_sublattice_id,
    int n_sublattices,
    const Eigen::VectorXi& sl_site_counts,
    const Eigen::VectorXi& occ_init,
    bool is_canonical,
    int n_elems,
    const Eigen::VectorXi& site_elem_to_code_flat,
    const Eigen::VectorXi& chan_bkt_a,
    const Eigen::VectorXi& chan_bkt_b,
    const Eigen::VectorXi& chan_elem_a,
    const Eigen::VectorXi& chan_elem_b,
    const Eigen::VectorXi& bkt_offsets,
    const Eigen::VectorXi& bkt_sites,
    const Eigen::VectorXd& temperatures_K,
    int n_equilibration_sweeps,
    int n_production_sweeps,
    int sample_interval_sweeps,
    int swap_interval_sweeps,
    bool enable_parallel_tempering,
    int n_jackknife_blocks,
    uint64_t master_seed,
    bool use_stm_wavefront,
    int n_threads) {
    using ce_mc_detail::ConfigReplicaState;
    using ce_mc_detail::ConfigSplitMix64;
    using ce_mc_detail::kKbEvPerK;

    const auto t_start = std::chrono::steady_clock::now();
    const int n_t = static_cast<int>(temperatures_K.size());
    if (n_t < 1 || n_sc < 1 || n_cells < 1 || m_max < 1) {
        throw std::invalid_argument("Invalid supercell or temperature grid dimensions in run_configurational_mc_cpp.");
    }
    const int n_act = static_cast<int>(active_sites.size());
    const int n_pairs = static_cast<int>(pair_sites_flat.size()) / 2;
    const int n_tri = static_cast<int>(tri_sites_flat.size()) / 3;
    const int n_channels = static_cast<int>(chan_bkt_a.size());
    const int n_buckets = std::max(0, static_cast<int>(bkt_offsets.size()) - 1);
    const int n_eq = std::max(0, n_equilibration_sweeps);
    const int n_prod = std::max(1, n_production_sweeps);
    const int total_sweeps = n_eq + n_prod;
    const int samp_int = std::max(1, sample_interval_sweeps);
    const int n_samples = (n_prod + samp_int - 1) / samp_int;
    const int eff_chunk = (enable_parallel_tempering && n_t > 1)
                              ? std::max(1, std::min(swap_interval_sweeps, total_sweeps))
                              : total_sweeps;
    const int steps_per_sweep = std::max(1, n_act);
    const double inv_cells = 1.0 / static_cast<double>(n_cells);
    const int m2 = m_max * m_max;
    const int m3 = m2 * m_max;

    Eigen::VectorXd betas(n_t);
    for (int k = 0; k < n_t; ++k) {
        if (temperatures_K(k) <= 0.0 || !std::isfinite(temperatures_K(k))) {
            throw std::invalid_argument("temperatures_K must be strictly positive finite values.");
        }
        betas(k) = 1.0 / (kKbEvPerK * temperatures_K(k));
    }

    const double* sing_ptr = singlet_table_flat.data();
    const int32_t* ps_ptr = pair_sites_flat.data();
    const double* pt_ptr = pair_tables_flat.data();
    const int32_t* s2p_off_ptr = s2p_offsets.data();
    const int32_t* s2p_pid_ptr = s2p_pid.data();
    const int32_t* s2p_nbr_ptr = s2p_partner.data();
    const int32_t* s2p_side_ptr = s2p_side.data();

    const int32_t* ts_ptr = tri_sites_flat.data();
    const double* tt_ptr = tri_tables_flat.data();
    const int32_t* s2t_off_ptr = s2t_offsets.data();
    const int32_t* s2t_tid_ptr = s2t_tid.data();
    const int32_t* s2t_pos_ptr = s2t_pos.data();
    const int32_t* s2t_o1_ptr = s2t_other1.data();
    const int32_t* s2t_o2_ptr = s2t_other2.data();

    const int32_t* act_ptr = active_sites.data();
    const int32_t* nsp_ptr = site_num_species.data();
    const int32_t* sl_id_ptr = site_sublattice_id.data();
    const int32_t* sl_cnt_ptr = sl_site_counts.data();
    const int32_t* e2c_ptr = site_elem_to_code_flat.data();
    const int32_t* ch_ba_ptr = chan_bkt_a.data();
    const int32_t* ch_bb_ptr = chan_bkt_b.data();
    const int32_t* ch_ea_ptr = chan_elem_a.data();
    const int32_t* ch_eb_ptr = chan_elem_b.data();

    auto evaluate_total_energy = [&](const std::vector<int32_t>& occ) noexcept -> double {
        double e = const_energy_eV;
        for (int i = 0; i < n_sc; ++i) {
            e += sing_ptr[static_cast<size_t>(i) * static_cast<size_t>(m_max) + static_cast<size_t>(occ[static_cast<size_t>(i)])];
        }
        for (int p = 0; p < n_pairs; ++p) {
            const int s0 = ps_ptr[2 * p];
            const int s1 = ps_ptr[2 * p + 1];
            const int c0 = occ[static_cast<size_t>(s0)];
            const int c1 = occ[static_cast<size_t>(s1)];
            e += pt_ptr[static_cast<size_t>(p) * static_cast<size_t>(m2) + static_cast<size_t>(c0 * m_max + c1)];
        }
        for (int t = 0; t < n_tri; ++t) {
            const int s0 = ts_ptr[3 * t];
            const int s1 = ts_ptr[3 * t + 1];
            const int s2 = ts_ptr[3 * t + 2];
            const int c0 = occ[static_cast<size_t>(s0)];
            const int c1 = occ[static_cast<size_t>(s1)];
            const int c2 = occ[static_cast<size_t>(s2)];
            e += tt_ptr[static_cast<size_t>(t) * static_cast<size_t>(m3) + static_cast<size_t>(c0 * m2 + c1 * m_max + c2)];
        }
        return e;
    };

    auto delta_energy_single_flip = [&](const std::vector<int32_t>& occ, int site_i, int new_code) noexcept -> double {
        const int old_code = occ[static_cast<size_t>(site_i)];
        if (old_code == new_code) return 0.0;
        const size_t s_base = static_cast<size_t>(site_i) * static_cast<size_t>(m_max);
        double de = sing_ptr[s_base + static_cast<size_t>(new_code)] - sing_ptr[s_base + static_cast<size_t>(old_code)];

        const int p_lo = s2p_off_ptr[site_i];
        const int p_hi = s2p_off_ptr[site_i + 1];
        for (int idx = p_lo; idx < p_hi; ++idx) {
            const size_t p_base = static_cast<size_t>(s2p_pid_ptr[idx]) * static_cast<size_t>(m2);
            const int cj = occ[static_cast<size_t>(s2p_nbr_ptr[idx])];
            if (s2p_side_ptr[idx] == 0) {
                de += pt_ptr[p_base + static_cast<size_t>(new_code * m_max + cj)]
                    - pt_ptr[p_base + static_cast<size_t>(old_code * m_max + cj)];
            } else {
                de += pt_ptr[p_base + static_cast<size_t>(cj * m_max + new_code)]
                    - pt_ptr[p_base + static_cast<size_t>(cj * m_max + old_code)];
            }
        }

        if (n_tri > 0) {
            const int t_lo = s2t_off_ptr[site_i];
            const int t_hi = s2t_off_ptr[site_i + 1];
            for (int idx = t_lo; idx < t_hi; ++idx) {
                const size_t t_base = static_cast<size_t>(s2t_tid_ptr[idx]) * static_cast<size_t>(m3);
                const int pos = s2t_pos_ptr[idx];
                const int c1 = occ[static_cast<size_t>(s2t_o1_ptr[idx])];
                const int c2 = occ[static_cast<size_t>(s2t_o2_ptr[idx])];
                if (pos == 0) {
                    de += tt_ptr[t_base + static_cast<size_t>(new_code * m2 + c1 * m_max + c2)]
                        - tt_ptr[t_base + static_cast<size_t>(old_code * m2 + c1 * m_max + c2)];
                } else if (pos == 1) {
                    de += tt_ptr[t_base + static_cast<size_t>(c1 * m2 + new_code * m_max + c2)]
                        - tt_ptr[t_base + static_cast<size_t>(c1 * m2 + old_code * m_max + c2)];
                } else {
                    de += tt_ptr[t_base + static_cast<size_t>(c1 * m2 + c2 * m_max + new_code)]
                        - tt_ptr[t_base + static_cast<size_t>(c1 * m2 + c2 * m_max + old_code)];
                }
            }
        }
        return de;
    };

    auto delta_energy_swap = [&](std::vector<int32_t>& occ, int si, int new_ci, int sj, int new_cj) noexcept -> double {
        const int old_i = occ[static_cast<size_t>(si)];
        const double de1 = delta_energy_single_flip(occ, si, new_ci);
        occ[static_cast<size_t>(si)] = new_ci;
        const double de2 = delta_energy_single_flip(occ, sj, new_cj);
        occ[static_cast<size_t>(si)] = old_i;
        return de1 + de2;
    };

    // Initial replica states (pooled via kamepoolalloc)
    std::vector<int32_t> occ0_vec(occ_init.data(), occ_init.data() + n_sc);
    const double e0_init = evaluate_total_energy(occ0_vec);

    std::vector<local_shared_ptr<ConfigReplicaState>> states(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        states[static_cast<size_t>(k)].reset(
            new ConfigReplicaState(occ_init.data(), n_sc, bkt_offsets.data(), bkt_sites.data(), n_buckets, e0_init)
        );
    }

    // Per-temperature-slot measurement buffers (zero inter-thread sharing!)
    const int max_sro_snaps = 1024;
    const int snap_stride = std::max(1, (n_samples + max_sro_snaps - 1) / max_sro_snaps);
    const int n_snaps = (n_samples > 0) ? ((n_samples + snap_stride - 1) / snap_stride) : 0;
    struct SlotMeas {
        Eigen::VectorXd e_samples;
        std::vector<double> occ_samples_flat;  // (n_samples, n_sublattices, m_max)
        std::vector<uint8_t> snap_occs_flat;   // (n_snaps, n_sc)
        int64_t acc_moves = 0;
        int64_t tot_moves = 0;
        double best_e = std::numeric_limits<double>::infinity();
        std::vector<int32_t> best_occ;
        double max_drift = 0.0;
    };
    const size_t sl_stride = static_cast<size_t>(std::max(1, n_sublattices)) * static_cast<size_t>(m_max);
    std::vector<SlotMeas> slot_meas(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        slot_meas[static_cast<size_t>(k)].e_samples = Eigen::VectorXd::Zero(n_samples);
        slot_meas[static_cast<size_t>(k)].occ_samples_flat.assign(static_cast<size_t>(n_samples) * sl_stride, 0.0);
        slot_meas[static_cast<size_t>(k)].snap_occs_flat.assign(static_cast<size_t>(n_snaps) * static_cast<size_t>(n_sc), 0U);
        slot_meas[static_cast<size_t>(k)].best_e = e0_init;
        slot_meas[static_cast<size_t>(k)].best_occ = occ0_vec;
    }

    auto run_slot_chunk = [&](int k_idx, ConfigReplicaState& st, int sw_begin, int sw_end) {
        const double beta_r = betas(k_idx);
        auto& meas = slot_meas[static_cast<size_t>(k_idx)];

        for (int sw = sw_begin; sw < sw_end; ++sw) {
            const bool recording = (sw >= n_eq);
            ConfigSplitMix64 rng(master_seed, k_idx, sw);

            if (is_canonical) {
                if (n_channels > 0) {
                    for (int step = 0; step < steps_per_sweep; ++step) {
                        if (recording) meas.tot_moves += 1;
                        const int ch = rng.randint(n_channels);
                        auto& list_a = st.buckets[static_cast<size_t>(ch_ba_ptr[ch])];
                        auto& list_b = st.buckets[static_cast<size_t>(ch_bb_ptr[ch])];
                        const int pos_a = rng.randint(static_cast<int>(list_a.size()));
                        const int pos_b = rng.randint(static_cast<int>(list_b.size()));
                        const int si = list_a[static_cast<size_t>(pos_a)];
                        const int sj = list_b[static_cast<size_t>(pos_b)];
                        const int code_b_on_i = e2c_ptr[si * n_elems + ch_eb_ptr[ch]];
                        const int code_a_on_j = e2c_ptr[sj * n_elems + ch_ea_ptr[ch]];
                        if (code_b_on_i < 0 || code_a_on_j < 0) continue;

                        const double de = delta_energy_swap(st.occ, si, code_b_on_i, sj, code_a_on_j);
                        if (de <= 0.0 || rng.uniform01() < std::exp(-std::min(700.0, beta_r * de))) {
                            st.occ[static_cast<size_t>(si)] = code_b_on_i;
                            st.occ[static_cast<size_t>(sj)] = code_a_on_j;
                            st.energy_eV += de;
                            list_a[static_cast<size_t>(pos_a)] = sj;
                            list_b[static_cast<size_t>(pos_b)] = si;
                            if (recording) meas.acc_moves += 1;
                            if (st.energy_eV < meas.best_e) {
                                meas.best_e = st.energy_eV;
                                meas.best_occ = st.occ;
                            }
                        }
                    }
                }
            } else {
                for (int step = 0; step < steps_per_sweep; ++step) {
                    if (recording) meas.tot_moves += 1;
                    const int si = act_ptr[rng.randint(n_act)];
                    const int m_i = nsp_ptr[si];
                    const int old_c = st.occ[static_cast<size_t>(si)];
                    const int step_c = 1 + rng.randint(m_i - 1);
                    const int new_c = (old_c + step_c) % m_i;
                    const double de = delta_energy_single_flip(st.occ, si, new_c);
                    if (de <= 0.0 || rng.uniform01() < std::exp(-std::min(700.0, beta_r * de))) {
                        st.occ[static_cast<size_t>(si)] = new_c;
                        st.energy_eV += de;
                        if (recording) meas.acc_moves += 1;
                        if (st.energy_eV < meas.best_e) {
                            meas.best_e = st.energy_eV;
                            meas.best_occ = st.occ;
                        }
                    }
                }
            }

            // Periodic exact energy refresh (eliminates floating-point drift at large PAW offsets)
            if (((sw + 1) & 63) == 0 || sw + 1 == sw_end) {
                const double exact_e = evaluate_total_energy(st.occ);
                const double dr = std::abs(st.energy_eV - exact_e);
                if (dr > meas.max_drift) meas.max_drift = dr;
                st.energy_eV = exact_e;
            }

            if (recording && ((sw - n_eq) % samp_int == 0)) {
                const int s_idx = (sw - n_eq) / samp_int;
                if (s_idx < n_samples) {
                    meas.e_samples(s_idx) = st.energy_eV * inv_cells;
                    double* dst = meas.occ_samples_flat.data() + static_cast<size_t>(s_idx) * sl_stride;
                    for (int a = 0; a < n_act; ++a) {
                        const int si = act_ptr[a];
                        const int sl = sl_id_ptr[si];
                        const int c = st.occ[static_cast<size_t>(si)];
                        if (sl >= 0 && sl < n_sublattices && c >= 0 && c < m_max) {
                            dst[static_cast<size_t>(sl * m_max + c)] += 1.0;
                        }
                    }
                    for (int sl = 0; sl < n_sublattices; ++sl) {
                        const double inv_sl = 1.0 / static_cast<double>(std::max(1, sl_cnt_ptr[sl]));
                        for (int c = 0; c < m_max; ++c) {
                            dst[static_cast<size_t>(sl * m_max + c)] *= inv_sl;
                        }
                    }
                    if ((s_idx % snap_stride) == 0) {
                        const int snap_i = s_idx / snap_stride;
                        if (snap_i < n_snaps) {
                            uint8_t* snap_dst = meas.snap_occs_flat.data() + static_cast<size_t>(snap_i) * static_cast<size_t>(n_sc);
                            for (int si = 0; si < n_sc; ++si) {
                                snap_dst[si] = static_cast<uint8_t>(st.occ[static_cast<size_t>(si)]);
                            }
                        }
                    }
                }
            }
        }
    };

    Eigen::VectorXd swap_acc_bond = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    Eigen::VectorXd swap_att_bond = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    int64_t stm_commits = 0;
    const int num_epochs = (total_sweeps + eff_chunk - 1) / eff_chunk;

    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const int n_workers = (n_threads > 0)
                              ? std::min(n_t, n_threads)
                              : std::min(n_t, static_cast<int>(std::min(hw, 24U)));

    std::vector<std::vector<int32_t>> final_occs(static_cast<size_t>(n_t));

    if (use_stm_wavefront && enable_parallel_tempering && n_t > 1 && n_workers > 1) {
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
                pl.log_zf = -betas(k) * st.energy_eV;
                pl.swap_attempts = 0;
                pl.swap_accepts = 0;
                pl.gs_hamming = 0;
                pl.last_energy_per_spin = st.energy_eV * inv_cells;
            });
        }

        auto run_h = current_thread_run_handle();
        if (run_h) {
            run_h->attach_qmc_ladder(n_t, betas.data(), n_act, total_sweeps, eff_chunk, n_eq, rep_nodes);
        }

        std::vector<std::shared_ptr<QmcLadderStmNode>> bond_nodes(static_cast<size_t>(n_t - 1));
        for (int b = 0; b + 1 < n_t; ++b) {
            bond_nodes[static_cast<size_t>(b)].reset(QmcLadderStmNode::create<QmcLadderStmNode>());
            bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b)]);
            bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b + 1)]);
        }

        auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 1024>>();
        auto encode_token = [](int ep, int k_idx) noexcept -> uint64_t {
            return (static_cast<uint64_t>(ep + 1) << 16) | static_cast<uint64_t>(k_idx);
        };
        for (int k = 0; k < n_t; ++k) {
            work_q->push(encode_token(0, k));
        }

        std::atomic<int> completed_replicas{0};

        auto worker_fn = [&]() {
            StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
            Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);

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

                ConfigReplicaState* st_ptr = nullptr;
                {
                    Shot shot(*rep_nodes[static_cast<size_t>(k_idx)]);
                    st_ptr = static_cast<ConfigReplicaState*>(
                        shot[*rep_nodes[static_cast<size_t>(k_idx)]].state_handle.get()
                    );
                }

                run_slot_chunk(k_idx, *st_ptr, sw_base, sw_end);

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

                const double cur_ep = st_ptr->energy_eV * inv_cells;
                rep_nodes[static_cast<size_t>(k_idx)]->iterate_commit([&](Tr& tr) {
                    auto& pl = tr[*rep_nodes[static_cast<size_t>(k_idx)]];
                    pl.log_zf = -betas(k_idx) * st_ptr->energy_eV;
                    pl.swept_epoch = epoch_next;
                    pl.last_energy_per_spin = cur_ep;
                    if (swap_bond < 0) {
                        pl.swapped_epoch = epoch_next;
                    }
                });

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
                    const auto* sa_ptr = static_cast<const ConfigReplicaState*>(pa.state_handle.get());
                    const auto* sb_ptr = static_cast<const ConfigReplicaState*>(pb.state_handle.get());
                    const double d_sw = (betas(b) - betas(b + 1)) * (sa_ptr->energy_eV - sb_ptr->energy_eV);
                    pa.swap_attempts += 1;
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        local_shared_ptr<QmcStmStateBase> tmp = pa.state_handle;
                        pa.state_handle = pb.state_handle;
                        pb.state_handle = tmp;
                        pa.log_zf = -betas(b) * sb_ptr->energy_eV;
                        pb.log_zf = -betas(b + 1) * sa_ptr->energy_eV;
                        pa.last_energy_per_spin = sb_ptr->energy_eV * inv_cells;
                        pb.last_energy_per_spin = sa_ptr->energy_eV * inv_cells;
                        pa.swap_accepts += 1;
                    }
                    pa.swapped_epoch = epoch_next;
                    pb.swapped_epoch = epoch_next;
                    committed_pair = true;
                    return true;
                });
                if (committed_pair) {
                    work_q->push(encode_token(epoch_next, b));
                    work_q->push(encode_token(epoch_next, b + 1));
                }
            }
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
            Shot shot(*rep_nodes[static_cast<size_t>(k)]);
            const auto* st_fin = static_cast<const ConfigReplicaState*>(
                shot[*rep_nodes[static_cast<size_t>(k)]].state_handle.get()
            );
            final_occs[static_cast<size_t>(k)] = st_fin->occ;
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            stm_commits += static_cast<int64_t>(bond_nodes[static_cast<size_t>(b)]->numTransactionsCommitted());
            Shot shot(*rep_nodes[static_cast<size_t>(b)]);
            const auto& pl = shot[*rep_nodes[static_cast<size_t>(b)]];
            swap_att_bond(b) = static_cast<double>(pl.swap_attempts);
            swap_acc_bond(b) = static_cast<double>(pl.swap_accepts);
        }
        for (int b = 0; b + 1 < n_t; ++b) {
            bond_nodes[static_cast<size_t>(b)]->releaseAll();
        }
        if (run_h) {
            run_h->check_or_throw_stopped();
        }
    } else {
        // Synchronous single-thread ladder sharing the identical slot PRNG & swap stream!
        auto run_h = current_thread_run_handle();
        for (int epoch = 0; epoch < num_epochs; ++epoch) {
            if ((epoch & 7) == 0 && run_h) {
                run_h->check_or_throw_stopped();
            }
            const int sw_base = epoch * eff_chunk;
            const int sw_end = std::min(sw_base + eff_chunk, total_sweeps);
            for (int k = 0; k < n_t; ++k) {
                run_slot_chunk(k, *states[static_cast<size_t>(k)], sw_base, sw_end);
            }
            if (sw_end < total_sweeps && eff_chunk < total_sweeps && enable_parallel_tempering && n_t > 1) {
                const int parity = epoch & 1;
                for (int b = parity; b + 1 < n_t; b += 2) {
                    const double ea = states[static_cast<size_t>(b)]->energy_eV;
                    const double eb = states[static_cast<size_t>(b + 1)]->energy_eV;
                    const double d_sw = (betas(b) - betas(b + 1)) * (ea - eb);
                    swap_att_bond(b) += 1.0;
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        std::swap(states[static_cast<size_t>(b)], states[static_cast<size_t>(b + 1)]);
                        swap_acc_bond(b) += 1.0;
                    }
                }
            }
        }
        for (int k = 0; k < n_t; ++k) {
            final_occs[static_cast<size_t>(k)] = states[static_cast<size_t>(k)]->occ;
        }
    }

    // Aggregate cancellation-safe observables, Jackknife SEMs, and deterministic global best
    ConfigurationalMcCppResult out;
    out.mean_energy_eV_per_prim = Eigen::VectorXd::Zero(n_t);
    out.energy_sem_eV_per_prim = Eigen::VectorXd::Zero(n_t);
    out.heat_capacity_kB_per_prim = Eigen::VectorXd::Zero(n_t);
    out.acceptance_rate = Eigen::VectorXd::Zero(n_t);
    out.replica_swap_acceptance_rate = Eigen::VectorXd::Zero(n_t);
    out.energy_tau_int_sweeps = Eigen::VectorXd::Zero(n_t);
    out.sublattice_occ_mean_flat.assign(static_cast<size_t>(n_t) * sl_stride, 0.0);
    out.sublattice_occ_sem_flat.assign(static_cast<size_t>(n_t) * sl_stride, 0.0);
    out.final_occs_flat.assign(static_cast<size_t>(n_t) * static_cast<size_t>(n_sc), 0);
    out.n_snaps = n_snaps;
    out.sampled_occs_flat.assign(static_cast<size_t>(n_t) * static_cast<size_t>(n_snaps) * static_cast<size_t>(n_sc), 0U);

    Eigen::VectorXd rep_pt_att = Eigen::VectorXd::Zero(n_t);
    Eigen::VectorXd rep_pt_acc = Eigen::VectorXd::Zero(n_t);
    for (int b = 0; b + 1 < n_t; ++b) {
        rep_pt_att(b) += swap_att_bond(b);
        rep_pt_att(b + 1) += swap_att_bond(b);
        rep_pt_acc(b) += swap_acc_bond(b);
        rep_pt_acc(b + 1) += swap_acc_bond(b);
    }

    auto block_jackknife_sem = [](const double* arr, int n_pts, int n_blk, double shift0) -> double {
        const int b = std::min(std::max(2, n_blk), n_pts);
        if (b < 2 || n_pts < 2) return 0.0;
        const int blk_len = n_pts / b;
        if (blk_len < 1) return 0.0;
        std::vector<double> bmeans(static_cast<size_t>(b), 0.0);
        double grand = 0.0;
        for (int jb = 0; jb < b; ++jb) {
            double s = 0.0;
            const int off = jb * blk_len;
            for (int t = 0; t < blk_len; ++t) s += (arr[off + t] - shift0);
            bmeans[static_cast<size_t>(jb)] = s / static_cast<double>(blk_len);
            grand += bmeans[static_cast<size_t>(jb)];
        }
        grand /= static_cast<double>(b);
        double sq = 0.0;
        for (int jb = 0; jb < b; ++jb) {
            const double d = bmeans[static_cast<size_t>(jb)] - grand;
            sq += d * d;
        }
        return std::sqrt(sq / static_cast<double>(b * (b - 1)));
    };

    double global_best_e = std::numeric_limits<double>::infinity();
    std::vector<int32_t> global_best_occ = occ0_vec;
    double global_max_drift = 0.0;

    std::vector<double> col_buf(static_cast<size_t>(n_samples), 0.0);
    for (int r = 0; r < n_t; ++r) {
        const auto& meas = slot_meas[static_cast<size_t>(r)];
        if (meas.best_e < global_best_e) {
            global_best_e = meas.best_e;
            global_best_occ = meas.best_occ;
        }
        if (meas.max_drift > global_max_drift) {
            global_max_drift = meas.max_drift;
        }

        const Eigen::VectorXd& es = meas.e_samples;
        const double e_ref0 = (n_samples > 0) ? es(0) : 0.0;
        double sum_sh = 0.0;
        for (int i = 0; i < n_samples; ++i) sum_sh += (es(i) - e_ref0);
        const double mean_sh = (n_samples > 0) ? (sum_sh / static_cast<double>(n_samples)) : 0.0;
        double var_num = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            const double d = (es(i) - e_ref0) - mean_sh;
            var_num += d * d;
        }
        const double var_e = (n_samples > 1) ? (var_num / static_cast<double>(n_samples - 1)) : 0.0;

        out.mean_energy_eV_per_prim(r) = e_ref0 + mean_sh;
        out.energy_sem_eV_per_prim(r) = block_jackknife_sem(es.data(), n_samples, n_jackknife_blocks, e_ref0);
        out.heat_capacity_kB_per_prim(r) = static_cast<double>(n_cells) * (betas(r) * betas(r)) * var_e;
        out.acceptance_rate(r) = static_cast<double>(meas.acc_moves) / static_cast<double>(std::max<int64_t>(1, meas.tot_moves));
        out.replica_swap_acceptance_rate(r) = (rep_pt_att(r) > 0.0) ? (rep_pt_acc(r) / rep_pt_att(r)) : 0.0;
        out.energy_tau_int_sweeps(r) = static_cast<double>(samp_int) * ce_mc_detail::ce_madras_sokal_tau_int(es.data(), n_samples);

        for (size_t k_sl = 0; k_sl < sl_stride; ++k_sl) {
            double s = 0.0;
            for (int i = 0; i < n_samples; ++i) {
                const double v = meas.occ_samples_flat[static_cast<size_t>(i) * sl_stride + k_sl];
                col_buf[static_cast<size_t>(i)] = v;
                s += v;
            }
            const double mean_v = (n_samples > 0) ? (s / static_cast<double>(n_samples)) : 0.0;
            out.sublattice_occ_mean_flat[static_cast<size_t>(r) * sl_stride + k_sl] = mean_v;
            out.sublattice_occ_sem_flat[static_cast<size_t>(r) * sl_stride + k_sl] =
                block_jackknife_sem(col_buf.data(), n_samples, n_jackknife_blocks, 0.0);
        }

        const auto& focc = final_occs[static_cast<size_t>(r)];
        std::copy(focc.begin(), focc.end(), out.final_occs_flat.begin() + static_cast<size_t>(r) * static_cast<size_t>(n_sc));
        if (n_snaps > 0) {
            std::copy(
                meas.snap_occs_flat.begin(),
                meas.snap_occs_flat.end(),
                out.sampled_occs_flat.begin() + static_cast<size_t>(r) * static_cast<size_t>(n_snaps) * static_cast<size_t>(n_sc)
            );
        }
    }

    out.lowest_energy_eV = global_best_e;
    out.lowest_occ = std::move(global_best_occ);
    out.max_energy_drift_eV = global_max_drift;
    out.stm_commits = stm_commits;
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

}  // namespace equipoise
