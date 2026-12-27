// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// sse_qmc_eigen.hpp — Multi-core C++20 + Eigen + kamestm sign-problem-free
// Syljuasen-Sandvik Directed-Loop Stochastic Series Expansion (SSE) QMC engine:
//   - Zero-allocation inner sweep loop (linked-vertex list + precomputed 6x4x4 exit tables),
//   - Fixed-loop-count reversible directed-loop updates (Sandvik 2010 Sec. 4.2),
//   - Exact thermodynamics (u, C_v, M_z, chi_parallel), staggered S^z correlations,
//     3D winding-current spin stiffness `<J_alpha^2> / (beta * V)`,
//   - Exact Dirichlet static `chi^{zz}(q, 0)`, continuous-time order-statistic Matsubara
//     `chi^{zz}(q, i*Omega_m)`, and exact `f`-sum rule second moment `C_2^{zz}(q)`.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include <Eigen/Dense>

#include "kame_concurrency.hpp"

namespace equipoise {
namespace sse_qmc_detail {

using cd = std::complex<double>;

// 6-vertex bitmasks: bit l in {0..3} is 0 for spin -1/2, 1 for spin +1/2.
// States 0..3: diagonal (--,--), (-+,-+), (+-,+-), (++,++); States 4..5: off-diagonal (-+ -> +-), (+- -> -+).
inline constexpr std::array<int, 6> kStateMasks = {{0, 10, 5, 15, 6, 9}};
inline constexpr std::array<int, 16> kMaskToState = {{
    0, -1, -1, -1, -1, 2, 4, -1,
    -1, 5, 1, -1, -1, -1, -1, 3
}};

struct NextVStateTable {
    int tab[6][4][4];
    constexpr NextVStateTable() : tab{} {
        for (int s = 0; s < 6; ++s) {
            const int m0 = kStateMasks[static_cast<std::size_t>(s)];
            for (int e = 0; e < 4; ++e) {
                for (int x = 0; x < 4; ++x) {
                    const int m1 = m0 ^ (1 << e) ^ (1 << x);
                    tab[s][e][x] = kMaskToState[static_cast<std::size_t>(m1)];
                }
            }
        }
    }
};

inline constexpr NextVStateTable kNextVState{};

struct Xoshiro256SS {
    uint64_t s[4];

    static inline uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    explicit Xoshiro256SS(uint64_t seed) noexcept {
        uint64_t st = seed;
        s[0] = splitmix64(st);
        s[1] = splitmix64(st);
        s[2] = splitmix64(st);
        s[3] = splitmix64(st);
    }

    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }

    // Lemire nearly-divisionless unbiased bounded integer in `[0, bound)`
    inline uint32_t bounded_u32(uint32_t bound) noexcept {
        if (bound <= 1U) return 0U;
        uint64_t x = static_cast<uint32_t>(next_u64() >> 32);
        uint64_t m = x * static_cast<uint64_t>(bound);
        uint32_t l = static_cast<uint32_t>(m);
        if (l < bound) {
            const uint32_t t = (0U - bound) % bound;
            while (l < t) {
                x = static_cast<uint32_t>(next_u64() >> 32);
                m = x * static_cast<uint64_t>(bound);
                l = static_cast<uint32_t>(m);
            }
        }
        return static_cast<uint32_t>(m >> 32);
    }
};

struct SseQmcCppOut {
    std::vector<double> bin_n;          // (N_T * n_bins)
    std::vector<double> bin_n2;         // (N_T * n_bins)
    std::vector<double> bin_mz;         // (N_T * n_bins)
    std::vector<double> bin_mz2;        // (N_T * n_bins)
    std::vector<double> bin_stag_eq;    // (N_T * n_bins)
    std::vector<double> bin_stag_chi;   // (N_T * n_bins)
    std::vector<double> bin_perp_stag_chi;  // (N_T * n_bins) exact worm Kubo transverse staggered chi_perp
    std::vector<double> bin_perp_unif_chi;  // (N_T * n_bins) exact worm Kubo transverse uniform chi_perp
    std::vector<double> bin_j2;         // (N_T * n_bins * 3)
    std::vector<int> cutoff_L;          // (N_T)
    std::vector<double> bounce_rate;    // (N_T)
    std::vector<double> bin_sq_eq;      // (N_T * n_bins * N_q)
    std::vector<double> bin_perp_chi_q; // (N_T * n_bins * N_q) exact worm Kubo transverse chi_perp(q, 0)
    std::vector<double> bin_chi_iw;     // (N_T * n_bins * N_q * N_wm)
    std::vector<cd> bin_mq_mean;        // (N_T * n_bins * N_q)
    std::vector<double> bin_noff_bond;  // (N_T * n_bins * N_b)
};

inline SseQmcCppOut run_sse_qmc_impl(
    int n_sites,
    int n_bonds,
    const int32_t* bond_u,
    const int32_t* bond_v,
    const double* bond_dr,        // (N_b * 3)
    const double* weights_6,      // (N_b * 6)
    const double* p_exit,         // (N_b * 6 * 4 * 4 = N_b * 96)
    const double* sub_sgn,        // (N_sites)
    double total_c_shift,
    const std::vector<double>& betas,
    int n_therm,
    int n_sweeps,
    int n_bins,
    int n_q,
    const cd* q_phases,           // (N_q * N_sites)
    int n_wm,
    int tau_samples,
    uint64_t seed
) {
    const std::size_t n_t = betas.size();
    const std::size_t nb_sz = static_cast<std::size_t>(n_bins);
    const std::size_t nq_sz = static_cast<std::size_t>(n_q);
    const std::size_t nwm_sz = static_cast<std::size_t>(n_wm);
    const std::size_t nbond_sz = static_cast<std::size_t>(n_bonds);
    const int sweeps_per_bin = std::max(1, n_sweeps / n_bins);

    // Choose sub-chain factor `chains_per_temp` dividing `n_bins` when `n_t < 4` on heavy runs
    int chains_per_temp = 1;
    if (n_t < 4 && static_cast<int64_t>(n_sites) * static_cast<int64_t>(n_sweeps) >= 65536) {
        for (int cand : {5, 4, 2}) {
            if (n_bins % cand == 0 && (n_bins / cand) * sweeps_per_bin >= n_therm) {
                chains_per_temp = cand;
                break;
            }
        }
    }
    const int bins_per_chain = n_bins / chains_per_temp;
    const std::size_t total_tasks = n_t * static_cast<std::size_t>(chains_per_temp);

    SseQmcCppOut out;
    out.bin_n.assign(n_t * nb_sz, 0.0);
    out.bin_n2.assign(n_t * nb_sz, 0.0);
    out.bin_mz.assign(n_t * nb_sz, 0.0);
    out.bin_mz2.assign(n_t * nb_sz, 0.0);
    out.bin_stag_eq.assign(n_t * nb_sz, 0.0);
    out.bin_stag_chi.assign(n_t * nb_sz, 0.0);
    out.bin_perp_stag_chi.assign(n_t * nb_sz, 0.0);
    out.bin_perp_unif_chi.assign(n_t * nb_sz, 0.0);
    out.bin_j2.assign(n_t * nb_sz * 3, 0.0);
    out.cutoff_L.assign(n_t, 0);
    out.bounce_rate.assign(n_t, 0.0);
    std::vector<cd> q_tilde;
    if (n_q > 0) {
        out.bin_sq_eq.assign(n_t * nb_sz * nq_sz, 0.0);
        out.bin_perp_chi_q.assign(n_t * nb_sz * nq_sz, 0.0);
        q_tilde.resize(nq_sz * static_cast<std::size_t>(n_sites));
        for (int iq = 0; iq < n_q; ++iq) {
            const cd* qp = q_phases + static_cast<std::size_t>(iq * n_sites);
            cd* qt = q_tilde.data() + static_cast<std::size_t>(iq * n_sites);
            for (int i = 0; i < n_sites; ++i) {
                qt[i] = sub_sgn[i] * qp[i];
            }
        }
        if (n_wm > 0) {
            out.bin_chi_iw.assign(n_t * nb_sz * nq_sz * nwm_sz, 0.0);
            out.bin_mq_mean.assign(n_t * nb_sz * nq_sz, cd(0.0, 0.0));
            out.bin_noff_bond.assign(n_t * nb_sz * nbond_sz, 0.0);
        }
    }

    // Classical diagonal/Ising staggered ordering signs minimizing sum_b J_z[b] s_u s_v
    // (separate from the XY bipartite sign-problem gauge `sub_sgn`).
    std::vector<double> stag_zz_sgn(static_cast<std::size_t>(n_sites), 0.0);
    {
        std::vector<std::vector<std::pair<int, int>>> adj_zz(static_cast<std::size_t>(n_sites));
        std::vector<double> b_jz(nbond_sz, 0.0);
        double max_jz = 0.0;
        for (int ib = 0; ib < n_bonds; ++ib) {
            const double* w6b = weights_6 + static_cast<std::size_t>(ib) * 6;
            const double jz_val = (w6b[1] + w6b[2]) - (w6b[0] + w6b[3]);
            b_jz[static_cast<std::size_t>(ib)] = jz_val;
            if (std::abs(jz_val) > max_jz) max_jz = std::abs(jz_val);
        }
        const double jz_tol = std::max(1.0e-12, 1.0e-12 * max_jz);
        bool has_jz = false;
        for (int ib = 0; ib < n_bonds; ++ib) {
            const double jz_val = b_jz[static_cast<std::size_t>(ib)];
            if (std::abs(jz_val) > jz_tol) {
                has_jz = true;
                const int rel = (jz_val > 0.0) ? -1 : 1;
                const int u = bond_u[ib];
                const int v = bond_v[ib];
                adj_zz[static_cast<std::size_t>(u)].push_back({v, rel});
                adj_zz[static_cast<std::size_t>(v)].push_back({u, rel});
            }
        }
        bool bip_ok = has_jz;
        if (has_jz) {
            std::vector<int> q_bfs;
            q_bfs.reserve(static_cast<std::size_t>(n_sites));
            for (int root = 0; root < n_sites && bip_ok; ++root) {
                if (stag_zz_sgn[static_cast<std::size_t>(root)] != 0.0) continue;
                stag_zz_sgn[static_cast<std::size_t>(root)] = 1.0;
                q_bfs.clear();
                q_bfs.push_back(root);
                for (std::size_t head = 0; head < q_bfs.size() && bip_ok; ++head) {
                    const int u = q_bfs[head];
                    const double su = stag_zz_sgn[static_cast<std::size_t>(u)];
                    for (const auto& edge : adj_zz[static_cast<std::size_t>(u)]) {
                        const int v = edge.first;
                        const int rel = edge.second;
                        const double want = su * static_cast<double>(rel);
                        if (stag_zz_sgn[static_cast<std::size_t>(v)] == 0.0) {
                            stag_zz_sgn[static_cast<std::size_t>(v)] = want;
                            q_bfs.push_back(v);
                        } else if (stag_zz_sgn[static_cast<std::size_t>(v)] != want) {
                            bip_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if (!bip_ok) {
            for (int i = 0; i < n_sites; ++i) {
                stag_zz_sgn[static_cast<std::size_t>(i)] = sub_sgn[i];
            }
            if (has_jz) {
                for (int pass = 0; pass < 32; ++pass) {
                    bool improved = false;
                    for (int u = 0; u < n_sites; ++u) {
                        double h_loc = 0.0;
                        for (int ib = 0; ib < n_bonds; ++ib) {
                            if (bond_u[ib] == u) h_loc += b_jz[static_cast<std::size_t>(ib)] * stag_zz_sgn[static_cast<std::size_t>(bond_v[ib])];
                            else if (bond_v[ib] == u) h_loc += b_jz[static_cast<std::size_t>(ib)] * stag_zz_sgn[static_cast<std::size_t>(bond_u[ib])];
                        }
                        if (stag_zz_sgn[static_cast<std::size_t>(u)] * h_loc > jz_tol) {
                            stag_zz_sgn[static_cast<std::size_t>(u)] = -stag_zz_sgn[static_cast<std::size_t>(u)];
                            improved = true;
                        }
                    }
                    if (!improved) break;
                }
            }
        }
    }

    std::vector<int> chain_cutoffs(total_tasks, 0);
    std::vector<int64_t> chain_bounces(total_tasks, 0);
    std::vector<int64_t> chain_steps(total_tasks, 0);

    const int64_t est_work = static_cast<int64_t>(total_tasks) * static_cast<int64_t>(n_therm + bins_per_chain * sweeps_per_bin) * static_cast<int64_t>(std::max(8, n_sites));
    StmRunHandleCpp* outer_run_h = tls_active_run_handle_slot().get();

    parallel_for_persistent_chunks(total_tasks, std::size_t{1}, est_work, int64_t{32768}, [&](std::size_t t0, std::size_t t1, std::size_t, std::size_t) {
        std::vector<uint8_t> sigma(static_cast<std::size_t>(n_sites), 0);
        std::vector<uint8_t> sig_tmp(static_cast<std::size_t>(n_sites), 0);
        std::vector<int32_t> op_str;
        std::vector<int32_t> v_slot, v_bond, v_state, saved_vstate, link;
        std::vector<int32_t> first_leg(static_cast<std::size_t>(n_sites), -1);
        std::vector<int32_t> last_leg(static_cast<std::size_t>(n_sites), -1);
        std::vector<double> sz_run(static_cast<std::size_t>(n_sites), 0.0);
        std::vector<cd> mq_cur(nq_sz, cd(0.0, 0.0));
        std::vector<cd> mq_sum(nq_sz, cd(0.0, 0.0));
        std::vector<double> mq_sq_sum(nq_sz, 0.0);
        std::vector<int> off_k_list;
        std::vector<cd> off_dmq_flat;  // (N_off * N_q)
        std::vector<double> taus_all;
        std::vector<cd> f_wq(nq_sz, cd(0.0, 0.0));
        std::vector<double> meas_perp_q(nq_sz, 0.0);
        std::vector<double> worm_perp_q(nq_sz, 0.0);
        std::vector<double> tmp_perp_q(nq_sz, 0.0);

        for (std::size_t task = t0; task < t1; ++task) {
            if (outer_run_h && outer_run_h->stop_requested()) {
                break;
            }
            const std::size_t ti = task / static_cast<std::size_t>(chains_per_temp);
            const int ci = static_cast<int>(task % static_cast<std::size_t>(chains_per_temp));
            const int bin_start = ci * bins_per_chain;
            const double beta = betas[ti];

            Xoshiro256SS rng(seed ^ (0x9E3779B97F4A7C15ULL * (ti * 64ULL + static_cast<uint64_t>(ci) + 1ULL)));
            for (int i = 0; i < n_sites; ++i) {
                sigma[static_cast<std::size_t>(i)] = static_cast<uint8_t>(rng.next_u64() & 1ULL);
            }

            int L_cut = std::max(16, static_cast<int>(2.0 * beta * std::max(0.0, total_c_shift) + 8.0));
            op_str.assign(static_cast<std::size_t>(L_cut), 0);
            int n_ops = 0;
            int n_loops_fixed = 4;
            int64_t therm_worm_count = 0;
            int64_t therm_worm_steps = 0;
            int64_t therm_n_sum = 0;
            int64_t therm_n_cnt = 0;
            int64_t tot_steps = 0;
            int64_t tot_bounces = 0;

            std::vector<double> wm_pos;
            std::vector<double> inv_wm2;
            if (n_q > 0 && n_wm > 1) {
                wm_pos.resize(static_cast<std::size_t>(n_wm - 1));
                inv_wm2.resize(static_cast<std::size_t>(n_wm - 1));
                for (int m_i = 1; m_i < n_wm; ++m_i) {
                    const double wv = (2.0 * std::numbers::pi * static_cast<double>(m_i)) / beta;
                    wm_pos[static_cast<std::size_t>(m_i - 1)] = wv;
                    inv_wm2[static_cast<std::size_t>(m_i - 1)] = 1.0 / (wv * wv);
                }
            }

            const int meas_sweeps_chain = bins_per_chain * sweeps_per_bin;
            const int total_sweeps = n_therm + meas_sweeps_chain;

            for (int sw = 0; sw < total_sweeps; ++sw) {
                if ((sw & 255) == 0 && outer_run_h && outer_run_h->stop_requested()) {
                    break;
                }

                // 1. Diagonal update
                for (int p = 0; p < L_cut; ++p) {
                    const int32_t code = op_str[static_cast<std::size_t>(p)];
                    if (code == 0) {
                        const int b = static_cast<int>(rng.bounded_u32(static_cast<uint32_t>(n_bonds)));
                        const int su = sigma[static_cast<std::size_t>(bond_u[b])];
                        const int sv = sigma[static_cast<std::size_t>(bond_v[b])];
                        const double wd = weights_6[b * 6 + ((su << 1) | sv)];
                        const double prob = (beta * static_cast<double>(n_bonds) * wd) / static_cast<double>(L_cut - n_ops);
                        if (prob >= 1.0 || rng.uniform01() < prob) {
                            op_str[static_cast<std::size_t>(p)] = (b + 1) << 1;
                            ++n_ops;
                        }
                    } else if ((code & 1) == 0) {
                        const int b = (code >> 1) - 1;
                        const int su = sigma[static_cast<std::size_t>(bond_u[b])];
                        const int sv = sigma[static_cast<std::size_t>(bond_v[b])];
                        const double wd = weights_6[b * 6 + ((su << 1) | sv)];
                        const double prob = static_cast<double>(L_cut - n_ops + 1) / (beta * static_cast<double>(n_bonds) * wd);
                        if (prob >= 1.0 || rng.uniform01() < prob) {
                            op_str[static_cast<std::size_t>(p)] = 0;
                            --n_ops;
                        }
                    } else {
                        const int b = (code >> 1) - 1;
                        sigma[static_cast<std::size_t>(bond_u[b])] ^= 1U;
                        sigma[static_cast<std::size_t>(bond_v[b])] ^= 1U;
                    }
                }

                // 2. Linked-vertex list & fixed-count directed-loop updates
                const int m = n_ops;
                const bool is_meas = (sw >= n_therm);
                double meas_perp_stag = 0.0;
                double meas_perp_unif = 0.0;
                if (is_meas && n_q > 0) {
                    std::fill(meas_perp_q.begin(), meas_perp_q.end(), 0.0);
                }

                if (m > 0) {
                    v_slot.resize(static_cast<std::size_t>(m));
                    v_bond.resize(static_cast<std::size_t>(m));
                    v_state.resize(static_cast<std::size_t>(m));
                    link.assign(static_cast<std::size_t>(4 * m), -1);
                    std::fill(first_leg.begin(), first_leg.end(), -1);
                    std::fill(last_leg.begin(), last_leg.end(), -1);

                    int vi = 0;
                    for (int p = 0; p < L_cut; ++p) {
                        const int32_t code = op_str[static_cast<std::size_t>(p)];
                        if (code == 0) continue;
                        const int b = (code >> 1) - 1;
                        const int is_off = code & 1;
                        const int u = bond_u[b];
                        const int v = bond_v[b];
                        const int su = sigma[static_cast<std::size_t>(u)];
                        const int sv = sigma[static_cast<std::size_t>(v)];
                        if (is_off == 0) {
                            v_state[static_cast<std::size_t>(vi)] = (su << 1) | sv;
                        } else {
                            v_state[static_cast<std::size_t>(vi)] = (su == 0) ? 4 : 5;
                            sigma[static_cast<std::size_t>(u)] ^= 1U;
                            sigma[static_cast<std::size_t>(v)] ^= 1U;
                        }
                        v_slot[static_cast<std::size_t>(vi)] = p;
                        v_bond[static_cast<std::size_t>(vi)] = b;

                        const int l0 = 4 * vi;
                        const int l1 = l0 + 1;
                        const int l2 = l0 + 2;
                        const int l3 = l0 + 3;
                        if (first_leg[static_cast<std::size_t>(u)] < 0) {
                            first_leg[static_cast<std::size_t>(u)] = l0;
                        } else {
                            const int lu = last_leg[static_cast<std::size_t>(u)];
                            link[static_cast<std::size_t>(lu)] = l0;
                            link[static_cast<std::size_t>(l0)] = lu;
                        }
                        last_leg[static_cast<std::size_t>(u)] = l2;

                        if (first_leg[static_cast<std::size_t>(v)] < 0) {
                            first_leg[static_cast<std::size_t>(v)] = l1;
                        } else {
                            const int lv = last_leg[static_cast<std::size_t>(v)];
                            link[static_cast<std::size_t>(lv)] = l1;
                            link[static_cast<std::size_t>(l1)] = lv;
                        }
                        last_leg[static_cast<std::size_t>(v)] = l3;
                        ++vi;
                    }

                    for (int i = 0; i < n_sites; ++i) {
                        const int fl = first_leg[static_cast<std::size_t>(i)];
                        if (fl >= 0) {
                            const int ll = last_leg[static_cast<std::size_t>(i)];
                            link[static_cast<std::size_t>(ll)] = fl;
                            link[static_cast<std::size_t>(fl)] = ll;
                        }
                    }

                    // Exact (m + 1)-gap Dirichlet arc helper for zero-variance same-link + worm transverse Kubo chi_perp
                    const int M_g = m + 1;
                    const double dirichlet_pref = beta / (static_cast<double>(m + 1) * static_cast<double>(m + 2));
                    auto leg_site_of = [&](int lg) noexcept -> int {
                        const int b_l = v_bond[static_cast<std::size_t>(lg >> 2)];
                        return (lg & 1) ? bond_v[b_l] : bond_u[b_l];
                    };
                    auto link_gap_arc = [&](int lg, int& gs_out, int& gl_out) noexcept {
                        const int partner = link[static_cast<std::size_t>(lg)];
                        const int l_top = (lg & 2) ? lg : partner;
                        const int l_bot = (lg & 2) ? partner : lg;
                        const int va = l_top >> 2;
                        const int vb = l_bot >> 2;
                        gs_out = va + 1;
                        gl_out = (vb > va) ? (vb - va) : (M_g + vb - va);
                    };

                    if (is_meas) {
                        double same_seg_sum_xx = 0.0;
                        for (int i = 0; i < n_sites; ++i) {
                            const int fl = first_leg[static_cast<std::size_t>(i)];
                            double c_ii_same = 0.0;
                            if (fl < 0) {
                                c_ii_same = 0.5 * beta;
                            } else {
                                int cur_bot = fl;
                                for (;;) {
                                    const int l_top = cur_bot + 2;
                                    int gs_i = 0, gl_i = 0;
                                    link_gap_arc(l_top, gs_i, gl_i);
                                    c_ii_same += 0.5 * dirichlet_pref * static_cast<double>(gl_i) * static_cast<double>(gl_i + 1);
                                    const int nxt_bot = link[static_cast<std::size_t>(l_top)];
                                    if (nxt_bot == fl) break;
                                    cur_bot = nxt_bot;
                                }
                            }
                            same_seg_sum_xx += 0.5 * c_ii_same;
                        }
                        meas_perp_stag += same_seg_sum_xx;
                        meas_perp_unif += same_seg_sum_xx;
                        if (n_q > 0) {
                            for (int iq = 0; iq < n_q; ++iq) {
                                meas_perp_q[static_cast<std::size_t>(iq)] += same_seg_sum_xx;
                            }
                        }
                    }

                    const int64_t max_single_worm = std::max<int64_t>(8192, static_cast<int64_t>(256) * 4 * m);
                    saved_vstate.resize(static_cast<std::size_t>(m));
                    const double step_pref_xx = 0.5 * static_cast<double>(m) * dirichlet_pref;

                    double worm_perp_stag = 0.0;
                    double worm_perp_unif = 0.0;
                    if (is_meas && n_q > 0) {
                        std::fill(worm_perp_q.begin(), worm_perp_q.end(), 0.0);
                    }
                    int closed_worms = 0;

                    for (int lp = 0; lp < n_loops_fixed; ++lp) {
                        const int start_leg = static_cast<int>(rng.bounded_u32(static_cast<uint32_t>(4 * m)));
                        int cur_leg = start_leg;
                        std::copy(v_state.begin(), v_state.end(), saved_vstate.begin());
                        int64_t steps_this = 0;
                        bool closed = false;

                        int site_tail = 0, gs_tail = 0, gl_tail = 0;
                        double sgn_tail = 1.0, stag_tail = 1.0;
                        double tmp_stag = 0.0, tmp_unif = 0.0;
                        if (is_meas) {
                            site_tail = leg_site_of(start_leg);
                            sgn_tail = sub_sgn[site_tail];
                            // In-plane XY staggered order pattern is determined by J_xy (sub_sgn),
                            // not by longitudinal Ising signs (stag_zz_sgn); in the Marshall-rotated
                            // basis s_xy[i] * sub_sgn[i] == +1.
                            stag_tail = sgn_tail * sub_sgn[site_tail];
                            link_gap_arc(start_leg, gs_tail, gl_tail);
                            if (n_q > 0) {
                                std::fill(tmp_perp_q.begin(), tmp_perp_q.end(), 0.0);
                            }
                        }

                        while (steps_this < max_single_worm) {
                            ++steps_this;
                            const int v_idx = cur_leg >> 2;
                            const int e_leg = cur_leg & 3;
                            const int b_id = v_bond[static_cast<std::size_t>(v_idx)];
                            const int st_cur = v_state[static_cast<std::size_t>(v_idx)];
                            const double* probs = p_exit + (static_cast<std::size_t>(b_id) * 6 + static_cast<std::size_t>(st_cur)) * 16 + static_cast<std::size_t>(e_leg) * 4;
                            const double r_u = rng.uniform01();
                            const double c0 = probs[0];
                            const double c1 = c0 + probs[1];
                            const double c2 = c1 + probs[2];
                            const int x_leg = (r_u < c0) ? 0 : ((r_u < c1) ? 1 : ((r_u < c2) ? 2 : 3));
                            if (x_leg == e_leg) {
                                ++tot_bounces;
                            }
                            v_state[static_cast<std::size_t>(v_idx)] = kNextVState.tab[st_cur][e_leg][x_leg];
                            const int out_global_leg = 4 * v_idx + x_leg;
                            if (out_global_leg == start_leg) {
                                closed = true;
                                break;
                            }
                            const int nxt_leg = link[static_cast<std::size_t>(out_global_leg)];
                            if (nxt_leg == start_leg) {
                                closed = true;
                                break;
                            }
                            if (is_meas) {
                                const int site_head = (x_leg & 1) ? bond_v[b_id] : bond_u[b_id];
                                int gs_head = 0, gl_head = 0;
                                link_gap_arc(out_global_leg, gs_head, gl_head);
                                int delta = gs_head - gs_tail;
                                if (delta < 0) delta += M_g;
                                const int ov1 = std::max(0, std::min(gl_tail, delta + gl_head) - delta);
                                const int ov2 = std::max(0, std::min(gl_tail, delta + gl_head - M_g));
                                const double w_xx = step_pref_xx * (static_cast<double>(gl_tail) * static_cast<double>(gl_head) + static_cast<double>(ov1 + ov2));
                                tmp_stag += w_xx * (stag_tail * (sub_sgn[site_head] * sub_sgn[site_head]));
                                tmp_unif += w_xx * (sgn_tail * sub_sgn[site_head]);
                                if (n_q > 0) {
                                    for (int iq = 0; iq < n_q; ++iq) {
                                        const cd* qt_row = q_tilde.data() + static_cast<std::size_t>(iq * n_sites);
                                        const cd prod = std::conj(qt_row[site_tail]) * qt_row[site_head];
                                        tmp_perp_q[static_cast<std::size_t>(iq)] += w_xx * prod.real();
                                    }
                                }
                            }
                            cur_leg = nxt_leg;
                        }
                        if (!closed) {
                            std::copy(saved_vstate.begin(), saved_vstate.end(), v_state.begin());
                        } else {
                            tot_steps += steps_this;
                            if (sw < n_therm) {
                                ++therm_worm_count;
                                therm_worm_steps += steps_this;
                            } else {
                                ++closed_worms;
                                worm_perp_stag += tmp_stag;
                                worm_perp_unif += tmp_unif;
                                if (n_q > 0) {
                                    for (int iq = 0; iq < n_q; ++iq) {
                                        worm_perp_q[static_cast<std::size_t>(iq)] += tmp_perp_q[static_cast<std::size_t>(iq)];
                                    }
                                }
                            }
                        }
                    }

                    if (is_meas && closed_worms > 0) {
                        const double inv_cw = 1.0 / static_cast<double>(closed_worms);
                        meas_perp_stag += worm_perp_stag * inv_cw;
                        meas_perp_unif += worm_perp_unif * inv_cw;
                        if (n_q > 0) {
                            for (int iq = 0; iq < n_q; ++iq) {
                                meas_perp_q[static_cast<std::size_t>(iq)] += worm_perp_q[static_cast<std::size_t>(iq)] * inv_cw;
                            }
                        }
                    }

                    for (int k = 0; k < m; ++k) {
                        const int b_id = v_bond[static_cast<std::size_t>(k)];
                        const int is_off = (v_state[static_cast<std::size_t>(k)] >= 4) ? 1 : 0;
                        op_str[static_cast<std::size_t>(v_slot[static_cast<std::size_t>(k)])] = ((b_id + 1) << 1) | is_off;
                    }
                    for (int i = 0; i < n_sites; ++i) {
                        const int fl = first_leg[static_cast<std::size_t>(i)];
                        if (fl >= 0) {
                            const int st_f = v_state[static_cast<std::size_t>(fl >> 2)];
                            const int lg_f = fl & 3;
                            sigma[static_cast<std::size_t>(i)] = static_cast<uint8_t>((kStateMasks[static_cast<std::size_t>(st_f)] >> lg_f) & 1);
                        } else if ((rng.next_u64() & 1ULL) != 0ULL) {
                            sigma[static_cast<std::size_t>(i)] ^= 1U;
                        }
                    }
                } else {
                    for (int i = 0; i < n_sites; ++i) {
                        sigma[static_cast<std::size_t>(i)] ^= static_cast<uint8_t>(rng.next_u64() & 1ULL);
                    }
                    if (is_meas) {
                        const double w0 = 0.25 * beta * static_cast<double>(n_sites);
                        meas_perp_stag += w0;
                        meas_perp_unif += w0;
                        if (n_q > 0) {
                            for (int iq = 0; iq < n_q; ++iq) {
                                meas_perp_q[static_cast<std::size_t>(iq)] += w0;
                            }
                        }
                    }
                }

                // Exact global spin-inversion Metropolis update (eliminates Ising/easy-axis FM trapping)
                if (n_ops > 0) {
                    std::copy(sigma.begin(), sigma.end(), sig_tmp.begin());
                    double log_w_ratio = 0.0;
                    bool possible = true;
                    for (int p = 0; p < L_cut; ++p) {
                        const int code = op_str[static_cast<std::size_t>(p)];
                        if (code == 0) continue;
                        const int b_id = (code >> 1) - 1;
                        const int u = bond_u[b_id];
                        const int v = bond_v[b_id];
                        if ((code & 1) != 0) {
                            sig_tmp[static_cast<std::size_t>(u)] ^= 1U;
                            sig_tmp[static_cast<std::size_t>(v)] ^= 1U;
                        } else {
                            const int su = static_cast<int>(sig_tmp[static_cast<std::size_t>(u)]);
                            const int sv = static_cast<int>(sig_tmp[static_cast<std::size_t>(v)]);
                            const int st_old = (su << 1) | sv;
                            const int st_new = ((1 - su) << 1) | (1 - sv);
                            const double w_old = weights_6[static_cast<std::size_t>(b_id * 6 + st_old)];
                            const double w_new = weights_6[static_cast<std::size_t>(b_id * 6 + st_new)];
                            if (w_new <= 0.0 || w_old <= 0.0) {
                                possible = false;
                                break;
                            }
                            log_w_ratio += std::log(w_new / w_old);
                        }
                    }
                    if (possible && (log_w_ratio >= 0.0 || rng.uniform01() < std::exp(log_w_ratio))) {
                        for (int i = 0; i < n_sites; ++i) {
                            sigma[static_cast<std::size_t>(i)] ^= 1U;
                        }
                    }
                }

                // Thermalization adaptation (strictly frozen for sw >= n_therm!)
                if (sw < n_therm) {
                    const int needed = (4 * n_ops) / 3 + 12;
                    if (needed > L_cut) {
                        op_str.resize(static_cast<std::size_t>(needed), 0);
                        L_cut = needed;
                    }
                    therm_n_sum += n_ops;
                    ++therm_n_cnt;
                    if (((sw + 1) % 32 == 0 || sw == n_therm - 1) && therm_worm_count > 0 && therm_n_cnt > 0) {
                        const double avg_n = std::max(0.5, static_cast<double>(therm_n_sum) / static_cast<double>(therm_n_cnt));
                        const double avg_len = std::max(1.0, static_cast<double>(therm_worm_steps) / static_cast<double>(therm_worm_count));
                        const int est_loops = static_cast<int>(std::llround((2.0 * avg_n) / avg_len));
                        n_loops_fixed = std::clamp(est_loops, 2, 512);
                        therm_worm_count = 0;
                        therm_worm_steps = 0;
                        therm_n_sum = 0;
                        therm_n_cnt = 0;
                    }
                    continue;
                }

                // 3. Measurement sweep
                const int local_bin = (sw - n_therm) / sweeps_per_bin;
                if (local_bin >= bins_per_chain) break;
                const std::size_t g_bin = ti * nb_sz + static_cast<std::size_t>(bin_start + local_bin);

                double mz_tot = 0.0;
                double stag_cur = 0.0;
                for (int i = 0; i < n_sites; ++i) {
                    const double szi = static_cast<double>(sigma[static_cast<std::size_t>(i)]) - 0.5;
                    sz_run[static_cast<std::size_t>(i)] = szi;
                    mz_tot += szi;
                    stag_cur += stag_zz_sgn[static_cast<std::size_t>(i)] * szi;
                }

                out.bin_n[g_bin] += static_cast<double>(n_ops);
                out.bin_n2[g_bin] += static_cast<double>(n_ops) * static_cast<double>(n_ops);
                out.bin_mz[g_bin] += mz_tot;
                out.bin_mz2[g_bin] += mz_tot * mz_tot;

                if (n_q > 0) {
                    for (int iq = 0; iq < n_q; ++iq) {
                        const cd* qp = q_phases + static_cast<std::size_t>(iq * n_sites);
                        cd acc(0.0, 0.0);
                        for (int i = 0; i < n_sites; ++i) {
                            acc += qp[i] * sz_run[static_cast<std::size_t>(i)];
                        }
                        mq_cur[static_cast<std::size_t>(iq)] = acc;
                        mq_sum[static_cast<std::size_t>(iq)] = cd(0.0, 0.0);
                        mq_sq_sum[static_cast<std::size_t>(iq)] = 0.0;
                    }
                }

                const double inv_ns = 1.0 / static_cast<double>(n_sites);
                out.bin_perp_stag_chi[g_bin] += meas_perp_stag * inv_ns;
                out.bin_perp_unif_chi[g_bin] += meas_perp_unif * inv_ns;
                if (n_q > 0) {
                    for (int iq = 0; iq < n_q; ++iq) {
                        out.bin_perp_chi_q[g_bin * nq_sz + static_cast<std::size_t>(iq)] += meas_perp_q[static_cast<std::size_t>(iq)] * inv_ns;
                    }
                }
                if (n_ops == 0) {
                    const double st2 = (stag_cur * stag_cur) * inv_ns;
                    out.bin_stag_eq[g_bin] += st2;
                    out.bin_stag_chi[g_bin] += beta * st2;
                    if (n_q > 0) {
                        for (int iq = 0; iq < n_q; ++iq) {
                            const cd mc = mq_cur[static_cast<std::size_t>(iq)];
                            const double m2 = std::norm(mc) * inv_ns;
                            out.bin_sq_eq[g_bin * nq_sz + static_cast<std::size_t>(iq)] += m2;
                            if (n_wm > 0) {
                                out.bin_mq_mean[g_bin * nq_sz + static_cast<std::size_t>(iq)] += mc;
                                out.bin_chi_iw[(g_bin * nq_sz + static_cast<std::size_t>(iq)) * nwm_sz] += beta * m2;
                            }
                        }
                    }
                } else {
                    double jx = 0.0, jy = 0.0, jz = 0.0;
                    double stag_sum = 0.0, stag_sq_sum = 0.0;
                    off_k_list.clear();
                    off_dmq_flat.clear();

                    int k_nonid = 0;
                    for (int p = 0; p < L_cut; ++p) {
                        const int32_t code = op_str[static_cast<std::size_t>(p)];
                        if (code == 0) continue;
                        stag_sum += stag_cur;
                        stag_sq_sum += stag_cur * stag_cur;
                        if (n_q > 0) {
                            for (int iq = 0; iq < n_q; ++iq) {
                                const cd mc = mq_cur[static_cast<std::size_t>(iq)];
                                mq_sum[static_cast<std::size_t>(iq)] += mc;
                                mq_sq_sum[static_cast<std::size_t>(iq)] += std::norm(mc);
                            }
                        }

                        if ((code & 1) != 0) {
                            const int b_id = (code >> 1) - 1;
                            const int u = bond_u[b_id];
                            const int v = bond_v[b_id];
                            const double hop_sgn = (sz_run[static_cast<std::size_t>(u)] > 0.0) ? 1.0 : -1.0;
                            const double* dr = bond_dr + static_cast<std::size_t>(b_id) * 3;
                            jx += hop_sgn * dr[0];
                            jy += hop_sgn * dr[1];
                            jz += hop_sgn * dr[2];
                            sz_run[static_cast<std::size_t>(u)] = -sz_run[static_cast<std::size_t>(u)];
                            sz_run[static_cast<std::size_t>(v)] = -sz_run[static_cast<std::size_t>(v)];
                            stag_cur += hop_sgn * (stag_zz_sgn[static_cast<std::size_t>(v)] - stag_zz_sgn[static_cast<std::size_t>(u)]);

                            if (n_q > 0) {
                                if (n_wm > 0) {
                                    out.bin_noff_bond[g_bin * nbond_sz + static_cast<std::size_t>(b_id)] += 1.0;
                                    if (n_wm > 1) {
                                        off_k_list.push_back(k_nonid);
                                    }
                                }
                                for (int iq = 0; iq < n_q; ++iq) {
                                    const cd* qp = q_phases + static_cast<std::size_t>(iq * n_sites);
                                    const cd dmq = hop_sgn * (qp[v] - qp[u]);
                                    mq_cur[static_cast<std::size_t>(iq)] += dmq;
                                    if (n_wm > 1) {
                                        off_dmq_flat.push_back(dmq);
                                    }
                                }
                            }
                        }
                        ++k_nonid;
                    }

                    const double inv_n = 1.0 / static_cast<double>(n_ops);
                    const double inv_nn1 = 1.0 / (static_cast<double>(n_ops) * static_cast<double>(n_ops + 1));
                    out.bin_stag_eq[g_bin] += (stag_sq_sum * inv_n) * inv_ns;
                    out.bin_stag_chi[g_bin] += beta * ((stag_sum * stag_sum + stag_sq_sum) * inv_nn1) * inv_ns;
                    out.bin_j2[g_bin * 3 + 0] += jx * jx;
                    out.bin_j2[g_bin * 3 + 1] += jy * jy;
                    out.bin_j2[g_bin * 3 + 2] += jz * jz;

                    if (n_q > 0) {
                        for (int iq = 0; iq < n_q; ++iq) {
                            const std::size_t sq_idx = g_bin * nq_sz + static_cast<std::size_t>(iq);
                            out.bin_sq_eq[sq_idx] += (mq_sq_sum[static_cast<std::size_t>(iq)] * inv_n) * inv_ns;
                            if (n_wm > 0) {
                                const cd ms = mq_sum[static_cast<std::size_t>(iq)];
                                out.bin_mq_mean[sq_idx] += ms * inv_n;
                                out.bin_chi_iw[sq_idx * nwm_sz] +=
                                    beta * ((std::norm(ms) + mq_sq_sum[static_cast<std::size_t>(iq)]) * inv_nn1) * inv_ns;
                            }
                        }

                        if (n_wm > 1 && !off_k_list.empty()) {
                            const std::size_t n_off = off_k_list.size();
                            taus_all.resize(static_cast<std::size_t>(n_ops));
                            const int n_ts = std::max(1, tau_samples);
                            const double norm_m = 1.0 / (static_cast<double>(n_ts) * beta * static_cast<double>(n_sites));
                            for (int ts = 0; ts < n_ts; ++ts) {
                                for (int k = 0; k < n_ops; ++k) {
                                    taus_all[static_cast<std::size_t>(k)] = beta * rng.uniform01();
                                }
                                std::sort(taus_all.begin(), taus_all.end());
                                for (int m_i = 1; m_i < n_wm; ++m_i) {
                                    const double wv = wm_pos[static_cast<std::size_t>(m_i - 1)];
                                    const double iw2 = inv_wm2[static_cast<std::size_t>(m_i - 1)];
                                    std::fill(f_wq.begin(), f_wq.end(), cd(0.0, 0.0));
                                    for (std::size_t oi = 0; oi < n_off; ++oi) {
                                        const double wt = wv * taus_all[static_cast<std::size_t>(off_k_list[oi])];
                                        const cd ph(std::cos(wt), std::sin(wt));
                                        const cd* dmq_row = off_dmq_flat.data() + oi * nq_sz;
                                        for (int iq = 0; iq < n_q; ++iq) {
                                            f_wq[static_cast<std::size_t>(iq)] += ph * dmq_row[iq];
                                        }
                                    }
                                    for (int iq = 0; iq < n_q; ++iq) {
                                        const std::size_t base_i = (g_bin * nq_sz + static_cast<std::size_t>(iq)) * nwm_sz + static_cast<std::size_t>(m_i);
                                        out.bin_chi_iw[base_i] += std::norm(f_wq[static_cast<std::size_t>(iq)]) * iw2 * norm_m;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Normalize all bins owned by this chain by `1 / sweeps_per_bin`
            const double inv_sw = 1.0 / static_cast<double>(sweeps_per_bin);
            for (int lb = 0; lb < bins_per_chain; ++lb) {
                const std::size_t g_bin = ti * nb_sz + static_cast<std::size_t>(bin_start + lb);
                out.bin_n[g_bin] *= inv_sw;
                out.bin_n2[g_bin] *= inv_sw;
                out.bin_mz[g_bin] *= inv_sw;
                out.bin_mz2[g_bin] *= inv_sw;
                out.bin_stag_eq[g_bin] *= inv_sw;
                out.bin_stag_chi[g_bin] *= inv_sw;
                out.bin_perp_stag_chi[g_bin] *= inv_sw;
                out.bin_perp_unif_chi[g_bin] *= inv_sw;
                out.bin_j2[g_bin * 3 + 0] *= inv_sw;
                out.bin_j2[g_bin * 3 + 1] *= inv_sw;
                out.bin_j2[g_bin * 3 + 2] *= inv_sw;
                if (n_q > 0) {
                    for (std::size_t iq = 0; iq < nq_sz; ++iq) {
                        out.bin_sq_eq[g_bin * nq_sz + iq] *= inv_sw;
                        out.bin_perp_chi_q[g_bin * nq_sz + iq] *= inv_sw;
                        if (n_wm > 0) {
                            out.bin_mq_mean[g_bin * nq_sz + iq] *= inv_sw;
                            for (std::size_t m_i = 0; m_i < nwm_sz; ++m_i) {
                                out.bin_chi_iw[(g_bin * nq_sz + iq) * nwm_sz + m_i] *= inv_sw;
                            }
                        }
                    }
                    if (n_wm > 0) {
                        for (std::size_t b_id = 0; b_id < nbond_sz; ++b_id) {
                            out.bin_noff_bond[g_bin * nbond_sz + b_id] *= inv_sw;
                        }
                    }
                }
            }

            chain_cutoffs[task] = L_cut;
            chain_bounces[task] = tot_bounces;
            chain_steps[task] = tot_steps;
        }
    });

    for (std::size_t ti = 0; ti < n_t; ++ti) {
        int max_L = 0;
        int64_t b_sum = 0;
        int64_t s_sum = 0;
        for (int ci = 0; ci < chains_per_temp; ++ci) {
            const std::size_t task = ti * static_cast<std::size_t>(chains_per_temp) + static_cast<std::size_t>(ci);
            max_L = std::max(max_L, chain_cutoffs[task]);
            b_sum += chain_bounces[task];
            s_sum += chain_steps[task];
        }
        out.cutoff_L[ti] = max_L;
        out.bounce_rate[ti] = static_cast<double>(b_sum) / static_cast<double>(std::max<int64_t>(1, s_sum));
    }

    return out;
}

}  // namespace sse_qmc_detail
}  // namespace equipoise
