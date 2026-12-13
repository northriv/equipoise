// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

// ============================================================================
// C++20 + Eigen + kamestm / kamepoolalloc Classical O(3) Vector-Spin Monte Carlo
// (`classical_mc.py` <-> `classical_mc_eigen.hpp`)
//
// Accelerates general bilinear + quadratic classical O(3) vector-spin models:
//   H_cl({S_i}) = sum_{(u,v)} S_u^T J_{uv} S_v + sum_i S_i^T K_i S_i - sum_i h_{eff,i} . S_i
// (`|S_i| = S`) via:
//   1. Color-sublattice exact spherical Heatbath (overflow- & cancellation-safe
//      inverse CDF `1 + log1p(-v * (-expm1(-2*alpha))) / alpha`) + optional exact
//      Metropolis acceptance on single-ion quadratic anisotropy `S_i^T K_i S_i`.
//   2. `n_overrelaxation` color-sublattice microcanonical deterministic reflections
//      `S_i -> (2 (S_i . f_i) / |f_i|^2) f_i - S_i` (+ quadratic anisotropy Metropolis).
//   3. Barrier-free 1D causal-wavefront `kamestm` (`QmcLadderStmNode`) Parallel
//      Tempering with deterministic slot/sweep SplitMix64 PRNG streams and
//      `deterministic_swap_uniform(master_seed, epoch, bond)`, guaranteeing exact
//      detailed balance (`TV = 0`) and strict bitwise thread-count invariance
//      (`max |dE| == 0.0` across 1..N worker threads).
//   4. Self-consistent windowed Madras-Sokal FFT `tau_int`, Leave-One-Bin-Out
//      Jackknife uncertainties for `E/N`, `C_V`, and `chi_iso`, full `3x3` molar
//      susceptibility tensor `chi_{ab}(T)`, collinearity, 3-sublattice triangular
//      `uud` order parameter, and static structure factor `S(q; T)`.
// ============================================================================

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

namespace classical_mc_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMevToJ = 1.602176634e-22;
constexpr double kKbJPerK = 1.380649e-23;
constexpr double kNaPerMol = 6.02214076e23;
constexpr double kMubJPerT = 9.2740100783e-24;
constexpr double kKbMeVPerK = kKbJPerK / kMevToJ;
constexpr double kRGasJPerMolK = kNaPerMol * kKbJPerK;
constexpr double kChiIonMeVToEmuPerMol = kNaPerMol * (0.1 * (kMubJPerT * kMubJPerT) / kMevToJ);

using RowMatX3d = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Deterministic per-(temperature_slot, sweep) SplitMix64 stream ensuring strict
// schedule- & thread-count invariance across asynchronous wavefront PT workers.
struct ClassicalSplitMix64 {
    uint64_t state;

    ClassicalSplitMix64(uint64_t master_seed, int temp_slot, int sweep_idx) noexcept {
        uint64_t z = master_seed ^ 0xD1B54A32D192ED03ULL;
        z ^= static_cast<uint64_t>(temp_slot + 1) * 0x9E3779B97F4A7C15ULL;
        z ^= static_cast<uint64_t>(static_cast<int64_t>(sweep_idx) + 17LL) * 0xBF58476D1CE4E5B9ULL;
        state = z;
        (void)next_u64();
    }

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1) with 53-bit mantissa precision
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Strictly positive uniform in [1e-16, 1)
    double uniform_pos() noexcept {
        const double u = uniform01();
        return (u < 1.0e-16) ? 1.0e-16 : u;
    }
};

// In-place iterative radix-2 Cooley-Tukey FFT (`n` must be a power of 2).
inline void fft_radix2_inplace(std::vector<std::complex<double>>& a, bool inverse) noexcept {
    const size_t n = a.size();
    if (n <= 1) return;

    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * (2.0 * kPi) / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

// Madras-Sokal self-consistent windowed integrated autocorrelation time `tau_int >= 0.5`,
// matching `_integrated_autocorrelation_time` in `classical_mc.py` to machine precision.
inline double madras_sokal_tau_int(const double* series, int n) {
    if (n < 8) return 0.5;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += series[i];
    mean /= static_cast<double>(n);

    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = series[i] - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);
    if (var <= 1.0e-20) return 0.5;

    size_t n_fft = 1;
    while (n_fft < static_cast<size_t>(2 * n)) n_fft <<= 1;

    std::vector<std::complex<double>> buf(n_fft, std::complex<double>(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        buf[static_cast<size_t>(i)] = std::complex<double>(series[i] - mean, 0.0);
    }
    fft_radix2_inplace(buf, false);
    for (size_t i = 0; i < n_fft; ++i) {
        buf[i] = std::complex<double>(std::norm(buf[i]), 0.0);
    }
    fft_radix2_inplace(buf, true);

    const double norm_denom = static_cast<double>(n) * var;
    const int half_n = n / 2;
    double tau = 0.5;
    for (int lag = 1; lag < half_n; ++lag) {
        const double acf_lag = buf[static_cast<size_t>(lag)].real() / norm_denom;
        if (acf_lag <= 0.0) break;
        tau += acf_lag;
        if (static_cast<double>(lag) >= 6.0 * tau) break;
    }
    return std::max(0.5, tau);
}

inline double quad_form_3x3(const double* k9, const Eigen::Vector3d& s) noexcept {
    const double sx = s(0), sy = s(1), sz = s(2);
    const double kx = k9[0] * sx + k9[1] * sy + k9[2] * sz;
    const double ky = k9[3] * sx + k9[4] * sy + k9[5] * sz;
    const double kz = k9[6] * sx + k9[7] * sy + k9[8] * sz;
    return sx * kx + sy * ky + sz * kz;
}

struct ClassicalReplicaState : public QmcStmStateBase {
    RowMatX3d spins;
    double energy_meV = 0.0;
    bool energy_dirty = true;
    Eigen::VectorXd dummy_spec;

    explicit ClassicalReplicaState(int n_sites)
        : spins(RowMatX3d::Zero(n_sites, 3)), dummy_spec(1) {
        dummy_spec(0) = 0.0;
    }

    const Eigen::VectorXd& spectrum() const noexcept override { return dummy_spec; }
    int gs_hamming_distance() const noexcept override { return 0; }
};

struct ClassicalSlotMeasurements {
    Eigen::VectorXd e_samples;    // (n_meas) energy per site [meV]
    RowMatX3d mag_vec_samples;    // (n_meas, 3) M = sum_i g * S_i [mu_B]
    double m_par_sum = 0.0;
    double m_sq_sum = 0.0;
    double collin_sum = 0.0;
    double uud_sum = 0.0;
    Eigen::VectorXd sq_sum;       // (n_q)

    ClassicalSlotMeasurements(int n_meas, int n_q)
        : e_samples(Eigen::VectorXd::Zero(n_meas)),
          mag_vec_samples(RowMatX3d::Zero(n_meas, 3)),
          sq_sum(Eigen::VectorXd::Zero(std::max(0, n_q))) {}
};

}  // namespace classical_mc_detail

struct ClassicalSpinMcResultCpp {
    Eigen::VectorXd internal_energy_per_site_meV;
    Eigen::VectorXd internal_energy_per_site_err_meV;
    Eigen::VectorXd specific_heat_J_per_mol_K;
    Eigen::VectorXd specific_heat_err_J_per_mol_K;
    Eigen::VectorXd specific_heat_over_kB;
    Eigen::VectorXd magnetization_m_over_msat;
    Eigen::VectorXd magnetization_rms_over_msat;
    Eigen::MatrixXd chi_spin_tensor_flat_emu_per_mol;  // (n_T, 9) row-major 3x3
    Eigen::VectorXd chi_iso_emu_per_mol;
    Eigen::VectorXd chi_iso_err_emu_per_mol;
    Eigen::VectorXd swap_acceptance_rates;
    Eigen::VectorXd energy_tau_int_sweeps;
    Eigen::VectorXd collinearity_parameter;
    bool has_uud = false;
    Eigen::VectorXd triangular_uud_order;
    bool has_sq = false;
    Eigen::MatrixXd static_structure_factor_sq;  // (n_T, n_q)
    int64_t stm_commits = 0;
    double elapsed_s = 0.0;
};

inline ClassicalSpinMcResultCpp run_classical_spin_mc_cpp(
    int num_sites,
    double spin_length,
    const Eigen::Ref<const Eigen::VectorXi>& bond_u,
    const Eigen::Ref<const Eigen::VectorXi>& bond_v,
    const Eigen::Ref<const classical_mc_detail::RowMatXd>& bond_J_flat,
    const Eigen::Ref<const Eigen::VectorXi>& adj_offsets,
    const Eigen::Ref<const Eigen::VectorXi>& adj_nbr,
    const Eigen::Ref<const classical_mc_detail::RowMatXd>& adj_J_flat,
    const Eigen::Ref<const Eigen::VectorXi>& color_offsets,
    const Eigen::Ref<const Eigen::VectorXi>& color_sites,
    const Eigen::Ref<const classical_mc_detail::RowMatX3d>& eff_field_meV,
    bool has_onsite_anisotropy,
    const Eigen::Ref<const classical_mc_detail::RowMatXd>& onsite_K_flat,
    const Eigen::Ref<const Eigen::Matrix3d>& g_tensor,
    const Eigen::Ref<const Eigen::Vector3d>& b_hat,
    bool is_tri_3sub,
    const Eigen::Ref<const Eigen::VectorXi>& sublattice_labels,
    bool has_q_grid,
    const Eigen::Ref<const classical_mc_detail::RowMatXd>& q_cos,
    const Eigen::Ref<const classical_mc_detail::RowMatXd>& q_sin,
    const Eigen::Ref<const Eigen::VectorXd>& temperatures_sorted_K,
    int n_therm,
    int n_sweeps,
    int n_overrelaxation,
    int swap_interval,
    int n_jackknife_bins,
    uint64_t master_seed,
    bool use_stm_wavefront = true,
    int n_threads = 0) {
    using namespace classical_mc_detail;
    const auto t_start = std::chrono::steady_clock::now();

    if (num_sites <= 0) {
        throw std::invalid_argument("num_sites must be positive in run_classical_spin_mc_cpp");
    }
    const int n_t = static_cast<int>(temperatures_sorted_K.size());
    if (n_t <= 0) {
        throw std::invalid_argument("temperatures_sorted_K must be non-empty");
    }
    if (n_t > 1020) {
        throw std::invalid_argument("temperatures_sorted_K supports up to 1020 parallel-tempering replicas");
    }

    const int n_bonds = static_cast<int>(bond_u.size());
    const int n_colors = std::max(0, static_cast<int>(color_offsets.size()) - 1);
    const int n_q = has_q_grid ? static_cast<int>(q_cos.rows()) : 0;
    const int n_th = std::max(10, n_therm);
    const int n_ms = std::max(20, n_sweeps);
    const int n_or = std::max(0, n_overrelaxation);
    const int eff_chunk = std::max(1, swap_interval);
    const int total_sweeps = n_th + n_ms;

    Eigen::VectorXd betas(n_t);
    for (int k = 0; k < n_t; ++k) {
        if (temperatures_sorted_K(k) <= 0.0) {
            throw std::invalid_argument("All temperatures_K must be strictly positive");
        }
        betas(k) = 1.0 / (kKbMeVPerK * temperatures_sorted_K(k));
    }

    std::array<int, 3> tri_sub_counts{0, 0, 0};
    if (is_tri_3sub) {
        for (int i = 0; i < num_sites; ++i) {
            const int lbl = sublattice_labels(i);
            if (lbl >= 0 && lbl < 3) tri_sub_counts[static_cast<size_t>(lbl)] += 1;
        }
        if (tri_sub_counts[0] == 0 || tri_sub_counts[1] == 0 || tri_sub_counts[2] == 0) {
            is_tri_3sub = false;
        }
    }

    auto evaluate_total_energy = [&](const RowMatX3d& s_mat) noexcept -> double {
        double e_tot = 0.0;
        const double* s_ptr = s_mat.data();
        const double* jb_ptr = bond_J_flat.data();
        for (int b = 0; b < n_bonds; ++b) {
            const int u = bond_u(b);
            const int v = bond_v(b);
            const double su0 = s_ptr[3 * u + 0], su1 = s_ptr[3 * u + 1], su2 = s_ptr[3 * u + 2];
            const double sv0 = s_ptr[3 * v + 0], sv1 = s_ptr[3 * v + 1], sv2 = s_ptr[3 * v + 2];
            const double* j9 = jb_ptr + static_cast<size_t>(b) * 9;
            e_tot += su0 * (j9[0] * sv0 + j9[1] * sv1 + j9[2] * sv2) +
                     su1 * (j9[3] * sv0 + j9[4] * sv1 + j9[5] * sv2) +
                     su2 * (j9[6] * sv0 + j9[7] * sv1 + j9[8] * sv2);
        }
        const double* hf_ptr = eff_field_meV.data();
        for (int i = 0; i < 3 * num_sites; ++i) {
            e_tot -= s_ptr[i] * hf_ptr[i];
        }
        if (has_onsite_anisotropy) {
            const double* k_ptr = onsite_K_flat.data();
            for (int i = 0; i < num_sites; ++i) {
                const Eigen::Vector3d si(s_ptr[3 * i + 0], s_ptr[3 * i + 1], s_ptr[3 * i + 2]);
                e_tot += quad_form_3x3(k_ptr + static_cast<size_t>(i) * 9, si);
            }
        }
        return e_tot;
    };

    auto compute_local_field = [&](const RowMatX3d& s_mat, int site_i) noexcept -> Eigen::Vector3d {
        const double* s_ptr = s_mat.data();
        const double* ja_ptr = adj_J_flat.data();
        double fx = eff_field_meV(site_i, 0);
        double fy = eff_field_meV(site_i, 1);
        double fz = eff_field_meV(site_i, 2);
        const int e_beg = adj_offsets(site_i);
        const int e_end = adj_offsets(site_i + 1);
        for (int e = e_beg; e < e_end; ++e) {
            const int nb = adj_nbr(e);
            const double sx = s_ptr[3 * nb + 0];
            const double sy = s_ptr[3 * nb + 1];
            const double sz = s_ptr[3 * nb + 2];
            const double* j9 = ja_ptr + static_cast<size_t>(e) * 9;
            fx -= j9[0] * sx + j9[1] * sy + j9[2] * sz;
            fy -= j9[3] * sx + j9[4] * sy + j9[5] * sz;
            fz -= j9[6] * sx + j9[7] * sy + j9[8] * sz;
        }
        return Eigen::Vector3d(fx, fy, fz);
    };

    // Initialize R replicas uniformly on the sphere of radius `spin_length`
    std::vector<local_shared_ptr<ClassicalReplicaState>> states(static_cast<size_t>(n_t));
    std::vector<ClassicalSlotMeasurements> slot_meas;
    slot_meas.reserve(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        auto st = local_shared_ptr<ClassicalReplicaState>(new ClassicalReplicaState(num_sites));
        ClassicalSplitMix64 init_rng(master_seed, k, -1);
        for (int i = 0; i < num_sites; ++i) {
            const double z = 2.0 * init_rng.uniform01() - 1.0;
            const double phi = (2.0 * kPi) * init_rng.uniform01();
            const double r_xy = std::sqrt(std::max(0.0, 1.0 - z * z));
            st->spins(i, 0) = spin_length * r_xy * std::cos(phi);
            st->spins(i, 1) = spin_length * r_xy * std::sin(phi);
            st->spins(i, 2) = spin_length * z;
        }
        st->energy_meV = evaluate_total_energy(st->spins);
        st->energy_dirty = false;
        states[static_cast<size_t>(k)] = std::move(st);
        slot_meas.emplace_back(n_ms, n_q);
    }

    const double inv_n = 1.0 / static_cast<double>(num_sites);
    const double inv_ns = 1.0 / (static_cast<double>(num_sites) * spin_length);
    const double inv_ns_sq = inv_ns * inv_ns;
    const double collin_pref = 3.0 / (spin_length * spin_length);
    const double half_sqrt3 = 0.5 * std::sqrt(3.0);

    auto run_slot_chunk = [&](int k_idx,
                              ClassicalReplicaState& st,
                              int sw_base,
                              int sw_end,
                              RowMatX3d& tls_q_re,
                              RowMatX3d& tls_q_im) {
        const double beta = betas(k_idx);
        auto& meas = slot_meas[static_cast<size_t>(k_idx)];
        const double* k_ptr = has_onsite_anisotropy ? onsite_K_flat.data() : nullptr;

        for (int sw = sw_base; sw < sw_end; ++sw) {
            ClassicalSplitMix64 rng(master_seed, k_idx, sw);

            // 1. Color-sublattice spherical Heatbath sweep
            for (int c = 0; c < n_colors; ++c) {
                const int c_beg = color_offsets(c);
                const int c_end = color_offsets(c + 1);
                for (int ci = c_beg; ci < c_end; ++ci) {
                    const int site_i = color_sites(ci);
                    const Eigen::Vector3d f_i = compute_local_field(st.spins, site_i);
                    const double f_mag = f_i.norm();
                    const double alpha = (beta * spin_length) * f_mag;

                    const double v_unif = rng.uniform_pos();
                    const double u2 = rng.uniform01();
                    const double w = -std::expm1(-2.0 * alpha);
                    const double vw = std::min(1.0 - 1.0e-16, v_unif * w);
                    double z_cos = (alpha > 1.0e-9) ? (1.0 + std::log1p(-vw) / alpha) : (1.0 - 2.0 * v_unif);
                    z_cos = std::clamp(z_cos, -1.0, 1.0);
                    const double sin_th = std::sqrt(std::max(0.0, 1.0 - z_cos * z_cos));
                    const double phi = (2.0 * kPi) * u2;

                    const Eigen::Vector3d e3 =
                        (f_mag > 1.0e-14) ? (f_i / f_mag) : Eigen::Vector3d(0.0, 0.0, 1.0);
                    const Eigen::Vector3d ref =
                        (std::abs(e3(0)) >= 0.8) ? Eigen::Vector3d(0.0, 1.0, 0.0) : Eigen::Vector3d(1.0, 0.0, 0.0);
                    Eigen::Vector3d e1 = e3.cross(ref);
                    const double e1_nrm = e1.norm();
                    if (e1_nrm > 1.0e-15) {
                        e1 /= e1_nrm;
                    } else {
                        e1 = Eigen::Vector3d(1.0, 0.0, 0.0);
                    }
                    const Eigen::Vector3d e2 = e3.cross(e1);

                    const Eigen::Vector3d s_prop =
                        spin_length * ((sin_th * std::cos(phi)) * e1 + (sin_th * std::sin(phi)) * e2 + z_cos * e3);

                    if (!has_onsite_anisotropy) {
                        st.spins.row(site_i) = s_prop.transpose();
                    } else {
                        const Eigen::Vector3d s_old = st.spins.row(site_i).transpose();
                        const double* ki9 = k_ptr + static_cast<size_t>(site_i) * 9;
                        const double de_quad = quad_form_3x3(ki9, s_prop) - quad_form_3x3(ki9, s_old);
                        if (de_quad <= 0.0 || rng.uniform01() < std::exp(std::max(-700.0, -beta * de_quad))) {
                            st.spins.row(site_i) = s_prop.transpose();
                        }
                    }
                }
            }

            // 2. Color-sublattice microcanonical Overrelaxation sweeps
            for (int ir = 0; ir < n_or; ++ir) {
                for (int c = 0; c < n_colors; ++c) {
                    const int c_beg = color_offsets(c);
                    const int c_end = color_offsets(c + 1);
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        const int site_i = color_sites(ci);
                        const Eigen::Vector3d f_i = compute_local_field(st.spins, site_i);
                        const double f_norm_sq = f_i.squaredNorm();
                        if (f_norm_sq <= 1.0e-26) {
                            if (has_onsite_anisotropy) {
                                // Consume uniform draw so PRNG trajectory stays deterministic, though de_quad == 0 accepts
                                (void)rng.uniform01();
                            }
                            continue;
                        }
                        const Eigen::Vector3d s_old = st.spins.row(site_i).transpose();
                        const double scale = (2.0 * s_old.dot(f_i)) / f_norm_sq;
                        const Eigen::Vector3d s_ref = scale * f_i - s_old;
                        if (!has_onsite_anisotropy) {
                            st.spins.row(site_i) = s_ref.transpose();
                        } else {
                            const double* ki9 = k_ptr + static_cast<size_t>(site_i) * 9;
                            const double de_quad = quad_form_3x3(ki9, s_ref) - quad_form_3x3(ki9, s_old);
                            if (de_quad <= 0.0 || rng.uniform01() < std::exp(std::max(-700.0, -beta * de_quad))) {
                                st.spins.row(site_i) = s_ref.transpose();
                            }
                        }
                    }
                }
            }

            // 3. Periodic S^2 sphere re-projection to eliminate floating-point norm drift
            if (((sw + 1) & 31) == 0) {
                for (int i = 0; i < num_sites; ++i) {
                    const double nrm = st.spins.row(i).norm();
                    if (nrm > 1.0e-15) {
                        st.spins.row(i) *= (spin_length / nrm);
                    }
                }
            }
            st.energy_dirty = true;

            // 4. Post-thermalization measurement
            if (sw >= n_th) {
                const int m_idx = sw - n_th;
                st.energy_meV = evaluate_total_energy(st.spins);
                st.energy_dirty = false;
                meas.e_samples(m_idx) = st.energy_meV * inv_n;

                Eigen::Vector3d tot_s = Eigen::Vector3d::Zero();
                double sum_pb2 = 0.0;
                std::array<double, 3> tri_sum{0.0, 0.0, 0.0};
                const double bx = b_hat(0), by = b_hat(1), bz = b_hat(2);
                const double* s_ptr = st.spins.data();
                for (int i = 0; i < num_sites; ++i) {
                    const double sx = s_ptr[3 * i + 0];
                    const double sy = s_ptr[3 * i + 1];
                    const double sz = s_ptr[3 * i + 2];
                    tot_s(0) += sx;
                    tot_s(1) += sy;
                    tot_s(2) += sz;
                    const double pb = sx * bx + sy * by + sz * bz;
                    sum_pb2 += pb * pb;
                    if (is_tri_3sub) {
                        tri_sum[static_cast<size_t>(sublattice_labels(i))] += pb;
                    }
                }

                meas.m_par_sum += tot_s.dot(b_hat) * inv_ns;
                meas.m_sq_sum += tot_s.squaredNorm() * inv_ns_sq;
                meas.mag_vec_samples.row(m_idx) = (g_tensor * tot_s).transpose();
                meas.collin_sum += collin_pref * (sum_pb2 * inv_n) - 1.0;

                if (is_tri_3sub) {
                    const double m0 = tri_sum[0] / static_cast<double>(tri_sub_counts[0]);
                    const double m1 = tri_sum[1] / static_cast<double>(tri_sub_counts[1]);
                    const double m2 = tri_sum[2] / static_cast<double>(tri_sub_counts[2]);
                    const double re_k = m0 - 0.5 * (m1 + m2);
                    const double im_k = half_sqrt3 * (m1 - m2);
                    meas.uud_sum += std::hypot(re_k, im_k) / (2.0 * spin_length);
                }

                if (n_q > 0) {
                    tls_q_re.noalias() = q_cos * st.spins;
                    tls_q_im.noalias() = q_sin * st.spins;
                    meas.sq_sum.noalias() +=
                        (tls_q_re.rowwise().squaredNorm() + tls_q_im.rowwise().squaredNorm()) * inv_n;
                }
            }
        }

        if (st.energy_dirty) {
            st.energy_meV = evaluate_total_energy(st.spins);
            st.energy_dirty = false;
        }
    };

    Eigen::VectorXd swap_acc = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    Eigen::VectorXd swap_att = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    int64_t stm_commits = 0;
    const int num_epochs = (total_sweeps + eff_chunk - 1) / eff_chunk;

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
                pl.log_zf = -betas(k) * st.energy_meV;
                pl.swap_attempts = 0;
                pl.swap_accepts = 0;
                pl.gs_hamming = 0;
                pl.last_energy_per_spin = st.energy_meV * inv_n;
            });
            ++stm_commits;
        }

        auto run_h = current_thread_run_handle();
        if (run_h) {
            run_h->attach_qmc_ladder(n_t, betas.data(), num_sites, total_sweeps, eff_chunk, n_th, rep_nodes);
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
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const int n_workers = (n_threads > 0)
                                  ? std::min(n_t, n_threads)
                                  : std::min(n_t, static_cast<int>(std::min(hw, 24U)));

        auto worker_fn = [&]() {
            StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
            Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
            RowMatX3d tls_q_re(std::max(1, n_q), 3);
            RowMatX3d tls_q_im(std::max(1, n_q), 3);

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

                ClassicalReplicaState* st_ptr = nullptr;
                {
                    Shot shot(*rep_nodes[static_cast<size_t>(k_idx)]);
                    st_ptr = static_cast<ClassicalReplicaState*>(
                        shot[*rep_nodes[static_cast<size_t>(k_idx)]].state_handle.get()
                    );
                }

                run_slot_chunk(k_idx, *st_ptr, sw_base, sw_end, tls_q_re, tls_q_im);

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

                const double cur_ep = st_ptr->energy_meV * inv_n;
                rep_nodes[static_cast<size_t>(k_idx)]->iterate_commit([&](Tr& tr) {
                    auto& pl = tr[*rep_nodes[static_cast<size_t>(k_idx)]];
                    pl.log_zf = -betas(k_idx) * st_ptr->energy_meV;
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
                    const auto* sa_ptr = static_cast<const ClassicalReplicaState*>(pa.state_handle.get());
                    const auto* sb_ptr = static_cast<const ClassicalReplicaState*>(pb.state_handle.get());
                    const double d_sw = (betas(b) - betas(b + 1)) * (sa_ptr->energy_meV - sb_ptr->energy_meV);
                    pa.swap_attempts += 1;
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        local_shared_ptr<QmcStmStateBase> tmp = pa.state_handle;
                        pa.state_handle = pb.state_handle;
                        pb.state_handle = tmp;
                        pa.log_zf = -betas(b) * sb_ptr->energy_meV;
                        pb.log_zf = -betas(b + 1) * sa_ptr->energy_meV;
                        pa.last_energy_per_spin = sb_ptr->energy_meV * inv_n;
                        pb.last_energy_per_spin = sa_ptr->energy_meV * inv_n;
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
        // Synchronous single-thread ladder sharing the identical slot PRNG & swap stream!
        auto run_h = current_thread_run_handle();
        RowMatX3d tls_q_re(std::max(1, n_q), 3);
        RowMatX3d tls_q_im(std::max(1, n_q), 3);
        for (int epoch = 0; epoch < num_epochs; ++epoch) {
            if ((epoch & 7) == 0 && run_h) {
                run_h->check_or_throw_stopped();
            }
            const int sw_base = epoch * eff_chunk;
            const int sw_end = std::min(sw_base + eff_chunk, total_sweeps);
            for (int k = 0; k < n_t; ++k) {
                run_slot_chunk(k, *states[static_cast<size_t>(k)], sw_base, sw_end, tls_q_re, tls_q_im);
            }
            if (sw_end < total_sweeps && eff_chunk < total_sweeps && n_t > 1) {
                const int parity = epoch & 1;
                for (int b = parity; b + 1 < n_t; b += 2) {
                    const double ea = states[static_cast<size_t>(b)]->energy_meV;
                    const double eb = states[static_cast<size_t>(b + 1)]->energy_meV;
                    const double d_sw = (betas(b) - betas(b + 1)) * (ea - eb);
                    swap_att(b) += 1.0;
                    const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                    if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                        std::swap(states[static_cast<size_t>(b)], states[static_cast<size_t>(b + 1)]);
                        swap_acc(b) += 1.0;
                    }
                }
            }
        }
    }

    // Aggregate Jackknife observables, 3x3 susceptibility tensor, and Madras-Sokal tau_int
    ClassicalSpinMcResultCpp out;
    out.internal_energy_per_site_meV = Eigen::VectorXd::Zero(n_t);
    out.internal_energy_per_site_err_meV = Eigen::VectorXd::Zero(n_t);
    out.specific_heat_J_per_mol_K = Eigen::VectorXd::Zero(n_t);
    out.specific_heat_err_J_per_mol_K = Eigen::VectorXd::Zero(n_t);
    out.specific_heat_over_kB = Eigen::VectorXd::Zero(n_t);
    out.magnetization_m_over_msat = Eigen::VectorXd::Zero(n_t);
    out.magnetization_rms_over_msat = Eigen::VectorXd::Zero(n_t);
    out.chi_spin_tensor_flat_emu_per_mol = Eigen::MatrixXd::Zero(n_t, 9);
    out.chi_iso_emu_per_mol = Eigen::VectorXd::Zero(n_t);
    out.chi_iso_err_emu_per_mol = Eigen::VectorXd::Zero(n_t);
    out.swap_acceptance_rates = Eigen::VectorXd::Zero(std::max(0, n_t - 1));
    out.energy_tau_int_sweeps = Eigen::VectorXd::Zero(n_t);
    out.collinearity_parameter = Eigen::VectorXd::Zero(n_t);
    out.has_uud = is_tri_3sub;
    if (is_tri_3sub) {
        out.triangular_uud_order = Eigen::VectorXd::Zero(n_t);
    }
    out.has_sq = (n_q > 0);
    if (n_q > 0) {
        out.static_structure_factor_sq = Eigen::MatrixXd::Zero(n_t, n_q);
    }

    for (int b = 0; b + 1 < n_t; ++b) {
        out.swap_acceptance_rates(b) = (swap_att(b) > 0.0) ? (swap_acc(b) / swap_att(b)) : 0.0;
    }

    const int b_jk = std::max(2, std::min(n_jackknife_bins, n_ms / 2));
    const int bin_len = n_ms / b_jk;
    const double inv_ms = 1.0 / static_cast<double>(n_ms);
    const double jk_pref = static_cast<double>(b_jk - 1) / static_cast<double>(b_jk);

    for (int r = 0; r < n_t; ++r) {
        const auto& meas = slot_meas[static_cast<size_t>(r)];
        const double beta_r = betas(r);
        const Eigen::VectorXd& es = meas.e_samples;
        out.energy_tau_int_sweeps(r) = madras_sokal_tau_int(es.data(), n_ms);

        // Binned leave-one-out Jackknife for E/N and C_V/k_B
        Eigen::VectorXd e1_bins(b_jk);
        Eigen::VectorXd e2_bins(b_jk);
        for (int jb = 0; jb < b_jk; ++jb) {
            double s1 = 0.0, s2 = 0.0;
            const int off = jb * bin_len;
            for (int t = 0; t < bin_len; ++t) {
                const double v = es(off + t);
                s1 += v;
                s2 += v * v;
            }
            e1_bins(jb) = s1 / static_cast<double>(bin_len);
            e2_bins(jb) = s2 / static_cast<double>(bin_len);
        }
        const double e1_all = e1_bins.mean();
        const double e2_all = e2_bins.mean();
        double e_jk_sq = 0.0;
        double c_jk_sq = 0.0;
        const double c_kb_full =
            (beta_r * beta_r) * static_cast<double>(num_sites) * std::max(0.0, e2_all - e1_all * e1_all);
        for (int jb = 0; jb < b_jk; ++jb) {
            const double e1_j = (static_cast<double>(b_jk) * e1_all - e1_bins(jb)) / static_cast<double>(b_jk - 1);
            const double e2_j = (static_cast<double>(b_jk) * e2_all - e2_bins(jb)) / static_cast<double>(b_jk - 1);
            e_jk_sq += (e1_j - e1_all) * (e1_j - e1_all);
            const double c_j =
                (beta_r * beta_r) * static_cast<double>(num_sites) * std::max(0.0, e2_j - e1_j * e1_j);
            c_jk_sq += (c_j - c_kb_full) * (c_j - c_kb_full);
        }
        out.internal_energy_per_site_meV(r) = e1_all;
        out.internal_energy_per_site_err_meV(r) = std::sqrt(jk_pref * e_jk_sq);
        out.specific_heat_over_kB(r) = c_kb_full;
        out.specific_heat_J_per_mol_K(r) = kRGasJPerMolK * c_kb_full;
        out.specific_heat_err_J_per_mol_K(r) = kRGasJPerMolK * std::sqrt(jk_pref * c_jk_sq);

        // Full 3x3 molar magnetic susceptibility tensor & Jackknife error on chi_iso
        const RowMatX3d& mv = meas.mag_vec_samples;
        const Eigen::RowVector3d mv_mean = mv.colwise().mean();
        Eigen::Matrix3d cov_m = Eigen::Matrix3d::Zero();
        for (int m = 0; m < n_ms; ++m) {
            const Eigen::Vector3d dm = (mv.row(m) - mv_mean).transpose();
            cov_m.noalias() += dm * dm.transpose();
        }
        cov_m *= inv_ms;
        Eigen::Matrix3d chi_r = kChiIonMeVToEmuPerMol * (beta_r * inv_n) * cov_m;
        chi_r = 0.5 * (chi_r + chi_r.transpose());
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                out.chi_spin_tensor_flat_emu_per_mol(r, 3 * a + b) = chi_r(a, b);
            }
        }
        out.chi_iso_emu_per_mol(r) = chi_r.trace() / 3.0;

        RowMatX3d m1_b(b_jk, 3);
        Eigen::VectorXd m2_b(b_jk);
        for (int jb = 0; jb < b_jk; ++jb) {
            Eigen::RowVector3d s_vec = Eigen::RowVector3d::Zero();
            double s_norm2 = 0.0;
            const int off = jb * bin_len;
            for (int t = 0; t < bin_len; ++t) {
                const Eigen::RowVector3d row_t = mv.row(off + t);
                s_vec += row_t;
                s_norm2 += row_t.squaredNorm();
            }
            m1_b.row(jb) = s_vec / static_cast<double>(bin_len);
            m2_b(jb) = s_norm2 / static_cast<double>(bin_len);
        }
        const Eigen::RowVector3d m1_all = m1_b.colwise().mean();
        const double m2_all = m2_b.mean();
        const double iso_scale = kChiIonMeVToEmuPerMol * (beta_r / (3.0 * static_cast<double>(num_sites)));
        const double chi_iso_full = iso_scale * std::max(0.0, m2_all - m1_all.squaredNorm());
        double chi_jk_sq = 0.0;
        for (int jb = 0; jb < b_jk; ++jb) {
            const Eigen::RowVector3d m1_j =
                (static_cast<double>(b_jk) * m1_all - m1_b.row(jb)) / static_cast<double>(b_jk - 1);
            const double m2_j =
                (static_cast<double>(b_jk) * m2_all - m2_b(jb)) / static_cast<double>(b_jk - 1);
            const double chi_j = iso_scale * std::max(0.0, m2_j - m1_j.squaredNorm());
            chi_jk_sq += (chi_j - chi_iso_full) * (chi_j - chi_iso_full);
        }
        out.chi_iso_err_emu_per_mol(r) = std::sqrt(jk_pref * chi_jk_sq);

        out.magnetization_m_over_msat(r) = meas.m_par_sum * inv_ms;
        out.magnetization_rms_over_msat(r) = std::sqrt(std::max(0.0, meas.m_sq_sum * inv_ms));
        out.collinearity_parameter(r) = meas.collin_sum * inv_ms;
        if (is_tri_3sub) {
            out.triangular_uud_order(r) = meas.uud_sum * inv_ms;
        }
        if (n_q > 0) {
            out.static_structure_factor_sq.row(r) = (meas.sq_sum * inv_ms).transpose();
        }
    }

    out.stm_commits = stm_commits;
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

}  // namespace equipoise
