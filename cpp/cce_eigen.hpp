// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// cce_eigen.hpp — Multi-core C++20 + Eigen + kamepoolalloc Cluster-Correlation Expansion
// (`CCE-1`, `CCE-2`, `CCE-3`, and `CCE-4`) Hahn-Echo `T_2` Coherence Engine (`F19`):
//   - Evaluates exact unpolarized-bath Hahn-echo (`pi/2 - tau - pi - tau`, `t = 2 tau`) cluster
//     coherence `L_C(2 tau) = (1/D) Tr[U_alpha^dag(tau) U_beta^dag(tau) U_alpha(tau) U_beta(tau)]`
//     for arbitrary nuclear spin `I >= 1/2` (including `I >= 1` axial nuclear electric-quadrupole
//     couplings `C_Q = e^2 q Q / h` for `14N`, `11B`, `10B`, etc.) using L1/L2-resident `D x D`
//     eigenbasis projections (`O(D N_t)` phase evaluations, zero `D x D x N_t` heap tensors).
//   - Recursive irreducible cluster factorization (`CCE-1`, `CCE-2`, `CCE-3`, `CCE-4`) with
//     `pyCCE`-compatible low-field ESEEM node stabilization (`|denom| > 1e-4`, unit-disk clamp).
//   - Dynamic work-stealing across realizations and 2/3/4-spin clusters via `parallel_for_std_threads`
//     with cooperative `StmRunHandleCpp` cancellation (`stop_job`).
#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

namespace cce_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMu0Over4Pi = 1.0e-7;
constexpr double kPlanckHJS = 6.62607015e-34;
constexpr double kBohrMagnetonJPerT = 9.2740100783e-24;
constexpr double kHyperfineDipHzA3PerGeGamma = kMu0Over4Pi * kBohrMagnetonJPerT * 1.0e6 / 1.0e-30;
constexpr double kNucDipHzA3PerGamma2 = kMu0Over4Pi * kPlanckHJS * 1.0e12 / 1.0e-30;

using cd = std::complex<double>;

struct SpinOps {
    int two_i = 1;
    int dim = 2;
    Eigen::MatrixXcd ix;
    Eigen::MatrixXcd iy;
    Eigen::MatrixXcd iz;
    Eigen::MatrixXcd eye;
};

// Standard Condon-Shortley descending `m = +S, S-1, ..., -S` matrices matching `single_ion.spin_matrices`.
inline SpinOps build_spin_ops(int two_i) {
    if (two_i < 0) throw std::invalid_argument("two_i must be >= 0");
    SpinOps out;
    out.two_i = two_i;
    out.dim = two_i + 1;
    const int d = out.dim;
    const double s_val = 0.5 * static_cast<double>(two_i);
    out.iz = Eigen::MatrixXcd::Zero(d, d);
    Eigen::MatrixXcd sp = Eigen::MatrixXcd::Zero(d, d);
    for (int idx = 0; idx < d; ++idx) {
        const double m = s_val - static_cast<double>(idx);
        out.iz(idx, idx) = cd(m, 0.0);
        if (idx > 0) {
            sp(idx - 1, idx) = cd(std::sqrt(std::max(0.0, s_val * (s_val + 1.0) - m * (m + 1.0))), 0.0);
        }
    }
    const Eigen::MatrixXcd sm = sp.adjoint();
    out.ix = 0.5 * (sp + sm);
    out.iy = cd(0.0, -0.5) * (sp - sm);
    out.eye = Eigen::MatrixXcd::Identity(d, d);
    return out;
}

inline Eigen::Matrix3d hyperfine_dipole_tensor_Hz(
    const Eigen::Vector3d& pos_A,
    double gamma_MHz_per_T,
    double g_electron
) noexcept {
    const double r = std::max(1.0e-9, pos_A.norm());
    const Eigen::Vector3d rh = pos_A / r;
    const double pref = kHyperfineDipHzA3PerGeGamma * g_electron * gamma_MHz_per_T / (r * r * r);
    return pref * (3.0 * (rh * rh.transpose()) - Eigen::Matrix3d::Identity());
}

inline Eigen::Matrix3d nuclear_dipole_tensor_Hz(
    const Eigen::Vector3d& dr_A,
    double g1_MHz_per_T,
    double g2_MHz_per_T
) noexcept {
    const double r = std::max(1.0e-9, dr_A.norm());
    const Eigen::Vector3d rh = dr_A / r;
    const double pref = kNucDipHzA3PerGamma2 * g1_MHz_per_T * g2_MHz_per_T / (r * r * r);
    return pref * (Eigen::Matrix3d::Identity() - 3.0 * (rh * rh.transpose()));
}

inline Eigen::MatrixXcd kron2(const Eigen::MatrixXcd& a, const Eigen::MatrixXcd& b) {
    const int ra = static_cast<int>(a.rows());
    const int ca = static_cast<int>(a.cols());
    const int rb = static_cast<int>(b.rows());
    const int cb = static_cast<int>(b.cols());
    Eigen::MatrixXcd out(ra * rb, ca * cb);
    for (int j = 0; j < ca; ++j) {
        for (int i = 0; i < ra; ++i) {
            out.block(i * rb, j * cb, rb, cb) = a(i, j) * b;
        }
    }
    return out;
}

inline Eigen::MatrixXcd kron3(const Eigen::MatrixXcd& a, const Eigen::MatrixXcd& b, const Eigen::MatrixXcd& c) {
    return kron2(kron2(a, b), c);
}

inline Eigen::MatrixXcd kron4(
    const Eigen::MatrixXcd& a,
    const Eigen::MatrixXcd& b,
    const Eigen::MatrixXcd& c,
    const Eigen::MatrixXcd& d
) {
    return kron2(kron2(a, b), kron2(c, d));
}

// Evaluates `L_C(2 tau)` for a single `D x D` cluster across `n_t` echo half-times `tau_s`:
//   `W = V_a^dag V_b`, `P(tau) = W^dag diag(e^{-i 2 pi lam_a tau}) W`,
//   `L_C(2 tau) = (1/D) sum_{l, k} |P_{lk}(tau)|^2 u_l u_k^*` where `u_l = e^{+i 2 pi lam_b[l] tau}`.
inline void hahn_echo_cluster_trace(
    const Eigen::MatrixXcd& h_alpha_Hz,
    const Eigen::MatrixXcd& h_beta_Hz,
    const double* tau_s,
    int n_t,
    cd* out_l,
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd>& eig_a,
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd>& eig_b,
    Eigen::MatrixXcd& w_ov,
    Eigen::MatrixXcd& wp_tmp,
    Eigen::MatrixXcd& p_mat,
    Eigen::VectorXcd& ph_a,
    Eigen::VectorXcd& u_b
) {
    const int d = static_cast<int>(h_alpha_Hz.rows());
    const Eigen::MatrixXcd ha = 0.5 * (h_alpha_Hz + h_alpha_Hz.adjoint());
    const Eigen::MatrixXcd hb = 0.5 * (h_beta_Hz + h_beta_Hz.adjoint());
    eig_a.compute(ha);
    eig_b.compute(hb);
    const Eigen::VectorXd& lam_a = eig_a.eigenvalues();
    const Eigen::VectorXd& lam_b = eig_b.eigenvalues();
    w_ov.noalias() = eig_a.eigenvectors().adjoint() * eig_b.eigenvectors();
    wp_tmp.resize(d, d);
    p_mat.resize(d, d);
    ph_a.resize(d);
    u_b.resize(d);

    const double inv_d = 1.0 / static_cast<double>(d);
    for (int t = 0; t < n_t; ++t) {
        const double two_pi_tau = (2.0 * kPi) * tau_s[t];
        if (two_pi_tau == 0.0) {
            out_l[t] = cd(1.0, 0.0);
            continue;
        }
        for (int i = 0; i < d; ++i) {
            const double th_a = -lam_a(i) * two_pi_tau;
            ph_a(i) = cd(std::cos(th_a), std::sin(th_a));
            const double th_b = lam_b(i) * two_pi_tau;
            u_b(i) = cd(std::cos(th_b), std::sin(th_b));
        }
        wp_tmp.noalias() = ph_a.asDiagonal() * w_ov;
        p_mat.noalias() = w_ov.adjoint() * wp_tmp;

        cd acc(0.0, 0.0);
        for (int k = 0; k < d; ++k) {
            const cd uk_conj = std::conj(u_b(k));
            cd col_sum(0.0, 0.0);
            for (int l = 0; l < d; ++l) {
                col_sum += std::norm(p_mat(l, k)) * u_b(l);
            }
            acc += col_sum * uk_conj;
        }
        out_l[t] = acc * inv_d;
    }
}

inline void stabilize_irreducible_factor_inplace(const cd* l_raw, const cd* denom, int n_t, cd* tilde_out) noexcept {
    for (int t = 0; t < n_t; ++t) {
        const cd dn = denom[t];
        const double dn_abs = std::abs(dn);
        if (!std::isfinite(dn_abs) || dn_abs <= 1.0e-12) {
            tilde_out[t] = cd(1.0, 0.0);
        } else {
            const cd ratio = l_raw[t] / dn;
            if (!std::isfinite(ratio.real()) || !std::isfinite(ratio.imag())) {
                tilde_out[t] = cd(1.0, 0.0);
            } else {
                tilde_out[t] = ratio;
            }
        }
    }
}

}  // namespace cce_detail

struct CceBathInputCpp {
    int n_spins = 0;
    std::vector<Eigen::Vector3d> pos_A;
    std::vector<int> two_spins;
    std::vector<double> gammas_MHz_per_T;
    std::vector<double> cq_MHz;
    std::vector<int> override_indices;
    std::vector<Eigen::Matrix3d> override_a_Hz;
};

struct CceRealizationResultCpp {
    int n_nuclear_spins = 0;
    int n_pairs = 0;
    int n_triples = 0;
    int n_quads = 0;
    std::vector<std::complex<double>> coherence_cce1;
    std::vector<std::complex<double>> coherence_cce2;
    std::vector<std::complex<double>> coherence_cce3;
    std::vector<std::complex<double>> coherence_cce4;
    std::vector<std::complex<double>> coherence;
};

inline CceRealizationResultCpp evaluate_cce_single_bath_cpp(
    const CceBathInputCpp& bath,
    const double* tau_s,
    int n_t,
    int order,
    double pair_cutoff_A,
    double triple_cutoff_A,
    double quad_cutoff_A,
    int max_pairs,
    int max_triples,
    int max_quads,
    double m_alpha,
    double m_beta,
    double g_electron,
    const Eigen::Vector3d& z_e_in,
    const Eigen::Vector3d& b_ext_T,
    const Eigen::Vector3d& quad_axis_in,
    bool parallelize_clusters
) {
    using cd = cce_detail::cd;
    CceRealizationResultCpp res;
    res.n_nuclear_spins = bath.n_spins;
    res.coherence_cce1.assign(static_cast<std::size_t>(n_t), cd(1.0, 0.0));
    res.coherence_cce2.assign(static_cast<std::size_t>(n_t), cd(1.0, 0.0));
    res.coherence_cce3.assign(static_cast<std::size_t>(n_t), cd(1.0, 0.0));
    res.coherence_cce4.assign(static_cast<std::size_t>(n_t), cd(1.0, 0.0));
    res.coherence.assign(static_cast<std::size_t>(n_t), cd(1.0, 0.0));

    const int n_spins = bath.n_spins;
    if (n_spins <= 0 || n_t <= 0) {
        return res;
    }

    const Eigen::Vector3d z_e = z_e_in / std::max(1.0e-15, z_e_in.norm());
    const Eigen::Vector3d q_ax = quad_axis_in / std::max(1.0e-15, quad_axis_in.norm());

    // Cache SpinOps for distinct `two_i` values in this bath
    std::map<int, cce_detail::SpinOps> spin_cache;
    for (int n = 0; n < n_spins; ++n) {
        const int ti = bath.two_spins[static_cast<std::size_t>(n)];
        if (spin_cache.find(ti) == spin_cache.end()) {
            spin_cache.emplace(ti, cce_detail::build_spin_ops(ti));
        }
    }

    // Build hyperfine tensors + optional custom site overrides and 1-spin Hamiltonians
    std::vector<Eigen::Matrix3d> a_tensors(static_cast<std::size_t>(n_spins));
    for (int n = 0; n < n_spins; ++n) {
        a_tensors[static_cast<std::size_t>(n)] = cce_detail::hyperfine_dipole_tensor_Hz(
            bath.pos_A[static_cast<std::size_t>(n)],
            bath.gammas_MHz_per_T[static_cast<std::size_t>(n)],
            g_electron
        );
    }
    for (std::size_t k = 0; k < bath.override_indices.size(); ++k) {
        const int idx = bath.override_indices[k];
        if (idx >= 0 && idx < n_spins) {
            a_tensors[static_cast<std::size_t>(idx)] = bath.override_a_Hz[k];
        }
    }

    std::vector<Eigen::MatrixXcd> h1_alpha(static_cast<std::size_t>(n_spins));
    std::vector<Eigen::MatrixXcd> h1_beta(static_cast<std::size_t>(n_spins));
    for (int n = 0; n < n_spins; ++n) {
        const int ti = bath.two_spins[static_cast<std::size_t>(n)];
        const auto& ops = spin_cache.at(ti);
        const double i_val = 0.5 * static_cast<double>(ti);
        const double cq_mhz = bath.cq_MHz[static_cast<std::size_t>(n)];
        Eigen::MatrixXcd hq = Eigen::MatrixXcd::Zero(ops.dim, ops.dim);
        if (std::abs(cq_mhz) > 0.0 && i_val >= 1.0 - 1.0e-9) {
            const Eigen::MatrixXcd iq = q_ax.x() * ops.ix + q_ax.y() * ops.iy + q_ax.z() * ops.iz;
            const double nu_q_pref_Hz = (cq_mhz * 1.0e6) / (4.0 * i_val * (2.0 * i_val - 1.0));
            hq = nu_q_pref_Hz * (3.0 * (iq * iq) - (i_val * (i_val + 1.0)) * ops.eye);
        }
        const Eigen::Vector3d a_vec = a_tensors[static_cast<std::size_t>(n)].transpose() * z_e;
        const Eigen::Vector3d zeeman = -(bath.gammas_MHz_per_T[static_cast<std::size_t>(n)] * 1.0e6) * b_ext_T;
        const Eigen::Vector3d fa = zeeman + m_alpha * a_vec;
        const Eigen::Vector3d fb = zeeman + m_beta * a_vec;
        h1_alpha[static_cast<std::size_t>(n)] = fa.x() * ops.ix + fa.y() * ops.iy + fa.z() * ops.iz + hq;
        h1_beta[static_cast<std::size_t>(n)] = fb.x() * ops.ix + fb.y() * ops.iy + fb.z() * ops.iz + hq;
    }

    // ---- CCE-1 ----
    std::vector<cd> l1_each(static_cast<std::size_t>(n_spins * n_t), cd(1.0, 0.0));
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> ea, eb;
        Eigen::MatrixXcd w_ov, wp_tmp, p_mat;
        Eigen::VectorXcd ph_a, u_b;
        for (int n = 0; n < n_spins; ++n) {
            cce_detail::hahn_echo_cluster_trace(
                h1_alpha[static_cast<std::size_t>(n)],
                h1_beta[static_cast<std::size_t>(n)],
                tau_s, n_t,
                l1_each.data() + static_cast<std::size_t>(n * n_t),
                ea, eb, w_ov, wp_tmp, p_mat, ph_a, u_b
            );
        }
    }
    for (int t = 0; t < n_t; ++t) {
        cd prod(1.0, 0.0);
        for (int n = 0; n < n_spins; ++n) {
            prod *= l1_each[static_cast<std::size_t>(n * n_t + t)];
        }
        res.coherence_cce1[static_cast<std::size_t>(t)] = prod;
    }
    res.coherence_cce2 = res.coherence_cce1;
    res.coherence_cce3 = res.coherence_cce1;
    res.coherence_cce4 = res.coherence_cce1;
    res.coherence = res.coherence_cce1;
    if (order <= 1 || n_spins < 2) {
        return res;
    }

    // ---- CCE-2 ----
    struct PairEdge {
        int i = 0;
        int j = 0;
        double dist = 0.0;
    };
    std::vector<PairEdge> pairs;
    pairs.reserve(static_cast<std::size_t>(std::min(n_spins * 16, n_spins * (n_spins - 1) / 2)));
    for (int i = 0; i < n_spins; ++i) {
        for (int j = i + 1; j < n_spins; ++j) {
            const double d = (bath.pos_A[static_cast<std::size_t>(j)] - bath.pos_A[static_cast<std::size_t>(i)]).norm();
            if (d > 1.0e-6 && d <= pair_cutoff_A) {
                pairs.push_back(PairEdge{i, j, d});
            }
        }
    }
    if (max_pairs > 0 && static_cast<int>(pairs.size()) > max_pairs) {
        std::stable_sort(pairs.begin(), pairs.end(), [](const PairEdge& a, const PairEdge& b) {
            return a.dist < b.dist;
        });
        pairs.resize(static_cast<std::size_t>(max_pairs));
    }
    const int n_pairs = static_cast<int>(pairs.size());
    res.n_pairs = n_pairs;
    if (n_pairs == 0) {
        return res;
    }

    std::vector<cd> tilde_l2(static_cast<std::size_t>(n_pairs * n_t), cd(1.0, 0.0));
    auto eval_pair_range = [&](std::size_t p_idx) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> ea, eb;
        Eigen::MatrixXcd w_ov, wp_tmp, p_mat;
        Eigen::VectorXcd ph_a, u_b;
        std::vector<cd> l2_raw(static_cast<std::size_t>(n_t));
        std::vector<cd> denom(static_cast<std::size_t>(n_t));

        const int i = pairs[p_idx].i;
        const int j = pairs[p_idx].j;
        const auto& oi = spin_cache.at(bath.two_spins[static_cast<std::size_t>(i)]);
        const auto& oj = spin_cache.at(bath.two_spins[static_cast<std::size_t>(j)]);
        const Eigen::Matrix3d d_ij = cce_detail::nuclear_dipole_tensor_Hz(
            bath.pos_A[static_cast<std::size_t>(j)] - bath.pos_A[static_cast<std::size_t>(i)],
            bath.gammas_MHz_per_T[static_cast<std::size_t>(i)],
            bath.gammas_MHz_per_T[static_cast<std::size_t>(j)]
        );
        const std::array<const Eigen::MatrixXcd*, 3> si = {&oi.ix, &oi.iy, &oi.iz};
        const std::array<const Eigen::MatrixXcd*, 3> sj = {&oj.ix, &oj.iy, &oj.iz};

        Eigen::MatrixXcd h_dip = Eigen::MatrixXcd::Zero(oi.dim * oj.dim, oi.dim * oj.dim);
        for (int u = 0; u < 3; ++u) {
            for (int v = 0; v < 3; ++v) {
                const double dv = d_ij(u, v);
                if (std::abs(dv) > 1.0e-15) {
                    h_dip.noalias() += dv * cce_detail::kron2(*si[u], *sj[v]);
                }
            }
        }
        const Eigen::MatrixXcd ha =
            cce_detail::kron2(h1_alpha[static_cast<std::size_t>(i)], oj.eye)
            + cce_detail::kron2(oi.eye, h1_alpha[static_cast<std::size_t>(j)])
            + h_dip;
        const Eigen::MatrixXcd hb =
            cce_detail::kron2(h1_beta[static_cast<std::size_t>(i)], oj.eye)
            + cce_detail::kron2(oi.eye, h1_beta[static_cast<std::size_t>(j)])
            + h_dip;

        cce_detail::hahn_echo_cluster_trace(ha, hb, tau_s, n_t, l2_raw.data(), ea, eb, w_ov, wp_tmp, p_mat, ph_a, u_b);
        const cd* li = l1_each.data() + static_cast<std::size_t>(i * n_t);
        const cd* lj = l1_each.data() + static_cast<std::size_t>(j * n_t);
        for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] = li[t] * lj[t];
        cce_detail::stabilize_irreducible_factor_inplace(
            l2_raw.data(), denom.data(), n_t, tilde_l2.data() + p_idx * static_cast<std::size_t>(n_t)
        );
    };

    if (parallelize_clusters && n_pairs >= 16) {
        parallel_for_std_threads(static_cast<std::size_t>(n_pairs), [&](std::size_t p_idx) {
            if (tls_stop_requested()) return;
            eval_pair_range(p_idx);
        });
    } else {
        for (std::size_t p_idx = 0; p_idx < static_cast<std::size_t>(n_pairs); ++p_idx) {
            eval_pair_range(p_idx);
        }
    }

    for (int t = 0; t < n_t; ++t) {
        cd prod = res.coherence_cce1[static_cast<std::size_t>(t)];
        for (int p = 0; p < n_pairs; ++p) {
            prod *= tilde_l2[static_cast<std::size_t>(p * n_t + t)];
        }
        res.coherence_cce2[static_cast<std::size_t>(t)] = prod;
    }
    res.coherence_cce3 = res.coherence_cce2;
    res.coherence_cce4 = res.coherence_cce2;
    res.coherence = res.coherence_cce2;
    if (order <= 2 || n_spins < 3) {
        return res;
    }

    // ---- CCE-3 ----
    std::map<std::pair<int, int>, int> pair_lookup;
    std::vector<std::vector<int>> adj3(static_cast<std::size_t>(n_spins));
    for (int p = 0; p < n_pairs; ++p) {
        const int ia = pairs[static_cast<std::size_t>(p)].i;
        const int ib = pairs[static_cast<std::size_t>(p)].j;
        pair_lookup.emplace(std::make_pair(ia, ib), p);
        if (pairs[static_cast<std::size_t>(p)].dist <= triple_cutoff_A) {
            adj3[static_cast<std::size_t>(ia)].push_back(ib);
            adj3[static_cast<std::size_t>(ib)].push_back(ia);
        }
    }
    for (auto& nb : adj3) std::sort(nb.begin(), nb.end());

    std::vector<std::array<int, 3>> triples;
    for (int c = 0; c < n_spins; ++c) {
        const auto& nbs = adj3[static_cast<std::size_t>(c)];
        for (std::size_t a = 0; a < nbs.size(); ++a) {
            for (std::size_t b = a + 1; b < nbs.size(); ++b) {
                std::array<int, 3> tri = {c, nbs[a], nbs[b]};
                std::sort(tri.begin(), tri.end());
                triples.push_back(tri);
            }
        }
    }
    std::sort(triples.begin(), triples.end());
    triples.erase(std::unique(triples.begin(), triples.end()), triples.end());
    if (max_triples > 0 && static_cast<int>(triples.size()) > max_triples) {
        auto perim = [&](const std::array<int, 3>& t) {
            const auto& r0 = bath.pos_A[static_cast<std::size_t>(t[0])];
            const auto& r1 = bath.pos_A[static_cast<std::size_t>(t[1])];
            const auto& r2 = bath.pos_A[static_cast<std::size_t>(t[2])];
            return (r1 - r0).norm() + (r2 - r1).norm() + (r2 - r0).norm();
        };
        std::stable_sort(triples.begin(), triples.end(), [&](const auto& a, const auto& b) {
            return perim(a) < perim(b);
        });
        triples.resize(static_cast<std::size_t>(max_triples));
    }

    const int n_triples = static_cast<int>(triples.size());
    res.n_triples = n_triples;
    std::vector<cd> tilde_l3(static_cast<std::size_t>(std::max(1, n_triples) * n_t), cd(1.0, 0.0));

    auto eval_single_triple = [&](const std::array<int, 3>& tri, cd* out_tilde3) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> ea, eb;
        Eigen::MatrixXcd w_ov, wp_tmp, p_mat;
        Eigen::VectorXcd ph_a, u_b;
        std::vector<cd> l3_raw(static_cast<std::size_t>(n_t));
        std::vector<cd> denom(static_cast<std::size_t>(n_t));

        const int i = tri[0], j = tri[1], k = tri[2];
        const auto& oi = spin_cache.at(bath.two_spins[static_cast<std::size_t>(i)]);
        const auto& oj = spin_cache.at(bath.two_spins[static_cast<std::size_t>(j)]);
        const auto& ok = spin_cache.at(bath.two_spins[static_cast<std::size_t>(k)]);

        Eigen::MatrixXcd ha3 =
            cce_detail::kron3(h1_alpha[static_cast<std::size_t>(i)], oj.eye, ok.eye)
            + cce_detail::kron3(oi.eye, h1_alpha[static_cast<std::size_t>(j)], ok.eye)
            + cce_detail::kron3(oi.eye, oj.eye, h1_alpha[static_cast<std::size_t>(k)]);
        Eigen::MatrixXcd hb3 =
            cce_detail::kron3(h1_beta[static_cast<std::size_t>(i)], oj.eye, ok.eye)
            + cce_detail::kron3(oi.eye, h1_beta[static_cast<std::size_t>(j)], ok.eye)
            + cce_detail::kron3(oi.eye, oj.eye, h1_beta[static_cast<std::size_t>(k)]);

        const std::array<std::tuple<int, int, int>, 3> slots = {{{i, j, 0}, {i, k, 1}, {j, k, 2}}};
        for (const auto& [u_idx, v_idx, slot] : slots) {
            const Eigen::Matrix3d d_uv = cce_detail::nuclear_dipole_tensor_Hz(
                bath.pos_A[static_cast<std::size_t>(v_idx)] - bath.pos_A[static_cast<std::size_t>(u_idx)],
                bath.gammas_MHz_per_T[static_cast<std::size_t>(u_idx)],
                bath.gammas_MHz_per_T[static_cast<std::size_t>(v_idx)]
            );
            const auto& ou = spin_cache.at(bath.two_spins[static_cast<std::size_t>(u_idx)]);
            const auto& ov = spin_cache.at(bath.two_spins[static_cast<std::size_t>(v_idx)]);
            const std::array<const Eigen::MatrixXcd*, 3> su = {&ou.ix, &ou.iy, &ou.iz};
            const std::array<const Eigen::MatrixXcd*, 3> sv = {&ov.ix, &ov.iy, &ov.iz};
            for (int ac = 0; ac < 3; ++ac) {
                for (int bc = 0; bc < 3; ++bc) {
                    const double val_d = d_uv(ac, bc);
                    if (std::abs(val_d) <= 1.0e-12) continue;
                    Eigen::MatrixXcd term;
                    if (slot == 0) term = cce_detail::kron3(*su[ac], *sv[bc], ok.eye);
                    else if (slot == 1) term = cce_detail::kron3(*su[ac], oj.eye, *sv[bc]);
                    else term = cce_detail::kron3(oi.eye, *su[ac], *sv[bc]);
                    ha3.noalias() += val_d * term;
                    hb3.noalias() += val_d * term;
                }
            }
        }

        cce_detail::hahn_echo_cluster_trace(ha3, hb3, tau_s, n_t, l3_raw.data(), ea, eb, w_ov, wp_tmp, p_mat, ph_a, u_b);
        const cd* li = l1_each.data() + static_cast<std::size_t>(i * n_t);
        const cd* lj = l1_each.data() + static_cast<std::size_t>(j * n_t);
        const cd* lk = l1_each.data() + static_cast<std::size_t>(k * n_t);
        for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] = li[t] * lj[t] * lk[t];
        for (const auto& pr : {std::make_pair(i, j), std::make_pair(i, k), std::make_pair(j, k)}) {
            auto it = pair_lookup.find(pr);
            if (it != pair_lookup.end()) {
                const cd* tl2 = tilde_l2.data() + static_cast<std::size_t>(it->second * n_t);
                for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] *= tl2[t];
            }
        }
        cce_detail::stabilize_irreducible_factor_inplace(l3_raw.data(), denom.data(), n_t, out_tilde3);
    };

    if (n_triples > 0) {
        if (parallelize_clusters && n_triples >= 4) {
            parallel_for_std_threads(static_cast<std::size_t>(n_triples), [&](std::size_t t_idx) {
                if (tls_stop_requested()) return;
                eval_single_triple(triples[t_idx], tilde_l3.data() + t_idx * static_cast<std::size_t>(n_t));
            });
        } else {
            for (std::size_t t_idx = 0; t_idx < static_cast<std::size_t>(n_triples); ++t_idx) {
                eval_single_triple(triples[t_idx], tilde_l3.data() + t_idx * static_cast<std::size_t>(n_t));
            }
        }
        for (int t = 0; t < n_t; ++t) {
            cd prod = res.coherence_cce2[static_cast<std::size_t>(t)];
            for (int tr = 0; tr < n_triples; ++tr) {
                prod *= tilde_l3[static_cast<std::size_t>(tr * n_t + t)];
            }
            res.coherence_cce3[static_cast<std::size_t>(t)] = prod;
        }
    }
    res.coherence_cce4 = res.coherence_cce3;
    res.coherence = res.coherence_cce3;
    if (order <= 3 || n_spins < 4) {
        return res;
    }

    // ---- CCE-4: connected 4-spin clusters within `quad_cutoff_A` ----
    std::vector<std::vector<int>> adj4(static_cast<std::size_t>(n_spins));
    for (int p = 0; p < n_pairs; ++p) {
        if (pairs[static_cast<std::size_t>(p)].dist <= quad_cutoff_A) {
            const int ia = pairs[static_cast<std::size_t>(p)].i;
            const int ib = pairs[static_cast<std::size_t>(p)].j;
            adj4[static_cast<std::size_t>(ia)].push_back(ib);
            adj4[static_cast<std::size_t>(ib)].push_back(ia);
        }
    }
    for (auto& nb : adj4) std::sort(nb.begin(), nb.end());

    // Every connected 4-vertex graph contains either a 3-star (center + 3 neighbors) or a 4-path (u - a - b - v)
    std::vector<std::array<int, 4>> quads;
    for (int c = 0; c < n_spins; ++c) {
        const auto& nbs = adj4[static_cast<std::size_t>(c)];
        for (std::size_t x = 0; x < nbs.size(); ++x) {
            for (std::size_t y = x + 1; y < nbs.size(); ++y) {
                for (std::size_t z = y + 1; z < nbs.size(); ++z) {
                    std::array<int, 4> q = {c, nbs[x], nbs[y], nbs[z]};
                    std::sort(q.begin(), q.end());
                    quads.push_back(q);
                }
            }
        }
        for (int b : nbs) {
            if (b <= c) continue;
            for (int u : nbs) {
                if (u == b) continue;
                for (int v : adj4[static_cast<std::size_t>(b)]) {
                    if (v == c || v == u) continue;
                    std::array<int, 4> q = {u, c, b, v};
                    std::sort(q.begin(), q.end());
                    quads.push_back(q);
                }
            }
        }
    }
    std::sort(quads.begin(), quads.end());
    quads.erase(std::unique(quads.begin(), quads.end()), quads.end());
    if (max_quads > 0 && static_cast<int>(quads.size()) > max_quads) {
        auto sum6 = [&](const std::array<int, 4>& q) {
            double s = 0.0;
            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {
                    s += (bath.pos_A[static_cast<std::size_t>(q[b])] - bath.pos_A[static_cast<std::size_t>(q[a])]).norm();
                }
            }
            return s;
        };
        std::stable_sort(quads.begin(), quads.end(), [&](const auto& a, const auto& b) {
            return sum6(a) < sum6(b);
        });
        quads.resize(static_cast<std::size_t>(max_quads));
    }

    const int n_quads = static_cast<int>(quads.size());
    res.n_quads = n_quads;
    if (n_quads > 0) {
        std::map<std::array<int, 3>, int> triple_lookup;
        for (int tr = 0; tr < n_triples; ++tr) {
            triple_lookup.emplace(triples[static_cast<std::size_t>(tr)], tr);
        }

        std::vector<cd> tilde_l4(static_cast<std::size_t>(n_quads * n_t), cd(1.0, 0.0));
        auto eval_single_quad = [&](std::size_t q_idx) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> ea, eb;
            Eigen::MatrixXcd w_ov, wp_tmp, p_mat;
            Eigen::VectorXcd ph_a, u_b;
            std::vector<cd> l4_raw(static_cast<std::size_t>(n_t));
            std::vector<cd> denom(static_cast<std::size_t>(n_t), cd(1.0, 0.0));

            const auto& q = quads[q_idx];
            const auto& o0 = spin_cache.at(bath.two_spins[static_cast<std::size_t>(q[0])]);
            const auto& o1 = spin_cache.at(bath.two_spins[static_cast<std::size_t>(q[1])]);
            const auto& o2 = spin_cache.at(bath.two_spins[static_cast<std::size_t>(q[2])]);
            const auto& o3 = spin_cache.at(bath.two_spins[static_cast<std::size_t>(q[3])]);

            Eigen::MatrixXcd ha4 =
                cce_detail::kron4(h1_alpha[static_cast<std::size_t>(q[0])], o1.eye, o2.eye, o3.eye)
                + cce_detail::kron4(o0.eye, h1_alpha[static_cast<std::size_t>(q[1])], o2.eye, o3.eye)
                + cce_detail::kron4(o0.eye, o1.eye, h1_alpha[static_cast<std::size_t>(q[2])], o3.eye)
                + cce_detail::kron4(o0.eye, o1.eye, o2.eye, h1_alpha[static_cast<std::size_t>(q[3])]);
            Eigen::MatrixXcd hb4 =
                cce_detail::kron4(h1_beta[static_cast<std::size_t>(q[0])], o1.eye, o2.eye, o3.eye)
                + cce_detail::kron4(o0.eye, h1_beta[static_cast<std::size_t>(q[1])], o2.eye, o3.eye)
                + cce_detail::kron4(o0.eye, o1.eye, h1_beta[static_cast<std::size_t>(q[2])], o3.eye)
                + cce_detail::kron4(o0.eye, o1.eye, o2.eye, h1_beta[static_cast<std::size_t>(q[3])]);

            const std::array<const cce_detail::SpinOps*, 4> ops4 = {&o0, &o1, &o2, &o3};
            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {
                    const int ua = q[a], ub = q[b];
                    const Eigen::Matrix3d d_ab = cce_detail::nuclear_dipole_tensor_Hz(
                        bath.pos_A[static_cast<std::size_t>(ub)] - bath.pos_A[static_cast<std::size_t>(ua)],
                        bath.gammas_MHz_per_T[static_cast<std::size_t>(ua)],
                        bath.gammas_MHz_per_T[static_cast<std::size_t>(ub)]
                    );
                    const std::array<const Eigen::MatrixXcd*, 3> sa = {&ops4[a]->ix, &ops4[a]->iy, &ops4[a]->iz};
                    const std::array<const Eigen::MatrixXcd*, 3> sb = {&ops4[b]->ix, &ops4[b]->iy, &ops4[b]->iz};
                    for (int ac = 0; ac < 3; ++ac) {
                        for (int bc = 0; bc < 3; ++bc) {
                            const double val_d = d_ab(ac, bc);
                            if (std::abs(val_d) <= 1.0e-12) continue;
                            const Eigen::MatrixXcd* m0 = (a == 0) ? sa[ac] : &o0.eye;
                            const Eigen::MatrixXcd* m1 = (a == 1) ? sa[ac] : ((b == 1) ? sb[bc] : &o1.eye);
                            const Eigen::MatrixXcd* m2 = (a == 2) ? sa[ac] : ((b == 2) ? sb[bc] : &o2.eye);
                            const Eigen::MatrixXcd* m3 = (b == 3) ? sb[bc] : &o3.eye;
                            const Eigen::MatrixXcd term = cce_detail::kron4(*m0, *m1, *m2, *m3);
                            ha4.noalias() += val_d * term;
                            hb4.noalias() += val_d * term;
                        }
                    }
                }
            }

            cce_detail::hahn_echo_cluster_trace(ha4, hb4, tau_s, n_t, l4_raw.data(), ea, eb, w_ov, wp_tmp, p_mat, ph_a, u_b);

            for (int a = 0; a < 4; ++a) {
                const cd* la = l1_each.data() + static_cast<std::size_t>(q[a] * n_t);
                for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] *= la[t];
            }
            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {
                    auto it2 = pair_lookup.find(std::make_pair(q[a], q[b]));
                    if (it2 != pair_lookup.end()) {
                        const cd* tl2 = tilde_l2.data() + static_cast<std::size_t>(it2->second * n_t);
                        for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] *= tl2[t];
                    }
                }
            }
            const std::array<std::array<int, 3>, 4> sub3 = {{
                {q[0], q[1], q[2]},
                {q[0], q[1], q[3]},
                {q[0], q[2], q[3]},
                {q[1], q[2], q[3]},
            }};
            for (const auto& s3 : sub3) {
                auto it3 = triple_lookup.find(s3);
                if (it3 != triple_lookup.end()) {
                    const cd* tl3 = tilde_l3.data() + static_cast<std::size_t>(it3->second * n_t);
                    for (int t = 0; t < n_t; ++t) denom[static_cast<std::size_t>(t)] *= tl3[t];
                }
            }
            cce_detail::stabilize_irreducible_factor_inplace(
                l4_raw.data(), denom.data(), n_t, tilde_l4.data() + q_idx * static_cast<std::size_t>(n_t)
            );
        };

        if (parallelize_clusters && n_quads >= 2) {
            parallel_for_std_threads(static_cast<std::size_t>(n_quads), [&](std::size_t q_idx) {
                if (tls_stop_requested()) return;
                eval_single_quad(q_idx);
            });
        } else {
            for (std::size_t q_idx = 0; q_idx < static_cast<std::size_t>(n_quads); ++q_idx) {
                eval_single_quad(q_idx);
            }
        }
        for (int t = 0; t < n_t; ++t) {
            cd prod = res.coherence_cce3[static_cast<std::size_t>(t)];
            for (int q_i = 0; q_i < n_quads; ++q_i) {
                prod *= tilde_l4[static_cast<std::size_t>(q_i * n_t + t)];
            }
            res.coherence_cce4[static_cast<std::size_t>(t)] = prod;
        }
    }
    res.coherence = res.coherence_cce4;
    return res;
}

inline std::vector<CceRealizationResultCpp> evaluate_cce_batch_cpp(
    const std::vector<CceBathInputCpp>& baths,
    const double* tau_s,
    int n_t,
    int order,
    double pair_cutoff_A,
    double triple_cutoff_A,
    double quad_cutoff_A,
    int max_pairs,
    int max_triples,
    int max_quads,
    double m_alpha,
    double m_beta,
    double g_electron,
    const Eigen::Vector3d& z_e,
    const Eigen::Vector3d& b_ext_T,
    const Eigen::Vector3d& quad_axis
) {
    const std::size_t n_r = baths.size();
    std::vector<CceRealizationResultCpp> results(n_r);
    if (n_r == 0) return results;

    if (tls_stop_requested()) {
        throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    }
    const std::size_t hw = static_cast<std::size_t>(effective_worker_threads());
    if (n_r == 1 || hw <= 1) {
        for (std::size_t r = 0; r < n_r; ++r) {
            if (tls_stop_requested()) {
                throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
            }
            results[r] = evaluate_cce_single_bath_cpp(
                baths[r], tau_s, n_t, order,
                pair_cutoff_A, triple_cutoff_A, quad_cutoff_A,
                max_pairs, max_triples, max_quads,
                m_alpha, m_beta, g_electron, z_e, b_ext_T, quad_axis,
                (hw > 1)
            );
            if (tls_stop_requested()) {
                throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
            }
        }
        return results;
    }

    parallel_for_std_threads(n_r, [&](std::size_t r) {
        if (tls_stop_requested()) return;
        results[r] = evaluate_cce_single_bath_cpp(
            baths[r], tau_s, n_t, order,
            pair_cutoff_A, triple_cutoff_A, quad_cutoff_A,
            max_pairs, max_triples, max_quads,
            m_alpha, m_beta, g_electron, z_e, b_ext_T, quad_axis,
            false
        );
    });
    if (tls_stop_requested()) {
        throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    }
    return results;
}

}  // namespace equipoise
