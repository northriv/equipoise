// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// Zero-Temperature Large-Cluster (`P <= 64`) MPS & Clifford-Augmented MPS (`CAMPS`) Dynamical
// Structure-Factor Engine (`equipoise_cpp`: `mps_dynamics_eigen.hpp`)
// ============================================================================================
//
// Evaluates the zero-temperature 3x3 dynamical spin / magnetic-moment structure-factor tensor
// `S_{ab}(q, omega; T = 0)` on arbitrary Spin-1/2 Pauli-sum Hamiltonians (`Kitaev`, `J-K-Gamma-J3`,
// `kagome_2d`, `triangular_2d`, `shastry_sutherland_2d`, `maple_leaf_2d`, `CrystalSpinGraph`, `XXZ`)
// directly inside the ground-state disentangled Clifford frame `C_0` (`|Psi_0> = C_0 |Phi_0>`,
// `H_eff = C_0^dag H C_0`, `tilde_O_{j, a} = C_0^dag O_{j, a} C_0`):
//
//   1. **Jackson-Damped Chebyshev-MPS Spectral Expansion** (`run_camps_chebyshev_sqw_cpp`,
//      Holzner et al., Phys. Rev. B 83, 195115 (2011)):
//      - Pair-grouped Weyl 2-qubit eigenvalue upper bound `E_max <= sum_u lambda_max(h_u) + sum_{u<v} lambda_max(h_{uv}) + ...`
//        guaranteeing `||tilde_H||_infty <= 1 - eps_s < 1` across the entire `2^P` Hilbert space
//        (eliminating exponential Chebyshev instability while 2-3x tighter than naive `l_1` bounds).
//      - Asymmetric 2-site Pauli-slab tangent projection `apply_2site_heff_asym` (`PooledComplexMatrixSlab`)
//        fitting `|t_{n+1}> = 2 tilde_H |t_n> - |t_{n-1}>` in `O(M P chi_dyn^3)` without Lanczos inner loops,
//        tracking exact least-squares scalar norms `nu_{n+1}` to prevent overflow/underflow, and auditing
//        MPS compression drift via the Chebyshev doubling identity `mu_{2m} == 2 <t_m | t_m> - mu_0`.
//
//   2. **Symmetric 2-Site Real-Time Krylov TDVP** (`run_camps_tdvp2_dynamics_cpp`,
//      Haegeman et al., Phys. Rev. B 94, 165116 (2016)):
//      - Evolves source-site excitations `|psi^{(r0, b)}(t)> = exp(-i (H_eff - E_0) t) delta tilde_O_{r0, b} |Phi_0>`
//        via forward 2-site Krylov `exp(-i H_eff^{(2)} dt/2)` + backward 1-site Krylov `exp(+i H_eff^{(1)} dt/2)`,
//        measuring `<Phi_0 | delta tilde_O_{j, a} | psi^{(r0, b)}(t)>` across all sites `j = 0..P-1` and
//        axes `a in {x, y, z}` at every step so a single run yields `S_{ab}(q, omega)` along arbitrary
//        1D/2D/3D Brillouin-zone paths.

#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "lattice_graph_camps_eigen.hpp"

namespace equipoise {

namespace mps_dyn_detail {

using cd = std::complex<double>;
using SiteTensor = detail_graph_camps::SiteTensor;
using TwoSiteBlock = detail_graph_camps::TwoSiteBlock;
using RowMajorMatd = detail_graph_camps::RowMajorMatd;
using RowMajorMatcd = detail_graph_camps::RowMajorMatcd;

// ============================================================================
// 1. Pair-Grouped Weyl Rigorous Spectral Upper Bound & Single-Pauli MPS Action
// ============================================================================

// Computes a 100% mathematically rigorous bound `lambda_max(scale_sign * H) <= E_weyl` by grouping
// weight-1 terms per qubit (`2x2` exact `lambda_max`), weight-2 terms per qubit pair `(u, v)`
// (`4x4` exact `lambda_max`), and `+|w_r|` for weight >= 3 terms. Evaluating at `scale_sign = +1` and `-1`
// brackets the entire `2^P` spectrum `[E_weyl_lower, E_weyl_upper]` of `H_eff = C_0^dag H C_0`.
inline double compute_weyl_upper_energy_bound(const BitPackedPauliSumCpp& h_phys, double scale_sign = 1.0) {
    const int p = h_phys.num_qubits;
    const int m = h_phys.num_terms;
    static const std::array<Eigen::Matrix2cd, 4> p1_mats = []() {
        std::array<Eigen::Matrix2cd, 4> a;
        a[0] = Eigen::Matrix2cd::Identity();
        a[1] << cd(0, 0), cd(1, 0), cd(1, 0), cd(0, 0);
        a[2] << cd(1, 0), cd(0, 0), cd(0, 0), cd(-1, 0);
        a[3] << cd(0, 0), cd(0, -1), cd(0, 1), cd(0, 0);
        return a;
    }();

    double bound = 0.0;
    std::vector<Eigen::Matrix2cd> h1(static_cast<size_t>(p), Eigen::Matrix2cd::Zero());
    std::vector<uint8_t> has_h1(static_cast<size_t>(p), 0);
    std::map<std::pair<int, int>, Eigen::Matrix4cd> h2;

    std::vector<std::pair<int, int>> active_q;
    active_q.reserve(8);
    for (int r = 0; r < m; ++r) {
        const double sw = scale_sign * h_phys.signed_weight(r);
        if (std::abs(sw) <= 1.0e-16) continue;
        active_q.clear();
        for (int q = 0; q < p; ++q) {
            const int pc = h_phys.pauli_at(r, q);
            if (pc != 0) active_q.emplace_back(q, pc);
        }
        if (active_q.empty()) {
            bound += sw;
        } else if (active_q.size() == 1) {
            const auto [q0, pc0] = active_q[0];
            h1[static_cast<size_t>(q0)] += sw * p1_mats[static_cast<size_t>(pc0)];
            has_h1[static_cast<size_t>(q0)] = 1;
        } else if (active_q.size() == 2) {
            const auto [q0, pc0] = active_q[0];
            const auto [q1, pc1] = active_q[1];
            auto it = h2.find({q0, q1});
            if (it == h2.end()) {
                it = h2.emplace(std::make_pair(q0, q1), Eigen::Matrix4cd::Zero()).first;
            }
            const Eigen::Matrix2cd& m0 = p1_mats[static_cast<size_t>(pc0)];
            const Eigen::Matrix2cd& m1 = p1_mats[static_cast<size_t>(pc1)];
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    it->second.block<2, 2>(2 * a, 2 * b) += (sw * m0(a, b)) * m1;
                }
            }
        } else {
            bound += std::abs(sw);
        }
    }

    for (int q = 0; q < p; ++q) {
        if (!has_h1[static_cast<size_t>(q)]) continue;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es(h1[static_cast<size_t>(q)], Eigen::EigenvaluesOnly);
        bound += es.eigenvalues()(1);
    }
    for (const auto& [uv, mat4] : h2) {
        (void)uv;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix4cd> es(mat4, Eigen::EigenvaluesOnly);
        bound += es.eigenvalues()(3);
    }
    return bound;
}

// Applies row `row` of `BitPackedPauliSumCpp` (`signed_weight(row) * P_row`) to MPS `src` with ZERO
// bond-dimension increase (`O(P chi^2)`).
inline std::vector<SiteTensor> apply_pauli_row_to_mps(
    const BitPackedPauliSumCpp& tab,
    int row,
    const std::vector<SiteTensor>& src,
    cd extra_factor = cd(1.0, 0.0)
) {
    const int p = tab.num_qubits;
    std::vector<SiteTensor> out = src;
    for (int q = 0; q < p; ++q) {
        const int pc = tab.pauli_at(row, q);
        if (pc == 1) {
            std::swap(out[static_cast<size_t>(q)][0], out[static_cast<size_t>(q)][1]);
        } else if (pc == 2) {
            out[static_cast<size_t>(q)][1] = -out[static_cast<size_t>(q)][1];
        } else if (pc == 3) {
            Eigen::MatrixXcd a0_old = std::move(out[static_cast<size_t>(q)][0]);
            out[static_cast<size_t>(q)][0] = cd(0.0, -1.0) * out[static_cast<size_t>(q)][1];
            out[static_cast<size_t>(q)][1] = cd(0.0, +1.0) * a0_old;
        }
    }
    const cd tot = extra_factor * tab.signed_weight(row);
    out[0][0] *= tot;
    out[0][1] *= tot;
    return out;
}

// Exact MPS inner product `<bra | ket>` in `O(P chi_bra chi_ket (chi_bra + chi_ket))`.
inline cd mps_inner_product(const std::vector<SiteTensor>& bra, const std::vector<SiteTensor>& ket) {
    const int p = static_cast<int>(bra.size());
    Eigen::MatrixXcd ov = Eigen::MatrixXcd::Ones(1, 1);
    for (int q = 0; q < p; ++q) {
        const auto& b = bra[static_cast<size_t>(q)];
        const auto& k = ket[static_cast<size_t>(q)];
        ov = (b[0].adjoint() * (ov * k[0])) + (b[1].adjoint() * (ov * k[1]));
    }
    return ov(0, 0);
}

inline Eigen::MatrixXcd step_overlap_left(
    const Eigen::MatrixXcd& ov_l,
    const SiteTensor& bra_a,
    const SiteTensor& ket_a
) {
    return (bra_a[0].adjoint() * (ov_l * ket_a[0])) + (bra_a[1].adjoint() * (ov_l * ket_a[1]));
}

inline Eigen::MatrixXcd step_overlap_right_exact(
    const Eigen::MatrixXcd& ov_r,
    const SiteTensor& bra_b,
    const SiteTensor& ket_b
) {
    // `(out)_{a_bra, a_ket} = sum_{s=0,1} sum_{b_bra, b_ket} conj(bra_b[s](a_bra, b_bra)) * ov_r(b_bra, b_ket) * ket_b[s](a_ket, b_ket)`
    return (bra_b[0].conjugate() * (ov_r * ket_b[0].transpose()))
           + (bra_b[1].conjugate() * (ov_r * ket_b[1].transpose()));
}

// Projects 2-site ket block `(ket[k], ket[k+1])` onto bra tangent space at `(k, k+1)` using `ov_l` (`dl_bra x dl_ket`)
// and `ov_r` (`dr_bra x dr_ket`):
// `out[s0, s1](a_bra, c_bra) = sum_{a_ket, c_ket} ov_l(a_bra, a_ket) * Theta_ket[s0, s1](a_ket, c_ket) * ov_r(c_bra, c_ket)`
// `                          = ov_l * Theta_ket[s0, s1] * ov_r^T`!
inline void add_projected_2site_ket(
    cd weight,
    const Eigen::MatrixXcd& ov_l,
    const SiteTensor& ket_k,
    const SiteTensor& ket_k1,
    const Eigen::MatrixXcd& ov_r,
    TwoSiteBlock& acc
) {
    if (std::abs(weight) <= 1.0e-30) return;
    const Eigen::MatrixXcd ov_r_t = ov_r.transpose();
    const Eigen::MatrixXcd lk0 = ov_l * ket_k[0];
    const Eigen::MatrixXcd lk1 = ov_l * ket_k[1];
    const Eigen::MatrixXcd k10_rt = ket_k1[0] * ov_r_t;
    const Eigen::MatrixXcd k11_rt = ket_k1[1] * ov_r_t;
    acc[0].noalias() += weight * (lk0 * k10_rt);
    acc[1].noalias() += weight * (lk0 * k11_rt);
    acc[2].noalias() += weight * (lk1 * k10_rt);
    acc[3].noalias() += weight * (lk1 * k11_rt);
}

// ============================================================================
// 2. Portable JacobiSVD 2-Site Splitter & Variational Linear-Combination Fitter
// ============================================================================

// Splits `th` (`dl x dr` per `s in 0..3`) into `(A_k, B_{k+1})` truncated to `chi_max`,
// normalizing the retained singular vector so `<MPS | MPS> == 1`, and returning the exact
// retained Frobenius norm `sqrt(sum_{i < keep} sigma_i^2) = <hat_Theta | th>`!
inline double split_two_site_jacobi_unit(
    const TwoSiteBlock& th,
    int chi_max,
    bool moving_right,
    SiteTensor& out_k,
    SiteTensor& out_k1,
    double& out_s_vn,
    double& out_trunc_weight,
    double svd_tol = 1.0e-13
) {
    const int dl = static_cast<int>(th[0].rows());
    const int dr = static_cast<int>(th[0].cols());
    Eigen::MatrixXcd mat(2 * dl, 2 * dr);
    mat.topLeftCorner(dl, dr) = th[0];
    mat.topRightCorner(dl, dr) = th[1];
    mat.bottomLeftCorner(dl, dr) = th[2];
    mat.bottomRightCorner(dl, dr) = th[3];

    const double raw_norm = mat.norm();
    if (raw_norm <= 1.0e-30) {
        out_s_vn = 0.0;
        out_trunc_weight = 0.0;
        out_k[0] = Eigen::MatrixXcd::Zero(dl, 1);
        out_k[1] = Eigen::MatrixXcd::Zero(dl, 1);
        out_k[0](0, 0) = cd(1.0, 0.0);
        out_k1[0] = Eigen::MatrixXcd::Zero(1, dr);
        out_k1[1] = Eigen::MatrixXcd::Zero(1, dr);
        out_k1[0](0, 0) = cd(1.0, 0.0);
        return 0.0;
    }

    mat /= raw_norm;
    Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd sv = svd.singularValues();
    const double tot_sq = std::max(1.0e-30, sv.squaredNorm());
    int keep = 0;
    for (int i = 0; i < sv.size(); ++i) {
        if (sv(i) > svd_tol * sv(0)) ++keep;
    }
    keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));

    const double kept_sq = sv.head(keep).squaredNorm();
    out_trunc_weight = std::max(0.0, 1.0 - kept_sq / tot_sq);

    Eigen::VectorXd sk = sv.head(keep);
    const double sk_norm = std::max(1.0e-30, sk.norm());
    sk /= sk_norm;
    double s_vn = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double p = sk(i) * sk(i);
        if (p > 1.0e-16) s_vn -= p * std::log(p);
    }
    out_s_vn = s_vn;

    const Eigen::MatrixXcd uk = svd.matrixU().leftCols(keep);
    const Eigen::MatrixXcd vhk = svd.matrixV().adjoint().topRows(keep);
    if (moving_right) {
        out_k[0] = uk.topRows(dl);
        out_k[1] = uk.bottomRows(dl);
        const Eigen::MatrixXcd sv_vh = sk.asDiagonal() * vhk;
        out_k1[0] = sv_vh.leftCols(dr);
        out_k1[1] = sv_vh.rightCols(dr);
    } else {
        const Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
        out_k[0] = u_sv.topRows(dl);
        out_k[1] = u_sv.bottomRows(dl);
        out_k1[0] = vhk.leftCols(dr);
        out_k1[1] = vhk.rightCols(dr);
    }
    return raw_norm * sk_norm;
}

inline std::vector<SiteTensor> make_random_right_canonical_mps(int p, int chi_init, uint64_t seed) {
    uint64_t st = seed ^ 0xA5A5F0F012345678ULL;
    auto rand_gauss = [&]() -> double {
        const double u1 = std::max(1.0e-15, camps_parallel::splitmix64_uniform01(st));
        const double u2 = camps_parallel::splitmix64_uniform01(st);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    };
    std::vector<int> bdims(static_cast<size_t>(p + 1), 1);
    int cap_l = 1;
    for (int k = 1; k < p; ++k) {
        if (cap_l < chi_init) cap_l = std::min(chi_init, cap_l * 2);
        bdims[static_cast<size_t>(k)] = cap_l;
    }
    int cap_r = 1;
    for (int k = p - 1; k >= 1; --k) {
        if (cap_r < chi_init) cap_r = std::min(chi_init, cap_r * 2);
        bdims[static_cast<size_t>(k)] = std::min(bdims[static_cast<size_t>(k)], cap_r);
    }

    std::vector<SiteTensor> out(static_cast<size_t>(p));
    for (int q = 0; q < p; ++q) {
        const int dl = bdims[static_cast<size_t>(q)];
        const int dr = bdims[static_cast<size_t>(q + 1)];
        out[static_cast<size_t>(q)][0].resize(dl, dr);
        out[static_cast<size_t>(q)][1].resize(dl, dr);
        for (int s = 0; s < 2; ++s) {
            for (int r = 0; r < dl; ++r) {
                for (int c = 0; c < dr; ++c) {
                    out[static_cast<size_t>(q)][static_cast<size_t>(s)](r, c) = cd(rand_gauss(), rand_gauss());
                }
            }
        }
    }
    detail_graph_camps::right_canonicalize_mps(out);
    return out;
}

// Variationally fits `|target> = sum_{m=0}^{K-1} coeffs[m] |terms[m]>` into a single right-canonical
// unit-normalized MPS `out_unit_mps` of bond dimension `<= chi_max`, returning its exact amplitude
// `norm_fit = <out_unit_mps | target> >= 0`.
inline double fit_mps_linear_combination(
    const std::vector<cd>& coeffs,
    const std::vector<std::vector<SiteTensor>>& terms,
    int chi_max,
    int n_sweeps,
    uint64_t seed,
    std::vector<SiteTensor>& out_unit_mps
) {
    const int n_k = static_cast<int>(terms.size());
    if (n_k == 0) {
        out_unit_mps.clear();
        return 0.0;
    }
    const int p = static_cast<int>(terms[0].size());
    out_unit_mps = make_random_right_canonical_mps(p, std::max(4, chi_max), seed);

    // `ov_l[m][q]` (`q = 0..P`), `ov_r[m][q]` (`q = 0..P`)
    std::vector<std::vector<Eigen::MatrixXcd>> ov_l(
        static_cast<size_t>(n_k), std::vector<Eigen::MatrixXcd>(static_cast<size_t>(p + 1))
    );
    std::vector<std::vector<Eigen::MatrixXcd>> ov_r(
        static_cast<size_t>(n_k), std::vector<Eigen::MatrixXcd>(static_cast<size_t>(p + 1))
    );
    for (int m = 0; m < n_k; ++m) {
        ov_l[static_cast<size_t>(m)][0] = Eigen::MatrixXcd::Ones(1, 1);
        ov_r[static_cast<size_t>(m)][static_cast<size_t>(p)] = Eigen::MatrixXcd::Ones(1, 1);
        for (int q = p - 1; q >= 1; --q) {
            ov_r[static_cast<size_t>(m)][static_cast<size_t>(q)] = step_overlap_right_exact(
                ov_r[static_cast<size_t>(m)][static_cast<size_t>(q + 1)],
                out_unit_mps[static_cast<size_t>(q)],
                terms[static_cast<size_t>(m)][static_cast<size_t>(q)]
            );
        }
    }

    double last_norm = 0.0;
    double dummy_s = 0.0, dummy_tr = 0.0;
    for (int sw = 0; sw < std::max(2, n_sweeps); ++sw) {
        for (int k = 0; k < p - 1; ++k) {
            const int dl = static_cast<int>(out_unit_mps[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(out_unit_mps[static_cast<size_t>(k + 1)][0].cols());
            TwoSiteBlock rhs;
            for (int s = 0; s < 4; ++s) rhs[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int m = 0; m < n_k; ++m) {
                add_projected_2site_ket(
                    coeffs[static_cast<size_t>(m)],
                    ov_l[static_cast<size_t>(m)][static_cast<size_t>(k)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k + 1)],
                    ov_r[static_cast<size_t>(m)][static_cast<size_t>(k + 2)],
                    rhs
                );
            }
            SiteTensor ak, bk1;
            last_norm = split_two_site_jacobi_unit(rhs, chi_max, /*moving_right=*/true, ak, bk1, dummy_s, dummy_tr);
            if (last_norm <= 1.0e-28) return 0.0;
            out_unit_mps[static_cast<size_t>(k)] = std::move(ak);
            out_unit_mps[static_cast<size_t>(k + 1)] = std::move(bk1);
            for (int m = 0; m < n_k; ++m) {
                ov_l[static_cast<size_t>(m)][static_cast<size_t>(k + 1)] = step_overlap_left(
                    ov_l[static_cast<size_t>(m)][static_cast<size_t>(k)],
                    out_unit_mps[static_cast<size_t>(k)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k)]
                );
            }
        }
        for (int k = p - 2; k >= 0; --k) {
            const int dl = static_cast<int>(out_unit_mps[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(out_unit_mps[static_cast<size_t>(k + 1)][0].cols());
            TwoSiteBlock rhs;
            for (int s = 0; s < 4; ++s) rhs[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int m = 0; m < n_k; ++m) {
                add_projected_2site_ket(
                    coeffs[static_cast<size_t>(m)],
                    ov_l[static_cast<size_t>(m)][static_cast<size_t>(k)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k + 1)],
                    ov_r[static_cast<size_t>(m)][static_cast<size_t>(k + 2)],
                    rhs
                );
            }
            SiteTensor ak, bk1;
            last_norm = split_two_site_jacobi_unit(rhs, chi_max, /*moving_right=*/false, ak, bk1, dummy_s, dummy_tr);
            if (last_norm <= 1.0e-28) return 0.0;
            out_unit_mps[static_cast<size_t>(k)] = std::move(ak);
            out_unit_mps[static_cast<size_t>(k + 1)] = std::move(bk1);
            for (int m = 0; m < n_k; ++m) {
                ov_r[static_cast<size_t>(m)][static_cast<size_t>(k + 1)] = step_overlap_right_exact(
                    ov_r[static_cast<size_t>(m)][static_cast<size_t>(k + 2)],
                    out_unit_mps[static_cast<size_t>(k + 1)],
                    terms[static_cast<size_t>(m)][static_cast<size_t>(k + 1)]
                );
            }
        }
    }
    return last_norm;
}

// ============================================================================
// 3. Asymmetric `<bra | H_eff | ket>` Pauli-Slab Environments for Chebyshev-MPS
// ============================================================================

struct PauliSupportMasksCpp {
    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks;   // [k]: bits `0 .. k-1`
    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks;  // [k]: bits `k .. P-1`
    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> term_supp;    // [r]: `x_words[r] | z_words[r]`
};

inline PauliSupportMasksCpp build_pauli_support_masks(const BitPackedPauliSumCpp& tab) {
    const int p = tab.num_qubits;
    const int m = tab.num_terms;
    PauliSupportMasksCpp out;
    out.left_masks.resize(static_cast<size_t>(p + 1));
    out.right_masks.resize(static_cast<size_t>(p + 1));
    for (int k = 0; k <= p; ++k) {
        out.left_masks[static_cast<size_t>(k)].fill(0ULL);
        out.right_masks[static_cast<size_t>(k)].fill(0ULL);
        for (int q = 0; q < k; ++q) {
            out.left_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
        for (int q = k; q < p; ++q) {
            out.right_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
    }
    out.term_supp.resize(static_cast<size_t>(m));
    for (int r = 0; r < m; ++r) {
        for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
            out.term_supp[static_cast<size_t>(r)][static_cast<size_t>(w)] =
                tab.x_words[static_cast<size_t>(r)][static_cast<size_t>(w)] |
                tab.z_words[static_cast<size_t>(r)][static_cast<size_t>(w)];
        }
    }
    return out;
}

inline bool mask_is_disjoint(
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& a,
    const std::array<uint64_t, BitPackedPauliSumCpp::kWords>& b
) noexcept {
    for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
        if ((a[static_cast<size_t>(w)] & b[static_cast<size_t>(w)]) != 0ULL) return false;
    }
    return true;
}

inline local_shared_ptr<PooledComplexMatrixSlab> contract_left_step_asym(
    const BitPackedPauliSumCpp& tab,
    const PauliSupportMasksCpp& masks,
    const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
    const Eigen::MatrixXcd& ov_l_next,
    const SiteTensor& bra_a,
    const SiteTensor& ket_a,
    int q
) {
    const int m = tab.num_terms;
    const int dl_bra = static_cast<int>(bra_a[0].rows());
    const int dr_bra = static_cast<int>(bra_a[0].cols());
    const int dr_ket = static_cast<int>(ket_a[0].cols());
    local_shared_ptr<PooledComplexMatrixSlab> l_next(new PooledComplexMatrixSlab(m, dr_bra, dr_ket));
    if (m <= 0) return l_next;

    const Eigen::MatrixXcd b0_h = bra_a[0].adjoint();
    const Eigen::MatrixXcd b1_h = bra_a[1].adjoint();
    const auto& lmask_q1 = masks.left_masks[static_cast<size_t>(q + 1)];
    Eigen::MatrixXcd t0(dl_bra, dr_ket);
    Eigen::MatrixXcd t1(dl_bra, dr_ket);
    for (int r = 0; r < m; ++r) {
        auto dst = l_next->mat(r);
        if (mask_is_disjoint(masks.term_supp[static_cast<size_t>(r)], lmask_q1)) {
            dst = ov_l_next;
            continue;
        }
        const int pc = tab.pauli_at(r, q);
        auto lp = l_prev->mat(r);
        t0.noalias() = lp * ket_a[0];
        t1.noalias() = lp * ket_a[1];
        if (pc == 0) {
            dst.noalias() = b0_h * t0;
            dst.noalias() += b1_h * t1;
        } else if (pc == 1) {
            dst.noalias() = b0_h * t1;
            dst.noalias() += b1_h * t0;
        } else if (pc == 2) {
            dst.noalias() = b0_h * t0;
            dst.noalias() -= b1_h * t1;
        } else {
            dst.noalias() = b1_h * t0;
            dst.noalias() -= b0_h * t1;
            dst *= cd(0.0, 1.0);
        }
    }
    return l_next;
}

inline local_shared_ptr<PooledComplexMatrixSlab> contract_right_step_asym(
    const BitPackedPauliSumCpp& tab,
    const PauliSupportMasksCpp& masks,
    const local_shared_ptr<PooledComplexMatrixSlab>& r_next,  // `(dr_ket x dr_bra)`
    const Eigen::MatrixXcd& ov_r_prev_t,                      // `(dl_ket x dl_bra) == ov_r[q].transpose()`
    const SiteTensor& bra_b,                                  // `(dl_bra x dr_bra)`
    const SiteTensor& ket_b,                                  // `(dl_ket x dr_ket)`
    int q
) {
    const int m = tab.num_terms;
    const int dl_bra = static_cast<int>(bra_b[0].rows());
    const int dr_ket = static_cast<int>(ket_b[0].cols());
    const int dl_ket = static_cast<int>(ket_b[0].rows());
    local_shared_ptr<PooledComplexMatrixSlab> r_prev(new PooledComplexMatrixSlab(m, dl_ket, dl_bra));
    if (m <= 0) return r_prev;

    const Eigen::MatrixXcd b0_h = bra_b[0].adjoint();  // `(dr_bra x dl_bra)`
    const Eigen::MatrixXcd b1_h = bra_b[1].adjoint();
    const auto& rmask_q = masks.right_masks[static_cast<size_t>(q)];
    Eigen::MatrixXcd t0(dr_ket, dl_bra);
    Eigen::MatrixXcd t1(dr_ket, dl_bra);
    for (int r = 0; r < m; ++r) {
        auto dst = r_prev->mat(r);  // `(dl_ket x dl_bra)`
        if (mask_is_disjoint(masks.term_supp[static_cast<size_t>(r)], rmask_q)) {
            dst = ov_r_prev_t;
            continue;
        }
        const int pc = tab.pauli_at(r, q);
        auto rn = r_next->mat(r);  // `(dr_ket x dr_bra)`
        t0.noalias() = rn * b0_h;  // `(dr_ket x dl_bra)`
        t1.noalias() = rn * b1_h;
        if (pc == 0) {
            dst.noalias() = ket_b[0] * t0;
            dst.noalias() += ket_b[1] * t1;
        } else if (pc == 1) {
            dst.noalias() = ket_b[1] * t0;
            dst.noalias() += ket_b[0] * t1;
        } else if (pc == 2) {
            dst.noalias() = ket_b[0] * t0;
            dst.noalias() -= ket_b[1] * t1;
        } else {
            dst.noalias() = ket_b[0] * t1;
            dst.noalias() -= ket_b[1] * t0;
            dst *= cd(0.0, 1.0);
        }
    }
    return r_prev;
}

// Projects `scale_h * H_eff |ket>` onto 2-site tangent space `(dl_bra x dr_bra)` at bond `(k, k+1)`
// with exact prefix/suffix identity collapsing (`lid` shares `ov_l_k`, `!lid && rid` shares `ov_r_k2_t`).
inline void add_projected_2site_heff_asym(
    double scale_h,
    const BitPackedPauliSumCpp& h_eff,
    const PauliSupportMasksCpp& masks,
    const PooledComplexMatrixSlab& l_slab,
    const Eigen::MatrixXcd& ov_l_k,
    const SiteTensor& ket_k,
    const SiteTensor& ket_k1,
    const PooledComplexMatrixSlab& r_slab,
    const Eigen::MatrixXcd& ov_r_k2_t,
    int k,
    TwoSiteBlock& acc  // `(dl_bra x dr_bra)` per `s in 0..3`
) {
    const int m_terms = h_eff.num_terms;
    if (m_terms <= 0 || std::abs(scale_h) <= 1.0e-30) return;

    TwoSiteBlock th_ket;
    th_ket[0].noalias() = ket_k[0] * ket_k1[0];
    th_ket[1].noalias() = ket_k[0] * ket_k1[1];
    th_ket[2].noalias() = ket_k[1] * ket_k1[0];
    th_ket[3].noalias() = ket_k[1] * ket_k1[1];

    std::array<TwoSiteBlock, 16> p_th_by_pc;
    std::array<bool, 16> used_pc{};
    std::array<Eigen::MatrixXcd, 16> r_sum_by_pc;
    std::array<Eigen::MatrixXcd, 16> l_sum_by_pc;
    std::array<bool, 16> has_r_sum{};
    std::array<bool, 16> has_l_sum{};

    struct GenAsymTerm {
        int r;
        int pc;
        double sw;
    };
    std::vector<GenAsymTerm> gen_terms;

    const auto& lm_mask = masks.left_masks[static_cast<size_t>(k)];
    const auto& rm_mask = masks.right_masks[static_cast<size_t>(k + 2)];

    for (int r = 0; r < m_terms; ++r) {
        const double sw = scale_h * h_eff.signed_weight(r);
        if (std::abs(sw) <= 1.0e-20) continue;
        const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
        if (!used_pc[static_cast<size_t>(pc)]) {
            detail_graph_camps::apply_2q_pauli_block(th_ket, pc, p_th_by_pc[static_cast<size_t>(pc)]);
            used_pc[static_cast<size_t>(pc)] = true;
        }
        const auto& supp = masks.term_supp[static_cast<size_t>(r)];
        const bool lid = mask_is_disjoint(supp, lm_mask);
        if (lid) {
            if (!has_r_sum[static_cast<size_t>(pc)]) {
                r_sum_by_pc[static_cast<size_t>(pc)] = sw * r_slab.mat(r);
                has_r_sum[static_cast<size_t>(pc)] = true;
            } else {
                r_sum_by_pc[static_cast<size_t>(pc)].noalias() += sw * r_slab.mat(r);
            }
        } else if (mask_is_disjoint(supp, rm_mask)) {
            if (!has_l_sum[static_cast<size_t>(pc)]) {
                l_sum_by_pc[static_cast<size_t>(pc)] = sw * l_slab.mat(r);
                has_l_sum[static_cast<size_t>(pc)] = true;
            } else {
                l_sum_by_pc[static_cast<size_t>(pc)].noalias() += sw * l_slab.mat(r);
            }
        } else {
            gen_terms.push_back({r, pc, sw});
        }
    }

    const int dl_bra = static_cast<int>(acc[0].rows());
    const int dr_bra = static_cast<int>(acc[0].cols());
    const int dl_ket = static_cast<int>(th_ket[0].rows());
    const int dr_ket = static_cast<int>(th_ket[0].cols());
    Eigen::MatrixXcd tmp_r(dl_ket, dr_bra);
    Eigen::MatrixXcd tmp_l(dl_bra, dr_ket);

    for (int pc = 0; pc < 16; ++pc) {
        if (has_r_sum[static_cast<size_t>(pc)]) {
            const auto& p_th = p_th_by_pc[static_cast<size_t>(pc)];
            const auto& r_sum = r_sum_by_pc[static_cast<size_t>(pc)];
            for (int s = 0; s < 4; ++s) {
                tmp_r.noalias() = p_th[static_cast<size_t>(s)] * r_sum;
                acc[static_cast<size_t>(s)].noalias() += ov_l_k * tmp_r;
            }
        }
        if (has_l_sum[static_cast<size_t>(pc)]) {
            const auto& p_th = p_th_by_pc[static_cast<size_t>(pc)];
            const auto& l_sum = l_sum_by_pc[static_cast<size_t>(pc)];
            for (int s = 0; s < 4; ++s) {
                tmp_l.noalias() = l_sum * p_th[static_cast<size_t>(s)];
                acc[static_cast<size_t>(s)].noalias() += tmp_l * ov_r_k2_t;
            }
        }
    }

    for (const auto& gt : gen_terms) {
        const auto& p_th = p_th_by_pc[static_cast<size_t>(gt.pc)];
        auto lm = l_slab.mat(gt.r);  // `(dl_bra x dl_ket)`
        auto rm = r_slab.mat(gt.r);  // `(dr_ket x dr_bra)`
        for (int s = 0; s < 4; ++s) {
            tmp_r.noalias() = p_th[static_cast<size_t>(s)] * rm;
            acc[static_cast<size_t>(s)].noalias() += gt.sw * (lm * tmp_r);
        }
    }
}

// Variationally fits one Chebyshev recursion step:
//   `|t_{n+1}> = c_h * H_eff |hat_t_n> + c_n * |hat_t_n> + c_prev * |hat_t_{n-1}>`
// returning `nu_{n+1} >= 0` and unit-normalized right-canonical `out_hat_next`.
inline double chebyshev_variational_step_mps(
    const BitPackedPauliSumCpp& h_eff,
    const PauliSupportMasksCpp& masks,
    double c_h,
    double c_n,
    const std::vector<SiteTensor>& hat_n,
    double c_prev,
    const std::vector<SiteTensor>* hat_prev,
    int chi_dyn,
    int n_fit_sweeps,
    uint64_t seed,
    std::vector<SiteTensor>& out_hat_next,
    double& out_max_s_vn,
    double& out_max_trunc
) {
    const int p = h_eff.num_qubits;
    const int m_terms = h_eff.num_terms;
    out_hat_next = make_random_right_canonical_mps(p, std::max(4, chi_dyn), seed);
    out_max_s_vn = 0.0;
    out_max_trunc = 0.0;

    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_h(static_cast<size_t>(p + 1));
    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_h(static_cast<size_t>(p + 1));
    l_h[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
    r_h[static_cast<size_t>(p)].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));

    std::vector<Eigen::MatrixXcd> ov_l_n(static_cast<size_t>(p + 1)), ov_r_n(static_cast<size_t>(p + 1));
    ov_l_n[0] = Eigen::MatrixXcd::Ones(1, 1);
    ov_r_n[static_cast<size_t>(p)] = Eigen::MatrixXcd::Ones(1, 1);

    const bool use_prev = (hat_prev != nullptr && std::abs(c_prev) > 1.0e-30);
    std::vector<Eigen::MatrixXcd> ov_l_p(static_cast<size_t>(p + 1)), ov_r_p(static_cast<size_t>(p + 1));
    if (use_prev) {
        ov_l_p[0] = Eigen::MatrixXcd::Ones(1, 1);
        ov_r_p[static_cast<size_t>(p)] = Eigen::MatrixXcd::Ones(1, 1);
    }

    for (int q = p - 1; q >= 1; --q) {
        ov_r_n[static_cast<size_t>(q)] = step_overlap_right_exact(
            ov_r_n[static_cast<size_t>(q + 1)], out_hat_next[static_cast<size_t>(q)], hat_n[static_cast<size_t>(q)]
        );
        const Eigen::MatrixXcd ov_r_t = ov_r_n[static_cast<size_t>(q)].transpose();
        r_h[static_cast<size_t>(q)] = contract_right_step_asym(
            h_eff, masks, r_h[static_cast<size_t>(q + 1)], ov_r_t,
            out_hat_next[static_cast<size_t>(q)], hat_n[static_cast<size_t>(q)], q
        );
        if (use_prev) {
            ov_r_p[static_cast<size_t>(q)] = step_overlap_right_exact(
                ov_r_p[static_cast<size_t>(q + 1)], out_hat_next[static_cast<size_t>(q)], (*hat_prev)[static_cast<size_t>(q)]
            );
        }
    }

    double last_nu = 0.0;
    for (int sw = 0; sw < std::max(2, n_fit_sweeps); ++sw) {
        for (int k = 0; k < p - 1; ++k) {
            const int dl = static_cast<int>(out_hat_next[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(out_hat_next[static_cast<size_t>(k + 1)][0].cols());
            TwoSiteBlock rhs;
            for (int s = 0; s < 4; ++s) rhs[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);

            const Eigen::MatrixXcd ov_r_k2_t = ov_r_n[static_cast<size_t>(k + 2)].transpose();
            add_projected_2site_heff_asym(
                c_h, h_eff, masks, *l_h[static_cast<size_t>(k)], ov_l_n[static_cast<size_t>(k)],
                hat_n[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k + 1)],
                *r_h[static_cast<size_t>(k + 2)], ov_r_k2_t, k, rhs
            );
            add_projected_2site_ket(
                cd(c_n, 0.0), ov_l_n[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k)],
                hat_n[static_cast<size_t>(k + 1)], ov_r_n[static_cast<size_t>(k + 2)], rhs
            );
            if (use_prev) {
                add_projected_2site_ket(
                    cd(c_prev, 0.0), ov_l_p[static_cast<size_t>(k)], (*hat_prev)[static_cast<size_t>(k)],
                    (*hat_prev)[static_cast<size_t>(k + 1)], ov_r_p[static_cast<size_t>(k + 2)], rhs
                );
            }

            SiteTensor ak, bk1;
            double s_vn = 0.0, tr_w = 0.0;
            last_nu = split_two_site_jacobi_unit(rhs, chi_dyn, /*moving_right=*/true, ak, bk1, s_vn, tr_w);
            if (last_nu <= 1.0e-28) return 0.0;
            out_hat_next[static_cast<size_t>(k)] = std::move(ak);
            out_hat_next[static_cast<size_t>(k + 1)] = std::move(bk1);

            ov_l_n[static_cast<size_t>(k + 1)] = step_overlap_left(
                ov_l_n[static_cast<size_t>(k)], out_hat_next[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k)]
            );
            l_h[static_cast<size_t>(k + 1)] = contract_left_step_asym(
                h_eff, masks, l_h[static_cast<size_t>(k)], ov_l_n[static_cast<size_t>(k + 1)],
                out_hat_next[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k)], k
            );
            if (use_prev) {
                ov_l_p[static_cast<size_t>(k + 1)] = step_overlap_left(
                    ov_l_p[static_cast<size_t>(k)], out_hat_next[static_cast<size_t>(k)], (*hat_prev)[static_cast<size_t>(k)]
                );
            }
        }

        out_max_s_vn = 0.0;
        out_max_trunc = 0.0;
        for (int k = p - 2; k >= 0; --k) {
            const int dl = static_cast<int>(out_hat_next[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(out_hat_next[static_cast<size_t>(k + 1)][0].cols());
            TwoSiteBlock rhs;
            for (int s = 0; s < 4; ++s) rhs[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);

            const Eigen::MatrixXcd ov_r_k2_t = ov_r_n[static_cast<size_t>(k + 2)].transpose();
            add_projected_2site_heff_asym(
                c_h, h_eff, masks, *l_h[static_cast<size_t>(k)], ov_l_n[static_cast<size_t>(k)],
                hat_n[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k + 1)],
                *r_h[static_cast<size_t>(k + 2)], ov_r_k2_t, k, rhs
            );
            add_projected_2site_ket(
                cd(c_n, 0.0), ov_l_n[static_cast<size_t>(k)], hat_n[static_cast<size_t>(k)],
                hat_n[static_cast<size_t>(k + 1)], ov_r_n[static_cast<size_t>(k + 2)], rhs
            );
            if (use_prev) {
                add_projected_2site_ket(
                    cd(c_prev, 0.0), ov_l_p[static_cast<size_t>(k)], (*hat_prev)[static_cast<size_t>(k)],
                    (*hat_prev)[static_cast<size_t>(k + 1)], ov_r_p[static_cast<size_t>(k + 2)], rhs
                );
            }

            SiteTensor ak, bk1;
            double s_vn = 0.0, tr_w = 0.0;
            last_nu = split_two_site_jacobi_unit(rhs, chi_dyn, /*moving_right=*/false, ak, bk1, s_vn, tr_w);
            if (last_nu <= 1.0e-28) return 0.0;
            out_max_s_vn = std::max(out_max_s_vn, s_vn);
            out_max_trunc = std::max(out_max_trunc, tr_w);
            out_hat_next[static_cast<size_t>(k)] = std::move(ak);
            out_hat_next[static_cast<size_t>(k + 1)] = std::move(bk1);

            ov_r_n[static_cast<size_t>(k + 1)] = step_overlap_right_exact(
                ov_r_n[static_cast<size_t>(k + 2)], out_hat_next[static_cast<size_t>(k + 1)], hat_n[static_cast<size_t>(k + 1)]
            );
            const Eigen::MatrixXcd ov_r_t = ov_r_n[static_cast<size_t>(k + 1)].transpose();
            r_h[static_cast<size_t>(k + 1)] = contract_right_step_asym(
                h_eff, masks, r_h[static_cast<size_t>(k + 2)], ov_r_t,
                out_hat_next[static_cast<size_t>(k + 1)], hat_n[static_cast<size_t>(k + 1)], k + 1
            );
            if (use_prev) {
                ov_r_p[static_cast<size_t>(k + 1)] = step_overlap_right_exact(
                    ov_r_p[static_cast<size_t>(k + 2)], out_hat_next[static_cast<size_t>(k + 1)], (*hat_prev)[static_cast<size_t>(k + 1)]
                );
            }
        }
    }
    return last_nu;
}

// ============================================================================
// 4. Symmetric 2-Site Real-Time Krylov TDVP on `BitPackedPauliSumCpp`
// ============================================================================

template <typename MatVecFn>
inline Eigen::VectorXcd krylov_expm_hermitian_step(
    MatVecFn&& apply_h,
    const Eigen::VectorXcd& v_in,
    double e_shift,
    double dt_signed,  // computes `exp(-i * (H - e_shift) * dt_signed) * v_in`
    int max_krylov = 18
) {
    const int dim = static_cast<int>(v_in.size());
    const double nrm = v_in.norm();
    if (nrm <= 1.0e-30 || std::abs(dt_signed) <= 1.0e-16) return v_in;

    if (dim <= 12) {
        Eigen::MatrixXcd hm(dim, dim);
        Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(dim), hc(dim);
        for (int c = 0; c < dim; ++c) {
            ec(c) = cd(1.0, 0.0);
            apply_h(ec, hc);
            hm.col(c) = hc;
            ec(c) = cd(0.0, 0.0);
        }
        hm = 0.5 * (hm + hm.adjoint().eval());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hm);
        Eigen::VectorXcd ph(dim);
        for (int i = 0; i < dim; ++i) {
            ph(i) = std::exp(cd(0.0, -dt_signed * (es.eigenvalues()(i) - e_shift)));
        }
        return es.eigenvectors() * (ph.asDiagonal() * (es.eigenvectors().adjoint() * v_in));
    }

    const int m_st = std::min(std::max(4, max_krylov), dim);
    Eigen::MatrixXcd V(dim, m_st);
    V.col(0) = v_in / nrm;
    std::vector<double> al(static_cast<size_t>(m_st), 0.0);
    std::vector<double> be(static_cast<size_t>(m_st), 0.0);
    Eigen::VectorXcd w(dim);
    int k_used = m_st;

    for (int j = 0; j < m_st; ++j) {
        apply_h(V.col(j), w);
        w.noalias() -= e_shift * V.col(j);
        if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
        const double aj = std::real(V.col(j).dot(w));
        al[static_cast<size_t>(j)] = aj;
        w.noalias() -= aj * V.col(j);
        if (j > 0) {
            Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
            w.noalias() -= V.leftCols(j + 1) * ov;
        }
        const double bj = w.norm();
        if (bj <= 1.0e-13 || j == m_st - 1) {
            k_used = j + 1;
            break;
        }
        be[static_cast<size_t>(j)] = bj;
        V.col(j + 1) = w / bj;
    }

    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
    for (int r = 0; r < k_used; ++r) tm(r, r) = al[static_cast<size_t>(r)];
    for (int r = 0; r + 1 < k_used; ++r) {
        tm(r, r + 1) = be[static_cast<size_t>(r)];
        tm(r + 1, r) = be[static_cast<size_t>(r)];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
    Eigen::VectorXcd ph(k_used);
    for (int i = 0; i < k_used; ++i) {
        ph(i) = std::exp(cd(0.0, -dt_signed * ts.eigenvalues()(i)));
    }
    const Eigen::VectorXcd c_k =
        ts.eigenvectors().cast<cd>() * (ph.asDiagonal() * ts.eigenvectors().row(0).transpose().cast<cd>());
    return nrm * (V.leftCols(k_used) * c_k);
}

// Performs one full symmetric 2-site TDVP step `dt` on right-canonical unit-normalized `tensors`:
//   `|psi(t + dt)> = exp(-i (H_eff - e0) dt) |psi(t)>`!
inline void tdvp2_step_pauli_mps(
    const BitPackedPauliSumCpp& h_eff,
    double e0,
    double dt,
    int chi_dyn,
    int krylov_dim,
    const std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>>& left_masks,
    const std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>>& right_masks,
    std::vector<SiteTensor>& tensors,
    double& out_max_s_vn,
    double& out_max_trunc
) {
    const int p = h_eff.num_qubits;
    const int m_terms = h_eff.num_terms;
    const double half_dt = 0.5 * dt;
    out_max_s_vn = 0.0;
    out_max_trunc = 0.0;

    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_envs(static_cast<size_t>(p + 1));
    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_envs(static_cast<size_t>(p + 1));
    l_envs[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
    r_envs[static_cast<size_t>(p)].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
    for (int q = p - 1; q >= 1; --q) {
        r_envs[static_cast<size_t>(q)] =
            camps_parallel::contract_right_step(h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q);
    }

    auto evolve_two_site = [&](int k, double dt_step) {
        const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
        const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
        const int vec_dim = 4 * dl * dr;
        const int blk_sz = dl * dr;

        std::array<double, 16> pure_weights{};
        bool has_pure = false;
        std::vector<std::pair<int, Eigen::MatrixXcd>> left_collapsed, right_collapsed;
        std::array<Eigen::MatrixXcd, 16> l_sum_acc, r_sum_acc;
        std::array<bool, 16> has_l_acc{}, has_r_acc{};
        struct GenTerm {
            double w;
            const cd* L_ptr;
            const cd* R_ptr;
        };
        std::array<std::vector<GenTerm>, 16> gen_groups;

        const auto& lm = left_masks[static_cast<size_t>(k)];
        const auto& rm = right_masks[static_cast<size_t>(k + 2)];
        const auto& l_slab = *l_envs[static_cast<size_t>(k)];
        const auto& r_slab = *r_envs[static_cast<size_t>(k + 2)];
        for (int r = 0; r < m_terms; ++r) {
            const double sw = h_eff.signed_weight(r);
            if (sw == 0.0) continue;
            bool lid = true, rid = true;
            for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                const uint64_t supp = h_eff.x_words[static_cast<size_t>(r)][static_cast<size_t>(w)]
                                      | h_eff.z_words[static_cast<size_t>(r)][static_cast<size_t>(w)];
                if (supp & lm[static_cast<size_t>(w)]) lid = false;
                if (supp & rm[static_cast<size_t>(w)]) rid = false;
            }
            const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
            if (lid && rid) {
                pure_weights[static_cast<size_t>(pc)] += sw;
                has_pure = true;
            } else if (lid && !rid) {
                if (!has_r_acc[static_cast<size_t>(pc)]) {
                    r_sum_acc[static_cast<size_t>(pc)] = sw * r_slab.mat(r);
                    has_r_acc[static_cast<size_t>(pc)] = true;
                } else {
                    r_sum_acc[static_cast<size_t>(pc)].noalias() += sw * r_slab.mat(r);
                }
            } else if (!lid && rid) {
                if (!has_l_acc[static_cast<size_t>(pc)]) {
                    l_sum_acc[static_cast<size_t>(pc)] = sw * l_slab.mat(r);
                    has_l_acc[static_cast<size_t>(pc)] = true;
                } else {
                    l_sum_acc[static_cast<size_t>(pc)].noalias() += sw * l_slab.mat(r);
                }
            } else {
                gen_groups[static_cast<size_t>(pc)].push_back({sw, l_slab.mat(r).data(), r_slab.mat(r).data()});
            }
        }

        std::vector<camps_parallel::FlatGenTerm> flat_gen;
        std::array<bool, 16> has_gen_pc{};
        for (int pc = 0; pc < 16; ++pc) {
            if (has_l_acc[static_cast<size_t>(pc)]) left_collapsed.emplace_back(pc, std::move(l_sum_acc[static_cast<size_t>(pc)]));
            if (has_r_acc[static_cast<size_t>(pc)]) right_collapsed.emplace_back(pc, std::move(r_sum_acc[static_cast<size_t>(pc)]));
            if (!gen_groups[static_cast<size_t>(pc)].empty()) {
                has_gen_pc[static_cast<size_t>(pc)] = true;
                for (const auto& gt : gen_groups[static_cast<size_t>(pc)]) flat_gen.push_back({pc, gt.w, gt.L_ptr, gt.R_ptr});
            }
        }

        TwoSiteBlock p_th;
        std::array<TwoSiteBlock, 16> p_th_by_pc;
        auto mv2 = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
            TwoSiteBlock th_in, th_out;
            for (int s = 0; s < 4; ++s) {
                th_in[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                th_out[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
            }
            if (has_pure) {
                for (int pc = 0; pc < 16; ++pc) {
                    const double pw = pure_weights[static_cast<size_t>(pc)];
                    if (pw == 0.0) continue;
                    detail_graph_camps::apply_2q_pauli_block(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) th_out[static_cast<size_t>(s)].noalias() += pw * p_th[static_cast<size_t>(s)];
                }
            }
            for (const auto& [pc, r_sum] : right_collapsed) {
                detail_graph_camps::apply_2q_pauli_block(th_in, pc, p_th);
                for (int s = 0; s < 4; ++s) th_out[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * r_sum;
            }
            for (const auto& [pc, l_sum] : left_collapsed) {
                detail_graph_camps::apply_2q_pauli_block(th_in, pc, p_th);
                for (int s = 0; s < 4; ++s) th_out[static_cast<size_t>(s)].noalias() += l_sum * p_th[static_cast<size_t>(s)];
            }
            if (!flat_gen.empty()) {
                for (int pc = 0; pc < 16; ++pc) {
                    if (has_gen_pc[static_cast<size_t>(pc)]) {
                        detail_graph_camps::apply_2q_pauli_block(th_in, pc, p_th_by_pc[static_cast<size_t>(pc)]);
                    }
                }
                camps_parallel::accumulate_gen_terms_parallel(flat_gen, p_th_by_pc, dl, dr, th_out);
            }
            vout.resize(vec_dim);
            for (int s = 0; s < 4; ++s) {
                std::copy_n(th_out[static_cast<size_t>(s)].data(), blk_sz, vout.data() + s * blk_sz);
            }
        };

        TwoSiteBlock th0;
        th0[0].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][0];
        th0[1].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][1];
        th0[2].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][0];
        th0[3].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][1];

        Eigen::VectorXcd v_init(vec_dim);
        for (int s = 0; s < 4; ++s) {
            std::copy_n(th0[static_cast<size_t>(s)].data(), blk_sz, v_init.data() + s * blk_sz);
        }
        const Eigen::VectorXcd v_ev = krylov_expm_hermitian_step(mv2, v_init, e0, dt_step, krylov_dim);
        TwoSiteBlock th_ev;
        for (int s = 0; s < 4; ++s) {
            th_ev[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v_ev.data() + s * blk_sz, dl, dr);
        }
        return th_ev;
    };

    auto evolve_one_site_backward = [&](int q, double dt_back) {
        // Evolves 1-site tensor `tensors[q]` by `exp(-i (H_eff^{(1)}(q) - e0) dt_back)` where `dt_back = -half_dt`!
        const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
        const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
        const int blk_sz = dl * dr;
        const int vec_dim = 2 * blk_sz;
        const auto& l_slab = *l_envs[static_cast<size_t>(q)];
        const auto& r_slab = *r_envs[static_cast<size_t>(q + 1)];

        auto mv1 = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
            Eigen::Map<const Eigen::MatrixXcd> x0(vin.data(), dl, dr);
            Eigen::Map<const Eigen::MatrixXcd> x1(vin.data() + blk_sz, dl, dr);
            Eigen::MatrixXcd y0 = Eigen::MatrixXcd::Zero(dl, dr);
            Eigen::MatrixXcd y1 = Eigen::MatrixXcd::Zero(dl, dr);
            Eigen::MatrixXcd p0(dl, dr), p1(dl, dr);
            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                const int pc = h_eff.pauli_at(r, q);
                auto lm = l_slab.mat(r);
                auto rm = r_slab.mat(r);
                if (pc == 0) {
                    p0.noalias() = x0 * rm;
                    p1.noalias() = x1 * rm;
                } else if (pc == 1) {
                    p0.noalias() = x1 * rm;
                    p1.noalias() = x0 * rm;
                } else if (pc == 2) {
                    p0.noalias() = x0 * rm;
                    p1.noalias() = -x1 * rm;
                } else {
                    p0.noalias() = cd(0.0, -1.0) * (x1 * rm);
                    p1.noalias() = cd(0.0, +1.0) * (x0 * rm);
                }
                y0.noalias() += sw * (lm * p0);
                y1.noalias() += sw * (lm * p1);
            }
            vout.resize(vec_dim);
            std::copy_n(y0.data(), blk_sz, vout.data());
            std::copy_n(y1.data(), blk_sz, vout.data() + blk_sz);
        };

        Eigen::VectorXcd v_init(vec_dim);
        std::copy_n(tensors[static_cast<size_t>(q)][0].data(), blk_sz, v_init.data());
        std::copy_n(tensors[static_cast<size_t>(q)][1].data(), blk_sz, v_init.data() + blk_sz);
        Eigen::VectorXcd v_ev = krylov_expm_hermitian_step(mv1, v_init, e0, dt_back, krylov_dim);
        const double vn = v_ev.norm();
        if (vn > 1.0e-30) v_ev /= vn;
        tensors[static_cast<size_t>(q)][0] = Eigen::Map<const Eigen::MatrixXcd>(v_ev.data(), dl, dr);
        tensors[static_cast<size_t>(q)][1] = Eigen::Map<const Eigen::MatrixXcd>(v_ev.data() + blk_sz, dl, dr);
    };

    double sw_max = 0.0;
    for (int r = 0; r < m_terms; ++r) {
        sw_max = std::max(sw_max, std::abs(h_eff.signed_weight(r)));
    }

    // Helper: split `th_ev` with exact zero-state-error White/CBE tangent subspace expansion
    // whenever `k_0 < max_cut_rank` and `h_eff` contains terms crossing cut `k + 1` (e.g. periodic wrap bonds).
    auto split_with_subspace_expansion = [&](
        int k,
        const TwoSiteBlock& th_ev,
        bool moving_right,
        SiteTensor& ak,
        SiteTensor& bk1,
        double& s_vn,
        double& tr_w
    ) {
        split_two_site_jacobi_unit(th_ev, chi_dyn, moving_right, ak, bk1, s_vn, tr_w);
        const int dl = static_cast<int>(th_ev[0].rows());
        const int dr = static_cast<int>(th_ev[0].cols());
        const int k0 = static_cast<int>(ak[0].cols());
        const int n_q_cut = std::min(k + 1, p - 1 - k);
        const int max_cut_rank = (n_q_cut < 20) ? std::min(chi_dyn, 1 << n_q_cut) : chi_dyn;
        if (k0 >= max_cut_rank || sw_max <= 1.0e-30) return;

        Eigen::MatrixXcd m_mat(2 * dl, 2 * dr);
        m_mat.block(0, 0, dl, dr) = th_ev[0];
        m_mat.block(0, dr, dl, dr) = th_ev[1];
        m_mat.block(dl, 0, dl, dr) = th_ev[2];
        m_mat.block(dl, dr, dl, dr) = th_ev[3];
        const double m_nrm = m_mat.norm();
        if (m_nrm <= 1.0e-30) return;
        m_mat /= m_nrm;

        if (moving_right) {
            const int target_cap = std::min(max_cut_rank, 2 * dl);
            if (k0 >= target_cap) return;
            Eigen::MatrixXcd u0(2 * dl, k0);
            u0.topRows(dl) = ak[0];
            u0.bottomRows(dl) = ak[1];

            Eigen::MatrixXcd g_ext = Eigen::MatrixXcd::Zero(2 * dl, 2 * dl);
            const auto& r_mask = right_masks[static_cast<size_t>(k + 1)];
            const auto& l_slab = *l_envs[static_cast<size_t>(k)];
            Eigen::MatrixXcd x_r(2 * dl, 2 * dr);
            bool any_cross = false;
            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                const double w_rel = sw / sw_max;
                if (std::abs(w_rel) <= 1.0e-15) continue;
                bool has_right = false;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    const uint64_t supp = h_eff.x_words[static_cast<size_t>(r)][static_cast<size_t>(w)]
                                          | h_eff.z_words[static_cast<size_t>(r)][static_cast<size_t>(w)];
                    if (supp & r_mask[static_cast<size_t>(w)]) {
                        has_right = true;
                        break;
                    }
                }
                if (!has_right) continue;
                const auto lm_r = l_slab.mat(r);
                const int pc_k = h_eff.pauli_at(r, k);
                if (pc_k == 0) {
                    x_r.topRows(dl).noalias() = lm_r * m_mat.topRows(dl);
                    x_r.bottomRows(dl).noalias() = lm_r * m_mat.bottomRows(dl);
                } else if (pc_k == 1) {
                    x_r.topRows(dl).noalias() = lm_r * m_mat.bottomRows(dl);
                    x_r.bottomRows(dl).noalias() = lm_r * m_mat.topRows(dl);
                } else if (pc_k == 2) {
                    x_r.topRows(dl).noalias() = lm_r * m_mat.topRows(dl);
                    x_r.bottomRows(dl).noalias() = -(lm_r * m_mat.bottomRows(dl));
                } else {
                    x_r.topRows(dl).noalias() = cd(0.0, -1.0) * (lm_r * m_mat.bottomRows(dl));
                    x_r.bottomRows(dl).noalias() = cd(0.0, +1.0) * (lm_r * m_mat.topRows(dl));
                }
                // Two-pass orthogonal projection onto (I - u0 * u0^H)
                x_r.noalias() -= u0 * (u0.adjoint() * x_r);
                x_r.noalias() -= u0 * (u0.adjoint() * x_r);
                const double wxn2 = (w_rel * w_rel) * x_r.squaredNorm();
                if (wxn2 > 1.0e-22) {
                    g_ext.noalias() += (w_rel * w_rel) * (x_r * x_r.adjoint());
                    any_cross = true;
                }
            }
            if (!any_cross) return;
            g_ext = 0.5 * (g_ext + g_ext.adjoint().eval());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(g_ext);
            const auto& evals = es.eigenvalues();
            const double ev_max = evals(2 * dl - 1);
            if (ev_max <= 1.0e-22) return;
            const double ev_cut = std::max(1.0e-22, 1.0e-22 * ev_max);
            const int max_add = target_cap - k0;
            std::vector<Eigen::VectorXcd> ext_cols;
            ext_cols.reserve(static_cast<size_t>(max_add));
            for (int i = 2 * dl - 1; i >= 0 && static_cast<int>(ext_cols.size()) < max_add; --i) {
                if (evals(i) <= ev_cut) break;
                Eigen::VectorXcd col = es.eigenvectors().col(i);
                // Two-pass Gram-Schmidt against `u0` and accepted `ext_cols`
                col.noalias() -= u0 * (u0.adjoint() * col);
                for (const auto& prev : ext_cols) col.noalias() -= prev * prev.dot(col);
                const double cn1 = col.norm();
                if (cn1 <= 1.0e-6) continue;
                col /= cn1;
                col.noalias() -= u0 * (u0.adjoint() * col);
                for (const auto& prev : ext_cols) col.noalias() -= prev * prev.dot(col);
                const double cn2 = col.norm();
                if (cn2 > 0.5) {
                    ext_cols.push_back(col / cn2);
                }
            }
            if (ext_cols.empty()) return;
            const int k_new = k0 + static_cast<int>(ext_cols.size());
            Eigen::MatrixXcd u_full(2 * dl, k_new);
            u_full.leftCols(k0) = u0;
            for (size_t j = 0; j < ext_cols.size(); ++j) {
                u_full.col(k0 + static_cast<int>(j)) = ext_cols[j];
            }
            Eigen::MatrixXcd b0_new = Eigen::MatrixXcd::Zero(k_new, dr);
            Eigen::MatrixXcd b1_new = Eigen::MatrixXcd::Zero(k_new, dr);
            b0_new.topRows(k0) = bk1[0];
            b1_new.topRows(k0) = bk1[1];
            ak[0] = u_full.topRows(dl);
            ak[1] = u_full.bottomRows(dl);
            bk1[0] = std::move(b0_new);
            bk1[1] = std::move(b1_new);
        } else {
            const int target_cap = std::min(max_cut_rank, 2 * dr);
            if (k0 >= target_cap) return;
            Eigen::MatrixXcd v0(2 * dr, k0);
            v0.topRows(dr) = bk1[0].adjoint();
            v0.bottomRows(dr) = bk1[1].adjoint();

            Eigen::MatrixXcd g_ext = Eigen::MatrixXcd::Zero(2 * dr, 2 * dr);
            const auto& l_mask = left_masks[static_cast<size_t>(k + 1)];
            const auto& r_slab = *r_envs[static_cast<size_t>(k + 2)];
            Eigen::MatrixXcd x_r(2 * dl, 2 * dr);
            bool any_cross = false;
            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                const double w_rel = sw / sw_max;
                if (std::abs(w_rel) <= 1.0e-15) continue;
                bool has_left = false;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    const uint64_t supp = h_eff.x_words[static_cast<size_t>(r)][static_cast<size_t>(w)]
                                          | h_eff.z_words[static_cast<size_t>(r)][static_cast<size_t>(w)];
                    if (supp & l_mask[static_cast<size_t>(w)]) {
                        has_left = true;
                        break;
                    }
                }
                if (!has_left) continue;
                const auto rm_r = r_slab.mat(r);
                const int pc_k1 = h_eff.pauli_at(r, k + 1);
                if (pc_k1 == 0) {
                    x_r.leftCols(dr).noalias() = m_mat.leftCols(dr) * rm_r;
                    x_r.rightCols(dr).noalias() = m_mat.rightCols(dr) * rm_r;
                } else if (pc_k1 == 1) {
                    x_r.leftCols(dr).noalias() = m_mat.rightCols(dr) * rm_r;
                    x_r.rightCols(dr).noalias() = m_mat.leftCols(dr) * rm_r;
                } else if (pc_k1 == 2) {
                    x_r.leftCols(dr).noalias() = m_mat.leftCols(dr) * rm_r;
                    x_r.rightCols(dr).noalias() = -(m_mat.rightCols(dr) * rm_r);
                } else {
                    x_r.leftCols(dr).noalias() = cd(0.0, -1.0) * (m_mat.rightCols(dr) * rm_r);
                    x_r.rightCols(dr).noalias() = cd(0.0, +1.0) * (m_mat.leftCols(dr) * rm_r);
                }
                // Two-pass orthogonal projection onto (I - v0 * v0^H)
                x_r.noalias() -= (x_r * v0) * v0.adjoint();
                x_r.noalias() -= (x_r * v0) * v0.adjoint();
                const double wxn2 = (w_rel * w_rel) * x_r.squaredNorm();
                if (wxn2 > 1.0e-22) {
                    g_ext.noalias() += (w_rel * w_rel) * (x_r.adjoint() * x_r);
                    any_cross = true;
                }
            }
            if (!any_cross) return;
            g_ext = 0.5 * (g_ext + g_ext.adjoint().eval());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(g_ext);
            const auto& evals = es.eigenvalues();
            const double ev_max = evals(2 * dr - 1);
            if (ev_max <= 1.0e-22) return;
            const double ev_cut = std::max(1.0e-22, 1.0e-22 * ev_max);
            const int max_add = target_cap - k0;
            std::vector<Eigen::VectorXcd> ext_cols;
            ext_cols.reserve(static_cast<size_t>(max_add));
            for (int i = 2 * dr - 1; i >= 0 && static_cast<int>(ext_cols.size()) < max_add; --i) {
                if (evals(i) <= ev_cut) break;
                Eigen::VectorXcd col = es.eigenvectors().col(i);
                // Two-pass Gram-Schmidt against `v0` and accepted `ext_cols`
                col.noalias() -= v0 * (v0.adjoint() * col);
                for (const auto& prev : ext_cols) col.noalias() -= prev * prev.dot(col);
                const double cn1 = col.norm();
                if (cn1 <= 1.0e-6) continue;
                col /= cn1;
                col.noalias() -= v0 * (v0.adjoint() * col);
                for (const auto& prev : ext_cols) col.noalias() -= prev * prev.dot(col);
                const double cn2 = col.norm();
                if (cn2 > 0.5) {
                    ext_cols.push_back(col / cn2);
                }
            }
            if (ext_cols.empty()) return;
            const int k_new = k0 + static_cast<int>(ext_cols.size());
            Eigen::MatrixXcd v_full(2 * dr, k_new);
            v_full.leftCols(k0) = v0;
            for (size_t j = 0; j < ext_cols.size(); ++j) {
                v_full.col(k0 + static_cast<int>(j)) = ext_cols[j];
            }
            Eigen::MatrixXcd a0_new = Eigen::MatrixXcd::Zero(dl, k_new);
            Eigen::MatrixXcd a1_new = Eigen::MatrixXcd::Zero(dl, k_new);
            a0_new.leftCols(k0) = ak[0];
            a1_new.leftCols(k0) = ak[1];
            ak[0] = std::move(a0_new);
            ak[1] = std::move(a1_new);
            bk1[0] = v_full.topRows(dr).adjoint();
            bk1[1] = v_full.bottomRows(dr).adjoint();
        }
    };

    // 1. Left-to-right half-sweep (`k = 0 .. P - 2`)
    for (int k = 0; k < p - 1; ++k) {
        TwoSiteBlock th_ev = evolve_two_site(k, +half_dt);
        SiteTensor ak, bk1;
        double s_vn = 0.0, tr_w = 0.0;
        split_with_subspace_expansion(k, th_ev, /*moving_right=*/true, ak, bk1, s_vn, tr_w);
        out_max_s_vn = std::max(out_max_s_vn, s_vn);
        out_max_trunc = std::max(out_max_trunc, tr_w);
        tensors[static_cast<size_t>(k)] = std::move(ak);
        tensors[static_cast<size_t>(k + 1)] = std::move(bk1);
        l_envs[static_cast<size_t>(k + 1)] =
            camps_parallel::contract_left_step(h_eff, l_envs[static_cast<size_t>(k)], tensors[static_cast<size_t>(k)], k);
        if (k < p - 2) {
            evolve_one_site_backward(k + 1, -half_dt);
        }
    }

    // 2. Right-to-left half-sweep (`k = P - 2 .. 0`)
    for (int k = p - 2; k >= 0; --k) {
        TwoSiteBlock th_ev = evolve_two_site(k, +half_dt);
        SiteTensor ak, bk1;
        double s_vn = 0.0, tr_w = 0.0;
        split_with_subspace_expansion(k, th_ev, /*moving_right=*/false, ak, bk1, s_vn, tr_w);
        out_max_s_vn = std::max(out_max_s_vn, s_vn);
        out_max_trunc = std::max(out_max_trunc, tr_w);
        tensors[static_cast<size_t>(k)] = std::move(ak);
        tensors[static_cast<size_t>(k + 1)] = std::move(bk1);
        r_envs[static_cast<size_t>(k + 1)] =
            camps_parallel::contract_right_step(h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1);
        if (k > 0) {
            evolve_one_site_backward(k, -half_dt);
        }
    }
}

// ============================================================================
// 5. Shared Ground-State CAMPS Driver & Top-Level Chebyshev / TDVP2 Kernels
// ============================================================================

struct PreparedCampsGroundStateCpp {
    int p = 0;
    double e0 = 0.0;
    double e_weyl_upper = 0.0;
    double e_weyl_lower = 0.0;
    double gs_half_cut_entropy = 0.0;
    int gs_disentangle_moves = 0;
    int gs_num_clifford_gates = 0;
    BitPackedPauliSumCpp h_eff;
    std::vector<CliffordGateOp> clifford_gates;
    std::vector<SiteTensor> phi0;
    // Transformed single-site Paulis `C_0^dag sigma_j^b C_0` (`row = 3 * j + b`, `b in {0=X, 1=Y, 2=Z}`)
    BitPackedPauliSumCpp site_paulis_eff;
    // `<Phi_0 | C_0^dag sigma_j^b C_0 | Phi_0>` (`3 * P`)
    Eigen::VectorXd site_pauli_means;
};

inline PreparedCampsGroundStateCpp prepare_camps_ground_state(
    const BitPackedPauliSumCpp& h_phys,
    const BitPackedPauliSumCpp& stab_phys,
    int chi_gs,
    int gs_sweeps,
    int gs_polish_sweeps,
    int gs_trials,
    int gs_mode,  // 0 = mps, 1 = camps, 2 = camps_flux, 3 = flux_mps
    uint64_t seed
) {
    const int p = h_phys.num_qubits;
    if (p < 2 || p > 128) {
        throw std::invalid_argument("T=0 MPS/CAMPS dynamics requires 2 <= P <= 128 spins.");
    }
    const double e_weyl_hi = compute_weyl_upper_energy_bound(h_phys, +1.0);
    const double e_weyl_lo = -compute_weyl_upper_energy_bound(h_phys, -1.0);

    const bool use_flux = ((gs_mode == 2 || gs_mode == 3) && stab_phys.num_terms > 0);
    const bool allow_cl2 = (gs_mode == 1 || gs_mode == 2);
    std::vector<CliffordGateOp> base_gates;
    BitPackedPauliSumCpp base_h = h_phys;
    if (use_flux) {
        auto [fg, tq, ir] = build_stabilizer_disentangler_cpp(stab_phys);
        (void)tq;
        (void)ir;
        base_gates = std::move(fg);
        base_h.conjugate_gates_in_place(base_gates, true);
    }
    const auto& cl2_cosets = allow_cl2 ? get_cl2_entangling_cosets_cpp() : std::vector<Cl2CosetCpp>{};

    const int n_tr = std::max(1, gs_trials);
    struct TrialOut {
        double e = std::numeric_limits<double>::infinity();
        BitPackedPauliSumCpp h_eff;
        std::vector<CliffordGateOp> gates;
        std::vector<SiteTensor> tensors;
        Eigen::VectorXd bond_s;
        int moves = 0;
    };
    std::vector<TrialOut> tr_outs(static_cast<size_t>(n_tr));

    parallel_for_std_threads(static_cast<size_t>(n_tr), [&](size_t ti) {
        ScopedParallelNestingGuard nest(n_tr > 1);
        TrialOut to;
        // When `gs_mode == 2` (`camps_flux`) and `n_tr >= 2`, diversify odd trials with unpinned `Cl_2` CAMPS
        // so small periodic tori whose ground state lies in a non-zero-flux homology sector never trap!
        const bool trial_use_flux = use_flux && !(gs_mode == 2 && n_tr >= 2 && (ti % 2 == 1));
        to.h_eff = trial_use_flux ? base_h : h_phys;
        to.gates = trial_use_flux ? base_gates : std::vector<CliffordGateOp>{};
        const uint64_t t_seed = seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(ti);
        to.tensors = make_random_right_canonical_mps(p, std::min(8, std::max(2, chi_gs)), t_seed);
        std::vector<double> hist;
        detail_graph_camps::run_two_site_pauli_camps_sweeps(
            p, to.h_eff, to.gates, to.tensors, cl2_cosets, allow_cl2,
            std::max(2, chi_gs), std::max(2, gs_sweeps), std::max(1, gs_polish_sweeps),
            24, 1.0e-9, 0.0, static_cast<int>(ti), n_tr, to.bond_s, hist, to.moves
        );
        detail_graph_camps::right_canonicalize_mps(to.tensors);
        to.e = camps_parallel::eval_pauli_expectations(to.h_eff, to.tensors).sum();
        tr_outs[ti] = std::move(to);
    });

    int best_i = 0;
    for (int i = 1; i < n_tr; ++i) {
        if (tr_outs[static_cast<size_t>(i)].e < tr_outs[static_cast<size_t>(best_i)].e) best_i = i;
    }

    auto& winner = tr_outs[static_cast<size_t>(best_i)];
    PreparedCampsGroundStateCpp prep;
    prep.p = p;
    prep.e0 = winner.e;
    prep.e_weyl_upper = std::max(winner.e, e_weyl_hi);
    prep.e_weyl_lower = std::min(winner.e, e_weyl_lo);
    prep.gs_half_cut_entropy =
        (winner.bond_s.size() > 0) ? winner.bond_s(std::max<Eigen::Index>(0, p / 2 - 1)) : 0.0;
    prep.gs_disentangle_moves = winner.moves;
    prep.gs_num_clifford_gates = static_cast<int>(winner.gates.size());
    prep.h_eff = std::move(winner.h_eff);
    prep.clifford_gates = std::move(winner.gates);
    prep.phi0 = std::move(winner.tensors);

    // Build `3 * P` single-site Pauli strings `(X_0, Y_0, Z_0, X_1, Y_1, Z_1, ...)` and conjugate by `C_0`!
    BitPackedPauliSumCpp sp(p);
    for (int j = 0; j < p; ++j) {
        sp.add_term(1.0, {{j, 1}});  // b = 0 -> X_j
        sp.add_term(1.0, {{j, 3}});  // b = 1 -> Y_j
        sp.add_term(1.0, {{j, 2}});  // b = 2 -> Z_j
    }
    if (!prep.clifford_gates.empty()) {
        sp.conjugate_gates_in_place(prep.clifford_gates, true);
    }
    prep.site_pauli_means = camps_parallel::eval_pauli_expectations(sp, prep.phi0);
    prep.site_paulis_eff = std::move(sp);
    return prep;
}

struct ChebyshevDynamicsCppOut {
    double e0 = 0.0;
    double e_weyl_upper = 0.0;
    double a_scale = 1.0;
    double b_shift = 0.0;
    double gs_half_cut_entropy = 0.0;
    int gs_disentangle_moves = 0;
    int gs_num_clifford_gates = 0;
    double max_dyn_entropy = 0.0;
    double max_trunc_weight = 0.0;
    double max_doubling_audit_error = 0.0;
    RowMajorMatd init_fit_norm_sq;          // `(N_q, 3)` `||psi_fit^{(q, b)}||^2`
    std::vector<cd> moments_q_ab_n;         // `(N_q * 3 * 3 * n_cheb)` flattened `[iq, a, b, n]`
};

// Evaluates `mu_n^{ab}(q) = <chi_{q, a} | T_n(tilde_H) | chi_{q, b}>` across `N_q` wavevectors!
// `pauli_site_coeffs` has shape `(3 * P, 3)`: row `alpha * P + j` gives `(c_x, c_y, c_z)` for `O_{j, alpha}`.
// `q_phases` has shape `(N_q, P)`: `exp(+i q . R_j) / sqrt(P)`.
inline ChebyshevDynamicsCppOut run_camps_chebyshev_moments_impl(
    const BitPackedPauliSumCpp& h_phys,
    const BitPackedPauliSumCpp& stab_phys,
    const Eigen::Ref<const RowMajorMatd>& pauli_site_coeffs,
    const Eigen::Ref<const RowMajorMatcd>& q_phases,
    int chi_gs,
    int chi_dyn,
    int n_cheb,
    int gs_sweeps,
    int gs_polish_sweeps,
    int gs_trials,
    int gs_mode,
    int n_fit_sweeps,
    double energy_ceiling_override,
    uint64_t seed
) {
    const int p = h_phys.num_qubits;
    const int n_q = static_cast<int>(q_phases.rows());
    const int n_mom = std::max(4, n_cheb);
    if (pauli_site_coeffs.rows() != 3 * p || pauli_site_coeffs.cols() != 3) {
        throw std::invalid_argument("pauli_site_coeffs must have shape (3 * num_qubits, 3).");
    }
    if (q_phases.cols() != p) {
        throw std::invalid_argument("q_phases must have num_qubits columns.");
    }

    PreparedCampsGroundStateCpp prep = prepare_camps_ground_state(
        h_phys, stab_phys, chi_gs, gs_sweeps, gs_polish_sweeps, gs_trials, gs_mode, seed
    );

    const bool has_ceil = std::isfinite(energy_ceiling_override) && (energy_ceiling_override > prep.e0 + 1.0e-12);
    const double e_top = has_ceil ? energy_ceiling_override : prep.e_weyl_upper;
    const double e_scale_ref = std::max(
        std::abs(prep.e0),
        std::max(std::abs(prep.e_weyl_upper), std::abs(prep.e_weyl_lower))
    );
    const double e_span_min = std::max(1.0e-12, 1.0e-6 * e_scale_ref);
    const double w_hi = std::max(e_span_min, e_top - prep.e0);
    const double w_lo = std::min(0.0, prep.e_weyl_lower - prep.e0);
    // Map `[w_lo, w_hi]` into `[-0.97, +0.97]` so ALL `2^P` eigenvalues satisfy `|tilde_lambda| <= 0.97 < 1`
    // regardless of variational `chi_gs` truncation!
    constexpr double eps_margin = 0.03;
    const double b_shift = 0.5 * (w_hi + w_lo);
    const double a_scale = 0.5 * (w_hi - w_lo) / (1.0 - eps_margin);

    const PauliSupportMasksCpp heff_masks = build_pauli_support_masks(prep.h_eff);

    // Precompute the `3 * P` single-Pauli-excited MPSs `P_{j, b} |Phi_0>` (`O(3 P^2 chi_gs^2)`, tiny!)
    std::vector<std::vector<SiteTensor>> pauli_phi0(static_cast<size_t>(3 * p));
    for (int r = 0; r < 3 * p; ++r) {
        pauli_phi0[static_cast<size_t>(r)] = apply_pauli_row_to_mps(prep.site_paulis_eff, r, prep.phi0);
    }

    ChebyshevDynamicsCppOut out;
    out.e0 = prep.e0;
    out.e_weyl_upper = prep.e_weyl_upper;
    out.a_scale = a_scale;
    out.b_shift = b_shift;
    out.gs_half_cut_entropy = prep.gs_half_cut_entropy;
    out.gs_disentangle_moves = prep.gs_disentangle_moves;
    out.gs_num_clifford_gates = prep.gs_num_clifford_gates;
    out.init_fit_norm_sq = RowMajorMatd::Zero(n_q, 3);
    out.moments_q_ab_n.assign(static_cast<size_t>(n_q * 9 * n_mom), cd(0.0, 0.0));

    const int n_qa = 3 * n_q;
    std::vector<std::array<std::vector<SiteTensor>, 3>> hat_t0_all(static_cast<size_t>(n_q));
    std::vector<std::array<double, 3>> nu0_all(static_cast<size_t>(n_q), std::array<double, 3>{{0.0, 0.0, 0.0}});

    // 1. Fit `|chi_{q, alpha}> = nu_0^{(q, alpha)} |hat_t_0^{(q, alpha)}>` in parallel across all `3 * N_q` pairs!
    parallel_for_std_threads(static_cast<size_t>(n_qa), [&](size_t qa_sz) {
        ScopedParallelNestingGuard nest(n_qa > 1);
        const int iq = static_cast<int>(qa_sz) / 3;
        const int alpha = static_cast<int>(qa_sz) % 3;

        std::vector<cd> lc_coeffs;
        std::vector<std::vector<SiteTensor>> lc_terms;
        lc_coeffs.reserve(static_cast<size_t>(3 * p + 1));
        lc_terms.reserve(static_cast<size_t>(3 * p + 1));
        cd id_shift(0.0, 0.0);

        for (int j = 0; j < p; ++j) {
            const cd ph_j = q_phases(iq, j);
            for (int b = 0; b < 3; ++b) {
                const double c_jb = pauli_site_coeffs(alpha * p + j, b);
                if (std::abs(c_jb) <= 1.0e-15) continue;
                const int r_idx = 3 * j + b;
                lc_coeffs.push_back(ph_j * c_jb);
                lc_terms.push_back(pauli_phi0[static_cast<size_t>(r_idx)]);
                id_shift -= ph_j * (c_jb * prep.site_pauli_means(r_idx));
            }
        }
        if (std::abs(id_shift) > 1.0e-15) {
            lc_coeffs.push_back(id_shift);
            lc_terms.push_back(prep.phi0);
        }
        if (lc_terms.empty()) return;

        const uint64_t fit_seed = seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(iq * 7 + alpha + 1));
        const double nu_val = fit_mps_linear_combination(
            lc_coeffs, lc_terms, std::max(4, chi_dyn), std::max(2, n_fit_sweeps + 1), fit_seed,
            hat_t0_all[static_cast<size_t>(iq)][static_cast<size_t>(alpha)]
        );
        nu0_all[static_cast<size_t>(iq)][static_cast<size_t>(alpha)] = nu_val;
        out.init_fit_norm_sq(iq, alpha) = nu_val * nu_val;
    });

    std::vector<double> qa_max_s(static_cast<size_t>(n_qa), 0.0);
    std::vector<double> qa_max_tr(static_cast<size_t>(n_qa), 0.0);
    std::vector<double> qa_max_dbl_err(static_cast<size_t>(n_qa), 0.0);

    // 2. Run Chebyshev recursion in parallel across all `3 * N_q` `(iq, beta)` chains!
    parallel_for_std_threads(static_cast<size_t>(n_qa), [&](size_t qb_sz) {
        ScopedParallelNestingGuard nest(n_qa > 1);
        const int iq = static_cast<int>(qb_sz) / 3;
        const int beta = static_cast<int>(qb_sz) % 3;
        const auto& nu0 = nu0_all[static_cast<size_t>(iq)];
        const auto& hat_t0 = hat_t0_all[static_cast<size_t>(iq)];
        if (nu0[static_cast<size_t>(beta)] <= 1.0e-15) return;

        double loc_max_s = 0.0, loc_max_tr = 0.0, loc_max_dbl = 0.0;
        auto record_moment = [&](int n_idx, double nu_cur, const std::vector<SiteTensor>& hat_cur) {
            for (int alpha = 0; alpha < 3; ++alpha) {
                if (nu0[static_cast<size_t>(alpha)] <= 1.0e-15) continue;
                const cd ov = (alpha == beta && n_idx == 0)
                                  ? cd(1.0, 0.0)
                                  : mps_inner_product(hat_t0[static_cast<size_t>(alpha)], hat_cur);
                const size_t off = ((static_cast<size_t>(iq) * 3 + static_cast<size_t>(alpha)) * 3 +
                                    static_cast<size_t>(beta)) * static_cast<size_t>(n_mom) +
                                   static_cast<size_t>(n_idx);
                out.moments_q_ab_n[off] = (nu0[static_cast<size_t>(alpha)] * nu_cur) * ov;
            }
        };

        std::vector<double> nu_hist(static_cast<size_t>(n_mom), 0.0);
        nu_hist[0] = nu0[static_cast<size_t>(beta)];
        record_moment(0, nu_hist[0], hat_t0[static_cast<size_t>(beta)]);

        std::vector<SiteTensor> hat_prev = hat_t0[static_cast<size_t>(beta)];
        double nu_prev = nu_hist[0];
        std::vector<SiteTensor> hat_cur;
        double nu_cur = 0.0;

        // `n = 1`: `|t_1> = [(H_eff - E_0 - b_shift) / a_scale] |t_0>`
        {
            double s_vn = 0.0, tr_w = 0.0;
            nu_cur = chebyshev_variational_step_mps(
                prep.h_eff,
                heff_masks,
                nu_prev / a_scale,
                -nu_prev * (prep.e0 + b_shift) / a_scale,
                hat_prev,
                0.0,
                nullptr,
                chi_dyn,
                n_fit_sweeps,
                seed ^ (0x94D049BB133111EBULL * static_cast<uint64_t>(iq * 31 + beta * 3 + 1)),
                hat_cur,
                s_vn,
                tr_w
            );
            loc_max_s = std::max(loc_max_s, s_vn);
            loc_max_tr = std::max(loc_max_tr, tr_w);
            nu_hist[1] = nu_cur;
            if (nu_cur > 1.0e-28) {
                record_moment(1, nu_cur, hat_cur);
            }
        }

        for (int n = 1; n + 1 < n_mom; ++n) {
            if (tls_stop_requested()) return;
            if (nu_cur <= 1.0e-28 && nu_prev <= 1.0e-28) break;
            std::vector<SiteTensor> hat_nxt;
            double s_vn = 0.0, tr_w = 0.0;
            const double nu_nxt = chebyshev_variational_step_mps(
                prep.h_eff,
                heff_masks,
                (2.0 * nu_cur) / a_scale,
                -(2.0 * nu_cur * (prep.e0 + b_shift)) / a_scale,
                hat_cur,
                -nu_prev,
                &hat_prev,
                chi_dyn,
                n_fit_sweeps,
                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>((iq * 17 + beta) * 4096 + n + 2)),
                hat_nxt,
                s_vn,
                tr_w
            );
            loc_max_s = std::max(loc_max_s, s_vn);
            loc_max_tr = std::max(loc_max_tr, tr_w);
            nu_hist[static_cast<size_t>(n + 1)] = nu_nxt;
            if (nu_nxt > 1.0e-28) {
                record_moment(n + 1, nu_nxt, hat_nxt);
            }

            if (((n + 1) & 1) == 0) {
                const int m_half = (n + 1) / 2;
                const size_t off_diag = ((static_cast<size_t>(iq) * 3 + static_cast<size_t>(beta)) * 3 +
                                         static_cast<size_t>(beta)) * static_cast<size_t>(n_mom);
                const double mu_0 = std::real(out.moments_q_ab_n[off_diag]);
                const double mu_2m_direct = std::real(out.moments_q_ab_n[off_diag + static_cast<size_t>(n + 1)]);
                const double mu_2m_double =
                    2.0 * (nu_hist[static_cast<size_t>(m_half)] * nu_hist[static_cast<size_t>(m_half)]) - mu_0;
                if (mu_0 > 1.0e-12) {
                    loc_max_dbl = std::max(loc_max_dbl, std::abs(mu_2m_direct - mu_2m_double) / mu_0);
                }
            }

            hat_prev = std::move(hat_cur);
            nu_prev = nu_cur;
            hat_cur = std::move(hat_nxt);
            nu_cur = nu_nxt;
        }

        qa_max_s[qb_sz] = loc_max_s;
        qa_max_tr[qb_sz] = loc_max_tr;
        qa_max_dbl_err[qb_sz] = loc_max_dbl;
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    for (int i = 0; i < n_qa; ++i) {
        out.max_dyn_entropy = std::max(out.max_dyn_entropy, qa_max_s[static_cast<size_t>(i)]);
        out.max_trunc_weight = std::max(out.max_trunc_weight, qa_max_tr[static_cast<size_t>(i)]);
        out.max_doubling_audit_error = std::max(out.max_doubling_audit_error, qa_max_dbl_err[static_cast<size_t>(i)]);
    }
    return out;
}

struct Tdvp2SpacetimeDynamicsCppOut {
    double e0 = 0.0;
    double gs_half_cut_entropy = 0.0;
    int gs_disentangle_moves = 0;
    int gs_num_clifford_gates = 0;
    double max_dyn_entropy = 0.0;
    double max_trunc_weight = 0.0;
    // Flattened `(3, 3, N_src, n_steps + 1, P)` greater zero-T correlator:
    // `C_{a, b, s, step, j} = <Phi_0 | delta tilde_O_{j, a} exp(-i (H_eff - E_0) t_step) delta tilde_O_{r_s, b} |Phi_0>`
    std::vector<cd> correlator_ab_src_t_j;
};

inline Tdvp2SpacetimeDynamicsCppOut run_camps_tdvp2_spacetime_impl(
    const BitPackedPauliSumCpp& h_phys,
    const BitPackedPauliSumCpp& stab_phys,
    const Eigen::Ref<const RowMajorMatd>& pauli_site_coeffs,
    const std::vector<int>& source_sites,
    int chi_gs,
    int chi_dyn,
    double dt_meV_inv,
    int n_steps,
    int krylov_dim,
    int gs_sweeps,
    int gs_polish_sweeps,
    int gs_trials,
    int gs_mode,
    uint64_t seed
) {
    const int p = h_phys.num_qubits;
    const int n_src = static_cast<int>(source_sites.size());
    const int steps = std::max(1, n_steps);
    if (n_src <= 0) {
        throw std::invalid_argument("source_sites must not be empty.");
    }
    for (int si = 0; si < n_src; ++si) {
        const int r0 = source_sites[static_cast<size_t>(si)];
        if (r0 < 0 || r0 >= p) {
            throw std::invalid_argument(
                "source_sites index " + std::to_string(r0) + " out of range [0, " + std::to_string(p) + ")."
            );
        }
    }
    if (pauli_site_coeffs.rows() != 3 * p || pauli_site_coeffs.cols() != 3) {
        throw std::invalid_argument("pauli_site_coeffs must have shape (3 * num_qubits, 3).");
    }

    PreparedCampsGroundStateCpp prep = prepare_camps_ground_state(
        h_phys, stab_phys, chi_gs, gs_sweeps, gs_polish_sweeps, gs_trials, gs_mode, seed
    );

    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(static_cast<size_t>(p + 1));
    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(static_cast<size_t>(p + 1));
    for (int k = 0; k <= p; ++k) {
        left_masks[static_cast<size_t>(k)].fill(0ULL);
        right_masks[static_cast<size_t>(k)].fill(0ULL);
        for (int q = 0; q < k; ++q) {
            left_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
        for (int q = k; q < p; ++q) {
            right_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
    }

    // Precompute `3 * P` single-Pauli bra states `|Xi_{j, b}> = P_{j, b} |Phi_0>` (`O(3 P^2 chi_gs^2)`)
    // so measuring `<Phi_0 | delta tilde_O_{j, a} | psi(t)>` at step `t` is just fast `<Xi_{j, b} | psi(t)>` overlaps!
    std::vector<std::vector<SiteTensor>> pauli_phi0(static_cast<size_t>(3 * p));
    for (int r = 0; r < 3 * p; ++r) {
        pauli_phi0[static_cast<size_t>(r)] = apply_pauli_row_to_mps(prep.site_paulis_eff, r, prep.phi0);
    }

    // Precompute ground-state site expectations `<O_{j, alpha}>_0`
    RowMajorMatd site_means = RowMajorMatd::Zero(3, p);
    for (int a = 0; a < 3; ++a) {
        for (int j = 0; j < p; ++j) {
            double acc = 0.0;
            for (int b = 0; b < 3; ++b) {
                acc += pauli_site_coeffs(a * p + j, b) * prep.site_pauli_means(3 * j + b);
            }
            site_means(a, j) = acc;
        }
    }

    const size_t stride_step = static_cast<size_t>(p);
    const size_t stride_src = static_cast<size_t>(steps + 1) * stride_step;
    const size_t stride_b = static_cast<size_t>(n_src) * stride_src;
    const size_t stride_a = 3 * stride_b;

    Tdvp2SpacetimeDynamicsCppOut out;
    out.e0 = prep.e0;
    out.gs_half_cut_entropy = prep.gs_half_cut_entropy;
    out.gs_disentangle_moves = prep.gs_disentangle_moves;
    out.gs_num_clifford_gates = prep.gs_num_clifford_gates;
    out.correlator_ab_src_t_j.assign(3 * stride_a, cd(0.0, 0.0));

    const int n_traj = 3 * n_src;
    std::vector<double> traj_s(static_cast<size_t>(n_traj), 0.0);
    std::vector<double> traj_tr(static_cast<size_t>(n_traj), 0.0);

    // Parallelize across all `3 * N_src` `(beta, source_site)` TDVP trajectories!
    parallel_for_std_threads(static_cast<size_t>(n_traj), [&](size_t tid_sz) {
        ScopedParallelNestingGuard nest(n_traj > 1);
        const int tid = static_cast<int>(tid_sz);
        const int beta = tid / n_src;
        const int si = tid % n_src;
        const int r0 = source_sites[static_cast<size_t>(si)];

        // Build `|chi_{r0, beta}> = sum_b c_{r0, beta, b} P_{r0, b} |Phi_0> - <O_{r0, beta}>_0 |Phi_0>`
        std::vector<cd> lc_c;
        std::vector<std::vector<SiteTensor>> lc_t;
        for (int b = 0; b < 3; ++b) {
            const double cb = pauli_site_coeffs(beta * p + r0, b);
            if (std::abs(cb) <= 1.0e-15) continue;
            lc_c.emplace_back(cb, 0.0);
            lc_t.push_back(pauli_phi0[static_cast<size_t>(3 * r0 + b)]);
        }
        const double m_r0 = site_means(beta, r0);
        if (std::abs(m_r0) > 1.0e-15) {
            lc_c.emplace_back(-m_r0, 0.0);
            lc_t.push_back(prep.phi0);
        }
        if (lc_t.empty()) return;

        std::vector<SiteTensor> psi_t;
        const double nu0 = fit_mps_linear_combination(
            lc_c, lc_t, std::max(4, chi_dyn), 3,
            seed ^ (0x517CC1B727220A95ULL * static_cast<uint64_t>(tid + 1)), psi_t
        );
        if (nu0 <= 1.0e-15) return;

        double loc_s = 0.0, loc_tr = 0.0;
        Eigen::VectorXcd pauli_ov(3 * p);
        for (int step = 0; step <= steps; ++step) {
            if (tls_stop_requested()) return;
            if (step > 0) {
                double s_st = 0.0, tr_st = 0.0;
                tdvp2_step_pauli_mps(
                    prep.h_eff, prep.e0, dt_meV_inv, std::max(4, chi_dyn), krylov_dim,
                    left_masks, right_masks, psi_t, s_st, tr_st
                );
                loc_s = std::max(loc_s, s_st);
                loc_tr = std::max(loc_tr, tr_st);
            }

            const cd ov_phi0 = mps_inner_product(prep.phi0, psi_t);
            for (int r = 0; r < 3 * p; ++r) {
                pauli_ov(r) = mps_inner_product(pauli_phi0[static_cast<size_t>(r)], psi_t);
            }
            for (int alpha = 0; alpha < 3; ++alpha) {
                const size_t off_base =
                    static_cast<size_t>(alpha) * stride_a +
                    static_cast<size_t>(beta) * stride_b +
                    static_cast<size_t>(si) * stride_src +
                    static_cast<size_t>(step) * stride_step;
                for (int j = 0; j < p; ++j) {
                    cd val = -site_means(alpha, j) * ov_phi0;
                    for (int b = 0; b < 3; ++b) {
                        const double cb = pauli_site_coeffs(alpha * p + j, b);
                        if (std::abs(cb) > 1.0e-15) {
                            val += cb * pauli_ov(3 * j + b);
                        }
                    }
                    out.correlator_ab_src_t_j[off_base + static_cast<size_t>(j)] = nu0 * val;
                }
            }
        }
        traj_s[tid_sz] = loc_s;
        traj_tr[tid_sz] = loc_tr;
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    for (int tid = 0; tid < n_traj; ++tid) {
        out.max_dyn_entropy = std::max(out.max_dyn_entropy, traj_s[static_cast<size_t>(tid)]);
        out.max_trunc_weight = std::max(out.max_trunc_weight, traj_tr[static_cast<size_t>(tid)]);
    }
    return out;
}

}  // namespace mps_dyn_detail

}  // namespace equipoise
