// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// lattice_graph_camps_eigen.hpp — General C++20 + Eigen + kamestm/kamepoolalloc engine for
// Spin-Graph Models (`GenericSpinGraphCampsCpp`) and Multi-Orbital Correlated Fermion-Graph
// Models (`FermionGraphCampsCpp`):
//
//   1. `GenericSpinGraphCampsCpp`:
//      - Arbitrary 1D/2D/3D crystal spin graphs (`CrystalSpinGraph`, `FrustratedSpin2DModel`,
//        kagome, triangular, Shastry-Sutherland, Maple-Leaf, 3D breathing pyrochlore, general
//        3x3 bilinear J_{uv} + DM + local/anisotropic Zeeman + vacancies) and arbitrary
//        Hermitian Pauli-sum Hamiltonians (`P <= 256`) with optional commuting stabilizer
//        plaquette disentangling `C_flux` (`W_p -> +Z_{q_p}`).
//      - 2-site Lanczos DMRG + 20-coset Cl_2 / (Cl_1 x Cl_1) entanglement minimization over
//        64-byte-aligned `PooledComplexMatrixSlab` bond environments, exact deduplicated H^2
//        variance, TV = 0 Perfect Pauli Sampling magic M_2, and lock-free `kamestm` cooperative
//        multi-model / field / coupling continuation (`scan_models_stm`).
//
//   2. `FermionGraphCampsCpp`:
//      - Arbitrary-graph & multi-orbital correlated fermion models (`FermionGraphModel`:
//        real or complex hoppings `t_{uv,sigma}`, orbital potentials `eps_i`, site-resolved
//        Hubbard `U_i`, non-local density `V_{uv}`, Hund / superexchange `J_{uv} S_u . S_v`,
//        Kanamori pair-hopping `J_pair_{uv}`, and Zeeman `hz`, up to `P <= 256` modes).
//      - Real-symmetric (`double`) and complex-Hermitian (`std::complex<double>`) canonical
//        `(N_up, N_down)` (or spinless `N_elec`) Kronecker Lanczos ED (`uint64_t` Fock bitmasks,
//        `n_orbitals <= 62`, `dim_sector <= 860,000`) with exact `<S_tot^2>`, spin/charge gaps,
//        1-RDM natural-orbital spectrum, and Wick-subtracted superconducting pair correlations.
//      - 12-coset Grassmann-even (`Z_2^F`) and 4-coset `U(1)_N` Fermionic CAMPS & DMRG with
//        strong-bond dimer + multi-Slater parity-graded seeding and lock-free `kamestm`
//        cooperative continuation (`scan_models_stm`).
#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "multilayer_hubbard_eigen.hpp"

namespace equipoise {

namespace detail_graph_camps {

using cd = std::complex<double>;
using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;
using RowMajorMatd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMajorMatcd = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct PauliLocalityStatsCpp {
    int num_terms = 0;
    double mean_weight = 0.0;
    int max_weight = 0;
    double mean_span = 0.0;
    int max_span = 0;
};

inline PauliLocalityStatsCpp compute_pauli_locality_stats(const BitPackedPauliSumCpp& tab) noexcept {
    PauliLocalityStatsCpp st;
    const int m = tab.num_terms;
    const int p = tab.num_qubits;
    if (m <= 0 || p <= 0) return st;

    double w_abs_sum = 0.0;
    double weighted_wt = 0.0;
    double weighted_sp = 0.0;
    double plain_wt = 0.0;
    double plain_sp = 0.0;
    int active_cnt = 0;

    for (int r = 0; r < m; ++r) {
        const double wa = std::abs(tab.weights[static_cast<size_t>(r)]);
        int wt = 0;
        int q_min = -1;
        int q_max = -1;
        for (int q = 0; q < p; ++q) {
            if (tab.pauli_at(r, q) != 0) {
                ++wt;
                if (q_min < 0) q_min = q;
                q_max = q;
            }
        }
        const int sp = (wt >= 2) ? (q_max - q_min) : 0;
        st.max_weight = std::max(st.max_weight, wt);
        st.max_span = std::max(st.max_span, sp);
        w_abs_sum += wa;
        weighted_wt += wa * static_cast<double>(wt);
        weighted_sp += wa * static_cast<double>(sp);
        plain_wt += static_cast<double>(wt);
        plain_sp += static_cast<double>(sp);
        ++active_cnt;
    }
    st.num_terms = active_cnt;
    if (w_abs_sum > 0.0) {
        st.mean_weight = weighted_wt / w_abs_sum;
        st.mean_span = weighted_sp / w_abs_sum;
    } else if (active_cnt > 0) {
        st.mean_weight = plain_wt / static_cast<double>(active_cnt);
        st.mean_span = plain_sp / static_cast<double>(active_cnt);
    }
    return st;
}

inline BitPackedPauliSumCpp build_bitpacked_from_dense_u8(
    int num_qubits,
    const uint8_t* x_ptr,
    const uint8_t* z_ptr,
    const uint8_t* s_ptr,
    const double* w_ptr,
    int num_terms
) {
    BitPackedPauliSumCpp out(num_qubits);
    out.x_words.reserve(static_cast<size_t>(num_terms));
    out.z_words.reserve(static_cast<size_t>(num_terms));
    out.signs.reserve(static_cast<size_t>(num_terms));
    out.weights.reserve(static_cast<size_t>(num_terms));
    for (int m = 0; m < num_terms; ++m) {
        double w = w_ptr[m];
        uint8_t sgn = static_cast<uint8_t>(s_ptr[m] & 1U);
        if (w < 0.0) {
            w = -w;
            sgn ^= 1U;
        }
        if (w <= 1.0e-16) continue;
        std::array<uint64_t, BitPackedPauliSumCpp::kWords> xw{};
        std::array<uint64_t, BitPackedPauliSumCpp::kWords> zw{};
        const uint8_t* xr = x_ptr + static_cast<size_t>(m) * static_cast<size_t>(num_qubits);
        const uint8_t* zr = z_ptr + static_cast<size_t>(m) * static_cast<size_t>(num_qubits);
        for (int q = 0; q < num_qubits; ++q) {
            const int wi = q >> 6;
            const uint64_t bit = uint64_t{1} << (q & 63);
            if (xr[q]) xw[static_cast<size_t>(wi)] |= bit;
            if (zr[q]) zw[static_cast<size_t>(wi)] |= bit;
        }
        out.x_words.push_back(xw);
        out.z_words.push_back(zw);
        out.signs.push_back(sgn);
        out.weights.push_back(w);
        ++out.num_terms;
    }
    return out;
}

inline void apply_2q_pauli_block(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
    const int p0 = (pc >> 2) & 3;
    const int p1 = pc & 3;
    TwoSiteBlock mid;
    if (p1 == 0) {
        mid = in;
    } else if (p1 == 1) {
        mid[0] = in[1];
        mid[1] = in[0];
        mid[2] = in[3];
        mid[3] = in[2];
    } else if (p1 == 2) {
        mid[0] = in[0];
        mid[1] = -in[1];
        mid[2] = in[2];
        mid[3] = -in[3];
    } else {
        mid[0] = cd(0.0, -1.0) * in[1];
        mid[1] = cd(0.0, 1.0) * in[0];
        mid[2] = cd(0.0, -1.0) * in[3];
        mid[3] = cd(0.0, 1.0) * in[2];
    }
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

inline local_shared_ptr<PooledComplexMatrixSlab> contract_left_step(
    const BitPackedPauliSumCpp& tab,
    const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
    const SiteTensor& a_ten,
    int q
) {
    const int m = tab.num_terms;
    const int dr = static_cast<int>(a_ten[0].cols());
    local_shared_ptr<PooledComplexMatrixSlab> l_next(new PooledComplexMatrixSlab(m, dr, dr));
    const Eigen::MatrixXcd a0_h = a_ten[0].adjoint();
    const Eigen::MatrixXcd a1_h = a_ten[1].adjoint();
    Eigen::MatrixXcd t0, t1;
    for (int r = 0; r < m; ++r) {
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
    return l_next;
}

inline local_shared_ptr<PooledComplexMatrixSlab> contract_right_step(
    const BitPackedPauliSumCpp& tab,
    const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
    const SiteTensor& b_ten,
    int q
) {
    const int m = tab.num_terms;
    const int dl = static_cast<int>(b_ten[0].rows());
    local_shared_ptr<PooledComplexMatrixSlab> r_prev(new PooledComplexMatrixSlab(m, dl, dl));
    const Eigen::MatrixXcd b0_h = b_ten[0].adjoint();
    const Eigen::MatrixXcd b1_h = b_ten[1].adjoint();
    Eigen::MatrixXcd t0, t1;
    for (int r = 0; r < m; ++r) {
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
    return r_prev;
}

inline void right_canonicalize_mps(std::vector<SiteTensor>& tensors) {
    const int p = static_cast<int>(tensors.size());
    if (p <= 0) return;
    for (int q = p - 1; q > 0; --q) {
        const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
        const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
        Eigen::MatrixXcd mat(dl, 2 * dr);
        mat.leftCols(dr) = tensors[static_cast<size_t>(q)][0];
        mat.rightCols(dr) = tensors[static_cast<size_t>(q)][1];
        Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const int rk = std::max(1, static_cast<int>(svd.singularValues().size()));
        Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
        tensors[static_cast<size_t>(q)][0] = vh.leftCols(dr);
        tensors[static_cast<size_t>(q)][1] = vh.rightCols(dr);
        Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
        tensors[static_cast<size_t>(q - 1)][0] = tensors[static_cast<size_t>(q - 1)][0] * us;
        tensors[static_cast<size_t>(q - 1)][1] = tensors[static_cast<size_t>(q - 1)][1] * us;
    }
    const double n0 = std::sqrt(tensors[0][0].squaredNorm() + tensors[0][1].squaredNorm());
    if (n0 > 1.0e-30) {
        tensors[0][0] /= n0;
        tensors[0][1] /= n0;
    }
}

inline Eigen::VectorXd measure_table_mps(
    BitPackedPauliSumCpp obs,
    const std::vector<CliffordGateOp>& clifford_gates,
    const std::vector<SiteTensor>& tensors
) {
    if (obs.num_terms == 0) return Eigen::VectorXd();
    if (!clifford_gates.empty()) {
        obs.conjugate_gates_in_place(clifford_gates, true);
    }
    const int p = obs.num_qubits;
    local_shared_ptr<PooledComplexMatrixSlab> cur(
        new PooledComplexMatrixSlab(obs.num_terms, 1, 1, /*fill_ones=*/true)
    );
    for (int q = 0; q < p; ++q) {
        cur = contract_left_step(obs, cur, tensors[static_cast<size_t>(q)], q);
    }
    Eigen::VectorXd out(obs.num_terms);
    for (int r = 0; r < obs.num_terms; ++r) {
        out(r) = std::real(cur->mat(r)(0, 0)) * obs.signed_weight(r);
    }
    return out;
}

inline Eigen::VectorXcd mps_to_statevector(const std::vector<SiteTensor>& tensors) {
    const int p = static_cast<int>(tensors.size());
    Eigen::MatrixXcd cur(2, tensors[0][0].cols());
    cur.row(0) = tensors[0][0].row(0);
    cur.row(1) = tensors[0][1].row(0);
    for (int q = 1; q < p; ++q) {
        const int rows = static_cast<int>(cur.rows());
        const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
        Eigen::MatrixXcd nxt(2 * rows, dr);
        const Eigen::MatrixXcd c0 = cur * tensors[static_cast<size_t>(q)][0];
        const Eigen::MatrixXcd c1 = cur * tensors[static_cast<size_t>(q)][1];
        for (int r = 0; r < rows; ++r) {
            nxt.row(2 * r) = c0.row(r);
            nxt.row(2 * r + 1) = c1.row(r);
        }
        cur = std::move(nxt);
    }
    Eigen::VectorXcd psi = cur.col(0);
    const double nrm = psi.norm();
    if (nrm > 1.0e-30) psi /= nrm;
    return psi;
}

inline double exact_statevector_magic_m2(const Eigen::VectorXcd& psi, int p) {
    const int dim = 1 << p;
    const int n_p = 1 << (2 * p);
    static const std::array<cd, 4> neg_i_pow = {cd(1, 0), cd(0, -1), cd(-1, 0), cd(0, 1)};
    double sum_p4 = 0.0;
    const cd* vp = psi.data();
    for (int mask = 0; mask < n_p; ++mask) {
        const uint32_t xm = static_cast<uint32_t>(mask & (dim - 1));
        const uint32_t zm = static_cast<uint32_t>((mask >> p) & (dim - 1));
        const int ny = std::popcount(xm & zm);
        const cd ph = neg_i_pow[ny & 3];
        cd acc(0.0, 0.0);
        for (int idx = 0; idx < dim; ++idx) {
            const bool zf = (std::popcount(static_cast<uint32_t>(idx) & zm) & 1) != 0;
            acc += std::conj(vp[idx]) * ((zf ? -ph : ph) * vp[idx ^ xm]);
        }
        const double ev = std::real(acc);
        const double e2 = ev * ev;
        sum_p4 += e2 * e2;
    }
    return -std::log(std::max(1.0e-15, sum_p4 / static_cast<double>(dim)));
}

inline double compute_mps_magic_m2(
    const std::vector<SiteTensor>& raw_tensors,
    int n_samples,
    uint64_t seed
) {
    const int p = static_cast<int>(raw_tensors.size());
    if (p <= 10) {
        return exact_statevector_magic_m2(mps_to_statevector(raw_tensors), p);
    }
    std::vector<SiteTensor> b_ten = raw_tensors;
    right_canonicalize_mps(b_ten);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int ns = std::max(64, n_samples);
    const double p_id = std::pow(2.0, -p);
    double acc_non_id = 0.0;

    for (int s = 0; s < ns; ++s) {
        Eigen::MatrixXcd l_env = Eigen::MatrixXcd::Ones(1, 1);
        double scale_sq_prod = 1.0;
        bool all_id = true;
        for (int q = 0; q < p; ++q) {
            const auto& bq = b_ten[static_cast<size_t>(q)];
            const Eigen::MatrixXcd t0 = l_env * bq[0];
            const Eigen::MatrixXcd t1 = l_env * bq[1];
            const Eigen::MatrixXcd b0h = bq[0].adjoint();
            const Eigen::MatrixXcd b1h = bq[1].adjoint();

            std::array<Eigen::MatrixXcd, 4> e_mats;
            e_mats[0] = b0h * t0 + b1h * t1;
            e_mats[1] = b0h * t1 + b1h * t0;
            e_mats[2] = b0h * t0 - b1h * t1;
            e_mats[3] = cd(0.0, 1.0) * (b1h * t0 - b0h * t1);

            std::array<double, 4> w_loc{};
            for (int c = 0; c < 4; ++c) {
                w_loc[static_cast<size_t>(c)] = 0.5 * e_mats[static_cast<size_t>(c)].squaredNorm();
            }
            if (q == p - 1 && all_id) {
                w_loc[0] = 0.0;
            }
            const double w_sum = w_loc[0] + w_loc[1] + w_loc[2] + w_loc[3];
            if (w_sum <= 1.0e-30) {
                scale_sq_prod = 0.0;
                break;
            }
            const double draw = u01(rng) * w_sum;
            int chosen = 3;
            double cum = 0.0;
            for (int c = 0; c < 4; ++c) {
                cum += w_loc[static_cast<size_t>(c)];
                if (draw <= cum) {
                    chosen = c;
                    break;
                }
            }
            if (chosen != 0) all_id = false;
            const double nrm_sq = e_mats[static_cast<size_t>(chosen)].squaredNorm();
            scale_sq_prod *= nrm_sq;
            l_env = e_mats[static_cast<size_t>(chosen)] / std::sqrt(nrm_sq);
        }
        acc_non_id += std::pow(2.0, -p) * scale_sq_prod;
    }
    const double mean_xi_non_id = acc_non_id / static_cast<double>(ns);
    const double sum_xi_sq = (p_id * p_id) + (1.0 - p_id) * mean_xi_non_id;
    return -std::log(std::max(1.0e-15, std::pow(2.0, p) * sum_xi_sq));
}

// Complex-Hermitian full-reorthogonalization Lanczos solver (used when Wannier hoppings are complex)
template <typename MatVecFn>
inline std::tuple<Eigen::VectorXd, Eigen::MatrixXcd, int> reorth_complex_hermitian_lanczos_lowest_cpp(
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

    if (dim <= 256) {
        Eigen::MatrixXcd h_mat(dim, dim);
        Eigen::VectorXcd e_col = Eigen::VectorXcd::Zero(dim);
        Eigen::VectorXcd w_col(dim);
        for (int c = 0; c < dim; ++c) {
            e_col(c) = cd(1.0, 0.0);
            matvec(e_col, w_col);
            h_mat.col(c) = w_col;
            e_col(c) = cd(0.0, 0.0);
        }
        h_mat = 0.5 * (h_mat + h_mat.adjoint().eval());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(h_mat);
        return {es.eigenvalues().head(k_req), es.eigenvectors().leftCols(k_req), dim};
    }

    const int m_steps = std::min(std::max(max_iter, 24), dim);
    Eigen::MatrixXcd V(dim, m_steps);
    std::vector<double> alphas(static_cast<size_t>(m_steps), 0.0);
    std::vector<double> betas(static_cast<size_t>(m_steps), 0.0);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < dim; ++i) V(i, 0) = cd(nd(rng), nd(rng));
    V.col(0).normalize();

    Eigen::VectorXcd w(dim);
    double prev_e0 = std::numeric_limits<double>::infinity();
    double prev_e1 = std::numeric_limits<double>::infinity();
    int k_used = m_steps;
    auto run_h = current_thread_run_handle();

    for (int j = 0; j < m_steps; ++j) {
        if ((j & 3) == 0 && run_h) {
            run_h->check_or_throw_stopped();
        }
        matvec(V.col(j), w);
        if (j > 0) {
            w.noalias() -= betas[static_cast<size_t>(j - 1)] * V.col(j - 1);
        }
        const double aj = std::real(V.col(j).dot(w));
        alphas[static_cast<size_t>(j)] = aj;
        w.noalias() -= aj * V.col(j);
        if (j > 0) {
            Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
            w.noalias() -= V.leftCols(j + 1) * ov;
            Eigen::VectorXcd ov2 = V.leftCols(j + 1).adjoint() * w;
            w.noalias() -= V.leftCols(j + 1) * ov2;
        }
        const double bj = w.norm();
        if (bj < 1.0e-12) {
            if (j + 1 < k_req && j + 1 < m_steps) {
                Eigen::VectorXcd v_new(dim);
                for (int i = 0; i < dim; ++i) v_new(i) = cd(nd(rng), nd(rng));
                v_new.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).adjoint() * v_new);
                const double vn = v_new.norm();
                if (vn > 1.0e-12) {
                    betas[static_cast<size_t>(j)] = 0.0;
                    V.col(j + 1) = v_new / vn;
                    continue;
                }
            }
            k_used = j + 1;
            break;
        }
        if ((j >= 10 && (j % 5 == 0)) || j == m_steps - 1) {
            Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
            for (int r = 0; r <= j; ++r) tm(r, r) = alphas[static_cast<size_t>(r)];
            for (int r = 0; r < j; ++r) {
                tm(r, r + 1) = betas[static_cast<size_t>(r)];
                tm(r + 1, r) = betas[static_cast<size_t>(r)];
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
            const double cur_e0 = ts.eigenvalues()(0);
            const double res0 = bj * std::abs(ts.eigenvectors()(j, 0));
            const double cur_e1 = (k_req >= 2 && j + 1 >= 2) ? ts.eigenvalues()(1) : cur_e0;
            const double res1 = (k_req >= 2 && j + 1 >= 2) ? (bj * std::abs(ts.eigenvectors()(j, 1))) : 0.0;
            if (run_h) {
                run_h->publish_krylov_iter("ground_state_lanczos", dim64, j + 1, m_steps, cur_e0, 1.0, res0);
            }
            const bool conv0 = (res0 < tol) && (std::abs(cur_e0 - prev_e0) < tol);
            const bool conv1 = (k_req < 2) || (j + 1 >= 2 && res1 < tol && std::abs(cur_e1 - prev_e1) < tol);
            prev_e0 = cur_e0;
            prev_e1 = cur_e1;
            if ((conv0 && conv1) || j == m_steps - 1) {
                k_used = j + 1;
                break;
            }
        }
        if (j + 1 < m_steps) {
            betas[static_cast<size_t>(j)] = bj;
            V.col(j + 1) = w / bj;
        }
    }

    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
    for (int r = 0; r < k_used; ++r) tm(r, r) = alphas[static_cast<size_t>(r)];
    for (int r = 0; r + 1 < k_used; ++r) {
        tm(r, r + 1) = betas[static_cast<size_t>(r)];
        tm(r + 1, r) = betas[static_cast<size_t>(r)];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
    const int k_out = std::min(k_req, k_used);
    Eigen::VectorXd evals = ts.eigenvalues().head(k_out);
    Eigen::MatrixXcd evecs = V.leftCols(k_used) * ts.eigenvectors().leftCols(k_out).cast<cd>();
    for (int c = 0; c < k_out; ++c) {
        const double nrm = evecs.col(c).norm();
        if (nrm > 1.0e-30) evecs.col(c) /= nrm;
    }
    return {std::move(evals), std::move(evecs), k_used};
}

// Core 2-site DMRG + arbitrary 2-qubit Clifford coset sweep driver on `BitPackedPauliSumCpp`
inline void run_two_site_pauli_camps_sweeps(
    int P,
    BitPackedPauliSumCpp& h_eff,
    std::vector<CliffordGateOp>& clifford_gates,
    std::vector<SiteTensor>& tensors,
    const std::vector<Cl2CosetCpp>& cosets,
    bool allow_clifford_moves,
    int chi_max,
    int n_sweeps,
    int polish_sweeps,
    int lanczos_iter,
    double tol,
    double const_shift_for_hist,
    int trial_idx,
    int n_trials_tot,
    Eigen::VectorXd& bond_entropies_out,
    std::vector<double>& sweep_e_hist_out,
    int& disentangle_moves_out
) {
    right_canonicalize_mps(tensors);

    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(static_cast<size_t>(P + 1));
    std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(static_cast<size_t>(P + 1));
    for (int k = 0; k <= P; ++k) {
        left_masks[static_cast<size_t>(k)].fill(0ULL);
        right_masks[static_cast<size_t>(k)].fill(0ULL);
        for (int q = 0; q < k; ++q) {
            left_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
        for (int q = k; q < P; ++q) {
            right_masks[static_cast<size_t>(k)][static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }
    }

    const int m_terms = h_eff.num_terms;
    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_envs(static_cast<size_t>(P + 1));
    std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_envs(static_cast<size_t>(P + 1));
    l_envs[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
    r_envs[static_cast<size_t>(P)].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, /*fill_ones=*/true));
    for (int q = P - 1; q >= 1; --q) {
        r_envs[static_cast<size_t>(q)] = contract_right_step(
            h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q
        );
    }

    const int total_sweeps = std::max(1, n_sweeps);
    const int n_polish = allow_clifford_moves ? std::min(std::max(0, polish_sweeps), total_sweeps - 1) : 0;
    bond_entropies_out = Eigen::VectorXd::Zero(std::max(1, P - 1));
    sweep_e_hist_out.clear();
    disentangle_moves_out = 0;
    double cur_e_off = 0.0;
    double prev_e_off = std::numeric_limits<double>::infinity();
    auto run_h = current_thread_run_handle();

    auto solve_and_update_bond = [&](int k, bool moving_right, bool allow_cl2) {
        const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
        const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
        const int vec_dim = 4 * dl * dr;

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

        const auto& lm = left_masks[static_cast<size_t>(k)];
        const auto& rm = right_masks[static_cast<size_t>(k + 2)];
        const auto& l_slab = *l_envs[static_cast<size_t>(k)];
        const auto& r_slab = *r_envs[static_cast<size_t>(k + 2)];
        for (int r = 0; r < m_terms; ++r) {
            const double sw = h_eff.signed_weight(r);
            if (sw == 0.0) continue;
            bool l_id = true;
            bool r_id = true;
            for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                const uint64_t supp = h_eff.x_words[static_cast<size_t>(r)][static_cast<size_t>(w)]
                                      | h_eff.z_words[static_cast<size_t>(r)][static_cast<size_t>(w)];
                if (supp & lm[static_cast<size_t>(w)]) l_id = false;
                if (supp & rm[static_cast<size_t>(w)]) r_id = false;
            }
            const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
            if (l_id && r_id) {
                pure_weights[static_cast<size_t>(pc)] += sw;
                has_pure = true;
            } else if (l_id && !r_id) {
                if (!has_r_acc[static_cast<size_t>(pc)]) {
                    r_sum_acc[static_cast<size_t>(pc)] = sw * r_slab.mat(r);
                    has_r_acc[static_cast<size_t>(pc)] = true;
                } else {
                    r_sum_acc[static_cast<size_t>(pc)].noalias() += sw * r_slab.mat(r);
                }
            } else if (!l_id && r_id) {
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
        for (int pc = 0; pc < 16; ++pc) {
            if (has_l_acc[static_cast<size_t>(pc)]) {
                left_collapsed.emplace_back(pc, std::move(l_sum_acc[static_cast<size_t>(pc)]));
            }
            if (has_r_acc[static_cast<size_t>(pc)]) {
                right_collapsed.emplace_back(pc, std::move(r_sum_acc[static_cast<size_t>(pc)]));
            }
        }

        auto pack_block = [&](const TwoSiteBlock& blk, Eigen::VectorXcd& v) {
            v.resize(vec_dim);
            const int blk_sz = dl * dr;
            for (int s = 0; s < 4; ++s) {
                std::copy_n(blk[static_cast<size_t>(s)].data(), blk_sz, v.data() + s * blk_sz);
            }
        };
        auto unpack_block = [&](const Eigen::VectorXcd& v, TwoSiteBlock& blk) {
            const int blk_sz = dl * dr;
            for (int s = 0; s < 4; ++s) {
                blk[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v.data() + s * blk_sz, dl, dr);
            }
        };

        TwoSiteBlock p_th;
        Eigen::MatrixXcd tmp_lr(dl, dr);
        auto apply_matvec = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
            TwoSiteBlock th_in;
            unpack_block(vin, th_in);
            TwoSiteBlock th_out;
            for (int s = 0; s < 4; ++s) th_out[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);

            if (has_pure) {
                for (int pc = 0; pc < 16; ++pc) {
                    const double pw = pure_weights[static_cast<size_t>(pc)];
                    if (pw == 0.0) continue;
                    apply_2q_pauli_block(th_in, pc, p_th);
                    for (int s = 0; s < 4; ++s) {
                        th_out[static_cast<size_t>(s)].noalias() += pw * p_th[static_cast<size_t>(s)];
                    }
                }
            }
            for (const auto& [pc, r_sum] : right_collapsed) {
                apply_2q_pauli_block(th_in, pc, p_th);
                for (int s = 0; s < 4; ++s) {
                    th_out[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * r_sum;
                }
            }
            for (const auto& [pc, l_sum] : left_collapsed) {
                apply_2q_pauli_block(th_in, pc, p_th);
                for (int s = 0; s < 4; ++s) {
                    th_out[static_cast<size_t>(s)].noalias() += l_sum * p_th[static_cast<size_t>(s)];
                }
            }
            for (int pc = 0; pc < 16; ++pc) {
                if (gen_groups[static_cast<size_t>(pc)].empty()) continue;
                apply_2q_pauli_block(th_in, pc, p_th);
                for (const auto& gt : gen_groups[static_cast<size_t>(pc)]) {
                    Eigen::Map<const Eigen::MatrixXcd> l_map(gt.L_ptr, dl, dl);
                    Eigen::Map<const Eigen::MatrixXcd> r_map(gt.R_ptr, dr, dr);
                    for (int s = 0; s < 4; ++s) {
                        tmp_lr.noalias() = l_map * p_th[static_cast<size_t>(s)];
                        th_out[static_cast<size_t>(s)].noalias() += gt.w * (tmp_lr * r_map);
                    }
                }
            }
            pack_block(th_out, vout);
        };

        TwoSiteBlock th_init;
        th_init[0].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][0];
        th_init[1].noalias() = tensors[static_cast<size_t>(k)][0] * tensors[static_cast<size_t>(k + 1)][1];
        th_init[2].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][0];
        th_init[3].noalias() = tensors[static_cast<size_t>(k)][1] * tensors[static_cast<size_t>(k + 1)][1];

        Eigen::VectorXcd v0;
        pack_block(th_init, v0);
        double nrm0 = v0.norm();
        if (nrm0 < 1.0e-14) {
            v0.setOnes();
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
            cur_e_off = es.eigenvalues()(0);
            v_opt = es.eigenvectors().col(0);
        } else {
            const int m_st = std::min(std::max(8, lanczos_iter), vec_dim);
            Eigen::MatrixXcd V(vec_dim, m_st);
            V.col(0) = v0;
            std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
            Eigen::VectorXcd w(vec_dim);
            int k_used = m_st;
            double pe = std::numeric_limits<double>::infinity();
            for (int j = 0; j < m_st; ++j) {
                apply_matvec(V.col(j), w);
                if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
                const double aj = std::real(V.col(j).dot(w));
                al[static_cast<size_t>(j)] = aj;
                w.noalias() -= aj * V.col(j);
                if (j > 0) {
                    Eigen::VectorXcd ov = V.leftCols(j + 1).adjoint() * w;
                    w.noalias() -= V.leftCols(j + 1) * ov;
                }
                const double bj = w.norm();
                if (bj < 1.0e-13 || j >= 4 || j == m_st - 1) {
                    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                    for (int r = 0; r <= j; ++r) tm(r, r) = al[static_cast<size_t>(r)];
                    for (int r = 0; r < j; ++r) {
                        tm(r, r + 1) = be[static_cast<size_t>(r)];
                        tm(r + 1, r) = be[static_cast<size_t>(r)];
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                    const double ce = ts.eigenvalues()(0);
                    const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                    if (bj < 1.0e-13 || (res < 1.0e-11 && std::abs(ce - pe) < 1.0e-11) || j == m_st - 1) {
                        k_used = j + 1;
                        cur_e_off = ce;
                        const Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                        v_opt.setZero();
                        for (int r = 0; r < k_used; ++r) v_opt.noalias() += c0(r) * V.col(r);
                        v_opt.normalize();
                        break;
                    }
                    pe = ce;
                }
                if (j + 1 < m_st) {
                    be[static_cast<size_t>(j)] = bj;
                    V.col(j + 1) = w / bj;
                }
            }
        }

        TwoSiteBlock th_opt;
        unpack_block(v_opt, th_opt);

        if (allow_cl2 && !cosets.empty()) {
            int best_c = 0;
            double best_score = std::numeric_limits<double>::infinity();
            TwoSiteBlock best_blk = th_opt;
            Eigen::MatrixXcd mat_cut(2 * dl, 2 * dr);
            Eigen::MatrixXcd gram;

            for (size_t ci = 0; ci < cosets.size(); ++ci) {
                TwoSiteBlock cand;
                if (ci == 0) {
                    cand = th_opt;
                } else {
                    const Eigen::Matrix4cd& ud = cosets[ci].u_dag;
                    for (int s = 0; s < 4; ++s) {
                        cand[static_cast<size_t>(s)] =
                            ud(s, 0) * th_opt[0] + ud(s, 1) * th_opt[1] + ud(s, 2) * th_opt[2] + ud(s, 3) * th_opt[3];
                    }
                }
                mat_cut.topLeftCorner(dl, dr) = cand[0];
                mat_cut.topRightCorner(dl, dr) = cand[1];
                mat_cut.bottomLeftCorner(dl, dr) = cand[2];
                mat_cut.bottomRightCorner(dl, dr) = cand[3];

                if (2 * dl <= 2 * dr) {
                    gram.noalias() = mat_cut * mat_cut.adjoint();
                } else {
                    gram.noalias() = mat_cut.adjoint() * mat_cut;
                }
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(gram, Eigen::EigenvaluesOnly);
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
                const double score = 1000.0 * trunc_err + s_vn;
                if (ci == 0) {
                    best_score = score;
                } else if (score < best_score - 1.0e-9) {
                    best_score = score;
                    best_c = static_cast<int>(ci);
                    best_blk = std::move(cand);
                }
            }

            if (best_c != 0) {
                th_opt = std::move(best_blk);
                const int q_map[2] = {k, k + 1};
                std::vector<CliffordGateOp> remapped;
                remapped.reserve(cosets[static_cast<size_t>(best_c)].gates.size());
                for (const auto& g : cosets[static_cast<size_t>(best_c)].gates) {
                    remapped.push_back({g.op, q_map[g.q0], (g.q1 >= 0) ? q_map[g.q1] : -1});
                }
                h_eff.conjugate_gates_in_place(remapped, true);
                clifford_gates.insert(clifford_gates.end(), remapped.begin(), remapped.end());
                ++disentangle_moves_out;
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
            const double pv = sv(i) * sv(i);
            if (pv > 1.0e-15) s_vn -= pv * std::log(pv);
            if (sv(i) > 1.0e-12) ++keep;
        }
        keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));
        bond_entropies_out(k) = s_vn;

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
                contract_left_step(h_eff, l_envs[static_cast<size_t>(k)], tensors[static_cast<size_t>(k)], k);
        } else {
            Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
            tensors[static_cast<size_t>(k)][0] = u_sv.topRows(dl);
            tensors[static_cast<size_t>(k)][1] = u_sv.bottomRows(dl);
            tensors[static_cast<size_t>(k + 1)][0] = vhk.leftCols(dr);
            tensors[static_cast<size_t>(k + 1)][1] = vhk.rightCols(dr);
            r_envs[static_cast<size_t>(k + 1)] =
                contract_right_step(h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1);
        }
    };

    for (int sw = 0; sw < total_sweeps; ++sw) {
        if (run_h && run_h->stop_requested()) {
            if (!run_h->in_worker_pool()) run_h->check_or_throw_stopped();
            break;
        }
        const bool allow_cl2 = allow_clifford_moves && (sw < total_sweeps - n_polish);
        for (int k = 0; k < P - 1; ++k) solve_and_update_bond(k, true, allow_cl2);
        for (int k = P - 2; k >= 0; --k) solve_and_update_bond(k, false, allow_cl2);
        const double e_cur = const_shift_for_hist + cur_e_off;
        sweep_e_hist_out.push_back(e_cur);

        if (run_h && !run_h->in_worker_pool()) {
            int max_bd = 1;
            for (int q = 0; q < P - 1; ++q) {
                max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
            }
            const double s_half = bond_entropies_out(std::max(0, P / 2 - 1));
            const double s_max = bond_entropies_out.maxCoeff();
            run_h->publish_variational_sweep(
                trial_idx,
                n_trials_tot,
                sw + 1,
                total_sweeps,
                e_cur,
                static_cast<double>(P),
                max_bd,
                s_half,
                s_max,
                disentangle_moves_out
            );
        }

        if (sw >= 2 && !allow_cl2 && std::abs(cur_e_off - prev_e_off) < tol) break;
        prev_e_off = cur_e_off;
    }
}

}  // namespace detail_graph_camps

// ============================================================================
// 1. GenericSpinGraphCampsCpp — Arbitrary Crystal Spin Graph & Pauli-Sum CAMPS
// ============================================================================

struct SpinGraphBondInputCpp {
    int u = 0;
    int v = 0;
    Eigen::Matrix3d j_mat = Eigen::Matrix3d::Zero();
};

struct GenericSpinGraphObservablesCpp {
    int num_qubits = 0;
    double energy = 0.0;
    double energy_per_spin = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double magic_m2 = std::numeric_limits<double>::quiet_NaN();

    Eigen::MatrixXd local_spins;  // (P, 3): <S_q^x>, <S_q^y>, <S_q^z> = 0.5 * <sigma_q^alpha>
    Eigen::Vector3d magnetization = Eigen::Vector3d::Zero();  // mean <S^alpha>
    double magnetization_m_over_msat = 0.0;  // 2 * mean <S^z>
    bool has_spin_corr = false;
    Eigen::MatrixXd spin_corr;  // (P, P): <S_i . S_j>

    Eigen::VectorXd plaquette_fluxes;
    double mean_flux = std::numeric_limits<double>::quiet_NaN();

    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd bond_entropies;
    double half_cut_entropy = 0.0;
    double max_entropy = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;
    std::string dual_frame_selected = "I";

    int effective_pauli_terms = 0;
    double effective_mean_pauli_weight = 0.0;
    int effective_max_pauli_weight = 0;
    double effective_mean_pauli_span = 0.0;
    int effective_max_pauli_span = 0;
    double elapsed_s = 0.0;
};

class GenericSpinGraphCampsCpp : public KamePooledObject {
public:
    using SiteTensor = detail_graph_camps::SiteTensor;

    struct IncumbentState : public CampsStmIncumbentBase {
        GenericSpinGraphObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    // Constructor A: From arbitrary dense uint8 (M x P) Pauli tables (+ optional commuting plaquette stabilizers)
    GenericSpinGraphCampsCpp(
        int num_qubits,
        BitPackedPauliSumCpp h_table,
        double const_shift = 0.0,
        BitPackedPauliSumCpp plaq_table = BitPackedPauliSumCpp()
    )
        : P_(num_qubits),
          const_shift_(const_shift),
          h_table_(deduplicate_bitpacked_pauli_sum(h_table)),
          plaq_table_(plaq_table.num_qubits == num_qubits ? std::move(plaq_table) : BitPackedPauliSumCpp(num_qubits)) {
        if (P_ < 1 || P_ > 256) {
            throw std::invalid_argument("GenericSpinGraphCampsCpp requires num_qubits in [1, 256]");
        }
    }

    // Constructor B: Direct 3x3 bilinear spin graph `H = sum_{u<v} S_u^T J_{uv} S_v - sum_i h_i . S_i` (`S = sigma / 2`)
    static std::shared_ptr<GenericSpinGraphCampsCpp> from_spin_bonds(
        int num_sites,
        const std::vector<SpinGraphBondInputCpp>& bonds,
        const Eigen::Ref<const Eigen::MatrixXd>& site_fields
    ) {
        if (num_sites < 1 || num_sites > 256) {
            throw std::invalid_argument("GenericSpinGraphCampsCpp::from_spin_bonds requires num_sites in [1, 256]");
        }
        if (site_fields.rows() != num_sites || site_fields.cols() != 3) {
            throw std::invalid_argument("site_fields must have shape (num_sites, 3)");
        }
        BitPackedPauliSumCpp raw(num_sites);
        const int p_codes[3] = {1, 3, 2};  // x=1, y=3, z=2
        for (const auto& b : bonds) {
            if (b.u < 0 || b.u >= num_sites || b.v < 0 || b.v >= num_sites || b.u == b.v) continue;
            for (int a = 0; a < 3; ++a) {
                for (int c = 0; c < 3; ++c) {
                    const double coeff = 0.25 * b.j_mat(a, c);
                    if (std::abs(coeff) > 1.0e-15) {
                        raw.add_term(coeff, {{b.u, p_codes[a]}, {b.v, p_codes[c]}});
                    }
                }
            }
        }
        for (int i = 0; i < num_sites; ++i) {
            for (int a = 0; a < 3; ++a) {
                const double coeff = -0.5 * site_fields(i, a);
                if (std::abs(coeff) > 1.0e-15) {
                    raw.add_term(coeff, {{i, p_codes[a]}});
                }
            }
        }
        return kame_make_shared<GenericSpinGraphCampsCpp>(num_sites, std::move(raw), 0.0, BitPackedPauliSumCpp(num_sites));
    }

    int P() const noexcept { return P_; }
    int num_terms() const noexcept { return h_table_.num_terms; }
    int num_plaquettes() const noexcept { return plaq_table_.num_terms; }
    double const_shift() const noexcept { return const_shift_; }

    GenericSpinGraphObservablesCpp run_camps(
        int chi_max = 24,
        int n_sweeps = 10,
        int mode = 2,  // 0 = mps, 1 = camps_id (C0=I), 2 = camps (dual-frame C_flux/I when plaquettes > 0)
        bool use_flux_init = true,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1.0e-9,
        uint64_t seed = 42ULL,
        int n_trials = 2,
        bool compute_variance = true,
        bool compute_magic = false,
        int magic_samples = 2048,
        bool compute_spin_corr = false
    ) const {
        if (chi_max < 1) throw std::invalid_argument("chi_max must be >= 1");
        if (mode < 0 || mode > 2) throw std::invalid_argument("mode must be 0 (mps), 1 (camps_id), or 2 (camps)");
        const auto t_start = std::chrono::steady_clock::now();

        if (P_ == 1) {
            auto r1 = solve_single_qubit_(compute_variance, compute_magic, compute_spin_corr);
            r1.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return r1;
        }

        const int nt = std::max(1, n_trials);
        const bool has_flux = use_flux_init && (mode == 2) && (plaq_table_.num_terms > 0);
        const int total_cand = has_flux ? (2 * nt) : nt;
        std::vector<IncumbentState> cands(static_cast<size_t>(total_cand));

        auto run_one = [&](int idx) {
            const bool flux_frame = has_flux && (idx < nt);
            const int tr = flux_frame ? idx : (has_flux ? (idx - nt) : idx);
            const uint64_t t_seed = seed + (flux_frame ? 0ULL : 7919ULL)
                                    + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tr);
            run_single_trial_(
                chi_max,
                n_sweeps,
                mode,
                flux_frame,
                polish_sweeps,
                lanczos_iter,
                tol,
                t_seed,
                tr,
                total_cand,
                nullptr,
                &cands[static_cast<size_t>(idx)]
            );
            cands[static_cast<size_t>(idx)].obs.dual_frame_selected = flux_frame ? "C_flux" : "I";
        };

        auto run_h = current_thread_run_handle();
        const unsigned hw = effective_worker_threads();
        const int nw = std::min(total_cand, static_cast<int>(std::min(hw, 16U)));
        if (nw > 1) {
            std::atomic<int> nxt{0};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc = nullptr;
            std::atomic<bool> has_exc{false};
            auto worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard guard(run_h.get());
                try {
                    while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())) {
                        const int idx = nxt.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total_cand) break;
                        run_one(idx);
                    }
                } catch (...) {
                    has_exc.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
            if (run_h) run_h->check_or_throw_stopped();
        } else {
            for (int idx = 0; idx < total_cand; ++idx) {
                if (run_h) run_h->check_or_throw_stopped();
                run_one(idx);
            }
        }

        size_t best_i = 0;
        for (size_t i = 1; i < cands.size(); ++i) {
            if (cands[i].energy < cands[best_i].energy) best_i = i;
        }
        finalize_post_observables_(
            cands[best_i], seed + 3333ULL, compute_variance, compute_magic, magic_samples, compute_spin_corr
        );
        cands[best_i].obs.elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(cands[best_i].obs);
    }

    // Lock-free `kamestm` cooperative multi-model continuation across arbitrary parameter trajectories
    static std::tuple<std::vector<GenericSpinGraphObservablesCpp>, int64_t, int64_t, double> scan_models_stm(
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        const std::vector<std::shared_ptr<GenericSpinGraphCampsCpp>>& models,
        int chi_max = 24,
        int n_sweeps = 10,
        int mode = 2,
        bool use_flux_init = true,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1.0e-9,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        bool compute_magic = false,
        int magic_samples = 2048,
        bool compute_spin_corr = false,
        uint64_t seed = 42ULL
    ) {
        using Shot = Transactional::Snapshot<CampsFieldStmNode>;
        using Tr = Transactional::Transaction<CampsFieldStmNode>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(models.size());
        if (n_pts < 1 || static_cast<int>(values.size()) != n_pts) {
            throw std::invalid_argument("scan_models_stm requires non-empty models matching values.size()");
        }
        const int trials = std::max(1, n_trials);
        if (n_pts * trials > 4000) {
            throw std::invalid_argument("n_pts * n_trials must be <= 4000");
        }

        std::vector<std::shared_ptr<CampsFieldStmNode>> stm_nodes(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            stm_nodes[static_cast<size_t>(i)].reset(CampsFieldStmNode::create<CampsFieldStmNode>());
        }

        const unsigned hw = effective_worker_threads();
        auto run_h = current_thread_run_handle();
        const int total_p1 = n_pts * trials;
        const int total_p2 = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_p1 + total_p2;
        if (run_h) {
            run_h->attach_camps_scan(
                param_name, values, static_cast<double>(std::max(1, models[0]->P())), stm_nodes, grand_total
            );
        }

        std::mutex exc_mtx;
        std::exception_ptr worker_exc = nullptr;
        std::atomic<bool> has_exc{false};

        // Phase 1: Lock-free MPMC work-stealing over all (point_idx, trial_idx) tasks
        {
            auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 4096>>();
            for (int i = 0; i < n_pts; ++i) {
                for (int t = 0; t < trials; ++t) {
                    const uint64_t tok = (1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(t);
                    work_q->push(tok);
                }
            }
            auto done_tasks = std::make_shared<std::atomic<int>>(0);
            if (run_h) {
                run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
            }
            const int nw = std::min(total_p1, static_cast<int>(std::min(hw, 24U)));

            auto phase1_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                try {
                    while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())
                           && done_tasks->load(std::memory_order_acquire) < total_p1) {
                        const uint64_t tok = work_q->atomicPopAny();
                        if (tok == 0ULL) {
                            if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int t = static_cast<int>(tok & 0xFFFFULL);
                        const auto& mod = *models[static_cast<size_t>(i)];
                        const bool do_flux = use_flux_init && (mode == 2) && (mod.num_plaquettes() > 0) && ((t & 1) == 0);
                        const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(i)
                                                + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t);

                        local_shared_ptr<IncumbentState> cand(new IncumbentState());
                        if (mod.P() == 1) {
                            cand->obs = mod.solve_single_qubit_(false, false, false);
                            cand->energy = cand->obs.energy;
                            cand->physical_energy = cand->obs.energy;
                            cand->half_cut_entropy = 0.0;
                            cand->max_entropy = 0.0;
                            cand->max_bond_dim_used = 1;
                        } else {
                            mod.run_single_trial_(
                                chi_max, n_sweeps, mode, do_flux, polish_sweeps, lanczos_iter, tol, t_seed, t, trials,
                                nullptr, cand.get()
                            );
                            cand->obs.dual_frame_selected = do_flux ? "C_flux" : "I";
                        }
                        if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;

                        stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                            auto& pl = tr[*stm_nodes[static_cast<size_t>(i)]];
                            if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-13) {
                                return false;
                            }
                            pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                            pl.generation += 1;
                            return true;
                        });
                        done_tasks->fetch_add(1, std::memory_order_release);
                    }
                } catch (...) {
                    has_exc.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };

            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(phase1_worker);
            phase1_worker();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
            if (run_h) run_h->check_or_throw_stopped();
        }

        // Phase 2: Cooperative neighbor `(C, |phi_MPS>)` warm-start continuation across i +/- 1
        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(4, (n_sweeps + 1) / 2);
            const int warm_polish = std::min(polish_sweeps, std::max(1, warm_sweeps / 2));

            for (int rd = 0; rd < coop_rounds; ++rd) {
                auto coop_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 4096>>();
                int coop_tasks = 0;
                for (int i = 0; i < n_pts; ++i) {
                    if (i - 1 >= 0 && models[static_cast<size_t>(i)]->P() >= 2
                        && models[static_cast<size_t>(i)]->P() == models[static_cast<size_t>(i - 1)]->P()) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                        ++coop_tasks;
                    }
                    if (i + 1 < n_pts && models[static_cast<size_t>(i)]->P() >= 2
                        && models[static_cast<size_t>(i)]->P() == models[static_cast<size_t>(i + 1)]->P()) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                        ++coop_tasks;
                    }
                }
                if (coop_tasks == 0) break;

                auto done_coop = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    const int p2_off = total_p1 + rd * (2 * (n_pts - 1));
                    run_h->set_scan_phase("phase2_cooperative_continuation", p2_off, done_coop, grand_total);
                }
                const int nw = std::min(coop_tasks, static_cast<int>(std::min(hw, 24U)));

                auto coop_worker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    try {
                        while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())
                               && done_coop->load(std::memory_order_acquire) < coop_tasks) {
                            const uint64_t tok = coop_q->atomicPopAny();
                            if (tok == 0ULL) {
                                if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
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
                                const auto* nb_inc = static_cast<const IncumbentState*>(nb_base.get());
                                local_shared_ptr<IncumbentState> cand(new IncumbentState());
                                const uint64_t c_seed = seed + 77777ULL + 131ULL * static_cast<uint64_t>(rd)
                                                        + 17ULL * static_cast<uint64_t>(i);
                                models[static_cast<size_t>(i)]->run_single_trial_(
                                    chi_max, warm_sweeps, mode, false, warm_polish, lanczos_iter, tol, c_seed,
                                    0, 1, nb_inc, cand.get()
                                );
                                cand->obs.dual_frame_selected = nb_inc->obs.dual_frame_selected;
                                if (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())) {
                                    stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                                        auto& pl = tr[*stm_nodes[static_cast<size_t>(i)]];
                                        if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-11) {
                                            return false;
                                        }
                                        pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                        pl.generation += 1;
                                        pl.coop_improvements += 1;
                                        return true;
                                    });
                                }
                            }
                            done_coop->fetch_add(1, std::memory_order_release);
                        }
                    } catch (...) {
                        has_exc.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                };

                std::vector<std::thread> pool;
                for (int w = 1; w < nw; ++w) pool.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool) th.join();
                if (worker_exc) std::rethrow_exception(worker_exc);
                if (run_h) run_h->check_or_throw_stopped();
            }
        }

        int64_t total_commits = 0;
        int64_t total_coop = 0;
        std::vector<IncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<IncumbentState*>(
                static_cast<const IncumbentState*>(pl.incumbent.get())
            );
        }

        if (compute_variance || compute_magic || compute_spin_corr) {
            std::atomic<int> v_idx{0};
            const int nwv = std::min(n_pts, static_cast<int>(std::min(hw, 16U)));
            auto post_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                while (!(run_h && run_h->stop_requested())) {
                    const int i = v_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pts) break;
                    if (winners[static_cast<size_t>(i)] != nullptr && models[static_cast<size_t>(i)]->P() >= 2) {
                        models[static_cast<size_t>(i)]->finalize_post_observables_(
                            *winners[static_cast<size_t>(i)],
                            seed + 3333ULL + 37ULL * static_cast<uint64_t>(i),
                            compute_variance,
                            compute_magic,
                            magic_samples,
                            compute_spin_corr
                        );
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nwv; ++w) pool.emplace_back(post_worker);
            post_worker();
            for (auto& th : pool) th.join();
            if (run_h) run_h->check_or_throw_stopped();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::vector<GenericSpinGraphObservablesCpp> out(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    int P_ = 1;
    double const_shift_ = 0.0;
    BitPackedPauliSumCpp h_table_;
    BitPackedPauliSumCpp plaq_table_;

    GenericSpinGraphObservablesCpp solve_single_qubit_(
        bool compute_variance,
        bool compute_magic,
        bool compute_spin_corr
    ) const {
        using cd = std::complex<double>;
        Eigen::Matrix2cd h_mat = const_shift_ * Eigen::Matrix2cd::Identity();
        for (int r = 0; r < h_table_.num_terms; ++r) {
            const double sw = h_table_.signed_weight(r);
            const int pc = h_table_.pauli_at(r, 0);
            if (pc == 1) {
                h_mat(0, 1) += sw;
                h_mat(1, 0) += sw;
            } else if (pc == 2) {
                h_mat(0, 0) += sw;
                h_mat(1, 1) -= sw;
            } else if (pc == 3) {
                h_mat(0, 1) += cd(0.0, -sw);
                h_mat(1, 0) += cd(0.0, +sw);
            }
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es(h_mat);
        const Eigen::Vector2cd psi = es.eigenvectors().col(0);
        GenericSpinGraphObservablesCpp obs;
        obs.num_qubits = 1;
        obs.energy = es.eigenvalues()(0);
        obs.energy_per_spin = obs.energy;
        if (compute_variance) obs.energy_variance = 0.0;
        if (compute_magic) obs.magic_m2 = detail_graph_camps::exact_statevector_magic_m2(psi, 1);
        obs.local_spins = Eigen::MatrixXd::Zero(1, 3);
        obs.local_spins(0, 0) = std::real(std::conj(psi(0)) * psi(1));
        obs.local_spins(0, 1) = std::imag(std::conj(psi(0)) * psi(1));
        obs.local_spins(0, 2) = 0.5 * (std::norm(psi(0)) - std::norm(psi(1)));
        obs.magnetization = obs.local_spins.row(0).transpose();
        obs.magnetization_m_over_msat = 2.0 * obs.magnetization(2);
        if (compute_spin_corr) {
            obs.has_spin_corr = true;
            obs.spin_corr = Eigen::MatrixXd::Constant(1, 1, 0.75);
        }
        obs.sweep_energies = Eigen::VectorXd::Constant(1, obs.energy);
        obs.bond_entropies = Eigen::VectorXd();
        const auto loc = detail_graph_camps::compute_pauli_locality_stats(h_table_);
        obs.effective_pauli_terms = loc.num_terms;
        obs.effective_mean_pauli_weight = loc.mean_weight;
        obs.effective_max_pauli_weight = loc.max_weight;
        obs.effective_mean_pauli_span = loc.mean_span;
        obs.effective_max_pauli_span = loc.max_span;
        return obs;
    }

    std::vector<SiteTensor> build_spin_seed_mps_(
        int chi_max,
        int trial_idx,
        const std::vector<uint8_t>& is_flux_qubit,
        std::mt19937_64& rng
    ) const {
        using cd = std::complex<double>;
        std::normal_distribution<double> nd(0.0, 1.0);
        const int chi0 = std::min(std::max(2, chi_max), 4);
        std::vector<int> dims(static_cast<size_t>(P_ + 1), 1);
        for (int k = 1; k < P_; ++k) {
            const int cap = 1 << std::min({k, P_ - k, 10});
            dims[static_cast<size_t>(k)] = std::min(chi0, cap);
        }
        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        for (int q = 0; q < P_; ++q) {
            const int dl = dims[static_cast<size_t>(q)];
            const int dr = dims[static_cast<size_t>(q + 1)];
            tensors[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
            tensors[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
            if (!is_flux_qubit.empty() && is_flux_qubit[static_cast<size_t>(q)]) {
                for (int a = 0; a < std::min(dl, dr); ++a) {
                    tensors[static_cast<size_t>(q)][0](a, a) = cd(1.0, 0.0);
                }
            } else if ((trial_idx % 3) == 1) {
                // Staggered / dimer-friendly antiferromagnetic seed + complex fluctuations
                const int pref = (q & 1);
                for (int r = 0; r < dl; ++r) {
                    for (int c = 0; c < dr; ++c) {
                        tensors[static_cast<size_t>(q)][0](r, c) = 0.22 * cd(nd(rng), nd(rng));
                        tensors[static_cast<size_t>(q)][1](r, c) = 0.22 * cd(nd(rng), nd(rng));
                    }
                }
                for (int a = 0; a < std::min(dl, dr); ++a) {
                    tensors[static_cast<size_t>(q)][pref](a, a) += cd(0.85, 0.0);
                    tensors[static_cast<size_t>(q)][1 - pref](a, a) += cd(0.15, 0.0);
                }
            } else {
                for (int r = 0; r < dl; ++r) {
                    for (int c = 0; c < dr; ++c) {
                        tensors[static_cast<size_t>(q)][0](r, c) = 0.25 * cd(nd(rng), nd(rng));
                        tensors[static_cast<size_t>(q)][1](r, c) = 0.25 * cd(nd(rng), nd(rng));
                    }
                }
                for (int a = 0; a < std::min(dl, dr); ++a) {
                    tensors[static_cast<size_t>(q)][0](a, a) += inv_s2;
                    tensors[static_cast<size_t>(q)][1](a, a) += inv_s2;
                }
            }
        }
        return tensors;
    }

    void run_single_trial_(
        int chi_max,
        int n_sweeps,
        int mode,
        bool do_flux_init,
        int polish_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        int trial_idx,
        int n_trials_tot,
        const IncumbentState* warm_start,
        IncumbentState* out_inc
    ) const {
        BitPackedPauliSumCpp h_eff = h_table_;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<uint8_t> is_flux_qubit(static_cast<size_t>(P_), 0);
        std::vector<SiteTensor> tensors;

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) {
                h_eff.conjugate_gates_in_place(clifford_gates, true);
            }
        } else {
            if (do_flux_init && plaq_table_.num_terms > 0) {
                auto [fg, fq, _] = build_stabilizer_disentangler_cpp(plaq_table_);
                clifford_gates = std::move(fg);
                for (int q : fq) {
                    if (q >= 0 && q < P_) is_flux_qubit[static_cast<size_t>(q)] = 1;
                }
                if (!clifford_gates.empty()) {
                    h_eff.conjugate_gates_in_place(clifford_gates, true);
                }
            }
            std::mt19937_64 rng(seed);
            tensors = build_spin_seed_mps_(chi_max, trial_idx, is_flux_qubit, rng);
        }

        const bool allow_cl2 = (mode == 1 || mode == 2);
        const auto& cl2_cosets = get_cl2_entangling_cosets_cpp();
        Eigen::VectorXd bond_entropies;
        std::vector<double> sweep_e_hist;
        int disentangle_moves = 0;

        detail_graph_camps::run_two_site_pauli_camps_sweeps(
            P_,
            h_eff,
            clifford_gates,
            tensors,
            cl2_cosets,
            allow_cl2,
            chi_max,
            n_sweeps,
            polish_sweeps,
            lanczos_iter,
            tol,
            const_shift_,
            trial_idx,
            n_trials_tot,
            bond_entropies,
            sweep_e_hist,
            disentangle_moves
        );

        // Exact post-truncation physical energy
        const double e_off = (h_eff.num_terms > 0) ? detail_graph_camps::measure_table_mps(h_eff, {}, tensors).sum() : 0.0;
        const double e_tot = const_shift_ + e_off;

        GenericSpinGraphObservablesCpp obs;
        obs.num_qubits = P_;
        obs.energy = e_tot;
        obs.energy_per_spin = e_tot / static_cast<double>(P_);
        obs.sweep_energies =
            Eigen::Map<const Eigen::VectorXd>(sweep_e_hist.data(), static_cast<Eigen::Index>(sweep_e_hist.size()));
        obs.bond_entropies = bond_entropies;
        obs.half_cut_entropy = bond_entropies(std::max(0, P_ / 2 - 1));
        obs.max_entropy = bond_entropies.maxCoeff();
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) {
            max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        }
        obs.max_bond_dim_used = max_bd;

        // Effective Pauli locality after Clifford frame transformation
        const auto loc = detail_graph_camps::compute_pauli_locality_stats(h_eff);
        obs.effective_pauli_terms = loc.num_terms;
        obs.effective_mean_pauli_weight = loc.mean_weight;
        obs.effective_max_pauli_weight = loc.max_weight;
        obs.effective_mean_pauli_span = loc.mean_span;
        obs.effective_max_pauli_span = loc.max_span;

        // Single-site spin expectations <S_q^alpha> = 0.5 * <sigma_q^alpha>
        BitPackedPauliSumCpp s1_tab(P_);
        const int p_codes[3] = {1, 3, 2};
        for (int q = 0; q < P_; ++q) {
            for (int a = 0; a < 3; ++a) {
                s1_tab.add_term(0.5, {{q, p_codes[a]}});
            }
        }
        const Eigen::VectorXd s1_vals = detail_graph_camps::measure_table_mps(s1_tab, clifford_gates, tensors);
        obs.local_spins.resize(P_, 3);
        for (int q = 0; q < P_; ++q) {
            obs.local_spins(q, 0) = s1_vals(3 * q + 0);
            obs.local_spins(q, 1) = s1_vals(3 * q + 1);
            obs.local_spins(q, 2) = s1_vals(3 * q + 2);
        }
        obs.magnetization = obs.local_spins.colwise().mean().transpose();
        obs.magnetization_m_over_msat = 2.0 * obs.magnetization(2);

        if (plaq_table_.num_terms > 0) {
            obs.plaquette_fluxes = detail_graph_camps::measure_table_mps(plaq_table_, clifford_gates, tensors);
            obs.mean_flux = obs.plaquette_fluxes.mean();
        }

        out_inc->energy = e_tot;
        out_inc->physical_energy = e_tot;
        out_inc->half_cut_entropy = obs.half_cut_entropy;
        out_inc->max_entropy = obs.max_entropy;
        out_inc->max_bond_dim_used = obs.max_bond_dim_used;
        out_inc->disentangle_moves = obs.disentangle_moves;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);
    }

    void finalize_post_observables_(
        IncumbentState& inc,
        uint64_t seed,
        bool compute_variance,
        bool compute_magic,
        int magic_samples,
        bool compute_spin_corr
    ) const {
        if (compute_variance && h_table_.num_terms <= 1800) {
            auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_table_);
            const double e_off = inc.obs.energy - const_shift_;
            const double h2_off_exp =
                (h_off_sq.num_terms > 0)
                    ? detail_graph_camps::measure_table_mps(h_off_sq, inc.clifford_gates, inc.tensors).sum()
                    : 0.0;
            inc.obs.energy_variance = std::max(0.0, c0_sq + h2_off_exp - e_off * e_off);
        }
        if (compute_magic) {
            inc.obs.magic_m2 = detail_graph_camps::compute_mps_magic_m2(inc.tensors, magic_samples, seed);
        }
        if (compute_spin_corr) {
            inc.obs.has_spin_corr = true;
            inc.obs.spin_corr = Eigen::MatrixXd::Identity(P_, P_) * 0.75;
            if (P_ >= 2) {
                BitPackedPauliSumCpp s2_tab(P_);
                const int p_codes[3] = {1, 3, 2};
                for (int i = 0; i < P_; ++i) {
                    for (int j = i + 1; j < P_; ++j) {
                        for (int a = 0; a < 3; ++a) {
                            s2_tab.add_term(0.25, {{i, p_codes[a]}, {j, p_codes[a]}});
                        }
                    }
                }
                const Eigen::VectorXd v2 =
                    detail_graph_camps::measure_table_mps(s2_tab, inc.clifford_gates, inc.tensors);
                int idx = 0;
                for (int i = 0; i < P_; ++i) {
                    for (int j = i + 1; j < P_; ++j) {
                        const double dot_ij = v2(idx) + v2(idx + 1) + v2(idx + 2);
                        idx += 3;
                        inc.obs.spin_corr(i, j) = dot_ij;
                        inc.obs.spin_corr(j, i) = dot_ij;
                    }
                }
            }
        }
    }
};

// ============================================================================
// 2. FermionGraphCampsCpp — General Multi-Orbital Fermion-Graph
//    Kronecker Lanczos ED + 12-Coset Z_2^F / 4-Coset U(1)_N CAMPS + kamestm
// ============================================================================

struct FermionGraphHopBondCpp {
    int u = 0;
    int v = 0;
    std::complex<double> t_up = {0.0, 0.0};
    std::complex<double> t_down = {0.0, 0.0};
};

struct FermionGraphScalarBondCpp {
    int u = 0;
    int v = 0;
    double coeff = 0.0;
};

struct FermionGraphObservablesCpp {
    std::string method = "camps";
    bool spinful = true;
    int n_orbitals = 0;
    int num_qubits = 0;
    int n_up = 0;
    int n_down = 0;
    int n_elec = 0;
    int64_t sector_dimension = 0;
    int lanczos_iterations = 0;

    double energy = 0.0;
    double energy_per_site = 0.0;
    double energy_per_spin = 0.0;
    double penalized_energy = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double gap = std::numeric_limits<double>::quiet_NaN();
    double spin_gap = std::numeric_limits<double>::quiet_NaN();
    double mott_charge_gap = std::numeric_limits<double>::quiet_NaN();
    double magic_m2 = std::numeric_limits<double>::quiet_NaN();

    double fermion_parity = 1.0;
    double particle_number_variance = 0.0;
    double n_elec_expectation = 0.0;
    double total_spin_s2 = std::numeric_limits<double>::quiet_NaN();
    double double_occupancy_mean = 0.0;

    Eigen::VectorXd orbital_occupancies;         // in original user orbital order (via orig_to_mps)
    Eigen::VectorXd orbital_spin_z;              // in original user orbital order
    Eigen::VectorXd orbital_double_occupancies;  // in original user orbital order
    Eigen::VectorXd natural_orbital_occupancies;

    bool has_pair_and_spin_corr = false;
    Eigen::MatrixXd spin_corr_matrix;               // (n_orb, n_orb) <S_i . S_j> in original orbital order
    Eigen::MatrixXd pair_onsite_swave_conn_matrix;  // (n_orb, n_orb) Wick-subtracted <Delta_i^dag Delta_j>_c
    double pair_onsite_swave_nonlocal_sum = 0.0;

    Eigen::VectorXd sweep_energies;
    Eigen::VectorXd bond_entropies;
    double half_cut_entropy = 0.0;
    double max_bond_entropy = 0.0;
    int max_bond_dim_used = 1;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    std::string clifford_coset_space = "parity_even_12_cosets";
    double elapsed_s = 0.0;
};

class FermionGraphCampsCpp : public KamePooledObject {
public:
    static constexpr int64_t kMaxSectorEdDim = 860000;
    using cd = std::complex<double>;
    using SiteTensor = detail_graph_camps::SiteTensor;
    using RowMajorMatd = detail_graph_camps::RowMajorMatd;
    using RowMajorMatcd = detail_graph_camps::RowMajorMatcd;

    struct IncumbentState : public CampsStmIncumbentBase {
        double penalized_energy = std::numeric_limits<double>::infinity();
        FermionGraphObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    FermionGraphCampsCpp(
        int n_orbitals,
        bool spinful,
        std::vector<FermionGraphHopBondCpp> hop_bonds,
        std::vector<double> u_onsite,
        std::vector<double> onsite_potentials,
        std::vector<FermionGraphScalarBondCpp> density_bonds,
        std::vector<FermionGraphScalarBondCpp> exchange_bonds,
        std::vector<FermionGraphScalarBondCpp> pair_hopping_bonds,
        double hz,
        int n_up,
        int n_down,
        int n_elec,
        std::vector<int> orig_to_mps = {}
    )
        : n_orb_(n_orbitals),
          spinful_(spinful),
          P_(spinful ? (2 * n_orbitals) : n_orbitals),
          hop_bonds_(std::move(hop_bonds)),
          u_onsite_(std::move(u_onsite)),
          onsite_pot_(std::move(onsite_potentials)),
          density_bonds_(std::move(density_bonds)),
          exchange_bonds_(std::move(exchange_bonds)),
          pair_hopping_bonds_(std::move(pair_hopping_bonds)),
          hz_(spinful ? hz : 0.0),
          n_up_(n_up),
          n_down_(spinful ? n_down : 0),
          n_elec_(spinful ? (n_up + n_down) : n_elec),
          orig_to_mps_(std::move(orig_to_mps)),
          h_phys_(spinful ? (2 * n_orbitals) : n_orbitals) {
        if (n_orb_ < 2 || P_ > 256) {
            throw std::invalid_argument("FermionGraphCampsCpp requires n_orbitals >= 2 and P <= 256");
        }
        if (static_cast<int>(u_onsite_.size()) != n_orb_) {
            throw std::invalid_argument("u_onsite size must match n_orbitals");
        }
        if (static_cast<int>(onsite_pot_.size()) != n_orb_) {
            throw std::invalid_argument("onsite_potentials size must match n_orbitals");
        }
        if (spinful_) {
            if (n_up_ < 0 || n_up_ > n_orb_ || n_down_ < 0 || n_down_ > n_orb_) {
                throw std::invalid_argument("Invalid (n_up, n_down) for n_orbitals");
            }
        } else {
            if (n_elec_ < 0 || n_elec_ > n_orb_) {
                throw std::invalid_argument("Invalid n_elec for spinless n_orbitals");
            }
            n_up_ = n_elec_;
            n_down_ = 0;
        }
        if (orig_to_mps_.empty()) {
            orig_to_mps_.resize(static_cast<size_t>(n_orb_));
            std::iota(orig_to_mps_.begin(), orig_to_mps_.end(), 0);
        } else if (static_cast<int>(orig_to_mps_.size()) != n_orb_) {
            throw std::invalid_argument("orig_to_mps length must equal n_orbitals");
        }

        is_real_hamiltonian_ = true;
        max_energy_scale_ = 1.0;
        for (double u_v : u_onsite_) max_energy_scale_ = std::max(max_energy_scale_, std::abs(u_v));
        if (!onsite_pot_.empty()) {
            const auto [mn_it, mx_it] = std::minmax_element(onsite_pot_.begin(), onsite_pot_.end());
            max_energy_scale_ = std::max({max_energy_scale_, std::abs(*mn_it), std::abs(*mx_it), *mx_it - *mn_it});
        }
        max_energy_scale_ = std::max(max_energy_scale_, std::abs(hz_));
        for (const auto& hb : hop_bonds_) {
            max_energy_scale_ = std::max({max_energy_scale_, std::abs(hb.t_up), std::abs(hb.t_down)});
            if (std::abs(std::imag(hb.t_up)) > 1.0e-15 || std::abs(std::imag(hb.t_down)) > 1.0e-15) {
                is_real_hamiltonian_ = false;
            }
        }
        for (const auto& db : density_bonds_) max_energy_scale_ = std::max(max_energy_scale_, std::abs(db.coeff));
        for (const auto& jb : exchange_bonds_) max_energy_scale_ = std::max(max_energy_scale_, std::abs(jb.coeff));
        for (const auto& pb : pair_hopping_bonds_) max_energy_scale_ = std::max(max_energy_scale_, std::abs(pb.coeff));

        sector_dim_ = spinful_ ? (binom_i64_(n_orb_, n_up_) * binom_i64_(n_orb_, n_down_))
                               : binom_i64_(n_orb_, n_elec_);
        build_physical_pauli_hamiltonian_();
    }

    int n_orbitals() const noexcept { return n_orb_; }
    bool spinful() const noexcept { return spinful_; }
    int P() const noexcept { return P_; }
    int n_up() const noexcept { return n_up_; }
    int n_down() const noexcept { return n_down_; }
    int n_elec() const noexcept { return n_elec_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }
    int target_fermion_parity() const noexcept { return (n_elec_ & 1) ? -1 : 1; }
    bool is_real_hamiltonian() const noexcept { return is_real_hamiltonian_; }

    // ------------------------------------------------------------------------
    // 1. Canonical (N_up, N_down) / N_elec Kronecker Lanczos ED (uint64_t Fock masks)
    // ------------------------------------------------------------------------
    FermionGraphObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        bool compute_charge_gap = false,
        bool compute_pair_corr = true,
        int max_iter = 200,
        double tol = 1.0e-12,
        uint64_t seed = 42ULL
    ) const {
        if (n_orb_ > 62) {
            throw std::invalid_argument("exact_sector_ed supports n_orbitals <= 62 (64-bit Fock masks)");
        }
        if (sector_dim_ <= 0 || sector_dim_ > kMaxSectorEdDim) {
            throw std::invalid_argument("Sector dimension exceeds MAX_SECTOR_ED_DIM = 860,000");
        }
        if (is_real_hamiltonian_) {
            return exact_sector_ed_impl_<double>(compute_gap, compute_charge_gap, compute_pair_corr, max_iter, tol, seed);
        }
        return exact_sector_ed_impl_<cd>(compute_gap, compute_charge_gap, compute_pair_corr, max_iter, tol, seed);
    }

    // ------------------------------------------------------------------------
    // 2. 12-Coset Z_2^F / 4-Coset U(1)_N Fermionic CAMPS & DMRG
    // ------------------------------------------------------------------------
    FermionGraphObservablesCpp run_camps(
        int chi_max = 24,
        int n_sweeps = 8,
        int mode = 2,  // 0 = mps, 1 = camps_u1 (4 cosets), 2 = camps (12 Z_2^F cosets)
        double penalty_weight = -1.0,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1.0e-9,
        uint64_t seed = 42ULL,
        int n_trials = 2,
        bool compute_variance = true,
        bool compute_magic = false,
        int magic_samples = 2048,
        bool compute_pair_corr = false
    ) const {
        if (chi_max < 1) throw std::invalid_argument("chi_max must be >= 1");
        if (mode < 0 || mode > 2) throw std::invalid_argument("mode must be 0 (mps), 1 (camps_u1), or 2 (camps)");
        const auto t_start = std::chrono::steady_clock::now();

        const double lam = (penalty_weight >= 0.0) ? penalty_weight : (6.0 * max_energy_scale_);
        auto [c_pen, h_pen] = build_penalized_pauli_hamiltonian_(lam);

        const int nt = std::max(1, n_trials);
        std::vector<IncumbentState> trials(static_cast<size_t>(nt));
        auto run_h = current_thread_run_handle();
        const unsigned hw = effective_worker_threads();
        const int nw = std::min(nt, static_cast<int>(std::min(hw, 16U)));

        if (nw > 1) {
            std::atomic<int> nxt{0};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc = nullptr;
            std::atomic<bool> has_exc{false};
            auto worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard guard(run_h.get());
                try {
                    while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())) {
                        const int tr = nxt.fetch_add(1, std::memory_order_relaxed);
                        if (tr >= nt) break;
                        run_single_trial_(
                            c_pen,
                            h_pen,
                            lam,
                            chi_max,
                            n_sweeps,
                            mode,
                            polish_sweeps,
                            lanczos_iter,
                            tol,
                            seed + 997ULL * static_cast<uint64_t>(tr),
                            tr,
                            nt,
                            nullptr,
                            &trials[static_cast<size_t>(tr)]
                        );
                    }
                } catch (...) {
                    has_exc.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
            if (run_h) run_h->check_or_throw_stopped();
        } else {
            for (int tr = 0; tr < nt; ++tr) {
                if (run_h) run_h->check_or_throw_stopped();
                run_single_trial_(
                    c_pen,
                    h_pen,
                    lam,
                    chi_max,
                    n_sweeps,
                    mode,
                    polish_sweeps,
                    lanczos_iter,
                    tol,
                    seed + 997ULL * static_cast<uint64_t>(tr),
                    tr,
                    nt,
                    nullptr,
                    &trials[static_cast<size_t>(tr)]
                );
            }
        }

        size_t best_i = 0;
        for (size_t i = 1; i < trials.size(); ++i) {
            if (trials[i].penalized_energy < trials[best_i].penalized_energy) best_i = i;
        }
        finalize_post_observables_(
            trials[best_i], seed + 4447ULL, compute_variance, compute_magic, magic_samples, compute_pair_corr
        );
        trials[best_i].obs.elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(trials[best_i].obs);
    }

    // ------------------------------------------------------------------------
    // 3. Lock-Free `kamestm` Cooperative Multi-Model Parameter Continuation
    // ------------------------------------------------------------------------
    static std::tuple<std::vector<FermionGraphObservablesCpp>, int64_t, int64_t, double> scan_models_stm(
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        const std::vector<std::shared_ptr<FermionGraphCampsCpp>>& models,
        int chi_max = 24,
        int n_sweeps = 8,
        int mode = 2,
        double penalty_weight = -1.0,
        int polish_sweeps = 2,
        int lanczos_iter = 24,
        double tol = 1.0e-9,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        bool compute_magic = false,
        int magic_samples = 2048,
        bool compute_pair_corr = false,
        uint64_t seed = 42ULL
    ) {
        using Shot = Transactional::Snapshot<CampsFieldStmNode>;
        using Tr = Transactional::Transaction<CampsFieldStmNode>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(models.size());
        if (n_pts < 1 || static_cast<int>(values.size()) != n_pts) {
            throw std::invalid_argument("FermionGraphCampsCpp::scan_models_stm requires models matching values.size()");
        }
        const int trials = std::max(1, n_trials);
        if (n_pts * trials > 4000) {
            throw std::invalid_argument("n_pts * n_trials must be <= 4000");
        }

        struct PointHamiltonianItem {
            double lam = 0.0;
            double c_pen = 0.0;
            BitPackedPauliSumCpp h_pen;
        };
        std::vector<PointHamiltonianItem> items(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<CampsFieldStmNode>> stm_nodes(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            const auto& mod = *models[static_cast<size_t>(i)];
            const double lam_i = (penalty_weight >= 0.0) ? penalty_weight : (6.0 * mod.max_energy_scale_);
            auto [cp, hp] = mod.build_penalized_pauli_hamiltonian_(lam_i);
            items[static_cast<size_t>(i)] = {lam_i, cp, std::move(hp)};
            stm_nodes[static_cast<size_t>(i)].reset(CampsFieldStmNode::create<CampsFieldStmNode>());
        }

        const unsigned hw = effective_worker_threads();
        auto run_h = current_thread_run_handle();
        const int total_p1 = n_pts * trials;
        const int total_p2 = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_p1 + total_p2;
        if (run_h) {
            run_h->attach_camps_scan(
                param_name, values, static_cast<double>(std::max(1, models[0]->P())), stm_nodes, grand_total
            );
        }

        std::mutex exc_mtx;
        std::exception_ptr worker_exc = nullptr;
        std::atomic<bool> has_exc{false};

        // Phase 1: Lock-free MPMC work-stealing across all (point_idx, trial_idx) tasks
        {
            auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 4096>>();
            for (int i = 0; i < n_pts; ++i) {
                for (int t = 0; t < trials; ++t) {
                    work_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(t));
                }
            }
            auto done_tasks = std::make_shared<std::atomic<int>>(0);
            if (run_h) {
                run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
            }
            const int nw = std::min(total_p1, static_cast<int>(std::min(hw, 24U)));

            auto phase1_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                try {
                    while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())
                           && done_tasks->load(std::memory_order_acquire) < total_p1) {
                        const uint64_t tok = work_q->atomicPopAny();
                        if (tok == 0ULL) {
                            if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int t = static_cast<int>(tok & 0xFFFFULL);
                        const auto& it = items[static_cast<size_t>(i)];
                        const uint64_t t_seed = seed + 1009ULL * static_cast<uint64_t>(i)
                                                + 997ULL * static_cast<uint64_t>(t);

                        local_shared_ptr<IncumbentState> cand(new IncumbentState());
                        models[static_cast<size_t>(i)]->run_single_trial_(
                            it.c_pen, it.h_pen, it.lam, chi_max, n_sweeps, mode, polish_sweeps, lanczos_iter, tol,
                            t_seed, t, trials, nullptr, cand.get()
                        );
                        if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;

                        stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                            auto& pl = tr[*stm_nodes[static_cast<size_t>(i)]];
                            if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-13) {
                                return false;
                            }
                            pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                            pl.generation += 1;
                            return true;
                        });
                        done_tasks->fetch_add(1, std::memory_order_release);
                    }
                } catch (...) {
                    has_exc.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };

            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(phase1_worker);
            phase1_worker();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
            if (run_h) run_h->check_or_throw_stopped();
        }

        // Phase 2: Cooperative neighbor `(C, |phi_MPS>)` continuation within matching `(P, n_up, n_down)` sectors
        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(4, (n_sweeps + 1) / 2);
            const int warm_polish = std::min(polish_sweeps, std::max(1, warm_sweeps / 2));
            auto same_sector = [&](int a, int b) noexcept -> bool {
                const auto& ma = *models[static_cast<size_t>(a)];
                const auto& mb = *models[static_cast<size_t>(b)];
                return ma.P() == mb.P() && ma.spinful() == mb.spinful()
                       && ma.n_up() == mb.n_up() && ma.n_down() == mb.n_down();
            };

            for (int rd = 0; rd < coop_rounds; ++rd) {
                auto coop_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 4096>>();
                int coop_tasks = 0;
                for (int i = 0; i < n_pts; ++i) {
                    if (i - 1 >= 0 && same_sector(i, i - 1)) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                        ++coop_tasks;
                    }
                    if (i + 1 < n_pts && same_sector(i, i + 1)) {
                        coop_q->push((1ULL << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                        ++coop_tasks;
                    }
                }
                if (coop_tasks == 0) break;

                auto done_coop = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    const int p2_off = total_p1 + rd * (2 * (n_pts - 1));
                    run_h->set_scan_phase("phase2_cooperative_continuation", p2_off, done_coop, grand_total);
                }
                const int nw = std::min(coop_tasks, static_cast<int>(std::min(hw, 24U)));

                auto coop_worker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    try {
                        while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())
                               && done_coop->load(std::memory_order_acquire) < coop_tasks) {
                            const uint64_t tok = coop_q->atomicPopAny();
                            if (tok == 0ULL) {
                                if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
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
                                const auto* nb_inc = static_cast<const IncumbentState*>(nb_base.get());
                                const auto& it = items[static_cast<size_t>(i)];
                                local_shared_ptr<IncumbentState> cand(new IncumbentState());
                                const uint64_t c_seed = seed + 88888ULL + 137ULL * static_cast<uint64_t>(rd)
                                                        + 19ULL * static_cast<uint64_t>(i);
                                models[static_cast<size_t>(i)]->run_single_trial_(
                                    it.c_pen, it.h_pen, it.lam, chi_max, warm_sweeps, mode, warm_polish, lanczos_iter,
                                    tol, c_seed, 0, 1, nb_inc, cand.get()
                                );
                                if (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested())) {
                                    stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& tr) -> bool {
                                        auto& pl = tr[*stm_nodes[static_cast<size_t>(i)]];
                                        if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-11) {
                                            return false;
                                        }
                                        pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                        pl.generation += 1;
                                        pl.coop_improvements += 1;
                                        return true;
                                    });
                                }
                            }
                            done_coop->fetch_add(1, std::memory_order_release);
                        }
                    } catch (...) {
                        has_exc.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                };

                std::vector<std::thread> pool;
                for (int w = 1; w < nw; ++w) pool.emplace_back(coop_worker);
                coop_worker();
                for (auto& th : pool) th.join();
                if (worker_exc) std::rethrow_exception(worker_exc);
                if (run_h) run_h->check_or_throw_stopped();
            }
        }

        int64_t total_commits = 0;
        int64_t total_coop = 0;
        std::vector<IncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<IncumbentState*>(
                static_cast<const IncumbentState*>(pl.incumbent.get())
            );
        }

        if (compute_variance || compute_magic || compute_pair_corr) {
            std::atomic<int> v_idx{0};
            const int nwv = std::min(n_pts, static_cast<int>(std::min(hw, 16U)));
            auto post_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                while (!(run_h && run_h->stop_requested())) {
                    const int i = v_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pts) break;
                    if (winners[static_cast<size_t>(i)] != nullptr) {
                        models[static_cast<size_t>(i)]->finalize_post_observables_(
                            *winners[static_cast<size_t>(i)],
                            seed + 4447ULL + 41ULL * static_cast<uint64_t>(i),
                            compute_variance,
                            compute_magic,
                            magic_samples,
                            compute_pair_corr
                        );
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nwv; ++w) pool.emplace_back(post_worker);
            post_worker();
            for (auto& th : pool) th.join();
            if (run_h) run_h->check_or_throw_stopped();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::vector<FermionGraphObservablesCpp> out(static_cast<size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    int n_orb_ = 2;
    bool spinful_ = true;
    int P_ = 4;
    std::vector<FermionGraphHopBondCpp> hop_bonds_;
    std::vector<double> u_onsite_;
    std::vector<double> onsite_pot_;
    std::vector<FermionGraphScalarBondCpp> density_bonds_;
    std::vector<FermionGraphScalarBondCpp> exchange_bonds_;
    std::vector<FermionGraphScalarBondCpp> pair_hopping_bonds_;
    double hz_ = 0.0;
    int n_up_ = 1;
    int n_down_ = 1;
    int n_elec_ = 2;
    std::vector<int> orig_to_mps_;
    bool is_real_hamiltonian_ = true;
    double max_energy_scale_ = 1.0;
    int64_t sector_dim_ = 1;

    double c_phys_ = 0.0;
    BitPackedPauliSumCpp h_phys_;

    static int64_t binom_i64_(int n, int k) noexcept {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        const int kk = std::min(k, n - k);
        int64_t r = 1;
        for (int i = 1; i <= kk; ++i) r = (r * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
        return r;
    }

    static std::vector<uint64_t> enumerate_masks64_(int n_bits, int k_ones) {
        if (k_ones < 0 || k_ones > n_bits) return {};
        if (k_ones == 0) return {0ULL};
        std::vector<uint64_t> out;
        out.reserve(static_cast<size_t>(binom_i64_(n_bits, k_ones)));
        uint64_t cur = (uint64_t{1} << k_ones) - 1ULL;
        const uint64_t lim = uint64_t{1} << n_bits;
        while (cur < lim) {
            out.push_back(cur);
            const uint64_t c = cur & (~cur + 1ULL);
            const uint64_t r = cur + c;
            cur = (((r ^ cur) >> 2) / c) | r;
        }
        return out;
    }

    static void append_pauli_sum_(BitPackedPauliSumCpp& dst, const BitPackedPauliSumCpp& src) {
        for (int m = 0; m < src.num_terms; ++m) {
            dst.x_words.push_back(src.x_words[static_cast<size_t>(m)]);
            dst.z_words.push_back(src.z_words[static_cast<size_t>(m)]);
            dst.signs.push_back(src.signs[static_cast<size_t>(m)]);
            dst.weights.push_back(src.weights[static_cast<size_t>(m)]);
            ++dst.num_terms;
        }
    }

    void build_physical_pauli_hamiltonian_() {
        BitPackedPauliSumCpp raw(P_);
        double c0 = 0.0;

        auto add_n_n = [&](int q1, int q2, double coeff) {
            if (std::abs(coeff) <= 1.0e-15 || q1 == q2) return;
            c0 += 0.25 * coeff;
            raw.add_term(-0.25 * coeff, {{q1, 2}});
            raw.add_term(-0.25 * coeff, {{q2, 2}});
            raw.add_term(+0.25 * coeff, {{std::min(q1, q2), 2}, {std::max(q1, q2), 2}});
        };

        if (spinful_) {
            for (const auto& hb : hop_bonds_) {
                if (hb.u == hb.v) continue;
                const int u = std::min(hb.u, hb.v);
                const int v = std::max(hb.u, hb.v);
                const cd tu = (hb.u < hb.v) ? hb.t_up : std::conj(hb.t_up);
                const cd td = (hb.u < hb.v) ? hb.t_down : std::conj(hb.t_down);
                if (std::abs(tu) > 1.0e-15) {
                    auto [dc, dt] = fermion_monomial_hermitian_bitpacked_cpp(
                        P_, {{2 * u, true}, {2 * v, false}}, -2.0 * tu
                    );
                    c0 += dc;
                    append_pauli_sum_(raw, dt);
                }
                if (std::abs(td) > 1.0e-15) {
                    auto [dc, dt] = fermion_monomial_hermitian_bitpacked_cpp(
                        P_, {{2 * u + 1, true}, {2 * v + 1, false}}, -2.0 * td
                    );
                    c0 += dc;
                    append_pauli_sum_(raw, dt);
                }
            }
            for (int i = 0; i < n_orb_; ++i) {
                const double eu = onsite_pot_[static_cast<size_t>(i)] - 0.5 * hz_;
                const double ed = onsite_pot_[static_cast<size_t>(i)] + 0.5 * hz_;
                if (std::abs(eu) > 1.0e-15) {
                    c0 += 0.5 * eu;
                    raw.add_term(-0.5 * eu, {{2 * i, 2}});
                }
                if (std::abs(ed) > 1.0e-15) {
                    c0 += 0.5 * ed;
                    raw.add_term(-0.5 * ed, {{2 * i + 1, 2}});
                }
                if (std::abs(u_onsite_[static_cast<size_t>(i)]) > 1.0e-15) {
                    add_n_n(2 * i, 2 * i + 1, u_onsite_[static_cast<size_t>(i)]);
                }
            }
            for (const auto& db : density_bonds_) {
                if (db.u == db.v || std::abs(db.coeff) <= 1.0e-15) continue;
                for (int su = 0; su < 2; ++su) {
                    for (int sv = 0; sv < 2; ++sv) {
                        add_n_n(2 * db.u + su, 2 * db.v + sv, db.coeff);
                    }
                }
            }
            for (const auto& jb : exchange_bonds_) {
                if (jb.u == jb.v || std::abs(jb.coeff) <= 1.0e-15) continue;
                const double c_zz = 0.25 * jb.coeff;
                add_n_n(2 * jb.u, 2 * jb.v, +c_zz);
                add_n_n(2 * jb.u + 1, 2 * jb.v + 1, +c_zz);
                add_n_n(2 * jb.u, 2 * jb.v + 1, -c_zz);
                add_n_n(2 * jb.u + 1, 2 * jb.v, -c_zz);
                auto [dc_sf, dt_sf] = fermion_monomial_hermitian_bitpacked_cpp(
                    P_,
                    {{2 * jb.u, true}, {2 * jb.v, false}, {2 * jb.v + 1, true}, {2 * jb.u + 1, false}},
                    cd(-1.0 * jb.coeff, 0.0)
                );
                c0 += dc_sf;
                append_pauli_sum_(raw, dt_sf);
            }
            for (const auto& pb : pair_hopping_bonds_) {
                if (pb.u == pb.v || std::abs(pb.coeff) <= 1.0e-15) continue;
                auto [dc_ph, dt_ph] = fermion_monomial_hermitian_bitpacked_cpp(
                    P_,
                    {{2 * pb.u, true}, {2 * pb.u + 1, true}, {2 * pb.v + 1, false}, {2 * pb.v, false}},
                    cd(2.0 * pb.coeff, 0.0)
                );
                c0 += dc_ph;
                append_pauli_sum_(raw, dt_ph);
            }
        } else {
            for (const auto& hb : hop_bonds_) {
                if (hb.u == hb.v || std::abs(hb.t_up) <= 1.0e-15) continue;
                const int u = std::min(hb.u, hb.v);
                const int v = std::max(hb.u, hb.v);
                const cd tu = (hb.u < hb.v) ? hb.t_up : std::conj(hb.t_up);
                auto [dc, dt] = fermion_monomial_hermitian_bitpacked_cpp(P_, {{u, true}, {v, false}}, -2.0 * tu);
                c0 += dc;
                append_pauli_sum_(raw, dt);
            }
            for (int i = 0; i < n_orb_; ++i) {
                const double ei = onsite_pot_[static_cast<size_t>(i)];
                if (std::abs(ei) > 1.0e-15) {
                    c0 += 0.5 * ei;
                    raw.add_term(-0.5 * ei, {{i, 2}});
                }
            }
            for (const auto& db : density_bonds_) {
                if (db.u == db.v || std::abs(db.coeff) <= 1.0e-15) continue;
                add_n_n(db.u, db.v, db.coeff);
            }
        }

        c_phys_ = c0;
        h_phys_ = deduplicate_bitpacked_pauli_sum(raw);
    }

    std::pair<double, BitPackedPauliSumCpp> build_penalized_pauli_hamiltonian_(double lam) const {
        if (lam <= 1.0e-15) {
            return {c_phys_, h_phys_};
        }
        BitPackedPauliSumCpp raw = h_phys_;
        double c0 = c_phys_;

        auto add_channel_penalty = [&](const std::vector<int>& qubits, int n_targ) {
            const double m_f = static_cast<double>(qubits.size());
            const double delta = 0.5 * m_f - static_cast<double>(n_targ);
            c0 += lam * (delta * delta + 0.25 * m_f);
            if (std::abs(delta) > 1.0e-15) {
                for (int q : qubits) {
                    raw.add_term(-lam * delta, {{q, 2}});
                }
            }
            for (size_t a = 0; a < qubits.size(); ++a) {
                for (size_t b = a + 1; b < qubits.size(); ++b) {
                    raw.add_term(0.5 * lam, {{qubits[a], 2}, {qubits[b], 2}});
                }
            }
        };

        if (spinful_) {
            std::vector<int> qu(static_cast<size_t>(n_orb_)), qd(static_cast<size_t>(n_orb_));
            for (int i = 0; i < n_orb_; ++i) {
                qu[static_cast<size_t>(i)] = 2 * i;
                qd[static_cast<size_t>(i)] = 2 * i + 1;
            }
            add_channel_penalty(qu, n_up_);
            add_channel_penalty(qd, n_down_);
        } else {
            std::vector<int> qs(static_cast<size_t>(n_orb_));
            std::iota(qs.begin(), qs.end(), 0);
            add_channel_penalty(qs, n_elec_);
        }
        return {c0, deduplicate_bitpacked_pauli_sum(raw)};
    }

    // ------------------------------------------------------------------------
    // Templated Real (`double`) / Complex (`cd`) Kronecker Sector Lanczos ED
    // ------------------------------------------------------------------------
    template <typename Scalar>
    struct Directed1pOp {
        std::vector<int> src;
        std::vector<int> dst;
        std::vector<double> sgn;
    };

    static Directed1pOp<double> build_directed_1p_hop_(
        const std::vector<uint64_t>& masks,
        const std::unordered_map<uint64_t, int>& mask_to_idx,
        int i_cre,
        int j_ann
    ) {
        Directed1pOp<double> op;
        const uint64_t bit_c = uint64_t{1} << i_cre;
        const uint64_t bit_a = uint64_t{1} << j_ann;
        const int lo = std::min(i_cre, j_ann);
        const int hi = std::max(i_cre, j_ann);
        const uint64_t btw = ((uint64_t{1} << hi) - 1ULL) ^ ((uint64_t{1} << (lo + 1)) - 1ULL);

        for (int r = 0; r < static_cast<int>(masks.size()); ++r) {
            const uint64_t m = masks[static_cast<size_t>(r)];
            if (((m & bit_a) != 0ULL) && ((m & bit_c) == 0ULL)) {
                const uint64_t dm = (m ^ bit_a) | bit_c;
                const int d_idx = mask_to_idx.at(dm);
                const double s = (std::popcount(m & btw) & 1) ? -1.0 : +1.0;
                op.src.push_back(r);
                op.dst.push_back(d_idx);
                op.sgn.push_back(s);
            }
        }
        return op;
    }

    template <typename Scalar>
    struct OneSpinTables {
        using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        int dim = 0;
        std::vector<uint64_t> masks;
        std::unordered_map<uint64_t, int> mask_to_idx;
        RowMajorMatd occ;  // (dim, n_orb)
        Eigen::VectorXd diag;
        struct HopEntry {
            int src = 0;
            int dst = 0;
            Scalar val{};
        };
        std::vector<HopEntry> transitions;
        bool has_dense = false;
        Mat dense_h;
    };

    template <typename Scalar>
    static Scalar extract_hop_scalar_(cd z) noexcept {
        if constexpr (std::is_same_v<Scalar, double>) {
            return std::real(z);
        } else {
            return z;
        }
    }

    template <typename Scalar>
    OneSpinTables<Scalar> compile_1spin_tables_(
        int n_part,
        bool is_down_spin,
        const Eigen::VectorXd& eps_spin,
        const Eigen::MatrixXd& v_same
    ) const {
        OneSpinTables<Scalar> tab;
        tab.masks = enumerate_masks64_(n_orb_, n_part);
        tab.dim = static_cast<int>(tab.masks.size());
        tab.mask_to_idx.reserve(static_cast<size_t>(tab.dim * 2 + 4));
        tab.occ = RowMajorMatd::Zero(tab.dim, n_orb_);
        for (int r = 0; r < tab.dim; ++r) {
            const uint64_t m = tab.masks[static_cast<size_t>(r)];
            tab.mask_to_idx[m] = r;
            for (int o = 0; o < n_orb_; ++o) {
                if ((m >> o) & 1ULL) tab.occ(r, o) = 1.0;
            }
        }
        Eigen::MatrixXd v_off = v_same;
        v_off.diagonal().setZero();
        tab.diag = (tab.occ * eps_spin)
                   + 0.5 * ((tab.occ * v_off).cwiseProduct(tab.occ)).rowwise().sum();

        for (int r = 0; r < tab.dim; ++r) {
            const uint64_t m = tab.masks[static_cast<size_t>(r)];
            std::map<int, Scalar> row_acc;
            for (const auto& hb : hop_bonds_) {
                if (hb.u == hb.v) continue;
                const int u = std::min(hb.u, hb.v);
                const int v = std::max(hb.u, hb.v);
                const cd raw_t = is_down_spin ? hb.t_down : hb.t_up;
                const cd t_uv = (hb.u < hb.v) ? raw_t : std::conj(raw_t);
                if (std::abs(t_uv) <= 1.0e-15) continue;
                const bool bu = ((m >> u) & 1ULL) != 0ULL;
                const bool bv = ((m >> v) & 1ULL) != 0ULL;
                if (bu == bv) continue;
                const uint64_t btw = ((uint64_t{1} << v) - 1ULL) ^ ((uint64_t{1} << (u + 1)) - 1ULL);
                const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : +1.0;
                const int dst = tab.mask_to_idx.at(m ^ (uint64_t{1} << u) ^ (uint64_t{1} << v));
                // If m has (bu=0, bv=1), c_u^dag c_v |m> = sgn |dst>, weight -t_uv; else c_v^dag c_u |m>, weight -conj(t_uv)
                const cd amp = (!bu && bv) ? (-t_uv * sgn) : (-std::conj(t_uv) * sgn);
                row_acc[dst] += extract_hop_scalar_<Scalar>(amp);
            }
            for (const auto& [dst, val] : row_acc) {
                if (std::abs(val) > 1.0e-15) {
                    tab.transitions.push_back({r, dst, val});
                }
            }
        }

        if (tab.dim <= 1600) {
            using SpinMat = typename OneSpinTables<Scalar>::Mat;
            tab.has_dense = true;
            tab.dense_h = SpinMat::Zero(tab.dim, tab.dim);
            for (int r = 0; r < tab.dim; ++r) {
                tab.dense_h(r, r) = static_cast<Scalar>(tab.diag(r));
            }
            for (const auto& tr : tab.transitions) {
                tab.dense_h(tr.dst, tr.src) += tr.val;
            }
        }
        return tab;
    }

    template <typename Scalar>
    struct KroneckerSectorOperator {
        using Vec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
        using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        bool spinful = true;
        int du = 0;
        int dd = 1;
        int64_t dim = 0;
        OneSpinTables<Scalar> t_up;
        OneSpinTables<Scalar> t_dn;
        RowMajorMatd d_cross;
        Mat hd_dense_T;
        struct CrossTerm {
            double coeff = 0.0;
            Directed1pOp<double> up_op;
            Directed1pOp<double> dn_op;
        };
        std::vector<CrossTerm> sf_ops;

        void apply(const Eigen::Ref<const Vec>& vin, Vec& vout) const {
            vout.resize(dim);
            if (!spinful) {
                if (t_up.has_dense) {
                    vout.noalias() = t_up.dense_h * vin;
                } else {
                    for (int r = 0; r < du; ++r) vout(r) = static_cast<Scalar>(t_up.diag(r)) * vin(r);
                    for (const auto& tr : t_up.transitions) {
                        vout(tr.dst) += tr.val * vin(tr.src);
                    }
                }
                return;
            }

            Eigen::Map<const Mat> x(vin.data(), du, dd);
            Eigen::Map<Mat> y(vout.data(), du, dd);
            for (int r = 0; r < du; ++r) {
                for (int c = 0; c < dd; ++c) {
                    y(r, c) = static_cast<Scalar>(d_cross(r, c)) * x(r, c);
                }
            }
            if (t_up.has_dense) {
                y.noalias() += t_up.dense_h * x;
            } else {
                for (int r = 0; r < du; ++r) {
                    y.row(r) += static_cast<Scalar>(t_up.diag(r)) * x.row(r);
                }
                for (const auto& tr : t_up.transitions) {
                    y.row(tr.dst).noalias() += tr.val * x.row(tr.src);
                }
            }
            if (t_dn.has_dense) {
                y.noalias() += x * hd_dense_T;
            } else {
                for (int c = 0; c < dd; ++c) {
                    y.col(c) += static_cast<Scalar>(t_dn.diag(c)) * x.col(c);
                }
                for (const auto& tr : t_dn.transitions) {
                    y.col(tr.dst).noalias() += tr.val * x.col(tr.src);
                }
            }
            if (!sf_ops.empty()) {
                const Scalar* x_ptr = x.data();
                Scalar* y_ptr = y.data();
                for (const auto& term : sf_ops) {
                    const size_t nu_s = term.up_op.src.size();
                    const size_t nd_s = term.dn_op.src.size();
                    for (size_t k = 0; k < nu_s; ++k) {
                        const double cu = term.coeff * term.up_op.sgn[k];
                        const Scalar* x_row =
                            x_ptr + static_cast<size_t>(term.up_op.src[k]) * static_cast<size_t>(dd);
                        Scalar* y_row =
                            y_ptr + static_cast<size_t>(term.up_op.dst[k]) * static_cast<size_t>(dd);
                        for (size_t l = 0; l < nd_s; ++l) {
                            y_row[term.dn_op.dst[l]] +=
                                static_cast<Scalar>(cu * term.dn_op.sgn[l]) * x_row[term.dn_op.src[l]];
                        }
                    }
                }
            }
        }
    };

    template <typename Scalar>
    KroneckerSectorOperator<Scalar> build_kronecker_sector_op_(int nu, int nd) const {
        KroneckerSectorOperator<Scalar> op;
        op.spinful = spinful_;
        if (!spinful_) {
            Eigen::MatrixXd v_same = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
            for (const auto& db : density_bonds_) {
                if (db.u != db.v) {
                    v_same(db.u, db.v) += db.coeff;
                    v_same(db.v, db.u) += db.coeff;
                }
            }
            Eigen::VectorXd eps = Eigen::Map<const Eigen::VectorXd>(onsite_pot_.data(), n_orb_);
            op.t_up = compile_1spin_tables_<Scalar>(nu, false, eps, v_same);
            op.du = op.t_up.dim;
            op.dd = 1;
            op.dim = op.du;
            return op;
        }

        Eigen::MatrixXd v_same = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        Eigen::MatrixXd w_cross = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        for (int i = 0; i < n_orb_; ++i) w_cross(i, i) = u_onsite_[static_cast<size_t>(i)];
        for (const auto& db : density_bonds_) {
            if (db.u == db.v) continue;
            v_same(db.u, db.v) += db.coeff;
            v_same(db.v, db.u) += db.coeff;
            w_cross(db.u, db.v) += db.coeff;
            w_cross(db.v, db.u) += db.coeff;
        }
        for (const auto& jb : exchange_bonds_) {
            if (jb.u == jb.v) continue;
            v_same(jb.u, jb.v) += 0.25 * jb.coeff;
            v_same(jb.v, jb.u) += 0.25 * jb.coeff;
            w_cross(jb.u, jb.v) -= 0.25 * jb.coeff;
            w_cross(jb.v, jb.u) -= 0.25 * jb.coeff;
        }

        Eigen::VectorXd eps_u(n_orb_), eps_d(n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            eps_u(i) = onsite_pot_[static_cast<size_t>(i)] - 0.5 * hz_;
            eps_d(i) = onsite_pot_[static_cast<size_t>(i)] + 0.5 * hz_;
        }
        op.t_up = compile_1spin_tables_<Scalar>(nu, false, eps_u, v_same);
        op.t_dn = compile_1spin_tables_<Scalar>(nd, true, eps_d, v_same);
        op.du = op.t_up.dim;
        op.dd = op.t_dn.dim;
        op.dim = static_cast<int64_t>(op.du) * static_cast<int64_t>(op.dd);
        op.d_cross = (op.t_up.occ * w_cross) * op.t_dn.occ.transpose();
        if (op.t_dn.has_dense) {
            op.hd_dense_T = op.t_dn.dense_h.transpose();
        }

        for (const auto& jb : exchange_bonds_) {
            if (jb.u == jb.v || std::abs(jb.coeff) <= 1.0e-15) continue;
            auto u_uv = build_directed_1p_hop_(op.t_up.masks, op.t_up.mask_to_idx, jb.u, jb.v);
            auto d_vu = build_directed_1p_hop_(op.t_dn.masks, op.t_dn.mask_to_idx, jb.v, jb.u);
            if (!u_uv.src.empty() && !d_vu.src.empty()) {
                op.sf_ops.push_back({-0.5 * jb.coeff, std::move(u_uv), std::move(d_vu)});
            }
            auto u_vu = build_directed_1p_hop_(op.t_up.masks, op.t_up.mask_to_idx, jb.v, jb.u);
            auto d_uv = build_directed_1p_hop_(op.t_dn.masks, op.t_dn.mask_to_idx, jb.u, jb.v);
            if (!u_vu.src.empty() && !d_uv.src.empty()) {
                op.sf_ops.push_back({-0.5 * jb.coeff, std::move(u_vu), std::move(d_uv)});
            }
        }
        for (const auto& pb : pair_hopping_bonds_) {
            if (pb.u == pb.v || std::abs(pb.coeff) <= 1.0e-15) continue;
            auto u_uv = build_directed_1p_hop_(op.t_up.masks, op.t_up.mask_to_idx, pb.u, pb.v);
            auto d_uv = build_directed_1p_hop_(op.t_dn.masks, op.t_dn.mask_to_idx, pb.u, pb.v);
            if (!u_uv.src.empty() && !d_uv.src.empty()) {
                op.sf_ops.push_back({+pb.coeff, std::move(u_uv), std::move(d_uv)});
            }
            auto u_vu = build_directed_1p_hop_(op.t_up.masks, op.t_up.mask_to_idx, pb.v, pb.u);
            auto d_vu = build_directed_1p_hop_(op.t_dn.masks, op.t_dn.mask_to_idx, pb.v, pb.u);
            if (!u_vu.src.empty() && !d_vu.src.empty()) {
                op.sf_ops.push_back({+pb.coeff, std::move(u_vu), std::move(d_vu)});
            }
        }
        return op;
    }

    template <typename Scalar>
    std::tuple<Eigen::VectorXd, Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>, int>
    solve_kronecker_lanczos_(
        const KroneckerSectorOperator<Scalar>& op,
        int k_states,
        int max_iter,
        double tol,
        uint64_t seed
    ) const {
        using Vec = typename KroneckerSectorOperator<Scalar>::Vec;
        using MatOut = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        auto run_one = [&](auto&& matvec_fn, int k_sub, uint64_t s_val) {
            if constexpr (std::is_same_v<Scalar, double>) {
                return reorth_real_lanczos_lowest_cpp(matvec_fn, op.dim, k_sub, max_iter, tol, s_val);
            } else {
                return detail_graph_camps::reorth_complex_hermitian_lanczos_lowest_cpp(
                    matvec_fn, op.dim, k_sub, max_iter, tol, s_val
                );
            }
        };
        if (k_states < 2 || op.dim <= 64) {
            return run_one([&](const Eigen::Ref<const Vec>& vin, Vec& vout) { op.apply(vin, vout); }, k_states, seed);
        }
        // Two-pass Wielandt-deflated Lanczos so degenerate ground states report exact gap == 0.0 for all dim.
        auto [ev0, vec0, it0] = run_one([&](const Eigen::Ref<const Vec>& vin, Vec& vout) { op.apply(vin, vout); }, 1, seed);
        const double e0 = ev0(0);
        const Vec psi0 = vec0.col(0);
        const double w_shift = 16.0 * (std::abs(e0) + static_cast<double>(n_orb_ + 1) * max_energy_scale_ + 1.0);
        auto [ev1, vec1, it1] = run_one(
            [&](const Eigen::Ref<const Vec>& vin, Vec& vout) {
                op.apply(vin, vout);
                vout.noalias() += static_cast<Scalar>(w_shift) * psi0.dot(vin) * psi0;
            },
            1,
            seed + 1009ULL
        );
        Eigen::VectorXd evals(2);
        evals(0) = e0;
        evals(1) = ev1(0);
        MatOut evecs(op.dim, 2);
        evecs.col(0) = psi0;
        evecs.col(1) = vec1.col(0);
        return {evals, evecs, it0 + it1};
    }

    template <typename Scalar>
    FermionGraphObservablesCpp exact_sector_ed_impl_(
        bool compute_gap,
        bool compute_charge_gap,
        bool compute_pair_corr,
        int max_iter,
        double tol,
        uint64_t seed
    ) const {
        using Vec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
        using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        const auto t_start = std::chrono::steady_clock::now();
        const int k_req = (compute_gap && sector_dim_ >= 2) ? 2 : 1;
        auto op0 = build_kronecker_sector_op_<Scalar>(n_up_, n_down_);
        auto [evals, evecs, iters] = solve_kronecker_lanczos_<Scalar>(op0, k_req, max_iter, tol, seed);

        const double e0 = evals(0);
        const Vec psi0 = evecs.col(0);
        Vec h_psi0;
        op0.apply(psi0, h_psi0);
        const double variance = std::max(0.0, h_psi0.squaredNorm() - e0 * e0);

        FermionGraphObservablesCpp obs;
        obs.method = "ed";
        obs.spinful = spinful_;
        obs.n_orbitals = n_orb_;
        obs.num_qubits = P_;
        obs.n_up = n_up_;
        obs.n_down = n_down_;
        obs.n_elec = n_elec_;
        obs.sector_dimension = sector_dim_;
        obs.lanczos_iterations = iters;
        obs.energy = e0;
        obs.energy_per_site = e0 / static_cast<double>(n_orb_);
        obs.energy_per_spin = e0 / static_cast<double>(P_);
        obs.penalized_energy = e0;
        obs.energy_variance = variance;
        if (evals.size() >= 2) {
            obs.gap = std::max(0.0, evals(1) - e0);
        }
        obs.fermion_parity = static_cast<double>(target_fermion_parity());
        obs.particle_number_variance = 0.0;
        obs.n_elec_expectation = static_cast<double>(n_elec_);

        if (!spinful_) {
            Eigen::VectorXd prob(op0.du);
            for (int r = 0; r < op0.du; ++r) prob(r) = std::norm(psi0(r));
            const Eigen::VectorXd occ_mps = op0.t_up.occ.transpose() * prob;
            obs.orbital_occupancies.resize(n_orb_);
            for (int o = 0; o < n_orb_; ++o) {
                obs.orbital_occupancies(o) = occ_mps(orig_to_mps_[static_cast<size_t>(o)]);
            }
            obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return obs;
        }

        const int du = op0.du;
        const int dd = op0.dd;
        Eigen::Map<const Mat> x0(psi0.data(), du, dd);
        RowMajorMatd x0_norm2(du, dd);
        for (int r = 0; r < du; ++r) {
            for (int c = 0; c < dd; ++c) {
                x0_norm2(r, c) = std::norm(x0(r, c));
            }
        }
        const Eigen::VectorXd prob_up = x0_norm2.rowwise().sum();
        const Eigen::VectorXd prob_dn = x0_norm2.colwise().sum().transpose();
        const Eigen::VectorXd n_up_mps = op0.t_up.occ.transpose() * prob_up;
        const Eigen::VectorXd n_dn_mps = op0.t_dn.occ.transpose() * prob_dn;
        Eigen::VectorXd dbl_mps = Eigen::VectorXd::Zero(n_orb_);
        const RowMajorMatd up_x2 = op0.t_up.occ.transpose() * x0_norm2;  // (n_orb, dd)
        for (int i = 0; i < n_orb_; ++i) {
            dbl_mps(i) = up_x2.row(i).dot(op0.t_dn.occ.col(i));
        }

        // Precompute directed 1p hops (i < j) for 1-RDM, <S_tot^2>, <S_i . S_j>, and s-wave pair correlations
        Eigen::MatrixXcd rho_tot = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            rho_tot(i, i) = cd(n_up_mps(i) + n_dn_mps(i), 0.0);
        }
        Eigen::MatrixXcd g_up_mps = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);
        Eigen::MatrixXcd g_dn_mps = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);
        for (int i = 0; i < n_orb_; ++i) {
            g_up_mps(i, i) = cd(n_up_mps(i), 0.0);
            g_dn_mps(i, i) = cd(n_dn_mps(i), 0.0);
        }

        double cross_sf = 0.0;
        Eigen::MatrixXd spin_corr_mps = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        Eigen::MatrixXd pair_sw_mps = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        if (compute_pair_corr) {
            const RowMajorMatd n_sz_up = op0.t_up.occ;
            const RowMajorMatd n_sz_dn = op0.t_dn.occ;
            const RowMajorMatd uu = n_sz_up.transpose() * (x0_norm2.rowwise().sum().asDiagonal() * n_sz_up);
            const RowMajorMatd dd_m = n_sz_dn.transpose() * (x0_norm2.colwise().sum().transpose().asDiagonal() * n_sz_dn);
            const RowMajorMatd ud = n_sz_up.transpose() * x0_norm2 * n_sz_dn;
            spin_corr_mps = 0.25 * (uu + dd_m - ud - ud.transpose());
            for (int i = 0; i < n_orb_; ++i) {
                spin_corr_mps(i, i) = 0.75 * (n_up_mps(i) + n_dn_mps(i) - 2.0 * dbl_mps(i));
            }
        }

        for (int i = 0; i < n_orb_; ++i) {
            for (int j = i + 1; j < n_orb_; ++j) {
                const auto u_ij = build_directed_1p_hop_(op0.t_up.masks, op0.t_up.mask_to_idx, i, j);
                const auto d_ij = build_directed_1p_hop_(op0.t_dn.masks, op0.t_dn.mask_to_idx, i, j);
                const auto d_ji = build_directed_1p_hop_(op0.t_dn.masks, op0.t_dn.mask_to_idx, j, i);

                cd gu(0.0, 0.0), gd(0.0, 0.0);
                for (size_t k = 0; k < u_ij.src.size(); ++k) {
                    const double s = u_ij.sgn[k];
                    const int sr = u_ij.src[k];
                    const int ds = u_ij.dst[k];
                    for (int c = 0; c < dd; ++c) {
                        gu += s * std::conj(x0(ds, c)) * x0(sr, c);
                    }
                }
                for (size_t l = 0; l < d_ij.src.size(); ++l) {
                    const double s = d_ij.sgn[l];
                    const int sr = d_ij.src[l];
                    const int ds = d_ij.dst[l];
                    for (int r = 0; r < du; ++r) {
                        gd += s * std::conj(x0(r, ds)) * x0(r, sr);
                    }
                }
                g_up_mps(i, j) = gu;
                g_up_mps(j, i) = std::conj(gu);
                g_dn_mps(i, j) = gd;
                g_dn_mps(j, i) = std::conj(gd);
                rho_tot(i, j) = gu + gd;
                rho_tot(j, i) = std::conj(gu + gd);

                // Spin-flip <c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn} + h.c.>
                double sf_ij_re = 0.0;
                for (size_t k = 0; k < u_ij.src.size(); ++k) {
                    const double su = u_ij.sgn[k];
                    const int ur_s = u_ij.src[k];
                    const int ur_d = u_ij.dst[k];
                    for (size_t l = 0; l < d_ji.src.size(); ++l) {
                        const double sd = d_ji.sgn[l];
                        sf_ij_re += 2.0 * su * sd
                                    * std::real(std::conj(x0(ur_d, d_ji.dst[l])) * x0(ur_s, d_ji.src[l]));
                    }
                }
                cross_sf += sf_ij_re;
                if (compute_pair_corr) {
                    // <S_i^+ S_j^- + S_i^- S_j^+> / 2 = -0.5 * <c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn} + h.c.>
                    const double s_perp = -0.5 * sf_ij_re;
                    spin_corr_mps(i, j) += s_perp;
                    spin_corr_mps(j, i) += s_perp;

                    // On-site s-wave pair <c_{i,up}^dag c_{i,dn}^dag c_{j,dn} c_{j,up}>
                    // = <(c_{i,up}^dag c_{j,up})(c_{i,dn}^dag c_{j,dn})>
                    cd raw_pair(0.0, 0.0);
                    for (size_t k = 0; k < u_ij.src.size(); ++k) {
                        const double su = u_ij.sgn[k];
                        const int ur_s = u_ij.src[k];
                        const int ur_d = u_ij.dst[k];
                        for (size_t l = 0; l < d_ij.src.size(); ++l) {
                            const double sd = d_ij.sgn[l];
                            raw_pair += su * sd * std::conj(x0(ur_d, d_ij.dst[l])) * x0(ur_s, d_ij.src[l]);
                        }
                    }
                    const double conn_pair = std::real(raw_pair - gu * gd);
                    pair_sw_mps(i, j) = conn_pair;
                    pair_sw_mps(j, i) = conn_pair;
                }
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es_rho(rho_tot, Eigen::EigenvaluesOnly);
        obs.natural_orbital_occupancies = es_rho.eigenvalues().reverse();

        const double sz_val = 0.5 * static_cast<double>(n_up_ - n_down_);
        const double s_plus_s_minus = static_cast<double>(n_up_) - dbl_mps.sum() - cross_sf;
        obs.total_spin_s2 = std::max(0.0, sz_val * (sz_val - 1.0) + s_plus_s_minus);

        if (compute_gap && std::abs(hz_) < 1.0e-14 && n_up_ == n_down_ && n_up_ < n_orb_ && n_down_ >= 1) {
            const int64_t sec_t = binom_i64_(n_orb_, n_up_ + 1) * binom_i64_(n_orb_, n_down_ - 1);
            if (sec_t >= 1 && sec_t <= kMaxSectorEdDim) {
                auto op_t = build_kronecker_sector_op_<Scalar>(n_up_ + 1, n_down_ - 1);
                auto [ev_t, _vt, _it] = solve_kronecker_lanczos_<Scalar>(op_t, 1, max_iter, tol, seed + 37ULL);
                obs.spin_gap = std::max(0.0, ev_t(0) - e0);
            }
        }

        if (compute_charge_gap && n_up_ < n_orb_ && n_up_ >= 1) {
            const int64_t sec_p = binom_i64_(n_orb_, n_up_ + 1) * binom_i64_(n_orb_, n_down_);
            const int64_t sec_m = binom_i64_(n_orb_, n_up_ - 1) * binom_i64_(n_orb_, n_down_);
            if (sec_p >= 1 && sec_m >= 1 && std::max(sec_p, sec_m) <= kMaxSectorEdDim) {
                auto op_p = build_kronecker_sector_op_<Scalar>(n_up_ + 1, n_down_);
                auto op_m = build_kronecker_sector_op_<Scalar>(n_up_ - 1, n_down_);
                auto [ev_p, _vp, _ip] = solve_kronecker_lanczos_<Scalar>(op_p, 1, max_iter, tol, seed + 71ULL);
                auto [ev_m, _vm, _im] = solve_kronecker_lanczos_<Scalar>(op_m, 1, max_iter, tol, seed + 97ULL);
                obs.mott_charge_gap = ev_p(0) + ev_m(0) - 2.0 * e0;
            }
        }

        obs.orbital_occupancies.resize(n_orb_);
        obs.orbital_spin_z.resize(n_orb_);
        obs.orbital_double_occupancies.resize(n_orb_);
        for (int o = 0; o < n_orb_; ++o) {
            const int m_i = orig_to_mps_[static_cast<size_t>(o)];
            obs.orbital_occupancies(o) = n_up_mps(m_i) + n_dn_mps(m_i);
            obs.orbital_spin_z(o) = 0.5 * (n_up_mps(m_i) - n_dn_mps(m_i));
            obs.orbital_double_occupancies(o) = dbl_mps(m_i);
        }
        obs.double_occupancy_mean = obs.orbital_double_occupancies.mean();

        if (compute_pair_corr) {
            obs.has_pair_and_spin_corr = true;
            obs.spin_corr_matrix.resize(n_orb_, n_orb_);
            obs.pair_onsite_swave_conn_matrix.resize(n_orb_, n_orb_);
            double sw_nonloc = 0.0;
            for (int oi = 0; oi < n_orb_; ++oi) {
                const int mi = orig_to_mps_[static_cast<size_t>(oi)];
                for (int oj = 0; oj < n_orb_; ++oj) {
                    const int mj = orig_to_mps_[static_cast<size_t>(oj)];
                    obs.spin_corr_matrix(oi, oj) = spin_corr_mps(mi, mj);
                    obs.pair_onsite_swave_conn_matrix(oi, oj) = pair_sw_mps(mi, mj);
                    if (oi < oj) sw_nonloc += pair_sw_mps(mi, mj);
                }
            }
            obs.pair_onsite_swave_nonlocal_sum = sw_nonloc;
        }

        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    // ------------------------------------------------------------------------
    // Parity-Graded Multi-Slater + Strong-Bond Singlet Canonical Seed MPS
    // ------------------------------------------------------------------------
    std::vector<SiteTensor> build_canonical_seed_mps_(int chi_max, std::mt19937_64& rng) const {
        const int k_states = std::min(std::max(3, chi_max), 8);

        auto spread_positions = [](int l_tot, int count, int shift = 0) -> std::vector<int> {
            if (count <= 0) return {};
            if (count >= l_tot) {
                std::vector<int> all(static_cast<size_t>(l_tot));
                std::iota(all.begin(), all.end(), 0);
                return all;
            }
            std::set<int> used;
            std::vector<int> pos;
            for (int a = 0; a < count; ++a) {
                int cand = (static_cast<int>(std::floor((a + 0.5) * l_tot / static_cast<double>(count))) + shift)
                           % l_tot;
                while (used.count(cand)) cand = (cand + 1) % l_tot;
                used.insert(cand);
                pos.push_back(cand);
            }
            std::sort(pos.begin(), pos.end());
            return pos;
        };

        auto sample_k_sites = [&](int l_tot, int count) -> std::vector<int> {
            std::vector<int> pool(static_cast<size_t>(l_tot));
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), rng);
            pool.resize(static_cast<size_t>(count));
            return pool;
        };

        std::vector<std::vector<uint8_t>> bitstrings;
        bitstrings.reserve(static_cast<size_t>(k_states));

        if (spinful_) {
            // 1. Greedy maximal matching of strongest antiferromagnetic / hopping bonds for singlet dimer seeding
            std::vector<std::tuple<double, int, int>> scored_edges;
            std::map<std::pair<int, int>, double> edge_w;
            for (const auto& hb : hop_bonds_) {
                if (hb.u != hb.v) {
                    const auto k = std::minmax(hb.u, hb.v);
                    edge_w[k] += std::abs(hb.t_up) + std::abs(hb.t_down);
                }
            }
            for (const auto& jb : exchange_bonds_) {
                if (jb.u != jb.v) {
                    const auto k = std::minmax(jb.u, jb.v);
                    edge_w[k] += 1.5 * std::abs(jb.coeff);
                }
            }
            for (const auto& [uv, w] : edge_w) scored_edges.emplace_back(w, uv.first, uv.second);
            std::sort(scored_edges.begin(), scored_edges.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            std::vector<uint8_t> matched(static_cast<size_t>(n_orb_), 0);
            std::vector<std::pair<int, int>> disjoint_dimers;
            for (const auto& [w, u, v] : scored_edges) {
                (void)w;
                if (!matched[static_cast<size_t>(u)] && !matched[static_cast<size_t>(v)]) {
                    matched[static_cast<size_t>(u)] = 1;
                    matched[static_cast<size_t>(v)] = 1;
                    disjoint_dimers.emplace_back(u, v);
                }
            }

            // Spread spin-up and staggered spin-down
            std::vector<uint8_t> b1(static_cast<size_t>(P_), 0);
            for (int x : spread_positions(n_orb_, n_up_, 0)) b1[static_cast<size_t>(2 * x)] = 1;
            for (int x : spread_positions(n_orb_, n_down_, 1)) b1[static_cast<size_t>(2 * x + 1)] = 1;
            bitstrings.push_back(std::move(b1));

            if (!disjoint_dimers.empty() && static_cast<int>(bitstrings.size()) < k_states) {
                const int n_d_act = std::min({n_up_, n_down_, static_cast<int>(disjoint_dimers.size())});
                const auto d_sel = spread_positions(static_cast<int>(disjoint_dimers.size()), n_d_act, 0);
                for (int ph = 0; ph < 2 && static_cast<int>(bitstrings.size()) < k_states; ++ph) {
                    std::vector<uint8_t> bd(static_cast<size_t>(P_), 0);
                    int uu = 0, ud = 0;
                    for (size_t mi = 0; mi < d_sel.size(); ++mi) {
                        const auto [s0, s1] = disjoint_dimers[static_cast<size_t>(d_sel[mi])];
                        if (((static_cast<int>(mi) + ph) & 1) == 0) {
                            bd[static_cast<size_t>(2 * s0)] = 1;
                            bd[static_cast<size_t>(2 * s1 + 1)] = 1;
                        } else {
                            bd[static_cast<size_t>(2 * s0 + 1)] = 1;
                            bd[static_cast<size_t>(2 * s1)] = 1;
                        }
                        ++uu;
                        ++ud;
                    }
                    for (int x = 0; x < n_orb_; ++x) {
                        if (uu < n_up_ && bd[static_cast<size_t>(2 * x)] == 0) {
                            bd[static_cast<size_t>(2 * x)] = 1;
                            ++uu;
                        }
                        if (ud < n_down_ && bd[static_cast<size_t>(2 * x + 1)] == 0) {
                            bd[static_cast<size_t>(2 * x + 1)] = 1;
                            ++ud;
                        }
                    }
                    bitstrings.push_back(std::move(bd));
                }
            }

            // Cooper-paired doubly occupied seed
            if (static_cast<int>(bitstrings.size()) < k_states) {
                std::vector<uint8_t> b2(static_cast<size_t>(P_), 0);
                const int n_pairs = std::min(n_up_, n_down_);
                for (int x : spread_positions(n_orb_, n_pairs, 0)) {
                    b2[static_cast<size_t>(2 * x)] = 1;
                    b2[static_cast<size_t>(2 * x + 1)] = 1;
                }
                int ru = n_up_ - n_pairs, rd = n_down_ - n_pairs;
                for (int x = 0; x < n_orb_; ++x) {
                    if (ru > 0 && b2[static_cast<size_t>(2 * x)] == 0) {
                        b2[static_cast<size_t>(2 * x)] = 1;
                        --ru;
                    }
                    if (rd > 0 && b2[static_cast<size_t>(2 * x + 1)] == 0) {
                        b2[static_cast<size_t>(2 * x + 1)] = 1;
                        --rd;
                    }
                }
                bitstrings.push_back(std::move(b2));
            }

            while (static_cast<int>(bitstrings.size()) < k_states) {
                std::vector<uint8_t> bk(static_cast<size_t>(P_), 0);
                for (int x : sample_k_sites(n_orb_, n_up_)) bk[static_cast<size_t>(2 * x)] = 1;
                for (int x : sample_k_sites(n_orb_, n_down_)) bk[static_cast<size_t>(2 * x + 1)] = 1;
                bitstrings.push_back(std::move(bk));
            }
        } else {
            std::vector<uint8_t> b1(static_cast<size_t>(P_), 0);
            for (int x : spread_positions(n_orb_, n_elec_, 0)) b1[static_cast<size_t>(x)] = 1;
            bitstrings.push_back(std::move(b1));
            while (static_cast<int>(bitstrings.size()) < k_states) {
                std::vector<uint8_t> bk(static_cast<size_t>(P_), 0);
                for (int x : sample_k_sites(n_orb_, n_elec_)) bk[static_cast<size_t>(x)] = 1;
                bitstrings.push_back(std::move(bk));
            }
        }

        std::vector<std::vector<int>> cum_par(
            static_cast<size_t>(k_states), std::vector<int>(static_cast<size_t>(P_), 0)
        );
        for (int ki = 0; ki < k_states; ++ki) {
            int p_acc = 0;
            for (int q = 0; q < P_; ++q) {
                p_acc ^= static_cast<int>(bitstrings[static_cast<size_t>(ki)][static_cast<size_t>(q)]);
                cum_par[static_cast<size_t>(ki)][static_cast<size_t>(q)] = p_acc;
            }
        }

        std::normal_distribution<double> nd(0.0, 1.0);
        Eigen::VectorXcd amps(k_states);
        for (int ki = 0; ki < k_states; ++ki) amps(ki) = cd(nd(rng), 0.3 * nd(rng));
        amps(0) = cd(1.5, 0.0);
        amps.normalize();

        std::vector<SiteTensor> tensors(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            const int dl = (q == 0) ? 1 : k_states;
            const int dr = (q == P_ - 1) ? 1 : k_states;
            tensors[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
            tensors[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int ki = 0; ki < k_states; ++ki) {
                const int occ = static_cast<int>(bitstrings[static_cast<size_t>(ki)][static_cast<size_t>(q)]);
                const int rl = (q == 0) ? 0 : ki;
                const int rr = (q == P_ - 1) ? 0 : ki;
                tensors[static_cast<size_t>(q)][occ](rl, rr) += (q == 0) ? amps(ki) : cd(1.0, 0.0);
                if (dl > 1 && dr > 1) {
                    const int tp = cum_par[static_cast<size_t>(ki)][static_cast<size_t>(q)];
                    std::vector<int> partners;
                    for (int kp = 0; kp < dr; ++kp) {
                        if (kp != rr && cum_par[static_cast<size_t>(kp)][static_cast<size_t>(q)] == tp) {
                            partners.push_back(kp);
                        }
                    }
                    if (!partners.empty()) {
                        const int kp_sel = partners[static_cast<size_t>(ki) % partners.size()];
                        tensors[static_cast<size_t>(q)][occ](rl, kp_sel) += 0.02 * cd(nd(rng), 0.5 * nd(rng));
                    }
                }
            }
        }

        for (int q = 0; q < P_ - 1; ++q) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(2 * dl, dr);
            mat.topRows(dl) = tensors[static_cast<size_t>(q)][0];
            mat.bottomRows(dl) = tensors[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = std::max(1, std::min(chi_max, static_cast<int>(svd.singularValues().size())));
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(rk);
            tensors[static_cast<size_t>(q)][0] = uk.topRows(dl);
            tensors[static_cast<size_t>(q)][1] = uk.bottomRows(dl);
            Eigen::MatrixXcd sv_vh =
                svd.singularValues().head(rk).asDiagonal() * svd.matrixV().adjoint().topRows(rk);
            tensors[static_cast<size_t>(q + 1)][0] = sv_vh * tensors[static_cast<size_t>(q + 1)][0];
            tensors[static_cast<size_t>(q + 1)][1] = sv_vh * tensors[static_cast<size_t>(q + 1)][1];
        }
        return tensors;
    }

    void run_single_trial_(
        double c_pen,
        const BitPackedPauliSumCpp& h_pen_base,
        double lam,
        int chi_max,
        int n_sweeps,
        int mode,
        int polish_sweeps,
        int lanczos_iter,
        double tol,
        uint64_t seed,
        int trial_idx,
        int n_trials_tot,
        const IncumbentState* warm_start,
        IncumbentState* out_inc
    ) const {
        BitPackedPauliSumCpp h_eff = h_pen_base;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) {
                h_eff.conjugate_gates_in_place(clifford_gates, true);
            }
        } else {
            std::mt19937_64 rng(seed);
            tensors = build_canonical_seed_mps_(chi_max, rng);
        }

        const bool allow_cl2 = (mode == 1 || mode == 2);
        const auto& cosets =
            (mode == 1) ? get_cl2_u1_number_cosets_cpp() : get_cl2_parity_even_fermion_cosets_cpp();

        Eigen::VectorXd bond_entropies;
        std::vector<double> sweep_e_hist;
        int disentangle_moves = 0;

        detail_graph_camps::run_two_site_pauli_camps_sweeps(
            P_,
            h_eff,
            clifford_gates,
            tensors,
            cosets,
            allow_cl2,
            chi_max,
            n_sweeps,
            polish_sweeps,
            lanczos_iter,
            tol,
            c_pen,
            trial_idx,
            n_trials_tot,
            bond_entropies,
            sweep_e_hist,
            disentangle_moves
        );

        const double pen_e =
            c_pen + ((h_eff.num_terms > 0) ? detail_graph_camps::measure_table_mps(h_eff, {}, tensors).sum() : 0.0);
        const double phys_e =
            c_phys_
            + ((h_phys_.num_terms > 0)
                   ? detail_graph_camps::measure_table_mps(h_phys_, clifford_gates, tensors).sum()
                   : 0.0);

        // Measure <Z_q>, global parity <prod_q Z_q>, and on-site <Z_{2i} Z_{2i+1}> in one batched contraction
        BitPackedPauliSumCpp loc_tab(P_);
        std::vector<std::pair<int, int>> par_ops(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            par_ops[static_cast<size_t>(q)] = {q, 2};
            loc_tab.add_term(1.0, {{q, 2}});
        }
        loc_tab.add_term(1.0, par_ops);
        if (spinful_) {
            for (int i = 0; i < n_orb_; ++i) {
                loc_tab.add_term(1.0, {{2 * i, 2}, {2 * i + 1, 2}});
            }
        }
        const Eigen::VectorXd loc_vals = detail_graph_camps::measure_table_mps(loc_tab, clifford_gates, tensors);

        Eigen::VectorXd n_q(P_);
        for (int q = 0; q < P_; ++q) {
            n_q(q) = 0.5 * (1.0 - loc_vals(q));
        }
        const double f_parity = loc_vals(P_);
        const double n_exp = n_q.sum();

        FermionGraphObservablesCpp obs;
        obs.method = (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps");
        obs.spinful = spinful_;
        obs.n_orbitals = n_orb_;
        obs.num_qubits = P_;
        obs.n_up = n_up_;
        obs.n_down = n_down_;
        obs.n_elec = n_elec_;
        obs.sector_dimension = sector_dim_;
        obs.energy = phys_e;
        obs.energy_per_site = phys_e / static_cast<double>(n_orb_);
        obs.energy_per_spin = phys_e / static_cast<double>(P_);
        obs.penalized_energy = pen_e;
        obs.fermion_parity = f_parity;
        obs.n_elec_expectation = n_exp;
        obs.particle_number_variance = std::max(0.0, (pen_e - phys_e) / std::max(1.0e-12, lam));

        obs.orbital_occupancies.resize(n_orb_);
        if (spinful_) {
            obs.orbital_spin_z.resize(n_orb_);
            obs.orbital_double_occupancies.resize(n_orb_);
            for (int o = 0; o < n_orb_; ++o) {
                const int mi = orig_to_mps_[static_cast<size_t>(o)];
                const double nu_i = n_q(2 * mi);
                const double nd_i = n_q(2 * mi + 1);
                const double zz_i = loc_vals(P_ + 1 + mi);
                const double dbl_i = 0.25 * (1.0 - loc_vals(2 * mi) - loc_vals(2 * mi + 1) + zz_i);
                obs.orbital_occupancies(o) = nu_i + nd_i;
                obs.orbital_spin_z(o) = 0.5 * (nu_i - nd_i);
                obs.orbital_double_occupancies(o) = dbl_i;
            }
            obs.double_occupancy_mean = obs.orbital_double_occupancies.mean();
        } else {
            for (int o = 0; o < n_orb_; ++o) {
                obs.orbital_occupancies(o) = n_q(orig_to_mps_[static_cast<size_t>(o)]);
            }
        }

        obs.sweep_energies =
            Eigen::Map<const Eigen::VectorXd>(sweep_e_hist.data(), static_cast<Eigen::Index>(sweep_e_hist.size()));
        obs.bond_entropies = bond_entropies;
        obs.half_cut_entropy = bond_entropies(std::max(0, P_ / 2 - 1));
        obs.max_bond_entropy = bond_entropies.maxCoeff();
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        obs.clifford_coset_space =
            (mode == 2) ? "parity_even_12_cosets"
                        : ((mode == 1) ? "u1_number_conserving_4_cosets" : "identity_mps_baseline");

        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) {
            max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        }
        obs.max_bond_dim_used = max_bd;

        out_inc->energy = pen_e;  // Rayleigh-Ritz comparison key on sector-penalized functional
        out_inc->penalized_energy = pen_e;
        out_inc->physical_energy = phys_e;  // Live unpenalized E reported in Snapshot(Root()["active"])
        out_inc->half_cut_entropy = obs.half_cut_entropy;
        out_inc->max_entropy = obs.max_bond_entropy;
        out_inc->max_bond_dim_used = obs.max_bond_dim_used;
        out_inc->disentangle_moves = obs.disentangle_moves;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);
    }

    void finalize_post_observables_(
        IncumbentState& inc,
        uint64_t seed,
        bool compute_variance,
        bool compute_magic,
        int magic_samples,
        bool compute_pair_corr
    ) const {
        if (compute_variance && h_phys_.num_terms <= 1600) {
            auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_phys_);
            const double e_off = inc.obs.energy - c_phys_;
            const double h2_off_exp =
                (h_off_sq.num_terms > 0)
                    ? detail_graph_camps::measure_table_mps(h_off_sq, inc.clifford_gates, inc.tensors).sum()
                    : 0.0;
            inc.obs.energy_variance = std::max(0.0, c0_sq + h2_off_exp - e_off * e_off);
        }
        if (compute_magic) {
            inc.obs.magic_m2 = detail_graph_camps::compute_mps_magic_m2(inc.tensors, magic_samples, seed);
        }
        if (compute_pair_corr && spinful_ && n_orb_ <= 20) {
            evaluate_mps_pair_and_spin_correlations_(inc);
        }
    }

    void evaluate_mps_pair_and_spin_correlations_(IncumbentState& inc) const {
        using PauliWordKey = std::pair<
            std::array<uint64_t, BitPackedPauliSumCpp::kWords>,
            std::array<uint64_t, BitPackedPauliSumCpp::kWords>
        >;

        BitPackedPauliSumCpp u_tab(P_);
        std::map<PauliWordKey, int> key_to_uid;
        std::vector<double> row_c0;
        std::vector<std::vector<std::pair<int, double>>> row_terms;

        auto register_pauli_poly = [&](double c0, const BitPackedPauliSumCpp& dt) -> int {
            const int ridx = static_cast<int>(row_c0.size());
            row_c0.push_back(c0);
            std::vector<std::pair<int, double>> vec;
            vec.reserve(static_cast<size_t>(dt.num_terms));
            for (int m = 0; m < dt.num_terms; ++m) {
                const double sw = dt.signed_weight(m);
                if (std::abs(sw) <= 1.0e-15) continue;
                const PauliWordKey k = {dt.x_words[static_cast<size_t>(m)], dt.z_words[static_cast<size_t>(m)]};
                auto it = key_to_uid.find(k);
                int uid = 0;
                if (it == key_to_uid.end()) {
                    uid = u_tab.num_terms;
                    key_to_uid.emplace(k, uid);
                    u_tab.x_words.push_back(k.first);
                    u_tab.z_words.push_back(k.second);
                    u_tab.signs.push_back(0);
                    u_tab.weights.push_back(1.0);
                    ++u_tab.num_terms;
                } else {
                    uid = it->second;
                }
                vec.emplace_back(uid, sw);
            }
            row_terms.push_back(std::move(vec));
            return ridx;
        };

        auto register_monomial = [&](const std::vector<std::pair<int, bool>>& ops, cd coeff = cd(1.0, 0.0)) -> int {
            auto [c0, dt] = fermion_monomial_hermitian_bitpacked_cpp(P_, ops, coeff);
            return register_pauli_poly(c0, dt);
        };

        // 1. Single-mode <Z_q> and <Z_p Z_q> for exact <S_i^z S_j^z> and <n_i>
        std::vector<int> z1_row(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            BitPackedPauliSumCpp t1(P_);
            t1.add_term(1.0, {{q, 2}});
            z1_row[static_cast<size_t>(q)] = register_pauli_poly(0.0, t1);
        }
        std::map<std::pair<int, int>, int> zz_row;
        for (int p = 0; p < P_; ++p) {
            for (int q = p + 1; q < P_; ++q) {
                BitPackedPauliSumCpp t2(P_);
                t2.add_term(1.0, {{p, 2}, {q, 2}});
                zz_row[{p, q}] = register_pauli_poly(0.0, t2);
            }
        }

        struct PairRowIds {
            int gu_re = -1;
            int gu_im = -1;
            int gd_re = -1;
            int gd_im = -1;
            int sf_re = -1;
            int pair_re = -1;
        };
        std::map<std::pair<int, int>, PairRowIds> pair_ids;
        for (int i = 0; i < n_orb_; ++i) {
            for (int j = i + 1; j < n_orb_; ++j) {
                PairRowIds ids;
                // Re <c_i^dag c_j> = 0.5 * <c_i^dag c_j + c_j^dag c_i>
                ids.gu_re = register_monomial({{2 * i, true}, {2 * j, false}}, cd(1.0, 0.0));
                // Im <c_i^dag c_j> = 0.5 * <(-i) c_i^dag c_j + (+i) c_j^dag c_i>
                if (!is_real_hamiltonian_) {
                    ids.gu_im = register_monomial({{2 * i, true}, {2 * j, false}}, cd(0.0, -1.0));
                }
                ids.gd_re = register_monomial({{2 * i + 1, true}, {2 * j + 1, false}}, cd(1.0, 0.0));
                if (!is_real_hamiltonian_) {
                    ids.gd_im = register_monomial({{2 * i + 1, true}, {2 * j + 1, false}}, cd(0.0, -1.0));
                }
                // 0.5 * <c_{i,up}^dag c_{j,up} c_{j,dn}^dag c_{i,dn} + h.c.>
                ids.sf_re = register_monomial(
                    {{2 * i, true}, {2 * j, false}, {2 * j + 1, true}, {2 * i + 1, false}}, cd(1.0, 0.0)
                );
                // 0.5 * <c_{i,up}^dag c_{i,dn}^dag c_{j,dn} c_{j,up} + h.c.>
                ids.pair_re = register_monomial(
                    {{2 * i, true}, {2 * i + 1, true}, {2 * j + 1, false}, {2 * j, false}}, cd(1.0, 0.0)
                );
                pair_ids[{i, j}] = ids;
            }
        }

        const Eigen::VectorXd u_exp =
            detail_graph_camps::measure_table_mps(u_tab, inc.clifford_gates, inc.tensors);
        std::vector<double> rv = row_c0;
        for (size_t ri = 0; ri < rv.size(); ++ri) {
            double acc = rv[ri];
            for (const auto& [uid, w] : row_terms[ri]) acc += w * u_exp(uid);
            rv[ri] = acc;
        }

        auto n2_val = [&](int p, int q) -> double {
            if (p == q) return 0.5 * (1.0 - rv[static_cast<size_t>(z1_row[static_cast<size_t>(p)])]);
            const auto k = std::minmax(p, q);
            return 0.25 * (1.0
                           - rv[static_cast<size_t>(z1_row[static_cast<size_t>(k.first)])]
                           - rv[static_cast<size_t>(z1_row[static_cast<size_t>(k.second)])]
                           + rv[static_cast<size_t>(zz_row.at(k))]);
        };

        Eigen::MatrixXd spin_corr_mps = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        Eigen::MatrixXd pair_sw_mps = Eigen::MatrixXd::Zero(n_orb_, n_orb_);
        Eigen::MatrixXcd rho_tot = Eigen::MatrixXcd::Zero(n_orb_, n_orb_);

        double n_tot_sq = 0.0;
        for (int p = 0; p < P_; ++p) {
            for (int q = 0; q < P_; ++q) n_tot_sq += n2_val(p, q);
        }
        inc.obs.particle_number_variance =
            std::max(0.0, n_tot_sq - inc.obs.n_elec_expectation * inc.obs.n_elec_expectation);

        for (int i = 0; i < n_orb_; ++i) {
            const double nu_i = n2_val(2 * i, 2 * i);
            const double nd_i = n2_val(2 * i + 1, 2 * i + 1);
            const double dbl_i = n2_val(2 * i, 2 * i + 1);
            rho_tot(i, i) = cd(nu_i + nd_i, 0.0);
            spin_corr_mps(i, i) = 0.75 * (nu_i + nd_i - 2.0 * dbl_i);
        }

        for (int i = 0; i < n_orb_; ++i) {
            for (int j = i + 1; j < n_orb_; ++j) {
                const auto& ids = pair_ids.at({i, j});
                const cd gu(
                    rv[static_cast<size_t>(ids.gu_re)],
                    (ids.gu_im >= 0) ? rv[static_cast<size_t>(ids.gu_im)] : 0.0
                );
                const cd gd(
                    rv[static_cast<size_t>(ids.gd_re)],
                    (ids.gd_im >= 0) ? rv[static_cast<size_t>(ids.gd_im)] : 0.0
                );
                rho_tot(i, j) = gu + gd;
                rho_tot(j, i) = std::conj(gu + gd);

                const double sz_ij =
                    0.25 * (n2_val(2 * i, 2 * j) + n2_val(2 * i + 1, 2 * j + 1)
                            - n2_val(2 * i, 2 * j + 1) - n2_val(2 * i + 1, 2 * j));
                const double s_perp = -rv[static_cast<size_t>(ids.sf_re)];
                spin_corr_mps(i, j) = sz_ij + s_perp;
                spin_corr_mps(j, i) = sz_ij + s_perp;

                const double raw_pair_re = rv[static_cast<size_t>(ids.pair_re)];
                const double conn_pair = raw_pair_re - std::real(gu * gd);
                pair_sw_mps(i, j) = conn_pair;
                pair_sw_mps(j, i) = conn_pair;
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es_rho(rho_tot, Eigen::EigenvaluesOnly);
        inc.obs.natural_orbital_occupancies = es_rho.eigenvalues().reverse();
        inc.obs.total_spin_s2 = std::max(0.0, spin_corr_mps.sum());

        inc.obs.has_pair_and_spin_corr = true;
        inc.obs.spin_corr_matrix.resize(n_orb_, n_orb_);
        inc.obs.pair_onsite_swave_conn_matrix.resize(n_orb_, n_orb_);
        double sw_nonloc = 0.0;
        for (int oi = 0; oi < n_orb_; ++oi) {
            const int mi = orig_to_mps_[static_cast<size_t>(oi)];
            for (int oj = 0; oj < n_orb_; ++oj) {
                const int mj = orig_to_mps_[static_cast<size_t>(oj)];
                inc.obs.spin_corr_matrix(oi, oj) = spin_corr_mps(mi, mj);
                inc.obs.pair_onsite_swave_conn_matrix(oi, oj) = pair_sw_mps(mi, mj);
                if (oi < oj) sw_nonloc += pair_sw_mps(mi, mj);
            }
        }
        inc.obs.pair_onsite_swave_nonlocal_sum = sw_nonloc;
    }
};

}  // namespace equipoise
