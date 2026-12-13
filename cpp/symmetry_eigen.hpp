// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

// ============================================================================
// C++20 + Eigen + kamepoolalloc Automatic Symmetry Reduction & Selection-Rule
// Dynamical Correlations Engine (`symmetry.py` <-> `symmetry_eigen.hpp`)
//
// Accelerates Layer-2 and Layer-3 numerical kernels while preserving all Python
// runtime algebraic audits (`SymmetryReductionCertificate`, Burnside character
// orthogonality, dimension-sum verification, and P0/P1 guardrails):
//   1. 64-bit / 32-bit bitstate permutations & binary-searched Pauli sparse COO
//      construction with `x_mask`-grouped term coalescing (`XX + YY` zero
//      cancellation and 2x-4x fewer binary searches).
//   2. Zero-allocation sparse-COO-to-isometry application `H @ V` (eliminating
//      single-threaded Python `np.add.at` and 128 MiB temporary gather buffers).
//   3. Translation orbit enumeration, stabilizer character check, and orthonormal
//      Bloch isometry assembly `V_k`.
//   4. Inter-sector raising operator `S_q^+ : V_{n_down=k} -> V_{n_down=k-1}` and
//      full-space `S_q^{x,y,z}` bitwise statevector actions.
//   5. Multi-threaded dynamic-work-stealing Hermitian irrep block diagonalization
//      (`Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd>`).
//   6. Zero-3D-buffer geometric-phasor selection-rule dynamical structure-factor
//      correlator `C_{ab}(q, t; T)` across all three symmetry regimes:
//        - Mode 0: Wigner-Eckart `SU(2)` highest-weight (`Delta S in {0, +-1}`)
//        - Mode 1: Aligned `U(1)_{n_hat}` (`Delta n_down in {0, +-1}`)
//        - Mode 2: General anisotropic / SOC `Z_2 x k` spin-1/2
// ============================================================================

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

namespace symmetry_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
using cd_t = std::complex<double>;
using RowMatXcd = Eigen::Matrix<cd_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline uint32_t permute_one_state_u32(uint32_t s, int num_sites, const int* perm_shifts_new) noexcept {
    // `perm_shifts_new[sh_old]` holds `sh_new = num_sites - 1 - perm[num_sites - 1 - sh_old]`
    uint32_t out = 0U;
    uint32_t tmp = s;
    while (tmp != 0U) {
        const int sh_old = std::countr_zero(tmp);
        tmp &= (tmp - 1U);
        out |= (uint32_t{1} << perm_shifts_new[sh_old]);
    }
    return out;
}

}  // namespace symmetry_detail

struct SymmetryAmbientCooCpp {
    Eigen::VectorXd diag;
    std::vector<int64_t> row_idx;
    std::vector<int64_t> col_idx;
    std::vector<std::complex<double>> off_vals;
};

// 1. Fast bitstate permutation `U_perm |s>` (`bit (N - 1 - j)` moves to `bit (N - 1 - perm[j])`).
inline std::vector<uint32_t> permute_bitstates_u32_cpp(
    const uint32_t* states,
    size_t n_states,
    int num_sites,
    const std::vector<int>& perm) {
    if (static_cast<int>(perm.size()) != num_sites) {
        throw std::invalid_argument("perm size must equal num_sites in permute_bitstates_u32_cpp");
    }
    std::array<int, 32> shifts_new{};
    for (int j = 0; j < num_sites; ++j) {
        const int sh_old = num_sites - 1 - j;
        const int sh_new = num_sites - 1 - perm[static_cast<size_t>(j)];
        shifts_new[static_cast<size_t>(sh_old)] = sh_new;
    }

    std::vector<uint32_t> out(n_states, 0U);
    if (n_states >= 8192) {
        const size_t chunk = 2048;
        const size_t n_chunks = (n_states + chunk - 1) / chunk;
        parallel_for_std_threads(n_chunks, [&](size_t c_id) {
            const size_t lo = c_id * chunk;
            const size_t hi = std::min(n_states, lo + chunk);
            for (size_t i = lo; i < hi; ++i) {
                out[i] = symmetry_detail::permute_one_state_u32(states[i], num_sites, shifts_new.data());
            }
        });
    } else {
        for (size_t i = 0; i < n_states; ++i) {
            out[i] = symmetry_detail::permute_one_state_u32(states[i], num_sites, shifts_new.data());
        }
    }
    return out;
}

// 2. Bit-packed Pauli sparse COO builder with `x_mask` grouping and C++20 `std::popcount`.
inline SymmetryAmbientCooCpp build_spin_half_ambient_coo_cpp(
    int num_qubits,
    const uint32_t* x_masks,
    const uint32_t* z_masks,
    const int32_t* y_counts,
    const double* weights_meV,
    size_t n_terms,
    const uint32_t* states,
    size_t dim) {
    using cd_t = std::complex<double>;
    SymmetryAmbientCooCpp res;
    res.diag = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dim));
    if (dim == 0 || n_terms == 0) {
        return res;
    }

    const bool is_full = (num_qubits < 31) && (dim == (size_t{1} << num_qubits)) &&
                         (states[0] == 0U) && (states[dim - 1] == static_cast<uint32_t>(dim - 1));

    double const_shift = 0.0;
    struct DiagTerm {
        uint32_t z_mask;
        double w;
    };
    struct OffSubTerm {
        uint32_t z_mask;
        cd_t phase_y;
    };

    std::vector<DiagTerm> diag_terms;
    std::unordered_map<uint32_t, size_t> x_group_map;
    std::vector<uint32_t> off_x_masks;
    std::vector<std::vector<OffSubTerm>> off_groups;

    for (size_t m = 0; m < n_terms; ++m) {
        const double w = weights_meV[m];
        if (std::abs(w) <= 1.0e-15) continue;
        const uint32_t xm = x_masks[m];
        const uint32_t zm = z_masks[m];
        if (xm == 0U) {
            if (zm == 0U) {
                const_shift += w;
            } else {
                diag_terms.push_back({zm, w});
            }
            continue;
        }
        const int ny_mod = ((y_counts[m] % 4) + 4) % 4;
        cd_t ph;
        if (ny_mod == 0) {
            ph = cd_t(w, 0.0);
        } else if (ny_mod == 1) {
            ph = cd_t(0.0, w);
        } else if (ny_mod == 2) {
            ph = cd_t(-w, 0.0);
        } else {
            ph = cd_t(0.0, -w);
        }
        auto it = x_group_map.find(xm);
        if (it == x_group_map.end()) {
            const size_t gid = off_x_masks.size();
            x_group_map.emplace(xm, gid);
            off_x_masks.push_back(xm);
            off_groups.push_back({OffSubTerm{zm, ph}});
        } else {
            off_groups[it->second].push_back({zm, ph});
        }
    }

    const size_t n_diag = diag_terms.size();
    const size_t n_xgrp = off_x_masks.size();

    auto process_range = [&](size_t lo,
                             size_t hi,
                             std::vector<int64_t>& rows_out,
                             std::vector<int64_t>& cols_out,
                             std::vector<cd_t>& vals_out) {
        for (size_t c_idx = lo; c_idx < hi; ++c_idx) {
            const uint32_t s = states[c_idx];
            double d_acc = const_shift;
            for (size_t d_i = 0; d_i < n_diag; ++d_i) {
                const int par = std::popcount(s & diag_terms[d_i].z_mask) & 1;
                d_acc += (par == 0) ? diag_terms[d_i].w : -diag_terms[d_i].w;
            }
            res.diag(static_cast<Eigen::Index>(c_idx)) = d_acc;

            for (size_t g = 0; g < n_xgrp; ++g) {
                const uint32_t tgt = s ^ off_x_masks[g];
                int64_t r_idx = -1;
                if (is_full) {
                    r_idx = static_cast<int64_t>(tgt);
                } else {
                    const uint32_t* it = std::lower_bound(states, states + dim, tgt);
                    if (it == states + dim || *it != tgt) continue;
                    r_idx = static_cast<int64_t>(it - states);
                }
                cd_t amp(0.0, 0.0);
                const auto& subs = off_groups[g];
                for (size_t k = 0; k < subs.size(); ++k) {
                    const int z_par = std::popcount(s & subs[k].z_mask) & 1;
                    amp += (z_par == 0) ? subs[k].phase_y : -subs[k].phase_y;
                }
                if (std::abs(amp.real()) > 1.0e-16 || std::abs(amp.imag()) > 1.0e-16) {
                    rows_out.push_back(r_idx);
                    cols_out.push_back(static_cast<int64_t>(c_idx));
                    vals_out.push_back(amp);
                }
            }
        }
    };

    if (dim >= 2048 && (n_diag + n_xgrp) >= 4) {
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const size_t n_th = std::min<size_t>(std::min<size_t>(hw, 16), (dim + 511) / 512);
        if (n_th > 1) {
            std::vector<std::vector<int64_t>> t_rows(n_th), t_cols(n_th);
            std::vector<std::vector<cd_t>> t_vals(n_th);
            std::vector<std::thread> workers;
            workers.reserve(n_th - 1);
            const size_t chunk = (dim + n_th - 1) / n_th;
            for (size_t tid = 0; tid < n_th; ++tid) {
                const size_t lo = tid * chunk;
                const size_t hi = std::min(dim, lo + chunk);
                auto fn = [&, tid, lo, hi]() {
                    if (lo >= hi) return;
                    const size_t est = (hi - lo) * std::max<size_t>(1, n_xgrp / 2);
                    t_rows[tid].reserve(est);
                    t_cols[tid].reserve(est);
                    t_vals[tid].reserve(est);
                    process_range(lo, hi, t_rows[tid], t_cols[tid], t_vals[tid]);
                };
                if (tid + 1 < n_th) {
                    workers.emplace_back(fn);
                } else {
                    fn();
                }
            }
            for (auto& th : workers) th.join();
            size_t tot_nnz = 0;
            for (size_t tid = 0; tid < n_th; ++tid) tot_nnz += t_rows[tid].size();
            res.row_idx.reserve(tot_nnz);
            res.col_idx.reserve(tot_nnz);
            res.off_vals.reserve(tot_nnz);
            for (size_t tid = 0; tid < n_th; ++tid) {
                res.row_idx.insert(res.row_idx.end(), t_rows[tid].begin(), t_rows[tid].end());
                res.col_idx.insert(res.col_idx.end(), t_cols[tid].begin(), t_cols[tid].end());
                res.off_vals.insert(res.off_vals.end(), t_vals[tid].begin(), t_vals[tid].end());
            }
            return res;
        }
    }

    const size_t est = dim * std::max<size_t>(1, n_xgrp / 2);
    res.row_idx.reserve(est);
    res.col_idx.reserve(est);
    res.off_vals.reserve(est);
    process_range(0, dim, res.row_idx, res.col_idx, res.off_vals);
    return res;
}

// 3. Zero-temporary-buffer sparse-COO-to-isometry product `H @ V` (`(D x D) * (D x r)`).
inline symmetry_detail::RowMatXcd apply_sparse_coo_to_isometry_cpp(
    const Eigen::Ref<const Eigen::VectorXd>& diag,
    const int64_t* row_idx,
    const int64_t* col_idx,
    const std::complex<double>* off_vals,
    size_t nnz,
    const Eigen::Ref<const symmetry_detail::RowMatXcd>& v_iso) {
    using namespace symmetry_detail;
    const Eigen::Index dim = diag.size();
    const Eigen::Index r_cols = v_iso.cols();
    RowMatXcd hv(dim, r_cols);
    if (dim == 0 || r_cols == 0) {
        return hv;
    }

    for (Eigen::Index i = 0; i < dim; ++i) {
        hv.row(i).noalias() = diag(i) * v_iso.row(i);
    }
    if (nnz == 0) {
        return hv;
    }

    if (r_cols >= 32 && nnz * static_cast<size_t>(r_cols) >= 131072ULL) {
        // Partition across column strips so threads never contend on output rows!
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const Eigen::Index n_th =
            std::min<Eigen::Index>(static_cast<Eigen::Index>(std::min(hw, 16U)), (r_cols + 15) / 16);
        if (n_th > 1) {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_th - 1));
            const Eigen::Index col_chunk = (r_cols + n_th - 1) / n_th;
            for (Eigen::Index tid = 0; tid < n_th; ++tid) {
                const Eigen::Index c0 = tid * col_chunk;
                const Eigen::Index c1 = std::min(r_cols, c0 + col_chunk);
                auto fn = [&, c0, c1]() {
                    if (c0 >= c1) return;
                    const Eigen::Index cw = c1 - c0;
                    for (size_t k = 0; k < nnz; ++k) {
                        hv.block(static_cast<Eigen::Index>(row_idx[k]), c0, 1, cw).noalias() +=
                            off_vals[k] * v_iso.block(static_cast<Eigen::Index>(col_idx[k]), c0, 1, cw);
                    }
                };
                if (tid + 1 < n_th) {
                    workers.emplace_back(fn);
                } else {
                    fn();
                }
            }
            for (auto& th : workers) th.join();
            return hv;
        }
    }

    if (r_cols == 1) {
        cd_t* hv_p = hv.data();
        const cd_t* v_p = v_iso.data();
        for (size_t k = 0; k < nnz; ++k) {
            hv_p[row_idx[k]] += off_vals[k] * v_p[col_idx[k]];
        }
    } else {
        for (size_t k = 0; k < nnz; ++k) {
            hv.row(static_cast<Eigen::Index>(row_idx[k])).noalias() +=
                off_vals[k] * v_iso.row(static_cast<Eigen::Index>(col_idx[k]));
        }
    }
    return hv;
}

// 4. Translation orbit decomposition and orthonormal Bloch basis assembly `V_k`.
inline std::vector<std::tuple<std::vector<int>, int, symmetry_detail::RowMatXcd>>
build_translation_bloch_isometries_cpp(
    const uint32_t* states,
    size_t dim,
    int num_sites,
    const std::vector<int>& periods,
    const std::vector<std::vector<int>>& elem_perms,
    bool fold_neg_k) {
    using namespace symmetry_detail;
    std::vector<std::tuple<std::vector<int>, int, RowMatXcd>> out_list;
    if (periods.empty() || dim == 0) {
        RowMatXcd eye = RowMatXcd::Identity(static_cast<Eigen::Index>(dim), static_cast<Eigen::Index>(dim));
        out_list.emplace_back(std::vector<int>{}, 1, std::move(eye));
        return out_list;
    }

    const int d_lat = static_cast<int>(periods.size());
    if (static_cast<int>(elem_perms.size()) != d_lat) {
        throw std::invalid_argument("elem_perms size must equal periods size");
    }

    int n_g = 1;
    for (int L : periods) {
        if (L <= 0) throw std::invalid_argument("Translation periods must be positive");
        n_g *= L;
    }

    // Enumerate r_tuples in lexicographic Cartesian product order (matching Python itertools.product)
    std::vector<std::vector<int>> r_tuples(static_cast<size_t>(n_g), std::vector<int>(static_cast<size_t>(d_lat), 0));
    std::vector<int> strides(static_cast<size_t>(d_lat), 1);
    for (int ax = d_lat - 2; ax >= 0; --ax) {
        strides[static_cast<size_t>(ax)] = strides[static_cast<size_t>(ax + 1)] * periods[static_cast<size_t>(ax + 1)];
    }
    for (int g = 0; g < n_g; ++g) {
        int rem = g;
        for (int ax = 0; ax < d_lat; ++ax) {
            const int st = strides[static_cast<size_t>(ax)];
            r_tuples[static_cast<size_t>(g)][static_cast<size_t>(ax)] = rem / st;
            rem %= st;
        }
    }

    // Precompute elementary translation index maps on `states`
    std::vector<std::vector<int32_t>> elem_maps(static_cast<size_t>(d_lat));
    for (int ax = 0; ax < d_lat; ++ax) {
        std::vector<uint32_t> t_states =
            permute_bitstates_u32_cpp(states, dim, num_sites, elem_perms[static_cast<size_t>(ax)]);
        auto& em = elem_maps[static_cast<size_t>(ax)];
        em.resize(dim);
        for (size_t i = 0; i < dim; ++i) {
            const uint32_t* it = std::lower_bound(states, states + dim, t_states[i]);
            em[i] = static_cast<int32_t>(it - states);
        }
    }

    // Build full translation table `trans_table[g * dim + idx] = T^r(idx)`
    std::vector<int32_t> trans_table(static_cast<size_t>(n_g) * dim, 0);
    std::vector<int32_t> cur(dim);
    std::vector<int32_t> nxt(dim);
    for (int g = 0; g < n_g; ++g) {
        std::iota(cur.begin(), cur.end(), int32_t{0});
        for (int ax = 0; ax < d_lat; ++ax) {
            const int power = r_tuples[static_cast<size_t>(g)][static_cast<size_t>(ax)];
            const auto& em = elem_maps[static_cast<size_t>(ax)];
            for (int p = 0; p < power; ++p) {
                for (size_t i = 0; i < dim; ++i) {
                    nxt[i] = em[static_cast<size_t>(cur[i])];
                }
                std::swap(cur, nxt);
            }
        }
        std::copy(cur.begin(), cur.end(), trans_table.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(g) * dim));
    }

    // Find canonical minimum orbit representative for each basis index
    std::vector<int32_t> rep_of_state(dim);
    for (size_t i = 0; i < dim; ++i) {
        int32_t mn = trans_table[i];
        for (int g = 1; g < n_g; ++g) {
            const int32_t v = trans_table[static_cast<size_t>(g) * dim + i];
            if (v < mn) mn = v;
        }
        rep_of_state[i] = mn;
    }

    std::vector<int32_t> unique_reps = rep_of_state;
    std::sort(unique_reps.begin(), unique_reps.end());
    unique_reps.erase(std::unique(unique_reps.begin(), unique_reps.end()), unique_reps.end());
    const size_t n_orbits = unique_reps.size();

    // `rep_images[j * n_g + g]` = image of orbit `j`'s representative under group element `g`
    std::vector<int32_t> rep_images(n_orbits * static_cast<size_t>(n_g));
    std::vector<double> stab_sizes(n_orbits, 0.0);
    for (size_t j = 0; j < n_orbits; ++j) {
        const int32_t rep = unique_reps[j];
        int stab_cnt = 0;
        for (int g = 0; g < n_g; ++g) {
            const int32_t img = trans_table[static_cast<size_t>(g) * dim + static_cast<size_t>(rep)];
            rep_images[j * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = img;
            if (img == rep) ++stab_cnt;
        }
        stab_sizes[j] = static_cast<double>(stab_cnt);
    }

    std::vector<uint8_t> visited_m(static_cast<size_t>(n_g), 0);
    std::vector<cd_t> phases(static_cast<size_t>(n_g));
    std::vector<size_t> compat_js;
    compat_js.reserve(n_orbits);

    for (int m_id = 0; m_id < n_g; ++m_id) {
        if (visited_m[static_cast<size_t>(m_id)]) continue;
        const auto& m_tup = r_tuples[static_cast<size_t>(m_id)];
        int neg_id = 0;
        for (int ax = 0; ax < d_lat; ++ax) {
            const int L_ax = periods[static_cast<size_t>(ax)];
            const int nm_ax = (L_ax - (m_tup[static_cast<size_t>(ax)] % L_ax)) % L_ax;
            neg_id += nm_ax * strides[static_cast<size_t>(ax)];
        }
        int k_deg = 1;
        if (fold_neg_k && neg_id != m_id) {
            visited_m[static_cast<size_t>(m_id)] = 1;
            visited_m[static_cast<size_t>(neg_id)] = 1;
            k_deg = 2;
        } else {
            visited_m[static_cast<size_t>(m_id)] = 1;
            k_deg = 1;
        }

        for (int g = 0; g < n_g; ++g) {
            double frac = 0.0;
            for (int ax = 0; ax < d_lat; ++ax) {
                frac += static_cast<double>(m_tup[static_cast<size_t>(ax)] * r_tuples[static_cast<size_t>(g)][static_cast<size_t>(ax)]) /
                        static_cast<double>(periods[static_cast<size_t>(ax)]);
            }
            const double ang = -2.0 * kPi * frac;
            phases[static_cast<size_t>(g)] = cd_t(std::cos(ang), std::sin(ang));
        }

        compat_js.clear();
        for (size_t j = 0; j < n_orbits; ++j) {
            const int32_t rep = unique_reps[j];
            const int32_t* imgs_j = rep_images.data() + j * static_cast<size_t>(n_g);
            cd_t stab_sum(0.0, 0.0);
            for (int g = 0; g < n_g; ++g) {
                if (imgs_j[g] == rep) {
                    stab_sum += phases[static_cast<size_t>(g)];
                }
            }
            if (std::abs(stab_sum) > 0.5 * stab_sizes[j]) {
                compat_js.push_back(j);
            }
        }
        if (compat_js.empty()) continue;

        const Eigen::Index dim_k = static_cast<Eigen::Index>(compat_js.size());
        RowMatXcd v_k = RowMatXcd::Zero(static_cast<Eigen::Index>(dim), dim_k);
        for (Eigen::Index col = 0; col < dim_k; ++col) {
            const size_t j = compat_js[static_cast<size_t>(col)];
            const double inv_norm = 1.0 / std::sqrt(static_cast<double>(n_g) * stab_sizes[j]);
            const int32_t* imgs_j = rep_images.data() + j * static_cast<size_t>(n_g);
            for (int g = 0; g < n_g; ++g) {
                v_k(static_cast<Eigen::Index>(imgs_j[g]), col) += phases[static_cast<size_t>(g)] * inv_norm;
            }
        }
        out_list.emplace_back(m_tup, k_deg, std::move(v_k));
    }
    return out_list;
}

// 5. Fast inter-sector raising action `S_q^+ = sum_j w_j S_j^+` (`n_down = k -> n_down = k - 1`).
inline symmetry_detail::RowMatXcd apply_s_plus_between_sz_sectors_cpp(
    const uint32_t* states_src,
    size_t dim_src,
    const uint32_t* states_dst,
    size_t dim_dst,
    int num_sites,
    const Eigen::Ref<const symmetry_detail::RowMatXcd>& v_src,
    const std::complex<double>* site_weights_opt = nullptr) {
    using namespace symmetry_detail;
    const Eigen::Index r_cols = v_src.cols();
    RowMatXcd out = RowMatXcd::Zero(static_cast<Eigen::Index>(dim_dst), r_cols);
    if (dim_src == 0 || dim_dst == 0 || r_cols == 0 || num_sites <= 0) {
        return out;
    }

    std::array<cd_t, 32> w_by_shift{};
    for (int j = 0; j < num_sites; ++j) {
        const int sh = num_sites - 1 - j;
        w_by_shift[static_cast<size_t>(sh)] = (site_weights_opt != nullptr) ? site_weights_opt[j] : cd_t(1.0, 0.0);
    }

    for (size_t src_i = 0; src_i < dim_src; ++src_i) {
        const uint32_t s = states_src[src_i];
        uint32_t tmp = s;
        while (tmp != 0U) {
            const int sh = std::countr_zero(tmp);
            tmp &= (tmp - 1U);
            const cd_t w_sh = w_by_shift[static_cast<size_t>(sh)];
            if (std::abs(w_sh.real()) <= 1.0e-15 && std::abs(w_sh.imag()) <= 1.0e-15) continue;
            const uint32_t flipped = s ^ (uint32_t{1} << sh);
            const uint32_t* it = std::lower_bound(states_dst, states_dst + dim_dst, flipped);
            if (it != states_dst + dim_dst && *it == flipped) {
                const Eigen::Index dst_i = static_cast<Eigen::Index>(it - states_dst);
                out.row(dst_i).noalias() += w_sh * v_src.row(static_cast<Eigen::Index>(src_i));
            }
        }
    }
    return out;
}

// 6. Parallel dynamic-work-stealing Hermitian diagonalization across all irrep blocks.
inline std::vector<std::pair<Eigen::VectorXd, symmetry_detail::RowMatXcd>>
eigh_hermitian_blocks_parallel_cpp(const std::vector<symmetry_detail::RowMatXcd>& h_blocks) {
    using namespace symmetry_detail;
    const size_t n_b = h_blocks.size();
    std::vector<std::pair<Eigen::VectorXd, RowMatXcd>> out(n_b);
    if (n_b == 0) return out;

    // Sort block indices by descending `dim` so heavy blocks start immediately without stragglers
    std::vector<size_t> order(n_b);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return h_blocks[a].rows() > h_blocks[b].rows();
    });

    int64_t total_cost = 0;
    for (size_t i = 0; i < n_b; ++i) {
        const int64_t d = h_blocks[i].rows();
        total_cost += d * d * d;
    }

    auto solve_one = [&](size_t b_idx) {
        const Eigen::Index d = h_blocks[b_idx].rows();
        if (d == 0) {
            out[b_idx] = {Eigen::VectorXd(), RowMatXcd()};
            return;
        }
        if (d == 1) {
            Eigen::VectorXd w(1);
            w(0) = h_blocks[b_idx](0, 0).real();
            RowMatXcd v(1, 1);
            v(0, 0) = cd_t(1.0, 0.0);
            out[b_idx] = {std::move(w), std::move(v)};
            return;
        }
        Eigen::MatrixXcd h_col = h_blocks[b_idx];
        h_col = 0.5 * (h_col + h_col.adjoint()).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(h_col);
        out[b_idx] = {eig.eigenvalues(), RowMatXcd(eig.eigenvectors())};
    };

    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const size_t n_th = (n_b >= 2 && total_cost >= 4096) ? std::min<size_t>(n_b, std::min<size_t>(hw, 16)) : 1;

    if (n_th <= 1) {
        for (size_t idx : order) solve_one(idx);
        return out;
    }

    std::atomic<size_t> next_slot{0};
    std::vector<std::thread> workers;
    workers.reserve(n_th - 1);
    auto worker_fn = [&]() {
        while (true) {
            const size_t s = next_slot.fetch_add(1, std::memory_order_relaxed);
            if (s >= n_b) break;
            solve_one(order[s]);
        }
    };
    for (size_t w = 1; w < n_th; ++w) workers.emplace_back(worker_fn);
    worker_fn();
    for (auto& th : workers) th.join();
    return out;
}

// 7. Full-space bitwise action `S_q^{axis} = (1/2) sum_j phases_j[j] sigma_j^{axis}` on `(2^N x r_cols)`.
inline symmetry_detail::RowMatXcd apply_sq_axis_full_cpp(
    int num_sites,
    int axis,
    const std::complex<double>* phases_j,
    const Eigen::Ref<const symmetry_detail::RowMatXcd>& vecs) {
    using namespace symmetry_detail;
    const Eigen::Index full_dim = Eigen::Index{1} << num_sites;
    const Eigen::Index r_cols = vecs.cols();
    RowMatXcd out = RowMatXcd::Zero(full_dim, r_cols);
    if (r_cols == 0 || num_sites <= 0) return out;

    for (int j = 0; j < num_sites; ++j) {
        const cd_t ph = 0.5 * phases_j[j];
        if (std::abs(ph.real()) <= 1.0e-15 && std::abs(ph.imag()) <= 1.0e-15) continue;
        const Eigen::Index bit = Eigen::Index{1} << (num_sites - 1 - j);
        if (axis == 2) {
            for (Eigen::Index s = 0; s < full_dim; ++s) {
                const cd_t sgn = ((s & bit) != 0) ? -ph : ph;
                out.row(s).noalias() += sgn * vecs.row(s);
            }
        } else if (axis == 0) {
            for (Eigen::Index s = 0; s < full_dim; ++s) {
                out.row(s).noalias() += ph * vecs.row(s ^ bit);
            }
        } else {
            const cd_t iph(0.0, 1.0);
            const cd_t pos_y = iph * ph;
            const cd_t neg_y = -pos_y;
            for (Eigen::Index s = 0; s < full_dim; ++s) {
                const cd_t sgn_y = ((s & bit) != 0) ? pos_y : neg_y;
                out.row(s).noalias() += sgn_y * vecs.row(s ^ bit);
            }
        }
    }
    return out;
}

struct SymmetryDynamicalGtOutCpp {
    // Flattened `(n_t * 9 * n_q, n_steps + 1)` row-major complex greater correlator `C_{ab}(q, t; T)`
    symmetry_detail::RowMatXcd gw_ten_flat;
    int64_t evaluated_block_pairs = 0;
};

// 8. Selection-rule finite-temperature real-time greater correlator `C_{ab}(q, t; T)` engine
//    covering Mode 0 (`SU(2)` Wigner-Eckart), Mode 1 (`U(1)` aligned), and Mode 2 (general `Z_2 x k`).
inline SymmetryDynamicalGtOutCpp compute_symmetry_dynamical_gt_cpp(
    int mode_id,
    int num_sites,
    int n_t,
    int n_q,
    int n_steps,
    double dt_meV_inv,
    int n_k_sectors,
    const std::vector<std::vector<uint32_t>>& ambient_states,
    const std::vector<int>& nd_to_amb,
    const std::vector<Eigen::VectorXd>& block_evals,
    const std::vector<symmetry_detail::RowMatXcd>& block_veig,
    const std::vector<symmetry_detail::RowMatXd>& block_p_by_temp,  // per block: (n_t, dim_b)
    const std::vector<int>& block_amb_id,
    const std::vector<int>& block_two_s,
    const std::vector<int>& block_nd,
    const std::vector<int>& block_k_id,
    const Eigen::Ref<const Eigen::MatrixXi>& km_partner,  // (n_q, n_k_sectors): >= 0 exact k_m, -1 all k_m
    const Eigen::Ref<const symmetry_detail::RowMatXcd>& ph_pos_mat,  // (n_q, num_sites), already / sqrt(N)
    const Eigen::Ref<const Eigen::Matrix3d>& g_al) {
    using namespace symmetry_detail;

    const int n_blocks = static_cast<int>(block_evals.size());
    const int n_times = n_steps + 1;
    SymmetryDynamicalGtOutCpp res;
    res.gw_ten_flat = RowMatXcd::Zero(static_cast<Eigen::Index>(n_t * 9 * n_q), n_times);
    if (n_blocks == 0 || n_t == 0 || n_q == 0) {
        return res;
    }

    // Helper: accumulate scalar channel `C(ti, step) += sum_{n, m} scale * p(ti, n) * mod2(n, m) * exp(i * step * dt * (E_n - E_m))`
    auto accumulate_scalar_osc = [&](double we_scale,
                                     const Eigen::VectorXd& e_n,
                                     const Eigen::VectorXd& e_m,
                                     const RowMatXd& p_n_by_t,
                                     const RowMatXd& mod2_nm,
                                     RowMatXcd& dst_t) {
        const Eigen::Index dn = e_n.size();
        const Eigen::Index dm = e_m.size();
        std::vector<double> dc_t(static_cast<size_t>(n_t), 0.0);
        bool has_dc = false;
        std::vector<double> w_t(static_cast<size_t>(n_t));

        for (Eigen::Index n = 0; n < dn; ++n) {
            const double en = e_n(n);
            for (Eigen::Index m = 0; m < dm; ++m) {
                const double m2 = mod2_nm(n, m);
                if (m2 <= 1.0e-18) continue;
                const double wm = we_scale * m2;
                double max_w = 0.0;
                for (int ti = 0; ti < n_t; ++ti) {
                    const double val = p_n_by_t(ti, n) * wm;
                    w_t[static_cast<size_t>(ti)] = val;
                    if (val > max_w) max_w = val;
                }
                if (max_w <= 1.0e-22) continue;

                const double de = en - e_m(m);
                if (std::abs(de) <= 1.0e-15) {
                    for (int ti = 0; ti < n_t; ++ti) dc_t[static_cast<size_t>(ti)] += w_t[static_cast<size_t>(ti)];
                    has_dc = true;
                    continue;
                }

                const double dphi = dt_meV_inv * de;
                const cd_t step_rot(std::cos(dphi), std::sin(dphi));
                cd_t z(1.0, 0.0);
                for (int step = 0; step < n_times; ++step) {
                    if (step > 0) {
                        if ((step & 63) == 0) {
                            const double ang = static_cast<double>(step) * dphi;
                            z = cd_t(std::cos(ang), std::sin(ang));
                        } else {
                            z *= step_rot;
                        }
                    }
                    for (int ti = 0; ti < n_t; ++ti) {
                        dst_t(ti, step) += w_t[static_cast<size_t>(ti)] * z;
                    }
                }
            }
        }
        if (has_dc) {
            for (int ti = 0; ti < n_t; ++ti) {
                const cd_t dc_val(dc_t[static_cast<size_t>(ti)], 0.0);
                dst_t.row(ti).array() += dc_val;
            }
        }
    };

    // Precompute S_j^z diagonal signs (+0.5 / -0.5) per ambient sector for Mode 0 and Mode 1
    std::vector<RowMatXd> sz_diag_by_amb;
    if (mode_id == 0 || mode_id == 1) {
        sz_diag_by_amb.resize(ambient_states.size());
        for (size_t a = 0; a < ambient_states.size(); ++a) {
            const auto& st = ambient_states[a];
            RowMatXd sz_m(num_sites, static_cast<Eigen::Index>(st.size()));
            for (int j = 0; j < num_sites; ++j) {
                const uint32_t mask = uint32_t{1} << (num_sites - 1 - j);
                double* row_p = sz_m.row(j).data();
                for (size_t idx = 0; idx < st.size(); ++idx) {
                    row_p[idx] = ((st[idx] & mask) == 0U) ? 0.5 : -0.5;
                }
            }
            sz_diag_by_amb[a] = std::move(sz_m);
        }
    }

    // Mode 2: expand block eigenbases into full 2^N space once
    std::vector<RowMatXcd> v_full_list;
    if (mode_id == 2) {
        const Eigen::Index full_dim = Eigen::Index{1} << num_sites;
        v_full_list.resize(static_cast<size_t>(n_blocks));
        for (int b = 0; b < n_blocks; ++b) {
            const auto& st_b = ambient_states[static_cast<size_t>(block_amb_id[static_cast<size_t>(b)])];
            const auto& vb = block_veig[static_cast<size_t>(b)];
            RowMatXcd vf = RowMatXcd::Zero(full_dim, vb.cols());
            for (size_t i = 0; i < st_b.size(); ++i) {
                vf.row(static_cast<Eigen::Index>(st_b[i])) = vb.row(static_cast<Eigen::Index>(i));
            }
            v_full_list[static_cast<size_t>(b)] = std::move(vf);
        }
    }

    // Index lookup tables by `(two_s, k_id)`, `(nd, k_id)`, or `k_id`
    int max_two_s = 0;
    for (int ts : block_two_s) max_two_s = std::max(max_two_s, ts);
    std::vector<int> unique_two_s;
    std::vector<uint8_t> has_two_s(static_cast<size_t>(max_two_s + 3), 0);
    std::vector<std::vector<int>> by_sk;
    if (mode_id == 0) {
        by_sk.resize(static_cast<size_t>((max_two_s + 1) * n_k_sectors));
        for (int b = 0; b < n_blocks; ++b) {
            const int ts = block_two_s[static_cast<size_t>(b)];
            const int kid = block_k_id[static_cast<size_t>(b)];
            if (!has_two_s[static_cast<size_t>(ts)]) {
                has_two_s[static_cast<size_t>(ts)] = 1;
                unique_two_s.push_back(ts);
            }
            by_sk[static_cast<size_t>(ts * n_k_sectors + kid)].push_back(b);
        }
        std::sort(unique_two_s.begin(), unique_two_s.end());
    }

    std::vector<int> unique_nds;
    std::vector<std::vector<int>> by_ndk;
    if (mode_id == 1) {
        by_ndk.resize(static_cast<size_t>((num_sites + 1) * n_k_sectors));
        std::vector<uint8_t> seen_nd(static_cast<size_t>(num_sites + 1), 0);
        for (int b = 0; b < n_blocks; ++b) {
            const int nd = block_nd[static_cast<size_t>(b)];
            const int kid = block_k_id[static_cast<size_t>(b)];
            if (!seen_nd[static_cast<size_t>(nd)]) {
                seen_nd[static_cast<size_t>(nd)] = 1;
                unique_nds.push_back(nd);
            }
            by_ndk[static_cast<size_t>(nd * n_k_sectors + kid)].push_back(b);
        }
        std::sort(unique_nds.begin(), unique_nds.end());
    }

    std::vector<std::vector<int>> by_k;
    if (mode_id == 2) {
        by_k.resize(static_cast<size_t>(n_k_sectors));
        for (int b = 0; b < n_blocks; ++b) {
            by_k[static_cast<size_t>(block_k_id[static_cast<size_t>(b)])].push_back(b);
        }
    }

    const Eigen::Matrix3d ggt = g_al * g_al.transpose();
    std::vector<int64_t> eval_pairs_per_q(static_cast<size_t>(n_q), 0);

    auto write_gw_slot = [&](int ti, int a, int b_ax, int iq, const Eigen::Ref<const Eigen::RowVectorXcd>& row_t) {
        const Eigen::Index flat_r = static_cast<Eigen::Index>(((ti * 9) + (3 * a + b_ax)) * n_q + iq);
        res.gw_ten_flat.row(flat_r) = row_t;
    };

    auto solve_one_q = [&](int iq) {
        const Eigen::RowVectorXcd ph_pos = ph_pos_mat.row(iq);
        const Eigen::RowVectorXcd ph_neg = ph_pos.conjugate();
        int64_t local_pairs = 0;

        auto fill_km_cands = [&](int k_n, std::vector<int>& cands) {
            cands.clear();
            const int kp = km_partner(iq, k_n);
            if (kp >= 0 && kp < n_k_sectors) {
                cands.push_back(kp);
            } else if (kp == -1) {
                cands.resize(static_cast<size_t>(n_k_sectors));
                std::iota(cands.begin(), cands.end(), 0);
            }
        };
        std::vector<int> k_m_cands;

        if (mode_id == 0) {
            // ---- Mode 0: Wigner-Eckart SU(2) Highest-Weight Path ----
            RowMatXcd czz_t = RowMatXcd::Zero(n_t, n_times);

            for (int two_s : unique_two_s) {
                const double s_val = 0.5 * static_cast<double>(two_s);
                const int nd_s = (num_sites - two_s) / 2;
                const int amb_s = (nd_s >= 0 && nd_s <= num_sites) ? nd_to_amb[static_cast<size_t>(nd_s)] : -1;
                if (amb_s < 0) continue;

                Eigen::VectorXcd oq_diag;
                if (two_s > 0) {
                    oq_diag = (ph_pos * sz_diag_by_amb[static_cast<size_t>(amb_s)]).transpose();
                }

                for (int k_n = 0; k_n < n_k_sectors; ++k_n) {
                    const auto& n_blocks_sk = by_sk[static_cast<size_t>(two_s * n_k_sectors + k_n)];
                    if (n_blocks_sk.empty()) continue;
                    fill_km_cands(k_n, k_m_cands);

                    // (1) Delta S = 0 (two_s > 0)
                    if (two_s > 0) {
                        const double we_0 =
                            (static_cast<double>(two_s + 1) * (s_val + 1.0)) / (3.0 * s_val);
                        for (int b_n : n_blocks_sk) {
                            const auto& vn = block_veig[static_cast<size_t>(b_n)];
                            for (int k_m : k_m_cands) {
                                for (int b_m : by_sk[static_cast<size_t>(two_s * n_k_sectors + k_m)]) {
                                    const auto& vm = block_veig[static_cast<size_t>(b_m)];
                                    const RowMatXcd oq_vm = oq_diag.asDiagonal() * vm;
                                    const RowMatXcd mat = vn.adjoint() * oq_vm;
                                    const RowMatXd mod2 = mat.cwiseAbs2();
                                    if (mod2.maxCoeff() <= 1.0e-15) continue;
                                    ++local_pairs;
                                    accumulate_scalar_osc(
                                        we_0,
                                        block_evals[static_cast<size_t>(b_n)],
                                        block_evals[static_cast<size_t>(b_m)],
                                        block_p_by_temp[static_cast<size_t>(b_n)],
                                        mod2,
                                        czz_t
                                    );
                                }
                            }
                        }
                    }

                    // (2) Delta S = -1 (m has two_s - 2 -> n has two_s)
                    if (two_s >= 2 && has_two_s[static_cast<size_t>(two_s - 2)]) {
                        const int amb_m = (nd_s + 1 <= num_sites) ? nd_to_amb[static_cast<size_t>(nd_s + 1)] : -1;
                        if (amb_m >= 0) {
                            const double we_minus = static_cast<double>(two_s + 1) / 6.0;
                            const auto& st_m = ambient_states[static_cast<size_t>(amb_m)];
                            const auto& st_n = ambient_states[static_cast<size_t>(amb_s)];
                            for (int k_m : k_m_cands) {
                                for (int b_m : by_sk[static_cast<size_t>((two_s - 2) * n_k_sectors + k_m)]) {
                                    const RowMatXcd sp_vm = apply_s_plus_between_sz_sectors_cpp(
                                        st_m.data(),
                                        st_m.size(),
                                        st_n.data(),
                                        st_n.size(),
                                        num_sites,
                                        block_veig[static_cast<size_t>(b_m)],
                                        ph_pos.data()
                                    );
                                    for (int b_n : n_blocks_sk) {
                                        const RowMatXcd mat = block_veig[static_cast<size_t>(b_n)].adjoint() * sp_vm;
                                        const RowMatXd mod2 = mat.cwiseAbs2();
                                        if (mod2.maxCoeff() <= 1.0e-15) continue;
                                        ++local_pairs;
                                        accumulate_scalar_osc(
                                            we_minus,
                                            block_evals[static_cast<size_t>(b_n)],
                                            block_evals[static_cast<size_t>(b_m)],
                                            block_p_by_temp[static_cast<size_t>(b_n)],
                                            mod2,
                                            czz_t
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // (3) Delta S = +1 (n has two_s -> m has two_s + 2)
                    if (two_s + 2 <= max_two_s && has_two_s[static_cast<size_t>(two_s + 2)]) {
                        const int amb_m = (nd_s - 1 >= 0) ? nd_to_amb[static_cast<size_t>(nd_s - 1)] : -1;
                        if (amb_m >= 0) {
                            const double we_plus = static_cast<double>(two_s + 3) / 6.0;
                            const auto& st_n = ambient_states[static_cast<size_t>(amb_s)];
                            const auto& st_m = ambient_states[static_cast<size_t>(amb_m)];
                            for (int b_n : n_blocks_sk) {
                                const RowMatXcd sp_vn = apply_s_plus_between_sz_sectors_cpp(
                                    st_n.data(),
                                    st_n.size(),
                                    st_m.data(),
                                    st_m.size(),
                                    num_sites,
                                    block_veig[static_cast<size_t>(b_n)],
                                    ph_neg.data()
                                );
                                for (int k_m : k_m_cands) {
                                    for (int b_m : by_sk[static_cast<size_t>((two_s + 2) * n_k_sectors + k_m)]) {
                                        const RowMatXcd mat_mn = block_veig[static_cast<size_t>(b_m)].adjoint() * sp_vn;
                                        const RowMatXd mod2_nm = mat_mn.cwiseAbs2().transpose();
                                        if (mod2_nm.maxCoeff() <= 1.0e-15) continue;
                                        ++local_pairs;
                                        accumulate_scalar_osc(
                                            we_plus,
                                            block_evals[static_cast<size_t>(b_n)],
                                            block_evals[static_cast<size_t>(b_m)],
                                            block_p_by_temp[static_cast<size_t>(b_n)],
                                            mod2_nm,
                                            czz_t
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int ti = 0; ti < n_t; ++ti) {
                for (int a = 0; a < 3; ++a) {
                    for (int b_ax = 0; b_ax < 3; ++b_ax) {
                        write_gw_slot(ti, a, b_ax, iq, ggt(a, b_ax) * czz_t.row(ti));
                    }
                }
            }
        } else if (mode_id == 1) {
            // ---- Mode 1: Aligned U(1)_{n_hat} Selection-Rule Path ----
            std::vector<Eigen::VectorXcd> oq_by_nd(static_cast<size_t>(num_sites + 1));
            for (int nd : unique_nds) {
                const int amb_id = nd_to_amb[static_cast<size_t>(nd)];
                if (amb_id >= 0) {
                    oq_by_nd[static_cast<size_t>(nd)] =
                        (ph_pos * sz_diag_by_amb[static_cast<size_t>(amb_id)]).transpose();
                }
            }

            // Connected thermal expectation <S_q^{z'}>_T
            std::vector<cd_t> mean_sq_z(static_cast<size_t>(n_t), cd_t(0.0, 0.0));
            for (int b = 0; b < n_blocks; ++b) {
                const int nd_b = block_nd[static_cast<size_t>(b)];
                const auto& oq_d = oq_by_nd[static_cast<size_t>(nd_b)];
                const auto& vb = block_veig[static_cast<size_t>(b)];
                const auto& pb = block_p_by_temp[static_cast<size_t>(b)];
                for (Eigen::Index col = 0; col < vb.cols(); ++col) {
                    cd_t d_val(0.0, 0.0);
                    for (Eigen::Index r = 0; r < vb.rows(); ++r) {
                        d_val += std::norm(vb(r, col)) * oq_d(r);
                    }
                    for (int ti = 0; ti < n_t; ++ti) {
                        mean_sq_z[static_cast<size_t>(ti)] += pb(ti, col) * d_val;
                    }
                }
            }

            RowMatXcd czz_t = RowMatXcd::Zero(n_t, n_times);
            RowMatXcd g_plus_t = RowMatXcd::Zero(n_t, n_times);
            RowMatXcd g_minus_t = RowMatXcd::Zero(n_t, n_times);

            for (int nd : unique_nds) {
                const int amb_nd = nd_to_amb[static_cast<size_t>(nd)];
                if (amb_nd < 0) continue;
                const auto& oq_d = oq_by_nd[static_cast<size_t>(nd)];

                for (int k_n = 0; k_n < n_k_sectors; ++k_n) {
                    const auto& n_blocks_ndk = by_ndk[static_cast<size_t>(nd * n_k_sectors + k_n)];
                    if (n_blocks_ndk.empty()) continue;
                    fill_km_cands(k_n, k_m_cands);

                    // 1) Longitudinal Delta(n_down) = 0
                    for (int b_n : n_blocks_ndk) {
                        const auto& vn = block_veig[static_cast<size_t>(b_n)];
                        const auto& en = block_evals[static_cast<size_t>(b_n)];
                        const auto& pn = block_p_by_temp[static_cast<size_t>(b_n)];
                        for (int k_m : k_m_cands) {
                            for (int b_m : by_ndk[static_cast<size_t>(nd * n_k_sectors + k_m)]) {
                                const auto& vm = block_veig[static_cast<size_t>(b_m)];
                                const RowMatXcd oq_vm = oq_d.asDiagonal() * vm;
                                const RowMatXcd mat = vn.adjoint() * oq_vm;
                                if (b_n != b_m && mat.cwiseAbs().maxCoeff() <= 1.0e-14) continue;
                                ++local_pairs;
                                if (b_n != b_m) {
                                    const RowMatXd mod2 = mat.cwiseAbs2();
                                    accumulate_scalar_osc(
                                        1.0, en, block_evals[static_cast<size_t>(b_m)], pn, mod2, czz_t
                                    );
                                } else {
                                    // Subtract temperature-dependent <S_q^{z'}>_T along diagonal `n == m`
                                    const Eigen::Index d_blk = mat.rows();
                                    const RowMatXd off_mod2 = mat.cwiseAbs2();
                                    // Off-diagonal `n != m` terms are T-independent in `mod2`; diagonal `n == m` adds DC!
                                    RowMatXd mod2_off = off_mod2;
                                    for (Eigen::Index d_i = 0; d_i < d_blk; ++d_i) mod2_off(d_i, d_i) = 0.0;
                                    accumulate_scalar_osc(1.0, en, en, pn, mod2_off, czz_t);
                                    for (int ti = 0; ti < n_t; ++ti) {
                                        double dc_diag = 0.0;
                                        for (Eigen::Index d_i = 0; d_i < d_blk; ++d_i) {
                                            dc_diag += pn(ti, d_i) *
                                                       std::norm(mat(d_i, d_i) - mean_sq_z[static_cast<size_t>(ti)]);
                                        }
                                        czz_t.row(ti).array() += cd_t(dc_diag, 0.0);
                                    }
                                }
                            }
                        }
                    }

                    // 2) G_+(q, t): <n, nd | S_q^+ | m, nd + 1>
                    if (nd + 1 <= num_sites && nd_to_amb[static_cast<size_t>(nd + 1)] >= 0) {
                        const int amb_m = nd_to_amb[static_cast<size_t>(nd + 1)];
                        const auto& st_m = ambient_states[static_cast<size_t>(amb_m)];
                        const auto& st_n = ambient_states[static_cast<size_t>(amb_nd)];
                        for (int k_m : k_m_cands) {
                            for (int b_m : by_ndk[static_cast<size_t>((nd + 1) * n_k_sectors + k_m)]) {
                                const RowMatXcd sp_vm = apply_s_plus_between_sz_sectors_cpp(
                                    st_m.data(),
                                    st_m.size(),
                                    st_n.data(),
                                    st_n.size(),
                                    num_sites,
                                    block_veig[static_cast<size_t>(b_m)],
                                    ph_pos.data()
                                );
                                for (int b_n : n_blocks_ndk) {
                                    const RowMatXcd mat = block_veig[static_cast<size_t>(b_n)].adjoint() * sp_vm;
                                    const RowMatXd mod2 = mat.cwiseAbs2();
                                    if (mod2.maxCoeff() <= 1.0e-15) continue;
                                    ++local_pairs;
                                    accumulate_scalar_osc(
                                        1.0,
                                        block_evals[static_cast<size_t>(b_n)],
                                        block_evals[static_cast<size_t>(b_m)],
                                        block_p_by_temp[static_cast<size_t>(b_n)],
                                        mod2,
                                        g_plus_t
                                    );
                                }
                            }
                        }
                    }

                    // 3) G_-(q, t): <n, nd | S_q^- | m, nd - 1> == (<m, nd - 1 | S_{-q}^+ | n, nd>)^*
                    if (nd - 1 >= 0 && nd_to_amb[static_cast<size_t>(nd - 1)] >= 0) {
                        const int amb_m = nd_to_amb[static_cast<size_t>(nd - 1)];
                        const auto& st_n = ambient_states[static_cast<size_t>(amb_nd)];
                        const auto& st_m = ambient_states[static_cast<size_t>(amb_m)];
                        for (int b_n : n_blocks_ndk) {
                            const RowMatXcd sp_vn = apply_s_plus_between_sz_sectors_cpp(
                                st_n.data(),
                                st_n.size(),
                                st_m.data(),
                                st_m.size(),
                                num_sites,
                                block_veig[static_cast<size_t>(b_n)],
                                ph_neg.data()
                            );
                            for (int k_m : k_m_cands) {
                                for (int b_m : by_ndk[static_cast<size_t>((nd - 1) * n_k_sectors + k_m)]) {
                                    const RowMatXcd mat_mn = block_veig[static_cast<size_t>(b_m)].adjoint() * sp_vn;
                                    const RowMatXd mod2_nm = mat_mn.cwiseAbs2().transpose();
                                    if (mod2_nm.maxCoeff() <= 1.0e-15) continue;
                                    ++local_pairs;
                                    accumulate_scalar_osc(
                                        1.0,
                                        block_evals[static_cast<size_t>(b_n)],
                                        block_evals[static_cast<size_t>(b_m)],
                                        block_p_by_temp[static_cast<size_t>(b_n)],
                                        mod2_nm,
                                        g_minus_t
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Assemble aligned 3x3 spin correlator C^{(S')}(q, t; T) and rotate by g_al
            for (int ti = 0; ti < n_t; ++ti) {
                const Eigen::RowVectorXcd c_xx = 0.25 * (g_plus_t.row(ti) + g_minus_t.row(ti));
                const Eigen::RowVectorXcd c_xy = cd_t(0.0, 0.25) * (g_plus_t.row(ti) - g_minus_t.row(ti));
                const Eigen::RowVectorXcd c_zz = czz_t.row(ti);

                // Rotate C_phys = g_al * C_sp * g_al^T at each time step via 3x3 linear combination
                std::array<Eigen::RowVectorXcd, 9> c_sp_rows;
                c_sp_rows[0] = c_xx;
                c_sp_rows[1] = c_xy;
                c_sp_rows[2] = Eigen::RowVectorXcd::Zero(n_times);
                c_sp_rows[3] = -c_xy;
                c_sp_rows[4] = c_xx;
                c_sp_rows[5] = Eigen::RowVectorXcd::Zero(n_times);
                c_sp_rows[6] = Eigen::RowVectorXcd::Zero(n_times);
                c_sp_rows[7] = Eigen::RowVectorXcd::Zero(n_times);
                c_sp_rows[8] = c_zz;

                for (int a = 0; a < 3; ++a) {
                    for (int b_ax = 0; b_ax < 3; ++b_ax) {
                        Eigen::RowVectorXcd out_row = Eigen::RowVectorXcd::Zero(n_times);
                        for (int i_sp = 0; i_sp < 3; ++i_sp) {
                            const double gai = g_al(a, i_sp);
                            if (std::abs(gai) <= 1.0e-16) continue;
                            for (int j_sp = 0; j_sp < 3; ++j_sp) {
                                const double coeff = gai * g_al(b_ax, j_sp);
                                if (std::abs(coeff) <= 1.0e-16) continue;
                                const int idx9 = 3 * i_sp + j_sp;
                                if (idx9 == 2 || idx9 == 5 || idx9 == 6 || idx9 == 7) continue;
                                out_row.noalias() += coeff * c_sp_rows[static_cast<size_t>(idx9)];
                            }
                        }
                        write_gw_slot(ti, a, b_ax, iq, out_row);
                    }
                }
            }
        } else {
            // ---- Mode 2: General Anisotropic / SOC Spin-1/2 Path ----
            RowMatXcd means_a = RowMatXcd::Zero(3, n_t);
            for (int ax = 0; ax < 3; ++ax) {
                for (int b = 0; b < n_blocks; ++b) {
                    const auto& vf = v_full_list[static_cast<size_t>(b)];
                    const RowMatXcd op_vf = apply_sq_axis_full_cpp(num_sites, ax, ph_pos.data(), vf);
                    const auto& pb = block_p_by_temp[static_cast<size_t>(b)];
                    for (Eigen::Index col = 0; col < vf.cols(); ++col) {
                        const cd_t d_val = vf.col(col).dot(op_vf.col(col));  // conj(vf) . op_vf
                        for (int ti = 0; ti < n_t; ++ti) {
                            means_a(ax, ti) += pb(ti, col) * d_val;
                        }
                    }
                }
            }

            RowMatXcd c_sp = RowMatXcd::Zero(n_t * 9, n_times);

            for (int k_n = 0; k_n < n_k_sectors; ++k_n) {
                const auto& n_blocks_k = by_k[static_cast<size_t>(k_n)];
                if (n_blocks_k.empty()) continue;
                fill_km_cands(k_n, k_m_cands);

                for (int k_m : k_m_cands) {
                    for (int b_m : by_k[static_cast<size_t>(k_m)]) {
                        std::array<RowMatXcd, 3> op_vm_3;
                        for (int ax = 0; ax < 3; ++ax) {
                            op_vm_3[static_cast<size_t>(ax)] = apply_sq_axis_full_cpp(
                                num_sites, ax, ph_pos.data(), v_full_list[static_cast<size_t>(b_m)]
                            );
                        }
                        const auto& em = block_evals[static_cast<size_t>(b_m)];

                        for (int b_n : n_blocks_k) {
                            const auto& vfn = v_full_list[static_cast<size_t>(b_n)];
                            std::array<RowMatXcd, 3> mats_3;
                            double max_abs = 0.0;
                            for (int ax = 0; ax < 3; ++ax) {
                                mats_3[static_cast<size_t>(ax)] = vfn.adjoint() * op_vm_3[static_cast<size_t>(ax)];
                                max_abs = std::max(max_abs, mats_3[static_cast<size_t>(ax)].cwiseAbs().maxCoeff());
                            }
                            if (b_n != b_m && max_abs <= 1.0e-14) continue;
                            ++local_pairs;

                            const auto& en = block_evals[static_cast<size_t>(b_n)];
                            const auto& pn = block_p_by_temp[static_cast<size_t>(b_n)];
                            const Eigen::Index dn = en.size();
                            const Eigen::Index dm = em.size();

                            std::vector<cd_t> dc_9t(static_cast<size_t>(n_t * 9), cd_t(0.0, 0.0));
                            bool has_dc = false;

                            for (Eigen::Index n = 0; n < dn; ++n) {
                                for (Eigen::Index m = 0; m < dm; ++m) {
                                    const double de = en(n) - em(m);
                                    if (b_n == b_m && n == m) {
                                        for (int ti = 0; ti < n_t; ++ti) {
                                            const double p_tn = pn(ti, n);
                                            if (p_tn <= 1.0e-22) continue;
                                            std::array<cd_t, 3> mc;
                                            for (int ax = 0; ax < 3; ++ax) {
                                                mc[static_cast<size_t>(ax)] =
                                                    mats_3[static_cast<size_t>(ax)](n, n) - means_a(ax, ti);
                                            }
                                            for (int a = 0; a < 3; ++a) {
                                                for (int b_ax = 0; b_ax < 3; ++b_ax) {
                                                    dc_9t[static_cast<size_t>(ti * 9 + 3 * a + b_ax)] +=
                                                        p_tn * mc[static_cast<size_t>(a)] *
                                                        std::conj(mc[static_cast<size_t>(b_ax)]);
                                                }
                                            }
                                            has_dc = true;
                                        }
                                        continue;
                                    }

                                    std::array<cd_t, 3> mc{
                                        mats_3[0](n, m), mats_3[1](n, m), mats_3[2](n, m)
                                    };
                                    std::array<cd_t, 9> cross_nm;
                                    double max_c = 0.0;
                                    for (int a = 0; a < 3; ++a) {
                                        for (int b_ax = 0; b_ax < 3; ++b_ax) {
                                            const cd_t cv =
                                                mc[static_cast<size_t>(a)] * std::conj(mc[static_cast<size_t>(b_ax)]);
                                            cross_nm[static_cast<size_t>(3 * a + b_ax)] = cv;
                                            max_c = std::max(max_c, std::abs(cv.real()) + std::abs(cv.imag()));
                                        }
                                    }
                                    if (max_c <= 1.0e-18) continue;

                                    if (std::abs(de) <= 1.0e-15) {
                                        for (int ti = 0; ti < n_t; ++ti) {
                                            const double p_tn = pn(ti, n);
                                            for (int ab = 0; ab < 9; ++ab) {
                                                dc_9t[static_cast<size_t>(ti * 9 + ab)] +=
                                                    p_tn * cross_nm[static_cast<size_t>(ab)];
                                            }
                                        }
                                        has_dc = true;
                                        continue;
                                    }

                                    const double dphi = dt_meV_inv * de;
                                    const cd_t step_rot(std::cos(dphi), std::sin(dphi));
                                    cd_t z(1.0, 0.0);
                                    for (int step = 0; step < n_times; ++step) {
                                        if (step > 0) {
                                            if ((step & 63) == 0) {
                                                const double ang = static_cast<double>(step) * dphi;
                                                z = cd_t(std::cos(ang), std::sin(ang));
                                            } else {
                                                z *= step_rot;
                                            }
                                        }
                                        for (int ti = 0; ti < n_t; ++ti) {
                                            const double p_tn = pn(ti, n);
                                            for (int ab = 0; ab < 9; ++ab) {
                                                c_sp(ti * 9 + ab, step) +=
                                                    (p_tn * cross_nm[static_cast<size_t>(ab)]) * z;
                                            }
                                        }
                                    }
                                }
                            }
                            if (has_dc) {
                                for (int ti = 0; ti < n_t; ++ti) {
                                    for (int ab = 0; ab < 9; ++ab) {
                                        const cd_t dv = dc_9t[static_cast<size_t>(ti * 9 + ab)];
                                        if (std::abs(dv.real()) > 0.0 || std::abs(dv.imag()) > 0.0) {
                                            c_sp.row(ti * 9 + ab).array() += dv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Rotate C_phys = g_al * C_sp * g_al^T
            for (int ti = 0; ti < n_t; ++ti) {
                for (int a = 0; a < 3; ++a) {
                    for (int b_ax = 0; b_ax < 3; ++b_ax) {
                        Eigen::RowVectorXcd out_row = Eigen::RowVectorXcd::Zero(n_times);
                        for (int i_sp = 0; i_sp < 3; ++i_sp) {
                            const double gai = g_al(a, i_sp);
                            if (std::abs(gai) <= 1.0e-16) continue;
                            for (int j_sp = 0; j_sp < 3; ++j_sp) {
                                const double coeff = gai * g_al(b_ax, j_sp);
                                if (std::abs(coeff) <= 1.0e-16) continue;
                                out_row.noalias() += coeff * c_sp.row(ti * 9 + 3 * i_sp + j_sp);
                            }
                        }
                        write_gw_slot(ti, a, b_ax, iq, out_row);
                    }
                }
            }
        }

        eval_pairs_per_q[static_cast<size_t>(iq)] = local_pairs;
    };

    if (n_q >= 2) {
        parallel_for_std_threads(static_cast<size_t>(n_q), [&](size_t iq) {
            solve_one_q(static_cast<int>(iq));
        });
    } else {
        for (int iq = 0; iq < n_q; ++iq) {
            solve_one_q(iq);
        }
    }

    int64_t tot_pairs = 0;
    for (int64_t c : eval_pairs_per_q) tot_pairs += c;
    res.evaluated_block_pairs = tot_pairs;
    return res;
}

}  // namespace equipoise
