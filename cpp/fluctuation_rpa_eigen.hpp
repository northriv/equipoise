// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// fluctuation_rpa_eigen.hpp — Multi-core C++20 + Eigen + kamepoolalloc engine for:
//   1. Symmetry-reduced static bare Lindhard susceptibility `X0(q)` and paramagnetic NMR
//      low-frequency spectral slope `Y0(q) = lim_{w -> 0} Im X0(q, w) / w` (with fused `2*eta`
//      broadening audit) on 2D multi-orbital Wannier tight-binding meshes (`compute_particle_hole_mesh_cpp`).
//   2. Matsubara-frequency bare particle-hole susceptibility `X0(q, i Omega_m)` via both exact
//      reference band summation (`method = "direct"`) and multi-core 2D-FFT imaginary-time
//      convolution with exact non-periodic endpoint jump weights (`method = "fft"`) or on caller-supplied
//      graded-panel Filon nodes and weights (`method = "filon"`, weights from `equipoise.fluctuation_filon`), sharing
//      `flex_detail::FlexFft3DPlan` and 64-byte-aligned `KameComplexBuf` (`matsubara_bare_susceptibility_cpp`),
//      plus multi-core Matsubara RPA linear solves (`matsubara_rpa_cpp`).
//   3. Fused Fermi-surface dynamic RPA Cooper pairing vertex `Gamma(k_i, k_j; i Omega_m)` and
//      conserving normal mass-renormalization vertex `V^Z(k_i, k_j; i Omega_m)` (`fermi_surface_vertices_cpp`;
//      for a q-independent interaction it interpolates `X0 U` premultiplied on the mesh and solves two
//      right-hand sides per channel instead of forming `U chi U`), plus matrix-free / dense even-frequency
//      linearized Eliashberg solver (`solve_linearized_eliashberg_cpp`).
#pragma once

#include "flex_eigen.hpp"

#include <random>

namespace equipoise {

namespace rpa_detail {

using cd = flex_detail::cd;
using RowMatXcd = flex_detail::RowMatXcd;
using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline double fermi_dirac(double x) noexcept {
    return 0.5 * (1.0 - std::tanh(0.5 * x));
}

// Overflow-free `log(fermi_dirac(x)) = -log(1 + exp(x))`
inline double log_fermi_dirac(double x) noexcept {
    if (x > 0.0) {
        return -x - std::log1p(std::exp(-x));
    }
    return -std::log1p(std::exp(x));
}

inline double lindhard_weight(double xi_a, double xi_b, double kT) noexcept {
    const double d = xi_a - xi_b;
    if (std::abs(d) < 1.0e-5 * kT) {
        const double fm = fermi_dirac(0.5 * (xi_a + xi_b) / kT);
        return fm * (1.0 - fm) / kT;
    }
    return -(fermi_dirac(xi_a / kT) - fermi_dirac(xi_b / kT)) / d;
}

inline double slope_weight(double xi_a, double xi_b, double kT, double eta) noexcept {
    const double d = xi_a - xi_b;
    const double df = fermi_dirac(xi_a / kT) - fermi_dirac(xi_b / kT);
    const double den = d * d + eta * eta;
    const double val = -df * 2.0 * d * eta / (den * den);
    return val > 0.0 ? val : 0.0;
}

// Evaluates `out[q, a, b] = sum_n conj(u_a(k, n)) u_b(k, n) g(k, n)` (if `conj_first`)
// or `sum_n u_a(k, n) conj(u_b(k, n)) g(k, n)` across `nk` k-points.
// Since `g_kn` is strictly real, `out[q, b, a] == conj(out[q, a, b])` at every `q`.
inline void build_band_function_2d(
    int nk,
    int n_orb,
    int n_band,
    const cd* evecs,
    const double* g_kn,
    bool conj_first,
    cd* out_kab
) noexcept {
    const std::size_t mm = static_cast<std::size_t>(n_orb * n_orb);
    for (int ik = 0; ik < nk; ++ik) {
        const cd* u_k = evecs + static_cast<std::size_t>(ik) * static_cast<std::size_t>(n_orb * n_band);
        const double* g_k = g_kn + static_cast<std::size_t>(ik) * static_cast<std::size_t>(n_band);
        cd* dst = out_kab + static_cast<std::size_t>(ik) * mm;
        for (int a = 0; a < n_orb; ++a) {
            const cd* ua = u_k + static_cast<std::size_t>(a * n_band);
            for (int b = a; b < n_orb; ++b) {
                const cd* ub = u_k + static_cast<std::size_t>(b * n_band);
                cd acc(0.0, 0.0);
                if (conj_first) {
                    for (int nb = 0; nb < n_band; ++nb) {
                        acc += std::conj(ua[nb]) * ub[nb] * g_k[nb];
                    }
                } else {
                    for (int nb = 0; nb < n_band; ++nb) {
                        acc += ua[nb] * std::conj(ub[nb]) * g_k[nb];
                    }
                }
                dst[a * n_orb + b] = acc;
                if (b > a) {
                    dst[b * n_orb + a] = std::conj(acc);
                }
            }
        }
    }
}

// 2D FFT cross-correlation matching `fluctuation_dynamic._correlate`:
//   `out[q, P, Q] = (1 / nk) sum_k a[k, f_P, f_Q] * b[k + q, s_P, s_Q]`
//   `= (1 / nk) ifft2( fft2(a)[-r] * fft2(b)[r] )`
// Exploits exact Hermiticity `a[k, b, a] = conj(a[k, a, b])` and `b[k, b, a] = conj(b[k, a, b])`
// (`a_hat[b, a][r] = conj(a_hat[a, b][-r])` and `out[q, Q, P] = conj(out[q, P, Q])`), cutting both
// forward and inverse 2D FFTs nearly in half.
inline void correlate_pair_space_fft(
    const flex_detail::FlexFft3DPlan& plan,
    int n_orb,
    int n_pairs,
    const int* pair_first,
    const int* pair_second,
    const cd* a_kab,
    const cd* b_kab,
    cd* out_q_pp,
    flex_detail::KameComplexBuf& a_hat,
    flex_detail::KameComplexBuf& b_hat,
    flex_detail::KameComplexBuf& line_buf,
    flex_detail::KameComplexBuf& fft_scratch
) {
    const int nk = plan.nk();
    const std::size_t mm = static_cast<std::size_t>(n_orb * n_orb);
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    a_hat.resize(mm * static_cast<std::size_t>(nk));
    b_hat.resize(mm * static_cast<std::size_t>(nk));
    line_buf.resize(static_cast<std::size_t>(nk));
    fft_scratch.resize(plan.scratch_len());

    // Forward 2D FFT on upper triangle `oa <= ob`; reconstruct `ob < oa` via `conj(hat[-r])`
    for (int oa = 0; oa < n_orb; ++oa) {
        for (int ob = oa; ob < n_orb; ++ob) {
            const std::size_t ab = static_cast<std::size_t>(oa * n_orb + ob);
            cd* ah_ab = a_hat.data() + ab * static_cast<std::size_t>(nk);
            cd* bh_ab = b_hat.data() + ab * static_cast<std::size_t>(nk);
            for (int ik = 0; ik < nk; ++ik) {
                ah_ab[ik] = a_kab[static_cast<std::size_t>(ik) * mm + ab];
                bh_ab[ik] = b_kab[static_cast<std::size_t>(ik) * mm + ab];
            }
            plan.exec(ah_ab, false, fft_scratch.data());
            plan.exec(bh_ab, false, fft_scratch.data());
            if (ob > oa) {
                const std::size_t ba = static_cast<std::size_t>(ob * n_orb + oa);
                cd* ah_ba = a_hat.data() + ba * static_cast<std::size_t>(nk);
                cd* bh_ba = b_hat.data() + ba * static_cast<std::size_t>(nk);
                for (int ir = 0; ir < nk; ++ir) {
                    const int mr = plan.minus_index(ir);
                    ah_ba[ir] = std::conj(ah_ab[mr]);
                    bh_ba[ir] = std::conj(bh_ab[mr]);
                }
            }
        }
    }

    // Inverse 2D FFT on upper triangle `ip <= iq_p`; fill `iq_p < ip` via exact pair Hermiticity
    const double inv_nk = 1.0 / static_cast<double>(nk);
    for (int ip = 0; ip < n_pairs; ++ip) {
        const int fp = pair_first[ip];
        const int sp = pair_second[ip];
        for (int iq_p = ip; iq_p < n_pairs; ++iq_p) {
            const int fq = pair_first[iq_p];
            const int sq = pair_second[iq_p];
            const cd* ah = a_hat.data() + static_cast<std::size_t>(fp * n_orb + fq) * static_cast<std::size_t>(nk);
            const cd* bh = b_hat.data() + static_cast<std::size_t>(sp * n_orb + sq) * static_cast<std::size_t>(nk);
            cd* lb = line_buf.data();
            for (int ir = 0; ir < nk; ++ir) {
                lb[ir] = ah[plan.minus_index(ir)] * bh[ir];
            }
            plan.exec(lb, true, fft_scratch.data());
            const std::size_t pq = static_cast<std::size_t>(ip * n_pairs + iq_p);
            const std::size_t qp = static_cast<std::size_t>(iq_p * n_pairs + ip);
            if (iq_p == ip) {
                for (int iq = 0; iq < nk; ++iq) {
                    out_q_pp[static_cast<std::size_t>(iq) * pp + pq] = lb[iq] * inv_nk;
                }
            } else {
                for (int iq = 0; iq < nk; ++iq) {
                    const cd val = lb[iq] * inv_nk;
                    out_q_pp[static_cast<std::size_t>(iq) * pp + pq] = val;
                    out_q_pp[static_cast<std::size_t>(iq) * pp + qp] = std::conj(val);
                }
            }
        }
    }
}

// Complex product without the C99 Annex G inf/NaN recovery of `operator*`.
inline cd cmul(cd a, cd b) noexcept {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

// Solves `M x = B` for a small dense complex `M` (row-major `n x n`) and two right-hand sides (`B` is `n x 2`,
// interleaved row by row), by Gaussian elimination with partial pivoting on `|.|^2` and one reciprocal per
// pivot. `M` is destroyed, `B` is overwritten by `x`, `inv_diag` is `n` entries of workspace. A zero pivot
// gives inf/NaN, as an LU solve would.
inline void small_solve_two_rhs(cd* M, cd* B, cd* inv_diag, int n) noexcept {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = std::norm(M[k * n + k]);
        for (int r = k + 1; r < n; ++r) {
            const double v = std::norm(M[r * n + k]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (piv != k) {
            for (int c = k; c < n; ++c) std::swap(M[k * n + c], M[piv * n + c]);
            std::swap(B[2 * k], B[2 * piv]);
            std::swap(B[2 * k + 1], B[2 * piv + 1]);
        }
        const cd d = M[k * n + k];
        const double dn = std::norm(d);
        const cd inv(d.real() / dn, -d.imag() / dn);
        inv_diag[k] = inv;
        const cd* row_k = M + k * n;
        for (int r = k + 1; r < n; ++r) {
            cd* row_r = M + r * n;
            const cd f = cmul(row_r[k], inv);
            for (int c = k + 1; c < n; ++c) row_r[c] -= cmul(f, row_k[c]);
            B[2 * r] -= cmul(f, B[2 * k]);
            B[2 * r + 1] -= cmul(f, B[2 * k + 1]);
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        cd s0 = B[2 * k];
        cd s1 = B[2 * k + 1];
        const cd* row_k = M + k * n;
        for (int c = k + 1; c < n; ++c) {
            s0 -= cmul(row_k[c], B[2 * c]);
            s1 -= cmul(row_k[c], B[2 * c + 1]);
        }
        B[2 * k] = cmul(s0, inv_diag[k]);
        B[2 * k + 1] = cmul(s1, inv_diag[k]);
    }
}

}  // namespace rpa_detail

// ============================================================================
// 1. Static Bare Susceptibility `X0(q)` & NMR Spectral Slope `Y0(q)`
// ============================================================================

struct ParticleHoleMeshCppResult {
    std::vector<std::complex<double>> x0;
    std::vector<std::complex<double>> y0;
    std::vector<std::complex<double>> y0_wide;
};

inline ParticleHoleMeshCppResult compute_particle_hole_mesh_cpp(
    int n1,
    int n2,
    int n_orb,
    int n_band,
    int n_pairs,
    const double* xi_ptr,
    const std::complex<double>* evecs_ptr,
    const int* pair_first,
    const int* pair_second,
    double kT,
    double eta,
    bool compute_x0,
    bool compute_y0,
    bool compute_y0_wide,
    const std::vector<int>& rep_q_indices,
    const std::vector<int>& orbit_offsets,
    const std::vector<int>& orbit_targets,
    const std::vector<uint8_t>& orbit_conj
) {
    using cd = std::complex<double>;
    using RowMatXcd = rpa_detail::RowMatXcd;
    if (n1 < 1 || n2 < 1 || n_orb < 1 || n_band < 1 || n_pairs < 1) {
        throw std::invalid_argument("compute_particle_hole_mesh_cpp: mesh and basis sizes must be >= 1");
    }
    const int nk = n1 * n2;
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    const std::size_t mesh_pp = static_cast<std::size_t>(nk) * pp;

    ParticleHoleMeshCppResult res;
    if (compute_x0) res.x0.assign(mesh_pp, cd(0.0, 0.0));
    if (compute_y0) res.y0.assign(mesh_pp, cd(0.0, 0.0));
    if (compute_y0_wide) res.y0_wide.assign(mesh_pp, cd(0.0, 0.0));

    // Pre-gather `a_conj[ik, ip, m] = conj(evecs[ik, first[ip], m])` and `b_raw[ik, ip, n] = evecs[ik, second[ip], n]`
    const std::size_t p_nb = static_cast<std::size_t>(n_pairs * n_band);
    std::vector<cd> a_conj(static_cast<std::size_t>(nk) * p_nb);
    std::vector<cd> b_raw(static_cast<std::size_t>(nk) * p_nb);
    for (int ik = 0; ik < nk; ++ik) {
        const cd* uk = evecs_ptr + static_cast<std::size_t>(ik * n_orb * n_band);
        cd* ac = a_conj.data() + static_cast<std::size_t>(ik) * p_nb;
        cd* br = b_raw.data() + static_cast<std::size_t>(ik) * p_nb;
        for (int ip = 0; ip < n_pairs; ++ip) {
            const cd* uf = uk + static_cast<std::size_t>(pair_first[ip] * n_band);
            const cd* us = uk + static_cast<std::size_t>(pair_second[ip] * n_band);
            for (int m = 0; m < n_band; ++m) {
                ac[ip * n_band + m] = std::conj(uf[m]);
                br[ip * n_band + m] = us[m];
            }
        }
    }

    const int nb2 = n_band * n_band;
    const int k_chunk = std::max(1, std::min(nk, 4096 / std::max(1, nb2)));
    const double inv_nk = 1.0 / static_cast<double>(nk);
    const double eta_wide = 2.0 * eta;

    struct WorkerScratch {
        RowMatXcd x_l;
        RowMatXcd x_y;
        RowMatXcd x_yw;
        RowMatXcd mat_l;
        RowMatXcd mat_y;
        RowMatXcd mat_yw;
    };

    const std::size_t n_reps = rep_q_indices.size();
    flex_detail::parallel_for_workers(
        n_reps,
        [&]() {
            WorkerScratch ws;
            const int cols_max = k_chunk * nb2;
            if (compute_x0) {
                ws.x_l.resize(n_pairs, cols_max);
                ws.mat_l.resize(n_pairs, n_pairs);
            }
            if (compute_y0) {
                ws.x_y.resize(n_pairs, cols_max);
                ws.mat_y.resize(n_pairs, n_pairs);
            }
            if (compute_y0_wide) {
                ws.x_yw.resize(n_pairs, cols_max);
                ws.mat_yw.resize(n_pairs, n_pairs);
            }
            return ws;
        },
        [&](std::size_t r_idx, WorkerScratch& ws) {
            const int iq = rep_q_indices[r_idx];
            const int s1 = iq / n2;
            const int s2 = iq % n2;
            if (compute_x0) ws.mat_l.setZero();
            if (compute_y0) ws.mat_y.setZero();
            if (compute_y0_wide) ws.mat_yw.setZero();

            for (int k0 = 0; k0 < nk; k0 += k_chunk) {
                const int kc = std::min(k_chunk, nk - k0);
                const int cols = kc * nb2;
                for (int dk = 0; dk < kc; ++dk) {
                    const int ik = k0 + dk;
                    const int k1 = ik / n2;
                    const int k2 = ik % n2;
                    const int kq1 = (k1 + s1) % n1;
                    const int kq2 = (k2 + s2) % n2;
                    const int ikq = kq1 * n2 + kq2;

                    const double* xi_k = xi_ptr + static_cast<std::size_t>(ik * n_band);
                    const double* xi_kq = xi_ptr + static_cast<std::size_t>(ikq * n_band);
                    const cd* ac = a_conj.data() + static_cast<std::size_t>(ik) * p_nb;
                    const cd* bq = b_raw.data() + static_cast<std::size_t>(ikq) * p_nb;
                    const int col_base = dk * nb2;

                    for (int m = 0; m < n_band; ++m) {
                        const double xim = xi_k[m];
                        for (int n = 0; n < n_band; ++n) {
                            const double xin = xi_kq[n];
                            const int col = col_base + m * n_band + n;
                            const double sw_l = compute_x0 ? std::sqrt(std::max(0.0, rpa_detail::lindhard_weight(xim, xin, kT))) : 0.0;
                            const double sw_y = compute_y0 ? std::sqrt(rpa_detail::slope_weight(xim, xin, kT, eta)) : 0.0;
                            const double sw_yw = compute_y0_wide ? std::sqrt(rpa_detail::slope_weight(xim, xin, kT, eta_wide)) : 0.0;
                            for (int ip = 0; ip < n_pairs; ++ip) {
                                const cd base = ac[ip * n_band + m] * bq[ip * n_band + n];
                                if (compute_x0) ws.x_l(ip, col) = base * sw_l;
                                if (compute_y0) ws.x_y(ip, col) = base * sw_y;
                                if (compute_y0_wide) ws.x_yw(ip, col) = base * sw_yw;
                            }
                        }
                    }
                }
                if (compute_x0) {
                    auto blk = ws.x_l.leftCols(cols);
                    ws.mat_l.noalias() += blk * blk.adjoint();
                }
                if (compute_y0) {
                    auto blk = ws.x_y.leftCols(cols);
                    ws.mat_y.noalias() += blk * blk.adjoint();
                }
                if (compute_y0_wide) {
                    auto blk = ws.x_yw.leftCols(cols);
                    ws.mat_yw.noalias() += blk * blk.adjoint();
                }
            }

            if (compute_x0) ws.mat_l *= inv_nk;
            if (compute_y0) ws.mat_y *= inv_nk;
            if (compute_y0_wide) ws.mat_yw *= inv_nk;

            const int o_beg = orbit_offsets[r_idx];
            const int o_end = orbit_offsets[r_idx + 1];
            for (int oi = o_beg; oi < o_end; ++oi) {
                const int jq = orbit_targets[static_cast<std::size_t>(oi)];
                const bool do_conj = (orbit_conj[static_cast<std::size_t>(oi)] != 0);
                const std::size_t off = static_cast<std::size_t>(jq) * pp;
                if (compute_x0) {
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            const cd v = ws.mat_l(r, c);
                            res.x0[off + static_cast<std::size_t>(r * n_pairs + c)] = do_conj ? std::conj(v) : v;
                        }
                    }
                }
                if (compute_y0) {
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            const cd v = ws.mat_y(r, c);
                            res.y0[off + static_cast<std::size_t>(r * n_pairs + c)] = do_conj ? std::conj(v) : v;
                        }
                    }
                }
                if (compute_y0_wide) {
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            const cd v = ws.mat_yw(r, c);
                            res.y0_wide[off + static_cast<std::size_t>(r * n_pairs + c)] = do_conj ? std::conj(v) : v;
                        }
                    }
                }
            }
        }
    );

    return res;
}

// ============================================================================
// 2. Matsubara Bare Susceptibility `X0(q, i Omega_m)` (`fft`, `filon` & `direct`) + RPA
// ============================================================================

struct MatsubaraBareCppResult {
    std::vector<std::complex<double>> x0;           // (nm * nk * P * P)
    std::vector<double> omegas;                     // (nm)
    std::vector<std::complex<double>> tail;         // (nk * P * P)
    std::vector<std::complex<double>> chi_tau0;     // (nk * P * P)
    std::vector<std::complex<double>> chi_tau_beta; // (nk * P * P)
    std::vector<double> orbital_occupations_per_spin;
    int n_tau = 0;
    double dtau_times_bandwidth = 0.0;
};

inline MatsubaraBareCppResult matsubara_bare_susceptibility_cpp(
    int n1,
    int n2,
    int n_orb,
    int n_band,
    int n_pairs,
    const double* xi_ptr,
    const std::complex<double>* evecs_ptr,
    const int* pair_first,
    const int* pair_second,
    double kT,
    int n_matsubara,
    const std::string& method,
    int n_tau_in,
    int m_start = 0,
    int m_count_in = -1,
    bool compute_moments = true,
    // `method = "filon"`: ascending nodes `tau_nodes[0 .. n_nodes)` with `tau_nodes[0] = 0`,
    // `tau_nodes[n_nodes - 1] = 1 / kT`, and row-major weights `(m_count, n_nodes)` for this window
    const double* tau_nodes = nullptr,
    int n_nodes = 0,
    const std::complex<double>* tau_weights = nullptr
) {
    using cd = std::complex<double>;
    using RowMatXcd = rpa_detail::RowMatXcd;
    if (n_matsubara < 1) throw std::invalid_argument("n_matsubara must be >= 1.");
    const int m_count = (m_count_in < 0) ? (n_matsubara - m_start) : m_count_in;
    if (m_start < 0 || m_count < 1 || m_start + m_count > n_matsubara) {
        throw std::invalid_argument("Invalid [m_start, m_start + m_count) window in matsubara_bare_susceptibility_cpp.");
    }
    const int nk = n1 * n2;
    const std::size_t knb = static_cast<std::size_t>(nk * n_band);
    const std::size_t mm = static_cast<std::size_t>(n_orb * n_orb);
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    const std::size_t mesh_pp = static_cast<std::size_t>(nk) * pp;
    const std::size_t dyn_sz = static_cast<std::size_t>(m_count) * mesh_pp;

    MatsubaraBareCppResult out;
    out.omegas.resize(static_cast<std::size_t>(m_count));
    for (int j = 0; j < m_count; ++j) {
        out.omegas[static_cast<std::size_t>(j)] = 2.0 * flex_detail::kPi * kT * static_cast<double>(m_start + j);
    }

    // Fermi occupations, bandwidth, and per-spin orbital occupations
    std::vector<double> f_kn(knb);
    std::vector<double> omf_kn(knb);
    std::vector<double> xif_kn(knb);
    std::vector<double> ones_kn(knb, 1.0);
    double xi_min = xi_ptr[0];
    double xi_max = xi_ptr[0];
    for (std::size_t i = 0; i < knb; ++i) {
        const double x = xi_ptr[i];
        if (x < xi_min) xi_min = x;
        if (x > xi_max) xi_max = x;
        const double fv = rpa_detail::fermi_dirac(x / kT);
        f_kn[i] = fv;
        omf_kn[i] = 1.0 - fv;
        xif_kn[i] = x * fv;
    }

    out.orbital_occupations_per_spin.assign(static_cast<std::size_t>(n_orb), 0.0);
    for (int ik = 0; ik < nk; ++ik) {
        const cd* uk = evecs_ptr + static_cast<std::size_t>(ik * n_orb * n_band);
        const double* fk = f_kn.data() + static_cast<std::size_t>(ik * n_band);
        for (int a = 0; a < n_orb; ++a) {
            double s = 0.0;
            const cd* ua = uk + static_cast<std::size_t>(a * n_band);
            for (int nb = 0; nb < n_band; ++nb) {
                s += std::norm(ua[nb]) * fk[nb];
            }
            out.orbital_occupations_per_spin[static_cast<std::size_t>(a)] += s;
        }
    }
    for (int a = 0; a < n_orb; ++a) {
        out.orbital_occupations_per_spin[static_cast<std::size_t>(a)] /= static_cast<double>(nk);
    }

    flex_detail::FlexFft3DPlan plan(n1, n2, 1);
    out.chi_tau0.resize(mesh_pp);
    out.chi_tau_beta.resize(mesh_pp);
    out.tail.assign(mesh_pp, cd(0.0, 0.0));

    {
        flex_detail::KameComplexBuf a_kab(static_cast<std::size_t>(nk) * mm);
        flex_detail::KameComplexBuf b_kab(static_cast<std::size_t>(nk) * mm);
        flex_detail::KameComplexBuf tmp_pp(mesh_pp);
        flex_detail::KameComplexBuf a_hat, b_hat, line_buf, fft_scratch;

        // chi_tau0 = correlate(band(f, true), band(1 - f, false))
        rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, f_kn.data(), true, a_kab.data());
        rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, omf_kn.data(), false, b_kab.data());
        rpa_detail::correlate_pair_space_fft(
            plan, n_orb, n_pairs, pair_first, pair_second, a_kab.data(), b_kab.data(),
            out.chi_tau0.data(), a_hat, b_hat, line_buf, fft_scratch
        );

        // chi_tau_beta = correlate(band(1 - f, true), band(f, false))
        rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, omf_kn.data(), true, a_kab.data());
        rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, f_kn.data(), false, b_kab.data());
        rpa_detail::correlate_pair_space_fft(
            plan, n_orb, n_pairs, pair_first, pair_second, a_kab.data(), b_kab.data(),
            out.chi_tau_beta.data(), a_hat, b_hat, line_buf, fft_scratch
        );

        // High-frequency C2 tail: 4 correlation terms `(xi, f, +1)`, `(xi*f, 1, -1)`, `(1, xi*f, -1)`, `(f, xi, +1)`
        if (compute_moments) {
            const std::array<std::tuple<const double*, const double*, double>, 4> tail_terms = {{
                {xi_ptr, f_kn.data(), +1.0},
                {xif_kn.data(), ones_kn.data(), -1.0},
                {ones_kn.data(), xif_kn.data(), -1.0},
                {f_kn.data(), xi_ptr, +1.0},
            }};
            for (const auto& [gm, gn, sgn] : tail_terms) {
                rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, gm, true, a_kab.data());
                rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, gn, false, b_kab.data());
                rpa_detail::correlate_pair_space_fft(
                    plan, n_orb, n_pairs, pair_first, pair_second, a_kab.data(), b_kab.data(),
                    tmp_pp.data(), a_hat, b_hat, line_buf, fft_scratch
                );
                for (std::size_t idx = 0; idx < mesh_pp; ++idx) {
                    out.tail[idx] += sgn * tmp_pp[idx];
                }
            }
        }
    }

    out.x0.assign(dyn_sz, cd(0.0, 0.0));
    const double beta = 1.0 / kT;

    // Interior `tau` nodes `j = j_first .. j_last - 1` of the `fft` / `filon` transforms:
    // `chi0(q, tau_of(j))` from band functions + 2D-FFT correlation, then `x0 += phase * chi` with
    // `fill_phase(j0, jb, phase_mat)` filling the `(m_count, jb)` block of the current batch.
    // Batched deterministic `tau` ring-buffer + BLAS3 GEMM accumulation:
    // Eliminates O(n_workers * dyn_sz) per-thread accumulator duplication (~16x lower RAM),
    // guarantees 0-ULP thread-count invariance (batch and tile sizes are constants), and
    // accelerates `tau -> i Omega_m` via GEMM.
    auto accumulate_tau_batches = [&](int j_first, int j_last, auto&& tau_of, auto&& fill_phase) {
        if (j_last <= j_first) return;
        std::vector<double> log_f(knb);
        std::vector<double> log_h(knb);
        for (std::size_t i = 0; i < knb; ++i) {
            log_f[i] = rpa_detail::log_fermi_dirac(xi_ptr[i] * beta);
            log_h[i] = rpa_detail::log_fermi_dirac(-xi_ptr[i] * beta);
        }

        struct FftTauWorker {
            std::vector<double> gm;
            std::vector<double> gn;
            flex_detail::KameComplexBuf a_kab;
            flex_detail::KameComplexBuf b_kab;
            flex_detail::KameComplexBuf a_hat;
            flex_detail::KameComplexBuf b_hat;
            flex_detail::KameComplexBuf line_buf;
            flex_detail::KameComplexBuf fft_scratch;
        };

        const int j_batch = 16;
        flex_detail::KameComplexBuf chi_batch(static_cast<std::size_t>(j_batch) * mesh_pp);
        RowMatXcd phase_mat(m_count, j_batch);
        const std::size_t col_tile = 4096;
        const std::size_t n_col_tiles = (mesh_pp + col_tile - 1) / col_tile;

        for (int j0 = j_first; j0 < j_last; j0 += j_batch) {
            const int jb = std::min(j_batch, j_last - j0);
            flex_detail::parallel_for_workers(
                static_cast<std::size_t>(jb),
                [&]() {
                    FftTauWorker w;
                    w.gm.resize(knb);
                    w.gn.resize(knb);
                    w.a_kab.resize(static_cast<std::size_t>(nk) * mm);
                    w.b_kab.resize(static_cast<std::size_t>(nk) * mm);
                    return w;
                },
                [&](std::size_t t_idx, FftTauWorker& w) {
                    const int j = j0 + static_cast<int>(t_idx);
                    const double tau = tau_of(j);
                    for (std::size_t i = 0; i < knb; ++i) {
                        w.gm[i] = std::exp(tau * xi_ptr[i] + log_f[i]);
                        w.gn[i] = std::exp(-tau * xi_ptr[i] + log_h[i]);
                    }
                    rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, w.gm.data(), true, w.a_kab.data());
                    rpa_detail::build_band_function_2d(nk, n_orb, n_band, evecs_ptr, w.gn.data(), false, w.b_kab.data());
                    rpa_detail::correlate_pair_space_fft(
                        plan, n_orb, n_pairs, pair_first, pair_second, w.a_kab.data(), w.b_kab.data(),
                        chi_batch.data() + t_idx * mesh_pp, w.a_hat, w.b_hat, w.line_buf, w.fft_scratch
                    );
                }
            );

            fill_phase(j0, jb, phase_mat);

            const auto ph_sub = phase_mat.leftCols(jb);
            Eigen::Map<const RowMatXcd> chi_map(chi_batch.data(), jb, static_cast<Eigen::Index>(mesh_pp));
            Eigen::Map<RowMatXcd> x0_map(out.x0.data(), m_count, static_cast<Eigen::Index>(mesh_pp));
            flex_detail::parallel_for_workers(
                n_col_tiles,
                []() { return 0; },
                [&](std::size_t tile_idx, int&) {
                    const std::size_t c0 = tile_idx * col_tile;
                    const std::size_t clen = std::min(col_tile, mesh_pp - c0);
                    x0_map.middleCols(static_cast<Eigen::Index>(c0), static_cast<Eigen::Index>(clen)).noalias() +=
                        ph_sub * chi_map.middleCols(static_cast<Eigen::Index>(c0), static_cast<Eigen::Index>(clen));
                }
            );
        }
    };

    if (method == "direct") {
        out.n_tau = 0;
        out.dtau_times_bandwidth = 0.0;

        const std::size_t p_nb = static_cast<std::size_t>(n_pairs * n_band);
        std::vector<cd> a_conj(static_cast<std::size_t>(nk) * p_nb);
        std::vector<cd> b_raw(static_cast<std::size_t>(nk) * p_nb);
        for (int ik = 0; ik < nk; ++ik) {
            const cd* uk = evecs_ptr + static_cast<std::size_t>(ik * n_orb * n_band);
            cd* ac = a_conj.data() + static_cast<std::size_t>(ik) * p_nb;
            cd* br = b_raw.data() + static_cast<std::size_t>(ik) * p_nb;
            for (int ip = 0; ip < n_pairs; ++ip) {
                const cd* uf = uk + static_cast<std::size_t>(pair_first[ip] * n_band);
                const cd* us = uk + static_cast<std::size_t>(pair_second[ip] * n_band);
                for (int m = 0; m < n_band; ++m) {
                    ac[ip * n_band + m] = std::conj(uf[m]);
                    br[ip * n_band + m] = us[m];
                }
            }
        }

        const int nb2 = n_band * n_band;
        const int total_cols = nk * nb2;
        const double inv_nk = 1.0 / static_cast<double>(nk);

        struct DirectScratch {
            RowMatXcd x_mat;
            RowMatXcd xw_mat;
            RowMatXcd out_pp;
            std::vector<double> d_vec;
            std::vector<double> df_vec;
            std::vector<double> deriv0_vec;
        };

        flex_detail::parallel_for_workers(
            static_cast<std::size_t>(nk),
            [&]() {
                DirectScratch ds;
                ds.x_mat.resize(n_pairs, total_cols);
                ds.xw_mat.resize(n_pairs, total_cols);
                ds.out_pp.resize(n_pairs, n_pairs);
                ds.d_vec.resize(static_cast<std::size_t>(total_cols));
                ds.df_vec.resize(static_cast<std::size_t>(total_cols));
                ds.deriv0_vec.resize(static_cast<std::size_t>(total_cols));
                return ds;
            },
            [&](std::size_t iq_sz, DirectScratch& ds) {
                const int iq = static_cast<int>(iq_sz);
                const int s1 = iq / n2;
                const int s2 = iq % n2;
                for (int ik = 0; ik < nk; ++ik) {
                    const int k1 = ik / n2;
                    const int k2 = ik % n2;
                    const int ikq = ((k1 + s1) % n1) * n2 + ((k2 + s2) % n2);
                    const double* xi_k = xi_ptr + static_cast<std::size_t>(ik * n_band);
                    const double* xi_kq = xi_ptr + static_cast<std::size_t>(ikq * n_band);
                    const double* fk = f_kn.data() + static_cast<std::size_t>(ik * n_band);
                    const double* fkq = f_kn.data() + static_cast<std::size_t>(ikq * n_band);
                    const cd* ac = a_conj.data() + static_cast<std::size_t>(ik) * p_nb;
                    const cd* bq = b_raw.data() + static_cast<std::size_t>(ikq) * p_nb;
                    const int base_col = ik * nb2;
                    for (int m = 0; m < n_band; ++m) {
                        for (int n = 0; n < n_band; ++n) {
                            const int col = base_col + m * n_band + n;
                            ds.d_vec[static_cast<std::size_t>(col)] = xi_k[m] - xi_kq[n];
                            ds.df_vec[static_cast<std::size_t>(col)] = fk[m] - fkq[n];
                            const double fm = rpa_detail::fermi_dirac(0.5 * (xi_k[m] + xi_kq[n]) / kT);
                            ds.deriv0_vec[static_cast<std::size_t>(col)] = fm * (1.0 - fm) / kT;
                            for (int ip = 0; ip < n_pairs; ++ip) {
                                ds.x_mat(ip, col) = ac[ip * n_band + m] * bq[ip * n_band + n];
                            }
                        }
                    }
                }

                for (int j = 0; j < m_count; ++j) {
                    const double om = out.omegas[static_cast<std::size_t>(j)];
                    if (om == 0.0) {
                        for (int col = 0; col < total_cols; ++col) {
                            const double dv = ds.d_vec[static_cast<std::size_t>(col)];
                            const double w = (std::abs(dv) < 1.0e-5 * kT)
                                ? ds.deriv0_vec[static_cast<std::size_t>(col)]
                                : (-ds.df_vec[static_cast<std::size_t>(col)] / dv);
                            ds.xw_mat.col(col) = ds.x_mat.col(col) * w;
                        }
                    } else {
                        for (int col = 0; col < total_cols; ++col) {
                            const double dv = ds.d_vec[static_cast<std::size_t>(col)];
                            const cd w = -ds.df_vec[static_cast<std::size_t>(col)] / cd(dv, om);
                            ds.xw_mat.col(col) = ds.x_mat.col(col) * w;
                        }
                    }
                    ds.out_pp.noalias() = (ds.xw_mat * ds.x_mat.adjoint()) * inv_nk;
                    cd* dst = out.x0.data() + (static_cast<std::size_t>(j) * static_cast<std::size_t>(nk) + static_cast<std::size_t>(iq)) * pp;
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            dst[r * n_pairs + c] = ds.out_pp(r, c);
                        }
                    }
                }
            }
        );
    } else if (method == "fft") {
        const double width = xi_max - xi_min;
        int nt = n_tau_in;
        if (nt <= 0) {
            const double need = std::max({width / (kT * 0.25), 8.0 * static_cast<double>(n_matsubara), 16.0});
            nt = 1;
            while (static_cast<double>(nt) < need) nt <<= 1;
        }
        if (nt < 4 * n_matsubara) {
            throw std::invalid_argument("n_tau must be at least 4 * n_matsubara.");
        }
        out.n_tau = nt;
        const double dtau = beta / static_cast<double>(nt);
        out.dtau_times_bandwidth = dtau * width;

        std::vector<double> atten(static_cast<std::size_t>(m_count), 1.0);
        std::vector<cd> edge(static_cast<std::size_t>(m_count), cd(0.5, 0.0));
        for (int m = 0; m < m_count; ++m) {
            const double om = out.omegas[static_cast<std::size_t>(m)];
            if (om > 0.0) {
                const double th = om * dtau;
                atten[static_cast<std::size_t>(m)] = 2.0 * (1.0 - std::cos(th)) / (th * th);
                edge[static_cast<std::size_t>(m)] = (cd(1.0, th) - cd(std::cos(th), std::sin(th))) / (th * th);
            }
        }

        // Endpoint contributions `j = 0` (`chi_tau0`) and `j = nt` (`chi_tau_beta`)
        for (int m = 0; m < m_count; ++m) {
            const cd p0 = edge[static_cast<std::size_t>(m)] * dtau;
            const cd p1 = std::conj(edge[static_cast<std::size_t>(m)]) * dtau;
            cd* dst_m = out.x0.data() + static_cast<std::size_t>(m) * mesh_pp;
            for (std::size_t idx = 0; idx < mesh_pp; ++idx) {
                dst_m[idx] = p0 * out.chi_tau0[idx] + p1 * out.chi_tau_beta[idx];
            }
        }

        accumulate_tau_batches(
            1, nt,
            [&](int j) { return static_cast<double>(j) * dtau; },
            [&](int j0, int jb, RowMatXcd& phase_mat) {
                for (int m = 0; m < m_count; ++m) {
                    const double om = out.omegas[static_cast<std::size_t>(m)];
                    const double scale_m = atten[static_cast<std::size_t>(m)] * dtau;
                    for (int t = 0; t < jb; ++t) {
                        const double tau = static_cast<double>(j0 + t) * dtau;
                        const double ang = om * tau;
                        phase_mat(m, t) = scale_m * cd(std::cos(ang), std::sin(ang));
                    }
                }
            }
        );
    } else if (method == "filon") {
        // Graded-panel higher-order Filon rule: the weights integrate the piecewise LGL interpolant of
        // chi0(q, tau) against exp(i Omega_m tau) exactly; they come from `equipoise.fluctuation_filon`
        // (one source of truth for the Python and C++ paths). The end nodes reuse `chi_tau0` (tau = 0+)
        // and `chi_tau_beta` (tau = beta-), so no periodicity is assumed.
        if (tau_nodes == nullptr || tau_weights == nullptr || n_nodes < 2) {
            throw std::invalid_argument("method 'filon' needs tau_nodes (n_nodes >= 2) and tau_weights (m_count x n_nodes).");
        }
        if (tau_nodes[0] != 0.0 || tau_nodes[n_nodes - 1] != beta) {
            throw std::invalid_argument("filon tau_nodes must start at 0 and end at beta = 1 / kT.");
        }
        double max_gap = 0.0;
        for (int j = 1; j < n_nodes; ++j) {
            const double gap = tau_nodes[j] - tau_nodes[j - 1];
            if (!(gap > 0.0)) throw std::invalid_argument("filon tau_nodes must be strictly increasing.");
            if (gap > max_gap) max_gap = gap;
        }
        out.n_tau = n_nodes;
        out.dtau_times_bandwidth = max_gap * (xi_max - xi_min);

        Eigen::Map<const RowMatXcd> w_map(tau_weights, m_count, n_nodes);
        for (int m = 0; m < m_count; ++m) {
            const cd p0 = w_map(m, 0);
            const cd p1 = w_map(m, n_nodes - 1);
            cd* dst_m = out.x0.data() + static_cast<std::size_t>(m) * mesh_pp;
            for (std::size_t idx = 0; idx < mesh_pp; ++idx) {
                dst_m[idx] = p0 * out.chi_tau0[idx] + p1 * out.chi_tau_beta[idx];
            }
        }
        accumulate_tau_batches(
            1, n_nodes - 1,
            [&](int j) { return tau_nodes[j]; },
            [&](int j0, int jb, RowMatXcd& phase_mat) { phase_mat.leftCols(jb) = w_map.middleCols(j0, jb); }
        );
    } else {
        throw std::invalid_argument("method must be 'fft', 'filon' or 'direct'.");
    }

    return out;
}

struct MatsubaraRpaCppResult {
    bool stable = true;
    double alpha_spin = 0.0;
    double alpha_charge = 0.0;
    std::vector<std::complex<double>> chi_spin;
    std::vector<std::complex<double>> chi_charge;
};

inline MatsubaraRpaCppResult matsubara_rpa_cpp(
    int n_matsubara,
    int nk,
    int n_pairs,
    const std::complex<double>* x0_ptr,
    const std::complex<double>* u_spin_q_ptr,
    const std::complex<double>* u_charge_q_ptr
) {
    using cd = std::complex<double>;
    using RowMatXcd = rpa_detail::RowMatXcd;
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    const std::size_t mesh_pp = static_cast<std::size_t>(nk) * pp;
    const std::size_t dyn_sz = static_cast<std::size_t>(n_matsubara) * mesh_pp;

    // 1. Static Stoner stability audit on `j = 0` (`X0(q, 0)`)
    std::vector<double> max_as_q(static_cast<std::size_t>(nk), -1.0e300);
    std::vector<double> max_ac_q(static_cast<std::size_t>(nk), -1.0e300);
    flex_detail::parallel_for_workers(
        static_cast<std::size_t>(nk),
        []() {
            return std::make_tuple(
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd>(),
                Eigen::MatrixXcd(),
                Eigen::MatrixXcd(),
                Eigen::MatrixXcd()
            );
        },
        [&](std::size_t iq, auto& st) {
            auto& [eig, xh, root, hs] = st;
            Eigen::Map<const RowMatXcd> x_map(x0_ptr + iq * pp, n_pairs, n_pairs);
            Eigen::Map<const RowMatXcd> us_map(u_spin_q_ptr + iq * pp, n_pairs, n_pairs);
            Eigen::Map<const RowMatXcd> uc_map(u_charge_q_ptr + iq * pp, n_pairs, n_pairs);
            xh = 0.5 * (Eigen::MatrixXcd(x_map) + Eigen::MatrixXcd(x_map).adjoint());
            eig.compute(xh);
            Eigen::VectorXd sq = eig.eigenvalues().cwiseMax(0.0).cwiseSqrt();
            root.noalias() = (eig.eigenvectors() * sq.asDiagonal()) * eig.eigenvectors().adjoint();

            hs.noalias() = root * Eigen::MatrixXcd(us_map) * root;
            xh = 0.5 * (hs + hs.adjoint());
            eig.compute(xh, Eigen::EigenvaluesOnly);
            max_as_q[iq] = eig.eigenvalues().maxCoeff();

            hs.noalias() = -(root * Eigen::MatrixXcd(uc_map) * root);
            xh = 0.5 * (hs + hs.adjoint());
            eig.compute(xh, Eigen::EigenvaluesOnly);
            max_ac_q[iq] = eig.eigenvalues().maxCoeff();
        }
    );

    MatsubaraRpaCppResult res;
    res.alpha_spin = *std::max_element(max_as_q.begin(), max_as_q.end());
    res.alpha_charge = *std::max_element(max_ac_q.begin(), max_ac_q.end());
    if (res.alpha_spin >= 1.0 || res.alpha_charge >= 1.0) {
        res.stable = false;
        return res;
    }

    res.stable = true;
    res.chi_spin.resize(dyn_sz);
    res.chi_charge.resize(dyn_sz);
    const std::size_t total_pts = static_cast<std::size_t>(n_matsubara) * static_cast<std::size_t>(nk);

    if (n_pairs == 1) {
        flex_detail::parallel_for_workers(
            total_pts,
            []() { return 0; },
            [&](std::size_t idx, int&) {
                const std::size_t iq = idx % static_cast<std::size_t>(nk);
                const cd x = x0_ptr[idx];
                const cd us = u_spin_q_ptr[iq];
                const cd uc = u_charge_q_ptr[iq];
                res.chi_spin[idx] = x / (cd(1.0, 0.0) - x * us);
                res.chi_charge[idx] = x / (cd(1.0, 0.0) + x * uc);
            }
        );
    } else {
        flex_detail::parallel_for_workers(
            total_pts,
            [&]() {
                return std::make_tuple(
                    Eigen::PartialPivLU<Eigen::MatrixXcd>(n_pairs),
                    Eigen::MatrixXcd(n_pairs, n_pairs),
                    Eigen::MatrixXcd(n_pairs, n_pairs),
                    Eigen::MatrixXcd(n_pairs, n_pairs)
                );
            },
            [&](std::size_t idx, auto& st) {
                auto& [lu, xm, lhs, sol] = st;
                const std::size_t iq = idx % static_cast<std::size_t>(nk);
                Eigen::Map<const RowMatXcd> x_map(x0_ptr + idx * pp, n_pairs, n_pairs);
                Eigen::Map<const RowMatXcd> us_map(u_spin_q_ptr + iq * pp, n_pairs, n_pairs);
                Eigen::Map<const RowMatXcd> uc_map(u_charge_q_ptr + iq * pp, n_pairs, n_pairs);
                xm = Eigen::MatrixXcd(x_map);

                lhs.setIdentity(n_pairs, n_pairs);
                lhs.noalias() -= xm * Eigen::MatrixXcd(us_map);
                lu.compute(lhs);
                sol = lu.solve(xm);
                Eigen::Map<RowMatXcd>(res.chi_spin.data() + idx * pp, n_pairs, n_pairs) = sol;

                lhs.setIdentity(n_pairs, n_pairs);
                lhs.noalias() += xm * Eigen::MatrixXcd(uc_map);
                lu.compute(lhs);
                sol = lu.solve(xm);
                Eigen::Map<RowMatXcd>(res.chi_charge.data() + idx * pp, n_pairs, n_pairs) = sol;
            }
        );
    }
    return res;
}

// ============================================================================
// 3. Fused Fermi-Surface Pairing & Normal Vertices + Linearized Eliashberg
// ============================================================================

struct FermiSurfaceVerticesCppResult {
    // When `nm == 1` and `return_complex_static == true`, `bare/spin/charge/intersite/total` and `normal_c` are populated
    std::vector<std::complex<double>> static_total;
    std::vector<std::complex<double>> static_bare;
    std::vector<std::complex<double>> static_spin;
    std::vector<std::complex<double>> static_charge;
    std::vector<std::complex<double>> static_intersite;
    std::vector<std::complex<double>> static_normal;
    // Dynamic real parts `(nm * n_fs * n_fs)` + frequency-independent `pairing_asymptote` `(n_fs * n_fs)`
    std::vector<double> pairing_real;
    std::vector<double> normal_real;
    std::vector<double> pairing_asymptote_real;
    double max_imaginary_part = 0.0;
    double max_hermiticity_error = 0.0;
};

inline FermiSurfaceVerticesCppResult fermi_surface_vertices_cpp(
    int n_matsubara,
    int n1,
    int n2,
    int n_orb,
    int n_pairs,
    int n_fs,
    const std::complex<double>* x0_dyn_ptr,
    const double* k_fs_ptr,
    const std::complex<double>* evec_fs_ptr,
    const int* partner_fs_ptr,
    const int* pair_first,
    const int* pair_second,
    const int* pair_transpose,
    const std::complex<double>* u_spin_ptr,
    const std::complex<double>* u_charge_ptr,
    const std::complex<double>* u_bare_ptr,
    const std::complex<double>* du_spin_fs_ptr,
    const std::complex<double>* du_charge_fs_ptr,
    bool channel_is_singlet,
    bool compute_pairing,
    bool compute_normal,
    bool return_complex_static
) {
    using cd = std::complex<double>;
    using RowMatXcd = rpa_detail::RowMatXcd;
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    const std::size_t mesh_pp = static_cast<std::size_t>(n1 * n2) * pp;
    const std::size_t nn = static_cast<std::size_t>(n_fs * n_fs);

    // Precompute bilinear mesh weights for every `(i, j)` pair on the Fermi surface ONCE across all frequencies
    struct BilinStencil {
        std::size_t o00 = 0, o10 = 0, o01 = 0, o11 = 0;
        double w00 = 0.0, w10 = 0.0, w01 = 0.0, w11 = 0.0;
    };
    std::vector<BilinStencil> stencils(nn);
    for (int i = 0; i < n_fs; ++i) {
        const double ki0 = k_fs_ptr[2 * i];
        const double ki1 = k_fs_ptr[2 * i + 1];
        for (int j = 0; j < n_fs; ++j) {
            double qx = ki0 - k_fs_ptr[2 * j];
            double qy = ki1 - k_fs_ptr[2 * j + 1];
            qx = (qx - std::floor(qx)) * static_cast<double>(n1);
            qy = (qy - std::floor(qy)) * static_cast<double>(n2);
            int i0 = static_cast<int>(std::floor(qx));
            int j0 = static_cast<int>(std::floor(qy));
            const double fx = qx - static_cast<double>(i0);
            const double fy = qy - static_cast<double>(j0);
            i0 = ((i0 % n1) + n1) % n1;
            j0 = ((j0 % n2) + n2) % n2;
            const int i1 = (i0 + 1) % n1;
            const int j1 = (j0 + 1) % n2;
            BilinStencil st;
            st.o00 = static_cast<std::size_t>(i0 * n2 + j0) * pp;
            st.o10 = static_cast<std::size_t>(i1 * n2 + j0) * pp;
            st.o01 = static_cast<std::size_t>(i0 * n2 + j1) * pp;
            st.o11 = static_cast<std::size_t>(i1 * n2 + j1) * pp;
            st.w00 = (1.0 - fx) * (1.0 - fy);
            st.w10 = fx * (1.0 - fy);
            st.w01 = (1.0 - fx) * fy;
            st.w11 = fx * fy;
            stencils[static_cast<std::size_t>(i * n_fs + j)] = st;
        }
    }

    // Pre-gather orbital factors on the Fermi surface:
    //   `u_out[i, p] = conj(evec_fs[i, second[p]])`, `u_in[j, p] = evec_fs[j, first[p]]`
    //   Cooper `w[i,j,p] = u_out[i,p] * u_in[j,p]`, `w_t[i,j,p] = conj(w[i,j,transpose[p]])`
    //   Normal `x_n[i,j,p] = conj(w[i,j,p]) = evec_fs[i, second[p]] * conj(evec_fs[j, first[p]])`
    std::vector<cd> u_out(static_cast<std::size_t>(n_fs * n_pairs));
    std::vector<cd> u_in(static_cast<std::size_t>(n_fs * n_pairs));
    for (int i = 0; i < n_fs; ++i) {
        const cd* ev = evec_fs_ptr + static_cast<std::size_t>(i * n_orb);
        for (int p = 0; p < n_pairs; ++p) {
            u_out[static_cast<std::size_t>(i * n_pairs + p)] = std::conj(ev[pair_second[p]]);
            u_in[static_cast<std::size_t>(i * n_pairs + p)] = ev[pair_first[p]];
        }
    }

    const double c_spin = channel_is_singlet ? 1.5 : -0.5;
    const double c_charge = -0.5;
    const double c_inter_spin = channel_is_singlet ? 1.5 : -0.5;
    const double ch_sign = channel_is_singlet ? 1.0 : -1.0;
    const bool has_qdep = (du_spin_fs_ptr != nullptr && du_charge_fs_ptr != nullptr);

    const Eigen::MatrixXcd us_loc = Eigen::MatrixXcd(Eigen::Map<const RowMatXcd>(u_spin_ptr, n_pairs, n_pairs));
    const Eigen::MatrixXcd uc_loc = Eigen::MatrixXcd(Eigen::Map<const RowMatXcd>(u_charge_ptr, n_pairs, n_pairs));
    const Eigen::MatrixXcd ub_loc = Eigen::MatrixXcd(Eigen::Map<const RowMatXcd>(u_bare_ptr, n_pairs, n_pairs));

    // Precompute frequency-independent unsymmetrized `g_bare_raw` and `g_inter_raw`, then channel-symmetrize ONCE!
    std::vector<cd> bare_sym(nn, cd(0.0, 0.0));
    std::vector<cd> inter_sym(nn, cd(0.0, 0.0));
    if (compute_pairing) {
        std::vector<cd> g_bare_raw(nn, cd(0.0, 0.0));
        std::vector<cd> g_inter_raw(nn, cd(0.0, 0.0));
        flex_detail::parallel_for_workers(
            static_cast<std::size_t>(n_fs),
            [&]() { return std::make_pair(Eigen::VectorXcd(n_pairs), Eigen::VectorXcd(n_pairs)); },
            [&](std::size_t i_sz, auto& vecs) {
                const int i = static_cast<int>(i_sz);
                auto& [w_vec, wt_vec] = vecs;
                const cd* uo = u_out.data() + static_cast<std::size_t>(i * n_pairs);
                for (int j = 0; j < n_fs; ++j) {
                    const cd* ui = u_in.data() + static_cast<std::size_t>(j * n_pairs);
                    for (int p = 0; p < n_pairs; ++p) w_vec(p) = uo[p] * ui[p];
                    for (int p = 0; p < n_pairs; ++p) wt_vec(p) = std::conj(w_vec(pair_transpose[p]));
                    const std::size_t ij = static_cast<std::size_t>(i * n_fs + j);
                    g_bare_raw[ij] = (w_vec.transpose() * (ub_loc * wt_vec))(0, 0);
                    if (has_qdep) {
                        Eigen::Map<const RowMatXcd> ds_map(du_spin_fs_ptr + ij * pp, n_pairs, n_pairs);
                        Eigen::Map<const RowMatXcd> dc_map(du_charge_fs_ptr + ij * pp, n_pairs, n_pairs);
                        const Eigen::MatrixXcd m_inter = c_inter_spin * Eigen::MatrixXcd(ds_map) + 0.5 * Eigen::MatrixXcd(dc_map);
                        g_inter_raw[ij] = (w_vec.transpose() * (m_inter * wt_vec))(0, 0);
                    }
                }
            }
        );
        for (int i = 0; i < n_fs; ++i) {
            for (int j = 0; j < n_fs; ++j) {
                const int pj = partner_fs_ptr[j];
                const std::size_t ij = static_cast<std::size_t>(i * n_fs + j);
                const std::size_t ipj = static_cast<std::size_t>(i * n_fs + pj);
                bare_sym[ij] = 0.5 * (g_bare_raw[ij] + ch_sign * g_bare_raw[ipj]);
                if (has_qdep) {
                    inter_sym[ij] = 0.5 * (g_inter_raw[ij] + ch_sign * g_inter_raw[ipj]);
                }
            }
        }
    }

    FermiSurfaceVerticesCppResult out;
    if (compute_pairing) {
        out.pairing_real.resize(static_cast<std::size_t>(n_matsubara) * nn);
        out.pairing_asymptote_real.resize(nn);
        for (std::size_t ij = 0; ij < nn; ++ij) {
            out.pairing_asymptote_real[ij] = std::real(bare_sym[ij] + inter_sym[ij]);
        }
    }
    if (compute_normal) {
        out.normal_real.resize(static_cast<std::size_t>(n_matsubara) * nn);
    }
    if (return_complex_static && n_matsubara == 1) {
        if (compute_pairing) {
            out.static_bare = bare_sym;
            out.static_intersite = inter_sym;
            out.static_spin.resize(nn);
            out.static_charge.resize(nn);
            out.static_total.resize(nn);
        }
        if (compute_normal) {
            out.static_normal.resize(nn);
        }
    }

    std::vector<double> imag_per_m(static_cast<std::size_t>(n_matsubara), 0.0);
    std::vector<double> herm_per_m(static_cast<std::size_t>(n_matsubara), 0.0);

    // Parallelize `(m, i)` across worker threads, solving RPA `(chi_s, chi_c)` ONCE per `(m, i, j)`!
    std::vector<cd> g_spin_all(compute_pairing ? (static_cast<std::size_t>(n_matsubara) * nn) : 0);
    std::vector<cd> g_charge_all(compute_pairing ? (static_cast<std::size_t>(n_matsubara) * nn) : 0);
    std::vector<cd> v_norm_all(compute_normal ? (static_cast<std::size_t>(n_matsubara) * nn) : 0);

    // q-independent interaction (no `du_*_fs`), `n_pairs > 1`: exact rearrangement of the RPA vertex algebra.
    //   chi_s = (1 - X U_s)^{-1} X, so U_s chi_s U_s = U_s (1 - A_s)^{-1} A_s with A_s = X U_s, and likewise
    //   U_c chi_c U_c = U_c (1 + A_c)^{-1} A_c with A_c = X U_c. The bilinear interpolation of X commutes with
    //   the constant right factor, so A_s and A_c are formed once per mesh point and interpolated directly.
    //   With a = U^T w, b = A [w_t, conj(w)] and x = (1 -/+ A)^{-1} b, per `(m, i, j)`:
    //     pairing  w^T (U chi U) w_t                     = a^T x_0,
    //     normal   w^T U (chi - X / 2) U conj(w)         = a^T (x_1 - b_1 / 2)   (x_n = conj(w), x_n^H = w^T).
    //   One partially pivoted elimination per channel with two right-hand sides replaces the matrix-RHS solve
    //   and the four `P x P` products. Every `(m, i, j)` entry is computed by the same sequence of
    //   operations, whatever the thread count.
    const bool use_premultiplied = !has_qdep && n_pairs > 1;
    if (use_premultiplied) {
        const std::size_t n_mesh = static_cast<std::size_t>(n1) * static_cast<std::size_t>(n2);
        const std::size_t np = static_cast<std::size_t>(n_pairs);
        std::vector<cd> a_spin_mesh(n_mesh * pp);
        std::vector<cd> a_charge_mesh(n_mesh * pp);
        // `U^T` row-major: `ut[c * P + p] = U[p, c]`, so `a[c] = sum_p ut[c * P + p] w[p]`
        std::vector<cd> us_t(pp), uc_t(pp);
        for (int p = 0; p < n_pairs; ++p) {
            for (int c = 0; c < n_pairs; ++c) {
                us_t[static_cast<std::size_t>(c * n_pairs + p)] = us_loc(p, c);
                uc_t[static_cast<std::size_t>(c * n_pairs + p)] = uc_loc(p, c);
            }
        }

        struct FsPremultipliedWorker {
            std::vector<cd> a_s, a_c;  // interpolated A (P x P, row-major)
            std::vector<cd> lhs;       // 1 -/+ A, overwritten by the elimination
            std::vector<cd> rhs;       // (P x 2) interleaved: [w_t, conj(w)]
            std::vector<cd> b, x;      // A rhs and its solution, (P x 2) interleaved
            std::vector<cd> w_vec, a_vec, inv_diag;
        };

        for (int m = 0; m < n_matsubara; ++m) {
            const cd* grid_m = x0_dyn_ptr + static_cast<std::size_t>(m) * mesh_pp;
            flex_detail::parallel_for_workers(
                n_mesh,
                [&]() { return Eigen::MatrixXcd(n_pairs, n_pairs); },
                [&](std::size_t iq, Eigen::MatrixXcd& prod) {
                    Eigen::Map<const RowMatXcd> x_map(grid_m + iq * pp, n_pairs, n_pairs);
                    prod.noalias() = x_map * us_loc;
                    Eigen::Map<RowMatXcd>(a_spin_mesh.data() + iq * pp, n_pairs, n_pairs) = prod;
                    prod.noalias() = x_map * uc_loc;
                    Eigen::Map<RowMatXcd>(a_charge_mesh.data() + iq * pp, n_pairs, n_pairs) = prod;
                }
            );

            const std::size_t m_off = static_cast<std::size_t>(m) * nn;
            flex_detail::parallel_for_workers(
                static_cast<std::size_t>(n_fs),
                [&]() {
                    FsPremultipliedWorker fw;
                    fw.a_s.resize(pp);
                    fw.a_c.resize(pp);
                    fw.lhs.resize(pp);
                    fw.rhs.assign(2 * np, cd(0.0, 0.0));
                    fw.b.resize(2 * np);
                    fw.x.resize(2 * np);
                    fw.w_vec.resize(np);
                    fw.a_vec.resize(np);
                    fw.inv_diag.resize(np);
                    return fw;
                },
                [&](std::size_t i_sz, FsPremultipliedWorker& fw) {
                    using rpa_detail::cmul;
                    const int i = static_cast<int>(i_sz);
                    const cd* uo = u_out.data() + static_cast<std::size_t>(i * n_pairs);

                    // One channel: b = A rhs, x = (1 + sign A)^{-1} b, a = U^T w; returns (a^T x_0, a^T (x_1 - b_1 / 2)).
                    auto channel = [&](const std::vector<cd>& a_mat, double sign, const std::vector<cd>& ut) {
                        for (int r = 0; r < n_pairs; ++r) {
                            const cd* row = a_mat.data() + static_cast<std::size_t>(r * n_pairs);
                            cd s0(0.0, 0.0), s1(0.0, 0.0);
                            for (int c = 0; c < n_pairs; ++c) {
                                s0 += cmul(row[c], fw.rhs[2 * c]);
                                s1 += cmul(row[c], fw.rhs[2 * c + 1]);
                            }
                            fw.b[2 * r] = s0;
                            fw.b[2 * r + 1] = s1;
                            cd* lrow = fw.lhs.data() + static_cast<std::size_t>(r * n_pairs);
                            for (int c = 0; c < n_pairs; ++c) lrow[c] = sign * row[c];
                            lrow[r] += 1.0;
                        }
                        fw.x = fw.b;
                        rpa_detail::small_solve_two_rhs(fw.lhs.data(), fw.x.data(), fw.inv_diag.data(), n_pairs);
                        for (int c = 0; c < n_pairs; ++c) {
                            const cd* urow = ut.data() + static_cast<std::size_t>(c * n_pairs);
                            cd s(0.0, 0.0);
                            for (int p = 0; p < n_pairs; ++p) s += cmul(urow[p], fw.w_vec[p]);
                            fw.a_vec[c] = s;
                        }
                        cd pair(0.0, 0.0), norm(0.0, 0.0);
                        for (int p = 0; p < n_pairs; ++p) {
                            pair += cmul(fw.a_vec[p], fw.x[2 * p]);
                            norm += cmul(fw.a_vec[p], fw.x[2 * p + 1] - 0.5 * fw.b[2 * p + 1]);
                        }
                        return std::make_pair(pair, norm);
                    };

                    for (int j = 0; j < n_fs; ++j) {
                        const std::size_t ij = static_cast<std::size_t>(i * n_fs + j);
                        const BilinStencil& st = stencils[ij];
                        const cd* s00 = a_spin_mesh.data() + st.o00;
                        const cd* s10 = a_spin_mesh.data() + st.o10;
                        const cd* s01 = a_spin_mesh.data() + st.o01;
                        const cd* s11 = a_spin_mesh.data() + st.o11;
                        const cd* c00 = a_charge_mesh.data() + st.o00;
                        const cd* c10 = a_charge_mesh.data() + st.o10;
                        const cd* c01 = a_charge_mesh.data() + st.o01;
                        const cd* c11 = a_charge_mesh.data() + st.o11;
                        for (std::size_t rc = 0; rc < pp; ++rc) {
                            fw.a_s[rc] = st.w00 * s00[rc] + st.w10 * s10[rc] + st.w01 * s01[rc] + st.w11 * s11[rc];
                            fw.a_c[rc] = st.w00 * c00[rc] + st.w10 * c10[rc] + st.w01 * c01[rc] + st.w11 * c11[rc];
                        }

                        const cd* ui = u_in.data() + static_cast<std::size_t>(j * n_pairs);
                        for (int p = 0; p < n_pairs; ++p) {
                            const cd wp = cmul(uo[p], ui[p]);
                            fw.w_vec[p] = wp;
                            fw.rhs[2 * p + 1] = std::conj(wp);
                        }
                        if (compute_pairing) {
                            for (int p = 0; p < n_pairs; ++p) {
                                const int pt = pair_transpose[p];
                                fw.rhs[2 * p] = std::conj(cmul(uo[pt], ui[pt]));
                            }
                        }

                        const auto [pair_s, norm_s] = channel(fw.a_s, -1.0, us_t);  // 1 - A_s
                        const auto [pair_c, norm_c] = channel(fw.a_c, 1.0, uc_t);   // 1 + A_c
                        if (compute_pairing) {
                            g_spin_all[m_off + ij] = c_spin * pair_s;
                            g_charge_all[m_off + ij] = c_charge * pair_c;
                        }
                        if (compute_normal) {
                            v_norm_all[m_off + ij] = 1.5 * norm_s + 0.5 * norm_c;
                        }
                    }
                }
            );
        }
    }

    if (!use_premultiplied) {
        struct FsRowWorker {
            Eigen::MatrixXcd x0q;
            Eigen::MatrixXcd us_q;
            Eigen::MatrixXcd uc_q;
            Eigen::MatrixXcd lhs;
            Eigen::MatrixXcd chi_s;
            Eigen::MatrixXcd chi_c;
            Eigen::MatrixXcd phi_s;
            Eigen::MatrixXcd phi_c;
            Eigen::MatrixXcd vn;
            Eigen::PartialPivLU<Eigen::MatrixXcd> lu;
            Eigen::VectorXcd w_vec;
            Eigen::VectorXcd wt_vec;
            Eigen::VectorXcd xn_vec;
        };

        const std::size_t total_rows = static_cast<std::size_t>(n_matsubara) * static_cast<std::size_t>(n_fs);
        flex_detail::parallel_for_workers(
            total_rows,
            [&]() {
                FsRowWorker fw;
                fw.x0q.resize(n_pairs, n_pairs);
                fw.us_q = us_loc;
                fw.uc_q = uc_loc;
                fw.lhs.resize(n_pairs, n_pairs);
                fw.chi_s.resize(n_pairs, n_pairs);
                fw.chi_c.resize(n_pairs, n_pairs);
                fw.phi_s.resize(n_pairs, n_pairs);
                fw.phi_c.resize(n_pairs, n_pairs);
                fw.vn.resize(n_pairs, n_pairs);
                if (n_pairs > 1) fw.lu = Eigen::PartialPivLU<Eigen::MatrixXcd>(n_pairs);
                fw.w_vec.resize(n_pairs);
                fw.wt_vec.resize(n_pairs);
                fw.xn_vec.resize(n_pairs);
                return fw;
            },
            [&](std::size_t task_idx, FsRowWorker& fw) {
                const int m = static_cast<int>(task_idx / static_cast<std::size_t>(n_fs));
                const int i = static_cast<int>(task_idx % static_cast<std::size_t>(n_fs));
                const cd* grid_m = x0_dyn_ptr + static_cast<std::size_t>(m) * mesh_pp;
                const cd* uo = u_out.data() + static_cast<std::size_t>(i * n_pairs);
                const std::size_t m_off = static_cast<std::size_t>(m) * nn;

                for (int j = 0; j < n_fs; ++j) {
                    const std::size_t ij = static_cast<std::size_t>(i * n_fs + j);
                    const BilinStencil& st = stencils[ij];
                    const cd* g00 = grid_m + st.o00;
                    const cd* g10 = grid_m + st.o10;
                    const cd* g01 = grid_m + st.o01;
                    const cd* g11 = grid_m + st.o11;
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            const std::size_t rc = static_cast<std::size_t>(r * n_pairs + c);
                            fw.x0q(r, c) = st.w00 * g00[rc] + st.w10 * g10[rc] + st.w01 * g01[rc] + st.w11 * g11[rc];
                        }
                    }

                    if (has_qdep) {
                        Eigen::Map<const RowMatXcd> ds_map(du_spin_fs_ptr + ij * pp, n_pairs, n_pairs);
                        Eigen::Map<const RowMatXcd> dc_map(du_charge_fs_ptr + ij * pp, n_pairs, n_pairs);
                        fw.us_q = us_loc + Eigen::MatrixXcd(ds_map);
                        fw.uc_q = uc_loc + Eigen::MatrixXcd(dc_map);
                    }

                    if (n_pairs == 1) {
                        const cd x = fw.x0q(0, 0);
                        const cd us = fw.us_q(0, 0);
                        const cd uc = fw.uc_q(0, 0);
                        fw.chi_s(0, 0) = x / (cd(1.0, 0.0) - x * us);
                        fw.chi_c(0, 0) = x / (cd(1.0, 0.0) + x * uc);
                    } else {
                        fw.lhs.setIdentity(n_pairs, n_pairs);
                        fw.lhs.noalias() -= fw.x0q * fw.us_q;
                        fw.lu.compute(fw.lhs);
                        fw.chi_s = fw.lu.solve(fw.x0q);

                        fw.lhs.setIdentity(n_pairs, n_pairs);
                        fw.lhs.noalias() += fw.x0q * fw.uc_q;
                        fw.lu.compute(fw.lhs);
                        fw.chi_c = fw.lu.solve(fw.x0q);
                    }

                    const cd* ui = u_in.data() + static_cast<std::size_t>(j * n_pairs);
                    for (int p = 0; p < n_pairs; ++p) {
                        const cd wp = uo[p] * ui[p];
                        fw.w_vec(p) = wp;
                        fw.xn_vec(p) = std::conj(wp);
                    }
                    if (compute_pairing) {
                        for (int p = 0; p < n_pairs; ++p) {
                            fw.wt_vec(p) = std::conj(fw.w_vec(pair_transpose[p]));
                        }
                        fw.phi_s.noalias() = fw.us_q * fw.chi_s * fw.us_q;
                        fw.phi_c.noalias() = fw.uc_q * fw.chi_c * fw.uc_q;
                        g_spin_all[m_off + ij] = c_spin * (fw.w_vec.transpose() * (fw.phi_s * fw.wt_vec))(0, 0);
                        g_charge_all[m_off + ij] = c_charge * (fw.w_vec.transpose() * (fw.phi_c * fw.wt_vec))(0, 0);
                    }
                    if (compute_normal) {
                        fw.vn.noalias() =
                            1.5 * (fw.us_q * (fw.chi_s - 0.5 * fw.x0q) * fw.us_q)
                            + 0.5 * (fw.uc_q * (fw.chi_c - 0.5 * fw.x0q) * fw.uc_q);
                        v_norm_all[m_off + ij] = (fw.xn_vec.adjoint() * (fw.vn * fw.xn_vec))(0, 0);
                    }
                }
            }
        );
    }

    if (compute_pairing) {
        flex_detail::parallel_for_workers(
            static_cast<std::size_t>(n_matsubara),
            [&]() { return std::vector<cd>(nn); },
            [&](std::size_t m_sz, std::vector<cd>& tot_m) {
                const std::size_t m_off = m_sz * nn;
                double scale = 1.0e-300;
                for (int i = 0; i < n_fs; ++i) {
                    for (int j = 0; j < n_fs; ++j) {
                        const int pj = partner_fs_ptr[j];
                        const std::size_t ij = static_cast<std::size_t>(i * n_fs + j);
                        const std::size_t ipj = static_cast<std::size_t>(i * n_fs + pj);
                        const cd sp_s = 0.5 * (g_spin_all[m_off + ij] + ch_sign * g_spin_all[m_off + ipj]);
                        const cd ch_s = 0.5 * (g_charge_all[m_off + ij] + ch_sign * g_charge_all[m_off + ipj]);
                        const cd tv = bare_sym[ij] + sp_s + ch_s + inter_sym[ij];
                        tot_m[ij] = tv;
                        out.pairing_real[m_off + ij] = std::real(tv);
                        scale = std::max(scale, std::abs(tv));
                        if (return_complex_static && n_matsubara == 1) {
                            out.static_spin[ij] = sp_s;
                            out.static_charge[ij] = ch_s;
                            out.static_total[ij] = tv;
                        }
                    }
                }
                double max_im = 0.0;
                double max_hm = 0.0;
                for (int i = 0; i < n_fs; ++i) {
                    for (int j = 0; j < n_fs; ++j) {
                        const cd tv = tot_m[static_cast<std::size_t>(i * n_fs + j)];
                        const cd tji = tot_m[static_cast<std::size_t>(j * n_fs + i)];
                        max_im = std::max(max_im, std::abs(std::imag(tv)));
                        max_hm = std::max(max_hm, std::abs(tv - std::conj(tji)));
                    }
                }
                imag_per_m[m_sz] = max_im / scale;
                herm_per_m[m_sz] = max_hm / scale;
            }
        );
        out.max_imaginary_part = *std::max_element(imag_per_m.begin(), imag_per_m.end());
        out.max_hermiticity_error = *std::max_element(herm_per_m.begin(), herm_per_m.end());
    }

    if (compute_normal) {
        for (std::size_t idx = 0; idx < v_norm_all.size(); ++idx) {
            out.normal_real[idx] = std::real(v_norm_all[idx]);
        }
        if (return_complex_static && n_matsubara == 1) {
            out.static_normal = std::move(v_norm_all);
        }
    }

    return out;
}

struct EliashbergCppResult {
    Eigen::VectorXd eigenvalues;
    rpa_detail::RowMatXd y_vecs;  // (n_take, dim)
    int iterations = 0;
    Eigen::VectorXd residuals;
};

inline EliashbergCppResult solve_linearized_eliashberg_cpp(
    int n_matsubara,
    int n_fs,
    const double* k_ext_ptr,  // (2 * n_matsubara, n_fs, n_fs), symmetric in (i, j)
    const double* sa_ptr,     // (n_matsubara, n_fs)
    double pref,              // -pi * kT
    int n_eig,
    const std::string& method,
    int max_iter,
    double tol,
    const double* v0_init_ptr
) {
    using RowMatXd = rpa_detail::RowMatXd;
    const int dim = n_matsubara * n_fs;
    const int n_take_max = std::min(n_eig, dim);
    const std::size_t nf2 = static_cast<std::size_t>(n_fs * n_fs);
    Eigen::Map<const Eigen::VectorXd> sa_vec(sa_ptr, dim);

    EliashbergCppResult res;
    if (method == "dense") {
        Eigen::MatrixXd mat(dim, dim);
        flex_detail::parallel_for_workers(
            static_cast<std::size_t>(n_matsubara),
            []() { return 0; },
            [&](std::size_t i_sz, int&) {
                const int i = static_cast<int>(i_sz);
                for (int p = 0; p < n_matsubara; ++p) {
                    const int im = std::abs(i - p);
                    const int ip = i + p + 1;
                    Eigen::Map<const RowMatXd> km(k_ext_ptr + static_cast<std::size_t>(im) * nf2, n_fs, n_fs);
                    Eigen::Map<const RowMatXd> kp(k_ext_ptr + static_cast<std::size_t>(ip) * nf2, n_fs, n_fs);
                    for (int a = 0; a < n_fs; ++a) {
                        const double sa_ia = sa_ptr[i * n_fs + a];
                        for (int b = 0; b < n_fs; ++b) {
                            mat(i * n_fs + a, p * n_fs + b) =
                                pref * sa_ia * (km(a, b) + kp(a, b)) * sa_ptr[p * n_fs + b];
                        }
                    }
                }
            }
        );
        mat = 0.5 * (mat + mat.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(mat);
        const Eigen::VectorXd& ev = eig.eigenvalues();
        const Eigen::MatrixXd& ec = eig.eigenvectors();
        res.eigenvalues.resize(n_take_max);
        res.y_vecs.resize(n_take_max, dim);
        res.residuals.resize(n_take_max);
        for (int k = 0; k < n_take_max; ++k) {
            const int col = dim - 1 - k;
            res.eigenvalues(k) = ev(col);
            res.y_vecs.row(k) = ec.col(col).transpose();
            res.residuals(k) = (mat * ec.col(col) - ev(col) * ec.col(col)).norm();
        }
        res.iterations = 0;
        return res;
    }

    if (method != "lanczos") {
        throw std::invalid_argument("method must be 'lanczos' or 'dense'.");
    }

    auto apply_matvec = [&](const Eigen::VectorXd& y, Eigen::VectorXd& out_y, Eigen::VectorXd& x_scaled) {
        x_scaled.array() = sa_vec.array() * y.array();
        flex_detail::parallel_for_workers(
            static_cast<std::size_t>(n_matsubara),
            [&]() { return Eigen::VectorXd(n_fs); },
            [&](std::size_t i_sz, Eigen::VectorXd& acc) {
                const int i = static_cast<int>(i_sz);
                acc.setZero();
                for (int p = 0; p < n_matsubara; ++p) {
                    const int im = std::abs(i - p);
                    const int ip = i + p + 1;
                    Eigen::Map<const RowMatXd> km(k_ext_ptr + static_cast<std::size_t>(im) * nf2, n_fs, n_fs);
                    Eigen::Map<const RowMatXd> kp(k_ext_ptr + static_cast<std::size_t>(ip) * nf2, n_fs, n_fs);
                    Eigen::Map<const Eigen::VectorXd> xp(x_scaled.data() + p * n_fs, n_fs);
                    acc.noalias() += km * xp;
                    acc.noalias() += kp * xp;
                }
                Eigen::Map<const Eigen::VectorXd> sai(sa_ptr + i * n_fs, n_fs);
                Eigen::Map<Eigen::VectorXd>(out_y.data() + i * n_fs, n_fs).array() = pref * sai.array() * acc.array();
            }
        );
    };

    auto run_single_pass = [&](
        const Eigen::VectorXd& v_start,
        const Eigen::MatrixXd& deflate_cols,  // (dim, n_deflate)
        int& out_iters,
        Eigen::VectorXd& out_vals,
        Eigen::MatrixXd& out_vecs,  // (take, dim)
        Eigen::VectorXd& out_res
    ) {
        const int n_def = static_cast<int>(deflate_cols.cols());
        Eigen::VectorXd v = v_start;
        if (n_def > 0) {
            for (int pass = 0; pass < 2; ++pass) {
                Eigen::VectorXd ov = deflate_cols.transpose() * v;
                v.noalias() -= deflate_cols * ov;
            }
        }
        const double nv = v.norm();
        if (nv <= 1.0e-13) {
            out_iters = 0;
            out_vals.resize(0);
            out_vecs.resize(0, dim);
            out_res.resize(0);
            return;
        }
        v /= nv;
        const int avail = std::max(1, dim - n_def);
        const int k_max = std::min(max_iter, avail);
        Eigen::MatrixXd q_basis(dim, k_max);
        q_basis.col(0) = v;

        std::vector<double> alphas;
        std::vector<double> betas;
        alphas.reserve(static_cast<std::size_t>(k_max));
        betas.reserve(static_cast<std::size_t>(k_max));
        Eigen::VectorXd w(dim);
        Eigen::VectorXd x_scaled(dim);

        for (int it = 1; it <= k_max; ++it) {
            apply_matvec(q_basis.col(it - 1), w, x_scaled);
            if (n_def > 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    Eigen::VectorXd ov = deflate_cols.transpose() * w;
                    w.noalias() -= deflate_cols * ov;
                }
            }
            alphas.push_back(q_basis.col(it - 1).dot(w));
            auto q_cur = q_basis.leftCols(it);
            for (int pass = 0; pass < 2; ++pass) {
                Eigen::VectorXd ov = q_cur.transpose() * w;
                w.noalias() -= q_cur * ov;
            }
            if (n_def > 0) {
                Eigen::VectorXd ov = deflate_cols.transpose() * w;
                w.noalias() -= deflate_cols * ov;
            }
            const double beta = w.norm();

            Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(it, it);
            for (int j = 0; j < it; ++j) {
                tri(j, j) = alphas[static_cast<std::size_t>(j)];
                if (j + 1 < it) {
                    tri(j, j + 1) = betas[static_cast<std::size_t>(j)];
                    tri(j + 1, j) = betas[static_cast<std::size_t>(j)];
                }
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(tri);
            const Eigen::VectorXd& vals = eig.eigenvalues();
            const Eigen::MatrixXd& vecs = eig.eigenvectors();
            const int take = std::min(n_take_max, it);
            Eigen::VectorXd ritz_res(take);
            for (int k = 0; k < take; ++k) {
                ritz_res(k) = std::abs(beta * vecs(it - 1, it - 1 - k));
            }
            const double scale = std::max(vals.cwiseAbs().maxCoeff(), 1.0e-300);
            if ((it >= n_take_max && ritz_res.maxCoeff() <= tol * scale) || beta <= 1.0e-14 * scale || it == k_max) {
                out_vals.resize(take);
                out_vecs.resize(take, dim);
                for (int k = 0; k < take; ++k) {
                    const int col = it - 1 - k;
                    out_vals(k) = vals(col);
                    out_vecs.row(k) = (q_cur * vecs.col(col)).transpose();
                }
                out_iters = it;
                out_res = ritz_res;
                return;
            }
            betas.push_back(beta);
            q_basis.col(it) = w / beta;
        }
        throw std::runtime_error("solve_linearized_eliashberg_cpp: unreachable");
    };

    Eigen::VectorXd v0 = Eigen::Map<const Eigen::VectorXd>(v0_init_ptr, dim);
    Eigen::MatrixXd empty_def(dim, 0);
    int it0 = 0;
    Eigen::VectorXd vals0;
    Eigen::MatrixXd vecs0;
    Eigen::VectorXd res0;
    run_single_pass(v0, empty_def, it0, vals0, vecs0, res0);

    if (n_take_max <= 1 || max_iter < 2 || vals0.size() == 0) {
        res.eigenvalues = vals0;
        res.y_vecs = vecs0;
        res.iterations = it0;
        res.residuals = res0;
        return res;
    }
    double scale = std::max(vals0.cwiseAbs().maxCoeff(), 1.0e-300);
    if (res0.maxCoeff() > std::max(10.0 * tol, 1.0e-4) * scale) {
        res.eigenvalues = vals0;
        res.y_vecs = vecs0;
        res.iterations = it0;
        res.residuals = res0;
        return res;
    }

    std::vector<double> bank_vals;
    std::vector<Eigen::VectorXd> bank_vecs;
    std::vector<double> bank_res;
    for (int i = 0; i < vals0.size(); ++i) {
        bank_vals.push_back(vals0(i));
        bank_vecs.push_back(vecs0.row(i).transpose());
        bank_res.push_back(res0(i));
    }
    int total_it = it0;

    for (int p_idx = 0; p_idx < n_take_max; ++p_idx) {
        const int n_bank = static_cast<int>(bank_vecs.size());
        if (n_bank >= dim) {
            break;
        }
        Eigen::MatrixXd u_cols(dim, n_bank);
        for (int j = 0; j < n_bank; ++j) {
            u_cols.col(j) = bank_vecs[static_cast<std::size_t>(j)];
        }
        std::mt19937_64 rng(static_cast<std::uint64_t>(1009 * (p_idx + 1) + dim));
        std::normal_distribution<double> ndist(0.0, 1.0);
        Eigen::VectorXd v_try(dim);
        for (int i = 0; i < dim; ++i) {
            v_try(i) = ndist(rng);
        }
        int itp = 0;
        Eigen::VectorXd vp;
        Eigen::MatrixXd vecp;
        Eigen::VectorXd resp;
        run_single_pass(v_try, u_cols, itp, vp, vecp, resp);
        total_it += itp;
        if (vp.size() == 0) {
            break;
        }
        scale = std::max(scale, vp.cwiseAbs().maxCoeff());
        double cutoff = -std::numeric_limits<double>::infinity();
        if (static_cast<int>(bank_vals.size()) >= n_take_max) {
            std::vector<double> sorted_v = bank_vals;
            std::sort(sorted_v.begin(), sorted_v.end(), std::greater<double>());
            cutoff = sorted_v[static_cast<std::size_t>(n_take_max - 1)];
            if (vp(0) <= cutoff - 1.0e-9 * scale) {
                break;
            }
        }
        int added = 0;
        for (int i = 0; i < vp.size(); ++i) {
            if (static_cast<int>(bank_vals.size()) >= n_take_max && vp(i) <= cutoff - 1.0e-9 * scale) {
                continue;
            }
            Eigen::VectorXd cand = vecp.row(i).transpose();
            const int nb_cur = static_cast<int>(bank_vecs.size());
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < nb_cur; ++j) {
                    cand.noalias() -= bank_vecs[static_cast<std::size_t>(j)].dot(cand) * bank_vecs[static_cast<std::size_t>(j)];
                }
            }
            const double nc = cand.norm();
            if (nc > 0.5) {
                bank_vecs.push_back(cand / nc);
                bank_vals.push_back(vp(i));
                bank_res.push_back(resp(i));
                ++added;
            }
        }
        if (added == 0) {
            break;
        }
    }

    const int n_all = static_cast<int>(bank_vals.size());
    std::vector<int> order(static_cast<std::size_t>(n_all));
    for (int i = 0; i < n_all; ++i) {
        order[static_cast<std::size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return bank_vals[static_cast<std::size_t>(a)] > bank_vals[static_cast<std::size_t>(b)];
    });
    const int n_out = std::min(n_take_max, n_all);
    res.eigenvalues.resize(n_out);
    res.y_vecs.resize(n_out, dim);
    res.residuals.resize(n_out);
    for (int k = 0; k < n_out; ++k) {
        const int idx = order[static_cast<std::size_t>(k)];
        res.eigenvalues(k) = bank_vals[static_cast<std::size_t>(idx)];
        res.y_vecs.row(k) = bank_vecs[static_cast<std::size_t>(idx)].transpose();
        res.residuals(k) = bank_res[static_cast<std::size_t>(idx)];
    }
    res.iterations = total_it;
    return res;
}

}  // namespace equipoise

