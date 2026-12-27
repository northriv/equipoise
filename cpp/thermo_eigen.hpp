// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// thermo_eigen.hpp — Portable C++20 + Eigen + kamestm/kamepoolalloc engine for:
//   1. Super-Site Thermofield-Double (TFD) MPS Purification (`d = 2, 3`) with U(1) block-SVD
//      Strang / 4th-order Yoshida TEBD, continuous Hauschild-Zaletel U(d^2)/U(1) polar-ascent
//      ancilla disentanglers, and hybrid 2nd-order complex-step Zaletel W^I MPO zip-up +
//      2-site Krylov Lanczos TDVP (`hybrid_w1_tdvp2`) with multi-thread perturbed-axis Kubo chi(T);
//   2. Pure-State Minimally Entangled Typical Thermal States (METTS) with multi-thread Common-
//      Random-Number (CRN) +-dB cooling and O(N * chi^2 * d) right-canonical Born collapse;
//   3. Barthel-Karrasch-Bardarson-Moore ancilla-backwards real-time TFD Liouvillian evolution
//      `L = H_phys (x) I_anc - I_phys (x) H_anc^*` evaluating exact finite-temperature Wightman
//      spacetime spin correlations `G^W_{j, r0}(t; T)` across all sites simultaneously in O(N chi^3 d^2).
#pragma once

#include <Eigen/Dense>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

// LAPACK thin SVDs: Accelerate on macOS, or the OpenBLAS that cpp/setup.py found and linked on Linux
// (EQUIPOISE_HAVE_LAPACK). Without either, thin_svd_rowmat uses Eigen's BDCSVD.
#if (defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)) || defined(EQUIPOISE_HAVE_LAPACK)
#define EQUIPOISE_LAPACK_SVD 1
#endif

#if defined(EQUIPOISE_LAPACK_SVD) && defined(__APPLE__)
#define EQUIPOISE_LAPACK_CHARLEN_1
#define EQUIPOISE_LAPACK_CHARLEN_2
extern "C" void zgesdd_(
    const char* jobz,
    const int* m,
    const int* n,
    std::complex<double>* a,
    const int* lda,
    double* s,
    std::complex<double>* u,
    const int* ldu,
    std::complex<double>* vt,
    const int* ldvt,
    std::complex<double>* work,
    const int* lwork,
    double* rwork,
    int* iwork,
    int* info
);
extern "C" void zgesvd_(
    const char* jobu,
    const char* jobvt,
    const int* m,
    const int* n,
    std::complex<double>* a,
    const int* lda,
    double* s,
    std::complex<double>* u,
    const int* ldu,
    std::complex<double>* vt,
    const int* ldvt,
    std::complex<double>* work,
    const int* lwork,
    double* rwork,
    int* info
);
#elif defined(EQUIPOISE_LAPACK_SVD)
// gfortran calling convention: a hidden length follows the other arguments for each CHARACTER argument.
#define EQUIPOISE_LAPACK_CHARLEN_1 , std::size_t{1}
#define EQUIPOISE_LAPACK_CHARLEN_2 , std::size_t{1}, std::size_t{1}
extern "C" void zgesdd_(
    const char* jobz, const int* m, const int* n, std::complex<double>* a, const int* lda, double* s,
    std::complex<double>* u, const int* ldu, std::complex<double>* vt, const int* ldvt,
    std::complex<double>* work, const int* lwork, double* rwork, int* iwork, int* info, std::size_t jobz_len
);
extern "C" void zgesvd_(
    const char* jobu, const char* jobvt, const int* m, const int* n, std::complex<double>* a, const int* lda,
    double* s, std::complex<double>* u, const int* ldu, std::complex<double>* vt, const int* ldvt,
    std::complex<double>* work, const int* lwork, double* rwork, int* info, std::size_t jobu_len, std::size_t jobvt_len
);
#endif
#if defined(EQUIPOISE_LAPACK_OPENBLAS)
extern "C" void openblas_set_num_threads(int num_threads);
#endif

namespace equipoise {

using cd_t = std::complex<double>;
using RowMatXcd = Eigen::Matrix<cd_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// 4-axis super-site tensor (cl, d_phys=d, d_anc=d, cr) in row-major order ((l*d + p)*d + a)*cr + r
struct SuperSiteTensorCpp {
    int cl = 1;
    int d = 2;
    int cr = 1;
    std::vector<cd_t> data;

    SuperSiteTensorCpp() = default;
    SuperSiteTensorCpp(int cl_, int d_, int cr_, cd_t fill = cd_t(0.0, 0.0))
        : cl(cl_), d(d_), cr(cr_), data(static_cast<size_t>(cl_) * d_ * d_ * cr_, fill) {}

    inline cd_t& at(int l, int p, int a, int r) noexcept {
        return data[((static_cast<size_t>(l) * d + p) * d + a) * cr + r];
    }
    inline cd_t at(int l, int p, int a, int r) const noexcept {
        return data[((static_cast<size_t>(l) * d + p) * d + a) * cr + r];
    }
};

// 3-axis pure-state MPS tensor (cl, d, cr) in row-major order (l*d + p)*cr + r
struct PureSiteTensorCpp {
    int cl = 1;
    int d = 2;
    int cr = 1;
    std::vector<cd_t> data;

    PureSiteTensorCpp() = default;
    PureSiteTensorCpp(int cl_, int d_, int cr_, cd_t fill = cd_t(0.0, 0.0))
        : cl(cl_), d(d_), cr(cr_), data(static_cast<size_t>(cl_) * d_ * cr_, fill) {}

    inline cd_t& at(int l, int p, int r) noexcept {
        return data[(static_cast<size_t>(l) * d + p) * cr + r];
    }
    inline cd_t at(int l, int p, int r) const noexcept {
        return data[(static_cast<size_t>(l) * d + p) * cr + r];
    }
};

// 4-axis MPO tensor (wl, d_out, d_in, wr) in row-major order ((u*d + p_out)*d + p_in)*wr + v
struct MpoSiteTensorCpp {
    int wl = 1;
    int d = 2;
    int wr = 1;
    std::vector<cd_t> data;

    MpoSiteTensorCpp() = default;
    MpoSiteTensorCpp(int wl_, int d_, int wr_, cd_t fill = cd_t(0.0, 0.0))
        : wl(wl_), d(d_), wr(wr_), data(static_cast<size_t>(wl_) * d_ * d_ * wr_, fill) {}

    inline cd_t& at(int u, int po, int pi, int v) noexcept {
        return data[((static_cast<size_t>(u) * d + po) * d + pi) * wr + v];
    }
    inline cd_t at(int u, int po, int pi, int v) const noexcept {
        return data[((static_cast<size_t>(u) * d + po) * d + pi) * wr + v];
    }

    MpoSiteTensorCpp conjugated() const {
        MpoSiteTensorCpp out(wl, d, wr);
        for (size_t i = 0; i < data.size(); ++i) out.data[i] = std::conj(data[i]);
        return out;
    }
};

// 3-axis MPO environment tensor (b, w, k) in row-major order (b*W + w)*K + k
struct Env3TensorCpp {
    int d0 = 1;
    int d1 = 1;
    int d2 = 1;
    std::vector<cd_t> data;

    Env3TensorCpp() = default;
    Env3TensorCpp(int a, int b, int c, cd_t fill = cd_t(0.0, 0.0))
        : d0(a), d1(b), d2(c), data(static_cast<size_t>(a) * b * c, fill) {}

    inline cd_t& at(int i, int j, int k) noexcept {
        return data[(static_cast<size_t>(i) * d1 + j) * d2 + k];
    }
    inline cd_t at(int i, int j, int k) const noexcept {
        return data[(static_cast<size_t>(i) * d1 + j) * d2 + k];
    }
};

// Pre-indexed sparse MPO site representation avoiding O(D_H^2 d^2) zero scans
// and O(D_H^4) dense squared-MPO allocations on 2D RCM graphs and d=3 t-J models.
struct SparseMpoEntryCpp {
    int u = 0;
    int po = 0;
    int pi = 0;
    int v = 0;
    cd_t val{0.0, 0.0};
};

// Fill fraction (nonzero entries / (wl * d * d * wr)) from which an MPO site is also stored densely and
// contracted with GEMMs instead of one row update per entry.  The entry loops pay off for the very
// sparse finite-state-automaton MPOs (0.3 % at the centre of the uncompressed 2 x 3 t-J MPO); an
// SVD-compressed MPO is mostly dense (59 % there, ~51 % for the 8-site spin graph of the purification
// suite).  On random tensors the crossover lies between fill 0.05 and 0.3, depending on the kernel and
// the bond dimensions (D = 26, d = 3, chi = 56 and D = 8, d = 2, chi = 32); above 0.3 the GEMMs are never
// slower, and at fill 0.6, D = 26, chi = 56 they are two to five times faster.  0.2 sits in the crossover
// band.  A value above 1 keeps every site on the entry loops; 0 moves every non-empty site to the GEMMs.
inline std::atomic<double>& mpo_dense_fill_threshold_ref() noexcept {
    static std::atomic<double> threshold{0.2};
    return threshold;
}
inline double mpo_dense_fill_threshold() noexcept {
    return mpo_dense_fill_threshold_ref().load(std::memory_order_relaxed);
}
inline void set_mpo_dense_fill_threshold(double threshold) {
    if (!(threshold >= 0.0)) throw std::invalid_argument("mpo dense fill threshold must be >= 0");
    mpo_dense_fill_threshold_ref().store(threshold, std::memory_order_relaxed);
}

struct SparseMpoSiteCpp {
    int wl = 1;
    int d = 2;
    int wr = 1;
    std::vector<SparseMpoEntryCpp> entries;
    // Dense copy wd(po * wr + v, u * d + pi) = W(u, po, pi, v) of the same entries, filled only when the
    // fill fraction reaches mpo_dense_fill_threshold(); the kernels then use GEMMs on the physical leg.
    RowMatXcd wd;

    bool use_dense() const noexcept { return wd.size() > 0; }

    static SparseMpoSiteCpp from_dense(const MpoSiteTensorCpp& w, double norm_sq_tol = 1.0e-32) {
        SparseMpoSiteCpp out;
        out.wl = w.wl;
        out.d = w.d;
        out.wr = w.wr;
        for (int u = 0; u < w.wl; ++u) {
            for (int po = 0; po < w.d; ++po) {
                for (int pi = 0; pi < w.d; ++pi) {
                    for (int v = 0; v < w.wr; ++v) {
                        const cd_t wv = w.at(u, po, pi, v);
                        if (std::norm(wv) > norm_sq_tol) {
                            out.entries.push_back({u, po, pi, v, wv});
                        }
                    }
                }
            }
        }
        const double n_dense = static_cast<double>(w.wl) * w.d * w.d * w.wr;
        if (!out.entries.empty() &&
            static_cast<double>(out.entries.size()) >= mpo_dense_fill_threshold() * n_dense) {
            out.wd = RowMatXcd::Zero(w.d * w.wr, w.wl * w.d);
            for (const auto& e : out.entries) {
                out.wd(e.po * w.wr + e.v, e.u * w.d + e.pi) = e.val;
            }
        }
        return out;
    }
};

inline std::vector<SparseMpoSiteCpp> build_sparse_mpo_sites_cpp(
    const std::vector<MpoSiteTensorCpp>& mpo,
    double norm_sq_tol = 1.0e-32
) {
    std::vector<SparseMpoSiteCpp> out;
    out.reserve(mpo.size());
    for (const auto& w : mpo) {
        out.push_back(SparseMpoSiteCpp::from_dense(w, norm_sq_tol));
    }
    return out;
}

namespace detail_thermo {

// GEMM form of the physical-leg entry loops of the kernels below:
//   out(b, po, a; v, k) = sum_{u, pi} W(u, po, pi, v) * in(b, u; pi, a, k)
// with `in` row-major (nb * wl) x (d * d * nk) and `out` row-major (nb * d * d) x (wr * nk), every element
// of `out` overwritten.  Per b this is one GEMM wd (d*wr x wl*d) * in_b (wl*d x d*nk) and a scatter of
// nk-long segments.  Each b is computed the same way whatever the chunking, so the result does not
// depend on the thread count.
inline void apply_mpo_site_phys_dense(
    const SparseMpoSiteCpp& sp, const cd_t* in, int nb, int nk, cd_t* out
) {
    const int wl = sp.wl, d = sp.d, wr = sp.wr;
    const int64_t work = static_cast<int64_t>(nb) * sp.wd.rows() * sp.wd.cols() * d * nk;
    parallel_for_persistent_chunks(
        static_cast<size_t>(nb), 2, work, 2097152,
        [&](size_t b_lo, size_t b_hi, size_t, size_t) {
            RowMatXcd y(d * wr, d * nk);
            for (size_t b = b_lo; b < b_hi; ++b) {
                Eigen::Map<const RowMatXcd> in_b(in + b * static_cast<size_t>(wl) * d * d * nk, wl * d, d * nk);
                y.noalias() = sp.wd * in_b;
                cd_t* out_b = out + b * static_cast<size_t>(d) * d * wr * nk;
                for (int po = 0; po < d; ++po) {
                    for (int a = 0; a < d; ++a) {
                        cd_t* dst = out_b + static_cast<size_t>(po * d + a) * wr * nk;
                        for (int v = 0; v < wr; ++v) {
                            std::memcpy(dst + static_cast<size_t>(v) * nk, &y(po * wr + v, a * nk),
                                        static_cast<size_t>(nk) * sizeof(cd_t));
                        }
                    }
                }
            }
        }
    );
}

// GEMM form of the right-environment entry loop (physical leg):
//   out(b, u; pi, a, k) = sum_{po, v} W(u, po, pi, v) * in(b, po, a; v, k)
// with `in` row-major (nb * d * d) x (wr * nk) and `out` row-major (nb * wl) x (d * d * nk), every element
// overwritten: per b a gather into p (d*wr x d*nk) and one GEMM wd^T * p written in place.
inline void apply_mpo_site_phys_dense_transposed(
    const SparseMpoSiteCpp& sp, const cd_t* in, int nb, int nk, cd_t* out
) {
    const int wl = sp.wl, d = sp.d, wr = sp.wr;
    const int64_t work = static_cast<int64_t>(nb) * sp.wd.rows() * sp.wd.cols() * d * nk;
    parallel_for_persistent_chunks(
        static_cast<size_t>(nb), 2, work, 2097152,
        [&](size_t b_lo, size_t b_hi, size_t, size_t) {
            RowMatXcd p(d * wr, d * nk);
            for (size_t b = b_lo; b < b_hi; ++b) {
                const cd_t* in_b = in + b * static_cast<size_t>(d) * d * wr * nk;
                for (int po = 0; po < d; ++po) {
                    for (int a = 0; a < d; ++a) {
                        const cd_t* src = in_b + static_cast<size_t>(po * d + a) * wr * nk;
                        for (int v = 0; v < wr; ++v) {
                            std::memcpy(&p(po * wr + v, a * nk), src + static_cast<size_t>(v) * nk,
                                        static_cast<size_t>(nk) * sizeof(cd_t));
                        }
                    }
                }
                Eigen::Map<RowMatXcd> out_b(out + b * static_cast<size_t>(wl) * d * d * nk, wl * d, d * nk);
                out_b.noalias() = sp.wd.transpose() * p;
            }
        }
    );
}

// Deterministic probe with unit-modulus entries x_j = exp(2 pi i frac(j g)).
inline Eigen::VectorXcd svd_probe_vector(Eigen::Index n, double g) {
    Eigen::VectorXcd x(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        const double ph = 2.0 * 3.14159265358979323846 * std::fmod(static_cast<double>(j) * g, 1.0);
        x(j) = cd_t(std::cos(ph), std::sin(ph));
    }
    return x;
}

inline constexpr double kSvdProbeG[2] = {0.6180339887498949, 0.7548776662466927};

// max over two probes of ||(A - U diag(s) V^H) x||^2. For unit-modulus x with independent phases,
// E ||E x||^2 = ||E||_F^2, so this checks ||A - U S V^H||_F^2 at O(mn) cost instead of an O(mnk) GEMM.
inline double svd_reconstruction_probe_sq(
    const Eigen::MatrixXcd& a, const Eigen::MatrixXcd& u, const Eigen::VectorXd& s, const Eigen::MatrixXcd& vh
) {
    double worst_sq = 0.0;
    for (double g : kSvdProbeG) {
        const Eigen::VectorXcd x = svd_probe_vector(a.cols(), g);
        const Eigen::VectorXcd vx = vh * x;
        const Eigen::VectorXcd r = a * x - u * (s.cast<cd_t>().cwiseProduct(vx));
        worst_sq = std::max(worst_sq, r.squaredNorm());
    }
    return worst_sq;
}

// max over two probes of ||(Q^H Q - I) y||^2, the same estimate of ||Q^H Q - I||_F^2 for the k columns of Q.
inline double svd_isometry_probe_sq(const Eigen::MatrixXcd& q) {
    double worst_sq = 0.0;
    for (double g : kSvdProbeG) {
        const Eigen::VectorXcd y = svd_probe_vector(q.cols(), g);
        const Eigen::VectorXcd qy = q * y;
        worst_sq = std::max(worst_sq, (q.adjoint() * qy - y).squaredNorm());
    }
    return worst_sq;
}

inline void thin_svd_rowmat(
    const RowMatXcd& mat,
    RowMatXcd& u_out,
    Eigen::VectorXd& s_out,
    RowMatXcd& vh_out
) {
    const Eigen::Index m = mat.rows();
    const Eigen::Index n = mat.cols();
    const Eigen::Index k = std::min(m, n);
    Eigen::MatrixXcd col_mat = mat;
    if (k <= 24) {
        Eigen::JacobiSVD<Eigen::MatrixXcd> svd(col_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
        u_out = svd.matrixU();
        s_out = svd.singularValues();
        vh_out = svd.matrixV().adjoint();
        return;
    }

#if defined(EQUIPOISE_LAPACK_SVD)
    {
#if defined(EQUIPOISE_LAPACK_OPENBLAS)
        // Run OpenBLAS on the calling thread: the extension parallelises over its own loops, and these
        // SVDs (a few hundred rows) gain nothing from BLAS threads (numpy, 288 x 288: 31 ms on 1, 33 ms on 4).
        static const bool openblas_single_thread = [] { openblas_set_num_threads(1); return true; }();
        (void)openblas_single_thread;
#endif
        const char jobz = 'S';
        const int mi = static_cast<int>(m);
        const int ni = static_cast<int>(n);
        const int ki = static_cast<int>(k);
        const int lda = std::max(1, mi);
        const int ldu = std::max(1, mi);
        const int ldvt = std::max(1, ki);
        const double ref_sq = col_mat.squaredNorm();
        const int lrwork_sdd = std::max(
            1,
            std::max(5 * ki * ki + 7 * ki, 2 * std::max(mi, ni) * ki + 2 * ki * ki + ki)
        );
        Eigen::MatrixXcd a_work = col_mat;
        Eigen::VectorXd s_vec(k);
        Eigen::MatrixXcd u_col(m, k);
        Eigen::MatrixXcd vt_col(k, n);
        std::vector<double> rwork(static_cast<size_t>(lrwork_sdd));
        std::vector<int> iwork(static_cast<size_t>(8 * ki));
        cd_t wk_opt(0.0, 0.0);
        int lwork = -1;
        int info = 0;
        zgesdd_(&jobz, &mi, &ni, a_work.data(), &lda, s_vec.data(), u_col.data(), &ldu,
                vt_col.data(), &ldvt, &wk_opt, &lwork, rwork.data(), iwork.data(), &info EQUIPOISE_LAPACK_CHARLEN_1);
        if (info == 0) {
            lwork = std::max(1, static_cast<int>(std::real(wk_opt)));
            std::vector<cd_t> work(static_cast<size_t>(lwork));
            zgesdd_(&jobz, &mi, &ni, a_work.data(), &lda, s_vec.data(), u_col.data(), &ldu,
                    vt_col.data(), &ldvt, work.data(), &lwork, rwork.data(), iwork.data(), &info EQUIPOISE_LAPACK_CHARLEN_1);
            bool sdd_ok = (info == 0) && s_vec.allFinite() && u_col.allFinite() && vt_col.allFinite();
            if (sdd_ok && ref_sq > 0.0) {
                // Probe check instead of forming the full U S V^H product (O(mnk)).
                if (!(svd_reconstruction_probe_sq(col_mat, u_col, s_vec, vt_col) <= 1.0e-18 * ref_sq)) sdd_ok = false;
            }
            if (sdd_ok) {
                u_out = u_col;
                s_out = std::move(s_vec);
                vh_out = vt_col;
                return;
            }
        }
        // Fast LAPACK QR-iteration fallback (`zgesvd_`) when divide-and-conquer `zgesdd_` fails
        // on highly rank-deficient / block-sparse TFD super-tensors (~40x faster than JacobiSVD).
        a_work = col_mat;
        std::vector<double> rwork_svd(static_cast<size_t>(std::max(1, 5 * ki)));
        wk_opt = cd_t(0.0, 0.0);
        lwork = -1;
        info = 0;
        zgesvd_(&jobz, &jobz, &mi, &ni, a_work.data(), &lda, s_vec.data(), u_col.data(), &ldu,
                vt_col.data(), &ldvt, &wk_opt, &lwork, rwork_svd.data(), &info EQUIPOISE_LAPACK_CHARLEN_2);
        if (info == 0) {
            lwork = std::max(1, static_cast<int>(std::real(wk_opt)));
            std::vector<cd_t> work(static_cast<size_t>(lwork));
            zgesvd_(&jobz, &jobz, &mi, &ni, a_work.data(), &lda, s_vec.data(), u_col.data(), &ldu,
                    vt_col.data(), &ldvt, work.data(), &lwork, rwork_svd.data(), &info EQUIPOISE_LAPACK_CHARLEN_2);
            if (info == 0 && s_vec.allFinite() && u_col.allFinite() && vt_col.allFinite()) {
                u_out = u_col;
                s_out = std::move(s_vec);
                vh_out = vt_col;
                return;
            }
        }
    }
#endif

    Eigen::BDCSVD<Eigen::MatrixXcd> svd(col_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
    s_out = svd.singularValues();
    const Eigen::MatrixXcd& u_bdc = svd.matrixU();
    const Eigen::MatrixXcd vh_bdc = svd.matrixV().adjoint();
    // Guard against Eigen 3.4 BDCSVD<MatrixXcd> complex divide-and-conquer bugs on block-sparse /
    // degenerate TFD tensors: BDCSVD can either emit NaNs OR silently corrupt degenerate singular
    // subspaces (breaking ||U S V^H - M||_F or isometry U^H U = I without NaNs).
    // The checks use two probe vectors (O(mn)) instead of the full products (O(mnk), ~25 % of the SVD).
    const double ref_sq = col_mat.squaredNorm();
    bool bdc_ok = s_out.allFinite() && u_bdc.allFinite() && vh_bdc.allFinite();
    if (bdc_ok && ref_sq > 0.0) {
        if (!(svd_reconstruction_probe_sq(col_mat, u_bdc, s_out, vh_bdc) <= 1.0e-20 * ref_sq)) {
            bdc_ok = false;
        } else {
            const double u_iso_sq = svd_isometry_probe_sq(u_bdc);
            const double v_iso_sq = svd_isometry_probe_sq(vh_bdc.adjoint());
            if (!(u_iso_sq <= 1.0e-20 * static_cast<double>(k) && v_iso_sq <= 1.0e-20 * static_cast<double>(k))) {
                bdc_ok = false;
            }
        }
    }
    if (bdc_ok) {
        u_out = u_bdc;
        vh_out = vh_bdc;
    } else {
        Eigen::JacobiSVD<Eigen::MatrixXcd> jsvd(col_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
        u_out = jsvd.matrixU();
        s_out = jsvd.singularValues();
        vh_out = jsvd.matrixV().adjoint();
    }
}

inline RowMatXcd polar_unitary_small(const RowMatXcd& e_mat) {
    const Eigen::Index n = e_mat.rows();
    if (n == 1) {
        const cd_t v = e_mat(0, 0);
        const double a = std::abs(v);
        RowMatXcd out(1, 1);
        out(0, 0) = (a > 1.0e-30) ? (v / a) : cd_t(1.0, 0.0);
        return out;
    }
    Eigen::MatrixXcd col_e = e_mat;
    Eigen::JacobiSVD<Eigen::MatrixXcd> svd(col_e, Eigen::ComputeFullU | Eigen::ComputeFullV);
    return RowMatXcd(svd.matrixU() * svd.matrixV().adjoint());
}

// Computes exp(-coeff * H) where H is Hermitian and coeff may be real (dtau) or imaginary (i * dt)
inline RowMatXcd exp_hermitian_matrix(const RowMatXcd& h_mat, cd_t coeff) {
    Eigen::MatrixXcd h_col = h_mat;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(h_col);
    const Eigen::VectorXd& ew = es.eigenvalues();
    const Eigen::MatrixXcd& vecs = es.eigenvectors();
    Eigen::VectorXcd diag_exp(ew.size());
    for (Eigen::Index i = 0; i < ew.size(); ++i) {
        diag_exp(i) = std::exp(-coeff * ew(i));
    }
    Eigen::MatrixXcd res = vecs * diag_exp.asDiagonal() * vecs.adjoint();
    return RowMatXcd(res);
}

// Overflow-safe Lanczos matrix exponential: returns (vec_out / ||vec_out||, ln ||vec_out||)
// for exp(-coeff * H_eff) * vec0, where H_eff is Hermitian and coeff is real (cooling) or pure imaginary (real-time).
inline double krylov_exp_hermitian_vec(
    const std::function<void(const std::vector<cd_t>&, std::vector<cd_t>&)>& matvec_fn,
    const std::vector<cd_t>& vec0,
    cd_t coeff,
    std::vector<cd_t>& vec_out,
    int max_krylov = 10,
    double tol = 1.0e-11
) {
    const size_t dim = vec0.size();
    Eigen::Map<const Eigen::VectorXcd> v0_map(vec0.data(), static_cast<Eigen::Index>(dim));
    const double nrm0 = v0_map.norm();
    if (nrm0 <= 1.0e-30) {
        throw std::runtime_error("Zero vector encountered in C++20 TDVP Krylov exponential.");
    }
    const int m_lim = std::max(1, std::min(max_krylov, static_cast<int>(dim)));
    Eigen::MatrixXcd q_mat(static_cast<Eigen::Index>(dim), m_lim);
    q_mat.col(0) = v0_map / nrm0;

    std::vector<double> alphas;
    std::vector<double> betas;
    alphas.reserve(static_cast<size_t>(m_lim));
    betas.reserve(static_cast<size_t>(m_lim));

    std::vector<cd_t> q_buf(dim), w_buf(dim);
    int k_act = 0;
    for (int step = 0; step < m_lim; ++step) {
        std::memcpy(q_buf.data(), q_mat.col(step).data(), dim * sizeof(cd_t));
        matvec_fn(q_buf, w_buf);
        Eigen::Map<Eigen::VectorXcd> w_vec(w_buf.data(), static_cast<Eigen::Index>(dim));
        if (step > 0) {
            w_vec.noalias() -= betas.back() * q_mat.col(step - 1);
        }
        const double a_k = std::real(q_mat.col(step).dot(w_vec));
        alphas.push_back(a_k);
        k_act = step + 1;
        if (step == m_lim - 1) break;

        // Double modified Gram-Schmidt reorthogonalization
        auto q_cur_block = q_mat.leftCols(k_act);
        Eigen::VectorXcd ov1 = q_cur_block.adjoint() * w_vec;
        w_vec.noalias() -= q_cur_block * ov1;
        Eigen::VectorXcd ov2 = q_cur_block.adjoint() * w_vec;
        w_vec.noalias() -= q_cur_block * ov2;

        const double b_k = w_vec.norm();
        if (b_k <= tol) break;
        betas.push_back(b_k);
        q_mat.col(step + 1) = w_vec / b_k;
    }

    Eigen::MatrixXd t_tri = Eigen::MatrixXd::Zero(k_act, k_act);
    for (int i = 0; i < k_act; ++i) t_tri(i, i) = alphas[static_cast<size_t>(i)];
    for (int i = 0; i + 1 < k_act && i < static_cast<int>(betas.size()); ++i) {
        t_tri(i, i + 1) = betas[static_cast<size_t>(i)];
        t_tri(i + 1, i) = betas[static_cast<size_t>(i)];
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(t_tri);
    const Eigen::VectorXd& ew = es.eigenvalues();
    const Eigen::MatrixXd& u_t = es.eigenvectors();

    double max_re = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < k_act; ++i) {
        max_re = std::max(max_re, std::real(-coeff * ew(i)));
    }
    Eigen::VectorXcd exp_shifted(k_act);
    for (int i = 0; i < k_act; ++i) {
        const cd_t z = -coeff * ew(i) - cd_t(max_re, 0.0);
        exp_shifted(i) = std::exp(z) * u_t(0, i);
    }
    Eigen::VectorXcd weights = u_t.cast<cd_t>() * exp_shifted;
    const double nrm_sub = weights.norm();
    weights /= nrm_sub;

    Eigen::VectorXcd out_v = q_mat.leftCols(k_act) * weights;
    const double out_nrm = out_v.norm();
    out_v /= out_nrm;

    vec_out.resize(dim);
    std::memcpy(vec_out.data(), out_v.data(), dim * sizeof(cd_t));
    return std::log(nrm0) + max_re + std::log(nrm_sub * out_nrm);
}

// Continuous Hauschild-Zaletel polar-ascent Renyi-2 ancilla disentangler (`hauschild_u4` / `hauschild_u1`)
// Operates in-place on `theta_mat` of shape `(cl * d * d) x (d * d * cr)` representing `(cl, pL, aL, pR, aR, cr)`.
inline bool apply_hauschild_disentangler_in_place(
    RowMatXcd& theta_mat,
    int cl,
    int d,
    int cr,
    const std::string& gauge,
    const std::vector<std::vector<int>>& u1_sectors,
    int n_iters
) {
    if (gauge == "none" || gauge == "standard" || gauge == "identity" || n_iters <= 0) {
        return false;
    }
    const int d2 = d * d;
    const int m_l = cl * d;
    const int m_r = d * cr;
    const int m_lr = m_l * m_r;

    const double tot_sq = theta_mat.squaredNorm();
    if (tot_sq <= 1.0e-30) return false;
    const double inv_nrm = 1.0 / std::sqrt(tot_sq);

    // Pack normalized `th_flat` of shape `(d2, m_l * m_r)` (RowMajor -> contiguous rows per ancilla pair `(aL, aR)`)
    // AND evaluate initial bipartite purity `p2_id` & von Neumann entropy `s1_id` across `(m_l * d) x (d * m_r)`.
    RowMatXcd th_flat(d2, m_lr);
    RowMatXcd base_cut(m_l * d, d * m_r);
    for (int l = 0; l < cl; ++l) {
        for (int pL = 0; pL < d; ++pL) {
            const int il = l * d + pL;
            for (int aL = 0; aL < d; ++aL) {
                const int row_th = il * d + aL;
                for (int pR = 0; pR < d; ++pR) {
                    for (int aR = 0; aR < d; ++aR) {
                        const int b_anc = aL * d + aR;
                        const cd_t* src = &theta_mat(row_th, (pR * d + aR) * cr);
                        cd_t* dst_f = &th_flat(b_anc, (il * d + pR) * cr);
                        cd_t* dst_c = &base_cut(il * d + aL, (aR * d + pR) * cr);
                        for (int r = 0; r < cr; ++r) {
                            const cd_t v = src[r] * inv_nrm;
                            dst_f[r] = v;
                            dst_c[r] = v;
                        }
                    }
                }
            }
        }
    }

    auto eval_p2_and_s1 = [](const RowMatXcd& cut_m) -> std::pair<double, double> {
        Eigen::MatrixXcd rho = (cut_m.rows() <= cut_m.cols())
                                   ? Eigen::MatrixXcd(cut_m * cut_m.adjoint())
                                   : Eigen::MatrixXcd(cut_m.adjoint() * cut_m);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(rho, Eigen::EigenvaluesOnly);
        const Eigen::VectorXd& ew = es.eigenvalues();
        double s_tot = 0.0;
        for (Eigen::Index i = 0; i < ew.size(); ++i) {
            if (ew(i) > 0.0) s_tot += ew(i);
        }
        double p2 = 0.0, s1 = 0.0;
        if (s_tot > 0.0) {
            for (Eigen::Index i = 0; i < ew.size(); ++i) {
                const double p = std::max(0.0, ew(i)) / s_tot;
                p2 += p * p;
                if (p > 1.0e-16) s1 -= p * std::log(p);
            }
        }
        return {p2, s1};
    };

    const auto [p2_id, s1_id] = eval_p2_and_s1(base_cut);
    if (p2_id >= 1.0 - 1.0e-13) return false;

    const bool block_u1 = (gauge == "hauschild_u1" && !u1_sectors.empty());
    auto project_u = [&](const RowMatXcd& env) -> RowMatXcd {
        if (!block_u1) return polar_unitary_small(env);
        RowMatXcd w_new = RowMatXcd::Zero(d2, d2);
        for (const auto& sec : u1_sectors) {
            const int s_len = static_cast<int>(sec.size());
            if (s_len == 1) {
                const int idx0 = sec[0];
                const cd_t val = env(idx0, idx0);
                const double a = std::abs(val);
                w_new(idx0, idx0) = (a > 1.0e-30) ? (val / a) : cd_t(1.0, 0.0);
            } else if (s_len > 1) {
                RowMatXcd sub(s_len, s_len);
                for (int r = 0; r < s_len; ++r) {
                    for (int c = 0; c < s_len; ++c) {
                        sub(r, c) = env(sec[static_cast<size_t>(r)], sec[static_cast<size_t>(c)]);
                    }
                }
                RowMatXcd pol = polar_unitary_small(sub);
                for (int r = 0; r < s_len; ++r) {
                    for (int c = 0; c < s_len; ++c) {
                        w_new(sec[static_cast<size_t>(r)], sec[static_cast<size_t>(c)]) = pol(r, c);
                    }
                }
            }
        }
        return w_new;
    };

    // Exact same 3 seeds as Python `_find_hauschild_ancilla_unitary`: Identity, SWAP twist (0.22), Givens (0.22)
    RowMatXcd swap_m = RowMatXcd::Zero(d2, d2);
    for (int a = 0; a < d; ++a) {
        for (int b = 0; b < d; ++b) swap_m(a * d + b, b * d + a) = cd_t(1.0, 0.0);
    }
    constexpr double kAng = 0.22;
    RowMatXcd u_twist = cd_t(std::cos(kAng), 0.0) * RowMatXcd::Identity(d2, d2) + cd_t(0.0, std::sin(kAng)) * swap_m;
    if (block_u1) u_twist = project_u(u_twist);
    RowMatXcd u_givens = RowMatXcd::Identity(d2, d2);
    const double ca = std::cos(kAng), sa = std::sin(kAng);
    for (int ap = 0; ap < d; ++ap) {
        for (int aq = ap + 1; aq < d; ++aq) {
            const int ipq = ap * d + aq, iqp = aq * d + ap;
            u_givens(ipq, ipq) = cd_t(ca, 0.0);
            u_givens(ipq, iqp) = cd_t(-sa, 0.0);
            u_givens(iqp, ipq) = cd_t(sa, 0.0);
            u_givens(iqp, iqp) = cd_t(ca, 0.0);
        }
    }
    if (block_u1) u_givens = project_u(u_givens);
    const std::array<RowMatXcd, 3> seeds = {RowMatXcd::Identity(d2, d2), u_twist, u_givens};

    auto flat_to_cut = [&](const RowMatXcd& fl, RowMatXcd& cut) {
        // fl(aL * d + aR, il * m_r + ir) -> cut(il * d + aL, aR * m_r + ir)
        for (int aL = 0; aL < d; ++aL) {
            for (int aR = 0; aR < d; ++aR) {
                const cd_t* row_fl = &fl(aL * d + aR, 0);
                for (int il = 0; il < m_l; ++il) {
                    std::memcpy(&cut(il * d + aL, aR * m_r), row_fl + static_cast<size_t>(il) * m_r,
                                static_cast<size_t>(m_r) * sizeof(cd_t));
                }
            }
        }
    };
    auto cut_to_flat = [&](const RowMatXcd& cut, RowMatXcd& fl) {
        for (int aL = 0; aL < d; ++aL) {
            for (int aR = 0; aR < d; ++aR) {
                cd_t* row_fl = &fl(aL * d + aR, 0);
                for (int il = 0; il < m_l; ++il) {
                    std::memcpy(row_fl + static_cast<size_t>(il) * m_r, &cut(il * d + aL, aR * m_r),
                                static_cast<size_t>(m_r) * sizeof(cd_t));
                }
            }
        }
    };

    double best_p2 = p2_id;
    RowMatXcd best_w = RowMatXcd::Identity(d2, d2);
    bool moved = false;

    RowMatXcd tilde_flat(d2, m_lr);
    RowMatXcd tilde_cut(m_l * d, d * m_r);
    RowMatXcd gamma_cut(m_l * d, d * m_r);
    RowMatXcd gamma_flat(d2, m_lr);

    for (const auto& w_seed : seeds) {
        RowMatXcd w_cur = w_seed;
        double prev_p2 = -1.0;
        for (int it = 0; it < n_iters; ++it) {
            tilde_flat.noalias() = w_cur * th_flat;
            flat_to_cut(tilde_flat, tilde_cut);
            double p2_now = 0.0;
            if (m_l <= m_r) {
                RowMatXcd rho_l = tilde_cut * tilde_cut.adjoint();
                p2_now = rho_l.squaredNorm();
                gamma_cut.noalias() = rho_l * tilde_cut;
            } else {
                RowMatXcd rho_r = tilde_cut.adjoint() * tilde_cut;
                p2_now = rho_r.squaredNorm();
                gamma_cut.noalias() = tilde_cut * rho_r;
            }
            cut_to_flat(gamma_cut, gamma_flat);
            RowMatXcd env = gamma_flat * th_flat.adjoint();
            w_cur = project_u(env);
            if (std::abs(p2_now - prev_p2) <= 1.0e-11) break;
            prev_p2 = p2_now;
        }
        tilde_flat.noalias() = w_cur * th_flat;
        flat_to_cut(tilde_flat, tilde_cut);
        const double p2_fin = (m_l <= m_r)
                                  ? (tilde_cut * tilde_cut.adjoint()).squaredNorm()
                                  : (tilde_cut.adjoint() * tilde_cut).squaredNorm();
        if (p2_fin > best_p2 + 1.0e-10) {
            bool accept = (p2_fin > p2_id + 1.0e-6);
            if (!accept) {
                const auto [dummy_p2, s1_fin] = eval_p2_and_s1(tilde_cut);
                (void)dummy_p2;
                accept = (s1_fin <= s1_id + 1.0e-7);
            }
            if (accept) {
                best_p2 = p2_fin;
                best_w = std::move(w_cur);
                moved = true;
            }
        }
    }

    if (!moved) return false;
    // Scale `th_flat` back by original norm and apply `best_w` in one `(d2 x d2) * (d2 x m_lr)` GEMM
    tilde_flat.noalias() = (std::sqrt(tot_sq) * best_w) * th_flat;
    for (int l = 0; l < cl; ++l) {
        for (int pL = 0; pL < d; ++pL) {
            const int il = l * d + pL;
            for (int aL = 0; aL < d; ++aL) {
                const int row_th = il * d + aL;
                for (int pR = 0; pR < d; ++pR) {
                    for (int aR = 0; aR < d; ++aR) {
                        const int b_anc = aL * d + aR;
                        const cd_t* src = &tilde_flat(b_anc, (il * d + pR) * cr);
                        std::memcpy(&theta_mat(row_th, (pR * d + aR) * cr), src, static_cast<size_t>(cr) * sizeof(cd_t));
                    }
                }
            }
        }
    }
    return true;
}

// Splits 2-site super-tensor `theta_mat` (cl * d^2, d^2 * cr) into A_L(cl, d, d, keep) and A_R(keep, d, d, cr),
// with optional U(1) charge-block-diagonal SVD (`q_phys - q_anc` or explicit `super_site_dq`).
inline void svd_split_super_two_site_cpp(
    const RowMatXcd& theta_mat,
    int cl,
    int d,
    int cr,
    int chi_max,
    bool right_dir,
    bool use_u1,
    const std::vector<int>& u1_site_charges,
    const std::vector<int>& q_left_bond,
    const std::vector<int>& q_right_bond,
    SuperSiteTensorCpp& a_l_out,
    SuperSiteTensorCpp& a_r_out,
    double& norm_factor_out,
    double& s_vn_out,
    std::vector<int>& q_mid_out,
    double svd_cutoff = 1.0e-13,
    double* discarded_weight_out = nullptr,
    const std::vector<int>* super_site_dq_opt = nullptr
) {
    const int d2 = d * d;
    const double raw_norm = theta_mat.norm();
    if (raw_norm <= 1.0e-30) {
        throw std::runtime_error("Purification state collapsed to zero norm in C++20 SVD.");
    }
    RowMatXcd mat = theta_mat / raw_norm;

    const bool has_custom_dq = (super_site_dq_opt != nullptr && static_cast<int>(super_site_dq_opt->size()) == d2);
    const bool do_block_u1 = (use_u1 && (!u1_site_charges.empty() || has_custom_dq) && !q_right_bond.empty() &&
                              (!q_left_bond.empty() || !right_dir));

    if (!do_block_u1) {
        RowMatXcd u_m, vh_m;
        Eigen::VectorXd sv;
        thin_svd_rowmat(mat, u_m, sv, vh_m);
        const double thresh = svd_cutoff * sv(0);
        int keep = 0;
        for (Eigen::Index i = 0; i < sv.size() && keep < chi_max; ++i) {
            if (sv(i) > thresh) ++keep;
        }
        keep = std::max(1, keep);
        if (keep < static_cast<int>(sv.size())) {
            int k_trim = keep;
            const int min_trim = std::max(1, chi_max / 2);
            while (k_trim > min_trim && sv(k_trim) > (1.0 - 1.0e-7) * sv(k_trim - 1)) {
                --k_trim;
            }
            if (sv(k_trim) <= (1.0 - 1.0e-7) * sv(k_trim - 1)) {
                keep = k_trim;
            }
        }
        Eigen::VectorXd s_k = sv.head(keep);
        const double s_norm = s_k.norm();
        if (discarded_weight_out != nullptr) {
            *discarded_weight_out = std::max(0.0, 1.0 - s_norm * s_norm);
        }
        s_k /= s_norm;

        double s_vn = 0.0;
        for (int i = 0; i < keep; ++i) {
            const double p = s_k(i) * s_k(i);
            if (p > 1.0e-16) s_vn -= p * std::log(p);
        }

        a_l_out = SuperSiteTensorCpp(cl, d, keep);
        a_r_out = SuperSiteTensorCpp(keep, d, cr);
        if (right_dir) {
            RowMatXcd u_k = u_m.leftCols(keep);
            RowMatXcd vr_k = s_k.cast<cd_t>().asDiagonal() * vh_m.topRows(keep);
            std::memcpy(a_l_out.data.data(), u_k.data(), a_l_out.data.size() * sizeof(cd_t));
            std::memcpy(a_r_out.data.data(), vr_k.data(), a_r_out.data.size() * sizeof(cd_t));
        } else {
            RowMatXcd ul_k = u_m.leftCols(keep) * s_k.cast<cd_t>().asDiagonal();
            RowMatXcd vh_k = vh_m.topRows(keep);
            std::memcpy(a_l_out.data.data(), ul_k.data(), a_l_out.data.size() * sizeof(cd_t));
            std::memcpy(a_r_out.data.data(), vh_k.data(), a_r_out.data.size() * sizeof(cd_t));
        }
        norm_factor_out = raw_norm * s_norm;
        s_vn_out = s_vn;
        q_mid_out.clear();
        return;
    }

    // Charge-block-diagonal U(1) SVD: super-site charge dq(p * d + a)
    std::vector<int> dq(static_cast<size_t>(d2));
    if (has_custom_dq) {
        dq = *super_site_dq_opt;
    } else {
        for (int p = 0; p < d; ++p) {
            for (int a = 0; a < d; ++a) {
                dq[static_cast<size_t>(p * d + a)] = u1_site_charges[static_cast<size_t>(p)] - u1_site_charges[static_cast<size_t>(a)];
            }
        }
    }
    const int n_rows = cl * d2;
    const int n_cols = d2 * cr;
    std::map<int, std::vector<int>> rows_by_q, cols_by_q;
    const bool has_left_q = !q_left_bond.empty();
    if (has_left_q) {
        for (int l = 0; l < cl; ++l) {
            for (int pa = 0; pa < d2; ++pa) {
                rows_by_q[q_left_bond[static_cast<size_t>(l)] + dq[static_cast<size_t>(pa)]].push_back(l * d2 + pa);
            }
        }
    }
    for (int pa = 0; pa < d2; ++pa) {
        for (int r = 0; r < cr; ++r) {
            cols_by_q[q_right_bond[static_cast<size_t>(r)] - dq[static_cast<size_t>(pa)]].push_back(pa * cr + r);
        }
    }

    struct ModeEntry {
        double sv;
        int q;
        int blk_id;
        int col_in_blk;
    };
    struct BlockSvdData {
        std::vector<int> r_idx;
        std::vector<int> c_idx;
        RowMatXcd u_b;
        RowMatXcd vh_b;
    };
    std::vector<BlockSvdData> blocks;
    std::vector<ModeEntry> modes;
    double max_sv = 0.0;
    std::vector<int> all_rows;
    if (!has_left_q) {
        all_rows.resize(static_cast<size_t>(n_rows));
        for (int r = 0; r < n_rows; ++r) all_rows[static_cast<size_t>(r)] = r;
    }

    for (const auto& [q_val, c_idx] : cols_by_q) {
        const std::vector<int>* r_ptr = &all_rows;
        if (has_left_q) {
            auto it_r = rows_by_q.find(q_val);
            if (it_r == rows_by_q.end()) continue;
            r_ptr = &it_r->second;
        }
        const auto& r_idx = *r_ptr;
        RowMatXcd sub(static_cast<Eigen::Index>(r_idx.size()), static_cast<Eigen::Index>(c_idx.size()));
        for (size_t ri = 0; ri < r_idx.size(); ++ri) {
            for (size_t ci = 0; ci < c_idx.size(); ++ci) {
                sub(static_cast<Eigen::Index>(ri), static_cast<Eigen::Index>(ci)) = mat(r_idx[ri], c_idx[ci]);
            }
        }
        if (sub.squaredNorm() <= 1.0e-32) continue;
        RowMatXcd u_b, vh_b;
        Eigen::VectorXd sv_b;
        thin_svd_rowmat(sub, u_b, sv_b, vh_b);
        max_sv = std::max(max_sv, sv_b(0));
        const int bid = static_cast<int>(blocks.size());
        for (Eigen::Index k = 0; k < sv_b.size(); ++k) {
            modes.push_back({sv_b(k), q_val, bid, static_cast<int>(k)});
        }
        blocks.push_back({r_idx, c_idx, std::move(u_b), std::move(vh_b)});
    }

    if (modes.empty()) {
        // Fallback to dense if numerical symmetry broken
        svd_split_super_two_site_cpp(
            theta_mat, cl, d, cr, chi_max, right_dir, false, {}, {}, {},
            a_l_out, a_r_out, norm_factor_out, s_vn_out, q_mid_out, svd_cutoff, discarded_weight_out
        );
        q_mid_out.assign(static_cast<size_t>(a_l_out.cr), 0);
        return;
    }

    std::sort(modes.begin(), modes.end(), [](const ModeEntry& a, const ModeEntry& b) { return a.sv > b.sv; });
    const double thresh = svd_cutoff * max_sv;
    int keep = 0;
    for (size_t i = 0; i < modes.size() && keep < chi_max; ++i) {
        if (modes[i].sv > thresh) ++keep;
    }
    keep = std::max(1, keep);
    if (keep < static_cast<int>(modes.size())) {
        int k_trim = keep;
        const int min_trim = std::max(1, chi_max / 2);
        while (k_trim > min_trim && modes[static_cast<size_t>(k_trim)].sv > (1.0 - 1.0e-7) * modes[static_cast<size_t>(k_trim - 1)].sv) {
            --k_trim;
        }
        if (modes[static_cast<size_t>(k_trim)].sv <= (1.0 - 1.0e-7) * modes[static_cast<size_t>(k_trim - 1)].sv) {
            keep = k_trim;
        }
    }

    Eigen::VectorXd s_k(keep);
    q_mid_out.resize(static_cast<size_t>(keep));
    RowMatXcd u_full = RowMatXcd::Zero(n_rows, keep);
    RowMatXcd vh_full = RowMatXcd::Zero(keep, n_cols);
    for (int m = 0; m < keep; ++m) {
        const auto& md = modes[static_cast<size_t>(m)];
        s_k(m) = md.sv;
        q_mid_out[static_cast<size_t>(m)] = md.q;
        const auto& blk = blocks[static_cast<size_t>(md.blk_id)];
        for (size_t ri = 0; ri < blk.r_idx.size(); ++ri) {
            u_full(blk.r_idx[ri], m) = blk.u_b(static_cast<Eigen::Index>(ri), md.col_in_blk);
        }
        for (size_t ci = 0; ci < blk.c_idx.size(); ++ci) {
            vh_full(m, blk.c_idx[ci]) = blk.vh_b(md.col_in_blk, static_cast<Eigen::Index>(ci));
        }
    }

    const double s_norm = s_k.norm();
    if (discarded_weight_out != nullptr) {
        *discarded_weight_out = std::max(0.0, 1.0 - s_norm * s_norm);
    }
    s_k /= s_norm;
    double s_vn = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double p = s_k(i) * s_k(i);
        if (p > 1.0e-16) s_vn -= p * std::log(p);
    }

    a_l_out = SuperSiteTensorCpp(cl, d, keep);
    a_r_out = SuperSiteTensorCpp(keep, d, cr);
    if (right_dir) {
        RowMatXcd vr_k = s_k.cast<cd_t>().asDiagonal() * vh_full;
        std::memcpy(a_l_out.data.data(), u_full.data(), a_l_out.data.size() * sizeof(cd_t));
        std::memcpy(a_r_out.data.data(), vr_k.data(), a_r_out.data.size() * sizeof(cd_t));
    } else {
        RowMatXcd ul_k = u_full * s_k.cast<cd_t>().asDiagonal();
        std::memcpy(a_l_out.data.data(), ul_k.data(), a_l_out.data.size() * sizeof(cd_t));
        std::memcpy(a_r_out.data.data(), vh_full.data(), a_r_out.data.size() * sizeof(cd_t));
    }
    norm_factor_out = raw_norm * s_norm;
    s_vn_out = s_vn;
}

// Applies a physical 2-site gate g_phys(d^2 x d^2) [and optional ancilla gate g_anc(d^2 x d^2)]
// to theta_mat(cl * d^2, d^2 * cr) representing (cl, pL, aL, pR, aR, cr).
inline void apply_two_site_gate_super(
    const RowMatXcd& g_phys,
    const RowMatXcd* g_anc_opt,
    const RowMatXcd& theta_in,
    int cl,
    int d,
    int cr,
    RowMatXcd& theta_out
) {
    const int d2 = d * d;
    theta_out = RowMatXcd::Zero(cl * d2, d2 * cr);

    // 1. Apply g_phys[(pL', pR'), (pL, pR)] on physical indices (pL, pR)
    RowMatXcd tmp = (g_anc_opt != nullptr) ? RowMatXcd::Zero(cl * d2, d2 * cr) : RowMatXcd();
    RowMatXcd& dst1 = (g_anc_opt != nullptr) ? tmp : theta_out;
    if (g_anc_opt == nullptr) dst1.setZero();

    for (int pLp = 0; pLp < d; ++pLp) {
        for (int pRp = 0; pRp < d; ++pRp) {
            const int row_g = pLp * d + pRp;
            for (int pL = 0; pL < d; ++pL) {
                for (int pR = 0; pR < d; ++pR) {
                    const cd_t g_val = g_phys(row_g, pL * d + pR);
                    if (std::norm(g_val) <= 1.0e-32) continue;
                    for (int l = 0; l < cl; ++l) {
                        for (int aL = 0; aL < d; ++aL) {
                            const int r_out = (l * d + pLp) * d + aL;
                            const int r_in = (l * d + pL) * d + aL;
                            for (int aR = 0; aR < d; ++aR) {
                                dst1.block(r_out, (pRp * d + aR) * cr, 1, cr).noalias() +=
                                    g_val * theta_in.block(r_in, (pR * d + aR) * cr, 1, cr);
                            }
                        }
                    }
                }
            }
        }
    }

    if (g_anc_opt == nullptr) return;

    // 2. Apply g_anc[(aL', aR'), (aL, aR)] on ancilla indices (aL, aR) (for Barthel real-time TEBD!)
    const RowMatXcd& ga = *g_anc_opt;
    for (int aLp = 0; aLp < d; ++aLp) {
        for (int aRp = 0; aRp < d; ++aRp) {
            const int row_ga = aLp * d + aRp;
            for (int aL = 0; aL < d; ++aL) {
                for (int aR = 0; aR < d; ++aR) {
                    const cd_t ga_val = ga(row_ga, aL * d + aR);
                    if (std::norm(ga_val) <= 1.0e-32) continue;
                    for (int l = 0; l < cl; ++l) {
                        for (int pL = 0; pL < d; ++pL) {
                            const int r_out = (l * d + pL) * d + aLp;
                            const int r_in = (l * d + pL) * d + aL;
                            for (int pR = 0; pR < d; ++pR) {
                                theta_out.block(r_out, (pR * d + aRp) * cr, 1, cr).noalias() +=
                                    ga_val * tmp.block(r_in, (pR * d + aR) * cr, 1, cr);
                            }
                        }
                    }
                }
            }
        }
    }
}

// --- Super-Site Physical (or Ancilla) MPO Environments & Effective Hamiltonians ---

// Sparse-MPO left environment step (`0-ULP` thread-count invariant across `kl` chunks).
inline Env3TensorCpp update_left_super_env_sparse(
    const Env3TensorCpp& l_env,
    const SuperSiteTensorCpp& a_site,
    const SparseMpoSiteCpp& sp_mpo,
    bool on_ancilla = false
) {
    const int bl = a_site.cl, d = a_site.d, br = a_site.cr;
    const int wl = sp_mpo.wl, wr = sp_mpo.wr;
    const int kl = l_env.d2;
    if (!on_ancilla && sp_mpo.use_dense()) {
        // Ket side first: t1(b, u; pi, a, k_r) = sum_k L(b, u, k) A(k, pi, a, k_r); then the MPO by GEMM,
        // t2(b, po, a; v, k_r); then the bra: out(b_r, v, k_r) = sum_{b, po, a} conj(A(b, po, a, b_r)) t2.
        Eigen::Map<const RowMatXcd> l_bk(l_env.data.data(), bl * wl, kl);
        Eigen::Map<const RowMatXcd> a_ket(a_site.data.data(), kl, d * d * br);
        RowMatXcd t1_ket = l_bk * a_ket;  // (bl * wl) x (d * d * br)
        RowMatXcd t2_ket(bl * d * d, wr * br);
        apply_mpo_site_phys_dense(sp_mpo, t1_ket.data(), bl, br, t2_ket.data());
        Env3TensorCpp out(br, wr, br);
        Eigen::Map<const RowMatXcd> a_bra(a_site.data.data(), bl * d * d, br);
        Eigen::Map<RowMatXcd> out_mat(out.data.data(), br, wr * br);
        out_mat.noalias() = a_bra.adjoint() * t2_ket;
        return out;
    }
    Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), bl, wl * kl);
    Eigen::Map<const RowMatXcd> a_mat(a_site.data.data(), bl, d * d * br);
    RowMatXcd t1_mat = l_mat.transpose() * a_mat.conjugate();  // (wl * kl) x (d * d * br)

    Env3TensorCpp out(br, wr, br, cd_t(0.0, 0.0));
    RowMatXcd t2_mat = RowMatXcd::Zero(kl * d * d, br * wr);
    const int64_t work = static_cast<int64_t>(sp_mpo.entries.size()) * kl * d * br;
    parallel_for_persistent_chunks(
        static_cast<size_t>(kl), 8, work, 2097152,
        [&](size_t k_lo, size_t k_hi, size_t, size_t) {
            if (!on_ancilla) {
                for (const auto& e : sp_mpo.entries) {
                    for (int k = static_cast<int>(k_lo); k < static_cast<int>(k_hi); ++k) {
                        const cd_t* t1_row = &t1_mat(e.u * kl + k, e.po * d * br);
                        for (int a = 0; a < d; ++a) {
                            const int r2 = (k * d + e.pi) * d + a;
                            const cd_t* src = t1_row + a * br;
                            for (int b_r = 0; b_r < br; ++b_r) {
                                t2_mat(r2, b_r * wr + e.v) += e.val * src[b_r];
                            }
                        }
                    }
                }
            } else {
                for (const auto& e : sp_mpo.entries) {
                    for (int k = static_cast<int>(k_lo); k < static_cast<int>(k_hi); ++k) {
                        for (int p = 0; p < d; ++p) {
                            const int r2 = (k * d + p) * d + e.pi;
                            const cd_t* src = &t1_mat(e.u * kl + k, (p * d + e.po) * br);
                            for (int b_r = 0; b_r < br; ++b_r) {
                                t2_mat(r2, b_r * wr + e.v) += e.val * src[b_r];
                            }
                        }
                    }
                }
            }
        }
    );
    Eigen::Map<const RowMatXcd> ak_mat(a_site.data.data(), kl * d * d, br);
    Eigen::Map<RowMatXcd> out_mat(out.data.data(), br * wr, br);
    out_mat.noalias() = t2_mat.transpose() * ak_mat;
    return out;
}

inline Env3TensorCpp update_left_super_env(
    const Env3TensorCpp& l_env,
    const SuperSiteTensorCpp& a_site,
    const MpoSiteTensorCpp& w_mpo,
    bool on_ancilla = false
) {
    return update_left_super_env_sparse(l_env, a_site, SparseMpoSiteCpp::from_dense(w_mpo), on_ancilla);
}

// Sparse-MPO right environment step (`0-ULP` thread-count invariant across `bl` chunks).
inline Env3TensorCpp update_right_super_env_sparse(
    const Env3TensorCpp& r_env,
    const SuperSiteTensorCpp& a_site,
    const SparseMpoSiteCpp& sp_mpo,
    bool on_ancilla = false
) {
    const int bl = a_site.cl, d = a_site.d, br = a_site.cr;
    const int wl = sp_mpo.wl, wr = sp_mpo.wr;
    const int kr = r_env.d2;
    Eigen::Map<const RowMatXcd> a_mat(a_site.data.data(), bl * d * d, br);
    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), br, wr * kr);
    RowMatXcd t1_mat = a_mat.conjugate() * r_mat;  // (bl * d * d) x (wr * kr)

    RowMatXcd t2_mat(bl * wl, d * d * kr);
    if (!on_ancilla && sp_mpo.use_dense()) {
        apply_mpo_site_phys_dense_transposed(sp_mpo, t1_mat.data(), bl, kr, t2_mat.data());
    } else {
        t2_mat.setZero();
        const int64_t work = static_cast<int64_t>(sp_mpo.entries.size()) * bl * d * kr;
        parallel_for_persistent_chunks(
            static_cast<size_t>(bl), 8, work, 2097152,
            [&](size_t b_lo, size_t b_hi, size_t, size_t) {
                if (!on_ancilla) {
                    for (const auto& e : sp_mpo.entries) {
                        for (int b_l = static_cast<int>(b_lo); b_l < static_cast<int>(b_hi); ++b_l) {
                            const int r_out = b_l * wl + e.u;
                            for (int a = 0; a < d; ++a) {
                                t2_mat.block(r_out, (e.pi * d + a) * kr, 1, kr).noalias() +=
                                    e.val * t1_mat.block((b_l * d + e.po) * d + a, e.v * kr, 1, kr);
                            }
                        }
                    }
                } else {
                    for (const auto& e : sp_mpo.entries) {
                        for (int b_l = static_cast<int>(b_lo); b_l < static_cast<int>(b_hi); ++b_l) {
                            const int r_out = b_l * wl + e.u;
                            for (int p = 0; p < d; ++p) {
                                t2_mat.block(r_out, (p * d + e.pi) * kr, 1, kr).noalias() +=
                                    e.val * t1_mat.block((b_l * d + p) * d + e.po, e.v * kr, 1, kr);
                            }
                        }
                    }
                }
            }
        );
    }
    Env3TensorCpp out(bl, wl, bl, cd_t(0.0, 0.0));
    Eigen::Map<const RowMatXcd> ak_mat(a_site.data.data(), bl, d * d * kr);
    Eigen::Map<RowMatXcd> out_mat(out.data.data(), bl * wl, bl);
    out_mat.noalias() = t2_mat * ak_mat.transpose();
    return out;
}

inline Env3TensorCpp update_right_super_env(
    const Env3TensorCpp& r_env,
    const SuperSiteTensorCpp& a_site,
    const MpoSiteTensorCpp& w_mpo,
    bool on_ancilla = false
) {
    return update_right_super_env_sparse(r_env, a_site, SparseMpoSiteCpp::from_dense(w_mpo), on_ancilla);
}

// Left bond indices per block in the dense H_eff kernels.  The blocks are fixed, so each output row goes
// through the same GEMM shapes whatever the thread count; 4 keeps the last GEMM (4 d^2 or 4 d^4 rows) from
// becoming a tiny one at small d and still leaves enough blocks to spread over the workers.
constexpr int kDenseHeffBondBlock = 4;

// Dense-MPO two-site H_eff (physical leg), computed independently for each block of left bond indices:
//   t1 = L(block, :, :) theta, the W_L GEMM per bl, the W_R GEMM per (bl, pL, aL), out(block) += scale t3 R^T.
// Nothing of size cl * ... is materialised and all four products run in the worker chunks.
inline void accumulate_two_site_super_heff_dense(
    const Env3TensorCpp& l_env,
    const SparseMpoSiteCpp& sp_l,
    const SparseMpoSiteCpp& sp_r,
    const Env3TensorCpp& r_env,
    const std::vector<cd_t>& theta_in,
    int cl,
    int d,
    int cr,
    double scale,
    std::vector<cd_t>& out_vec
) {
    const int d2 = d * d, d4 = d2 * d2;
    const int wl = sp_l.wl, wm = sp_l.wr, wr = sp_r.wr;
    const int nblk = (cl + kDenseHeffBondBlock - 1) / kDenseHeffBondBlock;
    Eigen::Map<const RowMatXcd> th_mat(theta_in.data(), cl, d4 * cr);
    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), cr, wr * cr);
    const int64_t work = static_cast<int64_t>(cl) *
        (static_cast<int64_t>(wl) * cl * d4 * cr + sp_l.wd.rows() * sp_l.wd.cols() * d * d2 * cr +
         static_cast<int64_t>(d2) * sp_r.wd.rows() * sp_r.wd.cols() * d * cr + static_cast<int64_t>(d4) * wr * cr * cr);
    parallel_for_persistent_chunks(
        static_cast<size_t>(nblk), 1, work, 2097152,
        [&](size_t k_lo, size_t k_hi, size_t, size_t) {
            const int nb_max = kDenseHeffBondBlock;
            RowMatXcd t1(nb_max * wl, d4 * cr), y1(d * wm, d * d2 * cr), t2(d2 * wm, d2 * cr);
            RowMatXcd y2(d * wr, d * cr), t3(nb_max * d4, wr * cr);
            for (size_t kb = k_lo; kb < k_hi; ++kb) {
                const int b0 = static_cast<int>(kb) * kDenseHeffBondBlock;
                const int nb = std::min(kDenseHeffBondBlock, cl - b0);
                Eigen::Map<const RowMatXcd> l_blk(l_env.data.data() + static_cast<size_t>(b0) * wl * cl, nb * wl, cl);
                t1.topRows(nb * wl).noalias() = l_blk * th_mat;  // (bl, u; pL', aL, pR', aR, kr)
                for (int i = 0; i < nb; ++i) {
                    Eigen::Map<const RowMatXcd> t1v(t1.data() + static_cast<size_t>(i) * wl * d4 * cr, wl * d, d * d2 * cr);
                    y1.noalias() = sp_l.wd * t1v;  // (pL, v; aL, pR', aR, kr)
                    for (int po = 0; po < d; ++po) {
                        for (int a = 0; a < d; ++a) {
                            for (int v = 0; v < wm; ++v) {
                                std::memcpy(&t2((po * d + a) * wm + v, 0), &y1(po * wm + v, a * d2 * cr),
                                            static_cast<size_t>(d2) * cr * sizeof(cd_t));
                            }
                        }
                    }
                    for (int q = 0; q < d2; ++q) {  // q = (pL, aL)
                        Eigen::Map<const RowMatXcd> b(t2.data() + static_cast<size_t>(q) * wm * d2 * cr, wm * d, d * cr);
                        y2.noalias() = sp_r.wd * b;  // (pR, w; aR, kr)
                        for (int po = 0; po < d; ++po) {
                            for (int a = 0; a < d; ++a) {
                                for (int v = 0; v < wr; ++v) {
                                    std::memcpy(&t3((i * d2 + q) * d2 + po * d + a, v * cr), &y2(po * wr + v, a * cr),
                                                static_cast<size_t>(cr) * sizeof(cd_t));
                                }
                            }
                        }
                    }
                }
                Eigen::Map<RowMatXcd> out_blk(out_vec.data() + static_cast<size_t>(b0) * d4 * cr, nb * d4, cr);
                out_blk.noalias() += scale * (t3.topRows(nb * d4) * r_mat.transpose());
            }
        }
    );
}

// Dense-MPO one-site H_eff (physical leg), per block of left bond indices as in the two-site version.
inline void accumulate_one_site_super_heff_dense(
    const Env3TensorCpp& l_env,
    const SparseMpoSiteCpp& sp_c,
    const Env3TensorCpp& r_env,
    const std::vector<cd_t>& c_in,
    int cl,
    int d,
    int cr,
    double scale,
    std::vector<cd_t>& out_vec
) {
    const int d2 = d * d;
    const int wl = sp_c.wl, wr = sp_c.wr;
    const int nblk = (cl + kDenseHeffBondBlock - 1) / kDenseHeffBondBlock;
    Eigen::Map<const RowMatXcd> c_mat(c_in.data(), cl, d2 * cr);
    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), cr, wr * cr);
    const int64_t work = static_cast<int64_t>(cl) *
        (static_cast<int64_t>(wl) * cl * d2 * cr + sp_c.wd.rows() * sp_c.wd.cols() * d * cr +
         static_cast<int64_t>(d2) * wr * cr * cr);
    parallel_for_persistent_chunks(
        static_cast<size_t>(nblk), 1, work, 2097152,
        [&](size_t k_lo, size_t k_hi, size_t, size_t) {
            const int nb_max = kDenseHeffBondBlock;
            RowMatXcd t1(nb_max * wl, d2 * cr), y(d * wr, d * cr), t2(nb_max * d2, wr * cr);
            for (size_t kb = k_lo; kb < k_hi; ++kb) {
                const int b0 = static_cast<int>(kb) * kDenseHeffBondBlock;
                const int nb = std::min(kDenseHeffBondBlock, cl - b0);
                Eigen::Map<const RowMatXcd> l_blk(l_env.data.data() + static_cast<size_t>(b0) * wl * cl, nb * wl, cl);
                t1.topRows(nb * wl).noalias() = l_blk * c_mat;  // (bl, u; p', a, kr)
                for (int i = 0; i < nb; ++i) {
                    Eigen::Map<const RowMatXcd> t1v(t1.data() + static_cast<size_t>(i) * wl * d2 * cr, wl * d, d * cr);
                    y.noalias() = sp_c.wd * t1v;  // (p, v; a, kr)
                    for (int po = 0; po < d; ++po) {
                        for (int a = 0; a < d; ++a) {
                            for (int v = 0; v < wr; ++v) {
                                std::memcpy(&t2(i * d2 + po * d + a, v * cr), &y(po * wr + v, a * cr),
                                            static_cast<size_t>(cr) * sizeof(cd_t));
                            }
                        }
                    }
                }
                Eigen::Map<RowMatXcd> out_blk(out_vec.data() + static_cast<size_t>(b0) * d2 * cr, nb * d2, cr);
                out_blk.noalias() += scale * (t2.topRows(nb * d2) * r_mat.transpose());
            }
        }
    );
}

// Accumulates `scale * H_eff_2site(theta)` into `out_vec` using pre-indexed sparse MPOs
// and `0-ULP` thread-count-invariant row-disjoint chunk parallelism.
inline void accumulate_two_site_super_heff_sparse(
    const Env3TensorCpp& l_env,
    const SparseMpoSiteCpp& sp_l,
    const SparseMpoSiteCpp& sp_r,
    const Env3TensorCpp& r_env,
    const std::vector<cd_t>& theta_in,
    int cl,
    int d,
    int cr,
    bool on_ancilla,
    double scale,
    std::vector<cd_t>& out_vec
) {
    if (!on_ancilla && sp_l.use_dense() && sp_r.use_dense()) {
        accumulate_two_site_super_heff_dense(l_env, sp_l, sp_r, r_env, theta_in, cl, d, cr, scale, out_vec);
        return;
    }
    const int d2 = d * d;
    const int wl = sp_l.wl, wm = sp_l.wr, wr = sp_r.wr;
    Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), cl * wl, cl);
    Eigen::Map<const RowMatXcd> th_mat(theta_in.data(), cl, d2 * d2 * cr);
    RowMatXcd t1_mat = l_mat * th_mat;  // (cl * wl) x (d^4 * cr)

    RowMatXcd t2_mat = RowMatXcd::Zero(cl * d2 * wm, d2 * cr);
    const int64_t work2 = static_cast<int64_t>(sp_l.entries.size()) * cl * d * d2 * cr;
    parallel_for_persistent_chunks(
        static_cast<size_t>(cl), 4, work2, 2097152,
        [&](size_t bl_lo, size_t bl_hi, size_t, size_t) {
            if (!on_ancilla) {
                for (const auto& e : sp_l.entries) {
                    for (int bl = static_cast<int>(bl_lo); bl < static_cast<int>(bl_hi); ++bl) {
                        const int r1 = bl * wl + e.u;
                        for (int aL = 0; aL < d; ++aL) {
                            const int r2 = ((bl * d + e.po) * d + aL) * wm + e.v;
                            t2_mat.row(r2).noalias() +=
                                e.val * t1_mat.block(r1, ((e.pi * d + aL) * d2) * cr, 1, d2 * cr);
                        }
                    }
                }
            } else {
                for (const auto& e : sp_l.entries) {
                    for (int bl = static_cast<int>(bl_lo); bl < static_cast<int>(bl_hi); ++bl) {
                        const int r1 = bl * wl + e.u;
                        for (int pL = 0; pL < d; ++pL) {
                            const int r2 = ((bl * d + pL) * d + e.po) * wm + e.v;
                            t2_mat.row(r2).noalias() +=
                                e.val * t1_mat.block(r1, ((pL * d + e.pi) * d2) * cr, 1, d2 * cr);
                        }
                    }
                }
            }
        }
    );

    RowMatXcd t3_mat = RowMatXcd::Zero(cl * d2 * d2, wr * cr);
    const int n_bla = cl * d2;
    const int64_t work3 = static_cast<int64_t>(sp_r.entries.size()) * n_bla * d * cr;
    parallel_for_persistent_chunks(
        static_cast<size_t>(n_bla), 8, work3, 2097152,
        [&](size_t bla_lo, size_t bla_hi, size_t, size_t) {
            if (!on_ancilla) {
                for (const auto& e : sp_r.entries) {
                    for (int bla = static_cast<int>(bla_lo); bla < static_cast<int>(bla_hi); ++bla) {
                        const int r2 = bla * wm + e.u;
                        for (int aR = 0; aR < d; ++aR) {
                            const int r3 = bla * d2 + (e.po * d + aR);
                            t3_mat.block(r3, e.v * cr, 1, cr).noalias() +=
                                e.val * t2_mat.block(r2, (e.pi * d + aR) * cr, 1, cr);
                        }
                    }
                }
            } else {
                for (const auto& e : sp_r.entries) {
                    for (int bla = static_cast<int>(bla_lo); bla < static_cast<int>(bla_hi); ++bla) {
                        const int r2 = bla * wm + e.u;
                        for (int pR = 0; pR < d; ++pR) {
                            const int r3 = bla * d2 + (pR * d + e.po);
                            t3_mat.block(r3, e.v * cr, 1, cr).noalias() +=
                                e.val * t2_mat.block(r2, (pR * d + e.pi) * cr, 1, cr);
                        }
                    }
                }
            }
        }
    );

    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), cr, wr * cr);
    Eigen::Map<RowMatXcd> out_mat(out_vec.data(), cl * d2 * d2, cr);
    out_mat.noalias() += scale * (t3_mat * r_mat.transpose());
}

// Accumulates `scale * H_eff_1site(c_4)` into `out_vec` using pre-indexed sparse MPO (`0-ULP` invariant).
inline void accumulate_one_site_super_heff_sparse(
    const Env3TensorCpp& l_env,
    const SparseMpoSiteCpp& sp_c,
    const Env3TensorCpp& r_env,
    const std::vector<cd_t>& c_in,
    int cl,
    int d,
    int cr,
    bool on_ancilla,
    double scale,
    std::vector<cd_t>& out_vec
) {
    if (!on_ancilla && sp_c.use_dense()) {
        accumulate_one_site_super_heff_dense(l_env, sp_c, r_env, c_in, cl, d, cr, scale, out_vec);
        return;
    }
    const int d2 = d * d;
    const int wl = sp_c.wl, wr = sp_c.wr;
    Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), cl * wl, cl);
    Eigen::Map<const RowMatXcd> c_mat(c_in.data(), cl, d2 * cr);
    RowMatXcd t1_mat = l_mat * c_mat;  // (cl * wl) x (d2 * cr)

    RowMatXcd t2_mat = RowMatXcd::Zero(cl * d2, wr * cr);
    const int64_t work = static_cast<int64_t>(sp_c.entries.size()) * cl * d * cr;
    parallel_for_persistent_chunks(
        static_cast<size_t>(cl), 8, work, 2097152,
        [&](size_t bl_lo, size_t bl_hi, size_t, size_t) {
            if (!on_ancilla) {
                for (const auto& e : sp_c.entries) {
                    for (int bl = static_cast<int>(bl_lo); bl < static_cast<int>(bl_hi); ++bl) {
                        const int r1 = bl * wl + e.u;
                        for (int a = 0; a < d; ++a) {
                            const int r2 = (bl * d + e.po) * d + a;
                            t2_mat.block(r2, e.v * cr, 1, cr).noalias() +=
                                e.val * t1_mat.block(r1, (e.pi * d + a) * cr, 1, cr);
                        }
                    }
                }
            } else {
                for (const auto& e : sp_c.entries) {
                    for (int bl = static_cast<int>(bl_lo); bl < static_cast<int>(bl_hi); ++bl) {
                        const int r1 = bl * wl + e.u;
                        for (int p = 0; p < d; ++p) {
                            const int r2 = (bl * d + p) * d + e.po;
                            t2_mat.block(r2, e.v * cr, 1, cr).noalias() +=
                                e.val * t1_mat.block(r1, (p * d + e.pi) * cr, 1, cr);
                        }
                    }
                }
            }
        }
    );

    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), cr, wr * cr);
    Eigen::Map<RowMatXcd> out_mat(out_vec.data(), cl * d2, cr);
    out_mat.noalias() += scale * (t2_mat * r_mat.transpose());
}

// Accumulates `scale * H_eff_0site(C)` into `out_vec` for 0-site bond matrix `C(cl, cr)`
// in pure BLAS3 GEMMs with zero reshape copies:
//   (H_eff_0 C)(bl, br) = sum_{w, kl, kr} L(bl, w, kl) * C(kl, kr) * R(br, w, kr).
inline void accumulate_zero_site_super_heff(
    const Env3TensorCpp& l_env,
    const Env3TensorCpp& r_env,
    const std::vector<cd_t>& c_in,
    int cl,
    int cr,
    double scale,
    std::vector<cd_t>& out_vec
) {
    const int wm = l_env.d1;
    Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), cl * wm, cl);
    Eigen::Map<const RowMatXcd> c_mat(c_in.data(), cl, cr);
    RowMatXcd t1 = l_mat * c_mat;  // (cl * wm) x cr -> contiguous layout IS (cl) x (wm * cr)!
    Eigen::Map<const RowMatXcd> t1_flat(t1.data(), cl, wm * cr);
    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), cr, wm * cr);
    Eigen::Map<RowMatXcd> out_mat(out_vec.data(), cl, cr);
    out_mat.noalias() += scale * (t1_flat * r_mat.transpose());
}

// Zaletel W^I(-alpha) MPO constructor matching Python `_build_zaletel_w1_propagator_mpo`
inline std::vector<MpoSiteTensorCpp> build_zaletel_w1_mpo_cpp(
    const std::vector<MpoSiteTensorCpp>& mpo,
    cd_t alpha
) {
    const int n = static_cast<int>(mpo.size());
    const cd_t rt_a = std::sqrt(alpha);
    std::vector<MpoSiteTensorCpp> out;
    out.reserve(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        const auto& w = mpo[static_cast<size_t>(k)];
        const int dl = w.wl, d = w.d, dr = w.wr;
        if (k == 0) {
            const int b_out = std::max(1, dr - 1);
            MpoSiteTensorCpp wp(1, d, b_out, cd_t(0.0, 0.0));
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) {
                    wp.at(0, po, pi, 0) = (po == pi ? cd_t(1.0, 0.0) : cd_t(0.0, 0.0)) - alpha * w.at(0, po, pi, 0);
                }
            }
            if (dr > 2) {
                for (int po = 0; po < d; ++po) {
                    for (int pi = 0; pi < d; ++pi) {
                        for (int c = 1; c < dr - 1; ++c) {
                            wp.at(0, po, pi, c) = -rt_a * w.at(0, po, pi, c);
                        }
                    }
                }
            }
            out.push_back(std::move(wp));
        } else if (k == n - 1) {
            const int b_in = std::max(1, dl - 1);
            MpoSiteTensorCpp wp(b_in, d, 1, cd_t(0.0, 0.0));
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) {
                    wp.at(0, po, pi, 0) = (po == pi ? cd_t(1.0, 0.0) : cd_t(0.0, 0.0)) - alpha * w.at(dl - 1, po, pi, 0);
                }
            }
            if (dl > 2) {
                for (int r = 1; r < dl - 1; ++r) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) {
                            wp.at(r, po, pi, 0) = rt_a * w.at(r, po, pi, 0);
                        }
                    }
                }
            }
            out.push_back(std::move(wp));
        } else {
            const int b_in = std::max(1, dl - 1);
            const int b_out = std::max(1, dr - 1);
            MpoSiteTensorCpp wp(b_in, d, b_out, cd_t(0.0, 0.0));
            const int s_row = dl - 1;
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) {
                    wp.at(0, po, pi, 0) = (po == pi ? cd_t(1.0, 0.0) : cd_t(0.0, 0.0)) - alpha * w.at(s_row, po, pi, 0);
                }
            }
            if (dr > 2) {
                for (int po = 0; po < d; ++po) {
                    for (int pi = 0; pi < d; ++pi) {
                        for (int c = 1; c < dr - 1; ++c) wp.at(0, po, pi, c) = -rt_a * w.at(s_row, po, pi, c);
                    }
                }
            }
            if (dl > 2) {
                for (int r = 1; r < dl - 1; ++r) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) wp.at(r, po, pi, 0) = rt_a * w.at(r, po, pi, 0);
                    }
                }
            }
            if (dl > 2 && dr > 2) {
                for (int r = 1; r < dl - 1; ++r) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) {
                            for (int c = 1; c < dr - 1; ++c) wp.at(r, po, pi, c) = w.at(r, po, pi, c);
                        }
                    }
                }
            }
            out.push_back(std::move(wp));
        }
    }
    return out;
}

inline void w1_zipup_super_sweep_cpp(
    std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<MpoSiteTensorCpp>& w_prop,
    int chi_max,
    const std::string& ancilla_gauge,
    const std::vector<std::vector<int>>& u1_anc_sectors,
    int n_disentangle_iters,
    double& log_norm_out,
    std::vector<double>& ents_out,
    int& moves_out,
    int chi_zip_override = -1,
    double* max_disc_out = nullptr,
    double* cum_disc_out = nullptr,
    std::vector<std::vector<int>>* bond_charges_opt = nullptr,
    const std::vector<int>* super_site_dq_opt = nullptr
) {
    const int n = static_cast<int>(tensors.size());
    const int d = tensors[0].d;
    const int d2 = d * d;
    const int chi_zip = (chi_zip_override > 0) ? chi_zip_override : std::max(8, 2 * chi_max);
    log_norm_out = 0.0;
    moves_out = 0;

    std::vector<SuperSiteTensorCpp> cur_list;
    cur_list.reserve(static_cast<size_t>(n));
    // carry_3(cz, wl, cl)
    Env3TensorCpp carry(1, 1, 1, cd_t(1.0, 0.0));

    for (int k = 0; k < n; ++k) {
        const auto& ak = tensors[static_cast<size_t>(k)];
        const auto wk_sp = SparseMpoSiteCpp::from_dense(w_prop[static_cast<size_t>(k)]);
        const int cz = carry.d0, wl = carry.d1, cl = carry.d2;
        const int wr = wk_sp.wr, cr = ak.cr;

        // t1(cz * wl, d2 * cr) = carry(cz * wl, cl) * ak(cl, d2 * cr)
        Eigen::Map<const RowMatXcd> c_mat(carry.data.data(), cz * wl, cl);
        Eigen::Map<const RowMatXcd> a_mat(ak.data.data(), cl, d2 * cr);
        RowMatXcd t1 = c_mat * a_mat;

        // fused(cz * d2, wr * cr) where rows are (cz, p_out, anc) and cols are (wr, cr)
        RowMatXcd fused(cz * d2, wr * cr);
        if (wk_sp.use_dense()) {
            apply_mpo_site_phys_dense(wk_sp, t1.data(), cz, cr, fused.data());
        } else {
            fused.setZero();
            const int64_t work_z = static_cast<int64_t>(wk_sp.entries.size()) * cz * d * cr;
            parallel_for_persistent_chunks(
                static_cast<size_t>(cz), 8, work_z, 2097152,
                [&](size_t z_lo, size_t z_hi, size_t, size_t) {
                    for (const auto& e : wk_sp.entries) {
                        for (int z = static_cast<int>(z_lo); z < static_cast<int>(z_hi); ++z) {
                            const int r1 = z * wl + e.u;
                            for (int a = 0; a < d; ++a) {
                                const int rf = (z * d + e.po) * d + a;
                                fused.block(rf, e.v * cr, 1, cr).noalias() +=
                                    e.val * t1.block(r1, (e.pi * d + a) * cr, 1, cr);
                            }
                        }
                    }
                }
            );
        }

        if (k < n - 1) {
            const double nrm = fused.norm();
            if (nrm <= 1.0e-30) throw std::runtime_error("Zero norm in C++20 W^I super zip-up.");
            fused /= nrm;
            log_norm_out += std::log(nrm);
            if (std::min(fused.rows(), fused.cols()) <= chi_zip) {
                Eigen::MatrixXcd f_col = fused;
                Eigen::HouseholderQR<Eigen::MatrixXcd> qr(f_col);
                const int kp = static_cast<int>( std::min(f_col.rows(), f_col.cols()) );
                Eigen::MatrixXcd thin_q = qr.householderQ() * Eigen::MatrixXcd::Identity(f_col.rows(), kp);
                Eigen::MatrixXcd thin_r = qr.matrixQR().topRows(kp).triangularView<Eigen::Upper>();
                RowMatXcd q_rm(thin_q), r_rm(thin_r);
                SuperSiteTensorCpp q_site(cz, d, kp);
                std::memcpy(q_site.data.data(), q_rm.data(), q_site.data.size() * sizeof(cd_t));
                cur_list.push_back(std::move(q_site));
                carry = Env3TensorCpp(kp, wr, cr);
                std::memcpy(carry.data.data(), r_rm.data(), carry.data.size() * sizeof(cd_t));
            } else {
                RowMatXcd u_m, vh_m;
                Eigen::VectorXd sv;
                thin_svd_rowmat(fused, u_m, sv, vh_m);
                const int kp = std::min(chi_zip, static_cast<int>(sv.size()));
                Eigen::VectorXd s_k = sv.head(kp);
                const double sn = s_k.norm();
                const double dw = std::max(0.0, 1.0 - sn * sn);
                if (max_disc_out != nullptr && dw > *max_disc_out) *max_disc_out = dw;
                if (cum_disc_out != nullptr) *cum_disc_out += dw;
                log_norm_out += std::log(sn);
                s_k /= sn;
                RowMatXcd u_k = u_m.leftCols(kp);
                RowMatXcd r_k = s_k.cast<cd_t>().asDiagonal() * vh_m.topRows(kp);
                SuperSiteTensorCpp q_site(cz, d, kp);
                std::memcpy(q_site.data.data(), u_k.data(), q_site.data.size() * sizeof(cd_t));
                cur_list.push_back(std::move(q_site));
                carry = Env3TensorCpp(kp, wr, cr);
                std::memcpy(carry.data.data(), r_k.data(), carry.data.size() * sizeof(cd_t));
            }
        } else {
            const double nrm = fused.norm();
            if (nrm <= 1.0e-30) throw std::runtime_error("Zero norm at end of C++20 W^I super zip-up.");
            log_norm_out += std::log(nrm);
            fused /= nrm;
            SuperSiteTensorCpp last_site(cz, d, 1);
            std::memcpy(last_site.data.data(), fused.data(), last_site.data.size() * sizeof(cd_t));
            cur_list.push_back(std::move(last_site));
        }
    }

    ents_out.assign(static_cast<size_t>(n - 1), 0.0);
    std::vector<int> q_mid_buf;
    const bool use_q = (bond_charges_opt != nullptr && super_site_dq_opt != nullptr &&
                        static_cast<int>(super_site_dq_opt->size()) == d2 &&
                        static_cast<int>(bond_charges_opt->size()) == n + 1);
    const std::vector<int> empty_q;
    for (int i = n - 2; i >= 0; --i) {
        const auto& al = cur_list[static_cast<size_t>(i)];
        const auto& ar = cur_list[static_cast<size_t>(i + 1)];
        Eigen::Map<const RowMatXcd> ml(al.data.data(), al.cl * d2, al.cr);
        Eigen::Map<const RowMatXcd> mr(ar.data.data(), ar.cl, d2 * ar.cr);
        RowMatXcd theta = ml * mr;
        if (apply_hauschild_disentangler_in_place(theta, al.cl, d, ar.cr, ancilla_gauge, u1_anc_sectors, n_disentangle_iters)) {
            ++moves_out;
        }
        SuperSiteTensorCpp nl, nr;
        double nrm_s = 1.0, s_vn = 0.0, disc_w = 0.0;
        if (use_q) {
            const auto& ql = (i == 0) ? (*bond_charges_opt)[0] : empty_q;
            const auto& qr = (*bond_charges_opt)[static_cast<size_t>(i + 2)];
            svd_split_super_two_site_cpp(theta, al.cl, d, ar.cr, chi_max, false, true, empty_q, ql, qr, nl, nr, nrm_s, s_vn, q_mid_buf, 1.0e-13, &disc_w, super_site_dq_opt);
            if (!q_mid_buf.empty()) (*bond_charges_opt)[static_cast<size_t>(i + 1)] = q_mid_buf;
        } else {
            svd_split_super_two_site_cpp(theta, al.cl, d, ar.cr, chi_max, false, false, empty_q, empty_q, empty_q, nl, nr, nrm_s, s_vn, q_mid_buf, 1.0e-13, &disc_w);
        }
        if (max_disc_out != nullptr && disc_w > *max_disc_out) *max_disc_out = disc_w;
        if (cum_disc_out != nullptr) *cum_disc_out += disc_w;
        log_norm_out += std::log(nrm_s);
        ents_out[static_cast<size_t>(i)] = s_vn;
        cur_list[static_cast<size_t>(i)] = std::move(nl);
        cur_list[static_cast<size_t>(i + 1)] = std::move(nr);
    }
    tensors = std::move(cur_list);
}

// Symmetric 2-site Krylov TDVP sweep on super-sites (pre-indexed SparseMpoSiteCpp engine):
//   - `barthel_realtime == false`: imaginary-time cooling `exp(-dtau_total * (H_phys (x) I_anc))`
//   - `barthel_realtime == true`: real-time Barthel evolution `exp(-i * dt_total * (H_phys (x) I_anc - I_phys (x) H_anc^*))`
inline void tdvp2_super_symmetric_sweep_sparse_cpp(
    std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<SparseMpoSiteCpp>& mpo_phys,
    const std::vector<SparseMpoSiteCpp>* mpo_anc_conj_opt,
    double step_total,
    bool barthel_realtime,
    int chi_max,
    const std::string& ancilla_gauge,
    const std::vector<std::vector<int>>& u1_anc_sectors,
    int n_disentangle_iters,
    double& log_norm_out,
    std::vector<double>& ents_out,
    int& moves_out,
    double* max_disc_out = nullptr,
    double* cum_disc_out = nullptr,
    std::vector<std::vector<int>>* bond_charges_opt = nullptr,
    const std::vector<int>* super_site_dq_opt = nullptr
) {
    const int n = static_cast<int>(tensors.size());
    const int d = tensors[0].d;
    const int d2 = d * d;
    const cd_t coeff_half = barthel_realtime ? cd_t(0.0, 0.5 * step_total) : cd_t(0.5 * step_total, 0.0);
    log_norm_out = 0.0;
    moves_out = 0;
    ents_out.assign(static_cast<size_t>(n - 1), 0.0);
    const bool use_q = (bond_charges_opt != nullptr && super_site_dq_opt != nullptr &&
                        static_cast<int>(super_site_dq_opt->size()) == d2 &&
                        static_cast<int>(bond_charges_opt->size()) == n + 1);
    const std::vector<int> empty_q;

    std::vector<Env3TensorCpp> r_phys(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    std::vector<Env3TensorCpp> l_phys(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    std::vector<Env3TensorCpp> r_anc, l_anc;
    if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
        r_anc.assign(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
        l_anc.assign(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    }
    for (int k = n - 1; k >= 1; --k) {
        r_phys[static_cast<size_t>(k)] = update_right_super_env_sparse(
            r_phys[static_cast<size_t>(k + 1)], tensors[static_cast<size_t>(k)], mpo_phys[static_cast<size_t>(k)], false
        );
        if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
            r_anc[static_cast<size_t>(k)] = update_right_super_env_sparse(
                r_anc[static_cast<size_t>(k + 1)], tensors[static_cast<size_t>(k)], (*mpo_anc_conj_opt)[static_cast<size_t>(k)], true
            );
        }
    }

    std::vector<int> dummy_q;
    std::vector<cd_t> th_in, th_ev;

    // 1. Left-to-right half-sweep
    for (int i = 0; i < n - 1; ++i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cm = tensors[static_cast<size_t>(i)].cr;
        const int cr = tensors[static_cast<size_t>(i + 1)].cr;
        Eigen::Map<const RowMatXcd> ml(tensors[static_cast<size_t>(i)].data.data(), cl * d2, cm);
        Eigen::Map<const RowMatXcd> mr(tensors[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
        RowMatXcd th_mat = ml * mr;
        th_in.assign(th_mat.data(), th_mat.data() + th_mat.size());

        auto mv2 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
            y.assign(x.size(), cd_t(0.0, 0.0));
            accumulate_two_site_super_heff_sparse(
                l_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i + 1)],
                r_phys[static_cast<size_t>(i + 2)], x, cl, d, cr, false, +1.0, y
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                accumulate_two_site_super_heff_sparse(
                    l_anc[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i + 1)],
                    r_anc[static_cast<size_t>(i + 2)], x, cl, d, cr, true, -1.0, y
                );
            }
        };
        log_norm_out += krylov_exp_hermitian_vec(mv2, th_in, coeff_half, th_ev);
        Eigen::Map<const RowMatXcd> th_ev_map(th_ev.data(), cl * d2, d2 * cr);
        SuperSiteTensorCpp a_l, a_r;
        double nrm_s = 1.0, s_vn = 0.0, disc_w = 0.0;
        if (use_q) {
            svd_split_super_two_site_cpp(
                th_ev_map, cl, d, cr, chi_max, true, true, empty_q,
                (*bond_charges_opt)[static_cast<size_t>(i)], (*bond_charges_opt)[static_cast<size_t>(i + 2)],
                a_l, a_r, nrm_s, s_vn, dummy_q, 1.0e-13, &disc_w, super_site_dq_opt
            );
            if (!dummy_q.empty()) (*bond_charges_opt)[static_cast<size_t>(i + 1)] = dummy_q;
        } else {
            svd_split_super_two_site_cpp(th_ev_map, cl, d, cr, chi_max, true, false, empty_q, empty_q, empty_q, a_l, a_r, nrm_s, s_vn, dummy_q, 1.0e-13, &disc_w);
        }
        if (max_disc_out != nullptr && disc_w > *max_disc_out) *max_disc_out = disc_w;
        if (cum_disc_out != nullptr) *cum_disc_out += disc_w;
        log_norm_out += std::log(nrm_s);
        ents_out[static_cast<size_t>(i)] = s_vn;
        tensors[static_cast<size_t>(i)] = std::move(a_l);
        l_phys[static_cast<size_t>(i + 1)] = update_left_super_env_sparse(
            l_phys[static_cast<size_t>(i)], tensors[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)], false
        );
        if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
            l_anc[static_cast<size_t>(i + 1)] = update_left_super_env_sparse(
                l_anc[static_cast<size_t>(i)], tensors[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)], true
            );
        }

        if (i < n - 2) {
            const int kp = a_r.cl;
            auto mv1 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                y.assign(x.size(), cd_t(0.0, 0.0));
                accumulate_one_site_super_heff_sparse(
                    l_phys[static_cast<size_t>(i + 1)], mpo_phys[static_cast<size_t>(i + 1)],
                    r_phys[static_cast<size_t>(i + 2)], x, kp, d, cr, false, +1.0, y
                );
                if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                    accumulate_one_site_super_heff_sparse(
                        l_anc[static_cast<size_t>(i + 1)], (*mpo_anc_conj_opt)[static_cast<size_t>(i + 1)],
                        r_anc[static_cast<size_t>(i + 2)], x, kp, d, cr, true, -1.0, y
                    );
                }
            };
            std::vector<cd_t> c_back;
            log_norm_out += krylov_exp_hermitian_vec(mv1, a_r.data, -coeff_half, c_back);
            a_r.data = std::move(c_back);
        }
        tensors[static_cast<size_t>(i + 1)] = std::move(a_r);
    }

    // 2. Right-to-left half-sweep (+ optional Hauschild disentangler during imaginary-time cooling)
    for (int i = n - 2; i >= 0; --i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cm = tensors[static_cast<size_t>(i)].cr;
        const int cr = tensors[static_cast<size_t>(i + 1)].cr;
        Eigen::Map<const RowMatXcd> ml(tensors[static_cast<size_t>(i)].data.data(), cl * d2, cm);
        Eigen::Map<const RowMatXcd> mr(tensors[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
        RowMatXcd th_mat = ml * mr;
        th_in.assign(th_mat.data(), th_mat.data() + th_mat.size());

        auto mv2 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
            y.assign(x.size(), cd_t(0.0, 0.0));
            accumulate_two_site_super_heff_sparse(
                l_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i + 1)],
                r_phys[static_cast<size_t>(i + 2)], x, cl, d, cr, false, +1.0, y
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                accumulate_two_site_super_heff_sparse(
                    l_anc[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i + 1)],
                    r_anc[static_cast<size_t>(i + 2)], x, cl, d, cr, true, -1.0, y
                );
            }
        };
        log_norm_out += krylov_exp_hermitian_vec(mv2, th_in, coeff_half, th_ev);
        RowMatXcd th_ev_mat = Eigen::Map<const RowMatXcd>(th_ev.data(), cl * d2, d2 * cr);
        if (!barthel_realtime &&
            apply_hauschild_disentangler_in_place(th_ev_mat, cl, d, cr, ancilla_gauge, u1_anc_sectors, n_disentangle_iters)) {
            ++moves_out;
        }
        SuperSiteTensorCpp a_l, a_r;
        double nrm_s = 1.0, s_vn = 0.0, disc_w = 0.0;
        if (use_q) {
            svd_split_super_two_site_cpp(
                th_ev_mat, cl, d, cr, chi_max, false, true, empty_q,
                (*bond_charges_opt)[static_cast<size_t>(i)], (*bond_charges_opt)[static_cast<size_t>(i + 2)],
                a_l, a_r, nrm_s, s_vn, dummy_q, 1.0e-13, &disc_w, super_site_dq_opt
            );
            if (!dummy_q.empty()) (*bond_charges_opt)[static_cast<size_t>(i + 1)] = dummy_q;
        } else {
            svd_split_super_two_site_cpp(th_ev_mat, cl, d, cr, chi_max, false, false, empty_q, empty_q, empty_q, a_l, a_r, nrm_s, s_vn, dummy_q, 1.0e-13, &disc_w);
        }
        if (max_disc_out != nullptr && disc_w > *max_disc_out) *max_disc_out = disc_w;
        if (cum_disc_out != nullptr) *cum_disc_out += disc_w;
        log_norm_out += std::log(nrm_s);
        ents_out[static_cast<size_t>(i)] = s_vn;
        tensors[static_cast<size_t>(i + 1)] = std::move(a_r);
        r_phys[static_cast<size_t>(i + 1)] = update_right_super_env_sparse(
            r_phys[static_cast<size_t>(i + 2)], tensors[static_cast<size_t>(i + 1)], mpo_phys[static_cast<size_t>(i + 1)], false
        );
        if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
            r_anc[static_cast<size_t>(i + 1)] = update_right_super_env_sparse(
                r_anc[static_cast<size_t>(i + 2)], tensors[static_cast<size_t>(i + 1)], (*mpo_anc_conj_opt)[static_cast<size_t>(i + 1)], true
            );
        }

        if (i > 0) {
            const int kp = a_l.cr;
            auto mv1 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                y.assign(x.size(), cd_t(0.0, 0.0));
                accumulate_one_site_super_heff_sparse(
                    l_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)],
                    r_phys[static_cast<size_t>(i + 1)], x, cl, d, kp, false, +1.0, y
                );
                if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                    accumulate_one_site_super_heff_sparse(
                        l_anc[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)],
                        r_anc[static_cast<size_t>(i + 1)], x, cl, d, kp, true, -1.0, y
                    );
                }
            };
            std::vector<cd_t> c_back;
            log_norm_out += krylov_exp_hermitian_vec(mv1, a_l.data, -coeff_half, c_back);
            a_l.data = std::move(c_back);
        }
        tensors[static_cast<size_t>(i)] = std::move(a_l);
    }
}

inline void tdvp2_super_symmetric_sweep_cpp(
    std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<MpoSiteTensorCpp>& mpo_phys,
    const std::vector<MpoSiteTensorCpp>* mpo_anc_conj_opt,
    double step_total,
    bool barthel_realtime,
    int chi_max,
    const std::string& ancilla_gauge,
    const std::vector<std::vector<int>>& u1_anc_sectors,
    int n_disentangle_iters,
    double& log_norm_out,
    std::vector<double>& ents_out,
    int& moves_out,
    double* max_disc_out = nullptr,
    double* cum_disc_out = nullptr
) {
    const auto sp_phys = build_sparse_mpo_sites_cpp(mpo_phys);
    std::vector<SparseMpoSiteCpp> sp_anc;
    const std::vector<SparseMpoSiteCpp>* sp_anc_ptr = nullptr;
    if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
        sp_anc = build_sparse_mpo_sites_cpp(*mpo_anc_conj_opt);
        sp_anc_ptr = &sp_anc;
    }
    tdvp2_super_symmetric_sweep_sparse_cpp(
        tensors, sp_phys, sp_anc_ptr, step_total, barthel_realtime, chi_max,
        ancilla_gauge, u1_anc_sectors, n_disentangle_iters, log_norm_out, ents_out, moves_out
    );
}

// Subspace-stabilized symmetric 1-site Dirac-Frenkel Krylov TDVP sweep (`tdvp1`):
// Evolves strictly on the fixed-bond-dimension MPS manifold with 1-site forward +
// untruncated thin-SVD gauge split + 0-site backwards bond evolution (`exp(+dt/2 H_eff_0)`),
// eliminating SVD truncation drift and cutting per-step cost by O(d^2) (`9x` for d=3 t-J).
inline void tdvp1_super_symmetric_sweep_sparse_cpp(
    std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<SparseMpoSiteCpp>& mpo_phys,
    const std::vector<SparseMpoSiteCpp>* mpo_anc_conj_opt,
    double step_total,
    bool barthel_realtime,
    double& log_norm_out,
    std::vector<double>& ents_out,
    std::vector<std::vector<int>>* bond_charges_opt = nullptr,
    const std::vector<int>* super_site_dq_opt = nullptr
) {
    const int n = static_cast<int>(tensors.size());
    const int d = tensors[0].d;
    const int d2 = d * d;
    const cd_t coeff_half = barthel_realtime ? cd_t(0.0, 0.5 * step_total) : cd_t(0.5 * step_total, 0.0);
    log_norm_out = 0.0;
    ents_out.assign(static_cast<size_t>(std::max(0, n - 1)), 0.0);
    const bool use_q = (bond_charges_opt != nullptr && super_site_dq_opt != nullptr &&
                        static_cast<int>(super_site_dq_opt->size()) == d2 &&
                        static_cast<int>(bond_charges_opt->size()) == n + 1);

    auto block_thin_svd = [&](const RowMatXcd& mat, const std::vector<int>& row_q, const std::vector<int>& col_q,
                              RowMatXcd& u_out, Eigen::VectorXd& sv_out, RowMatXcd& vh_out, std::vector<int>& q_out) {
        std::map<int, std::vector<int>> r_by_q, c_by_q;
        for (size_t r = 0; r < row_q.size(); ++r) r_by_q[row_q[r]].push_back(static_cast<int>(r));
        for (size_t c = 0; c < col_q.size(); ++c) c_by_q[col_q[c]].push_back(static_cast<int>(c));
        struct Blk {
            std::vector<int> r_idx, c_idx;
            RowMatXcd ub, vhb;
            Eigen::VectorXd sb;
            int q;
        };
        std::vector<Blk> blks;
        int tot_k = 0;
        for (const auto& [qv, r_idx] : r_by_q) {
            auto it_c = c_by_q.find(qv);
            if (it_c == c_by_q.end()) continue;
            const auto& c_idx = it_c->second;
            RowMatXcd sub(static_cast<Eigen::Index>(r_idx.size()), static_cast<Eigen::Index>(c_idx.size()));
            for (size_t ri = 0; ri < r_idx.size(); ++ri) {
                for (size_t ci = 0; ci < c_idx.size(); ++ci) {
                    sub(static_cast<Eigen::Index>(ri), static_cast<Eigen::Index>(ci)) = mat(r_idx[ri], c_idx[ci]);
                }
            }
            RowMatXcd ub, vhb;
            Eigen::VectorXd sb;
            thin_svd_rowmat(sub, ub, sb, vhb);
            tot_k += static_cast<int>(sb.size());
            blks.push_back({r_idx, c_idx, std::move(ub), std::move(vhb), std::move(sb), qv});
        }
        if (tot_k == 0) {
            thin_svd_rowmat(mat, u_out, sv_out, vh_out);
            q_out.assign(static_cast<size_t>(sv_out.size()), 0);
            return;
        }
        u_out = RowMatXcd::Zero(mat.rows(), tot_k);
        vh_out = RowMatXcd::Zero(tot_k, mat.cols());
        sv_out.resize(tot_k);
        q_out.resize(static_cast<size_t>(tot_k));
        int off = 0;
        for (const auto& b : blks) {
            const int kb = static_cast<int>(b.sb.size());
            for (size_t ri = 0; ri < b.r_idx.size(); ++ri) {
                for (int k = 0; k < kb; ++k) u_out(b.r_idx[ri], off + k) = b.ub(static_cast<Eigen::Index>(ri), k);
            }
            for (int k = 0; k < kb; ++k) {
                sv_out(off + k) = b.sb(k);
                q_out[static_cast<size_t>(off + k)] = b.q;
                for (size_t ci = 0; ci < b.c_idx.size(); ++ci) {
                    vh_out(off + k, b.c_idx[ci]) = b.vhb(k, static_cast<Eigen::Index>(ci));
                }
            }
            off += kb;
        }
    };

    std::vector<Env3TensorCpp> r_phys(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    std::vector<Env3TensorCpp> l_phys(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    std::vector<Env3TensorCpp> r_anc, l_anc;
    if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
        r_anc.assign(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
        l_anc.assign(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
    }
    for (int k = n - 1; k >= 1; --k) {
        r_phys[static_cast<size_t>(k)] = update_right_super_env_sparse(
            r_phys[static_cast<size_t>(k + 1)], tensors[static_cast<size_t>(k)], mpo_phys[static_cast<size_t>(k)], false
        );
        if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
            r_anc[static_cast<size_t>(k)] = update_right_super_env_sparse(
                r_anc[static_cast<size_t>(k + 1)], tensors[static_cast<size_t>(k)], (*mpo_anc_conj_opt)[static_cast<size_t>(k)], true
            );
        }
    }

    std::vector<cd_t> a_ev, c_vec, c_back;

    // 1. Left-to-right half-sweep (1-site +dt/2, thin isometric split, 0-site -dt/2)
    for (int i = 0; i < n; ++i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cr = tensors[static_cast<size_t>(i)].cr;
        auto mv1 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
            y.assign(x.size(), cd_t(0.0, 0.0));
            accumulate_one_site_super_heff_sparse(
                l_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)],
                r_phys[static_cast<size_t>(i + 1)], x, cl, d, cr, false, +1.0, y
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                accumulate_one_site_super_heff_sparse(
                    l_anc[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)],
                    r_anc[static_cast<size_t>(i + 1)], x, cl, d, cr, true, -1.0, y
                );
            }
        };
        log_norm_out += krylov_exp_hermitian_vec(mv1, tensors[static_cast<size_t>(i)].data, coeff_half, a_ev);

        if (i < n - 1) {
            Eigen::Map<const RowMatXcd> m_map(a_ev.data(), cl * d2, cr);
            RowMatXcd u_m, vh_m;
            Eigen::VectorXd sv;
            std::vector<int> q_new;
            if (use_q) {
                std::vector<int> row_q(static_cast<size_t>(cl * d2));
                const auto& ql = (*bond_charges_opt)[static_cast<size_t>(i)];
                for (int l = 0; l < cl; ++l) {
                    for (int pa = 0; pa < d2; ++pa) {
                        row_q[static_cast<size_t>(l * d2 + pa)] = ql[static_cast<size_t>(l)] + (*super_site_dq_opt)[static_cast<size_t>(pa)];
                    }
                }
                block_thin_svd(m_map, row_q, (*bond_charges_opt)[static_cast<size_t>(i + 1)], u_m, sv, vh_m, q_new);
            } else {
                thin_svd_rowmat(m_map, u_m, sv, vh_m);
            }
            const int kp = static_cast<int>(sv.size());  // untruncated full rank <= cr
            const double sn = sv.norm();
            if (sn <= 1.0e-30) throw std::runtime_error("Zero norm in C++20 TDVP1 L->R split.");
            log_norm_out += std::log(sn);
            Eigen::VectorXd s_k = sv / sn;
            double s_vn = 0.0;
            for (int m = 0; m < kp; ++m) {
                const double p = s_k(m) * s_k(m);
                if (p > 1.0e-16) s_vn -= p * std::log(p);
            }
            ents_out[static_cast<size_t>(i)] = s_vn;

            SuperSiteTensorCpp a_l(cl, d, kp);
            std::memcpy(a_l.data.data(), u_m.data(), a_l.data.size() * sizeof(cd_t));
            tensors[static_cast<size_t>(i)] = std::move(a_l);

            l_phys[static_cast<size_t>(i + 1)] = update_left_super_env_sparse(
                l_phys[static_cast<size_t>(i)], tensors[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)], false
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                l_anc[static_cast<size_t>(i + 1)] = update_left_super_env_sparse(
                    l_anc[static_cast<size_t>(i)], tensors[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)], true
                );
            }

            RowMatXcd c_mat = s_k.cast<cd_t>().asDiagonal() * vh_m;  // (kp, cr)
            c_vec.assign(c_mat.data(), c_mat.data() + c_mat.size());
            auto mv0 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                y.assign(x.size(), cd_t(0.0, 0.0));
                accumulate_zero_site_super_heff(
                    l_phys[static_cast<size_t>(i + 1)], r_phys[static_cast<size_t>(i + 1)], x, kp, cr, +1.0, y
                );
                if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                    accumulate_zero_site_super_heff(
                        l_anc[static_cast<size_t>(i + 1)], r_anc[static_cast<size_t>(i + 1)], x, kp, cr, -1.0, y
                    );
                }
            };
            log_norm_out += krylov_exp_hermitian_vec(mv0, c_vec, -coeff_half, c_back);
            if (use_q) {
                const auto& qr = (*bond_charges_opt)[static_cast<size_t>(i + 1)];
                for (int r = 0; r < kp; ++r) {
                    for (int c = 0; c < cr; ++c) {
                        if (q_new[static_cast<size_t>(r)] != qr[static_cast<size_t>(c)]) {
                            c_back[static_cast<size_t>(r * cr + c)] = cd_t(0.0, 0.0);
                        }
                    }
                }
                (*bond_charges_opt)[static_cast<size_t>(i + 1)] = q_new;
            }

            const int cr_next = tensors[static_cast<size_t>(i + 1)].cr;
            Eigen::Map<const RowMatXcd> cb_map(c_back.data(), kp, cr);
            Eigen::Map<const RowMatXcd> an_map(tensors[static_cast<size_t>(i + 1)].data.data(), cr, d2 * cr_next);
            RowMatXcd next_mat = cb_map * an_map;
            SuperSiteTensorCpp a_next(kp, d, cr_next);
            std::memcpy(a_next.data.data(), next_mat.data(), a_next.data.size() * sizeof(cd_t));
            tensors[static_cast<size_t>(i + 1)] = std::move(a_next);
        } else {
            tensors[static_cast<size_t>(i)].data = std::move(a_ev);
        }
    }

    // 2. Right-to-left half-sweep (1-site +dt/2, thin isometric split, 0-site -dt/2)
    for (int i = n - 1; i >= 0; --i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cr = tensors[static_cast<size_t>(i)].cr;
        auto mv1 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
            y.assign(x.size(), cd_t(0.0, 0.0));
            accumulate_one_site_super_heff_sparse(
                l_phys[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)],
                r_phys[static_cast<size_t>(i + 1)], x, cl, d, cr, false, +1.0, y
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                accumulate_one_site_super_heff_sparse(
                    l_anc[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)],
                    r_anc[static_cast<size_t>(i + 1)], x, cl, d, cr, true, -1.0, y
                );
            }
        };
        log_norm_out += krylov_exp_hermitian_vec(mv1, tensors[static_cast<size_t>(i)].data, coeff_half, a_ev);

        if (i > 0) {
            Eigen::Map<const RowMatXcd> m_map(a_ev.data(), cl, d2 * cr);
            RowMatXcd u_m, vh_m;
            Eigen::VectorXd sv;
            std::vector<int> q_new;
            if (use_q) {
                std::vector<int> col_q(static_cast<size_t>(d2 * cr));
                const auto& qr = (*bond_charges_opt)[static_cast<size_t>(i + 1)];
                for (int pa = 0; pa < d2; ++pa) {
                    for (int r = 0; r < cr; ++r) {
                        col_q[static_cast<size_t>(pa * cr + r)] = qr[static_cast<size_t>(r)] - (*super_site_dq_opt)[static_cast<size_t>(pa)];
                    }
                }
                block_thin_svd(m_map, (*bond_charges_opt)[static_cast<size_t>(i)], col_q, u_m, sv, vh_m, q_new);
            } else {
                thin_svd_rowmat(m_map, u_m, sv, vh_m);
            }
            const int kp = static_cast<int>(sv.size());
            const double sn = sv.norm();
            if (sn <= 1.0e-30) throw std::runtime_error("Zero norm in C++20 TDVP1 R->L split.");
            log_norm_out += std::log(sn);
            Eigen::VectorXd s_k = sv / sn;
            double s_vn = 0.0;
            for (int m = 0; m < kp; ++m) {
                const double p = s_k(m) * s_k(m);
                if (p > 1.0e-16) s_vn -= p * std::log(p);
            }
            ents_out[static_cast<size_t>(i - 1)] = s_vn;

            SuperSiteTensorCpp a_r(kp, d, cr);
            std::memcpy(a_r.data.data(), vh_m.data(), a_r.data.size() * sizeof(cd_t));
            tensors[static_cast<size_t>(i)] = std::move(a_r);

            r_phys[static_cast<size_t>(i)] = update_right_super_env_sparse(
                r_phys[static_cast<size_t>(i + 1)], tensors[static_cast<size_t>(i)], mpo_phys[static_cast<size_t>(i)], false
            );
            if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                r_anc[static_cast<size_t>(i)] = update_right_super_env_sparse(
                    r_anc[static_cast<size_t>(i + 1)], tensors[static_cast<size_t>(i)], (*mpo_anc_conj_opt)[static_cast<size_t>(i)], true
                );
            }

            RowMatXcd c_mat = u_m * s_k.cast<cd_t>().asDiagonal();  // (cl, kp)
            c_vec.assign(c_mat.data(), c_mat.data() + c_mat.size());
            auto mv0 = [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                y.assign(x.size(), cd_t(0.0, 0.0));
                accumulate_zero_site_super_heff(
                    l_phys[static_cast<size_t>(i)], r_phys[static_cast<size_t>(i)], x, cl, kp, +1.0, y
                );
                if (barthel_realtime && mpo_anc_conj_opt != nullptr) {
                    accumulate_zero_site_super_heff(
                        l_anc[static_cast<size_t>(i)], r_anc[static_cast<size_t>(i)], x, cl, kp, -1.0, y
                    );
                }
            };
            log_norm_out += krylov_exp_hermitian_vec(mv0, c_vec, -coeff_half, c_back);
            if (use_q) {
                const auto& ql = (*bond_charges_opt)[static_cast<size_t>(i)];
                for (int r = 0; r < cl; ++r) {
                    for (int c = 0; c < kp; ++c) {
                        if (ql[static_cast<size_t>(r)] != q_new[static_cast<size_t>(c)]) {
                            c_back[static_cast<size_t>(r * kp + c)] = cd_t(0.0, 0.0);
                        }
                    }
                }
                (*bond_charges_opt)[static_cast<size_t>(i)] = q_new;
            }

            const int cl_prev = tensors[static_cast<size_t>(i - 1)].cl;
            Eigen::Map<const RowMatXcd> ap_map(tensors[static_cast<size_t>(i - 1)].data.data(), cl_prev * d2, cl);
            Eigen::Map<const RowMatXcd> cb_map(c_back.data(), cl, kp);
            RowMatXcd prev_mat = ap_map * cb_map;
            SuperSiteTensorCpp a_prev(cl_prev, d, kp);
            std::memcpy(a_prev.data.data(), prev_mat.data(), a_prev.data.size() * sizeof(cd_t));
            tensors[static_cast<size_t>(i - 1)] = std::move(a_prev);
        } else {
            tensors[static_cast<size_t>(0)].data = std::move(a_ev);
        }
    }
}

inline std::vector<int> tdvp1_target_bond_dims_cpp(int n_sites, int d, int chi_max) {
    if (n_sites <= 1) return {};
    const int c_cap = std::max(1, chi_max);
    const int d2 = d * d;
    const int nb = n_sites - 1;
    std::vector<int> l_cap(static_cast<size_t>(nb), 1), r_cap(static_cast<size_t>(nb), 1), out(static_cast<size_t>(nb), 1);
    int cur = 1;
    for (int i = 0; i < nb; ++i) {
        const int64_t nxt = std::min<int64_t>(c_cap, static_cast<int64_t>(cur) * d2);
        cur = static_cast<int>(nxt);
        l_cap[static_cast<size_t>(i)] = cur;
    }
    cur = 1;
    for (int i = nb - 1; i >= 0; --i) {
        const int64_t nxt = std::min<int64_t>(c_cap, static_cast<int64_t>(cur) * d2);
        cur = static_cast<int>(nxt);
        r_cap[static_cast<size_t>(i)] = cur;
    }
    for (int i = 0; i < nb; ++i) {
        out[static_cast<size_t>(i)] = std::min({c_cap, l_cap[static_cast<size_t>(i)], r_cap[static_cast<size_t>(i)]});
    }
    return out;
}

inline Eigen::MatrixXcd orthonormal_extend_columns_cpp(
    const Eigen::MatrixXcd& base_cols,
    const Eigen::MatrixXcd& cand_cols,
    int target_k,
    double tol = 1.0e-12
) {
    const int rows = static_cast<int>(base_cols.rows());
    const int k0 = static_cast<int>(base_cols.cols());
    const int t_k = std::min(rows, target_k);
    if (k0 >= t_k) return base_cols.leftCols(t_k);
    Eigen::MatrixXcd q_out = Eigen::MatrixXcd::Zero(rows, t_k);
    if (k0 > 0) q_out.leftCols(k0) = base_cols;
    int cur = k0;
    for (int c_idx = 0; c_idx < static_cast<int>(cand_cols.cols()) && cur < t_k; ++c_idx) {
        Eigen::VectorXcd v = cand_cols.col(c_idx);
        const double n_in = v.norm();
        if (n_in <= 1.0e-30) continue;
        v /= n_in;
        for (int pass = 0; pass < 2; ++pass) {
            if (cur > 0) {
                Eigen::VectorXcd proj = q_out.leftCols(cur).adjoint() * v;
                v.noalias() -= q_out.leftCols(cur) * proj;
            }
        }
        const double n_res = v.norm();
        if (n_res > tol) {
            q_out.col(cur++) = v / n_res;
        }
    }
    for (int r_idx = 0; r_idx < rows && cur < t_k; ++r_idx) {
        Eigen::VectorXcd v = Eigen::VectorXcd::Zero(rows);
        const double ang = 0.6180339887498949 * static_cast<double>(r_idx + 1);
        v(r_idx) = cd_t(std::cos(ang), std::sin(ang));
        for (int pass = 0; pass < 2; ++pass) {
            if (cur > 0) {
                Eigen::VectorXcd proj = q_out.leftCols(cur).adjoint() * v;
                v.noalias() -= q_out.leftCols(cur) * proj;
            }
        }
        const double n_res = v.norm();
        if (n_res > 1.0e-13) {
            q_out.col(cur++) = v / n_res;
        }
    }
    return q_out.leftCols(cur);
}

inline void expand_super_mps_for_tdvp1_cpp(
    std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<SparseMpoSiteCpp>& sp_mpo,
    int chi_max
) {
    const int n = static_cast<int>(tensors.size());
    if (n <= 1 || chi_max <= 1) return;
    const int d = tensors[0].d;
    const int d2 = d * d;
    const auto targets = tdvp1_target_bond_dims_cpp(n, d, chi_max);
    bool all_ok = true;
    for (int i = 0; i < n - 1; ++i) {
        if (tensors[static_cast<size_t>(i)].cr < targets[static_cast<size_t>(i)]) {
            all_ok = false;
            break;
        }
    }
    if (all_ok) return;

    // Pass 1 (L -> R): expand each bond i to targets[i] with left-isometric Q_ext and zero-padded R_ext
    Env3TensorCpp l_env(1, 1, 1, cd_t(1.0, 0.0));
    for (int i = 0; i < n - 1; ++i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cr = tensors[static_cast<size_t>(i)].cr;
        const int t_chi = targets[static_cast<size_t>(i)];
        Eigen::Map<const RowMatXcd> m_rm(tensors[static_cast<size_t>(i)].data.data(), cl * d2, cr);
        Eigen::MatrixXcd m_col = m_rm;
        Eigen::HouseholderQR<Eigen::MatrixXcd> qr(m_col);
        const int k0 = static_cast<int>(std::min(m_col.rows(), m_col.cols()));
        Eigen::MatrixXcd q_thin = qr.householderQ() * Eigen::MatrixXcd::Identity(m_col.rows(), k0);
        Eigen::MatrixXcd r_thin = qr.matrixQR().topRows(k0).triangularView<Eigen::Upper>();

        Eigen::MatrixXcd q_ext;
        Eigen::MatrixXcd r_ext;
        if (k0 < t_chi) {
            const auto& sp_c = sp_mpo[static_cast<size_t>(i)];
            const int wl = sp_c.wl, wr = sp_c.wr;
            Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), cl * wl, cl);
            Eigen::Map<const RowMatXcd> c_mat(tensors[static_cast<size_t>(i)].data.data(), cl, d2 * cr);
            RowMatXcd t1_mat = l_mat * c_mat;  // (cl * wl) x (d2 * cr)
            Eigen::MatrixXcd tang = Eigen::MatrixXcd::Zero(cl * d2, wr * cr);
            for (const auto& e : sp_c.entries) {
                for (int bl = 0; bl < cl; ++bl) {
                    const int r1 = bl * wl + e.u;
                    for (int a = 0; a < d; ++a) {
                        const int r2 = (bl * d + e.po) * d + a;
                        for (int ar = 0; ar < cr; ++ar) {
                            tang(r2, e.v * cr + ar) += e.val * t1_mat(r1, (e.pi * d + a) * cr + ar);
                        }
                    }
                }
            }
            q_ext = orthonormal_extend_columns_cpp(q_thin, tang, t_chi);
            const int k_ext = static_cast<int>(q_ext.cols());
            r_ext = Eigen::MatrixXcd::Zero(k_ext, cr);
            r_ext.topRows(k0) = r_thin;
        } else {
            q_ext = q_thin;
            r_ext = r_thin;
        }
        const int k_ext = static_cast<int>(q_ext.cols());
        RowMatXcd q_rm(q_ext);
        RowMatXcd r_rm(r_ext);
        SuperSiteTensorCpp a_new(cl, d, k_ext);
        std::memcpy(a_new.data.data(), q_rm.data(), a_new.data.size() * sizeof(cd_t));
        tensors[static_cast<size_t>(i)] = std::move(a_new);
        l_env = update_left_super_env_sparse(l_env, tensors[static_cast<size_t>(i)], sp_mpo[static_cast<size_t>(i)], false);

        const int cr_nxt = tensors[static_cast<size_t>(i + 1)].cr;
        Eigen::Map<const RowMatXcd> nxt_map(tensors[static_cast<size_t>(i + 1)].data.data(), cr, d2 * cr_nxt);
        RowMatXcd nxt_prod = r_rm * nxt_map;
        SuperSiteTensorCpp a_nxt(k_ext, d, cr_nxt);
        std::memcpy(a_nxt.data.data(), nxt_prod.data(), a_nxt.data.size() * sizeof(cd_t));
        tensors[static_cast<size_t>(i + 1)] = std::move(a_nxt);
    }

    // Pass 2 (R -> L): right-canonicalize while enriching zero-padded rows with right MPO tangent vectors
    Env3TensorCpp r_env(1, 1, 1, cd_t(1.0, 0.0));
    for (int i = n - 1; i >= 1; --i) {
        const int cl = tensors[static_cast<size_t>(i)].cl;
        const int cr = tensors[static_cast<size_t>(i)].cr;
        const int t_chi = targets[static_cast<size_t>(i - 1)];
        Eigen::Map<const RowMatXcd> m_rm(tensors[static_cast<size_t>(i)].data.data(), cl, d2 * cr);
        RowMatXcd u_m, vh_m;
        Eigen::VectorXd sv_m;
        thin_svd_rowmat(m_rm, u_m, sv_m, vh_m);
        const double sv_max = (sv_m.size() > 0) ? sv_m(0) : 0.0;
        Eigen::MatrixXcd base_cols(d2 * cr, 0);
        if (sv_max > 0.0) {
            int keep_m = 0;
            for (int r = 0; r < static_cast<int>(sv_m.size()); ++r) {
                if (sv_m(r) > 1.0e-15 * sv_max) ++keep_m;
            }
            keep_m = std::max(1, std::min({keep_m, t_chi, static_cast<int>(vh_m.rows())}));
            base_cols = Eigen::MatrixXcd(vh_m.topRows(keep_m)).adjoint();
        }
        Eigen::MatrixXcd q_cols;
        if (static_cast<int>(base_cols.cols()) < t_chi) {
            const auto& sp_c = sp_mpo[static_cast<size_t>(i)];
            const int wl = sp_c.wl;
            Eigen::MatrixXcd tang_r = Eigen::MatrixXcd::Zero(d2 * cr, wl * cl);
            for (const auto& e : sp_c.entries) {
                for (int al = 0; al < cl; ++al) {
                    for (int anc = 0; anc < d; ++anc) {
                        for (int ar = 0; ar < cr; ++ar) {
                            const cd_t aval = m_rm(al, (e.pi * d + anc) * cr + ar) * e.val;
                            if (std::norm(aval) <= 1.0e-32) continue;
                            for (int br = 0; br < cr; ++br) {
                                tang_r((e.po * d + anc) * cr + br, e.u * cl + al) +=
                                    std::conj(aval * r_env.at(br, e.v, ar));
                            }
                        }
                    }
                }
            }
            q_cols = orthonormal_extend_columns_cpp(base_cols, tang_r, t_chi);
        } else {
            q_cols = base_cols.leftCols(t_chi);
        }
        const int k_r = static_cast<int>(q_cols.cols());
        RowMatXcd q_rows(q_cols.adjoint());  // (k_r, d2 * cr)
        RowMatXcd r_left = m_rm * RowMatXcd(q_cols);  // (cl, k_r)
        SuperSiteTensorCpp a_cur(k_r, d, cr);
        std::memcpy(a_cur.data.data(), q_rows.data(), a_cur.data.size() * sizeof(cd_t));
        tensors[static_cast<size_t>(i)] = std::move(a_cur);
        r_env = update_right_super_env_sparse(r_env, tensors[static_cast<size_t>(i)], sp_mpo[static_cast<size_t>(i)], false);

        const int cl_prv = tensors[static_cast<size_t>(i - 1)].cl;
        Eigen::Map<const RowMatXcd> prv_map(tensors[static_cast<size_t>(i - 1)].data.data(), cl_prv * d2, cl);
        RowMatXcd prv_prod = prv_map * r_left;
        SuperSiteTensorCpp a_prv(cl_prv, d, k_r);
        std::memcpy(a_prv.data.data(), prv_prod.data(), a_prv.data.size() * sizeof(cd_t));
        tensors[static_cast<size_t>(i - 1)] = std::move(a_prv);
    }
}

// Physical MPO expectation <Psi | M_phys (x) I_anc | Psi>
inline double expectation_super_physical_mpo_sparse_cpp(
    const std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<SparseMpoSiteCpp>& sp_mpo
) {
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (size_t k = 0; k < tensors.size(); ++k) {
        env = update_left_super_env_sparse(env, tensors[k], sp_mpo[k], false);
    }
    return std::real(env.at(0, 0, 0));
}

inline double expectation_super_physical_mpo_cpp(
    const std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<MpoSiteTensorCpp>& mpo
) {
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (size_t k = 0; k < tensors.size(); ++k) {
        env = update_left_super_env_sparse(env, tensors[k], SparseMpoSiteCpp::from_dense(mpo[k]), false);
    }
    return std::real(env.at(0, 0, 0));
}

// Zero-`w2`-allocation 2-pass sparse squared MPO expectation <Psi | M_phys^2 (x) I_anc | Psi>:
// Eliminates O(D_H^4) dense `w2(wl^2, d, wr^2)` allocation (`> 100x` faster on 2D RCM & t-J lattices)
// while maintaining exact `0-ULP` thread-count invariance.
inline double expectation_super_physical_mpo_sq_sparse_cpp(
    const std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<SparseMpoSiteCpp>& sp_mpo
) {
    // env stores E_L(bl, u1, u2, kl) in row-major order ((bl * wl + u1) * wl + u2) * cl + kl
    std::vector<cd_t> env(1, cd_t(1.0, 0.0));
    for (size_t k = 0; k < tensors.size(); ++k) {
        const auto& ak = tensors[k];
        const auto& sp = sp_mpo[k];
        const int cl = ak.cl, d = ak.d, cr = ak.cr;
        const int wl = sp.wl, wr = sp.wr;
        const int wl2 = wl * wl;
        const int wr2 = wr * wr;
        const int n_u2k = wl * cl;

        RowMatXcd t3(cl * d * d, wr2 * cr);
        if (sp.use_dense()) {
            // Same Steps A-C with GEMMs.  wb(pi * wr + v, u * d + po) = W(u, po, pi, v): both MPO layers
            // contract their bra-side leg po with the layer above and pass pi down.
            RowMatXcd wb = RowMatXcd::Zero(d * wr, wl * d);
            for (const auto& e : sp.entries) wb(e.pi * wr + e.v, e.u * d + e.po) = e.val;
            const int nx = d * cr;  // (a, br)
            // Step A with E_L reordered to (bl; kl, u2, u1): t1((kl * wl + u2) * wl + u1, (pb * d + a) * cr + br)
            std::vector<cd_t> env_p(env.size());
            for (int b = 0; b < cl; ++b) {
                for (int u1 = 0; u1 < wl; ++u1) {
                    for (int u2 = 0; u2 < wl; ++u2) {
                        for (int kl = 0; kl < cl; ++kl) {
                            env_p[((static_cast<size_t>(b) * cl + kl) * wl + u2) * wl + u1] =
                                env[((static_cast<size_t>(b) * wl + u1) * wl + u2) * cl + kl];
                        }
                    }
                }
            }
            Eigen::Map<const RowMatXcd> ep_mat(env_p.data(), cl, cl * wl2);
            Eigen::Map<const RowMatXcd> a_mat(ak.data.data(), cl, d * d * cr);
            RowMatXcd t1 = ep_mat.transpose() * a_mat.conjugate();  // (cl * wl * wl) x (d * nx)

            // Step B, one GEMM per (kl, u2): t2((kl * wl + u2) * d * wr + pm * wr + v1, nx)
            //   = sum_{u1, pb} wb(pm * wr + v1, u1 * d + pb) * t1((kl * wl + u2) * wl + u1, pb * nx + x)
            RowMatXcd t2(static_cast<Eigen::Index>(cl) * wl * d * wr, nx);
            const int64_t work_gemm = static_cast<int64_t>(cl) * wl * wb.rows() * wb.cols() * nx;
            parallel_for_persistent_chunks(
                static_cast<size_t>(cl) * wl, 2, work_gemm, 2097152,
                [&](size_t i_lo, size_t i_hi, size_t, size_t) {
                    for (size_t i = i_lo; i < i_hi; ++i) {
                        Eigen::Map<const RowMatXcd> b_in(t1.data() + i * static_cast<size_t>(wl) * d * nx, wl * d, nx);
                        Eigen::Map<RowMatXcd> b_out(t2.data() + i * static_cast<size_t>(d) * wr * nx, d * wr, nx);
                        b_out.noalias() = wb * b_in;
                    }
                }
            );

            // Step C, one GEMM per (kl, v1) over the strided rows (u2, pm) of t2, scattered into
            //   t3((kl * d + pk) * d + a, (v1 * wr + v2) * cr + br)
            using StridedConstMap = Eigen::Map<const RowMatXcd, 0, Eigen::OuterStride<>>;
            parallel_for_persistent_chunks(
                static_cast<size_t>(cl), 1, work_gemm, 2097152,
                [&](size_t kl_lo, size_t kl_hi, size_t, size_t) {
                    RowMatXcd y(d * wr, nx);
                    for (size_t kl = kl_lo; kl < kl_hi; ++kl) {
                        for (int v1 = 0; v1 < wr; ++v1) {
                            StridedConstMap c_in(
                                t2.data() + (kl * static_cast<size_t>(wl) * d * wr + v1) * nx,
                                wl * d, nx, Eigen::OuterStride<>(static_cast<Eigen::Index>(wr) * nx)
                            );
                            y.noalias() = wb * c_in;
                            for (int pk = 0; pk < d; ++pk) {
                                for (int a = 0; a < d; ++a) {
                                    for (int v2 = 0; v2 < wr; ++v2) {
                                        std::memcpy(
                                            &t3((static_cast<Eigen::Index>(kl) * d + pk) * d + a, (v1 * wr + v2) * cr),
                                            &y(pk * wr + v2, a * cr),
                                            static_cast<size_t>(cr) * sizeof(cd_t)
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            );
        } else {
            // Step A: t1(u1 * wl * cl + u2 * cl + kl, (pb * d + a) * cr + br) = E_L^T * conj(A)
            Eigen::Map<const RowMatXcd> e_mat(env.data(), cl, wl2 * cl);
            Eigen::Map<const RowMatXcd> a_mat(ak.data.data(), cl, d * d * cr);
            RowMatXcd t1 = e_mat.transpose() * a_mat.conjugate();  // (wl * n_u2k) x (d * d * cr)

            // Step B: apply top MPO W(u1, pb, pm, v1) sparsely -> t2(v1 * n_u2k + idx, pm * d * cr + a * cr + br)
            RowMatXcd t2 = RowMatXcd::Zero(wr * n_u2k, d * d * cr);
            const int64_t work_b = static_cast<int64_t>(sp.entries.size()) * n_u2k * d * cr;
            parallel_for_persistent_chunks(
                static_cast<size_t>(n_u2k), 8, work_b, 2097152,
                [&](size_t idx_lo, size_t idx_hi, size_t, size_t) {
                    for (const auto& e1 : sp.entries) {
                        for (int idx = static_cast<int>(idx_lo); idx < static_cast<int>(idx_hi); ++idx) {
                            t2.block(e1.v * n_u2k + idx, e1.pi * d * cr, 1, d * cr).noalias() +=
                                e1.val * t1.block(e1.u * n_u2k + idx, e1.po * d * cr, 1, d * cr);
                        }
                    }
                }
            );

            // Step C: apply bottom MPO W(u2, pm, pk, v2) sparsely -> t3((kl * d + pk) * d + a, (v1 * wr + v2) * cr + br)
            t3.setZero();
            const int64_t work_c = static_cast<int64_t>(sp.entries.size()) * wr * cl * d * cr;
            parallel_for_persistent_chunks(
                static_cast<size_t>(cl), 8, work_c, 2097152,
                [&](size_t kl_lo, size_t kl_hi, size_t, size_t) {
                    for (const auto& e2 : sp.entries) {
                        for (int v1 = 0; v1 < wr; ++v1) {
                            const int base_t2 = v1 * n_u2k + e2.u * cl;
                            const int col_t3 = (v1 * wr + e2.v) * cr;
                            for (int kl = static_cast<int>(kl_lo); kl < static_cast<int>(kl_hi); ++kl) {
                                for (int a = 0; a < d; ++a) {
                                    t3.block((kl * d + e2.pi) * d + a, col_t3, 1, cr).noalias() +=
                                        e2.val * t2.block(base_t2 + kl, (e2.po * d + a) * cr, 1, cr);
                                }
                            }
                        }
                    }
                }
            );
        }

        // Step D: contract ket A(kl * d * d, kr=cr) -> m_next(v12 * cr + br, kr) -> permute to E_next(br, v12, kr)
        Eigen::Map<const RowMatXcd> ak_ket(ak.data.data(), cl * d * d, cr);
        RowMatXcd m_next = t3.transpose() * ak_ket;  // (wr2 * cr) x cr
        std::vector<cd_t> env_next(static_cast<size_t>(cr) * wr2 * cr);
        for (int v12 = 0; v12 < wr2; ++v12) {
            for (int br = 0; br < cr; ++br) {
                std::memcpy(
                    &env_next[(static_cast<size_t>(br) * wr2 + v12) * cr],
                    &m_next(v12 * cr + br, 0),
                    static_cast<size_t>(cr) * sizeof(cd_t)
                );
            }
        }
        env = std::move(env_next);
    }
    return std::real(env[0]);
}

inline double expectation_super_physical_mpo_sq_cpp(
    const std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<MpoSiteTensorCpp>& mpo
) {
    return expectation_super_physical_mpo_sq_sparse_cpp(tensors, build_sparse_mpo_sites_cpp(mpo));
}

// Fast 4-channel FSA pass for (<sum_i A_i>, <sum_{i,j} A_i B_j>) on super-site MPS
inline std::pair<double, double> expectation_super_one_body_sum_and_cov_cpp(
    const std::vector<SuperSiteTensorCpp>& tensors,
    const std::vector<RowMatXcd>& ops_a,
    const std::vector<RowMatXcd>& ops_b
) {
    const int n = static_cast<int>(tensors.size());
    const int d = tensors[0].d;
    RowMatXcd id_d = RowMatXcd::Identity(d, d);
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (int k = 0; k < n; ++k) {
        const RowMatXcd& oa = ops_a[static_cast<size_t>(k)];
        const RowMatXcd& ob = ops_b[static_cast<size_t>(k)];
        RowMatXcd oab = oa * ob;
        MpoSiteTensorCpp w((k == 0 ? 1 : 4), d, (k == n - 1 ? 2 : 4), cd_t(0.0, 0.0));
        auto put_mat = [&](int u, int v, const RowMatXcd& m) {
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) w.at(u, po, pi, v) = m(po, pi);
            }
        };
        if (k == 0) {
            put_mat(0, 0, id_d);
            put_mat(0, 1, oa);
            put_mat(0, 2, ob);
            put_mat(0, 3, oab);
        } else if (k == n - 1) {
            put_mat(0, 0, oa);
            put_mat(1, 0, id_d);
            put_mat(0, 1, oab);
            put_mat(1, 1, ob);
            put_mat(2, 1, oa);
            put_mat(3, 1, id_d);
        } else {
            put_mat(0, 0, id_d);
            put_mat(0, 1, oa);
            put_mat(0, 2, ob);
            put_mat(0, 3, oab);
            put_mat(1, 1, id_d);
            put_mat(1, 3, ob);
            put_mat(2, 2, id_d);
            put_mat(2, 3, oa);
            put_mat(3, 3, id_d);
        }
        env = update_left_super_env(env, tensors[static_cast<size_t>(k)], w, false);
    }
    return {std::real(env.at(0, 0, 0)), std::real(env.at(0, 1, 0))};
}

// --- Pure-State 3-Axis MPS Kernels for METTS ---

inline void svd_split_pure_two_site_cpp(
    const RowMatXcd& theta_mat,
    int cl,
    int d,
    int cr,
    int chi_max,
    bool right_dir,
    PureSiteTensorCpp& a_l_out,
    PureSiteTensorCpp& a_r_out,
    double& norm_factor_out,
    double& s_vn_out,
    double svd_cutoff = 1.0e-13
) {
    const double raw_norm = theta_mat.norm();
    if (raw_norm <= 1.0e-30) throw std::runtime_error("Pure METTS state collapsed to zero norm in C++20 SVD.");
    RowMatXcd mat = theta_mat / raw_norm;
    RowMatXcd u_m, vh_m;
    Eigen::VectorXd sv;
    thin_svd_rowmat(mat, u_m, sv, vh_m);
    const double thresh = svd_cutoff * sv(0);
    int keep = 0;
    for (Eigen::Index i = 0; i < sv.size() && keep < chi_max; ++i) {
        if (sv(i) > thresh) ++keep;
    }
    keep = std::max(1, keep);
    Eigen::VectorXd s_k = sv.head(keep);
    const double s_norm = s_k.norm();
    s_k /= s_norm;
    double s_vn = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double p = s_k(i) * s_k(i);
        if (p > 1.0e-16) s_vn -= p * std::log(p);
    }
    a_l_out = PureSiteTensorCpp(cl, d, keep);
    a_r_out = PureSiteTensorCpp(keep, d, cr);
    if (right_dir) {
        RowMatXcd u_k = u_m.leftCols(keep);
        RowMatXcd vr_k = s_k.cast<cd_t>().asDiagonal() * vh_m.topRows(keep);
        std::memcpy(a_l_out.data.data(), u_k.data(), a_l_out.data.size() * sizeof(cd_t));
        std::memcpy(a_r_out.data.data(), vr_k.data(), a_r_out.data.size() * sizeof(cd_t));
    } else {
        RowMatXcd ul_k = u_m.leftCols(keep) * s_k.cast<cd_t>().asDiagonal();
        RowMatXcd vh_k = vh_m.topRows(keep);
        std::memcpy(a_l_out.data.data(), ul_k.data(), a_l_out.data.size() * sizeof(cd_t));
        std::memcpy(a_r_out.data.data(), vh_k.data(), a_r_out.data.size() * sizeof(cd_t));
    }
    norm_factor_out = raw_norm * s_norm;
    s_vn_out = s_vn;
}

inline Env3TensorCpp update_left_pure_env(
    const Env3TensorCpp& l_env,
    const PureSiteTensorCpp& a_site,
    const MpoSiteTensorCpp& w_mpo
) {
    const int bl = a_site.cl, d = a_site.d, br = a_site.cr;
    const int wl = w_mpo.wl, wr = w_mpo.wr, kl = l_env.d2;
    Eigen::Map<const RowMatXcd> l_mat(l_env.data.data(), bl, wl * kl);
    Eigen::Map<const RowMatXcd> a_mat(a_site.data.data(), bl, d * br);
    RowMatXcd t1_mat = l_mat.transpose() * a_mat.conjugate();  // (wl * kl) x (d * br)

    RowMatXcd t2_mat = RowMatXcd::Zero(kl * d, br * wr);
    for (int u = 0; u < wl; ++u) {
        for (int pb = 0; pb < d; ++pb) {
            for (int pk = 0; pk < d; ++pk) {
                for (int v = 0; v < wr; ++v) {
                    const cd_t wv = w_mpo.at(u, pb, pk, v);
                    if (std::norm(wv) <= 1.0e-32) continue;
                    for (int k = 0; k < kl; ++k) {
                        const cd_t* src = &t1_mat(u * kl + k, pb * br);
                        for (int b_r = 0; b_r < br; ++b_r) {
                            t2_mat(k * d + pk, b_r * wr + v) += wv * src[b_r];
                        }
                    }
                }
            }
        }
    }
    Env3TensorCpp out(br, wr, br, cd_t(0.0, 0.0));
    Eigen::Map<const RowMatXcd> ak_mat(a_site.data.data(), kl * d, br);
    Eigen::Map<RowMatXcd> out_mat(out.data.data(), br * wr, br);
    out_mat.noalias() = t2_mat.transpose() * ak_mat;
    return out;
}

inline Env3TensorCpp update_right_pure_env(
    const Env3TensorCpp& r_env,
    const PureSiteTensorCpp& a_site,
    const MpoSiteTensorCpp& w_mpo
) {
    const int bl = a_site.cl, d = a_site.d, br = a_site.cr;
    const int wl = w_mpo.wl, wr = w_mpo.wr, kr = r_env.d2;
    Eigen::Map<const RowMatXcd> a_mat(a_site.data.data(), bl * d, br);
    Eigen::Map<const RowMatXcd> r_mat(r_env.data.data(), br, wr * kr);
    RowMatXcd t1_mat = a_mat.conjugate() * r_mat;  // (bl * d) x (wr * kr)

    RowMatXcd t2_mat = RowMatXcd::Zero(bl * wl, d * kr);
    for (int u = 0; u < wl; ++u) {
        for (int pb = 0; pb < d; ++pb) {
            for (int pk = 0; pk < d; ++pk) {
                for (int v = 0; v < wr; ++v) {
                    const cd_t wv = w_mpo.at(u, pb, pk, v);
                    if (std::norm(wv) <= 1.0e-32) continue;
                    for (int b_l = 0; b_l < bl; ++b_l) {
                        const cd_t* src = &t1_mat(b_l * d + pb, v * kr);
                        cd_t* dst = &t2_mat(b_l * wl + u, pk * kr);
                        for (int k = 0; k < kr; ++k) dst[k] += wv * src[k];
                    }
                }
            }
        }
    }
    Env3TensorCpp out(bl, wl, bl, cd_t(0.0, 0.0));
    Eigen::Map<const RowMatXcd> ak_mat(a_site.data.data(), bl, d * kr);
    Eigen::Map<RowMatXcd> out_mat(out.data.data(), bl * wl, bl);
    out_mat.noalias() = t2_mat * ak_mat.transpose();
    return out;
}

inline void cool_pure_cps_cpp(
    const std::vector<std::vector<cd_t>>& cps_kets,
    int d,
    double beta_meV_inv,
    double energy_scale_typ_meV,
    int chi_max,
    const std::string& evolver,
    double dbeta_max_in,
    const std::vector<RowMatXcd>& bond_hs,
    const std::vector<MpoSiteTensorCpp>& mpo_sites,
    std::vector<PureSiteTensorCpp>& mps_out,
    double& log_norm_out,
    std::vector<double>& ents_out
) {
    const int n = static_cast<int>(cps_kets.size());
    mps_out.resize(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        mps_out[static_cast<size_t>(k)] = PureSiteTensorCpp(1, d, 1);
        mps_out[static_cast<size_t>(k)].data = cps_kets[static_cast<size_t>(k)];
    }
    const double db_cap = (dbeta_max_in > 0.0) ? dbeta_max_in : (0.08 / std::max(1.0e-12, energy_scale_typ_meV));
    const bool use_tebd = (evolver == "tebd" || evolver == "tebd2");

    double beta_cur = 0.0;
    log_norm_out = 0.0;
    ents_out.assign(static_cast<size_t>(n - 1), 0.0);
    double cached_tau = -1.0;
    std::vector<RowMatXcd> gates_half;
    int n_steps_done = 0;

    while (beta_cur < beta_meV_inv - 1.0e-15) {
        double step_cap = db_cap;
        if (use_tebd) {
            if (beta_cur * energy_scale_typ_meV > 2.5) step_cap = std::min(2.5 * db_cap, std::max(db_cap, 0.05 * beta_cur));
        } else {
            if (beta_cur * energy_scale_typ_meV > 1.2) step_cap = std::min(12.0 * db_cap, std::max(db_cap, 0.14 * beta_cur));
        }
        const double rem = beta_meV_inv - beta_cur;
        double db_step = rem;
        if (rem > 1.25 * step_cap) {
            const int n_rem = std::max(1, static_cast<int>(std::ceil(rem / step_cap)));
            db_step = std::min(step_cap, rem / static_cast<double>(n_rem));
        }
        const double dtau = 0.5 * db_step;

        if (use_tebd) {
            if (std::abs(dtau - cached_tau) > 1.0e-15) {
                gates_half.clear();
                gates_half.reserve(bond_hs.size());
                for (const auto& hb : bond_hs) gates_half.push_back(exp_hermitian_matrix(hb, cd_t(0.5 * dtau, 0.0)));
                cached_tau = dtau;
            }
            for (int i = 0; i < n - 1; ++i) {
                const int cl = mps_out[static_cast<size_t>(i)].cl;
                const int cm = mps_out[static_cast<size_t>(i)].cr;
                const int cr = mps_out[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(mps_out[static_cast<size_t>(i)].data.data(), cl * d, cm);
                Eigen::Map<const RowMatXcd> mr(mps_out[static_cast<size_t>(i + 1)].data.data(), cm, d * cr);
                RowMatXcd th = ml * mr;  // (cl * d, d * cr)
                // Apply gate(d^2, d^2) to middle (d, d)
                RowMatXcd th_g = RowMatXcd::Zero(cl * d, d * cr);
                for (int l = 0; l < cl; ++l) {
                    RowMatXcd blk_in(d * d, cr);
                    for (int pL = 0; pL < d; ++pL) {
                        for (int pR = 0; pR < d; ++pR) {
                            blk_in.row(pL * d + pR) = th.block(l * d + pL, pR * cr, 1, cr);
                        }
                    }
                    RowMatXcd blk_out = gates_half[static_cast<size_t>(i)] * blk_in;
                    for (int pL = 0; pL < d; ++pL) {
                        for (int pR = 0; pR < d; ++pR) {
                            th_g.block(l * d + pL, pR * cr, 1, cr) = blk_out.row(pL * d + pR);
                        }
                    }
                }
                PureSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                svd_split_pure_two_site_cpp(th_g, cl, d, cr, chi_max, true, al, ar, nrm_s, s_vn);
                log_norm_out += std::log(nrm_s);
                ents_out[static_cast<size_t>(i)] = s_vn;
                mps_out[static_cast<size_t>(i)] = std::move(al);
                mps_out[static_cast<size_t>(i + 1)] = std::move(ar);
            }
            for (int i = n - 2; i >= 0; --i) {
                const int cl = mps_out[static_cast<size_t>(i)].cl;
                const int cm = mps_out[static_cast<size_t>(i)].cr;
                const int cr = mps_out[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(mps_out[static_cast<size_t>(i)].data.data(), cl * d, cm);
                Eigen::Map<const RowMatXcd> mr(mps_out[static_cast<size_t>(i + 1)].data.data(), cm, d * cr);
                RowMatXcd th = ml * mr;
                RowMatXcd th_g = RowMatXcd::Zero(cl * d, d * cr);
                for (int l = 0; l < cl; ++l) {
                    RowMatXcd blk_in(d * d, cr);
                    for (int pL = 0; pL < d; ++pL) {
                        for (int pR = 0; pR < d; ++pR) {
                            blk_in.row(pL * d + pR) = th.block(l * d + pL, pR * cr, 1, cr);
                        }
                    }
                    RowMatXcd blk_out = gates_half[static_cast<size_t>(i)] * blk_in;
                    for (int pL = 0; pL < d; ++pL) {
                        for (int pR = 0; pR < d; ++pR) {
                            th_g.block(l * d + pL, pR * cr, 1, cr) = blk_out.row(pL * d + pR);
                        }
                    }
                }
                PureSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                svd_split_pure_two_site_cpp(th_g, cl, d, cr, chi_max, false, al, ar, nrm_s, s_vn);
                log_norm_out += std::log(nrm_s);
                ents_out[static_cast<size_t>(i)] = s_vn;
                mps_out[static_cast<size_t>(i)] = std::move(al);
                mps_out[static_cast<size_t>(i + 1)] = std::move(ar);
            }
        } else if (evolver == "w1_mpo" || (evolver == "hybrid_w1_tdvp2" && (n_steps_done < 2 || beta_cur * energy_scale_typ_meV < 0.14))) {
            const int w1_sub = std::max(1, static_cast<int>(std::ceil(dtau * energy_scale_typ_meV / 0.03)));
            const double sub_dt = dtau / static_cast<double>(w1_sub);
            for (int sb = 0; sb < w1_sub; ++sb) {
                for (int pass = 0; pass < 2; ++pass) {
                    const cd_t alpha = (pass == 0) ? cd_t(0.5 * sub_dt, +0.5 * sub_dt) : cd_t(0.5 * sub_dt, -0.5 * sub_dt);
                    const int c_lim = (pass == 0) ? std::max(chi_max, std::min(2 * chi_max, chi_max + 6)) : chi_max;
                    const auto w_prop = build_zaletel_w1_mpo_cpp(mpo_sites, alpha);
                    const int chi_zip = std::max(8, 2 * c_lim);
                    std::vector<PureSiteTensorCpp> cur_list;
                    cur_list.reserve(static_cast<size_t>(n));
                    Env3TensorCpp carry(1, 1, 1, cd_t(1.0, 0.0));
                    for (int k = 0; k < n; ++k) {
                        const auto& ak = mps_out[static_cast<size_t>(k)];
                        const auto& wk = w_prop[static_cast<size_t>(k)];
                        const int cz = carry.d0, wl = carry.d1, cl = carry.d2, wr = wk.wr, cr = ak.cr;
                        Eigen::Map<const RowMatXcd> c_mat(carry.data.data(), cz * wl, cl);
                        Eigen::Map<const RowMatXcd> a_mat(ak.data.data(), cl, d * cr);
                        RowMatXcd t1 = c_mat * a_mat;
                        RowMatXcd fused = RowMatXcd::Zero(cz * d, wr * cr);
                        for (int u = 0; u < wl; ++u) {
                            for (int po = 0; po < d; ++po) {
                                for (int pi = 0; pi < d; ++pi) {
                                    for (int v = 0; v < wr; ++v) {
                                        const cd_t wv = wk.at(u, po, pi, v);
                                        if (std::norm(wv) <= 1.0e-32) continue;
                                        for (int z = 0; z < cz; ++z) {
                                            fused.block(z * d + po, v * cr, 1, cr).noalias() +=
                                                wv * t1.block(z * wl + u, pi * cr, 1, cr);
                                        }
                                    }
                                }
                            }
                        }
                        if (k < n - 1) {
                            const double nrm = fused.norm();
                            fused /= nrm;
                            log_norm_out += std::log(nrm);
                            RowMatXcd u_m, vh_m;
                            Eigen::VectorXd sv;
                            thin_svd_rowmat(fused, u_m, sv, vh_m);
                            const int kp = std::min(chi_zip, static_cast<int>(sv.size()));
                            Eigen::VectorXd s_k = sv.head(kp);
                            const double sn = s_k.norm();
                            log_norm_out += std::log(sn);
                            s_k /= sn;
                            RowMatXcd u_k = u_m.leftCols(kp);
                            RowMatXcd r_k = s_k.cast<cd_t>().asDiagonal() * vh_m.topRows(kp);
                            PureSiteTensorCpp qs(cz, d, kp);
                            std::memcpy(qs.data.data(), u_k.data(), qs.data.size() * sizeof(cd_t));
                            cur_list.push_back(std::move(qs));
                            carry = Env3TensorCpp(kp, wr, cr);
                            std::memcpy(carry.data.data(), r_k.data(), carry.data.size() * sizeof(cd_t));
                        } else {
                            const double nrm = fused.norm();
                            log_norm_out += std::log(nrm);
                            fused /= nrm;
                            PureSiteTensorCpp ls(cz, d, 1);
                            std::memcpy(ls.data.data(), fused.data(), ls.data.size() * sizeof(cd_t));
                            cur_list.push_back(std::move(ls));
                        }
                    }
                    for (int i = n - 2; i >= 0; --i) {
                        const auto& al = cur_list[static_cast<size_t>(i)];
                        const auto& ar = cur_list[static_cast<size_t>(i + 1)];
                        Eigen::Map<const RowMatXcd> ml(al.data.data(), al.cl * d, al.cr);
                        Eigen::Map<const RowMatXcd> mr(ar.data.data(), ar.cl, d * ar.cr);
                        RowMatXcd th = ml * mr;
                        PureSiteTensorCpp nl, nr;
                        double nrm_s = 1.0, s_vn = 0.0;
                        svd_split_pure_two_site_cpp(th, al.cl, d, ar.cr, c_lim, false, nl, nr, nrm_s, s_vn);
                        log_norm_out += std::log(nrm_s);
                        ents_out[static_cast<size_t>(i)] = s_vn;
                        cur_list[static_cast<size_t>(i)] = std::move(nl);
                        cur_list[static_cast<size_t>(i + 1)] = std::move(nr);
                    }
                    mps_out = std::move(cur_list);
                }
            }
        } else {
            // Pure 2-site Krylov TDVP sweep
            const cd_t c_half(0.5 * dtau, 0.0);
            std::vector<Env3TensorCpp> r_envs(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
            std::vector<Env3TensorCpp> l_envs(static_cast<size_t>(n + 1), Env3TensorCpp(1, 1, 1, cd_t(1.0, 0.0)));
            for (int k = n - 1; k >= 1; --k) {
                r_envs[static_cast<size_t>(k)] = update_right_pure_env(
                    r_envs[static_cast<size_t>(k + 1)], mps_out[static_cast<size_t>(k)], mpo_sites[static_cast<size_t>(k)]
                );
            }

            auto apply_pure_2site = [&](int i, int cl, int cr, const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                const auto& le = l_envs[static_cast<size_t>(i)];
                const auto& wl = mpo_sites[static_cast<size_t>(i)];
                const auto& wr = mpo_sites[static_cast<size_t>(i + 1)];
                const auto& re = r_envs[static_cast<size_t>(i + 2)];
                Eigen::Map<const RowMatXcd> l_mat(le.data.data(), cl * wl.wl, cl);
                Eigen::Map<const RowMatXcd> x_mat(x.data(), cl, d * d * cr);
                RowMatXcd t1 = l_mat * x_mat;  // (cl * wl) x (d^2 * cr)
                RowMatXcd t2 = RowMatXcd::Zero(cl * d * wl.wr, d * cr);
                for (int u = 0; u < wl.wl; ++u) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) {
                            for (int m = 0; m < wl.wr; ++m) {
                                const cd_t wv = wl.at(u, po, pi, m);
                                if (std::norm(wv) <= 1.0e-32) continue;
                                for (int bl = 0; bl < cl; ++bl) {
                                    t2.row((bl * d + po) * wl.wr + m).noalias() +=
                                        wv * t1.block(bl * wl.wl + u, pi * d * cr, 1, d * cr);
                                }
                            }
                        }
                    }
                }
                RowMatXcd t3 = RowMatXcd::Zero(cl * d * d, wr.wr * cr);
                for (int m = 0; m < wl.wr; ++m) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) {
                            for (int v = 0; v < wr.wr; ++v) {
                                const cd_t wv = wr.at(m, po, pi, v);
                                if (std::norm(wv) <= 1.0e-32) continue;
                                for (int bld = 0; bld < cl * d; ++bld) {
                                    t3.block(bld * d + po, v * cr, 1, cr).noalias() +=
                                        wv * t2.block(bld * wl.wr + m, pi * cr, 1, cr);
                                }
                            }
                        }
                    }
                }
                Eigen::Map<const RowMatXcd> r_mat(re.data.data(), cr, wr.wr * cr);
                y.resize(static_cast<size_t>(cl) * d * d * cr);
                Eigen::Map<RowMatXcd> y_mat(y.data(), cl * d * d, cr);
                y_mat.noalias() = t3 * r_mat.transpose();
            };

            auto apply_pure_1site = [&](const Env3TensorCpp& le, const MpoSiteTensorCpp& wc, const Env3TensorCpp& re,
                                        int cl, int cr, const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                Eigen::Map<const RowMatXcd> l_mat(le.data.data(), cl * wc.wl, cl);
                Eigen::Map<const RowMatXcd> x_mat(x.data(), cl, d * cr);
                RowMatXcd t1 = l_mat * x_mat;
                RowMatXcd t2 = RowMatXcd::Zero(cl * d, wc.wr * cr);
                for (int u = 0; u < wc.wl; ++u) {
                    for (int po = 0; po < d; ++po) {
                        for (int pi = 0; pi < d; ++pi) {
                            for (int v = 0; v < wc.wr; ++v) {
                                const cd_t wv = wc.at(u, po, pi, v);
                                if (std::norm(wv) <= 1.0e-32) continue;
                                for (int bl = 0; bl < cl; ++bl) {
                                    t2.block(bl * d + po, v * cr, 1, cr).noalias() +=
                                        wv * t1.block(bl * wc.wl + u, pi * cr, 1, cr);
                                }
                            }
                        }
                    }
                }
                Eigen::Map<const RowMatXcd> r_mat(re.data.data(), cr, wc.wr * cr);
                y.resize(static_cast<size_t>(cl) * d * cr);
                Eigen::Map<RowMatXcd> y_mat(y.data(), cl * d, cr);
                y_mat.noalias() = t2 * r_mat.transpose();
            };

            for (int i = 0; i < n - 1; ++i) {
                const int cl = mps_out[static_cast<size_t>(i)].cl;
                const int cm = mps_out[static_cast<size_t>(i)].cr;
                const int cr = mps_out[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(mps_out[static_cast<size_t>(i)].data.data(), cl * d, cm);
                Eigen::Map<const RowMatXcd> mr(mps_out[static_cast<size_t>(i + 1)].data.data(), cm, d * cr);
                RowMatXcd th = ml * mr;
                std::vector<cd_t> th_v(th.data(), th.data() + th.size()), th_ev;
                log_norm_out += krylov_exp_hermitian_vec(
                    [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) { apply_pure_2site(i, cl, cr, x, y); },
                    th_v, c_half, th_ev
                );
                Eigen::Map<const RowMatXcd> ev_map(th_ev.data(), cl * d, d * cr);
                PureSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                svd_split_pure_two_site_cpp(ev_map, cl, d, cr, chi_max, true, al, ar, nrm_s, s_vn);
                log_norm_out += std::log(nrm_s);
                ents_out[static_cast<size_t>(i)] = s_vn;
                mps_out[static_cast<size_t>(i)] = std::move(al);
                l_envs[static_cast<size_t>(i + 1)] = update_left_pure_env(
                    l_envs[static_cast<size_t>(i)], mps_out[static_cast<size_t>(i)], mpo_sites[static_cast<size_t>(i)]
                );
                if (i < n - 2) {
                    const int kp = ar.cl;
                    std::vector<cd_t> c_back;
                    log_norm_out += krylov_exp_hermitian_vec(
                        [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                            apply_pure_1site(l_envs[static_cast<size_t>(i + 1)], mpo_sites[static_cast<size_t>(i + 1)],
                                             r_envs[static_cast<size_t>(i + 2)], kp, cr, x, y);
                        },
                        ar.data, -c_half, c_back
                    );
                    ar.data = std::move(c_back);
                }
                mps_out[static_cast<size_t>(i + 1)] = std::move(ar);
            }
            for (int i = n - 2; i >= 0; --i) {
                const int cl = mps_out[static_cast<size_t>(i)].cl;
                const int cm = mps_out[static_cast<size_t>(i)].cr;
                const int cr = mps_out[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(mps_out[static_cast<size_t>(i)].data.data(), cl * d, cm);
                Eigen::Map<const RowMatXcd> mr(mps_out[static_cast<size_t>(i + 1)].data.data(), cm, d * cr);
                RowMatXcd th = ml * mr;
                std::vector<cd_t> th_v(th.data(), th.data() + th.size()), th_ev;
                log_norm_out += krylov_exp_hermitian_vec(
                    [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) { apply_pure_2site(i, cl, cr, x, y); },
                    th_v, c_half, th_ev
                );
                Eigen::Map<const RowMatXcd> ev_map(th_ev.data(), cl * d, d * cr);
                PureSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                svd_split_pure_two_site_cpp(ev_map, cl, d, cr, chi_max, false, al, ar, nrm_s, s_vn);
                log_norm_out += std::log(nrm_s);
                ents_out[static_cast<size_t>(i)] = s_vn;
                mps_out[static_cast<size_t>(i + 1)] = std::move(ar);
                r_envs[static_cast<size_t>(i + 1)] = update_right_pure_env(
                    r_envs[static_cast<size_t>(i + 2)], mps_out[static_cast<size_t>(i + 1)], mpo_sites[static_cast<size_t>(i + 1)]
                );
                if (i > 0) {
                    const int kp = al.cr;
                    std::vector<cd_t> c_back;
                    log_norm_out += krylov_exp_hermitian_vec(
                        [&](const std::vector<cd_t>& x, std::vector<cd_t>& y) {
                            apply_pure_1site(l_envs[static_cast<size_t>(i)], mpo_sites[static_cast<size_t>(i)],
                                             r_envs[static_cast<size_t>(i + 1)], cl, kp, x, y);
                        },
                        al.data, -c_half, c_back
                    );
                    al.data = std::move(c_back);
                }
                mps_out[static_cast<size_t>(i)] = std::move(al);
            }
        }
        beta_cur += db_step;
        ++n_steps_done;
    }
}

inline double expectation_pure_mpo_cpp(
    const std::vector<PureSiteTensorCpp>& mps,
    const std::vector<MpoSiteTensorCpp>& mpo
) {
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (size_t k = 0; k < mps.size(); ++k) env = update_left_pure_env(env, mps[k], mpo[k]);
    return std::real(env.at(0, 0, 0));
}

inline double expectation_pure_mpo_sq_cpp(
    const std::vector<PureSiteTensorCpp>& mps,
    const std::vector<MpoSiteTensorCpp>& mpo
) {
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (size_t k = 0; k < mps.size(); ++k) {
        const auto& w = mpo[k];
        const int wl = w.wl, d = w.d, wr = w.wr;
        MpoSiteTensorCpp w2(wl * wl, d, wr * wr, cd_t(0.0, 0.0));
        for (int u1 = 0; u1 < wl; ++u1) {
            for (int u2 = 0; u2 < wl; ++u2) {
                for (int pb = 0; pb < d; ++pb) {
                    for (int pm = 0; pm < d; ++pm) {
                        for (int v1 = 0; v1 < wr; ++v1) {
                            const cd_t wv1 = w.at(u1, pb, pm, v1);
                            if (std::norm(wv1) <= 1.0e-32) continue;
                            for (int pk = 0; pk < d; ++pk) {
                                for (int v2 = 0; v2 < wr; ++v2) {
                                    w2.at(u1 * wl + u2, pb, pk, v1 * wr + v2) += wv1 * w.at(u2, pm, pk, v2);
                                }
                            }
                        }
                    }
                }
            }
        }
        env = update_left_pure_env(env, mps[k], w2);
    }
    return std::real(env.at(0, 0, 0));
}

inline std::pair<double, double> expectation_pure_one_body_sum_and_cov_cpp(
    const std::vector<PureSiteTensorCpp>& mps,
    const std::vector<RowMatXcd>& ops_a,
    const std::vector<RowMatXcd>& ops_b
) {
    const int n = static_cast<int>(mps.size());
    const int d = mps[0].d;
    RowMatXcd id_d = RowMatXcd::Identity(d, d);
    Env3TensorCpp env(1, 1, 1, cd_t(1.0, 0.0));
    for (int k = 0; k < n; ++k) {
        const RowMatXcd& oa = ops_a[static_cast<size_t>(k)];
        const RowMatXcd& ob = ops_b[static_cast<size_t>(k)];
        RowMatXcd oab = oa * ob;
        MpoSiteTensorCpp w((k == 0 ? 1 : 4), d, (k == n - 1 ? 2 : 4), cd_t(0.0, 0.0));
        auto put_mat = [&](int u, int v, const RowMatXcd& m) {
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) w.at(u, po, pi, v) = m(po, pi);
            }
        };
        if (k == 0) {
            put_mat(0, 0, id_d);
            put_mat(0, 1, oa);
            put_mat(0, 2, ob);
            put_mat(0, 3, oab);
        } else if (k == n - 1) {
            put_mat(0, 0, oa);
            put_mat(1, 0, id_d);
            put_mat(0, 1, oab);
            put_mat(1, 1, ob);
            put_mat(2, 1, oa);
            put_mat(3, 1, id_d);
        } else {
            put_mat(0, 0, id_d);
            put_mat(0, 1, oa);
            put_mat(0, 2, ob);
            put_mat(0, 3, oab);
            put_mat(1, 1, id_d);
            put_mat(1, 3, ob);
            put_mat(2, 2, id_d);
            put_mat(2, 3, oa);
            put_mat(3, 3, id_d);
        }
        env = update_left_pure_env(env, mps[static_cast<size_t>(k)], w);
    }
    return {std::real(env.at(0, 0, 0)), std::real(env.at(0, 1, 0))};
}

// All-sites super-MPS overlap sweep `<Psi_bra | (A_{j,phys} (x) I_anc) | Phi_ket>` for all j = 0 .. N-1 in O(N * chi^3 * d^2)!
inline std::vector<cd_t> measure_all_sites_super_overlap_cpp(
    const std::vector<SuperSiteTensorCpp>& psi_bra,
    const std::vector<SuperSiteTensorCpp>& phi_ket,
    const std::vector<RowMatXcd>& site_ops_a
) {
    const int n = static_cast<int>(psi_bra.size());
    const int d = psi_bra[0].d;
    const int d2 = d * d;
    std::vector<RowMatXcd> r_ov(static_cast<size_t>(n + 1));
    r_ov[static_cast<size_t>(n)] = RowMatXcd::Ones(1, 1);

    for (int k = n - 1; k >= 1; --k) {
        const auto& b = psi_bra[static_cast<size_t>(k)];
        const auto& kt = phi_ket[static_cast<size_t>(k)];
        // t1(bl * d2, kr) = conj(b(bl * d2, br)) * r_ov[k+1](br, kr)
        Eigen::Map<const RowMatXcd> b_mat(b.data.data(), b.cl * d2, b.cr);
        RowMatXcd t1 = b_mat.conjugate() * r_ov[static_cast<size_t>(k + 1)];  // (b.cl * d2) x kt.cr
        // r_ov[k](b.cl, kt.cl): contract over (p, a, kt.cr)
        RowMatXcd rk = RowMatXcd::Zero(b.cl, kt.cl);
        Eigen::Map<const RowMatXcd> k_mat(kt.data.data(), kt.cl, d2 * kt.cr);
        for (int bl = 0; bl < b.cl; ++bl) {
            Eigen::Map<const RowMatXcd> t1_blk(t1.data() + static_cast<size_t>(bl) * d2 * kt.cr, 1, d2 * kt.cr);
            rk.row(bl).noalias() = (k_mat * t1_blk.transpose()).transpose();
        }
        r_ov[static_cast<size_t>(k)] = std::move(rk);
    }

    std::vector<cd_t> vals(static_cast<size_t>(n), cd_t(0.0, 0.0));
    RowMatXcd l_ov = RowMatXcd::Ones(1, 1);
    for (int j = 0; j < n; ++j) {
        const auto& b = psi_bra[static_cast<size_t>(j)];
        const auto& kt = phi_ket[static_cast<size_t>(j)];
        const RowMatXcd& op_a = site_ops_a[static_cast<size_t>(j)];
        // lb(kl, d2 * br) = l_ov(bl, kl)^T * conj(b(bl, d2 * br))
        Eigen::Map<const RowMatXcd> b_mat(b.data.data(), b.cl, d2 * b.cr);
        RowMatXcd lb = l_ov.transpose() * b_mat.conjugate();  // (kt.cl) x (d2 * b.cr)

        // 1. Measure site j with op_a(p_bra, p_ket) (identity on ancilla a)
        RowMatXcd mid_op = RowMatXcd::Zero(b.cr, kt.cr);
        for (int pb = 0; pb < d; ++pb) {
            for (int pk = 0; pk < d; ++pk) {
                const cd_t av = op_a(pb, pk);
                if (std::norm(av) <= 1.0e-32) continue;
                for (int kl = 0; kl < kt.cl; ++kl) {
                    for (int a = 0; a < d; ++a) {
                        const cd_t* lb_ptr = &lb(kl, (pb * d + a) * b.cr);
                        const cd_t* kt_ptr = &kt.data[((static_cast<size_t>(kl) * d + pk) * d + a) * kt.cr];
                        Eigen::Map<const Eigen::RowVectorXcd> v_l(lb_ptr, b.cr);
                        Eigen::Map<const Eigen::RowVectorXcd> v_k(kt_ptr, kt.cr);
                        mid_op.noalias() += av * (v_l.transpose() * v_k);
                    }
                }
            }
        }
        vals[static_cast<size_t>(j)] = (mid_op.cwiseProduct(r_ov[static_cast<size_t>(j + 1)])).sum();

        // 2. Advance l_ov(br, kr) across site j with identity on (p, a)
        if (j < n - 1) {
            RowMatXcd l_nxt = RowMatXcd::Zero(b.cr, kt.cr);
            for (int kl = 0; kl < kt.cl; ++kl) {
                Eigen::Map<const RowMatXcd> lb_blk(&lb(kl, 0), d2, b.cr);
                Eigen::Map<const RowMatXcd> kt_blk(&kt.data[static_cast<size_t>(kl) * d2 * kt.cr], d2, kt.cr);
                l_nxt.noalias() += lb_blk.transpose() * kt_blk;
            }
            l_ov = std::move(l_nxt);
        }
    }
    return vals;
}

inline std::vector<std::vector<cd_t>> measure_multi_axes_sites_super_overlap_cpp(
    const std::vector<SuperSiteTensorCpp>& psi_bra,
    const std::vector<SuperSiteTensorCpp>& phi_ket,
    const std::vector<std::vector<RowMatXcd>>& ops_axes
) {
    const int n = static_cast<int>(psi_bra.size());
    const size_t n_ax = ops_axes.size();
    const int d = psi_bra[0].d;
    const int d2 = d * d;
    std::vector<RowMatXcd> r_ov(static_cast<size_t>(n + 1));
    r_ov[static_cast<size_t>(n)] = RowMatXcd::Ones(1, 1);

    for (int k = n - 1; k >= 1; --k) {
        const auto& b = psi_bra[static_cast<size_t>(k)];
        const auto& kt = phi_ket[static_cast<size_t>(k)];
        Eigen::Map<const RowMatXcd> b_mat(b.data.data(), b.cl * d2, b.cr);
        RowMatXcd t1 = b_mat.conjugate() * r_ov[static_cast<size_t>(k + 1)];
        RowMatXcd rk = RowMatXcd::Zero(b.cl, kt.cl);
        Eigen::Map<const RowMatXcd> k_mat(kt.data.data(), kt.cl, d2 * kt.cr);
        for (int bl = 0; bl < b.cl; ++bl) {
            Eigen::Map<const RowMatXcd> t1_blk(t1.data() + static_cast<size_t>(bl) * d2 * kt.cr, 1, d2 * kt.cr);
            rk.row(bl).noalias() = (k_mat * t1_blk.transpose()).transpose();
        }
        r_ov[static_cast<size_t>(k)] = std::move(rk);
    }

    std::vector<std::vector<cd_t>> vals_axes(n_ax, std::vector<cd_t>(static_cast<size_t>(n), cd_t(0.0, 0.0)));
    RowMatXcd l_ov = RowMatXcd::Ones(1, 1);
    for (int j = 0; j < n; ++j) {
        const auto& b = psi_bra[static_cast<size_t>(j)];
        const auto& kt = phi_ket[static_cast<size_t>(j)];
        Eigen::Map<const RowMatXcd> b_mat(b.data.data(), b.cl, d2 * b.cr);
        RowMatXcd lb = l_ov.transpose() * b_mat.conjugate();

        for (size_t ax = 0; ax < n_ax; ++ax) {
            const RowMatXcd& op_a = ops_axes[ax][static_cast<size_t>(j)];
            RowMatXcd mid_op = RowMatXcd::Zero(b.cr, kt.cr);
            for (int pb = 0; pb < d; ++pb) {
                for (int pk = 0; pk < d; ++pk) {
                    const cd_t av = op_a(pb, pk);
                    if (std::norm(av) <= 1.0e-32) continue;
                    for (int kl = 0; kl < kt.cl; ++kl) {
                        for (int a = 0; a < d; ++a) {
                            const cd_t* lb_ptr = &lb(kl, (pb * d + a) * b.cr);
                            const cd_t* kt_ptr = &kt.data[((static_cast<size_t>(kl) * d + pk) * d + a) * kt.cr];
                            Eigen::Map<const Eigen::RowVectorXcd> v_l(lb_ptr, b.cr);
                            Eigen::Map<const Eigen::RowVectorXcd> v_k(kt_ptr, kt.cr);
                            mid_op.noalias() += av * (v_l.transpose() * v_k);
                        }
                    }
                }
            }
            vals_axes[ax][static_cast<size_t>(j)] = (mid_op.cwiseProduct(r_ov[static_cast<size_t>(j + 1)])).sum();
        }

        if (j < n - 1) {
            RowMatXcd l_nxt = RowMatXcd::Zero(b.cr, kt.cr);
            for (int kl = 0; kl < kt.cl; ++kl) {
                Eigen::Map<const RowMatXcd> lb_blk(&lb(kl, 0), d2, b.cr);
                Eigen::Map<const RowMatXcd> kt_blk(&kt.data[static_cast<size_t>(kl) * d2 * kt.cr], d2, kt.cr);
                l_nxt.noalias() += lb_blk.transpose() * kt_blk;
            }
            l_ov = std::move(l_nxt);
        }
    }
    return vals_axes;
}

}  // namespace detail_thermo

// ============================================================================
// Public C++20 Structures & Kernels
// ============================================================================

struct PurificationHamiltonianInputCpp {
    int num_sites = 0;
    int d = 2;
    double const_shift_meV = 0.0;
    double u_inf_meV = 0.0;
    double energy_scale_typical_meV = 1.0;
    std::vector<RowMatXcd> bond_hs;
    std::vector<MpoSiteTensorCpp> mpo_sites;
    std::array<std::vector<RowMatXcd>, 3> mag_site_ops;
    std::array<std::vector<MpoSiteTensorCpp>, 3> mag_mpos;
    std::array<bool, 3> mag_commutes = {false, false, false};
    std::vector<SuperSiteTensorCpp> init_tensors;
    bool has_init_ln_z0 = false;
    double init_ln_z0 = 0.0;
    std::vector<int> super_site_dq;
    std::vector<std::vector<int>> init_bond_charges;
};

struct PurificationTrajectoryOutCpp {
    Eigen::VectorXd ln_z;
    Eigen::VectorXd u_tot;
    Eigen::VectorXd var_h;
    Eigen::VectorXd du_dbeta;
    Eigen::MatrixXd mag_tot;       // (M, 3)
    Eigen::MatrixXd cov_comm_flat; // (M, 9)
    Eigen::VectorXd half_s;
    Eigen::VectorXd max_s;
    Eigen::VectorXi max_chi;
    int moves = 0;
    double max_discarded_weight = 0.0;
    double cumulative_discarded_weight = 0.0;
    std::vector<std::vector<SuperSiteTensorCpp>> saved_states;  // populated when save_states == true
};

inline PurificationTrajectoryOutCpp cool_purification_trajectory_cpp(
    const PurificationHamiltonianInputCpp& ham,
    const std::vector<double>& betas_asc,
    int chi_max,
    const std::string& evolver,
    const std::string& ancilla_gauge,
    bool use_u1_symmetry,
    const std::vector<int>& u1_charges,
    double dbeta_max_in,
    int n_disentangle_iters,
    bool measure_energy_and_c,
    bool save_states = false,
    bool publish_stm = false,
    const std::vector<int>& asc_to_orig_idx = {},
    int progress_offset = 0,
    int progress_total = 0,
    const std::string& phase_prefix = "cooling_tfd"
) {
    const int n = ham.num_sites;
    const int d = ham.d;
    const int d2 = d * d;
    const int m_pts = static_cast<int>(betas_asc.size());

    // Initialize either from caller-provided projected TFD (e.g. canonical-N_e t-J)
    // or standard chi = 1 |TFD(0)> = prod_i (1/sqrt(d)) sum_s |s>_p |s>_a
    const bool has_custom_init = !ham.init_tensors.empty();
    std::vector<SuperSiteTensorCpp> tensors;
    if (has_custom_init) {
        if (static_cast<int>(ham.init_tensors.size()) != n) {
            throw std::invalid_argument("PurificationHamiltonianInputCpp.init_tensors size mismatch with num_sites.");
        }
        tensors = ham.init_tensors;
    } else {
        tensors.assign(static_cast<size_t>(n), SuperSiteTensorCpp(1, d, 1));
        const double inv_rt_d = 1.0 / std::sqrt(static_cast<double>(d));
        for (int k = 0; k < n; ++k) {
            for (int s = 0; s < d; ++s) tensors[static_cast<size_t>(k)].at(0, s, s, 0) = cd_t(inv_rt_d, 0.0);
        }
    }
    const double ln_z_0 = ham.has_init_ln_z0 ? ham.init_ln_z0 : (static_cast<double>(n) * std::log(static_cast<double>(d)));
    std::vector<std::vector<int>> bond_charges(static_cast<size_t>(n + 1), std::vector<int>{0});
    const bool use_charge_blocks = (static_cast<int>(ham.super_site_dq.size()) == d2 &&
                                    static_cast<int>(ham.init_bond_charges.size()) == n + 1);
    if (use_charge_blocks) {
        bond_charges = ham.init_bond_charges;
    }
    std::vector<std::vector<int>>* bc_ptr = use_charge_blocks ? &bond_charges : nullptr;
    const std::vector<int>* dq_ptr = use_charge_blocks ? &ham.super_site_dq : nullptr;

    // Pre-index sparse MPO representations once per trajectory!
    const auto sp_mpo_sites = build_sparse_mpo_sites_cpp(ham.mpo_sites);
    std::array<std::vector<SparseMpoSiteCpp>, 3> sp_mag_mpos;
    for (int a = 0; a < 3; ++a) {
        if (static_cast<int>(ham.mag_mpos[static_cast<size_t>(a)].size()) == n) {
            sp_mag_mpos[static_cast<size_t>(a)] =
                build_sparse_mpo_sites_cpp(ham.mag_mpos[static_cast<size_t>(a)]);
        }
    }

    // U(1) ancilla 2-site sectors (sum of two ancilla charges q(aL) + q(aR))
    std::vector<std::vector<int>> u1_anc_sec;
    if (!u1_charges.empty()) {
        std::map<int, std::vector<int>> by_q;
        for (int aL = 0; aL < d; ++aL) {
            for (int aR = 0; aR < d; ++aR) {
                by_q[u1_charges[static_cast<size_t>(aL)] + u1_charges[static_cast<size_t>(aR)]].push_back(aL * d + aR);
            }
        }
        for (auto& kv : by_q) u1_anc_sec.push_back(std::move(kv.second));
    }

    const double db_cap = (dbeta_max_in > 0.0) ? dbeta_max_in : (0.06 / std::max(1.0e-12, ham.energy_scale_typical_meV));
    const bool use_tebd = (evolver == "tebd" || evolver == "tebd2" || evolver == "tebd4");
    const bool use_w1_mpo = (evolver == "w1_mpo");
    const bool use_tdvp1_only = (evolver == "tdvp1");
    const bool use_hybrid_w1_tdvp2 = (evolver == "hybrid_w1_tdvp2");
    const bool use_hybrid_tdvp = (evolver == "hybrid_tdvp" || evolver == "hybrid_w1_tdvp2_tdvp1");
    const bool use_yoshida4 = (evolver == "tebd4");
    const double w1_y = 1.0 / (2.0 - std::cbrt(2.0));
    const double w0_y = 1.0 - 2.0 * w1_y;

    PurificationTrajectoryOutCpp out;
    out.ln_z = Eigen::VectorXd::Zero(m_pts);
    out.u_tot = Eigen::VectorXd::Zero(m_pts);
    out.var_h = Eigen::VectorXd::Zero(m_pts);
    out.du_dbeta = Eigen::VectorXd::Constant(m_pts, std::numeric_limits<double>::quiet_NaN());
    out.mag_tot = Eigen::MatrixXd::Zero(m_pts, 3);
    out.cov_comm_flat = Eigen::MatrixXd::Zero(m_pts, 9);
    out.half_s = Eigen::VectorXd::Zero(m_pts);
    out.max_s = Eigen::VectorXd::Zero(m_pts);
    out.max_chi = Eigen::VectorXi::Ones(m_pts);
    if (save_states) out.saved_states.resize(static_cast<size_t>(m_pts));

    double beta_cur = 0.0;
    double log_psi_norm = 0.0;
    double int_u_dbeta = 0.0;
    double u_prev_step = (has_custom_init && measure_energy_and_c && !use_tebd)
                             ? detail_thermo::expectation_super_physical_mpo_sparse_cpp(tensors, sp_mpo_sites)
                             : ham.u_inf_meV;
    double var_prev_step = (measure_energy_and_c && !use_tebd)
                               ? std::max(0.0, detail_thermo::expectation_super_physical_mpo_sq_sparse_cpp(tensors, sp_mpo_sites) - u_prev_step * u_prev_step)
                               : 0.0;
    double last_du_dbeta = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> last_ents(static_cast<size_t>(std::max(1, n - 1)), 0.0);
    int tdvp_saturated_steps = 0;

    auto run_h = current_thread_run_handle();

    auto run_one_tebd_strang = [&](double dtau_tot, const std::string& g_active) {
        std::vector<RowMatXcd> gates_h;
        gates_h.reserve(ham.bond_hs.size());
        for (const auto& hb : ham.bond_hs) {
            gates_h.push_back(detail_thermo::exp_hermitian_matrix(hb, cd_t(0.5 * dtau_tot, 0.0)));
        }
        std::vector<int> q_mid;
        for (int i = 0; i < n - 1; ++i) {
            const int cl = tensors[static_cast<size_t>(i)].cl;
            const int cm = tensors[static_cast<size_t>(i)].cr;
            const int cr = tensors[static_cast<size_t>(i + 1)].cr;
            Eigen::Map<const RowMatXcd> ml(tensors[static_cast<size_t>(i)].data.data(), cl * d2, cm);
            Eigen::Map<const RowMatXcd> mr(tensors[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
            RowMatXcd th = ml * mr;
            RowMatXcd th_g;
            detail_thermo::apply_two_site_gate_super(gates_h[static_cast<size_t>(i)], nullptr, th, cl, d, cr, th_g);
            SuperSiteTensorCpp al, ar;
            double nrm_s = 1.0, s_vn = 0.0, disc_w = 0.0;
            detail_thermo::svd_split_super_two_site_cpp(
                th_g, cl, d, cr, chi_max, true, use_u1_symmetry, u1_charges,
                bond_charges[static_cast<size_t>(i)], bond_charges[static_cast<size_t>(i + 2)],
                al, ar, nrm_s, s_vn, q_mid, 1.0e-13, &disc_w
            );
            if (disc_w > out.max_discarded_weight) out.max_discarded_weight = disc_w;
            out.cumulative_discarded_weight += disc_w;
            tensors[static_cast<size_t>(i)] = std::move(al);
            tensors[static_cast<size_t>(i + 1)] = std::move(ar);
            if (use_u1_symmetry && !q_mid.empty()) bond_charges[static_cast<size_t>(i + 1)] = q_mid;
            log_psi_norm += std::log(nrm_s);
            last_ents[static_cast<size_t>(i)] = s_vn;
        }
        for (int i = n - 2; i >= 0; --i) {
            const int cl = tensors[static_cast<size_t>(i)].cl;
            const int cm = tensors[static_cast<size_t>(i)].cr;
            const int cr = tensors[static_cast<size_t>(i + 1)].cr;
            Eigen::Map<const RowMatXcd> ml(tensors[static_cast<size_t>(i)].data.data(), cl * d2, cm);
            Eigen::Map<const RowMatXcd> mr(tensors[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
            RowMatXcd th = ml * mr;
            RowMatXcd th_g;
            detail_thermo::apply_two_site_gate_super(gates_h[static_cast<size_t>(i)], nullptr, th, cl, d, cr, th_g);
            if (detail_thermo::apply_hauschild_disentangler_in_place(
                    th_g, cl, d, cr, g_active, u1_anc_sec, n_disentangle_iters)) {
                ++out.moves;
            }
            SuperSiteTensorCpp al, ar;
            double nrm_s = 1.0, s_vn = 0.0, disc_w = 0.0;
            detail_thermo::svd_split_super_two_site_cpp(
                th_g, cl, d, cr, chi_max, false, use_u1_symmetry, u1_charges,
                bond_charges[static_cast<size_t>(i)], bond_charges[static_cast<size_t>(i + 2)],
                al, ar, nrm_s, s_vn, q_mid, 1.0e-13, &disc_w
            );
            if (disc_w > out.max_discarded_weight) out.max_discarded_weight = disc_w;
            out.cumulative_discarded_weight += disc_w;
            tensors[static_cast<size_t>(i)] = std::move(al);
            tensors[static_cast<size_t>(i + 1)] = std::move(ar);
            if (use_u1_symmetry && !q_mid.empty()) bond_charges[static_cast<size_t>(i + 1)] = q_mid;
            log_psi_norm += std::log(nrm_s);
            last_ents[static_cast<size_t>(i)] = s_vn;
        }
    };

    for (int idx = 0; idx < m_pts; ++idx) {
        const double b_targ = betas_asc[static_cast<size_t>(idx)];
        double u_before_last_tebd = std::numeric_limits<double>::quiet_NaN();
        double db_last_tebd = 0.0;
        while (beta_cur < b_targ - 1.0e-15) {
            if (run_h) {
                if (run_h->stop_requested()) {
                    if (!run_h->in_worker_pool()) {
                        run_h->set_status("stopped", "stopped_cooperatively");
                    }
                    throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
                }
            }
            double geom_cap = db_cap;
            if (use_tebd) {
                if (beta_cur * ham.energy_scale_typical_meV > 2.5) {
                    geom_cap = std::min(3.8 * db_cap, std::max(db_cap, 0.05 * beta_cur));
                }
            } else if (has_custom_init) {
                if (beta_cur * ham.energy_scale_typical_meV > 1.2) {
                    geom_cap = std::min(12.0 * db_cap, std::max(db_cap, 0.14 * beta_cur));
                }
            } else {
                if (beta_cur <= 1.0e-15 && chi_max > 1) {
                    geom_cap = std::min(db_cap, 0.005 / std::max(1.0e-12, ham.energy_scale_typical_meV));
                } else if (beta_cur * ham.energy_scale_typical_meV <= 2.5) {
                    geom_cap = 0.75 * db_cap;
                } else {
                    geom_cap = std::min(1.5 * db_cap, std::max(0.75 * db_cap, 0.03 * beta_cur));
                }
            }
            const double rem = b_targ - beta_cur;
            double db_step = rem;
            if (rem > 1.25 * geom_cap) {
                const int n_rem = std::max(1, static_cast<int>(std::ceil(rem / geom_cap)));
                db_step = std::min(geom_cap, rem / static_cast<double>(n_rem));
            }
            const double dtau = 0.5 * db_step;
            const std::string active_g =
                ((beta_cur + db_step) * ham.energy_scale_typical_meV >= 0.08) ? ancilla_gauge : "none";

            int cur_max_chi = 1;
            for (int k = 0; k < n - 1; ++k) cur_max_chi = std::max(cur_max_chi, tensors[static_cast<size_t>(k)].cr);

            if (use_tebd) {
                if (measure_energy_and_c && (beta_cur + db_step >= b_targ - 1.0e-12)) {
                    u_before_last_tebd = detail_thermo::expectation_super_physical_mpo_sparse_cpp(tensors, sp_mpo_sites);
                    db_last_tebd = db_step;
                }
                if (use_yoshida4) {
                    for (double wy : {w1_y, w0_y, w1_y}) run_one_tebd_strang(wy * dtau, active_g);
                } else {
                    run_one_tebd_strang(dtau, active_g);
                }
            } else if (use_w1_mpo ||
                       (use_tdvp1_only && cur_max_chi == 1 && chi_max > 1) ||
                       ((use_hybrid_w1_tdvp2 || use_hybrid_tdvp) &&
                        (has_custom_init
                             ? (beta_cur <= 1.0e-15 || cur_max_chi == 1)
                             : (beta_cur * ham.energy_scale_typical_meV < 0.16 ||
                                cur_max_chi <= std::min(chi_max - 1, 2))))) {
                const int w1_sub = has_custom_init
                                       ? 1
                                       : std::max(1, static_cast<int>(std::ceil(dtau * ham.energy_scale_typical_meV / 0.025)));
                const double sub_dt = dtau / static_cast<double>(w1_sub);
                const int cz_ov = has_custom_init ? std::max(512, 8 * chi_max) : -1;
                const int c1_inter = has_custom_init
                                         ? std::max(chi_max, std::min(128, 3 * chi_max))
                                         : std::max(chi_max, std::min(2 * chi_max, chi_max + 8));
                for (int sb = 0; sb < w1_sub; ++sb) {
                    double dl1 = 0.0, dl2 = 0.0;
                    int mv1 = 0, mv2 = 0;
                    std::vector<double> e1;
                    const auto wp1 = detail_thermo::build_zaletel_w1_mpo_cpp(ham.mpo_sites, cd_t(0.5 * sub_dt, +0.5 * sub_dt));
                    const auto wp2 = detail_thermo::build_zaletel_w1_mpo_cpp(ham.mpo_sites, cd_t(0.5 * sub_dt, -0.5 * sub_dt));
                    detail_thermo::w1_zipup_super_sweep_cpp(
                        tensors, wp1, c1_inter, "none", u1_anc_sec, 0, dl1, e1, mv1, cz_ov,
                        &out.max_discarded_weight, &out.cumulative_discarded_weight, bc_ptr, dq_ptr
                    );
                    detail_thermo::w1_zipup_super_sweep_cpp(
                        tensors, wp2, chi_max, active_g, u1_anc_sec, n_disentangle_iters, dl2, last_ents, mv2, cz_ov,
                        &out.max_discarded_weight, &out.cumulative_discarded_weight, bc_ptr, dq_ptr
                    );
                    log_psi_norm += dl1 + dl2;
                    out.moves += mv1 + mv2;
                }
                if (use_tdvp1_only && chi_max > 1) {
                    detail_thermo::expand_super_mps_for_tdvp1_cpp(tensors, sp_mpo_sites, chi_max);
                }
            } else if (use_tdvp1_only ||
                       (use_hybrid_tdvp && cur_max_chi >= chi_max &&
                        (tdvp_saturated_steps % 4 != 3))) {
                if (use_tdvp1_only && chi_max > 1) {
                    detail_thermo::expand_super_mps_for_tdvp1_cpp(tensors, sp_mpo_sites, chi_max);
                }
                double dl = 0.0;
                detail_thermo::tdvp1_super_symmetric_sweep_sparse_cpp(
                    tensors, sp_mpo_sites, nullptr, dtau, false, dl, last_ents,
                    (use_tdvp1_only ? nullptr : bc_ptr), (use_tdvp1_only ? nullptr : dq_ptr)
                );
                log_psi_norm += dl;
                ++tdvp_saturated_steps;
            } else {
                double dl = 0.0;
                int mv = 0;
                detail_thermo::tdvp2_super_symmetric_sweep_sparse_cpp(
                    tensors, sp_mpo_sites, nullptr, dtau, false, chi_max, active_g, u1_anc_sec, n_disentangle_iters, dl, last_ents, mv,
                    &out.max_discarded_weight, &out.cumulative_discarded_weight, bc_ptr, dq_ptr
                );
                log_psi_norm += dl;
                out.moves += mv;
                if (cur_max_chi >= chi_max) ++tdvp_saturated_steps;
            }

            beta_cur += db_step;
            if (measure_energy_and_c && !use_tebd) {
                const double u_now = detail_thermo::expectation_super_physical_mpo_sparse_cpp(tensors, sp_mpo_sites);
                const double e2_now = detail_thermo::expectation_super_physical_mpo_sq_sparse_cpp(tensors, sp_mpo_sites);
                const double var_now = std::max(0.0, e2_now - u_now * u_now);
                // Cubic Hermite quadrature using dU/dbeta = -Var(H)
                int_u_dbeta += 0.5 * db_step * (u_prev_step + u_now)
                               + (db_step * db_step / 12.0) * (var_now - var_prev_step);
                if (db_step > 1.0e-15) {
                    last_du_dbeta = (u_now - u_prev_step) / db_step;
                }
                u_prev_step = u_now;
                var_prev_step = var_now;
            }
        }

        if (measure_energy_and_c && !use_tebd) {
            out.ln_z(idx) = ln_z_0 - int_u_dbeta;
        } else {
            out.ln_z(idx) = ln_z_0 + 2.0 * log_psi_norm;
        }
        out.half_s(idx) = (n > 1) ? last_ents[static_cast<size_t>((n - 1) / 2)] : 0.0;
        double mx_s = 0.0;
        int mx_c = 1;
        for (int k = 0; k < n - 1; ++k) {
            mx_s = std::max(mx_s, last_ents[static_cast<size_t>(k)]);
            mx_c = std::max(mx_c, tensors[static_cast<size_t>(k)].cr);
        }
        out.max_s(idx) = mx_s;
        out.max_chi(idx) = mx_c;

        if (measure_energy_and_c) {
            if (!use_tebd && beta_cur > 0.0) {
                out.u_tot(idx) = u_prev_step;
                out.var_h(idx) = var_prev_step;
                out.du_dbeta(idx) = last_du_dbeta;
            } else {
                const double ev = detail_thermo::expectation_super_physical_mpo_sparse_cpp(tensors, sp_mpo_sites);
                const double e2v = detail_thermo::expectation_super_physical_mpo_sq_sparse_cpp(tensors, sp_mpo_sites);
                out.u_tot(idx) = ev;
                out.var_h(idx) = std::max(0.0, e2v - ev * ev);
                if (db_last_tebd > 1.0e-15 && std::isfinite(u_before_last_tebd)) {
                    out.du_dbeta(idx) = (ev - u_before_last_tebd) / db_last_tebd;
                }
            }
        }

        for (int a = 0; a < 3; ++a) {
            if (static_cast<int>(ham.mag_site_ops[static_cast<size_t>(a)].size()) == n) {
                auto [ma, ma2] = detail_thermo::expectation_super_one_body_sum_and_cov_cpp(
                    tensors, ham.mag_site_ops[static_cast<size_t>(a)], ham.mag_site_ops[static_cast<size_t>(a)]
                );
                out.mag_tot(idx, a) = ma;
                out.cov_comm_flat(idx, a * 3 + a) = std::max(0.0, ma2 - ma * ma);
            } else if (!sp_mag_mpos[static_cast<size_t>(a)].empty()) {
                out.mag_tot(idx, a) = detail_thermo::expectation_super_physical_mpo_sparse_cpp(
                    tensors, sp_mag_mpos[static_cast<size_t>(a)]
                );
            }
        }
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if ((ham.mag_commutes[static_cast<size_t>(a)] || ham.mag_commutes[static_cast<size_t>(b)]) &&
                    static_cast<int>(ham.mag_site_ops[static_cast<size_t>(a)].size()) == n &&
                    static_cast<int>(ham.mag_site_ops[static_cast<size_t>(b)].size()) == n) {
                    auto [dummy_m, mab] = detail_thermo::expectation_super_one_body_sum_and_cov_cpp(
                        tensors, ham.mag_site_ops[static_cast<size_t>(a)], ham.mag_site_ops[static_cast<size_t>(b)]
                    );
                    (void)dummy_m;
                    const double cov_ab = mab - out.mag_tot(idx, a) * out.mag_tot(idx, b);
                    out.cov_comm_flat(idx, a * 3 + b) = cov_ab;
                    out.cov_comm_flat(idx, b * 3 + a) = cov_ab;
                }
            }
        }

        if (save_states) {
            out.saved_states[static_cast<size_t>(idx)] = tensors;
        }

        if (publish_stm && run_h && !run_h->in_worker_pool() && idx < static_cast<int>(asc_to_orig_idx.size())) {
            const int orig_i = asc_to_orig_idx[static_cast<size_t>(idx)];
            constexpr double kGasR = 8.31446261815324;
            const double u_site = measure_energy_and_c ? (out.u_tot(idx) / static_cast<double>(n))
                                                       : std::numeric_limits<double>::quiet_NaN();
            const double c_mol = measure_energy_and_c
                                     ? ((kGasR / static_cast<double>(n)) * b_targ * b_targ * out.var_h(idx))
                                     : std::numeric_limits<double>::quiet_NaN();
            const double s_mol = measure_energy_and_c
                                     ? (kGasR * (out.ln_z(idx) + b_targ * out.u_tot(idx)) / static_cast<double>(n))
                                     : std::numeric_limits<double>::quiet_NaN();
            run_h->publish_finite_temperature_point(
                phase_prefix,
                progress_offset + idx + 1,
                progress_total,
                orig_i,
                "cooled",
                u_site,
                c_mol,
                s_mol,
                std::numeric_limits<double>::quiet_NaN(),
                out.half_s(idx),
                mx_c,
                -1
            );
        }
    }
    return out;
}

// Parallel batch runner for Purification base + perturbed finite-field trajectories (`parallel_for_std_threads`)
inline std::vector<PurificationTrajectoryOutCpp> run_purification_trajectories_parallel_cpp(
    const std::vector<PurificationHamiltonianInputCpp>& hams,
    const std::vector<double>& betas_asc,
    int chi_max,
    const std::vector<std::string>& evolvers,
    const std::vector<std::string>& gauges,
    const std::vector<bool>& u1_flags,
    const std::vector<int>& u1_charges,
    double dbeta_max_in,
    int n_disentangle_iters,
    const std::vector<int>& asc_to_orig_idx,
    bool save_base_states = false
) {
    const size_t n_traj = hams.size();
    std::vector<PurificationTrajectoryOutCpp> results(n_traj);
    if (n_traj == 0) return results;

    const int m_pts = static_cast<int>(betas_asc.size());
    const int tot_units = static_cast<int>(n_traj) * m_pts;

    if (n_traj == 1) {
        results[0] = cool_purification_trajectory_cpp(
            hams[0], betas_asc, chi_max, evolvers[0], gauges[0], u1_flags[0], u1_charges,
            dbeta_max_in, n_disentangle_iters, true, save_base_states, true, asc_to_orig_idx, 0, tot_units, "cooling_zero_field_tfd"
        );
        return results;
    }

    // Run ALL trajectories (0 .. n_traj - 1) concurrently across hardware threads!
    auto run_h = current_thread_run_handle();
    auto live_cnt = std::make_shared<std::atomic<int>>(0);
    if (run_h) {
        run_h->set_scan_phase("parallel_kubo_trajectories", 0, live_cnt, tot_units);
    }
    parallel_for_std_threads(n_traj, [&](size_t t_idx) {
        const bool is_base = (t_idx == 0);
        results[t_idx] = cool_purification_trajectory_cpp(
            hams[t_idx], betas_asc, chi_max, evolvers[t_idx], gauges[t_idx], u1_flags[t_idx], u1_charges,
            dbeta_max_in, n_disentangle_iters, is_base, (is_base && save_base_states), false
        );
        const int done_now = live_cnt->fetch_add(m_pts, std::memory_order_acq_rel) + m_pts;
        if (is_base && run_h && !asc_to_orig_idx.empty()) {
            const int n = hams[0].num_sites;
            constexpr double kGasR = 8.31446261815324;
            for (int idx = 0; idx < m_pts && idx < static_cast<int>(asc_to_orig_idx.size()); ++idx) {
                const int orig_i = asc_to_orig_idx[static_cast<size_t>(idx)];
                const double b_targ = betas_asc[static_cast<size_t>(idx)];
                const double u_site = results[0].u_tot(idx) / static_cast<double>(n);
                const double c_mol = (kGasR / static_cast<double>(n)) * b_targ * b_targ * results[0].var_h(idx);
                const double s_mol = kGasR * std::max(0.0, (results[0].ln_z(idx) + b_targ * results[0].u_tot(idx)) / static_cast<double>(n));
                run_h->publish_finite_temperature_point(
                    "parallel_kubo_trajectories",
                    done_now,
                    tot_units,
                    orig_i,
                    "cooled",
                    u_site,
                    c_mol,
                    s_mol,
                    std::numeric_limits<double>::quiet_NaN(),
                    results[0].half_s(idx),
                    results[0].max_chi(idx),
                    -1
                );
            }
        }
    });
    if (run_h) run_h->check_or_throw_stopped();
    return results;
}

// Fast `0-ULP` thread-count-invariant batch evaluator for physical operator interval strings
//   O_q = (bigotimes_{r = start_q}^{start_q + L_q - 1} M_r^{(q)}) (x) I_anc
// across `M` saved super-site TFD states (`O((s_max - s_min) chi^3)` per string using cached
// left/right identity environments `L_id`, `R_id`), powering thermal 1-RDMs and 4-point
// Wick-subtracted superconducting pairing correlators on arbitrary 2D RCM permutations.
inline RowMatXcd evaluate_super_product_strings_batch_cpp(
    const std::vector<std::vector<SuperSiteTensorCpp>>& states,
    const std::vector<int>& start_sites,
    const std::vector<std::vector<RowMatXcd>>& interval_ops
) {
    const size_t n_states = states.size();
    const size_t n_queries = start_sites.size();
    if (interval_ops.size() != n_queries) {
        throw std::invalid_argument("evaluate_super_product_strings_batch_cpp: start_sites / interval_ops size mismatch.");
    }
    RowMatXcd out = RowMatXcd::Zero(static_cast<Eigen::Index>(n_states), static_cast<Eigen::Index>(n_queries));
    if (n_states == 0 || n_queries == 0) return out;

    struct SparseLocalOp {
        bool is_identity = false;
        std::vector<std::tuple<int, int, cd_t>> entries;
    };
    std::vector<std::vector<SparseLocalOp>> sp_queries(n_queries);
    int64_t total_span_sites = 0;
    for (size_t q = 0; q < n_queries; ++q) {
        const auto& ops_q = interval_ops[q];
        sp_queries[q].resize(ops_q.size());
        total_span_sites += static_cast<int64_t>(ops_q.size());
        for (size_t idx = 0; idx < ops_q.size(); ++idx) {
            const RowMatXcd& m = ops_q[idx];
            const int d = static_cast<int>(m.rows());
            bool id_ok = (m.rows() == m.cols());
            for (int pb = 0; pb < d; ++pb) {
                for (int pk = 0; pk < d; ++pk) {
                    const cd_t v = m(pb, pk);
                    const cd_t id_v = (pb == pk) ? cd_t(1.0, 0.0) : cd_t(0.0, 0.0);
                    if (std::norm(v - id_v) > 1.0e-28) id_ok = false;
                    if (std::norm(v) > 1.0e-32) {
                        sp_queries[q][idx].entries.emplace_back(pb, pk, v);
                    }
                }
            }
            sp_queries[q][idx].is_identity = id_ok;
        }
    }

    for (size_t st_idx = 0; st_idx < n_states; ++st_idx) {
        const auto& psi = states[st_idx];
        const int n = static_cast<int>(psi.size());
        if (n == 0) continue;
        const int d = psi[0].d;
        const int d2 = d * d;

        // Precompute exact left & right identity environments L_id[0..n], R_id[0..n]
        std::vector<RowMatXcd> l_id(static_cast<size_t>(n + 1));
        std::vector<RowMatXcd> r_id(static_cast<size_t>(n + 1));
        l_id[0] = RowMatXcd::Ones(1, 1);
        int max_chi = 1;
        for (int r = 0; r < n; ++r) {
            const auto& ar = psi[static_cast<size_t>(r)];
            max_chi = std::max(max_chi, ar.cr);
            Eigen::Map<const RowMatXcd> a_mat(ar.data.data(), ar.cl, d2 * ar.cr);
            RowMatXcd lb = l_id[static_cast<size_t>(r)].transpose() * a_mat.conjugate();  // (kl, d2 * br)
            RowMatXcd l_nxt = RowMatXcd::Zero(ar.cr, ar.cr);
            for (int kl = 0; kl < ar.cl; ++kl) {
                Eigen::Map<const RowMatXcd> lb_blk(&lb(kl, 0), d2, ar.cr);
                Eigen::Map<const RowMatXcd> kt_blk(&ar.data[static_cast<size_t>(kl) * d2 * ar.cr], d2, ar.cr);
                l_nxt.noalias() += lb_blk.transpose() * kt_blk;
            }
            l_id[static_cast<size_t>(r + 1)] = std::move(l_nxt);
        }
        r_id[static_cast<size_t>(n)] = RowMatXcd::Ones(1, 1);
        for (int r = n - 1; r >= 0; --r) {
            const auto& ar = psi[static_cast<size_t>(r)];
            Eigen::Map<const RowMatXcd> b_mat(ar.data.data(), ar.cl * d2, ar.cr);
            RowMatXcd t1 = b_mat.conjugate() * r_id[static_cast<size_t>(r + 1)];  // (bl * d2, kr)
            RowMatXcd r_cur = RowMatXcd::Zero(ar.cl, ar.cl);
            Eigen::Map<const RowMatXcd> k_mat(ar.data.data(), ar.cl, d2 * ar.cr);
            for (int bl = 0; bl < ar.cl; ++bl) {
                Eigen::Map<const RowMatXcd> t1_blk(&t1(bl * d2, 0), 1, d2 * ar.cr);
                r_cur.row(bl).noalias() = (k_mat * t1_blk.transpose()).transpose();
            }
            r_id[static_cast<size_t>(r)] = std::move(r_cur);
        }

        const double norm_sq = std::real(l_id[static_cast<size_t>(n)](0, 0));
        const double inv_norm_sq = (norm_sq > 1.0e-30) ? (1.0 / norm_sq) : 1.0;

        const int64_t work_est = total_span_sites * static_cast<int64_t>(max_chi) * max_chi * d2;
        parallel_for_persistent_chunks(
            n_queries, 4, work_est, 32768,
            [&](size_t q_lo, size_t q_hi, size_t, size_t) {
                for (size_t q = q_lo; q < q_hi; ++q) {
                    const int s0 = start_sites[q];
                    const auto& sp_ops = sp_queries[q];
                    const int len_q = static_cast<int>(sp_ops.size());
                    if (s0 < 0 || s0 + len_q > n) {
                        throw std::out_of_range("evaluate_super_product_strings_batch_cpp: interval out of range.");
                    }
                    RowMatXcd env = l_id[static_cast<size_t>(s0)];
                    bool zero_short = false;
                    for (int off = 0; off < len_q; ++off) {
                        const auto& op = sp_ops[static_cast<size_t>(off)];
                        if (op.entries.empty()) {
                            zero_short = true;
                            break;
                        }
                        const auto& ar = psi[static_cast<size_t>(s0 + off)];
                        Eigen::Map<const RowMatXcd> a_mat(ar.data.data(), ar.cl, d2 * ar.cr);
                        RowMatXcd lb = env.transpose() * a_mat.conjugate();  // (kl, d2 * br)
                        RowMatXcd nxt = RowMatXcd::Zero(ar.cr, ar.cr);
                        if (op.is_identity) {
                            for (int kl = 0; kl < ar.cl; ++kl) {
                                Eigen::Map<const RowMatXcd> lb_blk(&lb(kl, 0), d2, ar.cr);
                                Eigen::Map<const RowMatXcd> kt_blk(&ar.data[static_cast<size_t>(kl) * d2 * ar.cr], d2, ar.cr);
                                nxt.noalias() += lb_blk.transpose() * kt_blk;
                            }
                        } else {
                            for (const auto& [pb, pk, av] : op.entries) {
                                for (int kl = 0; kl < ar.cl; ++kl) {
                                    Eigen::Map<const RowMatXcd> lb_blk(&lb(kl, pb * d * ar.cr), d, ar.cr);
                                    Eigen::Map<const RowMatXcd> kt_blk(&ar.data[((static_cast<size_t>(kl) * d + pk) * d) * ar.cr], d, ar.cr);
                                    nxt.noalias() += av * (lb_blk.transpose() * kt_blk);
                                }
                            }
                        }
                        env = std::move(nxt);
                    }
                    if (zero_short) {
                        out(static_cast<Eigen::Index>(st_idx), static_cast<Eigen::Index>(q)) = cd_t(0.0, 0.0);
                    } else {
                        const cd_t raw_val = (env.cwiseProduct(r_id[static_cast<size_t>(s0 + len_q)])).sum();
                        out(static_cast<Eigen::Index>(st_idx), static_cast<Eigen::Index>(q)) = raw_val * inv_norm_sq;
                    }
                }
            }
        );
    }
    return out;
}

// Single METTS step in C++20: cools H_0 and all active (+dB_b, -dB_b) trajectories in parallel,
// computes the 38-component observable vector (if measure == true), and collapses |phi_0> into next CPS!
struct MettsStepOutCpp {
    Eigen::VectorXd rec38;
    std::vector<std::vector<cd_t>> next_cps;
    double half_s = 0.0;
    double max_s = 0.0;
    int max_chi = 1;
};

inline MettsStepOutCpp run_metts_step_cpp(
    const PurificationHamiltonianInputCpp& ham0,
    const std::vector<std::pair<int, int>>& pert_keys,  // pairs of (b_ax, sgn in {+1, -1})
    const std::vector<PurificationHamiltonianInputCpp>& pert_hams,
    const std::string& evolver0,
    const std::vector<std::string>& pert_evolvers,
    const std::vector<std::vector<cd_t>>& cps_cur,
    double beta_meV_inv,
    int chi_max,
    double dbeta_max_in,
    bool measure_observables,
    const std::vector<RowMatXcd>& collapse_site_bases,
    const std::vector<double>& uniform_draws
) {
    auto run_h = current_thread_run_handle();
    if (run_h) run_h->check_or_throw_stopped();

    const int n = ham0.num_sites;
    const int d = ham0.d;
    const size_t n_pert = measure_observables ? pert_hams.size() : 0;

    std::vector<std::vector<PureSiteTensorCpp>> all_mps(1 + n_pert);
    std::vector<double> all_ln(1 + n_pert, 0.0);
    std::vector<std::vector<double>> all_ents(1 + n_pert);

    parallel_for_std_threads(1 + n_pert, [&](size_t idx) {
        if (run_h && run_h->stop_requested()) {
            throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
        }
        if (idx == 0) {
            detail_thermo::cool_pure_cps_cpp(
                cps_cur, d, beta_meV_inv, ham0.energy_scale_typical_meV, chi_max, evolver0,
                dbeta_max_in, ham0.bond_hs, ham0.mpo_sites, all_mps[0], all_ln[0], all_ents[0]
            );
        } else {
            const auto& hp = pert_hams[idx - 1];
            detail_thermo::cool_pure_cps_cpp(
                cps_cur, d, beta_meV_inv, hp.energy_scale_typical_meV, chi_max, pert_evolvers[idx - 1],
                dbeta_max_in, hp.bond_hs, hp.mpo_sites, all_mps[idx], all_ln[idx], all_ents[idx]
            );
        }
    });
    if (run_h) run_h->check_or_throw_stopped();

    MettsStepOutCpp out;
    out.rec38 = Eigen::VectorXd::Zero(38);
    const auto& mps0 = all_mps[0];
    const auto& ents0 = all_ents[0];
    out.half_s = ents0[static_cast<size_t>((n - 1) / 2)];
    for (int k = 0; k < n - 1; ++k) {
        out.max_s = std::max(out.max_s, ents0[static_cast<size_t>(k)]);
        out.max_chi = std::max(out.max_chi, mps0[static_cast<size_t>(k)].cr);
    }

    if (measure_observables) {
        out.rec38(0) = detail_thermo::expectation_pure_mpo_cpp(mps0, ham0.mpo_sites);
        out.rec38(1) = detail_thermo::expectation_pure_mpo_sq_cpp(mps0, ham0.mpo_sites);
        Eigen::Vector3d m_vec = Eigen::Vector3d::Zero();
        Eigen::Matrix3d mm_mat = Eigen::Matrix3d::Zero();
        for (int a = 0; a < 3; ++a) {
            auto [ma, ma2] = detail_thermo::expectation_pure_one_body_sum_and_cov_cpp(
                mps0, ham0.mag_site_ops[static_cast<size_t>(a)], ham0.mag_site_ops[static_cast<size_t>(a)]
            );
            m_vec(a) = ma;
            mm_mat(a, a) = ma2;
        }
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (ham0.mag_commutes[static_cast<size_t>(a)] || ham0.mag_commutes[static_cast<size_t>(b)]) {
                    auto [dm, mab] = detail_thermo::expectation_pure_one_body_sum_and_cov_cpp(
                        mps0, ham0.mag_site_ops[static_cast<size_t>(a)], ham0.mag_site_ops[static_cast<size_t>(b)]
                    );
                    (void)dm;
                    mm_mat(a, b) = mab;
                    mm_mat(b, a) = mab;
                }
            }
        }
        for (int a = 0; a < 3; ++a) out.rec38(2 + a) = m_vec(a);
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) out.rec38(5 + 3 * a + b) = mm_mat(a, b);
        }

        const double ln0 = all_ln[0];
        for (size_t p_i = 0; p_i < n_pert; ++p_i) {
            const int b_ax = pert_keys[p_i].first;
            const int sgn = pert_keys[p_i].second;
            const double ratio = std::exp(std::max(-60.0, std::min(60.0, 2.0 * (all_ln[1 + p_i] - ln0))));
            const auto& hp = pert_hams[p_i];
            const auto& mpsp = all_mps[1 + p_i];
            if (sgn > 0) {
                out.rec38(14 + b_ax) = ratio;
                for (int a = 0; a < 3; ++a) {
                    auto [mp_a, dm] = detail_thermo::expectation_pure_one_body_sum_and_cov_cpp(
                        mpsp, hp.mag_site_ops[static_cast<size_t>(a)], hp.mag_site_ops[static_cast<size_t>(a)]
                    );
                    (void)dm;
                    out.rec38(17 + 3 * b_ax + a) = ratio * mp_a;
                }
            } else {
                out.rec38(26 + b_ax) = ratio;
                for (int a = 0; a < 3; ++a) {
                    auto [mm_a, dm] = detail_thermo::expectation_pure_one_body_sum_and_cov_cpp(
                        mpsp, hp.mag_site_ops[static_cast<size_t>(a)], hp.mag_site_ops[static_cast<size_t>(a)]
                    );
                    (void)dm;
                    out.rec38(29 + 3 * b_ax + a) = ratio * mm_a;
                }
            }
        }
    }

    // Right-canonicalize mps0 via RQ (QR on conjugate transpose) and collapse sequentially in O(N * chi^2 * d)
    std::vector<PureSiteTensorCpp> rc = mps0;
    for (int k = n - 1; k >= 1; --k) {
        const int cl = rc[static_cast<size_t>(k)].cl;
        const int cr = rc[static_cast<size_t>(k)].cr;
        Eigen::Map<const RowMatXcd> mk(rc[static_cast<size_t>(k)].data.data(), cl, d * cr);
        Eigen::MatrixXcd mk_adj = mk.adjoint();  // (d * cr) x cl
        Eigen::HouseholderQR<Eigen::MatrixXcd> qr(mk_adj);
        const int nb = static_cast<int>(std::min(mk_adj.rows(), mk_adj.cols()));
        Eigen::MatrixXcd q_h = qr.householderQ() * Eigen::MatrixXcd::Identity(mk_adj.rows(), nb);
        Eigen::MatrixXcd r_h = qr.matrixQR().topRows(nb).triangularView<Eigen::Upper>();
        RowMatXcd q_rm(q_h.adjoint());  // nb x (d * cr)
        RowMatXcd r_rm(r_h.adjoint());  // cl x nb
        rc[static_cast<size_t>(k)] = PureSiteTensorCpp(nb, d, cr);
        std::memcpy(rc[static_cast<size_t>(k)].data.data(), q_rm.data(), rc[static_cast<size_t>(k)].data.size() * sizeof(cd_t));
        const int cl_p = rc[static_cast<size_t>(k - 1)].cl;
        Eigen::Map<const RowMatXcd> mp(rc[static_cast<size_t>(k - 1)].data.data(), cl_p * d, cl);
        RowMatXcd mp_new = mp * r_rm;
        rc[static_cast<size_t>(k - 1)] = PureSiteTensorCpp(cl_p, d, nb);
        std::memcpy(rc[static_cast<size_t>(k - 1)].data.data(), mp_new.data(), rc[static_cast<size_t>(k - 1)].data.size() * sizeof(cd_t));
    }
    {
        Eigen::Map<RowMatXcd> m0(rc[0].data.data(), rc[0].cl, d * rc[0].cr);
        const double n0 = m0.norm();
        if (n0 > 0.0) m0 /= n0;
    }

    out.next_cps.resize(static_cast<size_t>(n));
    RowMatXcd cur = Eigen::Map<const RowMatXcd>(rc[0].data.data(), d, rc[0].cr);
    for (int k = 0; k < n; ++k) {
        const RowMatXcd& b_mat = collapse_site_bases[static_cast<size_t>(k)];
        RowMatXcd proj = b_mat.adjoint() * cur;  // (d, chi_{k+1})
        std::vector<double> probs(static_cast<size_t>(d), 0.0);
        double p_sum = 0.0;
        for (int m = 0; m < d; ++m) {
            probs[static_cast<size_t>(m)] = std::max(0.0, proj.row(m).squaredNorm());
            p_sum += probs[static_cast<size_t>(m)];
        }
        int m_pick = d - 1;
        const double u = uniform_draws[static_cast<size_t>(k)];
        double cdf = 0.0;
        for (int m = 0; m < d; ++m) {
            const double pm = (p_sum > 1.0e-30) ? (probs[static_cast<size_t>(m)] / p_sum) : (1.0 / static_cast<double>(d));
            cdf += pm;
            if (u <= cdf || m == d - 1) {
                m_pick = m;
                break;
            }
        }
        out.next_cps[static_cast<size_t>(k)].resize(static_cast<size_t>(d));
        for (int s = 0; s < d; ++s) out.next_cps[static_cast<size_t>(k)][static_cast<size_t>(s)] = b_mat(s, m_pick);

        if (k < n - 1) {
            Eigen::RowVectorXcd vec_r = proj.row(m_pick);
            const double nr = vec_r.norm();
            if (nr > 1.0e-30) vec_r /= nr;
            const auto& rk1 = rc[static_cast<size_t>(k + 1)];
            Eigen::Map<const RowMatXcd> rk1_mat(rk1.data.data(), rk1.cl, d * rk1.cr);
            RowMatXcd nxt = vec_r * rk1_mat;  // 1 x (d * chi_{k+2})
            cur = Eigen::Map<const RowMatXcd>(nxt.data(), d, rk1.cr);
        }
    }
    return out;
}

// ============================================================================
// Barthel-Karrasch-Bardarson-Moore Real-Time Finite-T Wightman Correlator Kernel
// ============================================================================

struct BarthelCorrelatorOutCpp {
    // Shape ((n_steps + 1), num_sites): entry (step_m, site_j) = G^W_{A_j, B_{r0}}(t_m; T)
    Eigen::MatrixXcd wightman_spacetime;
    // Optional multi-axis target measurements (one ((n_steps + 1), num_sites) matrix per target axis alpha)
    std::vector<Eigen::MatrixXcd> wightman_spacetime_axes;
    Eigen::VectorXd half_cut_entropies;
    Eigen::VectorXi max_bond_dims;
};

inline BarthelCorrelatorOutCpp evolve_barthel_wightman_correlator_cpp(
    const PurificationHamiltonianInputCpp& ham,
    const std::vector<SuperSiteTensorCpp>& tfd_beta_state,
    int source_site,
    const RowMatXcd& source_op_b,
    const std::vector<RowMatXcd>& target_site_ops_a,
    double dt_meV_inv,
    int n_steps,
    int chi_max,
    const std::string& evolver,
    bool publish_stm = false,
    int temp_orig_idx = 0,
    int progress_offset = 0,
    int progress_total = 0,
    const std::string& phase_label = "barthel_realtime",
    const std::vector<std::vector<RowMatXcd>>* multi_target_ops_xyz = nullptr,
    int diag_axis_idx = 0
) {
    const int n = ham.num_sites;
    const int d = ham.d;
    const int d2 = d * d;
    if (source_site < 0 || source_site >= n) {
        throw std::invalid_argument("source_site out of bounds in evolve_barthel_wightman_correlator_cpp");
    }

    // Apply (B_{source,phys} (x) I_anc) to |Psi(beta)> to form |Phi(0)>
    std::vector<SuperSiteTensorCpp> phi = tfd_beta_state;
    {
        auto& st = phi[static_cast<size_t>(source_site)];
        SuperSiteTensorCpp rot(st.cl, d, st.cr, cd_t(0.0, 0.0));
        for (int l = 0; l < st.cl; ++l) {
            for (int po = 0; po < d; ++po) {
                for (int pi = 0; pi < d; ++pi) {
                    const cd_t bv = source_op_b(po, pi);
                    if (std::norm(bv) <= 1.0e-32) continue;
                    for (int a = 0; a < d; ++a) {
                        for (int r = 0; r < st.cr; ++r) {
                            rot.at(l, po, a, r) += bv * st.at(l, pi, a, r);
                        }
                    }
                }
            }
        }
        st = std::move(rot);
    }

    BarthelCorrelatorOutCpp out;
    out.wightman_spacetime = Eigen::MatrixXcd::Zero(n_steps + 1, n);
    if (multi_target_ops_xyz != nullptr) {
        out.wightman_spacetime_axes.assign(multi_target_ops_xyz->size(), Eigen::MatrixXcd::Zero(n_steps + 1, n));
    }
    out.half_cut_entropies = Eigen::VectorXd::Zero(n_steps + 1);
    out.max_bond_dims = Eigen::VectorXi::Ones(n_steps + 1);

    // Measure exact t = 0 overlap directly on un-truncated |Phi(0)> before right-to-left chi_max canonicalization!
    if (multi_target_ops_xyz != nullptr) {
        const auto rows0 = detail_thermo::measure_multi_axes_sites_super_overlap_cpp(tfd_beta_state, phi, *multi_target_ops_xyz);
        for (size_t ax = 0; ax < rows0.size(); ++ax) {
            for (int j = 0; j < n; ++j) {
                out.wightman_spacetime_axes[ax](0, j) = rows0[ax][static_cast<size_t>(j)];
            }
        }
        if (static_cast<size_t>(diag_axis_idx) < rows0.size()) {
            out.wightman_spacetime.row(0) = out.wightman_spacetime_axes[static_cast<size_t>(diag_axis_idx)].row(0);
        }
    } else {
        const auto row0 = detail_thermo::measure_all_sites_super_overlap_cpp(tfd_beta_state, phi, target_site_ops_a);
        for (int j = 0; j < n; ++j) {
            out.wightman_spacetime(0, j) = row0[static_cast<size_t>(j)];
        }
    }

    // Track overall scalar norm factor of |Phi(t)> (since B_source is not necessarily unitary!)
    double log_phi_norm = 0.0;
    {
        // Right-to-left SVD canonicalization capped strictly at chi_max so max_bond_dims never exceeds chi_max!
        std::vector<int> dq;
        for (int i = n - 2; i >= 0; --i) {
            const int cl = phi[static_cast<size_t>(i)].cl;
            const int cm = phi[static_cast<size_t>(i)].cr;
            const int cr = phi[static_cast<size_t>(i + 1)].cr;
            Eigen::Map<const RowMatXcd> ml(phi[static_cast<size_t>(i)].data.data(), cl * d2, cm);
            Eigen::Map<const RowMatXcd> mr(phi[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
            RowMatXcd th = ml * mr;
            if (th.norm() <= 1.0e-30) {
                return out;
            }
            SuperSiteTensorCpp al, ar;
            double nrm_s = 1.0, s_vn = 0.0;
            detail_thermo::svd_split_super_two_site_cpp(th, cl, d, cr, chi_max, false, false, {}, {}, {}, al, ar, nrm_s, s_vn, dq);
            log_phi_norm += std::log(nrm_s);
            phi[static_cast<size_t>(i)] = std::move(al);
            phi[static_cast<size_t>(i + 1)] = std::move(ar);
        }
    }

    const bool use_tebd = (evolver == "tebd" || evolver == "tebd2");
    std::vector<RowMatXcd> gates_phys_half, gates_anc_half;
    std::vector<MpoSiteTensorCpp> mpo_anc_conj;
    if (use_tebd) {
        gates_phys_half.reserve(ham.bond_hs.size());
        gates_anc_half.reserve(ham.bond_hs.size());
        for (const auto& hb : ham.bond_hs) {
            RowMatXcd gp = detail_thermo::exp_hermitian_matrix(hb, cd_t(0.0, 0.5 * dt_meV_inv));
            RowMatXcd ga = gp.conjugate();
            gates_phys_half.push_back(std::move(gp));
            gates_anc_half.push_back(std::move(ga));
        }
    } else {
        mpo_anc_conj.reserve(ham.mpo_sites.size());
        for (const auto& w : ham.mpo_sites) mpo_anc_conj.push_back(w.conjugated());
    }

    auto run_h = current_thread_run_handle();
    std::vector<double> ents(static_cast<size_t>(n - 1), 0.0);

    for (int step = 0; step <= n_steps; ++step) {
        if (run_h) {
            if (run_h->stop_requested()) {
                if (!run_h->in_worker_pool()) run_h->set_status("stopped", "stopped_cooperatively");
                throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
            }
        }

        if (step > 0) {
            const double amp_scale = std::exp(log_phi_norm);
            if (multi_target_ops_xyz != nullptr) {
                const auto rows_m = detail_thermo::measure_multi_axes_sites_super_overlap_cpp(tfd_beta_state, phi, *multi_target_ops_xyz);
                for (size_t ax = 0; ax < rows_m.size(); ++ax) {
                    for (int j = 0; j < n; ++j) {
                        out.wightman_spacetime_axes[ax](step, j) = amp_scale * rows_m[ax][static_cast<size_t>(j)];
                    }
                }
                if (static_cast<size_t>(diag_axis_idx) < rows_m.size()) {
                    out.wightman_spacetime.row(step) = out.wightman_spacetime_axes[static_cast<size_t>(diag_axis_idx)].row(step);
                }
            } else {
                const auto row_vals = detail_thermo::measure_all_sites_super_overlap_cpp(tfd_beta_state, phi, target_site_ops_a);
                for (int j = 0; j < n; ++j) {
                    out.wightman_spacetime(step, j) = amp_scale * row_vals[static_cast<size_t>(j)];
                }
            }
        }
        int mx_c = 1;
        for (int k = 0; k < n - 1; ++k) mx_c = std::max(mx_c, phi[static_cast<size_t>(k)].cr);
        out.half_cut_entropies(step) = ents[static_cast<size_t>((n - 1) / 2)];
        out.max_bond_dims(step) = mx_c;

        if (publish_stm && run_h && !run_h->in_worker_pool() && (step == n_steps || (step & 3) == 0)) {
            run_h->publish_finite_temperature_dynamics_step(
                phase_label,
                progress_offset + step + 1,
                progress_total,
                temp_orig_idx,
                (step == n_steps ? "evolved" : "evolving"),
                step + 1,
                std::real(out.wightman_spacetime(step, source_site)),
                std::numeric_limits<double>::quiet_NaN(),
                out.half_cut_entropies(step),
                mx_c
            );
        }

        if (step == n_steps) break;

        if (use_tebd) {
            std::vector<int> dq;
            for (int i = 0; i < n - 1; ++i) {
                const int cl = phi[static_cast<size_t>(i)].cl;
                const int cm = phi[static_cast<size_t>(i)].cr;
                const int cr = phi[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(phi[static_cast<size_t>(i)].data.data(), cl * d2, cm);
                Eigen::Map<const RowMatXcd> mr(phi[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
                RowMatXcd th = ml * mr;
                RowMatXcd th_g;
                detail_thermo::apply_two_site_gate_super(
                    gates_phys_half[static_cast<size_t>(i)], &gates_anc_half[static_cast<size_t>(i)], th, cl, d, cr, th_g
                );
                SuperSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                detail_thermo::svd_split_super_two_site_cpp(th_g, cl, d, cr, chi_max, true, false, {}, {}, {}, al, ar, nrm_s, s_vn, dq);
                log_phi_norm += std::log(nrm_s);
                ents[static_cast<size_t>(i)] = s_vn;
                phi[static_cast<size_t>(i)] = std::move(al);
                phi[static_cast<size_t>(i + 1)] = std::move(ar);
            }
            for (int i = n - 2; i >= 0; --i) {
                const int cl = phi[static_cast<size_t>(i)].cl;
                const int cm = phi[static_cast<size_t>(i)].cr;
                const int cr = phi[static_cast<size_t>(i + 1)].cr;
                Eigen::Map<const RowMatXcd> ml(phi[static_cast<size_t>(i)].data.data(), cl * d2, cm);
                Eigen::Map<const RowMatXcd> mr(phi[static_cast<size_t>(i + 1)].data.data(), cm, d2 * cr);
                RowMatXcd th = ml * mr;
                RowMatXcd th_g;
                detail_thermo::apply_two_site_gate_super(
                    gates_phys_half[static_cast<size_t>(i)], &gates_anc_half[static_cast<size_t>(i)], th, cl, d, cr, th_g
                );
                SuperSiteTensorCpp al, ar;
                double nrm_s = 1.0, s_vn = 0.0;
                detail_thermo::svd_split_super_two_site_cpp(th_g, cl, d, cr, chi_max, false, false, {}, {}, {}, al, ar, nrm_s, s_vn, dq);
                log_phi_norm += std::log(nrm_s);
                ents[static_cast<size_t>(i)] = s_vn;
                phi[static_cast<size_t>(i)] = std::move(al);
                phi[static_cast<size_t>(i + 1)] = std::move(ar);
            }
        } else {
            double dl = 0.0;
            int mv = 0;
            detail_thermo::tdvp2_super_symmetric_sweep_cpp(
                phi, ham.mpo_sites, &mpo_anc_conj, dt_meV_inv, true, chi_max, "none", {}, 0, dl, ents, mv
            );
            log_phi_norm += dl;
        }
    }
    return out;
}

struct BarthelBatchTaskCpp {
    int state_idx = 0;
    int temp_orig_idx = 0;
    int axis_idx = 0;
    int source_site = 0;
};

inline std::vector<BarthelCorrelatorOutCpp> evolve_barthel_batch_parallel_cpp(
    const PurificationHamiltonianInputCpp& ham,
    const std::vector<std::vector<SuperSiteTensorCpp>>& saved_tfd_states,
    const std::vector<std::vector<RowMatXcd>>& ops_xyz,
    const std::vector<BarthelBatchTaskCpp>& tasks,
    double dt_meV_inv,
    int n_steps,
    int chi_max,
    const std::string& evolver
) {
    const size_t n_tasks = tasks.size();
    std::vector<BarthelCorrelatorOutCpp> results(n_tasks);
    if (n_tasks == 0) return results;

    auto run_h = current_thread_run_handle();
    const int tot_units = std::max(1, static_cast<int>(n_tasks) * n_steps);
    auto live_cnt = std::make_shared<std::atomic<int>>(0);
    if (run_h) {
        run_h->set_scan_phase("barthel_parallel_realtime", 0, live_cnt, tot_units);
    }

    parallel_for_std_threads(n_tasks, [&](size_t idx) {
        const auto& tk = tasks[idx];
        const auto& psi_beta = saved_tfd_states[static_cast<size_t>(tk.state_idx)];
        const auto& ax_ops = ops_xyz[static_cast<size_t>(tk.axis_idx)];
        results[idx] = evolve_barthel_wightman_correlator_cpp(
            ham,
            psi_beta,
            tk.source_site,
            ax_ops[static_cast<size_t>(tk.source_site)],
            ax_ops,
            dt_meV_inv,
            n_steps,
            chi_max,
            evolver,
            false,
            tk.temp_orig_idx,
            0,
            0,
            "barthel_realtime",
            &ops_xyz,
            tk.axis_idx
        );
        const int done_now = live_cnt->fetch_add(n_steps, std::memory_order_acq_rel) + n_steps;
        if (run_h) {
            const double ac_re = std::real(results[idx].wightman_spacetime(n_steps, tk.source_site));
            const double hs_max = results[idx].half_cut_entropies.maxCoeff();
            const int chi_used = results[idx].max_bond_dims.maxCoeff();
            run_h->publish_finite_temperature_dynamics_step(
                "barthel_parallel_realtime",
                done_now,
                tot_units,
                tk.temp_orig_idx,
                "evolving",
                n_steps,
                ac_re,
                std::numeric_limits<double>::quiet_NaN(),
                hs_max,
                chi_used
            );
        }
    });
    if (run_h) run_h->check_or_throw_stopped();
    return results;
}

}  // namespace equipoise
