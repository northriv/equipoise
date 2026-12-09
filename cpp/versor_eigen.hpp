// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <arm_neon.h>
#endif

namespace equipoise {

inline constexpr int64_t kPMersenne = 8191;          // M_13 = 2^13 - 1
inline constexpr int64_t kCircleOrder = 8192;        // |U(1, F_{8191^2})| = 2^13
inline constexpr int64_t kVersorOrder = 549554503680LL;  // p * (p^2 - 1)
inline constexpr int64_t kInv2ModP = (kPMersenne + 1) / 2;

using ArrayXi64 = Eigen::Array<int64_t, Eigen::Dynamic, 1>;
using MatrixX4i64 = Eigen::Matrix<int64_t, Eigen::Dynamic, 4, Eigen::RowMajor>;
using MatrixXi64Row = Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixXcdRow = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Branchless Mersenne prime reduction for non-negative values v < 2^26.
inline int64_t mersenne_reduce_nonneg(int64_t v) noexcept {
    v = (v & 0x1FFFLL) + (v >> 13);
    v = (v & 0x1FFFLL) + (v >> 13);
    return (v >= kPMersenne) ? (v - kPMersenne) : v;
}

inline int64_t fp_mod(int64_t x) noexcept {
    int64_t r = x % kPMersenne;
    return (r < 0) ? (r + kPMersenne) : r;
}

inline void fp2_mul(int64_t ar, int64_t ai, int64_t br, int64_t bi, int64_t& out_r, int64_t& out_i) noexcept {
    constexpr int64_t kBias = kPMersenne * kPMersenne;  // 67,092,481 == 0 (mod 8191)
    out_r = mersenne_reduce_nonneg(ar * br + kBias - ai * bi);
    out_i = mersenne_reduce_nonneg(ar * bi + ai * br);
}

inline std::pair<int64_t, int64_t> fp2_pow(int64_t re, int64_t im, int64_t exp) noexcept {
    int64_t rr = 1, ri = 0;
    int64_t br = fp_mod(re), bi = fp_mod(im);
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) {
            int64_t nr, ni;
            fp2_mul(rr, ri, br, bi, nr, ni);
            rr = nr;
            ri = ni;
        }
        int64_t nbr, nbi;
        fp2_mul(br, bi, br, bi, nbr, nbi);
        br = nbr;
        bi = nbi;
        e >>= 1;
    }
    return {rr, ri};
}

inline int64_t fp_pow(int64_t base, int64_t exp, int64_t mod = kPMersenne) noexcept {
    int64_t res = 1;
    int64_t b = ((base % mod) + mod) % mod;
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) res = (res * b) % mod;
        b = (b * b) % mod;
        e >>= 1;
    }
    return res;
}

// Immutable lookup tables for F_{8191^2} & SL(2, F_8191), shared via std::shared_ptr<const VersorLutM13>.
struct VersorLutM13 {
    Eigen::Array<int64_t, kCircleOrder, 1> circle_re;
    Eigen::Array<int64_t, kCircleOrder, 1> circle_im;
    Eigen::Array<int16_t, kCircleOrder, 2, Eigen::RowMajor> dlog_by_re;
    Eigen::Array<int64_t, kPMersenne, 1> rep_re;
    Eigen::Array<int64_t, kPMersenne, 1> rep_im;
    Eigen::Array<int64_t, kPMersenne, 1> rep_minv_re;
    Eigen::Array<int64_t, kPMersenne, 1> rep_minv_im;
    Eigen::Array<int64_t, kPMersenne, 1> fp_inv;
    int64_t split_alpha{0};
    int64_t split_beta{0};

    VersorLutM13() {
        int64_t gen_re = 0, gen_im = 0;
        bool found = false;
        for (int64_t a = 1; a < kPMersenne && !found; ++a) {
            for (int64_t b = 1; b < kPMersenne; ++b) {
                auto [gr, gi] = fp2_pow(a, b, kPMersenne - 1);
                auto [hr, hi] = fp2_pow(gr, gi, kCircleOrder / 2);
                if (hr == kPMersenne - 1 && hi == 0) {
                    gen_re = gr;
                    gen_im = gi;
                    found = true;
                    break;
                }
            }
        }

        dlog_by_re.setConstant(-1);
        int64_t cr = 1, ci = 0;
        for (int64_t k = 0; k < kCircleOrder; ++k) {
            circle_re(k) = cr;
            circle_im(k) = ci;
            dlog_by_re(cr, (ci > (kPMersenne / 2)) ? 1 : 0) = static_cast<int16_t>(k);
            int64_t nr, ni;
            fp2_mul(cr, ci, gen_re, gen_im, nr, ni);
            cr = nr;
            ci = ni;
        }

        // Matches Python `{ (x*x) % p : x for x in range(p) }` (retains larger root in (p/2, p-1]).
        auto sq_root = std::make_unique<std::array<int16_t, kPMersenne>>();
        sq_root->fill(-1);
        for (int64_t x = 0; x < kPMersenne; ++x) {
            (*sq_root)[(x * x) % kPMersenne] = static_cast<int16_t>(x);
        }

        rep_re.setZero();
        rep_im.setZero();
        for (int64_t t = 1; t < kPMersenne; ++t) {
            for (int64_t a = 0; a < kPMersenne; ++a) {
                int64_t rem = fp_mod(t - a * a);
                int16_t r = (*sq_root)[rem];
                if (r >= 0) {
                    rep_re(t) = a;
                    rep_im(t) = static_cast<int64_t>(r);
                    break;
                }
            }
        }

        rep_minv_re.setZero();
        rep_minv_im.setZero();
        fp_inv.setZero();
        for (int64_t s = 1; s < kPMersenne; ++s) {
            int64_t s_inv = fp_pow(s, kPMersenne - 2, kPMersenne);
            fp_inv(s) = s_inv;
            rep_minv_re(s) = mersenne_reduce_nonneg(rep_re(s) * s_inv);
            rep_minv_im(s) = mersenne_reduce_nonneg((kPMersenne - rep_im(s)) * s_inv);
        }

        split_alpha = rep_re(kPMersenne - 1);
        split_beta = rep_im(kPMersenne - 1);
    }

    int64_t circle_dlog_checked(int64_t re, int64_t im) const {
        if (re < 0 || re >= kPMersenne || im < 0 || im >= kPMersenne) {
            throw std::invalid_argument("Element out of F_8191 bounds");
        }
        if (mersenne_reduce_nonneg(re * re + im * im) != 1) {
            throw std::invalid_argument("Element not on unit circle U(1, F_{8191^2})");
        }
        return static_cast<int64_t>(dlog_by_re(re, (im > (kPMersenne / 2)) ? 1 : 0));
    }

    int64_t circle_dlog_fast(int64_t re, int64_t im) const noexcept {
        return static_cast<int64_t>(dlog_by_re(re, (im > (kPMersenne / 2)) ? 1 : 0));
    }

    static std::shared_ptr<const VersorLutM13> instance() {
        static const std::shared_ptr<const VersorLutM13> kLut = std::make_shared<const VersorLutM13>();
        return kLut;
    }
};

class VersorEngineCpp {
public:
    explicit VersorEngineCpp(std::shared_ptr<const VersorLutM13> lut = VersorLutM13::instance())
        : lut_(std::move(lut)) {}

    void index_to_su2_scalar(int64_t idx, int64_t& u1r, int64_t& u1i, int64_t& u2r, int64_t& u2i) const {
        if (idx < 0 || idx >= kVersorOrder) {
            throw std::invalid_argument("Versor index out of range [0, 549554503680)");
        }
        int64_t q = idx >> 13;
        int64_t r = idx & 0x1FFFLL;
        if (q == 0) {
            u1r = lut_->circle_re(r);
            u1i = lut_->circle_im(r);
            u2r = 0;
            u2i = 0;
        } else if (q == 1) {
            u1r = 0;
            u1i = 0;
            u2r = lut_->circle_re(r);
            u2i = lut_->circle_im(r);
        } else {
            int64_t q2 = q - 2;
            int64_t s = 2 + (q2 >> 13);
            int64_t k1 = q2 & 0x1FFFLL;
            int64_t k2 = r;
            int64_t t = kPMersenne + 1 - s;  // s in [2, 8190] => 1 - s + 8191 in [2, 8190]
            fp2_mul(lut_->rep_re(s), lut_->rep_im(s), lut_->circle_re(k1), lut_->circle_im(k1), u1r, u1i);
            fp2_mul(lut_->rep_re(t), lut_->rep_im(t), lut_->circle_re(k2), lut_->circle_im(k2), u2r, u2i);
        }
    }

    int64_t su2_to_index_scalar(int64_t u1r, int64_t u1i, int64_t u2r, int64_t u2i, bool validate = true) const {
        if (validate) {
            u1r = fp_mod(u1r);
            u1i = fp_mod(u1i);
            u2r = fp_mod(u2r);
            u2i = fp_mod(u2i);
        }
        int64_t s1 = mersenne_reduce_nonneg(u1r * u1r + u1i * u1i);
        int64_t s2 = mersenne_reduce_nonneg(u2r * u2r + u2i * u2i);
        if (validate && mersenne_reduce_nonneg(s1 + s2) != 1) {
            throw std::invalid_argument("Input pair is not in SU(2, F_{8191^2})");
        }
        if (s1 == 1) {
            return lut_->circle_dlog_fast(u1r, u1i);
        }
        if (s1 == 0) {
            return kCircleOrder + lut_->circle_dlog_fast(u2r, u2i);
        }
        int64_t tm = kPMersenne + 1 - s1;
        int64_t c1r, c1i, c2r, c2i;
        fp2_mul(u1r, u1i, lut_->rep_minv_re(s1), lut_->rep_minv_im(s1), c1r, c1i);
        fp2_mul(u2r, u2i, lut_->rep_minv_re(tm), lut_->rep_minv_im(tm), c2r, c2i);
        int64_t k1 = lut_->circle_dlog_fast(c1r, c1i);
        int64_t k2 = lut_->circle_dlog_fast(c2r, c2i);
        int64_t q = (((s1 - 2) << 13) | k1) + 2;
        return (q << 13) | k2;
    }

    MatrixX4i64 index_to_su2(const Eigen::Ref<const ArrayXi64>& indices) const {
        const Eigen::Index n = indices.size();
        MatrixX4i64 out(n, 4);
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t u1r, u1i, u2r, u2i;
            index_to_su2_scalar(indices(i), u1r, u1i, u2r, u2i);
            out(i, 0) = u1r;
            out(i, 1) = u1i;
            out(i, 2) = u2r;
            out(i, 3) = u2i;
        }
        return out;
    }

    ArrayXi64 su2_to_index(
        const Eigen::Ref<const ArrayXi64>& u1r,
        const Eigen::Ref<const ArrayXi64>& u1i,
        const Eigen::Ref<const ArrayXi64>& u2r,
        const Eigen::Ref<const ArrayXi64>& u2i
    ) const {
        const Eigen::Index n = u1r.size();
        if (u1i.size() != n || u2r.size() != n || u2i.size() != n) {
            throw std::invalid_argument("SU(2) component arrays must have identical length");
        }
        ArrayXi64 out(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            out(i) = su2_to_index_scalar(u1r(i), u1i(i), u2r(i), u2i(i), true);
        }
        return out;
    }

    // Returns flattened (n, 4) rows [m00, m01, m10, m11] in SL(2, F_8191).
    MatrixX4i64 index_to_sl2(const Eigen::Ref<const ArrayXi64>& indices) const {
        const Eigen::Index n = indices.size();
        MatrixX4i64 out(n, 4);
        const int64_t alpha = lut_->split_alpha;
        const int64_t beta = lut_->split_beta;
        constexpr int64_t kBias = kPMersenne * kPMersenne;
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t a, b, c, d;
            index_to_su2_scalar(indices(i), a, b, c, d);
            int64_t x = mersenne_reduce_nonneg(alpha * b + kBias - beta * d);
            int64_t y = mersenne_reduce_nonneg(beta * b + alpha * d);
            out(i, 0) = mersenne_reduce_nonneg(a + x);
            out(i, 1) = mersenne_reduce_nonneg(y + kPMersenne - c);
            out(i, 2) = mersenne_reduce_nonneg(y + c);
            out(i, 3) = mersenne_reduce_nonneg(a + kPMersenne - x);
        }
        return out;
    }

    ArrayXi64 sl2_to_index(const Eigen::Ref<const MatrixX4i64>& mats) const {
        const Eigen::Index n = mats.rows();
        ArrayXi64 out(n);
        const int64_t alpha = lut_->split_alpha;
        const int64_t beta = lut_->split_beta;
        constexpr int64_t kBias = kPMersenne * kPMersenne;
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t m00 = fp_mod(mats(i, 0));
            int64_t m01 = fp_mod(mats(i, 1));
            int64_t m10 = fp_mod(mats(i, 2));
            int64_t m11 = fp_mod(mats(i, 3));
            if (mersenne_reduce_nonneg(m00 * m11 + kBias - m01 * m10) != 1) {
                throw std::invalid_argument("Matrix is not in SL(2, F_8191)");
            }
            int64_t a = mersenne_reduce_nonneg((m00 + m11) * kInv2ModP);
            int64_t c = mersenne_reduce_nonneg((m10 + kPMersenne - m01) * kInv2ModP);
            int64_t x = mersenne_reduce_nonneg((m00 + kPMersenne - m11) * kInv2ModP);
            int64_t y = mersenne_reduce_nonneg((m01 + m10) * kInv2ModP);
            int64_t b = mersenne_reduce_nonneg(2 * kBias - alpha * x - beta * y);
            int64_t d = mersenne_reduce_nonneg(beta * x + kBias - alpha * y);
            out(i) = su2_to_index_scalar(a, b, c, d, false);
        }
        return out;
    }

    ArrayXi64 multiply_indices(
        const Eigen::Ref<const ArrayXi64>& left,
        const Eigen::Ref<const ArrayXi64>& right
    ) const {
        const Eigen::Index n = left.size();
        if (right.size() != n) {
            throw std::invalid_argument("multiply_indices requires equal-length arrays");
        }
        ArrayXi64 out(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t u1r, u1i, u2r, u2i, v1r, v1i, v2r, v2i;
            index_to_su2_scalar(left(i), u1r, u1i, u2r, u2i);
            index_to_su2_scalar(right(i), v1r, v1i, v2r, v2i);
            int64_t t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
            fp2_mul(u1r, u1i, v1r, v1i, t1r, t1i);
            fp2_mul(u2r, (u2i == 0) ? 0 : (kPMersenne - u2i), v2r, v2i, t2r, t2i);
            fp2_mul(u2r, u2i, v1r, v1i, t3r, t3i);
            fp2_mul(u1r, (u1i == 0) ? 0 : (kPMersenne - u1i), v2r, v2i, t4r, t4i);
            int64_t w1r = mersenne_reduce_nonneg(t1r + kPMersenne - t2r);
            int64_t w1i = mersenne_reduce_nonneg(t1i + kPMersenne - t2i);
            int64_t w2r = mersenne_reduce_nonneg(t3r + t4r);
            int64_t w2i = mersenne_reduce_nonneg(t3i + t4i);
            out(i) = su2_to_index_scalar(w1r, w1i, w2r, w2i, false);
        }
        return out;
    }

    ArrayXi64 inverse_index(const Eigen::Ref<const ArrayXi64>& indices) const {
        const Eigen::Index n = indices.size();
        ArrayXi64 out(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t u1r, u1i, u2r, u2i;
            index_to_su2_scalar(indices(i), u1r, u1i, u2r, u2i);
            int64_t n1i = (u1i == 0) ? 0 : (kPMersenne - u1i);
            int64_t n2r = (u2r == 0) ? 0 : (kPMersenne - u2r);
            int64_t n2i = (u2i == 0) ? 0 : (kPMersenne - u2i);
            out(i) = su2_to_index_scalar(u1r, n1i, n2r, n2i, false);
        }
        return out;
    }

    // Plain Bruhat/first-column SL(2, F_8191) ranking in C++ for apples-to-apples comparison.
    MatrixX4i64 naive_sl2_unrank(const Eigen::Ref<const ArrayXi64>& indices) const {
        const Eigen::Index n = indices.size();
        MatrixX4i64 out(n, 4);
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t idx = indices(i);
            if (idx < 0 || idx >= kVersorOrder) {
                throw std::invalid_argument("SL(2) index out of range");
            }
            int64_t r = idx / kPMersenne + 1;
            int64_t t = idx % kPMersenne;
            int64_t a = r / kPMersenne;
            int64_t c = r % kPMersenne;
            int64_t b, d;
            if (a != 0) {
                b = t;
                d = mersenne_reduce_nonneg(mersenne_reduce_nonneg(1 + t * c) * lut_->fp_inv(a));
            } else {
                b = (lut_->fp_inv(c) == 0) ? 0 : (kPMersenne - lut_->fp_inv(c));
                d = t;
            }
            out(i, 0) = a;
            out(i, 1) = b;
            out(i, 2) = c;
            out(i, 3) = d;
        }
        return out;
    }

    ArrayXi64 naive_sl2_rank(const Eigen::Ref<const MatrixX4i64>& mats) const {
        const Eigen::Index n = mats.rows();
        ArrayXi64 out(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            int64_t a = mats(i, 0), b = mats(i, 1), c = mats(i, 2), d = mats(i, 3);
            out(i) = (a * kPMersenne + c - 1) * kPMersenne + ((a != 0) ? b : d);
        }
        return out;
    }

    const VersorLutM13& lut() const noexcept { return *lut_; }

private:
    std::shared_ptr<const VersorLutM13> lut_;
};

// MZI brickwall circuit over U(2, F_{8191^2}), owned via std::shared_ptr<MziMeshCircuitCpp>.
using ArrayXu32 = Eigen::Array<uint32_t, Eigen::Dynamic, 1>;
using MatrixXu32Row = Eigen::Matrix<uint32_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
inline uint32x4_t mersenne_reduce_u32x4(uint32x4_t v) noexcept {
    const uint32x4_t mask = vdupq_n_u32(0x1FFFU);
    const uint32x4_t p_vec = vdupq_n_u32(static_cast<uint32_t>(kPMersenne));
    v = vaddq_u32(vandq_u32(v, mask), vshrq_n_u32(v, 13));
    v = vaddq_u32(vandq_u32(v, mask), vshrq_n_u32(v, 13));
    uint32x4_t ge = vcgeq_u32(v, p_vec);
    return vbslq_u32(ge, vsubq_u32(v, p_vec), v);
}

inline void fp2_mul_u32x4(
    uint32x4_t ar,
    uint32x4_t ai,
    uint32x4_t br,
    uint32x4_t bi,
    uint32x4_t& out_r,
    uint32x4_t& out_i
) noexcept {
    const uint32x4_t bias = vdupq_n_u32(static_cast<uint32_t>(kPMersenne * kPMersenne));
    uint32x4_t rr = vsubq_u32(vaddq_u32(vmulq_u32(ar, br), bias), vmulq_u32(ai, bi));
    uint32x4_t ri = vaddq_u32(vmulq_u32(ar, bi), vmulq_u32(ai, br));
    out_r = mersenne_reduce_u32x4(rr);
    out_i = mersenne_reduce_u32x4(ri);
}
#endif

struct MziBeamSplitterOp {
    int mode_a;
    int mode_b;
    ArrayXi64 u1_re;
    ArrayXi64 u1_im;
    ArrayXi64 u2_re;
    ArrayXi64 u2_im;
    ArrayXi64 det_re;
    ArrayXi64 det_im;

    // Precomputed 32-bit entries for 4-wide NEON SIMD forward & inverse beam-splitter sweeps
    ArrayXu32 u1r_32, u1i_32, n_u1i_32;
    ArrayXu32 u2r_32, u2i_32, n_u2i_32;
    ArrayXu32 e01r_32, e01i_32, n_e01i_32;
    ArrayXu32 e11r_32, e11i_32, n_e11i_32;

    void finalize() {
        const Eigen::Index m = u1_re.size();
        u1r_32.resize(m); u1i_32.resize(m); n_u1i_32.resize(m);
        u2r_32.resize(m); u2i_32.resize(m); n_u2i_32.resize(m);
        e01r_32.resize(m); e01i_32.resize(m); n_e01i_32.resize(m);
        e11r_32.resize(m); e11i_32.resize(m); n_e11i_32.resize(m);
        for (Eigen::Index j = 0; j < m; ++j) {
            int64_t u1r = u1_re(j), u1i = u1_im(j);
            int64_t u2r = u2_re(j), u2i = u2_im(j);
            int64_t dr = det_re(j), di = det_im(j);
            int64_t n_u1i = (u1i == 0) ? 0 : (kPMersenne - u1i);
            int64_t n_u2i = (u2i == 0) ? 0 : (kPMersenne - u2i);
            int64_t du2r, du2i, e11r, e11i;
            fp2_mul(dr, di, u2r, n_u2i, du2r, du2i);
            int64_t e01r = (du2r == 0) ? 0 : (kPMersenne - du2r);
            int64_t e01i = (du2i == 0) ? 0 : (kPMersenne - du2i);
            fp2_mul(dr, di, u1r, n_u1i, e11r, e11i);

            u1r_32(j) = static_cast<uint32_t>(u1r);
            u1i_32(j) = static_cast<uint32_t>(u1i);
            n_u1i_32(j) = static_cast<uint32_t>(n_u1i);
            u2r_32(j) = static_cast<uint32_t>(u2r);
            u2i_32(j) = static_cast<uint32_t>(u2i);
            n_u2i_32(j) = static_cast<uint32_t>(n_u2i);
            e01r_32(j) = static_cast<uint32_t>(e01r);
            e01i_32(j) = static_cast<uint32_t>(e01i);
            n_e01i_32(j) = static_cast<uint32_t>((e01i == 0) ? 0 : (kPMersenne - e01i));
            e11r_32(j) = static_cast<uint32_t>(e11r);
            e11i_32(j) = static_cast<uint32_t>(e11i);
            n_e11i_32(j) = static_cast<uint32_t>((e11i == 0) ? 0 : (kPMersenne - e11i));
        }
    }
};

struct MziMeshCircuitCpp {
    int num_modes;
    int dim_n;
    int depth;
    bool compact_row0;
    std::vector<std::vector<MziBeamSplitterOp>> layers;
};

class FiniteUnitaryMeshCpp {
public:
    FiniteUnitaryMeshCpp(
        int num_modes = 8,
        int dim_n = 64,
        int depth = 4,
        bool compact_row0 = false,
        std::shared_ptr<const VersorLutM13> lut = VersorLutM13::instance()
    )
        : num_modes_(num_modes),
          dim_n_(dim_n),
          depth_(depth),
          compact_row0_(compact_row0),
          lambda_display_(1.0 / (2.0 * std::sqrt(2.0) * static_cast<double>(dim_n - 1))),
          lut_(std::move(lut)),
          versor_(std::make_unique<VersorEngineCpp>(lut_)) {
        if (num_modes_ < 2 || (num_modes_ % 2) != 0) {
            throw std::invalid_argument("num_modes must be an even integer >= 2");
        }
        if (dim_n_ < 4 || (dim_n_ & (dim_n_ - 1)) != 0) {
            throw std::invalid_argument("dim_n must be a power of two >= 4");
        }
        if (depth_ < 1) {
            throw std::invalid_argument("depth must be >= 1");
        }
    }

    int num_modes() const noexcept { return num_modes_; }
    int dim_n() const noexcept { return dim_n_; }
    int depth() const noexcept { return depth_; }
    bool compact_row0() const noexcept { return compact_row0_; }
    double lambda_display() const noexcept { return lambda_display_; }

    Eigen::Index num_pairs() const noexcept {
        return compact_row0_ ? static_cast<Eigen::Index>(dim_n_ - 1)
                             : static_cast<Eigen::Index>(dim_n_) * (dim_n_ - 1) / 2;
    }

    std::shared_ptr<MziMeshCircuitCpp> sample_mesh_seeded(uint64_t seed) const {
        auto circuit = std::make_shared<MziMeshCircuitCpp>();
        circuit->num_modes = num_modes_;
        circuit->dim_n = dim_n_;
        circuit->depth = depth_;
        circuit->compact_row0 = compact_row0_;
        circuit->layers.resize(static_cast<size_t>(depth_));

        std::mt19937_64 gen(seed);
        std::uniform_int_distribution<int64_t> dist_versor(0, kVersorOrder - 1);
        std::uniform_int_distribution<int64_t> dist_circle(0, kCircleOrder - 1);

        const Eigen::Index m_pairs = num_pairs();
        std::vector<int> perm(static_cast<size_t>(num_modes_));
        for (int i = 0; i < num_modes_; ++i) perm[static_cast<size_t>(i)] = i;

        for (int d = 0; d < depth_; ++d) {
            std::shuffle(perm.begin(), perm.end(), gen);
            auto& ops = circuit->layers[static_cast<size_t>(d)];
            ops.reserve(static_cast<size_t>(num_modes_ / 2));
            for (int k = 0; k < num_modes_ / 2; ++k) {
                MziBeamSplitterOp op;
                op.mode_a = perm[static_cast<size_t>(2 * k)];
                op.mode_b = perm[static_cast<size_t>(2 * k + 1)];
                op.u1_re.resize(m_pairs);
                op.u1_im.resize(m_pairs);
                op.u2_re.resize(m_pairs);
                op.u2_im.resize(m_pairs);
                op.det_re.resize(m_pairs);
                op.det_im.resize(m_pairs);
                for (Eigen::Index j = 0; j < m_pairs; ++j) {
                    int64_t u1r, u1i, u2r, u2i;
                    versor_->index_to_su2_scalar(dist_versor(gen), u1r, u1i, u2r, u2i);
                    int64_t c_idx = dist_circle(gen);
                    op.u1_re(j) = u1r;
                    op.u1_im(j) = u1i;
                    op.u2_re(j) = u2r;
                    op.u2_im(j) = u2i;
                    op.det_re(j) = lut_->circle_re(c_idx);
                    op.det_im(j) = lut_->circle_im(c_idx);
                }
                op.finalize();
                ops.push_back(std::move(op));
            }
        }
        return circuit;
    }

    std::pair<MatrixXi64Row, MatrixXi64Row> forward_mesh(
        const Eigen::Ref<const MatrixXi64Row>& mode_phases,
        const MziMeshCircuitCpp& circuit
    ) const {
        if (mode_phases.rows() != num_modes_ || mode_phases.cols() != dim_n_ - 1) {
            throw std::invalid_argument("mode_phases must have shape (num_modes, dim_n - 1)");
        }
        const Eigen::Index m_pairs = num_pairs();
        auto w_re = std::make_unique<MatrixXu32Row>(num_modes_, m_pairs);
        auto w_im = std::make_unique<MatrixXu32Row>(num_modes_, m_pairs);
        auto x = std::make_unique<std::vector<int64_t>>(static_cast<size_t>(dim_n_), 0);
        for (int p = 0; p < num_modes_; ++p) {
            (*x)[0] = 0;
            for (int j = 0; j < dim_n_ - 1; ++j) {
                int64_t ph = mode_phases(p, j);
                if (ph < 0 || ph >= kCircleOrder) {
                    throw std::invalid_argument("Phase entry out of [0, 8192)");
                }
                (*x)[static_cast<size_t>(j + 1)] = ph;
            }
            if (compact_row0_) {
                for (int j = 1; j < dim_n_; ++j) {
                    int64_t diff = ((*x)[0] - (*x)[static_cast<size_t>(j)]) & 0x1FFFLL;
                    (*w_re)(p, j - 1) = static_cast<uint32_t>(lut_->circle_re(diff));
                    (*w_im)(p, j - 1) = static_cast<uint32_t>(lut_->circle_im(diff));
                }
            } else {
                Eigen::Index idx = 0;
                for (int i = 0; i < dim_n_; ++i) {
                    for (int j = i + 1; j < dim_n_; ++j) {
                        int64_t diff = ((*x)[static_cast<size_t>(i)] - (*x)[static_cast<size_t>(j)]) & 0x1FFFLL;
                        (*w_re)(p, idx) = static_cast<uint32_t>(lut_->circle_re(diff));
                        (*w_im)(p, idx) = static_cast<uint32_t>(lut_->circle_im(diff));
                        ++idx;
                    }
                }
            }
        }

        for (const auto& ops : circuit.layers) {
            for (const auto& op : ops) {
                uint32_t* __restrict va_r = w_re->row(op.mode_a).data();
                uint32_t* __restrict va_i = w_im->row(op.mode_a).data();
                uint32_t* __restrict vb_r = w_re->row(op.mode_b).data();
                uint32_t* __restrict vb_i = w_im->row(op.mode_b).data();
                const uint32_t* __restrict u1r = op.u1r_32.data();
                const uint32_t* __restrict u1i = op.u1i_32.data();
                const uint32_t* __restrict u2r = op.u2r_32.data();
                const uint32_t* __restrict u2i = op.u2i_32.data();
                const uint32_t* __restrict e01r = op.e01r_32.data();
                const uint32_t* __restrict e01i = op.e01i_32.data();
                const uint32_t* __restrict e11r = op.e11r_32.data();
                const uint32_t* __restrict e11i = op.e11i_32.data();

                Eigen::Index j = 0;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
                for (; j + 4 <= m_pairs; j += 4) {
                    uint32x4_t ar = vld1q_u32(va_r + j), ai = vld1q_u32(va_i + j);
                    uint32x4_t br = vld1q_u32(vb_r + j), bi = vld1q_u32(vb_i + j);
                    uint32x4_t t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                    fp2_mul_u32x4(vld1q_u32(u1r + j), vld1q_u32(u1i + j), ar, ai, t1r, t1i);
                    fp2_mul_u32x4(vld1q_u32(e01r + j), vld1q_u32(e01i + j), br, bi, t2r, t2i);
                    fp2_mul_u32x4(vld1q_u32(u2r + j), vld1q_u32(u2i + j), ar, ai, t3r, t3i);
                    fp2_mul_u32x4(vld1q_u32(e11r + j), vld1q_u32(e11i + j), br, bi, t4r, t4i);
                    vst1q_u32(va_r + j, mersenne_reduce_u32x4(vaddq_u32(t1r, t2r)));
                    vst1q_u32(va_i + j, mersenne_reduce_u32x4(vaddq_u32(t1i, t2i)));
                    vst1q_u32(vb_r + j, mersenne_reduce_u32x4(vaddq_u32(t3r, t4r)));
                    vst1q_u32(vb_i + j, mersenne_reduce_u32x4(vaddq_u32(t3i, t4i)));
                }
#endif
                for (; j < m_pairs; ++j) {
                    int64_t var = va_r[j], vai = va_i[j], vbr = vb_r[j], vbi = vb_i[j];
                    int64_t t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                    fp2_mul(u1r[j], u1i[j], var, vai, t1r, t1i);
                    fp2_mul(e01r[j], e01i[j], vbr, vbi, t2r, t2i);
                    fp2_mul(u2r[j], u2i[j], var, vai, t3r, t3i);
                    fp2_mul(e11r[j], e11i[j], vbr, vbi, t4r, t4i);
                    va_r[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t1r + t2r));
                    va_i[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t1i + t2i));
                    vb_r[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t3r + t4r));
                    vb_i[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t3i + t4i));
                }
            }
        }
        MatrixXi64Row v_re = w_re->cast<int64_t>();
        MatrixXi64Row v_im = w_im->cast<int64_t>();
        return {std::move(v_re), std::move(v_im)};
    }

    MatrixXi64Row inverse_mesh(
        const Eigen::Ref<const MatrixXi64Row>& v_re_in,
        const Eigen::Ref<const MatrixXi64Row>& v_im_in,
        const MziMeshCircuitCpp& circuit
    ) const {
        const Eigen::Index m_pairs = num_pairs();
        if (v_re_in.rows() != num_modes_ || v_re_in.cols() != m_pairs ||
            v_im_in.rows() != num_modes_ || v_im_in.cols() != m_pairs) {
            throw std::invalid_argument("Invalid (v_re, v_im) shape for inverse_mesh");
        }
        auto w_re = std::make_unique<MatrixXu32Row>(v_re_in.cast<uint32_t>());
        auto w_im = std::make_unique<MatrixXu32Row>(v_im_in.cast<uint32_t>());

        for (auto it = circuit.layers.rbegin(); it != circuit.layers.rend(); ++it) {
            for (auto oit = it->rbegin(); oit != it->rend(); ++oit) {
                const auto& op = *oit;
                uint32_t* __restrict va_r = w_re->row(op.mode_a).data();
                uint32_t* __restrict va_i = w_im->row(op.mode_a).data();
                uint32_t* __restrict vb_r = w_re->row(op.mode_b).data();
                uint32_t* __restrict vb_i = w_im->row(op.mode_b).data();
                const uint32_t* __restrict u1r = op.u1r_32.data();
                const uint32_t* __restrict n_u1i = op.n_u1i_32.data();
                const uint32_t* __restrict u2r = op.u2r_32.data();
                const uint32_t* __restrict n_u2i = op.n_u2i_32.data();
                const uint32_t* __restrict e01r = op.e01r_32.data();
                const uint32_t* __restrict n_e01i = op.n_e01i_32.data();
                const uint32_t* __restrict e11r = op.e11r_32.data();
                const uint32_t* __restrict n_e11i = op.n_e11i_32.data();

                Eigen::Index j = 0;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
                for (; j + 4 <= m_pairs; j += 4) {
                    uint32x4_t ar = vld1q_u32(va_r + j), ai = vld1q_u32(va_i + j);
                    uint32x4_t br = vld1q_u32(vb_r + j), bi = vld1q_u32(vb_i + j);
                    uint32x4_t t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                    fp2_mul_u32x4(vld1q_u32(u1r + j), vld1q_u32(n_u1i + j), ar, ai, t1r, t1i);
                    fp2_mul_u32x4(vld1q_u32(u2r + j), vld1q_u32(n_u2i + j), br, bi, t2r, t2i);
                    fp2_mul_u32x4(vld1q_u32(e01r + j), vld1q_u32(n_e01i + j), ar, ai, t3r, t3i);
                    fp2_mul_u32x4(vld1q_u32(e11r + j), vld1q_u32(n_e11i + j), br, bi, t4r, t4i);
                    vst1q_u32(va_r + j, mersenne_reduce_u32x4(vaddq_u32(t1r, t2r)));
                    vst1q_u32(va_i + j, mersenne_reduce_u32x4(vaddq_u32(t1i, t2i)));
                    vst1q_u32(vb_r + j, mersenne_reduce_u32x4(vaddq_u32(t3r, t4r)));
                    vst1q_u32(vb_i + j, mersenne_reduce_u32x4(vaddq_u32(t3i, t4i)));
                }
#endif
                for (; j < m_pairs; ++j) {
                    int64_t war = va_r[j], wai = va_i[j], wbr = vb_r[j], wbi = vb_i[j];
                    int64_t t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                    fp2_mul(u1r[j], n_u1i[j], war, wai, t1r, t1i);
                    fp2_mul(u2r[j], n_u2i[j], wbr, wbi, t2r, t2i);
                    fp2_mul(e01r[j], n_e01i[j], war, wai, t3r, t3i);
                    fp2_mul(e11r[j], n_e11i[j], wbr, wbi, t4r, t4i);
                    va_r[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t1r + t2r));
                    va_i[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t1i + t2i));
                    vb_r[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t3r + t4r));
                    vb_i[j] = static_cast<uint32_t>(mersenne_reduce_nonneg(t3i + t4i));
                }
            }
        }

        MatrixXi64Row recovered(num_modes_, dim_n_ - 1);
        for (int p = 0; p < num_modes_; ++p) {
            for (int j = 0; j < dim_n_ - 1; ++j) {
                int64_t neg_x = lut_->circle_dlog_checked((*w_re)(p, j), (*w_im)(p, j));
                recovered(p, j) = (-neg_x) & 0x1FFFLL;
            }
        }
        return recovered;
    }

    std::vector<MatrixXcdRow> lift_to_density_matrices(
        const Eigen::Ref<const MatrixXi64Row>& v_re,
        const Eigen::Ref<const MatrixXi64Row>& v_im
    ) const {
        if (compact_row0_) {
            throw std::invalid_argument("Density matrix lift requires compact_row0=False");
        }
        const Eigen::Index m_pairs = num_pairs();
        if (v_re.rows() != num_modes_ || v_re.cols() != m_pairs ||
            v_im.rows() != num_modes_ || v_im.cols() != m_pairs) {
            throw std::invalid_argument("Invalid (v_re, v_im) shape for lift_to_density_matrices");
        }
        constexpr int64_t half = kPMersenne / 2;
        const double scale_off = lambda_display_ / static_cast<double>(dim_n_);
        const double inv_half = 1.0 / static_cast<double>(half);
        const double inv_n = 1.0 / static_cast<double>(dim_n_);

        std::vector<MatrixXcdRow> mats;
        mats.reserve(static_cast<size_t>(num_modes_));
        auto work = std::make_unique<MatrixXcdRow>(dim_n_, dim_n_);

        for (int p = 0; p < num_modes_; ++p) {
            work->setZero();
            work->diagonal().setConstant(std::complex<double>(inv_n, 0.0));
            Eigen::Index idx = 0;
            for (int i = 0; i < dim_n_; ++i) {
                for (int j = i + 1; j < dim_n_; ++j) {
                    int64_t vr = v_re(p, idx);
                    int64_t vi = v_im(p, idx);
                    double rc = static_cast<double>((vr > half) ? (vr - kPMersenne) : vr) * inv_half;
                    double ic = static_cast<double>((vi > half) ? (vi - kPMersenne) : vi) * inv_half;
                    std::complex<double> off(scale_off * rc, scale_off * ic);
                    (*work)(i, j) = off;
                    (*work)(j, i) = std::conj(off);
                    ++idx;
                }
            }
            // Fast 2D Walsh-Hadamard transform H * st * H^T (H = H^T, normalized by 1/sqrt(N) per axis => 1/N total)
            for (int h = 1; h < dim_n_; h <<= 1) {
                for (int base = 0; base < dim_n_; base += 2 * h) {
                    for (int k = 0; k < h; ++k) {
                        int r0 = base + k;
                        int r1 = base + h + k;
                        for (int c = 0; c < dim_n_; ++c) {
                            auto a = (*work)(r0, c);
                            auto b = (*work)(r1, c);
                            (*work)(r0, c) = a + b;
                            (*work)(r1, c) = a - b;
                        }
                    }
                }
            }
            for (int h = 1; h < dim_n_; h <<= 1) {
                for (int base = 0; base < dim_n_; base += 2 * h) {
                    for (int k = 0; k < h; ++k) {
                        int c0 = base + k;
                        int c1 = base + h + k;
                        for (int r = 0; r < dim_n_; ++r) {
                            auto a = (*work)(r, c0);
                            auto b = (*work)(r, c1);
                            (*work)(r, c0) = a + b;
                            (*work)(r, c1) = a - b;
                        }
                    }
                }
            }
            (*work) *= inv_n;
            MatrixXcdRow herm = 0.5 * ((*work) + work->adjoint());
            mats.push_back(std::move(herm));
        }
        return mats;
    }

private:
    int num_modes_;
    int dim_n_;
    int depth_;
    bool compact_row0_;
    double lambda_display_;
    std::shared_ptr<const VersorLutM13> lut_;
    std::unique_ptr<VersorEngineCpp> versor_;
};

}  // namespace equipoise
