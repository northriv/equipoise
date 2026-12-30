// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <arm_neon.h>
#endif
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
#include <dispatch/dispatch.h>
#else
#include <exception>
#include <mutex>
#include <thread>
#endif

namespace equipoise {

using MatrixXu64Row = Eigen::Matrix<uint64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixXu8Row = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ArrayXu8 = Eigen::Array<uint8_t, Eigen::Dynamic, 1>;

inline constexpr int kMaxStackWords = 64;  // Up to 4,096 qubits on stack without heap allocation

inline int words_for_qubits(int n) noexcept {
    return (n + 63) >> 6;
}

inline uint64_t tail_mask_for_qubits(int n) noexcept {
    int rem = n & 63;
    return (rem == 0) ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1);
}

// Single-popcount parity symplectic inner product across W X-words and W Z-words (NEON fast path for W == 3).
inline int symp_inner_product_words(
    const uint64_t* __restrict x1,
    const uint64_t* __restrict z1,
    const uint64_t* __restrict x2,
    const uint64_t* __restrict z2,
    int W
) noexcept {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
    if (W == 3) {
        uint64x2_t a01 = vld1q_u64(x1);
        uint64x2_t b01 = vld1q_u64(z1);
        uint64x2_t c01 = vld1q_u64(x2);
        uint64x2_t d01 = vld1q_u64(z2);
        uint64x2_t acc01 = veorq_u64(vandq_u64(a01, d01), vandq_u64(b01, c01));
        uint64x1_t a2 = vld1_u64(x1 + 2);
        uint64x1_t b2 = vld1_u64(z1 + 2);
        uint64x1_t c2 = vld1_u64(x2 + 2);
        uint64x1_t d2 = vld1_u64(z2 + 2);
        uint64x1_t acc2 = veor_u64(vand_u64(a2, d2), vand_u64(b2, c2));
        uint64x1_t folded = veor_u64(veor_u64(vget_low_u64(acc01), vget_high_u64(acc01)), acc2);
        return static_cast<int>(vaddv_u8(vcnt_u8(vreinterpret_u8_u64(folded))) & 1U);
    }
    int w = 0;
    uint64x2_t v_acc = vdupq_n_u64(0);
    for (; w + 2 <= W; w += 2) {
        uint64x2_t a = vld1q_u64(x1 + w);
        uint64x2_t b = vld1q_u64(z1 + w);
        uint64x2_t c = vld1q_u64(x2 + w);
        uint64x2_t d = vld1q_u64(z2 + w);
        v_acc = veorq_u64(v_acc, veorq_u64(vandq_u64(a, d), vandq_u64(b, c)));
    }
    uint64x1_t fold = veor_u64(vget_low_u64(v_acc), vget_high_u64(v_acc));
    if (w < W) {
        uint64x1_t a = vld1_u64(x1 + w);
        uint64x1_t b = vld1_u64(z1 + w);
        uint64x1_t c = vld1_u64(x2 + w);
        uint64x1_t d = vld1_u64(z2 + w);
        fold = veor_u64(fold, veor_u64(vand_u64(a, d), vand_u64(b, c)));
    }
    return static_cast<int>(vaddv_u8(vcnt_u8(vreinterpret_u8_u64(fold))) & 1U);
#else
    if (W == 3) {
        uint64_t acc = (x1[0] & z2[0]) ^ (z1[0] & x2[0]) ^
                       (x1[1] & z2[1]) ^ (z1[1] & x2[1]) ^
                       (x1[2] & z2[2]) ^ (z1[2] & x2[2]);
        return std::popcount(acc) & 1;
    }
    uint64_t acc = 0;
    for (int w = 0; w < W; ++w) {
        acc ^= (x1[w] & z2[w]) ^ (z1[w] & x2[w]);
    }
    return std::popcount(acc) & 1;
#endif
}

// Exact NEON / bit-sliced Aaronson-Gottesman Pauli g-phase sum in Z (zero GP<->NEON register stalls).
inline int pauli_g_sum_words(
    const uint64_t* __restrict x1,
    const uint64_t* __restrict z1,
    const uint64_t* __restrict x2,
    const uint64_t* __restrict z2,
    int W
) noexcept {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
    if (W == 3) {
        uint64x2_t a01 = vld1q_u64(x1);
        uint64x2_t b01 = vld1q_u64(z1);
        uint64x2_t c01 = vld1q_u64(x2);
        uint64x2_t d01 = vld1q_u64(z2);
        uint64x2_t a_nb01 = vbicq_u64(a01, b01);
        uint64x2_t b_na01 = vbicq_u64(b01, a01);
        uint64x2_t ab01 = vandq_u64(a01, b01);
        uint64x2_t cd01 = vandq_u64(c01, d01);
        uint64x2_t c_nd01 = vbicq_u64(c01, d01);
        uint64x2_t d_nc01 = vbicq_u64(d01, c01);
        uint64x2_t pos01 = vorrq_u64(
            vorrq_u64(vandq_u64(a_nb01, cd01), vandq_u64(b_na01, c_nd01)), vandq_u64(ab01, d_nc01)
        );
        uint64x2_t neg01 = vorrq_u64(
            vorrq_u64(vandq_u64(a_nb01, d_nc01), vandq_u64(b_na01, cd01)), vandq_u64(ab01, c_nd01)
        );

        uint64x1_t a2 = vld1_u64(x1 + 2);
        uint64x1_t b2 = vld1_u64(z1 + 2);
        uint64x1_t c2 = vld1_u64(x2 + 2);
        uint64x1_t d2 = vld1_u64(z2 + 2);
        uint64x1_t a_nb2 = vbic_u64(a2, b2);
        uint64x1_t b_na2 = vbic_u64(b2, a2);
        uint64x1_t ab2 = vand_u64(a2, b2);
        uint64x1_t cd2 = vand_u64(c2, d2);
        uint64x1_t c_nd2 = vbic_u64(c2, d2);
        uint64x1_t d_nc2 = vbic_u64(d2, c2);
        uint64x1_t pos2 = vorr_u64(vorr_u64(vand_u64(a_nb2, cd2), vand_u64(b_na2, c_nd2)), vand_u64(ab2, d_nc2));
        uint64x1_t neg2 = vorr_u64(vorr_u64(vand_u64(a_nb2, d_nc2), vand_u64(b_na2, cd2)), vand_u64(ab2, c_nd2));

        int p_sum = static_cast<int>(vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(pos01)))) +
                    static_cast<int>(vaddv_u8(vcnt_u8(vreinterpret_u8_u64(pos2))));
        int n_sum = static_cast<int>(vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(neg01)))) +
                    static_cast<int>(vaddv_u8(vcnt_u8(vreinterpret_u8_u64(neg2))));
        return p_sum - n_sum;
    }
    int total_neon = 0;
    int w_n = 0;
    for (; w_n + 2 <= W; w_n += 2) {
        uint64x2_t a = vld1q_u64(x1 + w_n);
        uint64x2_t b = vld1q_u64(z1 + w_n);
        uint64x2_t c = vld1q_u64(x2 + w_n);
        uint64x2_t d = vld1q_u64(z2 + w_n);
        uint64x2_t a_nb = vbicq_u64(a, b);
        uint64x2_t b_na = vbicq_u64(b, a);
        uint64x2_t ab = vandq_u64(a, b);
        uint64x2_t cd = vandq_u64(c, d);
        uint64x2_t c_nd = vbicq_u64(c, d);
        uint64x2_t d_nc = vbicq_u64(d, c);
        uint64x2_t pos = vorrq_u64(vorrq_u64(vandq_u64(a_nb, cd), vandq_u64(b_na, c_nd)), vandq_u64(ab, d_nc));
        uint64x2_t neg = vorrq_u64(vorrq_u64(vandq_u64(a_nb, d_nc), vandq_u64(b_na, cd)), vandq_u64(ab, c_nd));
        total_neon += static_cast<int>(vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(pos)))) -
                      static_cast<int>(vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(neg))));
    }
    if (w_n < W) {
        const uint64_t a = x1[w_n], b = z1[w_n], c = x2[w_n], d = z2[w_n];
        const uint64_t pos = (a & ~b & c & d) | (~a & b & c & ~d) | (a & b & ~c & d);
        const uint64_t neg = (a & ~b & ~c & d) | (~a & b & c & d) | (a & b & c & ~d);
        total_neon += std::popcount(pos) - std::popcount(neg);
    }
    return total_neon;
#else
    auto word_g = [](uint64_t a, uint64_t b, uint64_t c, uint64_t d) noexcept -> int {
        const uint64_t pos = (a & ~b & c & d) | (~a & b & c & ~d) | (a & b & ~c & d);
        const uint64_t neg = (a & ~b & ~c & d) | (~a & b & c & d) | (a & b & c & ~d);
        return std::popcount(pos) - std::popcount(neg);
    };
    int total = 0;
    for (int w = 0; w < W; ++w) {
        total += word_g(x1[w], z1[w], x2[w], z2[w]);
    }
    return total;
#endif
}

inline void xor_words_in_place(uint64_t* __restrict dst, const uint64_t* __restrict src, int count) noexcept {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(EQUIPOISE_PORTABLE_CPP)
    int w = 0;
    for (; w + 2 <= count; w += 2) {
        vst1q_u64(dst + w, veorq_u64(vld1q_u64(dst + w), vld1q_u64(src + w)));
    }
    if (w < count) {
        dst[w] ^= src[w];
    }
#else
    for (int w = 0; w < count; ++w) {
        dst[w] ^= src[w];
    }
#endif
}

// Bit-packed stabilizer or Pauli list: rows x (2 * W) uint64_t words + row sign bits,
// managed via kamepoolalloc-backed std::shared_ptr<BitPackedTableauCpp>.
class BitPackedTableauCpp : public KamePooledObject {
public:
    BitPackedTableauCpp(int num_qubits, int num_rows)
        : num_qubits_(num_qubits),
          num_words_(words_for_qubits(num_qubits)),
          xz_words_(MatrixXu64Row::Zero(num_rows, 2 * words_for_qubits(num_qubits))),
          signs_(ArrayXu8::Zero(num_rows)) {
        if (num_qubits_ < 1 || num_qubits_ > 4096) {
            throw std::invalid_argument("num_qubits must be in [1, 4096]");
        }
        if (num_rows < 0) {
            throw std::invalid_argument("num_rows must be >= 0");
        }
    }

    int num_qubits() const noexcept { return num_qubits_; }
    int num_words() const noexcept { return num_words_; }
    int num_rows() const noexcept { return static_cast<int>(xz_words_.rows()); }

    MatrixXu64Row& xz_words() noexcept { return xz_words_; }
    const MatrixXu64Row& xz_words() const noexcept { return xz_words_; }
    ArrayXu8& signs() noexcept { return signs_; }
    const ArrayXu8& signs() const noexcept { return signs_; }

    uint64_t* x_ptr(int row) noexcept { return xz_words_.data() + static_cast<size_t>(row) * (2 * num_words_); }
    const uint64_t* x_ptr(int row) const noexcept {
        return xz_words_.data() + static_cast<size_t>(row) * (2 * num_words_);
    }
    uint64_t* z_ptr(int row) noexcept {
        return xz_words_.data() + static_cast<size_t>(row) * (2 * num_words_) + num_words_;
    }
    const uint64_t* z_ptr(int row) const noexcept {
        return xz_words_.data() + static_cast<size_t>(row) * (2 * num_words_) + num_words_;
    }

    int get_x(int row, int q) const noexcept {
        return static_cast<int>((x_ptr(row)[q >> 6] >> (q & 63)) & 1ULL);
    }
    int get_z(int row, int q) const noexcept {
        return static_cast<int>((z_ptr(row)[q >> 6] >> (q & 63)) & 1ULL);
    }
    void set_x(int row, int q, int val) noexcept {
        uint64_t mask = uint64_t{1} << (q & 63);
        if (val) x_ptr(row)[q >> 6] |= mask;
        else x_ptr(row)[q >> 6] &= ~mask;
    }
    void set_z(int row, int q, int val) noexcept {
        uint64_t mask = uint64_t{1} << (q & 63);
        if (val) z_ptr(row)[q >> 6] |= mask;
        else z_ptr(row)[q >> 6] &= ~mask;
    }

    std::shared_ptr<BitPackedTableauCpp> clone() const {
        auto copy = kame_make_shared<BitPackedTableauCpp>(num_qubits_, num_rows());
        copy->xz_words_ = xz_words_;
        copy->signs_ = signs_;
        return copy;
    }

    static std::shared_ptr<BitPackedTableauCpp> from_dense_tableau(
        const Eigen::Ref<const MatrixXu8Row>& dense
    ) {
        const int rows = static_cast<int>(dense.rows());
        const int cols = static_cast<int>(dense.cols());
        if (cols < 3 || ((cols - 1) & 1) != 0) {
            throw std::invalid_argument("dense tableau must have 2*n + 1 columns");
        }
        const int n = (cols - 1) / 2;
        auto tab = kame_make_shared<BitPackedTableauCpp>(n, rows);
        for (int r = 0; r < rows; ++r) {
            uint64_t* xp = tab->x_ptr(r);
            uint64_t* zp = tab->z_ptr(r);
            for (int q = 0; q < n; ++q) {
                uint8_t xv = dense(r, q);
                uint8_t zv = dense(r, n + q);
                if (xv > 1 || zv > 1) {
                    throw std::invalid_argument("tableau entries must be binary {0, 1}");
                }
                if (xv) xp[q >> 6] |= (uint64_t{1} << (q & 63));
                if (zv) zp[q >> 6] |= (uint64_t{1} << (q & 63));
            }
            uint8_t sv = dense(r, 2 * n);
            if (sv > 1) {
                throw std::invalid_argument("tableau sign entries must be binary {0, 1}");
            }
            tab->signs_(r) = sv;
        }
        return tab;
    }

    MatrixXu8Row to_dense_tableau() const {
        const int rows = num_rows();
        const int n = num_qubits_;
        MatrixXu8Row out = MatrixXu8Row::Zero(rows, 2 * n + 1);
        for (int r = 0; r < rows; ++r) {
            const uint64_t* xp = x_ptr(r);
            const uint64_t* zp = z_ptr(r);
            for (int q = 0; q < n; ++q) {
                out(r, q) = static_cast<uint8_t>((xp[q >> 6] >> (q & 63)) & 1ULL);
                out(r, n + q) = static_cast<uint8_t>((zp[q >> 6] >> (q & 63)) & 1ULL);
            }
            out(r, 2 * n) = signs_(r) & 1U;
        }
        return out;
    }

    // Word-level bitstream packer matching `SymplecticCliffordSimulator.pack_tableau` (`bitorder="little"`).
    std::string pack_canonical_bytes() const {
        const int rows = num_rows();
        const int n = num_qubits_;
        const int W = num_words_;
        const int full_words = n >> 6;
        const int tail_bits = n & 63;
        const uint64_t tail_mask = (tail_bits == 0) ? 0ULL : ((uint64_t{1} << tail_bits) - 1);

        const size_t total_bits = static_cast<size_t>(rows) * static_cast<size_t>(2 * n + 1);
        const size_t total_bytes = (total_bits + 7) / 8;
        const size_t n_u64 = (total_bytes + 7) / 8;
        auto words_out = std::make_unique<std::vector<uint64_t>>(n_u64 + 1, 0ULL);

        size_t bit_pos = 0;
        auto append_bits = [&](uint64_t val, int nbits) noexcept {
            if (nbits == 0) return;
            const size_t idx = bit_pos >> 6;
            const int off = static_cast<int>(bit_pos & 63);
            (*words_out)[idx] |= (val << off);
            if (off + nbits > 64) {
                (*words_out)[idx + 1] |= (val >> (64 - off));
            }
            bit_pos += static_cast<size_t>(nbits);
        };

        for (int r = 0; r < rows; ++r) {
            const uint64_t* xp = x_ptr(r);
            const uint64_t* zp = z_ptr(r);
            for (int w = 0; w < full_words; ++w) append_bits(xp[w], 64);
            if (tail_bits > 0) append_bits(xp[W - 1] & tail_mask, tail_bits);
            for (int w = 0; w < full_words; ++w) append_bits(zp[w], 64);
            if (tail_bits > 0) append_bits(zp[W - 1] & tail_mask, tail_bits);
            append_bits(static_cast<uint64_t>(signs_(r) & 1U), 1);
        }

        std::string out(total_bytes, '\0');
        std::memcpy(out.data(), words_out->data(), total_bytes);
        return out;
    }

    static std::shared_ptr<BitPackedTableauCpp> unpack_canonical_bytes(const std::string& raw, int num_qubits) {
        if (num_qubits < 1 || num_qubits > 4096) {
            throw std::invalid_argument("num_qubits out of range");
        }
        const size_t total_bits = static_cast<size_t>(num_qubits) * static_cast<size_t>(2 * num_qubits + 1);
        const size_t expected_bytes = (total_bits + 7) / 8;
        if (raw.size() != expected_bytes) {
            throw std::invalid_argument("Invalid packed tableau length");
        }
        const uint8_t* src = reinterpret_cast<const uint8_t*>(raw.data());
        for (size_t b = total_bits; b < expected_bytes * 8; ++b) {
            if ((src[b >> 3] >> (b & 7)) & 1U) {
                throw std::invalid_argument("Non-zero padding bits in packed tableau");
            }
        }
        auto tab = std::make_shared<BitPackedTableauCpp>(num_qubits, num_qubits);
        size_t bit_pos = 0;
        for (int r = 0; r < num_qubits; ++r) {
            uint64_t* xp = tab->x_ptr(r);
            uint64_t* zp = tab->z_ptr(r);
            for (int q = 0; q < num_qubits; ++q, ++bit_pos) {
                if ((src[bit_pos >> 3] >> (bit_pos & 7)) & 1U) xp[q >> 6] |= (uint64_t{1} << (q & 63));
            }
            for (int q = 0; q < num_qubits; ++q, ++bit_pos) {
                if ((src[bit_pos >> 3] >> (bit_pos & 7)) & 1U) zp[q >> 6] |= (uint64_t{1} << (q & 63));
            }
            tab->signs_(r) = static_cast<uint8_t>((src[bit_pos >> 3] >> (bit_pos & 7)) & 1U);
            ++bit_pos;
        }
        return tab;
    }

private:
    int num_qubits_;
    int num_words_;
    MatrixXu64Row xz_words_;
    ArrayXu8 signs_;
};

// Koenig-Smolin Clifford operator in bit-packed form, owned via kamepoolalloc-backed std::shared_ptr<CliffordCircuitCpp>.
struct CliffordCircuitCpp : public KamePooledObject {
    int num_qubits;
    int num_words;
    Eigen::Array<uint64_t, 1, Eigen::Dynamic> pauli_xz;  // length 2*W
    MatrixXu64Row transvections_xz;                      // L x 2*W (L <= 4*P)

    CliffordCircuitCpp(int P, Eigen::Index reserve_tvs = 0)
        : num_qubits(P),
          num_words(words_for_qubits(P)),
          pauli_xz(Eigen::Array<uint64_t, 1, Eigen::Dynamic>::Zero(1, 2 * words_for_qubits(P))),
          transvections_xz(MatrixXu64Row::Zero(reserve_tvs, 2 * words_for_qubits(P))) {}

    int num_transvections() const noexcept { return static_cast<int>(transvections_xz.rows()); }

    static std::shared_ptr<CliffordCircuitCpp> from_python_tuple(
        const Eigen::Ref<const ArrayXu8>& pauli_bits,
        const Eigen::Ref<const MatrixXu8Row>& transvections
    ) {
        if ((pauli_bits.size() & 1) != 0 || pauli_bits.size() < 2) {
            throw std::invalid_argument("pauli_bits must have even length >= 2");
        }
        const int P = static_cast<int>(pauli_bits.size() / 2);
        if (transvections.cols() != 2 * P) {
            throw std::invalid_argument("transvections must have 2*P columns");
        }
        auto circ = std::make_shared<CliffordCircuitCpp>(P, transvections.rows());
        const int W = circ->num_words;
        for (int q = 0; q < P; ++q) {
            if (pauli_bits(q)) circ->pauli_xz(0, q >> 6) |= (uint64_t{1} << (q & 63));
            if (pauli_bits(P + q)) circ->pauli_xz(0, W + (q >> 6)) |= (uint64_t{1} << (q & 63));
        }
        for (Eigen::Index t = 0; t < transvections.rows(); ++t) {
            uint64_t* xp = circ->transvections_xz.row(t).data();
            uint64_t* zp = xp + W;
            for (int q = 0; q < P; ++q) {
                if (transvections(t, q)) xp[q >> 6] |= (uint64_t{1} << (q & 63));
                if (transvections(t, P + q)) zp[q >> 6] |= (uint64_t{1} << (q & 63));
            }
        }
        return circ;
    }

    std::pair<ArrayXu8, MatrixXu8Row> to_python_tuple() const {
        const int P = num_qubits;
        const int W = num_words;
        ArrayXu8 pb = ArrayXu8::Zero(2 * P);
        for (int q = 0; q < P; ++q) {
            pb(q) = static_cast<uint8_t>((pauli_xz(0, q >> 6) >> (q & 63)) & 1ULL);
            pb(P + q) = static_cast<uint8_t>((pauli_xz(0, W + (q >> 6)) >> (q & 63)) & 1ULL);
        }
        const int L = num_transvections();
        MatrixXu8Row tvs = MatrixXu8Row::Zero(L, 2 * P);
        for (int t = 0; t < L; ++t) {
            const uint64_t* xp = transvections_xz.row(t).data();
            const uint64_t* zp = xp + W;
            for (int q = 0; q < P; ++q) {
                tvs(t, q) = static_cast<uint8_t>((xp[q >> 6] >> (q & 63)) & 1ULL);
                tvs(t, P + q) = static_cast<uint8_t>((zp[q >> 6] >> (q & 63)) & 1ULL);
            }
        }
        return {std::move(pb), std::move(tvs)};
    }
};

// In-place RREF over arbitrary column order (`col < n` means X_col, `col >= n` means Z_{col - n}).
inline void rref_in_place_columns(BitPackedTableauCpp& tab, const std::vector<int>& col_order) {
    const int rows = tab.num_rows();
    const int n = tab.num_qubits();
    const int W = tab.num_words();
    std::array<uint64_t, 2 * kMaxStackWords> piv_buf{};
    uint64_t* const base_ptr = tab.xz_words().data();
    uint8_t* const signs_ptr = tab.signs().data();
    const int stride = 2 * W;

    int r_piv = 0;
    for (int col : col_order) {
        if (r_piv >= rows) break;
        const bool is_z = (col >= n);
        const int q = is_z ? (col - n) : col;
        const int w_idx = (is_z ? W : 0) + (q >> 6);
        const uint64_t bit_mask = uint64_t{1} << (q & 63);

        int sw = -1;
        for (int r = r_piv; r < rows; ++r) {
            if (base_ptr[r * stride + w_idx] & bit_mask) {
                sw = r;
                break;
            }
        }
        if (sw < 0) continue;

        if (sw != r_piv) {
            for (int w = 0; w < stride; ++w) {
                std::swap(base_ptr[r_piv * stride + w], base_ptr[sw * stride + w]);
            }
            std::swap(signs_ptr[r_piv], signs_ptr[sw]);
        }

        std::copy_n(base_ptr + r_piv * stride, stride, piv_buf.data());
        const uint64_t* px = piv_buf.data();
        const uint64_t* pz = px + W;
        const uint8_t sp = signs_ptr[r_piv];

        for (int r = 0; r < rows; ++r) {
            if (r == r_piv) continue;
            uint64_t* row_p = base_ptr + r * stride;
            if ((row_p[w_idx] & bit_mask) == 0) continue;
            int gs = pauli_g_sum_words(row_p, row_p + W, px, pz, W);
            signs_ptr[r] ^= sp ^ static_cast<uint8_t>(((gs & 3) == 2) ? 1U : 0U);
            xor_words_in_place(row_p, piv_buf.data(), stride);
        }
        ++r_piv;
    }
}

inline std::shared_ptr<BitPackedTableauCpp> canonicalize_stabilizer_rref_packed(
    const BitPackedTableauCpp& input
) {
    auto work = input.clone();
    const int n = work->num_qubits();
    const int W = work->num_words();
    std::vector<int> cols(static_cast<size_t>(2 * n));
    for (int c = 0; c < 2 * n; ++c) cols[static_cast<size_t>(c)] = c;
    rref_in_place_columns(*work, cols);

    std::vector<int> keep;
    keep.reserve(static_cast<size_t>(work->num_rows()));
    for (int r = 0; r < work->num_rows(); ++r) {
        uint64_t any_bits = 0;
        for (int w = 0; w < 2 * W; ++w) any_bits |= work->xz_words()(r, w);
        if (any_bits == 0) {
            if (work->signs()(r) != 0) {
                throw std::invalid_argument("Contradictory stabilizer (-I in span)");
            }
        } else {
            keep.push_back(r);
        }
    }

    if (static_cast<int>(keep.size()) == work->num_rows()) {
        return work;
    }
    auto out = std::make_shared<BitPackedTableauCpp>(n, static_cast<int>(keep.size()));
    for (size_t i = 0; i < keep.size(); ++i) {
        out->xz_words().row(static_cast<Eigen::Index>(i)) = work->xz_words().row(keep[i]);
        out->signs()(static_cast<Eigen::Index>(i)) = work->signs()(keep[i]);
    }
    return out;
}

class SymplecticCliffordKernelCpp {
public:
    SymplecticCliffordKernelCpp(int num_data = 16, int num_syndrome = 128)
        : num_data_(num_data), num_syndrome_(num_syndrome), P_(num_data + num_syndrome) {
        if (num_data_ < 1 || num_syndrome_ < 0 || P_ < 1 || P_ > 4096) {
            throw std::invalid_argument("Require num_data >= 1, num_syndrome >= 0, and P <= 4096");
        }
        default_col_order_ = std::make_unique<std::vector<int>>();
        default_col_order_->reserve(static_cast<size_t>(2 * P_));
        for (int q = 0; q < num_data_; ++q) default_col_order_->push_back(q);
        for (int q = 0; q < num_data_; ++q) default_col_order_->push_back(P_ + q);
        for (int q = num_data_; q < P_; ++q) default_col_order_->push_back(q);
        for (int q = num_data_; q < P_; ++q) default_col_order_->push_back(P_ + q);
    }

    int num_data() const noexcept { return num_data_; }
    int num_syndrome() const noexcept { return num_syndrome_; }
    int total_qubits() const noexcept { return P_; }

    // O(n^2 / 64) check whether `tab` is ALREADY in unique canonical RREF, skipping redundant O(n^3 / 64) pass!
    static bool is_already_canonical_rref(const BitPackedTableauCpp& tab) noexcept {
        const int rows = tab.num_rows();
        const int n = tab.num_qubits();
        const int W = tab.num_words();
        if (rows != n) return false;

        int prev_piv_col = -1;
        for (int r = 0; r < rows; ++r) {
            const uint64_t* xp = tab.x_ptr(r);
            const uint64_t* zp = tab.z_ptr(r);
            int piv_col = -1;
            for (int w = 0; w < W; ++w) {
                if (xp[w] != 0) {
                    piv_col = (w << 6) + std::countr_zero(xp[w]);
                    break;
                }
            }
            if (piv_col < 0) {
                for (int w = 0; w < W; ++w) {
                    if (zp[w] != 0) {
                        piv_col = n + (w << 6) + std::countr_zero(zp[w]);
                        break;
                    }
                }
            }
            if (piv_col <= prev_piv_col || piv_col >= 2 * n) return false;
            prev_piv_col = piv_col;

            const bool is_z = (piv_col >= n);
            const int q = is_z ? (piv_col - n) : piv_col;
            const int w_idx = (is_z ? W : 0) + (q >> 6);
            const uint64_t mask = uint64_t{1} << (q & 63);
            const uint64_t* base = tab.xz_words().data();
            const int stride = 2 * W;
            for (int r2 = 0; r2 < rows; ++r2) {
                if (r2 != r && (base[r2 * stride + w_idx] & mask) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    static std::shared_ptr<BitPackedTableauCpp> validate_stabilizer_tableau(
        const BitPackedTableauCpp& tab, int expected_n
    ) {
        if (tab.num_qubits() != expected_n || tab.num_rows() != expected_n) {
            throw std::invalid_argument("Tableau dimensions do not match expected qubit count");
        }
        const int W = tab.num_words();
        for (int i = 0; i < expected_n; ++i) {
            const uint64_t* xi = tab.x_ptr(i);
            const uint64_t* zi = tab.z_ptr(i);
            for (int j = i + 1; j < expected_n; ++j) {
                if (symp_inner_product_words(xi, zi, tab.x_ptr(j), tab.z_ptr(j), W) != 0) {
                    throw std::invalid_argument("Generators do not pairwise commute");
                }
            }
        }
        if (is_already_canonical_rref(tab)) {
            return tab.clone();
        }
        auto canon = canonicalize_stabilizer_rref_packed(tab);
        if (canon->num_rows() != expected_n) {
            throw std::invalid_argument("Stabilizer generators are not full rank");
        }
        return canon;
    }

    static std::shared_ptr<BitPackedTableauCpp> bell_pairs_packed(int num_qubits) {
        if (num_qubits < 2 || (num_qubits & 1) != 0) {
            throw std::invalid_argument("num_qubits must be even >= 2");
        }
        auto tab = std::make_shared<BitPackedTableauCpp>(num_qubits, num_qubits);
        for (int k = 0; k < num_qubits / 2; ++k) {
            int a = 2 * k, b = 2 * k + 1;
            tab->set_x(2 * k, a, 1);
            tab->set_x(2 * k, b, 1);
            tab->set_z(2 * k + 1, a, 1);
            tab->set_z(2 * k + 1, b, 1);
        }
        return canonicalize_stabilizer_rref_packed(*tab);
    }

    // O(P^3 / 64) bit-packed reverse-column RREF affine-flag Born pinning:
    // Computes x*(|psi>) = argmin_{x in A_psi} (x[perm] ^ c_mask)_lex.
    static ArrayXu8 affine_flag_born_pin(
        const BitPackedTableauCpp& tab,
        const Eigen::Ref<const Eigen::Array<int64_t, Eigen::Dynamic, 1>>& perm,
        const Eigen::Ref<const ArrayXu8>& c_mask
    ) {
        const int n = tab.num_qubits();
        if (perm.size() != n || c_mask.size() != n) {
            throw std::invalid_argument("perm and c_mask must have length num_qubits");
        }
        auto seen = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            int64_t p = perm(i);
            if (p < 0 || p >= n || (*seen)[static_cast<size_t>(p)]) {
                throw std::invalid_argument("perm must be a valid permutation of [0, n)");
            }
            (*seen)[static_cast<size_t>(p)] = 1;
            if (c_mask(i) > 1) {
                throw std::invalid_argument("c_mask entries must be binary {0, 1}");
            }
        }

        auto canon = validate_stabilizer_tableau(tab, n);
        const int W = canon->num_words();
        std::vector<int> z_rows;
        z_rows.reserve(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) {
            const uint64_t* xp = canon->x_ptr(r);
            uint64_t any_x = 0;
            for (int w = 0; w < W; ++w) any_x |= xp[w];
            if (any_x == 0) z_rows.push_back(r);
        }

        const int m = static_cast<int>(z_rows.size());
        if (m == 0) {
            ArrayXu8 out(n);
            for (int i = 0; i < n; ++i) out(perm(i)) = c_mask(i);
            return out;
        }

        auto z_perm_words = std::make_unique<MatrixXu64Row>(MatrixXu64Row::Zero(m, W));
        auto rhs = std::make_unique<ArrayXu8>(ArrayXu8::Zero(m));
        std::array<uint64_t, kMaxStackWords> c_words{};
        for (int i = 0; i < n; ++i) {
            if (c_mask(i)) c_words[static_cast<size_t>(i >> 6)] |= (uint64_t{1} << (i & 63));
        }

        for (int idx = 0; idx < m; ++idx) {
            const int r = z_rows[static_cast<size_t>(idx)];
            uint64_t* row_dst = z_perm_words->row(idx).data();
            for (int i = 0; i < n; ++i) {
                if (canon->get_z(r, static_cast<int>(perm(i)))) {
                    row_dst[i >> 6] |= (uint64_t{1} << (i & 63));
                }
            }
            uint64_t dot_acc = 0;
            for (int w = 0; w < W; ++w) dot_acc ^= (row_dst[w] & c_words[static_cast<size_t>(w)]);
            (*rhs)(idx) = canon->signs()(r) ^ static_cast<uint8_t>(std::popcount(dot_acc) & 1U);
        }

        std::vector<std::pair<int, int>> piv_cols;
        piv_cols.reserve(static_cast<size_t>(m));
        std::array<uint64_t, kMaxStackWords> piv_buf{};
        int rk = 0;
        for (int col = n - 1; col >= 0 && rk < m; --col) {
            const int cw = col >> 6;
            const uint64_t cmask_bit = uint64_t{1} << (col & 63);
            int sw = -1;
            for (int r = rk; r < m; ++r) {
                if ((*z_perm_words)(r, cw) & cmask_bit) {
                    sw = r;
                    break;
                }
            }
            if (sw < 0) continue;
            if (sw != rk) {
                z_perm_words->row(rk).swap(z_perm_words->row(sw));
                std::swap((*rhs)(rk), (*rhs)(sw));
            }
            std::copy_n(z_perm_words->row(rk).data(), W, piv_buf.data());
            const uint8_t prhs = (*rhs)(rk);
            for (int r = 0; r < m; ++r) {
                if (r != rk && ((*z_perm_words)(r, cw) & cmask_bit)) {
                    xor_words_in_place(z_perm_words->row(r).data(), piv_buf.data(), W);
                    (*rhs)(r) ^= prhs;
                }
            }
            piv_cols.emplace_back(rk, col);
            ++rk;
        }

        ArrayXu8 y = ArrayXu8::Zero(n);
        for (auto [r_idx, col_idx] : piv_cols) {
            y(col_idx) = (*rhs)(r_idx);
        }
        ArrayXu8 out(n);
        for (int i = 0; i < n; ++i) {
            out(perm(i)) = y(i) ^ c_mask(i);
        }
        return out;
    }

    // Zero-inner-heap-allocation O(P^2 / 64) word-level Koenig-Smolin sampler!
    std::shared_ptr<CliffordCircuitCpp> sample_clifford_circuit_seeded(uint64_t seed) const {
        std::mt19937_64 gen(seed);
        const int P = P_;
        const int W = words_for_qubits(P);
        const uint64_t tail_mask = tail_mask_for_qubits(P);

        auto circ = kame_make_shared<CliffordCircuitCpp>(P, 4 * P);
        for (int w = 0; w < W; ++w) {
            circ->pauli_xz(0, w) = gen();
            circ->pauli_xz(0, W + w) = gen();
        }
        circ->pauli_xz(0, W - 1) &= tail_mask;
        circ->pauli_xz(0, 2 * W - 1) &= tail_mask;

        using VecWords = std::array<uint64_t, 2 * kMaxStackWords>;
        auto mask_range = [&](VecWords& v, int k) noexcept {
            int start_w = k >> 6;
            int start_b = k & 63;
            for (int w = 0; w < start_w; ++w) {
                v[static_cast<size_t>(w)] = 0;
                v[static_cast<size_t>(W + w)] = 0;
            }
            if (start_b > 0) {
                uint64_t lo_mask = ~((uint64_t{1} << start_b) - 1);
                v[static_cast<size_t>(start_w)] &= lo_mask;
                v[static_cast<size_t>(W + start_w)] &= lo_mask;
            }
            v[static_cast<size_t>(W - 1)] &= tail_mask;
            v[static_cast<size_t>(2 * W - 1)] &= tail_mask;
        };

        auto is_eq = [&](const VecWords& a, const VecWords& b) noexcept -> bool {
            for (int w = 0; w < 2 * W; ++w) {
                if (a[static_cast<size_t>(w)] != b[static_cast<size_t>(w)]) return false;
            }
            return true;
        };

        auto symp_ip = [&](const VecWords& a, const VecWords& b) noexcept -> int {
            return symp_inner_product_words(a.data(), a.data() + W, b.data(), b.data() + W, W);
        };

        auto xor_vec = [&](const VecWords& a, const VecWords& b) noexcept -> VecWords {
            VecWords res{};
            for (int w = 0; w < 2 * W; ++w) {
                res[static_cast<size_t>(w)] = a[static_cast<size_t>(w)] ^ b[static_cast<size_t>(w)];
            }
            return res;
        };

        int tv_count = 0;
        uint64_t* tv_base = circ->transvections_xz.data();

        for (int k = P - 1; k >= 0; --k) {
            VecWords x_vec{};
            while (true) {
                for (int w = (k >> 6); w < W; ++w) {
                    x_vec[static_cast<size_t>(w)] = gen();
                    x_vec[static_cast<size_t>(W + w)] = gen();
                }
                mask_range(x_vec, k);
                uint64_t any_nz = 0;
                for (int w = (k >> 6); w < W; ++w) {
                    any_nz |= x_vec[static_cast<size_t>(w)] | x_vec[static_cast<size_t>(W + w)];
                }
                if (any_nz != 0) break;
            }

            // Sample z_vec uniformly on [k..P-1] subject to <x_vec, z_vec> == 1:
            // Sample unconstrained random z_vec; if <x_vec, z_vec> == 0, flip the single conjugate bit of the first nonzero bit of x_vec!
            // Since x_vec != 0, flipping that single conjugate bit is a fixed-point-free involution between {<x,z>==0} and {<x,z>==1}, preserving exact TV == 0 uniformity!
            VecWords z_vec{};
            for (int w = (k >> 6); w < W; ++w) {
                z_vec[static_cast<size_t>(w)] = gen();
                z_vec[static_cast<size_t>(W + w)] = gen();
            }
            mask_range(z_vec, k);
            if (symp_ip(x_vec, z_vec) == 0) {
                bool flipped = false;
                for (int w = (k >> 6); w < W; ++w) {
                    if (x_vec[static_cast<size_t>(W + w)] != 0) {
                        int b = std::countr_zero(x_vec[static_cast<size_t>(W + w)]);
                        z_vec[static_cast<size_t>(w)] ^= (uint64_t{1} << b);
                        flipped = true;
                        break;
                    }
                }
                if (!flipped) {
                    for (int w = (k >> 6); w < W; ++w) {
                        if (x_vec[static_cast<size_t>(w)] != 0) {
                            int b = std::countr_zero(x_vec[static_cast<size_t>(w)]);
                            z_vec[static_cast<size_t>(W + w)] ^= (uint64_t{1} << b);
                            break;
                        }
                    }
                }
            }

            VecWords e0{}, f0{};
            e0[static_cast<size_t>(k >> 6)] = (uint64_t{1} << (k & 63));
            f0[static_cast<size_t>(W + (k >> 6))] = (uint64_t{1} << (k & 63));

            std::array<VecWords, 4> local_tvs{};
            int n_local = 0;

            if (symp_ip(e0, x_vec) == 1) {
                local_tvs[n_local++] = xor_vec(e0, x_vec);
            } else if (!is_eq(x_vec, e0)) {
                VecWords w_vec = f0;
                if (symp_ip(f0, x_vec) == 0) {
                    for (int q = k + 1; q < P; ++q) {
                        int qw = q >> 6, qb = q & 63;
                        if ((x_vec[static_cast<size_t>(W + qw)] >> qb) & 1ULL) {
                            w_vec[static_cast<size_t>(qw)] |= (uint64_t{1} << qb);
                            break;
                        }
                        if ((x_vec[static_cast<size_t>(qw)] >> qb) & 1ULL) {
                            w_vec[static_cast<size_t>(W + qw)] |= (uint64_t{1} << qb);
                            break;
                        }
                    }
                }
                local_tvs[n_local++] = xor_vec(e0, w_vec);
                local_tvs[n_local++] = xor_vec(w_vec, x_vec);
            }

            VecWords f_cur = f0;
            for (int i = 0; i < n_local; ++i) {
                if (symp_ip(f_cur, local_tvs[static_cast<size_t>(i)]) == 1) {
                    f_cur = xor_vec(f_cur, local_tvs[static_cast<size_t>(i)]);
                }
            }
            if (!is_eq(f_cur, z_vec)) {
                if (symp_ip(f_cur, z_vec) == 1) {
                    local_tvs[n_local++] = xor_vec(f_cur, z_vec);
                } else {
                    local_tvs[n_local++] = xor_vec(x_vec, xor_vec(f_cur, z_vec));
                    local_tvs[n_local++] = x_vec;
                }
            }

            for (int i = 0; i < n_local; ++i) {
                std::copy_n(local_tvs[static_cast<size_t>(i)].data(), 2 * W, tv_base + tv_count * (2 * W));
                ++tv_count;
            }
        }

        circ->transvections_xz.conservativeResize(tv_count, 2 * W);
        return circ;
    }

    // Direct O(k * P^2 / 64) Pauli conjugation in-place helper.
    static void conjugate_paulis_in_place(
        BitPackedTableauCpp& tab,
        const CliffordCircuitCpp& circuit,
        bool inverse
    ) noexcept {
        const int rows = tab.num_rows();
        const int W = tab.num_words();
        const int stride = 2 * W;
        uint64_t* const tab_base = tab.xz_words().data();
        uint8_t* const signs_ptr = tab.signs().data();
        const uint64_t* const px = circuit.pauli_xz.data();
        const uint64_t* const pz = px + W;
        const int L = circuit.num_transvections();
        const uint64_t* const tv_base = circuit.transvections_xz.data();

        if (!inverse) {
            for (int r = 0; r < rows; ++r) {
                const uint64_t* rp = tab_base + r * stride;
                signs_ptr[r] ^= static_cast<uint8_t>(symp_inner_product_words(rp, rp + W, px, pz, W));
            }
            for (int t = 0; t < L; ++t) {
                const uint64_t* hp = tv_base + t * stride;
                const uint64_t* hz = hp + W;
                for (int r = 0; r < rows; ++r) {
                    uint64_t* rp = tab_base + r * stride;
                    if (symp_inner_product_words(rp, rp + W, hp, hz, W)) {
                        int gs = pauli_g_sum_words(rp, rp + W, hp, hz, W);
                        signs_ptr[r] ^= static_cast<uint8_t>((((gs - 1) & 3) == 2) ? 1U : 0U);
                        xor_words_in_place(rp, hp, stride);
                    }
                }
            }
        } else {
            for (int t = L - 1; t >= 0; --t) {
                const uint64_t* hp = tv_base + t * stride;
                const uint64_t* hz = hp + W;
                for (int r = 0; r < rows; ++r) {
                    uint64_t* rp = tab_base + r * stride;
                    if (symp_inner_product_words(rp, rp + W, hp, hz, W)) {
                        int gs = pauli_g_sum_words(rp, rp + W, hp, hz, W);
                        signs_ptr[r] ^= static_cast<uint8_t>((((gs + 1) & 3) == 2) ? 1U : 0U);
                        xor_words_in_place(rp, hp, stride);
                    }
                }
            }
            for (int r = 0; r < rows; ++r) {
                const uint64_t* rp = tab_base + r * stride;
                signs_ptr[r] ^= static_cast<uint8_t>(symp_inner_product_words(rp, rp + W, px, pz, W));
            }
        }
    }

    std::shared_ptr<BitPackedTableauCpp> conjugate_paulis(
        const BitPackedTableauCpp& paulis,
        const CliffordCircuitCpp& circuit,
        bool inverse = false
    ) const {
        if (paulis.num_qubits() != circuit.num_qubits) {
            throw std::invalid_argument("Qubit count mismatch between paulis and circuit");
        }
        auto out = paulis.clone();
        conjugate_paulis_in_place(*out, circuit, inverse);
        return out;
    }

    Eigen::Array<int8_t, Eigen::Dynamic, 1> classical_shadow_signs(
        const BitPackedTableauCpp& observables,
        const CliffordCircuitCpp& circuit,
        const Eigen::Ref<const ArrayXu8>& outcome_bits
    ) const {
        if (outcome_bits.size() != circuit.num_qubits) {
            throw std::invalid_argument("outcome_bits length must equal circuit.num_qubits");
        }
        const int P = circuit.num_qubits;
        const int W = circuit.num_words;
        std::array<uint64_t, kMaxStackWords> b_words{};
        for (int q = 0; q < P; ++q) {
            if (outcome_bits(q) > 1) {
                throw std::invalid_argument("outcome_bits entries must be {0, 1}");
            }
            if (outcome_bits(q)) b_words[static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
        }

        auto conj_obs = conjugate_paulis(observables, circuit, false);
        const int k = conj_obs->num_rows();
        Eigen::Array<int8_t, Eigen::Dynamic, 1> out(k);
        for (int r = 0; r < k; ++r) {
            const uint64_t* xp = conj_obs->x_ptr(r);
            uint64_t any_x = 0;
            for (int w = 0; w < W; ++w) any_x |= xp[w];
            if (any_x != 0) {
                out(r) = 0;
            } else {
                const uint64_t* zp = conj_obs->z_ptr(r);
                uint64_t bz = 0;
                for (int w = 0; w < W; ++w) bz ^= (zp[w] & b_words[static_cast<size_t>(w)]);
                int parity = (static_cast<int>(conj_obs->signs()(r)) ^ (std::popcount(bz) & 1)) & 1;
                out(r) = parity ? int8_t{-1} : int8_t{1};
            }
        }
        return out;
    }

    // Multi-core + NEON batch Global Clifford Classical Shadow accumulator:
    // Given M snapshots `(seeds[m], outcomes_matrix(m, :))` and k observables, returns the exact integer sum
    // `sum_{m=0}^{M-1} <b_m | C_m O_j C_m^dagger | b_m>` for each observable j in [0, k).
    Eigen::Array<int64_t, Eigen::Dynamic, 1> classical_shadow_batch_seeded(
        const BitPackedTableauCpp& observables,
        const Eigen::Ref<const Eigen::Array<uint64_t, Eigen::Dynamic, 1>>& seeds,
        const Eigen::Ref<const MatrixXu8Row>& outcomes_matrix
    ) const {
        const Eigen::Index M = seeds.size();
        const int P = P_;
        if (observables.num_qubits() != P) {
            throw std::invalid_argument("observables.num_qubits must equal P");
        }
        if (outcomes_matrix.rows() != M || outcomes_matrix.cols() != P) {
            throw std::invalid_argument("outcomes_matrix must have shape (len(seeds), P)");
        }
        for (Eigen::Index m = 0; m < M; ++m) {
            for (int q = 0; q < P; ++q) {
                if (outcomes_matrix(m, q) > 1) {
                    throw std::invalid_argument("outcomes_matrix entries must be binary {0, 1}");
                }
            }
        }

        const int k = observables.num_rows();
        if (M == 0) {
            return Eigen::Array<int64_t, Eigen::Dynamic, 1>::Zero(k);
        }

        const size_t n_chunks = static_cast<size_t>((M < 64) ? 1 : std::min<Eigen::Index>(M, 32));
        auto partial_sums = std::make_unique<Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(
                static_cast<Eigen::Index>(n_chunks), k
            )
        );

        auto worker = [&](size_t chunk_id) {
            const Eigen::Index start = (static_cast<Eigen::Index>(chunk_id) * M) / static_cast<Eigen::Index>(n_chunks);
            const Eigen::Index stop =
                (static_cast<Eigen::Index>(chunk_id + 1) * M) / static_cast<Eigen::Index>(n_chunks);
            int64_t* acc = partial_sums->row(static_cast<Eigen::Index>(chunk_id)).data();
            const int W = words_for_qubits(P);

            auto conj_obs = observables.clone();
            for (Eigen::Index m = start; m < stop; ++m) {
                auto circ = sample_clifford_circuit_seeded(seeds(m));
                conj_obs->xz_words() = observables.xz_words();
                conj_obs->signs() = observables.signs();
                conjugate_paulis_in_place(*conj_obs, *circ, false);
                std::array<uint64_t, kMaxStackWords> b_words{};
                for (int q = 0; q < P; ++q) {
                    if (outcomes_matrix(m, q)) b_words[static_cast<size_t>(q >> 6)] |= (uint64_t{1} << (q & 63));
                }
                for (int r = 0; r < k; ++r) {
                    const uint64_t* xp = conj_obs->x_ptr(r);
                    uint64_t any_x = 0;
                    for (int w = 0; w < W; ++w) any_x |= xp[w];
                    if (any_x == 0) {
                        const uint64_t* zp = conj_obs->z_ptr(r);
                        uint64_t bz = 0;
                        for (int w = 0; w < W; ++w) bz ^= (zp[w] & b_words[static_cast<size_t>(w)]);
                        int parity = (static_cast<int>(conj_obs->signs()(r)) ^ (std::popcount(bz) & 1)) & 1;
                        acc[r] += parity ? -1LL : 1LL;
                    }
                }
            }
        };

        if (n_chunks == 1) {
            worker(0);
        } else {
#if defined(__APPLE__) && !defined(EQUIPOISE_PORTABLE_CPP)
            if (!equipoise::is_forked_child_process() && equipoise::effective_worker_threads() > 1U) {
                dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
                    worker(cid);
                });
            } else {
                parallel_for_std_threads(n_chunks, [&](size_t cid) {
                    worker(cid);
                });
            }
#else
            parallel_for_std_threads(n_chunks, [&](size_t cid) {
                worker(cid);
            });
#endif
        }

        return partial_sums->colwise().sum().transpose().array();
    }

    std::shared_ptr<BitPackedTableauCpp> encode_with_ancillas(
        const BitPackedTableauCpp& data_tableau,
        const CliffordCircuitCpp& circuit
    ) const {
        if (circuit.num_qubits != P_) {
            throw std::invalid_argument("circuit.num_qubits does not match simulator P");
        }
        auto canon_data = validate_stabilizer_tableau(data_tableau, num_data_);
        auto full = std::make_shared<BitPackedTableauCpp>(P_, P_);
        const int data_W = canon_data->num_words();
        for (int r = 0; r < num_data_; ++r) {
            std::copy_n(canon_data->x_ptr(r), data_W, full->x_ptr(r));
            std::copy_n(canon_data->z_ptr(r), data_W, full->z_ptr(r));
            full->signs()(r) = canon_data->signs()(r);
        }
        for (int t = 0; t < num_syndrome_; ++t) {
            full->set_z(num_data_ + t, num_data_ + t, 1);
        }

        conjugate_paulis_in_place(*full, circuit, false);
        return canonicalize_stabilizer_rref_packed(*full);
    }

    std::tuple<bool, double, int, std::string, std::shared_ptr<BitPackedTableauCpp>> project_ancilla_core(
        const BitPackedTableauCpp& encoded_tableau,
        const CliffordCircuitCpp& circuit
    ) const {
        if (circuit.num_qubits != P_) {
            throw std::invalid_argument("circuit.num_qubits does not match simulator P");
        }
        auto canon_enc = validate_stabilizer_tableau(encoded_tableau, P_);
        std::string canon_bytes = canon_enc->pack_canonical_bytes();

        conjugate_paulis_in_place(*canon_enc, circuit, true);
        auto& inv_tab = *canon_enc;
        const int W = inv_tab.num_words();
        const int stride = 2 * W;
        uint64_t* const base_ptr = inv_tab.xz_words().data();
        uint8_t* const signs_ptr = inv_tab.signs().data();
        std::array<uint64_t, 2 * kMaxStackWords> piv_buf{};

        int rand_ancillas = 0;
        for (int q = num_data_; q < P_; ++q) {
            const int xw = q >> 6;
            const uint64_t qmask = uint64_t{1} << (q & 63);
            int piv = -1;
            for (int r = 0; r < P_; ++r) {
                if (base_ptr[r * stride + xw] & qmask) {
                    piv = r;
                    break;
                }
            }
            if (piv >= 0) {
                ++rand_ancillas;
                std::copy_n(base_ptr + piv * stride, stride, piv_buf.data());
                const uint64_t* px = piv_buf.data();
                const uint64_t* pz = px + W;
                const uint8_t sp = signs_ptr[piv];

                for (int r = piv + 1; r < P_; ++r) {
                    uint64_t* rp = base_ptr + r * stride;
                    if ((rp[xw] & qmask) == 0) continue;
                    int gs = pauli_g_sum_words(rp, rp + W, px, pz, W);
                    signs_ptr[r] ^= sp ^ static_cast<uint8_t>(((gs & 3) == 2) ? 1U : 0U);
                    xor_words_in_place(rp, piv_buf.data(), stride);
                }
                std::fill_n(base_ptr + piv * stride, stride, 0ULL);
                inv_tab.set_z(piv, q, 1);
                signs_ptr[piv] = 0;
            }
        }

        rref_in_place_columns(inv_tab, *default_col_order_);

        for (int r = num_data_; r < P_; ++r) {
            if (signs_ptr[r] != 0) {
                auto empty_data = std::make_shared<BitPackedTableauCpp>(num_data_, num_data_);
                return {false, 0.0, -1, std::move(canon_bytes), std::move(empty_data)};
            }
        }

        auto rec_data = std::make_shared<BitPackedTableauCpp>(num_data_, num_data_);
        const int data_W = rec_data->num_words();
        const uint64_t data_tail = tail_mask_for_qubits(num_data_);
        for (int r = 0; r < num_data_; ++r) {
            std::copy_n(inv_tab.x_ptr(r), data_W, rec_data->x_ptr(r));
            std::copy_n(inv_tab.z_ptr(r), data_W, rec_data->z_ptr(r));
            rec_data->x_ptr(r)[data_W - 1] &= data_tail;
            rec_data->z_ptr(r)[data_W - 1] &= data_tail;
            rec_data->signs()(r) = signs_ptr[r];
        }
        double prob = std::ldexp(1.0, -rand_ancillas);
        return {true, prob, rand_ancillas, std::move(canon_bytes), std::move(rec_data)};
    }

private:
    int num_data_;
    int num_syndrome_;
    int P_;
    std::unique_ptr<std::vector<int>> default_col_order_;
};

}  // namespace equipoise
