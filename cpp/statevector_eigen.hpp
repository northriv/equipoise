// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
#pragma once

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace equipoise {

using VectorXcd = Eigen::VectorXcd;
using Matrix2cd = Eigen::Matrix2cd;
using Matrix4cd = Eigen::Matrix4cd;

// Qubit convention matches NumPy reshape((2,)*P) big-endian axis ordering:
// qubit `site` in [0, P-1] corresponds to bit `(P - 1 - site)` of flat index `idx`.
inline void apply_1q_butterfly(VectorXcd& psi, int p_tot, int site, const Matrix2cd& g) noexcept {
    const Eigen::Index dim = Eigen::Index{1} << p_tot;
    const Eigen::Index stride = Eigen::Index{1} << (p_tot - 1 - site);
    const Eigen::Index step = stride << 1;
    const auto g00 = g(0, 0), g01 = g(0, 1), g10 = g(1, 0), g11 = g(1, 1);
    std::complex<double>* data = psi.data();

    for (Eigen::Index base = 0; base < dim; base += step) {
        for (Eigen::Index k = 0; k < stride; ++k) {
            const Eigen::Index i0 = base + k;
            const Eigen::Index i1 = i0 + stride;
            const auto a0 = data[i0];
            const auto a1 = data[i1];
            data[i0] = g00 * a0 + g01 * a1;
            data[i1] = g10 * a0 + g11 * a1;
        }
    }
}

inline Matrix4cd kron_2x2(const Matrix2cd& a, const Matrix2cd& b) noexcept {
    Matrix4cd out;
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 2; ++k) {
            out.block<2, 2>(2 * i, 2 * k) = a(i, k) * b;
        }
    }
    return out;
}

inline void apply_2q_butterfly(VectorXcd& psi, int p_tot, int s1, int s2, const Matrix4cd& g) noexcept {
#if defined(__clang__)
#pragma clang fp contract(fast)
#endif
    const Eigen::Index dim = Eigen::Index{1} << p_tot;
    const int b1 = p_tot - 1 - s1;
    const int b2 = p_tot - 1 - s2;
    const int lo_b = (b1 < b2) ? b1 : b2;
    const int hi_b = (b1 < b2) ? b2 : b1;
    const Eigen::Index lo_stride = Eigen::Index{1} << lo_b;
    const Eigen::Index mid_step = lo_stride << 1;
    const Eigen::Index hi_stride = Eigen::Index{1} << hi_b;
    const Eigen::Index hi_step = hi_stride << 1;
    const Eigen::Index m1 = Eigen::Index{1} << b1;
    const Eigen::Index m2 = Eigen::Index{1} << b2;
    std::complex<double>* __restrict data = psi.data();

    const auto g00 = g(0, 0), g01 = g(0, 1), g02 = g(0, 2), g03 = g(0, 3);
    const auto g10 = g(1, 0), g11 = g(1, 1), g12 = g(1, 2), g13 = g(1, 3);
    const auto g20 = g(2, 0), g21 = g(2, 1), g22 = g(2, 2), g23 = g(2, 3);
    const auto g30 = g(3, 0), g31 = g(3, 1), g32 = g(3, 2), g33 = g(3, 3);

    for (Eigen::Index hi_base = 0; hi_base < dim; hi_base += hi_step) {
        for (Eigen::Index mid_base = hi_base; mid_base < hi_base + hi_stride; mid_base += mid_step) {
            for (Eigen::Index k = 0; k < lo_stride; ++k) {
                const Eigen::Index i00 = mid_base + k;
                const Eigen::Index i01 = i00 | m2;
                const Eigen::Index i10 = i00 | m1;
                const Eigen::Index i11 = i00 | m1 | m2;
                const auto v0 = data[i00], v1 = data[i01], v2 = data[i10], v3 = data[i11];
                data[i00] = g00 * v0 + g01 * v1 + g02 * v2 + g03 * v3;
                data[i01] = g10 * v0 + g11 * v1 + g12 * v2 + g13 * v3;
                data[i10] = g20 * v0 + g21 * v1 + g22 * v2 + g23 * v3;
                data[i11] = g30 * v0 + g31 * v1 + g32 * v2 + g33 * v3;
            }
        }
    }
}

inline void permute_qubits_in_place(VectorXcd& psi, int p_tot, const std::vector<int>& perm) {
    const Eigen::Index dim = Eigen::Index{1} << p_tot;
    auto dst = std::make_unique<VectorXcd>(dim);
    // Split at most 18 bits into two <=9-bit halves for O(1) LUT gather per amplitude!
    const int lo_bits = (p_tot > 9) ? 9 : p_tot;
    const int hi_bits = p_tot - lo_bits;
    const Eigen::Index lo_mask = (Eigen::Index{1} << lo_bits) - 1;

    auto lut_lo = std::make_unique<std::vector<Eigen::Index>>(size_t{1} << lo_bits, 0);
    for (Eigen::Index x = 0; x < (Eigen::Index{1} << lo_bits); ++x) {
        Eigen::Index mapped = 0;
        for (int b = 0; b < lo_bits; ++b) {
            if ((x >> b) & 1) {
                int new_ax = p_tot - 1 - b;
                int old_ax = perm[static_cast<size_t>(new_ax)];
                mapped |= (Eigen::Index{1} << (p_tot - 1 - old_ax));
            }
        }
        (*lut_lo)[static_cast<size_t>(x)] = mapped;
    }

    auto lut_hi = std::make_unique<std::vector<Eigen::Index>>(size_t{1} << hi_bits, 0);
    for (Eigen::Index x = 0; x < (Eigen::Index{1} << hi_bits); ++x) {
        Eigen::Index mapped = 0;
        for (int b = 0; b < hi_bits; ++b) {
            if ((x >> b) & 1) {
                int new_ax = p_tot - 1 - (lo_bits + b);
                int old_ax = perm[static_cast<size_t>(new_ax)];
                mapped |= (Eigen::Index{1} << (p_tot - 1 - old_ax));
            }
        }
        (*lut_hi)[static_cast<size_t>(x)] = mapped;
    }

    const std::complex<double>* __restrict src_p = psi.data();
    std::complex<double>* __restrict dst_p = dst->data();
    const Eigen::Index* __restrict lo_p = lut_lo->data();
    const Eigen::Index* __restrict hi_p = lut_hi->data();
    for (Eigen::Index out_idx = 0; out_idx < dim; ++out_idx) {
        dst_p[out_idx] = src_p[lo_p[out_idx & lo_mask] | hi_p[out_idx >> lo_bits]];
    }
    psi.swap(*dst);
}

struct ExpanderLayerCpp {
    std::vector<std::pair<int, int>> matching;
    std::vector<int> t_idx;
    std::vector<int> e_idx;
};

struct ExpanderCircuitCpp {
    std::vector<int> ancilla_bases;
    std::vector<int> twirl_bits;
    std::vector<int> perm_init;
    std::vector<ExpanderLayerCpp> layers;
};

struct ExpanderGateTables {
    Matrix2cd H;
    Matrix2cd S;
    std::array<Matrix2cd, 3> ancilla_cliffords;
    std::array<Matrix2cd, 8> t_powers_h;
    Matrix2cd pauli_x;
    Matrix2cd pauli_z;
    std::array<Matrix4cd, 16> entanglers;

    ExpanderGateTables() {
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        H << inv_s2, inv_s2, inv_s2, -inv_s2;
        S << 1.0, 0.0, 0.0, std::complex<double>(0.0, 1.0);
        ancilla_cliffords[0] = Matrix2cd::Identity();
        ancilla_cliffords[1] = H;
        ancilla_cliffords[2] = S * H;

        for (int k = 0; k < 8; ++k) {
            double ang = static_cast<double>(k) * std::numbers::pi / 4.0;
            Matrix2cd tk = Matrix2cd::Identity();
            tk(1, 1) = std::polar(1.0, ang);
            t_powers_h[static_cast<size_t>(k)] = tk * H;
        }
        pauli_x << 0.0, 1.0, 1.0, 0.0;
        pauli_z << 1.0, 0.0, 0.0, -1.0;

        constexpr std::array<double, 4> tm_vals = {
            std::numbers::pi / 6.0,
            std::numbers::pi / 4.0,
            std::numbers::pi / 3.0,
            5.0 * std::numbers::pi / 12.0,
        };
        constexpr std::array<std::array<double, 3>, 4> gpd = {{
            {0.23, 0.31, 0.19},
            {0.41, -0.29, -0.27},
            {0.59, 0.47, 0.33},
            {0.73, -0.38, -0.21},
        }};

        size_t idx = 0;
        for (double tm : tm_vals) {
            std::complex<double> cm(std::cos(tm), 0.0);
            std::complex<double> sm(0.0, -std::sin(tm));
            for (const auto& triple : gpd) {
                double gamma = triple[0], tp = triple[1], delta = triple[2];
                std::complex<double> cp(std::cos(tp), 0.0);
                std::complex<double> sp(0.0, -std::sin(tp));
                std::complex<double> ez_p = std::polar(1.0, -gamma);
                std::complex<double> ez_m = std::polar(1.0, +gamma);

                Matrix4cd u_xyz = Matrix4cd::Zero();
                u_xyz(0, 0) = ez_p * cp;
                u_xyz(0, 3) = ez_p * sp;
                u_xyz(1, 1) = ez_m * cm;
                u_xyz(1, 2) = ez_m * sm;
                u_xyz(2, 1) = ez_m * sm;
                u_xyz(2, 2) = ez_m * cm;
                u_xyz(3, 0) = ez_p * sp;
                u_xyz(3, 3) = ez_p * cp;

                std::complex<double> cd(std::cos(delta), 0.0);
                std::complex<double> sd(0.0, -std::sin(delta));
                Matrix4cd rx_i = Matrix4cd::Zero();
                rx_i(0, 0) = cd;
                rx_i(1, 1) = cd;
                rx_i(0, 2) = sd;
                rx_i(1, 3) = sd;
                rx_i(2, 0) = sd;
                rx_i(3, 1) = sd;
                rx_i(2, 2) = cd;
                rx_i(3, 3) = cd;

                entanglers[idx++] = rx_i * u_xyz;
            }
        }
    }

    static std::shared_ptr<const ExpanderGateTables> instance() {
        static const std::shared_ptr<const ExpanderGateTables> kTables =
            std::make_shared<const ExpanderGateTables>();
        return kTables;
    }
};

class QuantumExpanderCpp {
public:
    QuantumExpanderCpp(
        int num_data = 4,
        int num_ancillas = 8,
        int depth = 24,
        std::shared_ptr<const ExpanderGateTables> gates = ExpanderGateTables::instance()
    )
        : num_data_(num_data),
          num_ancillas_(num_ancillas),
          P_(num_data + num_ancillas),
          depth_(depth),
          gates_(std::move(gates)) {
        if (num_data_ < 1 || num_ancillas_ < 2 || (P_ % 2) != 0 || P_ > 18) {
            throw std::invalid_argument("Require num_data >= 1, num_ancillas >= 2, and even total qubits <= 18");
        }
        if (depth_ < 2 || depth_ > 64) {
            throw std::invalid_argument("depth must be in [2, 64]");
        }
    }

    VectorXcd forward_circuit(const Eigen::Ref<const VectorXcd>& psi_data, const ExpanderCircuitCpp& circuit) const {
        const Eigen::Index data_dim = Eigen::Index{1} << num_data_;
        if (psi_data.size() != data_dim) {
            throw std::invalid_argument("Invalid psi_data length");
        }
        double norm = psi_data.norm();
        if (!std::isfinite(norm) || std::abs(norm - 1.0) > 1e-9) {
            throw std::invalid_argument("psi_data must be finite and unit-normalized");
        }

        const Eigen::Index full_dim = Eigen::Index{1} << P_;
        const Eigen::Index anc_stride = Eigen::Index{1} << num_ancillas_;
        auto state = std::make_unique<VectorXcd>(VectorXcd::Zero(full_dim));
        for (Eigen::Index d = 0; d < data_dim; ++d) {
            (*state)(d * anc_stride) = psi_data(d);
        }

        for (int t_i = 0; t_i < num_ancillas_; ++t_i) {
            int b_sel = circuit.ancilla_bases[static_cast<size_t>(t_i)];
            if (b_sel != 0) {
                apply_1q_butterfly(*state, P_, num_data_ + t_i, gates_->ancilla_cliffords[static_cast<size_t>(b_sel)]);
            }
        }

        permute_qubits_in_place(*state, P_, circuit.perm_init);

        for (int i = 0; i < P_; ++i) {
            int qb = circuit.twirl_bits[static_cast<size_t>(i)];
            if (qb & 1) apply_1q_butterfly(*state, P_, i, gates_->pauli_z);
            if (qb & 2) apply_1q_butterfly(*state, P_, i, gates_->pauli_x);
        }

        for (const auto& layer : circuit.layers) {
            if (is_perfect_matching(layer.matching)) {
                for (size_t k = 0; k < layer.matching.size(); ++k) {
                    auto [u, v] = layer.matching[k];
                    const auto& gu = gates_->t_powers_h[static_cast<size_t>(layer.t_idx[static_cast<size_t>(u)])];
                    const auto& gv = gates_->t_powers_h[static_cast<size_t>(layer.t_idx[static_cast<size_t>(v)])];
                    Matrix4cd fused = gates_->entanglers[static_cast<size_t>(layer.e_idx[k])] * kron_2x2(gu, gv);
                    apply_2q_butterfly(*state, P_, u, v, fused);
                }
            } else {
                for (int i = 0; i < P_; ++i) {
                    int tid = layer.t_idx[static_cast<size_t>(i)];
                    apply_1q_butterfly(*state, P_, i, gates_->t_powers_h[static_cast<size_t>(tid)]);
                }
                for (size_t k = 0; k < layer.matching.size(); ++k) {
                    auto [u, v] = layer.matching[k];
                    int eid = layer.e_idx[k];
                    apply_2q_butterfly(*state, P_, u, v, gates_->entanglers[static_cast<size_t>(eid)]);
                }
            }
        }
        return std::move(*state);
    }

    std::pair<double, VectorXcd> ancilla_zero_probability(
        const Eigen::Ref<const VectorXcd>& psi_scrambled,
        const ExpanderCircuitCpp& circuit
    ) const {
        const Eigen::Index full_dim = Eigen::Index{1} << P_;
        if (psi_scrambled.size() != full_dim) {
            throw std::invalid_argument("Invalid psi_scrambled length");
        }
        double norm = psi_scrambled.norm();
        if (!std::isfinite(norm) || std::abs(norm - 1.0) > 1e-7) {
            throw std::invalid_argument("psi_scrambled must be finite and unit-normalized");
        }

        auto state = std::make_unique<VectorXcd>(psi_scrambled);

        for (auto it = circuit.layers.rbegin(); it != circuit.layers.rend(); ++it) {
            if (is_perfect_matching(it->matching)) {
                for (size_t k = it->matching.size(); k-- > 0;) {
                    auto [u, v] = it->matching[k];
                    const auto& gu = gates_->t_powers_h[static_cast<size_t>(it->t_idx[static_cast<size_t>(u)])];
                    const auto& gv = gates_->t_powers_h[static_cast<size_t>(it->t_idx[static_cast<size_t>(v)])];
                    Matrix4cd fused = gates_->entanglers[static_cast<size_t>(it->e_idx[k])] * kron_2x2(gu, gv);
                    apply_2q_butterfly(*state, P_, u, v, fused.adjoint());
                }
            } else {
                for (size_t k = it->matching.size(); k-- > 0;) {
                    auto [u, v] = it->matching[k];
                    int eid = it->e_idx[k];
                    apply_2q_butterfly(*state, P_, u, v, gates_->entanglers[static_cast<size_t>(eid)].adjoint());
                }
                for (int i = P_ - 1; i >= 0; --i) {
                    int tid = it->t_idx[static_cast<size_t>(i)];
                    apply_1q_butterfly(*state, P_, i, gates_->t_powers_h[static_cast<size_t>(tid)].adjoint());
                }
            }
        }

        for (int i = P_ - 1; i >= 0; --i) {
            int qb = circuit.twirl_bits[static_cast<size_t>(i)];
            if (qb & 2) apply_1q_butterfly(*state, P_, i, gates_->pauli_x);
            if (qb & 1) apply_1q_butterfly(*state, P_, i, gates_->pauli_z);
        }

        std::vector<int> inv_perm(static_cast<size_t>(P_), 0);
        for (int new_pos = 0; new_pos < P_; ++new_pos) {
            inv_perm[static_cast<size_t>(circuit.perm_init[static_cast<size_t>(new_pos)])] = new_pos;
        }
        permute_qubits_in_place(*state, P_, inv_perm);

        for (int t_i = num_ancillas_ - 1; t_i >= 0; --t_i) {
            int b_sel = circuit.ancilla_bases[static_cast<size_t>(t_i)];
            if (b_sel != 0) {
                apply_1q_butterfly(
                    *state, P_, num_data_ + t_i, gates_->ancilla_cliffords[static_cast<size_t>(b_sel)].adjoint()
                );
            }
        }

        const Eigen::Index data_dim = Eigen::Index{1} << num_data_;
        const Eigen::Index anc_stride = Eigen::Index{1} << num_ancillas_;
        VectorXcd post(data_dim);
        double prob = 0.0;
        for (Eigen::Index d = 0; d < data_dim; ++d) {
            auto amp = (*state)(d * anc_stride);
            prob += std::norm(amp);
            post(d) = amp;
        }
        if (prob > 1e-300) {
            post /= std::sqrt(prob);
        } else {
            post.setZero();
        }
        return {prob, std::move(post)};
    }

private:
    bool is_perfect_matching(const std::vector<std::pair<int, int>>& matching) const noexcept {
        if (static_cast<int>(matching.size()) * 2 != P_) return false;
        uint32_t seen = 0;
        for (auto [u, v] : matching) {
            if (u < 0 || u >= P_ || v < 0 || v >= P_ || u == v) return false;
            uint32_t mask = (uint32_t{1} << u) | (uint32_t{1} << v);
            if (seen & mask) return false;
            seen |= mask;
        }
        return seen == ((uint32_t{1} << P_) - 1);
    }

    int num_data_;
    int num_ancillas_;
    int P_;
    int depth_;
    std::shared_ptr<const ExpanderGateTables> gates_;
};

}  // namespace equipoise
